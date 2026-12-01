package agent

import (
	"errors"
	"log/slog"
	"sync"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// KV residency: a stage keeps on the device only as much key/value cache as its
// budget allows, parking the least recently used sessions off the device and
// restoring each before its next frame needs it.
//
// A ring makes this cheap in time. A stage computes for a few milliseconds of a
// lap that is mostly network, so the device is idle for nearly all of it, and a
// session whose frame is elsewhere on the ring does not need its cache here.
// It is exact: a parked cache is the same bytes in a different place.
//
// Which session to have ready is not guessed. The head stamps every frame with
// the request it will send next (wire.Request.Next), and a stage restores that
// request's cache once the frame has been handed on, while the device is idle.
// A stamp overtaken by events (a request admitted or finished since) costs a
// restore on arrival, nothing more.
//
// How a cache leaves the device depends on the platform. Where the device has
// memory of its own (CUDA) it is moved as managed memory and prefetched back,
// the fastest path measured. Where CPU and GPU share one pool (Apple silicon)
// there is no host memory to move it to, so it goes to a mirror on a
// memory-mapped file the operating system can page to disk (mirror.go).

// buffered is a cache that can hand over its whole storage to be moved.
type buffered interface {
	Buffers() []*mlx.Array
}

// kvResidency is a stage's budget and what it has spent. Fields other than the
// budget and hints are touched only on the MLX thread.
type kvResidency struct {
	budget int64 // bytes of cache allowed on the device; 0 is unlimited
	clock  uint64

	// hints are the head's stamps: for each session whose frame is here, the
	// session whose frame follows it. Written as frames arrive, off the MLX
	// thread, so they are guarded by the shard's mutex.
	hints map[string]string

	parks, restoresAhead, restoresOnArrival int
	parkTime, restoreTime                   time.Duration
	disabled                                bool
}

// SetKVBudget bounds the key/value cache this stage keeps on the device, in
// bytes. Zero, the default, keeps every session resident.
func (s *Shard) SetKVBudget(bytes int64) { s.kv.budget = bytes }

// spillPrefetch reports whether caches leave the device as managed memory,
// which is where the CUDA runtime can prefetch; elsewhere they go through the
// mirror. A variable so a test can exercise both.
var spillPrefetch = sync.OnceValue(func() bool {
	return mlx.Prefetch(false) == nil
})

func buffersOf(sess *shardSession) []*mlx.Array {
	var out []*mlx.Array
	for _, c := range sess.caches {
		if b, ok := c.(buffered); ok {
			out = append(out, b.Buffers()...)
		}
	}
	return out
}

// deviceBytes is what the session's cache takes on the device when resident:
// its buffers now, or, while parked on the mirror, what they will be again.
func (sess *shardSession) deviceBytes() int64 {
	if n := bytesOf(buffersOf(sess)); n > 0 || sess.mirror == nil {
		return n
	}
	var n int64
	for _, l := range sess.mirror.layers {
		n += int64(len(l.k.data) + len(l.v.data))
	}
	return n
}

func bytesOf(arrays []*mlx.Array) int64 {
	var n int64
	for _, a := range arrays {
		if a != nil {
			n += int64(a.NumBytes())
		}
	}
	return n
}

func (kv *kvResidency) active() bool { return kv.budget > 0 && !kv.disabled }

// Hint records the head's stamp: the session whose frame follows this one.
// Called as a frame arrives, before it runs.
func (s *Shard) Hint(sequence, next string) {
	if next == "" || next == sequence || s.kv.budget <= 0 {
		return
	}
	s.mu.Lock()
	if s.kv.hints == nil {
		s.kv.hints = map[string]string{}
	}
	s.kv.hints[sequence] = next
	s.mu.Unlock()
}

// stamped takes the stamp this session's frame carried, once.
func (s *Shard) stamped(sequence string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next, ok := s.kv.hints[sequence]
	delete(s.kv.hints, sequence)
	return next, ok
}

// resident is called as a session's frame arrives, before it runs, and makes
// sure its cache is on the device. Must run on the MLX thread.
func (s *Shard) resident(sess *shardSession) {
	kv := &s.kv
	if !kv.active() {
		return
	}
	kv.clock++
	sess.lastUse = kv.clock

	if sess.parked {
		// Not restored ahead: the stamp was overtaken, or there was none.
		if !s.restore(sess) {
			return
		}
		kv.restoresOnArrival++
	}
	s.fit(sess, nil)
}

// ahead schedules, once a frame has been handed on, the restore of the session
// its stamp named, on the MLX thread after the current work.
//
// It runs as that session. Arrays are freed per request by that request's own
// sweeps, so a restore made as nobody left its buffers owned by nobody: once
// parked again they were never freed, and a head serving a 1.7B model grew to
// 27.7 GB and stopped answering.
func (s *Shard) ahead(sequence string) {
	if !s.kv.active() || s.thread == nil {
		return
	}
	next, ok := s.stamped(sequence)
	if !ok {
		return
	}
	go func() { _ = s.runAs(next, func() error { s.anticipate(sequence, next); return nil }) }()
}

// anticipate restores the named session while the device is otherwise idle,
// parking others to make room. It never holds a frame up: the frame that named
// it has already been handed on.
func (s *Shard) anticipate(sequence, next string) {
	kv := &s.kv
	if !kv.active() {
		return
	}
	s.mu.Lock()
	nextSess := s.sessions[next]
	current := s.sessions[sequence]
	s.mu.Unlock()
	if nextSess == nil || !nextSess.parked {
		return
	}
	// Room first, so the restore runs at link speed rather than making the
	// driver evict under pressure. The session that just left is the natural
	// one to go: it will not be back for a lap.
	s.fit(nextSess, current)
	if s.restore(nextSess) {
		kv.restoresAhead++
	}
}

func spillables(sess *shardSession) ([]spillable, bool) {
	out := make([]spillable, 0, len(sess.caches))
	for _, c := range sess.caches {
		sp, ok := c.(spillable)
		if !ok {
			return nil, false
		}
		out = append(out, sp)
	}
	return out, true
}

func (s *Shard) restore(sess *shardSession) bool {
	t0 := time.Now()
	var err error
	if spillPrefetch() {
		err = mlx.Prefetch(false, buffersOf(sess)...)
	} else if caches, ok := spillables(sess); ok && sess.mirror != nil {
		err = sess.mirror.load(caches)
	}
	if errors.Is(err, errReleased) {
		return false // the request ended; there is nothing to restore
	}
	if err != nil {
		s.disableResidency(err)
		return false
	}
	sess.parked = false
	sess.unspill()
	s.kv.restoreTime += time.Since(t0)
	return true
}

// spill records that n bytes of the session's cache are parked as managed
// memory: off the device, and still counted by MLX as in use, so the ceiling
// a machine's share sets rises by them (mlx.Spilled).
func (sess *shardSession) spill(n int64) {
	sess.unspill()
	sess.spilled = n
	mlx.Spilled(n)
}

// unspill gives back what spill recorded, as the cache returns to the device
// or is freed.
func (sess *shardSession) unspill() {
	if sess.spilled != 0 {
		mlx.Spilled(-sess.spilled)
		sess.spilled = 0
	}
}

// park moves a session's cache off the device: to host as managed memory where
// the device has its own, or by bringing its mirror level and dropping the
// device buffers where it does not.
func (s *Shard) park(sess *shardSession) bool {
	if spillPrefetch() {
		if err := mlx.Prefetch(true, buffersOf(sess)...); err != nil {
			s.disableResidency(err)
			return false
		}
		sess.parked = true
		sess.spill(bytesOf(buffersOf(sess)))
		return true
	}
	caches, ok := spillables(sess)
	if !ok {
		return false // a cache that cannot be unloaded stays resident
	}
	if sess.mirror == nil {
		sess.mirror = &sessionMirror{}
	}
	if err := sess.mirror.sync(caches); err != nil {
		s.disableResidency(err)
		return false
	}
	for _, c := range caches {
		c.Unload()
	}
	sess.parked = true
	return true
}

// fit parks sessions until what stays resident, counting keep, is within the
// budget. It parks prefer first if it is resident, then the least recently
// used, and never keep.
func (s *Shard) fit(keep, prefer *shardSession) {
	kv := &s.kv
	for {
		s.mu.Lock()
		total := int64(0)
		if keep.parked {
			total += keep.deviceBytes()
		}
		var victim *shardSession
		for _, other := range s.sessions {
			if other.parked {
				continue
			}
			total += bytesOf(buffersOf(other))
			if other != keep && (victim == nil || other.lastUse < victim.lastUse) {
				victim = other
			}
		}
		if prefer != nil && prefer != keep && !prefer.parked {
			victim = prefer
		}
		s.mu.Unlock()
		if total <= kv.budget || victim == nil {
			return
		}
		t0 := time.Now()
		if !s.park(victim) {
			return
		}
		kv.parks++
		kv.parkTime += time.Since(t0)
	}
}

func (s *Shard) disableResidency(err error) {
	s.kv.disabled = true
	slog.Warn("agent: KV budget ignored; caches could not be moved off the device", "error", err)
}

// logResidency reports what residency has cost so far.
func (s *Shard) logResidency() {
	kv := &s.kv
	restores := kv.restoresAhead + kv.restoresOnArrival
	if kv.budget <= 0 || kv.parks+restores == 0 {
		return
	}
	slog.Info("agent: KV residency", "blocks", s.Assignment.Range, "budget_mib", kv.budget>>20,
		"parks", kv.parks, "restores_ahead", kv.restoresAhead, "restores_on_arrival", kv.restoresOnArrival,
		"park_ms_each", float64(kv.parkTime.Microseconds())/1e3/float64(max(kv.parks, 1)),
		"restore_ms_each", float64(kv.restoreTime.Microseconds())/1e3/float64(max(restores, 1)))
}

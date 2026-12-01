// Package agent runs one stage of a split model.
//
// A shard holds a contiguous range of transformer blocks and nothing else it
// does not need. It receives a hidden state, runs its blocks, and returns the
// result. The head is the exception: it starts from token ids because it owns
// the embedding, and it finishes the loop because it owns the output projection
// and the sampler.
//
// Everything MLX touches happens on one locked OS thread. That is not tidiness:
// MLX's CUDA streams are thread-local, and evaluating an array from a goroutine
// that has migrated fails with "no Stream(gpu, 0) in current thread". Metal
// tolerates it, which is exactly why it has to be enforced rather than assumed.
package agent

import (
	"context"
	"fmt"
	"log/slog"
	"maps"
	"slices"
	"sync"

	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// StartThread creates the OS thread a shard's MLX work runs on.
//
// The device has to be selected on the thread itself, not merely before it
// starts: MLX resolves the default device per thread, and a worker that never
// ran SetDefaultDeviceGPU has no GPU stream at all. Evaluating there fails with
// "no Stream(gpu, N) in current thread", which reads like a threading bug and
// is really a missing initialization.
func StartThread(name string) (*mlxthread.Thread, error) {
	return mlxthread.Start(name, func() error {
		if err := mlx.CheckInit(); err != nil {
			return fmt.Errorf("agent: MLX unavailable: %w", err)
		}
		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
}

// Shard is one stage's model and cache state.
type Shard struct {
	Model      base.Model
	Assignment shard.Assignment
	thread     *mlxthread.Thread

	// owner, when set, is who the shard's weights belong to: a shard loaded
	// to be tried and set aside (LoadAs), which Unload can free whole.
	owner string

	// sessions holds one cache set per in-flight request.
	//
	// A node can have several requests passing through it at once — that is the
	// point of the arrangement — and each needs its own keys and values. Sharing
	// one set would have two requests write the same state and read each
	// other's, which does not fail: attention still runs, tokens still come out,
	// and they answer the wrong prompt.
	//
	// Frames arrive on arbitrary goroutines, so the map is guarded. The cache
	// state inside a session is only ever touched from the MLX thread.
	mu       sync.Mutex
	sessions map[string]*shardSession

	// kv is the device budget for key/value cache and what it has spent.
	kv kvResidency
}

// shardSession is one request's state on this node.
type shardSession struct {
	caches []cache.Cache

	// offset is how many tokens this request's caches hold. Every node must
	// agree on it for a given request, because the offset drives RoPE and mask
	// construction and a divergence produces plausible-looking wrong output
	// rather than an error.
	offset int

	// parked is whether the caches are in host memory, and lastUse when the
	// session last had a frame here, for choosing which to park.
	parked  bool
	lastUse uint64

	// spilled is what of the cache is parked as managed memory, which MLX
	// still counts as in use (spill).
	spilled int64

	// mirror is the cache held off the device, kept current at each park.
	mirror *sessionMirror
}

// Config describes the stage to load.
type Config struct {
	ModelName  string
	Assignment shard.Assignment
	Model      shard.Model
}

// Load builds the shard: it reads only the tensors this stage owns, binds them
// to a model sized to the stage's block count, and allocates caches for those
// blocks alone.
//
// The model is constructed from the full checkpoint config and then told how
// many blocks it actually holds. Tensors arrive renumbered from zero, so an
// unmodified implementation binds them without knowing its absolute offset.
// A shard's weights, caches and forward passes must all touch MLX from the
// same OS thread: streams are thread-local, and an array created on one thread
// cannot be evaluated on another. Loading here rather than in the caller keeps
// that guarantee in one place, since a server accepts connections on arbitrary
// goroutines and would otherwise forward from whichever thread it landed on.
func Load(thread *mlxthread.Thread, cfg Config) (*Shard, error) {
	var s *Shard
	load := func() error {
		var err error
		s, err = loadOnThread(cfg)
		return err
	}

	if thread == nil {
		if err := load(); err != nil {
			return nil, err
		}
	} else if err := thread.Do(context.Background(), load); err != nil {
		return nil, err
	}

	s.thread = thread
	return s, nil
}

// LoadAs loads a shard whose arrays all belong to owner, so that Unload can free
// them: a model tried and set aside, where Load holds one for the session. The
// weights are pinned as Load pins them, and owner must name nothing else.
//
// A load that fails, whether by error or by MLX refusing an allocation, frees
// whatever it had made before failing, so a head that tries a drafter it has
// no room for is left as it was rather than holding half of one.
func LoadAs(thread *mlxthread.Thread, cfg Config, owner string) (s *Shard, err error) {
	if thread == nil || owner == "" {
		return nil, fmt.Errorf("agent: a shard to set aside needs a thread and an owner")
	}
	defer func() {
		if s != nil {
			return
		}
		// Also run while an MLX panic unwinds, which the caller may recover.
		_ = thread.Do(context.Background(), func() error {
			if freed := mlx.FreeOwned(owner); freed > 0 {
				slog.Info("agent: freed what a failed load had made", "owner", owner, "arrays", freed)
			}
			mlx.ClearCache()
			return nil
		})
	}()
	if err := thread.Do(context.Background(), func() error {
		previous := mlx.SetOwner(owner)
		defer mlx.SetOwner(previous)
		var err error
		s, err = loadOnThread(cfg)
		return err
	}); err != nil {
		return nil, err
	}
	s.thread, s.owner = thread, owner
	return s, nil
}

// Stop stops the thread the shard runs on, once the work already queued on
// it is done. The shard cannot be used after, and anything asked of it fails
// rather than touching its weights.
func (s *Shard) Stop() error {
	if s == nil || s.thread == nil {
		return nil
	}
	return s.thread.Stop(context.Background(), nil)
}

// Unload frees a shard LoadAs loaded: every request's cache it holds, and its
// weights. The shard cannot be used after.
func (s *Shard) Unload() error {
	if s.owner == "" {
		return fmt.Errorf("agent: shard %s was loaded to be held, not set aside", s.Assignment.Range)
	}
	s.mu.Lock()
	var sequences []string
	for sequence := range s.sessions {
		sequences = append(sequences, sequence)
	}
	s.mu.Unlock()
	for _, sequence := range sequences {
		if err := s.Release(sequence); err != nil {
			return err
		}
	}
	return s.thread.Do(context.Background(), func() error {
		mlx.Unpin(mlx.Collect(s.Model)...)
		previous := mlx.SetOwner(s.owner)
		defer mlx.SetOwner(previous)
		mlx.Sweep()
		mlx.ClearCache()
		s.Model = nil
		return nil
	})
}

func loadOnThread(cfg Config) (*Shard, error) {
	root, err := model.Open(cfg.ModelName)
	if err != nil {
		return nil, fmt.Errorf("agent: open %s: %w", cfg.ModelName, err)
	}
	defer root.Close()

	m, err := base.New(root)
	if err != nil {
		return nil, fmt.Errorf("agent: build model: %w", err)
	}

	// A whole model -- every block, with both ends -- is not a split at all,
	// so an architecture that cannot be split still loads that way. That is
	// how a drafter is loaded: it runs on one machine, and requiring it to be
	// splittable would rule out models for a capability it never uses.
	whole := cfg.Assignment.Range.Start == 0 && cfg.Assignment.Range.End == cfg.Model.Blocks &&
		cfg.Assignment.Role.IsHead() && cfg.Assignment.Role.IsTail()
	if sharded, ok := m.(base.Sharded); ok {
		sharded.SetShard(cfg.Assignment.Range.Start, cfg.Assignment.Range.Len(), cfg.Assignment.Role.IsHead(), cfg.Assignment.Role.IsTail())
	} else if !whole {
		return nil, fmt.Errorf("agent: %s cannot be split; its model does not implement base.Sharded", cfg.ModelName)
	}

	tensors, sel, err := model.LoadShardTensors(root, cfg.Assignment, cfg.Model)
	if err != nil {
		return nil, err
	}

	// On Metal, materialize the tensors with CPU reads before any weight graph
	// exists, so the eval below never commits a command buffer that waits on
	// file data — a wait long enough to trip the GPU watchdog when the weights
	// come off slow storage. A member joining a session may well be loading
	// from an external disk, so this is not a rare path here. CUDA reads at
	// dispatch and needs no pre-pass.
	if mlx.MetalIsAvailable() {
		mlx.Eval(slices.Collect(maps.Values(tensors))...)
	}

	if err := m.LoadWeights(tensors); err != nil {
		return nil, fmt.Errorf("agent: bind weights for %s: %w", cfg.Assignment.Range, err)
	}

	// Pin what the model kept and drop the rest. Whatever LoadWeights did not
	// bind is unreachable now, and Sweep is what stops it counting against the
	// device.
	collected := mlx.Collect(m)
	for _, arr := range collected {
		mlx.Pin(arr)
	}
	mlx.Sweep()
	mlx.Eval(collected...)

	s := &Shard{
		Model:      m,
		Assignment: cfg.Assignment,
		sessions:   map[string]*shardSession{},
	}

	slog.Info("shard loaded",
		"blocks", cfg.Assignment.Range, "role", cfg.Assignment.Role,
		"tensors", len(tensors),
		"held_mib", sel.KeptBytes>>20, "skipped_mib", sel.SkippedBytes>>20,
		"share", fmt.Sprintf("%.1f%%", 100*sel.Fraction()))

	return s, nil
}

// Offset reports how many tokens a request's caches hold here, or zero when
// this node has never seen it.
func (s *Shard) Offset(sequence string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if sess := s.sessions[sequence]; sess != nil {
		return sess.offset
	}
	return 0
}

// session returns a request's state, creating it on first sight.
//
// Caches are allocated on the MLX thread, so this must be called from inside a
// run. A cache built anywhere else could not be evaluated here.
func (s *Shard) session(sequence string) *shardSession {
	s.mu.Lock()
	defer s.mu.Unlock()
	if sess := s.sessions[sequence]; sess != nil {
		return sess
	}
	sess := &shardSession{caches: s.Model.NewCaches()}
	s.sessions[sequence] = sess
	return sess
}

// rewind brings a request's caches back to the position a frame starts at,
// when the frame starts behind them.
//
// That happens after speculation. A verification frame writes every drafted
// position into every stage's caches, and only the head learns how many the
// target accepted. Telling each stage would cost a message round the ring for
// nothing, because the next frame already says where it starts: a stage that
// finds itself ahead of it holds rejected drafts, and drops them before it
// writes anything new. Rollback therefore rides on the frame that needs it and
// adds no hop.
//
// A frame that starts ahead of the caches is left alone: that is not a
// rollback, and judging it belongs to whoever checks alignment. Must run on the
// MLX thread.
func (s *Shard) rewind(sess *shardSession, offsets []int32) error {
	if len(offsets) == 0 {
		return nil
	}
	at := int(offsets[0])
	if at >= sess.offset {
		return nil
	}
	for _, c := range sess.caches {
		if c != nil && !c.Restore(nil, at) {
			return fmt.Errorf("agent: shard %s cannot rewind its caches from %d to %d", s.Assignment.Range, sess.offset, at)
		}
	}
	s.mu.Lock()
	sess.offset = at
	s.mu.Unlock()
	return nil
}

// Release frees what a finished request left behind.
//
// Nothing else will: a node learns a request is over only by being told, and a
// client that disappears mid-generation would otherwise pin its keys and values
// here for the life of the process.
func (s *Shard) Release(sequence string) error {
	s.mu.Lock()
	sess := s.sessions[sequence]
	delete(s.sessions, sequence)
	s.mu.Unlock()
	s.logResidency()

	if sess == nil {
		return nil
	}
	return s.run(func() error {
		// On the thread, so it is ordered with any restore of this session
		// already queued there: freed from the caller, it raced one and the
		// restore read an emptied mirror.
		if sess.mirror != nil {
			sess.mirror.release()
			sess.mirror = nil
		}
		sess.parked = false
		sess.unspill()
		for _, c := range sess.caches {
			if c != nil {
				c.Free()
			}
		}
		return nil
	})
}

// advance moves a request's offset by what its caches just absorbed.
func (s *Shard) advance(sequence string, queryLens []int32) {
	s.mu.Lock()
	defer s.mu.Unlock()
	sess := s.sessions[sequence]
	if sess == nil {
		return
	}
	for _, n := range queryLens {
		sess.offset += int(n)
		break
	}
}

// Sequences reports how many requests this node is holding state for.
func (s *Shard) Sequences() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.sessions)
}

// Blocks reports the block range this shard owns.
func (s *Shard) Blocks() shard.Range { return s.Assignment.Range }

// Forward runs the shard's blocks over one batch and returns the hidden state
// to pass downstream.
//
// The batch carries either token ids, for the head, or a hidden state for every
// other stage. SeqOffsets travels with it rather than being tracked locally,
// because every stage must use the same positions and the coordinator is what
// makes them agree.
//
// What it creates belongs to sequence, like everything else a request does
// here. Run as nobody's, its arrays were swept by nothing: an audition that
// ran each drafter through here kept views of every drafter's weights after
// unloading it, and a head that tried three held all three.
func (s *Shard) Forward(sequence string, b *batch.Batch) (*mlx.Array, error) {
	var out *mlx.Array

	err := s.runAs(sequence, func() error {
		sess := s.session(sequence)
		s.resident(sess)
		if err := s.rewind(sess, b.SeqOffsets); err != nil {
			return err
		}
		hidden, _ := s.Model.Forward(b, sess.caches)
		if hidden == nil {
			return fmt.Errorf("agent: shard %s produced no hidden state", s.Assignment.Range)
		}
		mlx.Eval(hidden)
		out = hidden
		return nil
	})
	if err != nil {
		return nil, err
	}

	// Advance by the query length, which is what the caches just absorbed.
	s.advance(sequence, b.SeqQueryLens)
	s.ahead(sequence)

	return out, nil
}

// ForwardBytes takes a serialized hidden state, runs the shard's blocks, and
// returns the result serialized.
//
// Decoding, the forward pass and encoding all happen inside one hop onto the
// MLX thread. That is the whole point of the method: a server accepts on
// arbitrary goroutines, and building an array there and evaluating it on the
// worker fails with "no Stream(gpu, N) in current thread". Keeping arrays from
// ever crossing the boundary is easier to guarantee than remembering to hop at
// each individual call.
func (s *Shard) ForwardBytes(sequence string, dtype mlx.DType, shape []int, payload []byte, seqOffsets, seqQueryLens []int32) (mlx.DType, []int, []byte, error) {
	var (
		outDType mlx.DType
		outShape []int
		out      []byte
	)

	err := s.runAs(sequence, func() error {
		hidden, err := mlx.FromBytes(payload, dtype, shape...)
		if err != nil {
			return fmt.Errorf("agent: rebuild hidden state: %w", err)
		}

		sess := s.session(sequence)
		s.resident(sess)
		if err := s.rewind(sess, seqOffsets); err != nil {
			return err
		}
		result, _ := s.Model.Forward(&batch.Batch{
			Hidden:       hidden,
			SeqOffsets:   seqOffsets,
			SeqQueryLens: seqQueryLens,
		}, sess.caches)
		if result == nil {
			return fmt.Errorf("agent: shard %s produced no hidden state", s.Assignment.Range)
		}
		mlx.Eval(result)

		outDType, outShape = result.DType(), result.Dims()
		out, err = result.Bytes()
		if err != nil {
			return err
		}

		// Free this request's intermediates now the bytes are out.
		//
		// A node driven from the wire has no other moment to do it: there is no
		// pipeline here to tear down, so without this every frame's working
		// arrays accumulate until Metal refuses to allocate. The sweep is
		// scoped to this request, so frames belonging to others are untouched,
		// and the caches survive it because they are pinned.
		mlx.Sweep()
		return nil
	})
	if err != nil {
		return 0, nil, nil, err
	}

	s.advance(sequence, seqQueryLens)
	s.ahead(sequence)

	return outDType, outShape, out, nil
}

// ForwardSerialized runs the shard's blocks and returns the result as bytes,
// all within one hop onto the MLX thread.
//
// The head uses this rather than Forward followed by a separate serialize: the
// two together are one piece of GPU work, and splitting them would take the
// thread twice for no reason. It mirrors ForwardBytes, which does the same for
// a shard being driven from the wire.
func (s *Shard) ForwardSerialized(sequence string, b *batch.Batch) (mlx.DType, []int, []byte, error) {
	var (
		dtype mlx.DType
		shape []int
		out   []byte
	)
	err := s.runAs(sequence, func() error {
		sess := s.session(sequence)
		s.resident(sess)
		if err := s.rewind(sess, b.SeqOffsets); err != nil {
			return err
		}
		hidden, _ := s.Model.Forward(b, sess.caches)
		if hidden == nil {
			return fmt.Errorf("agent: shard %s produced no hidden state", s.Assignment.Range)
		}
		mlx.Eval(hidden)

		dtype, shape = hidden.DType(), hidden.Dims()
		var err error
		out, err = hidden.Bytes()
		return err
	})
	if err != nil {
		return 0, nil, nil, err
	}

	s.advance(sequence, b.SeqQueryLens)
	s.ahead(sequence)
	return dtype, shape, out, nil
}

// OnThread runs fn on the shard's MLX thread.
//
// Arrays built inside fn stay on that thread; only the Go pointer travels, and
// every later use hops back to the same place. An array that genuinely crossed
// threads would fail to evaluate.
func (s *Shard) OnThread(owner string, fn func() error) error { return s.runAs(owner, fn) }

// Unembed projects a hidden state to vocabulary logits. Only the head owns the
// projection, so this fails anywhere else rather than returning something
// meaningless.
func (s *Shard) Unembed(sequence string, hidden *mlx.Array) (*mlx.Array, error) {
	if !s.Assignment.Role.IsHead() {
		return nil, fmt.Errorf("agent: shard %s does not own the output projection", s.Assignment.Range)
	}

	var out *mlx.Array
	err := s.runAs(sequence, func() error {
		out = s.Model.Unembed(hidden)
		return nil
	})
	return out, err
}

// Reset drops cache state and returns the shard to offset zero. The coordinator
// issues this when stages disagree about where their caches rest, which is the
// only fully safe response: not every cache kind can rewind, so re-running from
// the start is the fallback that always works.
func (s *Shard) Reset() error {
	s.mu.Lock()
	sessions := s.sessions
	s.sessions = map[string]*shardSession{}
	s.mu.Unlock()

	return s.run(func() error {
		for _, sess := range sessions {
			for _, c := range sess.caches {
				if c != nil {
					c.Free()
				}
			}
		}
		return nil
	})
}

// run executes fn on the MLX thread when one was supplied.
//
// A shard has a thread only when something other than its owner drives it —
// that is, when it sits behind a Server, whose connections arrive on arbitrary
// goroutines. A shard driven by a caller that is already on the right thread,
// such as the head inside the runner's own MLX worker, must be loaded with a
// nil thread: hopping from inside that worker would wait on the worker itself
// and deadlock.
func (s *Shard) run(fn func() error) error { return s.runAs("", fn) }

// runAs executes fn on the MLX thread, attributing the arrays it creates to a
// request.
//
// Sweep frees only the caller's own arrays, so a forward that ran without an
// owner would leave its hidden state looking like nobody's — and the next
// request to sweep would free it mid-flight.
func (s *Shard) runAs(owner string, fn func() error) error {
	work := fn
	if owner != "" {
		work = func() error {
			previous := mlx.SetOwner(owner)
			defer mlx.SetOwner(previous)
			return fn()
		}
	}
	if s.thread == nil {
		return work()
	}
	return s.thread.Do(context.Background(), work)
}

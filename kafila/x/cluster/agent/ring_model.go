package agent

import (
	"fmt"
	"log/slog"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/x/cluster/ring"

	"github.com/ollama/ollama/x/cluster/trace"
	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/mlxrunner/shard"
	"github.com/ollama/ollama/x/tokenizer"
)

// RingModel presents a ring of shards as though the model were whole.
//
// It runs the head's blocks, dispatches the hidden state into the ring, and
// blocks until the frame comes back round. Because it satisfies base.Model, the
// runner's prefill and decode loops, its sampler and its detokenizer all work
// unmodified — they call Forward and Unembed and never learn that the blocks in
// between ran on other machines.
type RingModel struct {
	local  *Shard
	next   *ring.Link
	ret    *ring.RingReturn
	stages []StageInfo

	seq atomic.Uint64

	// inflight is every frame sent and not yet back, by circuit, naming its
	// request. The ring delivers in the order it was sent, so the oldest is
	// the next to return and the request the head will send next; each frame
	// carries that name (wire.Request.Next) so nodes can have its cache ready.
	inflightMu sync.Mutex
	inflight   map[uint64]string

	// rec is the node's recorder, and recs holds one derived from it per
	// request. A node outlives every request it serves, so a single recorder
	// would stamp them all with one name and leave a reader unable to tell five
	// answers apart from one long one.
	rec  *trace.Recorder
	mu   sync.Mutex
	recs map[string]*trace.Recorder

	// rewinds caches RewindsAnywhere, worked out once.
	rewindOnce sync.Once
	rewinds    bool

	// compress is the encoding prompt chunks travel in, when every node reads
	// it (Compress); empty sends them as they are.
	compress string

	// What prompt chunks are sized by (learnPromptLinks).
	promptMu       sync.Mutex
	promptRate     float64
	promptPerToken float64
	promptLinks    int

	// timeout bounds a circuit. A ring has no reply path, so a node that dies
	// mid-frame would otherwise hang the request forever.
	timeout time.Duration

	// alignTimeout bounds the first frame, which is a different kind of wait.
	//
	// A decode circuit that has not come back in minutes is a dead ring. The
	// alignment frame is the first thing to travel the whole ring, so it waits
	// on every node having finished loading -- and a node loading a thirteen
	// gigabyte shard over a domestic link is not dead, it is working. Bounding
	// both by the same five minutes failed a qwen3-32b session whose slowest
	// member was still fetching, and reported it as a circuit that did not
	// return, which reads like a network fault rather than a slow disk.
	alignTimeout time.Duration

	// network is a moving estimate of how long a small frame spends between
	// the nodes: its circuit, less the compute every node reported. It is
	// what the planner prices a session's links at, measured as the session
	// runs, so the head can reconsider its drafter when the links change.
	netMu   sync.Mutex
	network time.Duration
}

// networkFrameMax is the most positions a frame can carry and still be timed
// as a round rather than a prefill: a verification round's, of any depth the
// runtime drafts to. Its extra bytes are part of what a round pays the links.
const networkFrameMax = 32

// Network is the moving estimate of a round's time on the links, zero until
// one has been measured.
func (r *RingModel) Network() time.Duration {
	r.netMu.Lock()
	defer r.netMu.Unlock()
	return r.network
}

// The two deadlines a ring frame can be given, which are not the same wait.
//
// circuitDeadline bounds a decode circuit. A ring has no reply path, so a node
// that dies mid-frame would hang the request forever; five minutes is far
// beyond anything a working ring takes for one token.
//
// alignDeadline bounds the first frame. Alignment travels the whole ring before
// anything else does, so it waits on every member having finished loading its
// shard -- and a member pulling thirteen gigabytes over a domestic link is not
// dead, it is working. Held to the circuit's five minutes, a qwen3-32b session
// died reporting "circuit 1 did not return within 5m0s", which reads as a
// broken ring rather than a slow one and was recorded as the allocation being
// unservable on the fleet.
const (
	circuitDeadline = 5 * time.Minute
	alignDeadline   = 30 * time.Minute
)

// StageInfo describes a node downstream, for reporting rather than for running.
type StageInfo struct {
	Name      string
	Blocks    string
	Address   string
	Role      string
	Simulated time.Duration
}

var (
	_ base.Model = (*RingModel)(nil)

	// A ring holds cache state on every node, so the runner must be told to
	// stop reusing prefixes it can only rewind on one of them.
	_ base.Distributed   = (*RingModel)(nil)
	_ base.Resumable     = (*RingModel)(nil)
	_ base.PromptChunker = (*RingModel)(nil)

	// Its forward splits into sending and awaiting, so a speculating runner
	// can draft while a frame is in flight.
	_ base.Dispatcher = (*RingModel)(nil)
)

// NewRingModel composes the head with the ring it dispatches into.
func NewRingModel(local *Shard, next *ring.Link, ret *ring.RingReturn, stages []StageInfo) (*RingModel, error) {
	if local == nil {
		return nil, fmt.Errorf("agent: ring needs a local head shard")
	}
	if !local.Assignment.Role.IsHead() {
		return nil, fmt.Errorf("agent: local shard %s is not the head", local.Blocks())
	}
	if next == nil || ret == nil {
		return nil, fmt.Errorf("agent: ring needs both a next link and a return listener")
	}
	return &RingModel{
		local: local, next: next, ret: ret, stages: stages,
		timeout:      circuitDeadline,
		alignTimeout: alignDeadline,
	}, nil
}

// Trace attaches a recorder. Per-request recorders are derived from it.
func (r *RingModel) Trace(rec *trace.Recorder) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.rec = rec
	r.recs = map[string]*trace.Recorder{}
}

// recorderFor is the recorder for one request, made on first sight of it.
//
// The name is the sequence the ring already carries end to end (wire.Request's
// own Request field), so the trace agrees with what every node calls the work
// without anything new having to travel.
func (r *RingModel) recorderFor(sequence string) *trace.Recorder {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.rec == nil {
		return nil
	}
	if rec, ok := r.recs[sequence]; ok {
		return rec
	}
	rec := r.rec.For(sequence)
	r.recs[sequence] = rec
	return rec
}

// forgetRecorder drops a finished request's recorder.
//
// Without this the map is a leak with the lifetime of the process: a node that
// serves thousands of requests would hold a recorder for every one of them.
// Release is the one place a request is known to be over, which is why the
// bookkeeping lives on the same call.
func (r *RingModel) forgetRecorder(sequence string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.recs, sequence)
}

// Stages describes the nodes downstream.
func (r *RingModel) Stages() []StageInfo { return r.stages }

// Blocks is the head's own range.
func (r *RingModel) Blocks() shard.Range { return r.local.Blocks() }

// Forward runs the head's blocks and sends the result round the ring.
//
// The head times the whole circuit on its own clock and every node reports its
// own compute on its own. Subtracting one from the other gives the time
// genuinely in flight, without any comparison between clocks.
func (r *RingModel) Forward(b *batch.Batch, caches []cache.Cache) (hidden, auxHidden *mlx.Array) {
	await, err := r.Dispatch(b)
	if err != nil {
		slog.Error("ring: dispatch failed", "error", err)
		return nil, nil
	}
	return await()
}

// Dispatch runs the head's blocks and sends the frame, returning a function
// that waits for it to come back round. Forward is the two back to back; a
// caller with work for the time the frame is in flight does it in between.
func (r *RingModel) Dispatch(b *batch.Batch) (func() (hidden, auxHidden *mlx.Array), error) {
	phase, token, chunk := classify(b)

	// The request whose frame the head expects to send after this one, stamped
	// on the frame for the nodes and told to the head's own blocks.
	next := r.nextAfter(b.Sequence)
	r.local.Hint(b.Sequence, next)

	// One hop for the head's own blocks and the serialize that follows: they
	// are a single piece of GPU work.
	started := time.Now()
	dtype, shape, payload, err := r.local.ForwardSerialized(b.Sequence, b)
	if err != nil {
		return nil, fmt.Errorf("ring: head forward failed: %w", err)
	}
	headCompute := time.Since(started)
	r.recorderFor(b.Sequence).Record(trace.Phase(phase), trace.KindCompute, headCompute,
		trace.Token(token), trace.Chunk(chunk))

	req := wire.Request{
		Request: b.Sequence,
		Phase:   phase, Token: token, Chunk: chunk,
		ReturnLast: b.LastOnly,
		DType:      dtype.String(), Shape: shape,
		SeqOffsets: b.SeqOffsets, SeqQueryLens: b.SeqQueryLens,
		Seq:  r.seq.Add(1),
		Next: next,
	}
	if r.compress != "" && b.LastOnly {
		// A prompt chunk, whose bytes are its cost on every link; decode and
		// verification frames are small and travel exactly.
		req.Compress = r.compress
		payload = wire.Encode(&req, payload)
	}
	r.track(req.Seq, b.Sequence)

	// The circuit is awaited outside any hop. This is the whole point of the
	// arrangement: the frame spends most of its life on the network, and
	// holding the GPU through that would idle the very thing being held. The
	// measured window still opens at `started`, before the head's blocks ran,
	// because the head's compute is counted in the circuit's total.
	wait, err := r.send(req, payload)
	if err != nil {
		r.untrack(req.Seq)
		return nil, err
	}

	return func() (*mlx.Array, *mlx.Array) {
		out, err := r.await(req, wait, len(payload), headCompute, started, r.timeout)
		r.untrack(req.Seq)
		if err == nil {
			err = r.agreed(req, out.Req)
		}
		if err != nil {
			slog.Error("ring: circuit failed", "error", err)
			return nil, nil
		}

		// The second hop. rebuild validates the dtype and the payload size
		// before it reinterprets anything, which is worth keeping: a wrong
		// dtype does not fail, it silently reads the bytes as the wrong numbers.
		var h *mlx.Array
		if err := r.local.OnThread(b.Sequence, func() error {
			payload, err := wire.Decode(&out.Req, out.Payload)
			if err != nil {
				return err
			}
			h, err = rebuild(out.Req, payload)
			return err
		}); err != nil {
			slog.Error("ring: could not rebuild the ring.Returned hidden state", "error", err)
			return nil, nil
		}
		return h, h
	}, nil
}

// How a prompt crosses the ring.
//
// A prompt chunk is one frame, and a link carries frames in the order they
// were sent, so a short prompt that arrives behind a long one waits for
// whatever of it is already queued. In the first alpha that was a whole
// 2048-token chunk: twenty-token prompts waited fourteen seconds. So a split
// model sends a prompt in chunks that each take about promptChunkTime on its
// slowest link, and a short prompt waits for a chunk or two rather than the
// prompt. Another request's decode frames queue behind the same chunks, which
// is why a chunk is a quarter of a second and not more.
//
// Sent one at a time, every chunk would also wait for the last to come all the
// way back, and a long prompt would pay a circuit's latency per chunk. So a
// few are in flight at once, up to one a link but no more than three, which
// keeps the links busy with different chunks without queueing much on any.
// Each node takes them in the order they arrive, so its caches grow in order
// whatever is in flight.
const (
	promptChunkTime  = 250 * time.Millisecond
	promptChunkFirst = 64 // before any link has been measured
	promptChunkMin   = 32
	promptChunkMax   = 1024
)

// learnPromptLinks folds a prompt chunk's measurements into what the next
// chunk is sized by: the slowest link's rate in bytes a second, the bytes a
// token cost on the wire, and how many links the chunk crossed.
func (r *RingModel) learnPromptLinks(rate, perToken float64, links int) {
	r.promptMu.Lock()
	defer r.promptMu.Unlock()
	if r.promptRate == 0 {
		r.promptRate, r.promptPerToken = rate, perToken
	} else {
		r.promptRate = (3*r.promptRate + rate) / 4
		r.promptPerToken = (3*r.promptPerToken + perToken) / 4
	}
	r.promptLinks = links
}

// PromptChunk is how many tokens of a prompt to send in one frame.
func (r *RingModel) PromptChunk() int {
	r.promptMu.Lock()
	defer r.promptMu.Unlock()
	return promptChunkFor(r.promptRate, r.promptPerToken)
}

func promptChunkFor(rate, perToken float64) int {
	if rate <= 0 || perToken <= 0 {
		return promptChunkFirst
	}
	n := int(rate*promptChunkTime.Seconds()/perToken) / 16 * 16
	return max(promptChunkMin, min(promptChunkMax, n))
}

// PromptWindow is how many of a prompt's chunks to have in flight at once.
func (r *RingModel) PromptWindow() int {
	r.promptMu.Lock()
	defer r.promptMu.Unlock()
	if r.promptLinks == 0 {
		return 2
	}
	return max(2, min(3, r.promptLinks))
}

// agreed checks that a prompt chunk left every node's caches where it should
// have: at the chunk's start plus its length.
//
// A request that resumes a kept one starts its first chunk part way in, and
// each node rewinds to there. A node whose caches held less than that cannot,
// and would append the chunk after a gap; its output is fluent and wrong.
// Prompt chunks are the frames to check because a request sends its next one
// only once the last is back, so every offset involved has settled. A short
// one, such as the few tokens of a resumed turn, is known by ReturnLast, which
// only a prompt chunk carries.
func (r *RingModel) agreed(sent, back wire.Request) error {
	prompt := sent.ReturnLast || (len(sent.Shape) >= 2 && sent.Shape[1] > networkFrameMax)
	if !prompt || len(sent.SeqOffsets) == 0 || len(sent.SeqQueryLens) == 0 {
		return nil
	}
	// The head may be ahead: it runs its blocks on the next chunk as soon as
	// this one is sent (base.PromptChunker). Behind would be a lost chunk.
	want := int(sent.SeqOffsets[0]) + int(sent.SeqQueryLens[0])
	if head := r.local.Offset(sent.Request); head < want {
		return fmt.Errorf("agent: the head's caches rest at %d after a chunk that ends at %d", head, want)
	}
	for _, s := range back.Reports {
		if s.CacheOffset != want {
			return fmt.Errorf("agent: node %s's caches rest at %d after a chunk that ends at %d", s.Node, s.CacheOffset, want)
		}
	}
	return nil
}

// circuit dispatches a frame and waits for it to come back round, recording
// what the trip cost.
// began marks when the work being attributed to this circuit started. Forward
// passes the moment before the head ran its own blocks, so that head compute
// falls inside the window it is counted against; callers with no local compute
// to account for pass the zero time and are measured from dispatch.
func (r *RingModel) circuit(req wire.Request, payload []byte, headCompute time.Duration, began time.Time, deadline time.Duration) (ring.Returned, error) {
	if began.IsZero() {
		began = time.Now()
	}
	wait, err := r.send(req, payload)
	if err != nil {
		return ring.Returned{}, err
	}
	return r.await(req, wait, len(payload), headCompute, began, deadline)
}

// nextAfter names the request of the oldest frame in flight other than this
// one's, which is the next to come back and so the next the head will send;
// empty when no other request has a frame out.
func (r *RingModel) nextAfter(sequence string) string {
	r.inflightMu.Lock()
	defer r.inflightMu.Unlock()
	var oldest uint64
	next := ""
	for seq, name := range r.inflight {
		if name != sequence && (next == "" || seq < oldest) {
			oldest, next = seq, name
		}
	}
	return next
}

func (r *RingModel) track(seq uint64, sequence string) {
	r.inflightMu.Lock()
	defer r.inflightMu.Unlock()
	if r.inflight == nil {
		r.inflight = map[uint64]string{}
	}
	r.inflight[seq] = sequence
}

func (r *RingModel) untrack(seq uint64) {
	r.inflightMu.Lock()
	defer r.inflightMu.Unlock()
	delete(r.inflight, seq)
}

// send registers for a frame's return and dispatches it.
func (r *RingModel) send(req wire.Request, payload []byte) (<-chan ring.Returned, error) {
	// Register before dispatching: a fast ring can deliver before a later
	// registration would have been made.
	wait := r.ret.Expect(req.Seq)
	if err := r.next.Send(req, payload); err != nil {
		r.ret.Forget(req.Seq)
		return nil, err
	}
	return wait, nil
}

// await waits for a dispatched frame to come back round and records the trip.
func (r *RingModel) await(req wire.Request, wait <-chan ring.Returned, bytes int, headCompute time.Duration, began time.Time, deadline time.Duration) (ring.Returned, error) {
	select {
	case out := <-wait:
		elapsed := time.Since(began)
		r.report(req, out.Req, elapsed, headCompute, bytes)
		if req.ReturnLast || (len(req.Shape) >= 2 && req.Shape[1] > networkFrameMax) {
			r.reportPrompt(req, out, elapsed, headCompute, bytes)
		}
		return out, out.Err

	case <-r.next.Gone():
		// A frame already on its way may still arrive, but one sent into a
		// link that has gone cannot, and no later one will get further.
		r.ret.Forget(req.Seq)
		return ring.Returned{}, fmt.Errorf("agent: circuit %d cannot return: %w", req.Seq, r.next.Err())

	case <-time.After(deadline):
		r.ret.Forget(req.Seq)
		return ring.Returned{}, fmt.Errorf("agent: circuit %d did not return within %s", req.Seq, deadline)
	}
}

// report records what the circuit cost, split between what nodes said they
// spent and what was left over.
func (r *RingModel) report(sent, back wire.Request, elapsed time.Duration, headCompute time.Duration, bytes int) {
	compute := back.TotalCompute() + headCompute

	// The head's own outgoing link is not in the frame's reports — nothing
	// appends on its behalf — so it is added here. Without it the circuit
	// would appear to have one fewer leg than it has.
	simulated := back.TotalSimulated() + r.next.Simulated()

	// Time on the wire is whatever the circuit took that no node claimed. It is
	// derived by Hop.InFlight from the two durations recorded below rather than
	// computed here, so there is one definition of it; this only checks the
	// subtraction is possible.
	//
	// Every node measured itself on its own clock and the head measured the
	// whole window on its own, so more compute than circuit means work is being
	// charged to a window that did not contain it. That is an instrumentation
	// fault rather than a fast network, and silence would let it reach a result.
	if compute > elapsed {
		slog.Warn("ring: nodes reported more compute than the circuit lasted",
			"circuit", elapsed, "reported_compute", compute, "phase", sent.Phase)
	} else if len(sent.Shape) >= 2 && sent.Shape[1] <= networkFrameMax {
		r.netMu.Lock()
		if away := elapsed - compute; r.network == 0 {
			r.network = away
		} else {
			r.network = (7*r.network + away) / 8
		}
		r.netMu.Unlock()
	}

	// Attributed to the request the frame belongs to, not to the node. The two
	// were the same thing while there was one recorder, which is exactly how a
	// session's five answers came to be summarised as one.
	r.recorderFor(sent.Request).RecordHop(trace.Hop{
		To:    "ring",
		Phase: trace.Phase(sent.Phase),
		Token: sent.Token, Chunk: sent.Chunk,
		RoundTrip:      elapsed,
		RemoteDuration: compute,
		Simulated:      simulated,
		Symmetric:      true,
		Bytes:          int64(bytes),
		Stages:         r.stageDurations(sent.Request, back, headCompute),
	})
}

// reportPrompt says what a prompt chunk's circuit cost, link by link, at Info
// so a test studied from its telemetry has it. A prompt chunk is megabytes, so
// unlike a round its time is the links' rates rather than their latency, and
// each receiver timed its own arrival (wire.StageReport.Received): the slowest
// link is the one to look at.
func (r *RingModel) reportPrompt(sent wire.Request, back ring.Returned, elapsed, headCompute time.Duration, bytes int) {
	type link struct {
		from, to string
		bytes    int
		took     time.Duration
	}
	from := r.local.Blocks().String()
	var links []link
	compute := headCompute
	for i, s := range back.Req.Reports {
		b := s.ReceivedBytes
		if i == 0 {
			b = bytes
		}
		links = append(links, link{from: from, to: s.Node, bytes: b, took: s.Received})
		compute += s.Compute
		from = s.Node
	}
	links = append(links, link{from: from, to: r.local.Blocks().String(), bytes: len(back.Payload), took: back.Received})

	var desc []string
	slowest := -1.0
	for _, l := range links {
		rate := 0.0
		if l.took > 0 {
			rate = float64(l.bytes) / 1000 / l.took.Seconds()
		}
		if l.bytes >= 16<<10 && rate > 0 && (slowest < 0 || rate < slowest) {
			slowest = rate
		}
		desc = append(desc, fmt.Sprintf("%s->%s %dKB in %dms", l.from, l.to, l.bytes/1000, l.took.Milliseconds()))
	}
	if slowest > 0 {
		r.learnPromptLinks(slowest*1000, float64(bytes)/float64(sent.Shape[1]), len(links))
	}
	slog.Info("ring: prompt chunk went round",
		"request", sent.Request, "tokens", sent.Shape[1],
		"circuit_ms", elapsed.Milliseconds(), "compute_ms", compute.Milliseconds(),
		"sent_bytes", bytes, "returned_bytes", len(back.Payload),
		"slowest_link_kbps", math.Round(slowest), "links", strings.Join(desc, "; "))
}

// stageDurations renders the circuit node by node, head first, so a reader can
// follow the frame the way it actually travelled.
func (r *RingModel) stageDurations(sequence string, req wire.Request, headCompute time.Duration) []trace.StageTime {
	out := make([]trace.StageTime, 0, len(req.Reports)+1)
	out = append(out, trace.StageTime{
		Node:        r.local.Blocks().String(),
		Compute:     headCompute,
		Simulated:   r.next.Simulated(),
		CacheOffset: r.local.Offset(sequence),
	})
	for _, s := range req.Reports {
		out = append(out, trace.StageTime{
			Node: s.Node, Compute: s.Compute, Simulated: s.Simulated, CacheOffset: s.CacheOffset,
		})
	}
	return out
}

// Unembed projects to logits on the head, which owns the output projection.
//
// The owner comes from the hidden state rather than from a parameter: it was
// created by this request's hop and carries that, which keeps base.Model's
// signature free of a concept only split models have.
func (r *RingModel) Unembed(x *mlx.Array) *mlx.Array {
	out, err := r.local.Unembed(mlx.OwnerOf(x), x)
	if err != nil {
		slog.Error("ring: unembed failed", "error", err)
		return nil
	}
	return out
}

// LoadWeights has no meaning for a composed model; see PipelineModel.
func (r *RingModel) LoadWeights(map[string]*mlx.Array) error {
	return fmt.Errorf("agent: a ring is composed from loaded shards, not loaded from tensors")
}

// NewCaches returns the head's. Every other node keeps its own.
func (r *RingModel) NewCaches() []cache.Cache { return r.local.Model.NewCaches() }

// Tokenizer returns the head's.
func (r *RingModel) Tokenizer() *tokenizer.Tokenizer { return r.local.Model.Tokenizer() }

// MaxContextLength is the model's, identical on every node.
func (r *RingModel) MaxContextLength() int { return r.local.Model.MaxContextLength() }

// Align sends an alignment frame round the ring and checks every node agrees
// on where its caches rest.
//
// Alignment travels the same path as everything else rather than over a
// side-channel, so it cannot take a different route and reach a different
// conclusion. If any node disagrees, a second frame goes round telling all of
// them to reset: not every cache kind can rewind, so reprocessing is the
// fallback that always works.
func (r *RingModel) Align() error {
	// Say so while it waits. Alignment is the first frame to travel the whole
	// ring, so it is the first thing that can stall on a node still loading its
	// shard -- which on a large model is many minutes of legitimate waiting,
	// and is bounded by alignTimeout rather than by what a decode circuit gets.
	// Five minutes was not enough for a thirteen gigabyte shard arriving over a
	// domestic link, and the session died reporting a circuit that did not
	// return -- which reads as a broken ring rather than a slow one.
	//
	// What went wrong was not the waiting but the silence: a session that has
	// printed nothing for four minutes is indistinguishable from one that has
	// hung, and was reported as hung. So it reports what it is waiting for, and
	// a stall becomes something a person can read rather than guess at.
	defer waiting("closing the ring", 10*time.Second)()

	out, err := r.circuit(wire.Request{
		Request: wire.AlignSequence,
		Phase:   wire.PhaseAlign, Token: -1, Chunk: -1, Seq: r.seq.Add(1),
	}, nil, 0, time.Time{}, r.alignTimeout)
	if err != nil {
		return err
	}

	offset, agreed := out.Req.OffsetsAgree()
	if agreed && offset == r.local.Offset(wire.AlignSequence) {
		return nil
	}

	slog.Warn("ring: cache offsets disagree; flushing every node",
		"head", r.local.Offset(wire.AlignSequence), "ring", offset)
	r.recorderFor(wire.AlignSequence).Record(trace.PhaseAlign, trace.KindCompute, 0,
		trace.Note("offsets diverged; flushing every node"))

	return r.Reset()
}

// Offset is how far a request's caches rest on the head, which every node
// matches once the request's frames are back.
func (r *RingModel) Offset(sequence string) int { return r.local.Offset(sequence) }

// RewindsAnywhere reports whether the model's caches are all plain key-value
// caches, which roll back to any earlier position. Every node runs the same
// architecture, so the head's caches speak for the ring's.
func (r *RingModel) RewindsAnywhere() bool {
	r.rewindOnce.Do(func() {
		r.rewinds = true
		for _, c := range r.local.Model.NewCaches() {
			if _, plain := c.(*cache.KVCache); c != nil && !plain {
				r.rewinds = false
			}
		}
	})
	return r.rewinds
}

// Compress has prompt chunks travel in an encoding every node in the ring
// reads (wire.Encodings), or as they are when encoding is empty. Set before
// the first request.
func (r *RingModel) Compress(encoding string) { r.compress = encoding }

// Release frees the cache state a finished request left on every node.
//
// Nothing else frees it. A node learns a request is over only by being told,
// so a generation that ended — normally, cancelled, or abandoned — must say so
// or its keys and values stay resident for the life of the process.
func (r *RingModel) Release(sequence string) error {
	if sequence == "" || sequence == wire.AlignSequence {
		return fmt.Errorf("agent: refusing to release %q, which is not a request", sequence)
	}
	if err := r.local.Release(sequence); err != nil {
		return err
	}
	defer r.forgetRecorder(sequence)
	_, err := r.circuit(wire.Request{
		Request: sequence,
		Phase:   wire.PhaseAlign, Token: -1, Chunk: -1, Reset: true, Seq: r.seq.Add(1),
	}, nil, 0, time.Time{}, r.timeout)
	return err
}

// Reset clears cache state everywhere.
func (r *RingModel) Reset() error {
	if err := r.local.Reset(); err != nil {
		return err
	}
	_, err := r.circuit(wire.Request{
		Request: wire.AlignSequence,
		Phase:   wire.PhaseAlign, Token: -1, Chunk: -1, Reset: true, Seq: r.seq.Add(1),
	}, nil, 0, time.Time{}, r.alignTimeout)
	return err
}

// rebuild turns a ring.Returned frame back into an array on the caller's thread.
func rebuild(req wire.Request, payload []byte) (*mlx.Array, error) {
	var dtype mlx.DType
	if err := dtype.UnmarshalJSON([]byte(`"` + req.DType + `"`)); err != nil {
		return nil, fmt.Errorf("agent: ring ring.Returned unknown dtype %q", req.DType)
	}
	want, ok := wire.PayloadSize(req.Shape, dtype.ItemSize())
	if !ok || want != len(payload) {
		return nil, fmt.Errorf("agent: ring ring.Returned %d bytes for shape %v of %v", len(payload), req.Shape, dtype)
	}
	return mlx.FromBytes(payload, dtype, req.Shape...)
}

package agent

import (
	"fmt"
	"log/slog"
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

	// rec is the node's recorder, and recs holds one derived from it per
	// request. A node outlives every request it serves, so a single recorder
	// would stamp them all with one name and leave a reader unable to tell five
	// answers apart from one long one.
	rec  *trace.Recorder
	mu   sync.Mutex
	recs map[string]*trace.Recorder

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
	_ base.Distributed = (*RingModel)(nil)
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
	phase, token, chunk := classify(b)

	// One hop for the head's own blocks and the serialize that follows: they
	// are a single piece of GPU work.
	started := time.Now()
	dtype, shape, payload, err := r.local.ForwardSerialized(b.Sequence, b)
	if err != nil {
		slog.Error("ring: head forward failed", "error", err)
		return nil, nil
	}
	headCompute := time.Since(started)
	r.recorderFor(b.Sequence).Record(trace.Phase(phase), trace.KindCompute, headCompute,
		trace.Token(token), trace.Chunk(chunk))

	req := wire.Request{
		Request: b.Sequence,
		Phase:   phase, Token: token, Chunk: chunk,
		DType: dtype.String(), Shape: shape,
		SeqOffsets: b.SeqOffsets, SeqQueryLens: b.SeqQueryLens,
		Seq: r.seq.Add(1),
	}

	// The circuit is awaited here, between the hops and outside both. This is
	// the whole point of the arrangement: the frame spends most of its life on
	// the network, and holding the GPU through that would idle the very thing
	// being held. The measured window still opens at `started`, before the
	// head's blocks ran, because the head's compute is counted in the circuit's
	// total.
	out, err := r.circuit(req, payload, headCompute, started, r.timeout)
	if err != nil {
		slog.Error("ring: circuit failed", "error", err)
		return nil, nil
	}

	// The second hop. rebuild validates the dtype and the payload size before
	// it reinterprets anything, which is worth keeping: a wrong dtype does not
	// fail, it silently reads the bytes as the wrong numbers.
	var h *mlx.Array
	if err := r.local.OnThread(b.Sequence, func() error {
		var err error
		h, err = rebuild(out.Req, out.Payload)
		return err
	}); err != nil {
		slog.Error("ring: could not rebuild the ring.Returned hidden state", "error", err)
		return nil, nil
	}
	return h, h
}

// circuit dispatches a frame and waits for it to come back round, recording
// what the trip cost.
// began marks when the work being attributed to this circuit started. Forward
// passes the moment before the head ran its own blocks, so that head compute
// falls inside the window it is counted against; callers with no local compute
// to account for pass the zero time and are measured from dispatch.
func (r *RingModel) circuit(req wire.Request, payload []byte, headCompute time.Duration, began time.Time, deadline time.Duration) (ring.Returned, error) {
	// Register before dispatching: a fast ring can deliver before a later
	// registration would have been made.
	wait := r.ret.Expect(req.Seq)

	if began.IsZero() {
		began = time.Now()
	}
	if err := r.next.Send(req, payload); err != nil {
		r.ret.Forget(req.Seq)
		return ring.Returned{}, err
	}

	select {
	case out := <-wait:
		elapsed := time.Since(began)
		r.report(req, out.Req, elapsed, headCompute, len(payload))
		return out, out.Err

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

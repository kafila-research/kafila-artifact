package mlxrunner

import (
	"context"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	sampler "github.com/ollama/ollama/x/mlxrunner/sample"
)

// draftSession proposes speculative tokens for one request, learning the
// conversation through the committed-stream reports.
type draftSession interface {
	// propose returns up to maxTokens draft tokens with their proposal
	// distributions, or nil to decode this round plainly.
	propose(current *mlx.Array, maxTokens int) *draftCandidates

	// committed reports a run of tokens committed to the target caches:
	// tokens[i] sits at slot position+i and hiddens row i is the target
	// hidden state at that slot. Runs arrive in slot order — prefill
	// chunks, the decode seed, then each round's validated tokens. media is
	// the run's manifest (feature-bearing for items the run overlaps), valid
	// only for the call; a session that defers its forward pins what it
	// keeps. Nil outside prefill.
	committed(tokens, hiddens *mlx.Array, position int, media []batch.MediaItem)

	// settle completes any open frontier pair with next — the token after
	// the last committed slot — and writes buffered reports through,
	// leveling the draft caches with the target caches.
	settle(next *mlx.Array)

	close()
}

// speculation is the persistent speculative-decoding subsystem of a Runner —
// one per loaded model, holding everything that outlives a request: the draft
// model, the target-cache partition, and the depth state learned across
// requests so each request starts at the proven-out depth. Each request opens a
// short-lived speculationSession cursor over it; nothing here is rebuilt per request. A
// nil *speculation means the checkpoint ships no draft head, so every request
// decodes plainly.
type speculation struct {
	r     *Runner
	draft base.DraftModel

	// targets are the model's cache slots, which speculation snapshots and
	// rolls back; draftKV are the drafter's. Both are built at load and
	// never change.
	targets []cache.Cache
	draftKV []cache.Cache

	// drafter is the persistent half of the drafting machinery; each
	// request's session comes from drafter.open.
	drafter drafter

	// depth selects each request's draft length and owns the cost/acceptance
	// models and probe cadence it learns across requests.
	depth *depthController

	// record, when set, is handed each request's counts as it ends, for the
	// planner's next session (Runner.RecordDrafting).
	record func(session.Tally)

	// retired is set when the head stops drafting with this drafter, before
	// its weights are unloaded; from then on its requests draft nothing, and
	// every hop that would use the drafter checks it first. successor is the
	// speculation they move to at their next round, once the head holds its
	// next drafter; nil while it loads, or where the head holds none.
	retired   atomic.Bool
	successor atomic.Pointer[speculation]
}

// historied is a drafting session whose record of the committed stream can be
// handed to another drafter's session, so a request can change drafters
// without its new drafter having missed anything.
type historied interface {
	committedStream() []int32
	adopt(stream []int32)
}

// preDrafter is a drafting session that can use the time a verification frame
// spends on the network to draft the round after it.
type preDrafter interface {
	preDraft(budget time.Duration)
}

// preDraftShare is the part of the expected lap pre-drafting may use. The frame
// returning while the drafter still holds the MLX thread delays the round, so
// the budget stops short of the lap.
const preDraftShare = 0.8

// drafter is the per-model half of a drafting implementation, opening each
// request's drafting session with the request's per-row layout state.
type drafter interface {
	open(layout []any, smp *sampler.Sampler) draftSession

	// draftLimit is the deepest draft this drafter can produce, 0 when nothing
	// bounds it. A depth past it is never measured, so the depth search must
	// not schedule one.
	draftLimit() int
}

// newSpeculation builds the speculative-decoding subsystem for a loaded model,
// or nil when the checkpoint ships no draft head.
func newSpeculation(r *Runner, draft base.DraftModel, targets, draftKV []cache.Cache) *speculation {
	if draft == nil {
		return nil
	}
	s := &speculation{r: r, draft: draft, targets: targets, draftKV: draftKV, depth: r.newDepth()}
	if bd, ok := draft.(base.BlockDraft); ok {
		s.drafter = newDFlashDrafter(s, bd)
	} else {
		s.drafter = newMTPDrafter(s)
	}
	s.depth.drafterLimit = s.drafter.draftLimit()
	return s
}

// newModelSpeculation builds speculation around a separate drafter model held
// whole on this machine. It is the only form a split model can use: the target's
// caches live on every node, so there are no local target caches to snapshot,
// and each stage rolls itself back when the next frame starts behind it
// (agent.Shard.rewind). A local model passes the caches its runner serves from,
// which speculation snapshots and rolls back as it does for any drafter; a split
// model passes none.
func newModelSpeculation(r *Runner, m base.Model, targets []cache.Cache) *speculation {
	s := &speculation{r: r, targets: targets, depth: r.newDepth()}
	s.drafter = newModelDrafter(s, m)
	// Verification frames go round a ring, so rounds can be taken apart and
	// priced as the planner prices them.
	_, s.depth.split = r.Model.(base.Dispatcher)
	return s
}

// speculationSession is the per-request cursor over the persistent speculation:
// it owns the drafter and runs the validate rounds. A nil session is a plain
// decode.
type speculationSession struct {
	spec    *speculation
	drafter draftSession
	enabled bool             // whether this request drafts; false parks (maintain-only)
	limit   int              // current draft length
	layout  []any            // the request's per-row layout state, stamped on every target forward
	seq     string           // the request's identity, stamped on every target forward
	sampler *sampler.Sampler // the request's own; see Request.sampler
	stats   specStats

	// Cost sampling: each round's wall time (start to next start, spanning the
	// next emit's sync) is attributed to its draft depth, marked clean when the
	// depth matches the previous round's, since batch-shape transitions
	// inflate it.
	lastRoundStart time.Time
	prevDrafts     int
	roundDrafts    int

	// part is the current round's time taken apart, as its hops run, and
	// busyAt what the MLX thread had worked when the round began.
	part   roundSample
	busyAt time.Duration
}

// open returns the speculation cursor for this request or nil when the model ships
// no draft head (a nil receiver), which decodes plainly.
func (s *speculation) open(request Request, layout []any) *speculationSession {
	if s == nil {
		return nil
	}
	d := s.drafter.open(layout, request.sampler)

	// Logprobs are not yet supported, so a logprobs request keeps a speculationSession
	// only to maintain a draft cache in lockstep (permanently parked).
	opts := request.SamplerOpts
	enabled := request.Grammar == nil && !opts.Logprobs && opts.TopLogprobs == 0

	spec := &speculationSession{spec: s, drafter: d, layout: layout, seq: request.Sequence, sampler: request.sampler, enabled: enabled, prevDrafts: -1, roundDrafts: -1}
	if enabled {
		spec.limit = s.depth.schedule()
		s.depth.join()
	}
	return spec
}

// beginRound records the previous round's cost sample (its wall time runs to
// this round's start) and starts timing the new one. A session that cannot
// draft records nothing: its parked rounds carry grammar or logprobs work
// that would skew the shared depth-0 cost.
func (s *speculationSession) beginRound() {
	if !s.enabled {
		return
	}
	now := time.Now()
	if !s.lastRoundStart.IsZero() && s.roundDrafts >= 0 {
		r := s.part
		r.drafts, r.wall = s.roundDrafts, now.Sub(s.lastRoundStart)
		r.clean = s.roundDrafts == s.prevDrafts
		r.head = s.spec.r.threadBusy() - s.busyAt
		s.spec.depth.observeCost(r)
		s.prevDrafts = s.roundDrafts
	}
	s.lastRoundStart = now
	s.part = roundSample{}
	s.busyAt = s.spec.r.threadBusy()
}

// endRound records a completed round's draft depth, proposal outcome, and the
// controller's next draft length. observed is the leading draft positions the
// acceptance model learns from: the full round, except an accepted EOS holds out
// positions past it (a terminator, not a target rejection).
func (s *speculationSession) endRound(drafted, accepted, observed int) {
	s.roundDrafts = drafted
	s.stats.maxDraft = max(s.stats.maxDraft, drafted)
	s.stats.recordRound(drafted)
	s.stats.iterations++
	s.stats.drafted += drafted
	s.stats.accepted += accepted
	if observed > 0 {
		agreed := min(accepted, observed)
		s.stats.agreed += agreed
		s.stats.trials += agreed
		if accepted < observed {
			s.stats.trials++
		}
	}
	if s.enabled {
		s.limit = s.spec.depth.observeRound(observed, accepted)
	}
}

// gpu runs one piece of this session's MLX work on the thread. On a split model
// the runner does not hold the thread for a whole request, so every MLX call
// goes through here and Forward, which waits on the ring, stays outside.
func (s *speculationSession) gpu(fn func() error) error {
	return s.hop(nil, fn)
}

// hop runs fn on the thread as gpu does, adding how long it waited for the
// thread to the round's wait and, when into is set, how long it ran to it.
func (s *speculationSession) hop(into *time.Duration, fn func() error) error {
	asked := time.Now()
	var began time.Time
	err := s.spec.r.gpu(context.Background(), s.seq, func() error {
		began = time.Now()
		return fn()
	})
	if !began.IsZero() {
		s.part.wait += began.Sub(asked)
		if into != nil {
			*into += time.Since(began)
		}
	}
	return err
}

// adopt hands the drafter a prompt's first tokens, which a request resuming a
// kept conversation does not send round the ring.
func (s *speculationSession) adopt(tokens []int32) {
	if s == nil || len(tokens) == 0 {
		return
	}
	if h, ok := s.drafter.(historied); ok {
		h.adopt(tokens)
	}
}

// readsHidden reports whether this request's drafter conditions on the
// target's hidden states, and so needs every position of a prompt chunk's.
// A drafter model of its own reads only tokens; draft heads (MTP, DFlash)
// read hidden states.
func (s *speculationSession) readsHidden() bool {
	if s == nil {
		return false
	}
	_, own := s.drafter.(*modelDraftSession)
	return !own
}

func (s *speculationSession) committed(tokens, hiddens *mlx.Array, position int, media []batch.MediaItem) {
	if s == nil {
		return
	}
	s.drafter.committed(tokens, hiddens, position, media)
}

// settle completes the drafter's open frontier pair with next and writes
// buffered reports through to the draft caches.
func (s *speculationSession) settle(next *mlx.Array) {
	if s == nil {
		return
	}
	s.drafter.settle(next)
}

func (s *speculationSession) close() {
	if s == nil {
		return
	}
	if s.enabled {
		s.spec.depth.leave()
	}
	s.flush()
	s.drafter.close()
}

// flush hands what this request saw of its drafter to the drafter's record,
// and starts the count again.
func (s *speculationSession) flush() {
	if record := s.spec.record; record != nil && s.stats.trials > 0 {
		t := session.Tally{Agreed: int64(s.stats.agreed), Trials: int64(s.stats.trials)}
		if p, ok := s.drafter.(preDraftCounter); ok {
			hits, tries := p.preDrafted()
			t.Hits, t.Tries = int64(hits), int64(tries)
			took, steps := p.stepTime()
			t.StepMicros, t.Steps = took.Microseconds(), int64(steps)
		}
		record(t)
	}
	s.stats.agreed, s.stats.trials = 0, 0
}

// follow moves the request off a retired drafter: to its successor, if the
// head holds one yet, with the request's history, or else to drafting nothing.
// It runs at a round's start, between rounds, where nothing of the old
// drafter's is in use.
func (s *speculationSession) follow() {
	for s.spec.retired.Load() {
		next := s.spec.successor.Load()
		if next == nil {
			s.limit = 0
			return
		}
		_ = s.gpu(func() error {
			s.flush()
			var stream []int32
			if h, ok := s.drafter.(historied); ok {
				stream = h.committedStream()
			}
			s.drafter.close()
			s.drafter = next.drafter.open(s.layout, s.sampler)
			if h, ok := s.drafter.(historied); ok {
				h.adopt(stream)
			}
			return nil
		})
		if s.enabled {
			s.spec.depth.leave()
			next.depth.join()
		}
		s.spec = next
		s.limit = 0
		if s.enabled {
			s.limit = next.depth.schedule()
		}
		// The first round on the new drafter starts its cost sampling afresh.
		s.lastRoundStart, s.prevDrafts, s.roundDrafts = time.Time{}, -1, -1
		s.part = roundSample{}
	}
}

// preDraftCounter is a draft session that pre-drafts and can say how often the
// next round found its draft already made, and what its draft steps took.
type preDraftCounter interface {
	preDrafted() (hits, tries int)
	stepTime() (time.Duration, int)
}

// speculativeDecoder decodes one speculative round per call: the engine
// forwards the current token (emitted by the previous call, so a token that
// ends generation is never forwarded) fused with the drafter's proposals,
// returning the round's accepted tokens followed by the next token. The seed
// primes current and is never returned. While the engine cannot draft (parked
// at depth zero, or nothing committed to propose from) calls delegate to an
// inner pipelined decoder at plain decode speed.
type speculativeDecoder struct {
	s        *speculationSession
	position int
	current  sampler.Result    // emitted (or the seed), not yet forwarded
	inner    *pipelinedDecoder // pipelines plain tokens while parked; nil while drafting
	// grammar reaches sampling through the parked inner decoder; a
	// constrained session never drafts.
	grammar *grammar
}

// decoder returns the decoder for this engine's session. A speculationSession that
// cannot draft (a grammar, logprobs) has no depth controller and permanently
// parks, running the inner pipelined decoder whose reports keep the draft KV level.
func (s *speculationSession) decoder(seed *mlx.Array, position int, grammar *grammar) decoder {
	current := sampler.Result{Token: seed}
	mlx.Pin(current.Arrays()...)
	return &speculativeDecoder{s: s, position: position, current: current, grammar: grammar}
}

func (st *speculativeDecoder) next(remaining int) ([]sampler.Result, error) {
	// A drafter the head has let go of is followed to the next one first.
	if st.s.spec.retired.Load() {
		st.s.follow()
	}
	// Route: end a parked stretch by emitting the inner sample, draft on a
	// positive length and a primed drafter, else decode parked.
	var results []sampler.Result
	if s := st.s; st.inner != nil && s.limit > 0 {
		results = st.resume()
	} else {
		s.beginRound()
		var candidates *draftCandidates
		if s.limit > 0 {
			// A round emits the accepted drafts plus one more token (the bonus
			// or residual), so cap the draft one below the remaining budget to
			// land that extra token within it rather than overshooting. At
			// remaining 1 the cap is 0 and the last token decodes plainly.
			before := s.part.propose
			_ = s.hop(&s.part.propose, func() error {
				// Checked on the thread, which the unload that follows a
				// retirement also runs on: past this, the weights are there.
				if !s.spec.retired.Load() {
					candidates = s.drafter.propose(st.current.Token, min(s.limit, remaining-1))
				}
				return nil
			})
			if candidates != nil {
				s.spec.depth.observeProposal(candidates.tokens.Dim(1), candidates.preDrafted, candidates.fed, s.part.propose-before)
			}
		}
		var accepted, observed int
		var err error
		if candidates == nil {
			results, err = st.park(remaining)
		} else {
			// candidates stays pinned across accept's internal sweep and the
			// draft-count read below; accept pins only its own intermediates.
			mlx.Pin(candidates.tokens)
			defer mlx.Unpin(candidates.tokens)
			results, accepted, observed, err = st.s.accept(&st.position, st.current, candidates)
		}
		if err != nil {
			return nil, err
		}
		drafted := 0
		if candidates != nil {
			drafted = candidates.tokens.Dim(1)
		}
		s.endRound(drafted, accepted, observed)
	}

	st.advance(results[len(results)-1])
	return results, nil
}

// advance retires the last returned token as the next call's current, pinned
// across the sweeps the next call runs before reading it. Nothing is forced here.
func (st *speculativeDecoder) advance(next sampler.Result) {
	mlx.Pin(next.Arrays()...)
	mlx.Unpin(st.current.Arrays()...)
	st.current = next
}

// resume ends a parked stretch: the inner decoder's in-flight sample (sampled
// but never forwarded) is exactly the current token a drafting round expects,
// so emit it and let the next call draft from it.
func (st *speculativeDecoder) resume() []sampler.Result {
	next, position := st.inner.drain()
	st.position = position
	st.inner.close()
	st.inner = nil
	// The drained emission counts as one more plain round, but no round spans
	// this call, so the next beginRound attributes no cost.
	st.s.stats.recordRound(0)
	st.s.stats.iterations++
	st.s.roundDrafts = -1
	return next
}

// park decodes one pipelined plain token while the engine cannot draft. Each
// is a depth-0 round in the controller's accounting, and the inner decoder's
// reports keep the drafter primed and maintained.
func (st *speculativeDecoder) park(remaining int) ([]sampler.Result, error) {
	s := st.s
	if st.inner == nil {
		// The seed is made in this request's hop, like every other array it
		// uses. Made outside one, it took whichever owner the MLX thread held
		// at that moment, which with several requests in flight was another
		// request; that request's next sweep freed it, and the drafter read a
		// boolean mask where the token had been ("Ints requires DTypeInt32,
		// got BOOL"), four requests at a time on a LAN, where the drafter
		// parks most.
		var seed *mlx.Array
		_ = s.gpu(func() error {
			seed = st.current.Token.ExpandDims(-1)
			return nil
		})
		st.inner = s.spec.r.pipelinedDecoder(s.seq, s.sampler, s, s.spec.targets, seed, st.position, s.layout, st.grammar)
	}
	return st.inner.next(remaining)
}

// drain surrenders the inner decoder's undelivered sample while parked; a
// drafting decoder has already delivered everything it sampled.
func (st *speculativeDecoder) drain() ([]sampler.Result, int) {
	if st.inner != nil {
		return st.inner.drain()
	}
	return nil, st.position
}

func (st *speculativeDecoder) close() {
	if st.inner != nil {
		// Ended while parked: the inner decoder's close settles the drafter
		// with its in-flight sample.
		st.inner.close()
	} else {
		// The final token was emitted but never forwarded; its report settles
		// the drafter level with the caches' resting offset.
		st.s.settle(st.current.Token)
	}
	mlx.Unpin(st.current.Arrays()...)
	st.s.logStats()
}

// draftCandidates is one round's draft tokens and the proposal distribution
// each was sampled from, weighed against the target during acceptance.
type draftCandidates struct {
	tokens *mlx.Array
	dist   sampler.Distribution

	// deterministic marks a draft proposed with certainty, whose proposal
	// distribution is a point mass on each token. dist is unset and accept
	// builds the point mass in the target distribution's layout.
	deterministic bool

	// preDrafted marks a draft made while the previous frame was away, which
	// cost the round nothing to propose.
	preDrafted bool
	// fed is how many tokens the drafter was fed before drafting this, when
	// it drafted it then; a prefill's worth says the proposal's time was not
	// all draft steps.
	fed int
}

func (c *draftCandidates) Arrays() []*mlx.Array {
	if c == nil {
		return nil
	}
	return append([]*mlx.Array{c.tokens}, c.dist.Arrays()...)
}

// scheduleSpeculation schedules per-token snapshots at offsets
// [before, before+draftCount) on every cache, so the speculative forward
// captures a rollback point before each draft token's write.
func scheduleSpeculation(caches []cache.Cache, before, draftCount int) {
	offsets := make([]int, draftCount)
	for i := range offsets {
		offsets[i] = before + i
	}
	for _, c := range caches {
		if c != nil {
			c.PrepareSnapshots(offsets)
		}
	}
}

// commitSpeculation rolls every cache back to before+accepted, keeping only
// the accepted prefix; full acceptance needs no restore. Rollback tries a
// live rewind first (Restore(nil)) and falls back to the captured snapshot.
func commitSpeculation(caches []cache.Cache, accepted, draftCount, before int) {
	target := before + accepted
	for _, c := range caches {
		if c == nil {
			continue
		}
		snaps := c.TakeSnapshots()
		if accepted < draftCount {
			// Close the snapshots we won't restore from before restoring: a
			// snapshot restore on a wrapped RotatingKVCache copies out every
			// outstanding lazy snapshot before it rebuilds the buffer, so
			// dropping the unused ones first stops that copy-out from
			// materializing snapshots we are about to discard anyway.
			for i, s := range snaps {
				if s != nil && i != accepted {
					s.Close()
					snaps[i] = nil
				}
			}
			if !c.Restore(nil, target) && !c.Restore(snaps[accepted], target) {
				panic(fmt.Sprintf("speculation: cache restore to %d failed", target))
			}
		}
		for _, s := range snaps {
			if s != nil {
				s.Close()
			}
		}
	}
}

// accept accepts the longest draft prefix that survives rejection sampling,
// returning the accepted drafts followed by the target's own next token
// (residual at a rejection, bonus past a full run), except an accepted EOS
// ends the run with no continuation. observed is the leading positions the
// acceptance model learns from, capped at the EOS (a terminator, not a target
// rejection). NumPredict is the decode loop's to enforce, so a token past the
// budget is left for decode to drop, not cut here.
//
// The caller keeps current and the candidate tokens pinned across the call,
// since accept sweeps before its eval and reads both afterward; accept pins
// only the intermediates it produces.
func (s *speculationSession) accept(position *int, current sampler.Result, candidates *draftCandidates) (results []sampler.Result, accepted, observed int, err error) {
	r := s.spec.r
	before := *position
	draftCount := candidates.tokens.Dim(1)

	// Every exit between schedule and commit must drain the snapshot
	// schedule and roll the speculative writes back out of the live caches:
	// an undrained schedule panics the next PrepareSnapshots, and
	// uncommitted speculative tokens reach the trie through session.close.
	// On a split model there are no local target caches; each stage rolls
	// itself back when the next frame starts behind it.
	committed := false
	commit := func(keep int) {
		if committed {
			return
		}
		committed = true
		commitSpeculation(s.spec.targets, keep, draftCount, before+1)
	}

	var input *mlx.Array
	_ = s.gpu(func() error {
		scheduleSpeculation(s.spec.targets, before+1, draftCount)
		input = current.Token.ExpandDims(-1).Concatenate(1, candidates.tokens)
		return nil
	})
	defer func() {
		_ = s.gpu(func() error {
			commit(0)
			return nil
		})
	}()

	// Forward and Unembed are called outside any hop. On a split model they
	// take the thread themselves and Forward waits on the ring in between, a
	// wait that would deadlock the worker inside a hop of ours.
	b := &batch.Batch{
		Sequence:     s.seq,
		InputIDs:     input,
		SeqOffsets:   []int32{int32(before)},
		SeqQueryLens: []int32{int32(draftCount + 1)},
		Layout:       s.layout,
	}
	var hiddenSeq, auxHiddenSeq *mlx.Array
	if d, ok := r.Model.(base.Dispatcher); ok {
		hiddenSeq, auxHiddenSeq, err = s.dispatch(d, b)
		if err != nil {
			return nil, 0, 0, err
		}
	} else {
		hiddenSeq, auxHiddenSeq = r.Model.Forward(b, s.spec.targets)
	}
	if hiddenSeq == nil {
		return nil, 0, 0, nilHiddenError(s.seq, before)
	}
	logits := r.Model.Unembed(hiddenSeq)

	err = s.gpu(func() error {
		results, accepted, observed, err = s.settleRound(position, before, draftCount, current, candidates, logits, hiddenSeq, auxHiddenSeq, commit)
		return nil
	})
	return results, accepted, observed, err
}

// dispatch sends a verification frame round the ring and, while it is away,
// lets the drafter pre-draft the round after it.
func (s *speculationSession) dispatch(d base.Dispatcher, b *batch.Batch) (hidden, auxHidden *mlx.Array, err error) {
	await, err := d.Dispatch(b)
	if err != nil {
		return nil, nil, err
	}
	sent := time.Now()
	var drafting, preWait time.Duration
	estimate := s.spec.depth.lapEstimate()
	pd, ok := s.drafter.(preDrafter)
	// Off where the plan turned drafting ahead off (DraftControls.NoPreDraft).
	pre := ok && estimate > 0 && s.spec.depth.preDrafts()
	if pre {
		budget := s.spec.depth.preDraftBudget()
		waited := s.part.wait
		_ = s.hop(&s.part.pre, func() error {
			if !s.spec.retired.Load() {
				pd.preDraft(budget)
			}
			return nil
		})
		drafting = time.Since(sent)
		preWait = s.part.wait - waited
	}
	hidden, auxHidden = await()
	lap := time.Since(sent)
	// A lap the drafter overran measures the drafter, not the ring, and would
	// grow the budget that caused it; only laps it finished well inside count.
	if drafting < lap*9/10 {
		s.spec.depth.observeLap(lap)
	}
	if pre {
		s.stats.preDraftRounds++
		// The frame was back before pre-drafting let it be read: the round
		// waited on the drafter for about what it drafted past the lap.
		if drafting >= lap*9/10 {
			late := max(0, drafting-estimate)
			s.stats.late++
			s.stats.lateBy += late
			// What it waited for the thread is the round's wait already.
			s.part.late += max(0, late-preWait)
		}
	}
	return hidden, auxHidden, nil
}

// settleRound is the part of a validate round that runs on the MLX thread once
// the target's logits for the fused forward exist: rejection sampling, the next
// token, the commit, and the reports.
func (s *speculationSession) settleRound(position *int, before, draftCount int, current sampler.Result, candidates *draftCandidates, logits, hiddenSeq, auxHiddenSeq *mlx.Array, commit func(int)) (results []sampler.Result, accepted, observed int, err error) {
	r := s.spec.r

	// Row i of the fused hidden is the state after the token at before+i, so
	// the rows already line up with the drafts: row 0 (current's state)
	// predicts draft 0, and the row after the last accepted draft is the
	// bonus row. No separate base-logits forward exists on this path.
	targetDist := s.sampler.Distribution(requestSlot, logits, candidates.tokens)
	draftDist := candidates.dist
	if candidates.deterministic {
		draftDist = pointMass(targetDist, candidates.tokens)
	}
	acceptedMask := r.sampleAcceptedMask(s.sampler, targetDist.SliceRows(0, draftCount), draftDist, candidates.tokens)

	// The next token is sampled for every possible outcome before anything
	// is evaluated — the residual at each rejection point in one batched
	// draw, plus the bonus row — so a single Eval covers acceptance and the
	// next token instead of a second host round trip after the rejection
	// point is known.
	residualTokens := s.sampler.SampleDistribution(requestSlot, targetDist.SliceRows(0, draftCount).ResidualAgainst(draftDist))
	bonusToken := r.sampleTokenAt(s.sampler, targetDist, draftCount)

	// Pin the arrays read after the eval, then sweep so the draft proposal
	// chain and this validation forward's intermediates are freed as the eval
	// consumes them, the way the plain decode dispatch sweeps before its eval.
	// current and the candidate tokens stay pinned by the caller across the call.
	live := []*mlx.Array{hiddenSeq, auxHiddenSeq, acceptedMask, residualTokens, bonusToken}
	mlx.Pin(live...)
	defer mlx.Unpin(live...)
	mlx.Sweep()
	mlx.Eval(candidates.tokens, acceptedMask, residualTokens, bonusToken)

	draftIDs := candidates.tokens.Ints()
	acceptedFlags := acceptedMask.Ints()
	for _, ok := range acceptedFlags {
		if ok == 0 {
			break
		}
		accepted++
	}
	if accepted > draftCount {
		return nil, 0, 0, fmt.Errorf("speculation validation accepted %d tokens for %d draft tokens", accepted, draftCount)
	}
	observed = draftCount

	// Find where an accepted EOS ends the run, before committing, so the cut
	// is known while the per-token rollback snapshots still exist. The EOS also
	// caps observed: positions past it are held out, not logged as rejections.
	commitIDs := make([]int32, 0, accepted+1)
	keep := accepted
	done := false
	for i, id := range draftIDs[:accepted] {
		commitIDs = append(commitIDs, id)
		if r.Tokenizer.IsEOS(id) {
			done = true
			accepted = i + 1
			observed = accepted
			// Leave the EOS's own state uncommitted: the next sequence won't
			// contain this EOS, and recurrent state can't drop a folded-in
			// token, so committing it would carry the caches past the
			// reusable prefix and force the next sequence to recompute.
			keep = i
			break
		}
	}

	commit(keep)
	*position = before + 1 + keep

	// Report the validated run (current plus kept drafts) to the drafter before
	// returning, so a cancelled emission still leaves it matching the caches. A
	// done generation's final token is uncommitted; it reaches finish instead.
	runIDs := append([]int32{current.Token.Int()}, commitIDs[:keep]...)
	s.drafter.committed(
		mlx.FromValues(runIDs, 1, len(runIDs)),
		auxHiddenSeq.Slice(mlx.Slice(), mlx.Slice(0, len(runIDs)), mlx.Slice()),
		before, nil)

	results = draftResults(draftIDs[:accepted])
	if done {
		s.sampler.Commit(requestSlot, commitIDs)
		return results, accepted, observed, nil
	}

	var nextID int32
	if accepted < draftCount {
		nextID = residualTokens.Ints()[accepted]
	} else {
		nextID = bonusToken.Int()
	}
	commitIDs = append(commitIDs, nextID)
	s.sampler.Commit(requestSlot, commitIDs)

	results = append(results, sampler.Result{Token: mlx.FromValues([]int32{nextID}, 1)})
	return results, accepted, observed, nil
}

func (r *Runner) sampleAcceptedMask(smp *sampler.Sampler, targetDist, draftDist sampler.Distribution, draftTokens *mlx.Array) *mlx.Array {
	p := targetDist.Prob(draftTokens)
	q := draftDist.Prob(draftTokens)
	acceptP := mlx.Minimum(p.Divide(q), mlx.FromValue(float32(1)))
	return smp.Bernoulli(requestSlot, acceptP).AsType(mlx.DTypeInt32)
}

func (r *Runner) sampleTokenAt(smp *sampler.Sampler, dist sampler.Distribution, index int) *mlx.Array {
	return smp.SampleDistribution(requestSlot, dist.SliceRows(index, index+1))
}

// draftResults wraps accepted draft ids as sampler results; drafts carry no
// logprobs, so only the token id is set.
func draftResults(ids []int32) []sampler.Result {
	results := make([]sampler.Result, len(ids))
	for i, id := range ids {
		results[i] = sampler.Result{Token: mlx.FromValues([]int32{id}, 1)}
	}
	return results
}

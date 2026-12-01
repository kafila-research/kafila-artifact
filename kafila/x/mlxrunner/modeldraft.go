package mlxrunner

import (
	"fmt"
	"log/slog"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	sampler "github.com/ollama/ollama/x/mlxrunner/sample"
	"github.com/ollama/ollama/x/models/nn"
	"github.com/ollama/ollama/x/tokenizer"
)

// modelDrafter drafts with a separate small model held whole on the head.
//
// It is what makes speculation generic. The drafters the checkpoint can ship
// (an MTP head, a DFlash block) exist for a handful of architectures and have
// to be split the same way as the target, so a ring cannot use them. A small
// model that fits on one machine needs neither: any architecture the registry
// can load will do, and it drafts without crossing the network, which is the
// point when most of a token's time is spent in flight.
//
// The drafter need not share the target's vocabulary. When it does, token ids
// pass straight through. When it does not, the committed stream crosses into
// the drafter's vocabulary as text and the draft crosses back the same way.
// Either way the target verifies every token, so the choice of drafter can
// change how fast the answer arrives and never what it is.
//
// Drafts are greedy and proposed with certainty. Rejection sampling stays
// exact with a point-mass proposal: the target accepts x with probability
// p(x) and on rejection samples from p with x removed, which is p. Under
// greedy decoding that loses nothing against passing the drafter's full
// distribution; under sampling it gives up some acceptance, which a
// same-vocabulary drafter could later recover by passing its distribution.
type modelDrafter struct {
	spec  *speculation
	model base.Model

	target, draft *tokenizer.Tokenizer

	// bridge is set when the vocabularies differ, so drafts cross as text.
	bridge bool

	// vocab is how many ids the drafter has. Sharing the target's vocabulary
	// it may still have fewer (Gemma 3's image tokens), and a stream holding
	// one it lacks cannot be fed to it.
	vocab int

	// window is the most target tokens the drafter attends to, held within
	// the drafter's own trained context.
	window int

	// branchCopy and branchStep are moving estimates of what pre-drafting
	// costs: copying the branches' context, once, and then each step of every
	// branch together. They are learned across requests, which pre-draft one
	// at a time on the MLX thread.
	branchCopy, branchStep atomic.Int64 // nanoseconds
}

// modelDraftWindow bounds the context the drafter sees, in target tokens.
//
// Without it the drafter attends to the whole conversation, and three things
// go wrong as that grows: its cache grows without limit on the head (115 KB a
// token for Qwen3-0.6B, so 3.7 GB at 32k); a bridged drafter re-encodes the whole
// history every round; and past the drafter's own trained context its positions
// leave the range RoPE was trained on, so its drafts turn to noise. None of that
// can change an answer, since the target verifies everything, but all of it
// wastes the round.
//
// A drafter mostly needs recent context, so it sees the last window of tokens.
// When the conversation outgrows the window the drafter re-anchors on the most
// recent half and starts again from position zero: one batched prefill of half a
// window, every half a window of generation.
const modelDraftWindow = 4096

// modelDraftBridgeWindow is how many committed target tokens are re-encoded
// together with a bridged draft, so that a word split across the boundary
// between committed text and draft is tokenised as the target would split it.
const modelDraftBridgeWindow = 8

func newModelDrafter(s *speculation, m base.Model) *modelDrafter {
	d := &modelDrafter{spec: s, model: m, target: s.r.Tokenizer, draft: m.Tokenizer()}
	d.bridge = !sameVocabulary(d.target, d.draft)
	d.vocab = d.draft.VocabSize()
	d.window = modelDraftWindow
	if limit := m.MaxContextLength(); limit > 0 {
		// Leave room for the draft itself, and for a bridged window that
		// re-encodes to more drafter tokens than target tokens.
		d.window = min(d.window, limit/2)
	}
	slog.Info("speculation: model drafter attached", "bridge", d.bridge, "window", d.window,
		"target_vocab", d.target.VocabSize(), "draft_vocab", d.draft.VocabSize())
	return d
}

// sameVocabulary reports whether ids mean the same thing to both tokenizers.
// Equal sizes are necessary but not sufficient, so a spread of ids is decoded
// by both and compared as well.
//
// b may be shorter than a where a's extra ids are for another input: Gemma 3's
// 4B and larger carry 64 image tokens its 270M and 1B do not, and every text
// token means the same to all of them. A drafter proposes only ids it has, so
// its drafts are always the target's; a committed id past its vocabulary ends
// that request's drafting (modelDraftSession.committed).
func sameVocabulary(a, b *tokenizer.Tokenizer) bool {
	n := b.VocabSize()
	if n > a.VocabSize() || n == 0 {
		return false
	}
	for _, id := range []int{0, 1, 2, 100, 1000, n / 4, n / 3, n / 2, n - 300} {
		if id < 0 || id >= n {
			continue
		}
		ids := []int32{int32(id)}
		if a.Decode(ids) != b.Decode(ids) {
			return false
		}
	}
	return a.EOS() == b.EOS()
}

// draftLimit reports no bound: the drafter runs one step per token.
func (d *modelDrafter) draftLimit() int { return 0 }

func (d *modelDrafter) open(layout []any, smp *sampler.Sampler) draftSession {
	return &modelDraftSession{d: d, caches: d.model.NewCaches()}
}

// modelDraftSession is one request's drafting state. The drafter keeps its own
// caches, separate from the target's, and brings them level with the committed
// stream lazily, at each proposal, so a round the target mostly accepted costs
// the drafter almost nothing to catch up on.
type modelDraftSession struct {
	d      *modelDrafter
	caches []cache.Cache

	// history is every target token committed so far, in slot order.
	history []int32

	// fed is the drafter-side token stream the drafter's caches hold.
	fed []int32

	// anchor is the target position the drafter's window starts at. It moves
	// only when the window overflows, so between moves the drafter's caches
	// are reused as the conversation grows.
	anchor int

	// last is the proposal now being verified, kept so the drafter can draft
	// the round after it while the frame is on the network. branches are those
	// pre-drafted next rounds; the next proposal takes one if the verdict
	// matches it, and otherwise drafts as usual.
	last     *chain
	branches []branch

	// stepCost is a moving estimate of one draft step, so pre-drafting knows
	// how many branches the lap has room for.
	stepCost time.Duration

	hits, misses, drafted int

	// foreign is set once the request commits a token the drafter does not
	// have; it drafts nothing more.
	foreign bool

	// stepped and steps are the time draft steps took and how many, for the
	// planner of later sessions on this machine.
	stepped time.Duration
	steps   int
}

// chain is one drafted run and what the drafter thought of each token: its own
// probability for the token it chose, and its runner-up with that probability.
type chain struct {
	stream []int32 // target stream the run follows, ending in the current token
	window []int32 // the part of it the drafter saw
	fed    int     // tokens the drafter was fed before its first step
	ids    []int32
	q      []float32
	alt    []int32
	altQ   []float32
}

// branch is a pre-drafted next round: the stream it assumes, and its draft.
type branch struct {
	stream []int32
	next   *chain
}

func (s *modelDraftSession) committed(tokens, _ *mlx.Array, position int, _ []batch.MediaItem) {
	ids := tokens.Ints()
	if position > len(s.history) {
		panic(fmt.Sprintf("modeldraft: committed run at %d leaves a gap after %d", position, len(s.history)))
	}
	s.history = append(s.history[:position], ids...)
	s.foreign = s.foreign || s.beyondVocabulary(ids)
}

// beyondVocabulary reports whether a drafter sharing the target's vocabulary
// lacks any of ids. Across vocabularies drafts cross as text, where every
// token is the drafter's own.
func (s *modelDraftSession) beyondVocabulary(ids []int32) bool {
	if s.d.bridge {
		return false
	}
	for _, id := range ids {
		if int(id) >= s.d.vocab {
			return true
		}
	}
	return false
}

func (s *modelDraftSession) preDrafted() (hits, tries int) { return s.hits, s.hits + s.misses }

// committedStream and adopt hand a request's committed stream from one
// drafter's session to the next's, when the head changes drafter under it. The
// new drafter's caches start empty and catch up on its first proposal.
func (s *modelDraftSession) committedStream() []int32 { return s.history }

func (s *modelDraftSession) adopt(stream []int32) {
	s.history = append(s.history[:0], stream...)
	s.foreign = s.beyondVocabulary(stream)
}

func (s *modelDraftSession) stepTime() (time.Duration, int) { return s.stepped, s.steps }

// settle has nothing to do: the drafter levels its caches when it next drafts.
func (s *modelDraftSession) settle(*mlx.Array) {}

func (s *modelDraftSession) close() {
	for _, c := range s.caches {
		if c != nil {
			c.Free()
		}
	}
	s.caches = nil
	if s.hits+s.misses > 0 {
		slog.Info("speculation: pre-drafting", "hits", s.hits, "misses", s.misses,
			"hit_rate", fmt.Sprintf("%.2f", float64(s.hits)/float64(s.hits+s.misses)),
			"branches_drafted", s.drafted, "step_cost", s.stepCost, "branch_copy", time.Duration(s.d.branchCopy.Load()), "branch_step", time.Duration(s.d.branchStep.Load()))
	}
}

// propose drafts up to maxTokens target tokens after current, the token the
// target has sampled but not yet forwarded. A branch pre-drafted during the
// last lap is used when its assumed stream is exactly this one.
func (s *modelDraftSession) propose(current *mlx.Array, maxTokens int) *draftCandidates {
	if maxTokens <= 0 || len(s.history) == 0 || s.foreign {
		return nil
	}
	stream := append(append([]int32(nil), s.history...), current.Int())

	// Re-anchor on the most recent half window when the window overflows. The
	// new window shares no prefix with what the caches hold, so run() starts
	// the drafter over from position zero.
	if len(stream)-s.anchor > s.d.window {
		s.anchor = len(stream) - s.d.window/2
	}
	if s.anchor > len(stream) {
		s.anchor = 0 // the history was rewound past the window
	}
	window := stream[s.anchor:]

	if len(s.branches) > 0 {
		var hit *chain
		for _, b := range s.branches {
			if equalIDs(b.stream, stream) {
				hit = b.next
				break
			}
		}
		s.branches = nil
		if hit != nil {
			s.hits++
			hit.stream, hit.window = stream, window
			s.last = hit
			c := candidates(hit.ids, maxTokens)
			if c != nil {
				c.preDrafted = true
			}
			return c
		}
		s.misses++
	}

	want := window
	if s.d.bridge {
		want = s.d.draft.Encode(s.d.target.Decode(window), s.d.draft.AddBOS())
	}

	run := s.run(want, maxTokens)
	if len(run.ids) == 0 {
		return nil
	}
	if s.d.bridge {
		// Branches are not pre-drafted across vocabularies: a verdict arrives
		// in target tokens and would have to be matched through text.
		s.last = nil
		c := candidates(s.crossBack(stream, run.ids), maxTokens)
		if c != nil {
			c.fed = run.fed
		}
		return c
	}
	run.stream, run.window = stream, window
	s.last = run
	c := candidates(run.ids, maxTokens)
	if c != nil {
		c.fed = run.fed
	}
	return c
}

func candidates(ids []int32, maxTokens int) *draftCandidates {
	if len(ids) > maxTokens {
		ids = ids[:maxTokens]
	}
	if len(ids) == 0 {
		return nil
	}
	return &draftCandidates{tokens: mlx.FromValues(ids, 1, len(ids)), deterministic: true}
}

// preDraftRows is the most branches drafted together, and preDraftContext the
// recent drafter context each branch attends to. Drafting is weight-bound, so a
// batch of rows costs about one row; the context is copied per row, so it is
// kept to what drafting needs (a 64-token window kept 86 per cent of full-window
// acceptance).
const (
	preDraftRows    = 8
	preDraftContext = 512

	// preDraftSlack bounds the draft steps a branch appends to its copied
	// context, for sizing its memory ahead of time.
	preDraftSlack = 64
)

// preDraft drafts the likely next rounds while the current proposal is being
// verified, all of them together, in one batch.
//
// A round ends in one of two ways. The target accepts the first m drafts and
// replaces the next with its own token, which is most often the drafter's
// runner-up there; or it accepts all of them and adds a bonus token, most often
// the drafter's own next choice. The drafter's probabilities rank these, and
// the likeliest become rows of one batch, each starting from a copy of the
// drafter's recent context and seeing only the part of it its branch assumes.
// Because drafting reads weights rather than computing, the batch costs about
// what one branch would. None of this can change an answer: a branch is only
// ever a proposal, verified like any other.
func (s *modelDraftSession) preDraft(budget time.Duration) {
	last := s.last
	s.branches = nil
	if last == nil || len(last.ids) == 0 || s.stepCost <= 0 {
		return
	}
	gamma := len(last.ids)
	started := time.Now()

	// A hit last round proposed without drafting, so the drafter's caches are
	// behind the chain being verified. Level them first; it is one forward.
	chainCtx := append(append([]int32(nil), last.window...), last.ids[:gamma-1]...)
	if !equalIDs(s.fed, chainCtx) {
		s.level(chainCtx)
	}

	// Branch length is what the rest of the lap has room for. A shorter hidden
	// draft beats a full one paid for after the verdict. The branches' context
	// is copied first, which for a large drafter costs about two of its steps,
	// and a step of every branch at once costs more than a step of one, so
	// room is counted in what both have measured. Counted in the single step
	// alone, pre-drafting could run past the frame's return; with the copy
	// spread over the steps, a short branch looked too dear to draft at all.
	per := s.stepCost
	if b := time.Duration(s.d.branchStep.Load()); b > 0 {
		per = b
	}
	left := budget - time.Since(started) - time.Duration(s.d.branchCopy.Load())
	room := int(left/per) - 1
	length := min(gamma, room)
	if length < 2 {
		return
	}

	type option struct {
		m    int // drafts accepted; gamma means all of them
		prob float64
	}
	var opts []option
	prefix := 1.0
	for m := range gamma {
		opts = append(opts, option{m: m, prob: prefix * float64(last.altQ[m])})
		prefix *= float64(last.q[m])
	}
	opts = append(opts, option{m: gamma, prob: prefix})
	slices.SortFunc(opts, func(a, b option) int {
		switch {
		case a.prob > b.prob:
			return -1
		case a.prob < b.prob:
			return 1
		}
		return 0
	})
	opts = opts[:min(len(opts), preDraftRows)]

	W := len(last.window)
	L1 := len(chainCtx)
	S := max(0, L1-preDraftContext) // first cached slot the branches keep
	P := L1 - S                     // slots copied per row

	rows := len(opts)
	inputs := make([]int32, rows)
	offsets := make([]int32, rows)
	valid := make([]int, rows) // copied slots each row may see
	for i, o := range opts {
		if o.m < gamma {
			inputs[i] = last.alt[o.m]
			offsets[i] = int32(W + o.m)
			valid[i] = W + o.m - S
		} else {
			// Feed the last draft; its output is the guessed bonus token.
			inputs[i] = last.ids[gamma-1]
			offsets[i] = int32(L1)
			valid[i] = P
		}
		if valid[i] <= 0 {
			return // the branch point is older than the copied context
		}
	}

	copying := time.Now()
	caches := s.branchCaches(rows, S, L1)
	stepping := time.Now()
	ewma(&s.d.branchCopy, stepping.Sub(copying))
	defer func() {
		for _, c := range caches {
			c.Free()
		}
		// Branches allocate new shapes every round, and MLX keeps what they
		// free in its own pool. On a head that also holds its share of the
		// target, that pool grows until the next allocation fails, so it is
		// handed back each time, as prefill does between chunks.
		mlx.ClearCache()
	}()

	steps := length + 1
	outs := make([][]*mlx.Array, 4) // ids, q, alt, altQ per step, each [rows]
	input := mlx.FromValues(inputs, rows, 1)
	for step := range steps {
		K := P + step + 1
		mask := mlx.FromValues(branchMask(P, step, valid), rows, 1, 1, K)
		for _, c := range caches {
			c.mask = mask
		}
		offs := make([]int32, rows)
		lens := make([]int32, rows)
		for r := range rows {
			offs[r] = offsets[r] + int32(step)
			lens[r] = 1
		}
		layers := make([]cache.Cache, len(caches))
		for i, c := range caches {
			layers[i] = c
		}
		hidden, _ := s.d.model.Forward(&batch.Batch{InputIDs: input, SeqOffsets: offs, SeqQueryLens: lens}, layers)
		logits := s.d.model.Unembed(hidden) // [rows,1,V]
		next := logits.Argmax(-1, false).AsType(mlx.DTypeInt32)
		probs := mlx.SoftmaxAxis(logits.AsType(mlx.DTypeFloat32), -1, true)
		at := next.Reshape(rows, 1, 1)
		q := probs.TakeAlongAxis(at, -1)
		rest := probs.PutAlongAxis(at, mlx.Zeros(mlx.DTypeFloat32, rows, 1, 1), -1)
		alt := rest.Argmax(-1, false).AsType(mlx.DTypeInt32).Reshape(rows, 1, 1)
		altQ := rest.TakeAlongAxis(alt, -1)
		outs[0] = append(outs[0], next)
		outs[1] = append(outs[1], q)
		outs[2] = append(outs[2], alt)
		outs[3] = append(outs[3], altQ)
		input = next.Reshape(rows, 1)
		// Dispatch each step as it is built. Held lazy until the end, every
		// step's intermediates for every row stay live at once, which on a
		// head also holding its share of the target is the difference between
		// fitting and not.
		mlx.AsyncEval(next, q, alt, altQ)
	}
	mlx.Eval(slices.Concat(outs...)...)
	ewma(&s.d.branchStep, time.Since(stepping)/time.Duration(steps))

	for r, o := range opts {
		c := &chain{}
		for step := range steps {
			c.ids = append(c.ids, outs[0][step].Ints()[r])
			c.q = append(c.q, outs[1][step].Floats()[r])
			c.alt = append(c.alt, outs[2][step].Ints()[r])
			c.altQ = append(c.altQ, outs[3][step].Floats()[r])
		}
		var assumed int32
		if o.m < gamma {
			assumed = last.alt[o.m]
			c.ids, c.q, c.alt, c.altQ = c.ids[:length], c.q[:length], c.alt[:length], c.altQ[:length]
		} else {
			assumed = c.ids[0]
			c.ids, c.q, c.alt, c.altQ = c.ids[1:], c.q[1:], c.alt[1:], c.altQ[1:]
		}
		stream := append(append(append([]int32(nil), last.stream...), last.ids[:o.m]...), assumed)
		s.branches = append(s.branches, branch{stream: stream, next: c})
	}
	s.drafted += rows
}

// branchMask is the additive mask for one pre-draft step, laid out [rows, K]
// with K = copied + step + 1. Row r sees the first valid[r] copied slots, which
// are the history its branch assumes, and every slot appended since, which are
// its own tokens; the copied slots past valid[r] are drafts its branch assumes
// were rejected, and it must not see them.
func branchMask(copied, step int, valid []int) []float32 {
	K := copied + step + 1
	vals := make([]float32, len(valid)*K)
	negInf := float32(math.Inf(-1))
	for r, v := range valid {
		for k := v; k < copied; k++ {
			vals[r*K+k] = negInf
		}
	}
	return vals
}

// level feeds the drafter's caches up to want without drafting.
func (s *modelDraftSession) level(want []int32) {
	keep := 0
	for keep < len(s.fed) && keep < len(want) && s.fed[keep] == want[keep] {
		keep++
	}
	if keep == len(want) {
		return
	}
	for _, c := range s.caches {
		if c != nil && c.Offset() > keep && !c.Restore(nil, keep) {
			s.fed = nil
			return // run() will start over; a failed level only costs a miss
		}
	}
	hidden, _ := s.d.model.Forward(&batch.Batch{
		InputIDs:     mlx.FromValues(want[keep:], 1, len(want)-keep),
		SeqOffsets:   []int32{int32(keep)},
		SeqQueryLens: []int32{int32(len(want) - keep)},
	}, s.caches)
	mlx.Eval(hidden)
	s.fed = append(s.fed[:0], want...)
}

// ewma folds d into a moving estimate held in nanoseconds.
func ewma(v *atomic.Int64, d time.Duration) {
	next := int64(d)
	if was := v.Load(); was != 0 {
		next = (3*was + next) / 4
	}
	v.Store(next)
}

// branchCaches builds one cache per drafter layer holding rows copies of the
// drafter's cached slots [from, to), and makes the copies, so what they cost
// is timed apart from the steps.
func (s *modelDraftSession) branchCaches(rows, from, to int) []*branchKV {
	out := make([]*branchKV, len(s.caches))
	var copies []*mlx.Array
	for i, c := range s.caches {
		st := c.State()
		k := st[0].Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from, to), mlx.Slice())
		v := st[1].Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from, to), mlx.Slice())
		ks := make([]*mlx.Array, rows)
		vs := make([]*mlx.Array, rows)
		for r := range rows {
			ks[r], vs[r] = k, v
		}
		kv := cache.NewKVCache()
		k, v = mlx.Concatenate(ks, 0), mlx.Concatenate(vs, 0)
		kv.Update(nil, k, v)
		out[i] = &branchKV{KVCache: kv}
		copies = append(copies, k, v)
	}
	mlx.Eval(copies...)
	return out
}

// branchKV is a drafter layer's cache for a batch of branches. Its rows share
// one physical length but not one history, so it replaces the model's mask with
// one that shows each row only the slots its branch assumes. Every step feeds a
// single token per row, all of it after every key it may see, so no causal
// term is needed.
type branchKV struct {
	*cache.KVCache
	mask  *mlx.Array // additive, [rows, 1, 1, K], float32
	dtype mlx.DType  // the keys', which the mask must match
}

func (c *branchKV) Update(b *batch.Batch, k, v *mlx.Array) *nn.KVHistory {
	c.dtype = k.DType()
	h := c.KVCache.Update(b, k, v)
	return nn.NewKVHistory(h.K(), h.V(), c)
}

func (c *branchKV) ApplyMask(nn.AttentionMask) nn.AttentionMask {
	return nn.ArrayMask(c.mask.AsType(c.dtype))
}

// run brings the drafter's caches level with want, reusing whatever prefix
// they already hold, and then drafts steps tokens greedily, keeping for each
// its probability and the drafter's runner-up. The chain stays on the device
// and is read back once at the end.
func (s *modelDraftSession) run(want []int32, steps int) *chain {
	began := time.Now()
	keep := 0
	for keep < len(s.fed) && keep < len(want) && s.fed[keep] == want[keep] {
		keep++
	}
	// Always feed at least the last token, whose logits start the chain.
	if keep == len(want) {
		keep--
	}
	for _, c := range s.caches {
		if c != nil && c.Offset() > keep && !c.Restore(nil, keep) {
			// A cache that cannot rewind starts over; slower, never wrong.
			for _, c := range s.caches {
				if c != nil {
					c.Free()
				}
			}
			s.caches = s.d.model.NewCaches()
			keep = 0
			break
		}
	}

	fed := len(want) - keep
	input := mlx.FromValues(want[keep:], 1, fed)
	offset := keep
	var ids, qs, alts, altQs []*mlx.Array
	for range steps {
		n := input.Dim(1)
		hidden, _ := s.d.model.Forward(&batch.Batch{
			InputIDs:     input,
			SeqOffsets:   []int32{int32(offset)},
			SeqQueryLens: []int32{int32(n)},
		}, s.caches)
		logits := s.d.model.Unembed(hidden.Slice(mlx.Slice(), mlx.Slice(n-1), mlx.Slice()))
		next := logits.Argmax(-1, false).AsType(mlx.DTypeInt32).Reshape(1, 1)

		probs := mlx.SoftmaxAxis(logits.AsType(mlx.DTypeFloat32), -1, true)
		at := next.Reshape(1, 1, 1)
		q := probs.TakeAlongAxis(at, -1)
		rest := probs.PutAlongAxis(at, mlx.Zeros(mlx.DTypeFloat32, 1, 1, 1), -1)
		alt := rest.Argmax(-1, false).AsType(mlx.DTypeInt32).Reshape(1, 1, 1)
		altQ := rest.TakeAlongAxis(alt, -1)

		ids, qs, alts, altQs = append(ids, next), append(qs, q), append(alts, alt), append(altQs, altQ)
		offset += n
		input = next
	}
	all := slices.Concat(ids, qs, alts, altQs)
	mlx.Eval(all...)

	c := &chain{}
	for i := range ids {
		c.ids = append(c.ids, ids[i].Int())
		c.q = append(c.q, qs[i].Float())
		c.alt = append(c.alt, alts[i].Int())
		c.altQ = append(c.altQ, altQs[i].Float())
	}
	// The caches now hold want and every drafted token but the last.
	s.fed = append(append(s.fed[:0], want...), c.ids[:len(c.ids)-1]...)

	// A run that first fed the drafter more than a few tokens (a request's
	// first, or one after re-anchoring) timed a prefill with its steps, and
	// says nothing about what a step costs.
	c.fed = fed
	if fed <= modelDraftStepFed {
		took := time.Since(began)
		s.stepped += took
		s.steps += steps
		per := took / time.Duration(steps)
		if s.stepCost == 0 {
			s.stepCost = per
		} else {
			s.stepCost = (3*s.stepCost + per) / 4
		}
	}
	return c
}

// modelDraftStepFed is the most tokens a draft run may feed the drafter before
// its first step and still be timed as steps. A forward of a few tokens reads
// the weights once, as a step does; a prefill of hundreds does not.
const modelDraftStepFed = 16

// crossBack turns a draft in the drafter's vocabulary into target tokens. The
// draft is re-encoded together with the tail of the committed stream, so a word
// that straddles the boundary is split as the target would split it; if that
// does not reproduce the tail, the draft is encoded alone, which can only cost
// acceptance.
func (s *modelDraftSession) crossBack(stream, drafted []int32) []int32 {
	text := s.d.draft.Decode(drafted)
	if text == "" {
		return nil
	}
	tail := stream[max(0, len(stream)-modelDraftBridgeWindow):]
	full := s.d.target.Encode(s.d.target.Decode(tail)+text, false)
	if len(full) > len(tail) && equalIDs(full[:len(tail)], tail) {
		return full[len(tail):]
	}
	return s.d.target.Encode(text, false)
}

func equalIDs(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// pointMass is the proposal distribution of a deterministic draft, laid out
// like the target's so the rejection arithmetic can combine them: sparse over
// the drafted ids when the target is sparse, dense one-hot rows when it is not.
func pointMass(target sampler.Distribution, tokens *mlx.Array) sampler.Distribution {
	rows := tokens.Dim(1)
	ids := tokens.Reshape(rows, 1)
	ones := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, rows, 1), 1)
	if target.IDs != nil {
		return sampler.Distribution{IDs: ids, Probs: ones}
	}
	vocab := target.Probs.Dim(1)
	dense := mlx.Zeros(mlx.DTypeFloat32, rows, vocab).PutAlongAxis(ids, ones, -1)
	return sampler.Distribution{Probs: dense.AsType(target.Probs.DType())}
}

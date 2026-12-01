package mlx

import "time"

// Shape is what a decoder's cost depends on: its dimensions, not its weights.
type Shape struct {
	Layers       int
	Hidden       int
	Heads        int
	KVHeads      int
	HeadDim      int
	Intermediate int
	Vocab        int

	// Bits, Group and Mode are how the checkpoint stores its matrices where it
	// is quantized, as mlx-lm writes them: 8 bits in groups of 64, "affine".
	// Zero Bits is bf16. A step reads its matrices, so a probe at bf16 prices
	// an 8-bit drafter at about twice what it costs, and with the dequantizing
	// kernel left out.
	Bits  int
	Group int
	Mode  string
}

// quantized is whether the shape's matrices are stored quantized.
func (s Shape) quantized() bool { return s.Bits > 0 && s.Group > 0 }

// bytesPerWeight is what one matrix weight occupies: bf16's two bytes, or the
// quantized bits plus a 16-bit scale and bias for each group.
func (s Shape) bytesPerWeight() float64 {
	if s.quantized() {
		return float64(s.Bits)/8 + 4/float64(s.Group)
	}
	return 2
}

// blockBytes is one block's matrix weights: the attention projections and the
// gated MLP, which is what a decode step reads per block.
func (s Shape) blockBytes() int {
	q, kv := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
	return int(s.bytesPerWeight() * float64(s.Hidden*q+2*s.Hidden*kv+q*s.Hidden+3*s.Hidden*s.Intermediate))
}

// probeMatrix is one weight matrix, in bf16 or quantized as the shape says,
// applied as a decode step applies it.
type probeMatrix struct {
	w, scales, biases *Array
	s                 Shape
}

// newProbeMatrix is a zero matrix taking in features to out.
func newProbeMatrix(s Shape, in, out int) probeMatrix {
	if !s.quantized() {
		return probeMatrix{w: Zeros(DTypeBFloat16, in, out), s: s}
	}
	// Stored as the checkpoint stores it, out by in, and applied transposed.
	w, scales, biases := Quantize(Zeros(DTypeBFloat16, out, in), s.Group, s.Bits, s.Mode)
	return probeMatrix{w: w, scales: scales, biases: biases, s: s}
}

func (m probeMatrix) apply(x *Array) *Array {
	if m.scales == nil {
		return x.Matmul(m.w)
	}
	return QuantizedMatmul(x, m.w, m.scales, m.biases, true, m.s.Group, m.s.Bits, m.s.Mode)
}

func (m probeMatrix) arrays() []*Array {
	out := []*Array{m.w}
	for _, a := range []*Array{m.scales, m.biases} {
		if a != nil {
			out = append(out, a)
		}
	}
	return out
}

// probeWeights is at least how many bytes of distinct block weights a probe
// cycles through, so that no device cache can hold them and every block's
// weights are really read, as they are in a model far larger than any cache.
const probeWeights = 256 << 20

// probeContext is the cache each probed block attends over.
const probeContext = 64

// DraftStepCost is what one decode step of a model of this shape costs this
// machine, in microseconds, measured rather than derived: every block, the
// output projection, and the top two tokens a point-mass drafter reads off the
// result, evaluated one step at a time the way drafting evaluates them.
//
// A step's cost depends on the model's shapes, not its values, so the probe
// runs on zeros and fetches nothing. It is the same kind of measurement the
// planner prices target stages with, a short probe of the device priced at
// the model's own sizes; it is needed here because a small model's step is
// bound by issuing its blocks as much as by reading them, which the bandwidth
// figure alone cannot say.
//
// Must be called on a thread bound to MLX, like everything else here.
func DraftStepCost(s Shape) float64 {
	blocks := newProbeBlocks(s)
	// mlx-lm quantizes the output projection with the blocks, a tied one
	// included.
	unembed := newProbeMatrix(s, s.Hidden, s.Vocab)
	Eval(unembed.arrays()...)
	norm := &RMSNorm{Weight: Zeros(DTypeBFloat16, s.Hidden)}
	step := func() {
		x := blocks.run(Zeros(DTypeBFloat16, 1, 1, s.Hidden), s.Layers)
		logits := unembed.apply(norm.Forward(x, 1e-6)).AsType(DTypeFloat32)
		top := logits.Argmax(-1, false).Reshape(1, 1, 1)
		probs := SoftmaxAxis(logits, -1, true)
		rest := probs.PutAlongAxis(top, Zeros(DTypeFloat32, 1, 1, 1), -1)
		Eval(top, probs.TakeAlongAxis(top, -1), rest.Argmax(-1, false))
	}
	return timePerCall(step)
}

// BlocksCost is what running a stage's worth of blocks of this shape costs
// this machine per block, in microseconds, with no output projection: the
// probe's reading of what the bandwidth model prices a target stage at.
//
// Must be called on a thread bound to MLX.
func BlocksCost(s Shape) float64 {
	blocks := newProbeBlocks(s)
	step := func() { Eval(blocks.run(Zeros(DTypeBFloat16, 1, 1, s.Hidden), s.Layers)) }
	return timePerCall(step) / float64(s.Layers)
}

// HeadCost is what being the head costs this machine per decode step on top
// of the blocks it holds, in microseconds: looking up the token's embedding,
// the final norm, the output projection and choosing the next token, greedily,
// as a ring at temperature 0 does.
//
// It is PipeEdge's profile of the embedding and the classifier, taken the way
// BlocksCost takes the blocks': at the model's own shapes and storage, on zeros,
// with nothing fetched, so every machine of a fleet can be profiled before any
// placement is decided. The output projection is quantized with the blocks
// where the checkpoint is, as mlx-lm stores it; the embedding table is read one
// row a step, which costs the same whatever it is stored as.
//
// Must be called on a thread bound to MLX.
func HeadCost(s Shape) float64 {
	table := Zeros(DTypeBFloat16, s.Vocab, s.Hidden)
	unembed := newProbeMatrix(s, s.Hidden, s.Vocab)
	norm := &RMSNorm{Weight: Zeros(DTypeBFloat16, s.Hidden)}
	Eval(append([]*Array{table, norm.Weight}, unembed.arrays()...)...)
	token := FromValues([]int32{1}, 1)
	step := func() {
		x := table.TakeAxis(token, 0).Reshape(1, 1, s.Hidden)
		logits := unembed.apply(norm.Forward(x, 1e-6)).AsType(DTypeFloat32)
		Eval(logits.Argmax(-1, false))
	}
	return timePerCall(step)
}

type probeBlock struct {
	norm           *RMSNorm
	q, k, v, o     probeMatrix
	gate, up, down probeMatrix
	keys, values   *Array
}

type probeBlocks struct {
	shape  Shape
	blocks []probeBlock
	pos    *Array
}

func newProbeBlocks(s Shape) probeBlocks {
	copies := max(2, min(s.Layers, (probeWeights+s.blockBytes()-1)/s.blockBytes()))
	w := func(in, out int) probeMatrix { return newProbeMatrix(s, in, out) }
	q, kv := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
	b := probeBlocks{shape: s, pos: FromValues([]int32{probeContext}, 1)}
	for range copies {
		b.blocks = append(b.blocks, probeBlock{
			norm: &RMSNorm{Weight: Zeros(DTypeBFloat16, s.Hidden)},
			q:    w(s.Hidden, q), k: w(s.Hidden, kv), v: w(s.Hidden, kv), o: w(q, s.Hidden),
			gate: w(s.Hidden, s.Intermediate), up: w(s.Hidden, s.Intermediate), down: w(s.Intermediate, s.Hidden),
			keys:   Zeros(DTypeBFloat16, 1, s.KVHeads, probeContext, s.HeadDim),
			values: Zeros(DTypeBFloat16, 1, s.KVHeads, probeContext, s.HeadDim),
		})
	}
	Eval(b.arrays()...)
	return b
}

func (b probeBlocks) arrays() []*Array {
	var out []*Array
	for _, k := range b.blocks {
		out = append(out, k.norm.Weight, k.keys, k.values)
		for _, m := range []probeMatrix{k.q, k.k, k.v, k.o, k.gate, k.up, k.down} {
			out = append(out, m.arrays()...)
		}
	}
	return out
}

// run passes x through layers blocks, cycling through the distinct copies.
func (b probeBlocks) run(x *Array, layers int) *Array {
	s := b.shape
	scale := float32(1) / float32(s.HeadDim)
	heads := func(a *Array, n int) *Array { return a.Reshape(1, 1, n, s.HeadDim).Transpose(0, 2, 1, 3) }
	for i := range layers {
		k := b.blocks[i%len(b.blocks)]
		h := k.norm.Forward(x, 1e-6)
		q := RoPEWithBase(heads(k.q.apply(h), s.Heads), s.HeadDim, false, 10000, 1, b.pos)
		key := RoPEWithBase(heads(k.k.apply(h), s.KVHeads), s.HeadDim, false, 10000, 1, b.pos)
		value := heads(k.v.apply(h), s.KVHeads)
		key = Concatenate([]*Array{k.keys, key}, 2)
		value = Concatenate([]*Array{k.values, value}, 2)
		a := FastScaledDotProductAttention(q, key, value, scale, "", nil)
		x = x.Add(k.o.apply(a.Transpose(0, 2, 1, 3).Reshape(1, 1, s.Heads*s.HeadDim)))
		h = k.norm.Forward(x, 1e-6)
		x = x.Add(k.down.apply(SwiGLU(k.gate.apply(h), k.up.apply(h))))
	}
	return x
}

// timePerCall is fn's cost in microseconds, repeated until the total is long
// enough to time.
func timePerCall(fn func()) float64 {
	const (
		warmup = 3
		target = 200 * time.Millisecond
		giveUp = 1 << 12
	)
	for range warmup {
		fn()
	}
	for rounds := 2; rounds <= giveUp; rounds *= 2 {
		started := time.Now()
		for range rounds {
			fn()
		}
		if elapsed := time.Since(started); elapsed >= target {
			return elapsed.Seconds() * 1e6 / float64(rounds)
		}
	}
	return 0
}

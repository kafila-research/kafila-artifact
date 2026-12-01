package mlx

import "time"

// BlockHostCost is what issuing one transformer block costs this machine, in
// microseconds: building the block's graph and launching its kernels, with the
// arithmetic made too small to matter.
//
// It is what a small model's decode step is bound by. A step reads the model's
// weights once, and on a small model the reading is quick; what takes the time
// is the host issuing every block, one kernel after another, which a device's
// bandwidth says nothing about. On an A100 a 0.6B drafter's step took 5.1 ms
// against 1.3 ms of weight reads, and a 4B's 9.6 ms against 8.6: the first is
// bound by issuing, the second by reading, and the planner has to know which
// (session.draftStep).
//
// The block is the common decoder shape, not any model's: a norm, query, key
// and value projections, rotary positions, a cache append, attention, the
// output projection, a second norm and a gated MLP. Measured per block over a
// chain of them evaluated at once, the way a step issues its blocks.
//
// Must be called on a thread bound to MLX, like everything else here.
func BlockHostCost() float64 {
	const (
		dim     = 64
		heads   = 2
		headDim = dim / heads
		context = 16
		blocks  = 32
		warmup  = 4
		target  = 40 * time.Millisecond
		giveUp  = 1 << 14
	)

	weight := func(r, c int) *Array { return Zeros(DTypeFloat32, r, c) }
	norm := &RMSNorm{Weight: Zeros(DTypeFloat32, dim)}
	wq, wk, wv, wo := weight(dim, dim), weight(dim, dim), weight(dim, dim), weight(dim, dim)
	wg, wu, wd := weight(dim, 2*dim), weight(dim, 2*dim), weight(2*dim, dim)
	keys := Zeros(DTypeFloat32, 1, heads, context, headDim)
	values := Zeros(DTypeFloat32, 1, heads, context, headDim)
	positions := FromValues([]int32{context}, 1)
	scale := float32(1) / float32(headDim)

	step := func() {
		x := Zeros(DTypeFloat32, 1, 1, dim)
		for range blocks {
			h := norm.Forward(x, 1e-6)
			split := func(a *Array) *Array { return a.Reshape(1, 1, heads, headDim).Transpose(0, 2, 1, 3) }
			q := RoPEWithBase(split(h.Matmul(wq)), headDim, false, 10000, 1, positions)
			k := RoPEWithBase(split(h.Matmul(wk)), headDim, false, 10000, 1, positions)
			v := split(h.Matmul(wv))
			k = Concatenate([]*Array{keys, k}, 2)
			v = Concatenate([]*Array{values, v}, 2)
			a := FastScaledDotProductAttention(q, k, v, scale, "", nil)
			x = x.Add(a.Transpose(0, 2, 1, 3).Reshape(1, 1, dim).Matmul(wo))
			h = norm.Forward(x, 1e-6)
			x = x.Add(SwiGLU(h.Matmul(wg), h.Matmul(wu)).Matmul(wd))
		}
		Eval(x)
	}

	for range warmup {
		step()
	}
	for rounds := 4; rounds <= giveUp; rounds *= 2 {
		started := time.Now()
		for range rounds {
			step()
		}
		if elapsed := time.Since(started); elapsed >= target {
			return elapsed.Seconds() * 1e6 / float64(rounds*blocks)
		}
	}
	return 0
}

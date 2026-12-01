package mlx

import "time"

// MatmulThroughput measures how fast this device multiplies matrices, in
// billions of floating-point operations per second.
//
// # Why the planner needs this
//
// Dividing a model across machines requires knowing how fast each one is, and
// nothing else a member reports says. Memory says what a machine can *hold*,
// which is a different question and, on a heterogeneous pair, close to the
// opposite one: a machine can have room for a great many blocks and be slow at
// all of them. Splitting by memory gave a fast CUDA device more blocks than a
// slower Mac and left the Mac the bottleneck for 7.39 ms of every 10.72.
//
// # Why a synthetic matmul rather than the real thing
//
// The honest measurement would be a forward pass over the blocks this machine is
// about to hold. It cannot be taken: capability is reported *before* the plan
// exists, so there is no assignment yet, and the weights are not loaded. What is
// available before any of that is the device, and the dense matrix multiply that
// dominates a transformer block.
//
// So this is a proxy, and its worth is an empirical question rather than an
// argument: whether the ratio it reports between two machines matches the ratio
// their real per-block times turn out to have. That comparison is worth making
// before any planner trusts it.
//
// # Shape and repetition
//
// Square, and large enough to be compute-bound rather than launch-bound, but
// small enough to run on a modest device without disturbing anything: 1024³ is
// about 2.1 GFLOP a pass and a few hundred megabytes of working set at float32.
// The repetition count is not fixed — it doubles until the run is long enough to
// time, because the spread between a laptop and a data centre card is wide
// enough that no single count suits both.
//
// The first pass is discarded. It compiles kernels and allocates, and timing it
// would measure the toolchain rather than the device.
//
// Must be called on a thread bound to MLX, like everything else here: streams
// are thread-local, and a benchmark that migrates mid-measurement is timing the
// scheduler.
func MatmulThroughput() float64 {
	const (
		n     = 1024
		flops = 2.0 * float64(n) * float64(n) * float64(n)

		// Long enough that the clock, kernel launches and the loop itself are
		// noise against it.
		target   = 40 * time.Millisecond
		giveUp   = 1 << 16
		attempts = 3
	)

	a := Zeros(DTypeFloat32, n, n)
	b := Zeros(DTypeFloat32, n, n)

	// Each product is freed once the run that made it has been timed. Arrays
	// are freed only by a Sweep, and the probe made thousands of 4 MB products
	// before its caller swept: an RTX 4090 filled all 24 GB, and the session
	// panicked out of memory before it opened (Tier C, driver 595, 2026-11-27).
	// The inputs are pinned to survive, and the sweeps fall outside the timed
	// loops, so the figure is what it was.
	Pin(a, b)
	defer Unpin(a, b)

	// Warmed until the device stops getting faster, not a fixed number of
	// times. The first products on a cold device compile kernels, allocate, and
	// on some backends raise the clocks; measured once at startup — which is the
	// only time a session ever measures — that reads as a device two to four
	// times slower than it is. A wrong speed is worse than a slow probe: it goes
	// straight into how the model is divided.
	warm := func() time.Duration {
		s := time.Now()
		Eval(Matmul(a, b))
		return time.Since(s)
	}
	prev := warm()
	for range 8 {
		d := warm()
		if d >= prev*9/10 { // stopped improving
			break
		}
		prev = d
	}
	Sweep()

	// The best of several runs rather than the first or the mean. Everything
	// that can go wrong with a microbenchmark — a cold cache, a scheduler
	// preempting, another process on the GPU — makes it slower and nothing makes
	// it faster, so the fastest run is the one least contaminated.
	best := 0.0
	for range attempts {
		for rounds := 8; rounds <= giveUp; rounds *= 2 {
			started := time.Now()
			for range rounds {
				// Evaluated inside the loop. MLX is lazy, so evaluating a chain
				// at the end would let it fuse or reorder, and the figure would
				// describe the optimiser rather than the device.
				Eval(Matmul(a, b))
			}
			elapsed := time.Since(started)
			Sweep()
			if elapsed >= target {
				if g := (flops * float64(rounds)) / elapsed.Seconds() / 1e9; g > best {
					best = g
				}
				break
			}
		}
	}
	return best
}

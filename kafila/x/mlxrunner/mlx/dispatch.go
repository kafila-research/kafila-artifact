package mlx

import "time"

// DispatchOverhead measures what it costs this device to be asked to do
// something, in microseconds, independent of how much it is asked to do.
//
// # Why a second number is needed
//
// MatmulThroughput answers how fast a device computes. It turns out not to
// answer how long a stage takes. Across three sessions on one pair, a Mac
// carried 2.31 ms of work regardless of which blocks it held, and a further
// 2.31 ms when it was the head — while the same head work was free on an L40S
// five times its matmul throughput (measurements.md M6). Neither term follows
// from the throughput figure, and a planner using throughput alone mispredicts
// the quantity that decides the ring's speed.
//
// The suspicion this measures is that those terms are per-*operation* rather
// than per-flop: a transformer block is many small kernels, the head is more of
// them again, and a device that is quick at large matrices may still be slow to
// be told what to do. Whether that is right is a question for measurement, and
// this is the measurement.
//
// # How
//
// Many operations, each so small that no plausible device spends meaningful time
// computing it, evaluated one at a time so that none can be fused with its
// neighbours. What is left is the cost of asking.
//
// Must be called on a thread bound to MLX, like everything else here.
func DispatchOverhead() float64 {
	const (
		n      = 8 // small enough that the arithmetic is free
		warmup = 32
		target = 40 * time.Millisecond
		giveUp = 1 << 20
	)

	a := Zeros(DTypeFloat32, n, n)
	b := Zeros(DTypeFloat32, n, n)

	for range warmup {
		Eval(Add(a, b))
	}

	for rounds := 64; rounds <= giveUp; rounds *= 2 {
		started := time.Now()
		for range rounds {
			// One at a time. Evaluating a batch would let MLX fuse them, which
			// is the opposite of what is being measured: the question is what
			// one instruction costs when it cannot be amortised.
			Eval(Add(a, b))
		}
		if elapsed := time.Since(started); elapsed >= target {
			return elapsed.Seconds() * 1e6 / float64(rounds)
		}
	}
	return 0
}

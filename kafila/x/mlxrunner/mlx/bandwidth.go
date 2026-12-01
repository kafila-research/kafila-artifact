package mlx

import "time"

// MemoryBandwidth measures how fast this device reads weights, in gigabytes a
// second.
//
// # Why this and not the matmul figure
//
// Generating one token is not an arithmetic problem. A transformer block at
// batch one multiplies each weight matrix by a single vector: every weight is
// read once and used for two floating-point operations, so the block takes
// about as long as it takes to read the block. Arithmetic throughput does not
// begin to matter until several requests are batched together.
//
// The measurements say the same. Across one Mac and one L40S, MatmulThroughput
// differed by 5.09x while the real per-block time differed by 2.43x — a ratio
// arithmetic cannot produce (measurements.md M6). Dividing a model by arithmetic
// throughput therefore hands the wrong machine too many blocks, which is the
// mistake the figure was introduced to fix.
//
// This one predicts the right quantity. On the Mac it reports 121 GB/s, and
// 31.5 MB of Qwen3-0.6B block at that rate is 0.26 ms against the 0.277 ms that
// machine really spends on a block: within 6%, from the device alone, before any
// model is loaded.
//
// MatmulThroughput is kept because it is the right figure for the batched case
// C3's admission rule will need, and because a machine reporting both makes the
// difference between them visible rather than assumed.
//
// # Why a matrix-vector product rather than a copy
//
// The obvious probe — a large elementwise sum — measures the allocator instead
// of the memory system: it writes as much as it reads, and on this Mac it
// reports 16 GB/s against the 121 GB/s the same device reaches when it is
// reading a matrix and writing a vector. Since reading weights is the thing
// being predicted, the probe is the operation that does it.
//
// The matrix is large enough to saturate: at 64 MiB this device reports 85 GB/s
// and at 256 MiB it reports 121 GB/s, so a smaller probe would report a figure
// that depends on where each device's curve happens to bend rather than on what
// it can sustain.
//
// Must be called on a thread bound to MLX, like everything else here.
func MemoryBandwidth() float64 {
	const (
		rows = 1024

		// Two sizes, and the answer is the slope between them.
		//
		// Timing one size divides a read by a duration that also contains what
		// each iteration costs before it reads anything: a kernel launch, a
		// synchronise, the loop itself. That overhead is roughly constant per
		// iteration, so it is a larger share of a short read than a long one, and
		// a fast device is therefore reported slower than it is. Measured against
		// per-block times on three MIG partitions of one H100, the fixed-size
		// probe read 4 per cent low on a 1g slice, 6 on a 2g and 12 on the whole
		// card -- an error that grows with speed, which is the shape of a fixed
		// cost divided by a shrinking one, and the ordering the planner divides by
		// is exactly what it distorts.
		//
		// Subtracting one timing from the other cancels that term without needing
		// to know it. If t(S) = c + S/B for an unknown per-iteration cost c, then
		// (S2 - S1) / (t2 - t1) is B exactly, whatever c happens to be. Nothing is
		// fitted and nothing is calibrated; the estimator is the difference
		// quotient of the thing being measured.
		small = 64 << 10  // 256 MiB
		large = 128 << 10 // 512 MiB

		target   = 40 * time.Millisecond
		giveUp   = 1 << 12
		attempts = 3
	)

	// seconds returns the best per-iteration time for one matrix size. Best of
	// several, because everything that perturbs a microbenchmark makes it slower
	// and nothing makes it faster, and the slope wants the least contaminated
	// timing at each end rather than an average of interruptions.
	seconds := func(cols int) float64 {
		w := Zeros(DTypeFloat32, rows, cols)
		x := Zeros(DTypeFloat32, 1, rows)

		// Warmed until the device stops improving, for the same reason
		// MatmulThroughput is: the first passes allocate and raise clocks, and a
		// figure taken from them describes a cold device rather than the one that
		// is about to hold a shard.
		warm := func() time.Duration {
			s := time.Now()
			Eval(Matmul(x, w))
			return time.Since(s)
		}
		prev := warm()
		for range 8 {
			d := warm()
			if d >= prev*9/10 {
				break
			}
			prev = d
		}

		best := 0.0
		for range attempts {
			for rounds := 4; rounds <= giveUp; rounds *= 2 {
				started := time.Now()
				for range rounds {
					// One at a time. MLX is lazy, and a chain evaluated at the end
					// would let it hoist the single read of w out of the loop, which
					// is exactly the read being timed.
					Eval(Matmul(x, w))
				}
				if elapsed := time.Since(started); elapsed >= target {
					per := elapsed.Seconds() / float64(rounds)
					if best == 0 || per < best {
						best = per
					}
					break
				}
			}
		}
		ClearCache()
		return best
	}

	ts := seconds(small)
	tl := seconds(large)
	bytes := float64(rows) * float64(large-small) * 4.0

	// A device fast enough that the two timings are indistinguishable leaves the
	// slope meaningless, and a negative or absurd one is worse than a low one
	// because the planner would divide by it. Falling back to the large read
	// alone reproduces the old behaviour, which is understated but never wrong
	// in sign.
	if dt := tl - ts; dt > 0 {
		if b := bytes / dt / 1e9; b > 0 {
			return b
		}
	}
	if tl > 0 {
		return float64(rows) * float64(large) * 4.0 / tl / 1e9
	}
	return 0
}

package session

import "github.com/ollama/ollama/x/mlxrunner/shard"

// What a stage costs, from what the machine measured about itself and what the
// model asks of it.
//
// This is the part of the planner that can be wrong quietly. The ordering rule
// and the division are exact given their inputs; if the inputs describe the
// machines badly, both solve the wrong problem perfectly. So the terms here are
// derived rather than fitted, in units that can be checked against a stopwatch.
//
// # Generating a token is a memory problem
//
// At batch one a stage multiplies each of its weight matrices by a single
// vector. Every weight is read exactly once and used for two floating-point
// operations, so the stage takes about as long as it takes to read what it
// holds. Arithmetic throughput does not begin to bind until several requests are
// batched together, which is C3's question rather than this one.
//
// That gives the whole cost model:
//
//	stage = overhead + blocks·(block bytes / bandwidth) + head·(head bytes / bandwidth)
//
// Two numbers from the machine, two from the model, and nothing fitted.
//
// # How well it does
//
// On this Mac the bandwidth probe reports 114.8 GB/s. Qwen3-0.6B has 31.5 MB in
// a block and 311 MB in the matrix projecting onto the vocabulary, so the model
// predicts, before any weight is loaded:
//
//	per block   274 us      measured  277 us   (measurements.md M6)
//	head         2709 us    measured 2310 us
//
// The first is within 1% and the second within 17%, from the device alone. The
// planner it replaced used arithmetic throughput, which differed between the two
// machines by 5.09x where the real per-block times differed by 2.43x — it could
// not have produced either number.
//
// # Where it is weakest
//
// Overhead. The Mac spends 2.31 ms per token that belongs to no block and to no
// role, and nothing measured here predicts it: the dispatch probe, the only
// figure with the right shape, accounts for 160 us of it. The other 2.15 ms is
// unexplained, and it is the largest single term in that machine's stage time.
//
// It also happens to be the term that decides where the head goes. Every other
// cost here is proportional to bandwidth, and costs that are all proportional
// make head placement worth nothing — the same work moves to a machine that does
// it faster and the division rebalances until the two are equal again. It is the
// part that does not scale that breaks the tie. So the term the planner knows
// least about is the one its remaining decision turns on, and closing that is
// what the next measurement is for.
//
// Until then the direction is safe rather than the magnitude: understating
// overhead makes the planner *indifferent* about placement, not wrong about it,
// and Ring breaks that indifference towards the machine whose overhead is least.

// Work is what one token asks of a stage, in bytes it has to read.
//
// It is a property of the model alone. Nothing about a machine appears here,
// which is what lets the same figures price every member of a session.
type Work struct {
	// BlockBytes is one transformer block.
	BlockBytes int64

	// HeadBytes is the matrix projecting a hidden state onto the vocabulary,
	// which the head reads once per token on top of its blocks.
	HeadBytes int64
}

// WorkOf reads the model's side of the cost model off its manifest.
func WorkOf(spec shard.Model) Work {
	return Work{BlockBytes: spec.BlockBytes, HeadBytes: spec.HeadBytes}
}

// Known reports whether the model said enough to price anything.
//
// A checkpoint whose manifest does not give block sizes is not an error — it
// plans by the older, cruder rules — but it must not be priced as though every
// block were free.
func (w Work) Known() bool { return w.BlockBytes > 0 }

// Price turns one machine's self-measurement into what a stage on it costs, in
// microseconds.
//
// It reports false when the machine could not measure its own bandwidth, which a
// planner must treat as unknown rather than as slow: a machine that failed to
// run a probe is not a machine with no memory.
func (w Work) Price(c Capability) (Capacity, bool) {
	if !w.Known() || c.Bandwidth <= 0 {
		return Capacity{}, false
	}

	// Gigabytes a second is bytes a microsecond times a thousand, so this is
	// bytes divided by bytes-a-microsecond: microseconds.
	perByte := 1 / (c.Bandwidth * 1e3)

	return Capacity{
		PerBlock: float64(w.BlockBytes) * perByte,
		HeadCost: float64(w.HeadBytes) * perByte,

		// The only measured quantity with the right shape: a cost paid once per
		// token however much the stage holds. It is known to be too small — see
		// above — and is used because a term measured and understated beats a
		// term guessed.
		Overhead: c.Dispatch,
	}, true
}

// PriceProfiled costs a stage from what the machine was measured doing, rather
// than from what its device probe says it should do.
//
// This is the other way to answer the same question, and the one a profiling
// planner takes. It is here so that approach can be run against this one rather
// than reasoned about: on a five-machine fleet the derived model and the
// measured per-block times disagreed by 47% on an A100 and 43% and 37% on two
// A6000s, while agreeing to within 6% on a 3090 and a 4090. A division made from
// the first set is not the division made from the second, and which of them is
// better is a measurement, not an argument.
//
// The cost of getting these numbers is the whole difference between the two
// approaches, and it is not visible in this function. A derived price is
// available from a device probe that takes about two seconds and needs no
// weights. A profiled price needs the weights resident, which means a placement,
// a fetch and a run before anything can be planned -- and on a fleet where the
// fetch is minutes and a re-plan moves which blocks each machine needs, that
// bootstrap is the thing to measure, not the division it eventually produces.
//
// No fallback to the derived model. A machine with no profile is not a slow
// machine and not a machine to guess at; it is a session that was asked for a
// plan of a kind it does not have the inputs for, and Price and PriceProfiled
// answer different questions that must not be silently mixed within one ring.
// Both figures are required. A missing head cost cannot be read as zero, which
// would say being the head is free on that machine and move it there; PipeEdge
// profiles every layer on every device, the embedding and classifier among them,
// so a faithful profile has this number for each member. That it takes a pass
// per candidate placement to collect is a cost of the approach, not a gap to be
// filled in with a guess from the other model.
func PriceProfiled(c Capability) (Capacity, bool) {
	if c.ProfiledBlockUs <= 0 || c.ProfiledHeadUs <= 0 {
		return Capacity{}, false
	}
	return Capacity{
		PerBlock: c.ProfiledBlockUs,
		HeadCost: c.ProfiledHeadUs,

		// Dispatch still, and for the same reason as above: the profiled
		// figures are per-block and per-head, so the cost a stage pays before
		// it holds anything is not in them.
		Overhead: c.Dispatch,
	}, true
}

package session

import "sort"

// Dividing a model across an ordered set of machines, and deciding which of them
// is the head, so that the slowest stage is as fast as it can be.
//
// A ring runs at the speed of its slowest node — every token waits for it — so
// the quantity to minimise is the maximum stage time, not the variance or the
// average. That is the bottleneck objective, and on a chain of contiguous parts
// it can be solved exactly rather than approximated.
//
// # Why exactly, and why the order does not matter here
//
// This is the chain-on-chain partitioning problem: a sequence divided into
// contiguous pieces across processors of differing speed (Pinar, Tabak and
// Aykanat, JPDC 2008). Here every block costs the same on a given machine and
// every boundary carries the same activations, so a stage's time depends only
// on how many blocks it holds, never on where it sits in the ring. Placement is
// therefore independent of the order, and the planner chooses the order
// separately, from measured edge costs, as a travelling-salesman problem.
//
// # Why placing the head is still exact
//
// Choosing the head does not reopen that problem, because in a ring it is not a
// choice of order at all. A ring has no first element: rotating the sequence
// leaves every edge exactly where it was, so the head can be moved to any
// machine without disturbing the ordering reachability chose. What changes is
// only which stage pays the head's cost and where the block ranges fall.
//
// So the head is placed by solving the fixed-order problem once per rotation and
// keeping the best — n exact solutions rather than a search over n! orders.
//
// # What was here before
//
// Blocks divided in proportion to memory. On a Mac and an L40S that gave the
// *faster* machine *more* blocks and left the Mac holding ten of twenty-eight
// while taking 7.39 ms of every 10.72 (measurements.md M4). Memory says what a
// machine can hold; it says nothing about how quickly.
//
// Then blocks divided by speed, with the head still pinned to whichever machine
// somebody typed the command on, and no cost charged for being the head at all.
// That left the head's work — 2.31 ms on the Mac, against 0.277 ms a block —
// invisible to the thing dividing the blocks (M5, M6).

// Capacity is one machine's ability to take blocks.
//
// The three terms are separate because they scale differently, and a planner
// that collapses them cannot make the decision this file exists to make. See
// cost.go for where they come from and how well they predict.
type Capacity struct {
	// PerBlock is how long one block costs here.
	PerBlock float64

	// Overhead is what a stage on this machine costs before it holds a single
	// block, whatever its role.
	//
	// This is the term that makes head placement matter. Where every cost is
	// proportional to how fast a machine is, moving the head is worth nothing:
	// the work is the same work wherever it goes, and the division simply
	// rebalances around it. It is the part that does *not* scale — a fixed cost
	// one machine pays and another does not — that makes one placement better
	// than another.
	Overhead float64

	// HeadCost is what this machine pays on top, if it is the head: reading the
	// matrix that projects a hidden state onto the vocabulary, once per token.
	//
	// On Qwen3-0.6B that matrix is 311 MB against 31.5 MB for a block, so the
	// head's extra work is worth about ten blocks. A planner not charging it
	// hands the head ten blocks it cannot afford, which is what M5 did.
	HeadCost float64

	// MaxBlocks is what memory allows this stage, and MaxHead what it allows if
	// it is the head. Zero means no limit.
	//
	// Two numbers because the head holds an embedding the others do not, so the
	// same machine can take fewer blocks in that role — and head placement is a
	// decision this has to be able to constrain. On Qwen3-0.6B the head's
	// resident share is about ten blocks' worth, so a machine that can hold
	// twelve blocks can hold two as the head.
	//
	// A negative MaxHead means the machine cannot be the head at all: the
	// indivisible part does not fit.
	MaxBlocks int
	MaxHead   int
}

// limit is what memory allows stage i, which depends on whether it is the head.
func limit(i int, s Capacity) int {
	if i == 0 {
		if s.MaxHead != 0 {
			return s.MaxHead
		}
	}
	return s.MaxBlocks
}

// Ring places the head and divides the blocks in one decision.
//
// caps are in ring order. The head may be any of them, because rotating a ring
// changes no edge, and the returned head is an index into caps as given; sizes
// are indexed the same way.
//
// Placements very often tie, and the tie is real rather than an artefact. Where
// every machine's costs are proportional to how fast it is, moving the head is
// worth exactly nothing: the same work lands on a machine that does it
// proportionally faster and the division rebalances until the ring is as fast as
// it was. Only a cost that does *not* scale — Overhead — separates one placement
// from another.
//
// So the head stays at caps[0] unless moving it is worth at least HeadMargin.
// Two machines of the same model measured 119.4 and 118.2 GB/s, and choosing the
// head from a difference that size would move it on noise: the session would
// answer prompts on a different machine each time it was opened, for nothing,
// and nobody could be told why. Anchoring the decision means the head moves when
// there is a reason and stays when there is not.
func Ring(blocks int, caps []Capacity) (int, []int, bool) {
	type placement struct {
		head  int
		sizes []int
		took  float64
	}

	var options []placement
	for r := range caps {
		rot := rotated(caps, r)
		sizes, ok := Partition(blocks, rot)
		if !ok {
			continue
		}
		options = append(options, placement{r, unrotate(sizes, r), Bottleneck(sizes, rot)})
	}
	if len(options) == 0 {
		return 0, nil, false
	}

	// The fastest, with the lowest index winning a tie so that the same input
	// always produces the same plan.
	best := 0
	for i, o := range options {
		if o.took < options[best].took {
			best = i
		} else if o.took == options[best].took && o.head < options[best].head {
			best = i
		}
	}

	// And the incumbent: leaving the head where the ring was written from, which
	// is the machine somebody opened the session on. It may not exist — memory
	// can rule that placement out — in which case there is nothing to defend and
	// the fastest wins outright.
	for _, o := range options {
		if o.head != 0 {
			continue
		}
		if options[best].took > o.took*(1-HeadMargin) {
			return o.head, o.sizes, true
		}
		break
	}
	return options[best].head, options[best].sizes, true
}

// HeadMargin is how much better a placement has to be before the head is moved
// off the machine the session was opened on.
//
// Five per cent, which is above what the cost model can resolve and far below
// what it is for. The model predicts a real per-block time to within 1% and a
// real head cost to within 17% (cost.go), and the placement it was built to
// catch was worth 1.41x — so a difference of a few per cent is not evidence of
// anything, and a difference worth having clears this by a wide margin.
const HeadMargin = 0.05

// rotated returns a ring written from r onwards: the same ring, with a
// different machine at the front. Used on capacities, on members and on block
// counts, which all have to be rotated together or they stop describing the
// same plan.
func rotated[T any](s []T, r int) []T {
	out := make([]T, len(s))
	for i := range s {
		out[i] = s[(r+i)%len(s)]
	}
	return out
}

// unrotate maps sizes taken in rotated order back onto the original one.
func unrotate(sizes []int, r int) []int {
	out := make([]int, len(sizes))
	for i, n := range sizes {
		out[(r+i)%len(sizes)] = n
	}
	return out
}

// Partition divides blocks among stages in their given order, minimising the
// slowest stage. It returns how many blocks each takes, and whether a division
// exists at all.
//
// The first stage is the head and is charged HeadCost. Callers who want the head
// somewhere else want Ring, which is this called once per rotation.
//
// Every stage must end up with at least one block: a member holding none is not
// in the ring, and deciding who takes part is a separate question (§8.1) that
// has already been answered by the time this is called.
func Partition(blocks int, caps []Capacity) ([]int, bool) {
	if blocks <= 0 || len(caps) == 0 || blocks < len(caps) {
		return nil, false
	}
	for _, s := range caps {
		if s.PerBlock <= 0 {
			return nil, false
		}
	}

	// The optimum is one of these. A stage's time is fixed + n·PerBlock for some
	// whole n, so the largest stage time in the best division is a value from
	// this set — which turns a search over the reals into a search over a list.
	// (Nicol's parametric method; Pinar and Aykanat give the same bound.)
	var candidates []float64
	for i, s := range caps {
		top := blocks
		if m := limit(i, s); m > 0 && m < top {
			top = m
		}
		for n := 1; n <= top; n++ {
			candidates = append(candidates, fixed(i, s)+float64(n)*s.PerBlock)
		}
	}
	sort.Float64s(candidates)

	// The smallest candidate that admits a division. sort.Search needs a
	// predicate that is false then true, and feasibility is monotone in the
	// bound: more time cannot make a division impossible.
	i := sort.Search(len(candidates), func(i int) bool {
		_, ok := fill(blocks, caps, candidates[i])
		return ok
	})
	if i == len(candidates) {
		return nil, false
	}
	return fill(blocks, caps, candidates[i])
}

// fixed is what stage i costs before it holds a block. Only the head pays for
// being the head.
func fixed(i int, s Capacity) float64 {
	if i == 0 {
		return s.Overhead + s.HeadCost
	}
	return s.Overhead
}

// fill reports whether a bound admits a division, and returns the one that
// keeps the total compute per trip lowest among those within it.
//
// Feasibility does not depend on the order of the stages: every block costs the
// same on a given machine, so a stage's time depends only on how many blocks it
// holds. The bound admits a division exactly when every stage can hold at least
// one block within it and their capacities together reach the total.
//
// Where the capacities exceed the total, the spare blocks could go anywhere
// without raising the bottleneck, but not without changing the time a token
// takes round the ring: each block adds PerBlock to its stage. So every stage
// starts with one block and the rest go to the fastest stages first, which keeps
// the sum of stage times, and with it the single-user trip, as short as the
// bound allows. (Giving them to the earliest stages in ring order, as this did
// before, left the bottleneck unchanged but could load a slow machine where a
// fast one had room.)
func fill(blocks int, caps []Capacity, bound float64) ([]int, bool) {
	most := make([]int, len(caps))
	room := 0
	for i, s := range caps {
		f := fixed(i, s)
		if f > bound {
			return nil, false
		}
		// Nudged before truncating. Every bound tested is itself a value of
		// fixed + n·PerBlock, so the division below should land on a whole
		// number — and in floating point it lands just under one, truncating to
		// n-1 and declaring the optimum infeasible. That is not a rounding
		// nicety: it made the search skip the best division and return one 16%
		// slower, which only a check against exhaustive search would ever catch.
		n := int((bound-f)/s.PerBlock + 1e-9)
		if m := limit(i, s); m > 0 && n > m {
			n = m
		} else if m < 0 {
			return nil, false // cannot hold the indivisible part of this role
		}
		if n < 1 {
			return nil, false // a stage holding nothing is not in the ring
		}
		most[i] = n
		room += n
	}
	if room < blocks {
		return nil, false
	}

	out := make([]int, len(caps))
	for i := range out {
		out[i] = 1
	}
	left := blocks - len(caps)
	order := make([]int, len(caps))
	for i := range order {
		order[i] = i
	}
	// Fastest first; the lower index wins a tie, so the same input always
	// produces the same plan.
	sort.SliceStable(order, func(a, b int) bool { return caps[order[a]].PerBlock < caps[order[b]].PerBlock })
	for _, i := range order {
		add := most[i] - 1
		if add > left {
			add = left
		}
		out[i] += add
		left -= add
	}
	return out, true
}

// Bottleneck is the slowest stage under a division, which is what the ring runs
// at. caps are in ring order beginning at the head.
func Bottleneck(sizes []int, caps []Capacity) float64 {
	worst := 0.0
	for i := range sizes {
		if t := fixed(i, caps[i]) + float64(sizes[i])*caps[i].PerBlock; t > worst {
			worst = t
		}
	}
	return worst
}

// BestPartition is the true optimum by exhaustive search, for checking the
// exact algorithm on small inputs.
//
// Not for use in a session — it is exponential. It exists because an algorithm
// claimed to be optimal should be made to prove it against something that
// obviously is, and §8.4 asks for the same treatment of the ordering rule.
func BestPartition(blocks int, caps []Capacity) ([]int, bool) {
	var best []int
	bestTime := 0.0

	var walk func(at, left int, acc []int)
	walk = func(at, left int, acc []int) {
		if at == len(caps)-1 {
			if left < 1 {
				return
			}
			if m := limit(at, caps[at]); m > 0 && left > m || m < 0 {
				return
			}
			sizes := append(append([]int{}, acc...), left)
			if t := Bottleneck(sizes, caps); best == nil || t < bestTime {
				best, bestTime = sizes, t
			}
			return
		}
		top := left - (len(caps) - at - 1)
		if m := limit(at, caps[at]); m > 0 && top > m {
			top = m
		} else if m < 0 {
			return
		}
		for n := 1; n <= top; n++ {
			walk(at+1, left-n, append(acc, n))
		}
	}
	walk(0, blocks, nil)
	return best, best != nil
}

// BestRing is the true optimum over every head placement and every division, for
// checking Ring. Exponential in both, and for tests only.
func BestRing(blocks int, caps []Capacity) (int, []int, bool) {
	head, bestTime := -1, 0.0
	var best []int
	for r := range caps {
		rot := rotated(caps, r)
		sizes, ok := BestPartition(blocks, rot)
		if !ok {
			continue
		}
		if t := Bottleneck(sizes, rot); head < 0 || t < bestTime {
			head, bestTime, best = r, t, unrotate(sizes, r)
		}
	}
	if head < 0 {
		return 0, nil, false
	}
	return head, best, true
}

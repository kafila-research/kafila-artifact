package session

import (
	"math"
	"math/rand"
	"testing"
)

// randomCaps draws machines over three orders of magnitude, which is wider than
// any real set and deliberately not modelled on the pair we happen to own.
// Nothing here knows what a GPU is: a stage is a rate and two constants, and the
// algorithm is correct for any of them or it is not correct.
func randomCaps(r *rand.Rand, n, blocks int) []Capacity {
	caps := make([]Capacity, n)
	for i := range caps {
		caps[i] = Capacity{
			// 0.01 to 10 per block: a hundredfold spread, wider than a laptop
			// against a data centre card.
			PerBlock: math.Pow(10, -2+3*r.Float64()),
		}
		if r.Intn(3) == 0 {
			caps[i].Overhead = r.Float64() * 5
		}
		if r.Intn(3) == 0 {
			caps[i].HeadCost = r.Float64() * 5
		}
		if r.Intn(4) == 0 {
			caps[i].MaxBlocks = 1 + r.Intn(blocks)
		}
	}
	return caps
}

// The exact algorithm must match exhaustive search, on machines it has never
// seen.
func TestExactMatchesExhaustiveSearchOnRandomMachines(t *testing.T) {
	r := rand.New(rand.NewSource(20260828))

	for trial := range 400 {
		n := 2 + r.Intn(4)
		blocks := n + r.Intn(20)
		caps := randomCaps(r, n, blocks)

		got, okFast := Partition(blocks, caps)
		want, okSlow := BestPartition(blocks, caps)

		if okFast != okSlow {
			t.Fatalf("trial %d: exact says feasible=%v, exhaustive says %v (blocks=%d caps=%+v)",
				trial, okFast, okSlow, blocks, caps)
		}
		if !okFast {
			continue
		}

		gotT, wantT := Bottleneck(got, caps), Bottleneck(want, caps)
		if gotT > wantT*(1+1e-9) {
			t.Fatalf("trial %d: exact gave a bottleneck of %.6f, exhaustive found %.6f\n  got  %v\n  want %v\n  caps %+v",
				trial, gotT, wantT, got, want, caps)
		}

		sum := 0
		for i, c := range got {
			if c < 1 {
				t.Fatalf("trial %d: stage %d holds nothing", trial, i)
			}
			if m := caps[i].MaxBlocks; m > 0 && c > m {
				t.Fatalf("trial %d: stage %d holds %d blocks, its limit is %d", trial, i, c, m)
			}
			sum += c
		}
		if sum != blocks {
			t.Fatalf("trial %d: %d blocks placed of %d", trial, sum, blocks)
		}
	}
}

// Placing the head must also match exhaustive search, over every placement and
// every division at once.
//
// This is the check that matters most for Ring, because its shortcut — solve the
// fixed-order problem once per rotation — is only valid if rotating really does
// leave the problem otherwise untouched.
func TestRingMatchesExhaustiveSearchOverEveryPlacement(t *testing.T) {
	r := rand.New(rand.NewSource(20260829))

	for trial := range 300 {
		n := 2 + r.Intn(4)
		blocks := n + r.Intn(20)
		caps := randomCaps(r, n, blocks)

		head, got, okFast := Ring(blocks, caps)
		bestHead, want, okSlow := BestRing(blocks, caps)

		if okFast != okSlow {
			t.Fatalf("trial %d: Ring says feasible=%v, exhaustive says %v (blocks=%d caps=%+v)",
				trial, okFast, okSlow, blocks, caps)
		}
		if !okFast {
			continue
		}

		gotT := Bottleneck(rotated(got, head), rotated(caps, head))
		wantT := Bottleneck(rotated(want, bestHead), rotated(caps, bestHead))

		// Within the margin, because Ring deliberately declines to move the head
		// for a small gain — see HeadMargin. What it must never do is leave a
		// large one on the table.
		if gotT > wantT*(1+HeadMargin) {
			t.Fatalf("trial %d: Ring gave %.6f with the head on %d, exhaustive found %.6f with it on %d\n  caps %+v",
				trial, gotT, head, wantT, bestHead, caps)
		}

		sum := 0
		for _, c := range got {
			sum += c
		}
		if sum != blocks {
			t.Fatalf("trial %d: %d blocks placed of %d", trial, sum, blocks)
		}
	}
}

// Writing the same ring from a different machine must not cost the session
// anything worth having.
//
// The claim is about the plan's quality rather than its identity, and it is
// bounded rather than exact. Ring anchors the head on the machine the session
// was opened on and moves it only for a gain worth more than HeadMargin, so
// opening the session somewhere else can cost up to that margin and no more.
// That bound is the deliberate part: it is what stops the head chasing
// measurement noise around a fleet of identical laptops.
func TestWhereTheRingIsWrittenFromCostsNothing(t *testing.T) {
	r := rand.New(rand.NewSource(20260830))

	for trial := range 200 {
		n := 2 + r.Intn(4)
		blocks := n + r.Intn(20)
		caps := randomCaps(r, n, blocks)

		head, sizes, ok := Ring(blocks, caps)
		if !ok {
			continue
		}
		from0 := Bottleneck(rotated(sizes, head), rotated(caps, head))

		for shift := 1; shift < n; shift++ {
			shifted := rotated(caps, shift)
			shiftedHead, shiftedSizes, ok := Ring(blocks, shifted)
			if !ok {
				t.Fatalf("trial %d: feasible written from 0, infeasible written from %d", trial, shift)
			}
			got := Bottleneck(rotated(shiftedSizes, shiftedHead), rotated(shifted, shiftedHead))

			if math.Abs(got-from0) > HeadMargin*math.Max(got, from0) {
				t.Fatalf("trial %d: %.6f written from 0, %.6f written from %d — more than the margin allows\n  caps %+v",
					trial, from0, got, shift, caps)
			}
		}
	}
}

// A faster machine should receive more work, which is the property splitting by
// memory did not have.
func TestTheFasterMachineTakesMore(t *testing.T) {
	sizes, ok := Partition(28, []Capacity{
		{PerBlock: 6}, // slow
		{PerBlock: 1}, // six times faster
	})
	if !ok {
		t.Fatal("no division found")
	}
	if sizes[0] >= sizes[1] {
		t.Fatalf("the slower machine took %d blocks and the faster took %d", sizes[0], sizes[1])
	}
}

// Fixed cost is charged before any block, so a machine carrying it holds fewer.
func TestFixedWorkReducesTheShare(t *testing.T) {
	without, _ := Partition(28, []Capacity{{PerBlock: 1}, {PerBlock: 1}})
	with, _ := Partition(28, []Capacity{{PerBlock: 1, Overhead: 8}, {PerBlock: 1}})
	if with[0] >= without[0] {
		t.Fatalf("carrying fixed work changed the head's share from %d to %d; it should fall",
			without[0], with[0])
	}
}

// Being the head is charged the same way, so the head holds fewer blocks than it
// would have.
//
// This is the mistake M5 made: the head's work was real and nothing subtracted
// it, so the planner handed the head a share it could not keep up with.
func TestTheHeadHoldsFewerBlocksForCarryingTheHead(t *testing.T) {
	without, _ := Partition(28, []Capacity{{PerBlock: 1}, {PerBlock: 1}})
	with, _ := Partition(28, []Capacity{{PerBlock: 1, HeadCost: 8}, {PerBlock: 1}})
	if with[0] >= without[0] {
		t.Fatalf("charging the head changed its share from %d to %d; it should fall",
			without[0], with[0])
	}
}

// The head goes to the machine that can afford it, on the one pair that has
// actually been measured.
//
// The figures are the Mac and the L40S of measurements.md M6, in milliseconds:
// per-block and head cost from each machine's bandwidth against Qwen3-0.6B's
// 31.5 MB block and 311 MB vocabulary projection, and overhead as measured.
// Running the head on the Mac was measured at 1.45x slower than running it on
// the L40S, and the planner has to reach for the same machine unprompted.
func TestTheHeadGoesToTheMachineThatCanAffordIt(t *testing.T) {
	const (
		mac  = 0
		l40s = 1
	)
	caps := []Capacity{
		mac:  {PerBlock: 0.277, Overhead: 2.31, HeadCost: 2.71},
		l40s: {PerBlock: 0.114, Overhead: 0.01, HeadCost: 1.13},
	}

	head, sizes, ok := Ring(28, caps)
	if !ok {
		t.Fatal("no plan found for a pair that has run this model")
	}
	if head != l40s {
		t.Fatalf("the head went to the Mac, which measurement says costs 1.45x (blocks %v)", sizes)
	}

	// And the placement it rejected really is worse, rather than the two being
	// equal and the tiebreak doing the work.
	chosen := Bottleneck(rotated(sizes, head), rotated(caps, head))
	other, _ := Partition(28, rotated(caps, mac))
	rejected := Bottleneck(other, rotated(caps, mac))
	if rejected <= chosen {
		t.Fatalf("the head was moved for nothing: chosen %.3f ms, rejected %.3f ms", chosen, rejected)
	}
	t.Logf("head on the L40S %.3f ms, head on the Mac %.3f ms, %.2fx", chosen, rejected, rejected/chosen)
}

// Where every cost scales with how fast a machine is, moving the head is worth
// nothing, and the planner should say so by not pretending otherwise.
//
// This is the honest limit of the placement decision rather than a bug: the same
// work moved to a faster machine takes proportionally less time there, and the
// division rebalances until the ring is exactly as fast as before. Placement
// only pays where something does not scale — which is why the overhead term
// matters so much, and why it is the one the probes measure worst (cost.go).
func TestPlacementIsNeutralWhenEveryCostScales(t *testing.T) {
	caps := []Capacity{
		{PerBlock: 0.277, HeadCost: 2.71}, // a slow machine
		{PerBlock: 0.114, HeadCost: 1.13}, // a fast one, in the same proportion
	}

	fast, _ := Partition(28, rotated(caps, 1))
	slow, _ := Partition(28, rotated(caps, 0))
	a, b := Bottleneck(fast, rotated(caps, 1)), Bottleneck(slow, rotated(caps, 0))

	if math.Abs(a-b) > 0.01*math.Max(a, b) {
		t.Fatalf("placement changed the bottleneck by more than rounding: %.4f against %.4f", a, b)
	}

	// Having established the two are a wash, the head must stay put. Moving it
	// would cost a person their prompts being answered on somebody else's
	// machine, in exchange for nothing.
	if head, _, ok := Ring(28, caps); !ok || head != 0 {
		t.Fatalf("the head moved to %d for a gain of nothing", head)
	}

	// Including when a term that does not scale exists but is tiny: two of the
	// same laptop measured 119.4 and 118.2 GB/s, and that is not a reason to
	// answer somebody's prompts on the other one.
	caps[0].Overhead, caps[1].Overhead = 0.02, 0.01
	if head, _, ok := Ring(28, caps); !ok || head != 0 {
		t.Fatalf("the head moved to %d on a difference smaller than the model can resolve", head)
	}
}

// Memory can make a division impossible however the time works out.
func TestAMemoryLimitCanMakeItInfeasible(t *testing.T) {
	if _, ok := Partition(28, []Capacity{
		{PerBlock: 1, MaxBlocks: 3},
		{PerBlock: 1, MaxBlocks: 3},
	}); ok {
		t.Fatal("28 blocks were divided between two machines that can hold three each")
	}
}

// Among the divisions that reach the best bottleneck, the exact algorithm must
// return one with the lowest total compute per trip: spare blocks go to the
// fastest stages, wherever they sit in the ring.
func TestSpareBlocksGoToTheFastestStages(t *testing.T) {
	r := rand.New(rand.NewSource(20261210))

	for trial := range 400 {
		n := 2 + r.Intn(4)
		blocks := n + r.Intn(16)
		caps := randomCaps(r, n, blocks)

		got, ok := Partition(blocks, caps)
		if !ok {
			continue
		}
		best := Bottleneck(got, caps)

		// Exhaustively, the least total compute among divisions no slower than
		// the bottleneck the algorithm reached.
		total := func(sizes []int) float64 {
			t := 0.0
			for i, c := range sizes {
				t += fixed(i, caps[i]) + float64(c)*caps[i].PerBlock
			}
			return t
		}
		least := -1.0
		var walk func(at, left int, acc []int)
		walk = func(at, left int, acc []int) {
			if at == n-1 {
				if left < 1 {
					return
				}
				if m := limit(at, caps[at]); m > 0 && left > m || m < 0 {
					return
				}
				sizes := append(append([]int{}, acc...), left)
				if Bottleneck(sizes, caps) <= best*(1+1e-9) {
					if t := total(sizes); least < 0 || t < least {
						least = t
					}
				}
				return
			}
			top := left - (n - at - 1)
			if m := limit(at, caps[at]); m > 0 && top > m {
				top = m
			} else if m < 0 {
				return
			}
			for c := 1; c <= top; c++ {
				walk(at+1, left-c, append(acc, c))
			}
		}
		walk(0, blocks, nil)

		if least >= 0 && total(got) > least*(1+1e-9) {
			t.Fatalf("trial %d: total compute %.6f, but %.6f is reachable at the same bottleneck %.6f\n  got  %v\n  caps %+v",
				trial, total(got), least, best, got, caps)
		}
	}
}

// A slow machine first in the ring must not take spare blocks a faster one
// later in the ring has room for.
func TestASlowFirstStageDoesNotTakeTheSpareBlocks(t *testing.T) {
	caps := []Capacity{
		{PerBlock: 1.5, Overhead: 0}, // the head, and the slowest
		{PerBlock: 1, Overhead: 0},
		{PerBlock: 1, Overhead: 0},
	}
	// 6 blocks: the best bottleneck is 3, at which the head could hold two and
	// each fast stage three, eight in all. The two spare blocks belong on the
	// fast stages (1, 3, 2 costs 6.5 per trip); taken in ring order they would
	// load the head (2, 3, 1 costs 7) for the same bottleneck.
	got, ok := Partition(6, caps)
	if !ok {
		t.Fatal("no division")
	}
	if got[0] != 1 {
		t.Fatalf("the slow head took %d blocks (%v); the spare belongs on a fast stage", got[0], got)
	}
}

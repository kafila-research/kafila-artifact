package session

import (
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

func members(ws ...int64) []Member {
	out := make([]Member, len(ws))
	for i, w := range ws {
		out[i] = Member{
			ID:         i,
			Host:       "10.0.0." + string(rune('1'+i)),
			Capability: Capability{Name: "m", WorkingSet: w, Port: 9301 + i, ServePort: 9300 + i},
		}
	}
	return out
}

func plan(t *testing.T, blocks int, ws ...int64) Plan {
	t.Helper()
	p, err := BuildPlan("m", shard.Model{Blocks: blocks, TiedEmbeddings: true}, members(ws...))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	return p
}

// The whole model must be covered exactly once. A gap or an overlap loads a
// model that runs and produces confident nonsense, which is the failure mode
// this package exists to make impossible to configure by hand.
func TestPlanCoversEveryBlockExactlyOnce(t *testing.T) {
	cases := [][]int64{
		{1, 1},
		{64 << 30, 8 << 30},
		{8 << 30, 64 << 30},
		{16 << 30, 16 << 30, 16 << 30},
		{0, 0},
		{96 << 30, 1},
	}

	for _, ws := range cases {
		for _, blocks := range []int{2, 3, 28, 80} {
			if blocks < len(ws) {
				continue
			}
			p := plan(t, blocks, ws...)

			seen := 0
			for i, a := range p.Assignments {
				if a.Blocks.Start != seen {
					t.Fatalf("ws=%v blocks=%d: assignment %d starts at %d, expected %d",
						ws, blocks, i, a.Blocks.Start, seen)
				}
				if a.Blocks.Len() < 1 {
					t.Fatalf("ws=%v blocks=%d: assignment %d owns nothing", ws, blocks, i)
				}
				seen = a.Blocks.End
			}
			if seen != blocks {
				t.Fatalf("ws=%v blocks=%d: plan covers %d blocks", ws, blocks, seen)
			}
		}
	}
}

// The head owns both ends of the model, and exactly one node owns the final
// norm. Two tails would apply it twice; none would skip it.
func TestRolesSitAtTheEnds(t *testing.T) {
	p := plan(t, 28, 32<<30, 16<<30, 16<<30)

	if !p.Assignments[0].Head {
		t.Error("member 0 is not the head")
	}
	heads, tails := 0, 0
	for _, a := range p.Assignments {
		if a.Head {
			heads++
		}
		if a.Tail {
			tails++
		}
	}
	if heads != 1 || tails != 1 {
		t.Errorf("got %d heads and %d tails, want one of each", heads, tails)
	}
	if !p.Assignments[len(p.Assignments)-1].Tail {
		t.Error("the last member is not the tail")
	}
}

// Every node forwards to the next, and the last closes the ring on the head's
// return address. A ring that does not close hangs rather than failing.
func TestRingClosesOnTheReturnAddress(t *testing.T) {
	p := plan(t, 28, 32<<30, 16<<30, 16<<30)

	for i, a := range p.Assignments[:len(p.Assignments)-1] {
		want := p.Members[i+1].Addr()
		if a.Next != want {
			t.Errorf("member %d forwards to %q, want %q", i, a.Next, want)
		}
	}
	// The ring closes on the head, wherever it is, on the same address the head
	// accepts every other edge on. There is no separate return port any more:
	// in a ring the head has one predecessor like everybody else.
	if last, want := p.Assignments[len(p.Assignments)-1], p.Members[0].Addr(); last.Next != want {
		t.Errorf("the ring closes on %q, want the head at %q", last.Next, want)
	}
}

// The head is placed by cost, not by who typed the command.
//
// The two machines are the Mac and the L40S of measurements.md M6, given to the
// planner the wrong way round: bandwidths that predict their real per-block
// times, and the Mac's 2.31 ms of per-token overhead against the L40S's
// negligible amount. Running the head on the Mac was measured at 1.45x slower,
// so the planner has to reach past the machine hosting the session.
//
// The overhead figures are what make this test mean anything. Bandwidth alone
// would leave the two placements exactly tied — see
// TestPlacementIsNeutralWhenEveryCostScales — because a cost that scales with
// the machine can be moved between machines for free.
func TestTheHeadMovesToTheMachineThatCanAffordIt(t *testing.T) {
	ms := members(16<<30, 16<<30)
	ms[0].Capability.Bandwidth, ms[0].Capability.Dispatch = 114.8, 2310
	ms[1].Capability.Bandwidth, ms[1].Capability.Dispatch = 276, 10

	p, err := BuildPlan("m", shard.Model{
		Blocks: 28, TiedEmbeddings: true,
		BlockBytes: 31_500_000, HeadBytes: 311_000_000,
	}, ms)
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}

	if got := p.Assignments[0].MemberID; got != 1 {
		t.Fatalf("the head went to member %d, want the machine with twice the bandwidth", got)
	}
	if !p.Assignments[0].Head {
		t.Fatal("the first assignment is not the head")
	}

	// Everything that names the head has to follow it, or members send prompts
	// to a machine that cannot answer them and the ring closes on nobody.
	if want := ms[1].Addr(); p.Assignments[len(p.Assignments)-1].Next != want {
		t.Errorf("the ring closes on %q, want the head at %q",
			p.Assignments[len(p.Assignments)-1].Next, want)
	}
	if want := "10.0.0.2:9301"; p.ServeAddr != want {
		t.Errorf("prompts are advertised at %q, want the head at %q", p.ServeAddr, want)
	}
}

// A bigger machine should carry more of the model, which is the only claim the
// proportional planner actually makes.
func TestLargerMachineCarriesMore(t *testing.T) {
	p := plan(t, 28, 64<<30, 8<<30)

	big, small := p.Assignments[0].Blocks.Len(), p.Assignments[1].Blocks.Len()
	if big <= small {
		t.Errorf("the 64 GiB machine holds %d blocks and the 8 GiB one holds %d", big, small)
	}
}

// With nothing to go on, dividing evenly is the honest fallback; guessing is
// not.
func TestUnknownCapacityDividesEvenly(t *testing.T) {
	p := plan(t, 28, 0, 0)

	if a, b := p.Assignments[0].Blocks.Len(), p.Assignments[1].Blocks.Len(); a != 14 || b != 14 {
		t.Errorf("got %d and %d blocks, want an even split", a, b)
	}
}

// More members than blocks cannot be satisfied, and saying so beats handing
// somebody an empty range that fails later inside a model load.
func TestRefusesMoreMembersThanBlocks(t *testing.T) {
	_, err := BuildPlan("m", shard.Model{Blocks: 2}, members(1, 1, 1))
	if err == nil {
		t.Fatal("planned 3 members onto a 2-block model without complaint")
	}
}

// A ring has to close on something. The head's address is no longer handed in
// by the host, so the refusal has to come from the head itself having none.
func TestRefusesWhenTheHeadHasNoAddress(t *testing.T) {
	anonymous := []Member{
		{ID: 0, Capability: Capability{Name: "a"}},
		{ID: 1, Capability: Capability{Name: "b"}},
	}
	if _, err := BuildPlan("m", shard.Model{Blocks: 28}, anonymous); err == nil {
		t.Fatal("planned a ring with nothing to close on")
	}
}

// A member has to be told where prompts go, because it cannot answer one
// itself: only the head owns the embedding and the sampler.
func TestPlanCarriesTheHeadAddress(t *testing.T) {
	p := plan(t, 28, 16<<30, 16<<30)
	if p.ServeAddr != "10.0.0.1:9300" {
		t.Errorf("plan advertises %q as the place to send prompts", p.ServeAddr)
	}
}

// Pinning the head is the control for the head-placement decision, so it has to
// actually hold it still — and the plan it produces has to be a valid plan, not
// the moved plan with a flag set.
//
// The division is redone rather than rotated back, because the head's share is
// smaller precisely because it is the head: rotating the moved sizes would put
// the head's reduced share on a machine that is no longer carrying the head.
func TestPinningTheHeadHoldsItAndRedividesAroundIt(t *testing.T) {
	ms := members(16<<30, 16<<30)
	ms[0].Capability.Bandwidth, ms[0].Capability.Dispatch = 114.8, 2310
	ms[1].Capability.Bandwidth, ms[1].Capability.Dispatch = 276, 10

	spec := shard.Model{
		Blocks: 28, TiedEmbeddings: true,
		BlockBytes: 31_500_000, HeadBytes: 311_000_000,
	}

	moved, err := BuildPlanWith("m", spec, ms, Policy{})
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	pinned, err := BuildPlanWith("m", spec, ms, Policy{PinHead: true})
	if err != nil {
		t.Fatalf("BuildPlan pinned: %v", err)
	}

	if moved.Assignments[0].MemberID != 1 {
		t.Fatalf("unpinned, the head went to member %d, want the faster machine", moved.Assignments[0].MemberID)
	}
	if pinned.Assignments[0].MemberID != 0 {
		t.Fatalf("pinned, the head went to member %d, want it held at the host", pinned.Assignments[0].MemberID)
	}

	// Still a whole model, divided among everybody.
	seen := 0
	for i, a := range pinned.Assignments {
		if a.Blocks.Start != seen || a.Blocks.Len() < 1 {
			t.Fatalf("pinned assignment %d is %s, expected to continue from %d", i, a.Blocks, seen)
		}
		seen = a.Blocks.End
	}
	if seen != spec.Blocks {
		t.Fatalf("pinned plan covers %d blocks of %d", seen, spec.Blocks)
	}

	// And the control is genuinely the worse plan, or it is not measuring
	// anything: the head is on the machine that cannot afford it.
	if pinned.Assignments[0].Blocks.Len() >= moved.Assignments[0].Blocks.Len() {
		t.Errorf("the pinned head holds %d blocks and the moved head %d; the pinned one carries the vocabulary projection on the slower machine and should hold fewer",
			pinned.Assignments[0].Blocks.Len(), moved.Assignments[0].Blocks.Len())
	}
}

// The baselines have to be the naive thing, or the comparison flatters the
// planner by beating a straw man.
func TestBaselinesDivideNaively(t *testing.T) {
	ms := members(64<<30, 8<<30)
	ms[0].Capability.Bandwidth, ms[0].Capability.Dispatch = 114.8, 2310
	ms[1].Capability.Bandwidth, ms[1].Capability.Dispatch = 276, 10
	spec := shard.Model{
		Blocks: 28, TiedEmbeddings: true,
		BlockBytes: 31_500_000, HeadBytes: 311_000_000,
	}

	even, err := BuildPlanWith("m", spec, ms, Policy{Baseline: "even"})
	if err != nil {
		t.Fatalf("even: %v", err)
	}
	if a, b := even.Assignments[0].Blocks.Len(), even.Assignments[1].Blocks.Len(); a != 14 || b != 14 {
		t.Errorf("even split gave %d and %d blocks", a, b)
	}

	// Memory-proportional is the planner this one replaced, and on this pair it
	// is actively perverse: the machine with eight times the memory is the
	// slower one, so it is handed most of the model.
	mem, err := BuildPlanWith("m", spec, ms, Policy{Baseline: "memory"})
	if err != nil {
		t.Fatalf("memory: %v", err)
	}
	if mem.Assignments[0].Blocks.Len() <= mem.Assignments[1].Blocks.Len() {
		t.Errorf("memory split gave the 64 GiB machine %d blocks and the 8 GiB one %d",
			mem.Assignments[0].Blocks.Len(), mem.Assignments[1].Blocks.Len())
	}

	// And the planner must differ from both, or there is nothing to measure.
	planned, err := BuildPlanWith("m", spec, ms, Policy{})
	if err != nil {
		t.Fatalf("planned: %v", err)
	}
	if planned.Assignments[0].Blocks.Len() == 14 {
		t.Error("the planner produced the even split; the comparison would be vacuous")
	}
}

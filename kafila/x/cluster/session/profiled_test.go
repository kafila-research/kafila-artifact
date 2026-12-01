package session

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// The five-machine US fleet, as it actually measured on qwen3-8b.
//
// Bandwidth and dispatch are what each device's own probe reported and what the
// planner divided by. BlockUs is what that machine was then observed to spend on
// one block, fitted across the four allocations it ran, and HeadUs what the head
// paid on top. The gap between the two columns is the whole reason a profiled
// baseline is worth running: the probe is within a few per cent on the consumer
// cards and roughly a third low on the datacentre ones.
type profiledMachine struct {
	name      string
	bandwidth float64 // GB/s, from the device probe
	dispatch  float64 // microseconds
	blockUs   float64 // microseconds a block, measured
	headUs    float64 // microseconds extra as head, measured
	memory    int64
}

// Head costs: the A100's is measured, since it was the head in every cell that
// ran. The others are what reading a 1.245 GB unembedding costs at the rate each
// machine was measured reading a 394 MB block, which is the number a profiling
// pass with the head pinned to that machine would have produced. PipeEdge
// profiles every layer on every device and would hold all five; collecting them
// takes a pass per placement, which is a cost of the approach and is the thing
// worth reporting about it.
func usFleet() []profiledMachine {
	return []profiledMachine{
		{"a100-dm3", 908.2, 22.6, 288, 954, 80 << 30},
		{"rtx3090-il", 689.4, 28.3, 569, 1798, 24 << 30},
		{"rtx4090-ia", 711.1, 23.6, 519, 1640, 24 << 30},
		{"a6000-kc1", 438.5, 46.8, 640, 2022, 48 << 30},
		{"a6000-kc2", 440.6, 43.5, 685, 2164, 48 << 30},
	}
}

// qwen3-8b: 36 blocks of about 394 MB, and an unembedding of about 1.2 GB.
func qwen8bMeasured() shard.Model {
	return shard.Model{
		Blocks: 36, BlockBytes: 394_000_000,
		HeadBytes: 1_245_000_000, HeadResident: 1_245_000_000,
		KVBytesPerToken: 4096, Context: 40960,
	}
}

func fleetMembers(fleet []profiledMachine, withProfile bool) []Member {
	out := make([]Member, len(fleet))
	for i, m := range fleet {
		c := Capability{
			Name: m.name, WorkingSet: m.memory, GPU: true,
			Bandwidth: m.bandwidth, Dispatch: m.dispatch,
			Port: 9301 + i, ServePort: 9300 + i,
		}
		if withProfile {
			c.ProfiledBlockUs, c.ProfiledHeadUs = m.blockUs, m.headUs
		}
		out[i] = Member{ID: i, Host: fmt.Sprintf("10.0.0.%d", i+1), Capability: c}
	}
	return out
}

// trueBottleneck scores a division by what it would really cost, using the
// measured per-block figures whichever model produced the division.
//
// This is the only fair way to compare them. Each planner believes its own
// prices, so asking either what its plan costs returns the number it optimised
// and both look good. What matters is what the machines would actually do.
func trueBottleneck(t *testing.T, fleet []profiledMachine, plan Plan) float64 {
	t.Helper()
	by := map[string]profiledMachine{}
	for _, m := range fleet {
		by[m.name] = m
	}
	worst := 0.0
	for _, a := range plan.Assignments {
		name := plan.Members[a.MemberID].Capability.Name
		m, ok := by[name]
		if !ok {
			t.Fatalf("plan named a machine the fleet does not have: %q", name)
		}
		cost := m.dispatch + float64(a.Blocks.Len())*m.blockUs
		if a.Head {
			cost += m.headUs
		}
		if cost > worst {
			worst = cost
		}
	}
	return worst
}

func planWith(t *testing.T, fleet []profiledMachine, baseline string) Plan {
	t.Helper()
	p, err := BuildPlanWith("qwen3-8b", qwen8bMeasured(), fleetMembers(fleet, baseline == "pipeedge"),
		Policy{Baseline: baseline, Concurrency: 4})
	if err != nil {
		t.Fatalf("%s: %v", baseline, err)
	}
	return p
}

// A profiled division beats a derived one on the fleet where the probe is wrong.
//
// This is the comparison a reviewer is entitled to, and it is not one this
// project wins. PipeEdge profiles resident weights, and on these five machines
// that produces a better-balanced ring than planning from a device probe --
// because the probe under-measures the A100 and both A6000s by about a third and
// the planner then hands their blocks to the cards it measured correctly.
//
// The test asserts the direction rather than a margin. If the derived model is
// ever fixed to the point where it matches, this should be changed to say so
// rather than deleted: the interesting claim would then be the new one.
func TestProfilingBeatsTheDeviceProbeOnThisFleet(t *testing.T) {
	fleet := usFleet()

	derived := planWith(t, fleet, "")
	profiled := planWith(t, fleet, "pipeedge")

	d := trueBottleneck(t, fleet, derived)
	p := trueBottleneck(t, fleet, profiled)

	t.Logf("derived  bottleneck %.0f us  %v", d, shares(derived))
	t.Logf("profiled bottleneck %.0f us  %v", p, shares(profiled))

	if p > d {
		t.Fatalf("profiling was supposed to be at least as good as the probe here, "+
			"but its bottleneck is %.0f us against %.0f", p, d)
	}
	if p == d {
		t.Logf("the two agree on this fleet; the probe's error is not costing anything here")
	}
}

// The derived planner under-loads the machine its probe under-measures.
//
// Named separately from the comparison above because it is the mechanism rather
// than the outcome, and because it is the thing to fix. The A100's measured cost
// per block is roughly half of everyone else's, so a division that prices it
// correctly gives it distinctly more than an equal share of 36 blocks.
func TestTheProbeUnderloadsTheFastestMachine(t *testing.T) {
	fleet := usFleet()

	derived := shares(planWith(t, fleet, ""))
	profiled := shares(planWith(t, fleet, "pipeedge"))

	if profiled["a100-dm3"] <= derived["a100-dm3"] {
		t.Fatalf("expected the profiled plan to give the A100 more than the derived one did, "+
			"got %d against %d", profiled["a100-dm3"], derived["a100-dm3"])
	}
	t.Logf("a100 holds %d blocks derived, %d profiled, of %d",
		derived["a100-dm3"], profiled["a100-dm3"], qwen8bMeasured().Blocks)
}

// A profiled plan without a profile is refused, not approximated.
//
// The two prices answer different questions and a ring must not mix them. A
// silent fallback to the derived model would make the baseline unfalsifiable:
// every cell would produce a number and none of them would say which planner
// had produced it.
func TestAProfiledPlanNeedsAProfile(t *testing.T) {
	_, err := BuildPlanWith("qwen3-8b", qwen8bMeasured(), fleetMembers(usFleet(), false),
		Policy{Baseline: "pipeedge", Concurrency: 4})
	if err == nil {
		t.Fatal("a pipeedge plan was built from machines that reported no measured cost")
	}
	t.Logf("refused: %v", err)
}

func shares(p Plan) map[string]int {
	out := map[string]int{}
	for _, a := range p.Assignments {
		out[p.Members[a.MemberID].Capability.Name] = a.Blocks.Len()
	}
	return out
}

// Under membership selection, as a live session plans by default, the
// profiled baseline chooses members by its own prices and still refuses
// without a profile.
func TestAProfiledPlanSelectsMembersByItsOwnPrices(t *testing.T) {
	fleet := usFleet()
	p, err := BuildPlanWith("qwen3-8b", qwen8bMeasured(), fleetMembers(fleet, true),
		Policy{Baseline: BaselinePipeEdge, Membership: MembershipAuto, Concurrency: 4})
	if err != nil {
		t.Fatal(err)
	}
	if p.Predicted <= 0 {
		t.Errorf("a profiled plan predicted %.1f tok/s; its own prices should price it", p.Predicted)
	}
	t.Logf("selected %v, observing %v, predicted %.1f tok/s", shares(p), namesOf(p.Observers), p.Predicted)
	if _, err := BuildPlanWith("qwen3-8b", qwen8bMeasured(), fleetMembers(fleet, false),
		Policy{Baseline: BaselinePipeEdge, Membership: MembershipAuto, Concurrency: 4}); err == nil {
		t.Error("a profiled plan under selection was built from machines with no profile")
	}
}

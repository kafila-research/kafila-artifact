package session

import "testing"

// What cache is reserved for and what is admitted must be one decision.
//
// The planner sets memory aside for Policy.Concurrency requests on every node.
// The runner decides how many to admit. Nothing checks that they agree, and
// both directions of disagreement have now been paid for:
//
//   - reserving for one while admitting four exhausted a node mid-request,
//     which is what --concurrency was added to fix;
//   - reserving for twelve while admitting four was quieter and worse to
//     measure against. Memory was withheld that nothing could use, two
//     allocations were refused for want of it, and a twelve-client load
//     returned four clients' throughput with thirteen times the wait -- which
//     reads as a ceiling being reached rather than a queue being formed.
//
// So the figure travels with the plan, and every node is handed the number it
// was planned around.
func TestConcurrencyTravelsWithThePlan(t *testing.T) {
	ms := members(16<<30, 16<<30, 16<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 500, 10
	}

	plan, err := BuildPlanWith("m", qwen(), ms, Policy{Concurrency: 12, Context: 4096})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if plan.Concurrency != 12 {
		t.Fatalf("the plan carries concurrency %d; a node cannot admit what it "+
			"was planned around if it is never told", plan.Concurrency)
	}

	// And it is the figure the reservation used, not a separate one.
	room := RoomOf(qwen(), 4096, plan.Concurrency)
	if room.KVPerBlock != RoomOf(qwen(), 4096, 12).KVPerBlock {
		t.Errorf("the plan's concurrency and the reservation's disagree")
	}

	// Unset is planned for one request, and the plan says one. It once said
	// zero, which the runner read as "use your own default" and admitted four
	// requests into cache reserved for one.
	bare, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 4096})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if bare.Concurrency != 1 {
		t.Errorf("an unset policy produced concurrency %d, want the 1 its cache was reserved for", bare.Concurrency)
	}
}

// A directly-addressed session is planned under the policy its host was given,
// as one formed through a rendezvous is. It was once planned with an empty
// policy, reserving cache for one request whatever --concurrency said.
func TestADirectSessionPlansUnderItsPolicy(t *testing.T) {
	ms := members(16<<30, 16<<30, 16<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 500, 10
	}
	c := NewCoordinator("m", qwen(), len(ms), Policy{Concurrency: 6, Context: 2048, Baseline: "even"})
	c.members, c.advertised = ms, ms[0].Host
	if err := c.build(); err != nil {
		t.Fatalf("build: %v", err)
	}
	if c.plan.Concurrency != 6 {
		t.Errorf("planned for %d requests, want the 6 the policy named", c.plan.Concurrency)
	}
	// 28 blocks over three is 10, 9 and 9, which is what even means.
	lo, hi := qwen().Blocks, 0
	for _, a := range c.plan.Assignments {
		lo, hi = min(lo, a.Blocks.Len()), max(hi, a.Blocks.Len())
	}
	if hi-lo > 1 {
		t.Errorf("baseline even was not applied: shares from %d to %d", lo, hi)
	}
}

// The plan says what context it reserved cache for, as resolved: the policy's,
// or the model's own maximum where the policy named none or more.
func TestThePlanSaysWhatContextItReservedFor(t *testing.T) {
	ms := members(16<<30, 16<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 500, 10
	}
	for _, tt := range []struct{ asked, want int }{{4096, 4096}, {0, qwen().Context}, {1 << 20, qwen().Context}} {
		p, err := BuildPlanWith("m", qwen(), ms, Policy{Context: tt.asked})
		if err != nil {
			t.Fatal(err)
		}
		if p.Context != tt.want {
			t.Errorf("asked %d, plan says %d, want %d", tt.asked, p.Context, tt.want)
		}
	}
}

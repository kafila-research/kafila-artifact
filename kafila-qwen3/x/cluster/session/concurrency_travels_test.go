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

	// Unset stays unset, so a session that says nothing leaves the runner its
	// own default rather than being handed a zero that means "none".
	bare, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 4096})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if bare.Concurrency != 0 {
		t.Errorf("an unset policy produced concurrency %d, want 0 so the runner "+
			"keeps its default", bare.Concurrency)
	}
}

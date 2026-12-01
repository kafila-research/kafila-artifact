package session

import (
	"encoding/json"
	"testing"
)

// A drafter lives on the head, so its memory comes out of the head's share and
// nobody else's.
func TestTheDrafterIsChargedToTheHead(t *testing.T) {
	m := Capability{WorkingSet: 8 << 30}
	without := Policy{Context: 4096}.room(qwen(), Drafter{})
	with := Policy{Context: 4096}.room(qwen(), Drafter{Name: "d", Bytes: 2 << 30})

	if a, b := without.MaxBlocks(m, true), with.MaxBlocks(m, true); b >= a {
		t.Errorf("as head, %d blocks with a drafter and %d without", b, a)
	}
	if a, b := without.MaxBlocks(m, false), with.MaxBlocks(m, false); a != b {
		t.Errorf("an ordinary stage lost room to a drafter it does not hold: %d against %d", b, a)
	}
}

// A fleet that fits the model but not the model and a drafter must be refused
// when the policy insists on speculating, not planned full and then asked to
// load a second model on the head.
func TestAFleetWithNoRoomForADrafterIsRefused(t *testing.T) {
	ms := members(3<<30, 3<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 100, 100
	}
	policy := Policy{Context: 2048}
	if _, err := BuildPlanWith("m", qwen(), ms, policy); err != nil {
		t.Fatalf("the model alone should fit: %v", err)
	}
	policy.Drafters = []Drafter{{Name: "d", Bytes: 4 << 30}}
	if _, err := BuildPlanWith("m", qwen(), ms, policy); err == nil {
		t.Fatal("planned a head with no room for its drafter")
	}
}

// With room to spare elsewhere, the planner moves blocks off the head rather
// than refusing.
func TestTheHeadGivesUpBlocksForADrafter(t *testing.T) {
	ms := members(6<<30, 6<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 100, 100
	}
	headBlocks := func(p Plan) int {
		for _, a := range p.Assignments {
			if a.Head {
				return a.Blocks.Len()
			}
		}
		t.Fatal("no head in the plan")
		return 0
	}

	plain, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 16384})
	if err != nil {
		t.Fatalf("plan without a drafter: %v", err)
	}
	drafting, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 16384, Drafters: []Drafter{{Name: "d", Bytes: 2 << 30}}})
	if err != nil {
		t.Fatalf("plan with a drafter: %v", err)
	}
	if headBlocks(drafting) > headBlocks(plain) {
		t.Errorf("the head took %d blocks with a drafter and %d without", headBlocks(drafting), headBlocks(plain))
	}
	room := Policy{Context: 16384}.room(qwen(), Drafter{Name: "d", Bytes: 2 << 30})
	for _, a := range drafting.Assignments {
		if a.Head {
			if cap := room.MaxBlocks(ms[0].Capability, true); cap > 0 && a.Blocks.Len() > cap {
				t.Errorf("the head holds %d blocks and has room for %d beside its drafter", a.Blocks.Len(), cap)
			}
		}
	}
}

// Every member receives the plan, but only the head acts on the drafter, so it
// has to survive the trip.
func TestThePlanCarriesTheDrafter(t *testing.T) {
	p, err := BuildPlanWith("m", qwen(), members(24<<30, 24<<30), Policy{Context: 4096, Drafters: []Drafter{{Name: "qwen3-0.6b"}}})
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var back Plan
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if back.Drafter != "qwen3-0.6b" {
		t.Errorf("the plan arrived with drafter %q", back.Drafter)
	}
}

package session

import (
	"encoding/json"
	"testing"
)

// Residency replaces the reservation of every request's cache at full context
// with one request's, so the same machine holds more blocks.
func TestResidencyLeavesRoomForMoreBlocks(t *testing.T) {
	m := Capability{WorkingSet: 8 << 30}
	full := Policy{Context: 40960, Concurrency: 4}.room(qwen(), Drafter{})
	resident := Policy{Context: 40960, Concurrency: 4, Residency: true}.room(qwen(), Drafter{})
	if a, b := full.MaxBlocks(m, false), resident.MaxBlocks(m, false); b <= a {
		t.Errorf("with residency the machine holds %d blocks, without %d", b, a)
	}
}

// However full a node is, its budget covers one request's cache on its blocks,
// since the request whose frame is arriving has to be resident; and a node with
// room for every request parks nothing.
func TestABudgetCoversOneRequestAndNoMoreThanAll(t *testing.T) {
	r := Policy{Context: 40960, Concurrency: 4, Residency: true}.room(qwen(), Drafter{})
	m := Capability{WorkingSet: 8 << 30}
	for n := 1; n <= r.MaxBlocks(m, false); n++ {
		b := r.Budget(m, false, n)
		if b != 0 && b < int64(n)*r.KVPerRequest {
			t.Fatalf("%d blocks were budgeted %d bytes, less than one request's %d", n, b, int64(n)*r.KVPerRequest)
		}
		if b > int64(n)*r.KVPerBlock {
			t.Fatalf("%d blocks were budgeted %d bytes, more than every request's %d", n, b, int64(n)*r.KVPerBlock)
		}
	}
	if b := r.Budget(Capability{WorkingSet: 1 << 40}, false, 28); b != 0 {
		t.Errorf("a machine with room for every request was budgeted %d bytes", b)
	}
	if b := (Policy{Context: 40960, Concurrency: 4}).room(qwen(), Drafter{}).Budget(m, false, 4); b != 0 {
		t.Errorf("without residency a machine was budgeted %d bytes", b)
	}
}

// One ring, one large card and one small: the small one parks what it cannot
// hold and the large one keeps everything, which one budget for all could not
// say.
func TestBudgetsFollowEachMachinesMemory(t *testing.T) {
	ms := members(80<<30, 24<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 900, 100
	}
	p, err := BuildPlanWith("m", qwen8b(), ms, Policy{Context: 40960, Concurrency: 8, Residency: true})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	budget := map[int64]int64{}
	for _, a := range p.Assignments {
		for _, m := range p.Members {
			if m.ID == a.MemberID {
				budget[m.Capability.WorkingSet] = a.KVBudget
			}
		}
	}
	if budget[80<<30] != 0 {
		t.Errorf("the 80 GB card was budgeted %d bytes; it has room for every request", budget[80<<30])
	}
	if b := budget[24<<30]; b <= 0 || b > 24<<30 {
		t.Errorf("the 24 GB card was budgeted %d bytes", b)
	}
}

// Every member applies its own budget, so each travels in its assignment.
func TestTheAssignmentCarriesTheBudget(t *testing.T) {
	ms := members(24<<30, 24<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 900, 100
	}
	p, err := BuildPlanWith("m", qwen8b(), ms, Policy{Context: 40960, Concurrency: 8, Residency: true})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	raw, _ := json.Marshal(p)
	var back Plan
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	for i, a := range back.Assignments {
		if a.KVBudget != p.Assignments[i].KVBudget || a.KVBudget == 0 {
			t.Errorf("member %d arrived with budget %d, planned %d", a.MemberID, a.KVBudget, p.Assignments[i].KVBudget)
		}
	}
}

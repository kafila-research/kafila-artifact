package session

import (
	"testing"

	"github.com/kafila-research/protocol/reach"
)

// near and far place machines by their round trip to the rendezvous, which is
// what an unprobed session prices edges by.
func placed(id int, name string, memoryGB, bandwidth float64, rtt int64) Member {
	m := machine(id, name, memoryGB, bandwidth, 30)
	m.Capability.Reach = &reach.Behaviour{
		Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringEndpointIndependent,
		Evidence: reach.Evidence{MappedPrimary: "192.0.2.1:5", RoundTripMs: rtt},
	}
	return m
}

// With one request in flight a lap limits the session, and a slow machine far
// away costs every token more than its share of the blocks saves: the planner
// leaves it out, and it observes.
func TestADistantSlowMachineIsLeftOutForOneRequest(t *testing.T) {
	spec := spec8b(t)
	members := []Member{placed(0, "gpu", 80, 1000, 10), placed(1, "laptop", 80, 100, 170)}
	p, err := BuildPlanWith("m", spec, members, Policy{Context: 2048, Concurrency: 1, Membership: MembershipAuto})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Members) != 1 || p.Members[0].Capability.Name != "gpu" {
		t.Fatalf("ring holds %v, want the GPU alone", namesOf(p.Members))
	}
	if len(p.Observers) != 1 || p.Observers[0].Capability.Name != "laptop" {
		t.Errorf("observers %v, want the laptop", namesOf(p.Observers))
	}
	var chosen *Membership
	for i := range p.Memberships {
		if p.Memberships[i].Chosen {
			chosen = &p.Memberships[i]
		}
	}
	if chosen == nil || len(chosen.LeftOut) != 1 {
		t.Errorf("memberships %+v, want the choice to leave the laptop out", p.Memberships)
	}
}

// With many requests in flight the slowest stage limits the session, and
// machines close together each shorten it: nobody is left out.
func TestNearbyMachinesAllHoldBlocksUnderLoad(t *testing.T) {
	spec := spec8b(t)
	members := []Member{placed(0, "a", 80, 900, 5), placed(1, "b", 80, 900, 5), placed(2, "c", 80, 900, 5)}
	p, err := BuildPlanWith("m", spec, members, Policy{Context: 2048, Concurrency: 16, Membership: MembershipAuto})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Members) != 3 || len(p.Observers) != 0 {
		t.Errorf("ring holds %v and observers %v, want all three in the ring", namesOf(p.Members), namesOf(p.Observers))
	}
}

// A member is never left out where the rest cannot hold the model.
func TestMemoryDecidesBeforeSpeed(t *testing.T) {
	spec := spec8b(t)
	// Neither half can hold the model alone, so both stay however far apart.
	members := []Member{placed(0, "near", 10, 1000, 10), placed(1, "far", 10, 100, 170)}
	p, err := BuildPlanWith("m", spec, members, Policy{Context: 2048, Concurrency: 1, Membership: MembershipAuto})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Members) != 2 {
		t.Errorf("ring holds %v, want both: neither can hold the model alone", namesOf(p.Members))
	}
}

// The single baseline runs the model on the one member that serves it
// fastest; bandwidth divides in proportion to measured bandwidth.
func TestTheSingleAndBandwidthBaselines(t *testing.T) {
	spec := spec8b(t)
	members := []Member{placed(0, "slow", 80, 300, 10), placed(1, "fast", 80, 1200, 10)}
	p, err := BuildPlanWith("m", spec, members, Policy{Context: 2048, Baseline: BaselineSingle})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Members) != 1 || p.Members[0].Capability.Name != "fast" || len(p.Observers) != 1 {
		t.Errorf("single ran on %v with observers %v, want the fast one", namesOf(p.Members), namesOf(p.Observers))
	}
	b, err := BuildPlanWith("m", spec, members, Policy{Context: 2048, Baseline: BaselineBandwidth})
	if err != nil {
		t.Fatal(err)
	}
	sizes := map[string]int{}
	for i, a := range b.Assignments {
		sizes[b.Members[i].Capability.Name] = a.Blocks.Len()
	}
	if sizes["fast"] < 3*sizes["slow"]-2 || sizes["fast"]+sizes["slow"] != spec.Blocks {
		t.Errorf("bandwidth baseline divided %v, want about four to one", sizes)
	}
}

// Every plan says what it is predicted to serve.
func TestAPlanSaysWhatItShouldServe(t *testing.T) {
	spec := spec8b(t)
	members := []Member{placed(0, "a", 80, 900, 5), placed(1, "b", 80, 600, 5)}
	p, err := BuildPlanWith("m", spec, members, Policy{Context: 2048, Concurrency: 4})
	if err != nil {
		t.Fatal(err)
	}
	if p.Predicted <= 0 {
		t.Errorf("predicted %.2f tokens a second", p.Predicted)
	}
}

// The speculation controls travel in every plan, however the planner divided,
// since the head that applies them need not be the host told them.
func TestEveryPlanCarriesTheSpeculationControls(t *testing.T) {
	spec := spec8b(t)
	members := []Member{placed(0, "gpu", 80, 1000, 10), placed(1, "laptop", 80, 100, 170)}
	controls := DraftControls{DraftDepth: 3, NoPreDraft: true}
	for _, policy := range []Policy{
		{Membership: MembershipAuto},
		{Membership: "all"},
		{Baseline: BaselineSingle},
		{Baseline: "even"},
	} {
		policy.Context, policy.Concurrency, policy.DraftControls = 2048, 1, controls
		p, err := BuildPlanWith("m", spec, members, policy)
		if err != nil {
			t.Fatalf("%+v: %v", policy, err)
		}
		if p.DraftControls != controls {
			t.Errorf("membership %q baseline %q: plan carries %+v, want %+v", policy.Membership, policy.Baseline, p.DraftControls, controls)
		}
	}
}

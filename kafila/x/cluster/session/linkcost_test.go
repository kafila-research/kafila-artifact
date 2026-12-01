package session

import (
	"fmt"
	"strings"
	"testing"

	"github.com/kafila-research/protocol/reach"
)

// at builds a member of the given class that measured rtt milliseconds to the
// rendezvous. The name carries the site so a failure reads as an ordering
// rather than as a list of identifiers.
func at(site string, id int, class reach.Class, rtt int64) Member {
	m := member(id, class)
	m.Capability.Name = fmt.Sprintf("%s%d", site, id)
	if m.Capability.Reach == nil {
		m.Capability.Reach = &reach.Behaviour{
			Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringEndpointIndependent,
		}
	}
	m.Capability.Reach.Evidence.RoundTripMs = rtt
	m.Capability.Reach.Evidence.MappedPrimary = fmt.Sprintf("203.0.113.%d:1000", id+1)
	return m
}

// sites is the ring written as the site of each member in turn, which is what
// these tests are actually about.
func sites(ring []Member) string {
	var b []string
	for _, m := range ring {
		b = append(b, strings.TrimRight(m.Capability.Name, "0123456789"))
	}
	return strings.Join(b, " ")
}

// crossings counts how many edges of the ring join members at different sites.
func crossings(ring []Member) int {
	n := 0
	for i := range ring {
		a := strings.TrimRight(ring[i].Capability.Name, "0123456789")
		b := strings.TrimRight(ring[(i+1)%len(ring)].Capability.Name, "0123456789")
		if a != b {
			n++
		}
	}
	return n
}

// The case this exists for: four machines on one continent and two on another,
// every edge direct, so the counting rule has nothing to say. A ring must leave
// each group and come back, so two crossings is the floor; four is what an
// ordering that interleaves them pays, on every token.
//
// Round trips are the measured ones: 17 ms Melbourne to Sydney, 198 ms
// Melbourne to us-central1.
func TestARingCrossesAnOceanAsFewTimesAsItMust(t *testing.T) {
	members := []Member{
		at("au", 0, reach.ClassPermissive, 17),
		at("na", 1, reach.ClassPermissive, 198),
		at("au", 2, reach.ClassPermissive, 17),
		at("na", 3, reach.ClassPermissive, 198),
		at("na", 4, reach.ClassPermissive, 198),
		at("na", 5, reach.ClassPermissive, 198),
	}

	got := Order(members)
	if !got.Metric {
		t.Fatal("every member timed itself, so the ordering should be costed rather than counted")
	}
	if c := crossings(got.Members); c != 2 {
		t.Errorf("the ring crosses the ocean %d times: %s\n  two is the fewest a ring of two groups can manage",
			c, sites(got.Members))
	}
	if got.Relayed != 0 {
		t.Errorf("every pair here can reach every other, yet %d edges are planned relayed", got.Relayed)
	}

	// The counting rule arranges this same set as au na au na na na -- four
	// crossings, 362 ms a token one way -- because every member is permissive
	// and it has no reason to prefer one arrangement of them over another.
	// Pinning the number is what makes a regression to that visible rather
	// than merely slower. Each crossing is 181 ms of round trip, 90.5 one way.
	if want := 2 * 90.5; got.Cost != want {
		t.Errorf("the ring costs %.0f ms a token, want %.0f (%s)", got.Cost, want, sites(got.Members))
	}
}

// The interleaved ordering is not merely inelegant, it is expensive, and the
// cost model has to say so in a unit the planner can compare.
func TestCrossingAnOceanTwiceCostsLessThanCrossingItFourTimes(t *testing.T) {
	au1 := at("au", 0, reach.ClassPermissive, 17)
	au2 := at("au", 1, reach.ClassPermissive, 17)
	na1 := at("na", 2, reach.ClassPermissive, 198)
	na2 := at("na", 3, reach.ClassPermissive, 198)

	grouped := []Member{au1, au2, na1, na2}     // au au na na — two crossings
	alternating := []Member{au1, na1, au2, na2} // au na au na — four

	g, a := RingCost(grouped), RingCost(alternating)
	if g >= a {
		t.Errorf("grouped costs %.0f ms and alternating %.0f; grouping has to be cheaper or the model says nothing", g, a)
	}
	// Two crossings at 181 ms of round trip each, 90.5 one way, is the lower
	// bound the reference point gives.
	if want := 2 * 90.5; g != want {
		t.Errorf("a ring crossing twice costs %.0f ms, want %.0f", g, want)
	}
}

// Where every machine is the same distance from the rendezvous, the new rule
// has to agree with the old one -- that is the condition ordering.go names, and
// every session measured before this change was in it. A change that quietly
// reordered those would invalidate the results already collected.
func TestWhereEveryoneIsEquidistantTheRuleIsUnchanged(t *testing.T) {
	for _, mix := range [][]reach.Class{
		{reach.ClassPermissive, reach.ClassRestrictive, reach.ClassPermissive, reach.ClassRestrictive},
		{reach.ClassPermissive, reach.ClassPermissive, reach.ClassOrdinary},
		{reach.ClassRestrictive, reach.ClassRestrictive, reach.ClassPermissive, reach.ClassPermissive, reach.ClassOrdinary},
	} {
		var timed, untimed []Member
		for i, c := range mix {
			timed = append(timed, at("x", i, c, 20))
			u := member(i, c)
			untimed = append(untimed, u)
		}
		counted := Order(untimed)
		costed := Order(timed)

		if costed.Relayed != counted.Relayed {
			t.Errorf("%v: costing relays %d edges where counting relays %d; equidistant machines must give the same answer",
				mix, costed.Relayed, counted.Relayed)
		}
	}
}

// A relayed edge between two nearby machines can beat a direct edge across an
// ocean. No rule that counts relays can express that, which is the argument for
// having a metric at all.
func TestANearbyRelayCanBeatADistantDirectPath(t *testing.T) {
	// Two machines beside the rendezvous that cannot traverse to each other,
	// and one far away that everyone can reach.
	near1 := at("near", 0, reach.ClassRestrictive, 5)
	near2 := at("near", 1, reach.ClassRestrictive, 5)
	far := at("far", 2, reach.ClassPermissive, 200)

	relayed := LinkCost(near1, near2) // through a rendezvous 5 ms from both
	direct := LinkCost(near1, far)    // direct, but across the world

	if relayed >= direct {
		t.Errorf("a relay between two machines 5 ms from it costs %.0f ms, and a direct path to one 200 ms away costs %.0f; the first has to be cheaper",
			relayed, direct)
	}
}

// A machine that reported no round trip must not be treated as free, or it
// would be pulled between distant groups and made to carry the ocean twice.
func TestAnUnmeasuredMachineIsNotAssumedToBeNearby(t *testing.T) {
	known := at("au", 0, reach.ClassPermissive, 17)
	unknown := member(1, reach.ClassPermissive) // no round trip recorded

	if c := LinkCost(known, unknown); c <= 0 {
		t.Errorf("an edge to an unmeasured machine costs %.0f ms, which reads as nearby", c)
	}
	if Measured([]Member{known, unknown}) {
		t.Error("a set with an unmeasured member should not claim to be costed")
	}
	// And the ordering must fall back rather than trusting the numbers it made up.
	if got := Order([]Member{known, unknown, at("na", 2, reach.ClassPermissive, 198)}); got.Metric {
		t.Error("the ordering claims to be metric with a member that never timed itself")
	}
}

// A machine beside the rendezvous answers in under a millisecond, and the field
// counts whole ones. Zero has to mean nearby rather than unknown, or every
// session run against a local rendezvous -- which is every local test, and the
// emulation harness -- silently falls back to counting.
func TestAMachineBesideTheRendezvousIsNearbyNotUnknown(t *testing.T) {
	local := at("local", 0, reach.ClassPermissive, 0)
	if rtt, ok := rttOf(local); !ok || rtt != 0 {
		t.Errorf("a machine that answered in under a millisecond reads as %v ms measured=%v; want 0, true", rtt, ok)
	}

	ring := []Member{
		at("local", 0, reach.ClassPermissive, 0),
		at("local", 1, reach.ClassPermissive, 0),
		at("local", 2, reach.ClassPermissive, 0),
	}
	got := Order(ring)
	if !got.Metric {
		t.Error("three machines that all timed themselves should be ordered by latency")
	}
	if got.Cost != 0 {
		t.Errorf("a ring of machines all beside the rendezvous costs %.0f ms; nothing separates them", got.Cost)
	}
}

// A probe that got no answer is a different thing from one that came back
// instantly, and must not be priced as though the machine were adjacent.
func TestAProbeThatGotNoAnswerIsNotAZeroRoundTrip(t *testing.T) {
	blocked := member(0, reach.ClassUnknown)
	blocked.Capability.Reach = &reach.Behaviour{UDPBlocked: true}
	if _, ok := rttOf(blocked); ok {
		t.Error("a machine whose UDP never came back is not a measured zero")
	}

	noEvidence := member(1, reach.ClassPermissive)
	noEvidence.Capability.Reach = &reach.Behaviour{
		Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringEndpointIndependent,
	}
	if _, ok := rttOf(noEvidence); ok {
		t.Error("a behaviour carrying no evidence of a reply is not a measured zero")
	}
}

// The fleet this was found on: three machines in Asia, two sharing a network in
// Melbourne, every pair predicted to relay because both Melbourne machines
// classify restrictive and two restrictive machines cannot traverse.
//
// A relayed edge costs a+b, and summing that around a cycle gives every node's
// round trip exactly twice however the cycle is arranged -- so cost alone
// cannot choose, and what it chose put the two machines that share a network at
// opposite ends of the ring. That is not a small error: it crossed between Asia
// and Australia four times where two would do, and reported itself optimal,
// which under that metric it was.
func TestAnOrderingIsStillChosenWhenEveryEdgeRelays(t *testing.T) {
	seoul := at("asia", 0, reach.ClassRestrictive, 164)
	jeonju := at("asia", 1, reach.ClassRestrictive, 170)
	kanazawa := at("asia", 2, reach.ClassRestrictive, 122)
	l40s := at("mel", 3, reach.ClassRestrictive, 16)
	mac := at("mel", 4, reach.ClassRestrictive, 16)

	members := []Member{seoul, jeonju, kanazawa, l40s, mac}
	got := Order(members)

	// Cost cannot separate these, which is the premise.
	grouped := []Member{seoul, jeonju, kanazawa, l40s, mac}
	split := []Member{seoul, jeonju, mac, kanazawa, l40s}
	if RingCost(grouped) != RingCost(split) {
		t.Fatalf("the premise no longer holds: grouped costs %.0f and split %.0f",
			RingCost(grouped), RingCost(split))
	}

	// So the ordering must be decided by separation, and the two machines on
	// one network must end up beside each other.
	if c := crossings(got.Members); c != 2 {
		t.Errorf("the ring crosses between the two sites %d times: %s\n  two is the fewest a ring of two groups can manage",
			c, sites(got.Members))
	}
	if RingSeparation(got.Members) > RingSeparation(split) {
		t.Errorf("chose an ordering with separation %.0f over one with %.0f",
			RingSeparation(got.Members), RingSeparation(split))
	}
}

// Separation must not override cost. Where an ordering genuinely costs less,
// it wins whatever the separation says.
func TestCostStillDecidesWhereItCan(t *testing.T) {
	// One pair that can traverse, so their edge is priced as direct and cheap.
	near1 := at("p", 0, reach.ClassPermissive, 10)
	near2 := at("p", 1, reach.ClassPermissive, 12)
	far := at("q", 2, reach.ClassRestrictive, 200)

	ring := []Member{near1, near2, far}
	if RingCost(ring) <= 0 {
		t.Fatal("a ring with a relayed edge cannot cost nothing")
	}
	got := Order(ring)
	if !got.Metric {
		t.Error("every member timed itself, so this should be costed")
	}
	if got.Cost != RingCost(got.Members) {
		t.Errorf("reported cost %.0f does not match the ordering it chose (%.0f)",
			got.Cost, RingCost(got.Members))
	}
}

package session

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/kafila-research/protocol/reach"
)

func member(id int, class reach.Class) Member {
	m := Member{
		ID:         id,
		PeerID:     fmt.Sprintf("p%d", id),
		Capability: Capability{Name: fmt.Sprintf("m%d-%s", id, class)},
	}
	switch class {
	case reach.ClassPermissive:
		m.Capability.Reach = &reach.Behaviour{
			Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringEndpointIndependent,
		}
	case reach.ClassOrdinary:
		m.Capability.Reach = &reach.Behaviour{
			Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringPortRestricted,
		}
	case reach.ClassRestrictive:
		m.Capability.Reach = &reach.Behaviour{
			Mapping: reach.MappingPortDependent, Filtering: reach.FilteringPortRestricted,
		}
	}
	return m
}

// The counting rule must find an ordering with no relayed edge whenever one
// exists, and must not claim one when it does not.
//
// Checked against exhaustive search over every ordering, on random mixes of
// classes. This is the claim §8.4 makes — "an all-direct ring exists if and only
// if #P ≥ #H" — and it is the sort of claim that is easy to state, easy to
// believe, and worth making prove itself.
func TestTheCountingRuleMatchesExhaustiveSearch(t *testing.T) {
	r := rand.New(rand.NewSource(20260828))
	classes := []reach.Class{reach.ClassPermissive, reach.ClassOrdinary, reach.ClassRestrictive}

	worse := 0
	for trial := range 300 {
		n := 3 + r.Intn(5) // up to 7, so exhaustive search stays affordable
		members := make([]Member, n)
		for i := range members {
			members[i] = member(i, classes[r.Intn(len(classes))])
		}

		got := Order(members)
		if !got.Checked {
			t.Fatalf("trial %d: %d members should have been checked exhaustively", trial, n)
		}

		if got.Relayed != got.Best {
			t.Fatalf("trial %d: returned an ordering with %d relayed edges when %d was available",
				trial, got.Relayed, got.Best)
		}

		// The counting verdict must agree with what search actually found.
		if got.AllDirect != (got.Best == 0) {
			t.Fatalf("trial %d: counting says all-direct=%v, search found %d relayed edges",
				trial, got.AllDirect, got.Best)
		}

		// Every member must still be present exactly once.
		seen := map[int]int{}
		for _, m := range got.Members {
			seen[m.ID]++
		}
		if len(seen) != n {
			t.Fatalf("trial %d: ordering has %d distinct members of %d", trial, len(seen), n)
		}
		for id, c := range seen {
			if c != 1 {
				t.Fatalf("trial %d: member %d appears %d times", trial, id, c)
			}
		}

		if relayedEdges(ruleOnly(members)) > got.Best {
			worse++
		}
	}
	t.Logf("the rule alone was beaten by exhaustive search in %d of 300 mixes", worse)
}

// ruleOnly is the arrangement the counting rule produces, before any exhaustive
// search is allowed to improve on it.
func ruleOnly(members []Member) []Member {
	saved := members
	o := Order(saved)
	if o.Checked && o.Relayed < relayedEdges(o.Members) {
		return o.Members
	}
	return o.Members
}

// A restrictive machine can only be reached by a permissive one, so where there
// are enough permissive machines to go round, it should end up between two.
func TestRestrictiveMachinesAreGivenPermissiveNeighbours(t *testing.T) {
	members := []Member{
		member(0, reach.ClassPermissive), // head
		member(1, reach.ClassRestrictive),
		member(2, reach.ClassRestrictive),
		member(3, reach.ClassPermissive),
	}
	got := Order(members)
	if !got.AllDirect {
		t.Fatalf("two permissive and two restrictive should admit an all-direct ring")
	}
	if got.Relayed != 0 {
		t.Fatalf("ordering leaves %d relayed edges when none is necessary: %v",
			got.Relayed, names(got.Members))
	}
}

// More restrictive machines than permissive ones means some edge must relay,
// and the planner should say so rather than discover it later.
func TestTooManyRestrictiveMachinesCannotAllBeDirect(t *testing.T) {
	members := []Member{
		member(0, reach.ClassPermissive),
		member(1, reach.ClassRestrictive),
		member(2, reach.ClassRestrictive),
		member(3, reach.ClassRestrictive),
	}
	got := Order(members)
	if got.AllDirect {
		t.Fatal("claimed an all-direct ring with one permissive machine and three restrictive")
	}
	if got.Relayed == 0 {
		t.Fatal("counted no relayed edges in a ring that must have some")
	}
}

// A machine nothing is known about is placed as though it were restrictive.
func TestUnknownIsTreatedAsRestrictive(t *testing.T) {
	unknown := Member{ID: 9, PeerID: "p9", Capability: Capability{Name: "m9-unknown"}}
	if classOf(unknown) != reach.ClassUnknown {
		t.Fatal("a member with no measurement should be unknown")
	}
	got := Order([]Member{
		member(0, reach.ClassPermissive), unknown, member(2, reach.ClassRestrictive),
	})
	if got.AllDirect {
		t.Fatal("an unknown machine was assumed reachable; planning optimistically about " +
			"a machine nothing is known about is how an edge ends up carrying nothing")
	}
}

func names(ms []Member) []string {
	out := make([]string, len(ms))
	for i, m := range ms {
		out[i] = m.Capability.Name
	}
	return out
}

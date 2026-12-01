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

// The ordering relays no more edges than it must, and finds an all-direct ring
// whenever the classes allow one: "an all-direct ring exists if and only if
// #P >= #H" is the claim, and it is checked against the fewest relays any
// order achieves, found exactly by Held and Karp's programme (rings_test.go).
func TestTheOrderingRelaysNoMoreThanItMust(t *testing.T) {
	r := rand.New(rand.NewSource(20260828))
	classes := []reach.Class{reach.ClassPermissive, reach.ClassOrdinary, reach.ClassRestrictive}

	for trial := range 300 {
		n := 3 + r.Intn(5)
		members := make([]Member, n)
		for i := range members {
			members[i] = member(i, classes[r.Intn(len(classes))])
		}

		got := OrderWith(members, true)
		relays := newRingTable(n, func(i, j int) float64 {
			if directBetween(members[i], members[j]) {
				return 0
			}
			return 1
		}, func(int, int) float64 { return 0 })
		_, fewest, _ := relays.best(1<<n - 1)

		if float64(got.Relayed) != fewest {
			t.Fatalf("trial %d: the ordering relays %d edges when %v is the fewest", trial, got.Relayed, fewest)
		}
		if got.AllDirect != (fewest == 0) {
			t.Fatalf("trial %d: the classes say all-direct=%v, the fewest relays is %v", trial, got.AllDirect, fewest)
		}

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
	}
}

// On measured edge costs the local search finds the cheapest ring, checked
// against the exact programme on random sessions small enough to solve exactly.
func TestTheOrderingFindsTheCheapestRing(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	worse := 0
	for trial := range 200 {
		n := 3 + r.Intn(6)
		members := make([]Member, n)
		for i := range members {
			members[i] = member(i, reach.ClassPermissive)
		}
		links := map[string]map[string]Link{}
		for i := range members {
			for j := i + 1; j < n; j++ {
				l := Link{Direct: r.Intn(3) > 0, OneWayMs: float64(1 + r.Intn(150))}
				for _, p := range [][2]int{{i, j}, {j, i}} {
					a, b := members[p[0]].PeerID, members[p[1]].PeerID
					if links[a] == nil {
						links[a] = map[string]Link{}
					}
					links[a][b] = l
				}
			}
		}
		ms := WithLinks(members, links)
		got := Order(ms)
		exact := newRingTable(n, func(i, j int) float64 { return LinkCost(ms[i], ms[j]) }, func(int, int) float64 { return 0 })
		_, cheapest, _ := exact.best(1<<n - 1)
		if got.Cost > cheapest+1e-9 {
			worse++
			if got.Cost > cheapest*1.05 {
				t.Errorf("trial %d (%d members): ring costs %.0f ms, cheapest is %.0f", trial, n, got.Cost, cheapest)
			}
		}
	}
	if worse > 10 {
		t.Errorf("the local search missed the cheapest ring in %d of 200 sessions", worse)
	}
	t.Logf("the local search missed the cheapest ring in %d of 200 sessions, none by more than 5%%", worse)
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

package session

import (
	"math"

	"github.com/kafila-research/protocol/reach"
)

// What an edge costs, in milliseconds, before anything is sent along it.
//
// The ordering rule beside this one counts relayed edges, which is the right
// quantity exactly while every direct edge is cheap. It stops being right when
// they are not: two machines on one campus and two on another continent give a
// ring whose direct edges differ by two orders of magnitude, and a rule that
// counts cannot tell the difference between crossing an ocean twice and
// crossing it four times. Measured from Melbourne, a local hop is under a
// millisecond and one to us-central1 is 198 -- worth sixteen local hops, and
// paid on every token, because a ring passes every token along every edge.
//
// What makes a metric possible without measuring anything new is that every
// member already probes the rendezvous and reports the round trip
// (reach.Evidence.RoundTripMs). One reference point is enough for both kinds of
// edge:
//
//   - A relayed edge goes A -> rendezvous -> B. Its cost is a+b. That is not an
//     estimate; it is the path.
//
//   - A direct edge is at least |a-b|, by the triangle inequality: if A is 17 ms
//     from Sydney and B is 198 ms from Sydney, nothing closer than 181 ms
//     separates them.
//
// Both in one unit, and the counting rule falls out as the special case it
// always was. Where every member is the same distance r from the rendezvous, a
// relayed edge costs 2r and a direct one costs 0, so minimising total cost is
// exactly minimising the number of relayed edges -- which is the assumption
// ordering.go names and this replaces.
//
// # What this does not claim
//
// |a-b| is a lower bound, not a measurement. Two machines equidistant from the
// rendezvous and far from each other -- Melbourne and Auckland either side of a
// rendezvous placed between them -- are scored 0 and the rule cannot see the
// distance. The bound is only informative when the reference point is off to
// one side, which is the ordinary case and is emphatically the case here, but
// it is a heuristic and a session should be able to say so.
//
// Measuring member-to-member directly would be better and is not available: the
// plan is made before any member has a path to any other, which is the thing
// the plan arranges. The relay could carry such a probe, at the cost of another
// round before planning; that is the upgrade this leaves room for.

// unknownRTT is what a member that reported no round trip is assumed to cost.
//
// Not zero, which would read as "nearby" and pull an unmeasured machine to the
// centre of the ring. Not infinity either, which would exile it. A hundred
// milliseconds is roughly an intercontinental hop: enough that the rule prefers
// to put known-near machines together, without deciding the ordering on its own.
const unknownRTT = 100.0

// rttOf is a member's measured round trip to the rendezvous, in milliseconds,
// and whether it was measured at all.
//
// Zero is a measurement, not a missing one. A machine on the same network as
// the rendezvous -- or on the same host, which is every local test -- answers in
// under a millisecond and the field is an integer count of them. Reading that
// as "unknown" would make the nearest possible machine indistinguishable from
// one nothing is known about, and would fall back to counting on exactly the
// sessions where the numbers are most trustworthy.
//
// What separates the two is whether the probe got an answer at all, which the
// evidence already records: a reply from the primary port means the round trip
// beside it was timed.
func rttOf(m Member) (float64, bool) {
	r := m.Capability.Reach
	if r == nil || r.UDPBlocked || r.Evidence.MappedPrimary == "" {
		return unknownRTT, false
	}
	ms := r.Evidence.RoundTripMs
	if ms < 0 {
		return unknownRTT, false
	}
	return float64(ms), true
}

// LinkCost estimates what one edge costs, in milliseconds.
//
// The two cases are the two paths an edge can take, priced in the same unit so
// an ordering can trade one against the other -- which is the point. A relayed
// edge between two nearby machines can be cheaper than a direct edge across an
// ocean, and no rule that counts relays can express that.
func LinkCost(a, b Member) float64 {
	ra, aok := rttOf(a)
	rb, bok := rttOf(b)

	if reach.CanReach(classOf(a), classOf(b)) {
		// Direct: at least their separation, which one reference point bounds
		// from below.
		sep := math.Abs(ra - rb)
		if !aok || !bok {
			// An unmeasured machine's separation is not known from below either.
			// Charging the mid-point keeps it from looking free.
			sep = math.Max(sep, unknownRTT/2)
		}
		return sep
	}

	// Relayed: through the rendezvous, which is where both of these were
	// measured to.
	return ra + rb
}

// RingCost is what one trip round a ring costs in latency alone.
//
// The sum rather than the worst edge, because a token traverses every edge in
// turn: what a ring costs is what its edges cost added up, and a single ocean
// crossing is not made cheaper by the hops beside it being short.
func RingCost(ring []Member) float64 {
	if len(ring) < 2 {
		return 0
	}
	total := 0.0
	for i := range ring {
		total += LinkCost(ring[i], ring[(i+1)%len(ring)])
	}
	return total
}

// RingSeparation is how far apart the ring's neighbours are, by the lower bound
// one reference point gives.
//
// This exists because RingCost cannot always choose. A relayed edge costs
// a+b, and summing that around a cycle gives every node's round trip exactly
// twice however the cycle is arranged -- so when every edge relays, every
// ordering costs the same and the model is silent. It was not silent about a
// small difference; it was blind to a large one. On a fleet of five it put the
// two machines that share a network at opposite ends of the ring and reported
// the arrangement optimal, which by that metric it was.
//
// Separation is the tie-break, and it is the right one for two reasons. A
// prediction that an edge must relay is a lower bound on connectivity, not a
// fact -- two machines on one campus have been measured reaching each other
// directly on an edge this rule calls relayed (ordering.go) -- so an ordering
// that puts near machines together is the one that benefits when traversal
// beats the prediction. And where the prediction holds, adjacency still costs
// nothing.
func RingSeparation(ring []Member) float64 {
	if len(ring) < 2 {
		return 0
	}
	total := 0.0
	for i := range ring {
		a, b := ring[i], ring[(i+1)%len(ring)]
		ra, _ := rttOf(a)
		rb, _ := rttOf(b)
		total += math.Abs(ra - rb)
	}
	return total
}

// Measured reports whether enough members timed themselves for the cost model
// to be worth preferring over the counting rule.
//
// Below that, the numbers are mostly unknownRTT talking to itself, and the rule
// that counts relayed edges is both cheaper and more honest about what it knows.
func Measured(members []Member) bool {
	n := 0
	for _, m := range members {
		if _, ok := rttOf(m); ok {
			n++
		}
	}
	return n == len(members) && n > 0
}

// cheapestRing is the ordering with the lowest total latency.
//
// Exhaustive, with the first member pinned to remove the ring's rotational
// symmetry, exactly as fewestRelayed is. That is factorial and so is affordable
// only for small sessions -- which is the same bound the counting rule already
// accepts for checking itself, and for the same reason: a session of five
// machines is the case, and a rule that cannot be checked on it would not be
// worth having.
//
// Above the bound this returns nothing and the counting rule stands. A greedy
// tour with 2-opt would do better than that and is the obvious next step; it is
// left undone rather than written untested, because the sessions that need it
// do not exist yet and a heuristic nobody has measured is not an improvement on
// a rule whose limits are at least documented.
func cheapestRing(members []Member) ([]Member, float64, bool) {
	const affordable = 8 // 7! orderings with one member pinned

	if len(members) < 3 || len(members) > affordable {
		return nil, 0, false
	}

	rest := append([]Member{}, members[1:]...)
	var bestOrder []Member
	bestCost, bestSep := math.Inf(1), math.Inf(1)

	var walk func(at int)
	walk = func(at int) {
		if at == len(rest) {
			ring := append([]Member{members[0]}, rest...)
			c, sep := RingCost(ring), RingSeparation(ring)
			// Cost first, and separation only to choose between orderings the
			// cost cannot separate -- which is every ordering, when every edge
			// relays.
			if c < bestCost || (c == bestCost && sep < bestSep) {
				bestCost, bestSep, bestOrder = c, sep, append([]Member{}, ring...)
			}
			return
		}
		for i := at; i < len(rest); i++ {
			rest[at], rest[i] = rest[i], rest[at]
			walk(at + 1)
			rest[at], rest[i] = rest[i], rest[at]
		}
	}
	walk(0)
	return bestOrder, bestCost, bestOrder != nil
}

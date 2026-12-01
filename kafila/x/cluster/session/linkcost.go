package session

import (
	"cmp"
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
// Measuring member-to-member is better, and a small session does: every pair
// is punched and timed before the plan is made (probe.go), and an edge with a
// measurement is priced by it. The estimate above is what a session too large
// to probe every pair falls back to.
//
// # One way, not round trip
//
// A token crosses each edge once on its way round the ring, so an edge costs
// its one-way latency. The estimate was once a round trip -- a+b for a relayed
// edge is the round trip of each member to the rendezvous, not one crossing --
// and against 91 recorded sessions it overstated relayed rings by a factor of
// three. Both estimates are halved to one way.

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
	if l, ok := linkOf(a, b); ok {
		return l.OneWayMs
	}
	return predictedCost(a, b)
}

// LinkCostAt is what one edge costs, in milliseconds, to carry a message of
// the given size: its one-way latency, and the time to push the bytes through
// it where the pair measured its throughput (Link.BytesPerSec).
//
// LinkCost is this at zero bytes, and was all the planner priced. It is right
// for an edge whose time is its distance, and wrong for one whose time is its
// width. Measured on a seven-machine fleet, two rings of the same machines
// holding the same blocks took 0.71 s and 0.65 s a round with one position on
// every edge, and 1.98 s and 0.75 s with five: one ring had an edge that
// carried about 50 KB/s, and a ring that verifies drafts sends the drafted
// positions down every edge each round. Ordered by latency alone, the planner
// chose that ring, and the depth controller then found every deeper draft
// slower and stayed shallow, at half the other ring's tokens a second.
//
// An edge whose throughput was not measured is priced by latency alone, as
// before: there is nothing to say how wide it is that would not be invented.
func LinkCostAt(a, b Member, bytes float64) float64 {
	c := LinkCost(a, b)
	if bytes <= 0 {
		return c
	}
	if l, ok := linkOf(a, b); ok && l.BytesPerSec > 0 {
		c += bytes / l.BytesPerSec * 1e3
	}
	return c
}

// RingCostAt is RingCost with every edge priced for a message of the given
// size (LinkCostAt).
func RingCostAt(ring []Member, bytes float64) float64 {
	if len(ring) < 2 {
		return 0
	}
	total := 0.0
	for i := range ring {
		total += LinkCostAt(ring[i], ring[(i+1)%len(ring)], bytes)
	}
	return total
}

// RingPerPosition is what one more position of a hidden state hidden wide
// adds to a trip round ring, in milliseconds: its bytes pushed through every
// edge whose throughput was measured. A verify round of depth g sends g more
// positions than a plain step, so it pays g times this on top of the lap
// (rateWith). Zero where no edge was measured, which is the old model.
func RingPerPosition(ring []Member, hidden int) float64 {
	if len(ring) < 2 || hidden <= 0 {
		return 0
	}
	return RingCostAt(ring, positionBytes(hidden)) - RingCost(ring)
}

// positionBytes is what one position of a hidden state hidden wide weighs on
// the wire, in 16-bit floats (shard.go).
func positionBytes(hidden int) float64 { return 2 * float64(hidden) }

// verifyDepth is the draft depth a ring that may speculate is ordered for
// where the policy fixes none: the depth controller's range (depthBuckets in
// mlxrunner), so an edge that cannot carry the deepest rounds the controller
// may choose is kept out of the ring rather than discovered at run time.
const verifyDepth = 8

// stepBytes is the most one step sends down an edge: a single position, or a
// verify round's 1+depth where the session may draft.
func stepBytes(hidden int, policy Policy) float64 {
	positions := 1
	for _, d := range policy.candidates() {
		if d.Speculates() {
			positions = 1 + cmp.Or(policy.DraftDepth, verifyDepth)
			break
		}
	}
	return float64(positions) * positionBytes(hidden)
}

// linkOf is what a and b measured between them before planning, if anything.
func linkOf(a, b Member) (Link, bool) {
	if l, ok := a.Links[b.PeerID]; ok && b.PeerID != "" {
		return l, true
	}
	if l, ok := b.Links[a.PeerID]; ok && a.PeerID != "" {
		return l, true
	}
	return Link{}, false
}

// direct reports whether the edge between a and b goes direct: as measured,
// where it was, and as the reachability rule predicts otherwise.
func directBetween(a, b Member) bool {
	if l, ok := linkOf(a, b); ok {
		return l.Direct
	}
	return reach.CanReach(classOf(a), classOf(b))
}

// predictedCost is LinkCost without a measurement: one way, from each
// member's round trip to the rendezvous.
func predictedCost(a, b Member) float64 {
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
		return sep / 2
	}

	// Relayed: through the rendezvous, which is where both of these were
	// measured to. Half of each round trip is one crossing of each leg.
	return (ra + rb) / 2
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
	if linksMeasured(members) {
		return true
	}
	n := 0
	for _, m := range members {
		if _, ok := rttOf(m); ok {
			n++
		}
	}
	return n == len(members) && n > 0
}

// linksMeasured reports whether every pair of members was timed before
// planning, which is what a probed session has.
func linksMeasured(members []Member) bool {
	if len(members) < 2 {
		return false
	}
	for i := range members {
		for j := i + 1; j < len(members); j++ {
			if _, ok := linkOf(members[i], members[j]); !ok {
				return false
			}
		}
	}
	return true
}

// shortestRing is the cheapest ring a local search finds from each of starts
// and from a nearest-neighbour tour, with separation (RingSeparation) breaking
// ties: when every edge relays, every ring costs the same and only separation
// can still choose. Each start keeps its first member first, since a ring can
// be written starting anywhere.
//
// The search is 2-opt, reversing a stretch of the ring, and moving one member
// elsewhere, each taken while it makes the ring cheaper. It is the same at
// every session size, and on small sessions it finds the cheapest ring (checked
// against Held and Karp's exact programme in the tests).
func shortestRing(starts [][]Member, cost func(a, b Member) float64) []Member {
	score := func(r []Member) (float64, float64) {
		c, sep := 0.0, 0.0
		for i := range r {
			a, b := r[i], r[(i+1)%len(r)]
			c += cost(a, b)
			ra, _ := rttOf(a)
			rb, _ := rttOf(b)
			sep += math.Abs(ra - rb)
		}
		return c, sep
	}
	// A nearest-neighbour tour from every member, each written from the
	// first member again, beside the given starts: one start alone missed
	// the cheapest ring in 6 of 200 random sessions.
	candidates := append([][]Member{}, starts...)
	first := starts[0]
	for i := range first {
		from := append([]Member{first[i]}, append(append([]Member{}, first[:i]...), first[i+1:]...)...)
		tour := nearestNeighbour(from, cost)
		for k, m := range tour {
			if m.ID == first[0].ID {
				tour = append(append([]Member{}, tour[k:]...), tour[:k]...)
				break
			}
		}
		candidates = append(candidates, tour)
	}
	var best []Member
	bestCost, bestSep := math.Inf(1), math.Inf(1)
	for _, start := range candidates {
		r := improveRing(append([]Member{}, start...), score)
		if c, sep := score(r); better(c, sep, bestCost, bestSep) {
			best, bestCost, bestSep = r, c, sep
		}
	}
	return best
}

// nearestNeighbour is a tour from members[0], each step to the cheapest member
// not yet visited.
func nearestNeighbour(members []Member, cost func(a, b Member) float64) []Member {
	tour := []Member{members[0]}
	left := append([]Member{}, members[1:]...)
	for len(left) > 0 {
		at := 0
		for i := range left {
			if cost(tour[len(tour)-1], left[i]) < cost(tour[len(tour)-1], left[at])-tieEpsilon {
				at = i
			}
		}
		tour = append(tour, left[at])
		left = append(left[:at], left[at+1:]...)
	}
	return tour
}

// improveRing makes r cheaper by 2-opt and single moves until neither helps,
// keeping r[0] where it is.
func improveRing(r []Member, score func([]Member) (float64, float64)) []Member {
	n := len(r)
	cur, curSep := score(r)
	for improved := true; improved; {
		improved = false
		for i := 1; i < n-1; i++ {
			for j := i + 1; j < n; j++ {
				reverse(r[i : j+1])
				if c, sep := score(r); better(c, sep, cur, curSep) {
					cur, curSep, improved = c, sep, true
				} else {
					reverse(r[i : j+1])
				}
			}
		}
		for i := 1; i < n; i++ {
			for j := 1; j < n; j++ {
				if i == j {
					continue
				}
				moved := moveMember(r, i, j)
				if c, sep := score(moved); better(c, sep, cur, curSep) {
					r, cur, curSep, improved = moved, c, sep, true
				}
			}
		}
	}
	return r
}

func reverse(s []Member) {
	for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {
		s[i], s[j] = s[j], s[i]
	}
}

// moveMember is r with the member at i moved to position j.
func moveMember(r []Member, i, j int) []Member {
	out := append([]Member{}, r[:i]...)
	out = append(out, r[i+1:]...)
	m := r[i]
	out = append(out[:j], append([]Member{m}, out[j:]...)...)
	return out
}

// tieEpsilon is how close two costs have to be to count as the same: costs are
// sums of milliseconds measured to the microsecond.
const tieEpsilon = 1e-9

// better reports whether (c, t) is cheaper than (bc, bt), the second cost
// deciding only between equal first costs.
func better(c, t, bc, bt float64) bool {
	if c < bc-tieEpsilon {
		return true
	}
	return math.Abs(c-bc) <= tieEpsilon && t < bt-tieEpsilon
}

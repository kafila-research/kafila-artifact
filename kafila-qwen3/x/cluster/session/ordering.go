package session

import "github.com/kafila-research/protocol/reach"

// Choosing who sits next to whom in the ring, from what each machine's network
// turned out to be.
//
// This is the part with no counterpart in the pipeline-parallelism literature.
// PipeDream and its heterogeneous descendants choose an ordering to keep large
// activations on fast links, and every one of them assumes the graph is
// *complete* — any machine can talk to any other, and only the bandwidth
// differs. Between consumer machines it is not complete. An edge is direct, or
// relayed at several times the cost, and which it will be is a property of the
// two networks rather than of either machine.
//
// # The rule
//
// From the NAT behaviour matrix, writing P for a node that filters
// endpoint-independently, M for one that maps endpoint-independently but filters
// strictly, and H for one that maps per destination:
//
//   - H can only be reached by P. Its mapping toward any particular peer is not
//     the mapping anyone was told about, so only a peer that admits packets from
//     an address it never wrote to can get in.
//   - P and M reach each other and themselves.
//
// So in a ring every H needs both neighbours to be P, and each P can flank at
// most two H. An all-direct ring exists if and only if #P ≥ #H, and the
// arrangement that achieves it is H P H P … with the M nodes dropped anywhere in
// what remains.
//
// That is a count, not a search, and it stays a count however large the session
// grows. It is also why ordering is settled here, before blocks are divided:
// with the order fixed the division is exactly solvable, and letting both vary
// at once is NP-complete.
//
// # What this does not claim
//
// The rule minimises the *number* of relayed edges, which is the same as
// minimising latency only if relayed edges cost about the same as each other.
// Where they do not — a nearby host relay against a distant rendezvous — counting
// is an approximation, and Order reports the gap against an exhaustive search
// rather than leaving it to be believed.
//
// More importantly, the classes describe what NAT traversal can do, and say
// nothing about two machines that never needed to traverse anything. Two
// restrictive machines on one campus network reached each other directly in
// 1.21 s over their local addresses, on an edge this rule predicts must be
// relayed (measurements.md M3). Nor can that be inferred and skipped: their
// reflexive addresses were entirely different, and their private addresses were
// in different ranges. Local routability has to be attempted to be known.
//
// So the graph this orders is a *lower bound* on connectivity. The direction of
// the error is the safe one — an edge planned as relayed that turns out direct
// costs nothing at run time, where the reverse would leave the ring waiting on a
// path that was never there — but it is still an error, and it means an ordering
// can be chosen to avoid an edge that would have been free. What corrects it is
// the traversal outcome recorded against the prediction, which is the number C4
// exists to report.

// Ordered is a proposed ring order and what it is expected to cost.
type Ordered struct {
	// Members in ring order, as a cycle: which machine is written first carries
	// no meaning here, because rotating a ring leaves every edge where it was.
	//
	// That is what lets the head be placed afterwards, by cost, without
	// disturbing anything decided here — and it is why placing it stays exactly
	// solvable rather than reopening the NP-complete problem of choosing an
	// order and a division together (partition.go).
	//
	// BuildPlan rotates this so the head is first before it is stored on a plan,
	// so a record and the assignments it accompanies agree.
	Members []Member

	// Relayed is how many of the ring's edges are expected to need a relay.
	Relayed int

	// AllDirect is the counting verdict: whether an ordering with no relayed
	// edge exists at all for this set of machines.
	AllDirect bool

	// Best is the fewest relayed edges any ordering achieves, where that was
	// checked. It exists so the rule's gap can be reported rather than
	// believed: Relayed describes the ordering actually returned, Best what was
	// achievable, and the two being equal is the claim §8.4 makes.
	Best int

	// Checked is whether an exhaustive search was run. Without it, Best is
	// meaningless and the rule's answer is taken on trust.
	Checked bool

	// Cost is what one trip round this ring is expected to cost in latency
	// alone, in milliseconds, and Metric says whether that came from measured
	// round trips or from assuming an unmeasured machine is somewhere ordinary.
	//
	// Relayed and Cost answer different questions and both are kept. Relayed is
	// how many edges need the rendezvous, which is what §8.4 claims about; Cost
	// is what the ring will actually pay, which is what a session with machines
	// on two continents cares about and which counting cannot express.
	Cost   float64
	Metric bool
}

// Order arranges members so that as few edges as possible need a relay.
//
// It returns a cycle and says nothing about which machine is the head. That used
// to be the same decision — the head was whoever typed the command — and it was
// the planner's dominant mistake: the head reads the whole vocabulary projection
// every token, worth about ten blocks on Qwen3-0.6B, and no part of the planner
// charged it (measurements.md M5, M6).
//
// The two decisions separate cleanly because a ring has no first element.
// Whichever machine is written first, the edges are the same edges, so the head
// can be moved after this has run without any of it being reconsidered.
func Order(members []Member) Ordered { return OrderWith(members, false) }

// OrderWith is Order with the cost model optionally held back, so that what
// pricing edges is worth can be measured against not pricing them.
func OrderWith(members []Member, countRelays bool) Ordered {
	if len(members) < 3 {
		// Two members share one edge whichever way round they sit, and one has
		// no edge at all. Nothing to choose.
		return Ordered{
			Members: members, Relayed: relayedEdges(members),
			AllDirect: relayedEdges(members) == 0,
			Best:      relayedEdges(members), Checked: true,
		}
	}

	// The first member is held where it is, which costs nothing: a ring can be
	// written starting anywhere, so pinning one anchors the cycle rather than
	// deciding anything about it.
	anchor, rest := members[0], append([]Member{}, members[1:]...)

	// Restrictive first, then permissive, alternating: H P H P … The M nodes
	// have no constraint, so they fill whatever is left over.
	// Members keep their relative order within each class, so a session of
	// indistinguishable machines plans the same way twice.
	var restrictive, permissive, ordinary []Member
	for _, m := range rest {
		switch classOf(m) {
		case reach.ClassPermissive:
			permissive = append(permissive, m)
		case reach.ClassRestrictive, reach.ClassUnknown:
			// Unknown is placed as though restrictive. Planning optimistically
			// about a machine nothing is known about is how a session ends up
			// with an edge that cannot carry anything.
			restrictive = append(restrictive, m)
		default:
			ordinary = append(ordinary, m)
		}
	}

	out := []Member{anchor}
	for i := 0; i < len(restrictive) || i < len(permissive); i++ {
		if i < len(restrictive) {
			out = append(out, restrictive[i])
		}
		if i < len(permissive) {
			out = append(out, permissive[i])
		}
	}
	out = append(out, ordinary...)

	got := Ordered{Members: out, Relayed: relayedEdges(out)}

	classes := map[string]reach.Class{}
	for _, m := range members {
		classes[m.Capability.Name] = classOf(m)
	}
	got.AllDirect, _ = reach.RingFeasible(classes)

	// The rule is checked rather than assumed, wherever checking is affordable.
	// §8.4 asks for exactly this: brute-force the optimum for small sessions,
	// compare, and report the gap. A rule nobody has ever caught being wrong is
	// a rule nobody should rely on.
	//
	// Where the search runs and finds better, its answer is used — having paid
	// for the optimum there is no reason to serve a session the second-best
	// ordering — but both counts are kept so the gap is visible rather than
	// quietly closed.
	if bestCount, bestOrder, ok := fewestRelayed(members); ok {
		got.Checked, got.Best = true, bestCount
		if bestCount < got.Relayed {
			got.Members, got.Relayed = bestOrder, bestCount
		}
	}

	// Where every member timed itself against the rendezvous, prefer the
	// ordering that costs least over the one that relays least. They agree
	// whenever the members are all about as far from the rendezvous as each
	// other, which is every session measured so far; they disagree when some
	// machines are far from the others, and then counting is the wrong
	// question. See linkcost.go.
	got.Metric = !countRelays && Measured(members)
	if got.Metric {
		if cheap, cost, ok := cheapestRing(members); ok {
			got.Members, got.Cost = cheap, cost
			got.Relayed = relayedEdges(cheap)
		}
	}
	if got.Cost == 0 {
		got.Cost = RingCost(got.Members)
	}
	return got
}

// Optimal reports whether the returned ordering is the best available, where
// that was checked at all.
func (o Ordered) Optimal() bool { return o.Checked && o.Relayed == o.Best }

// classOf is what a member's network turned out to be, or unknown.
func classOf(m Member) reach.Class {
	if m.Capability.Reach == nil {
		return reach.ClassUnknown
	}
	return m.Capability.Reach.Classify()
}

// relayedEdges counts the edges of a closed ring that cannot be direct.
func relayedEdges(ring []Member) int {
	if len(ring) < 2 {
		return 0
	}
	n := 0
	for i := range ring {
		a, b := classOf(ring[i]), classOf(ring[(i+1)%len(ring)])
		if !reach.CanReach(a, b) {
			n++
		}
	}
	return n
}

// fewestRelayed is the true optimum over every ordering, for checking the rule.
//
// Factorial, so it is attempted only where that is trivial. The first member is
// held fixed, which removes the ring's rotational symmetry without removing any
// distinct cycle; reflections are still counted twice and it is not worth
// avoiding.
func fewestRelayed(members []Member) (int, []Member, bool) {
	const affordable = 8 // 7! orderings with one member pinned

	if len(members) < 2 || len(members) > affordable {
		return 0, nil, false
	}

	rest := append([]Member{}, members[1:]...)
	best := len(members) + 1
	var bestOrder []Member

	var walk func(at int)
	walk = func(at int) {
		if at == len(rest) {
			ring := append([]Member{members[0]}, rest...)
			if n := relayedEdges(ring); n < best {
				best, bestOrder = n, append([]Member{}, ring...)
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
	return best, bestOrder, true
}

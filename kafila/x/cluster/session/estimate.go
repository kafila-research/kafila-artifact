package session

// Estimate predicts the tokens a second a plan serves one request at, without
// drafting, from the same prices the planner divided it by.
//
// It is what a person choosing a model is shown before anything is fetched:
// the planner's own figure, so that what the lobby promises and what the plan
// was built on cannot disagree. It reports false where some machine could not
// measure itself, since a rate that silently leaves one stage out would
// promise more than the ring can do.
func Estimate(p Plan) (float64, bool) {
	if len(p.Assignments) == 0 {
		return 0, false
	}
	members := make(map[int]Member, len(p.Members))
	for _, m := range p.Members {
		members[m.ID] = m
	}

	// The assignments are in ring order with the head first (BuildPlanWith).
	caps := make([]Capacity, 0, len(p.Assignments))
	sizes := make([]int, 0, len(p.Assignments))
	head := -1
	for i, a := range p.Assignments {
		c, ok := p.Work.Price(members[a.MemberID].Capability)
		if !ok {
			return 0, false
		}
		caps = append(caps, c)
		sizes = append(sizes, a.Blocks.Len())
		if a.Head {
			head = i
		}
	}
	if head < 0 {
		return 0, false
	}

	network := p.Ordering.Cost * 1e3 // milliseconds to microseconds
	r, _ := rate(caps, sizes, head, network, Drafter{}, 0, 1)
	return r, r > 0
}

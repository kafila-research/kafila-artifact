package session

import (
	"errors"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Which members hold blocks.
//
// A session once divided the model among every member it admitted. That is
// right when the slowest stage limits throughput, which is when many requests
// are in flight: another member can only shorten the slowest stage. It is
// wrong when the lap limits it, with few requests in flight: every member adds
// a hop to every token, and a slow or distant one adds more than its share of
// the blocks saves. So the planner starts from everyone and leaves out, one at
// a time, the member whose absence most raises the predicted throughput at the
// concurrency the session reserved for, while that raises it by more than
// HeadMargin. Members left out still serve prompts, through the head.
//
// Memory decides first: a member is left out only where the rest can still
// hold the model.

const (
	// MembershipAuto lets the planner choose which members hold blocks.
	MembershipAuto = "auto"

	// BaselineBandwidth divides in proportion to measured bandwidth, and
	// BaselineSingle runs the model on the one member that serves it fastest.
	BaselineBandwidth = "bandwidth"
	BaselineSingle    = "single"

	// BaselinePipeEdge plans as the planner does, ordering, membership and
	// division alike, from per-block and head costs each member was measured
	// paying in an earlier pass (Capability.ProfiledBlockUs), as a profiling
	// planner such as PipeEdge does, instead of from its device probe.
	BaselinePipeEdge = "pipeedge"

	// Observing is the assignment index an offer to an observer carries.
	Observing = -1
)

// Membership is one set of members selection considered: who it left out,
// and what the plan was predicted to serve without them.
type Membership struct {
	LeftOut         []string `json:"left_out,omitempty"`
	TokensPerSecond float64  `json:"tokens_per_second"`
	Chosen          bool     `json:"chosen,omitempty"`
}

// selectMembers plans among every member, then leaves members out one at a
// time while that raises the predicted throughput by more than HeadMargin.
func selectMembers(model string, spec shard.Model, members []Member, policy Policy) (Plan, error) {
	current := members
	best, err := planAll(model, spec, current, policy)
	if err != nil {
		return Plan{}, err
	}
	steps := []Membership{{TokensPerSecond: best.Predicted}}
	chosen := 0

	for len(current) > 1 && best.Predicted > 0 {
		next, at := Plan{}, -1
		for i := range current {
			trial := without(current, i)
			p, err := planAll(model, spec, trial, policy)
			if err != nil {
				continue
			}
			steps = append(steps, Membership{LeftOut: namesOf(missing(members, trial)), TokensPerSecond: p.Predicted})
			if p.Predicted > best.Predicted*(1+HeadMargin) && (at < 0 || p.Predicted > next.Predicted) {
				next, at = p, len(steps)-1
			}
		}
		if at < 0 {
			break
		}
		current, best, chosen = membersOf(next), next, at
	}

	steps[chosen].Chosen = true
	best.Memberships = steps
	best.Observers = missing(members, current)
	return best, nil
}

// bestSingle runs the model on the one member predicted to serve it fastest,
// the rest observing.
func bestSingle(model string, spec shard.Model, members []Member, policy Policy) (Plan, error) {
	single := policy
	single.Baseline, single.Membership = "", ""
	var best Plan
	found := false
	for i := range members {
		p, err := planAll(model, spec, members[i:i+1], single)
		if err != nil {
			continue
		}
		if !found || p.Predicted > best.Predicted {
			best, found = p, true
		}
	}
	if !found {
		return Plan{}, errors.New("session: no single member can hold this model at this context")
	}
	best.Observers = missing(members, membersOf(best))
	return best, nil
}

func without(ms []Member, i int) []Member {
	return append(append([]Member{}, ms[:i]...), ms[i+1:]...)
}

// membersOf is the members a plan's ring holds.
func membersOf(p Plan) []Member { return p.Members }

// missing is the members of all not in kept.
func missing(all, kept []Member) []Member {
	in := map[int]bool{}
	for _, m := range kept {
		in[m.ID] = true
	}
	var out []Member
	for _, m := range all {
		if !in[m.ID] {
			out = append(out, m)
		}
	}
	return out
}

func namesOf(ms []Member) []string {
	out := make([]string, len(ms))
	for i, m := range ms {
		out[i] = nameOf(m, m.ID)
	}
	return out
}

// predictedRate is what a division serves in total at concurrency: priced
// under the cost model, with the measured drafter where the plan speculates
// with one, and zero where some member could not be priced.
func predictedRate(ring []Member, spec shard.Model, room Room, sizes []int, head int, d Drafter, considered []Considered, concurrency int, profiled bool) float64 {
	caps, priced := capacities(ring, spec, room, profiled)
	if priced != len(ring) || len(sizes) != len(ring) {
		return 0
	}
	network := RingCost(ring) * 1e3
	step := 0.0
	for _, c := range considered {
		if c.Drafter == d.Name {
			step = c.StepMS * 1e3
		}
	}
	r, _ := rateWith(caps, sizes, head, network, RingPerPosition(ring, spec.Hidden)*1e3, d, step, concurrency)
	return r
}

// Observing reports whether the offer is to a member holding no blocks.
func (o Offer) Observing() bool { return o.Index == Observing }

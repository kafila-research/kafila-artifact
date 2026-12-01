package session

import "math"

// Which drafter a session speculates with, decided rather than given.
//
// Whether a drafter pays, and which, depends on things the planner already
// knows and a user does not: how long a lap is, how fast the head reads
// weights, how much memory the head has left once it holds its blocks. A
// drafter that doubles throughput on a ring spread across continents can cost
// more than it returns on a LAN, and one the head has no room for returns
// nothing at all. So the planner is handed candidates and chooses.
//
// Nothing here is a property of any particular model. What a drafter costs is
// derived, from its size and the head's own measurements, the way a stage's
// cost is (cost.go). What it is worth, how often the target agrees with it, is
// a property of the pair and cannot be derived, so it is only ever measured:
// by sessions that ran the pair, carried to the planner as data (Observed).
// Where it has not been measured, the planner does not guess.
//
// # Cold: no measurement
//
// Latency is what makes a larger drafter pay: the longer the lap, the more of
// it the head spends waiting, and the more drafting it can hide. So without a
// measurement the planner holds the largest drafter whose drafting the lap can
// hide, one step per request in flight, and leaves whether to draft at all to
// the runner, which measures as it goes and parks a drafter that does not pay.
//
// # Warm: every candidate measured
//
// A round sends g drafted tokens round the ring and commits, on average,
//
//	tau = (1 - a^(g+1)) / (1 - a)
//
// of them, a being the measured chance the target agrees with one drafted
// token (Leviathan et al.). Verifying g+1 positions instead of one costs a
// stage almost nothing, because a stage is reading weights, not computing, so
// the stage costs of cost.go stand. Pre-drafting hides drafting inside the lap
// on the measured share of rounds it predicts; what it cannot hide is added to
// the lap. With C requests in flight a session is limited either by the lap,
// or by its slowest stage, with the head's drafting counted as its own:
//
//	tokens/s = tau * min(C / round, 1 / slowest)
//
// The right-hand term is what the division alone optimises. On a ring spread
// across continents the left-hand term binds, and speculation moves it.

// Drafter is one way the head could speculate, as the planner prices it.
type Drafter struct {
	// Name is the catalogue model the head would fetch. Empty is the choice
	// not to speculate, which is a candidate like any other.
	Name string `json:"name,omitempty"`

	// Bytes is what holding it costs the head's memory: its weights, its
	// cache for every request served at once, and the branches it pre-drafts
	// into.
	Bytes int64 `json:"bytes,omitempty"`

	// StepBytes is what one draft step reads, its weights, and Layers the
	// blocks a step runs, each of which costs the host to issue.
	StepBytes int64 `json:"step_bytes,omitempty"`
	Layers    int   `json:"layers,omitempty"`

	// Observed is what sessions saw of this drafter against the target
	// being planned; nil where no session has.
	Observed *Observed `json:"observed,omitempty"`
}

// Speculates reports whether this candidate drafts at all.
func (d Drafter) Speculates() bool { return d.Name != "" }

// Observed is what a drafter was seen to be worth against one target.
type Observed struct {
	// Accept is the chance the target agreed with one drafted token.
	Accept float64 `json:"accept"`

	// Hit is the share of rounds that found their next draft already made,
	// drafted during the lap; zero where pre-drafting was never seen to hit.
	Hit float64 `json:"hit,omitempty"`
}

// Considered is one drafter candidate as the planner judged it, kept in the
// plan so that the choice can be held against what the session then does.
type Considered struct {
	Drafter string `json:"drafter,omitempty"`

	// Rule is how it was judged: "measured", scored on what sessions
	// observed, or "cost", on what it costs alone because some candidate had
	// not been measured.
	Rule string `json:"rule,omitempty"`

	// TokensPerSecond is the predicted rate at Depth, for measured ones.
	TokensPerSecond float64 `json:"tokens_per_second,omitempty"`
	Depth           int     `json:"depth,omitempty"`

	// StepMS is one draft step on the head, and WindowMS the head's idle time
	// per request in flight, which cold choice compares it with.
	StepMS   float64 `json:"step_ms,omitempty"`
	WindowMS float64 `json:"window_ms,omitempty"`

	// Accept and Hit are what sessions observed of it (Observed), for measured
	// ones: carried so the head can price it again mid-session without the
	// counts the planner had.
	Accept float64 `json:"accept,omitempty"`
	Hit    float64 `json:"hit,omitempty"`

	// Refused says why the candidate could not be planned at all.
	Refused string `json:"refused,omitempty"`
}

// laps is what a division costs a lap: every stage's time and the head's.
func laps(caps []Capacity, sizes []int, head int, network float64) (stage []float64, lap float64) {
	stage = make([]float64, len(caps))
	lap = network
	for i, c := range caps {
		stage[i] = c.Overhead + float64(sizes[i])*c.PerBlock
		if i == head {
			stage[i] += c.HeadCost
		}
		lap += stage[i]
	}
	return stage, lap
}

// window is the head's idle time per request in flight, in microseconds: what
// is left of a lap once the head has served every request's frame. Drafting
// that fits in it costs no request anything.
func window(caps []Capacity, sizes []int, head int, network float64, concurrency int) float64 {
	stage, lap := laps(caps, sizes, head, network)
	c := float64(max(concurrency, 1))
	return (lap - c*stage[head]) / c
}

// rate predicts the tokens a second a division serves with a measured
// drafter, or with none.
//
// caps and sizes are in ring order with the head at index head; network is one
// lap's worth of link latency in microseconds; step is one draft step on the
// head, in microseconds. It returns the rate and the draft depth it assumed,
// which it takes as deep as still pays.
func rate(caps []Capacity, sizes []int, head int, network float64, d Drafter, step float64, concurrency int) (float64, int) {
	return rateWith(caps, sizes, head, network, 0, d, step, concurrency)
}

// rateWith is rate with what each drafted position adds to a lap: a verify
// round of depth g carries g more positions down every edge than a plain step,
// and perPosition (microseconds, RingPerPosition) is what one costs. At zero it
// is rate. Without it the planner priced a deep draft on a ring with a narrow
// edge the same as on a wide one, and chose rings on which the depth
// controller then could not draft deep (linkcost.go, LinkCostAt).
func rateWith(caps []Capacity, sizes []int, head int, network, perPosition float64, d Drafter, step float64, concurrency int) (float64, int) {
	concurrency = max(concurrency, 1)
	stage, lap := laps(caps, sizes, head, network)

	serve := func(tau, round, headBusy float64) float64 {
		slowest := headBusy
		for i, s := range stage {
			if i != head {
				slowest = math.Max(slowest, s)
			}
		}
		if round <= 0 || slowest <= 0 {
			return 0
		}
		return tau * math.Min(float64(concurrency)/round, 1/slowest) * 1e6
	}

	best, depth := serve(1, lap, stage[head]), 0
	if !d.Speculates() || d.Observed == nil || d.Observed.Accept <= 0 || step <= 0 {
		return best, depth
	}

	a := math.Min(d.Observed.Accept, 1-1e-9)
	hit := math.Min(math.Max(d.Observed.Hit, 0), 1)
	// The same window the cold rule and the runtime's pre-draft budget use:
	// the head serves every request's frame in a lap, so each request may
	// draft in its share of what is left. This once took the whole of
	// lap - stage[head] whatever the concurrency. The head term below
	// already charged drafting to the head, so the error moved a prediction
	// only where hits were partial, but three definitions of one quantity
	// had to become one.
	window := window(caps, sizes, head, network, concurrency)
	for g := 1; ; g++ {
		tau := (1 - math.Pow(a, float64(g+1))) / (1 - a)
		draft := float64(g) * step
		unhidden := (1-hit)*draft + hit*math.Max(0, draft-window)
		// Drafting is the head's own time whether or not the lap hides it,
		// so under load it counts against the head as a stage.
		r := serve(tau, lap+unhidden+float64(g)*perPosition, stage[head]+draft)
		if r <= best {
			// tau flattens as g grows while drafting grows with it, so
			// once a step no longer pays, none deeper will.
			return best, depth
		}
		best, depth = r, g
	}
}

// calibration is how this machine's measured draft steps compare with what its
// shape probe said of the same drafters, weighted by how many steps each
// measurement covers; one where nothing has been both measured and probed.
func calibration(c Capability, seen Tallies) float64 {
	var measured, probed float64
	for _, t := range seen {
		if p := c.DraftSteps[t.Drafter]; p > 0 && t.Steps > 0 {
			measured += float64(t.StepMicros)
			probed += p * float64(t.Steps)
		}
	}
	if probed == 0 {
		return 1
	}
	return measured / probed
}

// draftStep is what one draft step costs the machine holding the drafter, in
// microseconds, or zero where that machine could not price itself.
//
// A step reads the drafter's weights and has the host issue every block of
// it, and the two overlap: the device reads while the host issues what comes
// next. So it costs whichever is longer, plus one dispatch. On an A100 the
// 0.6B, 1.7B and 4B steps measured 5.1, 5.9 and 9.6 ms against 1.3, 3.7 and
// 8.6 ms of weight reads: small drafters are bound by the host, large ones by
// memory, and a fixed overhead on top of the reads fits neither.
//
// Better figures are used where this machine has them. Where it has run the
// drafter before (seen, its own counts), what its steps took. Otherwise, where
// it timed the drafter's shape (Capability.DraftSteps), that time, corrected by
// how far the shape probe was from measurement for drafters this machine has
// run: the probe's error is mostly this machine's and this runtime's, so it
// carries from one drafter to the next.
func draftStep(d Drafter, c Capability, seen Tallies) float64 {
	if !d.Speculates() {
		return 0
	}
	if measured := seen.step(d.Name); measured > 0 {
		return measured
	}
	if probed := c.DraftSteps[d.Name]; probed > 0 {
		return probed * calibration(c, seen)
	}
	if c.Bandwidth <= 0 {
		return 0
	}
	reads := float64(d.StepBytes) / (c.Bandwidth * 1e3)
	issue := float64(d.Layers) * c.BlockHost
	return c.Dispatch + math.Max(reads, issue)
}

// Auditioned is a drafter the head tried against the target before serving:
// what it saw of the pair, and what a step took on the head.
type Auditioned struct {
	Drafter Drafter
	StepUS  float64
}

// ChooseAuditioned is which of the auditioned drafters the head keeps, or none,
// scored as the planner scores measured drafters but with what the head
// measured: its own decode lap in place of the planner's estimate, and each
// drafter's step as it ran there. The plan's own drafter is the incumbent,
// which another has to beat by the margin a head move needs.
func ChooseAuditioned(plan Plan, lapUS float64, heard []Auditioned) (Drafter, []Considered) {
	caps, sizes, head := plan.priced()
	// The lap as measured, less what the stages are priced at, is the network.
	_, compute := laps(caps, sizes, head, 0)
	return Reconsider(plan, math.Max(0, lapUS-compute), plan.Concurrency, heard, plan.Drafter)
}

// Reconsider is which drafter the head should hold now, of those it has on
// disk (heard, each with what it is worth against the target and what its step
// costs on the head) or none: each priced as the planner prices a measured
// drafter (rate), on the plan's division, with the network as the ring now
// measures it and the requests as many as are now in flight on average. The
// drafter held is the incumbent, which another has to beat by HeadMargin.
//
// The planner prices a session once, for the network it probed and the load
// it reserved for; neither holds for the life of a session, and which drafter
// pays turns on both. On an A100 the best drafter for Qwen3-8B at 100 ms a
// link was the 4B with one request in flight and the 1.7B with four.
func Reconsider(plan Plan, networkUS float64, concurrency int, heard []Auditioned, current string) (Drafter, []Considered) {
	caps, sizes, head := plan.priced()
	type option struct {
		d    Drafter
		rate float64
	}
	plain, _ := rate(caps, sizes, head, networkUS, Drafter{}, 0, concurrency)
	options := []option{{Drafter{}, plain}}
	considered := []Considered{{Rule: "auditioned", TokensPerSecond: plain}}
	incumbent := 0
	for _, h := range heard {
		r, depth := rate(caps, sizes, head, networkUS, h.Drafter, h.StepUS, concurrency)
		options = append(options, option{h.Drafter, r})
		c := Considered{Drafter: h.Drafter.Name, Rule: "auditioned", TokensPerSecond: r, Depth: depth, StepMS: h.StepUS / 1e3}
		if o := h.Drafter.Observed; o != nil {
			c.Accept, c.Hit = o.Accept, o.Hit
		}
		considered = append(considered, c)
		if h.Drafter.Name == current {
			incumbent = len(options) - 1
		}
	}
	best := 0
	for i, o := range options {
		if o.rate > options[best].rate {
			best = i
		}
	}
	if options[best].rate < options[incumbent].rate*(1+HeadMargin) {
		best = incumbent
	}
	return options[best].d, considered
}

// priced is the plan's division in ring order, each stage priced as the plan
// was, and which of them is the head.
func (plan Plan) priced() (caps []Capacity, sizes []int, head int) {
	caps, sizes = make([]Capacity, len(plan.Assignments)), make([]int, len(plan.Assignments))
	for i, a := range plan.Assignments {
		for _, m := range plan.Members {
			if m.ID == a.MemberID {
				caps[i], _ = plan.Work.Price(m.Capability)
			}
		}
		sizes[i] = a.Blocks.Len()
		if a.Head {
			head = i
		}
	}
	return caps, sizes, head
}

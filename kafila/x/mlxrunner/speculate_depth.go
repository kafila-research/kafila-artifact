package mlxrunner

import (
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"
)

// depthProbeInterval is the base cadence at which the controller drafts one past its
// selection to refresh the next position up; without it a shallow controller never
// notices a deeper draft becoming worthwhile.
const depthProbeInterval = 4

// depthProbeIntervalMax caps the probe backoff. Probes that keep changing nothing
// double the interval up to this cap, trading slower re-engagement — worst case
// plain decode speed, never below — for fewer probes.
const depthProbeIntervalMax = 512

// depthController drafts argmax_N EV(N) where EV(N) = committed(N) / cost(N), over
// depths from 0 (plain decode) up to one past the frontier, or the drafter's limit
// where that is shallower. The depth-0 floor lets it stop speculating when no draft
// pays; the frontier ceiling keeps it from scoring a depth on the optimistic
// inherited rate, so it climbs outward one position at a time as acceptance is
// measured rather than leaping deep.
//
// It holds the depth-selection state learned across requests — the target forward's
// per-depth cost curve, the drafts' per-position acceptance rates, the probe cadence,
// and the depth scheduled for the next round — persisted on the speculation so a fresh
// request starts at the proven-out depth instead of re-ramping from shallow.
type depthController struct {
	// mu serializes every request that updates or reads what is learned
	// here. The controller is shared by all of a head's requests, and on a
	// split model several are in flight at once, each ending its rounds on
	// its own goroutine: unguarded, two rounds ending together wrote the cost
	// model's map at once and the head died ("concurrent map writes").
	mu sync.Mutex

	cost   *costModel
	acc    *acceptanceModel
	probed bool // the previous round drafted a probe

	// drafterLimit is the deepest draft this model's drafter can produce, 0 when
	// nothing bounds it. A depth the drafter never produces is never measured,
	// and an unmeasured depth would always look best, pinning the search there.
	drafterLimit int

	// scheduled is the draft depth next() chose for the upcoming round, carried
	// across requests so a new request's first round consumes it instead of
	// recomputing at the boundary. Its zero value is the depth-0 warmup start.
	scheduled int

	// Probe cadence, persisted so a backed-off request need not restart at the base.
	probeInterval int // rounds between probes; backs off while probes change nothing
	probeSince    int // rounds since the cadence was last calibrated
	lastSelected  int // the selection the cadence was calibrated against

	// lap is a moving estimate of how long a verification frame spends away
	// on a split model, the window pre-drafting has to work in. It is learned
	// from every request's frames, so it lives here, under mu.
	lap time.Duration

	// On a split model a round is priced the way the session planner prices
	// it (session.rate), from parts measured apart, rather than by its wall
	// time alone. A round's wall time mixes the ring with the head's own
	// drafting, and with the other requests' work the head did meanwhile, so
	// a few rounds the drafter delayed, or rounds measured with one request in
	// flight and read with four, priced a depth wrongly until it was measured
	// again. And a parked controller never measured it again: its probes are
	// single rounds, which the same-depth gate discards. Sessions whose
	// drafting paid (acceptance 0.8 to 1.0 on a 150 ms lap) sat parked for the
	// rest of the session on one bad stretch.
	//
	// So on a split model ring is what a plain round costs apart from waiting
	// for the head, and off how much more a round at each depth costs, apart
	// from its drafting: the cost of a wider frame. Offsets are measured by
	// every round at their depth, probes included, so a parked controller's
	// probes find out when drafting pays again. busy is the head's own time a
	// round at each depth takes, pre-drafting included; step one draft step;
	// hit how often a round found its draft already made; serve the head's own
	// time per round but for pre-drafting; inFlight the requests drafting now.
	split    bool
	plain    bool        // a plain round has been measured
	ring     float64     // ms, what a plain round costs
	off      *costModel  // per depth, for the record; what prices a depth is slope
	slope    *slopeModel // ms each drafted position adds to a round
	busy     *costModel
	step     float64 // ms
	hit      float64
	serve    float64 // ms
	inFlight int

	// fixed holds the depth (fix) and serial turns off drafting ahead
	// (noPreDraft), both set from the plan for an experiment's controls.
	fixed  int
	serial bool
}

// roundSample is one round's time, from its start to the next's. clean says
// the round drafted as deep as the one before it, so no change of shape is in
// its time. On a split model it is taken apart: how long the round's own hops
// waited for the MLX thread; how long the thread spent drafting its proposal
// and pre-drafting the next; about how long it waited for pre-drafting that
// ran past its frame's return; and head, how long the thread worked over the
// round, for every request in flight.
type roundSample struct {
	drafts int
	wall   time.Duration
	clean  bool

	wait, propose, pre, late, head time.Duration
}

// inherit takes what from learned of the ring, which does not depend on the
// drafter: the lap, what a plain round costs, and the head's own work per
// round. What depends on the drafter (acceptance, the cost of each depth, its
// step and pre-draft hits) is learned again.
func (c *depthController) inherit(from *depthController) {
	from.mu.Lock()
	lap, plain, ring, serve := from.lap, from.plain, from.ring, from.serve
	from.mu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.lap, c.plain, c.ring, c.serve = lap, plain, ring, serve
}

// lapEstimate is the current estimate of a verification frame's lap, zero
// until one has been measured.
func (c *depthController) lapEstimate() time.Duration {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.lap
}

// observeLap folds one frame's measured lap into the estimate.
func (c *depthController) observeLap(lap time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lap == 0 {
		c.lap = lap
	} else {
		c.lap = (3*c.lap + lap) / 4
	}
}

// join and leave count the requests drafting at once, which share the head.
func (c *depthController) join() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.inFlight++
}

func (c *depthController) leave() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.inFlight = max(0, c.inFlight-1)
}

// preDraftBudget is how long one request may pre-draft while its frame is
// away. The head has the lap to serve every request in flight, each its own
// work and its pre-drafting, so a request gets its share of what their own
// work leaves: the planner's window (session.window). Past it the head is
// still drafting when frames come back, and every request waits.
func (c *depthController) preDraftBudget() time.Duration {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lap <= 0 {
		return 0
	}
	n := float64(max(c.inFlight, 1))
	lap := float64(c.lap) / float64(time.Millisecond)
	window := (lap - (n-1)*c.serve) / n
	return time.Duration(preDraftShare * max(0, window) * float64(time.Millisecond))
}

// observeCost folds one round's time into the cost of its draft depth, and on
// a split model its parts into the costs a depth is priced from. A round that
// changed depth is folded in only where its depth already has a clean sample,
// so no depth's first price carries a change of shape; after that a probe's
// round counts, which is what lets a parked controller see drafting get
// cheaper.
func (c *depthController) observeCost(r roundSample) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if r.clean {
		c.cost.observe(r.drafts, r.wall)
	}
	if !c.split || r.drafts < 0 || r.wall <= 0 || (!r.clean && !c.sampled(r.drafts)) {
		return
	}
	ms := func(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
	sample := ms(r.wall - r.wait - r.propose - r.late)
	// A plain round measures the ring; a drafting round, measured against it,
	// its depth's offset. Nothing else can tell a slower ring from a costlier
	// depth: were drafting rounds to move the ring, a stretch that slowed only
	// drafting would read as a slower ring, pricing plain rounds up with it,
	// and the controller would draft on through it. The price of this is that
	// the ring is not measured while the controller drafts, so a ring that
	// has since slowed makes plain rounds look cheaper than they are; what the
	// controller then does is park, measure the ring again, and draft again
	// once its probes find drafting still pays.
	if r.drafts == 0 {
		if !c.plain {
			c.plain, c.ring = true, sample
		} else {
			c.ring += costEWMAAlpha * min(costClampFraction*c.ring, sample-c.ring)
		}
		return
	}
	if !c.plain {
		return
	}
	c.off.fold(r.drafts, sample-c.ring, c.ring)
	c.slope.observe((sample - c.ring) / float64(r.drafts))
	// The head's own time for a request's round is its share of what the
	// thread worked over the round. Timing the ring's own hops instead, from
	// outside, counted their wait behind other requests as work: with four in
	// flight the head looked saturated by its own work, and no request was
	// left any time to pre-draft in.
	busy := ms(r.head) / float64(max(c.inFlight, 1))
	c.busy.fold(r.drafts, busy, 0)
	serve := max(0, busy-ms(r.pre))
	if c.serve == 0 {
		c.serve = serve
	} else {
		c.serve += costEWMAAlpha * (serve - c.serve)
	}
}

// hitEWMAAlpha weights the newest round in the pre-draft hit rate.
const hitEWMAAlpha = 0.1

// observeProposal folds one proposal into the draft step's cost and the
// pre-draft hit rate: ready says it was found already drafted, and took is
// what drafting it cost when it was not, after feeding the drafter fed tokens.
func (c *depthController) observeProposal(drafts int, ready bool, fed int, took time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	outcome := 0.0
	if ready {
		outcome = 1
	}
	c.hit += hitEWMAAlpha * (outcome - c.hit)
	if ready || drafts <= 0 || fed > modelDraftStepFed {
		return
	}
	step := float64(took) / float64(time.Millisecond) / float64(drafts)
	if c.step == 0 {
		c.step = step
	} else {
		c.step += costEWMAAlpha * (step - c.step)
	}
}

// sampled reports whether depth n has a price of its own yet.
func (c *depthController) sampled(n int) bool {
	switch {
	case !c.split:
		return c.cost.sampled(n)
	case n == 0:
		return c.plain
	}
	return c.slope.ready()
}

// priced reports whether two depths have prices, so they can be compared: a
// plain round and, beside the zero offset plain rounds hold, one other.
func (c *depthController) priced() bool {
	if c.split {
		return c.plain && c.slope.ready()
	}
	return c.cost.ready()
}

// offset is how much more than a plain round a round at depth n costs, apart
// from its drafting: n positions at what one costs (slopeModel).
func (c *depthController) offset(n int) float64 {
	if n == 0 {
		return 0
	}
	return float64(n) * c.slope.delta()
}

// price is the time a request's round at depth n costs, in ms. Off a split
// model it is the round's measured wall time. On one it is priced as the
// session planner prices a round (session.rate): the ring and the cost of a
// frame this wide, plus the drafting the lap did not hide, unless the head,
// serving every request in flight, is what sets the pace.
func (c *depthController) price(n int) float64 {
	if !c.split {
		return c.cost.cost(n)
	}
	round := c.ring + c.offset(n)
	if n == 0 {
		return round
	}
	round += (1 - c.hit) * float64(n) * c.step
	return max(round, float64(max(c.inFlight, 1))*c.busy.cost(n))
}

// observeRound folds one round's outcome into the acceptance rates, when it
// has any to fold, and returns the depth for the round after.
func (c *depthController) observeRound(observed, accepted int) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if observed > 0 {
		c.acc.observe(observed, accepted)
	}
	return c.next()
}

// schedule is the depth scheduled for the next round a request opens with.
func (c *depthController) schedule() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.scheduled
}

// fix holds the draft depth at n for every round, where n > 0, instead of
// choosing it: the control an experiment compares the controller against. The
// controller still learns, so its records say what it would have chosen.
func (c *depthController) fix(n int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.fixed = n
	if n > 0 {
		c.scheduled = n
	}
}

// noPreDraft turns off drafting ahead while a frame is away: every round then
// drafts after its frame returns, the serial schedule pre-drafting is
// measured against.
func (c *depthController) noPreDraft() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.serial = true
}

// preDrafts reports whether drafting ahead is on.
func (c *depthController) preDrafts() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return !c.serial
}

func newDepthController() *depthController {
	return &depthController{
		cost: newCostModel(), off: plainOffset(), slope: &slopeModel{}, busy: newCostModel(),
		acc: newAcceptanceModel(), probeInterval: depthProbeInterval,
	}
}

func (c *depthController) frontier() int { return c.acc.frontier() }

// limit is the deepest depth the search considers: one past the frontier, held
// to what the drafter can produce.
func (c *depthController) limit() int {
	limit := c.frontier() + 1
	if c.drafterLimit > 0 {
		limit = min(limit, c.drafterLimit)
	}
	return limit
}

// next returns the draft depth for the upcoming step: the EV-optimal depth (held
// to the search limit), except periodically it probes one past the selection to
// refresh the next position up. The probe stays within that limit. The cadence
// doubles toward its cap while probes change nothing and resets on any selection
// change, giving the new selection a full interval to settle. The chosen depth is
// recorded in c.scheduled for the next request's open to consume.
func (c *depthController) next() (depth int) {
	defer func() { c.scheduled = depth }()
	if c.fixed > 0 {
		if c.drafterLimit > 0 {
			return min(c.fixed, c.drafterLimit)
		}
		return c.fixed
	}
	sel := c.selected()
	if sel != c.lastSelected {
		c.probeInterval = depthProbeInterval
		c.probeSince = 0
		c.lastSelected = sel
	} else if c.probed {
		c.probeInterval = min(c.probeInterval*2, depthProbeIntervalMax)
	}
	c.probed = false

	c.probeSince++
	if c.probeSince >= c.probeInterval {
		c.probeSince = 0
		if probe := min(sel+1, c.limit()); probe != sel {
			c.probed = true
			return probe
		}
	}
	// Seed a clean cost sample for every depth in [0, frontier+1] before judging by
	// EV. Cost is only recorded when a round's draft depth matches the prior round's
	// (the same-depth gate dropping batch-shape transitions), so a depth never dwelt
	// at has no clean sample; draft the shallowest such depth to dwell there. Without
	// this the controller stays at the one depth it can sit at without a transition
	// (depth 0) and never learns that drafting pays on a deep-optimum model.
	if seed := c.costSeedDepth(); seed >= 0 {
		return seed
	}
	return sel
}

// costSeedDepth is the shallowest depth within the search limit with no clean
// cost sample, or -1 if all are sampled; the bound keeps cost-seeding from
// outrunning the acceptance frontier or the drafter.
func (c *depthController) costSeedDepth() int {
	limit := c.limit()
	for n := 0; n <= limit; n++ {
		if !c.sampled(n) {
			return n
		}
	}
	return -1
}

// selected returns the EV-optimal draft depth without mutating probe state, the
// argmax within the search limit. The frontier bound keeps the inherited optimistic
// rate from making ever-deeper depths look best; the depth-0 floor lets it stop
// speculating. Returns 0 until the cost model can compare depths.
func (c *depthController) selected() int {
	if !c.priced() {
		return 0
	}
	limit := c.limit()
	best, bestEV := 0, c.acc.expectedCommitted(0)/c.price(0)
	for n := 1; n <= limit; n++ {
		if ev := c.acc.expectedCommitted(n) / c.price(n); ev > bestEV {
			best, bestEV = n, ev
		}
	}
	return best
}

// slopeWindow is how many recent drafting rounds the cost of one drafted
// position is the median of: enough that one stalled round among them moves
// nothing, few enough that a parked controller's probes turn it within a
// handful once a slow stretch has passed.
const slopeWindow = 9

// slopeModel is what each drafted position adds to a round on a split model,
// apart from drafting: the throughput model's lap + n*delta. Every drafting
// round at every depth measures delta, as its offset over a plain round per
// position, and the estimate is the median of the most recent.
//
// It replaced pricing each depth by a running estimate of its own, which took
// a depth's first round whole and let later ones move it only a little. On the
// Tier B fleet a Mac in the ring stalled for 1.5 to 1.9 s in two of the first
// three rounds drafted at depth 3, which priced depth 3 at 4.6 s over a
// 1.3 s plain round; the controller drafted at 2 for the rest of the session,
// and, searching only one past what it had measured, never tried 4. Sessions
// on the same ring whose first rounds were clean climbed to depth 4 to 6 and
// served three times as fast. A median of per-position costs gives no depth
// a price of its own to be stuck with, and prices depths not yet drafted
// from those that were, which is what the session planner assumes of them.
type slopeModel struct {
	recent []float64 // ms per drafted position, oldest first
}

func (s *slopeModel) observe(perPosition float64) {
	s.recent = append(s.recent, perPosition)
	if len(s.recent) > slopeWindow {
		s.recent = s.recent[len(s.recent)-slopeWindow:]
	}
}

func (s *slopeModel) ready() bool { return len(s.recent) > 0 }

// delta is the median per-position cost, never below zero: a drafting round
// can come in under the plain-round estimate, and a negative cost would have
// deeper drafts look cheaper than shallow ones.
func (s *slopeModel) delta() float64 {
	if len(s.recent) == 0 {
		return 0
	}
	v := slices.Clone(s.recent)
	slices.Sort(v)
	m := v[len(v)/2]
	if len(v)%2 == 0 {
		m = (v[len(v)/2-1] + v[len(v)/2]) / 2
	}
	return max(m, 0)
}

// costEWMAAlpha weights the newest cost sample. Fixed-depth cost is low-variance,
// so a responsive alpha converges in a few visits while smoothing scheduler jitter.
const costEWMAAlpha = 0.3

// costModel is the target-forward cost for validating N drafts — a fused batch of
// 1 current token plus N drafts — as an EWMA per visited draft depth read by
// piecewise-linear interpolation between samples (flat beyond the extremes).
// Interpolation assumes no curve shape, so a steep compute-bound or flat
// bandwidth-bound forward is represented as measured. Cost is static within a run,
// learned from decode steps that already sync the forward, so there is no startup
// probe.
type costModel struct {
	ewma   map[int]float64 // EWMA of measured ms by draft depth
	depths []int           // sampled draft depths, sorted; updated as new depths arrive
}

func newCostModel() *costModel {
	return &costModel{ewma: map[int]float64{}}
}

// costClampFraction bounds one sample's EWMA innovation. A host stall (cache trim,
// backpressure) can inflate a sample severalfold; unclamped it can flip the EV
// comparison against plain decode, and once the controller stops parking it stops
// resampling depth 0, so the error never heals. A genuine cost change still
// converges because every sample keeps pushing toward it.
const costClampFraction = 0.25

// observe folds one forward's wall time into the draft depth's EWMA, clamping the
// innovation so one stall-inflated sample cannot move it far.
func (m *costModel) observe(drafts int, dt time.Duration) {
	if drafts < 0 || dt <= 0 {
		return
	}
	ms := float64(dt) / float64(time.Millisecond)
	if v, ok := m.ewma[drafts]; ok {
		limit := costClampFraction * v
		m.ewma[drafts] = v + costEWMAAlpha*max(-limit, min(limit, ms-v))
		return
	}
	m.add(drafts, ms)
}

// fold folds ms into the draft depth's EWMA as observe does, but clamps only
// a rise, to a fraction of scale, or of the estimate itself when scale is
// zero. A stall only ever makes a round slower, so a fall is taken whole: a
// price a stall inflated comes back down within a few samples, where clamped
// both ways it took dozens, and a parked controller samples a depth only when
// it probes. A model of offsets, which sit near zero, clamps against what they
// are offsets from.
func (m *costModel) fold(drafts int, ms, scale float64) {
	v, ok := m.ewma[drafts]
	if !ok {
		m.add(drafts, ms)
		return
	}
	if scale == 0 {
		scale = v
	}
	m.ewma[drafts] = v + costEWMAAlpha*min(costClampFraction*scale, ms-v)
}

// plainOffset is a model of offsets from a plain round, which holds depth 0's,
// zero, from the start, so depths are read between it and those measured.
func plainOffset() *costModel {
	m := newCostModel()
	m.add(0, 0)
	return m
}

// add records the first sample at a draft depth.
func (m *costModel) add(drafts int, ms float64) {
	m.ewma[drafts] = ms
	i, _ := slices.BinarySearch(m.depths, drafts)
	m.depths = slices.Insert(m.depths, i, drafts)
}

// ready reports whether two distinct depths have been sampled, so a slope exists.
func (m *costModel) ready() bool { return len(m.ewma) >= 2 }

func (m *costModel) sampled(drafts int) bool {
	_, ok := m.ewma[drafts]
	return ok
}

// cost returns the estimated forward wall time (ms) for validating drafts tokens:
// a piecewise-linear interpolation of the per-depth EWMAs, clamping to the nearest
// sample outside the sampled range (the curve beyond is unknown).
func (m *costModel) cost(drafts int) float64 {
	ds := m.depths
	if len(ds) == 0 {
		return 0
	}
	if drafts <= ds[0] {
		return m.ewma[ds[0]]
	}
	if drafts >= ds[len(ds)-1] {
		return m.ewma[ds[len(ds)-1]]
	}
	for i := 1; i < len(ds); i++ {
		if drafts <= ds[i] {
			lo, hi := ds[i-1], ds[i]
			t := float64(drafts-lo) / float64(hi-lo)
			return m.ewma[lo] + t*(m.ewma[hi]-m.ewma[lo])
		}
	}
	return m.ewma[ds[len(ds)-1]]
}

// sampleString reports the EWMA ms per visited draft depth for diagnostics.
func (m *costModel) sampleString() string {
	ds := m.depths
	parts := make([]string, 0, len(ds))
	for _, d := range ds {
		parts = append(parts, fmt.Sprintf("%d:%.0fms", d, m.ewma[d]))
	}
	return strings.Join(parts, " ")
}

// acceptanceEWMAAlpha weights the newest acceptance outcome. Acceptance drifts with
// content, so an EWMA follows the drift instead of being anchored by early tokens.
const acceptanceEWMAAlpha = 0.1

// acceptanceMinSamples is how many reaches a position needs before its rate is
// trusted; since the search reaches one past the frontier, it also gates how fast
// the frontier advances. Set near the EWMA's memory (~1/alpha); larger only slows
// the ramp, since each depth is re-measured as it is drafted.
const acceptanceMinSamples = 10

// acceptanceModel learns the per-position conditional acceptance rate — the chance
// position i is accepted given every draft before it already was — as an EWMA, shared
// across requests so a fresh request keeps the proven-out frontier. Drift is handled
// by the EWMA forgetting, not by discarding the estimate.
type acceptanceModel struct {
	rate []float64 // EWMA acceptance rate given the prefix survived; index i is position i
	seen []int     // times position i was reached (warmup gate for rate)
}

func newAcceptanceModel() *acceptanceModel {
	return &acceptanceModel{rate: []float64{0}, seen: []int{0}}
}

func (a *acceptanceModel) grow(i int) {
	for len(a.seen) <= i {
		a.rate = append(a.rate, 0)
		a.seen = append(a.seen, 0)
	}
}

// observe folds a step's outcome into each reached position's EWMA. A position is
// reached only when the prefix before it survived (accepted >= i-1), and is accepted
// iff accepted >= i; updating only the surviving prefix avoids diluting deeper
// positions the step never reached.
func (a *acceptanceModel) observe(drafted, accepted int) {
	for i := 1; i <= drafted; i++ {
		if accepted < i-1 {
			break // prefix did not survive to position i; deeper positions unreached
		}
		a.grow(i)
		outcome := 0.0
		if accepted >= i {
			outcome = 1.0
		}
		if a.seen[i] == 0 {
			a.rate[i] = outcome
		} else {
			a.rate[i] += acceptanceEWMAAlpha * (outcome - a.rate[i])
		}
		a.seen[i]++
	}
}

// acceptance returns the rate position i is accepted given its prefix survived. An under-sampled
// position inherits the deepest trusted rate rather than zero, so the controller
// keeps exploring deeper instead of locking shallow on noise.
func (a *acceptanceModel) acceptance(i int) float64 {
	if i >= 1 && i < len(a.seen) && a.seen[i] >= acceptanceMinSamples {
		return a.rate[i]
	}
	// Inherit the deepest trusted rate; fall back to optimistic 1 if none yet.
	for j := i - 1; j >= 1; j-- {
		if j < len(a.seen) && a.seen[j] >= acceptanceMinSamples {
			return a.rate[j]
		}
	}
	return 1
}

// expectedCommitted returns expected committed tokens at depth N: the current token,
// which always commits, plus the expected number of accepted drafts — each draft
// position contributes the probability its whole prefix was accepted, the running
// product of the per-position acceptance rates summed over positions.
func (a *acceptanceModel) expectedCommitted(n int) float64 {
	total, prod := 1.0, 1.0
	for k := 1; k <= n; k++ {
		prod *= a.acceptance(k)
		total += prod
	}
	return total
}

// frontier is the deepest position with a trusted acceptance rate. The controller
// never selects beyond frontier+1, so the selection grows outward one position at a
// time instead of jumping deep on the inherited optimistic rate.
func (a *acceptanceModel) frontier() int {
	f := 0
	for i := 1; i < len(a.seen); i++ {
		if a.seen[i] >= acceptanceMinSamples {
			f = i
		} else {
			break
		}
	}
	return f
}

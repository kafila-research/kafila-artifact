package trace

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"time"
)

// NodeSummary is what one node's clock can say about one request, and nothing
// more.
//
// Elapsed and Accounted both come from that node's monotonic clock, so their
// difference is exact. That difference is the point: it is time the node spent
// on the request that no span claimed, and publishing it keeps instrumentation
// gaps visible instead of letting them be silently absorbed into whichever
// measured bucket happens to be nearby.
type NodeSummary struct {
	Node string

	// Elapsed is the furthest offset any span reached — how long the request
	// was live on this node.
	Elapsed time.Duration

	// Accounted is the sum of span durations.
	Accounted time.Duration

	// Residual is Elapsed minus Accounted: measured-but-unattributed time.
	Residual time.Duration

	// Overlapped is true when Accounted exceeds Elapsed, which means spans on
	// this node overlapped in time. That is not an error, but it makes
	// Residual meaningless, so it is flagged rather than hidden.
	Overlapped bool

	ByKind  map[Kind]time.Duration
	ByPhase map[Phase]time.Duration

	Spans int
}

// Summary aggregates a request's spans per node. There is deliberately no
// cluster-wide "total time" derived from spans: nodes run concurrently during
// prefill, so summing across them would overcount, and comparing their clocks
// would be meaningless. Wall-clock total belongs to whoever served the request
// and is reported separately.
type Summary struct {
	Request string
	Nodes   []*NodeSummary
	Hops    []Hop

	// InconsistentHops counts hops whose sender and receiver measurements
	// disagree — the receiver claimed more time than the sender saw end to
	// end. Non-zero means the instrumentation is wrong, not the network.
	InconsistentHops int
}

// TotalHopBytes is the payload moved between nodes for this request.
func (s *Summary) TotalHopBytes() int64 {
	var n int64
	for _, h := range s.Hops {
		n += h.Bytes
	}
	return n
}

// InFlight is the total time genuinely in transit across all hops. Exact: it
// subtracts each receiver's self-reported work from the sender's round trip and
// makes no symmetry assumption.
func (s *Summary) InFlight() time.Duration {
	var d time.Duration
	for _, h := range s.Hops {
		d += h.InFlight()
	}
	return d
}

// Node returns a node's summary, or nil.
func (s *Summary) Node(name string) *NodeSummary {
	for _, n := range s.Nodes {
		if n.Node == name {
			return n
		}
	}
	return nil
}

// Parse reads an NDJSON span stream and aggregates it.
//
// Lines carrying a "hop" type are collected as hops; everything else is read as
// a span. Unparseable lines are an error rather than a silent skip: a trace with
// holes in it produces confidently wrong summaries.
func Parse(r io.Reader) (map[string]*Summary, error) {
	out := map[string]*Summary{}

	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64<<10), 8<<20)

	for line := 1; sc.Scan(); line++ {
		raw := sc.Bytes()
		if len(raw) == 0 {
			continue
		}

		var probe struct {
			Type    string `json:"type"`
			Request string `json:"request"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil {
			return nil, fmt.Errorf("trace line %d: %w", line, err)
		}

		sum := out[probe.Request]
		if sum == nil {
			sum = &Summary{Request: probe.Request}
			out[probe.Request] = sum
		}

		if probe.Type == "hop" {
			var h Hop
			if err := json.Unmarshal(raw, &h); err != nil {
				return nil, fmt.Errorf("trace line %d: %w", line, err)
			}
			sum.Hops = append(sum.Hops, h)
			if !h.Consistent() {
				sum.InconsistentHops++
			}
			continue
		}

		var s Span
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, fmt.Errorf("trace line %d: %w", line, err)
		}
		sum.add(s)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}

	for _, sum := range out {
		sum.finish()
	}
	return out, nil
}

func (s *Summary) add(sp Span) {
	n := s.Node(sp.Node)
	if n == nil {
		n = &NodeSummary{
			Node:    sp.Node,
			ByKind:  map[Kind]time.Duration{},
			ByPhase: map[Phase]time.Duration{},
		}
		s.Nodes = append(s.Nodes, n)
	}

	n.Spans++
	n.Accounted += sp.Duration
	n.ByKind[sp.Kind] += sp.Duration
	n.ByPhase[sp.Phase] += sp.Duration
	if sp.Offset > n.Elapsed {
		n.Elapsed = sp.Offset
	}
}

func (s *Summary) finish() {
	for _, n := range s.Nodes {
		if n.Accounted > n.Elapsed {
			n.Overlapped = true
			n.Residual = 0
			continue
		}
		n.Residual = n.Elapsed - n.Accounted
	}
	sort.Slice(s.Nodes, func(i, j int) bool { return s.Nodes[i].Node < s.Nodes[j].Node })
}

// A ring's throughput is decided by one trip round it, and the parts of that
// trip live on the hop records rather than on the spans.
//
// Only the head writes a span stream, so the spans describe the head and nobody
// else. What every node contributed is on the hop: each stage measured itself on
// its own clock and reported a duration, which is the one form of cross-machine
// attribution that survives having no shared clock. Summarising a ring from the
// spans therefore describes a single node and calls it the circuit — which is
// exactly the mistake this exists to stop being made twice.

// StageCost is what one node spent per token, over many tokens.
type StageCost struct {
	// Node is the block range the stage held, which is how a hop names it.
	Node string

	// Compute is the median. Median rather than mean because the first token of
	// a request carries prefill, and a mean lets one such token contaminate
	// every figure derived from it.
	Compute time.Duration

	// P10 and P90 bracket the spread, so a figure that moved around is not
	// reported as though it stood still.
	P10, P90 time.Duration

	Tokens int
}

// Circuit is what one token cost the ring.
type Circuit struct {
	// Stages in the order the hop reported them, which is ring order from the
	// head.
	Stages []StageCost

	// Bottleneck is the slowest stage: what the ring runs at, and the ceiling
	// on aggregate throughput however many requests are in flight.
	Bottleneck StageCost

	// Compute is the sum of the stages — the work — and InFlight is what is
	// left of the round trip once the work is removed.
	Compute  time.Duration
	InFlight time.Duration

	// Total is the median round trip: what one token actually took, and the
	// reciprocal of the per-user rate.
	Total time.Duration

	// Hops is how many decode hops the figures came from. One is not a
	// measurement; this is reported so a reader can tell.
	Hops int
}

// PerUser is the token rate one request sees, from the whole circuit.
func (c Circuit) PerUser() float64 { return rate(c.Total) }

// Ceiling is the rate the bottleneck allows, which no amount of concurrency
// exceeds — the same bound the planner minimises when it divides a model.
func (c Circuit) Ceiling() float64 { return rate(c.Bottleneck.Compute) }

func rate(d time.Duration) float64 {
	if d <= 0 {
		return 0
	}
	return float64(time.Second) / float64(d)
}

// DecodeCircuit summarises the decode hops of a recorded session.
//
// Prefill and alignment hops are excluded: prefill processes the whole prompt
// in chunks and alignment carries no work at all, so including either describes
// something other than the per-token cost the ring is judged on.
func DecodeCircuit(hops []Hop) Circuit {
	var (
		order   []string
		byStage = map[string][]time.Duration{}
		trips   []time.Duration
		counted int
	)

	for _, h := range hops {
		if h.Phase != PhaseDecode || len(h.Stages) == 0 {
			continue
		}
		counted++
		trips = append(trips, h.RoundTrip)
		for _, s := range h.Stages {
			if _, seen := byStage[s.Node]; !seen {
				order = append(order, s.Node)
			}
			byStage[s.Node] = append(byStage[s.Node], s.Compute)
		}
	}
	if counted == 0 {
		return Circuit{}
	}

	c := Circuit{Total: median(trips), Hops: counted}
	for _, node := range order {
		d := byStage[node]
		st := StageCost{
			Node:    node,
			Compute: median(d),
			P10:     quantile(d, 0.1),
			P90:     quantile(d, 0.9),
			Tokens:  len(d),
		}
		c.Stages = append(c.Stages, st)
		c.Compute += st.Compute
		if st.Compute > c.Bottleneck.Compute {
			c.Bottleneck = st
		}
	}

	// What is left of the round trip once every stage's own work is removed.
	// Negative would mean the stages claimed more than the trip took, which is
	// an instrumentation fault rather than a fast network, so it is floored
	// rather than reported as a negative time.
	if c.InFlight = c.Total - c.Compute; c.InFlight < 0 {
		c.InFlight = 0
	}
	return c
}

func median(d []time.Duration) time.Duration { return quantile(d, 0.5) }

// quantile is nearest-rank, on a copy so the caller's slice keeps its order.
func quantile(d []time.Duration, p float64) time.Duration {
	if len(d) == 0 {
		return 0
	}
	c := append([]time.Duration(nil), d...)
	sort.Slice(c, func(i, j int) bool { return c[i] < c[j] })
	i := int(p * float64(len(c)-1))
	return c[i]
}

// FirstToken is what a person waits for before anything appears.
//
// It is a different quantity from the decode rate and is not derivable from it.
// A token in steady state crosses the ring once; the first token crosses it
// once per prefill chunk as well, because the prompt is processed in chunks and
// every chunk goes the whole way round. On a ring whose edges cost tens of
// milliseconds that dominates, and reporting only tokens a second describes a
// session nobody has waited for yet.
//
// Measured from the spans the session already emits rather than from a client's
// stopwatch. A client can only time the stream it received, which folds in its
// own distance from the head and says nothing about where the time went; this
// separates the prompt's passage round the ring from the first token's.
type FirstToken struct {
	// Prefill is the whole prompt's passage: every chunk, every hop.
	Prefill time.Duration

	// Decode is the first token's own circuit, which should look like any
	// other token's.
	Decode time.Duration

	// Total is what the head could not answer before, and so what a caller
	// waited for.
	Total time.Duration

	// Chunks is how many prefill circuits the prompt took. One is a short
	// prompt; the cost grows with the prompt, not with the answer.
	Chunks int

	// Requests is how many separate waits the hops described. Anything above
	// one means the figures above are several requests added together and are
	// not a time anybody waited: see TimeToFirstToken.
	//
	// Zero means no prompt was seen at all, so the hops could not be segmented
	// and nothing vouches for them being one request. A decode-only trace lands
	// here.
	Requests int
}

// Sound reports whether the figures describe a single wait, which is the only
// thing time to first token means.
func (f FirstToken) Sound() bool { return f.Requests == 1 }

// TimeToFirstToken reduces one request's hops to what its first token cost.
//
// Prefill hops are summed rather than averaged: every chunk is work that had to
// happen before the first token could, so the total is the wait. The decode
// side takes only token zero, which is the one that completes the wait.
//
// # One request, not one session
//
// The hops must belong to a single request. Summing is what makes the prefill
// figure right for one request and meaningless for several: five answers
// generated in a row contain five prefills, and adding them reports a wait
// nobody experienced. This was written taking a session and reported 31.6
// seconds for a session whose every answer began in under 2.6.
//
// Rather than trust the caller, the count of separate requests is derived and
// published. Prefill restarts at chunk zero, so a second chunk zero is a second
// request -- and a caller that has passed a whole session gets a figure marked
// unsound rather than a plausible wrong number. Parse already groups by
// request, so the ordinary path supplies the right hops without thinking about
// it; this catches the caller who reaches past it.
func TimeToFirstToken(hops []Hop) FirstToken {
	first, ft := firstRequest(hops)

	// The first generated token, by index rather than by assuming zero.
	//
	// A token's index is its position in the sequence, so the first one a
	// request generates is numbered after the prompt: a five-token prompt
	// generates token five. Looking for token zero therefore finds the first
	// token of no request at all -- it silently matched nothing, and every
	// figure this produced was prefill alone, short by one whole circuit.
	firstToken, found := 0, false
	for _, h := range first {
		if h.Phase != PhaseDecode || h.Token == NoIndex {
			continue
		}
		if !found || h.Token < firstToken {
			firstToken, found = h.Token, true
		}
	}

	for _, h := range first {
		switch h.Phase {
		case PhasePrefill:
			ft.Prefill += h.RoundTrip
			if h.Chunk >= ft.Chunks {
				ft.Chunks = h.Chunk + 1
			}
		case PhaseDecode:
			// A ring reports one hop per edge, so the first token appears as
			// several hops sharing an index.
			if found && h.Token == firstToken {
				ft.Decode += h.RoundTrip
			}
		}
	}

	ft.Total = ft.Prefill + ft.Decode
	return ft
}

// firstRequest splits off the hops belonging to the earliest request, and
// counts how many requests were present.
//
// Two signals, and both are applied. The name a hop carries partitions the
// stream: it is the sequence the ring passes between nodes, so it is the same
// identifier every machine used for the work, and it is the only thing that can
// separate requests served concurrently, whose hops arrive interleaved.
//
// The shape of what remains is then checked regardless of whether a name was
// found, because a name is only as good as what wrote it. Traces recorded
// before the recorder was per-request stamped every hop with the constant
// "pipeline", and trusting that name reported a whole session as one request --
// which is the very failure this guard exists to catch, so the guard must not
// depend on the thing that failed.
func firstRequest(hops []Hop) ([]Hop, FirstToken) {
	named := map[string]bool{}
	for _, h := range hops {
		if h.Request != "" {
			named[h.Request] = true
		}
	}

	group := hops
	if len(named) > 0 {
		want, out := "", []Hop(nil)
		for _, h := range hops {
			if h.Request == "" {
				continue
			}
			if want == "" {
				want = h.Request
			}
			if h.Request == want {
				out = append(out, h)
			}
		}
		group = out
	}

	out, prompts := segment(group)

	var ft FirstToken
	// However the stream was partitioned, the number of requests is the larger
	// of what the names said and what the shape shows. A stream with distinct
	// names is at least that many requests; a single name covering several
	// prompts is at least as many as there were prompts.
	ft.Requests = len(named)
	if prompts > ft.Requests {
		ft.Requests = prompts
	}
	return out, ft
}

// segment returns the hops up to the second prompt, and how many prompts were
// seen.
//
// Prefill chunks number from zero and decode follows them, so a chunk zero
// arriving after the request has moved past chunk zero is a new prompt.
// Consecutive chunk-zero hops are not: a ring reports one hop per edge, so a
// single chunk appears as several hops sharing an index -- which is the
// distinction that matters and the one an earlier attempt at this got wrong.
func segment(hops []Hop) ([]Hop, int) {
	var out []Hop
	prompts, progressed := 0, false

	for _, h := range hops {
		newPrompt := h.Phase == PhasePrefill && h.Chunk == 0 && (progressed || prompts == 0)
		if newPrompt {
			prompts++
			// Reset, so the remaining hops of this same chunk -- one per edge --
			// are not each read as another prompt.
			progressed = false
		}
		if (h.Phase == PhasePrefill && h.Chunk > 0) || h.Phase == PhaseDecode {
			progressed = true
		}
		// Counting continues past the first request, because how many there
		// were is the thing the caller is warned with.
		if prompts <= 1 {
			out = append(out, h)
		}
	}
	return out, prompts
}

// FirstToken is what the caller of this request waited for.
//
// The method rather than the bare function is the form to prefer: a Summary is
// one request by construction, so reaching it this way cannot be handed a
// session by mistake.
func (s *Summary) FirstToken() FirstToken { return TimeToFirstToken(s.Hops) }

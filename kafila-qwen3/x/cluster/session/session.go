// Package session assembles a ring from machines that arrive separately.
//
// Running a split model across two laptops needs one thing the ring itself does
// not provide: agreement. Every node has to know which blocks it owns, which
// address to serve on, and which address to forward to, and today those are
// hand-written flags that have to be consistent across machines or the model
// loads wrong in ways that produce fluent nonsense rather than an error.
//
// A session is the smallest thing that removes the hand-writing. One machine
// hosts, the others join and say what they can carry, the host divides the model
// and hands each member its assignment. Nothing here is clever — the planner is
// a proportional split, which is the baseline R13 exists to beat — but it is the
// shape the real thing has, and it makes a two-machine testbed a single command
// on each side.
//
// One deliberate limitation: the head is the only member that answers prompts.
// Every other node proxies to it, so a session has many contributors and one
// place to ask, which is enough to measure a real network.
//
// That is not a limit on requests in flight. A split model spends most of each
// token waiting on the network, and that wait is where another request's work
// belongs -- so the runner serves several at once (mlxrunner/runner.go), and
// Policy.Concurrency is how a session says how many, since the cache each one
// needs is memory the planner has to reserve before it divides anything.
package session

import (
	"errors"
	"fmt"

	"github.com/kafila-research/protocol/reach"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Capability is what a machine reports about itself when joining.
//
// WorkingSet is the figure that actually constrains a shard: MLX's recommended
// maximum resident set, not total system memory. On unified memory those differ
// substantially, and the second number would consistently overpromise.
type Capability struct {
	Name       string `json:"name"`
	WorkingSet int64  `json:"working_set_bytes"`
	GPU        bool   `json:"gpu"`

	// Port is where this member will accept ring frames. The host pairs it
	// with the address the connection arrived from rather than trusting a
	// self-reported host, which is wrong behind NAT and a lie from anyone
	// hostile.
	Port int `json:"port"`

	// ServePort is where this machine offers the runner interface. It is here
	// because any member may turn out to be the head, and the others then need
	// somewhere to point — which is not knowable from the host's own flags.
	ServePort int `json:"serve_port,omitempty"`

	// Bandwidth is how fast this machine reads weights, in GB/s, and is the
	// figure the planner divides by.
	//
	// Generating one token reads every weight once and does two floating-point
	// operations with it, so a stage costs about what it costs to read what it
	// holds. See cost.go, which predicts this machine's per-block time to within
	// 1% from this number alone.
	//
	// Zero means the machine could not measure itself, which a planner must
	// treat as unknown rather than as slow.
	Bandwidth float64 `json:"bandwidth_gbps,omitempty"`

	// Dispatch is what one evaluation costs this device before it computes
	// anything, in microseconds. It is the planner's estimate of the cost a
	// stage pays per token whatever it holds — known to be an underestimate, and
	// the weakest term in the model (cost.go).
	Dispatch float64 `json:"dispatch_us,omitempty"`

	// Compute is how fast this machine multiplies matrices, in GFLOP/s.
	//
	// It is no longer what blocks are divided by: between one Mac and one L40S
	// it differed by 5.09x where the real per-block times differed by 2.43x, and
	// a planner using it hands the wrong machine too many blocks (measurements.md
	// M6). It is still reported, because it is the right figure for the batched
	// case C3 will have to answer, and because a machine reporting both makes
	// the difference between reading weights and multiplying them visible rather
	// than assumed.
	//
	// It remains the fallback where bandwidth was not measured, which is no
	// worse than what every session had before.
	Compute float64 `json:"compute_gflops,omitempty"`

	// ProfiledBlockUs is what one block actually cost on this machine, in
	// microseconds, from having run blocks on it rather than from a device
	// probe. ProfiledHeadUs is the extra it paid for being the head.
	//
	// These are what a profiling planner divides by, and they exist so that
	// approach can be run here rather than argued about. PipeEdge profiles
	// resident weights, which cannot be done before placement is decided
	// because the weights are not there yet; the answer to that is a two-pass
	// bootstrap, where a first placement is measured and a second is planned
	// from the measurement. This is where the second pass reads what the first
	// one learned.
	//
	// They are deliberately not a fallback for a machine that failed its probe.
	// A figure derived from a device and a figure measured from a run are not
	// interchangeable, and a session that quietly mixed them would be neither
	// thing. Zero means nothing was profiled, and a plan that needs these and
	// does not have them is refused rather than approximated.
	ProfiledBlockUs float64 `json:"profiled_block_us,omitempty"`
	ProfiledHeadUs  float64 `json:"profiled_head_us,omitempty"`

	// Simulated says the figures above were declared rather than measured, and
	// that a plan made from them describes hardware this session did not have.
	//
	// It is carried into the session record for the same reason simulated link
	// latency is reported separately from measured latency: a number that stands
	// in for a device has to be impossible to mistake for one that came from a
	// device.
	Simulated bool `json:"simulated,omitempty"`

	// Reach is what this machine found out about its own network: whether it
	// can be reached directly, and if not, why. It is measured before joining,
	// against the rendezvous, so the planner has it at the moment it is
	// planning rather than after the ring is already wired.
	Reach *reach.Behaviour `json:"reach,omitempty"`

	// Direct is what a neighbour needs to attempt a direct path here.
	Direct *DirectAddr `json:"direct,omitempty"`
}

// DirectAddr is this member's end of a direct path.
//
// The external address is not here: it is Reach.Reflexive, measured on the very
// socket this data plane will use, and duplicating it would let the two drift
// apart. That they are the same socket is the property hole punching rests on.
type DirectAddr struct {
	// Fingerprint names the key that will answer, and is the only key the far
	// end will accept on this edge.
	Fingerprint string `json:"fingerprint"`

	// Local is the address on this machine's own network, offered so that two
	// members behind one router reach each other without troubling a NAT.
	Local string `json:"local,omitempty"`
}

// Member is one machine that has joined.
type Member struct {
	ID         int        `json:"id"`
	Capability Capability `json:"capability"`

	// Host is what the coordinator observed, not what the member claimed.
	Host string `json:"host"`

	// PeerID names this member at the rendezvous, when one is in use.
	//
	// It takes precedence over Host and Port, because behind NAT the observed
	// address is not something anyone can dial: the peer id is what the
	// transport resolves, and the planner does not need to know which kind of
	// name it is handling.
	PeerID string `json:"peer_id,omitempty"`
}

// Addr is where this member accepts ring frames.
func (m Member) Addr() string {
	if m.PeerID != "" {
		return m.PeerID
	}
	return fmt.Sprintf("%s:%d", m.Host, m.Capability.Port)
}

// Assignment is one member's part of the plan.
type Assignment struct {
	MemberID int         `json:"member_id"`
	Blocks   shard.Range `json:"blocks"`
	Head     bool        `json:"head"`
	Tail     bool        `json:"tail"`

	// Listen is the address this member serves on, and Next the address it
	// forwards to. The head's Next is the first stage; the tail's Next is the
	// head's return listener, which is what closes the ring.
	Listen string `json:"listen"`
	Next   string `json:"next"`
}

// Plan is the whole session, published once every member has joined.
type Plan struct {
	// ServeAddr is where the head answers prompts.
	//
	// Members proxy to it rather than answering themselves: the head owns the
	// embedding, the output projection and the sampler, so it is the only node
	// that can turn tokens into tokens. Carrying the address in the plan means a
	// member does not have to be told separately where to send.
	ServeAddr string `json:"serve_addr"`

	Model          string       `json:"model"`
	TotalBlocks    int          `json:"total_blocks"`
	TiedEmbeddings bool         `json:"tied_embeddings"`
	Members        []Member     `json:"members"`
	Assignments    []Assignment `json:"assignments"`

	// Ordering is why the members are in the order they are, kept so a session
	// record can show what the plan expected of the network and a later
	// measurement can be held against it.
	Ordering Ordered `json:"ordering"`

	// Concurrency is how many requests this session was planned to serve at
	// once, travelling with the plan so that the reservation and the admission
	// are one decision.
	//
	// The planner sets memory aside for this many on every node. If the runner
	// then admits a different number, one of the two is wrong and nothing says
	// so: admitting more than was reserved exhausts a node mid-request, and
	// reserving more than is admitted quietly withholds memory nothing can use
	// -- which refused allocations that would have run, and turned a
	// twelve-client measurement into four clients' throughput with thirteen
	// times the wait.
	Concurrency int `json:"concurrency,omitempty"`

	// Work is what the model was priced at: the bytes a stage reads per token,
	// and per token as the head.
	//
	// It travels with the plan so that every member can price the plan it was
	// handed, not just the machine that made it. Without it a member can say
	// what it was told to hold and not what that was expected to cost, and the
	// prediction is only checkable where it was made.
	Work Work `json:"work"`
}

// HeadPeer is the peer id of the member that answers prompts.
//
// A member needs it to reach the head over a relay, where an address is no use
// to anybody. It is derived from the assignments rather than assumed to be
// member zero, which matters now that the head is placed by cost and may be any
// machine in the session.
func (p Plan) HeadPeer() string {
	for _, a := range p.Assignments {
		if a.Head {
			return p.PeerOf(a.MemberID)
		}
	}
	return ""
}

// PeerOf names a member at the rendezvous, or empty for a session that is not
// using one.
//
// By ID rather than by position. Members are stored in ring order and a member's
// ID is where it joined from, so indexing the slice by ID reads whichever
// machine happens to sit in that position — which was right only while the two
// orders coincided.
func (p Plan) PeerOf(id int) string {
	for _, m := range p.Members {
		if m.ID == id {
			return m.PeerID
		}
	}
	return ""
}

// AddrOf is where a member accepts ring frames: a peer id where one is in use,
// and an address otherwise.
func (p Plan) AddrOf(id int) string {
	for _, m := range p.Members {
		if m.ID == id {
			return m.Addr()
		}
	}
	return ""
}

// Downstream is every stage after the head, in ring order, with the blocks each
// holds.
//
// The head does not talk to them — in a ring it talks only to its successor —
// so this is reporting: it is what lets a console say who holds what. It starts
// after the head because that is where a reader expects a pipeline to start,
// and the head is first in the plan whichever machine it turned out to be.
func (p Plan) Downstream() ([]string, []shard.Range) {
	var (
		addrs  []string
		blocks []shard.Range
	)
	for _, a := range p.Assignments {
		if a.Head {
			continue
		}
		addrs = append(addrs, p.AddrOf(a.MemberID))
		blocks = append(blocks, a.Blocks)
	}
	return addrs, blocks
}

// For returns a member's assignment.
func (p Plan) For(id int) (Assignment, bool) {
	for _, a := range p.Assignments {
		if a.MemberID == id {
			return a, true
		}
	}
	return Assignment{}, false
}

// Neighbours names the two members this one shares an edge with: the one it
// forwards to and the one it accepts from.
//
// Assignments are in ring order and the ring closes, so the head's predecessor
// is the tail. Both are needed because traversal is per edge and a node has to
// arrange one as the initiator and one as the responder.
func (p Plan) Neighbours(memberID int) (next, prev string) {
	at := -1
	for i, a := range p.Assignments {
		if a.MemberID == memberID {
			at = i
			break
		}
	}
	if at < 0 || len(p.Assignments) < 2 {
		return "", ""
	}
	peer := func(i int) string {
		id := p.Assignments[(i+len(p.Assignments))%len(p.Assignments)].MemberID
		for _, m := range p.Members {
			if m.ID == id {
				return m.PeerID
			}
		}
		return ""
	}
	return peer(at + 1), peer(at - 1)
}

// BuildPlan divides a model across members, decides which of them is the head,
// and wires them into a ring.
//
// Three decisions in a fixed sequence, and the sequence is the design:
//
//   - Order, from reachability, because that is the term an ordering changes and
//     nothing else does (ordering.go).
//   - Head, by rotating the ring, which changes no edge and so cannot undo the
//     first decision.
//   - Blocks, exactly, because with the order fixed the division is solvable
//     rather than searched (partition.go).
//
// Taking the order and the division together would be NP-complete. Taking them
// apart, in this sequence, each one is exact.
//
// The head is no longer whoever typed the command. It owns the embedding, the
// output projection and the sampler, and it reads the whole vocabulary matrix
// every token — about ten blocks' worth on Qwen3-0.6B — so which machine holds
// it is a cost question, and it is answered here.
func BuildPlan(model string, spec shard.Model, members []Member) (Plan, error) {
	return BuildPlanWith(model, spec, members, Policy{})
}

// Policy is what a planner is allowed to decide, for experiments that need one
// of its decisions held still.
//
// A planner with no way to be switched off cannot be measured: the value of a
// decision is the difference between making it and not, and that difference is
// unobtainable if the decision is unconditional.
type Policy struct {
	// PinHead keeps the head on the machine the session was opened on, whatever
	// the cost model prefers. It is the control for the head-placement decision
	// and is not a tuning knob: a session run this way is deliberately worse
	// than the planner can do, and the session record says so.
	PinHead bool

	// Context and Concurrency are what the plan has to be able to serve, and
	// decide how much of each machine the key-value cache will claim.
	//
	// Zero means the model's declared maximum context and a single request.
	// Those two defaults are not equally cautious and the difference is
	// deliberate: context is taken at its maximum because a long prompt can
	// arrive at any time and the cache for it cannot be found later, while
	// concurrency is taken at one because the runner allocates a request's cache
	// when the request arrives, so planning for four that never come would
	// refuse sessions that would have worked. A session that knows it will serve
	// several people should say so here.
	Context     int
	Concurrency int

	// CountRelays orders the ring by counting relayed edges rather than by what
	// its edges cost, which is what this did before latency was priced. It is
	// the control for the ordering rule, in the same sense PinHead is the
	// control for head placement: a claim that ordering by cost is worth
	// something needs the arrangement it is worth something against.
	//
	// On machines that are all about as far from the rendezvous as each other
	// the two agree and this changes nothing. It is on a fleet spread across
	// the world that they diverge (linkcost.go).
	CountRelays bool

	// Baseline replaces the planner's division with a naive one, so that what
	// the planner is worth can be stated as a difference rather than asserted.
	//
	//   "even"   every machine takes the same number of blocks, which is what
	//            shard.Split does and what an unaware system does.
	//   "memory" blocks in proportion to reported working set, which is what
	//            this planner did before it measured anything (M4).
	//
	// Empty means the planner decides. Ordering and head placement are left
	// alone: this is the control for the division only, so that the three
	// decisions can be attributed separately.
	Baseline string
}

// BuildPlanWith is BuildPlan with one or more of its decisions constrained.
func BuildPlanWith(model string, spec shard.Model, members []Member, policy Policy) (Plan, error) {
	if len(members) == 0 {
		return Plan{}, errors.New("session: a plan needs at least one member")
	}
	if spec.Blocks < len(members) {
		return Plan{}, fmt.Errorf("session: %d members cannot each hold a block of a %d-block model",
			len(members), spec.Blocks)
	}

	ordered := OrderWith(members, policy.CountRelays)
	head, sizes, err := divide(ordered.Members, spec, policy)
	if err != nil {
		return Plan{}, err
	}
	// "pipeedge" is a baseline in the sense that it is something to be compared
	// against, but not in the sense the other two are: it does not divide the
	// way something that declines to measure would. It plans, with the same
	// ordering and the same optimal division as the planner, from measured
	// per-block costs instead of derived ones -- so it is handled inside divide
	// and must not be overwritten here by a naive split.
	if policy.Baseline != "" && policy.Baseline != "pipeedge" {
		head, sizes = 0, baseline(policy.Baseline, ordered.Members, spec.Blocks)
	}
	if policy.PinHead {
		// The anchor is index 0, which Order left where the session host was, so
		// pinning is simply declining the rotation.
		head, sizes = 0, mustDivideAt(ordered.Members, spec, sizes, head)
	}

	// Whatever produced the division — the planner, a baseline, a pin, or the
	// fallbacks that know nothing about memory — it has to fit. Checked here,
	// once, because the alternative is each path remembering to, and the two
	// that exist to be deliberately naive would be the ones to forget.
	if err := roomFor(ordered.Members, RoomOf(spec, policy.Context, policy.Concurrency), head, sizes); err != nil {
		return Plan{}, err
	}

	// Rotated so the head is first. Everything downstream — the assignments,
	// the record, the console — reads the ring in order from the head, and a
	// ring can be written starting anywhere, so this costs nothing and saves
	// every reader from having to know where the head is.
	ring := rotated(ordered.Members, head)
	sizes = rotated(sizes, head)
	ordered.Members = ring

	// The ring closes on the head, wherever it turned out to be. The tail dials
	// it exactly as every other edge is dialled: for a relayed session that is a
	// peer id, and for a directly-addressed one the head's own ring port, which
	// is the same address it accepts its predecessor on.
	if head := ring[0]; head.PeerID == "" && (head.Host == "" || head.Capability.Port == 0) {
		return Plan{}, errors.New("session: the head has no address for the ring to close on")
	}
	returnAddr := ring[0].Addr()

	plan := Plan{
		ServeAddr:      serveAddrOf(ring[0]),
		Model:          model,
		TotalBlocks:    spec.Blocks,
		TiedEmbeddings: spec.TiedEmbeddings,
		Members:        ring,
		Ordering:       ordered,
		Work:           WorkOf(spec),
		// What cache was reserved for, so that every node admits the same
		// number it was planned around.
		Concurrency: policy.Concurrency,
	}

	start := 0
	for i, m := range ring {
		next := returnAddr
		if i+1 < len(ring) {
			next = ring[i+1].Addr()
		}
		plan.Assignments = append(plan.Assignments, Assignment{
			MemberID: m.ID,
			Blocks:   shard.Range{Start: start, End: start + sizes[i]},
			Head:     i == 0,
			Tail:     i == len(ring)-1,
			Listen:   fmt.Sprintf(":%d", m.Capability.Port),
			Next:     next,
		})
		start += sizes[i]
	}

	return plan, nil
}

// serveAddrOf is where members proxy prompts to, when the head has an address
// anybody can dial.
//
// Empty is the ordinary case for a relayed session: nobody can dial the head, so
// members reach it by peer id over the rendezvous instead (Plan.HeadPeer).
func serveAddrOf(head Member) string {
	if head.Host == "" || head.Capability.ServePort == 0 {
		return ""
	}
	return fmt.Sprintf("%s:%d", head.Host, head.Capability.ServePort)
}

// baseline divides the way something that does not measure would.
//
// It exists to be beaten. A planner that cannot be compared against the obvious
// alternative is a planner nobody has reason to believe in, and both of these
// are what the obvious alternative actually is: an even split is what an unaware
// system does, and a memory split is what this one did before M4.
func baseline(kind string, members []Member, total int) []int {
	switch kind {
	case "memory":
		return proportional(members, total)
	default: // "even"
		sizes := make([]int, len(members))
		base, extra := total/len(members), total%len(members)
		for i := range sizes {
			sizes[i] = base
			if i < extra {
				sizes[i]++
			}
		}
		return sizes
	}
}

// mustDivideAt re-divides with the head held at the anchor.
//
// The sizes computed for a moved head do not describe a plan with the head back
// where it started — the head's share is smaller precisely because it is the
// head — so the division has to be redone rather than rotated back.
func mustDivideAt(members []Member, spec shard.Model, moved []int, at int) []int {
	work := WorkOf(spec)
	caps := make([]Capacity, len(members))
	priced := 0
	for i, m := range members {
		if c, ok := work.Price(m.Capability); ok {
			caps[i] = c
			priced++
		}
	}
	if priced == len(members) {
		if sizes, ok := Partition(spec.Blocks, caps); ok {
			return sizes
		}
	}
	// Nothing better to say than what the unpinned division produced, rotated
	// back so the block ranges at least stay contiguous from the anchor.
	return rotated(moved, (len(members)-at)%len(members))
}

// divide chooses the head and shares the blocks out, so that the slowest stage
// is as fast as it can be. It returns the index of the head in members.
//
// Three tiers, because a session is only as well planned as its worst-instrumented
// machine and refusing to plan is not an option:
//
//   - Every machine measured its bandwidth and the manifest gave block sizes:
//     the full cost model, and the head goes wherever it is cheapest.
//   - Somebody could not, but everyone reported arithmetic throughput: divide by
//     that, which is what the previous planner did. It cannot price the head, so
//     the head stays where the cycle started.
//   - Nothing useful at all: divide by memory, which is what every session got
//     before any of this existed.
//
// Each tier is strictly better informed than the one below, and a session
// silently dropping to a lower one would be invisible, so BuildPlan's caller
// logs which was used.
func divide(members []Member, spec shard.Model, policy Policy) (int, []int, error) {
	total := spec.Blocks
	work := WorkOf(spec)
	room := RoomOf(spec, policy.Context, policy.Concurrency)

	// Which question is being asked of the machines: what their devices say they
	// should cost, or what they were measured costing. The two are not mixed
	// within a ring, and a profiled plan missing a profile is refused below
	// rather than quietly falling back to the derived one -- a comparison
	// between the two approaches is worthless if one can silently become the
	// other.
	profiled := policy.Baseline == "pipeedge"

	caps := make([]Capacity, len(members))
	priced := 0
	for i, m := range members {
		caps[i].MaxBlocks = room.MaxBlocks(m.Capability, false)
		caps[i].MaxHead = room.MaxBlocks(m.Capability, true)
		price := work.Price
		if profiled {
			price = func(c Capability) (Capacity, bool) { return PriceProfiled(c) }
		}
		if c, ok := price(m.Capability); ok {
			caps[i].PerBlock, caps[i].Overhead, caps[i].HeadCost = c.PerBlock, c.Overhead, c.HeadCost
			priced++
		}
	}
	if profiled && priced != len(members) {
		missing := []string{}
		for _, m := range members {
			if m.Capability.ProfiledBlockUs <= 0 {
				missing = append(missing, m.Capability.Name)
			}
		}
		return 0, nil, fmt.Errorf(
			"session: a profiled plan needs a measured per-block cost from every member, and %v gave none: "+
				"run the profiling pass first and pass its figures with --profile-block-us",
			missing)
	}
	if priced == len(members) {
		if head, sizes, ok := Ring(total, caps); ok {
			return head, sizes, nil
		}
		// Priced every machine and still found nothing. With speeds known and
		// every division tried, the only thing left to refuse for is memory --
		// and refusing is the right answer: the alternative is a plan that loads
		// and then runs out of memory partway through serving.
		if room.Known() {
			return 0, nil, notEnoughRoom(members, room, total)
		}
	}

	// Arithmetic throughput, in arbitrary units: only ratios between machines
	// affect a division. There is no head term here — the cost of being the head
	// is a quantity of bytes read, and this tier does not know how many — so the
	// head is left where it was and only the blocks are balanced.
	known := 0
	for i, m := range members {
		caps[i] = Capacity{}
		if m.Capability.Compute > 0 {
			caps[i].PerBlock = 1 / m.Capability.Compute
			known++
		}
	}
	if known == len(members) {
		if sizes, ok := Partition(total, caps); ok {
			return 0, sizes, nil
		}
	}

	return 0, proportional(members, total), nil
}

// roomFor reports whether a division fits, naming the machine that does not.
//
// "This session cannot run this model" is not actionable; "your laptop was given
// nine blocks and can hold four" is.
func roomFor(members []Member, room Room, head int, sizes []int) error {
	if !room.Known() || len(sizes) != len(members) {
		return nil
	}
	for i, m := range members {
		allowed := room.MaxBlocks(m.Capability, i == head)
		switch {
		case allowed < 0:
			return fmt.Errorf("session: %s cannot hold the embedding, so it cannot be the head",
				nameOf(m, i))
		case allowed > 0 && sizes[i] > allowed:
			return fmt.Errorf("session: %s was given %d blocks and can hold %d at this context",
				nameOf(m, i), sizes[i], allowed)
		}
	}
	return nil
}

// notEnoughRoom explains a division that does not exist at all, as against one
// that exists and does not fit.
func notEnoughRoom(members []Member, room Room, blocks int) error {
	var total, heads int
	for _, m := range members {
		if n := room.MaxBlocks(m.Capability, false); n > 0 {
			total += n
		}
		if room.MaxBlocks(m.Capability, true) >= 0 {
			heads++
		}
	}
	// Only a reason if it is *the* reason: one machine too small for the
	// embedding is no obstacle while another can carry it.
	if heads == 0 {
		return fmt.Errorf("session: no machine here can hold the embedding, and a ring needs one that can")
	}
	return fmt.Errorf("session: these %d machines can hold %d of the model's %d blocks at this context",
		len(members), total, blocks)
}

// nameOf is what to call a machine in a message, falling back to its position
// for one that joined without saying.
func nameOf(m Member, i int) string {
	if m.Capability.Name != "" {
		return m.Capability.Name
	}
	return fmt.Sprintf("member %d", i)
}

// proportional divides total blocks by reported working set, giving every
// member at least one and handing the remainder to the largest machines.

func proportional(members []Member, total int) []int {
	var sum int64
	for _, m := range members {
		if m.Capability.WorkingSet > 0 {
			sum += m.Capability.WorkingSet
		}
	}

	sizes := make([]int, len(members))

	// With nothing to go on, divide evenly rather than guessing.
	if sum <= 0 {
		base, extra := total/len(members), total%len(members)
		for i := range sizes {
			sizes[i] = base
			if i < extra {
				sizes[i]++
			}
		}
		return sizes
	}

	assigned := 0
	remainders := make([]float64, len(members))
	for i, m := range members {
		exact := float64(m.Capability.WorkingSet) / float64(sum) * float64(total)
		sizes[i] = max(1, int(exact))
		remainders[i] = exact - float64(int(exact))
		assigned += sizes[i]
	}

	// Largest-remainder, then trim from the largest holders if the floor of one
	// block each pushed the total over.
	for assigned < total {
		best, bestR := -1, -1.0
		for i := range members {
			if remainders[i] > bestR {
				best, bestR = i, remainders[i]
			}
		}
		sizes[best]++
		remainders[best] = -1
		assigned++
	}
	for assigned > total {
		big, bigN := -1, 1
		for i := range members {
			if sizes[i] > bigN {
				big, bigN = i, sizes[i]
			}
		}
		if big < 0 {
			break
		}
		sizes[big]--
		assigned--
	}

	return sizes
}

// Offer is what a host sends a member once it has planned: the whole plan, and
// which assignment in it belongs to the recipient.
//
// The whole plan travels rather than just the one assignment because a member
// needs the model name, the block total and the tie flag to load its shard, and
// because the console shows the shape of the ring it is part of.
type Offer struct {
	Plan  Plan `json:"plan"`
	Index int  `json:"index"`
}

// Mine returns the recipient's assignment.
func (o Offer) Mine() (Assignment, error) {
	if o.Index < 0 || o.Index >= len(o.Plan.Assignments) {
		return Assignment{}, fmt.Errorf("session: offer names assignment %d of %d",
			o.Index, len(o.Plan.Assignments))
	}
	return o.Plan.Assignments[o.Index], nil
}

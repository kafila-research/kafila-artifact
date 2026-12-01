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
	"cmp"
	"errors"
	"fmt"
	"slices"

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

	// Upload is how fast this member can send, in bytes a second, measured as
	// it opened its data plane; zero where it was not. A prompt crosses the
	// ring at the speed of the slowest upload carrying it (orientRing).
	Upload float64 `json:"upload_bps,omitempty"`

	// Wire is the payload encodings this member reads (wire.Encodings), so a
	// head compresses only for a ring where every member can decode it. A
	// member from before there were any says nothing.
	Wire []string `json:"wire,omitempty"`

	// Device is what the accelerator calls itself, such as "Apple M3 Max",
	// and Backend which of MLX's backends drives it: metal, cuda or cpu.
	// Neither is planned with; they are how a person tells the machines in a
	// lobby apart.
	Device  string `json:"device,omitempty"`
	Backend string `json:"backend,omitempty"`

	// Port is where this member will accept ring frames. The host pairs it
	// with the address the connection arrived from rather than trusting a
	// self-reported host, which is wrong behind NAT and a lie from anyone
	// hostile.
	Port int `json:"port"`

	// ServePort is where this machine offers the runner interface. It is here
	// because any member may turn out to be the head, and the others then need
	// somewhere to point — which is not knowable from the host's own flags.
	ServePort int `json:"serve_port,omitempty"`

	// DirectInterface says this machine, as the head, serves its interface on
	// its direct paths as well as through the rendezvous (Direct.DialInterface),
	// so a member with a direct path to it forwards prompts over that path
	// rather than through the rendezvous. A machine from before says nothing,
	// and is asked through the rendezvous as it always was.
	DirectInterface bool `json:"direct_interface,omitempty"`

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

	// BlockHost is what issuing one transformer block's graph costs this
	// machine's host, in microseconds, measured on a block small enough that
	// the device's part is negligible. It prices draft steps, which on a small
	// drafter are bound by the host rather than by reading weights
	// (drafting.go). Zero means unmeasured, and a step is then priced by its
	// reads alone.
	BlockHost float64 `json:"block_host_us,omitempty"`

	// DraftSteps is what one decode step of each catalogue model small enough
	// to draft with costs this machine, in microseconds, timed at the model's
	// own shapes without fetching it (mlx.DraftStepCost). It prices drafting
	// on this machine as the head, where the block figure above only
	// approximates it.
	DraftSteps map[string]float64 `json:"draft_steps_us,omitempty"`

	// Drafting is what this machine has seen speculation worth, as the head
	// of past sessions: the planner prices drafters with everyone's counts
	// (tally.go).
	Drafting Tallies `json:"drafting,omitempty"`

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

	// Site is where this machine stands in for being, when a session spread
	// over one machine or one network emulates geography (Sites). Empty for a
	// machine that is where it is.
	Site string `json:"site,omitempty"`

	// Reach is what this machine found out about its own network: whether it
	// can be reached directly, and if not, why. It is measured before joining,
	// against the rendezvous, so the planner has it at the moment it is
	// planning rather than after the ring is already wired.
	Reach *reach.Behaviour `json:"reach,omitempty"`

	// Direct is what a neighbour needs to attempt a direct path here.
	Direct *DirectAddr `json:"direct,omitempty"`

	// Identity is the fingerprint of the key this machine proves itself with
	// on relayed streams (relay.go).
	Identity string `json:"identity,omitempty"`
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

	// Links is what this member measured to each other member before the
	// plan was made, by peer id (probe.go). Empty where the session was too
	// large to probe every pair, or probing was turned off, and the planner
	// predicts each edge instead (LinkCost).
	Links map[string]Link `json:"links,omitempty"`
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

	// KVBudget is the key/value cache this member keeps on its device, what
	// its memory has left once it holds its share; zero keeps every request
	// resident. Per member, because an 80 GB card and a 24 GB one in the
	// same ring have nothing in common but the model.
	KVBudget int64 `json:"kv_budget,omitempty"`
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

	// Drafter is the model the head drafts with, fetched whole by the head
	// alone; empty when the session does not speculate. The head's share of
	// the plan was sized with it counted.
	Drafter string `json:"drafter,omitempty"`

	// Drafting is every drafter the planner weighed, with what it predicted
	// for each, so the choice can be checked against what the session does.
	Drafting []Considered `json:"drafting,omitempty"`

	// Auditions are the drafters the head tries before it serves, where the
	// planner had to choose on cost because some were unmeasured: every
	// candidate that fits the room kept for Drafter. The head measures each
	// against the target, keeps the best (ChooseAuditioned), and records what
	// it measured, so the next session plans them as measured.
	Auditions []string `json:"auditions,omitempty"`

	// Alternates are the drafters the head also fetches where the planner
	// chose on measurement: those that fit the room kept for Drafter and pay
	// best at some number of requests in flight up to Concurrency. The head
	// can move to one mid-session when the load or the network moves
	// (Reconsider), without fetching anything while it serves.
	Alternates []string `json:"alternates,omitempty"`

	// RoomFor is the drafter the head's room was made for, where it is not
	// Drafter: the largest of the alternates, so the head can move to any of
	// them without holding more than it was planned to.
	RoomFor string `json:"room_for,omitempty"`

	// Context is the longest a request may run, prompt and reply, that
	// every member reserved cache for: the policy's, or the model's own
	// maximum where the policy named none or more. Residency says members
	// keep only the cache their memory has room for (Policy.Residency).
	Context   int  `json:"context,omitempty"`
	Residency bool `json:"residency,omitempty"`

	// Predicted is the tokens a second the plan is expected to serve, in
	// total, at the concurrency it reserved for (rate), or zero where the
	// members could not be priced.
	Predicted float64 `json:"predicted_tokens_per_second,omitempty"`

	// Observers are members that hold no blocks: membership selection left
	// them out of the ring because the session serves faster without them.
	// Each still receives the plan and serves prompts by passing them to the
	// head. Memberships is every membership selection considered, in order.
	Observers   []Member     `json:"observers,omitempty"`
	Memberships []Membership `json:"memberships,omitempty"`

	// Tier is how the blocks were divided: "cost" where every machine priced
	// itself and the full cost model ran, "compute" where some could not and
	// arithmetic throughput stood in, "memory" where nothing was measured. A
	// session that silently fell to a cruder tier would be indistinguishable
	// from one that did not, and a measurement taken on it would be reported
	// as the planner's.
	Tier string `json:"tier,omitempty"`

	// HoldDrafter keeps the head on the drafter it starts with for the whole
	// session, where otherwise it moves between those on disk as the load and
	// the network move: for comparing the two.
	HoldDrafter bool `json:"hold_drafter,omitempty"`

	// DraftControls fix how the head speculates, for an experiment's
	// controls: the draft depth held fixed, and drafting ahead during a lap
	// turned off. Zero values leave the adaptive controller and pre-drafting.
	DraftControls

	// Generation numbers the plans one session forms, from 1. A group's ring
	// closes only once every machine has said it loaded its part of this
	// generation; zero is a plan that does not wait for that.
	Generation int `json:"generation,omitempty"`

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
	// BaselineBandwidth and BaselineSingle are in members.go. BaselinePipeEdge
	// is not naive: it is the planner priced by profiled costs.
	//
	// Empty means the planner decides. Ordering and head placement are left
	// alone: this is the control for the division only, so that the three
	// decisions can be attributed separately.
	Baseline string

	// Drafters are the ways the head could speculate, and the planner picks
	// the one that serves fastest on this fleet (drafting.go). Empty means the
	// session does not speculate. A candidate with no name is the choice not
	// to, so a policy that lists it lets the planner decline a drafter that
	// would not pay; one that does not insists on speculating.
	//
	// A drafter is not free memory. On a model that only just fits it takes
	// room the head would otherwise give to blocks, so the planner has to count
	// it where it lives, or the head is planned full and then asked to load a
	// second model. Counted, the planner may move blocks off the head, or pass
	// over a drafter the fleet has no room for.
	Drafters []Drafter

	// PinDrafting replaces every member's own counts of what speculation was
	// worth (Capability.Drafting) with Drafting, so an experiment fixes what
	// the planner knew, measured step times included; empty Drafting is
	// knowing nothing. Off, each member's own counts price drafting on it.
	PinDrafting bool

	// HoldDrafter keeps the head on the drafter it starts with (Plan.HoldDrafter).
	HoldDrafter bool

	// DraftControls travel to the head in the plan (Plan.DraftControls).
	DraftControls
	Drafting Tallies

	// Residency lets each member keep on its device only the cache its memory
	// has room for, parking the rest and restoring each request ahead of its
	// frame. The planner then reserves one request's cache at full context
	// per block instead of every request's, and gives each member as its
	// budget whatever its memory has left. Off, every request's cache is
	// reserved at full context, as before.
	Residency bool

	// Membership is "auto" to let the planner leave members out of the ring
	// where the session serves faster without them (members.go), and empty
	// or "all" to divide among every member.
	Membership string
}

// room is what one block costs under this policy, with the drafter's footprint
// charged to the head.
func (p Policy) room(spec shard.Model, d Drafter) Room {
	r := RoomOf(spec, p.Context, p.Concurrency)
	r.HeadBytes += d.Bytes
	r.Residency = p.Residency
	return r
}

// candidates is what the planner chooses among: the policy's drafters, or not
// speculating when it names none.
func (p Policy) candidates() []Drafter {
	if len(p.Drafters) == 0 {
		return []Drafter{{}}
	}
	return p.Drafters
}

// BuildPlanWith is BuildPlan with one or more of its decisions constrained.
//
// Under MembershipAuto it also chooses which members hold blocks (members.go);
// otherwise every member does, which is the control and the library's default.
func BuildPlanWith(model string, spec shard.Model, members []Member, policy Policy) (Plan, error) {
	switch {
	case policy.Baseline == BaselineSingle:
		return bestSingle(model, spec, members, policy)
	case policy.Membership == MembershipAuto && !policy.naive() && !policy.PinHead && len(members) > 1:
		return selectMembers(model, spec, members, policy)
	}
	return planAll(model, spec, members, policy)
}

// planAll divides the model among every one of members.
func planAll(model string, spec shard.Model, members []Member, policy Policy) (Plan, error) {
	if len(members) == 0 {
		return Plan{}, errors.New("session: a plan needs at least one member")
	}
	if spec.Blocks < len(members) {
		return Plan{}, fmt.Errorf("session: %d members cannot each hold a block of a %d-block model",
			len(members), spec.Blocks)
	}
	// A policy that names no concurrency is planned for one request (RoomOf),
	// and the plan says so. Left at zero, the runner read it as "use your own
	// default" and admitted four requests into cache reserved for one.
	if policy.Concurrency < 1 {
		policy.Concurrency = 1
	}

	// Edges are priced for the most one step sends down them: a verify round
	// where the session may draft, one position otherwise (linkcost.go).
	ordered := OrderAt(members, policy.CountRelays, stepBytes(spec.Hidden, policy))
	div, err := divide(ordered.Members, spec, policy)
	if err != nil {
		return Plan{}, err
	}
	if !policy.naive() {
		ordered, div = orient(ordered, div, spec, policy)
	}
	head, sizes, drafter := div.head, div.sizes, div.drafter
	// A naive baseline replaces the division. BaselinePipeEdge is not one:
	// it plans with the same ordering and division as the planner, from
	// measured per-block costs instead of derived ones (capacities).
	if policy.naive() {
		head, sizes = 0, baseline(policy.Baseline, ordered.Members, spec.Blocks)
	}
	if policy.PinHead && !policy.naive() {
		// The anchor is index 0, which Order left where the session host was, so
		// pinning is simply declining the rotation.
		//
		// Only the planner's own division is re-divided. A baseline already puts
		// its head at the anchor, and re-dividing it here once replaced the
		// baseline with the planner: "even" came out as [18 6 12], and the
		// comparison it exists for compared the planner with itself.
		head, sizes = 0, mustDivideAt(ordered.Members, spec, policy.room(spec, div.room), sizes, head, policy.profiled())
	}

	// Whatever produced the division — the planner, a baseline, a pin, or the
	// fallbacks that know nothing about memory — it has to fit. Checked here,
	// once, because the alternative is each path remembering to, and the two
	// that exist to be deliberately naive would be the ones to forget.
	room := policy.room(spec, div.room)
	if err := roomFor(ordered.Members, room, head, sizes); err != nil {
		return Plan{}, err
	}

	// What the plan is predicted to serve at the concurrency it reserved for,
	// which membership selection compares plans by.
	predicted := predictedRate(ordered.Members, spec, room, sizes, head, drafter, div.considered, policy.Concurrency, policy.profiled())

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
		Drafter:     drafter.Name,
		Drafting:    div.considered,
		Auditions:   div.auditions,
		Alternates:  div.alternates,
		RoomFor:     div.room.Name,
		HoldDrafter: policy.HoldDrafter,
		// Carried in the plan because the head that applies them need not
		// be the host that was told them.
		DraftControls: policy.DraftControls,
		Tier:          div.tier,
		Context:       plannedContext(spec, policy.Context),
		Residency:     policy.Residency,
		Predicted:     predicted,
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
			KVBudget: room.Budget(m.Capability, i == 0, sizes[i]),
		})
		start += sizes[i]
	}

	return plan, nil
}

// plannedContext is the context a plan reserves cache for, as RoomOf reads
// a policy's: zero or more than the model allows means the model's maximum.
func plannedContext(spec shard.Model, context int) int {
	if context <= 0 || (spec.Context > 0 && context > spec.Context) {
		return spec.Context
	}
	return context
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
	case BaselineBandwidth:
		// Shares proportional to measured memory bandwidth: what a planner
		// that knew each machine's speed but not its overhead, its memory or
		// the head would do.
		return proportionalBy(members, total, func(m Member) float64 { return m.Capability.Bandwidth })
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
//
// It divides within what each machine can hold, as divide does. Without the
// limits a small pinned host was handed 27 blocks and the plan refused ("can
// hold 5") although a division that fitted, [5 31], existed.
func mustDivideAt(members []Member, spec shard.Model, room Room, moved []int, at int, profiled bool) []int {
	caps, priced := capacities(members, spec, room, profiled)
	if priced == len(members) {
		if sizes, ok := Partition(spec.Blocks, caps); ok {
			return sizes
		}
	}
	// Nothing better to say than what the unpinned division produced, rotated
	// back so the block ranges at least stay contiguous from the anchor.
	return rotated(moved, (len(members)-at)%len(members))
}

// divideOption is one drafter candidate as divide priced it: the head and the
// blocks divided around its room, the capacities they were priced with, and
// how it was judged.
type divideOption struct {
	d     Drafter
	head  int
	sizes []int
	caps  []Capacity
	c     Considered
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
func divide(members []Member, spec shard.Model, policy Policy) (division, error) {
	network := RingCost(members) * 1e3 // milliseconds to microseconds
	// What each drafted position adds to a lap on this ring (rateWith).
	perPosition := RingPerPosition(members, spec.Hidden) * 1e3

	var options []divideOption
	var considered []Considered
	var firstErr error
	for i, d := range policy.candidates() {
		head, sizes, caps, tier, err := divideWith(members, spec, policy, d)
		if err != nil {
			firstErr = cmp.Or(firstErr, err)
			considered = append(considered, Considered{Drafter: d.Name, Refused: err.Error()})
			continue
		}
		if caps == nil {
			// Machines that could not price themselves cannot price a drafter
			// either, so there is nothing to choose by: the policy's first
			// candidate stands, as the head stays where the session opened.
			if i == 0 {
				return division{head: head, sizes: sizes, drafter: d, room: d, tier: tier, considered: append(considered, Considered{Drafter: d.Name})}, nil
			}
			continue
		}
		seen := members[head].Capability.Drafting
		if policy.PinDrafting {
			seen = policy.Drafting
		}
		step := draftStep(d, members[head].Capability, seen)
		options = append(options, divideOption{d: d, head: head, sizes: sizes, caps: caps, c: Considered{
			Drafter:  d.Name,
			StepMS:   step / 1e3,
			WindowMS: window(caps, sizes, head, network, policy.Concurrency) / 1e3,
		}})
	}
	if len(options) == 0 {
		return division{considered: considered}, firstErr
	}

	// Measured where every drafter that fits has been measured, and judged on
	// cost alone otherwise: a measured drafter and an unmeasured one cannot be
	// weighed against each other without guessing what the second is worth.
	measured := true
	for _, o := range options {
		if o.d.Speculates() && o.d.Observed == nil {
			measured = false
		}
	}

	best := 0
	if measured {
		rates := make([]float64, len(options))
		for i := range options {
			o := &options[i]
			rates[i], o.c.Depth = rateWith(o.caps, o.sizes, o.head, network, perPosition, o.d, o.c.StepMS*1e3, policy.Concurrency)
			o.c.Rule, o.c.TokensPerSecond = "measured", rates[i]
			if ob := o.d.Observed; ob != nil {
				o.c.Accept, o.c.Hit = ob.Accept, ob.Hit
			}
			if rates[i] > rates[best] {
				best = i
			}
		}
		// The first candidate is the incumbent, and another has to beat it by
		// the margin a head move needs, for the same reason: the cost model
		// cannot tell a few per cent from noise, and a session that changed
		// its drafter on noise could not be told why.
		if rates[best] < rates[0]*(1+HeadMargin) {
			best = 0
		}
	} else {
		// The largest drafter whose step the lap can hide for every request
		// in flight; the first candidate where none can be.
		for i := range options {
			o := &options[i]
			o.c.Rule = "cost"
			if o.d.Speculates() && o.c.StepMS > 0 && o.c.StepMS <= o.c.WindowMS &&
				o.d.StepBytes > options[best].d.StepBytes {
				best = i
			}
		}
	}

	// What sessions measured of a drafter belongs to it and the target
	// whichever rule judged it, so it is carried either way: a head moving
	// between drafters prices each by it.
	for i := range options {
		if ob := options[i].d.Observed; ob != nil {
			options[i].c.Accept, options[i].c.Hit = ob.Accept, ob.Hit
		}
	}
	for _, o := range options {
		considered = append(considered, o.c)
	}
	o := options[best]
	out := division{head: o.head, sizes: o.sizes, drafter: o.d, room: o.d, tier: tierCost, considered: considered}

	if !o.d.Speculates() {
		// Chosen on cost, not speculating is the judgement that no drafter's
		// step can be hidden: nothing is fetched to try.
		if !measured {
			return out, nil
		}
		// Chosen on measurement, the drafter pays best at the load the
		// session reserved for, which is the most it admits; with fewer
		// requests in flight a drafter may pay where none does at the most,
		// and the head can move to it mid-session (Reconsider) if the plan
		// made room for it.
		winners := map[int]bool{}
		for load := 1; load < max(policy.Concurrency, 1); load++ {
			top, topRate := best, 0.0
			for i, c := range options {
				if r, _ := rateWith(c.caps, c.sizes, c.head, network, perPosition, c.d, c.c.StepMS*1e3, load); r > topRate {
					top, topRate = i, r
				}
			}
			if top != best {
				winners[top] = true
			}
		}
		if len(winners) == 0 {
			return out, nil
		}
		return out.roomFor(options, best, network, perPosition, policy, func(i int) bool { return winners[i] }), nil
	}

	// Speculating, the room is made for the largest drafter that fits, as long
	// as dividing the blocks around it costs the chosen drafter no more than
	// HeadMargin; and every drafter that fits that room is held to hand,
	// auditioned before serving where nothing has measured it against this
	// target, and fetched to move to where something has. The plan's choice
	// is made with a network it probed before anything ran, and the head
	// corrects it against the network it measures (Reconsider) only among the
	// drafters it has. Rooms were once made for the chosen drafter alone, and
	// a drafter's own cache, a window per request, decided what was tried:
	// for Qwen3-32B the 0.6B of its own family fitted and was never heard.
	return out.roomFor(options, best, network, perPosition, policy, func(int) bool { return true }), nil
}

// roomFor makes the head's room for the largest drafter among options that
// eligible admits, as long as the blocks divided around it cost the drafter
// at best no more than HeadMargin, and names every other speculating drafter
// that fits it: to audition where it has not been measured, as an alternate
// where it has.
func (out division) roomFor(options []divideOption, best int, network, perPosition float64, policy Policy, eligible func(int) bool) division {
	o := options[best]
	at, _ := rateWith(o.caps, o.sizes, o.head, network, perPosition, o.d, o.c.StepMS*1e3, policy.Concurrency)
	room := best
	for i, r := range options {
		if i == best || !r.d.Speculates() || !eligible(i) || r.d.Bytes <= options[room].d.Bytes {
			continue
		}
		if there, _ := rateWith(r.caps, r.sizes, r.head, network, perPosition, o.d, o.c.StepMS*1e3, policy.Concurrency); there >= at*(1-HeadMargin) {
			room = i
		}
	}
	r := options[room]
	out.head, out.sizes, out.room = r.head, r.sizes, r.d
	for i, c := range options {
		if !c.d.Speculates() || c.d.Bytes > r.d.Bytes || (i != best && !eligible(i)) {
			continue
		}
		switch {
		case c.d.Observed == nil:
			out.auditions = append(out.auditions, c.d.Name)
		case i != best:
			out.alternates = append(out.alternates, c.d.Name)
		}
	}
	slices.Sort(out.alternates)
	return out
}

// division is what divide decided: the head, the blocks each member holds,
// the drafter the head starts with and the drafter its room was made for, the
// candidates as judged, and which drafters to audition or keep as alternates.
type division struct {
	tier          string
	head          int
	sizes         []int
	drafter, room Drafter
	considered    []Considered
	auditions     []string
	alternates    []string
}

// The tiers divide reports in Plan.Tier.
const (
	tierCost    = "cost"
	tierCompute = "compute"
	tierMemory  = "memory"
)

// capacities prices each member under the cost model, within what its memory
// can hold for room, and counts how many could be priced. A member that could
// not be priced keeps its memory limits, which do not depend on being priced.
//
// Profiled prices each member by what it was measured costing (PriceProfiled)
// rather than by what its device says it should (Work.Price): the question
// BaselinePipeEdge asks. The two are never mixed within a ring.
func capacities(members []Member, spec shard.Model, room Room, profiled bool) ([]Capacity, int) {
	work := WorkOf(spec)
	price := work.Price
	if profiled {
		price = PriceProfiled
	}
	caps := make([]Capacity, len(members))
	priced := 0
	for i, m := range members {
		caps[i].MaxBlocks = room.MaxBlocks(m.Capability, false)
		caps[i].MaxHead = room.MaxBlocks(m.Capability, true)
		if c, ok := price(m.Capability); ok {
			caps[i].PerBlock, caps[i].Overhead, caps[i].HeadCost = c.PerBlock, c.Overhead, c.HeadCost
			priced++
		}
	}
	return caps, priced
}

// divideWith places the head and divides the blocks for one drafter candidate.
// It returns the capacities it priced the division with, or nil where the
// machines could not be priced and a cruder tier divided them, and the tier
// that divided them.
func divideWith(members []Member, spec shard.Model, policy Policy, d Drafter) (int, []int, []Capacity, string, error) {
	total := spec.Blocks
	room := policy.room(spec, d)

	caps, priced := capacities(members, spec, room, policy.profiled())
	// A profiled plan missing a profile is refused rather than quietly priced
	// the derived way: a comparison between the two approaches is worthless
	// if one can silently become the other.
	if policy.profiled() && priced != len(members) {
		var missing []string
		for _, m := range members {
			if m.Capability.ProfiledBlockUs <= 0 || m.Capability.ProfiledHeadUs <= 0 {
				missing = append(missing, m.Capability.Name)
			}
		}
		return 0, nil, nil, "", fmt.Errorf(
			"session: a profiled plan needs measured per-block and head costs from every member, and %v gave none: "+
				"run the profiling pass first and pass its figures with --profile-block-us and --profile-head-us",
			missing)
	}
	if priced == len(members) {
		if head, sizes, ok := Ring(total, caps); ok {
			return head, sizes, caps, tierCost, nil
		}
		// Priced every machine and still found nothing. With speeds known and
		// every division tried, the only thing left to refuse for is memory --
		// and refusing is the right answer: the alternative is a plan that loads
		// and then runs out of memory partway through serving.
		if room.Known() {
			return 0, nil, nil, tierCost, notEnoughRoom(members, room, total)
		}
	}

	// Arithmetic throughput, in arbitrary units: only ratios between machines
	// affect a division. There is no head term here — the cost of being the head
	// is a quantity of bytes read, and this tier does not know how many — so the
	// head is left where it was and only the blocks are balanced.
	//
	// Each machine keeps the memory limits it was given above: they are what
	// it can hold, which arithmetic throughput says nothing about. Wiped, this
	// tier divided as if memory were unlimited and the plan was then refused
	// ("given 33, can hold 5") although a division that fitted existed.
	known := 0
	for i, m := range members {
		caps[i].PerBlock, caps[i].Overhead, caps[i].HeadCost = 0, 0, 0
		if m.Capability.Compute > 0 {
			caps[i].PerBlock = 1 / m.Capability.Compute
			known++
		}
	}
	if known == len(members) {
		if sizes, ok := Partition(total, caps); ok {
			return 0, sizes, nil, tierCompute, nil
		}
	}

	// Nothing measured: divide by memory, in proportion to the blocks each
	// machine has room for under this policy, which counts the cache it
	// reserves per block and, for the head, the embedding and the drafter.
	// A block costing the reciprocal of that room, the exact partition fills
	// every machine to the same share of its room and none past it. Divided
	// by raw working set instead, a head holding a large drafter was given
	// as many blocks as a machine without one, and the plan was refused.
	if room.Known() {
		limited := 0
		for i := range members {
			n := limit(i, caps[i])
			if n < 0 {
				return 0, nil, nil, tierMemory, notEnoughRoom(members, room, total)
			}
			if n > 0 {
				caps[i].PerBlock = 1 / float64(n)
				limited++
			}
		}
		if limited == len(members) {
			if sizes, ok := Partition(total, caps); ok {
				return 0, sizes, nil, tierMemory, nil
			}
			return 0, nil, nil, tierMemory, notEnoughRoom(members, room, total)
		}
	}

	// No memory figures either: in proportion to working set, as declared.
	return 0, proportional(members, total), nil, tierMemory, nil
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
		case allowed < 0 && i == head:
			return fmt.Errorf("session: %s cannot hold the embedding and a block, so it cannot be the head",
				nameOf(m, i))
		case allowed < 0:
			return fmt.Errorf("session: %s cannot hold one block at this context", nameOf(m, i))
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
	return proportionalBy(members, total, func(m Member) float64 { return float64(m.Capability.WorkingSet) })
}

// proportionalBy divides total blocks in proportion to weight, every member
// holding at least one.
func proportionalBy(members []Member, total int, weight func(Member) float64) []int {
	var sum float64
	for _, m := range members {
		if w := weight(m); w > 0 {
			sum += w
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
		exact := max(weight(m), 0) / sum * float64(total)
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

	// Refused, when set, is the host turning the member away rather than
	// giving it a part, and says why.
	Refused string `json:"refused,omitempty"`
}

// Mine returns the recipient's assignment.
func (o Offer) Mine() (Assignment, error) {
	if o.Index < 0 || o.Index >= len(o.Plan.Assignments) {
		return Assignment{}, fmt.Errorf("session: offer names assignment %d of %d",
			o.Index, len(o.Plan.Assignments))
	}
	return o.Plan.Assignments[o.Index], nil
}

// DraftControls are the speculation settings an experiment holds fixed where
// the head would otherwise adapt them.
type DraftControls struct {
	// DraftDepth drafts this many tokens every round, where above zero,
	// instead of letting the depth controller choose: the paper's best fixed
	// draft length, swept, is the comparison the controller is held to.
	DraftDepth int `json:"draft_depth,omitempty"`

	// NoPreDraft drafts each round only after its frame returns, where
	// otherwise the head drafts the next round while the frame is away: the
	// serial schedule pre-drafting is measured against.
	NoPreDraft bool `json:"no_predraft,omitempty"`
}

// naive is whether the policy's baseline replaces the planner's division with
// a rule that measures nothing: even, memory or bandwidth.
func (p Policy) naive() bool {
	return p.Baseline != "" && p.Baseline != BaselinePipeEdge && p.Baseline != BaselineSingle
}

// profiled is whether members are priced by what they were measured costing
// (BaselinePipeEdge) rather than by their device probes.
func (p Policy) profiled() bool { return p.Baseline == BaselinePipeEdge }

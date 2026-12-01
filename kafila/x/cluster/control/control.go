// Package control is how a program drives a session runner it started.
//
// The runner is `kafila runner --session --control stdio`. It writes one JSON
// message a line to stdout, and reads one command a line from stdin:
//
//	runner → parent   {"type":"hello",...} then snapshots and events, then exit
//	parent → runner   {"op":"load","model":"qwen3-8b"}, {"op":"wait"}, {"op":"end"}
//
// A snapshot is the whole state of the session as this machine sees it, so a
// parent that missed some never has to replay anything: the latest one is the
// truth. Events are the things worth telling a person about, in order.
//
// stdin closing is an instruction too. It means the parent has gone, and the
// runner ends the session as if it had been told to rather than serving on
// with nobody to answer to. There is no listening socket anywhere in this, so
// nothing but the parent can drive the runner.
package control

import "time"

// Version is the protocol version a runner speaks, reported in its hello.
const Version = 1

// Role is which side of the session this machine joined as.
type Role string

const (
	RoleHost   Role = "host"
	RoleMember Role = "member"
)

// State is where the session is, from this machine's side.
//
// A host goes probing, open, planning, fetching, loading, serving; a member
// goes probing, joining, joined, fetching, loading, serving. Serving may turn
// degraded and back. Every session ends ended or failed.
type State string

const (
	StateProbing  State = "probing"
	StateOpen     State = "open"
	StateJoining  State = "joining"
	StateJoined   State = "joined"
	StatePlanning State = "planning"
	StateFetching State = "fetching"
	StateLoading  State = "loading"
	StateServing  State = "serving"
	StateDegraded State = "degraded"
	StateEnded    State = "ended"
	StateFailed   State = "failed"
)

// Final reports whether a session in this state has finished.
func (s State) Final() bool { return s == StateEnded || s == StateFailed }

// Action is something the parent may ask for. A snapshot lists the ones that
// make sense now, and a command for any other is refused.
type Action string

const (
	// ActionLoad plans the session around a model and starts it. Host only,
	// while open.
	ActionLoad Action = "load"

	// ActionWait keeps a degraded session waiting for its missing members. A
	// host that is waiting starts the session again by itself once enough of
	// them are back.
	ActionWait Action = "wait"

	// ActionSwitch re-forms a degraded session around the machines still
	// there, running the model the command names. Host only.
	ActionSwitch Action = "switch"

	// ActionEnd ends the session. Always available.
	ActionEnd Action = "end"

	// ActionSuggest tells the host which model this member would like, for
	// the host to see while it chooses. Member only, while joined.
	ActionSuggest Action = "suggest"

	// ActionConsider tells the members which model the host is looking at
	// while it chooses, so they can follow along rather than wait on nothing.
	// Host only, while open.
	ActionConsider Action = "consider"

	// ActionLength plans the room again for the conversation length the
	// command names, so every verdict is for that length. Host only, while
	// open.
	ActionLength Action = "length"
)

// ContextTiers are the conversation lengths a group is planned for, in
// tokens: the lengths a host chooses between.
var ContextTiers = []int{4096, 8192, 16384, 32768, 65536, 131072, 262144}

// ErrorCode says why a session failed, in terms a user interface can act on.
type ErrorCode string

const (
	ErrRendezvousUnreachable ErrorCode = "rendezvous_unreachable"
	ErrNoSuchCode            ErrorCode = "no_such_code"
	ErrRefusedStarted        ErrorCode = "refused_started"
	ErrHostGone              ErrorCode = "host_gone"
	ErrMLXUnavailable        ErrorCode = "mlx_unavailable"
	ErrNothingFits           ErrorCode = "nothing_fits"
	ErrFetchFailed           ErrorCode = "fetch_failed"
	ErrLoadFailed            ErrorCode = "load_failed"
	ErrRingFailed            ErrorCode = "ring_failed"
	ErrMemberLost            ErrorCode = "member_lost"

	// ErrInternal is anything else, and is a bug to report rather than a
	// condition to handle.
	ErrInternal ErrorCode = "internal"
)

// Failure is why a session failed.
type Failure struct {
	Code    ErrorCode `json:"code"`
	Message string    `json:"message"`
}

// Hello is the first message a runner writes.
type Hello struct {
	Version int  `json:"version"`
	PID     int  `json:"pid"`
	Role    Role `json:"role"`
}

// Range is a run of a model's blocks, Start inclusive and End exclusive.
type Range struct {
	Start int `json:"start"`
	End   int `json:"end"`
}

// Len is how many blocks the range holds.
func (r Range) Len() int { return r.End - r.Start }

// Member is one machine in the session.
type Member struct {
	PeerID          string `json:"peer_id"`
	Name            string `json:"name"`
	Device          string `json:"device,omitempty"`
	Backend         string `json:"backend,omitempty"`
	WorkingSetBytes int64  `json:"working_set_bytes"`

	// ReachClass is what its network allows: permissive, ordinary,
	// restrictive or unknown.
	ReachClass string `json:"reach_class,omitempty"`

	// Path is how this machine's ring edges travel once they are set up,
	// direct or relayed. Empty until then.
	Path string `json:"path,omitempty"`

	// Blocks is its share of the model, once there is a plan.
	Blocks *Range `json:"blocks,omitempty"`

	Head bool `json:"head,omitempty"`
	Self bool `json:"self,omitempty"`

	// Present is whether it answered the latest roll-call.
	Present bool `json:"present"`

	// Ready is whether it has answered any roll-call yet. A machine that has
	// joined and not yet answered is still joining.
	Ready bool `json:"ready"`

	// Setup is how far it has got with its part while the session starts.
	Setup *Setup `json:"setup,omitempty"`

	// Suggests is the model it would like the host to choose, if any.
	Suggests string `json:"suggests,omitempty"`
}

// SetupStage is where a machine is in getting its part ready.
type SetupStage string

const (
	SetupFetching SetupStage = "fetching"
	SetupLoading  SetupStage = "loading"
	// SetupLoaded is a machine that holds its part and is waiting for the
	// rest of the group before the ring closes.
	SetupLoaded SetupStage = "loaded"
	SetupReady  SetupStage = "ready"
)

// Setup is how far one machine has got with its part of the model.
type Setup struct {
	Stage SetupStage `json:"stage"`

	// Generation is the plan the stage is for (session.Plan.Generation), so
	// a host does not take a machine loaded for one plan as loaded for the
	// next.
	Generation int `json:"generation,omitempty"`

	// Bytes of Want have been downloaded.
	Bytes int64 `json:"bytes,omitempty"`
	Want  int64 `json:"want,omitempty"`
}

// SetupOf is how far a machine has got, from its own snapshot, or nil
// before it has a part to get ready.
func SetupOf(s Snapshot) *Setup {
	switch s.State {
	case StateFetching:
		out := &Setup{Stage: SetupFetching, Generation: s.Generation}
		if s.Fetch != nil {
			out.Bytes, out.Want = s.Fetch.Bytes, s.Fetch.Want
		}
		return out
	case StateLoading:
		if s.Loaded {
			return &Setup{Stage: SetupLoaded, Generation: s.Generation}
		}
		return &Setup{Stage: SetupLoading, Generation: s.Generation}
	case StateServing, StateDegraded:
		return &Setup{Stage: SetupReady}
	}
	return nil
}

// Verdict says whether a room can run a model.
type Verdict string

const (
	// VerdictSplit is a model the room can run divided between its machines.
	VerdictSplit Verdict = "split"

	// VerdictLocal is a model the room can run, which is this machine alone.
	VerdictLocal Verdict = "local"

	// VerdictShort is a model the room is short of memory for.
	VerdictShort Verdict = "short"
)

// Share is one machine's part of a proposed division.
type Share struct {
	PeerID string `json:"peer"`
	Blocks int    `json:"blocks"`
}

// Option is one catalogue model and what this room could do with it.
type Option struct {
	Model   string  `json:"model"`
	Verdict Verdict `json:"verdict"`

	// Bytes is the model's weights.
	Bytes int64 `json:"bytes"`

	// ShortBytes is how much more memory the room would need, where it is
	// short.
	ShortBytes int64 `json:"short_bytes,omitempty"`

	// Split is how the planner would divide it, largest share first as the
	// ring runs, where it fits.
	Split []Share `json:"split,omitempty"`

	// EstTokS is the predicted tokens a second for one request, without
	// drafting. Zero where the machines could not measure themselves.
	EstTokS float64 `json:"est_tok_s,omitempty"`

	// MaxContext is the longest of ContextTiers the machines could run it
	// for, whatever length the verdict is for; zero where none fits.
	MaxContext int `json:"max_context,omitempty"`
}

// Room is what the machines present could run between them.
type Room struct {
	PooledBytes int64    `json:"pooled_bytes"`
	Options     []Option `json:"options"`

	// Context is the conversation length the verdicts are for.
	Context int `json:"context,omitempty"`
}

// Fetch is the progress of this machine's downloads.
type Fetch struct {
	Bytes       int64   `json:"bytes"`
	Want        int64   `json:"want"`
	BytesPerSec float64 `json:"bytes_per_sec"`
}

// StageState is how far one setup stage has got.
type StageState string

const (
	StageRunning StageState = "running"
	StageDone    StageState = "done"
)

// Stage is one step of starting the session on this machine.
type Stage struct {
	Name   string     `json:"name"`
	State  StageState `json:"state"`
	TookMS int64      `json:"took_ms,omitempty"`
}

// Ring says whether the ring is carrying frames.
type Ring string

const (
	RingOK     Ring = "ok"
	RingPaused Ring = "paused"
	RingBroken Ring = "broken"
)

// Health is how the serving ring is doing.
type Health struct {
	Ring        Ring     `json:"ring"`
	Unreachable []string `json:"unreachable,omitempty"`
}

// Snapshot is the whole session as this machine sees it.
type Snapshot struct {
	// Seq increases with every snapshot a runner takes.
	Seq uint64 `json:"seq"`

	Role  Role  `json:"role"`
	State State `json:"state"`

	// Generation is the plan this machine is setting up or serving, and
	// Loaded whether it holds its part of it and waits for the ring to close.
	Generation int  `json:"generation,omitempty"`
	Loaded     bool `json:"loaded,omitempty"`

	// Group is what the host called the session, for people to see.
	Group string `json:"group,omitempty"`

	// Code is what other machines join with. Known to the host once the
	// session is open; a member knows it from the start.
	Code        string `json:"code,omitempty"`
	RVSessionID string `json:"rv_session_id,omitempty"`
	PeerID      string `json:"peer_id,omitempty"`

	// Model is what the session runs, once it is chosen, and LocalModel what
	// this machine holds of it, once fetched.
	Model      string `json:"model,omitempty"`
	LocalModel string `json:"local_model,omitempty"`

	Members []Member `json:"members,omitempty"`
	Room    *Room    `json:"room,omitempty"`
	Fetch   *Fetch   `json:"fetch,omitempty"`
	Stages  []Stage  `json:"stages,omitempty"`

	// ServeAddr is where this machine answers prompts for the session, on
	// loopback, once it is serving.
	ServeAddr string `json:"serve_addr,omitempty"`

	// AllDirect is whether every ring edge found a direct path, so no prompt
	// or activation passes through the rendezvous.
	AllDirect bool `json:"all_direct"`

	Health *Health `json:"health,omitempty"`

	// Waiting is whether the session has been told to wait for its missing
	// members rather than switch.
	Waiting bool `json:"waiting,omitempty"`

	// Suggested is the model this member has suggested to the host.
	Suggested string `json:"suggested,omitempty"`

	// Considering is the model the host is looking at while it chooses, on
	// the host and, from the host's roll-calls, on every member.
	Considering string `json:"considering,omitempty"`

	Actions []Action `json:"actions"`
	Error   *Failure `json:"error,omitempty"`
}

// Allows reports whether the snapshot offers an action.
func (s Snapshot) Allows(a Action) bool {
	for _, have := range s.Actions {
		if have == a {
			return true
		}
	}
	return false
}

// EventKind is what an event is about.
type EventKind string

const (
	EventJoined   EventKind = "joined"
	EventLeft     EventKind = "left"
	EventReturned EventKind = "returned"
	EventRefused  EventKind = "refused"
	EventPlanned  EventKind = "planned"
	EventPath     EventKind = "path"
	EventRejected EventKind = "rejected"
	EventPaused   EventKind = "paused"
	EventResumed  EventKind = "resumed"
	EventSwitched EventKind = "switched"
	EventNotice   EventKind = "notice"
	EventDropped  EventKind = "dropped"
)

// Event is something that happened, worth telling a person.
type Event struct {
	Time    time.Time `json:"time"`
	Kind    EventKind `json:"kind"`
	Message string    `json:"message"`
	PeerID  string    `json:"peer,omitempty"`
}

// Exit is the last message a runner writes.
type Exit struct {
	State State    `json:"state"`
	Error *Failure `json:"error,omitempty"`
}

// MessageType names which field of a Message is set.
type MessageType string

const (
	TypeHello    MessageType = "hello"
	TypeSnapshot MessageType = "snapshot"
	TypeEvent    MessageType = "event"
	TypeExit     MessageType = "exit"
)

// Message is one line from the runner.
type Message struct {
	Type     MessageType `json:"type"`
	Hello    *Hello      `json:"hello,omitempty"`
	Snapshot *Snapshot   `json:"snapshot,omitempty"`
	Event    *Event      `json:"event,omitempty"`
	Exit     *Exit       `json:"exit,omitempty"`
}

// Machine is what `kafila runner --session --describe` prints: this machine,
// as a session would see it, found out in a moment and without measuring
// anything.
type Machine struct {
	Name            string `json:"name"`
	Device          string `json:"device,omitempty"`
	Backend         string `json:"backend,omitempty"`
	GPU             bool   `json:"gpu"`
	WorkingSetBytes int64  `json:"working_set_bytes"`

	// CanHold is whether this machine can hold part of a model. Where it
	// cannot, Problem says which way it falls short, Reason says so in words
	// for the person at it, and Detail is what failed, for a log or a report.
	CanHold bool    `json:"can_hold"`
	Problem Problem `json:"problem,omitempty"`
	Reason  string  `json:"reason,omitempty"`
	Detail  string  `json:"detail,omitempty"`
}

// Problem is why a machine cannot take part in a session.
type Problem string

const (
	// ProblemIntelMac is a Mac without Apple silicon, which MLX does not run
	// on.
	ProblemIntelMac Problem = "intel_mac"

	// ProblemOldMacOS is a Mac too old for the runtime Kafila ships.
	ProblemOldMacOS Problem = "macos_too_old"

	// ProblemNoGPU is a machine with no graphics chip MLX can use: one that
	// computes on its processor alone, or has AMD or Intel graphics.
	ProblemNoGPU Problem = "no_gpu"

	// ProblemGPUFailed is a graphics chip MLX can see and cannot use: too
	// old for its kernels, or with a driver too old for its runtime.
	ProblemGPUFailed Problem = "gpu_failed"

	// ProblemLowMemory is a graphics chip with too little memory to hold a
	// useful part of any model.
	ProblemLowMemory Problem = "low_memory"

	// ProblemRuntime is Kafila's own runtime failing to load, which is a
	// broken install rather than anything about the machine.
	ProblemRuntime Problem = "runtime_missing"
)

// Command is one line from the parent.
type Command struct {
	Op    Action `json:"op"`
	Model string `json:"model,omitempty"`

	// Context is the conversation length to plan a load for, in tokens;
	// zero plans for the length the session was started with.
	Context int `json:"context,omitempty"`
}

package session

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/kafila-research/protocol/reach"
)

// A session record is what turns a session from a demonstration into a
// measurement.
//
// Everything here is per *session* rather than per request, which is why it is
// not a span: it describes who was in the session, what their networks were,
// which edges went direct, and how long the session took to become usable. The
// span stream keeps answering the per-token questions and this does not repeat
// it — where a number exists in both, the trace is the source and this refers to
// it rather than recomputing it, because two derivations of one quantity
// eventually disagree and the disagreement is invisible.
//
// Written by every node, not only the host. Setup is felt per machine — the
// member with the largest assignment on the slowest link decides when the
// session can start (§8.0.2) — and a host-only record would average that away.
// The host's copy is the one with the predictions in it, because the host is
// what does the predicting.

// RecordSchema is bumped when a field changes meaning rather than when one is
// added, so a directory of records collected over months can still be read
// together.
const RecordSchema = 1

// Record is one node's account of one session.
type Record struct {
	Schema  int       `json:"schema"`
	Session string    `json:"session"`
	Model   string    `json:"model"`
	Started time.Time `json:"started"`

	// Node is this machine, and Role is what it was in the ring.
	Node   string `json:"node"`
	PeerID string `json:"peer_id"`
	Role   string `json:"role"`
	Blocks string `json:"blocks,omitempty"`

	// Members is every machine in the session as this node saw it, including
	// what each said about its own network. Recorded per node rather than only
	// on the host so that a disagreement between two nodes' views is visible
	// rather than averaged away.
	Members []MemberFact `json:"members"`

	// Predicted is what the classification said about every pair before any
	// packet was sent. Edges is what actually happened on the edges this node
	// attempted. The gap between them is the number nobody has.
	Predicted []reach.Pair  `json:"predicted,omitempty"`
	Edges     []EdgeOutcome `json:"edges,omitempty"`

	// Setup is how long each stage of becoming usable took, in the order they
	// happened. See Setup for what is and is not included.
	Setup []Stage       `json:"setup"`
	Total time.Duration `json:"setup_total_ns"`

	// Trace names the span stream for this session, where there is one. The
	// token rates live there.
	Trace string `json:"trace,omitempty"`

	// Run is what this node ran as: flags, environment, build and runtime
	// (Manifest). Plan is the whole plan it served, which says what each
	// member was assigned and why: every assignment with its cache budget,
	// the concurrency and context reserved for, the drafter, the ordering
	// and the tier that divided the blocks.
	Run  *Manifest `json:"run,omitempty"`
	Plan *Plan     `json:"plan,omitempty"`
}

// MemberFact is one machine as the session saw it.
type MemberFact struct {
	Name       string `json:"name"`
	PeerID     string `json:"peer_id"`
	Blocks     string `json:"blocks,omitempty"`
	WorkingSet int64  `json:"working_set_bytes,omitempty"`
	GPU        bool   `json:"gpu"`

	// Device and Backend name the hardware and the MLX backend it ran on.
	Device  string `json:"device,omitempty"`
	Backend string `json:"backend,omitempty"`

	// Head says which machine ended up owning the embedding, the output
	// projection and the sampler.
	Head bool `json:"head,omitempty"`

	// What each machine measured about itself, which together with Head is what
	// the plan was decided from.
	//
	// Without these a record describes a division it cannot explain: which
	// machine got the blocks is in Blocks, and why is nowhere. They are also the
	// only way to check the cost model after the fact — the record says what was
	// predicted, and the trace says what happened.
	Bandwidth float64 `json:"bandwidth_gbps,omitempty"`
	Dispatch  float64 `json:"dispatch_us,omitempty"`
	Compute   float64 `json:"compute_gflops,omitempty"`

	// Simulated marks figures that were declared rather than measured, so a
	// directory of records cannot quietly mix the two.
	Simulated bool `json:"simulated,omitempty"`

	// Class is the three-way split the ordering rule counts. Reach is the whole
	// measurement it was derived from, kept because a class is a conclusion and
	// the evidence is what lets it be re-examined later.
	Class string           `json:"class"`
	Reach *reach.Behaviour `json:"reach,omitempty"`

	// Links is what this member measured to each other member before the
	// plan, by peer id: whether the path went direct, and its one-way
	// latency. Empty where the session predicted its edges instead.
	Links map[string]Link `json:"links,omitempty"`
}

// Stage is one step of setup and how long it took.
type Stage struct {
	Name string        `json:"name"`
	Took time.Duration `json:"took_ns"`
}

// Setup times the stages of starting a session.
//
// These are wall-clock on one machine, which is the point: they are what the
// person sitting at it waits through. They are deliberately not compared across
// machines — different clocks — and only the durations are kept, never the
// instants, so nobody can be tempted to.
type Setup struct {
	mu      sync.Mutex
	stages  []Stage
	begun   time.Time
	observe func(name string, took time.Duration, done bool)
}

// Observe has fn told as each stage starts and as it ends, with how long it
// took. A person watching a session start wants to see the stage it is in,
// not only the ones it has finished.
func (s *Setup) Observe(fn func(name string, took time.Duration, done bool)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.observe = fn
}

// NewSetup starts the clock on a session becoming usable.
func NewSetup() *Setup { return &Setup{begun: time.Now()} }

// Stage times one step. The returned function ends it.
//
//	done := setup.Stage("probe")
//	defer done()
func (s *Setup) Stage(name string) func() {
	started := time.Now()
	s.mu.Lock()
	observe := s.observe
	s.mu.Unlock()
	if observe != nil {
		observe(name, 0, false)
	}
	return func() {
		took := time.Since(started)
		s.mu.Lock()
		s.stages = append(s.stages, Stage{Name: name, Took: took})
		observe := s.observe
		s.mu.Unlock()
		if observe != nil {
			observe(name, took, true)
		}
	}
}

// Stages is what has been timed so far, and how long since the clock started.
//
// Total is not the sum of the stages: some overlap, and some of the wait is
// nobody's stage — the host waiting for members to arrive is real time that no
// machine is working through. Reporting both makes the difference visible
// instead of hiding it in an unexplained gap.
func (s *Setup) Stages() ([]Stage, time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Stage, len(s.stages))
	copy(out, s.stages)
	return out, time.Since(s.begun)
}

// Write saves a record, named so that every node's view of one session sorts
// together and no two overwrite each other.
func (r Record) Write(dir string) (string, error) {
	if dir == "" {
		return "", nil // recording is off
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("session: make the record directory: %w", err)
	}

	name := fmt.Sprintf("%s-%s.json", r.Session, r.PeerID)
	path := filepath.Join(dir, name)

	body, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return "", fmt.Errorf("session: encode the record: %w", err)
	}
	if err := os.WriteFile(path, append(body, '\n'), 0o644); err != nil {
		return "", fmt.Errorf("session: write %s: %w", path, err)
	}
	return path, nil
}

// DefaultRecordDir is where records go when nobody says otherwise.
//
// On by default, because the alternative is a flag nobody remembers to pass and
// a session with the one person on a different network that produces nothing.
// Sessions are infrequent and a record is a few kilobytes.
func DefaultRecordDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".kafila", "sessions")
}

// FactsFrom renders the plan's members for the record, including what each
// reported about its own network.
func FactsFrom(plan Plan) []MemberFact {
	blocks := map[int]string{}
	head := map[int]bool{}
	for _, a := range plan.Assignments {
		blocks[a.MemberID] = a.Blocks.String()
		head[a.MemberID] = a.Head
	}

	out := make([]MemberFact, 0, len(plan.Members))
	for _, m := range plan.Members {
		f := MemberFact{
			Name:       m.Capability.Name,
			PeerID:     m.PeerID,
			Blocks:     blocks[m.ID],
			WorkingSet: m.Capability.WorkingSet,
			GPU:        m.Capability.GPU,
			Device:     m.Capability.Device,
			Backend:    m.Capability.Backend,
			Head:       head[m.ID],
			Bandwidth:  m.Capability.Bandwidth,
			Dispatch:   m.Capability.Dispatch,
			Compute:    m.Capability.Compute,
			Simulated:  m.Capability.Simulated,
			Class:      string(reach.ClassUnknown),
			Reach:      m.Capability.Reach,
			Links:      m.Links,
		}
		if m.Capability.Reach != nil {
			f.Class = string(m.Capability.Reach.Classify())
		}
		out = append(out, f)
	}
	return out
}

// PredictionsFrom applies the pairing rule to the plan's members, which is what
// the ordering rule would have counted.
func PredictionsFrom(plan Plan) []reach.Pair {
	classes := map[string]reach.Class{}
	for _, m := range plan.Members {
		c := reach.ClassUnknown
		if m.Capability.Reach != nil {
			c = m.Capability.Reach.Classify()
		}
		classes[m.Capability.Name] = c
	}
	if len(classes) < 2 {
		return nil
	}
	return reach.Predict(classes)
}

package session

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Coordinator is the host side of a session: it accepts joins, decides the
// plan, and serves it back.
//
// It is deliberately small. Membership is fixed at the size the host asked for,
// there is no authentication, and a member that leaves is not replaced. All
// three are R13 and R16 rather than oversights, and the testbed this exists for
// is a LAN with two known machines.
type Coordinator struct {
	model  string
	spec   shard.Model
	want   int
	policy Policy

	mu      sync.Mutex
	members []Member
	plan    *Plan
	ready   chan struct{}

	// advertised is the host's own address as observed on an incoming
	// connection. Asking the operating system which interface to advertise
	// gets it wrong on a machine with several; the address a member actually
	// reached us on is known to work, because it just did.
	advertised string

	srv *http.Server
	ln  net.Listener
}

// NewCoordinator prepares a session for want members in total, the host
// included.
//
// It no longer takes the head's ports. Where the ring closes and where prompts
// are answered are properties of whichever machine the planner makes the head,
// and each machine reports both when it joins — which is the only way either can
// be known before the head has been chosen.
//
// policy is what the plan is built under, as for a session formed through a
// rendezvous: the concurrency and context to reserve cache for, and any
// baseline or pin. A directly-addressed session was once planned with an empty
// policy, reserving cache for one request whatever --concurrency said and
// ignoring --context, --pin-head, --baseline and --count-relays without a word.
func NewCoordinator(model string, spec shard.Model, want int, policy Policy) *Coordinator {
	return &Coordinator{
		model:  model,
		spec:   spec,
		want:   want,
		policy: policy,
		ready:  make(chan struct{}),
	}
}

// Host registers the host itself as member 0 and starts accepting joins.
func (c *Coordinator) Host(listen string, self Capability) error {
	ln, err := net.Listen("tcp", listen)
	if err != nil {
		return fmt.Errorf("session: listen on %s: %w", listen, err)
	}
	c.ln = ln

	c.mu.Lock()
	c.members = append(c.members, Member{ID: 0, Capability: self, Host: "127.0.0.1"})
	c.mu.Unlock()

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/session/join", c.join)
	mux.HandleFunc("GET /v1/session/plan", c.servePlan)
	mux.HandleFunc("GET /v1/session/status", c.status)

	c.srv = &http.Server{Handler: mux}
	go func() {
		if err := c.srv.Serve(ln); err != nil && err != http.ErrServerClosed {
			slog.Error("session coordinator stopped", "error", err)
		}
	}()

	slog.Info("session open", "address", ln.Addr(), "model", c.model,
		"members_wanted", c.want, "blocks", c.spec.Blocks)
	return nil
}

// Addr is where the coordinator accepts joins.
func (c *Coordinator) Addr() string { return c.ln.Addr().String() }

// Close stops accepting.
func (c *Coordinator) Close() error {
	if c.srv == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	return c.srv.Shutdown(ctx)
}

// WaitReady blocks until every member has joined and the plan is built.
func (c *Coordinator) WaitReady(ctx context.Context) (Plan, error) {
	select {
	case <-c.ready:
		c.mu.Lock()
		defer c.mu.Unlock()
		return *c.plan, nil
	case <-ctx.Done():
		c.mu.Lock()
		have := len(c.members)
		c.mu.Unlock()
		return Plan{}, fmt.Errorf("session: gave up with %d of %d members: %w",
			have, c.want, ctx.Err())
	}
}

func (c *Coordinator) join(w http.ResponseWriter, r *http.Request) {
	var cap Capability
	if err := json.NewDecoder(r.Body).Decode(&cap); err != nil {
		http.Error(w, "bad join request", http.StatusBadRequest)
		return
	}
	if cap.Port <= 0 {
		http.Error(w, "a member must say which port it will serve on", http.StatusBadRequest)
		return
	}

	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		http.Error(w, "could not read your address", http.StatusBadRequest)
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.plan != nil {
		http.Error(w, "session already started", http.StatusConflict)
		return
	}
	if len(c.members) >= c.want {
		http.Error(w, "session is full", http.StatusConflict)
		return
	}

	// The address this request arrived on is the one this member can reach us
	// at, which is exactly what the returning frame needs.
	if c.advertised == "" {
		if local, ok := r.Context().Value(http.LocalAddrContextKey).(net.Addr); ok {
			if h, _, err := net.SplitHostPort(local.String()); err == nil {
				c.advertised = h
			}
		}
	}

	m := Member{ID: len(c.members), Capability: cap, Host: host}
	c.members = append(c.members, m)
	slog.Info("member joined", "id", m.ID, "name", cap.Name, "address", m.Addr(),
		"working_set", cap.WorkingSet, "of", c.want)

	if len(c.members) == c.want {
		if err := c.build(); err != nil {
			slog.Error("could not build a plan", "error", err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"member_id": m.ID, "members_wanted": c.want})
}

// build is called with the lock held.
func (c *Coordinator) build() error {
	if c.advertised == "" {
		return fmt.Errorf("session: no member has connected, so the host has no address to advertise")
	}

	// Members reach the host at the address they connected to; the host reaches
	// itself on loopback.
	members := make([]Member, len(c.members))
	copy(members, c.members)
	members[0].Host = c.advertised

	plan, err := BuildPlanWith(c.model, c.spec, members, c.policy)
	if err != nil {
		return err
	}

	c.plan = &plan
	close(c.ready)

	for _, a := range plan.Assignments {
		slog.Info("assigned", "member", a.MemberID, "blocks", a.Blocks,
			"head", a.Head, "tail", a.Tail, "listen", a.Listen, "next", a.Next)
	}
	return nil
}

func (c *Coordinator) servePlan(w http.ResponseWriter, r *http.Request) {
	c.mu.Lock()
	plan := c.plan
	c.mu.Unlock()

	// No plan yet is the normal state while members are still arriving, so it
	// is reported as "nothing here yet" rather than as an error.
	if plan == nil {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(plan)
}

func (c *Coordinator) status(w http.ResponseWriter, r *http.Request) {
	c.mu.Lock()
	defer c.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"model":          c.model,
		"blocks":         c.spec.Blocks,
		"members_joined": len(c.members),
		"members_wanted": c.want,
		"members":        c.members,
		"started":        c.plan != nil,
	})
}

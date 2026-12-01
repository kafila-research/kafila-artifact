package mlxrunner

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

func TestJudge(t *testing.T) {
	plan := session.Plan{
		Members: []session.Member{{ID: 0, PeerID: "host"}, {ID: 1, PeerID: "a"}, {ID: 2, PeerID: "b"}},
		Assignments: []session.Assignment{
			{MemberID: 0, Head: true}, {MemberID: 1}, {MemberID: 2, Tail: true},
		},
	}
	here := &session.Answer{}
	roster := func(calls ...session.Roll) *session.Roster {
		var r session.Roster
		r.Join(rendezvous.Event{PeerID: "a"})
		r.Join(rendezvous.Event{PeerID: "b"})
		for _, c := range calls {
			r.Called(c)
		}
		return &r
	}
	missB := session.Roll{"a": here, "b": nil}
	left := make([]session.Roll, session.MissesToLeave)
	for i := range left {
		left[i] = missB
	}
	busyB := session.Roll{"a": here, "b": {Busy: true}}
	busyMisses := make([]session.Roll, session.BusyMissesToLeave/2)
	for i := range busyMisses {
		busyMisses[i] = missB
	}

	for _, tt := range []struct {
		name        string
		roster      *session.Roster
		selfBroken  bool
		ring        control.Ring
		unreachable []string
	}{
		{"everyone answering", roster(session.Roll{"a": here, "b": here}), false, control.RingOK, nil},
		{"one missed call is not yet anything", roster(missB), false, control.RingOK, nil},
		{"two missed calls pause the ring", roster(missB, missB), false, control.RingPaused, []string{"b"}},
		{"a busy member missing two calls is not yet unreachable", roster(busyB, missB, missB), false, control.RingOK, nil},
		{"a busy member is unreachable after half its patience", roster(append([]session.Roll{busyB}, busyMisses...)...), false, control.RingPaused, []string{"b"}},
		{"a member that left breaks it", roster(left...), false, control.RingBroken, []string{"b"}},
		{"a member whose part failed breaks it", roster(session.Roll{"a": here, "b": {Status: memberBroken}}), false, control.RingBroken, nil},
		{"the host's own part failing breaks it", roster(), true, control.RingBroken, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := judge(plan, "host", tt.roster, tt.selfBroken)
			ring := control.RingOK
			var unreachable []string
			if h != nil {
				ring, unreachable = h.Ring, h.Unreachable
			}
			if ring != tt.ring || !slices.Equal(unreachable, tt.unreachable) {
				t.Fatalf("judged %s %v, want %s %v", ring, unreachable, tt.ring, tt.unreachable)
			}
		})
	}
}

func TestShownStateAndActions(t *testing.T) {
	paused := &control.Health{Ring: control.RingPaused, Unreachable: []string{"b"}}
	for _, tt := range []struct {
		role    control.Role
		phase   control.State
		health  *control.Health
		waiting bool
		state   control.State
		actions []control.Action
	}{
		{control.RoleHost, control.StateOpen, nil, false, control.StateOpen, []control.Action{"load", "length", "consider", "end"}},
		{control.RoleMember, control.StateJoined, paused, false, control.StateJoined, []control.Action{"suggest", "end"}},
		{control.RoleHost, control.StateServing, nil, false, control.StateServing, []control.Action{"end"}},
		{control.RoleHost, control.StateServing, paused, false, control.StateDegraded, []control.Action{"wait", "switch", "end"}},
		{control.RoleHost, control.StateLoading, paused, false, control.StateDegraded, []control.Action{"wait", "switch", "end"}},
		{control.RoleHost, control.StateServing, paused, true, control.StateDegraded, []control.Action{"switch", "end"}},
		{control.RoleMember, control.StateServing, paused, false, control.StateDegraded, []control.Action{"wait", "end"}},
		{control.RoleHost, control.StateEnded, paused, false, control.StateEnded, []control.Action{}},
	} {
		state, actions := shown(tt.role, tt.phase, tt.health, tt.waiting)
		if state != tt.state || !slices.Equal(actions, tt.actions) {
			t.Errorf("%s %s health=%v waiting=%v: shown %s %v, want %s %v",
				tt.role, tt.phase, tt.health, tt.waiting, state, actions, tt.state, tt.actions)
		}
	}
}

// harness is a whole session on an in-process rendezvous, with everything
// real but the serving: each machine's part is a stand-in that serves until
// it is taken down, and records the plans it was handed.
type harness struct {
	t      *testing.T
	srv    *rendezvous.Server
	host   *sessionControl
	code   string
	done   chan error
	cancel context.CancelFunc
}

type participant struct {
	peer   string
	ctl    *sessionControl
	plans  chan session.Plan
	cancel context.CancelFunc
	result chan error
}

// standIn serves by saying so and waiting to be taken down.
func standIn(ctl *sessionControl, plans chan<- session.Plan) servePlan {
	return func(ctx context.Context, plan session.Plan, a session.Assignment) error {
		plans <- plan
		ctl.setPhase(control.StateServing)
		<-ctx.Done()
		return context.Cause(ctx)
	}
}

const pace = 50 * time.Millisecond

func startHost(t *testing.T) *harness {
	t.Helper()
	return startHostServing(t, func(ctl *sessionControl) servePlan {
		return standIn(ctl, make(chan session.Plan, 8))
	})
}

// startHostServing is startHost with the host's part served by serve.
func startHostServing(t *testing.T, serve func(*sessionControl) servePlan) *harness {
	t.Helper()
	srv := testRendezvous(t)
	cap := machineCap("host", 32)
	rv := hostWith(t, srv, cap)
	cap.Identity = rv.Key()

	ctl := newSessionControl(&recorder{}, control.RoleHost)
	// The first roll-call to each member opens its stream within the call's
	// timeout, and the rendezvous waits 150 ms before pairing any stream, to
	// see that the accept it pairs with is still there. 200 ms left too
	// little room for that on CI's Windows runners, where members never
	// answered and so were never ready. A second leaves room, and a member
	// that has gone still misses its three calls well inside eventually's ten
	// seconds.
	l := &lobby{
		rv: rv, cap: cap, ctl: ctl, group: "Family group",
		context: 8192, concurrency: defaultConcurrency, interval: pace, timeout: 20 * pace,
	}
	g := &hostGroup{
		lobby: l,
		planFor: func(model string, joined []rendezvous.Event) (session.Plan, error) {
			m, _ := catalogue.ByName(model)
			return session.Assemble(rv.Session(), model, m.Spec(), cap, joined,
				session.Policy{Concurrency: defaultConcurrency, Context: 8192})
		},
		serve: serve(ctl),
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	h := &harness{t: t, srv: srv, host: ctl, code: rv.Session().Code, done: make(chan error, 1), cancel: cancel}
	go func() {
		model, joined, err := l.run(ctx)
		if err == nil {
			err = g.run(ctx, model, joined)
		}
		h.done <- err
	}()
	return h
}

func (h *harness) join(name string) *participant {
	h.t.Helper()
	m := joinWith(h.t, h.srv, h.code, machineCap(name, 16))
	p := &participant{
		peer:   m.PeerID(),
		ctl:    newSessionControl(&recorder{}, control.RoleMember),
		plans:  make(chan session.Plan, 8),
		result: make(chan error, 1),
	}
	ctx, cancel := context.WithCancel(context.Background())
	h.t.Cleanup(cancel)
	p.cancel = cancel
	g := &memberGroup{rv: m, ctl: p.ctl, silence: 5 * time.Second, serve: standIn(p.ctl, p.plans)}
	go func() { p.result <- g.run(ctx) }()
	return p
}

func (h *harness) command(c control.Command) {
	h.t.Helper()
	eventually(h.t, string(c.Op)+" to be offered", func() bool { return h.host.current().Allows(c.Op) })
	h.host.cmds <- c
}

func stateOf(ctl *sessionControl) control.State { return ctl.current().State }

func planned(t *testing.T, plans <-chan session.Plan, members int) {
	t.Helper()
	select {
	case p := <-plans:
		if len(p.Assignments) != members {
			t.Fatalf("handed a plan for %d machines, want %d", len(p.Assignments), members)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("never handed a plan")
	}
}

// loaded starts a session of the host, a and b, and waits for it to serve.
func (h *harness) loaded() (a, b *participant) {
	h.t.Helper()
	a, b = h.join("a"), h.join("b")
	eventually(h.t, "both to be ready", func() bool {
		n := 0
		for _, m := range h.host.current().Members {
			if m.Ready {
				n++
			}
		}
		return n == 3
	})
	h.command(control.Command{Op: control.ActionLoad, Model: "qwen3-0.6b"})
	planned(h.t, a.plans, 3)
	planned(h.t, b.plans, 3)
	eventually(h.t, "everyone to serve", func() bool {
		return stateOf(h.host) == control.StateServing && stateOf(a.ctl) == control.StateServing &&
			stateOf(b.ctl) == control.StateServing
	})
	return a, b
}

func ringIs(ctl *sessionControl, ring control.Ring, unreachable string) bool {
	s := ctl.current()
	return s.State == control.StateDegraded && s.Health != nil && s.Health.Ring == ring &&
		(unreachable == "" || slices.Contains(s.Health.Unreachable, unreachable))
}

// A machine goes: the ring pauses, then breaks when the machine has plainly
// left, and switching forms it again around the machines still there. A
// machine arriving while the ring serves is turned away.
func TestGroupSwitchesAroundAMachineThatLeft(t *testing.T) {
	h := startHost(t)
	a, b := h.loaded()

	late := joinWith(t, h.srv, h.code, machineCap("late", 16))
	if _, err := session.AwaitOfferContext(context.Background(), late); !errors.Is(err, session.ErrRefused) {
		t.Fatalf("a machine arriving while the ring serves got %v, want to be turned away", err)
	}

	b.cancel()
	eventually(t, "the ring to pause", func() bool { return ringIs(h.host, control.RingPaused, b.peer) })
	eventually(t, "the member to be told", func() bool { return stateOf(a.ctl) == control.StateDegraded })
	eventually(t, "the ring to break", func() bool { return ringIs(h.host, control.RingBroken, b.peer) })

	h.command(control.Command{Op: control.ActionSwitch, Model: "qwen3-0.6b"})
	planned(t, a.plans, 2)
	eventually(t, "the smaller group to serve", func() bool {
		s := h.host.current()
		return s.State == control.StateServing && s.Health == nil && stateOf(a.ctl) == control.StateServing
	})
	if n := len(h.host.current().Members); n != 2 {
		t.Fatalf("the group shows %d machines after switching, want 2", n)
	}

	// Ending the session ends it for the member too, as ended rather than as
	// a host that went missing.
	h.cancel()
	select {
	case err := <-a.result:
		if !errors.Is(err, errHostEnded) {
			t.Fatalf("the member's session ended with %v, want the host ending it", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the member never heard the session end")
	}
}

// Told to wait, a group whose ring broke starts again by itself once enough
// machines are back to run what it was running.
func TestWaitingGroupStartsAgainWhenEnoughAreBack(t *testing.T) {
	h := startHost(t)
	a, b := h.loaded()

	b.cancel()
	eventually(t, "the ring to break", func() bool { return ringIs(h.host, control.RingBroken, b.peer) })
	h.command(control.Command{Op: control.ActionWait})
	eventually(t, "the group to be waiting", func() bool {
		s := h.host.current()
		return s.Waiting && !s.Allows(control.ActionWait) && s.Allows(control.ActionSwitch)
	})

	for range 5 {
		time.Sleep(2 * pace)
		if s := h.host.current(); s.State != control.StateDegraded {
			t.Fatalf("the group started again as %s without the machine it was waiting for", s.State)
		}
	}

	back := h.join("b")
	planned(t, a.plans, 3)
	planned(t, back.plans, 3)
	eventually(t, "the whole group to serve again", func() bool {
		s := h.host.current()
		return s.State == control.StateServing && !s.Waiting && stateOf(back.ctl) == control.StateServing
	})
}

// gated serves as a machine does around the ring's barrier: loads its part,
// taking load to, says so, and waits for the host to let the ring close. It
// records when it got through.
func gated(ctl *sessionControl, plans chan<- session.Plan, load time.Duration, through, loaded chan<- time.Time) servePlan {
	return func(ctx context.Context, plan session.Plan, a session.Assignment) error {
		plans <- plan
		ctl.setPhase(control.StateLoading)
		select {
		case <-time.After(load):
		case <-ctx.Done():
			return context.Cause(ctx)
		}
		if loaded != nil {
			loaded <- time.Now()
		}
		ctl.setLoaded()
		if err := ctl.waitToClose(ctx, plan.Generation); err != nil {
			return err
		}
		through <- time.Now()
		ctl.setPhase(control.StateServing)
		<-ctx.Done()
		return context.Cause(ctx)
	}
}

// No machine looks for its neighbours until every machine has loaded its
// part, however long the slowest takes, and then all of them do: the ring
// waits for a machine still on its way rather than for a clock.
func TestTheRingClosesOnlyOnceEveryMachineHasLoaded(t *testing.T) {
	through := make(chan time.Time, 3)
	slowLoaded := make(chan time.Time, 1)

	// The host loads at once; a soon after; b takes a while.
	h := startHostServing(t, func(ctl *sessionControl) servePlan {
		return gated(ctl, make(chan session.Plan, 8), 0, through, nil)
	})

	join := func(name string, load time.Duration) *participant {
		m := joinWith(t, h.srv, h.code, machineCap(name, 16))
		p := &participant{
			peer: m.PeerID(), ctl: newSessionControl(&recorder{}, control.RoleMember),
			plans: make(chan session.Plan, 8), result: make(chan error, 1),
		}
		ctx, cancel := context.WithCancel(context.Background())
		t.Cleanup(cancel)
		var loaded chan<- time.Time
		if name == "b" {
			loaded = slowLoaded
		}
		serve := gated(p.ctl, p.plans, load, through, loaded)
		g := &memberGroup{rv: m, ctl: p.ctl, silence: 5 * time.Second, serve: serve}
		go func() { p.result <- g.run(ctx) }()
		return p
	}
	a, b := join("a", 50*time.Millisecond), join("b", 2*time.Second)
	eventually(t, "both to be ready", func() bool {
		n := 0
		for _, m := range h.host.current().Members {
			if m.Ready {
				n++
			}
		}
		return n == 3
	})
	h.command(control.Command{Op: control.ActionLoad, Model: "qwen3-0.6b"})
	planned(t, b.plans, 3)

	var times []time.Time
	for range 3 {
		select {
		case at := <-through:
			times = append(times, at)
		case <-time.After(15 * time.Second):
			t.Fatalf("only %d of 3 machines got through the barrier", len(times))
		}
	}
	slow := <-slowLoaded
	for _, at := range times {
		if at.Before(slow) {
			t.Fatalf("a machine looked for its neighbours %s before the slowest had loaded", slow.Sub(at))
		}
	}
	eventually(t, "everyone to serve", func() bool {
		return stateOf(h.host) == control.StateServing && stateOf(a.ctl) == control.StateServing &&
			stateOf(b.ctl) == control.StateServing
	})
}

// While the host chooses, the members see which model it is looking at, so
// they are not left waiting on nothing.
func TestMembersSeeWhatTheHostIsConsidering(t *testing.T) {
	h := startHost(t)
	a := h.join("a")
	eventually(t, "a to be ready", func() bool {
		for _, m := range h.host.current().Members {
			if !m.Self && m.Ready {
				return true
			}
		}
		return false
	})
	h.command(control.Command{Op: control.ActionConsider, Model: "qwen3-1.7b"})
	eventually(t, "the host to show it", func() bool { return h.host.current().Considering == "qwen3-1.7b" })
	eventually(t, "the member to see it", func() bool { return a.ctl.current().Considering == "qwen3-1.7b" })
}

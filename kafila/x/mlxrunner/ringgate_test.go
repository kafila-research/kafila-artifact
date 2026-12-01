package mlxrunner

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

// A machine's ring waits until the host lets its plan close, and no clock
// lets it go sooner; an earlier plan's close does not open a later one.
func TestTheRingWaitsUntilTheHostLetsItClose(t *testing.T) {
	g := newRingGate()
	if err := g.wait(context.Background(), 0); err != nil {
		t.Fatalf("a plan that does not wait waited: %v", err)
	}
	done := make(chan error, 1)
	go func() { done <- g.wait(context.Background(), 2) }()

	g.allow(1)
	select {
	case <-done:
		t.Fatal("the first plan's close let the second close")
	case <-time.After(100 * time.Millisecond):
	}
	g.allow(2)
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the ring stayed closed after the host let it close")
	}

	ctx, cancel := context.WithCancelCause(context.Background())
	go func() { done <- g.wait(ctx, 3) }()
	cancel(errSwitching)
	if err := <-done; err != errSwitching {
		t.Errorf("a wait for a session forming again ended with %v", err)
	}
}

// The host lets the ring close once every machine in the plan, itself too,
// says it holds its part of this plan; not while one is still fetching, has
// gone, or said so of an earlier plan.
func TestTheHostClosesTheRingOnceEveryoneHasLoaded(t *testing.T) {
	plan := session.Plan{Generation: 2}
	for i, peer := range []string{"host", "a", "b"} {
		plan.Members = append(plan.Members, session.Member{ID: i, PeerID: peer})
		plan.Assignments = append(plan.Assignments, session.Assignment{MemberID: i})
	}
	loaded := &control.Setup{Stage: control.SetupLoaded, Generation: 2}
	setup := func(stage control.SetupStage, gen int) *session.Answer {
		raw, _ := json.Marshal(control.Setup{Stage: stage, Generation: gen})
		return &session.Answer{Setup: raw, Busy: true}
	}
	roster := func(a, b *session.Answer) *session.Roster {
		var r session.Roster
		r.Join(rendezvous.Event{PeerID: "a"})
		r.Join(rendezvous.Event{PeerID: "b"})
		r.Called(session.Roll{"a": a, "b": b})
		return &r
	}

	if !everyoneLoaded(plan, "host", loaded, roster(setup(control.SetupLoaded, 2), setup(control.SetupLoaded, 2))) {
		t.Error("everyone loaded, and the ring did not close")
	}
	for name, c := range map[string]struct {
		own  *control.Setup
		a, b *session.Answer
	}{
		"the host still loading":       {&control.Setup{Stage: control.SetupLoading, Generation: 2}, setup(control.SetupLoaded, 2), setup(control.SetupLoaded, 2)},
		"a member still fetching":      {loaded, setup(control.SetupLoaded, 2), setup(control.SetupFetching, 2)},
		"a member not answering":       {loaded, setup(control.SetupLoaded, 2), nil},
		"a member loaded the old plan": {loaded, setup(control.SetupLoaded, 2), setup(control.SetupLoaded, 1)},
		"a member ready for the old":   {loaded, setup(control.SetupLoaded, 2), setup(control.SetupReady, 1)},
	} {
		if everyoneLoaded(plan, "host", c.own, roster(c.a, c.b)) {
			t.Errorf("%s, and the ring closed", name)
		}
	}
}

// A machine says it has loaded only once it holds its part and waits.
func TestAMachineSaysWhenItHasLoaded(t *testing.T) {
	s := control.Snapshot{State: control.StateLoading, Generation: 3}
	if got := control.SetupOf(s); got.Stage != control.SetupLoading || got.Generation != 3 {
		t.Errorf("loading: %+v", got)
	}
	s.Loaded = true
	if got := control.SetupOf(s); got.Stage != control.SetupLoaded || got.Generation != 3 {
		t.Errorf("loaded: %+v", got)
	}
}

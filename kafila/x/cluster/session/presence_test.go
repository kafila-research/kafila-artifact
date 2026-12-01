package session

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// rendezvousFor starts an in-process rendezvous and opens a session on it.
func rendezvousFor(t *testing.T) (*rendezvous.Server, *Relay) {
	t.Helper()
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { srv.Close() })
	host, err := rendezvous.HostWith(srv.Addr(), "", 8, "host", nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { host.Close() })
	return srv, relayFor(t, host)
}

func relayFor(t *testing.T, rv *rendezvous.Session) *Relay {
	t.Helper()
	id, err := NewIdentity()
	if err != nil {
		t.Fatal(err)
	}
	return NewRelay(rv, id)
}

// joinAs joins host's session as name, the host learning its key as a host
// does from the capability it joins with.
func joinAs(t *testing.T, srv *rendezvous.Server, host *Relay, name string) *Relay {
	t.Helper()
	m, err := rendezvous.JoinWith(srv.Addr(), host.Session().Code, name, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	r := relayFor(t, m)
	host.Learn(r.PeerID(), r.Key())
	return r
}

// A member that answers is present and one that does not is not, and the
// member hears what the host wanted it to see.
func TestRollCallFindsWhoIsThere(t *testing.T) {
	srv, host := rendezvousFor(t)
	here := joinAs(t, srv, host, "here")
	gone := joinAs(t, srv, host, "gone") // joined, then stopped answering

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	heard := make(chan RollCall, 1)
	go func() {
		_ = AnswerRollCalls(ctx, here, func(c RollCall) Answer { heard <- c; return Answer{Status: "fine"} })
	}()

	view := json.RawMessage(`{"state":"open"}`)
	got := CallRoll(ctx, host, []string{here.PeerID(), gone.PeerID()},
		RollCall{Seq: 7, View: view}, 500*time.Millisecond)

	if got[here.PeerID()] == nil || got[here.PeerID()].Status != "fine" {
		t.Errorf("the member that answers was heard as %+v", got[here.PeerID()])
	}
	if got[gone.PeerID()] != nil {
		t.Error("the member that never answers was counted present")
	}
	select {
	case c := <-heard:
		if c.Seq != 7 || string(c.View) != string(view) {
			t.Errorf("member heard %+v", c)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the member never heard the roll-call")
	}
}

// Answering stops when the member's context ends, and the host then finds it
// absent.
func TestAnswerRollCallsStopsWithItsContext(t *testing.T) {
	srv, host := rendezvousFor(t)
	m := joinAs(t, srv, host, "m")

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- AnswerRollCalls(ctx, m, func(RollCall) Answer { return Answer{} }) }()

	if CallRoll(context.Background(), host, []string{m.PeerID()}, RollCall{}, 2*time.Second)[m.PeerID()] == nil {
		t.Fatal("the member did not answer while answering")
	}
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("AnswerRollCalls = %v, want nil once its context ends", err)
	}
	if CallRoll(context.Background(), host, []string{m.PeerID()}, RollCall{}, 300*time.Millisecond)[m.PeerID()] != nil {
		t.Fatal("the member answered after it stopped")
	}
}

func TestRosterLeavesAfterRepeatedMisses(t *testing.T) {
	var r Roster
	r.Join(rendezvous.Event{PeerID: "a"})
	r.Join(rendezvous.Event{PeerID: "b"})

	if got := r.Present(); len(got) != 2 {
		t.Fatalf("a member that just joined is present: got %d", len(got))
	}
	if r.Members()[0].Answered {
		t.Fatal("a member that has not answered yet is shown as having answered")
	}
	if c := r.Called(Roll{"a": &Answer{}}); len(c.Ready) != 1 || c.Ready[0] != "a" {
		t.Fatalf("a's first answer made %v ready, want a", c.Ready)
	}

	for miss := 1; miss < MissesToLeave; miss++ {
		c := r.Called(Roll{"a": &Answer{}, "b": nil})
		if len(c.Left) != 0 {
			t.Fatalf("miss %d: %v left too soon", miss, c.Left)
		}
		if missing := len(c.Missing); (miss == 1) != (missing == 1) {
			t.Fatalf("miss %d: missing = %v, want b only on its first miss", miss, c.Missing)
		}
	}
	if c := r.Called(Roll{"a": &Answer{}}); c.Any() {
		t.Fatalf("a call that did not reach b changed %+v", c)
	}
	if got := r.Present(); len(got) != 1 || got[0].PeerID != "a" {
		t.Fatalf("present = %v, want only a", got)
	}
	if ms := r.Members(); !ms[0].Answered || ms[1].Answered {
		t.Fatalf("answered = %v/%v, want a but not b", ms[0].Answered, ms[1].Answered)
	}

	// Missing once is not leaving: b answers again and is back.
	if c := r.Called(Roll{"a": &Answer{}, "b": &Answer{}}); len(c.Returned) != 1 || c.Returned[0] != "b" {
		t.Fatalf("returned = %v, want b", c.Returned)
	}

	for range MissesToLeave {
		r.Called(Roll{"a": &Answer{}, "b": nil})
	}
	if got := r.Calling(); len(got) != 1 || got[0] != "a" {
		t.Fatalf("calling = %v: a member that left is not called again", got)
	}
	if got := r.Members(); len(got) != 1 {
		t.Fatalf("members = %v, want the one that stayed", got)
	}

	// A member that joined after a call went out is not marked absent by it.
	r.Join(rendezvous.Event{PeerID: "c"})
	r.Called(Roll{"a": &Answer{}})
	if got := r.Present(); len(got) != 2 {
		t.Fatalf("present = %v, want a and c", got)
	}
}

// A member the host turns away is told so, and why, rather than waiting for
// an offer that will never come.
func TestRefusedMemberIsToldWhy(t *testing.T) {
	srv, host := rendezvousFor(t)
	late := joinAs(t, srv, host, "late")

	errs := make(chan error, 1)
	go func() {
		_, err := AwaitOfferContext(context.Background(), late)
		errs <- err
	}()
	if err := Refuse(host, late.PeerID(), "the session has started", 5*time.Second); err != nil {
		t.Fatal(err)
	}
	err := <-errs
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "has started") {
		t.Fatalf("err = %v, want ErrRefused with the reason", err)
	}
}

func TestAwaitOfferContextEndsWithItsCause(t *testing.T) {
	srv, host := rendezvousFor(t)
	m := joinAs(t, srv, host, "m")

	gone := errors.New("the host has gone")
	ctx, cancel := context.WithCancelCause(context.Background())
	cancel(gone)
	if _, err := AwaitOfferContext(ctx, m); !errors.Is(err, gone) {
		t.Fatalf("err = %v, want the context's cause", err)
	}
}

func TestEstimateUsesThePlannersPrices(t *testing.T) {
	spec := shard.Model{Blocks: 28, TiedEmbeddings: true, BlockBytes: 100e6, HeadBytes: 300e6}
	ms := members(32<<30, 32<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth = 100 // GB/s: 100e6 bytes is 1000 µs
		ms[i].Capability.Dispatch = 50
	}
	p, err := BuildPlanWith("m", spec, ms, Policy{})
	if err != nil {
		t.Fatal(err)
	}

	got, ok := Estimate(p)
	if !ok {
		t.Fatal("Estimate declined a plan every machine was priced for")
	}
	// One request waits on the whole lap: every block once, the head's extra
	// reads, a dispatch per stage, and the network.
	lapUS := 28*1000.0 + 3000 + 2*50 + p.Ordering.Cost*1e3
	if want := 1e6 / lapUS; math.Abs(got-want) > 1e-9*want {
		t.Fatalf("Estimate = %.4f tok/s, want %.4f", got, want)
	}

	ms[1].Capability.Bandwidth = 0
	p, err = BuildPlanWith("m", spec, ms, Policy{})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := Estimate(p); ok {
		t.Fatal("Estimate priced a plan with a machine that could not measure itself")
	}
}

func TestTheRosterKeepsWhatAMemberSaidOfItsSetup(t *testing.T) {
	var r Roster
	r.Join(rendezvous.Event{PeerID: "a"})
	r.Called(Roll{"a": &Answer{Setup: json.RawMessage(`{"stage":"fetching","bytes":5,"want":10}`)}})
	m, ok := r.Find("a")
	if !ok || string(m.Setup) != `{"stage":"fetching","bytes":5,"want":10}` {
		t.Fatalf("setup = %s, %v", m.Setup, ok)
	}
}

func TestTheRosterNoticesASuggestion(t *testing.T) {
	var r Roster
	r.Join(rendezvous.Event{PeerID: "a"})
	r.Called(Roll{"a": &Answer{}})
	c := r.Called(Roll{"a": &Answer{Suggest: "qwen3-8b"}})
	if len(c.Suggested) != 1 || !c.Any() {
		t.Fatalf("changes = %+v", c)
	}
	if m, _ := r.Find("a"); m.Suggest != "qwen3-8b" {
		t.Fatalf("suggest = %q", m.Suggest)
	}
	if c := r.Called(Roll{"a": &Answer{Suggest: "qwen3-8b"}}); c.Any() {
		t.Fatalf("the same suggestion again changed %+v", c)
	}
}

// A member setting up its part can be too busy to answer for a while, and is
// not taken to have left for missing what a quiet one would have answered;
// once it says it is done, it is held to the usual patience again.
func TestABusyMemberIsGivenLongerToAnswer(t *testing.T) {
	var r Roster
	r.Join(rendezvous.Event{PeerID: "b"})
	r.Called(Roll{"b": &Answer{Busy: true}})
	for miss := 1; miss < BusyMissesToLeave; miss++ {
		if c := r.Called(Roll{"b": nil}); len(c.Left) != 0 {
			t.Fatalf("a busy member left after %d missed calls, want %d", miss, BusyMissesToLeave)
		}
	}
	if c := r.Called(Roll{"b": nil}); len(c.Left) != 1 {
		t.Fatalf("a busy member that stayed silent %d calls has not left", BusyMissesToLeave)
	}

	var q Roster
	q.Join(rendezvous.Event{PeerID: "b"})
	q.Called(Roll{"b": &Answer{Busy: true}})
	q.Called(Roll{"b": &Answer{}}) // done setting up
	for range MissesToLeave {
		q.Called(Roll{"b": nil})
	}
	if got := q.Members(); len(got) != 0 {
		t.Fatalf("a member no longer busy was still waited for after %d misses", MissesToLeave)
	}
}

// memberAnswering answers roll-calls on m by hand, counting the streams the
// host opened, and answering once per stream when once is set, as members did
// before streams were kept.
func memberAnswering(t *testing.T, m *Relay, once bool) *atomic.Int32 {
	t.Helper()
	var streams atomic.Int32
	ln := m.Listen(StreamPresence)
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			streams.Add(1)
			go func() {
				defer conn.Close()
				dec, enc := json.NewDecoder(conn), json.NewEncoder(conn)
				for {
					var c RollCall
					if dec.Decode(&c) != nil {
						return
					}
					if enc.Encode(Answer{PeerID: m.PeerID()}) != nil || once {
						return
					}
				}
			}()
		}
	}()
	return &streams
}

// The host calls a member's roll over one stream, kept between calls: opening
// one per call cost several round trips across the world, and a host in
// Melbourne kept losing members that were there.
func TestRollCallsKeepOneStream(t *testing.T) {
	srv, host := rendezvousFor(t)
	m := joinAs(t, srv, host, "m")
	streams := memberAnswering(t, m, false)

	for i := range 5 {
		if CallRoll(context.Background(), host, []string{m.PeerID()}, RollCall{Seq: uint64(i)}, 2*time.Second)[m.PeerID()] == nil {
			t.Fatalf("call %d went unanswered", i)
		}
	}
	if n := streams.Load(); n != 1 {
		t.Errorf("five calls opened %d streams, want one kept", n)
	}
}

// A member that answers one call per stream and closes it is still heard on
// every call: the host replaces a kept stream that has gone.
func TestAMemberThatClosesEachStreamIsStillHeard(t *testing.T) {
	srv, host := rendezvousFor(t)
	m := joinAs(t, srv, host, "m")
	memberAnswering(t, m, true)

	for i := range 4 {
		if CallRoll(context.Background(), host, []string{m.PeerID()}, RollCall{Seq: uint64(i)}, 2*time.Second)[m.PeerID()] == nil {
			t.Fatalf("call %d to a member that closes each stream went unanswered", i)
		}
	}
}

package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

// testRendezvous starts an in-process rendezvous.
func testRendezvous(t *testing.T) *rendezvous.Server {
	t.Helper()
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { srv.Close() })
	return srv
}

func machineCap(name string, gib int64) session.Capability {
	return session.Capability{Name: name, WorkingSet: gib << 30, GPU: true, Device: "Test GPU", Backend: "metal"}
}

// hostWith opens a session on srv as a machine with capability c, proving
// the key its capability names.
func hostWith(t *testing.T, srv *rendezvous.Server, c session.Capability) *session.Relay {
	t.Helper()
	id := identity(t)
	c.Identity = id.Fingerprint
	blob, _ := json.Marshal(c)
	rv, err := rendezvous.HostWith(srv.Addr(), "", lobbySize, c.Name, blob)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rv.Close() })
	return session.NewRelay(rv, id)
}

// joinWith joins the session with code as a machine with capability c, which
// carries its key to the host as a real join does.
func joinWith(t *testing.T, srv *rendezvous.Server, code string, c session.Capability) *session.Relay {
	t.Helper()
	id := identity(t)
	c.Identity = id.Fingerprint
	blob, _ := json.Marshal(c)
	m, err := rendezvous.JoinWith(srv.Addr(), code, c.Name, blob)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return session.NewRelay(m, id)
}

func identity(t *testing.T) *session.Identity {
	t.Helper()
	id, err := session.NewIdentity()
	if err != nil {
		t.Fatal(err)
	}
	return id
}

// answering keeps a member answering roll-calls for the rest of the test.
func answering(t *testing.T, m *session.Relay) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go func() {
		_ = session.AnswerRollCalls(ctx, m, func(session.RollCall) session.Answer { return session.Answer{} })
	}()
}

// recorder is a parent: it keeps every message a session sends.
type recorder struct {
	mu   sync.Mutex
	msgs []control.Message
}

func (r *recorder) Write(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for line := range strings.SplitSeq(strings.TrimSpace(string(p)), "\n") {
		var m control.Message
		if err := json.Unmarshal([]byte(line), &m); err == nil {
			r.msgs = append(r.msgs, m)
		}
	}
	return len(p), nil
}

func (r *recorder) events(kind control.EventKind) []control.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []control.Event
	for _, m := range r.msgs {
		if m.Event != nil && m.Event.Kind == kind {
			out = append(out, *m.Event)
		}
	}
	return out
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// Three machines join. One has stopped answering by the time the host loads,
// and is left out of the plan rather than handed blocks it will never load.
func TestLobbyLoadsAroundWhoIsPresent(t *testing.T) {
	srv := testRendezvous(t)
	hostCap := machineCap("host", 32)
	rv := hostWith(t, srv, hostCap)

	var parent recorder
	ctl := newSessionControl(&parent, control.RoleHost)
	l := &lobby{rv: rv, cap: hostCap, ctl: ctl, concurrency: defaultConcurrency, timeout: 500 * time.Millisecond}

	type result struct {
		model  string
		joined []rendezvous.Event
		err    error
	}
	done := make(chan result, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		model, joined, err := l.run(ctx)
		done <- result{model, joined, err}
	}()

	a := joinWith(t, srv, rv.Session().Code, machineCap("a", 32))
	b := joinWith(t, srv, rv.Session().Code, machineCap("b", 16))
	gone := joinWith(t, srv, rv.Session().Code, machineCap("gone", 16))
	answering(t, a)
	answering(t, b)

	// The join is told before the lobby is shown again, so it is the lobby
	// that is waited for.
	eventually(t, "three joins", func() bool { return len(parent.events(control.EventJoined)) == 3 })
	eventually(t, "the lobby to show them", func() bool { return len(ctl.current().Members) == 4 })
	snap := ctl.current()
	if snap.State != control.StateOpen || !snap.Allows(control.ActionLoad) {
		t.Fatalf("lobby is %s offering %v, want open offering load", snap.State, snap.Actions)
	}
	if len(snap.Members) != 4 || !snap.Members[0].Self || snap.Room == nil || snap.Room.PooledBytes != 96<<30 {
		t.Fatalf("lobby shows %d members and room %+v", len(snap.Members), snap.Room)
	}

	// Something the room cannot hold is refused, and the lobby stays open.
	ctl.cmds <- control.Command{Op: control.ActionLoad, Model: "llama-3.3-70b"}
	eventually(t, "the load to be refused", func() bool { return len(parent.events(control.EventRejected)) == 1 })

	ctl.cmds <- control.Command{Op: control.ActionLoad, Model: "qwen3-0.6b"}
	var r result
	select {
	case r = <-done:
	case <-time.After(15 * time.Second):
		t.Fatal("the lobby did not load")
	}
	if r.err != nil {
		t.Fatal(r.err)
	}
	var planned []string
	for _, e := range r.joined {
		planned = append(planned, e.PeerID)
	}
	if strings.Join(planned, ",") != a.PeerID()+","+b.PeerID() {
		t.Fatalf("planned around %v, want a and b: %s never answered", planned, gone.PeerID())
	}
}

// A member whose host goes quiet stops waiting, and says why.
func TestMemberNoticesItsHostHasGone(t *testing.T) {
	srv := testRendezvous(t)
	rv := hostWith(t, srv, machineCap("host", 32))
	m := joinWith(t, srv, rv.Session().Code, machineCap("m", 16))

	ctl := newSessionControl(io.Discard, control.RoleMember)
	mg := &memberGroup{rv: m, ctl: ctl, silence: 200 * time.Millisecond}
	err := mg.run(context.Background())
	if codeOf(err) != control.ErrHostGone {
		t.Fatalf("err = %v (%s), want host_gone", err, codeOf(err))
	}
}

// A member hears the lobby on its host's roll-calls, and sees itself in it.
func TestMemberSeesTheLobby(t *testing.T) {
	srv := testRendezvous(t)
	hostCap := machineCap("host", 32)
	rv := hostWith(t, srv, hostCap)
	m := joinWith(t, srv, rv.Session().Code, machineCap("m", 16))

	hostCtl := newSessionControl(io.Discard, control.RoleHost)
	l := &lobby{rv: rv, cap: hostCap, ctl: hostCtl, group: "Family group", concurrency: defaultConcurrency}
	c := machineCap("m", 16)
	c.Identity = m.Key()
	l.join(rendezvous.Event{Kind: "joined", PeerID: m.PeerID(), Label: "m", Capability: mustJSON(t, c)})
	l.resurvey()

	memberCtl := newSessionControl(io.Discard, control.RoleMember)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mg := &memberGroup{rv: m, ctl: memberCtl, silence: time.Minute}
	go func() { _ = mg.run(ctx) }()

	eventually(t, "the member to answer", func() bool {
		return session.CallRoll(ctx, rv, []string{m.PeerID()}, l.rollCall(l.view()), time.Second)[m.PeerID()] != nil
	})
	eventually(t, "the member to show the lobby", func() bool { return len(memberCtl.current().Members) == 2 })

	snap := memberCtl.current()
	if snap.Group != "Family group" {
		t.Errorf("the member sees the group as %q", snap.Group)
	}
	if !snap.Members[0].Ready {
		t.Error("the host is not shown ready")
	}
	if snap.Members[0].Self || !snap.Members[1].Self || snap.Members[1].PeerID != m.PeerID() {
		t.Fatalf("members = %+v, want the member marked as itself", snap.Members)
	}
	if snap.Room == nil || snap.Room.PooledBytes != 48<<30 {
		t.Fatalf("room = %+v", snap.Room)
	}
}

func TestJoinErrorsSayWhatWentWrong(t *testing.T) {
	srv := testRendezvous(t)
	_, err := rendezvous.JoinWith(srv.Addr(), "zzzzzzzz", "m", nil)
	if got := codeOf(joinError(err)); got != control.ErrNoSuchCode {
		t.Errorf("an unknown code is %s, want no_such_code", got)
	}
	_, err = rendezvous.JoinWith("127.0.0.1:1", "zzzzzzzz", "m", nil)
	if got := codeOf(joinError(err)); got != control.ErrRendezvousUnreachable {
		t.Errorf("an unreachable rendezvous is %s, want rendezvous_unreachable", got)
	}
}

// Commands are taken only when the session offers them; end ends the session,
// and so does the parent going away.
func TestReadCommands(t *testing.T) {
	ctl := newSessionControl(io.Discard, control.RoleHost)
	ctl.setPhase(control.StateOpen)

	r, w := io.Pipe()
	ctx, end := context.WithCancelCause(context.Background())
	go ctl.readCommands(r, end)

	_ = control.Send(w, control.Command{Op: control.ActionWait})
	_ = control.Send(w, control.Command{Op: control.ActionLoad, Model: "qwen3-8b"})
	select {
	case cmd := <-ctl.commands():
		if cmd.Op != control.ActionLoad || cmd.Model != "qwen3-8b" {
			t.Fatalf("got %+v, want the load and not the wait", cmd)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the load never arrived")
	}

	_ = control.Send(w, control.Command{Op: control.ActionEnd})
	<-ctx.Done()
	if !errors.Is(context.Cause(ctx), errEnded) {
		t.Fatalf("cause = %v, want errEnded", context.Cause(ctx))
	}
	w.Close()

	ctx, end = context.WithCancelCause(context.Background())
	ctl.readCommands(strings.NewReader(""), end)
	if !errors.Is(context.Cause(ctx), errParentGone) {
		t.Fatalf("cause = %v, want errParentGone once stdin closes", context.Cause(ctx))
	}
}

func TestFinishReportsHowTheSessionEnded(t *testing.T) {
	for _, tt := range []struct {
		err   error
		state control.State
		code  control.ErrorCode
	}{
		{nil, control.StateEnded, ""},
		{errEnded, control.StateEnded, ""},
		{errParentGone, control.StateEnded, ""},
		{coded(control.ErrFetchFailed, errors.New("404")), control.StateFailed, control.ErrFetchFailed},
		{errors.New("surprise"), control.StateFailed, control.ErrInternal},
	} {
		var parent recorder
		ctl := newSessionControl(&parent, control.RoleMember)
		ctl.finish(tt.err)

		last := parent.msgs[len(parent.msgs)-1]
		if last.Exit == nil || last.Exit.State != tt.state {
			t.Errorf("%v: last message %+v, want exit %s", tt.err, last, tt.state)
			continue
		}
		if tt.code != "" && (last.Exit.Error == nil || last.Exit.Error.Code != tt.code) {
			t.Errorf("%v: exit error %+v, want %s", tt.err, last.Exit.Error, tt.code)
		}
	}
}

func TestCodedKeepsTheCodeNearestTheCause(t *testing.T) {
	err := coded(control.ErrLoadFailed, coded(control.ErrFetchFailed, errors.New("404")))
	if codeOf(err) != control.ErrFetchFailed {
		t.Fatalf("code = %s, want the inner fetch_failed", codeOf(err))
	}
	if coded(control.ErrLoadFailed, nil) != nil {
		t.Fatal("coding nil made an error")
	}
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// A host's Settings can ask for a length nothing fits: the room is then shown
// at the longest length something does. A length the host chooses is kept,
// even one nothing fits, and a load plans the group for the length it names.
func TestLobbyPlansForTheLengthChosen(t *testing.T) {
	srv := testRendezvous(t)
	hostCap := machineCap("host", 16)
	rv := hostWith(t, srv, hostCap)

	var parent recorder
	ctl := newSessionControl(&parent, control.RoleHost)
	l := &lobby{rv: rv, cap: hostCap, ctl: ctl, context: 262144, asked: 262144, concurrency: defaultConcurrency}

	done := make(chan error, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		_, _, err := l.run(ctx)
		done <- err
	}()
	eventually(t, "the lobby", func() bool { return ctl.current().Room != nil })
	room := ctl.current().Room
	if room.Context >= 262144 || !anyFits(*room) {
		t.Fatalf("Settings asking for 256k left the room at %d, fitting %v", room.Context, anyFits(*room))
	}
	if !ctl.current().Allows(control.ActionLength) {
		t.Fatalf("an open lobby offers %v, not length", ctl.current().Actions)
	}

	ctl.cmds <- control.Command{Op: control.ActionLength, Context: 262144}
	eventually(t, "the room at 256k", func() bool { return ctl.current().Room.Context == 262144 })
	ctl.cmds <- control.Command{Op: control.ActionLoad, Model: "qwen3-0.6b"}
	eventually(t, "the load to be refused", func() bool { return len(parent.events(control.EventRejected)) == 1 })

	ctl.cmds <- control.Command{Op: control.ActionLoad, Model: "qwen3-0.6b", Context: 8192}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("the lobby did not load")
	}
	if l.context != 8192 || ctl.current().Room.Context != 8192 {
		t.Fatalf("planned for %d, room says %d; want 8192", l.context, ctl.current().Room.Context)
	}
}

// A host whose session keeps only the cache each machine has room for shows
// its room planned that way: a lobby surveyed as though every conversation's
// cache stayed on the device refused models the session would have run.
func TestTheLobbySurveysWithTheHostsResidency(t *testing.T) {
	const length = 40960
	verdicts := func(residency bool) map[string]control.Verdict {
		srv := testRendezvous(t)
		hostCap := machineCap("host", 24)
		rv := hostWith(t, srv, hostCap)
		var parent recorder
		ctl := newSessionControl(&parent, control.RoleHost)
		l := &lobby{rv: rv, cap: hostCap, ctl: ctl, context: length, asked: length, concurrency: defaultConcurrency, residency: residency}
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		go func() { _, _, _ = l.run(ctx) }()
		eventually(t, "the lobby", func() bool { return ctl.current().Room != nil })
		out := map[string]control.Verdict{}
		for _, o := range ctl.current().Room.Options {
			out[o.Model] = o.Verdict
		}
		return out
	}
	without, with := verdicts(false), verdicts(true)
	gained := 0
	for model, v := range with {
		if v != control.VerdictShort && without[model] == control.VerdictShort {
			gained++
		}
	}
	if gained == 0 {
		t.Fatalf("the lobby offers nothing more with residency at %d: %v", length, with)
	}
}

// A machine that answered the last roll-call late is still in the group, and
// the load calls again rather than planning without it: a 32 GB machine
// missing one call left a group 25 GB short of the model it could run.
func TestALoadWaitsForAMachineThatAnsweredLate(t *testing.T) {
	srv := testRendezvous(t)
	hostCap := machineCap("host", 32)
	rv := hostWith(t, srv, hostCap)

	var parent recorder
	ctl := newSessionControl(&parent, control.RoleHost)
	l := &lobby{
		rv: rv, cap: hostCap, ctl: ctl, concurrency: 1, context: 4096, asked: 4096,
		interval: 200 * time.Millisecond, timeout: 300 * time.Millisecond,
	}
	done := make(chan []rendezvous.Event, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		_, joined, err := l.run(ctx)
		if err != nil {
			t.Error(err)
		}
		done <- joined
	}()

	a := joinWith(t, srv, rv.Session().Code, machineCap("a", 32))
	late := joinWith(t, srv, rv.Session().Code, machineCap("late", 32))
	answering(t, a)
	var slow atomic.Bool
	slow.Store(true)
	go func() {
		_ = session.AnswerRollCalls(ctx, late, func(session.RollCall) session.Answer {
			if slow.Load() {
				time.Sleep(time.Second)
			}
			return session.Answer{}
		})
	}()

	eventually(t, "the late machine to be missing", func() bool {
		for _, m := range ctl.current().Members {
			if m.Name == "late" && !m.Present {
				return true
			}
		}
		return false
	})
	// Only all three hold it at this length; the late machine answers the
	// load's calls on time.
	slow.Store(false)
	ctl.cmds <- control.Command{Op: control.ActionLoad, Model: "qwen3-32b"}
	select {
	case joined := <-done:
		if len(joined) != 2 {
			t.Fatalf("planned around %d members, want both", len(joined))
		}
	case <-time.After(15 * time.Second):
		t.Fatalf("the load did not go ahead; rejected: %v", parent.events(control.EventRejected))
	}
}

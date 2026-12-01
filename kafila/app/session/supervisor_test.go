//go:build windows || darwin || linux

package session

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/app/awake"
	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/session/sessiontest"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/x/cluster/control"
)

// TestFakeRunner is not a test: it is the runner the supervisor starts in
// these tests (sessiontest.Main).
func TestFakeRunner(t *testing.T) { sessiontest.Main() }

// modelServer stands in for kafila serve, and keeps what was registered.
type modelServer struct {
	*httptest.Server
	mu    sync.Mutex
	live  map[string]string // alias to base
	calls int
}

func newModelServer(t *testing.T) *modelServer {
	t.Helper()
	m := &modelServer{live: map[string]string{}}
	m.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req remoteRunnerRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		m.mu.Lock()
		defer m.mu.Unlock()
		m.calls++
		switch r.Method {
		case http.MethodPost:
			m.live[req.Name] = req.Base
		case http.MethodDelete:
			delete(m.live, req.Name)
		}
	}))
	t.Cleanup(m.Close)
	return m
}

func (m *modelServer) registered() map[string]string {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := map[string]string{}
	for k, v := range m.live {
		out[k] = v
	}
	return out
}

type fixture struct {
	sup   *Supervisor
	store *store.Store
	model *modelServer
	awake *awake.Holder
	args  string
	notes *notes
}

// notes keeps the notifications a supervisor gave.
type notes struct {
	mu   sync.Mutex
	said []string
}

func (n *notes) notify(title, body string) {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.said = append(n.said, title+": "+body)
}

func (n *notes) all() []string {
	n.mu.Lock()
	defer n.mu.Unlock()
	return slices.Clone(n.said)
}

func newFixture(t *testing.T, behaviour string) *fixture {
	t.Helper()
	dir := t.TempDir()
	args := filepath.Join(dir, "args")
	sessiontest.Setenv(t, behaviour, args, "127.0.0.1:52374")

	layout := paths.Layout{Data: dir, Logs: filepath.Join(dir, "logs")}
	st := &store.Store{DBPath: layout.DB()}
	t.Cleanup(func() { st.Close() })
	holder := awake.NewHolder(func(string) (func(), error) { return func() {}, nil })
	model := newModelServer(t)
	told := &notes{}
	sup := New(Config{
		Notify: told.notify,
		Store:  st, Layout: layout, Runner: os.Args[0], ModelServer: model.URL,
		Rendezvous: "rendezvous.kafila.co:443", Awake: holder,
		ModelsDir:    func() string { return filepath.Join(dir, "models") },
		RunnerPrefix: sessiontest.Prefix,
	})
	t.Cleanup(func() { sup.StopAll(5 * time.Second) })
	return &fixture{sup: sup, store: st, model: model, awake: holder, args: args, notes: told}
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func (f *fixture) state(t *testing.T, id string) store.Session {
	t.Helper()
	sess, err := f.store.Session(id)
	if err != nil {
		t.Fatal(err)
	}
	return *sess
}

// A hosted session runs, is kept as it goes, can be chatted with once it
// serves, and ends when told to, leaving its record behind.
func TestAHostedSessionIsKeptAndChattable(t *testing.T) {
	f := newFixture(t, "serve")
	ctx := context.Background()

	sess, err := f.sup.Host(ctx, "Family group")
	if err != nil {
		t.Fatal(err)
	}
	updates, stop := f.sup.Watch(sess.ID)
	defer stop()
	eventually(t, "the lobby", func() bool { return f.state(t, sess.ID).State == "open" })
	if got := f.state(t, sess.ID); got.Code != "ab3k7xq2" || got.Name != "Family group" || got.Rendezvous != "rendezvous.kafila.co:443" {
		t.Fatalf("session = %+v", got)
	}
	if !f.awake.Held() {
		t.Error("the computer is not kept awake while the session runs")
	}
	if _, err := f.sup.ChatModel(ctx, sess.ID); !errors.Is(err, ErrNotServing) {
		t.Fatalf("chatting before serving: %v", err)
	}

	args, _ := os.ReadFile(f.args)
	for _, want := range []string{"--host", "--group\nFamily group", "--control\nstdio", "--serve\n0", "--context\n8192", "--share\nbalanced", "--drafter\nauto", "--kv-residency"} {
		if !strings.Contains(string(args), want) {
			t.Errorf("the runner was not started with %q:\n%s", want, args)
		}
	}

	if err := f.sup.Command(sess.ID, control.Command{Op: control.ActionWait}); !errors.Is(err, ErrNotOffered) {
		t.Fatalf("a command not offered: %v", err)
	}
	if err := f.sup.Command(sess.ID, control.Command{Op: control.ActionLoad, Model: "qwen3-8b"}); err != nil {
		t.Fatal(err)
	}
	eventually(t, "serving", func() bool { return f.state(t, sess.ID).State == "serving" })

	got := f.state(t, sess.ID)
	if got.Model != "qwen3-8b" || got.ServingAt == nil || len(got.Members) != 2 || got.Snapshot == "" {
		t.Fatalf("serving session = %+v", got)
	}
	alias := aliasFor(sess.ID, "qwen3-8b")
	eventually(t, "the model server to know the session", func() bool {
		return f.model.registered()[alias] == "http://127.0.0.1:52374"
	})
	if model, err := f.sup.ChatModel(ctx, sess.ID); err != nil || model != alias {
		t.Fatalf("ChatModel = %q, %v", model, err)
	}

	var sawSnapshot, sawEvent bool
drain:
	for {
		select {
		case u := <-updates:
			sawSnapshot = sawSnapshot || u.Snapshot != nil
			sawEvent = sawEvent || u.Event != nil
		default:
			break drain
		}
	}
	if !sawSnapshot || !sawEvent {
		t.Errorf("watcher saw snapshots %v, events %v", sawSnapshot, sawEvent)
	}

	if err := f.sup.End(sess.ID); err != nil {
		t.Fatal(err)
	}
	got = f.state(t, sess.ID)
	if got.State != "ended" || got.EndedAt == nil {
		t.Fatalf("after ending: %+v", got)
	}
	if len(f.sup.Live()) != 0 || f.awake.Held() {
		t.Fatalf("live %v, awake %v after ending", f.sup.Live(), f.awake.Held())
	}
	if _, ok := f.model.registered()[alias]; ok {
		t.Fatal("the model server still sends chats to a session that ended")
	}
}

func TestOneSessionAtATime(t *testing.T) {
	f := newFixture(t, "serve")
	first, err := f.sup.Host(context.Background(), "One")
	if err != nil {
		t.Fatal(err)
	}
	_, err = f.sup.Join(context.Background(), "zz3k7xq2")
	var live *LiveError
	if !errors.As(err, &live) || live.ID != first.ID {
		t.Fatalf("a second session: %v", err)
	}
	all, _ := f.store.Sessions()
	if len(all) != 1 {
		t.Fatalf("%d sessions stored, want the one that runs", len(all))
	}
}

func TestARunnerThatDiesFails(t *testing.T) {
	f := newFixture(t, "crash")
	sess, err := f.sup.Host(context.Background(), "Doomed")
	if err != nil {
		t.Fatal(err)
	}
	eventually(t, "the session to fail", func() bool { return f.state(t, sess.ID).State == "failed" })
	got := f.state(t, sess.ID)
	if got.ErrorCode != string(control.ErrInternal) || !strings.Contains(got.Error, "unexpectedly") {
		t.Fatalf("failed session = %+v", got)
	}
	eventually(t, "the session to leave the live set", func() bool { return len(f.sup.Live()) == 0 })
	if f.awake.Held() {
		t.Error("a failed session still keeps the computer awake")
	}
	log, _ := os.ReadFile(filepath.Join(f.sup.cfg.Layout.Session(sess.ID), "session.log"))
	_ = log // the runner's stderr goes here; the fake writes none
}

// A computer that cannot hold part of a model is told why, and nothing is
// started or kept.
func TestAnUnsupportedComputerIsRefused(t *testing.T) {
	f := newFixture(t, "serve")
	f.sup.setMachine(control.Machine{CanHold: false, Problem: control.ProblemNoGPU, Reason: "Kafila needs a Mac with Apple silicon or a computer with an NVIDIA graphics card."})
	_, err := f.sup.Host(context.Background(), "Nope")
	var unsupported *UnsupportedError
	if !errors.As(err, &unsupported) || unsupported.Machine.Problem != control.ProblemNoGPU {
		t.Fatalf("hosting on a computer without a GPU: %v", err)
	}
	if all, _ := f.store.Sessions(); len(all) != 0 {
		t.Fatalf("stored %d sessions for a refusal", len(all))
	}
}

// What the runner makes of this computer is found out once and kept, across
// restarts of the app too.
func TestTheMachineIsFoundOutOnce(t *testing.T) {
	f := newFixture(t, "serve")
	m, err := f.sup.Machine(context.Background(), false)
	if err != nil || !m.CanHold || m.Name != "fake" {
		t.Fatalf("machine = %+v, %v", m, err)
	}
	raw, _ := f.store.MachineProfile()
	if !strings.Contains(raw, `"can_hold":true`) {
		t.Fatalf("stored profile %q", raw)
	}

	cfg := f.sup.cfg
	cfg.RunnerPrefix = []string{"-test.run=^TestNothing$", "--"} // would fail if run
	again := New(cfg)
	if m, err := again.Machine(context.Background(), false); err != nil || !m.CanHold {
		t.Fatalf("a restarted app found %+v, %v, want the stored profile", m, err)
	}
}

func TestStopAllEndsEverySession(t *testing.T) {
	f := newFixture(t, "serve")
	sess, err := f.sup.Host(context.Background(), "Quit")
	if err != nil {
		t.Fatal(err)
	}
	eventually(t, "the lobby", func() bool { return f.state(t, sess.ID).State == "open" })
	f.sup.StopAll(5 * time.Second)
	if got := f.state(t, sess.ID); got.State != "ended" {
		t.Fatalf("after quitting the session is %s", got.State)
	}
}

func TestReconcileInterruptsWhatWasRunning(t *testing.T) {
	f := newFixture(t, "serve")
	sess, _ := f.store.CreateSession(store.Session{Role: "host", State: "serving"})
	if n, err := f.sup.Reconcile(); err != nil || n != 1 {
		t.Fatalf("reconciled %d, %v", n, err)
	}
	if got := f.state(t, sess.ID); got.State != store.SessionInterrupted {
		t.Fatalf("state = %s", got.State)
	}
}

func TestAliasNamesTheSessionAndModel(t *testing.T) {
	got := aliasFor("0199a3b2-7c4d-7e5f-8a9b-0c1d2e3f4a5b", "qwen3-8b")
	if got != "kafila/qwen3-8b:s-2e3f4a5b" {
		t.Fatalf("alias = %q", got)
	}
}

// A group that becomes ready says so once, and not at all when Settings
// asks it not to.
func TestAReadyGroupSaysSo(t *testing.T) {
	for _, want := range []bool{true, false} {
		f := newFixture(t, "serve")
		settings, err := f.store.Settings()
		if err != nil {
			t.Fatal(err)
		}
		settings.NotifyReady = want
		if err := f.store.SetSettings(settings); err != nil {
			t.Fatal(err)
		}
		sess, err := f.sup.Host(context.Background(), "Family group")
		if err != nil {
			t.Fatal(err)
		}
		eventually(t, "the lobby", func() bool { return f.state(t, sess.ID).State == "open" })
		if err := f.sup.Command(sess.ID, control.Command{Op: control.ActionLoad, Model: "qwen3-8b"}); err != nil {
			t.Fatal(err)
		}
		eventually(t, "serving", func() bool { return f.state(t, sess.ID).State == "serving" })
		if want {
			eventually(t, "the notification", func() bool { return len(f.notes.all()) == 1 })
			if got := f.notes.all()[0]; got != "Family group is ready: Qwen3 8B is running. Everyone in the group can chat now." {
				t.Fatalf("said %q", got)
			}
		} else {
			time.Sleep(200 * time.Millisecond)
			if got := f.notes.all(); len(got) != 0 {
				t.Fatalf("told %v with notifications off", got)
			}
		}
	}
}

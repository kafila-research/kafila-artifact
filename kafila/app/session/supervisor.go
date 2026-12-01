//go:build windows || darwin || linux

package session

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/ollama/ollama/app/awake"
	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/telemetry"
	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/control"
)

// The supervisor runs this machine's sessions: one runner process each,
// driven over its stdin and stdout (x/cluster/control), with everything the
// runner reports kept in the store and handed to whoever is watching.

// defaultContext is the longest prompt a session is planned for when Settings
// asks for none. The planner reserves cache for it on every machine, several
// requests over, so a model's full context would leave most groups unable to
// load anything.
const defaultContext = 8192

// endGrace is how long a runner told to end is given before it is stopped.
const endGrace = 10 * time.Second

var (
	// ErrNotLive is a session that is not running on this machine.
	ErrNotLive = errors.New("session: the session is not running")

	// ErrNotOffered is a command the session does not offer at the moment.
	ErrNotOffered = errors.New("session: the session cannot do that now")

	// ErrNotServing is a chat with a session that is not serving.
	ErrNotServing = errors.New("session: the session is not serving")
)

// LiveError is a session refused because this machine already takes part in
// as many as it may.
type LiveError struct{ ID string }

func (e *LiveError) Error() string {
	return fmt.Sprintf("session: this computer is already in a session (%s)", e.ID)
}

// UnsupportedError is a session refused because this machine cannot hold part
// of a model.
type UnsupportedError struct{ Machine control.Machine }

func (e *UnsupportedError) Error() string { return "session: " + e.Machine.Reason }

// Config is what a supervisor needs.
type Config struct {
	Store  *store.Store
	Layout paths.Layout

	// Runner is the kafila binary sessions run, and RunnerPrefix any
	// arguments that go before the runner's own, for a runner reached
	// through something else.
	Runner       string
	RunnerPrefix []string

	// ModelServer is where the model server answers, as
	// http://127.0.0.1:11535.
	ModelServer string

	// Rendezvous is where sessions meet when Settings names nowhere else.
	Rendezvous string

	// ModelsDir is where the runner keeps what it fetches.
	ModelsDir func() string

	// Awake keeps the computer awake while a session runs, if Settings says
	// to. Nil does not.
	Awake *awake.Holder

	// MaxLive is how many sessions this machine may take part in at once.
	// Zero is one, which is all there is until people have accounts.
	MaxLive int

	// Notify tells the person something with the system's notifications,
	// such as that a group is ready. Nil tells nobody.
	Notify func(title, body string)
}

// Supervisor runs sessions.
type Supervisor struct {
	cfg       Config
	bus       *bus
	registrar *registrar

	mu      sync.Mutex
	live    map[string]*run
	machine *control.Machine
}

// run is one runner process and what it has reported.
type run struct {
	id      string
	cmd     *exec.Cmd
	release func()
	done    chan struct{}

	stdinMu sync.Mutex
	stdin   io.WriteCloser

	mu      sync.Mutex
	snap    control.Snapshot
	events  []control.Event
	exit    *control.Exit
	members string // the members last stored, to store only changes
	alias   string // the alias registered for the session, if serving
	served  bool
}

// maxEvents is how many recent events a running session keeps for someone
// who starts watching late.
const maxEvents = 200

// New is a supervisor with nothing running.
func New(cfg Config) *Supervisor {
	return &Supervisor{
		cfg:       cfg,
		bus:       newBus(),
		registrar: &registrar{base: cfg.ModelServer, client: &http.Client{}},
		live:      map[string]*run{},
	}
}

// Reconcile marks the sessions that were running when the app last stopped
// as interrupted, and reports how many there were.
func (s *Supervisor) Reconcile() (int, error) {
	return s.cfg.Store.InterruptUnfinished()
}

// Machine is what this computer can do in a session, found out once and kept;
// refresh finds out again.
func (s *Supervisor) Machine(ctx context.Context, refresh bool) (control.Machine, error) {
	s.mu.Lock()
	cached := s.machine
	s.mu.Unlock()
	if cached != nil && !refresh {
		return *cached, nil
	}
	if !refresh {
		if raw, err := s.cfg.Store.MachineProfile(); err == nil && raw != "" {
			var m control.Machine
			if json.Unmarshal([]byte(raw), &m) == nil {
				s.setMachine(m)
				return m, nil
			}
		}
	}

	settings, _ := s.cfg.Store.Settings()
	cmd := s.command("runner", "--session", "--describe", "--name", cmp.Or(settings.DeviceName, DeviceName()))
	m, err := describe(ctx, cmd)
	if err != nil {
		return control.Machine{}, err
	}
	if raw, err := json.Marshal(m); err == nil {
		if err := s.cfg.Store.SetMachineProfile(string(raw)); err != nil {
			slog.Warn("could not keep what was found out about this machine", "error", err)
		}
	}
	s.setMachine(m)
	return m, nil
}

func (s *Supervisor) setMachine(m control.Machine) {
	telemetry.Annotate("kafila.device", m.Device)
	telemetry.Annotate("kafila.backend", m.Backend)
	slog.Info("machine", "device", m.Device, "backend", m.Backend, "gpu", m.GPU,
		"working_set_bytes", m.WorkingSetBytes, "can_hold", m.CanHold, "problem", m.Problem)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.machine = &m
}

// Host opens a session called name, which others join with its code.
//
// The host plans the session, and is told to choose a drafter as it does:
// speculating, or not, with whichever catalogue model pays on the machines
// that joined (the planner's own choice, auditioned where it has nothing
// measured). Without it every group decoded one token a lap.
//
// It also keeps on each machine's device only the cache that machine has room
// for, parking the rest until its turn on the ring comes round. Without it
// every machine reserved the cache of every conversation at full length, which
// kept drafters and larger models off groups that could run them.
func (s *Supervisor) Host(ctx context.Context, name string) (store.Session, error) {
	return s.start(ctx, store.Session{Role: string(control.RoleHost), Name: name}, "--host", "--group", name, "--drafter", "auto", "--kv-residency")
}

// Join joins the session with code, which must already be a code
// (NormalizeCode).
func (s *Supervisor) Join(ctx context.Context, code string) (store.Session, error) {
	return s.start(ctx, store.Session{Role: string(control.RoleMember), Code: code}, "--code", code)
}

func (s *Supervisor) start(ctx context.Context, sess store.Session, roleArgs ...string) (store.Session, error) {
	machine, err := s.Machine(ctx, false)
	if err != nil {
		return store.Session{}, err
	}
	if !machine.CanHold {
		return store.Session{}, &UnsupportedError{Machine: machine}
	}

	settings, err := s.cfg.Store.Settings()
	if err != nil {
		return store.Session{}, err
	}
	sess.State = string(control.StateProbing)
	sess.Rendezvous = cmp.Or(settings.Rendezvous, s.cfg.Rendezvous)

	// Checked and claimed under one lock, so that two requests at once
	// cannot both be the one session allowed.
	s.mu.Lock()
	if live := s.liveIDsLocked(); len(live) >= max(s.cfg.MaxLive, 1) {
		s.mu.Unlock()
		return store.Session{}, &LiveError{ID: live[0]}
	}
	sess, err = s.cfg.Store.CreateSession(sess)
	if err != nil {
		s.mu.Unlock()
		return store.Session{}, err
	}
	r := &run{id: sess.ID, done: make(chan struct{})}
	s.live[sess.ID] = r
	s.mu.Unlock()

	args := append([]string{
		"runner", "--session", "--control", "stdio",
		"--rendezvous", sess.Rendezvous,
		"--serve", "0",
		"--context", strconv.Itoa(cmp.Or(settings.ContextLength, defaultContext)),
		"--share", cmp.Or(settings.ShareLevel, "balanced"),
		"--name", cmp.Or(settings.DeviceName, DeviceName()),
		"--record", filepath.Join(s.cfg.Layout.Session(sess.ID), "records"),
	}, roleArgs...)

	if err := s.launch(r, args); err != nil {
		s.mu.Lock()
		delete(s.live, sess.ID)
		s.mu.Unlock()
		failed, _ := s.cfg.Store.UpdateSession(sess.ID, func(x *store.Session) {
			x.State, x.ErrorCode, x.Error = string(control.StateFailed), string(control.ErrInternal), err.Error()
			now := time.Now()
			x.EndedAt = &now
		})
		return failed, err
	}
	if settings.KeepAwake && s.cfg.Awake != nil {
		r.release = s.cfg.Awake.Hold("A Kafila group is using this computer")
	}
	return sess, nil
}

// launch starts r's runner with args and begins reading what it reports.
func (s *Supervisor) launch(r *run, args []string) error {
	dir := s.cfg.Layout.Session(r.id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	logFile, err := os.OpenFile(filepath.Join(dir, "session.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}

	cmd := s.command(args...)
	cmd.Stderr = logFile
	stdin, err := cmd.StdinPipe()
	if err != nil {
		logFile.Close()
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		logFile.Close()
		return err
	}
	if err := cmd.Start(); err != nil {
		logFile.Close()
		return fmt.Errorf("start the session's runner: %w", err)
	}
	r.cmd, r.stdin = cmd, stdin
	slog.Info("session started", "session", r.id, "pid", cmd.Process.Pid)

	read := make(chan struct{})
	go func() {
		defer close(read)
		err := control.Read(stdout, func(m control.Message) error {
			s.handle(r, m)
			return nil
		})
		if err != nil {
			slog.Warn("could not read the session's runner", "session", r.id, "error", err)
		}
	}()
	go func() {
		<-read
		waitErr := cmd.Wait()
		logFile.Close()
		s.finished(r, waitErr)
	}()
	return nil
}

// command is the runner, with args, in the environment it needs.
func (s *Supervisor) command(args ...string) *exec.Cmd {
	cmd := exec.Command(s.cfg.Runner, append(slices.Clone(s.cfg.RunnerPrefix), args...)...)
	env := ml.RunnerEnv(os.Environ(), ml.LibOllamaPathFor(s.cfg.Runner))
	if s.cfg.ModelsDir != nil {
		env = append(env, "OLLAMA_MODELS="+s.cfg.ModelsDir())
	}
	// The runner reports where the app does, under the same install.
	env = append(env, telemetry.Env()...)
	cmd.Env = env
	hideWindow(cmd)
	return cmd
}

// handle keeps what the runner reported and hands it on.
func (s *Supervisor) handle(r *run, m control.Message) {
	switch {
	case m.Snapshot != nil:
		s.snapshot(r, *m.Snapshot)
	case m.Event != nil:
		r.mu.Lock()
		r.events = append(r.events, *m.Event)
		if len(r.events) > maxEvents {
			r.events = r.events[len(r.events)-maxEvents:]
		}
		r.mu.Unlock()
		s.bus.publish(Update{SessionID: r.id, Event: m.Event})
	case m.Exit != nil:
		r.mu.Lock()
		r.exit = m.Exit
		r.mu.Unlock()
	}
}

func (s *Supervisor) snapshot(r *run, snap control.Snapshot) {
	raw, _ := json.Marshal(snap)
	members := memberRecords(snap.Members)
	membersKey, _ := json.Marshal(members)

	r.mu.Lock()
	membersChanged := string(membersKey) != r.members
	r.members = string(membersKey)
	firstServing := snap.State == control.StateServing && !r.served
	if firstServing {
		r.served = true
	}
	r.mu.Unlock()

	_, err := s.cfg.Store.UpdateSession(r.id, func(x *store.Session) {
		x.State, x.Snapshot = string(snap.State), string(raw)
		x.Code, x.RVSessionID, x.PeerID = cmp.Or(snap.Code, x.Code), snap.RVSessionID, snap.PeerID
		x.Name, x.Model = cmp.Or(snap.Group, x.Name), cmp.Or(snap.Model, x.Model)
		if firstServing {
			now := time.Now()
			x.ServingAt = &now
		}
		if snap.Error != nil {
			x.ErrorCode, x.Error = string(snap.Error.Code), snap.Error.Message
		}
	})
	if err != nil {
		slog.Warn("could not keep the session's state", "session", r.id, "error", err)
	}
	if membersChanged {
		if err := s.cfg.Store.SetSessionMembers(r.id, members); err != nil {
			slog.Warn("could not keep who is in the session", "session", r.id, "error", err)
		}
	}
	// Kept before it is shown: a reader that saw the group open in the live
	// snapshot, then read the kept session for its code, found the row still
	// probing with none.
	r.mu.Lock()
	r.snap = snap
	r.mu.Unlock()
	if snap.State == control.StateServing && snap.ServeAddr != "" && snap.Model != "" {
		go s.ensureAlias(context.Background(), r)
	}
	if firstServing {
		s.notifyReady(snap)
	}
	s.bus.publish(Update{SessionID: r.id, Snapshot: &snap})
}

// notifyReady says a group is ready to chat in, if Settings asks for that:
// getting ready can take long enough that people go and do something else.
func (s *Supervisor) notifyReady(snap control.Snapshot) {
	if s.cfg.Notify == nil {
		return
	}
	settings, err := s.cfg.Store.Settings()
	if err != nil || !settings.NotifyReady {
		return
	}
	model := snap.Model
	if m, ok := catalogue.ByName(model); ok && m.Title != "" {
		model = m.Title
	}
	group := cmp.Or(snap.Group, "Your group")
	go s.cfg.Notify(group+" is ready", model+" is running. Everyone in the group can chat now.")
}

// memberRecords is the snapshot's members as the store keeps them.
func memberRecords(members []control.Member) []store.SessionMember {
	out := make([]store.SessionMember, 0, len(members))
	for _, m := range members {
		rec := store.SessionMember{
			PeerID: m.PeerID, Name: m.Name, Device: m.Device, Backend: m.Backend,
			WorkingSetBytes: m.WorkingSetBytes, Head: m.Head, Self: m.Self,
		}
		if m.Blocks != nil {
			start, end := m.Blocks.Start, m.Blocks.End
			rec.BlocksStart, rec.BlocksEnd = &start, &end
		}
		out = append(out, rec)
	}
	return out
}

// ensureAlias registers the session with the model server under the alias
// for the model it serves now, and returns it. A session that has switched
// model loses the alias for the old one.
func (s *Supervisor) ensureAlias(ctx context.Context, r *run) (string, error) {
	r.mu.Lock()
	snap, old := r.snap, r.alias
	r.mu.Unlock()
	if snap.State != control.StateServing || snap.ServeAddr == "" {
		return "", ErrNotServing
	}
	alias := aliasFor(r.id, snap.Model)
	if err := s.registrar.register(ctx, alias, snap.Model, snap.ServeAddr); err != nil {
		return "", err
	}
	r.mu.Lock()
	r.alias = alias
	r.mu.Unlock()
	if old != "" && old != alias {
		_ = s.registrar.deregister(ctx, old)
	}
	return alias, nil
}

// ChatModel is the model the model server knows a serving session by,
// registered again first: the model server may have restarted since.
func (s *Supervisor) ChatModel(ctx context.Context, id string) (string, error) {
	r, ok := s.running(id)
	if !ok {
		return "", ErrNotLive
	}
	return s.ensureAlias(ctx, r)
}

// finished records how a runner ended. One that exited without saying how
// failed.
func (s *Supervisor) finished(r *run, waitErr error) {
	r.mu.Lock()
	exit, alias := r.exit, r.alias
	r.mu.Unlock()
	if exit == nil {
		msg := "The session stopped unexpectedly."
		if waitErr != nil {
			msg = fmt.Sprintf("The session stopped unexpectedly (%v).", waitErr)
		}
		exit = &control.Exit{State: control.StateFailed, Error: &control.Failure{Code: control.ErrInternal, Message: msg}}
	}

	ended, err := s.cfg.Store.UpdateSession(r.id, func(x *store.Session) {
		now := time.Now()
		x.State, x.EndedAt = string(exit.State), &now
		if exit.Error != nil {
			x.ErrorCode, x.Error = string(exit.Error.Code), exit.Error.Message
		}
	})
	if err != nil {
		slog.Warn("could not keep how the session ended", "session", r.id, "error", err)
	}
	if alias != "" {
		if err := s.registrar.deregister(context.Background(), alias); err != nil {
			slog.Debug("could not take the session out of the model server", "session", r.id, "error", err)
		}
	}
	if r.release != nil {
		r.release()
	}

	s.mu.Lock()
	delete(s.live, r.id)
	s.mu.Unlock()
	slog.Info("session ended", "session", r.id, "state", exit.State)
	if rec, err := s.cfg.Store.Session(r.id); err == nil {
		ended = *rec
	}
	s.bus.publish(Update{SessionID: r.id, Ended: &ended})
	close(r.done)
}

// Command asks a running session to do something it offers.
func (s *Supervisor) Command(id string, cmd control.Command) error {
	r, ok := s.running(id)
	if !ok {
		return ErrNotLive
	}
	r.mu.Lock()
	allowed := r.snap.Allows(cmd.Op)
	r.mu.Unlock()
	if !allowed {
		return ErrNotOffered
	}
	r.stdinMu.Lock()
	defer r.stdinMu.Unlock()
	return control.Send(r.stdin, cmd)
}

// End ends a running session and waits for it to finish.
func (s *Supervisor) End(id string) error {
	r, ok := s.running(id)
	if !ok {
		return ErrNotLive
	}
	s.stop(r, endGrace)
	return nil
}

// StopAll ends every running session, giving each grace to end properly
// before it is stopped.
func (s *Supervisor) StopAll(grace time.Duration) {
	s.mu.Lock()
	runs := make([]*run, 0, len(s.live))
	for _, r := range s.live {
		runs = append(runs, r)
	}
	s.mu.Unlock()

	var wg sync.WaitGroup
	for _, r := range runs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s.stop(r, grace)
		}()
	}
	wg.Wait()
}

// stop ends r: told to end, and then, since a runner whose stdin closes
// ends by itself, by closing it, and then by force.
func (s *Supervisor) stop(r *run, grace time.Duration) {
	r.stdinMu.Lock()
	if r.stdin != nil {
		_ = control.Send(r.stdin, control.Command{Op: control.ActionEnd})
		_ = r.stdin.Close()
	}
	r.stdinMu.Unlock()
	select {
	case <-r.done:
		return
	case <-time.After(grace):
	}
	if r.cmd != nil && r.cmd.Process != nil {
		slog.Warn("the session did not end in time; stopping it", "session", r.id)
		_ = r.cmd.Process.Kill()
	}
	<-r.done
}

// Live is the sessions running on this machine.
func (s *Supervisor) Live() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.liveIDsLocked()
}

func (s *Supervisor) liveIDsLocked() []string {
	ids := make([]string, 0, len(s.live))
	for id := range s.live {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}

func (s *Supervisor) running(id string) (*run, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.live[id]
	return r, ok
}

// Snapshot is a running session's latest snapshot and recent events.
func (s *Supervisor) Snapshot(id string) (control.Snapshot, []control.Event, bool) {
	r, ok := s.running(id)
	if !ok {
		return control.Snapshot{}, nil, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.snap, slices.Clone(r.events), true
}

// Watch is a session's updates until cancel is called.
func (s *Supervisor) Watch(id string) (<-chan Update, func()) {
	return s.bus.subscribe(id)
}

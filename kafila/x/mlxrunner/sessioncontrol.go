package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

// sessionControl is what a session reports to the program that started it,
// and the commands it takes from that program (x/cluster/control).
//
// Every method is safe on a nil *sessionControl. That is a session run from a
// terminal: the flows report as they go, and a session with nobody to report
// to simply does not.
type sessionControl struct {
	out  *control.Writer
	cmds chan control.Command

	mu      sync.Mutex
	snap    control.Snapshot
	phase   control.State
	health  *control.Health
	waiting bool
	fetches map[string]catalogue.Progress
	fetched time.Time
	closers []io.Closer

	// gate holds this machine's ring closed until the host lets it close.
	gate *ringGate
}

var (
	// errEnded is a session ended because it was asked to be.
	errEnded = errors.New("the session was ended")

	// errParentGone is a session ended because the program driving it closed
	// its end of stdin, which is what a parent that has died does.
	errParentGone = errors.New("the program that started this session has gone")
)

func newSessionControl(w io.Writer, role control.Role) *sessionControl {
	c := &sessionControl{
		out:     control.NewWriter(w, control.Hello{Version: control.Version, PID: os.Getpid(), Role: role}),
		cmds:    make(chan control.Command, 1),
		fetches: map[string]catalogue.Progress{},
		gate:    newRingGate(),
	}
	c.snap = control.Snapshot{Role: role}
	c.phase = control.StateProbing
	c.publishLocked()
	return c
}

// update changes the snapshot and sends it.
func (c *sessionControl) update(fn func(*control.Snapshot)) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	fn(&c.snap)
	c.publishLocked()
}

func (c *sessionControl) publishLocked() {
	c.snap.Seq++
	c.snap.State, c.snap.Actions = shown(c.snap.Role, c.phase, c.health, c.waiting)
	c.snap.Health, c.snap.Waiting = c.health, c.waiting && c.snap.State == control.StateDegraded
	s := c.snap
	// The Writer keeps what it is handed until it is sent, while this
	// snapshot goes on changing: it gets copies of everything that can.
	s.Members = slices.Clone(s.Members)
	s.Stages = slices.Clone(s.Stages)
	s.Actions = slices.Clone(s.Actions)
	c.out.Snapshot(s)
}

// setPhase moves the session on. What it shows may still be degraded, which
// is the ring's health and not a step the session has reached.
func (c *sessionControl) setPhase(p control.State) {
	c.update(func(s *control.Snapshot) {
		c.phase = p
		if p == control.StateFetching {
			s.Loaded = false
		}
	})
}

// setLoaded says this machine holds its part and is waiting for the ring to
// close, which its roll-call answers tell the host.
func (c *sessionControl) setLoaded() {
	c.update(func(s *control.Snapshot) { s.Loaded = true })
}

// waitToClose returns once the host lets plan generation's ring close.
func (c *sessionControl) waitToClose(ctx context.Context, generation int) error {
	if c == nil {
		return nil
	}
	return c.gate.wait(ctx, generation)
}

// allowClose lets this machine's ring close, for generations up to
// generation.
func (c *sessionControl) allowClose(generation int) {
	if c == nil || generation <= 0 {
		return
	}
	c.gate.allow(generation)
}

// setHealth says how the ring is doing: nil, or a ring that is ok, is well.
func (c *sessionControl) setHealth(h *control.Health) {
	if h != nil && h.Ring == control.RingOK {
		h = nil
	}
	c.update(func(*control.Snapshot) {
		c.health = h
		if h == nil {
			c.waiting = false
		}
	})
}

// setWaiting records that the session was told to wait for its missing
// members.
func (c *sessionControl) setWaiting(w bool) {
	c.update(func(*control.Snapshot) { c.waiting = w })
}

// shown is what a session in phase p with ring health h shows, and what it
// offers.
//
// A ring that is not ok degrades a session that has formed one; before that
// there is no ring to be unwell. End is always offered, and nothing is once
// the session is over.
func shown(role control.Role, p control.State, h *control.Health, waiting bool) (control.State, []control.Action) {
	switch p {
	case control.StateEnded, control.StateFailed:
		return p, []control.Action{}
	case control.StateProbing, control.StateJoining:
		return p, []control.Action{control.ActionEnd}
	case control.StateJoined:
		return p, []control.Action{control.ActionSuggest, control.ActionEnd}
	case control.StateOpen:
		if role == control.RoleHost {
			return p, []control.Action{control.ActionLoad, control.ActionLength, control.ActionConsider, control.ActionEnd}
		}
		return p, []control.Action{control.ActionEnd}
	}
	if h == nil || h.Ring == control.RingOK {
		return p, []control.Action{control.ActionEnd}
	}
	var actions []control.Action
	if !waiting {
		actions = append(actions, control.ActionWait)
	}
	if role == control.RoleHost {
		actions = append(actions, control.ActionSwitch)
	}
	return control.StateDegraded, append(actions, control.ActionEnd)
}

// current is the session's state now.
func (c *sessionControl) current() control.Snapshot {
	if c == nil {
		return control.Snapshot{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.snap
}

func (c *sessionControl) event(kind control.EventKind, peer, format string, args ...any) {
	if c == nil {
		return
	}
	c.out.Event(control.Event{Kind: kind, PeerID: peer, Message: fmt.Sprintf(format, args...)})
}

// observe reports setup's stages as they start and end.
func (c *sessionControl) observe(setup *session.Setup) {
	if c == nil {
		return
	}
	setup.Observe(func(name string, took time.Duration, done bool) {
		c.update(func(s *control.Snapshot) {
			stage := control.Stage{Name: name, State: control.StageRunning}
			if done {
				stage.State, stage.TookMS = control.StageDone, took.Milliseconds()
			}
			// A stage may run again, as load does on a node that preloaded
			// nothing; its latest run is the one to show.
			for i := range s.Stages {
				if s.Stages[i].Name == name {
					s.Stages[i] = stage
					return
				}
			}
			s.Stages = append(s.Stages, stage)
		})
	})
}

// fetchProgress is the callback that reports one of the fetches in flight,
// under label. All of them are summed into the one figure a person watches.
func (c *sessionControl) fetchProgress(label string) func(catalogue.Progress) {
	if c == nil {
		return nil
	}
	return func(p catalogue.Progress) {
		c.mu.Lock()
		defer c.mu.Unlock()
		if len(c.fetches) == 0 {
			c.fetched = time.Now()
		}
		c.fetches[label] = p
		var f control.Fetch
		for _, q := range c.fetches {
			f.Bytes += q.Bytes
			f.Want += q.Want
		}
		if elapsed := time.Since(c.fetched).Seconds(); elapsed > 0 {
			f.BytesPerSec = float64(f.Bytes) / elapsed
		}
		c.snap.Fetch = &f
		c.publishLocked()
	}
}

// closeOnExit has closer closed when the session ends, however it ends.
//
// A session told to end may be serving, which nothing in the serving path
// can be interrupted from; ending it is closing what it holds and exiting.
func (c *sessionControl) closeOnExit(closer io.Closer) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closers = append(c.closers, closer)
}

// commands is where the commands the session is waiting on arrive: load, and
// wait. End never arrives here; it ends the session's context instead.
func (c *sessionControl) commands() <-chan control.Command {
	if c == nil {
		return nil
	}
	return c.cmds
}

// readCommands reads commands from r until it ends, and then ends the session:
// a parent that closes stdin has gone, and a session with nobody to answer to
// must not serve on.
//
// A command the session does not offer at that moment is refused with an
// event, and changes nothing.
func (c *sessionControl) readCommands(r io.Reader, end context.CancelCauseFunc) {
	err := control.Read(r, func(cmd control.Command) error {
		if !c.current().Allows(cmd.Op) {
			c.event(control.EventRejected, "", "%q is not something this session can do while %s",
				cmd.Op, c.current().State)
			return nil
		}
		if cmd.Op == control.ActionEnd {
			end(errEnded)
			return nil
		}
		select {
		case c.cmds <- cmd:
		default:
			c.event(control.EventRejected, "", "%q arrived while another command was being handled", cmd.Op)
		}
		return nil
	})
	if err != nil {
		slog.Warn("session control input failed; ending the session", "error", err)
	}
	end(errParentGone)
}

// finish reports how the session ended, and closes what it held.
func (c *sessionControl) finish(err error) {
	if c == nil {
		return
	}
	exit := control.Exit{State: control.StateEnded}
	if !endedCleanly(err) {
		exit = control.Exit{State: control.StateFailed, Error: &control.Failure{Code: codeOf(err), Message: err.Error()}}
	}
	c.update(func(s *control.Snapshot) {
		c.phase, s.Error = exit.State, exit.Error
	})

	c.mu.Lock()
	closers := c.closers
	c.closers = nil
	c.mu.Unlock()
	for _, cl := range slices.Backward(closers) {
		cl.Close()
	}

	if err := c.out.Close(exit, 5*time.Second); err != nil {
		slog.Warn("could not tell the parent how the session ended", "error", err)
	}
}

// endedCleanly reports whether err is a session ending as asked rather than
// failing.
func endedCleanly(err error) bool {
	return err == nil || errors.Is(err, errEnded) || errors.Is(err, errParentGone) ||
		errors.Is(err, errHostEnded) || errors.Is(err, context.Canceled)
}

// codedError is an error with the code a user interface acts on.
type codedError struct {
	code control.ErrorCode
	err  error
}

func (e *codedError) Error() string { return e.err.Error() }
func (e *codedError) Unwrap() error { return e.err }

// coded marks err with code, unless it is nil or already carries one: the
// code nearest the cause is the one that says what happened.
func coded(code control.ErrorCode, err error) error {
	if err == nil {
		return nil
	}
	var already *codedError
	if errors.As(err, &already) {
		return err
	}
	return &codedError{code: code, err: err}
}

func codeOf(err error) control.ErrorCode {
	var c *codedError
	switch {
	case errors.As(err, &c):
		return c.code
	case errors.Is(err, session.ErrRefused):
		return control.ErrRefusedStarted
	default:
		return control.ErrInternal
	}
}

// joinError says why a join failed, from what the rendezvous said.
func joinError(err error) error {
	if strings.Contains(err.Error(), "no session with that code") {
		return coded(control.ErrNoSuchCode, err)
	}
	return coded(control.ErrRendezvousUnreachable, err)
}

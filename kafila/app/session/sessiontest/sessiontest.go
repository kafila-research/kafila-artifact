// Package sessiontest is a fake session runner, for testing what drives one.
//
// A test binary runs it as the runner, in place of kafila runner --session:
//
//	func TestFakeRunner(t *testing.T) { sessiontest.Main() }
//
// with the supervisor's RunnerPrefix set to Prefix, and Setenv choosing how
// it behaves. It speaks the control protocol as the real runner does.
package sessiontest

import (
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/control"
)

// Prefix runs the test binary's TestFakeRunner as the runner.
var Prefix = []string{"-test.run=^TestFakeRunner$", "--"}

// Behaviours the fake runner has.
const (
	// Serve opens a lobby, loads when told to, serves at the address given,
	// and ends when told to or when its stdin closes.
	Serve = "serve"

	// Crash reports once and exits without saying how it ended.
	Crash = "crash"
)

// Setenv has the fake runner behave as behaviour, write the arguments it
// was started with to argsFile, and serve at serveAddr.
func Setenv(t *testing.T, behaviour, argsFile, serveAddr string) {
	t.Helper()
	t.Setenv("KAFILA_FAKE_RUNNER", behaviour)
	t.Setenv("KAFILA_FAKE_ARGS", argsFile)
	t.Setenv("KAFILA_FAKE_SERVE_ADDR", serveAddr)
}

// Main is the fake runner. It returns at once in a test binary not started as
// one, and otherwise runs and exits.
func Main() {
	behaviour := os.Getenv("KAFILA_FAKE_RUNNER")
	if behaviour == "" {
		return
	}
	args := os.Args[slices.Index(os.Args, "--")+1:]
	if slices.Contains(args, "--describe") {
		_ = json.NewEncoder(os.Stdout).Encode(control.Machine{Name: "fake", CanHold: true, GPU: true, WorkingSetBytes: 16 << 30})
		os.Exit(0)
	}
	os.WriteFile(os.Getenv("KAFILA_FAKE_ARGS"), []byte(strings.Join(args, "\n")), 0o644)

	w := control.NewWriter(os.Stdout, control.Hello{Version: control.Version, PID: os.Getpid(), Role: control.RoleHost})
	self := control.Member{PeerID: "h1", Name: "MacBook Pro", Device: "Apple M3 Pro", Backend: "metal", WorkingSetBytes: 14 << 30, Self: true, Present: true, Ready: true}
	snap := control.Snapshot{Seq: 1, Role: control.RoleHost, State: control.StateProbing, Actions: []control.Action{control.ActionEnd}}
	send := func() {
		snap.Seq++
		w.Snapshot(snap)
		time.Sleep(control.SnapshotInterval + 50*time.Millisecond)
	}
	send()
	if behaviour == Crash {
		time.Sleep(100 * time.Millisecond)
		os.Exit(3)
	}

	snap.State, snap.Code, snap.Group, snap.Members = control.StateOpen, "ab3k7xq2", "Family group", []control.Member{self}
	snap.Actions = []control.Action{control.ActionLoad, control.ActionEnd}
	send()

	_ = control.Read(os.Stdin, func(c control.Command) error {
		switch c.Op {
		case control.ActionLoad:
			w.Event(control.Event{Kind: control.EventPlanned, Message: c.Model + " divided across 2 machines"})
			other := control.Member{PeerID: "s1", Name: "ThinkPad", Device: "NVIDIA RTX 4070", Backend: "cuda", WorkingSetBytes: 8 << 30, Present: true, Ready: true, Blocks: &control.Range{Start: 20, End: 36}}
			self.Blocks, self.Head = &control.Range{Start: 0, End: 20}, true
			snap.Model, snap.Members, snap.Actions = c.Model, []control.Member{self, other}, []control.Action{control.ActionEnd}
			snap.State = control.StateFetching
			send()
			snap.State, snap.ServeAddr = control.StateServing, os.Getenv("KAFILA_FAKE_SERVE_ADDR")
			send()
		case control.ActionEnd:
			return errors.New("ended")
		}
		return nil
	})
	_ = w.Close(control.Exit{State: control.StateEnded}, time.Second)
	os.Exit(0)
}

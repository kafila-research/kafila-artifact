package agent

import (
	"bytes"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"
)

// These tests drive the clock rather than sleeping on it.
//
// The versions that slept failed on a loaded Windows runner, twice: once
// reporting that five 20ms intervals had produced no output at all, and once
// catching a report emitted after the stop. Only the second was a real defect.
// The first was the test measuring how promptly a shared CI machine schedules a
// goroutine, which is not a property of this code and cannot be asserted about.
//
// Supplying the tick channel removes the timing from the test entirely: a tick
// happens because the test sent one.

func captureLogs(t *testing.T) func() string {
	t.Helper()
	var mu sync.Mutex
	var buf bytes.Buffer
	restore := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&lockedWriter{mu: &mu, w: &buf}, nil)))
	t.Cleanup(func() { slog.SetDefault(restore) })
	return func() string {
		mu.Lock()
		defer mu.Unlock()
		return buf.String()
	}
}

// A long wait has to say it is waiting.
//
// Every timeout in a ring is long by necessity — there is no reply path, so the
// only way to learn a node is gone is to stop waiting for it. A session that
// prints nothing for minutes is indistinguishable from one that has hung, and
// was reported as hung during a live measurement.
func TestWaitingReportsWhileSomethingIsOutstanding(t *testing.T) {
	logs := captureLogs(t)

	ticks := make(chan time.Time)
	stop := waitingOn("closing the ring", ticks)
	defer stop()

	// Unbuffered, and the goroutine handles one tick at a time: the third send
	// cannot begin until the second has been received, which is after the first
	// was fully handled. That is the barrier -- no sleeping required.
	for range 3 {
		ticks <- time.Now()
	}
	ticks <- time.Now()

	got := logs()
	if n := strings.Count(got, "still closing the ring"); n < 3 {
		t.Fatalf("reported %d times for four ticks; a stall would look like a hang\n%s", n, got)
	}
	if !strings.Contains(got, "waited=") {
		t.Errorf("said it was waiting without saying how long:\n%s", got)
	}
}

// And it has to stop when the thing finishes, or every completed circuit leaves
// a goroutine logging forever.
func TestWaitingStopsWhenTold(t *testing.T) {
	logs := captureLogs(t)

	ticks := make(chan time.Time)
	waitingOn("closing the ring", ticks)()

	// A tick that arrives after the stop must be ignored. Sent without blocking
	// forever, because a stopped waiter is entitled to have gone away already.
	select {
	case ticks <- time.Now():
	case <-time.After(50 * time.Millisecond):
	}

	if got := logs(); strings.Contains(got, "still closing the ring") {
		t.Errorf("kept reporting after it was told to stop:\n%s", got)
	}
}

// Once the stop returns, nothing further is ever reported.
//
// This is the guarantee worth asserting, and the weaker one -- that it stops
// eventually -- is what allowed the original failure: a select with two ready
// cases picks between them at random, so a circuit that finished the instant
// its interval elapsed could still announce that it was waiting. On a fast
// machine the two rarely coincide, which is why it surfaced on a loaded runner
// and not locally.
//
// A tick already pending when the stop is called may legitimately be reported,
// since it arrived while the wait was still real. What must not happen is a
// report after the stop has returned.
func TestNothingIsReportedOnceTheStopReturns(t *testing.T) {
	for range 200 {
		ticks := make(chan time.Time, 1)
		ticks <- time.Now() // pending before the stop, and free to be reported
		stop := waitingOn("closing the ring", ticks)
		stop()

		// Only from here on is silence required, so capture starts now.
		logs := captureLogs(t)
		for range 4 {
			select {
			case ticks <- time.Now():
			default: // the reporter is gone; nothing is draining the channel
			}
		}
		time.Sleep(time.Millisecond)

		if got := logs(); strings.Contains(got, "still closing the ring") {
			t.Fatalf("reported after the stop had returned:\n%s", got)
		}
	}
}

// Stopping twice is what a deferred stop after an early one looks like, and it
// must not panic on an already-closed channel.
func TestWaitingCanBeStoppedTwice(t *testing.T) {
	stop := waitingOn("closing the ring", make(chan time.Time))
	stop()
	stop()
}

type lockedWriter struct {
	mu *sync.Mutex
	w  *bytes.Buffer
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}

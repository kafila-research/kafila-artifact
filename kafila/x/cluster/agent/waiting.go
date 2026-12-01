package agent

import (
	"log/slog"
	"sync"
	"time"
)

// waiting logs, every interval, that something is still outstanding. The
// returned function stops it and is meant to be deferred.
//
// It exists because every timeout in a ring is necessarily long -- there is no
// reply path, so the only way to learn a node is gone is to stop waiting for it
// -- and a long timeout with no output is how a working session and a dead one
// come to look the same.
func waiting(what string, every time.Duration) func() {
	tick := time.NewTicker(every)
	stop := waitingOn(what, tick.C)
	return func() {
		stop()
		tick.Stop()
	}
}

// waitingOn is waiting with its clock supplied.
//
// Separated so the behaviour can be tested by driving it rather than by
// sleeping and hoping. The tests that slept were the two that failed on a
// loaded Windows runner -- one saw five intervals produce no report at all --
// and a test whose result depends on how promptly a shared CI machine schedules
// a goroutine is measuring the machine, not the code.
func waitingOn(what string, ticks <-chan time.Time) func() {
	done := make(chan struct{})
	finished := make(chan struct{})

	// Measured from the moment waiting began, not from when the goroutine was
	// scheduled. Those are the same on an idle machine and are not on a busy
	// one, which is how a report of waited=0s arrived after a whole interval.
	started := time.Now()

	go func() {
		defer close(finished)
		for {
			select {
			case <-done:
				return
			case <-ticks:
				// Having been told to stop beats a tick that arrived at the
				// same moment. A select with two ready cases picks between them
				// at random, so without this a circuit that finished instantly
				// could still announce that it was still waiting -- which is
				// both wrong and the exact thing this output exists to let a
				// reader trust.
				select {
				case <-done:
					return
				default:
				}
				slog.Info("still "+what, "waited", time.Since(started).Round(time.Second))
			}
		}
	}()

	// Stopping waits for the reporter to be gone, so that once this returns
	// nothing further will be printed. Without that the guarantee is only that
	// it will stop soon, and "soon" is long enough for a completed circuit to
	// announce it is still waiting -- which is the whole complaint.
	//
	// It is also what makes the behaviour testable at all: an assertion about
	// what is not printed needs a moment after which nothing more can be, and
	// otherwise the only way to express one is to sleep and hope, which is
	// exactly what failed on a loaded Windows runner.
	//
	// Idempotent: a caller that stops twice -- a deferred stop after an early
	// one on an error path -- should not panic on a closed channel.
	var once sync.Once
	return func() {
		once.Do(func() { close(done) })
		<-finished
	}
}

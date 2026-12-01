package mlxthread

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"runtime/debug"
	"sync/atomic"
	"time"
)

var ErrStopped = errors.New("mlx thread stopped")

type Thread struct {
	name string

	jobs     chan job
	done     chan struct{}
	stopping atomic.Bool

	// busy is how long the worker has spent running jobs, in nanoseconds.
	busy atomic.Int64
}

// Busy is how long the worker has spent running jobs since it started. Its
// rise over an interval, against the interval, is how much of it the thread
// was working: what every caller's jobs took, apart from waiting their turn.
func (t *Thread) Busy() time.Duration { return time.Duration(t.busy.Load()) }

type job struct {
	fn     func() error
	result chan result
	stop   bool
}

type result struct {
	err   error
	panic *panicError
}

// panicError carries a value recovered from the worker goroutine together with
// the stack captured at recovery, before the original stack unwinds. Because it
// implements error, re-panicking with it makes the runtime print the original
// worker location in the fatal trace instead of this package's re-panic site.
type panicError struct {
	value any
	stack []byte
}

func (p *panicError) Error() string {
	return fmt.Sprintf("%v\n\nmlx worker stack:\n%s", p.value, p.stack)
}

// Unwrap is what the worker panicked with, where that was an error, so a
// caller that recovers can ask what went wrong without parsing the message.
func (p *panicError) Unwrap() error {
	err, _ := p.value.(error)
	return err
}

// Start creates a long-lived worker goroutine locked to one OS thread.
func Start(name string, init func() error) (*Thread, error) {
	t := &Thread{
		name: name,
		jobs: make(chan job),
		done: make(chan struct{}),
	}

	initResult := make(chan result, 1)
	go t.loop(init, initResult)

	res := <-initResult
	if res.panic != nil {
		panic(res.panic)
	}
	if res.err != nil {
		return nil, res.err
	}

	return t, nil
}

// Do runs fn on the locked OS thread.
//
// Context cancellation only applies while the work is queued. Once the worker
// accepts a job, the job runs until fn returns or reaches its own cancellation
// checks.
func (t *Thread) Do(ctx context.Context, fn func() error) error {
	res, err := t.enqueue(ctx, fn, false, false)
	if err != nil {
		return err
	}
	if res.panic != nil {
		panic(res.panic)
	}
	return res.err
}

func Call[T any](ctx context.Context, t *Thread, fn func() (T, error)) (T, error) {
	var value T
	err := t.Do(ctx, func() error {
		var err error
		value, err = fn()
		return err
	})
	return value, err
}

// Stop runs cleanup on the locked OS thread and then shuts the worker down.
func (t *Thread) Stop(ctx context.Context, cleanup func()) error {
	ctx = contextOrBackground(ctx)

	if !t.stopping.CompareAndSwap(false, true) {
		select {
		case <-t.done:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	res, err := t.enqueue(ctx, func() error {
		if cleanup != nil {
			cleanup()
		}
		return nil
	}, true, true)
	if err != nil {
		if !errors.Is(err, ErrStopped) {
			t.stopping.Store(false)
		}
		return err
	}
	if res.panic != nil {
		panic(res.panic)
	}
	if res.err != nil {
		return res.err
	}

	select {
	case <-t.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (t *Thread) loop(init func() error, initResult chan<- result) {
	runtime.LockOSThread()
	// Deliberately do not unlock. MLX thread-local state belongs to this worker
	// until shutdown so it cannot leak back to arbitrary Go goroutines.

	res := run(init)
	initResult <- res
	if res.err != nil || res.panic != nil {
		close(t.done)
		return
	}

	for {
		j := <-t.jobs
		began := time.Now()
		res := run(j.fn)
		t.busy.Add(int64(time.Since(began)))
		j.result <- res
		if j.stop {
			close(t.done)
			return
		}
	}
}

func (t *Thread) enqueue(ctx context.Context, fn func() error, stop, allowStopping bool) (result, error) {
	ctx = contextOrBackground(ctx)
	if err := ctx.Err(); err != nil {
		return result{}, err
	}

	if !allowStopping && t.stopping.Load() {
		return result{}, ErrStopped
	}

	resultCh := make(chan result, 1)
	j := job{fn: fn, result: resultCh, stop: stop}

	select {
	case <-ctx.Done():
		return result{}, ctx.Err()
	case <-t.done:
		return result{}, ErrStopped
	case t.jobs <- j:
	}

	return <-resultCh, nil
}

func run(fn func() error) (res result) {
	defer func() {
		if v := recover(); v != nil {
			res.panic = &panicError{value: v, stack: debug.Stack()}
		}
	}()
	if fn != nil {
		res.err = fn()
	}
	return res
}

func contextOrBackground(ctx context.Context) context.Context {
	if ctx != nil {
		return ctx
	}
	return context.Background()
}

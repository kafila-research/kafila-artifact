package mlxrunner

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

// A request alone in a runner with no memory free is refused, saying why, and
// its slot given back: nothing is running that could free any, and waiting on
// it hung a head for as long as anyone was willing to look at an empty reply.
func TestARequestNoMemoryWillFreeForIsRefused(t *testing.T) {
	defer func(w time.Duration) { lonelyMemoryWait = w }(lonelyMemoryWait)
	lonelyMemoryWait = 50 * time.Millisecond

	r := &Runner{headroom: func(int64) bool { return false }}
	inFlight := make(chan struct{}, 4)
	err := r.admit(context.Background(), context.Background(), inFlight, 1<<30)
	var status api.StatusError
	if !errors.As(err, &status) || status.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("admit = %v, want a 503 saying there is no memory", err)
	}
	if len(inFlight) != 0 {
		t.Error("the refused request kept its slot")
	}
}

// With another request in flight, memory may yet come free, so the request
// waits rather than being refused.
func TestARequestWaitsWhileAnotherMayFreeMemory(t *testing.T) {
	defer func(w time.Duration) { lonelyMemoryWait = w }(lonelyMemoryWait)
	lonelyMemoryWait = 50 * time.Millisecond

	free := make(chan struct{})
	r := &Runner{headroom: func(int64) bool {
		select {
		case <-free:
			return true
		default:
			return false
		}
	}}
	inFlight := make(chan struct{}, 4)
	inFlight <- struct{}{} // another request, running
	done := make(chan error, 1)
	go func() { done <- r.admit(context.Background(), context.Background(), inFlight, 1<<30) }()

	select {
	case err := <-done:
		t.Fatalf("refused while another request could still free memory: %v", err)
	case <-time.After(300 * time.Millisecond):
	}
	close(free)
	if err := <-done; err != nil {
		t.Fatalf("not admitted once memory came free: %v", err)
	}
}

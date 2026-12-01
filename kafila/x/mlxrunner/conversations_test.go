package mlxrunner

import (
	"slices"
	"sync"
	"testing"
	"time"
)

// ringStub stands in for a split model's nodes: where each request's caches
// rest, whether they rewind anywhere, and what was released.
type ringStub struct {
	mu       sync.Mutex
	offsets  map[string]int
	anywhere bool
	released []string
}

func (r *ringStub) Offset(seq string) int { r.mu.Lock(); defer r.mu.Unlock(); return r.offsets[seq] }
func (r *ringStub) RewindsAnywhere() bool { return r.anywhere }
func (r *ringStub) Release(seq string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.released = append(r.released, seq)
	return nil
}

func newTestConversations(r *ringStub) *conversations {
	c := newConversations(r)
	c.release = func(seq string) { _ = r.Release(seq) } // synchronously, for the test
	return c
}

func tokens(from, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(from + i)
	}
	return out
}

// A turn that continues a kept conversation resumes after everything its
// caches hold, which is the prompt and reply but the reply's last token.
func TestANextTurnResumesAfterWhatWasKept(t *testing.T) {
	r := &ringStub{offsets: map[string]int{"a": 140}, anywhere: true}
	c := newTestConversations(r)

	first := tokens(0, 100)                          // prompt
	stream := slices.Concat(first, tokens(1000, 40)) // and a 40-token reply
	c.park("a", stream)

	next := slices.Concat(stream, tokens(5000, 20))
	seq, at, ok := c.claim(next)
	if !ok || seq != "a" || at != 139 {
		t.Fatalf("claim = %q at %d (%v), want a at 139", seq, at, ok)
	}
	if _, _, again := c.claim(next); again {
		t.Error("a conversation was claimed twice")
	}
}

// Caches that rest short of the stream hold only that much of it.
func TestWhatIsKeptStopsWhereTheCachesRest(t *testing.T) {
	r := &ringStub{offsets: map[string]int{"a": 120}, anywhere: true}
	c := newTestConversations(r)
	stream := tokens(0, 140)
	c.park("a", stream)
	if _, at, _ := c.claim(slices.Concat(stream, tokens(900, 5))); at != 120 {
		t.Errorf("resumed at %d, want 120 where the caches rest", at)
	}
}

// A turn that differs part way through resumes where it differs, given caches
// that rewind that far, and not at all on a sliding window.
func TestADivergingTurnResumesWhereItDiffers(t *testing.T) {
	stream := tokens(0, 200)
	edited := slices.Concat(tokens(0, 80), tokens(7000, 50))

	r := &ringStub{offsets: map[string]int{"a": 200}, anywhere: true}
	c := newTestConversations(r)
	c.park("a", stream)
	if _, at, ok := c.claim(edited); !ok || at != 80 {
		t.Errorf("resumed at %d (%v), want 80", at, ok)
	}

	r = &ringStub{offsets: map[string]int{"a": 200}, anywhere: false}
	c = newTestConversations(r)
	c.park("a", stream)
	if _, _, ok := c.claim(edited); ok {
		t.Error("a sliding-window model resumed part way into what it kept")
	}
}

// Short prompts are not worth keeping, an unrelated prompt claims nothing,
// and the oldest conversation is released when too many are kept.
func TestWhatIsNotWorthKeepingIsReleased(t *testing.T) {
	r := &ringStub{offsets: map[string]int{"short": 10}, anywhere: true}
	c := newTestConversations(r)
	c.park("short", tokens(0, 11))
	if len(r.released) != 1 || r.released[0] != "short" {
		t.Fatalf("released %v, want the short one", r.released)
	}

	for i := range keptConversations + 1 {
		seq := string(rune('a' + i))
		r.offsets[seq] = 100
		c.park(seq, tokens(i*1000, 101))
	}
	if !slices.Contains(r.released, "a") || len(c.parked) != keptConversations {
		t.Errorf("released %v with %d kept, want the oldest released and %d kept", r.released, len(c.parked), keptConversations)
	}
	if _, _, ok := c.claim(tokens(99999, 200)); ok {
		t.Error("an unrelated prompt resumed a conversation")
	}
}

// A conversation left longer than keptFor is released.
func TestAnIdleConversationExpires(t *testing.T) {
	r := &ringStub{offsets: map[string]int{"a": 100}, anywhere: true}
	c := newTestConversations(r)
	c.park("a", tokens(0, 101))
	c.parked[0].at = time.Now().Add(-keptFor - time.Minute)
	if _, _, ok := c.claim(tokens(0, 150)); ok || !slices.Contains(r.released, "a") {
		t.Errorf("an expired conversation was resumed, or not released: %v", r.released)
	}
}

// A model that cannot resume has no table, and claiming from it finds nothing.
func TestNoTableClaimsNothing(t *testing.T) {
	var c *conversations
	if _, _, ok := c.claim(tokens(0, 100)); ok {
		t.Error("claimed from no table")
	}
}

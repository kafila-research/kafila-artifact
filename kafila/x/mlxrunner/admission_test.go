package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/x/mlxrunner/cache"
)

// Prepare clamps NumPredict to what the context leaves, so the budget is an
// exact upper bound rather than a guess — which is the whole reason admission
// can predict at all.
func TestTokenBudgetIsPromptPlusWhatIsLeftToGenerate(t *testing.T) {
	r := &Runner{contextLength: 4096}

	request := Request{Tokens: make([]int32, 100)}
	request.Options = api.Options{NumPredict: 250}

	if got, want := r.tokenBudget(request), 350; got != want {
		t.Errorf("budget %d, want %d", got, want)
	}
}

// A cache that cannot answer yet must not be read as "free". The runner reports
// zero and falls back to measuring what is already resident.
func TestFootprintIsZeroWithoutCaches(t *testing.T) {
	if got := (&Runner{}).footprint(1024); got != 0 {
		t.Errorf("a runner with no prefix cache predicted %d, want 0", got)
	}
}

// The prediction is the sum over this node's caches, which is what one request
// will hold once it runs to its budget.
func TestFootprintSumsThisNodesCaches(t *testing.T) {
	r := &Runner{cache: &prefixCache{caches: []cache.Cache{
		&fakeRewindableCache{},                // 1 byte per position
		&fakeSlidingWindowCache{maxSize: 100}, // capped at 100
		&fakeRecurrentCache{},                 // fixed 1
	}}}

	// 1000 unbounded + 100 windowed + 1 fixed.
	if got, want := r.footprint(1000), int64(1101); got != want {
		t.Errorf("footprint %d, want %d", got, want)
	}
	// Growing the request only grows the unbounded cache.
	if got, want := r.footprint(2000), int64(2101); got != want {
		t.Errorf("footprint %d at 2000 tokens, want %d", got, want)
	}
}

// A nil entry in the cache set must not panic admission.
func TestFootprintSkipsMissingCaches(t *testing.T) {
	r := &Runner{cache: &prefixCache{caches: []cache.Cache{nil, &fakeRewindableCache{}}}}
	if got, want := r.footprint(10), int64(10); got != want {
		t.Errorf("footprint %d, want %d", got, want)
	}
}

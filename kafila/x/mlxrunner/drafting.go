package mlxrunner

import (
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// What this machine has seen speculation worth, as the head of sessions that
// drafted, kept between sessions so the planner of the next one can price
// drafters with it (session.Tally). It is reported with the machine's
// capability, so every member's counts reach whichever machine plans.

// draftingPath is where this machine keeps its counts: KAFILA_DRAFTING, or a
// file beside Ollama's own state.
func draftingPath() string {
	if p := os.Getenv("KAFILA_DRAFTING"); p != "" {
		return p
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".ollama", "kafila", "drafting.json")
}

// localTallies is everything this machine has counted.
func localTallies() session.Tallies {
	path := draftingPath()
	if path == "" {
		return nil
	}
	ts, err := session.LoadTallies(path)
	if err != nil {
		slog.Warn("drafting counts unreadable; reporting none", "path", path, "error", err)
		return nil
	}
	return ts
}

// recordDrafting adds each speculating request's counts, as the request ends,
// to this machine's file under the pair's names.
func recordDrafting(drafter, target string) func(session.Tally) {
	var mu sync.Mutex
	path := draftingPath()
	return func(t session.Tally) {
		if path == "" {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		t.Drafter, t.Target = drafter, target
		ts, err := session.LoadTallies(path)
		if err == nil {
			err = ts.Add(t).Save(path)
		}
		if err != nil {
			slog.Warn("drafting counts not recorded", "path", path, "error", err)
		}
	}
}

// draftingData is what the planner prices drafters with.
//
// Empty is production: every member's counts, merged, which is everything any
// of them has seen. "none" is nothing, so every drafter is judged on cost. A
// path is exactly that file, so an experiment can say what the planner knew.
func draftingData(flag string, members []session.Member) (session.Tallies, error) {
	switch flag {
	case "":
		var ts session.Tallies
		for _, m := range members {
			ts = ts.Merge(m.Capability.Drafting)
		}
		return ts, nil
	case "none":
		return nil, nil
	}
	if _, err := os.Stat(flag); err != nil {
		return nil, fmt.Errorf("mlxrunner: --drafting-data %s: %w", flag, err)
	}
	return session.LoadTallies(flag)
}

// shapeOf is a catalogue model's shape as the step probe takes it, or false
// where the catalogue does not record all of it.
func shapeOf(m catalogue.Model) (mlx.Shape, bool) {
	s := mlx.Shape{
		Layers: m.Blocks, Hidden: m.Hidden, Heads: m.Heads, KVHeads: m.KVHeads,
		HeadDim: m.HeadDim, Intermediate: m.Intermediate, Vocab: m.Vocab,
	}
	// Probed as stored: an 8-bit drafter reads half the bytes of its bf16
	// twin, through a different kernel.
	if bits, group, mode, quantized := m.Quantized(); quantized {
		s.Bits, s.Group, s.Mode = bits, group, mode
	}
	ok := s.Layers > 0 && s.Hidden > 0 && s.Heads > 0 && s.KVHeads > 0 && s.HeadDim > 0 && s.Intermediate > 0 && s.Vocab > 0
	return s, ok
}

// probeDrafters times one decode step of every catalogue model this machine
// could hold as a drafter, at its shapes and without fetching it: those at
// most half its memory, since a drafter shares the head with the target's
// blocks. A machine that could not say how much memory it has probes none.
//
// Must run on a thread bound to MLX. What each probe allocated is freed before
// the next, so it holds at most one model's probe at a time.
func probeDrafters(workingSet int64) map[string]float64 {
	if workingSet <= 0 {
		return nil
	}
	out := map[string]float64{}
	started := time.Now()
	for _, m := range catalogue.All() {
		shape, ok := shapeOf(m)
		if !ok || 2*m.TotalBytes > workingSet {
			continue
		}
		out[m.Name] = mlx.DraftStepCost(shape)
		mlx.Sweep()
		mlx.ClearCache()
	}
	slog.Info("draft steps probed", "models", len(out), "took", time.Since(started).Round(time.Millisecond), "steps_us", out)
	return out
}

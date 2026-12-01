package mlxrunner

import (
	"cmp"
	"context"
	"fmt"
	"log/slog"
	"math"
	"slices"
	"sync"
	"time"

	"github.com/ollama/ollama/x/cluster/agent"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/internal/mlxthread"
)

// Changing drafters mid-session.
//
// The planner prices a session once, for the network it probed and the load
// it reserved memory for, and neither holds for the life of a session: which
// drafter pays turns on both. On an A100 the best drafter for Qwen3-8B at
// 100 ms a link was the 4B with one request in flight and the 1.7B with four.
// So the head prices the drafters it has on disk again as it serves, the way
// the planner priced them (session.Reconsider), with the network the ring
// measures and the load it carries, and moves to another when one clearly and
// steadily pays better.

const (
	// switchEvery is how often the head reconsiders its drafter, and
	// switchAgree how many reconsiderations in a row must favour the same
	// other drafter before it moves: a load that rises for a few seconds is
	// not worth unloading anything for.
	switchEvery = 10 * time.Second
	switchAgree = 3

	// A move pauses the head while one drafter unloads and the next loads, and
	// costs every request in flight its drafting until it moves across. The
	// head holds each drafter at least switchDwell, and at least switchPayback
	// times what the last move took, so no pattern of load can have it spend
	// more than a small share of its time moving.
	switchDwell   = time.Minute
	switchPayback = 20

	// loadEvery is how often the load is sampled, into a moving average over
	// about loadSpan.
	loadEvery = time.Second
	loadSpan  = 30 * time.Second
)

// switching is what a head needs to change drafters as it serves.
type switching struct {
	plan session.Plan

	// drafters maps every drafter the head has on disk to its local model.
	drafters map[string]string

	// worth is what each is known to be worth against the target and what its
	// step costs on this head: what the audition measured, or what the plan
	// was made with. The one held is priced by what this session measures of
	// it as soon as that is enough to trust.
	worth map[string]session.Auditioned
}

// newSwitching is the switching a head planned as plan can do with drafters on
// disk, or nil where there is nothing to move between or the plan holds its
// drafter for the session.
func newSwitching(plan session.Plan, drafters map[string]string) *switching {
	if plan.HoldDrafter || len(drafters) == 0 {
		return nil
	}
	return &switching{plan: plan, drafters: drafters, worth: knownDrafters(plan, drafters)}
}

// knownDrafters is what the plan carried of each drafter on disk that some
// session measured against the target: how often the target agreed with it,
// and its step on this head.
func knownDrafters(plan session.Plan, drafters map[string]string) map[string]session.Auditioned {
	known := map[string]session.Auditioned{}
	for _, c := range plan.Drafting {
		if c.Drafter != "" && drafters[c.Drafter] != "" && c.Accept > 0 {
			known[c.Drafter] = session.Auditioned{
				Drafter: session.Drafter{Name: c.Drafter, Observed: &session.Observed{Accept: c.Accept, Hit: c.Hit}},
				StepUS:  c.StepMS * 1e3,
			}
		}
	}
	return known
}

// withKnown is what an audition heard and what was known of the drafters it
// did not hear, in a stable order; what was heard is the newer and wins.
func withKnown(heard []session.Auditioned, known map[string]session.Auditioned) []session.Auditioned {
	out := slices.Clone(heard)
	names := make([]string, 0, len(known))
	for name := range known {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		if !slices.ContainsFunc(heard, func(h session.Auditioned) bool { return h.Drafter.Name == name }) {
			out = append(out, known[name])
		}
	}
	return out
}

// heard takes what an audition measured, which is worth more than what the
// plan carried.
func (sw *switching) heard(heard []session.Auditioned) {
	for _, h := range heard {
		if sw.drafters[h.Drafter.Name] != "" {
			sw.worth[h.Drafter.Name] = h
		}
	}
}

// switcher is a head's switching as it serves.
type switcher struct {
	*switching
	worker   *mlxthread.Thread
	runner   *Runner
	pipeline *agent.RingModel

	// held is the drafter the head drafts with, "" for none, and shard its
	// weights.
	held  string
	shard *agent.Shard

	// live is what this session measured of each drafter it has held.
	mu   sync.Mutex
	live map[string]session.Tally

	load     float64
	wanted   string
	agreed   int
	moved    time.Time
	moveTook time.Duration
}

// recorder is what a drafter's requests hand their counts to: the tallies
// later sessions plan from, and this session's own.
func (sw *switcher) recorder(name string) func(session.Tally) {
	durable := recordDrafting(name, sw.plan.Model)
	return func(t session.Tally) {
		durable(t)
		sw.mu.Lock()
		defer sw.mu.Unlock()
		l := sw.live[name]
		l.Agreed += t.Agreed
		l.Trials += t.Trials
		l.Hits += t.Hits
		l.Tries += t.Tries
		l.StepMicros += t.StepMicros
		l.Steps += t.Steps
		sw.live[name] = l
	}
}

// run reconsiders the drafter until ctx ends.
func (sw *switcher) run(ctx context.Context) {
	sample := time.NewTicker(loadEvery)
	defer sample.Stop()
	reconsider := time.NewTicker(switchEvery)
	defer reconsider.Stop()
	sw.moved = time.Now()
	for {
		select {
		case <-ctx.Done():
			return
		case <-sample.C:
			weight := float64(loadEvery) / float64(loadSpan)
			sw.load += weight * (float64(sw.runner.InFlight()) - sw.load)
		case <-reconsider.C:
			sw.reconsider(ctx)
		}
	}
}

// reconsider prices the drafters again and moves when one has steadily paid
// better long enough.
func (sw *switcher) reconsider(ctx context.Context) {
	network := sw.pipeline.Network()
	if network <= 0 {
		return // nothing measured of the links yet
	}
	load := max(1, min(int(math.Round(sw.load)), cmp.Or(sw.plan.Concurrency, defaultConcurrency)))
	worth := sw.priced()
	want, considered := session.Reconsider(sw.plan, float64(network.Microseconds()), load, worth, sw.held)
	move := sw.due(want.Name, time.Now())
	if want.Name != sw.held {
		slog.Info("drafter: another pays better", "held", cmp.Or(sw.held, "none"), "better", cmp.Or(want.Name, "none"),
			"network", network.Round(100*time.Microsecond), "load", fmt.Sprintf("%.1f", sw.load),
			"agreed", sw.agreed, "of", switchAgree, "held_for", time.Since(sw.moved).Round(time.Second),
			"rates", rates(considered))
	}
	if move {
		sw.move(ctx, want.Name)
	}
}

// due counts one more reconsideration that favoured want, and says whether
// the head should now move to it: switchAgree in a row have, and the drafter
// held has been held long enough to have paid for the last move.
func (sw *switcher) due(want string, now time.Time) bool {
	switch want {
	case sw.held:
		sw.wanted, sw.agreed = "", 0
		return false
	case sw.wanted:
		sw.agreed++
	default:
		sw.wanted, sw.agreed = want, 1
	}
	if sw.agreed < switchAgree || now.Sub(sw.moved) < max(switchDwell, switchPayback*sw.moveTook) {
		return false
	}
	sw.wanted, sw.agreed = "", 0
	return true
}

// priced is what every drafter on disk is worth now: the one held by what
// this session measured of it, once that is enough to trust, and the rest by
// what the audition or the plan said.
func (sw *switcher) priced() []session.Auditioned {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	names := make([]string, 0, len(sw.worth))
	for name := range sw.worth {
		names = append(names, name)
	}
	slices.Sort(names)
	out := make([]session.Auditioned, 0, len(names))
	for _, name := range names {
		w := sw.worth[name]
		if l := sw.live[name]; l.Trials >= session.MinTrials {
			o := session.Observed{Accept: float64(l.Agreed) / float64(l.Trials)}
			if l.Tries > 0 {
				o.Hit = float64(l.Hits) / float64(l.Tries)
			}
			w.Drafter.Observed = &o
			if l.Steps > 0 {
				w.StepUS = float64(l.StepMicros) / float64(l.Steps)
			}
		}
		out = append(out, w)
	}
	return out
}

// move lets go of the drafter held and loads to, or none where to is "". The
// requests in flight stop drafting while it moves and carry on with to.
func (sw *switcher) move(ctx context.Context, to string) {
	began := time.Now()
	from := sw.held
	if err := sw.worker.Do(ctx, func() error { sw.runner.RetireDrafter(); return nil }); err != nil {
		slog.Warn("drafter: could not retire", "drafter", from, "error", err)
		return
	}
	if sw.shard != nil {
		if err := sw.shard.Unload(); err != nil {
			slog.Warn("drafter: not unloaded", "drafter", from, "error", err)
		}
		sw.shard, sw.held = nil, ""
	}
	if to != "" {
		s, err := loadDrafter(sw.worker, sw.drafters[to])
		if err == nil {
			err = sw.worker.Do(ctx, func() error {
				if err := sw.runner.AttachDrafter(s.Model); err != nil {
					return err
				}
				sw.runner.RecordDrafting(sw.recorder(to))
				return nil
			})
		}
		if err != nil {
			// Serving on without one is safe; the next reconsideration may
			// choose another.
			slog.Warn("drafter: could not hold", "drafter", to, "error", err)
			delete(sw.worth, to)
		} else {
			sw.shard, sw.held = s, to
		}
	}
	sw.moveTook, sw.moved = time.Since(began), time.Now()
	slog.Info("drafter: moved", "from", cmp.Or(from, "none"), "to", cmp.Or(sw.held, "none"),
		"took", sw.moveTook.Round(time.Millisecond), "in_flight", sw.runner.InFlight())
}

// rates summarises what each drafter was priced at, for the log.
func rates(considered []session.Considered) string {
	var s string
	for i, c := range considered {
		if i > 0 {
			s += " "
		}
		s += fmt.Sprintf("%s:%.1f", cmp.Or(c.Drafter, "none"), c.TokensPerSecond)
	}
	return s
}

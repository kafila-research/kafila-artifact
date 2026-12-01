package mlxrunner

import (
	"fmt"
	"log/slog"
	"strings"
	"time"
)

type specStats struct {
	iterations int
	drafted    int
	accepted   int
	maxDraft   int
	// agreed and trials count drafted tokens the target agreed with and the
	// tokens it judged: every agreed one, and one more for each round that a
	// rejection ended. Their ratio is the chance of agreeing with one drafted
	// token, which sessions record for the planner (session.Tally).
	agreed int
	trials int
	// chosen is the draft depth picked each round, in order; split into time
	// buckets it distinguishes a ramp that holds from one that thrashes shallow.
	chosen []int

	// preDraftRounds are the rounds that pre-drafted while their frame was
	// away; late are those whose frame came back before pre-drafting let it
	// be read, and lateBy about how long they waited on it in all.
	preDraftRounds, late int
	lateBy               time.Duration
}

func (s *specStats) recordRound(depth int) {
	s.chosen = append(s.chosen, depth)
}

// depthBuckets is how many equal time slices depthOverTime splits a run into.
const depthBuckets = 8

// depthOverTime reports per-bucket mean/max chosen depth across up to depthBuckets
// equal time buckets, e.g. "0.3/1 2.1/3 4.8/5 5.0/6".
func (s *specStats) depthOverTime() string {
	if len(s.chosen) == 0 {
		return ""
	}
	buckets := min(depthBuckets, len(s.chosen))
	parts := make([]string, 0, buckets)
	for b := range buckets {
		lo := b * len(s.chosen) / buckets
		hi := (b + 1) * len(s.chosen) / buckets
		sum, mx := 0, 0
		for _, d := range s.chosen[lo:hi] {
			sum += d
			mx = max(mx, d)
		}
		parts = append(parts, fmt.Sprintf("%.1f/%d", float64(sum)/float64(hi-lo), mx))
	}
	return strings.Join(parts, " ")
}

func (s *speculationSession) logStats() {
	if !s.enabled {
		return
	}
	acceptance := 0.0
	if s.stats.drafted > 0 {
		acceptance = float64(s.stats.accepted) / float64(s.stats.drafted)
	}
	avgDraft := 0.0
	avgAccepted := 0.0
	if s.stats.iterations > 0 {
		avgDraft = float64(s.stats.drafted) / float64(s.stats.iterations)
		avgAccepted = float64(s.stats.accepted) / float64(s.stats.iterations)
	}
	slog.Info("speculative decode stats", "iterations", s.stats.iterations, "drafted", s.stats.drafted, "accepted", s.stats.accepted, "acceptance", fmt.Sprintf("%.2f", acceptance), "avg_draft", fmt.Sprintf("%.2f", avgDraft), "max_draft", s.stats.maxDraft, "avg_accepted", fmt.Sprintf("%.2f", avgAccepted), "depth_over_time", s.stats.depthOverTime())

	// What the controller has learned, once a request: a session that ran
	// slow can then be read from its log, without running it again.
	// Acceptance is over the trusted positions [1, frontier] and expected
	// throughput over the searched window [0, limit]; deeper depths have no
	// data of their own.
	d := s.spec.depth
	d.mu.Lock()
	defer d.mu.Unlock()
	frontier := d.frontier()
	rates := make([]string, 0, frontier)
	for n := 1; n <= frontier; n++ {
		rates = append(rates, fmt.Sprintf("%d:%.2f", n, d.acc.acceptance(n)))
	}
	limit := d.limit()
	tps := make([]string, 0, limit+1)
	if d.priced() {
		for n := 0; n <= limit; n++ {
			tps = append(tps, fmt.Sprintf("%d:%.1f", n, 1000*d.acc.expectedCommitted(n)/d.price(n)))
		}
	}
	attrs := []any{"cost", d.cost.sampleString(), "acceptance", strings.Join(rates, " "), "expected_tps", strings.Join(tps, " "), "probe_interval", d.probeInterval}
	if d.split {
		attrs = append(attrs, "ring_ms", fmt.Sprintf("%.1f", d.ring), "offset", d.off.sampleString(), "per_position_ms", fmt.Sprintf("%.1f", d.slope.delta()), "busy", d.busy.sampleString(),
			"step_ms", fmt.Sprintf("%.1f", d.step), "hit", fmt.Sprintf("%.2f", d.hit),
			"serve_ms", fmt.Sprintf("%.1f", d.serve), "in_flight", d.inFlight)
	}
	if d.lap > 0 {
		attrs = append(attrs, "lap", d.lap.Round(100*time.Microsecond))
	}
	if n := s.stats.preDraftRounds; n > 0 {
		attrs = append(attrs, "pre_drafted", n, "late", s.stats.late, "late_by", s.stats.lateBy.Round(time.Millisecond))
	}
	slog.Info("speculation depth controller", attrs...)
}

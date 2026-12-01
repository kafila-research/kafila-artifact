package trace

import (
	"fmt"
	"os"
	"testing"
	"time"
)

// TestSummariseTrace reports the circuit decomposition of a recorded session.
//
// A tool rather than an assertion: it is run against a file somebody has just
// recorded, and its output is read by a person.
//
//	KAFILA_TRACE=trace.ndjson go test ./x/cluster/trace/ -run TestSummariseTrace -v
//
// A trace accumulates across every run a head serves, so KAFILA_TRACE_LAST
// restricts the summary to the last N decode hops — which is how a measured
// window is separated from the warm-up and the sweeps that preceded it.
func TestSummariseTrace(t *testing.T) {
	path := os.Getenv("KAFILA_TRACE")
	if path == "" {
		t.Skip("set KAFILA_TRACE to an NDJSON span stream written by a head under --trace")
	}

	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open trace: %v", err)
	}
	defer f.Close()

	byRequest, err := Parse(f)
	if err != nil {
		t.Fatalf("parse trace: %v", err)
	}

	// The stream keys every record under one request id, because a ring serves
	// a pipeline rather than a series of independent requests. Gathering across
	// whatever ids are present costs nothing and does not assume that.
	var hops []Hop
	for _, s := range byRequest {
		hops = append(hops, s.Hops...)
	}
	if last := lastN(t); last > 0 && len(hops) > last {
		hops = hops[len(hops)-last:]
	}

	c := DecodeCircuit(hops)
	if c.Hops == 0 {
		t.Fatal("no decode hops in the trace: it recorded a session that never generated a token")
	}

	t.Logf("%d decode hops", c.Hops)
	for _, s := range c.Stages {
		t.Logf("  stage %-12s compute %7.3f ms   (p10 %6.3f  p90 %6.3f, n=%d)",
			s.Node, ms(s.Compute), ms(s.P10), ms(s.P90), s.Tokens)
	}
	t.Logf("  %-18s %7.3f ms", "work:", ms(c.Compute))
	t.Logf("  %-18s %7.3f ms", "in flight:", ms(c.InFlight))
	t.Logf("  %-18s %7.3f ms", "T_circuit:", ms(c.Total))
	t.Logf("  %-18s %7.3f ms  (%s)", "bottleneck:", ms(c.Bottleneck.Compute), c.Bottleneck.Node)
	t.Logf("  %-18s %7.1f tok/s", "per user:", c.PerUser())
	t.Logf("  %-18s %7.1f tok/s", "ceiling:", c.Ceiling())
}

func lastN(t *testing.T) int {
	t.Helper()
	v := os.Getenv("KAFILA_TRACE_LAST")
	if v == "" {
		return 0
	}
	var n int
	if _, err := fmt.Sscanf(v, "%d", &n); err != nil || n < 0 {
		t.Fatalf("KAFILA_TRACE_LAST=%q is not a count", v)
	}
	return n
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

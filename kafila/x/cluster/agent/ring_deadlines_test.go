package agent

import (
	"testing"
	"time"
)

// Alignment waits longer than a decode circuit, because the two wait for
// different things.
//
// A decode circuit that has not returned in minutes is a dead ring: every node
// is loaded, the frame is small, and nothing legitimate takes that long. The
// alignment frame is the first to travel the whole ring, so it waits on every
// member having finished loading its shard -- and a member pulling thirteen
// gigabytes over a domestic link is not dead, it is working.
//
// Holding both to the same five minutes killed a qwen3-32b session whose
// slowest member was still fetching. It was reported as "circuit 1 did not
// return within 5m0s", which reads as a broken ring rather than a slow one, and
// the harness recorded it as the allocation being unservable on the fleet --
// a false claim about the system, from a timeout.
func TestAlignmentIsGivenLongerThanADecodeCircuit(t *testing.T) {
	if alignDeadline <= circuitDeadline {
		t.Fatalf("alignment gets %v against a circuit's %v; the first frame waits on "+
			"shards still loading and needs the longer deadline",
			alignDeadline, circuitDeadline)
	}

	// Generous enough for the case that failed: thirteen gigabytes at a few
	// megabytes a second is tens of minutes, not five.
	if alignDeadline < 20*time.Minute {
		t.Errorf("alignment waits %v; a multi-gigabyte shard over a domestic link "+
			"takes longer than that to load", alignDeadline)
	}

	// And a decode circuit must not inherit the long one. A ring that has
	// genuinely died should be reported in minutes, not in half an hour.
	if circuitDeadline > 10*time.Minute {
		t.Errorf("a decode circuit waits %v; a dead ring should be noticed sooner",
			circuitDeadline)
	}
}

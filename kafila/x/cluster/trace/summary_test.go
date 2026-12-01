package trace

import (
	"testing"
	"time"
)

// The circuit has to be read off the hops, not the spans.
//
// This is the test that was missing when the first version of the analyser went
// in. Only the head writes spans, so a summary built from them describes one
// node and reports it as the whole ring — which is what happened, and it looked
// plausible enough to publish figures from.
func TestDecodeCircuitReadsEveryStage(t *testing.T) {
	hop := func(phase Phase, trip time.Duration, head, tail time.Duration) Hop {
		return Hop{
			Request: "pipeline", From: "head", To: "ring", Phase: phase,
			RoundTrip: trip,
			Stages: []StageTime{
				{Node: "[0,22)", Compute: head},
				{Node: "[22,28)", Compute: tail},
			},
		}
	}

	hops := []Hop{
		// An alignment hop carries no work, and a prefill hop processes the
		// whole prompt. Counting either would inflate every figure below.
		{Request: "pipeline", Phase: PhaseAlign, RoundTrip: 3 * time.Millisecond},
		hop(PhasePrefill, 500*time.Millisecond, 480*time.Millisecond, 20*time.Millisecond),

		hop(PhaseDecode, 9*time.Millisecond, 2*time.Millisecond, 5*time.Millisecond),
		hop(PhaseDecode, 10*time.Millisecond, 3*time.Millisecond, 6*time.Millisecond),
		hop(PhaseDecode, 11*time.Millisecond, 4*time.Millisecond, 7*time.Millisecond),
	}

	c := DecodeCircuit(hops)

	if c.Hops != 3 {
		t.Fatalf("counted %d decode hops, want 3 — prefill or align leaked in", c.Hops)
	}
	if len(c.Stages) != 2 {
		t.Fatalf("found %d stages, want both ends of the ring", len(c.Stages))
	}
	if got := c.Stages[0]; got.Node != "[0,22)" || got.Compute != 3*time.Millisecond {
		t.Errorf("head stage is %s at %v, want [0,22) at 3ms", got.Node, got.Compute)
	}
	if got := c.Stages[1]; got.Node != "[22,28)" || got.Compute != 6*time.Millisecond {
		t.Errorf("tail stage is %s at %v, want [22,28) at 6ms", got.Node, got.Compute)
	}

	// The slowest stage, not the first and not the one that writes the trace.
	if c.Bottleneck.Node != "[22,28)" {
		t.Errorf("bottleneck is %s, want the slower stage", c.Bottleneck.Node)
	}
	if c.Compute != 9*time.Millisecond {
		t.Errorf("work is %v, want the stages summed", c.Compute)
	}
	if c.Total != 10*time.Millisecond {
		t.Errorf("T_circuit is %v, want the median round trip", c.Total)
	}
	if c.InFlight != time.Millisecond {
		t.Errorf("in flight is %v, want the round trip less the work", c.InFlight)
	}

	if got, want := c.PerUser(), 100.0; got != want {
		t.Errorf("per-user rate %.1f, want %.1f from a 10ms circuit", got, want)
	}
	if got, want := c.Ceiling(), 1000.0/6; got < want-0.01 || got > want+0.01 {
		t.Errorf("ceiling %.1f, want %.1f from a 6ms bottleneck", got, want)
	}
}

// A session that formed and never generated anything must say so rather than
// reporting zeros as though they were measurements.
func TestDecodeCircuitOnASessionThatNeverDecoded(t *testing.T) {
	c := DecodeCircuit([]Hop{
		{Request: "pipeline", Phase: PhaseAlign, RoundTrip: 3 * time.Millisecond},
	})
	if c.Hops != 0 || c.Total != 0 {
		t.Fatalf("reported %d hops and a %v circuit for a session with no decode", c.Hops, c.Total)
	}
	if c.PerUser() != 0 || c.Ceiling() != 0 {
		t.Errorf("reported a rate for a session that produced no tokens")
	}
}

// The first token is not one circuit. The prompt is processed in chunks and
// every chunk crosses the whole ring, so a caller waits for all of them before
// the first token's own circuit even begins -- and on a ring whose edges cost
// tens of milliseconds that is most of the wait.
func TestTheFirstTokenCostsPrefillAsWellAsItsOwnCircuit(t *testing.T) {
	ms := func(n int) time.Duration { return time.Duration(n) * time.Millisecond }

	hops := []Hop{
		// Two prefill chunks, two hops each: a ring of two nodes.
		{Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(40)},
		{Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(40)},
		{Phase: PhasePrefill, Chunk: 1, Token: NoIndex, RoundTrip: ms(40)},
		{Phase: PhasePrefill, Chunk: 1, Token: NoIndex, RoundTrip: ms(40)},
		// The first token, then a later one that must not be counted.
		{Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(25)},
		{Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(25)},
		{Phase: PhaseDecode, Token: 1, Chunk: NoIndex, RoundTrip: ms(25)},
		{Phase: PhaseDecode, Token: 1, Chunk: NoIndex, RoundTrip: ms(25)},
		// Alignment carries no work and belongs to neither.
		{Phase: PhaseAlign, Token: NoIndex, Chunk: NoIndex, RoundTrip: ms(500)},
	}

	ft := TimeToFirstToken(hops)

	if ft.Chunks != 2 {
		t.Errorf("counted %d prefill chunks, want 2", ft.Chunks)
	}
	if ft.Prefill != ms(160) {
		t.Errorf("prefill cost %v, want 160ms — every chunk crosses every edge", ft.Prefill)
	}
	if ft.Decode != ms(50) {
		t.Errorf("the first token's circuit cost %v, want 50ms — token 1 must not be counted", ft.Decode)
	}
	if ft.Total != ms(210) {
		t.Errorf("time to first token %v, want 210ms", ft.Total)
	}
}

// The first token a request generates is numbered after the prompt, so a
// request whose prompt is five tokens generates token five.
//
// Looking for token zero found the first token of no request at all: it matched
// nothing, contributed nothing, and left every reported wait short by one whole
// circuit -- around 300ms on this ring, against a real wait of 1.4 seconds. It
// was invisible because prefill alone is still a plausible-looking number.
func TestFirstTokenFindsTheFirstGeneratedTokenNotTokenZero(t *testing.T) {
	ms := func(n int) time.Duration { return time.Duration(n) * time.Millisecond }

	// A four-token prompt: generation starts at index 4, as the runner numbers
	// it and as a real trace records it.
	hops := []Hop{
		{Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(300)},
		{Phase: PhaseDecode, Token: 4, Chunk: NoIndex, RoundTrip: ms(305)},
		{Phase: PhaseDecode, Token: 5, Chunk: NoIndex, RoundTrip: ms(300)},
		{Phase: PhaseDecode, Token: 6, Chunk: NoIndex, RoundTrip: ms(300)},
	}

	ft := TimeToFirstToken(hops)

	if ft.Decode != ms(305) {
		t.Errorf("first token's circuit %v, want 305ms — token 4 is the first generated", ft.Decode)
	}
	if ft.Total != ms(605) {
		t.Errorf("time to first token %v, want 605ms — prefill plus one circuit, not prefill alone", ft.Total)
	}
}

// A session that answered without prefill spans -- a cached prompt, or a
// recording that began mid-request -- should report what it knows rather than
// inventing a prefill it did not see.
func TestFirstTokenWithoutPrefillIsJustTheCircuit(t *testing.T) {
	ms := func(n int) time.Duration { return time.Duration(n) * time.Millisecond }
	ft := TimeToFirstToken([]Hop{
		{Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(30)},
	})
	if ft.Chunks != 0 || ft.Prefill != 0 {
		t.Errorf("invented %d chunks and %v of prefill", ft.Chunks, ft.Prefill)
	}
	if ft.Total != ms(30) {
		t.Errorf("total %v, want 30ms", ft.Total)
	}

	// Nothing here vouched for these hops being one request, because no prompt
	// was seen to segment them by.
	if ft.Sound() {
		t.Errorf("called a decode-only trace a sound measurement of one wait")
	}
}

// Time to first token is a property of one request, and summing a session's
// worth of them is not a longer wait -- it is not a wait at all.
//
// This is the test that was missing. A sweep recorded five answers into one
// trace, the summariser added their prefills together, and the result was 31.6
// seconds for a session whose slowest answer began in 2.6. The figure was
// wrong by an order of magnitude and looked entirely plausible next to a
// genuinely slow ring.
func TestFirstTokenRefusesToAddUpAWholeSession(t *testing.T) {
	ms := func(n int) time.Duration { return time.Duration(n) * time.Millisecond }

	one := []Hop{
		{Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(40)},
		{Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(25)},
		{Phase: PhaseDecode, Token: 1, Chunk: NoIndex, RoundTrip: ms(25)},
	}

	// What the caller of a single request waited for.
	if ft := TimeToFirstToken(one); ft.Total != ms(65) || !ft.Sound() || ft.Requests != 1 {
		t.Fatalf("one request: total %v, requests %d, sound %v; want 65ms, 1, true",
			ft.Total, ft.Requests, ft.Sound())
	}

	// The same session run three times over, as a node's trace file holds it.
	var session []Hop
	for range 3 {
		session = append(session, one...)
	}

	ft := TimeToFirstToken(session)

	if ft.Requests != 3 {
		t.Errorf("counted %d requests in a three-answer session", ft.Requests)
	}
	if ft.Sound() {
		t.Errorf("reported a three-request sum as a sound time to first token")
	}
	if ft.Total != ms(65) {
		t.Errorf("total %v, want the first request's 65ms — not %v for all three",
			ft.Total, ms(195))
	}
}

// When hops carry the request they belong to, that is what segments them --
// not an inference from chunk numbering.
//
// The distinction matters for the case the inference cannot handle: two
// requests interleaved, as they are whenever more than one client is served at
// once. Chunk indices from concurrent requests arrive mixed together and no
// ordering rule recovers them; the name does.
func TestFirstTokenSegmentsByRequestNameWhenThereIsOne(t *testing.T) {
	ms := func(n int) time.Duration { return time.Duration(n) * time.Millisecond }

	hops := []Hop{
		{Request: "a", Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(40)},
		{Request: "b", Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(90)},
		{Request: "a", Phase: PhasePrefill, Chunk: 1, Token: NoIndex, RoundTrip: ms(40)},
		{Request: "b", Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(90)},
		{Request: "a", Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(25)},
		{Request: "a", Phase: PhaseDecode, Token: 1, Chunk: NoIndex, RoundTrip: ms(25)},
	}

	ft := TimeToFirstToken(hops)

	if ft.Requests != 2 {
		t.Errorf("counted %d requests, want 2", ft.Requests)
	}
	if ft.Sound() {
		t.Errorf("two interleaved requests reported as one sound measurement")
	}
	// Request "a" only: 40+40 of prefill and its own first token, with none of
	// b's 90ms hops mixed in.
	if ft.Prefill != ms(80) || ft.Decode != ms(25) || ft.Total != ms(105) {
		t.Errorf("got prefill %v decode %v total %v; want 80ms, 25ms, 105ms — b leaked in",
			ft.Prefill, ft.Decode, ft.Total)
	}

	// Parse groups by request, so the ordinary path is sound without the
	// caller having to think about it.
	sum := &Summary{Request: "a", Hops: []Hop{hops[0], hops[2], hops[4], hops[5]}}
	if got := sum.FirstToken(); !got.Sound() || got.Total != ms(105) {
		t.Errorf("one request's summary: total %v sound %v; want 105ms, true",
			got.Total, got.Sound())
	}
}

// A name is only as good as whatever wrote it, so the shape of the stream is
// checked even when every hop is named.
//
// This is the case that actually occurred. Traces recorded before the recorder
// was per-request stamped every hop with the constant "pipeline"; a guard that
// trusted the name read a whole session as one request and blessed a figure
// twelve times too large. The guard cannot depend on the thing that failed.
func TestFirstTokenDistrustsAConstantRequestName(t *testing.T) {
	ms := func(n int) time.Duration { return time.Duration(n) * time.Millisecond }

	// Five answers in a row, every hop labelled with the node's name, as a real
	// trace file held them.
	var session []Hop
	for range 5 {
		session = append(session,
			Hop{Request: "pipeline", Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(40)},
			Hop{Request: "pipeline", Phase: PhasePrefill, Chunk: 0, Token: NoIndex, RoundTrip: ms(40)},
			Hop{Request: "pipeline", Phase: PhaseDecode, Token: 0, Chunk: NoIndex, RoundTrip: ms(25)},
			Hop{Request: "pipeline", Phase: PhaseDecode, Token: 1, Chunk: NoIndex, RoundTrip: ms(25)},
		)
	}

	ft := TimeToFirstToken(session)

	if ft.Requests != 5 {
		t.Errorf("counted %d requests behind one constant name, want 5", ft.Requests)
	}
	if ft.Sound() {
		t.Errorf("trusted a constant name and called five answers one wait")
	}
	if ft.Total != ms(105) {
		t.Errorf("total %v, want the first answer's 105ms — not %v for all five",
			ft.Total, ms(525))
	}
}

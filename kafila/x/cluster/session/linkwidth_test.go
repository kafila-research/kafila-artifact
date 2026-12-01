package session

import (
	"net"
	"testing"
	"time"

	"github.com/kafila-research/protocol/reach"
)

// measuredRing is n permissive members with every pair measured: each edge
// costs oneWay milliseconds and carries bytesPerSec, except where narrow names
// an edge, which is given its own link.
func measuredRing(n int, oneWay, bytesPerSec float64, narrow map[[2]int]Link) []Member {
	ms := make([]Member, n)
	for i := range ms {
		ms[i] = member(i, reach.ClassPermissive)
		ms[i].Links = map[string]Link{}
	}
	for i := range ms {
		for j := range ms {
			if i == j {
				continue
			}
			l := Link{Direct: true, OneWayMs: oneWay, BytesPerSec: bytesPerSec}
			if nl, ok := narrow[[2]int{min(i, j), max(i, j)}]; ok {
				l = nl
			}
			ms[i].Links[ms[j].PeerID] = l
		}
	}
	return ms
}

func adjacent(ring []Member, a, b int) bool {
	for i := range ring {
		x, y := ring[i].ID, ring[(i+1)%len(ring)].ID
		if (x == a && y == b) || (x == b && y == a) {
			return true
		}
	}
	return false
}

// An edge is priced for the bytes it carries where its throughput was
// measured, and by its latency alone where it was not.
func TestAnEdgeIsPricedForTheBytesItCarries(t *testing.T) {
	ms := measuredRing(2, 10, 50_000, nil)
	if got := LinkCostAt(ms[0], ms[1], 0); got != 10 {
		t.Errorf("an empty message costs %.1f ms, want the latency, 10", got)
	}
	if got, want := LinkCostAt(ms[0], ms[1], 100_000), 10+2000.0; got != want {
		t.Errorf("100 kB at 50 kB/s costs %.1f ms, want %.1f", got, want)
	}
	unmeasured := measuredRing(2, 10, 0, nil)
	if got := LinkCostAt(unmeasured[0], unmeasured[1], 100_000); got != 10 {
		t.Errorf("an edge of unknown width costs %.1f ms for 100 kB, want its latency alone", got)
	}
}

// One edge short but narrow: at 1 MB/s and 5 ms, one 16 KiB position costs
// 21 ms against 53 ms on the others, so ordered for one position it is the
// cheapest edge in the ring and is used; nine positions cost 152 ms against
// 80, so ordered for a verify round it is kept out. (The Tier B edge, at about
// 50 kB/s, is dear even at one position, which ordering by bytes now sees.)
func TestAVerifyingRingKeepsItsWidestMessagesOffANarrowEdge(t *testing.T) {
	narrow := map[[2]int]Link{{0, 2}: {Direct: true, OneWayMs: 5, BytesPerSec: 1_000_000}}
	ms := measuredRing(5, 50, 5_000_000, narrow)

	plain := OrderAt(ms, false, positionBytes(8192))
	if !adjacent(plain.Members, 0, 2) {
		t.Fatalf("ordered for one position, the short edge 0-2 should be used: %v", ringNames(plain.Members))
	}
	verify := OrderAt(ms, false, 9*positionBytes(8192))
	if adjacent(verify.Members, 0, 2) {
		t.Errorf("ordered for a verify round, the 1 MB/s edge 0-2 is still in the ring: %v", ringNames(verify.Members))
	}
	if verify.StepCost <= verify.Cost {
		t.Errorf("the step cost %.0f ms should exceed the latency %.0f ms when bytes are priced", verify.StepCost, verify.Cost)
	}
}

// An edge as narrow as the one Tier B's planner chose, about 50 kB/s, is kept
// out of the ring even by a session that will not draft: one position costs
// more than its short latency saves.
func TestAnEdgeAsNarrowAsTierBsIsAvoidedEvenWithoutDrafting(t *testing.T) {
	narrow := map[[2]int]Link{{0, 2}: {Direct: true, OneWayMs: 5, BytesPerSec: 50_000}}
	ms := measuredRing(5, 50, 5_000_000, narrow)
	if r := OrderAt(ms, false, positionBytes(8192)); adjacent(r.Members, 0, 2) {
		t.Errorf("the 50 kB/s edge 0-2 is in a ring ordered for one position: %v", ringNames(r.Members))
	}
	if r := OrderAt(ms, false, 0); !adjacent(r.Members, 0, 2) {
		t.Errorf("by latency alone the short edge 0-2 should be used, as it was on Tier B: %v", ringNames(r.Members))
	}
}

// Where no throughput was measured, ordering for a verify round changes
// nothing: there is no width to price, and nothing is invented.
func TestWithoutMeasuredWidthsOrderingIsUnchanged(t *testing.T) {
	ms := measuredRing(6, 40, 0, map[[2]int]Link{{1, 4}: {Direct: true, OneWayMs: 3}})
	a, b := OrderAt(ms, false, 0), OrderAt(ms, false, 9*positionBytes(8192))
	if ringNames(a.Members) != ringNames(b.Members) || a.Cost != b.Cost || b.StepCost != b.Cost {
		t.Errorf("unmeasured widths changed the ring: %v (%.0f ms) against %v (%.0f/%.0f ms)",
			ringNames(a.Members), a.Cost, ringNames(b.Members), b.Cost, b.StepCost)
	}
}

// A ring is ordered for a verify round only where the session may draft.
func TestOnlyASessionThatMayDraftIsOrderedForVerifyRounds(t *testing.T) {
	if got, want := stepBytes(8192, Policy{}), positionBytes(8192); got != want {
		t.Errorf("a session with no drafter sends %.0f bytes a step, want one position's %.0f", got, want)
	}
	drafting := Policy{Drafters: []Drafter{small}}
	if got, want := stepBytes(8192, drafting), float64(1+verifyDepth)*positionBytes(8192); got != want {
		t.Errorf("a session that may draft is ordered for %.0f bytes, want %.0f", got, want)
	}
	drafting.DraftDepth = 3
	if got, want := stepBytes(8192, drafting), 4*positionBytes(8192); got != want {
		t.Errorf("a fixed depth of 3 is ordered for %.0f bytes, want %.0f", got, want)
	}
}

// Deep drafts are worth less on a ring whose edges are narrow, because every
// drafted position crosses every edge in the verify round.
func TestDeepDraftsAreWorthLessOnANarrowRing(t *testing.T) {
	caps := []Capacity{{PerBlock: 470, Overhead: 30, HeadCost: 1400}, {PerBlock: 470, Overhead: 30}}
	sizes := []int{17, 19}
	d := observed(small, 0.85, 0.8)
	wideRate, wide := rateWith(caps, sizes, 0, 200_000, 0, d, 3900, 1)
	narrowRate, narrow := rateWith(caps, sizes, 0, 200_000, 300_000, d, 3900, 1)
	if narrow >= wide || narrowRate >= wideRate {
		t.Errorf("at 300 ms a position the planner assumes depth %d (%.2f tok/s), against %d (%.2f) on a wide ring",
			narrow, narrowRate, wide, wideRate)
	}
	if r, g := rateWith(caps, sizes, 0, 200_000, 0, d, 3900, 1); r != wideRate || g != wide {
		t.Errorf("rateWith at no per-position cost is not rate")
	}
}

// One position more across a ring costs its bytes through every edge whose
// width was measured.
func TestAPositionCostsItsBytesThroughEveryMeasuredEdge(t *testing.T) {
	ms := measuredRing(4, 20, 1_000_000, nil)
	if got, want := RingPerPosition(ms, 8192), 4*positionBytes(8192)/1_000_000*1e3; got < want*0.999 || got > want*1.001 {
		t.Errorf("one position costs %.3f ms round four 1 MB/s edges, want %.3f", got, want)
	}
	if got := RingPerPosition(measuredRing(4, 20, 0, nil), 8192); got != 0 {
		t.Errorf("unmeasured edges charge %.3f ms a position, want none", got)
	}
}

// The probe's bulk echo reports a throughput for a path that carried it.
func TestABulkEchoMeasuresThroughput(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go serveEcho(ln)
	conn, err := net.Dial("tcp", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	rtt, err := leastRoundTrip(conn, echoSamples, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bulkThroughput(conn, bulkEchoBytes, rtt, 5*time.Second); err != nil {
		t.Errorf("a bulk echo over loopback failed: %v", err)
	}
	// The path still echoes afterwards: the bulk echo read back all it sent.
	if _, err := leastRoundTrip(conn, 2, 5*time.Second); err != nil {
		t.Errorf("the path is out of step after a bulk echo: %v", err)
	}
}

func ringNames(ring []Member) string {
	s := ""
	for _, m := range ring {
		s += m.Capability.Name + " "
	}
	return s
}

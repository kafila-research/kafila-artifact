package mlxrunner

import (
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/sample"
)

// historyDrafter is a drafter that only keeps a request's committed stream.
type historyDrafter struct{ opened []*historySession }

func (d *historyDrafter) open([]any, *sample.Sampler) draftSession {
	s := &historySession{}
	d.opened = append(d.opened, s)
	return s
}
func (*historyDrafter) draftLimit() int { return 0 }

type historySession struct {
	history []int32
	closed  bool
}

func (*historySession) propose(*mlx.Array, int) *draftCandidates { return nil }

func (*historySession) committed(*mlx.Array, *mlx.Array, int, []batch.MediaItem) {}

func (*historySession) settle(*mlx.Array) {}

func (s *historySession) close() { s.closed = true }

func (s *historySession) committedStream() []int32 { return s.history }

func (s *historySession) adopt(stream []int32) { s.history = slices.Clone(stream) }

// specWith is a speculation drafting with d that records the trials its
// requests judged into trials.
func specWith(d drafter, trials *int64) *speculation {
	s := &speculation{r: &Runner{}, drafter: d, depth: newDepthController()}
	s.record = func(t session.Tally) { *trials += t.Trials }
	return s
}

// A request drafting when the head lets go of its drafter moves to the next
// one at its next round: with everything it committed, its count of the old
// drafter handed to the old drafter's record, and counted among the requests
// the new one's depth controller serves.
func TestARequestFollowsTheHeadToItsNextDrafter(t *testing.T) {
	var oldTrials, newTrials int64
	d1, d2 := &historyDrafter{}, &historyDrafter{}
	old, next := specWith(d1, &oldTrials), specWith(d2, &newTrials)
	s := old.open(Request{}, nil)
	s.drafter.(*historySession).history = []int32{1, 2, 3}
	s.stats.agreed, s.stats.trials = 5, 6

	old.retired.Store(true)
	s.follow()
	if s.spec != old || s.limit != 0 {
		t.Fatal("moved, or kept drafting, before the head held another drafter")
	}

	next.depth.scheduled = 3
	old.successor.Store(next)
	s.follow()
	if s.spec != next {
		t.Fatal("did not move to the drafter the head now holds")
	}
	if got := s.drafter.(*historySession).history; !slices.Equal(got, []int32{1, 2, 3}) {
		t.Errorf("the new drafter holds %v of the request, want [1 2 3]", got)
	}
	if !d1.opened[0].closed {
		t.Error("the old drafter's session was not closed")
	}
	if oldTrials != 6 || s.stats.trials != 0 {
		t.Errorf("the old drafter was credited %d trials, and %d are still counted, want 6 and 0", oldTrials, s.stats.trials)
	}
	if old.depth.inFlight != 0 || next.depth.inFlight != 1 {
		t.Errorf("in flight: %d on the old drafter, %d on the new, want 0 and 1", old.depth.inFlight, next.depth.inFlight)
	}
	if s.limit != 3 {
		t.Errorf("drafts %d deep on the new drafter, want what its controller scheduled, 3", s.limit)
	}
	s.close()
	if next.depth.inFlight != 0 || newTrials != 0 {
		t.Errorf("after closing: %d in flight, %d trials credited to the new drafter, want 0 and 0", next.depth.inFlight, newTrials)
	}
}

// A drafter let go of while another loads, and that one let go of in turn,
// leaves its requests to follow both moves at once.
func TestARequestFollowsAChainOfMoves(t *testing.T) {
	var trials int64
	a, b, c := specWith(&historyDrafter{}, &trials), specWith(&historyDrafter{}, &trials), specWith(&historyDrafter{}, &trials)
	s := a.open(Request{}, nil)
	a.retired.Store(true)
	a.successor.Store(b)
	b.retired.Store(true)
	b.successor.Store(c)
	s.follow()
	if s.spec != c || c.depth.inFlight != 1 || a.depth.inFlight != 0 || b.depth.inFlight != 0 {
		t.Errorf("ended on the wrong drafter or miscounted: %d %d %d in flight", a.depth.inFlight, b.depth.inFlight, c.depth.inFlight)
	}
	s.close()
}

// Retiring leaves new requests undrafted until the next drafter is attached,
// and the next one learns the ring from where the last left off.
func TestRetiringLeavesTheRingKnown(t *testing.T) {
	r := &Runner{}
	old := specWith(&historyDrafter{}, new(int64))
	old.depth.lap, old.depth.plain, old.depth.ring, old.depth.serve = 150*time.Millisecond, true, 153, 20
	old.depth.step, old.depth.hit = 9.6, 0.7
	r.spec = old
	r.RetireDrafter()
	if r.spec != nil || !old.retired.Load() || len(r.retired) != 1 {
		t.Fatal("retiring left the drafter attached")
	}
	next := newDepthController()
	next.inherit(old.depth)
	if next.lap != old.depth.lap || !next.plain || next.ring != 153 || next.serve != 20 {
		t.Errorf("the next drafter did not learn the ring: %+v", next)
	}
	if next.step != 0 || next.hit != 0 {
		t.Error("the next drafter took over what depends on the old one")
	}
}

// The head moves only when the same drafter has paid better several times in
// a row, and not before the one it holds has paid for the last move.
func TestTheHeadMovesOnlyOnASteadyLead(t *testing.T) {
	start := time.Now()
	sw := &switcher{held: "small", moved: start}
	at := func(d time.Duration) time.Time { return start.Add(d) }

	// A lead that comes and goes is never acted on.
	for i, want := range []string{"large", "small", "large", "large", "small"} {
		if sw.due(want, at(2*time.Minute+time.Duration(i)*switchEvery)) {
			t.Fatalf("moved to %q on a lead that did not hold", want)
		}
	}
	// A steady lead is, on its switchAgree'th reconsideration.
	for i := 1; i <= switchAgree; i++ {
		if got := sw.due("large", at(3*time.Minute+time.Duration(i)*switchEvery)); got != (i == switchAgree) {
			t.Fatalf("reconsideration %d of a steady lead: moving %v", i, got)
		}
	}

	// Having just moved, and a move having taken 5 s, the head holds on for
	// twenty times that before it will move again.
	sw.held, sw.moved, sw.moveTook = "large", at(4*time.Minute), 5*time.Second
	for i := 1; i <= switchAgree+3; i++ {
		if sw.due("small", at(4*time.Minute+time.Duration(i)*switchEvery)) {
			t.Fatalf("moved back %s after the last move, within its payback", time.Duration(i)*switchEvery)
		}
	}
	if !sw.due("small", at(4*time.Minute+switchPayback*5*time.Second)) {
		t.Error("did not move once the last move was paid for and the lead held")
	}
}

// The drafter held is priced by what this session measured of it once there
// is enough to trust; until then, and for the others, by the audition or plan.
func TestTheHeldDrafterIsPricedByWhatItDid(t *testing.T) {
	sw := &switcher{
		switching: &switching{worth: map[string]session.Auditioned{
			"small": {Drafter: session.Drafter{Name: "small", Observed: &session.Observed{Accept: 0.75, Hit: 0.5}}, StepUS: 5000},
			"large": {Drafter: session.Drafter{Name: "large", Observed: &session.Observed{Accept: 0.84, Hit: 0.7}}, StepUS: 9600},
		}},
		live: map[string]session.Tally{
			"small": {Agreed: 150, Trials: session.MinTrials - 1},
			"large": {Agreed: 640, Trials: 1000, Hits: 300, Tries: 500, StepMicros: 1_200_000, Steps: 100},
		},
	}
	byName := map[string]session.Auditioned{}
	for _, w := range sw.priced() {
		byName[w.Drafter.Name] = w
	}
	if w := byName["small"]; w.Drafter.Observed.Accept != 0.75 || w.StepUS != 5000 {
		t.Errorf("priced on too few trials: %+v", w)
	}
	if w := byName["large"]; w.Drafter.Observed.Accept != 0.64 || w.Drafter.Observed.Hit != 0.6 || w.StepUS != 12_000 {
		t.Errorf("not priced by what it did: accept %.2f hit %.2f step %.0f", w.Drafter.Observed.Accept, w.Drafter.Observed.Hit, w.StepUS)
	}
	if got := sw.worth["large"].Drafter.Observed.Accept; got != 0.84 {
		t.Errorf("pricing overwrote what the audition said: %.2f", got)
	}
}

// A plan held to its drafter, or leaving the head nothing to move between,
// does not switch; otherwise the head starts from what the plan measured.
func TestSwitchingFollowsThePlan(t *testing.T) {
	plan := session.Plan{Drafter: "small", Drafting: []session.Considered{
		{Drafter: "small", Rule: "measured", StepMS: 5, Accept: 0.75, Hit: 0.5},
		{Drafter: "large", Rule: "measured", StepMS: 9.6, Accept: 0.84, Hit: 0.7},
		{Drafter: "absent", Rule: "measured", StepMS: 1, Accept: 0.5},
	}}
	onDisk := map[string]string{"small": "s", "large": "l"}
	if newSwitching(plan, nil) != nil {
		t.Error("switching with nothing on disk")
	}
	held := plan
	held.HoldDrafter = true
	if newSwitching(held, onDisk) != nil {
		t.Error("switching where the plan holds its drafter")
	}
	sw := newSwitching(plan, onDisk)
	if sw == nil || len(sw.worth) != 2 || sw.worth["large"].StepUS != 9600 || sw.worth["large"].Drafter.Observed.Accept != 0.84 {
		t.Errorf("did not start from the plan's measurements: %+v", sw)
	}
}

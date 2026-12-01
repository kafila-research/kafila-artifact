package session

import (
	"math"
	"path/filepath"
	"testing"
)

// Counts from different requests and machines add up per pair, and a rate is
// only reported once there are enough of them.
func TestTalliesAddUpPerPair(t *testing.T) {
	var ts Tallies
	ts = ts.Add(Tally{Drafter: "d", Target: "m", Agreed: 100, Trials: 140, Hits: 30, Tries: 40})
	if ts.Observed("d", "m") != nil {
		t.Error("140 judged tokens were trusted")
	}
	ts = ts.Merge(Tallies{
		{Drafter: "d", Target: "m", Agreed: 100, Trials: 140, Hits: 30, Tries: 40},
		{Drafter: "d", Target: "other", Agreed: 1, Trials: 1000},
	})
	o := ts.Observed("d", "m")
	if o == nil {
		t.Fatal("280 judged tokens were not trusted")
	}
	if math.Abs(o.Accept-200.0/280) > 1e-9 || math.Abs(o.Hit-0.75) > 1e-9 {
		t.Errorf("observed %+v", *o)
	}
	if ts.Observed("d", "unknown") != nil || len(ts) != 2 {
		t.Errorf("pairs mixed: %+v", ts)
	}
}

// What one session saved is what the next reads, and no file is no counts.
func TestTalliesSurviveAFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "drafting.json")
	if ts, err := LoadTallies(path); err != nil || ts != nil {
		t.Fatalf("a missing file gave %v (%v)", ts, err)
	}
	want := Tallies{{Drafter: "d", Target: "m", Agreed: 300, Trials: 400}}
	if err := want.Save(path); err != nil {
		t.Fatal(err)
	}
	got, err := LoadTallies(path)
	if err != nil || len(got) != 1 || got[0] != want[0] {
		t.Errorf("read back %v (%v)", got, err)
	}
}

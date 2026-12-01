package mlxrunner

import (
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/session"
)

// A round that accepts m of its drafts and then rejects one judged m+1 tokens;
// one that accepts them all judged only those; and positions held out past an
// accepted end of sequence were not judged at all.
func TestRoundsCountAgreementsAndTrials(t *testing.T) {
	s := &speculationSession{}
	s.endRound(4, 2, 4)
	s.endRound(4, 4, 4)
	s.endRound(3, 3, 2)
	if s.stats.agreed != 2+4+2 || s.stats.trials != 3+4+2 {
		t.Errorf("agreed %d of %d, want 8 of 9", s.stats.agreed, s.stats.trials)
	}
}

// Each request's counts add to the machine's file under the pair's names.
func TestRequestsAccumulateInTheMachinesFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "drafting.json")
	t.Setenv("KAFILA_DRAFTING", path)
	record := recordDrafting("qwen3-0.6b", "qwen3-8b")
	record(session.Tally{Agreed: 150, Trials: 200, Hits: 10, Tries: 20})
	record(session.Tally{Agreed: 150, Trials: 200, Hits: 10, Tries: 20})
	o := localTallies().Observed("qwen3-0.6b", "qwen3-8b")
	if o == nil || o.Accept != 0.75 || o.Hit != 0.5 {
		t.Errorf("the machine's file says %+v", o)
	}
}

// Production merges every member's counts; an experiment pins a file, or none.
func TestDraftingDataIsChosenNotAccumulated(t *testing.T) {
	counts := session.Tallies{{Drafter: "d", Target: "m", Agreed: 300, Trials: 400}}
	members := []session.Member{
		{Capability: session.Capability{Drafting: counts}},
		{Capability: session.Capability{Drafting: counts}},
	}
	if ts, err := draftingData("", members); err != nil || ts.Observed("d", "m") == nil || ts[0].Trials != 800 {
		t.Errorf("members' counts merged to %v (%v)", ts, err)
	}
	if ts, err := draftingData("none", members); err != nil || ts != nil {
		t.Errorf("none gave %v (%v)", ts, err)
	}
	path := filepath.Join(t.TempDir(), "pinned.json")
	if err := counts.Save(path); err != nil {
		t.Fatal(err)
	}
	if ts, err := draftingData(path, members); err != nil || len(ts) != 1 || ts[0].Trials != 400 {
		t.Errorf("a pinned file gave %v (%v), not only what it holds", ts, err)
	}
	if _, err := draftingData(filepath.Join(t.TempDir(), "missing.json"), members); err == nil {
		t.Error("a pinned file that is not there was taken as no counts")
	}
}

// A candidate carries what was seen of it against this target, and nothing
// seen against another.
func TestCandidatesCarryWhatWasSeenOfThem(t *testing.T) {
	target, _ := catalogue.ByName("qwen3-8b")
	seen := session.Tallies{
		{Drafter: "qwen3-0.6b", Target: "qwen3-8b", Agreed: 300, Trials: 400},
		{Drafter: "qwen3-1.7b", Target: "qwen3-14b", Agreed: 300, Trials: 400},
	}
	got, err := drafters(autoDrafters, target.Name, target.Spec(), 4, seen)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range got {
		switch {
		case d.Name == "qwen3-0.6b" && (d.Observed == nil || d.Observed.Accept != 0.75):
			t.Errorf("qwen3-0.6b carries %+v", d.Observed)
		case d.Name != "qwen3-0.6b" && d.Observed != nil:
			t.Errorf("%q carries %+v, seen against another target", d.Name, d.Observed)
		}
	}
}

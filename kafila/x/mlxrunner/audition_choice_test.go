package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
)

// A head hears only the drafters its plan names to audition, though it has
// others on disk: those were measured against the target by an earlier
// session, and hearing them again would only delay serving.
func TestAHeadHearsOnlyWhatThePlanNames(t *testing.T) {
	plan := session.Plan{Auditions: []string{"large"}}
	onDisk := map[string]string{"small": "local-small", "large": "local-large"}
	spec := nodeSpecFor(plan, session.Assignment{Head: true}, "target", "local-large", onDisk, 0)
	if len(spec.Auditions) != 1 || spec.Auditions["large"] != "local-large" {
		t.Errorf("auditions %v, want only large", spec.Auditions)
	}
	if len(spec.Drafters) != 2 {
		t.Errorf("drafters on disk %v, want both to move between", spec.Drafters)
	}
	if none := nodeSpecFor(session.Plan{}, session.Assignment{Head: true}, "target", "", onDisk, 0); none.Auditions != nil {
		t.Errorf("a plan naming no auditions hears %v", none.Auditions)
	}
}

// The drafters a head chooses among after an audition are those it heard, by
// what it heard, and those it has on disk that earlier sessions measured, by
// what they measured.
func TestTheChoiceWeighsWhatWasHeardAndWhatWasKnown(t *testing.T) {
	plan := session.Plan{Drafting: []session.Considered{
		{Drafter: "small", Accept: 0.75, Hit: 0.5, StepMS: 5},
		{Drafter: "large", Accept: 0.6, StepMS: 9},
		{Drafter: "elsewhere", Accept: 0.9, StepMS: 1}, // not on disk
		{Drafter: "unmeasured", StepMS: 3},
	}}
	onDisk := map[string]string{"small": "s", "large": "l", "unmeasured": "u"}
	known := knownDrafters(plan, onDisk)
	if len(known) != 2 || known["small"].StepUS != 5000 || known["small"].Drafter.Observed.Accept != 0.75 {
		t.Fatalf("known = %+v", known)
	}
	heard := []session.Auditioned{{Drafter: session.Drafter{Name: "large", Observed: &session.Observed{Accept: 0.8}}, StepUS: 8000}}
	all := withKnown(heard, known)
	if len(all) != 2 || all[0].Drafter.Name != "large" || all[0].Drafter.Observed.Accept != 0.8 || all[1].Drafter.Name != "small" {
		t.Errorf("chosen among %+v, want large as heard and small as known", all)
	}
}

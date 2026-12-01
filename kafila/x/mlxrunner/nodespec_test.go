package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
)

// Every member admits the number of requests the plan reserved cache for.
// Before this, the spec never carried it, so a session planned for twelve
// reserved twelve requests' cache and the runner admitted its default of four.
func TestEveryMemberAdmitsWhatThePlanReserved(t *testing.T) {
	plan := session.Plan{Concurrency: 12}
	for _, a := range []session.Assignment{{Head: true}, {}, {Tail: true}} {
		if got := nodeSpecFor(plan, a, "target", "", nil, 0).Concurrency; got != 12 {
			t.Errorf("assignment %+v admits %d, want the 12 the plan reserved for", a, got)
		}
	}
}

// Every member serves no longer a request than the plan reserved cache for,
// and the runner allows the less of that and the model's own maximum. It once
// allowed the model's maximum whatever --context said, so a long request grew
// its cache into memory the plan had given to something else.
func TestARequestIsNoLongerThanItsReservation(t *testing.T) {
	spec := nodeSpecFor(session.Plan{Context: 8192}, session.Assignment{Head: true}, "target", "", nil, 0)
	if spec.Context != 8192 {
		t.Errorf("spec carries context %d, want the 8192 the plan reserved for", spec.Context)
	}
	r := Runner{contextCap: spec.Context}
	if got := r.plannedContext(131072); got != 8192 {
		t.Errorf("runner allows %d tokens, want the planned 8192", got)
	}
	if got := r.plannedContext(4096); got != 4096 {
		t.Errorf("runner allows %d tokens, want the model's own 4096 where that is less", got)
	}
	if got := (&Runner{}).plannedContext(131072); got != 131072 {
		t.Errorf("an unplanned runner allows %d, want the model's maximum", got)
	}
}

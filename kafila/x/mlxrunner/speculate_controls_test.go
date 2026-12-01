package mlxrunner

import "testing"

// A fixed draft depth holds every round, whatever the controller learns: on
// a flat forward it would go deep and on a steep one shallow, and fixed it
// does neither. The depth opens the first request too, before any round.
func TestAFixedDraftDepthHoldsWhateverIsLearned(t *testing.T) {
	for _, regime := range []struct {
		name string
		cost func(width int) float64
	}{{"flat", bandwidthBoundCost}, {"steep", computeBoundCost}} {
		c := newDepthController()
		c.fix(3)
		if got := c.schedule(); got != 3 {
			t.Errorf("%s: the first request opens at depth %d, want 3", regime.name, got)
		}
		for step := range 400 {
			if d := c.next(); d != 3 {
				t.Fatalf("%s: round %d drafted %d, want the fixed 3", regime.name, step, d)
			}
			c.cost.observe(3, ms(regime.cost(4)))
			c.acc.observe(3, 2)
		}
		if got := c.schedule(); got != 3 {
			t.Errorf("%s: scheduled %d after learning, want 3", regime.name, got)
		}
	}
}

// A drafter that cannot draft as deep as the fixed depth drafts as deep as
// it can.
func TestAFixedDepthIsHeldToWhatTheDrafterCanDraft(t *testing.T) {
	c := newDepthController()
	c.fix(8)
	c.drafterLimit = 5
	if d := c.next(); d != 5 {
		t.Errorf("drafted %d with a drafter limited to 5, want 5", d)
	}
}

// Without controls the controller adapts and drafts ahead, as before.
func TestARunnerWithoutControlsAdapts(t *testing.T) {
	c := (&Runner{}).newDepth()
	if c.fixed != 0 || !c.preDrafts() {
		t.Errorf("a runner with no controls fixed depth %d, pre-drafting %v", c.fixed, c.preDrafts())
	}
}

// The plan's controls reach every controller the runner makes, including the
// one a switched drafter's speculation starts with, and survive what that
// controller inherits from the one it replaces.
func TestTheRunnersControlsReachEveryController(t *testing.T) {
	r := &Runner{draftDepth: 4, noPreDraft: true}
	retired := r.newDepth()
	retired.observeLap(ms(150))
	switched := r.newDepth()
	switched.inherit(retired)
	for name, c := range map[string]*depthController{"first": retired, "switched": switched} {
		if d := c.next(); d != 4 {
			t.Errorf("%s controller drafted %d, want the fixed 4", name, d)
		}
		if c.preDrafts() {
			t.Errorf("%s controller drafts ahead with pre-drafting off", name)
		}
	}
	if switched.lapEstimate() != ms(150) {
		t.Errorf("the switched controller lost the lap it inherited: %v", switched.lapEstimate())
	}
}

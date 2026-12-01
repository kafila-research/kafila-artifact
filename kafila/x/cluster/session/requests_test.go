package session

import "testing"

// fleet is three machines of equal speed and memory, uploading at the rates
// given, in bytes a second.
func fleet(uploads ...float64) []Member {
	ms := members(16<<30, 16<<30, 16<<30)
	for i := range ms {
		ms[i].Capability.Name = string(rune('a' + i))
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 100, 100
		ms[i].Capability.Upload = uploads[i]
	}
	return ms
}

func lastOf(t *testing.T, p Plan) string {
	t.Helper()
	a := p.Assignments[len(p.Assignments)-1]
	for _, m := range p.Members {
		if m.ID == a.MemberID {
			return m.Capability.Name
		}
	}
	t.Fatal("the last assignment names no member")
	return ""
}

// The ring runs whichever way serves a request faster, and with one machine
// uploading slowly that is the way that makes it the last: its upload then
// carries only each prompt chunk's final position back to the head. Nothing
// places it there by rule. The same uploads everywhere leave the ring as the
// ordering wrote it, and so does an upload nobody measured.
func TestTheRingRunsTheWayThatServesARequestFaster(t *testing.T) {
	spec := qwen()
	spec.Hidden = 2048
	const fast, slow = 2e6, 1e5

	for _, c := range []struct {
		name     string
		uploads  []float64
		last     string
		reversed bool
	}{
		{"the slow one is already last", []float64{fast, fast, slow}, "c", false},
		{"the slow one is next after the head", []float64{fast, slow, fast}, "b", true},
		{"every upload the same", []float64{fast, fast, fast}, "c", false},
		{"an upload nobody measured", []float64{fast, slow, 0}, "c", false},
	} {
		p, err := BuildPlanWith("m", spec, fleet(c.uploads...), Policy{Context: 2048})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if got := lastOf(t, p); got != c.last || p.Ordering.Reversed != c.reversed {
			t.Errorf("%s: last is %s (reversed %v), want %s (reversed %v)", c.name, got, p.Ordering.Reversed, c.last, c.reversed)
		}
	}
}

// A prompt is priced at the slowest upload carrying it, in eight bits where
// every machine reads them.
func TestAPromptIsPricedAtTheSlowestUploadCarryingIt(t *testing.T) {
	spec := qwen()
	spec.Hidden = 2048
	ring := fleet(2e6, 5e5, 1e5)
	got, ok := promptSeconds(ring, spec, 0)
	want := plannedPrompt * 2048 * 2 / 5e5 // the last (1e5) carries no prompt
	if !ok || got != want {
		t.Errorf("%v (%v), want %v", got, ok, want)
	}
	for i := range ring {
		ring[i].Capability.Wire = []string{"q8"}
	}
	if eight, _ := promptSeconds(ring, spec, 0); eight >= got*0.6 {
		t.Errorf("in eight bits a prompt took %v, against %v in bf16", eight, got)
	}
}

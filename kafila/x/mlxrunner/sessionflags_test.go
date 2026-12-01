package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
)

// TestAnUnknownBaselineIsRejected guards the one flag whose wrong value is
// silent.
//
// session.baseline switches on this string and falls through to an even split,
// so "momory" would divide evenly, serve real tokens, and be recorded as a
// memory-proportional cell. Every other flag here either parses or does not.
//
// The args deliberately omit --session: ExecuteSession is handed what follows
// it, and its flag set is ExitOnError, so an undefined flag would take the test
// binary down with it rather than returning.
func TestAnUnknownBaselineIsRejected(t *testing.T) {
	base := []string{"--host", "--model", "m", "--members", "2"}

	for _, bad := range []string{"momory", "even ", "Memory", "proportional"} {
		err := ExecuteSession(append(append([]string{}, base...), "--baseline", bad))
		if err == nil {
			t.Errorf("--baseline %q was accepted", bad)
			continue
		}
		if got := err.Error(); !contains(got, "unknown --baseline") {
			t.Errorf("--baseline %q failed for the wrong reason: %v", bad, got)
		}
	}

	// The accepted values must get past this check. They fail later, on
	// something unrelated, which is what shows the check let them through.
	for _, ok := range []string{"", "even", "memory"} {
		args := append([]string{}, base...)
		if ok != "" {
			args = append(args, "--baseline", ok)
		}
		if err := ExecuteSession(args); err != nil && contains(err.Error(), "unknown --baseline") {
			t.Errorf("--baseline %q was rejected", ok)
		}
	}
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

func TestCodeFromReadsACodeAsTyped(t *testing.T) {
	for _, typed := range []string{"ab3k7xq2", "AB3K 7XQ2", " ab3k-7xq2\n", "ab3k\t7xq2"} {
		if got := codeFrom(typed); got != "ab3k7xq2" {
			t.Errorf("codeFrom(%q) = %q", typed, got)
		}
	}
}

func TestShareOffersAFractionOfMemory(t *testing.T) {
	c := session.Capability{WorkingSet: 16 << 30}
	for _, tt := range []struct {
		level string
		want  int64
	}{
		// Less what a forward needs, which has to fit under the share too.
		{"light", 8<<30 - 512<<20},
		{"balanced", 12<<30 - (12<<30)/20},
		// Sharing all of it sets no ceiling but keeps the same margin, which
		// is what the head admits within (admissionBudget).
		{"all", 16<<30 - (16<<30)/20},
		{"", 16<<30 - (16<<30)/20},
	} {
		share, err := shareOf(tt.level)
		if err != nil {
			t.Fatal(err)
		}
		if got := offering(c, share).WorkingSet; got != tt.want {
			t.Errorf("--share %q offers %d, want %d", tt.level, got, tt.want)
		}
	}
	if _, err := shareOf("most"); err == nil {
		t.Error("an unknown level was accepted")
	}
}

// A machine in a session admits exactly what it offered the planner, at every
// share, and what it has parked off the device on top: past it, its owner's
// memory or a forward with no room; short of it, requests the plan made room
// for. A model served whole on one machine keeps the rule it always had.
func TestAdmissionKeepsToWhatWasOffered(t *testing.T) {
	const device = 16 << 30
	for _, level := range []string{"light", "balanced", "all"} {
		share, err := shareOf(level)
		if err != nil {
			t.Fatal(err)
		}
		// A share below all is held as a ceiling (offer); all of it is not.
		var within int64
		if share < 1 {
			within = int64(float64(device) * share)
		}
		offered := offering(session.Capability{WorkingSet: device}, share).WorkingSet
		if got := admissionBudget(device, within, 0, true); got != offered {
			t.Errorf("--share %s: admits %d of what it offered as %d", level, got, offered)
		}
		if within > 0 {
			if got := admissionBudget(device, within, 3<<30, true); got != offered+3<<30 {
				t.Errorf("--share %s with 3 GiB parked admits %d, want %d", level, got, offered+3<<30)
			}
		}
	}
	if got := admissionBudget(device, 0, 0, false); got != device*3/4 {
		t.Errorf("a whole model on one machine admits %d, want the old %d", got, device*3/4)
	}
}

// A group of one keeps its ring's link inside the machine; a member of a
// larger ring, or one the plan gave nothing, finds paths as before.
func TestARingOfOneIsAlone(t *testing.T) {
	one := session.Plan{Assignments: []session.Assignment{{MemberID: 3}}}
	two := session.Plan{Assignments: []session.Assignment{{MemberID: 3}, {MemberID: 4}}}
	if !alone(one, 3) {
		t.Error("the only member of a ring is not alone")
	}
	if alone(one, 4) || alone(two, 3) || alone(session.Plan{}, 3) {
		t.Error("alone where the ring has others, or none")
	}
}

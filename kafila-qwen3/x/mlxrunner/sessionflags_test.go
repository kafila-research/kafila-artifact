package mlxrunner

import "testing"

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

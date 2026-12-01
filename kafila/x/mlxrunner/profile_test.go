package mlxrunner

import (
	"strings"
	"testing"
)

// --profile refuses what it cannot time, before touching MLX: no model, or a
// model the catalogue does not know.
func TestProfileRefusesWhatItCannotTime(t *testing.T) {
	for _, c := range []struct{ model, want string }{
		{"", "needs --model"},
		{"no-such-model", "not in the catalogue"},
	} {
		_, err := profileMachine("m", c.model)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("--profile --model %q: %v, want an error saying %q", c.model, err, c.want)
		}
	}
}

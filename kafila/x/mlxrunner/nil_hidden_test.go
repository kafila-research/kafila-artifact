package mlxrunner

import (
	"strings"
	"testing"
)

// A model that returns no hidden state must fail the request, not the process.
//
// base.Model.Forward has no error to return, so a distributed model reports a
// circuit that did not come back by yielding nil -- and every model's Unembed
// takes that straight into a matmul on a nil receiver. A five-machine
// qwen3-32b session died exactly that way:
//
//	panic: runtime error: invalid memory address or nil pointer dereference
//	mlx.(*Array).Matmul(0x0, ...) <- nn.(*Linear).Forward <- qwen3.Unembed
//
// three frames from anything that knew a node had stopped answering. What the
// decoder does now is record it on the same err the step faults use, which
// next() already reports before touching anything sampled.
func TestANilHiddenStateFailsTheRequestRatherThanThePanicking(t *testing.T) {
	d := &pipelinedDecoder{sequence: "seq-1", position: 7}

	// What forward does when Forward yields nothing.
	d.err = nilHiddenError(d.sequence, d.position)

	got, err := d.next(0)
	if err == nil {
		t.Fatal("a decoder holding a failure reported success")
	}
	if got != nil {
		t.Errorf("returned %d results alongside the failure", len(got))
	}
	for _, want := range []string{"no hidden state", "seq-1", "ring did not answer"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not say %q; a node that stopped answering should be "+
				"named as such rather than surfacing as a nil", err, want)
		}
	}
}

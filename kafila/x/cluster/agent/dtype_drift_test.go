package agent

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// The wire format sizes a payload from the dtype name so that a node can
// validate a frame without linking an inference engine. That leaves two tables
// describing one format, and two tables drift.
//
// This is the guard. It fails a build rather than a session, because the
// symptom of drift is a frame that sizes wrongly — which looks like corruption
// on the wire, and gets debugged as a network fault.
func TestWireDTypeSizesMatchTheEngine(t *testing.T) {
	for _, name := range wire.DTypes() {
		want, ok := wire.ItemSize(name)
		if !ok {
			t.Fatalf("wire lists %q and then does not know it", name)
		}

		var d mlx.DType
		if err := json.Unmarshal([]byte(`"`+name+`"`), &d); err != nil {
			t.Errorf("%s: the engine cannot parse a name the wire format uses: %v", name, err)
			continue
		}
		if got := d.ItemSize(); got != want {
			t.Errorf("%s: wire says %d bytes, engine says %d", name, want, got)
		}
		if got := d.String(); got != name {
			t.Errorf("%s: the engine renders this dtype as %q, so a frame it writes would not be recognised", name, got)
		}
	}
}

// And the other direction: a dtype the engine can produce but the wire format
// cannot size would be written into a frame nobody can read.
func TestEveryEngineDTypeIsOnTheWire(t *testing.T) {
	for _, d := range []mlx.DType{
		mlx.DTypeBool, mlx.DTypeUint8, mlx.DTypeUint16, mlx.DTypeUint32, mlx.DTypeUint64,
		mlx.DTypeInt8, mlx.DTypeInt16, mlx.DTypeInt32, mlx.DTypeInt64,
		mlx.DTypeFloat16, mlx.DTypeFloat32, mlx.DTypeFloat64, mlx.DTypeBFloat16, mlx.DTypeComplex64,
	} {
		name := d.String()
		got, ok := wire.ItemSize(name)
		if !ok {
			t.Errorf("the engine can produce %s and the wire format cannot size it", name)
			continue
		}
		if got != d.ItemSize() {
			t.Errorf("%s: wire says %d bytes, engine says %d", name, got, d.ItemSize())
		}
	}
}

// A frame naming a dtype nobody knows has to be refused for that reason.
//
// It used to fall through: the engine's parser reports no error for an
// unrecognised name, so the check here never fired and the frame was rejected
// later for a payload-length mismatch — a true statement about the wrong thing,
// on a frame whose actual fault was its header.
func TestAFrameWithAnUnknownDTypeIsRefusedForThat(t *testing.T) {
	_, _, err := describe(wire.Request{
		DType:      "FLOAT32", // plausible, and not a name this format uses
		Shape:      []int{1, 8},
		SeqOffsets: []int32{0},
	}, make([]byte, 32))

	if err == nil {
		t.Fatal("accepted a frame naming a dtype the format does not have")
	}
	if got := err.Error(); !strings.Contains(got, "unknown dtype") {
		t.Errorf("refused for the wrong reason: %v", got)
	}
}

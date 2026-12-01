package wire

import (
	"errors"
	"fmt"
)

// A frame says what its payload is, and a receiver has to be able to act on
// that without knowing what computed it.
//
// The dtype travels as a name because the two ends may not share a build, a
// backend, or an accelerator — that is the point of a protocol. Sizing the
// payload from the name is therefore the wire format's own business, and
// keeping it here is what lets a node validate a frame without linking an
// inference engine.
//
// These names are the safetensors ones, which is also what MLX prints, so a
// frame is readable against the checkpoint it came from. The equivalence with
// the engine's own table is asserted by a test rather than assumed: two tables
// describing one format will otherwise drift, and the failure looks like
// corruption on the wire rather than a mismatch in code.

// itemSize is the width in bytes of one element of each dtype the format names.
var itemSize = map[string]int{
	"BOOL": 1,
	"U8":   1,
	"I8":   1,
	"U16":  2,
	"I16":  2,
	"F16":  2,
	"BF16": 2,
	"U32":  4,
	"I32":  4,
	"F32":  4,
	"U64":  8,
	"I64":  8,
	"F64":  8,
	"C64":  8,
}

// ItemSize is the width of one element of a named dtype, and whether the name
// is one this format knows.
//
// An unknown name is refused rather than defaulted. A zero width would size
// every payload at zero bytes and turn an unreadable frame into an apparently
// empty one, which is the kind of failure that is found much later and
// somewhere else.
func ItemSize(dtype string) (int, bool) {
	n, ok := itemSize[dtype]
	return n, ok
}

// DTypes is every name this format knows, for tests that check it against an
// engine's own table.
func DTypes() []string {
	out := make([]string, 0, len(itemSize))
	for d := range itemSize {
		out = append(out, d)
	}
	return out
}

// ValidateFrame checks a header against the payload that arrived with it.
//
// The check matters because a header and payload built from different tensors
// reinterpret as a well-formed array of wrong values — a fault that surfaces as
// bad output rather than as an error, on a machine other than the one that
// caused it. Refusing the frame is the only place it can still be attributed.
//
// It is here rather than beside an engine because every node must be able to
// make it, including one that holds no model at all.
func ValidateFrame(req Request, payload []byte) error {
	if len(req.SeqOffsets) == 0 {
		return errors.New("wire: request carries no sequence offsets")
	}

	width, known := ItemSize(req.DType)
	if !known {
		return fmt.Errorf("wire: unknown dtype %q", req.DType)
	}

	want, ok := PayloadSize(req.Shape, width)
	if !ok {
		return fmt.Errorf("wire: cannot size a %s payload of shape %v", req.DType, req.Shape)
	}
	if want != len(payload) {
		return fmt.Errorf("wire: shape %v of %s needs %d bytes, got %d",
			req.Shape, req.DType, want, len(payload))
	}
	return nil
}

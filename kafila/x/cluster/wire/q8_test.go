package wire

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

func bf16Payload(values []float32) []byte {
	out := make([]byte, 2*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint16(out[2*i:], floatToBF16(v))
	}
	return out
}

func bf16Values(payload []byte) []float32 {
	out := make([]float32, len(payload)/2)
	for i := range out {
		out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(payload[2*i:])) << 16)
	}
	return out
}

// A residual stream's values round to within half a step of their block's
// scale, and a block's one massive value, which would otherwise set that
// scale, comes back exactly.
func TestQ8RoundTripsWithinItsBlocksStep(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	n := 2048*3 + 17 // a partial last block too
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(rng.NormFloat64())
	}
	values[5] = 812.5 // a massive activation, as residual streams carry
	values[64*7+3] = -1400

	in := bf16Payload(values)
	enc, ok := EncodeQ8("BF16", in)
	if !ok {
		t.Fatal("bf16 not encoded")
	}
	if want := q8Size(n); len(enc) != want {
		t.Fatalf("encoded %d bytes, want %d", len(enc), want)
	}
	if ratio := float64(len(in)) / float64(len(enc)); ratio < 1.7 {
		t.Errorf("encoding saves only %.2fx", ratio)
	}
	out, err := DecodeQ8("BF16", enc, n)
	if err != nil {
		t.Fatal(err)
	}
	orig, got := bf16Values(in), bf16Values(out)
	if got[5] != orig[5] || got[64*7+3] != orig[64*7+3] {
		t.Errorf("massive values came back as %v and %v, want %v and %v", got[5], got[64*7+3], orig[5], orig[64*7+3])
	}
	for start := 0; start < n; start += q8Block {
		m := min(q8Block, n-start)
		big, bigAt := float32(0), 0
		for i := range m {
			if a := abs32(orig[start+i]); a > big || i == 0 {
				big, bigAt = a, i
			}
		}
		var rest float32
		for i := range m {
			if i != bigAt {
				rest = max(rest, abs32(orig[start+i]))
			}
		}
		// Half a step, plus bf16's own rounding of the result.
		tol := rest/127/2 + rest/128
		for i := range m {
			if d := abs32(got[start+i] - orig[start+i]); d > tol {
				t.Fatalf("value %d: %v came back %v, off by %v against %v", start+i, orig[start+i], got[start+i], d, tol)
			}
		}
	}
}

// Every float dtype a model computes in round-trips; anything else travels as
// it is.
func TestQ8EncodesFloatsOnly(t *testing.T) {
	for _, dtype := range []string{"BF16", "F16", "F32"} {
		write, width, _ := floatWriter(dtype)
		payload := make([]byte, 100*width)
		for i := range 100 {
			write(payload[i*width:], float32(i)-50)
		}
		enc, ok := EncodeQ8(dtype, payload)
		if !ok {
			t.Fatalf("%s not encoded", dtype)
		}
		out, err := DecodeQ8(dtype, enc, 100)
		if err != nil || len(out) != len(payload) {
			t.Fatalf("%s: %v, %d bytes", dtype, err, len(out))
		}
	}
	if _, ok := EncodeQ8("I32", make([]byte, 16)); ok {
		t.Error("integers were encoded")
	}
	if _, err := DecodeQ8("BF16", make([]byte, 10), 100); err == nil {
		t.Error("a short payload decoded")
	}
}

// A frame asked to travel compressed is encoded, says so, and decodes back to
// what its header describes.
func TestAFrameTravelsCompressedAndArrivesWhole(t *testing.T) {
	values := make([]float32, 4*64)
	for i := range values {
		values[i] = float32(i%17) / 4
	}
	payload := bf16Payload(values)
	req := Request{DType: "BF16", Shape: []int{1, 4, 64}, SeqOffsets: []int32{0}, Compress: EncodingQ8}

	sent := Encode(&req, payload)
	if req.Encoding != EncodingQ8 || len(sent) >= len(payload) {
		t.Fatalf("encoding %q, %d bytes from %d", req.Encoding, len(sent), len(payload))
	}
	got, err := Decode(&req, sent)
	if err != nil {
		t.Fatal(err)
	}
	if req.Encoding != "" {
		t.Error("a decoded frame still says it is encoded")
	}
	if err := ValidateFrame(req, got); err != nil {
		t.Fatalf("decoded frame does not validate: %v", err)
	}

	plain := Request{DType: "BF16", Shape: []int{1, 4, 64}}
	if out := Encode(&plain, payload); plain.Encoding != "" || len(out) != len(payload) {
		t.Error("a frame not asked to be compressed was")
	}
}

// Every float16 converts to float32 and back unchanged.
func TestHalfConversionRoundTrips(t *testing.T) {
	for h := range 1 << 16 {
		f := halfToFloat(uint16(h))
		if f != f { // NaN
			continue
		}
		if back := floatToHalf(f); back != uint16(h) {
			t.Fatalf("half %#04x -> %v -> %#04x", h, f, back)
		}
	}
}

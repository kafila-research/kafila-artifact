package wire

import (
	"encoding/binary"
	"fmt"
	"math"
)

// Activations in eight bits, for the links where bytes are the cost.
//
// A prompt chunk is the hidden state of every prompt position, and on a home
// connection its time on a link is its size over the sender's upload: in the
// first alpha a 592-token chunk spent tens of seconds crossing links that move
// a few hundred kilobytes a second. Halving the bytes halves that.
//
// The encoding is blockwise: every 64 values share one scale, so a block's
// rounding error is relative to its own range rather than the tensor's. A
// residual stream carries a few massive values in fixed channels, and one of
// those would otherwise set its block's scale and round the other 63 to
// almost nothing; so each block's largest value travels exactly, beside it,
// and the scale comes from the rest. That costs nine bytes a block, about 1.14
// bytes a value against bf16's two.
//
// Each block is
//
//	float32  scale, little endian
//	uint8    index of the block's largest magnitude
//	float32  that value, exactly
//	int8     one per value, the largest's slot zero
//
// and the last block is as long as what is left. The frame's DType and Shape
// still describe the tensor as decoded, which is what a receiver validates
// and forwards.

// EncodingQ8 names the encoding in a frame's Encoding and a member's
// capability.
const EncodingQ8 = "q8"

// Encodings are what this build can read.
func Encodings() []string { return []string{EncodingQ8} }

const (
	q8Block     = 64
	q8BlockHead = 9 // scale, index, exact value
)

// Q8BytesPerValue is what a value costs in the eight-bit encoding, against
// two in bf16.
const Q8BytesPerValue = 1 + float64(q8BlockHead)/q8Block

// q8Size is the encoded size of n values.
func q8Size(n int) int {
	blocks := (n + q8Block - 1) / q8Block
	return blocks*q8BlockHead + n
}

// EncodeQ8 encodes a payload of the named dtype, reporting false for a dtype
// it does not encode, in which case the payload should travel as it is.
func EncodeQ8(dtype string, payload []byte) ([]byte, bool) {
	read, width, ok := floatReader(dtype)
	if !ok || len(payload)%width != 0 {
		return nil, false
	}
	n := len(payload) / width
	out := make([]byte, 0, q8Size(n))
	block := make([]float32, q8Block)
	for start := 0; start < n; start += q8Block {
		m := min(q8Block, n-start)
		big, bigAt := float32(0), 0
		for i := range m {
			v := read(payload[(start+i)*width:])
			block[i] = v
			if a := abs32(v); a > big || i == 0 {
				big, bigAt = a, i
			}
		}
		var rest float32
		for i := range m {
			if i != bigAt {
				rest = max(rest, abs32(block[i]))
			}
		}
		scale := rest / 127
		out = binary.LittleEndian.AppendUint32(out, math.Float32bits(scale))
		out = append(out, byte(bigAt))
		out = binary.LittleEndian.AppendUint32(out, math.Float32bits(block[bigAt]))
		for i := range m {
			var q int8
			if i != bigAt && scale > 0 {
				q = int8(max(-127, min(127, math.Round(float64(block[i]/scale)))))
			}
			out = append(out, byte(q))
		}
	}
	return out, true
}

// DecodeQ8 restores a payload of n values of the named dtype.
func DecodeQ8(dtype string, encoded []byte, n int) ([]byte, error) {
	write, width, ok := floatWriter(dtype)
	if !ok {
		return nil, fmt.Errorf("wire: cannot decode %s into %s", EncodingQ8, dtype)
	}
	if want := q8Size(n); len(encoded) != want {
		return nil, fmt.Errorf("wire: %d %s values encode to %d bytes, got %d", n, dtype, want, len(encoded))
	}
	out := make([]byte, n*width)
	at := 0
	for start := 0; start < n; start += q8Block {
		m := min(q8Block, n-start)
		scale := math.Float32frombits(binary.LittleEndian.Uint32(encoded[at:]))
		bigAt := int(encoded[at+4])
		big := math.Float32frombits(binary.LittleEndian.Uint32(encoded[at+5:]))
		if bigAt >= m {
			return nil, fmt.Errorf("wire: a %s block names value %d of %d", EncodingQ8, bigAt, m)
		}
		at += q8BlockHead
		for i := range m {
			v := float32(int8(encoded[at+i])) * scale
			if i == bigAt {
				v = big
			}
			write(out[(start+i)*width:], v)
		}
		at += m
	}
	return out, nil
}

// Decode restores a frame's payload to the tensor its header describes,
// returning it unchanged when it travelled as it is.
func Decode(req *Request, payload []byte) ([]byte, error) {
	switch req.Encoding {
	case "":
		return payload, nil
	case EncodingQ8:
		n := 1
		for _, d := range req.Shape {
			n *= d
		}
		out, err := DecodeQ8(req.DType, payload, n)
		if err != nil {
			return nil, err
		}
		req.Encoding = ""
		return out, nil
	default:
		return nil, fmt.Errorf("wire: unknown encoding %q", req.Encoding)
	}
}

// Encode puts a frame's payload in the encoding its header asks links to use,
// leaving it as it is when there is none or the dtype is not one it encodes.
func Encode(req *Request, payload []byte) []byte {
	if req.Compress != EncodingQ8 || len(payload) == 0 {
		return payload
	}
	out, ok := EncodeQ8(req.DType, payload)
	if !ok {
		return payload
	}
	req.Encoding = EncodingQ8
	return out
}

func floatReader(dtype string) (func([]byte) float32, int, bool) {
	switch dtype {
	case "BF16":
		return func(b []byte) float32 {
			return math.Float32frombits(uint32(binary.LittleEndian.Uint16(b)) << 16)
		}, 2, true
	case "F16":
		return func(b []byte) float32 { return halfToFloat(binary.LittleEndian.Uint16(b)) }, 2, true
	case "F32":
		return func(b []byte) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b)) }, 4, true
	}
	return nil, 0, false
}

func floatWriter(dtype string) (func([]byte, float32), int, bool) {
	switch dtype {
	case "BF16":
		return func(b []byte, v float32) { binary.LittleEndian.PutUint16(b, floatToBF16(v)) }, 2, true
	case "F16":
		return func(b []byte, v float32) { binary.LittleEndian.PutUint16(b, floatToHalf(v)) }, 2, true
	case "F32":
		return func(b []byte, v float32) { binary.LittleEndian.PutUint32(b, math.Float32bits(v)) }, 4, true
	}
	return nil, 0, false
}

func abs32(v float32) float32 { return math.Float32frombits(math.Float32bits(v) &^ (1 << 31)) }

// floatToBF16 rounds to the nearest bfloat16, ties to even.
func floatToBF16(v float32) uint16 {
	b := math.Float32bits(v)
	if b&0x7f800000 == 0x7f800000 && b&0x007fffff != 0 {
		return uint16(b>>16) | 0x40 // NaN stays NaN
	}
	b += 0x7fff + (b>>16)&1
	return uint16(b >> 16)
}

func halfToFloat(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h) & 0x3ff
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		// Subnormal: normalise it.
		for frac&0x400 == 0 {
			frac <<= 1
			exp--
		}
		exp++
		frac &= 0x3ff
	case exp == 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | frac<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
}

// floatToHalf rounds to the nearest float16, ties to even, saturating to
// infinity.
func floatToHalf(v float32) uint16 {
	b := math.Float32bits(v)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23&0xff) - 127 + 15
	frac := b & 0x7fffff
	switch {
	case b&0x7fffffff > 0x7f800000:
		return sign | 0x7e00
	case exp >= 0x1f:
		return sign | 0x7c00
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		frac |= 0x800000
		shift := uint32(14 - exp)
		half := frac >> shift
		if rem := frac & (1<<shift - 1); rem > 1<<(shift-1) || (rem == 1<<(shift-1) && half&1 == 1) {
			half++
		}
		return sign | uint16(half)
	}
	half := uint32(exp)<<10 | frac>>13
	if rem := frac & 0x1fff; rem > 0x1000 || (rem == 0x1000 && half&1 == 1) {
		half++
	}
	return sign | uint16(half)
}

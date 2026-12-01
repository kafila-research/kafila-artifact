package nn

import (
	"math"
	"testing"
)

// YaRN's attention factor is what transformers derives: Devstral 2 (mscale 1,
// mscale_all_dim 0, factor 64) scales by 1 + 0.1 ln 64; Ministral 3 (both 1,
// factor 16) by exactly one; no scaling factor, by one.
func TestYarnAttentionFactorMatchesTransformers(t *testing.T) {
	for _, tt := range []struct {
		factor, mscale, all float32
		want                float64
	}{
		{64, 1, 0, 1 + 0.1*math.Log(64)},
		{16, 1, 1, 1},
		{40, 0, 0, 1 + 0.1*math.Log(40)},
		{1, 1, 0, 1},
		{32, 0.707, 0.707, 1},
	} {
		if got := YarnAttentionFactor(tt.factor, tt.mscale, tt.all); math.Abs(float64(got)-tt.want) > 1e-6 {
			t.Errorf("factor %v mscale %v/%v: %v, want %v", tt.factor, tt.mscale, tt.all, got, tt.want)
		}
	}
}

// Llama 4's temperature leaves queries alone until the original context is
// passed, then grows with its logarithm.
func TestLlama4QueryScaleWaitsForTheOriginalContext(t *testing.T) {
	if s := Llama4QueryScale(16383, 0.1, 16384); s != 1 {
		t.Errorf("inside the original context the scale is %v", s)
	}
	if s, want := Llama4QueryScale(16384, 0.1, 16384), float32(1+0.1*math.Log(2)); math.Abs(float64(s-want)) > 1e-6 {
		t.Errorf("at the original context the scale is %v, want %v", s, want)
	}
	if s := Llama4QueryScale(1<<20, 0, 16384); s != 1 {
		t.Errorf("with no beta the scale is %v", s)
	}
}

// A rope type no family implements is refused, not ignored.
func TestAnUnknownRopeTypeIsRefused(t *testing.T) {
	if _, err := RopeFor(128, 10000, &RopeParameters{RopeType: "dynamic"}, nil); err == nil {
		t.Error("an unknown rope type was accepted")
	}
	if r, err := RopeFor(128, 10000, nil, nil); err != nil || r.Freqs != nil || r.Scale != 1 {
		t.Errorf("plain rope: %+v %v", r, err)
	}
}

package nn

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/batch"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// RopeParameters carries common RoPE metadata embedded in model configs.
type RopeParameters struct {
	RopeTheta                     float32 `json:"rope_theta"`
	RopeType                      string  `json:"rope_type"`
	Type                          string  `json:"type"`
	PartialRotaryFactor           float32 `json:"partial_rotary_factor"`
	Factor                        float32 `json:"factor"`
	OriginalMaxPositionEmbeddings int32   `json:"original_max_position_embeddings"`
	BetaFast                      float32 `json:"beta_fast"`
	BetaSlow                      float32 `json:"beta_slow"`
	AttentionFactor               float32 `json:"attention_factor"`

	// Mscale and MscaleAllDim set YaRN's attention factor where the
	// checkpoint does not state one, as transformers computes it: the ratio
	// of the two scalings where both are given, the first alone otherwise.
	Mscale       float32 `json:"mscale"`
	MscaleAllDim float32 `json:"mscale_all_dim"`

	// Llama4ScalingBeta is Llama 4's attention temperature, which Mistral 3
	// carries: queries are scaled by 1 + beta*log(1 + floor(pos/original)),
	// so it changes nothing before original_max_position_embeddings.
	Llama4ScalingBeta float32 `json:"llama_4_scaling_beta"`

	// LowFreqFactor and HighFreqFactor bound the band Llama 3's scaling
	// interpolates across (rope_type "llama3").
	LowFreqFactor  float32 `json:"low_freq_factor"`
	HighFreqFactor float32 `json:"high_freq_factor"`
}

// TypeName returns rope_type when present, falling back to type.
func (rp *RopeParameters) TypeName() string {
	if rp == nil {
		return ""
	}
	if rp.RopeType != "" {
		return rp.RopeType
	}
	return rp.Type
}

// BuildYarnRopeFreqs returns YaRN rotary frequencies and the mscale value.
func BuildYarnRopeFreqs(dim int, base float32, rp *RopeParameters) (*mlx.Array, float32) {
	if rp == nil || dim <= 0 {
		return nil, 1
	}
	factor := rp.Factor
	if factor <= 0 {
		factor = 1
	}
	attentionFactor := rp.AttentionFactor
	if attentionFactor == 0 {
		attentionFactor = YarnAttentionFactor(factor, rp.Mscale, rp.MscaleAllDim)
	}
	if factor <= 1 {
		return nil, attentionFactor
	}

	originalMax := rp.OriginalMaxPositionEmbeddings
	if originalMax <= 0 {
		originalMax = 4096
	}
	betaFast := rp.BetaFast
	if betaFast == 0 {
		betaFast = 32
	}
	betaSlow := rp.BetaSlow
	if betaSlow == 0 {
		betaSlow = 1
	}
	half := dim / 2
	low, high := yarnCorrectionRange(betaFast, betaSlow, dim, base, originalMax)
	freqs := make([]float32, half)
	for i := range half {
		posFreq := math.Pow(float64(base), float64(2*i)/float64(dim))
		invExtrapolation := 1.0 / posFreq
		invInterpolation := 1.0 / (float64(factor) * posFreq)
		ramp := yarnRamp(float64(i), low, high)
		mask := 1 - ramp
		inv := invInterpolation*(1-mask) + invExtrapolation*mask
		freqs[i] = float32(1.0 / inv)
	}
	arr := mlx.FromValues(freqs, half)
	mlx.Eval(arr)
	return arr, attentionFactor
}

// YarnAttentionFactor is the scaling YaRN applies to the rotated queries and
// keys, as transformers' _compute_yarn_parameters derives it: with both
// mscale and mscale_all_dim given, the ratio of the two; otherwise the first
// alone, defaulting to one. Devstral 2 (mscale 1, mscale_all_dim 0) scales by
// 1 + 0.1 ln(factor); Ministral 3 (both 1) by exactly one.
func YarnAttentionFactor(factor, mscale, mscaleAllDim float32) float32 {
	get := func(m float32) float64 {
		if factor <= 1 {
			return 1
		}
		return 0.1*float64(m)*math.Log(float64(factor)) + 1
	}
	if mscale != 0 && mscaleAllDim != 0 {
		return float32(get(mscale) / get(mscaleAllDim))
	}
	if mscale == 0 {
		mscale = 1
	}
	return float32(get(mscale))
}

// Llama4QueryScale is Llama 4's attention temperature for a query at
// position pos: one until the original context is passed, then growing with
// its logarithm. Zero beta, or no original context, leaves queries alone.
func Llama4QueryScale(pos int, beta float32, original int32) float32 {
	if beta == 0 || original <= 0 {
		return 1
	}
	return 1 + beta*float32(math.Log(1+math.Floor(float64(pos)/float64(original))))
}

// Rope is a checkpoint's rotary embedding as a family's attention applies
// it: the frequencies RoPEWithFreqs takes (nil for plain RoPE), the scaling
// of the rotated queries and keys (one where there is none), and Llama 4's
// attention temperature (zero beta where there is none).
type Rope struct {
	Freqs          *mlx.Array
	Scale          float32
	Llama4Beta     float32
	Llama4Original int32
}

// RopeFor builds the rotary embedding a checkpoint asks for, for any family:
// from rope_parameters where it has them (transformers 5), and from the older
// rope_scaling field otherwise. dim is the rotated width and base rope_theta.
// A scaling type no family implements is refused rather than ignored, since
// ignoring one changes every position's rotation.
func RopeFor(dim int, base float32, params, legacy *RopeParameters) (Rope, error) {
	r := Rope{Scale: 1}
	rp := params
	if rp == nil {
		rp = legacy
	}
	switch rp.TypeName() {
	case "", "default":
	case "yarn":
		r.Freqs, r.Scale = BuildYarnRopeFreqs(dim, base, rp)
		r.Llama4Beta, r.Llama4Original = rp.Llama4ScalingBeta, rp.OriginalMaxPositionEmbeddings
	case "llama3":
		r.Freqs = BuildLlama3RopeFreqs(dim, base, rp)
	default:
		return Rope{}, fmt.Errorf("nn: rope type %q is not supported", rp.TypeName())
	}
	return r, nil
}

// Llama4QueryScales is Llama 4's attention temperature for every query in b,
// shaped to scale (B, heads, L, head_dim) queries, or nil where every scale is
// one: no temperature, or every position still inside the original context.
func Llama4QueryScales(b *batch.Batch, L int32, beta float32, original int32) *mlx.Array {
	if beta == 0 || original <= 0 {
		return nil
	}
	needed := false
	scales := make([]float32, len(b.SeqOffsets)*int(L))
	for i, off := range b.SeqOffsets {
		for l := range int(L) {
			s := Llama4QueryScale(int(off)+l, beta, original)
			scales[i*int(L)+l] = s
			needed = needed || s != 1
		}
	}
	if !needed {
		return nil
	}
	return mlx.FromValues(scales, len(b.SeqOffsets), 1, int(L), 1)
}

// BuildLlama3RopeFreqs returns Llama 3's scaled rotary frequencies, in the form
// RoPEWithFreqs takes (base^(2i/dim), before reciprocal). Llama 3.1 and later
// stretch the low-frequency dimensions by factor, leave the high-frequency ones
// alone, and interpolate between: a change to every position's rotation, not
// only to positions past the original context, so ignoring it changes the
// model's output everywhere. Nil where rp is not llama3 scaling.
func BuildLlama3RopeFreqs(dim int, base float32, rp *RopeParameters) *mlx.Array {
	if rp == nil || rp.TypeName() != "llama3" || dim <= 0 {
		return nil
	}
	factor, low, high := float64(rp.Factor), float64(rp.LowFreqFactor), float64(rp.HighFreqFactor)
	if factor <= 0 {
		factor = 1
	}
	if low <= 0 {
		low = 1
	}
	if high <= low {
		high = low + 1
	}
	old := float64(rp.OriginalMaxPositionEmbeddings)
	if old <= 0 {
		old = 8192
	}
	lowWavelen, highWavelen := old/low, old/high
	half := dim / 2
	freqs := make([]float32, half)
	for i := range half {
		f := math.Pow(float64(base), float64(2*i)/float64(dim))
		wavelen := 2 * math.Pi * f
		switch {
		case wavelen > lowWavelen:
			f *= factor
		case wavelen > highWavelen && wavelen < lowWavelen:
			smooth := (old/wavelen - low) / (high - low)
			f /= (1-smooth)/factor + smooth
		}
		freqs[i] = float32(f)
	}
	arr := mlx.FromValues(freqs, half)
	mlx.Eval(arr)
	return arr
}

func yarnCorrectionRange(betaFast, betaSlow float32, dim int, base float32, maxPosition int32) (float64, float64) {
	findDim := func(rot float32) float64 {
		return float64(dim) * math.Log(float64(maxPosition)/(float64(rot)*2*math.Pi)) / (2 * math.Log(float64(base)))
	}
	low := math.Floor(findDim(betaFast))
	high := math.Ceil(findDim(betaSlow))
	low = math.Max(low, 0)
	high = math.Min(high, float64(dim-1))
	if low == high {
		high += 0.001
	}
	return low, high
}

func yarnRamp(i, low, high float64) float64 {
	v := (i - low) / (high - low)
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// ScaleRotaryPart applies YaRN's mscale to only the rotated dimensions.
func ScaleRotaryPart(x *mlx.Array, ropeDim int, scale float32) *mlx.Array {
	if scale == 1 {
		return x
	}
	dims := x.Dims()
	last := dims[len(dims)-1]
	if ropeDim >= last {
		return mlx.MulScalar(x, scale)
	}
	start := make([]int32, len(dims))
	stopRot := make([]int32, len(dims))
	stopPass := make([]int32, len(dims))
	startPass := make([]int32, len(dims))
	for i, dim := range dims {
		stopRot[i] = int32(dim)
		stopPass[i] = int32(dim)
	}
	stopRot[len(dims)-1] = int32(ropeDim)
	startPass[len(dims)-1] = int32(ropeDim)
	rot := mlx.MulScalar(mlx.SliceStartStop(x, start, stopRot), scale)
	pass := mlx.SliceStartStop(x, startPass, stopPass)
	return mlx.Concatenate([]*mlx.Array{rot, pass}, -1)
}

package model

import (
	"testing"

	"github.com/ollama/ollama/x/internal/mlxtest"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// mlx-lm's quantized companions arrive under the names the runner reads, so a
// quantized layer loads quantized; names that are not companions of a weight
// are left alone.
func TestMLXLMCompanionsAreRenamed(t *testing.T) {
	mlxtest.Setup(t)
	a := mlx.FromValues([]float32{1}, 1)
	got := NormalizeQuantSuffixes(map[string]*mlx.Array{
		"model.layers.0.self_attn.q_proj.weight": a,
		"model.layers.0.self_attn.q_proj.scales": a,
		"model.layers.0.self_attn.q_proj.biases": a,
		"model.embed_tokens.weight":              a,
		"model.embed_tokens.scales":              a,
		"model.embed_tokens.biases":              a,
		"model.norm.weight":                      a,
		"orphan.scales":                          a,
	})
	for _, want := range []string{
		"model.layers.0.self_attn.q_proj.weight_scale", "model.layers.0.self_attn.q_proj.weight_qbias",
		"model.embed_tokens.weight_scale", "model.embed_tokens.weight_qbias", "model.norm.weight", "orphan.scales",
	} {
		if got[want] == nil {
			t.Errorf("%s is missing after normalising: %v", want, keys(got))
		}
	}
	for _, gone := range []string{"model.layers.0.self_attn.q_proj.scales", "model.embed_tokens.biases"} {
		if got[gone] != nil {
			t.Errorf("%s survived normalising", gone)
		}
	}
}

func keys(m map[string]*mlx.Array) []string {
	var out []string
	for k := range m {
		out = append(out, k)
	}
	return out
}

// Package llama provides a Llama-style decoder-only transformer for MLX.
package llama

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/models/nn"
	"github.com/ollama/ollama/x/tokenizer"
)

func init() {
	base.Register("LlamaForCausalLM", newModel)
	// Mistral 3 is Llama's block with YaRN positions and Llama 4's attention
	// temperature (rope_parameters): Devstral 2 as a text model, Ministral 3
	// with a vision tower beside its text model, which is not loaded.
	base.Register("Ministral3ForCausalLM", newModel)
	base.Register("Mistral3ForConditionalGeneration", newModel)
	base.RegisterSplittable("LlamaForCausalLM", "Ministral3ForCausalLM", "Mistral3ForConditionalGeneration")
}

// Config holds Llama model configuration.
type Config struct {
	HiddenSize            int32   `json:"hidden_size"`
	NumHiddenLayers       int32   `json:"num_hidden_layers"`
	IntermediateSize      int32   `json:"intermediate_size"`
	NumAttentionHeads     int32   `json:"num_attention_heads"`
	NumKeyValueHeads      int32   `json:"num_key_value_heads"`
	VocabSize             int32   `json:"vocab_size"`
	RMSNormEps            float32 `json:"rms_norm_eps"`
	RopeTheta             float32 `json:"rope_theta"`
	MaxPositionEmbeddings int32   `json:"max_position_embeddings"`
	TieWordEmbeddings     bool    `json:"tie_word_embeddings"`

	// RopeScaling is Llama 3.1 and later's "llama3" scaling, which RopeFreqs
	// carries out; nil for checkpoints without it.
	RopeScaling *nn.RopeParameters `json:"rope_scaling"`

	// RopeParameters is where newer checkpoints keep rope_theta and their
	// scaling (transformers 5): YaRN for Mistral 3, with Llama 4's attention
	// temperature. HeadDimConfig is head_dim where the checkpoint states it
	// rather than leaving it to hidden_size / num_attention_heads.
	RopeParameters *nn.RopeParameters `json:"rope_parameters"`
	HeadDimConfig  int32              `json:"head_dim"`

	// Quantization parameters (set during load based on model quantization).
	QuantGroupSize int                               `json:"-"`
	QuantBits      int                               `json:"-"`
	QuantMode      string                            `json:"-"`
	TensorQuant    map[string]*model.TensorQuantInfo `json:"-"`

	// Computed fields.
	HeadDim   int32      `json:"-"`
	Scale     float32    `json:"-"`
	RopeFreqs *mlx.Array `json:"-"`

	// RopeScale is YaRN's scaling of the rotated queries and keys, one where
	// there is none; Llama4Beta and Llama4Original are Llama 4's attention
	// temperature, zero where there is none.
	RopeScale      float32 `json:"-"`
	Llama4Beta     float32 `json:"-"`
	Llama4Original int32   `json:"-"`
}

// Model is a Llama text model.
type Model struct {
	EmbedTokens nn.EmbeddingLayer
	Layers      []*Layer
	Norm        *nn.RMSNorm
	LMHead      nn.LinearLayer

	tok *tokenizer.Tokenizer
	*Config

	weightPrefix string

	// ShardState says which part of a ring this model holds, once SetShard
	// has been called; until then it holds every block and both ends.
	base.ShardState
}

var _ base.Sharded = (*Model)(nil)

// SetShard configures the model to hold count blocks and only the ends of the
// pipeline it is responsible for. See base.Sharded.
func (m *Model) SetShard(first, count int, head, tail bool) {
	m.Hold(first, head, tail)
	m.Layers = make([]*Layer, count)
}

type Layer struct {
	Attention     *Attention
	MLP           *MLP
	AttentionNorm *nn.RMSNorm
	MLPNorm       *nn.RMSNorm
}

type Attention struct {
	QProj nn.LinearLayer
	KProj nn.LinearLayer
	VProj nn.LinearLayer
	OProj nn.LinearLayer
}

type MLP struct {
	GateProj nn.LinearLayer
	UpProj   nn.LinearLayer
	DownProj nn.LinearLayer
}

func resolveWeightPrefix(tensors map[string]*mlx.Array) string {
	prefix, _ := model.ResolvePrefix(tensors, []string{"", "language_model."}, []string{"model.embed_tokens.weight", "model.norm.weight", "model.layers.0.input_layernorm.weight"})
	return prefix
}

// parseConfig reads a Llama-family config: the text model's own, where a
// checkpoint that also carries another modality nests it under text_config
// (Mistral 3), and rope_theta from rope_parameters where that is where the
// checkpoint keeps it.
func parseConfig(data []byte) (Config, error) {
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, fmt.Errorf("parse config: %w", err)
	}
	var wrapped struct {
		TextConfig        json.RawMessage `json:"text_config"`
		TieWordEmbeddings *bool           `json:"tie_word_embeddings"`
	}
	if err := json.Unmarshal(data, &wrapped); err != nil {
		return Config{}, fmt.Errorf("parse config: %w", err)
	}
	if len(wrapped.TextConfig) > 0 && string(wrapped.TextConfig) != "null" {
		cfg = Config{}
		if err := json.Unmarshal(wrapped.TextConfig, &cfg); err != nil {
			return Config{}, fmt.Errorf("parse text_config: %w", err)
		}
		var text struct {
			TieWordEmbeddings *bool `json:"tie_word_embeddings"`
		}
		_ = json.Unmarshal(wrapped.TextConfig, &text)
		if text.TieWordEmbeddings == nil && wrapped.TieWordEmbeddings != nil {
			cfg.TieWordEmbeddings = *wrapped.TieWordEmbeddings
		}
	}
	if cfg.RopeTheta == 0 && cfg.RopeParameters != nil {
		cfg.RopeTheta = cfg.RopeParameters.RopeTheta
	}
	return cfg, nil
}

func newModel(root *model.Root) (base.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}

	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, err
	}

	if cfg.HiddenSize <= 0 {
		return nil, fmt.Errorf("invalid hidden_size: %d", cfg.HiddenSize)
	}
	if cfg.NumAttentionHeads <= 0 {
		return nil, fmt.Errorf("invalid num_attention_heads: %d", cfg.NumAttentionHeads)
	}
	if cfg.NumKeyValueHeads <= 0 {
		cfg.NumKeyValueHeads = cfg.NumAttentionHeads
	}
	cfg.HeadDim = cfg.HeadDimConfig
	if cfg.HeadDim == 0 {
		if cfg.HiddenSize%cfg.NumAttentionHeads != 0 {
			return nil, fmt.Errorf("hidden_size (%d) must be divisible by num_attention_heads (%d)", cfg.HiddenSize, cfg.NumAttentionHeads)
		}
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if cfg.HeadDim <= 0 {
		return nil, fmt.Errorf("invalid head_dim: %d", cfg.HeadDim)
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("num_attention_heads (%d) must be divisible by num_key_value_heads (%d)", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-5
	}
	cfg.Scale = float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	rope, err := nn.RopeFor(int(cfg.HeadDim), cfg.RopeTheta, cfg.RopeParameters, cfg.RopeScaling)
	if err != nil {
		return nil, err
	}
	cfg.RopeFreqs, cfg.RopeScale = rope.Freqs, rope.Scale
	cfg.Llama4Beta, cfg.Llama4Original = rope.Llama4Beta, rope.Llama4Original

	if qt := root.QuantType(); qt != "" {
		cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode = model.QuantizationParams(qt)
		if gs := root.GroupSize(); gs > 0 {
			cfg.QuantGroupSize = gs
		}
	} else {
		cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode = model.QuantizationParams("")
	}
	cfg.TensorQuant = root.AllTensorQuant()

	tokData, err := root.Manifest.ReadConfig("tokenizer.json")
	if err != nil {
		return nil, fmt.Errorf("load tokenizer config: %w", err)
	}

	tokConfig := &tokenizer.TokenizerConfig{
		ConfigJSON: configData,
	}
	if genConfigData, err := root.Manifest.ReadConfig("generation_config.json"); err == nil {
		tokConfig.GenerationConfigJSON = genConfigData
	}
	if tokConfigData, err := root.Manifest.ReadConfig("tokenizer_config.json"); err == nil {
		tokConfig.TokenizerConfigJSON = tokConfigData
	}

	tok, err := tokenizer.LoadFromBytesWithConfig(tokData, tokConfig)
	if err != nil {
		return nil, fmt.Errorf("parse tokenizer: %w", err)
	}

	m := &Model{
		Layers: make([]*Layer, cfg.NumHiddenLayers),
		Config: &cfg,
		tok:    tok,
	}

	return m, nil
}

// LoadWeights receives all tensors loaded from the manifest and assigns them
// to model fields.
func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	m.weightPrefix = resolveWeightPrefix(tensors)
	prefix := m.weightPrefix
	linears := model.NewLinearFactory(tensors, m.QuantGroupSize, m.QuantBits, m.QuantMode, m.TensorQuant)

	// A middle or tail shard receives a hidden state rather than token ids, so
	// it holds no embedding, the largest single tensor in the model.
	if m.OwnsHead() {
		embedTokens := model.MakeEmbeddingLayer(tensors, prefix+"model.embed_tokens", m.QuantGroupSize, m.QuantBits, m.QuantMode, m.TensorQuant)
		if embedTokens == nil {
			return fmt.Errorf("missing embedding weight: %smodel.embed_tokens.weight", prefix)
		}
		m.EmbedTokens = embedTokens
	}

	// The final norm belongs to whichever shard runs the last block.
	if m.OwnsTail() {
		normWeight := tensors[prefix+"model.norm.weight"]
		if normWeight == nil {
			return fmt.Errorf("missing final norm weight: %smodel.norm.weight", prefix)
		}
		m.Norm = nn.NewRMSNorm(normWeight, m.RMSNormEps)
	}

	if !m.OwnsHead() {
		// Nothing else to bind: a non-head shard is blocks only.
	} else if m.TieWordEmbeddings {
		m.LMHead = m.EmbedTokens.AsLinear()
	} else if lmHead := linears.Make(prefix + "lm_head"); lmHead != nil {
		m.LMHead = lmHead
	} else if lmHead := linears.Make("lm_head"); lmHead != nil {
		m.LMHead = lmHead
	} else {
		// Fallback used by many Llama checkpoints where output is tied.
		m.LMHead = m.EmbedTokens.AsLinear()
	}

	// Range over the slice rather than the config: a shard's slice is shorter,
	// and its tensors arrive renumbered from zero so the indices still line up.
	for i := range m.Layers {
		layerPrefix := fmt.Sprintf("%smodel.layers.%d", prefix, i)

		layer := &Layer{
			Attention: &Attention{},
			MLP:       &MLP{},
		}

		if w := tensors[layerPrefix+".input_layernorm.weight"]; w != nil {
			layer.AttentionNorm = nn.NewRMSNorm(w, m.RMSNormEps)
		}
		if w := tensors[layerPrefix+".post_attention_layernorm.weight"]; w != nil {
			layer.MLPNorm = nn.NewRMSNorm(w, m.RMSNormEps)
		}

		layer.Attention.QProj = linears.Make(layerPrefix + ".self_attn.q_proj")
		layer.Attention.KProj = linears.Make(layerPrefix + ".self_attn.k_proj")
		layer.Attention.VProj = linears.Make(layerPrefix + ".self_attn.v_proj")
		layer.Attention.OProj = linears.Make(layerPrefix + ".self_attn.o_proj")

		layer.MLP.GateProj = linears.Make(layerPrefix + ".mlp.gate_proj")
		layer.MLP.UpProj = linears.Make(layerPrefix + ".mlp.up_proj")
		layer.MLP.DownProj = linears.Make(layerPrefix + ".mlp.down_proj")

		if layer.AttentionNorm == nil {
			return fmt.Errorf("layer %d: missing input_layernorm", i)
		}
		if layer.MLPNorm == nil {
			return fmt.Errorf("layer %d: missing post_attention_layernorm", i)
		}
		if layer.Attention.QProj == nil || layer.Attention.KProj == nil || layer.Attention.VProj == nil || layer.Attention.OProj == nil {
			return fmt.Errorf("layer %d: missing attention projections", i)
		}
		if layer.MLP.GateProj == nil || layer.MLP.UpProj == nil || layer.MLP.DownProj == nil {
			return fmt.Errorf("layer %d: missing mlp projections", i)
		}

		m.Layers[i] = layer
	}

	return nil
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Cache) (hidden, auxHidden *mlx.Array) {
	// The head starts from token ids; every other shard starts from the hidden
	// state its upstream neighbour produced.
	var h *mlx.Array
	var B, L int32
	if m.EmbedTokens != nil {
		dims := b.InputIDs.Dims()
		B, L = int32(dims[0]), int32(dims[1])
		h = m.EmbedTokens.Forward(b.InputIDs)
	} else {
		dims := b.Hidden.Dims()
		B, L = int32(dims[0]), int32(dims[1])
		h = b.Hidden
	}
	positions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))

	for i, layer := range m.Layers {
		var c cache.Cache
		if caches != nil && i < len(caches) {
			c = caches[i]
		}
		h = layer.Forward(h, b, c, positions, B, L, m.Config)
	}

	// Only the shard holding the last block applies the final norm.
	if m.Norm != nil {
		h = m.Norm.Forward(h, m.RMSNormEps)
	}
	return h, h
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	return m.LMHead.Forward(x)
}

func (m *Model) MaxContextLength() int {
	return int(m.MaxPositionEmbeddings)
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer {
	return m.tok
}

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, len(m.Layers))
	for i := range caches {
		caches[i] = cache.NewKVCache()
	}
	return caches
}

func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache, positions *mlx.Array, B, L int32, cfg *Config) *mlx.Array {
	h := mlx.Add(x, l.Attention.Forward(l.AttentionNorm.Forward(x, cfg.RMSNormEps), b, c, positions, B, L, cfg))
	return mlx.Add(h, l.MLP.Forward(l.MLPNorm.Forward(h, cfg.RMSNormEps)))
}

func (a *Attention) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache, positions *mlx.Array, B, L int32, cfg *Config) *mlx.Array {
	q := a.QProj.Forward(x)
	k := a.KProj.Forward(x)
	v := a.VProj.Forward(x)

	q = mlx.Reshape(q, B, L, cfg.NumAttentionHeads, cfg.HeadDim)
	q = mlx.Transpose(q, 0, 2, 1, 3)

	k = mlx.Reshape(k, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	k = mlx.Transpose(k, 0, 2, 1, 3)

	v = mlx.Reshape(v, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	v = mlx.Transpose(v, 0, 2, 1, 3)

	q = mlx.RoPEWithFreqs(q, int(cfg.HeadDim), false, cfg.RopeTheta, 1.0, positions, cfg.RopeFreqs)
	k = mlx.RoPEWithFreqs(k, int(cfg.HeadDim), false, cfg.RopeTheta, 1.0, positions, cfg.RopeFreqs)
	if cfg.RopeScale != 1 && cfg.RopeScale != 0 {
		q = nn.ScaleRotaryPart(q, int(cfg.HeadDim), cfg.RopeScale)
		k = nn.ScaleRotaryPart(k, int(cfg.HeadDim), cfg.RopeScale)
	}
	if s := nn.Llama4QueryScales(b, L, cfg.Llama4Beta, cfg.Llama4Original); s != nil {
		q = mlx.Mul(q, s.AsType(q.DType()))
	}

	// MLX SDPA supports grouped-query attention directly (Q heads can be a
	// multiple of K/V heads), so avoid materializing repeated K/V tensors.
	var kv nn.SDPAOption
	if c != nil {
		history := c.(cache.Attention).Update(b, k, v)
		kv = nn.WithKVHistory(history)
	} else {
		kv = nn.WithKV(k, v, b.SeqQueryLens)
	}
	out := nn.ScaledDotProductAttention(b, q, cfg.Scale, kv, nn.WithMask(nn.CausalMask()))
	out = mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, cfg.NumAttentionHeads*cfg.HeadDim)
	return a.OProj.Forward(out)
}

func (m *MLP) Forward(x *mlx.Array) *mlx.Array {
	return m.DownProj.Forward(mlx.SwiGLU(m.GateProj.Forward(x), m.UpProj.Forward(x)))
}

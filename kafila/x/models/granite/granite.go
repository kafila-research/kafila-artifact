// Package granite provides IBM Granite 4.0 in its all-attention form.
//
// The checkpoints ship as GraniteMoeHybridForCausalLM, a class that can mix
// Mamba2 and attention layers and route through experts. The small dense
// members (granite-4.0-350m, granite-4.0-1b) use neither: every layer is
// attention and the MLP is a single shared SwiGLU. That is a Llama-shaped
// transformer, so this package reuses Llama's attention and MLP and adds only
// what Granite changes, four scalars from its muP-style training:
//
//   - the embedding is multiplied by embedding_multiplier,
//   - attention scales by attention_multiplier rather than 1/sqrt(head_dim),
//   - each residual branch is multiplied by residual_multiplier before it is
//     added back,
//   - the logits are divided by logits_scaling.
//
// IBM ships its MLP fused: shared_mlp.input_linear stacks the gate and up
// projections, gate first, and is split in two at load. Converted checkpoints
// that have already split it load as they are.
//
// A checkpoint that uses Mamba layers or experts is refused rather than run
// wrong: it would load, and it would produce plausible nonsense.
package granite

import (
	"encoding/json"
	"fmt"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/models/llama"
	"github.com/ollama/ollama/x/models/nn"
	"github.com/ollama/ollama/x/tokenizer"
)

func init() {
	base.Register("GraniteMoeHybridForCausalLM", newModel)
	base.RegisterSplittable("GraniteMoeHybridForCausalLM")
}

// scalars are the Granite-specific fields of config.json.
type scalars struct {
	EmbeddingMultiplier float32  `json:"embedding_multiplier"`
	AttentionMultiplier float32  `json:"attention_multiplier"`
	ResidualMultiplier  float32  `json:"residual_multiplier"`
	LogitsScaling       float32  `json:"logits_scaling"`
	LayerTypes          []string `json:"layer_types"`
	NumLocalExperts     int      `json:"num_local_experts"`
	SharedIntermediate  int32    `json:"shared_intermediate_size"`
}

// supported refuses what this package would run wrong: experts, and any layer
// that is not attention. Such a checkpoint would load, and would produce
// plausible nonsense.
func (g scalars) supported() error {
	if g.NumLocalExperts != 0 {
		return fmt.Errorf("granite: %d experts; only the dense form is supported", g.NumLocalExperts)
	}
	for i, t := range g.LayerTypes {
		if t != "attention" {
			return fmt.Errorf("granite: layer %d is %q; only all-attention checkpoints are supported", i, t)
		}
	}
	return nil
}

// Model is a Granite 4.0 text model.
type Model struct {
	EmbedTokens nn.EmbeddingLayer
	Layers      []*llama.Layer
	Norm        *nn.RMSNorm
	LMHead      nn.LinearLayer

	tok *tokenizer.Tokenizer
	cfg *llama.Config
	g   scalars

	// ShardState says which part of a ring this model holds, once SetShard
	// has been called; until then it holds every block and both ends.
	base.ShardState
}

var _ base.Sharded = (*Model)(nil)

// SetShard configures the model to hold count blocks and only the ends of the
// pipeline it is responsible for. See base.Sharded.
func (m *Model) SetShard(first, count int, head, tail bool) {
	m.Hold(first, head, tail)
	m.Layers = make([]*llama.Layer, count)
}

func newModel(root *model.Root) (base.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	var cfg llama.Config
	if err := json.Unmarshal(configData, &cfg); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	var g scalars
	if err := json.Unmarshal(configData, &g); err != nil {
		return nil, fmt.Errorf("parse granite config: %w", err)
	}

	if err := g.supported(); err != nil {
		return nil, err
	}
	if cfg.HiddenSize <= 0 || cfg.NumAttentionHeads <= 0 || cfg.HiddenSize%cfg.NumAttentionHeads != 0 {
		return nil, fmt.Errorf("granite: invalid hidden_size %d for %d heads", cfg.HiddenSize, cfg.NumAttentionHeads)
	}
	if cfg.NumKeyValueHeads <= 0 {
		cfg.NumKeyValueHeads = cfg.NumAttentionHeads
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("granite: %d heads not divisible by %d key/value heads", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-5
	}
	// Granite's attention scale replaces 1/sqrt(head_dim) outright.
	cfg.Scale = g.AttentionMultiplier
	if g.EmbeddingMultiplier == 0 {
		g.EmbeddingMultiplier = 1
	}
	if g.ResidualMultiplier == 0 {
		g.ResidualMultiplier = 1
	}
	if g.LogitsScaling == 0 {
		g.LogitsScaling = 1
	}

	if root.QuantType() != "" {
		return nil, fmt.Errorf("granite: quantized checkpoints are not supported yet (the fused MLP split would also have to split scales)")
	}
	cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode = model.QuantizationParams("")
	cfg.TensorQuant = root.AllTensorQuant()

	tokData, err := root.Manifest.ReadConfig("tokenizer.json")
	if err != nil {
		return nil, fmt.Errorf("load tokenizer config: %w", err)
	}
	tokConfig := &tokenizer.TokenizerConfig{ConfigJSON: configData}
	if b, err := root.Manifest.ReadConfig("generation_config.json"); err == nil {
		tokConfig.GenerationConfigJSON = b
	}
	if b, err := root.Manifest.ReadConfig("tokenizer_config.json"); err == nil {
		tokConfig.TokenizerConfigJSON = b
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(tokData, tokConfig)
	if err != nil {
		return nil, fmt.Errorf("parse tokenizer: %w", err)
	}

	return &Model{Layers: make([]*llama.Layer, cfg.NumHiddenLayers), tok: tok, cfg: &cfg, g: g}, nil
}

// LoadWeights binds the checkpoint, splitting each fused MLP input into the
// gate and up projections Llama's MLP expects.
func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	linears := model.NewLinearFactory(tensors, m.cfg.QuantGroupSize, m.cfg.QuantBits, m.cfg.QuantMode, m.cfg.TensorQuant)

	// A middle or tail shard receives a hidden state rather than token ids, so
	// it holds no embedding; the final norm belongs to whichever shard runs
	// the last block.
	if m.OwnsHead() {
		m.EmbedTokens = model.MakeEmbeddingLayer(tensors, "model.embed_tokens", m.cfg.QuantGroupSize, m.cfg.QuantBits, m.cfg.QuantMode, m.cfg.TensorQuant)
		if m.EmbedTokens == nil {
			return fmt.Errorf("granite: missing model.embed_tokens.weight")
		}
	}
	if m.OwnsTail() {
		norm := tensors["model.norm.weight"]
		if norm == nil {
			return fmt.Errorf("granite: missing model.norm.weight")
		}
		m.Norm = nn.NewRMSNorm(norm, m.cfg.RMSNormEps)
	}
	if !m.OwnsHead() {
		// Nothing else to bind: a non-head shard is blocks only.
	} else if m.cfg.TieWordEmbeddings {
		m.LMHead = m.EmbedTokens.AsLinear()
	} else if head := linears.Make("lm_head"); head != nil {
		m.LMHead = head
	} else {
		m.LMHead = m.EmbedTokens.AsLinear()
	}

	// Range over the slice rather than the config: a shard's slice is shorter,
	// and its tensors arrive renumbered from zero so the indices still line up.
	for i := range m.Layers {
		p := fmt.Sprintf("model.layers.%d", i)

		// IBM's checkpoints fuse the gate and up projections; conversions such
		// as mlx-community's have already split them, and are taken as they
		// are.
		if fused := tensors[p+".shared_mlp.input_linear.weight"]; fused != nil {
			down := tensors[p+".shared_mlp.output_linear.weight"]
			if down == nil {
				return fmt.Errorf("granite: layer %d: missing shared_mlp.output_linear", i)
			}
			rows := fused.Dims()[0]
			if rows%2 != 0 {
				return fmt.Errorf("granite: layer %d: fused MLP input has an odd %d rows", i, rows)
			}
			half := rows / 2
			tensors[p+".mlp.gate_proj.weight"] = fused.Slice(mlx.Slice(0, half), mlx.Slice())
			tensors[p+".mlp.up_proj.weight"] = fused.Slice(mlx.Slice(half, rows), mlx.Slice())
			tensors[p+".mlp.down_proj.weight"] = down
		}

		layer := &llama.Layer{Attention: &llama.Attention{}, MLP: &llama.MLP{}}
		if w := tensors[p+".input_layernorm.weight"]; w != nil {
			layer.AttentionNorm = nn.NewRMSNorm(w, m.cfg.RMSNormEps)
		}
		if w := tensors[p+".post_attention_layernorm.weight"]; w != nil {
			layer.MLPNorm = nn.NewRMSNorm(w, m.cfg.RMSNormEps)
		}
		layer.Attention.QProj = linears.Make(p + ".self_attn.q_proj")
		layer.Attention.KProj = linears.Make(p + ".self_attn.k_proj")
		layer.Attention.VProj = linears.Make(p + ".self_attn.v_proj")
		layer.Attention.OProj = linears.Make(p + ".self_attn.o_proj")
		layer.MLP.GateProj = linears.Make(p + ".mlp.gate_proj")
		layer.MLP.UpProj = linears.Make(p + ".mlp.up_proj")
		layer.MLP.DownProj = linears.Make(p + ".mlp.down_proj")

		if layer.AttentionNorm == nil || layer.MLPNorm == nil {
			return fmt.Errorf("granite: layer %d: missing a norm", i)
		}
		if layer.Attention.QProj == nil || layer.Attention.KProj == nil || layer.Attention.VProj == nil || layer.Attention.OProj == nil {
			return fmt.Errorf("granite: layer %d: missing attention projections", i)
		}
		if layer.MLP.GateProj == nil || layer.MLP.UpProj == nil || layer.MLP.DownProj == nil {
			return fmt.Errorf("granite: layer %d: missing mlp projections", i)
		}
		m.Layers[i] = layer
	}
	return nil
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Cache) (hidden, auxHidden *mlx.Array) {
	// The head starts from token ids, scaled as Granite embeds them; every
	// other shard starts from the hidden state its upstream neighbour produced.
	var h *mlx.Array
	var B, L int32
	if m.EmbedTokens != nil {
		dims := b.InputIDs.Dims()
		B, L = int32(dims[0]), int32(dims[1])
		h = mlx.MulScalar(m.EmbedTokens.Forward(b.InputIDs), m.g.EmbeddingMultiplier)
	} else {
		dims := b.Hidden.Dims()
		B, L = int32(dims[0]), int32(dims[1])
		h = b.Hidden
	}
	positions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))

	for i, l := range m.Layers {
		var c cache.Cache
		if caches != nil && i < len(caches) {
			c = caches[i]
		}
		attn := l.Attention.Forward(l.AttentionNorm.Forward(h, m.cfg.RMSNormEps), b, c, positions, B, L, m.cfg)
		h = mlx.Add(h, mlx.MulScalar(attn, m.g.ResidualMultiplier))
		mlp := l.MLP.Forward(l.MLPNorm.Forward(h, m.cfg.RMSNormEps))
		h = mlx.Add(h, mlx.MulScalar(mlp, m.g.ResidualMultiplier))
	}
	// Only the shard holding the last block applies the final norm.
	if m.Norm != nil {
		h = m.Norm.Forward(h, m.cfg.RMSNormEps)
	}
	return h, h
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	return mlx.DivScalar(m.LMHead.Forward(x), m.g.LogitsScaling)
}

func (m *Model) MaxContextLength() int { return int(m.cfg.MaxPositionEmbeddings) }

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, len(m.Layers))
	for i := range caches {
		caches[i] = cache.NewKVCache()
	}
	return caches
}

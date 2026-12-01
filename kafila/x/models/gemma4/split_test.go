package gemma4

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// tinySplitConfig is Gemma 4 31B in miniature: the same five sliding layers to
// one full-attention layer, full-attention layers with wider heads, fewer KV
// heads and keys standing in for values, tied embeddings and a sliding window
// shorter than the prompt the test sends.
func tinySplitConfig(t *testing.T) *TextConfig {
	t.Helper()
	cfg, err := parseTextConfig([]byte(`{
		"architectures": ["Gemma4ForConditionalGeneration"],
		"text_config": {
			"hidden_size": 64, "num_hidden_layers": 12, "intermediate_size": 128,
			"num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1,
			"head_dim": 16, "global_head_dim": 32, "vocab_size": 96, "rms_norm_eps": 1e-6,
			"max_position_embeddings": 4096, "sliding_window": 8, "final_logit_softcapping": 30.0,
			"use_double_wide_mlp": false, "num_kv_shared_layers": 0, "hidden_size_per_layer_input": null,
			"attention_k_eq_v": true, "tie_word_embeddings": true,
			"layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
			"rope_parameters": {
				"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
				"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
			}
		}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	return &cfg
}

// randomTensors is a whole checkpoint of small random weights, named as the
// real one is (model.language_model.*).
func randomTensors(cfg *TextConfig, rng *rand.Rand) map[string]*mlx.Array {
	const p = "model.language_model."
	rnd := func(scale float64, shape ...int) *mlx.Array {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return mlx.FromValues(v, shape...)
	}
	ones := func(n int) *mlx.Array {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1 + float32(rng.NormFloat64()*0.05)
		}
		return mlx.FromValues(v, n)
	}
	h, inter := int(cfg.HiddenSize), int(cfg.IntermediateSize)
	t := map[string]*mlx.Array{
		p + "embed_tokens.weight": rnd(0.5, int(cfg.VocabSize), h),
		p + "norm.weight":         ones(h),
	}
	for i := range int(cfg.NumHiddenLayers) {
		l := fmt.Sprintf("%slayers.%d.", p, i)
		sliding := isLayerSliding(int32(i), cfg)
		hd, kv := int(cfg.HeadDim), int(cfg.NumKeyValueHeads)
		if !sliding {
			hd, kv = int(cfg.GlobalHeadDim), int(cfg.NumGlobalKeyValueHeads)
		}
		q := int(cfg.NumAttentionHeads) * hd
		t[l+"input_layernorm.weight"] = ones(h)
		t[l+"post_attention_layernorm.weight"] = ones(h)
		t[l+"pre_feedforward_layernorm.weight"] = ones(h)
		t[l+"post_feedforward_layernorm.weight"] = ones(h)
		t[l+"self_attn.q_proj.weight"] = rnd(0.1, q, h)
		t[l+"self_attn.k_proj.weight"] = rnd(0.1, kv*hd, h)
		if sliding {
			t[l+"self_attn.v_proj.weight"] = rnd(0.1, kv*hd, h)
		}
		t[l+"self_attn.o_proj.weight"] = rnd(0.1, h, q)
		t[l+"self_attn.q_norm.weight"] = ones(hd)
		t[l+"self_attn.k_norm.weight"] = ones(hd)
		t[l+"mlp.gate_proj.weight"] = rnd(0.1, inter, h)
		t[l+"mlp.up_proj.weight"] = rnd(0.1, inter, h)
		t[l+"mlp.down_proj.weight"] = rnd(0.1, h, inter)
		t[l+"layer_scalar"] = mlx.FromValues([]float32{0.9}, 1)
	}
	return t
}

// shardOf is the tensors one node of a ring loads, chosen and renumbered as
// the loader chooses and renumbers them (shard.Keep, shard.RemapAll).
func shardOf(all map[string]*mlx.Array, r shard.Range, role shard.Role, cfg *TextConfig) map[string]*mlx.Array {
	m := shard.Model{Blocks: int(cfg.NumHiddenLayers), TiedEmbeddings: true}
	kept := map[string]*mlx.Array{}
	for name, a := range all {
		if shard.Keep(name, r, role, m) {
			kept[name] = a
		}
	}
	return shard.RemapAll(kept, r)
}

func wholeModel(cfg *TextConfig) *Model {
	m := &Model{TextConfig: cfg, Layers: make([]*DecoderLayer, cfg.NumHiddenLayers)}
	for i := range m.Layers {
		m.Layers[i] = &DecoderLayer{LayerIdx: int32(i), IsSliding: isLayerSliding(int32(i), cfg), KVShareDonor: -1}
	}
	return m
}

// A Gemma 4 divided between two machines computes what it computes whole: the
// head embeds and runs its blocks, the tail continues from the head's hidden
// state and applies the final norm, and the head's unembedding of that gives
// the same logits. The prompt is longer than the sliding window, and the cut
// falls between a sliding layer and the next, so both the window and the
// global position of each layer are exercised.
func TestASplitGemma4ComputesWhatTheWholeOneDoes(t *testing.T) {
	skipIfNoMLX(t)
	cfg := tinySplitConfig(t)
	all := randomTensors(cfg, rand.New(rand.NewSource(3)))

	L := 20
	if v := os.Getenv("GEMMA4_SPLIT_L"); v != "" {
		L, _ = strconv.Atoi(v)
	}
	ids := make([]int32, L)
	for i := range ids {
		ids[i] = int32((i*37 + 5) % int(cfg.VocabSize))
	}
	prompt := func() *batch.Batch {
		return &batch.Batch{InputIDs: mlx.FromValues(ids, 1, L), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(L)}}
	}

	whole := wholeModel(cfg)
	if err := whole.LoadWeights(all); err != nil {
		t.Fatal(err)
	}
	h, _ := whole.Forward(prompt(), whole.NewCaches())
	want := whole.Unembed(h)
	mlx.Eval(want)

	for _, cut := range []int{3, 7} {
		head, tail := wholeModel(cfg), wholeModel(cfg)
		head.SetShard(0, cut, true, false)
		tail.SetShard(cut, int(cfg.NumHiddenLayers)-cut, false, true)
		n := int(cfg.NumHiddenLayers)
		if err := head.LoadWeights(shardOf(all, shard.Range{Start: 0, End: cut}, shard.Head, cfg)); err != nil {
			t.Fatalf("cut %d, head: %v", cut, err)
		}
		if err := tail.LoadWeights(shardOf(all, shard.Range{Start: cut, End: n}, shard.Tail, cfg)); err != nil {
			t.Fatalf("cut %d, tail: %v", cut, err)
		}

		mid, _ := head.Forward(prompt(), head.NewCaches())
		cont := prompt()
		cont.Hidden = mid
		out, _ := tail.Forward(cont, tail.NewCaches())
		got := head.Unembed(out)
		mlx.Eval(got)

		w, g := want.Floats(), got.Floats()
		if len(w) != len(g) {
			t.Fatalf("cut %d: logits have %d values split and %d whole", cut, len(g), len(w))
		}
		worst, peak := 0.0, 0.0
		for i := range w {
			worst = math.Max(worst, math.Abs(float64(w[i]-g[i])))
			peak = math.Max(peak, math.Abs(float64(w[i])))
		}
		if worst > 1e-3*math.Max(peak, 1) {
			t.Errorf("cut %d: split logits differ from whole by up to %.5f (peak %.3f)", cut, worst, peak)
		}
		t.Logf("cut at %d: largest difference %.2e against a peak of %.2f", cut, worst, peak)
	}
}

// Decoding token by token after the prompt, the window slides on each step:
// the whole model's rotating caches drop the oldest position, and a split
// model's full caches must mask it. Logits agree at every step.
func TestASplitGemma4DecodesWhatTheWholeOneDoes(t *testing.T) {
	skipIfNoMLX(t)
	cfg := tinySplitConfig(t)
	all := randomTensors(cfg, rand.New(rand.NewSource(5)))
	n, cut := int(cfg.NumHiddenLayers), 7

	whole := wholeModel(cfg)
	if err := whole.LoadWeights(all); err != nil {
		t.Fatal(err)
	}
	head, tail := wholeModel(cfg), wholeModel(cfg)
	head.SetShard(0, cut, true, false)
	tail.SetShard(cut, n-cut, false, true)
	if err := head.LoadWeights(shardOf(all, shard.Range{Start: 0, End: cut}, shard.Head, cfg)); err != nil {
		t.Fatal(err)
	}
	if err := tail.LoadWeights(shardOf(all, shard.Range{Start: cut, End: n}, shard.Tail, cfg)); err != nil {
		t.Fatal(err)
	}
	wc, hc, tc := whole.NewCaches(), head.NewCaches(), tail.NewCaches()

	step := func(ids []int32, at int) (want, got []float32) {
		mk := func() *batch.Batch {
			return &batch.Batch{InputIDs: mlx.FromValues(ids, 1, len(ids)), SeqOffsets: []int32{int32(at)}, SeqQueryLens: []int32{int32(len(ids))}}
		}
		h, _ := whole.Forward(mk(), wc)
		w := whole.Unembed(h)
		mid, _ := head.Forward(mk(), hc)
		cont := mk()
		cont.Hidden = mid
		out, _ := tail.Forward(cont, tc)
		g := head.Unembed(out)
		mlx.Eval(w, g)
		return w.Floats(), g.Floats()
	}

	prompt := []int32{3, 14, 15, 92, 65, 35, 89, 79, 32, 38}
	pos := 0
	w, g := step(prompt, pos)
	pos += len(prompt)
	for i := range 12 {
		worst := 0.0
		for j := range w {
			worst = math.Max(worst, math.Abs(float64(w[j]-g[j])))
		}
		if worst > 1e-3 {
			t.Fatalf("at position %d the split logits differ from whole by %.4f", pos, worst)
		}
		next := int32((i*29 + 7) % int(cfg.VocabSize))
		w, g = step([]int32{next}, pos)
		pos++
	}
}

// A checkpoint whose structure does not survive a cut refuses to load split.
func TestAGemma4WithExpertsRefusesToSplit(t *testing.T) {
	skipIfNoMLX(t)
	cfg := tinySplitConfig(t)
	cfg.EnableMoeBlock = true
	m := wholeModel(cfg)
	m.SetShard(0, 3, true, false)
	if err := m.LoadWeights(map[string]*mlx.Array{}); err == nil {
		t.Fatal("a checkpoint with experts loaded split")
	}
}

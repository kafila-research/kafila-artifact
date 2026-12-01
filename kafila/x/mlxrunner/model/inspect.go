package model

import (
	"encoding/json"
	"fmt"
	"log/slog"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Inspect derives the placement-relevant shape of a model from its manifest,
// without loading any weights.
//
// A planner needs two facts before a single tensor is read: how many
// transformer blocks there are to divide, and whether the output projection is
// tied to the embedding. Both are cheap to obtain — the block count comes from
// tensor names in the manifest and the tie from config.json — so planning can
// happen before anything is committed to a node.
func Inspect(modelName string) (shard.Model, error) {
	root, err := Open(modelName)
	if err != nil {
		return shard.Model{}, fmt.Errorf("inspect %s: %w", modelName, err)
	}
	defer root.Close()

	return inspectRoot(root)
}

func inspectRoot(root *Root) (shard.Model, error) {
	layers := root.Manifest.GetTensorLayers("")
	if len(layers) == 0 {
		return shard.Model{}, fmt.Errorf("model has no tensor layers; it is not a safetensors model")
	}

	// The block count comes from the tensors themselves rather than from
	// config.json. What can be sharded is what is actually present, and a
	// config claiming more layers than the checkpoint ships would produce a
	// plan with a stage that owns nothing.
	//
	// The bytes are gathered in the same pass, because a planner needs to know
	// what a stage will have to read as well as how many stages there are: at
	// batch one a stage costs about what it costs to read what it holds
	// (session/cost.go).
	blocks := 0
	perBlock := map[int]int64{}
	var embedding, outputHead int64
	for _, l := range layers {
		switch kind, idx := shard.Classify(l.Name); kind {
		case shard.KindBlock:
			if idx+1 > blocks {
				blocks = idx + 1
			}
			perBlock[idx] += l.Size
		case shard.KindEmbedding:
			embedding += l.Size
		case shard.KindOutputHead:
			outputHead += l.Size
		}
	}
	if blocks == 0 {
		return shard.Model{}, fmt.Errorf("no transformer blocks found among %d tensors", len(layers))
	}

	m := shard.Model{Blocks: blocks}

	// The largest block rather than the mean, so a model whose blocks differ is
	// planned on the one that costs most.
	for _, b := range perBlock {
		if b > m.BlockBytes {
			m.BlockBytes = b
		}
	}
	m.HeadBytes = embedding

	// The tie is a property of the architecture, not of the tensor names: a
	// tied checkpoint still ships a separate lm_head holding a copy of the
	// embedding, so it can only be recognised from config.
	raw, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		// Without the tie flag the redundant lm_head is loaded, which costs
		// memory on the head but is not wrong. Worth a warning, not a failure.
		slog.Warn("cluster: could not read config.json; assuming untied embeddings", "error", err)
		return m, nil
	}

	var cfg struct {
		TieWordEmbeddings   bool `json:"tie_word_embeddings"`
		NumHiddenLayers     int  `json:"num_hidden_layers"`
		NumKeyValueHeads    int  `json:"num_key_value_heads"`
		NumAttentionHeads   int  `json:"num_attention_heads"`
		HeadDim             int  `json:"head_dim"`
		HiddenSize          int  `json:"hidden_size"`
		MaxPositionEmbedded int  `json:"max_position_embeddings"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		slog.Warn("cluster: could not parse config.json; assuming untied embeddings", "error", err)
		return m, nil
	}

	m.TiedEmbeddings = cfg.TieWordEmbeddings

	// What the head reads to turn a hidden state into a distribution over the
	// vocabulary. An untied checkpoint has its own matrix for it; a tied one
	// reuses the embedding, and the lm_head copy it still ships is not read.
	//
	// This is not the same question as which tensors the head must hold, which
	// catalogue.Holding answers. It is what the head reads *per token*, and the
	// embedding lookup is not part of it: a lookup reads one row.
	if !m.TiedEmbeddings && outputHead > 0 {
		m.HeadBytes = outputHead
	}

	// What the head keeps resident. A tied checkpoint rebuilds the projection
	// from the embedding and holds one tensor; an untied one holds both.
	m.HeadResident = embedding
	if !m.TiedEmbeddings {
		m.HeadResident += outputHead
	}

	// The cache cost of one token on one block. head_dim is declared by recent
	// checkpoints and derived from the hidden size where it is not.
	m.Context = cfg.MaxPositionEmbedded
	m.Hidden = cfg.HiddenSize
	if dim := cfg.HeadDim; dim > 0 || (cfg.HiddenSize > 0 && cfg.NumAttentionHeads > 0) {
		if dim == 0 {
			dim = cfg.HiddenSize / cfg.NumAttentionHeads
		}
		if kv := cfg.NumKeyValueHeads; kv > 0 {
			// Keys and values, at two bytes an element to match bf16 weights.
			m.KVBytesPerToken = int64(2 * kv * dim * 2)
		}
	}

	if cfg.NumHiddenLayers > 0 && cfg.NumHiddenLayers != blocks {
		// Not fatal — the tensors win — but it means one of the two is lying
		// about the model, which is worth knowing before trusting a plan.
		slog.Warn("cluster: block count disagrees with config",
			"from_tensors", blocks, "num_hidden_layers", cfg.NumHiddenLayers)
	}

	return m, nil
}

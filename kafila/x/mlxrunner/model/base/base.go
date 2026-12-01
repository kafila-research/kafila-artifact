package base

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"sync"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/tokenizer"
)

// Model is the interface that model implementations must satisfy.
type Model interface {
	// LoadWeights receives all tensors loaded from the manifest and assigns
	// them to model fields. Model-specific logic (MLA absorption, expert
	// stacking, quantized layer creation) happens here.
	LoadWeights(tensors map[string]*mlx.Array) error

	// NewCaches builds the cache slots this model's layers need.
	NewCaches() []cache.Cache

	// Forward returns the hidden state to unembed and the state a draft
	// model conditions on; plain models return the final hidden for both.
	Forward(b *batch.Batch, cache []cache.Cache) (hidden, auxHidden *mlx.Array)
	Unembed(x *mlx.Array) *mlx.Array

	Tokenizer() *tokenizer.Tokenizer
	MaxContextLength() int
}

// Sharded is an optional interface for models that can hold a contiguous range
// of transformer blocks rather than the whole stack.
//
// Most of what a shard needs is already true of these implementations: Forward
// ranges over the Layers slice and NewCaches sizes itself from it, so a shorter
// slice is coherent on its own. What a model cannot infer is which ends of the
// pipeline it is responsible for — whether to embed input tokens or receive a
// hidden state, and whether to apply the final norm — because that depends on
// where it sits among its peers rather than on anything in the checkpoint.
//
// SetShard is called after construction and before LoadWeights. A model that
// does not implement this runs whole, which is what every caller outside the
// cluster path wants.
type Sharded interface {
	Model

	// SetShard tells the model it owns count blocks starting at block first,
	// and whether it is the head (owns the embedding, the output projection and
	// the sampler) or the tail (owns the final norm). Tensors are handed to
	// LoadWeights renumbered from zero, so most models need only count; first
	// is for those whose blocks differ by where they sit in the whole model,
	// as Gemma 3's alternate sliding-window and global attention.
	SetShard(first, count int, head, tail bool)
}

// ShardState is the part of Sharded every family shares: which blocks of the
// whole model this one holds, and which ends of the pipeline it owns. A
// family embeds it, calls Hold from its SetShard, and builds only what is its
// own: its blocks, which differ from family to family.
type ShardState struct {
	split      bool
	first      int
	head, tail bool
}

// Hold records that the model holds blocks from first, and whether it is the
// head (embedding, output projection, sampler) or the tail (final norm).
func (s *ShardState) Hold(first int, head, tail bool) {
	s.split, s.first, s.head, s.tail = true, first, head, tail
}

// Split reports whether the model holds part of a ring rather than all of it.
func (s *ShardState) Split() bool { return s.split }

// First is the global index of the model's first block: zero unsplit.
func (s *ShardState) First() int { return s.first }

// OwnsHead reports whether the model embeds input tokens and owns the output
// projection, and OwnsTail whether it applies the final norm. A model run
// whole owns both ends.
func (s *ShardState) OwnsHead() bool { return !s.split || s.head }
func (s *ShardState) OwnsTail() bool { return !s.split || s.tail }

// Distributed is an optional interface for models that keep cache state
// somewhere other than this process.
//
// The runner reuses cache across requests by rewinding the caches it holds to a
// prefix the previous request left behind. That is sound for a model whose
// state is entirely here, and wrong for one that is not: rewinding the local
// caches while the other nodes keep appending leaves them attending over the
// previous request's keys, and the model answers a question nobody asked. The
// symptom is a fluent, confident reply on the wrong subject, which is a great
// deal harder to recognise as a cache bug than a crash would be.
//
// A model that implements this keeps each request's state under its own name on
// every node, so requests do not read each other's keys, and is told when one
// ends so the state can be freed. The runner drops its own reuse state to
// match, since it can only rewind the caches in this process.
type Distributed interface {
	Model

	// Reset clears all cache state everywhere, including on nodes this process
	// does not own. It is the recovery path, not the per-request one.
	Reset() error

	// Release frees the state one finished request left behind. Called when a
	// generation ends, however it ended: a node has no other way to learn that
	// a request is over, and an abandoned one would otherwise stay resident.
	Release(sequence string) error
}

// Resumable is a distributed model whose nodes can keep a finished request's
// cache state for a later request that continues it: a conversation's next
// turn, whose prompt is the last one's prompt and reply and something more.
//
// Each node already rolls its caches back when a frame starts behind them,
// which is how speculation's rejected drafts are dropped. So a request that
// takes over a kept one's name and starts where its prompt first differs
// needs nothing new from the nodes: they rewind as its first frame arrives.
type Resumable interface {
	Distributed

	// Offset is how far a request's caches rest, here and, once its frames
	// are back, on every node.
	Offset(sequence string) int

	// RewindsAnywhere reports whether every cache can roll back to any earlier
	// position. A sliding window cannot once it has wrapped, so a model with
	// one only resumes a request that continues all of what was kept.
	RewindsAnywhere() bool
}

// PromptChunker is a distributed model that says how a prompt should cross its
// links: in frames of PromptChunk tokens, with PromptWindow of them in flight
// at once. Both follow what the links were measured to carry.
type PromptChunker interface {
	Dispatcher

	PromptChunk() int
	PromptWindow() int
}

// Dispatcher is a distributed model whose forward can be split into sending a
// frame and awaiting its return.
//
// On a ring the frame spends most of its life on the network, and the caller
// may have useful work for that time: a speculating runner drafts the next
// round's likely continuations while the current one is being verified.
// Dispatch runs the local blocks and sends; the returned await blocks until
// the frame comes back and yields what Forward would have. Neither holds the
// MLX thread across the wait.
type Dispatcher interface {
	Distributed

	Dispatch(b *batch.Batch) (await func() (hidden, auxHidden *mlx.Array), err error)
}

// DraftModel is an auxiliary model alongside a target that proposes speculative
// tokens.
type DraftModel interface {
	// LoadWeights assigns manifest tensors to the draft model's fields. An
	// inline head has nothing to do here; its weights load with the target's.
	LoadWeights(tensors map[string]*mlx.Array) error

	// NewCaches builds the cache slots this draft model writes, or nil
	// when it keeps no KV.
	NewCaches() []cache.Cache

	// Forward consumes b.Hidden (the draft-conditioning state) and returns
	// its hidden plus the aux hidden that seeds the next step. targetCaches
	// is read-only, for drafts that attend over the target's history.
	Forward(b *batch.Batch, targetCaches, draftCaches []cache.Cache) (hidden, auxHidden *mlx.Array)

	// Unembed projects a hidden state to vocabulary logits.
	Unembed(x *mlx.Array) *mlx.Array
}

// BlockDraft is a DraftModel that drafts a whole block per forward (block
// diffusion), conditioned on features tapped from target layers rather than
// the final hidden state.
type BlockDraft interface {
	DraftModel

	// BlockParams returns the trained block length and the mask token
	// standing in for undrafted positions.
	BlockParams() (blockSize int, maskToken int32)
}

// SelfDraft is implemented by models whose draft head ships inline with the
// target weights; it returns the head, or nil when the checkpoint shipped none.
type SelfDraft interface {
	SelfDraft() DraftModel
}

var (
	mu            sync.Mutex
	registry      = make(map[string]func(root *model.Root) (Model, error))
	draftRegistry = make(map[string]func(root *model.Root, target Model) (DraftModel, error))
	splittable    = make(map[string]bool)
)

// RegisterSplittable records that the models built for these architectures
// implement Sharded, so they can be divided across a ring. A package calls it
// beside its compile-time assertion that its model does, which is what keeps
// the two from disagreeing. Anything offered to a group as a model it can run
// across its machines has to be splittable.
func RegisterSplittable(arch ...string) {
	mu.Lock()
	defer mu.Unlock()
	for _, a := range arch {
		splittable[a] = true
	}
}

// Splittable reports whether arch's models can be divided across a ring.
func Splittable(arch string) bool {
	mu.Lock()
	defer mu.Unlock()
	return splittable[arch]
}

// Register registers a model constructor by architecture name.
// Called from init() in model packages. Panics on duplicate registration.
func Register(arch string, fn func(root *model.Root) (Model, error)) {
	mu.Lock()
	defer mu.Unlock()

	if _, exists := registry[arch]; exists {
		panic(fmt.Sprintf("model architecture %q already registered", arch))
	}
	registry[arch] = fn
}

// RegisterDraft registers a draft model constructor by architecture name.
func RegisterDraft(arch string, fn func(root *model.Root, target Model) (DraftModel, error)) {
	mu.Lock()
	defer mu.Unlock()

	if _, exists := draftRegistry[arch]; exists {
		panic(fmt.Sprintf("draft model architecture %q already registered", arch))
	}
	draftRegistry[arch] = fn
}

// New reads config.json from the manifest, detects the architecture, looks up
// the registered constructor, and calls it to create the model (with config
// parsed and struct created, but weights not yet loaded).
func New(root *model.Root) (Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("failed to read config.json: %w", err)
	}

	var archConfig struct {
		Architectures []string `json:"architectures"`
	}
	if err := json.Unmarshal(configData, &archConfig); err != nil {
		return nil, fmt.Errorf("failed to parse config.json: %w", err)
	}

	if len(archConfig.Architectures) == 0 {
		return nil, fmt.Errorf("no architectures found in config.json")
	}

	arch := archConfig.Architectures[0]
	slog.Info("Model architecture", "arch", arch)

	mu.Lock()
	fn, ok := registry[arch]
	mu.Unlock()

	if !ok {
		return nil, fmt.Errorf("unsupported architecture: %s", arch)
	}

	return fn(root)
}

// NewDraft constructs the draft model described by the manifest config, if any.
func NewDraft(root *model.Root, target Model) (DraftModel, error) {
	if root == nil || root.Draft == nil {
		return nil, nil
	}

	configPath := root.Draft.Config
	if configPath == "" {
		configPath = "draft/config.json"
	}
	configData, err := root.Manifest.ReadConfig(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read %s: %w", configPath, err)
	}

	var archConfig struct {
		Architectures []string `json:"architectures"`
		ModelType     string   `json:"model_type"`
	}
	if err := json.Unmarshal(configData, &archConfig); err != nil {
		return nil, fmt.Errorf("failed to parse %s: %w", configPath, err)
	}

	arch := root.Draft.Architecture
	if arch == "" && len(archConfig.Architectures) > 0 {
		arch = archConfig.Architectures[0]
	}
	if arch == "" {
		arch = archConfig.ModelType
	}
	if arch == "" {
		return nil, fmt.Errorf("no draft architecture found in %s", configPath)
	}
	slog.Info("Draft model architecture", "arch", arch)

	mu.Lock()
	fn, ok := draftRegistry[arch]
	mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("unsupported draft architecture: %s", arch)
	}

	return fn(root, target)
}

// Weights returns a function that loads model weights, then pins all
// arrays reachable from the model struct and sweeps everything else.
func Weights(m Model) func(map[string]*mlx.Array) error {
	return func(tensors map[string]*mlx.Array) error {
		if err := m.LoadWeights(tensors); err != nil {
			return err
		}

		collected := mlx.Collect(m)
		for _, arr := range collected {
			mlx.Pin(arr)
		}
		mlx.Sweep()
		mlx.Eval(collected...)

		return nil
	}
}

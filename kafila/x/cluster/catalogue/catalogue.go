// Package catalogue is what a session can choose to run.
//
// A group's first question is not "how fast will this model be" but "what can we
// run at all", and that is answerable before anybody fetches a byte. Each entry
// describes a model precisely enough to decide whether a particular set of
// machines could hold it, split as the planner would split it.
//
// # Why metadata rather than inspection
//
// model.Inspect reads a checkpoint that is already on this machine, which is
// exactly backwards for a question about models we have *not* got. The figures
// here come from the safetensors header and config.json, which together are a
// few tens of kilobytes over HTTP against gigabytes of weights — for
// Qwen3-0.6B, 35 KB describes 1.19 GB.
//
// The risk that buys is drift: an entry that disagrees with the checkpoint plans
// a model that loads and then fails, which is worse than refusing to plan it.
// The test in this package inspects any model present locally and asserts the
// catalogue agrees, so drift fails a build rather than a session.
package catalogue

import (
	"embed"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

//go:embed catalogue.json
var raw []byte

// Model is one entry: enough to decide feasibility without the weights.
type Model struct {
	Name         string `json:"name"`
	Repo         string `json:"repo"`
	Architecture string `json:"architecture"`

	// Revision is the repository commit every member fetches, so a session
	// whose members fetch at different times still holds one checkpoint,
	// and a record can say which. Empty fetches the repository's main
	// branch as it stands, which is the older behaviour and cannot be
	// pinned after the fact.
	Revision string `json:"revision,omitempty"`

	// DType is the precision most of the weights are stored in, by bytes,
	// as the checkpoint's own headers state it ("BF16", "F16", "U32" for
	// packed quantized weights).
	DType string `json:"dtype,omitempty"`

	// Quantization is how the weights are quantized where they are, as the
	// checkpoint's config states it ("int8, group 64, affine"): with packed
	// weights DType names only the packing.
	Quantization string `json:"quantization,omitempty"`

	// Licence is recorded because it decides what may be republished, which is
	// a different question from what may be downloaded, and the difference is
	// easy to forget once a model is working.
	Licence string `json:"licence"`

	Blocks  int `json:"blocks"`
	Hidden  int `json:"hidden"`
	KVHeads int `json:"kv_heads"`
	HeadDim int `json:"head_dim"`
	Context int `json:"context"`

	// Heads, Intermediate and Vocab complete the shape: attention heads, the
	// MLP's width and the vocabulary. A decode step's cost depends on the
	// shape rather than on the weights, so these are what a machine needs to
	// price a model it has never fetched (mlx.DraftStepCost).
	Heads        int `json:"heads"`
	Intermediate int `json:"intermediate"`
	Vocab        int `json:"vocab"`

	// Tokenizer is a digest of the vocabulary the model writes in, every
	// token with its id (TokenizerDigest). Two models whose digests agree
	// verify each other's tokens directly, which is what a drafter needs to
	// pre-draft; Vocab, a size, cannot say so.
	Tokenizer string `json:"tokenizer,omitempty"`

	// TiedEmbeddings means the output projection is the embedding. The
	// checkpoint may still ship a separate lm_head holding a byte-for-byte
	// copy, which the runner ignores.
	TiedEmbeddings bool `json:"tied_embeddings"`

	// BlockBytes is the largest single transformer block. Blocks in these
	// models are uniform, and taking the largest keeps the estimate on the safe
	// side where they are not.
	BlockBytes int64 `json:"block_bytes"`

	// UnevenBlocks marks a model whose blocks differ in size: Gemma 4's
	// full-attention blocks have wider heads than its sliding ones. The
	// shape fields then describe the common block, and BlockBytes stays the
	// largest, so a plan is never short of room for any block it assigns.
	UnevenBlocks bool `json:"uneven_blocks,omitempty"`

	// SharedBytes is everything that is not a block: embedding, final norm,
	// and the lm_head copy where one is shipped.
	SharedBytes int64 `json:"shared_bytes"`

	// EmbeddingBytes is the part of SharedBytes that cannot be split across the
	// ring, and therefore lands whole on the head (§8.2).
	EmbeddingBytes int64 `json:"embedding_bytes"`

	TotalBytes int64 `json:"total_bytes"`

	// Title, Blurb and Tags are how the model is shown to people choosing
	// one: a name without the version punctuation, one sentence of what it
	// is good for, and what it can do (TagThinks).
	Title string   `json:"title"`
	Blurb string   `json:"blurb"`
	Tags  []string `json:"tags,omitempty"`

	// Parser names the built-in parser that reads the model's replies, which
	// is what separates its thinking from its answer (model/parsers), and
	// Template the chat template its prompts are written with
	// (templates/<name>.gotmpl). Together they are what makes a model
	// chattable rather than only runnable.
	Parser   string `json:"parser,omitempty"`
	Template string `json:"template"`
}

// TagThinks marks a model that can think before it answers.
const TagThinks = "thinks"

//go:embed templates/*.gotmpl
var templates embed.FS

// ChatTemplate is the template the model's prompts are written with.
func (m Model) ChatTemplate() (string, error) {
	b, err := templates.ReadFile("templates/" + m.Template + ".gotmpl")
	if err != nil {
		return "", fmt.Errorf("catalogue: %s names template %q, which the catalogue does not have", m.Name, m.Template)
	}
	return string(b), nil
}

// All is the catalogue, smallest first.
func All() []Model {
	var out []Model
	if err := json.Unmarshal(raw, &out); err != nil {
		panic("catalogue: the embedded catalogue does not parse: " + err.Error())
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalBytes < out[j].TotalBytes })
	return out
}

// ByName finds one entry.
func ByName(name string) (Model, bool) {
	for _, m := range All() {
		if m.Name == name {
			return m, true
		}
	}
	return Model{}, false
}

// KVBytesPerToken is what one token of context costs on one node, per block it
// holds.
//
// Keys and values, both of them, across the key/value heads: the attention
// heads do not each carry their own copy under grouped-query attention, which
// is what makes these models affordable to serve at all. Two bytes per element,
// matching the bf16 weights.
func (m Model) KVBytesPerToken() int64 {
	return int64(2 /* K and V */ * m.KVHeads * m.HeadDim * 2 /* bf16 */)
}

// Holding is what one machine must have free to hold a range of blocks.
//
// head adds the embedding, which cannot be divided: on Qwen3-0.6B that is 311 MB
// against 31.5 MB a block, so a planner treating nodes symmetrically hands the
// head a range it cannot hold.
//
// KV is counted at the context and concurrency the session intends to serve,
// because a plan that omits it declares a model feasible that then cannot serve
// two people (§8.2).
func (m Model) Holding(blocks int, head bool, context, concurrency int) int64 {
	if concurrency < 1 {
		concurrency = 1
	}
	if context <= 0 || context > m.Context {
		context = m.Context
	}

	weights := int64(blocks) * m.BlockBytes
	if head {
		weights += m.EmbeddingBytes
	}
	kv := int64(blocks) * m.KVBytesPerToken() * int64(context) * int64(concurrency)
	return weights + kv
}

// Fit is one machine's part of a candidate plan.
type Fit struct {
	Name   string
	Blocks int
	Head   bool
	Needs  int64
	Has    int64
}

// Fits reports whether this machine has room.
func (f Fit) Fits() bool { return f.Has >= f.Needs }

// Feasible divides a model across machines in proportion to what each can hold,
// and reports whether every one of them can then hold its share.
//
// It is proportional rather than clever on purpose: this answers "could this
// group run this model", and a better split can only improve the answer. What it
// must not do is say yes to something that will not load, so the head's
// indivisible embedding is charged to the head before anything is divided.
func Feasible(m Model, machines []Machine, context, concurrency int) ([]Fit, bool) {
	if len(machines) == 0 || m.Blocks < len(machines) {
		return nil, false
	}

	// The head's share is reduced by what the embedding already costs it,
	// measured in blocks, so the machine carrying the indivisible part is not
	// also handed a full share of the divisible part.
	budget := make([]int64, len(machines))
	var total int64
	for i, mc := range machines {
		b := mc.Usable
		if i == 0 {
			b -= m.EmbeddingBytes
		}
		if b < 0 {
			b = 0
		}
		budget[i] = b
		total += b
	}
	if total == 0 {
		return nil, false
	}

	sizes := make([]int, len(machines))
	assigned := 0
	for i := range machines {
		sizes[i] = int(int64(m.Blocks) * budget[i] / total)
		assigned += sizes[i]
	}
	for i := 0; assigned < m.Blocks; i = (i + 1) % len(machines) {
		sizes[i]++
		assigned++
	}

	out := make([]Fit, len(machines))
	ok := true
	for i, mc := range machines {
		f := Fit{
			Name: mc.Name, Blocks: sizes[i], Head: i == 0, Has: mc.Usable,
			Needs: m.Holding(sizes[i], i == 0, context, concurrency),
		}
		if sizes[i] == 0 || !f.Fits() {
			ok = false
		}
		out[i] = f
	}
	return out, ok
}

// Machine is what a member brings.
type Machine struct {
	Name   string
	Usable int64
}

// Frontier is the catalogue answered against one set of machines: which models
// this group could run, largest first, since the largest that fits is usually
// the interesting one.
//
// This is the half of §8.3's frontier that needs no rate estimate — memory
// feasibility only. What it cannot say is whether any of them would be fast
// enough to be worth running; that needs the cost model, and C3's refusal.
func Frontier(machines []Machine, context, concurrency int) []Verdict {
	all := All()
	out := make([]Verdict, 0, len(all))
	for i := len(all) - 1; i >= 0; i-- {
		fits, ok := Feasible(all[i], machines, context, concurrency)
		out = append(out, Verdict{Model: all[i], Fits: fits, Feasible: ok})
	}
	return out
}

// Verdict is one model against one group.
type Verdict struct {
	Model    Model
	Fits     []Fit
	Feasible bool
}

// Why explains a refusal in terms of the machine that could not hold its share.
func (v Verdict) Why() string {
	if v.Feasible {
		return ""
	}
	for _, f := range v.Fits {
		if f.Blocks == 0 {
			return fmt.Sprintf("%s would hold no blocks", f.Name)
		}
		if !f.Fits() {
			role := ""
			if f.Head {
				role = " as head, including the embedding"
			}
			return fmt.Sprintf("%s needs %.1f GiB for %d blocks%s, but has %.1f GiB",
				f.Name, float64(f.Needs)/(1<<30), f.Blocks, role, float64(f.Has)/(1<<30))
		}
	}
	return "the model has fewer blocks than the session has machines"
}

// BytesPerWeight is what one weight costs to hold: two bytes unquantized,
// and for affine quantization its bits plus a two-byte scale and a two-byte
// bias shared by each group, as mlx-lm stores them ("int8, group 64, affine"
// is 1.0625 bytes).
func (m Model) BytesPerWeight() float64 {
	if bits, group, _, ok := m.Quantized(); ok {
		return float64(bits)/8 + 4/float64(group)
	}
	return 2
}

// Quantized is how the checkpoint quantizes its matrices, read from
// Quantization ("int8, group 64, affine"): bits per weight, weights per
// group and the mode, or false where it stores them unquantized.
func (m Model) Quantized() (bits, group int, mode string, ok bool) {
	if n, _ := fmt.Sscanf(m.Quantization, "int%d, group %d, %s", &bits, &group, &mode); n == 3 && bits > 0 && group > 0 {
		return bits, group, mode, true
	}
	return 0, 0, "", false
}

// Ref is the repository as fetches name it: with "@revision" where one is
// pinned.
func (m Model) Ref() string {
	if m.Revision == "" {
		return m.Repo
	}
	return m.Repo + "@" + m.Revision
}

// Spec is this entry in the terms a planner divides in.
//
// The hand-off between the two questions this codebase keeps apart: the
// catalogue settles what a model is and which groups could run it, and hands
// over exactly the figures the division needs. Doing the conversion here rather
// than at each call site means one definition of what a block costs, instead of
// one per caller that can drift.
func (m Model) Spec() shard.Model {
	head := m.EmbeddingBytes
	if !m.TiedEmbeddings {
		// An untied checkpoint keeps both the embedding and a separate output
		// matrix resident on the head.
		head = m.SharedBytes
	}
	return shard.Model{
		Blocks:          m.Blocks,
		TiedEmbeddings:  m.TiedEmbeddings,
		BlockBytes:      m.BlockBytes,
		HeadBytes:       m.EmbeddingBytes,
		HeadResident:    head,
		KVBytesPerToken: m.KVBytesPerToken(),
		Context:         m.Context,
		Hidden:          m.Hidden,
	}
}

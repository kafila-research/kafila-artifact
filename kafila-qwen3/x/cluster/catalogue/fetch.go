package catalogue

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Describing a model without downloading it.
//
// A group deciding what to run needs to know what each candidate would cost
// before anybody commits to one, and the answer is a few tens of kilobytes
// against gigabytes of weights. A safetensors file begins with a header naming
// every tensor, its type, its shape and the byte range it occupies; config.json
// supplies what the tensor names cannot say, such as whether the output
// projection is tied. Between them there is nothing left to guess.
//
// This is the catalogue's job and not the planner's. What a model is, and which
// models a group could run, is a question answered before anything is chosen.
// How to divide the one they chose is a different question, asked afterwards,
// and the two do not share code by design.

// Host is where models are fetched from. It is a variable so a test can point
// it at a local server, and so an air-gapped deployment can point it elsewhere.
var Host = "https://huggingface.co"

// headerLimit is how much of a safetensors header will be read.
//
// The header is JSON naming every tensor. A 40-block model runs to a few tens of
// kilobytes; a megabyte is far beyond anything real and stops a malformed or
// hostile length prefix from asking for a gigabyte of memory.
const headerLimit = 1 << 20

// Fetch describes the model in a repository, reading only its metadata.
//
// On Qwen3-0.6B this is about 35 KB to describe 1.19 GB.
func Fetch(ctx context.Context, repo string) (Model, error) {
	m := Model{Repo: repo, Name: shortName(repo)}

	cfg, err := fetchConfig(ctx, repo)
	if err != nil {
		return Model{}, err
	}
	m.Architecture = cfg.architecture()
	m.TiedEmbeddings = cfg.TieWordEmbeddings
	m.Hidden = cfg.HiddenSize
	m.KVHeads = cfg.NumKeyValueHeads
	m.Context = cfg.MaxPositionEmbeddings
	m.HeadDim = cfg.HeadDim
	if m.HeadDim == 0 && cfg.NumAttentionHeads > 0 {
		m.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}

	files, err := weightFiles(ctx, repo)
	if err != nil {
		return Model{}, err
	}

	perBlock := map[int]int64{}
	for _, f := range files {
		tensors, _, err := fetchHeader(ctx, repo, f)
		if err != nil {
			return Model{}, err
		}
		for name, t := range tensors {
			size := t.size()
			m.TotalBytes += size

			switch kind, idx := shard.Classify(name); kind {
			case shard.KindBlock:
				perBlock[idx] += size
				if idx+1 > m.Blocks {
					m.Blocks = idx + 1
				}
			case shard.KindEmbedding:
				m.EmbeddingBytes += size
				m.SharedBytes += size
			default:
				// Everything that is not a block is carried by whichever node
				// owns that end of the model, so it counts as shared.
				m.SharedBytes += size
			}
		}
	}

	if m.Blocks == 0 {
		return Model{}, fmt.Errorf("catalogue: %s has no transformer blocks among its tensors", repo)
	}

	// The largest block rather than the mean, so a model whose blocks differ is
	// described by the one that costs most.
	for _, b := range perBlock {
		if b > m.BlockBytes {
			m.BlockBytes = b
		}
	}

	if cfg.NumHiddenLayers > 0 && cfg.NumHiddenLayers != m.Blocks {
		return m, fmt.Errorf("catalogue: %s ships %d blocks and its config declares %d",
			repo, m.Blocks, cfg.NumHiddenLayers)
	}
	return m, nil
}

// tensor is one entry of a safetensors header.
type tensor struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

// size is what this tensor occupies, taken from the byte range it declares
// rather than computed from its shape. The file says where it ends; deriving it
// again from dtype and shape would be a second opinion able to disagree.
func (t tensor) size() int64 {
	if len(t.Offsets) != 2 || t.Offsets[1] < t.Offsets[0] {
		return 0
	}
	return t.Offsets[1] - t.Offsets[0]
}

type config struct {
	Architectures         []string `json:"architectures"`
	TieWordEmbeddings     bool     `json:"tie_word_embeddings"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	HiddenSize            int      `json:"hidden_size"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads"`
	HeadDim               int      `json:"head_dim"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
}

func (c config) architecture() string {
	if len(c.Architectures) > 0 {
		return c.Architectures[0]
	}
	return ""
}

func fetchConfig(ctx context.Context, repo string) (config, error) {
	body, err := get(ctx, url(repo, "config.json"), "")
	if err != nil {
		return config{}, fmt.Errorf("catalogue: %s config.json: %w", repo, err)
	}
	defer body.Close()

	var c config
	if err := json.NewDecoder(body).Decode(&c); err != nil {
		return config{}, fmt.Errorf("catalogue: %s config.json will not parse: %w", repo, err)
	}
	return c, nil
}

// weightFiles is the safetensors files a repository holds, in a stable order.
//
// A model small enough to ship as one file has no index; a larger one has an
// index naming the shard each tensor lives in. Both are handled because the
// interesting models are the large ones and the convenient ones are small.
func weightFiles(ctx context.Context, repo string) ([]string, error) {
	body, err := get(ctx, url(repo, "model.safetensors.index.json"), "")
	if err == nil {
		defer body.Close()
		var index struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.NewDecoder(body).Decode(&index); err != nil {
			return nil, fmt.Errorf("catalogue: %s index will not parse: %w", repo, err)
		}
		seen := map[string]bool{}
		var out []string
		for _, f := range index.WeightMap {
			if !seen[f] {
				seen[f] = true
				out = append(out, f)
			}
		}
		sort.Strings(out)
		return out, nil
	}

	// No index: one file, which is the ordinary case for a small model.
	return []string{"model.safetensors"}, nil
}

// fetchHeader reads the tensor table at the start of a safetensors file.
//
// Two requests: eight bytes for the header's length, then the header itself.
// The alternative is guessing a length, and a guess that is too small silently
// truncates the table.
//
// The second return value is where tensor data begins, which is what turns a
// tensor's data_offsets into a byte range of the file. Describing a model does
// not need it; fetching one does.
func fetchHeader(ctx context.Context, repo, file string) (map[string]tensor, int64, error) {
	u := url(repo, file)

	prefix, err := get(ctx, u, "bytes=0-7")
	if err != nil {
		return nil, 0, fmt.Errorf("catalogue: %s %s: %w", repo, file, err)
	}
	var length [8]byte
	_, err = io.ReadFull(prefix, length[:])
	prefix.Close()
	if err != nil {
		return nil, 0, fmt.Errorf("catalogue: %s %s: no length prefix: %w", repo, file, err)
	}

	n := binary.LittleEndian.Uint64(length[:])
	if n == 0 || n > headerLimit {
		return nil, 0, fmt.Errorf("catalogue: %s %s declares a %d-byte header, which is not credible", repo, file, n)
	}

	body, err := get(ctx, u, fmt.Sprintf("bytes=8-%d", 8+n-1))
	if err != nil {
		return nil, 0, fmt.Errorf("catalogue: %s %s header: %w", repo, file, err)
	}
	defer body.Close()

	raw := map[string]json.RawMessage{}
	if err := json.NewDecoder(io.LimitReader(body, headerLimit)).Decode(&raw); err != nil {
		return nil, 0, fmt.Errorf("catalogue: %s %s header will not parse: %w", repo, file, err)
	}

	out := make(map[string]tensor, len(raw))
	for name, entry := range raw {
		if name == "__metadata__" {
			continue
		}
		var t tensor
		if err := json.Unmarshal(entry, &t); err != nil {
			continue
		}
		out[name] = t
	}
	return out, int64(8 + n), nil
}

func url(repo, file string) string {
	return fmt.Sprintf("%s/%s/resolve/main/%s", strings.TrimRight(Host, "/"), repo, file)
}

// How long a request may go without producing anything.
//
// Deliberately not a deadline on the whole request. A header is 35 KB and an
// embedding is 311 MB, and any single number large enough for the second is
// useless for the first; worse, a deadline sized for a fast link fails an
// entire fetch on a slow one, which is the link most likely to be running this.
// What is actually worth giving up on is a host that has stopped sending, and
// that is the same duration whatever the size.
const (
	headerTimeout = 30 * time.Second // to the first byte
	stallTimeout  = 60 * time.Second // between bytes thereafter
)

// weightClient is separate from the default so a large transfer's connection
// settings are this package's business and not the process's.
var weightClient = &http.Client{
	Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		ResponseHeaderTimeout: headerTimeout,
		MaxIdleConnsPerHost:   maxFetchWorkers,
		ForceAttemptHTTP2:     true,
	},
}

// get fetches a file, optionally a byte range of one.
//
// A range request is what makes this cheap: without it, describing a model means
// downloading it, which is the thing being avoided.
func get(ctx context.Context, u, byteRange string) (io.ReadCloser, error) {
	ctx, cancel := context.WithCancel(ctx)

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		cancel()
		return nil, err
	}
	if byteRange != "" {
		req.Header.Set("Range", byteRange)
	}

	resp, err := weightClient.Do(req)
	if err != nil {
		cancel()
		return nil, err
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		resp.Body.Close()
		cancel()
		return nil, fmt.Errorf("%s: %s", u, resp.Status)
	}

	// The cancel travels with the body so the request is not left open, and is
	// called when the caller closes what it was given.
	return &cancelOnClose{ReadCloser: resp.Body, cancel: cancel, stall: newStall(cancel)}, nil
}

type cancelOnClose struct {
	io.ReadCloser
	cancel context.CancelFunc
	stall  *time.Timer
}

// Read keeps the stall timer alive. A transfer that is still moving, however
// slowly, is not a transfer worth abandoning; one that has stopped is.
func (c *cancelOnClose) Read(p []byte) (int, error) {
	n, err := c.ReadCloser.Read(p)
	if n > 0 && c.stall != nil {
		c.stall.Reset(stallTimeout)
	}
	return n, err
}

func (c *cancelOnClose) Close() error {
	if c.stall != nil {
		c.stall.Stop()
	}
	err := c.ReadCloser.Close()
	c.cancel()
	return err
}

// shortName is a repository's last path element, lowercased: the name a person
// would use for it.
func shortName(repo string) string {
	if i := strings.LastIndex(repo, "/"); i >= 0 {
		repo = repo[i+1:]
	}
	return strings.ToLower(repo)
}

// newStall gives up on a response that has stopped arriving, by cancelling the
// request that produced it.
func newStall(cancel context.CancelFunc) *time.Timer {
	return time.AfterFunc(stallTimeout, cancel)
}

package catalogue

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/x/imagegen/manifest"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Fetching only the weights a shard will use.
//
// The point of splitting a model is that no machine holds all of it, and a
// machine that must download all of it to hold a fifth has given that up before
// it starts: on a 30 GB model, four members would move 120 GB between them to
// run something that occupies 30. The blocks a member will not own are bytes it
// never needs to see.
//
// What makes this possible is that a safetensors file says where every tensor
// begins and ends, and HTTP can ask for a byte range. The catalogue already
// reads those headers to describe a model without downloading it (fetch.go);
// the same headers say which ranges to ask for.
//
// Which tensors a shard needs is not decided here. shard.Keep is the rule the
// loader itself applies, and calling it rather than restating it is what stops
// the two from drifting into disagreement -- a fetcher that keeps less than the
// loader wants produces a shard that cannot start, and one that keeps more
// quietly gives back the bytes the split was meant to save.

// Progress reports what a fetch has done so far. Bytes are the ones that
// crossed the network: a tensor already present is counted in Have, not Bytes.
type Progress struct {
	Tensor      string
	Done, Total int
	Bytes       int64 // fetched so far
	Want        int64 // this shard's total
}

// defaultFetchWorkers is how many tensors are fetched at once.
//
// A block is tens of small tensors and one connection spends most of a small
// transfer waiting, so serial fetching leaves a link idle. Eight is enough to
// fill a consumer link without being the sort of parallelism a public host
// would consider abuse.
const defaultFetchWorkers = 8

// maxFetchWorkers bounds what KAFILA_FETCH_WORKERS can ask for. The limit is
// not about this machine -- it is about how much of a public host's capacity
// one client should take, and every node in a session asks at once.
const maxFetchWorkers = 64

// fetchWorkers is the default raised for links that can use it.
//
// The right number is a property of the link, not of the program: measured on
// one datacentre connection, 440 MB took 42s at 8, 26s at 16 and 22s at 32.
// The default stays low because the common case is somebody's home connection
// and the cost of guessing high there is borne by huggingface.co, but a fleet
// filling 35 GB shards before a paid experiment should say so:
//
//	KAFILA_FETCH_WORKERS=16
//
// A value that is not a positive number is ignored rather than refused --
// nothing here is worth failing a fetch over.
func fetchWorkers() int {
	n, err := strconv.Atoi(os.Getenv("KAFILA_FETCH_WORKERS"))
	if err != nil || n < 1 {
		return defaultFetchWorkers
	}
	return min(n, maxFetchWorkers)
}

// FetchShard downloads the tensors an assignment needs and returns the name the
// loader can open them under.
//
// The name is the model's, qualified by the range held -- qwen3-8b:16-36 --
// because what lands is not the model. A store entry claiming to be qwen3-8b
// while holding twenty of its thirty-six blocks would fail confusingly the
// first time anything else opened it.
//
// Fetching is resumable. Tensors already in the store are not fetched again, so
// an interrupted download of a large model resumes at roughly where it stopped
// rather than from nothing, which matters because these are gigabytes over
// domestic links.
func FetchShard(ctx context.Context, m Model, r shard.Range, role shard.Role, report func(Progress)) (string, error) {
	spec := m.Spec()
	name := ShardName(m.Name, r, role)

	files, err := weightFiles(ctx, m.Repo)
	if err != nil {
		return "", err
	}

	// Every tensor this shard needs, and where in which file it lives.
	var want []located
	for _, f := range files {
		tensors, dataAt, err := fetchHeader(ctx, m.Repo, f)
		if err != nil {
			return "", err
		}
		for tn, t := range tensors {
			if !shard.Keep(tn, r, role, spec) {
				continue
			}
			if t.size() <= 0 {
				return "", fmt.Errorf("catalogue: %s declares %s with no byte range", m.Repo, tn)
			}
			want = append(want, located{
				Name: tn, File: f,
				At: dataAt + t.Offsets[0], Size: t.size(),
				DType: t.DType, Shape: t.Shape,
			})
		}
	}
	if len(want) == 0 {
		return "", fmt.Errorf("catalogue: %s has no tensors for blocks [%d,%d)", m.Repo, r.Start, r.End)
	}

	// A stable order so two runs of the same fetch agree, which makes a
	// resumed fetch resume rather than start somewhere new.
	sort.Slice(want, func(i, j int) bool { return want[i].Name < want[j].Name })

	var total int64
	for _, w := range want {
		total += w.Size
	}

	blobDir := manifest.DefaultBlobDir()
	if err := os.MkdirAll(blobDir, 0o755); err != nil {
		return "", fmt.Errorf("catalogue: blob directory: %w", err)
	}

	index := readIndex(m.Repo)

	layers, err := fetchTensors(ctx, m.Repo, want, blobDir, index, total, report)
	if err != nil {
		return "", err
	}

	side, err := fetchSidecars(ctx, m.Repo, blobDir)
	if err != nil {
		return "", err
	}
	layers = append(layers, side...)

	if err := writeManifest(name, m, layers, blobDir); err != nil {
		return "", err
	}

	return name, nil
}

// ShardName is what a fetched shard is stored as.
//
// The role is part of the name and not a detail of it, because the same blocks
// held by the head and by a middle node are different sets of tensors: the head
// carries the embedding, the tail the final norm. Naming them alike would let a
// node promoted to head in a later session open a shard that silently lacks the
// embedding.
func ShardName(model string, r shard.Range, role shard.Role) string {
	name := fmt.Sprintf("%s:%d-%d", model, r.Start, r.End)
	if role.IsHead() {
		name += "-head"
	}
	if role.IsTail() {
		name += "-tail"
	}
	return name
}

// located is one tensor: what it is called, and where its bytes are.
type located struct {
	Name  string
	File  string
	At    int64 // absolute offset in File
	Size  int64
	DType string
	Shape []int
}

// fetchTensors gets every tensor that is not already held, and returns the
// manifest layers for all of them.
func fetchTensors(ctx context.Context, repo string, want []located, blobDir string, index map[string]string, total int64, report func(Progress)) ([]manifest.ManifestLayer, error) {
	var (
		mu     sync.Mutex
		done   int
		moved  int64
		layers = make([]manifest.ManifestLayer, len(want))
	)

	// What a previous attempt already fetched, read once. Workers add to the
	// index as they go and this is only ever asked about what was there before
	// they started, so a copy is both correct and one less thing to hold a
	// lock for on every tensor.
	already := make(map[string]string, len(index))
	maps.Copy(already, index)

	// A held tensor is one that index names and whose blob is still there. The
	// index alone is not enough: blobs are shared with the rest of the store
	// and something else may have removed one.
	held := func(w located) (string, bool) {
		d, ok := already[indexKey(w.File, w.Name)]
		if !ok {
			return "", false
		}
		if _, err := os.Stat(filepath.Join(blobDir, blobFile(d))); err != nil {
			return "", false
		}
		return d, true
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	work := make(chan int)
	go func() {
		defer close(work)
		for i := range want {
			select {
			case work <- i:
			case <-ctx.Done():
				return
			}
		}
	}()

	workers := fetchWorkers()
	var (
		wg   sync.WaitGroup
		errs = make([]error, workers)
	)
	for w := range workers {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := range work {
				t := want[i]

				digest, have := held(t)
				if !have {
					var err error
					digest, err = fetchTensor(ctx, repo, t, blobDir)
					if err != nil {
						errs[w] = err
						cancel()
						return
					}
				}

				mu.Lock()
				layers[i] = manifest.ManifestLayer{
					MediaType: tensorMediaType,
					Digest:    digest,
					Size:      blobSize(t),
					Name:      t.Name,
				}
				index[indexKey(t.File, t.Name)] = digest
				done++
				if !have {
					moved += t.Size
				}
				p := Progress{Tensor: t.Name, Done: done, Total: len(want), Bytes: moved, Want: total}
				// Written as it goes so an interrupted fetch resumes: the cost
				// is one small file per tensor, against re-downloading a block.
				if err := writeIndex(repo, index); err != nil {
					errs[w] = err
					mu.Unlock()
					cancel()
					return
				}
				mu.Unlock()

				if report != nil {
					report(p)
				}
			}
		}(w)
	}
	wg.Wait()

	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return layers, nil
}

// fetchTensor writes one tensor into the store as a single-tensor safetensors
// blob, which is the shape the loader already understands.
func fetchTensor(ctx context.Context, repo string, t located, blobDir string) (string, error) {
	header, err := tensorHeader(t)
	if err != nil {
		return "", err
	}

	body, err := get(ctx, url(repo, t.File), fmt.Sprintf("bytes=%d-%d", t.At, t.At+t.Size-1))
	if err != nil {
		return "", fmt.Errorf("catalogue: %s %s: %w", repo, t.Name, err)
	}
	defer body.Close()

	// Into a temporary file first, then renamed: a blob is addressed by the
	// hash of its contents, so a partial one under its final name is a lie the
	// store cannot detect.
	tmp, err := os.CreateTemp(blobDir, "partial-*")
	if err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}
	defer func() {
		tmp.Close()
		os.Remove(tmp.Name())
	}()

	sum := sha256.New()
	out := io.MultiWriter(tmp, sum)
	if _, err := out.Write(header); err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}
	n, err := io.Copy(out, io.LimitReader(body, t.Size))
	if err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}
	if n != t.Size {
		return "", fmt.Errorf("catalogue: %s: %d bytes arrived, the header declares %d", t.Name, n, t.Size)
	}
	if err := tmp.Sync(); err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}
	if err := tmp.Close(); err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}

	digest := "sha256:" + hex.EncodeToString(sum.Sum(nil))
	final := filepath.Join(blobDir, blobFile(digest))
	if err := os.Rename(tmp.Name(), final); err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}
	return digest, nil
}

// tensorHeader is the safetensors preamble for a blob holding one tensor:
// eight bytes of length, then a table with a single entry starting at zero.
func tensorHeader(t located) ([]byte, error) {
	shape := t.Shape
	if shape == nil {
		shape = []int{}
	}
	table, err := json.Marshal(map[string]tensor{
		t.Name: {DType: t.DType, Shape: shape, Offsets: []int64{0, t.Size}},
	})
	if err != nil {
		return nil, fmt.Errorf("catalogue: %s: %w", t.Name, err)
	}

	// Ollama's own blobs pad the table to an eight-byte boundary and MLX reads
	// tensor data expecting that alignment.
	if pad := (8 - len(table)%8) % 8; pad > 0 {
		table = append(table, strings.Repeat(" ", pad)...)
	}

	out := make([]byte, 8, 8+len(table))
	putUint64(out, uint64(len(table)))
	return append(out, table...), nil
}

func putUint64(b []byte, v uint64) {
	for i := range 8 {
		b[i] = byte(v >> (8 * i))
	}
}

// blobSize is what the finished blob occupies, which is what the manifest
// records and what shard.SelectLayers adds up when reporting how much of a
// model a shard holds.
func blobSize(t located) int64 {
	h, err := tensorHeader(t)
	if err != nil {
		return t.Size
	}
	return int64(len(h)) + t.Size
}

func blobFile(digest string) string { return strings.Replace(digest, ":", "-", 1) }

const (
	tensorMediaType = "application/vnd.ollama.image.tensor"
	configMediaType = "application/vnd.ollama.image.json"
)

// sidecars are the files a model needs that are not weights.
//
// Every shard takes all of them. They are small beside the weights, and the
// alternative -- deciding which end of the ring needs a tokenizer -- would tie
// the fetcher to how the runner happens to divide work today.
var sidecars = []struct {
	file     string
	required bool
}{
	{"config.json", true},
	{"generation_config.json", false},
	{"tokenizer.json", true},
	{"tokenizer_config.json", false},
	{"vocab.json", false},
	{"merges.txt", false},
}

func fetchSidecars(ctx context.Context, repo, blobDir string) ([]manifest.ManifestLayer, error) {
	var out []manifest.ManifestLayer
	for _, s := range sidecars {
		body, err := get(ctx, url(repo, s.file), "")
		if err != nil {
			if s.required {
				return nil, fmt.Errorf("catalogue: %s %s: %w", repo, s.file, err)
			}
			continue // a model that does not ship one does not need one
		}

		data, err := io.ReadAll(body)
		body.Close()
		if err != nil {
			return nil, fmt.Errorf("catalogue: %s %s: %w", repo, s.file, err)
		}

		digest, err := writeBlob(blobDir, data)
		if err != nil {
			return nil, err
		}
		out = append(out, manifest.ManifestLayer{
			MediaType: configMediaType, Digest: digest,
			Size: int64(len(data)), Name: s.file,
		})
	}
	return out, nil
}

func writeBlob(blobDir string, data []byte) (string, error) {
	sum := sha256.Sum256(data)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	final := filepath.Join(blobDir, blobFile(digest))
	if _, err := os.Stat(final); err == nil {
		return digest, nil
	}

	tmp, err := os.CreateTemp(blobDir, "partial-*")
	if err != nil {
		return "", err
	}
	defer func() {
		tmp.Close()
		os.Remove(tmp.Name())
	}()

	if _, err := tmp.Write(data); err != nil {
		return "", err
	}
	if err := tmp.Sync(); err != nil {
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	return digest, os.Rename(tmp.Name(), final)
}

// writeManifest records what was fetched, in the layout the loader reads.
//
// Written last and in one piece: a manifest naming a blob that is not there
// yet would be found by anything that looked, and the first thing to look
// would fail.
func writeManifest(name string, m Model, layers []manifest.ManifestLayer, blobDir string) error {
	cfg, err := json.Marshal(map[string]any{
		"model_format": "safetensors",
		"architecture": m.Architecture,
	})
	if err != nil {
		return err
	}
	cfgDigest, err := writeBlob(blobDir, cfg)
	if err != nil {
		return err
	}

	doc, err := json.Marshal(manifest.Manifest{
		SchemaVersion: 2,
		MediaType:     "application/vnd.docker.distribution.manifest.v2+json",
		Config: manifest.ManifestLayer{
			MediaType: "application/vnd.docker.container.image.v1+json",
			Digest:    cfgDigest, Size: int64(len(cfg)),
		},
		Layers: layers,
	})
	if err != nil {
		return err
	}

	path := manifestPath(name)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".partial"
	if err := os.WriteFile(tmp, doc, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// manifestPath mirrors the store's own layout for a local name.
func manifestPath(name string) string {
	tag := "latest"
	if i := strings.LastIndex(name, ":"); i >= 0 {
		tag, name = name[i+1:], name[:i]
	}
	return filepath.Join(manifest.DefaultManifestDir(), "registry.ollama.ai", "library", name, tag)
}

// The fetch index: which of a repository's tensors are already in the store.
//
// Blobs are content-addressed, so nothing can be recognised as already fetched
// without knowing the hash of bytes not yet downloaded. This is that memory.
//
// It is kept per repository rather than per shard, which is what lets two
// shards that overlap share the work. Blocks [0,20) and [0,18) of the same
// checkpoint are the same tensors for eighteen of them, and the blobs are
// already identical on disk -- only this index was standing between the second
// fetch and knowing it. A machine that changes its assignment between sessions,
// or a fleet sweeping the same model at several member counts, now pays for
// each tensor once instead of once per arrangement.
//
// A tensor's bytes are a property of (repository, file, name) and nothing else,
// which is what makes sharing sound. The entry is a claim about a blob, not
// about a shard, and held() stats the blob before believing it, so an entry
// left over from a blob that has since been removed costs one re-download
// rather than a broken model.

func indexPath(repo string) string {
	// Beside the blobs it describes, so a store that is copied or discarded
	// takes its index with it.
	slug := strings.NewReplacer("/", "_", ":", "_", " ", "_").Replace(repo)
	return filepath.Join(filepath.Dir(manifest.DefaultBlobDir()), ".fetch-index", slug+".json")
}

// indexKey names one tensor within a repository. The file is part of it because
// a sharded checkpoint has several, and a name is only unique within one.
func indexKey(file, tensor string) string { return file + "/" + tensor }

// readIndex is what has already been fetched from this repository.
//
// It returns no error. Every way this can fail -- absent, unreadable, damaged
// -- means the same thing to the caller, which is that nothing is known to be
// held; the cost is a re-download, and refusing to fetch at all over a file
// that only ever saves work would be worse than the work it saves.
func readIndex(repo string) map[string]string {
	out := map[string]string{}

	data, err := os.ReadFile(indexPath(repo))
	if err != nil {
		return out
	}
	if json.Unmarshal(data, &out) != nil {
		return map[string]string{}
	}
	return out
}

// writeIndex records what is held, merging rather than replacing.
//
// Two shards of one repository may be fetched at once -- on one machine during
// a sweep, or by two processes sharing a store -- and each knows only about its
// own tensors. Writing what this fetch knows over what the other learned would
// throw away work that has already been paid for.
func writeIndex(repo string, index map[string]string) error {
	merged := readIndex(repo)
	maps.Copy(merged, index)

	data, err := json.Marshal(merged)
	if err != nil {
		return err
	}
	path := indexPath(repo)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	// Unique so two fetches writing at once cannot land on each other's
	// temporary file and rename a half-written one into place.
	tmp, err := os.CreateTemp(filepath.Dir(path), ".index-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

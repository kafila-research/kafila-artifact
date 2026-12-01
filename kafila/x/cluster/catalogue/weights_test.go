package catalogue

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/x/imagegen/manifest"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// A model host, small enough to reason about and real enough to fetch from: an
// actual safetensors file, served over actual range requests.

const (
	testBlocks = 6
	testHidden = 8
)

// tinyModel builds a safetensors file with the tensors a Qwen-shaped model has,
// filled so that every tensor's bytes identify the tensor they belong to. A
// fetch that crosses two tensors, or lands one byte off, produces contents that
// do not match and the test can say which.
func tinyModel() (file []byte, sizes map[string]int) {
	type entry struct {
		DType   string  `json:"dtype"`
		Shape   []int   `json:"shape"`
		Offsets []int64 `json:"data_offsets"`
	}

	names := []string{"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
	for i := range testBlocks {
		for _, suffix := range []string{
			"input_layernorm.weight", "self_attn.q_proj.weight",
			"self_attn.k_proj.weight", "mlp.down_proj.weight",
		} {
			names = append(names, fmt.Sprintf("model.layers.%d.%s", i, suffix))
		}
	}

	sizes = map[string]int{}
	table := map[string]entry{}
	var data []byte
	for i, n := range names {
		// Distinct sizes so an off-by-one in the offset arithmetic shows up as
		// a length mismatch rather than passing on identical shapes.
		size := 2 * (testHidden + i)
		table[n] = entry{DType: "BF16", Shape: []int{size / 2}, Offsets: []int64{int64(len(data)), int64(len(data) + size)}}
		for range size {
			data = append(data, byte(i)) // every byte names its tensor
		}
		sizes[n] = size
	}

	header, err := json.Marshal(table)
	if err != nil {
		panic(err)
	}
	file = binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	file = append(file, header...)
	return append(file, data...), sizes
}

// serveModel stands up a host for one repository and records every path asked
// for, so a test can say what was not fetched as well as what was.
func serveModel(t *testing.T, body []byte) *[]string {
	t.Helper()

	var (
		mu   sync.Mutex
		seen []string
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// The range travels with the path, because a test counting how much was
		// fetched has to count distinct byte ranges rather than requests. Every
		// tensor is a range against the same URL, and Go's transport silently
		// retries an idempotent request when a pooled connection turns out to
		// have been closed -- so on a loaded machine one tensor can arrive here
		// twice and be counted as two. That is what failed on CI while passing
		// forty runs in a row locally.
		mu.Lock()
		seen = append(seen, r.URL.Path+" "+r.Header.Get("Range"))
		mu.Unlock()

		if !strings.HasPrefix(r.URL.Path, "/kafila/tiny/") {
			http.NotFound(w, r)
			return
		}

		switch {
		case strings.HasSuffix(r.URL.Path, "/model.safetensors"):
			http.ServeContent(w, r, "model.safetensors", time.Time{}, bytes.NewReader(body))
		case strings.HasSuffix(r.URL.Path, "/config.json"):
			fmt.Fprintf(w, `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":%d,"hidden_size":%d,"tie_word_embeddings":true}`, testBlocks, testHidden)
		case strings.HasSuffix(r.URL.Path, "/tokenizer.json"):
			fmt.Fprint(w, `{"model":{"type":"BPE"}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)

	old := Host
	Host = srv.URL
	t.Cleanup(func() { Host = old })

	// Somewhere to put what is fetched that is not the developer's own store.
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	return &seen
}

func testEntry() Model {
	return Model{
		Name: "tiny", Repo: "kafila/tiny", Architecture: "Qwen3ForCausalLM",
		Blocks: testBlocks, Hidden: testHidden, KVHeads: 2, HeadDim: 4,
		Context: 4096, TiedEmbeddings: true,
	}
}

// The whole point: a member holding four blocks of six downloads four blocks of
// six. If it fetched the model and then discarded most of it, splitting has
// bought nothing.
func TestAShardFetchesOnlyItsOwnBlocks(t *testing.T) {
	body, sizes := tinyModel()
	serveModel(t, body)

	name, err := FetchShard(context.Background(), testEntry(),
		shard.Range{Start: 2, End: 4}, 0, nil)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}

	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open %s: %v", name, err)
	}
	defer root.Close()

	got := map[string]bool{}
	for _, l := range root.Manifest.GetTensorLayers("") {
		got[l.Name] = true
	}

	for n := range sizes {
		_, idx := shard.Classify(n)
		want := shard.Keep(n, shard.Range{Start: 2, End: 4}, 0, testEntry().Spec())
		if got[n] != want {
			if want {
				t.Errorf("%s belongs to this shard and was not fetched", n)
			} else {
				t.Errorf("%s belongs to block %d, which this shard does not hold, and was fetched anyway", n, idx)
			}
		}
	}
}

// The bytes have to be the tensor's own. A range request that starts at the
// wrong place still returns data, and the failure would not appear until the
// model produced nonsense.
func TestTheBytesBelongToTheTensorTheyAreStoredUnder(t *testing.T) {
	body, sizes := tinyModel()
	serveModel(t, body)

	name, err := FetchShard(context.Background(), testEntry(),
		shard.Range{Start: 0, End: testBlocks}, shard.Head|shard.Tail, nil)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}

	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer root.Close()

	// What the source says each tensor holds: every byte is the tensor's index.
	source, _ := tinyModel()
	want := tensorBytes(t, source)

	var checked int
	for _, l := range root.Manifest.GetTensorLayers("") {
		blob, err := os.ReadFile(root.Manifest.BlobPath(l.Digest))
		if err != nil {
			t.Fatalf("%s: %v", l.Name, err)
		}
		n := binary.LittleEndian.Uint64(blob[:8])
		got := blob[8+n:]

		if exp := want[l.Name]; string(got) != string(exp) {
			t.Errorf("%s: stored %d bytes of %v, source has %d bytes of %v",
				l.Name, len(got), firstByte(got), len(exp), firstByte(exp))
			continue
		}
		if int(l.Size) != len(blob) {
			t.Errorf("%s: manifest says %d bytes, blob is %d", l.Name, l.Size, len(blob))
		}
		if sizes[l.Name] != len(got) {
			t.Errorf("%s: %d bytes stored, %d in the source", l.Name, len(got), sizes[l.Name])
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("nothing was stored")
	}
}

// Two shards of the same model on one machine must not be mistaken for each
// other, or for the model.
func TestShardsAreStoredUnderTheirOwnNames(t *testing.T) {
	body, _ := tinyModel()
	serveModel(t, body)

	first, err := FetchShard(context.Background(), testEntry(), shard.Range{Start: 0, End: 3}, shard.Head, nil)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}
	second, err := FetchShard(context.Background(), testEntry(), shard.Range{Start: 3, End: 6}, shard.Tail, nil)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}
	if first == second {
		t.Fatalf("both shards stored as %q", first)
	}
	if first == testEntry().Name || second == testEntry().Name {
		t.Errorf("a shard was stored as the model itself (%q, %q)", first, second)
	}

	for _, c := range []struct {
		name   string
		range_ shard.Range
		role   shard.Role
	}{{first, shard.Range{Start: 0, End: 3}, shard.Head}, {second, shard.Range{Start: 3, End: 6}, shard.Tail}} {
		root, err := model.Open(c.name)
		if err != nil {
			t.Fatalf("open %s: %v", c.name, err)
		}
		for _, l := range root.Manifest.GetTensorLayers("") {
			if !shard.Keep(l.Name, c.range_, c.role, testEntry().Spec()) {
				t.Errorf("%s holds %s, which is not its own", c.name, l.Name)
			}
		}
		root.Close()
	}
}

// A fetch interrupted halfway through a large model should resume, not restart.
// The second attempt asks the host only for what the first did not get.
func TestAnInterruptedFetchResumesRatherThanRestarting(t *testing.T) {
	body, _ := tinyModel()
	seen := serveModel(t, body)

	e := testEntry()
	r := shard.Range{Start: 0, End: testBlocks}

	// A first attempt that is stopped partway leaves blobs behind and an index
	// naming them.
	ctx, cancel := context.WithCancel(context.Background())
	_, err := FetchShard(ctx, e, r, shard.Head|shard.Tail, func(p Progress) {
		if p.Done >= 4 {
			cancel()
		}
	})
	cancel()
	if err == nil {
		t.Skip("the fetch finished before it could be interrupted; the fixture is too small")
	}

	index := readIndex(e.Repo)
	if len(index) == 0 {
		t.Fatal("an interrupted fetch remembered nothing, so resuming would start over")
	}

	*seen = nil
	name, err := FetchShard(context.Background(), e, r, shard.Head|shard.Tail, nil)
	if err != nil {
		t.Fatalf("resume: %v", err)
	}

	// Nothing already held should have been asked for again. Two of the
	// requests read the header, which a resume has to do again to know where
	// the tensors it still wants begin; the rest are tensors.
	fetched := tensorRangesFetched(*seen)

	total := len(shardTensors(r, shard.Head|shard.Tail))
	if want := total - len(index); fetched > want {
		t.Errorf("resume fetched %d tensors; %d of %d were already held, so at most %d were missing",
			fetched, len(index), total, want)
	}
	if fetched >= total {
		t.Errorf("resume fetched %d of %d tensors, which is the whole shard again", fetched, total)
	}

	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer root.Close()
	if got := len(root.Manifest.GetTensorLayers("")); got < len(index) {
		t.Errorf("the resumed shard holds %d tensors, fewer than the %d already fetched", got, len(index))
	}
}

// Until the manifest is there, nothing should be able to open a half-fetched
// shard and treat it as complete.
func TestAHalfFetchedShardCannotBeOpened(t *testing.T) {
	body, _ := tinyModel()
	serveModel(t, body)

	e := testEntry()
	r := shard.Range{Start: 0, End: testBlocks}

	ctx, cancel := context.WithCancel(context.Background())
	_, err := FetchShard(ctx, e, r, shard.Head|shard.Tail, func(p Progress) {
		if p.Done >= 3 {
			cancel()
		}
	})
	cancel()
	if err == nil {
		t.Skip("the fetch finished before it could be interrupted")
	}

	if _, err := model.Open(ShardName(e.Name, r, shard.Head|shard.Tail)); err == nil {
		t.Error("opened a shard whose fetch never finished")
	}
}

// The tokenizer and config travel with the weights. A shard that has to be told
// where to find them separately is not something a member can just run.
func TestAFetchedShardBringsWhatItNeedsBesidesWeights(t *testing.T) {
	body, _ := tinyModel()
	serveModel(t, body)

	name, err := FetchShard(context.Background(), testEntry(),
		shard.Range{Start: 0, End: 2}, shard.Head, nil)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}
	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer root.Close()

	for _, want := range []string{"config.json", "tokenizer.json"} {
		if root.Manifest.GetConfigLayer(want) == nil {
			t.Errorf("the shard has no %s", want)
		}
	}
}

// A model the host does not have must fail, and say so, rather than leaving a
// manifest describing an empty shard.
func TestAModelTheHostDoesNotServeLeavesNothingBehind(t *testing.T) {
	body, _ := tinyModel()
	serveModel(t, body)

	e := testEntry()
	e.Repo = "kafila/absent"
	if _, err := FetchShard(context.Background(), e, shard.Range{Start: 0, End: 2}, shard.Head, nil); err == nil {
		t.Fatal("fetched a model the host does not serve")
	}
	if _, err := os.Stat(manifestPath(ShardName(e.Name, shard.Range{Start: 0, End: 2}, shard.Head))); err == nil {
		t.Error("a failed fetch left a manifest behind")
	}
}

// The manifest's sizes are what SelectLayers adds up to report how much of a
// model a shard holds, so they have to be the blob's size and not the tensor's.
func TestTheManifestSizesMatchTheBlobsOnDisk(t *testing.T) {
	body, _ := tinyModel()
	serveModel(t, body)

	name, err := FetchShard(context.Background(), testEntry(),
		shard.Range{Start: 1, End: 5}, 0, nil)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}
	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer root.Close()

	for _, l := range root.Manifest.GetTensorLayers("") {
		fi, err := os.Stat(filepath.Join(manifest.DefaultBlobDir(), blobFile(l.Digest)))
		if err != nil {
			t.Fatalf("%s: %v", l.Name, err)
		}
		if fi.Size() != l.Size {
			t.Errorf("%s: manifest says %d bytes, the blob is %d", l.Name, l.Size, fi.Size())
		}
	}
}

// Helpers.

func tensorBytes(t *testing.T, file []byte) map[string][]byte {
	t.Helper()
	n := binary.LittleEndian.Uint64(file[:8])
	var table map[string]struct {
		Offsets []int64 `json:"data_offsets"`
	}
	if err := json.Unmarshal(file[8:8+n], &table); err != nil {
		t.Fatal(err)
	}
	data := file[8+n:]
	out := map[string][]byte{}
	for name, e := range table {
		out[name] = data[e.Offsets[0]:e.Offsets[1]]
	}
	return out
}

func firstByte(b []byte) any {
	if len(b) == 0 {
		return "nothing"
	}
	return b[0]
}

// shardTensors is what a shard of the tiny model holds, by the loader's own
// rule.
func shardTensors(r shard.Range, role shard.Role) []string {
	_, sizes := tinyModel()
	var out []string
	for n := range sizes {
		if shard.Keep(n, r, role, testEntry().Spec()) {
			out = append(out, n)
		}
	}
	return out
}

// The worker count is a property of the link, so it is settable -- but a
// session is many nodes asking one public host at once, and neither a typo nor
// an enthusiastic number should turn a fetch into something abusive.
func TestHowManyTensorsAreFetchedAtOnce(t *testing.T) {
	for _, c := range []struct {
		set  string
		want int
	}{
		{"", defaultFetchWorkers},
		{"16", 16},
		{"1", 1},
		{"0", defaultFetchWorkers},    // meaningless; not a reason to stall
		{"-4", defaultFetchWorkers},   // likewise
		{"lots", defaultFetchWorkers}, // a typo must not stop a fetch
		{"100000", maxFetchWorkers},   // capped, for the host's sake
	} {
		t.Setenv("KAFILA_FETCH_WORKERS", c.set)
		if got := fetchWorkers(); got != c.want {
			t.Errorf("KAFILA_FETCH_WORKERS=%q gives %d workers, want %d", c.set, got, c.want)
		}
	}
}

// Two shards of one checkpoint overlap, and the overlapping tensors are the
// same bytes. Fetching a model at one member count and then another -- which is
// what a sweep does, and what any machine reassigned between sessions does --
// should pay for each tensor once, not once per arrangement.
func TestOverlappingShardsDoNotFetchTheSameTensorTwice(t *testing.T) {
	body, _ := tinyModel()
	seen := serveModel(t, body)

	if _, err := FetchShard(context.Background(), testEntry(),
		shard.Range{Start: 0, End: 4}, shard.Head, nil); err != nil {
		t.Fatalf("first fetch: %v", err)
	}

	// [0,3) is wholly inside [0,4), and both carry the head, so every tensor
	// the second shard wants is already on disk.
	*seen = nil
	if _, err := FetchShard(context.Background(), testEntry(),
		shard.Range{Start: 0, End: 3}, shard.Head, nil); err != nil {
		t.Fatalf("second fetch: %v", err)
	}

	// The header reads are not counted; any tensor range beyond them is a
	// tensor bought twice.
	if weights := tensorRangesFetched(*seen); weights > 0 {
		t.Errorf("the second fetch pulled %d tensor ranges; every tensor it wanted was already held", weights)
	}
}

// The saving must not come from handing back a shard that is missing something.
// A wider fetch followed by a narrower one still has to produce a complete
// narrow shard.
func TestAShardBuiltFromAlreadyHeldTensorsIsStillComplete(t *testing.T) {
	body, _ := tinyModel()
	serveModel(t, body)

	wide := shard.Range{Start: 0, End: testBlocks}
	if _, err := FetchShard(context.Background(), testEntry(), wide, shard.Head|shard.Tail, nil); err != nil {
		t.Fatalf("wide fetch: %v", err)
	}

	narrow := shard.Range{Start: 2, End: 5}
	name, err := FetchShard(context.Background(), testEntry(), narrow, 0, nil)
	if err != nil {
		t.Fatalf("narrow fetch: %v", err)
	}

	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer root.Close()

	got := map[string]bool{}
	for _, l := range root.Manifest.GetTensorLayers("") {
		got[l.Name] = true
	}
	for _, n := range shardTensors(narrow, 0) {
		if !got[n] {
			t.Errorf("%s belongs to this shard and is not in it", n)
		}
	}
	for n := range got {
		if !shard.Keep(n, narrow, 0, testEntry().Spec()) {
			t.Errorf("%s came from the wider fetch and does not belong to this shard", n)
		}
	}
}

// tensorRangesFetched counts the distinct byte ranges pulled from the weights
// file, which is the number of tensors that were actually moved.
//
// Distinct, because a retried request is the same tensor arriving twice and is
// not more work done. And ranges rather than requests, because the two header
// reads -- the eight-byte length and the JSON that follows it -- are also
// requests against this same URL, and a resume has to make them again to know
// where the tensors it still wants begin.
func tensorRangesFetched(seen []string) int {
	const header = "bytes=0-7"
	ranges := map[string]bool{}
	for _, s := range seen {
		path, rng, ok := strings.Cut(s, " ")
		if !ok || !strings.HasSuffix(path, "/model.safetensors") {
			continue
		}
		if rng == "" || strings.HasPrefix(rng, header) {
			continue // the length prefix, not a tensor
		}
		ranges[rng] = true
	}
	// The JSON header is one further range read from offset 8, and is not a
	// tensor either. It is the only range that starts there.
	for r := range ranges {
		if strings.HasPrefix(r, "bytes=8-") {
			delete(ranges, r)
			break
		}
	}
	return len(ranges)
}

// Fetches running together share one limit: a head fetching its blocks and
// several drafters at once must not multiply the downloads in flight, or its
// link has no room left for the session's own messages.
func TestFetchesRunningTogetherShareOneLimit(t *testing.T) {
	body, _ := tinyModel()
	var inFlight, peak atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/model.safetensors"):
			// A tensor, not the header's length or the header itself (the
			// first eight bytes, then what follows them): count it while it
			// is being served.
			if rng := r.Header.Get("Range"); rng != "" && !strings.HasPrefix(rng, "bytes=0-") && !strings.HasPrefix(rng, "bytes=8-") {
				n := inFlight.Add(1)
				for p := peak.Load(); n > p && !peak.CompareAndSwap(p, n); p = peak.Load() {
				}
				time.Sleep(20 * time.Millisecond)
				defer inFlight.Add(-1)
			}
			http.ServeContent(w, r, "model.safetensors", time.Time{}, bytes.NewReader(body))
		case strings.HasSuffix(r.URL.Path, "/config.json"):
			fmt.Fprintf(w, `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":%d,"hidden_size":%d,"tie_word_embeddings":true}`, testBlocks, testHidden)
		case strings.HasSuffix(r.URL.Path, "/tokenizer.json"):
			fmt.Fprint(w, `{"model":{"type":"BPE"}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	old := Host
	Host = srv.URL
	t.Cleanup(func() { Host = old })
	t.Setenv("KAFILA_FETCH_WORKERS", "2")
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	// Three shards with no tensor in common, fetched at once.
	var wg sync.WaitGroup
	for _, s := range []struct {
		r    shard.Range
		role shard.Role
	}{
		{shard.Range{Start: 0, End: 2}, shard.Head},
		{shard.Range{Start: 2, End: 4}, 0},
		{shard.Range{Start: 4, End: testBlocks}, shard.Tail},
	} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := FetchShard(context.Background(), testEntry(), s.r, s.role, nil); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if got := peak.Load(); got > 2 {
		t.Errorf("%d tensors were fetched at once across three fetches, want at most 2", got)
	}
}

// serveFlaky is serveModel's host with every tensor's first request failing,
// as a rented link drops a connection or a CDN answers 503 now and then.
func serveFlaky(t *testing.T, body []byte) *atomic.Int32 {
	t.Helper()
	var (
		mu     sync.Mutex
		failed = map[string]bool{}
		fails  atomic.Int32
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/model.safetensors"):
			rng := r.Header.Get("Range")
			// The header's two reads start at 0 and 8; everything after is a tensor.
			if rng != "" && !strings.HasPrefix(rng, "bytes=0-") && !strings.HasPrefix(rng, "bytes=8-") {
				mu.Lock()
				first := !failed[rng]
				failed[rng] = true
				mu.Unlock()
				if first {
					fails.Add(1)
					http.Error(w, "try again", http.StatusServiceUnavailable)
					return
				}
			}
			http.ServeContent(w, r, "model.safetensors", time.Time{}, bytes.NewReader(body))
		case strings.HasSuffix(r.URL.Path, "/config.json"):
			fmt.Fprintf(w, `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":%d,"hidden_size":%d,"tie_word_embeddings":true}`, testBlocks, testHidden)
		case strings.HasSuffix(r.URL.Path, "/tokenizer.json"):
			fmt.Fprint(w, `{"model":{"type":"BPE"}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	old := Host
	Host = srv.URL
	t.Cleanup(func() { Host = old })
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	return &fails
}

// A tensor whose request fails is asked for again, and the fetch finishes,
// rather than one dropped connection cancelling a whole shard.
func TestATensorThatFailsOnceIsFetchedAgain(t *testing.T) {
	old := retryWait
	retryWait = func(int) time.Duration { return 0 }
	t.Cleanup(func() { retryWait = old })

	body, _ := tinyModel()
	fails := serveFlaky(t, body)

	name, err := FetchShard(context.Background(), testEntry(), shard.Range{Start: 0, End: testBlocks}, shard.Head|shard.Tail, nil)
	if err != nil {
		t.Fatalf("a fetch whose tensors each failed once did not finish: %v", err)
	}
	if fails.Load() == 0 {
		t.Fatal("the host failed nothing, so nothing was retried")
	}
	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	root.Close()
}

// A store without room for the shard is refused before anything is fetched,
// with how much was needed and how much there was.
func TestAFetchTheStoreCannotHoldIsRefusedBeforeItStarts(t *testing.T) {
	old := freeSpace
	freeSpace = func(string) (int64, bool) { return 1 << 10, true }
	t.Cleanup(func() { freeSpace = old })

	body, _ := tinyModel()
	seen := serveModel(t, body)

	_, err := FetchShard(context.Background(), testEntry(), shard.Range{Start: 0, End: testBlocks}, shard.Head|shard.Tail, nil)
	if err == nil || !strings.Contains(err.Error(), "GB free") {
		t.Fatalf("a fetch the store cannot hold: %v, want a refusal saying what was free", err)
	}
	if n := tensorRangesFetched(*seen); n != 0 {
		t.Errorf("%d tensors were fetched before the refusal", n)
	}
}

package catalogue

import (
	"context"
	"os"
	"testing"

	"github.com/ollama/ollama/x/imagegen/manifest"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Fetching a shard of a real model from the real host.
//
// Network-gated for the same reason as the rest of this file's neighbours: a
// build must not depend on a third party being up. This is the one that matters
// though, because everything the local tests assert is about a safetensors file
// this package wrote itself, and the claim being made is about files it did not.
//
//	KAFILA_FETCH=1 go test ./x/cluster/catalogue/ -run TestFetchingARealShard -v
func TestFetchingARealShard(t *testing.T) {
	if os.Getenv("KAFILA_FETCH") == "" {
		t.Skip("set KAFILA_FETCH=1 to fetch from the model host")
	}

	m, ok := ByName("qwen3-0.6b")
	if !ok {
		t.Fatal("the catalogue has no qwen3-0.6b")
	}
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	r := shard.Range{Start: 14, End: 28}
	name, err := FetchShard(context.Background(), m, r, shard.Tail, func(p Progress) {
		if p.Done%20 == 0 || p.Done == p.Total {
			t.Logf("%d/%d  %.1f/%.1f MB", p.Done, p.Total, float64(p.Bytes)/1e6, float64(p.Want)/1e6)
		}
	})
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}
	t.Logf("stored as %s", name)

	// Half the blocks and no embedding: this shard should be a fraction of the
	// model, and the point of the exercise is that the rest never arrived.
	var held int64
	root, err := openStored(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range root {
		held += l
	}
	t.Logf("held %.0f MB of the model's %.0f MB", float64(held)/1e6, float64(m.TotalBytes)/1e6)
	if held > m.TotalBytes/2 {
		t.Errorf("a 14-of-28-block tail holds %d bytes of a %d byte model", held, m.TotalBytes)
	}
}

// openStored is the sizes of a stored shard's tensor blobs.
func openStored(name string) ([]int64, error) {
	root, err := manifest.LoadManifest(name)
	if err != nil {
		return nil, err
	}
	var out []int64
	for _, l := range root.GetTensorLayers("") {
		out = append(out, l.Size)
	}
	return out, nil
}

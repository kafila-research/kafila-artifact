package cache

import (
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// kv builds a one-position [B, H, S, D] key/value pair.
func kv(h, d int) (*mlx.Array, *mlx.Array) {
	vals := make([]float32, h*d)
	return mlx.FromValues(vals, 1, h, 1, d), mlx.FromValues(vals, 1, h, 1, d)
}

// Admission has to know what a request will cost before it spends it. An empty
// cache has no shape to read, and saying zero is how it reports that — a caller
// must not read zero as "free".
func TestFootprintIsUnknownBeforeTheFirstWrite(t *testing.T) {
	skipIfNoMLX(t)

	if got := NewKVCache().FootprintBytes(1024); got != 0 {
		t.Errorf("empty KV cache predicted %d bytes, want 0 for unknown", got)
	}
	if got := NewRotatingKVCache(64).FootprintBytes(1024); got != 0 {
		t.Errorf("empty rotating cache predicted %d bytes, want 0 for unknown", got)
	}
}

// A plain KV cache keeps every position, so its cost is linear in the sequence
// and a long context is exactly what admission has to refuse.
func TestKVFootprintGrowsWithTheSequence(t *testing.T) {
	skipIfNoMLX(t)

	const h, d = 2, 8
	c := NewKVCache()
	k, v := kv(h, d)
	c.Update(newKVBatch(0, 1), k, v)

	perToken := c.FootprintBytes(1)
	if perToken <= 0 {
		t.Fatalf("per-token cost is %d after a write, want positive", perToken)
	}

	// keys and values, each h*d elements of the stored dtype.
	wantPerToken := int64(2 * h * d * k.DType().ItemSize())
	if perToken != wantPerToken {
		t.Errorf("per-token cost %d, want %d (k and v, %d x %d)", perToken, wantPerToken, h, d)
	}
	if got, want := c.FootprintBytes(1000), perToken*1000; got != want {
		t.Errorf("1000 tokens predicted %d, want %d — growth is not linear", got, want)
	}
}

// A rotating cache overwrites past its window, so a long request costs no more
// than one that has already filled the ring. That is what makes it safe to
// admit without knowing how long it will run.
func TestRotatingFootprintStopsAtTheWindow(t *testing.T) {
	skipIfNoMLX(t)

	const window = 16
	c := NewRotatingKVCache(window)
	k, v := kv(2, 8)
	c.Update(newKVBatch(0, 1), k, v)

	full := c.FootprintBytes(window)
	if full <= 0 {
		t.Fatalf("window cost is %d, want positive", full)
	}
	for _, tokens := range []int{window, window + 1, 4096, 1 << 20} {
		if got := c.FootprintBytes(tokens); got != full {
			t.Errorf("%d tokens predicted %d, want %d — the window is not bounding it", tokens, got, full)
		}
	}
	if half := c.FootprintBytes(window / 2); half >= full {
		t.Errorf("half a window predicted %d, want less than a full %d", half, full)
	}
}

package catalogue

import (
	"context"
	"os"
	"strings"
	"testing"
)

// The catalogue shipped in this package was written by hand from these same
// sources. This checks it still describes the models it names.
//
// Network-gated, because a build must not depend on a third party being up.
// Run it when adding an entry, and when a figure here starts disagreeing with a
// session:
//
//	KAFILA_FETCH=1 go test ./x/cluster/catalogue/ -run TestTheCatalogueStillDescribesItsModels -v
//
// Drift is the risk the whole package carries: an entry that disagrees with the
// checkpoint plans a model that loads and then fails, which is worse than
// refusing to plan it.
func TestTheCatalogueStillDescribesItsModels(t *testing.T) {
	if os.Getenv("KAFILA_FETCH") == "" {
		t.Skip("set KAFILA_FETCH=1 to check the catalogue against the model host")
	}

	for _, want := range All() {
		t.Run(want.Name, func(t *testing.T) {
			got, err := Fetch(context.Background(), want.Ref())
			if err != nil {
				t.Fatalf("%s: %v", want.Ref(), err)
			}
			if want.DType != "" && got.DType != want.DType {
				t.Errorf("dtype: fetched %s, catalogue says %s", got.DType, want.DType)
			}
			t.Logf("%s holds its weights as %s", want.Ref(), got.DType)
			for _, c := range []struct {
				what     string
				got, exp int64
			}{
				{"blocks", int64(got.Blocks), int64(want.Blocks)},
				{"block bytes", got.BlockBytes, want.BlockBytes},
				{"shared bytes", got.SharedBytes, want.SharedBytes},
				{"embedding bytes", got.EmbeddingBytes, want.EmbeddingBytes},
				{"total bytes", got.TotalBytes, want.TotalBytes},
				{"context", int64(got.Context), int64(want.Context)},
			} {
				if c.got != c.exp {
					t.Errorf("%s: fetched %d, catalogue says %d", c.what, c.got, c.exp)
				}
			}
			if got.TiedEmbeddings != want.TiedEmbeddings {
				t.Errorf("tied embeddings: fetched %v, catalogue says %v",
					got.TiedEmbeddings, want.TiedEmbeddings)
			}
		})
	}
}

// A repository nobody has is refused with something that says so, rather than
// producing an empty model that would later be divided among machines.
func TestAModelThatIsNotThereIsRefused(t *testing.T) {
	if os.Getenv("KAFILA_FETCH") == "" {
		t.Skip("set KAFILA_FETCH=1 to check the catalogue against the model host")
	}
	if _, err := Fetch(context.Background(), "kafila-research/no-such-model"); err == nil {
		t.Fatal("described a model that does not exist")
	}
}

// A pinned revision is what every fetch asks for, so members fetching at
// different times hold one checkpoint; an unpinned model fetches main.
func TestAPinnedRevisionIsWhatIsFetched(t *testing.T) {
	m := Model{Repo: "org/model", Revision: "0123abcd"}
	if got := m.Ref(); got != "org/model@0123abcd" {
		t.Errorf("ref %q", got)
	}
	if got, want := url(m.Ref(), "config.json"), strings.TrimRight(Host, "/")+"/org/model/resolve/0123abcd/config.json"; got != want {
		t.Errorf("pinned url %q, want %q", got, want)
	}
	if got, want := url("org/model", "config.json"), strings.TrimRight(Host, "/")+"/org/model/resolve/main/config.json"; got != want {
		t.Errorf("unpinned url %q, want %q", got, want)
	}
}

// A quantized entry says how, which prices both what it holds and what a
// step of it reads; an unquantized one is bf16.
func TestAQuantizedEntrySaysHow(t *testing.T) {
	q := Model{Quantization: "int8, group 64, affine"}
	bits, group, mode, ok := q.Quantized()
	if !ok || bits != 8 || group != 64 || mode != "affine" {
		t.Errorf("read %d bits, group %d, %q, %v", bits, group, mode, ok)
	}
	if got, want := q.BytesPerWeight(), 1+4.0/64; got != want {
		t.Errorf("%v bytes a weight, want %v", got, want)
	}
	if _, _, _, ok := (Model{}).Quantized(); ok {
		t.Error("an entry with no quantization read as quantized")
	}
	if got := (Model{}).BytesPerWeight(); got != 2 {
		t.Errorf("an unquantized entry is %v bytes a weight, want 2", got)
	}
	m, ok := ByName("ministral-3-3b-8bit")
	if !ok {
		t.Fatal("ministral-3-3b-8bit is not in the catalogue")
	}
	if bits, _, _, ok := m.Quantized(); !ok || bits != 8 {
		t.Errorf("ministral-3-3b-8bit reads as %d bits, quantized %v", bits, ok)
	}
}

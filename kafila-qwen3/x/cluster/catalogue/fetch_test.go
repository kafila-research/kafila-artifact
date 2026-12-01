package catalogue

import (
	"context"
	"os"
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
			got, err := Fetch(context.Background(), want.Repo)
			if err != nil {
				t.Fatalf("%s: %v", want.Repo, err)
			}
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

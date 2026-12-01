package mlxrunner

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
)

func machines(bytes ...int64) []session.Member {
	out := make([]session.Member, len(bytes))
	for i, b := range bytes {
		out[i] = session.Member{ID: i, Capability: session.Capability{
			Name: string(rune('a' + i)), WorkingSet: b,
		}}
	}
	return out
}

// What a group can run has to follow from what the group has, and grow when it
// grows. Two laptops and a rack are not the same session.
func TestWhatFitsFollowsFromTheMachines(t *testing.T) {
	small := showFrontier(machines(2<<30, 2<<30), 4096, 1)
	large := showFrontier(machines(48<<30, 48<<30, 48<<30), 4096, 1)

	if len(large) <= len(small) {
		t.Errorf("144 GiB offers %d models and 4 GiB offers %d; more memory must not offer less",
			len(large), len(small))
	}
	for _, m := range small {
		var found bool
		for _, l := range large {
			if l.Name == m.Name {
				found = true
			}
		}
		if !found {
			t.Errorf("%s fits on 4 GiB and not on 144 GiB", m.Name)
		}
	}
}

// A machine with nothing to offer cannot run anything, and saying so is better
// than choosing a model that will not load.
func TestNothingFitsNothing(t *testing.T) {
	if got := showFrontier(machines(1<<20, 1<<20), 4096, 1); len(got) != 0 {
		t.Errorf("offered %d models to two machines with a megabyte each", len(got))
	}
	if _, err := chooseModel(machines(1<<20, 1<<20), 4096, 1); err == nil {
		t.Fatal("chose a model for machines that cannot hold one")
	} else if !strings.Contains(err.Error(), "no model") {
		t.Errorf("refusal does not say what happened: %v", err)
	}
}

// Without a person to ask, the choice is made and announced rather than waited
// on. A session started by a script must not stop for an answer nobody is there
// to give.
func TestWithNobodyToAskTheLargestThatFitsIsChosen(t *testing.T) {
	ms := machines(48<<30, 48<<30, 48<<30)
	fits := showFrontier(ms, 4096, 1)
	if len(fits) == 0 {
		t.Skip("nothing in the catalogue fits; the fixture needs revisiting")
	}

	got, err := chooseModel(ms, 4096, 1)
	if err != nil {
		t.Fatalf("choose: %v", err)
	}
	var largest int64
	for _, f := range fits {
		if f.TotalBytes > largest {
			largest = f.TotalBytes
		}
	}
	if got.TotalBytes != largest {
		t.Errorf("chose %s at %d bytes; the largest that fits is %d",
			got.Name, got.TotalBytes, largest)
	}
}

// The figures the catalogue hands the planner have to be the ones the planner
// needs, or a division is computed from a description of a different model.
func TestTheChosenModelDescribesItselfToThePlanner(t *testing.T) {
	ms := machines(48<<30, 48<<30, 48<<30)
	got, err := chooseModel(ms, 4096, 1)
	if err != nil {
		t.Fatalf("choose: %v", err)
	}
	spec := got.Spec()

	if spec.Blocks != got.Blocks || spec.BlockBytes != got.BlockBytes {
		t.Errorf("spec says %d blocks of %d bytes; the entry says %d of %d",
			spec.Blocks, spec.BlockBytes, got.Blocks, got.BlockBytes)
	}
	if spec.KVBytesPerToken <= 0 || spec.Context <= 0 {
		t.Errorf("spec omits the cache cost (%d bytes a token, %d context), which is the term that dominates memory",
			spec.KVBytesPerToken, spec.Context)
	}
	// An untied checkpoint keeps both matrices resident; a tied one keeps the
	// embedding and rebuilds the projection from it.
	if got.TiedEmbeddings && spec.HeadResident != got.EmbeddingBytes {
		t.Errorf("tied model reserves %d for the head, want the embedding's %d",
			spec.HeadResident, got.EmbeddingBytes)
	}
	if !got.TiedEmbeddings && spec.HeadResident <= got.EmbeddingBytes {
		t.Errorf("untied model reserves %d for the head, which is not more than the embedding alone (%d)",
			spec.HeadResident, got.EmbeddingBytes)
	}
}

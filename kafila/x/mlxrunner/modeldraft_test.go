package mlxrunner

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// What a drafter costs the head is its weights and the cache its window takes
// for every request served at once, and nothing past its own context.
func TestADrafterCostsItsWeightsAndItsWindow(t *testing.T) {
	spec := shard.Model{
		Blocks: 28, BlockBytes: 31_500_000, HeadResident: 311_000_000,
		KVBytesPerToken: 4096, Context: 40960,
	}
	weights := int64(28*31_500_000 + 311_000_000)
	perRequest := int64(4096) * 28 * modelDraftWindow
	branches := int64(4096) * 28 * preDraftRows * (preDraftContext + preDraftSlack)

	if got, want := drafterFootprint(spec, 1), weights+perRequest+branches; got != want {
		t.Errorf("one request: %d bytes, want %d", got, want)
	}
	// Branches are drafted for one request at a time, so they do not scale
	// with how many are served.
	if got, want := drafterFootprint(spec, 4), weights+4*perRequest+branches; got != want {
		t.Errorf("four requests: %d bytes, want %d", got, want)
	}

	// A drafter trained on a short context never sees more than half of it.
	short := spec
	short.Context = 2048
	if got, want := drafterFootprint(short, 1), weights+int64(4096)*28*1024+branches; got != want {
		t.Errorf("short context: %d bytes, want %d", got, want)
	}
}

func TestNoDrafterIsNoCandidate(t *testing.T) {
	target, _ := catalogue.ByName("qwen3-8b")
	if got, err := drafters("", target.Name, target.Spec(), 4, nil); err != nil || got != nil {
		t.Errorf("no drafter gave %v (%v)", got, err)
	}
	if _, err := drafters("not-a-catalogue-model", target.Name, target.Spec(), 4, nil); err == nil {
		t.Error("a drafter the head could not fetch was accepted")
	}
}

// Asked to choose, the planner is offered not speculating and every catalogue
// model small enough to be worth drafting with, and nothing the size of the
// target or larger.
func TestAutoOffersSmallerModelsAndNone(t *testing.T) {
	target, _ := catalogue.ByName("qwen3-8b")
	got, err := drafters(autoDrafters, target.Name, target.Spec(), 4, nil)
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, d := range got {
		names[d.Name] = true
	}
	for _, want := range []string{"", "qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"} {
		if !names[want] {
			t.Errorf("auto did not offer %q; offered %v", want, names)
		}
	}
	for _, not := range []string{"qwen3-8b", "qwen3-14b", "llama-3.3-70b"} {
		if names[not] {
			t.Errorf("auto offered %q as a drafter for qwen3-8b", not)
		}
	}
}

// A target with relatives in the catalogue is offered only them. Llama-3.3-70B
// was offered fifteen models, Qwen, Gemma and Granite among them, and its head
// fetched all fifteen, 85 GB, and kept room for Qwen3-8B, before it measured
// any; its own family is three models.
func TestAutoOffersTheTargetsOwnVocabularyWhereItHasOne(t *testing.T) {
	for target, want := range map[string][]string{
		"llama-3.3-70b":   {"", "llama-3.1-8b", "llama-3.2-1b", "llama-3.2-3b"},
		"devstral-2-123b": {"", "ministral-3-3b", "ministral-3-3b-8bit"},
		"gemma-3-27b":     {"", "gemma-3-1b", "gemma-3-270m", "gemma-3-4b", "gemma-3-12b"},
	} {
		m, ok := catalogue.ByName(target)
		if !ok {
			t.Fatalf("the catalogue has no %s", target)
		}
		got, err := drafters(autoDrafters, m.Name, m.Spec(), 4, nil)
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, d := range got {
			names = append(names, d.Name)
		}
		slices.Sort(names)
		slices.Sort(want)
		if !slices.Equal(names, want) {
			t.Errorf("%s: auto offered %q, want %q", target, names, want)
		}
	}
}

// A target with no relative in the catalogue still has drafters, from other
// vocabularies, which draft as text: Gemma 4's tokenizer is not Gemma 3's.
func TestATargetWithNoRelativeIsOfferedOtherVocabularies(t *testing.T) {
	m, _ := catalogue.ByName("gemma-4-31b")
	got, err := drafters(autoDrafters, m.Name, m.Spec(), 4, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) < 2 {
		t.Fatalf("gemma-4-31b was offered %v; with no relative it should fall back to every smaller model", got)
	}
	for _, d := range got[1:] {
		dm, _ := catalogue.ByName(d.Name)
		if dm.SharesVocabulary(m) {
			t.Errorf("%s shares gemma-4-31b's vocabulary, so the fallback should not have been taken", d.Name)
		}
	}
}

// A drafter named by the user is taken whatever its vocabulary, since
// drafting across vocabularies works; choosing is only narrowed for auto.
func TestANamedDrafterFromAnotherVocabularyIsStillTaken(t *testing.T) {
	m, _ := catalogue.ByName("llama-3.3-70b")
	got, err := drafters("qwen3-0.6b", m.Name, m.Spec(), 4, nil)
	if err != nil || len(got) != 1 || got[0].Name != "qwen3-0.6b" {
		t.Errorf("naming qwen3-0.6b for llama-3.3-70b gave %v (%v)", got, err)
	}
}

// Each branch must see exactly the history it assumes: the copied slots up to
// its branch point, then its own tokens, and never the drafts it assumes were
// rejected. A mask that leaked them would draft from a conversation that did
// not happen, and the drafts would simply be rejected, quietly costing speed.
func TestABranchSeesOnlyTheHistoryItAssumes(t *testing.T) {
	const copied = 6
	valid := []int{6, 4, 0}
	for step := range 3 {
		K := copied + step + 1
		vals := branchMask(copied, step, valid)
		if len(vals) != len(valid)*K {
			t.Fatalf("step %d: mask has %d values, want %d", step, len(vals), len(valid)*K)
		}
		for r, v := range valid {
			for k := range K {
				hidden := math.IsInf(float64(vals[r*K+k]), -1)
				want := k >= v && k < copied
				if hidden != want {
					t.Errorf("step %d row %d slot %d: hidden=%v, want %v", step, r, k, hidden, want)
				}
			}
		}
	}
}

package catalogue

import (
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/model"
)

// The catalogue must agree with the checkpoints it describes.
//
// Its figures come from a safetensors header over HTTP rather than from a model
// on this machine, which is the whole point — it answers questions about models
// we have not got. The cost is that an entry can drift from reality, and a
// drifted entry does not fail loudly: it plans a session that loads and then
// falls over, which is worse than refusing to plan it.
//
// So where a catalogued model *is* present locally, the two must match. This
// turns drift into a failing build rather than a failing session.
func TestTheCatalogueAgreesWithLocalCheckpoints(t *testing.T) {
	checked := 0
	for _, m := range All() {
		// Models are held under the name the runner knows them by, which is not
		// the catalogue name; try the ollama-style tag for this family.
		for _, local := range []string{m.Name, tagFor(m.Name)} {
			spec, err := model.Inspect(local)
			if err != nil {
				continue
			}
			checked++
			if spec.Blocks != m.Blocks {
				t.Errorf("%s: catalogue says %d blocks, the checkpoint has %d",
					local, m.Blocks, spec.Blocks)
			}
			if spec.TiedEmbeddings != m.TiedEmbeddings {
				t.Errorf("%s: catalogue says tied=%v, the checkpoint says %v",
					local, m.TiedEmbeddings, spec.TiedEmbeddings)
			}
			break
		}
	}
	if checked == 0 {
		t.Skip("no catalogued model is present locally; nothing to check against")
	}
	t.Logf("checked %d catalogued model(s) against local checkpoints", checked)
}

// tagFor maps a catalogue name to the tag this project imports models under.
func tagFor(name string) string {
	// qwen3-0.6b -> qwen3-mlx:0.6b
	for i := len(name) - 1; i >= 0; i-- {
		if name[i] == '-' {
			return name[:i] + "-mlx:" + name[i+1:]
		}
	}
	return name
}

// A group's memory is not the sum of its machines when one part cannot be
// divided.
//
// The embedding lands whole on the head, so a plan that shares blocks out in
// proportion to memory and forgets it will hand the head a range it cannot hold.
// On Qwen3-0.6B the embedding is 311 MB against 31.5 MB a block: ten blocks'
// worth, on the node that also owns the sampler.
func TestTheHeadIsChargedForTheEmbeddingBeforeAnythingIsDivided(t *testing.T) {
	m, ok := ByName("qwen3-0.6b")
	if !ok {
		t.Fatal("qwen3-0.6b is missing from the catalogue")
	}

	// Two machines, one of them barely larger than the embedding itself.
	fits, feasible := Feasible(m, []Machine{
		{Name: "small-head", Usable: m.EmbeddingBytes + 2*m.BlockBytes},
		{Name: "large", Usable: 8 << 30},
	}, 1024, 1)
	if !feasible {
		t.Fatalf("should fit with a large second machine: %v", fits)
	}
	if fits[0].Blocks >= m.Blocks/2 {
		t.Errorf("the head took %d of %d blocks despite carrying the embedding; "+
			"its share was not reduced by what the embedding already costs it",
			fits[0].Blocks, m.Blocks)
	}
	if !fits[0].Head {
		t.Error("the first machine should be the head")
	}
	if fits[0].Needs <= m.EmbeddingBytes {
		t.Error("the head's requirement does not include the embedding")
	}
}

// KV is charged at the concurrency the session intends to serve.
//
// §8.2: a planner that omits it declares a model feasible that then cannot serve
// two people.
func TestKVIsChargedPerConcurrentRequest(t *testing.T) {
	m, _ := ByName("qwen3-0.6b")
	one := m.Holding(10, false, 4096, 1)
	two := m.Holding(10, false, 4096, 2)
	if two <= one {
		t.Fatal("serving two requests costs no more than one, which cannot be right")
	}
	kv := 10 * m.KVBytesPerToken() * 4096
	if got := two - one; got != kv {
		t.Errorf("the second request added %d bytes of KV, expected %d", got, kv)
	}
}

// A model with fewer blocks than the session has machines cannot be split so
// that everybody holds something.
func TestAModelCannotBeSplitMoreWaysThanItHasBlocks(t *testing.T) {
	m, _ := ByName("qwen3-0.6b")
	machines := make([]Machine, m.Blocks+1)
	for i := range machines {
		machines[i] = Machine{Name: "m", Usable: 64 << 30}
	}
	if _, ok := Feasible(m, machines, 1024, 1); ok {
		t.Errorf("%d machines were told they can each hold part of a %d-block model",
			len(machines), m.Blocks)
	}
}

// Each entry's shape must account for its recorded block: the attention
// projections and the gated MLP a block is, within the norms a block also
// holds. A shape that does not is a model the probe would price as some other
// model, silently.
func TestEveryShapeAccountsForItsBlock(t *testing.T) {
	for _, m := range All() {
		q, kv := int64(m.Heads*m.HeadDim), int64(m.KVHeads*m.HeadDim)
		h, i := int64(m.Hidden), int64(m.Intermediate)
		core := int64(m.BytesPerWeight() * float64(h*q+2*h*kv+q*h+3*h*i))
		// A model with uneven blocks records its largest, which may exceed
		// the common block its shape describes by the wider layers' extra.
		slack := 8 * (h + q)
		if m.UnevenBlocks {
			slack = core / 4
		}
		if core <= 0 || m.BlockBytes < core || m.BlockBytes-core > slack {
			t.Errorf("%s: its shape reads %d bytes a block, the catalogue records %d", m.Name, core, m.BlockBytes)
		}
		if m.Vocab <= 0 || int64(m.BytesPerWeight()*float64(int64(m.Vocab)*h)) != m.EmbeddingBytes {
			t.Errorf("%s: a %d-token vocabulary of width %d is not its %d-byte embedding", m.Name, m.Vocab, m.Hidden, m.EmbeddingBytes)
		}
	}
}

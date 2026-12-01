package session

import (
	"fmt"
	"slices"
	"testing"

	"github.com/kafila-research/protocol/reach"
	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// machine is a member as a synthetic fleet describes it: memory in GB,
// bandwidth in GB/s and dispatch in microseconds. Arithmetic throughput is
// set from bandwidth so the compute tier has something to divide by.
func machine(id int, name string, memoryGB, bandwidth, dispatch float64) Member {
	return Member{ID: id, PeerID: fmt.Sprintf("peer-%d", id), Capability: Capability{
		Name: name, WorkingSet: int64(memoryGB * 1e9), Bandwidth: bandwidth, Dispatch: dispatch,
		Compute: bandwidth * 100, Port: 9000 + id,
		Reach: &reach.Behaviour{
			Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringEndpointIndependent,
			Evidence: reach.Evidence{MappedPrimary: "192.0.2.1:5", RoundTripMs: 10},
		},
	}}
}

func spec8b(t *testing.T) shard.Model {
	t.Helper()
	m, ok := catalogue.ByName("qwen3-8b")
	if !ok {
		t.Fatal("qwen3-8b is not in the catalogue")
	}
	return m.Spec()
}

func sizesOf(p Plan) []int {
	var out []int
	for _, a := range p.Assignments {
		out = append(out, a.Blocks.Len())
	}
	return out
}

// A baseline is the division it names whether or not the head is pinned. Its
// head is already the anchor, and pinning once re-divided it with the cost
// model, so "even" came out as the planner's [18 6 12] and the comparison it
// exists for compared the planner with itself.
func TestABaselineStaysItselfWithThePinnedHead(t *testing.T) {
	spec := spec8b(t)
	members := []Member{machine(0, "a", 80, 1000, 30), machine(1, "b", 80, 300, 30), machine(2, "c", 80, 600, 30)}
	for _, pin := range []bool{false, true} {
		p, err := BuildPlanWith("qwen3-8b", spec, members, Policy{Context: 2048, Baseline: "even", PinHead: pin})
		if err != nil {
			t.Fatal(err)
		}
		if got := sizesOf(p); !slices.Equal(got, []int{12, 12, 12}) {
			t.Errorf("even with pin=%v divided %v, want [12 12 12]", pin, got)
		}
	}
}

// A pinned head is divided around within what every machine can hold. A small
// fast host was once handed more blocks than it could hold and the plan was
// refused, although a division that fitted existed.
func TestAPinnedHeadDividesWithinMemory(t *testing.T) {
	spec := spec8b(t)
	members := []Member{machine(0, "fast-small", 4.5, 1000, 30), machine(1, "slow-big", 80, 300, 30)}
	policy := Policy{Context: 2048, Concurrency: 1, PinHead: true}
	p, err := BuildPlanWith("qwen3-8b", spec, members, policy)
	if err != nil {
		t.Fatalf("a pinned division that fits exists, but the plan was refused: %v", err)
	}
	if p.Members[0].ID != 0 {
		t.Errorf("head is member %d, want the pinned host", p.Members[0].ID)
	}
	room := policy.room(spec, Drafter{})
	if got, most := p.Assignments[0].Blocks.Len(), room.MaxBlocks(members[0].Capability, true); got > most {
		t.Errorf("pinned host was given %d blocks and can hold %d", got, most)
	}
}

// Where machines report arithmetic throughput but not bandwidth, the compute
// tier still divides within memory, and the plan says which tier divided it.
func TestTheComputeTierKeepsMemoryLimits(t *testing.T) {
	spec := spec8b(t)
	small, big := machine(0, "fast-small", 4.5, 0, 0), machine(1, "slow-big", 80, 0, 0)
	small.Capability.Compute, big.Capability.Compute = 100000, 10000
	policy := Policy{Context: 2048, Concurrency: 1}
	p, err := BuildPlanWith("qwen3-8b", spec, []Member{small, big}, policy)
	if err != nil {
		t.Fatalf("a division that fits exists, but the compute tier refused: %v", err)
	}
	if p.Tier != tierCompute {
		t.Errorf("tier %q, want %q", p.Tier, tierCompute)
	}
	room := policy.room(spec, Drafter{})
	for i, a := range p.Assignments {
		m := p.Members[i]
		if most := room.MaxBlocks(m.Capability, a.Head); most > 0 && a.Blocks.Len() > most {
			t.Errorf("%s was given %d blocks and can hold %d", m.Capability.Name, a.Blocks.Len(), most)
		}
	}
}

// A plan the full cost model divided says so.
func TestAPlanSaysTheCostModelDividedIt(t *testing.T) {
	spec := spec8b(t)
	members := []Member{machine(0, "a", 80, 1000, 30), machine(1, "b", 80, 300, 30)}
	p, err := BuildPlanWith("qwen3-8b", spec, members, Policy{Context: 2048})
	if err != nil {
		t.Fatal(err)
	}
	if p.Tier != tierCost {
		t.Errorf("tier %q, want %q", p.Tier, tierCost)
	}
}

// unmeasured is a member that measured nothing: memory only.
func unmeasured(id int, name string, memoryGB float64) Member {
	m := machine(id, name, memoryGB, 0, 0)
	m.Capability.Compute = 0
	return m
}

// With nothing measured the division is by memory, and memory is what each
// machine has room for under the policy: the head's drafter and embedding
// and every block's cache count. Two machines of equal memory, one the head
// holding a 4 GB drafter, cannot split the model evenly, and once could not
// split it at all: dividing by raw working set handed the head half the
// blocks, and the plan was refused though a division that fitted existed.
func TestTheMemoryTierDividesWithinWhatEachCanHold(t *testing.T) {
	spec := spec8b(t)
	members := []Member{unmeasured(0, "head", 12), unmeasured(1, "other", 12)}
	policy := Policy{Context: 4096, Concurrency: 2, Drafters: []Drafter{{Name: "drafter", Bytes: 4e9}}}
	p, err := BuildPlanWith("qwen3-8b", spec, members, policy)
	if err != nil {
		t.Fatalf("a division that fits exists, but the memory tier refused: %v", err)
	}
	if p.Tier != tierMemory {
		t.Errorf("tier %q, want %q", p.Tier, tierMemory)
	}
	room := policy.room(spec, policy.Drafters[0])
	share := map[bool]float64{}
	for i, a := range p.Assignments {
		m := p.Members[i]
		most := room.MaxBlocks(m.Capability, a.Head)
		if most > 0 && a.Blocks.Len() > most {
			t.Errorf("%s was given %d blocks and can hold %d", m.Capability.Name, a.Blocks.Len(), most)
		}
		share[a.Head] = float64(a.Blocks.Len()) / float64(most)
		t.Logf("%s: %d of the %d blocks it has room for (head %v)", m.Capability.Name, a.Blocks.Len(), most, a.Head)
	}
	// Filled to the same share of their room, to within a block.
	if d := share[true] - share[false]; d > 0.1 || d < -0.1 {
		t.Errorf("the head is %.0f%% full and the other %.0f%%", 100*share[true], 100*share[false])
	}
}

// A fleet whose room cannot hold the model is refused by the memory tier with
// what the fleet can hold, rather than divided past it.
func TestTheMemoryTierRefusesWhatCannotFit(t *testing.T) {
	spec := spec8b(t)
	members := []Member{unmeasured(0, "a", 6), unmeasured(1, "b", 6)}
	if _, err := BuildPlanWith("qwen3-8b", spec, members, Policy{Context: 4096, Concurrency: 2}); err == nil {
		t.Fatal("two 6 GB machines were given a 16 GB model")
	} else {
		t.Logf("refused: %v", err)
	}
}

// Without even memory figures the tier divides evenly, as before.
func TestTheMemoryTierWithNoFiguresDividesEvenly(t *testing.T) {
	spec := spec8b(t)
	members := []Member{unmeasured(0, "a", 0), unmeasured(1, "b", 0)}
	p, err := BuildPlanWith("qwen3-8b", spec, members, Policy{Context: 2048, Concurrency: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got := sizesOf(p); !slices.Equal(got, []int{18, 18}) {
		t.Errorf("divided %v with nothing to go on, want [18 18]", got)
	}
}

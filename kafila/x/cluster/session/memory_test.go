package session

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Qwen3-0.6B, the model every measurement in measurements.md was taken on.
func qwen() shard.Model {
	return shard.Model{
		Blocks: 28, TiedEmbeddings: true,
		BlockBytes: 31_500_000, HeadBytes: 311_000_000, HeadResident: 311_000_000,
		KVBytesPerToken: 4096, Context: 40960,
	}
}

// The cache is the term a planner counting weights leaves out, and on this model
// it is five times the weights.
func TestTheCacheDominatesTheWeights(t *testing.T) {
	full := RoomOf(qwen(), 0, 1)
	if full.KVPerBlock <= full.BlockBytes {
		t.Fatalf("cache is %d bytes a block against %d of weights; expected it to dominate",
			full.KVPerBlock, full.BlockBytes)
	}

	// A machine with 8 GiB holds far fewer blocks once the cache is counted.
	m := Capability{WorkingSet: 8 << 30}
	short := RoomOf(shard.Model{Blocks: 28, BlockBytes: 31_500_000}, 0, 1)
	if weightsOnly, withCache := short.MaxBlocks(m, false), full.MaxBlocks(m, false); withCache >= weightsOnly {
		t.Fatalf("counting the cache allowed %d blocks and ignoring it allowed %d", withCache, weightsOnly)
	}
}

// Serving more context, or more people, leaves room for fewer blocks. A plan
// made for one request that cannot serve two is a plan that fails later.
func TestRoomShrinksWithWhatTheSessionServes(t *testing.T) {
	m := Capability{WorkingSet: 24 << 30}
	one := RoomOf(qwen(), 4096, 1).MaxBlocks(m, false)
	four := RoomOf(qwen(), 4096, 4).MaxBlocks(m, false)
	long := RoomOf(qwen(), 40960, 1).MaxBlocks(m, false)

	if four >= one {
		t.Errorf("four concurrent allowed %d blocks against %d for one", four, one)
	}
	if long >= one {
		t.Errorf("ten times the context allowed %d blocks against %d", long, one)
	}
}

// The head holds an embedding the others do not, so the same machine takes
// fewer blocks in that role. This is what lets memory constrain head placement.
func TestTheHeadHoldsFewerBlocksThanTheSameMachineWould(t *testing.T) {
	r := RoomOf(qwen(), 4096, 1)
	m := Capability{WorkingSet: 4 << 30}

	ordinary, head := r.MaxBlocks(m, false), r.MaxBlocks(m, true)
	if head >= ordinary {
		t.Fatalf("as head %d blocks, as an ordinary stage %d; the head carries 311 MB more",
			head, ordinary)
	}

	// And a machine too small for the embedding cannot be the head at all,
	// which is a different answer from "can hold no blocks".
	tiny := Capability{WorkingSet: 200 << 20}
	if got := r.MaxBlocks(tiny, true); got >= 0 {
		t.Errorf("a 200 MB machine reported %d blocks as head; it cannot hold the embedding", got)
	}
}

// An unknown machine is not a machine with no memory. Planning it as though it
// were would hand it the smallest share for the wrong reason.
func TestAnUnmeasuredMachineIsNotBounded(t *testing.T) {
	r := RoomOf(qwen(), 4096, 1)
	if got := r.MaxBlocks(Capability{}, false); got != 0 {
		t.Errorf("a machine that reported no memory was bounded at %d blocks", got)
	}
	// Likewise a model whose manifest said nothing bounds nobody.
	if got := (Room{}).MaxBlocks(Capability{WorkingSet: 8 << 30}, false); got != 0 {
		t.Errorf("an unpriced model bounded a machine at %d blocks", got)
	}
}

// The whole point: a division that does not fit is refused, with something
// actionable, rather than planned and discovered at load time.
func TestAPlanThatCannotFitIsRefused(t *testing.T) {
	ms := members(2<<30, 2<<30)
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 100, 100
	}

	_, err := BuildPlanWith("m", qwen(), ms, Policy{})
	if err == nil {
		t.Fatal("planned 28 blocks onto two machines with 2 GiB each at full context")
	}
	if !strings.Contains(err.Error(), "blocks") && !strings.Contains(err.Error(), "embedding") {
		t.Errorf("refusal does not say what was short: %v", err)
	}
	t.Logf("refused with: %v", err)

	// The same machines can serve a shorter context, and must not be refused
	// for a limit the session was never going to reach.
	if _, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 512}); err != nil {
		t.Errorf("refused a session it could serve at 512 tokens of context: %v", err)
	}
}

// Memory has to bind the division, not merely be recorded next to it.
func TestMemoryBoundsTheDivision(t *testing.T) {
	ms := members(24<<30, 6<<30)
	ms[0].Capability.Bandwidth, ms[0].Capability.Dispatch = 500, 20
	ms[1].Capability.Bandwidth, ms[1].Capability.Dispatch = 500, 20

	// Identical speeds, so an unconstrained planner would divide about evenly;
	// the second machine has a quarter of the memory and must take less.
	p, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 8192})
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}

	r := RoomOf(qwen(), 8192, 1)
	for _, a := range p.Assignments {
		var m Member
		for _, c := range p.Members {
			if c.ID == a.MemberID {
				m = c
			}
		}
		if cap := r.MaxBlocks(m.Capability, a.Head); cap > 0 && a.Blocks.Len() > cap {
			t.Errorf("%s was given %d blocks and can hold %d", m.Capability.Name, a.Blocks.Len(), cap)
		}
	}
}

// One machine too small for the embedding is not a reason to refuse, so long as
// another can carry it. The refusal used to blame the first small machine it
// found, which was wrong whenever the head could simply go elsewhere.
func TestASmallMachineDoesNotBlockASessionThatCanPlaceTheHeadElsewhere(t *testing.T) {
	ms := members(24<<30, 1<<30) // the second cannot hold the 311 MB embedding? it can
	ms[1].Capability.WorkingSet = 200 << 20
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 400, 30
	}

	p, err := BuildPlanWith("m", qwen(), ms, Policy{Context: 512})
	if err != nil {
		t.Fatalf("refused a session whose head fits on the large machine: %v", err)
	}
	if got := p.Assignments[0].MemberID; got != 0 {
		t.Errorf("the head went to member %d, which cannot hold the embedding", got)
	}

	// And when nobody can hold it, the refusal says that rather than naming one
	// machine as though it were special.
	for i := range ms {
		ms[i].Capability.WorkingSet = 200 << 20
	}
	_, err = BuildPlanWith("m", qwen(), ms, Policy{Context: 512})
	if err == nil {
		t.Fatal("planned a ring on machines too small for the embedding")
	}
	if !strings.Contains(err.Error(), "no machine") {
		t.Errorf("refusal blames one machine when none of them can: %v", err)
	}
	t.Logf("refused with: %v", err)
}

// The baselines exist to be naive about *speed*, not to be exempt from memory.
// A control run that OOMs halfway through is not a control.
func TestABaselineThatCannotFitIsRefusedToo(t *testing.T) {
	ms := members(24<<30, 24<<30)
	ms[1].Capability.WorkingSet = 1 << 30
	for i := range ms {
		ms[i].Capability.Bandwidth, ms[i].Capability.Dispatch = 400, 30
	}

	// At the model's full context a block costs 199 MB all in, so the small
	// machine holds five and an even split hands it fourteen. The planner would
	// give it fewer; the baseline is not allowed to pretend otherwise.
	_, err := BuildPlanWith("m", qwen(), ms, Policy{Baseline: "even"})
	if err == nil {
		t.Fatal("an even split was planned onto a machine that cannot hold its half")
	}
	if !strings.Contains(err.Error(), "can hold") {
		t.Errorf("refusal does not say what was short: %v", err)
	}
	t.Logf("refused with: %v", err)
}

// The planner has to reserve for as many requests as the runner will accept.
//
// A split model serves several at once, because most of each token is spent
// waiting on the network and that wait is where another request's work goes.
// Every one of them costs its own keys and values on every node, so planning
// for one and serving four leaves three requests' worth of cache unaccounted
// for -- and the shortfall shows up only at a context long enough to exhaust
// it, as an allocation failure on whichever node the fourth request reached.
func TestPlanningForOneRequestDoesNotFitFour(t *testing.T) {
	spec := shard.Model{
		Blocks: 28, BlockBytes: 31 << 20, HeadBytes: 311 << 20,
		HeadResident: 311 << 20, KVBytesPerToken: 4096, Context: 40960,
	}
	const context = 8192

	one := RoomOf(spec, context, 1)
	four := RoomOf(spec, context, 4)

	if four.KVPerBlock <= one.KVPerBlock {
		t.Fatalf("four concurrent requests reserve %d bytes a block and one reserves %d; more requests must cost more cache",
			four.KVPerBlock, one.KVPerBlock)
	}

	// A machine sized by the optimistic figure holds blocks it cannot actually
	// serve once the other three requests arrive.
	machine := Capability{Name: "m", WorkingSet: 8 << 30}
	optimistic := one.MaxBlocks(machine, false)
	honest := four.MaxBlocks(machine, false)

	if optimistic <= honest {
		t.Errorf("planning for one request allows %d blocks and planning for four allows %d; the first has to be larger, and the difference is what would be overcommitted",
			optimistic, honest)
	}
	t.Logf("on 8 GiB at %d context: %d blocks planning for one request, %d planning for four",
		context, optimistic, honest)
}

// A shorter context is what makes a large model fit a fleet that would
// otherwise be told it has no room.
//
// Cache is reserved per block per request, so the reservation scales with
// context and concurrency together and can easily exceed the weights. Measured
// on the fleet: five machines holding 100 GB, asked for qwen3-32b's 65.5 GB of
// weights, were told they could hold 55 of its 64 blocks -- because the
// model's declared 40960-token maximum was being reserved four times over.
//
// The default has to stay the maximum, since a prompt that arrives cannot be
// refused for cache that was never set aside. But a deployment that knows its
// prompts are short must be able to say so, and saying so must actually change
// the arithmetic.
func TestAShorterContextLeavesRoomForMoreBlocks(t *testing.T) {
	spec := shard.Model{
		Blocks:          64,
		BlockBytes:      1 << 30, // a gigabyte a block
		KVBytesPerToken: 1 << 12,
		Context:         40960,
	}

	full := RoomOf(spec, 0, 4) // the model's own maximum, four requests
	short := RoomOf(spec, 4096, 4)

	if full.KVPerBlock <= short.KVPerBlock {
		t.Fatalf("a shorter context reserved %d bytes a block against %d for the full one",
			short.KVPerBlock, full.KVPerBlock)
	}
	if got, want := full.KVPerBlock/short.KVPerBlock, int64(10); got != want {
		t.Errorf("40960 against 4096 reserved %dx, want %dx", got, want)
	}

	// Zero and an over-long request both mean the model's maximum: a caller
	// cannot widen the reservation past what the checkpoint supports by asking
	// for more.
	if RoomOf(spec, 0, 4) != RoomOf(spec, 999999, 4) {
		t.Errorf("asking for more context than the model has did not fall back to its maximum")
	}

	// Concurrency multiplies it, which is the other half of the same
	// reservation and the reason the two were wrong together.
	if got := RoomOf(spec, 4096, 8).KVPerBlock; got != short.KVPerBlock*2 {
		t.Errorf("eight requests reserved %d a block, want twice the four-request %d",
			got, short.KVPerBlock)
	}
}

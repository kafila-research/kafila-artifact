package session

import (
	"math"
	"testing"

	"github.com/kafila-research/protocol/reach"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// qwen8b is Qwen3-8B as the planner sees it: 36 blocks, an untied head.
func qwen8b() shard.Model {
	return shard.Model{
		Blocks: 36, BlockBytes: 420_000_000,
		HeadBytes: 1_245_000_000, HeadResident: 2_490_000_000,
		KVBytesPerToken: 4096, Context: 40960,
	}
}

// Two drafters as mlxrunner describes them, unmeasured.
var (
	small = Drafter{Name: "small", Bytes: 1_500_000_000, StepBytes: 1_190_000_000, Layers: 28}
	large = Drafter{Name: "large", Bytes: 9_000_000_000, StepBytes: 8_000_000_000, Layers: 36}
)

// observed is a drafter as sessions saw it.
func observed(d Drafter, accept, hit float64) Drafter {
	d.Observed = &Observed{Accept: accept, Hit: hit}
	return d
}

// pair is two machines rtt milliseconds apart, each reading weights at bw GB/s
// and issuing a block in 137 us, an A100's figures.
func pair(ws int64, bw float64, rtt int64) []Member {
	ms := []Member{
		at("a", 0, reach.ClassPermissive, 10),
		at("b", 1, reach.ClassPermissive, 10+rtt),
	}
	for i := range ms {
		ms[i].Host = "10.0.0." + string(rune('1'+i))
		ms[i].Capability.WorkingSet = ws
		ms[i].Capability.Bandwidth = bw
		ms[i].Capability.Dispatch = 30
		ms[i].Capability.BlockHost = 137
		ms[i].Capability.Port, ms[i].Capability.ServePort = 9301+i, 9300+i
	}
	return ms
}

func planned(t *testing.T, ms []Member, p Policy) Plan {
	t.Helper()
	plan, err := BuildPlanWith("m", qwen8b(), ms, p)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	return plan
}

// Unmeasured, the planner holds the largest drafter whose drafting the lap can
// hide: across an ocean that is the large one.
func TestColdALongLapHoldsTheLargestDrafterItCanHide(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 130), Policy{Context: 4096, Drafters: []Drafter{{}, small, large}})
	if p.Drafter != large.Name {
		t.Errorf("held %q on a 260 ms ring", p.Drafter)
	}
	for _, c := range p.Drafting {
		if c.Refused == "" && c.Rule != "cost" {
			t.Errorf("%q was judged by %q with nothing measured", c.Drafter, c.Rule)
		}
	}
}

// On a LAN with every stage busy the head has no idle time left to draft in,
// so nothing is held.
func TestColdALoadedLANHoldsNone(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 0), Policy{Context: 4096, Concurrency: 16, Drafters: []Drafter{{}, small, large}})
	if p.Drafter != "" {
		t.Errorf("held %q for sixteen requests on a LAN", p.Drafter)
	}
}

// Where the large drafter does not fit beside the model, the planner holds the
// smaller one rather than refusing or holding none.
func TestColdTheLargestThatFitsIsHeld(t *testing.T) {
	p := planned(t, pair(12<<30, 900, 130), Policy{Context: 4096, Drafters: []Drafter{{}, small, large}})
	if p.Drafter != small.Name {
		t.Errorf("held %q where the large drafter does not fit", p.Drafter)
	}
}

// Measured, the planner weighs what each drafter was seen to be worth: under
// load a large drafter's steps cost the head more than its acceptance returns.
func TestWarmMeasuredDraftersAreScored(t *testing.T) {
	both := []Drafter{{}, observed(small, 0.73, 0.6), observed(large, 0.84, 0.6)}
	if p := planned(t, pair(80<<30, 900, 130), Policy{Context: 4096, Drafters: both}); p.Drafter != large.Name {
		t.Errorf("chose %q for one request on a 260 ms ring", p.Drafter)
	}
	p := planned(t, pair(80<<30, 900, 25), Policy{Context: 4096, Concurrency: 4, Drafters: both})
	if p.Drafter != small.Name {
		t.Errorf("chose %q for four requests on a 50 ms ring", p.Drafter)
	}
	for _, c := range p.Drafting {
		if c.Rule != "measured" {
			t.Errorf("%q was judged by %q with everything measured", c.Drafter, c.Rule)
		}
	}
}

// One unmeasured drafter is enough to judge on cost: a measured drafter and an
// unmeasured one cannot be compared without guessing.
func TestOneUnmeasuredDrafterMeansCost(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 130), Policy{Context: 4096, Drafters: []Drafter{{}, observed(small, 0.73, 0.6), large}})
	for _, c := range p.Drafting {
		if c.Rule != "cost" {
			t.Errorf("%q was judged by %q with one drafter unmeasured", c.Drafter, c.Rule)
		}
	}
}

// The gain from speculating grows with the lap: what it adds is tokens per
// lap, and a longer lap is a larger share of every token.
func TestTheGainGrowsWithTheLap(t *testing.T) {
	caps := []Capacity{
		{PerBlock: 470, Overhead: 30, HeadCost: 1400},
		{PerBlock: 470, Overhead: 30},
	}
	sizes := []int{17, 19}
	d := observed(small, 0.73, 0.6)
	step := draftStep(d, Capability{Bandwidth: 900, Dispatch: 30, BlockHost: 137}, nil)
	gain := func(network float64) float64 {
		plain, _ := rate(caps, sizes, 0, network, Drafter{}, 0, 1)
		spec, _ := rate(caps, sizes, 0, network, d, step, 1)
		return spec / plain
	}
	near, far := gain(0), gain(200_000)
	if near <= 1 || far <= near {
		t.Errorf("speculating is worth %.2fx on a LAN and %.2fx across 200 ms", near, far)
	}
}

// A step is bound by whichever is slower, the host issuing blocks or the device
// reading weights, not their sum.
func TestAStepCostsTheSlowerOfIssuingAndReading(t *testing.T) {
	c := Capability{Bandwidth: 900, Dispatch: 30, BlockHost: 137}
	if got, want := draftStep(small, c, nil), 30+28*137.0; got != want {
		t.Errorf("a small drafter's step costs %.0f us, want the host's %.0f", got, want)
	}
	if got, want := draftStep(large, c, nil), 30+8_000_000_000/900e3; got != want {
		t.Errorf("a large drafter's step costs %.0f us, want the reads' %.0f", got, want)
	}
}

// However well a drafter was seen to do, the depth the planner assumes stops
// where drafting deeper no longer pays.
func TestTheAssumedDepthIsFinite(t *testing.T) {
	caps := []Capacity{{PerBlock: 470, Overhead: 30, HeadCost: 1400}, {PerBlock: 470, Overhead: 30}}
	d := observed(small, 0.999, 1)
	if _, depth := rate(caps, []int{17, 19}, 0, 2_000_000, d, 3900, 1); depth <= 0 || depth > 10_000 {
		t.Errorf("assumed depth %d", depth)
	}
}

// Machines that could not price themselves cannot price a drafter, so the
// policy's first candidate stands rather than a guess.
func TestUnpricedMachinesKeepTheFirstCandidate(t *testing.T) {
	ms := pair(24<<30, 0, 130)
	for i := range ms {
		ms[i].Capability.Dispatch, ms[i].Capability.BlockHost = 0, 0
	}
	if p := planned(t, ms, Policy{Context: 4096, Drafters: []Drafter{{}, small}}); p.Drafter != "" {
		t.Errorf("chose %q on machines with no measured bandwidth", p.Drafter)
	}
}

// A drafter this machine has run is priced at what its steps took here; a
// pinned policy stands in for every machine's own counts.
func TestAStepThisMachineRanIsPricedAsItRan(t *testing.T) {
	c := Capability{Bandwidth: 900, Dispatch: 30, BlockHost: 137}
	seen := Tallies{{Drafter: "small", Target: "any", StepMicros: 5_130_000, Steps: 1000}}
	if got := draftStep(small, c, seen); got != 5130 {
		t.Errorf("a step measured at 5130 us was priced at %.0f", got)
	}
	stepOf := func(p Plan) float64 {
		for _, c := range p.Drafting {
			if c.Drafter == "small" {
				return c.StepMS
			}
		}
		t.Fatal("small was not considered")
		return 0
	}
	ms := pair(80<<30, 900, 130)
	ms[0].Capability.Drafting, ms[1].Capability.Drafting = seen, seen
	if got := stepOf(planned(t, ms, Policy{Context: 4096, Drafters: []Drafter{{}, small}})); math.Abs(got-5.13) > 1e-9 {
		t.Errorf("the head's own measured step was priced at %.3f ms", got)
	}
	probed := (30 + 28*137.0) / 1e3
	if got := stepOf(planned(t, ms, Policy{Context: 4096, PinDrafting: true, Drafters: []Drafter{{}, small}})); math.Abs(got-probed) > 1e-9 {
		t.Errorf("pinned to nothing, the step was priced at %.3f ms, not the probe's %.3f", got, probed)
	}
}

// A step this machine timed at the drafter's shape is used where it has not run
// the drafter, corrected by how far the probe was from what it measured for a
// drafter it has run; and a step it measured always wins.
func TestAProbedStepIsCorrectedByWhatThisMachineMeasured(t *testing.T) {
	c := Capability{
		Bandwidth: 900, Dispatch: 30, BlockHost: 137,
		DraftSteps: map[string]float64{"small": 5300, "large": 8730},
	}
	if got := draftStep(small, c, nil); got != 5300 {
		t.Errorf("with nothing measured a probed 5300 us step was priced at %.0f", got)
	}
	seen := Tallies{{Drafter: "large", Target: "any", StepMicros: 9_630_000, Steps: 1000}}
	if got, want := draftStep(small, c, seen), 5300*9630/8730.0; math.Abs(got-want) > 1e-6 {
		t.Errorf("the small step was priced at %.1f us, want the probe corrected by the large one's error, %.1f", got, want)
	}
	if got := draftStep(large, c, seen); got != 9630 {
		t.Errorf("a measured 9630 us step was priced at %.0f", got)
	}
}

// Chosen on cost, the plan names every candidate that fits the room kept for
// the chosen drafter for the head to audition; chosen on measurement, none.
func TestACostChoiceIsAuditioned(t *testing.T) {
	cold := planned(t, pair(80<<30, 900, 130), Policy{Context: 4096, Drafters: []Drafter{{}, small, large}})
	if len(cold.Auditions) != 2 || cold.Auditions[0] != small.Name || cold.Auditions[1] != large.Name {
		t.Errorf("a cost choice of %q auditions %v, want both drafters", cold.Drafter, cold.Auditions)
	}
	// Where only the small one fits, only it is auditioned.
	tight := planned(t, pair(12<<30, 900, 130), Policy{Context: 4096, Drafters: []Drafter{{}, small, large}})
	if len(tight.Auditions) != 1 || tight.Auditions[0] != small.Name {
		t.Errorf("where only the small drafter fits, the plan auditions %v", tight.Auditions)
	}
	warm := planned(t, pair(80<<30, 900, 130), Policy{
		Context:  4096,
		Drafters: []Drafter{{}, observed(small, 0.73, 0.6), observed(large, 0.84, 0.6)},
	})
	if len(warm.Auditions) != 0 {
		t.Errorf("a measured choice auditions %v", warm.Auditions)
	}
}

// Every drafter that fits is tried, not only those no larger than the one the
// cost rule chose: for four requests across 25 ms each way the rule chooses the
// small drafter, and the large one, which fits, is auditioned beside it in a
// room made for it. Where the rule chooses not to speculate, nothing is
// fetched. (The fixture separates the pair by 50 ms of round trip to the
// rendezvous, which the planner prices as 25 ms a crossing, one way.)
func TestEveryDrafterThatFitsIsTried(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 50), Policy{Context: 4096, Concurrency: 4, Drafters: []Drafter{{}, small, large}})
	if p.Drafter != small.Name || p.RoomFor != large.Name {
		t.Fatalf("planned %q with room for %q, want small with room for large", p.Drafter, p.RoomFor)
	}
	if len(p.Auditions) != 2 || p.Auditions[0] != small.Name || p.Auditions[1] != large.Name {
		t.Errorf("auditions %v, want both drafters", p.Auditions)
	}
	none := planned(t, pair(80<<30, 900, 5), Policy{Context: 4096, Concurrency: 4, Drafters: []Drafter{{}, small, large}})
	if none.Drafter != "" || len(none.Auditions)+len(none.Alternates) != 0 {
		t.Errorf("not speculating, the plan fetches auditions %v and alternates %v", none.Auditions, none.Alternates)
	}
}

// What has been measured against this target is not auditioned again, since
// how often a target agrees with a drafter belongs to the pair and not to the
// ring; it is fetched as an alternate the head can choose and move to, priced
// by its counts. Only what nothing has measured is heard.
func TestOnlyWhatIsUnmeasuredIsAuditioned(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 60), Policy{Context: 4096, Drafters: []Drafter{{}, observed(small, 0.75, 0.5), large}})
	if len(p.Auditions) != 1 || p.Auditions[0] != large.Name {
		t.Errorf("auditions %v, want only the unmeasured large", p.Auditions)
	}
	if p.Drafter != small.Name && (len(p.Alternates) != 1 || p.Alternates[0] != small.Name) {
		t.Errorf("planned %q with alternates %v, want the measured small to hand", p.Drafter, p.Alternates)
	}
	var priced bool
	for _, c := range p.Drafting {
		if c.Drafter == small.Name && c.Accept == 0.75 {
			priced = true
		}
	}
	if !priced {
		t.Errorf("the measured drafter's counts are not carried in the plan: %+v", p.Drafting)
	}
}

// The head keeps whichever auditioned drafter serves fastest at the lap it
// measured, and the planned one unless another clearly beats it.
func TestTheHeadKeepsWhatItsAuditionFavours(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 25), Policy{Context: 4096, Concurrency: 4, Drafters: []Drafter{{}, small, large}})
	heard := []Auditioned{
		{Drafter: observed(small, 0.75, 0.52), StepUS: 5130},
		{Drafter: observed(large, 0.84, 0.72), StepUS: 9630},
	}
	// Four requests sharing the head across 50 ms of links: the small drafter's
	// cheaper steps win, whichever the cost rule held.
	if got, _ := ChooseAuditioned(p, 66_000, heard); got.Name != small.Name {
		t.Errorf("kept %q for four requests on a 66 ms lap", got.Name)
	}
	// One request across 260 ms: the large drafter's acceptance wins.
	p1 := planned(t, pair(80<<30, 900, 130), Policy{Context: 4096, Drafters: []Drafter{{}, small, large}})
	if got, _ := ChooseAuditioned(p1, 280_000, heard); got.Name != large.Name {
		t.Errorf("kept %q for one request on a 280 ms lap", got.Name)
	}
}

// Planned for four requests across 50 ms, the small drafter pays best; with
// one in flight the large one would. The plan starts with the small one but
// makes the head's room for the large one and has it fetched, so the head can
// move to it when the load falls, without holding more than it planned to.
func TestAPlanMakesRoomForWhatPaysWithFewerRequests(t *testing.T) {
	both := []Drafter{{}, observed(small, 0.75, 0.52), observed(large, 0.84, 0.72)}
	p := planned(t, pair(80<<30, 900, 25), Policy{Context: 4096, Concurrency: 4, Drafters: both})
	if p.Drafter != small.Name || p.RoomFor != large.Name || len(p.Alternates) != 1 || p.Alternates[0] != large.Name {
		t.Errorf("planned %q with room for %q and alternates %v, want small, room for large, alternates [large]",
			p.Drafter, p.RoomFor, p.Alternates)
	}
	// Planned for one request, the large drafter is the one that pays. The
	// small one fits its room and is kept to hand all the same: which pays
	// was judged on the network as probed, and the head corrects that against
	// the network as it measures it only among the drafters it has.
	one := planned(t, pair(80<<30, 900, 25), Policy{Context: 4096, Concurrency: 1, Drafters: both})
	if one.Drafter != large.Name || len(one.Alternates) != 1 || one.Alternates[0] != small.Name {
		t.Errorf("planned %q with alternates %v for one request, want large with [small]", one.Drafter, one.Alternates)
	}
}

// The head reprices what it holds as the load and the network move, and keeps
// its drafter unless another beats it clearly.
func TestTheHeadMovesWithTheLoadAndTheNetwork(t *testing.T) {
	p := planned(t, pair(80<<30, 900, 25), Policy{Context: 4096, Concurrency: 4, Drafters: []Drafter{{}, small, large}})
	heard := []Auditioned{
		{Drafter: observed(small, 0.75, 0.52), StepUS: 5130},
		{Drafter: observed(large, 0.84, 0.72), StepUS: 9630},
	}
	for _, tc := range []struct {
		networkUS float64
		load      int
		want      string
	}{
		{50_000, 1, large.Name},  // one request across 50 ms: acceptance pays
		{50_000, 4, small.Name},  // four share the head's drafting: cheap steps pay
		{0, 1, small.Name},       // no network to hide drafting in
		{260_000, 4, large.Name}, // a long lap hides the large one even for four
	} {
		got, considered := Reconsider(p, tc.networkUS, tc.load, heard, "")
		if got.Name != tc.want {
			t.Errorf("%.0f us of network, %d in flight: held %q, want %q (%+v)", tc.networkUS, tc.load, got.Name, tc.want, considered)
		}
	}
	// Two drafters priced within the margin of each other: the one held stays.
	close := []Auditioned{
		{Drafter: observed(small, 0.80, 0.6), StepUS: 5000},
		{Drafter: observed(large, 0.80, 0.6), StepUS: 5000},
	}
	for _, held := range []string{small.Name, large.Name} {
		if got, _ := Reconsider(p, 50_000, 1, close, held); got.Name != held {
			t.Errorf("moved from %q to %q, priced the same", held, got.Name)
		}
	}
}

// A machine with room for the embedding and the drafter, but not for one
// block beside them, cannot be the head. Room for less than a block read as
// no limit at all, and a 3090 was made head of a 32B ring with fourteen
// blocks and a drafter it could not hold.
func TestAHeadWithNoRoomForABlockIsNotTheHead(t *testing.T) {
	spec := qwen8b()
	cramped := spec.HeadResident + large.Bytes + spec.BlockBytes/2
	r := RoomOf(spec, 4096, 1)
	r.HeadBytes += large.Bytes
	if got := r.MaxBlocks(Capability{WorkingSet: cramped}, true); got != -1 {
		t.Fatalf("room for half a block as the head allows %d blocks, want none (-1)", got)
	}

	ms := pair(80<<30, 900, 130)
	ms[0].Capability.WorkingSet = cramped
	p := planned(t, ms, Policy{Context: 4096, Drafters: []Drafter{large}})
	for _, a := range p.Assignments {
		if a.Head && a.MemberID == ms[0].ID {
			t.Fatalf("the cramped machine was made the head with %d blocks", a.Blocks.Len())
		}
	}
}

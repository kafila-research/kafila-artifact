package mlxrunner

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

func machines(bytes ...int64) []session.Member {
	out := make([]session.Member, len(bytes))
	for i, b := range bytes {
		// A peer id gives the head an address the ring can close on, which
		// the planner requires of any plan it will return.
		out[i] = session.Member{ID: i, PeerID: string(rune('a' + i)), Capability: session.Capability{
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
	if _, err := chooseModel(machines(1<<20, 1<<20), session.Policy{Context: 4096, Concurrency: 1}); err == nil {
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

	policy := session.Policy{Context: 4096, Concurrency: 1}
	got, err := chooseModel(ms, policy)
	if err != nil {
		t.Fatalf("choose: %v", err)
	}
	var largest int64
	for _, f := range plannable(fits, ms, policy) {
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
	got, err := chooseModel(ms, session.Policy{Context: 4096, Concurrency: 1})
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

// The room says, for every catalogue model, whether these machines can run it
// and how: alone, divided, or not at all and by how much.
//
// At a context the app would ask for: at a model's full context, the cache
// four requests reserve outweighs a small model many times over.
func TestSurveyVerdicts(t *testing.T) {
	const context = 8192
	alone := []session.Member{{ID: 0, PeerID: "host", Capability: machineCap("host", 16)}}
	room := survey(alone, context, defaultConcurrency, false)
	if room.PooledBytes != 16<<30 {
		t.Fatalf("pooled = %d", room.PooledBytes)
	}
	byName := func(r control.Room, name string) control.Option {
		for _, o := range r.Options {
			if o.Model == name {
				return o
			}
		}
		t.Fatalf("%s is not in the room", name)
		return control.Option{}
	}
	if o := byName(room, "qwen3-0.6b"); o.Verdict != control.VerdictLocal {
		t.Errorf("qwen3-0.6b on one machine is %s, want local", o.Verdict)
	}
	if o := byName(room, "llama-3.3-70b"); o.Verdict != control.VerdictShort || o.ShortBytes <= 0 {
		t.Errorf("llama-3.3-70b on 16 GiB is %s short by %d, want short by something", o.Verdict, o.ShortBytes)
	}

	two := append(alone, session.Member{ID: 1, PeerID: "friend", Capability: machineCap("friend", 16)})
	o := byName(survey(two, context, defaultConcurrency, false), "qwen3-8b")
	if o.Verdict != control.VerdictSplit || len(o.Split) != 2 {
		t.Fatalf("qwen3-8b on two machines is %s split %v, want divided between both", o.Verdict, o.Split)
	}
	if blocks := o.Split[0].Blocks + o.Split[1].Blocks; blocks != 36 {
		t.Fatalf("the split holds %d blocks of 36", blocks)
	}
	if o.EstTokS != 0 {
		t.Fatalf("est_tok_s = %v for machines that measured nothing, want none", o.EstTokS)
	}
}

// A room planned for a length nothing fits still says what fits a shorter
// one: a host whose Settings ask for 256k sees the lengths to choose instead.
func TestSurveySaysHowLongEachModelCanTalk(t *testing.T) {
	alone := []session.Member{{ID: 0, PeerID: "host", Capability: machineCap("host", 16)}}
	long := survey(alone, 262144, defaultConcurrency, false)
	if long.Context != 262144 {
		t.Fatalf("room planned for %d", long.Context)
	}
	var small, huge control.Option
	for _, o := range long.Options {
		switch o.Model {
		case "qwen3-0.6b":
			small = o
		case "llama-3.3-70b":
			huge = o
		}
	}
	if small.MaxContext < 8192 {
		t.Errorf("qwen3-0.6b fits up to %d on 16 GiB, want at least 8192", small.MaxContext)
	}
	if small.Verdict == control.VerdictShort && small.MaxContext >= 262144 {
		t.Errorf("qwen3-0.6b is short at 256k yet said to fit it")
	}
	if huge.MaxContext != 0 {
		t.Errorf("llama-3.3-70b fits up to %d on 16 GiB, want none", huge.MaxContext)
	}

	// The same model at a length it fits says so in its verdict too.
	short := survey(alone, small.MaxContext, defaultConcurrency, false)
	for _, o := range short.Options {
		if o.Model == "qwen3-0.6b" && o.Verdict == control.VerdictShort {
			t.Errorf("qwen3-0.6b is short at %d, the length it was said to fit", small.MaxContext)
		}
	}
}

// A session that keeps only the cache each machine has room for is surveyed
// as it will be planned: a model that fits only that way is offered, and
// nothing that fits without it is lost.
//
// At 40k with four conversations, the cache four requests reserve keeps
// models off a 24 GiB machine that it holds one request's cache for.
func TestSurveyWithResidencyOffersWhatOnlyResidencyFits(t *testing.T) {
	const context = 40960
	alone := []session.Member{{ID: 0, PeerID: "host", Capability: machineCap("host", 24)}}
	without := survey(alone, context, defaultConcurrency, false)
	with := survey(alone, context, defaultConcurrency, true)

	verdict := map[string]control.Verdict{}
	for _, o := range without.Options {
		verdict[o.Model] = o.Verdict
	}
	gained := 0
	for _, o := range with.Options {
		before := verdict[o.Model]
		switch {
		case before != control.VerdictShort && o.Verdict == control.VerdictShort:
			t.Errorf("%s fits without residency and not with it", o.Model)
		case before == control.VerdictShort && o.Verdict != control.VerdictShort:
			gained++
		}
		if o.Verdict == control.VerdictShort && o.ShortBytes <= 0 {
			t.Errorf("%s is short by %d with residency, want by something", o.Model, o.ShortBytes)
		}
	}
	if gained == 0 {
		t.Fatalf("residency offers nothing more on 24 GiB at %d x %d", context, defaultConcurrency)
	}
}

// The model chosen is one the session can then be planned with, at the
// concurrency and context it will serve. Choosing at one request and planning
// at four chose a model for a 64 GB laptop and a 24 GB card that the plan then
// refused, after everybody had joined.
func TestTheChosenModelIsOneThePlanCanDivide(t *testing.T) {
	ms := machines(64<<30, 24<<30)
	for _, policy := range []session.Policy{
		{Concurrency: 4},
		{Concurrency: 4, Context: 8192},
		{Concurrency: 12, Context: 4096},
	} {
		got, err := chooseModel(ms, policy)
		if err != nil {
			continue // nothing fits at this policy, which is an answer too
		}
		if _, err := session.BuildPlanWith(got.Name, got.Spec(), ms, policy); err != nil {
			t.Errorf("policy %+v chose %s, which the plan refuses: %v", policy, got.Name, err)
		}
	}
}

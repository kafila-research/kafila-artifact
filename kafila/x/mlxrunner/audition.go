package mlxrunner

import (
	"cmp"
	"context"
	"fmt"
	"log/slog"
	"slices"
	"time"

	"github.com/ollama/ollama/x/cluster/agent"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/tokenizer"
)

// Trying drafters before serving.
//
// How often a target agrees with a drafter belongs to the pair and cannot be
// derived, so where no session has measured it the planner chooses on cost
// and names the drafters worth trying (session.Plan.Auditions). The head tries
// them before it answers anyone, so nobody is served by a drafter the session
// would not have chosen knowing what it was worth.
//
// Trying one needs no drafting. The target reads a text once, and at every
// position its top choice is what greedy decoding would commit; a drafter fed
// the same text and asked for its top choice at each position agrees with the
// target exactly as often as its drafts would be accepted, since a draft is
// only ever judged on a prefix the target already agreed with. Where the
// target's choice is the drafter's second instead, pre-drafting, which drafts
// the runner-up's continuation, would have had the round ready. A drafter from
// another family, which reads the text as other tokens, is judged as its drafts
// are carried across as text (bridgedAgreement). The drafter's step is timed on
// the head as it would run there. Measured on an A100 against
// what speculating recorded, the agreement was within 0.01 of acceptance for
// three drafters of Qwen3-8B.

// auditionText is what the target and every drafter read: prose, code and a
// list, so that no one kind of text decides which drafter is kept.
const auditionText = `A network of ordinary computers can run a language model that none of them could hold alone, by giving each machine a contiguous run of the model's layers and passing the activations from one machine to the next. Each token has to travel the whole ring before the next one can begin, so when the machines are far apart the time spent waiting on the network is much larger than the time spent computing.

def parse_config(path):
    """Read a JSON configuration file and fill in defaults."""
    with open(path) as f:
        data = json.load(f)
    defaults = {"timeout": 30, "retries": 3, "verbose": False}
    for key, value in defaults.items():
        data.setdefault(key, value)
    return data

func fibonacci(n int) int {
	a, b := 0, 1
	for i := 0; i < n; i++ {
		a, b = b, a+b
	}
	return a
}

Three things decide how quickly such a ring answers: how long a token spends on the network, how fast the slowest machine reads its share of the weights, and how many tokens each round around the ring can commit. The last is what a small draft model changes. It guesses several tokens ahead, the large model checks all of them in one pass, and every guess it agrees with is a token that did not need a round of its own.

- The draft model runs on the machine that holds the embedding.
- Rejected guesses cost nothing beyond the round they were checked in.
- The output is the same as the large model would have produced on its own.`

// auditionSteps is how many decode steps each drafter is timed over, after one
// that is not counted, since the first carries the shapes' first compilation.
const auditionSteps = 12

// auditionLeakLimit is how much more the device may hold after hearing a
// drafter than before, for allocator rounding, before the audition takes it
// for a drafter whose memory was not given back.
const auditionLeakLimit = 64 << 20

// auditioning is what a head planned on cost needs to choose its drafter.
type auditioning struct {
	// candidates maps each drafter to try to its local model.
	candidates map[string]string
	// onDisk maps every drafter the head has to its local model: the one
	// kept may be one measured by an earlier session and not tried again.
	onDisk map[string]string
	// target is the planned model's name, under which counts are recorded.
	target string
	// choose keeps one of the drafters heard, given the decode lap measured.
	choose func(lapUS float64, heard []session.Auditioned) session.Drafter
}

// heardDrafter is what an audition measured of one drafter.
type heardDrafter struct {
	name                 string
	agreed, hits, judged int
	step                 time.Duration
	bridged              bool // drafts cross to the target as text
}

// audition tries every candidate against the target through pipeline, before
// the head serves, and returns the drafter to keep and its local model, or ""
// to serve without one. Each is loaded, measured and unloaded in turn, so the
// head never holds more than the one drafter the plan made room for.
func audition(worker *mlxthread.Thread, pipeline *agent.RingModel, a *auditioning) (string, string, error) {
	started := time.Now()
	const sequence = "audition"
	tokens := pipeline.Tokenizer().Encode(auditionText, false)
	n := len(tokens)

	// The target's top choice at every position, from one pass round the ring.
	var input *mlx.Array
	hop := func(fn func() error) error {
		return worker.Do(context.Background(), func() error {
			previous := mlx.SetOwner(sequence)
			defer mlx.SetOwner(previous)
			return fn()
		})
	}

	// The decode lap on a short context, before the audition sends anything
	// large, and again once it is over: what the session will pay per round,
	// and whether trying the drafters left it paying more.
	lapBefore, err := shortLap(worker, pipeline, "audition-before", tokens[:8])
	if err != nil {
		return "", "", err
	}

	phase := time.Now()
	if err := hop(func() error { input = mlx.FromValues(tokens, 1, n); return nil }); err != nil {
		return "", "", err
	}
	hidden, _ := pipeline.Forward(&batch.Batch{
		Sequence: sequence, InputIDs: input, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)},
	}, nil)
	if hidden == nil {
		return "", "", fmt.Errorf("mlxrunner: the target did not answer the audition")
	}
	logits := pipeline.Unembed(hidden)
	var target []int32
	if err := hop(func() error { target = logits.Argmax(-1, false).AsType(mlx.DTypeInt32).Ints(); return nil }); err != nil {
		return "", "", err
	}
	slog.Info("audition: memory before drafters", "active", mlx.PrettyBytes(activeOn(worker)))
	slog.Info("audition: target read the text", "tokens", n, "took", time.Since(phase).Round(time.Millisecond))
	phase = time.Now()

	// The decode lap, as the session will pay it: a few tokens decoded plainly.
	var laps []time.Duration
	next := target[n-1]
	for i := range 6 {
		began := time.Now()
		if err := hop(func() error { input = mlx.FromValues([]int32{next}, 1, 1); return nil }); err != nil {
			return "", "", err
		}
		h, _ := pipeline.Forward(&batch.Batch{
			Sequence: sequence, InputIDs: input, SeqOffsets: []int32{int32(n + i)}, SeqQueryLens: []int32{1},
		}, nil)
		if h == nil {
			return "", "", fmt.Errorf("mlxrunner: the target did not answer the audition's decode")
		}
		l := pipeline.Unembed(h)
		if err := hop(func() error { next = l.Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()[0]; return nil }); err != nil {
			return "", "", err
		}
		if i > 0 {
			laps = append(laps, time.Since(began))
		}
	}
	if err := pipeline.Release(sequence); err != nil {
		slog.Warn("audition: the target's cache was not released", "error", err)
	}
	_ = hop(func() error { mlx.Sweep(); return nil })
	lap := median(laps)
	slog.Info("audition: lap on the text", "lap", lap.Round(100*time.Microsecond), "laps", laps, "took", time.Since(phase).Round(time.Millisecond))

	var heard []session.Auditioned
	var measured []heardDrafter
	names := make([]string, 0, len(a.candidates))
	for name := range a.candidates {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		// One drafter the device cannot hold is skipped, not the audition.
		var h heardDrafter
		before := activeOn(worker)
		err := optional(func() error {
			var err error
			h, err = hearDrafter(worker, name, a.candidates[name], pipeline.Tokenizer(), tokens, target)
			return err
		})
		// Hearing a drafter must leave the device as it found it. One that
		// does not is a bug, and every drafter after it would be judged on
		// the memory it kept: the audition stops, keeping what it has.
		if left := activeOn(worker) - before; left > auditionLeakLimit {
			slog.Error("audition: a drafter left memory behind; hearing no more",
				"drafter", name, "left", mlx.PrettyBytes(left))
			if err == nil && h.judged > 0 {
				measured = append(measured, h)
				heard = append(heard, session.Auditioned{
					Drafter: session.Drafter{Name: name, Observed: &session.Observed{
						Accept: float64(h.agreed) / float64(h.judged),
						Hit:    float64(h.hits) / float64(h.judged),
					}},
					StepUS: float64(h.step.Microseconds()),
				})
			}
			break
		}
		if err != nil {
			slog.Warn("audition: drafter not heard", "drafter", name, "error", err)
			continue
		}
		if h.judged == 0 {
			continue // nowhere in the text could it be judged
		}
		measured = append(measured, h)
		heard = append(heard, session.Auditioned{
			Drafter: session.Drafter{Name: name, Observed: &session.Observed{
				Accept: float64(h.agreed) / float64(h.judged),
				Hit:    float64(h.hits) / float64(h.judged),
			}},
			StepUS: float64(h.step.Microseconds()),
		})
	}

	lapAfter, err := shortLap(worker, pipeline, "audition-after", tokens[:8])
	if err != nil {
		return "", "", err
	}
	slog.Info("audition: laps", "before", lapBefore.Round(100*time.Microsecond), "on_text", lap.Round(100*time.Microsecond),
		"after", lapAfter.Round(100*time.Microsecond))

	kept := a.choose(float64(lap.Microseconds()), heard)
	for _, h := range measured {
		// What was measured is kept, so the next session plans these as known.
		recordDrafting(h.name, a.target)(session.Tally{
			Agreed: int64(h.agreed), Trials: int64(h.judged),
			Hits: int64(h.hits), Tries: int64(h.judged),
			StepMicros: h.step.Microseconds() * auditionSteps, Steps: auditionSteps,
		})
		slog.Info("audition: drafter heard", "drafter", h.name,
			"accept", fmt.Sprintf("%.3f", float64(h.agreed)/float64(h.judged)),
			"hit", fmt.Sprintf("%.3f", float64(h.hits)/float64(h.judged)),
			"step", h.step.Round(10*time.Microsecond), "bridged", h.bridged, "judged", h.judged, "kept", h.name == kept.Name)
	}
	slog.Info("audition done", "kept", kept.Name, "lap", lap.Round(100*time.Microsecond),
		"tokens", n, "took", time.Since(started).Round(time.Millisecond))
	if kept.Name == "" {
		return "", "", nil
	}
	return kept.Name, cmp.Or(a.candidates[kept.Name], a.onDisk[kept.Name]), nil
}

// hearDrafter loads one drafter, measures it against the target's choices over
// tokens, and unloads it.
func hearDrafter(worker *mlxthread.Thread, name, local string, targetTok *tokenizer.Tokenizer, tokens, target []int32) (heardDrafter, error) {
	h := heardDrafter{name: name}
	began := time.Now()
	defer func() {
		slog.Info("audition: drafter phases", "drafter", name, "total", time.Since(began).Round(time.Millisecond))
	}()
	s, err := loadWhole(worker, local, "audition:"+name)
	if err != nil {
		return h, err
	}
	const sequence = "audition"
	loaded := time.Now()
	slog.Info("audition: drafter loaded", "drafter", name, "took", loaded.Sub(began).Round(time.Millisecond))
	defer func() {
		// What the measuring made belongs to the audition, and the weights to
		// the drafter's own owner, which Unload frees. The audition's arrays
		// are swept after it, since releasing the drafter's cache is what
		// lets its buffers go.
		unloading := time.Now()
		if err := s.Unload(); err != nil {
			slog.Warn("audition: drafter not unloaded", "drafter", name, "error", err)
		}
		_ = s.OnThread(sequence, func() error { mlx.Sweep(); mlx.ClearCache(); return nil })
		slog.Info("audition: drafter unloaded", "drafter", name, "measured_in", unloading.Sub(loaded).Round(time.Millisecond),
			"unload_took", time.Since(unloading).Round(time.Millisecond), "active", mlx.PrettyBytes(activeOn(worker)))
	}()

	// A drafter that reads the text as the target's own tokens is judged at
	// every position. One that reads it as other tokens drafts across the
	// vocabularies as text, and is judged the same way that text is carried
	// over (bridged, below).
	draftTok := s.Model.Tokenizer()
	own := draftTok.Encode(auditionText, false)
	bridged := !slices.Equal(own, tokens)

	n := len(own)
	on := func(fn func() error) error { return s.OnThread(sequence, fn) }
	var input *mlx.Array
	if err := on(func() error { input = mlx.FromValues(own, 1, n); return nil }); err != nil {
		return h, err
	}
	hidden, err := s.Forward(sequence, &batch.Batch{InputIDs: input, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}})
	if err != nil {
		return h, err
	}
	logits, err := s.Unembed(sequence, hidden)
	if err != nil {
		return h, err
	}
	var first, second []int32
	if err := on(func() error {
		top := logits.Argmax(-1, false).AsType(mlx.DTypeInt32)
		floor := mlx.Zeros(mlx.DTypeFloat32, 1, n, 1).Add(mlx.FromValue(float32(-1e30))).AsType(logits.DType())
		rest := logits.PutAlongAxis(top.ExpandDims(-1), floor, -1)
		first, second = top.Ints(), rest.Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()
		return nil
	}); err != nil {
		return h, err
	}
	if h.bridged = bridged; bridged {
		h.agreed, h.judged = bridgedAgreement(targetTok, draftTok, tokens, target, own, first)
	} else {
		for i := range n {
			switch target[i] {
			case first[i]:
				h.agreed++
				h.hits++
			case second[i]:
				h.hits++
			}
		}
		h.judged = n
	}

	// Its step on this machine, one token at a time as drafting takes it.
	next := first[n-1]
	var steps []time.Duration
	for i := range auditionSteps + 1 {
		began := time.Now()
		if err := on(func() error { input = mlx.FromValues([]int32{next}, 1, 1); return nil }); err != nil {
			return h, err
		}
		hid, err := s.Forward(sequence, &batch.Batch{InputIDs: input, SeqOffsets: []int32{int32(n + i)}, SeqQueryLens: []int32{1}})
		if err != nil {
			return h, err
		}
		l, err := s.Unembed(sequence, hid)
		if err != nil {
			return h, err
		}
		if err := on(func() error { next = l.Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()[0]; return nil }); err != nil {
			return h, err
		}
		if i > 0 {
			steps = append(steps, time.Since(began))
		}
	}
	h.step = median(steps)
	return h, nil
}

// textCodec is what judging across vocabularies needs of a tokenizer.
type textCodec interface {
	Encode(s string, addBOS bool) []int32
	Decode(ids []int32) string
}

// bridgedAgreement is how often a drafter reading text as other tokens than
// the target's agrees with it, judged as its drafts are carried across: where
// both have just finished a token at the same point in the text, the
// drafter's next token is written out, re-encoded as the target's tokens after
// the text before it (modelDraftSession.crossBack does the same), and agrees if
// the first of those is the target's own next choice. Points where only one
// tokenizer has a boundary are not judged, and drafting across vocabularies
// never has its next round ready, so such a drafter has no pre-draft hits.
//
// tokens are the target's reading of the text and target its choice after
// each; own and first the drafter's.
func bridgedAgreement(targetTok, draftTok textCodec, tokens, target, own, first []int32) (agreed, judged int) {
	ends := func(tok textCodec, ids []int32) []int {
		out := make([]int, len(ids))
		for i := range ids {
			out[i] = len(tok.Decode(ids[:i+1]))
		}
		return out
	}
	at := map[int]int{}
	for j, end := range ends(draftTok, own) {
		at[end] = j
	}
	for i, end := range ends(targetTok, tokens) {
		j, ok := at[end]
		if !ok {
			continue
		}
		judged++
		tail := tokens[max(0, i+1-modelDraftBridgeWindow) : i+1]
		full := targetTok.Encode(targetTok.Decode(tail)+draftTok.Decode([]int32{first[j]}), false)
		if len(full) > len(tail) && slices.Equal(full[:len(tail)], tail) && full[len(tail)] == target[i] {
			agreed++
		}
	}
	return agreed, judged
}

// median of a non-empty set of durations.
func median(ds []time.Duration) time.Duration {
	if len(ds) == 0 {
		return 0
	}
	s := slices.Clone(ds)
	slices.Sort(s)
	return s[len(s)/2]
}

// shortLap is the median decode lap after prefilling prefix as sequence, over
// five tokens decoded plainly, and releases the sequence after.
func shortLap(worker *mlxthread.Thread, pipeline *agent.RingModel, sequence string, prefix []int32) (time.Duration, error) {
	hop := func(fn func() error) error {
		return worker.Do(context.Background(), func() error {
			previous := mlx.SetOwner(sequence)
			defer mlx.SetOwner(previous)
			return fn()
		})
	}
	defer func() {
		if err := pipeline.Release(sequence); err != nil {
			slog.Warn("audition: a lap's cache was not released", "sequence", sequence, "error", err)
		}
		_ = hop(func() error { mlx.Sweep(); return nil })
	}()
	var input *mlx.Array
	next := int32(0)
	var laps []time.Duration
	for i := -1; i < 5; i++ {
		ids, offset := []int32{next}, len(prefix)+i
		if i < 0 {
			ids, offset = prefix, 0
		}
		began := time.Now()
		if err := hop(func() error { input = mlx.FromValues(ids, 1, len(ids)); return nil }); err != nil {
			return 0, err
		}
		h, _ := pipeline.Forward(&batch.Batch{
			Sequence: sequence, InputIDs: input, SeqOffsets: []int32{int32(offset)}, SeqQueryLens: []int32{int32(len(ids))},
		}, nil)
		if h == nil {
			return 0, fmt.Errorf("mlxrunner: the target did not answer a lap")
		}
		l := pipeline.Unembed(h)
		if err := hop(func() error { next = l.Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()[len(ids)-1]; return nil }); err != nil {
			return 0, err
		}
		if i >= 0 {
			laps = append(laps, time.Since(began))
		}
	}
	return median(laps), nil
}

// activeOn is what the device holds now, asked on worker.
func activeOn(worker *mlxthread.Thread) int {
	var n int
	_ = worker.Do(context.Background(), func() error { n = mlx.ActiveMemory(); return nil })
	return n
}

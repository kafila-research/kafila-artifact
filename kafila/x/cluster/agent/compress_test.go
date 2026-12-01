package agent

import (
	"math"
	"os"
	"runtime"
	"testing"

	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
)

// Eight-bit activations at a stage boundary must leave the model choosing
// what it would have chosen.
//
// A prompt goes through the head's blocks, crosses to the tail's either
// exactly or through the wire's eight-bit encoding, and each position's next
// token is read off the head's output projection. The two must pick the same
// token almost everywhere; the test logs how often, and how far the hidden
// states moved, so the number is there to weigh.
//
//	OLLAMA_TEST_MLX_MODEL=qwen3-mlx:1.7b go test ./x/cluster/agent/ -run TestEightBitActivationsKeepTheModelsChoices -v
func TestEightBitActivationsKeepTheModelsChoices(t *testing.T) {
	modelName := os.Getenv("OLLAMA_TEST_MLX_MODEL")
	if modelName == "" {
		t.Skip("set OLLAMA_TEST_MLX_MODEL to a safetensors model name")
	}
	if err := mlx.CheckInit(); err != nil {
		t.Skipf("MLX runtime unavailable: %v", err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	spec, err := model.Inspect(modelName)
	if err != nil {
		t.Fatalf("inspect: %v", err)
	}
	plan, err := spec.Split(2)
	if err != nil {
		t.Fatalf("split: %v", err)
	}
	head, err := Load(nil, Config{ModelName: modelName, Model: spec, Assignment: plan[0]})
	if err != nil {
		t.Fatalf("load head: %v", err)
	}
	tail, err := Load(nil, Config{ModelName: modelName, Model: spec, Assignment: plan[1]})
	if err != nil {
		t.Fatalf("load tail: %v", err)
	}

	// Real text, long enough to have a sink position and a few hundred others,
	// so the comparison is over the distributions a chat produces.
	text := "<|im_start|>user\nExplain how the uncertainty principle limits what we can know " +
		"about a particle, and how that differs from a limit of our instruments. Use one " +
		"everyday analogy, then say where the analogy breaks down.<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n\n</think>\n\nThe uncertainty principle says that " +
		"certain pairs of properties, such as a particle's position and its momentum, cannot " +
		"both be known to arbitrary precision at the same time. This is not a statement about " +
		"clumsy measuring devices. It follows from the way quantum states are described: a " +
		"particle is represented by a wave function, and a wave that is sharply localised in " +
		"space is necessarily made up of many different wavelengths, which correspond to many " +
		"different momenta. Squeezing one spread widens the other. An everyday analogy is a " +
		"short musical note: the briefer the sound, the less well defined its pitch, because a " +
		"pitch needs many cycles to be heard. The analogy breaks down because"
	tokens := head.Model.Tokenizer().Encode(text, false)
	t.Logf("%d prompt tokens", len(tokens))

	var exactLogits []float32
	choices := func(sequence string, encode bool) ([]int, []float32) {
		t.Helper()
		dtype, shape, payload, err := head.ForwardSerialized(sequence, headBatch(tokens))
		if err != nil {
			t.Fatalf("head forward: %v", err)
		}
		req := wire.Request{DType: dtype.String(), Shape: shape}
		if encode {
			req.Compress = wire.EncodingQ8
			sent := wire.Encode(&req, payload)
			t.Logf("boundary: %d bytes exact, %d encoded", len(payload), len(sent))
			if payload, err = wire.Decode(&req, sent); err != nil {
				t.Fatal(err)
			}
		}
		hidden, err := rebuild(req, payload)
		if err != nil {
			t.Fatal(err)
		}
		out, err := tail.Forward(sequence, &batch.Batch{
			Hidden: hidden, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(tokens))},
		})
		if err != nil {
			t.Fatalf("tail forward: %v", err)
		}
		logits, err := head.Unembed(sequence, out)
		if err != nil {
			t.Fatalf("unembed: %v", err)
		}
		values := floats(logits)
		if !encode {
			exactLogits = values
		}
		vocab := len(values) / len(tokens)
		picks := make([]int, len(tokens))
		for p := range tokens {
			row := values[p*vocab : (p+1)*vocab]
			best := 0
			for i, v := range row {
				if v > row[best] {
					best = i
				}
			}
			picks[p] = best
		}
		return picks, floats(out)
	}

	exact, exactHidden := choices("exact", false)
	coded, codedHidden := choices("q8", true)

	// Where they differ, how close the exact run's top two were: a choice
	// that flips between near-equals is noise, one that flips a clear winner
	// is damage.
	vocab := len(exactLogits) / len(tokens)
	same := 0
	for p := range exact {
		if exact[p] == coded[p] {
			same++
			continue
		}
		row := exactLogits[p*vocab : (p+1)*vocab]
		t.Logf("position %d: exact picks %d (logit %.3f), eight-bit picks %d (logit %.3f in the exact run)",
			p, exact[p], row[exact[p]], coded[p], row[coded[p]])
	}
	var dot, ne, nc, maxAbs, peak float64
	for i := range exactHidden {
		e, c := float64(exactHidden[i]), float64(codedHidden[i])
		dot, ne, nc = dot+e*c, ne+e*e, nc+c*c
		maxAbs = math.Max(maxAbs, math.Abs(e-c))
		peak = math.Max(peak, math.Abs(e))
	}
	agreement := float64(same) / float64(len(exact))
	t.Logf("next-token choice agrees at %d of %d positions (%.1f%%)", same, len(exact), 100*agreement)
	t.Logf("final hidden state: cosine %.6f, max |diff| %.4f against peak %.2f", dot/math.Sqrt(ne*nc), maxAbs, peak)
	if agreement < 0.97 {
		t.Errorf("eight-bit activations change the next token at %.1f%% of positions", 100*(1-agreement))
	}
}

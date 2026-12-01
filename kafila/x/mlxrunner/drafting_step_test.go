package mlxrunner

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// The step probe prices a drafter it has never fetched (mlx.DraftStepCost).
// This holds it to the drafters themselves: each named model is loaded whole
// from the local store and timed one token at a time, as an audition times
// it, and the probe at the model's shape is set beside that. For a quantized
// drafter the probe at its bf16 shape, what it used to be priced at, is shown
// too.
//
// Needs the models in the store, so it is opt-in. Each is named as the store
// tags it, which for a model fetched whole is its block range:
//
//	KAFILA_STEP_CHECK=qwen3-0.6b:0-28-head-tail OLLAMA_MODELS=<store> \
//	  go test ./x/mlxrunner -run TestTheStepProbeMatchesTheDrafter -v
func TestTheStepProbeMatchesTheDrafter(t *testing.T) {
	names := os.Getenv("KAFILA_STEP_CHECK")
	if names == "" {
		t.Skip("set KAFILA_STEP_CHECK to catalogue models in OLLAMA_MODELS")
	}
	worker, err := mlxthread.Start("step-check", func() error {
		if err := mlx.CheckInit(); err != nil {
			return err
		}
		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
	if err != nil {
		t.Skipf("MLX unavailable: %v", err)
	}
	defer worker.Stop(context.Background(), nil)

	for _, local := range strings.Split(names, ",") {
		name, _, _ := strings.Cut(local, ":")
		entry, ok := catalogue.ByName(name)
		if !ok {
			t.Fatalf("%s is not in the catalogue", name)
		}
		shape, ok := shapeOf(entry)
		if !ok {
			t.Fatalf("%s: the catalogue does not record its shape", name)
		}
		measured := measuredStep(t, worker, local)

		var probed, asBF16 float64
		_ = worker.Do(context.Background(), func() error {
			probed = mlx.DraftStepCost(shape)
			mlx.Sweep()
			mlx.ClearCache()
			plain := shape
			plain.Bits, plain.Group, plain.Mode = 0, 0, ""
			asBF16 = mlx.DraftStepCost(plain)
			mlx.Sweep()
			mlx.ClearCache()
			return nil
		})
		ratio := probed / float64(measured.Microseconds())
		t.Logf("%-22s measured %6.0f us  probed %6.0f us (%.2fx)  at bf16 %6.0f us (%.2fx)",
			name, float64(measured.Microseconds()), probed, ratio, asBF16, asBF16/float64(measured.Microseconds()))
		if ratio < 0.5 || ratio > 2 {
			t.Errorf("%s: the probe prices a step at %.2fx what it measured", name, ratio)
		}
	}
}

// measuredStep is the median single-token decode step of the named model,
// loaded whole from the store.
func measuredStep(t *testing.T, worker *mlxthread.Thread, name string) time.Duration {
	t.Helper()
	s, err := loadWhole(worker, name, "step-check:"+name)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	defer s.Unload()
	const sequence = "step-check"
	on := func(fn func() error) error { return s.OnThread(sequence, fn) }
	prompt := s.Model.Tokenizer().Encode(auditionText, false)
	n := len(prompt)
	var input *mlx.Array
	_ = on(func() error { input = mlx.FromValues(prompt, 1, n); return nil })
	if _, err := s.Forward(sequence, &batch.Batch{InputIDs: input, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}}); err != nil {
		t.Fatalf("%s: prefill: %v", name, err)
	}
	next := prompt[n-1]
	var steps []time.Duration
	for i := range 33 {
		began := time.Now()
		_ = on(func() error { input = mlx.FromValues([]int32{next}, 1, 1); return nil })
		h, err := s.Forward(sequence, &batch.Batch{InputIDs: input, SeqOffsets: []int32{int32(n + i)}, SeqQueryLens: []int32{1}})
		if err != nil {
			t.Fatalf("%s: step: %v", name, err)
		}
		l, err := s.Unembed(sequence, h)
		if err != nil {
			t.Fatalf("%s: unembed: %v", name, err)
		}
		_ = on(func() error { next = l.Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()[0]; return nil })
		if i > 0 {
			steps = append(steps, time.Since(began))
		}
	}
	_ = s.Release(sequence)
	return median(steps)
}

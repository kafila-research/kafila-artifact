package agent

import (
	"math"
	"os"
	"runtime"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// A session parked and restored must continue exactly as one that was never
// parked, on either way a cache leaves the device: anything lost or misplaced
// on the way would change the next hidden state without any error.
//
//	OLLAMA_TEST_MLX_MODEL=qwen3-mlx:0.6b go test ./x/cluster/agent/ -run TestAParkedSessionMatchesOneThatNeverParked -v
func TestAParkedSessionMatchesOneThatNeverParked(t *testing.T) {
	for _, tc := range []struct {
		name     string
		prefetch bool
	}{{"mirror", false}, {"prefetch", true}} {
		t.Run(tc.name, func(t *testing.T) {
			saved := spillPrefetch
			spillPrefetch = func() bool { return tc.prefetch }
			defer func() { spillPrefetch = saved }()
			if tc.prefetch && mlx.Prefetch(false) != nil {
				t.Skip("no CUDA runtime to prefetch with")
			}
			parkedMatchesClean(t)
		})
	}
}

func parkedMatchesClean(t *testing.T) {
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
	s, err := Load(nil, Config{
		ModelName: modelName, Model: spec,
		Assignment: shard.Assignment{Range: shard.Range{Start: 0, End: spec.Blocks}, Role: shard.Head | shard.Tail},
	})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	s.SetKVBudget(1) // room for nothing: every other session's frame parks this one

	at := func(sequence string, tokens []int32, offset int) *mlx.Array {
		t.Helper()
		out, err := s.Forward(sequence, &batch.Batch{
			InputIDs:     mlx.FromValues(tokens, 1, len(tokens)),
			SeqOffsets:   []int32{int32(offset)},
			SeqQueryLens: []int32{int32(len(tokens))},
		})
		if err != nil {
			t.Fatalf("forward %s at %d: %v", sequence, offset, err)
		}
		return out
	}

	prompt := []int32{9707, 1879, 11, 1246, 525, 498, 3351, 30}
	next := []int32{358, 1079, 264}

	// Parked between every token, and restored from the mirror each time.
	at("parked", prompt, 0)
	var parked []float32
	for i, tok := range next {
		at("other", []int32{tok}, i) // pushes "parked" off the device
		if !s.sessions["parked"].parked {
			t.Fatalf("step %d: the session was not parked", i)
		}
		parked = floats(at("parked", []int32{tok}, len(prompt)+i))
	}

	s.SetKVBudget(0)
	at("clean", prompt, 0)
	var clean []float32
	for i, tok := range next {
		clean = floats(at("clean", []int32{tok}, len(prompt)+i))
	}

	var maxAbs float64
	for i := range clean {
		maxAbs = math.Max(maxAbs, math.Abs(float64(clean[i]-parked[i])))
	}
	t.Logf("parks=%d restores=%d, max |clean - restored| = %g", s.kv.parks, s.kv.restoresOnArrival, maxAbs)
	if maxAbs != 0 {
		t.Fatalf("a restored session differs from one never parked by up to %g", maxAbs)
	}
}

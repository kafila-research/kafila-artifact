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

// A stage that verified drafts which were then rejected must, on the next
// frame, behave as though it had never seen them.
//
// That is the whole of rollback on a ring: no stage is told what the target
// accepted, and each finds out by the next frame starting behind its caches.
// If the rewind left anything behind, the stage would attend to tokens that are
// not in the conversation, and the answer would drift without any error.
//
//	OLLAMA_TEST_MLX_MODEL=qwen3-mlx:0.6b go test ./x/cluster/agent/ -run TestARewoundShardMatchesOneThatNeverDrafted -v
func TestARewoundShardMatchesOneThatNeverDrafted(t *testing.T) {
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
		ModelName: modelName,
		Model:     spec,
		Assignment: shard.Assignment{
			Range: shard.Range{Start: 0, End: spec.Blocks},
			Role:  shard.Head | shard.Tail,
		},
	})
	if err != nil {
		t.Fatalf("load: %v", err)
	}

	prompt := []int32{9707, 1879, 11, 1246, 525, 498, 3351, 30}
	next := int32(358)
	rejected := []int32{1, 2, 3, 4}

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

	// Never drafted: the prompt, then the next token.
	at("clean", prompt, 0)
	clean := floats(at("clean", []int32{next}, len(prompt)))

	// Drafted and rejected: the prompt, a verification frame of four drafts,
	// then the next token at the position the drafts would have started from.
	at("drafted", prompt, 0)
	at("drafted", rejected, len(prompt))
	if got := s.Offset("drafted"); got != len(prompt)+len(rejected) {
		t.Fatalf("after the drafts the caches hold %d, want %d", got, len(prompt)+len(rejected))
	}
	rewound := floats(at("drafted", []int32{next}, len(prompt)))
	if got := s.Offset("drafted"); got != len(prompt)+1 {
		t.Fatalf("after the rewound frame the caches hold %d, want %d", got, len(prompt)+1)
	}

	if len(clean) != len(rewound) {
		t.Fatalf("clean produced %d values, rewound %d", len(clean), len(rewound))
	}
	// The two last frames are the same shape through the same kernels, so
	// anything the rejected drafts left behind shows as a difference far above
	// rounding.
	var maxAbs float64
	for i := range clean {
		maxAbs = math.Max(maxAbs, math.Abs(float64(clean[i]-rewound[i])))
	}
	t.Logf("max |clean - rewound| = %g", maxAbs)
	if maxAbs > 1e-2 {
		t.Fatalf("a rewound shard differs from one that never drafted by up to %g", maxAbs)
	}
}

// A conversation's next turn that differs from what was kept part way through
// resumes there, and must answer as though the kept tokens past that point had
// never been seen.
//
// This is the same rewind as rejected drafts, but far deeper: a whole reply
// rather than a few tokens, which is how a split model resumes an edited or
// re-rendered turn (mlxrunner conversations).
//
//	OLLAMA_TEST_MLX_MODEL=qwen3-mlx:0.6b go test ./x/cluster/agent/ -run TestAResumedConversationMatchesOneThatStartedThere -v
func TestAResumedConversationMatchesOneThatStartedThere(t *testing.T) {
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
		ModelName: modelName,
		Model:     spec,
		Assignment: shard.Assignment{
			Range: shard.Range{Start: 0, End: spec.Blocks},
			Role:  shard.Head | shard.Tail,
		},
	})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	at := func(sequence string, tokens []int32, offset int) []float32 {
		t.Helper()
		out, err := s.Forward(sequence, &batch.Batch{
			InputIDs:     mlx.FromValues(tokens, 1, len(tokens)),
			SeqOffsets:   []int32{int32(offset)},
			SeqQueryLens: []int32{int32(len(tokens))},
		})
		if err != nil {
			t.Fatalf("forward %s at %d: %v", sequence, offset, err)
		}
		return floats(out)
	}

	shared := []int32{9707, 1879, 11, 1246, 525, 498, 3351, 30}
	kept := []int32{40, 1079, 3730, 13, 2585, 653, 498, 1492, 30, 21927, 151645, 198}
	turn := []int32{151644, 872, 198, 3838, 911}

	// Kept: a prompt and a reply one token at a time, then the next turn
	// diverging right after the shared prompt.
	at("kept", shared, 0)
	for i, tok := range kept {
		at("kept", []int32{tok}, len(shared)+i)
	}
	resumed := at("kept", turn, len(shared))
	if got := s.Offset("kept"); got != len(shared)+len(turn) {
		t.Fatalf("after resuming the caches hold %d, want %d", got, len(shared)+len(turn))
	}

	// Fresh: only the shared prompt, then the same turn.
	at("fresh", shared, 0)
	fresh := at("fresh", turn, len(shared))

	if len(fresh) != len(resumed) {
		t.Fatalf("fresh produced %d values, resumed %d", len(fresh), len(resumed))
	}
	var maxAbs float64
	for i := range fresh {
		maxAbs = math.Max(maxAbs, math.Abs(float64(fresh[i]-resumed[i])))
	}
	t.Logf("max |fresh - resumed| = %g", maxAbs)
	if maxAbs > 1e-2 {
		t.Fatalf("a resumed conversation differs from one that started there by up to %g", maxAbs)
	}
}

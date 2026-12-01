package mlxrunner

import (
	"context"
	"errors"
	"os"
	"slices"
	"testing"

	"github.com/ollama/ollama/x/cluster/agent"
	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

func mlxWorker(t *testing.T) *mlxthread.Thread {
	t.Helper()
	w, err := agent.StartThread("optional-test")
	if err != nil {
		t.Skipf("MLX runtime unavailable: %v", err)
	}
	t.Cleanup(func() { _ = w.Stop(context.Background(), nil) })
	return w
}

// Something optional the device has no room for is refused before anything
// is allocated for it, and something it has room for is not.
func TestRoomNowRefusesWhatCannotFit(t *testing.T) {
	w := mlxWorker(t)
	if err := roomNow(w, 1<<50); !errors.Is(err, ErrNoRoom) {
		t.Errorf("a petabyte was not refused: %v", err)
	}
	if err := roomNow(w, 1<<20); err != nil {
		t.Errorf("a megabyte was refused: %v", err)
	}
}

// MLX refusing optional work, as a device out of memory does, is an error the
// caller carries on from: the worker thread survives it and does more work.
func TestAnMLXFailureInOptionalWorkIsAnError(t *testing.T) {
	w := mlxWorker(t)
	err := optional(func() error {
		return w.Do(context.Background(), func() error {
			mlx.Eval(mlx.Zeros(mlx.DTypeFloat32, 1<<18, 1<<20))
			return nil
		})
	})
	if err == nil {
		t.Fatal("allocating a terabyte did not fail")
	}
	if err := w.Do(context.Background(), func() error {
		x := mlx.FromValues([]float32{1, 2}, 2)
		mlx.Eval(x)
		return nil
	}); err != nil {
		t.Fatalf("the worker did not carry on after the failure: %v", err)
	}
}

// Anything else that panics in optional work is a bug, and is not hidden.
func TestABugInOptionalWorkStillPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("a bug was swallowed as if MLX had refused the work")
		}
	}()
	_ = optional(func() error {
		panic(errors.New("a bug, not MLX refusing anything"))
	})
}

// Hearing a drafter leaves the device as it found it: nothing its forward
// passes made outlives its unload. They were made as nobody's, which no sweep
// frees, and they held views of the drafter's weights, so a head that heard
// three drafters kept all three and then could not admit a request.
//
//	OLLAMA_TEST_MLX_MODEL=qwen3-0.6b:0-28-head-tail go test ./x/mlxrunner/ -run TestHearingADrafterLeavesNothing -v
func TestHearingADrafterLeavesNothing(t *testing.T) {
	local := os.Getenv("OLLAMA_TEST_MLX_MODEL")
	if local == "" {
		t.Skip("set OLLAMA_TEST_MLX_MODEL to a whole model to hear")
	}
	w := mlxWorker(t)
	// Measured as a head measures it, which sweeps nothing of its own: a
	// sweep here of arrays nobody owns is what hid this leak before.
	active := func() int {
		var n int
		_ = w.Do(context.Background(), func() error { mlx.ClearCache(); n = mlx.ActiveMemory(); return nil })
		return n
	}

	s, err := loadWhole(w, local, "tokenizer")
	if err != nil {
		t.Fatal(err)
	}
	tok := s.Model.Tokenizer()
	if err := s.Unload(); err != nil {
		t.Fatal(err)
	}
	tokens := tok.Encode(auditionText, false)
	target := append(slices.Clone(tokens[1:]), tokens[0])

	before := active()
	for range 3 {
		if _, err := hearDrafter(w, "d", local, tok, tokens, target); err != nil {
			t.Fatal(err)
		}
	}
	if after := active(); after > before+(1<<20) {
		t.Errorf("hearing a drafter three times left %s on the device", mlx.PrettyBytes(after-before))
	}
}

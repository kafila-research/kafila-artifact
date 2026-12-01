package mlx

import (
	"context"
	"errors"
	"fmt"
	"testing"
)

// MLX refusing an operation reaches a caller of the worker thread as an MLX
// error it can recognise, not only as a message, so that work the program can
// do without is abandoned instead of the process.
func TestAnMLXFailureCanBeToldFromABug(t *testing.T) {
	thread := startMLXThread(t)
	defer stopMLXThread(t, thread)

	recovered := func() (r any) {
		defer func() { r = recover() }()
		_ = thread.Do(context.Background(), func() error {
			// A terabyte: more than any device this runs on can allocate.
			Eval(Zeros(DTypeFloat32, 1<<18, 1<<20))
			return nil
		})
		return nil
	}()
	if recovered == nil {
		t.Fatal("allocating a terabyte did not fail")
	}
	e, ok := AsError(recovered)
	if !ok {
		t.Fatalf("an MLX failure was not recognised as one: %T %v", recovered, recovered)
	}
	if !e.OutOfMemory() {
		t.Errorf("an allocation the device refused was not taken for running out of memory: %v", e)
	}

	if _, ok := AsError("a string"); ok {
		t.Error("a panic that was not MLX's was taken for one")
	}
	if _, ok := AsError(fmt.Errorf("wrapped: %w", errors.New("other"))); ok {
		t.Error("an error that was not MLX's was taken for one")
	}
}

func TestOutOfMemoryIsRecognised(t *testing.T) {
	for msg, want := range map[string]bool{
		"mlx: cudaMallocAsync(&data, size, stream) failed: out of memory at transforms.cpp:73":                           true,
		"[metal::malloc] Attempting to allocate 20000000000 bytes which is greater than the maximum allowed buffer size": true,
		"[metal::malloc] Resource limit exceeded; failed to allocate":                                                    true,
		"[reshape] Cannot reshape array of size 3 into shape (2,2).":                                                     false,
	} {
		if got := (&Error{msg: msg}).OutOfMemory(); got != want {
			t.Errorf("%q: out of memory %v, want %v", msg, got, want)
		}
	}
}

// What an abandoned load had made is freed, pinned or not, and nothing else.
func TestFreeOwnedFreesOnlyThatOwner(t *testing.T) {
	withMLXThread(t, func() {
		keep := FromValues([]float32{1}, 1)
		Pin(keep)
		defer Unpin(keep)

		previous := SetOwner("abandoned")
		pinned := FromValues([]float32{2}, 1)
		Pin(pinned)
		loose := FromValues([]float32{3}, 1)
		SetOwner(previous)

		if n := FreeOwned("abandoned"); n != 2 {
			t.Errorf("freed %d arrays, want the 2 the owner made", n)
		}
		if pinned.Valid() || loose.Valid() {
			t.Error("an array of the abandoned owner survived")
		}
		if !keep.Valid() {
			t.Error("an array of another owner was freed")
		}
	})
}

package mlx

import "testing"

// Whatever backend this is built for, a machine must be able to say how much
// memory a shard may plan to occupy — or say plainly that it cannot.
//
// The failure this guards against is a confident zero. Metal publishes a
// recommended working set and CUDA publishes no size at all, so a caller that
// asked only for the Metal figure would read a 24 GB card as a machine worth no
// blocks, and a mixed session would quietly load everything onto the Mac.
func TestUsableMemoryIsPositiveOrHonest(t *testing.T) {
	skipIfNoMLX(t)

	n, err := UsableMemory()
	if err != nil {
		// Acceptable, and the point: it must not return zero and no error.
		t.Logf("no usable memory figure on this backend: %v", err)
		return
	}
	if n <= 0 {
		t.Fatalf("UsableMemory returned %d with no error; a zero must come with a reason", n)
	}
	t.Logf("usable memory: %s", PrettyBytes(n))
}

// The allocator's limit is the fallback, and unlike the recommended working set
// it is reported on every backend. If this stops being true the fallback is
// silently useless.
func TestMemoryLimitIsReported(t *testing.T) {
	skipIfNoMLX(t)

	n, err := MemoryLimit()
	if err != nil {
		t.Fatalf("no memory limit reported: %v — the fallback for backends without a working-set figure is gone", err)
	}
	if n <= 0 {
		t.Errorf("memory limit is %d", n)
	}
}

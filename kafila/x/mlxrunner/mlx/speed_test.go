package mlx

import (
	"runtime"
	"testing"
)

func TestDeviceThroughput(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := CheckInit(); err != nil {
		t.Skip("no MLX")
	}
	BindThread()
	if GPUIsAvailable() {
		SetDefaultDeviceGPU()
	}
	g := MatmulThroughput()
	t.Logf("  device throughput: %.1f GFLOP/s  (gpu=%v)", g, GPUIsAvailable())
	if g <= 0 {
		t.Fatal("measured nothing")
	}
}

// The probe runs at startup, before any request, so nothing frees what it
// makes but a sweep. It made thousands of 4 MB products and held them all
// until it returned, which filled a 24 GB card and panicked the session before
// it opened. It should leave behind only what it was given to keep.
func TestMatmulThroughputFreesItsProducts(t *testing.T) {
	withMLXThread(t, func() {
		Sweep()
		before := live()
		if g := MatmulThroughput(); g <= 0 {
			t.Fatalf("throughput %v GFLOP/s", g)
		}
		// Its two inputs, now unpinned, are all that may remain.
		if after := live(); after > before+2 {
			t.Errorf("%d arrays live after the probe, %d before: its products were not freed", after, before)
		}
		Sweep()
	})
}

func live() int {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	n := 0
	for _, a := range arrays {
		if a.Valid() {
			n++
		}
	}
	return n
}

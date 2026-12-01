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

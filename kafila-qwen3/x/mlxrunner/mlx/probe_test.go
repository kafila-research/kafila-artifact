package mlx

import (
	"runtime"
	"testing"
)

// TestReportDeviceProbes prints the three figures a planner asks a machine for.
//
// It asserts almost nothing, because there is no right answer for an arbitrary
// device — it exists so that running one command on a machine says what the
// planner will believe about it. The relationship between the three is the
// interesting part: arithmetic throughput and streaming bandwidth answer
// different questions, and a device can be quick at one and slow at the other.
//
//	go test ./x/mlxrunner/mlx/ -run TestReportDeviceProbes -v
func TestReportDeviceProbes(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := CheckInit(); err != nil {
		t.Skipf("MLX did not load: %v", err)
	}
	BindThread()
	if GPUIsAvailable() {
		SetDefaultDeviceGPU()
	}

	gflops := MatmulThroughput()
	bandwidth := MemoryBandwidth()
	dispatch := DispatchOverhead()

	t.Logf("matmul throughput  %8.1f GFLOP/s", gflops)
	t.Logf("memory bandwidth   %8.1f GB/s", bandwidth)
	t.Logf("dispatch overhead  %8.1f us per evaluation", dispatch)

	// A device that reports zero for any of them tells the planner nothing, and
	// the planner then falls back to dividing by memory. Worth failing over: it
	// means the probe did not work on this machine, which is a fact about the
	// probe rather than about the device.
	if gflops <= 0 || bandwidth <= 0 || dispatch <= 0 {
		t.Errorf("a probe returned nothing: matmul=%v bandwidth=%v dispatch=%v",
			gflops, bandwidth, dispatch)
	}
}

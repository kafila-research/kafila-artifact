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

// The head's cost is mostly reading the output projection, so a model with
// eight times the vocabulary costs the head more, and a head costs something.
// It is what --profile reports for PipeEdge, beside BlocksCost.
func TestHeadCostFollowsTheOutputProjection(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := CheckInit(); err != nil {
		t.Skipf("MLX did not load: %v", err)
	}
	BindThread()
	if !GPUIsAvailable() {
		t.Skip("no GPU")
	}
	SetDefaultDeviceGPU()

	small := Shape{Layers: 2, Hidden: 2048, Heads: 16, KVHeads: 4, HeadDim: 128, Intermediate: 8192, Vocab: 16384}
	large := small
	large.Vocab = 8 * small.Vocab

	a := HeadCost(small)
	Sweep()
	b := HeadCost(large)
	Sweep()
	t.Logf("head: %.0f us at vocab %d, %.0f us at %d", a, small.Vocab, b, large.Vocab)
	if a <= 0 || b <= 0 {
		t.Fatalf("a head cost nothing: %.0f, %.0f", a, b)
	}
	if b <= a {
		t.Errorf("eight times the vocabulary cost the head no more: %.0f us against %.0f", b, a)
	}
}

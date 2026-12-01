package mlxrunner

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// Which machines can take part in a session.
//
// Kafila runs models with MLX, which computes on Apple silicon through Metal
// and on NVIDIA graphics cards through CUDA, and on nothing else. A machine
// outside that is told so before it hosts or joins anything, in words its
// owner can act on, rather than failing half way through loading a model with
// an error from inside a runtime.

// minWorkingSet is the least graphics memory worth offering a session: less
// holds too little of any model to be worth the network it costs the ring.
const minWorkingSet = 2 << 30

// minMacOS is the oldest macOS the Metal runtime Kafila ships is built for.
const minMacOS = 14

// machineFacts is what is found out about a machine before judging it.
type machineFacts struct {
	goos, goarch string
	macOS        int   // major version, on a Mac
	loadErr      error // MLX did not load
	gpu          bool  // MLX found a GPU
	smokeErr     error // the GPU could not compute
	workingSet   int64
	nvidia       bool // an NVIDIA driver is installed
	device       string
}

// diagnosePlatform is what can be said of a machine before its GPU is looked
// at: whether it is a Mac MLX runs on at all.
func diagnosePlatform(goos, goarch string, macOS int) (control.Problem, string) {
	if goos != "darwin" {
		return "", ""
	}
	switch {
	case goarch != "arm64":
		return control.ProblemIntelMac, "Kafila needs a Mac with Apple silicon (M1 or newer). This Mac has an Intel processor."
	case macOS > 0 && macOS < minMacOS:
		return control.ProblemOldMacOS, fmt.Sprintf("Kafila needs macOS %d or newer. Update macOS in System Settings, then try again.", minMacOS)
	}
	return "", ""
}

// diagnose is whether a machine can take part, and if not, why, once
// everything about it has been found out.
func diagnose(f machineFacts) (control.Problem, string) {
	if problem, reason := diagnosePlatform(f.goos, f.goarch, f.macOS); problem != "" {
		return problem, reason
	}
	if f.goos == "darwin" && f.loadErr != nil {
		return control.ProblemRuntime, "Part of Kafila did not load. Reinstalling Kafila should fix this."
	}

	// Elsewhere Kafila's runtime is CUDA's, and without NVIDIA's driver it
	// does not load at all: that is a machine without the graphics card, not
	// a broken install.
	if f.loadErr != nil || !f.gpu {
		if f.nvidia {
			return control.ProblemGPUFailed, "This computer's NVIDIA graphics card is not working with Kafila. Updating the NVIDIA driver usually fixes this."
		}
		return control.ProblemNoGPU, "Kafila needs a Mac with Apple silicon or a computer with an NVIDIA graphics card. This computer has neither."
	}
	if f.smokeErr != nil {
		chip := "graphics chip"
		if f.device != "" {
			chip = f.device
		}
		return control.ProblemGPUFailed, fmt.Sprintf("This computer's %s could not run a test calculation. It may be too old for Kafila, or its driver may need updating.", chip)
	}
	if f.workingSet < minWorkingSet {
		return control.ProblemLowMemory, fmt.Sprintf("This computer's graphics chip has %.1f GB of memory Kafila can use, and needs at least %d GB.",
			float64(f.workingSet)/(1<<30), minWorkingSet>>30)
	}
	return "", ""
}

// describeMachine is this machine as a session would see it, found out
// without measuring anything beyond one small calculation, so that it answers
// in a moment.
func describeMachine(name string) control.Machine {
	f := machineFacts{goos: runtime.GOOS, goarch: runtime.GOARCH, nvidia: nvidiaPresent()}
	if f.goos == "darwin" {
		f.macOS = mlx.MacOSMajor()
	}
	m := control.Machine{Name: name}

	// On a Mac without Apple silicon or too old, MLX is not even tried: the
	// answer does not depend on it, and loading it there can crash rather
	// than fail.
	if problem, reason := diagnosePlatform(f.goos, f.goarch, f.macOS); problem != "" {
		m.Problem, m.Reason = problem, reason
		return m
	}

	done := make(chan struct{})
	go func() {
		// MLX's streams are thread-local; see capability.
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		defer close(done)
		defer mlx.BindThread()

		if f.loadErr = mlx.CheckInit(); f.loadErr != nil {
			return
		}
		mlx.BindThread()
		f.gpu = mlx.GPUIsAvailable()
		if !f.gpu {
			return
		}
		mlx.SetDefaultDeviceGPU()
		m.Device, m.Backend = mlx.DeviceName(), mlx.Backend()
		f.device = m.Device
		if ws, err := mlx.UsableMemory(); err == nil {
			f.workingSet = int64(ws)
		}
		f.smokeErr = mlx.SmokeTest()
		mlx.Sweep()
	}()
	<-done

	m.GPU, m.WorkingSetBytes = f.gpu, f.workingSet
	m.Problem, m.Reason = diagnose(f)
	m.CanHold = m.Problem == ""
	for _, err := range []error{f.loadErr, f.smokeErr} {
		if err != nil {
			m.Detail = err.Error()
		}
	}
	return m
}

// canHold refuses a machine that cannot hold part of a model, before it asks
// anybody else to plan around it. The capability was measured, so the device
// has already computed; what is left to judge is whether it has a GPU and
// enough of one.
func canHold(c session.Capability) error {
	if problem, reason := judgeCapability(c); problem != "" {
		return coded(control.ErrMLXUnavailable, fmt.Errorf("%s", reason))
	}
	return nil
}

// judgeCapability is diagnose, from what a machine reported of itself: how a
// host judges a machine that has joined, which it cannot inspect.
func judgeCapability(c session.Capability) (control.Problem, string) {
	return diagnose(machineFacts{
		goos: "", gpu: c.GPU, workingSet: c.WorkingSet, device: c.Device,
	})
}

// nvidiaPresent reports whether NVIDIA's driver is installed, which tells a
// machine without a usable GPU apart from one whose GPU is failing.
func nvidiaPresent() bool {
	var paths []string
	switch runtime.GOOS {
	case "linux":
		paths = []string{"/proc/driver/nvidia/version"}
	case "windows":
		root := os.Getenv("SystemRoot")
		if root == "" {
			root = `C:\Windows`
		}
		paths = []string{filepath.Join(root, "System32", "nvml.dll"), filepath.Join(root, "System32", "nvidia-smi.exe")}
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err == nil {
			return true
		}
	}
	return false
}

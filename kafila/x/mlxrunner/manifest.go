package mlxrunner

import (
	"bufio"
	"context"
	"flag"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"time"

	"github.com/ollama/ollama/version"
	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// runManifest is what this process was started as, taken once its flags are
// parsed (manifestFrom) and completed for each record with what the plan and
// the device add (recordedRun).
var runManifest session.Manifest

// manifestFrom is this process's command, every session flag's effective
// value, the environment that changes its behaviour, its build and its host.
func manifestFrom(fs *flag.FlagSet) session.Manifest {
	flags := map[string]string{}
	fs.VisitAll(func(f *flag.Flag) { flags[f.Name] = f.Value.String() })
	return session.Manifest{
		Command: os.Args,
		Flags:   flags,
		Env:     session.Environment(os.Environ()),
		Build:   buildOf(),
		Host:    hostFacts(),
	}
}

// buildOf is this binary's build, with the version it was stamped with.
func buildOf() session.Build {
	b := session.BuildOf()
	b.Version = version.Version
	return b
}

// recordedRun is the manifest as a record carries it: with the MLX library
// and device this node ran on, and how activations crossed the ring under plan.
func recordedRun(plan session.Plan, cap session.Capability) *session.Manifest {
	m := runManifest
	m.Host.MLX = mlx.Version()
	m.Host.Device, m.Host.Backend = cap.Device, cap.Backend
	m.Encoding = compressionFor(plan)
	m.Checkpoint = &session.Checkpoint{Name: plan.Model}
	if entry, ok := catalogue.ByName(plan.Model); ok {
		m.Checkpoint.Repo, m.Checkpoint.Revision, m.Checkpoint.DType = entry.Repo, entry.Revision, entry.DType
		m.Checkpoint.Quantization = entry.Quantization
	}
	return &m
}

// hostFacts is the operating system, kernel, and NVIDIA driver and CUDA
// runtime where there are any. Each is best-effort: a fact a machine will not
// give is left empty, never fatal.
func hostFacts() session.Host {
	h := session.Host{OS: runtime.GOOS, Arch: runtime.GOARCH}
	h.Kernel = output("uname", "-r")
	switch runtime.GOOS {
	case "darwin":
		if v := output("sw_vers", "-productVersion"); v != "" {
			h.OSVersion = "macOS " + v
		}
	case "linux":
		h.OSVersion = osRelease()
	}
	h.Driver = firstLine(output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"))
	h.CUDA = mlx.CUDARuntime()
	return h
}

// output is a command's trimmed output, or "" if it is not there or fails.
func output(name string, args ...string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func firstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")
	return strings.TrimSpace(line)
}

// osRelease is the distribution's own name for itself.
func osRelease() string {
	f, err := os.Open("/etc/os-release")
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if v, ok := strings.CutPrefix(sc.Text(), "PRETTY_NAME="); ok {
			return strings.Trim(v, `"`)
		}
	}
	return ""
}

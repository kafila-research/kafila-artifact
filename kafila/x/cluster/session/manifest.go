package session

import (
	"runtime"
	"runtime/debug"
	"sort"
	"strings"
)

// What a run was, written beside what it did.
//
// A record says how a session formed and the trace what it served. Neither
// said what produced them: which build, which flags, what the environment set,
// what each machine's runtime was. Two sessions whose numbers disagree could
// not be told apart from those alone, and a figure in a paper could not be
// traced to the run behind it. The manifest is that account, one per node,
// taken when the node starts and completed when it learns its plan.

// Manifest is what one node ran as.
type Manifest struct {
	// Command is the process's arguments, and Flags every session flag's
	// effective value, defaults included, so a run says what it was told and
	// what it assumed.
	Command []string          `json:"command"`
	Flags   map[string]string `json:"flags"`

	// Env is every variable that changes how a node behaves: KAFILA_*,
	// OLLAMA_*, MLX_* and CUDA_*, with anything named like a credential left
	// out.
	Env map[string]string `json:"env,omitempty"`

	Build Build `json:"build"`
	Host  Host  `json:"host"`

	// Checkpoint is the model weights the session served, as fetched.
	Checkpoint *Checkpoint `json:"checkpoint,omitempty"`

	// Encoding is how activations crossed the ring's links during prompts:
	// "q8" for eight-bit, or "" for the model's own precision.
	Encoding string `json:"activation_encoding"`
}

// Checkpoint names model weights exactly: the repository, the commit fetched
// ("" where the catalogue pins none and the main branch was taken) and the
// precision the weights are stored in.
type Checkpoint struct {
	Name     string `json:"name"`
	Repo     string `json:"repo,omitempty"`
	Revision string `json:"revision,omitempty"`
	DType    string `json:"dtype,omitempty"`

	// Quantization is how the weights are quantized, where they are.
	Quantization string `json:"quantization,omitempty"`
}

// Build is the binary a node ran.
type Build struct {
	// Version is what the build was stamped with (-ldflags -X
	// .../version.Version=...), which an experiment's build sets to the
	// commit it built; Revision is the commit the toolchain itself recorded,
	// where it did.
	Version   string `json:"version,omitempty"`
	Revision  string `json:"revision,omitempty"`
	Modified  bool   `json:"modified,omitempty"`
	Time      string `json:"time,omitempty"`
	GoVersion string `json:"go_version"`
}

// Host is the machine and runtime a node ran on.
type Host struct {
	OS        string `json:"os"`
	Arch      string `json:"arch"`
	OSVersion string `json:"os_version,omitempty"`
	Kernel    string `json:"kernel,omitempty"`

	MLX     string `json:"mlx,omitempty"`
	Device  string `json:"device,omitempty"`
	Backend string `json:"backend,omitempty"`

	// CUDA is the runtime MLX loaded beside it and Driver the NVIDIA driver,
	// on machines that have them.
	CUDA   string `json:"cuda,omitempty"`
	Driver string `json:"driver,omitempty"`
}

// BuildOf is this binary as the toolchain recorded it.
func BuildOf() Build {
	b := Build{GoVersion: runtime.Version()}
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return b
	}
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			b.Revision = s.Value
		case "vcs.modified":
			b.Modified = s.Value == "true"
		case "vcs.time":
			b.Time = s.Value
		}
	}
	return b
}

// Environment is the variables that change how a node behaves, from env (in
// os.Environ's form), without any whose name suggests a credential.
func Environment(env []string) map[string]string {
	out := map[string]string{}
	for _, kv := range env {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || !behavioural(k) || credential(k) {
			continue
		}
		out[k] = v
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func behavioural(name string) bool {
	for _, p := range []string{"KAFILA_", "OLLAMA_", "MLX_", "CUDA_"} {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return name == "LD_LIBRARY_PATH"
}

func credential(name string) bool {
	upper := strings.ToUpper(name)
	for _, w := range []string{"KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH"} {
		if strings.Contains(upper, w) {
			return true
		}
	}
	return false
}

// SortedFlags is a manifest's flags as name=value, in name order, for a log.
func (m Manifest) SortedFlags() []string {
	out := make([]string, 0, len(m.Flags))
	for k, v := range m.Flags {
		out = append(out, k+"="+v)
	}
	sort.Strings(out)
	return out
}

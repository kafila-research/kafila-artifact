package ml

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func envValue(env []string, key string) (string, bool) {
	return lookupEnv(env, key)
}

func TestRunnerEnvPointsAtTheRuntime(t *testing.T) {
	lib := t.TempDir()
	cuda := filepath.Join(lib, "mlx_cuda_v13")
	if err := os.MkdirAll(filepath.Join(cuda, "include"), 0o755); err != nil {
		t.Fatal(err)
	}

	in := []string{"HOME=/home/k", "CUDA_PATH=/usr/local/cuda", "LD_LIBRARY_PATH=/opt/lib"}
	env := RunnerEnv(in, lib)

	if got, _ := envValue(env, "CUDA_PATH"); got != cuda {
		t.Errorf("CUDA_PATH = %q, want the bundled headers at %q", got, cuda)
	}
	if got, _ := envValue(env, "CUDA_HOME"); got != cuda {
		t.Errorf("CUDA_HOME = %q, want %q", got, cuda)
	}
	if in[1] != "CUDA_PATH=/usr/local/cuda" {
		t.Error("RunnerEnv changed the environment it was given")
	}

	if runtime.GOOS == "linux" {
		got, _ := envValue(env, "LD_LIBRARY_PATH")
		want := strings.Join([]string{lib, cuda, "/opt/lib"}, string(filepath.ListSeparator))
		if got != want {
			t.Errorf("LD_LIBRARY_PATH = %q, want %q", got, want)
		}
	}
}

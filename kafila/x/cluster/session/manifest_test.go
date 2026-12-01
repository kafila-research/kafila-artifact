package session

import (
	"runtime"
	"testing"
)

// The environment a run records is what changes a node's behaviour, and never
// anything named like a credential, which would put a secret in every record.
func TestTheEnvironmentRecordedKeepsNoCredentials(t *testing.T) {
	got := Environment([]string{
		"KAFILA_RING_COMPRESS=off",
		"OLLAMA_MLX_PREFILL_CHUNK=512",
		"MLX_CUDA_USE_CUDNN_SDPA=0",
		"LD_LIBRARY_PATH=/opt/lib",
		"OLLAMA_API_KEY=secret",
		"KAFILA_AUTH_TOKEN=secret",
		"HOME=/home/me",
		"GPUAI_API_KEY=secret",
	})
	for _, want := range []string{"KAFILA_RING_COMPRESS", "OLLAMA_MLX_PREFILL_CHUNK", "MLX_CUDA_USE_CUDNN_SDPA", "LD_LIBRARY_PATH"} {
		if _, ok := got[want]; !ok {
			t.Errorf("%s is not recorded", want)
		}
	}
	for _, never := range []string{"OLLAMA_API_KEY", "KAFILA_AUTH_TOKEN", "HOME", "GPUAI_API_KEY"} {
		if _, ok := got[never]; ok {
			t.Errorf("%s is recorded", never)
		}
	}
}

// A build says which toolchain made it, whatever else the toolchain recorded.
func TestABuildSaysItsToolchain(t *testing.T) {
	if got := BuildOf().GoVersion; got != runtime.Version() {
		t.Errorf("go version %q, want %q", got, runtime.Version())
	}
}

//go:build windows || darwin || linux

package server

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/store"
)

func testLayout(t *testing.T) paths.Layout {
	t.Helper()
	dir := t.TempDir()
	return paths.Layout{Data: dir, Logs: filepath.Join(dir, "logs")}
}

func TestNew(t *testing.T) {
	layout := testLayout(t)
	st := &store.Store{DBPath: layout.DB()}
	defer st.Close()
	s := New(st, layout)

	if s.bin == "" {
		t.Error("expected non-empty bin path")
	}
}

// The server listens on the app's own address and keeps models in the
// app's own directory, whatever the environment says, so it never takes an
// Ollama installation's port or models.
func TestServerCmdKeepsToItsOwnPortAndModels(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "0.0.0.0:11434")
	t.Setenv("OLLAMA_ORIGINS", "*")
	t.Setenv("OLLAMA_MODELS", "/somebody/elses/models")
	chosen := t.TempDir()

	tests := []struct {
		name       string
		settings   store.Settings
		wantModels func(paths.Layout) string
	}{
		{
			name:       "default models directory",
			wantModels: func(l paths.Layout) string { return l.Models() },
		},
		{
			name:       "chosen models directory",
			settings:   store.Settings{Models: chosen},
			wantModels: func(paths.Layout) string { return chosen },
		},
		{
			name:       "chosen directory that is gone",
			settings:   store.Settings{Models: "/nonexistent/external/drive/models"},
			wantModels: func(l paths.Layout) string { return l.Models() },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			layout := testLayout(t)
			st := &store.Store{DBPath: layout.DB()}
			defer st.Close()
			if err := st.SetSettings(tt.settings); err != nil {
				t.Fatal(err)
			}

			cmd, err := (&Server{store: st, layout: layout}).cmd(t.Context())
			if err != nil {
				t.Fatalf("cmd() error = %v", err)
			}

			for _, want := range []string{"OLLAMA_HOST=" + Addr, "OLLAMA_MODELS=" + tt.wantModels(layout)} {
				if !slices.Contains(cmd.Env, want) {
					t.Errorf("environment lacks %s: %v", want, cmd.Env)
				}
			}
			for _, env := range cmd.Env {
				if strings.HasPrefix(env, "OLLAMA_ORIGINS=") {
					t.Errorf("environment kept %s", env)
				}
			}
			if _, err := os.Stat(tt.wantModels(layout)); err != nil {
				t.Errorf("models directory was not created: %v", err)
			}
			if cmd.Cancel == nil {
				t.Error("expected non-nil cancel function")
			}
		})
	}
}

func TestServerCmdAlwaysDisablesCloud(t *testing.T) {
	for _, envValue := range []string{"", "0", "false"} {
		t.Run("OLLAMA_NO_CLOUD="+envValue, func(t *testing.T) {
			t.Setenv("OLLAMA_NO_CLOUD", envValue)

			layout := testLayout(t)
			st := &store.Store{DBPath: layout.DB()}
			defer st.Close()

			s := &Server{store: st, layout: layout}
			cmd, err := s.cmd(t.Context())
			if err != nil {
				t.Fatalf("s.cmd() error = %v", err)
			}

			if !slices.Contains(cmd.Env, "OLLAMA_NO_CLOUD=1") {
				t.Errorf("server environment lacks OLLAMA_NO_CLOUD=1: %v", cmd.Env)
			}
			if slices.Contains(cmd.Env, "OLLAMA_NO_CLOUD="+envValue) && envValue != "1" {
				t.Errorf("server environment kept OLLAMA_NO_CLOUD=%s", envValue)
			}
		})
	}
}

func TestServeArgs(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want bool
	}{
		{name: "kafila serve", args: []string{"kafila", "serve"}, want: true},
		{name: "bundled path", args: []string{"/Applications/Kafila.app/Contents/Resources/kafila", "serve"}, want: true},
		{name: "Windows executable", args: []string{`C:\Programs\Kafila\kafila.exe`, "serve"}, want: true},
		{name: "serve after other flags", args: []string{"./kafila", "--verbose", "serve"}, want: true},
		{name: "start alias", args: []string{"kafila", "start"}, want: true},
		{name: "a user's Ollama server", args: []string{"ollama", "serve"}, want: false},
		{name: "another kafila command", args: []string{"kafila", "run", "serve"}, want: false},
		{name: "different executable", args: []string{"go", "run", "serve"}, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := serveArgs(tt.args); got != tt.want {
				t.Fatalf("serveArgs(%v) = %v, want %v", tt.args, got, tt.want)
			}
		})
	}
}

// A pid file left by a crashed app may name a pid the system has given to
// some other program since; cleanup must not stop it.
func TestCleanupLeavesARecycledPidAlone(t *testing.T) {
	layout := testLayout(t)
	if err := os.MkdirAll(layout.Data, 0o755); err != nil {
		t.Fatal(err)
	}
	// This test's own process stands in for the unrelated program.
	if err := os.WriteFile(layout.ServerPID(), []byte(strconv.Itoa(os.Getpid())), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := (&Server{layout: layout}).cleanup(); err != nil {
		t.Fatalf("cleanup() error = %v", err)
	}
	if _, err := os.Stat(layout.ServerPID()); !os.IsNotExist(err) {
		t.Errorf("pid file still present: %v", err)
	}
}

func TestGetInferenceInfo(t *testing.T) {
	tests := []struct {
		name             string
		log              string
		expComputes      []InferenceCompute
		expDefaultCtxLen int
	}{
		{
			name: "metal",
			log: `time=2025-06-30T09:23:07.374-07:00 level=DEBUG source=sched.go:108 msg="starting llm scheduler"
time=2025-06-30T09:23:07.416-07:00 level=INFO source=types.go:130 msg="inference compute" id=0 library=metal variant="" compute="" driver=0.0 name="" total="96.0 GiB" available="96.0 GiB"
time=2025-06-30T09:23:07.417-07:00 level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="96.0 GiB" default_num_ctx=262144
time=2025-06-30T09:25:56.197-07:00 level=DEBUG source=ggml.go:155 msg="key not found" key=general.alignment default=32
`,
			expComputes: []InferenceCompute{{
				Library: "metal",
				Driver:  "0.0",
				VRAM:    "96.0 GiB",
			}},
			expDefaultCtxLen: 262144,
		},
		{
			name: "cpu",
			log: `time=2025-07-01T17:59:51.470Z level=INFO source=gpu.go:377 msg="no compatible GPUs were discovered"
time=2025-07-01T17:59:51.470Z level=INFO source=types.go:130 msg="inference compute" id=0 library=cpu variant="" compute="" driver=0.0 name="" total="31.3 GiB" available="30.4 GiB"
time=2025-07-01T17:59:51.471Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="31.3 GiB" default_num_ctx=32768
[GIN] 2025/07/01 - 18:00:09 | 200 |      50.263µs | 100.126.204.152 | HEAD     "/"
`,
			expComputes: []InferenceCompute{{
				Library: "cpu",
				Driver:  "0.0",
				VRAM:    "31.3 GiB",
			}},
			expDefaultCtxLen: 32768,
		},
		{
			name: "cuda1",
			log: `time=2025-07-01T19:33:43.162Z level=DEBUG source=amd_linux.go:419 msg="amdgpu driver not detected /sys/module/amdgpu"
releasing cuda driver library
time=2025-07-01T19:33:43.162Z level=INFO source=types.go:130 msg="inference compute" id=GPU-452cac9f-6960-839c-4fb3-0cec83699196 library=cuda variant=v12 compute=6.1 driver=12.7 name="NVIDIA GeForce GT 1030" total="3.9 GiB" available="3.9 GiB"
time=2025-07-01T19:33:43.163Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="3.9 GiB" default_num_ctx=4096
[GIN] 2025/07/01 - 18:00:09 | 200 |      50.263µs | 100.126.204.152 | HEAD     "/"
`,
			expComputes: []InferenceCompute{{
				Library: "cuda",
				Variant: "v12",
				Compute: "6.1",
				Driver:  "12.7",
				Name:    "NVIDIA GeForce GT 1030",
				VRAM:    "3.9 GiB",
			}},
			expDefaultCtxLen: 4096,
		},
		{
			name: "frank",
			log: `time=2025-07-01T19:36:13.315Z level=INFO source=amd_linux.go:386 msg="amdgpu is supported" gpu=GPU-9abb57639fa80c50 gpu_type=gfx1030
		releasing cuda driver library
		time=2025-07-01T19:36:13.315Z level=INFO source=types.go:130 msg="inference compute" id=GPU-d6de3398-9932-6902-11ec-fee8e424c8a2 library=cuda variant=v12 compute=7.5 driver=12.8 name="NVIDIA GeForce RTX 2080 Ti" total="10.6 GiB" available="10.4 GiB"
		time=2025-07-01T19:36:13.315Z level=INFO source=types.go:130 msg="inference compute" id=GPU-9abb57639fa80c50 library=rocm variant="" compute=gfx1030 driver=6.3 name=1002:73bf total="16.0 GiB" available="1.3 GiB"
		time=2025-07-01T19:36:13.316Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="26.6 GiB" default_num_ctx=32768
		[GIN] 2025/07/01 - 18:00:09 | 200 |      50.263µs | 100.126.204.152 | HEAD     "/"
		`,
			expComputes: []InferenceCompute{
				{
					Library: "cuda",
					Variant: "v12",
					Compute: "7.5",
					Driver:  "12.8",
					Name:    "NVIDIA GeForce RTX 2080 Ti",
					VRAM:    "10.6 GiB",
				},
				{
					Library: "rocm",
					Compute: "gfx1030",
					Driver:  "6.3",
					Name:    "1002:73bf",
					VRAM:    "16.0 GiB",
				},
			},
			expDefaultCtxLen: 32768,
		},
		{
			name: "missing_default_context",
			log: `time=2025-06-30T09:23:07.374-07:00 level=DEBUG source=sched.go:108 msg="starting llm scheduler"
time=2025-06-30T09:23:07.416-07:00 level=INFO source=types.go:130 msg="inference compute" id=0 library=metal variant="" compute="" driver=0.0 name="" total="96.0 GiB" available="96.0 GiB"
time=2025-06-30T09:25:56.197-07:00 level=DEBUG source=ggml.go:155 msg="key not found" key=general.alignment default=32
`,
			expComputes: []InferenceCompute{{
				Library: "metal",
				Driver:  "0.0",
				VRAM:    "96.0 GiB",
			}},
			expDefaultCtxLen: 0, // No default context line, should return 0
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tmpDir := t.TempDir()
			serverLogPath := filepath.Join(tmpDir, "server.log")
			err := os.WriteFile(serverLogPath, []byte(tt.log), 0o644)
			if err != nil {
				t.Fatalf("failed to write log file %s: %s", serverLogPath, err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
			defer cancel()
			info, err := inferenceInfo(ctx, serverLogPath)
			if err != nil {
				t.Fatalf("failed to get inference info: %v", err)
			}
			if !reflect.DeepEqual(info.Computes, tt.expComputes) {
				t.Fatalf("computes mismatch\ngot:\n%#v\nwant:\n%#v", info.Computes, tt.expComputes)
			}
			if info.DefaultContextLength != tt.expDefaultCtxLen {
				t.Fatalf("default context length mismatch: got %d, want %d", info.DefaultContextLength, tt.expDefaultCtxLen)
			}
		})
	}
}

func TestGetInferenceInfoTimeout(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	tmpDir := t.TempDir()
	serverLogPath := filepath.Join(tmpDir, "server.log")
	err := os.WriteFile(serverLogPath, []byte("foo\nbar\nbaz\n"), 0o644)
	if err != nil {
		t.Fatalf("failed to write log file %s: %s", serverLogPath, err)
	}
	_, err = inferenceInfo(ctx, serverLogPath)
	if err == nil {
		t.Fatal("expected timeout")
	}
	if !strings.Contains(err.Error(), "timeout") {
		t.Fatalf("unexpected error: %s", err)
	}
}

// The model server can always chat with sessions, whatever other experiments
// were asked for.
func TestServerCmdEnablesRemoteRunners(t *testing.T) {
	for _, set := range []string{"", "client2", "client2,remote-runner"} {
		t.Setenv("OLLAMA_EXPERIMENT", set)
		layout := testLayout(t)
		st := &store.Store{DBPath: layout.DB()}
		s := &Server{store: st, layout: layout}
		cmd, err := s.cmd(t.Context())
		st.Close()
		if err != nil {
			t.Fatal(err)
		}
		var got string
		for _, e := range cmd.Env {
			if v, ok := strings.CutPrefix(e, "OLLAMA_EXPERIMENT="); ok {
				got = v
			}
		}
		if n := strings.Count(","+got+",", ",remote-runner,"); n != 1 {
			t.Errorf("OLLAMA_EXPERIMENT=%q became %q", set, got)
		}
		if set == "client2" && !strings.Contains(got, "client2") {
			t.Errorf("the experiment asked for was dropped: %q", got)
		}
	}
}

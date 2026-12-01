package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/mlxrunner"
)

// sessionHead answers as a Kafila session's head does, and keeps the prompts
// it was sent.
type sessionHead struct {
	*httptest.Server
	mu      sync.Mutex
	prompts []string
	reply   []string
}

func newSessionHead(t *testing.T, reply ...string) *sessionHead {
	t.Helper()
	h := &sessionHead{reply: reply}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"ContextLength": 8192})
	})
	complete := func(w http.ResponseWriter, r *http.Request) {
		var req mlxrunner.CompletionRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		h.mu.Lock()
		h.prompts = append(h.prompts, req.Prompt)
		h.mu.Unlock()
		enc := json.NewEncoder(w)
		for _, piece := range h.reply {
			_ = enc.Encode(mlxrunner.CompletionResponse{Content: piece})
		}
		_ = enc.Encode(mlxrunner.CompletionResponse{Done: true, EvalCount: len(h.reply)})
	}
	mux.HandleFunc("POST /completion", complete)
	mux.HandleFunc("POST /v1/completions", complete)
	mux.HandleFunc("POST /v1/tokenize", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode([]int{1, 2, 3})
	})
	h.Server = httptest.NewServer(mux)
	t.Cleanup(h.Close)
	return h
}

func (h *sessionHead) lastPrompt() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.prompts) == 0 {
		return ""
	}
	return h.prompts[len(h.prompts)-1]
}

// remoteRunnerServer is the model server as the desktop app runs it, with
// the remote runner experiment on and a real scheduler.
func remoteRunnerServer(t *testing.T) http.Handler {
	t.Helper()
	t.Setenv("OLLAMA_EXPERIMENT", "remote-runner")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	gin.SetMode(gin.TestMode)
	remoteRunners = &remoteRunnerRegistry{byName: map[string]remoteRunner{}}

	sched := InitScheduler(t.Context())
	sched.getGpuFn = getGpuFn
	sched.getSystemInfoFn = getSystemInfoFn
	go sched.Run(t.Context())
	// With the caches the server runs with, which read what is on disk and
	// would never find a remote runner there.
	s := &Server{sched: sched, modelCaches: newModelCaches()}
	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	return router
}

func call(t *testing.T, h http.Handler, method, path string, body any) *httptest.ResponseRecorder {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(method, path, bytes.NewReader(b)))
	return w
}

const sessionModel = "kafila/qwen3-8b:s-ab3k7xq2"

func register(t *testing.T, h http.Handler, base string) {
	t.Helper()
	w := call(t, h, http.MethodPost, "/api/experimental/remote-runner",
		RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: base})
	if w.Code != http.StatusOK {
		t.Fatalf("register: %d %s", w.Code, w.Body)
	}
}

func chat(t *testing.T, h http.Handler, think *api.ThinkValue) api.ChatResponse {
	t.Helper()
	stream := false
	w := call(t, h, http.MethodPost, "/api/chat", api.ChatRequest{
		Model:    sessionModel,
		Messages: []api.Message{{Role: "user", Content: "Name a river."}},
		Stream:   &stream,
		Think:    think,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("chat: %d %s", w.Code, w.Body)
	}
	var resp api.ChatResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	return resp
}

// A session registered under a name is a model like any other: it can be
// shown, and chatted with, and its thinking comes back apart from its answer.
func TestASessionIsChattedWithLikeAModel(t *testing.T) {
	h := remoteRunnerServer(t)
	head := newSessionHead(t, "<think>", "Rivers of Pakistan.", "</think>", "The Indus.")
	register(t, h, head.URL)

	w := call(t, h, http.MethodPost, "/api/show", api.ShowRequest{Model: sessionModel})
	if w.Code != http.StatusOK {
		t.Fatalf("show: %d %s", w.Code, w.Body)
	}
	var show api.ShowResponse
	if err := json.Unmarshal(w.Body.Bytes(), &show); err != nil {
		t.Fatal(err)
	}
	for _, want := range []model.Capability{model.CapabilityCompletion, model.CapabilityThinking} {
		if !slices.Contains(show.Capabilities, want) {
			t.Errorf("capabilities %v lack %s", show.Capabilities, want)
		}
	}

	resp := chat(t, h, nil)
	if resp.Message.Content != "The Indus." || resp.Message.Thinking != "Rivers of Pakistan." {
		t.Fatalf("content %q thinking %q", resp.Message.Content, resp.Message.Thinking)
	}
	if p := head.lastPrompt(); !strings.HasSuffix(p, "<|im_start|>user\nName a river.<|im_end|>\n<|im_start|>assistant\n") {
		t.Fatalf("the head was sent %q", p)
	}

	chat(t, h, &api.ThinkValue{Value: false})
	if p := head.lastPrompt(); !strings.HasSuffix(p, "<think>\n\n</think>\n\n") {
		t.Fatalf("with thinking off the head was sent %q", p)
	}
}

// A session that moves is followed, and one that has gone is gone.
func TestASessionThatMovesIsFollowed(t *testing.T) {
	h := remoteRunnerServer(t)
	first := newSessionHead(t, "first")
	register(t, h, first.URL)
	if got := chat(t, h, &api.ThinkValue{Value: false}).Message.Content; got != "first" {
		t.Fatalf("got %q", got)
	}

	second := newSessionHead(t, "second")
	register(t, h, second.URL)
	if got := chat(t, h, &api.ThinkValue{Value: false}).Message.Content; got != "second" {
		t.Fatalf("after moving, got %q from the old address", got)
	}

	w := call(t, h, http.MethodDelete, "/api/experimental/remote-runner", RemoteRunnerRequest{Name: sessionModel})
	if w.Code != http.StatusOK {
		t.Fatalf("delete: %d %s", w.Code, w.Body)
	}
	stream := false
	w = call(t, h, http.MethodPost, "/api/chat", api.ChatRequest{
		Model: sessionModel, Messages: []api.Message{{Role: "user", Content: "hi"}}, Stream: &stream,
	})
	if w.Code != http.StatusNotFound {
		t.Fatalf("a session that was removed answered %d", w.Code)
	}
}

// Only a runner on this machine, under a kafila name, running a catalogue
// model, can be registered.
func TestOnlyALocalSessionCanBeRegistered(t *testing.T) {
	h := remoteRunnerServer(t)
	for _, tt := range []struct {
		why string
		req RemoteRunnerRequest
	}{
		{"another machine", RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: "http://10.0.0.7:9300"}},
		{"a name that resolves somewhere", RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: "http://localhost:9300"}},
		{"no port", RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: "http://127.0.0.1"}},
		{"not http", RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: "file:///etc/passwd"}},
		{"a name outside kafila", RemoteRunnerRequest{Name: "qwen3-8b:latest", Model: "qwen3-8b", Base: "http://127.0.0.1:9300"}},
		{"a model the catalogue lacks", RemoteRunnerRequest{Name: sessionModel, Model: "gpt-5", Base: "http://127.0.0.1:9300"}},
	} {
		if w := call(t, h, http.MethodPost, "/api/experimental/remote-runner", tt.req); w.Code != http.StatusBadRequest {
			t.Errorf("%s: registered with %d", tt.why, w.Code)
		}
	}
	if w := call(t, h, http.MethodPost, "/api/experimental/remote-runner",
		RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: "http://[::1]:9300"}); w.Code != http.StatusOK {
		t.Errorf("IPv6 loopback refused: %d %s", w.Code, w.Body)
	}
}

func TestRemoteRunnersNeedTheExperiment(t *testing.T) {
	t.Setenv("OLLAMA_EXPERIMENT", "")
	gin.SetMode(gin.TestMode)
	s := &Server{}
	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	w := call(t, router, http.MethodPost, "/api/experimental/remote-runner",
		RemoteRunnerRequest{Name: sessionModel, Model: "qwen3-8b", Base: "http://127.0.0.1:9300"})
	if w.Code != http.StatusNotFound {
		t.Fatalf("registered without the experiment: %d", w.Code)
	}
}

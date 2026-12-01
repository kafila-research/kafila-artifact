package mlxrunner

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// fakeHead answers as a session's head does.
func fakeHead(t *testing.T) (*httptest.Server, *[]string) {
	t.Helper()
	var prompts []string
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(statusResponse{ContextLength: 8192, Memory: 7 << 30})
	})
	mux.HandleFunc("POST /v1/completions", func(w http.ResponseWriter, r *http.Request) {
		var req CompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		prompts = append(prompts, req.Prompt)
		enc := json.NewEncoder(w)
		_ = enc.Encode(CompletionResponse{Content: "The "})
		_ = enc.Encode(CompletionResponse{Content: "Indus."})
		_ = enc.Encode(CompletionResponse{Done: true, EvalCount: 2})
	})
	// The head's runner forwards the old path to the new one, as a runner
	// subprocess does.
	mux.Handle("/completion", http.RedirectHandler("/v1/completions", http.StatusPermanentRedirect))
	mux.HandleFunc("POST /v1/tokenize", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.NewEncoder(w).Encode(make([]int, len(strings.Fields(string(b)))))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, &prompts
}

func TestExternalClientTalksToTheHead(t *testing.T) {
	head, prompts := fakeHead(t)
	c := NewExternalClient("kafila/qwen3-8b:s-ab3k7xq2", head.URL+"/", 4096)
	ctx := context.Background()

	if _, err := c.Load(ctx, ml.SystemInfo{}, nil, true); err != nil {
		t.Fatal(err)
	}
	if err := c.WaitUntilRunning(ctx); err != nil {
		t.Fatal(err)
	}
	if got := c.ContextLength(); got != 4096 {
		t.Errorf("context length = %d, want the smaller of the head's and the one asked for", got)
	}

	var out strings.Builder
	var done bool
	err := c.Completion(ctx, llm.CompletionRequest{Prompt: "Name a river."}, func(r llm.CompletionResponse) {
		out.WriteString(r.Content)
		done = done || r.Done
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.String() != "The Indus." || !done || len(*prompts) != 1 || (*prompts)[0] != "Name a river." {
		t.Fatalf("got %q done=%v, head saw %q", out.String(), done, *prompts)
	}

	tokens, err := c.Tokenize(ctx, "three short words")
	if err != nil || len(tokens) != 3 {
		t.Fatalf("tokenize = %v, %v", tokens, err)
	}

	// The model's memory is the session's, and the runner is not the server's
	// to stop.
	if total, vram := c.MemorySize(); total != 0 || vram != 0 {
		t.Errorf("memory = %d/%d, want none counted against this machine", total, vram)
	}
	if c.Pid() != -1 || c.HasExited() {
		t.Errorf("pid %d, exited %v", c.Pid(), c.HasExited())
	}
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	if err := c.Ping(ctx); err != nil {
		t.Fatalf("the head stopped answering after Close: %v", err)
	}
}

func TestExternalClientSaysWhenTheHeadIsNotAnswering(t *testing.T) {
	head, _ := fakeHead(t)
	base := head.URL
	head.Close()

	c := NewExternalClient("kafila/qwen3-8b:s-ab3k7xq2", base, 0)
	_, err := c.Load(context.Background(), ml.SystemInfo{}, nil, true)
	if err == nil || !strings.Contains(err.Error(), "not answering") {
		t.Fatalf("Load = %v, want the session reported as not answering", err)
	}
}

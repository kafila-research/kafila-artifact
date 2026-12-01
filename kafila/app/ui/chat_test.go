//go:build windows || darwin || linux

package ui

import (
	"bufio"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
	"github.com/ollama/ollama/types/model"
)

// fakeInference stands in for `ollama serve`: it knows one model and answers
// every chat with the given chunks.
type fakeInference struct {
	model string
	// failAfter, when positive, ends the stream with an error after that
	// many chunks.
	failAfter int

	// mu guards chunks and requests. The handler runs on the HTTP server's
	// goroutines while the test swaps the chunks between turns and reads
	// back the requests, so both sides must go through it.
	mu       sync.Mutex
	chunks   []api.ChatResponse
	requests []api.ChatRequest
}

// setChunks changes what the next chats are answered with.
func (f *fakeInference) setChunks(chunks []api.ChatResponse) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.chunks = chunks
}

// chatRequests returns a copy of the chat requests received so far, so the
// caller can read it while the server goes on appending.
func (f *fakeInference) chatRequests() []api.ChatRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]api.ChatRequest(nil), f.requests...)
}

func (f *fakeInference) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/api/show":
		var req api.ShowRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Model != f.model {
			w.WriteHeader(http.StatusNotFound)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "model '" + req.Model + "' not found"})
			return
		}
		_ = json.NewEncoder(w).Encode(api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityThinking}})
	case "/api/chat":
		var req api.ChatRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		// The lock is held only to record the request and take the chunks,
		// not while streaming. setChunks replaces the slice rather than
		// writing into it, so the copy taken here stays valid.
		f.mu.Lock()
		f.requests = append(f.requests, req)
		chunks := f.chunks
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/x-ndjson")
		for i, chunk := range chunks {
			if f.failAfter > 0 && i == f.failAfter {
				_ = json.NewEncoder(w).Encode(map[string]string{"error": "the ring lost a member"})
				return
			}
			_ = json.NewEncoder(w).Encode(chunk)
			w.(http.Flusher).Flush()
		}
	default:
		http.NotFound(w, r)
	}
}

func chunk(thinking, content string, done bool) api.ChatResponse {
	return api.ChatResponse{Message: api.Message{Role: "assistant", Thinking: thinking, Content: content}, Done: done}
}

// postChat sends one chat request through the handler and returns the events
// it streamed.
func postChat(t *testing.T, s *Server, chatID string, req responses.ChatRequest) []map[string]any {
	t.Helper()
	body, _ := json.Marshal(req)
	r := httptest.NewRequest("POST", "/api/v1/chat/"+chatID, strings.NewReader(string(body)))
	r.SetPathValue("id", chatID)
	w := httptest.NewRecorder()
	if err := s.chat(w, r); err != nil {
		t.Fatalf("chat() error = %v", err)
	}
	var events []map[string]any
	scanner := bufio.NewScanner(w.Body)
	for scanner.Scan() {
		var event map[string]any
		if err := json.Unmarshal(scanner.Bytes(), &event); err != nil {
			t.Fatalf("bad event %q: %v", scanner.Text(), err)
		}
		events = append(events, event)
	}
	return events
}

func newChatServer(t *testing.T, inference *fakeInference) *Server {
	t.Helper()
	ts := httptest.NewServer(inference)
	t.Cleanup(ts.Close)
	t.Setenv("OLLAMA_HOST", ts.URL)
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	t.Cleanup(func() { st.Close() })
	return &Server{Store: st}
}

func eventNames(events []map[string]any) []string {
	names := make([]string, len(events))
	for i, e := range events {
		names[i], _ = e["eventName"].(string)
	}
	return names
}

func TestChatStreamsAndPersistsTheReply(t *testing.T) {
	inference := &fakeInference{model: "qwen3-8b", chunks: []api.ChatResponse{
		chunk("Two plus", "", false),
		chunk(" two.", "", false),
		chunk("", "It is ", false),
		chunk("", "4.", true),
	}}
	s := newChatServer(t, inference)

	events := postChat(t, s, "new", responses.ChatRequest{Model: "qwen3-8b", Prompt: "2+2?"})

	names := eventNames(events)
	if names[0] != "chat_created" || names[len(names)-1] != "done" {
		t.Fatalf("events %v, want chat_created first and done last", names)
	}
	chatID, _ := events[0]["chatId"].(string)

	chat, err := s.Store.Chat(chatID)
	if err != nil {
		t.Fatal(err)
	}
	if len(chat.Messages) != 2 {
		t.Fatalf("%d messages stored, want the prompt and the reply", len(chat.Messages))
	}
	answer := chat.Messages[1]
	if answer.Role != "assistant" || answer.Content != "It is 4." || answer.Thinking != "Two plus two." {
		t.Errorf("stored reply %+v", answer)
	}
	if answer.Model != "qwen3-8b" {
		t.Errorf("reply model %q, want qwen3-8b", answer.Model)
	}
	if answer.ThinkingTimeStart == nil || answer.ThinkingTimeEnd == nil || answer.ThinkingTimeEnd.Before(*answer.ThinkingTimeStart) {
		t.Errorf("thinking time %v to %v", answer.ThinkingTimeStart, answer.ThinkingTimeEnd)
	}
	// A model that can think does, when the request does not say.
	if got := inference.chatRequests()[0].Think; got == nil || got.Value != true {
		t.Errorf("think sent as %v, want true", got)
	}
}

func TestChatWithAMissingModelSaysSo(t *testing.T) {
	s := newChatServer(t, &fakeInference{model: "qwen3-8b"})

	events := postChat(t, s, "new", responses.ChatRequest{Model: "qwen3-32b", Prompt: "hello"})

	last := events[len(events)-1]
	if last["eventName"] != "error" || last["code"] != "model_not_found" {
		t.Errorf("last event %v, want a model_not_found error", last)
	}
}

func TestChatEditReplacesTheEditedMessageAndAfter(t *testing.T) {
	inference := &fakeInference{model: "qwen3-8b", chunks: []api.ChatResponse{chunk("", "first answer", true)}}
	s := newChatServer(t, inference)

	events := postChat(t, s, "new", responses.ChatRequest{Model: "qwen3-8b", Prompt: "first"})
	chatID, _ := events[0]["chatId"].(string)
	inference.setChunks([]api.ChatResponse{chunk("", "second answer", true)})
	postChat(t, s, chatID, responses.ChatRequest{Model: "qwen3-8b", Prompt: "second"})

	inference.setChunks([]api.ChatResponse{chunk("", "edited answer", true)})
	edit := 0
	postChat(t, s, chatID, responses.ChatRequest{Model: "qwen3-8b", Prompt: "edited", Index: &edit})

	chat, err := s.Store.Chat(chatID)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, m := range chat.Messages {
		got = append(got, m.Role+":"+m.Content)
	}
	want := []string{"user:edited", "assistant:edited answer"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("messages %v, want %v", got, want)
	}
}

func TestChatKeepsWhatArrivedWhenTheStreamFails(t *testing.T) {
	inference := &fakeInference{model: "qwen3-8b", failAfter: 2, chunks: []api.ChatResponse{
		chunk("Thinking", "", false),
		chunk("", "Partial", false),
		chunk("", " answer", true),
	}}
	s := newChatServer(t, inference)

	events := postChat(t, s, "new", responses.ChatRequest{Model: "qwen3-8b", Prompt: "hi"})
	chatID, _ := events[0]["chatId"].(string)

	if last := events[len(events)-1]; last["eventName"] != "error" {
		t.Errorf("last event %v, want the error", last)
	}
	chat, err := s.Store.Chat(chatID)
	if err != nil {
		t.Fatal(err)
	}
	answer := chat.Messages[len(chat.Messages)-1]
	if answer.Content != "Partial" || answer.ThinkingTimeEnd == nil {
		t.Errorf("kept reply %+v, want the partial answer with its thinking closed", answer)
	}
}

func TestThinkingTurnedOffIsSaid(t *testing.T) {
	s := &Server{}
	chat := &store.Chat{Messages: []store.Message{store.NewMessage("user", "hi", nil)}}
	cases := []struct {
		think any
		want  any
	}{
		{false, false},
		{true, true},
		{"none", false},
		{"high", "high"},
		{nil, nil},
		{"", nil},
	}
	for _, c := range cases {
		req, err := s.buildChatRequest(chat, "qwen3-0.6b", c.think)
		if err != nil {
			t.Fatal(err)
		}
		var got any
		if req.Think != nil {
			got = req.Think.Value
		}
		if got != c.want {
			t.Errorf("think %v: sent %v, want %v", c.think, got, c.want)
		}
	}
}

//go:build windows || darwin || linux

package ui

import (
	"bufio"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/models"
	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/session"
	"github.com/ollama/ollama/app/session/sessiontest"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster/control"
)

// TestFakeRunner is not a test: it is the session runner these tests start.
func TestFakeRunner(t *testing.T) { sessiontest.Main() }

// groupServer stands in for kafila serve: it takes sessions' registrations,
// and answers chats with any model registered or held.
type groupServer struct {
	mu         sync.Mutex
	registered map[string]string
	chatted    []string
}

func (g *groupServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	g.mu.Lock()
	defer g.mu.Unlock()
	switch r.URL.Path {
	case "/api/experimental/remote-runner":
		var req struct{ Name, Base string }
		_ = json.NewDecoder(r.Body).Decode(&req)
		if r.Method == http.MethodDelete {
			delete(g.registered, req.Name)
		} else {
			g.registered[req.Name] = req.Base
		}
	case "/api/show":
		_ = json.NewEncoder(w).Encode(api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion}})
	case "/api/chat":
		var req api.ChatRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		g.chatted = append(g.chatted, req.Model)
		_ = json.NewEncoder(w).Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "The Indus."}, Done: true})
	default:
		http.NotFound(w, r)
	}
}

func (g *groupServer) lastChat() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(g.chatted) == 0 {
		return ""
	}
	return g.chatted[len(g.chatted)-1]
}

type groupHarness struct {
	t       *testing.T
	handler http.Handler
	server  *Server
	models  *groupServer
}

func newGroupHarness(t *testing.T) *groupHarness {
	t.Helper()
	dir := t.TempDir()
	sessiontest.Setenv(t, sessiontest.Serve, filepath.Join(dir, "args"), "127.0.0.1:52374")

	g := &groupServer{registered: map[string]string{}}
	ts := httptest.NewServer(g)
	t.Cleanup(ts.Close)
	t.Setenv("OLLAMA_HOST", ts.URL)

	layout := paths.Layout{Data: dir, Logs: filepath.Join(dir, "logs")}
	st := &store.Store{DBPath: layout.DB()}
	t.Cleanup(func() { st.Close() })
	sup := session.New(session.Config{
		Store: st, Layout: layout, Runner: os.Args[0], RunnerPrefix: sessiontest.Prefix,
		ModelServer: ts.URL, Rendezvous: "rendezvous.kafila.co:443",
		ModelsDir: func() string { return filepath.Join(dir, "models") },
	})
	t.Cleanup(func() { sup.StopAll(5 * time.Second) })
	s := &Server{
		Store: st, Layout: layout, Dev: true, Sessions: sup,
		Models: &models.Manager{Dir: func() string { return filepath.Join(dir, "models") }, ModelServer: ts.URL},
	}
	return &groupHarness{t: t, handler: s.Handler(), server: s, models: g}
}

func (h *groupHarness) do(method, path string, body any) *httptest.ResponseRecorder {
	h.t.Helper()
	var b []byte
	if body != nil {
		b, _ = json.Marshal(body)
	}
	r := httptest.NewRequest(method, path, strings.NewReader(string(b)))
	r.Host = "127.0.0.1:3001"
	w := httptest.NewRecorder()
	h.handler.ServeHTTP(w, r)
	return w
}

func (h *groupHarness) session(id string) responses.SessionInfo {
	h.t.Helper()
	w := h.do(http.MethodGet, "/api/v1/sessions/"+id, nil)
	var info responses.SessionInfo
	if err := json.Unmarshal(w.Body.Bytes(), &info); err != nil {
		h.t.Fatalf("session: %d %s", w.Code, w.Body)
	}
	return info
}

func (h *groupHarness) chat(chatID string, req responses.ChatRequest) []map[string]any {
	h.t.Helper()
	w := h.do(http.MethodPost, "/api/v1/chat/"+chatID, req)
	var events []map[string]any
	sc := bufio.NewScanner(w.Body)
	for sc.Scan() {
		var e map[string]any
		if err := json.Unmarshal(sc.Bytes(), &e); err == nil {
			events = append(events, e)
		}
	}
	return events
}

func waitUntil(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func errorCode(events []map[string]any) string {
	for _, e := range events {
		if e["eventName"] == "error" {
			code, _ := e["code"].(string)
			return code
		}
	}
	return ""
}

// The API answers only requests addressed to this computer by a name that
// can only mean it.
func TestTheAPIOnlyAnswersToThisComputer(t *testing.T) {
	h := newGroupHarness(t)
	for host, want := range map[string]int{
		"127.0.0.1:3001":    http.StatusOK,
		"localhost:3001":    http.StatusOK,
		"[::1]:3001":        http.StatusOK,
		"evil.example:3001": http.StatusForbidden,
		"127.0.0.1.nip.io":  http.StatusForbidden,
		"kafila.local:3001": http.StatusForbidden,
	} {
		r := httptest.NewRequest(http.MethodGet, "/api/v1/sessions", nil)
		r.Host = host
		w := httptest.NewRecorder()
		h.handler.ServeHTTP(w, r)
		if w.Code != want {
			t.Errorf("Host %s: %d, want %d", host, w.Code, want)
		}
	}
}

// A group is started, loads, is chatted with, ends, and is deleted with its
// chats, all through the API the app's screens use.
func TestAGroupFromStartToDeletion(t *testing.T) {
	h := newGroupHarness(t)

	w := h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "host", Name: "Family group"})
	if w.Code != http.StatusCreated {
		t.Fatalf("start: %d %s", w.Code, w.Body)
	}
	var created responses.SessionInfo
	_ = json.Unmarshal(w.Body.Bytes(), &created)
	id := created.Session.ID

	waitUntil(t, "the lobby", func() bool {
		s := h.session(id).Snapshot
		return s != nil && s.State == control.StateOpen
	})
	if info := h.session(id); !info.Live || info.Session.Code != "ab3k7xq2" {
		t.Fatalf("session = %+v", info.Session)
	}

	// Chatting before the group serves is refused, and nothing is kept.
	events := h.chat("new", responses.ChatRequest{SessionID: id, Prompt: "Name a river."})
	if code := errorCode(events); code != "session_not_serving" {
		t.Fatalf("chatting with a group that is not serving: %v", events)
	}

	if w := h.do(http.MethodPost, "/api/v1/sessions/"+id+"/actions", responses.SessionActionRequest{Op: "wait"}); w.Code != http.StatusConflict {
		t.Fatalf("an action not offered: %d", w.Code)
	}
	if w := h.do(http.MethodPost, "/api/v1/sessions/"+id+"/actions", responses.SessionActionRequest{Op: "load", Model: "qwen3-8b"}); w.Code != http.StatusAccepted {
		t.Fatalf("load: %d %s", w.Code, w.Body)
	}
	waitUntil(t, "serving", func() bool {
		s := h.session(id).Snapshot
		return s != nil && s.State == control.StateServing
	})

	// A chat in the group runs on the group, whatever model is asked for.
	events = h.chat("new", responses.ChatRequest{SessionID: id, Model: "something-else", Prompt: "Name a river."})
	var chatID string
	for _, e := range events {
		if e["eventName"] == "chat_created" {
			chatID, _ = e["chatId"].(string)
		}
	}
	if chatID == "" || errorCode(events) != "" {
		t.Fatalf("chat events = %v", events)
	}
	if got := h.models.lastChat(); !strings.HasPrefix(got, "kafila/qwen3-8b:s-") {
		t.Fatalf("the chat ran on %q, want the group", got)
	}
	stored, _ := h.server.Store.Chat(chatID)
	if stored.SessionID != id || stored.Messages[len(stored.Messages)-1].Model != "qwen3-8b" {
		t.Fatalf("stored chat = %+v", stored)
	}

	// A chat on this computer alone would compete with the group for its
	// GPU, and is refused while the group runs.
	if code := errorCode(h.chat("new", responses.ChatRequest{Model: "qwen3-0.6b", Prompt: "hi"})); code != "session_busy" {
		t.Fatalf("a local chat while the group runs: %q", code)
	}

	if w := h.do(http.MethodDelete, "/api/v1/sessions/"+id, nil); w.Code != http.StatusConflict {
		t.Fatalf("deleting a running group: %d", w.Code)
	}
	if w := h.do(http.MethodPost, "/api/v1/sessions/"+id+"/actions", responses.SessionActionRequest{Op: "end"}); w.Code != http.StatusAccepted {
		t.Fatalf("end: %d %s", w.Code, w.Body)
	}
	if info := h.session(id); info.Live || info.Session.State != "ended" {
		t.Fatalf("after ending: live %v, state %s", info.Live, info.Session.State)
	}
	if code := errorCode(h.chat(chatID, responses.ChatRequest{Prompt: "Another?"})); code != "session_not_serving" {
		t.Fatalf("chatting in a group that ended: %q", code)
	}

	if w := h.do(http.MethodDelete, "/api/v1/sessions/"+id, nil); w.Code != http.StatusNoContent {
		t.Fatalf("delete: %d %s", w.Code, w.Body)
	}
	if _, err := h.server.Store.Chat(chatID); err == nil {
		t.Fatal("the group's chat outlived it")
	}
	if w := h.do(http.MethodGet, "/api/v1/sessions/"+id, nil); w.Code != http.StatusNotFound {
		t.Fatalf("a deleted group: %d", w.Code)
	}
}

// A group's updates stream as server-sent events, starting from its state.
func TestAGroupStreamsItsUpdates(t *testing.T) {
	h := newGroupHarness(t)
	w := h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "host", Name: "Streamed"})
	var created responses.SessionInfo
	_ = json.Unmarshal(w.Body.Bytes(), &created)
	id := created.Session.ID
	waitUntil(t, "the lobby", func() bool {
		s := h.session(id).Snapshot
		return s != nil && s.State == control.StateOpen
	})

	srv := httptest.NewServer(h.handler)
	defer srv.Close()
	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/api/v1/sessions/"+id+"/events", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content type %q", ct)
	}
	sc := bufio.NewScanner(resp.Body)
	sc.Scan()
	if sc.Text() != "event: snapshot" {
		t.Fatalf("first line %q, want the group's state", sc.Text())
	}
	sc.Scan()
	var snap control.Snapshot
	if err := json.Unmarshal([]byte(strings.TrimPrefix(sc.Text(), "data: ")), &snap); err != nil || snap.State != control.StateOpen {
		t.Fatalf("snapshot %q: %v", sc.Text(), err)
	}

	go h.do(http.MethodPost, "/api/v1/sessions/"+id+"/actions", responses.SessionActionRequest{Op: "end"})
	for sc.Scan() {
		if sc.Text() == "event: ended" {
			return
		}
	}
	t.Fatal("the stream closed without saying the group ended")
}

func TestStartingAGroupCanBeRefused(t *testing.T) {
	h := newGroupHarness(t)
	problemOf := func(w *httptest.ResponseRecorder) responses.Problem {
		var p responses.Problem
		_ = json.Unmarshal(w.Body.Bytes(), &p)
		return p
	}

	w := h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "member", Code: "AB3K-7X1Q"})
	if p := problemOf(w); w.Code != http.StatusBadRequest || p.Code != "invalid_code" || p.At == nil || *p.At != 6 {
		t.Fatalf("a code with a 1 in it: %d %+v", w.Code, p)
	}
	if w := h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "host"}); w.Code != http.StatusBadRequest {
		t.Fatalf("a group with no name: %d", w.Code)
	}

	w = h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "host", Name: "First"})
	var first responses.SessionInfo
	_ = json.Unmarshal(w.Body.Bytes(), &first)
	w = h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "member", Code: "zz3k7xq2"})
	if p := problemOf(w); w.Code != http.StatusConflict || p.Code != "live_session_exists" || p.SessionID != first.Session.ID {
		t.Fatalf("a second group: %d %+v", w.Code, p)
	}
}

// A computer that cannot hold part of a model is told why when it tries.
func TestAnUnsupportedComputerIsToldWhy(t *testing.T) {
	h := newGroupHarness(t)
	machine := control.Machine{Name: "old", Problem: control.ProblemIntelMac, Reason: "Kafila needs a Mac with Apple silicon (M1 or newer). This Mac has an Intel processor."}
	raw, _ := json.Marshal(machine)
	if err := h.server.Store.SetMachineProfile(string(raw)); err != nil {
		t.Fatal(err)
	}

	w := h.do(http.MethodGet, "/api/v1/machine", nil)
	var got responses.MachineResponse
	_ = json.Unmarshal(w.Body.Bytes(), &got)
	if got.Machine.Problem != control.ProblemIntelMac || got.DeviceName == "" {
		t.Fatalf("machine = %+v", got)
	}

	w = h.do(http.MethodPost, "/api/v1/sessions", responses.CreateSessionRequest{Role: "host", Name: "Nope"})
	var p responses.Problem
	_ = json.Unmarshal(w.Body.Bytes(), &p)
	if w.Code != http.StatusUnprocessableEntity || p.Code != "device_unsupported" || p.Machine == nil || !strings.Contains(p.Error, "Apple silicon") {
		t.Fatalf("starting a group on an Intel Mac: %d %+v", w.Code, p)
	}
}

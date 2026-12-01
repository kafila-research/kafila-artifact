//go:build windows || darwin || linux

// package ui implements a chat interface for Ollama
package ui

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httputil"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/models"
	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/session"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/types/not"
	"github.com/ollama/ollama/app/ui/responses"
	"github.com/ollama/ollama/app/version"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/types/model"
	_ "github.com/tkrajina/typescriptify-golang-structs/typescriptify"
)

//go:generate tscriptify -package=github.com/ollama/ollama/app/ui/responses -target=./app/codegen/gotypes.gen.ts responses/types.go
//go:generate npm --prefix ./app run build

var CORS = envconfig.Bool("OLLAMA_CORS")

type statusRecorder struct {
	http.ResponseWriter
	code int
}

func (r *statusRecorder) Written() bool {
	return r.code != 0
}

func (r *statusRecorder) WriteHeader(code int) {
	r.code = code
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) Status() int {
	if r.code == 0 {
		return http.StatusOK
	}
	return r.code
}

func (r *statusRecorder) Flush() {
	if flusher, ok := r.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// Event is a string that represents the type of event being sent to the
// client. It is used in the Server-Sent Events (SSE) protocol to identify
// the type of data being sent.
// The client (template) will use this type in the sse event listener to
// determine how to handle the incoming data. It will also be used in the
// sse-swap htmx event listener to determine how to handle the incoming data.
type Event string

const (
	EventChat       Event = "chat"
	EventComplete   Event = "complete"
	EventLoading    Event = "loading"
	EventToolResult Event = "tool_result" // Used for both tool calls and their results
	EventThinking   Event = "thinking"
	EventToolCall   Event = "tool_call"
	EventDownload   Event = "download"
)

type Server struct {
	Logger  *slog.Logger
	Restart func()
	Token   string
	Store   *store.Store

	// Layout is where the app keeps its files.
	Layout paths.Layout

	// InferenceInfo reports the devices the model server found.
	InferenceInfo func(context.Context) (*server.InferenceInfo, error)

	// Sessions runs the groups this computer hosts or joins.
	Sessions *session.Supervisor

	// Models is the catalogue, and the downloads of it.
	Models *models.Manager

	// Dev is true if the server is running in development mode
	Dev bool
}

func (s *Server) log() *slog.Logger {
	if s.Logger == nil {
		return slog.Default()
	}
	return s.Logger
}

// ollamaProxy creates a reverse proxy handler to the Ollama server
func (s *Server) ollamaProxy() http.Handler {
	var (
		proxy   http.Handler
		proxyMu sync.Mutex
	)

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxyMu.Lock()
		p := proxy
		proxyMu.Unlock()

		if p == nil {
			proxyMu.Lock()
			if proxy == nil {
				var err error
				for i := range 2 {
					if i > 0 {
						s.log().Warn("ollama server not ready, retrying", "attempt", i+1)
						time.Sleep(1 * time.Second)
					}

					err = WaitForServer(context.Background(), 10*time.Second)
					if err == nil {
						break
					}
				}

				if err != nil {
					proxyMu.Unlock()
					s.log().Error("ollama server not ready after retries", "error", err)
					http.Error(w, "Ollama server is not ready", http.StatusServiceUnavailable)
					return
				}

				target := envconfig.ConnectableHost()
				s.log().Info("configuring ollama proxy", "target", target.String())

				newProxy := httputil.NewSingleHostReverseProxy(target)

				originalDirector := newProxy.Director
				newProxy.Director = func(req *http.Request) {
					originalDirector(req)
					req.Host = target.Host
					s.log().Debug("proxying request", "method", req.Method, "path", req.URL.Path, "target", target.Host)
				}

				newProxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
					s.log().Error("proxy error", "error", err, "path", r.URL.Path, "target", target.String())
					http.Error(w, "proxy error: "+err.Error(), http.StatusBadGateway)
				}

				proxy = newProxy
				p = newProxy
			} else {
				p = proxy
			}
			proxyMu.Unlock()
		}

		p.ServeHTTP(w, r)
	})
}

type errHandlerFunc func(http.ResponseWriter, *http.Request) error

func (s *Server) Handler() http.Handler {
	handle := func(f errHandlerFunc) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// Add CORS headers for dev work
			if CORS() {
				w.Header().Set("Access-Control-Allow-Origin", "*")
				w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
				w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, User-Agent, Accept, X-Requested-With")
				w.Header().Set("Access-Control-Allow-Credentials", "true")

				// Handle preflight requests
				if r.Method == "OPTIONS" {
					w.WriteHeader(http.StatusOK)
					return
				}
			}

			// Don't check for token in development mode
			if !s.Dev {
				cookie, err := r.Cookie("token")
				if err != nil {
					w.WriteHeader(http.StatusForbidden)
					json.NewEncoder(w).Encode(map[string]string{"error": "Token is required"})
					return
				}

				if cookie.Value != s.Token {
					w.WriteHeader(http.StatusForbidden)
					json.NewEncoder(w).Encode(map[string]string{"error": "Token is required"})
					return
				}
			}

			sw := &statusRecorder{ResponseWriter: w}

			log := s.log()
			level := slog.LevelInfo
			start := time.Now()
			requestID := fmt.Sprintf("%d", time.Now().UnixNano())

			defer func() {
				p := recover()
				if p != nil {
					log = log.With("panic", p, "request_id", requestID)
					level = slog.LevelError

					// Handle panic with user-friendly error
					if !sw.Written() {
						s.handleError(sw, fmt.Errorf("internal server error"))
					}
				}

				log.Log(r.Context(), level, "site.serveHTTP",
					"http.method", r.Method,
					"http.path", r.URL.Path,
					"http.pattern", r.Pattern,
					"http.status", sw.Status(),
					"http.d", time.Since(start),
					"request_id", requestID,
					"version", version.Version,
				)

				// let net/http.Server deal with panics
				if p != nil {
					panic(p)
				}
			}()

			w.Header().Set("X-Frame-Options", "DENY")
			w.Header().Set("X-Version", version.Version)
			w.Header().Set("X-Request-ID", requestID)

			ctx := r.Context()
			if err := f(sw, r); err != nil {
				if ctx.Err() != nil {
					return
				}
				level = slog.LevelError
				log = log.With("error", err)
				s.handleError(sw, err)
			}
		})
	}

	mux := http.NewServeMux()

	// CORS is handled in `handle`, but we have to match on OPTIONS to handle preflight requests
	mux.Handle("OPTIONS /", handle(func(w http.ResponseWriter, r *http.Request) error {
		return nil
	}))

	// API routes - handle first to take precedence
	mux.Handle("GET /api/v1/chats", handle(s.listChats))
	mux.Handle("GET /api/v1/chat/{id}", handle(s.getChat))
	mux.Handle("POST /api/v1/chat/{id}", handle(s.chat))
	mux.Handle("DELETE /api/v1/chat/{id}", handle(s.deleteChat))
	mux.Handle("POST /api/v1/create-chat", handle(s.createChat))
	mux.Handle("PUT /api/v1/chat/{id}/rename", handle(s.renameChat))

	mux.Handle("GET /api/v1/machine", handle(s.getMachine))
	mux.Handle("POST /api/v1/machine/refresh", handle(s.getMachine))
	mux.Handle("GET /api/v1/sessions", handle(s.listSessions))
	mux.Handle("POST /api/v1/sessions", handle(s.createSession))
	mux.Handle("GET /api/v1/sessions/{id}", handle(s.getSession))
	mux.Handle("GET /api/v1/sessions/{id}/events", handle(s.sessionEvents))
	mux.Handle("POST /api/v1/sessions/{id}/actions", handle(s.sessionAction))
	mux.Handle("DELETE /api/v1/sessions/{id}", handle(s.deleteSession))
	mux.Handle("POST /api/v1/rendezvous/check", handle(s.checkRendezvous))
	mux.Handle("GET /api/v1/models", handle(s.listModels))
	mux.Handle("POST /api/v1/models/{name}/pull", handle(s.pullModel))
	mux.Handle("DELETE /api/v1/models/{name}/pull", handle(s.cancelPull))
	mux.Handle("DELETE /api/v1/models/{name}", handle(s.deleteModel))

	mux.Handle("GET /api/v1/inference-compute", handle(s.getInferenceCompute))
	mux.Handle("GET /api/v1/settings", handle(s.getSettings))
	mux.Handle("POST /api/v1/settings", handle(s.settings))

	// Ollama proxy endpoints
	ollamaProxy := s.ollamaProxy()
	mux.Handle("GET /api/tags", ollamaProxy)
	mux.Handle("POST /api/show", ollamaProxy)
	mux.Handle("GET /api/version", ollamaProxy)
	mux.Handle("HEAD /api/version", ollamaProxy)

	// React app - catch all non-API routes and serve the React app
	mux.Handle("GET /", s.appHandler())
	mux.Handle("PUT /", s.appHandler())
	mux.Handle("POST /", s.appHandler())
	mux.Handle("PATCH /", s.appHandler())
	mux.Handle("DELETE /", s.appHandler())

	// Every request, the page included, must be addressed to this computer
	// by a name that can only mean it.
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !allowedHost(r.Host) {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		mux.ServeHTTP(w, r)
	})
}

// handleError renders appropriate error responses based on request type
func (s *Server) handleError(w http.ResponseWriter, e error) {
	// Preserve CORS headers for API requests
	if CORS() {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, User-Agent, Accept, X-Requested-With")
		w.Header().Set("Access-Control-Allow-Credentials", "true")
	}

	var p *problemError
	if errors.As(e, &p) {
		_ = writeJSON(w, p.status, p.problem)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusInternalServerError)
	json.NewEncoder(w).Encode(map[string]string{"error": e.Error()})
}

// userAgentTransport is a custom RoundTripper that adds the User-Agent header to all requests
type userAgentTransport struct {
	base http.RoundTripper
}

func (t *userAgentTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	// Clone the request to avoid mutating the original
	r := req.Clone(req.Context())
	r.Header.Set("User-Agent", userAgent())
	return t.base.RoundTrip(r)
}

// inferenceClient uses almost the same HTTP client, but without a timeout so
// long requests aren't truncated
func (s *Server) inferenceClient() *api.Client {
	return api.NewClient(envconfig.Host(), userAgentHTTPClient(0))
}

func userAgentHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		Transport: &userAgentTransport{
			base: http.DefaultTransport,
		},
	}
}

// WaitForServer waits for the Ollama server to be ready
func WaitForServer(ctx context.Context, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		c, err := api.ClientFromEnvironment()
		if err != nil {
			return err
		}
		if _, err := c.Version(ctx); err == nil {
			slog.Debug("ollama server is ready")
			return nil
		}
		time.Sleep(10 * time.Millisecond)
	}
	return errors.New("timeout waiting for Ollama server to be ready")
}

func (s *Server) createChat(w http.ResponseWriter, r *http.Request) error {
	if err := WaitForServer(r.Context(), 10*time.Second); err != nil {
		return err
	}

	id, err := uuid.NewV7()
	if err != nil {
		return fmt.Errorf("failed to generate chat ID: %w", err)
	}

	json.NewEncoder(w).Encode(map[string]string{"id": id.String()})
	return nil
}

func (s *Server) listChats(w http.ResponseWriter, r *http.Request) error {
	chats, _ := s.Store.Chats()

	chatInfos := make([]responses.ChatInfo, len(chats))
	for i, chat := range chats {
		chatInfos[i] = chatInfoFromChat(chat)
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(responses.ChatsResponse{ChatInfos: chatInfos})
	return nil
}

// getError turns a failed chat into the event the client shows for it.
func (s *Server) getError(err error) responses.ErrorEvent {
	var statusErr api.StatusError
	if errors.As(err, &statusErr) && statusErr.StatusCode == http.StatusNotFound {
		return responses.ErrorEvent{
			EventName: "error",
			Error:     "This model isn't on this machine yet. Download it from the model list first.",
			Code:      "model_not_found",
		}
	}
	return responses.ErrorEvent{
		EventName: "error",
		Error:     err.Error(),
	}
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Content-Type", "text/jsonl")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("Transfer-Encoding", "chunked")

	flusher, ok := w.(http.Flusher)
	if !ok {
		return errors.New("streaming not supported")
	}
	send := func(event any) {
		if err := json.NewEncoder(w).Encode(event); err != nil {
			s.log().Debug("failed to send chat event", "error", err)
			return
		}
		flusher.Flush()
	}

	cid := r.PathValue("id")
	createdChat := false

	// if cid is the literal string "new", then we create a new chat before
	// performing our normal actions
	if cid == "new" {
		u, err := uuid.NewV7()
		if err != nil {
			return fmt.Errorf("failed to generate new chat id: %w", err)
		}
		cid = u.String()
		createdChat = true
	}

	var req responses.ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		return fmt.Errorf("invalid request body: %w", err)
	}
	if req.Prompt == "" {
		return errors.New("empty message")
	}

	// Check if this is from a specific message index (e.g. for editing)
	idx := -1
	if req.Index != nil {
		idx = *req.Index
	}

	// Load chat with attachments since we need them for processing
	chat, err := s.Store.ChatWithOptions(cid, true)
	if err != nil {
		if !errors.Is(err, not.Found) {
			return err
		}
		chat = store.NewChat(cid)
		// A chat is in a group from the start or never: which group, and so
		// which model, is the store's to say from then on, not the client's.
		chat.SessionID = req.SessionID
		chat.Title = provisionalTitle(req.Prompt)
	}
	// The first exchange is what a chat is named after.
	firstReply := len(chat.Messages) == 0

	ctx := r.Context()
	modelName, displayModel, refusal, err := s.chatModel(ctx, chat, req)
	if err != nil {
		return err
	}
	if refusal != nil {
		send(*refusal)
		return nil
	}

	if createdChat {
		send(responses.ChatEvent{EventName: "chat_created", ChatID: &cid})
	}

	userMsg := store.NewMessage("user", req.Prompt, s.attachmentOptions(req.Attachments, chat, idx))
	if idx >= 0 && idx < len(chat.Messages) {
		// Regenerate from an edited message: drop it and everything after
		chat.Messages = chat.Messages[:idx]
	}
	chat.Messages = append(chat.Messages, userMsg)
	if err := s.Store.SetChat(*chat); err != nil {
		return err
	}

	c := s.inferenceClient()

	details, err := c.Show(ctx, &api.ShowRequest{Model: modelName})
	if err != nil {
		s.log().Error("failed to show model details", "error", err, "model", modelName)
		send(s.getError(err))
		return nil
	}

	// Without an explicit choice, a model thinks when it can.
	var think any = slices.Contains(details.Capabilities, model.CapabilityThinking)
	if req.Think != nil {
		think = req.Think
	}

	chatReq, err := s.buildChatRequest(chat, modelName, think)
	if err != nil {
		return err
	}

	answer := &reply{store: s.Store, chat: chat, model: displayModel}
	// How the chat went for the person waiting on it, without its text: when
	// the first of the reply arrived through whatever path reached the model,
	// and what the model reported counting.
	began := time.Now()
	var firstChunk time.Duration
	var chunks int
	var final api.ChatResponse
	defer func() {
		s.log().Info("chat answered", "session", chat.SessionID, "model", modelName,
			"first_chunk_ms", firstChunk.Milliseconds(), "total_ms", time.Since(began).Milliseconds(),
			"chunks", chunks, "prompt_tokens", final.PromptEvalCount, "reply_tokens", final.EvalCount,
			"prompt_eval_ms", final.PromptEvalDuration.Milliseconds(), "eval_ms", final.EvalDuration.Milliseconds(),
			"done_reason", final.DoneReason, "messages", len(chat.Messages), "error", err)
	}()
	err = c.Chat(ctx, chatReq, func(res api.ChatResponse) error {
		if res.Done {
			final = res
		}
		if res.Message.Content == "" && res.Message.Thinking == "" && len(res.Message.ToolCalls) == 0 {
			return nil
		}
		if chunks == 0 {
			firstChunk = time.Since(began)
		}
		chunks++
		answer.observe(res.Message)
		send(chatEventFromApiChatResponse(res, answer.thinkingStart, answer.thinkingEnd))
		return answer.persist(res.Message)
	})
	// A stream that ends early (the client went away, or the model failed)
	// keeps what arrived; thinking that never finished is closed now.
	if finishErr := answer.finish(); finishErr != nil {
		s.log().Warn("failed to close the reply's thinking time", "error", finishErr)
	}
	if err != nil {
		s.log().Error("chat stream error", "error", err)
		send(s.getError(err))
		return nil
	}

	send(responses.ChatEvent{EventName: "done"})

	if len(chat.Messages) > 0 {
		chat.Messages[len(chat.Messages)-1].Stream = false
	}
	if err := s.Store.SetChat(*chat); err != nil {
		return err
	}
	if firstReply && chat.Title == provisionalTitle(req.Prompt) && s.namesWithModel(chat) {
		go s.nameChat(modelName, chat.ID, chat.Title, req.Prompt)
	}
	return nil
}

// chatModel is the model a chat runs on: for a chat in a group, the name the
// model server knows the group by, and otherwise the model asked for. It
// also returns the model to record the reply as, and a refusal, where the
// chat cannot run now, to send in place of a reply.
func (s *Server) chatModel(ctx context.Context, chat *store.Chat, req responses.ChatRequest) (model, display string, refusal *responses.ErrorEvent, err error) {
	refuse := func(code, msg string) (string, string, *responses.ErrorEvent, error) {
		return "", "", &responses.ErrorEvent{EventName: "error", Code: code, Error: msg}, nil
	}

	if chat.SessionID == "" {
		if req.Model == "" {
			return "", "", nil, errors.New("empty model")
		}
		if s.Sessions != nil && s.sessionBusy() {
			return refuse("session_busy", "This computer is busy running a group. Chat in the group, or end it first.")
		}
		return req.Model, req.Model, nil, nil
	}

	if _, err := s.Store.Session(chat.SessionID); err != nil {
		if errors.Is(err, not.Found) {
			return refuse("not_found", "That group no longer exists.")
		}
		return "", "", nil, err
	}
	if s.Sessions == nil {
		return refuse("session_not_serving", "The group isn't running right now.")
	}
	alias, err := s.Sessions.ChatModel(ctx, chat.SessionID)
	switch {
	case errors.Is(err, session.ErrNotLive), errors.Is(err, session.ErrNotServing):
		return refuse("session_not_serving", "The group isn't running right now.")
	case err != nil:
		return "", "", nil, err
	}
	snap, _, _ := s.Sessions.Snapshot(chat.SessionID)
	return alias, cmp.Or(snap.Model, alias), nil, nil
}

// attachmentOptions turns a request's attachments into the user message's
// files. An attachment sent without data is one the edited message already
// had, found by name in the original.
func (s *Server) attachmentOptions(attachments []responses.Attachment, chat *store.Chat, idx int) *store.MessageOptions {
	if len(attachments) == 0 {
		return nil
	}

	files := make([]store.File, 0, len(attachments))
	for _, att := range attachments {
		if att.Data == "" {
			if idx >= 0 && idx < len(chat.Messages) {
				for _, original := range chat.Messages[idx].Attachments {
					if original.Filename == att.Filename {
						files = append(files, original)
						break
					}
				}
			}
			continue
		}

		data, err := base64.StdEncoding.DecodeString(att.Data)
		if err != nil {
			s.log().Error("failed to decode attachment data", "error", err, "filename", att.Filename)
			continue
		}
		files = append(files, store.File{Filename: att.Filename, Data: data})
	}
	return &store.MessageOptions{Attachments: files}
}

// reply is the assistant's answer as it streams. Every chunk is persisted as
// it arrives, so a cancelled request keeps what the model had said.
type reply struct {
	store *store.Store
	chat  *store.Chat
	model string

	// thinkingStart and thinkingEnd time the reasoning the model does
	// before it answers. Thinking that resumes after an answer began starts
	// a new interval.
	thinkingStart, thinkingEnd *time.Time
}

// observe advances the thinking timer for one chunk.
func (r *reply) observe(msg api.Message) {
	now := time.Now()
	if msg.Thinking != "" && (r.thinkingStart == nil || r.thinkingEnd != nil) {
		r.thinkingStart, r.thinkingEnd = &now, nil
	}
	if (msg.Content != "" || len(msg.ToolCalls) > 0) && r.thinkingStart != nil && r.thinkingEnd == nil {
		r.thinkingEnd = &now
	}
}

// persist adds one chunk to the answer, starting the assistant message on
// the first.
func (r *reply) persist(msg api.Message) error {
	last, started := r.assistant()
	last.Content += msg.Content
	last.Thinking += msg.Thinking
	if len(msg.ToolCalls) > 0 {
		last.ToolCalls = append(last.ToolCalls, storeToolCalls(msg.ToolCalls)...)
	}
	r.stamp(last)
	if started {
		return r.store.AppendMessage(r.chat.ID, *last)
	}
	return r.store.UpdateLastMessage(r.chat.ID, *last)
}

// finish closes thinking the stream ended in the middle of.
func (r *reply) finish() error {
	if r.thinkingStart == nil || r.thinkingEnd != nil {
		return nil
	}
	now := time.Now()
	r.thinkingEnd = &now
	if len(r.chat.Messages) == 0 || r.chat.Messages[len(r.chat.Messages)-1].Role != "assistant" {
		return nil
	}
	last := &r.chat.Messages[len(r.chat.Messages)-1]
	r.stamp(last)
	return r.store.UpdateLastMessage(r.chat.ID, *last)
}

// assistant is the message the answer is being written into, and whether it
// was started by this call.
func (r *reply) assistant() (*store.Message, bool) {
	n := len(r.chat.Messages)
	if n > 0 && r.chat.Messages[n-1].Role == "assistant" {
		return &r.chat.Messages[n-1], false
	}
	r.chat.Messages = append(r.chat.Messages, store.NewMessage("assistant", "", &store.MessageOptions{Model: r.model}))
	return &r.chat.Messages[n], true
}

func (r *reply) stamp(msg *store.Message) {
	if r.thinkingStart != nil {
		msg.ThinkingTimeStart = r.thinkingStart
	}
	if r.thinkingEnd != nil {
		msg.ThinkingTimeEnd = r.thinkingEnd
	}
	msg.UpdatedAt = time.Now()
}

// storeToolCalls converts tool calls a model made into their stored form.
func storeToolCalls(calls []api.ToolCall) []store.ToolCall {
	stored := make([]store.ToolCall, len(calls))
	for i, tc := range calls {
		args, _ := json.Marshal(tc.Function.Arguments)
		stored[i] = store.ToolCall{
			Type: "function",
			Function: store.ToolFunction{
				Name:      tc.Function.Name,
				Arguments: string(args),
			},
		}
	}
	return stored
}

func (s *Server) getChat(w http.ResponseWriter, r *http.Request) error {
	cid := r.PathValue("id")

	if cid == "" {
		return fmt.Errorf("chat ID is required")
	}

	chat, err := s.Store.Chat(cid)
	if err != nil {
		// Return empty chat if not found
		data := responses.ChatResponse{
			Chat: store.Chat{},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(data)
		return nil //nolint:nilerr
	}

	// fill missing tool_name on tool messages (from previous tool_calls) so labels don’t flip after reload.
	if chat != nil && len(chat.Messages) > 0 {
		for i := range chat.Messages {
			if chat.Messages[i].Role == "tool" && chat.Messages[i].ToolName == "" && chat.Messages[i].ToolResult != nil {
				for j := i - 1; j >= 0; j-- {
					if chat.Messages[j].Role == "assistant" && len(chat.Messages[j].ToolCalls) > 0 {
						last := chat.Messages[j].ToolCalls[len(chat.Messages[j].ToolCalls)-1]
						if last.Function.Name != "" {
							chat.Messages[i].ToolName = last.Function.Name
						}
						break
					}
				}
			}
		}
	}

	data := responses.ChatResponse{
		Chat: *chat,
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(data)
	return nil
}

func (s *Server) renameChat(w http.ResponseWriter, r *http.Request) error {
	cid := r.PathValue("id")
	if cid == "" {
		return fmt.Errorf("chat ID is required")
	}

	var req struct {
		Title string `json:"title"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		return fmt.Errorf("invalid request body: %w", err)
	}

	if err := s.Store.RenameChat(cid, strings.TrimSpace(req.Title)); err != nil {
		return fmt.Errorf("failed to rename chat: %w", err)
	}
	chat, err := s.Store.ChatWithOptions(cid, false)
	if err != nil {
		return fmt.Errorf("chat not found: %w", err)
	}

	// Return the updated chat info
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(chatInfoFromChat(*chat))
	return nil
}

func (s *Server) deleteChat(w http.ResponseWriter, r *http.Request) error {
	cid := r.PathValue("id")
	if cid == "" {
		return fmt.Errorf("chat ID is required")
	}

	// Check if the chat exists (no need to load attachments)
	_, err := s.Store.ChatWithOptions(cid, false)
	if err != nil {
		if errors.Is(err, not.Found) {
			w.WriteHeader(http.StatusNotFound)
			return fmt.Errorf("chat not found")
		}
		return fmt.Errorf("failed to get chat: %w", err)
	}

	// Delete the chat
	if err := s.Store.DeleteChat(cid); err != nil {
		return fmt.Errorf("failed to delete chat: %w", err)
	}

	w.WriteHeader(http.StatusOK)
	return nil
}

// TODO(parthsareen): consolidate events within the function
func chatEventFromApiChatResponse(res api.ChatResponse, thinkingTimeStart *time.Time, thinkingTimeEnd *time.Time) responses.ChatEvent {
	// If there are tool calls, send assistant_with_tools event
	if len(res.Message.ToolCalls) > 0 {
		var content *string
		if res.Message.Content != "" {
			content = &res.Message.Content
		}
		var thinking *string
		if res.Message.Thinking != "" {
			thinking = &res.Message.Thinking
		}

		return responses.ChatEvent{
			EventName:         "assistant_with_tools",
			Content:           content,
			Thinking:          thinking,
			ToolCalls:         storeToolCalls(res.Message.ToolCalls),
			ThinkingTimeStart: thinkingTimeStart,
			ThinkingTimeEnd:   thinkingTimeEnd,
		}
	}

	// Otherwise, send regular chat event
	var content *string
	if res.Message.Content != "" {
		content = &res.Message.Content
	}
	var thinking *string
	if res.Message.Thinking != "" {
		thinking = &res.Message.Thinking
	}

	return responses.ChatEvent{
		EventName:         "chat",
		Content:           content,
		Thinking:          thinking,
		ThinkingTimeStart: thinkingTimeStart,
		ThinkingTimeEnd:   thinkingTimeEnd,
	}
}

func chatInfoFromChat(chat store.Chat) responses.ChatInfo {
	userExcerpt := ""
	var updatedAt time.Time

	for _, msg := range chat.Messages {
		// extract the first user message as the user excerpt
		if msg.Role == "user" && userExcerpt == "" {
			userExcerpt = msg.Content
		}
		// update the updated at time
		if msg.UpdatedAt.After(updatedAt) {
			updatedAt = msg.UpdatedAt
		}
	}

	return responses.ChatInfo{
		ID:          chat.ID,
		Title:       chat.Title,
		UserExcerpt: userExcerpt,
		CreatedAt:   chat.CreatedAt,
		UpdatedAt:   updatedAt,
		SessionID:   chat.SessionID,
	}
}

func (s *Server) getSettings(w http.ResponseWriter, r *http.Request) error {
	settings, err := s.Store.Settings()
	if err != nil {
		return fmt.Errorf("failed to load settings: %w", err)
	}

	// With none chosen, models are kept in the app's own directory.
	if settings.Models == "" {
		settings.Models = s.Layout.Models()
	}

	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(responses.SettingsResponse{
		Settings: settings,
	})
}

func (s *Server) settings(w http.ResponseWriter, r *http.Request) error {
	old, err := s.Store.Settings()
	if err != nil {
		return fmt.Errorf("failed to load settings: %w", err)
	}

	var settings store.Settings
	if err := json.NewDecoder(r.Body).Decode(&settings); err != nil {
		return fmt.Errorf("invalid request body: %w", err)
	}

	if err := s.Store.SetSettings(settings); err != nil {
		return fmt.Errorf("failed to save settings: %w", err)
	}

	if old.ContextLength != settings.ContextLength ||
		old.Models != settings.Models {
		s.Restart()
	}

	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(responses.SettingsResponse{
		Settings: settings,
	})
}

func (s *Server) getInferenceCompute(w http.ResponseWriter, r *http.Request) error {
	ctx, cancel := context.WithTimeout(r.Context(), 500*time.Millisecond)
	defer cancel()
	info, err := s.InferenceInfo(ctx)
	if err != nil {
		s.log().Error("failed to get inference info", "error", err)
		return fmt.Errorf("failed to get inference info: %w", err)
	}

	inferenceComputes := make([]responses.InferenceCompute, len(info.Computes))
	for i, ic := range info.Computes {
		inferenceComputes[i] = responses.InferenceCompute{
			Library: ic.Library,
			Variant: ic.Variant,
			Compute: ic.Compute,
			Driver:  ic.Driver,
			Name:    ic.Name,
			VRAM:    ic.VRAM,
		}
	}

	response := responses.InferenceComputeResponse{
		InferenceComputes:    inferenceComputes,
		DefaultContextLength: info.DefaultContextLength,
	}

	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(response)
}

// userAgent identifies the app to the model server it runs.
func userAgent() string {
	v := version.Version
	if v != "" && v[0] != 'v' {
		v = "v" + v
	}
	return fmt.Sprintf("kafila/%s (%s %s) app/%s Go/%s",
		v,
		runtime.GOARCH,
		runtime.GOOS,
		v,
		runtime.Version(),
	)
}

// isImageAttachment checks if a filename is an image file
func isImageAttachment(filename string) bool {
	ext := strings.ToLower(filename)
	return strings.HasSuffix(ext, ".png") || strings.HasSuffix(ext, ".jpg") || strings.HasSuffix(ext, ".jpeg") || strings.HasSuffix(ext, ".webp")
}

// ptr is a convenience function for &literal
func ptr[T any](v T) *T { return &v }

// buildChatRequest converts store.Chat to api.ChatRequest
func (s *Server) buildChatRequest(chat *store.Chat, model string, think any) (*api.ChatRequest, error) {
	var msgs []api.Message
	for _, m := range chat.Messages {
		// Skip empty messages if present
		if m.Content == "" && m.Thinking == "" && len(m.ToolCalls) == 0 && len(m.Attachments) == 0 {
			continue
		}

		apiMsg := api.Message{Role: m.Role, Thinking: m.Thinking}

		sb := strings.Builder{}
		sb.WriteString(m.Content)

		var images []api.ImageData
		if m.Role == "user" && len(m.Attachments) > 0 {
			for _, a := range m.Attachments {
				if isImageAttachment(a.Filename) {
					images = append(images, api.ImageData(a.Data))
				} else {
					content := convertBytesToText(a.Data, a.Filename)
					sb.WriteString(fmt.Sprintf("\n--- File: %s ---\n%s\n--- End of %s ---",
						a.Filename, content, a.Filename))
				}
			}
		}

		apiMsg.Content = sb.String()
		apiMsg.Images = images

		switch m.Role {
		case "assistant":
			if len(m.ToolCalls) > 0 {
				var toolCalls []api.ToolCall
				for _, tc := range m.ToolCalls {
					var args api.ToolCallFunctionArguments
					if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
						s.log().Error("failed to parse tool call arguments", "error", err, "function_name", tc.Function.Name, "arguments", tc.Function.Arguments)
						continue
					}

					toolCalls = append(toolCalls, api.ToolCall{
						Function: api.ToolCallFunction{
							Name:      tc.Function.Name,
							Arguments: args,
						},
					})
				}
				apiMsg.ToolCalls = toolCalls
			}
		case "tool":
			apiMsg.Role = "tool"
			apiMsg.Content = m.Content
			apiMsg.ToolName = m.ToolName
		case "user", "system":
			// User and system messages are handled normally
		default:
			// Log unknown roles but still include them
			s.log().Debug("unknown message role", "role", m.Role)
		}

		msgs = append(msgs, apiMsg)
	}

	// Thinking turned off is said as false, not left out: a model that
	// thinks unless told otherwise, as Qwen3 does, would think anyway.
	var thinkValue *api.ThinkValue
	switch v := think.(type) {
	case bool:
		thinkValue = &api.ThinkValue{Value: v}
	case string:
		switch v {
		case "":
		case "none":
			thinkValue = &api.ThinkValue{Value: false}
		default:
			thinkValue = &api.ThinkValue{Value: v}
		}
	}

	req := &api.ChatRequest{
		Model:    model,
		Messages: msgs,
		Stream:   ptr(true),
		Think:    thinkValue,
	}

	return req, nil
}

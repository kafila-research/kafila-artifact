//go:build windows || darwin || linux

package ui

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/app/models"
	"github.com/ollama/ollama/app/session"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/types/not"
	"github.com/ollama/ollama/app/ui/responses"
	"github.com/ollama/ollama/x/cluster/control"
)

// problemError is a refusal with the status and body the UI acts on.
type problemError struct {
	status  int
	problem responses.Problem
}

func (e *problemError) Error() string { return e.problem.Error }

func problem(status int, code, format string, args ...any) *problemError {
	return &problemError{status: status, problem: responses.Problem{Error: fmt.Sprintf(format, args...), Code: code}}
}

func writeJSON(w http.ResponseWriter, status int, v any) error {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	return json.NewEncoder(w).Encode(v)
}

func decode(r *http.Request, v any) error {
	if err := json.NewDecoder(r.Body).Decode(v); err != nil {
		return problem(http.StatusBadRequest, "bad_request", "The request could not be read.")
	}
	return nil
}

// getMachine is what this computer can do in a group.
// GET /api/v1/machine; POST /api/v1/machine/refresh finds out again.
func (s *Server) getMachine(w http.ResponseWriter, r *http.Request) error {
	m, err := s.Sessions.Machine(r.Context(), r.Method == http.MethodPost)
	if err != nil {
		return err
	}
	settings, _ := s.Store.Settings()
	return writeJSON(w, http.StatusOK, responses.MachineResponse{Machine: m, DeviceName: cmp.Or(settings.DeviceName, session.DeviceName())})
}

// listSessions is every session this computer has been in, newest first.
// GET /api/v1/sessions
func (s *Server) listSessions(w http.ResponseWriter, r *http.Request) error {
	all, err := s.Store.Sessions()
	if err != nil {
		return err
	}
	out := make([]responses.SessionInfo, 0, len(all))
	for _, sess := range all {
		out = append(out, s.sessionInfo(sess))
	}
	return writeJSON(w, http.StatusOK, responses.SessionsResponse{Sessions: out})
}

// getSession is one session. GET /api/v1/sessions/{id}
func (s *Server) getSession(w http.ResponseWriter, r *http.Request) error {
	sess, err := s.Store.Session(r.PathValue("id"))
	if err != nil {
		return sessionNotFound(err)
	}
	return writeJSON(w, http.StatusOK, s.sessionInfo(*sess))
}

func (s *Server) sessionInfo(sess store.Session) responses.SessionInfo {
	info := responses.SessionInfo{Session: sess}
	if snap, events, ok := s.Sessions.Snapshot(sess.ID); ok {
		info.Live, info.Snapshot, info.Events = true, &snap, events
	} else if sess.Snapshot != "" {
		var snap control.Snapshot
		if json.Unmarshal([]byte(sess.Snapshot), &snap) == nil {
			info.Snapshot = &snap
		}
	}
	return info
}

func sessionNotFound(err error) error {
	if errors.Is(err, not.Found) {
		return problem(http.StatusNotFound, "not_found", "There is no such group.")
	}
	return err
}

// createSession starts a group or joins one. POST /api/v1/sessions
func (s *Server) createSession(w http.ResponseWriter, r *http.Request) error {
	var req responses.CreateSessionRequest
	if err := decode(r, &req); err != nil {
		return err
	}

	var sess store.Session
	var err error
	switch req.Role {
	case string(control.RoleHost):
		name := strings.TrimSpace(req.Name)
		if name == "" {
			return problem(http.StatusBadRequest, "name_required", "A group needs a name.")
		}
		sess, err = s.Sessions.Host(r.Context(), name)
	case string(control.RoleMember):
		code, codeErr := session.NormalizeCode(req.Code)
		if codeErr != nil {
			p := problem(http.StatusBadRequest, "invalid_code", "%s", codeProblem(codeErr))
			var bad *session.InvalidCodeError
			if errors.As(codeErr, &bad) && bad.Cell >= 0 {
				p.problem.At = &bad.Cell
			}
			return p
		}
		sess, err = s.Sessions.Join(r.Context(), code)
	default:
		return problem(http.StatusBadRequest, "bad_request", "A group is started as host or joined as member.")
	}

	var live *session.LiveError
	var unsupported *session.UnsupportedError
	switch {
	case errors.As(err, &live):
		p := problem(http.StatusConflict, "live_session_exists", "This computer is already in a group. End it first.")
		p.problem.SessionID = live.ID
		return p
	case errors.As(err, &unsupported):
		p := problem(http.StatusUnprocessableEntity, "device_unsupported", "%s", unsupported.Machine.Reason)
		p.problem.Machine = &unsupported.Machine
		return p
	case err != nil:
		return err
	}
	return writeJSON(w, http.StatusCreated, s.sessionInfo(sess))
}

// codeProblem says what is wrong with a typed code in words for the person
// who typed it.
func codeProblem(err error) string {
	var bad *session.InvalidCodeError
	if !errors.As(err, &bad) {
		return "That is not a group code."
	}
	if bad.Cell >= 0 {
		return fmt.Sprintf("Character %d cannot be in a code. Codes use the letters a to z and the digits 2 to 7.", bad.Cell+1)
	}
	return "A code is 8 characters, like AB3K-7XQ2."
}

// sessionAction asks a running group to load, wait, switch or end.
// POST /api/v1/sessions/{id}/actions
func (s *Server) sessionAction(w http.ResponseWriter, r *http.Request) error {
	id := r.PathValue("id")
	var req responses.SessionActionRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	op := control.Action(req.Op)
	if req.Context != 0 && !slices.Contains(control.ContextTiers, req.Context) {
		return problem(http.StatusBadRequest, "invalid_context", "That isn't a conversation length a group can plan for.")
	}
	var err error
	if op == control.ActionEnd {
		err = s.Sessions.End(id)
	} else {
		err = s.Sessions.Command(id, control.Command{Op: op, Model: req.Model, Context: req.Context})
	}
	switch {
	case errors.Is(err, session.ErrNotLive):
		return problem(http.StatusConflict, "not_live", "The group is not running.")
	case errors.Is(err, session.ErrNotOffered):
		return problem(http.StatusConflict, "not_offered", "The group cannot do that right now.")
	case err != nil:
		return err
	}
	w.WriteHeader(http.StatusAccepted)
	return nil
}

// deleteSession deletes a group that has ended, and every chat held in it.
// DELETE /api/v1/sessions/{id}
func (s *Server) deleteSession(w http.ResponseWriter, r *http.Request) error {
	id := r.PathValue("id")
	if _, _, live := s.Sessions.Snapshot(id); live {
		return problem(http.StatusConflict, "live", "End the group before deleting it.")
	}
	chats, err := s.Store.Chats()
	if err != nil {
		return err
	}
	if err := s.Store.DeleteSession(id); err != nil {
		return sessionNotFound(err)
	}
	// The chats went with it; their images are files, and go too.
	for _, c := range chats {
		if c.SessionID == id {
			_ = os.RemoveAll(filepath.Join(s.Store.ImgDir(), c.ID))
		}
	}
	if err := os.RemoveAll(s.Layout.Session(id)); err != nil {
		s.log().Warn("could not delete the group's files", "session", id, "error", err)
	}
	w.WriteHeader(http.StatusNoContent)
	return nil
}

// sessionEvents streams a group's updates as server-sent events: its state
// first, then each change, until it ends. GET /api/v1/sessions/{id}/events
func (s *Server) sessionEvents(w http.ResponseWriter, r *http.Request) error {
	id := r.PathValue("id")
	sess, err := s.Store.Session(id)
	if err != nil {
		return sessionNotFound(err)
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		return errors.New("streaming not supported")
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	send := func(event string, v any) error {
		b, err := json.Marshal(v)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b); err != nil {
			return err
		}
		flusher.Flush()
		return nil
	}

	// Watched before the state is read, so that nothing happens between.
	updates, stop := s.Sessions.Watch(id)
	defer stop()

	info := s.sessionInfo(*sess)
	if !info.Live {
		return send("ended", info.Session)
	}
	if info.Snapshot != nil {
		if err := send("snapshot", info.Snapshot); err != nil {
			return nil
		}
	}
	for _, e := range info.Events {
		if err := send("event", e); err != nil {
			return nil
		}
	}

	keepAlive := time.NewTicker(15 * time.Second)
	defer keepAlive.Stop()
	for {
		select {
		case <-r.Context().Done():
			return nil
		case <-keepAlive.C:
			if _, err := fmt.Fprint(w, ": keep-alive\n\n"); err != nil {
				return nil
			}
			flusher.Flush()
		case u, ok := <-updates:
			if !ok {
				return nil
			}
			var err error
			switch {
			case u.Snapshot != nil:
				err = send("snapshot", u.Snapshot)
			case u.Event != nil:
				err = send("event", u.Event)
			case u.Ended != nil:
				_ = send("ended", u.Ended)
				return nil
			}
			if err != nil {
				return nil
			}
		}
	}
}

// checkRendezvous reports whether a rendezvous answers at an address.
// POST /api/v1/rendezvous/check
func (s *Server) checkRendezvous(w http.ResponseWriter, r *http.Request) error {
	var req responses.RendezvousCheckRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	address := strings.TrimSpace(req.Address)
	if _, _, err := net.SplitHostPort(address); err != nil {
		return writeJSON(w, http.StatusOK, responses.RendezvousCheckResponse{Error: "An address is a host and a port, like rendezvous.example.com:443."})
	}
	ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
	defer cancel()
	conn, err := (&net.Dialer{}).DialContext(ctx, "tcp", address)
	if err != nil {
		return writeJSON(w, http.StatusOK, responses.RendezvousCheckResponse{Error: "Nothing answered at that address."})
	}
	conn.Close()
	return writeJSON(w, http.StatusOK, responses.RendezvousCheckResponse{OK: true})
}

// listModels is the catalogue as this computer sees it. GET /api/v1/models
func (s *Server) listModels(w http.ResponseWriter, r *http.Request) error {
	return writeJSON(w, http.StatusOK, responses.CatalogueResponse{Models: s.Models.List()})
}

// pullModel starts downloading a model. POST /api/v1/models/{name}/pull
func (s *Server) pullModel(w http.ResponseWriter, r *http.Request) error {
	switch err := s.Models.Pull(r.PathValue("name")); {
	case errors.Is(err, models.ErrUnknown):
		return problem(http.StatusNotFound, "not_found", "There is no such model.")
	case errors.Is(err, models.ErrPulling):
		return problem(http.StatusConflict, "pulling", "That model is already downloading.")
	case err != nil:
		return err
	}
	w.WriteHeader(http.StatusAccepted)
	return nil
}

// cancelPull stops a download. DELETE /api/v1/models/{name}/pull
func (s *Server) cancelPull(w http.ResponseWriter, r *http.Request) error {
	s.Models.Cancel(r.PathValue("name"))
	w.WriteHeader(http.StatusNoContent)
	return nil
}

// deleteModel deletes a downloaded model. DELETE /api/v1/models/{name}
func (s *Server) deleteModel(w http.ResponseWriter, r *http.Request) error {
	if err := s.Models.Delete(r.Context(), r.PathValue("name")); errors.Is(err, models.ErrUnknown) {
		return problem(http.StatusNotFound, "not_found", "There is no such model.")
	} else if err != nil {
		return err
	}
	w.WriteHeader(http.StatusNoContent)
	return nil
}

// sessionBusy reports whether a group is using this computer's GPU, which a
// model run here alone would compete with for its memory.
func (s *Server) sessionBusy() bool {
	for _, id := range s.Sessions.Live() {
		snap, _, ok := s.Sessions.Snapshot(id)
		if !ok {
			continue
		}
		switch snap.State {
		case control.StateFetching, control.StateLoading, control.StateServing, control.StateDegraded:
			return true
		}
	}
	return false
}

// allowedHost reports whether a request was addressed to this computer by a
// name that can only mean it. A page elsewhere that points its own name at
// 127.0.0.1 would otherwise reach the app's API from a browser.
func allowedHost(host string) bool {
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	host = strings.Trim(host, "[]")
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

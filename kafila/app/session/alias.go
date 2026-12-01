package session

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// A session is chatted with through the model server, which knows it by an
// alias registered against the address its runner serves on
// (server/remote_runner.go). The alias names the session and the model, so
// that a session that switches model is a different model to the server.

// aliasFor is what the model server calls session id running model.
func aliasFor(id, model string) string {
	suffix := strings.ReplaceAll(id, "-", "")
	if len(suffix) > 8 {
		suffix = suffix[len(suffix)-8:]
	}
	return fmt.Sprintf("kafila/%s:s-%s", model, suffix)
}

// registrar registers sessions with the model server.
type registrar struct {
	base   string // the model server, as http://127.0.0.1:11535
	client *http.Client
}

type remoteRunnerRequest struct {
	Name  string `json:"name"`
	Model string `json:"model,omitempty"`
	Base  string `json:"base,omitempty"`
}

// register has the model server send chats for alias to serveAddr, the
// loopback address the session's runner serves model on. Registering again
// is harmless, and is how a restarted model server learns of it again.
func (r *registrar) register(ctx context.Context, alias, model, serveAddr string) error {
	return r.call(ctx, http.MethodPost, remoteRunnerRequest{Name: alias, Model: model, Base: "http://" + serveAddr})
}

// deregister tells the model server the alias has gone.
func (r *registrar) deregister(ctx context.Context, alias string) error {
	return r.call(ctx, http.MethodDelete, remoteRunnerRequest{Name: alias})
}

func (r *registrar) call(ctx context.Context, method string, body remoteRunnerRequest) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	b, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, method, r.base+"/api/experimental/remote-runner", bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.client.Do(req)
	if err != nil {
		return fmt.Errorf("reach the model server: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK && !(method == http.MethodDelete && resp.StatusCode == http.StatusNotFound) {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return fmt.Errorf("the model server refused %s: %s", body.Name, strings.TrimSpace(string(msg)))
	}
	return nil
}

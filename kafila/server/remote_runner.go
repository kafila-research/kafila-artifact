package server

import (
	"fmt"
	"net"
	"net/http"
	"net/url"
	"sync"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster/catalogue"
)

// Remote runners: models served by runners this server did not start.
//
// A Kafila session runs one model across several machines, and its head
// answers on this machine at a loopback address the session reports. The
// desktop app registers that address here under a name of the app's choosing,
// such as kafila/qwen3-8b:s-ab3k7xq2, and from then on the name is a model
// like any other: /api/chat renders its prompts with the model's own template
// and reads its replies with the model's own parser, so thinking and tool
// calls work as they do for a model held here, while the tokens come from the
// session.
//
// The registry lives in memory only. The app registers a session again before
// each chat, which also covers this server having restarted in between.
//
// It exists only with OLLAMA_EXPERIMENT=remote-runner.

// remoteRunnerNamespace is the namespace every remote runner's name is in, so
// that one can never stand in for a model pulled from a registry.
const remoteRunnerNamespace = "kafila"

func remoteRunnersEnabled() bool { return experimentEnabled("remote-runner") }

// RemoteRunnerRequest registers, or with only Name removes, a remote runner.
type RemoteRunnerRequest struct {
	// Name is what the model is called here, in the kafila namespace.
	Name string `json:"name"`

	// Model is the catalogue model the runner serves, whose template and
	// parser its chats use.
	Model string `json:"model,omitempty"`

	// Base is where the runner answers, such as http://127.0.0.1:52374. It
	// must be on this machine.
	Base string `json:"base,omitempty"`
}

type remoteRunner struct {
	name  model.Name
	entry catalogue.Model
	base  string
}

type remoteRunnerRegistry struct {
	mu     sync.RWMutex
	byName map[string]remoteRunner
}

// remoteRunners is package-level because GetModel is: every path that looks a
// model up by name finds a remote runner the same way it finds one on disk.
var remoteRunners = &remoteRunnerRegistry{byName: map[string]remoteRunner{}}

func (r *remoteRunnerRegistry) get(name model.Name) (remoteRunner, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	rr, ok := r.byName[name.String()]
	return rr, ok
}

// put registers rr, and returns what it replaced.
func (r *remoteRunnerRegistry) put(rr remoteRunner) (remoteRunner, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	old, ok := r.byName[rr.name.String()]
	r.byName[rr.name.String()] = rr
	return old, ok
}

func (r *remoteRunnerRegistry) remove(name model.Name) (remoteRunner, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	old, ok := r.byName[name.String()]
	delete(r.byName, name.String())
	return old, ok
}

// parseRemoteRunnerName checks a name is one a remote runner may have.
func parseRemoteRunnerName(s string) (model.Name, error) {
	n := model.ParseName(s)
	if !n.IsValid() {
		return model.Name{}, fmt.Errorf("%q is not a model name", s)
	}
	if n.Namespace != remoteRunnerNamespace {
		return model.Name{}, fmt.Errorf("a remote runner's name must be in the %s namespace, as in %s/qwen3-8b:s-ab3k7xq2", remoteRunnerNamespace, remoteRunnerNamespace)
	}
	return n, nil
}

// checkLoopback accepts only a runner on this machine, named by address: a
// session's head answers on loopback, and this server sending prompts
// anywhere else would be the one thing a remote runner must never do.
func checkLoopback(base string) (string, error) {
	u, err := url.Parse(base)
	if err != nil || u.Scheme != "http" || u.Host == "" || (u.Path != "" && u.Path != "/") || u.RawQuery != "" {
		return "", fmt.Errorf("%q is not a runner address like http://127.0.0.1:52374", base)
	}
	ip := net.ParseIP(u.Hostname())
	if ip == nil || !ip.IsLoopback() || u.Port() == "" {
		return "", fmt.Errorf("%q is not on this machine: a runner must be at a loopback address with a port", base)
	}
	return "http://" + u.Host, nil
}

func (rr remoteRunner) model() (*Model, error) {
	src, err := rr.entry.ChatTemplate()
	if err != nil {
		return nil, err
	}
	tmpl, err := template.Parse(src)
	if err != nil {
		return nil, fmt.Errorf("%s's template does not parse: %w", rr.entry.Name, err)
	}
	return &Model{
		Name:      rr.name.String(),
		ShortName: rr.name.DisplayShortest(),
		// The address is part of the digest, so a session that moves is a
		// different runner to the scheduler rather than a stale one.
		Digest: "remote-runner:" + rr.name.String() + "@" + rr.base,
		Config: model.ConfigV2{
			ModelFormat:  "safetensors",
			Architecture: rr.entry.Architecture,
			Parser:       rr.entry.Parser,
			Capabilities: []string{string(model.CapabilityCompletion)},
			ContextLen:   rr.entry.Context,
		},
		Template:      tmpl,
		HasGoTemplate: true,
		RemoteRunner:  rr.base,
	}, nil
}

// isRemoteRunner reports whether n is registered as a remote runner, whose
// model is built on each lookup rather than read from disk, and so is not
// for the caches of what is on disk.
func isRemoteRunner(n model.Name) bool {
	if !remoteRunnersEnabled() {
		return false
	}
	_, ok := remoteRunners.get(n)
	return ok
}

// remoteRunnerModel is the model a registered name resolves to.
func remoteRunnerModel(name string) (*Model, bool, error) {
	n := model.ParseName(name)
	if !n.IsValid() {
		return nil, false, nil
	}
	rr, ok := remoteRunners.get(n)
	if !ok {
		return nil, false, nil
	}
	m, err := rr.model()
	return m, true, err
}

// RegisterRemoteRunnerHandler registers a remote runner, replacing any of the
// same name. POST /api/experimental/remote-runner.
func (s *Server) RegisterRemoteRunnerHandler(c *gin.Context) {
	var req RemoteRunnerRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "the request is not a remote runner"})
		return
	}
	rr, err := checkRemoteRunner(req)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if old, ok := remoteRunners.put(rr); ok && old.base != rr.base {
		s.expireRemoteRunner(old)
	}
	c.JSON(http.StatusOK, gin.H{"name": rr.name.DisplayShortest()})
}

// DeleteRemoteRunnerHandler removes a remote runner.
// DELETE /api/experimental/remote-runner.
func (s *Server) DeleteRemoteRunnerHandler(c *gin.Context) {
	var req RemoteRunnerRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "the request names no remote runner"})
		return
	}
	n, err := parseRemoteRunnerName(req.Name)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	old, ok := remoteRunners.remove(n)
	if !ok {
		c.AbortWithStatusJSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("no remote runner is called %s", n.DisplayShortest())})
		return
	}
	s.expireRemoteRunner(old)
	c.Status(http.StatusOK)
}

func checkRemoteRunner(req RemoteRunnerRequest) (remoteRunner, error) {
	n, err := parseRemoteRunnerName(req.Name)
	if err != nil {
		return remoteRunner{}, err
	}
	entry, ok := catalogue.ByName(req.Model)
	if !ok {
		return remoteRunner{}, fmt.Errorf("%q is not a catalogue model", req.Model)
	}
	base, err := checkLoopback(req.Base)
	if err != nil {
		return remoteRunner{}, err
	}
	return remoteRunner{name: n, entry: entry, base: base}, nil
}

// expireRemoteRunner lets go of any client the scheduler holds for a remote
// runner that has gone or moved, so the next request finds the new one.
func (s *Server) expireRemoteRunner(rr remoteRunner) {
	if s.sched == nil {
		return
	}
	if m, err := rr.model(); err == nil {
		s.sched.expireRunner(m)
	}
}

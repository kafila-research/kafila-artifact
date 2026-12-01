// Package models is the models the app offers: the Kafila catalogue, which of
// them this computer holds, and fetching the ones it does not.
package models

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"slices"
	"sync"
	"time"

	"github.com/ollama/ollama/x/cluster/catalogue"
)

// CatalogueModel is one catalogue model as this computer sees it.
type CatalogueModel struct {
	Name  string   `json:"name"`
	Title string   `json:"title"`
	Blurb string   `json:"blurb"`
	Tags  []string `json:"tags"`
	Bytes int64    `json:"bytes"`

	// ThinkMode is how the model's thinking is controlled: "toggle" for a
	// model that thinks unless told not to, "none" for one that does not.
	ThinkMode string `json:"think_mode"`

	// Downloaded is whether this computer holds the whole model, to run on
	// its own.
	Downloaded bool `json:"downloaded"`

	// FitsHere is whether this computer alone has the memory to run it.
	FitsHere bool `json:"fits_here"`

	// Pull is the download in progress, or the one that last failed.
	Pull *Progress `json:"pull,omitempty"`
}

// Progress is how far a download has got.
type Progress struct {
	Bytes int64  `json:"bytes"`
	Want  int64  `json:"want"`
	Error string `json:"error,omitempty"`
}

var (
	// ErrUnknown is a model the catalogue does not have.
	ErrUnknown = errors.New("models: the catalogue has no such model")

	// ErrPulling is a model already being downloaded.
	ErrPulling = errors.New("models: already downloading")
)

// Manager keeps the catalogue's downloads.
type Manager struct {
	// Dir is where models are kept.
	Dir func() string

	// WorkingSet is how much graphics memory this computer has for a model,
	// and Context the longest prompt it is to be run with; together they
	// decide what fits here.
	WorkingSet func() int64
	Context    func() int

	// ModelServer is where the model server answers, which deletes models so
	// that tensors shared with another model are kept.
	ModelServer string

	// fetch fetches a whole model; nil is the catalogue's own.
	fetch func(ctx context.Context, m catalogue.Model, report func(catalogue.Progress)) (string, error)

	// dirMu serialises downloads, since each points the catalogue at the
	// models directory through the process's OLLAMA_MODELS.
	dirMu sync.Mutex

	mu    sync.Mutex
	pulls map[string]*pull
}

type pull struct {
	progress Progress
	cancel   context.CancelFunc
	done     bool
}

// List is the catalogue, smallest model first, as this computer sees it.
func (m *Manager) List() []CatalogueModel {
	ws, ctxLen := int64(0), 8192
	if m.WorkingSet != nil {
		ws = m.WorkingSet()
	}
	if m.Context != nil && m.Context() > 0 {
		ctxLen = m.Context()
	}

	var out []CatalogueModel
	for _, entry := range catalogue.All() {
		model := CatalogueModel{
			Name: entry.Name, Title: entry.Title, Blurb: entry.Blurb, Tags: slices.Clone(entry.Tags),
			Bytes: entry.TotalBytes, ThinkMode: thinkMode(entry),
		}
		if model.Tags == nil {
			model.Tags = []string{}
		}
		if ws > 0 {
			_, model.FitsHere = catalogue.Feasible(entry, []catalogue.Machine{{Name: "here", Usable: ws}}, ctxLen, 1)
		}
		model.Downloaded = catalogue.HeldIn(m.Dir(), entry.Name)
		m.mu.Lock()
		if p, ok := m.pulls[entry.Name]; ok {
			progress := p.progress
			model.Pull = &progress
		}
		m.mu.Unlock()
		out = append(out, model)
	}
	return out
}

func thinkMode(entry catalogue.Model) string {
	if slices.Contains(entry.Tags, catalogue.TagThinks) {
		return "toggle"
	}
	return "none"
}

// Pull starts downloading a model in the background. List shows how far it
// has got; Cancel stops it.
func (m *Manager) Pull(name string) error {
	entry, ok := catalogue.ByName(name)
	if !ok {
		return ErrUnknown
	}
	m.mu.Lock()
	if m.pulls == nil {
		m.pulls = map[string]*pull{}
	}
	if p, ok := m.pulls[name]; ok && !p.done {
		m.mu.Unlock()
		return ErrPulling
	}
	ctx, cancel := context.WithCancel(context.Background())
	p := &pull{cancel: cancel, progress: Progress{Want: entry.TotalBytes}}
	m.pulls[name] = p
	m.mu.Unlock()

	fetch := m.fetch
	if fetch == nil {
		fetch = catalogue.FetchModel
	}
	go func() {
		defer cancel()
		// The catalogue finds its store through OLLAMA_MODELS, which must
		// never be left to default: that default is another program's
		// models. The directory is fixed for the whole download, since one
		// that moved half way would leave half a model in each place.
		m.dirMu.Lock()
		err := os.Setenv("OLLAMA_MODELS", m.Dir())
		if err == nil {
			_, err = fetch(ctx, entry, func(pr catalogue.Progress) {
				m.mu.Lock()
				p.progress.Bytes, p.progress.Want = pr.Bytes, max(pr.Want, p.progress.Want)
				m.mu.Unlock()
			})
		}
		m.dirMu.Unlock()

		m.mu.Lock()
		defer m.mu.Unlock()
		p.done = true
		switch {
		case err == nil:
			delete(m.pulls, name)
			slog.Info("model downloaded", "model", name)
		case errors.Is(err, context.Canceled):
			delete(m.pulls, name)
		default:
			p.progress.Error = err.Error()
			slog.Warn("model download failed", "model", name, "error", err)
		}
	}()
	return nil
}

// Cancel stops a download.
func (m *Manager) Cancel(name string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if p, ok := m.pulls[name]; ok {
		p.cancel()
	}
}

// Delete deletes a downloaded model through the model server, which keeps any
// tensor another model or a session's shard still uses.
func (m *Manager) Delete(ctx context.Context, name string) error {
	if _, ok := catalogue.ByName(name); !ok {
		return ErrUnknown
	}
	body, _ := json.Marshal(map[string]string{"model": name})
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, m.ModelServer+"/api/delete", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("reach the model server: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return fmt.Errorf("delete %s: %s", name, bytes.TrimSpace(msg))
	}
	m.mu.Lock()
	delete(m.pulls, name)
	m.mu.Unlock()
	return nil
}

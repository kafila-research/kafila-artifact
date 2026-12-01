package models

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/catalogue"
)

func find(t *testing.T, list []CatalogueModel, name string) CatalogueModel {
	t.Helper()
	for _, m := range list {
		if m.Name == name {
			return m
		}
	}
	t.Fatalf("%s is not listed", name)
	return CatalogueModel{}
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// holdManifest writes the manifest a finished download leaves, which is how
// a model is known to be here.
func holdManifest(t *testing.T, dir, name string) {
	t.Helper()
	path := filepath.Join(dir, "manifests", "registry.ollama.ai", "library", name, "latest")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestListShowsWhatIsHereAndWhatFits(t *testing.T) {
	dir := t.TempDir()
	holdManifest(t, dir, "qwen3-0.6b")
	m := &Manager{Dir: func() string { return dir }, WorkingSet: func() int64 { return 12 << 30 }}

	list := m.List()
	if len(list) != len(catalogue.All()) {
		t.Fatalf("listed %d of %d", len(list), len(catalogue.All()))
	}
	small := find(t, list, "qwen3-0.6b")
	if !small.Downloaded || !small.FitsHere || small.Title != "Qwen3 0.6B" || small.ThinkMode != "toggle" {
		t.Fatalf("qwen3-0.6b = %+v", small)
	}
	if big := find(t, list, "llama-3.3-70b"); big.Downloaded || big.FitsHere || big.ThinkMode != "none" {
		t.Fatalf("llama-3.3-70b = %+v", big)
	}
}

func TestADownloadReportsProgressAndFinishes(t *testing.T) {
	dir := t.TempDir()
	release := make(chan struct{})
	var sawDir string
	m := &Manager{Dir: func() string { return dir }}
	m.fetch = func(ctx context.Context, e catalogue.Model, report func(catalogue.Progress)) (string, error) {
		sawDir = os.Getenv("OLLAMA_MODELS")
		report(catalogue.Progress{Bytes: 100, Want: e.TotalBytes})
		<-release
		holdManifest(t, dir, e.Name)
		return e.Name, nil
	}

	if err := m.Pull("qwen3-0.6b"); err != nil {
		t.Fatal(err)
	}
	eventually(t, "progress", func() bool {
		p := find(t, m.List(), "qwen3-0.6b").Pull
		return p != nil && p.Bytes == 100
	})
	if err := m.Pull("qwen3-0.6b"); !errors.Is(err, ErrPulling) {
		t.Fatalf("a second download of the same model: %v", err)
	}
	close(release)
	eventually(t, "the download to finish", func() bool {
		got := find(t, m.List(), "qwen3-0.6b")
		return got.Downloaded && got.Pull == nil
	})
	if sawDir != dir {
		t.Fatalf("downloaded into %q, want the app's models directory %q", sawDir, dir)
	}
	if err := m.Pull("gpt-5"); !errors.Is(err, ErrUnknown) {
		t.Fatalf("downloading a model the catalogue lacks: %v", err)
	}
}

func TestAFailedDownloadSaysWhy(t *testing.T) {
	dir := t.TempDir()
	m := &Manager{Dir: func() string { return dir }}
	m.fetch = func(context.Context, catalogue.Model, func(catalogue.Progress)) (string, error) {
		return "", errors.New("huggingface.co: 503")
	}
	if err := m.Pull("qwen3-8b"); err != nil {
		t.Fatal(err)
	}
	eventually(t, "the failure", func() bool {
		p := find(t, m.List(), "qwen3-8b").Pull
		return p != nil && p.Error != ""
	})
	// Trying again is allowed once it has failed.
	if err := m.Pull("qwen3-8b"); err != nil {
		t.Fatalf("retrying a failed download: %v", err)
	}
}

func TestACancelledDownloadIsForgotten(t *testing.T) {
	dir := t.TempDir()
	m := &Manager{Dir: func() string { return dir }}
	m.fetch = func(ctx context.Context, _ catalogue.Model, _ func(catalogue.Progress)) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	}
	if err := m.Pull("qwen3-4b"); err != nil {
		t.Fatal(err)
	}
	m.Cancel("qwen3-4b")
	eventually(t, "the download to go", func() bool { return find(t, m.List(), "qwen3-4b").Pull == nil })
}

func TestDeleteGoesThroughTheModelServer(t *testing.T) {
	var deleted string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]string
		_ = json.NewDecoder(r.Body).Decode(&req)
		if r.Method != http.MethodDelete || r.URL.Path != "/api/delete" {
			http.Error(w, "wrong call", http.StatusBadRequest)
			return
		}
		deleted = req["model"]
	}))
	defer srv.Close()
	m := &Manager{Dir: func() string { return t.TempDir() }, ModelServer: srv.URL}
	if err := m.Delete(context.Background(), "qwen3-8b"); err != nil || deleted != "qwen3-8b" {
		t.Fatalf("deleted %q, %v", deleted, err)
	}
	if err := m.Delete(context.Background(), "gpt-5"); !errors.Is(err, ErrUnknown) {
		t.Fatalf("deleting a model the catalogue lacks: %v", err)
	}
}

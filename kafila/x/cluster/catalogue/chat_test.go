package catalogue

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/x/imagegen/manifest"
)

// Every model can be chatted with and shown to a person: it has a title and a
// blurb, a template the model server can parse, and a parser it knows.
func TestEveryModelIsChatReady(t *testing.T) {
	for _, m := range All() {
		t.Run(m.Name, func(t *testing.T) {
			if m.Title == "" || m.Blurb == "" {
				t.Errorf("title %q, blurb %q: a person choosing a model sees both", m.Title, m.Blurb)
			}
			src, err := m.ChatTemplate()
			if err != nil {
				t.Fatal(err)
			}
			if _, err := template.Parse(src); err != nil {
				t.Fatalf("template %s does not parse: %v", m.Template, err)
			}
			if m.Parser != "" && parsers.ParserForName(m.Parser) == nil {
				t.Fatalf("parser %q is not one the model server has", m.Parser)
			}
			if thinks := contains(m.Tags, TagThinks); thinks {
				p := parsers.ParserForName(m.Parser)
				if p == nil || !p.HasThinkingSupport() {
					t.Fatalf("tagged %q, but parser %q cannot read thinking", TagThinks, m.Parser)
				}
			}
		})
	}
}

func contains(tags []string, tag string) bool {
	for _, t := range tags {
		if t == tag {
			return true
		}
	}
	return false
}

func render(t *testing.T, name string, v template.Values) string {
	t.Helper()
	m, ok := ByName(name)
	if !ok {
		t.Fatalf("%s is not in the catalogue", name)
	}
	src, err := m.ChatTemplate()
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := template.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if err := tmpl.Execute(&b, v); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

// Qwen3 thinks unless told not to, and being told not to is an empty
// thought written into the prompt, which is how the model was trained to
// read it.
func TestQwen3PromptsThinkUnlessToldNotTo(t *testing.T) {
	msgs := []api.Message{
		{Role: "system", Content: "Answer briefly."},
		{Role: "user", Content: "Name a river."},
		{Role: "assistant", Content: "The Indus."},
		{Role: "user", Content: "Another?"},
	}
	thinking := render(t, "qwen3-8b", template.Values{Messages: msgs})
	want := "<|im_start|>system\nAnswer briefly.<|im_end|>\n" +
		"<|im_start|>user\nName a river.<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n\n</think>\n\nThe Indus.<|im_end|>\n" +
		"<|im_start|>user\nAnother?<|im_end|>\n" +
		"<|im_start|>assistant\n"
	if thinking != want {
		t.Fatalf("thinking prompt:\n%q\nwant:\n%q", thinking, want)
	}

	quiet := render(t, "qwen3-8b", template.Values{Messages: msgs, IsThinkSet: true, Think: false})
	if quiet != want+"<think>\n\n</think>\n\n" {
		t.Fatalf("prompt with thinking off ends %q", quiet[len(want)-20:])
	}
	if told := render(t, "qwen3-8b", template.Values{Messages: msgs, IsThinkSet: true, Think: true}); told != want {
		t.Fatalf("prompt with thinking on differs from the default:\n%q", told)
	}
}

func TestIsShardName(t *testing.T) {
	for name, want := range map[string]bool{
		"qwen3-8b:0-12-head":         true,
		"qwen3-8b:12-24":             true,
		"qwen3-8b:24-36-tail":        true,
		"qwen3-0.6b:0-28-head-tail":  true,
		"qwen3-8b":                   false,
		"qwen3-8b:latest":            false,
		"kafila/qwen3-8b:s-ab3k7xq2": false,
		"qwen3-8b:0-":                false,
	} {
		if got := IsShardName(name); got != want {
			t.Errorf("IsShardName(%q) = %v, want %v", name, got, want)
		}
	}
}

// A fetched model's manifest says how to chat with it: its parser in the
// config, and its template as a layer.
func TestManifestCarriesHowToChat(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	m, _ := ByName("qwen3-0.6b")
	blobDir := manifest.DefaultBlobDir()
	if err := os.MkdirAll(blobDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := writeManifest(m.Name, m, nil, blobDir); err != nil {
		t.Fatal(err)
	}

	raw, err := os.ReadFile(manifestPath(m.Name))
	if err != nil {
		t.Fatal(err)
	}
	var mf manifest.Manifest
	if err := json.Unmarshal(raw, &mf); err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	readBlob(t, blobDir, mf.Config.Digest, &cfg)
	if cfg["parser"] != "qwen3-thinking" || cfg["model_format"] != "safetensors" {
		t.Fatalf("config = %v", cfg)
	}
	if caps, _ := cfg["capabilities"].([]any); len(caps) != 1 || caps[0] != "completion" {
		t.Fatalf("capabilities = %v, want completion", cfg["capabilities"])
	}
	var found bool
	for _, l := range mf.Layers {
		if l.MediaType == MediaTypeTemplate {
			found = true
			b, err := os.ReadFile(filepath.Join(blobDir, blobFile(l.Digest)))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(b), "<|im_start|>") {
				t.Fatalf("template layer holds %q", b)
			}
		}
	}
	if !found {
		t.Fatal("no template layer")
	}
}

func readBlob(t *testing.T, dir, digest string, v any) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, blobFile(digest)))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		t.Fatal(err)
	}
}

// An earlier reply is written as the model produced it: one given an empty
// thought starts with that empty thought, so the next turn's prompt continues
// exactly what a split model's nodes kept and resumes after all of it. A reply
// that did think is written without its thinking, as Qwen advises, and the next
// turn resumes from where the reply starts.
func TestQwen3WritesEarlierRepliesAsTheyWereProduced(t *testing.T) {
	asked := []api.Message{{Role: "user", Content: "Name a river."}}
	prompt := render(t, "qwen3-8b", template.Values{Messages: asked, IsThinkSet: true, Think: false})
	reply := "The Indus."

	next := append(asked,
		api.Message{Role: "assistant", Content: reply},
		api.Message{Role: "user", Content: "Another?"})
	again := render(t, "qwen3-8b", template.Values{Messages: next, IsThinkSet: true, Think: false})
	if !strings.HasPrefix(again, prompt+reply) {
		t.Fatalf("the next turn does not continue the last:\n%q\nshould start\n%q", again, prompt+reply)
	}

	thought := append(asked,
		api.Message{Role: "assistant", Content: reply, Thinking: "Rivers of Asia."},
		api.Message{Role: "user", Content: "Another?"})
	if got := render(t, "qwen3-8b", template.Values{Messages: thought}); strings.Contains(got, "Rivers of Asia") || strings.Contains(got, "<think>") {
		t.Errorf("a reply that thought is written with its thinking:\n%q", got)
	}
}

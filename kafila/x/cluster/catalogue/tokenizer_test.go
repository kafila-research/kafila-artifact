package catalogue

import (
	"context"
	"os"
	"regexp"
	"strings"
	"testing"
)

// The digest is of the mapping alone: the order a file happens to list its
// tokens in, or whether it stores them as a map or as Unigram pairs, does not
// change it, and an added token is part of the vocabulary.
func TestTheTokenizerDigestIsOfTheMappingAlone(t *testing.T) {
	digest := func(s string) string {
		t.Helper()
		d, err := TokenizerDigest(strings.NewReader(s))
		if err != nil {
			t.Fatalf("%s: %v", s, err)
		}
		return d
	}
	bpe := digest(`{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}`)
	if got := digest(`{"model":{"type":"BPE","vocab":{"c":2,"a":0,"b":1},"merges":["a b"]}}`); got != bpe {
		t.Errorf("reordering the vocabulary or changing merges changed the digest: %s, %s", got, bpe)
	}
	if got := digest(`{"model":{"type":"Unigram","vocab":[["a",-1],["b",-2],["c",-3]]}}`); got != bpe {
		t.Errorf("the same mapping as Unigram pairs gave %s, as a map %s", got, bpe)
	}
	if got := digest(`{"model":{"vocab":{"a":0,"b":1}},"added_tokens":[{"id":2,"content":"c"}]}`); got != bpe {
		t.Errorf("an added token is not counted as part of the vocabulary: %s, %s", got, bpe)
	}
	if got := digest(`{"model":{"vocab":{"a":0,"b":2,"c":1}}}`); got == bpe {
		t.Error("two tokens swapping ids left the digest unchanged")
	}
	if _, err := TokenizerDigest(strings.NewReader(`{"model":{"type":"BPE"}}`)); err == nil {
		t.Error("a tokenizer that maps nothing was given a digest")
	}
}

// Every model records its vocabulary, and the families that verify each
// other's tokens are the ones whose digests agree. These were checked against
// every token of every tokenizer.json, 2026-11-25: Gemma 3's configs disagree
// about their size (262,144 against 262,208) and its five tokenizers still map
// every token alike, Gemma 4's does not, and Qwen3-8B agrees with Llama on
// 0.3% of ids.
func TestEveryModelRecordsItsVocabulary(t *testing.T) {
	hex := regexp.MustCompile(`^[0-9a-f]{16}$`)
	for _, m := range All() {
		if !hex.MatchString(m.Tokenizer) {
			t.Errorf("%s records tokenizer %q, want a 16-digit hex digest", m.Name, m.Tokenizer)
		}
	}
	families := [][]string{
		{"llama-3.3-70b", "llama-3.2-1b", "llama-3.2-3b", "llama-3.1-8b"},
		{"qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"},
		{"gemma-3-270m", "gemma-3-1b", "gemma-3-4b", "gemma-3-12b", "gemma-3-27b"},
		{"devstral-2-123b", "ministral-3-3b", "ministral-3-3b-8bit"},
		{"granite-4.0-350m", "granite-4.0-1b"},
		{"gemma-4-31b"},
	}
	byName := func(n string) Model {
		m, ok := ByName(n)
		if !ok {
			t.Fatalf("the catalogue has no %s", n)
		}
		return m
	}
	for i, f := range families {
		for _, n := range f[1:] {
			if !byName(n).SharesVocabulary(byName(f[0])) {
				t.Errorf("%s and %s should share a vocabulary", n, f[0])
			}
		}
		for _, g := range families[i+1:] {
			if byName(f[0]).SharesVocabulary(byName(g[0])) {
				t.Errorf("%s and %s should not share a vocabulary", f[0], g[0])
			}
		}
	}
	if (Model{}).SharesVocabulary(Model{}) {
		t.Error("two models with no recorded vocabulary were taken to share one")
	}
}

// What the catalogue records against what each repository's tokenizer.json
// says today, so an entry cannot drift from its checkpoint unnoticed.
//
//	KAFILA_FETCH=1 go test ./x/cluster/catalogue/ -run TestTheCatalogueVocabulariesAgreeWithTheirRepositories -v
func TestTheCatalogueVocabulariesAgreeWithTheirRepositories(t *testing.T) {
	if os.Getenv("KAFILA_FETCH") == "" {
		t.Skip("set KAFILA_FETCH=1 to fetch from the model host")
	}
	for _, m := range All() {
		repo := m.Repo
		if m.Revision != "" {
			repo += "@" + m.Revision
		}
		got, err := fetchTokenizer(context.Background(), repo)
		if err != nil {
			t.Errorf("%s: %v", m.Name, err)
			continue
		}
		if got != m.Tokenizer {
			t.Errorf("%s: the catalogue records %s, %s's tokenizer.json gives %s", m.Name, m.Tokenizer, repo, got)
		}
	}
}

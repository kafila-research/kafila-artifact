package catalogue

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"
)

// Which vocabulary a model writes in.
//
// A drafter whose tokens are the target's own can be verified token by token
// and can pre-draft while a frame is on the ring; one from another vocabulary
// can still draft, its drafts crossing as text, but only at positions where
// both tokenizers have just finished a token, and never ahead of a verdict
// (modeldraft.go). So the planner needs to know which drafters share the
// target's vocabulary, and nothing in a model's config says so reliably:
// Gemma 3's 4B to 27B configs declare 262,208 tokens and its 1B 262,144,
// yet all five tokenizers map every token string to the same id, while
// Devstral and Ministral 3 share a size and might not have shared a mapping.
//
// So the catalogue records each model's vocabulary as a digest of its
// tokenizer's own mapping, every token string with its id, and two models
// share a vocabulary exactly when their digests agree.

// TokenizerDigest is the digest of the vocabulary a tokenizer.json maps: every
// token, the added ones included, with its id. Merges, normalisation and
// pre-tokenisation are left out on purpose. Two tokenizers that differ there
// but agree on every id still verify each other's tokens; the ones that
// matter here differ in the mapping itself.
func TokenizerDigest(r io.Reader) (string, error) {
	var t struct {
		Model struct {
			Vocab json.RawMessage `json:"vocab"`
		} `json:"model"`
		Added []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
	}
	if err := json.NewDecoder(r).Decode(&t); err != nil {
		return "", fmt.Errorf("catalogue: tokenizer.json will not parse: %w", err)
	}

	ids := map[string]int{}
	switch v := bytes.TrimSpace(t.Model.Vocab); {
	case len(v) == 0 || string(v) == "null":
		// A tokenizer with no vocabulary of its own still has its added
		// tokens, and those alone are what is digested.
	case v[0] == '{':
		// BPE and WordLevel: token to id.
		if err := json.Unmarshal(v, &ids); err != nil {
			return "", fmt.Errorf("catalogue: tokenizer.json vocab will not parse: %w", err)
		}
	case v[0] == '[':
		// Unigram: [token, score] pairs, the id being the position.
		var pairs [][]json.RawMessage
		if err := json.Unmarshal(v, &pairs); err != nil {
			return "", fmt.Errorf("catalogue: tokenizer.json vocab will not parse: %w", err)
		}
		for i, p := range pairs {
			if len(p) == 0 {
				return "", fmt.Errorf("catalogue: tokenizer.json vocab entry %d is empty", i)
			}
			var token string
			if err := json.Unmarshal(p[0], &token); err != nil {
				return "", fmt.Errorf("catalogue: tokenizer.json vocab entry %d: %w", i, err)
			}
			ids[token] = i
		}
	default:
		return "", fmt.Errorf("catalogue: tokenizer.json vocab is neither a map nor a list")
	}
	for _, a := range t.Added {
		ids[a.Content] = a.ID
	}
	if len(ids) == 0 {
		return "", fmt.Errorf("catalogue: tokenizer.json maps no tokens")
	}

	type entry struct {
		id    int
		token string
	}
	entries := make([]entry, 0, len(ids))
	for token, id := range ids {
		entries = append(entries, entry{id, token})
	}
	slices.SortFunc(entries, func(a, b entry) int {
		if a.id != b.id {
			return a.id - b.id
		}
		return strings.Compare(a.token, b.token)
	})
	h := sha256.New()
	for _, e := range entries {
		fmt.Fprintf(h, "%d\t%q\n", e.id, e.token)
	}
	return hex.EncodeToString(h.Sum(nil))[:16], nil
}

// fetchTokenizer is the digest of a repository's tokenizer.json.
func fetchTokenizer(ctx context.Context, repo string) (string, error) {
	body, err := get(ctx, url(repo, "tokenizer.json"), "")
	if err != nil {
		return "", fmt.Errorf("catalogue: %s tokenizer.json: %w", repo, err)
	}
	defer body.Close()
	d, err := TokenizerDigest(body)
	if err != nil {
		return "", fmt.Errorf("catalogue: %s: %w", repo, err)
	}
	return d, nil
}

// SharesVocabulary reports whether two models map every token to the same id,
// as their tokenizers' digests say. A model whose vocabulary was never
// recorded shares it with nothing, since sharing is only ever claimed where
// it was checked.
func (m Model) SharesVocabulary(o Model) bool {
	return m.Tokenizer != "" && m.Tokenizer == o.Tokenizer
}

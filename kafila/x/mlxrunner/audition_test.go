package mlxrunner

import (
	"slices"
	"strings"
	"testing"
)

// words is a toy tokenizer: each word, with the space before it, is a token.
type words struct{ vocab []string }

func (w *words) id(s string) int32 {
	if i := slices.Index(w.vocab, s); i >= 0 {
		return int32(i)
	}
	w.vocab = append(w.vocab, s)
	return int32(len(w.vocab) - 1)
}

func (w *words) Encode(s string, _ bool) []int32 {
	var out []int32
	for i, f := range strings.Fields(s) {
		if i > 0 {
			f = " " + f
		}
		out = append(out, w.id(f))
	}
	return out
}

func (w *words) Decode(ids []int32) string {
	var b strings.Builder
	for _, id := range ids {
		b.WriteString(w.vocab[id])
	}
	return b.String()
}

// halves is another: each word split in two, so its boundaries fall at every
// word end, as the target's do, and in the middle of words, where the target
// has none.
type halves struct{ words }

func (h *halves) Encode(s string, _ bool) []int32 {
	var out []int32
	for i, f := range strings.Fields(s) {
		if i > 0 {
			f = " " + f
		}
		cut := (len(f) + 1) / 2
		out = append(out, h.id(f[:cut]), h.id(f[cut:]))
	}
	return out
}

// A drafter from another family is judged where both have just finished a
// token, and agrees when its next token, carried over as text, begins with the
// target's own choice.
func TestADrafterAcrossVocabulariesIsJudgedAsItsDraftsCross(t *testing.T) {
	target, draft := &words{}, &halves{}
	text := "the cat sat on the mat"
	tokens := target.Encode(text, false) // the | cat | sat | on | the | mat
	own := draft.Encode(text, false)     // t he | c at | s at | o n | t he | m at

	// The target's choice after each of its tokens: right after "the", "cat"
	// and "sat", wrong after "on", and a word after "the" and "mat".
	next := func(s string) int32 { return target.id(s) }
	choices := []int32{next(" cat"), next(" sat"), next(" on"), next(" a"), next(" mat"), next(" .")}

	// The drafter's choice after each of its tokens; only those at word ends
	// are ever judged. After "the" it guesses " c", the start of " cat",
	// which re-encodes to the target's " c", not " cat": a disagreement, as
	// carrying a partial word across would be.
	first := make([]int32, len(own))
	for j := range first {
		first[j] = draft.id("?")
	}
	first[1] = draft.id(" c")   // after "the"
	first[3] = draft.id(" sat") // after " cat"
	first[5] = draft.id(" on")  // after " sat"
	first[7] = draft.id(" the") // after " on"

	agreed, judged := bridgedAgreement(target, draft, tokens, choices, own, first)
	if judged != len(tokens) {
		t.Errorf("judged %d positions, want every word end, %d", judged, len(tokens))
	}
	if agreed != 2 {
		t.Errorf("agreed at %d, want 2: after cat and sat", agreed)
	}
}

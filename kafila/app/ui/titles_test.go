//go:build windows || darwin || linux

package ui

import (
	"testing"

	"github.com/ollama/ollama/x/cluster/control"
)

func TestProvisionalTitleIsTheFirstLineCutAtAWord(t *testing.T) {
	cases := map[string]string{
		"What is 6 times 7?":                "What is 6 times 7?",
		"\n\n  hello   there \nsecond line": "hello there",
		"Can you help me plan a two week trip through northern Portugal by train, with kids?": "Can you help me plan a two week trip through…",
		"": "",
	}
	for prompt, want := range cases {
		if got := provisionalTitle(prompt); got != want {
			t.Errorf("provisionalTitle(%q) = %q, want %q", prompt, got, want)
		}
	}
}

func TestCleanTitleTakesWhatAModelMeant(t *testing.T) {
	cases := map[string]string{
		`"Multiplying Six by Seven"`:                    "Multiplying Six by Seven",
		"Title: Trip Through Portugal.":                 "Trip Through Portugal",
		"<think>\nhmm\n</think>\n\n**Desert Caravans**": "Desert Caravans",
		"   \n\n": "",
	}
	for said, want := range cases {
		if got := cleanTitle(said); got != want {
			t.Errorf("cleanTitle(%q) = %q, want %q", said, got, want)
		}
	}
}

// A chat in a group of several computers keeps its provisional title rather
// than costing the group's ring a naming request; a group of one still asks.
func TestOnlyAGroupOfOneAsksItsModelForATitle(t *testing.T) {
	if !namesWithModelIn(control.Snapshot{Members: []control.Member{{}}}) {
		t.Error("a group of one keeps its provisional title")
	}
	if namesWithModelIn(control.Snapshot{Members: []control.Member{{}, {}, {}}}) {
		t.Error("a group of three asks its model for a title")
	}
}

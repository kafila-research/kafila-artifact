package console

import (
	"strings"
	"testing"
)

// The basemap has three states and the page has to be told which one it is in.
//
// Getting this wrong is not loud. A tile URL that is subtly wrong still returns
// 200 — CARTO answers an unrecognised key with a tile that has "API KEY
// REQUIRED" drawn on it — so a mistake here shows up as a map that renders
// something nobody meant, rather than as an error anyone can catch.
func TestMapConfig(t *testing.T) {
	for _, c := range []struct {
		name          string
		tiles, credit string
		wantTiles     string
		wantCredit    string
		wantNoBasemap bool
	}{
		{
			name:       "unset falls back to the key this project ships",
			wantTiles:  defaultTiles,
			wantCredit: defaultCredit,
		},
		{
			name:       "an operator's own provider replaces both",
			tiles:      "https://example.test/{z}/{x}/{y}.png?key=theirs",
			credit:     "&copy; Example",
			wantTiles:  "https://example.test/{z}/{x}/{y}.png?key=theirs",
			wantCredit: "&copy; Example",
		},
		{
			name:          "none turns the basemap off rather than breaking it",
			tiles:         "none",
			wantNoBasemap: true,
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Setenv("KAFILA_MAP_TILES", c.tiles)
			t.Setenv("KAFILA_MAP_CREDIT", c.credit)

			got := mapConfig()
			if c.wantNoBasemap {
				if got["tiles"] != "" {
					t.Fatalf("tiles = %q, want empty so the page draws the outline", got["tiles"])
				}
				return
			}
			if got["tiles"] != c.wantTiles {
				t.Errorf("tiles = %q, want %q", got["tiles"], c.wantTiles)
			}
			if got["credit"] != c.wantCredit {
				t.Errorf("credit = %q, want %q", got["credit"], c.wantCredit)
			}
		})
	}
}

// The default URL has to be the form CARTO actually serves. "api_key" is the
// spelling that looks right and returns a tile saying the key is missing.
func TestDefaultTilesUseTheParameterCartoReads(t *testing.T) {
	if !strings.Contains(defaultTiles, "?key=") {
		t.Errorf("the default tile URL does not pass ?key=: %s", defaultTiles)
	}
	if strings.Contains(defaultTiles, "api_key=") {
		t.Errorf("the default tile URL uses api_key=, which CARTO answers with a placeholder tile")
	}
	for _, tok := range []string{"{z}", "{x}", "{y}"} {
		if !strings.Contains(defaultTiles, tok) {
			t.Errorf("the default tile URL is missing %s: %s", tok, defaultTiles)
		}
	}
}

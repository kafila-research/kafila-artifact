//go:build windows || darwin

package main

import "testing"

func TestParseURLScheme(t *testing.T) {
	tests := []struct {
		name    string
		request string
		want    string
		wantErr bool
	}{
		{name: "bare link opens the app", request: "kafila://", want: "/"},
		{name: "trailing slash opens the app", request: "kafila:///", want: "/"},
		{name: "join link fills in the code", request: "kafila://join/ab3k7xq2", want: "/join?code=ab3k7xq2"},
		{name: "join link as read aloud", request: "kafila://join/AB3K-7XQ2", want: "/join?code=ab3k7xq2"},
		{name: "join link with a mistyped code", request: "kafila://join/ab3k0xq2", wantErr: true},
		{name: "join link without a code", request: "kafila://join", wantErr: true},
		{name: "unknown path", request: "kafila://unsupported", wantErr: true},
		{name: "Ollama's links are not ours", request: "ollama://connect", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseURLScheme(tt.request)
			if (err != nil) != tt.wantErr {
				t.Fatalf("parseURLScheme(%q) error = %v, wantErr %v", tt.request, err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("parseURLScheme(%q) = %q, want %q", tt.request, got, tt.want)
			}
		})
	}
}

func TestRunInitialWindowsUI(t *testing.T) {
	tests := []struct {
		name        string
		startHidden bool
		request     string
		wantPath    string
		wantURL     string
	}{
		{name: "interactive launch opens the app", wantPath: "/"},
		{name: "hidden launch opens nothing", startHidden: true},
		{name: "URL launch is handed to the URL handler", request: "kafila://", wantURL: "kafila://"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotPath, gotURL string
			runInitialWindowsUI(
				tt.startHidden,
				tt.request,
				func(request string) { gotURL = request },
				func(path string) { gotPath = path },
			)
			if gotPath != tt.wantPath {
				t.Errorf("opened %q, want %q", gotPath, tt.wantPath)
			}
			if gotURL != tt.wantURL {
				t.Errorf("handled URL %q, want %q", gotURL, tt.wantURL)
			}
		})
	}
}

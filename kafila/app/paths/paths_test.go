package paths

import (
	"path/filepath"
	"testing"
)

func TestFor(t *testing.T) {
	env := func(vars map[string]string) func(string) string {
		return func(k string) string { return vars[k] }
	}
	home := filepath.FromSlash("/home/amina")

	tests := []struct {
		name     string
		goos     string
		env      map[string]string
		wantData string
		wantLogs string
	}{
		{
			name:     "macOS",
			goos:     "darwin",
			wantData: "/home/amina/Library/Application Support/Kafila",
			wantLogs: "/home/amina/Library/Logs/Kafila",
		},
		{
			name:     "Windows",
			goos:     "windows",
			env:      map[string]string{"LOCALAPPDATA": "/Users/amina/AppData/Local"},
			wantData: "/Users/amina/AppData/Local/Kafila",
			wantLogs: "/Users/amina/AppData/Local/Kafila/logs",
		},
		{
			name:     "Windows without LOCALAPPDATA",
			goos:     "windows",
			wantData: "/home/amina/AppData/Local/Kafila",
			wantLogs: "/home/amina/AppData/Local/Kafila/logs",
		},
		{
			name:     "Linux defaults",
			goos:     "linux",
			wantData: "/home/amina/.local/share/kafila",
			wantLogs: "/home/amina/.local/state/kafila/logs",
		},
		{
			name:     "Linux XDG",
			goos:     "linux",
			env:      map[string]string{"XDG_DATA_HOME": "/xdg/data", "XDG_STATE_HOME": "/xdg/state"},
			wantData: "/xdg/data/kafila",
			wantLogs: "/xdg/state/kafila/logs",
		},
		{
			name:     "override",
			goos:     "darwin",
			env:      map[string]string{"KAFILA_DATA_DIR": "/tmp/kafila-dev"},
			wantData: "/tmp/kafila-dev",
			wantLogs: "/tmp/kafila-dev/logs",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := For(tt.goos, env(tt.env), home)
			if got.Data != filepath.FromSlash(tt.wantData) || got.Logs != filepath.FromSlash(tt.wantLogs) {
				t.Errorf("For(%s) = %+v, want data %s, logs %s", tt.goos, got, tt.wantData, tt.wantLogs)
			}
		})
	}
}

func TestLayoutFiles(t *testing.T) {
	l := Layout{Data: filepath.FromSlash("/d"), Logs: filepath.FromSlash("/l")}
	for got, want := range map[string]string{
		l.DB():           "/d/db.sqlite",
		l.Models():       "/d/models",
		l.Session("abc"): "/d/sessions/abc",
		l.ServerPID():    "/d/server.pid",
		l.AppLog():       "/l/app.log",
		l.ServerLog():    "/l/server.log",
	} {
		if got != filepath.FromSlash(want) {
			t.Errorf("got %s, want %s", got, want)
		}
	}
}

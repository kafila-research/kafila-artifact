// Package paths says where the desktop app keeps what it writes: its
// database, logs, models and per-session files. Everything lives under the
// app's own directories, apart from any Ollama installation's, so the two can
// run side by side and uninstalling Kafila can remove all of it.
package paths

import (
	"os"
	"path/filepath"
	"runtime"
)

// Layout is every location the app writes to.
type Layout struct {
	// Data holds the database, the models and the sessions.
	Data string
	// Logs holds the app's, the server's and each session's logs.
	Logs string
}

// DB is the app's SQLite database.
func (l Layout) DB() string { return filepath.Join(l.Data, "db.sqlite") }

// Models is where downloaded models are kept unless the user moves them.
func (l Layout) Models() string { return filepath.Join(l.Data, "models") }

// Sessions holds a directory per session the app has taken part in.
func (l Layout) Sessions() string { return filepath.Join(l.Data, "sessions") }

// Session is one session's directory.
func (l Layout) Session(id string) string { return filepath.Join(l.Sessions(), id) }

// ServerPID records the model server the app started, so a crashed app's
// server can be stopped on the next launch.
func (l Layout) ServerPID() string { return filepath.Join(l.Data, "server.pid") }

// AppLog and ServerLog are the app's and its model server's logs.
func (l Layout) AppLog() string    { return filepath.Join(l.Logs, "app.log") }
func (l Layout) ServerLog() string { return filepath.Join(l.Logs, "server.log") }

// Default is the layout for this machine and user.
func Default() Layout {
	home, _ := os.UserHomeDir()
	return For(runtime.GOOS, os.Getenv, home)
}

// dataDirEnv overrides the data directory, for development and tests; the
// logs then sit inside it.
const dataDirEnv = "KAFILA_DATA_DIR"

// For is the layout on goos for a user whose home is home, reading the
// environment through getenv.
func For(goos string, getenv func(string) string, home string) Layout {
	if dir := getenv(dataDirEnv); dir != "" {
		return Layout{Data: filepath.Clean(dir), Logs: filepath.Join(dir, "logs")}
	}

	switch goos {
	case "darwin":
		return Layout{
			Data: filepath.Join(home, "Library", "Application Support", "Kafila"),
			Logs: filepath.Join(home, "Library", "Logs", "Kafila"),
		}
	case "windows":
		base := getenv("LOCALAPPDATA")
		if base == "" {
			base = filepath.Join(home, "AppData", "Local")
		}
		data := filepath.Join(base, "Kafila")
		return Layout{Data: data, Logs: filepath.Join(data, "logs")}
	default:
		data := getenv("XDG_DATA_HOME")
		if data == "" {
			data = filepath.Join(home, ".local", "share")
		}
		state := getenv("XDG_STATE_HOME")
		if state == "" {
			state = filepath.Join(home, ".local", "state")
		}
		return Layout{
			Data: filepath.Join(data, "kafila"),
			Logs: filepath.Join(state, "kafila", "logs"),
		}
	}
}

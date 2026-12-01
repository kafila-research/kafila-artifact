//go:build windows || darwin

package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/ollama/ollama/app/awake"
	"github.com/ollama/ollama/app/logrotate"
	"github.com/ollama/ollama/app/models"
	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/session"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/version"
	"github.com/ollama/ollama/telemetry"
)

var wv = &Webview{}

var debug = strings.EqualFold(os.Getenv("KAFILA_DEBUG"), "true") || os.Getenv("KAFILA_DEBUG") == "1"

// urlScheme is the scheme session links use: kafila://join/<code>.
const urlScheme = "kafila"

var (
	fastStartup = false
	devMode     = false
)

type appMove int

const (
	CannotMove appMove = iota
	UserDeclinedMove
	MoveCompleted
	AlreadyMoved
	LoginSession
	PermissionDenied
	MoveError
)

func main() {
	startHidden := false
	var urlSchemeRequest string
	if len(os.Args) > 1 {
		for _, arg := range os.Args {
			// Handle URL scheme requests (Windows)
			if strings.HasPrefix(arg, urlScheme+"://") {
				urlSchemeRequest = arg
				slog.Info("received URL scheme request", "url", arg)
				continue
			}
			switch arg {
			case "serve":
				fmt.Fprintln(os.Stderr, "serve command not supported, use kafila")
				os.Exit(1)
			case "version", "-v", "--version":
				fmt.Println(version.Version)
				os.Exit(0)
			case "hidden", "-j", "--hide":
				// startHidden suppresses the UI on startup, and can be triggered multiple ways
				// On MacOS via [NSApp isHidden] from `open -j -a /Applications/Kafila.app` or equivalent
				// On both via the "hidden" command line argument
				startHidden = true
			case "--fast-startup":
				// Skip optional steps, such as offering to move into Applications
				fastStartup = true
			case "-dev", "--dev":
				// Development mode: use local dev server and enable CORS
				devMode = true
			}
		}
	}

	level := slog.LevelInfo
	if debug {
		level = slog.LevelDebug
	}

	layout := paths.Default()
	appLogPath := layout.AppLog()
	logrotate.Rotate(appLogPath)
	if err := os.MkdirAll(filepath.Dir(appLogPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "failed to create log directory: %v\n", err)
		return
	}

	// The UI server, the model server and the API client all find the model
	// server through OLLAMA_HOST; set it before any of them reads it.
	os.Setenv("OLLAMA_HOST", server.Addr)

	var logFile io.Writer
	var err error
	logFile, err = os.OpenFile(appLogPath, os.O_APPEND|os.O_WRONLY|os.O_CREATE, 0o644)
	if err != nil {
		slog.Error(fmt.Sprintf("failed to create server log %v", err))
		return
	}
	// Detect if we're a GUI app on windows, and if not, send logs to console as well
	if os.Stderr.Fd() != 0 {
		// Console app detected
		logFile = io.MultiWriter(os.Stderr, logFile)
	}

	handler := slog.NewTextHandler(logFile, &slog.HandlerOptions{
		Level:     level,
		AddSource: true,
		ReplaceAttr: func(_ []string, attr slog.Attr) slog.Attr {
			if attr.Key == slog.SourceKey {
				source := attr.Value.Any().(*slog.Source)
				source.File = filepath.Base(source.File)
			}
			return attr
		},
	})

	// An alpha build reports what it logs (telemetry), under an ID that says
	// which records came from the same install and nothing about whose it is.
	os.Setenv("KAFILA_INSTALL_ID", installID())
	slog.SetDefault(slog.New(telemetry.Start("kafila-app", version.Version, handler)))
	defer telemetry.Shutdown(3 * time.Second)
	logStartup()

	// On Windows, check if another instance is running and send URL to it
	// Do this after logging is set up so we can debug issues
	if runtime.GOOS == "windows" && urlSchemeRequest != "" {
		slog.Debug("checking for existing instance", "url", urlSchemeRequest)
		// This exits after forwarding the request when another instance is
		// running. First-instance requests are handled later by osRun, after the
		// Windows UI dependencies are initialized and from the primary thread.
		checkAndHandleExistingInstance(urlSchemeRequest)
	}

	if !fastStartup {
		if maybeMoveAndRestart() == MoveCompleted {
			return
		}
	}

	// Check if another instance is already running
	// On Windows, focus the existing instance; on other platforms, kill it
	handleExistingInstance(startHidden)

	var ln net.Listener
	if devMode {
		// Use a fixed port in dev mode for predictable API access
		ln, err = net.Listen("tcp", "127.0.0.1:3001")
	} else {
		ln, err = net.Listen("tcp", "127.0.0.1:0")
	}
	if err != nil {
		slog.Error("failed to find available port", "error", err)
		return
	}

	port := ln.Addr().(*net.TCPAddr).Port
	token := uuid.NewString()
	wv.port = port
	wv.token = token

	st := &store.Store{DBPath: layout.DB()}

	// Enable CORS in development mode
	if devMode {
		os.Setenv("OLLAMA_CORS", "1")

		// Check if Vite dev server is running on port 5173
		var conn net.Conn
		var err error
		for _, addr := range []string{"127.0.0.1:5173", "localhost:5173"} {
			conn, err = net.DialTimeout("tcp", addr, 2*time.Second)
			if err == nil {
				conn.Close()
				break
			}
		}

		if err != nil {
			slog.Error("Vite dev server not running on port 5173")
			fmt.Fprintln(os.Stderr, "Error: Vite dev server is not running on port 5173")
			fmt.Fprintln(os.Stderr, "Please run 'npm run dev' in the ui/app directory to start the UI in development mode")
			os.Exit(1)
		}
	}

	// ctx is the app-level context that will be used to stop the app
	ctx, cancel := context.WithCancel(context.Background())

	// octx is the ollama server context that will be used to stop the ollama server
	octx, ocancel := context.WithCancel(ctx)

	// TODO (jmorganca): instead we should instantiate the
	// webview with the store instead of assigning it here, however
	// making the webview a global variable is easier for now
	wv.Store = st
	done := make(chan error, 1)
	osrv := server.New(st, layout)
	go func() {
		slog.Info("starting ollama server")
		done <- osrv.Run(octx)
	}()

	// This process fetches models itself, and the catalogue finds its store
	// through OLLAMA_MODELS, whose default is Ollama's own models.
	os.Setenv("OLLAMA_MODELS", osrv.ModelsDir())

	settingsContext := func() int {
		settings, _ := st.Settings()
		return settings.ContextLength
	}
	sessions := session.New(session.Config{
		Store:       st,
		Layout:      layout,
		Runner:      osrv.Binary(),
		ModelServer: "http://" + server.Addr,
		Rendezvous:  version.Rendezvous,
		ModelsDir:   osrv.ModelsDir,
		Awake:       &awake.Holder{},
		Notify:      notify,
	})
	if n, err := sessions.Reconcile(); err != nil {
		slog.Warn("could not mark sessions that were running as interrupted", "error", err)
	} else if n > 0 {
		slog.Info("sessions were running when the app last stopped", "interrupted", n)
	}
	catalogue := &models.Manager{
		Dir:         osrv.ModelsDir,
		ModelServer: "http://" + server.Addr,
		Context:     settingsContext,
		WorkingSet: func() int64 {
			m, err := sessions.Machine(context.Background(), false)
			if err != nil {
				return 0
			}
			return m.WorkingSetBytes
		},
	}
	// Found out now, so that the first screen does not wait for it.
	go func() {
		if m, err := sessions.Machine(context.Background(), false); err != nil {
			slog.Warn("could not find out what this computer can do", "error", err)
		} else if !m.CanHold {
			slog.Info("this computer cannot take part in groups", "problem", m.Problem, "detail", m.Detail)
		}
	}()

	uiServer := ui.Server{
		Token: token,
		Restart: func() {
			ocancel()
			<-done
			octx, ocancel = context.WithCancel(ctx)
			go func() {
				done <- osrv.Run(octx)
			}()
		},
		Store:         st,
		Layout:        layout,
		InferenceInfo: osrv.InferenceInfo,
		Sessions:      sessions,
		Models:        catalogue,
		Dev:           devMode,
		Logger:        slog.Default(),
	}

	srv := &http.Server{
		Handler: uiServer.Handler(),
	}

	// Start the UI server
	slog.Info("starting ui server", "port", port)
	go func() {
		slog.Debug("starting ui server on port", "port", port)
		err = srv.Serve(ln)
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Warn("desktop server", "error", err)
		}
		slog.Debug("background desktop server done")
	}()

	hasCompletedFirstRun, err := st.HasCompletedFirstRun()
	if err != nil {
		slog.Error("failed to load has completed first run", "error", err)
	}

	if !hasCompletedFirstRun {
		err = st.SetHasCompletedFirstRun(true)
		if err != nil {
			slog.Error("failed to set has completed first run", "error", err)
		}
	}

	// capture SIGINT and SIGTERM signals and gracefully shutdown the app
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-signals
		slog.Info("received SIGINT or SIGTERM signal, shutting down")
		quit()
	}()

	if urlSchemeRequest != "" && runtime.GOOS != "windows" {
		go func() {
			handleURLSchemeInCurrentInstance(urlSchemeRequest)
		}()
	} else if urlSchemeRequest == "" {
		slog.Debug("no URL scheme request to handle")
	}

	go func() {
		slog.Debug("waiting for ollama server to be ready")
		if err := ui.WaitForServer(ctx, 10*time.Second); err != nil {
			slog.Warn("ollama server not ready, continuing anyway", "error", err)
		}
	}()

	osRun(cancel, hasCompletedFirstRun, startHidden, urlSchemeRequest)

	// Sessions end before the model server stops: a session's members are
	// told it has ended, rather than finding out when it stops answering.
	slog.Info("ending sessions")
	sessions.StopAll(5 * time.Second)

	slog.Info("shutting down desktop server")
	if err := srv.Close(); err != nil {
		slog.Warn("error shutting down desktop server", "error", err)
	}

	slog.Info("shutting down ollama server")
	cancel()
	<-done
}

func runInitialWindowsUI(
	startHidden bool,
	urlSchemeRequest string,
	handleURLFn func(string),
	showUIFn func(string),
) {
	if urlSchemeRequest != "" {
		handleURLFn(urlSchemeRequest)
		return
	}
	if startHidden {
		return
	}
	showUIFn("/")
}

// parseURLScheme turns a kafila:// link into the page it opens: kafila://
// opens the app, and kafila://join/<code> the join screen with the code
// filled in.
func parseURLScheme(urlSchemeRequest string) (string, error) {
	parsedURL, err := url.Parse(urlSchemeRequest)
	if err != nil {
		return "", fmt.Errorf("invalid URL: %w", err)
	}
	if parsedURL.Scheme != urlScheme {
		return "", fmt.Errorf("not a %s:// link: %s", urlScheme, urlSchemeRequest)
	}

	switch {
	case parsedURL.Host == "" && (parsedURL.Path == "" || parsedURL.Path == "/"):
		return "/", nil
	case parsedURL.Host == "join":
		code, err := session.NormalizeCode(strings.Trim(parsedURL.Path, "/"))
		if err != nil {
			return "", err
		}
		return "/join?" + url.Values{"code": {code}}.Encode(), nil
	}
	return "", fmt.Errorf("unsupported %s:// link: %s", urlScheme, urlSchemeRequest)
}

// handleURLSchemeInCurrentInstance opens the page a kafila:// link names.
func handleURLSchemeInCurrentInstance(urlSchemeRequest string) {
	path, err := parseURLScheme(urlSchemeRequest)
	if err != nil {
		slog.Error("failed to parse URL scheme request", "url", urlSchemeRequest, "error", err)
		return
	}
	openUI(path)
}

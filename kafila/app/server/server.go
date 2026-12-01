//go:build windows || darwin || linux

package server

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/app/logrotate"
	"github.com/ollama/ollama/app/paths"
	"github.com/ollama/ollama/app/store"
)

const restartDelay = time.Second

// executable is the model server's binary, beside the app in its bundle or
// install directory.
const executable = "kafila"

// Addr is where the app's model server listens. It is not Ollama's port, so
// the app and an Ollama installation run side by side.
const Addr = "127.0.0.1:11535"

// Server is the model server the app runs: `kafila serve`, restarted if it
// exits, on Addr only.
type Server struct {
	store  *store.Store
	layout paths.Layout
	bin    string // resolved path to `kafila`
	log    io.WriteCloser
}

type InferenceCompute struct {
	Library string
	Variant string
	Compute string
	Driver  string
	Name    string
	VRAM    string
}

type InferenceInfo struct {
	Computes             []InferenceCompute
	DefaultContextLength int
}

// Binary is the kafila binary the app runs: the model server, and each
// session's runner.
func (s *Server) Binary() string { return s.bin }

// ModelsDir is where the model server keeps models: the directory chosen in
// Settings, or the app's own.
func (s *Server) ModelsDir() string {
	if settings, err := s.store.Settings(); err == nil && settings.Models != "" {
		return settings.Models
	}
	return s.layout.Models()
}

// withExperiment adds name to a comma-separated list of experiments.
func withExperiment(list, name string) string {
	for _, e := range strings.Split(list, ",") {
		if e == name {
			return list
		}
	}
	if list == "" {
		return name
	}
	return list + "," + name
}

// New is the model server for the app whose files are laid out as layout.
func New(s *store.Store, layout paths.Layout) *Server {
	return &Server{store: s, layout: layout, bin: resolvePath(executable)}
}

func resolvePath(name string) string {
	if runtime.GOOS == "windows" && filepath.Ext(name) == "" {
		name += ".exe"
	}

	// look in the app bundle first
	if exe, _ := os.Executable(); exe != "" {
		var dir string
		if runtime.GOOS == "windows" {
			dir = filepath.Dir(exe)
		} else {
			dir = filepath.Join(filepath.Dir(exe), "..", "Resources")
		}
		if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
			return filepath.Join(dir, name)
		}
	}

	// check the development dist path
	for _, path := range []string{
		filepath.Join("dist", runtime.GOOS, name),
		filepath.Join("dist", runtime.GOOS+"-"+runtime.GOARCH, name),
	} {
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}

	// fallback to system path
	if p, _ := exec.LookPath(name); p != "" {
		return p
	}

	return name
}

// serveArgs reports whether a command line is `kafila serve`, the server
// this app starts, as opposed to anything else that may hold a recycled pid.
func serveArgs(args []string) bool {
	if len(args) < 2 {
		return false
	}

	// Command lines come from ps or wmic; either separator may appear.
	name := strings.Trim(args[0], `"`)
	name = name[strings.LastIndexAny(name, `/\`)+1:]
	switch strings.ToLower(name) {
	case executable, executable + ".exe":
	default:
		return false
	}

	for _, rawArg := range args[1:] {
		arg := strings.Trim(rawArg, `"`)
		if strings.HasPrefix(arg, "-") {
			continue
		}

		return arg == "serve" || arg == "start"
	}

	return false
}

// cleanup stops the server a previous run of the app left behind, as its pid
// file records. A pid the system has since given to another program is left
// alone.
func (s *Server) cleanup() error {
	pidFile := s.layout.ServerPID()
	data, err := os.ReadFile(pidFile)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer os.Remove(pidFile)

	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil {
		return err
	}

	proc, err := os.FindProcess(pid)
	if err != nil {
		return nil
	}

	ok, err := terminated(pid)
	if err != nil {
		slog.Debug("cleanup: error checking if terminated", "pid", pid, "err", err)
	}
	if ok {
		return nil
	}
	if !serveProcess(pid) {
		slog.Info("previous server's pid now belongs to another program; leaving it", "pid", pid)
		return nil
	}

	slog.Info("stopping the server a previous run left behind", "pid", pid)
	return stop(proc)
}

// stop waits for a process with the provided pid to exit by polling
// `terminated(pid)`. If the process has not exited within 5 seconds, it logs a
// warning and kills the process.
func stop(proc *os.Process) error {
	if proc == nil {
		return nil
	}

	if err := terminate(proc); err != nil {
		slog.Warn("graceful terminate failed, killing", "err", err)
		return proc.Kill()
	}

	deadline := time.NewTimer(5 * time.Second)
	defer deadline.Stop()

	for {
		select {
		case <-deadline.C:
			slog.Warn("timeout waiting for graceful shutdown; killing", "pid", proc.Pid)
			return proc.Kill()
		default:
			ok, err := terminated(proc.Pid)
			if err != nil {
				slog.Error("error checking if ollama process is terminated", "err", err)
				return err
			}
			if ok {
				return nil
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
}

func (s *Server) Run(ctx context.Context) error {
	l, err := openRotatingLog(s.layout.ServerLog())
	if err != nil {
		return err
	}
	s.log = l
	defer s.log.Close()

	if err := s.cleanup(); err != nil {
		slog.Warn("failed to clean up a previous server", "err", err)
	}

	pidFile := s.layout.ServerPID()
	for ctx.Err() == nil {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(restartDelay):
		}

		cmd, err := s.cmd(ctx)
		if err != nil {
			return err
		}

		if err := cmd.Start(); err != nil {
			return err
		}

		if err := os.WriteFile(pidFile, []byte(strconv.Itoa(cmd.Process.Pid)), 0o644); err != nil {
			slog.Warn("failed to write pid file", "file", pidFile, "err", err)
		}

		if err = cmd.Wait(); err != nil && !errors.Is(err, context.Canceled) {
			slog.Error("model server exited", "err", err)
		}
	}
	return ctx.Err()
}

func (s *Server) cmd(ctx context.Context) (*exec.Cmd, error) {
	settings, err := s.store.Settings()
	if err != nil {
		return nil, err
	}

	cmd := commandContext(ctx, s.bin, "serve")
	cmd.Stdout, cmd.Stderr = s.log, s.log

	// Copy and mutate the environment to merge in settings the user has specified without dups
	env := map[string]string{}
	for _, kv := range os.Environ() {
		s := strings.SplitN(kv, "=", 2)
		env[s[0]] = s[1]
	}
	// The server listens on the app's own address and keeps models in the
	// app's own directory, whatever the environment says, so that it never
	// shares either with an Ollama installation.
	env["OLLAMA_HOST"] = Addr
	delete(env, "OLLAMA_ORIGINS")
	models := s.layout.Models()
	if settings.Models != "" {
		if _, err := os.Stat(settings.Models); err == nil {
			models = settings.Models
		} else {
			slog.Warn("models path not accessible, using the default", "path", settings.Models, "err", err)
		}
	}
	if err := os.MkdirAll(models, 0o755); err != nil {
		return nil, fmt.Errorf("create models directory: %w", err)
	}
	env["OLLAMA_MODELS"] = models
	if settings.ContextLength > 0 {
		env["OLLAMA_CONTEXT_LENGTH"] = strconv.Itoa(settings.ContextLength)
	}
	// The app has no Ollama cloud features, so the server it runs must not
	// reach ollama.com on their behalf either, whatever the environment says.
	env["OLLAMA_NO_CLOUD"] = "1"
	// Sessions are chatted with through this server, which registers each
	// one's head as a remote runner (server/remote_runner.go).
	env["OLLAMA_EXPERIMENT"] = withExperiment(env["OLLAMA_EXPERIMENT"], "remote-runner")
	cmd.Env = []string{}
	for k, v := range env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}

	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return stop(cmd.Process)
	}

	return cmd, nil
}

func openRotatingLog(path string) (io.WriteCloser, error) {
	// TODO consider rotation based on size or time, not just every server invocation
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create log directory: %w", err)
	}

	logrotate.Rotate(path)
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, fmt.Errorf("open log file: %w", err)
	}
	return f, nil
}

// InferenceInfo reads what the model server logged about the devices it can
// run on. Set ctx to timeout to control how long to wait for the logs to
// appear.
func (s *Server) InferenceInfo(ctx context.Context) (*InferenceInfo, error) {
	return inferenceInfo(ctx, s.layout.ServerLog())
}

func inferenceInfo(ctx context.Context, serverLogPath string) (*InferenceInfo, error) {
	info := &InferenceInfo{}
	computeMarker := regexp.MustCompile(`inference compute.*library=`)
	defaultCtxMarker := regexp.MustCompile(`vram-based default context`)
	defaultCtxRegex := regexp.MustCompile(`default_num_ctx=(\d+)`)

	q := `inference compute.*%s=["]([^"]*)["]`
	nq := `inference compute.*%s=(\S+)\s`
	type regex struct {
		q  *regexp.Regexp
		nq *regexp.Regexp
	}
	regexes := map[string]regex{
		"library": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "library")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "library")),
		},
		"variant": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "variant")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "variant")),
		},
		"compute": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "compute")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "compute")),
		},
		"driver": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "driver")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "driver")),
		},
		"name": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "name")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "name")),
		},
		"total": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "total")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "total")),
		},
	}
	get := func(field, line string) string {
		regex, ok := regexes[field]
		if !ok {
			slog.Warn("missing field", "field", field)
			return ""
		}
		match := regex.q.FindStringSubmatch(line)

		if len(match) > 1 {
			return match[1]
		}
		match = regex.nq.FindStringSubmatch(line)
		if len(match) > 1 {
			return match[1]
		}
		return ""
	}
	for {
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("timeout scanning server log for inference compute details")
		default:
		}
		file, err := os.Open(serverLogPath)
		if err != nil {
			slog.Debug("failed to open server log", "log", serverLogPath, "error", err)
			time.Sleep(time.Second)
			continue
		}
		defer file.Close()
		scanner := bufio.NewScanner(file)
		for scanner.Scan() {
			line := scanner.Text()
			// Check for inference compute lines
			if computeMarker.MatchString(line) {
				ic := InferenceCompute{
					Library: get("library", line),
					Variant: get("variant", line),
					Compute: get("compute", line),
					Driver:  get("driver", line),
					Name:    get("name", line),
					VRAM:    get("total", line),
				}

				slog.Info("Matched", "inference compute", ic)
				info.Computes = append(info.Computes, ic)
				continue
			}
			// Check for default context length line
			if defaultCtxMarker.MatchString(line) {
				match := defaultCtxRegex.FindStringSubmatch(line)
				if len(match) > 1 {
					numCtx, err := strconv.Atoi(match[1])
					if err == nil {
						info.DefaultContextLength = numCtx
						slog.Info("Matched default context length", "default_num_ctx", numCtx)
					}
				}
				return info, nil
			}
			// If we've found compute info but hit a non-matching line, return what we have
			// This handles older server versions that don't log the default context line
			if len(info.Computes) > 0 {
				return info, nil
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
}

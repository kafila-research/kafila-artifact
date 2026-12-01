package ml

import (
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

// RunnerEnv is environ with what a process running MLX from libDir needs:
// the libraries on the loader's path, where the platform looks there, and
// MLX's JIT compiler pointed at the bundled CUDA headers.
//
// libDir is the runtime directory beside the binary being started, which
// ml.LibOllamaPathFor finds. It is used for the model server's own runners,
// and by the desktop app for the session runners it starts.
func RunnerEnv(environ []string, libDir string) []string {
	env := slices.Clone(environ)

	// Linux: LD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := []string{libDir}
		if mlxDirs, err := filepath.Glob(filepath.Join(libDir, "mlx_*")); err == nil {
			libraryPaths = append(libraryPaths, mlxDirs...)
		}
		if existing, ok := lookupEnv(env, libPathEnvVar); ok {
			libraryPaths = append(libraryPaths, filepath.SplitList(existing)...)
		}
		pathEnvVal := strings.Join(libraryPaths, string(filepath.ListSeparator))
		env = setEnv(env, libPathEnvVar, pathEnvVal)
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if mlxDirs, err := filepath.Glob(filepath.Join(libDir, "mlx_cuda_*")); err == nil {
		for _, d := range mlxDirs {
			if _, err := os.Stat(filepath.Join(d, "include")); err == nil {
				env = setEnv(env, "CUDA_PATH", d)
				env = setEnv(env, "CUDA_HOME", d)
				slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", d)
				break
			}
		}
	}
	return env
}

// lookupEnv finds key in env, ignoring case, since Windows does.
func lookupEnv(env []string, key string) (string, bool) {
	prefix := strings.ToUpper(key + "=")
	for _, e := range env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			return e[len(prefix):], true
		}
	}
	return "", false
}

// setEnv sets or replaces an environment variable in env.
func setEnv(env []string, key, value string) []string {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			env[i] = entry
			return env
		}
	}
	return append(env, entry)
}

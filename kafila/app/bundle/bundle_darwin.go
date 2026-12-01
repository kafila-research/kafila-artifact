//go:build darwin

// Package bundle knows where the running desktop app lives on disk, and
// carries the native helpers the app shell shares: logging from Objective-C
// into the Go log, and the administrator prompt for moving the app into
// Applications.
package bundle

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Cocoa -framework Security
// #include <stdlib.h>
// #include "bundle_darwin.h"
// typedef const char cchar_t;
import "C"

import (
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

// Name is the app bundle's name without its extension, and the name of the
// executable inside it.
const Name = "Kafila"

// SystemWidePath is where the app is installed for every user.
var SystemWidePath = "/Applications/" + Name + ".app"

// Path is the app bundle the running executable belongs to, or empty when it
// is not running from a bundle (typically `go run ./app/cmd/app`).
var Path = func() string {
	if bundle := alreadyMoved(); bundle != "" {
		return bundle
	}

	exe, err := os.Executable()
	if err != nil {
		return ""
	}

	// A proper bundle runs from Name.app/Contents/MacOS/Name.
	if filepath.Base(filepath.Dir(exe)) != "MacOS" ||
		filepath.Base(filepath.Dir(filepath.Dir(exe))) != "Contents" {
		return ""
	}
	return filepath.Dir(filepath.Dir(filepath.Dir(exe)))
}()

func init() {
	p := C.CString(SystemWidePath)
	defer C.free(unsafe.Pointer(p))
	C.setSystemWidePath(p)
}

// alreadyMoved finds this executable among the installed copies in
// /Applications, respecting a user who chose "keep both" when dragging it
// there (which installs it as "Name 2.app").
func alreadyMoved() string {
	installed, err := filepath.Glob(filepath.Join(
		strings.TrimSuffix(SystemWidePath, filepath.Ext(SystemWidePath))+"*"+filepath.Ext(SystemWidePath),
		"Contents", "MacOS", Name))
	if err != nil {
		slog.Warn("failed to look up installed app paths", "error", err)
		return ""
	}
	exe, err := os.Executable()
	if err != nil {
		slog.Warn("failed to resolve executable", "error", err)
		return ""
	}
	self, err := os.Stat(exe)
	if err != nil {
		slog.Warn("failed to stat running executable", "path", exe, "error", err)
		return ""
	}
	selfSys := self.Sys().(*syscall.Stat_t)
	for _, candidate := range installed {
		app, err := os.Stat(candidate)
		if err != nil {
			slog.Debug("failed to stat installed app path", "path", candidate, "error", err)
			continue
		}
		if app.Sys().(*syscall.Stat_t).Ino == selfSys.Ino {
			return filepath.Dir(filepath.Dir(filepath.Dir(candidate)))
		}
	}
	return ""
}

//export goLogInfo
func goLogInfo(msg *C.cchar_t) {
	slog.Info(C.GoString(msg))
}

//export goLogDebug
func goLogDebug(msg *C.cchar_t) {
	slog.Debug(C.GoString(msg))
}

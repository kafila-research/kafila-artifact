//go:build windows || darwin

package main

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Webkit -framework Cocoa -framework LocalAuthentication -framework UserNotifications
// #include "app_darwin.h"
// typedef const char cchar_t;
import "C"

import (
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"unsafe"

	"github.com/ollama/ollama/app/bundle"
	"github.com/ollama/ollama/app/version"
)

// TODO(jmorganca): pre-create the window and pass
// it to the webview instead of using the internal one
//
//export StartUI
func StartUI(path *C.cchar_t) {
	p := C.GoString(path)
	wv.Run(p)
	styleWindow(wv.webview.Window())
	C.setWindowDelegate(wv.webview.Window())
}

//export ShowUI
func ShowUI() {
	openUI("/")
}

// openUI shows the window, opening path if it is not open yet. An open
// window is navigated to path unless path is the home page, so that bringing
// the app forward leaves the user where they were.
func openUI(path string) {
	if wv.IsRunning() && wv.webview != nil {
		if path != "/" {
			wv.Run(path)
		}
		showWindow(wv.webview.Window())
		return
	}
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	StartUI(p)
}

//export handleURL
func handleURL(u *C.cchar_t) {
	handleURLSchemeInCurrentInstance(C.GoString(u))
}

//export StopUI
func StopUI() {
	wv.Terminate()
}

// maybeMoveAndRestart checks if we should relocate
// and returns true if we did and should immediately exit
func maybeMoveAndRestart() appMove {
	if bundle.Path == "" {
		// Typically developer mode with 'go run ./cmd/app'
		return CannotMove
	}
	// Respect users intent if they chose "keep" vs. "replace" when dragging to Applications
	if strings.HasPrefix(bundle.Path, strings.TrimSuffix(bundle.SystemWidePath, filepath.Ext(bundle.SystemWidePath))) {
		return AlreadyMoved
	}

	// Ask to move to applications directory
	status := appMove(C.askToMoveToApplications())
	if status == MoveCompleted {
		// Double check
		if _, err := os.Stat(bundle.SystemWidePath); err != nil {
			slog.Warn("stat failure after move", "path", bundle.SystemWidePath, "error", err)
			return MoveError
		}
	}
	return status
}

// handleExistingInstance handles existing instances on macOS
func handleExistingInstance(_ bool) {
	C.killOtherInstances()
}

func osRun(_ func(), _, startHidden bool, _ string) {
	// Run the native macOS app
	// Note: this will block until the app is closed
	slog.Debug("starting native darwin event loop")
	C.run(C._Bool(startHidden))
}

func quit() {
	C.quit()
}

func logStartup() {
	appPath := bundle.Path
	if appPath == bundle.SystemWidePath {
		// Detect sandboxed scenario
		exe, err := os.Executable()
		if err == nil {
			p := filepath.Dir(exe)
			if filepath.Base(p) == "MacOS" {
				p = filepath.Dir(filepath.Dir(p))
				if p != appPath {
					slog.Info("starting sandboxed app", "app", appPath, "sandbox", p)
					return
				}
			}
		}
	}
	slog.Info("starting app", "app", appPath, "version", version.Version, "OS", bundle.OSVersion())
}

// notify shows a system notification.
func notify(title, body string) {
	t, b := C.CString(title), C.CString(body)
	defer C.free(unsafe.Pointer(t))
	defer C.free(unsafe.Pointer(b))
	C.notifyUser(t, b)
}

func hideWindow(ptr unsafe.Pointer) {
	C.hideWindow(C.uintptr_t(uintptr(ptr)))
}

func showWindow(ptr unsafe.Pointer) {
	C.showWindow(C.uintptr_t(uintptr(ptr)))
}

func styleWindow(ptr unsafe.Pointer) {
	C.styleWindow(C.uintptr_t(uintptr(ptr)))
}

func drag(ptr unsafe.Pointer) {
	C.drag(C.uintptr_t(uintptr(ptr)))
}

func doubleClick(ptr unsafe.Pointer) {
	C.doubleClick(C.uintptr_t(uintptr(ptr)))
}

// checkAndHandleExistingInstance is not needed on non-Windows platforms
func checkAndHandleExistingInstance(_ string) {}

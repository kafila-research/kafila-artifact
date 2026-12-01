//go:build !windows

package session

import "os/exec"

// hideWindow does nothing where runners have no window to hide.
func hideWindow(*exec.Cmd) {}

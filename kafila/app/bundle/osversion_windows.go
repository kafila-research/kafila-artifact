//go:build windows

// Package bundle describes the installed desktop app and the system it runs
// on.
package bundle

import (
	"fmt"

	"golang.org/x/sys/windows"
)

// OSVersion describes the operating system for the startup log, such as
// "Windows/10.0.22631".
func OSVersion() string {
	v := windows.RtlGetVersion()
	if v == nil {
		return "Windows"
	}
	return fmt.Sprintf("Windows/%d.%d.%d", v.MajorVersion, v.MinorVersion, v.BuildNumber)
}

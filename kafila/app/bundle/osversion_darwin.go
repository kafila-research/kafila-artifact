//go:build darwin

package bundle

import (
	"fmt"

	"golang.org/x/sys/unix"
)

// OSVersion describes the operating system for the startup log, such as
// "Darwin/24.1.0".
func OSVersion() string {
	var uts unix.Utsname
	if err := unix.Uname(&uts); err != nil {
		return "Darwin"
	}
	return fmt.Sprintf("%s/%s", unix.ByteSliceToString(uts.Sysname[:]), unix.ByteSliceToString(uts.Release[:]))
}

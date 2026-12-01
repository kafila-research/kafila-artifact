//go:build windows

package catalogue

import "golang.org/x/sys/windows"

// diskFree is how many bytes the volume holding dir can still give the
// caller, or false where it cannot say.
func diskFree(dir string) (int64, bool) {
	p, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return 0, false
	}
	var free, total, all uint64
	if err := windows.GetDiskFreeSpaceEx(p, &free, &total, &all); err != nil {
		return 0, false
	}
	return int64(free), true
}

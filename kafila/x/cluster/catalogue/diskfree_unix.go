//go:build !windows

package catalogue

import "golang.org/x/sys/unix"

// diskFree is how many bytes the filesystem holding dir can still give an
// ordinary user, or false where it cannot say.
func diskFree(dir string) (int64, bool) {
	var st unix.Statfs_t
	if err := unix.Statfs(dir, &st); err != nil {
		return 0, false
	}
	return statfsInt(st.Bavail) * statfsInt(st.Bsize), true
}

// statfsInt takes Statfs fields as int64, whatever integer type the platform
// declares them as (uint64 and int64 on Linux, uint64 and uint32 on macOS).
func statfsInt[T ~int32 | ~uint32 | ~int64 | ~uint64](v T) int64 { return int64(v) }

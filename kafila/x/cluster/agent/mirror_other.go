//go:build !darwin

package agent

// allocBacking holds a mirror buffer in host memory, which is off the device
// wherever the device has memory of its own.
func allocBacking(n int) (backing, error) {
	return backing{data: make([]byte, n)}, nil
}

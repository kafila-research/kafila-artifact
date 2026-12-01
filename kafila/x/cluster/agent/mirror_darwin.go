package agent

import (
	"os"
	"syscall"
)

// allocBacking maps a mirror buffer onto an unlinked file. On Apple silicon the
// CPU and GPU share one memory, so a heap copy would free nothing; a mapping
// lets the operating system page the parked cache out to disk.
func allocBacking(n int) (backing, error) {
	f, err := os.CreateTemp("", "kafila-kv-*")
	if err != nil {
		return backing{}, err
	}
	os.Remove(f.Name()) // lives as long as the descriptor
	if err := f.Truncate(int64(n)); err != nil {
		f.Close()
		return backing{}, err
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		f.Close()
		return backing{}, err
	}
	return backing{data: data, unmap: func() {
		syscall.Munmap(data)
		f.Close()
	}}, nil
}

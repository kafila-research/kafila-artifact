package mlx

// #include "generated.h"
import "C"

import (
	"fmt"
	"sync"
)

// Keeping to a machine's share.
//
// A machine offers a session part of its memory (--share), and the planner
// divides the model by that part. Nothing at run time held MLX to it: MLX's
// own ceiling is the whole device, so the buffers it keeps for reuse, and what
// a forward needs on top of the weights and the cache, grew into the memory
// the owner was promised, and a Mac answering prompts made everything else on
// it wait for memory.
//
// MLX's memory limit is soft, which is what makes it the right lever. Over it,
// MLX gives back the buffers it keeps for reuse before allocating, and runs
// one queued operation at a time until it is under again; no allocation fails.
//
// One thing counts as in use that is not on the device: a cache parked as
// CUDA managed memory (agent residency) is an MLX buffer whose pages are in
// host memory. Those bytes are added to the ceiling while they are parked,
// or every machine parking cache would be held over its limit and slowed to
// one operation at a time.

var share struct {
	sync.Mutex
	within  int64 // the share, or 0 where none is kept to
	spilled int64 // parked bytes MLX counts as in use
}

// setMemoryLimit sets MLX's memory limit. A variable so a test can watch the
// ceiling without MLX loaded.
var setMemoryLimit = func(limit int64) error {
	if _, err := LoadedLibraryPath(); err != nil {
		return err
	}
	var previous C.size_t
	return mlxCall("set memory limit failed", func() C.int {
		return C.mlx_set_memory_limit(&previous, C.size_t(limit))
	})
}

// KeepWithin holds MLX to bytes of device memory from now on, as a soft
// ceiling (above). Zero or less keeps to nothing and leaves MLX's own limit.
func KeepWithin(bytes int64) error {
	if bytes <= 0 {
		return nil
	}
	share.Lock()
	defer share.Unlock()
	if err := setMemoryLimit(bytes + share.spilled); err != nil {
		return fmt.Errorf("mlx: keep within %s: %w", PrettyBytes(int(bytes)), err)
	}
	share.within = bytes
	return nil
}

// Spilled adds delta bytes, which may be negative, to what is parked off the
// device while MLX still counts it as in use, and moves the ceiling with it.
func Spilled(delta int64) {
	share.Lock()
	defer share.Unlock()
	share.spilled = max(share.spilled+delta, 0)
	if share.within > 0 {
		_ = setMemoryLimit(share.within + share.spilled)
	}
}

// Within is the share MLX is kept to and what is parked on top of it, or
// zeros where no share is kept to.
func Within() (bytes, spilled int64) {
	share.Lock()
	defer share.Unlock()
	if share.within <= 0 {
		return 0, 0
	}
	return share.within, share.spilled
}

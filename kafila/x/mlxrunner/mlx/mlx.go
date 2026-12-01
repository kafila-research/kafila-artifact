package mlx

//go:generate go run generator/main.go -output=. ./include/mlx/c/*.h

// #cgo CXXFLAGS: -std=c++17
// #cgo CPPFLAGS: -I${SRCDIR}/include
// #cgo LDFLAGS: -lstdc++
// #cgo darwin LDFLAGS: -framework Foundation -framework Metal -framework Accelerate
// #include "generated.h"
// #include <string.h>
//
// static __thread char _mlx_last_error_msg[1024] = {0};
// static __thread int  _mlx_last_error_flag = 0;
//
// static void _mlx_capture_error_handler(const char* msg, void* data) {
//     (void)data;
//     strncpy(_mlx_last_error_msg, msg, sizeof(_mlx_last_error_msg) - 1);
//     _mlx_last_error_msg[sizeof(_mlx_last_error_msg) - 1] = '\0';
//     _mlx_last_error_flag = 1;
// }
//
// static void mlx_install_capture_handler(void) {
//     if (mlx_set_error_handler_) {
//         mlx_set_error_handler_(_mlx_capture_error_handler, NULL, NULL);
//     }
// }
//
// static void mlx_clear_last_error(void) {
//     _mlx_last_error_flag = 0;
//     _mlx_last_error_msg[0] = '\0';
// }
//
// static const char* mlx_get_last_error(void) {
//     return _mlx_last_error_flag ? _mlx_last_error_msg : "";
// }
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
)

func init() {
	// Replace the default exit(-1) error handler with one that captures
	// the error message so we can surface it in Go.
	C.mlx_install_capture_handler()
}

// Version returns the MLX core library version string.
func Version() string {
	str := C.mlx_string_new()
	defer C.mlx_string_free(str)
	C.mlx_version(&str)
	return C.GoString(C.mlx_string_data(str))
}

// mlxCall locks the goroutine to its OS thread so the thread-local error state
// is read from the same thread that executed fn.
func mlxCall(fallback string, fn func() C.int) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	C.mlx_clear_last_error()
	if fn() != 0 {
		msg := C.GoString(C.mlx_get_last_error())
		if msg == "" {
			msg = fallback
		}
		return fmt.Errorf("mlx: %s", msg)
	}
	return nil
}

// mlxCheck panics with the captured MLX error. Most array operations cannot
// recover from a failed graph construction or evaluation.
//
// It panics with an *Error rather than the message alone, so that the few
// callers that can recover, such as one loading an optional drafter, can tell
// MLX refusing work from a bug in this program (see AsError).
func mlxCheck(fallback string, fn func() C.int) {
	if err := mlxCall(fallback, fn); err != nil {
		panic(&Error{msg: err.Error()})
	}
}

// Error is MLX refusing an operation, such as an allocation the device has no
// room for.
type Error struct{ msg string }

func (e *Error) Error() string { return e.msg }

// OutOfMemory reports whether the device could not allocate what the
// operation needed.
func (e *Error) OutOfMemory() bool {
	m := strings.ToLower(e.msg)
	return strings.Contains(m, "out of memory") || strings.Contains(m, "failed to allocate") ||
		strings.Contains(m, "attempting to allocate") || strings.Contains(m, "insufficient memory")
}

// AsError finds the MLX error in something recovered from a panic, however
// the worker thread wrapped it, or reports false for anything else: a bug is
// not something to carry on from.
func AsError(recovered any) (*Error, bool) {
	var e *Error
	switch v := recovered.(type) {
	case *Error:
		return v, true
	case error:
		if errors.As(v, &e) {
			return e, true
		}
	}
	return nil, false
}

func doEval(outputs []*Array, async bool) {
	if len(outputs) == 0 {
		return
	}

	vector := C.mlx_vector_array_new()
	defer C.mlx_vector_array_free(vector)

	for _, output := range outputs {
		if output != nil && output.Valid() {
			C.mlx_vector_array_append_value(vector, output.ctx)
		}
	}

	mlxCheck("eval failed", func() C.int {
		if async {
			return C.mlx_async_eval(vector)
		}
		return C.mlx_eval(vector)
	})
}

func AsyncEval(outputs ...*Array) {
	doEval(outputs, true)
}

func Eval(outputs ...*Array) {
	doEval(outputs, false)
}

// MetalIsAvailable returns true if a Metal GPU is available.
func MetalIsAvailable() bool {
	var available C._Bool
	C.mlx_metal_is_available(&available)
	return bool(available)
}

// CUDAIsAvailable returns true if a CUDA GPU is available.
func CUDAIsAvailable() bool {
	var available C._Bool
	C.mlx_cuda_is_available(&available)
	return bool(available)
}

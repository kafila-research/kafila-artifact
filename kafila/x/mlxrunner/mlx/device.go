package mlx

// #include "generated.h"
// #include <stdlib.h>
import "C"

import (
	"fmt"
	"unsafe"
)

// DeviceName is what the default device calls itself, such as "Apple M3 Max"
// or "NVIDIA L40S", or "" where its backend does not say.
func DeviceName() string { return deviceInfo("device_name") }

// DeviceArchitecture is the default device's architecture, such as a CUDA
// device's compute capability, or "" where its backend does not say.
func DeviceArchitecture() string { return deviceInfo("architecture") }

// SmokeTest multiplies two small matrices on the default device and checks
// the answer. A device MLX can see and cannot compute on, such as a GPU too
// old for its kernels or a driver too old for its runtime, fails here rather
// than in the middle of loading a model.
func SmokeTest() (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("mlx: %v", r)
		}
	}()
	a := FromValues([]float32{1, 2, 3, 4}, 2, 2)
	b := FromValues([]float32{5, 6, 7, 8}, 2, 2)
	c := Matmul(a, b)
	Eval(c)
	got := c.Floats()
	want := []float32{19, 22, 43, 50}
	for i := range want {
		if i >= len(got) || got[i] != want[i] {
			return fmt.Errorf("mlx: the device computed %v for %v", got, want)
		}
	}
	return nil
}

func deviceInfo(key string) string {
	info := C.mlx_device_info_new()
	if err := mlxCall("get device info failed", func() C.int {
		return C.mlx_device_info_get(&info, DefaultDevice().ctx)
	}); err != nil {
		C.mlx_device_info_free(info)
		return ""
	}
	defer C.mlx_device_info_free(info)

	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))

	var name *C.char
	if err := mlxCall("device name unavailable", func() C.int {
		return C.mlx_device_info_get_string(&name, info, ckey)
	}); err != nil || name == nil {
		return ""
	}
	return C.GoString(name)
}

// Backend names which of MLX's backends drives the GPU: "metal", "cuda", or
// "cpu" where there is no GPU to drive.
func Backend() string {
	switch {
	case MetalIsAvailable():
		return "metal"
	case CUDAIsAvailable():
		return "cuda"
	default:
		return "cpu"
	}
}

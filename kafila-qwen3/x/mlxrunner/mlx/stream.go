package mlx

// #include "generated.h"
import "C"

import "log/slog"

type Device struct {
	ctx C.mlx_device
}

func (d Device) LogValue() slog.Value {
	str := C.mlx_string_new()
	defer C.mlx_string_free(str)
	C.mlx_device_tostring(&str, d.ctx)
	return slog.StringValue(C.GoString(C.mlx_string_data(str)))
}

var (
	defaultDevice    Device
	defaultDeviceSet bool
	defaultStream    Stream
	defaultStreamSet bool
)

func resetDefaultStreamCache() {
	defaultDeviceSet = false
	defaultStreamSet = false
}

// BindThread makes the calling OS thread the one the cached default stream
// belongs to.
//
// MLX gives every thread its own default stream, and an array records the
// stream it was built on. Evaluating that array from another thread throws
// "There is no Stream(gpu, 0) in current thread", because the command encoder
// lives in the thread that made it. This package caches the stream so ops do
// not pay a lookup each time, and that cache is correct exactly as long as one
// thread does the MLX work — so a thread about to do its own has to say so, and
// the cache is rebuilt against it on the next use.
//
// Lock the goroutine to its thread before calling, and keep it locked for as
// long as the arrays are alive. mlxthread does both; anything driving MLX
// outside it, tests included, must do the same.
//
// Only the stream is rebound. MLX's default device is one process-wide static,
// so it means the same thing on every thread; the default stream is the piece
// that is per-thread.
//
// The previous handle is not freed. It is one small allocation, binding happens
// once per thread rather than per operation, and freeing a handle that an
// in-flight operation still reads would be the worse trade.
func BindThread() {
	defaultStreamSet = false
}

func DefaultDevice() Device {
	if !defaultDeviceSet {
		d := C.mlx_device_new()
		C.mlx_get_default_device(&d)
		defaultDevice = Device{d}
		defaultDeviceSet = true
	}

	return defaultDevice
}

// GPUIsAvailable returns true if a GPU device is available.
func GPUIsAvailable() bool {
	dev := C.mlx_device_new_type(C.MLX_GPU, 0)
	defer C.mlx_device_free(dev)
	var avail C.bool
	C.mlx_device_is_available(&avail, dev)
	return bool(avail)
}

// SetDefaultDeviceGPU sets the default MLX device to GPU.
func SetDefaultDeviceGPU() {
	dev := C.mlx_device_new_type(C.MLX_GPU, 0)
	C.mlx_set_default_device(dev)
	C.mlx_device_free(dev)
	resetDefaultStreamCache()
}

type Stream struct {
	ctx C.mlx_stream
}

func (s Stream) LogValue() slog.Value {
	str := C.mlx_string_new()
	defer C.mlx_string_free(str)
	C.mlx_stream_tostring(&str, s.ctx)
	return slog.StringValue(C.GoString(C.mlx_string_data(str)))
}

func DefaultStream() Stream {
	if !defaultStreamSet {
		s := C.mlx_stream_new()
		C.mlx_get_default_stream(&s, DefaultDevice().ctx)
		defaultStream = Stream{s}
		defaultStreamSet = true
	}

	return defaultStream
}

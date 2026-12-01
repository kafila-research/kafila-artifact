package mlx

/*
#cgo !windows LDFLAGS: -ldl
#include <stddef.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>
static void* kafila_open(const char* path) { return (void*)LoadLibraryA(path); }
static void* kafila_sym(void* h, const char* name) { return (void*)GetProcAddress((HMODULE)h, name); }
#else
#include <dlfcn.h>
static void* kafila_open(const char* path) { return dlopen(path, RTLD_NOW | RTLD_GLOBAL); }
static void* kafila_sym(void* h, const char* name) { return dlsym(h, name); }
#endif

typedef struct { int type; int id; } kafilaMemLocation;
typedef int (*kafilaPrefetchFn)(const void*, size_t, kafilaMemLocation, unsigned int, void*);
typedef int (*kafilaSyncFn)(void);

static kafilaPrefetchFn kafilaPrefetch;
static kafilaSyncFn kafilaSync;

static int kafila_prefetch_open(const char* path, const char* prefetch) {
	void* h = kafila_open(path);
	if (!h) return 1;
	kafilaPrefetch = (kafilaPrefetchFn)kafila_sym(h, prefetch);
	kafilaSync = (kafilaSyncFn)kafila_sym(h, "cudaDeviceSynchronize");
	return (kafilaPrefetch && kafilaSync) ? 0 : 2;
}
// where: 1 = device 0, 2 = host
static int kafila_prefetch(const void* p, size_t n, int where) {
	kafilaMemLocation loc = { where, 0 };
	return kafilaPrefetch(p, n, loc, 0, 0);
}
static int kafila_prefetch_sync(void) { return kafilaSync(); }
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"sync"
	"unsafe"
)

// ErrPrefetchUnsupported means this build cannot move arrays between device
// and host memory: there is no CUDA runtime to ask, as on a Mac, where the two
// are one memory anyway.
var ErrPrefetchUnsupported = errors.New("mlx: prefetch needs the CUDA runtime")

var prefetchOnce = sync.OnceValue(func() error {
	path, symbol, err := cudaRuntime()
	if err != nil {
		return err
	}
	cpath, csym := C.CString(path), C.CString(symbol)
	defer C.free(unsafe.Pointer(cpath))
	defer C.free(unsafe.Pointer(csym))
	if rc := C.kafila_prefetch_open(cpath, csym); rc != 0 {
		return fmt.Errorf("%w: %s did not load (%d)", ErrPrefetchUnsupported, path, rc)
	}
	return nil
})

// cudaRuntime is the CUDA runtime MLX was built with, and the name its
// location-taking prefetch goes by.
//
// It is the one shipped beside the MLX library, never whichever the system
// search finds first. A machine can carry a newer toolkit than its driver can
// run: a 4090 on driver 570 had CUDA 13 installed beside the 12.8 that MLX was
// built with, and a prefetch through the CUDA 13 runtime failed with "driver
// insufficient" while MLX itself ran fine.
//
// The prefetch is cudaMemPrefetchAsync from CUDA 13, and cudaMemPrefetchAsync_v2
// in CUDA 12, where the plain name is an older call taking a device number.
func cudaRuntime() (path, symbol string, err error) {
	lib, err := LoadedLibraryPath()
	if err != nil {
		return "", "", ErrPrefetchUnsupported
	}
	pattern, version := "libcudart.so.*", regexp.MustCompile(`^libcudart\.so\.(\d+)$`)
	if runtime.GOOS == "windows" {
		pattern, version = "cudart64_*.dll", regexp.MustCompile(`^cudart64_(\d+)\.dll$`)
	}
	matches, _ := filepath.Glob(filepath.Join(filepath.Dir(lib), pattern))
	for _, m := range matches {
		v := version.FindStringSubmatch(filepath.Base(m))
		if v == nil {
			continue
		}
		major, _ := strconv.Atoi(v[1])
		if _, err := os.Stat(m); err != nil {
			continue
		}
		if major >= 13 {
			return m, "cudaMemPrefetchAsync", nil
		}
		return m, "cudaMemPrefetchAsync_v2", nil
	}
	// MLX shipped no CUDA runtime, so this is not a CUDA build.
	return "", "", ErrPrefetchUnsupported
}

// CUDARuntime names the CUDA runtime shipped beside the MLX library, such as
// "libcudart.so.12", or "" where MLX is not a CUDA build.
func CUDARuntime() string {
	path, _, err := cudaRuntime()
	if err != nil {
		return ""
	}
	return filepath.Base(path)
}

// Prefetch moves arrays' storage to host memory (toHost) or back to the
// device, and waits for it.
//
// MLX keeps compute buffers in device memory and moves a buffer to CUDA managed
// memory the first time the host touches it; managed pages can then be placed
// on either side by the driver. Touching each array here makes that move, which
// is a one-off per buffer while writes stay in place, and the prefetch places
// the pages. The arrays must be evaluated and contiguous.
func Prefetch(toHost bool, arrays ...*Array) error {
	if err := prefetchOnce(); err != nil {
		return err
	}
	where := C.int(1)
	if toHost {
		where = 2
	}
	for _, a := range arrays {
		if a == nil {
			continue
		}
		raw, release, err := a.RawBytes()
		if err != nil {
			return err
		}
		if len(raw) > 0 {
			rc := C.kafila_prefetch(unsafe.Pointer(&raw[0]), C.size_t(len(raw)), where)
			release()
			if rc != 0 {
				return fmt.Errorf("mlx: cudaMemPrefetchAsync failed: %d", rc)
			}
		} else {
			release()
		}
	}
	C.kafila_prefetch_sync()
	return nil
}

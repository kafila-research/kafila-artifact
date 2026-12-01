package mlx

// #include "generated.h"
import "C"

import (
	"encoding/binary"
	"fmt"
	"log/slog"
	"reflect"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ollama/ollama/logutil"
)

type Array struct {
	ctx    C.mlx_array
	name   string
	pinned atomic.Int32

	// owner names the request that created this array, or is empty for one
	// made outside any request — model weights, load-time temporaries. Sweep
	// frees only the caller's own, so concurrent requests cannot free each
	// other's live intermediates.
	owner string
}

var (
	arrays   []*Array
	arraysMu sync.Mutex
)

// constructor utilities

// currentOwner names the request whose arrays are being created.
//
// Guarded by arraysMu rather than made atomic because it is read and written
// together with the registry. It is empty outside a request, which is where
// model weights and load-time temporaries land.
var currentOwner string

// SetOwner attributes arrays created from now on to a request, and returns the
// previous owner so a caller can restore it.
//
// All MLX work runs on one locked thread and one piece at a time, so a single
// package-level owner is unambiguous: whoever is creating arrays right now is
// the one whose hop is running.
func SetOwner(owner string) string {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	previous := currentOwner
	currentOwner = owner
	return previous
}

func New(name string) *Array {
	t := &Array{name: name}

	if tracing {
		traceScratch = append(traceScratch, t)
	} else {
		arraysMu.Lock()
		defer arraysMu.Unlock()

		t.owner = currentOwner
		arrays = append(arrays, t)
	}

	return t
}

type scalarTypes interface {
	~bool | ~int | ~float32 | ~float64 | ~complex64
}

func FromValue[T scalarTypes](t T) *Array {
	tt := New("")
	switch v := any(t).(type) {
	case bool:
		tt.ctx = C.mlx_array_new_bool(C.bool(v))
	case int:
		tt.ctx = C.mlx_array_new_int(C.int(v))
	case float32:
		tt.ctx = C.mlx_array_new_float32(C.float(v))
	case float64:
		tt.ctx = C.mlx_array_new_float64(C.double(v))
	case complex64:
		tt.ctx = C.mlx_array_new_complex(C.float(real(v)), C.float(imag(v)))
	default:
		panic("unsupported type")
	}
	return tt
}

type arrayTypes interface {
	~bool | ~uint8 | ~uint16 | ~uint32 | ~uint64 |
		~int8 | ~int16 | ~int32 | ~int64 |
		~float32 | ~float64 |
		~complex64
}

func FromValues[S ~[]E, E arrayTypes](s S, shape ...int) *Array {
	if len(shape) == 0 {
		panic("shape must be provided for non-scalar tensors")
	}

	cShape := make([]C.int, len(shape))
	for i := range shape {
		cShape[i] = C.int(shape[i])
	}

	var dtype DType
	switch reflect.TypeOf(s).Elem().Kind() {
	case reflect.Bool:
		dtype = DTypeBool
	case reflect.Uint8:
		dtype = DTypeUint8
	case reflect.Uint16:
		dtype = DTypeUint16
	case reflect.Uint32:
		dtype = DTypeUint32
	case reflect.Uint64:
		dtype = DTypeUint64
	case reflect.Int8:
		dtype = DTypeInt8
	case reflect.Int16:
		dtype = DTypeInt16
	case reflect.Int32:
		dtype = DTypeInt32
	case reflect.Int64:
		dtype = DTypeInt64
	case reflect.Float32:
		dtype = DTypeFloat32
	case reflect.Float64:
		dtype = DTypeFloat64
	case reflect.Complex64:
		dtype = DTypeComplex64
	default:
		panic("unsupported type")
	}

	bts := make([]byte, binary.Size(s))
	if _, err := binary.Encode(bts, binary.LittleEndian, s); err != nil {
		panic(err)
	}

	tt := New("")
	tt.ctx = C.mlx_array_new_data(unsafe.Pointer(&bts[0]), unsafe.SliceData(cShape), C.int(len(cShape)), C.mlx_dtype(dtype))
	return tt
}

func (t *Array) Set(other *Array) {
	C.mlx_array_set(&t.ctx, other.ctx)
}

func (t *Array) Clone() *Array {
	tt := New(t.name)
	C.mlx_array_set(&tt.ctx, t.ctx)
	return tt
}

// lifecycle utilities

// Pin marks arrays as in-use so they are retained during Sweep.
func Pin(s ...*Array) {
	for _, t := range s {
		if t != nil {
			t.pinned.Add(1)
		}
	}
}

// Unpin marks arrays as no longer in-use, allowing Sweep to free them.
func Unpin(s ...*Array) {
	for _, t := range s {
		if t != nil {
			if t.pinned.Add(-1) < 0 {
				panic(fmt.Sprintf("mlx.Unpin: negative pin count on array %q", t.name))
			}
		}
	}
}

// Sweep releases the caller's unpinned arrays, primarily intermediate tensors.
// MLX will truly free them when there are no other references, including
// dependencies in the graph.
//
// Only arrays belonging to the current owner are considered. Requests run
// concurrently and each sweeps as it goes, so a sweep that freed everything
// unpinned would free another request's live intermediates — which does not
// fault where it happened but somewhere later, as a tensor of the wrong rank.
// Outside a request the owner is empty and this sweeps the arrays that were
// also made outside one.
func Sweep() {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	owner := currentOwner
	n := 0
	for _, t := range arrays {
		switch {
		case !t.Valid():
			// Already freed; drop the entry.
		case t.owner != owner || t.pinned.Load() > 0:
			arrays[n] = t
			n++
		default:
			C.mlx_array_free(t.ctx)
			t.ctx.ctx = nil
		}
	}
	arrays = arrays[:n]
}

// FreeAll releases every array this process holds, pinned or not and whoever
// made it, and reports how many it freed.
//
// It is for a process giving up everything it loaded in order to load
// something else, as a session does when it changes model. Only call it once
// nothing will touch an array again: every thread that uses MLX has stopped,
// and nothing still holds a result. An array used after this is a crash, and
// not necessarily where it was used.
func FreeAll() int {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	freed := 0
	for _, t := range arrays {
		if t.Valid() {
			C.mlx_array_free(t.ctx)
			t.ctx.ctx = nil
			freed++
		}
	}
	arrays = arrays[:0]
	return freed
}

// FreeOwned releases every array owner made, pinned or not, and reports how
// many it freed.
//
// It is for work abandoned partway, such as a model whose load ran out of
// memory after pinning some of its weights: Sweep leaves pinned arrays alone,
// and nothing will ever unpin them. Only call it for an owner nothing else
// shares and nothing will touch again.
func FreeOwned(owner string) int {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	freed, n := 0, 0
	for _, t := range arrays {
		switch {
		case !t.Valid():
		case t.owner != owner:
			arrays[n] = t
			n++
		default:
			C.mlx_array_free(t.ctx)
			t.ctx.ctx = nil
			freed++
		}
	}
	arrays = arrays[:n]
	return freed
}

// OwnerOf reports which request created an array.
//
// An array carries its origin, so code handed one can attribute follow-on work
// to the same request without the owner being threaded alongside it. Empty for
// anything made outside a request.
func OwnerOf(t *Array) string {
	if t == nil {
		return ""
	}
	arraysMu.Lock()
	defer arraysMu.Unlock()
	return t.owner
}

// Disown hands a request's surviving arrays back to no owner.
//
// Called when a request ends. Anything of its own that is still pinned outlives
// it — a cache another request will read, say — and would otherwise be swept by
// whichever later request happened to be given the same name.
func Disown(owner string) {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	for _, t := range arrays {
		if t.owner == owner {
			t.owner = ""
		}
	}
}

// misc. utilities

func (t *Array) Valid() bool {
	return t.ctx.ctx != nil
}

func (t *Array) String() string {
	str := C.mlx_string_new()
	defer C.mlx_string_free(str)
	C.mlx_array_tostring(&str, t.ctx)
	return strings.TrimSpace(C.GoString(C.mlx_string_data(str)))
}

func (t *Array) LogValue() slog.Value {
	attrs := []slog.Attr{
		slog.String("name", t.name),
		slog.Int("pinned", int(t.pinned.Load())),
	}
	if t.Valid() {
		attrs = append(attrs,
			slog.Any("dtype", t.DType()),
			slog.Any("shape", t.Dims()),
			slog.Int("num_bytes", t.NumBytes()),
		)
	}
	return slog.GroupValue(attrs...)
}

// shape utilities

func (t *Array) Size() int {
	return int(C.mlx_array_size(t.ctx))
}

func (t *Array) NumBytes() int {
	return int(C.mlx_array_nbytes(t.ctx))
}

func (t *Array) NumDims() int {
	return int(C.mlx_array_ndim(t.ctx))
}

func (t *Array) Dims() []int {
	dims := make([]int, t.NumDims())
	for i := range dims {
		dims[i] = t.Dim(i)
	}

	return dims
}

func (t *Array) Dim(dim int) int {
	return int(C.mlx_array_dim(t.ctx, C.int(dim)))
}

func (t *Array) DType() DType {
	return DType(C.mlx_array_dtype(t.ctx))
}

// data utilities

func (t *Array) Int() int32 {
	if dt := t.DType(); dt != DTypeInt32 {
		panic(fmt.Sprintf("mlx: Int requires a DTypeInt32 array, got %v", dt))
	}
	var item C.int32_t
	C.mlx_array_item_int32(&item, t.ctx)
	return int32(item)
}

func (t *Array) Float() float32 {
	if dt := t.DType(); dt != DTypeFloat32 {
		panic(fmt.Sprintf("mlx: Float requires a DTypeFloat32 array, got %v", dt))
	}
	var item C.float
	C.mlx_array_item_float32(&item, t.ctx)
	return float32(item)
}

func (t *Array) Ints() []int32 {
	if dt := t.DType(); dt != DTypeInt32 {
		panic(fmt.Sprintf("mlx: Ints requires DTypeInt32, got %v", dt))
	}
	Eval(t)
	ints := make([]int32, t.Size())
	copy(ints, unsafe.Slice((*int32)(unsafe.Pointer(C.mlx_array_data_int32(t.ctx))), len(ints)))
	return ints
}

func (t *Array) Floats() []float32 {
	if dt := t.DType(); dt != DTypeFloat32 {
		panic(fmt.Sprintf("mlx: Floats requires DTypeFloat32, got %v", dt))
	}
	Eval(t)
	floats := make([]float32, t.Size())
	copy(floats, unsafe.Slice((*float32)(unsafe.Pointer(C.mlx_array_data_float32(t.ctx))), len(floats)))
	return floats
}

func (t *Array) Save(name string) error {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	C.mlx_save(cName, t.ctx)
	return nil
}

// LogArrays logs all live arrays, sorted by size
func LogArrays() {
	arraysMu.Lock()
	defer arraysMu.Unlock()
	sort.Slice(arrays, func(i, j int) bool {
		return arrays[i].NumBytes() > arrays[j].NumBytes()
	})

	var total int
	for _, t := range arrays {
		nb := t.NumBytes()
		total += nb
		logutil.Trace(fmt.Sprintf("tensor %-60s %5s %5s pinned=%d %v", t.name, t.DType(), PrettyBytes(nb), t.pinned.Load(), t.Dims()))
	}
	logutil.Trace(fmt.Sprintf("tensors total: %d, size: %s, active: %s", len(arrays), PrettyBytes(total), PrettyBytes(ActiveMemory())))
}

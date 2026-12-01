package agent

import (
	"errors"
	"fmt"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// A mirror is a session's key/value cache held off the device, in the same
// layout as the device buffers, so a parked session can be dropped from the
// device and rebuilt from it exactly.
//
// It is kept current lazily: a park copies only the positions written since
// the session was last parked, which in decode is about one token a lap, and
// only the first park of a session copies the whole cache. Nothing is added to
// a frame's critical path.
//
// It is portable. Positions are read through MLX's own byte interface, and the
// backing store is chosen for the platform: host memory where the device has
// its own (CUDA), and a memory-mapped file where the CPU and GPU share one pool
// (Apple silicon), so that the operating system can page it out to disk. Host
// memory would free nothing there.

// errReleased is a restore of a session whose request has ended.
var errReleased = errors.New("agent: session released while parked")

// spillable is a cache whose storage can be unloaded and loaded back.
type spillable interface {
	buffered
	Offset() int
	Unload()
	Load(keys, values *mlx.Array)
}

type layerMirror struct {
	k, v  backing
	shape []int // [B, H, capacity, D] of the device buffers
	dimV  int
	dtype mlx.DType
}

type sessionMirror struct {
	layers []layerMirror
	synced int // positions copied so far
}

// backing is one mirror buffer, allocated by allocBacking as the platform
// wants it (mirror_darwin.go, mirror_other.go).
type backing struct {
	data  []byte
	unmap func() // set when data is a mapping rather than heap memory
}

func (b *backing) release() {
	if b.unmap != nil {
		b.unmap()
	}
	*b = backing{}
}

func (m *sessionMirror) release() {
	for i := range m.layers {
		m.layers[i].k.release()
		m.layers[i].v.release()
	}
	m.layers = nil
}

// placeRows copies n positions of one head-major array, laid out [B*H, n, D]
// in src, into dst laid out [B*H, capacity, D], starting at position from.
func placeRows(dst []byte, rows, capacity, rowBytes, from int, src []byte, n int) {
	for r := range rows {
		copy(dst[(r*capacity+from)*rowBytes:(r*capacity+from+n)*rowBytes], src[r*n*rowBytes:(r+1)*n*rowBytes])
	}
}

// growRows re-lays a mirror at a larger capacity, keeping the first used
// positions of every row.
func growRows(dst, src []byte, rows, oldCap, newCap, rowBytes, used int) {
	for r := range rows {
		copy(dst[r*newCap*rowBytes:(r*newCap+used)*rowBytes], src[r*oldCap*rowBytes:(r*oldCap+used)*rowBytes])
	}
}

// sync brings the mirror level with the caches: positions written since the
// last sync are read from the device in one transfer, and a mirror whose
// device buffers have grown is re-laid first. Must run on the MLX thread.
func (m *sessionMirror) sync(caches []spillable) error {
	if len(m.layers) != len(caches) {
		m.release()
		m.layers = make([]layerMirror, len(caches))
		m.synced = 0
	}
	offset := 0
	for _, c := range caches {
		offset = max(offset, c.Offset())
	}
	if offset < m.synced {
		m.synced = offset // rewound: what lies past the offset is stale and unused
	}

	var parts []*mlx.Array
	for i, c := range caches {
		bufs := c.Buffers()
		if len(bufs) != 2 {
			continue
		}
		k, v := bufs[0], bufs[1]
		shape, dimV := k.Dims(), v.Dims()[3]
		es := k.DType().ItemSize()
		l := &m.layers[i]
		if l.shape == nil || l.shape[2] != shape[2] {
			rows, capacity := shape[0]*shape[1], shape[2]
			nk, err := allocBacking(rows * capacity * shape[3] * es)
			if err != nil {
				return err
			}
			nv, err := allocBacking(rows * capacity * dimV * es)
			if err != nil {
				return err
			}
			if l.shape != nil {
				growRows(nk.data, l.k.data, rows, l.shape[2], capacity, shape[3]*es, m.synced)
				growRows(nv.data, l.v.data, rows, l.shape[2], capacity, dimV*es, m.synced)
				l.k.release()
				l.v.release()
			}
			l.k, l.v, l.shape, l.dimV, l.dtype = nk, nv, shape, dimV, k.DType()
		}
		if offset > m.synced {
			span := func(a *mlx.Array) *mlx.Array {
				return mlx.Flatten(mlx.Contiguous(a.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(m.synced, offset), mlx.Slice()), false))
			}
			parts = append(parts, span(k), span(v))
		}
	}
	if len(parts) == 0 {
		return nil
	}

	raw, err := mlx.Concatenate(parts, 0).Bytes()
	if err != nil {
		return err
	}
	n, at := offset-m.synced, 0
	for i := range m.layers {
		l := &m.layers[i]
		if l.shape == nil {
			continue
		}
		rows, es := l.shape[0]*l.shape[1], l.dtype.ItemSize()
		for _, side := range []struct {
			dst []byte
			dim int
		}{{l.k.data, l.shape[3]}, {l.v.data, l.dimV}} {
			size := rows * n * side.dim * es
			if at+size > len(raw) {
				return fmt.Errorf("agent: mirror read %d bytes, expected more", len(raw))
			}
			placeRows(side.dst, rows, l.shape[2], side.dim*es, m.synced, raw[at:at+size], n)
			at += size
		}
	}
	m.synced = offset
	return nil
}

// load rebuilds the device buffers from the mirror. Must run on the MLX thread.
func (m *sessionMirror) load(caches []spillable) error {
	if len(m.layers) != len(caches) {
		return errReleased
	}
	var built []*mlx.Array
	for i, c := range caches {
		l := &m.layers[i]
		if l.shape == nil {
			continue
		}
		vshape := append([]int(nil), l.shape...)
		vshape[3] = l.dimV
		k, err := mlx.FromBytes(l.k.data, l.dtype, l.shape...)
		if err != nil {
			return err
		}
		v, err := mlx.FromBytes(l.v.data, l.dtype, vshape...)
		if err != nil {
			return err
		}
		c.Load(k, v)
		built = append(built, k, v)
	}
	mlx.Eval(built...)
	// Where the device has memory of its own, the rebuilt buffers start out in
	// host-resident managed memory and would otherwise migrate page by page on
	// first use; move them in bulk now. Where memory is shared there is nothing
	// to move, and this reports it cannot.
	if err := mlx.Prefetch(false, built...); err != nil && !errors.Is(err, mlx.ErrPrefetchUnsupported) {
		return err
	}
	return nil
}

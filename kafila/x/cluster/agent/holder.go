package agent

import (
	"fmt"
	"time"

	"github.com/ollama/ollama/x/cluster/ring"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// shardHolder adapts the MLX shard to the ring's interface.
//
// The whole adaptation is the dtype: the shard works in the engine's enum and
// the wire works in names, and the conversion belongs on this side of the seam
// because it is the engine that has an opinion about which names exist.
type shardHolder struct{ *Shard }

// Hint passes the head's word on the next request through to the shard.
func (s shardHolder) Hint(sequence, next string) { s.Shard.Hint(sequence, next) }

func (s shardHolder) Forward(sequence, dtype string, shape []int, payload []byte,
	seqOffsets, seqQueryLens []int32,
) (string, []int, []byte, error) {
	var dt mlx.DType
	if err := dt.UnmarshalJSON([]byte(`"` + dtype + `"`)); err != nil {
		return "", nil, nil, fmt.Errorf("agent: unknown dtype %q", dtype)
	}

	outDType, outShape, out, err := s.Shard.ForwardBytes(sequence, dt, shape, payload, seqOffsets, seqQueryLens)
	if err != nil {
		return "", nil, nil, err
	}
	return outDType.String(), outShape, out, nil
}

// ServeRing loads a shard and wires it into the ring.
//
// The ring half of this moved to x/cluster/ring, which knows nothing about an
// inference engine. What is left here is the part that does: turning a model
// name into something that can apply blocks.
func ServeRing(spec ring.NodeSpec, t ring.Transport, dialTimeout time.Duration) (*ring.RingNode, error) {
	s, err := LoadForRing(spec)
	if err != nil {
		return nil, err
	}
	return ServeLoaded(spec, t, dialTimeout, s)
}

// LoadForRing loads a stage's shard on a thread of its own, ready for
// ServeLoaded. It is the part of joining a ring that needs no network, so a
// session can do it while the paths to its neighbours are still being found.
func LoadForRing(spec ring.NodeSpec) (*Shard, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}

	thread, err := StartThread("shard" + spec.Blocks.String())
	if err != nil {
		return nil, err
	}

	s, err := Load(thread, Config{
		ModelName:  spec.Model,
		Assignment: spec.Assignment(),
		Model:      spec.ModelSpec(),
	})
	if s != nil {
		s.SetKVBudget(spec.KVBudget)
	}
	return s, err
}

// ServeLoaded joins the ring with a shard LoadForRing loaded.
func ServeLoaded(spec ring.NodeSpec, t ring.Transport, dialTimeout time.Duration, s *Shard) (*ring.RingNode, error) {
	return ring.Serve(spec, t, dialTimeout, shardHolder{s})
}

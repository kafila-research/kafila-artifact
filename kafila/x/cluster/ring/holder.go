package ring

import (
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Holder is what a ring node needs from whatever holds its blocks.
//
// Not called Stage: that name is taken by a *remote* downstream node, and this
// is the local one. The distinction is worth keeping in the names, because
// confusing the two is confusing a network hop for a function call.
//
// It is deliberately narrow, and deliberately says nothing about MLX. A ring
// node's job is to accept a frame, have its blocks applied to it, and pass it
// on; none of that requires knowing what applied them. Keeping the interface in
// wire terms — a dtype is a name, a payload is bytes — is what allows a node to
// be built without linking an inference engine.
//
// That matters for two things beyond tidiness. A second backend is on the
// roadmap and is exactly a second implementation of this. And a node that holds
// no model at all can still take part in the protocol, which is what makes ring
// behaviour measurable at a scale no set of accelerators would reach.
type Holder interface {
	// Blocks is the range this stage holds, and is how a stage names itself in
	// a frame's reports.
	Blocks() shard.Range

	// Forward applies this stage's blocks to an activation and returns the
	// result, described the same way it arrived.
	Forward(sequence, dtype string, shape []int, payload []byte,
		seqOffsets, seqQueryLens []int32) (outDType string, outShape []int, out []byte, err error)

	// Offset is how far this stage's cache has advanced for a request, which is
	// what alignment compares across the ring.
	Offset(sequence string) int

	// Release frees one request's cache state; Reset frees all of it.
	Release(sequence string) error
	Reset() error
}

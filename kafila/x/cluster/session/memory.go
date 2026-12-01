package session

import "github.com/ollama/ollama/x/mlxrunner/shard"

// What a stage has to hold, as against what it has to read.
//
// These are different questions and the planner needs both. cost.go prices the
// bytes a stage reads per token, which decides how fast it is. This decides
// whether it can take the blocks at all — and a division that is fastest on
// paper is worth nothing if the machine cannot hold it.
//
// It is also deliberately not the catalogue's question. The catalogue answers
// "which models could this group run", before anything is chosen or fetched;
// this answers "given this model, how many blocks will this machine take",
// which is part of dividing one. Keeping them apart is why this package does
// not import that one.
//
// # The cache is the term that matters
//
// A block's weights on Qwen3-0.6B are 31.5 MB. Its key-value cache at the
// model's full context is 168 MB — five times the weights, and it is the term a
// planner counting only weights leaves out. Such a plan loads successfully and
// then runs out of memory partway through serving, which is the worst of the
// available failures: late, and after everyone has waited for the weights.

// Room is what a model costs a machine to hold, per block and once.
type Room struct {
	// BlockBytes is one block's weights, and HeadBytes what the head keeps
	// resident on top of its blocks.
	BlockBytes int64
	HeadBytes  int64

	// KVPerBlock is the cache one block needs for the context and concurrency
	// the session intends to serve.
	KVPerBlock int64

	// Residency means a node keeps on its device only the cache its memory
	// has room for, parking the rest off the device and restoring each
	// request ahead of its frame (agent residency). A node then needs room for
	// one request's cache at full context, KVPerRequest per block, because the
	// request whose frame is arriving must be resident; whatever else its
	// memory holds becomes its budget (Budget).
	Residency    bool
	KVPerRequest int64
}

// RoomOf works out what one block costs, for a session serving this much
// context to this many people at once.
//
// A zero context means the model's own maximum, which is the conservative
// reading: a session that does not say what it will serve should be planned for
// what it *could* be asked to serve, because the alternative is a plan that
// works until somebody sends a long prompt.
func RoomOf(spec shard.Model, context, concurrency int) Room {
	if concurrency < 1 {
		concurrency = 1
	}
	if context <= 0 || (spec.Context > 0 && context > spec.Context) {
		context = spec.Context
	}
	return Room{
		BlockBytes:   spec.BlockBytes,
		HeadBytes:    spec.HeadResident,
		KVPerBlock:   spec.KVBytesPerToken * int64(context) * int64(concurrency),
		KVPerRequest: spec.KVBytesPerToken * int64(context),
	}
}

// Known reports whether the model said enough to bound anything. A checkpoint
// whose manifest and config did not yield block sizes is planned without a
// memory limit, which is what happened before this existed.
func (r Room) Known() bool { return r.BlockBytes > 0 }

// MaxBlocks is how many blocks a machine can hold, as an ordinary stage or as
// the head. Zero means unbounded, which is what an unknown machine gets: a
// machine that could not report its memory is not a machine with none.
func (r Room) MaxBlocks(c Capability, head bool) int {
	if !r.Known() || c.WorkingSet <= 0 {
		return 0
	}
	free := c.WorkingSet
	if head {
		free -= r.HeadBytes
	}
	if free <= 0 {
		return -1 // cannot hold even the indivisible part
	}
	per := r.BlockBytes + r.kvFloor()
	if per <= 0 {
		return 0
	}
	// Room for less than one block is room for none, which is not the zero
	// that means unbounded. Read as zero, it let a 24 GB head that had room
	// for the embedding and a 19 GB drafter but not one block beside them
	// take fourteen, and the head ran out of memory loading its drafter.
	n := int(free / per)
	if n < 1 {
		return -1
	}
	return n
}

// kvFloor is the cache one block must keep on the device: every request's at
// full context, or under residency the one request whose frame is arriving.
func (r Room) kvFloor() int64 {
	if r.Residency {
		return r.KVPerRequest
	}
	return r.KVPerBlock
}

// Budget is the cache a node holding blocks keeps on its device under
// residency: whatever its memory has left once it holds its weights, and the
// embedding and drafter if it is the head.
//
// Zero means the node keeps every request resident, which is what it gets
// without residency, where its memory was not reported, and where what is
// left covers every request anyway: a budget that could never park anything
// would only make the node count what it holds for nothing.
func (r Room) Budget(c Capability, head bool, blocks int) int64 {
	if !r.Residency || !r.Known() || c.WorkingSet <= 0 {
		return 0
	}
	free := c.WorkingSet - int64(blocks)*r.BlockBytes
	if head {
		free -= r.HeadBytes
	}
	if free >= int64(blocks)*r.KVPerBlock {
		return 0
	}
	return max(free, int64(blocks)*r.KVPerRequest)
}

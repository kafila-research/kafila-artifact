package ring

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// NodeSpec describes one process's part in a split.
//
// A node is one shard in one process. That is not a simplification for the
// demo: two shards evaluating concurrently inside a single process deadlock
// inside MLX, which keeps global state that is not built for several
// independent models at once. One shard per process is the shape that works and
// the shape a cluster has anyway.
type NodeSpec struct {
	// Model is the safetensors model every node loads its slice of.
	Model string

	// Blocks is the half-open block range this node owns.
	Blocks shard.Range

	// Head and Tail say which ends of the pipeline this node holds. The head
	// embeds tokens, unembeds and samples; the tail applies the final norm.
	Head bool
	Tail bool

	// Listen is the address a non-head node serves on.
	Listen string

	// Stages are the addresses of the nodes downstream of this one, in
	// pipeline order. Only the head sets these.
	Stages []string

	// StageBlocks are the block ranges those nodes own, in the same order.
	// The head does not need them to run, but reporting the topology without
	// them leaves a dashboard unable to say who holds what.
	StageBlocks []shard.Range

	// TotalBlocks is the model's full block count, used to check the plan
	// covers it.
	TotalBlocks int

	// Concurrency is how many requests this session will serve at once.
	//
	// It has to travel with the plan because the two ends of it have to agree.
	// The planner sets memory aside for this many requests on every node, and
	// the runner decides how many to admit; when they disagree, one of them is
	// wrong in a way nothing reports. Reserving for one while admitting four
	// exhausted a node mid-request. Reserving for twelve while admitting four
	// was quieter and worse for a measurement: memory set aside that nothing
	// could ever use, allocations refused for want of it, and a twelve-client
	// load that produced four clients' throughput and thirteen times the wait,
	// which reads as a ceiling being reached rather than a queue being formed.
	//
	// Zero leaves the runner its own default.
	Concurrency int

	// Context is the longest a request may run, prompt and reply together,
	// which is what the planner reserved each request's cache for. The
	// runner otherwise allows the model's own maximum, and a request past
	// the reservation grows its cache into memory the plan gave to something
	// else. Zero leaves the model's maximum.
	Context int

	// LinkTimeout is how long this node will wait for its successor to start
	// listening.
	//
	// Not a network timeout: a peer that is not listening yet is usually a peer
	// still fetching weights, and members finish minutes apart when their
	// shares differ in size or their links differ in speed. A fixed few minutes
	// is therefore a rule that the largest models break routinely -- the node
	// that finishes first gives up on the one that finished last, and reports
	// it as the rendezvous not replying, which is not what happened.
	//
	// A session that will wait a given time for members should wait the same
	// time for the link between them. Zero means the old fixed default.
	LinkTimeout time.Duration

	// TiedEmbeddings mirrors the checkpoint's tie flag so a node skips the
	// redundant lm_head.
	TiedEmbeddings bool

	// Next is the node this one forwards to. In a ring every node has one,
	// and the last node's points back at the head.
	Next string

	// DraftDepth and NoPreDraft are the plan's speculation controls
	// (session.DraftControls), which only a speculating head applies: a fixed
	// draft depth where above zero, and no drafting ahead while a frame is
	// away.
	DraftDepth int
	NoPreDraft bool

	// SimulatedLatency is delay injected on the link to Next, standing in for
	// a distance this deployment does not physically have. It is reported
	// separately from measurement everywhere it appears.
	SimulatedLatency time.Duration

	// Drafter is a small model the head loads whole and drafts with, so the
	// ring can speculate. Empty means no speculation. Only the head reads it.
	Drafter string

	// Auditions, on a head the plan asks to choose its drafter by measuring,
	// are the drafters to try before serving, from the name the planner prices
	// each by to the local model it is stored as. Drafter is then the planner's
	// provisional choice and is not loaded until the audition confirms it.
	Auditions map[string]string

	// Drafters, on a speculating head, are every drafter it has on disk, from
	// the name the planner prices each by to its local model: the ones it may
	// move to mid-session as the load and the network move.
	Drafters map[string]string

	// Compress is the encoding a head sends prompt chunks in: one every member
	// said it reads (wire.Encodings), or empty to send them as they are.
	Compress string

	// ModelName and DrafterName are what the model and drafter are called
	// where the planner will look them up, which is not the local shard names
	// Model and Drafter open. The head records what speculating with the pair
	// was worth under these; empty falls back to Model and Drafter.
	ModelName, DrafterName string

	// KVBudget bounds, in bytes, the key/value cache this node keeps on the
	// device, parking the least recently used requests off the device and
	// restoring each ahead of its frame. Zero keeps every request resident.
	KVBudget int64
}

// Assignment renders the spec as a shard assignment.
func (n NodeSpec) Assignment() shard.Assignment {
	var role shard.Role
	if n.Head {
		role |= shard.Head
	}
	if n.Tail {
		role |= shard.Tail
	}
	return shard.Assignment{Range: n.Blocks, Role: role}
}

// ModelSpec renders the checkpoint facts a shard needs.
func (n NodeSpec) ModelSpec() shard.Model {
	return shard.Model{Blocks: n.TotalBlocks, TiedEmbeddings: n.TiedEmbeddings}
}

// Validate checks the spec is coherent before anything is loaded.
func (n NodeSpec) Validate() error {
	if n.Model == "" {
		return errors.New("agent: node needs a model")
	}
	if n.Blocks.Len() <= 0 {
		return fmt.Errorf("agent: node owns no blocks: %s", n.Blocks)
	}
	if n.TotalBlocks > 0 && n.Blocks.End > n.TotalBlocks {
		return fmt.Errorf("agent: block range %s exceeds the model's %d blocks", n.Blocks, n.TotalBlocks)
	}
	if n.Head && n.Listen != "" && len(n.Stages) == 0 {
		return errors.New("agent: a head with no downstream stages should run unsplit")
	}
	if !n.Head && len(n.Stages) > 0 {
		return errors.New("agent: only the head drives downstream stages")
	}
	// Listen is deliberately not required. Where a node accepts frames is the
	// transport's business: a direct transport needs an address and checks for
	// one itself, and a rendezvous-backed one has no address at all — the node
	// is named by a peer id and accepts through a service it dialled out to.
	// Requiring it here rejected exactly the arrangement the rendezvous exists
	// to make possible.
	if n.Next == "" {
		return errors.New("agent: every node in a ring forwards to another; none was given")
	}
	return nil
}

// ParseRange reads a block range written as "start:end", half-open.
func ParseRange(s string) (shard.Range, error) {
	start, end, ok := strings.Cut(s, ":")
	if !ok {
		return shard.Range{}, fmt.Errorf("agent: block range %q should look like start:end", s)
	}

	lo, err := strconv.Atoi(strings.TrimSpace(start))
	if err != nil {
		return shard.Range{}, fmt.Errorf("agent: block range %q: %w", s, err)
	}
	hi, err := strconv.Atoi(strings.TrimSpace(end))
	if err != nil {
		return shard.Range{}, fmt.Errorf("agent: block range %q: %w", s, err)
	}
	if hi <= lo {
		return shard.Range{}, fmt.Errorf("agent: block range %q is empty", s)
	}

	return shard.Range{Start: lo, End: hi}, nil
}

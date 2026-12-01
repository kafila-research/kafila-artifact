package session

import (
	"math"
	"slices"

	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// What a plan costs a person: the time to serve a request, prompt and reply.
//
// The division prices decode. Every token crosses every link as a small frame,
// so a token costs the stages' compute and the links' latency (rate). A prompt
// crosses the same links as frames of every position, and there its cost is
// bytes over each sender's upload, which on a home connection is a fraction of
// its download: in the first alpha a host on a phone hotspot sent at about
// 4 Mbit/s and received at 44. Every machine sends its blocks' output for each
// prompt chunk to the next, but the last machine sends the head only each
// chunk's final position (wire.Request.ReturnLast), so its upload carries next
// to nothing. Chunks are pipelined (agent.RingModel.PromptChunk), so the
// slowest of the uploads that do carry the prompt sets its pace.
//
// Which machine is last depends on which way round the ring runs, and that
// costs decode nothing: the same edges, the same machines, the same latency
// either way. So a plan is priced on a reference request and the ring runs
// whichever way serves it faster (orient). Nothing places any machine by rule;
// a slow uploader ends up last because that is where the cost model finds its
// upload costs least, and a ring of equal uploads keeps the direction the
// ordering gave it.

// The reference request: a prompt and a reply of a length a chat turn has.
const (
	plannedPrompt = 512
	plannedReply  = 256
)

// requestSeconds prices serving the reference request on ring, with div
// placing the head and dividing the blocks, and reports false where some
// machine's speed or upload is not known.
func requestSeconds(ring []Member, spec shard.Model, div division) (float64, bool) {
	tps, ok := replyRate(ring, spec, div)
	if !ok {
		return 0, false
	}
	prompt, ok := promptSeconds(ring, spec, div.head)
	if !ok {
		return 0, false
	}
	return prompt + plannedReply/tps, true
}

// replyRate is the tokens a second the division serves one request at.
func replyRate(ring []Member, spec shard.Model, div division) (float64, bool) {
	if len(div.sizes) != len(ring) {
		return 0, false
	}
	work := WorkOf(spec)
	caps := make([]Capacity, len(ring))
	for i, m := range ring {
		c, ok := work.Price(m.Capability)
		if !ok {
			return 0, false
		}
		caps[i] = c
	}
	r, _ := rate(caps, div.sizes, div.head, RingCost(ring)*1e3, Drafter{}, 0, 1)
	return r, r > 0
}

// promptSeconds is how long the reference prompt takes to cross ring with the
// head at head: as long as its bytes take on the slowest upload carrying them,
// which is every machine's but the last's.
func promptSeconds(ring []Member, spec shard.Model, head int) (float64, bool) {
	if spec.Hidden <= 0 || len(ring) < 2 {
		return 0, false
	}
	last := (head - 1 + len(ring)) % len(ring)
	slowest := math.Inf(1)
	for i, m := range ring {
		if i == last {
			continue
		}
		if m.Capability.Upload <= 0 {
			return 0, false
		}
		slowest = math.Min(slowest, m.Capability.Upload)
	}
	return plannedPrompt * promptTokenBytes(ring, spec) / slowest, true
}

// promptTokenBytes is what one prompt token costs a link: the hidden state,
// in eight bits where every machine reads them (wire.EncodingQ8), in bf16
// otherwise.
func promptTokenBytes(ring []Member, spec shard.Model) float64 {
	for _, m := range ring {
		if !slices.Contains(m.Capability.Wire, wire.EncodingQ8) {
			return float64(spec.Hidden) * 2
		}
	}
	return float64(spec.Hidden) * wire.Q8BytesPerValue
}

// orient runs the ring whichever way serves the reference request faster.
//
// The ordering chose which machines sit next to which, and a ring reversed
// keeps every edge, so nothing it decided changes. The direction changes
// which machine is last, and the division is made again for it, since the
// head is placed by cost too. The incumbent direction stays unless the other
// is better by HeadMargin, for the reason the head does: the cost model cannot
// tell a few per cent from noise.
func orient(ordered Ordered, div division, spec shard.Model, policy Policy) (Ordered, division) {
	if len(ordered.Members) < 3 {
		return ordered, div
	}
	this, ok := requestSeconds(ordered.Members, spec, div)
	if !ok {
		return ordered, div
	}
	ordered.Request = this
	back := reversedRing(ordered.Members)
	other, err := divide(back, spec, policy)
	if err != nil {
		return ordered, div
	}
	that, ok := requestSeconds(back, spec, other)
	if !ok || that >= this*(1-HeadMargin) {
		return ordered, div
	}
	ordered.Members, ordered.Request, ordered.Reversed = back, that, true
	return ordered, other
}

// reversedRing is the same ring running the other way, written from the same
// machine.
func reversedRing(ring []Member) []Member {
	out := make([]Member, 0, len(ring))
	out = append(out, ring[0])
	for i := len(ring) - 1; i > 0; i-- {
		out = append(out, ring[i])
	}
	return out
}

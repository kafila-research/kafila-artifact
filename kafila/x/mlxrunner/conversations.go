package mlxrunner

import (
	"log/slog"
	"sync"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/model/base"
)

// Conversations a split model keeps between requests.
//
// A chat's next turn sends the whole conversation again: the last prompt, the
// reply, and the new message. On one machine the prefix cache finds the part
// already evaluated. A split model has no prefix cache, since its caches are
// on every node, so each turn used to go round the ring in full; in the first
// alpha a third turn of about 1,600 tokens never finished its prompt.
//
// So a split model keeps a finished request's caches on every node, under the
// request's name, and remembers here which tokens they hold. A later request
// whose prompt starts the same way takes over that name and starts where the
// two first differ; each node rolls its caches back to there as the first
// frame arrives (base.Resumable). The nodes keep what is parked like any idle
// request, spilling it under memory pressure (kv residency), and a parked
// conversation is released on every node at once, so no node keeps a prefix
// the others have dropped.
type conversations struct {
	model resumable

	mu     sync.Mutex
	parked []parkedConversation // least recently parked first

	// release frees a sequence on every node. It goes round the ring, so it
	// runs off the caller's path.
	release func(sequence string)
}

// resumable is what conversations needs of a base.Resumable model.
type resumable interface {
	Offset(sequence string) int
	RewindsAnywhere() bool
	Release(sequence string) error
}

var _ resumable = base.Resumable(nil)

type parkedConversation struct {
	sequence string
	tokens   []int32 // what the caches hold, position by position
	at       time.Time
}

const (
	// keptConversations bounds how many finished requests stay on the nodes:
	// twice the requests a ring runs at once, so each of a few people chatting
	// keeps their last turn.
	keptConversations = 2 * defaultConcurrency

	// keptFor is how long a parked conversation waits for its next turn.
	keptFor = 30 * time.Minute

	// resumeAtLeast is the shortest shared prefix worth resuming. Below it the
	// prompt costs little to send again, and parking would hold memory on
	// every node for nothing.
	resumeAtLeast = 32
)

func newConversations(m resumable) *conversations {
	c := &conversations{model: m}
	c.release = func(sequence string) {
		go func() {
			if err := m.Release(sequence); err != nil {
				slog.Warn("could not release a kept conversation", "sequence", sequence, "error", err)
			}
		}()
	}
	return c
}

// claim finds the parked conversation sharing the longest prefix with tokens
// and takes it out of the table, returning its sequence and where the request
// resumes. At least one prompt token is always left to evaluate, since decode
// seeds from the last.
func (c *conversations) claim(tokens []int32) (sequence string, resumeAt int, ok bool) {
	if c == nil {
		return "", 0, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.expireLocked(time.Now())

	anywhere := c.model.RewindsAnywhere()
	best := -1
	for i, p := range c.parked {
		n := commonPrefix(p.tokens, tokens)
		n = min(n, len(tokens)-1)
		if !anywhere && n < len(p.tokens) {
			// Rewinding into what was kept needs caches that roll back that far.
			continue
		}
		if n >= resumeAtLeast && n > resumeAt {
			best, resumeAt = i, n
		}
	}
	if best < 0 {
		return "", 0, false
	}
	sequence = c.parked[best].sequence
	c.parked = append(c.parked[:best], c.parked[best+1:]...)
	return sequence, resumeAt, true
}

// park keeps a finished request's caches for a later turn. tokens is the
// request's prompt and every token it produced; what the caches hold is all of
// that but the last, which was sampled and never forwarded, and nothing past
// where the caches rest, which is rejected drafts.
func (c *conversations) park(sequence string, tokens []int32) {
	held := min(len(tokens)-1, c.model.Offset(sequence))
	if held < resumeAtLeast {
		c.release(sequence)
		return
	}

	c.mu.Lock()
	c.parked = append(c.parked, parkedConversation{
		sequence: sequence,
		tokens:   append([]int32(nil), tokens[:held]...),
		at:       time.Now(),
	})
	c.expireLocked(time.Now())
	for len(c.parked) > keptConversations {
		c.release(c.parked[0].sequence)
		c.parked = c.parked[1:]
	}
	c.mu.Unlock()
}

// expireLocked releases conversations parked longer than keptFor.
func (c *conversations) expireLocked(now time.Time) {
	kept := c.parked[:0]
	for _, p := range c.parked {
		if now.Sub(p.at) > keptFor {
			c.release(p.sequence)
			continue
		}
		kept = append(kept, p)
	}
	c.parked = kept
}

func commonPrefix(a, b []int32) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

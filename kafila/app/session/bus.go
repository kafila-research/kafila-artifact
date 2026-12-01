package session

import (
	"sync"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/x/cluster/control"
)

// Update is something that happened to a session, for whoever is watching
// it: its runner's latest snapshot, an event, or the record the session ended
// with.
type Update struct {
	SessionID string            `json:"session_id"`
	Snapshot  *control.Snapshot `json:"snapshot,omitempty"`
	Event     *control.Event    `json:"event,omitempty"`
	Ended     *store.Session    `json:"ended,omitempty"`
}

// updateBuffer is how many updates a watcher may fall behind before it
// misses some. A watcher that misses snapshots loses nothing, since the next
// one is the whole state again.
const updateBuffer = 64

// bus hands each session's updates to everyone watching it.
type bus struct {
	mu   sync.Mutex
	subs map[string]map[chan Update]struct{}
}

func newBus() *bus { return &bus{subs: map[string]map[chan Update]struct{}{}} }

// subscribe watches one session until cancel is called.
func (b *bus) subscribe(id string) (<-chan Update, func()) {
	ch := make(chan Update, updateBuffer)
	b.mu.Lock()
	if b.subs[id] == nil {
		b.subs[id] = map[chan Update]struct{}{}
	}
	b.subs[id][ch] = struct{}{}
	b.mu.Unlock()

	var once sync.Once
	return ch, func() {
		once.Do(func() {
			b.mu.Lock()
			delete(b.subs[id], ch)
			if len(b.subs[id]) == 0 {
				delete(b.subs, id)
			}
			b.mu.Unlock()
			close(ch)
		})
	}
}

// publish hands u to the session's watchers, dropping it for any that has
// fallen too far behind rather than waiting for it.
func (b *bus) publish(u Update) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for ch := range b.subs[u.SessionID] {
		select {
		case ch <- u:
		default:
		}
	}
}

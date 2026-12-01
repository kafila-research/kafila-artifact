package mlxrunner

import (
	"context"
	"sync"
)

// The ring closes once, when every machine in it has loaded its part.
//
// A machine used to dial its successor as soon as it had loaded, whatever its
// successor was doing, and give up after a while. A successor still fetching
// its share over a slow link was not there to answer, and a head that gave up
// on one ended a group of five. Nothing about that wait can be bounded well in
// advance: it lasts as long as the slowest download.
//
// So every machine loads its part, says so in its roll-call answers, and waits
// here. The host, which hears every machine's answers, lets the ring close once
// all of them have loaded (hostGroup.supervise); its next roll-call says so,
// and every machine then finds its neighbours and dials them, each already
// waiting. A machine that goes in the meantime is noticed the way any machine
// is, by the roll-calls it misses, and no wait here is cut short by a clock.
type ringGate struct {
	mu      sync.Mutex
	open    int // the latest plan generation allowed to close
	changed chan struct{}
}

func newRingGate() *ringGate {
	return &ringGate{changed: make(chan struct{})}
}

// allow lets plans up to generation close.
func (g *ringGate) allow(generation int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if generation <= g.open {
		return
	}
	g.open = generation
	close(g.changed)
	g.changed = make(chan struct{})
}

// wait returns once generation may close, or with ctx's cause. A plan of
// generation zero does not wait.
func (g *ringGate) wait(ctx context.Context, generation int) error {
	for {
		g.mu.Lock()
		open, changed := g.open, g.changed
		g.mu.Unlock()
		if generation <= open {
			return nil
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
}

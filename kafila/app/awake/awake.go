// Package awake keeps the computer from sleeping while a session needs it.
//
// A machine in a session holds part of a model everyone is using, and one
// that sleeps pauses every reply in the group. Holding is counted, so the
// computer may sleep again only once nothing holds it.
package awake

import (
	"log/slog"
	"sync"
)

// Holder keeps the computer awake while anything holds it.
type Holder struct {
	// start begins keeping the computer awake and returns how to stop.
	// Nil is the platform's own way.
	start func(reason string) (stop func(), err error)

	mu    sync.Mutex
	count int
	stop  func()
}

// NewHolder is a Holder that keeps the computer awake with start, rather
// than the platform's own way: for tests, and for anything that needs to hold
// something else.
func NewHolder(start func(reason string) (stop func(), err error)) *Holder {
	return &Holder{start: start}
}

// Hold keeps the computer awake until the returned release is called. A
// failure to hold it is logged and not returned: a session runs whether or
// not its computer may sleep.
func (h *Holder) Hold(reason string) (release func()) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.count++
	if h.count == 1 {
		start := h.start
		if start == nil {
			start = platformStart
		}
		stop, err := start(reason)
		if err != nil {
			slog.Warn("could not keep the computer awake", "error", err)
			stop = func() {}
		}
		h.stop = stop
	}
	var once sync.Once
	return func() { once.Do(h.release) }
}

func (h *Holder) release() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.count--
	if h.count == 0 && h.stop != nil {
		h.stop()
		h.stop = nil
	}
}

// Held reports whether anything holds the computer awake.
func (h *Holder) Held() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.count > 0
}

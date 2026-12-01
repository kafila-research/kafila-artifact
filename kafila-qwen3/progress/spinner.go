package progress

import (
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Spinner struct {
	message atomic.Value

	mu           sync.Mutex
	messageWidth int

	parts []string

	value int

	started time.Time
	stopped time.Time

	stopOnce sync.Once
	// done is closed to tell the animation loop to exit.
	done chan struct{}
	// finished is closed by the animation loop as it leaves, so Stop can wait
	// for it. Without that, "stopped" means only that the loop has been asked
	// to stop, and a tick already in flight advances the frame afterwards.
	finished chan struct{}
}

func NewSpinner(message string) *Spinner {
	s := &Spinner{
		parts: []string{
			"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏",
		},
		started:  time.Now(),
		done:     make(chan struct{}),
		finished: make(chan struct{}),
	}
	s.SetMessage(message)
	go s.start()
	return s
}

func (s *Spinner) SetMessage(message string) {
	s.message.Store(message)
}

func (s *Spinner) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()

	var sb strings.Builder

	if message, ok := s.message.Load().(string); ok && len(message) > 0 {
		message := strings.TrimSpace(message)
		if s.messageWidth > 0 && len(message) > s.messageWidth {
			message = message[:s.messageWidth]
		}

		fmt.Fprintf(&sb, "%s", message)
		if padding := s.messageWidth - sb.Len(); padding > 0 {
			sb.WriteString(strings.Repeat(" ", padding))
		}

		sb.WriteString(" ")
	}

	if s.stopped.IsZero() {
		spinner := s.parts[s.value]
		sb.WriteString(spinner)
		sb.WriteString(" ")
	}

	return sb.String()
}

func (s *Spinner) start() {
	defer close(s.finished)

	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-s.done:
			return
		case <-ticker.C:
			// Having been told to stop beats a tick that became ready at the
			// same moment. A select with two ready cases picks between them at
			// random, so without this a Stop landing on a tick boundary
			// advances the frame once more -- which is the one thing Stop is
			// documented not to do.
			select {
			case <-s.done:
				return
			default:
			}
			s.mu.Lock()
			s.value = (s.value + 1) % len(s.parts)
			s.mu.Unlock()
		}
	}
}

func (s *Spinner) Stop() {
	s.mu.Lock()
	if s.stopped.IsZero() {
		s.stopped = time.Now()
	}
	s.mu.Unlock()

	s.stopOnce.Do(func() { close(s.done) })

	// Wait for the animation loop to be gone, so that once this returns the
	// frame cannot advance again. Bounded by one tick, and it is what makes
	// the guarantee testable: an assertion about what does not change needs a
	// moment after which nothing more can.
	<-s.finished
}

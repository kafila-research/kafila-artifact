package control

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"
)

// SnapshotInterval is the least time between two snapshots a Writer sends.
//
// Four a second is enough for a person to watch a download move, and a fetch
// reporting every tensor would otherwise send hundreds.
const SnapshotInterval = 250 * time.Millisecond

// maxQueuedEvents bounds what a Writer holds for a reader that has stopped
// reading. Past it the oldest are dropped, and the reader is told how many.
const maxQueuedEvents = 256

// MaxLine is the longest line either side accepts.
const MaxLine = 1 << 20

// Writer sends a runner's messages from one goroutine of its own, so that the
// runtime never waits on its parent.
//
// Snapshots are coalesced: a snapshot replaces one not yet sent, and none goes
// out sooner than SnapshotInterval after the last. Events queue in order. A
// parent that stops reading costs the runner nothing but the queue, which is
// bounded.
type Writer struct {
	enc      *json.Encoder
	interval time.Duration

	kick chan struct{}
	done chan struct{}

	mu       sync.Mutex
	events   []Event
	dropped  int
	snapshot *Snapshot
	exit     *Exit
	err      error
}

// NewWriter starts a Writer on w and sends hello first.
func NewWriter(w io.Writer, hello Hello) *Writer {
	return newWriter(w, hello, SnapshotInterval)
}

func newWriter(w io.Writer, hello Hello, interval time.Duration) *Writer {
	cw := &Writer{
		enc:      json.NewEncoder(w),
		interval: interval,
		kick:     make(chan struct{}, 1),
		done:     make(chan struct{}),
	}
	go cw.run(hello)
	return cw
}

// Snapshot queues s, replacing any snapshot not yet sent.
func (w *Writer) Snapshot(s Snapshot) {
	w.mu.Lock()
	if w.exit == nil {
		w.snapshot = &s
	}
	w.mu.Unlock()
	w.poke()
}

// Event queues e.
func (w *Writer) Event(e Event) {
	if e.Time.IsZero() {
		e.Time = time.Now()
	}
	w.mu.Lock()
	if w.exit == nil {
		if len(w.events) == maxQueuedEvents {
			w.events = w.events[1:]
			w.dropped++
		}
		w.events = append(w.events, e)
	}
	w.mu.Unlock()
	w.poke()
}

// Close sends what is queued, then exit, and waits up to timeout for it to be
// written. It reports the first error writing hit, or that the timeout passed
// with the parent not reading.
func (w *Writer) Close(exit Exit, timeout time.Duration) error {
	w.mu.Lock()
	if w.exit == nil {
		w.exit = &exit
	}
	w.mu.Unlock()
	w.poke()

	select {
	case <-w.done:
	case <-time.After(timeout):
		return errors.New("control: the parent is not reading")
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.err
}

func (w *Writer) poke() {
	select {
	case w.kick <- struct{}{}:
	default:
	}
}

func (w *Writer) run(hello Hello) {
	defer close(w.done)

	if !w.write(Message{Type: TypeHello, Hello: &hello}) {
		return
	}

	var last time.Time
	timer := time.NewTimer(time.Hour)
	timer.Stop()
	for {
		w.mu.Lock()
		events, dropped := w.events, w.dropped
		w.events, w.dropped = nil, 0
		exit := w.exit

		// A pending snapshot goes when it is due, and always on the way out,
		// so the parent's last view is the runner's last state.
		var snapshot *Snapshot
		var wait time.Duration
		if w.snapshot != nil {
			if due := last.Add(w.interval); exit != nil || !time.Now().Before(due) {
				snapshot, w.snapshot = w.snapshot, nil
			} else {
				wait = time.Until(due)
			}
		}
		w.mu.Unlock()

		if dropped > 0 && !w.write(Message{Type: TypeEvent, Event: &Event{
			Time: time.Now(), Kind: EventDropped,
			Message: fmt.Sprintf("%d events were dropped because they were not read in time", dropped),
		}}) {
			return
		}
		for i := range events {
			if !w.write(Message{Type: TypeEvent, Event: &events[i]}) {
				return
			}
		}
		if snapshot != nil {
			if !w.write(Message{Type: TypeSnapshot, Snapshot: snapshot}) {
				return
			}
			last = time.Now()
		}

		if exit != nil {
			w.write(Message{Type: TypeExit, Exit: exit})
			return
		}
		if len(events) > 0 || snapshot != nil || dropped > 0 {
			continue
		}

		if wait > 0 {
			timer.Reset(wait)
			select {
			case <-w.kick:
				timer.Stop()
			case <-timer.C:
			}
			continue
		}
		<-w.kick
	}
}

// write sends one message, and reports whether the parent can still be
// written to. After the first failure nothing more is attempted: the parent
// has gone, which stdin closing tells the runner as well.
func (w *Writer) write(m Message) bool {
	if err := w.enc.Encode(m); err != nil {
		w.mu.Lock()
		w.err = fmt.Errorf("control: write %s: %w", m.Type, err)
		w.mu.Unlock()
		return false
	}
	return true
}

// Read decodes one JSON value a line from r and hands each to fn, until r ends
// or fn returns an error. A clean end of input is not an error.
//
// A parent reads Messages with it and a runner reads Commands.
func Read[T any](r io.Reader, fn func(T) error) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64<<10), MaxLine)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var v T
		if err := json.Unmarshal(line, &v); err != nil {
			return fmt.Errorf("control: decode %q: %w", truncate(line, 120), err)
		}
		if err := fn(v); err != nil {
			return err
		}
	}
	if err := sc.Err(); err != nil {
		return fmt.Errorf("control: read: %w", err)
	}
	return nil
}

// Send writes one command as a line.
func Send(w io.Writer, c Command) error {
	return json.NewEncoder(w).Encode(c)
}

func truncate(b []byte, n int) string {
	if len(b) <= n {
		return string(b)
	}
	return string(b[:n]) + "…"
}

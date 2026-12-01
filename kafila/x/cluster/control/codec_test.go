package control

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"sync"
	"testing"
	"time"
)

// syncBuffer is a buffer a test may read while a Writer is writing to it.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// messages reads everything a Writer sent.
func messages(t *testing.T, r io.Reader) []Message {
	t.Helper()
	var got []Message
	if err := Read(r, func(m Message) error {
		got = append(got, m)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return got
}

func types(ms []Message) string {
	var out []string
	for _, m := range ms {
		out = append(out, string(m.Type))
	}
	return strings.Join(out, ",")
}

func TestWriterRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	w := NewWriter(&buf, Hello{Version: Version, PID: 42, Role: RoleHost})
	w.Event(Event{Kind: EventJoined, Message: "ab joined", PeerID: "p1"})
	w.Snapshot(Snapshot{Seq: 1, Role: RoleHost, State: StateOpen, Code: "ab3k7xq2", Actions: []Action{ActionLoad, ActionEnd}})
	if err := w.Close(Exit{State: StateEnded}, time.Second); err != nil {
		t.Fatal(err)
	}

	got := messages(t, &buf)
	if types(got) != "hello,event,snapshot,exit" {
		t.Fatalf("got %s", types(got))
	}
	if got[0].Hello.PID != 42 || got[0].Hello.Role != RoleHost {
		t.Errorf("hello = %+v", got[0].Hello)
	}
	if got[1].Event.PeerID != "p1" || got[1].Event.Time.IsZero() {
		t.Errorf("event = %+v, want its peer and a time", got[1].Event)
	}
	if s := got[2].Snapshot; s.Code != "ab3k7xq2" || !s.Allows(ActionLoad) || s.Allows(ActionWait) {
		t.Errorf("snapshot = %+v", s)
	}
	if got[3].Exit.State != StateEnded {
		t.Errorf("exit = %+v", got[3].Exit)
	}
}

// A burst of snapshots sends the first and the last, and nothing between: the
// latest is the truth, and the ones it replaced are of no use to anybody.
func TestWriterCoalescesSnapshots(t *testing.T) {
	var buf syncBuffer
	w := newWriter(&buf, Hello{}, time.Hour)
	w.Snapshot(Snapshot{Seq: 1})
	waitFor(t, func() bool { return strings.Count(buf.String(), "\n") >= 2 })
	for seq := uint64(2); seq <= 50; seq++ {
		w.Snapshot(Snapshot{Seq: seq})
	}
	if err := w.Close(Exit{State: StateEnded}, time.Second); err != nil {
		t.Fatal(err)
	}

	var seqs []uint64
	for _, m := range messages(t, strings.NewReader(buf.String())) {
		if m.Snapshot != nil {
			seqs = append(seqs, m.Snapshot.Seq)
		}
	}
	if len(seqs) != 2 || seqs[0] != 1 || seqs[1] != 50 {
		t.Fatalf("snapshots sent = %v, want [1 50]", seqs)
	}
}

// A parent that stops reading must not stall the runtime: every call returns
// at once, the queue stays bounded, and the parent is told what it missed.
func TestWriterNeverBlocksOnASlowReader(t *testing.T) {
	r, pw := io.Pipe()
	w := NewWriter(pw, Hello{})

	returned := make(chan struct{})
	go func() {
		for i := range maxQueuedEvents + 44 {
			w.Event(Event{Kind: EventNotice, Message: "n"})
			w.Snapshot(Snapshot{Seq: uint64(i)})
		}
		close(returned)
	}()
	select {
	case <-returned:
	case <-time.After(5 * time.Second):
		t.Fatal("queueing blocked on a parent that is not reading")
	}

	if err := w.Close(Exit{State: StateEnded}, 50*time.Millisecond); err == nil {
		t.Fatal("Close reported success with nobody reading")
	}

	// The parent comes back and reads everything the Writer kept.
	read := make(chan []Message)
	go func() {
		var got []Message
		_ = Read(r, func(m Message) error {
			got = append(got, m)
			if m.Type == TypeExit {
				return io.EOF
			}
			return nil
		})
		read <- got
	}()
	got := <-read

	var notices, dropped int
	for _, m := range got {
		if m.Event == nil {
			continue
		}
		switch m.Event.Kind {
		case EventNotice:
			notices++
		case EventDropped:
			dropped++
			if !strings.HasPrefix(m.Event.Message, "44 events") {
				t.Errorf("dropped notice = %q, want it to count 44", m.Event.Message)
			}
		}
	}
	if notices != maxQueuedEvents || dropped != 1 {
		t.Fatalf("got %d events and %d dropped notices, want %d and 1", notices, dropped, maxQueuedEvents)
	}
	if last := got[len(got)-1]; last.Type != TypeExit {
		t.Fatalf("last message = %s, want exit", last.Type)
	}
}

// Once the parent has gone, writing stops and Close says why.
func TestWriterReportsAParentThatWentAway(t *testing.T) {
	r, pw := io.Pipe()
	r.Close()
	w := NewWriter(pw, Hello{})
	w.Snapshot(Snapshot{Seq: 1})
	err := w.Close(Exit{State: StateEnded}, time.Second)
	if !errors.Is(err, io.ErrClosedPipe) {
		t.Fatalf("Close = %v, want the pipe's error", err)
	}
}

func TestReadCommands(t *testing.T) {
	in := strings.NewReader(`{"op":"load","model":"qwen3-8b"}` + "\n\n" + `{"op":"end"}` + "\n")
	var got []Command
	if err := Read(in, func(c Command) error {
		got = append(got, c)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Op != ActionLoad || got[0].Model != "qwen3-8b" || got[1].Op != ActionEnd {
		t.Fatalf("got %+v", got)
	}
}

func TestReadRejectsALineThatIsNotJSON(t *testing.T) {
	err := Read(strings.NewReader("load qwen3\n"), func(Command) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "load qwen3") {
		t.Fatalf("err = %v, want one quoting the line", err)
	}
}

func TestSendWritesOneLine(t *testing.T) {
	var buf bytes.Buffer
	if err := Send(&buf, Command{Op: ActionWait}); err != nil {
		t.Fatal(err)
	}
	if buf.String() != `{"op":"wait"}`+"\n" {
		t.Fatalf("got %q", buf.String())
	}
}

func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timed out")
		}
		time.Sleep(time.Millisecond)
	}
}

func TestSetupOfFollowsTheState(t *testing.T) {
	cases := []struct {
		s    Snapshot
		want *Setup
	}{
		{Snapshot{State: StateOpen}, nil},
		{Snapshot{State: StateFetching}, &Setup{Stage: SetupFetching}},
		{Snapshot{State: StateFetching, Fetch: &Fetch{Bytes: 3, Want: 10}}, &Setup{Stage: SetupFetching, Bytes: 3, Want: 10}},
		{Snapshot{State: StateLoading, Fetch: &Fetch{Bytes: 10, Want: 10}}, &Setup{Stage: SetupLoading}},
		{Snapshot{State: StateServing}, &Setup{Stage: SetupReady}},
		{Snapshot{State: StateDegraded}, &Setup{Stage: SetupReady}},
		{Snapshot{State: StateEnded}, nil},
	}
	for _, c := range cases {
		got := SetupOf(c.s)
		if (got == nil) != (c.want == nil) || (got != nil && *got != *c.want) {
			t.Errorf("SetupOf(%s) = %+v, want %+v", c.s.State, got, c.want)
		}
	}
}

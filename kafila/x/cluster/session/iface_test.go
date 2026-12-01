package session

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sync/atomic"
	"testing"
	"time"
)

// acceptOne reads n bytes from the next stream ln accepts.
func acceptOne(ln net.Listener, n int) <-chan string {
	got := make(chan string, 1)
	go func() {
		c, err := ln.Accept()
		if err != nil {
			got <- "accept: " + err.Error()
			return
		}
		defer c.Close()
		buf := make([]byte, n)
		if _, err := io.ReadFull(c, buf); err != nil {
			got <- "read: " + err.Error()
			return
		}
		got <- string(buf)
	}()
	return got
}

func within(t *testing.T, ch <-chan string, what string) string {
	t.Helper()
	select {
	case s := <-ch:
		return s
	case <-time.After(10 * time.Second):
		t.Fatalf("%s: nothing arrived", what)
		return ""
	}
}

// A machine serving its interface on its direct path, and holding a ring on
// the same path, gives each stream to the one it was opened for: a ring frame
// to the ring exactly as it was sent, and an interface stream to the interface
// without the tag that said so.
func TestInterfaceStreamsAndRingStreamsShareTheDirectPath(t *testing.T) {
	a, b := directPair(t)

	ring, err := b.Listen()
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()
	iface := b.ListenInterface()
	defer iface.Close()

	// A ring frame begins with its header's length: a zero byte.
	frame := []byte{0, 0, 0, 2, 0, 0, 0, 0, '{', '}'}
	ringGot := acceptOne(ring, len(frame))
	rc, err := a.Dial("b", 10*time.Second)
	if err != nil {
		t.Fatalf("dial the ring: %v", err)
	}
	defer rc.Close()
	if _, err := rc.Write(frame); err != nil {
		t.Fatal(err)
	}

	ifaceGot := acceptOne(iface, 3)
	ic, err := a.DialInterface("b", 10*time.Second)
	if err != nil {
		t.Fatalf("dial the interface: %v", err)
	}
	defer ic.Close()
	if _, err := io.WriteString(ic, "GET"); err != nil {
		t.Fatal(err)
	}

	if got := within(t, ringGot, "ring"); got != string(frame) {
		t.Errorf("the ring read %q, want the frame as sent, %q", got, frame)
	}
	if got := within(t, ifaceGot, "interface"); got != "GET" {
		t.Errorf("the interface read %q, want %q with the tag taken off", got, "GET")
	}
}

// A stream that begins with the tag's first letter but is not the tag is a
// ring's, and reaches it whole.
func TestAStreamThatOnlyLooksLikeTheTagReachesTheRing(t *testing.T) {
	a, b := directPair(t)
	ring, _ := b.Listen()
	defer ring.Close()
	iface := b.ListenInterface()
	defer iface.Close()

	sent := "KAFILAXXrest"
	got := acceptOne(ring, len(sent))
	c, err := a.Dial("b", 10*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := io.WriteString(c, sent); err != nil {
		t.Fatal(err)
	}
	if s := within(t, got, "ring"); s != sent {
		t.Errorf("the ring read %q, want %q", s, sent)
	}
}

// A machine that serves no interface on its direct path says so, rather than
// taking the stream and leaving its dialler waiting, and the stream does not
// reach its ring.
func TestAnInterfaceStreamWithNothingServingIsRefused(t *testing.T) {
	a, b := directPair(t)
	ring, _ := b.Listen()
	defer ring.Close()
	ringGot := acceptOne(ring, 1)

	if c, err := a.DialInterface("b", 5*time.Second); err == nil {
		c.Close()
		t.Fatal("dialled an interface nothing serves")
	}
	select {
	case s := <-ringGot:
		t.Errorf("the ring was handed the interface stream: %q", s)
	case <-time.After(300 * time.Millisecond):
	}
}

// A member with no direct path to the head, or whose head serves no
// interface on one, still reaches it: through the rendezvous, every time,
// and the direct path is not asked again on every prompt.
func TestTheInterfaceDialerFallsBackToTheRendezvous(t *testing.T) {
	var relayed atomic.Int32
	relay := func(context.Context) (net.Conn, error) {
		relayed.Add(1)
		return nil, errors.New("relayed")
	}

	if _, err := InterfaceDialer("b", nil, relay)(context.Background()); err == nil || err.Error() != "relayed" {
		t.Fatalf("with no direct path: %v, want the relayed dial", err)
	}

	a, _ := directPair(t) // b serves no interface
	dial := InterfaceDialer("b", a, relay)
	for i := range 3 {
		if _, err := dial(context.Background()); err == nil || err.Error() != "relayed" {
			t.Fatalf("dial %d: %v, want the relayed dial", i, err)
		}
	}
	if n := relayed.Load(); n != 4 {
		t.Errorf("relayed %d dials, want 4", n)
	}
}

// The whole path: a member's proxy forwards a prompt to the head over the
// direct path, and the head answers it there, with the rendezvous unused.
func TestAMembersProxyReachesTheHeadOverTheDirectPath(t *testing.T) {
	member, head := directPair(t)

	ln := head.ListenInterface()
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, "answered %s", r.URL.Path)
	})}
	go srv.Serve(MergeListeners(ln))
	defer srv.Close()

	var relayed atomic.Int32
	p, err := ServeRelayed("127.0.0.1:0", "b", InterfaceDialer("b", member, func(context.Context) (net.Conn, error) {
		relayed.Add(1)
		return nil, errors.New("the rendezvous should not be asked")
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	for i := range 2 {
		resp, err := http.Get("http://" + p.Addr() + "/v1/completions")
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if string(body) != "answered /v1/completions" {
			t.Fatalf("request %d: %q", i, body)
		}
	}
	if n := relayed.Load(); n != 0 {
		t.Errorf("the rendezvous was asked %d times", n)
	}
}

// Merged listeners accept from each, and closing the merge closes them all.
func TestMergedListenersAcceptFromEachAndCloseTogether(t *testing.T) {
	x, _ := net.Listen("tcp", "127.0.0.1:0")
	y, _ := net.Listen("tcp", "127.0.0.1:0")
	m := MergeListeners(x, nil, y)

	for _, ln := range []net.Listener{x, y} {
		c, err := net.Dial("tcp", ln.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		got, err := m.Accept()
		if err != nil {
			t.Fatalf("accept from %s: %v", ln.Addr(), err)
		}
		got.Close()
	}

	m.Close()
	if _, err := m.Accept(); !errors.Is(err, net.ErrClosed) {
		t.Errorf("accept after close: %v", err)
	}
	if _, err := net.DialTimeout("tcp", x.Addr().String(), time.Second); err == nil {
		t.Error("the first listener still accepts after the merge was closed")
	}
	if MergeListeners(nil, nil) != nil {
		t.Error("a merge of nothing is not nil")
	}
}

// The race a quickly planned session lost: the head dials its successor's ring
// while that machine is still probing, with only the echo server listening.
// The frame waits for the ring rather than being echoed back and closed.
func TestARingFrameThatArrivesWhileProbingWaitsForTheRing(t *testing.T) {
	a, b := directPair(t)

	echo := b.ListenEcho()
	defer echo.Close()
	go serveEcho(echo)

	frame := []byte{0, 0, 0, 2, 0, 0, 0, 0, '{', '}'}
	c, err := a.Dial("b", 10*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Write(frame); err != nil {
		t.Fatal(err)
	}
	time.Sleep(300 * time.Millisecond) // the echo server has had its chance

	ring, err := b.Listen()
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()
	if got := within(t, acceptOne(ring, len(frame)), "ring"); got != string(frame) {
		t.Errorf("the ring read %q, want the frame as sent", got)
	}
}

// A probe's echo reaches the echo server even with a ring listening, and is
// answered.
func TestAProbeEchoReachesTheEchoServerNotTheRing(t *testing.T) {
	a, b := directPair(t)
	ring, _ := b.Listen()
	defer ring.Close()
	ringGot := acceptOne(ring, 1)
	echo := b.ListenEcho()
	defer echo.Close()
	go serveEcho(echo)

	c, err := a.Dial("b", 10*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := leastRoundTrip(c, 3, 5*time.Second); err != nil {
		t.Fatalf("the echo was not answered: %v", err)
	}
	select {
	case s := <-ringGot:
		t.Errorf("the ring was handed the probe's stream: %q", s)
	case <-time.After(300 * time.Millisecond):
	}
}

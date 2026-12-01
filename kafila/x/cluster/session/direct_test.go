package session

import (
	"io"
	"net"
	"testing"
	"time"

	"github.com/kafila-research/protocol/direct"
)

// directPair is two machines' shared endpoints on loopback, each told of the
// other the way traversal leaves them.
func directPair(t *testing.T) (a, b *Direct) {
	t.Helper()
	type side struct {
		e  *direct.Endpoint
		id *direct.Identity
	}
	open := func() side {
		id, err := direct.NewIdentity()
		if err != nil {
			t.Fatal(err)
		}
		pc, err := net.ListenPacket("udp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		e, err := direct.New(pc, id, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.Close() })
		return side{e, id}
	}
	x, y := open(), open()
	x.e.Learn("b", direct.Peer{Addr: y.e.LocalAddr().String(), Fingerprint: y.id.Fingerprint})
	y.e.Learn("a", direct.Peer{Addr: x.e.LocalAddr().String(), Fingerprint: x.id.Fingerprint})
	return NewDirect(x.e), NewDirect(y.e)
}

// A neighbour that finishes traversal first dials and sends before this
// machine's ring is listening. What it sent reaches the ring that listens
// next, rather than being lost with nothing on either side saying so.
func TestAStreamArrivingBeforeTheRingListensIsKept(t *testing.T) {
	a, b := directPair(t)

	conn, err := a.Dial("b", 10*time.Second)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer conn.Close()
	if _, err := conn.Write([]byte("align")); err != nil {
		t.Fatalf("write: %v", err)
	}

	// Long enough for b's endpoint to have taken the stream with nobody
	// listening.
	time.Sleep(300 * time.Millisecond)

	ln, err := b.Listen()
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	got := make(chan string, 1)
	go func() {
		c, err := ln.Accept()
		if err != nil {
			got <- "accept: " + err.Error()
			return
		}
		defer c.Close()
		buf := make([]byte, 5)
		if _, err := io.ReadFull(c, buf); err != nil {
			got <- "read: " + err.Error()
			return
		}
		got <- string(buf)
	}()
	select {
	case s := <-got:
		if s != "align" {
			t.Fatalf("the ring listening later got %q, want the frame sent before it listened", s)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the stream sent before the ring listened never reached it")
	}
}

// A stream held while one ring's listener is closed goes to the ring that
// listens after it, not to the one that has gone.
func TestAStreamHeldBetweenRingsGoesToTheNext(t *testing.T) {
	a, b := directPair(t)

	old, err := b.Listen()
	if err != nil {
		t.Fatal(err)
	}
	old.Close()

	conn, err := a.Dial("b", 10*time.Second)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer conn.Close()
	if _, err := conn.Write([]byte("x")); err != nil {
		t.Fatalf("write: %v", err)
	}
	time.Sleep(300 * time.Millisecond)

	next, err := b.Listen()
	if err != nil {
		t.Fatal(err)
	}
	defer next.Close()
	accepted := make(chan error, 1)
	go func() {
		c, err := next.Accept()
		if err == nil {
			c.Close()
		}
		accepted <- err
	}()
	select {
	case err := <-accepted:
		if err != nil {
			t.Fatalf("accept: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the next ring never received the stream held for it")
	}
}

package session

import (
	"io"
	"net"
	"testing"
	"time"

	"github.com/kafila-research/protocol/direct"
)

// echoOnce answers one connection accepted on ln with what it was sent.
func echoOnce(t *testing.T, ln net.Listener) {
	t.Helper()
	go func() {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		defer c.Close()
		buf := make([]byte, 4)
		if _, err := io.ReadFull(c, buf); err == nil {
			_, _ = c.Write(buf)
		}
	}()
}

func roundTrip(t *testing.T, c net.Conn) {
	t.Helper()
	defer c.Close()
	_ = c.SetDeadline(time.Now().Add(5 * time.Second))
	if _, err := c.Write([]byte("ping")); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 4)
	if _, err := io.ReadFull(c, buf); err != nil || string(buf) != "ping" {
		t.Fatalf("got %q, %v: the connection went to a listener that had closed", buf, err)
	}
}

// A machine that forms a second ring listens on the ring's stream again, and
// every dial meant for the new ring must reach it rather than an accept the
// old ring left parked at the rendezvous.
func TestClosedPathsReleaseTheirStream(t *testing.T) {
	srv, host := rendezvousFor(t)
	member := joinAs(t, srv, host, "m")
	member.Learn(host.PeerID(), host.Key())

	old := NewPaths(member.Transport(StreamRing), nil)
	if _, err := old.Listen(); err != nil {
		t.Fatal(err)
	}
	old.Close()

	fresh := NewPaths(member.Transport(StreamRing), nil)
	defer fresh.Close()
	ln, err := fresh.Listen()
	if err != nil {
		t.Fatal(err)
	}

	for range 3 {
		echoOnce(t, ln)
		c, err := host.Dial(member.PeerID(), StreamRing, 5*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		roundTrip(t, c)
	}
}

// The direct endpoint hands each stream to the ring listening now, never to
// one that has closed.
func TestDirectHandsStreamsToTheCurrentListener(t *testing.T) {
	endpoint := func() (*direct.Endpoint, *direct.Identity, net.PacketConn) {
		pc, err := net.ListenPacket("udp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { pc.Close() })
		id, err := direct.NewIdentity()
		if err != nil {
			t.Fatal(err)
		}
		e, err := direct.New(pc, id, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.Close() })
		return e, id, pc
	}
	a, aID, aConn := endpoint()
	b, bID, bConn := endpoint()
	a.Learn("b", direct.Peer{Addr: bConn.LocalAddr().String(), Fingerprint: bID.Fingerprint})
	b.Learn("a", direct.Peer{Addr: aConn.LocalAddr().String(), Fingerprint: aID.Fingerprint})

	shared := NewDirect(b)
	first, _ := shared.Listen()
	first.Close()
	second, _ := shared.Listen()
	defer second.Close()

	for range 3 {
		echoOnce(t, second)
		c, err := a.Dial("b", 5*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		roundTrip(t, c)
	}
	if _, err := first.Accept(); err == nil {
		t.Fatal("a closed listener accepted")
	}
}

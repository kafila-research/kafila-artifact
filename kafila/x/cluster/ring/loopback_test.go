package ring

import (
	"errors"
	"net"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
)

// A ring of one sends its frame to itself and gets it back over the loopback,
// as the head does with any ring: a return listener, then a link.
func TestARingOfOneComesBackRoundItself(t *testing.T) {
	var l Loopback
	ret, err := ListenReturn(&l)
	if err != nil {
		t.Fatal(err)
	}
	defer ret.Close()
	go func() { _ = ret.Serve() }()

	link, err := DialLink(&l, "next", "self", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer link.Close()

	for seq := uint64(1); seq <= 3; seq++ {
		wait := ret.Expect(seq)
		payload := make([]byte, 40<<10)
		payload[0] = byte(seq)
		if err := link.Send(wire.Request{Seq: seq, Request: "r"}, payload); err != nil {
			t.Fatal(err)
		}
		select {
		case got := <-wait:
			if got.Req.Seq != seq || len(got.Payload) != len(payload) || got.Payload[0] != byte(seq) {
				t.Fatalf("frame %d came back as %d with %d bytes", seq, got.Req.Seq, len(got.Payload))
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("frame %d did not come back", seq)
		}
	}
}

// Nothing listening is an error at the deadline, not a wait forever, and a
// listener closed stops accepting.
func TestTheLoopbackGivesUp(t *testing.T) {
	var l Loopback
	if _, err := l.Dial("self", 50*time.Millisecond); err == nil {
		t.Fatal("dialled with nothing listening")
	}
	ln, _ := l.Listen()
	ln.Close()
	if _, err := ln.Accept(); !errors.Is(err, net.ErrClosed) {
		t.Fatalf("accept after close: %v", err)
	}
	if _, err := l.Dial("self", time.Second); err == nil {
		t.Fatal("dialled a closed listener")
	}
}

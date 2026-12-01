package ring

import (
	"errors"
	"net"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
)

// Closing a link does not wait for a write the next node will never take.
//
// A machine that vanishes stops reading without closing anything, so a
// frame being written to it blocks once the network stops taking bytes. The
// ring is taken down to carry on without that machine, and taking it down
// closed this link behind that write: carrying on waited minutes, for QUIC to
// give up, and looked like a button that did nothing.
func TestClosingALinkDoesNotWaitForAStuckWrite(t *testing.T) {
	// A pipe, not a socket: a write to it blocks until the far end reads, on
	// every system. Over loopback TCP the test once relied on 64 MiB being
	// more than the kernel would buffer, which Windows took whole, so the
	// write it meant to block finished and the test could not run.
	near, far := net.Pipe()
	defer far.Close() // held open and never read: a machine that has gone quiet

	link, err := DialLink(pipeTransport{near}, "next", "quiet-peer", 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}

	payload := make([]byte, 1<<20)
	sent := make(chan error, 1)
	go func() {
		sent <- link.Send(wire.Request{Request: "r", Phase: wire.PhasePrefill, DType: "U8", Shape: []int{len(payload)}}, payload)
	}()
	select {
	case err := <-sent:
		t.Fatalf("a frame to a peer that never reads was written (%v); the test cannot block a write", err)
	case <-time.After(300 * time.Millisecond):
	}

	closed := make(chan error, 1)
	go func() { closed <- link.Close() }()
	select {
	case <-closed:
	case <-time.After(3 * time.Second):
		t.Fatal("closing the link waited for a write the peer will never take")
	}
	select {
	case err := <-sent:
		if err == nil {
			t.Error("the stuck write reported success")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the stuck write did not end when the link closed")
	}
}

// pipeTransport dials one end of a pipe it was given.
type pipeTransport struct{ conn net.Conn }

func (p pipeTransport) Listen() (net.Listener, error) {
	return nil, errors.New("pipeTransport only dials")
}

func (p pipeTransport) Dial(string, time.Duration) (net.Conn, error) { return p.conn, nil }

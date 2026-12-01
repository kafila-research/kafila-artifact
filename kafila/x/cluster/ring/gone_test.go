package ring

import (
	"net"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
)

// A link whose next node has closed its end says so at once, and a frame sent
// into it fails rather than seeming to have been sent.
func TestALinkNoticesTheNextNodeLeaving(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	accepted := make(chan net.Conn, 1)
	go func() {
		c, err := ln.Accept()
		if err == nil {
			accepted <- c
		}
	}()

	l, err := DialLink(Direct{}, "next", ln.Addr().String(), 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	far := <-accepted

	select {
	case <-l.Gone():
		t.Fatal("the link reported gone while the next node still held it")
	case <-time.After(100 * time.Millisecond):
	}

	far.Close()
	select {
	case <-l.Gone():
	case <-time.After(5 * time.Second):
		t.Fatal("the next node closed its end and the link did not notice")
	}
	if l.Err() == nil {
		t.Error("gone, with no reason given")
	}
	if err := l.Send(wire.Request{Phase: wire.PhaseAlign, Seq: 1}, nil); err == nil {
		t.Error("a frame sent into a link whose far end has gone seemed to go")
	}
}

// Closing the link here is not the far end leaving, and a link that is not
// watched is never gone.
func TestALinkClosedHereIsNotReportedAsTheFarEndLeaving(t *testing.T) {
	near, far := net.Pipe()
	defer far.Close()
	l := &Link{Name: "next", conn: near, gone: make(chan struct{})}
	go l.watch(near)
	l.Close()
	<-l.Gone()

	var unwatched Link
	select {
	case <-unwatched.Gone():
		t.Fatal("an unwatched link reported gone")
	default:
	}
}

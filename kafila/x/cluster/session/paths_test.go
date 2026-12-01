package session

import (
	"errors"
	"net"
	"sync"
	"testing"
	"time"
)

// fakePath is a transport that records the peers dialled over it, fails while
// told to, and hands its listener whatever is pushed to it.
type fakePath struct {
	name string

	mu     sync.Mutex
	dialed []string
	fail   bool
	ln     *fakeListener
}

func (f *fakePath) Dial(peer string, _ time.Duration) (net.Conn, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.dialed = append(f.dialed, peer)
	if f.fail {
		return nil, errors.New(f.name + " is down")
	}
	a, b := net.Pipe()
	b.Close()
	return a, nil
}

func (f *fakePath) Listen() (net.Listener, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.ln = &fakeListener{conns: make(chan net.Conn, 1), closed: make(chan struct{})}
	return f.ln, nil
}

func (f *fakePath) dials() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.dialed...)
}

type fakeListener struct {
	conns  chan net.Conn
	once   sync.Once
	closed chan struct{}
}

func (l *fakeListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *fakeListener) Close() error {
	l.once.Do(func() { close(l.closed) })
	return nil
}
func (l *fakeListener) Addr() net.Addr { return &net.UDPAddr{} }

// An edge dials directly where traversal found a path, by QUIC through the
// relay where the relay carries datagrams, and over the TCP relay otherwise.
func TestAnEdgeDialsOverTheBestPathItHas(t *testing.T) {
	relay, dir, quic := &fakePath{name: "relay"}, &fakePath{name: "direct"}, &fakePath{name: "relayed-quic"}
	p := NewPaths(relay, dir)
	p.UseRelayedQUIC(quic)
	p.Prefer("near")
	p.PreferRelayedQUIC("far")
	for _, peer := range []string{"near", "far", "unknown"} {
		c, err := p.Dial(peer, time.Second)
		if err != nil {
			t.Fatalf("dial %s: %v", peer, err)
		}
		c.Close()
	}
	if got := dir.dials(); len(got) != 1 || got[0] != "near" {
		t.Errorf("direct dialled %v, want [near]", got)
	}
	if got := quic.dials(); len(got) != 1 || got[0] != "far" {
		t.Errorf("relayed QUIC dialled %v, want [far]", got)
	}
	if got := relay.dials(); len(got) != 1 || got[0] != "unknown" {
		t.Errorf("the TCP relay dialled %v, want [unknown]", got)
	}
}

// QUIC through the relay that stops working falls back to the TCP relay, and
// is not tried again for that peer.
func TestRelayedQUICThatFailsFallsBackToTCP(t *testing.T) {
	relay, quic := &fakePath{name: "relay"}, &fakePath{name: "relayed-quic", fail: true}
	p := NewPaths(relay, nil)
	p.UseRelayedQUIC(quic)
	p.PreferRelayedQUIC("far")
	for range 2 {
		c, err := p.Dial("far", time.Second)
		if err != nil {
			t.Fatalf("dial: %v", err)
		}
		c.Close()
	}
	if got := quic.dials(); len(got) != 1 {
		t.Errorf("relayed QUIC tried %d times, want once", len(got))
	}
	if got := relay.dials(); len(got) != 2 {
		t.Errorf("the TCP relay dialled %d times, want twice", len(got))
	}
}

// A node accepts on every path it has, relayed QUIC included: it cannot know
// which its predecessor chose.
func TestANodeAcceptsOnEveryPath(t *testing.T) {
	relay, dir, quic := &fakePath{name: "relay"}, &fakePath{name: "direct"}, &fakePath{name: "relayed-quic"}
	p := NewPaths(relay, dir)
	p.UseRelayedQUIC(quic)
	ln, err := p.Listen()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	for _, f := range []*fakePath{relay, dir, quic} {
		a, b := net.Pipe()
		defer b.Close()
		f.ln.conns <- a
		got := make(chan net.Conn, 1)
		go func() {
			c, _ := ln.Accept()
			got <- c
		}()
		select {
		case c := <-got:
			if c != a {
				t.Errorf("%s: accepted another connection", f.name)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("%s: nothing accepted", f.name)
		}
	}
}

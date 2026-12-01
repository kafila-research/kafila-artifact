package session

import (
	"context"
	"log/slog"
	"net"
	"sync"
	"sync/atomic"
	"time"
)

// How long a member waits for the head to answer an interface stream over a
// direct path before asking the rendezvous instead, and how long it then
// leaves the direct path alone. The path is already connected, so an answer
// is one round trip; a head that does not give one in this time is not going
// to, and each prompt should not pay the wait to find that out again.
const (
	interfaceDirectTimeout = 5 * time.Second
	interfaceDirectBackoff = 30 * time.Second
)

// InterfaceDialer reaches a head's interface over the direct path to it where
// there is one, and through the rendezvous (relayed) where there is not.
//
// A member forwards every prompt it is sent to the head. Through the
// rendezvous that is two legs via wherever the rendezvous is, whatever the
// distance between the two machines: in a smoke test across Canada, the US
// East coast and Melbourne it was 470ms of a 489ms first token, against 19ms
// at the head, between two machines probing had already connected directly.
// So a member with that path uses it.
//
// d is nil where there is no direct path to the head, or the head did not say
// it serves its interface on one (Capability.DirectInterface), and then every
// dial is relayed. A direct dial that fails is relayed too, and the direct
// path is left alone for a while before it is tried again.
func InterfaceDialer(head string, d *Direct, relayed func(ctx context.Context) (net.Conn, error)) func(ctx context.Context) (net.Conn, error) {
	if d == nil {
		return relayed
	}
	var (
		retryAt atomic.Int64 // unix nanoseconds before which the direct path is not tried
		saidOK  sync.Once
	)
	return func(ctx context.Context) (net.Conn, error) {
		if time.Now().UnixNano() >= retryAt.Load() {
			timeout := interfaceDirectTimeout
			if dl, ok := ctx.Deadline(); ok && time.Until(dl) < timeout {
				timeout = time.Until(dl)
			}
			c, err := d.DialInterface(head, timeout)
			if err == nil {
				saidOK.Do(func() { slog.Info("prompts reach the head over the direct path", "head", head) })
				return c, nil
			}
			retryAt.Store(time.Now().Add(interfaceDirectBackoff).UnixNano())
			slog.Info("prompts go through the rendezvous: the direct path to the head did not serve its interface",
				"head", head, "error", err, "retry_in", interfaceDirectBackoff)
		}
		return relayed(ctx)
	}
}

// MergeListeners accepts from every listener given, as one. Closing it closes
// them all. Nil listeners are skipped; with none left it returns nil.
func MergeListeners(lns ...net.Listener) net.Listener {
	var live []net.Listener
	for _, ln := range lns {
		if ln != nil {
			live = append(live, ln)
		}
	}
	switch len(live) {
	case 0:
		return nil
	case 1:
		return live[0]
	}
	m := &merged{lns: live, conns: make(chan net.Conn), done: make(chan struct{})}
	m.open.Store(int32(len(live)))
	for _, ln := range live {
		go m.pump(ln)
	}
	return m
}

type merged struct {
	lns   []net.Listener
	conns chan net.Conn
	done  chan struct{}
	once  sync.Once
	open  atomic.Int32 // listeners still accepting
}

func (m *merged) pump(ln net.Listener) {
	defer func() {
		// The last listener to stop ends the merged one, so Accept does not
		// wait for streams that can no longer come.
		if m.open.Add(-1) == 0 {
			m.Close()
		}
	}()
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		select {
		case m.conns <- c:
		case <-m.done:
			c.Close()
			return
		}
	}
}

func (m *merged) Accept() (net.Conn, error) {
	select {
	case c := <-m.conns:
		return c, nil
	case <-m.done:
		return nil, net.ErrClosed
	}
}

func (m *merged) Close() error {
	m.once.Do(func() {
		close(m.done)
		for _, ln := range m.lns {
			ln.Close()
		}
	})
	return nil
}

func (m *merged) Addr() net.Addr { return m.lns[0].Addr() }

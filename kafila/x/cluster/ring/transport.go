package ring

import (
	"fmt"
	"net"
	"time"
)

// Transport is how a node reaches its neighbours in the ring.
//
// Every node does exactly two things to its neighbours: it accepts frames from
// the one behind it and opens a stream to the one in front. That is true of the
// head as well — its "return listener" is the same accept, and the tail dialling
// it is the same dial — so one interface covers every position in the ring.
//
// It exists so that a machine which cannot be dialled can still take part. A
// direct transport needs the far side to accept an inbound connection, which
// behind NAT it cannot; a rendezvous-backed one has both sides dial out to a
// service that pairs them. Both hand back a net.Listener and a net.Conn, so
// nothing in the ring changes between them, and a future direct-after-hole-
// punching path is a third implementation rather than a rewrite.
type Transport interface {
	// Listen accepts streams opened to this node.
	Listen() (net.Listener, error)

	// Dial opens a stream to a named peer. The name is an address for a direct
	// transport and a peer id for a rendezvous-backed one; the caller does not
	// need to know which.
	Dial(peer string, timeout time.Duration) (net.Conn, error)
}

// Direct is the transport for machines that can address each other: a LAN, a
// tunnel, or a host with a forwarded port.
//
// It requires the far side to accept an unsolicited inbound connection, which is
// exactly what an ordinary consumer network refuses. It is kept because it is
// the right thing on a LAN and because it is what the existing tests and the
// hand-configured `--shard` path use.
type Direct struct {
	// Address is where this node accepts frames, as host:port.
	Address string
}

func (d Direct) Listen() (net.Listener, error) {
	// Checked here rather than in NodeSpec, because it is this transport that
	// needs an address; a relayed one does not.
	if d.Address == "" {
		return nil, fmt.Errorf("agent: a direct transport needs an address to accept frames on")
	}
	ln, err := net.Listen("tcp", d.Address)
	if err != nil {
		return nil, fmt.Errorf("agent: listen on %s: %w", d.Address, err)
	}
	return ln, nil
}

// Dial retries until the deadline. A ring starts as several processes at once
// and each loads hundreds of megabytes before it listens, so the first attempt
// routinely arrives too early — that is ordinary startup skew rather than a
// failure.
func (d Direct) Dial(peer string, timeout time.Duration) (net.Conn, error) {
	deadline := time.Now().Add(timeout)
	for {
		conn, err := net.DialTimeout("tcp", peer, 2*time.Second)
		if err == nil {
			if tcp, ok := conn.(*net.TCPConn); ok {
				_ = tcp.SetNoDelay(true)
			}
			return conn, nil
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("agent: %s did not come up within %s: %w", peer, timeout, err)
		}
		time.Sleep(250 * time.Millisecond)
	}
}

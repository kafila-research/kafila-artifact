package ring

import (
	"fmt"
	"net"
	"sync"
	"time"
)

// Loopback is the transport for a ring of one machine, whose only link is to
// itself: the head's frame goes out to "the next node" and comes straight back
// to its own return listener.
//
// A group with one member was given the relay for that link, since it has no
// neighbour to find a path to, so every token it decoded crossed to the
// rendezvous and back: 323 ms a token from Sydney, for a model the machine
// runs in tens of milliseconds. Kept in the process, the link costs a copy.
//
// The streams are in-memory pipes, not a port on localhost, so nothing else on
// the machine can connect to the ring. A pipe has no buffer, which a ring link
// does not need: frames go one way, and the return listener reads each as it
// arrives.
type Loopback struct {
	mu sync.Mutex
	ln *loopbackListener
}

// Listen accepts the streams Dial opens; a second Listen replaces the first.
func (l *Loopback) Listen() (net.Listener, error) {
	ln := &loopbackListener{conns: make(chan net.Conn), closed: make(chan struct{})}
	l.mu.Lock()
	l.ln = ln
	l.mu.Unlock()
	return ln, nil
}

// Dial opens a stream to this machine's own listener, whatever peer is named,
// waiting up to timeout for it to listen and accept.
func (l *Loopback) Dial(peer string, timeout time.Duration) (net.Conn, error) {
	deadline := time.After(timeout)
	for {
		l.mu.Lock()
		ln := l.ln
		l.mu.Unlock()
		if ln == nil {
			select {
			case <-deadline:
				return nil, fmt.Errorf("agent: nothing listening on this machine for %s within %s", peer, timeout)
			case <-time.After(10 * time.Millisecond):
				continue
			}
		}
		near, far := net.Pipe()
		select {
		case ln.conns <- far:
			return near, nil
		case <-ln.closed:
			near.Close()
			far.Close()
			return nil, fmt.Errorf("agent: this machine stopped listening for %s", peer)
		case <-deadline:
			near.Close()
			far.Close()
			return nil, fmt.Errorf("agent: this machine did not accept %s within %s", peer, timeout)
		}
	}
}

type loopbackListener struct {
	conns  chan net.Conn
	once   sync.Once
	closed chan struct{}
}

func (ln *loopbackListener) Accept() (net.Conn, error) {
	select {
	case c := <-ln.conns:
		return c, nil
	case <-ln.closed:
		return nil, net.ErrClosed
	}
}

func (ln *loopbackListener) Close() error {
	ln.once.Do(func() { close(ln.closed) })
	return nil
}

func (ln *loopbackListener) Addr() net.Addr { return loopbackAddr{} }

type loopbackAddr struct{}

func (loopbackAddr) Network() string { return "loopback" }
func (loopbackAddr) String() string  { return "this machine" }

var _ Transport = (*Loopback)(nil)

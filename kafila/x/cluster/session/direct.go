package session

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"sync"
	"time"

	"github.com/kafila-research/protocol/direct"
)

// Direct is a machine's direct endpoint, kept for the life of its session and
// shared by every ring the session forms in turn.
//
// A session that changes model forms a new ring on the same machines, and the
// direct paths it found are worth keeping: the socket they were punched from
// is the one the NAT mappings belong to. But the endpoint delivers every
// inbound stream on one queue, and a ring that has closed cannot stop its
// listener taking from it: closing that listener does nothing. So one
// goroutine accepts for the endpoint's whole life and hands each stream to
// whichever ring is listening now.
//
// A stream can also arrive before any ring is listening, and is then held for
// the next one rather than refused. Unlike a relayed dial, which waits at the
// rendezvous until the far end listens, a direct dial succeeds as soon as the
// far endpoint answers, and the dialler writes at once. Neighbours finish
// traversal at different times, so a head can dial and send the first frame
// seconds before its successor starts listening. Closing that stream lost the
// frame with no error anywhere, and a five-machine ring waited on it until
// its alignment deadline.
type Direct struct {
	e *direct.Endpoint

	mu      sync.Mutex
	current *directListener

	// iface takes the streams opened to reach this machine's interface,
	// which a direct stream says by beginning with interfaceTag. Nil while
	// nothing serves it here: a member asking then hears no and asks the
	// rendezvous instead.
	iface *directListener

	// echo takes the streams pairwise probing times paths over (probe.go),
	// which begin with a zero counter. Apart from the ring's, because a host
	// that plans and loads quickly dials its successor's ring while that
	// machine is still probing, and handed to the echo server the ring's first
	// frame came back to it and the stream closed: "the next node closed the
	// link", and a session that never formed.
	echo *directListener

	// opened is closed, and replaced, each time a ring starts listening, so a
	// stream held for want of one can wait for the next.
	opened chan struct{}
}

// NewDirect shares e between the rings a session forms.
func NewDirect(e *direct.Endpoint) *Direct {
	d := &Direct{e: e, opened: make(chan struct{})}
	go d.accept()
	return d
}

// Endpoint is the endpoint underneath, for traversal.
func (d *Direct) Endpoint() *direct.Endpoint { return d.e }

// Listen accepts the streams opened to this machine from now until the
// listener is closed, or until another is opened.
func (d *Direct) Listen() (net.Listener, error) {
	l := &directListener{d: d, conns: make(chan net.Conn), closed: make(chan struct{})}
	d.mu.Lock()
	previous := d.current
	d.current = l
	close(d.opened)
	d.opened = make(chan struct{})
	d.mu.Unlock()
	if previous != nil {
		previous.Close()
	}
	return l, nil
}

// Dial opens a stream to a peer.
func (d *Direct) Dial(peer string, timeout time.Duration) (net.Conn, error) {
	return d.e.Dial(peer, timeout)
}

func (d *Direct) accept() {
	ln, _ := d.e.Listen()
	for {
		c, err := ln.Accept()
		if err != nil {
			d.mu.Lock()
			current, iface, echo := d.current, d.iface, d.echo
			d.mu.Unlock()
			for _, l := range []*directListener{current, iface, echo} {
				if l != nil {
					l.Close()
				}
			}
			return
		}
		// Each stream is read for its tag on its own, so one slow to say
		// what it is holds up no other.
		go d.route(c)
	}
}

// interfaceTag begins a direct stream opened to reach the runner's interface
// rather than a ring. Every other stream on the endpoint keeps the shape it
// had before there was a tag, and none can begin this way: a ring frame
// begins with its header's length, a big-endian uint32 under a mebibyte
// (wire.MaxHeaderSize), so a zero byte, and a probe's echo with an eight-byte
// counter from zero. The trailing digit is the exchange's version.
const interfaceTag = "KAFILAI1"

// Answers to an interface stream, written by the machine it reached.
const (
	interfaceServed  byte = 'Y'
	interfaceRefused byte = 'N'
)

// route reads enough of a stream to know what it is for, and hands it on with
// what was read put back. A QUIC stream reaches this side only once its dialler
// has written to it, so the read does not wait on anything here.
func (d *Direct) route(c net.Conn) {
	br := bufio.NewReaderSize(c, len(interfaceTag))
	first, err := br.Peek(1)
	if err == nil && first[0] == 0 {
		// A ring frame's first four bytes are its header's length, which is
		// never zero; a probe's echo begins with a counter of zero.
		if head, err := br.Peek(echoPrefix); err == nil && isEcho(head) {
			d.mu.Lock()
			echo := d.echo
			d.mu.Unlock()
			if echo == nil || !echo.deliver(&peeked{Conn: c, r: br}) {
				c.Close() // probing is over here; the prober times this path as failed
			}
			return
		}
	}
	if err != nil || first[0] != interfaceTag[0] {
		d.hand(&peeked{Conn: c, r: br})
		return
	}
	head, _ := br.Peek(len(interfaceTag))
	if string(head) != interfaceTag {
		d.hand(&peeked{Conn: c, r: br})
		return
	}
	_, _ = br.Discard(len(interfaceTag))

	d.mu.Lock()
	iface := d.iface
	d.mu.Unlock()
	if iface == nil || !iface.deliver(&peeked{Conn: c, r: br}, interfaceServed) {
		_, _ = c.Write([]byte{interfaceRefused})
		c.Close()
	}
}

// echoPrefix is how much of a stream says it is a probe's echo: the first
// four bytes, all zero, where a ring frame has its header's length.
const echoPrefix = 4

func isEcho(head []byte) bool {
	for _, b := range head[:echoPrefix] {
		if b != 0 {
			return false
		}
	}
	return true
}

// ListenEcho accepts the streams probing opens to time this machine's direct
// path (they begin with a zero counter), apart from any ring's, until the
// listener is closed.
func (d *Direct) ListenEcho() net.Listener {
	l := &directListener{d: d, conns: make(chan net.Conn), closed: make(chan struct{})}
	d.mu.Lock()
	previous := d.echo
	d.echo = l
	d.mu.Unlock()
	if previous != nil {
		previous.Close()
	}
	return l
}

// ListenInterface accepts the streams other machines open to reach this
// machine's interface directly (DialInterface), until the listener is
// closed. A stream that arrives while none is open is refused, and its
// dialler goes through the rendezvous.
func (d *Direct) ListenInterface() net.Listener {
	l := &directListener{d: d, conns: make(chan net.Conn), closed: make(chan struct{}), iface: true}
	d.mu.Lock()
	previous := d.iface
	d.iface = l
	d.mu.Unlock()
	if previous != nil {
		previous.Close()
	}
	return l
}

// DialInterface opens a stream to peer's interface over the direct path.
//
// It succeeds only once the peer has said it serves its interface on this
// stream. A peer from before there was a tag would hand the stream to its
// ring, so the caller asks only a peer whose capability says it understands
// one (Capability.DirectInterface); a peer that understands it but serves no
// interface now says no. Either way the caller can go through the rendezvous
// instead.
func (d *Direct) DialInterface(peer string, timeout time.Duration) (net.Conn, error) {
	c, err := d.e.Dial(peer, timeout)
	if err != nil {
		return nil, err
	}
	_ = c.SetDeadline(time.Now().Add(timeout))
	if _, err := io.WriteString(c, interfaceTag); err != nil {
		c.Close()
		return nil, fmt.Errorf("session: ask %s for its interface: %w", peer, err)
	}
	var answer [1]byte
	if _, err := io.ReadFull(c, answer[:]); err != nil {
		c.Close()
		return nil, fmt.Errorf("session: %s did not answer for its interface: %w", peer, err)
	}
	_ = c.SetDeadline(time.Time{})
	if answer[0] != interfaceServed {
		c.Close()
		return nil, fmt.Errorf("session: %s serves no interface on its direct path", peer)
	}
	return c, nil
}

// peeked is a stream with the bytes read to route it put back in front.
type peeked struct {
	net.Conn
	r *bufio.Reader
}

func (p *peeked) Read(b []byte) (int, error) { return p.r.Read(b) }

// hand gives c to the ring listening now, or to the next to listen.
//
// Only a ring forming dials, so a stream that finds no ring listening belongs
// to the one about to: its dialler has already moved on and is writing to it.
func (d *Direct) hand(c net.Conn) {
	for {
		d.mu.Lock()
		current, opened := d.current, d.opened
		d.mu.Unlock()
		if current != nil && current.deliver(c) {
			return
		}
		<-opened
	}
}

type directListener struct {
	d      *Direct
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once

	// iface marks the listener for interface streams, not a ring's.
	iface bool
}

// deliver hands c to whoever accepts next, first writing answer to it where
// one is given, so a dialler hears yes only once its stream has been taken.
func (l *directListener) deliver(c net.Conn, answer ...byte) bool {
	select {
	case l.conns <- c:
		if len(answer) > 0 {
			if _, err := c.Write(answer); err != nil {
				c.Close()
			}
		}
		return true
	case <-l.closed:
		return false
	}
}

func (l *directListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *directListener) Close() error {
	l.once.Do(func() {
		close(l.closed)
		l.d.mu.Lock()
		if l.d.current == l {
			l.d.current = nil
		}
		if l.d.iface == l {
			l.d.iface = nil
		}
		if l.d.echo == l {
			l.d.echo = nil
		}
		l.d.mu.Unlock()
	})
	return nil
}

func (l *directListener) Addr() net.Addr { return l.d.e.LocalAddr() }

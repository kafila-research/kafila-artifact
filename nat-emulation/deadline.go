package emulation

import (
	"net"
	"os"
	"sync"
	"time"
)

// Deadlines over a connection that has none.
//
// The emulator's sockets do not implement SetReadDeadline — they panic with a
// note saying it was never needed. Everything measured here needs it: a probe
// that cannot time out cannot report a blocked network, and "no reply" is one
// of the findings, not an absence of one.
//
// So it is supplied here rather than worked around. One goroutine reads
// continuously into a queue and ReadFrom takes from the queue with a deadline,
// which is not the same as interrupting a read: a packet that arrives after the
// deadline is kept and delivered to the next caller instead of being lost. That
// matters for a probe, where a late reply to one question is often the answer to
// the next.

type packet struct {
	data []byte
	from net.Addr
	err  error
}

// deadlined wraps a PacketConn that cannot be given deadlines.
type deadlined struct {
	net.PacketConn

	queue chan packet
	once  sync.Once

	mu       sync.Mutex
	deadline time.Time
}

func withDeadlines(pc net.PacketConn) net.PacketConn {
	d := &deadlined{PacketConn: pc, queue: make(chan packet, 64)}
	d.once.Do(func() { go d.pump() })
	return d
}

func (d *deadlined) pump() {
	for {
		buf := make([]byte, 2048)
		n, from, err := d.PacketConn.ReadFrom(buf)
		if err != nil {
			select {
			case d.queue <- packet{err: err}:
			default:
			}
			return
		}
		d.queue <- packet{data: buf[:n], from: from}
	}
}

func (d *deadlined) ReadFrom(p []byte) (int, net.Addr, error) {
	d.mu.Lock()
	deadline := d.deadline
	d.mu.Unlock()

	var timeout <-chan time.Time
	if !deadline.IsZero() {
		t := time.NewTimer(time.Until(deadline))
		defer t.Stop()
		timeout = t.C
	}

	select {
	case pkt := <-d.queue:
		if pkt.err != nil {
			return 0, nil, pkt.err
		}
		return copy(p, pkt.data), pkt.from, nil
	case <-timeout:
		// The error a caller checks for, so that a timeout here is
		// indistinguishable from one on a real socket.
		return 0, nil, os.ErrDeadlineExceeded
	}
}

func (d *deadlined) SetReadDeadline(t time.Time) error {
	d.mu.Lock()
	d.deadline = t
	d.mu.Unlock()
	return nil
}

func (d *deadlined) SetWriteDeadline(time.Time) error { return nil }

func (d *deadlined) SetDeadline(t time.Time) error { return d.SetReadDeadline(t) }

package ring

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
)

// The pipeline is a ring. A frame enters at the head, passes through each node
// in turn, and comes back to the head having been round once.
//
// The obvious alternative is a star, where the head sends to each node and
// waits for the answer before sending to the next. It is easier to write and
// worse in two ways that matter. It moves the hidden state four times per
// forward instead of three, which on a 4 MiB prefill chunk is 16 MiB against
// 12. And it puts the head in the path of every hop, so the head can never be
// doing anything else — which forecloses the overlap that makes prefill worth
// splitting at all.
//
// The cost is that no single machine observes a link end to end, so per-link
// timing is no longer available. What is available is better: the head times
// the whole circuit on its own clock, every node reports its own compute on
// its own clock, and the difference is the time genuinely in flight. No
// comparison between clocks anywhere.

// Link sends frames to the next node in the ring.
//
// It holds one connection for its lifetime. A decode frame carries 2 KiB, far
// less than a TCP handshake costs, so reconnecting per token would make
// connection setup the dominant term in the thing being measured.
type Link struct {
	Name    string
	Address string

	// mu keeps frames whole: one is written at a time. cm guards conn, and is
	// never held across a write, so closing the link or noticing the far end
	// has gone does not wait behind a write that cannot finish. A write to a
	// machine that vanished blocks once the network stops taking bytes, which
	// on a relayed link is until QUIC gives up minutes later; carrying on
	// without that machine waited behind it, and looked to the host like a
	// button that did nothing.
	mu   sync.Mutex
	cm   sync.Mutex
	conn net.Conn

	// simulated is delay injected before sending, standing in for a link this
	// deployment does not physically have. It is reported separately from
	// anything measured, so a demonstration can never be mistaken for a
	// result.
	simulated time.Duration

	// delayed carries frames to the goroutine that writes each one once its
	// delay has passed, and failed holds that goroutine's first write error
	// for the next Send to report. Both exist only while a delay is set.
	delayed chan delayedFrame
	failed  atomic.Pointer[error]
	stopped chan struct{}

	// gone is closed when the next node closes its end, which is the one
	// thing it ever says on this connection (see watch). farEnd is why.
	gone   chan struct{}
	farEnd atomic.Pointer[error]
}

type delayedFrame struct {
	req     wire.Request
	payload []byte
	due     time.Time
}

// DialLink opens a link to the next node over the given transport.
//
// Whether that is a direct connection or a relayed one is the transport's
// business; a Link only ever needed a net.Conn.
func DialLink(t Transport, name, peer string, timeout time.Duration) (*Link, error) {
	conn, err := t.Dial(peer, timeout)
	if err != nil {
		return nil, fmt.Errorf("agent: link %s to %s: %w", name, peer, err)
	}
	l := &Link{Name: name, Address: peer, conn: conn, gone: make(chan struct{})}
	go l.watch(conn)
	return l, nil
}

// watch notices the next node closing its end.
//
// A link carries frames one way, and the next node never writes on it, so a
// read here returns only when that node has closed the connection or it has
// broken. Without this nobody notices: the head writes a frame, the write
// succeeds into a connection whose far end has gone, and the head waits for a
// circuit that cannot come back until its deadline, which for the first frame
// is tens of minutes. A five-machine ring sat exactly so, saying only that it
// was still closing the ring.
func (l *Link) watch(conn net.Conn) {
	var b [1]byte
	_, err := conn.Read(b[:])
	if err == nil || errors.Is(err, io.EOF) {
		err = errors.New("the next node closed the link")
	}
	l.cm.Lock()
	closedHere := l.conn == nil
	l.cm.Unlock()
	if !closedHere {
		slog.Warn("ring: the link to the next node has gone", "link", l.Name, "to", l.Address, "error", err)
		// A write already under way would wait for bytes nobody will take.
		_ = conn.SetWriteDeadline(time.Now())
	}
	err = fmt.Errorf("agent: link %s to %s: %w", l.Name, l.Address, err)
	l.farEnd.Store(&err)
	close(l.gone)
}

// Gone is closed once the next node has closed its end of the link. It is nil,
// and so never ready, for a link that is not watched.
func (l *Link) Gone() <-chan struct{} { return l.gone }

// Err is why the link has gone, or nil while it has not.
func (l *Link) Err() error {
	if err := l.farEnd.Load(); err != nil {
		return *err
	}
	return nil
}

// Simulate sets an artificial one-way delay on this link.
//
// The delay is spent in flight, not by the sender. A real link hands a frame to
// the network and returns, and the frame arrives later; a sender that slept for
// the delay itself would be blocked for the first leg of every lap, hiding half
// the lap from anything that overlaps work with it. So Send queues the frame,
// and a goroutine writes each one when its delay has passed, in order.
func (l *Link) Simulate(d time.Duration) {
	l.simulated = d
	if d > 0 && l.delayed == nil {
		l.delayed = make(chan delayedFrame, 1024)
		l.stopped = make(chan struct{})
		go l.deliver()
	}
}

// deliver writes queued frames as their delays elapse. The delay is the same
// for every frame, so writing in arrival order keeps them in order.
func (l *Link) deliver() {
	defer close(l.stopped)
	for f := range l.delayed {
		time.Sleep(time.Until(f.due))
		if err := l.write(f.req, f.payload); err != nil {
			l.failed.CompareAndSwap(nil, &err)
		}
	}
}

// Simulated reports the injected delay.
func (l *Link) Simulated() time.Duration { return l.simulated }

// Send forwards a frame. The injected delay, if any, is applied here so it sits
// on the wire rather than inside a node's reported compute.
func (l *Link) Send(req wire.Request, payload []byte) error {
	if l.delayed != nil {
		if err := l.failed.Load(); err != nil {
			return *err
		}
		l.delayed <- delayedFrame{req: req, payload: payload, due: time.Now().Add(l.simulated)}
		return nil
	}
	return l.write(req, payload)
}

// write puts one frame on the connection.
func (l *Link) write(req wire.Request, payload []byte) error {
	l.mu.Lock()
	defer l.mu.Unlock()

	l.cm.Lock()
	conn := l.conn
	l.cm.Unlock()
	if conn == nil {
		return fmt.Errorf("agent: link to %s is closed", l.Name)
	}
	if err := l.Err(); err != nil {
		return err
	}
	if err := wire.WriteFrame(conn, req, payload); err != nil {
		return fmt.Errorf("agent: send to %s: %w", l.Name, err)
	}
	slog.Debug("ring: frame sent",
		"to", l.Name, "seq", req.Seq, "phase", req.Phase, "bytes", len(payload))
	return nil
}

// Close releases the connection, after any frames still queued behind a
// simulated delay have been delivered, for up to linkDrain. A write under way
// is not waited for: it fails, since the connection it was writing to is gone.
func (l *Link) Close() error {
	if l.delayed != nil {
		close(l.delayed)
		select {
		case <-l.stopped:
		case <-time.After(linkDrain):
			_ = l.closeConn()
			<-l.stopped
		}
		l.delayed = nil
	}
	return l.closeConn()
}

// linkDrain bounds how long Close waits for delayed frames to go out.
const linkDrain = 5 * time.Second

// closeConn ends any write under way and closes the connection. Closing alone
// does not end a write blocked on a QUIC stream, which only closes its own
// direction; a deadline in the past ends it on every kind of connection.
func (l *Link) closeConn() error {
	l.cm.Lock()
	conn := l.conn
	l.conn = nil
	l.cm.Unlock()
	if conn == nil {
		return nil
	}
	_ = conn.SetWriteDeadline(time.Now())
	return conn.Close()
}

// Hinted is a holder that can use the head's word on which request's frame
// follows this one. It is told before the frame runs.
type Hinted interface {
	Hint(sequence, next string)
}

// RingNode is a non-head node: it accepts frames from its predecessor, runs its
// blocks, and forwards to its successor.
type RingNode struct {
	// holder is whatever applies this node's blocks. An interface rather than
	// the concrete shard, so that a node can be built without an inference
	// engine behind it -- see Holder.
	holder Holder
	next   *Link
	ln     net.Listener

	// tail is set on the node whose successor is the head, the one that
	// honours a frame's ReturnLast.
	tail bool

	// What is in flight, so that Close can wait for it. A node closed to
	// form another ring is followed by its memory being freed, and a frame
	// still being applied then would be applied to freed weights.
	mu       sync.Mutex
	conns    map[net.Conn]struct{}
	handlers sync.WaitGroup
	closed   bool
}

// Addr is the address this node accepts on.
func (n *RingNode) Addr() string { return n.ln.Addr().String() }

// Close stops the node, and returns once no frame is being handled.
func (n *RingNode) Close() error {
	err := n.ln.Close()
	if n.next != nil {
		_ = n.next.Close()
	}
	n.mu.Lock()
	n.closed = true
	for c := range n.conns {
		c.Close()
	}
	n.mu.Unlock()
	n.handlers.Wait()
	return err
}

// track records a connection being handled, and reports false once the node
// has closed.
func (n *RingNode) track(c net.Conn) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.closed {
		return false
	}
	if n.conns == nil {
		n.conns = map[net.Conn]struct{}{}
	}
	n.conns[c] = struct{}{}
	n.handlers.Add(1)
	return true
}

func (n *RingNode) untrack(c net.Conn) {
	n.mu.Lock()
	delete(n.conns, c)
	n.mu.Unlock()
	n.handlers.Done()
}

// Serve handles frames until the listener closes.
func (n *RingNode) Serve() error {
	for {
		conn, err := n.ln.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}
		if !n.track(conn) {
			conn.Close()
			return nil
		}
		go func() {
			defer n.untrack(conn)
			n.handle(conn)
		}()
	}
}

func (n *RingNode) handle(conn net.Conn) {
	defer conn.Close()

	if tcp, ok := conn.(*net.TCPConn); ok {
		_ = tcp.SetNoDelay(true)
	}

	for {
		var req wire.Request
		payload, received, err := wire.ReadFrameTimed(conn, &req)
		if err != nil {
			if !errors.Is(err, io.EOF) {
				slog.Debug("ring node connection closed", "blocks", n.holder.Blocks(), "error", err)
			}
			return
		}
		slog.Debug("ring: frame received",
			"blocks", n.holder.Blocks(), "seq", req.Seq, "phase", req.Phase, "bytes", len(payload))

		arrived := len(payload)
		payload, err = wire.Decode(&req, payload)
		var out []byte
		if err == nil {
			out, err = n.step(&req, payload, received, arrived)
		}
		if err != nil {
			// There is no reply path in a ring, so a failure has to travel
			// forward like everything else. The head is the only node that can
			// surface it to a caller.
			slog.Error("ring node failed", "blocks", n.holder.Blocks(), "error", err)
			req.Reports = append(req.Reports, wire.StageReport{
				Node: n.holder.Blocks().String(), CacheOffset: -1,
			})
			out, req.Encoding = nil, ""
		}

		// Encoded again for the next link when the head asked for it: each
		// node passes on its own blocks' output, so each encodes its own.
		out = wire.Encode(&req, out)
		if err := n.next.Send(req, out); err != nil {
			slog.Error("ring node could not forward", "blocks", n.holder.Blocks(), "error", err)
			return
		}
	}
}

// step runs this node's part and appends its report to the frame.
func (n *RingNode) step(req *wire.Request, payload []byte, received time.Duration, arrived int) ([]byte, error) {
	if req.Phase == wire.PhaseAlign {
		if req.Reset {
			// A reset naming a request frees that request alone, which is what
			// a finished generation sends. Only the reserved alignment id means
			// "drop everything", which is the recovery path for nodes that
			// disagree about where their caches rest.
			if req.Request == wire.AlignSequence || req.Request == "" {
				if err := n.holder.Reset(); err != nil {
					return nil, err
				}
			} else if err := n.holder.Release(req.Request); err != nil {
				return nil, err
			}
		}
		req.Reports = append(req.Reports, wire.StageReport{
			Node:        n.holder.Blocks().String(),
			CacheOffset: n.holder.Offset(req.Request),
			Simulated:   n.next.Simulated(),
		})
		return nil, nil
	}

	if err := wire.ValidateFrame(*req, payload); err != nil {
		return nil, err
	}

	if h, ok := n.holder.(Hinted); ok {
		h.Hint(req.Request, req.Next)
	}

	started := time.Now()
	outDType, outShape, out, err := n.holder.Forward(
		req.Request, req.DType, req.Shape, payload, req.SeqOffsets, req.SeqQueryLens)
	if err != nil {
		return nil, err
	}

	computed := time.Since(started)
	if n.tail && req.ReturnLast {
		outShape, out = lastRows(outDType, outShape, out, req.SeqQueryLens)
	}

	req.DType = outDType
	req.Shape = outShape
	req.Reports = append(req.Reports, wire.StageReport{
		Node:          n.holder.Blocks().String(),
		Compute:       computed,
		CacheOffset:   n.holder.Offset(req.Request),
		Simulated:     n.next.Simulated(),
		Received:      received,
		ReceivedBytes: arrived,
	})

	return out, nil
}

// lastRows keeps each row's last real position of a (batch, length, width)
// activation, where a row's real length is its query length; anything it
// cannot read as that shape it returns whole, which costs bytes and nothing
// else.
func lastRows(dtype string, shape []int, payload []byte, queryLens []int32) ([]int, []byte) {
	width, known := wire.ItemSize(dtype)
	if !known || len(shape) != 3 || shape[1] <= 1 || len(queryLens) != shape[0] {
		return shape, payload
	}
	rows, length, row := shape[0], shape[1], shape[2]*width
	if want, ok := wire.PayloadSize(shape, width); !ok || want != len(payload) {
		return shape, payload
	}
	out := make([]byte, 0, rows*row)
	for b := range rows {
		last := int(queryLens[b]) - 1
		if last < 0 || last >= length {
			return shape, payload
		}
		at := (b*length + last) * row
		out = append(out, payload[at:at+row]...)
	}
	return []int{rows, 1, shape[2]}, out
}

// RingReturn is the head's end of the circuit: the listener the last node
// delivers to.
//
// The head blocks on Await while a frame is going round. Requests are processed
// one at a time, so a frame arriving with an unexpected sequence number means
// the ring has lost its place — which would otherwise surface as quietly wrong
// output rather than as an error.
type RingReturn struct {
	ln net.Listener

	mu      sync.Mutex
	waiting map[uint64]chan Returned
}

type Returned struct {
	Req     wire.Request
	Payload []byte
	Err     error

	// Received is how long the frame took to arrive back, first byte to
	// last: the return link's share, as a node's report is its incoming one.
	Received time.Duration
}

// ListenReturn opens the head's return listener.
//
// This is the same accept every other node does; the head's predecessor is
// simply the tail, and the frame arriving has been all the way round.
func ListenReturn(t Transport) (*RingReturn, error) {
	ln, err := t.Listen()
	if err != nil {
		return nil, fmt.Errorf("agent: listen for ring returns: %w", err)
	}
	return &RingReturn{ln: ln, waiting: map[uint64]chan Returned{}}, nil
}

// Addr is the address the last node delivers to.
func (r *RingReturn) Addr() string { return r.ln.Addr().String() }

// Close stops accepting returns.
func (r *RingReturn) Close() error { return r.ln.Close() }

// Serve accepts the tail's connection and dispatches frames to whoever is
// waiting for them.
func (r *RingReturn) Serve() error {
	for {
		conn, err := r.ln.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}
		go r.handle(conn)
	}
}

func (r *RingReturn) handle(conn net.Conn) {
	defer conn.Close()

	if tcp, ok := conn.(*net.TCPConn); ok {
		_ = tcp.SetNoDelay(true)
	}

	slog.Debug("ring: return connection accepted", "remote", conn.RemoteAddr())
	for {
		var req wire.Request
		payload, received, err := wire.ReadFrameTimed(conn, &req)
		if err != nil {
			slog.Debug("ring: return connection closed", "error", err)
			return
		}
		slog.Debug("ring: frame Returned",
			"seq", req.Seq, "phase", req.Phase, "bytes", len(payload))

		r.mu.Lock()
		ch, ok := r.waiting[req.Seq]
		delete(r.waiting, req.Seq)
		r.mu.Unlock()

		if !ok {
			slog.Warn("ring: a frame came back that nothing was waiting for", "seq", req.Seq)
			continue
		}
		ch <- Returned{Req: req, Payload: payload, Received: received}
	}
}

// Expect registers interest in a circuit before it is dispatched, so a fast
// ring cannot deliver before the head is listening for it.
func (r *RingReturn) Expect(seq uint64) <-chan Returned {
	ch := make(chan Returned, 1)
	r.mu.Lock()
	r.waiting[seq] = ch
	r.mu.Unlock()
	return ch
}

// Forget drops a registration whose circuit failed or timed out.
func (r *RingReturn) Forget(seq uint64) {
	r.mu.Lock()
	delete(r.waiting, seq)
	r.mu.Unlock()
}

// Serve wires a node into the ring around whatever holds its blocks.
//
// This is the whole of ring participation and none of the inference: it
// listens, dials its successor, and forwards frames. What applies the blocks
// arrives as an argument, so a node backed by an engine and a node backed by
// nothing take exactly the same path through this code — which is what makes
// ring behaviour measurable without an accelerator per node.
func Serve(spec NodeSpec, t Transport, dialTimeout time.Duration, holder Holder) (*RingNode, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if holder == nil {
		return nil, fmt.Errorf("ring: a node needs something to hold its blocks")
	}

	ln, err := t.Listen()
	if err != nil {
		return nil, err
	}

	// Listen before dialling: the predecessor may already be waiting, and a
	// ring where everyone dials first and listens second cannot close.
	next, err := DialLink(t, "next", spec.Next, dialTimeout)
	if err != nil {
		ln.Close()
		return nil, err
	}
	next.Simulate(spec.SimulatedLatency)

	slog.Info("ring node ready",
		"blocks", spec.Blocks, "role", spec.Assignment().Role,
		"listen", ln.Addr(), "next", spec.Next, "simulated", spec.SimulatedLatency)

	return &RingNode{holder: holder, next: next, ln: ln, tail: spec.Assignment().Role.IsTail()}, nil
}

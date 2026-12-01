package ring

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"sync"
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

	mu   sync.Mutex
	conn net.Conn

	// simulated is delay injected before sending, standing in for a link this
	// deployment does not physically have. It is reported separately from
	// anything measured, so a demonstration can never be mistaken for a
	// result.
	simulated time.Duration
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
	return &Link{Name: name, Address: peer, conn: conn}, nil
}

// Simulate sets an artificial one-way delay on this link.
func (l *Link) Simulate(d time.Duration) { l.simulated = d }

// Simulated reports the injected delay.
func (l *Link) Simulated() time.Duration { return l.simulated }

// Send forwards a frame. The injected delay, if any, is applied here so it sits
// on the wire rather than inside a node's reported compute.
func (l *Link) Send(req wire.Request, payload []byte) error {
	if l.simulated > 0 {
		time.Sleep(l.simulated)
	}

	l.mu.Lock()
	defer l.mu.Unlock()

	if l.conn == nil {
		return fmt.Errorf("agent: link to %s is closed", l.Name)
	}
	if err := wire.WriteFrame(l.conn, req, payload); err != nil {
		return fmt.Errorf("agent: send to %s: %w", l.Name, err)
	}
	slog.Debug("ring: frame sent",
		"to", l.Name, "seq", req.Seq, "phase", req.Phase, "bytes", len(payload))
	return nil
}

// Close releases the connection.
func (l *Link) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.conn == nil {
		return nil
	}
	err := l.conn.Close()
	l.conn = nil
	return err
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
}

// Addr is the address this node accepts on.
func (n *RingNode) Addr() string { return n.ln.Addr().String() }

// Close stops the node.
func (n *RingNode) Close() error {
	err := n.ln.Close()
	if n.next != nil {
		_ = n.next.Close()
	}
	return err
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
		go n.handle(conn)
	}
}

func (n *RingNode) handle(conn net.Conn) {
	defer conn.Close()

	if tcp, ok := conn.(*net.TCPConn); ok {
		_ = tcp.SetNoDelay(true)
	}

	for {
		var req wire.Request
		payload, err := wire.ReadFrame(conn, &req)
		if err != nil {
			if !errors.Is(err, io.EOF) {
				slog.Debug("ring node connection closed", "blocks", n.holder.Blocks(), "error", err)
			}
			return
		}
		slog.Debug("ring: frame received",
			"blocks", n.holder.Blocks(), "seq", req.Seq, "phase", req.Phase, "bytes", len(payload))

		out, err := n.step(&req, payload)
		if err != nil {
			// There is no reply path in a ring, so a failure has to travel
			// forward like everything else. The head is the only node that can
			// surface it to a caller.
			slog.Error("ring node failed", "blocks", n.holder.Blocks(), "error", err)
			req.Reports = append(req.Reports, wire.StageReport{
				Node: n.holder.Blocks().String(), CacheOffset: -1,
			})
			out = nil
		}

		if err := n.next.Send(req, out); err != nil {
			slog.Error("ring node could not forward", "blocks", n.holder.Blocks(), "error", err)
			return
		}
	}
}

// step runs this node's part and appends its report to the frame.
func (n *RingNode) step(req *wire.Request, payload []byte) ([]byte, error) {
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

	started := time.Now()
	outDType, outShape, out, err := n.holder.Forward(
		req.Request, req.DType, req.Shape, payload, req.SeqOffsets, req.SeqQueryLens)
	if err != nil {
		return nil, err
	}

	req.DType = outDType
	req.Shape = outShape
	req.Reports = append(req.Reports, wire.StageReport{
		Node:        n.holder.Blocks().String(),
		Compute:     time.Since(started),
		CacheOffset: n.holder.Offset(req.Request),
		Simulated:   n.next.Simulated(),
	})

	return out, nil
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
		payload, err := wire.ReadFrame(conn, &req)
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
		ch <- Returned{Req: req, Payload: payload}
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

	return &RingNode{holder: holder, next: next, ln: ln}, nil
}

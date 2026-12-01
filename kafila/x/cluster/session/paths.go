package session

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"sync"
	"time"

	"github.com/kafila-research/protocol/direct"
)

// StreamPunch carries the candidate exchange that arranges a direct path.
//
// Its own stream, like everything else: a node's predecessor opens one to it
// while the ring is also being wired, and paired on the peer alone the two would
// be answered interchangeably.
const StreamPunch = "punch"

// transport is the shape both a relayed path and a direct one already have. It
// is what the ring consumes, and is declared here rather than imported so that
// this package does not depend on the agent it is composed into.
type transport interface {
	Listen() (net.Listener, error)
	Dial(peer string, timeout time.Duration) (net.Conn, error)
}

// Paths is the node's view of how to reach each neighbour.
//
// A ring node has one predecessor and one successor, and the two edges are
// decided separately: traversal can succeed on one and fail on the other, so a
// node may accept over the relay and dial directly, or the reverse. It therefore
// accepts on *both* paths at once — it cannot know which its predecessor chose —
// and dials over whichever it managed to establish for that peer.
//
// The ring sees one net.Listener and one Dial and cannot tell the difference,
// which is the property that lets path selection be a decision rather than a
// rewrite.
type Paths struct {
	relay  transport
	direct transport

	// relayedQUIC is QUIC carried through the rendezvous's datagram relay:
	// still relayed, but without TCP's restarted window, which cost a ring
	// frame larger than one token a round trip on every relayed leg. nil
	// where the rendezvous relays no datagrams.
	relayedQUIC transport

	mu             sync.Mutex
	viaDirect      map[string]bool
	viaRelayedQUIC map[string]bool

	accepted  chan accepted
	closed    chan struct{}
	once      sync.Once
	listeners []net.Listener
}

type accepted struct {
	conn net.Conn
	err  error
	from string // "direct", "relayed-quic" or "relay", for the log only
}

// NewPaths composes the two. direct may be nil, in which case everything is
// relayed and the session behaves exactly as it did before traversal existed.
func NewPaths(relay transport, dir transport) *Paths {
	return &Paths{
		relay:          relay,
		direct:         dir,
		viaDirect:      map[string]bool{},
		viaRelayedQUIC: map[string]bool{},
		accepted:       make(chan accepted),
		closed:         make(chan struct{}),
	}
}

// UseRelayedQUIC adds QUIC through the rendezvous's datagram relay as a path,
// accepted on alongside the others and dialled for a peer PreferRelayedQUIC
// names. Called before Listen.
func (p *Paths) UseRelayedQUIC(t transport) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.relayedQUIC = t
}

// PreferRelayedQUIC records that this peer is reachable by QUIC through the
// relay, for when it is not reachable directly.
func (p *Paths) PreferRelayedQUIC(peer string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.viaRelayedQUIC[peer] = true
}

// Prefer records that this peer is reachable directly.
func (p *Paths) Prefer(peer string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.viaDirect[peer] = true
}

// Listen accepts on every path this node has, as one listener.
func (p *Paths) Listen() (net.Listener, error) {
	relayLn, err := p.relay.Listen()
	if err != nil {
		return nil, err
	}
	p.hold(relayLn)
	go p.pump(relayLn, "relay")

	p.mu.Lock()
	relayedQUIC := p.relayedQUIC
	p.mu.Unlock()
	if relayedQUIC != nil {
		ln, err := relayedQUIC.Listen()
		if err != nil {
			slog.Warn("session: cannot accept QUIC through the relay; relaying inbound edges over TCP", "error", err)
		} else {
			p.hold(ln)
			go p.pump(ln, "relayed-quic")
		}
	}

	if p.direct != nil {
		directLn, err := p.direct.Listen()
		if err != nil {
			// Not fatal. A node that cannot accept directly can still be
			// reached over the relay, which is the whole point of having both.
			slog.Warn("session: cannot accept direct paths; relaying inbound edges", "error", err)
		} else {
			p.hold(directLn)
			go p.pump(directLn, "direct")
		}
	}
	return &mergedListener{p: p, addr: relayLn.Addr()}, nil
}

func (p *Paths) pump(ln net.Listener, from string) {
	for {
		c, err := ln.Accept()
		if err != nil {
			select {
			case <-p.closed:
			default:
				// One path failing must not close the other: report it and stop
				// pumping this one.
				if !errors.Is(err, net.ErrClosed) {
					slog.Debug("session: a path stopped accepting", "path", from, "error", err)
				}
			}
			return
		}
		slog.Debug("session: inbound edge", "path", from, "remote", c.RemoteAddr())
		select {
		case p.accepted <- accepted{conn: c, from: from}:
		case <-p.closed:
			c.Close()
			return
		}
	}
}

// Dial reaches a peer over the best path established for it.
//
// A direct path that fails here falls back rather than failing the edge. It was
// working when traversal confirmed it, so a failure now is a path that has gone
// away — a NAT dropping an idle mapping, a machine changing network — and the
// relay is the answer to exactly that.
func (p *Paths) Dial(peer string, timeout time.Duration) (net.Conn, error) {
	p.mu.Lock()
	preferred := p.viaDirect[peer]
	relayedQUIC := p.viaRelayedQUIC[peer] && p.relayedQUIC != nil
	p.mu.Unlock()

	if preferred && p.direct != nil {
		conn, err := p.direct.Dial(peer, timeout)
		if err == nil {
			slog.Info("edge established", "peer", peer, "path", "direct", "remote", conn.RemoteAddr())
			return conn, nil
		}
		slog.Warn("the direct path to a peer stopped working; relaying instead",
			"peer", peer, "error", err)
		p.mu.Lock()
		delete(p.viaDirect, peer)
		p.mu.Unlock()
	}

	// Still relayed, but as QUIC: the same relay without TCP's restarted
	// window. One that fails falls back to the TCP relay for the same reason
	// a direct path does.
	if relayedQUIC {
		conn, err := p.relayedQUIC.Dial(peer, timeout)
		if err == nil {
			slog.Info("edge established", "peer", peer, "path", "relayed-quic")
			return conn, nil
		}
		slog.Warn("QUIC through the relay stopped working for a peer; relaying over TCP instead",
			"peer", peer, "error", err)
		p.mu.Lock()
		delete(p.viaRelayedQUIC, peer)
		p.mu.Unlock()
	}

	conn, err := p.relay.Dial(peer, timeout)
	if err != nil {
		return nil, err
	}
	slog.Info("edge established", "peer", peer, "path", "relay")
	return conn, nil
}

// hold keeps a listener to close with the paths.
func (p *Paths) hold(ln net.Listener) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.listeners = append(p.listeners, ln)
}

// Close stops accepting, on every path.
//
// The listeners underneath are closed too, not only abandoned. A relayed
// listener left open keeps accepts parked at the rendezvous under the ring's
// stream name, and the next ring this machine forms listens under the same
// name: a dial meant for it could be paired with one of the old accepts and
// arrive nowhere.
func (p *Paths) Close() error {
	p.once.Do(func() {
		close(p.closed)
		p.mu.Lock()
		listeners := p.listeners
		p.listeners = nil
		p.mu.Unlock()
		for _, ln := range listeners {
			ln.Close()
		}
	})
	return nil
}

type mergedListener struct {
	p    *Paths
	addr net.Addr
}

func (l *mergedListener) Accept() (net.Conn, error) {
	select {
	case a := <-l.p.accepted:
		return a.conn, a.err
	case <-l.p.closed:
		return nil, net.ErrClosed
	}
}

func (l *mergedListener) Close() error   { return l.p.Close() }
func (l *mergedListener) Addr() net.Addr { return l.addr }

// Traverse attempts a direct path to both of this node's neighbours.
//
// Both edges are attempted at once, and each is arranged over a relayed stream
// to that neighbour: the node opens one to its successor and accepts one from
// its predecessor. Nothing here is fatal — an edge with no direct path is
// relayed, which §10 ranks as the ordinary second choice rather than a failure.
//
// The outcome per edge is returned so it can be recorded against what the
// reachability classification predicted. That comparison is the point: the rate
// at which the prediction is wrong about real equipment is not known.
func Traverse(
	ctx context.Context,
	rv *Relay,
	e *direct.Endpoint,
	p *Paths,
	mine direct.Candidate,
	next, prev string,
	window time.Duration,
) []EdgeOutcome {
	var (
		wg  sync.WaitGroup
		mu  sync.Mutex
		out []EdgeOutcome
	)

	// dials says this end will dial peer when the ring forms, and so is the end
	// that holds the punched path open until then (see direct.Endpoint.Connect).
	attempt := func(peer string, open func() (net.Conn, error), dials bool) {
		defer wg.Done()
		if peer == "" {
			return
		}
		started := time.Now()
		res := EdgeOutcome{Peer: peer}

		coord, err := open()
		if err != nil {
			res.Error = fmt.Sprintf("no coordination stream: %v", err)
			mu.Lock()
			out = append(out, res)
			mu.Unlock()
			return
		}
		defer coord.Close()

		found, err := direct.Traverse(ctx, coord, e, mine, window)
		if err == nil {
			e.Learn(peer, found)
			if dials {
				if cerr := e.Connect(peer, holdTimeout); cerr != nil {
					err = fmt.Errorf("punched, but no connection over the path: %w", cerr)
				}
			}
		}
		res.Took = time.Since(started)
		switch {
		case err == nil:
			res.Direct = true
			res.Addr = found.Addr
			p.Prefer(peer)
		case errors.Is(err, direct.ErrNoPath):
			res.Error = "no direct path; relaying"
		default:
			res.Error = err.Error()
		}
		mu.Lock()
		out = append(out, res)
		mu.Unlock()
	}

	// Dialling the coordination stream, bounded by the same window as everything
	// else. Which of the two roles a node takes is decided by comparing peer
	// ids, so it is not knowable in advance which of these two paths a given run
	// will exercise -- and an unbounded wait on either of them stalls the
	// session just as thoroughly.
	initiate := func(peer string) func() (net.Conn, error) {
		return func() (net.Conn, error) {
			timeout := 60 * time.Second
			if deadline, ok := ctx.Deadline(); ok {
				if left := time.Until(deadline); left < timeout {
					timeout = left
				}
			}
			return rv.Dial(peer, StreamPunch, timeout)
		}
	}
	// Waiting for a peer to open the coordination stream, bounded by the same
	// window everything else here is bounded by.
	//
	// The accept has no deadline of its own, so without this a peer that never
	// punches -- one that crashed after joining, or is not attempting traversal
	// at all -- leaves the responder waiting for as long as the process lives.
	// Closing the listener is what unblocks it: the accept then fails, and the
	// edge falls back to the relay, which is the answer to a peer that cannot
	// be reached directly.
	respond := func() (net.Conn, error) {
		ln := rv.Listen(StreamPunch)
		defer ln.Close()

		done := make(chan struct{})
		defer close(done)
		go func() {
			select {
			case <-ctx.Done():
				ln.Close()
			case <-done:
			}
		}()

		conn, err := ln.Accept()
		if err != nil && ctx.Err() != nil {
			return nil, fmt.Errorf("session: the peer did not open a punch stream within the window")
		}
		return conn, err
	}

	// In a two-member ring both edges run between the same pair, and one direct
	// path serves both directions. Attempting it twice would have each node
	// punching to itself-via-the-other twice over, and the two attempts would
	// compete for the same arriving packets. One attempt, with the role decided
	// by comparing peer ids so that exactly one end initiates and the other
	// waits.
	if next != "" && next == prev {
		wg.Add(1)
		// Both ends dial the other, so both hold the path.
		if rv.PeerID() < next {
			go attempt(next, initiate(next), true)
		} else {
			go attempt(next, respond, true)
		}
		wg.Wait()
		return out
	}

	wg.Add(2)
	// To the successor, as the initiator.
	go attempt(next, initiate(next), true)
	// From the predecessor, as the responder. One listener, because a ring node
	// has exactly one predecessor.
	go attempt(prev, respond, false)
	wg.Wait()
	return out
}

// holdTimeout bounds connecting over a path just punched. The path answered
// punches a moment ago, so a handshake that takes longer than this is a path
// that carries punches and not traffic.
const holdTimeout = 10 * time.Second

// EdgeOutcome is what happened when one edge tried to go direct.
type EdgeOutcome struct {
	Peer   string        `json:"peer"`
	Direct bool          `json:"direct"`
	Addr   string        `json:"addr,omitempty"`
	Took   time.Duration `json:"took"`
	Error  string        `json:"error,omitempty"`

	// RelayedQUIC is an edge left relayed that carries QUIC through the
	// rendezvous's datagram relay rather than TCP.
	RelayedQUIC bool `json:"relayed_quic,omitempty"`
}

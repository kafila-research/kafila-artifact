package session

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net"
	"sync"
	"time"

	"github.com/kafila-research/protocol/direct"
)

// Measuring every pair before planning.
//
// The ring order and the network term of the throughput model both need what
// each edge costs. Predicting it from each member's round trip to the
// rendezvous was wrong by a factor of three on relayed rings and right on
// direct ones only because two errors cancelled (one-way against round trip,
// and |a-b| as a stand-in for a path nobody had timed). A session of a few
// machines can simply measure: every member punches every other at once,
// times the path it got, and the host plans once from the measurements.
//
// It costs about one punch of wall time at any session size, since each member
// punches all its peers at once; only the number of small messages grows, with
// the square of the membership. A pair that fails to coordinate is predicted
// instead (linkcost.go), from reachability classes and round trips to the
// rendezvous, which is also what --probe-pairs off does for every pair.
//
// The paths punched here are the ones the ring later uses. Both ends connect
// over a punched path at once, so QUIC's keepalives hold it open through the
// minutes of fetching that come before the ring dials, and a ring edge whose
// pair was probed is not traversed again (Probed).

// echoSamples is how many round trips time a path. The least is kept, since
// everything that perturbs a round trip lengthens it and nothing shortens it.
const echoSamples = 7

// Link is what one pair of members measured between them before planning.
//
// BytesPerSec is what the path carried in one bulk echo (bulkEchoBytes each
// way), zero where it was not measured. Latency alone priced a path that
// carried 16 KiB in 0.7 s and 80 KiB in 2 s the same as one that carried both
// in 0.7 s, and a ring that verifies drafts sends several positions at once
// on every edge (linkcost.go, LinkCostAt).
type Link struct {
	Direct      bool    `json:"direct"`
	OneWayMs    float64 `json:"one_way_ms"`
	BytesPerSec float64 `json:"bytes_per_s,omitempty"`
}

// ProbeOffer is the host's request to a member: these are the others, probe
// them.
type ProbeOffer struct {
	Members []Member `json:"members"`
}

// ProbeReport is a member's answer: what happened to each of its pairs.
type ProbeReport struct {
	From  string        `json:"from"`
	Pairs []PairOutcome `json:"pairs"`
}

// PairOutcome is one pair as one of its two members saw it. Only the member
// with the lower peer id times the path (Timed), so that each pair is timed
// once and the two ends do not compete for the same round trips.
type PairOutcome struct {
	Peer string `json:"peer"`

	// Answered says the pair coordinated: a stream between them carried
	// candidates, or a decline from an end with nothing to punch from. Both
	// ends of a pair see the same, so both reuse the outcome or both
	// traverse the edge again when the ring forms; a pair that never
	// coordinated was not probed, whatever else it records.
	Answered bool `json:"answered,omitempty"`

	Direct   bool          `json:"direct"`
	Addr     string        `json:"addr,omitempty"`
	Took     time.Duration `json:"took"`
	Timed    bool          `json:"timed,omitempty"`
	OneWayMs float64       `json:"one_way_ms,omitempty"`
	// BytesPerSec is the path's throughput in one bulk echo, zero where it
	// was not measured (Link.BytesPerSec).
	BytesPerSec float64 `json:"bytes_per_s,omitempty"`
	Error       string  `json:"error,omitempty"`
}

// Edge is the outcome as the ring records an edge.
func (o PairOutcome) Edge() EdgeOutcome {
	return EdgeOutcome{Peer: o.Peer, Direct: o.Direct, Addr: o.Addr, Took: o.Took, Error: o.Error}
}

// Probes is a node's probing, kept until the plan arrives: the outcome per
// peer, for the ring to reuse (Probed), and the echo servers, which must keep
// answering until every other member has finished timing its paths.
type Probes struct {
	mu       sync.Mutex
	outcomes map[string]PairOutcome
	stop     []func()
	once     sync.Once
}

// Probed is what probing found for peer, if this node probed it.
func (p *Probes) Probed(peer string) (PairOutcome, bool) {
	if p == nil {
		return PairOutcome{}, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	o, ok := p.outcomes[peer]
	return o, ok
}

// Outcomes is every pair this node probed.
func (p *Probes) Outcomes() []PairOutcome {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]PairOutcome, 0, len(p.outcomes))
	for _, o := range p.outcomes {
		out = append(out, o)
	}
	return out
}

// Stop closes the echo servers. The direct paths stay connected.
func (p *Probes) Stop() {
	if p == nil {
		return
	}
	p.once.Do(func() {
		for _, s := range p.stop {
			s()
		}
	})
}

// ProbePairs punches a path to every peer at once and times it.
//
// d is the direct endpoint, or nil where this node has none or was asked to
// relay everything; every pair is then relayed, and timed over the relay.
// Roles are decided by peer id, as Traverse decides them: the lower id opens
// the coordination stream and times the path, the higher accepts.
//
// It returns once every pair has an outcome or ctx is done. The echo servers
// keep running until Stop.
//
// extra, where not nil, is emulated one-way delay to add to each peer's path
// (Sites): a session spread over one machine times paths of no length, and
// the planner would see no geography to plan around.
func ProbePairs(ctx context.Context, rv *Relay, d *Direct, mine direct.Candidate, peers []Member, window time.Duration, extra func(peer Member) time.Duration) *Probes {
	self := rv.PeerID()
	p := &Probes{outcomes: map[string]PairOutcome{}}

	byPeer := map[string]Member{}
	var others []Member
	for _, m := range peers {
		if m.PeerID == "" || m.PeerID == self {
			continue
		}
		rv.Learn(m.PeerID, m.Capability.Identity)
		others = append(others, m)
		byPeer[m.PeerID] = m
	}

	// Echo servers first, so a peer that finishes punching before this node
	// does still finds something to time against.
	relayEcho := rv.Listen(StreamEcho)
	p.stop = append(p.stop, func() { relayEcho.Close() })
	go serveEcho(relayEcho)
	if d != nil {
		// Its own listener, not the ring's: a ring stream that arrives while
		// this machine is still probing waits for the ring (Direct.ListenEcho).
		directEcho := d.ListenEcho()
		p.stop = append(p.stop, func() { directEcho.Close() })
		go serveEcho(directEcho)
	}

	record := func(o PairOutcome) {
		p.mu.Lock()
		p.outcomes[o.Peer] = o
		p.mu.Unlock()
	}

	var wg sync.WaitGroup
	attempt := func(peer string, coord net.Conn, began time.Time) {
		defer wg.Done()
		o := PairOutcome{Peer: peer, Answered: coord != nil}
		if d != nil && coord != nil {
			e := d.Endpoint()
			found, err := direct.Traverse(ctx, coord, e, mine, window)
			if err == nil {
				e.Learn(peer, found)
				// Both ends connect, as a two-member ring's do, so each holds
				// the path open whichever of them later dials it.
				if cerr := connectWithin(e, peer, holdTimeout); cerr != nil {
					err = fmt.Errorf("punched, but no connection over the path: %w", cerr)
				}
			}
			switch {
			case err == nil:
				o.Direct, o.Addr = true, found.Addr
			case errors.Is(err, direct.ErrNoPath):
				o.Error = "no direct path; relaying"
			default:
				o.Error = err.Error()
			}
		}
		if d == nil && coord != nil {
			// No endpoint to punch from, said at once: the peer would
			// otherwise wait out its whole window for candidates that are
			// never coming.
			decline(ctx, coord)
			o.Error = "no direct endpoint here; relaying"
		}
		if coord != nil {
			coord.Close()
		}
		o.Took = time.Since(began)
		if self < peer {
			o.OneWayMs, o.BytesPerSec, o.Timed = timePath(ctx, rv, d, peer, o.Direct)
			if o.Timed && extra != nil {
				o.OneWayMs += float64(extra(byPeer[peer])) / float64(time.Millisecond)
			}
		}
		record(o)
	}

	var accepting []string
	for _, m := range others {
		peer := m.PeerID
		if self < peer {
			wg.Add(1)
			go func() {
				began := time.Now()
				coord, err := rv.Dial(peer, StreamPunch, boundedBy(ctx, window+10*time.Second))
				if err != nil {
					slog.Info("probe: no coordination stream; the pair relays", "peer", peer, "error", err)
					coord = nil
				}
				attempt(peer, coord, began)
			}()
		} else {
			accepting = append(accepting, peer)
		}
	}

	// One listener for every peer that initiates to this node, each told
	// apart by the key it proved.
	if len(accepting) > 0 {
		waiting := map[string]bool{}
		for _, peer := range accepting {
			waiting[peer] = true
		}
		wg.Add(len(accepting))
		ln := rv.Listen(StreamPunch)
		stopAccepting := context.AfterFunc(ctx, func() { ln.Close() })
		began := time.Now()
		go func() {
			defer ln.Close()
			defer stopAccepting()
			for len(waiting) > 0 {
				conn, err := ln.Accept()
				if err != nil {
					break
				}
				peer, ok := rv.peerOf(conn)
				if !ok || !waiting[peer] {
					conn.Close()
					continue
				}
				delete(waiting, peer)
				go attempt(peer, conn, began)
			}
			// Whoever never opened a stream relays, and is timed over the
			// relay like any other relayed pair.
			for peer := range waiting {
				go attempt(peer, nil, began)
			}
		}()
	}

	wg.Wait()
	return p
}

// connectWithin connects over a path just punched, trying again until within:
// the two ends finish punching a moment apart, and an end refuses a key it has
// not learned yet, so the first end to finish is turned away by the second
// until the second has learned it (tls: bad certificate).
func connectWithin(e *direct.Endpoint, peer string, within time.Duration) error {
	deadline := time.Now().Add(within)
	for {
		err := e.Connect(peer, min(3*time.Second, time.Until(deadline)))
		if err == nil || time.Until(deadline) < 500*time.Millisecond {
			return err
		}
		time.Sleep(200 * time.Millisecond)
	}
}

// decline answers a candidate exchange with no candidate, so that the peer's
// traversal ends at once ("the peer offered no key") rather than at the end of
// its window, and reads the peer's offer so its write completes.
func decline(ctx context.Context, coord net.Conn) {
	_ = coord.SetDeadline(time.Now().Add(boundedBy(ctx, 5*time.Second)))
	sent := make(chan struct{})
	go func() {
		_ = json.NewEncoder(coord).Encode(direct.Candidate{})
		close(sent)
	}()
	var theirs direct.Candidate
	_ = json.NewDecoder(coord).Decode(&theirs)
	<-sent
}

// timePath times the path to peer, direct or relayed, and returns its one-way
// latency in milliseconds: half the least of several round trips.
func timePath(ctx context.Context, rv *Relay, d *Direct, peer string, isDirect bool) (oneWayMs, bytesPerSec float64, ok bool) {
	timeout := boundedBy(ctx, 15*time.Second)
	var (
		conn net.Conn
		err  error
	)
	if isDirect && d != nil {
		conn, err = d.Dial(peer, timeout)
	} else {
		conn, err = rv.Dial(peer, StreamEcho, timeout)
	}
	if err != nil {
		slog.Info("probe: could not time a path", "peer", peer, "direct", isDirect, "error", err)
		return 0, 0, false
	}
	defer conn.Close()
	rtt, err := leastRoundTrip(conn, echoSamples, timeout)
	if err != nil {
		slog.Info("probe: timing a path failed", "peer", peer, "direct", isDirect, "error", err)
		return 0, 0, false
	}
	// Throughput is measured on the same path, after the round trips: a path
	// that fails it is still priced by its latency, as before.
	bps, err := bulkThroughput(conn, bulkEchoBytes, rtt, timeout)
	if err != nil {
		slog.Info("probe: measuring a path's throughput failed", "peer", peer, "direct", isDirect, "error", err)
		bps = 0
	}
	return float64(rtt) / float64(time.Millisecond) / 2, bps, true
}

// bulkEchoBytes is how much one throughput measurement sends each way: about
// what a verify round of a 70B model sends per edge (8 positions of an 8192-wide
// hidden state in 16 bits), large enough that a path limited by throughput
// rather than latency shows it, and small enough to cost a fraction of a second
// on any path a ring would want.
const bulkEchoBytes = 128 << 10

// bulkThroughput sends n bytes along conn and reads them back from the echo at
// the other end, and returns the path's throughput in bytes a second, one way:
// the 2n bytes moved, over the time beyond one round trip (rtt), which the
// first byte's crossing and return cost however wide the path is.
func bulkThroughput(conn net.Conn, n int, rtt, timeout time.Duration) (float64, error) {
	_ = conn.SetDeadline(time.Now().Add(timeout))
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(i)
	}
	began := time.Now()
	werr := make(chan error, 1)
	go func() {
		_, err := conn.Write(out)
		werr <- err
	}()
	in := make([]byte, n)
	if _, err := io.ReadFull(conn, in); err != nil {
		return 0, err
	}
	if err := <-werr; err != nil {
		return 0, err
	}
	took := time.Since(began) - rtt
	if took <= 0 {
		// Faster than the clock can tell from a round trip: the path is not
		// what limits a ring, and is reported as unmeasured rather than
		// infinite.
		return 0, nil
	}
	return 2 * float64(n) / took.Seconds(), nil
}

// leastRoundTrip is the least of n timed echoes on conn.
func leastRoundTrip(conn net.Conn, n int, timeout time.Duration) (time.Duration, error) {
	_ = conn.SetDeadline(time.Now().Add(timeout))
	best := time.Duration(math.MaxInt64)
	out, in := make([]byte, 8), make([]byte, 8)
	for i := range n {
		binary.BigEndian.PutUint64(out, uint64(i))
		began := time.Now()
		if _, err := conn.Write(out); err != nil {
			return 0, err
		}
		if _, err := io.ReadFull(conn, in); err != nil {
			return 0, err
		}
		if took := time.Since(began); took < best {
			best = took
		}
		if binary.BigEndian.Uint64(in) != uint64(i) {
			return 0, fmt.Errorf("session: echo returned %d for %d", binary.BigEndian.Uint64(in), i)
		}
	}
	return best, nil
}

// serveEcho writes back what each connection sends, until the listener closes.
func serveEcho(ln net.Listener) {
	for {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		go func() {
			defer conn.Close()
			_, _ = io.Copy(conn, conn)
		}()
	}
}

// boundedBy is limit, or what is left of ctx if that is less.
func boundedBy(ctx context.Context, limit time.Duration) time.Duration {
	if deadline, ok := ctx.Deadline(); ok {
		if left := time.Until(deadline); left < limit {
			return max(left, time.Second)
		}
	}
	return limit
}

// peerOf names the member a relayed stream came from, by the key it proved.
func (r *Relay) peerOf(conn net.Conn) (string, bool) {
	tc, ok := conn.(*tls.Conn)
	if !ok {
		return "", false
	}
	certs := tc.ConnectionState().PeerCertificates
	raw := make([][]byte, len(certs))
	for i, c := range certs {
		raw[i] = c.Raw
	}
	fp, err := presented(raw)
	if err != nil {
		return "", false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for peer, known := range r.keys {
		if known == fp {
			return peer, true
		}
	}
	return "", false
}

// ProbeSession has every member probe every other, the host included, and
// returns what was measured per pair, keyed both ways by peer id.
//
// local probes the host's own pairs; it is handed the members, as each member
// is in its offer. A member that does not answer within timeout leaves its
// pairs unmeasured, and the planner predicts them.
func ProbeSession(rv *Relay, members []Member, local func([]Member) *Probes, timeout time.Duration) (map[string]map[string]Link, *Probes) {
	self := rv.PeerID()
	var (
		mu      sync.Mutex
		reports []ProbeReport
		mine    *Probes
		wg      sync.WaitGroup
	)
	// The host has heard each member's key in its capability, but learns it
	// for streams only from the plan, which does not exist yet.
	for _, m := range members {
		rv.Learn(m.PeerID, m.Capability.Identity)
	}
	for _, m := range members {
		if m.PeerID == "" || m.PeerID == self {
			continue
		}
		wg.Add(1)
		go func(peer string) {
			defer wg.Done()
			r, err := requestProbe(rv, peer, members, timeout)
			if err != nil {
				slog.Warn("probe: a member did not report; its pairs will be predicted", "peer", peer, "error", err)
				return
			}
			mu.Lock()
			reports = append(reports, r)
			mu.Unlock()
		}(m.PeerID)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		p := local(members)
		mu.Lock()
		mine = p
		reports = append(reports, ProbeReport{From: self, Pairs: p.Outcomes()})
		mu.Unlock()
	}()
	wg.Wait()
	return linksFrom(reports), mine
}

func requestProbe(rv *Relay, peer string, members []Member, timeout time.Duration) (ProbeReport, error) {
	conn, err := rv.Dial(peer, StreamProbe, timeout)
	if err != nil {
		return ProbeReport{}, err
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(timeout))
	if err := json.NewEncoder(conn).Encode(ProbeOffer{Members: members}); err != nil {
		return ProbeReport{}, err
	}
	var r ProbeReport
	if err := json.NewDecoder(conn).Decode(&r); err != nil {
		return ProbeReport{}, err
	}
	r.From = peer // as proved by the stream, not as claimed
	return r, nil
}

// linksFrom keeps each pair as its timing end measured it.
func linksFrom(reports []ProbeReport) map[string]map[string]Link {
	links := map[string]map[string]Link{}
	set := func(a, b string, l Link) {
		if links[a] == nil {
			links[a] = map[string]Link{}
		}
		links[a][b] = l
	}
	for _, r := range reports {
		for _, o := range r.Pairs {
			if !o.Timed {
				continue
			}
			l := Link{Direct: o.Direct, OneWayMs: o.OneWayMs, BytesPerSec: o.BytesPerSec}
			set(r.From, o.Peer, l)
			set(o.Peer, r.From, l)
		}
	}
	return links
}

// WithLinks is members with what was measured between them attached, for the
// planner to price edges by (LinkCost).
func WithLinks(members []Member, links map[string]map[string]Link) []Member {
	out := make([]Member, len(members))
	copy(out, members)
	for i := range out {
		if l := links[out[i].PeerID]; len(l) > 0 {
			out[i].Links = l
		}
	}
	return out
}

// ServeProbe answers the host's request to probe, once: it learns the other
// members' keys from the offer, runs probe, and reports what it found. It
// returns the probing, whose echo servers the caller stops once the plan has
// arrived, or nil if no request came before ctx ended.
func ServeProbe(ctx context.Context, rv *Relay, probe func([]Member) *Probes) (*Probes, error) {
	ln := rv.Listen(StreamProbe)
	stop := context.AfterFunc(ctx, func() { ln.Close() })
	defer stop()
	defer ln.Close()

	conn, err := ln.Accept()
	if err != nil {
		if ctx.Err() != nil {
			return nil, nil
		}
		return nil, err
	}
	defer conn.Close()

	var offer ProbeOffer
	if err := json.NewDecoder(conn).Decode(&offer); err != nil {
		return nil, fmt.Errorf("session: read the probe request: %w", err)
	}
	p := probe(offer.Members)
	if err := json.NewEncoder(conn).Encode(ProbeReport{From: rv.PeerID(), Pairs: p.Outcomes()}); err != nil {
		return p, fmt.Errorf("session: report the probe: %w", err)
	}
	return p, nil
}

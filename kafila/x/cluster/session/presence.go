package session

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"sync"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
)

// Presence: who is still here while a session forms.
//
// The rendezvous tells a host when a machine joins and never when one leaves,
// and tells a member nothing at all once it has joined. A lobby built from join
// events alone would plan around a laptop that closed its lid ten minutes ago,
// and a member whose host had quit would wait for a plan forever.
//
// So the host calls the roll. Every few seconds it asks each member over a
// stream it keeps open to it; a member that answers is present, and one that
// misses several calls in a row has left. The same calls tell each member that
// its host is still there, and carry what the host wants its members to see of
// the lobby.
//
// The stream is kept rather than opened for each call. Opening one is a round
// trip to the rendezvous to be paired, a TLS handshake over the relay, and
// then the call: several round trips, each 290 ms from Melbourne to
// Frankfurt, against a four-second timeout. Members of a group hosted there
// kept missing calls and coming back, and one late answer left a machine out
// of a plan. On a kept stream a call is one round trip.

const (
	// RollCallInterval is how often a host calls the roll.
	RollCallInterval = 5 * time.Second

	// RollCallTimeout is how long a host waits for one member to answer.
	RollCallTimeout = 4 * time.Second

	// MissesToLeave is how many roll-calls in a row a member misses before it
	// is taken to have left. A departed member is not called again: each call
	// to it holds a connection at the rendezvous until the rendezvous gives up
	// on it, which is minutes.
	MissesToLeave = 3

	// HostSilence is how long a member waits between roll-calls before it
	// takes its host to have gone.
	HostSilence = 20 * time.Second

	// BusyMissesToLeave and BusyHostSilence are the patience for a member
	// that said it is setting up its part (Answer.Busy). Fetching a share
	// of a model, and a head's candidate drafters with it, can fill a
	// machine's link for minutes, and loading can hold the machine itself:
	// its answers, and the host's calls to it, then queue behind the
	// transfer. A head fetching 33 GB at 650 MB/s missed three calls, was
	// taken to have left, and dropped out of a session that was waiting for
	// it. A member that has really gone is still noticed, two minutes later.
	BusyMissesToLeave = 24
	BusyHostSilence   = 2 * time.Minute

	// presenceIdle is how long a member keeps a roll-call stream the host
	// has stopped calling on: longer than any host keeps quiet and is still
	// taken to be there.
	presenceIdle = BusyHostSilence + RollCallInterval
)

// RollCall is a host asking a member whether it is there.
type RollCall struct {
	Seq uint64 `json:"seq"`

	// View is what the host shows its members of the session, which this
	// package carries without reading.
	View json.RawMessage `json:"view,omitempty"`
}

// Answer is a member's reply to a roll-call.
type Answer struct {
	PeerID string `json:"peer"`

	// Status is how the member's own part of the session is doing, which this
	// package carries without reading: once a session serves, a member whose
	// ring node has failed is present and still unable to take part.
	Status string `json:"status,omitempty"`

	// Setup is how far the member has got with its part while the session
	// starts, carried without reading, like Status.
	Setup json.RawMessage `json:"setup,omitempty"`

	// Suggest is the model the member would like the host to choose.
	Suggest string `json:"suggest,omitempty"`

	// Busy is whether the member is setting up its part, fetching or
	// loading, when its silence is given more time (BusyMissesToLeave).
	Busy bool `json:"busy,omitempty"`
}

// Roll is what one roll-call heard: every peer called, with its answer, or
// nil for a peer that did not answer.
type Roll map[string]*Answer

// CallRoll asks each of peers whether it is there, all at once.
func CallRoll(ctx context.Context, rv *Relay, peers []string, call RollCall, timeout time.Duration) Roll {
	roll := make(Roll, len(peers))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, peer := range peers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			a, err := ask(ctx, rv, peer, call, timeout)
			if err != nil {
				a = nil
			}
			mu.Lock()
			roll[peer] = a
			mu.Unlock()
		}()
	}
	wg.Wait()
	return roll
}

// ask calls peer's roll over the stream kept open to it, opening one where
// there is none. A kept stream that fails is closed and, while the call has
// time left, replaced once: it may have been closed at the far end, by a
// member that answers one call per stream or by a network that dropped it,
// which is not the member gone.
func ask(ctx context.Context, rv *Relay, peer string, call RollCall, timeout time.Duration) (*Answer, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	deadline := time.Now().Add(timeout)
	line := rv.lines.of(peer)
	if !line.mu.TryLock() {
		// A call to this peer is already under way on it, from another
		// caller: this one goes on a stream of its own.
		var own presenceLine
		defer own.close()
		return own.ask(ctx, rv, peer, call, deadline)
	}
	defer line.mu.Unlock()
	for {
		kept := line.conn != nil
		a, err := line.ask(ctx, rv, peer, call, deadline)
		if err == nil {
			return a, nil
		}
		line.close()
		if !kept || ctx.Err() != nil || time.Until(deadline) <= 0 {
			return nil, err
		}
	}
}

// presenceLines are a host's kept roll-call streams, one per member.
type presenceLines struct {
	mu    sync.Mutex
	lines map[string]*presenceLine
}

func (p *presenceLines) of(peer string) *presenceLine {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.lines == nil {
		p.lines = map[string]*presenceLine{}
	}
	l := p.lines[peer]
	if l == nil {
		l = &presenceLine{}
		p.lines[peer] = l
	}
	return l
}

// presenceLine is one kept stream. mu is held for a call on it.
type presenceLine struct {
	mu   sync.Mutex
	conn net.Conn
	dec  *json.Decoder
}

// ask makes one call on the line, opening its stream if it has none.
func (l *presenceLine) ask(ctx context.Context, rv *Relay, peer string, call RollCall, deadline time.Time) (*Answer, error) {
	if l.conn == nil {
		conn, err := rv.Dial(peer, StreamPresence, time.Until(deadline))
		if err != nil {
			return nil, err
		}
		l.conn, l.dec = conn, json.NewDecoder(conn)
	}
	conn := l.conn
	stop := context.AfterFunc(ctx, func() { conn.Close() })
	defer stop()

	_ = conn.SetDeadline(deadline)
	if err := json.NewEncoder(conn).Encode(call); err != nil {
		return nil, err
	}
	var a Answer
	if err := l.dec.Decode(&a); err != nil {
		return nil, err
	}
	// Kept, so no deadline is left on it to expire while it waits for the
	// next call.
	_ = conn.SetDeadline(time.Time{})
	if a.PeerID != peer {
		return nil, fmt.Errorf("session: %s answered a roll-call meant for %s", a.PeerID, peer)
	}
	return &a, nil
}

func (l *presenceLine) close() {
	if l.conn != nil {
		l.conn.Close()
		l.conn, l.dec = nil, nil
	}
}

// AnswerRollCalls answers the host's roll-calls until ctx ends, handing each
// to heard, whose return is the answer; its peer is filled in here. It
// returns nil when ctx ends, and an error only if it could not listen at all.
func AnswerRollCalls(ctx context.Context, rv *Relay, heard func(RollCall) Answer) error {
	ln := rv.Listen(StreamPresence)
	stop := context.AfterFunc(ctx, func() { ln.Close() })
	defer stop()
	defer ln.Close()

	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}
		// Every call the host makes on the stream is answered, for as long
		// as it keeps the stream open and this member is answering.
		go func() {
			defer conn.Close()
			stop := context.AfterFunc(ctx, func() { conn.Close() })
			defer stop()
			dec, enc := json.NewDecoder(conn), json.NewEncoder(conn)
			for {
				_ = conn.SetReadDeadline(time.Now().Add(presenceIdle))
				var call RollCall
				if err := dec.Decode(&call); err != nil {
					// A dial the host gave up on can still be paired with one
					// of these accepts, and arrives closed. It is not a
					// roll-call, and neither is a stream the host let go.
					return
				}
				a := heard(call)
				a.PeerID = rv.PeerID()
				_ = conn.SetWriteDeadline(time.Now().Add(RollCallTimeout))
				if err := enc.Encode(a); err != nil {
					return
				}
			}
		}()
	}
}

// Roster is who has joined a forming session, and whether each is still
// there.
//
// It is not safe for concurrent use: one goroutine owns a lobby, and it is the
// one that calls the roll.
type Roster struct {
	members []Rostered
}

// Rostered is one machine that has joined.
type Rostered struct {
	Joined  rendezvous.Event
	Present bool
	Missed  int
	Left    bool

	// Answered is whether it has answered any roll-call, which is when a
	// machine that has joined is ready.
	Answered bool

	// Status is what it said of itself in its latest answer.
	Status string

	// Setup is how far it said it had got with its part, in the same answer.
	Setup json.RawMessage

	// Suggest is the model it would like the host to choose.
	Suggest string

	// Busy is whether its latest answer said it was setting up its part.
	Busy bool
}

// Patience is how many roll-calls in a row it may miss before it is taken
// to have left: more while it said it was busy setting up its part.
func (m Rostered) Patience() int {
	if m.Busy {
		return BusyMissesToLeave
	}
	return MissesToLeave
}

// Join adds a machine that has just joined. It is present until it misses a
// roll-call: it joined a moment ago.
func (r *Roster) Join(e rendezvous.Event) {
	r.members = append(r.members, Rostered{Joined: e, Present: true})
}

// Calling is who to call the roll on: everyone who has not left.
func (r *Roster) Calling() []string {
	var out []string
	for _, m := range r.members {
		if !m.Left {
			out = append(out, m.Joined.PeerID)
		}
	}
	return out
}

// Changes is what one roll-call changed.
type Changes struct {
	// Missing did not answer, having answered the call before.
	Missing []string

	// Returned answered, having missed the call before.
	Returned []string

	// Left has now missed as many calls in a row as it is allowed
	// (Rostered.Patience), and is gone.
	Left []string

	// Ready answered for the first time.
	Ready []string

	// Suggested changed the model it would like.
	Suggested []string
}

// Any reports whether anything changed.
func (c Changes) Any() bool {
	return len(c.Missing)+len(c.Returned)+len(c.Left)+len(c.Ready)+len(c.Suggested) > 0
}

// Called records a roll-call's answers, and reports what they changed.
//
// A peer that was not called, because it joined after the call went out, is
// left as it was.
func (r *Roster) Called(roll Roll) Changes {
	var c Changes
	for i := range r.members {
		m := &r.members[i]
		a, called := roll[m.Joined.PeerID]
		if !called || m.Left {
			continue
		}
		switch {
		case a != nil:
			if !m.Present {
				c.Returned = append(c.Returned, m.Joined.PeerID)
			}
			if !m.Answered {
				c.Ready = append(c.Ready, m.Joined.PeerID)
			}
			if a.Suggest != m.Suggest {
				c.Suggested = append(c.Suggested, m.Joined.PeerID)
			}
			m.Present, m.Missed, m.Answered, m.Status, m.Setup, m.Suggest, m.Busy = true, 0, true, a.Status, a.Setup, a.Suggest, a.Busy
		default:
			if m.Present {
				c.Missing = append(c.Missing, m.Joined.PeerID)
			}
			m.Present = false
			m.Missed++
			if m.Missed >= m.Patience() {
				m.Left = true
				c.Left = append(c.Left, m.Joined.PeerID)
			}
		}
	}
	return c
}

// Keep drops everyone but peers, as having left. A session that re-forms
// around some of its members has no further use for the rest, and calling
// them would only hold connections at the rendezvous.
func (r *Roster) Keep(peers []string) {
	keep := make(map[string]bool, len(peers))
	for _, p := range peers {
		keep[p] = true
	}
	for i := range r.members {
		if !keep[r.members[i].Joined.PeerID] {
			r.members[i].Left = true
		}
	}
}

// Find is the machine with peer id peer, if it has joined and not left.
func (r *Roster) Find(peer string) (Rostered, bool) {
	for _, m := range r.members {
		if m.Joined.PeerID == peer && !m.Left {
			return m, true
		}
	}
	return Rostered{}, false
}

// Members is everyone who has not left, in the order they joined.
func (r *Roster) Members() []Rostered {
	var out []Rostered
	for _, m := range r.members {
		if !m.Left {
			out = append(out, m)
		}
	}
	return out
}

// AllPresent reports whether everyone still in the group answered the last
// roll-call.
func (r *Roster) AllPresent() bool {
	for _, m := range r.members {
		if !m.Left && !m.Present {
			return false
		}
	}
	return true
}

// Present is the join events of everyone who answered the latest roll-call,
// in the order they joined: who a plan made now would include.
func (r *Roster) Present() []rendezvous.Event {
	var out []rendezvous.Event
	for _, m := range r.members {
		if m.Present && !m.Left {
			out = append(out, m.Joined)
		}
	}
	return out
}

// ErrRefused is what a member is told when the host will not have it, because
// the session has already started without it.
var ErrRefused = errors.New("session: the host refused this member")

// Refuse tells a member the host will not have it, on the stream its offer
// would have come on.
func Refuse(rv *Relay, peer, reason string, timeout time.Duration) error {
	conn, err := rv.Dial(peer, StreamSession, timeout)
	if err != nil {
		return fmt.Errorf("session: reach %s to refuse it: %w", peer, err)
	}
	defer conn.Close()
	return json.NewEncoder(conn).Encode(Offer{Index: -1, Refused: reason})
}

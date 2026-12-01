package session

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Assemble plans a session whose members reached each other through a
// rendezvous, and hands each of them its assignment.
//
// The planner is the same one a directly-addressed session uses. The only
// difference is what a member is named by: a peer id rather than an address,
// which Member.Addr resolves, so nothing about how the model is divided changes
// because of how the machines happened to find each other.
// The host's own capability has to be passed in rather than inferred. It is not
// among the join events -- the host never joins itself -- and leaving it empty
// makes the host look like a machine with no memory, so the planner gives it the
// fewest blocks. That is precisely backwards: the head carries the embedding and
// the output projection on top of its share, which for a tied-embedding model is
// a quarter of the weights in a single tensor that cannot be split.
func Assemble(rv *rendezvous.Session, model string, spec shard.Model, hostCap Capability, joined []rendezvous.Event, policy Policy) (Plan, error) {
	members, err := MembersFrom(rv, hostCap, joined)
	if err != nil {
		return Plan{}, err
	}

	// Where the ring closes is not the host's business: it closes on whichever
	// member the planner makes the head, and the tail dials it exactly as every
	// other edge is dialled.
	return BuildPlanWith(model, spec, members, policy)
}

// MembersFrom is everyone in the session, the host included.
//
// Separated from planning because a host may need to know who has arrived
// before it knows what they will run: what a group can hold is a property of
// the group, and the group does not exist until it has assembled.
func MembersFrom(rv *rendezvous.Session, hostCap Capability, joined []rendezvous.Event) ([]Member, error) {
	members := []Member{{ID: 0, PeerID: rv.PeerID, Capability: hostCap}}
	for i, e := range joined {
		var c Capability
		if len(e.Capability) > 0 {
			if err := json.Unmarshal(e.Capability, &c); err != nil {
				return nil, fmt.Errorf("session: member %s sent a capability that will not parse: %w", e.PeerID, err)
			}
		}
		if c.Name == "" {
			c.Name = e.Label
		}
		members = append(members, Member{ID: i + 1, PeerID: e.PeerID, Capability: c})
	}
	return members, nil
}

// How many times delivering a plan dials a member before the session gives up,
// and the pause between attempts.
// relayDial is a variable so a test can stand in for a rendezvous that drops
// a connection.
var relayDial = func(rv *Relay, peer, stream string, timeout time.Duration) (net.Conn, error) {
	return rv.Dial(peer, stream, timeout)
}

// deliverDial opens the stream a plan goes over (RetryConnect).
func deliverDial(rv *Relay, peer string, timeout time.Duration) (net.Conn, error) {
	return RetryConnect("deliver a plan to "+peer, func() (net.Conn, error) {
		return relayDial(rv, peer, StreamSession, timeout)
	})
}

// Deliver sends each member its assignment.
//
// One stream per member, opened by the host. Members are accepting by now — a
// member's first act after joining is to wait for this — and Dial blocks until
// they are, so arriving first is ordinary rather than an error.
//
// Everyone but the host is sent one. That used to read "everyone but the head",
// which was the same set only while the host was always the head: now the host
// may be an ordinary member and the head may be somebody who is waiting to be
// told what it is.
func Deliver(rv *Relay, plan Plan, timeout time.Duration) error {
	for i, a := range plan.Assignments {
		peer := plan.PeerOf(a.MemberID)
		if peer == rv.PeerID() {
			continue // the host already has the plan; it made it
		}
		conn, err := deliverDial(rv, peer, timeout)
		if err != nil {
			return fmt.Errorf("session: reach member %s: %w", peer, err)
		}
		err = json.NewEncoder(conn).Encode(Offer{Plan: plan, Index: i})
		conn.Close()
		if err != nil {
			return fmt.Errorf("session: send the plan to %s: %w", peer, err)
		}
	}
	// Members holding no blocks get the plan too, marked as observing, so
	// they know the head to pass prompts to.
	for _, m := range plan.Observers {
		if m.PeerID == rv.PeerID() {
			continue
		}
		conn, err := deliverDial(rv, m.PeerID, timeout)
		if err != nil {
			return fmt.Errorf("session: reach observer %s: %w", m.PeerID, err)
		}
		err = json.NewEncoder(conn).Encode(Offer{Plan: plan, Index: Observing})
		conn.Close()
		if err != nil {
			return fmt.Errorf("session: send the plan to observer %s: %w", m.PeerID, err)
		}
	}
	return nil
}

// AwaitOffer blocks until the host delivers this member's assignment.
//
// It listens on its own stream, so the plan and the ring cannot be confused for
// one another. The listener is still closed on the way out: nothing else is
// coming on this stream, and an accept left parked at the rendezvous is a
// connection nobody will ever read.
func AwaitOffer(rv *Relay, timeout time.Duration) (Offer, error) {
	ctx, cancel := context.WithTimeoutCause(context.Background(), timeout,
		fmt.Errorf("session: the host did not send an assignment within %s", timeout))
	defer cancel()
	return AwaitOfferContext(ctx, rv)
}

// ListenOffers hands fn every offer the host sends, for as long as ctx lasts.
//
// A session that re-forms sends its members a new part while they are still
// serving the old one, so a member listens for offers for the whole session
// rather than once. A host that turns the member away is reported as an error
// wrapping ErrRefused.
func ListenOffers(ctx context.Context, rv *Relay, fn func(Offer, error)) error {
	ln := rv.Listen(StreamSession)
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
		var o Offer
		_ = conn.SetDeadline(time.Now().Add(30 * time.Second))
		err = json.NewDecoder(conn).Decode(&o)
		conn.Close()
		switch {
		case err != nil:
			// A dial the host abandoned, paired with one of these accepts
			// and arriving closed. Not an offer.
			continue
		case o.Refused != "":
			fn(Offer{}, fmt.Errorf("%w: %s", ErrRefused, o.Refused))
		default:
			fn(o, nil)
		}
	}
}

// AwaitOfferContext is AwaitOffer until ctx ends, which it reports with ctx's
// cause. A host that turns the member away is reported as ErrRefused.
func AwaitOfferContext(ctx context.Context, rv *Relay) (Offer, error) {
	ln := rv.Listen(StreamSession)
	defer ln.Close()

	type result struct {
		offer Offer
		err   error
	}
	done := make(chan result, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			done <- result{err: err}
			return
		}
		defer conn.Close()
		var o Offer
		err = json.NewDecoder(conn).Decode(&o)
		done <- result{offer: o, err: err}
	}()

	select {
	case r := <-done:
		if r.err == nil && r.offer.Refused != "" {
			return Offer{}, fmt.Errorf("%w: %s", ErrRefused, r.offer.Refused)
		}
		return r.offer, r.err
	case <-ctx.Done():
		return Offer{}, context.Cause(ctx)
	}
}

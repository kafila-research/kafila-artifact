package session

import (
	"encoding/json"
	"fmt"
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
func Deliver(rv *rendezvous.Session, plan Plan, timeout time.Duration) error {
	for i, a := range plan.Assignments {
		peer := plan.PeerOf(a.MemberID)
		if peer == rv.PeerID {
			continue // the host already has the plan; it made it
		}
		conn, err := rv.DialStream(peer, StreamSession, timeout)
		if err != nil {
			return fmt.Errorf("session: reach member %s: %w", peer, err)
		}
		err = json.NewEncoder(conn).Encode(Offer{Plan: plan, Index: i})
		conn.Close()
		if err != nil {
			return fmt.Errorf("session: send the plan to %s: %w", peer, err)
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
func AwaitOffer(rv *rendezvous.Session, timeout time.Duration) (Offer, error) {
	ln, err := rv.TransportFor(StreamSession).Listen()
	if err != nil {
		return Offer{}, err
	}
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
		return r.offer, r.err
	case <-time.After(timeout):
		return Offer{}, fmt.Errorf("session: the host did not send an assignment within %s", timeout)
	}
}

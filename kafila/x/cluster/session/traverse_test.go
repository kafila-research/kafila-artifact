package session

import (
	"context"
	"encoding/json"
	"net"
	"testing"
	"time"

	"github.com/kafila-research/protocol/direct"
	"github.com/kafila-research/protocol/rendezvous"
)

// A peer that never punches must not hold the other end open, whichever role
// that end happens to take.
//
// Neither side had a bound. The responder accepted with no deadline at all, and
// the initiator dialled with a fixed sixty seconds that ignored the traversal
// window — so a peer that crashed after joining, or one not attempting
// traversal, stalled the session before it ever reached the ring.
//
// Which role a node takes is decided by comparing peer ids, which are assigned
// by the rendezvous and differ every run. So this test does not choose a path:
// it asserts the property both paths must have. The first version of it passed
// on two platforms and failed on the third for exactly that reason, having
// covered only the role those runs happened to pick.
//
// The right outcome is not an error but a *relayed* edge — which is what an
// unreachable peer means, and what §10 ranks as the ordinary second choice.
func TestAPeerThatNeverPunchesDoesNotWedgeEitherRole(t *testing.T) {
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	hostCap, _ := json.Marshal(Capability{Name: "waiting", WorkingSet: 8 << 30})
	rv, err := rendezvous.HostWith(srv.Addr(), "qwen", 2, "waiting", hostCap)
	if err != nil {
		t.Fatal(err)
	}
	defer rv.Close()

	// A peer that joins and then does nothing at all, which is the case.
	silentCap, _ := json.Marshal(Capability{Name: "silent", WorkingSet: 8 << 30})
	silent, err := rendezvous.JoinWith(srv.Addr(), rv.Code, "silent", silentCap)
	if err != nil {
		t.Fatal(err)
	}
	defer silent.Close()

	pc, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer pc.Close()

	id, err := direct.NewIdentity()
	if err != nil {
		t.Fatal(err)
	}
	e, err := direct.New(pc, id, nil)
	if err != nil {
		t.Fatal(err)
	}

	relay := relayFor(t, rv)
	relay.Learn(silent.PeerID, "the silent peer's key")
	paths := NewPaths(relay.Transport(StreamRing), e)
	defer paths.Close()

	// The window is what bounds this. Short here so the test is quick; the
	// property is that Traverse honours it at all.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	done := make(chan []EdgeOutcome, 1)
	go func() {
		done <- Traverse(ctx, relay, e, paths, direct.Candidate{Fingerprint: id.Fingerprint},
			silent.PeerID, silent.PeerID, time.Second)
	}()

	// Generous against the two-second window, and far below the sixty seconds
	// the initiator used to take: enough that a slow machine does not fail the
	// test, and short enough that either unbounded path still does.
	select {
	case out := <-done:
		for _, o := range out {
			if o.Direct {
				t.Errorf("reported a direct edge to a peer that never punched: %+v", o)
			}
		}
		t.Logf("gave up as expected: %+v", out)
	case <-time.After(15 * time.Second):
		t.Fatal("Traverse never returned; one of the two roles is unbounded on a peer that will not punch")
	}
}

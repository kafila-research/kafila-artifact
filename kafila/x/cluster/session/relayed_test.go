package session

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// The whole control plane, with nobody listening for an inbound connection:
// a host opens a session, a member joins by code, the host plans from what it
// was told and hands the member its blocks.
func TestSessionAssemblesWithoutAnybodyBeingReachable(t *testing.T) {
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	hostCap, _ := json.Marshal(Capability{Name: "host-machine", WorkingSet: 32 << 30})
	rv, err := rendezvous.HostWith(srv.Addr(), "qwen", 2, "host-machine", hostCap)
	if err != nil {
		t.Fatalf("host: %v", err)
	}
	defer rv.Close()

	joined := make(chan []rendezvous.Event, 1)
	go func() {
		got, err := rv.AwaitPeers(2, 15*time.Second)
		if err != nil {
			t.Errorf("await: %v", err)
		}
		joined <- got
	}()

	// The member's key travels in the capability it joins with, which is how
	// the host comes to know it.
	memberID, err := NewIdentity()
	if err != nil {
		t.Fatal(err)
	}
	memberCap, _ := json.Marshal(Capability{Name: "friend", WorkingSet: 8 << 30, Identity: memberID.Fingerprint})
	joinedAs, err := rendezvous.JoinWith(srv.Addr(), rv.Code, "friend", memberCap)
	if err != nil {
		t.Fatalf("join: %v", err)
	}
	defer joinedAs.Close()
	member := NewRelay(joinedAs, memberID)
	host := relayFor(t, rv)

	// The member waits to be told what to hold, exactly as it would in the CLI.
	offers := make(chan Offer, 1)
	go func() {
		o, err := AwaitOffer(member, 15*time.Second)
		if err != nil {
			t.Errorf("await offer: %v", err)
			offers <- Offer{}
			return
		}
		offers <- o
	}()

	events := <-joined
	if len(events) != 1 {
		t.Fatalf("host saw %d joins, want 1", len(events))
	}

	plan, err := Assemble(rv, "qwen", shard.Model{Blocks: 28, TiedEmbeddings: true},
		Capability{Name: "host-machine", WorkingSet: 32 << 30}, events, Policy{})
	if err != nil {
		t.Fatalf("assemble: %v", err)
	}
	if err := host.LearnPlan(plan); err != nil {
		t.Fatal(err)
	}
	if err := Deliver(host, plan, 15*time.Second); err != nil {
		t.Fatalf("deliver: %v", err)
	}

	offer := <-offers
	got, err := offer.Mine()
	if err != nil {
		t.Fatalf("mine: %v", err)
	}

	if got.Head {
		t.Error("the member was made the head; the host holds it")
	}
	if !got.Tail {
		t.Error("the second of two members should be the tail")
	}
	// The ring closes on the host: the tail dials the head, which is the same
	// dial as any other edge.
	if got.Next != rv.PeerID {
		t.Errorf("tail forwards to %q, want the host's peer id %q", got.Next, rv.PeerID)
	}
	if got.Blocks.Len() == 0 {
		t.Error("the member was given no blocks")
	}

	// Every block covered exactly once: a gap or an overlap loads a model that
	// runs and produces fluent nonsense rather than failing.
	seen := 0
	for _, a := range offer.Plan.Assignments {
		if a.Blocks.Start != seen {
			t.Fatalf("assignment starts at %d, expected %d", a.Blocks.Start, seen)
		}
		seen = a.Blocks.End
	}
	if seen != 28 {
		t.Errorf("plan covers %d of 28 blocks", seen)
	}

	// The bigger machine should carry more of the model.
	if head, _ := offer.Plan.For(0); head.Blocks.Len() <= got.Blocks.Len() {
		t.Errorf("32 GiB host holds %d blocks, 8 GiB member holds %d", head.Blocks.Len(), got.Blocks.Len())
	}
}

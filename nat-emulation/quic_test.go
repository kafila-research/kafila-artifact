package emulation

import (
	"context"
	"net"
	"net/netip"
	"testing"
	"time"

	"github.com/kafila-research/protocol/direct"
	"tailscale.com/tstest/natlab"
)

// Whether the data plane runs over the emulator at all.
//
// The classifier only needs UDP datagrams, and it works. The punch and
// everything after it are QUIC, which asks a great deal more of a PacketConn:
// deadlines, batching, ECN, sometimes syscall-level tricks it probes for. If
// QUIC will not run here, the emulator covers classification and containers
// have to cover traversal — which is a fine division, but it has to be known
// rather than assumed.
func TestWhetherTheDataPlaneRunsOverTheEmulator(t *testing.T) {
	internet := natlab.NewInternet()

	a := &natlab.Machine{Name: "a"}
	ifA := a.Attach("eth0", internet)
	b := &natlab.Machine{Name: "b"}
	ifB := b.Attach("eth0", internet)

	ctx := context.Background()
	pcA, err := a.ListenPacket(ctx, "udp4", ":4001")
	if err != nil {
		t.Fatal(err)
	}
	defer pcA.Close()
	pcB, err := b.ListenPacket(ctx, "udp4", ":4002")
	if err != nil {
		t.Fatal(err)
	}
	defer pcB.Close()

	idA, err := direct.NewIdentity()
	if err != nil {
		t.Fatal(err)
	}
	idB, err := direct.NewIdentity()
	if err != nil {
		t.Fatal(err)
	}

	// Both ends on a plain link with no NAT: if this does not work, nothing
	// about traversal over the emulator will.
	epA, err := direct.New(withDeadlines(pcA), idA, nil)
	if err != nil {
		t.Fatalf("endpoint a: %v", err)
	}
	epB, err := direct.New(withDeadlines(pcB), idB, nil)
	if err != nil {
		t.Fatalf("endpoint b: %v", err)
	}
	// Each end is told the other's key. The edge accepts that one and no other,
	// so without this the handshake fails on the certificate rather than on
	// anything to do with the network.
	epB.Learn("a", direct.Peer{
		Addr:        netip.AddrPortFrom(ifA.V4(), 4001).String(),
		Fingerprint: idA.Fingerprint,
	})

	// B accepts; A dials it by name, having been told where it is.
	ln, err := epB.Listen()
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		c, err := ln.Accept()
		if err == nil {
			c.Close()
		}
	}()

	epA.Learn("b", direct.Peer{
		Addr:        netip.AddrPortFrom(ifB.V4(), 4002).String(),
		Fingerprint: idB.Fingerprint,
	})

	dialed := make(chan error, 1)
	go func() {
		c, err := epA.Dial("b", 8*time.Second)
		if err == nil {
			c.Close()
		}
		dialed <- err
	}()

	select {
	case err := <-dialed:
		if err != nil {
			t.Fatalf("QUIC would not establish over the emulator: %v", err)
		}
		t.Log("QUIC establishes over the emulator; traversal can be studied here too")
	case <-time.After(15 * time.Second):
		t.Fatal("QUIC never established over the emulator")
	}
}

var _ net.PacketConn = (*deadlined)(nil)

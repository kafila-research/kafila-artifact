package emulation

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/netip"
	"testing"
	"time"

	"github.com/kafila-research/protocol/direct"
	"github.com/kafila-research/protocol/reach"
	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/cluster/session"
	"tailscale.com/tstest/natlab"
)

// Whether a punch crosses, for every combination of NAT behaviour.
//
// This is the number the ordering rule rests on and the one the project has
// least of: one edge, once, between two real consumer networks that both
// happened to be permissive. The rule's interesting claim — that a restrictive
// peer needs a permissive neighbour, and that two restrictive peers cannot reach
// each other — has never been tested against anything.
//
// It cannot be tested against real networks either, because a network cannot be
// asked to be a particular kind. So it is tested here, over an emulator built by
// people who ship NAT traversal, using the product's own traversal code.
//
// What is real and what is not: the punch, the candidate exchange, the QUIC
// handshake and the classifier are all the product's, running over emulated
// links. The rendezvous is a real one on loopback, carrying only signalling —
// which is what it carries in a deployment too. Only the NATs are simulated, and
// they are the thing under study.

type pairOutcome struct {
	A, B      reach.Class
	Predicted bool
	Direct    bool
	Took      time.Duration
	Why       string
}

func TestWhetherAPunchCrossesForEveryClassPair(t *testing.T) {
	kinds := []struct {
		class     reach.Class
		mapping   natlab.NATType
		filtering natlab.FirewallType
	}{
		{reach.ClassPermissive, natlab.EndpointIndependentNAT, natlab.EndpointIndependentFirewall},
		{reach.ClassOrdinary, natlab.EndpointIndependentNAT, natlab.AddressAndPortDependentFirewall},
		{reach.ClassRestrictive, natlab.AddressAndPortDependentNAT, natlab.AddressAndPortDependentFirewall},
	}

	var results []pairOutcome
	for _, a := range kinds {
		for _, b := range kinds {
			name := fmt.Sprintf("%s_to_%s", a.class, b.class)
			t.Run(name, func(t *testing.T) {
				out := punch(t, a.mapping, a.filtering, b.mapping, b.filtering)
				out.A, out.B = a.class, b.class
				out.Predicted = reach.CanReach(a.class, b.class)
				results = append(results, out)

				if out.Direct != out.Predicted {
					t.Logf("MISPREDICTED: rule says direct=%v, traversal got direct=%v (%s)",
						out.Predicted, out.Direct, out.Why)
				}
			})
		}
	}

	t.Log("")
	t.Logf("%-14s %-14s %-10s %-8s %s", "a", "b", "predicted", "actual", "took")
	mispredicted := 0
	for _, r := range results {
		mark := ""
		if r.Direct != r.Predicted {
			mark = "  <- rule wrong"
			mispredicted++
		}
		t.Logf("%-14s %-14s %-10v %-8v %-10s%s", r.A, r.B, r.Predicted, r.Direct,
			r.Took.Round(time.Millisecond), mark)
	}
	t.Logf("")
	t.Logf("%d of %d pairs mispredicted", mispredicted, len(results))
}

// punch builds two peers, each behind its own NAT, and runs the product's
// traversal between them.
func punch(t *testing.T, aMap natlab.NATType, aFilt natlab.FirewallType,
	bMap natlab.NATType, bFilt natlab.FirewallType,
) pairOutcome {
	t.Helper()

	internet := natlab.NewInternet()

	// The probe server, out in the open, for both peers to measure against.
	probeM := &natlab.Machine{Name: "probe"}
	probeIf := probeM.Attach("eth0", internet)
	reach.ServeOn(mustListen(t, probeM, ":9500"), mustListen(t, probeM, ":9501"))
	probeAddr := func(port int) string {
		return netip.AddrPortFrom(probeIf.V4(), uint16(port)).String()
	}

	pcA := behindNAT(t, internet, "a", aMap, aFilt)
	pcB := behindNAT(t, internet, "b", bMap, bFilt)

	capA := probeThrough(t, pcA, probeAddr(9500), probeAddr(9501))
	capB := probeThrough(t, pcB, probeAddr(9500), probeAddr(9501))

	// A real rendezvous, carrying signalling only — which is all it carries in a
	// deployment. The peers are on loopback to it and behind emulated NATs to
	// each other, which is the arrangement being modelled.
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { srv.Close() })

	blobA, _ := json.Marshal(capA)
	rvA, err := rendezvous.HostWith(srv.Addr(), "emulated", 2, "a", blobA)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rvA.Close() })

	blobB, _ := json.Marshal(capB)
	rvB, err := rendezvous.JoinWith(srv.Addr(), rvA.Code, "b", blobB)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rvB.Close() })

	outA := make(chan []session.EdgeOutcome, 1)
	outB := make(chan []session.EdgeOutcome, 1)
	go func() { outA <- traverse(t, rvA, pcA, capA, rvB.PeerID) }()
	go func() { outB <- traverse(t, rvB, pcB, capB, rvA.PeerID) }()

	var res pairOutcome
	for _, edges := range [][]session.EdgeOutcome{<-outA, <-outB} {
		for _, e := range edges {
			if e.Direct {
				res.Direct = true
				res.Took = e.Took
			} else if res.Why == "" {
				res.Why, res.Took = e.Error, e.Took
			}
		}
	}
	return res
}

func traverse(t *testing.T, rv *rendezvous.Session, pc net.PacketConn,
	cap session.Capability, peer string,
) []session.EdgeOutcome {
	t.Helper()

	id, err := direct.NewIdentity()
	if err != nil {
		t.Error(err)
		return nil
	}
	e, err := direct.New(pc, id, nil)
	if err != nil {
		t.Error(err)
		return nil
	}

	paths := session.NewPaths(rv.TransportFor(session.StreamRing), e)
	defer paths.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
	defer cancel()

	mine := direct.Candidate{Reflexive: cap.Reach.Reflexive, Fingerprint: id.Fingerprint}
	return session.Traverse(ctx, rv, e, paths, mine, peer, peer, 8*time.Second)
}

// behindNAT puts one machine behind one NAT and returns its socket.
func behindNAT(t *testing.T, internet *natlab.Network, name string,
	mapping natlab.NATType, filtering natlab.FirewallType,
) net.PacketConn {
	t.Helper()

	lan := &natlab.Network{
		Name:    "lan-" + name,
		Prefix4: netip.MustParsePrefix(fmt.Sprintf("192.168.%d.0/24", len(name)+int(name[0])%200)),
	}
	router := &natlab.Machine{Name: "nat-" + name}
	wan := router.Attach("wan", internet)
	inside := router.Attach("lan", lan)
	router.PacketHandler = &natlab.SNAT44{
		Machine:           router,
		ExternalInterface: wan,
		Type:              mapping,
		Firewall:          &natlab.Firewall{Type: filtering, TrustedInterface: inside},
	}
	lan.SetDefaultGateway(inside)

	m := &natlab.Machine{Name: name}
	m.Attach("eth0", lan)
	return mustListen(t, m, ":0")
}

func probeThrough(t *testing.T, pc net.PacketConn, primary, alt string) session.Capability {
	t.Helper()
	b, err := reach.Probe(pc, primary, alt, 3*time.Second)
	if err != nil {
		t.Fatalf("probe: %v", err)
	}
	return session.Capability{Name: "emulated", Reach: &b, Simulated: true}
}

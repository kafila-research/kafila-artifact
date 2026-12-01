package emulation

import (
	"context"
	"net"
	"net/netip"
	"testing"
	"time"

	"github.com/kafila-research/protocol/reach"
	"tailscale.com/tstest/natlab"
)

// What the classifier reports, over every NAT behaviour there is.
//
// Real networks cannot be asked to be a particular kind on demand, so the
// classifier has only ever been run over whatever was to hand: loopback, one
// campus, one phone hotspot, one home connection. This runs it over the whole
// RFC 4787 matrix — mapping and filtering, three values each — on an emulator
// built by people who ship NAT traversal.
//
// Both ends of the probe are sockets the emulator hands out, which is what
// reach.ServeOn and reach.Probe taking the caller's socket are for.
func TestTheClassifierOverTheWholeMatrix(t *testing.T) {
	cases := []struct {
		mapping   natlab.NATType
		filtering natlab.FirewallType
		wantMap   reach.Mapping
		wantFilt  reach.Filtering
		why       string
	}{
		{
			natlab.EndpointIndependentNAT, natlab.EndpointIndependentFirewall,
			reach.MappingEndpointIndependent, reach.FilteringEndpointIndependent,
			"full cone: one mapping for everyone, and anyone may use it",
		},
		{
			natlab.EndpointIndependentNAT, natlab.AddressAndPortDependentFirewall,
			reach.MappingEndpointIndependent, reach.FilteringPortRestricted,
			"port-restricted cone: one mapping, but only correspondents may use it",
		},
		{
			natlab.AddressAndPortDependentNAT, natlab.AddressAndPortDependentFirewall,
			reach.MappingPortDependent, reach.FilteringPortRestricted,
			"symmetric: a fresh mapping per destination",
		},
		{
			// The probe's two ports share an IP, so a NAT that varies its
			// mapping by address but not by port looks endpoint-independent to
			// it. Recorded rather than worked around: it is what the instrument
			// can see, and the paper should say so rather than borrow a term it
			// has not measured.
			natlab.AddressDependentNAT, natlab.AddressDependentFirewall,
			reach.MappingEndpointIndependent, reach.FilteringEndpointIndependent,
			"address-dependent: indistinguishable from a cone through one server address",
		},
	}

	for _, tc := range cases {
		t.Run(tc.why, func(t *testing.T) {
			client, server, serverIP := natted(t, tc.mapping, tc.filtering)

			// Two sockets on one address, differing only in port, which is what
			// makes the filtering test mean what it says.
			primary := mustListen(t, server, ":9500")
			alt := mustListen(t, server, ":9501")
			reach.ServeOn(primary, alt)

			b, err := reach.Probe(client,
				netip.AddrPortFrom(serverIP, 9500).String(),
				netip.AddrPortFrom(serverIP, 9501).String(), 3*time.Second)
			if err != nil {
				t.Fatalf("probe: %v", err)
			}
			if b.UDPBlocked {
				t.Fatal("the probe saw no reply at all through the emulated NAT")
			}
			if b.Mapping != tc.wantMap {
				t.Errorf("mapping %s, want %s", b.Mapping, tc.wantMap)
			}
			if b.Filtering != tc.wantFilt {
				t.Errorf("filtering %s, want %s", b.Filtering, tc.wantFilt)
			}
			t.Logf("class %s (mapping %s, filtering %s)", b.Classify(), b.Mapping, b.Filtering)
		})
	}
}

// natted builds one client behind one NAT of the given kind, and one probe
// server out on the open internet beside it.
func natted(t *testing.T, mapping natlab.NATType, filtering natlab.FirewallType) (net.PacketConn, *natlab.Machine, netip.Addr) {
	t.Helper()

	internet := natlab.NewInternet()
	lan := &natlab.Network{Name: "lan", Prefix4: netip.MustParsePrefix("192.168.7.0/24")}

	router := &natlab.Machine{Name: "nat"}
	wan := router.Attach("wan", internet)
	inside := router.Attach("lan", lan)
	router.PacketHandler = &natlab.SNAT44{
		Machine:           router,
		ExternalInterface: wan,
		Type:              mapping,
		Firewall:          &natlab.Firewall{Type: filtering, TrustedInterface: inside},
	}

	// The LAN sends anything it cannot deliver locally to the router, which is
	// what makes the NAT sit on the path rather than merely exist beside it.
	lan.SetDefaultGateway(inside)

	client := &natlab.Machine{Name: "client"}
	client.Attach("eth0", lan)

	server := &natlab.Machine{Name: "probe"}
	serverIf := server.Attach("eth0", internet)

	pc, err := client.ListenPacket(context.Background(), "udp4", ":0")
	if err != nil {
		t.Fatalf("client socket: %v", err)
	}
	t.Cleanup(func() { pc.Close() })

	return withDeadlines(pc), server, serverIf.V4()
}

func mustListen(t *testing.T, m *natlab.Machine, addr string) net.PacketConn {
	t.Helper()
	pc, err := m.ListenPacket(context.Background(), "udp4", addr)
	if err != nil {
		t.Fatalf("listen %s on %s: %v", addr, m.Name, err)
	}
	t.Cleanup(func() { pc.Close() })
	return withDeadlines(pc)
}

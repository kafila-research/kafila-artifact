package mlxrunner

import (
	"net"
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
)

// Before traversal a member advertises its public address as it is then, not
// as it was when it joined: a NAT that dropped the idle mapping has given the
// socket another port since, and the old one reaches nobody. Once QUIC has the
// socket it cannot be measured again, and what was measured stands.
func TestTheAddressAdvertisedIsMeasuredJustBeforeTraversal(t *testing.T) {
	srv := testRendezvous(t)
	pc, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer pc.Close()
	dp := &dataPlane{conn: pc, rvAddr: srv.Addr()}

	const stale = "203.0.113.9:1566"
	if got, want := dp.fresh(stale), pc.LocalAddr().String(); got != want {
		t.Fatalf("advertised %s, want the socket's address now, %s", got, want)
	}

	dp.shared = &session.Direct{}
	if got := dp.fresh(stale); got != stale {
		t.Errorf("measured again after QUIC took the socket: %s", got)
	}
}

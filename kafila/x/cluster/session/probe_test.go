package session

import (
	"context"
	"net"
	"testing"
	"time"

	"github.com/kafila-research/protocol/direct"
	"github.com/kafila-research/protocol/reach"
	"github.com/kafila-research/protocol/rendezvous"
)

// prober is one member as the probe tests need it: its relay, its direct
// endpoint on a socket of its own, and the candidate it punches with.
type prober struct {
	r    *Relay
	d    *Direct
	mine direct.Candidate
}

func newProber(t *testing.T, r *Relay, withDirect bool) prober {
	t.Helper()
	p := prober{r: r}
	if !withDirect {
		return p
	}
	pc, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	id, err := direct.NewIdentity()
	if err != nil {
		t.Fatal(err)
	}
	e, err := direct.New(pc, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { e.Close() })
	p.d = NewDirect(e)
	p.mine = direct.Candidate{Local: pc.LocalAddr().String(), Fingerprint: id.Fingerprint}
	return p
}

func (p prober) probe(ctx context.Context) func([]Member) *Probes {
	return func(ms []Member) *Probes { return ProbePairs(ctx, p.r, p.d, p.mine, ms, 5*time.Second, nil) }
}

// probeFleet forms a session of a host and n-1 members on one rendezvous and
// has them probe every pair, each with a direct endpoint where withDirect says.
func probeFleet(t *testing.T, withDirect []bool) (map[string]map[string]Link, *Probes, []Member) {
	t.Helper()
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { srv.Close() })

	hostRV, err := rendezvous.HostWith(srv.Addr(), "m", len(withDirect), "host", nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { hostRV.Close() })
	host := relayFor(t, hostRV)

	// Members join without the host learning their keys, as in a real
	// session, where the host learns them for streams only from the plan.
	nodes := []prober{newProber(t, host, withDirect[0])}
	for i := 1; i < len(withDirect); i++ {
		m, err := rendezvous.JoinWith(srv.Addr(), hostRV.Code, "m", nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		nodes = append(nodes, newProber(t, relayFor(t, m), withDirect[i]))
	}
	members := make([]Member, len(nodes))
	for i, n := range nodes {
		members[i] = Member{ID: i, PeerID: n.r.PeerID(), Capability: Capability{Name: n.r.PeerID(), Identity: n.r.Key()}}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	t.Cleanup(cancel)
	served := make(chan *Probes, len(nodes))
	for _, n := range nodes[1:] {
		go func() {
			p, err := ServeProbe(ctx, n.r, n.probe(ctx))
			if err != nil {
				t.Errorf("member %s: %v", n.r.PeerID(), err)
			}
			served <- p
		}()
	}
	links, mine := ProbeSession(host, members, nodes[0].probe(ctx), 20*time.Second)
	for range nodes[1:] {
		if p := <-served; p != nil {
			t.Cleanup(p.Stop)
			for _, o := range p.Outcomes() {
				if !o.Direct {
					t.Logf("member outcome %+v", o)
				}
			}
		}
	}
	t.Cleanup(mine.Stop)
	return links, mine, members
}

// Every pair of a small session is measured before the plan, in both
// directions, and over loopback every pair goes direct.
func TestEveryPairIsMeasuredBeforeThePlan(t *testing.T) {
	links, mine, members := probeFleet(t, []bool{true, true, true})
	for i := range members {
		for j := range members {
			if i == j {
				continue
			}
			a, b := members[i].PeerID, members[j].PeerID
			l, ok := links[a][b]
			if !ok {
				t.Fatalf("no measurement from %s to %s: %v", a, b, links)
			}
			if !l.Direct {
				t.Errorf("%s to %s relayed over loopback", a, b)
			}
			if l.OneWayMs < 0 || l.OneWayMs > 50 {
				t.Errorf("%s to %s measured %.2f ms one way over loopback", a, b, l.OneWayMs)
			}
		}
	}
	// The host keeps its own outcomes for the ring to reuse.
	for _, m := range members[1:] {
		if o, ok := mine.Probed(m.PeerID); !ok || !o.Direct {
			t.Errorf("the host kept %+v for %s, want a direct path to reuse", o, m.PeerID)
		}
	}
}

// A member with no direct endpoint still has its pairs measured, over the
// relay, and they are recorded as relayed.
func TestARelayedPairIsMeasuredOverTheRelay(t *testing.T) {
	links, _, members := probeFleet(t, []bool{true, false, true})
	relayed := members[1].PeerID
	for _, m := range []Member{members[0], members[2]} {
		l, ok := links[m.PeerID][relayed]
		if !ok {
			t.Fatalf("no measurement between %s and the relayed member", m.PeerID)
		}
		if l.Direct {
			t.Errorf("%s reached a member with no direct endpoint directly", m.PeerID)
		}
	}
	if l := links[members[0].PeerID][members[2].PeerID]; !l.Direct {
		t.Errorf("the two members with endpoints relayed between themselves")
	}
}

// The planner prices an edge by what was measured, not what the classes and
// rendezvous round trips predict, and knows whether an all-direct ring exists.
func TestMeasuredLinksDecideTheOrdering(t *testing.T) {
	ms := []Member{
		at("a", 0, reach.ClassRestrictive, 100),
		at("b", 1, reach.ClassRestrictive, 100),
		at("c", 2, reach.ClassRestrictive, 100),
		at("d", 3, reach.ClassRestrictive, 100),
	}
	for i := range ms {
		ms[i].PeerID = ms[i].Capability.Name
	}
	// The classes predict every edge relayed. Measured, a-c and b-d are
	// direct and short, and the rest relayed and long.
	links := map[string]map[string]Link{}
	set := func(x, y string, l Link) {
		for _, p := range [][2]string{{x, y}, {y, x}} {
			if links[p[0]] == nil {
				links[p[0]] = map[string]Link{}
			}
			links[p[0]][p[1]] = l
		}
	}
	a, b, c, d := ms[0].PeerID, ms[1].PeerID, ms[2].PeerID, ms[3].PeerID
	set(a, c, Link{Direct: true, OneWayMs: 2})
	set(b, d, Link{Direct: true, OneWayMs: 2})
	set(a, b, Link{OneWayMs: 80})
	set(c, d, Link{OneWayMs: 80})
	set(a, d, Link{OneWayMs: 90})
	set(b, c, Link{OneWayMs: 90})

	got := Order(WithLinks(ms, links))
	if got.Cost != 2+80+2+80 {
		t.Errorf("ring costs %.0f ms, want the measured 164 (a c d b)", got.Cost)
	}
	if got.Relayed != 2 {
		t.Errorf("%d relayed edges planned, want the 2 measured", got.Relayed)
	}
	if got.AllDirect {
		t.Error("an all-direct ring was reported where measurement says none exists")
	}
}

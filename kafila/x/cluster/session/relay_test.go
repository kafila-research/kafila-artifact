package session

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
)

// wiretap stands between the machines and the rendezvous and keeps every
// byte that passes, which is what whoever runs a rendezvous can see.
type wiretap struct {
	ln   net.Listener
	mu   sync.Mutex
	seen bytes.Buffer
}

func tap(t *testing.T, target string) *wiretap {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	w := &wiretap{ln: ln}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			up, err := net.Dial("tcp", target)
			if err != nil {
				c.Close()
				continue
			}
			go w.copy(up, c)
			go w.copy(c, up)
		}
	}()
	return w
}

func (w *wiretap) copy(dst, src net.Conn) {
	defer dst.Close()
	buf := make([]byte, 32<<10)
	for {
		n, err := src.Read(buf)
		if n > 0 {
			w.mu.Lock()
			w.seen.Write(buf[:n])
			w.mu.Unlock()
			if _, err := dst.Write(buf[:n]); err != nil {
				return
			}
		}
		if err != nil {
			return
		}
	}
}

func (w *wiretap) saw(s string) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	return bytes.Contains(w.seen.Bytes(), []byte(s))
}

// keyedPair is a host and a member that know each other's keys, both reaching the
// rendezvous at addr.
func keyedPair(t *testing.T, addr string) (host, member *Relay) {
	t.Helper()
	rv, err := rendezvous.HostWith(addr, "", 8, "host", nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rv.Close() })
	m, err := rendezvous.JoinWith(addr, rv.Code, "m", nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	host, member = relayFor(t, rv), relayFor(t, m)
	host.Learn(member.PeerID(), member.Key())
	member.Learn(host.PeerID(), host.Key())
	return host, member
}

func exchange(t *testing.T, from, to *Relay, stream, message string) {
	t.Helper()
	ln := to.Listen(stream)
	defer ln.Close()
	got := make(chan string, 1)
	go func() {
		c, err := ln.Accept()
		if err != nil {
			got <- ""
			return
		}
		defer c.Close()
		b, _ := io.ReadAll(io.LimitReader(c, int64(len(message))))
		got <- string(b)
	}()
	c, err := from.Dial(to.PeerID(), stream, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Write([]byte(message)); err != nil {
		t.Fatal(err)
	}
	select {
	case s := <-got:
		if s != message {
			t.Fatalf("the far end read %q, want %q", s, message)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the message never arrived")
	}
}

// What passes through the rendezvous is ciphertext: a prompt sent to the head
// arrives intact, and the rendezvous never sees it.
func TestTheRelaySeesOnlyCiphertext(t *testing.T) {
	srv := testServer(t)
	w := tap(t, srv.Addr())
	host, member := keyedPair(t, w.ln.Addr().String())

	const prompt = "my landlord wants to raise the rent twelve percent"
	for _, stream := range []string{StreamHTTP, StreamRing, StreamSession, StreamPresence, StreamPunch} {
		exchange(t, member, host, stream, prompt+" on "+stream)
	}
	if w.saw(prompt) {
		t.Fatal("the rendezvous saw a prompt in the clear")
	}

	// The control: the same wiretap does see what is sent unencrypted, so its
	// seeing nothing above is the encryption and not a blind tap.
	ln := host.Session().ListenStream("plain")
	defer ln.Close()
	go func() {
		if c, err := ln.Accept(); err == nil {
			_, _ = io.Copy(io.Discard, c)
		}
	}()
	c, err := member.Session().DialStream(host.PeerID(), "plain", 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = c.Write([]byte("sent in the clear"))
	c.Close()
	deadline := time.Now().Add(5 * time.Second)
	for !w.saw("sent in the clear") {
		if time.Now().After(deadline) {
			t.Fatal("the wiretap cannot see plaintext, so it proves nothing")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A machine the session does not know cannot open a stream to one of its
// members, whatever it knows about the session's ids.
func TestAStrangerCannotOpenAStream(t *testing.T) {
	srv := testServer(t)
	host, member := keyedPair(t, srv.Addr())

	// The stranger holds the session's ids, as anyone who saw the rendezvous
	// would, but its own key.
	stranger := relayFor(t, host.Session())
	stranger.Learn(member.PeerID(), member.Key())

	ln := member.Listen(StreamRing)
	defer ln.Close()
	accepted := make(chan struct{}, 1)
	go func() {
		if c, err := ln.Accept(); err == nil {
			c.Close()
			accepted <- struct{}{}
		}
	}()

	c, err := stranger.Dial(member.PeerID(), StreamRing, 5*time.Second)
	if err == nil {
		// TLS 1.3 finishes the client's side before the server has judged
		// the client's certificate; the refusal arrives on the first read.
		_ = c.SetReadDeadline(time.Now().Add(5 * time.Second))
		_, err = c.Read(make([]byte, 1))
		c.Close()
	}
	if err == nil {
		t.Fatal("a stranger's stream was read from")
	}
	select {
	case <-accepted:
		t.Fatal("the member accepted a stranger's stream")
	case <-time.After(200 * time.Millisecond):
	}
}

// Nothing is sent to a machine whose key the session does not know, rather
// than sent unencrypted.
func TestNoKeyMeansNoStream(t *testing.T) {
	srv := testServer(t)
	host, member := keyedPair(t, srv.Addr())
	unknown := relayFor(t, host.Session())
	if _, err := unknown.Dial(member.PeerID(), StreamHTTP, time.Second); err == nil ||
		!strings.Contains(err.Error(), "no key") {
		t.Fatalf("dialled a machine with no known key: %v", err)
	}
}

// A machine that answers with a key other than the one the session knows it
// by is not the machine the session thinks it is.
func TestTheWrongKeyIsRefused(t *testing.T) {
	srv := testServer(t)
	host, member := keyedPair(t, srv.Addr())
	host.Learn(member.PeerID(), relayFor(t, member.Session()).Key())

	ln := member.Listen(StreamHTTP)
	defer ln.Close()
	go func() {
		if c, err := ln.Accept(); err == nil {
			c.Close()
		}
	}()
	if _, err := host.Dial(member.PeerID(), StreamHTTP, 5*time.Second); !errors.Is(err, ErrUnknownKey) {
		t.Fatalf("err = %v, want the member refused for its key", err)
	}
}

// A member trusts the first key its host proves, and no other: a second
// machine claiming to be the host is turned away, and so is a plan naming a
// different host key.
func TestAMemberKeepsTheHostItFirstHeard(t *testing.T) {
	srv := testServer(t)
	host, member := keyedPair(t, srv.Addr())
	member.keys = map[string]string{} // as a member is before the plan

	exchange(t, host, member, StreamPresence, "roll-call")

	impostor := relayFor(t, host.Session())
	impostor.Learn(member.PeerID(), member.Key())
	ln := member.Listen(StreamPresence)
	defer ln.Close()
	c, err := impostor.Dial(member.PeerID(), StreamPresence, 5*time.Second)
	if err == nil {
		_ = c.SetReadDeadline(time.Now().Add(5 * time.Second))
		_, err = c.Read(make([]byte, 1))
		c.Close()
	}
	if err == nil {
		t.Fatal("a second host key was trusted")
	}

	plan := Plan{Members: []Member{{ID: 0, PeerID: host.PeerID(), Capability: Capability{Identity: impostor.Key()}}}}
	if err := member.LearnPlan(plan); !errors.Is(err, ErrUnknownKey) {
		t.Fatalf("LearnPlan = %v, want a plan with another host key refused", err)
	}
	plan.Members[0].Capability.Identity = host.Key()
	if err := member.LearnPlan(plan); err != nil {
		t.Fatalf("LearnPlan = %v for the host's own key", err)
	}
}

func testServer(t *testing.T) *rendezvous.Server {
	t.Helper()
	srv := rendezvous.NewServer()
	if err := srv.Start("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { srv.Close() })
	return srv
}

// The head answers members' prompts over its relayed stream: HTTP runs
// inside the encryption, served by net/http as it is on the head.
func TestTheInterfaceIsServedOverTheRelay(t *testing.T) {
	srv := testServer(t)
	host, member := keyedPair(t, srv.Addr())
	ln := host.Listen(StreamHTTP)
	defer ln.Close()
	go func() {
		_ = http.Serve(ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.WriteString(w, "answered by the head")
		}))
	}()

	p, err := ServeRelayed("127.0.0.1:0", host.PeerID(), func(ctx context.Context) (net.Conn, error) {
		return member.Dial(host.PeerID(), StreamHTTP, 5*time.Second)
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	resp, err := http.Get("http://" + p.Addr() + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || string(b) != "answered by the head" {
		t.Fatalf("got %d %q through the member", resp.StatusCode, b)
	}
}

// A stream opened under one name is not accepted under another.
func TestAStreamIsOnlyAcceptedUnderItsOwnName(t *testing.T) {
	if protocolOf(StreamRing) == protocolOf(StreamPunch) || protocolOf(StreamHTTP) != "http/1.1" {
		t.Fatal("streams do not negotiate distinct protocols")
	}
}

// A member's requests share a relayed stream to the head rather than each
// opening one: a new stream costs pairing at the rendezvous and a handshake
// before the request leaves, and every chat a member sends came this way.
func TestAMembersRequestsShareAStreamToTheHead(t *testing.T) {
	srv := testServer(t)
	host, member := keyedPair(t, srv.Addr())

	ln := host.Listen(StreamHTTP)
	defer ln.Close()
	go func() {
		_ = http.Serve(ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.WriteString(w, "answered by the head")
		}))
	}()

	var dials atomic.Int32
	p, err := ServeRelayed("127.0.0.1:0", host.PeerID(), func(ctx context.Context) (net.Conn, error) {
		dials.Add(1)
		return member.Dial(host.PeerID(), StreamHTTP, 5*time.Second)
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	for i := range 3 {
		resp, err := http.Get("http://" + p.Addr() + "/v1/status")
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if string(b) != "answered by the head" {
			t.Fatalf("request %d got %q", i, b)
		}
	}
	if n := dials.Load(); n != 1 {
		t.Errorf("three requests opened %d streams to the head, want 1", n)
	}
}

package session

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"errors"
	"fmt"
	"log/slog"
	"math/big"
	"net"
	"strings"
	"sync"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
)

// Relayed streams, encrypted.
//
// Where two machines cannot reach each other directly, everything between
// them passes through the rendezvous: prompts and replies on their way to the
// head, the activations the ring carries, the plan, the roll-calls. Direct
// paths have always been TLS; a relayed stream was the bytes themselves, which
// whoever runs the rendezvous, or can watch its network, could read.
//
// So every stream a session opens through the rendezvous is TLS 1.3, and both
// ends prove they hold the key the session knows them by. Each machine makes
// its key when it starts and publishes its fingerprint in the capability it
// joins with; the host learns members' keys as they join, and everyone learns
// everyone's from the plan.
//
// A member cannot know its host's key before the plan arrives, since nothing
// from the host reaches it earlier, so the first key its host presents is
// trusted and every later stream from the host must present the same one, the
// plan included.
//
// What this defeats is reading: a relay that forwards bytes, and anyone on
// its network, see only ciphertext. What it does not defeat is a rendezvous
// that lies. The fingerprints themselves travel through it, and one that
// substituted its own could stand in the middle of every stream. Keys that
// reach members some other way, such as inside the session code, would close
// that; this does not claim to.

// protocolOf is what a stream's TLS negotiates, which names the stream as
// well as the protocol: a stream opened under one name cannot be accepted as
// another.
//
// The interface is HTTP, and says so. net/http closes a connection that
// negotiated a protocol it does not know rather than serve it, so anything
// else there would be a head that accepts every member's stream and answers
// none of them.
func protocolOf(stream string) string {
	if stream == StreamHTTP {
		return "http/1.1"
	}
	return "kafila-relay/1/" + stream
}

// handshakeTimeout bounds a TLS handshake on a stream that is already open:
// the far end is there, so a handshake that does not finish is a far end that
// will not.
const handshakeTimeout = 30 * time.Second

// Identity is the key a machine proves itself with on relayed streams.
type Identity struct {
	cert tls.Certificate

	// Fingerprint is a SHA-256 of the public key, base64url without padding,
	// the same form a direct path names its keys in.
	Fingerprint string
}

// NewIdentity makes a key for this process. It lasts as long as the process
// does, which is as long as the sessions it takes part in.
func NewIdentity() (*Identity, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, fmt.Errorf("session: generate a key: %w", err)
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 128))
	if err != nil {
		return nil, fmt.Errorf("session: serial: %w", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: "kafila-session-member"},
		// Clocks on people's computers disagree, and a certificate the far end
		// thinks is not valid yet fails like a network fault.
		NotBefore:   time.Now().Add(-24 * time.Hour),
		NotAfter:    time.Now().Add(30 * 24 * time.Hour),
		KeyUsage:    x509.KeyUsageDigitalSignature,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		return nil, fmt.Errorf("session: self-sign: %w", err)
	}
	fp, err := fingerprintOf(der)
	if err != nil {
		return nil, err
	}
	return &Identity{cert: tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}, Fingerprint: fp}, nil
}

// fingerprintOf names the key in a certificate.
func fingerprintOf(der []byte) (string, error) {
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		return "", fmt.Errorf("session: unreadable certificate: %w", err)
	}
	spki, err := x509.MarshalPKIXPublicKey(cert.PublicKey)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(spki)
	return base64.RawURLEncoding.EncodeToString(sum[:]), nil
}

func presented(raw [][]byte) (string, error) {
	if len(raw) == 0 {
		return "", errors.New("session: the far end presented no certificate")
	}
	return fingerprintOf(raw[0])
}

// ErrUnknownKey is a relayed stream whose far end did not prove a key this
// session knows.
var ErrUnknownKey = errors.New("session: the far end is not a machine in this session")

// Relay is the rendezvous as a session uses it: streams between machines,
// every one encrypted and authenticated (see above).
type Relay struct {
	rv *rendezvous.Session
	id *Identity

	mu   sync.Mutex
	keys map[string]string // peer id to fingerprint
	host string            // the host's fingerprint, as a member first saw it

	// lines are the streams a host keeps open to call each member's roll on
	// (see ask).
	lines presenceLines
}

// NewRelay is rv, with streams proven by id.
func NewRelay(rv *rendezvous.Session, id *Identity) *Relay {
	return &Relay{rv: rv, id: id, keys: map[string]string{}}
}

// Session is the rendezvous session underneath, for what is not a stream.
func (r *Relay) Session() *rendezvous.Session { return r.rv }

// PeerID is this machine's name at the rendezvous.
func (r *Relay) PeerID() string { return r.rv.PeerID }

// Key is the fingerprint this machine proves itself with.
func (r *Relay) Key() string { return r.id.Fingerprint }

// Learn records the key a peer proves itself with.
func (r *Relay) Learn(peer, fingerprint string) {
	if peer == "" || fingerprint == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.keys[peer] = fingerprint
}

// LearnPlan records every key in plan. A member that has already trusted a
// host refuses a plan in which the host proves a different key: whoever sent
// it is not the host this member has been talking to.
func (r *Relay) LearnPlan(plan Plan) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, m := range append(append([]Member{}, plan.Members...), plan.Observers...) {
		fp := m.Capability.Identity
		if m.PeerID == "" || fp == "" {
			continue
		}
		if m.ID == 0 && r.host != "" && r.host != fp && m.PeerID != r.rv.PeerID {
			return fmt.Errorf("%w: the plan names a host key other than the one the host proved", ErrUnknownKey)
		}
		r.keys[m.PeerID] = fp
	}
	return nil
}

// Dial opens an encrypted stream to peer, which must prove the key the
// session knows it by.
func (r *Relay) Dial(peer, stream string, timeout time.Duration) (net.Conn, error) {
	r.mu.Lock()
	want, ok := r.keys[peer]
	r.mu.Unlock()
	if !ok {
		// Refused rather than sent in the clear.
		return nil, fmt.Errorf("session: no key for %s, so nothing can be sent to it", peer)
	}
	raw, err := r.rv.DialStream(peer, stream, timeout)
	if err != nil {
		return nil, err
	}
	proto := protocolOf(stream)
	conn := tls.Client(raw, &tls.Config{
		Certificates:       []tls.Certificate{r.id.cert},
		NextProtos:         []string{proto},
		MinVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true, // there is no authority here; the key is checked below
		VerifyPeerCertificate: func(raw [][]byte, _ [][]*x509.Certificate) error {
			got, err := presented(raw)
			if err != nil {
				return err
			}
			if got != want {
				return fmt.Errorf("%w: %s answered as %s", ErrUnknownKey, peer, got)
			}
			return nil
		},
	})
	if err := handshake(conn); err != nil {
		raw.Close()
		return nil, fmt.Errorf("session: secure the stream to %s: %w", peer, err)
	}
	if got := conn.ConnectionState().NegotiatedProtocol; got != proto {
		conn.Close()
		return nil, fmt.Errorf("session: %s answered %s as %q", peer, stream, got)
	}
	return conn, nil
}

// Listen accepts encrypted streams opened to this machine under stream, from
// machines that prove a key the session knows. On the streams a host opens to
// a member before the plan, the first key the host proves is trusted.
func (r *Relay) Listen(stream string) net.Listener {
	// The probe request is, like the roll-call and the plan, a stream the host
	// opens to a member that may not have heard its key yet.
	trustFirst := stream == StreamPresence || stream == StreamSession || stream == StreamProbe
	l := &relayListener{
		inner: r.rv.ListenStream(stream),
		conns: make(chan net.Conn),
		done:  make(chan struct{}),
	}
	cfg := &tls.Config{
		Certificates: []tls.Certificate{r.id.cert},
		NextProtos:   []string{protocolOf(stream)},
		MinVersion:   tls.VersionTLS13,
		ClientAuth:   tls.RequireAnyClientCert,
		VerifyPeerCertificate: func(raw [][]byte, _ [][]*x509.Certificate) error {
			got, err := presented(raw)
			if err != nil {
				return err
			}
			return r.admit(got, trustFirst)
		},
	}
	go l.pump(cfg)
	return l
}

// admit decides whether a machine proving fp may open a stream here.
func (r *Relay) admit(fp string, trustFirst bool) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, known := range r.keys {
		if known == fp {
			return nil
		}
	}
	switch {
	case fp == r.host:
		return nil
	case trustFirst && r.host == "":
		r.host = fp
		return nil
	}
	return fmt.Errorf("%w: %s", ErrUnknownKey, fp)
}

// Transport is stream as a ring transport: encrypted, dialled by peer.
func (r *Relay) Transport(stream string) *RelayTransport {
	return &RelayTransport{r: r, stream: stream}
}

// RelayTransport is one of a relay's streams, in the shape a ring dials and
// listens on.
type RelayTransport struct {
	r      *Relay
	stream string

	// dial is one attempt; nil is the relay's own (a test stands in for it).
	dial func(peer string, timeout time.Duration) (net.Conn, error)
}

func (t *RelayTransport) Listen() (net.Listener, error) { return t.r.Listen(t.stream), nil }

// Dial waits up to timeout for peer to accept.
//
// The rendezvous pairs a dial with an accept for ten minutes at most, and
// then answers that nobody accepted. A ring's link is given longer, since a
// peer still fetching its share over a slow link is not a peer that has gone:
// a head whose next machine was downloading at a megabyte a second was told
// nobody accepted, took its link for broken, and ended a group of five. So a
// dial nobody has accepted yet is made again until timeout is spent.
func (t *RelayTransport) Dial(peer string, timeout time.Duration) (net.Conn, error) {
	dial := t.dial
	if dial == nil {
		dial = func(peer string, timeout time.Duration) (net.Conn, error) {
			return t.r.Dial(peer, t.stream, timeout)
		}
	}
	deadline := time.Now().Add(timeout)
	for {
		conn, err := dial(peer, time.Until(deadline))
		if err == nil || !unanswered(err) || time.Until(deadline) < time.Second {
			return conn, err
		}
		slog.Info("ring: the next machine has not accepted yet; still waiting",
			"peer", peer, "left", time.Until(deadline).Round(time.Second))
	}
}

// unanswered is the rendezvous saying a dial waited its whole time and nobody
// accepted it, which says nothing of whether the peer is still there.
func unanswered(err error) bool {
	return err != nil && strings.Contains(err.Error(), "nobody accepted")
}

func handshake(conn *tls.Conn) error {
	ctx, cancel := context.WithTimeout(context.Background(), handshakeTimeout)
	defer cancel()
	return conn.HandshakeContext(ctx)
}

// relayListener hands over streams once their handshakes have finished. Each
// handshake runs on its own, so one far end that stalls holds up nobody else.
type relayListener struct {
	inner net.Listener
	conns chan net.Conn
	done  chan struct{}
	once  sync.Once
}

func (l *relayListener) pump(cfg *tls.Config) {
	for {
		raw, err := l.inner.Accept()
		if err != nil {
			l.Close()
			return
		}
		go func() {
			conn := tls.Server(raw, cfg)
			if err := handshake(conn); err != nil {
				// A dial the far end gave up on, paired with this accept and
				// arriving closed, lands here too; neither is worth more
				// than a line in the debug log.
				raw.Close()
				return
			}
			select {
			case l.conns <- conn:
			case <-l.done:
				conn.Close()
			}
		}()
	}
}

func (l *relayListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.done:
		return nil, net.ErrClosed
	}
}

func (l *relayListener) Close() error {
	l.once.Do(func() {
		close(l.done)
		l.inner.Close()
	})
	return nil
}

func (l *relayListener) Addr() net.Addr { return l.inner.Addr() }

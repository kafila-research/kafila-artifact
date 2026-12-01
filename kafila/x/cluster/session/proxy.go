package session

import (
	"context"
	"fmt"
	"log"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"time"
)

// Proxy gives a member the same endpoint the host has.
//
// Only the head can answer a prompt: it owns the embedding, the output
// projection and the sampler, so it is the one node that turns tokens into
// tokens. But a member whose only way to use the session is to know the host's
// address and type it somewhere is not a member of anything — it is a machine
// lending out its GPU.
//
// So a member serves the runner's interface locally and forwards it. Everything
// is proxied, not just completions: the console reads the topology and the span
// stream from its own origin, so proxying the lot gives a member the whole view
// at its own address without the page having to know it is not the host.
type Proxy struct {
	srv *http.Server
	ln  net.Listener
}

// Serve starts the proxy on listen, forwarding to the session's head at an
// address this machine can dial.
func Serve(listen, headAddr string) (*Proxy, error) {
	if headAddr == "" {
		return nil, fmt.Errorf("session: no head address to proxy to")
	}
	target, err := url.Parse("http://" + headAddr)
	if err != nil {
		return nil, fmt.Errorf("session: head address %q: %w", headAddr, err)
	}
	return serve(listen, target, headAddr, nil)
}

// ServeRelayed starts the proxy on listen, reaching the head through dial.
//
// It exists because the address in the plan is the one thing a member behind
// NAT cannot use. Every other part of the session already gave up on addresses
// and asks the rendezvous to pair it with a peer; this does the same, and hands
// the resulting stream to the same reverse proxy. The head serves the interface
// over that stream exactly as it serves it over a socket, so nothing on either
// side has to know which it is.
//
// Without this a member is not in the session it is holding a shard for — it
// lends out a GPU and prompts somewhere else, which is not membership.
func ServeRelayed(listen, head string, dial func(ctx context.Context) (net.Conn, error)) (*Proxy, error) {
	if dial == nil {
		return nil, fmt.Errorf("session: no way to reach the head")
	}
	// The host in this URL is never resolved: the transport below ignores the
	// address it is given and asks the rendezvous instead. It has to parse, and
	// it has to be stable, because it is what the proxy writes into the Host
	// header.
	target, _ := url.Parse("http://head.session.local")
	return serve(listen, target, head, &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dial(ctx)
		},
		// Streams are kept for the next request. A member's every chat is on
		// this path, and a new stream each time cost a connection to the
		// rendezvous, pairing there and a handshake, a few round trips across
		// it before the request had left; a kept one is an already-paired
		// stream, and the head goes on parking its accepts regardless. Kept
		// briefly, since a relayed connection idle for long is the kind a NAT
		// or middlebox drops without saying.
		MaxIdleConnsPerHost: 4,
		IdleConnTimeout:     60 * time.Second,
	})
}

func serve(listen string, target *url.URL, head string, rt http.RoundTripper) (*Proxy, error) {
	ln, err := net.Listen("tcp", listen)
	if err != nil {
		return nil, fmt.Errorf("session: listen on %s: %w", listen, err)
	}

	rp := httputil.NewSingleHostReverseProxy(target)
	if rt != nil {
		rp.Transport = rt
	}

	// Completions arrive as a line per token and the span stream never ends;
	// both are useless batched. A negative interval flushes each write straight
	// through, which is what makes a proxied console update as things happen
	// rather than when a buffer happens to fill.
	rp.FlushInterval = -1

	// A reply cut off part way is not an error the handler below sees: the
	// proxy logs it and drops the connection, which the member's model server
	// reports only as an unexpected end. Logged here, with the head, it says
	// what cut it.
	rp.ErrorLog = log.New(&proxyLog{head: head}, "", 0)

	rp.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		// The head is another machine, and it can go away. Say which machine
		// and that it is the head, because from here it looks like the local
		// endpoint failing.
		slog.Error("session: proxy to head failed", "head", head, "path", r.URL.Path, "error", err)
		http.Error(w, fmt.Sprintf("session host %s is unreachable: %v", head, err), http.StatusBadGateway)
	}

	p := &Proxy{ln: ln, srv: &http.Server{Handler: rp}}
	go func() {
		if err := p.srv.Serve(ln); err != nil && err != http.ErrServerClosed {
			slog.Error("session: member endpoint stopped", "error", err)
		}
	}()

	slog.Info("member endpoint ready", "address", ln.Addr(), "head", head)
	return p, nil
}

// Addr is where this member answers.
func (p *Proxy) Addr() string { return p.ln.Addr().String() }

// Close stops serving.
func (p *Proxy) Close() error {
	if p.srv == nil {
		return nil
	}
	return p.srv.Close()
}

// proxyLog is the reverse proxy's own log, at Warn, naming the head.
type proxyLog struct{ head string }

func (l *proxyLog) Write(b []byte) (int, error) {
	slog.Warn("session: proxy to head", "head", l.head, "detail", strings.TrimSpace(string(b)))
	return len(b), nil
}

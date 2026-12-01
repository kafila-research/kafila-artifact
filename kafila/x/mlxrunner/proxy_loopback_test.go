package mlxrunner

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
)

// A member offers the head's interface on its own loopback only: it answers
// prompts, and offering it to the member's network would offer the session
// to anyone on that network.
func TestMemberProxyListensOnLoopbackOnly(t *testing.T) {
	head := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))
	defer head.Close()

	proxy, err := proxyToHead(nil, nil, session.Plan{ServeAddr: strings.TrimPrefix(head.URL, "http://")}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer proxy.Close()

	if !strings.HasPrefix(proxy.Addr(), "127.0.0.1:") {
		t.Fatalf("the proxy listens on %s, want loopback", proxy.Addr())
	}
	resp, err := http.Get("http://" + proxy.Addr() + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("status = %d through the proxy", resp.StatusCode)
	}
}

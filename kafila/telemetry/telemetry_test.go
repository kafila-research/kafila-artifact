package telemetry

import (
	"context"
	"log/slog"
	"strings"
	"sync"
	"testing"
)

// Nothing is sent unless an endpoint is configured, and KAFILA_TELEMETRY=0
// turns it off even then.
func TestOffUnlessConfigured(t *testing.T) {
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
	t.Setenv("OTEL_EXPORTER_OTLP_HEADERS", "")
	if _, ok := Enabled(); ok {
		t.Fatal("enabled with nothing configured")
	}
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://example.invalid/otlp")
	if _, ok := Enabled(); !ok {
		t.Fatal("not enabled with an endpoint")
	}
	t.Setenv("KAFILA_TELEMETRY", "0")
	if _, ok := Enabled(); ok {
		t.Fatal("enabled though turned off")
	}
	if env := Env(); len(env) != 1 || env[0] != "KAFILA_TELEMETRY=0" {
		t.Errorf("a child of a process with telemetry off gets %v", env)
	}
}

// A runner started by the app gets the app's endpoint and headers, intact,
// including a header value with a space in it.
func TestAChildGetsTheSameEndpoint(t *testing.T) {
	t.Setenv("KAFILA_TELEMETRY", "")
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
	t.Setenv("OTEL_EXPORTER_OTLP_HEADERS", "")
	t.Setenv("KAFILA_INSTALL_ID", "abc123")
	restore := Endpoint
	Endpoint, Headers = "https://example.invalid/otlp", "Authorization=Basic dXNlcjp0b2tlbg=="
	t.Cleanup(func() { Endpoint, Headers = restore, "" })

	child := map[string]string{}
	for _, kv := range Env() {
		k, v, _ := strings.Cut(kv, "=")
		child[k] = v
	}
	if child["OTEL_EXPORTER_OTLP_ENDPOINT"] != Endpoint || child["KAFILA_INSTALL_ID"] != "abc123" {
		t.Fatalf("child env %v", child)
	}
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", child["OTEL_EXPORTER_OTLP_ENDPOINT"])
	t.Setenv("OTEL_EXPORTER_OTLP_HEADERS", child["OTEL_EXPORTER_OTLP_HEADERS"])
	cfg, ok := Enabled()
	if !ok || cfg.Headers["Authorization"] != "Basic dXNlcjp0b2tlbg==" {
		t.Fatalf("the child reads %+v", cfg)
	}
}

// capture is a slog handler that keeps what it is handed.
type capture struct {
	mu      sync.Mutex
	records []slog.Record
	min     slog.Level
}

func (c *capture) Enabled(_ context.Context, l slog.Level) bool { return l >= c.min }
func (c *capture) Handle(_ context.Context, r slog.Record) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.records = append(c.records, r)
	return nil
}
func (c *capture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *capture) WithGroup(string) slog.Handler      { return c }

func attrsOf(r slog.Record) map[string]string {
	out := map[string]string{}
	r.Attrs(func(a slog.Attr) bool { out[a.Key] = a.Value.String(); return true })
	return out
}

// Records go to the local log as before; Info and above are also exported,
// labelled with what is known about the machine, and debug never is.
func TestInfoIsExportedWithLabelsAndDebugIsNot(t *testing.T) {
	local, remote := &capture{min: slog.LevelDebug}, &capture{}
	log := slog.New(&fanout{local: local, remote: remote})
	Annotate("kafila.code", "abcd2345")
	t.Cleanup(func() { state.Lock(); state.attrs = nil; state.Unlock() })

	log.Debug("detail")
	log.Info("request served", "generated_tokens", 42)
	log.Warn("something")

	if len(local.records) != 3 {
		t.Fatalf("the local log has %d records, want all 3", len(local.records))
	}
	if len(remote.records) != 2 {
		t.Fatalf("%d records exported, want the info and the warning", len(remote.records))
	}
	got := attrsOf(remote.records[0])
	if got["generated_tokens"] != "42" || got["kafila.code"] != "abcd2345" {
		t.Errorf("exported %v", got)
	}
	if _, labelled := attrsOf(local.records[1])["kafila.code"]; labelled {
		t.Error("the local log was labelled too; it should read as before")
	}
}

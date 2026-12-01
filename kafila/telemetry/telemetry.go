// Package telemetry sends what Kafila already logs to an OpenTelemetry
// endpoint, so that a test across people's own machines can be studied after
// the fact without asking anyone for their log files.
//
// It adds nothing to what is logged: every record at Info and above that a
// process writes through log/slog is also exported as an OpenTelemetry log
// record, with the same message and attributes, labelled with what is known
// about the machine and the group it is in (Annotate). Debug and trace records
// are never exported. Nothing logged at Info carries the text of a prompt or a
// reply, only counts and timings, and that is the line this keeps to.
//
// It is off unless an endpoint is configured: from the environment
// (OTEL_EXPORTER_OTLP_ENDPOINT and OTEL_EXPORTER_OTLP_HEADERS, as any
// OpenTelemetry SDK reads them), or from values stamped into the build
// (Endpoint and Headers). KAFILA_TELEMETRY=0 turns it off either way.
package telemetry

import (
	"cmp"
	"context"
	"fmt"
	"log/slog"
	"net/url"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"

	"go.opentelemetry.io/contrib/bridges/otelslog"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlplog/otlploghttp"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	"go.opentelemetry.io/otel/sdk/resource"
)

// Endpoint and Headers are the OTLP endpoint and headers an alpha build sends
// to, stamped at build time with -X; empty in an ordinary build.
var (
	Endpoint = ""
	Headers  = ""
)

// exportEvery is how often buffered records are sent. Short, because a runner
// is often ended by its parent rather than left to finish.
const exportEvery = time.Second

var state struct {
	sync.Mutex
	provider *sdklog.LoggerProvider
	attrs    map[string]slog.Attr
}

// Config is where to send records, as Enabled found it.
type Config struct {
	Endpoint string
	Headers  map[string]string
}

// Enabled reports whether telemetry is configured for this process, and where
// it would send.
func Enabled() (Config, bool) {
	if os.Getenv("KAFILA_TELEMETRY") == "0" {
		return Config{}, false
	}
	endpoint := cmp.Or(os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT"), Endpoint)
	headers := cmp.Or(os.Getenv("OTEL_EXPORTER_OTLP_HEADERS"), Headers)
	if endpoint == "" {
		return Config{}, false
	}
	return Config{Endpoint: endpoint, Headers: parseHeaders(headers)}, true
}

// Env is the environment a child process needs to send telemetry as this one
// does, so that a runner started by the app reports under the same install.
func Env() []string {
	cfg, ok := Enabled()
	if !ok {
		return []string{"KAFILA_TELEMETRY=0"}
	}
	var pairs []string
	for k, v := range cfg.Headers {
		pairs = append(pairs, k+"="+url.PathEscape(v))
	}
	env := []string{
		"OTEL_EXPORTER_OTLP_ENDPOINT=" + cfg.Endpoint,
		"OTEL_EXPORTER_OTLP_HEADERS=" + strings.Join(pairs, ","),
	}
	if id := os.Getenv("KAFILA_INSTALL_ID"); id != "" {
		env = append(env, "KAFILA_INSTALL_ID="+id)
	}
	return env
}

// parseHeaders reads OTEL_EXPORTER_OTLP_HEADERS: comma-separated key=value
// pairs whose values may be percent-encoded.
func parseHeaders(s string) map[string]string {
	out := map[string]string{}
	for _, pair := range strings.Split(s, ",") {
		k, v, ok := strings.Cut(strings.TrimSpace(pair), "=")
		if !ok || k == "" {
			continue
		}
		if decoded, err := url.PathUnescape(v); err == nil {
			v = decoded
		}
		out[strings.TrimSpace(k)] = strings.TrimSpace(v)
	}
	return out
}

// Start wraps handler so that records at Info and above are also exported,
// as service, if telemetry is configured; otherwise it returns handler as it
// is. version is the build's version. Call Shutdown before the process exits.
func Start(service, version string, handler slog.Handler) slog.Handler {
	cfg, ok := Enabled()
	if !ok {
		return handler
	}
	exporter, err := otlploghttp.New(context.Background(),
		otlploghttp.WithEndpointURL(strings.TrimSuffix(cfg.Endpoint, "/")+"/v1/logs"),
		otlploghttp.WithHeaders(cfg.Headers),
		otlploghttp.WithTimeout(10*time.Second))
	if err != nil {
		// Telemetry is never a reason for the program not to run.
		fmt.Fprintf(os.Stderr, "telemetry: not exporting: %v\n", err)
		return handler
	}
	res, _ := resource.Merge(resource.Default(), resource.NewSchemaless(
		attribute.String("service.name", service),
		attribute.String("service.version", version),
		attribute.String("os.type", runtime.GOOS),
		attribute.String("host.arch", runtime.GOARCH),
		attribute.String("kafila.install_id", os.Getenv("KAFILA_INSTALL_ID")),
	))
	provider := sdklog.NewLoggerProvider(
		sdklog.WithResource(res),
		sdklog.WithProcessor(sdklog.NewBatchProcessor(exporter, sdklog.WithExportInterval(exportEvery))),
	)
	state.Lock()
	state.provider = provider
	state.Unlock()
	return &fanout{
		local:  handler,
		remote: otelslog.NewHandler("kafila", otelslog.WithLoggerProvider(provider)),
	}
}

// Annotate labels every record exported from now on with key and value: what
// becomes known about this machine and its group as it runs, such as the
// group's code, this machine's role, or the model it serves.
func Annotate(key string, value any) {
	state.Lock()
	defer state.Unlock()
	if state.attrs == nil {
		state.attrs = map[string]slog.Attr{}
	}
	state.attrs[key] = slog.Any(key, value)
}

func annotations() []slog.Attr {
	state.Lock()
	defer state.Unlock()
	out := make([]slog.Attr, 0, len(state.attrs))
	for _, a := range state.attrs {
		out = append(out, a)
	}
	return out
}

// Shutdown sends what is buffered, waiting at most timeout.
func Shutdown(timeout time.Duration) {
	state.Lock()
	provider := state.provider
	state.provider = nil
	state.Unlock()
	if provider == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	_ = provider.Shutdown(ctx)
}

// fanout hands every record to the local handler, as before, and records at
// Info and above to the exporter too, with the annotations added.
type fanout struct {
	local, remote slog.Handler
}

func (f *fanout) Enabled(ctx context.Context, level slog.Level) bool {
	return f.local.Enabled(ctx, level) || level >= slog.LevelInfo
}

func (f *fanout) Handle(ctx context.Context, r slog.Record) error {
	var err error
	if f.local.Enabled(ctx, r.Level) {
		err = f.local.Handle(ctx, r)
	}
	if r.Level >= slog.LevelInfo {
		exported := r.Clone()
		exported.AddAttrs(annotations()...)
		_ = f.remote.Handle(ctx, exported)
	}
	return err
}

func (f *fanout) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &fanout{local: f.local.WithAttrs(attrs), remote: f.remote.WithAttrs(attrs)}
}

func (f *fanout) WithGroup(name string) slog.Handler {
	return &fanout{local: f.local.WithGroup(name), remote: f.remote.WithGroup(name)}
}

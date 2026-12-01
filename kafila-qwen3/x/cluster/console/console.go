// Package console serves the operations dashboard.
//
// Everything the page needs to run ships inside the binary: the HTML, Leaflet,
// and a coastline outline. Only map tiles come from the network, and the page
// falls back to the embedded outline when they do not arrive. That division is
// deliberate — the console is served by a laptop that may be presenting from a
// room with bad wifi, and the failure that matters is the one that takes the
// centre of the screen with it.
//
// It reads two things from the head: the topology, once, and the span stream,
// continuously. Both come from the same source the benchmark reads. A dashboard
// fed by its own separately-derived numbers would eventually disagree with the
// measured ones, and the disagreement would stay invisible until someone chased
// a discrepancy that had been on screen for weeks.
package console

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"time"

	"github.com/ollama/ollama/x/cluster/trace"
)

//go:embed console.html
var page []byte

// Leaflet 1.9.4, BSD-2-Clause, vendored rather than loaded from a CDN.
//
// The map plots in latitude and longitude and zooms into real tiles, which a
// baked outline cannot do: Natural Earth 110m has no borders and no place
// names, so zooming into it reveals nothing. Leaflet does the projection, so
// the page never converts a coordinate itself.
//
//go:embed lib/leaflet.js
var leafletJS []byte

//go:embed lib/leaflet.css
var leafletCSS []byte

// Natural Earth 110m land outline, public domain, simplified in degrees by
// scripts/build_worldmap.py. It carries latitude and longitude, not pixels:
// Leaflet projects it like anything else.
//
// It is the fallback basemap. When tiles fail to load the page draws this
// instead, so a dead network costs detail rather than the whole map.
//
//go:embed land.geojson
var land []byte

// Register adds the dashboard and its event stream to a mux.
//
// The topology handler is supplied by the caller because only the head knows
// the pipeline's shape; everything else here is presentation.
func Register(mux *http.ServeMux, b *trace.Broadcaster, topology http.HandlerFunc) {
	// "{$}" anchors to the exact root. A bare "GET /" is a wildcard that
	// conflicts with the runner's method-less routes, and Go rejects the
	// ambiguity at registration rather than resolving it silently.
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(page)
	})

	asset := func(contentType string, body []byte) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", contentType)
			w.Header().Set("Cache-Control", "public, max-age=86400")
			_, _ = w.Write(body)
		}
	}

	mux.HandleFunc("GET /assets/config.json", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		_ = json.NewEncoder(w).Encode(mapConfig())
	})

	mux.HandleFunc("GET /assets/land.geojson", asset("application/geo+json", land))
	mux.HandleFunc("GET /assets/leaflet.js", asset("text/javascript; charset=utf-8", leafletJS))
	mux.HandleFunc("GET /assets/leaflet.css", asset("text/css; charset=utf-8", leafletCSS))

	mux.HandleFunc("GET /v1/topology", topology)
	mux.HandleFunc("GET /v1/events", eventStream(b))
}

// The basemap this project's own key buys.
//
// It is in the source because it is not a secret: a browser fetches tiles with
// it in the URL, so anyone using the console can read it from their own network
// tab. Writing it here rather than asking every user to register means the
// console has a map the moment it is built, which is the whole point of
// shipping a dashboard.
//
// Note "key" and not "api_key" — the other spelling returns 200 with "API KEY
// REQUIRED" drawn on the tile rather than an error, so getting it wrong looks
// exactly like having no key at all.
const (
	defaultTiles = "https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}{r}.png" +
		"?key=cb1_2bok_1_5c10eedab93f015adcb85566"

	defaultCredit = `&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>` +
		` &middot; &copy; <a href="https://carto.com/attributions">CARTO</a>`
)

// mapConfig is what the page needs to draw a basemap, or the absence of it.
//
// The URL is served to the page rather than baked into it so that it can be
// replaced without a rebuild: KAFILA_MAP_TILES takes a whole URL template, key
// and all, so changing provider or rotating a key needs no code. Its credit
// comes with it, because attribution belongs to whoever's tiles are on screen.
//
// Setting it to "none" is a supported state, not a broken one: the page draws
// the embedded coastline, which needs no network and cannot be revoked.
func mapConfig() map[string]string {
	tiles, credit := os.Getenv("KAFILA_MAP_TILES"), os.Getenv("KAFILA_MAP_CREDIT")
	switch {
	case tiles == "none":
		tiles, credit = "", ""
	case tiles == "":
		tiles, credit = defaultTiles, defaultCredit
	}
	return map[string]string{"tiles": tiles, "credit": credit}
}

// eventStream serves the span stream as Server-Sent Events.
//
// Events are forwarded as they are recorded, which during decode is a few
// hundred a second. The handler flushes each one rather than letting the writer
// buffer: a dashboard whose purpose is showing a token move through the
// pipeline is worthless if the movement arrives in batches.
func eventStream(b *trace.Broadcaster) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "streaming unsupported", http.StatusInternalServerError)
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Connection", "keep-alive")
		w.WriteHeader(http.StatusOK)

		events, release := b.Subscribe()
		defer release()

		// An opening comment makes the connection usable immediately rather
		// than when the first token happens to be generated.
		fmt.Fprint(w, ": connected\n\n")
		flusher.Flush()

		// Proxies and browsers drop a stream that goes quiet. An idle cluster
		// is the normal state between requests, so it has to say so.
		keepalive := time.NewTicker(15 * time.Second)
		defer keepalive.Stop()

		for {
			select {
			case <-r.Context().Done():
				return

			case line, open := <-events:
				if !open {
					return
				}
				// SSE frames are newline-delimited, and a span is one NDJSON
				// line, so it needs no escaping beyond trimming its own.
				fmt.Fprintf(w, "data: %s\n\n", trimNewline(line))
				flusher.Flush()

			case <-keepalive.C:
				fmt.Fprint(w, ": keepalive\n\n")
				flusher.Flush()
			}
		}
	}
}

func trimNewline(b []byte) []byte {
	for len(b) > 0 && (b[len(b)-1] == '\n' || b[len(b)-1] == '\r') {
		b = b[:len(b)-1]
	}
	return b
}

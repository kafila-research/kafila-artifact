// Command circuit reduces a session's span stream to what one token cost.
//
//	circuit < trace.ndjson
//
// End-to-end tokens a second says what a session delivered; it does not say
// why. The trace does: how long each stage computed for, which stage was the
// slowest -- that one is the ceiling, and is what the planner is trying to
// lower -- and how much of the round trip was not computing at all. That last
// figure is the network, and it is the quantity every claim about ordering and
// about concurrency turns on.
//
// # Requests are not pooled indiscriminately
//
// A session answers many prompts, and the two quantities here want different
// treatment. Per-token cost is a property of the ring, so decode hops pool
// across every request and more of them is better. Time to first token is a
// property of one request, so it is computed per request and then summarised
// across them -- summing would report a wait nobody experienced.
//
// An earlier version pooled both, and reported 31.6 seconds to first token for
// a session whose every answer began in under 2.6.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strconv"

	"github.com/ollama/ollama/x/cluster/trace"
)

func main() {
	byRequest, err := trace.Parse(os.Stdin)
	if err != nil {
		fmt.Fprintln(os.Stderr, "circuit:", err)
		os.Exit(1)
	}

	// Only the head records whole circuits; every other node sees its own stage
	// and nothing else. A request with circuit hops therefore came from the
	// head, and one without is either another node's view or the alignment
	// frame, which carries no work.
	type req struct {
		name string
		sum  *trace.Summary
	}
	var requests []req
	var all []trace.Hop
	for name, s := range byRequest {
		decode := 0
		for _, h := range s.Hops {
			if h.Phase == trace.PhaseDecode && len(h.Stages) > 0 {
				decode++
			}
		}
		if decode == 0 {
			continue
		}
		requests = append(requests, req{name, s})
		all = append(all, s.Hops...)
	}
	if len(requests) == 0 {
		fmt.Println("{}")
		return
	}
	// Numerically where the names are numbers, so request 10 follows request 9
	// rather than request 1. The order is what lets a reader separate the
	// sequential part of a session from the concurrent part that follows it.
	sort.Slice(requests, func(i, j int) bool {
		a, aerr := strconv.Atoi(requests[i].name)
		b, berr := strconv.Atoi(requests[j].name)
		if aerr == nil && berr == nil {
			return a < b
		}
		return requests[i].name < requests[j].name
	})

	// Per-token cost, pooled: every decode hop in the session is another
	// measurement of the same ring.
	c := trace.DecodeCircuit(all)

	stages := make([]map[string]any, 0, len(c.Stages))
	for _, s := range c.Stages {
		stages = append(stages, map[string]any{
			"node":       s.Node,
			"compute_ms": s.Compute.Seconds() * 1000,
			"p10_ms":     s.P10.Seconds() * 1000,
			"p90_ms":     s.P90.Seconds() * 1000,
			"tokens":     s.Tokens,
		})
	}

	// Time to first token, per request and then summarised. The median is the
	// headline and the range is published beside it, because the first request
	// of a session pays for caches and connections that later ones find warm --
	// a spread that a single number would hide.
	var (
		totals   []float64
		prefills []float64
		decodes  []float64
		chunks   int
		unsound  int
		series   []map[string]any
	)
	for _, r := range requests {
		ft := r.sum.FirstToken()
		if !ft.Sound() {
			unsound++
			continue
		}
		totals = append(totals, ft.Total.Seconds()*1000)
		prefills = append(prefills, ft.Prefill.Seconds()*1000)
		decodes = append(decodes, ft.Decode.Seconds()*1000)
		if ft.Chunks > chunks {
			chunks = ft.Chunks
		}
		// Published per request and in order, because a session is not one
		// population. A cell that measures concurrency serves its sequential
		// requests and then several at once, and a first token under load is a
		// different quantity from a first token alone -- around twice the
		// figure here. Medianing the two together produced a number that was
		// twice every other cell's and belonged to neither.
		series = append(series, map[string]any{
			"request": r.name,
			"ms":      ft.Total.Seconds() * 1000,
		})
	}

	// Bytes moved, and whether the instrumentation contradicted itself. A
	// non-zero inconsistency means a receiver claimed more time than the sender
	// saw end to end, which is a measurement fault rather than a slow network,
	// and any figure derived from that request should be distrusted.
	var bytes int64
	var inconsistent int
	for _, s := range byRequest {
		bytes += s.TotalHopBytes()
		inconsistent += s.InconsistentHops
	}

	out := map[string]any{
		"hops":            c.Hops,
		"requests":        len(requests),
		"circuit_ms":      c.Total.Seconds() * 1000,
		"compute_ms":      c.Compute.Seconds() * 1000,
		"in_flight_ms":    c.InFlight.Seconds() * 1000,
		"bottleneck_node": c.Bottleneck.Node,
		"bottleneck_ms":   c.Bottleneck.Compute.Seconds() * 1000,
		"per_user_tok_s":  c.PerUser(),
		"ceiling_tok_s":   c.Ceiling(),
		"stages":          stages,
		"hop_bytes":       bytes,
		"inconsistent":    inconsistent,

		// What a caller waited for before anything appeared, taken from the
		// session's own spans rather than from a client's stopwatch: a client
		// can only time the stream it received, which folds in its distance
		// from the head and cannot say where the time went.
		"ttft_ms":         med(totals),
		"ttft_prefill_ms": med(prefills),
		"ttft_decode_ms":  med(decodes),
		"ttft_min_ms":     first(totals),
		"ttft_max_ms":     last(totals),
		"ttft_requests":   len(totals),
		"prefill_chunks":  chunks,

		// Requests whose hops could not be shown to be a single wait. Non-zero
		// means the trace holds more than one session, which no summary here
		// can untangle -- see the O_TRUNC change in shardnode.go.
		"ttft_unsound": unsound,
		"ttft_series":  series,
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}

func med(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	return c[len(c)/2]
}

func first(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	return c[0]
}

func last(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	return c[len(c)-1]
}

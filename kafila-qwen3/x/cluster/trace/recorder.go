package trace

import (
	"encoding/json"
	"io"
	"sync"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// sink is the destination a family of recorders shares.
//
// Separated from Recorder because a node serves many requests and each one
// needs its own request name and its own clock, while all of them write to one
// file. Giving every recorder its own encoder over the same writer would let
// two requests interleave halfway through a line; sharing the encoder and the
// mutex means a span is written whole or not at all.
type sink struct {
	mu  sync.Mutex
	enc *json.Encoder
	err error
}

func (s *sink) write(v any) {
	if s == nil || s.enc == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.enc.Encode(v); err != nil && s.err == nil {
		s.err = err
	}
}

func (s *sink) Err() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.err
}

// Recorder collects spans for one request on one node and writes them as
// NDJSON.
//
// One line per span, one request per recorder: the same stream feeds the
// dashboard and the benchmark, so there is no second format to drift out of
// step with what is actually measured.
//
// A Recorder is safe for concurrent use. Its clock is captured at construction
// and every Offset is relative to that, so a recorder is only meaningful for
// the request it was made for. A long-lived caller serving many requests must
// derive one per request with For; reusing a single recorder makes every
// request's spans indistinguishable, which is not a cosmetic problem -- time to
// first token is the sum of one request's prefill hops, and a recorder shared
// by five requests reports five prefills added together as though a caller had
// waited for all of them.
type Recorder struct {
	request string
	node    string
	blocks  string

	out   *sink
	start time.Time

	mu  sync.Mutex
	seq int
}

// NewRecorder starts recording a request on a node. A nil writer discards
// everything, so instrumentation can stay unconditional at call sites.
func NewRecorder(w io.Writer, request, node string, blocks shard.Range) *Recorder {
	r := &Recorder{
		request: request,
		node:    node,
		start:   time.Now(),
	}
	if blocks.Len() > 0 {
		r.blocks = blocks.String()
	}
	if w != nil {
		r.out = &sink{enc: json.NewEncoder(w)}
	}
	return r
}

// For derives a recorder for one request, writing where this one writes.
//
// The derived recorder starts its own clock, so its Offsets are relative to
// when that request began rather than to when the node started. That is what
// makes an offset comparable between requests, and it is the reason this
// returns a new recorder rather than merely stamping a different name on the
// existing one.
//
// Deriving for the name this recorder already has returns it unchanged, so a
// caller that is already per-request pays nothing.
func (r *Recorder) For(request string) *Recorder {
	if r == nil {
		return nil
	}
	if request == "" || request == r.request {
		return r
	}
	return &Recorder{
		request: request,
		node:    r.node,
		blocks:  r.blocks,
		out:     r.out,
		start:   time.Now(),
	}
}

// Request is the name this recorder stamps on every span it writes.
func (r *Recorder) Request() string {
	if r == nil {
		return ""
	}
	return r.request
}

// Err reports the first write error, if any. Recording failures never
// interrupt inference; they surface here instead.
//
// The error belongs to the shared destination, so a recorder derived with For
// reports a sibling's write failure too -- which is right: they are the same
// file, and a trace with a hole in it is not more trustworthy for the hole
// having been made by another request.
func (r *Recorder) Err() error {
	if r == nil {
		return nil
	}
	return r.out.Err()
}

// Elapsed is time since the recorder was created, on this node's clock.
func (r *Recorder) Elapsed() time.Duration {
	if r == nil {
		return 0
	}
	return time.Since(r.start)
}

// Record emits one span of the given duration.
func (r *Recorder) Record(phase Phase, kind Kind, d time.Duration, opts ...Option) {
	if r == nil {
		return
	}

	s := Span{
		Request:  r.request,
		Node:     r.node,
		Phase:    phase,
		Kind:     kind,
		Token:    NoIndex,
		Chunk:    NoIndex,
		Blocks:   r.blocks,
		Duration: d,
	}
	for _, o := range opts {
		o(&s)
	}

	r.mu.Lock()
	s.Seq = r.seq
	r.seq++
	// Offset marks where the span ended, which is what the recorder can know
	// without the caller telling it when the work began.
	s.Offset = time.Since(r.start)
	r.mu.Unlock()

	r.out.write(s)
}

// Time measures fn and records a span for it. This is the form call sites
// should prefer: it cannot report a duration that was not actually measured.
func (r *Recorder) Time(phase Phase, kind Kind, fn func(), opts ...Option) time.Duration {
	if r == nil {
		fn()
		return 0
	}
	start := time.Now()
	fn()
	d := time.Since(start)
	r.Record(phase, kind, d, opts...)
	return d
}

// RecordHop emits a hop. The caller is responsible for having measured
// RoundTrip on its own clock and for setting Symmetric honestly.
func (r *Recorder) RecordHop(h Hop) {
	if r == nil {
		return
	}
	h.Request = r.request
	if h.From == "" {
		h.From = r.node
	}

	r.out.write(struct {
		Type string `json:"type"`
		Hop
	}{Type: "hop", Hop: h})
}

// Option adjusts a span before it is written.
type Option func(*Span)

// Token attaches a decode token index.
func Token(i int) Option { return func(s *Span) { s.Token = i } }

// Chunk attaches a prefill chunk index.
func Chunk(i int) Option { return func(s *Span) { s.Chunk = i } }

// Bytes attaches a payload size.
func Bytes(n int64) Option { return func(s *Span) { s.Bytes = n } }

// Note attaches a short human-readable detail.
func Note(text string) Option { return func(s *Span) { s.Note = text } }

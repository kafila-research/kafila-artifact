package mlxrunner

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"slices"
	"sort"
	"strconv"
	"time"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	sampler "github.com/ollama/ollama/x/mlxrunner/sample"
	"github.com/ollama/ollama/x/tokenizer"
)

// prefillChunkSize is how many prompt tokens go through the model at once.
//
// Settable while its effect is being measured. A chunk is the unit of time the
// GPU is held: other requests' decode tokens wait behind whichever chunk is
// running, so a large chunk is efficient for the prompt and punishing for
// everyone else.
func prefillChunkSize() int {
	if v := os.Getenv("OLLAMA_MLX_PREFILL_CHUNK"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 2 << 10
}

// Prepare tokenizes the prompt and validates it against the model's
// context length. It is safe to call from any goroutine. On success it
// populates request.Tokens and adjusts request.Options.NumPredict.
func (r *Runner) Prepare(request *Request) (err error) {
	if r.Model == nil {
		return errors.New("model not loaded")
	}

	// Launched first so the compile overlaps tokenization and media
	// preparation as well as prefill.
	grammar, err := r.grammarEngine.prepare(request.Format)
	if err != nil {
		return err
	}
	request.Grammar = grammar
	defer func() {
		if err != nil {
			request.Grammar.close()
			request.Grammar = nil
		}
	}()

	var tokens []int32
	var items []mediaItem
	if len(request.Media) == 0 {
		tokens = r.Tokenizer.Encode(request.Prompt, r.Tokenizer.AddBOS())
	} else {
		mm, ok := r.Model.(base.MediaModel)
		if !ok {
			kind := string(request.Media[0].Kind)
			if kind == "" {
				kind = "media"
			}
			return fmt.Errorf("this model does not support %s input", kind)
		}
		prepared, bound, err := r.expandMedia(mm, request.Prompt, request.Media)
		if err != nil {
			return err
		}
		tokens, items = prepared.Tokens, bound
		request.Layout = prepared.Layout
	}

	if len(tokens) == 0 {
		return errors.New("empty prompt")
	}

	if len(tokens) >= r.contextLength {
		return fmt.Errorf("input length (%d tokens) exceeds the context length this runner serves (%d tokens)", len(tokens), r.contextLength)
	}

	// Cap generation to stay within the model's context length
	maxGenerate := r.contextLength - len(tokens)
	if request.Options.NumPredict <= 0 {
		request.Options.NumPredict = maxGenerate
	} else {
		request.Options.NumPredict = min(request.Options.NumPredict, maxGenerate)
	}

	request.Tokens = tokens
	request.MediaItems = items
	return nil
}

// requestSlot is the only slot in a request's own sampler.
//
// Slots exist so one batched forward can sample several sequences at once. A
// request that owns its sampler needs exactly one.
const requestSlot = 0

func (r *Runner) TextGenerationPipeline(ctx context.Context, request Request) (err error) {
	// Said as it starts, as well as when it is served: a request that never
	// finishes its prompt would otherwise leave no record that it came.
	slog.Info("request started", "prompt_tokens", len(request.Tokens),
		"num_predict", request.Options.NumPredict, "in_flight", r.InFlight())

	_ = r.gpu(context.Background(), request.Sequence, func() error {
		mlx.ResetPeakMemory()
		return nil
	})

	defer func() {
		// Teardown runs on a context of its own: a cancelled request still has
		// to give its sampler slot and buffers back.
		_ = r.gpu(context.Background(), request.Sequence, func() error {
			request.sampler.Remove(requestSlot)
			mlx.Sweep()
			mlx.ClearCache()

			if slog.Default().Enabled(context.TODO(), logutil.LevelTrace) {
				mlx.LogArrays()
				r.cache.dumpTree()
			}
			slog.Info("peak memory", "size", mlx.PrettyBytes(mlx.PeakMemory()))
			mlx.Disown(request.Sequence)
			return nil
		})
	}()

	inputs := request.Tokens

	// A split model holds cache state on every node, and only this process's
	// share of it is visible here. Reuse across requests rewinds the caches
	// this process holds; the other nodes would go on appending, and from the
	// second prompt onward they attend over the previous one's keys. What comes
	// back is fluent and about the wrong subject.
	//
	// So a split model does not use the reuse trie. It keeps each request's
	// cache state on every node under the request's own sequence id, so a
	// request starts without disturbing anything else in flight, either empty
	// or, where it continues a conversation the runner kept, under that
	// conversation's id at the point where the two first differ: every node
	// rewinds to there as the first frame arrives (conversations). It used to
	// reset the whole world here, which was correct only because nothing else
	// could be running.
	//
	// The release goes round the ring, so it is deferred outside any hop for the
	// same reason Forward is called outside one.
	//
	// A model that can resume a request keeps this one's caches instead, for
	// the conversation's next turn (conversations), unless it failed: a frame
	// lost mid-ring leaves the nodes disagreeing about what they hold.
	var (
		session *cacheSession
		media   *requestMedia
		spec    *speculationSession
	)
	if dm, ok := r.Model.(base.Distributed); ok {
		defer func() {
			if r.conversations != nil && session != nil && len(request.MediaItems) == 0 &&
				(err == nil || ctx.Err() != nil) {
				r.conversations.park(request.Sequence, slices.Concat(inputs, session.outputs))
				return
			}
			if err := dm.Release(request.Sequence); err != nil {
				slog.Warn("could not release distributed cache state",
					"sequence", request.Sequence, "error", err)
			}
		}()
	}
	_, distributed := r.Model.(base.Distributed)
	if err := r.gpu(ctx, request.Sequence, func() error {
		if distributed {
			// Nothing here to reuse: this request's caches are on other
			// machines, under its own name, holding resumeAt tokens of its
			// prompt where it continues a kept conversation.
			session = newBareSession(request.Sequence, inputs)
			session.remaining = inputs[request.resumeAt:]
		} else {
			session = r.cache.begin(inputs, request.MediaItems)
			session.sequence = request.Sequence
		}
		media = r.openMedia(request)
		// Built before prefill so a drafter with draft caches follows the prompt
		// through prefill alongside the target.
		spec = r.spec.open(request, media.rowLayout())
		// The drafter is on this machine, so it learns the part of the prompt
		// the ring already holds without anything crossing a link.
		spec.adopt(inputs[:request.resumeAt])
		return nil
	}); err != nil {
		return err
	}
	defer func() {
		_ = r.gpu(context.Background(), request.Sequence, func() error {
			spec.close()
			media.close()
			session.close()
			return nil
		})
	}()
	caches := session.caches

	seed, position, promptEval, err := r.prefill(ctx, session, spec, media)
	if err != nil {
		return err
	}

	// Register the sampler after prefill completes.
	var expanded *mlx.Array
	if err := r.gpu(ctx, request.Sequence, func() error {
		request.sampler.Add(requestSlot, request.SamplerOpts, inputs)
		if spec == nil {
			expanded = seed.ExpandDims(-1)
		}
		return nil
	}); err != nil {
		return err
	}

	grammar, err := request.Grammar.resolve(ctx)
	if err != nil {
		return err
	}

	var d decoder
	if spec != nil {
		d = spec.decoder(seed, position, grammar)
	} else {
		d = r.pipelinedDecoder(request.Sequence, request.sampler, nil, caches, expanded, position, media.rowLayout(), grammar)
	}
	defer d.close()
	return r.decode(ctx, request, session, d, promptEval)
}

// prefill evaluates the prompt in chunks, leaving one token for decode to
// seed from, and schedules the prompt's periodic snapshots. It returns the
// seed token, the resume position, and the prompt-evaluation duration.
func (r *Runner) prefill(ctx context.Context, session *cacheSession, spec *speculationSession, media *requestMedia) (*mlx.Array, int, time.Duration, error) {
	start := time.Now()
	inputs := session.inputs
	tokens := session.remaining
	caches := session.caches
	prefillChunk := prefillChunkSize()

	// Request periodic snapshots during prefill and near the end of the
	// prompt so that long prompts can be partially restored and
	// thinking/generation can be retried without full reprocessing.
	const snapshotInterval = 8192
	var snapshotOffsets []int
	for offset := snapshotInterval; offset < len(inputs); offset += snapshotInterval {
		snapshotOffsets = append(snapshotOffsets, offset)
	}

	const preThinking = 4
	if end := len(inputs) - preThinking; end > 0 {
		snapshotOffsets = append(snapshotOffsets, end)
	}

	materializeCaches := func() {
		state := make([]*mlx.Array, 0, 2*len(caches))
		for _, c := range caches {
			if c == nil {
				continue
			}
			state = append(state, c.State()...)
		}
		if len(state) == 0 {
			return
		}
		mlx.Eval(state...)
	}

	session.schedulePrefillSnapshots(snapshotOffsets)

	total, processed := len(tokens), 0
	position := len(inputs) - len(tokens)
	// Free restored items' buffers now: on a full cache hit the loop never runs.
	media.release(position)

	// A split model sends the prompt in chunks its links carry in about a
	// quarter of a second each, a few in flight at once, so another request's
	// prompt waits for a chunk rather than this whole prompt
	// (base.PromptChunker). One chunk at a time, Forward, is the window of one
	// everything else uses.
	window := 1
	chunker, chunked := r.Model.(base.PromptChunker)
	if chunked && media == nil {
		window = chunker.PromptWindow()
		if os.Getenv("OLLAMA_MLX_PREFILL_CHUNK") == "" {
			prefillChunk = chunker.PromptChunk()
		}
	}

	// A chunk sent and not yet folded in: its tokens, where it starts, and the
	// wait for its hidden state.
	type sentChunk struct {
		ids      *mlx.Array
		manifest []batch.MediaItem
		position int
		n        int
		began    time.Time
		await    func() (*mlx.Array, *mlx.Array)
	}
	var inFlight []sentChunk
	folded := 0 // tokens whose chunks are back and reported to the drafter

	// fold waits for the oldest chunk and reports it to the drafter. It runs
	// on a context of its own: a chunk that went round is in every node's
	// caches whether or not the request still wants it, and the drafter has
	// to hear of it or its record leaves a gap.
	fold := func() error {
		c := inFlight[0]
		inFlight = inFlight[1:]
		_, auxHidden := c.await()
		if err := r.gpu(context.Background(), session.sequence, func() error {
			// Report to the drafter only after the chunk's eval: a draft flush
			// evaluates, and an eval before the sweep cannot free any buffer the
			// chunk's live handles retain — on media chunks, the whole vision tower.
			// c.ids has been pinned since it was built (below); this releases it.
			mlx.Pin(auxHidden)
			mlx.Sweep()
			materializeCaches()
			spec.committed(c.ids, auxHidden, c.position, c.manifest)
			mlx.Unpin(c.ids, auxHidden)
			// Released after committed so the drafter can capture rows its
			// deferred flush still embeds.
			media.release(c.position + c.n)
			mlx.ClearCache()
			return nil
		}); err != nil {
			return err
		}
		folded += c.n
		slog.Info("Prompt processing progress", "processed", folded, "total", total,
			"chunk_ms", time.Since(c.began).Milliseconds(), "chunk_tokens", c.n)
		logutil.TraceContext(ctx, "mlx prompt forward", "processed", folded, "total", total, "tokens", c.n, "memory", mlx.Memory{})
		return nil
	}
	drain := func() error {
		for len(inFlight) > 0 {
			if err := fold(); err != nil {
				return err
			}
		}
		return nil
	}

	for total-processed > 1 {
		if err := ctx.Err(); err != nil {
			// What was sent comes back first, so the drafter and every node
			// agree on where the prompt stopped.
			_ = drain()
			// Settle the drafter with the next prompt token so the caches
			// rest level with the recorded keys and a retry resumes exactly
			// where this prefill stopped.
			_ = r.gpu(context.Background(), session.sequence, func() error {
				spec.settle(mlx.FromValues(tokens[processed:processed+1], 1))
				return nil
			})
			return nil, 0, 0, err
		}

		n := min(prefillChunk, total-processed-1)
		n = media.extendChunk(position, n)

		// Building the chunk and encoding its media is GPU work; the forward
		// that follows takes the thread itself and, on a split model, waits on
		// the ring in between. So they are separate hops with the wait between
		// them, exactly as in decode.
		var (
			chunkIDs *mlx.Array
			manifest []batch.MediaItem
		)
		if err := r.gpu(ctx, session.sequence, func() error {
			chunkIDs = mlx.FromValues(tokens[processed:processed+n], 1, n)
			// Pinned until fold has told the drafter of it. With several
			// chunks in flight, folding the oldest sweeps, and a sweep frees
			// any unpinned array this request owns: a younger chunk's ids,
			// pinned only once its own fold began, were freed in flight and
			// read back as whatever reused the buffer. On a ring whose links
			// carry a chunk in a quarter of a second, a 51-token prompt is
			// several chunks, and the head panicked reading them ("Ints
			// requires DTypeInt32, got BOOL"); on a LAN the prompt was one.
			mlx.Pin(chunkIDs)
			manifest = media.batchMedia(position, n)
			return nil
		}); err != nil {
			_ = drain()
			return nil, 0, 0, err
		}

		b := &batch.Batch{
			Sequence:     session.sequence,
			InputIDs:     chunkIDs,
			SeqOffsets:   []int32{int32(position)},
			SeqQueryLens: []int32{int32(n)},
			Media:        manifest,
			Layout:       media.rowLayout(),
			// Nothing reads a prompt chunk's hidden states past each row's
			// last but a drafter conditioned on them.
			LastOnly: !spec.readsHidden(),
		}
		c := sentChunk{ids: chunkIDs, manifest: manifest, position: position, n: n, began: time.Now()}
		if window > 1 {
			await, err := chunker.Dispatch(b)
			if err != nil {
				_ = r.gpu(context.Background(), session.sequence, func() error {
					mlx.Unpin(chunkIDs)
					return nil
				})
				_ = drain()
				return nil, 0, 0, err
			}
			c.await = await
		} else {
			c.await = func() (*mlx.Array, *mlx.Array) { return r.Model.Forward(b, caches) }
		}
		inFlight = append(inFlight, c)
		processed += n
		position += n

		if len(inFlight) >= window {
			if err := fold(); err != nil {
				_ = drain()
				return nil, 0, 0, err
			}
		}
	}
	if err := drain(); err != nil {
		return nil, 0, 0, err
	}

	// Settle before attaching: snapshots attach only at offsets every cache
	// has crossed, and the draft caches stay a pair short of the target
	// until the seed completes the frontier pair.
	var seed *mlx.Array
	if err := r.gpu(ctx, session.sequence, func() error {
		seed = mlx.FromValues(tokens[processed:], 1)
		spec.settle(seed)
		session.attachPrefillSnapshots()
		return nil
	}); err != nil {
		return nil, 0, 0, err
	}

	return seed, position, time.Since(start), nil
}

// A decoder produces each run of tokens to emit, owning its own dispatch and
// synchronization; the decode loop owns the budget, emission, and
// cancellation. next may return none while its first tokens are in flight.
type decoder interface {
	next(remaining int) ([]sampler.Result, error)

	// drain ends production, returning any results sampled but never
	// delivered through next and the position the next forward would have
	// taken; the decoder remains closeable.
	drain() ([]sampler.Result, int)

	close()
}

// decode drives either decoder and owns where generation stops — at an EOS
// or the NumPredict budget. Every produced token is recorded so the caches
// never rest ahead of session.outputs; tokens past the stop are recorded but
// not streamed or counted.
func (r *Runner) decode(ctx context.Context, request Request, session *cacheSession, d decoder, promptEval time.Duration) (err error) {
	// What the request cost and how it ended, without its text: one record
	// per request, for a test studied from its telemetry.
	began := time.Now()
	var firstToken time.Duration
	generated := 0
	stopped := "length"
	defer func() {
		ended := stopped
		if err != nil {
			ended = "error"
			if ctx.Err() != nil {
				ended = "cancelled"
			}
		}
		decodeTime := time.Since(began)
		var rate float64
		if decodeTime > 0 {
			rate = float64(generated) / decodeTime.Seconds()
		}
		slog.Info("request served",
			"prompt_tokens", len(request.Tokens), "resume_at", request.resumeAt, "generated_tokens", generated,
			"prompt_ms", promptEval.Milliseconds(),
			"first_token_ms", (promptEval + firstToken).Milliseconds(),
			"decode_ms", decodeTime.Milliseconds(), "tokens_per_second", rate,
			"num_predict", request.Options.NumPredict, "context", r.contextLength,
			// What chose the tokens, so a served request says how it was
			// sampled and not only how fast.
			"temperature", request.SamplerOpts.Temperature, "top_p", request.SamplerOpts.TopP,
			"top_k", request.SamplerOpts.TopK, "min_p", request.SamplerOpts.MinP,
			"seed", request.SamplerOpts.Seed, "use_seed", request.SamplerOpts.UseSeed,
			"repeat_penalty", request.SamplerOpts.RepeatPenalty,
			"ended", ended, "error", err)
	}()

	// A sampled-but-undelivered result is still a produced token; record it.
	defer func() {
		// Int evaluates, so it is GPU work even though it reads a single number.
		_ = r.gpu(context.Background(), session.sequence, func() error {
			results, _ := d.drain()
			for _, res := range results {
				session.outputs = append(session.outputs, res.Token.Int())
			}
			return nil
		})
	}()

	detok := detokenizer{
		tokenizer:       r.Tokenizer,
		wantLogprobs:    request.SamplerOpts.Logprobs,
		wantTopLogprobs: request.SamplerOpts.TopLogprobs,
	}

	final := CompletionResponse{Done: true, PromptEvalCount: len(request.Tokens), DoneReason: 1}
	final.PromptEvalDuration = promptEval
	now := began

	// Release MLX's cached free buffers every clearCacheInterval tokens so the
	// allocator's pool does not grow unbounded over a long generation.
	const clearCacheInterval = 256

	for generated < request.Options.NumPredict {
		if err := ctx.Err(); err != nil {
			return err
		}

		results, err := d.next(request.Options.NumPredict - generated)
		if err != nil {
			return err
		}

		// Record the whole run before streaming any of it: a cancelled
		// stream returns early and must not leave the caches ahead of
		// session.outputs.
		done := false
		stream := len(results)

		// Int evaluates the array before reading it; a raw data read on a lazy
		// array races its evaluation and returns garbage. Evaluating the whole
		// run in one hop rather than one per token keeps the thread from being
		// taken and given back for each of them.
		ids := make([]int32, len(results))
		if err := r.gpu(ctx, session.sequence, func() error {
			for i, res := range results {
				ids[i] = res.Token.Int()
			}
			return nil
		}); err != nil {
			return err
		}

		for i := range results {
			id := ids[i]
			session.outputs = append(session.outputs, id)
			if done {
				continue
			}
			if r.Tokenizer.IsEOS(id) {
				final.DoneReason = 0
				stopped = "stop"
				done = true
				stream = i
				continue
			}
			generated++
			if generated >= request.Options.NumPredict {
				done = true
				stream = i + 1
			}
		}

		for _, res := range results[:stream] {
			resp, ok := detok.detokenize(res)
			if !ok {
				continue
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			case request.Responses <- resp:
				if firstToken == 0 {
					firstToken = time.Since(began)
				}
			}
		}

		if done {
			break
		}

		if generated%clearCacheInterval == 0 {
			mlx.ClearCache()
		}
	}

	final.EvalCount = generated
	final.EvalDuration = time.Since(now)
	select {
	case <-ctx.Done():
		return ctx.Err()
	case request.Responses <- final:
		return nil
	}
}

// pipelinedDecoder decodes one token per row per call, one call ahead of
// emission: the forward for the next tokens is dispatched before the
// returned ones are synchronized, so the device runs ahead of host
// emission. While no grammar constrains, the next sample is fused onto the
// forward's chain. A constraining grammar's sample needs a token mask that
// depends on the returned token's value, so only the forward runs ahead
// and the host's grammar work overlaps it.
type pipelinedDecoder struct {
	r *Runner
	// spec, when non-nil, receives every forwarded token and settles its
	// drafter at close, keeping a non-drafting session's draft KV level.
	spec     *speculationSession
	caches   []cache.Cache
	layout   []any            // the request's per-row layout state, stamped on every forward
	grammars []*grammar       // row i's grammar; nil rows are unconstrained
	sequence string           // stamped on every forward so split nodes find this request's state
	sampler  *sampler.Sampler // this request's own; see Request.sampler
	position int
	pending  sampler.Result // in flight: sampled, not yet forwarded
	// Steps run ahead asynchronously: when one faults, its token is already
	// forwarded and still has to be returned, so err waits for the next call.
	err error
}

func (r *Runner) pipelinedDecoder(sequence string, smp *sampler.Sampler, spec *speculationSession, caches []cache.Cache, seed *mlx.Array, position int, layout []any, g *grammar) *pipelinedDecoder {
	t := &pipelinedDecoder{
		r: r, sequence: sequence, sampler: smp, spec: spec, caches: caches,
		layout: layout, position: position, grammars: []*grammar{g},
	}
	logits := t.forward(seed)
	if t.err != nil {
		// Nothing to sample and nothing to pin. next() reports err before it
		// looks at pending, so the caller gets the failure on its first call
		// rather than a nil taken into a matmul.
		return t
	}
	mlx.Pin(logits)
	defer mlx.Unpin(logits)

	if r.grammarEngine.hasGrammar(t.grammars) {
		// Dispatch the forward before the host builds the first masks. The
		// first sample commits nothing, so there is nothing to accept. A mask
		// fault here is a step fault like any other: the seed is already
		// forwarded, so the error waits for the first call.
		_ = t.gpu(func() error {
			mlx.Sweep()
			mlx.AsyncEval(logits)
			var errs []error
			logits, errs = r.grammarEngine.mask(t.grammars, logits)
			t.err = t.failRows(errs)
			return nil
		})
	}
	t.pending = t.sample(logits)
	return t
}

// gpu runs one piece of this decoder's MLX work on the thread, under this
// request's name.
//
// The name is what makes Sweep safe to call while other requests hold live
// arrays: it frees only what this request created. Every MLX call below goes
// through here for that reason, and not merely to serialize them.
func (t *pipelinedDecoder) gpu(fn func() error) error {
	return t.r.gpu(context.Background(), t.sequence, fn)
}

// failRows clears the grammars of rows whose grammar work faulted — a dead
// row does no further grammar work — and joins their errors.
func (t *pipelinedDecoder) failRows(errs []error) error {
	for i, err := range errs {
		if err != nil {
			t.grammars[i] = nil
		}
	}
	return errors.Join(errs...)
}

func (t *pipelinedDecoder) next(int) ([]sampler.Result, error) {
	if t.err != nil {
		return nil, t.err
	}
	out := t.pending

	var expanded *mlx.Array
	if err := t.gpu(func() error {
		expanded = out.Token.ExpandDims(-1)
		return nil
	}); err != nil {
		return nil, err
	}

	logits := t.forward(expanded)
	if t.err != nil {
		return nil, t.err
	}
	mlx.Pin(logits)
	defer mlx.Unpin(logits)

	if t.r.grammarEngine.hasGrammar(t.grammars) {
		_ = t.gpu(func() error {
			// Dispatch the forward before the host's grammar work.
			mlx.Sweep()
			mlx.AsyncEval(logits)

			err := t.failRows(t.r.grammarEngine.accept(t.grammars, out.Token.Ints()))

			var errs []error
			logits, errs = t.r.grammarEngine.mask(t.grammars, logits)
			t.err = errors.Join(err, t.failRows(errs))
			return nil
		})
	}

	t.pending = t.sample(logits)

	// Pin counts are host-side atomics, so this needs no hop.
	mlx.Unpin(out.Arrays()...)
	return []sampler.Result{out}, nil
}

// forward runs the model one step over token, shaped [B, L], and returns the
// final position's logits, still lazy.
//
// Forward and Unembed are called outside any hop. They take the MLX thread
// themselves, and on a split model Forward waits on the ring between doing so —
// a wait that must happen with the thread free, and that would deadlock the
// worker if it happened inside a hop of ours.
// nilHiddenError is what a model returning nothing means, said plainly.
func nilHiddenError(sequence string, position int) error {
	return fmt.Errorf("runner: no hidden state for sequence %s at position %d; "+
		"on a split model this means the ring did not answer", sequence, position)
}

func (t *pipelinedDecoder) forward(token *mlx.Array) *mlx.Array {
	queryLen := token.Dim(1)
	hidden, auxHidden := t.r.Model.Forward(&batch.Batch{
		Sequence:     t.sequence,
		InputIDs:     token,
		SeqOffsets:   []int32{int32(t.position)},
		SeqQueryLens: []int32{int32(queryLen)},
		Layout:       t.layout,
	}, t.caches)

	// A distributed Forward reports failure by returning nothing. base.Model's
	// signature has no error to return, so a ring whose circuit did not come
	// back logs and yields a nil hidden state -- and every model's Unembed
	// takes that straight into a matmul on a nil receiver.
	//
	// It is not a hypothetical. A decode circuit timed out on a five-machine
	// qwen3-32b session and the runner died with
	//
	//   panic: runtime error: invalid memory address or nil pointer dereference
	//   mlx.(*Array).Matmul(0x0, ...)  <- nn.(*Linear).Forward  <- qwen3.Unembed
	//
	// three frames from anything that knew what had gone wrong. A node that
	// stops answering must end the request, not the process: the same error
	// path a step fault already uses is right here, and reaches the caller as
	// a failed generation rather than a stack trace.
	if hidden == nil {
		t.err = errors.Join(t.err, nilHiddenError(t.sequence, t.position))
		return nil
	}

	logits := t.r.Model.Unembed(hidden)

	var last *mlx.Array
	_ = t.gpu(func() error {
		t.spec.committed(token, auxHidden, t.position, nil)
		last = logits.Slice(mlx.Slice(), mlx.Slice(logits.Dim(1)-1), mlx.Slice()).Squeeze(1)
		return nil
	})
	t.position += queryLen
	return last
}

// sample dispatches the batched sample over the decoder's rows. On an
// unconstrained step it fuses onto the forward's chain, so the whole step
// is in flight before the previous tokens are synchronized.
func (t *pipelinedDecoder) sample(logits *mlx.Array) sampler.Result {
	var next sampler.Result
	_ = t.gpu(func() error {
		next = t.sampler.Sample([]int{requestSlot}, logits)
		mlx.Pin(next.Arrays()...)
		mlx.Sweep()
		mlx.AsyncEval(next.Arrays()...)
		return nil
	})
	return next
}

// drain ends production: it returns the in-flight sample (sampled but never
// forwarded) and the position its forward would have taken. The decoder
// keeps the sample for close.
func (t *pipelinedDecoder) drain() ([]sampler.Result, int) {
	return []sampler.Result{t.pending}, t.position
}

func (t *pipelinedDecoder) close() {
	// The in-flight sample's forward was never dispatched; its report settles
	// the drafter level with the caches' resting offset.
	_ = t.gpu(func() error {
		t.spec.settle(t.pending.Token)
		mlx.Unpin(t.pending.Arrays()...)
		return nil
	})
}

// detokenizer serializes sampled tokens into response chunks, holding bytes
// whose UTF-8 sequence hasn't completed yet and the logprobs that belong
// with those bytes so Content and Logprobs stay aligned when a chunk does
// flush.
type detokenizer struct {
	tokenizer       *tokenizer.Tokenizer
	buf             bytes.Buffer
	logprobs        []llm.Logprob
	wantLogprobs    bool
	wantTopLogprobs int
}

// clampLogprobs floors logprobs at -9999, the OpenAI-compatible bound;
// tokens a grammar masked out would otherwise report -Inf, which JSON
// cannot encode.
func clampLogprobs(logprobs []llm.Logprob) {
	for i := range logprobs {
		logprobs[i].Logprob = max(logprobs[i].Logprob, -9999)
		for j := range logprobs[i].TopLogprobs {
			logprobs[i].TopLogprobs[j].Logprob = max(logprobs[i].TopLogprobs[j].Logprob, -9999)
		}
	}
}

func (d *detokenizer) detokenize(res sampler.Result) (CompletionResponse, bool) {
	output := res.Token.Int()
	d.buf.WriteString(d.tokenizer.Decode([]int32{output}))
	logprobs := buildLogprob(res, d.wantLogprobs, d.wantTopLogprobs, d.tokenizer.Decode)
	clampLogprobs(logprobs)
	d.logprobs = append(d.logprobs, logprobs...)

	content := flushValidUTF8Prefix(&d.buf)
	if content == "" {
		return CompletionResponse{}, false
	}
	resp := CompletionResponse{Content: content, Logprobs: d.logprobs}
	d.logprobs = nil
	return resp, true
}

// buildLogprob converts the sampler's logprob tensors into the wire-format
// llm.Logprob entries the caller wants. The sampler populates its logprob
// tensors whenever any registered slot requested them, so the caller must
// gate emission on its own request config (wantLogprobs / wantTopLogprobs)
// rather than on whether the tensors happen to be non-nil.
func buildLogprob(sample sampler.Result, wantLogprobs bool, wantTopLogprobs int, decode func([]int32) string) []llm.Logprob {
	if !wantLogprobs || sample.Logprob == nil {
		return nil
	}
	tok := func(id int32) string { return decode([]int32{id}) }

	out := llm.Logprob{
		TokenLogprob: llm.TokenLogprob{
			Token:   tok(sample.Token.Int()),
			Logprob: float64(sample.Logprob.Floats()[0]),
		},
	}

	if wantTopLogprobs > 0 && sample.TopTokens != nil {
		ids := sample.TopTokens.Ints()
		vals := sample.TopLogprobs.Floats()
		pairs := make([]llm.TokenLogprob, len(ids))
		for i, id := range ids {
			pairs[i] = llm.TokenLogprob{
				Token:   tok(id),
				Logprob: float64(vals[i]),
			}
		}
		// The sampler emits the top maxK across registered slots via
		// Argpartition, which leaves entries unsorted.
		sort.Slice(pairs, func(i, j int) bool {
			return pairs[i].Logprob > pairs[j].Logprob
		})
		if wantTopLogprobs < len(pairs) {
			pairs = pairs[:wantTopLogprobs]
		}
		out.TopLogprobs = pairs
	}
	return []llm.Logprob{out}
}

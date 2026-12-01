package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"slices"
	"strconv"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/mlxrunner/sample"
	"github.com/ollama/ollama/x/tokenizer"
)

// Request is a short-lived struct that carries a completion request through
// a channel from the HTTP handler to the runner goroutine. The ctx field
// must travel with the request so that cancellation propagates across the
// channel boundary.
type Request struct {
	CompletionRequest
	Responses chan CompletionResponse
	Pipeline  func(context.Context, Request) error

	Ctx    context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	Tokens []int32

	// Sequence names this request on every node that holds part of the model,
	// so each can find the cache state belonging to it. Assigned by the runner.
	Sequence string

	// sampler is this request's own.
	//
	// A Sampler keeps one pooled history tensor with a row per registered slot,
	// grown by concatenation as slots are added. Registering a second request's
	// slot therefore reshapes state a first request is mid-decode against, which
	// fails on the next slice. Slots exist for one batched forward over several
	// sequences, which is a different thing from several independent requests.
	// One sampler each costs nothing — the history is lazy — and shares nothing.
	sampler *sample.Sampler

	MediaItems  []mediaItem
	Layout      any // opaque PrepareMedia layout state, stamped on every batch
	SamplerOpts sample.Options
	Grammar     *grammarCompilation

	// resumeAt is where a request that took over a kept conversation starts:
	// its prompt's first resumeAt tokens are already in every node's caches,
	// under Sequence.
	resumeAt int
}

type Runner struct {
	Model         base.Model
	Tokenizer     *tokenizer.Tokenizer
	Requests      chan Request
	Sampler       *sample.Sampler
	cache         *prefixCache
	contextLength int

	// contextCap is the context the session planned each request's cache
	// for, which a request may not run past; zero where nothing planned it.
	contextCap int

	// draftDepth, where above zero, holds every speculation's draft depth
	// fixed, and noPreDraft turns off drafting ahead while a frame is away:
	// the plan's speculation controls (session.DraftControls), applied to
	// every depth controller this runner makes, a switched drafter's too.
	draftDepth int
	noPreDraft bool

	// headroom, when set, stands in for hasHeadroom, so a test can say what
	// the device has free.
	headroom  func(need int64) bool
	mlxThread *mlxthread.Thread

	// nextSequence names requests. Monotonic rather than random: an id only has
	// to be unique among what is in flight, and a counter is greppable across
	// several machines' logs in a way a UUID is not.
	nextSequence atomic.Uint64

	// active counts the requests being served, for the head to judge its
	// drafter by the load it actually carries.
	active atomic.Int64

	// retired are the speculations the head let go of and has not yet
	// replaced (RetireDrafter); their requests follow the next one attached.
	retired []*speculation

	// concurrency bounds requests in flight. Measured B* on the reference
	// two-node deployment is about 3, so a handful is enough to fill the
	// pipeline; past that, requests queue rather than contend.
	concurrency int

	// perOperation says the pipeline drives the MLX thread one operation at a
	// time rather than holding it for a whole request.
	//
	// A model whose forward waits on a network cannot hold the GPU across that
	// wait: every other request would queue behind one machine's round trips,
	// and the pipeline would be idle on the very hardware it is holding. Local
	// models have no such wait and keep the cheaper discipline of one hop per
	// request.
	perOperation bool

	// conversations are the finished requests a split model keeps on its nodes
	// for a later turn to resume; nil for a model that cannot resume one.
	conversations *conversations

	// grammarEngine is the structured-output subsystem; nil when the grammar
	// library or vocabulary failed to load.
	grammarEngine *grammarEngine
	// spec is the speculative-decoding subsystem. Nil when the model ships no
	// draft head.
	spec *speculation
}

func (r *Runner) Load(modelName string) error {
	root, err := model.Open(modelName)
	if err != nil {
		return err
	}
	defer root.Close()

	m, err := base.New(root)
	if err != nil {
		return err
	}

	// Load all tensor blobs from manifest
	tensors, err := loadTensorsFromManifest(root)
	if err != nil {
		return err
	}

	// On Metal, materialize the loaded tensors with CPU reads before any
	// weight graph exists, so the weight eval never commits a command buffer
	// that waits on file data. CUDA loads read at dispatch and need no pre-pass.
	if mlx.MetalIsAvailable() {
		mlx.Eval(slices.Collect(maps.Values(tensors))...)
	}

	// Assign weights to model (model-specific logic). Target and draft weights
	// must be loaded before sweeping so tensors from a combined manifest are
	// not discarded before the draft model can retain them.
	if err := m.LoadWeights(tensors); err != nil {
		return err
	}

	var draftModel base.DraftModel
	draft, err := base.NewDraft(root, m)
	if err != nil {
		return err
	}
	if draft != nil {
		if err := draft.LoadWeights(tensors); err != nil {
			return err
		}
		draftModel = draft
	} else if sd, ok := m.(base.SelfDraft); ok {
		// Inline draft head: already loaded with the target; nil if none shipped.
		draftModel = sd.SelfDraft()
	}

	collected := mlx.Collect(m)
	if draft != nil {
		draftArrays := mlx.Collect(draft)
		collected = append(collected, draftArrays...)
		if root.Draft != nil {
			slog.Info("Loaded draft model", "tensor_prefix", root.Draft.TensorPrefix, "config", root.Draft.Config, "arrays", len(draftArrays))
		} else {
			slog.Info("Loaded draft model", "arrays", len(draftArrays))
		}
	}
	for _, arr := range collected {
		mlx.Pin(arr)
	}
	mlx.Sweep()
	mlx.Eval(collected...)
	configureWiredMemory()

	r.Model = m
	r.Tokenizer = m.Tokenizer()
	r.contextLength = r.plannedContext(m.MaxContextLength())
	caches := m.NewCaches()
	draftCaches := newDraftCaches(draftModel)
	r.cache = newPrefixCache(slices.Concat(caches, draftCaches))
	r.Sampler = sample.New(r.contextLength)
	r.spec = newSpeculation(r, draftModel, caches, draftCaches)
	r.grammarEngine = newGrammarEngine(logitsWidth(m), r.Tokenizer)

	mlx.EnableCompile()

	return nil
}

// Attach wires the runner around a model that is already built, rather than
// loading one from a manifest.
//
// A pipeline head is composed from a local shard and connections to the stages
// downstream, so there is no single set of tensors to load. Everything after
// that point is the same: caches, the prefix cache, and the sampler are built
// from the model's own reported shape, and the prefill and decode loops call it
// through base.Model without caring what is behind it.
//
// Taking base.Model rather than a concrete pipeline type is what keeps this
// package independent of the cluster packages, which already depend on it.
//
// Speculative decoding is not wired up: a draft head would have to run across
// the same split as the target, which is a separate problem.
func (r *Runner) Attach(m base.Model) error {
	if m == nil {
		return fmt.Errorf("mlxrunner: Attach needs a model")
	}

	configureWiredMemory()

	r.Model = m
	r.Tokenizer = m.Tokenizer()
	r.contextLength = r.plannedContext(m.MaxContextLength())
	r.cache = newPrefixCache(m.NewCaches())
	r.Sampler = sample.New(r.contextLength)
	r.spec = newSpeculation(r, nil, nil, nil)

	// A model with state on other machines waits on them inside Forward, so
	// this pipeline must not hold the GPU thread for a whole request.
	_, r.perOperation = m.(base.Distributed)
	r.conversations = nil
	if rm, ok := m.(base.Resumable); ok {
		r.conversations = newConversations(rm)
	}
	if r.concurrency < 1 {
		r.concurrency = defaultConcurrency
	}

	mlx.EnableCompile()

	return nil
}

// AttachDrafter gives an attached model a separate drafter held whole on this
// machine, which is how a split model speculates: the draft never crosses the
// network, and each stage of the ring rolls its own caches back when the next
// frame starts behind them.
//
// Call it after Attach, on the MLX thread.
func (r *Runner) AttachDrafter(m base.Model) error {
	if r.Model == nil {
		return fmt.Errorf("mlxrunner: AttachDrafter before Attach")
	}
	if m == nil {
		return fmt.Errorf("mlxrunner: AttachDrafter needs a model")
	}
	var targets []cache.Cache
	if _, distributed := r.Model.(base.Distributed); !distributed {
		return fmt.Errorf("mlxrunner: a model drafter is only wired for split models so far")
	}
	r.spec = newModelSpeculation(r, m, targets)
	// Taking over from drafters the head let go of: what was learned of the
	// ring does not depend on the drafter, and their requests follow.
	for i, old := range r.retired {
		if i == len(r.retired)-1 {
			r.spec.depth.inherit(old.depth)
		}
		old.successor.Store(r.spec)
	}
	r.retired = nil
	return nil
}

// RetireDrafter stops drafting with the attached drafter, so its weights can
// be unloaded: new requests decode plainly until another is attached, and
// requests drafting with it stop at their next round and move to the next
// drafter AttachDrafter attaches. Call it on the MLX thread.
func (r *Runner) RetireDrafter() {
	if r.spec == nil {
		return
	}
	r.spec.retired.Store(true)
	r.retired = append(r.retired, r.spec)
	r.spec = nil
}

// InFlight is how many requests the runner is serving now.
func (r *Runner) InFlight() int { return int(r.active.Load()) }

// RecordDrafting hands fn each speculating request's counts as the request
// ends: how often the target agreed with the drafter, and how often
// pre-drafting had the next round ready. Drafter and Target are the caller's
// to fill in, since only it knows what the models are called.
func (r *Runner) RecordDrafting(fn func(session.Tally)) {
	if r.spec != nil {
		r.spec.record = fn
	}
}

func (r *Runner) Close() {
	if r.grammarEngine != nil {
		r.grammarEngine.close()
		r.grammarEngine = nil
	}
}

// newDraftCaches returns nil when the model ships no draft.
func newDraftCaches(draft base.DraftModel) []cache.Cache {
	if draft == nil {
		return nil
	}
	return draft.NewCaches()
}

// logitsWidth reads a model's logits width off a one-token forward's static
// shape — the same Forward and Unembed path decode logits take. Nothing is
// evaluated, and the probe's caches and graph are released before returning,
// which sweeps every unpinned array: call this only at load, after the
// model's weights are pinned.
func logitsWidth(m base.Model) int {
	caches := m.NewCaches()
	hidden, _ := m.Forward(&batch.Batch{
		InputIDs:     mlx.FromValues([]int32{0}, 1, 1),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{1},
	}, caches)
	logits := m.Unembed(hidden)
	width := logits.Dim(logits.NumDims() - 1)
	for _, c := range caches {
		if c != nil {
			c.Free()
		}
	}
	mlx.Sweep()
	return width
}

func configureWiredMemory() {
	if !mlx.GPUIsAvailable() {
		return
	}

	// Wired memory is a Metal concept: it asks the OS to keep allocations
	// resident on unified memory, where the GPU and the CPU compete for the
	// same pages. A discrete card has its own memory and nothing to pin, so
	// there is nothing to configure rather than something that failed —
	// warning about it there reads as a degradation and is not one.
	if !mlx.MetalIsAvailable() {
		return
	}

	active := mlx.ActiveMemory()
	maxRecommended, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil {
		slog.Warn("Unable to query MLX recommended working set; using pageable memory", "error", err)
		return
	}

	limit := min(active, maxRecommended)
	// Wired memory cannot be paged out for anything else, so a machine
	// keeping to a share wires no more than it.
	if within, _ := mlx.Within(); within > 0 {
		limit = min(limit, int(within))
	}
	previous, err := mlx.SetWiredLimit(limit)
	if err != nil {
		slog.Warn("Unable to configure MLX wired memory; using pageable memory",
			"active", mlx.PrettyBytes(active),
			"limit", mlx.PrettyBytes(limit),
			"error", err)
		return
	}

	if active > maxRecommended {
		slog.Warn("MLX model exceeds the recommended working set; performance may be degraded",
			"active", mlx.PrettyBytes(active),
			"recommended", mlx.PrettyBytes(maxRecommended))
	}
	// Limiting residency to the loaded model's active allocations avoids
	// reserving the remaining capacity for growing KV caches.
	slog.Debug("Configured MLX wired memory",
		"active", mlx.PrettyBytes(active),
		"limit", mlx.PrettyBytes(limit),
		"previous", mlx.PrettyBytes(previous))
}

// loadTensorsFromManifest loads all tensor blobs from the manifest into a
// flat map, deduplicating by digest and remapping safetensors key suffixes.
//
// Uses a two-phase approach: first loads all raw tensors, then remaps
// .bias → _qbias with complete knowledge of which base names have .scale
// entries. This avoids a race condition where Go map iteration order could
// cause .bias to be processed before .scale within the same blob.
func loadTensorsFromManifest(root *model.Root) (map[string]*mlx.Array, error) {
	// Phase 1: Load all tensors raw from all blobs
	rawTensors := make(map[string]*mlx.Array)
	seen := make(map[string]bool)
	for _, layer := range root.Manifest.GetTensorLayers("") {
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		blobPath := root.Manifest.BlobPath(layer.Digest)
		for name, arr := range mlx.Load(blobPath) {
			rawTensors[name] = arr
		}
	}

	allTensors := model.NormalizeQuantSuffixes(rawTensors)

	slog.Info("Loaded tensors from manifest", "count", len(allTensors))
	return allTensors, nil
}

// defaultConcurrency is how many requests a split model runs at once.
//
// Measured B* on the reference two-node deployment is about 3 — the circuit
// takes roughly three times the slowest stage's compute, so three requests fill
// the pipeline and a fourth begins to queue. Four leaves a little slack for
// uneven stages without letting memory run away, and every request in flight
// costs its own keys and values on every node.
const defaultConcurrency = 4

func (r *Runner) Run(host, port string, mux http.Handler) error {
	ln, err := net.Listen("tcp", net.JoinHostPort(host, port))
	if err != nil {
		return err
	}
	slog.Info("Starting HTTP server", "host", host, "port", port)
	return r.RunOn(ln, mux)
}

// RunOn serves mux on a listener the caller opened, which is how a caller
// that asked for any free port learns which one it got.
func (r *Runner) RunOn(ln net.Listener, mux http.Handler) error {
	g, ctx := errgroup.WithContext(context.Background())

	g.Go(func() error {
		// A model that holds the GPU for a whole request gains nothing from
		// running several at once, and its prefix cache is not built for it.
		// A split model spends most of each token waiting on the network, and
		// that wait is exactly where another request's work belongs.
		limit := 1
		if r.perOperation {
			limit = r.concurrency
		}
		inFlight := make(chan struct{}, limit)
		slog.Info("runner ready", "max_concurrent", limit)

		for {
			select {
			case <-ctx.Done():
				return nil
			case request := <-r.Requests:
				n := r.nextSequence.Add(1)
				request.Sequence = strconv.FormatUint(n, 36)
				if len(request.MediaItems) == 0 {
					// A turn that continues a kept conversation takes over its
					// name, so every node finds the caches it left.
					if seq, at, ok := r.conversations.claim(request.Tokens); ok {
						request.Sequence, request.resumeAt = seq, at
						slog.Info("conversation resumed", "prompt_tokens", len(request.Tokens), "resume_at", at)
					}
				}
				request.sampler = sample.New(r.contextLength)

				if err := r.admit(ctx, request.Ctx, inFlight, r.footprint(r.tokenBudget(request))); err != nil {
					if request.resumeAt > 0 {
						// It took the conversation out of the table and will
						// never park it again.
						r.conversations.release(request.Sequence)
					}
					// A stopping runner ends the loop; a caller that gave up
					// only ends its own request, and the queue carries on.
					//
					//nolint:nilerr // a cancelled runner is a clean shutdown,
					// not an error to report upward.
					if ctx.Err() != nil {
						return nil
					}
					var statusErr api.StatusError
					if errors.As(err, &statusErr) {
						select {
						case request.Responses <- CompletionResponse{Error: &statusErr}:
						case <-request.Ctx.Done():
						}
					}
					close(request.Responses)
					continue
				}

				go func(request Request) {
					r.active.Add(1)
					defer func() { r.active.Add(-1); <-inFlight }()

					err := r.runRequest(request)
					if err != nil {
						slog.Info("Request terminated", "error", err)
						var statusErr api.StatusError
						if !errors.As(err, &statusErr) {
							statusErr = api.StatusError{
								StatusCode:   http.StatusInternalServerError,
								ErrorMessage: err.Error(),
							}
						}
						select {
						case request.Responses <- CompletionResponse{Error: &statusErr}:
						case <-request.Ctx.Done():
						}
					}

					close(request.Responses)
				}(request)
			}
		}
	})

	g.Go(func() error {
		return http.Serve(ln, mux)
	})

	return g.Wait()
}

func (r *Runner) runRequest(request Request) error {
	defer request.Grammar.close()

	// perOperation pipelines take the thread themselves, around each piece of
	// MLX work, so that the waits between those pieces leave it free.
	if r.mlxThread == nil || r.perOperation {
		return request.Pipeline(request.Ctx, request)
	}

	return r.mlxThread.Do(request.Ctx, func() error {
		return request.Pipeline(request.Ctx, request)
	})
}

// admit waits until there is both a free slot and memory to run in.
//
// Concurrency is bought with memory: every request in flight keeps its own keys
// and values on every node that holds part of the model, and on unified memory
// that budget is shared with everything else the machine is doing. A slot count
// alone would let a few long contexts exhaust it.
//
// This blocks the dequeue loop, so exactly one request is ever waiting here and
// the queue behind it is strictly first-come. That is deliberate — overtaking
// would need a policy nobody has asked for yet — but it does mean a request
// that waits forever stops every request behind it, which is why the caller's
// own cancellation is honoured and why a long wait says so.
//
// Reports an error when the request should not run: the runner is stopping,
// which the caller distinguishes by checking its own context; the caller gave
// up while queued; or no memory will come free for it, which is an
// api.StatusError the caller hands back.
//
// Memory only comes free when a request in flight finishes. With none in
// flight, waiting cannot help: a head that held more than it planned waited
// on a prompt forever, and the person who sent it saw nothing at all. So a
// request alone in the runner waits only lonelyMemoryWait, for whatever was
// just released to settle, and is then refused, saying why.
func (r *Runner) admit(runner, caller context.Context, inFlight chan struct{}, need int64) error {
	select {
	case inFlight <- struct{}{}:
	case <-runner.Done():
		return runner.Err()
	case <-caller.Done():
		return caller.Err()
	}

	started := time.Now()
	complainAt := started.Add(5 * time.Second)
	fits := r.hasHeadroom
	if r.headroom != nil {
		fits = r.headroom
	}
	for !fits(need) {
		select {
		case <-time.After(25 * time.Millisecond):
			now := time.Now()
			if len(inFlight) == 1 && now.Sub(started) >= lonelyMemoryWait {
				<-inFlight
				slog.Error("refusing a request: not enough free memory, and nothing running will free any",
					"active", mlx.PrettyBytes(activeMemory()), "needs", mlx.PrettyBytes(int(need)))
				return api.StatusError{
					StatusCode: http.StatusServiceUnavailable,
					ErrorMessage: fmt.Sprintf("the computer answering prompts does not have the free memory to run this one "+
						"(%s already in use); try a shorter conversation or restart the group", mlx.PrettyBytes(activeMemory())),
				}
			}
			// A wait with no end is indistinguishable from a hang, and it holds
			// every queued request behind it. Say so rather than going quiet.
			if now.After(complainAt) {
				slog.Warn("waiting for memory before admitting a request",
					"waited", now.Sub(started).Round(time.Second),
					"active", mlx.PrettyBytes(activeMemory()),
					"needs", mlx.PrettyBytes(int(need)))
				complainAt = now.Add(5 * time.Second)
			}
		case <-runner.Done():
			<-inFlight
			return runner.Err()
		case <-caller.Done():
			// The caller gave up. Give the slot back rather than starting work
			// nobody is waiting for, and let the queue move.
			<-inFlight
			return caller.Err()
		}
	}
	return nil
}

// lonelyMemoryWait is how long a request with nothing else in flight waits for
// memory before it is refused (see admit).
var lonelyMemoryWait = 10 * time.Second

// activeMemory is what the device holds, for saying so, or zero where MLX has
// not loaded: asking it then is a call through a null pointer.
func activeMemory() int {
	if _, err := mlx.LoadedLibraryPath(); err != nil {
		return 0
	}
	return mlx.ActiveMemory()
}

// tokenBudget is the most positions a request can reach: its prompt plus what
// it is still allowed to generate.
//
// Prepare has already clamped NumPredict to what the context leaves after the
// prompt, so this is an exact upper bound rather than a guess, and it is known
// before the request is queued.
func (r *Runner) tokenBudget(request Request) int {
	return len(request.Tokens) + request.Options.NumPredict
}

// footprint predicts what this node's caches will hold for a request that runs
// to tokens positions.
//
// Zero means no cache could answer — before any first write there is no shape
// to read — and the caller falls back to measuring what is already resident.
//
// This covers this node's blocks and no others. The head admits on behalf of
// the whole ring but can only see its own memory, so a member can still be
// driven past its limit by a request the head thought it had room for. Guarding
// the ring needs the members' figures at admission, which is R13's control loop
// rather than something to bolt on here.
func (r *Runner) footprint(tokens int) int64 {
	if r.cache == nil {
		return 0
	}
	var total int64
	for _, c := range r.cache.caches {
		if c != nil {
			total += c.FootprintBytes(tokens)
		}
	}
	return total
}

// plannedContext is the longest a request may run: the model's maximum, or
// what the session planned each request's cache for where that is less.
func (r *Runner) plannedContext(model int) int {
	if r.contextCap > 0 && r.contextCap < model {
		return r.contextCap
	}
	return model
}

// hasHeadroom reports whether there is room to start a request that will end up
// holding need bytes of cache.
//
// The margin is a quarter of what MLX recommends, left for the activations a
// forward needs on top of the caches. A need of zero degrades this to the older
// rule -- is the resident set already too high -- which is what an unshaped
// cache leaves available.
//
// A machine keeping to a share (offer) admits within it instead, less the
// margin it was planned with, so it neither admits past what its owner kept
// nor refuses what the plan made room for.
func (r *Runner) hasHeadroom(need int64) bool {
	maxWorkingSet, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil || maxWorkingSet <= 0 {
		return true
	}
	within, spilled := mlx.Within()
	return int64(mlx.ActiveMemory())+need < admissionBudget(int64(maxWorkingSet), within, spilled, r.perOperation)
}

// admissionBudget is what the caches and the weights may take before a
// request waits, on a device MLX recommends maxWorkingSet bytes of, for a
// machine keeping to within bytes with spilled of them parked off the device
// (mlx.Within).
//
// planned says the model is split across a session, whose planner divided it
// against what this machine offered (offering): the working set less the
// margin a forward needs. Admission keeps to that same figure, so a request
// the plan reserved cache for is one the head will start. A model served
// whole on one machine was planned by nobody, and keeps the older rule.
func admissionBudget(maxWorkingSet, within, spilled int64, planned bool) int64 {
	if within > 0 {
		return within + spilled - workingMargin(within)
	}
	if planned {
		return maxWorkingSet - workingMargin(maxWorkingSet)
	}
	return maxWorkingSet * 3 / 4
}

// gpu runs fn on the MLX thread, attributing what it creates to owner.
//
// It is a no-op hop when the caller already holds the thread, which is what
// makes one pipeline serve both disciplines. Nothing inside fn may call
// Model.Forward on a distributed model: that waits on the network, and waiting
// while holding the thread is the thing this exists to avoid. Worse, the wait
// happens inside the model's own hop, so it would deadlock on the worker rather
// than merely stall.
// threadBusy is how long the MLX thread has spent working, zero where the
// runner has none of its own.
func (r *Runner) threadBusy() time.Duration {
	if r == nil || r.mlxThread == nil {
		return 0
	}
	return r.mlxThread.Busy()
}

func (r *Runner) gpu(ctx context.Context, owner string, fn func() error) error {
	if r.mlxThread == nil || !r.perOperation {
		return fn()
	}
	return r.mlxThread.Do(ctx, func() error {
		// Arrays made in here belong to this request, so its own sweeps free
		// them and nobody else's do.
		previous := mlx.SetOwner(owner)
		defer mlx.SetOwner(previous)
		return fn()
	})
}

// newDepth is a depth controller under this runner's speculation controls.
func (r *Runner) newDepth() *depthController {
	c := newDepthController()
	if r.draftDepth > 0 {
		c.fix(r.draftDepth)
	}
	if r.noPreDraft {
		c.noPreDraft()
	}
	return c
}

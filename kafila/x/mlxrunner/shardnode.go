package mlxrunner

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/x/cluster/agent"
	"github.com/ollama/ollama/x/cluster/console"
	"github.com/ollama/ollama/x/cluster/ring"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/cluster/trace"
	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// ExecuteShard runs one node of a split model.
//
// Every node runs this same entrypoint and differs only in flags. A node that
// is not the head loads its blocks and serves them; the head loads its blocks,
// connects to the others, and presents the whole pipeline through the ordinary
// runner HTTP interface, so nothing above it can tell the model is split.
//
// One shard per process is not a demo convenience. Two shards evaluating
// concurrently in one process deadlock inside MLX, which keeps global state not
// built for several independent models at once.
func ExecuteShard(args []string) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))

	var (
		modelName string
		blocksArg string
		totalArg  int
		tied      bool
		isHead    bool
		isTail    bool
		listen    string
		stagesArg string
		port      int
		tracePath string
		describe  bool
		nextAddr  string
		returnAt  string
		simulated time.Duration
		drafter   string
		kvBudget  int64
	)

	fs := flag.NewFlagSet("shardnode", flag.ExitOnError)
	fs.StringVar(&modelName, "model", "", "safetensors model name")
	fs.StringVar(&blocksArg, "blocks", "", "block range this node owns, as start:end")
	fs.IntVar(&totalArg, "total-blocks", 0, "the model's full block count")
	fs.BoolVar(&tied, "tied-embeddings", false, "the checkpoint ties its output projection to the embedding")
	fs.BoolVar(&isHead, "head", false, "own the embedding, output projection and sampler")
	fs.BoolVar(&isTail, "tail", false, "own the final norm")
	fs.StringVar(&listen, "listen", "", "address to serve this shard on (non-head nodes)")
	fs.StringVar(&stagesArg, "stages", "", "comma-separated addresses of downstream nodes, in order (head only)")
	fs.IntVar(&port, "port", 0, "HTTP port for the runner interface (head only)")
	fs.StringVar(&tracePath, "trace", "", "write the NDJSON span stream here")
	fs.BoolVar(&describe, "describe", false, "print the model's block count and tie flag, then exit")
	fs.StringVar(&nextAddr, "next", "", "address of the next node in the ring")
	fs.StringVar(&returnAt, "return-listen", "", "address the last node delivers back to (head only)")
	fs.DurationVar(&simulated, "simulate-latency", 0, "inject a one-way delay on the link to the next node, standing in for distance this deployment does not have")
	fs.Int64Var(&kvBudget, "kv-budget", 0, "MiB of key/value cache to keep on the device, parking the rest off it and restoring each request ahead of its frame; 0 keeps all")
	fs.StringVar(&drafter, "drafter", "", "a small model the head loads whole and drafts with, so the ring speculates (head only)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	// A planner needs the block count and the tie flag before it can divide
	// anything, and both come from the manifest rather than being guessed.
	if describe {
		spec, err := model.Inspect(modelName)
		if err != nil {
			return err
		}
		fmt.Printf("%d %t\n", spec.Blocks, spec.TiedEmbeddings)
		return nil
	}

	blocks, err := ring.ParseRange(blocksArg)
	if err != nil {
		return err
	}

	spec := ring.NodeSpec{
		Model:            modelName,
		Blocks:           blocks,
		Head:             isHead,
		Tail:             isTail,
		Listen:           listen,
		TotalBlocks:      totalArg,
		TiedEmbeddings:   tied,
		Next:             nextAddr,
		SimulatedLatency: simulated,
		Drafter:          drafter,
		KVBudget:         kvBudget << 20,
	}
	if stagesArg != "" {
		spec.Stages = strings.Split(stagesArg, ",")
	}
	// Each downstream address may carry the block range that node owns, as
	// addr=start:end. It changes nothing about how the pipeline runs and
	// everything about whether the topology can be described.
	for i, entry := range spec.Stages {
		addr, blocksPart, ok := strings.Cut(entry, "=")
		if !ok {
			continue
		}
		r, err := ring.ParseRange(blocksPart)
		if err != nil {
			return err
		}
		spec.Stages[i] = addr
		spec.StageBlocks = append(spec.StageBlocks, r)
	}
	if err := spec.Validate(); err != nil {
		return err
	}

	if !spec.Head {
		return serveShardNode(context.Background(), spec, ring.Direct{Address: spec.Listen}, nil, nil)
	}
	serve, err := net.Listen("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	if err != nil {
		return err
	}
	return runHeadNode(context.Background(), spec, ring.Direct{Address: returnAt}, serve, tracePath, nil, nil, nil, nil, nil)
}

// serveShardNode is what a non-head process runs: load the blocks, serve them,
// and stay up until it is killed.
// startup lets a node time the parts of setup that happen inside it and say
// when they are done.
//
// The two stages here are the ones the session cannot see from outside: loading
// weights, and closing the ring. Both are setup rather than inference (§8.0.2),
// and without them a record accounts for the wait up to serving and then stops
// exactly where the longest part begins.
//
// Nil is a valid value and means nothing is being recorded.
type startup struct {
	setup *session.Setup
	flush func()

	// ready, when set, is told once the node is serving.
	ready func()
}

func (s *startup) stage(name string) func() {
	if s == nil || s.setup == nil {
		return func() {}
	}
	return s.setup.Stage(name)
}

func (s *startup) done() {
	if s == nil {
		return
	}
	if s.flush != nil {
		s.flush()
	}
	if s.ready != nil {
		s.ready()
	}
}

// Ending ctx closes the node and returns once no frame is in flight, with
// ctx's cause.
func serveShardNode(ctx context.Context, spec ring.NodeSpec, transport ring.Transport, up *startup, preloaded *loadedNode) error {
	pre := preloaded
	if pre == nil {
		doneLoad := up.stage("load")
		pre = loadNode(spec)
		doneLoad()
	}
	defer pre.release()
	if pre.err != nil {
		return pre.err
	}
	doneRing := up.stage("close the ring")
	node, err := agent.ServeLoaded(spec, cancellable(ctx, transport), linkTimeout(spec), pre.stage)
	doneRing()
	if err != nil {
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		return err
	}
	up.done()
	defer node.Close()
	stop := context.AfterFunc(ctx, func() { node.Close() })
	defer stop()

	err = node.Serve()
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	return err
}

// cancellable is t with its dials abandoned when ctx ends.
//
// A node dials its successor with a timeout of minutes, since a successor
// still loading is ordinary. A session that is re-forming cannot wait that
// long for a dial into the ring it is leaving.
func cancellable(ctx context.Context, t ring.Transport) ring.Transport {
	if ctx.Done() == nil {
		return t
	}
	return cancellableTransport{Transport: t, done: ctx.Done(), cause: func() error { return context.Cause(ctx) }}
}

type cancellableTransport struct {
	ring.Transport
	done  <-chan struct{}
	cause func() error
}

func (c cancellableTransport) Dial(peer string, timeout time.Duration) (net.Conn, error) {
	type dialed struct {
		conn net.Conn
		err  error
	}
	done := make(chan dialed, 1)
	go func() {
		conn, err := c.Transport.Dial(peer, timeout)
		done <- dialed{conn, err}
	}()
	select {
	case d := <-done:
		return d.conn, d.err
	case <-c.done:
		go func() {
			if d := <-done; d.conn != nil {
				d.conn.Close()
			}
		}()
		return nil, c.cause()
	}
}

// runHeadNode loads the head's blocks, connects to the stages downstream, and
// serves the composed pipeline through the runner's own HTTP interface.
// iface, when not nil, is a second listener the interface is served on as well
// as the local socket. It is how a member behind NAT reaches the head: the
// rendezvous pairs it with a stream the member opens, and the same mux answers
// on both without knowing the difference.
//
// serve is where the interface answers on this machine, which the caller opens
// so that it can ask for any free port and report the one it got.
//
// Ending ctx stops serving, and returns with ctx's cause once the node has
// closed and its thread has stopped.
func runHeadNode(ctx context.Context, spec ring.NodeSpec, transport ring.Transport, serve net.Listener, tracePath string, iface net.Listener, up *startup, preloaded *loadedNode, trying *auditioning, moving *switching) error {
	defer serve.Close()
	transport = cancellable(ctx, transport)
	stopServing := context.AfterFunc(ctx, func() {
		serve.Close()
		if iface != nil {
			iface.Close()
		}
	})
	defer stopServing()

	pre := preloaded
	if pre == nil {
		doneLoad := up.stage("load")
		pre = loadNode(spec)
		doneLoad()
	}
	if pre.worker != nil {
		defer pre.worker.Stop(context.Background(), func() {
			mlx.Sweep()
			mlx.ClearCache()
		})
	}
	if pre.err != nil {
		return pre.err
	}
	worker, head, draft := pre.worker, pre.head, pre.draft
	reportMemory(worker, "blocks loaded")

	// The head listens for the frame to come back round before it dials
	// onward: the last node connects here, and a ring where everyone dials
	// before listening cannot close.

	doneClose := up.stage("close the ring")
	ret, err := ring.ListenReturn(transport)
	if err != nil {
		return err
	}
	defer ret.Close()
	go func() {
		if err := ret.Serve(); err != nil {
			slog.Error("ring return listener stopped", "error", err)
		}
	}()

	next, err := ring.DialLink(transport, "next", spec.Next, linkTimeout(spec))
	if err != nil {
		return err
	}
	defer next.Close()
	next.Simulate(spec.SimulatedLatency)

	pipeline, err := agent.NewRingModel(head, next, ret, describeStages(spec))
	if err != nil {
		return err
	}
	pipeline.Compress(spec.Compress)
	if spec.Compress != "" {
		slog.Info("prompt chunks travel compressed", "encoding", spec.Compress)
	}

	// One stream feeds the durable trace and the live console. A dashboard on
	// a separately-derived feed would eventually disagree with the benchmark,
	// and the disagreement would stay invisible.
	events := trace.NewBroadcaster()
	var sink io.Writer = events

	if tracePath != "" {
		// Truncate rather than append. A trace describes one session: the block
		// ranges, the ring order and the node clocks are all properties of the
		// session that wrote it, and none of them carries a marker saying so.
		// Appending a second session to the first therefore produces a file that
		// parses cleanly and describes nothing -- two allocations' stages
		// averaged together, and a clock that runs backwards in the middle.
		//
		// That is not hypothetical. A cancelled run left its trace behind, the
		// next run appended to it, and the summary reported a bottleneck that
		// was the mean of two different plans.
		//
		// Keeping an old trace is the caller's business, and renaming a file is
		// something a caller can do; recovering two sessions from one file is
		// not.
		f, err := os.OpenFile(tracePath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return fmt.Errorf("open trace: %w", err)
		}
		defer f.Close()
		sink = io.MultiWriter(f, events)
	}
	pipeline.Trace(trace.NewRecorder(sink, "pipeline", "head", spec.Blocks))

	// Every stage must start from the same offset, or their positions have
	// already drifted before a single token is processed.
	if err := pipeline.Align(); err != nil {
		doneClose()
		return fmt.Errorf("align stages: %w", err)
	}
	reportMemory(worker, "ring closed")

	// A drafter chosen on cost is tried against the target before anyone is
	// served, with the others that fit its room, and the one measurement
	// favours is the one attached.
	if trying != nil && len(trying.candidates) > 0 {
		// Trying drafters is optional too: one MLX cannot fit ends the
		// audition, not the session, which then serves without a drafter.
		doneAudition := up.stage("audition drafters")
		var name, local string
		err := optional(func() error {
			var err error
			name, local, err = audition(worker, pipeline, trying)
			return err
		})
		doneAudition()
		if err != nil {
			slog.Warn("serving without a drafter: the audition failed", "error", err)
			name, local = "", ""
		}
		spec.Drafter, spec.DrafterName, draft = local, name, nil
		if local != "" {
			if draft, err = loadDrafter(worker, local); err != nil {
				slog.Warn("serving without a drafter: the one kept could not be loaded", "drafter", name, "error", err)
				spec.Drafter, spec.DrafterName, draft = "", "", nil
			}
		}
	}

	runner := Runner{
		Requests:  make(chan Request),
		mlxThread: worker,
		// What the session planned for. Zero leaves the runner its default;
		// anything else is the figure the planner already set memory aside for,
		// and admitting a different number than was reserved is how the two
		// ends of one decision come to disagree without anything reporting it.
		concurrency: spec.Concurrency,
		// And no longer a request than its cache was reserved for.
		contextCap: spec.Context,
		// How the head speculates, where the plan holds it fixed.
		draftDepth: spec.DraftDepth,
		noPreDraft: spec.NoPreDraft,
	}
	// Attach builds caches and the sampler, which touch MLX, so it hops — but
	// as one operation rather than as the outer wrapper it used to be.
	if err := worker.Do(context.Background(), func() error {
		if err := runner.Attach(pipeline); err != nil {
			return err
		}
		if draft == nil {
			return nil
		}
		return runner.AttachDrafter(draft.Model)
	}); err != nil {
		return err
	}
	held := ""
	if draft != nil {
		held = cmp.Or(spec.DrafterName, spec.Drafter)
		runner.RecordDrafting(recordDrafting(held, cmp.Or(spec.ModelName, spec.Model)))
	}
	// The head moves between the drafters it has on disk as it serves, where
	// the plan left it any to move between.
	if moving != nil {
		sw := &switcher{
			switching: moving, worker: worker, runner: &runner, pipeline: pipeline,
			held: held, shard: draft, live: map[string]session.Tally{},
		}
		if draft != nil {
			runner.RecordDrafting(sw.recorder(held))
		}
		go sw.run(ctx)
	}
	// A head built by Attach has no grammar engine to release, but the shutdown
	// belongs with the construction rather than with what the runner happens to
	// hold today.
	defer runner.Close()

	doneClose()
	up.done()
	reportMemory(worker, "serving")

	slog.Info("ring head ready",
		"blocks", spec.Blocks, "nodes", len(spec.Stages)+1,
		"next", spec.Next, "return", ret.Addr(),
		"context", runner.contextLength, "serve", serve.Addr())

	// The head serves the same endpoints an unsplit runner does, so nothing
	// above it can tell the model is split, plus one the dashboard reads.
	mux := runner.newMux(func() uint64 {
		return uint64(mlx.ActiveMemory() + mlx.CacheMemory())
	})
	console.Register(mux, events, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(describeTopology(pipeline, spec)); err != nil {
			slog.Error("encode topology", "error", err)
		}
	})

	slog.Info("console ready", "url", fmt.Sprintf("http://%s/", serve.Addr()))

	// Members serve this same interface at their own address by proxying to
	// here. A relayed session has no address for them to proxy to, so the head
	// also answers on a stream the rendezvous pairs them with.
	if iface != nil {
		defer iface.Close()
		go func() {
			if err := http.Serve(iface, mux); err != nil && !errors.Is(err, net.ErrClosed) {
				slog.Error("the interface stopped answering members", "error", err)
			}
		}()
		slog.Info("serving the interface to members through the rendezvous")
	}

	err = runner.RunOn(serve, mux)
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	return err
}

// describeTopology reports the shape of the pipeline: which node holds which
// blocks, and where each one is. It is what a dashboard renders and what a
// future coordinator would use to check a plan against reality.
// describeStages renders the nodes downstream from the launch flags. The head
// does not talk to them directly in a ring, so their details come from the plan
// rather than from a connection.
func describeStages(spec ring.NodeSpec) []agent.StageInfo {
	out := make([]agent.StageInfo, 0, len(spec.Stages))
	for i, addr := range spec.Stages {
		blocks := ""
		if i < len(spec.StageBlocks) {
			blocks = spec.StageBlocks[i].String()
		}
		role := "middle"
		if i == len(spec.Stages)-1 {
			role = shard.Tail.String()
		}
		out = append(out, agent.StageInfo{
			Name: fmt.Sprintf("stage%d", i+1), Blocks: blocks, Address: addr, Role: role,
		})
	}
	return out
}

func describeTopology(pipeline *agent.RingModel, spec ring.NodeSpec) map[string]any {
	nodes := []map[string]any{{
		"index":   0,
		"name":    "head",
		"blocks":  spec.Blocks.String(),
		"start":   spec.Blocks.Start,
		"end":     spec.Blocks.End,
		"role":    spec.Assignment().Role.String(),
		"address": "local",
	}}

	for i, s := range pipeline.Stages() {
		nodes = append(nodes, map[string]any{
			"index":   i + 1,
			"name":    s.Name,
			"blocks":  s.Blocks,
			"role":    s.Role,
			"address": s.Address,
		})
	}

	return map[string]any{
		"topology":    "ring",
		"model":       spec.Model,
		"blocks":      spec.TotalBlocks,
		"tied":        spec.TiedEmbeddings,
		"stage_count": len(nodes),
		"nodes":       nodes,
	}
}

// linkTimeout is how long to wait for the successor to start listening.
//
// A peer that is not listening yet is usually one still fetching weights, and
// on a fleet whose members hold different shares over links of different speeds
// they finish minutes apart. The old fixed three minutes was a rule the larger
// models broke: the node that finished first gave up on the one that finished
// last and reported it as the rendezvous failing to reply.
func linkTimeout(spec ring.NodeSpec) time.Duration {
	if spec.LinkTimeout > 0 {
		return spec.LinkTimeout
	}
	return 3 * time.Minute
}

// loadedNode is what a node holds, loaded before its ring is wired: a stage's
// shard, or the head's thread, shard and drafter.
type loadedNode struct {
	stage       *agent.Shard
	worker      *mlxthread.Thread
	head, draft *agent.Shard
	err         error
}

// preload starts loading what spec holds and returns a wait for it. Loading
// needs the disk and the device and no network, so a session starts it before
// finding the paths to its neighbours, which need the network and neither of
// the others, and the node serves once both are done.
func preload(spec ring.NodeSpec, setup *session.Setup) func() *loadedNode {
	done := make(chan *loadedNode, 1)
	go func() {
		doneLoad := setup.Stage("load")
		done <- loadNode(spec)
		doneLoad()
	}()
	// Waited on by whoever serves the node, and again by whoever tears it
	// down, which must not free what a load is still building.
	return sync.OnceValue(func() *loadedNode { return <-done })
}

// release stops every thread the node runs MLX work on, once what is queued
// on them is done, so that nothing touches its arrays again. Safe to call
// more than once, and on a node that failed to load.
func (n *loadedNode) release() {
	if n == nil {
		return
	}
	if n.worker != nil {
		_ = n.worker.Stop(context.Background(), nil)
	}
	_ = n.stage.Stop()
}

// loadNode loads what spec holds.
func loadNode(spec ring.NodeSpec) *loadedNode {
	if !spec.Head {
		s, err := agent.LoadForRing(spec)
		return &loadedNode{stage: s, err: err}
	}
	worker, err := agent.StartThread("shardhead")
	if err != nil {
		return &loadedNode{err: err}
	}
	out := &loadedNode{worker: worker}
	fail := func(err error) *loadedNode {
		out.err = err
		return out
	}

	// The head's shard takes the worker as its own thread, and is loaded from
	// outside it rather than within.
	//
	// It used to be loaded with a nil thread, because the runner held the worker
	// for a whole request and hopping onto a worker from inside that worker
	// waits on itself. The runner now takes the thread one operation at a time
	// so that waiting on the ring leaves it free, which means the shard must hop
	// like everything else — and this call must stay outside any hop of its own.
	out.head, err = agent.Load(worker, agent.Config{
		ModelName:  spec.Model,
		Assignment: spec.Assignment(),
		Model:      spec.ModelSpec(),
	})
	if err != nil {
		return fail(fmt.Errorf("load head shard: %w", err))
	}
	out.head.SetKVBudget(spec.KVBudget)

	// A drafter is a whole model on this machine: every block, with both the
	// embedding and the final norm, loaded through the same path as a shard.
	// One still to be auditioned is loaded only once the audition keeps it.
	//
	// The head serves without one it cannot load: the drafter only makes the
	// ring faster, and a session that stops because of it is worse than one
	// that runs slower.
	if spec.Drafter != "" && len(spec.Auditions) == 0 {
		var err error
		if out.draft, err = loadDrafter(worker, spec.Drafter); err != nil {
			slog.Warn("serving without a drafter: it could not be loaded", "drafter", spec.Drafter, "error", err)
			out.draft = nil
		}
	}
	return out
}

// loadDrafter loads a drafter whole on the head's thread: every block, with
// both the embedding and the final norm, through the same path as a shard. Its
// arrays belong to an owner of its own, so the head can unload it to hold
// another mid-session.
//
// A drafter is something the head can serve without, so one that does not fit
// in what the device has free is refused before loading starts, and one MLX
// cannot allocate is returned as an error rather than ending the process.
func loadDrafter(worker *mlxthread.Thread, local string) (*agent.Shard, error) {
	return loadWhole(worker, local, "drafter:"+local)
}

// loadWhole loads local whole under owner, as something optional: checked
// against the device's free memory first, and recovered from if MLX refuses it.
func loadWhole(worker *mlxthread.Thread, local, owner string) (*agent.Shard, error) {
	dspec, err := model.Inspect(local)
	if err != nil {
		return nil, fmt.Errorf("inspect drafter %s: %w", local, err)
	}
	if err := roomNow(worker, weightsOf(dspec)); err != nil {
		return nil, fmt.Errorf("drafter %s: %w", local, err)
	}
	var s *agent.Shard
	err = optional(func() error {
		var err error
		s, err = agent.LoadAs(worker, agent.Config{
			ModelName:  local,
			Assignment: shard.Assignment{Range: shard.Range{Start: 0, End: dspec.Blocks}, Role: shard.Head | shard.Tail},
			Model:      dspec,
		}, owner)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("load drafter %s: %w", local, err)
	}
	return s, nil
}

// reportMemory says what the device holds at a point in the head's setup.
//
// The head's memory decides what it can admit and which drafters it can
// hold, and a head that held twice its blocks' weights refused every drafter
// and then every request, with nothing saying where the memory had gone.
func reportMemory(worker *mlxthread.Thread, at string) {
	var active, peak, limit int
	_ = worker.Do(context.Background(), func() error {
		active, peak = mlx.ActiveMemory(), mlx.PeakMemory()
		limit, _ = mlx.UsableMemory()
		return nil
	})
	within, spilled := mlx.Within()
	slog.Info("memory", "at", at, "active", mlx.PrettyBytes(active), "peak", mlx.PrettyBytes(peak), "usable", mlx.PrettyBytes(limit),
		"share", mlx.PrettyBytes(int(within)), "parked", mlx.PrettyBytes(int(spilled)))
}

// weightsOf is what holding a whole model's weights takes.
func weightsOf(spec shard.Model) int64 {
	return int64(spec.Blocks)*spec.BlockBytes + spec.HeadResident
}

// ErrNoRoom is something optional that the device does not have the free
// memory to hold.
var ErrNoRoom = errors.New("not enough free device memory")

// roomNow reports whether the device has need bytes free, with a margin to
// spare, before anything is allocated for them.
//
// The planner decides what a head has room for, and this does not replace
// it: it is what stops a plan that was wrong, or a device with less free than
// the plan assumed, from ending the process. A 3090 planned with room it did
// not have ran out of memory loading a drafter and took the group with it.
// Where the device will not say what it has, the load is left to try, and to
// fail recoverably (optional).
func roomNow(worker *mlxthread.Thread, need int64) error {
	var limit, active int
	if err := worker.Do(context.Background(), func() error {
		mlx.ClearCache()
		var err error
		limit, err = mlx.UsableMemory()
		active = mlx.ActiveMemory()
		return err
	}); err != nil || limit <= 0 {
		return nil //nolint:nilerr // a device that will not say is left to the load, which fails recoverably
	}
	// A machine keeping to a share has that much, and what it has parked
	// off the device, which MLX counts as in use, on top.
	if within, spilled := mlx.Within(); within > 0 {
		limit = min(limit, int(within)) + int(spilled)
	}
	free := int64(limit - active)
	margin := workingMargin(int64(limit))
	if need+margin > free {
		return fmt.Errorf("%w: needs %.1f GiB and %.1f GiB to spare, and %.1f GiB is free",
			ErrNoRoom, gib(need), gib(margin), gib(free))
	}
	return nil
}

func gib(n int64) float64 { return float64(n) / (1 << 30) }

// optional runs fn, which does something the session can do without, and
// returns MLX refusing it, running out of memory above all, as an error
// rather than letting it end the process. Anything else that panics is a bug,
// and still does.
func optional(fn func() error) (err error) {
	defer func() {
		r := recover()
		if r == nil {
			return
		}
		e, ok := mlx.AsError(r)
		if !ok {
			panic(r)
		}
		err = fmt.Errorf("mlx: %w", e)
	}()
	return fn()
}

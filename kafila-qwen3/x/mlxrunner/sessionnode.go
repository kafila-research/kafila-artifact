package mlxrunner

import (
	"cmp"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"net"
	"os"
	"runtime"
	"time"

	"github.com/kafila-research/protocol/direct"
	"github.com/kafila-research/protocol/reach"
	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/x/cluster/ring"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// ExecuteSession runs one machine's part of a session.
//
// A session is the ring with the hand-written flags removed. `--host` opens one
// and waits for members; `--join` attaches to one and does as it is told. Both
// end up calling exactly the same code the manual --shard path does, because
// the difference between a session and a hand-configured cluster is only where
// the block ranges and addresses came from.
func ExecuteSession(args []string) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))

	var (
		host        bool
		join        string
		modelName   string
		members     int
		listen      string
		port        int
		httpPort    int
		tracePath   string
		name        string
		wait        time.Duration
		rvAddr      string
		code        string
		serveRv     string
		recordDir   string
		sim         simulated
		relayOnly   bool
		pinHead     bool
		baseline    string
		countRelays bool
		concurrency int
		contextLen  int
	)

	fs := flag.NewFlagSet("session", flag.ExitOnError)
	fs.BoolVar(&host, "host", false, "open a session and wait for members to join")
	fs.StringVar(&join, "join", "", "address of a session to join, as host:port")
	fs.StringVar(&modelName, "model", "", "model to run; with none, the host is shown what these machines can run once they have joined (host only)")
	fs.IntVar(&members, "members", 2, "how many machines the session will have, including the host (host only)")
	fs.StringVar(&listen, "listen", ":9400", "address to accept joins on (host only)")
	fs.IntVar(&port, "port", 9301, "port this machine will accept ring frames on")
	fs.IntVar(&httpPort, "serve", 9300, "port this machine serves the runner interface and console on; a member proxies it to the host")
	fs.StringVar(&tracePath, "trace", "", "write the NDJSON span stream here, if this machine turns out to be the head")
	fs.StringVar(&name, "name", "", "how this machine appears in the session (defaults to the hostname)")
	fs.DurationVar(&wait, "wait", 10*time.Minute, "how long to wait for the session to fill")
	fs.StringVar(&rvAddr, "rendezvous", "", "address of a rendezvous service; with this, no machine needs to be reachable from outside")
	fs.StringVar(&code, "code", "", "session code to join (with --rendezvous)")
	fs.StringVar(&serveRv, "serve-rendezvous", "", "run the rendezvous service on this address and nothing else")
	fs.StringVar(&recordDir, "record", session.DefaultRecordDir(),
		"directory for per-session records; \"off\" to disable")
	fs.Float64Var(&sim.bandwidth, "simulate-bandwidth", 0,
		"declare this machine's memory bandwidth in GB/s, standing in for a device this deployment does not have")
	fs.Float64Var(&sim.overhead, "simulate-overhead", 0,
		"declare this machine's per-token overhead in microseconds, standing in for a device this deployment does not have")
	fs.Float64Var(&sim.profBlockUs, "profile-block-us", 0,
		"what one block was measured costing on this machine, in microseconds, from an earlier pass; what --baseline pipeedge divides by")
	fs.Float64Var(&sim.profHeadUs, "profile-head-us", 0,
		"what being the head was measured costing on this machine on top of its blocks, in microseconds")
	fs.BoolVar(&relayOnly, "relay-only", false,
		"do not attempt direct paths; carry every edge over the rendezvous")
	fs.BoolVar(&pinHead, "pin-head", false,
		"keep the head on this machine whatever the plan prefers; the control for measuring what moving it is worth")
	fs.StringVar(&baseline, "baseline", "",
		"plan a different way: \"even\" for equal shares, \"memory\" for shares proportional to memory, \"pipeedge\" to divide by measured per-block cost (needs --profile-block-us on every member)")
	fs.IntVar(&concurrency, "concurrency", 0,
		"how many requests this session will serve at once; the planner reserves cache for that many (0 means the runner's own default)")
	fs.IntVar(&contextLen, "context", 0,
		"the longest prompt this session will serve; the planner reserves cache for that many tokens per request (0 means the model's own maximum)")
	fs.BoolVar(&countRelays, "count-relays", false,
		"order the ring by counting relayed edges rather than by what its edges cost; the control for the ordering rule")
	if err := fs.Parse(args); err != nil {
		return err
	}

	// An unrecognised baseline divides evenly, because that is what the switch
	// in session.baseline falls through to. A typo would therefore run a real
	// session, serve real tokens, and record a cell under a name that does not
	// describe what it ran. A sweep is a batch of labels attached to
	// measurements, and a label that silently means something else is worse
	// than a crash, so this is a crash.
	switch baseline {
	case "", "even", "memory", "pipeedge":
	default:
		return fmt.Errorf("unknown --baseline %q: use even, memory or pipeedge", baseline)
	}

	// The rendezvous is a service, not a session role: it holds no model and
	// sees no prompt, it only introduces machines and carries bytes between
	// ones that cannot reach each other. Running it from the same binary keeps
	// deployment to one artifact.
	if serveRv != "" {
		srv := rendezvous.NewServer()
		ln, err := net.Listen("tcp", serveRv)
		if err != nil {
			return fmt.Errorf("mlxrunner: rendezvous listen on %s: %w", serveRv, err)
		}
		fmt.Fprintf(os.Stderr, "\n  rendezvous on %s\n  hosts and members reach it outbound; neither has to be reachable\n\n", ln.Addr())
		return srv.Serve(ln)
	}

	if host == (join != "") && rvAddr == "" {
		return fmt.Errorf("mlxrunner: pass exactly one of --host or --join")
	}
	if rvAddr != "" && !host && code == "" {
		return fmt.Errorf("mlxrunner: joining through a rendezvous needs --code")
	}
	if name == "" {
		if h, err := os.Hostname(); err == nil {
			name = h
		} else {
			name = "unnamed"
		}
	}

	// With a rendezvous nobody has to be reachable from outside, which is the
	// only arrangement that works for people who will not configure a router.
	// Without one, the old behaviour: somebody must be dialable.
	if rvAddr != "" {
		if host {
			return hostViaRendezvous(modelName, members, rvAddr, httpPort, tracePath, recordDir, name, sim, relayOnly, pinHead, baseline, countRelays, concurrency, contextLen, wait)
		}
		return joinViaRendezvous(rvAddr, code, name, recordDir, tracePath, httpPort, sim, relayOnly, pinHead, baseline, wait)
	}

	if host {
		return hostSession(modelName, members, listen, port, httpPort, tracePath, name, sim, wait)
	}
	return joinSession(join, port, httpPort, name, tracePath, sim, wait)
}

// capability reports what this machine can carry.
//
// The figure that matters is MLX's recommended working set rather than total
// system memory: on unified memory the two differ a great deal, and the larger
// number would consistently promise more than the machine can hold.
// measureReach probes this machine's network against the rendezvous.
//
// A failure here is not fatal and must not be. The probe is instrumentation:
// a session forms and serves whether or not anyone knows why its edges are
// slow, and refusing to start because a measurement failed would trade the
// thing for the study of it.
// The socket is the caller's because the answer is only about that socket: the
// reflexive address it reports is what a peer will be told to aim at, and the
// data plane has to send from the same one or the mapping will be a different
// mapping. This must run before QUIC takes the socket over.
func measureReach(pc net.PacketConn, rvAddr string) *reach.Behaviour {
	b, err := reach.ProbeVia(pc, rvAddr, 3*time.Second)
	if err != nil {
		slog.Warn("could not measure this machine's network; planning without it", "error", err)
		return nil
	}
	slog.Info("network measured",
		"class", b.Classify(), "mapping", b.Mapping, "filtering", b.Filtering,
		"udp_blocked", b.UDPBlocked)
	if b.UDPBlocked {
		slog.Warn("no UDP reply from the rendezvous: this machine's traffic will be relayed")
	}
	return &b
}

// establishPaths tries to replace this node's relayed edges with direct ones.
//
// It returns the transport the ring should use either way. Everything here is
// best-effort by design: an edge with no direct path is relayed, which §10 of
// the protocol ranks as the ordinary second choice rather than a failure, and a
// node with no data plane at all behaves exactly as it did before traversal
// existed.
//
// The outcomes are logged against what the reachability classification
// predicted, because the interesting number is not how many edges went direct
// but how often the prediction was wrong about real equipment.
func establishPaths(
	rv *rendezvous.Session,
	dp *dataPlane,
	cap session.Capability,
	plan session.Plan,
	memberID int,
	relayOnly bool,
	setup *session.Setup,
) (ring.Transport, []session.EdgeOutcome) {
	relay := rv.TransportFor(session.StreamRing)
	if dp == nil {
		return relay, nil
	}

	// Asked for the relay and nothing else. A direct path is the faster one when
	// it works, and whether it works on a given pair of networks is exactly what
	// is not known -- so being able to hold the path fixed is what lets relayed
	// and direct be compared on one pair instead of across two sessions that
	// differ in more than the path.
	if relayOnly {
		slog.Info("not attempting direct paths; every edge here is relayed")
		return relay, nil
	}

	next, prev := plan.Neighbours(memberID)
	if next == "" && prev == "" {
		return relay, nil
	}

	e, err := direct.New(dp.conn, dp.id, nil)
	if err != nil {
		slog.Warn("no direct endpoint; every edge here will be relayed", "error", err)
		return relay, nil
	}

	reflexive := ""
	if cap.Reach != nil {
		reflexive = cap.Reach.Reflexive
	}
	mine := direct.Candidate{
		Reflexive:   reflexive,
		Local:       dp.local,
		Fingerprint: dp.id.Fingerprint,
	}

	paths := session.NewPaths(relay, e)

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	slog.Info("attempting direct paths", "next", next, "prev", prev)
	doneTraverse := setup.Stage("traverse")
	edges := session.Traverse(ctx, rv, e, paths, mine, next, prev, 20*time.Second)
	doneTraverse()

	for _, o := range edges {
		if o.Direct {
			slog.Info("edge went direct", "peer", o.Peer, "at", o.Addr, "took", o.Took)
		} else {
			slog.Info("edge stays relayed", "peer", o.Peer, "took", o.Took, "reason", o.Error)
		}
	}
	return paths, edges
}

// writeRecord saves this node's account of the session.
//
// Failing to write one is never fatal. The record exists to make sessions
// measurable, and a session that runs is worth more than a session that refused
// to start because a directory was not writable.
// It is written twice: once as soon as the session has formed, and again once
// the ring is serving. The first write means a session that hangs while loading
// still leaves an account of how it formed — which is exactly the session worth
// having a record of — and the second fills in the stages that only exist after
// it.
func writeRecord(dir string, r session.Record, setup *session.Setup) *startup {
	if dir == "" || dir == "off" {
		return nil
	}
	write := func() {
		r.Setup, r.Total = setup.Stages()
		path, err := r.Write(dir)
		if err != nil {
			slog.Warn("could not write the session record", "error", err)
			return
		}
		slog.Info("session recorded", "path", path, "setup", r.Total)
	}
	write()
	return &startup{setup: setup, flush: write}
}

// dataPlane is the socket a node's direct paths are built on, the key it will be
// known by, and what it learned about its own network from that socket.
//
// One socket, opened once. The reachability probe, the hole punch and QUIC all
// use it, because a NAT mapping belongs to a source tuple: measuring on one
// socket and sending from another describes a mapping the data never travels
// over. The probe runs here, before anything takes the socket over, since
// quic.Transport forbids reading and writing it directly afterwards.
type dataPlane struct {
	conn  net.PacketConn
	id    *direct.Identity
	local string
}

// openDataPlane prepares the socket and measures it, and reports the capability
// that goes to the other members.
//
// Failing to open it is not fatal. A node with no data plane still forms a
// session and still serves; every edge to it is simply relayed, which is what
// happened before traversal existed.
func openDataPlane(name, rvAddr string, servePort int, sim simulated, setup *session.Setup) (*dataPlane, session.Capability) {
	cap := capability(name, 0, servePort, sim)

	pc, err := net.ListenPacket("udp", ":0")
	if err != nil {
		slog.Warn("no UDP socket for direct paths; every edge here will be relayed", "error", err)
		return nil, cap
	}

	// Measured before the socket is handed to QUIC, and reported as part of the
	// capability so the host is planning with it rather than after the fact.
	doneProbe := setup.Stage("probe")
	cap.Reach = measureReach(pc, rvAddr)
	doneProbe()

	id, err := direct.NewIdentity()
	if err != nil {
		slog.Warn("no key for direct paths; every edge here will be relayed", "error", err)
		pc.Close()
		return nil, cap
	}

	dp := &dataPlane{conn: pc, id: id, local: localUDPAddr(pc, rvAddr)}
	cap.Direct = &session.DirectAddr{Fingerprint: id.Fingerprint, Local: dp.local}
	return dp, cap
}

// localUDPAddr is this machine's address on its own network, at the port the
// data plane is using.
//
// The socket is bound to every interface, so its own LocalAddr says 0.0.0.0 and
// names nothing a peer could aim at. The address that matters is the one the
// kernel would choose to reach the rendezvous, which is also the one a member on
// the same network would find us at. Nothing is sent; connecting a UDP socket
// only picks a route.
func localUDPAddr(pc net.PacketConn, rvAddr string) string {
	_, port, err := net.SplitHostPort(pc.LocalAddr().String())
	if err != nil {
		return ""
	}
	probe, err := net.Dial("udp", rvAddr)
	if err != nil {
		return ""
	}
	defer probe.Close()
	host, _, err := net.SplitHostPort(probe.LocalAddr().String())
	if err != nil {
		return ""
	}
	return net.JoinHostPort(host, port)
}

// simulated is device figures declared on the command line rather than measured.
//
// The same idea as --simulate-latency, and reported the same way: it stands in
// for hardware a deployment does not physically have, and everywhere it appears
// it is marked as simulated so that no measurement can be mistaken for one.
//
// It exists because the planner's decisions can only be exercised on a fleet
// that differs, and a fleet that differs is not always available. It is also the
// answer for a machine whose probes fail, which would otherwise be planned for
// as unknown.
type simulated struct {
	bandwidth float64 // GB/s
	overhead  float64 // microseconds a token

	// Measured, not simulated.
	//
	// These ride in the same struct because they arrive the same way -- declared
	// on the command line -- and travel the same path to the capability, and
	// threading a second parameter through six signatures to keep them apart
	// would say less than this comment does. apply keeps them apart where it
	// matters: a profiled figure describes this machine, measured on this
	// machine by a pass that had the weights resident, so it must not set
	// Simulated and must not be mistaken for hardware this deployment lacks.
	profBlockUs float64
	profHeadUs  float64
}

func (s simulated) any() bool      { return s.bandwidth > 0 || s.overhead > 0 }
func (s simulated) profiled() bool { return s.profBlockUs > 0 }

// apply overrides what the device said about itself.
func (s simulated) apply(c *session.Capability) {
	if s.profiled() {
		c.ProfiledBlockUs = s.profBlockUs
		c.ProfiledHeadUs = s.profHeadUs
		slog.Info("this machine is reporting a per-block cost measured by an earlier pass",
			"block_us", s.profBlockUs, "head_us", s.profHeadUs)
	}
	if !s.any() {
		return
	}
	if s.bandwidth > 0 {
		c.Bandwidth = s.bandwidth
	}
	if s.overhead > 0 {
		c.Dispatch = s.overhead
	}
	c.Simulated = true
	slog.Warn("this machine is reporting declared figures, not measured ones",
		"bandwidth_gbps", c.Bandwidth, "overhead_us", c.Dispatch)
}

func capability(name string, port, servePort int, sim simulated) session.Capability {
	c := session.Capability{Name: name, Port: port, ServePort: servePort}

	// Every MLX call below happens on a locked OS thread.
	//
	// This is not defensive. MLX's streams are thread-local, and asking a
	// device about itself touches the default stream, so doing it from an
	// ordinary goroutine that the scheduler may move is undefined. Metal
	// tolerates it and CUDA does not: on CUDA this crashed in DefaultStream
	// before the member had even joined, which is the whole reason the runner
	// keeps its MLX work on one locked thread rather than trusting it to
	// stay put.
	done := make(chan struct{})
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		defer close(done)

		// The cached default stream belongs to whichever thread built it. This
		// thread is about to build one and then go away, so the cache is
		// dropped on the way out and the next thread to need MLX binds its own.
		defer mlx.BindThread()

		if err := mlx.CheckInit(); err != nil {
			slog.Warn("MLX did not load; this machine cannot hold a shard", "error", err)
			return
		}
		mlx.BindThread()

		c.GPU = mlx.GPUIsAvailable()
		if c.GPU {
			mlx.SetDefaultDeviceGPU()
		}
		// Timed here, on the thread MLX is bound to, and before anything else
		// competes for the device.
		//
		// Bandwidth is the one the planner divides by: generating a token reads
		// every weight once, so a stage costs about what it costs to read what
		// it holds. Arithmetic throughput is kept beside it because the two
		// disagree — 5.09x against 2.43x on the one pair measured — and a
		// session that records both can say which was right (cost.go).
		// A figure that has been declared is not measured. Probing for it would
		// be startup time spent on an answer that is about to be thrown away,
		// and on a device whose driver stack cannot run the probe it is the
		// difference between a session and no session.
		if sim.bandwidth <= 0 {
			c.Bandwidth = mlx.MemoryBandwidth()
		}
		if sim.overhead <= 0 {
			c.Dispatch = mlx.DispatchOverhead()
		}
		c.Compute = mlx.MatmulThroughput()
		slog.Info("device measured",
			"bandwidth_gbps", c.Bandwidth, "dispatch_us", c.Dispatch, "compute_gflops", c.Compute)

		if ws, err := mlx.UsableMemory(); err == nil {
			c.WorkingSet = int64(ws)
		} else {
			// A machine that cannot say how much memory it has is planned for
			// as unknown, which the planner treats conservatively. It is not
			// treated as zero: a 24 GB card reporting nothing would otherwise
			// be handed the fewest blocks in the session.
			slog.Warn("could not read a usable memory figure; the planner will treat this machine as unknown",
				"error", err)
		}
	}()
	<-done

	// Last, so that a declared figure wins over a measured one rather than the
	// other way round. Not deferred: a deferred call would run after the return
	// value had already been copied, and the override would be silently lost.
	sim.apply(&c)

	return c
}

// runAssigned runs whichever half of the ring this machine turned out to be.
//
// This is the inversion the movable head needed. It used to be that the host ran
// the head and a member ran a shard, and the two were different functions
// because they were different machines; now the plan says which, and both
// entrypoints come here to find out. A host that is not the head proxies to
// whoever is, exactly as a member does, and a member that is the head serves the
// interface, exactly as the host did.
//
// rv is how a non-head reaches the head and how a head is reached, and may be
// nil for a directly-addressed session where everyone has a dialable address.
func runAssigned(
	rv *rendezvous.Session,
	plan session.Plan,
	a session.Assignment,
	transport ring.Transport,
	httpPort int,
	tracePath string,
	up *startup,
	local string,
	wait time.Duration,
) error {
	spec := ring.NodeSpec{
		// However long this session was willing to wait for members to arrive,
		// it should be willing to wait for them to be ready.
		LinkTimeout: wait,
		// What to open, which is the shard this machine holds and not
		// necessarily the model: a machine that fetched only its own blocks
		// has them stored under a name saying so.
		Model:          local,
		Blocks:         a.Blocks,
		Head:           a.Head,
		Tail:           a.Tail,
		Listen:         a.Listen,
		TotalBlocks:    plan.TotalBlocks,
		TiedEmbeddings: plan.TiedEmbeddings,
		Next:           a.Next,
	}

	if !a.Head {
		// The same interface the head has, at this machine's own address.
		//
		// Only the head can answer a prompt — it owns the embedding, the output
		// projection and the sampler — so this forwards rather than answering.
		// What it buys is that a machine is in the session it is holding a shard
		// for, instead of lending out a GPU and prompting somewhere else. It is
		// worth as much to a host that is not the head as to any other member.
		proxy, err := proxyToHead(rv, plan, httpPort)
		if err != nil {
			return err
		}
		defer proxy.Close()

		fmt.Fprintf(os.Stderr, "\n  holding blocks %s of %s\n"+
			"  chat and console: http://127.0.0.1:%d  (answered by the head)\n\n",
			a.Blocks, plan.Model, httpPort)

		return serveShardNode(spec, transport, up)
	}

	// Reporting only — the head does not dial these, it dials its successor like
	// everyone else — but without them the console cannot say who holds what.
	spec.Stages, spec.StageBlocks = plan.Downstream()

	// Members may not be able to dial this machine, so the interface is offered
	// on a rendezvous stream of its own as well as on the local socket. Its own
	// stream, because the ring is already using one: paired on the peer alone, a
	// member asking for the interface would be handed the ring's listener.
	var ifaceLn net.Listener
	if rv != nil {
		ln, err := rv.TransportFor(session.StreamHTTP).Listen()
		if err != nil {
			return fmt.Errorf("mlxrunner: serve the interface to members: %w", err)
		}
		ifaceLn = ln
	}

	fmt.Fprintf(os.Stderr, "\n  head: holding blocks %s of %s and answering prompts\n"+
		"  chat and console: http://127.0.0.1:%d\n\n",
		a.Blocks, plan.Model, httpPort)

	return runHeadNode(spec, transport, httpPort, tracePath, ifaceLn, up)
}

// proxyToHead gives this machine the head's interface at its own address.
//
// Two ways to reach it, and the plan says which is available. An address, where
// the head is dialable; otherwise a stream the rendezvous pairs, because the
// address in the plan is the one thing a member behind NAT cannot use.
func proxyToHead(rv *rendezvous.Session, plan session.Plan, httpPort int) (*session.Proxy, error) {
	listen := fmt.Sprintf(":%d", httpPort)

	if addr := plan.ServeAddr; addr != "" {
		return session.Serve(listen, addr)
	}

	head := plan.HeadPeer()
	if rv == nil || head == "" {
		return nil, fmt.Errorf("mlxrunner: the plan names no head to send prompts to")
	}
	return session.ServeRelayed(listen, head, func(ctx context.Context) (net.Conn, error) {
		return rv.DialStream(head, session.StreamHTTP, 30*time.Second)
	})
}

func hostSession(modelName string, members int, listen string, port, httpPort int,
	tracePath, name string, sim simulated, wait time.Duration,
) error {
	if modelName == "" {
		return fmt.Errorf("mlxrunner: a session host needs --model")
	}

	// The block count and tie flag come from the manifest. A planner that
	// guessed either would divide the wrong model.
	spec, err := model.Inspect(modelName)
	if err != nil {
		return err
	}

	c := session.NewCoordinator(modelName, spec, members)
	if err := c.Host(listen, capability(name, port, httpPort, sim)); err != nil {
		return err
	}
	defer c.Close()

	fmt.Fprintf(os.Stderr, "\n  session open on %s\n  model %s: %d blocks, waiting for %d machines\n\n"+
		"  on each other machine, run:\n    ollama runner --session --join <this-host>:%s\n\n",
		c.Addr(), modelName, spec.Blocks, members-1, portOf(listen))

	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()

	plan, err := c.WaitReady(ctx)
	if err != nil {
		return err
	}

	a, ok := plan.For(0)
	if !ok {
		return fmt.Errorf("mlxrunner: the plan has no assignment for the host")
	}

	slog.Info("session starting", "members", len(plan.Members), "blocks", plan.TotalBlocks,
		"head", a.Head)

	local, err := weightsFor(context.Background(), plan, a)
	if err != nil {
		return err
	}

	// Every node accepts on its own ring port, the head included: in a ring the
	// head has exactly one predecessor, so the frame coming back round arrives
	// on the same listener every other edge uses. The separate return port this
	// used to need was a leftover from the pipeline that preceded the ring.
	return runAssigned(nil, plan, a, ring.Direct{Address: a.Listen}, httpPort, tracePath, nil, local, wait)
}

func joinSession(host string, port, httpPort int, name, tracePath string, sim simulated, wait time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()

	plan, a, err := session.Join(ctx, host, capability(name, port, httpPort, sim))
	if err != nil {
		return err
	}

	local, err := weightsFor(context.Background(), plan, a)
	if err != nil {
		return err
	}

	return runAssigned(nil, plan, a, ring.Direct{Address: a.Listen}, httpPort, tracePath, nil, local, wait)
}

func portOf(listen string) string {
	for i := len(listen) - 1; i >= 0; i-- {
		if listen[i] == ':' {
			return listen[i+1:]
		}
	}
	return listen
}

// hostViaRendezvous opens a session that machines behind NAT can join.
//
// The host does not listen for anything. It dials out to the rendezvous, is
// given a code, and waits to be told who arrived; the ring is then wired from
// peer ids rather than addresses. Nothing here needs a forwarded port.
func hostViaRendezvous(modelName string, members int, rvAddr string,
	httpPort int, tracePath, recordDir, name string, sim simulated, relayOnly, pinHead bool, baseline string, countRelays bool, concurrency, contextLen int, wait time.Duration,
) error {
	// A model named up front is described up front, exactly as before. Naming
	// none defers the question until the machines that have to run it have
	// arrived, which is the only point at which it can be answered.
	var spec shard.Model
	if modelName != "" {
		var err error
		if spec, err = describe(modelName); err != nil {
			return err
		}
	}

	setup := session.NewSetup()
	dp, cap := openDataPlane(name, rvAddr, httpPort, sim, setup)
	blob, err := json.Marshal(cap)
	if err != nil {
		return err
	}

	// The model may not be settled yet, and the rendezvous does not need it to
	// be: a joiner learns what it is from the plan, which carries it already.
	rv, err := rendezvous.HostWith(rvAddr, modelName, members, name, blob)
	if err != nil {
		return fmt.Errorf("mlxrunner: reach the rendezvous at %s: %w", rvAddr, err)
	}
	defer rv.Close()

	fmt.Fprintf(os.Stderr, "\n  session code: %s\n  model %s: %d blocks, waiting for %d more machine(s)\n\n"+
		"  on each other machine, run:\n    ollama runner --session --rendezvous %s --code %s\n\n",
		rv.Code, modelName, spec.Blocks, members-1, rvAddr, rv.Code)

	doneWait := setup.Stage("wait for members")
	joined, err := rv.AwaitPeers(members, wait)
	doneWait()
	if err != nil {
		return err
	}

	// Now the group exists, so what it can run is answerable.
	if modelName == "" {
		everyone, err := session.MembersFrom(rv, cap, joined)
		if err != nil {
			return err
		}
		chosen, err := chooseModel(everyone, 0, 1)
		if err != nil {
			return err
		}
		modelName, spec = chosen.Name, chosen.Spec()
	}

	plan, err := session.Assemble(rv, modelName, spec, cap, joined, session.Policy{
		PinHead: pinHead, Baseline: baseline, CountRelays: countRelays,
		// What the runner will actually accept, so the cache it needs is
		// memory the planner has already set aside. Left unsaid, the planner
		// reserved for one request while the runner served four, and the
		// shortfall appears only at a context long enough to exhaust the
		// difference -- as an allocation failure on whichever node the fourth
		// request happened to reach.
		Concurrency: cmp.Or(concurrency, defaultConcurrency),

		// How long a prompt the plan must be able to serve. Left unsaid this is
		// the model's declared maximum, which is the cautious default and is
		// sometimes an impossible one: cache is reserved per block per request,
		// so a 40960-token maximum reserved for four requests can consume more
		// of a fleet than the weights do. Five machines holding 100 GB could
		// carry qwen3-32b's 65.5 GB of weights and still be told they had room
		// for 55 of its 64 blocks.
		//
		// A deployment that knows its prompts are short can say so and fit a
		// model that otherwise will not load at all. What it must not do is say
		// so and then be sent a longer one, which is why this bounds the plan
		// rather than merely hinting at it.
		Context: contextLen,
	})
	if err != nil {
		return err
	}
	if err := session.Deliver(rv, plan, wait); err != nil {
		return err
	}

	a, ok := plan.For(0)
	if !ok {
		return fmt.Errorf("mlxrunner: the plan has no assignment for the host")
	}

	reportReachability(plan)
	reportPlacement(plan)

	slog.Info("session starting", "members", len(plan.Members), "blocks", plan.TotalBlocks,
		"via", "rendezvous", "head", a.Head)

	// Weights before paths, and on every node, because a hole punch needs both
	// peers trying at once. A node still fetching gigabytes is not answering,
	// and the peer waiting on it gives up and settles for the relay -- so a
	// member that had to fetch would cost the whole session its direct edges.
	// Fetching first costs nothing when nothing is fetched, which is the
	// ordinary case.
	local, err := weightsFor(context.Background(), plan, a)
	if err != nil {
		return err
	}

	// The host is member 0, and traversal happens after the plan because it
	// needs to know which two members this one shares an edge with.
	transport, edges := establishPaths(rv, dp, cap, plan, 0, relayOnly, setup)

	// Written before serving rather than after, because a session that is
	// killed rather than ended cleanly is still a datapoint about how it formed
	// — and those are the sessions worth having a record of.
	up := writeRecord(recordDir, session.Record{
		Schema:    session.RecordSchema,
		Session:   rv.ID,
		Model:     modelName,
		Started:   time.Now(),
		Node:      name,
		PeerID:    rv.PeerID,
		Role:      roleOf(a),
		Blocks:    a.Blocks.String(),
		Members:   session.FactsFrom(plan),
		Predicted: session.PredictionsFrom(plan),
		Edges:     edges,
		Trace:     tracePath,
	}, setup)

	return runAssigned(rv, plan, a, transport, httpPort, tracePath, up, local, wait)
}

// roleOf names what this machine turned out to be, for the record.
//
// It is read off the assignment rather than off which flag started the process,
// because those are no longer the same question: a session is hosted by whoever
// typed the command and headed by whichever machine can afford it.
func roleOf(a session.Assignment) string {
	switch {
	case a.Head:
		return "head"
	case a.Tail:
		return "tail"
	default:
		return "middle"
	}
}

// joinViaRendezvous attaches to a session by code, from behind NAT.
//
// httpPort is where this member serves the head's interface locally, which is
// the same flag the host uses for its own — a member points its browser at its
// own machine either way.
func joinViaRendezvous(rvAddr, code, name, recordDir, tracePath string, httpPort int, sim simulated, relayOnly, pinHead bool, baseline string, wait time.Duration) error {
	if code == "" {
		return fmt.Errorf("mlxrunner: joining through a rendezvous needs --code")
	}

	setup := session.NewSetup()
	dp, cap := openDataPlane(name, rvAddr, httpPort, sim, setup)
	blob, err := json.Marshal(cap)
	if err != nil {
		return err
	}
	rv, err := rendezvous.JoinWith(rvAddr, code, name, blob)
	if err != nil {
		return fmt.Errorf("mlxrunner: join session %s: %w", code, err)
	}
	defer rv.Close()

	fmt.Fprintf(os.Stderr, "\n  joined session for %s, waiting for the host to assign blocks\n\n", rv.Model)

	doneOffer := setup.Stage("wait for the plan")
	offer, err := session.AwaitOffer(rv, wait)
	doneOffer()
	if err != nil {
		return err
	}
	a, err := offer.Mine()
	if err != nil {
		return err
	}

	local, err := weightsFor(context.Background(), offer.Plan, a)
	if err != nil {
		return err
	}

	transport, edges := establishPaths(rv, dp, cap, offer.Plan, a.MemberID, relayOnly, setup)

	up := writeRecord(recordDir, session.Record{
		Schema:    session.RecordSchema,
		Session:   rv.ID,
		Model:     offer.Plan.Model,
		Started:   time.Now(),
		Node:      name,
		PeerID:    rv.PeerID,
		Role:      roleOf(a),
		Blocks:    a.Blocks.String(),
		Members:   session.FactsFrom(offer.Plan),
		Predicted: session.PredictionsFrom(offer.Plan),
		Edges:     edges,
		Trace:     tracePath,
	}, setup)

	// A member may be the head. Nothing about having typed --join rather than
	// --host says which machine can afford the embedding and the sampler, and
	// the plan is where that was decided.
	return runAssigned(rv, offer.Plan, a, transport, httpPort, tracePath, up, local, wait)
}

// reportPlacement says what the planner decided and what it decided it from.
//
// It exists because the head moving is the one decision a person watching a
// session will not expect: they typed the command on this machine and the
// prompts are being answered on another. Saying so, with the figures it was
// decided from, is the difference between a planner and a surprise.
//
// It also puts the prediction on the record before the session runs, which is
// what lets the cost model be checked rather than believed: predicted here,
// measured in the trace.
func reportPlacement(plan session.Plan) {
	for _, a := range plan.Assignments {
		var m session.Member
		for _, c := range plan.Members {
			if c.ID == a.MemberID {
				m = c
			}
		}

		args := []any{
			"member", m.Capability.Name,
			"blocks", a.Blocks, "held", a.Blocks.Len(),
			"head", a.Head,
			"bandwidth_gbps", m.Capability.Bandwidth,
		}
		// What this stage is expected to cost, where the machine said enough to
		// say. Reported per stage rather than only for the slowest, because the
		// claim being checked is the whole division and not just its maximum.
		if c, ok := plan.Work.Price(m.Capability); ok {
			us := c.Overhead + float64(a.Blocks.Len())*c.PerBlock
			if a.Head {
				us += c.HeadCost
			}
			args = append(args, "predicted_ms", us/1000)
		}
		slog.Info("planned stage", args...)
	}
}

// reportReachability says what the members' networks imply for this session.
//
// Nothing acts on it yet: every edge is relayed, so the prediction changes
// nothing about how this session runs. It is recorded because it is the
// question the whole design turns on — whether ordinary machines can reach each
// other at all — and because a session that produces no evidence either way is
// a wasted one.
func reportReachability(plan session.Plan) {
	classes := map[string]reach.Class{}
	measured := 0
	for _, m := range plan.Members {
		name := m.Capability.Name
		if name == "" {
			name = fmt.Sprintf("member-%d", m.ID)
		}
		if m.Capability.Reach == nil {
			classes[name] = reach.ClassUnknown
			continue
		}
		measured++
		classes[name] = m.Capability.Reach.Classify()
	}

	if measured == 0 {
		slog.Info("no member measured its network; nothing to say about direct paths")
		return
	}

	for name, c := range classes {
		slog.Info("member network", "member", name, "class", c)
	}

	feasible, counts := reach.RingFeasible(classes)
	slog.Info("predicted direct-path feasibility",
		"all_edges_direct", feasible,
		"permissive", counts.Permissive, "ordinary", counts.Ordinary,
		"restrictive_or_unknown", counts.Restrictive,
		"measured", measured, "of", len(plan.Members))

	for _, p := range reach.Predict(classes) {
		slog.Info("predicted edge", "a", p.A, "b", p.B, "direct", p.Direct)
	}

	slog.Info("ring ordered",
		"by", map[bool]string{true: "latency", false: "reachability"}[plan.Ordering.Metric],
		"circuit_latency_ms", math.Round(plan.Ordering.Cost),
		"relayed_edges", plan.Ordering.Relayed,
		"best_available", plan.Ordering.Best,
		"checked_exhaustively", plan.Ordering.Checked,
		"optimal", plan.Ordering.Optimal())

	// Said plainly because it is the honest limit rather than a detail: the
	// classes describe what NAT traversal can do, and two machines that share a
	// network reach each other without traversing anything. An edge planned as
	// relayed may turn out direct, which the outcomes recorded per edge will
	// show (measurements.md M3).
	if plan.Ordering.Relayed > 0 {
		slog.Info("some edges are planned as relayed; traversal may still find them direct")
	}
}

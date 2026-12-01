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
	"os/signal"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode"

	"github.com/kafila-research/protocol/direct"
	"github.com/kafila-research/protocol/reach"
	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/telemetry"
	"github.com/ollama/ollama/version"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/ring"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/cluster/wire"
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
	slog.SetDefault(slog.New(telemetry.Start("kafila-runner", version.Version,
		logutil.NewLogger(os.Stderr, envconfig.LogLevel()).Handler())))
	defer telemetry.Shutdown(3 * time.Second)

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
		drafter     string
		residency   bool
		holdDrafter bool
		drafting    string
		controlMode string
		describeMe  bool
		profileMe   bool
		shareLevel  string
		group       string
		probePairs  string
		membership  string
		siteLatency string
		draftDepth  int
		preDraft    string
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
	fs.Float64Var(&sim.memory, "simulate-memory", 0,
		"declare this machine's working set in GB, standing in for a device this deployment does not have")
	fs.Float64Var(&sim.rtt, "simulate-rtt", 0,
		"declare this machine's round trip to the rendezvous in milliseconds, which a session that does not probe its pairs prices edges by")
	fs.StringVar(&sim.site, "simulate-site", "",
		"the site this machine stands in for (with --site-latency): every link and probed path to another site pays the delay between them")
	fs.StringVar(&siteLatency, "site-latency", "",
		"a JSON file of one-way delays in milliseconds between sites, {\"au\": {\"eu\": 140}}, the same on every machine (with --simulate-site)")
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
		"plan a different way: \"even\" for equal shares, \"memory\" for shares proportional to memory, \"bandwidth\" for shares proportional to measured bandwidth, \"single\" for the one machine that serves fastest, \"pipeedge\" to plan from measured per-block and head costs (needs --profile-block-us and --profile-head-us on every member)")
	fs.IntVar(&concurrency, "concurrency", 0,
		"how many requests this session will serve at once; the planner reserves cache for that many (0 means the runner's own default)")
	fs.IntVar(&contextLen, "context", 0,
		"the longest prompt this session will serve; the planner reserves cache for that many tokens per request (0 means the model's own maximum)")
	fs.BoolVar(&residency, "kv-residency", false,
		"let each machine keep only the key/value cache its memory has room for, parking the rest off the device and restoring each request ahead of its frame; the planner then reserves one request at full context instead of every one (host only)")
	fs.BoolVar(&holdDrafter, "hold-drafter", false,
		"keep the head on the drafter it starts with for the whole session, where otherwise it moves between the drafters it fetched as the load and the network move; the control for measuring what moving is worth (host only)")
	fs.IntVar(&draftDepth, "draft-depth", 0,
		"draft this many tokens every round instead of letting the head choose the depth as it learns the ring; 0 lets it choose. The control for measuring what adapting is worth (host only)")
	fs.StringVar(&preDraft, "predraft", "on",
		"\"on\" to draft the next round while a frame is away in the ring; \"off\" to draft only once it returns, the control for measuring what drafting ahead is worth (host only)")
	fs.StringVar(&drafting, "drafting-data", "",
		"what the planner prices drafters with: empty for every member's past sessions, \"none\" to judge on cost alone, or a file of counts, so an experiment fixes what it knew (host only)")
	fs.StringVar(&drafter, "drafter", "",
		"a small catalogue model the head holds whole and drafts with, so the ring speculates, or \"auto\" to let the planner choose one, or none, for this fleet; the planner reserves its memory on the head (host only)")
	fs.BoolVar(&countRelays, "count-relays", false,
		"order the ring by counting relayed edges rather than by what its edges cost; the control for the ordering rule")
	fs.StringVar(&controlMode, "control", "",
		"\"stdio\" to be driven by the program that started this one: state as NDJSON on stdout, commands on stdin, and the session ends when stdin closes (with --rendezvous)")
	fs.StringVar(&shareLevel, "share", "all",
		"how much of this machine's memory to offer the session: light (half), balanced (three quarters) or all")
	fs.StringVar(&probePairs, "probe-pairs", "auto",
		"\"auto\" to punch and time every pair of members before planning, so the ring is ordered by measured edges; \"off\" to predict every edge from reachability classes and round trips to the rendezvous, the control for measuring what probing is worth (host only)")
	fs.StringVar(&membership, "membership", session.MembershipAuto,
		"\"auto\" to let the planner leave a machine out of the ring where the session serves faster without it, at the concurrency it reserves for (a machine left out still serves prompts, through the head); \"all\" to divide the model among every machine, the control (host only)")
	fs.StringVar(&group, "group", "",
		"what to call the session where people see it, such as \"Family group\" (host only)")
	fs.BoolVar(&describeMe, "describe", false,
		"print this machine as a session would see it, as JSON, and exit; measures nothing")
	fs.BoolVar(&profileMe, "profile", false,
		"with --model, time one block and the head of that model on this machine, at its shapes and without fetching it, print them as JSON and exit: the figures --profile-block-us and --profile-head-us take for --baseline pipeedge")
	if err := fs.Parse(args); err != nil {
		return err
	}
	runManifest = manifestFrom(fs)
	if siteLatency != "" {
		table, err := session.LoadSites(siteLatency)
		if err != nil {
			return err
		}
		siteTable = table
	}
	if draftDepth < 0 {
		return fmt.Errorf("mlxrunner: --draft-depth %d: use 0 to let the head choose, or a depth above it", draftDepth)
	}
	if preDraft != "on" && preDraft != "off" {
		return fmt.Errorf("mlxrunner: unknown --predraft %q: use on or off", preDraft)
	}
	controls := session.DraftControls{DraftDepth: draftDepth, NoPreDraft: preDraft == "off"}
	if membership != session.MembershipAuto && membership != "all" {
		return fmt.Errorf("mlxrunner: unknown --membership %q: use auto or all", membership)
	}
	if probePairs != "auto" && probePairs != "off" {
		return fmt.Errorf("mlxrunner: unknown --probe-pairs %q: use auto or off", probePairs)
	}

	// An unrecognised baseline divides evenly, because that is what the switch
	// in session.baseline falls through to. A typo would therefore run a real
	// session, serve real tokens, and record a cell under a name that does not
	// describe what it ran. A sweep is a batch of labels attached to
	// measurements, and a label that silently means something else is worse
	// than a crash, so this is a crash.
	switch baseline {
	case "", "even", "memory", session.BaselineBandwidth, session.BaselineSingle, session.BaselinePipeEdge:
	default:
		return fmt.Errorf("unknown --baseline %q: use even, memory, bandwidth, single or pipeedge", baseline)
	}

	// The rendezvous is a service, not a session role: it holds no model and
	// sees no prompt, it only introduces machines and carries bytes between
	// ones that cannot reach each other. Serving it from this binary is for
	// tests and local use; production runs kafila-research/protocol's
	// standalone cmd/rendezvous, a small static binary that needs nothing of
	// Kafila (released with each protocol version from v0.7.1).
	if serveRv != "" {
		srv := rendezvous.NewServer()
		ln, err := net.Listen("tcp", serveRv)
		if err != nil {
			return fmt.Errorf("mlxrunner: rendezvous listen on %s: %w", serveRv, err)
		}
		fmt.Fprintf(os.Stderr, "\n  rendezvous on %s\n  hosts and members reach it outbound; neither has to be reachable\n\n", ln.Addr())
		return srv.Serve(ln)
	}

	if name == "" {
		if h, err := os.Hostname(); err == nil {
			name = h
		} else {
			name = "unnamed"
		}
	}
	code = codeFrom(code)
	share, err := shareOf(shareLevel)
	if err != nil {
		return err
	}

	if describeMe {
		return json.NewEncoder(os.Stdout).Encode(describeMachine(name))
	}
	if profileMe {
		p, err := profileMachine(name, modelName)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(p)
	}

	if host == (join != "") && rvAddr == "" {
		return fmt.Errorf("mlxrunner: pass exactly one of --host or --join")
	}
	if rvAddr != "" && !host && code == "" {
		return fmt.Errorf("mlxrunner: joining through a rendezvous needs --code")
	}

	switch controlMode {
	case "":
	case "stdio":
		if rvAddr == "" {
			return fmt.Errorf("mlxrunner: --control needs --rendezvous")
		}
		return runControlled(sessionOptions{
			host: host, code: code, name: name, group: group, share: share, rvAddr: rvAddr,
			recordDir: recordDir, tracePath: tracePath, httpPort: httpPort, sim: sim,
			relayOnly: relayOnly, pinHead: pinHead, baseline: baseline, countRelays: countRelays,
			concurrency: concurrency, contextLen: contextLen,
			drafter: drafter, drafting: drafting, residency: residency, holdDrafter: holdDrafter, draft: controls, wait: wait,
		})
	default:
		return fmt.Errorf("mlxrunner: unknown --control %q: use stdio", controlMode)
	}

	// With a rendezvous nobody has to be reachable from outside, which is the
	// only arrangement that works for people who will not configure a router.
	// Without one, the old behaviour: somebody must be dialable.
	if rvAddr != "" {
		if host {
			return hostViaRendezvous(modelName, members, rvAddr, httpPort, tracePath, recordDir, name, sim, share, relayOnly, pinHead, baseline, countRelays, concurrency, contextLen, drafter, drafting, residency, holdDrafter, controls, probePairs == "auto", membership, wait)
		}
		return joinViaRendezvous(rvAddr, code, name, recordDir, tracePath, httpPort, sim, share, relayOnly, pinHead, baseline, wait)
	}

	if host {
		if drafter != "" || residency {
			// A directly-addressed session is planned without a policy, so it
			// has nowhere to count a drafter's memory or a cache budget.
			// Refused rather than ignored, which would run a session that
			// silently does neither.
			return fmt.Errorf("mlxrunner: --drafter and --kv-residency need --rendezvous, which is where sessions are planned with a policy")
		}
		return hostSession(modelName, members, listen, port, httpPort, tracePath, name, sim, share, wait, session.Policy{
			PinHead: pinHead, Baseline: baseline, CountRelays: countRelays,
			Concurrency: cmp.Or(concurrency, defaultConcurrency),
			Context:     contextLen,
		})
	}
	return joinSession(join, port, httpPort, name, tracePath, sim, share, wait)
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

// alone reports whether the plan's ring is memberID and nobody else.
func alone(plan session.Plan, memberID int) bool {
	return len(plan.Assignments) == 1 && plan.Assignments[0].MemberID == memberID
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
	rv *session.Relay,
	dp *dataPlane,
	cap session.Capability,
	plan session.Plan,
	memberID int,
	relayOnly bool,
	setup *session.Setup,
) (ring.Transport, []session.EdgeOutcome) {
	// A ring of one machine links only to itself, which needs no path at
	// all. Given the relay, as a machine with no neighbour once was, every
	// token went to the rendezvous and back.
	if alone(plan, memberID) && !relayOnly {
		slog.Info("the ring is this machine alone; its link stays inside it")
		return &ring.Loopback{}, nil
	}

	relay := rv.Transport(session.StreamRing)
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

	reflexive := ""
	if cap.Reach != nil {
		reflexive = cap.Reach.Reflexive
	}
	reflexive = dp.fresh(reflexive)

	d, err := dp.endpoint()
	if err != nil {
		slog.Warn("no direct endpoint; every edge here will be relayed", "error", err)
		return relay, nil
	}

	mine := direct.Candidate{
		Reflexive:   reflexive,
		Local:       dp.local,
		Fingerprint: dp.id.Fingerprint,
	}

	paths := session.NewPaths(relay, d)

	// QUIC through the rendezvous, for whatever edges traversal leaves
	// relayed: the same relay, without TCP's restarted window, which cost a
	// frame of more than one token a round trip on every relayed leg. Both
	// neighbours are made known to it now, before either dials, since an
	// endpoint refuses a key it does not know.
	rq, rqConn, rqErr := dp.relayedEndpoint(rv)
	if rqErr == nil {
		for _, peer := range []string{next, prev} {
			if key := directKeyOf(plan, peer); peer != "" && key != "" {
				rq.Endpoint().Learn(peer, direct.Peer{Addr: rqConn.AddrOf(peer).String(), Fingerprint: key})
			}
		}
		paths.UseRelayedQUIC(rq)
	} else {
		slog.Info("the rendezvous relays no datagrams here; relayed edges stay on TCP", "error", rqErr)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	// An edge whose pair was probed before the plan already has its path,
	// punched and connected then. Only the rest are traversed now.
	edges, tNext, tPrev := dp.reuse(paths, next, prev)
	if len(edges) > 0 {
		slog.Info("reusing paths probed before planning", "edges", len(edges))
	}
	if tNext != "" || tPrev != "" {
		slog.Info("attempting direct paths", "next", tNext, "prev", tPrev)
		doneTraverse := setup.Stage("traverse")
		edges = append(edges, session.Traverse(ctx, rv, d.Endpoint(), paths, mine, tNext, tPrev, 20*time.Second)...)
		doneTraverse()
	}

	// This node dials its successor, so that is the edge it connects; its
	// predecessor does the same towards it.
	for i, o := range edges {
		if o.Direct || o.Peer != next || rqErr != nil || directKeyOf(plan, next) == "" {
			continue
		}
		began := time.Now()
		if err := connectRelayed(rq.Endpoint(), next, 15*time.Second); err != nil {
			slog.Info("QUIC through the relay did not connect; the edge relays over TCP", "peer", next, "error", err)
			continue
		}
		paths.PreferRelayedQUIC(next)
		edges[i].RelayedQUIC = true
		slog.Info("edge goes over QUIC through the relay", "peer", next, "took", time.Since(began).Round(time.Millisecond))
	}

	for _, o := range edges {
		switch {
		case o.Direct:
			slog.Info("edge went direct", "peer", o.Peer, "at", o.Addr, "took", o.Took)
		case o.RelayedQUIC:
			slog.Info("edge stays relayed, as QUIC", "peer", o.Peer, "took", o.Took)
		default:
			slog.Info("edge stays relayed", "peer", o.Peer, "took", o.Took, "reason", o.Error)
		}
	}
	return paths, edges
}

// reportProbes logs what was measured between every pair before planning.
func reportProbes(members []session.Member) {
	for _, m := range members {
		for peer, l := range m.Links {
			if m.PeerID < peer {
				slog.Info("pair measured", "a", m.Capability.Name, "b", peer, "direct", l.Direct, "one_way_ms", l.OneWayMs)
			}
		}
	}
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
		// The whole record, for a test studied from its telemetry rather
		// than from files on each machine.
		if raw, err := json.Marshal(r); err == nil {
			slog.Info("session record", "record", string(raw))
		}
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

	// rvAddr is the rendezvous the socket was measured against, and is
	// measured against again right before traversal (fresh).
	rvAddr string

	mu     sync.Mutex
	shared *session.Direct

	// relayed is QUIC through the rendezvous's datagram relay, on a socket of
	// its own, with the same key as the direct endpoint; relayedConn is that
	// socket, which names each peer's stand-in address; relayedErr is why
	// there is none.
	relayed     *session.Direct
	relayedConn *rendezvous.DatagramConn
	relayedErr  error
	relayedOnce sync.Once

	// probes is what this node found when the host had every pair probed
	// before planning, kept so the ring reuses the paths rather than
	// traversing them again (reuse).
	probes *session.Probes
}

// probePeers punches and times a path to every other member, for the host's
// plan, and keeps what it found for the ring. A node asked to relay
// everything, or with no data plane, takes part without punching, and its
// pairs are timed over the relay.
func (dp *dataPlane) probePeers(rv *session.Relay, cap session.Capability, members []session.Member, relayOnly bool) *session.Probes {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	var (
		d    *session.Direct
		mine direct.Candidate
	)
	if dp != nil && !relayOnly {
		reflexive := ""
		if cap.Reach != nil {
			reflexive = cap.Reach.Reflexive
		}
		reflexive = dp.fresh(reflexive)
		if e, err := dp.endpoint(); err == nil {
			d = e
			mine = direct.Candidate{Reflexive: reflexive, Local: dp.local, Fingerprint: dp.id.Fingerprint}
		} else {
			slog.Warn("no direct endpoint to probe from; this node's pairs will be relayed", "error", err)
		}
	}
	var extra func(session.Member) time.Duration
	if siteTable != nil {
		self := session.Member{Capability: cap}
		extra = func(peer session.Member) time.Duration { return siteTable.Between(self, peer) }
	}
	p := session.ProbePairs(ctx, rv, d, mine, members, 20*time.Second, extra)
	if dp != nil {
		dp.mu.Lock()
		dp.probes = p
		dp.mu.Unlock()
	}
	for _, o := range p.Outcomes() {
		slog.Info("pair probed", "peer", o.Peer, "direct", o.Direct, "one_way_ms", o.OneWayMs,
			"timed", o.Timed, "took", o.Took.Round(time.Millisecond), "reason", o.Error)
	}
	return p
}

// reuse is the probed outcome of each of this node's edges whose pair
// coordinated before planning, preferring the direct path where probing found
// one, and the neighbours whose edges were not probed and must be traversed
// now ("" where there is none). Both ends of a pair agree on whether it
// coordinated, so both reuse an edge or both traverse it.
func (dp *dataPlane) reuse(paths *session.Paths, next, prev string) (edges []session.EdgeOutcome, traverseNext, traversePrev string) {
	dp.mu.Lock()
	probes := dp.probes
	dp.mu.Unlock()
	traverseNext, traversePrev = next, prev
	if probes == nil {
		return nil, next, prev
	}
	take := func(peer string) bool {
		o, ok := probes.Probed(peer)
		if peer == "" || !ok || !o.Answered {
			return false
		}
		if o.Direct {
			paths.Prefer(peer)
		}
		edges = append(edges, o.Edge())
		return true
	}
	if take(next) {
		traverseNext = ""
	}
	if prev == next {
		traversePrev = traverseNext
	} else if take(prev) {
		traversePrev = ""
	}
	return edges, traverseNext, traversePrev
}

// fresh is this socket's public address now, measured again just before the
// direct paths are tried, or was where that is not possible.
//
// The address a member advertises was measured when it joined, and traversal
// comes only once every machine has fetched and loaded its part, which in the
// app is minutes later. Nothing is sent on the socket in between, and a NAT
// that drops an idle mapping gives the socket a new port when traffic starts
// again. Advertising the old one breaks the edge both ways: peers aim at a port
// that maps to nothing, and this machine's punches come from a port their NATs
// have not seen. In the first alpha that is how both edges of a host on a
// phone hotspot went relayed after six idle minutes, while the two members,
// idle for four and five, punched to each other in a second and a half.
//
// It can be measured only before QUIC takes the socket over, at the first
// ring; a ring formed again uses what the first measured, which QUIC's own
// traffic has kept alive since.
func (dp *dataPlane) fresh(was string) string {
	dp.mu.Lock()
	taken := dp.shared != nil
	dp.mu.Unlock()
	if taken || dp.rvAddr == "" {
		return was
	}
	b, err := reach.ProbeVia(dp.conn, dp.rvAddr, 3*time.Second)
	if err != nil || b.Reflexive == "" {
		slog.Warn("could not measure this machine's public address again; advertising the one from joining",
			"address", was, "error", err)
		return was
	}
	slog.Info("public address measured again before traversal",
		"joined_with", was, "now", b.Reflexive, "changed", b.Reflexive != was)
	return b.Reflexive
}

// relayedEndpoint is the data plane's QUIC endpoint through the rendezvous,
// made the first time a ring needs it and kept for every ring after, or why
// the rendezvous offers none: one too old to relay datagrams, or UDP to it
// blocked. Rings then relay over TCP, as before.
func (dp *dataPlane) relayedEndpoint(rv *session.Relay) (*session.Direct, *rendezvous.DatagramConn, error) {
	dp.relayedOnce.Do(func() {
		conn, err := rv.Session().Datagrams(5 * time.Second)
		if err != nil {
			dp.relayedErr = err
			return
		}
		e, err := direct.New(conn, dp.id, nil)
		if err != nil {
			conn.Close()
			dp.relayedErr = err
			return
		}
		dp.relayed, dp.relayedConn = session.NewDirect(e), conn
	})
	return dp.relayed, dp.relayedConn, dp.relayedErr
}

// directKeyOf is the key peer's direct paths answer with, from its
// capability in the plan, or "" where it offered none.
func directKeyOf(plan session.Plan, peer string) string {
	for _, m := range plan.Members {
		if m.PeerID == peer && m.Capability.Direct != nil {
			return m.Capability.Direct.Fingerprint
		}
	}
	return ""
}

// connectRelayed connects to peer through the relay, trying again until
// within: the peer learns this node's key as its own setup reaches the same
// point, and refuses a connection from a key it does not know yet.
func connectRelayed(e *direct.Endpoint, peer string, within time.Duration) error {
	deadline := time.Now().Add(within)
	for {
		err := e.Connect(peer, min(5*time.Second, time.Until(deadline)))
		if err == nil || time.Until(deadline) < time.Second {
			return err
		}
		time.Sleep(500 * time.Millisecond)
	}
}

// endpoint is the data plane's direct endpoint, made the first time a ring
// needs it and kept for every ring after: QUIC takes the socket over, and a
// second endpoint on it would be a second QUIC transport on one socket.
func (dp *dataPlane) endpoint() (*session.Direct, error) {
	dp.mu.Lock()
	defer dp.mu.Unlock()
	if dp.shared == nil {
		e, err := direct.New(dp.conn, dp.id, nil)
		if err != nil {
			return nil, err
		}
		dp.shared = session.NewDirect(e)
	}
	return dp.shared, nil
}

// interfaceListener takes the streams members open over direct paths to reach
// this machine's interface, as the head. Nil where this machine has no direct
// endpoint: no member can have a direct path to it then.
func (dp *dataPlane) interfaceListener() net.Listener {
	if dp == nil {
		return nil
	}
	dp.mu.Lock()
	d := dp.shared
	dp.mu.Unlock()
	if d == nil {
		return nil
	}
	return d.ListenInterface()
}

// directToHead is the endpoint to reach the head's interface over a direct
// path, or nil where prompts must go through the rendezvous: where probing
// found no direct path to the head, or the head does not say it serves its
// interface on one (an older build, which would hand the stream to its ring).
func (dp *dataPlane) directToHead(plan session.Plan) *session.Direct {
	if dp == nil {
		return nil
	}
	head := plan.HeadPeer()
	dp.mu.Lock()
	d, probes := dp.shared, dp.probes
	dp.mu.Unlock()
	if d == nil || head == "" {
		return nil
	}
	if o, ok := probes.Probed(head); !ok || !o.Direct {
		return nil
	}
	for _, m := range plan.Members {
		if m.PeerID == head && m.Capability.DirectInterface {
			return d
		}
	}
	return nil
}

// openDataPlane prepares the socket and measures it, and reports the capability
// that goes to the other members.
//
// Failing to open it is not fatal. A node with no data plane still forms a
// session and still serves; every edge to it is simply relayed, which is what
// happened before traversal existed.
//
// share is the fraction of this machine's memory it offers (shareOf).
//
// It also makes the key this machine proves itself with on relayed streams,
// whose fingerprint the capability carries to the others.
func openDataPlane(name, rvAddr string, servePort int, sim simulated, share float64, setup *session.Setup) (*dataPlane, session.Capability, *session.Identity, error) {
	id, err := session.NewIdentity()
	if err != nil {
		return nil, session.Capability{}, nil, err
	}
	dp, cap := measureAndListen(name, rvAddr, servePort, sim, share, setup)
	cap.Identity = id.Fingerprint
	return dp, cap, id, nil
}

// measureAndListen measures this machine and opens its data plane.
func measureAndListen(name, rvAddr string, servePort int, sim simulated, share float64, setup *session.Setup) (*dataPlane, session.Capability) {
	// The device and the network are measured at once: the device probes keep
	// the GPU busy for seconds, pricing every drafter this machine could hold,
	// and the reach probe waits on round trips to the rendezvous. Neither needs
	// the other, and the member joins only when it can report both.
	measured := make(chan session.Capability, 1)
	go func() {
		doneDevice := setup.Stage("measure device")
		measured <- offer(capability(name, 0, servePort, sim), share)
		doneDevice()
	}()

	pc, err := net.ListenPacket("udp", ":0")
	if err != nil {
		slog.Warn("no UDP socket for direct paths; every edge here will be relayed", "error", err)
		return nil, <-measured
	}

	// Measured before the socket is handed to QUIC, and reported as part of the
	// capability so the host is planning with it rather than after the fact.
	doneProbe := setup.Stage("probe")
	reach := measureReach(pc, rvAddr)
	var upload float64
	if reach != nil && !reach.UDPBlocked {
		upload = measureUpload(pc, rvAddr)
	}
	doneProbe()

	id, err := direct.NewIdentity()
	if err != nil {
		slog.Warn("no key for direct paths; every edge here will be relayed", "error", err)
		pc.Close()
		return nil, <-measured
	}

	cap := <-measured
	cap.Reach, cap.Upload = reach, upload
	// A declared round trip to the rendezvous stands in for distance, for a
	// session that predicts its edges rather than probing them.
	if sim.rtt > 0 && cap.Reach != nil {
		cap.Reach.Evidence.RoundTripMs = int64(sim.rtt)
		cap.Simulated = true
	}
	dp := &dataPlane{conn: pc, id: id, local: localUDPAddr(pc, rvAddr), rvAddr: rvAddr}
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
	memory    float64 // GB of working set
	rtt       float64 // milliseconds of round trip to the rendezvous
	site      string  // where this machine stands in for being (session.Sites)

	// Measured, not simulated: what an earlier pass measured this machine
	// paying per block and for being the head, which --baseline pipeedge
	// divides by. They ride here because they arrive the same way, on the
	// command line, and reach the capability the same way; apply keeps them
	// apart, since a profiled figure describes this machine and must not mark
	// it Simulated.
	profBlockUs float64
	profHeadUs  float64
}

func (s simulated) any() bool {
	return s.bandwidth > 0 || s.overhead > 0 || s.memory > 0 || s.rtt > 0 || s.site != ""
}

func (s simulated) profiled() bool { return s.profBlockUs > 0 || s.profHeadUs > 0 }

// siteTable is the one-way delay between emulated sites (--site-latency),
// read once, so every ring link and every probed path pays what its two
// sites are apart; nil where nothing is emulated.
var siteTable session.Sites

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
	if s.memory > 0 {
		c.WorkingSet = int64(s.memory * 1e9)
	}
	c.Site = s.site
	c.Simulated = true
	slog.Warn("this machine is reporting declared figures, not measured ones",
		"bandwidth_gbps", c.Bandwidth, "overhead_us", c.Dispatch,
		"working_set_bytes", c.WorkingSet, "site", c.Site)
}

func capability(name string, port, servePort int, sim simulated) session.Capability {
	c := session.Capability{Name: name, Port: port, ServePort: servePort, Drafting: localTallies(), Wire: wire.Encodings(), DirectInterface: true}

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
		c.Device, c.Backend = mlx.DeviceName(), mlx.Backend()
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
			// What issuing a block costs, which bounds a small drafter's
			// step; declared devices leave it unmeasured, like their dispatch.
			c.BlockHost = mlx.BlockHostCost()
		}
		c.Compute = mlx.MatmulThroughput()
		// The probes' arrays belong to no request, so nothing else frees them,
		// and the matmul probe's alone held 12.4 GB of a 24 GB card: every
		// member joined with half its memory taken by a measurement.
		mlx.Sweep()
		mlx.ClearCache()
		slog.Info("device measured",
			"bandwidth_gbps", c.Bandwidth, "dispatch_us", c.Dispatch, "block_host_us", c.BlockHost, "compute_gflops", c.Compute)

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

		// Declared devices leave drafting unpriced here, as they leave dispatch.
		if sim.overhead <= 0 {
			c.DraftSteps = probeDrafters(c.WorkingSet)
		}
	}()
	<-done

	// Last, so that a declared figure wins over a measured one rather than the
	// other way round. Not deferred: a deferred call would run after the return
	// value had already been copied, and the override would be silently lost.
	sim.apply(&c)

	telemetry.Annotate("kafila.device", c.Device)
	telemetry.Annotate("kafila.backend", c.Backend)
	telemetry.Annotate("kafila.working_set_bytes", c.WorkingSet)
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
// nodeSpecFor is what this member runs, from its assignment and what it
// fetched for it.
func nodeSpecFor(plan session.Plan, a session.Assignment, local, draft string, drafters map[string]string, wait time.Duration) ring.NodeSpec {
	// Only what the plan names to audition is heard: the rest were measured
	// against this target by an earlier session, and are priced by that.
	var auditions map[string]string
	for _, name := range plan.Auditions {
		if local := drafters[name]; local != "" {
			if auditions == nil {
				auditions = map[string]string{}
			}
			auditions[name] = local
		}
	}
	return ring.NodeSpec{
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
		// Empty on every node but a speculating head.
		Drafter: draft,
		// Under the names the planner prices them by.
		ModelName: plan.Model, DrafterName: plan.Drafter,
		// This member's own, from what its memory has left.
		KVBudget: a.KVBudget,
		// As many requests as the plan reserved cache for on every member.
		// Left out, the runner falls back to its own default and admits a
		// number nobody planned for.
		Concurrency: plan.Concurrency,
		// And each no longer than the context that cache was reserved for.
		Context: plan.Context,
		// How the head speculates, where the experiment holds it fixed.
		DraftDepth: plan.DraftDepth, NoPreDraft: plan.NoPreDraft,
		// Drafters to measure before serving, on a head planned on cost.
		Auditions: auditions,
		// And every drafter the head could move to.
		Drafters: drafters,
		// What every member can read, for the prompt chunks the head sends.
		Compress: compressionFor(plan),
		// Emulated distance to the next member, spent in flight.
		SimulatedLatency: siteDelayToNext(plan, a),
	}
}

// siteDelayToNext is the emulated one-way delay from this member to the next
// in the ring, by their sites (siteTable); zero where nothing is emulated.
func siteDelayToNext(plan session.Plan, a session.Assignment) time.Duration {
	if siteTable == nil {
		return 0
	}
	next, ok := plan.Member(a.Next)
	if !ok {
		return 0
	}
	for _, m := range plan.Members {
		if m.ID == a.MemberID {
			return siteTable.Between(m, next)
		}
	}
	return 0
}

// compressionFor is the encoding prompt chunks travel in on this plan's ring:
// eight-bit activations where every member reads them, halving what a prompt
// costs each link, and nothing where any member cannot, or where
// KAFILA_RING_COMPRESS=off asks for activations exactly as computed.
func compressionFor(plan session.Plan) string {
	if os.Getenv("KAFILA_RING_COMPRESS") == "off" || len(plan.Members) == 0 {
		return ""
	}
	for _, m := range plan.Members {
		if !slices.Contains(m.Capability.Wire, wire.EncodingQ8) {
			return ""
		}
	}
	return wire.EncodingQ8
}

// runAssigned serves this member's part of the plan. ready, when not nil, is
// the wait for a load preload started while paths were being found; without
// it the node loads here.
func runAssigned(
	ctx context.Context,
	rv *session.Relay,
	plan session.Plan,
	a session.Assignment,
	transport ring.Transport,
	httpPort int,
	tracePath string,
	up *startup,
	local string,
	draft string,
	drafters map[string]string,
	wait time.Duration,
	ready func() *loadedNode,
	ctl *sessionControl,
	dp *dataPlane,
) error {
	spec := nodeSpecFor(plan, a, local, draft, drafters, wait)

	if !a.Head {
		// The same interface the head has, at this machine's own address.
		//
		// Only the head can answer a prompt — it owns the embedding, the output
		// projection and the sampler — so this forwards rather than answering.
		// What it buys is that a machine is in the session it is holding a shard
		// for, instead of lending out a GPU and prompting somewhere else. It is
		// worth as much to a host that is not the head as to any other member.
		proxy, err := proxyToHead(rv, dp, plan, httpPort)
		if err != nil {
			return err
		}
		defer proxy.Close()
		ctl.update(func(s *control.Snapshot) { s.ServeAddr = proxy.Addr() })

		fmt.Fprintf(os.Stderr, "\n  holding blocks %s of %s\n"+
			"  chat and console: http://%s  (answered by the head)\n\n",
			a.Blocks, plan.Model, proxy.Addr())

		return serveShardNode(ctx, spec, transport, up, waitFor(ready))
	}

	// Reporting only — the head does not dial these, it dials its successor like
	// everyone else — but without them the console cannot say who holds what.
	spec.Stages, spec.StageBlocks = plan.Downstream()

	// Members may not be able to dial this machine, so the interface is offered
	// on a rendezvous stream of its own as well as on the local socket. Its own
	// stream, because the ring is already using one: paired on the peer alone, a
	// member asking for the interface would be handed the ring's listener.
	//
	// And on the direct paths, where this machine has any: a member that
	// probing connected directly forwards prompts over that path rather than
	// through the rendezvous (session.InterfaceDialer).
	var ifaceLn net.Listener
	if rv != nil {
		ifaceLn = session.MergeListeners(rv.Listen(session.StreamHTTP), dp.interfaceListener())
	}

	// Loopback only: prompts reach this machine through the session, never
	// from its network.
	serve, err := net.Listen("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(httpPort)))
	if err != nil {
		return fmt.Errorf("mlxrunner: serve the interface: %w", err)
	}
	ctl.update(func(s *control.Snapshot) { s.ServeAddr = serve.Addr().String() })

	fmt.Fprintf(os.Stderr, "\n  head: holding blocks %s of %s and answering prompts\n"+
		"  chat and console: http://%s\n\n",
		a.Blocks, plan.Model, serve.Addr())

	moving := newSwitching(plan, spec.Drafters)
	var trying *auditioning
	if len(spec.Auditions) > 0 {
		trying = &auditioning{
			candidates: spec.Auditions,
			onDisk:     spec.Drafters,
			target:     plan.Model,
			choose: func(lapUS float64, heard []session.Auditioned) session.Drafter {
				// What was heard, and what earlier sessions measured of the
				// drafters on disk that were not heard again.
				kept, considered := session.ChooseAuditioned(plan, lapUS, withKnown(heard, knownDrafters(plan, spec.Drafters)))
				plan.Drafter, plan.Drafting = kept.Name, considered
				reportDrafting(plan)
				if moving != nil {
					moving.heard(heard)
				}
				return kept
			},
		}
	}
	return runHeadNode(ctx, spec, transport, serve, tracePath, ifaceLn, up, waitFor(ready), trying, moving)
}

// proxyToHead gives this machine the head's interface at its own address.
//
// Two ways to reach it, and the plan says which is available. An address, where
// the head is dialable; otherwise a stream the rendezvous pairs, because the
// address in the plan is the one thing a member behind NAT cannot use.
//
// It listens on loopback only. The interface answers prompts, and a member
// offering it to its whole network would be offering the session to anyone
// on that network.
func proxyToHead(rv *session.Relay, dp *dataPlane, plan session.Plan, httpPort int) (*session.Proxy, error) {
	listen := net.JoinHostPort("127.0.0.1", strconv.Itoa(httpPort))

	if addr := plan.ServeAddr; addr != "" {
		return session.Serve(listen, addr)
	}

	head := plan.HeadPeer()
	if rv == nil || head == "" {
		return nil, fmt.Errorf("mlxrunner: the plan names no head to send prompts to")
	}
	// Over the direct path to the head where probing found one and the head
	// serves its interface there, and through the rendezvous otherwise.
	return session.ServeRelayed(listen, head, session.InterfaceDialer(head, dp.directToHead(plan), func(ctx context.Context) (net.Conn, error) {
		return rv.Dial(head, session.StreamHTTP, 30*time.Second)
	}))
}

func hostSession(modelName string, members int, listen string, port, httpPort int,
	tracePath, name string, sim simulated, share float64, wait time.Duration, policy session.Policy,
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

	c := session.NewCoordinator(modelName, spec, members, policy)
	if err := c.Host(listen, offer(capability(name, port, httpPort, sim), share)); err != nil {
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

	local, draft, drafters, err := fetchAssigned(context.Background(), plan, a, nil)
	if err != nil {
		return err
	}

	// Every node accepts on its own ring port, the head included: in a ring the
	// head has exactly one predecessor, so the frame coming back round arrives
	// on the same listener every other edge uses. The separate return port this
	// used to need was a leftover from the pipeline that preceded the ring.
	return runAssigned(context.Background(), nil, plan, a, ring.Direct{Address: a.Listen}, httpPort, tracePath, nil, local, draft, drafters, wait, nil, nil, nil)
}

func joinSession(host string, port, httpPort int, name, tracePath string, sim simulated, share float64, wait time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()

	plan, a, err := session.Join(ctx, host, offer(capability(name, port, httpPort, sim), share))
	if err != nil {
		return err
	}

	local, draft, drafters, err := fetchAssigned(context.Background(), plan, a, nil)
	if err != nil {
		return err
	}

	return runAssigned(context.Background(), nil, plan, a, ring.Direct{Address: a.Listen}, httpPort, tracePath, nil, local, draft, drafters, wait, nil, nil, nil)
}

// shareOf is the fraction of this machine's memory a --share level offers.
func shareOf(level string) (float64, error) {
	switch level {
	case "light":
		return 0.5, nil
	case "balanced":
		return 0.75, nil
	case "all", "":
		return 1, nil
	}
	return 0, fmt.Errorf("unknown --share %q: use light, balanced or all", level)
}

// offering is c as this machine offers it to a session: with only its share
// of the memory. The planner divides by what is offered, so a machine sharing
// half is given half the blocks and keeps the rest for its owner.
//
// A share is a ceiling the machine is held to (offer), and what a forward
// needs on top of the weights and the cache has to fit under it too, so the
// planner is offered the share less that margin. Planned to the byte, a
// machine would be over its ceiling at every step.
//
// Sharing all of a machine sets no ceiling, but it is offered less the same
// margin, because the head admits a request only while the weights and the
// caches leave that margin free (admissionBudget). Offered all of it, the
// planner filled a head the runner then refused to start a request on: a
// 70B plan put 87 per cent of a machine's working set in weights and cache,
// and the head, admitting below 75, refused a lone request after waiting.
func offering(c session.Capability, share float64) session.Capability {
	if c.WorkingSet <= 0 {
		return c
	}
	if share <= 0 || share > 1 {
		share = 1
	}
	within := int64(float64(c.WorkingSet) * share)
	c.WorkingSet = within - workingMargin(within)
	return c
}

// offer is offering, and holds MLX to the share from now on: the planner's
// division is then also what the machine keeps to while it serves, rather
// than a figure it was planned with and could grow past.
func offer(c session.Capability, share float64) session.Capability {
	if share > 0 && share < 1 && c.WorkingSet > 0 {
		within := int64(float64(c.WorkingSet) * share)
		if err := mlx.KeepWithin(within); err != nil {
			slog.Warn("could not hold this machine to its share; it may use more than it offered", "share", share, "error", err)
		} else {
			slog.Info("keeping to this machine's share", "share", share, "within", mlx.PrettyBytes(int(within)))
		}
	}
	return offering(c, share)
}

// workingMargin is what a forward needs on top of the weights and the cache,
// out of limit bytes: a twentieth, and at least 512 MiB.
func workingMargin(limit int64) int64 {
	return max(limit/20, 512<<20)
}

// codeFrom reads a session code as a person types it: in either case, and
// with the spaces or dashes it is shown with to make it readable.
func codeFrom(typed string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) || r == '-' {
			return -1
		}
		return unicode.ToLower(r)
	}, typed)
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
	httpPort int, tracePath, recordDir, name string, sim simulated, share float64, relayOnly, pinHead bool, baseline string, countRelays bool, concurrency, contextLen int, drafter, drafting string, residency, holdDrafter bool, controls session.DraftControls, probe bool, membership string, wait time.Duration,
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
	dp, cap, id, err := openDataPlane(name, rvAddr, httpPort, sim, share, setup)
	if err != nil {
		return err
	}
	blob, err := json.Marshal(cap)
	if err != nil {
		return err
	}

	// The model may not be settled yet, and the rendezvous does not need it to
	// be: a joiner learns what it is from the plan, which carries it already.
	rvs, err := session.RetryConnect("open a session", func() (*rendezvous.Session, error) {
		return rendezvous.HostWith(rvAddr, modelName, members, name, blob)
	})
	if err != nil {
		return fmt.Errorf("mlxrunner: reach the rendezvous at %s: %w", rvAddr, err)
	}
	defer rvs.Close()
	rv := session.NewRelay(rvs, id)

	fmt.Fprintf(os.Stderr, "\n  session code: %s\n  model %s: %d blocks, waiting for %d more machine(s)\n\n"+
		"  on each other machine, run:\n    ollama runner --session --rendezvous %s --code %s\n\n",
		rvs.Code, modelName, spec.Blocks, members-1, rvAddr, rvs.Code)

	doneWait := setup.Stage("wait for members")
	joined, err := rvs.AwaitPeers(members, wait)
	doneWait()
	if err != nil {
		return err
	}

	// Now the group exists, so what it can run is answerable.
	if modelName == "" {
		everyone, err := session.MembersFrom(rvs, cap, joined)
		if err != nil {
			return err
		}
		// Chosen under the policy the session is about to be planned with,
		// so the model offered is one the plan below can divide.
		chosen, err := chooseModel(everyone, session.Policy{
			PinHead: pinHead, Baseline: baseline, CountRelays: countRelays,
			Membership:  membership,
			Concurrency: cmp.Or(concurrency, defaultConcurrency),
			Context:     contextLen,
			Residency:   residency,
		})
		if err != nil {
			return err
		}
		modelName, spec = chosen.Name, chosen.Spec()
	}

	everyone, err := session.MembersFrom(rvs, cap, joined)
	if err != nil {
		return err
	}
	seen, err := draftingData(drafting, everyone)
	if err != nil {
		return err
	}
	candidates, err := drafters(drafter, modelName, spec, cmp.Or(concurrency, defaultConcurrency), seen)
	if err != nil {
		return err
	}

	// Every pair measured before the plan: the ring is then ordered by what
	// its edges cost rather than by what the reachability classes predict, and
	// the paths punched here are the ones the ring uses.
	var probes *session.Probes
	if probe && len(everyone) >= 2 {
		doneProbe := setup.Stage("probe pairs")
		var links map[string]map[string]session.Link
		links, probes = session.ProbeSession(rv, everyone, func(ms []session.Member) *session.Probes {
			return dp.probePeers(rv, cap, ms, relayOnly)
		}, 90*time.Second)
		doneProbe()
		defer probes.Stop()
		everyone = session.WithLinks(everyone, links)
		reportProbes(everyone)
	}

	plan, err := session.BuildPlanWith(modelName, spec, everyone, session.Policy{
		PinHead: pinHead, Baseline: baseline, CountRelays: countRelays,
		Membership: membership,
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

		Drafters:      candidates,
		Residency:     residency,
		HoldDrafter:   holdDrafter,
		DraftControls: controls,
		// A fixed input, where one was given, stands in for what every
		// member has seen.
		PinDrafting: drafting != "",
		Drafting:    seen,
	})
	if err != nil {
		return err
	}
	if err := rv.LearnPlan(plan); err != nil {
		return err
	}
	if err := session.Deliver(rv, plan, wait); err != nil {
		return err
	}
	// Every member has its plan, so nobody is timing a path any more.
	probes.Stop()

	a, ok := plan.For(0)
	if !ok {
		// Left out of the ring: the host serves prompts through the head.
		return observe(rv, dp, plan, cap, httpPort, recordDir, name, rvs.ID, setup)
	}

	reportReachability(plan)
	reportPlacement(plan)
	reportDrafting(plan)

	slog.Info("session starting", "members", len(plan.Members), "blocks", plan.TotalBlocks,
		"via", "rendezvous", "head", a.Head)

	// Weights before paths, and on every node, because a hole punch needs both
	// peers trying at once. A node still fetching gigabytes is not answering,
	// and the peer waiting on it gives up and settles for the relay -- so a
	// member that had to fetch would cost the whole session its direct edges.
	// Fetching first costs nothing when nothing is fetched, which is the
	// ordinary case.
	local, draft, drafters, err := fetchAssigned(context.Background(), plan, a, nil)
	if err != nil {
		return err
	}

	// Loading needs the disk and the device, finding paths needs the network,
	// so the one runs while the other does.
	ready := preload(nodeSpecFor(plan, a, local, draft, drafters, wait), setup)

	// The host is member 0, and traversal happens after the plan because it
	// needs to know which two members this one shares an edge with.
	transport, edges := establishPaths(rv, dp, cap, plan, 0, relayOnly, setup)

	// Written before serving rather than after, because a session that is
	// killed rather than ended cleanly is still a datapoint about how it formed
	// — and those are the sessions worth having a record of.
	up := writeRecord(recordDir, session.Record{
		Schema:    session.RecordSchema,
		Session:   rvs.ID,
		Model:     modelName,
		Started:   time.Now(),
		Node:      name,
		PeerID:    rvs.PeerID,
		Role:      roleOf(a),
		Blocks:    a.Blocks.String(),
		Members:   session.FactsFrom(plan),
		Predicted: session.PredictionsFrom(plan),
		Edges:     edges,
		Trace:     tracePath,
		Run:       recordedRun(plan, cap),
		Plan:      &plan,
	}, setup)

	return runAssigned(context.Background(), rv, plan, a, transport, httpPort, tracePath, up, local, draft, drafters, wait, ready, nil, dp)
}

// roleOf names what this machine turned out to be, for the record.
//
// It is read off the assignment rather than off which flag started the process,
// because those are no longer the same question: a session is hosted by whoever
// typed the command and headed by whichever machine can afford it.
// observe serves a member the plan left out of the ring: it holds no blocks,
// and prompts sent to it are passed to the head, as any member's are. It
// records the session and serves until it is stopped.
func observe(rv *session.Relay, dp *dataPlane, plan session.Plan, cap session.Capability, httpPort int, recordDir, name, sessionID string, setup *session.Setup) error {
	proxy, err := proxyToHead(rv, dp, plan, httpPort)
	if err != nil {
		return err
	}
	defer proxy.Close()
	fmt.Fprintf(os.Stderr, "\n  holding no blocks of %s: the session serves faster without this machine\n"+
		"  chat and console: http://%s  (answered by the head)\n\n", plan.Model, proxy.Addr())
	slog.Info("observing", "model", plan.Model, "ring", len(plan.Members), "observers", len(plan.Observers))

	writeRecord(recordDir, session.Record{
		Schema:  session.RecordSchema,
		Session: sessionID,
		Model:   plan.Model,
		Started: time.Now(),
		Node:    name,
		PeerID:  rv.PeerID(),
		Role:    "observer",
		Members: session.FactsFrom(plan),
		Run:     recordedRun(plan, cap),
		Plan:    &plan,
	}, setup)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	<-ctx.Done()
	return nil
}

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
func joinViaRendezvous(rvAddr, code, name, recordDir, tracePath string, httpPort int, sim simulated, share float64, relayOnly, pinHead bool, baseline string, wait time.Duration) error {
	if code == "" {
		return fmt.Errorf("mlxrunner: joining through a rendezvous needs --code")
	}

	setup := session.NewSetup()
	dp, cap, id, err := openDataPlane(name, rvAddr, httpPort, sim, share, setup)
	if err != nil {
		return err
	}
	blob, err := json.Marshal(cap)
	if err != nil {
		return err
	}
	rvs, err := session.RetryConnect("join session "+code, func() (*rendezvous.Session, error) {
		return rendezvous.JoinWith(rvAddr, code, name, blob)
	})
	if err != nil {
		return fmt.Errorf("mlxrunner: join session %s: %w", code, err)
	}
	defer rvs.Close()
	rv := session.NewRelay(rvs, id)

	fmt.Fprintf(os.Stderr, "\n  joined session for %s, waiting for the host to assign blocks\n\n", rvs.Model)

	// The host may ask every member to probe every other before it plans.
	// Answered while waiting for the plan, and over once the plan arrives.
	probeCtx, endProbe := context.WithCancel(context.Background())
	probed := make(chan *session.Probes, 1)
	go func() {
		p, err := session.ServeProbe(probeCtx, rv, func(ms []session.Member) *session.Probes {
			return dp.probePeers(rv, cap, ms, relayOnly)
		})
		if err != nil {
			slog.Warn("could not answer the host's request to probe; its pairs here will be predicted", "error", err)
		}
		probed <- p
	}()

	doneOffer := setup.Stage("wait for the plan")
	offer, err := session.AwaitOffer(rv, wait)
	doneOffer()
	endProbe()
	(<-probed).Stop()
	if err != nil {
		return err
	}
	if offer.Observing() {
		if err := rv.LearnPlan(offer.Plan); err != nil {
			return err
		}
		return observe(rv, dp, offer.Plan, cap, httpPort, recordDir, name, rvs.ID, setup)
	}
	a, err := offer.Mine()
	if err != nil {
		return err
	}
	if err := rv.LearnPlan(offer.Plan); err != nil {
		return err
	}

	local, draft, drafters, err := fetchAssigned(context.Background(), offer.Plan, a, nil)
	if err != nil {
		return err
	}

	ready := preload(nodeSpecFor(offer.Plan, a, local, draft, drafters, wait), setup)
	transport, edges := establishPaths(rv, dp, cap, offer.Plan, a.MemberID, relayOnly, setup)

	up := writeRecord(recordDir, session.Record{
		Schema:    session.RecordSchema,
		Session:   rvs.ID,
		Model:     offer.Plan.Model,
		Started:   time.Now(),
		Node:      name,
		PeerID:    rvs.PeerID,
		Role:      roleOf(a),
		Blocks:    a.Blocks.String(),
		Members:   session.FactsFrom(offer.Plan),
		Predicted: session.PredictionsFrom(offer.Plan),
		Edges:     edges,
		Trace:     tracePath,
		Run:       recordedRun(offer.Plan, cap),
		Plan:      &offer.Plan,
	}, setup)

	// A member may be the head. Nothing about having typed --join rather than
	// --host says which machine can afford the embedding and the sampler, and
	// the plan is where that was decided.
	return runAssigned(context.Background(), rv, offer.Plan, a, transport, httpPort, tracePath, up, local, draft, drafters, wait, ready, nil, dp)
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

// reportDrafting says which drafter the planner chose and what it expected of
// each it weighed, so that the choice can be held against the session.
func reportDrafting(plan session.Plan) {
	for _, c := range plan.Drafting {
		args := []any{"drafter", cmp.Or(c.Drafter, "none"), "chosen", c.Drafter == plan.Drafter, "rule", c.Rule}
		switch {
		case c.Refused != "":
			args = append(args, "refused", c.Refused)
		case c.Rule == "measured", c.Rule == "auditioned":
			args = append(args, "predicted_tokens_per_s", c.TokensPerSecond, "depth", c.Depth)
		default:
			// Judged on cost alone: whether its step fits the head's idle time.
			args = append(args, "step_ms", c.StepMS, "window_ms", c.WindowMS)
		}
		slog.Info("planned drafting", args...)
	}
	if len(plan.Alternates) > 0 || plan.RoomFor != "" {
		slog.Info("planned drafting: room and alternates", "room_for", cmp.Or(plan.RoomFor, plan.Drafter, "none"),
			"alternates", plan.Alternates, "hold", plan.HoldDrafter)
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
		"circuit_step_ms", math.Round(plan.Ordering.StepCost),
		"relayed_edges", plan.Ordering.Relayed,
		"all_direct_possible", plan.Ordering.AllDirect,
		"request_s", plan.Ordering.Request, "reversed_for_prompts", plan.Ordering.Reversed)
	for _, m := range plan.Members {
		if m.Capability.Upload > 0 {
			slog.Info("member upload", "member", m.Capability.Name, "kbps", math.Round(m.Capability.Upload/1000))
		}
	}

	// Said plainly because it is the honest limit rather than a detail: the
	// classes describe what NAT traversal can do, and two machines that share a
	// network reach each other without traversing anything. An edge planned as
	// relayed may turn out direct, which the outcomes recorded per edge will
	// show (measurements.md M3).
	if plan.Ordering.Relayed > 0 {
		slog.Info("some edges are planned as relayed; traversal may still find them direct")
	}
}

// waitFor is what ready loaded, or nil where nothing was preloaded.
func waitFor(ready func() *loadedNode) *loadedNode {
	if ready == nil {
		return nil
	}
	return ready()
}

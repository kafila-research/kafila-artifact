package mlxrunner

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"slices"
	"syscall"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/telemetry"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

// A session driven by a program rather than a person (--control stdio).
//
// The desktop app is that program. It cannot answer a prompt on a terminal, so
// a controlled session differs from one run by hand in the places a person was
// needed: the host does not say up front how many machines to wait for or
// what to run. It opens a lobby, shows who is there and what they could run,
// and loads when told to, around whoever is still present at that moment.
// Everything after the plan is the same code a hand-run session uses.

// sessionOptions are the flags a controlled session runs with.
type sessionOptions struct {
	host        bool
	code        string
	name        string
	group       string
	share       float64
	rvAddr      string
	recordDir   string
	tracePath   string
	httpPort    int
	sim         simulated
	relayOnly   bool
	pinHead     bool
	baseline    string
	countRelays bool
	concurrency int
	contextLen  int
	drafter     string
	drafting    string
	residency   bool
	holdDrafter bool
	draft       session.DraftControls
	wait        time.Duration
}

const (
	// lobbySize is what a host tells the rendezvous to expect. It is an upper
	// bound, not a target: a lobby loads around whoever is present when the
	// host says so.
	lobbySize = 8

	// deliverTimeout bounds handing each member its part. They are all
	// waiting for it, having answered the roll-call a moment before.
	deliverTimeout = 30 * time.Second

	// refuseTimeout bounds telling a late joiner it is too late.
	refuseTimeout = 30 * time.Second

	// farewellWait bounds telling members the session has ended.
	farewellWait = 3 * time.Second
)

// errHostEnded is a member's session ended because its host ended it.
var errHostEnded = errors.New("the host ended the session")

// runControlled runs one machine's part of a session for the program that
// started it, reporting on stdout and taking commands on stdin.
func runControlled(o sessionOptions) error {
	role := control.RoleMember
	if o.host {
		role = control.RoleHost
	}
	ctl := newSessionControl(os.Stdout, role)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	ctx, end := context.WithCancelCause(ctx)
	defer end(nil)
	go ctl.readCommands(os.Stdin, end)

	flow := joinControlled
	if o.host {
		flow = hostControlled
	}
	result := make(chan error, 1)
	go func() { result <- flow(ctx, ctl, o) }()

	// A serving node cannot be interrupted from inside: nothing in the ring or
	// the runner takes a context. Ending a session is therefore reporting that
	// it ended, closing what it holds, and letting the process exit, which the
	// flow still running does not outlive.
	var err error
	select {
	case err = <-result:
	case <-ctx.Done():
		err = context.Cause(ctx)
		// A host tells its members the session has ended as it goes, which
		// the flow does as it notices; it gets a moment to.
		select {
		case <-result:
		case <-time.After(farewellWait):
		}
	}
	ctl.finish(err)
	if endedCleanly(err) {
		return nil
	}
	return err
}

// hostControlled opens a session, keeps its lobby until told what to load,
// and then runs the host's part of it.
func hostControlled(ctx context.Context, ctl *sessionControl, o sessionOptions) error {
	setup := session.NewSetup()
	ctl.observe(setup)

	dp, cap, id, err := openDataPlane(o.name, o.rvAddr, o.httpPort, o.sim, o.share, setup)
	if err != nil {
		return err
	}
	if dp != nil {
		ctl.closeOnExit(dp.conn)
	}
	if err := canHold(cap); err != nil {
		return err
	}
	blob, err := json.Marshal(cap)
	if err != nil {
		return err
	}

	rvs, err := session.RetryConnect("open a session", func() (*rendezvous.Session, error) {
		return rendezvous.HostWith(o.rvAddr, "", lobbySize, o.name, blob)
	})
	if err != nil {
		return coded(control.ErrRendezvousUnreachable, fmt.Errorf("reach the rendezvous at %s: %w", o.rvAddr, err))
	}
	ctl.closeOnExit(rvs)
	rv := session.NewRelay(rvs, id)
	ctl.update(func(s *control.Snapshot) {
		s.Code, s.RVSessionID, s.PeerID, s.Group = rvs.Code, rvs.ID, rvs.PeerID, o.group
	})
	telemetry.Annotate("kafila.role", "host")
	telemetry.Annotate("kafila.code", rvs.Code)
	telemetry.Annotate("kafila.session", rvs.ID)
	telemetry.Annotate("kafila.peer", rvs.PeerID)
	telemetry.Annotate("kafila.group", o.group)
	slog.Info("session open", "code", rvs.Code, "rendezvous", o.rvAddr)

	l := &lobby{
		rv: rv, cap: cap, ctl: ctl, group: o.group,
		context: o.contextLen, asked: o.contextLen, concurrency: cmp.Or(o.concurrency, defaultConcurrency),
		residency: o.residency,
	}
	model, joined, err := l.run(ctx)
	if err != nil {
		return err
	}

	g := &hostGroup{
		lobby: l,
		planFor: func(model string, joined []rendezvous.Event) (session.Plan, error) {
			spec, err := describe(model)
			if err != nil {
				return session.Plan{}, err
			}
			everyone, err := session.MembersFrom(rvs, cap, joined)
			if err != nil {
				return session.Plan{}, err
			}
			seen, err := draftingData(o.drafting, everyone)
			if err != nil {
				return session.Plan{}, err
			}
			candidates, err := drafters(o.drafter, model, spec, l.concurrency, seen)
			if err != nil {
				return session.Plan{}, err
			}
			return session.Assemble(rvs, model, spec, cap, joined, session.Policy{
				PinHead: o.pinHead, Baseline: o.baseline, CountRelays: o.countRelays,
				Concurrency: l.concurrency, Context: l.context,
				Drafters: candidates, Residency: o.residency, HoldDrafter: o.holdDrafter, DraftControls: o.draft,
				PinDrafting: o.drafting != "", Drafting: seen,
			})
		},
		serve: servingOn(ctl, rv, dp, cap, setup, o),
	}
	return g.run(ctx, model, joined)
}

// servingOn is how this machine serves each plan it is handed: the first with
// the setup that has timed everything so far, and every later one with its
// own.
func servingOn(ctl *sessionControl, rv *session.Relay, dp *dataPlane, cap session.Capability, setup *session.Setup, o sessionOptions) servePlan {
	first := setup
	return func(ctx context.Context, plan session.Plan, a session.Assignment) error {
		s := first
		first = nil
		if s == nil {
			s = session.NewSetup()
			ctl.update(func(snap *control.Snapshot) { snap.Stages, snap.Fetch = nil, nil })
			ctl.observe(s)
		}
		return serveControlled(ctx, ctl, rv, dp, cap, plan, a, s, o)
	}
}

// joinControlled joins a session by code and runs whatever part of it the
// host assigns.
func joinControlled(ctx context.Context, ctl *sessionControl, o sessionOptions) error {
	code := o.code
	ctl.update(func(s *control.Snapshot) { s.Code = code })

	setup := session.NewSetup()
	ctl.observe(setup)

	dp, cap, id, err := openDataPlane(o.name, o.rvAddr, o.httpPort, o.sim, o.share, setup)
	if err != nil {
		return err
	}
	if dp != nil {
		ctl.closeOnExit(dp.conn)
	}
	if err := canHold(cap); err != nil {
		return err
	}
	blob, err := json.Marshal(cap)
	if err != nil {
		return err
	}

	ctl.setPhase(control.StateJoining)
	rvs, err := session.RetryConnect("join session "+code, func() (*rendezvous.Session, error) {
		return rendezvous.JoinWith(o.rvAddr, code, o.name, blob)
	})
	if err != nil {
		return joinError(fmt.Errorf("join session %s: %w", code, err))
	}
	ctl.closeOnExit(rvs)
	rv := session.NewRelay(rvs, id)
	self := memberOf(cap, rvs.PeerID)
	self.Self = true
	ctl.update(func(s *control.Snapshot) {
		s.RVSessionID, s.PeerID = rvs.ID, rvs.PeerID
		s.Members = []control.Member{self}
	})
	ctl.setPhase(control.StateJoined)
	telemetry.Annotate("kafila.role", "member")
	telemetry.Annotate("kafila.code", code)
	telemetry.Annotate("kafila.session", rvs.ID)
	telemetry.Annotate("kafila.peer", rvs.PeerID)
	slog.Info("joined session", "code", code)

	m := &memberGroup{rv: rv, ctl: ctl, silence: session.HostSilence, serve: servingOn(ctl, rv, dp, cap, setup, o)}
	return m.run(ctx)
}

// serveControlled is everything after the plan, on any member: fetch, load,
// find paths, serve. It is the same sequence a hand-run session goes through.
//
// Ending ctx takes this machine's part down, and it returns once everything
// it loaded has been freed, so that the next part can be loaded into the
// same memory.
// groupLinkWait is the least a stage in a group waits for its neighbours to
// come up: long enough for a share of a large model to arrive over a home
// connection (serveControlled).
const groupLinkWait = time.Hour

func serveControlled(ctx context.Context, ctl *sessionControl, rv *session.Relay, dp *dataPlane, cap session.Capability, plan session.Plan, a session.Assignment, setup *session.Setup, o sessionOptions) error {
	telemetry.Annotate("kafila.model", plan.Model)
	telemetry.Annotate("kafila.head", a.Head)
	telemetry.Annotate("kafila.blocks", a.Blocks.String())
	telemetry.Annotate("kafila.members", len(plan.Assignments))
	telemetry.Annotate("kafila.generation", plan.Generation)
	ctl.setPhase(control.StateFetching)
	local, draft, auditions, err := fetchAssigned(ctx, plan, a, ctl.fetchProgress)
	if err != nil {
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		return coded(control.ErrFetchFailed, err)
	}
	ctl.update(func(s *control.Snapshot) { s.LocalModel = local })

	ctl.setPhase(control.StateLoading)
	// How long a stage waits for its neighbours to come up. In a group the
	// host watches every machine and ends or re-forms the session when one
	// has gone, which cancels this; so a stage waits as long as setting up
	// takes. At the lobby's ten minutes, a stage gave up on a head still
	// fetching its share over a home connection, three seconds before the
	// head was ready.
	wait := max(o.wait, groupLinkWait)
	ready := preload(nodeSpecFor(plan, a, local, draft, auditions, wait), setup)
	defer func() {
		ready().release()
		releaseMemory()
	}()

	// Every machine holds its part before any looks for its neighbours, so
	// none dials one still fetching, and all of them look at once, which is
	// when traversal finds direct paths (ringGate).
	if pre := ready(); pre.err != nil {
		return coded(control.ErrLoadFailed, pre.err)
	}
	ctl.setLoaded()
	if err := ctl.waitToClose(ctx, plan.Generation); err != nil {
		return context.Cause(ctx)
	}
	transport, edges := establishPaths(rv, dp, cap, plan, a.MemberID, o.relayOnly, setup)
	ctl.paths(plan, a, rv.PeerID(), edges)

	up := writeRecord(o.recordDir, session.Record{
		Schema:    session.RecordSchema,
		Session:   rv.Session().ID,
		Model:     plan.Model,
		Started:   time.Now(),
		Node:      o.name,
		PeerID:    rv.PeerID(),
		Role:      roleOf(a),
		Blocks:    a.Blocks.String(),
		Members:   session.FactsFrom(plan),
		Predicted: session.PredictionsFrom(plan),
		Edges:     edges,
		Trace:     o.tracePath,
		Run:       recordedRun(plan, cap),
		Plan:      &plan,
	}, setup)
	if up == nil {
		up = &startup{setup: setup}
	}
	up.ready = func() { ctl.setPhase(control.StateServing) }

	err = runAssigned(ctx, rv, plan, a, transport, o.httpPort, o.tracePath, up, local, draft, auditions, wait, ready, ctl, dp)
	switch {
	case ctx.Err() != nil:
		return context.Cause(ctx)
	case err == nil:
		return nil
	case ready().err != nil:
		return coded(control.ErrLoadFailed, err)
	}
	return coded(control.ErrRingFailed, err)
}

// lobby is a host's session before it loads: who has joined, whether they are
// still there, and what they could run.
type lobby struct {
	rv    *session.Relay
	cap   session.Capability
	ctl   *sessionControl
	group string

	// context is the conversation length the room is planned for: asked,
	// the length the host wants, unless nothing fits it and the host has not
	// chosen it here, when it is the longest that something does fit.
	context, concurrency int
	asked                int
	chosen               bool

	// residency is whether the session keeps only the cache each machine
	// has room for, which what the room can run is planned with.
	residency bool

	// interval and timeout pace the roll-calls; zero is the session
	// package's pace.
	interval, timeout time.Duration

	roster session.Roster
	room   control.Room
	seq    uint64

	// names is what every machine that has joined is called, kept after it
	// leaves so that its leaving can be told by name.
	names map[string]string

	// events is the session's one stream of joins, read by the lobby and
	// then by the session it becomes.
	events <-chan rendezvous.Event
}

func (l *lobby) pace() (interval, timeout time.Duration) {
	return cmp.Or(l.interval, session.RollCallInterval), cmp.Or(l.timeout, session.RollCallTimeout)
}

// run keeps the lobby until the parent says what to load, and returns that
// and the machines present when it did. From then on anyone who joins is
// turned away.
//
// This goroutine is the only reader of the session's events, for the whole
// session: the rendezvous has one stream of them, and a second reader would
// take events meant for the first.
func (l *lobby) run(ctx context.Context) (string, []rendezvous.Event, error) {
	l.events = l.rv.Session().Events()
	events := l.events
	l.resurvey()
	l.ctl.setPhase(control.StateOpen)
	l.publish()

	interval, timeout := l.pace()
	tick := time.NewTicker(interval)
	defer tick.Stop()
	calls := make(chan session.Roll, 1)
	calling := false

	for {
		select {
		case <-ctx.Done():
			l.farewell()
			return "", nil, context.Cause(ctx)

		case e, ok := <-events:
			if !ok {
				return "", nil, coded(control.ErrRendezvousUnreachable, errors.New("the rendezvous closed the session"))
			}
			if e.Kind != "joined" {
				continue
			}
			if reason := unfit(e); reason != "" {
				go l.refuse(e, reason)
				continue
			}
			l.join(e)
			l.ctl.event(control.EventJoined, e.PeerID, "%s joined", labelOf(e))
			l.resurvey()
			l.publish()

		case <-tick.C:
			if calling {
				continue
			}
			calling = true
			peers, call := l.roster.Calling(), l.rollCall(l.view())
			go func() { calls <- session.CallRoll(ctx, l.rv, peers, call, timeout) }()

		case answered := <-calls:
			calling = false
			if l.called(answered) {
				l.resurvey()
				l.publish()
			}

		case cmd := <-l.ctl.commands():
			if cmd.Op == control.ActionConsider {
				// Shown here at once, and to the members at the next call.
				l.ctl.update(func(s *control.Snapshot) { s.Considering = cmd.Model })
				continue
			}
			// The host chose how long a conversation can get: the room is
			// planned for that from here on, and so is the group, including
			// if it forms again.
			if cmd.Context > 0 && (cmd.Op == control.ActionLength || cmd.Op == control.ActionLoad) {
				l.asked, l.chosen = cmd.Context, true
				l.resurvey()
				l.publish()
			}
			if cmd.Op != control.ActionLoad {
				continue
			}
			// What the machines present cannot run is refused at once. With
			// one missing that may be only its late answer, so the calls
			// below decide.
			if err := l.loadable(cmd.Model); err != nil && l.roster.AllPresent() {
				l.ctl.event(control.EventRejected, "", "%v", err)
				continue
			}

			// The roll is called once more, and the plan made around whoever
			// answers it: a machine that left since the last call would
			// otherwise be handed blocks it will never load.
			//
			// Called until everyone still in the group answers, up to
			// loadCalls times, since one late answer is not a machine gone.
			// A host far from the rendezvous opens every call across the
			// world, and a 32 GB machine that answered one call late was
			// left out of a plan that then did not fit, and the load was
			// refused as 25 GB short.
			if calling {
				l.called(<-calls)
				calling = false
			}
			for range loadCalls {
				l.called(session.CallRoll(ctx, l.rv, l.roster.Calling(), l.rollCall(l.view()), timeout))
				if l.roster.AllPresent() {
					break
				}
			}
			l.resurvey()
			l.publish()
			if err := l.loadable(cmd.Model); err != nil {
				l.ctl.event(control.EventRejected, "", "%v", err)
				continue
			}

			return cmd.Model, l.roster.Present(), nil
		}
	}
}

// loadCalls is how many roll-calls a load makes, at most, waiting for every
// machine still in the group to answer before planning without one.
const loadCalls = 3

// called records a roll-call's answers, and reports whether anyone came or
// went.
func (l *lobby) called(roll session.Roll) bool {
	c := l.roster.Called(roll)
	for _, p := range c.Left {
		l.ctl.event(control.EventLeft, p, "%s left", l.nameOf(p))
	}
	for _, p := range c.Returned {
		l.ctl.event(control.EventReturned, p, "%s is back", l.nameOf(p))
	}
	return c.Any()
}

// resurvey works out again what the machines present could run.
func (l *lobby) resurvey() {
	members, err := session.MembersFrom(l.rv.Session(), l.cap, l.roster.Present())
	if err != nil {
		slog.Warn("a member's capability did not parse; leaving the room as it was", "error", err)
		return
	}
	asked := cmp.Or(l.asked, l.context)
	room := survey(members, asked, l.concurrency, l.residency)
	if !l.chosen && !anyFits(room) {
		// Nothing fits the length the host's Settings ask for: the room is
		// shown at the longest length something does, rather than as a
		// list of models that all need more computers.
		if longest := longestFit(room); longest > 0 {
			room = survey(members, longest, l.concurrency, l.residency)
		}
	}
	l.room, l.context = room, room.Context
}

// anyFits reports whether some model in the room holds a conversation as long
// as the room's: has the memory for it, and was made for one that long.
func anyFits(r control.Room) bool {
	return slices.ContainsFunc(r.Options, func(o control.Option) bool {
		return o.Verdict != control.VerdictShort && o.MaxContext >= r.Context
	})
}

// longestFit is the longest conversation any model in the room fits.
func longestFit(r control.Room) int {
	longest := 0
	for _, o := range r.Options {
		longest = max(longest, o.MaxContext)
	}
	return longest
}

// loadable reports why model cannot be loaded in this room, if it cannot.
func (l *lobby) loadable(model string) error {
	for _, o := range l.room.Options {
		if o.Model != model {
			continue
		}
		if o.Verdict == control.VerdictShort {
			return fmt.Errorf("these machines are %.1f GB short of what %s needs", float64(o.ShortBytes)/1e9, model)
		}
		return nil
	}
	return fmt.Errorf("%q is not in the catalogue", model)
}

// members is the lobby as a person sees it: this machine first, then
// everyone who joined and has not left, in the order they joined.
func (l *lobby) members() []control.Member {
	self := memberOf(l.cap, l.rv.PeerID())
	self.Self, self.Present, self.Ready = true, true, true
	out := []control.Member{self}
	for _, m := range l.roster.Members() {
		var c session.Capability
		if len(m.Joined.Capability) > 0 {
			_ = json.Unmarshal(m.Joined.Capability, &c)
		}
		if c.Name == "" {
			c.Name = m.Joined.Label
		}
		cm := memberOf(c, m.Joined.PeerID)
		cm.Present, cm.Ready, cm.Suggests = m.Present, m.Answered, m.Suggest
		out = append(out, cm)
	}
	return out
}

func (l *lobby) publish() {
	members, room := l.members(), l.room
	l.ctl.update(func(s *control.Snapshot) {
		s.Members, s.Room = members, &room
	})
}

// farewell tells every member the session has ended, so that they end too
// rather than waiting for a host that will not call again.
func (l *lobby) farewell() {
	peers := l.roster.Calling()
	if len(peers) == 0 {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), farewellWait-500*time.Millisecond)
	defer cancel()
	_, timeout := l.pace()
	session.CallRoll(ctx, l.rv, peers, l.rollCall(lobbyView{State: control.StateEnded, Group: l.group}), timeout)
}

// view is the lobby as the members should see it.
func (l *lobby) view() lobbyView {
	room := l.room
	return lobbyView{
		State: control.StateOpen, Group: l.group, Members: l.members(), Room: &room,
		Considering: l.ctl.current().Considering,
	}
}

// rollCall is the next roll-call, carrying v.
func (l *lobby) rollCall(v lobbyView) session.RollCall {
	l.seq++
	raw, err := json.Marshal(v)
	if err != nil {
		raw = nil
	}
	return session.RollCall{Seq: l.seq, View: raw}
}

// join adds a machine that has just joined, and learns the key it proves
// itself with from the capability it joined with.
func (l *lobby) join(e rendezvous.Event) {
	if l.names == nil {
		l.names = map[string]string{}
	}
	l.names[e.PeerID] = labelOf(e)
	l.learn(e)
	l.roster.Join(e)
}

// unfit is why a machine that has joined cannot take part, from what it said
// of itself, or "" if it can. A machine that cannot hold a part would be given
// one by the planner and fail to load it, which would fail the session.
func unfit(e rendezvous.Event) string {
	var c session.Capability
	if len(e.Capability) == 0 || json.Unmarshal(e.Capability, &c) != nil {
		return "it did not say what it can hold"
	}
	if problem, reason := judgeCapability(c); problem != "" {
		return reason
	}
	return ""
}

// learn records the key a machine joined with.
func (l *lobby) learn(e rendezvous.Event) {
	var c session.Capability
	if len(e.Capability) > 0 && json.Unmarshal(e.Capability, &c) == nil {
		l.rv.Learn(e.PeerID, c.Identity)
	}
}

func (l *lobby) nameOf(peer string) string {
	return cmp.Or(l.names[peer], peer)
}

// lobbyView is what a host shows its members of the session, carried on its
// roll-calls: the lobby, and once the session serves, how the ring is doing.
type lobbyView struct {
	State   control.State    `json:"state"`
	Group   string           `json:"group,omitempty"`
	Model   string           `json:"model,omitempty"`
	Members []control.Member `json:"members"`
	Room    *control.Room    `json:"room,omitempty"`
	Health  *control.Health  `json:"health,omitempty"`

	// Considering is the model the host is looking at while it chooses.
	Considering string `json:"considering,omitempty"`

	// Close is the plan generation the host lets close its ring: every
	// machine in it has loaded its part (ringGate).
	Close int `json:"close,omitempty"`
}

// showView puts what the host said of the session into this member's
// snapshot, and returns what it said.
func showView(ctl *sessionControl, raw json.RawMessage, self string) *lobbyView {
	if ctl == nil || len(raw) == 0 {
		return nil
	}
	var v lobbyView
	if err := json.Unmarshal(raw, &v); err != nil {
		slog.Debug("a roll-call carried a view that did not parse", "error", err)
		return nil
	}
	if v.State == control.StateEnded {
		return &v
	}
	for i := range v.Members {
		v.Members[i].Self = v.Members[i].PeerID == self
	}
	ctl.update(func(s *control.Snapshot) {
		s.Group, s.Members, s.Room = v.Group, v.Members, v.Room
		s.Considering = v.Considering
		if v.Model != "" {
			s.Model = v.Model
		}
	})
	return &v
}

// planned shows the plan: who holds what, in ring order from the head.
func (c *sessionControl) planned(plan session.Plan, self string) {
	if c == nil {
		return
	}
	caps := make(map[int]session.Capability, len(plan.Members))
	for _, m := range plan.Members {
		caps[m.ID] = m.Capability
	}
	members := make([]control.Member, 0, len(plan.Assignments))
	for _, a := range plan.Assignments {
		m := memberOf(caps[a.MemberID], plan.PeerOf(a.MemberID))
		m.Blocks = &control.Range{Start: a.Blocks.Start, End: a.Blocks.End}
		m.Head, m.Self, m.Present, m.Ready = a.Head, m.PeerID == self, true, true
		members = append(members, m)
	}
	c.update(func(s *control.Snapshot) {
		s.Model, s.Members, s.Room = plan.Model, members, nil
		s.Generation, s.Loaded = plan.Generation, false
	})
	c.event(control.EventPlanned, "", "%s divided across %d machines", plan.Model, len(members))
}

// paths shows how this machine's ring edges travel.
//
// All of the ring is direct only where every edge is known to be, and a
// machine knows only its own two. The head of a two-machine ring holds both
// edges there are; any other machine cannot vouch for the edges between
// others, and says the ring may be relayed rather than claim it is not.
func (c *sessionControl) paths(plan session.Plan, a session.Assignment, self string, edges []session.EdgeOutcome) {
	if c == nil {
		return
	}
	direct := map[string]bool{}
	for _, e := range edges {
		direct[e.Peer] = e.Direct
		how := "relayed"
		if e.Direct {
			how = "direct"
		}
		c.event(control.EventPath, e.Peer, "the edge to %s is %s", e.Peer, how)
	}
	next, prev := plan.Neighbours(a.MemberID)
	mine := len(edges) > 0 && direct[next] && direct[prev]
	c.update(func(s *control.Snapshot) {
		for i := range s.Members {
			m := &s.Members[i]
			switch {
			case m.PeerID == self && mine:
				m.Path = "direct"
			case m.PeerID == self:
				m.Path = "relayed"
			default:
				if d, ok := direct[m.PeerID]; ok && d {
					m.Path = "direct"
				} else if ok {
					m.Path = "relayed"
				}
			}
		}
		s.AllDirect = mine && a.Head && len(plan.Assignments) == 2
	})
}

// memberOf is how a machine appears in a snapshot.
func memberOf(c session.Capability, peer string) control.Member {
	class := "unknown"
	if c.Reach != nil {
		class = string(c.Reach.Classify())
	}
	return control.Member{
		PeerID: peer, Name: c.Name, Device: c.Device, Backend: c.Backend,
		WorkingSetBytes: c.WorkingSet, ReachClass: class,
	}
}

func labelOf(e rendezvous.Event) string {
	return cmp.Or(e.Label, e.PeerID)
}

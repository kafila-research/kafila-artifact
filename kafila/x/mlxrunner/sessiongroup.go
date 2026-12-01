package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/kafila-research/protocol/rendezvous"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// A session once it has loaded: serving, noticing when a machine goes, and
// forming again around the machines that are left.
//
// Nothing in the ring reports a neighbour that has gone. A node whose
// successor has vanished keeps accepting frames and a head keeps admitting
// requests that will never come back, so the ring's health is judged from
// outside it: the host keeps calling the roll for as long as the session
// lasts, members say in their answers whether their own part still works,
// and the host tells everyone what it concluded.
//
// A ring that cannot serve can only be formed again, since a part lost with
// its machine cannot be handed to anyone mid-flight. The host does that when
// told to switch, or by itself when told to wait and enough machines are back
// to run what it was running.

// memberBroken is the status a member answers with once its own part of the
// ring has failed.
const memberBroken = "broken"

// errSwitching ends a ring so that the session can form another.
var errSwitching = errors.New("the session is forming again")

// servePlan runs one machine's part of one plan until ctx ends or it fails.
type servePlan func(ctx context.Context, plan session.Plan, a session.Assignment) error

// hostGroup is a host's session once it has loaded.
type hostGroup struct {
	*lobby
	planFor func(model string, joined []rendezvous.Event) (session.Plan, error)
	serve   servePlan

	// formed counts the plans this session has formed, which numbers them
	// (session.Plan.Generation), and closing is the latest whose ring every
	// machine has loaded for and may close.
	formed, closing int
}

// run forms the session around joined running model, and forms it again each
// time it is told to switch, until the session ends.
func (g *hostGroup) run(ctx context.Context, model string, joined []rendezvous.Event) error {
	for {
		plan, err := g.form(model, joined)
		if err != nil {
			return err
		}
		model, joined, err = g.supervise(ctx, plan)
		if err != nil {
			return err
		}
	}
}

// form plans the session and hands every member its part. Machines present
// but not in the plan are turned away, and nobody outside it is called again.
func (g *hostGroup) form(model string, joined []rendezvous.Event) (session.Plan, error) {
	g.ctl.setPhase(control.StatePlanning)
	g.ctl.update(func(s *control.Snapshot) { s.Model = model })
	plan, err := g.planFor(model, joined)
	if err != nil {
		return session.Plan{}, coded(control.ErrNothingFits, err)
	}
	g.formed++
	plan.Generation = g.formed
	if err := g.rv.LearnPlan(plan); err != nil {
		return session.Plan{}, err
	}
	if err := session.Deliver(g.rv, plan, deliverTimeout); err != nil {
		return session.Plan{}, coded(control.ErrMemberLost, err)
	}

	var in []string
	for _, a := range plan.Assignments {
		if peer := plan.PeerOf(a.MemberID); peer != g.rv.PeerID() {
			in = append(in, peer)
		}
	}
	for _, m := range g.roster.Members() {
		if !slices.Contains(in, m.Joined.PeerID) {
			go g.refuse(m.Joined, "the group went on without this computer")
		}
	}
	g.roster.Keep(in)

	g.ctl.planned(plan, g.rv.PeerID())
	g.ctl.setHealth(nil)
	reportReachability(plan)
	reportPlacement(plan)
	reportDrafting(plan)
	return plan, nil
}

// supervise serves plan and watches over it. It returns the model and the
// machines to form the session around next, once it has been decided to
// form it again and this ring has been taken down.
func (g *hostGroup) supervise(ctx context.Context, plan session.Plan) (string, []rendezvous.Event, error) {
	a, ok := plan.For(0)
	if !ok {
		return "", nil, errors.New("mlxrunner: the plan has no assignment for the host")
	}
	run, stop := context.WithCancelCause(ctx)
	defer stop(nil)
	served := make(chan error, 1)
	go func() { served <- g.serve(run, plan, a) }()

	// Taking the ring down waits for it: the next one is loaded into the
	// memory this one frees.
	reform := func(model string) (string, []rendezvous.Event, error) {
		// Shown at once: taking the ring down can take a moment, and a host
		// who pressed carry on should see the group start again rather than
		// a button that seems to have done nothing.
		g.ctl.setPhase(control.StatePlanning)
		g.ctl.setHealth(nil)
		stop(errSwitching)
		if served != nil {
			<-served
		}
		g.ctl.event(control.EventSwitched, "", "starting %s on %s", model, computers(len(g.roster.Present())+1))
		return model, g.roster.Present(), nil
	}

	interval, timeout := g.pace()
	tick := time.NewTicker(interval)
	defer tick.Stop()
	calls := make(chan session.Roll, 1)
	calling, selfBroken := false, false
	var was *control.Health

	for {
		select {
		case <-ctx.Done():
			g.farewell()
			return "", nil, context.Cause(ctx)

		case err := <-served:
			served = nil
			if code := codeOf(err); code == control.ErrFetchFailed || code == control.ErrLoadFailed {
				return "", nil, err
			}
			slog.Warn("this machine's part of the ring stopped", "error", err)
			selfBroken = true

		case <-tick.C:
			if calling {
				continue
			}
			calling = true
			peers, call := g.roster.Calling(), g.rollCall(g.view())
			go func() { calls <- session.CallRoll(ctx, g.rv, peers, call, timeout) }()
			continue

		case roll := <-calls:
			calling = false
			g.called(roll)

		case e, ok := <-g.events:
			if !ok {
				return "", nil, coded(control.ErrRendezvousUnreachable, errors.New("the rendezvous closed the session"))
			}
			if e.Kind != "joined" {
				continue
			}
			if g.ctl.current().State != control.StateDegraded {
				go g.refuse(e, "the group has already started")
				continue
			}
			if reason := unfit(e); reason != "" {
				go g.refuse(e, reason)
				continue
			}
			// A machine arriving while the ring is down may be one that left
			// and came back, and can take part if the session forms again.
			g.join(e)
			g.ctl.event(control.EventJoined, e.PeerID, "%s joined, and can take part if the group starts again", labelOf(e))

		case cmd := <-g.ctl.commands():
			switch cmd.Op {
			case control.ActionWait:
				g.ctl.setWaiting(true)
			case control.ActionSwitch:
				if err := g.loadable(cmd.Model); err != nil {
					g.ctl.event(control.EventRejected, "", "%v", err)
					continue
				}
				return reform(cmd.Model)
			}
			continue
		}

		// The ring closes once every machine in it, this one too, holds its
		// part; the next roll-call tells the rest (ringGate).
		if g.closing < plan.Generation && everyoneLoaded(plan, g.rv.PeerID(), control.SetupOf(g.ctl.current()), &g.roster) {
			g.closing = plan.Generation
			g.ctl.allowClose(plan.Generation)
			slog.Info("every machine has loaded its part; closing the ring", "generation", plan.Generation)
		}

		health := judge(plan, g.rv.PeerID(), &g.roster, selfBroken)
		g.ctl.setHealth(health)
		g.announce(plan, was, health)
		was = health
		g.showMembers(plan, health != nil)

		// Told to wait, and as many machines are here as the ring had, which
		// is what waiting was for: a model that would fit on fewer is not a
		// reason to start without the ones being waited for.
		if health != nil && health.Ring == control.RingBroken && g.ctl.current().Waiting &&
			len(g.roster.Present())+1 >= len(plan.Assignments) && g.loadable(plan.Model) == nil {
			return reform(plan.Model)
		}
	}
}

// called records a roll-call, and says who went and who came back.
func (g *hostGroup) called(roll session.Roll) {
	c := g.roster.Called(roll)
	for _, p := range c.Left {
		g.ctl.event(control.EventLeft, p, "%s left", g.nameOf(p))
	}
	for _, p := range c.Returned {
		g.ctl.event(control.EventReturned, p, "%s is back", g.nameOf(p))
	}
}

// announce tells people when the ring stops and starts again.
func (g *hostGroup) announce(plan session.Plan, was, now *control.Health) {
	switch {
	case was == nil && now != nil:
		var names []string
		for _, p := range now.Unreachable {
			names = append(names, g.nameIn(plan, p))
		}
		if len(names) == 0 {
			g.ctl.event(control.EventPaused, "", "the group stopped answering")
			return
		}
		g.ctl.event(control.EventPaused, "", "%s went offline", strings.Join(names, " and "))
	case was != nil && now == nil:
		g.ctl.event(control.EventResumed, "", "everyone is back")
	}
}

// showMembers puts who is present into the snapshot: the plan's machines,
// then, while the ring is down, anyone else who could take part in the next.
func (g *hostGroup) showMembers(plan session.Plan, degraded bool) {
	var room *control.Room
	if degraded {
		g.resurvey()
		r := g.room
		room = &r
	}
	g.ctl.update(func(s *control.Snapshot) {
		inPlan := map[string]bool{}
		for i := range s.Members {
			m := &s.Members[i]
			inPlan[m.PeerID] = true
			if m.Self {
				m.Setup = control.SetupOf(*s)
				continue
			}
			r, ok := g.roster.Find(m.PeerID)
			m.Present, m.Ready = ok && r.Present, ok && r.Answered
			m.Setup = nil
			if ok && len(r.Setup) > 0 {
				var setup control.Setup
				if json.Unmarshal(r.Setup, &setup) == nil {
					m.Setup = &setup
				}
			}
		}
		s.Members = slices.DeleteFunc(s.Members, func(m control.Member) bool {
			return m.Blocks == nil && !m.Self
		})
		if degraded {
			for _, m := range g.members() {
				if !inPlan[m.PeerID] {
					s.Members = append(s.Members, m)
				}
			}
		}
		s.Room = room
	})
}

// view is what members are shown of the session on each roll-call.
func (g *hostGroup) view() lobbyView {
	s := g.ctl.current()
	return lobbyView{State: s.State, Group: s.Group, Model: s.Model, Members: s.Members, Room: s.Room, Health: s.Health, Close: g.closing}
}

// everyoneLoaded reports whether every machine in plan, self included, has
// said it holds its part of this plan and waits for the ring to close. A
// machine that has gone, or that said so of an earlier plan, has not.
func everyoneLoaded(plan session.Plan, self string, own *control.Setup, roster *session.Roster) bool {
	loaded := func(s *control.Setup) bool {
		return s != nil && s.Stage == control.SetupLoaded && s.Generation == plan.Generation
	}
	if !loaded(own) {
		return false
	}
	for _, a := range plan.Assignments {
		peer := plan.PeerOf(a.MemberID)
		if peer == self {
			continue
		}
		m, ok := roster.Find(peer)
		if !ok || !m.Present || len(m.Setup) == 0 {
			return false
		}
		var s control.Setup
		if json.Unmarshal(m.Setup, &s) != nil || !loaded(&s) {
			return false
		}
	}
	return true
}

func (l *lobby) refuse(e rendezvous.Event, reason string) {
	// Told over a stream like any other, so its key is needed even though
	// it will not be staying.
	l.learn(e)
	if err := session.Refuse(l.rv, e.PeerID, reason, refuseTimeout); err != nil {
		slog.Debug("could not turn a machine away", "peer", e.PeerID, "error", err)
		return
	}
	l.ctl.event(control.EventRefused, e.PeerID, "%s was turned away: %s", labelOf(e), reason)
}

func (g *hostGroup) nameIn(plan session.Plan, peer string) string {
	for _, m := range plan.Members {
		if m.PeerID == peer && m.Capability.Name != "" {
			return m.Capability.Name
		}
	}
	return g.nameOf(peer)
}

// judge is the ring's health, from what the host last heard of every other
// machine in plan and whether its own part still works. Nil is well.
//
// A machine that has missed two roll-calls is unreachable, which pauses the
// ring: it may yet answer again, and the frames it holds are still there if
// it does. One that said it is still setting up its part is given half its
// patience first, since setting up can crowd its answers out. One that has left, or says its part has failed, or a host whose own
// part has failed, breaks it: only forming the session again can help.
func judge(plan session.Plan, self string, roster *session.Roster, selfBroken bool) *control.Health {
	broken := selfBroken
	var unreachable []string
	for _, a := range plan.Assignments {
		peer := plan.PeerOf(a.MemberID)
		if peer == self {
			continue
		}
		m, ok := roster.Find(peer)
		switch {
		case !ok:
			unreachable, broken = append(unreachable, peer), true
		case m.Missed >= max(2, m.Patience()/2):
			unreachable = append(unreachable, peer)
		case m.Status == memberBroken:
			broken = true
		}
	}
	switch {
	case broken:
		return &control.Health{Ring: control.RingBroken, Unreachable: unreachable}
	case len(unreachable) > 0:
		return &control.Health{Ring: control.RingPaused, Unreachable: unreachable}
	default:
		return nil
	}
}

// memberGroup is a member's session once it has joined.
type memberGroup struct {
	rv      *session.Relay
	ctl     *sessionControl
	serve   servePlan
	silence time.Duration

	// broken is whether this machine's own part of the ring has failed,
	// which its roll-call answers say.
	broken atomic.Bool
}

// run takes part in whatever the host plans, for as long as the session
// lasts: it answers the host's roll-calls, shows what the host says of the
// session, and serves each part it is handed, the latest replacing the last.
func (m *memberGroup) run(ctx context.Context) error {
	ctx, stop := context.WithCancelCause(ctx)
	defer stop(nil)

	heard := make(chan session.RollCall, 1)
	go func() {
		err := session.AnswerRollCalls(ctx, m.rv, func(c session.RollCall) session.Answer {
			select {
			case heard <- c:
			default:
			}
			var a session.Answer
			if m.broken.Load() {
				a.Status = memberBroken
			}
			now := m.ctl.current()
			if setup := control.SetupOf(now); setup != nil {
				a.Setup, _ = json.Marshal(setup)
				a.Busy = setup.Stage != control.SetupReady
			}
			a.Suggest = now.Suggested
			return a
		})
		if err != nil {
			stop(coded(control.ErrRendezvousUnreachable, err))
		}
	}()

	type offered struct {
		offer session.Offer
		err   error
	}
	offers := make(chan offered)
	go func() {
		err := session.ListenOffers(ctx, m.rv, func(o session.Offer, err error) {
			select {
			case offers <- offered{o, err}:
			case <-ctx.Done():
			}
		})
		if err != nil {
			stop(coded(control.ErrRendezvousUnreachable, err))
		}
	}()

	quiet := time.NewTimer(m.silence)
	defer quiet.Stop()
	heardAt := time.Now()
	var served chan error
	stopServing := func(error) {}
	defer func() { stopServing(context.Cause(ctx)) }()
	var host *control.Health

	for {
		select {
		case <-ctx.Done():
			return context.Cause(ctx)

		case <-quiet.C:
			// Setting up its part can fill this machine's own link, so the
			// host's calls may be what is stuck; it is given longer.
			if setup := control.SetupOf(m.ctl.current()); setup != nil && setup.Stage != control.SetupReady {
				if left := session.BusyHostSilence - time.Since(heardAt); left > 0 {
					quiet.Reset(left)
					continue
				}
			}
			return coded(control.ErrHostGone, fmt.Errorf("the host has not been heard from in %s", time.Since(heardAt).Round(time.Second)))

		case c := <-heard:
			quiet.Reset(m.silence)
			heardAt = time.Now()
			v := showView(m.ctl, c.View, m.rv.PeerID())
			if v != nil && v.State == control.StateEnded {
				m.ctl.event(control.EventNotice, "", "the host ended the session")
				return errHostEnded
			}
			if v != nil {
				m.ctl.allowClose(v.Close)
			}
			host = nil
			if v != nil {
				host = v.Health
			}

		case o := <-offers:
			if o.err != nil {
				return o.err
			}
			a, err := o.offer.Mine()
			if err != nil {
				return err
			}
			if err := m.rv.LearnPlan(o.offer.Plan); err != nil {
				return err
			}
			if served != nil {
				stopServing(errSwitching)
				<-served
			}
			m.broken.Store(false)
			host = nil
			m.ctl.planned(o.offer.Plan, m.rv.PeerID())

			run, cancel := context.WithCancelCause(ctx)
			stopServing = cancel
			served = make(chan error, 1)
			go func(done chan<- error) { done <- m.serve(run, o.offer.Plan, a) }(served)

		case err := <-served:
			served = nil
			if code := codeOf(err); code == control.ErrFetchFailed || code == control.ErrLoadFailed {
				return err
			}
			slog.Warn("this machine's part of the ring stopped", "error", err)
			m.broken.Store(true)

		case cmd := <-m.ctl.commands():
			switch cmd.Op {
			case control.ActionWait:
				m.ctl.setWaiting(true)
			case control.ActionSuggest:
				// Told to the host with the next roll-call answer.
				m.ctl.update(func(s *control.Snapshot) { s.Suggested = cmd.Model })
			}
			continue
		}

		health := host
		if m.broken.Load() {
			health = &control.Health{Ring: control.RingBroken}
			if host != nil {
				health.Unreachable = host.Unreachable
			}
		}
		m.ctl.setHealth(health)
	}
}

func computers(n int) string {
	if n == 1 {
		return "1 computer"
	}
	return fmt.Sprintf("%d computers", n)
}

// releaseMemory frees everything MLX holds. Only once nothing will use it
// again: a ring that has been taken down, with its threads stopped.
func releaseMemory() {
	done := make(chan struct{})
	go func() {
		defer close(done)
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		freed := mlx.FreeAll()
		mlx.ClearCache()
		slog.Info("released the ring's memory", "arrays", freed, "active", mlx.PrettyBytes(mlx.ActiveMemory()))
	}()
	<-done
}

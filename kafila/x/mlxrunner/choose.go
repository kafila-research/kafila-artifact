package mlxrunner

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

// Choosing what to run, once it is known who is running it.
//
// A session used to need its model named before anybody had joined, which is
// the wrong order: what a group can run is a property of the group, and the
// group does not exist until its members arrive. Naming it first means either
// guessing high and failing to start, or guessing low and leaving capacity
// unused.
//
// So with no model named, the host waits for members, asks the catalogue what
// this particular set of machines could hold, and shows it. Nothing here plans
// anything -- which model, and how to divide it, are different questions, and
// this answers only the first.

// showFrontier prints what this group could run, largest first, and returns the
// entries that fit.
//
// Everything is shown, including what does not fit and why. A list of only the
// possible answers invites the question of what happened to the rest, and the
// reason a model is out of reach -- one machine short of holding its share -- is
// more useful than its absence.
func showFrontier(members []session.Member, context, concurrency int) []catalogue.Model {
	machines := make([]catalogue.Machine, 0, len(members))
	for _, m := range members {
		name := m.Capability.Name
		if name == "" {
			name = fmt.Sprintf("member-%d", m.ID)
		}
		machines = append(machines, catalogue.Machine{Name: name, Usable: m.Capability.WorkingSet})
	}

	var total int64
	for _, mc := range machines {
		total += mc.Usable
	}
	fmt.Fprintf(os.Stderr, "\n  %d machines, %.1f GiB between them\n\n", len(machines), float64(total)/(1<<30))

	var fits []catalogue.Model
	for _, v := range catalogue.Frontier(machines, context, concurrency) {
		if v.Feasible {
			fits = append(fits, v.Model)
			fmt.Fprintf(os.Stderr, "  %2d. %-16s %6.1f GB  %d blocks\n",
				len(fits), v.Model.Name, float64(v.Model.TotalBytes)/1e9, v.Model.Blocks)
			continue
		}
		fmt.Fprintf(os.Stderr, "      %-16s %6.1f GB  — %s\n",
			v.Model.Name, float64(v.Model.TotalBytes)/1e9, v.Why())
	}

	if len(fits) == 0 {
		fmt.Fprintf(os.Stderr, "\n  nothing in the catalogue fits these machines\n\n")
	} else {
		fmt.Fprintln(os.Stderr)
	}
	return fits
}

// plannable keeps the models the planner can divide among members under
// policy, saying why it refused any the catalogue thought would fit.
func plannable(fits []catalogue.Model, members []session.Member, policy session.Policy) []catalogue.Model {
	var out []catalogue.Model
	for _, m := range fits {
		if _, err := session.BuildPlanWith(m.Name, m.Spec(), members, policy); err != nil {
			fmt.Fprintf(os.Stderr, "      %-16s cannot be divided here: %v\n", m.Name, err)
			continue
		}
		out = append(out, m)
	}
	return out
}

// survey is the catalogue answered against the machines in a room, for a host
// choosing what to load: every model, whether it fits, how the planner would
// divide it, and how fast it would run.
//
// Fitting is the planner's call rather than the catalogue's. The catalogue's
// proportional division only says whether a group could plausibly hold a
// model, and a lobby that offered a model the planner then refused would be
// offering something that will not load. So every model is planned, dry, and
// the catalogue is asked only how short a room is of one that does not fit.
//
// residency is whether the session keeps only the cache each machine has room
// for (session.Policy.Residency), and the room is planned as the session will
// be: a model that fits only that way is shown as fitting.
func survey(members []session.Member, context, concurrency int, residency bool) control.Room {
	machines := make([]catalogue.Machine, 0, len(members))
	var room control.Room
	for _, m := range members {
		machines = append(machines, catalogue.Machine{Name: m.Capability.Name, Usable: m.Capability.WorkingSet})
		room.PooledBytes += m.Capability.WorkingSet
	}

	// The catalogue's own estimate says how far short a model falls. With
	// residency only one request's cache has to stay on the device, which is
	// how the planner reserves it too.
	resident := concurrency
	if residency {
		resident = 1
	}
	for _, v := range catalogue.Frontier(machines, context, resident) {
		o := control.Option{Model: v.Model.Name, Bytes: v.Model.TotalBytes}
		plan, err := session.BuildPlanWith(v.Model.Name, v.Model.Spec(), members,
			session.Policy{Concurrency: concurrency, Context: context, Residency: residency})
		if err != nil {
			o.Verdict, o.ShortBytes = control.VerdictShort, shortfall(v)
			room.Options = append(room.Options, o)
			continue
		}

		o.Verdict = control.VerdictSplit
		if len(members) == 1 {
			o.Verdict = control.VerdictLocal
		}
		for _, a := range plan.Assignments {
			o.Split = append(o.Split, control.Share{PeerID: plan.PeerOf(a.MemberID), Blocks: a.Blocks.Len()})
		}
		o.EstTokS, _ = session.Estimate(plan)
		room.Options = append(room.Options, o)
	}

	// How long a conversation each model could hold here, so a host can
	// choose a length and see at once what fits it. Each length is planned
	// dry, as above, shortest first; a model that fails one fails longer.
	for i := range room.Options {
		o := &room.Options[i]
		spec, ok := catalogue.ByName(o.Model)
		if !ok {
			continue
		}
		for _, length := range control.ContextTiers {
			// No model holds more than it was trained to, whatever memory
			// the room has: planned past it, the cache is reserved at the
			// model's own maximum, and the length would read as held.
			if length > spec.Context {
				break
			}
			if length == context && o.Verdict != control.VerdictShort {
				o.MaxContext = length
				continue
			}
			if _, err := session.BuildPlanWith(o.Model, spec.Spec(), members,
				session.Policy{Concurrency: concurrency, Context: length, Residency: residency}); err != nil {
				break
			}
			o.MaxContext = length
		}
	}
	room.Context = context
	return room
}

// shortfall is how much more memory the machines that could not hold their
// share of v would need.
func shortfall(v catalogue.Verdict) int64 {
	var short int64
	for _, f := range v.Fits {
		if f.Needs > f.Has {
			short += f.Needs - f.Has
		}
	}
	return short
}

// chooseModel settles what a session will run.
//
// Interactive when somebody is there to answer and automatic when nobody is,
// because this is used both by a person at a terminal and by a script that
// cannot be asked anything. The automatic choice is the largest that fits, and
// it says so rather than appearing to have been told.
//
// The models offered are those the planner can divide under policy, the policy
// the session will then be planned with. The catalogue's proportional split only
// says a group could plausibly hold a model; choosing by it at one request and
// planning at four chose qwen3-32b for a 64 GB laptop and a 24 GB card, and the
// session failed after everybody had joined ("can hold 51 of 64 blocks").
func chooseModel(members []session.Member, policy session.Policy) (catalogue.Model, error) {
	resident := policy.Concurrency
	if policy.Residency {
		resident = 1
	}
	fits := plannable(showFrontier(members, policy.Context, resident), members, policy)
	if len(fits) == 0 {
		return catalogue.Model{}, fmt.Errorf("mlxrunner: no model in the catalogue fits these %d machines", len(members))
	}

	// Largest first, which is the order the frontier already reports and the
	// order somebody scanning the list expects.
	sort.SliceStable(fits, func(i, j int) bool { return fits[i].TotalBytes > fits[j].TotalBytes })

	if !interactive() {
		pick := fits[0]
		fmt.Fprintf(os.Stderr, "  running %s, the largest that fits (nobody to ask)\n\n", pick.Name)
		return pick, nil
	}

	fmt.Fprintf(os.Stderr, "  which? [1-%d, or enter for %s] ", len(fits), fits[0].Name)
	line, err := bufio.NewReader(os.Stdin).ReadString('\n')
	switch {
	case errors.Is(err, io.EOF):
		// End of input is not a failure: it is nobody there, which is the
		// automatic case arriving late.
		fmt.Fprintf(os.Stderr, "\n  running %s\n\n", fits[0].Name)
		return fits[0], nil
	case err != nil:
		return catalogue.Model{}, fmt.Errorf("mlxrunner: could not read a choice: %w", err)
	}

	line = strings.TrimSpace(line)
	if line == "" {
		fmt.Fprintf(os.Stderr, "  running %s\n\n", fits[0].Name)
		return fits[0], nil
	}
	n, err := strconv.Atoi(line)
	if err != nil || n < 1 || n > len(fits) {
		return catalogue.Model{}, fmt.Errorf("mlxrunner: %q is not one of the %d choices", line, len(fits))
	}
	fmt.Fprintf(os.Stderr, "  running %s\n\n", fits[n-1].Name)
	return fits[n-1], nil
}

// interactive reports whether there is a person at the other end of stdin.
func interactive() bool {
	fi, err := os.Stdin.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

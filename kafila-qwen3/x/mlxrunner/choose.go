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

// chooseModel settles what a session will run.
//
// Interactive when somebody is there to answer and automatic when nobody is,
// because this is used both by a person at a terminal and by a script that
// cannot be asked anything. The automatic choice is the largest that fits, and
// it says so rather than appearing to have been told.
func chooseModel(members []session.Member, context, concurrency int) (catalogue.Model, error) {
	fits := showFrontier(members, context, concurrency)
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

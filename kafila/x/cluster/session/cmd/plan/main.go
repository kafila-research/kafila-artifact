// Command plan divides a catalogue model among a fleet described in a file,
// offline: no machine is measured and no weight is loaded. It prints, for each
// policy and concurrency asked for, who holds which blocks, who observes, and
// what the plan is predicted to serve, so an experiment can be planned (and
// its fleet sized) before anything is rented.
//
//	go run ./x/cluster/session/cmd/plan -fleet fleet.json -sites sites.json \
//	    -model gemma-4-31b -context 8192 -concurrency 1,4
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/session"
)

func main() {
	fleetPath := flag.String("fleet", "", "fleet file (session.Fleet)")
	sitesPath := flag.String("sites", "", "one-way delays between sites; with it, every pair is priced as probed")
	model := flag.String("model", "", "catalogue model")
	context := flag.Int("context", 8192, "tokens of context to reserve cache for")
	concurrency := flag.String("concurrency", "1,4", "requests in flight, comma-separated")
	policies := flag.String("policies", "planner,all,even,memory,bandwidth,single", "policies to plan, comma-separated; pipeedge needs profiled_block_us and profiled_head_us on every machine")
	asJSON := flag.Bool("json", false, "print the plans as JSON")
	flag.Parse()

	fleet, err := session.LoadFleet(*fleetPath)
	check(err)
	var sites session.Sites
	if *sitesPath != "" {
		sites, err = session.LoadSites(*sitesPath)
		check(err)
	}
	m, ok := catalogue.ByName(*model)
	if !ok {
		check(fmt.Errorf("%q is not in the catalogue", *model))
	}
	members, err := fleet.Members(sites)
	check(err)

	var plans []map[string]any
	for _, c := range strings.Split(*concurrency, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(c))
		check(err)
		for _, name := range strings.Split(*policies, ",") {
			p := session.Policy{Context: *context, Concurrency: n}
			switch name = strings.TrimSpace(name); name {
			case "planner":
				p.Membership = session.MembershipAuto
			case session.BaselinePipeEdge:
				// The planner priced by profiled costs, membership included,
				// as a live session runs it.
				p.Baseline, p.Membership = name, session.MembershipAuto
			case "all":
			default:
				p.Baseline = name
			}
			plan, err := session.BuildPlanWith(m.Name, m.Spec(), members, p)
			if *asJSON {
				row := map[string]any{"policy": name, "concurrency": n}
				if err != nil {
					row["refused"] = err.Error()
				} else {
					row["plan"] = plan
				}
				plans = append(plans, row)
				continue
			}
			if err != nil {
				fmt.Printf("C=%-3d %-10s refused: %v\n", n, name, err)
				continue
			}
			var ring []string
			for i, a := range plan.Assignments {
				head := ""
				if a.Head {
					head = "*"
				}
				ring = append(ring, fmt.Sprintf("%s%s:%d", plan.Members[i].Capability.Name, head, a.Blocks.Len()))
			}
			var observers []string
			for _, o := range plan.Observers {
				observers = append(observers, o.Capability.Name)
			}
			fmt.Printf("C=%-3d %-10s %7.1f tok/s  ring %s", n, name, plan.Predicted, strings.Join(ring, " "))
			if len(observers) > 0 {
				fmt.Printf("  observing %s", strings.Join(observers, " "))
			}
			fmt.Println()
		}
	}
	if *asJSON {
		check(json.NewEncoder(os.Stdout).Encode(plans))
	}
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

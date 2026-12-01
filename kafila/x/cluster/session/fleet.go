package session

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/kafila-research/protocol/reach"
)

// A fleet written down: the machines a session would have, described rather
// than measured, for planning offline (cmd/plan) and for launching a session
// that emulates them on one machine. A fleet file is what an experiment says
// it ran on, so the same file plans and launches.

// Fleet is a set of machines described by hand.
type Fleet struct {
	Machines []FleetMachine `json:"machines"`
}

// FleetMachine is one machine as a fleet file describes it.
type FleetMachine struct {
	Name      string  `json:"name"`
	MemoryGB  float64 `json:"memory_gb"`
	Bandwidth float64 `json:"bandwidth_gbps"`
	Dispatch  float64 `json:"dispatch_us"`
	Site      string  `json:"site,omitempty"`

	// RTT is the round trip to the rendezvous in milliseconds, and Class the
	// machine's NAT behaviour ("permissive", "ordinary", "restrictive"),
	// which an unprobed session prices edges by.
	RTT   float64 `json:"rtt_ms,omitempty"`
	Class string  `json:"class,omitempty"`

	// ProfiledBlockUs and ProfiledHeadUs are what a profiling pass measured
	// the machine paying per block and for being the head, in microseconds,
	// which the pipeedge baseline plans from (Capability.ProfiledBlockUs).
	ProfiledBlockUs float64 `json:"profiled_block_us,omitempty"`
	ProfiledHeadUs  float64 `json:"profiled_head_us,omitempty"`
}

// LoadFleet reads a fleet file.
func LoadFleet(path string) (Fleet, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Fleet{}, err
	}
	var f Fleet
	if err := json.Unmarshal(data, &f); err != nil {
		return Fleet{}, fmt.Errorf("session: %s is not a fleet: %w", path, err)
	}
	if len(f.Machines) == 0 {
		return Fleet{}, fmt.Errorf("session: %s describes no machines", path)
	}
	return f, nil
}

// Members is the fleet as a planner sees it. With sites, every pair is
// measured as probing would measure it (Links), at the delay between their
// sites; without, edges are predicted from round trips and classes.
func (f Fleet) Members(sites Sites) ([]Member, error) {
	out := make([]Member, len(f.Machines))
	for i, m := range f.Machines {
		b, err := behaviourOf(m.Class)
		if err != nil {
			return nil, fmt.Errorf("session: %s: %w", m.Name, err)
		}
		b.Evidence.MappedPrimary = fmt.Sprintf("192.0.2.%d:9", i+1)
		b.Evidence.RoundTripMs = int64(m.RTT)
		out[i] = Member{ID: i, PeerID: m.Name, Capability: Capability{
			Name: m.Name, WorkingSet: int64(m.MemoryGB * 1e9), Bandwidth: m.Bandwidth, Dispatch: m.Dispatch,
			Site: m.Site, Port: 9301 + i, Reach: &b, Simulated: true,
			ProfiledBlockUs: m.ProfiledBlockUs, ProfiledHeadUs: m.ProfiledHeadUs,
		}}
	}
	if sites != nil {
		links := map[string]map[string]Link{}
		for _, a := range out {
			links[a.PeerID] = map[string]Link{}
			for _, b := range out {
				if a.ID != b.ID {
					links[a.PeerID][b.PeerID] = Link{Direct: true, OneWayMs: float64(sites.Between(a, b).Microseconds()) / 1e3}
				}
			}
		}
		out = WithLinks(out, links)
	}
	return out, nil
}

func behaviourOf(class string) (reach.Behaviour, error) {
	switch strings.ToLower(class) {
	case "", "permissive":
		return reach.Behaviour{Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringEndpointIndependent}, nil
	case "ordinary":
		return reach.Behaviour{Mapping: reach.MappingEndpointIndependent, Filtering: reach.FilteringPortRestricted}, nil
	case "restrictive":
		return reach.Behaviour{Mapping: reach.MappingPortDependent, Filtering: reach.FilteringPortRestricted}, nil
	}
	return reach.Behaviour{}, fmt.Errorf("unknown class %q: use permissive, ordinary or restrictive", class)
}

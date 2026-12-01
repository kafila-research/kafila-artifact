package session

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A fleet file plans as the machines it describes: memory, bandwidth and
// sites read, and with a table of site delays every pair priced as probed at
// the delay between its sites.
func TestAFleetFilePlansAsTheMachinesItDescribes(t *testing.T) {
	dir := t.TempDir()
	fleetPath, sitesPath := filepath.Join(dir, "fleet.json"), filepath.Join(dir, "sites.json")
	os.WriteFile(fleetPath, []byte(`{"machines": [
		{"name": "a", "memory_gb": 24, "bandwidth_gbps": 900, "dispatch_us": 30, "site": "eu"},
		{"name": "b", "memory_gb": 16, "bandwidth_gbps": 600, "dispatch_us": 30, "site": "eu"},
		{"name": "c", "memory_gb": 18, "bandwidth_gbps": 140, "dispatch_us": 60, "site": "au", "class": "restrictive"}
	]}`), 0o644)
	os.WriteFile(sitesPath, []byte(`{"eu": {"au": 140}}`), 0o644)

	fleet, err := LoadFleet(fleetPath)
	if err != nil {
		t.Fatal(err)
	}
	sites, err := LoadSites(sitesPath)
	if err != nil {
		t.Fatal(err)
	}
	if got := sites.Delay("au", "eu"); got != 140*time.Millisecond {
		t.Errorf("au to eu is %v, want the 140 ms given one way", got)
	}
	members, err := fleet.Members(sites)
	if err != nil {
		t.Fatal(err)
	}
	if members[2].Capability.WorkingSet != 18e9 || members[2].Capability.Site != "au" || classOf(members[2]) != "restrictive" {
		t.Errorf("machine c read as %+v", members[2].Capability)
	}
	if l, ok := linkOf(members[0], members[2]); !ok || l.OneWayMs != 140 {
		t.Errorf("a to c priced %+v, want measured at 140 ms", l)
	}
	if l, _ := linkOf(members[0], members[1]); l.OneWayMs != 0 {
		t.Errorf("two machines at one site priced %v ms apart", l.OneWayMs)
	}
	if _, err := BuildPlanWith("m", spec8b(t), members, Policy{Context: 2048, Concurrency: 1, Membership: MembershipAuto}); err != nil {
		t.Fatalf("the fleet does not plan: %v", err)
	}
}

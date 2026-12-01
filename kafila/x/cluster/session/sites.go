package session

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// Emulated geography.
//
// A session whose machines share one host or one network has no distance to
// measure, and the planner then sees none. To plan and run it as though its
// machines were spread out, each declares a site (Capability.Site) and every
// machine reads the same table of one-way delays between sites. The ring
// spends that delay in flight on every link (ring.Link.Simulate), and probing
// adds it to every path it times, so the planner prices the geography the
// ring will then pay.

// Sites is one-way delay in milliseconds between sites: Sites[a][b] is a frame
// from a to b. A pair given one way only is taken to be symmetric, and a site
// is no distance from itself.
type Sites map[string]map[string]float64

// LoadSites reads a table of one-way delays from a JSON file.
func LoadSites(path string) (Sites, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s Sites
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("session: %s is not a table of site delays: %w", path, err)
	}
	return s, nil
}

// Delay is the one-way delay from site a to site b.
func (s Sites) Delay(a, b string) time.Duration {
	if s == nil || a == "" || b == "" || a == b {
		return 0
	}
	ms, ok := s[a][b]
	if !ok {
		ms, ok = s[b][a]
	}
	if !ok {
		return 0
	}
	return time.Duration(ms * float64(time.Millisecond))
}

// Between is the one-way delay from member a to member b, by their sites.
func (s Sites) Between(a, b Member) time.Duration {
	return s.Delay(a.Capability.Site, b.Capability.Site)
}

// Member is the member of the plan with this ring address, if there is one.
func (p Plan) Member(addr string) (Member, bool) {
	for _, m := range p.Members {
		if m.Addr() == addr {
			return m, true
		}
	}
	return Member{}, false
}

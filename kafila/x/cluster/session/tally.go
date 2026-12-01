package session

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
)

// What speculating was seen to be worth, by the sessions that did it.
//
// How often a target agrees with a drafter belongs to the pair, and cannot be
// derived from either model's size or any machine's speed. So it is counted,
// by the head of every session that speculates, and those counts are what the
// planner prices a drafter with (drafting.go). A pair nobody has run has no
// count, and the planner then judges on cost alone rather than on a guess.
//
// Counts travel with each member's capability, so whichever machine plans the
// next session has what every member has seen, without a store anyone has to
// run. An experiment instead hands the planner one file, or none, so that what
// it knew is part of what was run.

// Tally is what speculating with one drafter against one target was seen to
// do, over however many requests.
type Tally struct {
	Drafter string `json:"drafter"`
	Target  string `json:"target"`

	// Agreed is how many drafted tokens the target agreed with, and Trials how
	// many it judged: every agreed token, and one more for each round that
	// ended in a rejection. Agreed over Trials is the chance of agreeing with
	// one drafted token, the a of drafting.go, estimated without the bias a
	// plain accepted-over-drafted ratio has when rounds stop at a rejection.
	Agreed int64 `json:"agreed"`
	Trials int64 `json:"trials"`

	// Hits is how many rounds found their next draft already made during the
	// lap, out of Tries rounds that looked.
	Hits  int64 `json:"hits,omitempty"`
	Tries int64 `json:"tries,omitempty"`

	// StepMicros is the time Steps draft steps took on the machine that
	// recorded them. Unlike the counts above it belongs to that machine, not
	// to the pair, so it is only ever used when that machine is the head
	// (Capability.draftStep).
	StepMicros int64 `json:"step_us,omitempty"`
	Steps      int64 `json:"steps,omitempty"`
}

// Tallies are counts for any number of pairs, at most one entry per pair.
type Tallies []Tally

// minTrials is how many judged tokens a pair needs before its rate is trusted:
// enough that the estimate's standard error is under 0.03 whatever the rate.
const minTrials = 256

// MinTrials is how many judged tokens a pair needs before its rate is trusted,
// for anything that measures a pair as the planner does.
const MinTrials = minTrials

// Add merges t into the counts for its pair.
func (ts Tallies) Add(t Tally) Tallies {
	for i := range ts {
		if ts[i].Drafter == t.Drafter && ts[i].Target == t.Target {
			ts[i].Agreed += t.Agreed
			ts[i].Trials += t.Trials
			ts[i].Hits += t.Hits
			ts[i].Tries += t.Tries
			ts[i].StepMicros += t.StepMicros
			ts[i].Steps += t.Steps
			return ts
		}
	}
	return append(ts, t)
}

// Merge adds every count in other.
func (ts Tallies) Merge(other Tallies) Tallies {
	for _, t := range other {
		ts = ts.Add(t)
	}
	return ts
}

// Observed is what the counts say of drafter against target, or nil where
// they are too few to say anything.
func (ts Tallies) Observed(drafter, target string) *Observed {
	for _, t := range ts {
		if t.Drafter != drafter || t.Target != target || t.Trials < minTrials {
			continue
		}
		o := &Observed{Accept: float64(t.Agreed) / float64(t.Trials)}
		if t.Tries > 0 {
			o.Hit = float64(t.Hits) / float64(t.Tries)
		}
		return o
	}
	return nil
}

// step is how long one step of drafter took on the machine these counts were
// recorded on, in microseconds, against any target; zero where it never ran.
func (ts Tallies) step(drafter string) float64 {
	var us, steps int64
	for _, t := range ts {
		if t.Drafter == drafter {
			us, steps = us+t.StepMicros, steps+t.Steps
		}
	}
	if steps == 0 {
		return 0
	}
	return float64(us) / float64(steps)
}

// LoadTallies reads counts from a file; a file that does not exist holds none.
func LoadTallies(path string) (Tallies, error) {
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var ts Tallies
	if err := json.Unmarshal(raw, &ts); err != nil {
		return nil, err
	}
	return ts, nil
}

// Save writes the counts to a file, whole or not at all.
func (ts Tallies) Save(path string) error {
	raw, err := json.MarshalIndent(ts, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

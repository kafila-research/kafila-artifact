package mlxrunner

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Getting the weights a machine was assigned.
//
// A member used to have to hold the whole model before it could hold a fifth of
// one, which undoes what splitting is for: four machines running a 30 GB model
// would each download 30 GB to use 8. Now a machine that does not have the model
// fetches the blocks it was given and nothing else.
//
// The plan decides this, not the machine: the range and the role come from the
// assignment, so what is fetched is what will be loaded, and the two cannot
// disagree about it.

// weightsFor returns the local name to open for this assignment, fetching the
// shard first if this machine does not already have what it needs.
//
// A machine that has the whole model runs from it. That is the case every
// existing session is in, and it stays the fast path -- no catalogue lookup, no
// network, nothing to go wrong that could not go wrong before.
func weightsFor(ctx context.Context, plan session.Plan, a session.Assignment, progress func(catalogue.Progress)) (string, error) {
	if _, err := model.Inspect(plan.Model); err == nil {
		return plan.Model, nil
	}

	role := assignedRole(a)
	entry, ok := catalogue.ByName(plan.Model)
	if !ok {
		// Nothing to fetch from and nothing held: the old message, which is
		// still the right one when the model is not one the catalogue knows.
		return "", fmt.Errorf("mlxrunner: this machine does not have %s, and the catalogue has no entry to fetch it from — run `ollama pull %s` first",
			plan.Model, plan.Model)
	}

	local := catalogue.ShardName(entry.Name, a.Blocks, role)
	if _, err := model.Inspect(local); err == nil {
		return local, nil // fetched by an earlier session with the same assignment
	}

	fmt.Fprintf(os.Stderr, "\n  this machine does not have %s; fetching blocks %s of it\n",
		plan.Model, a.Blocks)

	started := time.Now()
	name, err := catalogue.FetchShard(ctx, entry, a.Blocks, role, progress)
	if err != nil {
		return "", fmt.Errorf("mlxrunner: fetching blocks %s of %s: %w", a.Blocks, plan.Model, err)
	}

	fmt.Fprintf(os.Stderr, "\n  fetched in %s\n\n", time.Since(started).Round(time.Second))
	return name, nil
}

// drafterFor makes sure the head has the session's drafter, whole, and returns
// the name it is stored under. It returns "" on every other member, and when the
// session does not speculate: only the head drafts.
//
// The drafter is fetched alongside the head's own blocks and for the same
// reason, before paths are established, so that a head busy fetching is not a
// peer failing to answer a hole punch.
func drafterFor(ctx context.Context, plan session.Plan, a session.Assignment, progress func(catalogue.Progress)) (string, error) {
	if !a.Head || plan.Drafter == "" {
		return "", nil
	}
	return fetchDrafter(ctx, plan.Drafter, progress)
}

// fetchDrafter makes sure this machine has a catalogue model whole, to draft
// with or to audition, and returns the name it is stored under.
func fetchDrafter(ctx context.Context, name string, progress func(catalogue.Progress)) (string, error) {
	if _, err := model.Inspect(name); err == nil {
		return name, nil
	}
	entry, ok := catalogue.ByName(name)
	if !ok {
		return "", fmt.Errorf("mlxrunner: drafter %s is not in the catalogue", name)
	}
	whole := shard.Range{Start: 0, End: entry.Spec().Blocks}
	local := catalogue.ShardName(entry.Name, whole, shard.Head|shard.Tail)
	if _, err := model.Inspect(local); err == nil {
		return local, nil
	}

	fmt.Fprintf(os.Stderr, "\n  fetching %s to draft with\n", name)
	started := time.Now()
	fetched, err := catalogue.FetchShard(ctx, entry, whole, shard.Head|shard.Tail, progress)
	if err != nil {
		return "", fmt.Errorf("mlxrunner: fetching drafter %s: %w", name, err)
	}
	fmt.Fprintf(os.Stderr, "\n  fetched in %s\n\n", time.Since(started).Round(time.Second))
	return fetched, nil
}

// autoDrafters is the --drafter value that hands the choice to the planner.
const autoDrafters = "auto"

// drafters turns --drafter into what the planner chooses among.
//
// Empty means the session does not speculate. A catalogue name means it must,
// with that drafter, and the plan is refused where the head has no room for
// it. "auto" offers the catalogue models at most half the target's size, and
// not speculating, and lets the planner price each against the fleet.
//
// Where any of those share the target's vocabulary, "auto" offers only those.
// A drafter in the target's own tokens is verified token by token and drafts
// ahead while a frame is on the ring; one from another vocabulary drafts as
// text, is judged only where both tokenizers have just finished a token, and
// cannot draft ahead (modeldraft.go). So a cross-vocabulary drafter is the
// fallback for a target with no relative in the catalogue, not a rival to one
// that has some. Offering every model regardless had a Llama-3.3-70B head on a
// wide-area fleet fetch fifteen candidates, 85 GB, before it could audition
// any, and keep room for Qwen3-8B, the largest, because without measurements
// the planner holds the largest drafter the lap can hide.
//
// A drafter has to come from the catalogue either way, because the head is
// whichever member the plan says, and it fetches what it holds.
func drafters(flag, target string, spec shard.Model, concurrency int, seen session.Tallies) ([]session.Drafter, error) {
	if flag == "" {
		return nil, nil
	}
	if flag != autoDrafters {
		entry, ok := catalogue.ByName(flag)
		if !ok {
			return nil, fmt.Errorf("mlxrunner: drafter %s is not in the catalogue, so the head could not fetch it", flag)
		}
		return []session.Drafter{drafterOf(entry, concurrency, seen.Observed(entry.Name, target))}, nil
	}

	size := int64(spec.Blocks)*spec.BlockBytes + spec.HeadResident
	var same, other []catalogue.Model
	t, known := catalogue.ByName(target)
	for _, entry := range catalogue.All() {
		if entry.Name == target || 2*entry.TotalBytes > size {
			continue
		}
		if known && entry.SharesVocabulary(t) {
			same = append(same, entry)
		} else {
			other = append(other, entry)
		}
	}
	offered := same
	if len(offered) == 0 {
		offered = other
	}
	out := []session.Drafter{{}}
	for _, entry := range offered {
		out = append(out, drafterOf(entry, concurrency, seen.Observed(entry.Name, target)))
	}
	return out, nil
}

// drafterOf is one catalogue model as a drafter candidate: what holding it
// costs and what a step of it reads and runs, all from its own specification,
// and what sessions saw it worth against the target, where any did.
func drafterOf(entry catalogue.Model, concurrency int, seen *session.Observed) session.Drafter {
	spec := entry.Spec()
	return session.Drafter{
		Name:      entry.Name,
		Bytes:     drafterFootprint(spec, concurrency),
		StepBytes: int64(spec.Blocks)*spec.BlockBytes + spec.HeadBytes,
		Layers:    spec.Blocks,
		Observed:  seen,
	}
}

// drafterFootprint is what a drafter costs the head: all of its weights, the
// cache its context window takes for each request served at once, and the
// branch caches it pre-drafts into while a frame is on the ring.
func drafterFootprint(spec shard.Model, concurrency int) int64 {
	window := int64(modelDraftWindow)
	if spec.Context > 0 {
		window = min(window, int64(spec.Context/2))
	}
	perToken := spec.KVBytesPerToken * int64(spec.Blocks)
	weights := int64(spec.Blocks)*spec.BlockBytes + spec.HeadResident
	cache := perToken * window * int64(max(concurrency, 1))
	// Branches are built and freed within a round, one request at a time on
	// the MLX thread, so one set is enough however many requests are served.
	// The slack covers the draft steps each branch appends.
	branches := perToken * preDraftRows * (preDraftContext + preDraftSlack)
	return weights + cache + branches
}

// assignedRole is the assignment's role in the terms the model store uses.
func assignedRole(a session.Assignment) shard.Role {
	var role shard.Role
	if a.Head {
		role |= shard.Head
	}
	if a.Tail {
		role |= shard.Tail
	}
	return role
}

// fetchAssigned fetches what this member was assigned, its blocks and, on a
// speculating head, the drafter and every other drafter the plan names for it,
// to audition or to move to mid-session, all at once. They are independent
// downloads of different files, so none waits for another; the session still
// starts only once all are there, since the plan counted on them, and so the
// head never fetches while it serves. drafters maps every drafter the head
// then has on disk, its own included, to its local name.
//
// report, when not nil, is handed each fetch's progress as well, under the
// fetch's label.
func fetchAssigned(ctx context.Context, plan session.Plan, a session.Assignment, report func(label string) func(catalogue.Progress)) (local, draft string, drafters map[string]string, err error) {
	progress := newFetchProgress()
	progress.report = report
	g, ctx := errgroup.WithContext(ctx)
	g.Go(func() (err error) {
		local, err = weightsFor(ctx, plan, a, progress.part("blocks"))
		return err
	})
	g.Go(func() (err error) {
		draft, err = drafterFor(ctx, plan, a, progress.part("drafter"))
		return err
	})
	var mu sync.Mutex
	if a.Head {
		drafters = map[string]string{}
		names := slices.Compact(slices.Sorted(slices.Values(slices.Concat(plan.Auditions, plan.Alternates))))
		for _, name := range names {
			if name == plan.Drafter {
				continue // fetched as the drafter
			}
			g.Go(func() error {
				l, err := fetchDrafter(ctx, name, progress.part(name))
				mu.Lock()
				drafters[name] = l
				mu.Unlock()
				return err
			})
		}
	}
	err = g.Wait()
	if err == nil && a.Head && draft != "" {
		drafters[plan.Drafter] = draft
	}
	return local, draft, drafters, err
}

// fetchProgress reports every fetch in flight on one line, rate-limited.
//
// A shard is gigabytes and a domestic link is slow, so the alternative is
// several minutes of a session appearing to have hung; and two downloads each
// redrawing the one line would only show whichever wrote last.
type fetchProgress struct {
	report func(label string) func(catalogue.Progress)

	mu      sync.Mutex
	started time.Time
	last    time.Time
	labels  []string
	parts   map[string]catalogue.Progress
}

func newFetchProgress() *fetchProgress {
	return &fetchProgress{started: time.Now(), parts: map[string]catalogue.Progress{}}
}

// part is the progress callback for one of the fetches.
func (f *fetchProgress) part(label string) func(catalogue.Progress) {
	var report func(catalogue.Progress)
	if f.report != nil {
		report = f.report(label)
	}
	return func(p catalogue.Progress) {
		if report != nil {
			report(p)
		}
		f.mu.Lock()
		defer f.mu.Unlock()
		if _, ok := f.parts[label]; !ok {
			f.labels = append(f.labels, label)
		}
		f.parts[label] = p
		now := time.Now()
		if p.Done < p.Total && now.Sub(f.last) < time.Second {
			return
		}
		f.last = now

		var line strings.Builder
		var bytes int64
		for _, l := range f.labels {
			q := f.parts[l]
			bytes += q.Bytes
			fmt.Fprintf(&line, "  %s %.0f/%.0f MB", l, float64(q.Bytes)/1e6, float64(q.Want)/1e6)
		}
		if elapsed := now.Sub(f.started).Seconds(); elapsed > 0 {
			fmt.Fprintf(&line, "  %.0f MB/s", float64(bytes)/1e6/elapsed)
		}
		fmt.Fprintf(os.Stderr, "\r%s   ", line.String())
	}
}

// describe is what the planner needs to know about a model, from whichever
// source can say.
//
// A model held locally describes itself, which is the case every session so far
// has been in. One the catalogue knows but this machine does not have is
// described from the catalogue, because a host does not need a model's weights
// to divide it -- it needs its shape, and asking a member to hold the whole
// thing before it can propose splitting it is the assumption this file exists
// to remove.
func describe(modelName string) (shard.Model, error) {
	spec, err := model.Inspect(modelName)
	if err == nil {
		return spec, nil
	}
	if entry, ok := catalogue.ByName(modelName); ok {
		return entry.Spec(), nil
	}
	return shard.Model{}, err
}

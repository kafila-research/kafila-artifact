package mlxrunner

import (
	"context"
	"fmt"
	"os"
	"time"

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
func weightsFor(ctx context.Context, plan session.Plan, a session.Assignment) (string, error) {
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
	name, err := catalogue.FetchShard(ctx, entry, a.Blocks, role, showFetch(started))
	if err != nil {
		return "", fmt.Errorf("mlxrunner: fetching blocks %s of %s: %w", a.Blocks, plan.Model, err)
	}

	fmt.Fprintf(os.Stderr, "\n  fetched in %s\n\n", time.Since(started).Round(time.Second))
	return name, nil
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

// showFetch reports progress on one line.
//
// A shard is gigabytes and a domestic link is slow, so the alternative is
// several minutes of a session appearing to have hung. Rate-limited rather than
// printed per tensor, because a large model is thousands of them.
func showFetch(started time.Time) func(catalogue.Progress) {
	var last time.Time
	return func(p catalogue.Progress) {
		now := time.Now()
		if p.Done < p.Total && now.Sub(last) < time.Second {
			return
		}
		last = now

		elapsed := now.Sub(started).Seconds()
		var rate float64
		if elapsed > 0 {
			rate = float64(p.Bytes) / 1e6 / elapsed
		}
		fmt.Fprintf(os.Stderr, "\r  %d/%d tensors  %.0f/%.0f MB  %.0f MB/s   ",
			p.Done, p.Total, float64(p.Bytes)/1e6, float64(p.Want)/1e6, rate)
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

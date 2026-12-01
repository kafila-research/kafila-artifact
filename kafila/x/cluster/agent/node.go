package agent

import (
	"fmt"
	"log/slog"
	"time"

	"github.com/ollama/ollama/x/cluster/ring"

	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// ServeNode loads a shard and serves it until the listener closes. It is what a
// non-head process runs.
func ServeNode(spec ring.NodeSpec) (*Server, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}

	thread, err := StartThread("shard" + spec.Blocks.String())
	if err != nil {
		return nil, err
	}

	s, err := Load(thread, Config{
		ModelName:  spec.Model,
		Assignment: spec.Assignment(),
		Model:      spec.ModelSpec(),
	})
	if err != nil {
		return nil, err
	}

	srv, err := Listen(s, spec.Listen)
	if err != nil {
		return nil, err
	}

	slog.Info("shard node serving",
		"blocks", spec.Blocks, "role", spec.Assignment().Role, "address", srv.Addr())

	return srv, nil
}

// DialStages connects to the downstream nodes, in pipeline order.
//
// Nodes are dialled with a retry window because a cluster starts as several
// processes at once and the head has no way to know when its peers finished
// loading. Loading a shard reads hundreds of megabytes, so the first connection
// attempt routinely arrives too early.
func DialStages(addresses []string, blocks []shard.Range, timeout time.Duration) ([]*Stage, error) {
	var stages []*Stage

	for i, addr := range addresses {
		deadline := time.Now().Add(timeout)

		var (
			s   *Stage
			err error
		)
		for {
			label := ""
			if i < len(blocks) {
				label = blocks[i].String()
			}
			s, err = Dial(fmt.Sprintf("stage%d", i+1), addr, label, 2*time.Second)
			if err == nil || time.Now().After(deadline) {
				break
			}
			time.Sleep(250 * time.Millisecond)
		}
		if err != nil {
			for _, done := range stages {
				_ = done.Close()
			}
			return nil, fmt.Errorf("agent: stage %d at %s did not come up within %s: %w", i+1, addr, timeout, err)
		}

		slog.Info("connected to stage", "stage", i+1, "address", addr)
		stages = append(stages, s)
	}

	return stages, nil
}

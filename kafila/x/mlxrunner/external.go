package mlxrunner

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// ExternalClient is a runner the model server did not start: a session's
// head, answering on this machine at the address its session reported.
//
// The head serves the same interface a runner subprocess does, so everything
// that talks to it is Client's. What differs is ownership. The server did not
// start it, so it does not stop it, and the memory it holds is the session's
// and spread over several machines, so none of it counts against what this
// machine has left for its own models.
type ExternalClient struct {
	*Client
}

// NewExternalClient reaches the runner at base, such as
// "http://127.0.0.1:52374", under the name the model server knows it by.
func NewExternalClient(name, base string, softContextLength int) *ExternalClient {
	return &ExternalClient{Client: &Client{
		modelName:         name,
		base:              strings.TrimRight(base, "/"),
		softContextLength: softContextLength,
		done:              make(chan struct{}),
		client:            &http.Client{},
	}}
}

// Load checks the runner is answering; there is nothing to start.
func (c *ExternalClient) Load(ctx context.Context, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	if err := c.Ping(ctx); err != nil {
		return nil, fmt.Errorf("the session running %s is not answering at %s: %w", c.modelName, c.base, err)
	}
	return nil, nil
}

// WaitUntilRunning waits briefly for the runner to answer. It is already
// serving, or the session would not have reported it.
func (c *ExternalClient) WaitUntilRunning(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	for {
		if err := c.Ping(ctx); err == nil {
			return nil
		} else if ctx.Err() != nil {
			return fmt.Errorf("the session running %s is not answering at %s: %w", c.modelName, c.base, err)
		}
		select {
		case <-ctx.Done():
		case <-time.After(200 * time.Millisecond):
		}
	}
}

// Close leaves the runner running: it belongs to the session.
func (c *ExternalClient) Close() error { return nil }

// Pid is -1: the runner is no process of the model server's.
func (c *ExternalClient) Pid() int { return -1 }

// HasExited reports false: the session says when its runner has gone, by
// taking it out of the registry.
func (c *ExternalClient) HasExited() bool { return false }

// MemorySize is nothing: the model's memory is the session's.
func (c *ExternalClient) MemorySize() (total, vram uint64) { return 0, 0 }

// VRAMByGPU is nothing, for the same reason.
func (c *ExternalClient) VRAMByGPU(ml.DeviceID) uint64 { return 0 }

var _ llm.LlamaServer = (*ExternalClient)(nil)

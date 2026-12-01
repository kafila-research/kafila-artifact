package mlxrunner

import (
	"fmt"
	"runtime"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// profile is what `runner --session --profile --model NAME` prints: what one
// block and being the head cost this machine for that model, the figures
// --baseline pipeedge plans from (--profile-block-us, --profile-head-us).
type profile struct {
	Name    string  `json:"name"`
	Model   string  `json:"model"`
	Device  string  `json:"device,omitempty"`
	Backend string  `json:"backend,omitempty"`
	BlockUs float64 `json:"block_us"`
	HeadUs  float64 `json:"head_us"`

	// Uneven says the model's blocks differ in size (Gemma 4), so BlockUs is
	// the cost of a block of its recorded shape, not of every block.
	Uneven bool `json:"uneven,omitempty"`
}

// profileMachine times one block and the head of a catalogue model on this
// machine, at the model's shapes and storage, on zeros and with nothing
// fetched.
//
// PipeEdge profiles every layer on every device before it plans, the
// embedding and the classifier among them. Collecting those figures from
// sessions instead would take a pass per candidate placement, since a machine
// pays the head's cost only when it is the head; collecting them this way
// takes a few seconds per machine, before any placement exists, which is the
// strongest form of the baseline and the one its paper describes.
func profileMachine(name, modelName string) (profile, error) {
	if modelName == "" {
		return profile{}, fmt.Errorf("mlxrunner: --profile needs --model")
	}
	m, ok := catalogue.ByName(modelName)
	if !ok {
		return profile{}, fmt.Errorf("mlxrunner: --profile: %q is not in the catalogue", modelName)
	}
	shape, ok := shapeOf(m)
	if !ok {
		return profile{}, fmt.Errorf("mlxrunner: --profile: the catalogue does not record %s's whole shape", modelName)
	}

	p := profile{Name: name, Model: modelName, Uneven: m.UnevenBlocks}
	var err error
	done := make(chan struct{})
	go func() {
		// MLX's streams are thread-local; see capability.
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		defer close(done)
		defer mlx.BindThread()

		if err = mlx.CheckInit(); err != nil {
			return
		}
		mlx.BindThread()
		if !mlx.GPUIsAvailable() {
			err = fmt.Errorf("mlxrunner: --profile: no GPU to profile")
			return
		}
		mlx.SetDefaultDeviceGPU()
		p.Device, p.Backend = mlx.DeviceName(), mlx.Backend()

		p.BlockUs = mlx.BlocksCost(shape)
		mlx.Sweep()
		mlx.ClearCache()
		p.HeadUs = mlx.HeadCost(shape)
		mlx.Sweep()
		mlx.ClearCache()
	}()
	<-done
	if err != nil {
		return profile{}, err
	}
	if p.BlockUs <= 0 || p.HeadUs <= 0 {
		return profile{}, fmt.Errorf("mlxrunner: --profile: %s did not time on this machine", modelName)
	}
	return p, nil
}

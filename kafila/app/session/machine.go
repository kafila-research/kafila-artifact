package session

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"time"

	"github.com/ollama/ollama/x/cluster/control"
)

// describeTimeout bounds finding out about this machine. It loads the
// runtime and does one small calculation on the GPU, which takes a moment,
// not minutes.
const describeTimeout = 30 * time.Second

// describe asks the runner what it makes of this machine
// (kafila runner --session --describe).
func describe(ctx context.Context, cmd *exec.Cmd) (control.Machine, error) {
	ctx, cancel := context.WithTimeout(ctx, describeTimeout)
	defer cancel()
	stop := context.AfterFunc(ctx, func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
	})
	defer stop()

	var out, errOut bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errOut
	if err := cmd.Run(); err != nil {
		return control.Machine{}, fmt.Errorf("find out about this machine: %w: %s", err, lastLine(errOut.String()))
	}
	var m control.Machine
	if err := json.Unmarshal(out.Bytes(), &m); err != nil {
		return control.Machine{}, fmt.Errorf("read what the runner said of this machine: %w", err)
	}
	return m, nil
}

func lastLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		return s[i+1:]
	}
	return s
}

// DeviceName is what this computer is called where people see it: the name
// its owner gave it, such as "Sana's ThinkPad", where the system keeps one,
// and its host name otherwise.
func DeviceName() string {
	if runtime.GOOS == "darwin" {
		if out, err := exec.Command("scutil", "--get", "ComputerName").Output(); err == nil {
			if name := strings.TrimSpace(string(out)); name != "" {
				return name
			}
		}
	}
	if name, err := os.Hostname(); err == nil && name != "" {
		return strings.TrimSuffix(name, ".local")
	}
	return "This computer"
}

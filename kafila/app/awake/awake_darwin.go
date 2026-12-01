package awake

import (
	"os"
	"os/exec"
	"strconv"
)

// platformStart runs caffeinate, which keeps the computer from sleeping when
// idle for as long as it runs. It watches this process too, so it cannot
// outlive the app however the app ends.
func platformStart(string) (func(), error) {
	cmd := exec.Command("caffeinate", "-i", "-w", strconv.Itoa(os.Getpid()))
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}, nil
}

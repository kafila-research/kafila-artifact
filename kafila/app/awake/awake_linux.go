package awake

import (
	"os"
	"os/exec"
	"strconv"
)

// platformStart asks systemd not to let the computer sleep, for as long as a
// process it runs lives: one that waits for this process, so it cannot
// outlive the app however the app ends.
func platformStart(reason string) (func(), error) {
	cmd := exec.Command("systemd-inhibit", "--what=idle:sleep", "--who=Kafila", "--why="+reason, "--mode=block",
		"tail", "--pid="+strconv.Itoa(os.Getpid()), "-f", "/dev/null")
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}, nil
}

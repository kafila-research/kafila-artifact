package awake

import (
	"runtime"

	"golang.org/x/sys/windows"
)

const (
	esContinuous     = 0x80000000
	esSystemRequired = 0x00000001
)

var setThreadExecutionState = windows.NewLazySystemDLL("kernel32.dll").NewProc("SetThreadExecutionState")

// platformStart tells Windows the system is required, from a thread of its
// own: the request belongs to the thread that made it, and lasts until that
// thread clears it or ends.
func platformStart(string) (func(), error) {
	started := make(chan error, 1)
	stop := make(chan struct{})
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if r, _, err := setThreadExecutionState.Call(esContinuous | esSystemRequired); r == 0 {
			started <- err
			return
		}
		started <- nil
		<-stop
		setThreadExecutionState.Call(esContinuous) //nolint:errcheck
	}()
	if err := <-started; err != nil {
		return nil, err
	}
	return func() { close(stop) }, nil
}

package ring

import (
	"net"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
)

// Injected delay stands in for distance, and distance is spent in flight: a
// sender hands a frame to the network and carries on. A Send that slept for
// the delay itself hid the first leg of every lap from anything overlapping
// work with the frame, which is exactly what a speculating head does.
func TestInjectedDelayIsSpentInFlightAndKeepsOrder(t *testing.T) {
	near, far := net.Pipe()
	defer far.Close()
	l := &Link{Name: "next", conn: near}
	const delay = 80 * time.Millisecond
	l.Simulate(delay)
	defer l.Close()

	got := make(chan uint64, 3)
	arrived := make(chan time.Time, 3)
	go func() {
		for range 3 {
			var req wire.Request
			if _, err := wire.ReadFrame(far, &req); err != nil {
				t.Errorf("read: %v", err)
				return
			}
			got <- req.Seq
			arrived <- time.Now()
		}
	}()

	sent := time.Now()
	for seq := uint64(1); seq <= 3; seq++ {
		if err := l.Send(wire.Request{Seq: seq}, []byte{byte(seq)}); err != nil {
			t.Fatalf("send %d: %v", seq, err)
		}
	}
	if took := time.Since(sent); took > delay/2 {
		t.Errorf("three sends took %s; a send should hand the frame over and return", took)
	}

	for want := uint64(1); want <= 3; want++ {
		select {
		case seq := <-got:
			if seq != want {
				t.Errorf("frame %d arrived where %d should have", seq, want)
			}
			if at := <-arrived; at.Sub(sent) < delay {
				t.Errorf("frame %d arrived after %s, before its %s delay", seq, at.Sub(sent), delay)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("frame %d never arrived", want)
		}
	}
}

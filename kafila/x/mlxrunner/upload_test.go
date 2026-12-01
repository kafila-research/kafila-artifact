package mlxrunner

import (
	"net"
	"testing"
	"time"
)

// The upload is measured from how the rendezvous's replies to a train of
// probes are spaced, and is zero where too few replies came back to say.
func TestUploadIsMeasuredFromTheSpacingOfReplies(t *testing.T) {
	srv := testRendezvous(t)
	pc, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer pc.Close()
	// As a member does: reach first, which also waits out the rendezvous
	// binding its probe port.
	if measureReach(pc, srv.Addr()) == nil {
		t.Fatal("the probe was not answered")
	}
	if got := measureUpload(pc, srv.Addr()); got <= 0 {
		t.Fatalf("measured %v over loopback, want a rate", got)
	}

	// Replies a millisecond apart are 1200 bytes a millisecond.
	at := time.Now()
	heard := map[int]time.Time{}
	for i := range uploadProbes {
		heard[i] = at.Add(time.Duration(i) * time.Millisecond)
	}
	if got := uploadRate(heard, uploadProbeLen); got < 1.19e6 || got > 1.21e6 {
		t.Errorf("rate %v, want 1.2e6", got)
	}
	if got := uploadRate(map[int]time.Time{0: at, 1: at.Add(time.Millisecond)}, uploadProbeLen); got != 0 {
		t.Errorf("two replies of %d gave %v, want no figure", uploadProbes, got)
	}
}

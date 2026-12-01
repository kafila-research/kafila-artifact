package session

import (
	"errors"
	"net"
	"testing"
	"time"
)

// A ring's link to a peer that has not accepted yet is dialled again rather
// than given up on: the rendezvous answers that nobody accepted after ten
// minutes, and a peer still fetching its share over a slow link takes longer.
func TestARingLinkWaitsPastTheRendezvousForASlowPeer(t *testing.T) {
	near, far := net.Pipe()
	defer near.Close()
	defer far.Close()
	attempts := 0
	tr := &RelayTransport{dial: func(string, time.Duration) (net.Conn, error) {
		attempts++
		if attempts < 3 {
			return nil, errors.New("rendezvous: nobody accepted")
		}
		return near, nil
	}}
	conn, err := tr.Dial("slow", time.Minute)
	if err != nil || conn != near {
		t.Fatalf("dial = %v, %v; want the connection once the peer accepted", conn, err)
	}
	if attempts != 3 {
		t.Errorf("dialled %d times, want 3", attempts)
	}
}

// Anything else is not a peer still on its way, and fails at once; and a
// peer that never accepts is given up on once the link's time is spent.
func TestARingLinkGivesUpOnWhatWaitingCannotFix(t *testing.T) {
	attempts := 0
	tr := &RelayTransport{dial: func(string, time.Duration) (net.Conn, error) {
		attempts++
		return nil, errors.New("session: no key for gone, so nothing can be sent to it")
	}}
	if _, err := tr.Dial("gone", time.Minute); err == nil || attempts != 1 {
		t.Errorf("dialled %d times for an error waiting cannot fix (%v)", attempts, err)
	}

	attempts = 0
	tr = &RelayTransport{dial: func(_ string, left time.Duration) (net.Conn, error) {
		attempts++
		time.Sleep(min(left, 300*time.Millisecond))
		return nil, errors.New("rendezvous: nobody accepted")
	}}
	start := time.Now()
	if _, err := tr.Dial("never", 1500*time.Millisecond); err == nil {
		t.Fatal("a peer that never accepted was reached")
	}
	if took := time.Since(start); took > 3*time.Second || attempts < 2 {
		t.Errorf("gave up after %s and %d attempts; want about the link's 1.5 s, dialling again within it", took, attempts)
	}
}

package session

import (
	"errors"
	"fmt"
	"net"
	"syscall"
	"testing"
	"time"
)

func withRelayDial(t *testing.T, dial func(*Relay, string, string, time.Duration) (net.Conn, error)) {
	t.Helper()
	oldDial, oldPause := relayDial, connectPause
	relayDial, connectPause = dial, 0
	t.Cleanup(func() { relayDial, connectPause = oldDial, oldPause })
}

// A connection to the rendezvous that timed out once is made again, and the
// plan is delivered, rather than the session ending after everyone had joined.
func TestAPlanIsDeliveredAfterTheRendezvousDropsAConnection(t *testing.T) {
	tries := 0
	withRelayDial(t, func(*Relay, string, string, time.Duration) (net.Conn, error) {
		tries++
		if tries == 1 {
			return nil, fmt.Errorf("rendezvous: dial 192.0.2.1:19400: %w",
				&net.OpError{Op: "dial", Net: "tcp", Err: syscall.ETIMEDOUT})
		}
		a, b := net.Pipe()
		go func() { buf := make([]byte, 1<<16); _, _ = b.Read(buf); b.Close() }()
		return a, nil
	})
	conn, err := deliverDial(nil, "m1", time.Second)
	if err != nil {
		t.Fatalf("a dial that timed out once was not made again: %v", err)
	}
	conn.Close()
	if tries != 2 {
		t.Errorf("dialled %d times, want 2", tries)
	}
}

// An answer is not retried: a member whose key does not match was reached,
// and dialling it again would only ask the same question.
func TestARefusalIsNotDialledAgain(t *testing.T) {
	tries := 0
	refused := errors.New("session: unknown key")
	withRelayDial(t, func(*Relay, string, string, time.Duration) (net.Conn, error) {
		tries++
		return nil, refused
	})
	if _, err := deliverDial(nil, "m1", time.Second); !errors.Is(err, refused) {
		t.Fatalf("got %v, want the refusal", err)
	}
	if tries != 1 {
		t.Errorf("a refusal was dialled %d times, want once", tries)
	}
}

// A rendezvous that cannot be reached at all is given up on after a few
// attempts, with the dial's own error.
func TestAnUnreachableRendezvousIsGivenUpOn(t *testing.T) {
	tries := 0
	withRelayDial(t, func(*Relay, string, string, time.Duration) (net.Conn, error) {
		tries++
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	})
	if _, err := deliverDial(nil, "m1", time.Second); !CouldNotConnect(err) {
		t.Fatalf("got %v, want the dial's error", err)
	}
	if tries != connectAttempts {
		t.Errorf("dialled %d times, want %d", tries, connectAttempts)
	}
}

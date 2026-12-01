package session

import (
	"errors"
	"log/slog"
	"net"
	"time"
)

// How many times a connection to the rendezvous is attempted before giving
// up, and the pause between attempts. Variables so tests need not wait.
var (
	connectAttempts = 3
	connectPause    = 2 * time.Second
)

// RetryConnect runs dial until it connects, answers, or has failed to connect
// connectAttempts times.
//
// A session opens a fresh connection to the rendezvous at every step of
// forming: the host to open it, each member to join, the host again for every
// member it delivers a plan to. Each was attempted once, so one connect that
// timed out anywhere ended the session. On a phone's hotspot that happened in
// three of a dozen local sessions ("connect: operation timed out", "i/o
// timeout"), with the rendezvous idle and the next ten connects fine; a
// residential member meets the same, less often.
//
// Only a connection that was never made is tried again: nothing was sent on
// it, so trying again cannot join or deliver twice. Anything past the
// connection (a session code the rendezvous does not know, a key that does not
// match, a refused handshake) is an answer, and is returned at once.
func RetryConnect[T any](what string, dial func() (T, error)) (T, error) {
	var (
		v   T
		err error
	)
	for attempt := 1; attempt <= connectAttempts; attempt++ {
		if v, err = dial(); err == nil {
			return v, nil
		}
		if !CouldNotConnect(err) || attempt == connectAttempts {
			break
		}
		slog.Info("session: could not connect to the rendezvous; trying again",
			"to", what, "attempt", attempt, "error", err)
		time.Sleep(connectPause)
	}
	return v, err
}

// CouldNotConnect is whether err is a connection that was never made, as
// opposed to one that was made and then answered with a refusal.
func CouldNotConnect(err error) bool {
	var op *net.OpError
	return errors.As(err, &op) && op.Op == "dial"
}

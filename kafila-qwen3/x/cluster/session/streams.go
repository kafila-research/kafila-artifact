package session

// The streams a session opens between two machines.
//
// A peer is not one endpoint. It takes its assignment on one listener, ring
// frames on another, and — if it is the head — the runner's interface on a
// third. The rendezvous pairs a dial with a listener by peer *and* stream, so
// these names are what stop a prompt arriving where a hidden state was expected.
//
// They are constants rather than literals at each call site because the two
// ends are in different functions, sometimes on different machines, and a
// mismatch does not fail loudly: the dial simply waits for a listener that is
// not there under that name.
const (
	// StreamSession carries the plan from the host to each member, once.
	StreamSession = "session"

	// StreamRing carries hidden states between neighbours, for the life of the
	// session.
	StreamRing = "ring"

	// StreamHTTP carries the runner's interface from the head to any member
	// serving it locally.
	StreamHTTP = "http"
)

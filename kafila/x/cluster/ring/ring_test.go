package ring

import (
	"fmt"
	"net"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// stub holds a range of blocks and does nothing to the activation.
//
// It is what a node looks like with the inference taken out: the ring's job is
// to accept a frame, have somebody's blocks applied, and pass it on, and none
// of that depends on what applying them means.
type stub struct {
	blocks  shard.Range
	offsets map[string]int
}

func (s *stub) Blocks() shard.Range { return s.blocks }

func (s *stub) Forward(sequence, dtype string, shape []int, payload []byte,
	_, _ []int32,
) (string, []int, []byte, error) {
	s.offsets[sequence]++
	return dtype, shape, payload, nil
}

func (s *stub) Offset(sequence string) int { return s.offsets[sequence] }
func (s *stub) Release(sequence string) error {
	delete(s.offsets, sequence)
	return nil
}

func (s *stub) Reset() error {
	s.offsets = map[string]int{}
	return nil
}

func freePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

// A frame has to cross every node in order and come back describing all of them.
//
// This is the first test of a ring larger than two anything has run: every
// session measured so far had exactly two machines, so the behaviour of a
// three-stage circuit was assumed rather than checked.
func TestAFrameCrossesEveryStageInOrder(t *testing.T) {
	const stages = 3

	ports := make([]int, stages+1)
	for i := range ports {
		ports[i] = freePort(t)
	}

	// The last node forwards to a listener this test owns, which stands in for
	// the head the frame would return to.
	returned, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", ports[stages]))
	if err != nil {
		t.Fatal(err)
	}
	defer returned.Close()

	// Started concurrently, because that is how a ring forms: every node dials
	// its successor, so any sequential order has somebody dialling a node that
	// does not exist yet. The code listens before it dials for exactly this
	// reason, and starting them together is what tests that it does.
	blocks := []shard.Range{{Start: 0, End: 4}, {Start: 4, End: 9}, {Start: 9, End: 12}}
	built := make(chan error, stages)
	for i := range stages {
		go func() {
			node, err := Serve(NodeSpec{
				Model: "test", Blocks: blocks[i], TotalBlocks: 12,
				Listen: fmt.Sprintf(":%d", ports[i]),
				Next:   fmt.Sprintf("127.0.0.1:%d", ports[i+1]),
				Tail:   i == stages-1,
			}, Direct{Address: fmt.Sprintf("127.0.0.1:%d", ports[i])}, 20*time.Second,
				&stub{blocks: blocks[i], offsets: map[string]int{}})
			built <- err
			if err != nil {
				return
			}
			t.Cleanup(func() { node.Close() })
			go node.Serve()
		}()
	}
	for range stages {
		if err := <-built; err != nil {
			t.Fatalf("the ring did not form: %v", err)
		}
	}

	conn, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", ports[0]))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()

	payload := make([]byte, 2*8) // one token, hidden 8, two bytes an element
	if err := wire.WriteFrame(conn, wire.Request{
		Request: "r1", Phase: wire.PhaseDecode, Token: 0, Chunk: -1, Seq: 1,
		DType: "BF16", Shape: []int{1, 8}, SeqOffsets: []int32{0}, SeqQueryLens: []int32{1},
	}, payload); err != nil {
		t.Fatal(err)
	}

	back, err := returned.Accept()
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	_ = back.SetReadDeadline(time.Now().Add(10 * time.Second))

	var got wire.Request
	out, err := wire.ReadFrame(back, &got)
	if err != nil {
		t.Fatalf("nothing came back round: %v", err)
	}

	if len(got.Reports) != stages {
		t.Fatalf("frame carries %d stage reports after %d stages: %+v", len(got.Reports), stages, got.Reports)
	}
	for i, r := range got.Reports {
		if want := blocks[i].String(); r.Node != want {
			t.Errorf("report %d is from %q, want %q — stages ran out of order", i, r.Node, want)
		}
	}
	if got.DType != "BF16" || len(got.Shape) != 2 || got.Shape[1] != 8 {
		t.Errorf("payload description changed in transit: dtype=%s shape=%v", got.DType, got.Shape)
	}
	if len(out) != len(payload) {
		t.Errorf("payload came back %d bytes, sent %d", len(out), len(payload))
	}
}

// A frame whose header does not describe its payload must be refused, and by
// the node that received it rather than by whatever tries to use it later.
func TestAMisdescribedFrameIsRefused(t *testing.T) {
	for _, tc := range []struct {
		name string
		req  wire.Request
		size int
	}{
		{"unknown dtype", wire.Request{DType: "FLOAT32", Shape: []int{1, 8}, SeqOffsets: []int32{0}}, 32},
		{"payload too short", wire.Request{DType: "BF16", Shape: []int{1, 8}, SeqOffsets: []int32{0}}, 8},
		{"no sequence offsets", wire.Request{DType: "BF16", Shape: []int{1, 8}}, 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := wire.ValidateFrame(tc.req, make([]byte, tc.size)); err == nil {
				t.Fatal("accepted a frame whose header does not match its payload")
			}
		})
	}
}

// slow holds a frame until it is let go, so a test can close a node while one
// is being applied.
type slow struct {
	stub
	entered, release chan struct{}
}

func (s *slow) Forward(sequence, dtype string, shape []int, payload []byte, o, q []int32) (string, []int, []byte, error) {
	close(s.entered)
	<-s.release
	return s.stub.Forward(sequence, dtype, shape, payload, o, q)
}

// Closing a node waits for the frame it is applying. A node is closed to form
// another ring, and its memory freed straight after; a frame still running
// then would be applied to freed weights.
func TestCloseWaitsForTheFrameInFlight(t *testing.T) {
	port, next := freePort(t), freePort(t)
	sink, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", next))
	if err != nil {
		t.Fatal(err)
	}
	defer sink.Close()
	go func() {
		for {
			c, err := sink.Accept()
			if err != nil {
				return
			}
			defer c.Close()
		}
	}()

	h := &slow{
		stub:    stub{blocks: shard.Range{Start: 0, End: 4}, offsets: map[string]int{}},
		entered: make(chan struct{}), release: make(chan struct{}),
	}
	node, err := Serve(NodeSpec{
		Model: "test", Blocks: h.blocks, TotalBlocks: 8, Tail: true,
		Listen: fmt.Sprintf(":%d", port), Next: fmt.Sprintf("127.0.0.1:%d", next),
	}, Direct{Address: fmt.Sprintf("127.0.0.1:%d", port)}, 5*time.Second, h)
	if err != nil {
		t.Fatal(err)
	}
	go node.Serve()

	conn, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if err := wire.WriteFrame(conn, wire.Request{
		Request: "r1", Phase: wire.PhaseDecode, Chunk: -1, Seq: 1,
		DType: "BF16", Shape: []int{1, 8}, SeqOffsets: []int32{0}, SeqQueryLens: []int32{1},
	}, make([]byte, 16)); err != nil {
		t.Fatal(err)
	}
	<-h.entered

	closed := make(chan struct{})
	go func() {
		node.Close()
		close(closed)
	}()
	select {
	case <-closed:
		t.Fatal("Close returned while a frame was still being applied")
	case <-time.After(200 * time.Millisecond):
	}
	close(h.release)
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("Close never returned once the frame finished")
	}
}

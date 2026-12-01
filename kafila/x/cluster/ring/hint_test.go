package ring

import (
	"fmt"
	"net"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// hinted records the stamps it is told, and whether each came before the frame
// it belongs to ran.
type hinted struct {
	stub
	mu     sync.Mutex
	hints  []string
	before bool
}

func (h *hinted) Hint(sequence, next string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.hints = append(h.hints, sequence+"->"+next)
	h.before = h.offsets[sequence] == 0
}

// The head stamps each frame with the request it will send next, and every
// node the frame crosses must hear it before running the frame, since that is
// when it decides what to have ready. The stamp travels on the frame itself:
// nothing else is sent.
func TestAFramesStampReachesEveryNodeBeforeItRuns(t *testing.T) {
	const stages = 2
	ports := make([]int, stages+1)
	for i := range ports {
		ports[i] = freePort(t)
	}
	returned, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", ports[stages]))
	if err != nil {
		t.Fatal(err)
	}
	defer returned.Close()

	blocks := []shard.Range{{Start: 0, End: 6}, {Start: 6, End: 12}}
	holders := make([]*hinted, stages)
	built := make(chan error, stages)
	for i := range stages {
		holders[i] = &hinted{stub: stub{blocks: blocks[i], offsets: map[string]int{}}}
		go func() {
			node, err := Serve(NodeSpec{
				Model: "test", Blocks: blocks[i], TotalBlocks: 12,
				Listen: fmt.Sprintf(":%d", ports[i]),
				Next:   fmt.Sprintf("127.0.0.1:%d", ports[i+1]),
				Tail:   i == stages-1,
			}, Direct{Address: fmt.Sprintf("127.0.0.1:%d", ports[i])}, 20*time.Second, holders[i])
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
	if err := wire.WriteFrame(conn, wire.Request{
		Request: "r1", Phase: wire.PhaseDecode, Token: 0, Chunk: -1, Seq: 1, Next: "r2",
		DType: "BF16", Shape: []int{1, 8}, SeqOffsets: []int32{0}, SeqQueryLens: []int32{1},
	}, make([]byte, 16)); err != nil {
		t.Fatal(err)
	}

	back, err := returned.Accept()
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	_ = back.SetReadDeadline(time.Now().Add(10 * time.Second))
	var got wire.Request
	if _, err := wire.ReadFrame(back, &got); err != nil {
		t.Fatalf("nothing came back round: %v", err)
	}

	for i, h := range holders {
		h.mu.Lock()
		if len(h.hints) != 1 || h.hints[0] != "r1->r2" {
			t.Errorf("node %d heard %v, want [r1->r2]", i, h.hints)
		}
		if !h.before {
			t.Errorf("node %d heard the stamp after running the frame", i)
		}
		h.mu.Unlock()
	}
	if got.Next != "r2" {
		t.Errorf("the stamp came back as %q, want r2", got.Next)
	}
}

package ring

import (
	"fmt"
	"math"
	"net"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/wire"
	"github.com/ollama/ollama/x/mlxrunner/shard"
)

// Each row keeps its last real position, which a row padded past its query
// length has before the end.
func TestLastRowsKeepsEachRowsLastRealPosition(t *testing.T) {
	// Two rows of three positions, width two, one byte an element.
	payload := []byte{
		1, 1, 2, 2, 3, 3,
		4, 4, 5, 5, 6, 6,
	}
	shape, out := lastRows("U8", []int{2, 3, 2}, payload, []int32{3, 2})
	if fmt.Sprint(shape) != "[2 1 2]" || fmt.Sprint(out) != "[3 3 5 5]" {
		t.Fatalf("got shape %v payload %v", shape, out)
	}

	// What it cannot read as (batch, length, width) it returns whole.
	shape, out = lastRows("U8", []int{6, 2}, payload, []int32{6})
	if len(out) != len(payload) || len(shape) != 2 {
		t.Errorf("a two-dimensional payload was cut to %v", shape)
	}
}

// The tail sends back only the last position of a frame marked ReturnLast, and
// every node says how long its frame took to arrive and how big it was.
func TestTheTailReturnsOnlyTheLastPositionWhenAsked(t *testing.T) {
	const stages = 3
	ports := make([]int, stages+1)
	for i := range ports {
		ports[i] = freePort(t)
	}
	returned, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", ports[stages]))
	if err != nil {
		t.Fatal(err)
	}
	defer returned.Close()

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
	back, err := func() (net.Conn, error) {
		// The first node dials on as soon as it forms, so the return
		// connection is accepted once and kept for both frames.
		type accepted struct {
			c   net.Conn
			err error
		}
		ch := make(chan accepted, 1)
		go func() { c, err := returned.Accept(); ch <- accepted{c, err} }()
		a := <-ch
		return a.c, a.err
	}()
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()

	// A five-position prompt chunk, hidden width four, bf16: position p's
	// elements all hold byte p.
	payload := make([]byte, 5*4*2)
	for p := range 5 {
		for j := range 8 {
			payload[p*8+j] = byte(p)
		}
	}
	send := func(seq uint64, last bool) (wire.Request, []byte) {
		t.Helper()
		if err := wire.WriteFrame(conn, wire.Request{
			Request: "r1", Phase: wire.PhasePrefill, Token: -1, Chunk: 0, Seq: seq,
			DType: "BF16", Shape: []int{1, 5, 4}, SeqOffsets: []int32{0}, SeqQueryLens: []int32{5},
			ReturnLast: last,
		}, payload); err != nil {
			t.Fatal(err)
		}
		_ = back.SetReadDeadline(time.Now().Add(10 * time.Second))
		var got wire.Request
		out, err := wire.ReadFrame(back, &got)
		if err != nil {
			t.Fatalf("nothing came back round: %v", err)
		}
		return got, out
	}

	got, out := send(1, true)
	if fmt.Sprint(got.Shape) != "[1 1 4]" || len(out) != 8 || out[0] != 4 {
		t.Fatalf("came back as shape %v, %d bytes, first byte %d; want the last position alone", got.Shape, len(out), out[0])
	}
	for i, r := range got.Reports {
		if r.ReceivedBytes != len(payload) {
			t.Errorf("node %d says it received %d bytes, want the whole chunk's %d", i, r.ReceivedBytes, len(payload))
		}
	}

	got, out = send(2, false)
	if fmt.Sprint(got.Shape) != "[1 5 4]" || len(out) != len(payload) {
		t.Errorf("unmarked frame came back as shape %v, %d bytes; want it whole", got.Shape, len(out))
	}
}

// A prompt chunk the head asks to travel compressed is decoded by every node
// before its blocks see it, encoded again for the next link, and reported by
// the size that crossed each link.
func TestACompressedChunkIsDecodedAtEveryNode(t *testing.T) {
	const stages = 3
	ports := make([]int, stages+1)
	for i := range ports {
		ports[i] = freePort(t)
	}
	returned, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", ports[stages]))
	if err != nil {
		t.Fatal(err)
	}
	defer returned.Close()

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

	// Sixteen positions of width 64, bf16, each position's values its index.
	const positions, width = 16, 64
	payload := make([]byte, positions*width*2)
	for p := range positions {
		for j := range width {
			bits := math.Float32bits(float32(p)) >> 16
			payload[(p*width+j)*2] = byte(bits)
			payload[(p*width+j)*2+1] = byte(bits >> 8)
		}
	}
	req := wire.Request{
		Request: "r1", Phase: wire.PhasePrefill, Token: -1, Chunk: 0, Seq: 1,
		DType: "BF16", Shape: []int{1, positions, width}, SeqOffsets: []int32{0}, SeqQueryLens: []int32{positions},
		Compress: wire.EncodingQ8,
	}
	sent := wire.Encode(&req, payload)
	if err := wire.WriteFrame(conn, req, sent); err != nil {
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
	for i, r := range got.Reports {
		if r.CacheOffset < 0 {
			t.Fatalf("node %d failed the frame", i)
		}
		if r.ReceivedBytes != len(sent) {
			t.Errorf("node %d says %d bytes crossed its link, want the encoded %d", i, r.ReceivedBytes, len(sent))
		}
	}
	if got.Encoding != wire.EncodingQ8 {
		t.Fatalf("came back with encoding %q, want it compressed for the last link too", got.Encoding)
	}
	decoded, err := wire.Decode(&got, out)
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded) != len(payload) {
		t.Fatalf("decoded %d bytes, sent %d", len(decoded), len(payload))
	}
	for p := range positions {
		bits := uint32(decoded[p*width*2]) | uint32(decoded[p*width*2+1])<<8
		if v := math.Float32frombits(bits << 16); math.Abs(float64(v)-float64(p)) > 0.1 {
			t.Errorf("position %d came back as %v", p, v)
		}
	}
}

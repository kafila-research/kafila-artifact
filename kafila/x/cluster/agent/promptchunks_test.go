package agent

import (
	"context"
	"fmt"
	"math"
	"net"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/ring"
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
)

// Chunks are sized to a quarter of a second on the slowest link, in steps of
// sixteen, within bounds, and the first goes before anything is measured.
func TestPromptChunksAreSizedToTheSlowestLink(t *testing.T) {
	for _, c := range []struct {
		rate, perToken float64
		want           int
	}{
		{0, 0, promptChunkFirst},
		{450_000, 2_336, 48},        // a hotspot's upload, eight-bit qwen3-1.7b
		{10, 4_096, promptChunkMin}, // hopeless link: still a chunk
		{1e9, 4_096, promptChunkMax},
	} {
		if got := promptChunkFor(c.rate, c.perToken); got != c.want {
			t.Errorf("rate %.0f B/s at %.0f B/token: %d tokens, want %d", c.rate, c.perToken, got, c.want)
		}
	}
}

// A prompt sent in small chunks, several in flight at once, must leave every
// node's caches as sending it whole would: each node takes the chunks in the
// order they arrive, and nothing reorders or loses one.
//
//	OLLAMA_TEST_MLX_MODEL=qwen3-0.6b:0-28-head-tail go test ./x/cluster/agent/ -run TestAPromptInFlightInChunksMatchesOneSentWhole -v
func TestAPromptInFlightInChunksMatchesOneSentWhole(t *testing.T) {
	modelName := os.Getenv("OLLAMA_TEST_MLX_MODEL")
	if modelName == "" {
		t.Skip("set OLLAMA_TEST_MLX_MODEL to a safetensors model name")
	}
	if err := mlx.CheckInit(); err != nil {
		t.Skipf("MLX runtime unavailable: %v", err)
	}
	// It starts an MLX thread of its own, which moves the device's default
	// stream for the whole process; the tests that run on their own thread
	// after it would find no stream. So it runs in a process of its own.
	if os.Getenv("KAFILA_TEST_OWN_PROCESS") == "" {
		cmd := exec.Command(os.Args[0], "-test.run=^TestAPromptInFlightInChunksMatchesOneSentWhole$", "-test.v")
		cmd.Env = append(os.Environ(), "KAFILA_TEST_OWN_PROCESS=1")
		out, err := cmd.CombinedOutput()
		t.Logf("%s", out)
		if err != nil {
			t.Fatalf("in its own process: %v", err)
		}
		return
	}

	spec, err := model.Inspect(modelName)
	if err != nil {
		t.Fatalf("inspect: %v", err)
	}
	plan, err := spec.Split(3)
	if err != nil {
		t.Fatalf("split: %v", err)
	}
	// The nodes share one MLX thread, since MLX streams belong to the thread
	// that made them and a session runs one shard a process. What is under
	// test is the order frames cross the ring, which the network decides.
	thread, err := StartThread("ring")
	if err != nil {
		t.Fatal(err)
	}
	defer thread.Stop(context.Background(), nil)
	shards := make([]*Shard, len(plan))
	for i, a := range plan {
		if shards[i], err = Load(thread, Config{ModelName: modelName, Model: spec, Assignment: a}); err != nil {
			t.Fatalf("load %s: %v", a.Range, err)
		}
	}
	head := shards[0]

	// head -> node 1 -> node 2 -> back to the head, over loopback.
	ports := make([]int, 3)
	for i := range ports {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		ports[i] = l.Addr().(*net.TCPAddr).Port
		l.Close()
	}
	addr := func(i int) string { return fmt.Sprintf("127.0.0.1:%d", ports[i]) }
	ret, err := ring.ListenReturn(ring.Direct{Address: addr(0)})
	if err != nil {
		t.Fatal(err)
	}
	defer ret.Close()
	go ret.Serve()
	for i := 2; i >= 1; i-- {
		next := addr((i + 1) % 3)
		node, err := ring.Serve(ring.NodeSpec{
			Model: modelName, Blocks: plan[i].Range, TotalBlocks: spec.Blocks,
			Listen: fmt.Sprintf(":%d", ports[i]), Next: next, Tail: i == 2,
		}, ring.Direct{Address: addr(i)}, 20*time.Second, shardHolder{shards[i]})
		if err != nil {
			t.Fatalf("node %d: %v", i, err)
		}
		defer node.Close()
		go node.Serve()
	}
	link, err := ring.DialLink(ring.Direct{Address: addr(0)}, "next", addr(1), 20*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer link.Close()
	rm, err := NewRingModel(head, link, ret, nil)
	if err != nil {
		t.Fatal(err)
	}

	text := "<|im_start|>user\nWhy does a short musical note have a less well defined pitch " +
		"than a long one? Answer in two sentences.<|im_end|>\n<|im_start|>assistant\n" +
		"<think>\n\n</think>\n\nA pitch is a frequency, and a frequency needs several cycles " +
		"of the wave to be measured, so the briefer the note the fewer cycles there are and " +
		"the wider the range of frequencies it could be. Squeezing a sound in time spreads it"
	tokens := head.Model.Tokenizer().Encode(text, false)
	prompt, last := tokens[:len(tokens)-1], tokens[len(tokens)-1]
	t.Logf("%d prompt tokens", len(prompt))

	// Arrays are made and read on the head's thread, as the runner does.
	chunk := func(seq string, ids []int32, at int) *batch.Batch {
		b := &batch.Batch{
			Sequence: seq, SeqOffsets: []int32{int32(at)}, SeqQueryLens: []int32{int32(len(ids))},
			LastOnly: true,
		}
		_ = head.OnThread(seq, func() error { b.InputIDs = mlx.FromValues(ids, 1, len(ids)); return nil })
		return b
	}
	nextHidden := func(seq string) []float32 {
		h, _ := rm.Forward(chunk(seq, []int32{last}, len(prompt)), nil)
		if h == nil {
			t.Fatalf("%s: the last token's circuit failed", seq)
		}
		var out []float32
		_ = head.OnThread(seq, func() error { out = floats(h); return nil })
		return out
	}

	// Whole: one frame.
	if h, _ := rm.Forward(chunk("whole", prompt, 0), nil); h == nil {
		t.Fatal("the whole prompt's circuit failed")
	}
	whole := nextHidden("whole")

	// Chunked: sixteen tokens a frame, folded in order, with window frames in
	// flight at once.
	const size = 16
	inChunks := func(seq string, window int) []float32 {
		var waits []func() (*mlx.Array, *mlx.Array)
		for at := 0; at < len(prompt); at += size {
			await, err := rm.Dispatch(chunk(seq, prompt[at:min(at+size, len(prompt))], at))
			if err != nil {
				t.Fatalf("dispatch at %d: %v", at, err)
			}
			waits = append(waits, await)
			if len(waits) >= window {
				if h, _ := waits[0](); h == nil {
					t.Fatal("a chunk's circuit failed, or left the nodes disagreeing")
				}
				waits = waits[1:]
			}
		}
		for _, w := range waits {
			if h, _ := w(); h == nil {
				t.Fatal("a chunk's circuit failed, or left the nodes disagreeing")
			}
		}
		return nextHidden(seq)
	}
	stepwise := inChunks("stepwise", 1)
	chunked := inChunks("chunked", 3)

	// The same chunks one at a time and three at a time are the same
	// arithmetic in the same order, so anything in flight reordering or
	// losing a chunk shows as any difference at all.
	for i := range stepwise {
		if stepwise[i] != chunked[i] {
			t.Fatalf("value %d: %v one chunk at a time, %v three in flight", i, stepwise[i], chunked[i])
		}
	}

	var maxAbs, peak float64
	for i := range whole {
		maxAbs = math.Max(maxAbs, math.Abs(float64(whole[i]-chunked[i])))
		peak = math.Max(peak, math.Abs(float64(whole[i])))
	}
	// Against one frame the shapes differ, so bf16 rounding differs too.
	t.Logf("next-token hidden state: max |whole - chunked| %.4f against peak %.2f", maxAbs, peak)
	if maxAbs/peak > 0.02 {
		t.Fatalf("a prompt sent in chunks in flight differs from one sent whole by %.4f of the peak", maxAbs/peak)
	}
}

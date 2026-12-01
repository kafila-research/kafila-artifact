package agent

import "testing"

// A stage learns which session comes next only from the head's stamp, and uses
// each stamp once: a frame without one anticipates nothing.
func TestAStampNamesTheNextSessionOnce(t *testing.T) {
	s := &Shard{sessions: map[string]*shardSession{"a": {}, "b": {}}}
	s.SetKVBudget(1 << 30)
	s.Hint("a", "b")
	if next, ok := s.stamped("a"); !ok || next != "b" {
		t.Errorf("after a's frame the stage expects %q (%v), want b", next, ok)
	}
	if next, ok := s.stamped("a"); ok {
		t.Errorf("a used stamp was used again: %q", next)
	}
	// A frame naming itself, or nobody, carries no expectation.
	s.Hint("a", "a")
	s.Hint("b", "")
	if _, ok := s.stamped("a"); ok {
		t.Error("a frame naming itself set an expectation")
	}
	if _, ok := s.stamped("b"); ok {
		t.Error("a frame naming nobody set an expectation")
	}
}

// With no budget the stage keeps everything and does no residency work.
func TestNoBudgetMeansNoResidencyWork(t *testing.T) {
	s := &Shard{sessions: map[string]*shardSession{"a": {}, "b": {}}}
	s.Hint("a", "b")
	s.resident(s.sessions["a"])
	s.anticipate("a", "b")
	if s.kv.hints != nil || s.kv.parks+s.kv.restoresAhead+s.kv.restoresOnArrival != 0 {
		t.Error("residency did work without a budget")
	}
}

// The mirror holds each head's positions in the device layout, so rows written
// at different times and a later growth in capacity must land where the device
// buffer would have them.
func TestTheMirrorPlacesRowsWhereTheDeviceHasThem(t *testing.T) {
	const rows, rowBytes = 2, 3
	capacity := 4
	dst := make([]byte, rows*capacity*rowBytes)
	placeRows(dst, rows, capacity, rowBytes, 0, []byte{1, 1, 1, 2, 2, 2, 5, 5, 5, 6, 6, 6}, 2)
	placeRows(dst, rows, capacity, rowBytes, 2, []byte{3, 3, 3, 7, 7, 7}, 1)
	want := []byte{1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 0, 5, 5, 5, 6, 6, 6, 7, 7, 7, 0, 0, 0}
	for i := range want {
		if dst[i] != want[i] {
			t.Fatalf("after appends: got %v, want %v", dst, want)
		}
	}
	grown := make([]byte, rows*6*rowBytes)
	growRows(grown, dst, rows, capacity, 6, rowBytes, 3)
	want = []byte{1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 6, 6, 6, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	for i := range want {
		if grown[i] != want[i] {
			t.Fatalf("after growth: got %v, want %v", grown, want)
		}
	}
}

// What a session parks as managed memory raises the ceiling once, however it
// is recorded, and is given back as it is restored or freed.
func TestParkedCacheIsCountedOnceAndGivenBack(t *testing.T) {
	sess := &shardSession{}
	sess.spill(3 << 20)
	sess.spill(5 << 20) // a second record replaces the first
	if sess.spilled != 5<<20 {
		t.Fatalf("spilled = %d, want the latest record", sess.spilled)
	}
	sess.unspill()
	sess.unspill()
	if sess.spilled != 0 {
		t.Fatalf("spilled = %d after giving it back", sess.spilled)
	}
}

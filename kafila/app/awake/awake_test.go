package awake

import (
	"errors"
	"testing"
)

func TestHoldingIsCounted(t *testing.T) {
	var starts, stops int
	h := &Holder{start: func(string) (func(), error) {
		starts++
		return func() { stops++ }, nil
	}}

	a := h.Hold("group")
	b := h.Hold("group")
	if starts != 1 || !h.Held() {
		t.Fatalf("started %d times for two holds", starts)
	}
	a()
	a() // releasing twice releases once
	if stops != 0 || !h.Held() {
		t.Fatal("stopped while still held")
	}
	b()
	if stops != 1 || h.Held() {
		t.Fatalf("stopped %d times once released", stops)
	}

	h.Hold("again")()
	if starts != 2 || stops != 2 {
		t.Fatalf("a second hold started %d and stopped %d", starts, stops)
	}
}

func TestAFailureToHoldIsNotFatal(t *testing.T) {
	h := &Holder{start: func(string) (func(), error) { return nil, errors.New("no caffeinate") }}
	release := h.Hold("group")
	if !h.Held() {
		t.Fatal("a hold that could not keep the computer awake is not counted")
	}
	release()
}

// On this platform, holding and releasing works and leaves nothing behind.
func TestThePlatformHolds(t *testing.T) {
	h := &Holder{}
	h.Hold("testing")()
}

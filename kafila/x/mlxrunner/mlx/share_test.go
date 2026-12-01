package mlx

import "testing"

// The ceiling is the share and whatever is parked on top of it, moved as
// cache is parked and restored; without a share MLX's own limit stands.
func TestTheCeilingFollowsWhatIsParked(t *testing.T) {
	var limits []int64
	restore := setMemoryLimit
	setMemoryLimit = func(limit int64) error { limits = append(limits, limit); return nil }
	t.Cleanup(func() {
		setMemoryLimit = restore
		share.within, share.spilled = 0, 0
	})

	Spilled(1 << 30)
	if len(limits) != 0 {
		t.Fatalf("set a limit %v with no share kept to", limits)
	}
	if within, spilled := Within(); within != 0 || spilled != 0 {
		t.Fatalf("within = %d, %d with no share", within, spilled)
	}
	Spilled(-1 << 30)

	if err := KeepWithin(0); err != nil || len(limits) != 0 {
		t.Fatalf("a zero share set %v (%v)", limits, err)
	}
	if err := KeepWithin(10 << 30); err != nil {
		t.Fatal(err)
	}
	Spilled(2 << 30)
	Spilled(3 << 30)
	Spilled(-2 << 30)
	Spilled(-8 << 30) // more given back than parked: never below the share
	want := []int64{10 << 30, 12 << 30, 15 << 30, 13 << 30, 10 << 30}
	if len(limits) != len(want) {
		t.Fatalf("limits = %v, want %v", limits, want)
	}
	for i := range want {
		if limits[i] != want[i] {
			t.Fatalf("limits = %v, want %v", limits, want)
		}
	}
	if within, spilled := Within(); within != 10<<30 || spilled != 0 {
		t.Fatalf("within = %d, %d", within, spilled)
	}
}

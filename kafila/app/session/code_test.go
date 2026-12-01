package session

import (
	"errors"
	"testing"
)

func TestNormalizeCode(t *testing.T) {
	tests := []struct {
		in     string
		want   string
		wantAt int // -1 for a length error; unset (0) with want set means success
		// wantCell is the bad character's box, among the code's own
		// characters; -1 with wantAt.
		wantCell int
	}{
		{in: "ab3k7xq2", want: "ab3k7xq2"},
		{in: "AB3K 7XQ2", want: "ab3k7xq2"},
		{in: "ab3k-7xq2", want: "ab3k7xq2"},
		{in: " ab3k 7xq2 ", want: "ab3k7xq2"},
		{in: "ab3k7xq", wantAt: -1, wantCell: -1},
		{in: "ab3k7xq22", wantAt: -1, wantCell: -1},
		{in: "", wantAt: -1, wantCell: -1},
		// 0, 1, 8 and 9 are not in the alphabet; they are not corrected.
		{in: "ab3k0xq2", wantAt: 4, wantCell: 4},
		{in: "ab1k7xq2", wantAt: 2, wantCell: 2},
		{in: "ab3k 7xq9", wantAt: 8, wantCell: 7},
		{in: "AB3K-7X1Q", wantAt: 7, wantCell: 6},
		{in: "ab3k_7xq2", wantAt: 4, wantCell: 4},
	}
	for _, tt := range tests {
		t.Run(tt.in, func(t *testing.T) {
			got, err := NormalizeCode(tt.in)
			if tt.want != "" {
				if err != nil || got != tt.want {
					t.Fatalf("NormalizeCode(%q) = %q, %v; want %q", tt.in, got, err, tt.want)
				}
				return
			}
			var invalid *InvalidCodeError
			if !errors.As(err, &invalid) {
				t.Fatalf("NormalizeCode(%q) = %q, %v; want an InvalidCodeError", tt.in, got, err)
			}
			if invalid.Cell != tt.wantCell {
				t.Errorf("NormalizeCode(%q) cell = %d, want %d", tt.in, invalid.Cell, tt.wantCell)
			}
			if invalid.At != tt.wantAt {
				t.Errorf("error at %d, want %d (%v)", invalid.At, tt.wantAt, err)
			}
		})
	}
}

func TestFormatCode(t *testing.T) {
	if got := FormatCode("ab3k7xq2"); got != "ab3k 7xq2" {
		t.Errorf("FormatCode = %q", got)
	}
	if got := FormatCode("short"); got != "short" {
		t.Errorf("FormatCode of a non-code = %q", got)
	}
}

// Package session runs the Kafila sessions this machine hosts or joins.
package session

import (
	"fmt"
	"strings"
)

// A session code is how a host's session is found at the rendezvous: 8
// characters of lowercase base32, 40 random bits (github.com/kafila-research/
// protocol, rendezvous.newCode). It is a bearer token: anyone holding it can
// join.
const codeLength = 8

// InvalidCodeError says why text is not a session code, and where.
type InvalidCodeError struct {
	Code string
	// At is the position of the first character that cannot be in a code,
	// or -1 when every character could but there are too few or too many.
	At int

	// Cell is the same character counted among the code's own characters,
	// leaving out the spaces and dashes a code is shown with: which box it
	// is in, where a code is typed one character to a box. -1 with At.
	Cell int

	Reason string
}

func (e *InvalidCodeError) Error() string {
	if e.At >= 0 {
		return fmt.Sprintf("%q is not a session code: %s at position %d", e.Code, e.Reason, e.At+1)
	}
	return fmt.Sprintf("%q is not a session code: %s", e.Code, e.Reason)
}

// NormalizeCode turns a code as a person typed or read it into the form the
// rendezvous knows: lowercase, without the spaces and dashes codes are shown
// with. It does not correct lookalike characters (0 for o, 1 for l): a code
// is a bearer token, and guessing at one could join the wrong session.
func NormalizeCode(text string) (string, error) {
	var b strings.Builder
	cell := 0
	for i, r := range text {
		switch {
		case r == ' ' || r == '-' || r == '\t':
			continue
		case r >= 'A' && r <= 'Z':
			r += 'a' - 'A'
		}
		if !(r >= 'a' && r <= 'z') && !(r >= '2' && r <= '7') {
			return "", &InvalidCodeError{Code: text, At: i, Cell: cell, Reason: fmt.Sprintf("%q cannot appear in a code", r)}
		}
		b.WriteRune(r)
		cell++
	}
	code := b.String()
	if len(code) != codeLength {
		return "", &InvalidCodeError{Code: text, At: -1, Cell: -1, Reason: fmt.Sprintf("a code has %d characters, not %d", codeLength, len(code))}
	}
	return code, nil
}

// FormatCode shows a normalized code as two groups of four, the way it is
// read aloud: "ab3k 9xq2".
func FormatCode(code string) string {
	if len(code) != codeLength {
		return code
	}
	return code[:4] + " " + code[4:]
}

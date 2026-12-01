package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/x/cluster/session"
	"github.com/ollama/ollama/x/cluster/wire"
)

// Prompt chunks travel compressed only on a ring where every member said it
// reads the encoding, and not at all when asked to send them exactly.
func TestPromptChunksAreCompressedOnlyWhereEveryMemberReadsIt(t *testing.T) {
	reads := session.Capability{Wire: wire.Encodings()}
	plan := func(caps ...session.Capability) session.Plan {
		var p session.Plan
		for _, c := range caps {
			p.Members = append(p.Members, session.Member{Capability: c})
		}
		return p
	}

	if got := compressionFor(plan(reads, reads, reads)); got != wire.EncodingQ8 {
		t.Errorf("every member reads it: %q", got)
	}
	if got := compressionFor(plan(reads, session.Capability{}, reads)); got != "" {
		t.Errorf("one member from before encodings: %q", got)
	}
	t.Setenv("KAFILA_RING_COMPRESS", "off")
	if got := compressionFor(plan(reads, reads)); got != "" {
		t.Errorf("asked to send exactly: %q", got)
	}
}

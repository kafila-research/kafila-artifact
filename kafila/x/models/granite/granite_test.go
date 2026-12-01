package granite

import (
	"encoding/json"
	"testing"
)

// The dense Granite 4.0 checkpoints ship under the hybrid class. The ones that
// use Mamba layers or experts must be refused, not loaded as if they were
// attention: they would run and answer, wrongly.
func TestOnlyTheAllAttentionFormIsAccepted(t *testing.T) {
	for _, tc := range []struct {
		name   string
		config string
		ok     bool
	}{
		{"dense 350m", `{"layer_types":["attention","attention"],"num_local_experts":0}`, true},
		{"no layer types", `{"num_local_experts":0}`, true},
		{"hybrid", `{"layer_types":["mamba","attention"],"num_local_experts":0}`, false},
		{"experts", `{"layer_types":["attention"],"num_local_experts":32}`, false},
	} {
		var g scalars
		if err := json.Unmarshal([]byte(tc.config), &g); err != nil {
			t.Fatal(err)
		}
		if err := g.supported(); (err == nil) != tc.ok {
			t.Errorf("%s: supported() = %v, want ok=%v", tc.name, err, tc.ok)
		}
	}
}

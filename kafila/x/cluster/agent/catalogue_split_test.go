package agent

import (
	"testing"

	"github.com/ollama/ollama/x/cluster/catalogue"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
)

// Everything the catalogue offers a group is a model it can run across its
// machines, so every entry must be one a ring can divide. Llama 3.3 70B was
// listed for a while with no way to split it: a group that chose it could plan
// it and then not load it.
func TestEveryCatalogueModelCanBeSplit(t *testing.T) {
	for _, m := range catalogue.All() {
		if !base.Splittable(m.Architecture) {
			t.Errorf("%s (%s) is in the catalogue, but its model cannot be split across a ring", m.Name, m.Architecture)
		}
	}
}

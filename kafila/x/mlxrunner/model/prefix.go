package model

import "github.com/ollama/ollama/x/mlxrunner/mlx"

// ResolvePrefix is the prefix a checkpoint names its text model under: the
// first of prefixes for which any of marks is present. Families pass their
// own candidates (such as "" and "language_model.") and the names of parts of
// the text model (the embedding, the final norm, the first block). Every mark
// is tried because a shard of a split model holds only some of them: the
// embedding on the head, the final norm on the tail, and blocks renumbered
// from zero everywhere. Deciding by the embedding alone left a tail unable to
// find its final norm.
func ResolvePrefix(tensors map[string]*mlx.Array, prefixes, marks []string) (string, bool) {
	for _, prefix := range prefixes {
		for _, mark := range marks {
			if tensors[prefix+mark] != nil {
				return prefix, true
			}
		}
	}
	return "", false
}

// Command describe prints catalogue entries for Hugging Face repositories,
// read from their config and safetensors headers without fetching any weights
// (catalogue.Fetch). It is how a model joins the catalogue: its output is the
// entry, to which a person adds the name, title, blurb, licence and chat
// template, and anything the checkpoint leaves to its architecture's defaults.
//
//	go run ./x/cluster/catalogue/cmd/describe mlx-community/Qwen3-8B-bf16 ...
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"

	"github.com/ollama/ollama/x/cluster/catalogue"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: describe <repo> ...")
		os.Exit(2)
	}
	var out []catalogue.Model
	failed := false
	for _, repo := range os.Args[1:] {
		m, err := catalogue.Fetch(context.Background(), repo)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			failed = true
			continue
		}
		out = append(out, m)
	}
	b, err := json.MarshalIndent(out, "", " ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println(string(b))
	if failed {
		os.Exit(1)
	}
}

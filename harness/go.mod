module github.com/kafila-research/kafila-artifact/harness

go 1.26.10

replace github.com/ollama/ollama => ../kafila

require (
	github.com/kafila-research/protocol v0.7.2
	github.com/ollama/ollama v0.0.0-00010101000000-000000000000
)

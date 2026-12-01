module github.com/kafila-research/emulation

go 1.26.6

replace github.com/ollama/ollama => ../kafila-qwen3

require (
	github.com/kafila-research/protocol v0.6.1
	github.com/ollama/ollama v0.0.0-00010101000000-000000000000
	tailscale.com v1.102.3
)

require (
	github.com/quic-go/quic-go v0.61.0 // indirect
	golang.org/x/crypto v0.54.0 // indirect
	golang.org/x/net v0.56.0 // indirect
	golang.org/x/sys v0.47.0 // indirect
)

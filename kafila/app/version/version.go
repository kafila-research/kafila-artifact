//go:build windows || darwin || linux

// Package version carries what a build stamps into the app.
package version

// Version is the app's version, set at build time with
// -X github.com/ollama/ollama/app/version.Version=<version>.
var Version = "0.0.0"

// Rendezvous is where sessions meet unless the user chooses another
// rendezvous in Settings, set at build time with
// -X github.com/ollama/ollama/app/version.Rendezvous=<host:port>.
var Rendezvous = "34.129.114.53:19400"

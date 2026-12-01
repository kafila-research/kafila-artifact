package mlxrunner

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/x/cluster/control"
	"github.com/ollama/ollama/x/cluster/session"
)

func TestDiagnose(t *testing.T) {
	ok := machineFacts{goos: "darwin", goarch: "arm64", macOS: 15, gpu: true, workingSet: 12 << 30, device: "Apple M3 Pro"}
	nvidia := machineFacts{goos: "linux", goarch: "amd64", gpu: true, workingSet: 22 << 30, nvidia: true, device: "NVIDIA L40S"}
	for _, tt := range []struct {
		name    string
		facts   machineFacts
		problem control.Problem
		says    string
	}{
		{"an Apple silicon Mac", ok, "", ""},
		{"an NVIDIA card", nvidia, "", ""},
		{"an Intel Mac", with(ok, func(f *machineFacts) { f.goarch = "amd64" }), control.ProblemIntelMac, "Apple silicon"},
		{"an old macOS", with(ok, func(f *machineFacts) { f.macOS = 13 }), control.ProblemOldMacOS, "macOS 14"},
		{"a Mac whose runtime did not load", with(ok, func(f *machineFacts) { f.loadErr = errors.New("no libmlxc") }), control.ProblemRuntime, "Reinstalling"},
		{
			"a PC that computes on its processor alone",
			machineFacts{goos: "windows", goarch: "amd64", loadErr: errors.New("nvcuda.dll not found")},
			control.ProblemNoGPU, "NVIDIA graphics card",
		},
		{
			"a PC with AMD graphics",
			machineFacts{goos: "linux", goarch: "amd64", loadErr: errors.New("libcuda.so.1: cannot open")},
			control.ProblemNoGPU, "has neither",
		},
		{
			"an NVIDIA card whose driver does not work with the runtime",
			with(nvidia, func(f *machineFacts) { f.gpu, f.loadErr = false, errors.New("CUDA driver version is insufficient") }),
			control.ProblemGPUFailed, "Updating the NVIDIA driver",
		},
		{
			"a card too old to compute",
			with(nvidia, func(f *machineFacts) { f.device, f.smokeErr = "NVIDIA GeForce GTX 750", errors.New("no kernel image") }),
			control.ProblemGPUFailed, "GTX 750",
		},
		{"too little graphics memory", with(nvidia, func(f *machineFacts) { f.workingSet = 1 << 30 }), control.ProblemLowMemory, "at least 2 GB"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			problem, reason := diagnose(tt.facts)
			if problem != tt.problem || !strings.Contains(reason, tt.says) {
				t.Fatalf("diagnosed %q: %q, want %q saying %q", problem, reason, tt.problem, tt.says)
			}
		})
	}
}

// What is said before the GPU is looked at is only about the platform: a
// supported Mac whose GPU is not known yet is not a Mac without one.
func TestDiagnosePlatformSaysNothingOfTheGPU(t *testing.T) {
	for _, tt := range []struct {
		goos, goarch string
		macOS        int
		problem      control.Problem
	}{
		{"darwin", "arm64", 15, ""},
		{"darwin", "arm64", 0, ""},
		{"linux", "amd64", 0, ""},
		{"windows", "amd64", 0, ""},
		{"darwin", "amd64", 15, control.ProblemIntelMac},
		{"darwin", "arm64", 13, control.ProblemOldMacOS},
	} {
		if got, _ := diagnosePlatform(tt.goos, tt.goarch, tt.macOS); got != tt.problem {
			t.Errorf("%s/%s macOS %d: %q, want %q", tt.goos, tt.goarch, tt.macOS, got, tt.problem)
		}
	}
}

func with(f machineFacts, change func(*machineFacts)) machineFacts {
	change(&f)
	return f
}

// A host judges a machine that joins from what it said of itself, and turns
// away one that cannot hold a part, saying why, rather than planning around
// it and failing when it cannot load.
func TestTheHostTurnsAwayAMachineThatCannotHoldAPart(t *testing.T) {
	srv := testRendezvous(t)
	hostCap := machineCap("host", 32)
	rv := hostWith(t, srv, hostCap)
	parent := &recorder{}
	ctl := newSessionControl(parent, control.RoleHost)
	l := &lobby{rv: rv, cap: hostCap, ctl: ctl, concurrency: defaultConcurrency}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _, _, _ = l.run(ctx) }()

	cpuOnly := session.Capability{Name: "old-laptop", WorkingSet: 16 << 30}
	m := joinWith(t, srv, rv.Session().Code, cpuOnly)
	_, err := session.AwaitOfferContext(context.Background(), m)
	if !errors.Is(err, session.ErrRefused) || !strings.Contains(err.Error(), "NVIDIA") {
		t.Fatalf("a machine without a GPU got %v, want to be turned away with the reason", err)
	}
	eventually(t, "the refusal to be told", func() bool { return len(parent.events(control.EventRefused)) == 1 })
	time.Sleep(50 * time.Millisecond)
	if n := len(ctl.current().Members); n != 1 {
		t.Fatalf("the lobby shows %d members, want the host alone", n)
	}
}

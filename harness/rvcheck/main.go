// Command rvcheck reports whether a rendezvous is usable from this machine.
//
//	rvcheck <host:port>
//
// Listening is not the same as reachable, and reachable on TCP is not the same
// as reachable at all. The control connection is TCP, but what decides whether
// two members get a direct path is a UDP probe against two ports -- the second
// is how an address-dependent mapping is told from an endpoint-independent one.
// Miss it and nothing fails loudly: sessions still form, the probe reports less
// than it knows, and edges relay with no reason given. That is a quiet way to
// collect wrong numbers.
//
// So this runs the probe the session itself runs, rather than approximating it
// with a datagram of the right shape. What it prints is what a member joining
// from here would learn about itself.
package main

import (
	"fmt"
	"net"
	"os"
	"time"

	"github.com/kafila-research/protocol/reach"
)

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: rvcheck <host:port>")
		os.Exit(2)
	}
	addr := os.Args[1]

	fmt.Printf("\nrendezvous at %s\n\n", addr)

	// TCP first: it carries the session, so without it nothing else matters and
	// reporting the rest would only bury the finding.
	conn, err := net.DialTimeout("tcp", addr, 8*time.Second)
	if err != nil {
		fmt.Printf("  FAIL  tcp — %v\n", err)
		fmt.Println("\n  nothing will form. Check the service is running and the port is open:")
		fmt.Println("    ssh <host> 'systemctl status kafila-rendezvous'")
		os.Exit(1)
	}
	conn.Close()
	fmt.Println("  ok    tcp — a session can be opened and relayed")

	pc, err := net.ListenPacket("udp", ":0")
	if err != nil {
		fmt.Printf("  FAIL  no local udp socket: %v\n", err)
		os.Exit(1)
	}
	defer pc.Close()

	b, err := reach.ProbeVia(pc, addr, 5*time.Second)
	if err != nil {
		fmt.Printf("  FAIL  udp — the probe did not complete: %v\n", err)
		os.Exit(1)
	}

	switch {
	case b.UDPBlocked:
		// Either end can cause this and the message must not assume which.
		fmt.Println("  FAIL  udp — nothing came back from either port")
		fmt.Println()
		fmt.Println("  Either the rendezvous ports are closed, or UDP is blocked leaving")
		fmt.Println("  this network. Every edge from here would be relayed, and the")
		fmt.Println("  measurement would record that as a property of the peers.")
		os.Exit(1)
	case b.Mapping == reach.MappingUnknown:
		// The primary answered or there would be no behaviour at all, so the
		// one that did not is the second -- which is exactly the port that is
		// easy to leave closed.
		fmt.Println("  FAIL  udp — one port answered and the other did not")
		fmt.Println()
		fmt.Println("  Mapping cannot be determined from one port, so every member would")
		fmt.Println("  classify as unknown and take the pessimistic path. Open the port")
		fmt.Println("  one above the rendezvous port.")
		os.Exit(1)
	}

	fmt.Println("  ok    udp — both ports answered, so reachability can be classified")
	fmt.Printf("\n  this machine looks like: %s (mapping %s, filtering %s)\n",
		b.Classify(), b.Mapping, b.Filtering)
	if b.Reflexive != "" {
		fmt.Printf("  seen from outside at:   %s\n", b.Reflexive)
	}
	fmt.Printf("\nready: point sessions at %s\n\n", addr)
}

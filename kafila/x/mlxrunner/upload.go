package mlxrunner

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"net"
	"strings"
	"time"
)

// How fast this machine can send, measured once as it opens its data plane.
//
// A prompt crosses the ring as each machine uploads its blocks' output to the
// next, so a prompt goes no faster than the slowest of those uploads, and home
// connections upload a fraction of what they download: in the first alpha a
// host on a phone hotspot sent at about 4 Mbit/s and received at 44. The
// planner puts the slowest uploader where its upload matters least, at the
// tail, whose only upload is the last position back to the head
// (session.orientRing).
//
// It is measured against the rendezvous's probe port, which answers every
// probe with a small reply, so nothing new is asked of the rendezvous: a train
// of probes padded to near a full datagram leaves as fast as the uplink takes
// them, and the replies come back spaced as the probes arrived. The spacing
// between the first and last reply heard, over the bytes sent between them, is
// the upload rate, by the same packet-train dispersion capacity estimators
// use. Cellular uplinks schedule in bursts, so this is a rough figure; what it
// is used for is telling the slowest machine from the rest.

const (
	uploadProbes   = 48
	uploadProbeLen = 1200
	uploadWait     = 2 * time.Second
)

// measureUpload returns the upload rate in bytes a second, or zero where too
// few replies came back to say. A train is sometimes lost whole, on networks
// that drop bursts, so a silent one is tried once more.
func measureUpload(pc net.PacketConn, rvAddr string) float64 {
	to, err := net.ResolveUDPAddr("udp", rvAddr)
	if err != nil {
		return 0
	}
	for range 2 {
		if rate := uploadTrain(pc, to); rate > 0 {
			return rate
		}
	}
	return 0
}

// uploadTrain sends one train of probes and measures the spacing of the
// replies.
func uploadTrain(pc net.PacketConn, to net.Addr) float64 {
	nonce := fmt.Sprintf("%x", time.Now().UnixNano())
	probe := func(i int) []byte {
		head := fmt.Sprintf(`{"token":"upload-%s-%d","alt":false,"pad":"`, nonce, i)
		return []byte(head + strings.Repeat("x", max(0, uploadProbeLen-len(head)-2)) + `"}`)
	}

	heard := make(map[int]time.Time, uploadProbes)
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = pc.SetReadDeadline(time.Now().Add(uploadWait))
		defer pc.SetReadDeadline(time.Time{})
		buf := make([]byte, 2048)
		for len(heard) < uploadProbes {
			n, _, err := pc.ReadFrom(buf)
			if err != nil {
				return
			}
			at := time.Now()
			var r struct {
				Token string `json:"token"`
			}
			if json.Unmarshal(buf[:n], &r) != nil {
				continue
			}
			var i int
			if _, err := fmt.Sscanf(strings.TrimPrefix(r.Token, "upload-"+nonce+"-"), "%d", &i); err == nil &&
				strings.HasPrefix(r.Token, "upload-"+nonce+"-") {
				heard[i] = at
			}
		}
	}()
	for i := range uploadProbes {
		if _, err := pc.WriteTo(probe(i), to); err != nil {
			break
		}
	}
	<-done

	rate := uploadRate(heard, uploadProbeLen)
	if rate > 0 {
		slog.Info("upload measured", "kbps", math.Round(rate/1000), "replies", len(heard), "of", uploadProbes)
	} else {
		slog.Info("upload not measured: too few replies", "replies", len(heard), "of", uploadProbes)
	}
	return rate
}

// uploadRate is bytes a second from when each probe's reply was heard: the
// probes sent between the first and last heard, over the time between them.
func uploadRate(heard map[int]time.Time, size int) float64 {
	if len(heard) < uploadProbes/2 {
		return 0
	}
	first, last := -1, -1
	for i := range heard {
		if first < 0 || i < first {
			first = i
		}
		if i > last {
			last = i
		}
	}
	span := heard[last].Sub(heard[first])
	if last <= first || span <= 0 {
		return 0
	}
	// A loopback or LAN train arrives faster than the clock can tell apart;
	// that machine's upload is not what will limit anything.
	if span < time.Millisecond {
		span = time.Millisecond
	}
	return float64((last-first)*size) / span.Seconds()
}

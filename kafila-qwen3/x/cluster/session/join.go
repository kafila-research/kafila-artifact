package session

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"
)

// Join registers this machine with a session and waits for its assignment.
//
// The host address may be given bare ("192.168.1.24:9400"); the scheme is added
// here so a member can be pointed at a session the way it was read off a screen.
func Join(ctx context.Context, host string, cap Capability) (Plan, Assignment, error) {
	base := host
	if !strings.HasPrefix(base, "http://") && !strings.HasPrefix(base, "https://") {
		base = "http://" + base
	}

	id, err := register(ctx, base, cap)
	if err != nil {
		return Plan{}, Assignment{}, err
	}
	slog.Info("joined session", "member", id, "host", host)

	plan, err := awaitPlan(ctx, base)
	if err != nil {
		return Plan{}, Assignment{}, err
	}

	assignment, ok := plan.For(id)
	if !ok {
		return Plan{}, Assignment{}, fmt.Errorf("session: the plan has no assignment for member %d", id)
	}

	slog.Info("assignment received", "blocks", assignment.Blocks,
		"head", assignment.Head, "tail", assignment.Tail,
		"listen", assignment.Listen, "next", assignment.Next)
	return plan, assignment, nil
}

func register(ctx context.Context, base string, cap Capability) (int, error) {
	body, err := json.Marshal(cap)
	if err != nil {
		return 0, err
	}

	// The host may not be up yet — two people starting two terminals is not a
	// synchronised event — so a refused connection is retried rather than
	// treated as a failure.
	deadline := time.Now().Add(2 * time.Minute)
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost,
			base+"/v1/session/join", bytes.NewReader(body))
		if err != nil {
			return 0, err
		}
		req.Header.Set("Content-Type", "application/json")

		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				var out struct {
					MemberID int `json:"member_id"`
				}
				if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
					return 0, err
				}
				return out.MemberID, nil
			}
			msg, _ := io.ReadAll(resp.Body)
			// A full or already-started session will not become joinable by
			// waiting, so it is reported immediately.
			if resp.StatusCode == http.StatusConflict {
				return 0, fmt.Errorf("session: %s", strings.TrimSpace(string(msg)))
			}
			return 0, fmt.Errorf("session: join refused (%s): %s",
				resp.Status, strings.TrimSpace(string(msg)))
		}

		if time.Now().After(deadline) {
			return 0, fmt.Errorf("session: could not reach the host at %s: %w", base, err)
		}
		slog.Info("waiting for the session host", "host", base)
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-time.After(2 * time.Second):
		}
	}
}

func awaitPlan(ctx context.Context, base string) (Plan, error) {
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/session/plan", nil)
		if err != nil {
			return Plan{}, err
		}

		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return Plan{}, fmt.Errorf("session: lost the host while waiting for a plan: %w", err)
		}

		if resp.StatusCode == http.StatusOK {
			var plan Plan
			err := json.NewDecoder(resp.Body).Decode(&plan)
			resp.Body.Close()
			return plan, err
		}
		resp.Body.Close()

		// 204 means the session is still filling up, which is the normal state
		// while somebody else is still typing their command.
		select {
		case <-ctx.Done():
			return Plan{}, ctx.Err()
		case <-time.After(time.Second):
		}
	}
}

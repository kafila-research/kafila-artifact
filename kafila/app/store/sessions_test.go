//go:build windows || darwin || linux

package store

import (
	"errors"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/app/types/not"
)

func testStore(t *testing.T) *Store {
	t.Helper()
	s := &Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	t.Cleanup(func() { s.Close() })
	return s
}

func intp(v int) *int { return &v }

func TestSessionsAreKeptNewestFirst(t *testing.T) {
	s := testStore(t)
	first, err := s.CreateSession(Session{Role: "host", Name: "Family group", State: "open", Code: "ab3k7xq2"})
	if err != nil {
		t.Fatal(err)
	}
	second, err := s.CreateSession(Session{Role: "member", State: "joining", Code: "zz3k7xq2", CreatedAt: first.CreatedAt.Add(time.Second)})
	if err != nil {
		t.Fatal(err)
	}
	if first.ID == "" || first.ID == second.ID {
		t.Fatalf("ids %q and %q", first.ID, second.ID)
	}

	all, err := s.Sessions()
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 2 || all[0].ID != second.ID || all[1].Name != "Family group" {
		t.Fatalf("sessions = %+v", all)
	}

	got, err := s.Session(first.ID)
	if err != nil || got.Code != "ab3k7xq2" || got.Members == nil {
		t.Fatalf("session = %+v, %v", got, err)
	}
	if _, err := s.Session("nope"); !errors.Is(err, not.Found) {
		t.Fatalf("a missing session is %v, want not found", err)
	}
}

func TestUpdateSession(t *testing.T) {
	s := testStore(t)
	sess, _ := s.CreateSession(Session{Role: "host", State: "probing"})
	now := time.Now()
	updated, err := s.UpdateSession(sess.ID, func(x *Session) {
		x.State, x.Model, x.ServingAt, x.Snapshot = "serving", "qwen3-8b", &now, `{"seq":9}`
	})
	if err != nil {
		t.Fatal(err)
	}
	got, _ := s.Session(sess.ID)
	if got.State != "serving" || got.Model != "qwen3-8b" || got.ServingAt == nil || got.Snapshot != `{"seq":9}` || updated.State != "serving" {
		t.Fatalf("after update: %+v", got)
	}
	if _, err := s.UpdateSession("nope", func(*Session) {}); !errors.Is(err, not.Found) {
		t.Fatalf("updating a missing session is %v", err)
	}
}

// Who is in a session is kept as it changes: a machine that goes is kept,
// as having left, and one that comes back is back.
func TestSessionMembersComeAndGo(t *testing.T) {
	s := testStore(t)
	sess, _ := s.CreateSession(Session{Role: "host", State: "open"})
	host := SessionMember{PeerID: "h", Name: "MacBook Pro", Device: "Apple M3 Pro", Backend: "metal", WorkingSetBytes: 14 << 30, Self: true}
	sana := SessionMember{PeerID: "s", Name: "ThinkPad", Device: "NVIDIA RTX 4070", Backend: "cuda", WorkingSetBytes: 8 << 30}

	if err := s.SetSessionMembers(sess.ID, []SessionMember{host, sana}); err != nil {
		t.Fatal(err)
	}
	host.BlocksStart, host.BlocksEnd, host.Head = intp(0), intp(20), true
	if err := s.SetSessionMembers(sess.ID, []SessionMember{host}); err != nil {
		t.Fatal(err)
	}
	got, _ := s.Session(sess.ID)
	if len(got.Members) != 2 {
		t.Fatalf("members = %+v", got.Members)
	}
	byPeer := map[string]SessionMember{}
	for _, m := range got.Members {
		byPeer[m.PeerID] = m
	}
	if h := byPeer["h"]; h.LeftAt != nil || !h.Head || h.BlocksEnd == nil || *h.BlocksEnd != 20 || !h.Self {
		t.Errorf("host = %+v", h)
	}
	if byPeer["s"].LeftAt == nil {
		t.Error("the machine that went is not marked as having left")
	}

	if err := s.SetSessionMembers(sess.ID, []SessionMember{host, sana}); err != nil {
		t.Fatal(err)
	}
	got, _ = s.Session(sess.ID)
	for _, m := range got.Members {
		if m.LeftAt != nil {
			t.Errorf("%s is still marked as having left after coming back", m.Name)
		}
	}
}

// Deleting a session deletes the chats held in it, and nothing else.
func TestDeletingASessionDeletesItsChats(t *testing.T) {
	s := testStore(t)
	sess, _ := s.CreateSession(Session{Role: "host", State: "ended"})
	if err := s.SetSessionMembers(sess.ID, []SessionMember{{PeerID: "h"}}); err != nil {
		t.Fatal(err)
	}
	inSession := Chat{
		ID: "c1", Title: "Lease questions", CreatedAt: time.Now(), SessionID: sess.ID,
		Messages: []Message{NewMessage("user", "Can he raise the rent?", nil)},
	}
	local := Chat{ID: "c2", Title: "Local", CreatedAt: time.Now(), Messages: []Message{NewMessage("user", "hi", nil)}}
	for _, c := range []Chat{inSession, local} {
		if err := s.SetChat(c); err != nil {
			t.Fatal(err)
		}
	}
	got, _ := s.Chat("c1")
	if got.SessionID != sess.ID {
		t.Fatalf("the chat's session is %q", got.SessionID)
	}
	chats, _ := s.Chats()
	for _, c := range chats {
		if c.ID == "c1" && c.SessionID != sess.ID {
			t.Fatalf("listed chat's session is %q", c.SessionID)
		}
	}

	if err := s.DeleteSession(sess.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Chat("c1"); !errors.Is(err, not.Found) {
		t.Fatalf("the session's chat survived: %v", err)
	}
	if _, err := s.Chat("c2"); err != nil {
		t.Fatalf("a local chat went with the session: %v", err)
	}
	var messages, members int
	s.db.conn.QueryRow(`SELECT count(*) FROM messages WHERE chat_id = 'c1'`).Scan(&messages)
	s.db.conn.QueryRow(`SELECT count(*) FROM session_members WHERE session_id = ?`, sess.ID).Scan(&members)
	if messages != 0 || members != 0 {
		t.Fatalf("left behind %d messages and %d members", messages, members)
	}
	if err := s.DeleteSession(sess.ID); !errors.Is(err, not.Found) {
		t.Fatalf("deleting it again is %v", err)
	}
}

// The cascade holds on a database migrated from before sessions existed,
// where the chats table was altered rather than created with it.
func TestTheCascadeHoldsAfterMigrating(t *testing.T) {
	dir := t.TempDir()
	db := loadV2Schema(t, filepath.Join(dir, "old.db"))
	if err := db.migrate(); err != nil {
		t.Fatal(err)
	}
	s := &Store{db: db}
	defer s.Close()

	sess, err := s.CreateSession(Session{Role: "member", State: "ended"})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetChat(Chat{ID: "c", CreatedAt: time.Now(), SessionID: sess.ID}); err != nil {
		t.Fatal(err)
	}
	if err := s.DeleteSession(sess.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Chat("c"); !errors.Is(err, not.Found) {
		t.Fatalf("the chat outlived its session on a migrated database: %v", err)
	}
}

// At startup no session is still running, since its runner did not outlive
// the app: any that had not ended were interrupted.
func TestUnfinishedSessionsAreInterrupted(t *testing.T) {
	s := testStore(t)
	serving, _ := s.CreateSession(Session{Role: "host", State: "serving"})
	ended, _ := s.CreateSession(Session{Role: "member", State: "ended"})
	failed, _ := s.CreateSession(Session{Role: "member", State: "failed", ErrorCode: "host_gone"})

	n, err := s.InterruptUnfinished()
	if err != nil || n != 1 {
		t.Fatalf("interrupted %d, %v", n, err)
	}
	for id, want := range map[string]string{serving.ID: SessionInterrupted, ended.ID: "ended", failed.ID: "failed"} {
		got, _ := s.Session(id)
		if got.State != want {
			t.Errorf("session in %s is now %s", want, got.State)
		}
		if got.EndedAt == nil && want == SessionInterrupted {
			t.Error("an interrupted session has no end")
		}
	}
}

func TestSessionSettingsDefaults(t *testing.T) {
	s := testStore(t)
	got, err := s.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if got.Theme != "system" || got.ShareLevel != "balanced" || !got.KeepAwake || got.Rendezvous != "" {
		t.Fatalf("defaults = %+v", got)
	}
	got.Rendezvous, got.DeviceName, got.Theme, got.ShareLevel, got.KeepAwake = "rv.example:443", "Studio", "dark", "light", false
	if err := s.SetSettings(got); err != nil {
		t.Fatal(err)
	}
	again, _ := s.Settings()
	if again != got {
		t.Fatalf("stored %+v, read %+v", got, again)
	}

	if err := s.SetMachineProfile(`{"can_hold":true}`); err != nil {
		t.Fatal(err)
	}
	if p, _ := s.MachineProfile(); p != `{"can_hold":true}` {
		t.Fatalf("machine profile = %q", p)
	}
}

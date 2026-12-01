//go:build windows || darwin || linux

package store

import (
	"database/sql"
	"errors"
	"fmt"
	"time"

	"github.com/google/uuid"
	"github.com/ollama/ollama/app/types/not"
)

// Sessions this machine has hosted or joined, kept after they end with the
// chats held in them.

// Session is one session, as this machine took part in it.
type Session struct {
	ID string `json:"id"`

	// Role is host or member.
	Role string `json:"role"`

	// Name is what the host called the session.
	Name string `json:"name"`

	// State is the session's state as its runner last reported it, or
	// interrupted for one the app stopped hearing from without being told
	// it had ended.
	State string `json:"state"`

	Code        string `json:"code"`
	Model       string `json:"model"`
	Rendezvous  string `json:"rendezvous"`
	RVSessionID string `json:"rv_session_id"`
	PeerID      string `json:"peer_id"`

	// Snapshot is the runner's last report, as it sent it, so that an ended
	// session can be shown as it last was.
	Snapshot string `json:"snapshot,omitempty"`

	ErrorCode string `json:"error_code,omitempty"`
	Error     string `json:"error,omitempty"`

	CreatedAt time.Time  `json:"created_at"`
	ServingAt *time.Time `json:"serving_at,omitempty"`
	EndedAt   *time.Time `json:"ended_at,omitempty"`

	Members []SessionMember `json:"members"`
}

// SessionMember is one machine in a session.
type SessionMember struct {
	PeerID          string     `json:"peer_id"`
	Name            string     `json:"name"`
	Device          string     `json:"device"`
	Backend         string     `json:"backend"`
	WorkingSetBytes int64      `json:"working_set_bytes"`
	BlocksStart     *int       `json:"blocks_start,omitempty"`
	BlocksEnd       *int       `json:"blocks_end,omitempty"`
	Head            bool       `json:"head"`
	Self            bool       `json:"self"`
	JoinedAt        time.Time  `json:"joined_at"`
	LeftAt          *time.Time `json:"left_at,omitempty"`
}

// SessionInterrupted is the state of a session the app stopped hearing from
// without being told it had ended: the app quit or crashed while it ran.
const SessionInterrupted = "interrupted"

// finalStates are the states a session does not leave.
var finalStates = []any{"ended", "failed", SessionInterrupted}

// CreateSession records a new session, giving it an id if it has none, and
// returns it as stored.
func (s *Store) CreateSession(sess Session) (Session, error) {
	if err := s.ensureDB(); err != nil {
		return Session{}, err
	}
	if sess.ID == "" {
		id, err := uuid.NewV7()
		if err != nil {
			return Session{}, err
		}
		sess.ID = id.String()
	}
	if sess.CreatedAt.IsZero() {
		sess.CreatedAt = time.Now()
	}
	_, err := s.db.conn.Exec(`
		INSERT INTO sessions (id, role, name, state, code, model, rendezvous, rv_session_id, peer_id,
			snapshot, error_code, error, created_at, serving_at, ended_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		sess.ID, sess.Role, sess.Name, sess.State, sess.Code, sess.Model, sess.Rendezvous, sess.RVSessionID,
		sess.PeerID, sess.Snapshot, sess.ErrorCode, sess.Error, sess.CreatedAt, sess.ServingAt, sess.EndedAt)
	if err != nil {
		return Session{}, fmt.Errorf("create session: %w", err)
	}
	return sess, nil
}

// Session is one session with its members.
func (s *Store) Session(id string) (*Session, error) {
	if err := s.ensureDB(); err != nil {
		return nil, err
	}
	sess, err := scanSession(s.db.conn.QueryRow(sessionColumns+` WHERE id = ?`, id))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("%w: session %s", not.Found, id)
	}
	if err != nil {
		return nil, err
	}
	sess.Members, err = s.db.sessionMembers(id)
	if err != nil {
		return nil, err
	}
	return &sess, nil
}

// Sessions is every session, newest first, each with its members.
func (s *Store) Sessions() ([]Session, error) {
	if err := s.ensureDB(); err != nil {
		return nil, err
	}
	rows, err := s.db.conn.Query(sessionColumns + ` ORDER BY created_at DESC`)
	if err != nil {
		return nil, fmt.Errorf("list sessions: %w", err)
	}
	defer rows.Close()
	var out []Session
	for rows.Next() {
		sess, err := scanSession(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, sess)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("list sessions: %w", err)
	}
	for i := range out {
		if out[i].Members, err = s.db.sessionMembers(out[i].ID); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// UpdateSession changes a session's own fields, not its members, with fn,
// atomically.
func (s *Store) UpdateSession(id string, fn func(*Session)) (Session, error) {
	if err := s.ensureDB(); err != nil {
		return Session{}, err
	}
	tx, err := s.db.conn.Begin()
	if err != nil {
		return Session{}, err
	}
	defer tx.Rollback()

	sess, err := scanSession(tx.QueryRow(sessionColumns+` WHERE id = ?`, id))
	if errors.Is(err, sql.ErrNoRows) {
		return Session{}, fmt.Errorf("%w: session %s", not.Found, id)
	}
	if err != nil {
		return Session{}, err
	}
	fn(&sess)
	sess.ID = id
	_, err = tx.Exec(`
		UPDATE sessions SET role = ?, name = ?, state = ?, code = ?, model = ?, rendezvous = ?,
			rv_session_id = ?, peer_id = ?, snapshot = ?, error_code = ?, error = ?, serving_at = ?, ended_at = ?
		WHERE id = ?`,
		sess.Role, sess.Name, sess.State, sess.Code, sess.Model, sess.Rendezvous, sess.RVSessionID, sess.PeerID,
		sess.Snapshot, sess.ErrorCode, sess.Error, sess.ServingAt, sess.EndedAt, id)
	if err != nil {
		return Session{}, fmt.Errorf("update session: %w", err)
	}
	return sess, tx.Commit()
}

// SetSessionMembers records who is in a session now. A member no longer
// among them is kept, as having left; one that returns is back.
func (s *Store) SetSessionMembers(id string, members []SessionMember) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	tx, err := s.db.conn.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	now := time.Now()
	if _, err := tx.Exec(`UPDATE session_members SET left_at = ? WHERE session_id = ? AND left_at IS NULL`, now, id); err != nil {
		return fmt.Errorf("record departures: %w", err)
	}
	for _, m := range members {
		if m.JoinedAt.IsZero() {
			m.JoinedAt = now
		}
		_, err := tx.Exec(`
			INSERT INTO session_members (session_id, peer_id, name, device, backend, working_set_bytes,
				blocks_start, blocks_end, is_head, is_self, joined_at, left_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
			ON CONFLICT(session_id, peer_id) DO UPDATE SET
				name = excluded.name, device = excluded.device, backend = excluded.backend,
				working_set_bytes = excluded.working_set_bytes, blocks_start = excluded.blocks_start,
				blocks_end = excluded.blocks_end, is_head = excluded.is_head, is_self = excluded.is_self,
				left_at = NULL`,
			id, m.PeerID, m.Name, m.Device, m.Backend, m.WorkingSetBytes, m.BlocksStart, m.BlocksEnd,
			m.Head, m.Self, m.JoinedAt)
		if err != nil {
			return fmt.Errorf("record member %s: %w", m.PeerID, err)
		}
	}
	return tx.Commit()
}

// DeleteSession deletes a session with its members and every chat held in it.
func (s *Store) DeleteSession(id string) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	res, err := s.db.conn.Exec(`DELETE FROM sessions WHERE id = ?`, id)
	if err != nil {
		return fmt.Errorf("delete session: %w", err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return fmt.Errorf("%w: session %s", not.Found, id)
	}
	return nil
}

// InterruptUnfinished marks every session that has not ended as interrupted,
// and reports how many. At startup no session can still be running: its
// runner was the app's child, and did not outlive the app.
func (s *Store) InterruptUnfinished() (int, error) {
	if err := s.ensureDB(); err != nil {
		return 0, err
	}
	res, err := s.db.conn.Exec(`
		UPDATE sessions SET state = ?, ended_at = COALESCE(ended_at, ?)
		WHERE state NOT IN (?, ?, ?)`,
		append([]any{SessionInterrupted, time.Now()}, finalStates...)...)
	if err != nil {
		return 0, fmt.Errorf("interrupt unfinished sessions: %w", err)
	}
	n, _ := res.RowsAffected()
	return int(n), nil
}

// MachineProfile is what the app last found out about this machine, as it
// stored it.
func (s *Store) MachineProfile() (string, error) {
	if err := s.ensureDB(); err != nil {
		return "", err
	}
	var profile string
	err := s.db.conn.QueryRow(`SELECT machine_profile FROM settings`).Scan(&profile)
	return profile, err
}

// SetMachineProfile stores what the app found out about this machine.
func (s *Store) SetMachineProfile(profile string) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	_, err := s.db.conn.Exec(`UPDATE settings SET machine_profile = ?`, profile)
	return err
}

const sessionColumns = `
	SELECT id, role, name, state, code, model, rendezvous, rv_session_id, peer_id, snapshot,
		error_code, error, created_at, serving_at, ended_at
	FROM sessions`

type scanner interface {
	Scan(dest ...any) error
}

func scanSession(row scanner) (Session, error) {
	var sess Session
	var serving, ended sql.NullTime
	err := row.Scan(&sess.ID, &sess.Role, &sess.Name, &sess.State, &sess.Code, &sess.Model, &sess.Rendezvous,
		&sess.RVSessionID, &sess.PeerID, &sess.Snapshot, &sess.ErrorCode, &sess.Error, &sess.CreatedAt,
		&serving, &ended)
	if err != nil {
		return Session{}, err
	}
	if serving.Valid {
		sess.ServingAt = &serving.Time
	}
	if ended.Valid {
		sess.EndedAt = &ended.Time
	}
	sess.Members = []SessionMember{}
	return sess, nil
}

func (db *database) sessionMembers(id string) ([]SessionMember, error) {
	rows, err := db.conn.Query(`
		SELECT peer_id, name, device, backend, working_set_bytes, blocks_start, blocks_end,
			is_head, is_self, joined_at, left_at
		FROM session_members WHERE session_id = ?
		ORDER BY blocks_start IS NULL, blocks_start, joined_at`, id)
	if err != nil {
		return nil, fmt.Errorf("list session members: %w", err)
	}
	defer rows.Close()
	members := []SessionMember{}
	for rows.Next() {
		var m SessionMember
		var start, end sql.NullInt64
		var left sql.NullTime
		if err := rows.Scan(&m.PeerID, &m.Name, &m.Device, &m.Backend, &m.WorkingSetBytes, &start, &end,
			&m.Head, &m.Self, &m.JoinedAt, &left); err != nil {
			return nil, err
		}
		if start.Valid {
			v := int(start.Int64)
			m.BlocksStart = &v
		}
		if end.Valid {
			v := int(end.Int64)
			m.BlocksEnd = &v
		}
		if left.Valid {
			m.LeftAt = &left.Time
		}
		members = append(members, m)
	}
	return members, rows.Err()
}

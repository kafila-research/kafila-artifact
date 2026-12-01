//go:build windows || darwin || linux

package responses

import (
	"time"

	"github.com/ollama/ollama/app/models"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster/control"
)

type ChatInfo struct {
	ID          string    `json:"id"`
	Title       string    `json:"title"`
	UserExcerpt string    `json:"userExcerpt"`
	CreatedAt   time.Time `json:"createdAt" ts_type:"Date" ts_transform:"new Date(__VALUE__)"`
	UpdatedAt   time.Time `json:"updatedAt" ts_type:"Date" ts_transform:"new Date(__VALUE__)"`

	// SessionID is the group the chat was held in, or empty for a chat with
	// a model on this computer.
	SessionID string `json:"sessionId,omitempty"`
}

type ChatsResponse struct {
	ChatInfos []ChatInfo `json:"chatInfos"`
}

type ChatResponse struct {
	Chat store.Chat `json:"chat"`
}

type Model struct {
	Model      string     `json:"model"`
	Digest     string     `json:"digest,omitempty"`
	ModifiedAt *time.Time `json:"modified_at,omitempty"`
}

type ModelsResponse struct {
	Models []Model `json:"models"`
}

type InferenceCompute struct {
	Library string `json:"library"`
	Variant string `json:"variant"`
	Compute string `json:"compute"`
	Driver  string `json:"driver"`
	Name    string `json:"name"`
	VRAM    string `json:"vram"`
}

type InferenceComputeResponse struct {
	InferenceComputes    []InferenceCompute `json:"inferenceComputes"`
	DefaultContextLength int                `json:"defaultContextLength"`
}

type ModelCapabilitiesResponse struct {
	Capabilities []model.Capability `json:"capabilities"`
}

// ChatEvent is for regular chat messages and assistant interactions
type ChatEvent struct {
	EventName string `json:"eventName" ts_type:"\"chat\" | \"thinking\" | \"assistant_with_tools\" | \"tool_call\" | \"tool\" | \"tool_result\" | \"done\" | \"chat_created\""`

	// Chat/Assistant message fields
	Content           *string    `json:"content,omitempty"`
	Thinking          *string    `json:"thinking,omitempty"`
	ThinkingTimeStart *time.Time `json:"thinkingTimeStart,omitempty" ts_type:"Date | undefined" ts_transform:"__VALUE__ && new Date(__VALUE__)"`
	ThinkingTimeEnd   *time.Time `json:"thinkingTimeEnd,omitempty" ts_type:"Date | undefined" ts_transform:"__VALUE__ && new Date(__VALUE__)"`

	// Tool-related fields
	ToolCalls      []store.ToolCall `json:"toolCalls,omitempty"`
	ToolCall       *store.ToolCall  `json:"toolCall,omitempty"`
	ToolName       *string          `json:"toolName,omitempty"`
	ToolResult     *bool            `json:"toolResult,omitempty"`
	ToolResultData any              `json:"toolResultData,omitempty"`

	// Chat creation fields
	ChatID *string `json:"chatId,omitempty"`
}

// DownloadEvent is for model download progress
type DownloadEvent struct {
	EventName string `json:"eventName" ts_type:"\"download\""`
	Total     int64  `json:"total" ts_type:"number"`
	Completed int64  `json:"completed" ts_type:"number"`
	Done      bool   `json:"done" ts_type:"boolean"`
}

// ErrorEvent is for error messages
type ErrorEvent struct {
	EventName string `json:"eventName" ts_type:"\"error\""`
	Error     string `json:"error"`
	Code      string `json:"code,omitempty"`    // Optional error code for different error types
	Details   string `json:"details,omitempty"` // Optional additional details
}

type SettingsResponse struct {
	Settings store.Settings `json:"settings"`
}

type HealthResponse struct {
	Healthy bool `json:"healthy"`
}

type Attachment struct {
	Filename string `json:"filename"`
	Data     string `json:"data,omitempty"` // omitempty = optional, no data = existing file reference
}

type ChatRequest struct {
	// Model is the model a chat on this computer uses. A chat in a group
	// uses whatever the group runs, whatever this says.
	Model string `json:"model"`

	// SessionID starts a new chat in a group. It is read only when the chat
	// is created: a chat stays in the group it started in.
	SessionID string `json:"sessionId,omitempty"`

	Prompt      string       `json:"prompt"`
	Index       *int         `json:"index,omitempty"`
	Attachments []Attachment `json:"attachments,omitempty"`
	Think       any          `json:"think,omitempty"`
}

// Problem is a refusal the UI can act on: what went wrong, in words for the
// person, and a code saying which it was.
type Problem struct {
	Error string `json:"error"`
	Code  string `json:"code,omitempty"`

	// SessionID is the session a refusal is about, such as the one already
	// running when another is started.
	SessionID string `json:"sessionId,omitempty"`

	// Machine is what this computer can do, when that is why.
	Machine *control.Machine `json:"machine,omitempty"`

	// At is where the problem is, such as which of a code's characters
	// cannot be in one, counting from 0 and leaving out spaces and dashes.
	At *int `json:"at,omitempty"`
}

type MachineResponse struct {
	Machine control.Machine `json:"machine"`
	// DeviceName is what this computer is called in a group.
	DeviceName string `json:"deviceName"`
}

// SessionInfo is a session as the UI shows it: what the store kept of it,
// and, while it runs, its runner's latest snapshot and recent events.
type SessionInfo struct {
	Session  store.Session     `json:"session"`
	Live     bool              `json:"live"`
	Snapshot *control.Snapshot `json:"snapshot,omitempty"`
	Events   []control.Event   `json:"events,omitempty"`
}

type SessionsResponse struct {
	Sessions []SessionInfo `json:"sessions"`
}

type CreateSessionRequest struct {
	// Role is "host" to start a group or "member" to join one.
	Role string `json:"role"`
	// Name is what a host calls its group.
	Name string `json:"name,omitempty"`
	// Code is the group a member joins, as typed.
	Code string `json:"code,omitempty"`
}

type SessionActionRequest struct {
	// Op is load, wait, switch, suggest or end.
	Op    string `json:"op"`
	Model string `json:"model,omitempty"`
	// Context is the conversation length a load plans for, one of
	// control.ContextTiers; zero keeps the group's.
	Context int `json:"context,omitempty"`
}

type CatalogueResponse struct {
	Models []models.CatalogueModel `json:"models"`
}

type RendezvousCheckRequest struct {
	Address string `json:"address"`
}

type RendezvousCheckResponse struct {
	OK    bool   `json:"ok"`
	Error string `json:"error,omitempty"`
}

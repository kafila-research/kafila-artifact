//go:build windows || darwin || linux

package ui

import (
	"context"
	"regexp"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/x/cluster/control"
)

// A chat is named from its first prompt as soon as it starts, so the sidebar
// never shows a chat without a name, and then by the model that answered it,
// which can say in a few words what a long prompt is about.

const (
	// provisionalTitleRunes is about what fits on one line of the sidebar.
	provisionalTitleRunes = 48
	maxTitleRunes         = 60
	namingTimeout         = 90 * time.Second
)

const namingInstruction = "You name conversations. Reply with a short title for a conversation " +
	"that begins with the message below: at most six words, in the language of the message, " +
	"with no quotation marks and no full stop. Reply with the title and nothing else."

// provisionalTitle is a chat's name until its model names it: the first line
// of its first prompt, cut at a word if it is long.
func provisionalTitle(prompt string) string {
	line := ""
	for _, l := range strings.Split(prompt, "\n") {
		if l = strings.Join(strings.Fields(l), " "); l != "" {
			line = l
			break
		}
	}
	if utf8.RuneCountInString(line) <= provisionalTitleRunes {
		return line
	}
	runes := []rune(line)[:provisionalTitleRunes]
	cut := string(runes)
	if i := strings.LastIndexFunc(cut, unicode.IsSpace); i > provisionalTitleRunes/2 {
		cut = cut[:i]
	}
	return strings.TrimRightFunc(cut, func(r rune) bool {
		return unicode.IsSpace(r) || unicode.IsPunct(r)
	}) + "…"
}

var (
	thinkBlock  = regexp.MustCompile(`(?s)<think>.*?</think>`)
	titleLabel  = regexp.MustCompile(`(?i)^\s*(title|name)\s*:\s*`)
	wrapping    = "\"'“”‘’`*_#"
	trailingEnd = ".!。"
)

// cleanTitle is what a model said a chat is called, as a title: one line,
// without the quotes, labels or thinking a small model adds anyway.
func cleanTitle(said string) string {
	said = thinkBlock.ReplaceAllString(said, "")
	for _, l := range strings.Split(said, "\n") {
		l = titleLabel.ReplaceAllString(strings.TrimSpace(l), "")
		l = strings.Trim(l, wrapping+" ")
		l = strings.TrimRight(l, trailingEnd)
		l = strings.Join(strings.Fields(l), " ")
		if l == "" {
			continue
		}
		if utf8.RuneCountInString(l) > maxTitleRunes {
			l = strings.TrimSpace(string([]rune(l)[:maxTitleRunes])) + "…"
		}
		return l
	}
	return ""
}

// namesWithModel reports whether a chat is named by asking its model, or
// keeps its provisional title, the first line of its first prompt.
//
// A chat in a group of several computers keeps it. Asking costs a prompt's
// worth of time on every link of the group's ring, after every first reply,
// queued ahead of whatever the others ask next; in the first alpha that was
// two to three seconds a time on links already slowest at exactly that.
func (s *Server) namesWithModel(chat *store.Chat) bool {
	if chat.SessionID == "" || s.Sessions == nil {
		return true
	}
	snap, _, _ := s.Sessions.Snapshot(chat.SessionID)
	return namesWithModelIn(snap)
}

// namesWithModelIn is namesWithModel's rule for a group's snapshot: a group
// of one computer runs where the chat is, so naming costs nobody else.
func namesWithModelIn(snap control.Snapshot) bool {
	return len(snap.Members) <= 1
}

// nameChat asks model what the chat that began with prompt should be
// called, and renames it, unless it has been renamed since it was titled
// provisional. It runs after the first reply, on its own time.
func (s *Server) nameChat(model, chatID, provisional, prompt string) {
	ctx, cancel := context.WithTimeout(context.Background(), namingTimeout)
	defer cancel()

	if utf8.RuneCountInString(prompt) > 2000 {
		prompt = string([]rune(prompt)[:2000])
	}
	stream := false
	req := &api.ChatRequest{
		Model: model,
		Messages: []api.Message{
			{Role: "system", Content: namingInstruction},
			{Role: "user", Content: prompt},
		},
		Stream:  &stream,
		Think:   &api.ThinkValue{Value: false},
		Options: map[string]any{"num_predict": 24, "temperature": 0.2},
	}
	var said strings.Builder
	err := s.inferenceClient().Chat(ctx, req, func(res api.ChatResponse) error {
		said.WriteString(res.Message.Content)
		return nil
	})
	if err != nil {
		s.log().Debug("could not name a chat", "chat", chatID, "error", err)
		return
	}
	title := cleanTitle(said.String())
	if title == "" || title == provisional {
		return
	}
	if _, err := s.Store.RenameChatIf(chatID, provisional, title); err != nil {
		s.log().Warn("could not rename a chat", "chat", chatID, "error", err)
	}
}

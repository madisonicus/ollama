package server

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"time"

	"github.com/ollama/ollama/llm"
)

// requestMetricsOn is OLLAMA_REQUEST_METRICS=1: one log line per chat request
// with counts and times only, never text. It shows where a user's wait goes
// (load, prompt reading, thinking, answer) and which client sent it.
var requestMetricsOn = os.Getenv("OLLAMA_REQUEST_METRICS") == "1"

type requestMetrics struct {
	client, model string
	private       bool
	tools         bool
	tier          int
	prefix        string
	start         time.Time
	firstToken    time.Time
	firstAnswer   time.Time
	thinkChunks   int
	answerChunks  int
	toolCalls     int
	final         llm.CompletionResponse
	done          bool
}

func newRequestMetrics(ua, model string, private bool, start time.Time, tools bool) *requestMetrics {
	client := ua
	if i := strings.IndexAny(client, " /"); i > 0 {
		client = client[:i]
	}
	return &requestMetrics{client: client, model: model, private: private, start: start, tools: tools}
}

func (m *requestMetrics) observe(r llm.CompletionResponse, parsed bool) {
	now := time.Now()
	if r.Content != "" && m.firstToken.IsZero() {
		m.firstToken = now
	}
	if !parsed && r.Content != "" {
		m.answerChunks++
		if m.firstAnswer.IsZero() {
			m.firstAnswer = now
		}
	}
	if r.Done {
		m.final, m.done = r, true
	}
}

func (m *requestMetrics) parsed(content, thinking string, toolCalls int) {
	if thinking != "" {
		m.thinkChunks++
	}
	if content != "" || toolCalls > 0 {
		m.answerChunks++
		m.toolCalls += toolCalls
		if m.firstAnswer.IsZero() {
			m.firstAnswer = time.Now()
		}
	}
}

func ms(t, from time.Time) int64 {
	if t.IsZero() {
		return -1
	}
	return t.Sub(from).Milliseconds()
}

func (m *requestMetrics) log() {
	if !requestMetricsOn || !m.done {
		return
	}
	f := m.final
	cached := 0
	if f.PromptEvalCachedCount != nil {
		cached = *f.PromptEvalCachedCount
	}
	slog.Info("request metrics", "client", m.client, "model", m.model, "temporary", m.private, "tier", m.tier, "tools", m.tools,
		"prompt_tokens", f.PromptEvalCount, "cached_tokens", cached,
		"prompt_ms", f.PromptEvalDuration.Milliseconds(), "eval_tokens", f.EvalCount, "eval_ms", f.EvalDuration.Milliseconds(),
		"think_chunks", m.thinkChunks, "answer_chunks", m.answerChunks, "tool_calls", m.toolCalls,
		"first_token_ms", ms(m.firstToken, m.start), "first_answer_ms", ms(m.firstAnswer, m.start),
		"total_ms", time.Since(m.start).Milliseconds(), "prefix", m.prefix, "done_reason", f.DoneReason.String())
}

// prefixHashes fingerprints the rendered prompt at fixed lengths (6 hex chars
// each, never text), so two requests show where their prompts first differ:
// a cache miss at the start of a new chat comes from an early difference.
func prefixHashes(prompt string) string {
	out := ""
	for _, n := range []int{64, 256, 1024, 4096, 16384} {
		if len(prompt) < n {
			break
		}
		h := sha256.Sum256([]byte(prompt[:n]))
		out += fmt.Sprintf("%d:%s ", n, hex.EncodeToString(h[:3]))
	}
	return out
}

package session

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

// chatSession loads the fetched SmolLM2 files, skipping if they are absent.
func chatSession(t *testing.T) *Session {
	t.Helper()
	model, err := os.ReadFile(smolDir + "model_q4f16.onnx")
	if err != nil {
		t.Skip("run demo/models/fetch.sh first")
	}
	tok, err := os.ReadFile(smolDir + "tokenizer.json")
	if err != nil {
		t.Skip("run demo/models/fetch.sh first")
	}
	s := New()
	if err := s.LoadChat(model, tok); err != nil {
		t.Fatal(err)
	}
	return s
}

func TestChatPromptTooLong(t *testing.T) {
	tok := smolTokenizer(t)
	// No model: any model call would fail, so the check must come first.
	c := &chatModel{tok: tok, start: 1, end: 2, eot: 0}
	c.prefix = c.prefixIDs()
	s := &Session{chat: c}
	_, err := s.Chat(strings.Repeat("word ", 600), func(string) {}, func() bool { return false })
	if err == nil || !strings.Contains(err.Error(), "too long") {
		t.Fatalf("got %v, want a too-long error", err)
	}
}

func TestChatFrance(t *testing.T) {
	s := chatSession(t)
	prefix := map[string][]float32{}
	for k, v := range s.chat.prefixPast {
		prefix[k] = slices.Clone(v.F)
	}
	var reply strings.Builder
	st, err := s.Chat("What is the capital of France?", func(p string) { reply.WriteString(p) }, func() bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	for k, want := range prefix {
		if !slices.Equal(s.chat.prefixPast[k].F, want) {
			t.Fatalf("shared prefix modified: %s", k)
		}
	}
	// The cached template prefix must not change the answer: ONNX Runtime,
	// running the whole prompt, says exactly this.
	if reply.String() != "The capital of France is Paris." || st.Reason != "done" || st.PromptTokens != 37 ||
		st.FirstMillis <= 0 || st.FirstMillis > st.Millis || st.PerSecond <= 0 {
		t.Fatalf("reply %q, stats %+v", reply.String(), st)
	}
	t.Logf("%q %+v", reply.String(), st)
}

func TestChatStop(t *testing.T) {
	s := chatSession(t)
	pieces := 0
	st, err := s.Chat("Tell me a long story about a dragon.", func(string) { pieces++ }, func() bool { return pieces >= 3 })
	if err != nil {
		t.Fatal(err)
	}
	if st.Reason != "stopped" || st.Tokens != 3 {
		t.Fatalf("stats %+v after %d pieces", st, pieces)
	}
	var reply strings.Builder
	if _, err := s.Chat("What is the capital of France?", func(p string) { reply.WriteString(p) }, func() bool { return false }); err != nil || !strings.Contains(reply.String(), "Paris") {
		t.Fatalf("second chat: %q, %v", reply.String(), err)
	}
}

func TestLoadChatBadSHA(t *testing.T) {
	model, err := os.ReadFile(smolDir + "model_q4f16.onnx")
	if err != nil {
		t.Skip("run demo/models/fetch.sh first")
	}
	tok, _ := os.ReadFile(smolDir + "tokenizer.json")
	model[len(model)/2] ^= 1
	if err := New().LoadChat(model, tok); err == nil || !strings.Contains(err.Error(), "damaged") {
		t.Fatalf("got %v, want the damaged-download error", err)
	}
	if err := New().LoadChat([]byte("junk"), tok); err == nil {
		t.Fatal("junk loaded")
	}
}

func TestStreamUTF8Boundaries(t *testing.T) {
	text := "café 🙂!"
	b := []byte(text)
	var got strings.Builder
	var u utf8Stream
	// One byte at a time: every split point, including inside é and 🙂.
	for i := range b {
		if p := u.push(b[i : i+1]); p != "" {
			if !utf8.ValidString(p) {
				t.Fatalf("invalid piece %q", p)
			}
			got.WriteString(p)
		}
	}
	got.WriteString(u.flush())
	if got.String() != text {
		t.Fatalf("got %q, want %q", got.String(), text)
	}
}

func TestChatPromptMatchesTemplate(t *testing.T) {
	tok := smolTokenizer(t)
	c := &chatModel{tok: tok, start: 1, end: 2, eot: 0}
	var ref struct {
		Question  string `json:"question"`
		PromptIDs []int  `json:"prompt_ids"`
	}
	b, _ := os.ReadFile("testdata/smol_ref.json")
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}
	if got := c.promptIDs("  " + ref.Question + "\n"); !slices.Equal(got, ref.PromptIDs) {
		t.Fatalf("prompt ids %v, want %v", got, ref.PromptIDs)
	}
}

// A long message is read in chunks, so Stop works before the first word.
func TestChatStopWhileReadingMessage(t *testing.T) {
	s := chatSession(t)
	calls := 0
	st, err := s.Chat(strings.Repeat("Tell me about bread. ", 20), func(string) {}, func() bool {
		calls++
		return calls >= 2
	})
	if err != nil {
		t.Fatal(err)
	}
	if st.Reason != "stopped" || st.Tokens != 0 {
		t.Fatalf("stats %+v after %d stop checks", st, calls)
	}
}

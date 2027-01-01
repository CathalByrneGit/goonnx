package session

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	onnx "github.com/CathalByrneGit/goonnx"
)

// The chat model is SmolLM2-135M-Instruct with 4-bit weights, downloaded
// from Hugging Face at a pinned revision.
const (
	chatModelSHA     = "9358cd4ce037c304621f8c194a525607ae7c5ea73239fcae4c21bd02f2e34ff7"
	chatTokenizerSHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
	chatSystem       = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
	// chatReplyTokens caps a reply; chatTotalTokens caps prompt plus reply.
	chatReplyTokens = 128
	chatTotalTokens = 512
	// chatChunk is how many message tokens are read per model call, so Stop
	// is heard between chunks of a long message.
	chatChunk = 16
)

var errChatDamaged = errors.New("The chat model download is damaged. Load it again.")

type chatModel struct {
	m   *onnx.Model
	tok *Tokenizer
	// layers, kvHeads and headDim describe the key/value cache inputs.
	layers, kvHeads, headDim int
	vocab                    int
	start, end, eot          int
	// prefix is the template up to the user's words, run once at load;
	// prefixPast is the key/value cache it leaves.
	prefix     []int
	prefixPast map[string]*onnx.Tensor
}

// ChatStats describes one reply.
type ChatStats struct {
	Tokens       int     `json:"tokens"`
	PromptTokens int     `json:"promptTokens"`
	Millis       float64 `json:"millis"`
	// FirstMillis is the wait for the first token, which includes reading
	// the message; PerSecond is the rate after it.
	FirstMillis float64 `json:"firstMillis"`
	PerSecond   float64 `json:"perSecond"`
	// Reason is "done" (the model finished), "limit" (the length cap) or
	// "stopped" (the visitor pressed Stop).
	Reason string `json:"reason"`
}

// LoadChat checks both downloads and prepares the chat model.
func (s *Session) LoadChat(model, tokenizer []byte) (err error) {
	defer guard(&err)
	if hexSHA(model) != chatModelSHA || hexSHA(tokenizer) != chatTokenizerSHA {
		return errChatDamaged
	}
	tok, err := NewTokenizer(tokenizer)
	if err != nil {
		return errChatDamaged
	}
	c := &chatModel{tok: tok}
	var ok [3]bool
	c.start, ok[0] = tok.Special("<|im_start|>")
	c.end, ok[1] = tok.Special("<|im_end|>")
	c.eot, ok[2] = tok.Special("<|endoftext|>")
	if !ok[0] || !ok[1] || !ok[2] {
		return errChatDamaged
	}
	if c.m, err = load(model); err != nil {
		return err
	}
	for _, in := range c.m.Inputs {
		var l int
		if _, e := fmt.Sscanf(in.Name, "past_key_values.%d.key", &l); e == nil && len(in.Dims) == 4 {
			c.layers = max(c.layers, l+1)
			c.kvHeads, c.headDim = int(in.Dims[1].Value), int(in.Dims[3].Value)
		}
	}
	for _, o := range c.m.Outputs {
		if o.Name == "logits" && len(o.Dims) == 3 {
			c.vocab = int(o.Dims[2].Value)
		}
	}
	if c.layers == 0 || c.kvHeads <= 0 || c.headDim <= 0 || c.vocab <= 0 {
		return errors.New("This is not the expected chat model.")
	}
	c.prefix = c.prefixIDs()
	past := c.emptyPast()
	if _, past, err = c.step(c.prefix, 0, past); err != nil {
		return err
	}
	c.prefixPast = past
	s.chat = c
	return nil
}

// emptyPast is a key/value cache holding no tokens.
func (c *chatModel) emptyPast() map[string]*onnx.Tensor {
	past := map[string]*onnx.Tensor{}
	for l := 0; l < c.layers; l++ {
		for _, kv := range []string{"key", "value"} {
			past[fmt.Sprintf("past_key_values.%d.%s", l, kv)] = onnx.NewFloat(1, c.kvHeads, 0, c.headDim)
		}
	}
	return past
}

// step runs the model on feed, which follows done tokens already in past,
// and returns the next token and the grown cache.
func (c *chatModel) step(feed []int, done int, past map[string]*onnx.Tensor) (int, map[string]*onnx.Tensor, error) {
	n := len(feed)
	in := map[string]*onnx.Tensor{
		"input_ids":      onnx.NewInt(1, n),
		"attention_mask": onnx.NewInt(1, done+n),
		"position_ids":   onnx.NewInt(1, n),
	}
	for i, id := range feed {
		in["input_ids"].I[i], in["position_ids"].I[i] = int64(id), int64(done+i)
	}
	for i := range in["attention_mask"].I {
		in["attention_mask"].I[i] = 1
	}
	for k, v := range past {
		in[k] = v
	}
	run := c.m.Run
	// The first chunk reads a prefix shared across replies. Only later
	// chunks own their past tensors exclusively.
	if done > len(c.prefix) {
		run = c.m.RunConsumingKVCache
	}
	out, err := run(in)
	if err != nil {
		return 0, nil, fmt.Errorf("goonnx could not run the chat model: %v.", err)
	}
	logits := out["logits"]
	if logits == nil || logits.Len() < n*c.vocab {
		return 0, nil, errors.New("The chat model gave no answer.")
	}
	grown := make(map[string]*onnx.Tensor, len(past))
	for k := range past {
		if grown[k] = out["present"+strings.TrimPrefix(k, "past_key_values")]; grown[k] == nil {
			return 0, nil, errors.New("The chat model gave no cache.")
		}
	}
	return argmax(logits.F[(n-1)*c.vocab : n*c.vocab]), grown, nil
}

func hexSHA(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// prefixIDs is SmolLM2's chat template up to the user's words, with the
// markers as special tokens and the texts as plain text.
func (c *chatModel) prefixIDs() []int {
	ids := []int{c.start}
	ids = append(ids, c.tok.Encode("system\n"+chatSystem)...)
	ids = append(ids, c.end)
	ids = append(ids, c.tok.Encode("\n")...)
	ids = append(ids, c.start)
	return append(ids, c.tok.Encode("user\n")...)
}

// messageIDs is the user's words and the rest of the template. The words
// are trimmed, so they start with a non-space character and encode the same
// on their own as after "user\n".
func (c *chatModel) messageIDs(prompt string) []int {
	ids := c.tok.Encode(strings.TrimSpace(prompt))
	ids = append(ids, c.end)
	ids = append(ids, c.tok.Encode("\n")...)
	ids = append(ids, c.start)
	return append(ids, c.tok.Encode("assistant\n")...)
}

// promptIDs is the whole prompt for one message.
func (c *chatModel) promptIDs(prompt string) []int {
	return append(c.prefixIDs(), c.messageIDs(prompt)...)
}

// Chat answers one message, greedily, calling emit with each new piece of
// text. stop is checked before every model call; when it returns true the
// reply ends. Each call starts a fresh exchange.
func (s *Session) Chat(prompt string, emit func(piece string), stop func() bool) (st ChatStats, err error) {
	defer guard(&err)
	c := s.chat
	if c == nil {
		return st, errors.New("Load the chat model first.")
	}
	if strings.TrimSpace(prompt) == "" {
		return st, errors.New("Type a message first.")
	}
	msg := c.messageIDs(prompt)
	st.PromptTokens = len(c.prefix) + len(msg)
	if st.PromptTokens > chatTotalTokens-chatReplyTokens {
		return st, fmt.Errorf("Your message is too long for this model: %d tokens, and the limit is %d. Try a shorter one.", st.PromptTokens, chatTotalTokens-chatReplyTokens)
	}
	began := time.Now()
	var first time.Time
	defer func() {
		st.Millis = msSince(began)
		if !first.IsZero() {
			st.FirstMillis = float64(first.Sub(began).Microseconds()) / 1000
			if rest := msSince(first); st.Tokens > 1 && rest > 0 {
				st.PerSecond = float64(st.Tokens-1) / (rest / 1000)
			}
		}
	}()

	var text utf8Stream
	past, done := c.prefixPast, len(c.prefix)
	// Read all but the last chunk of the message; the last one gives the
	// first token. Rows are computed independently, so chunking does not
	// change the reply.
	for len(msg) > chatChunk {
		if stop() {
			st.Reason = "stopped"
			return st, nil
		}
		var err error
		if _, past, err = c.step(msg[:chatChunk], done, past); err != nil {
			return st, err
		}
		done += chatChunk
		msg = msg[chatChunk:]
	}
	feed := msg
	st.Reason = "limit"
	for st.Tokens < chatReplyTokens && done+len(feed) <= chatTotalTokens {
		if stop() {
			st.Reason = "stopped"
			break
		}
		next, grown, err := c.step(feed, done, past)
		if err != nil {
			return st, err
		}
		past, done = grown, done+len(feed)
		if next == c.end || next == c.eot {
			st.Reason = "done"
			break
		}
		st.Tokens++
		if first.IsZero() {
			first = time.Now()
		}
		if p := text.push(c.tok.Decode([]int{next})); p != "" {
			emit(p)
		}
		feed = []int{next}
	}
	if p := text.flush(); p != "" {
		emit(p)
	}
	return st, nil
}

func msSince(t time.Time) float64 { return float64(time.Since(t).Microseconds()) / 1000 }

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// utf8Stream holds back bytes that end partway through a character, so
// streamed text never shows half of one.
type utf8Stream struct{ pending []byte }

func (u *utf8Stream) push(b []byte) string {
	u.pending = append(u.pending, b...)
	cut := len(u.pending)
	// Step back over an incomplete character at the end, if there is one.
	for i := len(u.pending) - 1; i >= 0 && i >= len(u.pending)-utf8.UTFMax; i-- {
		if utf8.RuneStart(u.pending[i]) {
			if !utf8.FullRune(u.pending[i:]) {
				cut = i
			}
			break
		}
	}
	out := string(u.pending[:cut])
	u.pending = append(u.pending[:0], u.pending[cut:]...)
	return out
}

func (u *utf8Stream) flush() string {
	out := strings.ToValidUTF8(string(u.pending), "\uFFFD")
	u.pending = u.pending[:0]
	return out
}

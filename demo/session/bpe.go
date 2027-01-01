package session

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Tokenizer is a byte-level BPE tokenizer read from a Hugging Face
// tokenizer.json: digits split one by one, then the GPT-2 split, as
// SmolLM2's tokenizer does.
type Tokenizer struct {
	vocab   map[string]int
	tokens  []string       // id to token text
	ranks   map[[2]string]int
	special map[string]int // special tokens by content
	cache   map[string][]int
}

// NewTokenizer reads a tokenizer.json.
func NewTokenizer(tokenizerJSON []byte) (*Tokenizer, error) {
	var f struct {
		Model struct {
			Type   string            `json:"type"`
			Vocab  map[string]int    `json:"vocab"`
			Merges []json.RawMessage `json:"merges"`
		} `json:"model"`
		Added []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(tokenizerJSON, &f); err != nil {
		return nil, fmt.Errorf("tokenizer: %v", err)
	}
	if f.Model.Type != "BPE" || len(f.Model.Vocab) == 0 {
		return nil, errors.New("tokenizer: not a BPE tokenizer")
	}
	t := &Tokenizer{vocab: f.Model.Vocab, ranks: map[[2]string]int{}, special: map[string]int{}, cache: map[string][]int{}}
	size := 0
	for _, id := range t.vocab {
		size = max(size, id+1)
	}
	for _, a := range f.Added {
		size = max(size, a.ID+1)
	}
	t.tokens = make([]string, size)
	for s, id := range t.vocab {
		if id < 0 {
			return nil, errors.New("tokenizer: negative id")
		}
		t.tokens[id] = s
	}
	for _, a := range f.Added {
		if !a.Special {
			return nil, fmt.Errorf("tokenizer: non-special added token %q not supported", a.Content)
		}
		t.special[a.Content] = a.ID
		t.tokens[a.ID] = a.Content
	}
	for i, raw := range f.Model.Merges {
		var pair [2]string
		var s string
		if json.Unmarshal(raw, &s) == nil {
			a, b, ok := strings.Cut(s, " ")
			if !ok {
				return nil, fmt.Errorf("tokenizer: bad merge %q", s)
			}
			pair = [2]string{a, b}
		} else if err := json.Unmarshal(raw, &pair); err != nil {
			return nil, fmt.Errorf("tokenizer: bad merge %s", raw)
		}
		if _, dup := t.ranks[pair]; !dup {
			t.ranks[pair] = i
		}
	}
	return t, nil
}

// Special returns the id of a special token such as <|im_end|>.
func (t *Tokenizer) Special(name string) (int, bool) {
	id, ok := t.special[name]
	return id, ok
}

// Encode turns plain text into ids. Special-token text in it is plain text.
func (t *Tokenizer) Encode(text string) []int {
	var ids []int
	for _, piece := range splitDigits(text) {
		for _, word := range splitGPT2(piece) {
			ids = append(ids, t.word(word)...)
		}
	}
	return ids
}

// Decode turns ids back into bytes. The result can end partway through a
// UTF-8 character when the ids do.
func (t *Tokenizer) Decode(ids []int) []byte {
	var out []byte
	for _, id := range ids {
		if id < 0 || id >= len(t.tokens) {
			continue
		}
		s := t.tokens[id]
		if _, ok := t.special[s]; ok {
			out = append(out, s...)
			continue
		}
		for _, r := range s {
			if b, ok := unicodeByte[r]; ok {
				out = append(out, b)
			}
		}
	}
	return out
}

// word applies the merges to one pre-tokenized word.
func (t *Tokenizer) word(w string) []int {
	if ids, ok := t.cache[w]; ok {
		return ids
	}
	parts := make([]string, 0, len(w))
	for i := 0; i < len(w); i++ {
		parts = append(parts, string(byteUnicode[w[i]]))
	}
	for len(parts) > 1 {
		best, at := -1, -1
		for i := 0; i+1 < len(parts); i++ {
			if r, ok := t.ranks[[2]string{parts[i], parts[i+1]}]; ok && (best < 0 || r < best) {
				best, at = r, i
			}
		}
		if at < 0 {
			break
		}
		a, b := parts[at], parts[at+1]
		merged := parts[:0:0]
		for i := 0; i < len(parts); i++ {
			if i+1 < len(parts) && parts[i] == a && parts[i+1] == b {
				merged = append(merged, a+b)
				i++
			} else {
				merged = append(merged, parts[i])
			}
		}
		parts = merged
	}
	ids := make([]int, 0, len(parts))
	for _, p := range parts {
		if id, ok := t.vocab[p]; ok {
			ids = append(ids, id)
		}
	}
	if len(t.cache) < 1<<16 {
		t.cache[w] = ids
	}
	return ids
}

// splitDigits isolates every numeric character.
func splitDigits(s string) []string {
	var out []string
	start := 0
	for i, r := range s {
		if unicode.IsNumber(r) {
			if start < i {
				out = append(out, s[start:i])
			}
			out = append(out, s[i:i+utf8.RuneLen(r)])
			start = i + utf8.RuneLen(r)
		}
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	return out
}

// splitGPT2 is the GPT-2 pattern, written out because Go's regexp has no
// lookahead:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
func splitGPT2(s string) []string {
	var out []string
	rs := []rune(s)
	class := func(r rune) int {
		switch {
		case unicode.IsLetter(r):
			return 1
		case unicode.IsNumber(r):
			return 2
		case unicode.IsSpace(r):
			return 3
		}
		return 0
	}
	for i := 0; i < len(rs); {
		if rs[i] == '\'' && i+1 < len(rs) {
			if n := contraction(rs[i+1:]); n > 0 {
				out = append(out, string(rs[i:i+1+n]))
				i += 1 + n
				continue
			}
		}
		j := i
		if rs[j] == ' ' && j+1 < len(rs) && class(rs[j+1]) != 3 {
			j++
		}
		if c := class(rs[j]); c != 3 {
			k := j + 1
			for k < len(rs) && class(rs[k]) == c {
				k++
			}
			out = append(out, string(rs[i:k]))
			i = k
			continue
		}
		// A run of whitespace. Followed by more text, its last character is
		// left to start the next word, unless the run is one character.
		k := i + 1
		for k < len(rs) && class(rs[k]) == 3 {
			k++
		}
		if k < len(rs) && k-i > 1 {
			k--
		}
		out = append(out, string(rs[i:k]))
		i = k
	}
	return out
}

func contraction(rs []rune) int {
	for _, c := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
		if len(rs) >= len(c) && string(rs[:len(c)]) == c {
			return len(c)
		}
	}
	return 0
}

// byteUnicode is GPT-2's map from bytes to printable characters.
var byteUnicode, unicodeByte = func() ([256]rune, map[rune]byte) {
	var fwd [256]rune
	back := map[rune]byte{}
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) {
			fwd[b] = rune(b)
		} else {
			fwd[b] = rune(256 + n)
			n++
		}
		back[fwd[b]] = byte(b)
	}
	return fwd, back
}()

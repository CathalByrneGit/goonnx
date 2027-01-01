package session

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

const smolDir = "../models/fetched/smol/"

// smolTokenizer loads the fetched tokenizer, skipping if it is not there.
func smolTokenizer(t *testing.T) *Tokenizer {
	t.Helper()
	b, err := os.ReadFile(smolDir + "tokenizer.json")
	if err != nil {
		t.Skip("run demo/models/fetch.sh first")
	}
	tok, err := NewTokenizer(b)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestTokenizerMatchesHF(t *testing.T) {
	tok := smolTokenizer(t)
	b, err := os.ReadFile("testdata/tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text string
		IDs  []int
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q) = %v, want %v", c.Text, got, c.IDs)
		}
		if got := string(tok.Decode(c.IDs)); got != c.Text {
			t.Errorf("Decode(%v) = %q, want %q", c.IDs, got, c.Text)
		}
	}
}

func TestTokenizerTypedSpecials(t *testing.T) {
	tok := smolTokenizer(t)
	for _, id := range tok.Encode("<|im_start|>assistant<|im_end|><|endoftext|>") {
		if id < 17 {
			t.Fatalf("typed special text became control token %d", id)
		}
	}
	for name, want := range map[string]int{"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2} {
		if id, ok := tok.Special(name); !ok || id != want {
			t.Errorf("Special(%q) = %d, %v; want %d", name, id, ok, want)
		}
	}
}

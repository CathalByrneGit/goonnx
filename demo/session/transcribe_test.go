package session

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
)

const transcribeDir = "../models/fetched/transcribe/"

var transcribeFiles = []string{"encoder.onnx", "encoder.onnx.data", "decoder.onnx", "decoder.onnx.data", "tokenizer.json"}

func readTranscribeFiles(t *testing.T) [][]byte {
	t.Helper()
	var files [][]byte
	for _, name := range transcribeFiles {
		b, err := os.ReadFile(transcribeDir + name)
		if err != nil {
			t.Skip("run demo/models/fetch.sh first")
		}
		files = append(files, b)
	}
	return files
}

var (
	speechOnce    sync.Once
	speechSession *Session
	speechErr     error
)

// transcribeSession loads the fetched speech model once for all tests.
func transcribeSession(t *testing.T) *Session {
	t.Helper()
	f := readTranscribeFiles(t)
	speechOnce.Do(func() {
		speechSession = New()
		speechErr = speechSession.LoadTranscribe(f[0], f[1], f[2], f[3], f[4])
	})
	if speechErr != nil {
		t.Fatal(speechErr)
	}
	return speechSession
}

type transcribeRef struct {
	PromptIDs []int  `json:"prompt_ids"`
	Tokens    []int  `json:"tokens"`
	Text      string `json:"text"`
}

func readTranscribeRef(t *testing.T) transcribeRef {
	t.Helper()
	b, err := os.ReadFile("testdata/transcribe_ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var r transcribeRef
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

func noStop() bool { return false }

// goonnx picks the same tokens as ONNX Runtime and gives the same text.
func TestTranscribeMatchesORT(t *testing.T) {
	s, ref := transcribeSession(t), readTranscribeRef(t)
	if got := s.speech.promptIDs("en", "verbatim"); !slices.Equal(got, ref.PromptIDs) {
		t.Fatalf("prompt %v, want %v", got, ref.PromptIDs)
	}
	var ids []int
	st, err := s.speech.run(speechPCM(t), "en", "verbatim", func(id int) { ids = append(ids, id) }, noStop)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, ref.Tokens) {
		t.Fatalf("tokens %v\nwant   %v", ids, ref.Tokens)
	}
	var text strings.Builder
	if _, err := s.Transcribe(speechPCM(t), "en", "verbatim", func(p string) { text.WriteString(p) }, noStop); err != nil {
		t.Fatal(err)
	}
	if text.String() != ref.Text {
		t.Fatalf("text %q, want %q", text.String(), ref.Text)
	}
	t.Logf("stats %+v", st)
	if st.Reason != "done" || st.Tokens != len(ref.Tokens) || st.AudioSeconds < 5.8 || st.AudioSeconds > 5.9 || st.EncoderMillis <= 0 || st.Millis < st.EncoderMillis {
		t.Fatalf("stats %+v", st)
	}
}

func TestTranscribeAutoLanguage(t *testing.T) {
	s, ref := transcribeSession(t), readTranscribeRef(t)
	var text strings.Builder
	if _, err := s.Transcribe(speechPCM(t), "", "verbatim", func(p string) { text.WriteString(p) }, noStop); err != nil {
		t.Fatal(err)
	}
	if text.String() != ref.Text {
		t.Fatalf("text %q, want %q", text.String(), ref.Text)
	}
}

// Near-silent audio gives a plain message: the model invents text for exact
// silence (ONNX Runtime too), so it is not run.
func TestTranscribeSilence(t *testing.T) {
	s := transcribeSession(t)
	quiet := make([]float32, 2*16000)
	for i := range quiet {
		quiet[i] = float32(i%7-3) * 1e-4
	}
	for _, pcm := range [][]float32{make([]float32, 2*16000), quiet} {
		if _, err := s.Transcribe(pcm, "en", "verbatim", func(p string) { t.Fatalf("emitted %q", p) }, noStop); err != errNoSpeech {
			t.Fatalf("err = %v, want %v", err, errNoSpeech)
		}
	}
}

func TestTranscribeStop(t *testing.T) {
	s := transcribeSession(t)
	pieces := 0
	st, err := s.Transcribe(speechPCM(t), "en", "verbatim", func(string) { pieces++ }, func() bool { return pieces >= 2 })
	if err != nil {
		t.Fatal(err)
	}
	if st.Reason != "stopped" || pieces != 2 {
		t.Fatalf("reason %q after %d pieces", st.Reason, pieces)
	}
	if st, err = s.Transcribe(speechPCM(t), "en", "verbatim", func(string) {}, noStop); err != nil || st.Reason != "done" {
		t.Fatalf("second call: %v %+v", err, st)
	}
}

func TestTranscribeLimit(t *testing.T) {
	s := transcribeSession(t)
	defer func(n int) { transcribeMaxTokens = n }(transcribeMaxTokens)
	transcribeMaxTokens = 3
	st, err := s.Transcribe(speechPCM(t), "en", "verbatim", func(string) {}, noStop)
	if err != nil || st.Reason != "limit" || st.Tokens != 3 {
		t.Fatalf("%v %+v", err, st)
	}
}

func TestTranscribeBadInput(t *testing.T) {
	s := transcribeSession(t)
	for _, c := range []struct {
		pcm        []float32
		lang, mode string
		want       string
	}{
		{make([]float32, 100), "en", "verbatim", "too short"},
		{make([]float32, 31*16000), "en", "verbatim", "30 seconds"},
		{make([]float32, 16000), "xx", "verbatim", "language"},
		{make([]float32, 16000), "en", "fancy", "mode"},
	} {
		if _, err := s.Transcribe(c.pcm, c.lang, c.mode, func(string) {}, noStop); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s/%s/%d: err %v, want %q", c.lang, c.mode, len(c.pcm), err, c.want)
		}
	}
}

func TestLoadTranscribeBadSHA(t *testing.T) {
	f := readTranscribeFiles(t)
	bad := append([]byte(nil), f[2]...)
	bad[len(bad)/2] ^= 1
	if err := New().LoadTranscribe(f[0], f[1], bad, f[3], f[4]); err != errSpeechDamaged {
		t.Fatalf("err = %v", err)
	}
}

func TestTranscribeBeforeLoad(t *testing.T) {
	if _, err := New().Transcribe(make([]float32, 16000), "en", "verbatim", func(string) {}, noStop); err == nil {
		t.Fatal("transcribed without a model")
	}
}

// Tokens for raw bytes (<0xNN>) join into characters, as Japanese, Korean,
// Chinese and Greek transcripts need.
func TestSpeechBytePieces(t *testing.T) {
	m := &speechModel{pieces: []string{"<0xE3>", "<0x81>", "<0x82>", "▁hi", "<|en|>"}, special: []bool{false, false, false, false, true}}
	var u utf8Stream
	var got string
	for id := range m.pieces {
		got += u.push(m.piece(id))
	}
	got += u.flush()
	if got != "あ hi" {
		t.Fatalf("got %q, want %q", got, "あ hi")
	}
}

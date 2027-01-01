package session

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

// The speech model is Cohere Transcribe 2 Nano in Earshot's 4-bit ONNX
// conversion, with Cohere's tokenizer, all downloaded from Hugging Face at
// pinned revisions.
var speechSHAs = [5]string{
	"54c4b2730e5ab9d4aa07fe8fe5f2c12d6119be672cfe2fab8a3dab5e4caff162", // encoder.onnx
	"e16816f27c11cfb0eb1f18ea5b74cf679a46cbea73710607368637e0b7ef63ff", // encoder.onnx.data
	"f08f34ae80458cd74e5a5eae16947b8eeb0f3a569c5df50ce80955e72d35748e", // decoder.onnx
	"2de24f541f534126dbda64d8d4eb2aa6dac2bcd8f210143736a7383e36d5405e", // decoder.onnx.data
	"e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5", // tokenizer.json
}

// SpeechLanguages are the languages the model transcribes, by code.
var SpeechLanguages = []string{"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

const (
	speechMaxSamples = 30 * melRate
	speechEOS        = 3
)

// transcribeMaxTokens caps a transcript; a variable so tests can lower it.
var transcribeMaxTokens = 448

var errSpeechDamaged = errors.New("The speech model download is damaged. Load it again.")

// errNoSpeech is for near-silent audio (peak below -60 dBFS). The model
// invents text for silence, so it is not run.
var errNoSpeech = errors.New("No speech was heard. Check the microphone, or choose another file.")

const speechQuietPeak = 1e-3

type speechModel struct {
	enc, dec *onnx.Model
	layers   int
	kvHeads  int
	headDim  int
	vocab    map[string]int
	pieces   []string
	special  []bool
}

// TranscribeStats describes one transcript.
type TranscribeStats struct {
	Tokens        int     `json:"tokens"`
	AudioSeconds  float64 `json:"audioSeconds"`
	EncoderMillis float64 `json:"encoderMillis"`
	Millis        float64 `json:"millis"`
	// Reason is "done", "limit" (the length cap) or "stopped".
	Reason string `json:"reason"`
}

// LoadTranscribe checks the five downloads and prepares the speech model.
// The model keeps references to the .data buffers.
func (s *Session) LoadTranscribe(encoder, encoderData, decoder, decoderData, tokenizer []byte) (err error) {
	defer guard(&err)
	for i, b := range [][]byte{encoder, encoderData, decoder, decoderData, tokenizer} {
		if hexSHA(b) != speechSHAs[i] {
			return errSpeechDamaged
		}
	}
	m := &speechModel{}
	if err := m.readTokenizer(tokenizer); err != nil {
		return errSpeechDamaged
	}
	if m.enc, err = onnx.Load(encoder, onnx.Options{ExternalData: map[string][]byte{"encoder.onnx.data": encoderData}}); err != nil {
		return fmt.Errorf("goonnx could not load the speech encoder: %v.", err)
	}
	if m.dec, err = onnx.Load(decoder, onnx.Options{ExternalData: map[string][]byte{"decoder.onnx.data": decoderData}}); err != nil {
		return fmt.Errorf("goonnx could not load the speech decoder: %v.", err)
	}
	for _, in := range m.dec.Inputs {
		var l int
		if _, e := fmt.Sscanf(in.Name, "past_k_%d", &l); e == nil && len(in.Dims) == 4 {
			m.layers = max(m.layers, l+1)
			m.kvHeads, m.headDim = int(in.Dims[1].Value), int(in.Dims[3].Value)
		}
	}
	if m.layers == 0 || m.kvHeads <= 0 || m.headDim <= 0 {
		return errors.New("This is not the expected speech model.")
	}
	s.speech = m
	return nil
}

func (m *speechModel) readTokenizer(b []byte) error {
	var tj struct {
		Added []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens"`
		Model struct {
			Vocab map[string]int `json:"vocab"`
		} `json:"model"`
	}
	if err := json.Unmarshal(b, &tj); err != nil {
		return err
	}
	m.vocab = tj.Model.Vocab
	n := 0
	for _, id := range m.vocab {
		n = max(n, id+1)
	}
	if n == 0 || n > 1<<20 {
		return errors.New("empty vocabulary")
	}
	m.pieces, m.special = make([]string, n), make([]bool, n)
	for p, id := range m.vocab {
		if id >= 0 {
			m.pieces[id] = p
		}
	}
	for _, a := range tj.Added {
		if a.ID >= 0 && a.ID < n {
			m.special[a.ID] = a.Special
		}
	}
	return nil
}

// promptIDs is Cohere's prompt: ▁ <|startofcontext|> <|startoftranscript|>
// <|pnc|> <|mode|> <|language|>, with unklang for automatic detection.
func (m *speechModel) promptIDs(language, mode string) []int {
	if language == "" {
		language = "unklang"
	}
	var ids []int
	for _, t := range []string{"▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|" + mode + "|>", "<|" + language + "|>"} {
		ids = append(ids, m.vocab[t])
	}
	return ids
}

// piece is the text of one token: ▁ becomes a space and <0xNN> a byte;
// special tokens have none.
func (m *speechModel) piece(id int) []byte {
	if id < 0 || id >= len(m.pieces) || m.special[id] {
		return nil
	}
	p := m.pieces[id]
	var b byte
	if len(p) == 6 && strings.HasPrefix(p, "<0x") && p[5] == '>' {
		if _, err := fmt.Sscanf(p[3:5], "%02X", &b); err == nil {
			return []byte{b}
		}
	}
	return []byte(strings.ReplaceAll(p, "▁", " "))
}

// Transcribe turns 16 kHz mono samples into text, greedily, calling emit
// with each new piece. language is a code from SpeechLanguages, or "" to
// detect it; mode is "verbatim" or "clean". stop is checked before the
// encoder and before every decoder call.
func (s *Session) Transcribe(pcm []float32, language, mode string, emit func(piece string), stop func() bool) (st TranscribeStats, err error) {
	defer guard(&err)
	m := s.speech
	if m == nil {
		return st, errors.New("Load the speech model first.")
	}
	var text utf8Stream
	started := false
	st, err = m.run(pcm, language, mode, func(id int) {
		b := m.piece(id)
		if !started {
			// The transcript's first space is the word boundary marker.
			if len(b) > 0 && b[0] == ' ' {
				b = b[1:]
			}
			started = len(b) > 0
		}
		if p := text.push(b); p != "" {
			emit(p)
		}
	}, stop)
	if p := text.flush(); p != "" {
		emit(p)
	}
	return st, err
}

// run encodes the audio and decodes greedily, calling token with each id.
func (m *speechModel) run(pcm []float32, language, mode string, token func(id int), stop func() bool) (st TranscribeStats, err error) {
	if language != "" && !containsString(SpeechLanguages, language) {
		return st, fmt.Errorf("The language %q is not one this model knows.", language)
	}
	if mode != "verbatim" && mode != "clean" {
		return st, fmt.Errorf("The mode must be verbatim or clean, not %q.", mode)
	}
	if len(pcm) > speechMaxSamples {
		return st, errors.New("The recording is longer than 30 seconds. Use a shorter one.")
	}
	var peak float32
	for _, v := range pcm {
		peak = max(peak, v, -v)
	}
	if len(pcm) >= 2*melHop && peak < speechQuietPeak {
		return st, errNoSpeech
	}
	st.AudioSeconds = float64(len(pcm)) / melRate
	began := time.Now()
	defer func() { st.Millis = msSince(began) }()
	feats, err := LogMel(pcm)
	if err != nil {
		return st, err
	}
	if stop() {
		st.Reason = "stopped"
		return st, nil
	}
	enc, err := m.enc.Run(map[string]*onnx.Tensor{"features": feats})
	if err != nil {
		return st, fmt.Errorf("goonnx could not run the speech encoder: %v.", err)
	}
	st.EncoderMillis = msSince(began)
	if enc["cross_k"] == nil || enc["cross_v"] == nil {
		return st, errors.New("The speech encoder gave no output.")
	}
	past := map[string]*onnx.Tensor{}
	for l := 0; l < m.layers; l++ {
		past[fmt.Sprintf("past_k_%d", l)] = onnx.NewFloat(1, m.kvHeads, 0, m.headDim)
		past[fmt.Sprintf("past_v_%d", l)] = onnx.NewFloat(1, m.kvHeads, 0, m.headDim)
	}
	feed, total := m.promptIDs(language, mode), 0
	st.Reason = "limit"
	for st.Tokens < transcribeMaxTokens {
		if stop() {
			st.Reason = "stopped"
			break
		}
		total += len(feed)
		in := map[string]*onnx.Tensor{
			"input_ids":     onnx.NewInt(1, len(feed)),
			"seqlens_k":     onnx.NewInt(1),
			"total_seq_len": onnx.NewInt(),
			"cross_k":       enc["cross_k"],
			"cross_v":       enc["cross_v"],
		}
		for i, id := range feed {
			in["input_ids"].I[i] = int64(id)
		}
		in["seqlens_k"].I[0], in["total_seq_len"].I[0] = int64(total-1), int64(total)
		for k, v := range past {
			in[k] = v
		}
		out, err := m.dec.Run(in)
		if err != nil {
			return st, fmt.Errorf("goonnx could not run the speech decoder: %v.", err)
		}
		logits := out["logits"]
		if logits == nil || logits.Len() < len(m.pieces) {
			return st, errors.New("The speech decoder gave no answer.")
		}
		for l := 0; l < m.layers; l++ {
			for _, kv := range []string{"k", "v"} {
				if past[fmt.Sprintf("past_%s_%d", kv, l)] = out[fmt.Sprintf("present_%s_%d", kv, l)]; past[fmt.Sprintf("past_%s_%d", kv, l)] == nil {
					return st, errors.New("The speech decoder gave no cache.")
				}
			}
		}
		next := argmax(logits.F[logits.Len()-len(m.pieces):])
		if next == speechEOS {
			st.Reason = "done"
			break
		}
		st.Tokens++
		token(next)
		feed = []int{next}
	}
	return st, nil
}

func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

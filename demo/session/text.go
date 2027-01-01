package session

import (
	"errors"
	"fmt"
	"image"
	"math"
	"strings"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/goonnx/internal/imagein"
)

// TextResult is the text model's reading of one line.
type TextResult struct {
	Text       string  `json:"text"`
	Confidence float32 `json:"confidence"`
	Millis     float64 `json:"ms"`
}

type textModel struct {
	m     *onnx.Model
	chars []string // class i+1 is chars[i]; the class after them is a space
}

const (
	textHeight   = 48
	textMinWidth = 48
	textMaxWidth = 1600
)

// LoadText prepares the PP-OCRv3 recogniser: input 1x3x48xW, output 1xTxC
// probabilities, with the character list in the model's metadata.
func (s *Session) LoadText(model []byte) (err error) {
	defer guard(&err)
	m, err := load(model)
	if err != nil {
		return err
	}
	chars := strings.Split(m.Metadata["character"], "\n")
	if len(chars) > 0 && chars[len(chars)-1] == "" {
		chars = chars[:len(chars)-1]
	}
	if len(chars) == 0 || len(m.Inputs) != 1 || len(m.Outputs) != 1 {
		return errors.New("This is not the text model: it has no character list.")
	}
	s.text = &textModel{m: m, chars: chars}
	return nil
}

// Text reads one line of text from straight (not premultiplied) RGBA
// pixels. Transparency counts as white paper.
func (s *Session) Text(rgba []byte, w, h int) (res TextResult, err error) {
	defer guard(&err)
	if s.text == nil {
		return res, errors.New("The text model is not loaded.")
	}
	x, err := textTensor(rgba, w, h)
	if err != nil {
		return res, err
	}
	start := time.Now()
	out, err := s.text.m.Run(map[string]*onnx.Tensor{s.text.m.Inputs[0].Name: x})
	if err != nil {
		return res, err
	}
	res.Millis = float64(time.Since(start).Microseconds()) / 1000
	y := out[s.text.m.Outputs[0].Name]
	if y == nil || y.Rank() != 3 || y.Shape[2] != len(s.text.chars)+2 {
		return res, errors.New("The text model gave an unexpected answer.")
	}
	res.Text, res.Confidence = decodeCTC(y.F, y.Shape[1], y.Shape[2], s.text.chars)
	return res, nil
}

// textTensor flattens transparency onto white, scales to 48 pixels high
// keeping proportions (48 to 1600 wide, padding narrow lines with white),
// and normalises as the model expects: BGR, (x-0.5)/0.5.
func textTensor(rgba []byte, w, h int) (*onnx.Tensor, error) {
	if w <= 0 || h <= 0 || len(rgba) != w*h*4 {
		return nil, fmt.Errorf("The picture has %d bytes for %dx%d pixels.", len(rgba), w, h)
	}
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for i := 0; i < w*h; i++ {
		a := float32(rgba[4*i+3]) / 255
		for c := 0; c < 3; c++ {
			img.Pix[4*i+c] = uint8(math.Round(float64(float32(rgba[4*i+c])*a + 255*(1-a))))
		}
		img.Pix[4*i+3] = 255
	}
	tw := int(math.Round(float64(w) * textHeight / float64(h)))
	tw = min(max(tw, 1), textMaxWidth)
	t, err := imagein.Tensor(img, imagein.Options{Width: tw, Height: textHeight, Norm: "signed", BGR: true, Smooth: true})
	if err != nil || tw >= textMinWidth {
		return t, err
	}
	padded := onnx.NewFloat(1, 3, textHeight, textMinWidth)
	for i := range padded.F {
		padded.F[i] = 1 // white
	}
	for c := 0; c < 3; c++ {
		for y := 0; y < textHeight; y++ {
			copy(padded.F[(c*textHeight+y)*textMinWidth:], t.F[(c*textHeight+y)*tw:(c*textHeight+y+1)*tw])
		}
	}
	return padded, nil
}

// decodeCTC takes the best class at each of T steps, drops repeats, then
// drops blanks (class 0). Class C-1 is a space. The confidence is the mean
// probability of the kept steps.
func decodeCTC(probs []float32, T, C int, chars []string) (string, float32) {
	var sb strings.Builder
	var sum float32
	kept, prev := 0, -1
	for t := 0; t < T; t++ {
		row := probs[t*C : (t+1)*C]
		best := 0
		for c, p := range row {
			if p > row[best] {
				best = c
			}
		}
		if best != prev && best != 0 {
			switch {
			case best == C-1:
				sb.WriteByte(' ')
			case best-1 < len(chars):
				sb.WriteString(chars[best-1])
			}
			sum += row[best]
			kept++
		}
		prev = best
	}
	if kept == 0 {
		return "", 0
	}
	return sb.String(), sum / float32(kept)
}

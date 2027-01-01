package session

import (
	"errors"
	"fmt"
	"math"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/goonnx/internal/imagein"
)

// DigitResult is the digit model's answer.
type DigitResult struct {
	Best   int         `json:"best"`
	Probs  [10]float32 `json:"probs"` // softmax of the model's scores
	Millis float64     `json:"ms"`
}

// LoadDigit prepares the MNIST model: input 1x1x28x28, output 1x10 scores.
func (s *Session) LoadDigit(model []byte) (err error) {
	defer guard(&err)
	m, err := load(model)
	if err != nil {
		return err
	}
	if len(m.Inputs) != 1 || len(m.Outputs) != 1 {
		return errors.New("This is not the digit model.")
	}
	s.digit = m
	return nil
}

// Digit reads a drawing: one byte per pixel, ink bright on a dark
// background. An empty drawing gives no result and no error.
func (s *Session) Digit(gray []byte, w, h int) (res *DigitResult, err error) {
	defer guard(&err)
	if s.digit == nil {
		return nil, errors.New("The digit model is not loaded.")
	}
	if w <= 0 || h <= 0 || len(gray) != w*h {
		return nil, fmt.Errorf("The drawing has %d bytes for %dx%d pixels.", len(gray), w, h)
	}
	x := digitTensor(gray, w, h)
	if x == nil {
		return nil, nil
	}
	start := time.Now()
	out, err := s.digit.Run(map[string]*onnx.Tensor{s.digit.Inputs[0].Name: x})
	if err != nil {
		return nil, err
	}
	ms := float64(time.Since(start).Microseconds()) / 1000
	y := out[s.digit.Outputs[0].Name]
	if y == nil || len(y.F) != 10 {
		return nil, errors.New("The digit model gave an unexpected answer.")
	}
	res = &DigitResult{Millis: ms}
	// softmax
	mx := y.F[0]
	for _, v := range y.F {
		mx = max(mx, v)
	}
	var sum float64
	for i, v := range y.F {
		e := math.Exp(float64(v - mx))
		res.Probs[i] = float32(e)
		sum += e
	}
	for i := range res.Probs {
		res.Probs[i] = float32(float64(res.Probs[i]) / sum)
		if res.Probs[i] > res.Probs[res.Best] {
			res.Best = i
		}
	}
	return res, nil
}

// digitTensor prepares a drawing the way MNIST was: crop to the ink, scale
// the longest side to 20 pixels smoothly, and place the result in a 28x28
// field with its centre of mass in the middle. Values stay 0 to 255. It
// returns nil for a drawing with no ink.
func digitTensor(gray []byte, w, h int) *onnx.Tensor {
	const ink = 16 // faint canvas edges below this are paper
	x0, y0, x1, y1 := w, h, -1, -1
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if gray[y*w+x] >= ink {
				x0, y0 = min(x0, x), min(y0, y)
				x1, y1 = max(x1, x), max(y1, y)
			}
		}
	}
	if x1 < 0 {
		return nil
	}
	cw, ch := x1-x0+1, y1-y0+1
	crop := make([]float32, cw*ch)
	for y := 0; y < ch; y++ {
		for x := 0; x < cw; x++ {
			crop[y*cw+x] = float32(gray[(y0+y)*w+x0+x])
		}
	}
	sw, sh := 20, 20
	if cw > ch {
		sh = max(1, int(math.Round(20*float64(ch)/float64(cw))))
	} else {
		sw = max(1, int(math.Round(20*float64(cw)/float64(ch))))
	}
	small := imagein.Resize(crop, cw, ch, sw, sh)
	var mass, mx, my float64
	for y := 0; y < sh; y++ {
		for x := 0; x < sw; x++ {
			v := float64(small[y*sw+x])
			mass += v
			mx += v * (float64(x) + 0.5)
			my += v * (float64(y) + 0.5)
		}
	}
	ox := int(math.Round(14 - mx/mass))
	oy := int(math.Round(14 - my/mass))
	t := onnx.NewFloat(1, 1, 28, 28)
	for y := 0; y < sh; y++ {
		for x := 0; x < sw; x++ {
			tx, ty := ox+x, oy+y
			if tx >= 0 && tx < 28 && ty >= 0 && ty < 28 {
				t.F[ty*28+tx] = min(255, max(0, small[y*sw+x]))
			}
		}
	}
	return t
}

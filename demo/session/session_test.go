package session

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/goonnx/internal/imagein"
)

func readFile(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func decodePNG(t *testing.T, path string) image.Image {
	t.Helper()
	img, err := png.Decode(bytes.NewReader(readFile(t, path)))
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// grayBytes returns the image's brightness, one byte per pixel.
func grayBytes(img image.Image) ([]byte, int, int) {
	b := img.Bounds()
	g := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(g, g.Bounds(), img, b.Min, draw.Src)
	return g.Pix, b.Dx(), b.Dy()
}

// rgbaBytes returns straight (not premultiplied) RGBA, as a canvas gives it.
func rgbaBytes(img image.Image) ([]byte, int, int) {
	b := img.Bounds()
	n := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(n, n.Bounds(), img, b.Min, draw.Src)
	return n.Pix, b.Dx(), b.Dy()
}

func digitSession(t *testing.T) *Session {
	t.Helper()
	s := New()
	if err := s.LoadDigit(readFile(t, "../models/mnist.onnx")); err != nil {
		t.Fatal(err)
	}
	return s
}

const textModelPath = "../models/fetched/ch_PP-OCRv3_rec_infer.onnx"

func TestDigits(t *testing.T) {
	s := digitSession(t)
	for d := 0; d < 10; d++ {
		gray, w, h := grayBytes(decodePNG(t, filepath.Join("testdata", "digit-"+string(rune('0'+d))+".png")))
		r, err := s.Digit(gray, w, h)
		if err != nil {
			t.Fatal(err)
		}
		if r == nil {
			t.Fatalf("digit %d: no result", d)
		}
		var sum float32
		for _, p := range r.Probs {
			sum += p
		}
		if math.Abs(float64(sum-1)) > 1e-4 {
			t.Fatalf("digit %d: probabilities sum to %v", d, sum)
		}
		if r.Best != d {
			t.Errorf("digit %d read as %d (%v)", d, r.Best, r.Probs)
		}
	}
}

// "Show me one" offers the stored digits, and the model reads each correctly.
func TestShowMeOne(t *testing.T) {
	files, err := filepath.Glob("../web/samples/digit-*.png")
	if err != nil || len(files) == 0 {
		t.Fatalf("no sample digits: %v", err)
	}
	s := digitSession(t)
	for _, f := range files {
		name := filepath.Base(f)
		if !bytes.Equal(readFile(t, f), readFile(t, filepath.Join("testdata", name))) {
			t.Fatalf("%s differs from testdata/%s", f, name)
		}
		gray, w, h := grayBytes(decodePNG(t, f))
		r, err := s.Digit(gray, w, h)
		if err != nil || r == nil {
			t.Fatalf("%s: %v %v", name, r, err)
		}
		if want := int(name[len("digit-")] - '0'); r.Best != want {
			t.Fatalf("%s read as %d", name, r.Best)
		}
	}
	if len(files) != 10 {
		t.Fatalf("%d samples, want all 10 digits", len(files))
	}
}

// The same drawing, small in a corner or large in the middle, gives the same answer.
func TestDigitCentred(t *testing.T) {
	s := digitSession(t)
	gray, w, h := grayBytes(decodePNG(t, "testdata/digit-3.png"))
	src := make([]float32, len(gray))
	for i, v := range gray {
		src[i] = float32(v)
	}
	place := func(scale float64, x0, y0 int) []byte {
		const size = 280
		sw, sh := int(float64(w)*scale), int(float64(h)*scale)
		small := imagein.Resize(src, w, h, sw, sh)
		canvas := make([]byte, size*size)
		for y := 0; y < sh; y++ {
			for x := 0; x < sw; x++ {
				canvas[(y0+y)*size+x0+x] = byte(min(255, max(0, small[y*sw+x]+0.5)))
			}
		}
		return canvas
	}
	a, err := s.Digit(place(0.4, 2, 3), 280, 280)
	if err != nil || a == nil {
		t.Fatal(a, err)
	}
	b, err := s.Digit(place(1.8, 14, 14), 280, 280)
	if err != nil || b == nil {
		t.Fatal(b, err)
	}
	if a.Best != 3 || b.Best != 3 {
		t.Fatalf("small in a corner read %d, large in the middle read %d", a.Best, b.Best)
	}
}

func TestEmptyDrawing(t *testing.T) {
	s := digitSession(t)
	r, err := s.Digit(make([]byte, 100*100), 100, 100)
	if err != nil || r != nil {
		t.Fatalf("empty drawing gave %v, %v", r, err)
	}
	if _, err := s.Digit(make([]byte, 10), 100, 100); err == nil {
		t.Fatal("wrong byte count accepted")
	}
}

func TestDigitNotLoaded(t *testing.T) {
	if _, err := New().Digit(make([]byte, 4), 2, 2); err == nil {
		t.Fatal("reading a digit with no model loaded worked")
	}
}

func TestText(t *testing.T) {
	if _, err := os.Stat(textModelPath); err != nil {
		t.Skip("run demo/models/fetch.sh first")
	}
	s := New()
	if err := s.LoadText(readFile(t, textModelPath)); err != nil {
		t.Fatal(err)
	}
	rgba, w, h := rgbaBytes(decodePNG(t, "testdata/hello.png"))
	r, err := s.Text(rgba, w, h)
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "Hello goonnx 2027" {
		t.Fatalf("read %q", r.Text)
	}
	if r.Confidence < 0.5 || r.Confidence > 1 {
		t.Fatalf("confidence %v", r.Confidence)
	}
}

func TestDecode(t *testing.T) {
	chars := []string{"a", "b"} // classes: 0 blank, 1 a, 2 b, 3 space
	steps := [][]float32{
		{0.1, 0.9, 0, 0},   // a
		{0.2, 0.8, 0, 0},   // a again: a repeat, dropped
		{0.7, 0.3, 0, 0},   // blank
		{0.4, 0.6, 0, 0},   // a after a blank: kept
		{0, 0, 0, 1},       // space
		{0, 0, 0.5, 0.25},  // b
		{0.99, 0, 0, 0.01}, // blank
	}
	var probs []float32
	for _, s := range steps {
		probs = append(probs, s...)
	}
	text, conf := decodeCTC(probs, len(steps), 4, chars)
	if text != "aa b" {
		t.Fatalf("decoded %q, want %q", text, "aa b")
	}
	if want := float32(0.9+0.6+1+0.5) / 4; math.Abs(float64(conf-want)) > 1e-6 {
		t.Fatalf("confidence %v, want %v", conf, want)
	}
	if text, conf := decodeCTC(make([]float32, 8), 2, 4, chars); text != "" || conf != 0 {
		t.Fatalf("all blank gave %q %v", text, conf)
	}
}

// Transparent pixels are read as white paper.
func TestTransparent(t *testing.T) {
	onWhite := image.NewNRGBA(image.Rect(0, 0, 60, 20))
	onClear := image.NewNRGBA(image.Rect(0, 0, 60, 20))
	draw.Draw(onWhite, onWhite.Bounds(), image.White, image.Point{}, draw.Src)
	for x := 10; x < 50; x++ {
		for y := 6; y < 14; y++ {
			onWhite.Set(x, y, color.Black)
			onClear.Set(x, y, color.Black)
		}
	}
	a, err := textTensor(onWhite.Pix, 60, 20)
	if err != nil {
		t.Fatal(err)
	}
	b, err := textTensor(onClear.Pix, 60, 20)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.F) != len(b.F) {
		t.Fatalf("shapes %v and %v", a.Shape, b.Shape)
	}
	for i := range a.F {
		if a.F[i] != b.F[i] {
			t.Fatalf("value %d: %v on white, %v on transparent", i, a.F[i], b.F[i])
		}
	}
	if a.Shape[2] != 48 || a.Shape[3] != 144 {
		t.Fatalf("shape %v, want [1 3 48 144]", a.Shape)
	}
}

func TestTextWidthLimits(t *testing.T) {
	white := func(w, h int) []byte {
		b := make([]byte, w*h*4)
		for i := range b {
			b[i] = 255
		}
		return b
	}
	narrow, err := textTensor(white(4, 40), 4, 40)
	if err != nil {
		t.Fatal(err)
	}
	if narrow.Shape[3] != 48 {
		t.Fatalf("narrow image width %d, want 48", narrow.Shape[3])
	}
	wide, err := textTensor(white(4000, 20), 4000, 20)
	if err != nil {
		t.Fatal(err)
	}
	if wide.Shape[3] != 1600 {
		t.Fatalf("wide image width %d, want 1600", wide.Shape[3])
	}
}

func TestOwnModel(t *testing.T) {
	s := New()
	rep, err := s.LoadModel(readFile(t, "../models/mnist.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Supported || rep.Params != 5998 || len(rep.Inputs) != 1 || rep.Inputs[0].Name != "Input3" {
		t.Fatalf("report %+v", rep)
	}
	if rep.Unsupported == nil || rep.Metadata == nil || rep.Ops == nil {
		t.Fatal("a list is nil; the page expects []")
	}
	res, err := s.RunModel(map[string]InputSpec{"Input3": {Kind: "random"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Outputs) != 1 || len(res.Outputs[0].Shape) != 2 || res.Outputs[0].Shape[1] != 10 || len(res.Outputs[0].First) != 8 {
		t.Fatalf("result %+v", res)
	}
	if len(res.Ops) == 0 {
		t.Fatal("no time per operator")
	}
	npy, err := s.Output(res.Outputs[0].Name)
	if err != nil || !bytes.HasPrefix(npy, []byte("\x93NUMPY")) {
		t.Fatalf("output download: %v", err)
	}
	if _, err := s.Output("nope"); err == nil {
		t.Fatal("unknown output name gave a file")
	}
	// zeros, an image and a .npy file
	if _, err := s.RunModel(map[string]InputSpec{"Input3": {Kind: "zeros"}}); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := writeNpy(&buf, 1, 1, 28, 28); err != nil {
		t.Fatal(err)
	}
	if _, err := s.RunModel(map[string]InputSpec{"Input3": {Kind: "npy", Data: buf.Bytes()}}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.RunModel(map[string]InputSpec{"Input3": {Kind: "image", Data: make([]byte, 4*5*5), W: 5, H: 5}}); err == nil {
		t.Fatal("an image was accepted for a one-channel input")
	}
}

func TestUnsupportedModel(t *testing.T) {
	b := readFile(t, "../models/mnist.onnx")
	// Rename every MaxPool to an operator goonnx doesn't have. Same length,
	// so the protobuf stays valid.
	b = bytes.ReplaceAll(b, []byte("MaxPool"), []byte("MaxPoox"))
	s := New()
	rep, err := s.LoadModel(b)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Supported || len(rep.Unsupported) != 1 || rep.Unsupported[0] != "MaxPoox" {
		t.Fatalf("report %+v", rep)
	}
	if _, err := s.RunModel(nil); err == nil {
		t.Fatal("ran an unsupported model")
	}
}

// One bit flipped in each of 3,000 copies: never a panic, and digits still work.
func TestDamagedModels(t *testing.T) {
	good := readFile(t, "../models/mnist.onnx")
	s := digitSession(t)
	loaded, ran := 0, 0
	for i := 0; i < 3000; i++ {
		c := append([]byte(nil), good...)
		c[(i*7919)%len(c)] ^= 1 << (i % 8)
		rep, err := s.LoadModel(c)
		if err != nil || !rep.Supported {
			continue
		}
		loaded++
		if _, err := s.RunModel(nil); err == nil {
			ran++
		}
	}
	t.Logf("%d of 3000 damaged copies loaded, %d ran", loaded, ran)
	gray, w, h := grayBytes(decodePNG(t, "testdata/digit-7.png"))
	r, err := s.Digit(gray, w, h)
	if err != nil || r == nil || r.Best != 7 {
		t.Fatalf("digits broken after damaged models: %v %v", r, err)
	}
}

func TestNotAModel(t *testing.T) {
	good := readFile(t, "../models/mnist.onnx")
	var pngBuf bytes.Buffer
	png.Encode(&pngBuf, image.NewGray(image.Rect(0, 0, 8, 8)))
	for name, b := range map[string][]byte{
		"empty":   nil,
		"text":    []byte("hello, this is not a model\n"),
		"png":     pngBuf.Bytes(),
		"cut off": good[:len(good)/2],
	} {
		_, err := New().LoadModel(b)
		if err == nil {
			t.Errorf("%s: accepted", name)
			continue
		}
		msg := err.Error()
		if strings.Contains(msg, "proto") || strings.Contains(msg, "panic") || !strings.HasSuffix(msg, ".") {
			t.Errorf("%s: unclear message %q", name, msg)
		}
	}
}

func TestHugeShape(t *testing.T) {
	s := New()
	if _, err := s.LoadModel(readFile(t, "../models/mnist.onnx")); err != nil {
		t.Fatal(err)
	}
	for _, shape := range [][]int{{100000, 100000, 100000}, {1, -1, 28, 28}, {1 << 62, 4}, {65, 1 << 20}} {
		_, err := s.RunModel(map[string]InputSpec{"Input3": {Kind: "zeros", Shape: shape}})
		if err == nil {
			t.Fatalf("shape %v accepted", shape)
		}
		if !strings.Contains(err.Error(), "Input3") {
			t.Fatalf("shape %v: message %q doesn't name the input", shape, err)
		}
	}
}

func TestTooLarge(t *testing.T) {
	if _, err := New().LoadModel(make([]byte, maxModelBytes+1)); err == nil || !strings.Contains(err.Error(), "150 MB") {
		t.Fatalf("a file over the limit gave %v", err)
	}
}

// writeNpy writes a float32 .npy of ones with the given shape.
func writeNpy(w *bytes.Buffer, shape ...int) error {
	t := onnx.NewFloat(shape...)
	for i := range t.F {
		t.F[i] = 1
	}
	return onnx.EncodeNpy(w, t)
}

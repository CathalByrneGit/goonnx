package imagein

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func near(a, b float32) bool { return math.Abs(float64(a-b)) < 1e-6 }

// A 2x2 image, worked by hand: red, green / blue, white.
func twoByTwo() *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{255, 0, 0, 255})
	img.Set(1, 0, color.RGBA{0, 255, 0, 255})
	img.Set(0, 1, color.RGBA{0, 0, 255, 255})
	img.Set(1, 1, color.RGBA{255, 255, 255, 255})
	return img
}

// With Smooth off, the result is what the command line tool always produced.
func TestImageMatchesCLI(t *testing.T) {
	// Planes are R, G, B (or B, G, R); pixels in row order.
	rgb := [3][4]float32{
		{1, 0, 0, 1}, // R
		{0, 1, 0, 1}, // G
		{0, 0, 1, 1}, // B
	}
	cases := []struct {
		norm      string
		bgr       bool
		mean, std [3]float32
	}{
		{"unit", false, [3]float32{0, 0, 0}, [3]float32{1, 1, 1}},
		{"imagenet", false, [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}},
		{"signed", false, [3]float32{0.5, 0.5, 0.5}, [3]float32{0.5, 0.5, 0.5}},
		{"unit", true, [3]float32{0, 0, 0}, [3]float32{1, 1, 1}},
		{"imagenet", true, [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}},
	}
	for _, c := range cases {
		got, err := Tensor(twoByTwo(), Options{Norm: c.norm, BGR: c.bgr})
		if err != nil {
			t.Fatal(err)
		}
		if want := []int{1, 3, 2, 2}; len(got.Shape) != 4 || got.Shape[1] != 3 || got.Shape[2] != 2 || got.Shape[3] != 2 {
			t.Fatalf("shape %v, want %v", got.Shape, want)
		}
		for ch := 0; ch < 3; ch++ {
			src := rgb[ch]
			if c.bgr {
				src = rgb[2-ch]
			}
			for i := 0; i < 4; i++ {
				want := (src[i] - c.mean[ch]) / c.std[ch]
				if g := got.F[ch*4+i]; !near(g, want) {
					t.Fatalf("%s bgr=%v: channel %d pixel %d = %v, want %v", c.norm, c.bgr, ch, i, g, want)
				}
			}
		}
	}
}

// Nearest-neighbour scaling picks source pixels exactly as the CLI did.
func TestNearestResize(t *testing.T) {
	got, err := Tensor(twoByTwo(), Options{Width: 4, Height: 4})
	if err != nil {
		t.Fatal(err)
	}
	// Red plane: the top-left 2x2 block and the bottom-right block are 1.
	want := []float32{1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1}
	for i, w := range want {
		if got.F[i] != w {
			t.Fatalf("red plane %v, want %v", got.F[:16], want)
		}
	}
}

// Smooth shrinking averages areas: a 2x2 image becomes its mean colour.
func TestSmoothShrink(t *testing.T) {
	got, err := Tensor(twoByTwo(), Options{Width: 1, Height: 1, Smooth: true})
	if err != nil {
		t.Fatal(err)
	}
	for ch, want := range []float32{0.5, 0.5, 0.5} {
		if !near(got.F[ch], want) {
			t.Fatalf("channel %d = %v, want %v", ch, got.F[ch], want)
		}
	}
}

// Smooth enlarging is bilinear: a flat image stays flat, and values stay in range.
func TestSmoothGrow(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 3, 2))
	for i := range img.Pix {
		img.Pix[i] = 51
	}
	got, err := Tensor(img, Options{Width: 7, Height: 5, Smooth: true})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got.F {
		if !near(v, 0.2) {
			t.Fatalf("value %d = %v, want 0.2", i, v)
		}
	}
}

func TestBadOptions(t *testing.T) {
	if _, err := Tensor(twoByTwo(), Options{Norm: "nope"}); err == nil {
		t.Fatal("unknown normalisation accepted")
	}
	if _, err := Tensor(image.NewRGBA(image.Rect(0, 0, 0, 0)), Options{}); err == nil {
		t.Fatal("empty image accepted")
	}
	if _, err := Tensor(twoByTwo(), Options{Width: -1, Height: 2}); err == nil {
		t.Fatal("negative size accepted")
	}
}

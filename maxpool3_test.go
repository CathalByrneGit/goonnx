package goonnx

import (
	"math"
	"math/rand"
	"testing"
)

func pool3Node(stride, pad, dilation int64) *node {
	return &node{attrs: map[string]*attrProto{
		"kernel_shape": {Ints: []int64{3, 3}}, "pads": {Ints: []int64{pad, pad, pad, pad}},
		"strides": {Ints: []int64{stride, stride}}, "dilations": {Ints: []int64{dilation, dilation}},
	}}
}

func TestMaxPool3Windows(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, cfg := range [][5]int{{2, 2, 1, 1, 1}, {3, 3, 1, 0, 1}, {7, 8, 2, 1, 1}, {9, 11, 1, 1, 1}, {11, 9, 2, 1, 2}, {112, 112, 2, 1, 1}} {
		h, w, s, p, d := cfg[0], cfg[1], cfg[2], cfg[3], cfg[4]
		data := make([]float32, 4*h*w)
		for i := range data {
			data[i] = rng.Float32() - 1
		}
		for i, v := range []float32{float32(math.Inf(-1)), math.Float32frombits(1 << 31), 0, float32(math.NaN()), float32(math.Inf(1))} {
			data[i*h*w/2] = v
		}
		x := FromFloats(data, 2, 2, h, w)
		got, err := pool2d(pool3Node(int64(s), int64(p), int64(d)), x, true)
		if err != nil {
			t.Fatal(err)
		}
		oh, ow := (h+2*p-2*d-1)/s+1, (w+2*p-2*d-1)/s+1
		if len(got[0].F) != 4*oh*ow {
			t.Fatal(cfg, got[0].Shape)
		}
		for i, v := range got[0].F {
			y, x0 := i/ow%oh*s-p, i%ow*s-p
			want := float32(math.Inf(-1))
			for j := 0; j < 9; j++ {
				r, c := y+j/3*d, x0+j%3*d
				if r >= 0 && r < h && c >= 0 && c < w {
					want = max(want, data[(i/(oh*ow)*h+r)*w+c])
				}
			}
			if math.Float32bits(want) != math.Float32bits(v) && !(math.IsNaN(float64(want)) && math.IsNaN(float64(v))) {
				t.Fatalf("%v output %d got %v want %v", cfg, i, v, want)
			}
		}
	}
}

func BenchmarkResNetMaxPool3(b *testing.B) {
	n := pool3Node(2, 1, 1)
	data := make([]float32, 64*112*112)
	rng := rand.New(rand.NewSource(42))
	for i := range data {
		data[i] = rng.Float32()
	}
	x := FromFloats(data, 1, 64, 112, 112)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := pool2d(n, x, true); err != nil {
			b.Fatal(err)
		}
	}
}

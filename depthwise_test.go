package goonnx

import (
	"math"
	"testing"
)

func TestDepthwiseTiles(t *testing.T) {
	for _, width := range []int{7, 8, 9, 14, 15, 16, 17, 28, 56, 112} {
		for _, s := range []int{1, 2} {
			for pad := 0; pad < 16; pad++ {
				p := convParams{C: 4, KH: 3, KW: 3, dh: 1, dw: 1, sh: 3 - s, sw: s, pt: pad & 1, pb: pad >> 1 & 1, pl: pad >> 2 & 1, pr: pad >> 3 & 1, H: 11, OW: width}
				p.W = (width-1)*s + 3 - p.pl - p.pr
				p.OH = (p.H+p.pt+p.pb-3)/p.sh + 1
				x := benchTensor(p.C, p.H, p.W).F
				w := benchTensor(p.C, 9).F
				for i := range w {
					w[i] = float32(i%11-5) + 0.25
				}
				w[9] = 0
				x[p.H*p.W] = float32(math.NaN())
				w[18] = float32(math.Inf(1))
				out := make([]float32, p.C*p.OH*p.OW+1)
				out[len(out)-1] = 123
				convDepthwise(p, x, w, out[:len(out)-1], true, nil)
				if out[len(out)-1] != 123 {
					t.Fatal("overwritten guard")
				}
				for i, v := range out[:len(out)-1] {
					c, y, z := i/(width*p.OH), i/width%p.OH, i%width
					var want float32
					for kx := 0; kx < 3; kx++ {
						for ky := 0; ky < 3; ky++ {
							iy, ix := y*p.sh+ky-p.pt, z*s+kx-p.pl
							a := w[c*9+ky*3+kx]
							if a != 0 && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W {
								want += a * x[(c*p.H+iy)*p.W+ix]
							}
						}
					}
					if !(v == want || math.IsNaN(float64(v)) && math.IsNaN(float64(want)) || math.Abs(float64(v-want)) < 1e-5) {
						t.Fatalf("params %+v index %d got %g want %g", p, i, v, want)
					}
				}
			}
		}
	}
}

func TestConvBiasClip(t *testing.T) {
	x, w, b := benchTensor(2, 1, 1, 19), benchTensor(1, 1, 1, 1), benchTensor(1)
	w.F[0] = 1
	for i := range x.F {
		x.F[i] = float32(i%12 - 3)
	}
	x.F[2], x.F[18] = float32(math.NaN()), float32(math.Inf(1))
	for _, a := range []activation{{actClip, 0, 6}, {actClip, -2, 0}, {actClip, -3, 4}} {
		for _, bias := range []float32{0, -1, 2} {
			b.F[0] = bias
			n := &node{aux: &convAux{steps: []epiStep{{act: a}}}}
			o, err := opConv(n, []*Tensor{x, w, b})
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range o[0].F {
				want := min(max(x.F[i]+bias, a.a), a.b)
				if math.Float32bits(v) != math.Float32bits(want) && !(math.IsNaN(float64(v)) && math.IsNaN(float64(want))) {
					t.Fatalf("index %d got %g want %g", i, v, want)
				}
			}
		}
	}
}

// Truncation toward zero in convGeometry can yield one output row
// even when the input is shorter than the kernel.
func TestDepthwiseShortInput(t *testing.T) {
	p := convParams{C: 1, KH: 3, KW: 3, dh: 1, dw: 1, sh: 2, sw: 1, H: 2, W: 10, OH: 1, OW: 8}
	var out [8]float32
	var x [20]float32
	for i := range x {
		x[i] = 1
	}
	convDepthwise(p, x[:], []float32{1, 1, 1, 1, 1, 1, 1, 1, 1}, out[:], false, nil)
	for _, v := range out {
		if v != 6 {
			t.Fatalf("got %g want 6", v)
		}
	}
}

package goonnx

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestDepthwiseFive(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, width := range []int{7, 8, 9, 10, 15, 16, 17, 20, 80} {
		for _, stride := range []int{1, 2} {
			for _, pads := range [][4]int{{0, 0, 0, 0}, {2, 2, 2, 2}, {0, 1, 2, 0}, {2, 0, 1, 2}} {
				p := convParams{C: 5, KH: 5, KW: 5, dh: 1, dw: 1, sh: stride, sw: 1, pt: pads[0], pl: pads[1], pb: pads[2], pr: pads[3], H: 9, OW: width}
				p.W = width + 4 - p.pl - p.pr
				p.OH = (p.H+p.pt+p.pb-5)/stride + 1
				x, w := make([]float32, p.C*p.H*p.W), make([]float32, p.C*25)
				for _, buf := range [][]float32{x, w} {
					for i := range buf {
						buf[i] = float32(rng.NormFloat64())
					}
				}
				// Exercise skipped taps, exceptional weights at padded borders and
				// a final ordinary channel after the fallbacks.
				w[25] = 0
				x[p.H*p.W] = float32(math.NaN())
				w[50] = float32(math.Inf(1))
				w[75] = float32(math.NaN())
				n := p.C * p.OH * p.OW
				out := make([]float32, n+2)
				out[0], out[n+1] = 123, 456
				convDepthwise(p, x, w, out[1:n+1], true, nil)
				if out[0] != 123 || out[n+1] != 456 {
					t.Fatal("overwritten output guard")
				}
				for i, v := range out[1 : n+1] {
					c, y, z := i/(width*p.OH), i/width%p.OH, i%width
					var want float32
					for kx := range 5 {
						for ky := range 5 {
							iy, ix := y*p.sh+ky-p.pt, z+kx-p.pl
							a := w[c*25+ky*5+kx]
							if a != 0 && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W {
								want += a * x[(c*p.H+iy)*p.W+ix]
							}
						}
					}
					if v != want && !(math.IsNaN(float64(v)) && math.IsNaN(float64(want))) {
						t.Fatalf("shape %+v index %d got %g want %g", p, i, v, want)
					}
				}
			}
		}
	}
}

func BenchmarkDepthwiseFive(b *testing.B) {
	for _, s := range [][3]int{{240, 12, 80}, {480, 6, 80}, {192, 20, 20}, {384, 10, 10}} {
		c, h, w := s[0], s[1], s[2]
		b.Run(fmt.Sprintf("%dx%dx%d", c, h, w), func(b *testing.B) {
			p := convParams{C: c, H: h, W: w, OH: h, OW: w, KH: 5, KW: 5, dw: 1, dh: 1, sh: 1, sw: 1, pl: 2, pr: 2, pt: 2, pb: 2}
			x, weights, y := benchTensor(c, h, w).F, benchTensor(c, 25).F, make([]float32, c*h*w)
			for i := range weights {
				weights[i] += 0.01
			}
			b.ReportAllocs()
			for b.Loop() {
				convDepthwise(p, x, weights, y, false, nil)
			}
		})
	}
}

func TestDepthFiveEligibility(t *testing.T) {
	p := convParams{C: 1, KH: 5, KW: 5, dh: 1, dw: 1, sh: 1, sw: 1, H: 10, W: 10, OH: 10, OW: 10, pt: 2, pb: 2, pl: 2, pr: 2}
	if SIMD() == "avx2+fma" && depthTileScratch(p) == 0 {
		t.Fatal("expected 5x5 tile")
	}
	for _, change := range []func(*convParams){
		func(q *convParams) { q.H = 4; q.pt = 0; q.pb = 0; q.sh = 2; q.OH = 1 },
		func(q *convParams) { q.sw = 2 },
		func(q *convParams) { q.dh = 2 },
		func(q *convParams) { q.OW = 7 },
		func(q *convParams) { q.H = 10000 },
		func(q *convParams) { q.pl = 3 },
	} {
		q := p
		change(&q)
		if depthTileScratch(q) != 0 {
			t.Fatalf("expected fallback for %+v", q)
		}
	}
}

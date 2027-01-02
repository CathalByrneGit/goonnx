package goonnx

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestNibbleDotOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	for _, n := range []int{1, 15, 31, 32, 33, 63, 64, 65, 128} {
		x := make([]float32, n+1)[1:]
		w := make([]byte, (n+1)/2+1)[1:]
		for trial := 0; trial < 1024; trial++ {
			rng.Read(w)
			for i := range x {
				x[i] = float32(math.Ldexp(rng.Float64()-0.5, rng.Intn(100)-50))
			}
			if trial < 256 {
				for i := range w {
					w[i] = byte(trial)
				}
			}
			if trial == 256 {
				x[0] = float32(math.Inf(1))
			}
			if trial == 257 {
				x[n-1] = float32(math.NaN())
			}
			want, got := nibbleDotScalar(x, w), nibbleDot(x, w)
			if math.Float32bits(want) != math.Float32bits(got) && !(math.IsNaN(float64(want)) && math.IsNaN(float64(got))) {
				t.Fatalf("length %d trial %d got %v want %v", n, trial, got, want)
			}
		}
	}
}

func BenchmarkNibbleDot(b *testing.B) {
	for _, n := range []int{32, 64} {
		x := benchTensor(1, n).F
		w := make([]byte, n/2)
		rand.New(rand.NewSource(42)).Read(w)
		for _, op := range []struct {
			name string
			fn   func([]float32, []byte) float32
		}{{"scalar", nibbleDotScalar}, {"dispatch", nibbleDot}} {
			b.Run(fmt.Sprintf("%d/%s", n, op.name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					op.fn(x, w)
				}
			})
		}
	}
}

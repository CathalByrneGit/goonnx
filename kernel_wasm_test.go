//go:build wasm && goexperiment.simd && !purego

package goonnx

import (
	"math"
	"math/rand"
	"testing"
)

// The WebAssembly kernel must give exactly the portable kernel's results,
// and must not touch anything outside its 4x16 block.
func TestWasmKernelMatchesPortable(t *testing.T) {
	if SIMD() != "wasm simd128" {
		t.Fatalf("SIMD() = %q, want wasm simd128", SIMD())
	}
	rng := rand.New(rand.NewSource(1))
	fill := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64())
		}
		return s
	}
	type kernel func(int, []float32, int, []float32, []float32, int)
	pairs := []struct {
		name      string
		got, want kernel
	}{
		{"kern4x16", kern4x16, kern4x16Go},
		{"kern4x16Store", kern4x16Store, kern4x16StoreGo},
	}
	for _, p := range pairs {
		for _, k := range []int{1, 2, 7, 64, 257} {
			lda, ldc := k+5, panelW+11
			a := fill(4 * lda)
			b := fill(k * panelW)
			c0 := fill(4 * ldc)
			got := append([]float32(nil), c0...)
			want := append([]float32(nil), c0...)
			p.got(k, a, lda, b, got, ldc)
			p.want(k, a, lda, b, want, ldc)
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s k=%d: element %d = %v, want %v", p.name, k, i, got[i], want[i])
				}
				if i%ldc >= panelW && got[i] != c0[i] {
					t.Fatalf("%s k=%d: element %d outside the block changed", p.name, k, i)
				}
			}
		}
	}
}

//go:build amd64 && !purego

package goonnx

import (
	"math"
	"testing"
)

// Exercise both layouts, with nonzero padding between rows. Compare each
// result against the specified FMA order, including fallback lengths.
func TestAccumulationOrder(t *testing.T) {
	if !hasAVX2FMA {
		t.Skip("requires AVX2 and FMA")
	}
	for _, k := range []int{1, 252, 255, 256, 258, 259, 576, 1536} {
		lda := k + 3
		const stride = 32
		a := benchTensor(4, lda).F
		b := benchTensor(k, stride).F
		packed := make([]float32, k*16)
		for i := range a {
			a[i] /= 7
		}
		for i := range b {
			b[i] /= 3
		}
		for i := range k {
			copy(packed[i*16:][:16], b[i*stride:][:16])
		}
		var batch [4 * stride]float32
		for i := range batch {
			batch[i] = 123
		}
		kern4x16Store(k, a, lda, packed, batch[:], stride)
		parts := accumulationParts
		if k < 256 || k%parts != 0 {
			parts = 1
		}
		for r := range 4 {
			for _, v := range batch[r*stride+16 : (r+1)*stride] {
				if v != 123 {
					t.Fatalf("k=%d row=%d overwrote output padding", k, r)
				}
			}
			var row [16]float32
			ar := a[r*lda:][:k]
			if !gemvSIMD(ar, b, stride, row[:]) {
				t.Fatal("unexpected fallback")
			}
			for j := range row {
				var sums [4]float32
				for i, x := range ar {
					p := i / (k / parts)
					if interleave {
						p = i % parts
					}
					sums[p] = float32(math.FMA(float64(x), float64(b[i*stride+j]), float64(sums[p])))
				}
				want := (sums[0] + sums[1]) + (sums[2] + sums[3])
				if row[j] != want || batch[r*stride+j] != want {
					t.Fatalf("k=%d row=%d col=%d: got %g and %g, want %g", k, r, j, row[j], batch[r*stride+j], want)
				}
			}
		}
	}
}

// BenchmarkAccumulation isolates the two overwrite paths used by SmolLM2.
func BenchmarkAccumulation(b *testing.B) {
	for _, tc := range []struct {
		name string
		m, k int
	}{
		{"decode576", 1, 576}, {"decode1536", 1, 1536}, {"prefill576", 64, 576}, {"prefill1536", 64, 1536},
	} {
		b.Run(tc.name, func(b *testing.B) {
			const n = 576
			a, w, c := benchTensor(tc.m, tc.k).F, benchTensor(tc.k, n).F, make([]float32, tc.m*n)
			packed := packWeights(w, tc.k, n, false)
			b.ReportAllocs()
			for b.Loop() {
				dense(tc.m, n, tc.k, a, w, packed, c, nil)
			}
		})
	}
}

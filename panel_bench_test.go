package goonnx

import (
	"fmt"
	"testing"
)

// BenchmarkPanelGEMM replays shapes traced at gemmEpi and dense using
// tools/compare.py inputs. Run with -cpu 1 for single-worker comparisons.
func BenchmarkPanelGEMM(b *testing.B) {
	for _, tc := range []struct {
		model   string
		m, n, k int
		packed  bool
	}{
		{"mobile", 24, 3136, 144, false},
		{"resnet", 64, 1024, 576, false},
		{"rec", 240, 960, 240, false},
		{"rec", 40, 6625, 120, false},
		{"det", 4, 25600, 24, false},
		{"det", 24, 576, 864, false},
		{"minilm", 64, 32, 64, false},
		{"rec", 40, 240, 120, true},
		{"minilm", 64, 384, 384, true},
		{"minilm", 64, 1536, 384, true},
		{"minilm", 64, 384, 1536, true},
		{"silero", 1, 512, 128, true},
	} {
		m, n, k := tc.m, tc.n, tc.k
		path := "dynamic"
		if tc.packed {
			path = "prepacked"
		}
		b.Run(fmt.Sprintf("%s/%s/%dx%dx%d", tc.model, path, m, n, k), func(b *testing.B) {
			a, x, c := benchTensor(m, k).F, benchTensor(k, n).F, make([]float32, m*n)
			var packed []float32
			if tc.packed {
				packed = packWeights(x, k, n, false)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				dense(m, n, k, a, x, packed, c, nil)
			}
		})
	}
}

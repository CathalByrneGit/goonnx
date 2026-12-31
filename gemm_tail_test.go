package goonnx

import (
	"fmt"
	"slices"
	"testing"
)

func TestGEMMTailMatchesSingleRow(t *testing.T) {
	// Non-dyadic inputs expose separate multiply/add rounding.
	for _, m := range []int{5, 6, 7} {
		const k, n = 67, 32
		a, b := benchTensor(m, k).F, benchTensor(k, n).F
		for i := range a {
			a[i] /= 7
		}
		for i := range b {
			b[i] /= 3
		}
		out := make([]float32, m*n)
		sgemmSerial(m, n, k, a, b, out)
		for i := 4; i < m; i++ {
			row := make([]float32, n)
			sgemmSerial(1, n, k, a[i*k:][:k], b, row)
			if !slices.Equal(row, out[i*n:][:n]) {
				t.Fatalf("m=%d row %d differs from single-row projection", m, i)
			}
		}
	}
}

func BenchmarkGEMMTail(b *testing.B) {
	for _, m := range []int{4, 5, 7, 8} {
		b.Run(fmt.Sprint(m), func(b *testing.B) {
			const k, n = 576, 576
			x, w, y := benchTensor(m, k).F, benchTensor(k, n).F, make([]float32, m*n)
			for b.Loop() {
				sgemmSerial(m, n, k, x, w, y)
			}
		})
	}
}

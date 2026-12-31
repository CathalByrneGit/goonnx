package goonnx

import (
	"fmt"
	"math"
)

func roundBF(v float32) uint16 {
	bits := math.Float32bits(v)
	if bits&0x7fffffff > 0x7f800000 {
		return uint16(bits>>16) | 0x40
	}
	return uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
}
func expandBF(v uint16) float32 { return math.Float32frombits(uint32(v) << 16) }

func packBF(w *Tensor) []uint16 {
	k, n := w.Shape[0], w.Shape[1]
	b := make([]uint16, len(w.F))
	for j := 0; j < n; j++ {
		for l := 0; l < k; l++ {
			b[j*k+l] = roundBF(w.F[l*n+j])
		}
	}
	return b
}

// BF16 inputs, FP32 accumulation and one BF16 rounding at output.
// Only selected for a declared BF16 matrix initializer.
func matmulBF(n *node, x, w *Tensor) ([]*Tensor, error) {
	k, cols := w.Shape[0], w.Shape[1]
	if k <= 0 || len(x.Shape) < 1 || x.Shape[len(x.Shape)-1] != k || x.DType != Float32 {
		return nil, fmt.Errorf("invalid BF16 activation")
	}
	shape := append(append([]int(nil), x.Shape[:len(x.Shape)-1]...), cols)
	y := newFloatRaw(shape...)
	weights := n.bfloat
	if weights == nil {
		weights = packBF(w)
	}
	parallelFor(len(x.F)/k, k*cols, func(lo, hi int) {
		a := make([]uint16, k)
		for i := lo; i < hi; i++ {
			for l, v := range x.F[i*k:][:k] {
				a[l] = roundBF(v)
			}
			for j := 0; j < cols; j++ {
				b := weights[j*k:][:k]
				start, sum := bfVector(a, b)
				for l := start; l < k; l++ {
					sum += expandBF(a[l]) * expandBF(b[l])
				}
				y.F[i*cols+j] = expandBF(roundBF(sum))
			}
		}
	})
	return []*Tensor{y}, nil
}

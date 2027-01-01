//go:build !purego && !goexperiment.simd

package goonnx

import "golang.org/x/sys/cpu"

func vectorScale(x []float32, v float32) int {
	n := len(x) &^ 7
	if n == 0 || !cpu.X86.HasAVX2 {
		return 0
	}
	scaleAVX(&x[0], n, v)
	return n
}

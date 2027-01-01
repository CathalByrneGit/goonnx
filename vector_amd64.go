//go:build !purego

package goonnx

import "golang.org/x/sys/cpu"

//go:noescape
func reluAVX(dst, src *float32, n int, wide bool)

//go:noescape
func scaleAVX(x *float32, n int, v float32)

func vectorRelu(dst, src []float32) int {
	n := len(src) &^ 7
	if n == 0 || !cpu.X86.HasAVX2 {
		return 0
	}
	_ = dst[n-1]
	reluAVX(&dst[0], &src[0], n, cpu.X86.HasAVX512F && n >= 256)
	return n
}

//go:noescape
func normAVX(dst, src, scale, bias *float32, n int, mean, inv float64)

func vectorNorm(dst, src, scale, bias []float32, mean, inv float64) int {
	n := len(src) &^ 3
	if n < 16 || !cpu.X86.HasAVX2 || len(scale) < n || len(bias) < n {
		return 0
	}
	_ = dst[n-1]
	normAVX(&dst[0], &src[0], &scale[0], &bias[0], n, mean, inv)
	return n
}

//go:noescape
func axpyAVX(dst, src *float32, n int, a float32)
func vectorAxpy(dst, src []float32, a float32) int {
	n := len(dst) &^ 7
	if n < 16 || !cpu.X86.HasAVX2 {
		return 0
	}
	_ = src[n-1]
	axpyAVX(&dst[0], &src[0], n, a)
	return n
}

//go:noescape
func biasClipAVX(x *float32, n int, bias, lo, hi float32)

func vectorBiasClip(x []float32, bias, lo, hi float32) int {
	n := len(x) &^ 7
	if n == 0 || !cpu.X86.HasAVX2 {
		return 0
	}
	biasClipAVX(&x[0], n, bias, lo, hi)
	return n
}

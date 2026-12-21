//go:build !amd64 || purego

package goonnx

func kern4x16(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	kern4x16Go(k, a, lda, b, c, ldc)
}

func kern4x16Store(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	kern4x16StoreGo(k, a, lda, b, c, ldc)
}

// SIMD reports the active GEMM kernel.
func SIMD() string { return "generic" }

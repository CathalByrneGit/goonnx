//go:build amd64 && !purego

package goonnx

import "golang.org/x/sys/cpu"

//go:noescape
func kern4x16AVX(k int, a *float32, lda int, b *float32, c *float32, ldc int)

var hasAVX2FMA = cpu.X86.HasAVX2 && cpu.X86.HasFMA

func kern4x16(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	if hasAVX2FMA && k > 0 {
		_ = a[3*lda+k-1]
		_ = b[16*k-1]
		_ = c[3*ldc+15]
		kern4x16AVX(k, &a[0], lda, &b[0], &c[0], ldc)
		return
	}
	kern4x16Go(k, a, lda, b, c, ldc)
}

//go:noescape
func kern4x16StoreAVX(k int, a *float32, lda int, b *float32, c *float32, ldc int)

// kern4x16Store is kern4x16 writing C = A*B without reading C.
func kern4x16Store(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	if hasAVX2FMA && k > 0 {
		_ = a[3*lda+k-1]
		_ = b[16*k-1]
		_ = c[3*ldc+15]
		kern4x16StoreAVX(k, &a[0], lda, &b[0], &c[0], ldc)
		return
	}
	kern4x16StoreGo(k, a, lda, b, c, ldc)
}

// SIMD reports the active GEMM kernel.
func SIMD() string {
	if hasAVX2FMA {
		return "avx2+fma"
	}
	return "generic"
}

//go:noescape
func gemv16AVX(k int, a, b *float32, stride int, c *float32)

func gemvSIMD(a, b []float32, stride int, c []float32) bool {
	if !hasAVX2FMA || len(a) == 0 {
		return false
	}
	_ = b[(len(a)-1)*stride+15]
	_ = c[15]
	gemv16AVX(len(a), &a[0], &b[0], stride, &c[0])
	return true
}

//go:build arm64 && !purego

package goonnx

//go:noescape
func neonStore(k int, a *float32, lda int, b, c *float32, ldc int)

//go:noescape
func neonRow(k int, a, b *float32, stride int, c *float32)

func kern4x16Store(k int, a []float32, lda int, b, c []float32, ldc int) {
	if k <= 0 {
		kern4x16StoreGo(k, a, lda, b, c, ldc)
		return
	}
	_ = a[3*lda+k-1]
	_ = b[16*k-1]
	_ = c[3*ldc+15]
	neonStore(k, &a[0], lda, &b[0], &c[0], ldc)
}

func kern4x16(k int, a []float32, lda int, b, c []float32, ldc int) {
	var tmp [64]float32
	kern4x16Store(k, a, lda, b, tmp[:], 16)
	for i := 0; i < 4; i++ {
		row := c[i*ldc:][:16]
		for j := range row {
			row[j] += tmp[i*16+j]
		}
	}
}

func gemvSIMD(a, b []float32, stride int, c []float32) bool {
	if len(a) == 0 {
		return false
	}
	_ = b[(len(a)-1)*stride+15]
	_ = c[15]
	neonRow(len(a), &a[0], &b[0], stride, &c[0])
	return true
}

// SIMD reports the active GEMM kernel.
func SIMD() string { return "neon" }

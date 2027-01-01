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
		if accumulationParts > 1 && k >= 256 && k%accumulationParts == 0 {
			if interleave {
				pairedStoreAVX(k, &a[0], lda, &b[0], &c[0], ldc)
				return
			}
			if accumulationParts == 2 {
				// The accumulating kernel adds C only after completing its dot
				// product. Reuse the destination for the first half.
				h := k / 2
				kern4x16StoreAVX(h, &a[0], lda, &b[0], &c[0], ldc)
				kern4x16AVX(h, &a[h], lda, &b[h*16], &c[0], ldc)
				return
			}
			splitStore(k, a, lda, b, c, ldc)
			return
		}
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
	if accumulationParts > 1 && len(a) >= 256 && len(a)%accumulationParts == 0 {
		if interleave {
			pairedRowAVX(len(a), &a[0], &b[0], stride, &c[0])
			return true
		}
		if accumulationParts == 2 {
			halvesRowAVX(len(a), &a[0], &b[0], stride, &c[0])
			return true
		}
		splitRow(a, b, stride, c)
		return true
	}
	gemv16AVX(len(a), &a[0], &b[0], stride, &c[0])
	return true
}

// Experimental builds split long overwrite dot products into equal contiguous
// parts. Use the same binary reduction tree for four-row and one-row kernels.
func splitStore(k int, a []float32, lda int, b, c []float32, ldc int) {
	var pieces [4][64]float32
	width := k / accumulationParts
	for p := range accumulationParts {
		start := p * width
		kern4x16StoreAVX(width, &a[start], lda, &b[start*16], &pieces[p][0], 16)
	}
	for r := range 4 {
		reduceParts(&pieces, r*16, c[r*ldc:][:16])
	}
}

func splitRow(a, b []float32, stride int, c []float32) {
	var pieces [4][64]float32
	width := len(a) / accumulationParts
	for p := range accumulationParts {
		start := p * width
		gemv16AVX(width, &a[start], &b[start*stride], stride, &pieces[p][0])
	}
	reduceParts(&pieces, 0, c[:16])
}

func reduceParts(pieces *[4][64]float32, offset int, c []float32) {
	for j := range c {
		i := offset + j
		v := pieces[0][i] + pieces[1][i]
		if accumulationParts == 4 {
			v += pieces[2][i] + pieces[3][i]
		}
		c[j] = v
	}
}

//go:noescape
func pairedStoreAVX(k int, a *float32, lda int, b, c *float32, ldc int)

//go:noescape
func pairedRowAVX(k int, a, b *float32, stride int, c *float32)

//go:noescape
func halvesRowAVX(k int, a, b *float32, stride int, c *float32)

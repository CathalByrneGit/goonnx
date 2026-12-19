package goonnx

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// maxThreads limits intra-op parallelism. 0 means GOMAXPROCS.
var maxThreads atomic.Int32

// SetThreads sets the number of goroutines used inside an operator. n <= 0
// restores the default (GOMAXPROCS).
func SetThreads(n int) { maxThreads.Store(int32(n)) }

func threads() int {
	if n := int(maxThreads.Load()); n > 0 {
		return n
	}
	return runtime.GOMAXPROCS(0)
}

// parallelFor runs fn over [0,n) split into contiguous chunks. cost is a rough
// per-item work estimate used to avoid spawning goroutines for tiny jobs.
func parallelFor(n int, cost int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	t := threads()
	if t > n {
		t = n
	}
	if t <= 1 || n*cost < 32768 {
		fn(0, n)
		return
	}
	// over-decompose a bit for load balancing
	chunks := t * 4
	if chunks > n {
		chunks = n
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(t)
	for w := 0; w < t; w++ {
		go func() {
			defer wg.Done()
			for {
				c := int(next.Add(1) - 1)
				if c >= chunks {
					return
				}
				lo := c * n / chunks
				hi := (c + 1) * n / chunks
				if lo < hi {
					fn(lo, hi)
				}
			}
		}()
	}
	wg.Wait()
}

const (
	gemmNC = 512 // column block (scalar path)
	gemmKC = 256 // depth block (scalar path)
	panelW = 16  // packed B panel width for the micro-kernel
)

// sgemm computes C = A*B (+C if accumulate) for row-major A[M,K], B[K,N],
// C[M,N]. Parallelised over panels of B.
func sgemm(M, N, K int, A, B, C []float32, accumulate bool) {
	gemm(M, N, K, A, B, C, accumulate, true)
}

// sgemmSerial is sgemm without goroutines (used inside parallel regions).
func sgemmSerial(M, N, K int, A, B, C []float32) {
	gemm(M, N, K, A, B, C, false, false)
}

func gemm(M, N, K int, A, B, C []float32, accumulate, par bool) {
	if !accumulate {
		clear(C[:M*N])
	}
	if M == 0 || N == 0 || K == 0 {
		return
	}
	if M < 4 || N < panelW {
		gemmScalar(M, N, K, A, B, C, par)
		return
	}
	panels := (N + panelW - 1) / panelW
	run := func(lo, hi int) {
		bp := make([]float32, K*panelW)
		var tmp [4 * panelW]float32
		for p := lo; p < hi; p++ {
			j0 := p * panelW
			w := min(panelW, N-j0)
			// pack B[:, j0:j0+w] into k-major panel, zero padded
			if w == panelW {
				for k := 0; k < K; k++ {
					copy(bp[k*panelW:k*panelW+panelW], B[k*N+j0:k*N+j0+panelW])
				}
			} else {
				clear(bp)
				for k := 0; k < K; k++ {
					copy(bp[k*panelW:k*panelW+w], B[k*N+j0:k*N+j0+w])
				}
			}
			i := 0
			for ; i+4 <= M; i += 4 {
				if w == panelW {
					kern4x16(K, A[i*K:], K, bp, C[i*N+j0:], N)
				} else {
					clear(tmp[:])
					kern4x16(K, A[i*K:], K, bp, tmp[:], panelW)
					for r := 0; r < 4; r++ {
						c := C[(i+r)*N+j0 : (i+r)*N+j0+w]
						for j := range c {
							c[j] += tmp[r*panelW+j]
						}
					}
				}
			}
			for ; i < M; i++ { // leftover rows
				c := C[i*N+j0 : i*N+j0+w]
				ar := A[i*K : i*K+K]
				for k, a := range ar {
					if a == 0 {
						continue
					}
					b := bp[k*panelW : k*panelW+w]
					for j := range c {
						c[j] += a * b[j]
					}
				}
			}
		}
	}
	if par {
		parallelFor(panels, M*K*panelW/4+1, run)
	} else {
		run(0, panels)
	}
}

// kern4x16Go is the portable micro-kernel: C[4,16] += A[4,k] * Bp[k,16].
func kern4x16Go(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	var acc [4][panelW]float32
	a0, a1, a2, a3 := a[:k], a[lda:lda+k], a[2*lda:2*lda+k], a[3*lda:3*lda+k]
	for kk := 0; kk < k; kk++ {
		bv := (*[panelW]float32)(b[kk*panelW : kk*panelW+panelW])
		x0, x1, x2, x3 := a0[kk], a1[kk], a2[kk], a3[kk]
		for j := 0; j < panelW; j++ {
			bj := bv[j]
			acc[0][j] += x0 * bj
			acc[1][j] += x1 * bj
			acc[2][j] += x2 * bj
			acc[3][j] += x3 * bj
		}
	}
	for r := 0; r < 4; r++ {
		cr := c[r*ldc : r*ldc+panelW]
		for j := range cr {
			cr[j] += acc[r][j]
		}
	}
}

func gemmScalar(M, N, K int, A, B, C []float32, par bool) {
	rowTiles := (M + 3) / 4
	colTiles := (N + gemmNC - 1) / gemmNC
	tiles := rowTiles * colTiles
	run := func(lo, hi int) {
		for t := lo; t < hi; t++ {
			rt, ct := t/colTiles, t%colTiles
			i0 := rt * 4
			i1 := min(i0+4, M)
			j0 := ct * gemmNC
			j1 := min(j0+gemmNC, N)
			for k0 := 0; k0 < K; k0 += gemmKC {
				k1 := min(k0+gemmKC, K)
				gemmTile(i0, i1, j0, j1, k0, k1, N, K, A, B, C)
			}
		}
	}
	if par {
		parallelFor(tiles, 4*gemmNC*K/8+1, run)
	} else {
		run(0, tiles)
	}
}

func gemmTile(i0, i1, j0, j1, k0, k1, N, K int, A, B, C []float32) {
	w := j1 - j0
	if i1-i0 == 4 {
		c0 := C[i0*N+j0 : i0*N+j1]
		c1 := C[(i0+1)*N+j0 : (i0+1)*N+j1]
		c2 := C[(i0+2)*N+j0 : (i0+2)*N+j1]
		c3 := C[(i0+3)*N+j0 : (i0+3)*N+j1]
		a0r := A[i0*K : i0*K+K]
		a1r := A[(i0+1)*K : (i0+1)*K+K]
		a2r := A[(i0+2)*K : (i0+2)*K+K]
		a3r := A[(i0+3)*K : (i0+3)*K+K]
		for k := k0; k < k1; k++ {
			a0, a1, a2, a3 := a0r[k], a1r[k], a2r[k], a3r[k]
			if a0 == 0 && a1 == 0 && a2 == 0 && a3 == 0 {
				continue
			}
			b := B[k*N+j0 : k*N+j0+w]
			c0 := c0[:len(b)]
			c1 := c1[:len(b)]
			c2 := c2[:len(b)]
			c3 := c3[:len(b)]
			for j, bj := range b {
				c0[j] += a0 * bj
				c1[j] += a1 * bj
				c2[j] += a2 * bj
				c3[j] += a3 * bj
			}
		}
		return
	}
	for i := i0; i < i1; i++ {
		c := C[i*N+j0 : i*N+j1]
		ar := A[i*K : i*K+K]
		for k := k0; k < k1; k++ {
			a := ar[k]
			if a == 0 {
				continue
			}
			axpy(c, B[k*N+j0:k*N+j0+w], a)
		}
	}
}

func axpy(dst, src []float32, a float32) {
	src = src[:len(dst)]
	i := 0
	for ; i+4 <= len(dst); i += 4 {
		d := dst[i : i+4 : i+4]
		s := src[i : i+4 : i+4]
		d[0] += a * s[0]
		d[1] += a * s[1]
		d[2] += a * s[2]
		d[3] += a * s[3]
	}
	for ; i < len(dst); i++ {
		dst[i] += a * src[i]
	}
}

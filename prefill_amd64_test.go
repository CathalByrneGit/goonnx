//go:build amd64 && !purego

package goonnx

import (
	"math"
	"math/rand"
	"os"
	"testing"
	"time"
)

// Reproduce the earlier two-call reduction with the original operand strides.
func previousHalves(k int, a []float32, lda int, b, c []float32, ldc int) {
	h := k / 2
	kern4x16StoreAVX(h, &a[0], lda, &b[0], &c[0], ldc)
	kern4x16AVX(h, &a[h], lda, &b[16*h], &c[0], ldc)
}

func TestHalvesStoreParity(t *testing.T) {
	if !hasAVX2FMA {
		t.Skip("requires AVX2 and FMA")
	}
	rng := rand.New(rand.NewSource(42))
	for _, k := range []int{256, 258, 260, 262, 384, 576, 864, 1534, 1536, 2050} {
		lda, ldc := k+7, 27
		a, b := make([]float32, 3*lda+k), make([]float32, k*16)
		for _, x := range [][]float32{a, b} {
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
		}
		want, got := make([]float32, 4*ldc), make([]float32, 4*ldc)
		for i := range got {
			got[i] = math.Float32frombits(0x7fc00000)
			want[i] = got[i]
		}
		previousHalves(k, a, lda, b, want, ldc)
		halvesStoreAVX(k, &a[0], lda, &b[0], &got[0], ldc)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("k=%d index=%d got %g want %g", k, i, got[i], want[i])
			}
		}
	}
}

// TestPrefillStudy balances position within each measurement round. All three
// paths consume the same packed panels without timing allocation or packing.
func TestPrefillStudy(t *testing.T) {
	if !hasAVX2FMA || os.Getenv("GOONNX_PREFILL") == "" {
		t.Skip("requires AVX2/FMA and GOONNX_PREFILL=1")
	}
	orders := [][3]int{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}, {1, 0, 2}, {0, 2, 1}}
	for _, shape := range [][3]int{{64, 576, 576}, {64, 576, 1536}, {64, 384, 384}, {64, 384, 1536}, {24, 576, 864}} {
		m, n, k := shape[0], shape[1], shape[2]
		a, b, c := benchTensor(m, k).F, benchTensor(k, n).F, make([]float32, m*n)
		run := func(mode int) {
			for j := 0; j < n; j += 16 {
				panel := b[j*k:]
				for i := 0; i < m; i += 4 {
					x, y := a[i*k:], c[i*n+j:]
					switch mode {
					case 0:
						kern4x16StoreAVX(k, &x[0], k, &panel[0], &y[0], n)
					case 1:
						previousHalves(k, x, k, panel, y, n)
					case 2:
						halvesStoreAVX(k, &x[0], k, &panel[0], &y[0], n)
					}
				}
			}
		}
		for mode := range 3 {
			run(mode)
		}
		reps := max(2, 150000000/(m*n*k))
		for round := range 24 {
			var ns [3]int64
			for _, mode := range orders[round%len(orders)] {
				start := time.Now()
				for range reps {
					run(mode)
				}
				ns[mode] = time.Since(start).Nanoseconds() / int64(reps)
			}
			t.Logf("sample,%d,%d,%d,%d,%d,%d,%d", m, n, k, round, ns[0], ns[1], ns[2])
		}
	}
}

//go:build cacheexperiment

package goonnx

import (
	"fmt"
	"testing"
	"time"
)

// TestPackedPairs runs both schedules in the same process on the OCR
// projection and nearby row counts. Timings are diagnostic only.
func TestPackedPairs(t *testing.T) {
	const n, k, reps = 240, 120, 150
	fmt.Println("rows,round,base_ns,blocked_ns")
	for _, m := range []int{40, 32, 48} {
		a, b := benchTensor(m, k).F, benchTensor(k, n).F
		packed := packWeights(b, k, n, false)
		c := make([]float32, m*n)
		want := make([]float32, m*n)
		gemmScalar(m, n, k, a, b, want, false)
		run := func(blocked bool) {
			fn := dense
			if blocked {
				fn = blockedDense
			}
			fn(m, n, k, a, b, packed, c, nil)
		}
		for _, blocked := range []bool{false, true} {
			clear(c)
			run(blocked)
			checkKernel(t, c, want)
		}
		for r := 0; r < 24; r++ {
			var ns [2]int64
			for j := 0; j < 2; j++ {
				idx := (r + j) % 2
				run(idx == 1)
				start := time.Now()
				for i := 0; i < reps; i++ {
					run(idx == 1)
				}
				ns[idx] = time.Since(start).Nanoseconds() / reps
			}
			fmt.Printf("%d,%d,%d,%d\n", m, r, ns[0], ns[1])
		}
	}
}
func blockedDense(m, n, k int, a, b, packed, c []float32, epi rowEpi) {
	if packed == nil {
		gemmEpi(m, n, k, a, b, c, false, true, epi)
		return
	}
	if m == 0 {
		return
	}
	parallelFor(n/panelW, m*k*panelW/4+1, func(lo, hi int) {
		// Visit four adjacent panels per 16-row strip of A.
		for g := lo; g < hi; g += 4 {
			for i := 0; i < m; i += 16 {
				for j := g * panelW; j < min(g+4, hi)*panelW; j += panelW {
					storePanel(min(16, m-i), k, a[i*k:], packed[j*k:], c[i*n+j:], n)
				}
			}
		}
		if epi != nil {
			for i := 0; i < m; i++ {
				epi(i, lo*panelW, c[i*n+lo*panelW:i*n+hi*panelW])
			}
		}
	})
}

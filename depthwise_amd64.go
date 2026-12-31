//go:build !purego

package goonnx

import (
	"math"

	"golang.org/x/sys/cpu"
)

//go:noescape
func depth3AVX(x, w, out *float32, pitch, h, width, stepY, stepX int)

func depth3Scratch(p convParams) int {
	if !cpu.X86.HasAVX2 || p.KH != 3 || p.KW != 3 || p.dw != 1 || p.dh != 1 ||
		p.sw < 1 || p.sw > 2 || p.sh < 1 || p.sh > 2 || p.OW < 8 || p.H+p.pt+p.pb < 3 ||
		p.pl < 0 || p.pr < 0 || p.pt < 0 || p.pb < 0 || p.pl > 1 || p.pr > 1 || p.pt > 1 || p.pb > 1 {
		return 0
	}
	// Limit per-worker scratch. Stride two loads one extra (discarded)
	// lane at the end of the last row.
	size := (p.W + p.pl + p.pr) * (p.H + p.pt + p.pb)
	if size > 65536 {
		return 0
	}
	return size + 1
}

func depth3(p convParams, x, w, out, padded []float32) bool {
	// Match the general path's handling of zero weights and skipped borders.
	for _, v := range w {
		if v == 0 || math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			return false
		}
	}
	pitch := p.W + p.pl + p.pr
	if pitch == p.W {
		copy(padded[p.pt*pitch:], x)
	} else {
		for i := 0; i < p.H; i++ {
			copy(padded[(i+p.pt)*pitch+p.pl:][:p.W], x[i*p.W:][:p.W])
		}
	}
	_ = w[8]
	_ = out[p.OH*p.OW-1]
	_ = padded[((p.OH-1)*p.sh+2)*pitch+p.OW*p.sw+1]
	depth3AVX(&padded[0], &w[0], &out[0], pitch, p.OH, p.OW, p.sh*pitch, p.sw)
	return true
}

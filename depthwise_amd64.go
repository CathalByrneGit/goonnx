//go:build !purego

package goonnx

import (
	"math"

	"golang.org/x/sys/cpu"
)

//go:noescape
func depth3AVX(x, w, out *float32, pitch, h, width, stepY, stepX int)

//go:noescape
func depth5AVX(x, w, out *float32, pitch, h, width, stepY int)

func depthTileScratch(p convParams) int {
	if !cpu.X86.HasAVX2 || p.KH != p.KW || (p.KH != 3 && p.KH != 5) ||
		(p.KH == 5 && p.sw != 1) || p.dw != 1 || p.dh != 1 ||
		p.sw < 1 || p.sw > 2 || p.sh < 1 || p.sh > 2 || p.OW < 8 || p.OH < 1 || p.H+p.pt+p.pb < p.KH ||
		p.pl < 0 || p.pr < 0 || p.pt < 0 || p.pb < 0 || p.pl > p.KW/2 || p.pr > p.KW/2 || p.pt > p.KH/2 || p.pb > p.KH/2 {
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

func depthTile(p convParams, x, w, out, padded []float32) bool {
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
	_ = w[p.KH*p.KW-1]
	_ = out[p.OH*p.OW-1]
	if p.KH == 5 {
		_ = padded[((p.OH-1)*p.sh+4)*pitch+p.OW+3]
		depth5AVX(&padded[0], &w[0], &out[0], pitch, p.OH, p.OW, p.sh*pitch)
		return true
	}
	_ = padded[((p.OH-1)*p.sh+2)*pitch+p.OW*p.sw+1]
	depth3AVX(&padded[0], &w[0], &out[0], pitch, p.OH, p.OW, p.sh*pitch, p.sw)
	return true
}

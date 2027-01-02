//go:build amd64 && !purego

package goonnx

import "golang.org/x/sys/cpu"

//go:noescape
func nibbleDotAVX2(a *float32, w *byte, n int) float32

func nibbleDot(a []float32, w []byte) float32 {
	if cpu.X86.HasAVX2 && (len(a) == 32 || len(a) == 64) && len(w) == len(a)/2 {
		return nibbleDotAVX2(&a[0], &w[0], len(a))
	}
	return nibbleDotScalar(a, w)
}

//go:build arm64 && !purego

package goonnx

//go:noescape
func nibbleDotNEON(a *float32, w *byte, n int) float32

func nibbleDot(a []float32, w []byte) float32 {
	if (len(a) == 32 || len(a) == 64) && len(w) == len(a)/2 {
		return nibbleDotNEON(&a[0], &w[0], len(a))
	}
	return nibbleDotScalar(a, w)
}

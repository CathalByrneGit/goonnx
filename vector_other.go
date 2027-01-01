//go:build !amd64 || purego

package goonnx

func vectorRelu(dst, src []float32) int                                 { return 0 }
func vectorScale(x []float32, v float32) int                            { return 0 }
func vectorNorm(dst, src, scale, bias []float32, mean, inv float64) int { return 0 }
func vectorAxpy(dst, src []float32, a float32) int                      { return 0 }
func vectorBiasClip(x []float32, bias, lo, hi float32) int              { return 0 }

func depthTileScratch(p convParams) int                        { return 0 }
func depthTile(p convParams, x, w, out, padded []float32) bool { return false }

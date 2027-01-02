//go:build !amd64 || purego

package goonnx

func nibbleDot(a []float32, w []byte) float32 { return nibbleDotScalar(a, w) }

//go:build purego || (!amd64 && !arm64 && !(wasm && goexperiment.simd))

package goonnx

func nibbleDot(a []float32, w []byte) float32 { return nibbleDotScalar(a, w) }

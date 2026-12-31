//go:build purego || (!amd64 && !arm64)

package goonnx

func byteDotVector(a []byte, b []int8) (int, int32) { return 0, 0 }

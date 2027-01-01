//go:build !amd64 || purego

package goonnx

func bfVector(a, b []uint16) (int, float32) { return 0, 0 }

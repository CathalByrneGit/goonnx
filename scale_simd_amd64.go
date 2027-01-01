//go:build !purego && goexperiment.simd

package goonnx

import (
	"golang.org/x/sys/cpu"
	"simd/archsimd"
)

func vectorScale(x []float32, v float32) int {
	if !cpu.X86.HasAVX2 {
		return 0
	}
	s := archsimd.BroadcastFloat32x8(v)
	i := 0
	for ; i+8 <= len(x); i += 8 {
		archsimd.LoadFloat32x8Slice(x[i:]).Mul(s).StoreSlice(x[i:])
	}
	return i
}

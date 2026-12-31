//go:build !purego

package goonnx

import "golang.org/x/sys/cpu"

//go:noescape
func vnniDot(a *byte, b *int8, n int, s *[16]int32)
func byteDotVector(a []byte, b []int8) (int, int32) {
	n := len(a) &^ 63
	if n == 0 || !cpu.X86.HasAVX512VNNI {
		return 0, 0
	}
	_ = b[n-1]
	var lanes [16]int32
	vnniDot(&a[0], &b[0], n, &lanes)
	var sum int32
	for _, v := range lanes {
		sum += v
	}
	return n, sum
}

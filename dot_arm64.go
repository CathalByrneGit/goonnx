//go:build !purego

package goonnx

import "golang.org/x/sys/cpu"

//go:noescape
func armDot(a *byte, b *int8, n int, s *[4]int32)
func byteDotVector(a []byte, b []int8) (int, int32) {
	n := len(a) &^ 15
	if n == 0 || !cpu.ARM64.HasASIMDDP {
		return 0, 0
	}
	_ = b[n-1]
	var lanes [4]int32
	armDot(&a[0], &b[0], n, &lanes)
	return n, lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

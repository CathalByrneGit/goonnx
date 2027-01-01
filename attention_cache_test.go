package goonnx

import (
	"slices"
	"testing"
)

func causalNode() *node {
	return &node{outputs: []string{"y", "present"}, attrs: map[string]*attrProto{"num_heads": {I: 2}, "unidirectional": {I: 1}}}
}

func TestAttentionDecode(t *testing.T) {
	n := causalNode()
	x, w, b := benchTensor(1, 11, 16), benchTensor(16, 48), benchTensor(48)
	full, err := opAttention(n, []*Tensor{x, w, b})
	if err != nil {
		t.Fatal(err)
	}
	past := NewFloat(2, 1, 2, 0, 8)
	start := 0
	for _, end := range []int{4, 5, 8, 11} {
		before := slices.Clone(past.F)
		part := FromFloats(x.F[start*16:end*16], 1, end-start, 16)
		mask := NewInt(1, end-start, end)
		for i := range mask.I {
			mask.I[i] = 1
		}
		in := []*Tensor{part, w, b, mask, past}
		got, err := opAttention(n, in)
		if err != nil {
			t.Fatal(err)
		}
		checkKernel(t, got[0].F, full[0].F[start*16:end*16])
		if !equalShape(got[1].Shape, []int{2, 1, 2, end, 8}) {
			t.Fatal(got[1].Shape)
		}
		for i := range 4 {
			checkKernel(t, got[1].F[i*end*8:][:end*8], full[1].F[i*11*8:][:end*8])
		}
		// A read-only prefix must work even when present is omitted.
		readOnly := *n
		readOnly.outputs = []string{"y"}
		single, err := opAttention(&readOnly, in)
		if err != nil {
			t.Fatal(err)
		}
		checkKernel(t, single[0].F, got[0].F)
		if !slices.Equal(past.F, before) {
			t.Fatal("modified past")
		}
		past, start = got[1], end
	}
}

func TestAttentionInvalidCache(t *testing.T) {
	x, w := benchTensor(1, 1, 16), benchTensor(16, 48)
	for _, past := range []*Tensor{NewFloat(1), NewInt(2, 1, 2, 1, 8), NewFloat(2, 1, 1, 1, 8), NewFloat(2, 1, 2, 1, 7), {Shape: []int{2, 1, 2, 2, 8}}} {
		if _, err := opAttention(causalNode(), []*Tensor{x, w, nil, nil, past}); err == nil {
			t.Fatalf("accepted %v", past.Shape)
		}
	}
	for _, attr := range []string{"past_present_share_buffer", "do_rotary"} {
		n := causalNode()
		n.attrs[attr] = &attrProto{I: 1}
		if _, err := opAttention(n, []*Tensor{x, w}); err == nil {
			t.Fatal(attr)
		}
	}
}

func BenchmarkAttentionLastToken(b *testing.B) {
	n := causalNode()
	x, w := benchTensor(1, 128, 64), benchTensor(64, 192)
	first, err := opAttention(n, []*Tensor{FromFloats(x.F[:127*64], 1, 127, 64), w})
	if err != nil {
		b.Fatal(err)
	}
	last := FromFloats(x.F[127*64:], 1, 1, 64)
	for _, tc := range []struct {
		name string
		in   []*Tensor
	}{
		{"full", []*Tensor{x, w}},
		{"cached", []*Tensor{last, w, nil, nil, first[1]}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := opAttention(n, tc.in); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

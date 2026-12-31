package goonnx

import (
	"fmt"
	"slices"
	"testing"
)

func TestGQAChunks(t *testing.T) {
	n := &node{opset: 23, outputs: []string{"y", "pk", "pv"}, attrs: map[string]*attrProto{"q_num_heads": {I: 4}, "kv_num_heads": {I: 2}, "is_causal": {I: 1}}}
	inputs := []*Tensor{benchTensor(1, 9, 12), benchTensor(1, 9, 6), benchTensor(1, 9, 10)}
	full, err := opONNXAttention(n, inputs)
	if err != nil {
		t.Fatal(err)
	}
	var pk, pv *Tensor
	start := 0
	for _, end := range []int{3, 4, 8, 9} {
		var chunk []*Tensor
		for _, x := range inputs {
			w := x.Shape[2]
			chunk = append(chunk, &Tensor{DType: Float32, Shape: []int{1, end - start, w}, F: x.F[start*w : end*w]})
		}
		var oldK, oldV []float32
		if pk != nil {
			oldK = slices.Clone(pk.F)
			oldV = slices.Clone(pv.F)
		}
		got, err := opONNXAttention(n, append(chunk, nil, pk, pv))
		if err != nil {
			t.Fatal(err)
		}
		if pk != nil && (!slices.Equal(oldK, pk.F) || !slices.Equal(oldV, pv.F)) {
			t.Fatal("modified past")
		}
		checkKernel(t, got[0].F, full[0].F[start*20:end*20])
		pk, pv = got[1], got[2]
		if !equalShape(pk.Shape, []int{1, 2, end, 3}) || !equalShape(pv.Shape, []int{1, 2, end, 5}) {
			t.Fatal(pk.Shape, pv.Shape)
		}
		start = end
	}
	checkKernel(t, pk.F, full[1].F)
	checkKernel(t, pv.F, full[2].F)
}

func TestGQAMask(t *testing.T) {
	n := &node{opset: 24, outputs: []string{"y"}}
	q, k, v := benchTensor(1, 2, 2, 3), benchTensor(1, 1, 3, 3), benchTensor(1, 1, 3, 1)
	mask := &Tensor{DType: Bool, Shape: []int{2, 3}, I: []int64{0, 0, 0, 0, 1, 0}}
	got, err := opONNXAttention(n, []*Tensor{q, k, v, mask})
	if err != nil {
		t.Fatal(err)
	}
	checkKernel(t, got[0].F, []float32{0, v.F[1], 0, v.F[1]})
	for i, in := range [][]*Tensor{
		{q, k, v, nil, k}, {q, k, v, nil, k, k}, {q, k, v, benchTensor(2, 4)},
		{benchTensor(1, 3, 2, 3), benchTensor(1, 2, 3, 3), benchTensor(1, 2, 3, 1)},
		{q, k, benchTensor(1, 3, 1)},
	} {
		if _, err := opONNXAttention(n, in); err == nil {
			t.Errorf("accepted invalid case %d", i)
		}
	}
}

func BenchmarkGQADecode(b *testing.B) {
	n := &node{opset: 24, outputs: []string{"y", "pk", "pv"}, attrs: map[string]*attrProto{"is_causal": {I: 1}}}
	for _, heads := range []int{8, 2, 1} {
		b.Run(fmt.Sprintf("kv%d", heads), func(b *testing.B) {
			in := []*Tensor{benchTensor(1, 8, 1, 64), benchTensor(1, heads, 1, 64), benchTensor(1, heads, 1, 64), nil, benchTensor(1, heads, 1023, 64), benchTensor(1, heads, 1023, 64)}
			// Repeat the same head so all three workloads have identical outputs.
			for _, x := range in[1:] {
				if x != nil {
					w := len(x.F) / heads
					for h := 1; h < heads; h++ {
						copy(x.F[h*w:], x.F[:w])
					}
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := opONNXAttention(n, in); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

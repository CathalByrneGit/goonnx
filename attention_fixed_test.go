package goonnx

import (
	"fmt"
	"slices"
	"testing"
)

func fixedModel(width int, exposePast bool) *Model {
	n := causalNode()
	n.opType, n.domain, n.fn = "Attention", "com.microsoft", opAttention
	n.attrs["past_present_share_buffer"] = &attrProto{I: 1}
	n.inputs = []string{"x", "w", "", "", "past", "", "length"}
	m := &Model{Inputs: []IOInfo{{Name: "x"}, {Name: "past"}, {Name: "length"}}, Outputs: []IOInfo{{Name: "y"}, {Name: "present"}}, outNames: map[string]bool{"y": true, "present": true}, consts: map[string]*Tensor{"w": benchTensor(width, 3*width)}, nodes: []*node{n}}
	if exposePast {
		m.Outputs = append(m.Outputs, IOInfo{Name: "past"})
		m.outNames["past"] = true
	}
	m.prepare()
	m.computeLastUse()
	return m
}

func TestFixedKV(t *testing.T) {
	m := fixedModel(16, false)
	for stream := range 4 {
		t.Run(fmt.Sprint(stream), func(t *testing.T) {
			t.Parallel()
			past := NewFloat(2, 1, 2, 7, 8)
			x := benchTensor(1, 7, 16)
			x.F[0] += float32(stream)
			full, err := opAttention(causalNode(), []*Tensor{x, m.consts["w"]})
			if err != nil {
				t.Fatal(err)
			}
			start := 0
			for _, end := range []int{3, 4, 7} {
				in := map[string]*Tensor{"x": FromFloats(x.F[start*16:end*16], 1, end-start, 16), "past": past, "length": FromInts([]int64{int64(start)}, 1)}
				before := slices.Clone(past.F)
				owned, err := m.Run(in)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(past.F, before) || owned["present"] == past {
					t.Fatal("ordinary Run modified past")
				}
				got, err := m.RunWithKVCache(in)
				if err != nil {
					t.Fatal(err)
				}
				if got["present"] != past {
					t.Fatal("cache was reallocated")
				}
				checkKernel(t, got["y"].F, full[0].F[start*16:end*16])
				checkKernel(t, past.F, owned["present"].F)
				start = end
			}
			checkKernel(t, past.F, full[1].F)
		})
	}
}

func TestFixedKVBoundsAndAliases(t *testing.T) {
	m := fixedModel(16, false)
	past := benchTensor(2, 1, 2, 4, 8)
	before := slices.Clone(past.F)
	in := map[string]*Tensor{"x": benchTensor(1, 1, 16), "past": past}
	for _, length := range []*Tensor{NewFloat(1), NewInt(2), FromInts([]int64{-1}, 1), FromInts([]int64{4}, 1)} {
		in["length"] = length
		if _, err := m.RunWithKVCache(in); err == nil {
			t.Fatal("accepted invalid length")
		}
	}
	in["length"] = NewInt(1)
	for _, model := range []*Model{fixedModel(16, true), m} {
		if model == m {
			in["x"] = FromFloats(past.F[3:19], 1, 1, 16)
		}
		out, err := model.RunWithKVCache(in)
		if err != nil {
			t.Fatal(err)
		}
		if out["present"] == past || !slices.Equal(before, past.F) {
			t.Fatal("modified shared storage")
		}
	}
}

func BenchmarkFixedKV(b *testing.B) {
	m := fixedModel(64, false)
	for _, capacity := range []int{128, 2048, 8192} {
		feeds := map[string]*Tensor{"x": benchTensor(1, 1, 64), "past": benchTensor(2, 1, 2, capacity, 32), "length": FromInts([]int64{int64(capacity - 1)}, 1)}
		for _, reuse := range []bool{false, true} {
			run := m.Run
			if reuse {
				run = m.RunWithKVCache
			}
			b.Run(fmt.Sprintf("%d/reuse=%v", capacity, reuse), func(b *testing.B) {
				b.ReportAllocs()
				for range b.N {
					if _, err := run(feeds); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

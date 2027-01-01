package goonnx

import (
	"fmt"
	"testing"
)

func benchTensor(shape ...int) *Tensor {
	t := NewFloat(shape...)
	for i := range t.F {
		t.F[i] = float32(i%17-8) / 32
	}
	return t
}

func BenchmarkInference(b *testing.B) {
	for _, m := range []int{1, 4, 32, 128} {
		b.Run(fmt.Sprintf("MatMul%d", m), func(b *testing.B) {
			model := matmulAddModel(false)
			model.consts["W"] = benchTensor(768, 768)
			model.consts["b"] = benchTensor(768)
			model.fuse()
			model.prepare()
			model.computeLastUse()
			input := map[string]*Tensor{"X": benchTensor(m, 768)}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := model.Run(input); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	b.Run("Conv", func(b *testing.B) {
		p := convParams{N: 1, C: 32, Cg: 32, M: 64, H: 64, W: 64, OH: 64, OW: 64, KH: 3, KW: 3, sh: 1, sw: 1, dh: 1, dw: 1, pt: 1, pl: 1, pb: 1, pr: 1, group: 1}
		x, w, o := benchTensor(32, 64, 64), benchTensor(64, 32, 3, 3), NewFloat(64, 64, 64)
		b.ReportAllocs()
		for b.Loop() {
			convGemm(p, x.F, w.F, o.F, true, nil)
		}
	})
	b.Run("Attention", func(b *testing.B) {
		n := &node{opType: "Attention", domain: "com.microsoft", inputs: []string{"x", "w"}, attrs: map[string]*attrProto{"num_heads": {I: 4}}}
		x, w := benchTensor(1, 256, 256), benchTensor(256, 768)
		model := &Model{nodes: []*node{n}, consts: map[string]*Tensor{"w": w}}
		model.prepare()
		b.ReportAllocs()
		for b.Loop() {
			if _, err := opAttention(n, []*Tensor{x, w}); err != nil {
				b.Fatal(err)
			}
		}
	})
}

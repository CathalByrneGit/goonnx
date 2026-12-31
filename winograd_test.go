package goonnx

import "testing"

func TestWinograd(t *testing.T) {
	for _, size := range []int{1, 5, 32, 35} {
		p := convParams{N: 1, C: 7, Cg: 7, M: 9, H: size, W: size, OH: size, OW: size, KH: 3, KW: 3, sh: 1, sw: 1, dh: 1, dw: 1, pt: 1, pl: 1, pb: 1, pr: 1, group: 1}
		x, w := benchTensor(7, size, size), benchTensor(9, 7, 3, 3)
		got, want := NewFloat(9, size, size), NewFloat(9, size, size)
		epi := func(m int, row []float32) {
			for i := range row {
				row[i] += float32(m)
			}
		}
		convGemm(p, x.F, w.F, want.F, false, epi)
		winConv(p, x.F, winWeights(w.F), got.F, true, epi)
		checkKernel(t, got.F, want.F)
	}
}

func TestMatmulRelu(t *testing.T) {
	m := matmulAddModel(false)
	m.nodes[1].outputs = []string{"bias"}
	m.nodes = append(m.nodes, &node{opType: "Relu", inputs: []string{"bias"}, outputs: []string{"Y"}, fn: registry["Relu"]})
	m.computeLastUse()
	input := map[string]*Tensor{"X": benchTensor(2, 3, 4)}
	want, err := m.Run(input)
	if err != nil {
		t.Fatal(err)
	}
	m.fuse()
	m.prepare()
	m.computeLastUse()
	if len(m.nodes) != 1 {
		t.Fatal("missed fusion")
	}
	got, err := m.Run(input)
	if err != nil {
		t.Fatal(err)
	}
	checkKernel(t, got["Y"].F, want["Y"].F)
}

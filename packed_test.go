package goonnx

import (
	"math"
	"testing"
)

func checkKernel(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length %d want %d", len(got), len(want))
	}
	for i, v := range got {
		if diff := math.Abs(float64(v - want[i])); !(diff <= 1e-5) {
			t.Fatalf("[%d] got %g want %g", i, v, want[i])
		}
	}
}

func TestPreparedDense(t *testing.T) {
	for _, n := range []int{16, 31, 64, 80} {
		const k = 257
		w := benchTensor(k, n)
		for _, trans := range []bool{false, true} {
			b := w
			op := &node{opType: "Gemm", inputs: []string{"x", "w"}}
			if trans {
				b = FromFloats(transpose2D(w.F, k, n), n, k)
				op.attrs = map[string]*attrProto{"transB": {I: 1}}
			}
			model := Model{nodes: []*node{op}, consts: map[string]*Tensor{"w": b}}
			model.prepare()
			if (op.packed != nil) != (n%16 == 0) {
				t.Fatal("unexpected packing")
			}
			for _, m := range []int{1, 2, 3, 4, 7, 32} {
				a := benchTensor(m, k)
				want := make([]float32, m*n)
				gemmScalar(m, n, k, a.F, w.F, want, false)
				got, err := opGemm(op, []*Tensor{a, b})
				if err != nil {
					t.Fatal(err)
				}
				checkKernel(t, got[0].F, want)
				raw := make([]float32, len(want))
				sgemm(m, n, k, a.F, w.F, raw, false)
				checkKernel(t, raw, want)
			}
		}
	}
}

func TestPackedBias(t *testing.T) {
	model := matmulAddModel(false)
	w, b := benchTensor(128, 128), benchTensor(128)
	model.consts["W"], model.consts["b"] = w, b
	model.fuse()
	model.prepare()
	model.computeLastUse()
	if len(model.nodes) != 1 || model.nodes[0].packed == nil {
		t.Fatal("expected packed fused MatMul")
	}
	x := benchTensor(2, 7, 128)
	want := make([]float32, 14*128)
	gemmScalar(14, 128, 128, x.F, w.F, want, false)
	for i := range want {
		want[i] += b.F[i%128]
	}
	for range 4 {
		t.Run("shared", func(t *testing.T) {
			t.Parallel()
			got, err := model.Run(map[string]*Tensor{"X": x})
			if err != nil {
				t.Fatal(err)
			}
			checkKernel(t, got["Y"].F, want)
		})
	}
}

func TestConvPanels(t *testing.T) {
	for _, width := range []int{16, 17, 23, 28, 31, 32, 33, 56} {
		spatial := width * 5
		p := convParams{N: 1, C: 5, Cg: 5, M: 7, H: 9, W: width, OH: 5, OW: width, KH: 3, KW: 3, sh: 2, sw: 1, dh: 1, dw: 2, pt: 1, pl: 2, pb: 1, pr: 2, group: 1}
		x, w := benchTensor(5, 9, width), benchTensor(7, 5, 3, 3)
		col := make([]float32, 45*spatial)
		im2col(p, x.F, col, 0, spatial)
		want, got := make([]float32, 7*spatial), make([]float32, 7*spatial)
		gemmScalar(7, spatial, 45, w.F, col, want, false)
		convPanels(p, x.F, w.F, got, true, func(i, j int, row []float32) {
			for l := range row {
				row[l] += float32(i + j + l)
			}
		})
		for i := range want {
			want[i] += float32(i/spatial + i%spatial)
		}
		checkKernel(t, got, want)
	}
}

func TestAttentionTiles(t *testing.T) {
	const s, d, h = 64, 32, 96
	qkv := benchTensor(s, 3*h).F[d:]
	out, want := make([]float32, s*h), make([]float32, s*h)
	mask := func(q, k int) float32 {
		if k > q {
			return -10000
		}
		return 0
	}
	attentionTiles(s, d, h, qkv, out, make([]float64, s), 0.125, mask)
	for q := range s {
		sum := 0.0
		for k := 0; k <= q; k++ {
			var dot float32
			for i := range d {
				dot += qkv[q*3*h+i] * qkv[k*3*h+h+i]
			}
			v := math.Exp(float64(dot) * 0.125)
			sum += v
			for i := range d {
				want[q*h+i] += float32(v) * qkv[k*3*h+2*h+i]
			}
		}
		for i := range d {
			want[q*h+i] /= float32(sum)
		}
	}
	checkKernel(t, out, want)
}

func TestShortConv(t *testing.T) {
	for _, width := range []int{1, 2, 5, 15, 16} {
		// Stride two, dilation two, symmetric padding, odd output channel count.
		w, b := benchTensor(35, 64, 3), benchTensor(35)
		x := benchTensor(2, 64, 2*width-1)
		n := &node{opType: "Conv", inputs: []string{"x", "w", "b"}, attrs: map[string]*attrProto{
			"pads": {Ints: []int64{2, 2}}, "strides": {Ints: []int64{2}}, "dilations": {Ints: []int64{2}}}}
		in := []*Tensor{x, w, b}
		want, err := opConv(n, in)
		if err != nil {
			t.Fatal(err)
		}
		model := Model{consts: map[string]*Tensor{"w": w}, nodes: []*node{n}}
		model.prepare()
		if SIMD() != "generic" && len(n.packed) != 48*64*3 {
			t.Fatal("missing padded panels")
		}
		// Exercise the arithmetic with the generic kernel as well.
		n.packed = packWeights(w.F, 64*3, 35, true)
		got, err := opConv(n, in)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(got[0].Shape, []int{2, 35, width}) {
			t.Fatal(got[0].Shape)
		}
		checkKernel(t, got[0].F, want[0].F)
	}
}

func TestNestedBranchPacking(t *testing.T) {
	w := benchTensor(64, 128)
	first := &node{opType: "Gemm", inputs: []string{"x", "w"}}
	second := &node{opType: "MatMul", inputs: []string{"x", "w"}}
	dynamic := &node{opType: "MatMul", inputs: []string{"x", "dynamic"}}
	nested := &node{opType: "If", aux: &[2]branch{{nodes: []*node{second}}, {nodes: []*node{dynamic}}}}
	root := &node{opType: "If", aux: &[2]branch{{nodes: []*node{first}}, {nodes: []*node{nested}}}}
	m := Model{nodes: []*node{root}, consts: map[string]*Tensor{"w": w}}
	m.prepare()
	if len(first.packed) == 0 || len(second.packed) == 0 || &first.packed[0] != &second.packed[0] || dynamic.packed != nil {
		t.Fatal("unexpected branch packing")
	}
}

// Cross both row and column block boundaries. Adding an index-dependent
// epilogue catches skipped, repeated and incorrectly offset tiles.
func TestDenseTraversal(t *testing.T) {
	const k = 129
	for _, shape := range [][2]int{{17, 65}, {17, 80}, {35, 127}, {35, 144}} {
		m, n := shape[0], shape[1]
		a, w := benchTensor(m, k).F, benchTensor(k, n).F
		want := make([]float32, m*n)
		gemmScalar(m, n, k, a, w, want, false)
		for i := range want {
			want[i] += float32(i + 1)
		}
		epi := func(row, col int, x []float32) {
			for i := range x {
				x[i] += float32(row*n + col + i + 1)
			}
		}
		got := make([]float32, m*n)
		dense(m, n, k, a, w, nil, got, epi)
		checkKernel(t, got, want)
		if n%panelW == 0 {
			clear(got)
			dense(m, n, k, a, w, packWeights(w, k, n, false), got, epi)
			checkKernel(t, got, want)
		}
		for i := range got {
			got[i] = 1
			want[i]++
		}
		gemmEpi(m, n, k, a, w, got, true, true, epi)
		checkKernel(t, got, want)
	}
}

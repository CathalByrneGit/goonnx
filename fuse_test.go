package goonnx

import "testing"

// matmulAddModel is X[2,3,4] x W[4,5] + b[5], with the bias as Add's first
// or second input.
func matmulAddModel(biasFirst bool) *Model {
	w, b := NewFloat(4, 5), NewFloat(5)
	for i := range w.F {
		w.F[i] = float32(i%7)*0.37 - 1.1
	}
	for i := range b.F {
		b.F[i] = float32(i)*0.21 - 0.3
	}
	add := []string{"mm", "b"}
	if biasFirst {
		add = []string{"b", "mm"}
	}
	m := &Model{
		Inputs:   []IOInfo{{Name: "X"}},
		Outputs:  []IOInfo{{Name: "Y"}},
		consts:   map[string]*Tensor{"W": w, "b": b},
		outNames: map[string]bool{"Y": true},
		nodes: []*node{
			{name: "mm", opType: "MatMul", inputs: []string{"X", "W"}, outputs: []string{"mm"}, fn: registry["MatMul"]},
			{name: "add", opType: "Add", inputs: add, outputs: []string{"Y"}, fn: registry["Add"]},
		},
	}
	return m
}

func TestFuseMatMulAdd(t *testing.T) {
	x := NewFloat(2, 3, 4)
	for i := range x.F {
		x.F[i] = float32(i%5)*0.53 - 0.9
	}
	for _, first := range []bool{false, true} {
		plain := matmulAddModel(first)
		plain.computeLastUse()
		want, err := plain.Run(map[string]*Tensor{"X": x})
		if err != nil {
			t.Fatal(err)
		}
		fused := matmulAddModel(first)
		fused.fuse()
		fused.computeLastUse()
		if fused.NodeCount() != 1 {
			t.Fatalf("bias first %v: %d nodes after fusing, want 1", first, fused.NodeCount())
		}
		got, err := fused.Run(map[string]*Tensor{"X": x})
		if err != nil {
			t.Fatal(err)
		}
		g, w := got["Y"], want["Y"]
		if !equalShape(g.Shape, w.Shape) {
			t.Fatalf("shape %v, want %v", g.Shape, w.Shape)
		}
		for i := range w.F {
			if g.F[i] != w.F[i] {
				t.Fatalf("bias first %v: Y[%d] = %v, want %v exactly", first, i, g.F[i], w.F[i])
			}
		}
	}
}

// TestConvBatchParallel checks that a batch large enough to be split across
// threads by item gives exactly what each item gives alone.
func TestConvBatchParallel(t *testing.T) {
	N := max(8, threads())
	conv := registry["Conv"]
	for _, ws := range [][]int{{6, 5, 1, 1}, {6, 5, 3, 3}, {5, 1, 3, 3}} { // pointwise, im2col, depthwise
		C := 5
		w := NewFloat(ws...)
		for i := range w.F {
			w.F[i] = float32(i%11)*0.13 - 0.6
		}
		b := NewFloat(ws[0])
		for i := range b.F {
			b.F[i] = float32(i) * 0.1
		}
		n := &node{opType: "Conv", attrs: map[string]*attrProto{}}
		if ws[1] == 1 {
			n.attrs["group"] = &attrProto{I: int64(C)}
		}
		if ws[2] == 3 {
			n.attrs["pads"] = &attrProto{Ints: []int64{1, 1, 1, 1}}
		}
		x := NewFloat(N, C, 9, 37)
		for i := range x.F {
			x.F[i] = float32(i%13)*0.07 - 0.4
		}
		all, err := conv(n, []*Tensor{x, w, b})
		if err != nil {
			t.Fatal(err)
		}
		per := C * 9 * 37
		for k := 0; k < N; k++ {
			xi := FromFloats(x.F[k*per:(k+1)*per], 1, C, 9, 37)
			one, err := conv(n, []*Tensor{xi, w, b})
			if err != nil {
				t.Fatal(err)
			}
			o := len(one[0].F)
			for i, v := range one[0].F {
				if all[0].F[k*o+i] != v {
					t.Fatalf("w %v item %d [%d]: batch %v, alone %v", ws, k, i, all[0].F[k*o+i], v)
				}
			}
		}
	}
}

// convActModel is Conv(X, W, b) then Mul by a per-channel constant then Relu.
func convActModel(ws []int, attrs map[string]*attrProto) *Model {
	w, b, s := NewFloat(ws...), NewFloat(ws[0]), NewFloat(ws[0], 1, 1)
	for i := range w.F {
		w.F[i] = float32(i%11)*0.13 - 0.6
	}
	for i := range b.F {
		b.F[i] = float32(i)*0.1 - 0.2
		s.F[i] = float32(i%3)*0.5 + 0.25
	}
	return &Model{
		Inputs:   []IOInfo{{Name: "X"}},
		Outputs:  []IOInfo{{Name: "Y"}},
		consts:   map[string]*Tensor{"W": w, "b": b, "s": s},
		outNames: map[string]bool{"Y": true},
		nodes: []*node{
			{name: "conv", opType: "Conv", inputs: []string{"X", "W", "b"}, outputs: []string{"c"}, attrs: attrs, fn: registry["Conv"]},
			{name: "mul", opType: "Mul", inputs: []string{"c", "s"}, outputs: []string{"m"}, fn: registry["Mul"]},
			{name: "relu", opType: "Relu", inputs: []string{"m"}, outputs: []string{"Y"}, fn: registry["Relu"]},
		},
	}
}

// TestConvFusedEpilogue checks that the bias and fused steps applied inside
// each conv path give what a separate pass over the output would.
func TestConvFusedEpilogue(t *testing.T) {
	pads := map[string]*attrProto{"pads": {Ints: []int64{1, 1, 1, 1}}}
	cases := []struct {
		name  string
		w     []int
		attrs map[string]*attrProto
		h, wd int
	}{
		{"pointwise", []int{6, 5, 1, 1}, map[string]*attrProto{}, 9, 37},
		{"im2col", []int{6, 5, 3, 3}, pads, 9, 37},
		{"im2col blocked", []int{6, 5, 3, 3}, pads, 64, convColBlock * threads() / 16},
		{"depthwise", []int{5, 1, 3, 3}, map[string]*attrProto{"pads": pads["pads"], "group": {I: 5}}, 9, 37},
	}
	for _, c := range cases {
		for _, n := range []int{1, max(8, threads())} {
			x := NewFloat(n, 5, c.h, c.wd)
			for i := range x.F {
				x.F[i] = float32(i%13)*0.07 - 0.4
			}
			plain := convActModel(c.w, c.attrs)
			plain.computeLastUse()
			want, err := plain.Run(map[string]*Tensor{"X": x})
			if err != nil {
				t.Fatal(err)
			}
			fused := convActModel(c.w, c.attrs)
			fused.fuse()
			fused.computeLastUse()
			if fused.NodeCount() != 1 {
				t.Fatalf("%s: %d nodes after fusing", c.name, fused.NodeCount())
			}
			got, err := fused.Run(map[string]*Tensor{"X": x})
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range want["Y"].F {
				if d := got["Y"].F[i] - v; d > 1e-6 || d < -1e-6 {
					t.Fatalf("%s N=%d: Y[%d] = %v, want %v", c.name, n, i, got["Y"].F[i], v)
				}
			}
		}
	}
}

// qdqModel is Q(X) -> DQ -> Y, the pair QDQ models put after each layer, with
// the pair's zero point of type dt.
func qdqModel(dt int64, zero int64) *Model {
	s := FromFloats([]float32{0.25}, 1)
	z := NewInt(1)
	z.I[0] = zero
	return &Model{
		Inputs:   []IOInfo{{Name: "X"}},
		Outputs:  []IOInfo{{Name: "Y"}},
		consts:   map[string]*Tensor{"s": s, "z": z},
		outNames: map[string]bool{"Y": true},
		nodes: []*node{
			{name: "q", opType: "QuantizeLinear", inputs: []string{"X", "s", "z"}, outputs: []string{"q"}, fn: registry["QuantizeLinear"], aux: dt},
			{name: "dq", opType: "DequantizeLinear", inputs: []string{"q", "s", "z"}, outputs: []string{"Y"}, fn: registry["DequantizeLinear"]},
		},
	}
}

func TestFuseQuantizeDequantize(t *testing.T) {
	x := NewFloat(70000)
	for i := range x.F {
		x.F[i] = float32(i%2001-1000) * 0.125 // ties and both ends of the range
	}
	for _, c := range []struct{ dt, zero int64 }{{dtUint8, 0}, {dtUint8, 130}, {dtInt8, -7}} {
		plain := qdqModel(c.dt, c.zero)
		plain.computeLastUse()
		want, err := plain.Run(map[string]*Tensor{"X": x})
		if err != nil {
			t.Fatal(err)
		}
		fused := qdqModel(c.dt, c.zero)
		fused.fuse()
		fused.computeLastUse()
		if fused.NodeCount() != 1 {
			t.Fatalf("%d nodes after fusing, want 1", fused.NodeCount())
		}
		got, err := fused.Run(map[string]*Tensor{"X": x})
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.F {
			if got["Y"].F[i] != want["Y"].F[i] {
				t.Fatalf("zero %d: Y[%d] = %v, want %v (x = %v)", c.zero, i, got["Y"].F[i], want["Y"].F[i], x.F[i])
			}
		}
	}
}

func TestConvSwish(t *testing.T) {
	m := convActModel([]int{5, 1, 3, 3}, map[string]*attrProto{"group": {I: 5}})
	m.nodes = m.nodes[:1]
	for k, v := range map[string]float32{"three": 3, "six": 6, "zero": 0} {
		m.consts[k] = FromFloats([]float32{v})
	}
	add := func(op, out string, in ...string) {
		m.nodes = append(m.nodes, &node{opType: op, fn: registry[op], inputs: in, outputs: []string{out}, opset: 13})
	}
	add("Add", "a", "three", "c")
	add("Clip", "b1", "a", "zero", "six")
	add("Mul", "d", "b1", "c")
	add("Div", "Y", "d", "six")
	m.computeLastUse()
	input := map[string]*Tensor{"X": benchTensor(1, 5, 12, 43)}
	want, err := m.Run(input)
	if err != nil {
		t.Fatal(err)
	}
	m.outNames["a"] = true
	if m.fuseConvSwish() {
		t.Fatal("removed visible intermediate")
	}
	delete(m.outNames, "a")
	m.fuse()
	m.computeLastUse()
	if len(m.nodes) != 1 {
		t.Fatal("missed swish")
	}
	got, err := m.Run(input)
	if err != nil {
		t.Fatal(err)
	}
	checkKernel(t, got["Y"].F, want["Y"].F)
}

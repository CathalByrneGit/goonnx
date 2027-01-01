package goonnx

import "testing"

func TestExclusiveWeights(t *testing.T) {
	mm := &nodeProto{OpType: "MatMulInteger", Inputs: []string{"x", "w"}}
	g := &graphProto{Initializers: []*tensorProto{{Name: "w", DataType: dtUint8}}, Nodes: []*nodeProto{mm, mm}}
	if exclusiveWeights(g)["w"] != byteMatrix {
		t.Fatal("shared matrix was not eligible")
	}
	for _, other := range []*nodeProto{
		{OpType: "Identity", Inputs: []string{"w"}},
		{OpType: "ConvInteger", Inputs: []string{"x", "w"}},
		{OpType: "MatMulInteger", Inputs: []string{"w", "x"}},
		{OpType: "If", Inputs: []string{"condition"}},
	} {
		g.Nodes = []*nodeProto{mm, other, mm}
		if exclusiveWeights(g)["w"] != keepTensor {
			t.Fatalf("missed %s use", other.OpType)
		}
	}
	g.Nodes = []*nodeProto{mm}
	g.Outputs = []*valueInfo{{Name: "w"}}
	if exclusiveWeights(g)["w"] != keepTensor {
		t.Fatal("graph output compacted")
	}
}

func TestSharedByteWeight(t *testing.T) {
	w := FromInts([]int64{0, 255, 1, 128}, 2, 2)
	p, ok := compactInitializer(w, byteMatrix)
	if !ok || w.I != nil {
		t.Fatal("expanded weights retained")
	}
	nodes := []*node{{opType: "MatMulInteger", inputs: []string{"x", "w"}}, {opType: "QLinearMatMul", inputs: []string{"x", "s", "z", "w"}}}
	attachWeights(nodes, map[string]compactWeight{"w": p})
	if nodes[0].bytes != nodes[1].bytes {
		t.Fatal("duplicated packed weights")
	}
	result, err := integerOp(nodes[0], []*Tensor{FromInts([]int64{2, 3}, 1, 2), w})
	if err != nil {
		t.Fatal(err)
	}
	if y := result[0].I; y[0] != 3 || y[1] != 894 {
		t.Fatal(y)
	}
}

func TestCompactNibbles(t *testing.T) {
	const cols = 256
	w := NewInt(cols, 1, 8)
	for i := range w.I {
		w.I[i] = int64(i / 8)
	}
	p, ok := compactInitializer(w, packedNibbles)
	if !ok || w.I != nil || len(p.nibbles) != cols*8 {
		t.Fatal("wrong packed storage")
	}
	x := FromFloats([]float32{1, 16}, 1, 2)
	sc, z := NewFloat(cols), NewInt(cols)
	for i := range sc.F {
		sc.F[i] = 1
	}
	n := &node{aux: p.nibbles, attrs: map[string]*attrProto{"K": {I: 2}, "N": {I: cols}, "block_size": {I: 16}}}
	for zero := range 16 {
		for j := range z.I {
			z.I[j] = int64(zero)
		}
		for _, strategy := range []string{"", "lut"} {
			n.strategy = strategy
			y, err := matmulNBits(n, []*Tensor{x, w, sc, z})
			if err != nil {
				t.Fatal(err)
			}
			for j, v := range y[0].F {
				if want := float32(j - 17*zero); v != want {
					t.Fatalf("byte %d zero %d strategy %q got %g want %g", j, zero, strategy, v, want)
				}
			}
		}
	}
}

func TestDetachTensorAttributes(t *testing.T) {
	source := []byte{1, 2, 3, 4}
	makeNode := func(raw []byte) *node {
		return &node{attrs: map[string]*attrProto{"value": {T: &tensorProto{RawData: raw}}}}
	}
	outer, inner := makeNode(source[:1]), makeNode(source[1:2])
	branchNode := &node{aux: &[2]branch{{nodes: []*node{inner}}, {}}}
	detachTensorAttributes([]*node{outer, branchNode})
	clear(source)
	if outer.attrs["value"].T.RawData[0] != 1 || inner.attrs["value"].T.RawData[0] != 2 {
		t.Fatal("tensor attribute still aliases model bytes")
	}
}

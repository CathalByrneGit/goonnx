package goonnx

// Only replace an initializer when every consumer uses the same packed
// layout. Keep public outputs, mixed-use tensors and branch captures intact.
type weightLayout uint8

const (
	keepTensor weightLayout = iota
	byteMatrix
	byteConv
	packedNibbles
)

func exclusiveWeights(g *graphProto) map[string]weightLayout {
	var layouts map[string]weightLayout
	for _, init := range g.Initializers {
		if init.DataType == dtUint8 || init.DataType == dtInt8 {
			layouts = make(map[string]weightLayout)
			break
		}
	}
	if layouts == nil {
		return nil
	}
	for _, n := range g.Nodes {
		// Nested graphs may capture outer values without an explicit input.
		if n.OpType == "If" {
			return nil
		}
		for i, name := range n.Inputs {
			if name == "" {
				continue
			}
			layout := keepTensor
			switch n.OpType {
			case "MatMulNBits":
				if i == 1 && n.Domain == "com.microsoft" {
					layout = packedNibbles
				}
			case "MatMulInteger", "ConvInteger", "QLinearMatMul", "QLinearConv":
				conv, _, wi := integerLayout(n.OpType)
				if i == wi {
					layout = byteMatrix
					if conv {
						layout = byteConv
					}
				}
			}
			if old, ok := layouts[name]; ok && old != layout {
				layout = keepTensor
			}
			layouts[name] = layout
		}
	}
	for _, o := range g.Outputs {
		delete(layouts, o.Name)
	}
	return layouts
}

type compactWeight struct {
	bytes   *byteWeights
	nibbles []byte
}

// Replace only private storage. The execution plan still needs a tensor
// descriptor for the input slot and the original convolution geometry.
func compactInitializer(t *Tensor, layout weightLayout) (compactWeight, bool) {
	var p compactWeight
	if t.DType != Int64 || len(t.I) == 0 {
		return p, false
	}
	switch layout {
	case packedNibbles:
		p.nibbles = make([]byte, len(t.I))
		for i, v := range t.I {
			if v < 0 || v > 255 {
				return compactWeight{}, false
			}
			p.nibbles[i] = byte(v)
		}
	case byteConv, byteMatrix:
		var err error
		p.bytes, err = packBytes(t, layout == byteConv)
		if err != nil {
			return compactWeight{}, false
		}
	default:
		return p, false
	}
	t.I = nil
	return p, true
}

func attachWeights(nodes []*node, weights map[string]compactWeight) {
	if len(weights) == 0 {
		return
	}
	for _, n := range nodes {
		_, _, wi := integerLayout(n.opType)
		if len(n.inputs) <= wi {
			continue
		}
		if p, ok := weights[n.inputs[wi]]; ok {
			if p.bytes != nil {
				n.bytes = p.bytes
			} else {
				n.aux = p.nibbles
			}
		}
	}
}

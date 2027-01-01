package goonnx

import (
	"fmt"
	"math"
)

// fuse applies graph-level optimisations:
//   - Conv followed by BatchNormalization -> Conv with folded weights
//   - Conv followed by an elementwise activation -> Conv with fused activation
//   - MatMul followed by Add of a bias -> MatMul with the bias added in place
//   - QuantizeLinear followed by DequantizeLinear -> one rounding in float
func (m *Model) fuse() {
	m.fuseErfGelu()
	for changed := true; changed; {
		changed = m.fuseConvBN() || m.fuseConvAct() || m.fuseConvSwish() || m.fuseMatMulAdd() || m.fuseQuantDequant()
	}
}

func (m *Model) producerIndex() map[string]int {
	p := map[string]int{}
	for i, n := range m.nodes {
		for _, o := range n.outputs {
			p[o] = i
		}
	}
	return p
}

func (m *Model) removeNode(i int) {
	m.nodes = append(m.nodes[:i], m.nodes[i+1:]...)
}

func (m *Model) fuseConvBN() bool {
	cons := m.consumers()
	prod := m.producerIndex()
	for bi, bn := range m.nodes {
		if bn.opType != "BatchNormalization" || len(bn.outputs) != 1 && bn.outputs[1] != "" {
			continue
		}
		ci, ok := prod[bn.inputs[0]]
		if !ok {
			continue
		}
		conv := m.nodes[ci]
		if conv.opType != "Conv" || cons[conv.outputs[0]] != 1 || conv.aux != nil {
			continue
		}
		w, ok := m.consts[conv.inputs[1]]
		if !ok {
			continue
		}
		var params [4]*Tensor
		allConst := true
		for k := 0; k < 4; k++ {
			if params[k], ok = m.consts[bn.inputs[k+1]]; !ok {
				allConst = false
			}
		}
		if !allConst {
			continue
		}
		scale, beta, mean, vr := params[0].F, params[1].F, params[2].F, params[3].F
		eps := bn.attrFloat("epsilon", 1e-5)
		M := w.Shape[0]
		per := w.Len() / M
		nw := w.Clone()
		nb := make([]float32, M)
		var oldB []float32
		if len(conv.inputs) > 2 && conv.inputs[2] != "" {
			oldB = m.consts[conv.inputs[2]].F
		}
		for o := 0; o < M; o++ {
			s := scale[o] / float32(math.Sqrt(float64(vr[o]+eps)))
			for i := o * per; i < (o+1)*per; i++ {
				nw.F[i] *= s
			}
			b := float32(0)
			if oldB != nil {
				b = oldB[o]
			}
			nb[o] = (b-mean[o])*s + beta[o]
		}
		wName := conv.outputs[0] + "::fused_w"
		bName := conv.outputs[0] + "::fused_b"
		m.consts[wName] = nw
		m.consts[bName] = FromFloats(nb, M)
		conv.inputs = []string{conv.inputs[0], wName, bName}
		conv.outputs = []string{bn.outputs[0]}
		m.removeNode(bi)
		return true
	}
	return false
}

// constChannelVec returns the per-channel (or scalar) values of a constant
// that broadcasts against a conv output [N,M,H,W] only along the channel axis.
func constChannelVec(t *Tensor, M int) ([]float32, bool) {
	if t == nil || t.DType != Float32 {
		return nil, false
	}
	if t.Len() == 1 {
		return t.F, true
	}
	if t.Len() != M {
		return nil, false
	}
	// accept [M,1,1], [1,M,1,1]
	sh := t.Shape
	for len(sh) > 0 && sh[0] == 1 && len(sh) > 3 {
		sh = sh[1:]
	}
	if len(sh) == 3 && sh[0] == M && sh[1] == 1 && sh[2] == 1 {
		return t.F, true
	}
	return nil, false
}

func (m *Model) fuseConvAct() bool {
	cons := m.consumers()
	prod := m.producerIndex()
	for ai, an := range m.nodes {
		var act activation
		var isAct bool
		switch an.opType {
		case "Relu":
			act, isAct = activation{kind: actRelu}, true
		case "Sigmoid":
			act, isAct = activation{kind: actSigmoid}, true
		case "HardSwish":
			act, isAct = activation{kind: actHardSwish}, true
		case "HardSigmoid":
			act, isAct = activation{kind: actHardSigmoid, a: an.attrFloat("alpha", 0.2), b: an.attrFloat("beta", 0.5)}, true
		case "LeakyRelu":
			act, isAct = activation{kind: actLeakyRelu, a: an.attrFloat("alpha", 0.01)}, true
		case "Clip":
			lo, hi := float32(math.Inf(-1)), float32(math.Inf(1))
			if an.opset < 11 {
				lo, hi = an.attrFloat("min", lo), an.attrFloat("max", hi)
			} else {
				ok := true
				if len(an.inputs) > 1 && an.inputs[1] != "" {
					t, c := m.consts[an.inputs[1]]
					ok = ok && c
					if c {
						lo = t.AsFloat()[0]
					}
				}
				if len(an.inputs) > 2 && an.inputs[2] != "" {
					t, c := m.consts[an.inputs[2]]
					ok = ok && c
					if c {
						hi = t.AsFloat()[0]
					}
				}
				if !ok {
					continue
				}
			}
			act, isAct = activation{kind: actClip, a: lo, b: hi}, true
		case "Add", "Mul", "Sub", "Div":
		default:
			continue
		}
		// Single-use MatMul output can apply the activation after its optional bias.
		if isAct && len(an.inputs) > 0 && cons[an.inputs[0]] == 1 {
			if pi, ok := prod[an.inputs[0]]; ok && m.nodes[pi].opType == "MatMul" && !m.nodes[pi].bf16 {
				mm := m.nodes[pi]
				aux, _ := mm.aux.(*matmulAux)
				if aux == nil {
					aux = &matmulAux{}
				}
				if aux.act.kind == actNone {
					aux.act = act
					mm.aux = aux
					mm.outputs = an.outputs
					m.removeNode(ai)
					return true
				}
			}
		}
		// locate the conv input
		convIn, constIn := -1, -1
		for k, in := range an.inputs {
			if pi, ok := prod[in]; ok && m.nodes[pi].opType == "Conv" && cons[in] == 1 {
				convIn = k
			} else if _, ok := m.consts[in]; ok {
				constIn = k
			}
		}
		if convIn < 0 || (!isAct && constIn < 0) {
			continue
		}
		conv := m.nodes[prod[an.inputs[convIn]]]
		w, ok := m.consts[conv.inputs[1]]
		if !ok {
			continue
		}
		M := w.Shape[0]
		aux, _ := conv.aux.(*convAux)
		if aux == nil {
			aux = &convAux{}
		}
		if isAct {
			aux.steps = append(aux.steps, epiStep{act: act})
		} else {
			vec, ok := constChannelVec(m.consts[an.inputs[constIn]], M)
			if !ok {
				continue
			}
			scale, shift := []float32{1}, []float32{0}
			switch an.opType {
			case "Add":
				shift = vec
			case "Mul":
				scale = vec
			case "Sub":
				if convIn != 0 {
					continue // c - conv: skip (rare)
				}
				shift = make([]float32, len(vec))
				for i, v := range vec {
					shift[i] = -v
				}
			case "Div":
				if convIn != 0 {
					continue
				}
				scale = make([]float32, len(vec))
				for i, v := range vec {
					scale[i] = 1 / v
				}
			}
			if len(aux.steps) == 0 {
				m.foldAffineIntoConv(conv, scale, shift)
			} else if last := &aux.steps[len(aux.steps)-1]; last.act.kind == actNone {
				last.compose(scale, shift, M)
			} else {
				st := epiStep{}
				st.compose(scale, shift, M)
				aux.steps = append(aux.steps, st)
			}
		}
		if len(aux.steps) > 0 {
			conv.aux = aux
		}
		conv.outputs = []string{an.outputs[0]}
		m.removeNode(ai)
		return true
	}
	return false
}

// foldAffineIntoConv rewrites W' = W*scale, b' = b*scale + shift.
func (m *Model) foldAffineIntoConv(conv *node, scale, shift []float32) {
	w := m.consts[conv.inputs[1]]
	M := w.Shape[0]
	per := w.Len() / M
	nw := w.Clone()
	nb := make([]float32, M)
	if len(conv.inputs) > 2 && conv.inputs[2] != "" {
		copy(nb, m.consts[conv.inputs[2]].F)
	}
	at := func(v []float32, i int) float32 {
		if len(v) == 1 {
			return v[0]
		}
		return v[i]
	}
	for o := 0; o < M; o++ {
		s := at(scale, o)
		if s != 1 {
			for i := o * per; i < (o+1)*per; i++ {
				nw.F[i] *= s
			}
		}
		nb[o] = nb[o]*s + at(shift, o)
	}
	m.fuseSeq++
	wName := fmt.Sprintf("%s::w%d", conv.outputs[0], m.fuseSeq)
	bName := fmt.Sprintf("%s::b%d", conv.outputs[0], m.fuseSeq)
	m.consts[wName] = nw
	m.consts[bName] = FromFloats(nb, M)
	conv.inputs = []string{conv.inputs[0], wName, bName}
}

// matmulAux carries a bias fused into a MatMul: out[..., j] += bias[j].
type matmulAux struct {
	act  activation
	bias []float32
}

// fuseMatMulAdd folds an Add of a constant bias over the last axis into the
// MatMul that feeds it. The bias is added to the MatMul's output in place, the
// same float additions as the Add, without a second output tensor.
func (m *Model) fuseMatMulAdd() bool {
	cons := m.consumers()
	prod := m.producerIndex()
	for ai, an := range m.nodes {
		if an.opType != "Add" || len(an.inputs) != 2 {
			continue
		}
		for k := 0; k < 2; k++ {
			pi, ok := prod[an.inputs[k]]
			if !ok || cons[an.inputs[k]] != 1 {
				continue
			}
			mm := m.nodes[pi]
			if mm.opType != "MatMul" || mm.bf16 || mm.aux != nil {
				continue
			}
			w, ok := m.consts[mm.inputs[1]]
			if !ok || len(w.Shape) != 2 || w.DType != Float32 {
				continue
			}
			b, ok := m.consts[an.inputs[1-k]]
			if !ok || b.DType != Float32 || len(b.Shape) == 0 || b.Len() != w.Shape[1] {
				continue
			}
			lead := true
			for _, d := range b.Shape[:len(b.Shape)-1] {
				lead = lead && d == 1
			}
			if len(b.Shape) == 0 || !lead {
				continue
			}
			mm.aux = &matmulAux{bias: b.F}
			mm.outputs = []string{an.outputs[0]}
			m.removeNode(ai)
			return true
		}
	}
	return false
}

// fakeQuant rounds a float tensor to what a quantized one would hold:
// (clamp(round(x/scale)+zero, lo, hi) - zero) * scale.
type fakeQuant struct {
	scale  float32
	lo, hi float32 // the range, less the zero point
}

// fuseQuantDequant replaces the pair QDQ models put around every activation,
// which would otherwise build a tensor of integers only to turn it back.
func (m *Model) fuseQuantDequant() bool {
	cons := m.consumers()
	prod := m.producerIndex()
	for di, dq := range m.nodes {
		if dq.opType != "DequantizeLinear" {
			continue
		}
		qi, ok := prod[dq.inputs[0]]
		if !ok {
			continue
		}
		q := m.nodes[qi]
		if q.opType != "QuantizeLinear" || cons[q.outputs[0]] != 1 {
			continue
		}
		// one scale and zero point for the whole tensor, the same in both
		param := func(n *node) (float32, int64, bool) {
			s, ok := m.consts[n.inputs[1]]
			if !ok || s.DType != Float32 || s.Len() != 1 {
				return 0, 0, false
			}
			if len(n.inputs) < 3 || n.inputs[2] == "" {
				return s.F[0], 0, true
			}
			z, ok := m.consts[n.inputs[2]]
			if !ok || z.Len() != 1 {
				return 0, 0, false
			}
			return s.F[0], z.AsInt()[0], true
		}
		s, z, ok := param(q)
		ds, dz, dok := param(dq)
		if !ok || !dok || s != ds || z != dz {
			continue
		}
		lo, hi := int64(0), int64(255)
		if dt, _ := q.aux.(int64); dt == dtInt8 {
			lo, hi = -128, 127
		}
		m.nodes[di] = &node{
			name: q.name, opType: "FakeQuantize", inputs: []string{q.inputs[0]}, outputs: dq.outputs,
			fn: opFakeQuantize, aux: fakeQuant{scale: s, lo: float32(lo - z), hi: float32(hi - z)},
		}
		m.removeNode(qi)
		return true
	}
	return false
}

// Some exporters spell HardSwish as x * clip(x + 3, 0, 6) / 6.
// Keep this order (including the division) for FP32 agreement. Each
// intermediate must be private, and both uses of x must be inside the chain.
func (m *Model) fuseConvSwish() bool {
	cons, prod := m.consumers(), m.producerIndex()
	scalar := func(name string, v float32) bool {
		t := m.consts[name]
		return t != nil && len(t.Shape) <= 1 && len(t.F) == 1 && t.F[0] == v
	}
	parent := func(name, op string, uses int) *node {
		i, ok := prod[name]
		if !ok || cons[name] != uses || m.nodes[i].opType != op {
			return nil
		}
		return m.nodes[i]
	}
	for di, div := range m.nodes {
		if div.opType != "Div" || len(div.inputs) != 2 || !scalar(div.inputs[1], 6) {
			continue
		}
		mul := parent(div.inputs[0], "Mul", 1)
		if mul == nil || len(mul.inputs) != 2 {
			continue
		}
		for j, x := range mul.inputs {
			conv := parent(x, "Conv", 2)
			clip := parent(mul.inputs[1-j], "Clip", 1)
			if conv == nil || clip == nil || clip.opset < 11 || len(clip.inputs) != 3 || !scalar(clip.inputs[1], 0) || !scalar(clip.inputs[2], 6) {
				continue
			}
			add := parent(clip.inputs[0], "Add", 1)
			if add == nil || len(add.inputs) != 2 || !((add.inputs[0] == x && scalar(add.inputs[1], 3)) || (add.inputs[1] == x && scalar(add.inputs[0], 3))) {
				continue
			}
			aux, _ := conv.aux.(*convAux)
			if aux == nil {
				aux = &convAux{}
				conv.aux = aux
			}
			aux.steps = append(aux.steps, epiStep{act: activation{kind: actSwishDiv}})
			conv.outputs = div.outputs
			// The chain is topologically sorted, so delete from its end.
			m.removeNode(di)
			m.removeNode(prod[div.inputs[0]])
			m.removeNode(prod[mul.inputs[1-j]])
			m.removeNode(prod[clip.inputs[0]])
			return true
		}
	}
	return false
}

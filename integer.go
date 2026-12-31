package goonnx

import (
	"fmt"
	"math"
)

func init() {
	for _, op := range []string{"MatMulInteger", "ConvInteger", "QLinearMatMul", "QLinearConv"} {
		reg(op, integerOp)
	}
}

// Store each output channel contiguously for unsigned-by-signed dot
// products. Recenter uint8 weights exactly; compensate the zero points
// outside the dot product, without narrowing differences to int8.
type byteWeights struct {
	data  []int8
	sums  []int32
	shift int32
}

func packBytes(w *Tensor, conv bool) (*byteWeights, error) {
	if w == nil || w.DType != Int64 || (!conv && len(w.Shape) != 2) || (conv && len(w.Shape) != 3 && len(w.Shape) != 4) {
		return nil, fmt.Errorf("expected integer matrix or convolution weights")
	}
	cols := w.Shape[1]
	if conv {
		cols = w.Shape[0]
	}
	if cols <= 0 || len(w.I) != w.Len() {
		return nil, fmt.Errorf("invalid weight size")
	}
	k := len(w.I) / cols
	p := &byteWeights{data: make([]int8, len(w.I)), sums: make([]int32, cols)}
	for _, v := range w.I {
		if v > 127 {
			p.shift = 128
			break
		}
	}
	for i, v := range w.I {
		if v < int64(p.shift)-128 || v > int64(p.shift)+127 {
			return nil, fmt.Errorf("weights must fit int8 or uint8")
		}
		j := i
		if !conv {
			j = i%cols*k + i/cols
		}
		a := int8(v - int64(p.shift))
		p.data[j] = a
		p.sums[j/k] += int32(a)
	}
	return p, nil
}

func integerLayout(op string) (conv, linear bool, wi int) {
	conv = op == "ConvInteger" || op == "QLinearConv"
	linear = op == "QLinearConv" || op == "QLinearMatMul"
	wi = 1
	if linear {
		wi = 3
	}
	return
}

func (n *node) prepareBytes(consts map[string]*Tensor, left *int) {
	conv, _, wi := integerLayout(n.opType)
	if n.bytes != nil || len(n.inputs) <= wi {
		return
	}
	w := consts[n.inputs[wi]]
	if w == nil || len(w.Shape) < 2 {
		return
	}
	cols := w.Shape[1]
	if conv {
		cols = w.Shape[0]
	}
	size := len(w.I) + 4*cols
	if size > *left*4 {
		return
	}
	if p, err := packBytes(w, conv); err == nil {
		n.bytes = p
		*left -= (size + 3) / 4
	}
}

type integerParams struct {
	xzero, yzero, lo, hi int32
	wz                   []int64
	bias                 []int64
	scale                []float64
}

func quantParams(n *node, in []*Tensor, cols int, linear, conv bool) (integerParams, error) {
	var q integerParams
	bad := fmt.Errorf("unsupported quantization parameters for %d output channels", cols)
	xi, wi := 2, 3
	if linear {
		if len(in) < 8 || in[1] == nil || in[2] == nil || in[4] == nil || in[5] == nil || in[6] == nil || in[7] == nil || len(in[1].F) != 1 || len(in[6].F) != 1 || len(in[7].I) != 1 {
			return q, bad
		}
		xi, wi = 2, 5
		q.lo, q.hi = 0, 255
		switch n.outputType {
		case dtInt8:
			q.lo, q.hi = -128, 127
		case dtUint8:
		default:
			return q, fmt.Errorf("unknown output zero point type")
		}
		if in[7].I[0] < int64(q.lo) || in[7].I[0] > int64(q.hi) {
			return q, bad
		}
		q.yzero = int32(in[7].I[0])
		sw := in[4].F
		if len(sw) != 1 && len(sw) != cols {
			return q, bad
		}
		q.scale = make([]float64, cols)
		sx, sy := float64(in[1].F[0]), float64(in[6].F[0])
		for j := range q.scale {
			v := float64(sw[j%len(sw)])
			q.scale[j] = sx * v / sy
			if !(sx > 0 && sy > 0 && v > 0 && q.scale[j] > 0) || math.IsInf(q.scale[j], 0) {
				return q, bad
			}
		}
		if conv && len(in) > 8 && in[8] != nil {
			q.bias = in[8].I
			if len(q.bias) != cols {
				return q, bad
			}
		}
	}
	if len(in) > xi && in[xi] != nil {
		z := in[xi].I
		if len(z) != 1 || z[0] < -128 || z[0] > 255 {
			return q, bad
		}
		q.xzero = int32(z[0])
	}
	q.wz = []int64{0}
	if len(in) > wi && in[wi] != nil {
		q.wz = in[wi].I
		if len(q.wz) != 1 && len(q.wz) != cols {
			return q, bad
		}
		for _, v := range q.wz {
			if v < -128 || v > 255 {
				return q, bad
			}
		}
	}
	return q, nil
}

func integerOp(n *node, in []*Tensor) ([]*Tensor, error) {
	conv, linear, wi := integerLayout(n.opType)
	if len(in) <= wi || in[0] == nil || in[wi] == nil || in[0].DType != Int64 {
		return nil, fmt.Errorf("expected integer input and weights")
	}
	x, w := in[0], in[wi]
	weights := n.bytes
	var err error
	if weights == nil {
		weights, err = packBytes(w, conv)
		if err != nil {
			return nil, err
		}
	}
	cols := len(weights.sums)
	k := len(weights.data) / cols
	q, err := quantParams(n, in, cols, linear, conv)
	if err != nil {
		return nil, err
	}
	var p convParams
	var shape []int
	if conv {
		if len(x.Shape) != len(w.Shape) || n.attrInt("group", 1) <= 0 {
			return nil, fmt.Errorf("invalid convolution rank or group")
		}
		for _, v := range n.attrInts("strides") {
			if v <= 0 {
				return nil, fmt.Errorf("invalid stride")
			}
		}
		p, err = convGeometry(n, x.Shape, w.Shape, false)
		if err != nil {
			return nil, err
		}
		if p.C != p.Cg*p.group || p.M%p.group != 0 || k == 0 {
			return nil, fmt.Errorf("invalid convolution channels")
		}
		shape = []int{p.N, p.M, p.OH, p.OW}
		if len(x.Shape) == 3 {
			shape = []int{p.N, p.M, p.OW}
		}
	} else {
		if len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] != k {
			return nil, fmt.Errorf("matrix dimensions disagree")
		}
		shape = append(append([]int(nil), x.Shape[:len(x.Shape)-1]...), cols)
	}
	shift := int32(0)
	for _, v := range x.I {
		if v < 0 {
			shift = 128
			break
		}
	}
	if q.xzero < 0 {
		shift = 128
	}
	q.xzero += shift
	if q.xzero > 255 {
		return nil, fmt.Errorf("incompatible input zero point")
	}
	a := make([]byte, len(x.I))
	for i, v := range x.I {
		if v < -int64(shift) || v > 255-int64(shift) {
			return nil, fmt.Errorf("input must fit int8 or uint8")
		}
		a[i] = byte(v + int64(shift))
	}
	out := NewInt(shape...)
	// Evaluate a contiguous row or patch against a range of output channels.
	row := func(src []byte, first, last, pos, step int) {
		sum := -int32(k) * q.xzero
		for _, v := range src {
			sum += int32(v)
		}
		for j := first; j < last; j++ {
			wz := int32(q.wz[j%len(q.wz)]) - weights.shift
			v := byteDot(src, weights.data[j*k:][:k]) - q.xzero*weights.sums[j] - wz*sum
			if q.bias != nil {
				v += int32(q.bias[j])
			}
			if linear {
				y := math.RoundToEven(float64(v)*q.scale[j]) + float64(q.yzero)
				v = int32(max(float64(q.lo), min(float64(q.hi), y)))
			}
			out.I[pos+j*step] = int64(v)
		}
	}
	if !conv {
		parallelFor(out.Len()/cols, k*cols, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				row(a[i*k:][:k], 0, cols, i*cols, 1)
			}
		})
	} else {
		spatial := p.OH * p.OW
		parallelFor(p.N*p.group*spatial, k*(cols/p.group), func(lo, hi int) {
			patch := make([]byte, k)
			for i := lo; i < hi; i++ {
				b, g, t := i/spatial/p.group, i/spatial%p.group, i%spatial
				at := 0
				for c := g * p.Cg; c < (g+1)*p.Cg; c++ {
					for r := 0; r < p.KH; r++ {
						y := t/p.OW*p.sh - p.pt + r*p.dh
						for l := 0; l < p.KW; l++ {
							xx := t%p.OW*p.sw - p.pl + l*p.dw
							v := byte(q.xzero)
							if y >= 0 && y < p.H && xx >= 0 && xx < p.W {
								v = a[((b*p.C+c)*p.H+y)*p.W+xx]
							}
							patch[at] = v
							at++
						}
					}
				}
				row(patch, g*(cols/p.group), (g+1)*(cols/p.group), b*cols*spatial+t, spatial)
			}
		})
	}
	return []*Tensor{out}, nil
}

func byteDot(a []byte, b []int8) int32 {
	n, s := byteDotVector(a, b)
	for i := n; i < len(a); i++ {
		s += int32(a[i]) * int32(b[i])
	}
	return s
}

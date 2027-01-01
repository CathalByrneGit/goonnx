package goonnx

import (
	"fmt"
	"math"
)

func init() {
	reg("SimplifiedLayerNormalization", opSimplifiedLayerNorm)
	reg("com.microsoft::SkipSimplifiedLayerNormalization", opSkipSimplifiedLayerNorm)
}

// opSimplifiedLayerNorm is RMS normalization, as ONNX Runtime exports it:
// y = x / sqrt(mean(x², over the axes from axis on) + epsilon) * scale.
func opSimplifiedLayerNorm(n *node, in []*Tensor) ([]*Tensor, error) {
	if len(in) < 2 || in[0] == nil || in[1] == nil {
		return nil, fmt.Errorf("expected input and scale")
	}
	if st := n.attrInt("stash_type", 1); st != 1 {
		return nil, fmt.Errorf("stash_type %d not supported", st)
	}
	x := in[0]
	axis := normAxis(int(n.attrInt("axis", -1)), len(x.Shape))
	if axis < 0 || axis >= len(x.Shape) {
		return nil, fmt.Errorf("axis out of range")
	}
	out := newFloatRaw(x.Shape...)
	if err := rmsRows(out.F, x.F, numel(x.Shape[axis:]), in[1], float64(n.attrFloat("epsilon", 1e-5))); err != nil {
		return nil, err
	}
	return []*Tensor{out}, nil
}

// opSkipSimplifiedLayerNorm adds skip (and bias) to the input, then applies
// RMS normalization over the last axis. Output 3 is the sum before
// normalization; outputs 1 and 2 (mean and inverse deviation) are not made.
func opSkipSimplifiedLayerNorm(n *node, in []*Tensor) ([]*Tensor, error) {
	if len(in) < 3 || in[0] == nil || in[1] == nil || in[2] == nil {
		return nil, fmt.Errorf("expected input, skip and gamma")
	}
	x, skip := in[0], in[1]
	if len(x.Shape) == 0 || numel(x.Shape) != numel(skip.Shape) {
		return nil, fmt.Errorf("skip shape %v does not match input %v", skip.Shape, x.Shape)
	}
	hidden := x.Shape[len(x.Shape)-1]
	var bias []float32
	if len(in) > 3 && in[3] != nil {
		if in[3].Len() != hidden {
			return nil, fmt.Errorf("bias length %d, want %d", in[3].Len(), hidden)
		}
		bias = in[3].F
	}
	for _, o := range n.outputs[1:min(3, len(n.outputs))] {
		if o != "" {
			return nil, fmt.Errorf("mean and inverse deviation outputs not supported")
		}
	}
	sum := newFloatRaw(x.Shape...)
	for i := range sum.F {
		v := x.F[i] + skip.F[i]
		if bias != nil {
			v += bias[i%hidden]
		}
		sum.F[i] = v
	}
	out := newFloatRaw(x.Shape...)
	if err := rmsRows(out.F, sum.F, hidden, in[2], float64(n.attrFloat("epsilon", 1e-12))); err != nil {
		return nil, err
	}
	return []*Tensor{out, nil, nil, sum}, nil
}

// rmsRows normalizes each row of width inner from src into dst.
func rmsRows(dst, src []float32, inner int, scale *Tensor, eps float64) error {
	if inner == 0 || scale.Len() != inner {
		return fmt.Errorf("scale length %d, want %d", scale.Len(), inner)
	}
	rows := len(src) / inner
	parallelFor(rows, inner*2, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row, d := src[r*inner:(r+1)*inner], dst[r*inner:(r+1)*inner]
			var ss float64
			for _, a := range row {
				ss += float64(a) * float64(a)
			}
			inv := 1 / math.Sqrt(ss/float64(inner)+eps)
			for i, a := range row {
				d[i] = float32(float64(a)*inv) * scale.F[i]
			}
		}
	})
	return nil
}

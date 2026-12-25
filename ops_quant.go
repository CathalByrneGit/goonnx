package goonnx

import (
	"fmt"
	"math"
)

// Quantize / dequantize, as used by QDQ models. Quantized values are held
// as integers like any other; the zero point's element type, noted when the
// model loads, gives the range.

func init() {
	reg("QuantizeLinear", opQuantize)
	reg("DequantizeLinear", opDequantize)
}

// perAxis returns, for element i of x, which scale applies to it.
func perAxis(n *node, x []int, scales int) (func(i int) int, error) {
	if scales == 1 {
		return func(int) int { return 0 }, nil
	}
	axis := normAxis(int(n.attrInt("axis", 1)), len(x))
	if axis < 0 || axis >= len(x) || x[axis] != scales {
		return nil, fmt.Errorf("%d scales for shape %v", scales, x)
	}
	inner := numel(x[axis+1:])
	return func(i int) int { return i / inner % scales }, nil
}

func opQuantize(n *node, in []*Tensor) ([]*Tensor, error) {
	x, scale := in[0], in[1].AsFloat()
	var zp []int64
	lo, hi := int64(0), int64(255) // a missing zero point means uint8
	if len(in) > 2 && in[2] != nil {
		zp = in[2].AsInt()
		if dt, _ := n.aux.(int64); dt == dtInt8 {
			lo, hi = -128, 127
		}
	}
	at, err := perAxis(n, x.Shape, len(scale))
	if err != nil {
		return nil, fmt.Errorf("QuantizeLinear: %w", err)
	}
	out := NewInt(x.Shape...)
	for i, v := range x.AsFloat() {
		k := at(i)
		q := int64(math.RoundToEven(float64(v / scale[k])))
		if zp != nil {
			q += zp[k]
		}
		out.I[i] = min(max(q, lo), hi)
	}
	return []*Tensor{out}, nil
}

func opDequantize(n *node, in []*Tensor) ([]*Tensor, error) {
	x, scale := in[0].AsInt(), in[1].AsFloat()
	var zp []int64
	if len(in) > 2 && in[2] != nil {
		zp = in[2].AsInt()
	}
	at, err := perAxis(n, in[0].Shape, len(scale))
	if err != nil {
		return nil, fmt.Errorf("DequantizeLinear: %w", err)
	}
	out := NewFloat(in[0].Shape...)
	for i, v := range x {
		k := at(i)
		if zp != nil {
			v -= zp[k]
		}
		out.F[i] = float32(v) * scale[k]
	}
	return []*Tensor{out}, nil
}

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

// eachScale calls fn, in parallel, over runs of x's elements that share one
// scale, the k'th.
func eachScale(n *node, x []int, scales int, fn func(lo, hi, k int)) error {
	total := numel(x)
	if scales == 1 {
		parallelFor(total, 8, func(lo, hi int) { fn(lo, hi, 0) })
		return nil
	}
	axis := normAxis(int(n.attrInt("axis", 1)), len(x))
	if axis < 0 || axis >= len(x) || x[axis] != scales {
		return fmt.Errorf("%d scales for shape %v", scales, x)
	}
	inner := numel(x[axis+1:])
	if inner == 0 {
		return nil
	}
	parallelFor(total/inner, 8*inner, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			fn(b*inner, (b+1)*inner, b%scales)
		}
	})
	return nil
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
	out := NewInt(x.Shape...)
	xf := x.AsFloat()
	err := eachScale(n, x.Shape, len(scale), func(from, to, k int) {
		var z int64
		if zp != nil {
			z = zp[k]
		}
		sc, dst := scale[k], out.I[from:to]
		for i, v := range xf[from:to] {
			dst[i] = min(max(int64(math.RoundToEven(float64(v/sc)))+z, lo), hi)
		}
	})
	if err != nil {
		return nil, fmt.Errorf("QuantizeLinear: %w", err)
	}
	return []*Tensor{out}, nil
}

func opDequantize(n *node, in []*Tensor) ([]*Tensor, error) {
	x, scale := in[0].AsInt(), in[1].AsFloat()
	var zp []int64
	if len(in) > 2 && in[2] != nil {
		zp = in[2].AsInt()
	}
	out := NewFloat(in[0].Shape...)
	err := eachScale(n, in[0].Shape, len(scale), func(from, to, k int) {
		var z int64
		if zp != nil {
			z = zp[k]
		}
		sc, dst := scale[k], out.F[from:to]
		for i, v := range x[from:to] {
			dst[i] = float32(v-z) * sc
		}
	})
	if err != nil {
		return nil, fmt.Errorf("DequantizeLinear: %w", err)
	}
	return []*Tensor{out}, nil
}

func opFakeQuantize(n *node, in []*Tensor) ([]*Tensor, error) {
	q := n.aux.(fakeQuant)
	x := in[0].AsFloat()
	out := NewFloat(in[0].Shape...)
	parallelFor(len(x), 8, func(from, to int) {
		// Adding and removing 1.5*2^23 rounds to the nearest integer, ties
		// to even. Clamping first keeps that exact, and since the limits are
		// integers it gives what rounding first would.
		const round = float32(3 << 22)
		dst := out.F[from:to]
		for i, v := range x[from:to] {
			// plain comparisons: min and max cost several times as much
			y := v / q.scale
			if y > q.hi {
				y = q.hi
			} else if y < q.lo {
				y = q.lo
			}
			r := float32(y + round)
			dst[i] = float32(r-round) * q.scale
		}
	})
	return []*Tensor{out}, nil
}

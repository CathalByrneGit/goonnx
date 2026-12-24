package goonnx

import (
	"fmt"
	"math"
)

// com.microsoft::Attention, as onnxruntime's contrib operator: QKV from one
// projection, scaled dot-product attention per head, and no output
// projection. Past state and attention bias are not supported.

func init() { reg("com.microsoft::Attention", opAttention) }

func opAttention(n *node, in []*Tensor) ([]*Tensor, error) {
	x, w := in[0], in[1]
	var bias, mask *Tensor
	if len(in) > 2 {
		bias = in[2]
	}
	if len(in) > 3 {
		mask = in[3]
	}
	for _, t := range in[min(len(in), 4):] {
		if t != nil {
			return nil, fmt.Errorf("Attention: past state and attention bias are not supported")
		}
	}
	heads := int(n.attrInt("num_heads", 0))
	if len(x.Shape) != 3 || len(w.Shape) != 2 || heads < 1 || n.attrInt("is_unidirectional", 0) != 0 {
		return nil, fmt.Errorf("Attention: unsupported input %v, weight %v", x.Shape, w.Shape)
	}
	if _, ok := n.attrs["qkv_hidden_sizes"]; ok {
		return nil, fmt.Errorf("Attention: qkv_hidden_sizes is not supported")
	}
	B, S, D := x.Shape[0], x.Shape[1], x.Shape[2]
	H3 := w.Shape[1]
	H := H3 / 3
	if w.Shape[0] != D || H3%3 != 0 || H%heads != 0 {
		return nil, fmt.Errorf("Attention: weight %v for input %v and %d heads", w.Shape, x.Shape, heads)
	}
	qkv := make([]float32, B*S*H3)
	gemm(B*S, H3, D, x.AsFloat(), w.AsFloat(), qkv, false, true)
	if bias != nil {
		bf := bias.AsFloat()
		for i := range qkv {
			qkv[i] += bf[i%H3]
		}
	}
	// The mask, as what is added to each (query, key) score.
	penalty := func(b, q, k int) float32 { return 0 }
	if mask != nil {
		m := mask.AsInt()
		fill := n.attrFloat("mask_filter_value", -10000)
		at := func(i int) float32 {
			if m[i] == 0 {
				return fill
			}
			return 0
		}
		switch {
		case len(mask.Shape) == 2 && mask.Shape[0] == B && mask.Shape[1] == S:
			penalty = func(b, _, k int) float32 { return at(b*S + k) }
		case len(mask.Shape) == 3 && mask.Shape[0] == B && mask.Shape[1] == S && mask.Shape[2] == S:
			penalty = func(b, q, k int) float32 { return at((b*S+q)*S + k) }
		case len(mask.Shape) == 1 && mask.Shape[0] == B:
			penalty = func(b, _, k int) float32 {
				if int64(k) < m[b] {
					return 0
				}
				return fill
			}
		default:
			return nil, fmt.Errorf("Attention: mask of shape %v", mask.Shape)
		}
	}
	out := NewFloat(B, S, H)
	d := H / heads
	scale := float32(1 / math.Sqrt(float64(d)))
	parallelFor(B*heads, B*heads*S*S*d, func(lo, hi int) {
		score := make([]float64, S)
		for bh := lo; bh < hi; bh++ {
			b, h := bh/heads, bh%heads
			row := func(s, part int) []float32 {
				at := (b*S+s)*H3 + part*H + h*d
				return qkv[at : at+d]
			}
			for q := range S {
				qv := row(q, 0)
				top := math.Inf(-1)
				for k := range S {
					var dot float32
					for i, v := range row(k, 1) {
						dot += qv[i] * v
					}
					score[k] = float64(dot*scale + penalty(b, q, k))
					top = math.Max(top, score[k])
				}
				sum := 0.0
				for k := range S {
					score[k] = math.Exp(score[k] - top)
					sum += score[k]
				}
				dst := out.F[(b*S+q)*H+h*d:][:d]
				for k := range S {
					a := float32(score[k] / sum)
					for i, v := range row(k, 2) {
						dst[i] += a * v
					}
				}
			}
		}
	})
	return []*Tensor{out}, nil
}

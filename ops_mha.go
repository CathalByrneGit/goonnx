package goonnx

import (
	"fmt"
	"math"
)

func init() { reg("com.microsoft::MultiHeadAttention", opMultiHeadAttention) }

// opMultiHeadAttention is ONNX Runtime's non-causal attention, as a speech
// decoder uses it to attend to the encoded audio.
//
// Inputs: query [B,S,N*H], and key and value either [B,N,L,H] or
// [B,L,N*H]. Output: [B,S,N*H]. Bias, masks, past key and value, and the
// extra outputs are rejected.
func opMultiHeadAttention(n *node, in []*Tensor) ([]*Tensor, error) {
	heads := int(n.attrInt("num_heads", 0))
	if heads <= 0 {
		return nil, fmt.Errorf("num_heads must be positive")
	}
	if n.attrInt("unidirectional", 0) != 0 {
		return nil, fmt.Errorf("unidirectional not supported")
	}
	if len(in) < 3 || in[0] == nil || in[1] == nil || in[2] == nil {
		return nil, fmt.Errorf("expected query, key and value (packed forms not supported)")
	}
	for _, t := range in[3:] {
		if t != nil {
			return nil, fmt.Errorf("bias, masks and past inputs not supported")
		}
	}
	if len(n.outputs) > 1 {
		for _, o := range n.outputs[1:] {
			if o != "" {
				return nil, fmt.Errorf("present and attention-probability outputs not supported")
			}
		}
	}
	q, k, v := in[0], in[1], in[2]
	if len(q.Shape) != 3 || q.Shape[2]%heads != 0 {
		return nil, fmt.Errorf("query %v must be [batch, seq, heads×head]", q.Shape)
	}
	batch, seq, head := q.Shape[0], q.Shape[1], q.Shape[2]/heads
	if !equalShape(k.Shape, v.Shape) {
		return nil, fmt.Errorf("key %v and value %v must match", k.Shape, v.Shape)
	}
	var length int
	var at func(b, h, t int) int // offset of key row t for head h
	switch {
	case len(k.Shape) == 4 && k.Shape[0] == batch && k.Shape[1] == heads && k.Shape[3] == head:
		length = k.Shape[2]
		at = func(b, h, t int) int { return ((b*heads+h)*length + t) * head }
	case len(k.Shape) == 3 && k.Shape[0] == batch && k.Shape[2] == heads*head:
		length = k.Shape[1]
		at = func(b, h, t int) int { return ((b*length+t)*heads + h) * head }
	default:
		return nil, fmt.Errorf("key %v must be [%d,%d,len,%d] or [%d,len,%d]", k.Shape, batch, heads, head, batch, heads*head)
	}
	scale := float32(n.attrFloat("scale", 0))
	if scale == 0 {
		scale = float32(1 / math.Sqrt(float64(head)))
	}
	out := NewFloat(batch, seq, heads*head)
	parallelFor(batch*heads, seq*length*head*2, func(lo, hi int) {
		scores := make([]float32, length)
		for bh := lo; bh < hi; bh++ {
			b, h := bh/heads, bh%heads
			for s := 0; s < seq; s++ {
				qrow := q.F[((b*seq+s)*heads+h)*head:][:head]
				best := float32(math.Inf(-1))
				for t := range scores {
					krow := k.F[at(b, h, t):][:head]
					var d float32
					for i, a := range qrow {
						d += a * krow[i]
					}
					scores[t] = d * scale
					best = max(best, scores[t])
				}
				var sum float32
				for t, d := range scores {
					scores[t] = float32(math.Exp(float64(d - best)))
					sum += scores[t]
				}
				orow := out.F[((b*seq+s)*heads+h)*head:][:head]
				for t, e := range scores {
					w := e / sum
					for i, a := range v.F[at(b, h, t):][:head] {
						orow[i] += w * a
					}
				}
			}
		}
	})
	return []*Tensor{out}, nil
}

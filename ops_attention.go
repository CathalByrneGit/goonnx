package goonnx

import (
	"fmt"
	"math"
)

// com.microsoft::Attention, as onnxruntime's contrib operator: QKV from one
// projection, scaled dot-product attention per head, and no output
// projection. The optional cache is [2, batch, heads, tokens, head width].

func init() { reg("com.microsoft::Attention", opAttention) }

func opAttention(n *node, in []*Tensor) ([]*Tensor, error) {
	if len(in) < 2 || in[0] == nil || in[1] == nil {
		return nil, fmt.Errorf("Attention: missing input or weights")
	}
	x, w := in[0], in[1]
	var bias, mask *Tensor
	if len(in) > 2 {
		bias = in[2]
	}
	if len(in) > 3 {
		mask = in[3]
	}
	var past *Tensor
	if len(in) > 4 {
		past = in[4]
	}
	if n.attrInt("past_present_share_buffer", 0) != 0 || n.attrInt("do_rotary", 0) != 0 {
		return nil, fmt.Errorf("Attention: shared buffers and rotary embeddings are unsupported")
	}
	for _, t := range in[min(len(in), 5):] {
		if t != nil {
			return nil, fmt.Errorf("Attention: attention bias and past_sequence_length are not supported")
		}
	}
	heads := int(n.attrInt("num_heads", 0))
	if len(x.Shape) != 3 || len(w.Shape) != 2 || heads < 1 {
		return nil, fmt.Errorf("Attention: unsupported input %v, weight %v", x.Shape, w.Shape)
	}
	if _, ok := n.attrs["qkv_hidden_sizes"]; ok {
		return nil, fmt.Errorf("Attention: qkv_hidden_sizes is not supported")
	}
	B, S, D := x.Shape[0], x.Shape[1], x.Shape[2]
	H3 := w.Shape[1]
	H := H3 / 3
	if B < 0 || S < 0 || D <= 0 || H <= 0 || w.Shape[0] != D || H3%3 != 0 || H%heads != 0 {
		return nil, fmt.Errorf("Attention: weight %v for input %v and %d heads", w.Shape, x.Shape, heads)
	}
	d := H / heads
	causal := n.attrInt("unidirectional", n.attrInt("is_unidirectional", 0)) != 0
	prefix := 0
	if past != nil {
		if past.DType != Float32 || len(past.Shape) != 5 {
			return nil, fmt.Errorf("Attention: expected float32 past [2,B,heads,P,d]")
		}
		prefix = past.Shape[3]
		if prefix < 0 || prefix > math.MaxInt-S || !equalShape(past.Shape, []int{2, B, heads, prefix, d}) {
			return nil, fmt.Errorf("Attention: invalid past shape %v", past.Shape)
		}
	}
	total := prefix + S
	if B > math.MaxInt/H3 || B*H3 > math.MaxInt/max(total, 1) || (past != nil && len(past.F) != 2*B*prefix*H) {
		return nil, fmt.Errorf("Attention: invalid cache size")
	}
	if bias != nil && bias.Len() != H3 {
		return nil, fmt.Errorf("Attention: expected %d bias elements", H3)
	}
	qkv := getFloats(B * S * H3)
	defer putFloats(qkv)
	dense(B*S, H3, D, x.AsFloat(), w.AsFloat(), n.packed, qkv, nil)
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
		case len(mask.Shape) == 2 && mask.Shape[0] == B && mask.Shape[1] == total:
			penalty = func(b, _, k int) float32 { return at(b*total + k) }
		case len(mask.Shape) == 3 && mask.Shape[0] == B && mask.Shape[1] == S && mask.Shape[2] == total:
			penalty = func(b, q, k int) float32 { return at((b*S+q)*total + k) }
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
	scale := n.attrFloat("scale", float32(1/math.Sqrt(float64(d))))
	var present *Tensor
	if len(n.outputs) > 1 && n.outputs[1] != "" {
		present = NewFloat(2, B, heads, total, d)
	}
	parallelFor(B*heads, S*total*d, func(lo, hi int) {
		score := make([]float64, total)
		for bh := lo; bh < hi; bh++ {
			b, h := bh/heads, bh%heads
			row := func(s, part int) []float32 {
				at := (b*S+s)*H3 + part*H + h*d
				return qkv[at : at+d]
			}
			// Each worker owns a complete head. Never write into a caller's
			// past, which may be reused by another decode branch.
			var history [2][]float32
			for part := range history {
				index := part*B*heads + bh
				if prefix > 0 {
					history[part] = past.F[index*prefix*d:][:prefix*d]
				}
				if present != nil {
					cache := present.F[index*total*d:][:total*d]
					copy(cache, history[part])
					for token := range S {
						copy(cache[(prefix+token)*d:], row(token, part+1))
					}
					history[part] = cache
				}
			}
			kv := func(token, part int) []float32 {
				if present != nil || token < prefix {
					return history[part-1][token*d:][:d]
				}
				return row(token-prefix, part)
			}
			if !causal && prefix == 0 && n.strategy != "row" && S >= 64 && S%panelW == 0 && d >= panelW && d%panelW == 0 && SIMD() != "generic" {
				attentionTiles(S, d, H, qkv[b*S*H3+h*d:], out.F[b*S*H+h*d:], score, scale, func(q, k int) float32 { return penalty(b, q, k) })
				continue
			}
			for q := range S {
				limit := total
				if causal {
					limit = prefix + q + 1
				}
				qv := row(q, 0)
				top := math.Inf(-1)
				for k := range limit {
					var dot float32
					for i, v := range kv(k, 1) {
						dot += qv[i] * v
					}
					score[k] = float64(dot*scale + penalty(b, q, k))
					top = math.Max(top, score[k])
				}
				sum := 0.0
				for k := range limit {
					score[k] = math.Exp(score[k] - top)
					sum += score[k]
				}
				dst := out.F[(b*S+q)*H+h*d:][:d]
				for k := range limit {
					a := float32(score[k] / sum)
					for i, v := range kv(k, 2) {
						dst[i] += a * v
					}
				}
			}
		}
	})
	if present != nil {
		return []*Tensor{out, present}, nil
	}
	return []*Tensor{out}, nil
}

// attentionTiles reuses each head's packed K and V across query strips.
// Only a strip of scores is materialized. Keep normalization in float64
// as in the scalar path, including finite mask penalties.
func attentionTiles(s, d, h int, qkv, out []float32, score []float64, scale float32, mask func(int, int) float32) {
	const tile = 16
	buf := getFloats(2*s*d + tile*s)
	defer putFloats(buf)
	keys, values, weights := buf[:s*d], buf[s*d:2*s*d], buf[2*s*d:]
	for j := 0; j < s; j += panelW {
		for i := 0; i < panelW; i++ {
			row := qkv[(j+i)*3*h:]
			for l, v := range row[h : h+d] {
				keys[j*d+l*panelW+i] = v
			}
			for l := 0; l < d; l += panelW {
				copy(values[l*s+(j+i)*panelW:][:panelW], row[2*h+l:][:panelW])
			}
		}
	}
	for q := 0; q < s; q += tile {
		for j := 0; j < s; j += panelW {
			for r := 0; r < tile; r += 4 {
				kern4x16Store(d, qkv[(q+r)*3*h:], 3*h, keys[j*d:], weights[r*s+j:], s)
			}
		}
		for r := 0; r < tile; r++ {
			w := weights[r*s:][:s]
			top := math.Inf(-1)
			for i, v := range w {
				score[i] = float64(v*scale + mask(q+r, i))
				top = math.Max(top, score[i])
			}
			sum := 0.0
			for i, v := range score {
				score[i] = math.Exp(v - top)
				sum += score[i]
			}
			for i, v := range score {
				w[i] = float32(v / sum)
			}
		}
		for j := 0; j < d; j += panelW {
			storePanel(tile, s, weights, values[j*s:], out[q*h+j:], h)
		}
	}
}

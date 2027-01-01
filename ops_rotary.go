package goonnx

import "fmt"

func init() { reg("com.microsoft::RotaryEmbedding", opRotaryEmbedding) }

// opRotaryEmbedding rotates pairs within each head's first rotary_dim values
// by the angle for the token's position, read from the cos and sin caches
// ([max_position, rotary_dim/2]). The input is [batch, seq, heads*head] or
// [batch, heads, seq, head]. position_ids is [batch, seq], or one value
// giving the first position.
func opRotaryEmbedding(n *node, in []*Tensor) ([]*Tensor, error) {
	if len(in) < 4 || in[0] == nil || in[1] == nil || in[2] == nil || in[3] == nil {
		return nil, fmt.Errorf("expected input, position_ids, cos_cache and sin_cache")
	}
	x, pos, cosC, sinC := in[0], in[1], in[2], in[3]
	if len(cosC.Shape) != 2 || !equalShape(cosC.Shape, sinC.Shape) {
		return nil, fmt.Errorf("cos and sin caches must share a 2-D shape")
	}
	maxPos, half := cosC.Shape[0], cosC.Shape[1]
	var batch, seq, heads, head int
	fourD := len(x.Shape) == 4
	switch {
	case fourD:
		batch, heads, seq, head = x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	case len(x.Shape) == 3:
		batch, seq = x.Shape[0], x.Shape[1]
		hidden := x.Shape[2]
		if heads = int(n.attrInt("num_heads", 0)); heads > 0 {
			head = hidden / heads
		} else {
			head = 2 * half
			heads = hidden / max(head, 1)
		}
		if heads*head != hidden {
			return nil, fmt.Errorf("hidden size %d is not heads × head size", hidden)
		}
	default:
		return nil, fmt.Errorf("input must be 3-D or 4-D, got %v", x.Shape)
	}
	rot := int(n.attrInt("rotary_embedding_dim", 0))
	if rot == 0 {
		rot = head
	}
	if rot > head || rot%2 != 0 || rot/2 != half {
		return nil, fmt.Errorf("rotary dimension %d does not fit head size %d and cache width %d", rot, head, half)
	}
	offsetOnly := pos.Len() == 1
	if !offsetOnly && pos.Len() != batch*seq {
		return nil, fmt.Errorf("position_ids shape %v, want [%d,%d]", pos.Shape, batch, seq)
	}
	interleaved := n.attrInt("interleaved", 0) != 0
	out := newFloatRaw(x.Shape...)
	copy(out.F, x.F)
	for b := 0; b < batch; b++ {
		for s := 0; s < seq; s++ {
			var p int
			if offsetOnly {
				p = int(pos.I[0]) + s
			} else {
				p = int(pos.I[b*seq+s])
			}
			if p < 0 || p >= maxPos {
				return nil, fmt.Errorf("position %d outside the cache of %d", p, maxPos)
			}
			c, sn := cosC.F[p*half:(p+1)*half], sinC.F[p*half:(p+1)*half]
			for h := 0; h < heads; h++ {
				var base int
				if fourD {
					base = ((b*heads+h)*seq + s) * head
				} else {
					base = ((b*seq+s)*heads + h) * head
				}
				rotateHalf(out.F[base:base+rot], c, sn, interleaved)
			}
		}
	}
	return []*Tensor{out}, nil
}

// rotateHalf applies rotary position embedding in place to v (length
// 2·len(c)): pairs are (i, i+half), or neighbours when interleaved.
func rotateHalf(v, c, sn []float32, interleaved bool) {
	half := len(c)
	for i := 0; i < half; i++ {
		ia, ib := i, i+half
		if interleaved {
			ia, ib = 2*i, 2*i+1
		}
		a, bb := v[ia], v[ib]
		v[ia] = a*c[i] - bb*sn[i]
		v[ib] = bb*c[i] + a*sn[i]
	}
}

package goonnx

import (
	"fmt"
	"math"
)

func init() { reg("com.microsoft::GroupQueryAttention", opGroupQueryAttention) }

// opGroupQueryAttention is ONNX Runtime's causal attention with fewer key and
// value heads than query heads, and a key/value cache that grows by the new
// tokens each call.
//
// Inputs: query [B,S,Nq*H], key and value [B,S,Nkv*H], past_key and
// past_value [B,Nkv,P,H], seqlens_k [B] (total length − 1) and
// total_sequence_length. Outputs: [B,S,Nq*H], present_key and present_value
// [B,Nkv,P+S,H]. With do_rotary, inputs 7 and 8 are the cos and sin caches
// [max positions, rotary/2] and query and new keys are rotated at positions
// past+s. Packed QKV, local windows, softcap and later optional inputs are
// rejected.
func opGroupQueryAttention(n *node, in []*Tensor) ([]*Tensor, error) {
	return groupQueryAttention(n, in, false)
}

func groupQueryAttention(n *node, in []*Tensor, consume bool) ([]*Tensor, error) {
	nq, nkv := int(n.attrInt("num_heads", 0)), int(n.attrInt("kv_num_heads", 0))
	switch {
	case nq <= 0 || nkv <= 0 || nq%nkv != 0:
		return nil, fmt.Errorf("num_heads %d must be a positive multiple of kv_num_heads %d", nq, nkv)
	case n.attrInt("local_window_size", -1) != -1:
		return nil, fmt.Errorf("local_window_size not supported")
	case n.attrFloat("softcap", 0) != 0:
		return nil, fmt.Errorf("softcap not supported")
	case len(in) < 7 || in[0] == nil || in[1] == nil || in[2] == nil || in[5] == nil:
		return nil, fmt.Errorf("expected separate query, key, value and seqlens_k (packed QKV not supported)")
	}
	rotary := n.attrInt("do_rotary", 0) != 0
	extra := 7
	if rotary {
		if len(in) < 9 || in[7] == nil || in[8] == nil {
			return nil, fmt.Errorf("do_rotary needs cos_cache and sin_cache inputs")
		}
		extra = 9
	}
	for _, t := range in[extra:] {
		if t != nil {
			return nil, fmt.Errorf("optional inputs after total_sequence_length not supported")
		}
	}
	q, k, v, seqlens := in[0], in[1], in[2], in[5]
	if len(q.Shape) != 3 || len(k.Shape) != 3 || !equalShape(k.Shape, v.Shape) || k.Shape[0] != q.Shape[0] || k.Shape[1] != q.Shape[1] {
		return nil, fmt.Errorf("query %v, key %v and value %v must be [batch, seq, hidden]", q.Shape, k.Shape, v.Shape)
	}
	batch, seq := q.Shape[0], q.Shape[1]
	head := q.Shape[2] / nq
	if head*nq != q.Shape[2] || head*nkv != k.Shape[2] {
		return nil, fmt.Errorf("hidden sizes %d and %d do not fit %d and %d heads", q.Shape[2], k.Shape[2], nq, nkv)
	}
	past := 0
	pk, pv := in[3], in[4]
	if pk != nil || pv != nil {
		if pk == nil || pv == nil || len(pk.Shape) != 4 || !equalShape(pk.Shape, pv.Shape) ||
			pk.Shape[0] != batch || pk.Shape[1] != nkv || pk.Shape[3] != head {
			return nil, fmt.Errorf("past key and value must be [%d,%d,past,%d]", batch, nkv, head)
		}
		past = pk.Shape[2]
	}
	if seqlens.Len() != batch {
		return nil, fmt.Errorf("seqlens_k has %d values, want %d", seqlens.Len(), batch)
	}
	total := past + seq
	for b := 0; b < batch; b++ {
		if int(seqlens.I[b])+1 != total {
			return nil, fmt.Errorf("seqlens_k %d does not match past %d plus %d new tokens (padded batches not supported)", seqlens.I[b], past, seq)
		}
	}
	if rotary {
		var err error
		if q, k, err = gqaRotate(q, k, in[7], in[8], nq, nkv, head, past, n.attrInt("rotary_interleaved", 0) != 0); err != nil {
			return nil, err
		}
	}
	scale := float64(n.attrFloat("scale", 0))
	if scale == 0 {
		scale = 1 / math.Sqrt(float64(head))
	}

	present := func(old *Tensor) *Tensor {
		size := batch * nkv * total * head
		if consume && old != nil && cap(old.F) >= size {
			return FromFloats(old.F[:size], batch, nkv, total, head)
		}
		return newFloatRaw(batch, nkv, total, head)
	}
	presK, presV := present(pk), present(pv)
	// Each head gains a suffix. Move later heads first so an in-place
	// expansion never overwrites a head we have yet to read.
	for b := batch - 1; b >= 0; b-- {
		for h := nkv - 1; h >= 0; h-- {
			dst := ((b*nkv + h) * total) * head
			if past > 0 {
				src := ((b*nkv + h) * past) * head
				copy(presK.F[dst:dst+past*head], pk.F[src:src+past*head])
				copy(presV.F[dst:dst+past*head], pv.F[src:src+past*head])
			}
			for s := 0; s < seq; s++ {
				src := ((b*seq+s)*nkv + h) * head
				at := dst + (past+s)*head
				copy(presK.F[at:at+head], k.F[src:src+head])
				copy(presV.F[at:at+head], v.F[src:src+head])
			}
		}
	}

	out := NewFloat(batch, seq, nq*head)
	group := nq / nkv
	parallelFor(batch*nq, total*head*seq*2, func(lo, hi int) {
		scores := make([]float32, total)
		for bh := lo; bh < hi; bh++ {
			b, h := bh/nq, bh%nq
			kv := (b*nkv + h/group) * total * head
			for s := 0; s < seq; s++ {
				qrow := q.F[((b*seq+s)*nq+h)*head:][:head]
				visible := past + s + 1
				maxScore := float32(math.Inf(-1))
				for t := 0; t < visible; t++ {
					krow := presK.F[kv+t*head:][:head]
					var d float32
					for i, a := range qrow {
						d += a * krow[i]
					}
					d *= float32(scale)
					scores[t] = d
					maxScore = max(maxScore, d)
				}
				var sum float32
				for t := 0; t < visible; t++ {
					e := float32(math.Exp(float64(scores[t] - maxScore)))
					scores[t] = e
					sum += e
				}
				orow := out.F[((b*seq+s)*nq+h)*head:][:head]
				for t := 0; t < visible; t++ {
					w := scores[t] / sum
					vrow := presV.F[kv+t*head:][:head]
					for i, a := range vrow {
						orow[i] += w * a
					}
				}
			}
		}
	})
	return []*Tensor{out, presK, presV}, nil
}

// gqaRotate returns rotated copies of query and key; token s of the new
// tokens sits at position past+s.
func gqaRotate(q, k, cosC, sinC *Tensor, nq, nkv, head, past int, interleaved bool) (*Tensor, *Tensor, error) {
	if len(cosC.Shape) != 2 || !equalShape(cosC.Shape, sinC.Shape) {
		return nil, nil, fmt.Errorf("cos and sin caches must share a 2-D shape")
	}
	maxPos, half := cosC.Shape[0], cosC.Shape[1]
	if 2*half > head {
		return nil, nil, fmt.Errorf("rotary width %d exceeds head size %d", 2*half, head)
	}
	batch, seq := q.Shape[0], q.Shape[1]
	if past+seq > maxPos {
		return nil, nil, fmt.Errorf("position %d outside the cache of %d", past+seq-1, maxPos)
	}
	rq, rk := newFloatRaw(q.Shape...), newFloatRaw(k.Shape...)
	copy(rq.F, q.F)
	copy(rk.F, k.F)
	for b := 0; b < batch; b++ {
		for s := 0; s < seq; s++ {
			p := past + s
			c, sn := cosC.F[p*half:(p+1)*half], sinC.F[p*half:(p+1)*half]
			for h := 0; h < nq; h++ {
				rotateHalf(rq.F[((b*seq+s)*nq+h)*head:][:2*half], c, sn, interleaved)
			}
			for h := 0; h < nkv; h++ {
				rotateHalf(rk.F[((b*seq+s)*nkv+h)*head:][:2*half], c, sn, interleaved)
			}
		}
	}
	return rq, rk, nil
}

package goonnx

import (
	"fmt"
	"math"
)

func init() { reg("Attention", opONNXAttention) }

// headView indexes [B,H,S,D] and [B,S,H*D] without transposing the data.
type headView struct {
	data                     []float32
	batch, heads, seq, width int
	flat                     bool
}

func (v headView) row(b, h, s int) []float32 {
	i := (b*v.heads+h)*v.seq + s
	if v.flat {
		i = (b*v.seq+s)*v.heads + h
	}
	return v.data[i*v.width:][:v.width]
}

func attentionSize(shape []int) (int, bool) {
	size := 1
	for _, d := range shape {
		if d < 0 || (d > 0 && size > math.MaxInt/d) {
			return 0, false
		}
		size *= d
	}
	return size, true
}

func attentionView(t *Tensor, heads int) (headView, error) {
	var v headView
	if t == nil || t.DType != Float32 {
		return v, fmt.Errorf("Attention requires FP32 tensors")
	}
	s := t.Shape
	size, ok := attentionSize(s)
	if !ok || size == 0 || size != len(t.F) {
		return v, fmt.Errorf("invalid Attention tensor size %v", s)
	}
	switch len(s) {
	case 4:
		if heads != 0 && heads != s[1] {
			return v, fmt.Errorf("head count inconsistent with %v", s)
		}
		v = headView{t.F, s[0], s[1], s[2], s[3], false}
	case 3:
		if heads <= 0 || s[2]%heads != 0 {
			return v, fmt.Errorf("invalid head count %d for %v", heads, s)
		}
		v = headView{t.F, s[0], heads, s[1], s[2] / heads, true}
	default:
		return v, fmt.Errorf("expected rank 3 or 4, got %v", s)
	}
	return v, nil
}

// ONNX Attention (opset 23+). The Microsoft projection operator is separate.
func opONNXAttention(n *node, in []*Tensor) ([]*Tensor, error) {
	if n.opset < 23 || len(in) < 3 {
		return nil, fmt.Errorf("Attention requires opset 23 and Q, K, V")
	}
	if len(in) > 6 && in[6] != nil || len(n.outputs) > 3 && n.outputs[3] != "" {
		return nil, fmt.Errorf("Attention nonpad_kv_seqlen and score output unsupported")
	}
	if n.attrInt("softmax_precision", dtFloat) != dtFloat || n.attrs["left_window_size"] != nil || n.attrs["right_window_size"] != nil {
		return nil, fmt.Errorf("unsupported Attention precision or window")
	}
	q, err := attentionView(in[0], int(n.attrInt("q_num_heads", 0)))
	if err != nil {
		return nil, err
	}
	k, err := attentionView(in[1], int(n.attrInt("kv_num_heads", 0)))
	if err != nil {
		return nil, err
	}
	v, err := attentionView(in[2], int(n.attrInt("kv_num_heads", 0)))
	if err != nil {
		return nil, err
	}
	if q.flat != k.flat || k.flat != v.flat || q.batch != k.batch || k.batch != v.batch || q.width != k.width || k.seq != v.seq || k.heads != v.heads || q.heads%k.heads != 0 {
		return nil, fmt.Errorf("incompatible Attention shapes %v %v %v", in[0].Shape, in[1].Shape, in[2].Shape)
	}
	group := q.heads / k.heads
	var mask, pk, pv *Tensor
	if len(in) > 3 {
		mask = in[3]
	}
	if len(in) > 4 {
		pk = in[4]
	}
	if len(in) > 5 {
		pv = in[5]
	}
	prefix := 0
	if (pk == nil) != (pv == nil) {
		return nil, fmt.Errorf("Attention requires paired past key/value")
	}
	if pk != nil {
		if len(pk.Shape) != 4 {
			return nil, fmt.Errorf("Attention past key must have rank 4")
		}
		prefix = pk.Shape[2]
		for i, p := range []*Tensor{pk, pv} {
			width := []int{k.width, v.width}[i]
			size, ok := attentionSize(p.Shape)
			if !ok || p.DType != Float32 || !equalShape(p.Shape, []int{k.batch, k.heads, prefix, width}) || size != len(p.F) {
				return nil, fmt.Errorf("invalid Attention past %v", p.Shape)
			}
		}
	}
	if prefix > math.MaxInt-k.seq {
		return nil, fmt.Errorf("Attention length overflow")
	}
	total := prefix + k.seq
	wantCache := len(n.outputs) > 1 && n.outputs[1] != ""
	if wantCache != (len(n.outputs) > 2 && n.outputs[2] != "") {
		return nil, fmt.Errorf("Attention requires paired present key/value")
	}
	var strides []int
	if mask != nil {
		target := []int{q.batch, q.heads, q.seq, total}
		shape, err := broadcastShape(mask.Shape, target)
		size, ok := attentionSize(mask.Shape)
		if err != nil || !equalShape(shape, target) || !ok || !((mask.DType == Bool && len(mask.I) == size) || (mask.DType == Float32 && len(mask.F) == size)) {
			return nil, fmt.Errorf("invalid Attention mask %v", mask.Shape)
		}
		strides = bstrides(mask.Shape, target)
	}
	scale := n.attrFloat("scale", float32(1/math.Sqrt(float64(q.width))))
	capValue := n.attrFloat("softcap", 0)
	if scale < 0 || capValue < 0 {
		return nil, fmt.Errorf("invalid Attention scale or softcap")
	}
	causal := n.attrInt("is_causal", 0) != 0
	if _, ok := attentionSize([]int{q.batch, q.heads, q.seq, v.width}); !ok {
		return nil, fmt.Errorf("Attention output size overflow")
	}
	shape := []int{q.batch, q.heads, q.seq, v.width}
	if q.flat {
		shape = []int{q.batch, q.seq, q.heads * v.width}
	}
	y := newFloatZero(shape...)
	dst := headView{y.F, q.batch, q.heads, q.seq, v.width, q.flat}
	outs := []*Tensor{y}
	if wantCache {
		for _, view := range []headView{k, v} {
			if _, ok := attentionSize([]int{k.batch, k.heads, total, view.width}); !ok {
				return nil, fmt.Errorf("Attention cache size overflow")
			}
			outs = append(outs, newFloatRaw(k.batch, k.heads, total, view.width))
		}
	}
	parallelFor(q.batch*k.heads, group*q.seq*total*q.width, func(lo, hi int) {
		scores := make([]float64, total)
		for bh := lo; bh < hi; bh++ {
			b, kh := bh/k.heads, bh%k.heads
			// All queries sharing a KV head belong to this worker. Append once.
			if wantCache {
				for part, view := range []headView{k, v} {
					cache := outs[part+1].F[bh*total*view.width:][:total*view.width]
					if prefix > 0 {
						copy(cache, []*Tensor{pk, pv}[part].F[bh*prefix*view.width:][:prefix*view.width])
					}
					for s := range view.seq {
						copy(cache[(prefix+s)*view.width:], view.row(b, kh, s))
					}
				}
			}
			keyValue := func(view headView, past *Tensor, j int) []float32 {
				if j < prefix {
					return past.F[(bh*prefix+j)*view.width:][:view.width]
				}
				return view.row(b, kh, j-prefix)
			}
			for h := kh * group; h < (kh+1)*group; h++ {
				for i := range q.seq {
					limit := total
					if causal {
						limit = min(limit, prefix+i+1)
					}
					query := q.row(b, h, i)
					top := math.Inf(-1)
					for j := range limit {
						key := keyValue(k, pk, j)
						var dot float32
						for d, x := range query {
							dot += x * key[d]
						}
						score := float64(dot * scale)
						if capValue > 0 {
							score = float64(capValue) * math.Tanh(score/float64(capValue))
						}
						if mask != nil {
							at := b*strides[0] + h*strides[1] + i*strides[2] + j*strides[3]
							if mask.DType == Float32 {
								score += float64(mask.F[at])
							} else if mask.I[at] == 0 {
								score = math.Inf(-1)
							}
						}
						scores[j] = score
						top = math.Max(top, score)
					}
					if math.IsInf(top, -1) {
						continue
					}
					var sum float64
					for j := range limit {
						scores[j] = math.Exp(scores[j] - top)
						sum += scores[j]
					}
					out := dst.row(b, h, i)
					for j := range limit {
						if scores[j] != 0 {
							axpy(out, keyValue(v, pv, j), float32(scores[j]/sum))
						}
					}
				}
			}
		}
	})
	return outs, nil
}

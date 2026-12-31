package goonnx

import (
	"fmt"
	"math"
	"slices"
)

func init() {
	reg("Pad", opPad)
	reg("GatherElements", opGatherElements)
	reg("ScatterElements", opScatterElements)
	reg("ScatterND", opScatterND)
	reg("NonZero", opNonZero)
	reg("TopK", opTopK)
}

// like allocates a tensor of t's element type.
func like(t *Tensor, shape ...int) *Tensor {
	if t.DType == Float32 {
		return NewFloat(shape...)
	}
	out := NewInt(shape...)
	out.DType = t.DType
	return out
}

// move copies n elements of the same type.
func move(dst *Tensor, d int, src *Tensor, s, n int) {
	if src.DType == Float32 {
		copy(dst.F[d:d+n], src.F[s:s+n])
	} else {
		copy(dst.I[d:d+n], src.I[s:s+n])
	}
}

func opPad(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	mode := n.attrString("mode", "constant")
	if mode != "constant" && mode != "reflect" {
		return nil, fmt.Errorf("Pad: mode %q is not supported", mode)
	}
	var pads []int64
	var value, axes *Tensor
	if a, ok := n.attrs["pads"]; ok { // opset < 11
		pads = a.Ints
	} else {
		pads = in[1].AsInt()
		if len(in) > 2 {
			value = in[2]
		}
		if len(in) > 3 {
			axes = in[3]
		}
	}
	r := len(x.Shape)
	ax := make([]int, 0, r)
	if axes != nil {
		for _, a := range axes.AsInt() {
			ax = append(ax, normAxis(int(a), r))
		}
	} else {
		for i := range r {
			ax = append(ax, i)
		}
	}
	if len(pads) != 2*len(ax) {
		return nil, fmt.Errorf("Pad: %d pads for %d axes", len(pads), len(ax))
	}
	begin, shape := make([]int, r), slices.Clone(x.Shape)
	for i, a := range ax {
		if a < 0 || a >= r || slices.Contains(ax[:i], a) {
			return nil, fmt.Errorf("Pad: invalid or repeated axis %d", a)
		}
		begin[a] = int(pads[i])
		shape[a] += int(pads[i] + pads[i+len(ax)])
		if shape[a] < 0 {
			return nil, fmt.Errorf("Pad: negative size on axis %d", a)
		}
	}
	if mode == "reflect" {
		// Negative pads crop first. Fold each output coordinate over the
		// surviving interval, excluding the endpoints on the return trip.
		low, width := make([]int, r), slices.Clone(x.Shape)
		for i, a := range ax {
			low[a] = max(0, -begin[a])
			width[a] += min(0, begin[a]) + min(0, int(pads[i+len(ax)]))
			if width[a] <= 0 && numel(shape) > 0 {
				return nil, fmt.Errorf("Pad: empty reflection axis %d", a)
			}
		}
		out := like(x, shape...)
		stride := strides(x.Shape)
		for dst := range out.Len() {
			rem, src := dst, 0
			for a := r - 1; a >= 0; a-- {
				pos := rem%shape[a] - max(0, begin[a])
				rem /= shape[a]
				period := 2 * (width[a] - 1)
				if period == 0 {
					pos = 0
				} else {
					pos %= period
					if pos < 0 {
						pos = -pos
					}
					pos = min(pos, period-pos)
				}
				src += (pos + low[a]) * stride[a]
			}
			move(out, dst, x, src, 1)
		}
		return []*Tensor{out}, nil
	}
	out := like(x, shape...)
	if value != nil && value.Len() > 0 {
		if x.DType == Float32 {
			v := value.AsFloat()[0]
			for i := range out.F {
				out.F[i] = v
			}
		} else {
			v := value.AsInt()[0]
			for i := range out.I {
				out.I[i] = v
			}
		}
	} else if v, ok := n.attrs["value"]; ok && x.DType == Float32 {
		for i := range out.F {
			out.F[i] = v.F
		}
	}
	if r == 0 {
		move(out, 0, x, 0, 1)
		return []*Tensor{out}, nil
	}
	// copy the runs of the last axis that survive
	last := r - 1
	lo, hi := max(0, -begin[last]), min(x.Shape[last], shape[last]-begin[last])
	os := strides(shape)
	rows := numel(x.Shape[:last])
	idx := make([]int, last)
	for row := range rows {
		rem, dst, in := row, 0, true
		for i := last - 1; i >= 0; i-- {
			idx[i], rem = rem%x.Shape[i], rem/x.Shape[i]
		}
		for i := range last {
			p := idx[i] + begin[i]
			if p < 0 || p >= shape[i] {
				in = false
				break
			}
			dst += p * os[i]
		}
		if in && hi > lo {
			move(out, dst+begin[last]+lo, x, row*x.Shape[last]+lo, hi-lo)
		}
	}
	return []*Tensor{out}, nil
}

// elementOffsets walks an indices tensor and calls fn with each element's
// position k and the offset it names in data: its own position, with the
// coordinate on axis replaced by the index.
func elementOffsets(data, ind []int, idx []int64, axis int, fn func(k, off int)) error {
	r := len(ind)
	ds := strides(data)
	pos := make([]int, r)
	for k := range numel(ind) {
		rem := k
		for i := r - 1; i >= 0; i-- {
			pos[i], rem = rem%ind[i], rem/ind[i]
		}
		off := 0
		for i := range r {
			p := pos[i]
			if i == axis {
				p = int(idx[k])
				if p < 0 {
					p += data[i]
				}
			}
			if p < 0 || p >= data[i] {
				return fmt.Errorf("index %d out of range on axis %d", p, i)
			}
			off += p * ds[i]
		}
		fn(k, off)
	}
	return nil
}

func opGatherElements(n *node, in []*Tensor) ([]*Tensor, error) {
	x, ind := in[0], in[1]
	r := len(x.Shape)
	axis := normAxis(int(n.attrInt("axis", 0)), r)
	if len(ind.Shape) != r || axis < 0 || axis >= r {
		return nil, fmt.Errorf("GatherElements: shapes %v and %v, axis %d", x.Shape, ind.Shape, axis)
	}
	out := like(x, ind.Shape...)
	err := elementOffsets(x.Shape, ind.Shape, ind.AsInt(), axis, func(k, off int) { move(out, k, x, off, 1) })
	return []*Tensor{out}, err
}

func reducer(n *node) (func(a, b float64) float64, error) {
	switch r := n.attrString("reduction", "none"); r {
	case "none":
		return nil, nil
	case "add":
		return func(a, b float64) float64 { return a + b }, nil
	case "mul":
		return func(a, b float64) float64 { return a * b }, nil
	case "max":
		return math.Max, nil
	case "min":
		return math.Min, nil
	default:
		return nil, fmt.Errorf("reduction %q is not supported", r)
	}
}

func combine(out *Tensor, d int, upd *Tensor, s int, f func(a, b float64) float64) {
	switch {
	case f == nil:
		move(out, d, upd, s, 1)
	case out.DType == Float32:
		out.F[d] = float32(f(float64(out.F[d]), float64(upd.F[s])))
	default:
		out.I[d] = int64(f(float64(out.I[d]), float64(upd.I[s])))
	}
}

func opScatterElements(n *node, in []*Tensor) ([]*Tensor, error) {
	x, ind, upd := in[0], in[1], in[2]
	r := len(x.Shape)
	axis := normAxis(int(n.attrInt("axis", 0)), r)
	if len(ind.Shape) != r || axis < 0 || axis >= r || upd.Len() != ind.Len() {
		return nil, fmt.Errorf("ScatterElements: shapes %v, %v, %v", x.Shape, ind.Shape, upd.Shape)
	}
	f, err := reducer(n)
	if err != nil {
		return nil, err
	}
	out := x.Clone()
	err = elementOffsets(x.Shape, ind.Shape, ind.AsInt(), axis, func(k, off int) { combine(out, off, upd, k, f) })
	return []*Tensor{out}, err
}

func opScatterND(n *node, in []*Tensor) ([]*Tensor, error) {
	x, ind, upd := in[0], in[1], in[2]
	f, err := reducer(n)
	if err != nil {
		return nil, err
	}
	if len(ind.Shape) == 0 {
		return nil, fmt.Errorf("ScatterND: scalar indices")
	}
	depth := ind.Shape[len(ind.Shape)-1]
	if depth > len(x.Shape) {
		return nil, fmt.Errorf("ScatterND: index depth %d for shape %v", depth, x.Shape)
	}
	slice := numel(x.Shape[depth:])
	count := numel(ind.Shape[:len(ind.Shape)-1])
	if upd.Len() != count*slice {
		return nil, fmt.Errorf("ScatterND: updates %v for indices %v", upd.Shape, ind.Shape)
	}
	out := x.Clone()
	xs, idx := strides(x.Shape), ind.AsInt()
	for k := range count {
		off := 0
		for d := range depth {
			p := int(idx[k*depth+d])
			if p < 0 {
				p += x.Shape[d]
			}
			if p < 0 || p >= x.Shape[d] {
				return nil, fmt.Errorf("ScatterND: index %d out of range on axis %d", p, d)
			}
			off += p * xs[d]
		}
		if f == nil {
			move(out, off, upd, k*slice, slice)
			continue
		}
		for j := range slice {
			combine(out, off+j, upd, k*slice+j, f)
		}
	}
	return []*Tensor{out}, nil
}

func opNonZero(_ *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	r := len(x.Shape)
	var hits []int
	for k := range x.Len() {
		if x.DType == Float32 && x.F[k] != 0 || x.DType != Float32 && x.I[k] != 0 {
			hits = append(hits, k)
		}
	}
	out := NewInt(r, len(hits))
	st := strides(x.Shape)
	for j, k := range hits {
		for d := range r {
			out.I[d*len(hits)+j] = int64(k / st[d] % x.Shape[d])
		}
	}
	return []*Tensor{out}, nil
}

func opTopK(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	r := len(x.Shape)
	axis := normAxis(int(n.attrInt("axis", -1)), r)
	k := int(n.attrInt("k", 0))
	if len(in) > 1 && in[1] != nil {
		k = int(in[1].AsInt()[0])
	}
	if axis < 0 || axis >= r || k < 0 || k > x.Shape[axis] {
		return nil, fmt.Errorf("TopK: k %d on axis %d of %v", k, axis, x.Shape)
	}
	largest := n.attrInt("largest", 1) != 0
	shape := slices.Clone(x.Shape)
	shape[axis] = k
	values, indices := like(x, shape...), NewInt(shape...)
	outer, inner, size := numel(x.Shape[:axis]), numel(x.Shape[axis+1:]), x.Shape[axis]
	xf := x.AsFloat()
	parallelFor(outer*inner, size, func(from, to int) {
		order := make([]int, 0, size)
		for line := from; line < to; line++ {
			o, j := line/inner, line%inner
			base := o*size*inner + j
			// before reports that element a comes strictly ahead of b.
			before := func(a, b int) bool {
				p, q := xf[base+a*inner], xf[base+b*inner]
				if largest {
					return p > q
				}
				return p < q
			}
			order = order[:0]
			if k < size/8 {
				// Keep the best k in order as the line goes by. Ties keep
				// index order, as onnxruntime's do.
				for i := range size {
					if len(order) == k && (k == 0 || !before(i, order[k-1])) {
						continue
					}
					at := len(order)
					for at > 0 && before(i, order[at-1]) {
						at--
					}
					if len(order) < k {
						order = append(order, 0)
					}
					copy(order[at+1:], order[at:])
					order[at] = i
				}
			} else {
				for i := range size {
					order = append(order, i)
				}
				slices.SortStableFunc(order, func(a, b int) int {
					switch {
					case before(a, b):
						return -1
					case before(b, a):
						return 1
					}
					return 0
				})
			}
			for i := range k {
				d := (o*k+i)*inner + j
				move(values, d, x, base+order[i]*inner, 1)
				indices.I[d] = int64(order[i])
			}
		}
	})
	return []*Tensor{values, indices}, nil
}

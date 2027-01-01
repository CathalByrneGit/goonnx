package goonnx

import (
	"fmt"
	"math"
)

func init() {
	reg("Constant", opConstant)
	reg("Identity", func(n *node, in []*Tensor) ([]*Tensor, error) { return []*Tensor{in[0]}, nil })
	reg("Dropout", func(n *node, in []*Tensor) ([]*Tensor, error) { return []*Tensor{in[0]}, nil })
	reg("Shape", opShape)
	reg("Size", func(n *node, in []*Tensor) ([]*Tensor, error) {
		return []*Tensor{FromInts([]int64{int64(in[0].Len())})}, nil
	})
	reg("Reshape", opReshape)
	reg("Flatten", opFlatten)
	reg("Squeeze", opSqueeze)
	reg("Unsqueeze", opUnsqueeze)
	reg("Concat", opConcat)
	reg("Transpose", opTranspose)
	reg("Slice", opSlice)
	reg("Gather", opGather)
	reg("Cast", opCast)
	reg("ConstantOfShape", opConstantOfShape)
	reg("Expand", opExpand)
	reg("Range", opRange)
	reg("Split", opSplit)
	reg("Tile", opTile)
	reg("DepthToSpace", opDepthToSpace)
	reg("SpaceToDepth", opSpaceToDepth)
}

func opConstant(n *node, in []*Tensor) ([]*Tensor, error) {
	if a, ok := n.attrs["value"]; ok && a.T != nil {
		t, err := a.T.toTensor(extSource{dir: "."})
		return []*Tensor{t}, err
	}
	if a, ok := n.attrs["value_float"]; ok {
		return []*Tensor{FromFloats([]float32{a.F})}, nil
	}
	if a, ok := n.attrs["value_floats"]; ok {
		return []*Tensor{FromFloats(append([]float32(nil), a.Floats...), len(a.Floats))}, nil
	}
	if a, ok := n.attrs["value_int"]; ok {
		return []*Tensor{FromInts([]int64{a.I})}, nil
	}
	if a, ok := n.attrs["value_ints"]; ok {
		return []*Tensor{FromInts(append([]int64(nil), a.Ints...), len(a.Ints))}, nil
	}
	return nil, fmt.Errorf("unsupported Constant attribute")
}

func opShape(n *node, in []*Tensor) ([]*Tensor, error) {
	r := len(in[0].Shape)
	start := normAxis(int(n.attrInt("start", 0)), r)
	end := r
	if n.hasAttr("end") {
		end = normAxis(int(n.attrInt("end", 0)), r)
	}
	start, end = max(0, min(start, r)), max(0, min(end, r))
	out := make([]int64, 0, r)
	for _, d := range in[0].Shape[start:max(start, end)] {
		out = append(out, int64(d))
	}
	return []*Tensor{FromInts(out, len(out))}, nil
}

func opReshape(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	var spec []int64
	if n.opset < 5 {
		spec = n.attrInts("shape")
	} else {
		spec = in[1].AsInt()
	}
	allowZero := n.attrInt("allowzero", 0) == 1
	shape := make([]int, len(spec))
	neg := -1
	known := 1
	for i, s := range spec {
		switch {
		case s == 0 && !allowZero:
			if i >= len(x.Shape) {
				return nil, fmt.Errorf("reshape: 0 at dim %d beyond input rank", i)
			}
			shape[i] = x.Shape[i]
		case s == -1:
			neg = i
			shape[i] = 1
			continue
		default:
			shape[i] = int(s)
		}
		known *= shape[i]
	}
	if neg >= 0 {
		if known == 0 {
			shape[neg] = 0
		} else {
			shape[neg] = x.Len() / known
		}
	}
	if numel(shape) != x.Len() {
		return nil, fmt.Errorf("reshape: cannot reshape %v to %v", x.Shape, spec)
	}
	return []*Tensor{x.Reshaped(shape...)}, nil
}

func opFlatten(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	axis := normAxis(int(n.attrInt("axis", 1)), len(x.Shape))
	return []*Tensor{x.Reshaped(numel(x.Shape[:axis]), numel(x.Shape[axis:]))}, nil
}

func axesArg(n *node, in []*Tensor, idx int) []int64 {
	if n.opset >= 13 && len(in) > idx && in[idx] != nil {
		return in[idx].AsInt()
	}
	return n.attrInts("axes")
}

func opSqueeze(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	axes := axesArg(n, in, 1)
	drop := map[int]bool{}
	if len(axes) == 0 {
		for i, d := range x.Shape {
			if d == 1 {
				drop[i] = true
			}
		}
	}
	for _, a := range axes {
		drop[normAxis(int(a), len(x.Shape))] = true
	}
	var shape []int
	for i, d := range x.Shape {
		if !drop[i] {
			shape = append(shape, d)
		}
	}
	return []*Tensor{x.Reshaped(shape...)}, nil
}

func opUnsqueeze(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	axes := axesArg(n, in, 1)
	r := len(x.Shape) + len(axes)
	ins := map[int]bool{}
	for _, a := range axes {
		ins[normAxis(int(a), r)] = true
	}
	shape := make([]int, 0, r)
	j := 0
	for i := 0; i < r; i++ {
		if ins[i] {
			shape = append(shape, 1)
		} else {
			shape = append(shape, x.Shape[j])
			j++
		}
	}
	return []*Tensor{x.Reshaped(shape...)}, nil
}

func opConcat(n *node, in []*Tensor) ([]*Tensor, error) {
	var parts []*Tensor
	for _, t := range in {
		if t != nil && (t.Len() > 0 || len(parts) == 0) {
			parts = append(parts, t)
		}
	}
	return []*Tensor{concat(parts, int(n.attrInt("axis", 0)))}, nil
}

func concat(parts []*Tensor, axis int) *Tensor {
	first := parts[0]
	axis = normAxis(axis, len(first.Shape))
	shape := append([]int(nil), first.Shape...)
	shape[axis] = 0
	isF := false
	for _, p := range parts {
		shape[axis] += p.Shape[axis]
		if p.DType == Float32 {
			isF = true
		}
	}
	outer := numel(shape[:axis])
	inner := numel(shape[axis+1:])
	var out *Tensor
	if isF {
		out = newFloatZero(shape...)
	} else {
		out = NewInt(shape...)
		out.DType = first.DType
	}
	rowOut := shape[axis] * inner
	off := 0
	for _, p := range parts {
		w := p.Shape[axis] * inner
		if isF {
			pf := p.AsFloat()
			for o := 0; o < outer; o++ {
				copy(out.F[o*rowOut+off:o*rowOut+off+w], pf[o*w:(o+1)*w])
			}
		} else {
			for o := 0; o < outer; o++ {
				copy(out.I[o*rowOut+off:o*rowOut+off+w], p.I[o*w:(o+1)*w])
			}
		}
		off += w
	}
	return out
}

func opTranspose(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	perm := toInts(n.attrInts("perm"))
	if len(perm) == 0 {
		perm = make([]int, len(x.Shape))
		for i := range perm {
			perm[i] = len(perm) - 1 - i
		}
	}
	return []*Tensor{transpose(x, perm)}, nil
}

func transpose(x *Tensor, perm []int) *Tensor {
	r := len(x.Shape)
	shape := make([]int, r)
	for i, p := range perm {
		shape[i] = x.Shape[p]
	}
	ist := strides(x.Shape)
	pst := make([]int, r) // input stride for each output dim
	for i, p := range perm {
		pst[i] = ist[p]
	}
	var out *Tensor
	if x.DType == Float32 {
		out = newFloatRaw(shape...) // every element written below
	} else {
		out = NewInt(shape...)
		out.DType = x.DType
	}
	if r == 0 {
		if x.DType == Float32 {
			out.F[0] = x.F[0]
		} else {
			out.I[0] = x.I[0]
		}
		return out
	}
	inner := shape[r-1]
	is := pst[r-1]
	outerShape := shape[:r-1]
	outer := numel(outerShape)
	parallelFor(outer, inner, func(lo, hi int) {
		idx := make([]int, r-1)
		// unravel lo
		rem := lo
		for d := r - 2; d >= 0; d-- {
			idx[d] = rem % outerShape[d]
			rem /= outerShape[d]
		}
		for o := lo; o < hi; o++ {
			base := 0
			for d := 0; d < r-1; d++ {
				base += idx[d] * pst[d]
			}
			if x.DType == Float32 {
				dst := out.F[o*inner : (o+1)*inner]
				for j := range dst {
					dst[j] = x.F[base+j*is]
				}
			} else {
				dst := out.I[o*inner : (o+1)*inner]
				for j := range dst {
					dst[j] = x.I[base+j*is]
				}
			}
			for d := r - 2; d >= 0; d-- {
				idx[d]++
				if idx[d] < outerShape[d] {
					break
				}
				idx[d] = 0
			}
		}
	})
	return out
}

func opSlice(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	var starts, ends, axes, steps []int64
	if n.opset < 10 {
		starts, ends, axes = n.attrInts("starts"), n.attrInts("ends"), n.attrInts("axes")
	} else {
		starts, ends = in[1].AsInt(), in[2].AsInt()
		if len(in) > 3 && in[3] != nil {
			axes = in[3].AsInt()
		}
		if len(in) > 4 && in[4] != nil {
			steps = in[4].AsInt()
		}
	}
	r := len(x.Shape)
	st := make([]int, r)
	en := make([]int, r)
	sp := make([]int, r)
	for i := 0; i < r; i++ {
		st[i], en[i], sp[i] = 0, x.Shape[i], 1
	}
	for i := range starts {
		ax := i
		if axes != nil {
			ax = normAxis(int(axes[i]), r)
		}
		step := int64(1)
		if steps != nil {
			step = steps[i]
		}
		d := int64(x.Shape[ax])
		s, e := starts[i], ends[i]
		if s < 0 {
			s += d
		}
		if e < 0 {
			e += d
		}
		if step > 0 {
			s = max(0, min(s, d))
			e = max(0, min(e, d))
		} else {
			s = max(-1, min(s, d-1))
			e = max(-1, min(e, d-1))
		}
		st[ax], en[ax], sp[ax] = int(s), int(e), int(step)
	}
	shape := make([]int, r)
	for i := 0; i < r; i++ {
		var l int
		if sp[i] > 0 {
			l = (en[i] - st[i] + sp[i] - 1) / sp[i]
		} else {
			l = (st[i] - en[i] - sp[i] - 1) / -sp[i]
		}
		shape[i] = max(0, l)
	}
	var out *Tensor
	if x.DType == Float32 {
		out = newFloatZero(shape...)
	} else {
		out = NewInt(shape...)
		out.DType = x.DType
	}
	total := numel(shape)
	if total == 0 {
		return []*Tensor{out}, nil
	}
	ist := strides(x.Shape)
	idx := make([]int, r)
	for o := 0; o < total; o++ {
		off := 0
		for d := 0; d < r; d++ {
			off += (st[d] + idx[d]*sp[d]) * ist[d]
		}
		if x.DType == Float32 {
			out.F[o] = x.F[off]
		} else {
			out.I[o] = x.I[off]
		}
		for d := r - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < shape[d] {
				break
			}
			idx[d] = 0
		}
	}
	return []*Tensor{out}, nil
}

func opGather(n *node, in []*Tensor) ([]*Tensor, error) {
	x, ind := in[0], in[1]
	axis := normAxis(int(n.attrInt("axis", 0)), len(x.Shape))
	idx := ind.AsInt()
	shape := append([]int(nil), x.Shape[:axis]...)
	shape = append(shape, ind.Shape...)
	shape = append(shape, x.Shape[axis+1:]...)
	outer := numel(x.Shape[:axis])
	inner := numel(x.Shape[axis+1:])
	ax := x.Shape[axis]
	var out *Tensor
	if x.DType == Float32 {
		out = newFloatZero(shape...)
	} else {
		out = NewInt(shape...)
		out.DType = x.DType
	}
	k := 0
	for o := 0; o < outer; o++ {
		for _, i := range idx {
			if i < 0 {
				i += int64(ax)
			}
			src := (o*ax + int(i)) * inner
			if x.DType == Float32 {
				copy(out.F[k:k+inner], x.F[src:src+inner])
			} else {
				copy(out.I[k:k+inner], x.I[src:src+inner])
			}
			k += inner
		}
	}
	return []*Tensor{out}, nil
}

func opCast(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	to := n.attrInt("to", dtFloat)
	switch to {
	case dtBF16:
		out := NewFloat(x.Shape...)
		for i, v := range x.AsFloat() {
			out.F[i] = expandBF(roundBF(v))
		}
		return []*Tensor{out}, nil
	case dtFloat, dtDouble, dtFloat16:
		if x.DType == Float32 {
			return []*Tensor{x}, nil
		}
		return []*Tensor{FromFloats(x.AsFloat(), x.Shape...)}, nil
	case dtBool:
		out := &Tensor{DType: Bool, Shape: append([]int(nil), x.Shape...), I: make([]int64, x.Len())}
		if x.DType == Float32 {
			for i, v := range x.F {
				if v != 0 {
					out.I[i] = 1
				}
			}
		} else {
			for i, v := range x.I {
				if v != 0 {
					out.I[i] = 1
				}
			}
		}
		return []*Tensor{out}, nil
	default:
		if x.DType == Float32 {
			out := NewInt(x.Shape...)
			for i, v := range x.F {
				out.I[i] = int64(v) // truncation toward zero, like C
			}
			return []*Tensor{out}, nil
		}
		return []*Tensor{{DType: Int64, Shape: x.Shape, I: x.I}}, nil
	}
}

func opConstantOfShape(n *node, in []*Tensor) ([]*Tensor, error) {
	shape := toInts(in[0].AsInt())
	if a, ok := n.attrs["value"]; ok && a.T != nil {
		v, err := a.T.toTensor(extSource{dir: "."})
		if err != nil {
			return nil, err
		}
		if v.DType == Float32 {
			out := newFloatZero(shape...)
			for i := range out.F {
				out.F[i] = v.F[0]
			}
			return []*Tensor{out}, nil
		}
		out := NewInt(shape...)
		out.DType = v.DType
		for i := range out.I {
			out.I[i] = v.I[0]
		}
		return []*Tensor{out}, nil
	}
	return []*Tensor{newFloatZero(shape...)}, nil
}

func opExpand(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	shape, err := broadcastShape(x.Shape, toInts(in[1].AsInt()))
	if err != nil {
		return nil, err
	}
	var zero *Tensor
	if x.DType == Float32 {
		zero = newFloatZero(shape...)
	} else {
		zero = NewInt(shape...)
	}
	out, err := binaryOp(opAdd, x, zero)
	if err == nil && x.DType == Bool {
		out.DType = Bool
	}
	return []*Tensor{out}, err
}

func opRange(n *node, in []*Tensor) ([]*Tensor, error) {
	if in[0].DType == Float32 {
		s, l, d := in[0].F[0], in[1].AsFloat()[0], in[2].AsFloat()[0]
		cnt := int(math.Max(math.Ceil(float64((l-s)/d)), 0))
		out := newFloatZero(cnt)
		for i := range out.F {
			out.F[i] = s + float32(i)*d
		}
		return []*Tensor{out}, nil
	}
	s, l, d := in[0].I[0], in[1].AsInt()[0], in[2].AsInt()[0]
	cnt := int(math.Max(math.Ceil(float64(l-s)/float64(d)), 0))
	out := NewInt(cnt)
	for i := range out.I {
		out.I[i] = s + int64(i)*d
	}
	return []*Tensor{out}, nil
}

func opSplit(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	axis := normAxis(int(n.attrInt("axis", 0)), len(x.Shape))
	var sizes []int64
	if n.opset >= 13 && len(in) > 1 && in[1] != nil {
		sizes = in[1].AsInt()
	} else {
		sizes = n.attrInts("split")
	}
	nout := len(n.outputs)
	if len(sizes) == 0 {
		d := x.Shape[axis]
		chunk := (d + nout - 1) / nout
		for i := 0; i < nout; i++ {
			sizes = append(sizes, int64(min(chunk, d-i*chunk)))
		}
	}
	outs := make([]*Tensor, len(sizes))
	start := int64(0)
	for i, s := range sizes {
		sl, err := opSlice(&node{opset: 13}, []*Tensor{x, FromInts([]int64{start}, 1), FromInts([]int64{start + s}, 1), FromInts([]int64{int64(axis)}, 1)})
		if err != nil {
			return nil, err
		}
		outs[i] = sl[0]
		start += s
	}
	return outs, nil
}

func opTile(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	reps := toInts(in[1].AsInt())
	out := x
	for ax, r := range reps {
		if r == 1 {
			continue
		}
		parts := make([]*Tensor, r)
		for i := range parts {
			parts[i] = out
		}
		out = concat(parts, ax)
	}
	return []*Tensor{out}, nil
}

// opDepthToSpace moves channel blocks into blocksize×blocksize spatial
// tiles, in DCR (default) or CRD order.
func opDepthToSpace(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	if len(x.Shape) != 4 {
		return nil, fmt.Errorf("DepthToSpace: want rank 4, got %v", x.Shape)
	}
	b := int(n.attrInt("blocksize", 0))
	N, C, H, W := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	if b <= 0 || C%(b*b) != 0 {
		return nil, fmt.Errorf("DepthToSpace: %d channels not divisible by blocksize² (%d)", C, b)
	}
	c := C / (b * b)
	var t *Tensor
	if n.attrString("mode", "DCR") == "CRD" {
		t = transpose(x.Reshaped(N, c, b, b, H, W), []int{0, 1, 4, 2, 5, 3})
	} else {
		t = transpose(x.Reshaped(N, b, b, c, H, W), []int{0, 3, 4, 1, 5, 2})
	}
	return []*Tensor{t.Reshaped(N, c, H*b, W*b)}, nil
}

// opSpaceToDepth is the inverse of DepthToSpace in DCR order.
func opSpaceToDepth(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	if len(x.Shape) != 4 {
		return nil, fmt.Errorf("SpaceToDepth: want rank 4, got %v", x.Shape)
	}
	b := int(n.attrInt("blocksize", 0))
	N, C, H, W := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	if b <= 0 || H%b != 0 || W%b != 0 {
		return nil, fmt.Errorf("SpaceToDepth: %dx%d not divisible by blocksize %d", H, W, b)
	}
	t := transpose(x.Reshaped(N, C, H/b, b, W/b, b), []int{0, 3, 5, 1, 2, 4})
	return []*Tensor{t.Reshaped(N, C*b*b, H/b, W/b)}, nil
}

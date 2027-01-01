package goonnx

import (
	"fmt"
	"math"
)

func init() {
	reg("MatMul", opMatMul)
	reg("Gemm", opGemm)
	reg("Softmax", func(n *node, in []*Tensor) ([]*Tensor, error) { return softmax(n, in[0], false) })
	reg("LogSoftmax", func(n *node, in []*Tensor) ([]*Tensor, error) { return softmax(n, in[0], true) })
	for _, name := range []string{"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL2", "ReduceSumSquare", "ReduceLogSumExp"} {
		name := name
		reg(name, func(n *node, in []*Tensor) ([]*Tensor, error) { return reduce(n, name, in) })
	}
	reg("ArgMax", func(n *node, in []*Tensor) ([]*Tensor, error) { return argReduce(n, in[0], true) })
	reg("ArgMin", func(n *node, in []*Tensor) ([]*Tensor, error) { return argReduce(n, in[0], false) })
	reg("LayerNormalization", opLayerNorm)
}

func opMatMul(n *node, in []*Tensor) ([]*Tensor, error) {
	if n.bf16 {
		return matmulBF(n, in[0], in[1])
	}
	aux, _ := n.aux.(*matmulAux)
	out, err := matmulBias(in[0], in[1], aux, n.packed)
	if err != nil {
		return nil, err
	}
	return []*Tensor{out}, nil
}

func matmul(a, b *Tensor) (*Tensor, error) { return matmulBias(a, b, nil, nil) }

// matmulBias is matmul adding bias (over the last axis, nil for none) to each
// output row as gemm finishes it.
func matmulBias(a, b *Tensor, aux *matmulAux, packed []float32) (*Tensor, error) {
	var epi rowEpi
	if aux != nil {
		epi = func(_, j0 int, c []float32) {
			if aux.bias != nil {
				bb := aux.bias[j0 : j0+len(c)]
				for j := range c {
					c[j] = bb[j] + c[j]
				}
			}
			aux.act.apply(c)
		}
	}
	as, bs := append([]int(nil), a.Shape...), append([]int(nil), b.Shape...)
	af, bf := a.AsFloat(), b.AsFloat()
	squeezeA, squeezeB := false, false
	if len(as) == 1 {
		as = []int{1, as[0]}
		squeezeA = true
	}
	if len(bs) == 1 {
		bs = []int{bs[0], 1}
		squeezeB = true
	}
	M, K := as[len(as)-2], as[len(as)-1]
	K2, N := bs[len(bs)-2], bs[len(bs)-1]
	if K != K2 {
		return nil, fmt.Errorf("matmul: shape mismatch %v x %v", a.Shape, b.Shape)
	}
	batchA, batchB := as[:len(as)-2], bs[:len(bs)-2]
	batch, err := broadcastShape(batchA, batchB)
	if err != nil {
		return nil, err
	}
	outShape := append(append([]int(nil), batch...), M, N)
	out := newFloatRaw(outShape...) // gemmEpi writes all of C
	nb := numel(batch)
	if len(batchB) == 0 || numel(batchB) == 1 && len(batchA) >= len(batchB) && equalShape(batch, batchA) {
		// fold A's batch into rows: one big GEMM
		dense(nb*M, N, K, af, bf, packed, out.F, epi)
	} else {
		sa, sb := bstrides(batchA, batch), bstrides(batchB, batch)
		idx := make([]int, len(batch))
		for i := 0; i < nb; i++ {
			ao, bo := 0, 0
			for d := range batch {
				ao += idx[d] * sa[d]
				bo += idx[d] * sb[d]
			}
			gemmEpi(M, N, K, af[ao*M*K:(ao+1)*M*K], bf[bo*K*N:(bo+1)*K*N], out.F[i*M*N:(i+1)*M*N], false, true, epi)
			for d := len(batch) - 1; d >= 0; d-- {
				idx[d]++
				if idx[d] < batch[d] {
					break
				}
				idx[d] = 0
			}
		}
	}
	final := outShape
	if squeezeA {
		final = append(append([]int(nil), batch...), N)
		if squeezeB {
			final = batch
		}
	} else if squeezeB {
		final = append(append([]int(nil), batch...), M)
	}
	return out.Reshaped(final...), nil
}

func transpose2D(x []float32, r, c int) []float32 {
	out := make([]float32, r*c)
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			out[j*r+i] = x[i*c+j]
		}
	}
	return out
}

func opGemm(n *node, in []*Tensor) ([]*Tensor, error) {
	a, b := in[0], in[1]
	alpha := n.attrFloat("alpha", 1)
	beta := n.attrFloat("beta", 1)
	af, bf := a.AsFloat(), b.AsFloat()
	M, K := a.Shape[0], a.Shape[1]
	if n.attrInt("transA", 0) == 1 {
		af = transpose2D(af, M, K)
		M, K = K, M
	}
	K2, N := b.Shape[0], b.Shape[1]
	if n.attrInt("transB", 0) == 1 {
		if cached, ok := n.aux.([]float32); ok {
			bf = cached
		} else if n.packed == nil {
			bf = transpose2D(bf, K2, N)
		}
		K2, N = N, K2
	}
	if K != K2 {
		return nil, fmt.Errorf("gemm: shape mismatch")
	}
	out := newFloatRaw(M, N) // sgemm writes all of C
	dense(M, N, K, af, bf, n.packed, out.F, nil)
	if alpha != 1 {
		scaleSlice(out.F, alpha)
	}
	if len(in) > 2 && in[2] != nil && beta != 0 {
		c := in[2]
		if beta != 1 {
			c = c.Clone()
			for i := range c.F {
				c.F[i] *= beta
			}
		}
		return []*Tensor{must(binaryOp(opAdd, out, c))}, nil
	}
	return []*Tensor{out}, nil
}

func init() {
	preparers["Gemm"] = func(n *node, consts map[string]*Tensor) {
		if n.packed != nil || n.attrInt("transB", 0) != 1 {
			return
		}
		if b, ok := consts[n.inputs[1]]; ok {
			n.aux = transpose2D(b.AsFloat(), b.Shape[0], b.Shape[1])
		}
	}
}

func must(t *Tensor, err error) *Tensor {
	if err != nil {
		panic(err)
	}
	return t
}

func softmax(n *node, x *Tensor, logOut bool) ([]*Tensor, error) {
	r := len(x.Shape)
	def := int64(-1)
	if n.opset < 13 {
		def = 1
	}
	axis := normAxis(int(n.attrInt("axis", def)), r)
	var outer, length, inner int
	if n.opset < 13 {
		outer, length, inner = numel(x.Shape[:axis]), numel(x.Shape[axis:]), 1
	} else {
		outer, length, inner = numel(x.Shape[:axis]), x.Shape[axis], numel(x.Shape[axis+1:])
	}
	out := newFloatRaw(x.Shape...) // every element written below
	parallelFor(outer*inner, length*4, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			o, i := t/inner, t%inner
			base := o*length*inner + i
			m := float32(math.Inf(-1))
			for k := 0; k < length; k++ {
				m = max(m, x.F[base+k*inner])
			}
			var s float64
			for k := 0; k < length; k++ {
				e := math.Exp(float64(x.F[base+k*inner] - m))
				out.F[base+k*inner] = float32(e)
				s += e
			}
			if logOut {
				ls := float32(math.Log(s))
				for k := 0; k < length; k++ {
					out.F[base+k*inner] = x.F[base+k*inner] - m - ls
				}
			} else {
				inv := float32(1 / s)
				if inner == 1 {
					scaleSlice(out.F[base:base+length], inv)
					continue
				}
				for k := 0; k < length; k++ {
					out.F[base+k*inner] *= inv
				}
			}
		}
	})
	return []*Tensor{out}, nil
}

func reduceAxes(n *node, in []*Tensor, r int, sumStyleInput bool) ([]bool, bool) {
	var axes []int64
	if (sumStyleInput || n.opset >= 18) && len(in) > 1 && in[1] != nil {
		axes = in[1].AsInt()
	} else if !(sumStyleInput || n.opset >= 18) {
		axes = n.attrInts("axes")
	}
	red := make([]bool, r)
	if len(axes) == 0 {
		if n.attrInt("noop_with_empty_axes", 0) == 1 {
			return red, true
		}
		for i := range red {
			red[i] = true
		}
	}
	for _, a := range axes {
		red[normAxis(int(a), r)] = true
	}
	return red, false
}

func reduce(n *node, name string, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	r := len(x.Shape)
	red, noop := reduceAxes(n, in, r, name == "ReduceSum" && n.opset >= 13)
	if noop {
		return []*Tensor{x}, nil
	}
	keep := n.attrInt("keepdims", 1) == 1
	outShape := make([]int, 0, r)
	keptShape := make([]int, r)
	count := 1
	for i, d := range x.Shape {
		if red[i] {
			keptShape[i] = 1
			count *= d
			if keep {
				outShape = append(outShape, 1)
			}
		} else {
			keptShape[i] = d
			outShape = append(outShape, d)
		}
	}
	xf := x.AsFloat()
	acc := make([]float64, numel(keptShape))
	init := 0.0
	switch name {
	case "ReduceMax", "ReduceLogSumExp":
		init = math.Inf(-1)
	case "ReduceMin":
		init = math.Inf(1)
	case "ReduceProd":
		init = 1
	}
	for i := range acc {
		acc[i] = init
	}
	// fast path: reducing only the trailing contiguous block
	trailing := 0
	for i := r - 1; i >= 0 && red[i]; i-- {
		trailing++
	}
	contiguous := trailing > 0
	for i := 0; i < r-trailing; i++ {
		if red[i] {
			contiguous = false
		}
	}
	apply := func(a *float64, v float64) {
		switch name {
		case "ReduceMean", "ReduceSum":
			*a += v
		case "ReduceMax":
			*a = math.Max(*a, v)
		case "ReduceMin":
			*a = math.Min(*a, v)
		case "ReduceProd":
			*a *= v
		case "ReduceL2", "ReduceSumSquare":
			*a += v * v
		}
	}
	if contiguous {
		inner := numel(x.Shape[r-trailing:])
		parallelFor(len(acc), inner, func(lo, hi int) {
			for o := lo; o < hi; o++ {
				a := acc[o]
				if name == "ReduceLogSumExp" {
					acc[o] = logSumExp(xf[o*inner : (o+1)*inner])
					continue
				}
				for _, v := range xf[o*inner : (o+1)*inner] {
					apply(&a, float64(v))
				}
				acc[o] = a
			}
		})
	} else {
		ost := bstrides(keptShape, x.Shape)
		// each calls f with every element and where it accumulates
		each := func(f func(off int, v float32)) {
			idx := make([]int, r)
			for _, v := range xf {
				off := 0
				for d := 0; d < r; d++ {
					off += idx[d] * ost[d]
				}
				f(off, v)
				for d := r - 1; d >= 0; d-- {
					idx[d]++
					if idx[d] < x.Shape[d] {
						break
					}
					idx[d] = 0
				}
			}
		}
		if name == "ReduceLogSumExp" {
			// about the largest, as logSumExp does
			each(func(off int, v float32) { acc[off] = math.Max(acc[off], float64(v)) })
			sum := make([]float64, len(acc))
			each(func(off int, v float32) {
				if d := float64(v) - acc[off]; d > -40 {
					sum[off] += math.Exp(d)
				}
			})
			for i, m := range acc {
				if !math.IsInf(m, 0) && !math.IsNaN(m) {
					acc[i] = m + math.Log(sum[i])
				}
			}
		} else {
			each(func(off int, v float32) { apply(&acc[off], float64(v)) })
		}
	}
	out := newFloatZero(outShape...)
	for i, a := range acc {
		switch name {
		case "ReduceMean":
			a /= float64(count)
		case "ReduceL2":
			a = math.Sqrt(a)
		}
		out.F[i] = float32(a)
	}
	return []*Tensor{out}, nil
}

// logSumExp is log(sum(exp(v))), computed about the largest v.
func logSumExp(v []float32) float64 {
	m := float32(math.Inf(-1))
	for _, x := range v {
		m = max(m, x)
	}
	if math.IsInf(float64(m), 0) || m != m {
		return float64(m)
	}
	s := 0.0
	for _, x := range v {
		// terms this far below the largest do not reach a float32
		if d := float64(x - m); d > -40 {
			s += math.Exp(d)
		}
	}
	return float64(m) + math.Log(s)
}

func argReduce(n *node, x *Tensor, isMax bool) ([]*Tensor, error) {
	r := len(x.Shape)
	axis := normAxis(int(n.attrInt("axis", 0)), r)
	keep := n.attrInt("keepdims", 1) == 1
	outer, length, inner := numel(x.Shape[:axis]), x.Shape[axis], numel(x.Shape[axis+1:])
	var shape []int
	for i, d := range x.Shape {
		if i == axis {
			if keep {
				shape = append(shape, 1)
			}
		} else {
			shape = append(shape, d)
		}
	}
	out := NewInt(shape...)
	xf := x.AsFloat()
	for o := 0; o < outer; o++ {
		for i := 0; i < inner; i++ {
			best, bi := xf[o*length*inner+i], 0
			for k := 1; k < length; k++ {
				v := xf[(o*length+k)*inner+i]
				if (isMax && v > best) || (!isMax && v < best) {
					best, bi = v, k
				}
			}
			out.I[o*inner+i] = int64(bi)
		}
	}
	return []*Tensor{out}, nil
}

func opLayerNorm(n *node, in []*Tensor) ([]*Tensor, error) {
	x, scale := in[0], in[1]
	var bias *Tensor
	if len(in) > 2 {
		bias = in[2]
	}
	axis := normAxis(int(n.attrInt("axis", -1)), len(x.Shape))
	eps := float64(n.attrFloat("epsilon", 1e-5))
	outer, inner := numel(x.Shape[:axis]), numel(x.Shape[axis:])
	out := newFloatRaw(x.Shape...) // every row written below
	parallelFor(outer, inner*4, func(lo, hi int) {
		for o := lo; o < hi; o++ {
			src := x.F[o*inner : (o+1)*inner]
			dst := out.F[o*inner : (o+1)*inner]
			var mean, v float64
			for _, a := range src {
				mean += float64(a)
			}
			mean /= float64(inner)
			for _, a := range src {
				d := float64(a) - mean
				v += d * d
			}
			inv := 1 / math.Sqrt(v/float64(inner)+eps)
			start := 0
			if bias != nil {
				start = vectorNorm(dst, src, scale.F, bias.F, mean, inv)
			}
			for i := start; i < len(src); i++ {
				a := src[i]
				y := float32((float64(a) - mean) * inv)
				y *= scale.F[i%len(scale.F)]
				if bias != nil {
					y += bias.F[i%len(bias.F)]
				}
				dst[i] = y
			}
		}
	})
	return []*Tensor{out}, nil
}

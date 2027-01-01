package goonnx

import (
	"fmt"
	"math"
)

var registry = map[string]opFunc{}
var preparers = map[string]func(n *node, consts map[string]*Tensor){}

func reg(name string, fn opFunc) { registry[name] = fn }

type binOp int

const (
	opAdd binOp = iota
	opSub
	opMul
	opDiv
	opPow
	opMax
	opMin
	opMod
	opEqual
	opLess
	opGreater
	opLessEq
	opGreaterEq
	opAnd
	opOr
	opXor
)

func (o binOp) isCompare() bool { return o >= opEqual }

func init() {
	for name, op := range map[string]binOp{
		"Add": opAdd, "Sub": opSub, "Mul": opMul, "Div": opDiv, "Pow": opPow,
		"Mod": opMod, "Equal": opEqual, "Less": opLess, "Greater": opGreater,
		"LessOrEqual": opLessEq, "GreaterOrEqual": opGreaterEq, "And": opAnd, "Or": opOr, "Xor": opXor,
	} {
		op := op
		reg(name, func(n *node, in []*Tensor) ([]*Tensor, error) {
			out, err := binaryOp(op, in[0], in[1])
			return []*Tensor{out}, err
		})
	}
	// variadic Max/Min/Sum
	for name, op := range map[string]binOp{"Max": opMax, "Min": opMin, "Sum": opAdd} {
		op := op
		reg(name, func(n *node, in []*Tensor) ([]*Tensor, error) {
			acc := in[0]
			for _, t := range in[1:] {
				var err error
				if acc, err = binaryOp(op, acc, t); err != nil {
					return nil, err
				}
			}
			if len(in) == 1 {
				acc = acc.Clone()
			}
			return []*Tensor{acc}, nil
		})
	}
	reg("Where", opWhere)
	reg("Not", func(n *node, in []*Tensor) ([]*Tensor, error) {
		out := &Tensor{DType: Bool, Shape: append([]int(nil), in[0].Shape...), I: make([]int64, in[0].Len())}
		for i, v := range in[0].AsInt() {
			if v == 0 {
				out.I[i] = 1
			}
		}
		return []*Tensor{out}, nil
	})

	unary := map[string]func(n *node) func(float32) float32{
		"Relu":    func(*node) func(float32) float32 { return relu },
		"Sigmoid": func(*node) func(float32) float32 { return sigmoid },
		"Tanh": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Tanh(float64(x))) }
		},
		"Exp": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Exp(float64(x))) }
		},
		"Log": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Log(float64(x))) }
		},
		"Sqrt": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Sqrt(float64(x))) }
		},
		"Neg": func(*node) func(float32) float32 { return func(x float32) float32 { return -x } },
		"Abs": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Abs(float64(x))) }
		},
		"Floor": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Floor(float64(x))) }
		},
		"Ceil": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Ceil(float64(x))) }
		},
		"Round": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.RoundToEven(float64(x))) }
		},
		"Reciprocal": func(*node) func(float32) float32 { return func(x float32) float32 { return 1 / x } },
		"Erf": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Erf(float64(x))) }
		},
		"Sin": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Sin(float64(x))) }
		},
		"Cos": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Cos(float64(x))) }
		},
		"Softplus": func(*node) func(float32) float32 {
			return func(x float32) float32 { return float32(math.Log1p(math.Exp(float64(x)))) }
		},
		"HardSwish": func(*node) func(float32) float32 { return hardSwish },
		"HardSigmoid": func(n *node) func(float32) float32 {
			a, b := n.attrFloat("alpha", 0.2), n.attrFloat("beta", 0.5)
			return func(x float32) float32 { return hardSigmoid(x, a, b) }
		},
		"LeakyRelu": func(n *node) func(float32) float32 {
			a := n.attrFloat("alpha", 0.01)
			return func(x float32) float32 {
				if x < 0 {
					return a * x
				}
				return x
			}
		},
		"Elu": func(n *node) func(float32) float32 {
			a := n.attrFloat("alpha", 1)
			return func(x float32) float32 {
				if x < 0 {
					return a * float32(math.Exp(float64(x))-1)
				}
				return x
			}
		},
		"Gelu": func(n *node) func(float32) float32 {
			if n.attrString("approximate", "none") == "tanh" {
				return func(x float32) float32 {
					xf := float64(x)
					return float32(0.5 * xf * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(xf+0.044715*xf*xf*xf))))
				}
			}
			return func(x float32) float32 { return float32(0.5 * float64(x) * (1 + math.Erf(float64(x)/math.Sqrt2))) }
		},
	}
	for name, mk := range unary {
		mk := mk
		reg(name, func(n *node, in []*Tensor) ([]*Tensor, error) {
			if in[0].DType != Float32 {
				if name == "Neg" || name == "Abs" {
					out := in[0].Clone()
					for i, v := range out.I {
						if name == "Neg" || v < 0 {
							out.I[i] = -v
						}
					}
					return []*Tensor{out}, nil
				}
				return nil, fmt.Errorf("%s: expects float input", name)
			}
			f := mk(n)
			out := newFloatRaw(in[0].Shape...)
			src := in[0].F
			parallelFor(len(src), 8, func(lo, hi int) {
				d, s := out.F[lo:hi], src[lo:hi]
				if name == "Relu" {
					reluSlice(d, s)
					return
				}
				for i, v := range s {
					d[i] = f(v)
				}
			})
			return []*Tensor{out}, nil
		})
	}
	reg("Clip", func(n *node, in []*Tensor) ([]*Tensor, error) {
		if in[0].DType != Float32 && n.opset >= 11 {
			return []*Tensor{clipInt(in)}, nil
		}
		lo, hi := float32(math.Inf(-1)), float32(math.Inf(1))
		if n.opset < 11 {
			lo, hi = n.attrFloat("min", lo), n.attrFloat("max", hi)
		} else {
			if len(in) > 1 && in[1] != nil {
				lo = in[1].AsFloat()[0]
			}
			if len(in) > 2 && in[2] != nil {
				hi = in[2].AsFloat()[0]
			}
		}
		out := newFloatRaw(in[0].Shape...)
		for i, v := range in[0].AsFloat() {
			out.F[i] = min(max(v, lo), hi)
		}
		return []*Tensor{out}, nil
	})
	reg("PRelu", func(n *node, in []*Tensor) ([]*Tensor, error) {
		neg, err := binaryOp(opMul, in[0], in[1])
		if err != nil {
			return nil, err
		}
		for i, v := range in[0].F {
			if v >= 0 {
				neg.F[i] = v
			}
		}
		return []*Tensor{neg}, nil
	})
}

// clipInt clips integer tensors, keeping their type (opset 11+ allows
// integer Clip; bounds are inputs of the same type).
func clipInt(in []*Tensor) *Tensor {
	lo, hi := int64(math.MinInt64), int64(math.MaxInt64)
	if len(in) > 1 && in[1] != nil && len(in[1].I) > 0 {
		lo = in[1].I[0]
	}
	if len(in) > 2 && in[2] != nil && len(in[2].I) > 0 {
		hi = in[2].I[0]
	}
	out := NewInt(in[0].Shape...)
	out.DType = in[0].DType
	for i, v := range in[0].I {
		out.I[i] = min(max(v, lo), hi)
	}
	return out
}

func relu(x float32) float32 {
	if x < 0 {
		return 0
	}
	return x
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func hardSigmoid(x, a, b float32) float32 { return max(0, min(1, a*x+b)) }

func hardSwish(x float32) float32 { return x * max(0, min(1, x/6+0.5)) }

func broadcastShape(a, b []int) ([]int, error) {
	r := max(len(a), len(b))
	out := make([]int, r)
	for i := 0; i < r; i++ {
		da, db := 1, 1
		if j := len(a) - r + i; j >= 0 {
			da = a[j]
		}
		if j := len(b) - r + i; j >= 0 {
			db = b[j]
		}
		switch {
		case da == db, db == 1:
			out[i] = da
		case da == 1:
			out[i] = db
		default:
			return nil, fmt.Errorf("cannot broadcast %v with %v", a, b)
		}
	}
	return out, nil
}

// bstrides returns strides of shape broadcast into rank r (0 for broadcast dims).
func bstrides(shape, out []int) []int {
	r := len(out)
	s := make([]int, r)
	st := strides(shape)
	for i := 0; i < r; i++ {
		j := len(shape) - r + i
		if j >= 0 && shape[j] != 1 {
			s[i] = st[j]
		}
	}
	return s
}

// broadcastIter calls fn(outOff, aOff, bOff, n, sa, sb) for each innermost
// run of the broadcast iteration space.
func broadcastIter(out, as, bs []int, fn func(o, a, b, n, sa, sb int)) {
	r := len(out)
	if r == 0 {
		fn(0, 0, 0, 1, 0, 0)
		return
	}
	// merge trailing dims where both a and b are contiguous or both broadcast
	inner := out[r-1]
	sa, sb := as[r-1], bs[r-1]
	outer := numel(out[:r-1])
	idx := make([]int, r-1)
	for o := 0; o < outer; o++ {
		ao, bo := 0, 0
		for d := 0; d < r-1; d++ {
			ao += idx[d] * as[d]
			bo += idx[d] * bs[d]
		}
		fn(o*inner, ao, bo, inner, sa, sb)
		for d := r - 2; d >= 0; d-- {
			idx[d]++
			if idx[d] < out[d] {
				break
			}
			idx[d] = 0
		}
	}
}

func binaryOp(op binOp, a, b *Tensor) (*Tensor, error) {
	shape, err := broadcastShape(a.Shape, b.Shape)
	if err != nil {
		return nil, err
	}
	if a.DType == Float32 || b.DType == Float32 {
		if a.DType != Float32 && op == opPow {
			// int ** float: keep int semantics of base type
		}
		af, bf := a.AsFloat(), b.AsFloat()
		if op.isCompare() {
			out := &Tensor{DType: Bool, Shape: shape, I: make([]int64, numel(shape))}
			broadcastIter(shape, bstrides(a.Shape, shape), bstrides(b.Shape, shape), func(o, ao, bo, n, sa, sb int) {
				for i := 0; i < n; i++ {
					if cmpF(op, af[ao+i*sa], bf[bo+i*sb]) {
						out.I[o+i] = 1
					}
				}
			})
			return out, nil
		}
		out := newFloatRaw(shape...)
		if len(af) == len(out.F) && len(bf) == len(out.F) && equalShape(a.Shape, b.Shape) {
			parallelFor(len(af), 2, func(lo, hi int) {
				binKernelF(op, out.F[lo:hi], af[lo:hi], bf[lo:hi], 1, 1)
			})
			return out, nil
		}
		as, bs := bstrides(a.Shape, shape), bstrides(b.Shape, shape)
		if len(shape) > 0 && numel(shape) > 65536 {
			// parallelise over the outermost dimension
			sub := shape[1:]
			subN := numel(sub)
			parallelFor(shape[0], subN, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					aOff, bOff := i*as[0], i*bs[0]
					broadcastIter(sub, as[1:], bs[1:], func(o, ao, bo, n, sa, sb int) {
						binKernelF(op, out.F[i*subN+o:i*subN+o+n], af[aOff+ao:], bf[bOff+bo:], sa, sb)
					})
				}
			})
			return out, nil
		}
		broadcastIter(shape, as, bs, func(o, ao, bo, n, sa, sb int) {
			binKernelF(op, out.F[o:o+n], af[ao:], bf[bo:], sa, sb)
		})
		return out, nil
	}
	// integer / bool
	ai, bi := a.I, b.I
	dt := Int64
	if op.isCompare() || (a.DType == Bool && b.DType == Bool) {
		dt = Bool
	}
	out := &Tensor{DType: dt, Shape: shape, I: make([]int64, numel(shape))}
	broadcastIter(shape, bstrides(a.Shape, shape), bstrides(b.Shape, shape), func(o, ao, bo, n, sa, sb int) {
		for i := 0; i < n; i++ {
			out.I[o+i] = binI(op, ai[ao+i*sa], bi[bo+i*sb])
		}
	})
	return out, nil
}

func equalShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func cmpF(op binOp, x, y float32) bool {
	switch op {
	case opEqual:
		return x == y
	case opLess:
		return x < y
	case opGreater:
		return x > y
	case opLessEq:
		return x <= y
	case opGreaterEq:
		return x >= y
	case opAnd:
		return x != 0 && y != 0
	case opOr:
		return x != 0 || y != 0
	case opXor:
		return (x != 0) != (y != 0)
	}
	return false
}

func binI(op binOp, x, y int64) int64 {
	b2i := func(b bool) int64 {
		if b {
			return 1
		}
		return 0
	}
	switch op {
	case opAdd:
		return x + y
	case opSub:
		return x - y
	case opMul:
		return x * y
	case opDiv:
		if y == 0 {
			return 0
		}
		return x / y
	case opMod:
		if y == 0 {
			return 0
		}
		m := x % y
		if m != 0 && (m < 0) != (y < 0) {
			m += y
		}
		return m
	case opPow:
		return int64(math.Pow(float64(x), float64(y)))
	case opMax:
		return max(x, y)
	case opMin:
		return min(x, y)
	case opEqual:
		return b2i(x == y)
	case opLess:
		return b2i(x < y)
	case opGreater:
		return b2i(x > y)
	case opLessEq:
		return b2i(x <= y)
	case opGreaterEq:
		return b2i(x >= y)
	case opAnd:
		return b2i(x != 0 && y != 0)
	case opOr:
		return b2i(x != 0 || y != 0)
	case opXor:
		return b2i((x != 0) != (y != 0))
	}
	return 0
}

// binKernelF computes dst[i] = a[i*sa] op b[i*sb].
func binKernelF(op binOp, dst, a, b []float32, sa, sb int) {
	n := len(dst)
	switch {
	case sa == 1 && sb == 1:
		a, b = a[:n], b[:n]
		switch op {
		case opAdd:
			for i := range dst {
				dst[i] = a[i] + b[i]
			}
		case opSub:
			for i := range dst {
				dst[i] = a[i] - b[i]
			}
		case opMul:
			for i := range dst {
				dst[i] = a[i] * b[i]
			}
		case opDiv:
			for i := range dst {
				dst[i] = a[i] / b[i]
			}
		default:
			for i := range dst {
				dst[i] = binF(op, a[i], b[i])
			}
		}
	case sa == 1 && sb == 0:
		a = a[:n]
		y := b[0]
		switch op {
		case opAdd:
			for i := range dst {
				dst[i] = a[i] + y
			}
		case opSub:
			for i := range dst {
				dst[i] = a[i] - y
			}
		case opMul:
			for i := range dst {
				dst[i] = a[i] * y
			}
		case opDiv:
			for i := range dst {
				dst[i] = a[i] / y
			}
		case opPow:
			if y == 2 {
				for i := range dst {
					dst[i] = a[i] * a[i]
				}
				return
			}
			fallthrough
		default:
			for i := range dst {
				dst[i] = binF(op, a[i], y)
			}
		}
	case sa == 0 && sb == 1:
		b = b[:n]
		x := a[0]
		switch op {
		case opAdd:
			for i := range dst {
				dst[i] = x + b[i]
			}
		case opMul:
			for i := range dst {
				dst[i] = x * b[i]
			}
		default:
			for i := range dst {
				dst[i] = binF(op, x, b[i])
			}
		}
	default:
		for i := range dst {
			dst[i] = binF(op, a[i*sa], b[i*sb])
		}
	}
}

func binF(op binOp, x, y float32) float32 {
	switch op {
	case opAdd:
		return x + y
	case opSub:
		return x - y
	case opMul:
		return x * y
	case opDiv:
		return x / y
	case opPow:
		if y == 2 {
			return x * x
		}
		return float32(math.Pow(float64(x), float64(y)))
	case opMax:
		return max(x, y)
	case opMin:
		return min(x, y)
	case opMod:
		return float32(math.Mod(float64(x), float64(y)))
	}
	return 0
}

func opWhere(n *node, in []*Tensor) ([]*Tensor, error) {
	cond, x, y := in[0], in[1], in[2]
	s1, err := broadcastShape(cond.Shape, x.Shape)
	if err != nil {
		return nil, err
	}
	shape, err := broadcastShape(s1, y.Shape)
	if err != nil {
		return nil, err
	}
	cs, xs, ys := bstrides(cond.Shape, shape), bstrides(x.Shape, shape), bstrides(y.Shape, shape)
	total := numel(shape)
	isF := x.DType == Float32 || y.DType == Float32
	var out *Tensor
	if isF {
		out = newFloatZero(shape...)
	} else {
		out = NewInt(shape...)
		out.DType = x.DType
	}
	xf, yf := x.AsFloat(), y.AsFloat()
	ci := cond.AsInt()
	idx := make([]int, len(shape))
	for o := 0; o < total; o++ {
		c, xo, yo := 0, 0, 0
		for d := range shape {
			c += idx[d] * cs[d]
			xo += idx[d] * xs[d]
			yo += idx[d] * ys[d]
		}
		if isF {
			if ci[c] != 0 {
				out.F[o] = xf[xo]
			} else {
				out.F[o] = yf[yo]
			}
		} else {
			if ci[c] != 0 {
				out.I[o] = x.I[xo]
			} else {
				out.I[o] = y.I[yo]
			}
		}
		for d := len(shape) - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < shape[d] {
				break
			}
			idx[d] = 0
		}
	}
	return []*Tensor{out}, nil
}

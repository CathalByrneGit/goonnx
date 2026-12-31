package goonnx

import (
	"fmt"
	"math"
	"sync"
)

// Recurrent layers: LSTM, GRU and RNN, as used by CRNN text recognisers and
// many sequence models. The input projection X·Wᵀ for every time step is one
// GEMM; each step then does one small GEMM for H·Rᵀ. Directions of a
// bidirectional layer run concurrently.

func init() {
	reg("LSTM", opLSTM)
	reg("GRU", opGRU)
	reg("RNN", opRNN)
}

func (n *node) attrStrings(name string) []string {
	a, ok := n.attrs[name]
	if !ok {
		return nil
	}
	out := make([]string, len(a.Strings))
	for i, s := range a.Strings {
		out[i] = string(s)
	}
	return out
}

func (n *node) attrFloats(name string) []float32 {
	if a, ok := n.attrs[name]; ok {
		return a.Floats
	}
	return nil
}

// rnnActivation returns the named activation, with its optional alpha/beta.
func rnnActivation(name string, alpha, beta float32, hasAlpha, hasBeta bool) (func(float32) float32, error) {
	pick := func(v float32, ok bool, def float32) float32 {
		if ok {
			return v
		}
		return def
	}
	switch name {
	case "Sigmoid":
		return sigmoid, nil
	case "Tanh":
		return func(x float32) float32 { return float32(math.Tanh(float64(x))) }, nil
	case "Relu":
		return func(x float32) float32 { return max(x, 0) }, nil
	case "HardSigmoid":
		a, b := pick(alpha, hasAlpha, 0.2), pick(beta, hasBeta, 0.5)
		return func(x float32) float32 { return min(1, max(0, a*x+b)) }, nil
	case "LeakyRelu":
		a := pick(alpha, hasAlpha, 0.01)
		return func(x float32) float32 {
			if x < 0 {
				return a * x
			}
			return x
		}, nil
	case "Affine":
		a, b := pick(alpha, hasAlpha, 1), pick(beta, hasBeta, 0)
		return func(x float32) float32 { return a*x + b }, nil
	case "ScaledTanh":
		a, b := pick(alpha, hasAlpha, 1), pick(beta, hasBeta, 1)
		return func(x float32) float32 { return a * float32(math.Tanh(float64(b*x))) }, nil
	case "Softsign":
		return func(x float32) float32 { return x / (1 + float32(math.Abs(float64(x)))) }, nil
	case "Softplus":
		return func(x float32) float32 { return float32(math.Log1p(math.Exp(float64(x)))) }, nil
	case "Elu":
		a := pick(alpha, hasAlpha, 1)
		return func(x float32) float32 {
			if x < 0 {
				return a * float32(math.Expm1(float64(x)))
			}
			return x
		}, nil
	}
	return nil, fmt.Errorf("unsupported activation %q", name)
}

// rnnSpec holds what LSTM, GRU and RNN share.
type rnnSpec struct {
	seq, batch, input, hidden, dirs int
	gates                           int // 4 LSTM, 3 GRU, 1 RNN
	layout                          int
	x                               []float32 // [seq, batch, input], time-major
	lens                            []int     // valid steps per batch entry
	acts                            []func(float32) float32
	clip                            float32
	directions                      []bool // per direction: reverse?
}

func newRNNSpec(n *node, in []*Tensor, gates int, defActs []string) (*rnnSpec, error) {
	if len(in) < 3 || in[0] == nil || in[1] == nil || in[2] == nil {
		return nil, fmt.Errorf("needs X, W and R")
	}
	X := in[0]
	if X.Rank() != 3 {
		return nil, fmt.Errorf("X must be rank 3, got %v", X.Shape)
	}
	s := &rnnSpec{gates: gates, layout: int(n.attrInt("layout", 0)), clip: n.attrFloat("clip", 0)}
	xf := X.AsFloat()
	if s.layout == 0 {
		s.seq, s.batch, s.input = X.Shape[0], X.Shape[1], X.Shape[2]
		s.x = xf
	} else {
		s.batch, s.seq, s.input = X.Shape[0], X.Shape[1], X.Shape[2]
		s.x = make([]float32, len(xf))
		for b := 0; b < s.batch; b++ {
			for t := 0; t < s.seq; t++ {
				copy(s.x[(t*s.batch+b)*s.input:][:s.input], xf[(b*s.seq+t)*s.input:][:s.input])
			}
		}
	}
	s.hidden = int(n.attrInt("hidden_size", 0))
	if s.hidden == 0 {
		s.hidden = in[2].Shape[2]
	}
	switch dir := n.attrString("direction", "forward"); dir {
	case "forward":
		s.directions = []bool{false}
	case "reverse":
		s.directions = []bool{true}
	case "bidirectional":
		s.directions = []bool{false, true}
	default:
		return nil, fmt.Errorf("unknown direction %q", dir)
	}
	s.dirs = len(s.directions)
	if in[1].Shape[0] != s.dirs || in[1].Shape[1] != gates*s.hidden || in[1].Shape[2] != s.input {
		return nil, fmt.Errorf("W shape %v does not match %d direction(s), hidden %d, input %d", in[1].Shape, s.dirs, s.hidden, s.input)
	}
	s.lens = make([]int, s.batch)
	for b := range s.lens {
		s.lens[b] = s.seq
	}
	if len(in) > 4 && in[4] != nil {
		for b, v := range in[4].AsInt() {
			if b < s.batch {
				s.lens[b] = min(int(v), s.seq)
			}
		}
	}
	names := n.attrStrings("activations")
	alphas, betas := n.attrFloats("activation_alpha"), n.attrFloats("activation_beta")
	per := len(defActs)
	for d := 0; d < s.dirs; d++ {
		for k := 0; k < per; k++ {
			name := defActs[k]
			i := d*per + k
			if i < len(names) {
				name = names[i]
			}
			var a, b float32
			ha, hb := i < len(alphas), i < len(betas)
			if ha {
				a = alphas[i]
			}
			if hb {
				b = betas[i]
			}
			f, err := rnnActivation(name, a, b, ha, hb)
			if err != nil {
				return nil, err
			}
			s.acts = append(s.acts, f)
		}
	}
	return s, nil
}

// project computes X·Wᵀ (+ bias) for every step of one direction:
// [seq*batch, gates*hidden].
func (s *rnnSpec) project(n *node, d int, W []float32, bias []float32) []float32 {
	G := s.gates * s.hidden
	wt := n.recurrentMatrix(d, 0, W, G, s.input) // [input, G]
	out := make([]float32, s.seq*s.batch*G)
	wt.multiply(s.seq*s.batch, G, s.input, s.x, out, true)
	if bias != nil {
		for r := 0; r < s.seq*s.batch; r++ {
			row := out[r*G : (r+1)*G]
			for j := range row {
				row[j] += bias[j]
			}
		}
	}
	return out
}

func (s *rnnSpec) clipped(v float32) float32 {
	if s.clip > 0 {
		return min(s.clip, max(-s.clip, v))
	}
	return v
}

// step returns the time index for step i of batch entry b in a direction.
func (s *rnnSpec) step(i, b int, reverse bool) int {
	if reverse {
		return s.lens[b] - 1 - i
	}
	return i
}

// outputs allocates Y, Y_h (and Y_c) in the requested layout.
func (s *rnnSpec) outputs(states int) (*Tensor, []*Tensor) {
	var y *Tensor
	if s.layout == 0 {
		y = newFloatZero(s.seq, s.dirs, s.batch, s.hidden)
	} else {
		y = newFloatZero(s.batch, s.seq, s.dirs, s.hidden)
	}
	st := make([]*Tensor, states)
	for i := range st {
		if s.layout == 0 {
			st[i] = newFloatZero(s.dirs, s.batch, s.hidden)
		} else {
			st[i] = newFloatZero(s.batch, s.dirs, s.hidden)
		}
	}
	return y, st
}

func (s *rnnSpec) yAt(y *Tensor, t, d, b int) []float32 {
	var off int
	if s.layout == 0 {
		off = ((t*s.dirs+d)*s.batch + b) * s.hidden
	} else {
		off = ((b*s.seq+t)*s.dirs + d) * s.hidden
	}
	return y.F[off : off+s.hidden]
}

func (s *rnnSpec) stateAt(st *Tensor, d, b int) []float32 {
	var off int
	if s.layout == 0 {
		off = (d*s.batch + b) * s.hidden
	} else {
		off = (b*s.dirs + d) * s.hidden
	}
	return st.F[off : off+s.hidden]
}

// initial reads an optional initial state for direction d into a
// [batch, hidden] buffer.
func (s *rnnSpec) initial(t *Tensor, d int) []float32 {
	h := make([]float32, s.batch*s.hidden)
	if t == nil {
		return h
	}
	f := t.AsFloat()
	for b := 0; b < s.batch; b++ {
		var off int
		if s.layout == 0 {
			off = (d*s.batch + b) * s.hidden
		} else {
			off = (b*s.dirs + d) * s.hidden
		}
		copy(h[b*s.hidden:(b+1)*s.hidden], f[off:off+s.hidden])
	}
	return h
}

// eachDirection runs fn for every direction concurrently.
func (s *rnnSpec) eachDirection(fn func(d int, reverse bool)) {
	if s.dirs == 1 {
		fn(0, s.directions[0])
		return
	}
	var wg sync.WaitGroup
	for d, rev := range s.directions {
		wg.Add(1)
		go func() {
			defer wg.Done()
			fn(d, rev)
		}()
	}
	wg.Wait()
}

func slice3(t *Tensor, d, size int) []float32 {
	if t == nil {
		return nil
	}
	return t.AsFloat()[d*size : (d+1)*size]
}

func opLSTM(n *node, in []*Tensor) ([]*Tensor, error) {
	s, err := newRNNSpec(n, in, 4, []string{"Sigmoid", "Tanh", "Tanh"})
	if err != nil {
		return nil, fmt.Errorf("LSTM: %w", err)
	}
	if n.attrInt("input_forget", 0) != 0 {
		return nil, fmt.Errorf("LSTM: input_forget is not supported")
	}
	H, G := s.hidden, 4*s.hidden
	get := func(i int) *Tensor {
		if len(in) > i {
			return in[i]
		}
		return nil
	}
	B, initH, initC, P := get(3), get(5), get(6), get(7)
	y, st := s.outputs(2)
	s.eachDirection(func(d int, reverse bool) {
		f, g, h := s.acts[d*3], s.acts[d*3+1], s.acts[d*3+2]
		var bias []float32
		if B != nil {
			bf := slice3(B, d, 2*G)
			bias = make([]float32, G)
			for j := range bias {
				bias[j] = bf[j] + bf[G+j]
			}
		}
		xw := s.project(n, d, slice3(in[1], d, G*s.input), bias)
		rt := n.recurrentMatrix(d, 1, slice3(in[2], d, G*H), G, H) // [H, G]
		var pi, po, pf []float32
		if P != nil {
			p := slice3(P, d, 3*H)
			pi, po, pf = p[:H], p[H:2*H], p[2*H:]
		}
		hs, cs := s.initial(initH, d), s.initial(initC, d)
		gates := make([]float32, s.batch*G)
		for i := 0; i < s.seq; i++ {
			rt.multiply(s.batch, G, H, hs, gates, false)
			for b := 0; b < s.batch; b++ {
				if i >= s.lens[b] {
					continue // past this entry's length: state held, output zero
				}
				t := s.step(i, b, reverse)
				xg := xw[(t*s.batch+b)*G:][:G]
				gr := gates[b*G:][:G]
				hb, cb := hs[b*H:][:H], cs[b*H:][:H]
				yo := s.yAt(y, t, d, b)
				for j := 0; j < H; j++ {
					// gate order: input, output, forget, cell
					vi := s.clipped(xg[j] + gr[j])
					vo := s.clipped(xg[H+j] + gr[H+j])
					vf := s.clipped(xg[2*H+j] + gr[2*H+j])
					vc := s.clipped(xg[3*H+j] + gr[3*H+j])
					if pi != nil {
						vi += pi[j] * cb[j]
						vf += pf[j] * cb[j]
					}
					it, ft, ct := f(vi), f(vf), g(vc)
					c := ft*cb[j] + it*ct
					if pi != nil {
						vo += po[j] * c
					}
					cb[j] = c
					hb[j] = f(vo) * h(c)
					yo[j] = hb[j]
				}
			}
		}
		for b := 0; b < s.batch; b++ {
			copy(s.stateAt(st[0], d, b), hs[b*H:(b+1)*H])
			copy(s.stateAt(st[1], d, b), cs[b*H:(b+1)*H])
		}
	})
	return []*Tensor{y, st[0], st[1]}, nil
}

func opGRU(n *node, in []*Tensor) ([]*Tensor, error) {
	s, err := newRNNSpec(n, in, 3, []string{"Sigmoid", "Tanh"})
	if err != nil {
		return nil, fmt.Errorf("GRU: %w", err)
	}
	H, G := s.hidden, 3*s.hidden
	lbr := n.attrInt("linear_before_reset", 0) != 0
	var B, initH *Tensor
	if len(in) > 3 {
		B = in[3]
	}
	if len(in) > 5 {
		initH = in[5]
	}
	y, st := s.outputs(1)
	s.eachDirection(func(d int, reverse bool) {
		f, g := s.acts[d*2], s.acts[d*2+1]
		var wb, rb []float32
		if B != nil {
			bf := slice3(B, d, 2*G)
			wb, rb = bf[:G], bf[G:]
		} else {
			rb = make([]float32, G)
		}
		xw := s.project(n, d, slice3(in[1], d, G*s.input), wb)
		R := slice3(in[2], d, G*H)
		rzr := n.recurrentMatrix(d, 1, R[:2*H*H], 2*H, H) // [H, 2H] for z and r
		rh := n.recurrentMatrix(d, 2, R[2*H*H:], H, H)    // [H, H]
		hs := s.initial(initH, d)
		zr := make([]float32, s.batch*2*H)
		hr := make([]float32, s.batch*H)
		tmp := make([]float32, s.batch*H)
		for i := 0; i < s.seq; i++ {
			rzr.multiply(s.batch, 2*H, H, hs, zr, false)
			if lbr {
				rh.multiply(s.batch, H, H, hs, hr, false) // Ht-1·Rhᵀ
			}
			// z and r per entry, then the candidate
			zs := make([]float32, s.batch*H)
			for b := 0; b < s.batch; b++ {
				if i >= s.lens[b] {
					continue
				}
				t := s.step(i, b, reverse)
				xg := xw[(t*s.batch+b)*G:][:G]
				for j := 0; j < H; j++ {
					z := f(s.clipped(xg[j] + zr[b*2*H+j] + rb[j]))
					r := f(s.clipped(xg[H+j] + zr[b*2*H+H+j] + rb[H+j]))
					zs[b*H+j] = z
					if lbr {
						tmp[b*H+j] = r * (hr[b*H+j] + rb[2*H+j])
					} else {
						tmp[b*H+j] = r * hs[b*H+j] // (r ⊙ Ht-1), multiplied by Rhᵀ below
					}
				}
			}
			if !lbr {
				rh.multiply(s.batch, H, H, tmp, hr, false)
			}
			for b := 0; b < s.batch; b++ {
				if i >= s.lens[b] {
					continue
				}
				t := s.step(i, b, reverse)
				xg := xw[(t*s.batch+b)*G:][:G]
				yo := s.yAt(y, t, d, b)
				for j := 0; j < H; j++ {
					var v float32
					if lbr {
						v = xg[2*H+j] + tmp[b*H+j]
					} else {
						v = xg[2*H+j] + hr[b*H+j] + rb[2*H+j]
					}
					ht := g(s.clipped(v))
					z := zs[b*H+j]
					hv := (1-z)*ht + z*hs[b*H+j]
					hs[b*H+j] = hv
					yo[j] = hv
				}
			}
		}
		for b := 0; b < s.batch; b++ {
			copy(s.stateAt(st[0], d, b), hs[b*H:(b+1)*H])
		}
	})
	return []*Tensor{y, st[0]}, nil
}

func opRNN(n *node, in []*Tensor) ([]*Tensor, error) {
	s, err := newRNNSpec(n, in, 1, []string{"Tanh"})
	if err != nil {
		return nil, fmt.Errorf("RNN: %w", err)
	}
	H := s.hidden
	var B, initH *Tensor
	if len(in) > 3 {
		B = in[3]
	}
	if len(in) > 5 {
		initH = in[5]
	}
	y, st := s.outputs(1)
	s.eachDirection(func(d int, reverse bool) {
		f := s.acts[d]
		var bias []float32
		if B != nil {
			bf := slice3(B, d, 2*H)
			bias = make([]float32, H)
			for j := range bias {
				bias[j] = bf[j] + bf[H+j]
			}
		}
		xw := s.project(n, d, slice3(in[1], d, H*s.input), bias)
		rt := n.recurrentMatrix(d, 1, slice3(in[2], d, H*H), H, H)
		hs := s.initial(initH, d)
		g := make([]float32, s.batch*H)
		for i := 0; i < s.seq; i++ {
			rt.multiply(s.batch, H, H, hs, g, false)
			for b := 0; b < s.batch; b++ {
				if i >= s.lens[b] {
					continue
				}
				t := s.step(i, b, reverse)
				xg := xw[(t*s.batch+b)*H:][:H]
				yo := s.yAt(y, t, d, b)
				for j := 0; j < H; j++ {
					hs[b*H+j] = f(s.clipped(xg[j] + g[b*H+j]))
					yo[j] = hs[b*H+j]
				}
			}
		}
		for b := 0; b < s.batch; b++ {
			copy(s.stateAt(st[0], d, b), hs[b*H:(b+1)*H])
		}
	})
	return []*Tensor{y, st[0]}, nil
}

type recurrentWeight struct {
	data   []float32
	packed bool
}

func recurrentLayout(src []float32, rows, cols int) recurrentWeight {
	if rows%panelW == 0 && rows*cols >= 4096 {
		return recurrentWeight{data: packWeights(src, cols, rows, true), packed: true}
	}
	return recurrentWeight{data: transpose2D(src, rows, cols)}
}

func (w recurrentWeight) multiply(m, n, k int, a, out []float32, par bool) {
	if !w.packed {
		gemm(m, n, k, a, w.data, out, false, par)
		return
	}
	if par {
		dense(m, n, k, a, nil, w.data, out, nil)
		return
	}
	for j := 0; j < n; j += panelW {
		storePanel(m, k, a, w.data[j*k:], out[j:], n)
	}
}

// The GRU candidate gate uses a separate projection from reset/update.
type recurrentWeights struct {
	w, r, candidate [2]recurrentWeight
}

func (n *node) prepareRecurrent(consts map[string]*Tensor, left *int) {
	if len(n.inputs) < 3 {
		return
	}
	cache := new(recurrentWeights)
	for i := 1; i <= 2; i++ {
		t := consts[n.inputs[i]]
		if t == nil || len(t.Shape) != 3 || t.Shape[0] > 2 || len(t.F) == 0 || len(t.F) > *left {
			continue
		}
		rows, cols := t.Shape[1], t.Shape[2]
		if i == 2 && n.opType == "GRU" && rows != 3*cols {
			continue
		}
		for d := 0; d < t.Shape[0]; d++ {
			src := slice3(t, d, rows*cols)
			switch {
			case i == 1:
				cache.w[d] = recurrentLayout(src, rows, cols)
			case n.opType == "GRU":
				cache.r[d] = recurrentLayout(src, 2*cols, cols)
				cache.candidate[d] = recurrentLayout(src[2*cols*cols:], cols, cols)
			default:
				cache.r[d] = recurrentLayout(src, rows, cols)
			}
		}
		*left -= len(t.F)
	}
	n.aux = cache
}

func (n *node) recurrentMatrix(d, part int, src []float32, rows, cols int) recurrentWeight {
	if cache, ok := n.aux.(*recurrentWeights); ok {
		w := [3]recurrentWeight{cache.w[d], cache.r[d], cache.candidate[d]}[part]
		if w.data != nil && len(w.data) == rows*cols {
			return w
		}
	}
	return recurrentLayout(src, rows, cols)
}

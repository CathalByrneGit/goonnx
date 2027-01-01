package goonnx

import (
	"fmt"
	"math"
)

func init() {
	reg("Conv", opConv)
	reg("ConvTranspose", opConvTranspose)
	reg("BatchNormalization", opBatchNorm)
	reg("GlobalAveragePool", func(n *node, in []*Tensor) ([]*Tensor, error) { return globalPool(in[0], false) })
	reg("GlobalMaxPool", func(n *node, in []*Tensor) ([]*Tensor, error) { return globalPool(in[0], true) })
	reg("AveragePool", func(n *node, in []*Tensor) ([]*Tensor, error) { return pool2d(n, in[0], false) })
	reg("MaxPool", func(n *node, in []*Tensor) ([]*Tensor, error) { return pool2d(n, in[0], true) })
	reg("Resize", opResize)
	reg("Upsample", opResize)
}

// ---- activations (also used by fused Conv) ----

type actKind int

const (
	actNone actKind = iota
	actRelu
	actSigmoid
	actHardSigmoid
	actHardSwish
	actSwishDiv
	actLeakyRelu
	actClip
)

type activation struct {
	kind actKind
	a, b float32
}

func (a activation) apply(x []float32) {
	switch a.kind {
	case actRelu:
		reluSlice(x, x)
	case actSigmoid:
		for i, v := range x {
			x[i] = sigmoid(v)
		}
	case actHardSigmoid:
		for i, v := range x {
			x[i] = hardSigmoid(v, a.a, a.b)
		}
	case actSwishDiv:
		for i, v := range x {
			x[i] = v * min(max(v+3, 0), 6) / 6
		}
	case actHardSwish:
		for i, v := range x {
			x[i] = hardSwish(v)
		}
	case actLeakyRelu:
		for i, v := range x {
			if v < 0 {
				x[i] = v * a.a
			}
		}
	case actClip:
		for i, v := range x {
			x[i] = min(max(v, a.a), a.b)
		}
	}
}

// epiStep is one fused post-conv operation: per-channel affine then activation.
type epiStep struct {
	scale, shift []float32 // len 0 (identity), 1 (scalar) or M (per channel)
	act          activation
}

// compose folds a subsequent affine (y = x*s + t) into this step's affine.
func (e *epiStep) compose(s, t []float32, M int) {
	at := func(v []float32, i int, def float32) float32 {
		switch len(v) {
		case 0:
			return def
		case 1:
			return v[0]
		}
		return v[i]
	}
	n := max(len(e.scale), len(e.shift), len(s), len(t))
	if n > 1 {
		n = M
	}
	ns, nt := make([]float32, n), make([]float32, n)
	for i := 0; i < n; i++ {
		ns[i] = at(e.scale, i, 1) * at(s, i, 1)
		nt[i] = at(e.shift, i, 0)*at(s, i, 1) + at(t, i, 0)
	}
	e.scale, e.shift = ns, nt
}

func (e *epiStep) apply(o []float32, m int) {
	if len(e.scale) > 0 || len(e.shift) > 0 {
		s, t := float32(1), float32(0)
		if len(e.scale) == 1 {
			s = e.scale[0]
		} else if len(e.scale) > 1 {
			s = e.scale[m]
		}
		if len(e.shift) == 1 {
			t = e.shift[0]
		} else if len(e.shift) > 1 {
			t = e.shift[m]
		}
		for i, v := range o {
			o[i] = v*s + t
		}
	}
	e.act.apply(o)
}

type convAux struct {
	steps []epiStep
}

// ---- convolution ----

type convParams struct {
	N, C, H, W     int
	M, Cg, KH, KW  int
	group          int
	sh, sw, dh, dw int
	pt, pl, pb, pr int
	OH, OW         int
}

func convGeometry(n *node, xs, ws []int, transposed bool) (convParams, error) {
	var p convParams
	if len(xs) == 3 { // 1-D conv: treat as H=1
		xs = []int{xs[0], xs[1], 1, xs[2]}
		ws = []int{ws[0], ws[1], 1, ws[2]}
	}
	if len(xs) != 4 || len(ws) != 4 {
		return p, fmt.Errorf("only 1-D/2-D convolution supported, got input %v weight %v", xs, ws)
	}
	p.N, p.C, p.H, p.W = xs[0], xs[1], xs[2], xs[3]
	p.group = int(n.attrInt("group", 1))
	if transposed {
		p.Cg = ws[0] / p.group
		p.M = ws[1] * p.group
	} else {
		p.M, p.Cg = ws[0], ws[1]
	}
	p.KH, p.KW = ws[2], ws[3]
	two := func(name string, def int) (int, int) {
		v := toInts(n.attrInts(name))
		switch len(v) {
		case 0:
			return def, def
		case 1:
			return 1, v[0] // 1-D
		}
		return v[0], v[1]
	}
	p.sh, p.sw = two("strides", 1)
	p.dh, p.dw = two("dilations", 1)
	pads := toInts(n.attrInts("pads"))
	switch len(pads) {
	case 4:
		p.pt, p.pl, p.pb, p.pr = pads[0], pads[1], pads[2], pads[3]
	case 2:
		p.pl, p.pr = pads[0], pads[1]
	}
	ekh := p.dh*(p.KH-1) + 1
	ekw := p.dw*(p.KW-1) + 1
	if transposed {
		outPad := toInts(n.attrInts("output_padding"))
		oph, opw := 0, 0
		if len(outPad) == 2 {
			oph, opw = outPad[0], outPad[1]
		} else if len(outPad) == 1 {
			opw = outPad[0]
		}
		if os := toInts(n.attrInts("output_shape")); len(os) >= 2 {
			p.OH, p.OW = os[len(os)-2], os[len(os)-1]
			th := p.sh*(p.H-1) + oph + ekh - p.OH
			tw := p.sw*(p.W-1) + opw + ekw - p.OW
			p.pt, p.pb = th/2, th-th/2
			p.pl, p.pr = tw/2, tw-tw/2
		} else {
			p.OH = p.sh*(p.H-1) + oph + ekh - p.pt - p.pb
			p.OW = p.sw*(p.W-1) + opw + ekw - p.pl - p.pr
		}
		return p, nil
	}
	switch ap := n.attrString("auto_pad", "NOTSET"); ap {
	case "SAME_UPPER", "SAME_LOWER":
		oh := (p.H + p.sh - 1) / p.sh
		ow := (p.W + p.sw - 1) / p.sw
		th := max(0, (oh-1)*p.sh+ekh-p.H)
		tw := max(0, (ow-1)*p.sw+ekw-p.W)
		if ap == "SAME_UPPER" {
			p.pt, p.pb, p.pl, p.pr = th/2, th-th/2, tw/2, tw-tw/2
		} else {
			p.pt, p.pb, p.pl, p.pr = th-th/2, th/2, tw-tw/2, tw/2
		}
	case "VALID":
		p.pt, p.pb, p.pl, p.pr = 0, 0, 0, 0
	}
	p.OH = (p.H+p.pt+p.pb-ekh)/p.sh + 1
	p.OW = (p.W+p.pl+p.pr-ekw)/p.sw + 1
	if p.OH <= 0 || p.OW <= 0 {
		return p, fmt.Errorf("conv output would be empty (input %v)", xs)
	}
	return p, nil
}

func opConv(n *node, in []*Tensor) ([]*Tensor, error) {
	x, w := in[0], in[1]
	if x.DType != Float32 {
		return nil, fmt.Errorf("conv expects float input")
	}
	p, err := convGeometry(n, x.Shape, w.Shape, false)
	if err != nil {
		return nil, err
	}
	var bias []float32
	if len(in) > 2 && in[2] != nil {
		bias = in[2].F
	}
	var steps []epiStep
	if a, ok := n.aux.(*convAux); ok {
		steps = a.steps
	}
	outShape := []int{p.N, p.M, p.OH, p.OW}
	if len(x.Shape) == 3 {
		outShape = []int{p.N, p.M, p.OW}
	}
	out := newFloatRaw(outShape...) // every conv path writes all of it
	spatial := p.OH * p.OW
	inSz := p.C * p.H * p.W
	outSz := p.M * spatial
	// bias + fused steps for one output channel, applied by each conv path
	// to its output as soon as it is computed
	var chanEpi func(m int, o []float32)
	if bias != nil && len(steps) == 1 && steps[0].act.kind == actClip && len(steps[0].scale) == 0 && len(steps[0].shift) == 0 {
		lo, hi := steps[0].act.a, steps[0].act.b
		chanEpi = func(m int, o []float32) {
			b := bias[m]
			start := 0
			if b != 0 && lo < hi && hi > 0 {
				start = vectorBiasClip(o, b, lo, hi)
			}
			for i := start; i < len(o); i++ {
				o[i] = min(max(o[i]+b, lo), hi)
			}
		}
	} else if bias != nil || len(steps) > 0 {
		chanEpi = func(m int, o []float32) {
			if bias != nil {
				bv := bias[m]
				for i := range o {
					o[i] += bv
				}
			}
			for i := range steps {
				steps[i].apply(o, m)
			}
		}
	}
	item := func(b int, par bool) {
		xb := x.F[b*inSz : (b+1)*inSz]
		ob := out.F[b*outSz : (b+1)*outSz]
		switch {
		case n.packed != nil && len(x.Shape) == 3 && p.OH == 1 && p.C == p.Cg && spatial < panelW:
			convShort(p, xb, n.packed, ob, chanEpi)
		case n.win != nil && winEligible(p):
			winConv(p, xb, n.win, ob, par, chanEpi)
		case p.group == p.C && p.Cg == 1 && p.M == p.C:
			convDepthwise(p, xb, w.F, ob, par, chanEpi)
		default:
			convGemmMode(p, xb, w.F, ob, par, chanEpi, n.strategy)
		}
	}
	if p.N >= threads() && p.N > 1 {
		// A batch of at least one item per thread: run the items in
		// parallel, each serially. One parallel region instead of a few
		// per item; the arithmetic is the same.
		parallelFor(p.N, outSz*max(1, p.C*p.KH*p.KW/p.group), func(lo, hi int) {
			for b := lo; b < hi; b++ {
				item(b, false)
			}
		})
	} else {
		for b := 0; b < p.N; b++ {
			item(b, true)
		}
	}
	return []*Tensor{out}, nil
}

const convColBlock = 1024

func convGemm(p convParams, x, w, out []float32, par bool, chanEpi func(int, []float32)) {
	convGemmMode(p, x, w, out, par, chanEpi, "")
}
func convGemmMode(p convParams, x, w, out []float32, par bool, chanEpi func(m int, o []float32), strategy string) {
	spatial := p.OH * p.OW
	Mg := p.M / p.group
	K := p.Cg * p.KH * p.KW
	pointwise := p.KH == 1 && p.KW == 1 && p.sh == 1 && p.sw == 1 && p.pt == 0 && p.pl == 0 && p.pb == 0 && p.pr == 0
	for g := 0; g < p.group; g++ {
		wg := w[g*Mg*K : (g+1)*Mg*K]
		xg := x[g*p.Cg*p.H*p.W : (g+1)*p.Cg*p.H*p.W]
		og := out[g*Mg*spatial : (g+1)*Mg*spatial]
		var epi rowEpi
		if chanEpi != nil {
			m0 := g * Mg
			epi = func(i, _ int, c []float32) { chanEpi(m0+i, c) }
		}
		if pointwise {
			gemmEpi(Mg, spatial, K, wg, xg, og, false, par, epi)
			continue
		}
		if strategy != "im2col" && canPanel(p) && (p.OW%panelW == 0 || strategy == "panels") {
			convPanels(p, xg, wg, og, par, epi)
			continue
		}
		blocks := (spatial + convColBlock - 1) / convColBlock
		if !par || blocks < threads() {
			col := getFloats(K * spatial) // im2col writes all of it
			im2col(p, xg, col, 0, spatial)
			gemmEpi(Mg, spatial, K, wg, col, og, false, par, epi)
			putFloats(col)
			continue
		}
		parallelFor(blocks, Mg*K*convColBlock/4, func(lo, hi int) {
			col := getFloats(K * convColBlock)
			tmp := getFloats(Mg * convColBlock)
			defer putFloats(col)
			defer putFloats(tmp)
			for blk := lo; blk < hi; blk++ {
				c0 := blk * convColBlock
				c1 := min(c0+convColBlock, spatial)
				nc := c1 - c0
				im2col(p, xg, col[:K*nc], c0, c1)
				sgemmSerial(Mg, nc, K, wg, col[:K*nc], tmp[:Mg*nc])
				for m := 0; m < Mg; m++ {
					o := og[m*spatial+c0 : m*spatial+c1]
					copy(o, tmp[m*nc:(m+1)*nc])
					if chanEpi != nil {
						chanEpi(g*Mg+m, o)
					}
				}
			}
		})
	}
}

// im2col fills col[K, c1-c0] with patches for output positions [c0,c1).
func im2col(p convParams, x, col []float32, c0, c1 int) {
	nc := c1 - c0
	K := p.Cg * p.KH * p.KW
	for r := 0; r < K; r++ {
		c := r / (p.KH * p.KW)
		ky := (r / p.KW) % p.KH
		kx := r % p.KW
		xc := x[c*p.H*p.W : (c+1)*p.H*p.W]
		dst := col[r*nc : (r+1)*nc]
		oy, ox := c0/p.OW, c0%p.OW
		for i := 0; i < nc; {
			iy := oy*p.sh - p.pt + ky*p.dh
			// run along the current output row
			run := min(p.OW-ox, nc-i)
			if iy < 0 || iy >= p.H {
				clear(dst[i : i+run])
			} else {
				row := xc[iy*p.W : (iy+1)*p.W]
				ixBase := -p.pl + kx*p.dw
				if p.sw == 1 {
					for j := 0; j < run; j++ {
						ix := ox + j + ixBase
						if ix >= 0 && ix < p.W {
							dst[i+j] = row[ix]
						} else {
							dst[i+j] = 0
						}
					}
				} else {
					for j := 0; j < run; j++ {
						ix := (ox+j)*p.sw + ixBase
						if ix >= 0 && ix < p.W {
							dst[i+j] = row[ix]
						} else {
							dst[i+j] = 0
						}
					}
				}
			}
			i += run
			ox = 0
			oy++
		}
	}
}

func convDepthwise(p convParams, x, w, out []float32, par bool, chanEpi func(m int, o []float32)) {
	spatial := p.OH * p.OW
	scratch := depthTileScratch(p)
	pfor(par, p.C, spatial*p.KH*p.KW, func(lo, hi int) {
		var padded []float32
		if scratch > 0 {
			padded = getFloatsZero(max(poolMin, scratch))
			defer putFloats(padded)
		}
		for c := lo; c < hi; c++ {
			xc := x[c*p.H*p.W : (c+1)*p.H*p.W]
			wc := w[c*p.KH*p.KW : (c+1)*p.KH*p.KW]
			oc := out[c*spatial : (c+1)*spatial]
			if padded != nil && depthTile(p, xc, wc, oc, padded) {
				if chanEpi != nil {
					chanEpi(c, oc)
				}
				continue
			}
			clear(oc)
			for kx := 0; kx < p.KW; kx++ {
				off := kx*p.dw - p.pl
				// valid ox: 0 <= ox*sw + off < W
				oxLo := 0
				if off < 0 {
					oxLo = (-off + p.sw - 1) / p.sw
				}
				oxHi := p.OW
				if lim := (p.W - 1 - off); lim < 0 {
					oxHi = 0
				} else {
					oxHi = min(oxHi, lim/p.sw+1)
				}
				if oxLo >= oxHi {
					continue
				}
				for ky := 0; ky < p.KH; ky++ {
					wv := wc[ky*p.KW+kx]
					if wv == 0 {
						continue
					}
					for oy := 0; oy < p.OH; oy++ {
						iy := oy*p.sh - p.pt + ky*p.dh
						if iy < 0 || iy >= p.H {
							continue
						}
						row := xc[iy*p.W : (iy+1)*p.W]
						orow := oc[oy*p.OW : (oy+1)*p.OW]
						if p.sw == 1 {
							src := row[oxLo+off : oxHi+off]
							dst := orow[oxLo:oxHi]
							axpy(dst, src, wv)
						} else {
							for ox := oxLo; ox < oxHi; ox++ {
								orow[ox] += wv * row[ox*p.sw+off]
							}
						}
					}
				}
			}
			if chanEpi != nil {
				chanEpi(c, oc)
			}
		}
	})
}

type convTAux struct {
	wt [][]float32 // per group: [Mg*KH*KW, Cg]
}

func init() {
	preparers["ConvTranspose"] = func(n *node, consts map[string]*Tensor) {
		w, ok := consts[n.inputs[1]]
		if !ok {
			return
		}
		n.aux = prepConvT(w, int(n.attrInt("group", 1)))
	}
}

func prepConvT(w *Tensor, group int) *convTAux {
	Cg := w.Shape[0] / group
	Mk := w.Shape[1] * w.Shape[2] * w.Shape[3]
	aux := &convTAux{}
	for g := 0; g < group; g++ {
		wg := w.F[g*Cg*Mk : (g+1)*Cg*Mk] // [Cg, Mk]
		wt := make([]float32, Mk*Cg)
		for c := 0; c < Cg; c++ {
			for r := 0; r < Mk; r++ {
				wt[r*Cg+c] = wg[c*Mk+r]
			}
		}
		aux.wt = append(aux.wt, wt)
	}
	return aux
}

func opConvTranspose(n *node, in []*Tensor) ([]*Tensor, error) {
	x, w := in[0], in[1]
	p, err := convGeometry(n, x.Shape, w.Shape, true)
	if err != nil {
		return nil, err
	}
	aux, ok := n.aux.(*convTAux)
	if !ok {
		aux = prepConvT(w, p.group)
	}
	var bias []float32
	if len(in) > 2 && in[2] != nil {
		bias = in[2].F
	}
	out := newFloatZero(p.N, p.M, p.OH, p.OW)
	Mg := p.M / p.group
	Mk := Mg * p.KH * p.KW
	HW := p.H * p.W
	ospatial := p.OH * p.OW
	cols := make([]float32, Mk*HW)
	for b := 0; b < p.N; b++ {
		for g := 0; g < p.group; g++ {
			xg := x.F[(b*p.C+g*p.Cg)*HW : (b*p.C+(g+1)*p.Cg)*HW]
			sgemm(Mk, HW, p.Cg, aux.wt[g], xg, cols, false)
			og := out.F[(b*p.M+g*Mg)*ospatial : (b*p.M+(g+1)*Mg)*ospatial]
			parallelFor(Mg, HW*p.KH*p.KW, func(lo, hi int) {
				for m := lo; m < hi; m++ {
					om := og[m*ospatial : (m+1)*ospatial]
					for ky := 0; ky < p.KH; ky++ {
						for kx := 0; kx < p.KW; kx++ {
							src := cols[((m*p.KH+ky)*p.KW+kx)*HW:]
							for iy := 0; iy < p.H; iy++ {
								oy := iy*p.sh - p.pt + ky*p.dh
								if oy < 0 || oy >= p.OH {
									continue
								}
								for ix := 0; ix < p.W; ix++ {
									ox := ix*p.sw - p.pl + kx*p.dw
									if ox < 0 || ox >= p.OW {
										continue
									}
									om[oy*p.OW+ox] += src[iy*p.W+ix]
								}
							}
						}
					}
					if bias != nil {
						bv := bias[g*Mg+m]
						for i := range om {
							om[i] += bv
						}
					}
				}
			})
		}
	}
	return []*Tensor{out}, nil
}

func opBatchNorm(n *node, in []*Tensor) ([]*Tensor, error) {
	x, scale, bias, mean, vr := in[0], in[1].F, in[2].F, in[3].F, in[4].F
	eps := n.attrFloat("epsilon", 1e-5)
	out := newFloatZero(x.Shape...)
	C := x.Shape[1]
	inner := numel(x.Shape[2:])
	N := x.Shape[0]
	for b := 0; b < N; b++ {
		for c := 0; c < C; c++ {
			s := scale[c] / float32(math.Sqrt(float64(vr[c]+eps)))
			t := bias[c] - mean[c]*s
			src := x.F[(b*C+c)*inner : (b*C+c+1)*inner]
			dst := out.F[(b*C+c)*inner : (b*C+c+1)*inner]
			for i, v := range src {
				dst[i] = v*s + t
			}
		}
	}
	return []*Tensor{out}, nil
}

func globalPool(x *Tensor, isMax bool) ([]*Tensor, error) {
	N, C := x.Shape[0], x.Shape[1]
	inner := numel(x.Shape[2:])
	shape := []int{N, C}
	for range x.Shape[2:] {
		shape = append(shape, 1)
	}
	out := newFloatZero(shape...)
	for i := 0; i < N*C; i++ {
		src := x.F[i*inner : (i+1)*inner]
		if isMax {
			m := float32(math.Inf(-1))
			for _, v := range src {
				m = max(m, v)
			}
			out.F[i] = m
		} else {
			var s float32
			for _, v := range src {
				s += v
			}
			out.F[i] = s / float32(inner)
		}
	}
	return []*Tensor{out}, nil
}

func pool2d(n *node, x *Tensor, isMax bool) ([]*Tensor, error) {
	if len(x.Shape) != 4 {
		return nil, fmt.Errorf("only 2-D pooling supported")
	}
	N, C, H, W := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	k := toInts(n.attrInts("kernel_shape"))
	s := toInts(n.attrInts("strides"))
	if len(s) == 0 {
		s = []int{1, 1}
	}
	d := toInts(n.attrInts("dilations"))
	if len(d) == 0 {
		d = []int{1, 1}
	}
	pads := toInts(n.attrInts("pads"))
	if len(pads) == 0 {
		pads = []int{0, 0, 0, 0}
	}
	ceil := n.attrInt("ceil_mode", 0) == 1
	countPad := n.attrInt("count_include_pad", 0) == 1
	ekh, ekw := d[0]*(k[0]-1)+1, d[1]*(k[1]-1)+1
	outDim := func(in, pa, pb, ek, st int) int {
		v := float64(in+pa+pb-ek)/float64(st) + 1
		if ceil {
			o := int(math.Ceil(v))
			if (o-1)*st >= in+pa { // last window must start inside input+left pad
				o--
			}
			return o
		}
		return int(math.Floor(v))
	}
	if ap := n.attrString("auto_pad", "NOTSET"); ap == "SAME_UPPER" || ap == "SAME_LOWER" {
		oh, ow := (H+s[0]-1)/s[0], (W+s[1]-1)/s[1]
		th, tw := max(0, (oh-1)*s[0]+ekh-H), max(0, (ow-1)*s[1]+ekw-W)
		pads = []int{th / 2, tw / 2, th - th/2, tw - tw/2}
		if ap == "SAME_LOWER" {
			pads = []int{th - th/2, tw - tw/2, th / 2, tw / 2}
		}
	}
	OH := outDim(H, pads[0], pads[2], ekh, s[0])
	OW := outDim(W, pads[1], pads[3], ekw, s[1])
	out := newFloatZero(N, C, OH, OW)
	max3 := isMax && k[0] == 3 && k[1] == 3 && d[0] == 1 && d[1] == 1
	parallelFor(N*C, OH*OW*k[0]*k[1], func(lo, hi int) {
		for i := lo; i < hi; i++ {
			src := x.F[i*H*W : (i+1)*H*W]
			dst := out.F[i*OH*OW : (i+1)*OH*OW]
			for oy := 0; oy < OH; oy++ {
				for ox := 0; ox < OW; ox++ {
					// Keep the generic border handling and row-major max order.
					if max3 {
						y, x0 := oy*s[0]-pads[0], ox*s[1]-pads[1]
						if y >= 0 && y <= H-3 && x0 >= 0 && x0 <= W-3 {
							j := y*W + x0
							a, b, c := src[j:j+3], src[j+W:j+W+3], src[j+2*W:j+2*W+3]
							dst[oy*OW+ox] = max(float32(math.Inf(-1)), a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2])
							continue
						}
					}
					var acc float32
					if isMax {
						acc = float32(math.Inf(-1))
					}
					cnt := 0
					for ky := 0; ky < k[0]; ky++ {
						iy := oy*s[0] - pads[0] + ky*d[0]
						for kx := 0; kx < k[1]; kx++ {
							ix := ox*s[1] - pads[1] + kx*d[1]
							if iy < 0 || iy >= H || ix < 0 || ix >= W {
								if countPad && iy < H+pads[2] && ix < W+pads[3] {
									cnt++
								}
								continue
							}
							v := src[iy*W+ix]
							if isMax {
								acc = max(acc, v)
							} else {
								acc += v
							}
							cnt++
						}
					}
					if !isMax && cnt > 0 {
						acc /= float32(cnt)
					}
					dst[oy*OW+ox] = acc
				}
			}
		}
	})
	return []*Tensor{out}, nil
}

func opResize(n *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	r := len(x.Shape)
	var scales []float32
	var sizes []int
	if n.opType == "Upsample" || n.opset < 11 {
		if len(in) > 1 && in[1] != nil {
			scales = in[1].AsFloat()
		} else {
			scales = n.attrs["scales"].Floats
		}
	} else {
		if len(in) > 2 && in[2] != nil && in[2].Len() > 0 {
			scales = in[2].AsFloat()
		}
		if len(in) > 3 && in[3] != nil && in[3].Len() > 0 {
			sizes = toInts(in[3].AsInt())
		}
	}
	outShape := make([]int, r)
	sc := make([]float64, r)
	for i := 0; i < r; i++ {
		if sizes != nil {
			outShape[i] = sizes[i]
			sc[i] = float64(sizes[i]) / float64(x.Shape[i])
		} else {
			outShape[i] = int(math.Floor(float64(x.Shape[i]) * float64(scales[i])))
			sc[i] = float64(scales[i])
		}
	}
	if r != 4 || outShape[0] != x.Shape[0] || outShape[1] != x.Shape[1] {
		return nil, fmt.Errorf("resize: only spatial resize of 4-D tensors supported (%v -> %v)", x.Shape, outShape)
	}
	mode := n.attrString("mode", "nearest")
	ctm := n.attrString("coordinate_transformation_mode", "half_pixel")
	if n.opType == "Upsample" || n.opset < 11 {
		ctm = "asymmetric"
	}
	nearestMode := n.attrString("nearest_mode", "round_prefer_floor")
	H, W := x.Shape[2], x.Shape[3]
	OH, OW := outShape[2], outShape[3]
	coord := func(o int, scale float64, inLen, outLen int) float64 {
		xf := float64(o)
		switch ctm {
		case "asymmetric":
			return xf / scale
		case "align_corners":
			if outLen == 1 {
				return 0
			}
			return xf * float64(inLen-1) / float64(outLen-1)
		case "pytorch_half_pixel":
			if outLen == 1 {
				return 0
			}
			return (xf+0.5)/scale - 0.5
		case "tf_half_pixel_for_nn":
			return (xf + 0.5) / scale
		default: // half_pixel
			return (xf+0.5)/scale - 0.5
		}
	}
	out := newFloatZero(outShape...)
	NC := x.Shape[0] * x.Shape[1]
	switch mode {
	case "nearest":
		round := func(v float64) int {
			switch nearestMode {
			case "floor":
				return int(math.Floor(v))
			case "ceil":
				return int(math.Ceil(v))
			case "round_prefer_ceil":
				return int(math.Floor(v + 0.5))
			default:
				if v-math.Floor(v) == 0.5 {
					return int(math.Floor(v))
				}
				return int(math.Round(v))
			}
		}
		ys := make([]int, OH)
		for o := range ys {
			ys[o] = max(0, min(H-1, round(coord(o, sc[2], H, OH))))
		}
		xs := make([]int, OW)
		for o := range xs {
			xs[o] = max(0, min(W-1, round(coord(o, sc[3], W, OW))))
		}
		parallelFor(NC, OH*OW, func(lo, hi int) {
			for c := lo; c < hi; c++ {
				src := x.F[c*H*W : (c+1)*H*W]
				dst := out.F[c*OH*OW : (c+1)*OH*OW]
				for oy, iy := range ys {
					row := src[iy*W : (iy+1)*W]
					drow := dst[oy*OW : (oy+1)*OW]
					for ox, ix := range xs {
						drow[ox] = row[ix]
					}
				}
			}
		})
	case "linear", "bilinear":
		type lin struct {
			i0, i1 int
			w      float32
		}
		mk := func(outLen, inLen int, scale float64) []lin {
			l := make([]lin, outLen)
			for o := range l {
				v := coord(o, scale, inLen, outLen)
				v = max(0, min(float64(inLen-1), v))
				i0 := int(math.Floor(v))
				i1 := min(i0+1, inLen-1)
				l[o] = lin{i0, i1, float32(v - float64(i0))}
			}
			return l
		}
		ly, lx := mk(OH, H, sc[2]), mk(OW, W, sc[3])
		parallelFor(NC, OH*OW*4, func(lo, hi int) {
			for c := lo; c < hi; c++ {
				src := x.F[c*H*W : (c+1)*H*W]
				dst := out.F[c*OH*OW : (c+1)*OH*OW]
				for oy, yy := range ly {
					r0 := src[yy.i0*W : (yy.i0+1)*W]
					r1 := src[yy.i1*W : (yy.i1+1)*W]
					drow := dst[oy*OW : (oy+1)*OW]
					for ox, xx := range lx {
						top := r0[xx.i0] + (r0[xx.i1]-r0[xx.i0])*xx.w
						bot := r1[xx.i0] + (r1[xx.i1]-r1[xx.i0])*xx.w
						drow[ox] = top + (bot-top)*yy.w
					}
				}
			}
		})
	default:
		return nil, fmt.Errorf("resize: mode %q not supported", mode)
	}
	return []*Tensor{out}, nil
}

func canPanel(p convParams) bool {
	return p.sw == 1 && p.OW >= panelW && p.M/p.group >= 4 && p.Cg*p.KH*p.KW > 0 && SIMD() != "generic"
}

// convPanels lowers each 16-pixel strip directly into the kernel's B
// layout. The destination stride is the full image, avoiding a copy out.
func convPanels(p convParams, x, w, out []float32, par bool, epi rowEpi) {
	m, k, spatial := p.M/p.group, p.Cg*p.KH*p.KW, p.OH*p.OW
	pfor(par, p.OH, m*k*p.OW/4, func(lo, hi int) {
		buf := getFloats(k * panelW)
		defer putFloats(buf)
		for y := lo; y < hi; y++ {
			// Overlap the last panel within this row. The epilogue runs
			// only once, after all overlapping stores have finished.
			for start := 0; start < p.OW; start += panelW {
				j := min(start, p.OW-panelW)
				at := 0
				for c := 0; c < p.Cg; c++ {
					for ky := 0; ky < p.KH; ky++ {
						iy := y*p.sh - p.pt + ky*p.dh
						if iy < 0 || iy >= p.H {
							clear(buf[at : at+p.KW*panelW])
							at += p.KW * panelW
							continue
						}
						row := x[(c*p.H+iy)*p.W:][:p.W]
						for kx := 0; kx < p.KW; kx++ {
							ix := j - p.pl + kx*p.dw
							dst := buf[at : at+panelW]
							if ix >= 0 && ix+panelW <= p.W {
								copy(dst, row[ix:ix+panelW])
							} else {
								clear(dst)
								l, r := max(ix, 0), min(ix+panelW, p.W)
								if l < r {
									copy(dst[l-ix:], row[l:r])
								}
							}
							at += panelW
						}
					}
				}
				storePanel(m, k, w, buf, out[y*p.OW+j:], spatial)
			}
			if epi != nil {
				for i := 0; i < m; i++ {
					epi(i, y*p.OW, out[i*spatial+y*p.OW:][:p.OW])
				}
			}
		}
	})
}

// Short one-dimensional convolutions have too few positions to fill a
// SIMD panel. Vectorize over output channels instead of spatial positions.
func convShort(p convParams, x, weights, out []float32, epi func(int, []float32)) {
	k := p.C * p.KW
	patch := getFloats(p.OW * k)
	defer putFloats(patch)
	for j := 0; j < p.OW; j++ {
		row := patch[j*k:][:k]
		for c := 0; c < p.C; c++ {
			for r := 0; r < p.KW; r++ {
				pos := j*p.sw - p.pl + r*p.dw
				v := float32(0)
				if pos >= 0 && pos < p.W {
					v = x[c*p.W+pos]
				}
				row[c*p.KW+r] = v
			}
		}
	}
	var tile [panelW * panelW]float32
	for i := 0; i < p.M; i += panelW {
		storePanel(p.OW, k, patch, weights[i*k:], tile[:], panelW)
		for m := 0; m < min(panelW, p.M-i); m++ {
			dst := out[(i+m)*p.OW:][:p.OW]
			for j := range dst {
				dst[j] = tile[j*panelW+m]
			}
			if epi != nil {
				epi(i+m, dst)
			}
		}
	}
}

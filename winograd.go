package goonnx

// F(2x2,3x3). Each transform coordinate becomes an independent GEMM.
// Selected only through tuning: the transforms change FP32 rounding.
func winEligible(p convParams) bool {
	return p.group == 1 && p.KH == 3 && p.KW == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.C > 0 && p.M > 0 && p.OW > 0 && p.OH > 0
}

func winFilter(a, b, c float32) [4]float32 {
	return [4]float32{a, (a + b + c) * .5, (a - b + c) * .5, c}
}
func winInput(a, b, c, d float32) [4]float32 { return [4]float32{a - c, b + c, c - b, b - d} }

func winWeights(w []float32) []float32 {
	size := len(w) / 9
	out := make([]float32, 16*size)
	for i := 0; i < size; i++ {
		var tmp [3][4]float32
		for y := range 3 {
			r := w[i*9+y*3:]
			tmp[y] = winFilter(r[0], r[1], r[2])
		}
		for x := range 4 {
			for y, v := range winFilter(tmp[0][x], tmp[1][x], tmp[2][x]) {
				out[(4*y+x)*size+i] = v
			}
		}
	}
	return out
}

func winConv(p convParams, x, w, out []float32, par bool, epi func(int, []float32)) {
	tw := (p.OW + 1) / 2
	tiles := tw * ((p.OH + 1) / 2)
	const block = 256
	// Bound temporary memory even for large input images.
	scratch := getFloats(16 * (p.C + p.M) * min(block, tiles))
	defer putFloats(scratch)
	for base := 0; base < tiles; base += block {
		count := min(block, tiles-base)
		inputs, products := scratch[:16*p.C*count], scratch[16*p.C*count:]
		pfor(par, p.C, count*48, func(lo, hi int) {
			for c := lo; c < hi; c++ {
				for t := 0; t < count; t++ {
					y0, x0 := 2*((base+t)/tw)-p.pt, 2*((base+t)%tw)-p.pl
					var tmp [4][4]float32
					for r := range 4 {
						y := y0 + r
						if y < 0 || y >= p.H {
							continue
						}
						row := x[(c*p.H+y)*p.W:][:p.W]
						var a [4]float32
						l, u := max(0, x0), min(x0+4, p.W)
						if l < u {
							copy(a[l-x0:], row[l:u])
						}
						tmp[r] = winInput(a[0], a[1], a[2], a[3])
					}
					for j := range 4 {
						for i, v := range winInput(tmp[0][j], tmp[1][j], tmp[2][j], tmp[3][j]) {
							inputs[((4*i+j)*p.C+c)*count+t] = v
						}
					}
				}
			}
		})
		pfor(par, 16, p.M*p.C*count, func(lo, hi int) {
			for q := lo; q < hi; q++ {
				sgemmSerial(p.M, count, p.C, w[q*p.M*p.C:], inputs[q*p.C*count:], products[q*p.M*count:])
			}
		})
		pfor(par, p.M, count*32, func(lo, hi int) {
			for m := lo; m < hi; m++ {
				for t := 0; t < count; t++ {
					var tmp [4][2]float32
					for r := range 4 {
						stride := p.M * count
						a := products[(4*r*p.M+m)*count+t:]
						tmp[r] = [2]float32{a[0] + a[stride] + a[2*stride], a[stride] - a[2*stride] - a[3*stride]}
					}
					y, x0 := 2*((base+t)/tw), 2*((base+t)%tw)
					for j := 0; j < 2 && x0+j < p.OW; j++ {
						at := (m*p.OH+y)*p.OW + x0 + j
						out[at] = tmp[0][j] + tmp[1][j] + tmp[2][j]
						if y+1 < p.OH {
							out[at+p.OW] = tmp[1][j] - tmp[2][j] - tmp[3][j]
						}
					}
				}
			}
		})
	}
	if epi != nil {
		for i := 0; i < p.M; i++ {
			epi(i, out[i*p.OH*p.OW:][:p.OH*p.OW])
		}
	}
}

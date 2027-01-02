package goonnx

import (
	"fmt"
	"sync/atomic"
)

func init() { reg("com.microsoft::MatMulNBits", matmulNBits) }

func nibble[T byte | int64](x []T, i int) int64 { return int64(x[i/2]) >> uint(4*(i%2)) & 15 }

// Microsoft MatMulNBits stores one packed block per output column and
// K block. Zero points start on a fresh byte for every column.
func matmulNBits(n *node, in []*Tensor) ([]*Tensor, error) {
	k, cols, block := int(n.attrInt("K", 0)), int(n.attrInt("N", 0)), int(n.attrInt("block_size", 0))
	if n.attrInt("bits", 4) != 4 || k <= 0 || cols <= 0 || block < 16 || block&(block-1) != 0 || len(in) < 3 || in[0] == nil || in[1] == nil || in[2] == nil {
		return nil, fmt.Errorf("expected 4-bit packed weights with power-of-two block size >=16")
	}
	if weights, ok := n.aux.([]byte); ok {
		return runNBits(n, in, k, cols, block, weights)
	}
	return runNBits(n, in, k, cols, block, in[1].I)
}

func runNBits[T byte | int64](n *node, in []*Tensor, k, cols, block int, weights []T) ([]*Tensor, error) {
	x, sc := in[0], in[2]
	if x.DType != Float32 || len(x.Shape) < 1 || x.Shape[len(x.Shape)-1] != k {
		return nil, fmt.Errorf("invalid activation shape or type")
	}
	blocks := 1 + (k-1)/block
	if len(sc.F)/cols != blocks || len(sc.F)%cols != 0 || len(weights)/(block/2) != len(sc.F) || len(weights)%(block/2) != 0 {
		return nil, fmt.Errorf("invalid scale or weight size")
	}
	var zp, bias *Tensor
	if len(in) > 3 {
		zp = in[3]
	}
	if len(in) > 4 && in[4] != nil {
		return nil, fmt.Errorf("g_idx not supported")
	}
	if len(in) > 5 {
		bias = in[5]
	}
	if bias != nil && len(bias.F) != cols {
		return nil, fmt.Errorf("expected one bias per column")
	}
	zbytes := (blocks + 1) / 2
	if zp != nil && !((zp.DType == Int64 && len(zp.I) == cols*zbytes) || (zp.DType == Float32 && len(zp.F) == len(sc.F))) {
		return nil, fmt.Errorf("invalid zero points")
	}
	shape := append(append([]int(nil), x.Shape[:len(x.Shape)-1]...), cols)
	y := newFloatRaw(shape...)
	if bw, ok := any(weights).([]byte); ok && n.strategy != "lut" && block%2 == 0 && (zp == nil || zp.DType == Int64) {
		if len(x.F)/k >= 8 {
			nbitsGEMM(y.F, x.F, bw, sc.F, zp, bias, k, cols, block, blocks, zbytes)
		} else {
			nbitsBlocks(y.F, x.F, bw, sc.F, zp, bias, k, cols, block, blocks, zbytes)
		}
		return []*Tensor{y}, nil
	}
	parallelFor(len(x.F)/k, k*cols, func(lo, hi int) {
		var lut []float32
		if n.strategy == "lut" {
			lut = make([]float32, 16*((k+3)/4))
		}
		for i := lo; i < hi; i++ {
			a := x.F[i*k:][:k]
			if lut != nil {
				buildLookup(lut, a)
			}
			for j := 0; j < cols; j++ {
				var sum float32
				for b := 0; b < blocks; b++ {
					at := j*blocks + b
					z := float32(8)
					if zp != nil {
						if zp.DType == Int64 {
							z = float32(nibble(zp.I[j*zbytes:], b))
						} else {
							z = zp.F[at]
						}
					}
					data := weights[at*(block/2):][:block/2]
					row := a[b*block : min((b+1)*block, k)]
					var dot float32
					if lut != nil {
						dot = lookupDot(lut[b*block*4:], data, len(row), z)
					} else {
						for l, v := range row {
							dot += v * (float32(nibble(data, l)) - z)
						}
					}
					sum += dot * sc.F[at]
				}
				if bias != nil {
					sum += bias.F[j]
				}
				y.F[i*cols+j] = sum
			}
		}
	})
	return []*Tensor{y}, nil
}

// Each 4-activation group has 16 subset sums. Reuse these across all
// output columns, one lookup per weight bit plane. Tail lanes are zero.
func buildLookup(lut, a []float32) {
	for i := 0; i < len(a); i += 4 {
		t := lut[i*4:][:16]
		t[0] = 0
		for j := 0; j < 4; j++ {
			v := float32(0)
			if i+j < len(a) {
				v = a[i+j]
			}
			for l := 0; l < 1<<j; l++ {
				t[1<<j+l] = t[l] + v
			}
		}
	}
}

func lookupDot[T byte | int64](lut []float32, data []T, k int, z float32) float32 {
	var dot float32
	for i := 0; i < k; i += 4 {
		t := lut[i*4:][:16]
		bits := uint32(data[i/2]) | uint32(data[i/2+1])<<8
		var v float32
		for p := 0; p < 4; p++ {
			mask := ((bits & 0x1111) * 0x1248 >> 12) & 15
			v += float32(int(1)<<p) * t[mask]
			bits >>= 1
		}
		dot += v - z*t[15]
	}
	return dot
}

// nibblePairs holds the two 4-bit values of every byte, low nibble first.
var nibblePairs = func() (t [256][2]float32) {
	for b := range t {
		t[b] = [2]float32{float32(b & 15), float32(b >> 4)}
	}
	return
}()

// nbitsBlocks is the packed-byte path. Weights are read straight from a
// table of nibble values, and the zero point is applied once per block as
// zero point × the block's activation sum, which is shared by every column.
// Results can differ from the portable loop in the last bits.
func nbitsBlocks(y, x []float32, weights []byte, scales []float32, zp, bias *Tensor, k, cols, block, blocks, zbytes int) {
	rows := len(x) / k
	asum := make([]float32, rows*blocks)
	for i := 0; i < rows; i++ {
		for b := 0; b < blocks; b++ {
			var t float32
			for _, v := range x[i*k+b*block : i*k+min((b+1)*block, k)] {
				t += v
			}
			asum[i*blocks+b] = t
		}
	}
	parallelFor(cols, rows*k*2, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			for i := 0; i < rows; i++ {
				a := x[i*k:][:k]
				var sum float32
				for b := 0; b < blocks; b++ {
					at := j*blocks + b
					z := float32(8)
					if zp != nil {
						z = float32(nibble(zp.I[j*zbytes:], b))
					}
					width := min(block, k-b*block)
					sum += (nibbleDot(a[b*block:][:width], weights[at*(block/2):][:(width+1)/2]) - z*asum[i*blocks+b]) * scales[at]
				}
				if bias != nil {
					sum += bias.F[j]
				}
				y[i*cols+j] = sum
			}
		}
	})
}

// nibbleDotScalar is the dot product of a with the 4-bit values packed in w.
func nibbleDotScalar(a []float32, w []byte) float32 {
	var s0, s1, s2, s3 float32
	l := 0
	for ; l+2 <= len(w) && 2*l+4 <= len(a); l += 2 {
		p, q := &nibblePairs[w[l]], &nibblePairs[w[l+1]]
		r := a[2*l : 2*l+4 : 2*l+4]
		s0 += r[0] * p[0]
		s1 += r[1] * p[1]
		s2 += r[2] * q[0]
		s3 += r[3] * q[1]
	}
	for ; 2*l < len(a); l++ {
		p := &nibblePairs[w[l]]
		s0 += a[2*l] * p[0]
		if 2*l+1 < len(a) {
			s1 += a[2*l+1] * p[1]
		}
	}
	return (s0 + s1) + (s2 + s3)
}

// dot4 is a dot product with four independent running sums.
func dot4(a, b []float32) float32 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// nbitsGEMMCalls counts uses of the many-row path, for tests.
var nbitsGEMMCalls atomic.Int64

// nbitsGEMM serves many rows at once (a speech encoder sends a whole clip):
// unpack the weights once into a [k x cols] FP32 buffer, then use the SIMD
// GEMM. The buffer is pooled and lives only for this call.
func nbitsGEMM(y, x []float32, weights []byte, scales []float32, zp, bias *Tensor, k, cols, block, blocks, zbytes int) {
	nbitsGEMMCalls.Add(1)
	rows := len(x) / k
	// Work through K in panels so the unpacked weights stay in cache
	// between unpacking and the GEMM reading them.
	panel := max(block, 256/block*block)
	w := getFloats(panel * cols)
	xp := getFloats(rows * panel)
	defer putFloats(w)
	defer putFloats(xp)
	const tile = 64
	for k0 := 0; k0 < k; k0 += panel {
		kn := min(panel, k-k0)
		b0, b1 := k0/block, (k0+kn+block-1)/block
		// Decode a tile of columns for one block into a small buffer, then
		// write it out row by row so the stores to w stay contiguous.
		parallelFor((cols+tile-1)/tile, kn*tile, func(lo, hi int) {
			var buf [tile * 64]float32
			tmp := buf[:]
			if block > 64 {
				tmp = make([]float32, tile*block)
			}
			for t := lo; t < hi; t++ {
				j0, j1 := t*tile, min((t+1)*tile, cols)
				for b := b0; b < b1; b++ {
					n := min(block, k-b*block)
					for j := j0; j < j1; j++ {
						at := j*blocks + b
						z := float32(8)
						if zp != nil {
							z = float32(nibble(zp.I[j*zbytes:], b))
						}
						var lut [16]float32
						for q := range lut {
							lut[q] = (float32(q) - z) * scales[at]
						}
						row := tmp[(j-j0)*block:][:block]
						for l, v := range weights[at*(block/2):][:block/2] {
							row[2*l], row[2*l+1] = lut[v&15], lut[v>>4]
						}
					}
					for l := 0; l < n; l++ {
						out := w[(b*block+l-k0)*cols+j0:][:j1-j0]
						for jj := range out {
							out[jj] = tmp[jj*block+l]
						}
					}
				}
			}
		})
		for i := 0; i < rows; i++ {
			copy(xp[i*kn:][:kn], x[i*k+k0:][:kn])
		}
		gemm(rows, cols, kn, xp[:rows*kn], w[:kn*cols], y, k0 > 0, true)
	}
	if bias != nil {
		for i := 0; i < len(y); i += cols {
			for j, v := range bias.F {
				y[i+j] += v
			}
		}
	}
}

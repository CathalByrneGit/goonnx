package goonnx

import "testing"

func TestLowBit(t *testing.T) {
	for _, k := range []int{1, 15, 16, 19, 53} {
		blocks := (k + 15) / 16
		n := &node{attrs: map[string]*attrProto{"K": {I: int64(k)}, "N": {I: 7}, "block_size": {I: 16}}}
		a, w, s, z := benchTensor(2, k), NewInt(7, blocks, 8), benchTensor(7, blocks), NewInt(7, (blocks+1)/2)
		for i := range w.I {
			w.I[i] = int64(i * 31 % 256)
		}
		for i := range z.I {
			z.I[i] = int64((i + 15) * 41 % 256)
		}
		packed := make([]byte, len(w.I))
		for i, v := range w.I {
			packed[i] = byte(v)
		}
		for _, strategy := range []string{"", "lut", "bytes"} {
			n.strategy, n.aux = strategy, nil
			if strategy == "bytes" {
				n.strategy, n.aux = "", packed
			}
			y, err := matmulNBits(n, []*Tensor{a, w, s, z})
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range y[0].F {
				j := i % 7
				var want float32
				for l := 0; l < k; l++ {
					b := l / 16
					weight := nibble(w.I, j*blocks*16+l) - nibble(z.I[j*z.Shape[1]:], b)
					want += a.F[i/7*k+l] * float32(weight) * s.F[j*blocks+b]
				}
				if d := v - want; d > 1e-4 || d < -1e-4 {
					t.Fatalf("k=%d %s %d got %g want %g", k, strategy, i, v, want)
				}
			}
		}
	}
}
func TestBF16(t *testing.T) {
	a, b := benchTensor(2, 67), benchTensor(67, 9)
	got, err := matmulBF(&node{}, a, b)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got[0].F {
		var s float32
		for l := range 67 {
			s += a.F[i/9*67+l] * b.F[l*9+i%9]
		}
		if v != expandBF(roundBF(s)) {
			t.Fatal(i, v, s)
		}
	}
	if roundBF(1+1.0/256) != 0x3f80 || roundBF(1+3.0/256) != 0x3f82 {
		t.Fatal("ties to even")
	}
}

// Many rows (the speech encoder sends ~125 at once) go through the GEMM path.
func TestNBitsManyRows(t *testing.T) {
	const cols, block = 40, 32
	for _, rows := range []int{8, 33} {
		for _, k := range []int{64, 100, 300} {
			for _, withZP := range []bool{false, true} {
				blocks := (k + block - 1) / block
				zbytes := (blocks + 1) / 2
				n := &node{attrs: map[string]*attrProto{"K": {I: int64(k)}, "N": {I: cols}, "block_size": {I: block}}}
				a, w, s := benchTensor(rows, k), NewInt(cols, blocks, block/2), benchTensor(cols, blocks)
				packed := make([]byte, len(w.I))
				for i := range w.I {
					w.I[i] = int64(i * 37 % 256)
					packed[i] = byte(w.I[i])
				}
				bias := benchTensor(cols)
				var z *Tensor
				if withZP {
					z = NewInt(cols, zbytes)
					for i := range z.I {
						z.I[i] = int64((i + 3) * 53 % 256)
					}
				}
				n.aux = packed
				before := nbitsGEMMCalls.Load()
				y, err := matmulNBits(n, []*Tensor{a, w, s, z, nil, bias})
				if err != nil {
					t.Fatal(err)
				}
				if nbitsGEMMCalls.Load() == before {
					t.Fatalf("rows=%d: GEMM path not taken", rows)
				}
				for i, v := range y[0].F {
					j := i % cols
					want := bias.F[j]
					for l := 0; l < k; l++ {
						b := l / block
						zv := int64(8)
						if z != nil {
							zv = nibble(z.I[j*zbytes:], b)
						}
						want += a.F[i/cols*k+l] * float32(nibble(w.I, j*blocks*block+l)-zv) * s.F[j*blocks+b]
					}
					if d := float64(v - want); d > 1e-4*(1+abs64(float64(want))) || -d > 1e-4*(1+abs64(float64(want))) {
						t.Fatalf("rows=%d k=%d zp=%v %d: got %g want %g", rows, k, withZP, i, v, want)
					}
				}
			}
		}
	}
}

func abs64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

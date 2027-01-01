package goonnx

import (
	"math"
	"math/rand"
	"testing"
)

// Exercise the packed path at every MatMulNBits shape in the chat export.
// The oracle expands each nibble independently and accumulates in float64.
func TestSmolPackedINT4(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const block = 32
	for _, shape := range [][2]int{{576, 576}, {576, 192}, {576, 1536}, {1536, 576}} {
		k, cols := shape[0], shape[1]
		blocks := k / block
		x := NewFloat(2, k)
		scales := NewFloat(cols, blocks)
		zp := NewInt(cols, blocks/2)
		weights := make([]byte, cols*k/2)
		rng.Read(weights)
		for i := range x.F {
			x.F[i] = 2*rng.Float32() - 1
		}
		for i := range scales.F {
			scales.F[i] = rng.Float32() / 32
		}
		for i := range zp.I {
			zp.I[i] = int64(rng.Intn(256))
		}
		n := &node{attrs: map[string]*attrProto{"K": {I: int64(k)}, "N": {I: int64(cols)}, "block_size": {I: block}}, aux: weights}
		for _, z := range []*Tensor{nil, zp} {
			out, err := matmulNBits(n, []*Tensor{x, NewInt(0), scales, z})
			if err != nil {
				t.Fatal(err)
			}
			if len(out[0].F) != 2*cols {
				t.Fatal("unexpected output length")
			}
			var worst float64
			for i, v := range out[0].F {
				row, col := i/cols, i%cols
				var want float64
				for j := 0; j < k; j++ {
					b := col*blocks + j/block
					zero := 8
					if z != nil {
						zero = int(z.I[b/2]>>(4*(b%2))) & 15
					}
					q := int(weights[(col*k+j)/2]>>(4*(j%2))) & 15
					want += float64(x.F[row*k+j]) * float64(q-zero) * float64(scales.F[b])
				}
				diff := math.Abs(float64(v) - want)
				if !(diff <= 1e-4) {
					t.Fatalf("shape %v explicit zero=%t output %d got %g want %g", shape, z != nil, i, v, want)
				}
				worst = max(worst, diff)
			}
			t.Logf("K=%d N=%d explicit zero=%t max absolute error %.8g", k, cols, z != nil, worst)
		}
	}
}

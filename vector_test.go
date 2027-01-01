package goonnx

import (
	"math"
	"testing"
)

func TestVectorTails(t *testing.T) {
	for _, n := range []int{0, 7, 8, 17, 255, 256, 265, 513} {
		x := benchTensor(n).F
		if n > 1 {
			x[0] = float32(math.NaN())
			x[1] = math.Float32frombits(1 << 31)
		}
		dst := make([]float32, n)
		reluSlice(dst, x)
		scaleSlice(dst, 3)
		for i, v := range x {
			if math.Float32bits(dst[i]) != math.Float32bits(relu(v)*3) {
				t.Fatalf("size %d index %d", n, i)
			}
		}
	}
}

func TestNormVector(t *testing.T) {
	x, s, b := benchTensor(3, 37), benchTensor(37), benchTensor(37)
	got, err := opLayerNorm(&node{}, []*Tensor{x, s, b})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		row := x.F[i*37:][:37]
		var mean, v float64
		for _, a := range row {
			mean += float64(a) / 37
		}
		for _, a := range row {
			z := float64(a) - mean
			v += z * z / 37
		}
		for j, a := range row {
			want := float32((float64(a)-mean)/math.Sqrt(v+1e-5))*s.F[j] + b.F[j]
			if math.Abs(float64(got[0].F[i*37+j]-want)) > 1e-6 {
				t.Fatal(i, j)
			}
		}
	}
}

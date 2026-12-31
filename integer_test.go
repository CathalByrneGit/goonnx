package goonnx

import "testing"

func TestByteDot(t *testing.T) {
	for _, k := range []int{0, 1, 16, 63, 64, 65, 257, 1024} {
		a, b := make([]byte, k), make([]int8, k)
		var want int32
		for i := range a {
			a[i] = byte(i * 37)
			b[i] = int8(i*3 - 125)
			want += int32(a[i]) * int32(b[i])
		}
		if got := byteDot(a, b); got != want {
			t.Fatalf("%d: %d want %d", k, got, want)
		}
	}
}
func TestIntegerMatMul(t *testing.T) {
	x, w := NewInt(3, 257), NewInt(257, 4)
	for i := range x.I {
		x.I[i] = int64(i%256 - 128)
	}
	for i := range w.I {
		w.I[i] = int64(i * 5 % 256)
	}
	z := FromInts([]int64{0, 12, 128, 255}, 4)
	n := &node{opType: "MatMulInteger"}
	y, err := integerOp(n, []*Tensor{x, w, FromInts([]int64{-13}), z})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range y[0].I {
		var want int64
		for l := 0; l < 257; l++ {
			want += (x.I[i/4*257+l] + 13) * (w.I[l*4+i%4] - z.I[i%4])
		}
		if v != want {
			t.Fatalf("%d: %d want %d", i, v, want)
		}
	}
}
func TestQLinearConv(t *testing.T) {
	n := &node{opType: "QLinearConv", outputType: dtInt8, attrs: map[string]*attrProto{"group": {I: 2}, "pads": {Ints: []int64{1, 1}}}}
	x := FromInts([]int64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	w := FromInts([]int64{1, 1, 1, -1, 0, 1}, 2, 1, 3)
	f := func(v float32) *Tensor { return FromFloats([]float32{v}) }
	z := func(v int64) *Tensor { return FromInts([]int64{v}) }
	y, err := integerOp(n, []*Tensor{x, f(1), z(1), w, FromFloats([]float32{.5, 1}, 2), FromInts([]int64{0, 0}, 2), f(1), z(-1), FromInts([]int64{0, 1}, 2)})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range []int64{-1, 1, 1, 4, 2, -4} {
		if y[0].I[i] != v {
			t.Fatal(y[0].I)
		}
	}
}

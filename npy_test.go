package goonnx

import (
	"bytes"
	"strings"
	"testing"
)

func TestNpyRoundTrip(t *testing.T) {
	b := NewInt(2, 2)
	b.DType = Bool
	copy(b.I, []int64{1, 0, 0, 1})
	for _, in := range []*Tensor{
		FromFloats([]float32{1.5, -2, 3.25, 0, 7, 8}, 2, 3),
		FromInts([]int64{-1, 0, 1 << 40}, 3),
		b,
		FromFloats([]float32{42}),
	} {
		var buf bytes.Buffer
		if err := EncodeNpy(&buf, in); err != nil {
			t.Fatal(err)
		}
		out, err := DecodeNpy(&buf)
		if err != nil {
			t.Fatalf("%v %v: %v", in.DType, in.Shape, err)
		}
		if out.DType != in.DType || len(out.Shape) != len(in.Shape) {
			t.Fatalf("got %v %v, want %v %v", out.DType, out.Shape, in.DType, in.Shape)
		}
		for i := range in.Shape {
			if out.Shape[i] != in.Shape[i] {
				t.Fatalf("shape %v, want %v", out.Shape, in.Shape)
			}
		}
		for i := range in.F {
			if out.F[i] != in.F[i] {
				t.Fatalf("floats %v, want %v", out.F, in.F)
			}
		}
		for i := range in.I {
			if out.I[i] != in.I[i] {
				t.Fatalf("ints %v, want %v", out.I, in.I)
			}
		}
	}
}

func TestNpyCutOff(t *testing.T) {
	var buf bytes.Buffer
	if err := EncodeNpy(&buf, FromFloats([]float32{1, 2, 3, 4}, 4)); err != nil {
		t.Fatal(err)
	}
	full := buf.Bytes()
	for _, n := range []int{0, 5, 20, len(full) - 1} {
		_, err := DecodeNpy(bytes.NewReader(full[:n]))
		if err == nil {
			t.Fatalf("a file cut to %d of %d bytes was accepted", n, len(full))
		}
		if !strings.HasPrefix(err.Error(), "npy:") {
			t.Fatalf("cut to %d bytes: unclear error %q", n, err)
		}
	}
	// A header that claims a huge shape must not allocate it.
	h := "{'descr': '<f4', 'fortran_order': False, 'shape': (100000, 100000, 100000), }"
	var big bytes.Buffer
	big.WriteString("\x93NUMPY\x01\x00")
	big.Write([]byte{byte(len(h)), 0})
	big.WriteString(h)
	if _, err := DecodeNpy(&big); err == nil {
		t.Fatal("a huge declared shape was accepted")
	}
}

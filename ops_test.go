package goonnx

import (
	"math"
	"path/filepath"
	"strings"
	"testing"
)

// TestOps compares single-operator models in testdata/ops (X → Y) against
// onnxruntime outputs.
func TestOps(t *testing.T) {
	models, _ := filepath.Glob("testdata/ops/*.onnx")
	if len(models) == 0 {
		t.Fatal("no testdata")
	}
	for _, mp := range models {
		name := strings.TrimSuffix(filepath.Base(mp), ".onnx")
		t.Run(name, func(t *testing.T) {
			m, err := LoadFile(mp)
			if err != nil {
				t.Fatal(err)
			}
			x, err := ReadNpy("testdata/ops/" + name + "_X.npy")
			if err != nil {
				t.Fatal(err)
			}
			want, err := ReadNpy("testdata/ops/" + name + "_Y.npy")
			if err != nil {
				t.Fatal(err)
			}
			out, err := m.Run(map[string]*Tensor{"X": x})
			if err != nil {
				t.Fatal(err)
			}
			got := out["Y"]
			if got == nil || !equalShape(got.Shape, want.Shape) {
				t.Fatalf("shape %v, want %v", got, want.Shape)
			}
			for i := range want.F {
				if math.Abs(float64(got.F[i]-want.F[i])) > 1e-6 {
					t.Fatalf("index %d: %g, want %g", i, got.F[i], want.F[i])
				}
			}
		})
	}
}

// TestClipInt checks that integer Clip keeps its type (Pleias-OCR's
// recognisers clip their int64 length output).
func TestClipInt(t *testing.T) {
	out, err := registry["Clip"](&node{opset: 17}, []*Tensor{FromInts([]int64{-9, 2, 30}, 3), FromInts([]int64{0}), FromInts([]int64{10})})
	if err != nil {
		t.Fatal(err)
	}
	if got := out[0]; got.DType != Int64 || got.I[0] != 0 || got.I[1] != 2 || got.I[2] != 10 {
		t.Fatalf("got %v", got)
	}
}

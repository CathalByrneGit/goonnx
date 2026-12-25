package goonnx

import (
	"cmp"
	"math"
	"path/filepath"
	"slices"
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
				if math.Abs(float64(got.F[i]-want.F[i])) > 1e-5 {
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

// TopK returns the first k of a stable sort: ties keep index order.
func TestTopKMatchesStableSort(t *testing.T) {
	const rows, size = 7, 500
	x := make([]float32, rows*size)
	seed := uint32(1)
	for i := range x {
		seed = seed*1664525 + 1013904223
		x[i] = float32(seed>>24) / 8 // many ties
	}
	for _, k := range []int{1, 5, 64, 200, size} {
		for _, largest := range []int64{0, 1} {
			n := &node{attrs: map[string]*attrProto{"largest": {I: largest}}}
			out, err := opTopK(n, []*Tensor{FromFloats(x, rows, size), FromInts([]int64{int64(k)}, 1)})
			if err != nil {
				t.Fatal(err)
			}
			for r := range rows {
				order := make([]int, size)
				for i := range order {
					order[i] = i
				}
				row := x[r*size : (r+1)*size]
				slices.SortStableFunc(order, func(a, b int) int {
					c := cmp.Compare(row[a], row[b])
					if largest != 0 {
						return -c
					}
					return c
				})
				for i := range k {
					if got := out[1].I[r*k+i]; got != int64(order[i]) || out[0].F[r*k+i] != row[order[i]] {
						t.Fatalf("k %d largest %d row %d place %d: index %d, want %d", k, largest, r, i, got, order[i])
					}
				}
			}
		}
	}
}

func BenchmarkTopK(b *testing.B) {
	x := make([]float32, 40*8000)
	for i := range x {
		x[i] = float32((i*2654435761)%100003) / 7
	}
	n := &node{attrs: map[string]*attrProto{}}
	in := []*Tensor{FromFloats(x, 40, 8000), FromInts([]int64{8}, 1)}
	for b.Loop() {
		if _, err := opTopK(n, in); err != nil {
			b.Fatal(err)
		}
	}
}

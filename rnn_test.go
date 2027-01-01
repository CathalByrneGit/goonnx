package goonnx

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestRNN compares LSTM, GRU and RNN against onnxruntime outputs stored in
// testdata/rnn (bidirectional, reverse, peepholes, sequence lengths, initial
// states, linear_before_reset, activations, batch-major layout).
func TestRNN(t *testing.T) {
	models, _ := filepath.Glob("testdata/rnn/*.onnx")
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
			x, err := ReadNpy("testdata/rnn/" + name + "_X.npy")
			if err != nil {
				t.Fatal(err)
			}
			out, err := m.Run(map[string]*Tensor{"X": x})
			if err != nil {
				t.Fatal(err)
			}
			for _, o := range []string{"Y", "Y_h", "Y_c"} {
				p := "testdata/rnn/" + name + "_" + o + ".npy"
				if _, err := os.Stat(p); err != nil {
					continue
				}
				want, _ := ReadNpy(p)
				got := out[o]
				if got == nil || !equalShape(got.Shape, want.Shape) {
					t.Fatalf("%s: shape %v, want %v", o, got, want.Shape)
				}
				var maxd float64
				for i := range want.F {
					maxd = math.Max(maxd, math.Abs(float64(got.F[i]-want.F[i])))
				}
				if maxd > 1e-5 {
					t.Errorf("%s: max diff %g", o, maxd)
				}
			}
		})
	}
}

func TestRecurrentLayout(t *testing.T) {
	for _, n := range []int{31, 128} {
		const k = 129
		raw := benchTensor(n, k)
		w := recurrentLayout(raw.F, n, k)
		for _, m := range []int{1, 5, 8} {
			a := benchTensor(m, k)
			want := make([]float32, m*n)
			gemmScalar(m, n, k, a.F, transpose2D(raw.F, n, k), want, false)
			for _, par := range []bool{false, true} {
				got := make([]float32, m*n)
				w.multiply(m, n, k, a.F, got, par)
				checkKernel(t, got, want)
			}
		}
	}
}

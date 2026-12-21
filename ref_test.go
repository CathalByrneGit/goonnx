package goonnx

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestReference compares outputs against onnxruntime references when
// OCRKIT_REF_DIR (containing <name>_in.npy / <name>_out.npy) and
// OCRKIT_MODEL_<NAME> are provided.
func TestReference(t *testing.T) {
	dir := os.Getenv("OCRKIT_REF_DIR")
	if dir == "" {
		t.Skip("OCRKIT_REF_DIR not set")
	}
	for _, name := range []string{"det", "rec"} {
		mp := os.Getenv("OCRKIT_MODEL_" + name)
		if mp == "" {
			continue
		}
		for _, opt := range []Options{{DisableOptimizations: true}, {}} {
			m, err := LoadFile(mp, opt)
			if err != nil {
				t.Fatal(err)
			}
			x, err := ReadNpy(filepath.Join(dir, name+"_in.npy"))
			if err != nil {
				t.Fatal(err)
			}
			want, _ := ReadNpy(filepath.Join(dir, name+"_out.npy"))
			start := time.Now()
			out, err := m.Run(map[string]*Tensor{m.Inputs[0].Name: x})
			if err != nil {
				t.Fatal(err)
			}
			got := out[m.Outputs[0].Name]
			var maxd float64
			for i := range want.F {
				maxd = math.Max(maxd, math.Abs(float64(got.F[i]-want.F[i])))
			}
			t.Logf("%s opt=%v nodes=%d shape=%v maxdiff=%g time=%v", name, !opt.DisableOptimizations, m.NodeCount(), got.Shape, maxd, time.Since(start))
			if !equalShape(got.Shape, want.Shape) || maxd > 1e-3 {
				t.Errorf("%s mismatch: shape %v vs %v maxdiff %g", name, got.Shape, want.Shape, maxd)
			}
		}
	}
}

func TestGemm(t *testing.T) {
	for _, sz := range [][3]int{{1, 1, 1}, {4, 16, 3}, {5, 17, 9}, {37, 100, 61}, {64, 3000, 128}, {3, 40, 7}, {601, 1101, 37}, {515, 1040, 300}} {
		M, N, K := sz[0], sz[1], sz[2]
		A, B := make([]float32, M*K), make([]float32, K*N)
		for i := range A {
			A[i] = float32(i%7) - 3
		}
		for i := range B {
			B[i] = float32(i%5)*0.5 - 1
		}
		C := make([]float32, M*N)
		sgemm(M, N, K, A, B, C, false)
		for i := 0; i < M; i++ {
			for j := 0; j < N; j++ {
				var s float32
				for k := 0; k < K; k++ {
					s += A[i*K+k] * B[k*N+j]
				}
				if math.Abs(float64(s-C[i*N+j])) > 1e-3 {
					t.Fatalf("%v: C[%d,%d]=%v want %v", sz, i, j, C[i*N+j], s)
				}
			}
		}
	}
}

func BenchmarkGemm(b *testing.B) {
	M, N, K := 128, 4096, 288
	A, B, C := make([]float32, M*K), make([]float32, K*N), make([]float32, M*N)
	b.SetBytes(int64(2 * M * N * K))
	for i := 0; i < b.N; i++ {
		sgemm(M, N, K, A, B, C, false)
	}
}

package goonnx

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestSmolReplay measures natural drift and isolated sublayer error. The
// second run restores ORT outputs after each residual and the final RMSNorm.
// The third also restores selected internal attention and MLP outputs.
// It never changes model weights or the normal execution path.
func TestSmolReplay(t *testing.T) {
	root := os.Getenv("GOONNX_SMOL_REPLAY")
	if root == "" {
		t.Skip("set GOONNX_SMOL_REPLAY after running tools/trace_smol.py")
	}
	path := func(name string) string { return filepath.Join(root, name) }
	m, err := LoadFile(path("full.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path("deep_names.txt"))
	if err != nil {
		t.Fatal(err)
	}
	names := strings.Fields(string(data))
	if len(names) != 101 {
		t.Fatal("expected 101 checkpoints")
	}
	read := func(name string) *Tensor {
		x, e := ReadNpy(path(name + ".npy"))
		if e != nil {
			t.Fatal(e)
		}
		return x
	}
	tokens, logits := read("tokens4").I, read("logits4").F
	type stats struct {
		count, bad int
		peak       float64
	}
	var totals [3][102]stats
	for step := range 8 {
		length := step + 4
		pos := make([]int64, length)
		for i := range pos {
			pos[i] = int64(i)
		}
		inputs := map[string]*Tensor{"ids": FromInts(tokens[:length], 1, length), "pos": FromInts(pos, 1, length)}
		refs := read(fmt.Sprint("deep", length)).F
		for mode := range totals {
			index, offset := 0, 0
			compare := func(y, ref []float32, matrices []*Tensor) {
				if len(y) != len(ref) {
					t.Fatal("length mismatch")
				}
				s := &totals[mode][index]
				for j, v := range y {
					d := math.Abs(float64(v) - float64(ref[j]))
					if math.IsNaN(d) || math.IsInf(d, 0) {
						t.Fatal("nonfinite difference")
					}
					s.count++
					s.peak = math.Max(s.peak, d)
					if d > 1e-5+1e-4*math.Abs(float64(ref[j])) {
						s.bad++
						if matrices != nil && mode == 2 {
							a, b := matrices[0], matrices[1]
							k, n := b.Shape[0], b.Shape[1]
							var dot float64
							for h := range k {
								dot += float64(a.F[j/n*k+h]) * float64(b.F[h*n+j%n])
							}
							t.Logf("dot,%s,%d,%d,%d,%.12g,%.12g,%.12g", names[index], length, j/n, j%n, v, ref[j], dot)
						}
					}
				}
				index++
			}
			out, e := m.execute(inputs, nil, func(i int, ins, outs []*Tensor) {
				if index >= len(names) || m.nodes[i].outputs[0] != names[index] {
					return
				}
				size := len(outs[0].F)
				residual := m.nodes[i].opType == "Add" || index == len(names)-1
				ref := refs[offset : offset+size]
				var matrices []*Tensor
				if m.nodes[i].opType == "MatMul" && len(ins[1].Shape) == 2 {
					matrices = ins
				}
				compare(outs[0].F, ref, matrices)
				if mode == 2 || (mode == 1 && residual) {
					copy(outs[0].F, ref)
				}
				offset += size
			}, false)
			if e != nil {
				t.Fatal(e)
			}
			if index != len(names) || offset != len(refs) {
				t.Fatalf("matched %d checkpoints", index)
			}
			compare(out["logits"].F, logits[step*49152:][:49152], nil)
		}
	}
	for i, name := range append(names, "logits") {
		a, b, c := totals[0][i], totals[1][i], totals[2][i]
		t.Logf("trace,%d,%s,%d,%d,%.9g,%d,%.9g,%d,%.9g", i, name, a.count, a.bad, a.peak, b.bad, b.peak, c.bad, c.peak)
	}
}

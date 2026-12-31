package goonnx

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestSmolTrace compares the newest token after each operation without
// changing the graph or retaining buffers that the executor may recycle.
func TestSmolTrace(t *testing.T) {
	root := os.Getenv("GOONNX_SMOL")
	if root == "" {
		t.Skip("set GOONNX_SMOL to the check_smol.py fixture directory")
	}
	m, err := LoadFile(filepath.Join(root, "cached.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	tokens, err := ReadNpy(filepath.Join(root, "tokens4.npy"))
	if err != nil {
		t.Fatal(err)
	}
	pos := []int64{0, 1, 2, 3, 4}
	run := func(start, end int, cache map[string]*Tensor, observe func(int, []*Tensor, []*Tensor)) map[string]*Tensor {
		inputs := map[string]*Tensor{"ids": FromInts(tokens.I[start:end], 1, end-start), "pos": FromInts(pos[start:end], 1, end-start)}
		for i := range 60 {
			p := cache[fmt.Sprint("present", i)]
			if cache == nil {
				p = NewFloat(1, 3, 0, 64)
			}
			inputs[fmt.Sprint("past", i)] = p
		}
		out, e := m.execute(inputs, nil, observe, false)
		if e != nil {
			t.Fatal(e)
		}
		return out
	}
	rows := map[int][]float32{}
	run(0, 5, nil, func(i int, _, outs []*Tensor) {
		x := outs[0]
		if x.DType == Float32 && len(x.Shape) >= 3 && x.Shape[0] == 1 && x.Shape[1] == 5 {
			rows[i] = slices.Clone(x.F[4*len(x.F)/5:])
		}
	})
	if len(rows) == 0 {
		t.Fatal("no traced outputs")
	}
	cache := run(0, 4, nil, nil)
	run(4, 5, cache, func(i int, ins, outs []*Tensor) {
		if row, ok := rows[i]; ok && !slices.Equal(row, outs[0].F) {
			n := m.nodes[i]
			t.Fatalf("first difference at node %d %s %s, input %v, output %v", i, n.opType, n.outputs[0], ins[0].Shape, outs[0].Shape)
		}
	})
}

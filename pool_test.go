package goonnx

import (
	"sync"
	"testing"
)

func TestSizeClass(t *testing.T) {
	for n := 1; n < 1<<20; n += 1 + n/7 {
		c, size := sizeClass(n)
		if size < n || size > n/2*3+2 {
			t.Fatalf("sizeClass(%d) = %d, holds %d", n, c, size)
		}
		if c2, s2 := sizeClass(size); c2 != c || s2 != size {
			t.Fatalf("class of a class size %d is (%d, %d), want (%d, %d)", size, c2, s2, c, size)
		}
	}
}

// poolModel exercises buffer release. With X of 2048 elements (pooled):
//
//	x = Identity(X)   shares the caller's buffer
//	a = -x            x dies here: the caller's, must not be recycled
//	r = Reshape(a)    shares a's buffer
//	b = -a            a dies here, but r still holds its buffer
//	c = -b            a fresh buffer: must not be a's
//	k = Identity(K)   shares the constant's buffer
//	d = k + c         k dies here: the constant's, must not be recycled
//	e = -d            a fresh buffer: must not be K's
//	Y = e + r         = (X-K) + -X = -K, so a corrupted r shows in Y
func poolModel() *Model {
	k := NewFloat(32, 64)
	for i := range k.F {
		k.F[i] = float32(i%11) - 5
	}
	shape := FromInts([]int64{32, 64}, 2)
	neg := func(in, out string) *node {
		return &node{name: out, opType: "Neg", inputs: []string{in}, outputs: []string{out}, fn: registry["Neg"]}
	}
	return &Model{
		Inputs:   []IOInfo{{Name: "X"}},
		Outputs:  []IOInfo{{Name: "Y"}},
		consts:   map[string]*Tensor{"K": k, "S": shape},
		outNames: map[string]bool{"Y": true},
		nodes: []*node{
			{name: "x", opType: "Identity", inputs: []string{"X"}, outputs: []string{"x"}, fn: registry["Identity"]},
			neg("x", "a"),
			{name: "r", opType: "Reshape", inputs: []string{"a", "S"}, outputs: []string{"r"}, opset: 13, fn: registry["Reshape"]},
			neg("a", "b"),
			neg("b", "c"),
			{name: "k", opType: "Identity", inputs: []string{"K"}, outputs: []string{"k"}, fn: registry["Identity"]},
			{name: "d", opType: "Add", inputs: []string{"k", "c"}, outputs: []string{"d"}, fn: registry["Add"]},
			neg("d", "e"),
			{name: "Y", opType: "Add", inputs: []string{"e", "r"}, outputs: []string{"Y"}, fn: registry["Add"]},
		},
	}
}

func poolInput(seed int) *Tensor {
	x := NewFloat(32, 64)
	for i := range x.F {
		x.F[i] = float32((i*7+seed)%13) - 6
	}
	return x
}

// checkPoolRun runs m on poolInput(seed) and checks Y, X and K.
func checkPoolRun(m *Model, seed int) string {
	x := poolInput(seed)
	out, err := m.Run(map[string]*Tensor{"X": x})
	if err != nil {
		return err.Error()
	}
	ref := poolInput(seed)
	k := m.consts["K"]
	y := out["Y"]
	for i := range ref.F {
		// a=-x r=-x b=x c=-x d=K-x e=x-K Y=x-K-x=-K
		if want := -(float32(i%11) - 5); y.F[i] != want || k.F[i] != -want {
			return "Y or K wrong"
		}
		if x.F[i] != ref.F[i] {
			return "input X was overwritten"
		}
	}
	return ""
}

func TestPoolRelease(t *testing.T) {
	m := poolModel()
	m.computeLastUse()
	for run := 0; run < 5; run++ {
		if msg := checkPoolRun(m, run); msg != "" {
			t.Fatalf("run %d: %s", run, msg)
		}
	}
}

func TestPoolConcurrentRuns(t *testing.T) {
	m := poolModel()
	m.computeLastUse()
	var wg sync.WaitGroup
	errs := make(chan string, 8)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for run := 0; run < 20; run++ {
				if msg := checkPoolRun(m, g*31+run); msg != "" {
					errs <- msg
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
}

func TestSetBufferPoolLimit(t *testing.T) {
	old := SetBufferPoolLimit(0) // empty it: other tests leave buffers
	defer SetBufferPoolLimit(old)
	SetBufferPoolLimit(1 << 20)
	for i := 0; i < 8; i++ {
		putFloats(make([]float32, 1<<16)) // 256 KB each, a class size
	}
	if poolBytes != 1<<20 {
		t.Fatalf("pool holds %d bytes under a 1 MB limit, want 1 MB", poolBytes)
	}
	SetBufferPoolLimit(300 << 10)
	if poolBytes != 256<<10 {
		t.Fatalf("pool holds %d bytes after lowering the limit to 300 KB, want 256 KB", poolBytes)
	}
	SetBufferPoolLimit(0)
	if poolBytes != 0 {
		t.Fatalf("pool holds %d bytes when off", poolBytes)
	}
	if b := getFloats(1 << 16); len(b) != 1<<16 {
		t.Fatalf("getFloats with the pool off: len %d", len(b))
	}
}

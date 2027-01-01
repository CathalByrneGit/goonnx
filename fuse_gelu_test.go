//go:build geluexperiment

package goonnx

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

func expandedGeluModel() *Model {
	m := &Model{
		Inputs: []IOInfo{{Name: "x"}}, Outputs: []IOInfo{{Name: "y"}},
		consts:   map[string]*Tensor{"sqrt2": FromFloats([]float32{math.Sqrt2}), "one": FromFloats([]float32{1}), "half": FromFloats([]float32{0.5})},
		outNames: map[string]bool{"y": true},
	}
	add := func(op, out string, in ...string) {
		m.nodes = append(m.nodes, &node{opType: op, inputs: in, outputs: []string{out}, fn: registry[op]})
	}
	add("Div", "d", "x", "sqrt2")
	add("Erf", "e", "d")
	add("Add", "a", "e", "one")
	add("Mul", "m", "x", "a")
	add("Mul", "y", "m", "half")
	return m
}

func TestExpandedGeluParity(t *testing.T) {
	plain, fused := expandedGeluModel(), expandedGeluModel()
	fused.fuse()
	if fused.OpHistogram()["FusedErfGelu"] != 1 || fused.NodeCount() != 1 {
		t.Fatal(fused.OpHistogram())
	}
	plain.computeLastUse()
	fused.computeLastUse()
	rng := rand.New(rand.NewSource(42))
	for _, shape := range [][]int{nil, {1, 64, 1536}, {2, 0, 3}} {
		x := NewFloat(shape...)
		for i := range x.F {
			x.F[i] = float32(rng.NormFloat64() * 4)
		}
		copy(x.F, []float32{math.Float32frombits(1 << 31), 0, math.SmallestNonzeroFloat32, math.MaxFloat32, -math.MaxFloat32, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())})
		feeds := map[string]*Tensor{"x": x}
		want, err := plain.Run(feeds)
		if err != nil {
			t.Fatal(err)
		}
		got, err := fused.Run(feeds)
		if err != nil {
			t.Fatal(err)
		}
		a, b := got["y"], want["y"]
		if !equalShape(a.Shape, b.Shape) || len(a.F) != len(b.F) {
			t.Fatal(a.Shape, b.Shape)
		}
		for i, v := range a.F {
			if math.Float32bits(v) != math.Float32bits(b.F[i]) && !(math.IsNaN(float64(v)) && math.IsNaN(float64(b.F[i]))) {
				t.Fatalf("index %d: %g != %g", i, v, b.F[i])
			}
		}
	}
}

func TestExpandedGeluGuards(t *testing.T) {
	for name, change := range map[string]func(*Model){
		"observable":        func(m *Model) { m.outNames["e"] = true },
		"shared":            func(m *Model) { m.nodes = append(m.nodes, &node{inputs: []string{"m"}}) },
		"different input":   func(m *Model) { m.nodes[3].inputs[0] = "other" },
		"non-scalar":        func(m *Model) { m.consts["one"].Shape = []int{1} },
		"different divisor": func(m *Model) { m.consts["sqrt2"].F[0] = 1.4 },
		"domain":            func(m *Model) { m.nodes[1].domain = "custom" },
		"missing operand":   func(m *Model) { m.nodes[0].inputs = []string{"x"} },
	} {
		t.Run(name, func(t *testing.T) {
			m := expandedGeluModel()
			change(m)
			n := m.NodeCount()
			m.fuseErfGelu()
			if m.NodeCount() != n {
				t.Fatal("unexpected fusion")
			}
		})
	}
}

func TestGeluErfRounding(t *testing.T) {
	check := func(x float32) {
		got, want := geluErf(x), float32(math.Erf(float64(x)))
		if math.Float32bits(got) != math.Float32bits(want) && !(math.IsNaN(float64(got)) && math.IsNaN(float64(want))) {
			t.Fatalf("erf(%g): %g want %g", x, got, want)
		}
	}
	// Check the adjacent floats on each side of every table boundary.
	for i := -512; i <= 512; i++ {
		x := float32(i) / 128
		check(x)
		check(math.Nextafter32(x, float32(math.Inf(-1))))
		check(math.Nextafter32(x, float32(math.Inf(1))))
	}
	rng := rand.New(rand.NewSource(47))
	for range 500000 {
		check(math.Float32frombits(rng.Uint32()))
		check(8*rng.Float32() - 4)
	}
}

func BenchmarkExpandedGelu(b *testing.B) {
	for _, mode := range []string{"expanded", "fused"} {
		b.Run(mode, func(b *testing.B) {
			m := expandedGeluModel()
			if mode == "fused" {
				m.fuse()
			}
			m.computeLastUse()
			x := NewFloat(1, 64, 1536)
			rng := rand.New(rand.NewSource(42))
			for i := range x.F {
				x.F[i] = float32(rng.NormFloat64())
			}
			feeds := map[string]*Tensor{"x": x}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := m.Run(feeds); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TestGeluErfSweep checks every FP32 argument in the polynomial's active
// range, including both signs. Below 2^-20 the spacing of FP32 values near
// erf(x) is smaller than the guard interval, forcing the library fallback.
func TestGeluErfSweep(t *testing.T) {
	if os.Getenv("GOONNX_ERF_SWEEP") != "1" {
		t.Skip("set GOONNX_ERF_SWEEP=1 for the exhaustive rounding check")
	}
	for bits := math.Float32bits(0x1p-20); bits < math.Float32bits(4); bits++ {
		for _, sign := range [...]uint32{0, 1 << 31} {
			x := math.Float32frombits(bits | sign)
			if got, want := geluErf(x), float32(math.Erf(float64(x))); math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("erf(%g): %g want %g", x, got, want)
			}
		}
	}
}

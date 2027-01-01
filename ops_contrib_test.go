package goonnx

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestContrib runs each fixture in testdata/contrib against the outputs
// ONNX Runtime produced (see tools/contrib_fixtures.py).
func TestContrib(t *testing.T) {
	models, _ := filepath.Glob("testdata/contrib/*.onnx")
	ran := 0
	for _, mp := range models {
		name := strings.TrimSuffix(filepath.Base(mp), ".onnx")
		if _, err := os.Stat(fmt.Sprintf("testdata/contrib/%s_out0.npy", name)); err != nil {
			continue
		}
		ran++
		t.Run(name, func(t *testing.T) {
			info, err := InspectFile(mp)
			if err != nil {
				t.Fatal(err)
			}
			m, err := LoadFile(mp)
			if err != nil {
				t.Fatal(err)
			}
			feeds := map[string]*Tensor{}
			for i, in := range info.Inputs {
				x, err := ReadNpy(fmt.Sprintf("testdata/contrib/%s_in%d.npy", name, i))
				if err != nil {
					t.Fatal(err)
				}
				feeds[in.Name] = x
			}
			got, err := m.Run(feeds)
			if err != nil {
				t.Fatal(err)
			}
			for j, o := range info.Outputs {
				want, err := ReadNpy(fmt.Sprintf("testdata/contrib/%s_out%d.npy", name, j))
				if err != nil {
					t.Fatal(err)
				}
				g := got[o.Name]
				if g == nil || !equalShape(g.Shape, want.Shape) {
					t.Fatalf("%s: got %v, want shape %v", o.Name, g, want.Shape)
				}
				for i, w := range want.F {
					if d := math.Abs(float64(g.F[i] - w)); d > 1e-5+1e-4*math.Abs(float64(w)) {
						t.Fatalf("%s[%d] = %g, want %g", o.Name, i, g.F[i], w)
					}
				}
			}
		})
	}
	if ran == 0 {
		t.Fatal("no contrib fixtures")
	}
}

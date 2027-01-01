package goonnx

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestPhase8Screen measures library tuning at a fixed worker budget. The
// runner prepares independent calibration and validation inputs per graph.
func TestPhase8Screen(t *testing.T) {
	dir := os.Getenv("GOONNX_PHASE8")
	if dir == "" {
		t.Skip("use tools/phase8.py")
	}
	m, err := LoadFile(filepath.Join(dir, "model.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	feeds := func(seed int) map[string]*Tensor {
		x := map[string]*Tensor{}
		for j, in := range m.Inputs {
			a, err := ReadNpy(filepath.Join(dir, fmt.Sprintf("%d-%d.npy", seed, j)))
			if err != nil {
				t.Fatal(err)
			}
			x[in.Name] = a
		}
		return x
	}
	train := feeds(42)
	if _, err := m.Run(train); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	plan, err := m.Tune(train, 5)
	if err != nil {
		t.Fatal(err)
	}
	tuned, err := m.WithTuning(plan, train)
	if err != nil {
		t.Fatal(err)
	}
	calibration := time.Since(start)
	type pair struct {
		Seed               int
		DefaultNS, TunedNS int64
	}
	var pairs []pair
	for _, seed := range []int{50, 51} {
		x := feeds(seed)
		want, err := m.Run(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := -1; i < 10; i++ {
			p := pair{Seed: seed}
			for j := 0; j < 2; j++ {
				model, duration := m, &p.DefaultNS
				if (i+j)%2 != 0 {
					model, duration = tuned, &p.TunedNS
				}
				start := time.Now()
				got, err := model.Run(x)
				*duration = time.Since(start).Nanoseconds()
				if err != nil {
					t.Fatal(err)
				}
				for name, v := range want {
					if !equivalent(v, got[name]) {
						t.Fatalf("seed %d output %s mismatch", seed, name)
					}
				}
			}
			if i >= 0 {
				pairs = append(pairs, p)
			}
		}
	}
	data, err := json.Marshal(struct {
		CalibrationNS int64
		Plan          Tuning
		Pairs         []pair
	}{calibration.Nanoseconds(), plan, pairs})
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, "result.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
}

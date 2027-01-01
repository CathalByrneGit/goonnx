package goonnx

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
)

// TestPhase8Policies compares the recorded plan with untimed geometry rules.
// The separate load run uses only the default model at two worker budgets.
func TestPhase8Policies(t *testing.T) {
	dir := os.Getenv("GOONNX_POLICY")
	if dir == "" {
		t.Skip("set GOONNX_POLICY to the ResNet study directory")
	}
	defer maxThreads.Store(maxThreads.Load())
	m, err := LoadFile(filepath.Join(dir, "resnet.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	var saved struct{ Plan Tuning }
	data, err := os.ReadFile("benchmarks/phase8/resnet.json")
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(data, &saved); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprintf("%x", m.source) != "4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c" {
		t.Fatal("wrong model")
	}
	feeds := map[int]map[string]*Tensor{}
	refs := map[int]map[string]*Tensor{}
	for _, seed := range []int{52, 53} {
		x, err := ReadNpy(filepath.Join(dir, fmt.Sprintf("%d.npy", seed)))
		if err != nil {
			t.Fatal(err)
		}
		feeds[seed] = map[string]*Tensor{m.Inputs[0].Name: x}
		refs[seed], err = m.Run(feeds[seed])
		if err != nil {
			t.Fatal(err)
		}
	}
	check := func(seed int, got map[string]*Tensor, err error) bool {
		if err != nil {
			return false
		}
		for k, v := range refs[seed] {
			if !equivalent(v, got[k]) {
				return false
			}
		}
		return true
	}
	type record struct {
		Mode                          string
		Seed, Round, Callers, Workers int
		WallNS                        int64
		AllocBytes                    uint64
		Samples                       []int64
	}
	var rows []record
	file := "fixed"
	if runtime.GOMAXPROCS(0) == 1 {
		SetThreads(1)
		rules, err := m.fixedConvRules(feeds[52])
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("hybrid equals saved plan: %t", maps.Equal(rules["hybrid"], saved.Plan.Choices))
		rules["tuned"] = saved.Plan.Choices
		models := map[string]*Model{"default": m}
		modes := []string{"default", "panels", "winograd", "hybrid", "tuned"}
		if os.Getenv("GOONNX_REVERSE") == "1" {
			file = "reverse"
			slices.Reverse(modes[1:])
		}
		for _, mode := range modes[1:] {
			plan := saved.Plan
			plan.Choices = rules[mode]
			candidate, e := m.WithTuning(plan, feeds[52])
			if e != nil {
				t.Fatal(e)
			}
			models[mode] = candidate
			t.Log(mode, plan.Choices)
		}
		for _, seed := range []int{52, 53} {
			for r := -1; r < 15; r++ {
				for j := range modes {
					mode := modes[(r+1+j)%len(modes)]
					start := time.Now()
					y, e := models[mode].Run(feeds[seed])
					ns := time.Since(start).Nanoseconds()
					if !check(seed, y, e) {
						t.Fatalf("mismatch %s seed %d: %v", mode, seed, e)
					}
					if r >= 0 {
						rows = append(rows, record{Mode: mode, Seed: seed, Round: r, Callers: 1, Workers: 1, WallNS: ns, Samples: []int64{ns}})
					}
				}
			}
		}
	} else {
		file = "load"
		if runtime.GOMAXPROCS(0) != 2 {
			t.Fatal("load study requires GOMAXPROCS=2")
		}
		for _, callers := range []int{1, 4, 16} {
			for r := 0; r < 4; r++ {
				seed := 52 + r/2
				for j := 0; j < 2; j++ {
					workers := 1 + (r+j)%2
					SetThreads(workers)
					y, e := m.Run(feeds[seed])
					if !check(seed, y, e) {
						t.Fatal("warmup mismatch")
					}
					row := record{Mode: "default", Seed: seed, Round: r, Callers: callers, Workers: workers, Samples: make([]int64, 16)}
					gate := make(chan struct{})
					var ready, done sync.WaitGroup
					ready.Add(callers)
					done.Add(callers)
					for id := 0; id < callers; id++ {
						go func(id int) {
							defer done.Done()
							ready.Done()
							<-gate
							for i := id; i < len(row.Samples); i += callers {
								start := time.Now()
								y, e := m.Run(feeds[seed])
								row.Samples[i] = time.Since(start).Nanoseconds()
								if !check(seed, y, e) {
									t.Errorf("concurrent mismatch seed %d: %v", seed, e)
								}
							}
						}(id)
					}
					ready.Wait()
					var before, after runtime.MemStats
					runtime.ReadMemStats(&before)
					start := time.Now()
					close(gate)
					done.Wait()
					row.WallNS = time.Since(start).Nanoseconds()
					runtime.ReadMemStats(&after)
					row.AllocBytes = after.TotalAlloc - before.TotalAlloc
					rows = append(rows, row)
				}
			}
		}
	}
	data, err = json.Marshal(rows)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, file+".json"), data, 0600); err != nil {
		t.Fatal(err)
	}
}

func (m *Model) fixedConvRules(feed map[string]*Tensor) (map[string]map[int]string, error) {
	rules := map[string]map[int]string{"panels": {}, "winograd": {}, "hybrid": {}}
	_, err := m.execute(feed, nil, func(i int, in, out []*Tensor) {
		n := m.nodes[i]
		if n.opType != "Conv" || len(m.candidates(n)) == 0 {
			return
		}
		p, e := convGeometry(n, in[0].Shape, in[1].Shape, false)
		if e != nil || p.group != 1 {
			return
		}
		if winEligible(p) {
			rules["winograd"][i] = "winograd"
			rules["hybrid"][i] = "winograd"
		}
		if canPanel(p) {
			rules["panels"][i] = "panels"
			rules["hybrid"][i] = "panels"
		}
	}, false)
	return rules, err
}

package goonnx

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"
)

func TestPhase8Transfer(t *testing.T) {
	dir := os.Getenv("GOONNX_TRANSFER")
	if dir == "" {
		t.Skip("use tools/phase8_transfer.py")
	}
	defer maxThreads.Store(maxThreads.Load())
	SetThreads(1)
	m, err := LoadFile(filepath.Join(dir, "model.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	type feed = map[string]*Tensor
	read := func(seed int) feed {
		f := feed{}
		for j, name := range m.Inputs {
			v, e := ReadNpy(filepath.Join(dir, fmt.Sprintf("%d-%d.npy", seed, j)))
			if e != nil {
				t.Fatal(e)
			}
			f[name.Name] = v
		}
		return f
	}
	save := func(v any) {
		data, e := json.Marshal(v)
		if e != nil {
			t.Fatal(e)
		}
		if e = os.WriteFile(filepath.Join(dir, "result.json"), data, 0600); e != nil {
			t.Fatal(e)
		}
	}
	match := func(ref, got feed) bool {
		for name, v := range ref {
			if !equivalent(v, got[name]) {
				return false
			}
		}
		return true
	}
	if limit := os.Getenv("GOONNX_LIMIT"); limit != "" {
		capacity := 16
		if limit == "2" {
			capacity = 2
		} else if limit != "16" {
			t.Fatal(limit)
		}
		x := read(54)
		ref, e := m.Run(x)
		if e != nil {
			t.Fatal(e)
		}
		const clients, iterations = 16, 8
		slots := make(chan struct{}, capacity)
		start := make(chan struct{})
		var ready, done sync.WaitGroup
		ready.Add(clients)
		done.Add(clients)
		type sample struct{ Wait, Total int64 }
		times := make([]sample, clients*iterations)
		for id := 0; id < clients; id++ {
			go func(id int) {
				defer done.Done()
				ready.Done()
				<-start
				for j := 0; j < iterations; j++ {
					begin := time.Now()
					slots <- struct{}{}
					wait := time.Since(begin)
					y, e := m.Run(x)
					elapsed := time.Since(begin)
					<-slots
					if e != nil || !match(ref, y) {
						t.Error("load output mismatch")
						return
					}
					times[id*iterations+j] = sample{wait.Nanoseconds(), elapsed.Nanoseconds()}
				}
			}(id)
		}
		ready.Wait()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		begin := time.Now()
		close(start)
		done.Wait()
		wall := time.Since(begin)
		runtime.ReadMemStats(&after)
		save(struct {
			Limit   int
			WallNS  int64
			Bytes   uint64
			Samples []sample
		}{capacity, wall.Nanoseconds(), after.TotalAlloc - before.TotalAlloc, times})
		return
	}
	train := read(42)
	rules, err := m.fixedConvRules(train)
	if err != nil {
		t.Fatal(err)
	}
	plan := Tuning{Threads: 1, Key: m.tuningKey(), Choices: rules["hybrid"]}
	for _, in := range m.Inputs {
		plan.Shapes = append(plan.Shapes, train[in.Name].Shape)
	}
	alt, err := m.WithTuning(plan, train)
	if err != nil {
		t.Fatal(err)
	}
	type sample struct {
		Seed                       int
		Wall, Ops, Default, Hybrid int64
		Match                      bool
	}
	var samples []sample
	for _, seed := range []int{54, 55} {
		x := read(seed)
		ref, e := m.Run(x)
		if e != nil {
			t.Fatal(e)
		}
		if _, e = alt.Run(x); e != nil {
			t.Fatal(e)
		}
		for r := 0; r < 10; r++ {
			s := sample{Seed: seed, Match: true}
			prof := Profile{}
			start := time.Now()
			y, e := m.RunProfile(x, prof)
			s.Wall = time.Since(start).Nanoseconds()
			if e != nil || !match(ref, y) {
				t.Fatal("profile mismatch")
			}
			for _, d := range prof {
				s.Ops += d.Nanoseconds()
			}
			if len(plan.Choices) > 0 {
				for j := 0; j < 2; j++ {
					model, duration := m, &s.Default
					if (r+j)%2 == 1 {
						model, duration = alt, &s.Hybrid
					}
					start = time.Now()
					y, e = model.Run(x)
					*duration = time.Since(start).Nanoseconds()
					if e != nil {
						t.Fatal(e)
					}
					if !match(ref, y) {
						if model == m {
							t.Fatal("baseline mismatch")
						}
						s.Match = false
					}
				}
			}
			samples = append(samples, s)
		}
	}
	save(struct {
		Choices map[int]string
		Samples []sample
	}{plan.Choices, samples})
}

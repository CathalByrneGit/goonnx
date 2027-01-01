package goonnx

import (
	"fmt"
	"os"
	"runtime"
	"slices"
	"testing"
	"time"
)

// Optional full-model measurements with synthetic cache contents. Use the
// runtime's ordinary size classes, including transitions with no spare room.
func TestSmolCacheGrowth(t *testing.T) {
	path := os.Getenv("GOONNX_SMOL_CACHE")
	if path == "" {
		t.Skip("set GOONNX_SMOL_CACHE to the chat export")
	}
	m, err := LoadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []int{37, 127, 128, 255, 256, 511} {
		x := map[string]*Tensor{"input_ids": FromInts([]int64{504}, 1, 1), "position_ids": FromInts([]int64{int64(p)}, 1, 1), "attention_mask": NewInt(1, p+1)}
		for i := range x["attention_mask"].I {
			x["attention_mask"].I[i] = 1
		}
		_, capacity := sizeClass(p * 192)
		cache := map[string]string{}
		for l := 0; l < 30; l++ {
			for _, kind := range []string{"key", "value"} {
				suffix := fmt.Sprintf(".%d.%s", l, kind)
				name := "past_key_values" + suffix
				cache[name] = "present" + suffix
				x[name] = FromFloats(make([]float32, p*192, capacity), 1, 3, p, 64)
			}
		}
		reset := func() {
			for name := range cache {
				for i := range x[name].F {
					x[name].F[i] = float32(i%101-50) / 100
				}
			}
		}
		reset()
		ref, err := m.Run(x)
		if err != nil {
			t.Fatal(err)
		}
		for pair := 0; pair < 6; pair++ {
			for index := 0; index < 2; index++ {
				reset()
				consume := (index+pair)%2 == 1
				run := m.Run
				if consume {
					run = m.RunConsumingKVCache
				}
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				start := time.Now()
				got, err := run(x)
				ns := time.Since(start).Nanoseconds()
				runtime.ReadMemStats(&after)
				if err != nil {
					t.Fatal(err)
				}
				for name, want := range ref {
					v := got[name]
					if v == nil || !slices.Equal(v.Shape, want.Shape) || !slices.Equal(v.F, want.F) {
						t.Fatalf("past=%d consume=%t mismatch %s", p, consume, name)
					}
				}
				reused := 0
				for name, out := range cache {
					if dataPtr(x[name]) == dataPtr(got[out]) {
						reused++
					}
				}
				want := 0
				if consume && capacity >= (p+1)*192 {
					want = 60
				}
				if reused != want {
					t.Fatalf("past=%d reused %d want %d", p, reused, want)
				}
				t.Logf("growth,%d,%d,%t,%d,%d,%d", p, pair, consume, reused, after.TotalAlloc-before.TotalAlloc, ns)
			}
		}
	}
}

func TestGrowingCacheOwnership(t *testing.T) {
	n := &node{domain: "com.microsoft", opType: "GroupQueryAttention", fn: opGroupQueryAttention,
		inputs: []string{"q", "k", "v", "pk", "pv", "length", ""}, outputs: []string{"y", "key", "value"},
		attrs: map[string]*attrProto{"num_heads": {I: 4}, "kv_num_heads": {I: 2}}}
	m := &Model{nodes: []*node{n}, outNames: map[string]bool{}}
	for _, name := range n.inputs[:6] {
		m.Inputs = append(m.Inputs, IOInfo{Name: name})
	}
	for _, name := range n.outputs {
		m.Outputs = append(m.Outputs, IOInfo{Name: name})
		m.outNames[name] = true
	}
	m.plan = m.planSlots()
	for _, mode := range []string{"private", "overlap", "short", "fixed"} {
		x := map[string]*Tensor{"q": benchTensor(2, 2, 12), "k": benchTensor(2, 2, 6), "v": benchTensor(2, 2, 6), "length": FromInts([]int64{4, 4}, 2)}
		for _, name := range []string{"pk", "pv"} {
			buf := make([]float32, 36, 60)
			for i := range buf {
				buf[i] = float32(i + 1)
			}
			x[name] = FromFloats(buf, 2, 2, 3, 3)
		}
		if mode == "overlap" {
			x["k"] = FromFloats(x["pk"].F[36:60], 2, 2, 6)
		}
		if mode == "short" {
			x["pv"].F = x["pv"].F[:36:36]
		}
		ref, err := m.Run(x)
		if err != nil {
			t.Fatal(err)
		}
		if dataPtr(ref["key"]) == dataPtr(x["pk"]) {
			t.Fatal("Run reused input")
		}
		run := m.RunConsumingKVCache
		if mode == "fixed" {
			run = m.RunWithKVCache
		}
		got, err := run(x)
		if err != nil {
			t.Fatal(err)
		}
		for name, v := range ref {
			if !slices.Equal(v.F, got[name].F) {
				t.Fatal(mode, name)
			}
		}
		for out, in := range map[string]string{"key": "pk", "value": "pv"} {
			reused := dataPtr(got[out]) == dataPtr(x[in])
			if reused != (mode == "private" || mode == "short" && in == "pk") {
				t.Fatal(mode, out, reused)
			}
		}
	}
	m.outNames["pk"] = true
	if m.planSlots().nodes[0].consumeGQA {
		t.Fatal("exposed past marked writable")
	}
	delete(m.outNames, "pk")
	m.nodes = append(m.nodes, &node{inputs: []string{"pv"}})
	if m.planSlots().nodes[0].consumeGQA {
		t.Fatal("shared past marked writable")
	}
}

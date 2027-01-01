package goonnx

import (
	"encoding/json"
	"slices"
	"testing"
	"time"
)

func TestTuningRoundTrip(t *testing.T) {
	m := matmulAddModel(false)
	m.consts["W"] = benchTensor(128, 128)
	m.consts["b"] = benchTensor(128)
	m.fuse()
	m.prepare()
	m.computeLastUse()
	feeds := map[string]*Tensor{"X": benchTensor(2, 128)}
	p, err := m.Tune(feeds, 3)
	if err != nil || p.Tested != 1 {
		t.Fatal(p, err)
	}
	if len(p.Trials) != 1 || p.Trials[0].Mode != "unpacked" || p.Trials[0].Decision == "" || p.Trials[0].DefaultNS <= 0 || p.Trials[0].CandidateNS <= 0 {
		t.Fatalf("missing trial evidence: %+v", p.Trials)
	}
	p.Choices[0] = "unpacked"
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var saved Tuning
	if err = json.Unmarshal(raw, &saved); err != nil {
		t.Fatal(err)
	}
	tuned, err := m.WithTuning(saved, feeds)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(saved.Trials, p.Trials) {
		t.Fatal("trial records lost in JSON")
	}
	if tuned.nodes[0].packed != nil || m.nodes[0].packed == nil {
		t.Fatal("shared node mutated")
	}
	for _, rows := range []int{2, 7} {
		feeds["X"] = benchTensor(rows, 128)
		want, err := m.Run(feeds)
		if err != nil {
			t.Fatal(err)
		}
		got, err := tuned.Run(feeds)
		if err != nil {
			t.Fatal(err)
		}
		checkKernel(t, got["Y"].F, want["Y"].F)
	}
	if _, err = m.WithTuning(saved, feeds); err == nil {
		t.Fatal("accepted different shape")
	}
	feeds["X"] = benchTensor(2, 128)
	saved.Choices[0] = "winograd"
	if _, err = m.WithTuning(saved, feeds); err == nil {
		t.Fatal("accepted invalid strategy")
	}
	saved.Choices = nil
	saved.Key += "different"
	if _, err = m.WithTuning(saved, feeds); err == nil {
		t.Fatal("accepted stale profile")
	}
}

func TestExternalWeightIdentity(t *testing.T) {
	a, b := &Model{consts: map[string]*Tensor{}}, &Model{consts: map[string]*Tensor{}}
	desc := &tensorProto{Name: "w", DataLoc: 1}
	a.addInitializer(desc, FromFloats([]float32{1, 2}, 1, 2))
	b.addInitializer(desc, FromFloats([]float32{1, 3}, 1, 2))
	if a.source == b.source {
		t.Fatal("external weights missing from tuning identity")
	}
}

func TestPartialPanelPlan(t *testing.T) {
	m := convActModel([]int{7, 5, 3, 3}, nil)
	m.fuse()
	m.prepare()
	m.computeLastUse()
	feeds := map[string]*Tensor{"X": benchTensor(1, 5, 11, 30)}
	plan, err := m.Tune(feeds, 3)
	if err != nil {
		t.Fatal(err)
	}
	plan.Choices[0] = "panels"
	tuned, err := m.WithTuning(plan, feeds)
	if err != nil {
		t.Fatal(err)
	}
	want, err := m.Run(feeds)
	if err != nil {
		t.Fatal(err)
	}
	got, err := tuned.Run(feeds)
	if err != nil {
		t.Fatal(err)
	}
	checkKernel(t, got["Y"].F, want["Y"].F)
}

func TestKernelSelection(t *testing.T) {
	for _, tc := range []struct {
		a, b time.Duration
		want int
	}{
		{94, 92, 2}, {92, 94, 1}, {96, 95, 2}, {96, 97, 0}, {95, 95, 1},
	} {
		times := [][]time.Duration{{101, 99, 100}, {tc.a, 150, 1}, {1, tc.b, 150}}
		if got := selectKernel(times); got != tc.want {
			t.Errorf("%v got %d want %d", tc, got, tc.want)
		}
	}
}

func TestTunedWorkerFallback(t *testing.T) {
	defer maxThreads.Store(maxThreads.Load())
	SetThreads(1)
	m := matmulAddModel(false)
	m.consts["W"] = benchTensor(128, 128)
	m.consts["b"] = benchTensor(128)
	m.fuse()
	m.prepare()
	m.computeLastUse()
	feeds := map[string]*Tensor{"X": benchTensor(2, 128)}
	plan := Tuning{Key: m.tuningKey(), Threads: 1, Shapes: [][]int{{2, 128}}, Choices: map[int]string{0: "unpacked"}}
	tuned, err := m.WithTuning(plan, feeds)
	if err != nil {
		t.Fatal(err)
	}
	called := false
	fn := tuned.nodes[0].fn
	tuned.nodes[0].fn = func(n *node, in []*Tensor) ([]*Tensor, error) { called = true; return fn(n, in) }
	for _, budget := range []int{2, 1} {
		SetThreads(budget)
		called = false
		if _, err := tuned.Run(feeds); err != nil {
			t.Fatal(err)
		}
		if called != (budget == 1) {
			t.Fatalf("budget %d tuned path used %t", budget, called)
		}
	}
}

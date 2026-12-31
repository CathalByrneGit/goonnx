package goonnx

import (
	"encoding/json"
	"testing"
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

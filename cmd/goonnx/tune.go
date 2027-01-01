package main

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"slices"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

func applyPlan(m *onnx.Model, feeds map[string]*onnx.Tensor, workers int, path string) (*onnx.Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p onnx.Tuning
	if err = json.Unmarshal(data, &p); err != nil {
		return nil, err
	}
	if p.Threads < 1 || p.Threads > max(runtime.GOMAXPROCS(0), workers) {
		return nil, fmt.Errorf("invalid worker count in plan")
	}
	if workers <= 0 {
		onnx.SetThreads(p.Threads)
	}
	return m.WithTuning(p, feeds)
}

func latency(m *onnx.Model, feeds map[string]*onnx.Tensor, runs int) (time.Duration, error) {
	if _, err := m.Run(feeds); err != nil {
		return 0, err
	}
	samples := make([]time.Duration, runs)
	for i := range samples {
		start := time.Now()
		if _, err := m.Run(feeds); err != nil {
			return 0, err
		}
		samples[i] = time.Since(start)
	}
	slices.Sort(samples)
	return samples[runs/2], nil
}

func tuneModel(m *onnx.Model, feeds map[string]*onnx.Tensor, runs, workers int, path string) error {
	if runs < 1 || runs > 101 {
		return fmt.Errorf("tune requires 1..101 iterations")
	}
	if _, err := os.Stat(path); err == nil {
		return fmt.Errorf("plan already exists, choose a new -plan path")
	}
	defer onnx.SetThreads(workers)
	counts := []int{workers}
	if workers < 1 {
		limit := runtime.GOMAXPROCS(0)
		counts = []int{limit}
		for i := 1; i < limit && i <= 8; i *= 2 {
			counts = append(counts, i)
		}
	}
	var best time.Duration
	var chosen int
	for _, count := range counts {
		onnx.SetThreads(count)
		elapsed, err := latency(m, feeds, runs)
		if err != nil {
			return err
		}
		fmt.Printf("%d workers median %v\n", count, elapsed)
		if best == 0 || elapsed < best {
			best = elapsed
			chosen = count
		}
	}
	onnx.SetThreads(chosen)
	plan, err := m.Tune(feeds, runs)
	if err != nil {
		return err
	}
	tuned, err := m.WithTuning(plan, feeds)
	if err != nil {
		return err
	}
	base, err := latency(m, feeds, runs)
	if err != nil {
		return err
	}
	after, err := latency(tuned, feeds, runs)
	if err != nil {
		return err
	}
	if after >= base && len(plan.Choices) > 0 {
		plan.Rejection = "no whole-model median improvement"
		clear(plan.Choices)
	}
	data, err := json.MarshalIndent(plan, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(append(data, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	fmt.Printf("selected %d workers, tested %d kernel alternatives, retained %d. Default median %v, candidate median %v. Wrote %s\n", chosen, plan.Tested, len(plan.Choices), base, after, path)
	return nil
}

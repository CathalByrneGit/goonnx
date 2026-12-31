// Command benchworker is the Go half of tools/compare.py. It runs one
// model per process, keeping setup and validation out of warm timings.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"strings"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func peak() int {
	b, err := os.ReadFile("/proc/self/status")
	check(err)
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "VmHWM:") {
			var kb int
			_, err = fmt.Sscanf(line, "VmHWM: %d", &kb)
			check(err)
			return kb
		}
	}
	panic("missing Linux memory counters")
}

func main() {
	cpuProfile := flag.String("cpuprofile", "", "optional CPU profile for warm calls")
	runs := flag.Int("runs", 20, "timed runs")
	workers := flag.Int("workers", 1, "worker count")
	heap := flag.Bool("heap", false, "measure live Go heap after loading and forced GC")
	reuseKV := flag.Bool("reuse-kv", false, "allow writes to caller-owned fixed KV buffers")
	flag.Parse()
	if *runs < 1 || *workers < 1 || flag.NArg() != 2 {
		panic("expected model and I/O directory")
	}
	dir := flag.Arg(1)
	onnx.SetThreads(*workers)
	before := peak()
	start := time.Now()
	m, err := onnx.LoadFile(flag.Arg(0))
	check(err)
	load := time.Since(start)
	var live uint64
	if *heap {
		runtime.GC()
		var stats runtime.MemStats
		runtime.ReadMemStats(&stats)
		live = stats.HeapAlloc
	}
	feeds := map[string]*onnx.Tensor{}
	for i, in := range m.Inputs {
		x, err := onnx.ReadNpy(filepath.Join(dir, fmt.Sprintf("in%d.npy", i)))
		check(err)
		feeds[in.Name] = x
	}
	var result map[string]*onnx.Tensor
	infer := m.Run
	if *reuseKV {
		infer = m.RunWithKVCache
	}
	run := func() int64 {
		start := time.Now()
		result, err = infer(feeds)
		elapsed := time.Since(start)
		check(err)
		return elapsed.Nanoseconds()
	}
	first := run()
	for range 3 {
		run()
	}
	times := make([]int64, *runs)
	var a, b runtime.MemStats
	var f *os.File
	if *cpuProfile != "" {
		f, err = os.OpenFile(*cpuProfile, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		check(err)
		check(pprof.StartCPUProfile(f))
	}
	runtime.ReadMemStats(&a)
	for i := range times {
		times[i] = run()
	}
	runtime.ReadMemStats(&b)
	if f != nil {
		pprof.StopCPUProfile()
		check(f.Close())
	}
	high := peak()
	for i, out := range m.Outputs {
		check(onnx.WriteNpy(filepath.Join(dir, fmt.Sprintf("go%d.npy", i)), result[out.Name]))
	}
	profile := onnx.Profile{}
	_, err = m.RunProfile(feeds, profile)
	check(err)
	resultStats := map[string]any{
		"load_ns": load.Nanoseconds(), "first_ns": first, "ns": times, "peak_kib": high, "before_kib": before,
		"bytes_per_run": (b.TotalAlloc - a.TotalAlloc) / uint64(*runs), "allocs_per_run": (b.Mallocs - a.Mallocs) / uint64(*runs),
		"profile_ns": profile, "version": runtime.Version(), "kernel": onnx.SIMD(),
	}
	if *heap {
		resultStats["loaded_heap_bytes"] = live
	}
	check(json.NewEncoder(os.Stdout).Encode(resultStats))
}

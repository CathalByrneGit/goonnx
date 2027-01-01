// Command ocrprofile records per-call operator timings separately from the
// uninstrumented performance screen. Pin to one CPU for wall/CPU comparisons.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"golang.org/x/sys/unix"
)

type sample struct {
	Wall int64        `json:"wall_ns"`
	CPU  int64        `json:"cpu_ns"`
	GC   uint32       `json:"gc_cycles"`
	Ops  onnx.Profile `json:"ops_ns"`
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func cpuTime() int64 {
	var ts unix.Timespec
	check(unix.ClockGettime(unix.CLOCK_PROCESS_CPUTIME_ID, &ts))
	return ts.Nano()
}

func main() {
	runs := flag.Int("runs", 60, "profiled calls")
	flag.Parse()
	if flag.NArg() != 2 || *runs < 1 {
		panic("usage: ocrprofile [-runs N] model.onnx input.npy")
	}
	var cpus unix.CPUSet
	check(unix.SchedGetaffinity(0, &cpus))
	if cpus.Count() != 1 {
		panic("pin to one CPU using taskset")
	}
	runtime.GOMAXPROCS(1)
	onnx.SetThreads(1)
	m, err := onnx.LoadFile(flag.Arg(0))
	check(err)
	if len(m.Inputs) != 1 {
		panic(fmt.Sprintf("expected one OCR input, got %d", len(m.Inputs)))
	}
	x, err := onnx.ReadNpy(flag.Arg(1))
	check(err)
	feeds := map[string]*onnx.Tensor{m.Inputs[0].Name: x}
	for range 4 {
		_, err = m.Run(feeds)
		check(err)
	}
	results := make([]sample, *runs)
	var before, after runtime.MemStats
	for i := range results {
		s := &results[i]
		s.Ops = onnx.Profile{}
		runtime.ReadMemStats(&before)
		cpu := cpuTime()
		start := time.Now()
		_, err = m.RunProfile(feeds, s.Ops)
		s.Wall = time.Since(start).Nanoseconds()
		s.CPU = cpuTime() - cpu
		check(err)
		runtime.ReadMemStats(&after)
		s.GC = after.NumGC - before.NumGC
	}
	enc := json.NewEncoder(os.Stdout)
	for _, s := range results {
		check(enc.Encode(s))
	}
}

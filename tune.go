package goonnx

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"time"
)

// Tuning is a JSON-compatible set of choices for a particular model,
// machine and input shape. The default kernels remain available.
type Tuning struct {
	Key       string
	Threads   int
	Shapes    [][]int
	Choices   map[int]string
	Tested    int
	Trials    []KernelTrial `json:",omitempty"`
	Rejection string        `json:",omitempty"`
}

// KernelTrial records local calibration before whole-graph validation.
// Durations are nanoseconds. Untimed alternatives have zero durations.
type KernelTrial struct {
	Node                   int
	Op, Mode, Decision     string
	DefaultNS, CandidateNS int64
}

func (m *Model) tuningKey() string {
	cpu := runtime.GOARCH
	if raw, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			if strings.HasPrefix(line, "model name") || strings.HasPrefix(line, "CPU part") {
				cpu += " " + line
				break
			}
		}
	}
	return fmt.Sprintf("v1/%x/%d/%s/%s/%s/%s/%d", m.source, len(m.nodes), runtime.Version(), runtime.GOOS, cpu, SIMD(), runtime.GOMAXPROCS(0))
}

func (m *Model) matches(feeds map[string]*Tensor, shapes [][]int) bool {
	if len(shapes) != len(m.Inputs) {
		return false
	}
	for i, in := range m.Inputs {
		x := feeds[in.Name]
		if x == nil || !equalShape(x.Shape, shapes[i]) {
			return false
		}
	}
	return true
}

func (m *Model) candidates(n *node) []string {
	switch n.opType {
	case "Conv":
		if len(n.inputs) < 2 {
			return nil
		}
		w := m.consts[n.inputs[1]]
		if w == nil || len(w.Shape) != 4 || w.Shape[2] != 3 || w.Shape[3] != 3 {
			return nil
		}
		choices := []string{"im2col", "panels"}
		if n.attrInt("group", 1) == 1 && len(w.F) <= weightCacheBytes/8 {
			choices = append(choices, "winograd")
		}
		return choices
	case "MatMul", "Gemm":
		if n.packed != nil {
			return []string{"unpacked"}
		}
	case "MatMulNBits":
		if n.domain == "com.microsoft" {
			return []string{"lut"}
		}
	case "Attention":
		if n.domain == "com.microsoft" {
			return []string{"row"}
		}
	}
	return nil
}

func (m *Model) variant(n *node, mode string) *node {
	c := *n
	c.strategy = mode
	switch mode {
	case "unpacked":
		c.packed = nil
	case "winograd":
		c.win = winWeights(m.consts[c.inputs[1]].F)
	}
	return &c
}

func equivalent(a, b *Tensor) bool {
	if a == nil || b == nil || a.DType != b.DType || !equalShape(a.Shape, b.Shape) || !slices.Equal(a.I, b.I) || len(a.F) != len(b.F) {
		return false
	}
	for i, v := range a.F {
		d := math.Abs(float64(v) - float64(b.F[i]))
		if !(d <= 1e-5+1e-4*math.Abs(float64(v))) {
			return false
		}
	}
	return true
}

// Tune times eligible kernels on actual intermediate tensors. It never
// changes global thread settings or the model being measured.
func (m *Model) Tune(feeds map[string]*Tensor, samples int) (Tuning, error) {
	var plan Tuning
	if samples < 1 || samples > 101 || m.original != nil {
		return plan, fmt.Errorf("tuning requires an untuned model and 1..101 samples")
	}
	plan = Tuning{Key: m.tuningKey(), Threads: threads(), Choices: map[int]string{}}
	for _, info := range m.Inputs {
		x := feeds[info.Name]
		if x == nil {
			return plan, fmt.Errorf("missing input %s", info.Name)
		}
		plan.Shapes = append(plan.Shapes, slices.Clone(x.Shape))
	}
	remaining := weightCacheBytes
	ref, err := m.execute(feeds, nil, func(i int, in, out []*Tensor) {
		n := m.nodes[i]
		if len(out) != 1 || out[0] == nil || out[0].Len() < 64 {
			return
		}
		var options []*node
		var trials []int
		for _, mode := range m.candidates(n) {
			if n.opType == "Conv" {
				p, err := convGeometry(n, in[0].Shape, in[1].Shape, false)
				if err != nil || (p.group == p.C && p.M == p.C) {
					continue
				}
				if mode == "winograd" && (!winEligible(p) || len(in[1].F)/9*64 > remaining) {
					continue
				}
				// Compare the default only with the alternative lowering.
				if (mode == "im2col" || mode == "panels") && (!canPanel(p) || (mode == "panels") == (p.OW%panelW == 0)) {
					continue
				}
			}
			if mode == "row" && (in[0].Shape[1] < 64 || in[0].Shape[1]%16 != 0) {
				continue
			}
			c := m.variant(n, mode)
			y, err := c.fn(c, in)
			plan.Tested++
			trial := KernelTrial{Node: i, Op: n.opType, Mode: mode}
			switch {
			case err != nil:
				trial.Decision = "execution failed"
			case len(y) != 1 || !equivalent(out[0], y[0]):
				trial.Decision = "output mismatch"
			default:
				trial.Decision = "timing incomplete"
				trials = append(trials, len(plan.Trials))
				options = append(options, c)
			}
			plan.Trials = append(plan.Trials, trial)
		}
		if len(options) == 0 {
			return
		}
		options = append([]*node{n}, options...)
		times := make([][]time.Duration, len(options))
		// Rotate execution order so the same kernel isn't always first.
		for r := 0; r < samples; r++ {
			for j := range options {
				idx := (r + j) % len(options)
				c := options[idx]
				start := time.Now()
				y, err := c.fn(c, in)
				elapsed := time.Since(start)
				if err != nil || len(y) != 1 || y[0] == nil {
					return
				}
				times[idx] = append(times[idx], elapsed)
				// Candidate ops always own their single result.
				putFloats(y[0].F)
			}
		}
		best := selectKernel(times)
		for j, index := range trials {
			t := &plan.Trials[index]
			t.DefaultNS = times[0][samples/2].Nanoseconds()
			t.CandidateNS = times[j+1][samples/2].Nanoseconds()
			switch {
			case j+1 == best:
				t.Decision = "selected locally"
			case t.CandidateNS*100 > t.DefaultNS*95:
				t.Decision = "below 5% improvement"
			default:
				t.Decision = "another candidate won"
			}
		}
		if best > 0 {
			plan.Choices[i] = options[best].strategy
			remaining -= 4 * len(options[best].win)
		}
	}, false)
	if err != nil {
		return plan, err
	}
	tuned, err := m.WithTuning(plan, feeds)
	if err != nil {
		return plan, err
	}
	result, err := tuned.Run(feeds)
	if err != nil {
		return plan, err
	}
	for key, v := range ref {
		if !equivalent(v, result[key]) {
			clear(plan.Choices)
			plan.Rejection = "whole-model output mismatch"
			break
		}
	}
	return plan, nil
}

// WithTuning returns a separate model. Different input shapes automatically
// run on the original. Only known operator-specific choices can be applied.
func (m *Model) WithTuning(plan Tuning, feeds map[string]*Tensor) (*Model, error) {
	if m.original != nil || plan.Key != m.tuningKey() || plan.Threads != threads() || !m.matches(feeds, plan.Shapes) {
		return nil, fmt.Errorf("tuning profile does not match model, CPU, threads or input shapes")
	}
	clone := *m
	clone.original = m
	clone.tunedThreads = plan.Threads
	clone.nodes = slices.Clone(m.nodes)
	for _, s := range plan.Shapes {
		clone.tunedShapes = append(clone.tunedShapes, slices.Clone(s))
	}
	left := weightCacheBytes
	for i, mode := range plan.Choices {
		if i < 0 || i >= len(m.nodes) || !slices.Contains(m.candidates(m.nodes[i]), mode) {
			return nil, fmt.Errorf("invalid tuning choice at node %d", i)
		}
		if mode == "winograd" {
			left -= len(m.consts[m.nodes[i].inputs[1]].F) / 9 * 64
			if left < 0 {
				return nil, fmt.Errorf("Winograd cache exceeds budget")
			}
		}
		clone.nodes[i] = m.variant(m.nodes[i], mode)
	}
	return &clone, nil
}

// Compare the fastest alternative to the default once. Requiring a fresh
// 5% gain at each step makes the result depend on enumeration order.
func selectKernel(times [][]time.Duration) int {
	best := 0
	mid := len(times[0]) / 2
	for i, t := range times {
		slices.Sort(t)
		if t[mid] < times[best][mid] {
			best = i
		}
	}
	if times[best][mid]*100 <= times[0][mid]*95 {
		return best
	}
	return 0
}

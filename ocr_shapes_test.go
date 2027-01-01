package goonnx

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// TestOCRShapes wraps only the loaded fixture's Conv nodes. No timers are
// added to normal execution. Use -cpu 1 and pin the process to one CPU.
func TestOCRShapes(t *testing.T) {
	dir := os.Getenv("GOONNX_OCR_SHAPES")
	if dir == "" {
		t.Skip("set GOONNX_OCR_SHAPES to the OCR fixture directory")
	}
	for _, model := range []string{"rec", "det"} {
		m, err := LoadFile(filepath.Join(dir, model+".onnx"))
		if err != nil {
			t.Fatal(err)
		}
		x, err := ReadNpy(filepath.Join(dir, "ocr-"+model+".npy"))
		if err != nil {
			t.Fatal(err)
		}
		feeds := map[string]*Tensor{m.Inputs[0].Name: x}
		const runs = 100
		var wall [runs]time.Duration
		labels := map[int]string{}
		samples := map[int]*[runs]time.Duration{}
		step := -1
		for i, n := range m.nodes {
			if n.opType != "Conv" {
				continue
			}
			fn := n.fn
			values := new([runs]time.Duration)
			samples[i] = values
			n.fn = func(node *node, in []*Tensor) ([]*Tensor, error) {
				if step < 0 {
					p, e := convGeometry(node, in[0].Shape, in[1].Shape, false)
					if e != nil {
						return nil, e
					}
					path := "im2col"
					switch {
					case node.win != nil && winEligible(p):
						path = "winograd"
					case p.group == p.C && p.Cg == 1 && p.M == p.C:
						path = "depthwise"
					case p.KH == 1 && p.KW == 1 && p.sh == 1 && p.sw == 1 && p.pt == 0 && p.pl == 0 && p.pb == 0 && p.pr == 0:
						path = "pointwise"
					case node.strategy != "im2col" && canPanel(p) && (p.OW%panelW == 0 || node.strategy == "panels"):
						path = "panels"
					}
					labels[i] = fmt.Sprintf("%s,%d,%s,%dx%dx%d,%dx%dx%d,%dx%d,%dx%d,%d", model, i, path, p.C, p.H, p.W, p.M, p.OH, p.OW, p.KH, p.KW, p.sh, p.sw, p.group)
					return fn(node, in)
				}
				start := time.Now()
				out, e := fn(node, in)
				values[step] = time.Since(start)
				return out, e
			}
		}
		if len(samples) == 0 {
			t.Fatal("no convolution nodes")
		}
		for range 4 {
			if _, e := m.Run(feeds); e != nil {
				t.Fatal(e)
			}
		}
		var order []int
		for step = 0; step < runs; step++ {
			start := time.Now()
			_, e := m.Run(feeds)
			wall[step] = time.Since(start)
			if e != nil {
				t.Fatal(e)
			}
			order = append(order, step)
		}
		slices.SortStableFunc(order, func(i, j int) int { return cmp.Compare(wall[i], wall[j]) })
		mean := func(times *[runs]time.Duration, ids []int) int64 {
			var total time.Duration
			for _, j := range ids {
				total += times[j]
			}
			return total.Nanoseconds() / int64(len(ids))
		}
		for i := range m.nodes {
			if times := samples[i]; times != nil {
				t.Logf("layer,%s,%d,%d", labels[i], mean(times, order[40:60]), mean(times, order[95:]))
			}
		}
		t.Logf("%s middle=%d tail=%d", model, mean(&wall, order[40:60]), mean(&wall, order[95:]))
	}
}

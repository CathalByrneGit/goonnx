package goonnx

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestSileroStream uses tools/check_stream.py. Each runtime feeds its own
// state into the next call. The two sample rates share one immutable model.
func TestSileroStream(t *testing.T) {
	dir := os.Getenv("SILERO_REFERENCES")
	if dir == "" {
		t.Skip("run tools/check_stream.py with the Silero model")
	}
	m, err := LoadFile(os.Getenv("SILERO_MODEL"))
	if err != nil {
		t.Fatal(err)
	}
	for _, rate := range []int{8000, 16000} {
		t.Run(fmt.Sprint(rate), func(t *testing.T) {
			t.Parallel()
			read := func(name string) *Tensor {
				v, err := ReadNpy(filepath.Join(dir, fmt.Sprintf("%d_%s.npy", rate, name)))
				if err != nil {
					t.Fatal(err)
				}
				return v
			}
			x, scores, states := read("x"), read("scores"), read("states")
			width := x.Shape[1]
			feeds := map[string]*Tensor{"state": NewFloat(2, 1, 128), "sr": FromInts([]int64{int64(rate)})}
			var scoreMax, stateMax float64
			for i := range x.Shape[0] {
				feeds["input"] = FromFloats(x.F[i*width:][:width], 1, width)
				out, err := m.Run(feeds)
				if err != nil {
					t.Fatal(err)
				}
				compare := func(key string, ref *Tensor, worst *float64) {
					v := out[key]
					if v == nil || !equalShape(v.Shape, ref.Shape[1:]) {
						t.Fatalf("frame %d: unexpected %s shape", i, key)
					}
					for j, a := range v.F {
						b := float64(ref.F[i*len(v.F)+j])
						delta := math.Abs(float64(a) - b)
						*worst = max(*worst, delta)
						if !(delta <= 1e-5+1e-4*math.Abs(b)) {
							t.Fatalf("frame %d %s[%d]: got %g want %g", i, key, j, a, b)
						}
					}
				}
				compare("output", scores, &scoreMax)
				compare("stateN", states, &stateMax)
				feeds["state"] = out["stateN"]
			}
			t.Logf("%d frames, max score error %.3g, max state error %.3g", x.Shape[0], scoreMax, stateMax)
		})
	}
}

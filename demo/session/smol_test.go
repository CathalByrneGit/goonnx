package session

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

// TestSmolMatchesORT runs SmolLM2 with its key/value cache and checks the
// greedy tokens against ONNX Runtime. ONNX Runtime computes this model in
// FP16 and goonnx in FP32, so logits are compared only by rank.
func TestSmolMatchesORT(t *testing.T) {
	if _, err := os.Stat(smolDir + "model_q4f16.onnx"); err != nil {
		t.Skip("run demo/models/fetch.sh first")
	}
	var ref struct {
		PromptIDs []int `json:"prompt_ids"`
		Greedy    []int `json:"greedy"`
		Top5      []int `json:"top5_step0"`
	}
	b, err := os.ReadFile("testdata/smol_ref.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := onnx.LoadFile(smolDir + "model_q4f16.onnx")
	if err != nil {
		t.Fatal(err)
	}
	past := map[string]*onnx.Tensor{}
	for l := 0; l < 30; l++ {
		for _, kv := range []string{"key", "value"} {
			past[fmt.Sprintf("past_key_values.%d.%s", l, kv)] = onnx.NewFloat(1, 3, 0, 64)
		}
	}
	feed, start := ref.PromptIDs, 0
	var got []int
	for step := range ref.Greedy {
		n := len(feed)
		ids, mask, pos := onnx.NewInt(1, n), onnx.NewInt(1, start+n), onnx.NewInt(1, n)
		for i, id := range feed {
			ids.I[i], pos.I[i] = int64(id), int64(start+i)
		}
		for i := range mask.I {
			mask.I[i] = 1
		}
		in := map[string]*onnx.Tensor{"input_ids": ids, "attention_mask": mask, "position_ids": pos}
		for k, v := range past {
			in[k] = v
		}
		begin := time.Now()
		out, err := m.Run(in)
		elapsed := time.Since(begin)
		if err != nil {
			t.Fatal(err)
		}
		logits := out["logits"]
		last := logits.F[(n-1)*49152 : n*49152]
		for i, v := range last {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d nonfinite logit %d", step, i)
			}
		}
		order := make([]int, len(last))
		for i := range order {
			order[i] = i
		}
		slices.SortFunc(order, func(a, b int) int {
			switch {
			case last[a] > last[b]:
				return -1
			case last[a] < last[b]:
				return 1
			}
			return a - b
		})
		if step == 0 && !slices.Equal(order[:5], ref.Top5) {
			t.Errorf("step 0 top 5 %v, want %v", order[:5], ref.Top5)
		}
		got = append(got, order[0])
		cacheBytes := 0
		for k, prev := range past {
			next := out["present"+k[len("past_key_values"):]]
			if next == nil || !slices.Equal(next.Shape, []int{1, 3, start + n, 64}) || len(next.F) != 3*(start+n)*64 {
				t.Fatalf("step %d invalid cache %s, expected %d positions", step, k, start+n)
			}
			for h := 0; h < 3; h++ {
				off := h * (start + n) * 64
				if !slices.Equal(prev.F[h*start*64:(h+1)*start*64], next.F[off:off+start*64]) {
					t.Fatalf("step %d cache prefix changed for %s head %d", step, k, h)
				}
			}
			cacheBytes += 4 * len(next.F)
			past[k] = next
		}
		t.Logf("smol,%d,%d,%d,%d,%d", step, start+n, cacheBytes, elapsed.Nanoseconds(), order[0])
		start += n
		feed = []int{order[0]}
	}
	if !slices.Equal(got, ref.Greedy) {
		t.Fatalf("greedy tokens %v, want %v", got, ref.Greedy)
	}
}

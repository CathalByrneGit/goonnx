package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

type comparison struct {
	Violations      int
	MaxError, MaxTV float64
}

func (c *comparison) add(got, ref []float32) {
	if len(got) != len(ref) {
		panic("logit length mismatch")
	}
	for i, x := range got {
		d := math.Abs(float64(x) - float64(ref[i]))
		c.MaxError = math.Max(c.MaxError, d)
		if !(d <= 1e-5+1e-4*math.Abs(float64(ref[i]))) {
			c.Violations++
		}
	}
	c.MaxTV = math.Max(c.MaxTV, probabilityDistance(got, ref))
}

func checkSmol(root string, dump bool) {
	full, err := onnx.LoadFile(filepath.Join(root, "full.onnx"))
	check(err)
	cached, err := onnx.LoadFile(filepath.Join(root, "cached.onnx"))
	check(err)
	failed := false
	for _, prompt := range []int{4, 64} {
		read := func(name string) *onnx.Tensor {
			t, e := onnx.ReadNpy(filepath.Join(root, fmt.Sprintf("%s%d.npy", name, prompt)))
			check(e)
			return t
		}
		tokens, refs := read("tokens").I, read("logits").F
		const vocab = 49152
		var saved *onnx.Tensor
		steps := len(tokens) - prompt
		if steps != 8 || len(refs) != steps*vocab {
			panic("invalid fixture")
		}
		pos := make([]int64, len(tokens))
		for i := range pos {
			pos[i] = int64(i)
		}
		inputs := func(start, end int) map[string]*onnx.Tensor {
			return map[string]*onnx.Tensor{"ids": onnx.FromInts(tokens[start:end], 1, end-start), "pos": onnx.FromInts(pos[start:end], 1, end-start)}
		}
		if dump {
			saved = onnx.NewFloat(steps, vocab)
		}
		var cache [60]*onnx.Tensor
		for i := range cache {
			cache[i] = onnx.NewFloat(1, 3, 0, 64)
		}
		var fullORT, cachedORT, consistency comparison
		var fullNS, cachedNS []int64
		wrong := 0
		start := 0
		for step := range steps {
			end := prompt + step
			a, b := inputs(0, end), inputs(start, end)
			for i, t := range cache {
				b[fmt.Sprint("past", i)] = t
			}
			now := time.Now()
			f, e := full.Run(a)
			check(e)
			elapsed := time.Since(now)
			now = time.Now()
			c, e := cached.Run(b)
			check(e)
			decode := time.Since(now)
			if step > 0 {
				fullNS = append(fullNS, elapsed.Nanoseconds())
				cachedNS = append(cachedNS, decode.Nanoseconds())
			}
			for i := range cache {
				t := c[fmt.Sprint("present", i)]
				if t == nil || !slices.Equal(t.Shape, []int{1, 3, end, 64}) {
					panic("invalid present cache")
				}
				cache[i] = t
			}
			x, y, ref := f["logits"].F, c["logits"].F, refs[step*vocab:][:vocab]
			if dump {
				copy(saved.F[step*vocab:][:vocab], x)
			}
			fullORT.add(x, ref)
			cachedORT.add(y, ref)
			consistency.add(y, x)
			if slices.Index(x, slices.Max(x)) != int(tokens[end]) || slices.Index(y, slices.Max(y)) != int(tokens[end]) {
				wrong++
			}
			start = end
		}
		if dump {
			check(onnx.WriteNpy(filepath.Join(root, fmt.Sprintf("go_logits%d.npy", prompt)), saved))
		}
		check(json.NewEncoder(os.Stdout).Encode(map[string]any{
			"prompt": prompt, "steps": steps, "wrong_tokens": wrong,
			"full_ort": fullORT, "cached_ort": cachedORT, "cached_full": consistency,
			"full_ns": fullNS, "cached_ns": cachedNS,
		}))
		failed = failed || wrong+fullORT.Violations+cachedORT.Violations+consistency.Violations > 0
	}
	if failed {
		os.Exit(1)
	}
}

// Command decoder checks TinyStories, DistilGPT2 and SmolLM2 against full-prefix references.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	smol := flag.Bool("smol", false, "check SmolLM2 growing caches")
	dump := flag.Bool("dump-logits", false, "save full-prefix Go logits in the SmolLM2 fixture directory")
	distil := flag.Bool("distilgpt2", false, "use DistilGPT2 fixture prompts")
	rounds := flag.Int("rounds", 4, "alternating pairs per prompt")
	flag.Parse()
	if (*dump && !*smol) || (*smol && *distil) || flag.NArg() != 1 || *rounds < 1 {
		panic("usage: decoder [-distilgpt2|-smol [-dump-logits]] [-rounds n] fixture-directory")
	}
	root := flag.Arg(0)
	prompts := []int{4, 225}
	if *distil {
		prompts = []int{4, 11}
	}
	onnx.SetThreads(1)
	if *smol {
		checkSmol(root, *dump)
		return
	}
	model, err := onnx.LoadFile(filepath.Join(root, "fixed.onnx"))
	check(err)
	full, err := onnx.LoadFile(filepath.Join(root, "full.onnx"))
	check(err)
	failed := false
	for _, prompt := range prompts {
		read := func(name string) *onnx.Tensor {
			t, err := onnx.ReadNpy(filepath.Join(root, fmt.Sprint(prompt), name+".npy"))
			check(err)
			return t
		}
		tokens, logits, cache := read("tokens"), read("logits"), read("cache")
		reference := make([]float32, len(logits.F)+len(cache.F))
		for round := range *rounds {
			for j := range 2 {
				reuse := (round+j)%2 == 1
				stats := stream(model, prompt, tokens.I, logits.F, cache, reuse, reference, round == 0 && j == 0)
				if stats["logit_mismatches"].(int)+stats["cache_mismatches"].(int) > 0 {
					failed = true
				}
				stats["prompt"] = prompt
				stats["round"] = round
				check(json.NewEncoder(os.Stdout).Encode(stats))
			}
		}
		if !checkFull(full, prompt, tokens.I, logits.F, reference) {
			failed = true
		}
	}
	if failed {
		fmt.Fprintln(os.Stderr, "ONNX Runtime FP32 tolerance exceeded")
		os.Exit(1)
	}
}

func stream(model *onnx.Model, prompt int, tokens []int64, logits []float32, state *onnx.Tensor, reuse bool, reference []float32, record bool) map[string]any {
	const vocab = 50257
	shape := state.Shape
	if len(shape) != 7 || shape[0] != len(tokens)-prompt || shape[2] != 2 || shape[3] != 1 || shape[1] != len(model.Outputs)-1 {
		panic("invalid reference cache shape")
	}
	layers, heads, capacity, width := shape[1], shape[4], shape[5], shape[6]
	cache := state.F
	steps := len(tokens) - prompt
	live := len(tokens) - 1
	if steps < 2 || live > capacity || len(logits) != steps*vocab || len(cache) != steps*layers*2*heads*capacity*width {
		panic("invalid fixture sizes")
	}
	run := model.Run
	if reuse {
		run = model.RunWithKVCache
	}
	positions := make([]int64, prompt)
	for i := range positions {
		positions[i] = int64(i)
	}
	feeds := map[string]*onnx.Tensor{"ids": onnx.FromInts(tokens[:prompt], 1, prompt), "pos": onnx.FromInts(positions, 1, prompt), "length": onnx.NewInt(1)}
	past, present := make([]string, layers), make([]string, layers)
	for l := range layers {
		past[l] = fmt.Sprint("past", l)
		present[l] = fmt.Sprint("present", l)
		feeds[past[l]] = onnx.NewFloat(2, 1, heads, capacity, width)
	}
	next, pos := onnx.NewInt(1, 1), onnx.NewInt(1, 1)
	times := make([]int64, 0, steps-1)
	maxLogit, maxCache, maxTV := 0., 0., 0.
	badLogits, badCache := 0, 0
	compare := func(actual, expected []float32, offset int, maximum *float64, bad *int) {
		prior := reference[offset:][:len(actual)]
		if record {
			copy(prior, actual)
		} else if !slices.Equal(prior, actual) {
			panic("Go outputs differ between runs")
		}
		for j, x := range actual {
			y := float64(expected[j])
			diff := math.Abs(float64(x) - y)
			*maximum = math.Max(*maximum, diff)
			if !(diff <= 1e-5+1e-4*math.Abs(y)) {
				*bad++
			}
		}
	}
	var before, after runtime.MemStats
	for i := range steps {
		if i == 1 {
			runtime.ReadMemStats(&before)
		}
		start := time.Now()
		out, err := run(feeds)
		elapsed := time.Since(start)
		check(err)
		if i > 0 {
			times = append(times, elapsed.Nanoseconds())
		}
		for l := range layers {
			v := out[present[l]]
			if v == nil || !slices.Equal(v.Shape, []int{2, 1, heads, capacity, width}) || (v == feeds[past[l]]) != reuse {
				panic("unexpected cache shape or ownership")
			}
			feeds[past[l]] = v
			for h := range 2 * heads {
				offset := ((i*layers+l)*2*heads + h) * capacity * width
				size := (prompt + i) * width
				compare(v.F[h*capacity*width:][:size], cache[offset:][:size], len(logits)+offset, &maxCache, &badCache)
			}
		}
		y := out["logits"].F
		if len(y) != vocab {
			panic("wrong vocabulary size")
		}
		expected := logits[i*vocab:][:vocab]
		compare(y, expected, i*vocab, &maxLogit, &badLogits)
		maxTV = math.Max(maxTV, probabilityDistance(y, expected))
		best := 0
		for k, v := range y {
			if v > y[best] {
				best = k
			}
		}
		if int64(best) != tokens[prompt+i] {
			panic(fmt.Sprintf("step %d got token %d want %d", i, best, tokens[prompt+i]))
		}
		next.I[0] = int64(best)
		pos.I[0] = int64(prompt + i)
		feeds["ids"], feeds["pos"] = next, pos
		feeds["length"].I[0] = pos.I[0]
	}
	runtime.ReadMemStats(&after)
	return map[string]any{
		"logit_mismatches": badLogits, "cache_mismatches": badCache,
		"reuse": reuse, "steps": steps, "ns": times,
		"bytes_per_step":  (after.TotalAlloc - before.TotalAlloc) / uint64(steps-1),
		"max_logit_error": maxLogit, "max_cache_error": maxCache, "max_probability_tv": maxTV,
	}
}

// Recompute prefixes without any past input to isolate cache-related drift.
func checkFull(model *onnx.Model, prompt int, tokens []int64, ort, decoded []float32) bool {
	const vocab = 50257
	positions := make([]int64, len(tokens))
	for i := range positions {
		positions[i] = int64(i)
	}
	var counts [2]int
	var maxima [2]float64
	for length := prompt; length < len(tokens); length++ {
		out, err := model.Run(map[string]*onnx.Tensor{"ids": onnx.FromInts(tokens[:length], 1, length), "pos": onnx.FromInts(positions[:length], 1, length)})
		check(err)
		y := out["logits"].F
		if len(y) != vocab {
			panic("unexpected full output size")
		}
		best := 0
		for j, v := range y {
			if v > y[best] {
				best = j
			}
			offset := (length-prompt)*vocab + j
			for k, ref := range [2]float32{ort[offset], decoded[offset]} {
				diff := math.Abs(float64(v) - float64(ref))
				maxima[k] = math.Max(maxima[k], diff)
				if !(diff <= 1e-5+1e-4*math.Abs(float64(ref))) {
					counts[k]++
				}
			}
		}
		if int64(best) != tokens[length] {
			panic("full-prefix token mismatch")
		}
	}
	check(json.NewEncoder(os.Stdout).Encode(map[string]any{"prompt": prompt, "full_vs_ort_mismatches": counts[0], "full_vs_decode_mismatches": counts[1], "full_vs_ort_max": maxima[0], "full_vs_decode_max": maxima[1]}))
	return counts == [2]int{}
}

// probabilityDistance compares the whole next-token distribution. Unlike
// relative error on logits, this is invariant to a constant score offset.
func probabilityDistance(a, b []float32) float64 {
	peakA, peakB := float64(slices.Max(a)), float64(slices.Max(b))
	var sumA, sumB float64
	for i := range a {
		sumA += math.Exp(float64(a[i]) - peakA)
		sumB += math.Exp(float64(b[i]) - peakB)
	}
	var distance float64
	for i := range a {
		p := math.Exp(float64(a[i])-peakA) / sumA
		q := math.Exp(float64(b[i])-peakB) / sumB
		distance += math.Abs(p - q)
	}
	return distance / 2
}

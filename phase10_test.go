package goonnx

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// TestDecodeLocality replays the same one-token operators in two orders.
// Grouped repetitions are a diagnostic, not an executable decoder schedule.
func TestDecodeLocality(t *testing.T) {
	speech := os.Getenv("GOONNX_SPEECH_DIR")
	if speech == "" {
		t.Skip("set GOONNX_SPEECH_DIR and fetch the demo chat model")
	}
	defer maxThreads.Store(maxThreads.Load())
	SetThreads(1)
	for _, name := range []string{"smol", "transcribe"} {
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile("demo/session/testdata/" + name + "_ref.json")
			if err != nil {
				t.Fatal(err)
			}
			var ref struct {
				Prompt         []int64 `json:"prompt_ids"`
				Greedy, Tokens []int64
			}
			if err = json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			path := "demo/models/fetched/smol/model_q4f16.onnx"
			x := map[string]*Tensor{}
			if name == "transcribe" {
				path = filepath.Join(speech, "decoder.onnx")
				enc, e := LoadFile(filepath.Join(speech, "encoder.onnx"))
				if e != nil {
					t.Fatal(e)
				}
				f, e := ReadNpy("demo/session/testdata/speech_features.npy")
				if e != nil {
					t.Fatal(e)
				}
				cross, e := enc.Run(map[string]*Tensor{"features": f})
				if e != nil {
					t.Fatal(e)
				}
				x["cross_k"], x["cross_v"] = cross["cross_k"], cross["cross_v"]
				ref.Greedy = ref.Tokens
			}
			m, err := LoadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			for _, in := range m.Inputs {
				if strings.HasPrefix(in.Name, "past_") {
					x[in.Name] = NewFloat(1, int(in.Dims[1].Value), 0, int(in.Dims[3].Value))
				}
			}
			set := func(ids []int64, start int) {
				total := start + len(ids)
				x["input_ids"] = FromInts(ids, 1, len(ids))
				if name == "smol" {
					mask, pos := NewInt(1, total), NewInt(1, len(ids))
					for i := range mask.I {
						mask.I[i] = 1
					}
					for i := range pos.I {
						pos.I[i] = int64(start + i)
					}
					x["attention_mask"], x["position_ids"] = mask, pos
				} else {
					x["seqlens_k"] = FromInts([]int64{int64(total - 1)}, 1)
					x["total_seq_len"] = FromInts([]int64{int64(total)})
				}
			}
			check := func(y map[string]*Tensor, want int64) {
				logits := y["logits"]
				v := logits.F[len(logits.F)-logits.Shape[len(logits.Shape)-1]:]
				if int64(slices.Index(v, slices.Max(v))) != want {
					t.Fatalf("expected greedy token %d", want)
				}
			}
			set(ref.Prompt, 0)
			out, err := m.Run(x)
			if err != nil {
				t.Fatal(err)
			}
			check(out, ref.Greedy[0])
			advance := func(out map[string]*Tensor) {
				for key := range x {
					if strings.HasPrefix(key, "past_") {
						present := strings.Replace(key, "past_key_values", "present", 1)
						if name == "transcribe" {
							present = strings.Replace(key, "past", "present", 1)
						}
						x[key] = out[present]
					}
				}
			}
			if os.Getenv("GOONNX_DECODE_REPLAY") == "1" {
				digest := sha256.New()
				hashFloats := func(data []float32) {
					buf := make([]byte, 0, len(data)*4)
					for _, v := range data {
						buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
					}
					digest.Write(buf)
				}
				hashFloats(out["logits"].F)
				var durations []int64
				for step := 1; step < len(ref.Greedy); step++ {
					advance(out)
					set(ref.Greedy[step-1:step], len(ref.Prompt)+step-1)
					begin := time.Now()
					out, err = m.Run(x)
					durations = append(durations, time.Since(begin).Nanoseconds())
					if err != nil {
						t.Fatal(err)
					}
					check(out, ref.Greedy[step])
					hashFloats(out["logits"].F)
				}
				for _, key := range slices.Sorted(maps.Keys(out)) {
					if strings.HasPrefix(key, "present") {
						hashFloats(out[key].F)
					}
				}
				raw, _ := json.Marshal(durations)
				t.Logf("decode,%s,%x,%s", name, digest.Sum(nil), raw)
				return
			}
			advance(out)
			set(ref.Greedy[:1], len(ref.Prompt))
			type call struct {
				n    *node
				in   []*Tensor
				want []float32
			}
			var calls []call
			bytes := 0
			y, err := m.execute(x, nil, func(i int, in, out []*Tensor) {
				n := m.nodes[i]
				if n.opType != "MatMulNBits" {
					return
				}
				w, ok := n.aux.([]byte)
				if !ok || len(in[0].F) != int(n.attrInt("K", 0)) {
					t.Fatal("expected packed one-row input")
				}
				bytes += len(w)
				args := slices.Clone(in)
				args[0] = in[0].Clone()
				for j, v := range args[1:] {
					if v != nil && m.consts[n.inputs[j+1]] != v {
						args[j+1] = v.Clone()
					}
				}
				calls = append(calls, call{n, args, slices.Clone(out[0].F)})
			}, false)
			if err != nil {
				t.Fatal(err)
			}
			check(y, ref.Greedy[1])
			if len(calls) == 0 {
				t.Fatal("missing packed projections")
			}
			const repeats = 4
			run := func(index int, verify bool) {
				c := calls[index]
				o, e := c.n.fn(c.n, c.in)
				if e != nil {
					t.Fatal(e)
				}
				if verify && !slices.Equal(o[0].F, c.want) {
					t.Fatalf("projection %d differs", index)
				}
				putFloats(o[0].F)
			}
			for i := range calls {
				run(i, true)
			}
			for round := 0; round < 6; round++ {
				prof := Profile{}
				begin := time.Now()
				y, e := m.RunProfile(x, prof)
				total := time.Since(begin)
				if e != nil {
					t.Fatal(e)
				}
				check(y, ref.Greedy[1])
				var elapsed [2]int64
				for j := 0; j < 2; j++ {
					mode := (round + j) % 2
					start := time.Now()
					for i := 0; i < len(calls)*repeats; i++ {
						index := i % len(calls)
						if mode == 1 {
							index = i / repeats
						}
						run(index, false)
					}
					elapsed[mode] = time.Since(start).Nanoseconds()
				}
				// Touch one byte per cache line of the same packed weights.
				var sum uint64
				start := time.Now()
				for r := 0; r < repeats; r++ {
					for _, c := range calls {
						w := c.n.aux.([]byte)
						for i := 0; i < len(w); i += 64 {
							sum += uint64(w[i])
						}
					}
				}
				scan := time.Since(start)
				if sum == 0 {
					t.Fatal("empty weight scan")
				}
				t.Logf("locality,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d", name, round, len(calls), bytes, repeats, total.Nanoseconds(), prof["MatMulNBits"].Nanoseconds(), elapsed[0], elapsed[1], scan.Nanoseconds())
			}
		})
	}
}

package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Round finite FP32 to nearest BF16, breaking ties toward even.
func cacheBits(x float32) uint16 {
	bits := math.Float32bits(x)
	if bits&0x7fffffff > 0x7f800000 {
		return uint16(bits>>16) | 0x40
	}
	return uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
}

func TestCacheBits(t *testing.T) {
	for bits, want := range map[uint32]uint16{0: 0, 0x80000000: 0x8000, 0x3f808000: 0x3f80, 0x3f818000: 0x3f82, 0xbf808001: 0xbf81, 0x7f800000: 0x7f80, 0x7f800001: 0x7fc0} {
		if got := cacheBits(math.Float32frombits(bits)); got != want {
			t.Fatalf("%x: %x want %x", bits, got, want)
		}
	}
}

// This pilot compresses retained tensors between calls. The graph still
// consumes and returns FP32, so transient memory includes both formats.
type streamCache struct {
	full   [60]*onnx.Tensor
	small  [60][]uint16
	length int
}

func (s *streamCache) step(t *testing.T, model *onnx.Model, ids []int64, compact bool) ([]float32, int) {
	t.Helper()
	n := len(ids)
	pos := make([]int64, n)
	for i := range pos {
		pos[i] = int64(s.length + i)
	}
	feeds := map[string]*onnx.Tensor{"ids": onnx.FromInts(ids, 1, n), "pos": onnx.FromInts(pos, 1, n)}
	for i, x := range s.full {
		if compact || s.length == 0 {
			x = onnx.NewFloat(1, 3, s.length, 64)
			for j, b := range s.small[i] {
				x.F[j] = math.Float32frombits(uint32(b) << 16)
			}
		}
		feeds[fmt.Sprint("past", i)] = x
	}
	out, err := model.Run(feeds)
	if err != nil {
		t.Fatal(err)
	}
	s.length += n
	bytes := 0
	for i := range s.full {
		x := out[fmt.Sprint("present", i)]
		if x == nil || !slices.Equal(x.Shape, []int{1, 3, s.length, 64}) {
			t.Fatal("unexpected cache shape")
		}
		if compact {
			b := make([]uint16, len(x.F))
			for j, v := range x.F {
				b[j] = cacheBits(v)
			}
			s.small[i] = b
			bytes += 2 * len(b)
		} else {
			s.full[i] = x
			bytes += 4 * len(x.F)
		}
	}
	return out["logits"].F, bytes
}

func TestBF16CacheStudy(t *testing.T) {
	root := os.Getenv("GOONNX_BF16_STUDY")
	if root == "" {
		t.Skip("set GOONNX_BF16_STUDY to the SmolLM2 fixture directory")
	}
	m, err := onnx.LoadFile(filepath.Join(root, "cached.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	for _, prompt := range []int{4, 64} {
		tokens, err := onnx.ReadNpy(filepath.Join(root, fmt.Sprintf("tokens%d.npy", prompt)))
		if err != nil {
			t.Fatal(err)
		}
		var streams [2]streamCache
		start := 0
		for step := range 8 {
			end := prompt + step
			var logits [2][]float32
			var elapsed [2]int64
			var sizes [2]int
			for j := range 2 {
				mode := (j + step) % 2
				now := time.Now()
				logits[mode], sizes[mode] = streams[mode].step(t, m, tokens.I[start:end], mode == 1)
				elapsed[mode] = time.Since(now).Nanoseconds()
			}
			var c comparison
			c.add(logits[1], logits[0])
			if math.IsNaN(c.MaxTV) || math.IsInf(c.MaxError, 0) || sizes[0] != sizes[1]*2 || step == 0 && c.MaxError != 0 {
				t.Fatal("invalid replay")
			}
			var top [2]int
			for mode, x := range logits {
				top[mode] = slices.Index(x, slices.Max(x))
			}
			if top[0] != int(tokens.I[end]) {
				t.Fatal("unexpected FP32 choice")
			}
			t.Logf("cache,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g", prompt, step, sizes[0], sizes[1], elapsed[0], elapsed[1], top[0], top[1], c.Violations, c.MaxError, c.MaxTV)
			start = end
		}
	}
}

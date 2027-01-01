package goonnx

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
)

func BenchmarkExternalInitializers(b *testing.B) {
	const elements = 1 << 16
	for _, typ := range []int{dtFloat, dtUint8} {
		width := 1
		if typ == dtFloat {
			width = 4
		}
		b.Run(map[int]string{dtFloat: "fp32", dtUint8: "uint8"}[typ], func(b *testing.B) {
			dir := b.TempDir()
			const count = 8
			if err := os.WriteFile(filepath.Join(dir, "weights"), make([]byte, count*elements*width), 0600); err != nil {
				b.Fatal(err)
			}
			var tensors [count]tensorProto
			for i := range tensors {
				tensors[i] = tensorProto{Name: strconv.Itoa(i), Dims: []int64{elements}, DataType: int64(typ), DataLoc: 1, External: map[string]string{"location": "weights", "offset": strconv.Itoa(i * elements * width), "length": strconv.Itoa(elements * width)}}
			}
			b.ReportAllocs()
			b.SetBytes(count * elements * int64(width))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				m := Model{consts: map[string]*Tensor{}}
				for j := range tensors {
					tp := &tensors[j]
					t, err := tp.toTensor(extSource{dir: dir})
					if err != nil {
						b.Fatal(err)
					}
					m.addInitializer(tp, t)
				}
			}
		})
	}
}

func TestExternalRange(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "weights"), []byte{9, 8, 255, 1, 7}, 0600); err != nil {
		t.Fatal(err)
	}
	for _, length := range []string{"", "0", "2", "3"} {
		tp := tensorProto{DataType: dtInt8, DataLoc: 1, Dims: []int64{2}, External: map[string]string{"location": "weights", "offset": "2"}}
		if length != "" {
			tp.External["length"] = length
		}
		got, err := tp.toTensor(extSource{dir: dir})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.I, []int64{-1, 1}) {
			t.Fatalf("length %q got %v", length, got.I)
		}
	}
	for _, tc := range []struct {
		offset, length string
		dims           []int64
	}{
		{"-1", "2", []int64{2}}, {"2x", "2", []int64{2}}, {"2", "-1", []int64{2}},
		{"2", "1", []int64{2}}, {"2", "4", []int64{2}}, {"4", "0", []int64{2}},
		{"9223372036854775807", "2", []int64{2}}, {"1", "2", []int64{-1}},
		{"0", "0", []int64{math.MaxInt64, 2}}, {"0", "0", []int64{math.MaxInt64}},
	} {
		tp := tensorProto{DataType: dtUint8, DataLoc: 1, Dims: tc.dims, External: map[string]string{"location": "weights", "offset": tc.offset, "length": tc.length}}
		if _, err := tp.toTensor(extSource{dir: dir}); err == nil {
			t.Fatalf("accepted %+v", tc)
		}
	}
}

func TestExternalHashCompatibility(t *testing.T) {
	for _, v := range []*Tensor{benchTensor(1027), NewInt(515)} {
		for i := range v.I {
			v.I[i] = int64(i) - 257
		}
		if len(v.F) > 0 {
			v.F[0] = math.Float32frombits(0x7fc00003)
		}
		m := Model{consts: map[string]*Tensor{}, source: sha256.Sum256([]byte("model"))}
		h := sha256.New()
		h.Write(m.source[:])
		for _, data := range []any{v.F, v.I} {
			if err := binary.Write(h, binary.LittleEndian, data); err != nil {
				t.Fatal(err)
			}
		}
		m.addInitializer(&tensorProto{DataLoc: 1}, v)
		if !slices.Equal(m.source[:], h.Sum(nil)) {
			t.Fatal("external tuning key changed")
		}
	}
}

func TestExternalLocation(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "model")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(parent, "weight"), []byte{1}, 0600); err != nil {
		t.Fatal(err)
	}
	tp := tensorProto{DataType: dtUint8, DataLoc: 1, External: map[string]string{"location": "../weight"}}
	if _, err := tp.toTensor(extSource{dir: dir}); err == nil {
		t.Fatal("external weight escaped model directory")
	}
}

// Models loaded from memory (the browser) take their external data from
// Options.ExternalData instead of files.
func TestExternalInMemory(t *testing.T) {
	data := make([]byte, 4+8)
	binary.LittleEndian.PutUint32(data[4:], math.Float32bits(1.5))
	binary.LittleEndian.PutUint32(data[8:], math.Float32bits(-2))
	src := extSource{mem: map[string][]byte{"w.data": data}}
	tp := tensorProto{Name: "w", Dims: []int64{2}, DataType: dtFloat, DataLoc: 1, External: map[string]string{"location": "w.data", "offset": "4", "length": "8"}}
	got, err := tp.toTensor(src)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.F, []float32{1.5, -2}) {
		t.Fatalf("got %v", got.F)
	}
	tp.External["offset"] = "8"
	if _, err := tp.toTensor(src); err == nil {
		t.Fatal("range past the end was accepted")
	}
	tp.External["location"] = "other.data"
	if _, err := tp.toTensor(src); err == nil {
		t.Fatal("missing in-memory file was accepted")
	}
}

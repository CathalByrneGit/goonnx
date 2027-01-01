package session

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"math/rand"
	"sort"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/goonnx/internal/imagein"
)

const (
	maxModelBytes = 150 << 20 // per file
	maxInputElems = 64 << 20  // per input
)

// IO describes a model input or output.
type IO struct {
	Name  string   `json:"name"`
	Type  string   `json:"type"`
	Shape []string `json:"shape"` // as declared: numbers, names or "?"
	Dims  []int    `json:"dims"`  // -1 where the size is not fixed
}

// OpCount is how often an operator appears in the model.
type OpCount struct {
	Op    string `json:"op"`
	Count int    `json:"count"`
}

// KV is one metadata entry.
type KV struct {
	Key   string `json:"key"`
	Value string `json:"value"`
}

// Opset is one operator set the model imports.
type Opset struct {
	Domain  string `json:"domain"`
	Version int64  `json:"version"`
}

// ModelReport is what `goonnx info` prints, for the page.
type ModelReport struct {
	Producer    string    `json:"producer"`
	IRVersion   int64     `json:"irVersion"`
	Opsets      []Opset   `json:"opsets"`
	Params      int       `json:"params"`
	Inputs      []IO      `json:"inputs"`
	Outputs     []IO      `json:"outputs"`
	Ops         []OpCount `json:"ops"` // most used first
	Unsupported []string  `json:"unsupported"`
	Supported   bool      `json:"supported"`
	Metadata    []KV      `json:"metadata"`
}

// InputSpec says how to fill one input.
type InputSpec struct {
	Kind  string `json:"kind"`  // random, zeros, image or npy
	Shape []int  `json:"shape"` // random and zeros; empty uses the model's, unknown sizes as 1
	Data  []byte `json:"-"`     // image: RGBA; npy: the file
	W     int    `json:"w"`     // image size
	H     int    `json:"h"`
	Norm  string `json:"norm"` // image only
	BGR   bool   `json:"bgr"`  // image only
}

// OutputSummary describes one output of a run.
type OutputSummary struct {
	Name  string    `json:"name"`
	Type  string    `json:"type"`
	Shape []int     `json:"shape"`
	First []float64 `json:"first"` // up to 8 values
}

// OpTime is the total time spent in one operator type.
type OpTime struct {
	Op     string  `json:"op"`
	Millis float64 `json:"ms"`
}

// RunResult describes a run of the visitor's model.
type RunResult struct {
	Outputs []OutputSummary `json:"outputs"`
	Millis  float64         `json:"ms"`
	Ops     []OpTime        `json:"ops"` // longest first
}

// LoadModel inspects a visitor's model. A model goonnx can't run still gets
// its full report, with Supported false; RunModel then refuses.
func (s *Session) LoadModel(model []byte) (rep ModelReport, err error) {
	defer guard(&err)
	s.own, s.ownInfo, s.outputs = nil, nil, nil
	if len(model) > maxModelBytes {
		return rep, errors.New("This file is larger than 150 MB, the limit in this demo.")
	}
	if len(model) == 0 {
		return rep, errors.New("The file is empty.")
	}
	mi, err := onnx.Inspect(model)
	if err != nil || (len(mi.Inputs) == 0 && len(mi.Outputs) == 0 && len(mi.OpCounts) == 0) {
		return rep, errors.New("This file is not an ONNX model goonnx can read. It may be another kind of file, or cut off.")
	}
	rep = report(mi)
	if rep.Supported {
		m, err := load(model)
		if err != nil {
			return rep, err
		}
		s.own = m
	}
	s.ownInfo = mi
	return rep, nil
}

func report(mi *onnx.ModelInfo) ModelReport {
	rep := ModelReport{
		Producer:    mi.Producer,
		IRVersion:   mi.IRVersion,
		Params:      mi.Params,
		Supported:   mi.Supported(),
		Opsets:      []Opset{},
		Inputs:      ios(mi.Inputs),
		Outputs:     ios(mi.Outputs),
		Ops:         []OpCount{},
		Unsupported: append([]string{}, mi.Unsupported...),
		Metadata:    []KV{},
	}
	for d, v := range mi.Opsets {
		rep.Opsets = append(rep.Opsets, Opset{d, v})
	}
	sort.Slice(rep.Opsets, func(i, j int) bool { return rep.Opsets[i].Domain < rep.Opsets[j].Domain })
	for op, n := range mi.OpCounts {
		rep.Ops = append(rep.Ops, OpCount{op, n})
	}
	sort.Slice(rep.Ops, func(i, j int) bool {
		a, b := rep.Ops[i], rep.Ops[j]
		return a.Count > b.Count || a.Count == b.Count && a.Op < b.Op
	})
	for k, v := range mi.Metadata {
		rep.Metadata = append(rep.Metadata, KV{k, v})
	}
	sort.Slice(rep.Metadata, func(i, j int) bool { return rep.Metadata[i].Key < rep.Metadata[j].Key })
	return rep
}

func ios(in []onnx.IOInfo) []IO {
	out := []IO{}
	for _, io := range in {
		x := IO{Name: io.Name, Type: onnx.ElemTypeName(io.ElemType), Shape: []string{}, Dims: []int{}}
		for _, d := range io.Dims {
			switch {
			case d.Param != "":
				x.Shape = append(x.Shape, d.Param)
				x.Dims = append(x.Dims, -1)
			case d.Value > 0:
				x.Shape = append(x.Shape, fmt.Sprint(d.Value))
				x.Dims = append(x.Dims, int(d.Value))
			default:
				x.Shape = append(x.Shape, "?")
				x.Dims = append(x.Dims, -1)
			}
		}
		out = append(out, x)
	}
	return out
}

// RunModel runs the visitor's model. Inputs with no spec get random values
// in the model's declared shape.
func (s *Session) RunModel(in map[string]InputSpec) (res RunResult, err error) {
	defer guard(&err)
	if s.ownInfo == nil {
		return res, errors.New("Choose a model first.")
	}
	if s.own == nil {
		return res, errors.New("goonnx doesn't support every operator in this model, so it can't run it.")
	}
	rng := rand.New(rand.NewSource(1))
	feeds := map[string]*onnx.Tensor{}
	for _, info := range s.own.Inputs {
		spec, ok := in[info.Name]
		if !ok {
			spec = InputSpec{Kind: "random"}
		}
		t, err := makeInput(info, spec, rng)
		if err != nil {
			return res, fmt.Errorf("Input %s: %v", info.Name, err)
		}
		feeds[info.Name] = t
	}
	prof := onnx.Profile{}
	start := time.Now()
	out, err := s.own.RunProfile(feeds, prof)
	if err != nil {
		return res, fmt.Errorf("goonnx could not run this model: %v.", err)
	}
	res.Millis = float64(time.Since(start).Microseconds()) / 1000
	res.Outputs = []OutputSummary{}
	for _, o := range s.own.Outputs {
		t := out[o.Name]
		if t == nil {
			continue
		}
		sum := OutputSummary{Name: o.Name, Type: t.DType.String(), Shape: append([]int{}, t.Shape...), First: []float64{}}
		for i := 0; i < min(8, t.Len()); i++ {
			if t.DType == onnx.Float32 {
				sum.First = append(sum.First, float64(t.F[i]))
			} else {
				sum.First = append(sum.First, float64(t.I[i]))
			}
		}
		res.Outputs = append(res.Outputs, sum)
	}
	res.Ops = []OpTime{}
	for op, d := range prof {
		res.Ops = append(res.Ops, OpTime{op, float64(d.Microseconds()) / 1000})
	}
	sort.Slice(res.Ops, func(i, j int) bool {
		a, b := res.Ops[i], res.Ops[j]
		return a.Millis > b.Millis || a.Millis == b.Millis && a.Op < b.Op
	})
	s.outputs = out
	return res, nil
}

// Output returns one output of the last run as a .npy file.
func (s *Session) Output(name string) (b []byte, err error) {
	defer guard(&err)
	t := s.outputs[name]
	if t == nil {
		return nil, fmt.Errorf("There is no output called %q.", name)
	}
	var buf bytes.Buffer
	if err := onnx.EncodeNpy(&buf, t); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// shapeFor resolves an input's shape: the spec's, or the model's with
// unknown sizes as 1. It refuses sizes below 1 and more than
// maxInputElems elements, before anything is allocated.
func shapeFor(info onnx.IOInfo, want []int) ([]int, error) {
	shape := append([]int(nil), want...)
	if len(shape) == 0 {
		for _, d := range info.Dims {
			if d.Param == "" && d.Value > 0 {
				shape = append(shape, int(d.Value))
			} else {
				shape = append(shape, 1)
			}
		}
	}
	return shape, checkShape(shape)
}

func checkShape(shape []int) error {
	n := 1
	for _, d := range shape {
		if d < 1 {
			return fmt.Errorf("size %d in shape %v is not allowed; every size must be at least 1.", d, shape)
		}
		if n > maxInputElems/d {
			return fmt.Errorf("shape %v is too large: this demo allows %d million values per input.", shape, maxInputElems>>20)
		}
		n *= d
	}
	return nil
}

func makeInput(info onnx.IOInfo, spec InputSpec, rng *rand.Rand) (*onnx.Tensor, error) {
	kind := kindOf(info.ElemType)
	switch spec.Kind {
	case "random", "zeros":
		shape, err := shapeFor(info, spec.Shape)
		if err != nil {
			return nil, err
		}
		var t *onnx.Tensor
		if kind == onnx.Float32 {
			t = onnx.NewFloat(shape...)
		} else {
			t = onnx.NewInt(shape...)
			t.DType = kind
		}
		if spec.Kind == "random" {
			for i := range t.F {
				t.F[i] = rng.Float32()
			}
			for i := range t.I {
				if kind == onnx.Bool {
					t.I[i] = rng.Int63n(2)
				} else {
					t.I[i] = rng.Int63n(10)
				}
			}
		}
		return t, nil
	case "npy":
		t, err := onnx.DecodeNpy(bytes.NewReader(spec.Data))
		if err != nil {
			return nil, fmt.Errorf("the .npy file could not be read (%v).", err)
		}
		if err := checkShape(t.Shape); err != nil {
			return nil, err
		}
		if t.DType != kind {
			return nil, fmt.Errorf("the .npy file holds %s values, but the model wants %s.", t.DType, onnx.ElemTypeName(info.ElemType))
		}
		return t, nil
	case "image":
		return imageInput(info, spec)
	}
	return nil, fmt.Errorf("unknown kind of input %q.", spec.Kind)
}

// imageInput fills an [N,3,H,W] input from RGBA pixels, resized smoothly.
// Sizes the model leaves open take the image's own.
func imageInput(info onnx.IOInfo, spec InputSpec) (*onnx.Tensor, error) {
	d := info.Dims
	if len(d) != 4 || (d[1].Value != 3 && d[1].Param == "") || kindOf(info.ElemType) != onnx.Float32 {
		return nil, errors.New("an image can only fill a float input shaped [N,3,H,W].")
	}
	if spec.W <= 0 || spec.H <= 0 || len(spec.Data) != spec.W*spec.H*4 {
		return nil, fmt.Errorf("the image has %d bytes for %dx%d pixels.", len(spec.Data), spec.W, spec.H)
	}
	size := func(d onnx.Dim, own int) int {
		if d.Param == "" && d.Value > 0 {
			return int(d.Value)
		}
		return own
	}
	n, h, w := size(d[0], 1), size(d[2], spec.H), size(d[3], spec.W)
	if err := checkShape([]int{n, 3, h, w}); err != nil {
		return nil, err
	}
	img := &image.NRGBA{Pix: spec.Data, Stride: spec.W * 4, Rect: image.Rect(0, 0, spec.W, spec.H)}
	one, err := imagein.Tensor(img, imagein.Options{Width: w, Height: h, Norm: spec.Norm, BGR: spec.BGR, Smooth: true})
	if err != nil {
		return nil, err
	}
	if n == 1 {
		return one, nil
	}
	t := onnx.NewFloat(n, 3, h, w)
	for i := 0; i < n; i++ {
		copy(t.F[i*len(one.F):], one.F)
	}
	return t, nil
}

// kindOf maps an ONNX element type to the runtime's storage type.
func kindOf(elem int64) onnx.DType {
	switch onnx.ElemTypeName(elem) {
	case "float32", "float16", "bfloat16", "float64":
		return onnx.Float32
	case "bool":
		return onnx.Bool
	}
	return onnx.Int64
}

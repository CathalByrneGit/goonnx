// Command goonnx runs ONNX models with a pure-Go runtime: no cgo, no shared libraries.
package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
)

const usage = `goonnx - pure-Go ONNX runtime

Usage:
  goonnx info  <model.onnx>                     show inputs/outputs/operators and compatibility
  goonnx check <model.onnx>                     exit 0 if every operator is supported
  goonnx run   <model.onnx> [flags]             run inference
      -i name=file.npy | name=image.png | name=random:1x3x224x224 | name=zeros:1x3x224x224
      -o dir          write outputs as .npy (default: print summary only)
      -norm imagenet|unit|signed   normalisation for image inputs (default unit = x/255)
      -bgr            feed image channels as BGR
      -profile        print per-operator timing
  goonnx bench <model.onnx> -i ... [-n 10]      time repeated runs
  goonnx tune  <model.onnx> -i ... [-n 3]       benchmark kernels and write a new plan
      -plan path      tune writes a JSON plan, run and bench read it
  goonnx ops                                    list supported operators
  goonnx version

Global flags (before the command): -threads N
`

func main() {
	threads := flag.Int("threads", 0, "intra-op threads (default: all CPUs)")
	flag.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	flag.Parse()
	onnx.SetThreads(*threads)
	args := flag.Args()
	if len(args) == 0 {
		flag.Usage()
		os.Exit(2)
	}
	var err error
	switch args[0] {
	case "info":
		err = cmdInfo(args[1:])
	case "check":
		err = cmdCheck(args[1:])
	case "run":
		err = cmdRun(args[1:], "run", *threads)
	case "bench", "tune":
		err = cmdRun(args[1:], args[0], *threads)
	case "ops":
		for _, op := range onnx.SupportedOps() {
			fmt.Println(op)
		}
	case "version":
		fmt.Printf("goonnx %s (%s/%s, gemm kernel: %s)\n", onnx.Version, runtime.GOOS, runtime.GOARCH, onnx.SIMD())
	default:
		flag.Usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func needModel(args []string) (string, []string, error) {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return "", nil, fmt.Errorf("missing model path")
	}
	return args[0], args[1:], nil
}

func cmdInfo(args []string) error {
	path, _, err := needModel(args)
	if err != nil {
		return err
	}
	mi, err := onnx.InspectFile(path)
	if err != nil {
		return err
	}
	fmt.Printf("model:     %s\nproducer:  %s\nir:        %d\nopsets:    %v\nparams:    %d\n", path, mi.Producer, mi.IRVersion, mi.Opsets, mi.Params)
	keys := make([]string, 0, len(mi.Metadata))
	for k := range mi.Metadata {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := strings.ReplaceAll(mi.Metadata[k], "\n", "⏎")
		if r := []rune(v); len(r) > 60 {
			v = string(r[:60]) + fmt.Sprintf("… (%d chars)", len(r))
		}
		fmt.Printf("meta:      %s = %s\n", k, v)
	}
	fmt.Println("inputs:")
	for _, in := range mi.Inputs {
		fmt.Printf("  %-24s %-8s %s\n", in.Name, onnx.ElemTypeName(in.ElemType), in.ShapeString())
	}
	fmt.Println("outputs:")
	for _, o := range mi.Outputs {
		fmt.Printf("  %-24s %-8s %s\n", o.Name, onnx.ElemTypeName(o.ElemType), o.ShapeString())
	}
	type kv struct {
		k string
		v int
	}
	var ops []kv
	for k, v := range mi.OpCounts {
		ops = append(ops, kv{k, v})
	}
	sort.Slice(ops, func(i, j int) bool { return ops[i].v > ops[j].v || ops[i].v == ops[j].v && ops[i].k < ops[j].k })
	fmt.Println("operators:")
	for _, o := range ops {
		fmt.Printf("  %-24s %d\n", o.k, o.v)
	}
	if mi.Supported() {
		fmt.Println("compatible: yes")
	} else {
		fmt.Printf("compatible: no (unsupported: %s)\n", strings.Join(mi.Unsupported, ", "))
	}
	return nil
}

func cmdCheck(args []string) error {
	path, _, err := needModel(args)
	if err != nil {
		return err
	}
	mi, err := onnx.InspectFile(path)
	if err != nil {
		return err
	}
	if !mi.Supported() {
		return fmt.Errorf("unsupported operators: %s", strings.Join(mi.Unsupported, ", "))
	}
	fmt.Println("ok")
	return nil
}

type multi []string

func (m *multi) String() string     { return strings.Join(*m, ",") }
func (m *multi) Set(s string) error { *m = append(*m, s); return nil }

func cmdRun(args []string, command string, workers int) error {
	bench := command == "bench"
	path, rest, err := needModel(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	var inputs multi
	fs.Var(&inputs, "i", "input spec (repeatable)")
	outDir := fs.String("o", "", "output directory for .npy files")
	norm := fs.String("norm", "unit", "image normalisation: unit|imagenet|signed")
	bgr := fs.Bool("bgr", false, "BGR channel order for images")
	prof := fs.Bool("profile", false, "per-operator timing")
	defaultRuns := 10
	if command == "tune" {
		defaultRuns = 3
	}
	plan := fs.String("plan", "", "tuning JSON (write with tune, read with run or bench)")
	n := fs.Int("n", defaultRuns, "benchmark or tuning iterations")
	fs.Parse(rest)

	t0 := time.Now()
	m, err := onnx.LoadFile(path)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %v (%d nodes after optimisation, kernel %s)\n", time.Since(t0).Round(time.Millisecond), m.NodeCount(), onnx.SIMD())
	feeds := map[string]*onnx.Tensor{}
	for _, spec := range inputs {
		name, val, ok := strings.Cut(spec, "=")
		if !ok {
			if len(m.Inputs) != 1 {
				return fmt.Errorf("input %q: use name=value (model has %d inputs)", spec, len(m.Inputs))
			}
			name, val = m.Inputs[0].Name, spec
		}
		var info *onnx.IOInfo
		for i := range m.Inputs {
			if m.Inputs[i].Name == name {
				info = &m.Inputs[i]
			}
		}
		if info == nil {
			return fmt.Errorf("model has no input %q", name)
		}
		t, err := makeInput(val, *info, *norm, *bgr)
		if err != nil {
			return fmt.Errorf("input %s: %w", name, err)
		}
		feeds[name] = t
	}
	for _, in := range m.Inputs {
		if _, ok := feeds[in.Name]; !ok {
			return fmt.Errorf("missing input %s %s (pass -i %s=...)", in.Name, in.ShapeString(), in.Name)
		}
	}
	if command == "tune" {
		if *plan == "" {
			*plan = path + ".goonnx.json"
		}
		return tuneModel(m, feeds, *n, workers, *plan)
	}
	if *plan != "" {
		m, err = applyPlan(m, feeds, workers, *plan)
		if err != nil {
			return err
		}
	}
	if bench && *n < 1 {
		return fmt.Errorf("-n must be positive")
	}
	iters := 1
	if bench {
		iters = *n
		m.Run(feeds) // warm-up
	}
	var profile onnx.Profile
	if *prof {
		profile = onnx.Profile{}
	}
	var outs map[string]*onnx.Tensor
	var times []time.Duration
	for i := 0; i < iters; i++ {
		start := time.Now()
		outs, err = m.RunProfile(feeds, profile)
		if err != nil {
			return err
		}
		times = append(times, time.Since(start))
	}
	if bench {
		sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
		var sum time.Duration
		for _, t := range times {
			sum += t
		}
		fmt.Printf("runs: %d  min: %v  median: %v  mean: %v\n", iters, times[0].Round(time.Microsecond), times[len(times)/2].Round(time.Microsecond), (sum / time.Duration(iters)).Round(time.Microsecond))
	} else {
		fmt.Fprintf(os.Stderr, "inference: %v\n", times[0].Round(time.Microsecond))
	}
	for _, o := range m.Outputs {
		t := outs[o.Name]
		fmt.Printf("%s: %s\n", o.Name, t)
		if *outDir != "" {
			os.MkdirAll(*outDir, 0o755)
			p := filepath.Join(*outDir, sanitize(o.Name)+".npy")
			if err := onnx.WriteNpy(p, t); err != nil {
				return err
			}
			fmt.Fprintf(os.Stderr, "  wrote %s\n", p)
		}
	}
	if profile != nil {
		type kv struct {
			k string
			v time.Duration
		}
		var s []kv
		for k, v := range profile {
			s = append(s, kv{k, v})
		}
		sort.Slice(s, func(i, j int) bool { return s[i].v > s[j].v })
		fmt.Println("profile:")
		for _, e := range s {
			fmt.Printf("  %-22s %v\n", e.k, (e.v / time.Duration(iters)).Round(time.Microsecond))
		}
	}
	return nil
}

func sanitize(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == '\\' || r == ':' || r == ' ' {
			return '_'
		}
		return r
	}, s)
}

func parseShape(s string, info onnx.IOInfo) ([]int, error) {
	if s == "" { // from model, symbolic dims = 1
		var shape []int
		for _, d := range info.Dims {
			if d.Value > 0 {
				shape = append(shape, int(d.Value))
			} else {
				shape = append(shape, 1)
			}
		}
		return shape, nil
	}
	var shape []int
	for _, p := range strings.Split(s, "x") {
		v, err := strconv.Atoi(p)
		if err != nil {
			return nil, fmt.Errorf("bad shape %q", s)
		}
		shape = append(shape, v)
	}
	return shape, nil
}

func makeInput(val string, info onnx.IOInfo, norm string, bgr bool) (*onnx.Tensor, error) {
	isInt := info.ElemType == 7 || info.ElemType == 6 || info.ElemType == 2 || info.ElemType == 3
	switch {
	case strings.HasPrefix(val, "random:"), val == "random", strings.HasPrefix(val, "zeros:"), val == "zeros":
		kind, shp, _ := strings.Cut(val, ":")
		shape, err := parseShape(shp, info)
		if err != nil {
			return nil, err
		}
		if isInt {
			t := onnx.NewInt(shape...)
			return t, nil
		}
		t := onnx.NewFloat(shape...)
		if kind == "random" {
			r := rand.New(rand.NewSource(1))
			for i := range t.F {
				t.F[i] = float32(r.NormFloat64())
			}
		}
		return t, nil
	case strings.HasSuffix(val, ".npy"):
		return onnx.ReadNpy(val)
	default:
		return imageInput(val, info, norm, bgr)
	}
}

func imageInput(path string, info onnx.IOInfo, norm string, bgr bool) (*onnx.Tensor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	h, w := b.Dy(), b.Dx()
	if len(info.Dims) == 4 && info.Dims[2].Value > 0 && info.Dims[3].Value > 0 {
		h, w = int(info.Dims[2].Value), int(info.Dims[3].Value)
	}
	mean, std := [3]float32{0, 0, 0}, [3]float32{1, 1, 1}
	switch norm {
	case "imagenet":
		mean, std = [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}
	case "signed":
		mean, std = [3]float32{0.5, 0.5, 0.5}, [3]float32{0.5, 0.5, 0.5}
	}
	t := onnx.NewFloat(1, 3, h, w)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ { // nearest-neighbour resize
			sx := b.Min.X + x*b.Dx()/w
			sy := b.Min.Y + y*b.Dy()/h
			r, g, bb, _ := img.At(sx, sy).RGBA()
			px := [3]float32{float32(r>>8) / 255, float32(g>>8) / 255, float32(bb>>8) / 255}
			if bgr {
				px[0], px[2] = px[2], px[0]
			}
			for c := 0; c < 3; c++ {
				t.F[c*h*w+y*w+x] = (px[c] - mean[c]) / std[c]
			}
		}
	}
	return t, nil
}

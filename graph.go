package goonnx

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unsafe"
)

// IOInfo describes a graph input or output as declared by the model.
type IOInfo struct {
	Name     string
	ElemType int64
	Dims     []Dim
}

func (io IOInfo) ShapeString() string {
	parts := make([]string, len(io.Dims))
	for i, d := range io.Dims {
		if d.Param != "" {
			parts[i] = d.Param
		} else if d.Value == 0 {
			parts[i] = "?"
		} else {
			parts[i] = fmt.Sprint(d.Value)
		}
	}
	return "[" + strings.Join(parts, ",") + "]"
}

type node struct {
	name    string
	opType  string
	domain  string
	inputs  []string
	outputs []string
	attrs   map[string]*attrProto
	fn      opFunc
	opset   int64
	// cache for op-specific precomputation (e.g. packed weights); set at load.
	aux        any
	packed     []float32
	bytes      *byteWeights
	outputType int64
	bf16       bool
	bfloat     []uint16
	strategy   string
	win        []float32
}

type opFunc func(n *node, in []*Tensor) ([]*Tensor, error)

// Model is a loaded, optimised ONNX graph. It is immutable after loading and
// safe for concurrent Run calls.
type Model struct {
	source       [32]byte
	original     *Model
	tunedShapes  [][]int
	tunedThreads int
	Producer     string
	Opset        int64
	Inputs       []IOInfo
	Outputs      []IOInfo
	// Metadata holds the model's metadata_props, e.g. the character set of
	// an OCR model ("character").
	Metadata map[string]string

	nodes    []*node
	consts   map[string]*Tensor
	plan     executionPlan
	outNames map[string]bool
	fuseSeq  int
	// constPtr holds the storage of every constant: a tensor sharing it
	// must never go back to the buffer pool.
	constPtr map[unsafe.Pointer]bool
}

// Options control model loading.
type Options struct {
	// DisableOptimizations turns off constant folding and operator fusion.
	DisableOptimizations bool
	// ExternalData holds the contents of a model's external data files by
	// location, for models loaded from memory with Load. The model keeps
	// references into these slices, so they must not be changed afterwards.
	ExternalData map[string][]byte
}

// LoadFile reads and prepares an ONNX model from disk.
func LoadFile(path string, opts ...Options) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return load(b, extSource{dir: filepath.Dir(path)}, opts...)
}

// Load prepares an ONNX model from bytes. External data comes from
// Options.ExternalData.
func Load(b []byte, opts ...Options) (*Model, error) {
	src := extSource{dir: "."}
	if len(opts) > 0 && opts[0].ExternalData != nil {
		src = extSource{mem: opts[0].ExternalData}
	}
	return load(b, src, opts...)
}

func load(b []byte, dir extSource, opts ...Options) (*Model, error) {
	var opt Options
	if len(opts) > 0 {
		opt = opts[0]
	}
	mp, err := parseModel(b)
	if err != nil {
		return nil, fmt.Errorf("onnx: parse: %w", err)
	}
	m := &Model{
		source: sha256.Sum256(b), Producer: mp.ProducerName,
		Opset:    mp.Opsets[""],
		Metadata: mp.Metadata,
		consts:   map[string]*Tensor{},
		outNames: map[string]bool{},
	}
	if m.Opset == 0 {
		m.Opset = 13
	}
	g := mp.Graph
	layouts := exclusiveWeights(g)
	compact := make(map[string]compactWeight)
	for _, init := range g.Initializers {
		// Copy raw INT4 bytes directly. Do not retain the caller's model
		// buffer or materialize an eight-times-larger temporary integer slice.
		if layouts[init.Name] == packedNibbles && init.DataType == dtUint8 && ((init.DataLoc == 0 && len(init.RawData) > 0) || init.DataLoc == 1) {
			shape, size, err := init.dimensions()
			if err != nil {
				return nil, err
			}
			var nibbles []byte
			if init.DataLoc == 1 {
				// External packed weights are read once, as bytes, and never
				// widened to integers.
				if nibbles, err = init.readExternal(dir, size); err != nil {
					return nil, fmt.Errorf("onnx: tensor %q: %w", init.Name, err)
				}
				h := sha256.New()
				h.Write(m.source[:])
				h.Write(nibbles)
				copy(m.source[:], h.Sum(nil))
			} else if len(init.RawData) == size {
				nibbles = append([]byte(nil), init.RawData...)
			}
			if len(nibbles) != size {
				return nil, fmt.Errorf("onnx: invalid packed weight size for %q", init.Name)
			}
			compact[init.Name] = compactWeight{nibbles: nibbles}
			m.consts[init.Name] = &Tensor{DType: Int64, Shape: shape}
			continue
		}
		t, err := init.toTensor(dir)
		if err != nil {
			return nil, err
		}
		m.addInitializer(init, t)
		if init.DataType == dtUint8 || init.DataType == dtInt8 {
			if p, ok := compactInitializer(t, layouts[init.Name]); ok {
				compact[init.Name] = p
			}
		}
	}
	for _, in := range g.Inputs {
		if _, isInit := m.consts[in.Name]; isInit {
			continue
		}
		m.Inputs = append(m.Inputs, IOInfo{in.Name, in.ElemType, in.Dims})
	}
	for _, out := range g.Outputs {
		m.Outputs = append(m.Outputs, IOInfo{out.Name, out.ElemType, out.Dims})
		m.outNames[out.Name] = true
	}
	nodes, missing, err := m.buildNodes(g, dir)
	if err != nil {
		return nil, err
	}
	m.nodes = nodes
	attachWeights(nodes, compact)
	if len(missing) > 0 {
		return nil, fmt.Errorf("onnx: unsupported operators: %s", strings.Join(uniq(missing), ", "))
	}
	if err := m.foldConstants(); err != nil {
		return nil, err
	}
	if !opt.DisableOptimizations {
		m.fuse()
	}
	// Folding and fusion can leave discarded nodes in the backing array.
	clear(m.nodes[len(m.nodes):cap(m.nodes)])
	detachTensorAttributes(m.nodes)
	m.prepare()
	m.computeLastUse()
	return m, nil
}

// Include external weight contents in the tuning key. The protobuf
// itself contains only the external path and offsets.
func (m *Model) addInitializer(init *tensorProto, t *Tensor) {
	m.consts[init.Name] = t
	if init.DataLoc != 1 {
		return
	}
	h := sha256.New()
	h.Write(m.source[:])
	// Keep the canonical little-endian tuning key without allocating a
	// binary.Write buffer for each block of expanded weights.
	var buf [4096]byte
	for data := t.F; len(data) > 0; {
		n := min(len(data), len(buf)/4)
		for i, v := range data[:n] {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		h.Write(buf[:4*n])
		data = data[n:]
	}
	for data := t.I; len(data) > 0; {
		n := min(len(data), len(buf)/8)
		for i, v := range data[:n] {
			binary.LittleEndian.PutUint64(buf[i*8:], uint64(v))
		}
		h.Write(buf[:8*n])
		data = data[n:]
	}
	copy(m.source[:], h.Sum(nil))
}

func uniq(s []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, x := range s {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	sort.Strings(out)
	return out
}

// buildNodes turns a graph's nodes into runnable ones, and lists the
// operators it cannot run.
func (m *Model) buildNodes(g *graphProto, dir extSource) ([]*node, []string, error) {
	var nodes []*node
	var missing []string
	// Runtime integers use int64 storage. Preserve declared zero-point
	// signedness even when a Constant node is folded away.
	types := make(map[string]int64)
	bf := make(map[string]bool)
	for _, v := range g.Inputs {
		types[v.Name] = v.ElemType
	}
	for _, v := range g.Outputs {
		types[v.Name] = v.ElemType
	}
	for _, init := range g.Initializers {
		types[init.Name] = init.DataType
		bf[init.Name] = init.DataType == dtBF16 && len(init.Dims) == 2
	}
	for _, np := range g.Nodes {
		op := np.OpType
		if np.Domain != "" && np.Domain != "ai.onnx" {
			op = np.Domain + "::" + np.OpType
		}
		if op == "If" {
			n, miss, err := m.buildIf(np, dir)
			if err != nil {
				return nil, nil, err
			}
			nodes, missing = append(nodes, n), append(missing, miss...)
			continue
		}
		fn, ok := registry[op]
		if !ok {
			missing = append(missing, op)
			continue
		}
		n := &node{
			name: np.Name, opType: np.OpType, domain: np.Domain,
			inputs: np.Inputs, outputs: np.Outputs, attrs: np.Attrs,
			fn: fn, opset: m.Opset,
		}
		if op == "Constant" && len(n.outputs) == 1 {
			if attr := n.attrs["value"]; attr != nil && attr.T != nil {
				types[n.outputs[0]] = attr.T.DataType
				bf[n.outputs[0]] = attr.T.DataType == dtBF16 && len(attr.T.Dims) == 2
			}
		}
		if op == "MatMul" && len(n.inputs) > 1 && bf[n.inputs[1]] {
			n.bf16 = true
		}
		if (op == "QLinearConv" || op == "QLinearMatMul") && len(n.inputs) >= 8 {
			n.outputType = types[n.inputs[7]]
			if n.outputType == 0 && len(n.outputs) > 0 {
				n.outputType = types[n.outputs[0]]
			}
		}
		if op == "QuantizeLinear" && len(n.inputs) > 2 {
			n.aux = types[n.inputs[2]]
		}
		nodes = append(nodes, n)
	}
	return nodes, missing, nil
}

// foldConstants evaluates every node whose inputs are all constant.
func (m *Model) foldConstants() error {
	kept := m.nodes[:0]
	for _, n := range m.nodes {
		allConst := true
		for _, in := range n.inputs {
			if in == "" {
				continue
			}
			if _, ok := m.consts[in]; !ok {
				allConst = false
				break
			}
		}
		if !allConst || m.anyOutputIsGraphOutput(n) {
			kept = append(kept, n)
			continue
		}
		ins := make([]*Tensor, len(n.inputs))
		for i, in := range n.inputs {
			if in != "" {
				ins[i] = m.consts[in]
			}
		}
		outs, err := n.fn(n, ins)
		if err != nil {
			return fmt.Errorf("onnx: constant folding %s (%s): %w", n.name, n.opType, err)
		}
		for i, o := range n.outputs {
			if i < len(outs) && o != "" {
				m.consts[o] = outs[i]
			}
		}
	}
	m.nodes = kept
	return nil
}

func (m *Model) anyOutputIsGraphOutput(n *node) bool {
	for _, o := range n.outputs {
		if m.outNames[o] {
			return true
		}
	}
	return false
}

// prepare lets ops precompute data from constant inputs (e.g. weight packing).
func (m *Model) prepare() {
	m.prepareWeights()
	for _, n := range m.nodes {
		if p, ok := preparers[n.opType]; ok {
			p(n, m.consts)
		}
	}
}

func (m *Model) computeLastUse() {
	m.constPtr = map[unsafe.Pointer]bool{}
	for _, t := range m.consts {
		if p := dataPtr(t); p != nil {
			m.constPtr[p] = true
		}
	}
	m.plan = m.planSlots()
}

// consumers counts how many nodes read each value.
func (m *Model) consumers() map[string]int {
	c := map[string]int{}
	for _, n := range m.nodes {
		for _, in := range n.inputs {
			c[in]++
		}
	}
	for o := range m.outNames {
		c[o]++
	}
	return c
}

// NodeCount returns the number of executable nodes after optimisation.
func (m *Model) NodeCount() int { return len(m.nodes) }

// OpHistogram returns a count of op types in the optimised graph.
func (m *Model) OpHistogram() map[string]int {
	h := map[string]int{}
	for _, n := range m.nodes {
		h[n.opType]++
	}
	return h
}

// Profile, if non-nil, receives per-op-type cumulative durations.
type Profile map[string]time.Duration

// Run executes the graph. inputs maps input names to tensors. It returns all
// graph outputs by name.
func (m *Model) Run(inputs map[string]*Tensor) (map[string]*Tensor, error) {
	return m.RunProfile(inputs, nil)
}

// RunProfile is Run with optional per-operator timing.
func (m *Model) RunProfile(inputs map[string]*Tensor, prof Profile) (map[string]*Tensor, error) {
	return m.execute(inputs, prof, nil, false)
}

// RunWithKVCache permits fixed-capacity Microsoft Attention nodes to append
// to exclusive graph inputs. Give each stream separate writable cache tensors.
// Present may alias past. On failure discard any writes beyond the old length.
// Call Run instead when a prefix must remain immutable.
func (m *Model) RunWithKVCache(inputs map[string]*Tensor) (map[string]*Tensor, error) {
	return m.execute(inputs, nil, nil, true)
}

func (m *Model) execute(inputs map[string]*Tensor, prof Profile, observe func(int, []*Tensor, []*Tensor), reuseKV bool) (map[string]*Tensor, error) {
	return m.executeCache(inputs, prof, observe, reuseKV, false)
}

// RunConsumingKVCache runs the graph with permission to overwrite exclusive
// GroupQueryAttention past key/value inputs, including their spare capacity.
// Use only for a private stream. Discard past tensors after the call, even on
// failure, and continue with the returned presents. Use Run for shared prefixes.
func (m *Model) RunConsumingKVCache(inputs map[string]*Tensor) (map[string]*Tensor, error) {
	return m.executeCache(inputs, nil, nil, false, true)
}

func (m *Model) executeCache(inputs map[string]*Tensor, prof Profile, observe func(int, []*Tensor, []*Tensor), reuseKV, consumeGQA bool) (map[string]*Tensor, error) {
	if m.original != nil && (m.tunedThreads != threads() || !m.matches(inputs, m.tunedShapes)) {
		return m.original.executeCache(inputs, prof, nil, reuseKV, consumeGQA)
	}
	vals := append([]*Tensor(nil), m.plan.initial...)
	for i, in := range m.Inputs {
		t, ok := inputs[in.Name]
		if !ok {
			return nil, fmt.Errorf("onnx: missing input %q", in.Name)
		}
		vals[m.plan.inputs[i]] = t
	}
	// Intermediate buffers go back to the pool when the last value using
	// them is released. refs counts the live values sharing each storage;
	// the caller's inputs and the model's constants are never recycled.
	refs := map[unsafe.Pointer]int{}
	foreign := map[unsafe.Pointer]bool{}
	for _, id := range m.plan.inputs {
		if p := dataPtr(vals[id]); p != nil {
			foreign[p] = true
		}
	}
	ins := make([]*Tensor, 0, 8)
	for i, n := range m.nodes {
		slots := m.plan.nodes[i]
		ins = ins[:0]
		for j, name := range n.inputs {
			if name == "" {
				ins = append(ins, nil)
				continue
			}
			t := vals[slots.read[j]]
			if t == nil {
				return nil, fmt.Errorf("onnx: node %s (%s): input %q not available", n.name, n.opType, name)
			}
			ins = append(ins, t)
		}
		var start time.Time
		if prof != nil {
			start = time.Now()
		}
		var outs []*Tensor
		var err error
		if consumeGQA && slots.consumeGQA && ins[3] == inputs[n.inputs[3]] && ins[4] == inputs[n.inputs[4]] &&
			exclusiveCapacity(inputs, n.inputs[3]) && exclusiveCapacity(inputs, n.inputs[4]) {
			outs, err = groupQueryAttention(n, ins, true)
		} else if reuseKV && slots.reuseKV {
			outs, err = attention(n, ins, exclusiveCache(inputs, n.inputs[4]))
		} else {
			outs, err = n.fn(n, ins)
		}
		if err != nil {
			return nil, fmt.Errorf("onnx: node %s (%s): %w", n.name, n.opType, err)
		}
		if observe != nil {
			observe(i, ins, outs)
		}
		if prof != nil {
			prof[n.opType] += time.Since(start)
		}
		for j, o := range n.outputs {
			if o != "" && j < len(outs) {
				id := slots.write[j]
				if old := vals[id]; old != nil {
					// a value written twice: drop the old one's claim
					if p := dataPtr(old); p != nil {
						refs[p]--
					}
				}
				vals[id] = outs[j]
				if p := dataPtr(outs[j]); p != nil {
					refs[p]++
				}
			}
		}
		// release intermediates no longer needed
		for _, id := range slots.release {
			t := vals[id]
			vals[id] = nil
			p := dataPtr(t)
			if p == nil || foreign[p] || m.constPtr[p] {
				continue
			}
			if refs[p]--; refs[p] == 0 {
				delete(refs, p)
				putFloats(t.F)
			}
		}
	}
	res := make(map[string]*Tensor, len(m.Outputs))
	for j, o := range m.Outputs {
		t := vals[m.plan.outputs[j]]
		if t == nil {
			return nil, fmt.Errorf("onnx: output %q not produced", o.Name)
		}
		res[o.Name] = t
	}
	return res, nil
}

// Version of the goonnx runtime.
const Version = "0.1.0"

// SupportedOps lists the operator types this runtime implements.
func SupportedOps() []string {
	var out []string
	for k := range registry {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// attribute helpers

func (n *node) attrInt(name string, def int64) int64 {
	if a, ok := n.attrs[name]; ok {
		return a.I
	}
	return def
}

func (n *node) attrFloat(name string, def float32) float32 {
	if a, ok := n.attrs[name]; ok {
		return a.F
	}
	return def
}

func (n *node) attrString(name, def string) string {
	if a, ok := n.attrs[name]; ok {
		return string(a.S)
	}
	return def
}

func (n *node) attrInts(name string) []int64 {
	if a, ok := n.attrs[name]; ok {
		return a.Ints
	}
	return nil
}

func (n *node) hasAttr(name string) bool { _, ok := n.attrs[name]; return ok }

func toInts(v []int64) []int {
	out := make([]int, len(v))
	for i, x := range v {
		out[i] = int(x)
	}
	return out
}

// A small tensor attribute such as ConstantOfShape's fill value must
// not keep the entire input protobuf reachable after loading.
func detachTensorAttributes(nodes []*node) {
	for _, n := range nodes {
		for _, attr := range n.attrs {
			if t := attr.T; t != nil && t.RawData != nil {
				t.RawData = append([]byte(nil), t.RawData...)
			}
		}
		if branches, ok := n.aux.(*[2]branch); ok {
			for _, b := range branches {
				detachTensorAttributes(b.nodes)
			}
		}
	}
}

// Separate graph input names can still refer to overlapping caller slices.
// Compare address ranges only. No integer is converted back to a pointer.
func exclusiveCache(inputs map[string]*Tensor, name string) bool {
	return exclusiveRange(inputs, name, false)
}

func exclusiveCapacity(inputs map[string]*Tensor, name string) bool {
	return exclusiveRange(inputs, name, true)
}

func exclusiveRange(inputs map[string]*Tensor, name string, growing bool) bool {
	extent := func(t *Tensor) int {
		if growing {
			return cap(t.F)
		}
		return len(t.F)
	}
	cache := inputs[name]
	if cache == nil || len(cache.F) == 0 {
		return false
	}
	start := uintptr(dataPtr(cache))
	end := start + uintptr(extent(cache))*unsafe.Sizeof(float32(0))
	for other, t := range inputs {
		if other == name || t == nil || extent(t) == 0 {
			continue
		}
		at := uintptr(dataPtr(t))
		if at < end && start < at+uintptr(extent(t))*unsafe.Sizeof(float32(0)) {
			return false
		}
	}
	return true
}

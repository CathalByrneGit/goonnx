package goonnx

import (
	"os"
	"sort"
)

// ModelInfo summarises a model file without preparing it for execution.
type ModelInfo struct {
	Producer    string
	IRVersion   int64
	Opsets      map[string]int64
	Inputs      []IOInfo
	Outputs     []IOInfo
	OpCounts    map[string]int
	Unsupported []string // op types this runtime cannot execute
	Params      int      // number of weight values (initializers + constants)
	Metadata    map[string]string
}

// Supported reports whether every operator in the model is implemented.
func (mi *ModelInfo) Supported() bool { return len(mi.Unsupported) == 0 }

// InspectFile parses a model and reports its interface and operator usage.
func InspectFile(path string) (*ModelInfo, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Inspect(b)
}

// Inspect is InspectFile for in-memory models.
func Inspect(b []byte) (*ModelInfo, error) {
	mp, err := parseModel(b)
	if err != nil {
		return nil, err
	}
	g := mp.Graph
	mi := &ModelInfo{Producer: mp.ProducerName, IRVersion: mp.IRVersion, Opsets: mp.Opsets, OpCounts: map[string]int{}, Metadata: mp.Metadata}
	inits := map[string]bool{}
	for _, t := range g.Initializers {
		inits[t.Name] = true
		n := 1
		for _, d := range t.Dims {
			n *= int(d)
		}
		mi.Params += n
	}
	for _, in := range g.Inputs {
		if !inits[in.Name] {
			mi.Inputs = append(mi.Inputs, IOInfo{in.Name, in.ElemType, in.Dims})
		}
	}
	for _, o := range g.Outputs {
		mi.Outputs = append(mi.Outputs, IOInfo{o.Name, o.ElemType, o.Dims})
	}
	unsup := map[string]bool{}
	for _, n := range g.Nodes {
		key := n.OpType
		if n.Domain != "" && n.Domain != "ai.onnx" {
			key = n.Domain + "::" + n.OpType
		}
		mi.OpCounts[key]++
		if _, ok := registry[key]; !ok {
			unsup[key] = true
		}
		if n.OpType == "Constant" {
			if a, ok := n.Attrs["value"]; ok && a.T != nil {
				c := 1
				for _, d := range a.T.Dims {
					c *= int(d)
				}
				mi.Params += c
			}
		}
	}
	for k := range unsup {
		mi.Unsupported = append(mi.Unsupported, k)
	}
	sort.Strings(mi.Unsupported)
	return mi, nil
}

// ElemTypeName names an ONNX TensorProto data type.
func ElemTypeName(t int64) string {
	names := map[int64]string{dtFloat: "float32", dtUint8: "uint8", dtInt8: "int8", dtUint16: "uint16", dtInt16: "int16",
		dtInt32: "int32", dtInt64: "int64", dtString: "string", dtBool: "bool", dtBF16: "bfloat16", dtFloat16: "float16", dtDouble: "float64",
		dtUint32: "uint32", dtUint64: "uint64"}
	if n, ok := names[t]; ok {
		return n
	}
	return "unknown"
}

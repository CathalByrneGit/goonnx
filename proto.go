package goonnx

// Minimal, dependency-light decoder for the subset of onnx.proto needed to
// execute inference graphs. Uses protowire directly so we don't need
// generated code or protoc.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"

	"google.golang.org/protobuf/encoding/protowire"
)

// ONNX TensorProto.DataType values.
const (
	dtFloat   = 1
	dtUint8   = 2
	dtInt8    = 3
	dtUint16  = 4
	dtInt16   = 5
	dtInt32   = 6
	dtInt64   = 7
	dtString  = 8
	dtBool    = 9
	dtFloat16 = 10
	dtDouble  = 11
	dtUint32  = 12
	dtUint64  = 13
	dtBF16    = 16
)

type modelProto struct {
	IRVersion    int64
	ProducerName string
	Opsets       map[string]int64
	Graph        *graphProto
	Metadata     map[string]string
}

type graphProto struct {
	Name         string
	Nodes        []*nodeProto
	Initializers []*tensorProto
	Inputs       []*valueInfo
	Outputs      []*valueInfo
}

type nodeProto struct {
	Name    string
	OpType  string
	Domain  string
	Inputs  []string
	Outputs []string
	Attrs   map[string]*attrProto
}

type attrProto struct {
	Name    string
	Type    int64
	F       float32
	I       int64
	S       []byte
	T       *tensorProto
	G       *graphProto
	Floats  []float32
	Ints    []int64
	Strings [][]byte
}

type valueInfo struct {
	Name     string
	ElemType int64
	Dims     []Dim
}

// Dim is a model-declared dimension: either a fixed Value or a symbolic Param.
type Dim struct {
	Value int64
	Param string
}

type tensorProto struct {
	Name       string
	Dims       []int64
	DataType   int64
	FloatData  []float32
	Int32Data  []int32
	Int64Data  []int64
	DoubleData []float64
	Uint64Data []uint64
	RawData    []byte
	External   map[string]string
	DataLoc    int64
}

type fieldFn func(num protowire.Number, typ protowire.Type, b []byte) (int, error)

func walk(b []byte, fn fieldFn) error {
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return protowire.ParseError(n)
		}
		b = b[n:]
		m, err := fn(num, typ, b)
		if err != nil {
			return err
		}
		if m == 0 { // not consumed by handler: skip
			m = protowire.ConsumeFieldValue(num, typ, b)
		}
		if m < 0 {
			return protowire.ParseError(m)
		}
		b = b[m:]
	}
	return nil
}

func bytesField(b []byte) ([]byte, int, error) {
	v, n := protowire.ConsumeBytes(b)
	if n < 0 {
		return nil, 0, protowire.ParseError(n)
	}
	return v, n, nil
}

func varintField(b []byte) (uint64, int, error) {
	v, n := protowire.ConsumeVarint(b)
	if n < 0 {
		return 0, 0, protowire.ParseError(n)
	}
	return v, n, nil
}

// repeated int64 (packed or not)
func int64s(typ protowire.Type, b []byte, dst *[]int64) (int, error) {
	if typ == protowire.BytesType {
		p, n, err := bytesField(b)
		if err != nil {
			return 0, err
		}
		for len(p) > 0 {
			v, m := protowire.ConsumeVarint(p)
			if m < 0 {
				return 0, protowire.ParseError(m)
			}
			*dst = append(*dst, int64(v))
			p = p[m:]
		}
		return n, nil
	}
	v, n, err := varintField(b)
	*dst = append(*dst, int64(v))
	return n, err
}

func floats(typ protowire.Type, b []byte, dst *[]float32) (int, error) {
	if typ == protowire.BytesType {
		p, n, err := bytesField(b)
		if err != nil {
			return 0, err
		}
		for i := 0; i+4 <= len(p); i += 4 {
			*dst = append(*dst, math.Float32frombits(binary.LittleEndian.Uint32(p[i:])))
		}
		return n, nil
	}
	v, n := protowire.ConsumeFixed32(b)
	if n < 0 {
		return 0, protowire.ParseError(n)
	}
	*dst = append(*dst, math.Float32frombits(v))
	return n, nil
}

func doubles(typ protowire.Type, b []byte, dst *[]float64) (int, error) {
	if typ == protowire.BytesType {
		p, n, err := bytesField(b)
		if err != nil {
			return 0, err
		}
		for i := 0; i+8 <= len(p); i += 8 {
			*dst = append(*dst, math.Float64frombits(binary.LittleEndian.Uint64(p[i:])))
		}
		return n, nil
	}
	v, n := protowire.ConsumeFixed64(b)
	if n < 0 {
		return 0, protowire.ParseError(n)
	}
	*dst = append(*dst, math.Float64frombits(v))
	return n, nil
}

func parseModel(b []byte) (*modelProto, error) {
	m := &modelProto{Opsets: map[string]int64{}}
	err := walk(b, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
		switch num {
		case 1:
			v, n, err := varintField(b)
			m.IRVersion = int64(v)
			return n, err
		case 2:
			v, n, err := bytesField(b)
			m.ProducerName = string(v)
			return n, err
		case 7:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			m.Graph, err = parseGraph(v)
			return n, err
		case 8:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			var dom string
			var ver int64
			err = walk(v, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
				switch num {
				case 1:
					s, n, err := bytesField(b)
					dom = string(s)
					return n, err
				case 2:
					x, n, err := varintField(b)
					ver = int64(x)
					return n, err
				}
				return 0, nil
			})
			if dom == "ai.onnx" {
				dom = ""
			}
			m.Opsets[dom] = ver
			return n, err
		case 14: // metadata_props: StringStringEntryProto
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			var key, val string
			err = walk(v, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
				s, n, err := bytesField(b)
				switch num {
				case 1:
					key = string(s)
				case 2:
					val = string(s)
				}
				return n, err
			})
			if m.Metadata == nil {
				m.Metadata = map[string]string{}
			}
			m.Metadata[key] = val
			return n, err
		}
		return 0, nil
	})
	if err != nil {
		return nil, err
	}
	if m.Graph == nil {
		return nil, errors.New("onnx: model has no graph")
	}
	return m, nil
}

func parseGraph(b []byte) (*graphProto, error) {
	g := &graphProto{}
	err := walk(b, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
		switch num {
		case 1:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			nd, err := parseNode(v)
			g.Nodes = append(g.Nodes, nd)
			return n, err
		case 2:
			v, n, err := bytesField(b)
			g.Name = string(v)
			return n, err
		case 5:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			t, err := parseTensor(v)
			g.Initializers = append(g.Initializers, t)
			return n, err
		case 11, 12:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			vi, err := parseValueInfo(v)
			if num == 11 {
				g.Inputs = append(g.Inputs, vi)
			} else {
				g.Outputs = append(g.Outputs, vi)
			}
			return n, err
		}
		return 0, nil
	})
	return g, err
}

func parseValueInfo(b []byte) (*valueInfo, error) {
	vi := &valueInfo{}
	err := walk(b, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
		switch num {
		case 1:
			v, n, err := bytesField(b)
			vi.Name = string(v)
			return n, err
		case 2: // TypeProto
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			err = walk(v, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
				if num != 1 { // tensor_type
					return 0, nil
				}
				tt, n, err := bytesField(b)
				if err != nil {
					return 0, err
				}
				err = walk(tt, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
					switch num {
					case 1:
						x, n, err := varintField(b)
						vi.ElemType = int64(x)
						return n, err
					case 2:
						sh, n, err := bytesField(b)
						if err != nil {
							return 0, err
						}
						err = walk(sh, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
							if num != 1 {
								return 0, nil
							}
							dm, n, err := bytesField(b)
							if err != nil {
								return 0, err
							}
							var d Dim
							err = walk(dm, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
								switch num {
								case 1:
									x, n, err := varintField(b)
									d.Value = int64(x)
									return n, err
								case 2:
									s, n, err := bytesField(b)
									d.Param = string(s)
									return n, err
								}
								return 0, nil
							})
							vi.Dims = append(vi.Dims, d)
							return n, err
						})
						return n, err
					}
					return 0, nil
				})
				return n, err
			})
			return n, err
		}
		return 0, nil
	})
	return vi, err
}

func parseNode(b []byte) (*nodeProto, error) {
	nd := &nodeProto{Attrs: map[string]*attrProto{}}
	err := walk(b, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
		switch num {
		case 1, 2, 3, 4, 7:
			v, n, err := bytesField(b)
			s := string(v)
			switch num {
			case 1:
				nd.Inputs = append(nd.Inputs, s)
			case 2:
				nd.Outputs = append(nd.Outputs, s)
			case 3:
				nd.Name = s
			case 4:
				nd.OpType = s
			case 7:
				nd.Domain = s
			}
			return n, err
		case 5:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			a, err := parseAttr(v)
			if a != nil {
				nd.Attrs[a.Name] = a
			}
			return n, err
		}
		return 0, nil
	})
	if nd.Domain == "ai.onnx" {
		nd.Domain = ""
	}
	return nd, err
}

func parseAttr(b []byte) (*attrProto, error) {
	a := &attrProto{}
	err := walk(b, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
		switch num {
		case 1:
			v, n, err := bytesField(b)
			a.Name = string(v)
			return n, err
		case 2:
			v, n := protowire.ConsumeFixed32(b)
			if n < 0 {
				return 0, protowire.ParseError(n)
			}
			a.F = math.Float32frombits(v)
			return n, nil
		case 3:
			v, n, err := varintField(b)
			a.I = int64(v)
			return n, err
		case 4:
			v, n, err := bytesField(b)
			a.S = append([]byte(nil), v...)
			return n, err
		case 5:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			a.T, err = parseTensor(v)
			return n, err
		case 6:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			a.G, err = parseGraph(v)
			return n, err
		case 7:
			return floats(typ, b, &a.Floats)
		case 8:
			return int64s(typ, b, &a.Ints)
		case 9:
			v, n, err := bytesField(b)
			a.Strings = append(a.Strings, append([]byte(nil), v...))
			return n, err
		case 20:
			v, n, err := varintField(b)
			a.Type = int64(v)
			return n, err
		}
		return 0, nil
	})
	return a, err
}

func parseTensor(b []byte) (*tensorProto, error) {
	t := &tensorProto{}
	err := walk(b, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
		switch num {
		case 1:
			return int64s(typ, b, &t.Dims)
		case 2:
			v, n, err := varintField(b)
			t.DataType = int64(v)
			return n, err
		case 4:
			return floats(typ, b, &t.FloatData)
		case 5:
			var tmp []int64
			n, err := int64s(typ, b, &tmp)
			for _, x := range tmp {
				t.Int32Data = append(t.Int32Data, int32(x))
			}
			return n, err
		case 7:
			return int64s(typ, b, &t.Int64Data)
		case 8:
			v, n, err := bytesField(b)
			t.Name = string(v)
			return n, err
		case 9:
			v, n, err := bytesField(b)
			t.RawData = v // aliases model bytes; fine, we keep them alive
			return n, err
		case 10:
			return doubles(typ, b, &t.DoubleData)
		case 11:
			var tmp []int64
			n, err := int64s(typ, b, &tmp)
			for _, x := range tmp {
				t.Uint64Data = append(t.Uint64Data, uint64(x))
			}
			return n, err
		case 13:
			v, n, err := bytesField(b)
			if err != nil {
				return 0, err
			}
			var k, val string
			err = walk(v, func(num protowire.Number, typ protowire.Type, b []byte) (int, error) {
				s, n, err := bytesField(b)
				if num == 1 {
					k = string(s)
				} else if num == 2 {
					val = string(s)
				}
				return n, err
			})
			if t.External == nil {
				t.External = map[string]string{}
			}
			t.External[k] = val
			return n, err
		case 14:
			v, n, err := varintField(b)
			t.DataLoc = int64(v)
			return n, err
		}
		return 0, nil
	})
	return t, err
}

// readExternal reads only this initializer's bytes. Many initializers
// can share one large file, including when length is omitted.
// extSource is where external tensor data lives: files in a directory, or
// in-memory file contents by location.
type extSource struct {
	dir string
	mem map[string][]byte
}

func (tp *tensorProto) readExternal(src extSource, size int) ([]byte, error) {
	var width int
	switch tp.DataType {
	case dtBool, dtInt8, dtUint8:
		width = 1
	case dtFloat16, dtBF16, dtInt16, dtUint16:
		width = 2
	case dtFloat, dtInt32, dtUint32:
		width = 4
	case dtDouble, dtInt64, dtUint64:
		width = 8
	default:
		return nil, fmt.Errorf("unsupported external type %d", tp.DataType)
	}
	if size > math.MaxInt/8 {
		return nil, errors.New("external tensor too large")
	}
	need := int64(size * width)
	var offset, length int64
	for _, field := range []string{"offset", "length"} {
		if raw, ok := tp.External[field]; ok {
			v, err := strconv.ParseUint(raw, 10, 63)
			if err != nil {
				return nil, fmt.Errorf("invalid %s %q", field, raw)
			}
			if field == "offset" {
				offset = int64(v)
			} else {
				length = int64(v)
			}
		}
	}
	if src.mem != nil {
		b, ok := src.mem[tp.External["location"]]
		if !ok {
			return nil, fmt.Errorf("external data %q not provided", tp.External["location"])
		}
		available := int64(len(b)) - offset
		if offset > int64(len(b)) || need > available || length > available || (length != 0 && length < need) {
			return nil, errors.New("invalid external tensor range")
		}
		return b[offset : offset+need : offset+need], nil
	}
	f, err := os.OpenInRoot(src.dir, tp.External["location"])
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	available := info.Size() - offset
	if !info.Mode().IsRegular() || need > available || length > available || (length != 0 && length < need) {
		return nil, errors.New("invalid external tensor range")
	}
	data := make([]byte, int(need))
	_, err = f.ReadAt(data, offset)
	return data, err
}

func (tp *tensorProto) dimensions() ([]int, int, error) {
	shape := make([]int, len(tp.Dims))
	size := 1
	for i, d := range tp.Dims {
		if d < 0 || d > int64(math.MaxInt) || (d > 0 && size > math.MaxInt/int(d)) {
			return nil, 0, fmt.Errorf("onnx: tensor %q invalid dimensions", tp.Name)
		}
		shape[i] = int(d)
		size *= int(d)
	}
	return shape, size, nil
}

// toTensor converts a TensorProto into a runtime Tensor, reading external
// data from src.
func (tp *tensorProto) toTensor(src extSource) (*Tensor, error) {
	shape, size, err := tp.dimensions()
	if err != nil {
		return nil, err
	}
	raw := tp.RawData
	if tp.DataLoc == 1 {
		var err error
		raw, err = tp.readExternal(src, size)
		if err != nil {
			return nil, fmt.Errorf("onnx: tensor %q: %w", tp.Name, err)
		}
	}
	switch tp.DataType {
	case dtBF16:
		t := NewFloat(shape...)
		if (len(raw) > 0 && len(raw)/2 < len(t.F)) || (len(raw) == 0 && len(tp.Int32Data) < len(t.F)) {
			return nil, fmt.Errorf("short BF16 data")
		}
		for i := range t.F {
			var v uint16
			if len(raw) > 0 {
				v = binary.LittleEndian.Uint16(raw[i*2:])
			} else {
				v = uint16(tp.Int32Data[i])
			}
			t.F[i] = expandBF(v)
		}
		return t, nil
	case dtFloat, dtDouble, dtFloat16:
		t := NewFloat(shape...)
		switch {
		case len(raw) > 0 && tp.DataType == dtFloat:
			for i := range t.F {
				t.F[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			}
		case len(raw) > 0 && tp.DataType == dtDouble:
			for i := range t.F {
				t.F[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:])))
			}
		case len(raw) > 0 && tp.DataType == dtFloat16:
			for i := range t.F {
				t.F[i] = f16to32(binary.LittleEndian.Uint16(raw[i*2:]))
			}
		case tp.DataType == dtFloat:
			copy(t.F, tp.FloatData)
		case tp.DataType == dtDouble:
			for i := range t.F {
				t.F[i] = float32(tp.DoubleData[i])
			}
		case tp.DataType == dtFloat16:
			for i := range t.F {
				t.F[i] = f16to32(uint16(tp.Int32Data[i]))
			}
		}
		return t, nil
	case dtInt64, dtInt32, dtInt16, dtInt8, dtUint8, dtUint16, dtUint32, dtUint64, dtBool:
		t := NewInt(shape...)
		if len(raw) > 0 {
			for i := range t.I {
				switch tp.DataType {
				case dtInt64, dtUint64:
					t.I[i] = int64(binary.LittleEndian.Uint64(raw[i*8:]))
				case dtInt32:
					t.I[i] = int64(int32(binary.LittleEndian.Uint32(raw[i*4:])))
				case dtUint32:
					t.I[i] = int64(binary.LittleEndian.Uint32(raw[i*4:]))
				case dtInt16:
					t.I[i] = int64(int16(binary.LittleEndian.Uint16(raw[i*2:])))
				case dtUint16:
					t.I[i] = int64(binary.LittleEndian.Uint16(raw[i*2:]))
				case dtInt8:
					t.I[i] = int64(int8(raw[i]))
				case dtUint8, dtBool:
					t.I[i] = int64(raw[i])
				}
			}
		} else {
			switch tp.DataType {
			case dtInt64:
				copy(t.I, tp.Int64Data)
			case dtUint64:
				for i := range t.I {
					t.I[i] = int64(tp.Uint64Data[i])
				}
			default:
				for i := range t.I {
					t.I[i] = int64(tp.Int32Data[i])
				}
			}
		}
		if tp.DataType == dtBool {
			t.DType = Bool
		}
		return t, nil
	}
	return nil, fmt.Errorf("onnx: unsupported tensor data type %d (%s)", tp.DataType, tp.Name)
}

func f16to32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch {
	case exp == 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

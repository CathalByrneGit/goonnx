package goonnx

import (
	"fmt"
	"strings"
)

// DType is the element type of a runtime tensor. The runtime stores all
// floating point data as float32 and all integer/bool data as int64.
type DType int

const (
	Float32 DType = iota
	Int64
	Bool
)

func (d DType) String() string {
	switch d {
	case Float32:
		return "float32"
	case Int64:
		return "int64"
	case Bool:
		return "bool"
	}
	return "unknown"
}

// Tensor is a dense, row-major n-dimensional array.
type Tensor struct {
	DType DType
	Shape []int
	F     []float32 // used when DType == Float32
	I     []int64   // used when DType == Int64 or Bool
}

func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// NewFloat allocates a zeroed float32 tensor.
func NewFloat(shape ...int) *Tensor {
	return &Tensor{DType: Float32, Shape: append([]int(nil), shape...), F: make([]float32, numel(shape))}
}

// NewInt allocates a zeroed int64 tensor.
func NewInt(shape ...int) *Tensor {
	return &Tensor{DType: Int64, Shape: append([]int(nil), shape...), I: make([]int64, numel(shape))}
}

// FromFloats wraps data (not copied) as a float32 tensor.
func FromFloats(data []float32, shape ...int) *Tensor {
	if numel(shape) != len(data) {
		panic(fmt.Sprintf("onnx: FromFloats: %d elements for shape %v", len(data), shape))
	}
	return &Tensor{DType: Float32, Shape: append([]int(nil), shape...), F: data}
}

// FromInts wraps data (not copied) as an int64 tensor.
func FromInts(data []int64, shape ...int) *Tensor {
	return &Tensor{DType: Int64, Shape: append([]int(nil), shape...), I: data}
}

func (t *Tensor) Len() int      { return numel(t.Shape) }
func (t *Tensor) Rank() int     { return len(t.Shape) }
func (t *Tensor) IsFloat() bool { return t.DType == Float32 }

// Reshaped returns a view sharing data with a new shape.
func (t *Tensor) Reshaped(shape ...int) *Tensor {
	return &Tensor{DType: t.DType, Shape: append([]int(nil), shape...), F: t.F, I: t.I}
}

// Clone deep-copies the tensor.
func (t *Tensor) Clone() *Tensor {
	c := &Tensor{DType: t.DType, Shape: append([]int(nil), t.Shape...)}
	if t.F != nil {
		c.F = append([]float32(nil), t.F...)
	}
	if t.I != nil {
		c.I = append([]int64(nil), t.I...)
	}
	return c
}

// AsFloat returns the data as float32 (converting if needed).
func (t *Tensor) AsFloat() []float32 {
	if t.DType == Float32 {
		return t.F
	}
	out := make([]float32, len(t.I))
	for i, v := range t.I {
		out[i] = float32(v)
	}
	return out
}

// AsInt returns the data as int64 (converting if needed).
func (t *Tensor) AsInt() []int64 {
	if t.DType != Float32 {
		return t.I
	}
	out := make([]int64, len(t.F))
	for i, v := range t.F {
		out[i] = int64(v)
	}
	return out
}

func (t *Tensor) String() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Tensor<%s>%v", t.DType, t.Shape)
	n := t.Len()
	if n > 8 {
		n = 8
	}
	sb.WriteString(" [")
	for i := 0; i < n; i++ {
		if i > 0 {
			sb.WriteString(" ")
		}
		if t.DType == Float32 {
			fmt.Fprintf(&sb, "%.5g", t.F[i])
		} else {
			fmt.Fprintf(&sb, "%d", t.I[i])
		}
	}
	if t.Len() > n {
		sb.WriteString(" ...")
	}
	sb.WriteString("]")
	return sb.String()
}

func strides(shape []int) []int {
	s := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = acc
		acc *= shape[i]
	}
	return s
}

func normAxis(axis, rank int) int {
	if axis < 0 {
		axis += rank
	}
	return axis
}

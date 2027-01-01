//go:build geluexperiment

package goonnx

import (
	"fmt"
	"math"
)

// Match the contiguous FP32 expansion used by BERT exporters after constants
// have been folded. Scalar constants cannot introduce new broadcast axes.
func (m *Model) fuseErfGelu() {
	if len(m.nodes) < 5 {
		return
	}
	uses := m.consumers()
	scalar := func(name string, v float32) bool {
		x := m.consts[name]
		return x != nil && x.DType == Float32 && len(x.Shape) == 0 && len(x.F) == 1 && x.F[0] == v
	}
	for i := 0; i+5 <= len(m.nodes); i++ {
		if m.nodes[i].opType != "Div" {
			continue
		}
		chain := m.nodes[i : i+5]
		valid := true
		for j, op := range [...]string{"Div", "Erf", "Add", "Mul", "Mul"} {
			n := chain[j]
			arity := 2
			if j == 1 {
				arity = 1
			}
			if n.opType != op || n.domain != "" || n.bf16 || n.aux != nil ||
				len(n.inputs) != arity || len(n.outputs) != 1 || n.outputs[0] == "" ||
				(j < 4 && uses[n.outputs[0]] != 1) {
				valid = false
				break
			}
		}
		if !valid {
			continue
		}
		div, erf, add, mul, last := chain[0], chain[1], chain[2], chain[3], chain[4]
		x := div.inputs[0]
		if !scalar(div.inputs[1], math.Sqrt2) || erf.inputs[0] != div.outputs[0] ||
			add.inputs[0] != erf.outputs[0] || !scalar(add.inputs[1], 1) ||
			mul.inputs[0] != x || mul.inputs[1] != add.outputs[0] ||
			last.inputs[0] != mul.outputs[0] || !scalar(last.inputs[1], 0.5) {
			continue
		}
		m.nodes[i] = &node{name: last.name, opType: "FusedErfGelu", opset: last.opset, inputs: []string{x}, outputs: last.outputs, fn: opFusedErfGelu}
		m.nodes = append(m.nodes[:i+1], m.nodes[i+5:]...)
	}
}

func opFusedErfGelu(_ *node, in []*Tensor) ([]*Tensor, error) {
	x := in[0]
	if x.DType != Float32 {
		return nil, fmt.Errorf("FusedErfGelu expects FP32")
	}
	out := newFloatRaw(x.Shape...)
	parallelFor(len(x.F), 12, func(lo, hi int) {
		dst := out.F[lo:hi]
		for i, v := range x.F[lo:hi] {
			// Preserve each exported FP32 rounding point, including division.
			z := float32(v / float32(math.Sqrt2))
			e := geluErf(z)
			dst[i] = float32(v*(1+e)) * 0.5
		}
	})
	return []*Tensor{out}, nil
}

// Taylor coefficients at multiples of 1/64. From the identity f″ = -2x f′ for
// f = erf, the recurrence gives the coefficients without factorials.
var geluTable = func() [257][7]float64 {
	var table [257][7]float64
	for i := range table {
		x := float64(i) / 64
		c := &table[i]
		c[0] = math.Erf(x)
		c[1] = 2 / math.SqrtPi * math.Exp(-x*x)
		for n := 1; n < 6; n++ {
			c[n+1] = -2 * (x*c[n] + float64(n-1)*c[n-1]/float64(n)) / float64(n+1)
		}
	}
	return table
}()

func geluErf(z float32) float32 {
	x := float64(z)
	a := math.Abs(x)
	if !(a < 4) { // Includes NaN and infinities.
		return float32(math.Erf(x))
	}
	i := int(a*64 + 0.5)
	d := a - float64(i)/64
	c := &geluTable[i]
	y := c[0] + d*(c[1]+d*(c[2]+d*(c[3]+d*(c[4]+d*(c[5]+d*c[6])))))
	// |d| <= 1/128. Use the library path whenever the safety interval
	// around the polynomial straddles a float32 rounding boundary.
	lo := float32(y - 1e-12)
	if lo != float32(y+1e-12) {
		return float32(math.Erf(x))
	}
	return float32(math.Copysign(float64(lo), x))
}

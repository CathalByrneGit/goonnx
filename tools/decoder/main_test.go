package main

import (
	"math"
	"testing"
)

func TestProbabilityDistance(t *testing.T) {
	a := []float32{1000, 1001, 1002}
	if d := probabilityDistance(a, []float32{-1002, -1001, -1000}); d != 0 {
		t.Fatal(d)
	}
	d := probabilityDistance([]float32{0, 0}, []float32{0, 1})
	if math.Abs(d-(.5-1/(1+math.E))) > 1e-14 {
		t.Fatal(d)
	}
}

func TestSmolGate(t *testing.T) {
	var c comparison
	// The same absolute error is acceptable at 1 but too large at zero.
	c.add([]float32{1.00005, 0.00005}, []float32{1, 0})
	if c.Violations != 1 || math.Abs(c.MaxError-0.00005) > 1e-8 {
		t.Fatal(c)
	}
	c.add([]float32{0, 1}, []float32{0, 0})
	if c.Violations != 2 || c.MaxError != 1 || c.MaxTV < 0.23 {
		t.Fatal(c)
	}
}

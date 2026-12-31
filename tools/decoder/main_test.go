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

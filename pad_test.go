package goonnx

import (
	"slices"
	"testing"
)

func TestReflectPad(t *testing.T) {
	n := &node{attrs: map[string]*attrProto{"mode": {S: []byte("reflect")}}}
	x := FromInts([]int64{0, 1, 2, 3, 4, 5}, 2, 3)
	got, err := opPad(n, []*Tensor{x, FromInts([]int64{1, 2, 1, 1}, 4)})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got[0].Shape, []int{4, 6}) || !slices.Equal(got[0].I, []int64{5, 4, 3, 4, 5, 4, 2, 1, 0, 1, 2, 1, 5, 4, 3, 4, 5, 4, 2, 1, 0, 1, 2, 1}) {
		t.Fatal(got[0])
	}
	got, err = opPad(n, []*Tensor{x, FromInts([]int64{-1, 1}, 2), nil, FromInts([]int64{-1}, 1)})
	if err != nil || !slices.Equal(got[0].I, []int64{1, 2, 1, 4, 5, 4}) {
		t.Fatal(got, err)
	}
}

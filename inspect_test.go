package goonnx

import (
	"slices"
	"testing"
)

func TestInspectContribSupported(t *testing.T) {
	mi, err := InspectFile("testdata/contrib/inspect.onnx")
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(mi.Unsupported, "com.microsoft::MatMulNBits") {
		t.Errorf("MatMulNBits is implemented but listed as unsupported: %v", mi.Unsupported)
	}
	if !slices.Contains(mi.Unsupported, "com.microsoft::Nope") {
		t.Errorf("unknown contrib operator not listed: %v", mi.Unsupported)
	}
}

package session

import (
	"math"
	"os"
	"strings"
	"testing"

	onnx "github.com/CathalByrneGit/goonnx"
)

func speechPCM(t *testing.T) []float32 {
	t.Helper()
	b, err := os.ReadFile("testdata/speech.wav")
	if err != nil {
		t.Fatal(err)
	}
	pcm, err := decodeWAV(b)
	if err != nil {
		t.Fatal(err)
	}
	return pcm
}

// Features match Hugging Face's CohereAsrFeatureExtractor (dither off).
func TestFeaturesMatchHF(t *testing.T) {
	want, err := onnx.ReadNpy("testdata/speech_features.npy")
	if err != nil {
		t.Fatal(err)
	}
	got, err := LogMel(speechPCM(t))
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Shape) != 3 || got.Shape[0] != want.Shape[0] || got.Shape[1] != want.Shape[1] || got.Shape[2] != want.Shape[2] {
		t.Fatalf("shape %v, want %v", got.Shape, want.Shape)
	}
	worst := 0.0
	for i, v := range got.F {
		worst = math.Max(worst, math.Abs(float64(v-want.F[i])))
	}
	if worst > 2e-3 {
		t.Fatalf("max difference %g, want <= 2e-3", worst)
	}
}

func TestFeaturesSilence(t *testing.T) {
	f, err := LogMel(make([]float32, 16000))
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range f.F {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("value %d is %g", i, v)
		}
	}
}

func TestFeaturesShort(t *testing.T) {
	if _, err := LogMel(make([]float32, 100)); err == nil || !strings.Contains(err.Error(), "too short") {
		t.Fatalf("err = %v, want too short", err)
	}
}

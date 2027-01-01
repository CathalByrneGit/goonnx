package session

import (
	"encoding/binary"
	"errors"
	"math"
	"math/cmplx"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Log-mel features as Cohere Transcribe expects them, matching Hugging
// Face's CohereAsrFeatureExtractor with dither off: 16 kHz mono,
// pre-emphasis 0.97, a 512-point STFT (symmetric 400-sample Hann window,
// hop 160, centred with zero padding), power spectrum, 128 Slaney mel bands,
// log(x + 2⁻²⁴), then each band normalised over the valid frames.
const (
	melRate  = 16000
	melFFT   = 512
	melWin   = 400
	melHop   = 160
	melBands = 128
)

var (
	melWindow  = hannCentred()
	melFilters = slaneyFilters() // [melBands][melFFT/2+1]
	fftTwiddle = twiddles(melFFT)
)

var errTooShort = errors.New("The recording is too short. Record at least a second of speech.")

// LogMel returns features [1, frames, 128] for 16 kHz mono samples in
// [-1, 1]. Frames = 1 + len/160; frames from len/160 on are zero.
func LogMel(pcm []float32) (*onnx.Tensor, error) {
	valid := len(pcm) / melHop
	if valid < 2 {
		return nil, errTooShort
	}
	frames := 1 + len(pcm)/melHop
	// Pre-emphasis, then centre padding of melFFT/2 zeros on each side.
	pad := melFFT / 2
	x := make([]float64, len(pcm)+2*pad)
	for i, v := range pcm {
		y := float64(v)
		if i > 0 {
			y -= 0.97 * float64(pcm[i-1])
		}
		x[pad+i] = y
	}
	out := onnx.NewFloat(1, frames, melBands)
	buf := make([]complex128, melFFT)
	power := make([]float64, melFFT/2+1)
	logs := make([]float64, frames*melBands)
	for f := 0; f < frames; f++ {
		seg := x[f*melHop:][:melFFT]
		for i := range buf {
			buf[i] = complex(seg[i]*melWindow[i], 0)
		}
		fft(buf)
		for i := range power {
			r, im := real(buf[i]), imag(buf[i])
			power[i] = r*r + im*im
		}
		for m, filt := range melFilters {
			var s float64
			for i, w := range filt {
				s += w * power[i]
			}
			logs[f*melBands+m] = math.Log(s + 1.0/(1<<24))
		}
	}
	for m := 0; m < melBands; m++ {
		var mean float64
		for f := 0; f < valid; f++ {
			mean += logs[f*melBands+m]
		}
		mean /= float64(valid)
		var v float64
		for f := 0; f < valid; f++ {
			d := logs[f*melBands+m] - mean
			v += d * d
		}
		std := math.Sqrt(v / float64(valid-1))
		for f := 0; f < valid; f++ {
			out.F[f*melBands+m] = float32((logs[f*melBands+m] - mean) / (std + 1e-5))
		}
	}
	return out, nil
}

// hannCentred is a symmetric 400-sample Hann window zero-padded to 512,
// centred as torch.stft pads a short window.
func hannCentred() []float64 {
	w := make([]float64, melFFT)
	off := (melFFT - melWin) / 2
	for i := 0; i < melWin; i++ {
		w[off+i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(melWin-1))
	}
	return w
}

// Slaney mel scale: linear below 1 kHz, logarithmic above.
const (
	melMinLogHz  = 1000.0
	melMinLogMel = 15.0
)

var melLogStep = 27 / math.Log(6.4)

func hzToMel(f float64) float64 {
	if f >= melMinLogHz {
		return melMinLogMel + math.Log(f/melMinLogHz)*melLogStep
	}
	return 3 * f / 200
}

func melToHz(m float64) float64 {
	if m >= melMinLogMel {
		return melMinLogHz * math.Exp((m-melMinLogMel)/melLogStep)
	}
	return 200 * m / 3
}

// slaneyFilters replicates transformers' mel_filter_bank with Slaney norm
// and scale from 0 Hz to 8 kHz.
func slaneyFilters() [][]float64 {
	bins := melFFT/2 + 1
	lo, hi := hzToMel(0), hzToMel(melRate/2)
	edges := make([]float64, melBands+2)
	for i := range edges {
		edges[i] = melToHz(lo + (hi-lo)*float64(i)/float64(melBands+1))
	}
	filters := make([][]float64, melBands)
	for m := range filters {
		filters[m] = make([]float64, bins)
		enorm := 2 / (edges[m+2] - edges[m])
		for i := range filters[m] {
			f := float64(melRate/2) * float64(i) / float64(bins-1)
			down := (f - edges[m]) / (edges[m+1] - edges[m])
			up := (edges[m+2] - f) / (edges[m+2] - edges[m+1])
			filters[m][i] = math.Max(0, math.Min(down, up)) * enorm
		}
	}
	return filters
}

func twiddles(n int) []complex128 {
	t := make([]complex128, n/2)
	for i := range t {
		t[i] = cmplx.Exp(complex(0, -2*math.Pi*float64(i)/float64(n)))
	}
	return t
}

// fft is an in-place radix-2 FFT of length melFFT.
func fft(a []complex128) {
	n := len(a)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	for size := 2; size <= n; size <<= 1 {
		step := n / size
		for start := 0; start < n; start += size {
			for k := 0; k < size/2; k++ {
				w := fftTwiddle[k*step]
				u, v := a[start+k], a[start+k+size/2]*w
				a[start+k], a[start+k+size/2] = u+v, u-v
			}
		}
	}
}

// decodeWAV reads 16-bit PCM mono WAV into samples in [-1, 1].
func decodeWAV(b []byte) ([]float32, error) {
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, errors.New("not a WAV file")
	}
	var fmtOK bool
	for p := 12; p+8 <= len(b); {
		id, size := string(b[p:p+4]), int(binary.LittleEndian.Uint32(b[p+4:]))
		body := b[p+8:]
		if size > len(body) {
			size = len(body)
		}
		switch id {
		case "fmt ":
			if size < 16 || binary.LittleEndian.Uint16(body) != 1 || binary.LittleEndian.Uint16(body[2:]) != 1 || binary.LittleEndian.Uint16(body[14:]) != 16 {
				return nil, errors.New("want 16-bit PCM mono WAV")
			}
			fmtOK = true
		case "data":
			if !fmtOK {
				return nil, errors.New("WAV data before format")
			}
			pcm := make([]float32, size/2)
			for i := range pcm {
				pcm[i] = float32(int16(binary.LittleEndian.Uint16(body[2*i:]))) / 32768
			}
			return pcm, nil
		}
		p += 8 + size + size%2
	}
	return nil, errors.New("WAV has no data")
}

// Package imagein turns images into model input tensors. It is shared by the
// goonnx command line tool and the browser demo.
package imagein

import (
	"fmt"
	"image"
	"math"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Options control how an image becomes a tensor.
type Options struct {
	Width, Height int    // 0 keeps the image's own size
	Norm          string // unit (x/255, the default), imagenet or signed
	BGR           bool   // channel order blue, green, red
	Smooth        bool   // area average when shrinking, bilinear when enlarging; false is nearest-neighbour
}

// Norm returns the per-channel mean and standard deviation of a named
// normalisation, applied to values in [0, 1].
func Norm(name string) (mean, std [3]float32, err error) {
	switch name {
	case "", "unit":
		return [3]float32{0, 0, 0}, [3]float32{1, 1, 1}, nil
	case "imagenet":
		return [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}, nil
	case "signed":
		return [3]float32{0.5, 0.5, 0.5}, [3]float32{0.5, 0.5, 0.5}, nil
	}
	return mean, std, fmt.Errorf("unknown normalisation %q (use unit, imagenet or signed)", name)
}

// Tensor converts img to a 1x3xHxW float32 tensor.
func Tensor(img image.Image, o Options) (*onnx.Tensor, error) {
	mean, std, err := Norm(o.Norm)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw <= 0 || sh <= 0 {
		return nil, fmt.Errorf("the image is empty")
	}
	if o.Width < 0 || o.Height < 0 {
		return nil, fmt.Errorf("image size %dx%d is negative", o.Width, o.Height)
	}
	w, h := sw, sh
	if o.Width > 0 {
		w = o.Width
	}
	if o.Height > 0 {
		h = o.Height
	}
	t := onnx.NewFloat(1, 3, h, w)
	plane := h * w
	put := func(x, y int, px [3]float32) {
		if o.BGR {
			px[0], px[2] = px[2], px[0]
		}
		for c := 0; c < 3; c++ {
			t.F[c*plane+y*w+x] = (px[c] - mean[c]) / std[c]
		}
	}
	if !o.Smooth {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ { // nearest-neighbour
				sx := b.Min.X + x*sw/w
				sy := b.Min.Y + y*sh/h
				r, g, bb, _ := img.At(sx, sy).RGBA()
				put(x, y, [3]float32{float32(r>>8) / 255, float32(g>>8) / 255, float32(bb>>8) / 255})
			}
		}
		return t, nil
	}
	// Read the source once into three planes of [0, 1] values.
	src := [3][]float32{make([]float32, sw*sh), make([]float32, sw*sh), make([]float32, sw*sh)}
	for y := 0; y < sh; y++ {
		for x := 0; x < sw; x++ {
			r, g, bb, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := y*sw + x
			src[0][i], src[1][i], src[2][i] = float32(r)/65535, float32(g)/65535, float32(bb)/65535
		}
	}
	var out [3][]float32
	for c := 0; c < 3; c++ {
		out[c] = Resize(src[c], sw, sh, w, h)
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			i := y*w + x
			put(x, y, [3]float32{out[0][i], out[1][i], out[2][i]})
		}
	}
	return t, nil
}

// Resize scales one plane of values from sw x sh to w x h: area averaging
// along an axis that shrinks, bilinear along one that grows.
func Resize(src []float32, sw, sh, w, h int) []float32 {
	xw := weights(sw, w)
	yw := weights(sh, h)
	tmp := make([]float32, sh*w) // rows resized horizontally
	for y := 0; y < sh; y++ {
		row := src[y*sw : (y+1)*sw]
		for x, ws := range xw {
			var s float32
			for _, p := range ws {
				s += p.w * row[p.i]
			}
			tmp[y*w+x] = s
		}
	}
	out := make([]float32, h*w)
	for y, ws := range yw {
		for _, p := range ws {
			r := tmp[p.i*w : (p.i+1)*w]
			o := out[y*w : (y+1)*w]
			for x := range o {
				o[x] += p.w * r[x]
			}
		}
	}
	return out
}

type tap struct {
	i int
	w float32
}

// weights gives, for each of n outputs, the source samples it mixes from m.
func weights(m, n int) [][]tap {
	ws := make([][]tap, n)
	scale := float64(m) / float64(n)
	for o := range ws {
		if n < m { // shrink: each output covers [o*scale, (o+1)*scale)
			lo, hi := float64(o)*scale, float64(o+1)*scale
			for i := int(lo); i < m && float64(i) < hi; i++ {
				a := math.Max(lo, float64(i))
				b := math.Min(hi, float64(i+1))
				if b > a {
					ws[o] = append(ws[o], tap{i, float32((b - a) / scale)})
				}
			}
			continue
		}
		// grow or keep: bilinear with pixel centres aligned
		x := (float64(o)+0.5)*scale - 0.5
		x = math.Max(0, math.Min(float64(m-1), x))
		i0 := int(x)
		f := x - float64(i0)
		if i0+1 >= m || f == 0 {
			ws[o] = []tap{{i0, 1}}
			continue
		}
		ws[o] = []tap{{i0, float32(1 - f)}, {i0 + 1, float32(f)}}
	}
	return ws
}

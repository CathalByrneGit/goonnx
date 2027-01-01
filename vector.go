package goonnx

// Keep scalar tails and non-contiguous axes on the portable path.
func reluSlice(dst, src []float32) {
	i := vectorRelu(dst, src)
	for ; i < len(src); i++ {
		dst[i] = relu(src[i])
	}
}

func scaleSlice(x []float32, v float32) {
	i := vectorScale(x, v)
	for ; i < len(x); i++ {
		x[i] *= v
	}
}

package goonnx

// Keep the original initializers available to other nodes. Bound additional
// persistent storage across dense and recurrent operators in each graph.
const weightCacheBytes = 128 << 20

type weightKey struct {
	t     *Tensor
	trans bool
}

func (m *Model) prepareWeights() {
	left := weightCacheBytes / 4
	shared := make(map[weightKey][]float32)
	// Give ordinary nodes first claim on the cache. Nested branches
	// share the budget and can reuse panels from the parent graph.
	nodes := m.nodes[:len(m.nodes):len(m.nodes)]
	for i := 0; i < len(nodes); i++ {
		n := nodes[i]
		if branches, ok := n.aux.(*[2]branch); ok {
			for _, b := range branches {
				nodes = append(nodes, b.nodes...)
			}
			continue
		}
		switch n.opType {
		case "MatMulInteger", "ConvInteger", "QLinearConv", "QLinearMatMul":
			n.prepareBytes(m.consts, &left)
			continue
		case "RNN", "GRU", "LSTM":
			n.prepareRecurrent(m.consts, &left)
			continue
		case "MatMul", "Gemm", "Attention", "Conv":
		default:
			continue
		}
		if len(n.inputs) < 2 {
			continue
		}
		b := m.consts[n.inputs[1]]
		if b == nil {
			continue
		}
		trans := n.opType == "Gemm" && n.attrInt("transB", 0) == 1
		var k, cols int
		if n.opType == "Conv" {
			// Short 1-D convolutions use one row per spatial position,
			// with the output channel dimension padded to a full panel.
			if len(b.Shape) != 3 || n.attrInt("group", 1) != 1 || SIMD() == "generic" {
				continue
			}
			k, cols, trans = b.Shape[1]*b.Shape[2], b.Shape[0], true
		} else {
			if len(b.Shape) != 2 {
				continue
			}
			if n.bf16 {
				if len(b.F) <= left*2 {
					n.bfloat = packBF(b)
					left -= (len(b.F) + 1) / 2
				}
				continue
			}
			k, cols = b.Shape[0], b.Shape[1]
			if trans {
				k, cols = cols, k
			}
			if cols%panelW != 0 {
				continue
			}
		}
		if cols < panelW || k < 1 || len(b.F) < 4096 {
			continue
		}
		key := weightKey{b, trans}
		size := packedSize(k, cols)
		if shared[key] == nil && size <= left {
			shared[key] = packWeights(b.F, k, cols, trans)
			left -= size
		}
		n.packed = shared[key]
	}
}

func packedSize(k, n int) int { return k * ((n + panelW - 1) / panelW) * panelW }

func packWeights(b []float32, k, n int, trans bool) []float32 {
	// The last output channel panel of a transposed convolution
	// weight matrix can be partial. Leave unused lanes zeroed.
	p := make([]float32, packedSize(k, n))
	for j := 0; j < n; j += panelW {
		width := min(n-j, panelW)
		for l := 0; l < k; l++ {
			dst := p[j*k+l*panelW:][:width]
			if trans {
				for i := range dst {
					dst[i] = b[(j+i)*k+l]
				}
			} else {
				copy(dst, b[l*n+j:][:width])
			}
		}
	}
	return p
}

// storePanel writes a complete, contiguous 16-column panel with arbitrary
// destination row stride. The final one to three rows use the GEMV kernel.
func storePanel(m, k int, a, p, c []float32, stride int) {
	i := 0
	for ; i+4 <= m; i += 4 {
		kern4x16Store(k, a[i*k:], k, p, c[i*stride:], stride)
	}
	for ; i < m; i++ {
		storeRow(a[i*k:][:k], p, panelW, c[i*stride:][:panelW])
	}
}

func storeRow(a, b []float32, stride int, c []float32) {
	if gemvSIMD(a, b, stride, c) {
		return
	}
	clear(c)
	for i, v := range a {
		axpy(c, b[i*stride:], v)
	}
}

func dense(m, n, k int, a, b, packed, c []float32, epi rowEpi) {
	if packed == nil {
		gemmEpi(m, n, k, a, b, c, false, true, epi)
		return
	}
	if m == 0 {
		return
	}
	parallelFor(n/panelW, m*k*panelW/4+1, func(lo, hi int) {
		for j := lo * panelW; j < hi*panelW; j += panelW {
			storePanel(m, k, a, packed[j*k:], c[j:], n)
		}
		if epi != nil {
			for i := 0; i < m; i++ {
				epi(i, lo*panelW, c[i*n+lo*panelW:i*n+hi*panelW])
			}
		}
	})
}

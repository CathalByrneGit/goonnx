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
	for _, n := range m.nodes {
		switch n.opType {
		case "MatMulInteger", "ConvInteger", "QLinearConv", "QLinearMatMul":
			n.prepareBytes(m.consts, &left)
			continue
		case "RNN", "GRU", "LSTM":
			n.prepareRecurrent(m.consts, &left)
			continue
		case "MatMul", "Gemm", "Attention":
		default:
			continue
		}
		if len(n.inputs) < 2 {
			continue
		}
		b := m.consts[n.inputs[1]]
		if b == nil || len(b.Shape) != 2 {
			continue
		}
		if n.bf16 {
			if len(b.F) <= left*2 {
				n.bfloat = packBF(b)
				left -= (len(b.F) + 1) / 2
			}
			continue
		}
		trans := n.opType == "Gemm" && n.attrInt("transB", 0) == 1
		k, cols := b.Shape[0], b.Shape[1]
		if trans {
			k, cols = cols, k
		}
		// Narrow and partial panels use the existing general path.
		if cols < panelW || cols%panelW != 0 || k < 1 || len(b.F) < 4096 {
			continue
		}
		key := weightKey{b, trans}
		if shared[key] == nil && len(b.F) <= left {
			shared[key] = packWeights(b.F, k, cols, trans)
			left -= len(b.F)
		}
		n.packed = shared[key]
	}
}

func packWeights(b []float32, k, n int, trans bool) []float32 {
	p := make([]float32, k*n)
	for j := 0; j < n; j += panelW {
		for l := 0; l < k; l++ {
			dst := p[j*k+l*panelW:][:panelW]
			if trans {
				for i := range dst {
					dst[i] = b[(j+i)*k+l]
				}
			} else {
				copy(dst, b[l*n+j:][:panelW])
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

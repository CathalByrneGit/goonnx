package goonnx

import (
	"math/bits"
	"sync"
	"unsafe"
)

// Buffer pool for float32 data.
//
// Running a graph allocates every intermediate tensor afresh, and for a
// convolutional model that is hundreds of megabytes per run: the cost is
// not only the allocation but zeroing fresh pages and the garbage
// collector's work. Ops draw their outputs and scratch space from this
// pool instead, and Run hands an intermediate's buffer back once nothing
// can read it any more (see release in graph.go).
//
// Buffers are grouped by capacity in size classes of 2^k and 1.5*2^k, so
// a request is served by a buffer at most a third larger than asked for.
// Small requests are not pooled: make is cheap for them.

const poolMin = 1 << 10 // smallest pooled length, in elements

// The free lists survive garbage collection (a sync.Pool would be emptied
// at every collection, and a run allocates enough to trigger several), so
// they are capped: past poolCap bytes, returned buffers are left to the
// collector.
var (
	poolMu    sync.Mutex
	poolFree  [2 * 64][][]float32
	poolBytes int
	poolCap   = 512 << 20
)

// sizeClass returns the class index for n and the capacity it holds.
func sizeClass(n int) (int, int) {
	k := bits.Len(uint(n - 1)) // 2^k >= n
	c := 1 << k
	if k >= 1 && c/4*3 >= n {
		return 2*k - 1, c / 4 * 3
	}
	return 2 * k, c
}

// getFloats returns a slice of length n whose contents are unspecified.
// Use it only when every element is written before it is read.
func getFloats(n int) []float32 {
	if n < poolMin {
		return make([]float32, n)
	}
	c, size := sizeClass(n)
	poolMu.Lock()
	if l := poolFree[c]; len(l) > 0 {
		b := l[len(l)-1]
		l[len(l)-1] = nil
		poolFree[c] = l[:len(l)-1]
		poolBytes -= 4 * size
		poolMu.Unlock()
		return b[:n]
	}
	poolMu.Unlock()
	return make([]float32, n, size)
}

// getFloatsZero is getFloats with the contents set to zero.
func getFloatsZero(n int) []float32 {
	b := getFloats(n)
	clear(b)
	return b
}

// putFloats returns b to the pool. The caller must not use b afterwards,
// nor any slice that shares its memory.
func putFloats(b []float32) {
	size := cap(b)
	if size < poolMin {
		return
	}
	c, cs := sizeClass(size)
	if cs != size {
		return // not a pool buffer: its capacity is not a class size
	}
	poolMu.Lock()
	if poolBytes+4*size <= poolCap {
		poolFree[c] = append(poolFree[c], b[:size])
		poolBytes += 4 * size
	}
	poolMu.Unlock()
}

// newFloatRaw is NewFloat with pooled, unspecified contents.
func newFloatRaw(shape ...int) *Tensor {
	return &Tensor{DType: Float32, Shape: append([]int(nil), shape...), F: getFloats(numel(shape))}
}

// newFloatZero is NewFloat with a pooled buffer.
func newFloatZero(shape ...int) *Tensor {
	return &Tensor{DType: Float32, Shape: append([]int(nil), shape...), F: getFloatsZero(numel(shape))}
}

// dataPtr identifies a tensor's float storage: tensors that share storage
// (reshapes, identities) share its first element.
func dataPtr(t *Tensor) unsafe.Pointer {
	if t == nil || cap(t.F) == 0 {
		return nil
	}
	return unsafe.Pointer(unsafe.SliceData(t.F))
}

// SetBufferPoolLimit sets how many bytes of free tensor buffers are kept
// for reuse between and within runs (default 512 MB), and returns the
// previous limit. Keeping buffers saves allocating and zeroing them again,
// which for convolutional models is a large share of the run time; 0 turns
// the pool off. Lowering the limit releases the excess to the garbage
// collector at once.
func SetBufferPoolLimit(bytes int) int {
	poolMu.Lock()
	defer poolMu.Unlock()
	old := poolCap
	poolCap = max(0, bytes)
	for c := range poolFree {
		for poolBytes > poolCap && len(poolFree[c]) > 0 {
			l := poolFree[c]
			poolBytes -= 4 * cap(l[len(l)-1])
			l[len(l)-1] = nil
			poolFree[c] = l[:len(l)-1]
		}
	}
	return old
}

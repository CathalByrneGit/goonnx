//go:build wasm && goexperiment.simd && !purego

package goonnx

import "simd/archsimd"

func nibbleDot(a []float32, w []byte) float32 {
	if (len(a) != 32 && len(a) != 64) || len(w) != len(a)/2 {
		return nibbleDotScalar(a, w)
	}
	var sum archsimd.Float32x4
	for i := 0; i < len(w); i += 16 {
		b := archsimd.LoadUint8x16Array((*[16]byte)(w[i:]))
		sum = addNibbles(sum, b.ExtendLo8ToUint16(), (*[16]float32)(a[2*i:]))
		sum = addNibbles(sum, b.ExtendHi8ToUint16(), (*[16]float32)(a[2*i+16:]))
	}
	return (sum.GetElem(0) + sum.GetElem(1)) + (sum.GetElem(2) + sum.GetElem(3))
}

// Widened byte 0x00ab becomes 0x0a0b, low nibble first in memory.
func addNibbles(sum archsimd.Float32x4, b archsimd.Uint16x8, a *[16]float32) archsimd.Float32x4 {
	pairs := b.Or(b.ShiftAllLeft(4)).And(archsimd.BroadcastUint16x8(0x0f0f)).ReshapeToUint8s()
	lo, hi := pairs.ExtendLo8ToUint16(), pairs.ExtendHi8ToUint16()
	sum = sum.Add(archsimd.LoadFloat32x4Array((*[4]float32)(a[:])).Mul(lo.ExtendLo4ToUint32().ConvertToFloat32()))
	sum = sum.Add(archsimd.LoadFloat32x4Array((*[4]float32)(a[4:])).Mul(lo.ExtendHi4ToUint32().ConvertToFloat32()))
	sum = sum.Add(archsimd.LoadFloat32x4Array((*[4]float32)(a[8:])).Mul(hi.ExtendLo4ToUint32().ConvertToFloat32()))
	return sum.Add(archsimd.LoadFloat32x4Array((*[4]float32)(a[12:])).Mul(hi.ExtendHi4ToUint32().ConvertToFloat32()))
}

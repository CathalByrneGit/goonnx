//go:build wasm && goexperiment.simd && !purego

package goonnx

import "simd/archsimd"

// These match the portable kernels bit for bit: WebAssembly SIMD multiplies
// and adds separately, in the same order, with the same rounding.

func kern4x16(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	var z archsimd.Float32x4
	a0, a1, a2, a3 := a[:k], a[lda:lda+k], a[2*lda:2*lda+k], a[3*lda:3*lda+k]
	c00, c01, c02, c03 := z, z, z, z
	c10, c11, c12, c13 := z, z, z, z
	c20, c21, c22, c23 := z, z, z, z
	c30, c31, c32, c33 := z, z, z, z
	for kk := 0; kk < k; kk++ {
		bv := (*[panelW]float32)(b[kk*panelW:])
		b0 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[0:4]))
		b1 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[4:8]))
		b2 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[8:12]))
		b3 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[12:16]))
		x0 := archsimd.BroadcastFloat32x4(a0[kk])
		c00 = c00.Add(x0.Mul(b0))
		c01 = c01.Add(x0.Mul(b1))
		c02 = c02.Add(x0.Mul(b2))
		c03 = c03.Add(x0.Mul(b3))
		x1 := archsimd.BroadcastFloat32x4(a1[kk])
		c10 = c10.Add(x1.Mul(b0))
		c11 = c11.Add(x1.Mul(b1))
		c12 = c12.Add(x1.Mul(b2))
		c13 = c13.Add(x1.Mul(b3))
		x2 := archsimd.BroadcastFloat32x4(a2[kk])
		c20 = c20.Add(x2.Mul(b0))
		c21 = c21.Add(x2.Mul(b1))
		c22 = c22.Add(x2.Mul(b2))
		c23 = c23.Add(x2.Mul(b3))
		x3 := archsimd.BroadcastFloat32x4(a3[kk])
		c30 = c30.Add(x3.Mul(b0))
		c31 = c31.Add(x3.Mul(b1))
		c32 = c32.Add(x3.Mul(b2))
		c33 = c33.Add(x3.Mul(b3))
	}
	r0 := (*[panelW]float32)(c[0*ldc:])
	archsimd.LoadFloat32x4Array((*[4]float32)(r0[0:4])).Add(c00).StoreArray((*[4]float32)(r0[0:4]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r0[4:8])).Add(c01).StoreArray((*[4]float32)(r0[4:8]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r0[8:12])).Add(c02).StoreArray((*[4]float32)(r0[8:12]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r0[12:16])).Add(c03).StoreArray((*[4]float32)(r0[12:16]))
	r1 := (*[panelW]float32)(c[1*ldc:])
	archsimd.LoadFloat32x4Array((*[4]float32)(r1[0:4])).Add(c10).StoreArray((*[4]float32)(r1[0:4]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r1[4:8])).Add(c11).StoreArray((*[4]float32)(r1[4:8]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r1[8:12])).Add(c12).StoreArray((*[4]float32)(r1[8:12]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r1[12:16])).Add(c13).StoreArray((*[4]float32)(r1[12:16]))
	r2 := (*[panelW]float32)(c[2*ldc:])
	archsimd.LoadFloat32x4Array((*[4]float32)(r2[0:4])).Add(c20).StoreArray((*[4]float32)(r2[0:4]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r2[4:8])).Add(c21).StoreArray((*[4]float32)(r2[4:8]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r2[8:12])).Add(c22).StoreArray((*[4]float32)(r2[8:12]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r2[12:16])).Add(c23).StoreArray((*[4]float32)(r2[12:16]))
	r3 := (*[panelW]float32)(c[3*ldc:])
	archsimd.LoadFloat32x4Array((*[4]float32)(r3[0:4])).Add(c30).StoreArray((*[4]float32)(r3[0:4]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r3[4:8])).Add(c31).StoreArray((*[4]float32)(r3[4:8]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r3[8:12])).Add(c32).StoreArray((*[4]float32)(r3[8:12]))
	archsimd.LoadFloat32x4Array((*[4]float32)(r3[12:16])).Add(c33).StoreArray((*[4]float32)(r3[12:16]))
}

func kern4x16Store(k int, a []float32, lda int, b []float32, c []float32, ldc int) {
	var z archsimd.Float32x4
	a0, a1, a2, a3 := a[:k], a[lda:lda+k], a[2*lda:2*lda+k], a[3*lda:3*lda+k]
	c00, c01, c02, c03 := z, z, z, z
	c10, c11, c12, c13 := z, z, z, z
	c20, c21, c22, c23 := z, z, z, z
	c30, c31, c32, c33 := z, z, z, z
	for kk := 0; kk < k; kk++ {
		bv := (*[panelW]float32)(b[kk*panelW:])
		b0 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[0:4]))
		b1 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[4:8]))
		b2 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[8:12]))
		b3 := archsimd.LoadFloat32x4Array((*[4]float32)(bv[12:16]))
		x0 := archsimd.BroadcastFloat32x4(a0[kk])
		c00 = c00.Add(x0.Mul(b0))
		c01 = c01.Add(x0.Mul(b1))
		c02 = c02.Add(x0.Mul(b2))
		c03 = c03.Add(x0.Mul(b3))
		x1 := archsimd.BroadcastFloat32x4(a1[kk])
		c10 = c10.Add(x1.Mul(b0))
		c11 = c11.Add(x1.Mul(b1))
		c12 = c12.Add(x1.Mul(b2))
		c13 = c13.Add(x1.Mul(b3))
		x2 := archsimd.BroadcastFloat32x4(a2[kk])
		c20 = c20.Add(x2.Mul(b0))
		c21 = c21.Add(x2.Mul(b1))
		c22 = c22.Add(x2.Mul(b2))
		c23 = c23.Add(x2.Mul(b3))
		x3 := archsimd.BroadcastFloat32x4(a3[kk])
		c30 = c30.Add(x3.Mul(b0))
		c31 = c31.Add(x3.Mul(b1))
		c32 = c32.Add(x3.Mul(b2))
		c33 = c33.Add(x3.Mul(b3))
	}
	r0 := (*[panelW]float32)(c[0*ldc:])
	c00.StoreArray((*[4]float32)(r0[0:4]))
	c01.StoreArray((*[4]float32)(r0[4:8]))
	c02.StoreArray((*[4]float32)(r0[8:12]))
	c03.StoreArray((*[4]float32)(r0[12:16]))
	r1 := (*[panelW]float32)(c[1*ldc:])
	c10.StoreArray((*[4]float32)(r1[0:4]))
	c11.StoreArray((*[4]float32)(r1[4:8]))
	c12.StoreArray((*[4]float32)(r1[8:12]))
	c13.StoreArray((*[4]float32)(r1[12:16]))
	r2 := (*[panelW]float32)(c[2*ldc:])
	c20.StoreArray((*[4]float32)(r2[0:4]))
	c21.StoreArray((*[4]float32)(r2[4:8]))
	c22.StoreArray((*[4]float32)(r2[8:12]))
	c23.StoreArray((*[4]float32)(r2[12:16]))
	r3 := (*[panelW]float32)(c[3*ldc:])
	c30.StoreArray((*[4]float32)(r3[0:4]))
	c31.StoreArray((*[4]float32)(r3[4:8]))
	c32.StoreArray((*[4]float32)(r3[8:12]))
	c33.StoreArray((*[4]float32)(r3[12:16]))
}

// SIMD reports the active GEMM kernel.
func SIMD() string { return "wasm simd128" }

func gemvSIMD(a, b []float32, stride int, c []float32) bool { return false }

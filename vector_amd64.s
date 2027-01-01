//go:build !purego

#include "textflag.h"

// Put the source in MAXPS's second operand to preserve NaNs and -0.
TEXT ·reluAVX(SB), NOSPLIT, $0-25
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	CMPB wide+24(FP), $0
	JE small
large:
	VMAXPS (SI), Z0, Z1
	VMOVUPS Z1, (DI)
	ADDQ $64, DI
	ADDQ $64, SI
	SUBQ $16, CX
	CMPQ CX, $16
	JGE large
	TESTQ CX, CX
	JE done
small:
	VMAXPS (SI), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JNZ small
done:
	VZEROUPPER
	RET

TEXT ·scaleAVX(SB), NOSPLIT, $0-20
	MOVQ x+0(FP), SI
	MOVQ n+8(FP), CX
	VBROADCASTSS v+16(FP), Y0
loop:
	VMULPS (SI), Y0, Y1
	VMOVUPS Y1, (SI)
	ADDQ $32, SI
	SUBQ $8, CX
	JNZ loop
	VZEROUPPER
	RET

// Match the scalar float64 normalization before float32 affine steps.
TEXT ·normAVX(SB), NOSPLIT, $0-56
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ scale+16(FP), AX
	MOVQ bias+24(FP), BX
	MOVQ n+32(FP), CX
	VBROADCASTSD mean+40(FP), Y0
	VBROADCASTSD inv+48(FP), Y1
norm:
	VCVTPS2PD (SI), Y2
	VSUBPD Y0, Y2, Y2
	VMULPD Y1, Y2, Y2
	VCVTPD2PSY Y2, X2
	VMULPS (AX), X2, X2
	VADDPS (BX), X2, X2
	VMOVUPS X2, (DI)
	ADDQ $16, SI
	ADDQ $16, DI
	ADDQ $16, AX
	ADDQ $16, BX
	SUBQ $4, CX
	JNZ norm
	VZEROUPPER
	RET

// Keep the multiply and add separate to match the scalar depthwise path.
TEXT ·axpyAVX(SB), NOSPLIT, $0-28
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS a+24(FP), Y0
axpy:
	VMULPS (SI), Y0, Y1
	VADDPS (DI), Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
	JNZ axpy
	VZEROUPPER
	RET

// Clip(x + bias, lo, hi). Use the sum as the second MAXPS/MINPS
// operand to propagate NaNs. The caller handles signed zero bounds.
TEXT ·biasClipAVX(SB), NOSPLIT, $0-28
	MOVQ x+0(FP), SI
	MOVQ n+8(FP), CX
	VBROADCASTSS bias+16(FP), Y0
	VBROADCASTSS lo+20(FP), Y1
	VBROADCASTSS hi+24(FP), Y2
loop:
	VADDPS (SI), Y0, Y3
	VMAXPS Y3, Y1, Y3
	VMINPS Y3, Y2, Y3
	VMOVUPS Y3, (SI)
	ADDQ $32, SI
	SUBQ $8, CX
	JNZ loop
	VZEROUPPER
	RET

//go:build amd64 && !purego

#include "textflag.h"

// Expand eight nibbles per vector. Accumulate each half separately into
// the same four lanes, preserving the scalar summation order.
#define DOT8(packed, offset) \
	VPMOVZXBD packed, Y5; \
	VCVTDQ2PS Y5, Y5; \
	VMULPS offset(SI), Y5, Y5; \
	VEXTRACTF128 $1, Y5, X6; \
	VADDPS X5, X0, X0; \
	VADDPS X6, X0, X0

TEXT ·nibbleDotAVX2(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ w+8(FP), DI
	MOVQ n+16(FP), CX
	MOVL $0x0f0f0f0f, AX
	VMOVD AX, X1
	VPBROADCASTD X1, X1
	VXORPS X0, X0, X0
loop:
	VMOVDQU (DI), X2
	VPSRLW $4, X2, X3
	VPUNPCKLBW X3, X2, X4
	VPUNPCKHBW X3, X2, X2
	VPAND X1, X4, X4
	VPAND X1, X2, X2
	DOT8(X4, 0)
	VPSRLDQ $8, X4, X4
	DOT8(X4, 32)
	DOT8(X2, 64)
	VPSRLDQ $8, X2, X2
	DOT8(X2, 96)
	ADDQ $16, DI
	ADDQ $128, SI
	SUBQ $32, CX
	JNZ loop
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

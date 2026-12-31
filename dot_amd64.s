//go:build !purego
#include "textflag.h"
TEXT ·vnniDot(SB), NOSPLIT, $0-32
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ n+16(FP), CX
	MOVQ s+24(FP), DX
	VPXORD Z0, Z0, Z0
loop:
	VMOVDQU32 (SI), Z1
	VPDPBUSD (DI), Z1, Z0
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $64, CX
	JNZ loop
	VMOVDQU32 Z0, (DX)
	VZEROUPPER
	RET

//go:build !purego

#include "textflag.h"

// One padded channel. Keep the nine weights in registers. Products
// accumulate in the same column-major order as the scalar kernel.
TEXT ·depth3AVX(SB), NOSPLIT, $0-64
	MOVQ x+0(FP), SI
	MOVQ w+8(FP), AX
	MOVQ out+16(FP), DI
	MOVQ pitch+24(FP), R8
	MOVQ h+32(FP), R9
	MOVQ width+40(FP), R10
	MOVQ stepY+48(FP), R11
	MOVQ stepX+56(FP), R12
	SHLQ $2, R8
	SHLQ $2, R11
	VBROADCASTSS 0(AX), Y0
	VBROADCASTSS 12(AX), Y1
	VBROADCASTSS 24(AX), Y2
	VBROADCASTSS 4(AX), Y3
	VBROADCASTSS 16(AX), Y4
	VBROADCASTSS 28(AX), Y5
	VBROADCASTSS 8(AX), Y6
	VBROADCASTSS 20(AX), Y7
	VBROADCASTSS 32(AX), Y8
row:
	XORQ CX, CX
tile:
	LEAQ (SI)(CX*4), AX
	CMPQ R12, $2
	JNE first
	LEAQ (SI)(CX*8), AX
first:
	VMULPS 0(AX), Y0, Y9
	VMULPS 0(AX)(R8*1), Y1, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 0(AX)(R8*2), Y2, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 4(AX), Y3, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 4(AX)(R8*1), Y4, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 4(AX)(R8*2), Y5, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 8(AX), Y6, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 8(AX)(R8*1), Y7, Y11
	VADDPS Y11, Y9, Y9
	VMULPS 8(AX)(R8*2), Y8, Y11
	VADDPS Y11, Y9, Y9
	CMPQ R12, $2
	JNE store
	VMULPS 32(AX), Y0, Y10
	VMULPS 32(AX)(R8*1), Y1, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 32(AX)(R8*2), Y2, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 36(AX), Y3, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 36(AX)(R8*1), Y4, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 36(AX)(R8*2), Y5, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 40(AX), Y6, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 40(AX)(R8*1), Y7, Y11
	VADDPS Y11, Y10, Y10
	VMULPS 40(AX)(R8*2), Y8, Y11
	VADDPS Y11, Y10, Y10
	// Stride two: retain the even lanes of both contiguous results.
	VSHUFPS $0x88, Y10, Y9, Y9
	VPERMQ $0xd8, Y9, Y9
store:
	VMOVUPS Y9, (DI)(CX*4)
	ADDQ $8, CX
	CMPQ CX, R10
	JE nextrow
	// Overlap the last tile instead of writing beyond the row.
	LEAQ -8(R10), DX
	CMPQ CX, DX
	CMOVQGT DX, CX
	JMP tile
nextrow:
	ADDQ R11, SI
	LEAQ (DI)(R10*4), DI
	DECQ R9
	JNZ row
	VZEROUPPER
	RET

// Five rows for one kernel column. R12 points at the fourth source row.
// Separate multiply and add preserve the rounding of the axpy path.
#define COLUMN5(X, A, B, C, D, E) \
	VBROADCASTSS A(AX), Y1; \
	VBROADCASTSS B(AX), Y2; \
	VBROADCASTSS C(AX), Y3; \
	VBROADCASTSS D(AX), Y4; \
	VBROADCASTSS E(AX), Y5; \
	VMULPS X(DX), Y1, Y1; \
	VMULPS X(DX)(R8*1), Y2, Y2; \
	VMULPS X(DX)(R8*2), Y3, Y3; \
	VMULPS X(R12), Y4, Y4; \
	VMULPS X(R12)(R8*1), Y5, Y5; \
	VADDPS Y1, Y0, Y0; \
	VADDPS Y2, Y0, Y0; \
	VADDPS Y3, Y0, Y0; \
	VADDPS Y4, Y0, Y0; \
	VADDPS Y5, Y0, Y0

// One padded channel, horizontal stride one and at least eight columns.
TEXT ·depth5AVX(SB), NOSPLIT, $0-56
	MOVQ x+0(FP), SI
	MOVQ w+8(FP), AX
	MOVQ out+16(FP), DI
	MOVQ pitch+24(FP), R8
	MOVQ h+32(FP), R9
	MOVQ width+40(FP), R10
	MOVQ stepY+48(FP), R11
	SHLQ $2, R8
	SHLQ $2, R11
	LEAQ -8(R10), BX
row5:
	XORQ CX, CX
tile5:
	LEAQ (SI)(CX*4), DX
	LEAQ (DX)(R8*2), R12
	ADDQ R8, R12
	VXORPS Y0, Y0, Y0
	COLUMN5(0, 0, 20, 40, 60, 80)
	COLUMN5(4, 4, 24, 44, 64, 84)
	COLUMN5(8, 8, 28, 48, 68, 88)
	COLUMN5(12, 12, 32, 52, 72, 92)
	COLUMN5(16, 16, 36, 56, 76, 96)
	VMOVUPS Y0, (DI)(CX*4)
	CMPQ CX, BX
	JE next5
	ADDQ $8, CX
	CMPQ CX, BX
	CMOVQGT BX, CX
	JMP tile5
next5:
	ADDQ R11, SI
	LEAQ (DI)(R10*4), DI
	DECQ R9
	JNZ row5
	VZEROUPPER
	RET
#undef COLUMN5

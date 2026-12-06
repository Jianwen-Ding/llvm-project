# RUN: llvm-mc -triple=agx -mcpu=agx-g14c -show-encoding %s | FileCheck %s
# RUN: not llvm-mc -triple=agx -mcpu=agx-g14c -show-encoding --defsym=ERR=1 %s 2>&1 | FileCheck %s --check-prefix=ERR

# simd_matrix_fmadd32 takes each 8x8 fragment as a 64-bit pair of float
# elements, as code generation prints it, so that its assembly assembles to the
# object code generation makes. The encodings are code generation's
# (CodeGen/AGX/matrix-fma-native.ll). Other float operations take no pairs.

simd_matrix_fmadd32 r2_r3, r6_r7, r4_r5, r2_r3
# CHECK: simd_matrix_fmadd32 r2_r3, r6_r7, r4_r5, r2_r3 // encoding: [0x6f,0x09,0x4c,0x8e,0x24,0x44,0x02,0x80]
simd_matrix_fmadd32 r10_r11, r30_r31.neg, r50_r51, r10_r11
# CHECK: simd_matrix_fmadd32 r10_r11, r30_r31.neg, r50_r51, r10_r11 // encoding: [0x6f,0x29,0x7c,0x4e,0x26,0x54,0x22,0x81]
simd_matrix_fmadd16 r4, r6, r8, r10
# CHECK: simd_matrix_fmadd16 r4, r6, r8, r10 // encoding: [0x6f,0x10,0x4c,0x08,0x05,0x54,0x00,0x80]

.ifdef ERR
# ERR: error: invalid instruction
fadd32 r22_r23, r30, r56
.endif

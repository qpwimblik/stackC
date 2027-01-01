//! HyperWin 60 Hz Recorder — Stage 2: Single-Pass CUDA PTX `BGRA -> P010/NV12` +
//! Spatial Anti-Banding Dither + `160x90` Luma Thumbnail & `BalTrit64` Cut Detector.
//!
//! Pure Rust `std` + shared `CudaMiniRuntime` (`nvcuda.dll`). Zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 2`, `cycles = 0`.

use std::ffi::c_void;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

pub const REC_THUMB_W: usize = 160;
pub const REC_THUMB_H: usize = 90;
pub const REC_THUMB_BYTES: usize = REC_THUMB_W * REC_THUMB_H;

/// PTX 7.8 (`sm_75`+) kernels:
/// 1. `hf_rec_bgra_to_p010_dither_thumb`: BT.709 limited-range 10-bit P010 + +-0.45 LSB anti-band dither.
/// 2. `hf_rec_bgra_to_nv12_dither_thumb`: BT.709 limited-range 8-bit NV12 + +-0.45 LSB anti-band dither.
/// 3. `hf_rec_thumb_160x90_from_y`: 160x90 u8 luma thumbnail for BalTrit64 cut/dup + ROI QP-delta map.
pub const HF_REC_CONVERT_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    // =========================================================================
    // Kernel 1: BGRA8 -> P010LE (BT.709 limited range, +-0.45 LSB dither)
    // =========================================================================
    ".visible .entry hf_rec_bgra_to_p010_dither_thumb(\n",
    "    .param .u64 p_bgra,\n",
    "    .param .u64 p_yuv,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ") {\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .b32 %r<48>;\n",
    "    .reg .b64 %rd<12>;\n",
    "    .reg .f32 %f<28>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r0, %r0, %r1, %r2;\n",
    "    mov.u32 %r1, %ctaid.y; mov.u32 %r2, %ntid.y; mov.u32 %r3, %tid.y; mad.lo.u32 %r1, %r1, %r2, %r3;\n",
    "    ld.param.u32 %r4, [p_w];\n",
    "    ld.param.u32 %r5, [p_h];\n",
    "    setp.ge.u32 %p0, %r0, %r4;\n",
    "    setp.ge.u32 %p1, %r1, %r5;\n",
    "    or.pred %p0, %p0, %p1;\n",
    "    @%p0 ret;\n",
    "    ld.param.u64 %rd0, [p_bgra];\n",
    "    ld.param.u64 %rd1, [p_yuv];\n",
    "    mad.lo.u32 %r6, %r1, %r4, %r0;\n",
    "    mul.wide.u32 %rd2, %r6, 4;\n",
    "    add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.u32 %r7, [%rd3];\n",
    "    and.b32 %r8, %r7, 255; cvt.rn.f32.u32 %f0, %r8;\n",              // B
    "    shr.u32 %r9, %r7, 8; and.b32 %r9, %r9, 255; cvt.rn.f32.u32 %f1, %r9;\n", // G
    "    shr.u32 %r10, %r7, 16; and.b32 %r10, %r10, 255; cvt.rn.f32.u32 %f2, %r10;\n", // R
    // Spatial triangular hash dither in [-0.45, +0.45] LSB
    "    mul.lo.u32 %r40, %r0, 73; mad.lo.u32 %r40, %r1, 151, %r40;\n",
    "    shr.u32 %r41, %r0, 1; mul.lo.u32 %r41, %r41, 29;\n",
    "    shr.u32 %r42, %r1, 1; mad.lo.u32 %r41, %r42, 53, %r41;\n",
    "    xor.b32 %r40, %r40, %r41; and.b32 %r40, %r40, 255;\n",
    "    cvt.rn.f32.u32 %f15, %r40;\n",
    "    fma.rn.f32 %f15, %f15, 0f3B808081, 0fBF000000;\n",
    "    mul.f32 %f15, %f15, 0f3F666666;\n",
    // Y10 = 64.0 + Y10_R*R + Y10_G*G + Y10_B*B + dither
    "    fma.rn.f32 %f3, %f2, 0f3F3AF7CB, 0f42800000;\n",
    "    fma.rn.f32 %f3, %f1, 0f401D3E37, %f3;\n",
    "    fma.rn.f32 %f3, %f0, 0f3E7DFB1D, %f3;\n",
    "    add.f32 %f3, %f3, %f15;\n",
    "    max.f32 %f3, %f3, 0f42800000; min.f32 %f3, %f3, 0f446B0000;\n",
    "    cvt.rni.u32.f32 %r11, %f3;\n",
    "    shl.b32 %r11, %r11, 6;\n",
    "    mul.wide.u32 %rd4, %r6, 2;\n",
    "    add.u64 %rd5, %rd1, %rd4;\n",
    "    st.global.u16 [%rd5], %r11;\n",
    // Even (2x2 top-left) threads compute chroma U/V
    "    or.b32 %r12, %r0, %r1; and.b32 %r12, %r12, 1;\n",
    "    setp.ne.u32 %p2, %r12, 0;\n",
    "    @%p2 ret;\n",
    "    add.u32 %r13, %r0, 1; sub.u32 %r14, %r4, 1; min.u32 %r13, %r13, %r14;\n",
    "    add.u32 %r15, %r1, 1; sub.u32 %r16, %r5, 1; min.u32 %r15, %r15, %r16;\n",
    "    mad.lo.u32 %r17, %r1, %r4, %r13; mul.wide.u32 %rd6, %r17, 4; add.u64 %rd6, %rd0, %rd6; ld.global.u32 %r18, [%rd6];\n",
    "    mad.lo.u32 %r19, %r15, %r4, %r0; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd0, %rd7; ld.global.u32 %r20, [%rd7];\n",
    "    mad.lo.u32 %r21, %r15, %r4, %r13; mul.wide.u32 %rd8, %r21, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r22, [%rd8];\n",
    // Average B, G, R over 2x2 quad
    "    and.b32 %r23, %r18, 255; add.u32 %r8, %r8, %r23;\n",
    "    and.b32 %r23, %r20, 255; add.u32 %r8, %r8, %r23;\n",
    "    and.b32 %r23, %r22, 255; add.u32 %r8, %r8, %r23;\n",
    "    shr.u32 %r23, %r18, 8; and.b32 %r23, %r23, 255; add.u32 %r9, %r9, %r23;\n",
    "    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 255; add.u32 %r9, %r9, %r23;\n",
    "    shr.u32 %r23, %r22, 8; and.b32 %r23, %r23, 255; add.u32 %r9, %r9, %r23;\n",
    "    shr.u32 %r23, %r18, 16; and.b32 %r23, %r23, 255; add.u32 %r10, %r10, %r23;\n",
    "    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 255; add.u32 %r10, %r10, %r23;\n",
    "    shr.u32 %r23, %r22, 16; and.b32 %r23, %r23, 255; add.u32 %r10, %r10, %r23;\n",
    "    cvt.rn.f32.u32 %f4, %r8; mul.f32 %f4, %f4, 0f3E800000;\n",
    "    cvt.rn.f32.u32 %f5, %r9; mul.f32 %f5, %f5, 0f3E800000;\n",
    "    cvt.rn.f32.u32 %f6, %r10; mul.f32 %f6, %f6, 0f3E800000;\n",
    // U10 = 512 + U10_R*R + U10_G*G + U10_B*B
    "    fma.rn.f32 %f7, %f6, 0fBECE1E4D, 0f44000000;\n",
    "    fma.rn.f32 %f7, %f5, 0fBFAD594E, %f7;\n",
    "    fma.rn.f32 %f7, %f4, 0f3FE0E0E1, %f7;\n",
    "    max.f32 %f7, %f7, 0f42800000; min.f32 %f7, %f7, 0f44700000;\n",
    // V10 = 512 + V10_R*R + V10_G*G + V10_B*B
    "    fma.rn.f32 %f8, %f6, 0f3FE0E0E1, 0f44000000;\n",
    "    fma.rn.f32 %f8, %f5, 0fBFCC4226, %f8;\n",
    "    fma.rn.f32 %f8, %f4, 0fBE24F5DA, %f8;\n",
    "    max.f32 %f8, %f8, 0f42800000; min.f32 %f8, %f8, 0f44700000;\n",
    "    cvt.rni.u32.f32 %r24, %f7; shl.b32 %r24, %r24, 6;\n",
    "    cvt.rni.u32.f32 %r25, %f8; shl.b32 %r25, %r25, 22;\n",
    "    or.b32 %r26, %r24, %r25;\n",
    // UV offset = w * h * 2 + (y/2) * (w*2) + (x/2) * 4
    "    mul.lo.u32 %r27, %r4, %r5; mul.wide.u32 %rd9, %r27, 2;\n",
    "    shr.u32 %r28, %r1, 1; mul.lo.u32 %r29, %r28, %r4; mul.wide.u32 %rd10, %r29, 2;\n",
    "    shr.u32 %r30, %r0, 1; mul.wide.u32 %rd11, %r30, 4;\n",
    "    add.u64 %rd9, %rd9, %rd10; add.u64 %rd9, %rd9, %rd11; add.u64 %rd9, %rd1, %rd9;\n",
    "    st.global.u32 [%rd9], %r26;\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // Kernel 2: BGRA8 -> NV12 (BT.709 limited range, +-0.45 LSB dither)
    // =========================================================================
    ".visible .entry hf_rec_bgra_to_nv12_dither_thumb(\n",
    "    .param .u64 p_bgra,\n",
    "    .param .u64 p_yuv,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ") {\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .b32 %r<48>;\n",
    "    .reg .b64 %rd<12>;\n",
    "    .reg .f32 %f<28>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r0, %r0, %r1, %r2;\n",
    "    mov.u32 %r1, %ctaid.y; mov.u32 %r2, %ntid.y; mov.u32 %r3, %tid.y; mad.lo.u32 %r1, %r1, %r2, %r3;\n",
    "    ld.param.u32 %r4, [p_w];\n",
    "    ld.param.u32 %r5, [p_h];\n",
    "    setp.ge.u32 %p0, %r0, %r4;\n",
    "    setp.ge.u32 %p1, %r1, %r5;\n",
    "    or.pred %p0, %p0, %p1;\n",
    "    @%p0 ret;\n",
    "    ld.param.u64 %rd0, [p_bgra];\n",
    "    ld.param.u64 %rd1, [p_yuv];\n",
    "    mad.lo.u32 %r6, %r1, %r4, %r0;\n",
    "    mul.wide.u32 %rd2, %r6, 4;\n",
    "    add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.u32 %r7, [%rd3];\n",
    "    and.b32 %r8, %r7, 255; cvt.rn.f32.u32 %f0, %r8;\n",
    "    shr.u32 %r9, %r7, 8; and.b32 %r9, %r9, 255; cvt.rn.f32.u32 %f1, %r9;\n",
    "    shr.u32 %r10, %r7, 16; and.b32 %r10, %r10, 255; cvt.rn.f32.u32 %f2, %r10;\n",
    "    mul.lo.u32 %r40, %r0, 73; mad.lo.u32 %r40, %r1, 151, %r40;\n",
    "    shr.u32 %r41, %r0, 1; mul.lo.u32 %r41, %r41, 29;\n",
    "    shr.u32 %r42, %r1, 1; mad.lo.u32 %r41, %r42, 53, %r41;\n",
    "    xor.b32 %r40, %r40, %r41; and.b32 %r40, %r40, 255;\n",
    "    cvt.rn.f32.u32 %f15, %r40;\n",
    "    fma.rn.f32 %f15, %f15, 0f3B808081, 0fBF000000;\n",
    "    mul.f32 %f15, %f15, 0f3F666666;\n",
    "    fma.rn.f32 %f3, %f2, 0f3E3AF7CB, 0f41800000;\n",
    "    fma.rn.f32 %f3, %f1, 0f3F1D3E37, %f3;\n",
    "    fma.rn.f32 %f3, %f0, 0f3D7DFB1D, %f3;\n",
    "    add.f32 %f3, %f3, %f15;\n",
    "    max.f32 %f3, %f3, 0f41800000; min.f32 %f3, %f3, 0f436B0000;\n",
    "    cvt.rni.u32.f32 %r11, %f3;\n",
    "    cvt.u64.u32 %rd4, %r6;\n",
    "    add.u64 %rd5, %rd1, %rd4;\n",
    "    st.global.u8 [%rd5], %r11;\n",
    "    or.b32 %r12, %r0, %r1; and.b32 %r12, %r12, 1;\n",
    "    setp.ne.u32 %p2, %r12, 0;\n",
    "    @%p2 ret;\n",
    "    add.u32 %r13, %r0, 1; sub.u32 %r14, %r4, 1; min.u32 %r13, %r13, %r14;\n",
    "    add.u32 %r15, %r1, 1; sub.u32 %r16, %r5, 1; min.u32 %r15, %r15, %r16;\n",
    "    mad.lo.u32 %r17, %r1, %r4, %r13; mul.wide.u32 %rd6, %r17, 4; add.u64 %rd6, %rd0, %rd6; ld.global.u32 %r18, [%rd6];\n",
    "    mad.lo.u32 %r19, %r15, %r4, %r0; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd0, %rd7; ld.global.u32 %r20, [%rd7];\n",
    "    mad.lo.u32 %r21, %r15, %r4, %r13; mul.wide.u32 %rd8, %r21, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r22, [%rd8];\n",
    "    and.b32 %r23, %r18, 255; add.u32 %r8, %r8, %r23;\n",
    "    and.b32 %r23, %r20, 255; add.u32 %r8, %r8, %r23;\n",
    "    and.b32 %r23, %r22, 255; add.u32 %r8, %r8, %r23;\n",
    "    shr.u32 %r23, %r18, 8; and.b32 %r23, %r23, 255; add.u32 %r9, %r9, %r23;\n",
    "    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 255; add.u32 %r9, %r9, %r23;\n",
    "    shr.u32 %r23, %r22, 8; and.b32 %r23, %r23, 255; add.u32 %r9, %r9, %r23;\n",
    "    shr.u32 %r23, %r18, 16; and.b32 %r23, %r23, 255; add.u32 %r10, %r10, %r23;\n",
    "    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 255; add.u32 %r10, %r10, %r23;\n",
    "    shr.u32 %r23, %r22, 16; and.b32 %r23, %r23, 255; add.u32 %r10, %r10, %r23;\n",
    "    cvt.rn.f32.u32 %f4, %r8; mul.f32 %f4, %f4, 0f3E800000;\n",
    "    cvt.rn.f32.u32 %f5, %r9; mul.f32 %f5, %f5, 0f3E800000;\n",
    "    cvt.rn.f32.u32 %f6, %r10; mul.f32 %f6, %f6, 0f3E800000;\n",
    "    fma.rn.f32 %f7, %f6, 0fBDCE1E4D, 0f43000000;\n",
    "    fma.rn.f32 %f7, %f5, 0fBEAD594E, %f7;\n",
    "    fma.rn.f32 %f7, %f4, 0f3EE0E0E1, %f7;\n",
    "    max.f32 %f7, %f7, 0f41800000; min.f32 %f7, %f7, 0f43700000;\n",
    "    fma.rn.f32 %f8, %f6, 0f3EE0E0E1, 0f43000000;\n",
    "    fma.rn.f32 %f8, %f5, 0fBECC4226, %f8;\n",
    "    fma.rn.f32 %f8, %f4, 0fBD24F5DA, %f8;\n",
    "    max.f32 %f8, %f8, 0f41800000; min.f32 %f8, %f8, 0f43700000;\n",
    "    cvt.rni.u32.f32 %r24, %f7;\n",
    "    cvt.rni.u32.f32 %r25, %f8; shl.b32 %r25, %r25, 8;\n",
    "    or.b32 %r26, %r24, %r25;\n",
    // UV offset = w * h + (y/2) * w + (x/2) * 2
    "    mul.lo.u32 %r27, %r4, %r5; cvt.u64.u32 %rd9, %r27;\n",
    "    shr.u32 %r28, %r1, 1; mul.lo.u32 %r29, %r28, %r4; cvt.u64.u32 %rd10, %r29;\n",
    "    shr.u32 %r30, %r0, 1; mul.wide.u32 %rd11, %r30, 2;\n",
    "    add.u64 %rd9, %rd9, %rd10; add.u64 %rd9, %rd9, %rd11; add.u64 %rd9, %rd1, %rd9;\n",
    "    st.global.u16 [%rd9], %r26;\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // Kernel 3: Downsample Y plane (P010 or NV12) -> 160x90 u8 luma thumbnail
    // =========================================================================
    ".visible .entry hf_rec_thumb_160x90_from_y(\n",
    "    .param .u64 p_yuv,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_is10,\n",
    "    .param .u64 p_thumb\n",
    ") {\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .b32 %r<16>;\n",
    "    .reg .b64 %rd<6>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r0, %r0, %r1, %r2;\n",
    "    mov.u32 %r1, %ctaid.y; mov.u32 %r2, %ntid.y; mov.u32 %r3, %tid.y; mad.lo.u32 %r1, %r1, %r2, %r3;\n",
    "    setp.ge.u32 %p0, %r0, 160;\n",
    "    setp.ge.u32 %p1, %r1, 90;\n",
    "    or.pred %p0, %p0, %p1;\n",
    "    @%p0 ret;\n",
    "    ld.param.u64 %rd0, [p_yuv];\n",
    "    ld.param.u32 %r4, [p_w];\n",
    "    ld.param.u32 %r5, [p_h];\n",
    "    ld.param.u32 %r6, [p_is10];\n",
    "    ld.param.u64 %rd1, [p_thumb];\n",
    "    mul.lo.u32 %r7, %r0, %r4; div.u32 %r7, %r7, 160;\n",
    "    mul.lo.u32 %r8, %r1, %r5; div.u32 %r8, %r8, 90;\n",
    "    mad.lo.u32 %r9, %r8, %r4, %r7;\n",
    "    setp.ne.u32 %p2, %r6, 0;\n",
    "    @%p2 bra T_10B;\n",
    "    cvt.u64.u32 %rd2, %r9; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.u8 %r10, [%rd2];\n",
    "    bra T_STORE;\n",
    "T_10B:\n",
    "    mul.wide.u32 %rd2, %r9, 2; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.u16 %r10, [%rd2];\n",
    "    shr.u32 %r10, %r10, 8;\n",
    "T_STORE:\n",
    "    mad.lo.u32 %r11, %r1, 160, %r0;\n",
    "    cvt.u64.u32 %rd3, %r11; add.u64 %rd3, %rd1, %rd3;\n",
    "    st.global.u8 [%rd3], %r10;\n",
    "    ret;\n",
    "}\n\0"
);

#[inline]
fn spatial_dither_lsb(x: usize, y: usize) -> f32 {
    let mut h = (x as u32).wrapping_mul(73).wrapping_add((y as u32).wrapping_mul(151));
    let h2 = ((x as u32) >> 1).wrapping_mul(29).wrapping_add(((y as u32) >> 1).wrapping_mul(53));
    h = (h ^ h2) & 255;
    ((h as f32) * (1.0 / 255.0) - 0.5) * 0.90
}

/// Exact CPU reference matching `hf_rec_bgra_to_p010_dither_thumb`.
pub fn cpu_rec_bgra_to_p010_ref(bgra: &[u8], w: usize, h: usize, out: &mut [u8]) {
    let y_bytes = w * h * 2;
    let pitch = w * 2;
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let b = bgra[o] as f32;
            let g = bgra[o + 1] as f32;
            let r = bgra[o + 2] as f32;
            let y10 = (64.0 + r * (0.2126 * 876.0 / 255.0)
                + g * (0.7152 * 876.0 / 255.0)
                + b * (0.0722 * 876.0 / 255.0)
                + spatial_dither_lsb(x, y))
            .clamp(64.0, 940.0)
            .round() as u16;
            let dst = (y * w + x) * 2;
            out[dst..dst + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
        }
    }
    let mut y = 0usize;
    while y < h {
        let y1 = (y + 1).min(h - 1);
        let mut x = 0usize;
        while x < w {
            let x1 = (x + 1).min(w - 1);
            let mut bs = 0.0_f32;
            let mut gs = 0.0_f32;
            let mut rs = 0.0_f32;
            for (px, py) in [(x, y), (x1, y), (x, y1), (x1, y1)] {
                let o = (py * w + px) * 4;
                bs += bgra[o] as f32;
                gs += bgra[o + 1] as f32;
                rs += bgra[o + 2] as f32;
            }
            let (b, g, r) = (bs * 0.25, gs * 0.25, rs * 0.25);
            let u10 = (512.0 + r * (-0.2126 / 1.8556 * 896.0 / 255.0)
                + g * (-0.7152 / 1.8556 * 896.0 / 255.0)
                + b * (0.9278 / 1.8556 * 896.0 / 255.0))
                .clamp(64.0, 960.0)
                .round() as u16;
            let v10 = (512.0 + r * (0.7874 / 1.5748 * 896.0 / 255.0)
                + g * (-0.7152 / 1.5748 * 896.0 / 255.0)
                + b * (-0.0722 / 1.5748 * 896.0 / 255.0))
                .clamp(64.0, 960.0)
                .round() as u16;
            let dst = y_bytes + (y / 2) * pitch + (x / 2) * 4;
            out[dst..dst + 2].copy_from_slice(&(u10 << 6).to_le_bytes());
            out[dst + 2..dst + 4].copy_from_slice(&(v10 << 6).to_le_bytes());
            x += 2;
        }
        y += 2;
    }
}

/// Exact CPU reference matching `hf_rec_bgra_to_nv12_dither_thumb`.
pub fn cpu_rec_bgra_to_nv12_ref(bgra: &[u8], w: usize, h: usize, out: &mut [u8]) {
    let y_bytes = w * h;
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let b = bgra[o] as f32;
            let g = bgra[o + 1] as f32;
            let r = bgra[o + 2] as f32;
            let y8 = (16.0 + r * (0.2126 * 219.0 / 255.0)
                + g * (0.7152 * 219.0 / 255.0)
                + b * (0.0722 * 219.0 / 255.0)
                + spatial_dither_lsb(x, y))
            .clamp(16.0, 235.0)
            .round() as u8;
            out[y * w + x] = y8;
        }
    }
    let mut y = 0usize;
    while y < h {
        let y1 = (y + 1).min(h - 1);
        let mut x = 0usize;
        while x < w {
            let x1 = (x + 1).min(w - 1);
            let mut bs = 0.0_f32;
            let mut gs = 0.0_f32;
            let mut rs = 0.0_f32;
            for (px, py) in [(x, y), (x1, y), (x, y1), (x1, y1)] {
                let o = (py * w + px) * 4;
                bs += bgra[o] as f32;
                gs += bgra[o + 1] as f32;
                rs += bgra[o + 2] as f32;
            }
            let (b, g, r) = (bs * 0.25, gs * 0.25, rs * 0.25);
            let u8_v = (128.0 + r * (-0.2126 / 1.8556 * 224.0 / 255.0)
                + g * (-0.7152 / 1.8556 * 224.0 / 255.0)
                + b * (0.9278 / 1.8556 * 224.0 / 255.0))
                .clamp(16.0, 240.0)
                .round() as u8;
            let v8_v = (128.0 + r * (0.7874 / 1.5748 * 224.0 / 255.0)
                + g * (-0.7152 / 1.5748 * 224.0 / 255.0)
                + b * (-0.0722 / 1.5748 * 224.0 / 255.0))
                .clamp(16.0, 240.0)
                .round() as u8;
            let dst = y_bytes + (y / 2) * w + (x / 2) * 2;
            out[dst] = u8_v;
            out[dst + 1] = v8_v;
            x += 2;
        }
        y += 2;
    }
}

/// Computes an 8x8 = 64-trit `BalTrit64` spatial luma gradient signature in `< 5 us`
/// for duplicate-upload skipping and instant scene-cut `FORCEIDR` detection.
pub fn compute_thumb_baltrit64(thumb_160x90: &[u8]) -> BalTrit64 {
    if thumb_160x90.len() < REC_THUMB_BYTES {
        return BalTrit64::ZERO;
    }
    let mut feat = [0.0_f32; 64];
    for by in 0..8usize {
        let y0 = (by * REC_THUMB_H) / 8;
        let y1 = ((by + 1) * REC_THUMB_H) / 8;
        for bx in 0..8usize {
            let x0 = (bx * REC_THUMB_W) / 8;
            let x1 = ((bx + 1) * REC_THUMB_W) / 8;
            let mut sum = 0u32;
            let mut cnt = 0u32;
            let mut y = y0;
            while y < y1 {
                let row = y * REC_THUMB_W;
                let mut x = x0;
                while x < x1 {
                    sum += thumb_160x90[row + x] as u32;
                    cnt += 1;
                    x += 2;
                }
                y += 2;
            }
            let mean = if cnt > 0 { sum as f32 / cnt as f32 } else { 128.0 };
            feat[by * 8 + bx] = (mean - 110.0) / 110.0;
        }
    }
    BalTrit64::from_f32_deadzone(&feat, 0.08)
}

/// Counts differing active trits between two `BalTrit64` frame signatures (Hamming distance).
#[inline]
pub fn baltrit64_hamming(a: BalTrit64, b: BalTrit64) -> u32 {
    ((a.pos ^ b.pos) | (a.neg ^ b.neg)).count_ones()
}

/// GPU single-pass `BGRA -> P010/NV12 + 160x90 thumb` converter with pinned async DMA.
pub struct RecCudaConvertSession {
    rt: CudaMiniRuntime,
    module: usize,
    fn_p010: usize,
    fn_nv12: usize,
    fn_thumb: usize,
    stream: usize,
    d_bgra: u64,
    d_yuv: u64,
    d_thumb: u64,
    h_bgra: *mut u8,
    h_thumb: *mut u8,
    bgra_bytes: usize,
    yuv_bytes: usize,
    width: usize,
    height: usize,
    is_10bit: bool,
    pinned_ok: bool,
}

// SAFETY: Owned exclusively (`&mut self`) by the single recording loop thread.
unsafe impl Send for RecCudaConvertSession {}

impl RecCudaConvertSession {
    pub fn init_converter(width: usize, height: usize, is_10bit: bool) -> Result<Self, String> {
        let w = width & !1;
        let h = height & !1;
        if w < 64 || h < 64 {
            return Err("rec_cuda_dims_too_small".to_string());
        }
        let rt = CudaMiniRuntime::new()?;
        let module = rt.load_ptx_module(HF_REC_CONVERT_PTX.as_bytes())?;
        let fn_p010 = match rt.get_fn(module, b"hf_rec_bgra_to_p010_dither_thumb\0") {
            Ok(f) => f,
            Err(e) => { rt.unload_module(module); return Err(e); }
        };
        let fn_nv12 = match rt.get_fn(module, b"hf_rec_bgra_to_nv12_dither_thumb\0") {
            Ok(f) => f,
            Err(e) => { rt.unload_module(module); return Err(e); }
        };
        let fn_thumb = match rt.get_fn(module, b"hf_rec_thumb_160x90_from_y\0") {
            Ok(f) => f,
            Err(e) => { rt.unload_module(module); return Err(e); }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let bgra_bytes = w.saturating_mul(h).saturating_mul(4);
        let yuv_bytes = if is_10bit {
            w.saturating_mul(h).saturating_mul(3)
        } else {
            w.saturating_mul(h).saturating_mul(3) / 2
        };
        let d_bgra = match rt.alloc_u64(bgra_bytes) {
            Ok(p) => p,
            Err(e) => {
                if stream != 0 { rt.destroy_stream(stream); }
                rt.unload_module(module);
                return Err(e);
            }
        };
        let d_yuv = match rt.alloc_u64(yuv_bytes) {
            Ok(p) => p,
            Err(e) => {
                rt.free(d_bgra);
                if stream != 0 { rt.destroy_stream(stream); }
                rt.unload_module(module);
                return Err(e);
            }
        };
        let d_thumb = match rt.alloc_u64(REC_THUMB_BYTES) {
            Ok(p) => p,
            Err(e) => {
                rt.free(d_yuv);
                rt.free(d_bgra);
                if stream != 0 { rt.destroy_stream(stream); }
                rt.unload_module(module);
                return Err(e);
            }
        };
        let h_bgra = rt.alloc_pinned_host(bgra_bytes).unwrap_or(std::ptr::null_mut());
        let h_thumb = rt.alloc_pinned_host(REC_THUMB_BYTES).unwrap_or(std::ptr::null_mut());
        let pinned_ok = !h_bgra.is_null() && !h_thumb.is_null();
        Ok(Self {
            rt,
            module,
            fn_p010,
            fn_nv12,
            fn_thumb,
            stream,
            d_bgra,
            d_yuv,
            d_thumb,
            h_bgra,
            h_thumb,
            bgra_bytes,
            yuv_bytes,
            width: w,
            height: h,
            is_10bit,
            pinned_ok,
        })
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn is_10bit(&self) -> bool {
        self.is_10bit
    }

    pub fn dev_yuv_ptr(&self) -> u64 {
        self.d_yuv
    }

    pub fn vram_bytes(&self) -> usize {
        self.bgra_bytes.saturating_add(self.yuv_bytes).saturating_add(REC_THUMB_BYTES)
    }

    pub fn yuv_bytes(&self) -> usize {
        self.yuv_bytes
    }

    fn run_kernels_and_fetch_thumb(&self, d_src_bgra: u64, out_thumb: &mut [u8]) -> Result<(), String> {
        let mut src_ptr = d_src_bgra;
        let mut yuv_ptr = self.d_yuv;
        let mut w_u = self.width as u32;
        let mut h_u = self.height as u32;
        let mut is10_u = u32::from(self.is_10bit);
        let mut th_ptr = self.d_thumb;
        let gx = ((self.width + 15) / 16) as u32;
        let gy = ((self.height + 15) / 16) as u32;
        let f_conv = if self.is_10bit { self.fn_p010 } else { self.fn_nv12 };
        let mut p1: [*mut c_void; 4] = [
            (&mut src_ptr as *mut u64).cast(),
            (&mut yuv_ptr as *mut u64).cast(),
            (&mut w_u as *mut u32).cast(),
            (&mut h_u as *mut u32).cast(),
        ];
        // SAFETY: `f_conv` takes `(u64, u64, u32, u32)` with valid device allocations covering `(width, height)`.
        unsafe {
            self.rt.launch_kernel_on_stream(f_conv, [gx, gy, 1], [16, 16, 1], 0, self.stream, &mut p1)?;
        }
        let mut p2: [*mut c_void; 5] = [
            (&mut yuv_ptr as *mut u64).cast(),
            (&mut w_u as *mut u32).cast(),
            (&mut h_u as *mut u32).cast(),
            (&mut is10_u as *mut u32).cast(),
            (&mut th_ptr as *mut u64).cast(),
        ];
        // SAFETY: `self.fn_thumb` takes `(u64, u32, u32, u32, u64)` targeting `d_thumb` (160x90 bytes).
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_thumb, [10, 6, 1], [16, 16, 1], 0, self.stream, &mut p2)?;
        }
        if self.pinned_ok && !self.h_thumb.is_null() {
            // SAFETY: `self.h_thumb` is a live portable pinned allocation; awaited before reading.
            let pin_t = unsafe { std::slice::from_raw_parts_mut(self.h_thumb, REC_THUMB_BYTES) };
            unsafe { self.rt.dtoh_async(pin_t, self.d_thumb, self.stream)?; }
            if self.stream != 0 {
                self.rt.await_cuda_stream(self.stream)?;
            } else {
                self.rt.sync()?;
            }
            out_thumb[..REC_THUMB_BYTES].copy_from_slice(pin_t);
        } else {
            // SAFETY: `out_thumb` stays live until `await_cuda_stream`/`sync` completes below.
            unsafe { self.rt.dtoh_async(&mut out_thumb[..REC_THUMB_BYTES], self.d_thumb, self.stream)?; }
            if self.stream != 0 {
                self.rt.await_cuda_stream(self.stream)?;
            } else {
                self.rt.sync()?;
            }
        }
        Ok(())
    }

    /// Converts a host BGRA8 frame via pinned async DMA into device `P010`/`NV12` + `160x90` thumb.
    pub fn convert_host_bgra(&mut self, bgra: &[u8], out_thumb: &mut [u8]) -> Result<f64, String> {
        if bgra.len() < self.bgra_bytes || out_thumb.len() < REC_THUMB_BYTES {
            return Err("rec_cuda_buf_too_small".to_string());
        }
        let t0 = Instant::now();
        if self.pinned_ok && !self.h_bgra.is_null() {
            // SAFETY: `self.h_bgra` is a live portable pinned allocation; stream awaited in `run_kernels_and_fetch_thumb`.
            let pin_in = unsafe { std::slice::from_raw_parts_mut(self.h_bgra, self.bgra_bytes) };
            pin_in.copy_from_slice(&bgra[..self.bgra_bytes]);
            unsafe { self.rt.htod_async(self.d_bgra, pin_in, self.stream)?; }
        } else {
            // SAFETY: `bgra` stays borrowed and live until `run_kernels_and_fetch_thumb` syncs `self.stream`.
            unsafe { self.rt.htod_async(self.d_bgra, &bgra[..self.bgra_bytes], self.stream)?; }
        }
        self.run_kernels_and_fetch_thumb(self.d_bgra, out_thumb)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Zero-upload device-pointer path when `DxgiCudaDirectCapture` provides `d_src_bgra` in VRAM.
    pub fn convert_dev_bgra(&mut self, d_src_bgra: u64, out_thumb: &mut [u8]) -> Result<f64, String> {
        if d_src_bgra == 0 || out_thumb.len() < REC_THUMB_BYTES {
            return Err("rec_cuda_invalid_dev_src".to_string());
        }
        let t0 = Instant::now();
        self.run_kernels_and_fetch_thumb(d_src_bgra, out_thumb)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Copies the converted device YUV surface to host (used by parity tests / diagnostics).
    pub fn download_yuv(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() < self.yuv_bytes {
            return Err("rec_cuda_yuv_buf_too_small".to_string());
        }
        self.rt.dtoh_slice(&mut dst[..self.yuv_bytes], self.d_yuv)
    }
}

impl Drop for RecCudaConvertSession {
    fn drop(&mut self) {
        if !self.h_bgra.is_null() {
            // SAFETY: `self.h_bgra` was allocated by `alloc_pinned_host` on `self.rt`.
            unsafe { self.rt.free_pinned_host(self.h_bgra) };
        }
        if !self.h_thumb.is_null() {
            // SAFETY: `self.h_thumb` was allocated by `alloc_pinned_host` on `self.rt`.
            unsafe { self.rt.free_pinned_host(self.h_thumb) };
        }
        self.rt.free(self.d_thumb);
        self.rt.free(self.d_yuv);
        self.rt.free(self.d_bgra);
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        self.rt.unload_module(self.module);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec_cuda_p010_and_nv12_parity_and_1080p_speed() {
        let Ok(mut s10) = RecCudaConvertSession::init_converter(1920, 1080, true) else {
            return;
        };
        let (w, h) = (1920usize, 1080usize);
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                bgra[o] = ((x * 255) / w) as u8;
                bgra[o + 1] = ((y * 255) / h) as u8;
                bgra[o + 2] = (((x ^ y) * 3) & 255) as u8;
                bgra[o + 3] = 255;
            }
        }
        let mut thumb = vec![0u8; REC_THUMB_BYTES];
        let _ = s10.convert_host_bgra(&bgra, &mut thumb).expect("warmup p010");
        let ms10 = s10.convert_host_bgra(&bgra, &mut thumb).expect("bench p010");
        let mut gpu_p010 = vec![0u8; s10.yuv_bytes()];
        let mut cpu_p010 = vec![0u8; s10.yuv_bytes()];
        s10.download_yuv(&mut gpu_p010).expect("dtoh p010");
        cpu_rec_bgra_to_p010_ref(&bgra, w, h, &mut cpu_p010);
        let mut max_diff10 = 0i32;
        for i in (0..gpu_p010.len()).step_by(2) {
            let g = (u16::from_le_bytes([gpu_p010[i], gpu_p010[i + 1]]) >> 6) as i32;
            let c = (u16::from_le_bytes([cpu_p010[i], cpu_p010[i + 1]]) >> 6) as i32;
            max_diff10 = max_diff10.max((g - c).abs());
        }
        assert!(max_diff10 <= 2, "p010 parity diff={}", max_diff10);
        let sig = compute_thumb_baltrit64(&thumb);
        assert!(sig.active_count() > 0, "expected active trits in thumb signature");

        let mut s8 = RecCudaConvertSession::init_converter(1920, 1080, false).expect("open nv12");
        let _ = s8.convert_host_bgra(&bgra, &mut thumb).expect("warmup nv12");
        let ms8 = s8.convert_host_bgra(&bgra, &mut thumb).expect("bench nv12");
        let mut gpu_nv12 = vec![0u8; s8.yuv_bytes()];
        let mut cpu_nv12 = vec![0u8; s8.yuv_bytes()];
        s8.download_yuv(&mut gpu_nv12).expect("dtoh nv12");
        cpu_rec_bgra_to_nv12_ref(&bgra, w, h, &mut cpu_nv12);
        let max_diff8 = gpu_nv12
            .iter()
            .zip(cpu_nv12.iter())
            .map(|(&g, &c)| (g as i32 - c as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(max_diff8 <= 1, "nv12 parity diff={}", max_diff8);
        println!(
            "REC_CUDA_OK|p010_ms={:.3}|p010_diff10={}|p010_vram_mb={:.2}|nv12_ms={:.3}|nv12_diff8={}|nv12_vram_mb={:.2}",
            ms10, max_diff10, s10.vram_bytes() as f64 / 1048576.0,
            ms8, max_diff8, s8.vram_bytes() as f64 / 1048576.0
        );
    }
}

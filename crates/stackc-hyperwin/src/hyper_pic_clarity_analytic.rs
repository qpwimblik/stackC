//! Analytic Ultra 2.0 — 4-Stage Pure-CUDA Video & Still-Image Super-Resolution Engine.
//!
//! Leaf module (`fan_out = 1` -> `stackc::hf_tspline_cuda`, `cycles = 0`,
//! zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`).
//!
//! Pipeline stages:
//! 1. **Pre-Upscale Conditioning** (fixes the deblock-bypass bug):
//!    - Video: `hc_au2_deblock_y_u8_to_f32` (H+V 8x8 & 4x4 activity-gated deblock)
//!      -> `hc_au2_dering_norm_y_f32` (3x3 Cauchy bilateral mosquito deringing + normalize).
//!    - Image: `hc_au2_rgb24_deblock_ycbcr` (H+V 8x8 & 4x4 JPEG deblock on R, G, B -> FP32 YCbCr)
//!      -> `hc_au2_dering_norm_y_f32`.
//! 2. **2x Cascaded Anisotropic Structure-Tensor EWA + Steerable `W1.58A8` Micro-SR**:
//!    - `hc_au2_aniso_octave_step`: 4x4 patch in registers -> 2x2 structure tensor -> continuous
//!      edge normal/coherence -> blend Catmull-Rom (`a=-0.5`) with elliptical anisotropic EWA ->
//!      3-way gate (flat Cauchy deband vs steerable 0-mul ternary `W1.58A8` bank) -> soft `asinh`
//!      anti-ringing limiter + `3x3` hard clamp.
//! 3. **1-Step Iterative Back-Projection (IBP) + Frequency-Separated `asinh` Micro-Contrast**:
//!    - `hc_au2_ibp_downsample_err` -> `hc_au2_ibp_micro_contrast`.
//! 4. **AV1-Style Local Linear Chroma-From-Luma (CfL) + Film Finishing + MFSR**:
//!    - Video: `hc_au2_cfl_nv12_to_r10` (HEVC Type-0 4:2:0 + 3x3 CfL + optional film finish -> `R10G10B10A2`).
//!    - Image: `hc_au2_cfl_ycbcr444_to_rgb16` (4:4:4 Catmull-Rom + 3x3 CfL -> `RGB16`).
//!    - MFSR: `hc_au2_mfsr_r10_refine` + `hc_au2_copy_u32` (Ada OFA sub-pixel accumulation with
//!      continuous cost/FB/photometric gates and 3x3 anti-ghosting clamp).

use std::ffi::c_void;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

/// Pure-PTX Analytic Ultra 2.0 kernel bundle (`.version 6.0`, `.target sm_50`, `.address_size 64`).
pub const HC_ANALYTIC_ULTRA2_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",

    // =========================================================================
    // 1. Video Y u8 -> Activity-gated H+V 8x8 (1.0x) & 4x4 (0.5x) deblock -> FP32 [0..255]
    // =========================================================================
    ".visible .entry hc_au2_deblock_y_u8_to_f32(\n",
    "    .param .u64 p_y_u8,\n",
    "    .param .u64 p_out_f32,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_db\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<20>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<16>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_DBY_END;\n",
    "    ld.param.u64 %rd0, [p_y_u8]; ld.param.u64 %rd1, [p_out_f32]; ld.param.f32 %f0, [p_db];\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd2, %r11; add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.nc.u8 %r12, [%rd3]; cvt.rn.f32.u32 %f1, %r12;\n",
    "    setp.le.f32 %p1, %f0, 0f3B83126F; @%p1 bra AU2_DBY_ST;\n",
    "    cvt.rn.f32.u32 %f12, %r12;\n",
    "    fma.rn.f32 %f2, %f0, 0f41900000, 0f41200000; // thr = 10 + 18*db\n",
    "    add.u32 %r13, %r9, 0xffffffff; add.u32 %r14, %r10, 0xffffffff;\n",
    "    // Horizontal seam: x%4==3 (left side) or x%4==0 (right side)\n",
    "    and.b32 %r15, %r4, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r4, %r13; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_DBY_HL;\n",
    "    ld.global.nc.u8 %r16, [%rd3+1]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r4, 0; @%p4 sub.u32 %r17, %r4, 1;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 2; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra AU2_DBY_V;\n",
    "AU2_DBY_HL:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r4, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_DBY_V;\n",
    "    ld.global.nc.u8 %r16, [%rd3+-1]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r4, 2; @%p4 sub.u32 %r17, %r4, 2;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 1; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "AU2_DBY_V:\n",
    "    and.b32 %r15, %r8, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r8, %r14; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_DBY_VT;\n",
    "    add.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r8, 0; @%p4 sub.u32 %r17, %r8, 1;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 2; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra AU2_DBY_ST;\n",
    "AU2_DBY_VT:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r8, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_DBY_ST;\n",
    "    sub.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r8, 2; @%p4 sub.u32 %r17, %r8, 2;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 1; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd4, %r17; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r16, [%rd4]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "AU2_DBY_ST:\n",
    "    max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f437F0000;\n",
    "    shl.b32 %r18, %r11, 2; cvt.u64.u32 %rd5, %r18; add.u64 %rd5, %rd1, %rd5;\n",
    "    st.global.f32 [%rd5], %f1;\n",
    "AU2_DBY_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 2. Image RGB24 -> Activity-gated H+V 8x8 & 4x4 JPEG deblock -> Y[0..255], Cb/Cr[-0.5..0.5]
    // =========================================================================
    ".visible .entry hc_au2_rgb24_deblock_ycbcr(\n",
    "    .param .u64 p_rgb24,\n",
    "    .param .u64 p_y_f32,\n",
    "    .param .u64 p_cb_f32,\n",
    "    .param .u64 p_cr_f32,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_db\n",
    ")\n{\n",
    "    .reg .pred %p<7>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<20>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_RDB_END;\n",
    "    ld.param.u64 %rd0, [p_rgb24]; ld.param.u64 %rd1, [p_y_f32];\n",
    "    ld.param.u64 %rd2, [p_cb_f32]; ld.param.u64 %rd3, [p_cr_f32];\n",
    "    ld.param.f32 %f0, [p_db];\n",
    "    fma.rn.f32 %f2, %f0, 0f41900000, 0f41200000;\n",
    "    add.u32 %r13, %r9, 0xffffffff; add.u32 %r14, %r10, 0xffffffff;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; mul.lo.u32 %r19, %r11, 3; cvt.u64.u32 %rd4, %r19;\n",
    "    mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000;\n",
    "    mov.u32 %r18, 0;\n",
    "AU2_RDB_CH:\n",
    "    cvt.u64.u32 %rd5, %r18; add.u64 %rd5, %rd4, %rd5; add.u64 %rd6, %rd0, %rd5;\n",
    "    ld.global.nc.u8 %r12, [%rd6]; cvt.rn.f32.u32 %f1, %r12; cvt.rn.f32.u32 %f12, %r12;\n",
    "    setp.le.f32 %p1, %f0, 0f3B83126F; @%p1 bra AU2_RDB_STCH;\n",
    "    and.b32 %r15, %r4, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r4, %r13; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_RDB_HL;\n",
    "    ld.global.nc.u8 %r16, [%rd6+3]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r4, 0; @%p4 sub.u32 %r17, %r4, 1;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 2; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra AU2_RDB_V;\n",
    "AU2_RDB_HL:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r4, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_RDB_V;\n",
    "    ld.global.nc.u8 %r16, [%rd6+-3]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r4, 2; @%p4 sub.u32 %r17, %r4, 2;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 1; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "AU2_RDB_V:\n",
    "    and.b32 %r15, %r8, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r8, %r14; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_RDB_VT;\n",
    "    add.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r8, 0; @%p4 sub.u32 %r17, %r8, 1;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 2; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra AU2_RDB_STCH;\n",
    "AU2_RDB_VT:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r8, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AU2_RDB_STCH;\n",
    "    sub.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r8, 2; @%p4 sub.u32 %r17, %r8, 2;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 1; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u8 %r16, [%rd7]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F333333, 0f3EB33333, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "AU2_RDB_STCH:\n",
    "    max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f437F0000;\n",
    "    setp.eq.u32 %p6, %r18, 0; selp.f32 %f15, %f1, %f15, %p6;\n",
    "    setp.eq.u32 %p6, %r18, 1; selp.f32 %f16, %f1, %f16, %p6;\n",
    "    setp.eq.u32 %p6, %r18, 2; selp.f32 %f17, %f1, %f17, %p6;\n",
    "    add.u32 %r18, %r18, 1; setp.lt.u32 %p6, %r18, 3; @%p6 bra AU2_RDB_CH;\n",
    "    // Rec.709 RGB[0..255] -> Y[0..255], Cb/Cr[-0.5..0.5]\n",
    "    mul.f32 %f18, %f15, 0f3E59B3D0; fma.rn.f32 %f18, %f16, 0f3F371759, %f18; fma.rn.f32 %f18, %f17, 0f3D93DD98, %f18;\n",
    "    shl.b32 %r20, %r11, 2; cvt.u64.u32 %rd8, %r20;\n",
    "    add.u64 %rd9, %rd1, %rd8; st.global.f32 [%rd9], %f18;\n",
    "    mul.f32 %f15, %f15, 0f3B808081; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f17, %f17, 0f3B808081;\n",
    "    mul.f32 %f19, %f15, 0fBDEAA4C8; fma.rn.f32 %f19, %f16, 0fBEC556CE, %f19; fma.rn.f32 %f19, %f17, 0f3F000000, %f19;\n",
    "    add.u64 %rd9, %rd2, %rd8; st.global.f32 [%rd9], %f19;\n",
    "    mul.f32 %f19, %f15, 0f3F000000; fma.rn.f32 %f19, %f16, 0fBEE886BB, %f19; fma.rn.f32 %f19, %f17, 0fBD3BCA29, %f19;\n",
    "    add.u64 %rd9, %rd3, %rd8; st.global.f32 [%rd9], %f19;\n",
    "AU2_RDB_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 3. 3x3 Cauchy bilateral mosquito deringing + normalize to [0..1]
    // =========================================================================
    ".visible .entry hc_au2_dering_norm_y_f32(\n",
    "    .param .u64 p_in_f32,\n",
    "    .param .u64 p_out_norm,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_dering,\n",
    "    .param .u32 p_is_tv\n",
    ")\n{\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .s32 %s<6>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<18>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_DR_END;\n",
    "    ld.param.u64 %rd0, [p_in_f32]; ld.param.u64 %rd1, [p_out_norm];\n",
    "    ld.param.f32 %f0, [p_dering]; ld.param.u32 %r11, [p_is_tv];\n",
    "    mad.lo.u32 %r12, %r8, %r9, %r4; shl.b32 %r12, %r12, 2; cvt.u64.u32 %rd2, %r12;\n",
    "    add.u64 %rd3, %rd0, %rd2; ld.global.nc.f32 %f1, [%rd3]; // center\n",
    "    mov.f32 %f2, %f1; // out_y\n",
    "    setp.le.f32 %p1, %f0, 0f3B83126F; @%p1 bra AU2_DR_NORM;\n",
    "    add.u32 %r13, %r9, 0xffffffff; add.u32 %r14, %r10, 0xffffffff;\n",
    "    mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; // sum_v, sum_w\n",
    "    mov.f32 %f5, %f1; mov.f32 %f6, %f1; // lmin, lmax\n",
    "    mov.f32 %f7, %f1; mov.f32 %f8, %f1; mov.f32 %f9, %f1; mov.f32 %f10, %f1; // l, r, u, d\n",
    "    mov.s32 %s0, -1;\n",
    "AU2_DR_DY:\n",
    "    add.s32 %s2, %r8, %s0; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %r14;\n",
    "    mov.s32 %s1, -1;\n",
    "AU2_DR_DX:\n",
    "    add.s32 %s3, %r4, %s1; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %r13;\n",
    "    mad.lo.u32 %r15, %s2, %r9, %s3; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd4, %r15; add.u64 %rd4, %rd0, %rd4;\n",
    "    ld.global.nc.f32 %f11, [%rd4];\n",
    "    min.f32 %f5, %f5, %f11; max.f32 %f6, %f6, %f11;\n",
    "    sub.f32 %f12, %f11, %f1; mul.f32 %f12, %f12, %f12; fma.rn.f32 %f12, %f12, 0f3BE38E39, 0f3F800000; rcp.approx.f32 %f12, %f12;\n",
    "    fma.rn.f32 %f3, %f11, %f12, %f3; add.f32 %f4, %f4, %f12;\n",
    "    setp.eq.s32 %p2, %s0, 0; setp.eq.s32 %p3, %s1, -1; and.pred %p2, %p2, %p3; selp.f32 %f7, %f11, %f7, %p2;\n",
    "    setp.eq.s32 %p2, %s0, 0; setp.eq.s32 %p3, %s1, 1; and.pred %p2, %p2, %p3; selp.f32 %f8, %f11, %f8, %p2;\n",
    "    setp.eq.s32 %p2, %s0, -1; setp.eq.s32 %p3, %s1, 0; and.pred %p2, %p2, %p3; selp.f32 %f9, %f11, %f9, %p2;\n",
    "    setp.eq.s32 %p2, %s0, 1; setp.eq.s32 %p3, %s1, 0; and.pred %p2, %p2, %p3; selp.f32 %f10, %f11, %f10, %p2;\n",
    "    add.s32 %s1, %s1, 1; setp.le.s32 %p2, %s1, 1; @%p2 bra AU2_DR_DX;\n",
    "    add.s32 %s0, %s0, 1; setp.le.s32 %p2, %s0, 1; @%p2 bra AU2_DR_DY;\n",
    "    sub.f32 %f13, %f6, %f5; // rng\n",
    "    sub.f32 %f14, %f8, %f7; abs.f32 %f14, %f14; sub.f32 %f15, %f10, %f9; abs.f32 %f15, %f15; add.f32 %f14, %f14, %f15;\n",
    "    mul.f32 %f15, %f13, 0f3F0CCCCD;\n",
    "    setp.gt.f32 %p2, %f13, 0f41C00000; setp.lt.f32 %p3, %f14, %f15; and.pred %p2, %p2, %p3;\n",
    "    div.rn.f32 %f16, %f3, %f4; sub.f32 %f16, %f16, %f1; mul.f32 %f17, %f0, 0f3F0CCCCD; fma.rn.f32 %f16, %f16, %f17, %f1;\n",
    "    selp.f32 %f2, %f16, %f1, %p2;\n",
    "AU2_DR_NORM:\n",
    "    setp.ne.u32 %p4, %r11, 0;\n",
    "    add.f32 %f16, %f2, 0fC1800000; mul.f32 %f16, %f16, 0f3B954C2C;\n",
    "    mul.f32 %f17, %f2, 0f3B808081;\n",
    "    selp.f32 %f2, %f16, %f17, %p4;\n",
    "    max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    add.u64 %rd5, %rd1, %rd2; st.global.f32 [%rd5], %f2;\n",
    "AU2_DR_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 4. Anisotropic Structure-Tensor EWA + Catmull-Rom + Steerable W1.58A8 + Soft Anti-Ringing
    // =========================================================================
    ".visible .entry hc_au2_aniso_octave_step(\n",
    "    .param .u64 p_in,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_in_w,\n",
    "    .param .u32 p_in_h,\n",
    "    .param .u32 p_out_w,\n",
    "    .param .u32 p_out_h,\n",
    "    .param .f32 p_w158_gain,\n",
    "    .param .f32 p_deband_str\n",
    ")\n{\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<24>;\n",
    "    .reg .s32 %s<14>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<96>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_out_w]; ld.param.u32 %r10, [p_out_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_OCT_END;\n",
    "    ld.param.u64 %rd0, [p_in]; ld.param.u64 %rd1, [p_out];\n",
    "    ld.param.u32 %r11, [p_in_w]; ld.param.u32 %r12, [p_in_h];\n",
    "    ld.param.f32 %f0, [p_w158_gain]; ld.param.f32 %f1, [p_deband_str];\n",
    "    // Center-aligned source coordinate\n",
    "    cvt.rn.f32.u32 %f2, %r4; add.f32 %f2, %f2, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f3, %r11; cvt.rn.f32.u32 %f4, %r9; mul.f32 %f2, %f2, %f3; div.rn.f32 %f2, %f2, %f4; add.f32 %f2, %f2, 0fBF000000; max.f32 %f2, %f2, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f5, %r8; add.f32 %f5, %f5, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f6, %r12; cvt.rn.f32.u32 %f7, %r10; mul.f32 %f5, %f5, %f6; div.rn.f32 %f5, %f5, %f7; add.f32 %f5, %f5, 0fBF000000; max.f32 %f5, %f5, 0f00000000;\n",
    "    sub.s32 %s0, %r11, 1; sub.s32 %s1, %r12, 1;\n",
    "    cvt.rzi.s32.f32 %s2, %f2; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s0; // ix\n",
    "    cvt.rzi.s32.f32 %s3, %f5; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s1; // iy\n",
    "    cvt.rn.f32.s32 %f8, %s2; sub.f32 %f8, %f2, %f8; max.f32 %f8, %f8, 0f00000000; min.f32 %f8, %f8, 0f3F800000; // tx\n",
    "    cvt.rn.f32.s32 %f9, %s3; sub.f32 %f9, %f5, %f9; max.f32 %f9, %f9, 0f00000000; min.f32 %f9, %f9, 0f3F800000; // ty\n",
    "    // Clamped 4x4 indices\n",
    "    sub.s32 %s4, %s2, 1; max.s32 %s4, %s4, 0;\n",
    "    mov.s32 %s5, %s2;\n",
    "    add.s32 %s6, %s2, 1; min.s32 %s6, %s6, %s0;\n",
    "    add.s32 %s7, %s2, 2; min.s32 %s7, %s7, %s0;\n",
    "    sub.s32 %s8, %s3, 1; max.s32 %s8, %s8, 0;\n",
    "    mov.s32 %s9, %s3;\n",
    "    add.s32 %s10, %s3, 1; min.s32 %s10, %s10, %s1;\n",
    "    add.s32 %s11, %s3, 2; min.s32 %s11, %s11, %s1;\n",
    "    // Load 4x4 patch into %f16..%f31 (row-major: r0=%f16..19, r1=%f20..23, r2=%f24..27, r3=%f28..31)\n",
    "    mul.lo.s32 %s12, %s8, %r11;\n",
    "    add.s32 %s13, %s12, %s4; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f16, [%rd2];\n",
    "    add.s32 %s13, %s12, %s5; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f17, [%rd2];\n",
    "    add.s32 %s13, %s12, %s6; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f18, [%rd2];\n",
    "    add.s32 %s13, %s12, %s7; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f19, [%rd2];\n",
    "    mul.lo.s32 %s12, %s9, %r11;\n",
    "    add.s32 %s13, %s12, %s4; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f20, [%rd2];\n",
    "    add.s32 %s13, %s12, %s5; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f21, [%rd2];\n",
    "    add.s32 %s13, %s12, %s6; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f22, [%rd2];\n",
    "    add.s32 %s13, %s12, %s7; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f23, [%rd2];\n",
    "    mul.lo.s32 %s12, %s10, %r11;\n",
    "    add.s32 %s13, %s12, %s4; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f24, [%rd2];\n",
    "    add.s32 %s13, %s12, %s5; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f25, [%rd2];\n",
    "    add.s32 %s13, %s12, %s6; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f26, [%rd2];\n",
    "    add.s32 %s13, %s12, %s7; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f27, [%rd2];\n",
    "    mul.lo.s32 %s12, %s11, %r11;\n",
    "    add.s32 %s13, %s12, %s4; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f28, [%rd2];\n",
    "    add.s32 %s13, %s12, %s5; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f29, [%rd2];\n",
    "    add.s32 %s13, %s12, %s6; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f30, [%rd2];\n",
    "    add.s32 %s13, %s12, %s7; shl.b32 %r13, %s13, 2; cvt.u64.u32 %rd2, %r13; add.u64 %rd2, %rd0, %rd2; ld.global.nc.f32 %f31, [%rd2];\n",
    "    // 4x4 Separable Catmull-Rom (a=-0.5) -> %f36\n",
    "    mul.f32 %f10, %f8, %f8; mul.f32 %f11, %f10, %f8;\n",
    "    mul.f32 %f12, %f8, 0fBF000000; add.f32 %f12, %f12, %f10; fma.rn.f32 %f12, %f11, 0fBF000000, %f12;\n",
    "    fma.rn.f32 %f13, %f10, 0fC0200000, 0f3F800000; fma.rn.f32 %f13, %f11, 0f3FC00000, %f13;\n",
    "    mul.f32 %f14, %f8, 0f3F000000; fma.rn.f32 %f14, %f10, 0f40000000, %f14; fma.rn.f32 %f14, %f11, 0fBFC00000, %f14;\n",
    "    mul.f32 %f15, %f10, 0fBF000000; fma.rn.f32 %f15, %f11, 0f3F000000, %f15;\n",
    "    mul.f32 %f32, %f16, %f12; fma.rn.f32 %f32, %f17, %f13, %f32; fma.rn.f32 %f32, %f18, %f14, %f32; fma.rn.f32 %f32, %f19, %f15, %f32;\n",
    "    mul.f32 %f33, %f20, %f12; fma.rn.f32 %f33, %f21, %f13, %f33; fma.rn.f32 %f33, %f22, %f14, %f33; fma.rn.f32 %f33, %f23, %f15, %f33;\n",
    "    mul.f32 %f34, %f24, %f12; fma.rn.f32 %f34, %f25, %f13, %f34; fma.rn.f32 %f34, %f26, %f14, %f34; fma.rn.f32 %f34, %f27, %f15, %f34;\n",
    "    mul.f32 %f35, %f28, %f12; fma.rn.f32 %f35, %f29, %f13, %f35; fma.rn.f32 %f35, %f30, %f14, %f35; fma.rn.f32 %f35, %f31, %f15, %f35;\n",
    "    mul.f32 %f10, %f9, %f9; mul.f32 %f11, %f10, %f9;\n",
    "    mul.f32 %f12, %f9, 0fBF000000; add.f32 %f12, %f12, %f10; fma.rn.f32 %f12, %f11, 0fBF000000, %f12;\n",
    "    fma.rn.f32 %f13, %f10, 0fC0200000, 0f3F800000; fma.rn.f32 %f13, %f11, 0f3FC00000, %f13;\n",
    "    mul.f32 %f14, %f9, 0f3F000000; fma.rn.f32 %f14, %f10, 0f40000000, %f14; fma.rn.f32 %f14, %f11, 0fBFC00000, %f14;\n",
    "    mul.f32 %f15, %f10, 0fBF000000; fma.rn.f32 %f15, %f11, 0f3F000000, %f15;\n",
    "    mul.f32 %f36, %f32, %f12; fma.rn.f32 %f36, %f33, %f13, %f36; fma.rn.f32 %f36, %f34, %f14, %f36; fma.rn.f32 %f36, %f35, %f15, %f36; // v_cat\n",
    "    // 2x2 bounds: lmin2=%f37, lmax2=%f38\n",
    "    min.f32 %f37, %f21, %f22; min.f32 %f37, %f37, %f25; min.f32 %f37, %f37, %f26;\n",
    "    max.f32 %f38, %f21, %f22; max.f32 %f38, %f38, %f25; max.f32 %f38, %f38, %f26;\n",
    "    // Select nearest texel center inside 2x2 cell & gather its 3x3 stencil: c0=%f40, L=%f41, R=%f42, U=%f43, D=%f44, TL=%f45, TR=%f46, BL=%f47, BR=%f48\n",
    "    setp.lt.f32 %p4, %f8, 0f3F000000; // left col\n",
    "    setp.lt.f32 %p5, %f9, 0f3F000000; // top row\n",
    "    // Row -1 relative to selected cell\n",
    "    selp.f32 %f45, %f16, %f17, %p4; selp.f32 %f43, %f17, %f18, %p4; selp.f32 %f46, %f18, %f19, %p4;\n",
    "    selp.f32 %f41, %f20, %f21, %p4; selp.f32 %f40, %f21, %f22, %p4; selp.f32 %f42, %f22, %f23, %p4;\n",
    "    selp.f32 %f47, %f24, %f25, %p4; selp.f32 %f44, %f25, %f26, %p4; selp.f32 %f48, %f26, %f27, %p4;\n",
    "    // If bottom row, shift down 1 row\n",
    "    @%p5 bra AU2_OCT_STENCIL_OK;\n",
    "    mov.f32 %f45, %f41; mov.f32 %f43, %f40; mov.f32 %f46, %f42;\n",
    "    mov.f32 %f41, %f47; mov.f32 %f40, %f44; mov.f32 %f42, %f48;\n",
    "    selp.f32 %f47, %f28, %f29, %p4; selp.f32 %f44, %f29, %f30, %p4; selp.f32 %f48, %f30, %f31, %p4;\n",
    "AU2_OCT_STENCIL_OK:\n",
    "    // 3x3 bounds: lmin3=%f49, lmax3=%f50\n",
    "    min.f32 %f49, %f40, %f41; min.f32 %f49, %f49, %f42; min.f32 %f49, %f49, %f43; min.f32 %f49, %f49, %f44;\n",
    "    min.f32 %f49, %f49, %f45; min.f32 %f49, %f49, %f46; min.f32 %f49, %f49, %f47; min.f32 %f49, %f49, %f48;\n",
    "    max.f32 %f50, %f40, %f41; max.f32 %f50, %f50, %f42; max.f32 %f50, %f50, %f43; max.f32 %f50, %f50, %f44;\n",
    "    max.f32 %f50, %f50, %f45; max.f32 %f50, %f50, %f46; max.f32 %f50, %f50, %f47; max.f32 %f50, %f50, %f48;\n",
    "    // 4-corner 2x2 Structure Tensor Jxx=%f51, Jyy=%f52, Jxy=%f53\n",
    "    // Corner (1,1)=f21\n",
    "    sub.f32 %f54, %f22, %f20; mul.f32 %f54, %f54, 0f3F000000; sub.f32 %f55, %f25, %f17; mul.f32 %f55, %f55, 0f3F000000;\n",
    "    mul.f32 %f51, %f54, %f54; mul.f32 %f52, %f55, %f55; mul.f32 %f53, %f54, %f55;\n",
    "    // Corner (2,1)=f22\n",
    "    sub.f32 %f54, %f23, %f21; mul.f32 %f54, %f54, 0f3F000000; sub.f32 %f55, %f26, %f18; mul.f32 %f55, %f55, 0f3F000000;\n",
    "    fma.rn.f32 %f51, %f54, %f54, %f51; fma.rn.f32 %f52, %f55, %f55, %f52; fma.rn.f32 %f53, %f54, %f55, %f53;\n",
    "    // Corner (1,2)=f25\n",
    "    sub.f32 %f54, %f26, %f24; mul.f32 %f54, %f54, 0f3F000000; sub.f32 %f55, %f29, %f21; mul.f32 %f55, %f55, 0f3F000000;\n",
    "    fma.rn.f32 %f51, %f54, %f54, %f51; fma.rn.f32 %f52, %f55, %f55, %f52; fma.rn.f32 %f53, %f54, %f55, %f53;\n",
    "    // Corner (2,2)=f26\n",
    "    sub.f32 %f54, %f27, %f25; mul.f32 %f54, %f54, 0f3F000000; sub.f32 %f55, %f30, %f22; mul.f32 %f55, %f55, 0f3F000000;\n",
    "    fma.rn.f32 %f51, %f54, %f54, %f51; fma.rn.f32 %f52, %f55, %f55, %f52; fma.rn.f32 %f53, %f54, %f55, %f53;\n",
    "    mul.f32 %f51, %f51, 0f3E800000; mul.f32 %f52, %f52, 0f3E800000; mul.f32 %f53, %f53, 0f3E800000;\n",
    "    // Eigen decomposition: tr=%f54, diff=%f55, delta=%f56, coherence=%f57, strength=%f58\n",
    "    add.f32 %f54, %f51, %f52;\n",
    "    sub.f32 %f55, %f51, %f52;\n",
    "    mul.f32 %f56, %f53, %f53; mul.f32 %f56, %f56, 0f40800000; fma.rn.f32 %f56, %f55, %f55, %f56; sqrt.approx.f32 %f56, %f56;\n",
    "    add.f32 %f57, %f54, 0f3727C5AC; div.rn.f32 %f57, %f56, %f57; max.f32 %f57, %f57, 0f00000000; min.f32 %f57, %f57, 0f3F800000;\n",
    "    add.f32 %f58, %f54, %f56; mul.f32 %f58, %f58, 0f3F000000; sqrt.approx.f32 %f58, %f58;\n",
    "    // Algebraic unit edge normal (nx=%f59, ny=%f60)\n",
    "    mul.f32 %f61, %f53, 0f40000000; // 2*Jxy\n",
    "    add.f32 %f62, %f55, %f56;       // Jxx - Jyy + delta\n",
    "    sub.f32 %f63, %f56, %f55;       // Jyy - Jxx + delta\n",
    "    setp.ge.f32 %p6, %f51, %f52;\n",
    "    selp.f32 %f59, %f62, %f61, %p6;\n",
    "    selp.f32 %f60, %f61, %f63, %p6;\n",
    "    mul.f32 %f61, %f59, %f59; fma.rn.f32 %f61, %f60, %f60, %f61; add.f32 %f61, %f61, 0f2EDBE6FF;\n",
    "    rsqrt.approx.f32 %f61, %f61; mul.f32 %f59, %f59, %f61; mul.f32 %f60, %f60, %f61;\n",
    "    // Continuous-angle anisotropic EWA blend weight w_dir=%f64\n",
    "    sub.f32 %f64, %f57, 0f3E800000; mul.f32 %f64, %f64, 0f3FB33333; max.f32 %f64, %f64, 0f00000000; min.f32 %f64, %f64, 0f3F59999A;\n",
    "    sub.f32 %f65, %f58, 0f3C75C28F; mul.f32 %f65, %f65, 0f41800000; max.f32 %f65, %f65, 0f00000000; min.f32 %f65, %f65, 0f3F800000;\n",
    "    mul.f32 %f64, %f64, %f65;\n",
    "    mov.f32 %f66, %f36; // v_base starts as v_cat\n",
    "    setp.gt.f32 %p7, %f64, 0f3A83126F; @!%p7 bra AU2_OCT_SKIP_EWA;\n",
    "    // sigma_perp = 1 - 0.42*c, sigma_par = 1 + 0.85*c\n",
    "    neg.f32 %f63, %f60;\n",
    "    fma.rn.f32 %f67, %f57, 0fBED70A3D, 0f3F800000; mul.f32 %f67, %f67, %f67; rcp.approx.f32 %f67, %f67; // inv_sp2\n",
    "    fma.rn.f32 %f68, %f57, 0f3F59999A, 0f3F800000; mul.f32 %f68, %f68, %f68; rcp.approx.f32 %f68, %f68; // inv_sa2\n",
    "    mov.f32 %f69, 0f00000000; mov.f32 %f70, 0f00000000; // sum_wP, sum_w\n",
    "    // Unrolled 4x4 EWA over %f16..%f31 (dx in {-1-tx, -tx, 1-tx, 2-tx}, dy in {-1-ty, -ty, 1-ty, 2-ty})\n",
    "    sub.f32 %f71, 0fBF800000, %f8; sub.f32 %f72, 0f00000000, %f8; sub.f32 %f73, 0f3F800000, %f8; sub.f32 %f74, 0f40000000, %f8;\n",
    "    // Row -1\n",
    "    sub.f32 %f75, 0fBF800000, %f9;\n",
    "    mul.f32 %f76, %f71, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f71, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f16, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f72, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f72, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f17, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f73, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f73, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f18, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f74, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f74, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f19, %f69; add.f32 %f70, %f70, %f76;\n",
    "    // Row 0\n",
    "    sub.f32 %f75, 0f00000000, %f9;\n",
    "    mul.f32 %f76, %f71, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f71, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f20, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f72, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f72, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f21, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f73, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f73, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f22, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f74, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f74, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f23, %f69; add.f32 %f70, %f70, %f76;\n",
    "    // Row +1\n",
    "    sub.f32 %f75, 0f3F800000, %f9;\n",
    "    mul.f32 %f76, %f71, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f71, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f24, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f72, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f72, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f25, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f73, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f73, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f26, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f74, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f74, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f27, %f69; add.f32 %f70, %f70, %f76;\n",
    "    // Row +2\n",
    "    sub.f32 %f75, 0f40000000, %f9;\n",
    "    mul.f32 %f76, %f71, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f71, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f28, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f72, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f72, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f29, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f73, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f73, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f30, %f69; add.f32 %f70, %f70, %f76;\n",
    "    mul.f32 %f76, %f74, %f59; fma.rn.f32 %f76, %f75, %f60, %f76; mul.f32 %f76, %f76, %f76; mul.f32 %f77, %f75, %f59; fma.rn.f32 %f77, %f74, %f63, %f77;\n",
    "    mul.f32 %f78, %f77, %f77; mul.f32 %f76, %f76, %f67; fma.rn.f32 %f76, %f78, %f68, %f76; mul.f32 %f76, %f76, 0fC00CCCCD; ex2.approx.f32 %f76, %f76; fma.rn.f32 %f69, %f76, %f31, %f69; add.f32 %f70, %f70, %f76;\n",
    "    max.f32 %f70, %f70, 0f3727C5AC; div.rn.f32 %f69, %f69, %f70;\n",
    "    sub.f32 %f69, %f69, %f36; fma.rn.f32 %f66, %f69, %f64, %f36; // v_base\n",
    "AU2_OCT_SKIP_EWA:\n",
    "    // BalTrit64 3-way gate: flat (s < 0.015) -> Cauchy deband | edge/texture -> Steerable W1.58A8\n",
    "    setp.lt.f32 %p8, %f58, 0f3C75C28F;\n",
    "    @!%p8 bra AU2_OCT_W158;\n",
    "    // Flat Cauchy bilateral deband toward 5-tap cross mean\n",
    "    add.f32 %f79, %f40, %f41; add.f32 %f79, %f79, %f42; add.f32 %f79, %f79, %f43; add.f32 %f79, %f79, %f44; mul.f32 %f79, %f79, 0f3E4CCCCD;\n",
    "    sub.f32 %f80, %f66, %f79; mul.f32 %f81, %f80, %f80; fma.rn.f32 %f81, %f81, 0f44800000, 0f3F800000; rcp.approx.f32 %f81, %f81;\n",
    "    fma.rn.f32 %f81, %f81, %f1, 0f3F800000; div.rn.f32 %f80, %f80, %f81; add.f32 %f82, %f79, %f80;\n",
    "    bra AU2_OCT_LIMIT;\n",
    "AU2_OCT_W158:\n",
    "    // Pure 0-mul ternary {-1,+2,-1} directional bank\n",
    "    mul.f32 %f79, %f40, 0f40000000; // 2*c0\n",
    "    sub.f32 %f80, %f79, %f41; sub.f32 %f80, %f80, %f42; // R_H\n",
    "    sub.f32 %f81, %f79, %f43; sub.f32 %f81, %f81, %f44; // R_V\n",
    "    sub.f32 %f83, %f79, %f45; sub.f32 %f83, %f83, %f48; // R_D1\n",
    "    sub.f32 %f84, %f79, %f46; sub.f32 %f84, %f84, %f47; // R_D2\n",
    "    add.f32 %f85, %f80, %f81; // R_tex = 4*c0 - L - R - U - D\n",
    "    mul.f32 %f86, %f59, %f60; setp.ge.f32 %p9, %f86, 0f00000000;\n",
    "    selp.f32 %f83, %f83, %f84, %p9; // R_D\n",
    "    abs.f32 %f86, %f86; mul.f32 %f86, %f86, 0f40000000; // wd = 2*|nx*ny|\n",
    "    mul.f32 %f87, %f59, %f59; mul.f32 %f88, %f60, %f60;\n",
    "    mul.f32 %f89, %f87, %f80; fma.rn.f32 %f89, %f88, %f81, %f89;\n",
    "    mul.f32 %f90, %f86, 0f3F000000; fma.rn.f32 %f89, %f90, %f83, %f89;\n",
    "    add.f32 %f90, %f90, 0f3F800000; div.rn.f32 %f89, %f89, %f90; // R_edge\n",
    "    mul.f32 %f85, %f85, 0f3EA3D70A; // 0.32 * R_tex\n",
    "    sub.f32 %f91, %f57, 0f3E4CCCCD; mul.f32 %f91, %f91, 0f40200000; max.f32 %f91, %f91, 0f00000000; min.f32 %f91, %f91, 0f3F800000;\n",
    "    sub.f32 %f89, %f89, %f85; fma.rn.f32 %f89, %f89, %f91, %f85;\n",
    "    fma.rn.f32 %f82, %f89, %f0, %f66;\n",
    "AU2_OCT_LIMIT:\n",
    "    // Soft asinh anti-ringing limiter around 2x2 [lmin2, lmax2] + hard 3x3 clamp\n",
    "    sub.f32 %f92, %f38, %f37; fma.rn.f32 %f92, %f92, 0f3D75C28F, 0f3B83126F; // lim = 0.06*rng2 + 0.004\n",
    "    sub.f32 %f93, %f82, %f38; setp.gt.f32 %p9, %f93, 0f00000000;\n",
    "    div.rn.f32 %f94, %f93, %f92; add.f32 %f94, %f94, 0f3F800000; div.rn.f32 %f94, %f93, %f94; add.f32 %f94, %f38, %f94;\n",
    "    selp.f32 %f82, %f94, %f82, %p9;\n",
    "    sub.f32 %f93, %f37, %f82; setp.gt.f32 %p9, %f93, 0f00000000;\n",
    "    div.rn.f32 %f94, %f93, %f92; add.f32 %f94, %f94, 0f3F800000; div.rn.f32 %f94, %f93, %f94; sub.f32 %f94, %f37, %f94;\n",
    "    selp.f32 %f82, %f94, %f82, %p9;\n",
    "    max.f32 %f82, %f82, %f49; min.f32 %f82, %f82, %f50;\n",
    "    max.f32 %f82, %f82, 0f00000000; min.f32 %f82, %f82, 0f3F800000;\n",
    "    mad.lo.u32 %r14, %r8, %r9, %r4; shl.b32 %r14, %r14, 2; cvt.u64.u32 %rd3, %r14; add.u64 %rd3, %rd1, %rd3;\n",
    "    st.global.f32 [%rd3], %f82;\n",
    "AU2_OCT_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 5. 1-Step Iterative Back-Projection: HR footprint average -> LR error map
    // =========================================================================
    ".visible .entry hc_au2_ibp_downsample_err(\n",
    "    .param .u64 p_y_hi,\n",
    "    .param .u64 p_y_src,\n",
    "    .param .u64 p_err,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh\n",
    ")\n{\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<12>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_sw]; ld.param.u32 %r10, [p_sh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_IBPD_END;\n",
    "    ld.param.u64 %rd0, [p_y_hi]; ld.param.u64 %rd1, [p_y_src]; ld.param.u64 %rd2, [p_err];\n",
    "    ld.param.u32 %r11, [p_dw]; ld.param.u32 %r12, [p_dh];\n",
    "    cvt.rn.f32.u32 %f0, %r4; cvt.rn.f32.u32 %f1, %r11; cvt.rn.f32.u32 %f2, %r9; div.rn.f32 %f1, %f1, %f2;\n",
    "    mul.f32 %f0, %f0, %f1; // x0\n",
    "    cvt.rn.f32.u32 %f3, %r8; cvt.rn.f32.u32 %f4, %r12; cvt.rn.f32.u32 %f5, %r10; div.rn.f32 %f4, %f4, %f5;\n",
    "    mul.f32 %f3, %f3, %f4; // y0\n",
    "    add.u32 %r13, %r11, 0xffffffff; add.u32 %r14, %r12, 0xffffffff;\n",
    "    mov.f32 %f6, 0f00000000;\n",
    "    mov.u32 %r15, 0;\n",
    "AU2_IBPD_Y:\n",
    "    cvt.rn.f32.u32 %f7, %r15; add.f32 %f7, %f7, 0f3F000000; mul.f32 %f7, %f7, 0f3E800000; fma.rn.f32 %f7, %f7, %f4, %f3;\n",
    "    cvt.rzi.u32.f32 %r17, %f7; min.u32 %r17, %r17, %r14;\n",
    "    mul.lo.u32 %r18, %r17, %r11;\n",
    "    mov.u32 %r16, 0;\n",
    "AU2_IBPD_X:\n",
    "    cvt.rn.f32.u32 %f8, %r16; add.f32 %f8, %f8, 0f3F000000; mul.f32 %f8, %f8, 0f3E800000; fma.rn.f32 %f8, %f8, %f1, %f0;\n",
    "    cvt.rzi.u32.f32 %r19, %f8; min.u32 %r19, %r19, %r13;\n",
    "    add.u32 %r20, %r18, %r19; shl.b32 %r20, %r20, 2; cvt.u64.u32 %rd3, %r20; add.u64 %rd3, %rd0, %rd3;\n",
    "    ld.global.nc.f32 %f9, [%rd3]; add.f32 %f6, %f6, %f9;\n",
    "    add.u32 %r16, %r16, 1; setp.lt.u32 %p4, %r16, 4; @%p4 bra AU2_IBPD_X;\n",
    "    add.u32 %r15, %r15, 1; setp.lt.u32 %p4, %r15, 4; @%p4 bra AU2_IBPD_Y;\n",
    "    mul.f32 %f6, %f6, 0f3D800000; // / 16.0\n",
    "    mad.lo.u32 %r21, %r8, %r9, %r4; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd4, %r21;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.f32 %f10, [%rd5];\n",
    "    sub.f32 %f11, %f10, %f6; max.f32 %f11, %f11, 0fBDA3D70A; min.f32 %f11, %f11, 0f3DA3D70A;\n",
    "    add.u64 %rd5, %rd2, %rd4; st.global.f32 [%rd5], %f11;\n",
    "AU2_IBPD_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 6. IBP Back-Projection + Frequency-Separated asinh Micro-Contrast + 3x3 Hard Clamp
    // =========================================================================
    ".visible .entry hc_au2_ibp_micro_contrast(\n",
    "    .param .u64 p_y_hi,\n",
    "    .param .u64 p_err,\n",
    "    .param .u64 p_y_out,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_ibp_lambda,\n",
    "    .param .f32 p_micro_contrast\n",
    ")\n{\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<30>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_IBPU_END;\n",
    "    ld.param.u64 %rd0, [p_y_hi]; ld.param.u64 %rd1, [p_err]; ld.param.u64 %rd2, [p_y_out];\n",
    "    ld.param.u32 %r11, [p_sw]; ld.param.u32 %r12, [p_sh];\n",
    "    ld.param.f32 %f0, [p_ibp_lambda]; ld.param.f32 %f1, [p_micro_contrast];\n",
    "    // Bilinear upsample of LR error map\n",
    "    cvt.rn.f32.u32 %f2, %r4; add.f32 %f2, %f2, 0f3F000000; cvt.rn.f32.u32 %f3, %r11; mul.f32 %f2, %f2, %f3; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3; add.f32 %f2, %f2, 0fBF000000; max.f32 %f2, %f2, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f4, %r8; add.f32 %f4, %f4, 0f3F000000; cvt.rn.f32.u32 %f5, %r12; mul.f32 %f4, %f4, %f5; cvt.rn.f32.u32 %f5, %r10; div.rn.f32 %f4, %f4, %f5; add.f32 %f4, %f4, 0fBF000000; max.f32 %f4, %f4, 0f00000000;\n",
    "    add.u32 %r13, %r11, 0xffffffff; add.u32 %r14, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r15, %f2; min.u32 %r15, %r15, %r13; add.u32 %r17, %r15, 1; min.u32 %r17, %r17, %r13;\n",
    "    cvt.rzi.u32.f32 %r16, %f4; min.u32 %r16, %r16, %r14; add.u32 %r18, %r16, 1; min.u32 %r18, %r18, %r14;\n",
    "    cvt.rn.f32.u32 %f3, %r15; sub.f32 %f3, %f2, %f3; max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f5, %r16; sub.f32 %f5, %f4, %f5; max.f32 %f5, %f5, 0f00000000; min.f32 %f5, %f5, 0f3F800000;\n",
    "    mad.lo.u32 %r19, %r16, %r11, %r15; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3; ld.global.nc.f32 %f6, [%rd3];\n",
    "    mad.lo.u32 %r19, %r16, %r11, %r17; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3; ld.global.nc.f32 %f7, [%rd3];\n",
    "    mad.lo.u32 %r19, %r18, %r11, %r15; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3; ld.global.nc.f32 %f8, [%rd3];\n",
    "    mad.lo.u32 %r19, %r18, %r11, %r17; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3; ld.global.nc.f32 %f9, [%rd3];\n",
    "    sub.f32 %f7, %f7, %f6; fma.rn.f32 %f6, %f7, %f3, %f6; sub.f32 %f9, %f9, %f8; fma.rn.f32 %f8, %f9, %f3, %f8;\n",
    "    sub.f32 %f8, %f8, %f6; fma.rn.f32 %f10, %f8, %f5, %f6; // err_up\n",
    "    // Sample center + 3x3 min/max + 5x5 cross/ring mean (9 taps)\n",
    "    sub.s32 %s0, %r9, 1; sub.s32 %s1, %r10, 1;\n",
    "    mov.s32 %s2, %r4; mov.s32 %s3, %r8;\n",
    "    sub.s32 %s4, %s2, 1; max.s32 %s4, %s4, 0; add.s32 %s5, %s2, 1; min.s32 %s5, %s5, %s0;\n",
    "    sub.s32 %s6, %s3, 1; max.s32 %s6, %s6, 0; add.s32 %s7, %s3, 1; min.s32 %s7, %s7, %s1;\n",
    "    mad.lo.u32 %r20, %r8, %r9, %r4; shl.b32 %r20, %r20, 2; cvt.u64.u32 %rd4, %r20; add.u64 %rd3, %rd0, %rd4; ld.global.nc.f32 %f11, [%rd3]; // center\n",
    "    mov.f32 %f12, %f11; mov.f32 %f13, %f11; // lmin3, lmax3\n",
    "    mov.f32 %f14, %f11; // mu5 acc\n",
    "    mad.lo.s32 %s8, %s6, %r9, %s4; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15;\n",
    "    mad.lo.s32 %s8, %s6, %r9, %s2; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s6, %r9, %s5; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15;\n",
    "    mad.lo.s32 %s8, %s3, %r9, %s4; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s3, %r9, %s5; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s7, %r9, %s4; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15;\n",
    "    mad.lo.s32 %s8, %s7, %r9, %s2; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s7, %r9, %s5; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; min.f32 %f12, %f12, %f15; max.f32 %f13, %f13, %f15;\n",
    "    // Outer +-2 cross taps for 5x5 band mean\n",
    "    sub.s32 %s4, %s2, 2; max.s32 %s4, %s4, 0; add.s32 %s5, %s2, 2; min.s32 %s5, %s5, %s0;\n",
    "    sub.s32 %s6, %s3, 2; max.s32 %s6, %s6, 0; add.s32 %s7, %s3, 2; min.s32 %s7, %s7, %s1;\n",
    "    mad.lo.s32 %s8, %s3, %r9, %s4; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s3, %r9, %s5; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s6, %r9, %s2; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; add.f32 %f14, %f14, %f15;\n",
    "    mad.lo.s32 %s8, %s7, %r9, %s2; shl.b32 %r21, %s8, 2; cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd0, %rd3; ld.global.nc.f32 %f15, [%rd3]; add.f32 %f14, %f14, %f15;\n",
    "    mul.f32 %f14, %f14, 0f3DE38E39; // 1/9\n",
    "    fma.rn.f32 %f16, %f10, %f0, %f11; // y_ibp\n",
    "    // Frequency-separated asinh micro-contrast\n",
    "    sub.f32 %f17, %f16, %f14;\n",
    "    abs.f32 %f18, %f17; sub.f32 %f18, %f18, 0f3BC49BA6; mul.f32 %f18, %f18, 0f42200000; max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    add.f32 %f19, %f16, 0fBCF5C28F; mul.f32 %f19, %f19, 0f41400000; max.f32 %f19, %f19, 0f00000000; min.f32 %f19, %f19, 0f3F800000;\n",
    "    sub.f32 %f20, 0f3F7851EC, %f16; mul.f32 %f20, %f20, 0f41400000; max.f32 %f20, %f20, 0f00000000; min.f32 %f20, %f20, 0f3F800000;\n",
    "    mul.f32 %f18, %f18, %f19; mul.f32 %f18, %f18, %f20; mul.f32 %f18, %f18, %f1;\n",
    "    mul.f32 %f21, %f17, %f17; fma.rn.f32 %f21, %f21, 0f43100000, 0f3F800000; rsqrt.approx.f32 %f21, %f21;\n",
    "    mul.f32 %f17, %f17, %f21; fma.rn.f32 %f16, %f17, %f18, %f16;\n",
    "    max.f32 %f16, %f16, %f12; min.f32 %f16, %f16, %f13;\n",
    "    max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f3F800000;\n",
    "    add.u64 %rd5, %rd2, %rd4; st.global.f32 [%rd5], %f16;\n",
    "AU2_IBPU_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 7. Video: 4x4 Catmull-Rom + AV1-style Local Linear CfL (NV12) + Film Finish -> R10G10B10A2
    // =========================================================================
    ".visible .entry hc_au2_cfl_nv12_to_r10(\n",
    "    .param .u64 p_y_final,\n",
    "    .param .u64 p_y_src_norm,\n",
    "    .param .u64 p_uv_u8,\n",
    "    .param .u64 p_dst_r10,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_cfl_str,\n",
    "    .param .u32 p_film_en,\n",
    "    .param .f32 p_film_k,\n",
    "    .param .f32 p_grain_amp,\n",
    "    .param .f32 p_vig_str,\n",
    "    .param .f32 p_hal_str,\n",
    "    .param .f32 p_warm_u,\n",
    "    .param .f32 p_warm_v,\n",
    "    .param .u32 p_frame_idx\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<26>;\n",
    "    .reg .s32 %s<14>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<80>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_CFL_END;\n",
    "    ld.param.u64 %rd0, [p_y_final]; ld.param.u64 %rd1, [p_y_src_norm];\n",
    "    ld.param.u64 %rd2, [p_uv_u8]; ld.param.u64 %rd3, [p_dst_r10];\n",
    "    ld.param.u32 %r11, [p_sw]; ld.param.u32 %r12, [p_sh];\n",
    "    ld.param.f32 %f0, [p_cfl_str];\n",
    "    mad.lo.u32 %r13, %r8, %r9, %r4; shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd4, %r14;\n",
    "    add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f1, [%rd5]; // y_4k [0..1]\n",
    "    // HEVC Type-0 4:2:0 chroma siting (left horizontal, center vertical)\n",
    "    shr.u32 %r15, %r11, 1; shr.u32 %r16, %r12, 1; // cw, ch\n",
    "    cvt.rn.f32.u32 %f2, %r4; cvt.rn.f32.u32 %f3, %r15; mul.f32 %f2, %f2, %f3; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3; max.f32 %f2, %f2, 0f00000000; // fx_c\n",
    "    cvt.rn.f32.u32 %f4, %r8; add.f32 %f4, %f4, 0f3F000000; cvt.rn.f32.u32 %f5, %r16; mul.f32 %f4, %f4, %f5; cvt.rn.f32.u32 %f5, %r10; div.rn.f32 %f4, %f4, %f5; add.f32 %f4, %f4, 0fBF000000; max.f32 %f4, %f4, 0f00000000; // fy_c\n",
    "    sub.s32 %s0, %r15, 1; sub.s32 %s1, %r16, 1;\n",
    "    cvt.rzi.s32.f32 %s2, %f2; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s0; // ix_c\n",
    "    cvt.rzi.s32.f32 %s3, %f4; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s1; // iy_c\n",
    "    cvt.rn.f32.s32 %f6, %s2; sub.f32 %f6, %f2, %f6; max.f32 %f6, %f6, 0f00000000; min.f32 %f6, %f6, 0f3F800000; // tx_c\n",
    "    cvt.rn.f32.s32 %f7, %s3; sub.f32 %f7, %f4, %f7; max.f32 %f7, %f7, 0f00000000; min.f32 %f7, %f7, 0f3F800000; // ty_c\n",
    "    // Catmull-Rom horizontal weights (%f8..%f11) and vertical weights (%f12..%f15)\n",
    "    mul.f32 %f16, %f6, %f6; mul.f32 %f17, %f16, %f6;\n",
    "    mul.f32 %f8, %f6, 0fBF000000; add.f32 %f8, %f8, %f16; fma.rn.f32 %f8, %f17, 0fBF000000, %f8;\n",
    "    fma.rn.f32 %f9, %f16, 0fC0200000, 0f3F800000; fma.rn.f32 %f9, %f17, 0f3FC00000, %f9;\n",
    "    mul.f32 %f10, %f6, 0f3F000000; fma.rn.f32 %f10, %f16, 0f40000000, %f10; fma.rn.f32 %f10, %f17, 0fBFC00000, %f10;\n",
    "    mul.f32 %f11, %f16, 0fBF000000; fma.rn.f32 %f11, %f17, 0f3F000000, %f11;\n",
    "    mul.f32 %f16, %f7, %f7; mul.f32 %f17, %f16, %f7;\n",
    "    mul.f32 %f12, %f7, 0fBF000000; add.f32 %f12, %f12, %f16; fma.rn.f32 %f12, %f17, 0fBF000000, %f12;\n",
    "    fma.rn.f32 %f13, %f16, 0fC0200000, 0f3F800000; fma.rn.f32 %f13, %f17, 0f3FC00000, %f13;\n",
    "    mul.f32 %f14, %f7, 0f3F000000; fma.rn.f32 %f14, %f16, 0f40000000, %f14; fma.rn.f32 %f14, %f17, 0fBFC00000, %f14;\n",
    "    mul.f32 %f15, %f16, 0fBF000000; fma.rn.f32 %f15, %f17, 0f3F000000, %f15;\n",
    "    // 4x4 NV12 Catmull-Rom chroma + 2x2 min/max\n",
    "    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000; // u_cat, v_cat\n",
    "    mov.f32 %f20, 0f3F800000; mov.f32 %f21, 0fBF800000; // umin, umax\n",
    "    mov.f32 %f22, 0f3F800000; mov.f32 %f23, 0fBF800000; // vmin, vmax\n",
    "    mov.s32 %s4, -1;\n",
    "AU2_CFL_CR_Y:\n",
    "    add.s32 %s6, %s3, %s4; max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %s1;\n",
    "    setp.eq.s32 %p4, %s4, -1; selp.f32 %f24, %f12, %f15, %p4;\n",
    "    setp.eq.s32 %p4, %s4, 0; selp.f32 %f24, %f13, %f24, %p4;\n",
    "    setp.eq.s32 %p4, %s4, 1; selp.f32 %f24, %f14, %f24, %p4;\n",
    "    mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000;\n",
    "    mov.s32 %s5, -1;\n",
    "AU2_CFL_CR_X:\n",
    "    add.s32 %s7, %s2, %s5; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %s0;\n",
    "    setp.eq.s32 %p4, %s5, -1; selp.f32 %f27, %f8, %f11, %p4;\n",
    "    setp.eq.s32 %p4, %s5, 0; selp.f32 %f27, %f9, %f27, %p4;\n",
    "    setp.eq.s32 %p4, %s5, 1; selp.f32 %f27, %f10, %f27, %p4;\n",
    "    mad.lo.u32 %r17, %s6, %r15, %s7; shl.b32 %r17, %r17, 1; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd2, %rd6;\n",
    "    ld.global.nc.u8 %r18, [%rd6]; ld.global.nc.u8 %r19, [%rd6+1];\n",
    "    cvt.rn.f32.u32 %f28, %r18; add.f32 %f28, %f28, 0fC3000000; mul.f32 %f28, %f28, 0f3B924925;\n",
    "    cvt.rn.f32.u32 %f29, %r19; add.f32 %f29, %f29, 0fC3000000; mul.f32 %f29, %f29, 0f3B924925;\n",
    "    fma.rn.f32 %f25, %f28, %f27, %f25; fma.rn.f32 %f26, %f29, %f27, %f26;\n",
    "    setp.ge.s32 %p4, %s4, 0; setp.le.s32 %p5, %s4, 1; and.pred %p4, %p4, %p5;\n",
    "    setp.ge.s32 %p5, %s5, 0; and.pred %p4, %p4, %p5; setp.le.s32 %p5, %s5, 1; and.pred %p4, %p4, %p5;\n",
    "    @!%p4 bra AU2_CFL_CR_NX;\n",
    "    min.f32 %f20, %f20, %f28; max.f32 %f21, %f21, %f28;\n",
    "    min.f32 %f22, %f22, %f29; max.f32 %f23, %f23, %f29;\n",
    "AU2_CFL_CR_NX:\n",
    "    add.s32 %s5, %s5, 1; setp.le.s32 %p4, %s5, 2; @%p4 bra AU2_CFL_CR_X;\n",
    "    fma.rn.f32 %f18, %f25, %f24, %f18; fma.rn.f32 %f19, %f26, %f24, %f19;\n",
    "    add.s32 %s4, %s4, 1; setp.le.s32 %p4, %s4, 2; @%p4 bra AU2_CFL_CR_Y;\n",
    "    // Clamp Catmull-Rom chroma softly before CfL\n",
    "    max.f32 %f18, %f18, %f20; min.f32 %f18, %f18, %f21;\n",
    "    max.f32 %f19, %f19, %f22; min.f32 %f19, %f19, %f23;\n",
    "    // AV1-style 3x3 Local Linear CfL driven by co-located source luma\n",
    "    setp.le.f32 %p4, %f0, 0f3A83126F; @%p4 bra AU2_CFL_FILM;\n",
    "    sub.s32 %s8, %r11, 1; sub.s32 %s9, %r12, 1;\n",
    "    mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000; mov.f32 %f32, 0f00000000; // sum_y, sum_u, sum_v\n",
    "    mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000; // sum_yy, sum_yu, sum_yv\n",
    "    mov.s32 %s4, -1;\n",
    "AU2_CFL_FIT_Y:\n",
    "    add.s32 %s6, %s3, %s4; max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %s1;\n",
    "    shl.b32 %s10, %s6, 1; min.s32 %s10, %s10, %s9;\n",
    "    mov.s32 %s5, -1;\n",
    "AU2_CFL_FIT_X:\n",
    "    add.s32 %s7, %s2, %s5; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %s0;\n",
    "    shl.b32 %s11, %s7, 1; min.s32 %s11, %s11, %s8;\n",
    "    mad.lo.u32 %r17, %s10, %r11, %s11; shl.b32 %r17, %r17, 2; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd1, %rd6; ld.global.nc.f32 %f36, [%rd6];\n",
    "    mad.lo.u32 %r17, %s6, %r15, %s7; shl.b32 %r17, %r17, 1; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd2, %rd6;\n",
    "    ld.global.nc.u8 %r18, [%rd6]; ld.global.nc.u8 %r19, [%rd6+1];\n",
    "    cvt.rn.f32.u32 %f37, %r18; add.f32 %f37, %f37, 0fC3000000; mul.f32 %f37, %f37, 0f3B924925;\n",
    "    cvt.rn.f32.u32 %f38, %r19; add.f32 %f38, %f38, 0fC3000000; mul.f32 %f38, %f38, 0f3B924925;\n",
    "    add.f32 %f30, %f30, %f36; add.f32 %f31, %f31, %f37; add.f32 %f32, %f32, %f38;\n",
    "    fma.rn.f32 %f33, %f36, %f36, %f33; fma.rn.f32 %f34, %f36, %f37, %f34; fma.rn.f32 %f35, %f36, %f38, %f35;\n",
    "    add.s32 %s5, %s5, 1; setp.le.s32 %p4, %s5, 1; @%p4 bra AU2_CFL_FIT_X;\n",
    "    add.s32 %s4, %s4, 1; setp.le.s32 %p4, %s4, 1; @%p4 bra AU2_CFL_FIT_Y;\n",
    "    mul.f32 %f30, %f30, 0f3DE38E39; mul.f32 %f31, %f31, 0f3DE38E39; mul.f32 %f32, %f32, 0f3DE38E39;\n",
    "    neg.f32 %f36, %f30;\n",
    "    mul.f32 %f33, %f33, 0f3DE38E39; fma.rn.f32 %f33, %f36, %f30, %f33; add.f32 %f33, %f33, 0f38D1B717;\n",
    "    mul.f32 %f34, %f34, 0f3DE38E39; fma.rn.f32 %f34, %f36, %f31, %f34;\n",
    "    mul.f32 %f35, %f35, 0f3DE38E39; fma.rn.f32 %f35, %f36, %f32, %f35;\n",
    "    div.rn.f32 %f39, %f34, %f33; max.f32 %f39, %f39, 0fBF266666; min.f32 %f39, %f39, 0f3F266666; // a_u\n",
    "    div.rn.f32 %f40, %f35, %f33; max.f32 %f40, %f40, 0fBF266666; min.f32 %f40, %f40, 0f3F266666; // a_v\n",
    "    // 2x2 bilinear co-located source luma y_lr at (fx_c, fy_c)\n",
    "    add.s32 %s6, %s2, 1; min.s32 %s6, %s6, %s0; add.s32 %s7, %s3, 1; min.s32 %s7, %s7, %s1;\n",
    "    shl.b32 %s10, %s2, 1; min.s32 %s10, %s10, %s8; shl.b32 %s11, %s6, 1; min.s32 %s11, %s11, %s8;\n",
    "    shl.b32 %s12, %s3, 1; min.s32 %s12, %s12, %s9; shl.b32 %s13, %s7, 1; min.s32 %s13, %s13, %s9;\n",
    "    mad.lo.u32 %r17, %s12, %r11, %s10; shl.b32 %r17, %r17, 2; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd1, %rd6; ld.global.nc.f32 %f41, [%rd6];\n",
    "    mad.lo.u32 %r17, %s12, %r11, %s11; shl.b32 %r17, %r17, 2; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd1, %rd6; ld.global.nc.f32 %f42, [%rd6];\n",
    "    mad.lo.u32 %r17, %s13, %r11, %s10; shl.b32 %r17, %r17, 2; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd1, %rd6; ld.global.nc.f32 %f43, [%rd6];\n",
    "    mad.lo.u32 %r17, %s13, %r11, %s11; shl.b32 %r17, %r17, 2; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd1, %rd6; ld.global.nc.f32 %f44, [%rd6];\n",
    "    sub.f32 %f42, %f42, %f41; fma.rn.f32 %f41, %f42, %f6, %f41;\n",
    "    sub.f32 %f44, %f44, %f43; fma.rn.f32 %f43, %f44, %f6, %f43;\n",
    "    sub.f32 %f43, %f43, %f41; fma.rn.f32 %f41, %f43, %f7, %f41; // y_lr\n",
    "    mul.f32 %f45, %f33, 0f41C80000; max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000; mul.f32 %f45, %f45, %f0; // w_cfl\n",
    "    sub.f32 %f46, %f1, %f41; mul.f32 %f46, %f46, %f45; // w_cfl * (y_4k - y_lr)\n",
    "    fma.rn.f32 %f18, %f39, %f46, %f18;\n",
    "    fma.rn.f32 %f19, %f40, %f46, %f19;\n",
    "    add.f32 %f47, %f20, 0fBC75C28F; add.f32 %f48, %f21, 0f3C75C28F; max.f32 %f18, %f18, %f47; min.f32 %f18, %f18, %f48;\n",
    "    add.f32 %f47, %f22, 0fBC75C28F; add.f32 %f48, %f23, 0f3C75C28F; max.f32 %f19, %f19, %f47; min.f32 %f19, %f19, %f48;\n",
    "AU2_CFL_FILM:\n",
    "    // Optional Cinema Film Finishing (skipped when p_film_en == 0)\n",
    "    ld.param.u32 %r20, [p_film_en]; setp.eq.u32 %p4, %r20, 0; @%p4 bra AU2_CFL_RGB;\n",
    "    ld.param.f32 %f50, [p_film_k]; ld.param.f32 %f51, [p_grain_amp]; ld.param.f32 %f52, [p_vig_str];\n",
    "    ld.param.f32 %f53, [p_hal_str]; ld.param.f32 %f54, [p_warm_u]; ld.param.f32 %f55, [p_warm_v];\n",
    "    setp.gt.f32 %p4, %f50, 0f3F8020C5; @!%p4 bra AU2_CFL_VIG;\n",
    "    sub.f32 %f56, %f1, 0f3F000000; mul.f32 %f56, %f56, 0f40000000;\n",
    "    setp.lt.f32 %p4, %f56, 0f00000000; abs.f32 %f57, %f56; mul.f32 %f57, %f57, %f50;\n",
    "    fma.rn.f32 %f58, %f57, %f57, 0f3F800000; sqrt.approx.f32 %f58, %f58; add.f32 %f58, %f57, %f58; max.f32 %f58, %f58, 0f3F800000; lg2.approx.f32 %f58, %f58;\n",
    "    fma.rn.f32 %f59, %f50, %f50, 0f3F800000; sqrt.approx.f32 %f59, %f59; add.f32 %f59, %f50, %f59; max.f32 %f59, %f59, 0f3F800000; lg2.approx.f32 %f59, %f59;\n",
    "    div.rn.f32 %f58, %f58, %f59; @%p4 neg.f32 %f58, %f58;\n",
    "    fma.rn.f32 %f1, %f58, 0f3F000000, 0f3F000000; max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f3F800000;\n",
    "AU2_CFL_VIG:\n",
    "    cvt.rn.f32.u32 %f56, %r4; cvt.rn.f32.u32 %f57, %r9; div.rn.f32 %f56, %f56, %f57; fma.rn.f32 %f56, %f56, 0f40000000, 0fBF800000;\n",
    "    cvt.rn.f32.u32 %f58, %r8; cvt.rn.f32.u32 %f59, %r10; div.rn.f32 %f58, %f58, %f59; fma.rn.f32 %f58, %f58, 0f40000000, 0fBF800000;\n",
    "    mul.f32 %f56, %f56, %f56; fma.rn.f32 %f56, %f58, %f58, %f56; min.f32 %f56, %f56, 0f40000000;\n",
    "    mul.f32 %f56, %f56, %f52; fma.rn.f32 %f56, %f56, 0fBF000000, 0f3F800000; mul.f32 %f1, %f1, %f56;\n",
    "    sub.f32 %f57, %f1, 0f3F51EB85; max.f32 %f57, %f57, 0f00000000; mul.f32 %f57, %f57, %f53;\n",
    "    fma.rn.f32 %f1, %f57, 0f3F8CCCCD, %f1; min.f32 %f1, %f1, 0f3F800000;\n",
    "    fma.rn.f32 %f18, %f54, 0f3B924925, %f18; fma.rn.f32 %f19, %f55, 0f3B924925, %f19;\n",
    "    fma.rn.f32 %f19, %f57, 0f3EE66666, %f19;\n",
    "    setp.gt.f32 %p4, %f51, 0f38D1B717; @!%p4 bra AU2_CFL_RGB;\n",
    "    ld.param.u32 %r21, [p_frame_idx];\n",
    "    mul.lo.u32 %r22, %r4, 374761393; mul.lo.u32 %r23, %r8, 668265263; mul.lo.u32 %r24, %r21, 1274126177;\n",
    "    xor.b32 %r22, %r22, %r23; xor.b32 %r22, %r22, %r24;\n",
    "    shr.u32 %r25, %r22, 13; xor.b32 %r22, %r22, %r25; mul.lo.u32 %r22, %r22, 1274126177;\n",
    "    shr.u32 %r25, %r22, 16; xor.b32 %r22, %r22, %r25; and.b32 %r22, %r22, 65535;\n",
    "    cvt.rn.f32.u32 %f56, %r22; fma.rn.f32 %f56, %f56, 0f37800080, 0fBF000000;\n",
    "    sub.f32 %f57, 0f3F800000, %f1; mul.f32 %f57, %f57, %f1; mul.f32 %f57, %f57, 0f40800000;\n",
    "    max.f32 %f57, %f57, 0f00000000; min.f32 %f57, %f57, 0f3F800000;\n",
    "    mul.f32 %f56, %f56, %f57; fma.rn.f32 %f1, %f56, %f51, %f1;\n",
    "    max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f3F800000;\n",
    "AU2_CFL_RGB:\n",
    "    // Rec.709 YCbCr -> RGB [0..1] -> R10G10B10A2\n",
    "    fma.rn.f32 %f60, %f19, 0f3FC9930C, %f1;\n",
    "    fma.rn.f32 %f61, %f18, 0fBE3FD1EF, %f1; fma.rn.f32 %f61, %f19, 0fBEEFADFC, %f61;\n",
    "    fma.rn.f32 %f62, %f18, 0f3FED844D, %f1;\n",
    "    max.f32 %f60, %f60, 0f00000000; min.f32 %f60, %f60, 0f3F800000; mul.f32 %f60, %f60, 0f447FC000;\n",
    "    max.f32 %f61, %f61, 0f00000000; min.f32 %f61, %f61, 0f3F800000; mul.f32 %f61, %f61, 0f447FC000;\n",
    "    max.f32 %f62, %f62, 0f00000000; min.f32 %f62, %f62, 0f3F800000; mul.f32 %f62, %f62, 0f447FC000;\n",
    "    cvt.rni.u32.f32 %r20, %f60; cvt.rni.u32.f32 %r21, %f61; cvt.rni.u32.f32 %r22, %f62;\n",
    "    min.u32 %r20, %r20, 1023; min.u32 %r21, %r21, 1023; min.u32 %r22, %r22, 1023;\n",
    "    shl.b32 %r21, %r21, 10; shl.b32 %r22, %r22, 20;\n",
    "    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, 0xC0000000;\n",
    "    add.u64 %rd7, %rd3, %rd4; st.global.u32 [%rd7], %r20;\n",
    "AU2_CFL_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 8. Image: 4x4 Catmull-Rom + AV1-style Local Linear CfL (4:4:4) -> RGB16 LE
    // =========================================================================
    ".visible .entry hc_au2_cfl_ycbcr444_to_rgb16(\n",
    "    .param .u64 p_y_final,\n",
    "    .param .u64 p_y_src_norm,\n",
    "    .param .u64 p_cb_src,\n",
    "    .param .u64 p_cr_src,\n",
    "    .param .u64 p_out_rgb16,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_cfl_str\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<56>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_ICFL_END;\n",
    "    ld.param.u64 %rd0, [p_y_final]; ld.param.u64 %rd1, [p_y_src_norm];\n",
    "    ld.param.u64 %rd2, [p_cb_src]; ld.param.u64 %rd3, [p_cr_src]; ld.param.u64 %rd4, [p_out_rgb16];\n",
    "    ld.param.u32 %r11, [p_sw]; ld.param.u32 %r12, [p_sh]; ld.param.f32 %f0, [p_cfl_str];\n",
    "    mad.lo.u32 %r13, %r8, %r9, %r4; shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd5, %r14;\n",
    "    add.u64 %rd6, %rd0, %rd5; ld.global.nc.f32 %f1, [%rd6]; // y_4k\n",
    "    // Center-aligned source coord\n",
    "    cvt.rn.f32.u32 %f2, %r4; add.f32 %f2, %f2, 0f3F000000; cvt.rn.f32.u32 %f3, %r11; mul.f32 %f2, %f2, %f3; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3; add.f32 %f2, %f2, 0fBF000000; max.f32 %f2, %f2, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f4, %r8; add.f32 %f4, %f4, 0f3F000000; cvt.rn.f32.u32 %f5, %r12; mul.f32 %f4, %f4, %f5; cvt.rn.f32.u32 %f5, %r10; div.rn.f32 %f4, %f4, %f5; add.f32 %f4, %f4, 0fBF000000; max.f32 %f4, %f4, 0f00000000;\n",
    "    sub.s32 %s0, %r11, 1; sub.s32 %s1, %r12, 1;\n",
    "    cvt.rzi.s32.f32 %s2, %f2; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s0;\n",
    "    cvt.rzi.s32.f32 %s3, %f4; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s1;\n",
    "    cvt.rn.f32.s32 %f6, %s2; sub.f32 %f6, %f2, %f6; max.f32 %f6, %f6, 0f00000000; min.f32 %f6, %f6, 0f3F800000;\n",
    "    cvt.rn.f32.s32 %f7, %s3; sub.f32 %f7, %f4, %f7; max.f32 %f7, %f7, 0f00000000; min.f32 %f7, %f7, 0f3F800000;\n",
    "    // Catmull-Rom weights\n",
    "    mul.f32 %f16, %f6, %f6; mul.f32 %f17, %f16, %f6;\n",
    "    mul.f32 %f8, %f6, 0fBF000000; add.f32 %f8, %f8, %f16; fma.rn.f32 %f8, %f17, 0fBF000000, %f8;\n",
    "    fma.rn.f32 %f9, %f16, 0fC0200000, 0f3F800000; fma.rn.f32 %f9, %f17, 0f3FC00000, %f9;\n",
    "    mul.f32 %f10, %f6, 0f3F000000; fma.rn.f32 %f10, %f16, 0f40000000, %f10; fma.rn.f32 %f10, %f17, 0fBFC00000, %f10;\n",
    "    mul.f32 %f11, %f16, 0fBF000000; fma.rn.f32 %f11, %f17, 0f3F000000, %f11;\n",
    "    mul.f32 %f16, %f7, %f7; mul.f32 %f17, %f16, %f7;\n",
    "    mul.f32 %f12, %f7, 0fBF000000; add.f32 %f12, %f12, %f16; fma.rn.f32 %f12, %f17, 0fBF000000, %f12;\n",
    "    fma.rn.f32 %f13, %f16, 0fC0200000, 0f3F800000; fma.rn.f32 %f13, %f17, 0f3FC00000, %f13;\n",
    "    mul.f32 %f14, %f7, 0f3F000000; fma.rn.f32 %f14, %f16, 0f40000000, %f14; fma.rn.f32 %f14, %f17, 0fBFC00000, %f14;\n",
    "    mul.f32 %f15, %f16, 0fBF000000; fma.rn.f32 %f15, %f17, 0f3F000000, %f15;\n",
    "    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;\n",
    "    mov.f32 %f20, 0f3F800000; mov.f32 %f21, 0fBF800000;\n",
    "    mov.f32 %f22, 0f3F800000; mov.f32 %f23, 0fBF800000;\n",
    "    mov.s32 %s4, -1;\n",
    "AU2_ICFL_CR_Y:\n",
    "    add.s32 %s6, %s3, %s4; max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %s1;\n",
    "    setp.eq.s32 %p4, %s4, -1; selp.f32 %f24, %f12, %f15, %p4;\n",
    "    setp.eq.s32 %p4, %s4, 0; selp.f32 %f24, %f13, %f24, %p4;\n",
    "    setp.eq.s32 %p4, %s4, 1; selp.f32 %f24, %f14, %f24, %p4;\n",
    "    mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000;\n",
    "    mov.s32 %s5, -1;\n",
    "AU2_ICFL_CR_X:\n",
    "    add.s32 %s7, %s2, %s5; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %s0;\n",
    "    setp.eq.s32 %p4, %s5, -1; selp.f32 %f27, %f8, %f11, %p4;\n",
    "    setp.eq.s32 %p4, %s5, 0; selp.f32 %f27, %f9, %f27, %p4;\n",
    "    setp.eq.s32 %p4, %s5, 1; selp.f32 %f27, %f10, %f27, %p4;\n",
    "    mad.lo.u32 %r15, %s6, %r11, %s7; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15;\n",
    "    add.u64 %rd8, %rd2, %rd7; ld.global.nc.f32 %f28, [%rd8];\n",
    "    add.u64 %rd8, %rd3, %rd7; ld.global.nc.f32 %f29, [%rd8];\n",
    "    fma.rn.f32 %f25, %f28, %f27, %f25; fma.rn.f32 %f26, %f29, %f27, %f26;\n",
    "    setp.ge.s32 %p4, %s4, 0; setp.le.s32 %p5, %s4, 1; and.pred %p4, %p4, %p5;\n",
    "    setp.ge.s32 %p5, %s5, 0; and.pred %p4, %p4, %p5; setp.le.s32 %p5, %s5, 1; and.pred %p4, %p4, %p5;\n",
    "    @!%p4 bra AU2_ICFL_CR_NX;\n",
    "    min.f32 %f20, %f20, %f28; max.f32 %f21, %f21, %f28;\n",
    "    min.f32 %f22, %f22, %f29; max.f32 %f23, %f23, %f29;\n",
    "AU2_ICFL_CR_NX:\n",
    "    add.s32 %s5, %s5, 1; setp.le.s32 %p4, %s5, 2; @%p4 bra AU2_ICFL_CR_X;\n",
    "    fma.rn.f32 %f18, %f25, %f24, %f18; fma.rn.f32 %f19, %f26, %f24, %f19;\n",
    "    add.s32 %s4, %s4, 1; setp.le.s32 %p4, %s4, 2; @%p4 bra AU2_ICFL_CR_Y;\n",
    "    max.f32 %f18, %f18, %f20; min.f32 %f18, %f18, %f21;\n",
    "    max.f32 %f19, %f19, %f22; min.f32 %f19, %f19, %f23;\n",
    "    // 3x3 Local Linear CfL refinement\n",
    "    setp.le.f32 %p4, %f0, 0f3A83126F; @%p4 bra AU2_ICFL_RGB;\n",
    "    mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000; mov.f32 %f32, 0f00000000;\n",
    "    mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;\n",
    "    mov.s32 %s4, -1;\n",
    "AU2_ICFL_FIT_Y:\n",
    "    add.s32 %s6, %s3, %s4; max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %s1;\n",
    "    mov.s32 %s5, -1;\n",
    "AU2_ICFL_FIT_X:\n",
    "    add.s32 %s7, %s2, %s5; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %s0;\n",
    "    mad.lo.u32 %r15, %s6, %r11, %s7; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15;\n",
    "    add.u64 %rd8, %rd1, %rd7; ld.global.nc.f32 %f36, [%rd8];\n",
    "    add.u64 %rd8, %rd2, %rd7; ld.global.nc.f32 %f37, [%rd8];\n",
    "    add.u64 %rd8, %rd3, %rd7; ld.global.nc.f32 %f38, [%rd8];\n",
    "    add.f32 %f30, %f30, %f36; add.f32 %f31, %f31, %f37; add.f32 %f32, %f32, %f38;\n",
    "    fma.rn.f32 %f33, %f36, %f36, %f33; fma.rn.f32 %f34, %f36, %f37, %f34; fma.rn.f32 %f35, %f36, %f38, %f35;\n",
    "    add.s32 %s5, %s5, 1; setp.le.s32 %p4, %s5, 1; @%p4 bra AU2_ICFL_FIT_X;\n",
    "    add.s32 %s4, %s4, 1; setp.le.s32 %p4, %s4, 1; @%p4 bra AU2_ICFL_FIT_Y;\n",
    "    mul.f32 %f30, %f30, 0f3DE38E39; mul.f32 %f31, %f31, 0f3DE38E39; mul.f32 %f32, %f32, 0f3DE38E39;\n",
    "    neg.f32 %f36, %f30;\n",
    "    mul.f32 %f33, %f33, 0f3DE38E39; fma.rn.f32 %f33, %f36, %f30, %f33; add.f32 %f33, %f33, 0f38D1B717;\n",
    "    mul.f32 %f34, %f34, 0f3DE38E39; fma.rn.f32 %f34, %f36, %f31, %f34;\n",
    "    mul.f32 %f35, %f35, 0f3DE38E39; fma.rn.f32 %f35, %f36, %f32, %f35;\n",
    "    div.rn.f32 %f39, %f34, %f33; max.f32 %f39, %f39, 0fBF266666; min.f32 %f39, %f39, 0f3F266666;\n",
    "    div.rn.f32 %f40, %f35, %f33; max.f32 %f40, %f40, 0fBF266666; min.f32 %f40, %f40, 0f3F266666;\n",
    "    add.s32 %s6, %s2, 1; min.s32 %s6, %s6, %s0; add.s32 %s7, %s3, 1; min.s32 %s7, %s7, %s1;\n",
    "    mad.lo.u32 %r15, %s3, %r11, %s2; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15; add.u64 %rd7, %rd1, %rd7; ld.global.nc.f32 %f41, [%rd7];\n",
    "    mad.lo.u32 %r15, %s3, %r11, %s6; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15; add.u64 %rd7, %rd1, %rd7; ld.global.nc.f32 %f42, [%rd7];\n",
    "    mad.lo.u32 %r15, %s7, %r11, %s2; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15; add.u64 %rd7, %rd1, %rd7; ld.global.nc.f32 %f43, [%rd7];\n",
    "    mad.lo.u32 %r15, %s7, %r11, %s6; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15; add.u64 %rd7, %rd1, %rd7; ld.global.nc.f32 %f44, [%rd7];\n",
    "    sub.f32 %f42, %f42, %f41; fma.rn.f32 %f41, %f42, %f6, %f41;\n",
    "    sub.f32 %f44, %f44, %f43; fma.rn.f32 %f43, %f44, %f6, %f43;\n",
    "    sub.f32 %f43, %f43, %f41; fma.rn.f32 %f41, %f43, %f7, %f41;\n",
    "    mul.f32 %f45, %f33, 0f41C80000; max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000; mul.f32 %f45, %f45, %f0;\n",
    "    sub.f32 %f46, %f1, %f41; mul.f32 %f46, %f46, %f45;\n",
    "    fma.rn.f32 %f18, %f39, %f46, %f18; fma.rn.f32 %f19, %f40, %f46, %f19;\n",
    "    add.f32 %f47, %f20, 0fBC75C28F; add.f32 %f48, %f21, 0f3C75C28F; max.f32 %f18, %f18, %f47; min.f32 %f18, %f18, %f48;\n",
    "    add.f32 %f47, %f22, 0fBC75C28F; add.f32 %f48, %f23, 0f3C75C28F; max.f32 %f19, %f19, %f47; min.f32 %f19, %f19, %f48;\n",
    "AU2_ICFL_RGB:\n",
    "    fma.rn.f32 %f50, %f19, 0f3FC9930C, %f1;\n",
    "    fma.rn.f32 %f51, %f18, 0fBE3FD1EF, %f1; fma.rn.f32 %f51, %f19, 0fBEEFADFC, %f51;\n",
    "    fma.rn.f32 %f52, %f18, 0f3FED844D, %f1;\n",
    "    max.f32 %f50, %f50, 0f00000000; min.f32 %f50, %f50, 0f3F800000; mul.f32 %f50, %f50, 0f477FFF00;\n",
    "    max.f32 %f51, %f51, 0f00000000; min.f32 %f51, %f51, 0f3F800000; mul.f32 %f51, %f51, 0f477FFF00;\n",
    "    max.f32 %f52, %f52, 0f00000000; min.f32 %f52, %f52, 0f3F800000; mul.f32 %f52, %f52, 0f477FFF00;\n",
    "    cvt.rni.u32.f32 %r18, %f50; cvt.rni.u32.f32 %r19, %f51; cvt.rni.u32.f32 %r20, %f52;\n",
    "    mul.wide.u32 %rd9, %r13, 6; add.u64 %rd9, %rd4, %rd9;\n",
    "    st.global.u16 [%rd9], %r18; st.global.u16 [%rd9+2], %r19; st.global.u16 [%rd9+4], %r20;\n",
    "AU2_ICFL_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 9. Stage 2 MFSR: Ada OFA Sub-Pixel Multi-Frame Refinement + 3x3 Anti-Ghost Clamp
    // =========================================================================
    ".visible .entry hc_au2_mfsr_r10_refine(\n",
    "    .param .u64 p_prev,\n",
    "    .param .u64 p_cur,\n",
    "    .param .u64 p_out,\n",
    "    .param .u64 p_flow_fwd,\n",
    "    .param .u64 p_cost_fwd,\n",
    "    .param .u64 p_flow_bwd,\n",
    "    .param .u64 p_cost_bwd,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .u32 p_gw,\n",
    "    .param .u32 p_gh,\n",
    "    .param .u32 p_fstride,\n",
    "    .param .u32 p_cstride,\n",
    "    .param .f32 p_mfsr_str\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<32>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<56>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AU2_MF_END;\n",
    "    ld.param.u64 %rd0, [p_prev]; ld.param.u64 %rd1, [p_cur]; ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u64 %rd3, [p_flow_fwd]; ld.param.u64 %rd4, [p_cost_fwd];\n",
    "    ld.param.u64 %rd5, [p_flow_bwd]; ld.param.u64 %rd6, [p_cost_bwd];\n",
    "    ld.param.u32 %r11, [p_gw]; ld.param.u32 %r12, [p_gh];\n",
    "    ld.param.u32 %r13, [p_fstride]; ld.param.u32 %r14, [p_cstride];\n",
    "    ld.param.f32 %f0, [p_mfsr_str];\n",
    "    mad.lo.u32 %r15, %r8, %r9, %r4; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd7, %r15;\n",
    "    add.u64 %rd8, %rd1, %rd7; ld.global.nc.u32 %r16, [%rd8];\n",
    "    // Passthrough if flow missing or disabled\n",
    "    setp.eq.u64 %p4, %rd0, 0; setp.eq.u64 %p5, %rd3, 0; or.pred %p4, %p4, %p5;\n",
    "    setp.eq.u64 %p5, %rd5, 0; or.pred %p4, %p4, %p5;\n",
    "    setp.le.f32 %p5, %f0, 0f3A83126F; or.pred %p4, %p4, %p5;\n",
    "    @%p4 bra AU2_MF_COPY;\n",
    "    // Sample OFA forward & backward flow + cost at destination pixel\n",
    "    add.u32 %r17, %r11, 0xffffffff; add.u32 %r18, %r12, 0xffffffff;\n",
    "    cvt.rn.f32.u32 %f1, %r4; add.f32 %f1, %f1, 0f3F000000; cvt.rn.f32.u32 %f2, %r11; mul.f32 %f1, %f1, %f2; cvt.rn.f32.u32 %f2, %r9; div.rn.f32 %f1, %f1, %f2; add.f32 %f1, %f1, 0fBF000000;\n",
    "    cvt.rn.f32.u32 %f3, %r17; max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, %f3;\n",
    "    cvt.rn.f32.u32 %f4, %r8; add.f32 %f4, %f4, 0f3F000000; cvt.rn.f32.u32 %f5, %r12; mul.f32 %f4, %f4, %f5; cvt.rn.f32.u32 %f5, %r10; div.rn.f32 %f4, %f4, %f5; add.f32 %f4, %f4, 0fBF000000;\n",
    "    cvt.rn.f32.u32 %f6, %r18; max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, %f6;\n",
    "    cvt.rzi.u32.f32 %r19, %f1; cvt.rzi.u32.f32 %r20, %f4;\n",
    "    add.u32 %r21, %r19, 1; min.u32 %r21, %r21, %r17; add.u32 %r22, %r20, 1; min.u32 %r22, %r22, %r18;\n",
    "    cvt.rn.f32.u32 %f2, %r19; sub.f32 %f2, %f1, %f2; cvt.rn.f32.u32 %f5, %r20; sub.f32 %f5, %f4, %f5;\n",
    "    shl.b32 %r23, %r19, 2; shl.b32 %r24, %r21, 2;\n",
    "    // Forward flow (S10.5 -> px)\n",
    "    mad.lo.u32 %r25, %r20, %r13, %r23; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd3, %rd9; ld.global.nc.s16 %s0, [%rd10]; ld.global.nc.s16 %s4, [%rd10+2];\n",
    "    mad.lo.u32 %r25, %r20, %r13, %r24; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd3, %rd9; ld.global.nc.s16 %s1, [%rd10]; ld.global.nc.s16 %s5, [%rd10+2];\n",
    "    mad.lo.u32 %r25, %r22, %r13, %r23; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd3, %rd9; ld.global.nc.s16 %s2, [%rd10]; ld.global.nc.s16 %s6, [%rd10+2];\n",
    "    mad.lo.u32 %r25, %r22, %r13, %r24; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd3, %rd9; ld.global.nc.s16 %s3, [%rd10]; ld.global.nc.s16 %s7, [%rd10+2];\n",
    "    cvt.rn.f32.s32 %f7, %s0; cvt.rn.f32.s32 %f8, %s1; cvt.rn.f32.s32 %f9, %s2; cvt.rn.f32.s32 %f10, %s3;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f11, %f9, %f5, %f7; mul.f32 %f11, %f11, 0f3D000000; // fx\n",
    "    cvt.rn.f32.s32 %f7, %s4; cvt.rn.f32.s32 %f8, %s5; cvt.rn.f32.s32 %f9, %s6; cvt.rn.f32.s32 %f10, %s7;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f12, %f9, %f5, %f7; mul.f32 %f12, %f12, 0f3D000000; // fy\n",
    "    // Backward flow (S10.5 -> px)\n",
    "    mad.lo.u32 %r25, %r20, %r13, %r23; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd5, %rd9; ld.global.nc.s16 %s0, [%rd10]; ld.global.nc.s16 %s4, [%rd10+2];\n",
    "    mad.lo.u32 %r25, %r20, %r13, %r24; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd5, %rd9; ld.global.nc.s16 %s1, [%rd10]; ld.global.nc.s16 %s5, [%rd10+2];\n",
    "    mad.lo.u32 %r25, %r22, %r13, %r23; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd5, %rd9; ld.global.nc.s16 %s2, [%rd10]; ld.global.nc.s16 %s6, [%rd10+2];\n",
    "    mad.lo.u32 %r25, %r22, %r13, %r24; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd5, %rd9; ld.global.nc.s16 %s3, [%rd10]; ld.global.nc.s16 %s7, [%rd10+2];\n",
    "    cvt.rn.f32.s32 %f7, %s0; cvt.rn.f32.s32 %f8, %s1; cvt.rn.f32.s32 %f9, %s2; cvt.rn.f32.s32 %f10, %s3;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f13, %f9, %f5, %f7; mul.f32 %f13, %f13, 0f3D000000; // bx\n",
    "    cvt.rn.f32.s32 %f7, %s4; cvt.rn.f32.s32 %f8, %s5; cvt.rn.f32.s32 %f9, %s6; cvt.rn.f32.s32 %f10, %s7;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f14, %f9, %f5, %f7; mul.f32 %f14, %f14, 0f3D000000; // by\n",
    "    // Costs (max of fwd/bwd nearest block cost)\n",
    "    mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000;\n",
    "    setp.ne.u64 %p4, %rd4, 0; @!%p4 bra AU2_MF_CB;\n",
    "    mad.lo.u32 %r25, %r20, %r14, %r19; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd4, %rd9; ld.global.nc.u8 %r26, [%rd10]; cvt.rn.f32.u32 %f15, %r26;\n",
    "AU2_MF_CB:\n",
    "    setp.ne.u64 %p4, %rd6, 0; @!%p4 bra AU2_MF_CONF;\n",
    "    mad.lo.u32 %r25, %r20, %r14, %r19; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd6, %rd9; ld.global.nc.u8 %r26, [%rd10]; cvt.rn.f32.u32 %f16, %r26;\n",
    "AU2_MF_CONF:\n",
    "    max.f32 %f17, %f15, %f16; sub.f32 %f17, 0f42000000, %f17; mul.f32 %f17, %f17, 0f3D2AAAAB; max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    add.f32 %f18, %f11, %f13; abs.f32 %f18, %f18; add.f32 %f19, %f12, %f14; abs.f32 %f19, %f19; add.f32 %f18, %f18, %f19;\n",
    "    sub.f32 %f19, 0f40000000, %f18; mul.f32 %f19, %f19, 0f3F2AAAAB; max.f32 %f19, %f19, 0f00000000; min.f32 %f19, %f19, 0f3F800000;\n",
    "    mul.f32 %f20, %f17, %f19; // w_geom\n",
    "    setp.le.f32 %p4, %f20, 0f3A83126F; @%p4 bra AU2_MF_COPY;\n",
    "    // Scale backward flow from 1080p OFA space to destination (dw, dh) -> warp prev\n",
    "    add.u32 %r27, %r9, 0xffffffff; add.u32 %r28, %r10, 0xffffffff;\n",
    "    cvt.rn.f32.u32 %f21, %r27; cvt.rn.f32.u32 %f22, %r28;\n",
    "    cvt.rn.f32.u32 %f23, %r9; mul.f32 %f23, %f23, 0f3A888889; // dw/1920\n",
    "    cvt.rn.f32.u32 %f24, %r10; mul.f32 %f24, %f24, 0f39F2B9D6; // dh/1080\n",
    "    cvt.rn.f32.u32 %f25, %r4; fma.rn.f32 %f25, %f13, %f23, %f25; max.f32 %f25, %f25, 0f00000000; min.f32 %f25, %f25, %f21;\n",
    "    cvt.rn.f32.u32 %f26, %r8; fma.rn.f32 %f26, %f14, %f24, %f26; max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, %f22;\n",
    "    cvt.rzi.u32.f32 %r19, %f25; cvt.rzi.u32.f32 %r20, %f26;\n",
    "    add.u32 %r21, %r19, 1; min.u32 %r21, %r21, %r27; add.u32 %r22, %r20, 1; min.u32 %r22, %r22, %r28;\n",
    "    cvt.rn.f32.u32 %f2, %r19; sub.f32 %f2, %f25, %f2; cvt.rn.f32.u32 %f5, %r20; sub.f32 %f5, %f26, %f5;\n",
    "    mad.lo.u32 %r25, %r20, %r9, %r19; shl.b32 %r25, %r25, 2; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd0, %rd9; ld.global.nc.u32 %r23, [%rd10];\n",
    "    mad.lo.u32 %r25, %r20, %r9, %r21; shl.b32 %r25, %r25, 2; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd0, %rd9; ld.global.nc.u32 %r24, [%rd10];\n",
    "    mad.lo.u32 %r25, %r22, %r9, %r19; shl.b32 %r25, %r25, 2; cvt.u64.u32 %rd9, %r25; add.u64 %rd10, %rd0, %rd9; ld.global.nc.u32 %r25, [%rd10];\n",
    "    mad.lo.u32 %r26, %r22, %r9, %r21; shl.b32 %r26, %r26, 2; cvt.u64.u32 %rd9, %r26; add.u64 %rd10, %rd0, %rd9; ld.global.nc.u32 %r26, [%rd10];\n",
    "    // Bilinear prev RGB normalized -> (%f27, %f28, %f29)\n",
    "    and.b32 %r29, %r23, 1023; cvt.rn.f32.u32 %f7, %r29; and.b32 %r29, %r24, 1023; cvt.rn.f32.u32 %f8, %r29;\n",
    "    and.b32 %r29, %r25, 1023; cvt.rn.f32.u32 %f9, %r29; and.b32 %r29, %r26, 1023; cvt.rn.f32.u32 %f10, %r29;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f27, %f9, %f5, %f7; mul.f32 %f27, %f27, 0f3A802008;\n",
    "    shr.u32 %r29, %r23, 10; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f7, %r29; shr.u32 %r29, %r24, 10; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f8, %r29;\n",
    "    shr.u32 %r29, %r25, 10; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f9, %r29; shr.u32 %r29, %r26, 10; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f10, %r29;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f28, %f9, %f5, %f7; mul.f32 %f28, %f28, 0f3A802008;\n",
    "    shr.u32 %r29, %r23, 20; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f7, %r29; shr.u32 %r29, %r24, 20; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f8, %r29;\n",
    "    shr.u32 %r29, %r25, 20; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f9, %r29; shr.u32 %r29, %r26, 20; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f10, %r29;\n",
    "    sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; sub.f32 %f10, %f10, %f9; fma.rn.f32 %f9, %f10, %f2, %f9;\n",
    "    sub.f32 %f9, %f9, %f7; fma.rn.f32 %f29, %f9, %f5, %f7; mul.f32 %f29, %f29, 0f3A802008;\n",
    "    // Current RGB normalized -> (%f30, %f31, %f32)\n",
    "    and.b32 %r29, %r16, 1023; cvt.rn.f32.u32 %f30, %r29; mul.f32 %f30, %f30, 0f3A802008;\n",
    "    shr.u32 %r29, %r16, 10; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f31, %r29; mul.f32 %f31, %f31, 0f3A802008;\n",
    "    shr.u32 %r29, %r16, 20; and.b32 %r29, %r29, 1023; cvt.rn.f32.u32 %f32, %r29; mul.f32 %f32, %f32, 0f3A802008;\n",
    "    // 3x3 neighborhood min/max of cur for anti-ghosting clamp\n",
    "    mov.f32 %f33, %f30; mov.f32 %f34, %f31; mov.f32 %f35, %f32;\n",
    "    mov.f32 %f36, %f30; mov.f32 %f37, %f31; mov.f32 %f38, %f32;\n",
    "    mov.s32 %s8, -1;\n",
    "AU2_MF_NB_Y:\n",
    "    add.s32 %s0, %r8, %s8; max.s32 %s0, %s0, 0; min.s32 %s0, %s0, %r28;\n",
    "    mov.s32 %s9, -1;\n",
    "AU2_MF_NB_X:\n",
    "    add.s32 %s1, %r4, %s9; max.s32 %s1, %s1, 0; min.s32 %s1, %s1, %r27;\n",
    "    mad.lo.u32 %r29, %s0, %r9, %s1; shl.b32 %r29, %r29, 2; cvt.u64.u32 %rd9, %r29; add.u64 %rd10, %rd1, %rd9; ld.global.nc.u32 %r30, [%rd10];\n",
    "    and.b32 %r31, %r30, 1023; cvt.rn.f32.u32 %f39, %r31; mul.f32 %f39, %f39, 0f3A802008; min.f32 %f33, %f33, %f39; max.f32 %f36, %f36, %f39;\n",
    "    shr.u32 %r31, %r30, 10; and.b32 %r31, %r31, 1023; cvt.rn.f32.u32 %f39, %r31; mul.f32 %f39, %f39, 0f3A802008; min.f32 %f34, %f34, %f39; max.f32 %f37, %f37, %f39;\n",
    "    shr.u32 %r31, %r30, 20; and.b32 %r31, %r31, 1023; cvt.rn.f32.u32 %f39, %r31; mul.f32 %f39, %f39, 0f3A802008; min.f32 %f35, %f35, %f39; max.f32 %f38, %f38, %f39;\n",
    "    add.s32 %s9, %s9, 1; setp.le.s32 %p4, %s9, 1; @%p4 bra AU2_MF_NB_X;\n",
    "    add.s32 %s8, %s8, 1; setp.le.s32 %p4, %s8, 1; @%p4 bra AU2_MF_NB_Y;\n",
    "    // Photometric gate w_photo = clamp((0.09 - mean_l1) / 0.06, 0, 1)\n",
    "    sub.f32 %f40, %f27, %f30; abs.f32 %f40, %f40;\n",
    "    sub.f32 %f41, %f28, %f31; abs.f32 %f41, %f41; add.f32 %f40, %f40, %f41;\n",
    "    sub.f32 %f41, %f29, %f32; abs.f32 %f41, %f41; add.f32 %f40, %f40, %f41;\n",
    "    mul.f32 %f40, %f40, 0f3EAAAAAB;\n",
    "    sub.f32 %f40, 0f3DB851EC, %f40; mul.f32 %f40, %f40, 0f41855555; max.f32 %f40, %f40, 0f00000000; min.f32 %f40, %f40, 0f3F800000;\n",
    "    mul.f32 %f42, %f20, %f40; mul.f32 %f42, %f42, %f0; // blend weight\n",
    "    // Clamp prev_w softly into [min3 - 0.045, max3 + 0.045] (allows aligned sub-pixel refinement\n",
    "    // on smooth gradients while w_photo=0 strictly kills any ghost/occlusion jump > 0.09)\n",
    "    add.f32 %f33, %f33, 0fBD3851EC; add.f32 %f36, %f36, 0f3D3851EC;\n",
    "    add.f32 %f34, %f34, 0fBD3851EC; add.f32 %f37, %f37, 0f3D3851EC;\n",
    "    add.f32 %f35, %f35, 0fBD3851EC; add.f32 %f38, %f38, 0f3D3851EC;\n",
    "    max.f32 %f27, %f27, %f33; min.f32 %f27, %f27, %f36;\n",
    "    max.f32 %f28, %f28, %f34; min.f32 %f28, %f28, %f37;\n",
    "    max.f32 %f29, %f29, %f35; min.f32 %f29, %f29, %f38;\n",
    "    sub.f32 %f27, %f27, %f30; fma.rn.f32 %f30, %f27, %f42, %f30;\n",
    "    sub.f32 %f28, %f28, %f31; fma.rn.f32 %f31, %f28, %f42, %f31;\n",
    "    sub.f32 %f29, %f29, %f32; fma.rn.f32 %f32, %f29, %f42, %f32;\n",
    "    max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000; mul.f32 %f30, %f30, 0f447FC000;\n",
    "    max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000; mul.f32 %f31, %f31, 0f447FC000;\n",
    "    max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f3F800000; mul.f32 %f32, %f32, 0f447FC000;\n",
    "    cvt.rni.u32.f32 %r29, %f30; cvt.rni.u32.f32 %r30, %f31; cvt.rni.u32.f32 %r31, %f32;\n",
    "    min.u32 %r29, %r29, 1023; min.u32 %r30, %r30, 1023; min.u32 %r31, %r31, 1023;\n",
    "    shl.b32 %r30, %r30, 10; shl.b32 %r31, %r31, 20;\n",
    "    or.b32 %r16, %r29, %r30; or.b32 %r16, %r16, %r31; or.b32 %r16, %r16, 0xC0000000;\n",
    "AU2_MF_COPY:\n",
    "    add.u64 %rd8, %rd2, %rd7; st.global.u32 [%rd8], %r16;\n",
    "AU2_MF_END:\n",
    "    ret;\n",
    "}\n\n",

    // =========================================================================
    // 10. Fast Device-to-Device u32 Copy (for race-free in-place MFSR swap)
    // =========================================================================
    ".visible .entry hc_au2_copy_u32(\n",
    "    .param .u64 p_src,\n",
    "    .param .u64 p_dst,\n",
    "    .param .u32 p_count\n",
    ")\n{\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .u64 %rd<5>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    ld.param.u32 %r5, [p_count];\n",
    "    setp.ge.u32 %p1, %r4, %r5; @%p1 bra AU2_CP_END;\n",
    "    ld.param.u64 %rd0, [p_src]; ld.param.u64 %rd1, [p_dst];\n",
    "    shl.b32 %r1, %r4, 2; cvt.u64.u32 %rd2, %r1;\n",
    "    add.u64 %rd3, %rd0, %rd2; ld.global.nc.u32 %r2, [%rd3];\n",
    "    add.u64 %rd4, %rd1, %rd2; st.global.u32 [%rd4], %r2;\n",
    "AU2_CP_END:\n",
    "    ret;\n",
    "}\n\0",
);

/// Runtime parameters for `AnalyticUltra2Cuda` video and still-image passes.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticUltra2Params {
    pub deblock_str: f32,
    pub dering_str: f32,
    pub w158_gain: f32,
    pub deband_str: f32,
    pub ibp_lambda: f32,
    pub micro_contrast: f32,
    pub cfl_str: f32,
    pub mfsr_str: f32,
    pub film_enabled: bool,
    pub film_contrast: f32,
    pub grain_amp: f32,
    pub vig_str: f32,
    pub hal_str: f32,
    pub warm_u: f32,
    pub warm_v: f32,
    pub frame_idx: u32,
}

impl Default for AnalyticUltra2Params {
    fn default() -> Self {
        Self {
            deblock_str: 0.45,
            dering_str: 0.25,
            w158_gain: 0.24,
            deband_str: 0.55,
            ibp_lambda: 0.40,
            micro_contrast: 0.14,
            cfl_str: 0.72,
            mfsr_str: 0.28,
            film_enabled: false,
            film_contrast: 1.0,
            grain_amp: 0.0,
            vig_str: 0.0,
            hal_str: 0.0,
            warm_u: 0.0,
            warm_v: 0.0,
            frame_idx: 0,
        }
    }
}

/// Closed-loop self-healing state machine driven by `GpuArtifactAuditor`.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticAdaptiveTuning {
    base_deblock: f32,
    pub deblock_boost: f32,
    pub dering_str: f32,
    pub w158_gain: f32,
    pub deband_str: f32,
    pub ibp_lambda: f32,
    pub micro_contrast: f32,
    pub cfl_str: f32,
    pub mfsr_str: f32,
    pub heal_events: u64,
}

impl AnalyticAdaptiveTuning {
    pub fn new(src_h: usize, br_norm: f32, presr_already_deblocked: bool) -> Self {
        let base_db = if presr_already_deblocked {
            0.18
        } else if src_h <= 480 {
            0.60
        } else if src_h <= 720 {
            0.40
        } else {
            (0.28 * (1.15 - br_norm * 0.45)).clamp(0.14, 0.40)
        };
        Self {
            base_deblock: base_db,
            deblock_boost: base_db,
            dering_str: if presr_already_deblocked { 0.12 } else { 0.26 },
            w158_gain: 0.24,
            deband_str: 0.55,
            ibp_lambda: 0.40,
            micro_contrast: 0.14,
            cfl_str: 0.72,
            mfsr_str: 0.28,
            heal_events: 0,
        }
    }

    pub fn observe_audit(&mut self, seam_odd_ratio: f32, block_island_pct: f32) -> bool {
        if seam_odd_ratio > 1.14 || block_island_pct > 0.012 {
            self.deblock_boost = (self.deblock_boost + 0.18).min(0.95);
            self.dering_str = (self.dering_str + 0.08).min(0.55);
            self.w158_gain = (self.w158_gain * 0.85).max(0.10);
            self.ibp_lambda = (self.ibp_lambda * 0.80).max(0.18);
            self.micro_contrast = (self.micro_contrast * 0.80).max(0.04);
            self.heal_events += 1;
            true
        } else {
            if seam_odd_ratio <= 1.06 && block_island_pct <= 0.005 {
                self.deblock_boost = (self.deblock_boost * 0.85 + self.base_deblock * 0.15).max(self.base_deblock);
                self.w158_gain = (self.w158_gain * 0.90 + 0.24 * 0.10).min(0.24);
                self.ibp_lambda = (self.ibp_lambda * 0.90 + 0.40 * 0.10).min(0.40);
                self.micro_contrast = (self.micro_contrast * 0.90 + 0.14 * 0.10).min(0.14);
            }
            false
        }
    }

    pub fn to_params(&self, frame_idx: u32) -> AnalyticUltra2Params {
        AnalyticUltra2Params {
            deblock_str: self.deblock_boost,
            dering_str: self.dering_str,
            w158_gain: self.w158_gain,
            deband_str: self.deband_str,
            ibp_lambda: self.ibp_lambda,
            micro_contrast: self.micro_contrast,
            cfl_str: self.cfl_str,
            mfsr_str: self.mfsr_str,
            film_enabled: false,
            film_contrast: 1.0,
            grain_amp: 0.0,
            vig_str: 0.0,
            hal_str: 0.0,
            warm_u: 0.0,
            warm_v: 0.0,
            frame_idx,
        }
    }
}

/// Computes the 2x cascaded octave dimensions from `(sw, sh)` to `(dw, dh)` (max 3 octaves).
pub fn au2_compute_octave_steps(sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut steps = Vec::with_capacity(4);
    if dw <= sw && dh <= sh {
        steps.push((sw, sh, dw, dh));
        return steps;
    }
    let (mut cw, mut ch) = (sw, sh);
    for _ in 0..3 {
        let rem_w = dw as f64 / cw.max(1) as f64;
        let rem_h = dh as f64 / ch.max(1) as f64;
        if rem_w <= 2.15 && rem_h <= 2.15 {
            break;
        }
        let nw = if cw < dw { (cw * 2).min(dw) } else { dw };
        let nh = if ch < dh { (ch * 2).min(dh) } else { dh };
        steps.push((cw, ch, nw, nh));
        cw = nw;
        ch = nh;
        if cw == dw && ch == dh {
            return steps;
        }
    }
    if cw != dw || ch != dh || steps.is_empty() {
        steps.push((cw, ch, dw, dh));
    }
    steps
}

/// Pure-CUDA reusable VRAM engine for Analytic Ultra 2.0 (video NV12->R10 and image RGB24->RGB16).
pub struct AnalyticUltra2Cuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_deblock_y: usize,
    fn_dering_norm_y: usize,
    fn_rgb24_deblock: usize,
    fn_aniso_octave: usize,
    fn_ibp_down: usize,
    fn_ibp_up: usize,
    fn_cfl_nv12_r10: usize,
    fn_cfl_444_rgb16: usize,
    fn_mfsr_refine: usize,
    fn_copy_u32: usize,
    d_in_u8: u64,
    d_tmp_f32: u64,
    d_y_src: u64,
    d_y_a: u64,
    d_y_b: u64,
    d_y_err: u64,
    d_uv_u8: u64,
    d_cb_src: u64,
    d_cr_src: u64,
    d_r10_scratch: u64,
    d_rgb16_out: u64,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    octaves: Vec<(usize, usize, usize, usize)>,
}

impl AnalyticUltra2Cuda {
    pub fn try_init_video(sw: usize, sh: usize, dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_inner(sw, sh, dw, dh, false)
    }

    pub fn try_init_image(sw: usize, sh: usize, dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_inner(sw, sh, dw, dh, true)
    }

    fn try_init_inner(sw: usize, sh: usize, dw: usize, dh: usize, is_image: bool) -> Option<Self> {
        let (sw, sh, dw, dh) = (sw.max(2), sh.max(2), dw.max(2), dh.max(2));
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_ANALYTIC_ULTRA2_PTX.as_bytes()).ok()?;
        let fn_deblock_y = rt.get_fn(module, b"hc_au2_deblock_y_u8_to_f32\0").ok()?;
        let fn_dering_norm_y = rt.get_fn(module, b"hc_au2_dering_norm_y_f32\0").ok()?;
        let fn_rgb24_deblock = rt.get_fn(module, b"hc_au2_rgb24_deblock_ycbcr\0").ok()?;
        let fn_aniso_octave = rt.get_fn(module, b"hc_au2_aniso_octave_step\0").ok()?;
        let fn_ibp_down = rt.get_fn(module, b"hc_au2_ibp_downsample_err\0").ok()?;
        let fn_ibp_up = rt.get_fn(module, b"hc_au2_ibp_micro_contrast\0").ok()?;
        let fn_cfl_nv12_r10 = rt.get_fn(module, b"hc_au2_cfl_nv12_to_r10\0").ok()?;
        let fn_cfl_444_rgb16 = rt.get_fn(module, b"hc_au2_cfl_ycbcr444_to_rgb16\0").ok()?;
        let fn_mfsr_refine = rt.get_fn(module, b"hc_au2_mfsr_r10_refine\0").ok()?;
        let fn_copy_u32 = rt.get_fn(module, b"hc_au2_copy_u32\0").ok()?;

        let src_px = sw * sh;
        let dst_px = dw * dh;
        let in_bytes = if is_image { src_px * 3 } else { src_px };
        let alloc_or_zero = |bytes: usize| -> Option<u64> {
            if bytes == 0 { Some(0) } else { rt.alloc_u64(bytes).ok() }
        };

        let mut ptrs = [0u64; 11];
        let mut ok = true;
        let sizes = [
            in_bytes,
            src_px * 4,
            src_px * 4,
            dst_px * 4,
            dst_px * 4,
            src_px * 4,
            if is_image { 0 } else { (sw / 2).max(1) * (sh / 2).max(1) * 2 },
            if is_image { src_px * 4 } else { 0 },
            if is_image { src_px * 4 } else { 0 },
            if is_image { 0 } else { dst_px * 4 },
            if is_image { dst_px * 6 } else { 0 },
        ];
        for (i, &sz) in sizes.iter().enumerate() {
            match alloc_or_zero(sz) {
                Some(p) => ptrs[i] = p,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            for p in ptrs {
                if p != 0 {
                    rt.free(p);
                }
            }
            rt.unload_module(module);
            return None;
        }

        let octaves = au2_compute_octave_steps(sw, sh, dw, dh);
        Some(Self {
            rt,
            module,
            fn_deblock_y,
            fn_dering_norm_y,
            fn_rgb24_deblock,
            fn_aniso_octave,
            fn_ibp_down,
            fn_ibp_up,
            fn_cfl_nv12_r10,
            fn_cfl_444_rgb16,
            fn_mfsr_refine,
            fn_copy_u32,
            d_in_u8: ptrs[0],
            d_tmp_f32: ptrs[1],
            d_y_src: ptrs[2],
            d_y_a: ptrs[3],
            d_y_b: ptrs[4],
            d_y_err: ptrs[5],
            d_uv_u8: ptrs[6],
            d_cb_src: ptrs[7],
            d_cr_src: ptrs[8],
            d_r10_scratch: ptrs[9],
            d_rgb16_out: ptrs[10],
            sw,
            sh,
            dw,
            dh,
            octaves,
        })
    }

    pub fn dims(&self) -> (usize, usize, usize, usize) {
        (self.sw, self.sh, self.dw, self.dh)
    }

    pub fn octave_count(&self) -> usize {
        self.octaves.len()
    }

    /// Runs the 2x cascaded octave pyramid + optional 1-step IBP + frequency-separated micro-contrast.
    /// Returns the device pointer holding the final normalized `[0..1]` luma plane (`dw * dh * f32`).
    fn run_luma_pyramid(&self, p: &AnalyticUltra2Params, is_tv_range: bool) -> Result<u64, String> {
        let mut p_tmp = self.d_tmp_f32;
        let mut p_ysrc = self.d_y_src;
        let (mut sw_u, mut sh_u) = (self.sw as u32, self.sh as u32);
        let mut dr_f = p.dering_str;
        let mut tv_u = u32::from(is_tv_range);
        let mut params_dr: [*mut c_void; 6] = [
            &mut p_tmp as *mut _ as *mut c_void,
            &mut p_ysrc as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dr_f as *mut _ as *mut c_void,
            &mut tv_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 6-param PTX launch matching allocated FP32 buffers.
        unsafe {
            self.rt.launch_kernel(
                self.fn_dering_norm_y,
                [sw_u.div_ceil(16), sh_u.div_ceil(16), 1],
                [16, 16, 1],
                0,
                &mut params_dr,
            )?;
        }

        let mut cur_ptr = self.d_y_src;
        let mut out_slot = 0usize; // 0 -> d_y_a, 1 -> d_y_b
        let is_upscale = self.dw > self.sw || self.dh > self.sh;
        for (idx, &(iw, ih, ow, oh)) in self.octaves.iter().enumerate() {
            let dst_ptr = if out_slot == 0 { self.d_y_a } else { self.d_y_b };
            // Scale W1.58A8 gain slightly gentler on early octaves to avoid amplifying noise
            let oct_gain = if is_upscale {
                if idx + 1 == self.octaves.len() { p.w158_gain } else { p.w158_gain * 0.65 }
            } else {
                0.0
            };
            let oct_deband = if idx == 0 { p.deband_str } else { p.deband_str * 0.35 };
            let (mut p_in, mut p_out) = (cur_ptr, dst_ptr);
            let (mut iw_u, mut ih_u, mut ow_u, mut oh_u) = (iw as u32, ih as u32, ow as u32, oh as u32);
            let (mut g_f, mut db_f) = (oct_gain, oct_deband);
            let mut params_oct: [*mut c_void; 8] = [
                &mut p_in as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut iw_u as *mut _ as *mut c_void,
                &mut ih_u as *mut _ as *mut c_void,
                &mut ow_u as *mut _ as *mut c_void,
                &mut oh_u as *mut _ as *mut c_void,
                &mut g_f as *mut _ as *mut c_void,
                &mut db_f as *mut _ as *mut c_void,
            ];
            // SAFETY: Valid 8-param PTX launch; d_y_a/d_y_b hold >= dw*dh*4 bytes >= ow*oh*4.
            unsafe {
                self.rt.launch_kernel(
                    self.fn_aniso_octave,
                    [ow_u.div_ceil(16), oh_u.div_ceil(16), 1],
                    [16, 16, 1],
                    0,
                    &mut params_oct,
                )?;
            }
            cur_ptr = dst_ptr;
            out_slot ^= 1;
        }

        if is_upscale && (p.ibp_lambda > 0.001 || p.micro_contrast > 0.001) {
            let final_ptr = if out_slot == 0 { self.d_y_a } else { self.d_y_b };
            let (mut p_hi, mut p_src, mut p_err) = (cur_ptr, self.d_y_src, self.d_y_err);
            let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
            let mut params_d: [*mut c_void; 7] = [
                &mut p_hi as *mut _ as *mut c_void,
                &mut p_src as *mut _ as *mut c_void,
                &mut p_err as *mut _ as *mut c_void,
                &mut sw_u as *mut _ as *mut c_void,
                &mut sh_u as *mut _ as *mut c_void,
                &mut dw_u as *mut _ as *mut c_void,
                &mut dh_u as *mut _ as *mut c_void,
            ];
            // SAFETY: Valid 7-param PTX launch.
            unsafe {
                self.rt.launch_kernel(
                    self.fn_ibp_down,
                    [sw_u.div_ceil(16), sh_u.div_ceil(16), 1],
                    [16, 16, 1],
                    0,
                    &mut params_d,
                )?;
            }
            let (mut p_out, mut lam_f, mut mc_f) = (final_ptr, p.ibp_lambda, p.micro_contrast);
            let mut params_u: [*mut c_void; 9] = [
                &mut p_hi as *mut _ as *mut c_void,
                &mut p_err as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut sw_u as *mut _ as *mut c_void,
                &mut sh_u as *mut _ as *mut c_void,
                &mut dw_u as *mut _ as *mut c_void,
                &mut dh_u as *mut _ as *mut c_void,
                &mut lam_f as *mut _ as *mut c_void,
                &mut mc_f as *mut _ as *mut c_void,
            ];
            // SAFETY: Valid 9-param PTX launch; final_ptr != cur_ptr (ping-ponged).
            unsafe {
                self.rt.launch_kernel(
                    self.fn_ibp_up,
                    [dw_u.div_ceil(16), dh_u.div_ceil(16), 1],
                    [16, 16, 1],
                    0,
                    &mut params_u,
                )?;
            }
            cur_ptr = final_ptr;
        }
        Ok(cur_ptr)
    }

    /// Video path: uploads NV12, runs Stages 1+3+CfL purely on GPU, and writes `R10G10B10A2`
    /// directly into `d_dst_r10` (typically `VsrR10ToP010Cuda::next_write_r10_ptr()`).
    pub fn upscale_nv12_to_r10_dev(
        &self,
        nv12: &[u8],
        d_dst_r10: u64,
        p: &AnalyticUltra2Params,
    ) -> Result<(), String> {
        if self.d_uv_u8 == 0 {
            return Err("AnalyticUltra2Cuda initialized in image mode, not video mode".to_string());
        }
        let y_sz = self.sw * self.sh;
        let uv_sz = (self.sw / 2) * (self.sh / 2) * 2;
        if nv12.len() < y_sz + uv_sz {
            return Err("NV12 input buffer too small".to_string());
        }
        self.rt.htod_slice(self.d_in_u8, &nv12[..y_sz])?;
        self.rt.htod_slice(self.d_uv_u8, &nv12[y_sz..y_sz + uv_sz])?;

        let (mut p_yu8, mut p_tmp) = (self.d_in_u8, self.d_tmp_f32);
        let (mut sw_u, mut sh_u, mut db_f) = (self.sw as u32, self.sh as u32, p.deblock_str);
        let mut params_db: [*mut c_void; 5] = [
            &mut p_yu8 as *mut _ as *mut c_void,
            &mut p_tmp as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut db_f as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 5-param PTX launch matching allocated sizes.
        unsafe {
            self.rt.launch_kernel(
                self.fn_deblock_y,
                [sw_u.div_ceil(16), sh_u.div_ceil(16), 1],
                [16, 16, 1],
                0,
                &mut params_db,
            )?;
        }

        let d_y_final = self.run_luma_pyramid(p, true)?;
        let (mut p_yf, mut p_ys, mut p_uv, mut p_r10) = (d_y_final, self.d_y_src, self.d_uv_u8, d_dst_r10);
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let mut cfl_f = p.cfl_str;
        let mut film_u = u32::from(p.film_enabled);
        let (mut fk, mut gr, mut vg, mut hl) = (p.film_contrast, p.grain_amp, p.vig_str, p.hal_str);
        let (mut wu, mut wv, mut fi) = (p.warm_u, p.warm_v, p.frame_idx);
        let mut params_cfl: [*mut c_void; 17] = [
            &mut p_yf as *mut _ as *mut c_void,
            &mut p_ys as *mut _ as *mut c_void,
            &mut p_uv as *mut _ as *mut c_void,
            &mut p_r10 as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut cfl_f as *mut _ as *mut c_void,
            &mut film_u as *mut _ as *mut c_void,
            &mut fk as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut vg as *mut _ as *mut c_void,
            &mut hl as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void,
            &mut wv as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 17-param PTX launch; d_dst_r10 must hold >= dw*dh*4 bytes.
        unsafe {
            self.rt.launch_kernel(
                self.fn_cfl_nv12_r10,
                [dw_u.div_ceil(16), dh_u.div_ceil(16), 1],
                [16, 16, 1],
                0,
                &mut params_cfl,
            )?;
        }
        self.rt.sync()
    }

    /// Stage 2: Race-free in-place sub-pixel MFSR refinement of `d_r10_cur` using Ada OFA flow.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_mfsr_r10_in_place(
        &self,
        d_r10_prev: u64,
        d_r10_cur: u64,
        d_flow_fwd: u64,
        d_cost_fwd: u64,
        d_flow_bwd: u64,
        d_cost_bwd: u64,
        grid_w: u32,
        grid_h: u32,
        flow_stride: u32,
        cost_stride: u32,
        mfsr_str: f32,
    ) -> Result<(), String> {
        if self.d_r10_scratch == 0 || d_r10_prev == 0 || d_r10_cur == 0 || mfsr_str <= 0.001 {
            return Ok(());
        }
        let (mut p_prev, mut p_cur, mut p_out) = (d_r10_prev, d_r10_cur, self.d_r10_scratch);
        let (mut p_ff, mut p_cf, mut p_fb, mut p_cb) = (d_flow_fwd, d_cost_fwd, d_flow_bwd, d_cost_bwd);
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let (mut gw_u, mut gh_u, mut fs_u, mut cs_u) = (grid_w, grid_h, flow_stride, cost_stride);
        let mut ms_f = mfsr_str;
        let mut params_mf: [*mut c_void; 14] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_ff as *mut _ as *mut c_void,
            &mut p_cf as *mut _ as *mut c_void,
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut gw_u as *mut _ as *mut c_void,
            &mut gh_u as *mut _ as *mut c_void,
            &mut fs_u as *mut _ as *mut c_void,
            &mut cs_u as *mut _ as *mut c_void,
            &mut ms_f as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 14-param PTX launch writing into dedicated scratch buffer.
        unsafe {
            self.rt.launch_kernel(
                self.fn_mfsr_refine,
                [dw_u.div_ceil(16), dh_u.div_ceil(16), 1],
                [16, 16, 1],
                0,
                &mut params_mf,
            )?;
        }
        let mut cnt = (self.dw * self.dh) as u32;
        let (mut c_src, mut c_dst) = (self.d_r10_scratch, d_r10_cur);
        let mut params_cp: [*mut c_void; 3] = [
            &mut c_src as *mut _ as *mut c_void,
            &mut c_dst as *mut _ as *mut c_void,
            &mut cnt as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 3-param PTX copy from scratch back into `d_r10_cur`.
        unsafe {
            self.rt.launch_kernel(
                self.fn_copy_u32,
                [cnt.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &mut params_cp,
            )?;
        }
        self.rt.sync()
    }

    /// Image path: uploads RGB24, performs H+V JPEG deblock + dering + 2x cascaded anisotropic EWA +
    /// steerable `W1.58A8` + 1-step IBP + micro-contrast + 4:4:4 CfL -> `RGB16` LE.
    pub fn upscale_rgb24_to_rgb16(
        &self,
        rgb24: &[u8],
        p: &AnalyticUltra2Params,
        out_rgb16: &mut [u16],
    ) -> Result<(), String> {
        if self.d_rgb16_out == 0 {
            return Err("AnalyticUltra2Cuda initialized in video mode, not image mode".to_string());
        }
        let need_in = self.sw * self.sh * 3;
        let px_out = self.dw * self.dh;
        if rgb24.len() < need_in || out_rgb16.len() < px_out * 3 {
            return Err("Image buffer too small for AnalyticUltra2Cuda".to_string());
        }
        self.rt.htod_slice(self.d_in_u8, &rgb24[..need_in])?;

        let (mut p_rgb, mut p_yf32, mut p_cb, mut p_cr) = (self.d_in_u8, self.d_tmp_f32, self.d_cb_src, self.d_cr_src);
        let (mut sw_u, mut sh_u, mut db_f) = (self.sw as u32, self.sh as u32, p.deblock_str);
        let mut params_rdb: [*mut c_void; 7] = [
            &mut p_rgb as *mut _ as *mut c_void,
            &mut p_yf32 as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_cr as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut db_f as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 7-param PTX launch matching allocated sizes.
        unsafe {
            self.rt.launch_kernel(
                self.fn_rgb24_deblock,
                [sw_u.div_ceil(16), sh_u.div_ceil(16), 1],
                [16, 16, 1],
                0,
                &mut params_rdb,
            )?;
        }

        let d_y_final = self.run_luma_pyramid(p, false)?;
        let (mut p_yf, mut p_ys, mut p_out) = (d_y_final, self.d_y_src, self.d_rgb16_out);
        let (mut dw_u, mut dh_u, mut cfl_f) = (self.dw as u32, self.dh as u32, p.cfl_str);
        let mut params_icfl: [*mut c_void; 10] = [
            &mut p_yf as *mut _ as *mut c_void,
            &mut p_ys as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_cr as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut cfl_f as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid 10-param PTX launch.
        unsafe {
            self.rt.launch_kernel(
                self.fn_cfl_444_rgb16,
                [dw_u.div_ceil(16), dh_u.div_ceil(16), 1],
                [16, 16, 1],
                0,
                &mut params_icfl,
            )?;
        }
        self.rt.sync()?;
        // SAFETY: `out_rgb16` has >= px_out * 3 u16 elements (px_out * 6 contiguous bytes).
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_rgb16.as_mut_ptr() as *mut u8, px_out * 6) };
        self.rt.dtoh_slice(out_bytes, self.d_rgb16_out)
    }
}

impl Drop for AnalyticUltra2Cuda {
    fn drop(&mut self) {
        for p in [
            self.d_in_u8,
            self.d_tmp_f32,
            self.d_y_src,
            self.d_y_a,
            self.d_y_b,
            self.d_y_err,
            self.d_uv_u8,
            self.d_cb_src,
            self.d_cr_src,
            self.d_r10_scratch,
            self.d_rgb16_out,
        ] {
            if p != 0 {
                self.rt.free(p);
            }
        }
        self.rt.unload_module(self.module);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_pic_clarity::GpuArtifactAuditor;
    use crate::hyper_pic_clarity_vsr::{VsrR10ToP010Cuda, VsrV2RenderParams};
    use std::time::Instant;

    fn unpack_r10(w: u32) -> [u32; 3] {
        [w & 1023, (w >> 10) & 1023, (w >> 20) & 1023]
    }

    fn make_nv12_stripes(w: usize, h: usize) -> Vec<u8> {
        let y_sz = w * h;
        let cw = w / 2;
        let ch = h / 2;
        let mut nv12 = vec![128u8; y_sz + cw * ch * 2];
        // 4 vertical stripes: pure black, saturated red, diffuse white, mid gray
        let ys: [u8; 4] = [16, 63, 235, 126];
        let us: [u8; 4] = [128, 102, 128, 128];
        let vs: [u8; 4] = [128, 240, 128, 128];
        for y in 0..h {
            for x in 0..w {
                nv12[y * w + x] = ys[(x * 4) / w];
            }
        }
        for cy in 0..ch {
            for cx in 0..cw {
                let s = (cx * 4) / cw;
                let o = y_sz + (cy * cw + cx) * 2;
                nv12[o] = us[s];
                nv12[o + 1] = vs[s];
            }
        }
        nv12
    }

    #[test]
    fn analytic_ultra2_ptx_compiles_and_preserves_flat_colors() {
        let (sw, sh, dw, dh) = (64usize, 32usize, 128usize, 64usize);
        let Some(au_v) = AnalyticUltra2Cuda::try_init_video(sw, sh, dw, dh) else {
            return;
        };
        let nv12 = make_nv12_stripes(sw, sh);
        let rt = CudaMiniRuntime::new().expect("cuda");
        let d_r10 = rt.alloc_u64(dw * dh * 4).expect("alloc r10");
        let p = AnalyticUltra2Params::default();
        au_v.upscale_nv12_to_r10_dev(&nv12, d_r10, &p).expect("nv12->r10");
        let mut bytes = vec![0u8; dw * dh * 4];
        rt.dtoh_slice(&mut bytes, d_r10).expect("dtoh");
        rt.free(d_r10);
        let px = |x: usize, y: usize| -> [u32; 3] {
            let o = (y * dw + x) * 4;
            unpack_r10(u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]))
        };
        assert_eq!(px(16, 32), [0, 0, 0], "NV12 pure black must remain exact 0");
        let red = px(48, 32);
        assert!(red[0] > 900 && red[1] < 60 && red[2] < 60, "NV12 saturated red bad: {:?}", red);
        let wht = px(80, 32);
        assert!(wht[0] >= 1020 && wht[1] >= 1020 && wht[2] >= 1020, "NV12 white bad: {:?}", wht);
        let gry = px(112, 32);
        assert!((gry[0] as i32 - 514).abs() <= 12 && (gry[0] as i32 - gry[2] as i32).abs() <= 4, "NV12 gray bad: {:?}", gry);

        // Image path RGB24 -> RGB16
        let au_i = AnalyticUltra2Cuda::try_init_image(sw, sh, dw, dh).expect("image init");
        let cols: [[u8; 3]; 4] = [[0, 0, 0], [235, 20, 20], [255, 255, 255], [128, 128, 128]];
        let mut rgb = vec![0u8; sw * sh * 3];
        for y in 0..sh {
            for x in 0..sw {
                let c = cols[(x * 4) / sw];
                let o = (y * sw + x) * 3;
                rgb[o..o + 3].copy_from_slice(&c);
            }
        }
        let mut out16 = vec![0u16; dw * dh * 3];
        au_i.upscale_rgb24_to_rgb16(&rgb, &p, &mut out16).expect("rgb24->rgb16");
        let ipx = |x: usize, y: usize| -> [u16; 3] {
            let o = (y * dw + x) * 3;
            [out16[o], out16[o + 1], out16[o + 2]]
        };
        assert_eq!(ipx(16, 32), [0, 0, 0], "RGB16 pure black must remain exact 0");
        assert!(ipx(48, 32)[0] > 58000 && ipx(48, 32)[1] < 8000, "RGB16 red bad: {:?}", ipx(48, 32));
        assert!(ipx(80, 32)[0] >= 65500, "RGB16 white bad: {:?}", ipx(80, 32));
    }

    #[test]
    fn analytic_ultra2_anisotropic_22deg_edge_and_deblock_zero_halo() {
        let (sw, sh, dw, dh) = (64usize, 64usize, 256usize, 256usize);
        let Some(au) = AnalyticUltra2Cuda::try_init_video(sw, sh, dw, dh) else {
            return;
        };
        assert_eq!(au.octave_count(), 2, "64->256 should use 2 cascaded 2x octaves");
        let mut nv12 = vec![128u8; sw * sh * 3 / 2];
        // 8x8 macroblock seams on top half + crisp 22.5-degree slanted step edge on bottom half
        let angle = 22.5f32.to_radians();
        let (nx, ny) = (-angle.sin(), angle.cos());
        for y in 0..sh {
            for x in 0..sw {
                let v = if y < 24 {
                    let bx = (x / 8) as u8;
                    let by = (y / 8) as u8;
                    90 + ((bx ^ by) & 1) * 14
                } else {
                    let d = (x as f32 - 32.0) * nx + (y as f32 - 44.0) * ny;
                    if d >= 0.0 { 220 } else { 36 }
                };
                nv12[y * sw + x] = v;
            }
        }
        let rt = CudaMiniRuntime::new().expect("cuda");
        let d_r10 = rt.alloc_u64(dw * dh * 4).expect("alloc");
        let p = AnalyticUltra2Params { deblock_str: 0.85, ..Default::default() };
        au.upscale_nv12_to_r10_dev(&nv12, d_r10, &p).expect("upscale");
        let mut bytes = vec![0u8; dw * dh * 4];
        rt.dtoh_slice(&mut bytes, d_r10).expect("dtoh");
        rt.free(d_r10);

        let y_out = |x: usize, y: usize| -> f32 {
            let o = (y * dw + x) * 4;
            let [r, g, b] = unpack_r10(u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]));
            (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 1023.0
        };
        // Check 8x8 seam drop in top half (source seam at x=7,15,23 -> dst seam around x=31,63,95)
        let mut seam_before = 0.0f32;
        let mut seam_after = 0.0f32;
        let mut cnt = 0.0f32;
        for y in 4..20usize {
            for sx in [7usize, 15, 23] {
                seam_before += (nv12[y * sw + sx + 1] as f32 - nv12[y * sw + sx] as f32).abs() / 219.0;
                let dy = y * 4 + 1;
                // Measure right across the deblocked 8x8 seam between source pixel sx and sx+1
                let dx_l = sx * 4 + 2;
                let dx_r = (sx + 1) * 4 + 1;
                seam_after += (y_out(dx_r, dy) - y_out(dx_l, dy)).abs();
                cnt += 1.0;
            }
        }
        assert!(seam_after < seam_before * 0.65, "8x8 seam must drop >=35%: before={} after={}", seam_before / cnt, seam_after / cnt);

        // Zero-halo check across the 22.5-deg edge (values must stay strictly within normalized [36..220])
        let lo_bound = (36.0 - 16.0) / 219.0 - 0.01;
        let hi_bound = (220.0 - 16.0) / 219.0 + 0.01;
        let mut max_grad = 0.0f32;
        for y in 120..236usize {
            for x in 20..236usize {
                let v = y_out(x, y);
                assert!(v >= lo_bound && v <= hi_bound, "halo overshoot v={} at ({},{}) bounds=[{},{}]", v, x, y, lo_bound, hi_bound);
                let g = (y_out(x + 1, y) - v).abs() + (y_out(x, y + 1) - v).abs();
                if g > max_grad { max_grad = g; }
            }
        }
        assert!(max_grad > 0.22, "22.5-deg edge should stay crisp at 4x: max_grad={}", max_grad);
    }

    #[test]
    fn analytic_ultra2_cfl_sharpens_420_chroma_edge() {
        let (sw, sh, dw, dh) = (64usize, 64usize, 256usize, 256usize);
        let Some(au) = AnalyticUltra2Cuda::try_init_video(sw, sh, dw, dh) else {
            return;
        };
        let y_sz = sw * sh;
        let cw = sw / 2;
        let ch = sh / 2;
        let mut nv12 = vec![128u8; y_sz + cw * ch * 2];
        for y in 0..sh {
            for x in 0..sw {
                nv12[y * sw + x] = if x < sw / 2 { 235 } else { 75 };
            }
        }
        for cy in 0..ch {
            for cx in 0..cw {
                let o = y_sz + (cy * cw + cx) * 2;
                if cx < cw / 2 {
                    nv12[o] = 128;
                    nv12[o + 1] = 128;
                } else {
                    nv12[o] = 102;
                    nv12[o + 1] = 240;
                }
            }
        }
        let rt = CudaMiniRuntime::new().expect("cuda");
        let d_r10 = rt.alloc_u64(dw * dh * 4).expect("alloc");
        let measure_cr_grad = |cfl_str: f32| -> (f32, f32, f32) {
            let p = AnalyticUltra2Params { deblock_str: 0.0, dering_str: 0.0, cfl_str, ..Default::default() };
            au.upscale_nv12_to_r10_dev(&nv12, d_r10, &p).expect("run");
            let mut b = vec![0u8; dw * dh * 4];
            rt.dtoh_slice(&mut b, d_r10).expect("dtoh");
            let mut max_dg = 0.0f32;
            let (mut min_rg, mut max_rg) = (1.0f32, -1.0f32);
            for x in 100..156usize {
                let o0 = (128 * dw + x) * 4;
                let o1 = (128 * dw + x + 1) * 4;
                let p0 = unpack_r10(u32::from_le_bytes([b[o0], b[o0 + 1], b[o0 + 2], b[o0 + 3]]));
                let p1 = unpack_r10(u32::from_le_bytes([b[o1], b[o1 + 1], b[o1 + 2], b[o1 + 3]]));
                let c0 = (p0[0] as f32 - p0[1] as f32) / 1023.0;
                let c1 = (p1[0] as f32 - p1[1] as f32) / 1023.0;
                max_dg = max_dg.max((c1 - c0).abs());
                min_rg = min_rg.min(c0);
                max_rg = max_rg.max(c0);
            }
            (max_dg, min_rg, max_rg)
        };
        let (g_off, _lo_off, _hi_off) = measure_cr_grad(0.0);
        let (g_on, lo_on, hi_on) = measure_cr_grad(0.75);
        rt.free(d_r10);
        assert!(g_on > g_off * 1.10, "CfL must sharpen chroma transition: off={:.4} on={:.4}", g_off, g_on);
        assert!(lo_on >= -0.05 && hi_on <= 1.05, "CfL chroma overshot bounds: [{:.3}, {:.3}]", lo_on, hi_on);
    }

    #[test]
    fn analytic_ultra2_ibp_improves_lr_fidelity() {
        let (sw, sh, dw, dh) = (64usize, 64usize, 256usize, 256usize);
        let Some(au) = AnalyticUltra2Cuda::try_init_video(sw, sh, dw, dh) else {
            return;
        };
        let mut nv12 = vec![128u8; sw * sh * 3 / 2];
        for y in 0..sh {
            for x in 0..sw {
                let s = (((x as f32 * 0.65).sin() * (y as f32 * 0.55).cos()) * 80.0 + 128.0).clamp(16.0, 235.0);
                nv12[y * sw + x] = s.round() as u8;
            }
        }
        let rt = CudaMiniRuntime::new().expect("cuda");
        let d_r10 = rt.alloc_u64(dw * dh * 4).expect("alloc");
        let lr_mae = |ibp_lambda: f32| -> f64 {
            let p = AnalyticUltra2Params {
                deblock_str: 0.0, dering_str: 0.0, w158_gain: 0.22, deband_str: 0.0,
                ibp_lambda, micro_contrast: 0.0, cfl_str: 0.0, ..Default::default()
            };
            au.upscale_nv12_to_r10_dev(&nv12, d_r10, &p).expect("run");
            let mut b = vec![0u8; dw * dh * 4];
            rt.dtoh_slice(&mut b, d_r10).expect("dtoh");
            let mut err = 0.0f64;
            for sy in 2..(sh - 2) {
                for sx in 2..(sw - 2) {
                    let mut sum = 0.0f64;
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let o = ((sy * 4 + dy) * dw + (sx * 4 + dx)) * 4;
                            let [r, g, bl] = unpack_r10(u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]));
                            sum += (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * bl as f64) / 1023.0;
                        }
                    }
                    let y_src = (nv12[sy * sw + sx] as f64 - 16.0) / 219.0;
                    err += (sum / 16.0 - y_src).abs();
                }
            }
            err / ((sw - 4) * (sh - 4)) as f64
        };
        let e0 = lr_mae(0.0);
        let e1 = lr_mae(0.45);
        rt.free(d_r10);
        assert!(e1 <= e0, "IBP must improve or match LR fidelity: lam0={:.5} lam0.45={:.5}", e0, e1);
    }

    #[test]
    fn analytic_ultra2_mfsr_refines_aligned_and_rejects_ghosts() {
        let (dw, dh) = (64usize, 64usize);
        let Some(au) = AnalyticUltra2Cuda::try_init_video(32, 32, dw, dh) else {
            return;
        };
        let rt = CudaMiniRuntime::new().expect("cuda");
        let pack = |r: u32, g: u32, b: u32| -> u32 {
            (r.min(1023)) | (g.min(1023) << 10) | (b.min(1023) << 20) | 0xC000_0000
        };
        // Prev = 600 uniform, Cur = 520 uniform (consistent delta = 80 / 1023 = 0.078)
        let mut prev_b = vec![0u8; dw * dh * 4];
        let mut cur_b = vec![0u8; dw * dh * 4];
        for i in 0..(dw * dh) {
            prev_b[i * 4..i * 4 + 4].copy_from_slice(&pack(560, 560, 560).to_le_bytes());
            cur_b[i * 4..i * 4 + 4].copy_from_slice(&pack(520, 520, 520).to_le_bytes());
        }
        // Plant an extreme bright ghost patch in prev (value 1023) -> must be strictly clamped by cur 3x3!
        for y in 20..44 {
            for x in 20..44 {
                let o = (y * dw + x) * 4;
                prev_b[o..o + 4].copy_from_slice(&pack(1023, 1023, 1023).to_le_bytes());
            }
        }
        let (gw, gh) = (16usize, 16usize);
        let flow = vec![0u8; gw * gh * 4];
        let cost = vec![2u8; gw * gh];
        let d_prev = rt.alloc_u64(prev_b.len()).expect("alloc");
        let d_cur = rt.alloc_u64(cur_b.len()).expect("alloc");
        let d_ff = rt.alloc_u64(flow.len()).expect("alloc");
        let d_cf = rt.alloc_u64(cost.len()).expect("alloc");
        let d_fb = rt.alloc_u64(flow.len()).expect("alloc");
        let d_cb = rt.alloc_u64(cost.len()).expect("alloc");
        rt.htod_slice(d_prev, &prev_b).expect("htod");
        rt.htod_slice(d_cur, &cur_b).expect("htod");
        rt.htod_slice(d_ff, &flow).expect("htod");
        rt.htod_slice(d_cf, &cost).expect("htod");
        rt.htod_slice(d_fb, &flow).expect("htod");
        rt.htod_slice(d_cb, &cost).expect("htod");

        au.refine_mfsr_r10_in_place(d_prev, d_cur, d_ff, d_cf, d_fb, d_cb, gw as u32, gh as u32, (gw * 4) as u32, gw as u32, 0.35).expect("mfsr");
        let mut out = vec![0u8; cur_b.len()];
        rt.dtoh_slice(&mut out, d_cur).expect("dtoh");
        for p in [d_prev, d_cur, d_ff, d_cf, d_fb, d_cb] { rt.free(p); }

        let sample = |x: usize, y: usize| -> u32 {
            let o = (y * dw + x) * 4;
            u32::from_le_bytes([out[o], out[o + 1], out[o + 2], out[o + 3]]) & 1023
        };
        let aligned = sample(5, 5);
        let ghost = sample(32, 32);
        assert!(aligned > 525 && aligned <= 560, "aligned pixel should blend toward prev(560): {}", aligned);
        assert_eq!(ghost, 520, "ghost pixel (1023 vs cur 3x3=520) must be rejected cleanly");
    }

    #[test]
    fn analytic_ultra2_4k_live_benchmark_and_audit() {
        let Some(au_480) = AnalyticUltra2Cuda::try_init_video(854, 480, 3840, 2160) else {
            return;
        };
        let au_1080 = AnalyticUltra2Cuda::try_init_video(1920, 1080, 3840, 2160).expect("1080->4k");
        let mut conv = VsrR10ToP010Cuda::try_init(3840, 2160).expect("vsr conv 4k");
        let aud = GpuArtifactAuditor::try_init(3840, 2160).expect("auditor 4k");

        let mk_tex = |w: usize, h: usize| -> Vec<u8> {
            let mut b = vec![128u8; w * h * 3 / 2];
            for y in 0..h {
                for x in 0..w {
                    let v = 64.0 + 70.0 * ((x as f32 * 0.08).sin()) * ((y as f32 * 0.08).cos()) + ((x + y) as f32 / (w + h) as f32) * 50.0;
                    b[y * w + x] = v.round().clamp(16.0, 235.0) as u8;
                }
            }
            b
        };
        let f480 = mk_tex(854, 480);
        let f1080 = mk_tex(1920, 1080);
        let p = AnalyticUltra2Params::default();

        // Warmup
        au_480.upscale_nv12_to_r10_dev(&f480, conv.next_write_r10_ptr(), &p).expect("warmup 480");
        let _ = conv.commit_written_r10_v2().expect("commit");
        let t0 = Instant::now();
        for _ in 0..5 {
            au_480.upscale_nv12_to_r10_dev(&f480, conv.next_write_r10_ptr(), &p).expect("bench 480");
        }
        let ms_480 = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

        au_1080.upscale_nv12_to_r10_dev(&f1080, conv.next_write_r10_ptr(), &p).expect("warmup 1080");
        let t1 = Instant::now();
        for _ in 0..5 {
            au_1080.upscale_nv12_to_r10_dev(&f1080, conv.next_write_r10_ptr(), &p).expect("bench 1080");
        }
        let ms_1080 = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let _ = conv.commit_written_r10_v2().expect("commit 4k");
        let vp = VsrV2RenderParams {
            d_flow_fwd: 0, d_cost_fwd: 0, d_flow_bwd: 0, d_cost_bwd: 0, d_flow_prev: 0,
            grid_w: 0, grid_h: 0, flow_stride: 0, cost_stride: 0,
            alpha: 1.0, tsr_str: 0.0, tsr_gamma: 1.15, tsr_s3_knee: 0.86, tsr_cas: 0.16, peak_nits: 1000.0,
            knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0018,
            hdr_en: true, gain_rgb: [1.0; 3], contrast_rgb: [1.0; 3], mean_rgb: [0.5; 3], frame_idx: 0,
        };
        let d_p010 = conv.render_v2_to_device_p010(&vp).expect("p010 4k");
        let m = aud.audit_y10_dev_ptr(d_p010, 3840, 2160).expect("audit 4k");
        println!(
            "AU2_4K_BENCH|480p->4K(3oct)={:.2}ms({:.1}fps)|1080p->4K(1oct)={:.2}ms({:.1}fps)|seam={:.3}|isl={:.3}%|ill={:.3}%",
            ms_480, 1000.0 / ms_480, ms_1080, 1000.0 / ms_1080,
            m.seam_odd_ratio, m.block_island_pct, m.illegal_px_pct
        );
        assert!(m.seam_odd_ratio <= 1.18, "4K seam regression: {}", m.seam_odd_ratio);
        assert!(m.block_island_pct <= 0.015, "4K floating blocks: {}%", m.block_island_pct);
        assert!(m.illegal_px_pct <= 0.05, "4K illegal code px: {}%", m.illegal_px_pct);
    }
}

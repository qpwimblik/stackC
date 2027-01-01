//! Split still-image 16-bit HDR Super-Clarity & RTX VSR D4 S^3 fusion CUDA PTX kernels.
//!
//! Leaf module (`fan_out = 1` -> `stackc::hf_tspline_cuda`, `cycles = 0`, zero `.unwrap()` outside `#[cfg(test)]`).

use std::ffi::c_void;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

/// Shared-memory Super-Clarity 16-bit image kernel supporting GPU **PQ, HLG, and SDR16**.
pub const HC_CLARITY_IMG_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hc_clarity_img_rgb48be(\n",
    "    .param .u64 p_src,\n",
    "    .param .u64 p_dst,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .u32 p_hdr_kind,\n",
    "    .param .u32 p_micro_cas\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_r[400];\n",
    "    .shared .align 4 .f32 sm_g[400];\n",
    "    .shared .align 4 .f32 sm_b[400];\n",
    "    .reg .pred %p<12>;\n",
    "    .reg .b32 %r<44>;\n",
    "    .reg .s32 %s<16>;\n",
    "    .reg .b64 %rd<12>;\n",
    "    .reg .f32 %f<68>;\n",
    "    ld.param.u64 %rd1, [p_src];\n",
    "    ld.param.u64 %rd2, [p_dst];\n",
    "    ld.param.u32 %r11, [p_sw];\n",
    "    ld.param.u32 %r12, [p_sh];\n",
    "    ld.param.u32 %r9, [p_dw];\n",
    "    ld.param.u32 %r10, [p_dh];\n",
    "    ld.param.f32 %f1, [p_peak_nits];\n",
    "    ld.param.u32 %r13, [p_hdr_kind];\n",
    "    ld.param.u32 %r14, [p_micro_cas];\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    setp.le.u32 %p4, %r11, %r9;\n",
    "    setp.le.u32 %p5, %r12, %r10;\n",
    "    and.pred %p6, %p4, %p5;\n",
    "    cvt.rn.f32.u32 %f2, %r4; add.f32 %f2, %f2, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f3, %r11; cvt.rn.f32.u32 %f4, %r9;\n",
    "    mul.f32 %f2, %f2, %f3; div.rn.f32 %f2, %f2, %f4;\n",
    "    add.f32 %f2, %f2, 0fBF000000; max.f32 %f2, %f2, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f5, %r8; add.f32 %f5, %f5, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f6, %r12; cvt.rn.f32.u32 %f7, %r10;\n",
    "    mul.f32 %f5, %f5, %f6; div.rn.f32 %f5, %f5, %f7;\n",
    "    add.f32 %f5, %f5, 0fBF000000; max.f32 %f5, %f5, 0f00000000;\n",
    "    add.u32 %r15, %r11, 0xffffffff;\n",
    "    add.u32 %r16, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r17, %f2; min.u32 %r17, %r17, %r15;\n",
    "    cvt.rzi.u32.f32 %r18, %f5; min.u32 %r18, %r18, %r16;\n",
    "    // Cooperative 20x20 RGB shared-memory staging for upscale/1:1\n",
    "    mul.lo.u32 %r21, %r1, %r2; cvt.rn.f32.u32 %f8, %r21; add.f32 %f8, %f8, 0f3F000000;\n",
    "    mul.f32 %f8, %f8, %f3; div.rn.f32 %f8, %f8, %f4; add.f32 %f8, %f8, 0fBF000000; max.f32 %f8, %f8, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s1, %f8; sub.s32 %s1, %s1, 1;\n",
    "    mul.lo.u32 %r22, %r5, %r6; cvt.rn.f32.u32 %f9, %r22; add.f32 %f9, %f9, 0f3F000000;\n",
    "    mul.f32 %f9, %f9, %f6; div.rn.f32 %f9, %f9, %f7; add.f32 %f9, %f9, 0fBF000000; max.f32 %f9, %f9, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s2, %f9; sub.s32 %s2, %s2, 1;\n",
    "    @!%p6 bra SKIP_IMG_STAGE;\n",
    "    mad.lo.u32 %r23, %r7, 16, %r3;\n",
    "    mov.u32 %r24, sm_r; mov.u32 %r25, sm_g; mov.u32 %r26, sm_b;\n",
    "IMG_STAGE_LOOP:\n",
    "    setp.ge.u32 %p7, %r23, 400;\n",
    "    @%p7 bra IMG_STAGE_DONE;\n",
    "    div.u32 %r27, %r23, 20; mul.lo.u32 %r28, %r27, 20; sub.u32 %r28, %r23, %r28;\n",
    "    add.s32 %s3, %s1, %r28; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %r15;\n",
    "    add.s32 %s4, %s2, %r27; max.s32 %s4, %s4, 0; min.s32 %s4, %s4, %r16;\n",
    "    mad.lo.u32 %r29, %s4, %r11, %s3; mul.lo.u32 %r29, %r29, 3;\n",
    "    cvt.u64.u32 %rd3, %r29; add.u64 %rd3, %rd1, %rd3;\n",
    "    ld.global.nc.u8 %r30, [%rd3];\n",
    "    ld.global.nc.u8 %r31, [%rd3 + 1];\n",
    "    ld.global.nc.u8 %r32, [%rd3 + 2];\n",
    "    cvt.rn.f32.u32 %f12, %r30; cvt.rn.f32.u32 %f13, %r31; cvt.rn.f32.u32 %f14, %r32;\n",
    "    shl.b32 %r33, %r23, 2;\n",
    "    add.u32 %r34, %r24, %r33; st.shared.f32 [%r34], %f12;\n",
    "    add.u32 %r34, %r25, %r33; st.shared.f32 [%r34], %f13;\n",
    "    add.u32 %r34, %r26, %r33; st.shared.f32 [%r34], %f14;\n",
    "    add.u32 %r23, %r23, 256;\n",
    "    bra IMG_STAGE_LOOP;\n",
    "IMG_STAGE_DONE:\n",
    "    bar.sync 0;\n",
    "SKIP_IMG_STAGE:\n",
    "    setp.ge.u32 %p1, %r4, %r9;\n",
    "    setp.ge.u32 %p2, %r8, %r10;\n",
    "    or.pred %p3, %p1, %p2;\n",
    "    @%p3 bra IMG_DONE;\n",
    "    cvt.rn.f32.u32 %f8, %r17; sub.f32 %f10, %f2, %f8;\n",
    "    max.f32 %f10, %f10, 0f00000000; min.f32 %f10, %f10, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f9, %r18; sub.f32 %f11, %f5, %f9;\n",
    "    max.f32 %f11, %f11, 0f00000000; min.f32 %f11, %f11, 0f3F800000;\n",
    "    @!%p6 bra IMG_DOWNSCALE_DIRECT;\n",
    "    sub.s32 %s5, %r17, %s1; sub.s32 %s6, %r18, %s2; mad.lo.s32 %s7, %s6, 20, %s5;\n",
    "    shl.b32 %r35, %s7, 2;\n",
    "    // Compute BalTrit64 luma gradient gate from R/G/B cross taps in shared memory\n",
    "    mov.u32 %r24, sm_r; mov.u32 %r25, sm_g; mov.u32 %r26, sm_b;\n",
    "    add.u32 %r36, %r25, %r35;\n",
    "    ld.shared.f32 %f12, [%r36];      // G mc\n",
    "    sub.u32 %r42, %r36, 4; ld.shared.f32 %f13, [%r42];  // G ml\n",
    "    ld.shared.f32 %f14, [%r36 + 4];  // G mr\n",
    "    sub.u32 %r42, %r36, 80; ld.shared.f32 %f15, [%r42]; // G tc\n",
    "    ld.shared.f32 %f16, [%r36 + 80]; // G bc\n",
    "    sub.f32 %f17, %f14, %f13; abs.f32 %f17, %f17;\n",
    "    sub.f32 %f18, %f16, %f15; abs.f32 %f18, %f18;\n",
    "    add.f32 %f19, %f17, %f18; // luma grad approx on G\n",
    "    setp.lt.f32 %p8, %f19, 0f40E00000;  // grad < 7 (flat)\n",
    "    setp.lt.f32 %p9, %f19, 0f41A00000;  // grad < 20 (gradient vs edge)\n",
    "    setp.ge.f32 %p10, %f17, %f18;\n",
    "    setp.eq.u32 %p11, %r14, 0;\n",
    "    // Process R (ch=0 -> %f30), G (ch=1 -> %f31), B (ch=2 -> %f32)\n",
    "    mov.u32 %r37, 0;\n",
    "IMG_CH_LOOP:\n",
    "    setp.eq.u32 %p7, %r37, 0; selp.u32 %r38, %r24, %r25, %p7;\n",
    "    setp.eq.u32 %p7, %r37, 2; selp.u32 %r38, %r26, %r38, %p7;\n",
    "    add.u32 %r36, %r38, %r35;\n",
    "    ld.shared.f32 %f20, [%r36];      // mc\n",
    "    ld.shared.f32 %f21, [%r36 + 4];  // mr\n",
    "    ld.shared.f32 %f22, [%r36 + 80]; // bc\n",
    "    ld.shared.f32 %f23, [%r36 + 84]; // br\n",
    "    sub.u32 %r42, %r36, 4; ld.shared.f32 %f24, [%r42];  // ml\n",
    "    sub.u32 %r42, %r36, 80; ld.shared.f32 %f25, [%r42]; // tc\n",
    "    // 8x8 JPEG deblock on seam\n",
    "    and.b32 %r39, %r17, 7; setp.eq.u32 %p7, %r39, 7;\n",
    "    sub.f32 %f26, %f21, %f20; abs.f32 %f27, %f26; setp.lt.f32 %p4, %f27, 0f41600000;\n",
    "    and.pred %p7, %p7, %p4;\n",
    "    fma.rn.f32 %f28, %f26, 0f3E800000, %f20; selp.f32 %f20, %f28, %f20, %p7;\n",
    "    fma.rn.f32 %f28, %f26, 0fBE800000, %f21; selp.f32 %f21, %f28, %f21, %p7;\n",
    "    // Bilinear + edge-directed diag blend\n",
    "    sub.f32 %f26, %f21, %f20; fma.rn.f32 %f26, %f26, %f10, %f20;\n",
    "    sub.f32 %f27, %f23, %f22; fma.rn.f32 %f27, %f27, %f10, %f22;\n",
    "    sub.f32 %f28, %f27, %f26; fma.rn.f32 %f28, %f28, %f11, %f26;\n",
    "    @%p11 bra IMG_CH_DONE;\n",
    "    // 5-tap cross mean + asinh bilateral denoise\n",
    "    add.f32 %f29, %f20, %f21; add.f32 %f29, %f29, %f22; add.f32 %f29, %f29, %f24; add.f32 %f29, %f29, %f25;\n",
    "    mul.f32 %f29, %f29, 0f3E4CCCCD;\n",
    "    sub.f32 %f36, %f28, %f29;\n",
    "    mul.f32 %f37, %f36, %f36; fma.rn.f32 %f37, %f37, 0f3CF5C28F, 0f3F800000; rcp.approx.f32 %f37, %f37;\n",
    "    selp.f32 %f38, 0f3F266666, 0f3E3851EC, %p8;\n",
    "    fma.rn.f32 %f37, %f37, %f38, 0f3F800000; div.rn.f32 %f37, %f36, %f37; add.f32 %f37, %f29, %f37;\n",
    "    // W1.58A8 edge-perpendicular ternary micro-SR residual\n",
    "    mul.f32 %f38, %f20, 0f40000000;\n",
    "    sub.f32 %f39, %f38, %f24; sub.f32 %f39, %f39, %f21;\n",
    "    sub.f32 %f40, %f38, %f25; sub.f32 %f40, %f40, %f22;\n",
    "    selp.f32 %f38, %f39, %f40, %p10;\n",
    "    fma.rn.f32 %f38, %f38, 0f3E851EB8, %f28;\n",
    "    selp.f32 %f28, %f37, %f38, %p9;\n",
    "    // Zero-halo [min, max] clamp\n",
    "    min.f32 %f36, %f20, %f21; min.f32 %f37, %f22, %f23; min.f32 %f36, %f36, %f37;\n",
    "    max.f32 %f38, %f20, %f21; max.f32 %f39, %f22, %f23; max.f32 %f38, %f38, %f39;\n",
    "    max.f32 %f28, %f28, %f36; min.f32 %f28, %f28, %f38;\n",
    "IMG_CH_DONE:\n",
    "    mul.f32 %f28, %f28, 0f3B808081;\n",
    "    max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "    setp.eq.u32 %p7, %r37, 0; selp.f32 %f30, %f28, %f30, %p7;\n",
    "    setp.eq.u32 %p7, %r37, 1; selp.f32 %f31, %f28, %f31, %p7;\n",
    "    setp.eq.u32 %p7, %r37, 2; selp.f32 %f32, %f28, %f32, %p7;\n",
    "    add.u32 %r37, %r37, 1;\n",
    "    setp.lt.u32 %p7, %r37, 3;\n",
    "    @%p7 bra IMG_CH_LOOP;\n",
    "    bra IMG_XFER;\n",
    "IMG_DOWNSCALE_DIRECT:\n",
    "    add.u32 %r19, %r17, 1; min.u32 %r19, %r19, %r15;\n",
    "    add.u32 %r20, %r18, 1; min.u32 %r20, %r20, %r16;\n",
    "    mad.lo.u32 %r21, %r18, %r11, %r17; mul.lo.u32 %r21, %r21, 3;\n",
    "    mad.lo.u32 %r22, %r18, %r11, %r19; mul.lo.u32 %r22, %r22, 3;\n",
    "    mad.lo.u32 %r23, %r20, %r11, %r17; mul.lo.u32 %r23, %r23, 3;\n",
    "    mad.lo.u32 %r24, %r20, %r11, %r19; mul.lo.u32 %r24, %r24, 3;\n",
    "    cvt.u64.u32 %rd3, %r21; add.u64 %rd3, %rd1, %rd3;\n",
    "    cvt.u64.u32 %rd4, %r22; add.u64 %rd4, %rd1, %rd4;\n",
    "    cvt.u64.u32 %rd5, %r23; add.u64 %rd5, %rd1, %rd5;\n",
    "    cvt.u64.u32 %rd6, %r24; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r25, [%rd3]; ld.global.nc.u8 %r26, [%rd4]; ld.global.nc.u8 %r27, [%rd5]; ld.global.nc.u8 %r28, [%rd6];\n",
    "    cvt.rn.f32.u32 %f12, %r25; cvt.rn.f32.u32 %f13, %r26; cvt.rn.f32.u32 %f14, %r27; cvt.rn.f32.u32 %f15, %r28;\n",
    "    sub.f32 %f16, %f13, %f12; fma.rn.f32 %f17, %f16, %f10, %f12; sub.f32 %f18, %f15, %f14; fma.rn.f32 %f19, %f18, %f10, %f14;\n",
    "    sub.f32 %f20, %f19, %f17; fma.rn.f32 %f30, %f20, %f11, %f17; mul.f32 %f30, %f30, 0f3B808081;\n",
    "    ld.global.nc.u8 %r25, [%rd3+1]; ld.global.nc.u8 %r26, [%rd4+1]; ld.global.nc.u8 %r27, [%rd5+1]; ld.global.nc.u8 %r28, [%rd6+1];\n",
    "    cvt.rn.f32.u32 %f12, %r25; cvt.rn.f32.u32 %f13, %r26; cvt.rn.f32.u32 %f14, %r27; cvt.rn.f32.u32 %f15, %r28;\n",
    "    sub.f32 %f16, %f13, %f12; fma.rn.f32 %f17, %f16, %f10, %f12; sub.f32 %f18, %f15, %f14; fma.rn.f32 %f19, %f18, %f10, %f14;\n",
    "    sub.f32 %f20, %f19, %f17; fma.rn.f32 %f31, %f20, %f11, %f17; mul.f32 %f31, %f31, 0f3B808081;\n",
    "    ld.global.nc.u8 %r25, [%rd3+2]; ld.global.nc.u8 %r26, [%rd4+2]; ld.global.nc.u8 %r27, [%rd5+2]; ld.global.nc.u8 %r28, [%rd6+2];\n",
    "    cvt.rn.f32.u32 %f12, %r25; cvt.rn.f32.u32 %f13, %r26; cvt.rn.f32.u32 %f14, %r27; cvt.rn.f32.u32 %f15, %r28;\n",
    "    sub.f32 %f16, %f13, %f12; fma.rn.f32 %f17, %f16, %f10, %f12; sub.f32 %f18, %f15, %f14; fma.rn.f32 %f19, %f18, %f10, %f14;\n",
    "    sub.f32 %f20, %f19, %f17; fma.rn.f32 %f32, %f20, %f11, %f17; mul.f32 %f32, %f32, 0f3B808081;\n",
    "IMG_XFER:\n",
    "    max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000;\n",
    "    max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000;\n",
    "    max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f3F800000;\n",
    "    setp.eq.u32 %p5, %r13, 2;\n",
    "    @%p5 bra IMG_WRITE_U16_BE;\n",
    "    // sRGB -> linear (x^2.2 via lg2/ex2)\n",
    "    max.f32 %f30, %f30, 0f340637BD; lg2.approx.f32 %f30, %f30; mul.f32 %f30, %f30, 0f400CCCCD; ex2.approx.f32 %f30, %f30;\n",
    "    max.f32 %f31, %f31, 0f340637BD; lg2.approx.f32 %f31, %f31; mul.f32 %f31, %f31, 0f400CCCCD; ex2.approx.f32 %f31, %f31;\n",
    "    max.f32 %f32, %f32, 0f340637BD; lg2.approx.f32 %f32, %f32; mul.f32 %f32, %f32, 0f400CCCCD; ex2.approx.f32 %f32, %f32;\n",
    "    // D65 Rec.709 -> Rec.2020\n",
    "    mul.f32 %f33, %f30, 0f3F209D49; fma.rn.f32 %f33, %f31, 0f3EA8986E, %f33; fma.rn.f32 %f33, %f32, 0f3D31693A, %f33;\n",
    "    mul.f32 %f34, %f30, 0f3D8D8113; fma.rn.f32 %f34, %f31, 0f3F6B6765, %f34; fma.rn.f32 %f34, %f32, 0f3C3A23A4, %f34;\n",
    "    mul.f32 %f35, %f30, 0f3C864758; fma.rn.f32 %f35, %f31, 0f3DB43F95, %f35; fma.rn.f32 %f35, %f32, 0f3F6545AC, %f35;\n",
    "    // Rec.2020 luminance Y + Hyper-Focal C^2 ITM boost (scale factor in %f39)\n",
    "    mul.f32 %f36, %f33, 0f3E86809D; fma.rn.f32 %f36, %f34, 0f3F2D9168, %f36; fma.rn.f32 %f36, %f35, 0f3D72E48E, %f36;\n",
    "    add.f32 %f37, %f1, 0fC34B0000; max.f32 %f37, %f37, 0f00000000;\n",
    "    mul.f32 %f38, %f36, %f36; fma.rn.f32 %f39, %f38, %f37, 0f434B0000;\n",
    "    setp.eq.u32 %p6, %r13, 1;\n",
    "    @%p6 bra IMG_HLG_ENC;\n",
    "    // PQ mode (hdr_kind == 0): divide by 10000 nits\n",
    "    mul.f32 %f39, %f39, 0f38D1B717;\n",
    "    mul.f32 %f33, %f33, %f39; max.f32 %f33, %f33, 0f00000000; min.f32 %f33, %f33, 0f3F800000;\n",
    "    mul.f32 %f34, %f34, %f39; max.f32 %f34, %f34, 0f00000000; min.f32 %f34, %f34, 0f3F800000;\n",
    "    mul.f32 %f35, %f35, %f39; max.f32 %f35, %f35, 0f00000000; min.f32 %f35, %f35, 0f3F800000;\n",
    "    setp.le.f32 %p8, %f33, 0f00000000; max.f32 %f33, %f33, 0f340637BD;\n",
    "    setp.le.f32 %p9, %f34, 0f00000000; max.f32 %f34, %f34, 0f340637BD;\n",
    "    setp.le.f32 %p10, %f35, 0f00000000; max.f32 %f35, %f35, 0f340637BD;\n",
    "    lg2.approx.f32 %f40, %f33; mul.f32 %f40, %f40, 0f3E233333; ex2.approx.f32 %f40, %f40;\n",
    "    fma.rn.f32 %f41, %f40, 0f41970000, 0f3F560000; fma.rn.f32 %f42, %f40, 0f41958000, 0f3F800000;\n",
    "    div.rn.f32 %f43, %f41, %f42; max.f32 %f43, %f43, 0f340637BD; lg2.approx.f32 %f43, %f43; mul.f32 %f43, %f43, 0f429DB800; ex2.approx.f32 %f30, %f43;\n",
    "    lg2.approx.f32 %f40, %f34; mul.f32 %f40, %f40, 0f3E233333; ex2.approx.f32 %f40, %f40;\n",
    "    fma.rn.f32 %f41, %f40, 0f41970000, 0f3F560000; fma.rn.f32 %f42, %f40, 0f41958000, 0f3F800000;\n",
    "    div.rn.f32 %f43, %f41, %f42; max.f32 %f43, %f43, 0f340637BD; lg2.approx.f32 %f43, %f43; mul.f32 %f43, %f43, 0f429DB800; ex2.approx.f32 %f31, %f43;\n",
    "    lg2.approx.f32 %f40, %f35; mul.f32 %f40, %f40, 0f3E233333; ex2.approx.f32 %f40, %f40;\n",
    "    fma.rn.f32 %f41, %f40, 0f41970000, 0f3F560000; fma.rn.f32 %f42, %f40, 0f41958000, 0f3F800000;\n",
    "    div.rn.f32 %f43, %f41, %f42; max.f32 %f43, %f43, 0f340637BD; lg2.approx.f32 %f43, %f43; mul.f32 %f43, %f43, 0f429DB800; ex2.approx.f32 %f32, %f43;\n",
    "    selp.f32 %f30, 0f00000000, %f30, %p8;\n",
    "    selp.f32 %f31, 0f00000000, %f31, %p9;\n",
    "    selp.f32 %f32, 0f00000000, %f32, %p10;\n",
    "    bra IMG_WRITE_U16_BE;\n",
    "IMG_HLG_ENC:\n",
    "    // ARIB STD-B67 HLG encoding on GPU (normalized by peak_nits)\n",
    "    max.f32 %f44, %f1, 0f3F800000; div.rn.f32 %f39, %f39, %f44;\n",
    "    mul.f32 %f33, %f33, %f39; max.f32 %f33, %f33, 0f00000000; min.f32 %f33, %f33, 0f3F800000;\n",
    "    mul.f32 %f34, %f34, %f39; max.f32 %f34, %f34, 0f00000000; min.f32 %f34, %f34, 0f3F800000;\n",
    "    mul.f32 %f35, %f35, %f39; max.f32 %f35, %f35, 0f00000000; min.f32 %f35, %f35, 0f3F800000;\n",
    "    // R\n",
    "    mul.f32 %f45, %f33, 0f40400000; sqrt.approx.f32 %f45, %f45;\n",
    "    fma.rn.f32 %f46, %f33, 0f41400000, 0fBE91C124; max.f32 %f46, %f46, 0f340637BD;\n",
    "    lg2.approx.f32 %f46, %f46; fma.rn.f32 %f46, %f46, 0f3DFDDDFD, 0f3F0F5654;\n",
    "    setp.le.f32 %p7, %f33, 0f3DAAAAAB; selp.f32 %f30, %f45, %f46, %p7;\n",
    "    // G\n",
    "    mul.f32 %f45, %f34, 0f40400000; sqrt.approx.f32 %f45, %f45;\n",
    "    fma.rn.f32 %f46, %f34, 0f41400000, 0fBE91C124; max.f32 %f46, %f46, 0f340637BD;\n",
    "    lg2.approx.f32 %f46, %f46; fma.rn.f32 %f46, %f46, 0f3DFDDDFD, 0f3F0F5654;\n",
    "    setp.le.f32 %p7, %f34, 0f3DAAAAAB; selp.f32 %f31, %f45, %f46, %p7;\n",
    "    // B\n",
    "    mul.f32 %f45, %f35, 0f40400000; sqrt.approx.f32 %f45, %f45;\n",
    "    fma.rn.f32 %f46, %f35, 0f41400000, 0fBE91C124; max.f32 %f46, %f46, 0f340637BD;\n",
    "    lg2.approx.f32 %f46, %f46; fma.rn.f32 %f46, %f46, 0f3DFDDDFD, 0f3F0F5654;\n",
    "    setp.le.f32 %p7, %f35, 0f3DAAAAAB; selp.f32 %f32, %f45, %f46, %p7;\n",
    "IMG_WRITE_U16_BE:\n",
    "    max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000; mul.f32 %f30, %f30, 0f477FFF00;\n",
    "    max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000; mul.f32 %f31, %f31, 0f477FFF00;\n",
    "    max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f3F800000; mul.f32 %f32, %f32, 0f477FFF00;\n",
    "    cvt.rni.u32.f32 %r29, %f30; cvt.rni.u32.f32 %r30, %f31; cvt.rni.u32.f32 %r31, %f32;\n",
    "    // Big-endian swap packed into 3 aligned 16-bit stores (6*idx is always even)\n",
    "    shr.u32 %r40, %r29, 8; shl.b32 %r41, %r29, 8; or.b32 %r29, %r40, %r41;\n",
    "    shr.u32 %r40, %r30, 8; shl.b32 %r41, %r30, 8; or.b32 %r30, %r40, %r41;\n",
    "    shr.u32 %r40, %r31, 8; shl.b32 %r41, %r31, 8; or.b32 %r31, %r40, %r41;\n",
    "    mad.lo.u32 %r21, %r8, %r9, %r4; mul.lo.u32 %r21, %r21, 6;\n",
    "    cvt.u64.u32 %rd7, %r21; add.u64 %rd8, %rd2, %rd7;\n",
    "    st.global.u16 [%rd8], %r29;\n",
    "    st.global.u16 [%rd8 + 2], %r30;\n",
    "    st.global.u16 [%rd8 + 4], %r31;\n",
    "IMG_DONE:\n",
    "    ret;\n",
    "}\n\0",
);

/// Stage I1–I4: Still-Image RTX VSR `D4` `S^3` Conformal Fusion, 768-Sample RGB Stats/Hist64,
/// Full-4:4:4 Luma-Guided Chroma + Hybrid Real-ESRGAN Texture Fusion, and Exact 16-Bit HDR
/// Photo Mastering (`sRGB EOTF`, BT.2087, scene-adaptive `C^2` BT.2408 knee, constant-hue specular
/// roll-off, PQ/HLG/sRGB16, R2 blue-noise sub-LSB dither).
pub const HC_IMG_VSR_FUSE_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hc_img_r10_accum_d4_s3(\n",
    "    .param .u64 p_r10,\n",
    "    .param .u64 p_ref_r10,\n",
    "    .param .u64 p_acc_rgb,\n",
    "    .param .u64 p_wsum,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .u32 p_view_id,\n",
    "    .param .u32 p_is_first\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<24>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<28>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra D4_END;\n",
    "    ld.param.u64 %rd0, [p_r10]; ld.param.u64 %rd1, [p_ref_r10];\n",
    "    ld.param.u64 %rd2, [p_acc_rgb]; ld.param.u64 %rd3, [p_wsum];\n",
    "    ld.param.u32 %r11, [p_view_id]; ld.param.u32 %r12, [p_is_first];\n",
    "    add.u32 %r13, %r9, 0xffffffff; add.u32 %r14, %r10, 0xffffffff;\n",
    "    and.b32 %r15, %r11, 1; setp.ne.u32 %p1, %r15, 0;\n",
    "    sub.u32 %r16, %r13, %r4; selp.u32 %r16, %r16, %r4, %p1; // sx\n",
    "    and.b32 %r15, %r11, 2; setp.ne.u32 %p2, %r15, 0;\n",
    "    sub.u32 %r17, %r14, %r8; selp.u32 %r17, %r17, %r8, %p2; // sy\n",
    "    mad.lo.u32 %r18, %r17, %r9, %r16; shl.b32 %r18, %r18, 2; cvt.u64.u32 %rd4, %r18; add.u64 %rd4, %rd0, %rd4;\n",
    "    ld.global.nc.u32 %r19, [%rd4];\n",
    "    and.b32 %r20, %r19, 1023; cvt.rn.f32.u32 %f0, %r20; mul.f32 %f0, %f0, 0f3A802008;\n",
    "    shr.u32 %r20, %r19, 10; and.b32 %r20, %r20, 1023; cvt.rn.f32.u32 %f1, %r20; mul.f32 %f1, %f1, 0f3A802008;\n",
    "    shr.u32 %r20, %r19, 20; and.b32 %r20, %r20, 1023; cvt.rn.f32.u32 %f2, %r20; mul.f32 %f2, %f2, 0f3A802008;\n",
    "    mad.lo.u32 %r21, %r8, %r9, %r4;\n",
    "    mul.wide.u32 %rd5, %r21, 4; add.u64 %rd6, %rd1, %rd5; add.u64 %rd7, %rd3, %rd5;\n",
    "    mul.wide.u32 %rd8, %r21, 12; add.u64 %rd9, %rd2, %rd8;\n",
    "    setp.ne.u32 %p4, %r12, 0; @!%p4 bra D4_FUSE;\n",
    "    st.global.u32 [%rd6], %r19;\n",
    "    st.global.f32 [%rd9], %f0; st.global.f32 [%rd9+4], %f1; st.global.f32 [%rd9+8], %f2;\n",
    "    st.global.f32 [%rd7], 0f3F800000;\n",
    "    bra D4_END;\n",
    "D4_FUSE:\n",
    "    // Reference pixel + 4-neighbor clamp envelope [min_nb, max_nb] on ref_r10\n",
    "    ld.global.nc.u32 %r20, [%rd6];\n",
    "    and.b32 %r22, %r20, 1023; cvt.rn.f32.u32 %f3, %r22; mul.f32 %f3, %f3, 0f3A802008;\n",
    "    shr.u32 %r22, %r20, 10; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f4, %r22; mul.f32 %f4, %f4, 0f3A802008;\n",
    "    shr.u32 %r22, %r20, 20; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f5, %r22; mul.f32 %f5, %f5, 0f3A802008;\n",
    "    mov.f32 %f6, %f3; mov.f32 %f7, %f4; mov.f32 %f8, %f5;\n",
    "    mov.f32 %f9, %f3; mov.f32 %f10, %f4; mov.f32 %f11, %f5;\n",
    "    mov.u32 %r15, 0; setp.ne.u32 %p5, %r4, 0; @%p5 sub.u32 %r15, %r4, 1;\n",
    "    mad.lo.u32 %r16, %r8, %r9, %r15; mul.wide.u32 %rd4, %r16, 4; add.u64 %rd4, %rd1, %rd4; ld.global.nc.u32 %r20, [%rd4];\n",
    "    and.b32 %r22, %r20, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f6, %f6, %f12; max.f32 %f9, %f9, %f12;\n",
    "    shr.u32 %r22, %r20, 10; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f7, %f7, %f12; max.f32 %f10, %f10, %f12;\n",
    "    shr.u32 %r22, %r20, 20; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f8, %f8, %f12; max.f32 %f11, %f11, %f12;\n",
    "    add.u32 %r15, %r4, 1; min.u32 %r15, %r15, %r13;\n",
    "    mad.lo.u32 %r16, %r8, %r9, %r15; mul.wide.u32 %rd4, %r16, 4; add.u64 %rd4, %rd1, %rd4; ld.global.nc.u32 %r20, [%rd4];\n",
    "    and.b32 %r22, %r20, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f6, %f6, %f12; max.f32 %f9, %f9, %f12;\n",
    "    shr.u32 %r22, %r20, 10; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f7, %f7, %f12; max.f32 %f10, %f10, %f12;\n",
    "    shr.u32 %r22, %r20, 20; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f8, %f8, %f12; max.f32 %f11, %f11, %f12;\n",
    "    mov.u32 %r15, 0; setp.ne.u32 %p5, %r8, 0; @%p5 sub.u32 %r15, %r8, 1;\n",
    "    mad.lo.u32 %r16, %r15, %r9, %r4; mul.wide.u32 %rd4, %r16, 4; add.u64 %rd4, %rd1, %rd4; ld.global.nc.u32 %r20, [%rd4];\n",
    "    and.b32 %r22, %r20, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f6, %f6, %f12; max.f32 %f9, %f9, %f12;\n",
    "    shr.u32 %r22, %r20, 10; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f7, %f7, %f12; max.f32 %f10, %f10, %f12;\n",
    "    shr.u32 %r22, %r20, 20; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f8, %f8, %f12; max.f32 %f11, %f11, %f12;\n",
    "    add.u32 %r15, %r8, 1; min.u32 %r15, %r15, %r14;\n",
    "    mad.lo.u32 %r16, %r15, %r9, %r4; mul.wide.u32 %rd4, %r16, 4; add.u64 %rd4, %rd1, %rd4; ld.global.nc.u32 %r20, [%rd4];\n",
    "    and.b32 %r22, %r20, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f6, %f6, %f12; max.f32 %f9, %f9, %f12;\n",
    "    shr.u32 %r22, %r20, 10; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f7, %f7, %f12; max.f32 %f10, %f10, %f12;\n",
    "    shr.u32 %r22, %r20, 20; and.b32 %r22, %r22, 1023; cvt.rn.f32.u32 %f12, %r22; mul.f32 %f12, %f12, 0f3A802008; min.f32 %f8, %f8, %f12; max.f32 %f11, %f11, %f12;\n",
    "    max.f32 %f0, %f0, %f6; min.f32 %f0, %f0, %f9;\n",
    "    max.f32 %f1, %f1, %f7; min.f32 %f1, %f1, %f10;\n",
    "    max.f32 %f2, %f2, %f8; min.f32 %f2, %f2, %f11;\n",
    "    // S^3 inverse-stereographic conformal cosine similarity weight\n",
    "    mul.f32 %f13, %f3, %f3; fma.rn.f32 %f13, %f4, %f4, %f13; fma.rn.f32 %f13, %f5, %f5, %f13; add.f32 %f14, %f13, 0f3F800000; rcp.approx.f32 %f14, %f14;\n",
    "    mul.f32 %f15, %f0, %f0; fma.rn.f32 %f15, %f1, %f1, %f15; fma.rn.f32 %f15, %f2, %f2, %f15; add.f32 %f16, %f15, 0f3F800000; rcp.approx.f32 %f16, %f16;\n",
    "    mul.f32 %f17, %f3, %f0; fma.rn.f32 %f17, %f4, %f1, %f17; fma.rn.f32 %f17, %f5, %f2, %f17; mul.f32 %f17, %f17, 0f40800000;\n",
    "    add.f32 %f18, %f13, 0fBF800000; add.f32 %f19, %f15, 0fBF800000; fma.rn.f32 %f17, %f18, %f19, %f17;\n",
    "    mul.f32 %f17, %f17, %f14; mul.f32 %f17, %f17, %f16;\n",
    "    sub.f32 %f17, %f17, 0f3F6147AE; mul.f32 %f17, %f17, 0f41055555;\n",
    "    max.f32 %f17, %f17, 0f3E800000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    ld.global.f32 %f20, [%rd9]; fma.rn.f32 %f20, %f0, %f17, %f20; st.global.f32 [%rd9], %f20;\n",
    "    ld.global.f32 %f21, [%rd9+4]; fma.rn.f32 %f21, %f1, %f17, %f21; st.global.f32 [%rd9+4], %f21;\n",
    "    ld.global.f32 %f22, [%rd9+8]; fma.rn.f32 %f22, %f2, %f17, %f22; st.global.f32 [%rd9+8], %f22;\n",
    "    ld.global.f32 %f23, [%rd7]; add.f32 %f23, %f23, %f17; st.global.f32 [%rd7], %f23;\n",
    "D4_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_img_accum_to_rgb16(\n",
    "    .param .u64 p_acc_rgb,\n",
    "    .param .u64 p_wsum,\n",
    "    .param .u64 p_out_rgb16,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh\n",
    ")\n{\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    .reg .f32 %f<8>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra A16_END;\n",
    "    ld.param.u64 %rd0, [p_acc_rgb]; ld.param.u64 %rd1, [p_wsum]; ld.param.u64 %rd2, [p_out_rgb16];\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4;\n",
    "    mul.wide.u32 %rd3, %r11, 4; add.u64 %rd3, %rd1, %rd3; ld.global.f32 %f0, [%rd3];\n",
    "    max.f32 %f0, %f0, 0f38D1B717; rcp.approx.f32 %f0, %f0;\n",
    "    mul.wide.u32 %rd4, %r11, 12; add.u64 %rd4, %rd0, %rd4;\n",
    "    ld.global.f32 %f1, [%rd4]; ld.global.f32 %f2, [%rd4+4]; ld.global.f32 %f3, [%rd4+8];\n",
    "    mul.f32 %f1, %f1, %f0; max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f3F800000; mul.f32 %f1, %f1, 0f477FFF00;\n",
    "    mul.f32 %f2, %f2, %f0; max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000; mul.f32 %f2, %f2, 0f477FFF00;\n",
    "    mul.f32 %f3, %f3, %f0; max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000; mul.f32 %f3, %f3, 0f477FFF00;\n",
    "    cvt.rni.u32.f32 %r12, %f1; cvt.rni.u32.f32 %r13, %f2; cvt.rni.u32.f32 %r14, %f3;\n",
    "    mul.wide.u32 %rd5, %r11, 6; add.u64 %rd5, %rd2, %rd5;\n",
    "    st.global.u16 [%rd5], %r12; st.global.u16 [%rd5+2], %r13; st.global.u16 [%rd5+4], %r14;\n",
    "A16_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_img_rgb16_stats_hist64(\n",
    "    .param .u64 p_rgb16,\n",
    "    .param .u64 p_sums,\n",
    "    .param .u64 p_hist,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ")\n{\n",
    "    .shared .align 4 .f32 s_buf[4608];\n",
    "    .shared .align 4 .u32 s_hist[64];\n",
    "    .reg .pred %p<3>;\n",
    "    .reg .u32 %r<20>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    .reg .f32 %f<12>;\n",
    "    mov.u32 %r1, %tid.x; mov.u32 %r2, %tid.y;\n",
    "    mad.lo.u32 %r3, %r2, 32, %r1; // 0..767\n",
    "    setp.lt.u32 %p1, %r3, 64; @!%p1 bra HS_CLR_DONE;\n",
    "    mov.u32 %r4, s_hist; shl.b32 %r5, %r3, 2; add.u32 %r4, %r4, %r5; st.shared.u32 [%r4], 0;\n",
    "HS_CLR_DONE:\n",
    "    bar.sync 0;\n",
    "    ld.param.u64 %rd0, [p_rgb16]; ld.param.u64 %rd1, [p_sums]; ld.param.u64 %rd2, [p_hist];\n",
    "    ld.param.u32 %r6, [p_w]; ld.param.u32 %r7, [p_h];\n",
    "    mad.lo.u32 %r8, %r1, %r6, 16; div.u32 %r8, %r8, 32; add.u32 %r10, %r6, 0xffffffff; min.u32 %r8, %r8, %r10;\n",
    "    mad.lo.u32 %r9, %r2, %r7, 12; div.u32 %r9, %r9, 24; add.u32 %r10, %r7, 0xffffffff; min.u32 %r9, %r9, %r10;\n",
    "    mad.lo.u32 %r11, %r9, %r6, %r8; mul.wide.u32 %rd3, %r11, 6; add.u64 %rd3, %rd0, %rd3;\n",
    "    ld.global.nc.u16 %r12, [%rd3]; ld.global.nc.u16 %r13, [%rd3+2]; ld.global.nc.u16 %r14, [%rd3+4];\n",
    "    cvt.rn.f32.u32 %f0, %r12; mul.f32 %f0, %f0, 0f37800080;\n",
    "    cvt.rn.f32.u32 %f1, %r13; mul.f32 %f1, %f1, 0f37800080;\n",
    "    cvt.rn.f32.u32 %f2, %r14; mul.f32 %f2, %f2, 0f37800080;\n",
    "    mul.f32 %f3, %f0, %f0; mul.f32 %f4, %f1, %f1; mul.f32 %f5, %f2, %f2;\n",
    "    mov.u32 %r15, s_buf; shl.b32 %r16, %r3, 2;\n",
    "    add.u32 %r17, %r15, %r16; st.shared.f32 [%r17], %f0;\n",
    "    add.u32 %r17, %r17, 3072; st.shared.f32 [%r17], %f1;\n",
    "    add.u32 %r17, %r17, 3072; st.shared.f32 [%r17], %f2;\n",
    "    add.u32 %r17, %r17, 3072; st.shared.f32 [%r17], %f3;\n",
    "    add.u32 %r17, %r17, 3072; st.shared.f32 [%r17], %f4;\n",
    "    add.u32 %r17, %r17, 3072; st.shared.f32 [%r17], %f5;\n",
    "    mul.f32 %f6, %f0, 0f3E59B3D0; fma.rn.f32 %f6, %f1, 0f3F371759, %f6; fma.rn.f32 %f6, %f2, 0f3D93DD98, %f6;\n",
    "    mul.f32 %f6, %f6, 0f427C0000; cvt.rzi.u32.f32 %r18, %f6; min.u32 %r18, %r18, 63;\n",
    "    mov.u32 %r4, s_hist; shl.b32 %r5, %r18, 2; add.u32 %r4, %r4, %r5; atom.shared.add.u32 %r19, [%r4], 1;\n",
    "    bar.sync 0;\n",
    "    setp.lt.u32 %p1, %r3, 64; @!%p1 bra HS_NO_HIST;\n",
    "    mov.u32 %r4, s_hist; shl.b32 %r5, %r3, 2; add.u32 %r4, %r4, %r5; ld.shared.u32 %r19, [%r4];\n",
    "    cvt.u64.u32 %rd4, %r5; add.u64 %rd4, %rd2, %rd4; st.global.u32 [%rd4], %r19;\n",
    "HS_NO_HIST:\n",
    "    setp.lt.u32 %p2, %r3, 6; @!%p2 bra HS_END;\n",
    "    mul.lo.u32 %r17, %r3, 3072; add.u32 %r17, %r15, %r17;\n",
    "    mov.f32 %f7, 0f00000000; mov.u32 %r18, 0;\n",
    "HS_SUM:\n",
    "    ld.shared.f32 %f8, [%r17]; add.f32 %f7, %f7, %f8; add.u32 %r17, %r17, 4;\n",
    "    add.u32 %r18, %r18, 1; setp.lt.u32 %p1, %r18, 768; @%p1 bra HS_SUM;\n",
    "    shl.b32 %r5, %r3, 2; cvt.u64.u32 %rd5, %r5; add.u64 %rd5, %rd1, %rd5; st.global.f32 [%rd5], %f7;\n",
    "HS_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_img_fuse_rgb16_444_hdr48be(\n",
    "    .param .u64 p_neural_rgb16,\n",
    "    .param .u64 p_src_rgb24,\n",
    "    .param .u64 p_esr_rgb24,\n",
    "    .param .u64 p_dst_rgb48be,\n",
    "    .param .u32 p_sw, .param .u32 p_sh,\n",
    "    .param .u32 p_dw, .param .u32 p_dh,\n",
    "    .param .u32 p_ew, .param .u32 p_eh,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .f32 p_knee_start,\n",
    "    .param .f32 p_knee_inv_w,\n",
    "    .param .f32 p_sat_roll,\n",
    "    .param .u32 p_hdr_kind,\n",
    "    .param .f32 p_chroma_444_str,\n",
    "    .param .f32 p_hybrid_str,\n",
    "    .param .f32 p_gr, .param .f32 p_gg, .param .f32 p_gb,\n",
    "    .param .f32 p_cr, .param .f32 p_cg, .param .f32 p_cb,\n",
    "    .param .f32 p_mr, .param .f32 p_mg, .param .f32 p_mb\n",
    ")\n{\n",
    "    .reg .pred %p<12>;\n",
    "    .reg .u32 %r<44>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<88>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra IF_END;\n",
    "    ld.param.u64 %rd0, [p_neural_rgb16]; ld.param.u64 %rd1, [p_src_rgb24];\n",
    "    ld.param.u64 %rd2, [p_esr_rgb24]; ld.param.u64 %rd3, [p_dst_rgb48be];\n",
    "    ld.param.u32 %r11, [p_sw]; ld.param.u32 %r12, [p_sh];\n",
    "    ld.param.u32 %r13, [p_ew]; ld.param.u32 %r14, [p_eh];\n",
    "    ld.param.f32 %f1, [p_peak_nits]; ld.param.f32 %f2, [p_knee_start];\n",
    "    ld.param.f32 %f3, [p_knee_inv_w]; ld.param.f32 %f4, [p_sat_roll];\n",
    "    ld.param.u32 %r15, [p_hdr_kind];\n",
    "    ld.param.f32 %f5, [p_chroma_444_str]; ld.param.f32 %f6, [p_hybrid_str];\n",
    "    ld.param.f32 %f7, [p_gr]; ld.param.f32 %f8, [p_gg]; ld.param.f32 %f9, [p_gb];\n",
    "    ld.param.f32 %f10, [p_cr]; ld.param.f32 %f11, [p_cg]; ld.param.f32 %f12, [p_cb];\n",
    "    ld.param.f32 %f13, [p_mr]; ld.param.f32 %f14, [p_mg]; ld.param.f32 %f15, [p_mb];\n",
    "    add.f32 %f16, %f1, 0fC34B0000; max.f32 %f16, %f16, 0f00000000; // peak_extra\n",
    "    add.u32 %r16, %r9, 0xffffffff; add.u32 %r17, %r10, 0xffffffff;\n",
    "    // Load neural RGB16 -> normalized [0..1] + global asinh color/exposure lock\n",
    "    mad.lo.u32 %r18, %r8, %r9, %r4; mul.wide.u32 %rd4, %r18, 6; add.u64 %rd5, %rd0, %rd4;\n",
    "    ld.global.nc.u16 %r19, [%rd5]; ld.global.nc.u16 %r20, [%rd5+2]; ld.global.nc.u16 %r21, [%rd5+4];\n",
    "    cvt.rn.f32.u32 %f20, %r19; mul.f32 %f20, %f20, 0f37800080;\n",
    "    cvt.rn.f32.u32 %f21, %r20; mul.f32 %f21, %f21, 0f37800080;\n",
    "    cvt.rn.f32.u32 %f22, %r21; mul.f32 %f22, %f22, 0f37800080;\n",
    "    sub.f32 %f20, %f20, %f13; fma.rn.f32 %f20, %f20, %f10, %f13; mul.f32 %f20, %f20, %f7;\n",
    "    sub.f32 %f21, %f21, %f14; fma.rn.f32 %f21, %f21, %f11, %f14; mul.f32 %f21, %f21, %f8;\n",
    "    sub.f32 %f22, %f22, %f15; fma.rn.f32 %f22, %f22, %f12, %f15; mul.f32 %f22, %f22, %f9;\n",
    "    max.f32 %f20, %f20, 0f00000000; min.f32 %f20, %f20, 0f3F800000;\n",
    "    max.f32 %f21, %f21, 0f00000000; min.f32 %f21, %f21, 0f3F800000;\n",
    "    max.f32 %f22, %f22, 0f00000000; min.f32 %f22, %f22, 0f3F800000;\n",
    "    // Optional Hybrid Real-ESRGAN texture fusion (BalTrit64 gradient-gated)\n",
    "    setp.ne.u64 %p4, %rd2, 0; setp.gt.f32 %p5, %f6, 0f3A83126F; and.pred %p4, %p4, %p5;\n",
    "    setp.gt.u32 %p5, %r13, 1; setp.gt.u32 %p6, %r14, 1; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p6;\n",
    "    @!%p4 bra IF_AFTER_HYBRID;\n",
    "    mov.u32 %r22, 0; setp.ne.u32 %p5, %r4, 0; @%p5 sub.u32 %r22, %r4, 1;\n",
    "    add.u32 %r23, %r4, 1; min.u32 %r23, %r23, %r16;\n",
    "    mov.u32 %r24, 0; setp.ne.u32 %p5, %r8, 0; @%p5 sub.u32 %r24, %r8, 1;\n",
    "    add.u32 %r25, %r8, 1; min.u32 %r25, %r25, %r17;\n",
    "    mad.lo.u32 %r26, %r8, %r9, %r22; mul.wide.u32 %rd6, %r26, 6; add.u64 %rd6, %rd0, %rd6; ld.global.nc.u16 %r27, [%rd6+2];\n",
    "    mad.lo.u32 %r26, %r8, %r9, %r23; mul.wide.u32 %rd6, %r26, 6; add.u64 %rd6, %rd0, %rd6; ld.global.nc.u16 %r28, [%rd6+2];\n",
    "    mad.lo.u32 %r26, %r24, %r9, %r4; mul.wide.u32 %rd6, %r26, 6; add.u64 %rd6, %rd0, %rd6; ld.global.nc.u16 %r29, [%rd6+2];\n",
    "    mad.lo.u32 %r26, %r25, %r9, %r4; mul.wide.u32 %rd6, %r26, 6; add.u64 %rd6, %rd0, %rd6; ld.global.nc.u16 %r30, [%rd6+2];\n",
    "    cvt.rn.f32.u32 %f23, %r27; cvt.rn.f32.u32 %f24, %r28; sub.f32 %f23, %f24, %f23; abs.f32 %f23, %f23;\n",
    "    cvt.rn.f32.u32 %f24, %r29; cvt.rn.f32.u32 %f25, %r30; sub.f32 %f24, %f25, %f24; abs.f32 %f24, %f24;\n",
    "    add.f32 %f23, %f23, %f24; mul.f32 %f23, %f23, 0f37800080;\n",
    "    sub.f32 %f23, %f23, 0f3CF5C28F; mul.f32 %f23, %f23, 0f41200000;\n",
    "    max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000; mul.f32 %f23, %f23, %f6; // w_esr\n",
    "    setp.le.f32 %p5, %f23, 0f3A83126F; @%p5 bra IF_AFTER_HYBRID;\n",
    "    // Bilinear sample from p_esr_rgb24 (ew x eh)\n",
    "    cvt.rn.f32.u32 %f24, %r4; add.f32 %f24, %f24, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f26, %r13; mul.f32 %f24, %f24, %f26; cvt.rn.f32.u32 %f26, %r9; div.rn.f32 %f24, %f24, %f26; add.f32 %f24, %f24, 0fBF000000; max.f32 %f24, %f24, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f25, %r8; add.f32 %f25, %f25, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f26, %r14; mul.f32 %f25, %f25, %f26; cvt.rn.f32.u32 %f26, %r10; div.rn.f32 %f25, %f25, %f26; add.f32 %f25, %f25, 0fBF000000; max.f32 %f25, %f25, 0f00000000;\n",
    "    add.u32 %r26, %r13, 0xffffffff; add.u32 %r27, %r14, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r28, %f24; min.u32 %r28, %r28, %r26; add.u32 %r30, %r28, 1; min.u32 %r30, %r30, %r26;\n",
    "    cvt.rzi.u32.f32 %r29, %f25; min.u32 %r29, %r29, %r27; add.u32 %r31, %r29, 1; min.u32 %r31, %r31, %r27;\n",
    "    cvt.rn.f32.u32 %f26, %r28; sub.f32 %f26, %f24, %f26; max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f27, %r29; sub.f32 %f27, %f25, %f27; max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    mad.lo.u32 %r32, %r29, %r13, %r28; mul.lo.u32 %r32, %r32, 3; cvt.u64.u32 %rd6, %r32; add.u64 %rd6, %rd2, %rd6;\n",
    "    mad.lo.u32 %r32, %r29, %r13, %r30; mul.lo.u32 %r32, %r32, 3; cvt.u64.u32 %rd7, %r32; add.u64 %rd7, %rd2, %rd7;\n",
    "    mad.lo.u32 %r32, %r31, %r13, %r28; mul.lo.u32 %r32, %r32, 3; cvt.u64.u32 %rd8, %r32; add.u64 %rd8, %rd2, %rd8;\n",
    "    mad.lo.u32 %r32, %r31, %r13, %r30; mul.lo.u32 %r32, %r32, 3; cvt.u64.u32 %rd9, %r32; add.u64 %rd9, %rd2, %rd9;\n",
    "    ld.global.nc.u8 %r33, [%rd6]; ld.global.nc.u8 %r34, [%rd7]; ld.global.nc.u8 %r35, [%rd8]; ld.global.nc.u8 %r36, [%rd9];\n",
    "    cvt.rn.f32.u32 %f28, %r33; cvt.rn.f32.u32 %f29, %r34; cvt.rn.f32.u32 %f30, %r35; cvt.rn.f32.u32 %f31, %r36;\n",
    "    sub.f32 %f29, %f29, %f28; fma.rn.f32 %f28, %f29, %f26, %f28; sub.f32 %f31, %f31, %f30; fma.rn.f32 %f30, %f31, %f26, %f30;\n",
    "    sub.f32 %f30, %f30, %f28; fma.rn.f32 %f32, %f30, %f27, %f28; mul.f32 %f32, %f32, 0f3B808081;\n",
    "    ld.global.nc.u8 %r33, [%rd6+1]; ld.global.nc.u8 %r34, [%rd7+1]; ld.global.nc.u8 %r35, [%rd8+1]; ld.global.nc.u8 %r36, [%rd9+1];\n",
    "    cvt.rn.f32.u32 %f28, %r33; cvt.rn.f32.u32 %f29, %r34; cvt.rn.f32.u32 %f30, %r35; cvt.rn.f32.u32 %f31, %r36;\n",
    "    sub.f32 %f29, %f29, %f28; fma.rn.f32 %f28, %f29, %f26, %f28; sub.f32 %f31, %f31, %f30; fma.rn.f32 %f30, %f31, %f26, %f30;\n",
    "    sub.f32 %f30, %f30, %f28; fma.rn.f32 %f33, %f30, %f27, %f28; mul.f32 %f33, %f33, 0f3B808081;\n",
    "    ld.global.nc.u8 %r33, [%rd6+2]; ld.global.nc.u8 %r34, [%rd7+2]; ld.global.nc.u8 %r35, [%rd8+2]; ld.global.nc.u8 %r36, [%rd9+2];\n",
    "    cvt.rn.f32.u32 %f28, %r33; cvt.rn.f32.u32 %f29, %r34; cvt.rn.f32.u32 %f30, %r35; cvt.rn.f32.u32 %f31, %r36;\n",
    "    sub.f32 %f29, %f29, %f28; fma.rn.f32 %f28, %f29, %f26, %f28; sub.f32 %f31, %f31, %f30; fma.rn.f32 %f30, %f31, %f26, %f30;\n",
    "    sub.f32 %f30, %f30, %f28; fma.rn.f32 %f34, %f30, %f27, %f28; mul.f32 %f34, %f34, 0f3B808081;\n",
    "    sub.f32 %f32, %f32, %f20; fma.rn.f32 %f20, %f32, %f23, %f20;\n",
    "    sub.f32 %f33, %f33, %f21; fma.rn.f32 %f21, %f33, %f23, %f21;\n",
    "    sub.f32 %f34, %f34, %f22; fma.rn.f32 %f22, %f34, %f23, %f22;\n",
    "IF_AFTER_HYBRID:\n",
    "    // Full-4:4:4 Luma-Guided Joint Bilateral Chroma Fusion from source RGB24\n",
    "    setp.ne.u64 %p4, %rd1, 0; setp.gt.f32 %p5, %f5, 0f3A83126F; and.pred %p4, %p4, %p5;\n",
    "    setp.gt.u32 %p5, %r11, 1; setp.gt.u32 %p6, %r12, 1; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p6;\n",
    "    @!%p4 bra IF_AFTER_444;\n",
    "    mul.f32 %f35, %f20, 0f3E59B3D0; fma.rn.f32 %f35, %f21, 0f3F371759, %f35; fma.rn.f32 %f35, %f22, 0f3D93DD98, %f35; // Y_n\n",
    "    mul.f32 %f36, %f20, 0fBDEAA4C8; fma.rn.f32 %f36, %f21, 0fBEC556CE, %f36; fma.rn.f32 %f36, %f22, 0f3F000000, %f36; // Cb_n\n",
    "    mul.f32 %f37, %f20, 0f3F000000; fma.rn.f32 %f37, %f21, 0fBEE886BB, %f37; fma.rn.f32 %f37, %f22, 0fBD3BCA29, %f37; // Cr_n\n",
    "    cvt.rn.f32.u32 %f24, %r4; add.f32 %f24, %f24, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f26, %r11; mul.f32 %f24, %f24, %f26; cvt.rn.f32.u32 %f26, %r9; div.rn.f32 %f24, %f24, %f26; add.f32 %f24, %f24, 0fBF000000; max.f32 %f24, %f24, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f25, %r8; add.f32 %f25, %f25, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f26, %r12; mul.f32 %f25, %f25, %f26; cvt.rn.f32.u32 %f26, %r10; div.rn.f32 %f25, %f25, %f26; add.f32 %f25, %f25, 0fBF000000; max.f32 %f25, %f25, 0f00000000;\n",
    "    add.u32 %r26, %r11, 0xffffffff; add.u32 %r27, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r28, %f24; min.u32 %r28, %r28, %r26; add.u32 %r30, %r28, 1; min.u32 %r30, %r30, %r26;\n",
    "    cvt.rzi.u32.f32 %r29, %f25; min.u32 %r29, %r29, %r27; add.u32 %r31, %r29, 1; min.u32 %r31, %r31, %r27;\n",
    "    cvt.rn.f32.u32 %f26, %r28; sub.f32 %f26, %f24, %f26; max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f27, %r29; sub.f32 %f27, %f25, %f27; max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    sub.f32 %f28, 0f3F800000, %f26; sub.f32 %f29, 0f3F800000, %f27;\n",
    "    mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000; mov.f32 %f40, 0f358637BD; // cb_acc, cr_acc, wsum\n",
    "    mov.f32 %f41, 0f3F800000; mov.f32 %f42, 0fBF800000; mov.f32 %f43, 0f3F800000; mov.f32 %f44, 0fBF800000; // cb/cr min/max\n",
    "    mov.u32 %r32, 0;\n",
    "IF_444_TAP:\n",
    "    and.b32 %r33, %r32, 1; setp.eq.u32 %p5, %r33, 0; selp.u32 %r34, %r28, %r30, %p5; selp.f32 %f45, %f28, %f26, %p5;\n",
    "    shr.u32 %r33, %r32, 1; setp.eq.u32 %p6, %r33, 0; selp.u32 %r35, %r29, %r31, %p6; selp.f32 %f46, %f29, %f27, %p6;\n",
    "    mul.f32 %f45, %f45, %f46;\n",
    "    mad.lo.u32 %r36, %r35, %r11, %r34; mul.lo.u32 %r36, %r36, 3; cvt.u64.u32 %rd6, %r36; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r37, [%rd6]; ld.global.nc.u8 %r38, [%rd6+1]; ld.global.nc.u8 %r39, [%rd6+2];\n",
    "    cvt.rn.f32.u32 %f47, %r37; mul.f32 %f47, %f47, 0f3B808081;\n",
    "    cvt.rn.f32.u32 %f48, %r38; mul.f32 %f48, %f48, 0f3B808081;\n",
    "    cvt.rn.f32.u32 %f49, %r39; mul.f32 %f49, %f49, 0f3B808081;\n",
    "    mul.f32 %f50, %f47, 0f3E59B3D0; fma.rn.f32 %f50, %f48, 0f3F371759, %f50; fma.rn.f32 %f50, %f49, 0f3D93DD98, %f50;\n",
    "    mul.f32 %f51, %f47, 0fBDEAA4C8; fma.rn.f32 %f51, %f48, 0fBEC556CE, %f51; fma.rn.f32 %f51, %f49, 0f3F000000, %f51;\n",
    "    mul.f32 %f52, %f47, 0f3F000000; fma.rn.f32 %f52, %f48, 0fBEE886BB, %f52; fma.rn.f32 %f52, %f49, 0fBD3BCA29, %f52;\n",
    "    min.f32 %f41, %f41, %f51; max.f32 %f42, %f42, %f51;\n",
    "    min.f32 %f43, %f43, %f52; max.f32 %f44, %f44, %f52;\n",
    "    sub.f32 %f50, %f50, %f35; mul.f32 %f50, %f50, %f50; fma.rn.f32 %f50, %f50, 0f42400000, 0f3F800000; div.rn.f32 %f45, %f45, %f50;\n",
    "    fma.rn.f32 %f38, %f51, %f45, %f38; fma.rn.f32 %f39, %f52, %f45, %f39; add.f32 %f40, %f40, %f45;\n",
    "    add.u32 %r32, %r32, 1; setp.lt.u32 %p5, %r32, 4; @%p5 bra IF_444_TAP;\n",
    "    div.rn.f32 %f38, %f38, %f40; div.rn.f32 %f39, %f39, %f40;\n",
    "    sub.f32 %f45, %f42, %f41; sub.f32 %f46, %f44, %f43; add.f32 %f45, %f45, %f46;\n",
    "    fma.rn.f32 %f45, %f45, 0f40900000, 0f3E800000; max.f32 %f45, %f45, 0f3E800000; min.f32 %f45, %f45, 0f3F47AE14; mul.f32 %f45, %f45, %f5;\n",
    "    sub.f32 %f38, %f38, %f36; fma.rn.f32 %f36, %f38, %f45, %f36;\n",
    "    sub.f32 %f39, %f39, %f37; fma.rn.f32 %f37, %f39, %f45, %f37;\n",
    "    fma.rn.f32 %f20, %f37, 0f3FC9930C, %f35;\n",
    "    fma.rn.f32 %f21, %f36, 0fBE3FD1EF, %f35; fma.rn.f32 %f21, %f37, 0fBEEFADFC, %f21;\n",
    "    fma.rn.f32 %f22, %f36, 0f3FED844D, %f35;\n",
    "    max.f32 %f20, %f20, 0f00000000; min.f32 %f20, %f20, 0f3F800000;\n",
    "    max.f32 %f21, %f21, 0f00000000; min.f32 %f21, %f21, 0f3F800000;\n",
    "    max.f32 %f22, %f22, 0f00000000; min.f32 %f22, %f22, 0f3F800000;\n",
    "IF_AFTER_444:\n",
    "    // R2 low-discrepancy blue noise [-0.5, 0.5]\n",
    "    cvt.rn.f32.u32 %f53, %r4; cvt.rn.f32.u32 %f54, %r8;\n",
    "    mul.f32 %f55, %f53, 0f3F413FAA; fma.rn.f32 %f55, %f54, 0f3F11E10E, %f55;\n",
    "    cvt.rmi.f32.f32 %f56, %f55; sub.f32 %f55, %f55, %f56; sub.f32 %f55, %f55, 0f3F000000;\n",
    "    setp.eq.u32 %p5, %r15, 2; @%p5 bra IF_WRITE_BE;\n",
    "    // Exact piecewise sRGB EOTF\n",
    "    mul.f32 %f57, %f20, 0f3D9E8391;\n",
    "    add.f32 %f58, %f20, 0f3D6147AE; mul.f32 %f58, %f58, 0f3F72A76E; max.f32 %f58, %f58, 0f33D6BF95;\n",
    "    lg2.approx.f32 %f58, %f58; mul.f32 %f58, %f58, 0f4019999A; ex2.approx.f32 %f58, %f58;\n",
    "    setp.le.f32 %p5, %f20, 0f3D25AEE6; selp.f32 %f60, %f57, %f58, %p5;\n",
    "    mul.f32 %f57, %f21, 0f3D9E8391;\n",
    "    add.f32 %f58, %f21, 0f3D6147AE; mul.f32 %f58, %f58, 0f3F72A76E; max.f32 %f58, %f58, 0f33D6BF95;\n",
    "    lg2.approx.f32 %f58, %f58; mul.f32 %f58, %f58, 0f4019999A; ex2.approx.f32 %f58, %f58;\n",
    "    setp.le.f32 %p5, %f21, 0f3D25AEE6; selp.f32 %f61, %f57, %f58, %p5;\n",
    "    mul.f32 %f57, %f22, 0f3D9E8391;\n",
    "    add.f32 %f58, %f22, 0f3D6147AE; mul.f32 %f58, %f58, 0f3F72A76E; max.f32 %f58, %f58, 0f33D6BF95;\n",
    "    lg2.approx.f32 %f58, %f58; mul.f32 %f58, %f58, 0f4019999A; ex2.approx.f32 %f58, %f58;\n",
    "    setp.le.f32 %p5, %f22, 0f3D25AEE6; selp.f32 %f62, %f57, %f58, %p5;\n",
    "    // D65 Rec.709 -> Rec.2020 linear\n",
    "    mul.f32 %f63, %f60, 0f3F209D8B; fma.rn.f32 %f63, %f61, 0f3EA897C8, %f63; fma.rn.f32 %f63, %f62, 0f3D316914, %f63;\n",
    "    mul.f32 %f64, %f60, 0f3D8D82E3; fma.rn.f32 %f64, %f61, 0f3F6B6700, %f64; fma.rn.f32 %f64, %f62, 0f3C3A28F1, %f64;\n",
    "    mul.f32 %f65, %f60, 0f3C864742; fma.rn.f32 %f65, %f61, 0f3DB44051, %f65; fma.rn.f32 %f65, %f62, 0f3F6545BC, %f65;\n",
    "    max.f32 %f63, %f63, 0f00000000; max.f32 %f64, %f64, 0f00000000; max.f32 %f65, %f65, 0f00000000;\n",
    "    // Scene-adaptive C^2 BT.2408 knee\n",
    "    mul.f32 %f66, %f63, 0f3E86809D; fma.rn.f32 %f66, %f64, 0f3F2D9168, %f66; fma.rn.f32 %f66, %f65, 0f3D72E48F, %f66;\n",
    "    sub.f32 %f67, %f66, %f2; mul.f32 %f67, %f67, %f3; max.f32 %f67, %f67, 0f00000000; min.f32 %f67, %f67, 0f3F800000;\n",
    "    mul.f32 %f68, %f67, %f67; fma.rn.f32 %f69, %f67, 0fC0000000, 0f40400000; mul.f32 %f68, %f68, %f69;\n",
    "    fma.rn.f32 %f69, %f68, %f16, 0f434B0000;\n",
    "    setp.eq.u32 %p5, %r15, 1; @%p5 bra IF_HLG;\n",
    "    // PQ mode (hdr_kind == 0): normalize by 10000 nits + constant-hue specular roll-off\n",
    "    mul.f32 %f69, %f69, 0f38D1B717;\n",
    "    mul.f32 %f63, %f63, %f69; mul.f32 %f64, %f64, %f69; mul.f32 %f65, %f65, %f69;\n",
    "    mul.f32 %f66, %f63, 0f3E86809D; fma.rn.f32 %f66, %f64, 0f3F2D9168, %f66; fma.rn.f32 %f66, %f65, 0f3D72E48F, %f66;\n",
    "    mul.f32 %f70, %f68, %f4;\n",
    "    sub.f32 %f71, %f66, %f63; fma.rn.f32 %f63, %f71, %f70, %f63;\n",
    "    sub.f32 %f71, %f66, %f64; fma.rn.f32 %f64, %f71, %f70, %f64;\n",
    "    sub.f32 %f71, %f66, %f65; fma.rn.f32 %f65, %f71, %f70, %f65;\n",
    "    max.f32 %f72, %f63, %f64; max.f32 %f72, %f72, %f65;\n",
    "    setp.gt.f32 %p6, %f72, 0f3F800000; @!%p6 bra IF_PQ_OETF;\n",
    "    sub.f32 %f73, 0f3F800000, %f66; max.f32 %f73, %f73, 0f00000000;\n",
    "    sub.f32 %f74, %f72, %f66; max.f32 %f74, %f74, 0f358637BD; div.rn.f32 %f73, %f73, %f74;\n",
    "    sub.f32 %f63, %f63, %f66; fma.rn.f32 %f63, %f63, %f73, %f66;\n",
    "    sub.f32 %f64, %f64, %f66; fma.rn.f32 %f64, %f64, %f73, %f66;\n",
    "    sub.f32 %f65, %f65, %f66; fma.rn.f32 %f65, %f65, %f73, %f66;\n",
    "IF_PQ_OETF:\n",
    "    max.f32 %f63, %f63, 0f00000000; min.f32 %f63, %f63, 0f3F800000;\n",
    "    max.f32 %f64, %f64, 0f00000000; min.f32 %f64, %f64, 0f3F800000;\n",
    "    max.f32 %f65, %f65, 0f00000000; min.f32 %f65, %f65, 0f3F800000;\n",
    "    setp.le.f32 %p6, %f63, 0f33D6BF95; max.f32 %f75, %f63, 0f33D6BF95; lg2.approx.f32 %f75, %f75; mul.f32 %f75, %f75, 0f3E232000; ex2.approx.f32 %f75, %f75;\n",
    "    fma.rn.f32 %f76, %f75, 0f4196D000, 0f3F560000; fma.rn.f32 %f77, %f75, 0f41958000, 0f3F800000; div.rn.f32 %f76, %f76, %f77;\n",
    "    max.f32 %f76, %f76, 0f33D6BF95; lg2.approx.f32 %f76, %f76; mul.f32 %f76, %f76, 0f429DB000; ex2.approx.f32 %f76, %f76; selp.f32 %f20, 0f00000000, %f76, %p6;\n",
    "    setp.le.f32 %p6, %f64, 0f33D6BF95; max.f32 %f75, %f64, 0f33D6BF95; lg2.approx.f32 %f75, %f75; mul.f32 %f75, %f75, 0f3E232000; ex2.approx.f32 %f75, %f75;\n",
    "    fma.rn.f32 %f76, %f75, 0f4196D000, 0f3F560000; fma.rn.f32 %f77, %f75, 0f41958000, 0f3F800000; div.rn.f32 %f76, %f76, %f77;\n",
    "    max.f32 %f76, %f76, 0f33D6BF95; lg2.approx.f32 %f76, %f76; mul.f32 %f76, %f76, 0f429DB000; ex2.approx.f32 %f76, %f76; selp.f32 %f21, 0f00000000, %f76, %p6;\n",
    "    setp.le.f32 %p6, %f65, 0f33D6BF95; max.f32 %f75, %f65, 0f33D6BF95; lg2.approx.f32 %f75, %f75; mul.f32 %f75, %f75, 0f3E232000; ex2.approx.f32 %f75, %f75;\n",
    "    fma.rn.f32 %f76, %f75, 0f4196D000, 0f3F560000; fma.rn.f32 %f77, %f75, 0f41958000, 0f3F800000; div.rn.f32 %f76, %f76, %f77;\n",
    "    max.f32 %f76, %f76, 0f33D6BF95; lg2.approx.f32 %f76, %f76; mul.f32 %f76, %f76, 0f429DB000; ex2.approx.f32 %f76, %f76; selp.f32 %f22, 0f00000000, %f76, %p6;\n",
    "    bra IF_WRITE_BE;\n",
    "IF_HLG:\n",
    "    max.f32 %f70, %f1, 0f434B0000; div.rn.f32 %f69, %f69, %f70;\n",
    "    mul.f32 %f63, %f63, %f69; mul.f32 %f64, %f64, %f69; mul.f32 %f65, %f65, %f69;\n",
    "    mul.f32 %f66, %f63, 0f3E86809D; fma.rn.f32 %f66, %f64, 0f3F2D9168, %f66; fma.rn.f32 %f66, %f65, 0f3D72E48F, %f66;\n",
    "    mul.f32 %f70, %f68, %f4;\n",
    "    sub.f32 %f71, %f66, %f63; fma.rn.f32 %f63, %f71, %f70, %f63;\n",
    "    sub.f32 %f71, %f66, %f64; fma.rn.f32 %f64, %f71, %f70, %f64;\n",
    "    sub.f32 %f71, %f66, %f65; fma.rn.f32 %f65, %f71, %f70, %f65;\n",
    "    max.f32 %f63, %f63, 0f00000000; min.f32 %f63, %f63, 0f3F800000;\n",
    "    max.f32 %f64, %f64, 0f00000000; min.f32 %f64, %f64, 0f3F800000;\n",
    "    max.f32 %f65, %f65, 0f00000000; min.f32 %f65, %f65, 0f3F800000;\n",
    "    mul.f32 %f75, %f63, 0f40400000; sqrt.approx.f32 %f75, %f75;\n",
    "    fma.rn.f32 %f76, %f63, 0f41400000, 0fBE91C020; max.f32 %f76, %f76, 0f33D6BF95; lg2.approx.f32 %f76, %f76; fma.rn.f32 %f76, %f76, 0f3DFDDD65, 0f3F0F564F;\n",
    "    setp.le.f32 %p6, %f63, 0f3DAAAAAB; selp.f32 %f20, %f75, %f76, %p6;\n",
    "    mul.f32 %f75, %f64, 0f40400000; sqrt.approx.f32 %f75, %f75;\n",
    "    fma.rn.f32 %f76, %f64, 0f41400000, 0fBE91C020; max.f32 %f76, %f76, 0f33D6BF95; lg2.approx.f32 %f76, %f76; fma.rn.f32 %f76, %f76, 0f3DFDDD65, 0f3F0F564F;\n",
    "    setp.le.f32 %p6, %f64, 0f3DAAAAAB; selp.f32 %f21, %f75, %f76, %p6;\n",
    "    mul.f32 %f75, %f65, 0f40400000; sqrt.approx.f32 %f75, %f75;\n",
    "    fma.rn.f32 %f76, %f65, 0f41400000, 0fBE91C020; max.f32 %f76, %f76, 0f33D6BF95; lg2.approx.f32 %f76, %f76; fma.rn.f32 %f76, %f76, 0f3DFDDD65, 0f3F0F564F;\n",
    "    setp.le.f32 %p6, %f65, 0f3DAAAAAB; selp.f32 %f22, %f75, %f76, %p6;\n",
    "IF_WRITE_BE:\n",
    "    max.f32 %f78, %f20, %f21; max.f32 %f78, %f78, %f22;\n",
    "    setp.gt.f32 %p6, %f78, 0f3727C5AC; selp.f32 %f55, %f55, 0f00000000, %p6; // preserve exact OLED black\n",
    "    max.f32 %f20, %f20, 0f00000000; min.f32 %f20, %f20, 0f3F800000; fma.rn.f32 %f20, %f20, 0f477FFF00, %f55;\n",
    "    max.f32 %f21, %f21, 0f00000000; min.f32 %f21, %f21, 0f3F800000; fma.rn.f32 %f21, %f21, 0f477FFF00, %f55;\n",
    "    max.f32 %f22, %f22, 0f00000000; min.f32 %f22, %f22, 0f3F800000; fma.rn.f32 %f22, %f22, 0f477FFF00, %f55;\n",
    "    max.f32 %f20, %f20, 0f00000000; min.f32 %f20, %f20, 0f477FFF00;\n",
    "    max.f32 %f21, %f21, 0f00000000; min.f32 %f21, %f21, 0f477FFF00;\n",
    "    max.f32 %f22, %f22, 0f00000000; min.f32 %f22, %f22, 0f477FFF00;\n",
    "    cvt.rni.u32.f32 %r40, %f20; cvt.rni.u32.f32 %r41, %f21; cvt.rni.u32.f32 %r42, %f22;\n",
    "    shr.u32 %r43, %r40, 8; shl.b32 %r40, %r40, 8; or.b32 %r40, %r40, %r43;\n",
    "    shr.u32 %r43, %r41, 8; shl.b32 %r41, %r41, 8; or.b32 %r41, %r41, %r43;\n",
    "    shr.u32 %r43, %r42, 8; shl.b32 %r42, %r42, 8; or.b32 %r42, %r42, %r43;\n",
    "    add.u64 %rd10, %rd3, %rd4;\n",
    "    st.global.u16 [%rd10], %r40; st.global.u16 [%rd10+2], %r41; st.global.u16 [%rd10+4], %r42;\n",
    "IF_END:\n",
    "    ret;\n",
    "}\n\0",
);

/// Zero-copy D3D11 `R10G10B10A2` -> CUDA `D4` geometric self-ensemble accumulator (`S^3` conformal).
pub struct ImgVsrD4Cuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_accum: usize,
    fn_fin: usize,
    d_r10: u64,
    d_ref_r10: u64,
    d_acc_rgb: u64,
    d_wsum: u64,
    d_out_rgb16: u64,
    dw: usize,
    dh: usize,
    cu_d3d_res: Option<usize>,
}

impl ImgVsrD4Cuda {
    pub fn try_init(dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_img_vsr_d4(dw, dh)
    }

    fn try_init_img_vsr_d4(dw: usize, dh: usize) -> Option<Self> {
        let (dw, dh) = (dw.max(16), dh.max(16));
        let px = dw * dh;
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_IMG_VSR_FUSE_PTX.as_bytes()).ok()?;
        let fn_accum = rt.get_fn(module, b"hc_img_r10_accum_d4_s3\0").ok()?;
        let fn_fin = rt.get_fn(module, b"hc_img_accum_to_rgb16\0").ok()?;
        let d_r10 = rt.alloc_u64(px * 4).ok()?;
        let d_ref_r10 = rt.alloc_u64(px * 4).ok()?;
        let d_acc_rgb = rt.alloc_u64(px * 12).ok()?;
        let d_wsum = rt.alloc_u64(px * 4).ok()?;
        let d_out_rgb16 = rt.alloc_u64(px * 6).ok()?;
        Some(Self {
            rt, module, fn_accum, fn_fin,
            d_r10, d_ref_r10, d_acc_rgb, d_wsum, d_out_rgb16,
            dw, dh, cu_d3d_res: None,
        })
    }

    /// Registers a `D3D11_USAGE_DEFAULT` `R10G10B10A2` texture for zero-copy VRAM->CUDA transfers.
    ///
    /// # Safety
    /// `d3d11_tex` must remain valid until `unregister_d3d11_output()` is called.
    pub unsafe fn register_d3d11_output(&mut self, d3d11_tex: *mut c_void) -> bool {
        self.register_d3d11_img_output(d3d11_tex)
    }

    unsafe fn register_d3d11_img_output(&mut self, d3d11_tex: *mut c_void) -> bool {
        self.unregister_d3d11_output();
        match self.rt.d3d11_register_resource(d3d11_tex) {
            Ok(res) => {
                self.cu_d3d_res = Some(res);
                true
            }
            Err(_) => false,
        }
    }

    pub fn unregister_d3d11_output(&mut self) {
        if let Some(res) = self.cu_d3d_res.take() {
            self.rt.d3d11_unregister_resource(res);
        }
    }

    fn launch_accum(&self, view_id: u32, is_first: bool) -> Result<(), String> {
        let (mut pr, mut pref, mut pacc, mut pw) = (self.d_r10, self.d_ref_r10, self.d_acc_rgb, self.d_wsum);
        let (mut dw_u, mut dh_u, mut vid, mut first_u) = (self.dw as u32, self.dh as u32, view_id, u32::from(is_first));
        let mut params: [*mut c_void; 8] = [
            &mut pr as *mut _ as *mut c_void,
            &mut pref as *mut _ as *mut c_void,
            &mut pacc as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut vid as *mut _ as *mut c_void,
            &mut first_u as *mut _ as *mut c_void,
        ];
        let grid = [dw_u.div_ceil(16), dh_u.div_ceil(16), 1];
        // SAFETY: Exact 8-arg PTX signature matching buffer allocations.
        unsafe {
            self.rt.launch_kernel(self.fn_accum, grid, [16, 16, 1], 0, &mut params)?;
        }
        self.rt.sync()
    }

    pub fn ingest_and_accum_d3d11(&self, view_id: u32, is_first: bool) -> Result<(), String> {
        let cu_res = self.cu_d3d_res.ok_or_else(|| "d3d11 output not registered".to_string())?;
        self.rt.d3d11_copy_subresource_to_dev(cu_res, self.d_r10, self.dw * 4, self.dh)?;
        self.launch_accum(view_id, is_first)
    }

    pub fn ingest_and_accum_host_r10(&self, r10: &[u8], view_id: u32, is_first: bool) -> Result<(), String> {
        let need = self.dw * self.dh * 4;
        if r10.len() < need {
            return Err("ingest_and_accum_host_r10 buffer too small".to_string());
        }
        self.rt.htod_slice(self.d_r10, &r10[..need])?;
        self.launch_accum(view_id, is_first)
    }

    pub fn finalize_rgb16(&self, out_rgb16: &mut [u16]) -> Result<(), String> {
        let px = self.dw * self.dh;
        if out_rgb16.len() < px * 3 {
            return Err("finalize_rgb16 buffer too small".to_string());
        }
        let (mut pacc, mut pw, mut pout) = (self.d_acc_rgb, self.d_wsum, self.d_out_rgb16);
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let mut params: [*mut c_void; 5] = [
            &mut pacc as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
        ];
        let grid = [dw_u.div_ceil(16), dh_u.div_ceil(16), 1];
        // SAFETY: Exact 5-arg PTX signature matching buffer allocations.
        unsafe {
            self.rt.launch_kernel(self.fn_fin, grid, [16, 16, 1], 0, &mut params)?;
        }
        self.rt.sync()?;
        let raw_bytes = px * 6;
        // SAFETY: `out_rgb16` has at least `px * 3` `u16` elements (`px * 6` contiguous initialized bytes).
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_rgb16.as_mut_ptr() as *mut u8, raw_bytes) };
        self.rt.dtoh_slice(out_bytes, self.d_out_rgb16)
    }
}

impl Drop for ImgVsrD4Cuda {
    fn drop(&mut self) {
        self.unregister_d3d11_output();
        for p in [self.d_r10, self.d_ref_r10, self.d_acc_rgb, self.d_wsum, self.d_out_rgb16] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// Parameters for `hc_img_gpu_stats_and_fuse_hdr48be` (pure leaf struct).
#[derive(Clone, Copy, Debug)]
pub struct ImgHdr16FuseParams {
    pub peak_nits: f32,
    pub knee_start: f32,
    pub knee_inv_w: f32,
    pub sat_roll: f32,
    pub hdr_kind: u32, // 0 = PQ, 1 = HLG, 2 = SDR sRGB16
    pub chroma_444_str: f32,
    pub hybrid_str: f32,
    pub gain_rgb: [f32; 3],
    pub contrast_rgb: [f32; 3],
    pub mean_rgb: [f32; 3],
}

/// Uploads `neural_rgb16` to GPU, computes 768-sample RGB sums + 64-bin luminance histogram,
/// lets the caller derive `(ImgHdr16FuseParams)` via `asinh` lock + `SceneOptController`,
/// then runs fused Hybrid Real-ESRGAN + Full-4:4:4 Luma-Guided Chroma + 16-bit HDR Mastering
/// (`rgb48be`) on GPU in a single VRAM residency.
#[allow(clippy::too_many_arguments)]
pub fn hc_img_gpu_stats_and_fuse_hdr48be<F>(
    neural_rgb16: &[u16],
    src_rgb24: Option<&[u8]>,
    sw: usize,
    sh: usize,
    esr_rgb24: Option<&[u8]>,
    ew: usize,
    eh: usize,
    dw: usize,
    dh: usize,
    dst_rgb48be: &mut [u8],
    build_params: F,
) -> Result<([f32; 6], [u32; 64]), String>
where
    F: FnOnce(&[f32; 6], &[u32; 64]) -> ImgHdr16FuseParams,
{
    let px = dw * dh;
    if neural_rgb16.len() < px * 3 || dst_rgb48be.len() < px * 6 {
        return Err("hc_img_gpu_stats_and_fuse_hdr48be buffer too small".to_string());
    }
    let rt = CudaMiniRuntime::new()?;
    let module = rt.load_ptx_module(HC_IMG_VSR_FUSE_PTX.as_bytes())?;
    let fn_stats = rt.get_fn(module, b"hc_img_rgb16_stats_hist64\0")?;
    let fn_fuse = rt.get_fn(module, b"hc_img_fuse_rgb16_444_hdr48be\0")?;

    let d_n16 = rt.alloc_u64(px * 6)?;
    let d_sums = rt.alloc_u64(24)?;
    let d_hist = rt.alloc_u64(256)?;
    let d_dst = rt.alloc_u64(px * 6)?;
    let d_src = if let Some(s) = src_rgb24 {
        let len = sw * sh * 3;
        if s.len() >= len && len > 0 {
            let p = rt.alloc_u64(len).unwrap_or(0);
            if p != 0 && rt.htod_slice(p, &s[..len]).is_err() {
                rt.free(p);
                0
            } else {
                p
            }
        } else {
            0
        }
    } else {
        0
    };
    let d_esr = if let Some(e) = esr_rgb24 {
        let len = ew * eh * 3;
        if e.len() >= len && len > 0 {
            let p = rt.alloc_u64(len).unwrap_or(0);
            if p != 0 && rt.htod_slice(p, &e[..len]).is_err() {
                rt.free(p);
                0
            } else {
                p
            }
        } else {
            0
        }
    } else {
        0
    };

    let res = (|| -> Result<([f32; 6], [u32; 64]), String> {
        // SAFETY: `neural_rgb16` has at least `px * 3` `u16` elements (`px * 6` contiguous readable bytes).
        let n_bytes = unsafe { std::slice::from_raw_parts(neural_rgb16.as_ptr() as *const u8, px * 6) };
        rt.htod_slice(d_n16, n_bytes)?;

        let (mut p_n, mut p_s, mut p_h) = (d_n16, d_sums, d_hist);
        let (mut dw_u, mut dh_u) = (dw as u32, dh as u32);
        let mut ps: [*mut c_void; 5] = [
            &mut p_n as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Exact 5-arg PTX signature; d_sums=24B, d_hist=256B.
        unsafe {
            rt.launch_kernel(fn_stats, [1, 1, 1], [32, 24, 1], 0, &mut ps)?;
        }
        rt.sync()?;
        let mut rs = [0u8; 24];
        let mut rh = [0u8; 256];
        rt.dtoh_slice(&mut rs, d_sums)?;
        rt.dtoh_slice(&mut rh, d_hist)?;
        let mut sums = [0.0f32; 6];
        for i in 0..6 {
            sums[i] = f32::from_le_bytes([rs[i * 4], rs[i * 4 + 1], rs[i * 4 + 2], rs[i * 4 + 3]]);
        }
        let mut hist = [0u32; 64];
        for i in 0..64 {
            hist[i] = u32::from_le_bytes([rh[i * 4], rh[i * 4 + 1], rh[i * 4 + 2], rh[i * 4 + 3]]);
        }

        let fp = build_params(&sums, &hist);
        let (mut p_src, mut p_esr, mut p_dst) = (d_src, d_esr, d_dst);
        let (mut sw_u, mut sh_u, mut ew_u, mut eh_u) = (sw as u32, sh as u32, ew as u32, eh as u32);
        let (mut pk, mut ks, mut kiw, mut sr) = (fp.peak_nits, fp.knee_start, fp.knee_inv_w, fp.sat_roll);
        let mut hk = fp.hdr_kind;
        let (mut c444, mut hyb) = (fp.chroma_444_str, fp.hybrid_str);
        let (mut gr, mut gg, mut gb) = (fp.gain_rgb[0], fp.gain_rgb[1], fp.gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (fp.contrast_rgb[0], fp.contrast_rgb[1], fp.contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (fp.mean_rgb[0], fp.mean_rgb[1], fp.mean_rgb[2]);
        let mut pf: [*mut c_void; 26] = [
            &mut p_n as *mut _ as *mut c_void,
            &mut p_src as *mut _ as *mut c_void,
            &mut p_esr as *mut _ as *mut c_void,
            &mut p_dst as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut ew_u as *mut _ as *mut c_void,
            &mut eh_u as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut kiw as *mut _ as *mut c_void,
            &mut sr as *mut _ as *mut c_void,
            &mut hk as *mut _ as *mut c_void,
            &mut c444 as *mut _ as *mut c_void,
            &mut hyb as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
        ];
        let grid = [dw_u.div_ceil(16), dh_u.div_ceil(16), 1];
        // SAFETY: Exact 26-arg PTX signature matching buffer allocations.
        unsafe {
            rt.launch_kernel(fn_fuse, grid, [16, 16, 1], 0, &mut pf)?;
        }
        rt.sync()?;
        rt.dtoh_slice(&mut dst_rgb48be[..px * 6], d_dst)?;
        Ok((sums, hist))
    })();

    if d_esr != 0 { rt.free(d_esr); }
    if d_src != 0 { rt.free(d_src); }
    for p in [d_dst, d_hist, d_sums, d_n16] { rt.free(p); }
    rt.unload_module(module);
    res
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn img_vsr_d4_s3_and_hdr16_444_fusion_gpu_parity() {
        let (dw, dh) = (32usize, 16usize);
        let Some(d4) = ImgVsrD4Cuda::try_init(dw, dh) else {
            return;
        };
        let pack_r10 = |r: u32, g: u32, b: u32| -> [u8; 4] {
            ((r & 1023) | ((g & 1023) << 10) | ((b & 1023) << 20) | (3u32 << 30)).to_le_bytes()
        };
        // 4 vertical swatches: black, saturated red (230,26,26), diffuse white, mid gray
        let cols: [[u8; 4]; 4] = [
            pack_r10(0, 0, 0),
            pack_r10(923, 104, 104),
            pack_r10(1023, 1023, 1023),
            pack_r10(512, 512, 512),
        ];
        let mut r10_0 = vec![0u8; dw * dh * 4];
        for y in 0..dh {
            for x in 0..dw {
                r10_0[(y * dw + x) * 4..(y * dw + x) * 4 + 4].copy_from_slice(&cols[x / 8]);
            }
        }
        // Build flipped views corresponding to view_id 1 (H-flip), 2 (V-flip), 3 (180 rot)
        for vid in 0..4u32 {
            let mut rv = vec![0u8; dw * dh * 4];
            for y in 0..dh {
                for x in 0..dw {
                    let sx = if (vid & 1) != 0 { dw - 1 - x } else { x };
                    let sy = if (vid & 2) != 0 { dh - 1 - y } else { y };
                    rv[(y * dw + x) * 4..(y * dw + x) * 4 + 4]
                        .copy_from_slice(&r10_0[(sy * dw + sx) * 4..(sy * dw + sx) * 4 + 4]);
                }
            }
            d4.ingest_and_accum_host_r10(&rv, vid, vid == 0).expect("d4 accum");
        }
        let mut rgb16 = vec![0u16; dw * dh * 3];
        d4.finalize_rgb16(&mut rgb16).expect("d4 finalize");
        // Verify swatch 0 (black), swatch 1 (red), swatch 2 (white)
        let px_r16 = |x: usize| [rgb16[x * 3], rgb16[x * 3 + 1], rgb16[x * 3 + 2]];
        assert_eq!(px_r16(2), [0, 0, 0], "d4 black must be exact zero");
        assert!(px_r16(12)[0] > 58000 && px_r16(12)[1] < 8000, "d4 red mismatch {:?}", px_r16(12));
        assert!(px_r16(20)[0] >= 65530, "d4 white mismatch {:?}", px_r16(20));

        // Feed rgb16 + matching RGB24 source into hc_img_gpu_stats_and_fuse_hdr48be (PQ, HLG, SDR16)
        let src_cols: [[u8; 3]; 4] = [[0, 0, 0], [230, 26, 26], [255, 255, 255], [128, 128, 128]];
        let mut src24 = vec![0u8; dw * dh * 3];
        for y in 0..dh {
            for x in 0..dw {
                src24[(y * dw + x) * 3..(y * dw + x) * 3 + 3].copy_from_slice(&src_cols[x / 8]);
            }
        }
        let mut dst_pq = vec![0u8; dw * dh * 6];
        let (_sums, hist) = hc_img_gpu_stats_and_fuse_hdr48be(
            &rgb16, Some(&src24), dw, dh, Some(&src24), dw, dh, dw, dh, &mut dst_pq,
            |_s, _h| ImgHdr16FuseParams {
                peak_nits: 1000.0, knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14,
                hdr_kind: 0, chroma_444_str: 1.0, hybrid_str: 0.35,
                gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0], mean_rgb: [0.5, 0.5, 0.5],
            },
        ).expect("fuse pq");
        assert_eq!(hist.iter().sum::<u32>(), 768, "img hist64 sum must be 768");
        let read_be = |buf: &[u8], x: usize| -> [u16; 3] {
            let o = (dh / 2 * dw + x) * 6;
            [
                u16::from_be_bytes([buf[o], buf[o + 1]]),
                u16::from_be_bytes([buf[o + 2], buf[o + 3]]),
                u16::from_be_bytes([buf[o + 4], buf[o + 5]]),
            ]
        };
        assert_eq!(read_be(&dst_pq, 2), [0, 0, 0], "PQ OLED black must be exact zero");
        let red_pq = read_be(&dst_pq, 12);
        // Exact ST.2084 BT.2020 PQ for sRGB (230,26,26) @ 203 nit diffuse white: ~[33400, 21040, 15945]
        assert!(
            (32000..=36500).contains(&red_pq[0])
                && (19000..=23000).contains(&red_pq[1])
                && (14000..=18000).contains(&red_pq[2]),
            "PQ red out of ST.2084 BT.2020 range: {:?}",
            red_pq
        );
        let wht_pq = read_be(&dst_pq, 20);
        assert!(wht_pq[0] > 45000 && (wht_pq[0] as i32 - wht_pq[2] as i32).abs() <= 4, "PQ white bad: {:?}", wht_pq);

        let mut dst_hlg = vec![0u8; dw * dh * 6];
        let _ = hc_img_gpu_stats_and_fuse_hdr48be(
            &rgb16, Some(&src24), dw, dh, None, 0, 0, dw, dh, &mut dst_hlg,
            |_s, _h| ImgHdr16FuseParams {
                peak_nits: 1000.0, knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14,
                hdr_kind: 1, chroma_444_str: 1.0, hybrid_str: 0.0,
                gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0], mean_rgb: [0.5, 0.5, 0.5],
            },
        ).expect("fuse hlg");
        assert_eq!(read_be(&dst_hlg, 2), [0, 0, 0]);
        assert!(read_be(&dst_hlg, 20)[0] > 60000);

        let mut dst_sdr = vec![0u8; dw * dh * 6];
        let _ = hc_img_gpu_stats_and_fuse_hdr48be(
            &rgb16, Some(&src24), dw, dh, None, 0, 0, dw, dh, &mut dst_sdr,
            |_s, _h| ImgHdr16FuseParams {
                peak_nits: 1000.0, knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.0,
                hdr_kind: 2, chroma_444_str: 1.0, hybrid_str: 0.0,
                gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0], mean_rgb: [0.5, 0.5, 0.5],
            },
        ).expect("fuse sdr");
        assert_eq!(read_be(&dst_sdr, 2), [0, 0, 0]);
        assert!(read_be(&dst_sdr, 12)[0] > 55000);
        println!(
            "IMG_VSR_FUSE_PTX_OK|hist=768|pq_red={:?}|pq_white={:?}|hlg_white={:?}",
            red_pq, wht_pq, read_be(&dst_hlg, 20)
        );
    }
}

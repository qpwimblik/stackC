//! Split VSR & Real-ESRGAN 4K 10-bit P010 CUDA PTX kernels and runners.
//!
//! Leaf module (`fan_out = 1` -> `stackc::hf_tspline_cuda`, `cycles = 0`, zero `.unwrap()` outside `#[cfg(test)]`).

use std::ffi::c_void;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

/// Split CUDA PTX module containing Real-ESRGAN 4x and RTX VSR R10G10B10A2 -> 4K P010LE kernels.
pub const HC_VSR_ESRGAN_4K_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_70\n",
    ".address_size 64\n\n",
    "// Stage E2: Fused Real-ESRGAN 4x RGB -> 4K 10-bit P010LE (BT.2087+PQ / Rec.709 SDR)\n",
    ".visible .entry hc_esrgan_rgb4x_to_p010_4k(\n",
    "    .param .u64 p_rgb_prev,\n",
    "    .param .u64 p_rgb_cur,\n",
    "    .param .u64 p_out_y,\n",
    "    .param .u64 p_out_uv,\n",
    "    .param .u32 p_ew,\n",
    "    .param .u32 p_eh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_temp_str,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .u32 p_hdr_en,\n",
    "    .param .f32 p_gr,\n",
    "    .param .f32 p_gg,\n",
    "    .param .f32 p_gb,\n",
    "    .param .f32 p_cr,\n",
    "    .param .f32 p_cg,\n",
    "    .param .f32 p_cb,\n",
    "    .param .f32 p_mr,\n",
    "    .param .f32 p_mg,\n",
    "    .param .f32 p_mb,\n",
    "    .param .u32 p_frame_idx\n",
    ")\n{\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<44>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<64>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    shr.u32 %r15, %r9, 1; shr.u32 %r16, %r10, 1;\n",
    "    setp.ge.u32 %p1, %r4, %r15; setp.ge.u32 %p2, %r8, %r16; or.pred %p3, %p1, %p2; @%p3 bra ESR_DONE;\n",
    "    ld.param.u64 %rd0, [p_rgb_prev]; ld.param.u64 %rd1, [p_rgb_cur];\n",
    "    ld.param.u64 %rd2, [p_out_y]; ld.param.u64 %rd3, [p_out_uv];\n",
    "    ld.param.u32 %r11, [p_ew]; ld.param.u32 %r12, [p_eh];\n",
    "    ld.param.f32 %f1, [p_alpha]; ld.param.f32 %f2, [p_temp_str];\n",
    "    ld.param.f32 %f3, [p_peak_nits]; ld.param.u32 %r13, [p_hdr_en];\n",
    "    ld.param.f32 %f4, [p_gr]; ld.param.f32 %f5, [p_gg]; ld.param.f32 %f6, [p_gb];\n",
    "    ld.param.f32 %f7, [p_cr]; ld.param.f32 %f8, [p_cg]; ld.param.f32 %f9, [p_cb];\n",
    "    ld.param.f32 %f10, [p_mr]; ld.param.f32 %f11, [p_mg]; ld.param.f32 %f12, [p_mb];\n",
    "    ld.param.u32 %r14, [p_frame_idx];\n",
    "    add.f32 %f13, %f3, 0fC34B0000; max.f32 %f13, %f13, 0f00000000;\n",
    "    add.u32 %r17, %r11, 0xffffffff; add.u32 %r18, %r12, 0xffffffff;\n",
    "    shl.b32 %r19, %r4, 1; shl.b32 %r20, %r8, 1;\n",
    "    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;\n",
    "    setp.ne.u64 %p4, %rd0, 0;\n",
    "    setp.gt.f32 %p5, %f1, 0f3A83126F;\n",
    "    setp.lt.f32 %p6, %f1, 0f3F7FBE77;\n",
    "    and.pred %p5, %p5, %p6;\n",
    "    and.pred %p5, %p5, %p4;\n",
    "    setp.gt.f32 %p6, %f2, 0f3A83126F;\n",
    "    and.pred %p6, %p6, %p4;\n",
    "    or.pred %p7, %p5, %p6;\n",
    "    mov.u32 %r21, 0;\n",
    "ESR_QUAD:\n",
    "    and.b32 %r22, %r21, 1; add.u32 %r22, %r19, %r22;\n",
    "    shr.u32 %r23, %r21, 1; add.u32 %r23, %r20, %r23;\n",
    "    // Center-aligned bilinear coords into [ew x eh] RGB24\n",
    "    cvt.rn.f32.u32 %f16, %r22; add.f32 %f16, %f16, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f17, %r11; cvt.rn.f32.u32 %f18, %r9;\n",
    "    mul.f32 %f16, %f16, %f17; div.rn.f32 %f16, %f16, %f18; add.f32 %f16, %f16, 0fBF000000; max.f32 %f16, %f16, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f17, %r23; add.f32 %f17, %f17, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f18, %r12; cvt.rn.f32.u32 %f19, %r10;\n",
    "    mul.f32 %f17, %f17, %f18; div.rn.f32 %f17, %f17, %f19; add.f32 %f17, %f17, 0fBF000000; max.f32 %f17, %f17, 0f00000000;\n",
    "    cvt.rzi.u32.f32 %r24, %f16; min.u32 %r24, %r24, %r17;\n",
    "    cvt.rzi.u32.f32 %r25, %f17; min.u32 %r25, %r25, %r18;\n",
    "    add.u32 %r26, %r24, 1; min.u32 %r26, %r26, %r17;\n",
    "    add.u32 %r27, %r25, 1; min.u32 %r27, %r27, %r18;\n",
    "    cvt.rn.f32.u32 %f18, %r24; sub.f32 %f18, %f16, %f18; max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f19, %r25; sub.f32 %f19, %f17, %f19; max.f32 %f19, %f19, 0f00000000; min.f32 %f19, %f19, 0f3F800000;\n",
    "    sub.f32 %f20, 0f3F800000, %f18; sub.f32 %f21, 0f3F800000, %f19;\n",
    "    mul.f32 %f22, %f20, %f21; mul.f32 %f23, %f18, %f21; mul.f32 %f24, %f20, %f19; mul.f32 %f25, %f18, %f19;\n",
    "    // Byte offsets for 4 corners (x + y * ew) * 3\n",
    "    mad.lo.u32 %r28, %r25, %r11, %r24; mul.lo.u32 %r28, %r28, 3; cvt.u64.u32 %rd4, %r28;\n",
    "    mad.lo.u32 %r29, %r25, %r11, %r26; mul.lo.u32 %r29, %r29, 3; cvt.u64.u32 %rd5, %r29;\n",
    "    mad.lo.u32 %r30, %r27, %r11, %r24; mul.lo.u32 %r30, %r30, 3; cvt.u64.u32 %rd6, %r30;\n",
    "    mad.lo.u32 %r31, %r27, %r11, %r26; mul.lo.u32 %r31, %r31, 3; cvt.u64.u32 %rd7, %r31;\n",
    "    // Sample current RGB [0..255]\n",
    "    add.u64 %rd8, %rd1, %rd4; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f26, %r32; mul.f32 %f26, %f26, %f22;\n",
    "    cvt.rn.f32.u32 %f27, %r33; mul.f32 %f27, %f27, %f22;\n",
    "    cvt.rn.f32.u32 %f28, %r34; mul.f32 %f28, %f28, %f22;\n",
    "    add.u64 %rd8, %rd1, %rd5; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f29, %r32; fma.rn.f32 %f26, %f29, %f23, %f26;\n",
    "    cvt.rn.f32.u32 %f29, %r33; fma.rn.f32 %f27, %f29, %f23, %f27;\n",
    "    cvt.rn.f32.u32 %f29, %r34; fma.rn.f32 %f28, %f29, %f23, %f28;\n",
    "    add.u64 %rd8, %rd1, %rd6; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f29, %r32; fma.rn.f32 %f26, %f29, %f24, %f26;\n",
    "    cvt.rn.f32.u32 %f29, %r33; fma.rn.f32 %f27, %f29, %f24, %f27;\n",
    "    cvt.rn.f32.u32 %f29, %r34; fma.rn.f32 %f28, %f29, %f24, %f28;\n",
    "    add.u64 %rd8, %rd1, %rd7; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f29, %r32; fma.rn.f32 %f26, %f29, %f25, %f26;\n",
    "    cvt.rn.f32.u32 %f29, %r33; fma.rn.f32 %f27, %f29, %f25, %f27;\n",
    "    cvt.rn.f32.u32 %f29, %r34; fma.rn.f32 %f28, %f29, %f25, %f28;\n",
    "    @!%p7 bra ESR_SKIP_PREV;\n",
    "    // Sample previous RGB [0..255]\n",
    "    add.u64 %rd8, %rd0, %rd4; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f30, %r32; mul.f32 %f30, %f30, %f22;\n",
    "    cvt.rn.f32.u32 %f31, %r33; mul.f32 %f31, %f31, %f22;\n",
    "    cvt.rn.f32.u32 %f32, %r34; mul.f32 %f32, %f32, %f22;\n",
    "    add.u64 %rd8, %rd0, %rd5; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f29, %r32; fma.rn.f32 %f30, %f29, %f23, %f30;\n",
    "    cvt.rn.f32.u32 %f29, %r33; fma.rn.f32 %f31, %f29, %f23, %f31;\n",
    "    cvt.rn.f32.u32 %f29, %r34; fma.rn.f32 %f32, %f29, %f23, %f32;\n",
    "    add.u64 %rd8, %rd0, %rd6; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f29, %r32; fma.rn.f32 %f30, %f29, %f24, %f30;\n",
    "    cvt.rn.f32.u32 %f29, %r33; fma.rn.f32 %f31, %f29, %f24, %f31;\n",
    "    cvt.rn.f32.u32 %f29, %r34; fma.rn.f32 %f32, %f29, %f24, %f32;\n",
    "    add.u64 %rd8, %rd0, %rd7; ld.global.nc.u8 %r32, [%rd8]; ld.global.nc.u8 %r33, [%rd8+1]; ld.global.nc.u8 %r34, [%rd8+2];\n",
    "    cvt.rn.f32.u32 %f29, %r32; fma.rn.f32 %f30, %f29, %f25, %f30;\n",
    "    cvt.rn.f32.u32 %f29, %r33; fma.rn.f32 %f31, %f29, %f25, %f31;\n",
    "    cvt.rn.f32.u32 %f29, %r34; fma.rn.f32 %f32, %f29, %f25, %f32;\n",
    "    // Cadence lerp (if 0.001 < alpha < 0.999) else motion-gated temporal de-boil\n",
    "    @%p5 bra ESR_CADENCE;\n",
    "    sub.f32 %f33, %f26, %f30; abs.f32 %f33, %f33;\n",
    "    sub.f32 %f34, %f27, %f31; abs.f32 %f34, %f34;\n",
    "    sub.f32 %f35, %f28, %f32; abs.f32 %f35, %f35;\n",
    "    add.f32 %f33, %f33, %f34; add.f32 %f33, %f33, %f35; mul.f32 %f33, %f33, 0f3EAAAAAB;\n",
    "    sub.f32 %f34, 0f41900000, %f33; mul.f32 %f34, %f34, 0f3D638E39;\n",
    "    max.f32 %f34, %f34, 0f00000000; min.f32 %f34, %f34, 0f3F800000;\n",
    "    mul.f32 %f34, %f34, %f2;\n",
    "    sub.f32 %f33, %f30, %f26; fma.rn.f32 %f26, %f33, %f34, %f26;\n",
    "    sub.f32 %f33, %f31, %f27; fma.rn.f32 %f27, %f33, %f34, %f27;\n",
    "    sub.f32 %f33, %f32, %f28; fma.rn.f32 %f28, %f33, %f34, %f28;\n",
    "    bra ESR_SKIP_PREV;\n",
    "ESR_CADENCE:\n",
    "    sub.f32 %f33, %f26, %f30; fma.rn.f32 %f26, %f33, %f1, %f30;\n",
    "    sub.f32 %f33, %f27, %f31; fma.rn.f32 %f27, %f33, %f1, %f31;\n",
    "    sub.f32 %f33, %f28, %f32; fma.rn.f32 %f28, %f33, %f1, %f32;\n",
    "ESR_SKIP_PREV:\n",
    "    // Normalize to [0..1] + color/exposure lock\n",
    "    mul.f32 %f26, %f26, 0f3B808081;\n",
    "    mul.f32 %f27, %f27, 0f3B808081;\n",
    "    mul.f32 %f28, %f28, 0f3B808081;\n",
    "    sub.f32 %f26, %f26, %f10; fma.rn.f32 %f26, %f26, %f7, %f10; mul.f32 %f26, %f26, %f4;\n",
    "    sub.f32 %f27, %f27, %f11; fma.rn.f32 %f27, %f27, %f8, %f11; mul.f32 %f27, %f27, %f5;\n",
    "    sub.f32 %f28, %f28, %f12; fma.rn.f32 %f28, %f28, %f9, %f12; mul.f32 %f28, %f28, %f6;\n",
    "    max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f3F800000;\n",
    "    max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "    // Midtone anti-plastic micro-detail (0.0035, gated off <= 0.004)\n",
    "    mul.f32 %f36, %f26, 0f3E59B3D0; fma.rn.f32 %f36, %f27, 0f3F371759, %f36; fma.rn.f32 %f36, %f28, 0f3D93DD98, %f36;\n",
    "    mul.lo.u32 %r35, %r22, 374761393; mul.lo.u32 %r36, %r23, 668265263; mul.lo.u32 %r37, %r14, 1274126177;\n",
    "    xor.b32 %r35, %r35, %r36; xor.b32 %r35, %r35, %r37;\n",
    "    shr.u32 %r38, %r35, 13; xor.b32 %r35, %r35, %r38; mul.lo.u32 %r35, %r35, 1274126177;\n",
    "    shr.u32 %r38, %r35, 16; xor.b32 %r35, %r35, %r38;\n",
    "    and.b32 %r36, %r35, 65535;\n",
    "    cvt.rn.f32.u32 %f37, %r36; fma.rn.f32 %f37, %f37, 0f37800080, 0fBF000000;\n",
    "    sub.f32 %f38, 0f3F800000, %f36; mul.f32 %f38, %f38, %f36; mul.f32 %f38, %f38, 0f40800000;\n",
    "    max.f32 %f38, %f38, 0f00000000; min.f32 %f38, %f38, 0f3F800000;\n",
    "    mul.f32 %f37, %f37, %f38; mul.f32 %f37, %f37, 0f3B656042;\n",
    "    setp.gt.f32 %p8, %f36, 0f3B83126F; selp.f32 %f37, %f37, 0f00000000, %p8;\n",
    "    add.f32 %f26, %f26, %f37; max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f3F800000;\n",
    "    add.f32 %f27, %f27, %f37; max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    add.f32 %f28, %f28, %f37; max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "    setp.eq.u32 %p8, %r13, 0;\n",
    "    @%p8 bra ESR_SDR_709;\n",
    "    // EOTF gamma 2.2 with pure-black zero guard\n",
    "    setp.le.f32 %p9, %f26, 0f33D6BF95; max.f32 %f39, %f26, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f400CCCCD; ex2.approx.f32 %f39, %f39; selp.f32 %f39, 0f00000000, %f39, %p9;\n",
    "    setp.le.f32 %p9, %f27, 0f33D6BF95; max.f32 %f40, %f27, 0f33D6BF95; lg2.approx.f32 %f40, %f40; mul.f32 %f40, %f40, 0f400CCCCD; ex2.approx.f32 %f40, %f40; selp.f32 %f40, 0f00000000, %f40, %p9;\n",
    "    setp.le.f32 %p9, %f28, 0f33D6BF95; max.f32 %f41, %f28, 0f33D6BF95; lg2.approx.f32 %f41, %f41; mul.f32 %f41, %f41, 0f400CCCCD; ex2.approx.f32 %f41, %f41; selp.f32 %f41, 0f00000000, %f41, %p9;\n",
    "    // ITU-R BT.2087 Rec.709 linear -> BT.2020 linear\n",
    "    mul.f32 %f42, %f39, 0f3F209D8B; fma.rn.f32 %f42, %f40, 0f3EA897C8, %f42; fma.rn.f32 %f42, %f41, 0f3D316914, %f42;\n",
    "    mul.f32 %f43, %f39, 0f3D8D82E3; fma.rn.f32 %f43, %f40, 0f3F6B6700, %f43; fma.rn.f32 %f43, %f41, 0f3C3A28F1, %f43;\n",
    "    mul.f32 %f44, %f39, 0f3C864742; fma.rn.f32 %f44, %f40, 0f3DB44051, %f44; fma.rn.f32 %f44, %f41, 0f3F6545BC, %f44;\n",
    "    max.f32 %f42, %f42, 0f00000000; max.f32 %f43, %f43, 0f00000000; max.f32 %f44, %f44, 0f00000000;\n",
    "    // BT.2408 smoothstep knee specular boost\n",
    "    mul.f32 %f45, %f42, 0f3E86809D; fma.rn.f32 %f45, %f43, 0f3F2D9168, %f45; fma.rn.f32 %f45, %f44, 0f3D72E48F, %f45;\n",
    "    add.f32 %f46, %f45, 0fBF0CCCCD; mul.f32 %f46, %f46, 0f400E38E4; max.f32 %f46, %f46, 0f00000000; min.f32 %f46, %f46, 0f3F800000;\n",
    "    mul.f32 %f47, %f46, %f46; fma.rn.f32 %f48, %f46, 0fC0000000, 0f40400000; mul.f32 %f47, %f47, %f48;\n",
    "    fma.rn.f32 %f47, %f47, %f13, 0f434B0000; mul.f32 %f47, %f47, 0f38D1B717;\n",
    "    mul.f32 %f42, %f42, %f47; min.f32 %f42, %f42, 0f3F800000;\n",
    "    mul.f32 %f43, %f43, %f47; min.f32 %f43, %f43, 0f3F800000;\n",
    "    mul.f32 %f44, %f44, %f47; min.f32 %f44, %f44, 0f3F800000;\n",
    "    // Per-channel SMPTE ST 2084 PQ OETF\n",
    "    setp.le.f32 %p9, %f42, 0f33D6BF95; max.f32 %f49, %f42, 0f33D6BF95; lg2.approx.f32 %f49, %f49; mul.f32 %f49, %f49, 0f3E232000; ex2.approx.f32 %f49, %f49;\n",
    "    fma.rn.f32 %f50, %f49, 0f4196D000, 0f3F560000; fma.rn.f32 %f51, %f49, 0f41958000, 0f3F800000; div.rn.f32 %f50, %f50, %f51;\n",
    "    max.f32 %f50, %f50, 0f33D6BF95; lg2.approx.f32 %f50, %f50; mul.f32 %f50, %f50, 0f429DB000; ex2.approx.f32 %f50, %f50; selp.f32 %f52, 0f00000000, %f50, %p9;\n",
    "    setp.le.f32 %p9, %f43, 0f33D6BF95; max.f32 %f49, %f43, 0f33D6BF95; lg2.approx.f32 %f49, %f49; mul.f32 %f49, %f49, 0f3E232000; ex2.approx.f32 %f49, %f49;\n",
    "    fma.rn.f32 %f50, %f49, 0f4196D000, 0f3F560000; fma.rn.f32 %f51, %f49, 0f41958000, 0f3F800000; div.rn.f32 %f50, %f50, %f51;\n",
    "    max.f32 %f50, %f50, 0f33D6BF95; lg2.approx.f32 %f50, %f50; mul.f32 %f50, %f50, 0f429DB000; ex2.approx.f32 %f50, %f50; selp.f32 %f53, 0f00000000, %f50, %p9;\n",
    "    setp.le.f32 %p9, %f44, 0f33D6BF95; max.f32 %f49, %f44, 0f33D6BF95; lg2.approx.f32 %f49, %f49; mul.f32 %f49, %f49, 0f3E232000; ex2.approx.f32 %f49, %f49;\n",
    "    fma.rn.f32 %f50, %f49, 0f4196D000, 0f3F560000; fma.rn.f32 %f51, %f49, 0f41958000, 0f3F800000; div.rn.f32 %f50, %f50, %f51;\n",
    "    max.f32 %f50, %f50, 0f33D6BF95; lg2.approx.f32 %f50, %f50; mul.f32 %f50, %f50, 0f429DB000; ex2.approx.f32 %f50, %f50; selp.f32 %f54, 0f00000000, %f50, %p9;\n",
    "    max.f32 %f52, %f52, 0f00000000; min.f32 %f52, %f52, 0f3F800000;\n",
    "    max.f32 %f53, %f53, 0f00000000; min.f32 %f53, %f53, 0f3F800000;\n",
    "    max.f32 %f54, %f54, 0f00000000; min.f32 %f54, %f54, 0f3F800000;\n",
    "    // BT.2020 NCL Y'CbCr\n",
    "    mul.f32 %f55, %f52, 0f3E86809D; fma.rn.f32 %f55, %f53, 0f3F2D9168, %f55; fma.rn.f32 %f55, %f54, 0f3D72E48F, %f55;\n",
    "    sub.f32 %f56, %f54, %f55; mul.f32 %f56, %f56, 0f3F0811A2;\n",
    "    sub.f32 %f57, %f52, %f55; mul.f32 %f57, %f57, 0f3F2D9B3D;\n",
    "    // Sub-LSB TPDF shadow dither (gated off at y_pq <= 0.002)\n",
    "    and.b32 %r36, %r35, 65535; shr.u32 %r37, %r35, 16;\n",
    "    cvt.rn.f32.u32 %f58, %r36; cvt.rn.f32.u32 %f59, %r37; sub.f32 %f58, %f58, %f59;\n",
    "    mul.f32 %f58, %f58, 0f37800000; mul.f32 %f58, %f58, 0f3F000000;\n",
    "    setp.gt.f32 %p9, %f55, 0f3B03126F; selp.f32 %f58, %f58, 0f00000000, %p9;\n",
    "    fma.rn.f32 %f55, %f55, 0f445B0000, 0f42800000; add.f32 %f55, %f55, %f58;\n",
    "    bra ESR_STORE_Y;\n",
    "ESR_SDR_709:\n",
    "    // Rec.709 NCL Y'CbCr\n",
    "    mov.f32 %f55, %f36;\n",
    "    mul.f32 %f56, %f26, 0fBDEAA4C8; fma.rn.f32 %f56, %f27, 0fBEC556CE, %f56; fma.rn.f32 %f56, %f28, 0f3F000000, %f56;\n",
    "    mul.f32 %f57, %f26, 0f3F000000; fma.rn.f32 %f57, %f27, 0fBEE886BB, %f57; fma.rn.f32 %f57, %f28, 0fBD3BCA29, %f57;\n",
    "    fma.rn.f32 %f55, %f55, 0f445B0000, 0f42800000;\n",
    "ESR_STORE_Y:\n",
    "    add.f32 %f14, %f14, %f56; add.f32 %f15, %f15, %f57;\n",
    "    cvt.rni.u32.f32 %r39, %f55; max.u32 %r39, %r39, 64; min.u32 %r39, %r39, 940; shl.b32 %r39, %r39, 6;\n",
    "    mad.lo.u32 %r40, %r23, %r9, %r22; shl.b32 %r40, %r40, 1; cvt.u64.u32 %rd9, %r40; add.u64 %rd9, %rd2, %rd9;\n",
    "    st.global.u16 [%rd9], %r39;\n",
    "    add.u32 %r21, %r21, 1;\n",
    "    setp.lt.u32 %p9, %r21, 4;\n",
    "    @%p9 bra ESR_QUAD;\n",
    "    mul.f32 %f14, %f14, 0f3E800000; fma.rn.f32 %f14, %f14, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r41, %f14; max.u32 %r41, %r41, 64; min.u32 %r41, %r41, 960; shl.b32 %r41, %r41, 6;\n",
    "    mul.f32 %f15, %f15, 0f3E800000; fma.rn.f32 %f15, %f15, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r42, %f15; max.u32 %r42, %r42, 64; min.u32 %r42, %r42, 960; shl.b32 %r42, %r42, 6;\n",
    "    mad.lo.u32 %r43, %r8, %r15, %r4; shl.b32 %r43, %r43, 2; cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd3, %rd10;\n",
    "    st.global.u16 [%rd10], %r41; st.global.u16 [%rd10+2], %r42;\n",
    "ESR_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage V2: 32x24 grid R10G10B10A2 frame RGB mean/sq-sum reducer (24-byte DtoH for asinh color lock)\n",
    ".visible .entry hc_r10_frame_stats(\n",
    "    .param .u64 p_r10,\n",
    "    .param .u64 p_out_sums,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_acc[768];\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<18>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<10>;\n",
    "    ld.param.u64 %rd0, [p_r10]; ld.param.u64 %rd1, [p_out_sums];\n",
    "    ld.param.u32 %r1, [p_w]; ld.param.u32 %r2, [p_h];\n",
    "    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y;\n",
    "    mad.lo.u32 %r5, %r4, 32, %r3;\n",
    "    shr.u32 %r6, %r1, 1; mad.lo.u32 %r7, %r3, %r1, %r6; shr.u32 %r7, %r7, 5;\n",
    "    add.u32 %r8, %r1, 0xffffffff; min.u32 %r7, %r7, %r8;\n",
    "    shr.u32 %r6, %r2, 1; mad.lo.u32 %r9, %r4, %r2, %r6; div.u32 %r9, %r9, 24;\n",
    "    add.u32 %r8, %r2, 0xffffffff; min.u32 %r9, %r9, %r8;\n",
    "    mad.lo.u32 %r10, %r9, %r1, %r7; shl.b32 %r10, %r10, 2;\n",
    "    cvt.u64.u32 %rd2, %r10; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u32 %r11, [%rd2];\n",
    "    and.b32 %r12, %r11, 1023; cvt.rn.f32.u32 %f0, %r12; mul.f32 %f0, %f0, 0f3A802008;\n",
    "    shr.u32 %r12, %r11, 10; and.b32 %r12, %r12, 1023; cvt.rn.f32.u32 %f1, %r12; mul.f32 %f1, %f1, 0f3A802008;\n",
    "    shr.u32 %r12, %r11, 20; and.b32 %r12, %r12, 1023; cvt.rn.f32.u32 %f2, %r12; mul.f32 %f2, %f2, 0f3A802008;\n",
    "    mul.f32 %f3, %f0, %f0; mul.f32 %f4, %f1, %f1; mul.f32 %f5, %f2, %f2;\n",
    "    mov.u32 %r13, sm_acc; shl.b32 %r14, %r5, 2; add.u32 %r15, %r13, %r14;\n",
    "    mov.u32 %r16, 0;\n",
    "R10S_CH:\n",
    "    setp.eq.u32 %p0, %r16, 0; selp.f32 %f6, %f0, %f5, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 1; selp.f32 %f6, %f1, %f6, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 2; selp.f32 %f6, %f2, %f6, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 3; selp.f32 %f6, %f3, %f6, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 4; selp.f32 %f6, %f4, %f6, %p0;\n",
    "    st.shared.f32 [%r15], %f6;\n",
    "    bar.sync 0;\n",
    "    // Fold 768 -> 512\n",
    "    setp.lt.u32 %p0, %r5, 256; @!%p0 bra R10S_F256;\n",
    "    ld.shared.f32 %f7, [%r15]; ld.shared.f32 %f8, [%r15 + 2048]; add.f32 %f7, %f7, %f8; st.shared.f32 [%r15], %f7;\n",
    "R10S_F256:\n",
    "    bar.sync 0;\n",
    "    mov.u32 %r17, 256;\n",
    "R10S_TREE:\n",
    "    setp.eq.u32 %p0, %r17, 0; @%p0 bra R10S_STORE;\n",
    "    setp.lt.u32 %p1, %r5, %r17; @!%p1 bra R10S_NEXT_STEP;\n",
    "    shl.b32 %r12, %r17, 2; add.u32 %r12, %r15, %r12;\n",
    "    ld.shared.f32 %f7, [%r15]; ld.shared.f32 %f8, [%r12]; add.f32 %f7, %f7, %f8; st.shared.f32 [%r15], %f7;\n",
    "R10S_NEXT_STEP:\n",
    "    bar.sync 0;\n",
    "    shr.u32 %r17, %r17, 1;\n",
    "    bra R10S_TREE;\n",
    "R10S_STORE:\n",
    "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra R10S_CONT;\n",
    "    ld.shared.f32 %f9, [sm_acc]; shl.b32 %r12, %r16, 2; cvt.u64.u32 %rd3, %r12; add.u64 %rd3, %rd1, %rd3;\n",
    "    st.global.f32 [%rd3], %f9;\n",
    "R10S_CONT:\n",
    "    bar.sync 0;\n",
    "    add.u32 %r16, %r16, 1; setp.lt.u32 %p0, %r16, 6; @%p0 bra R10S_CH;\n",
    "    ret;\n",
    "}\n\n",
    "// Stage V2: Fused 10-bit R10G10B10A2 RTX VSR -> 4K 10-bit P010LE (BT.2087+PQ / Rec.709 SDR)\n",
    ".visible .entry hc_vsr_r10_to_p010_4k(\n",
    "    .param .u64 p_r10_prev,\n",
    "    .param .u64 p_r10_cur,\n",
    "    .param .u64 p_out_y,\n",
    "    .param .u64 p_out_uv,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_temp_str,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .u32 p_hdr_en,\n",
    "    .param .f32 p_gr,\n",
    "    .param .f32 p_gg,\n",
    "    .param .f32 p_gb,\n",
    "    .param .f32 p_cr,\n",
    "    .param .f32 p_cg,\n",
    "    .param .f32 p_cb,\n",
    "    .param .f32 p_mr,\n",
    "    .param .f32 p_mg,\n",
    "    .param .f32 p_mb,\n",
    "    .param .u32 p_frame_idx\n",
    ")\n{\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<34>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<60>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    shr.u32 %r11, %r9, 1; shr.u32 %r12, %r10, 1;\n",
    "    setp.ge.u32 %p1, %r4, %r11; setp.ge.u32 %p2, %r8, %r12; or.pred %p3, %p1, %p2; @%p3 bra VSR_DONE;\n",
    "    ld.param.u64 %rd0, [p_r10_prev]; ld.param.u64 %rd1, [p_r10_cur];\n",
    "    ld.param.u64 %rd2, [p_out_y]; ld.param.u64 %rd3, [p_out_uv];\n",
    "    ld.param.f32 %f1, [p_alpha]; ld.param.f32 %f2, [p_temp_str];\n",
    "    ld.param.f32 %f3, [p_peak_nits]; ld.param.u32 %r13, [p_hdr_en];\n",
    "    ld.param.f32 %f4, [p_gr]; ld.param.f32 %f5, [p_gg]; ld.param.f32 %f6, [p_gb];\n",
    "    ld.param.f32 %f7, [p_cr]; ld.param.f32 %f8, [p_cg]; ld.param.f32 %f9, [p_cb];\n",
    "    ld.param.f32 %f10, [p_mr]; ld.param.f32 %f11, [p_mg]; ld.param.f32 %f12, [p_mb];\n",
    "    ld.param.u32 %r14, [p_frame_idx];\n",
    "    add.f32 %f13, %f3, 0fC34B0000; max.f32 %f13, %f13, 0f00000000;\n",
    "    shl.b32 %r15, %r4, 1; shl.b32 %r16, %r8, 1;\n",
    "    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;\n",
    "    setp.ne.u64 %p4, %rd0, 0;\n",
    "    setp.gt.f32 %p5, %f1, 0f3A83126F;\n",
    "    setp.lt.f32 %p6, %f1, 0f3F7FBE77;\n",
    "    and.pred %p5, %p5, %p6; and.pred %p5, %p5, %p4;\n",
    "    setp.gt.f32 %p6, %f2, 0f3A83126F; and.pred %p6, %p6, %p4;\n",
    "    or.pred %p7, %p5, %p6;\n",
    "    mov.u32 %r17, 0;\n",
    "VSR_QUAD:\n",
    "    and.b32 %r18, %r17, 1; add.u32 %r18, %r15, %r18;\n",
    "    shr.u32 %r19, %r17, 1; add.u32 %r19, %r16, %r19;\n",
    "    mad.lo.u32 %r20, %r19, %r9, %r18; shl.b32 %r21, %r20, 2; cvt.u64.u32 %rd4, %r21;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f16, %r23; mul.f32 %f16, %f16, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f17, %r23; mul.f32 %f17, %f17, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f18, %r23; mul.f32 %f18, %f18, 0f3A802008;\n",
    "    @!%p7 bra VSR_SKIP_PREV;\n",
    "    add.u64 %rd5, %rd0, %rd4; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f19, %r23; mul.f32 %f19, %f19, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f20, %r23; mul.f32 %f20, %f20, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f21, %r23; mul.f32 %f21, %f21, 0f3A802008;\n",
    "    @%p5 bra VSR_CADENCE;\n",
    "    sub.f32 %f22, %f16, %f19; abs.f32 %f22, %f22;\n",
    "    sub.f32 %f23, %f17, %f20; abs.f32 %f23, %f23;\n",
    "    sub.f32 %f24, %f18, %f21; abs.f32 %f24, %f24;\n",
    "    add.f32 %f22, %f22, %f23; add.f32 %f22, %f22, %f24; mul.f32 %f22, %f22, 0f3EAAAAAB;\n",
    "    sub.f32 %f23, 0f3D8F5C29, %f22; mul.f32 %f23, %f23, 0f41649249;\n",
    "    max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000; mul.f32 %f23, %f23, %f2;\n",
    "    sub.f32 %f22, %f19, %f16; fma.rn.f32 %f16, %f22, %f23, %f16;\n",
    "    sub.f32 %f22, %f20, %f17; fma.rn.f32 %f17, %f22, %f23, %f17;\n",
    "    sub.f32 %f22, %f21, %f18; fma.rn.f32 %f18, %f22, %f23, %f18;\n",
    "    bra VSR_SKIP_PREV;\n",
    "VSR_CADENCE:\n",
    "    sub.f32 %f22, %f16, %f19; fma.rn.f32 %f16, %f22, %f1, %f19;\n",
    "    sub.f32 %f22, %f17, %f20; fma.rn.f32 %f17, %f22, %f1, %f20;\n",
    "    sub.f32 %f22, %f18, %f21; fma.rn.f32 %f18, %f22, %f1, %f21;\n",
    "VSR_SKIP_PREV:\n",
    "    // asinh RGB color/exposure lock\n",
    "    sub.f32 %f16, %f16, %f10; fma.rn.f32 %f16, %f16, %f7, %f10; mul.f32 %f16, %f16, %f4;\n",
    "    sub.f32 %f17, %f17, %f11; fma.rn.f32 %f17, %f17, %f8, %f11; mul.f32 %f17, %f17, %f5;\n",
    "    sub.f32 %f18, %f18, %f12; fma.rn.f32 %f18, %f18, %f9, %f12; mul.f32 %f18, %f18, %f6;\n",
    "    max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f3F800000;\n",
    "    max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    // Midtone anti-plastic micro-detail (0.0030, gated off <= 0.004)\n",
    "    mul.f32 %f25, %f16, 0f3E59B3D0; fma.rn.f32 %f25, %f17, 0f3F371759, %f25; fma.rn.f32 %f25, %f18, 0f3D93DD98, %f25;\n",
    "    mul.lo.u32 %r24, %r18, 374761393; mul.lo.u32 %r25, %r19, 668265263; mul.lo.u32 %r26, %r14, 1274126177;\n",
    "    xor.b32 %r24, %r24, %r25; xor.b32 %r24, %r24, %r26;\n",
    "    shr.u32 %r27, %r24, 13; xor.b32 %r24, %r24, %r27; mul.lo.u32 %r24, %r24, 1274126177;\n",
    "    shr.u32 %r27, %r24, 16; xor.b32 %r24, %r24, %r27;\n",
    "    and.b32 %r25, %r24, 65535; cvt.rn.f32.u32 %f26, %r25; fma.rn.f32 %f26, %f26, 0f37800080, 0fBF000000;\n",
    "    sub.f32 %f27, 0f3F800000, %f25; mul.f32 %f27, %f27, %f25; mul.f32 %f27, %f27, 0f40800000;\n",
    "    max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    mul.f32 %f26, %f26, %f27; mul.f32 %f26, %f26, 0f3B449BA6;\n",
    "    setp.gt.f32 %p8, %f25, 0f3B83126F; selp.f32 %f26, %f26, 0f00000000, %p8;\n",
    "    add.f32 %f16, %f16, %f26; max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f3F800000;\n",
    "    add.f32 %f17, %f17, %f26; max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    add.f32 %f18, %f18, %f26; max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    setp.eq.u32 %p8, %r13, 0; @%p8 bra VSR_SDR_709;\n",
    "    // EOTF gamma 2.2 with pure-black zero guard\n",
    "    setp.le.f32 %p9, %f16, 0f33D6BF95; max.f32 %f28, %f16, 0f33D6BF95; lg2.approx.f32 %f28, %f28; mul.f32 %f28, %f28, 0f400CCCCD; ex2.approx.f32 %f28, %f28; selp.f32 %f28, 0f00000000, %f28, %p9;\n",
    "    setp.le.f32 %p9, %f17, 0f33D6BF95; max.f32 %f29, %f17, 0f33D6BF95; lg2.approx.f32 %f29, %f29; mul.f32 %f29, %f29, 0f400CCCCD; ex2.approx.f32 %f29, %f29; selp.f32 %f29, 0f00000000, %f29, %p9;\n",
    "    setp.le.f32 %p9, %f18, 0f33D6BF95; max.f32 %f30, %f18, 0f33D6BF95; lg2.approx.f32 %f30, %f30; mul.f32 %f30, %f30, 0f400CCCCD; ex2.approx.f32 %f30, %f30; selp.f32 %f30, 0f00000000, %f30, %p9;\n",
    "    // ITU-R BT.2087 Rec.709 linear -> BT.2020 linear\n",
    "    mul.f32 %f31, %f28, 0f3F209D8B; fma.rn.f32 %f31, %f29, 0f3EA897C8, %f31; fma.rn.f32 %f31, %f30, 0f3D316914, %f31;\n",
    "    mul.f32 %f32, %f28, 0f3D8D82E3; fma.rn.f32 %f32, %f29, 0f3F6B6700, %f32; fma.rn.f32 %f32, %f30, 0f3C3A28F1, %f32;\n",
    "    mul.f32 %f33, %f28, 0f3C864742; fma.rn.f32 %f33, %f29, 0f3DB44051, %f33; fma.rn.f32 %f33, %f30, 0f3F6545BC, %f33;\n",
    "    max.f32 %f31, %f31, 0f00000000; max.f32 %f32, %f32, 0f00000000; max.f32 %f33, %f33, 0f00000000;\n",
    "    // BT.2408 smoothstep knee specular boost\n",
    "    mul.f32 %f34, %f31, 0f3E86809D; fma.rn.f32 %f34, %f32, 0f3F2D9168, %f34; fma.rn.f32 %f34, %f33, 0f3D72E48F, %f34;\n",
    "    add.f32 %f35, %f34, 0fBF0CCCCD; mul.f32 %f35, %f35, 0f400E38E4; max.f32 %f35, %f35, 0f00000000; min.f32 %f35, %f35, 0f3F800000;\n",
    "    mul.f32 %f36, %f35, %f35; fma.rn.f32 %f37, %f35, 0fC0000000, 0f40400000; mul.f32 %f36, %f36, %f37;\n",
    "    fma.rn.f32 %f36, %f36, %f13, 0f434B0000; mul.f32 %f36, %f36, 0f38D1B717;\n",
    "    mul.f32 %f31, %f31, %f36; min.f32 %f31, %f31, 0f3F800000;\n",
    "    mul.f32 %f32, %f32, %f36; min.f32 %f32, %f32, 0f3F800000;\n",
    "    mul.f32 %f33, %f33, %f36; min.f32 %f33, %f33, 0f3F800000;\n",
    "    // Per-channel SMPTE ST 2084 PQ OETF\n",
    "    setp.le.f32 %p9, %f31, 0f33D6BF95; max.f32 %f38, %f31, 0f33D6BF95; lg2.approx.f32 %f38, %f38; mul.f32 %f38, %f38, 0f3E232000; ex2.approx.f32 %f38, %f38;\n",
    "    fma.rn.f32 %f39, %f38, 0f4196D000, 0f3F560000; fma.rn.f32 %f40, %f38, 0f41958000, 0f3F800000; div.rn.f32 %f39, %f39, %f40;\n",
    "    max.f32 %f39, %f39, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f429DB000; ex2.approx.f32 %f39, %f39; selp.f32 %f41, 0f00000000, %f39, %p9;\n",
    "    setp.le.f32 %p9, %f32, 0f33D6BF95; max.f32 %f38, %f32, 0f33D6BF95; lg2.approx.f32 %f38, %f38; mul.f32 %f38, %f38, 0f3E232000; ex2.approx.f32 %f38, %f38;\n",
    "    fma.rn.f32 %f39, %f38, 0f4196D000, 0f3F560000; fma.rn.f32 %f40, %f38, 0f41958000, 0f3F800000; div.rn.f32 %f39, %f39, %f40;\n",
    "    max.f32 %f39, %f39, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f429DB000; ex2.approx.f32 %f39, %f39; selp.f32 %f42, 0f00000000, %f39, %p9;\n",
    "    setp.le.f32 %p9, %f33, 0f33D6BF95; max.f32 %f38, %f33, 0f33D6BF95; lg2.approx.f32 %f38, %f38; mul.f32 %f38, %f38, 0f3E232000; ex2.approx.f32 %f38, %f38;\n",
    "    fma.rn.f32 %f39, %f38, 0f4196D000, 0f3F560000; fma.rn.f32 %f40, %f38, 0f41958000, 0f3F800000; div.rn.f32 %f39, %f39, %f40;\n",
    "    max.f32 %f39, %f39, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f429DB000; ex2.approx.f32 %f39, %f39; selp.f32 %f43, 0f00000000, %f39, %p9;\n",
    "    max.f32 %f41, %f41, 0f00000000; min.f32 %f41, %f41, 0f3F800000;\n",
    "    max.f32 %f42, %f42, 0f00000000; min.f32 %f42, %f42, 0f3F800000;\n",
    "    max.f32 %f43, %f43, 0f00000000; min.f32 %f43, %f43, 0f3F800000;\n",
    "    // BT.2020 NCL Y'CbCr\n",
    "    mul.f32 %f44, %f41, 0f3E86809D; fma.rn.f32 %f44, %f42, 0f3F2D9168, %f44; fma.rn.f32 %f44, %f43, 0f3D72E48F, %f44;\n",
    "    sub.f32 %f45, %f43, %f44; mul.f32 %f45, %f45, 0f3F0811A2;\n",
    "    sub.f32 %f46, %f41, %f44; mul.f32 %f46, %f46, 0f3F2D9B3D;\n",
    "    // Sub-LSB TPDF shadow dither (gated off at y_pq <= 0.002)\n",
    "    and.b32 %r25, %r24, 65535; shr.u32 %r26, %r24, 16;\n",
    "    cvt.rn.f32.u32 %f47, %r25; cvt.rn.f32.u32 %f48, %r26; sub.f32 %f47, %f47, %f48;\n",
    "    mul.f32 %f47, %f47, 0f37800000; mul.f32 %f47, %f47, 0f3F000000;\n",
    "    setp.gt.f32 %p9, %f44, 0f3B03126F; selp.f32 %f47, %f47, 0f00000000, %p9;\n",
    "    fma.rn.f32 %f44, %f44, 0f445B0000, 0f42800000; add.f32 %f44, %f44, %f47;\n",
    "    bra VSR_STORE_Y;\n",
    "VSR_SDR_709:\n",
    "    mov.f32 %f44, %f25;\n",
    "    mul.f32 %f45, %f16, 0fBDEAA4C8; fma.rn.f32 %f45, %f17, 0fBEC556CE, %f45; fma.rn.f32 %f45, %f18, 0f3F000000, %f45;\n",
    "    mul.f32 %f46, %f16, 0f3F000000; fma.rn.f32 %f46, %f17, 0fBEE886BB, %f46; fma.rn.f32 %f46, %f18, 0fBD3BCA29, %f46;\n",
    "    fma.rn.f32 %f44, %f44, 0f445B0000, 0f42800000;\n",
    "VSR_STORE_Y:\n",
    "    add.f32 %f14, %f14, %f45; add.f32 %f15, %f15, %f46;\n",
    "    cvt.rni.u32.f32 %r28, %f44; max.u32 %r28, %r28, 64; min.u32 %r28, %r28, 940; shl.b32 %r28, %r28, 6;\n",
    "    shl.b32 %r29, %r20, 1; cvt.u64.u32 %rd6, %r29; add.u64 %rd6, %rd2, %rd6;\n",
    "    st.global.u16 [%rd6], %r28;\n",
    "    add.u32 %r17, %r17, 1; setp.lt.u32 %p9, %r17, 4; @%p9 bra VSR_QUAD;\n",
    "    mul.f32 %f14, %f14, 0f3E800000; fma.rn.f32 %f14, %f14, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r30, %f14; max.u32 %r30, %r30, 64; min.u32 %r30, %r30, 960; shl.b32 %r30, %r30, 6;\n",
    "    mul.f32 %f15, %f15, 0f3E800000; fma.rn.f32 %f15, %f15, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r31, %f15; max.u32 %r31, %r31, 64; min.u32 %r31, %r31, 960; shl.b32 %r31, %r31, 6;\n",
    "    mad.lo.u32 %r32, %r8, %r11, %r4; shl.b32 %r32, %r32, 2; cvt.u64.u32 %rd7, %r32; add.u64 %rd7, %rd3, %rd7;\n",
    "    st.global.u16 [%rd7], %r30; st.global.u16 [%rd7+2], %r31;\n",
    "VSR_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage 4: 32x24 grid R10G10B10A2 stats + 64-bin luma hist + 32x24 u8 luma (1048B DtoH)\n",
    ".visible .entry hc_r10_frame_stats_v2(\n",
    "    .param .u64 p_r10,\n",
    "    .param .u64 p_out_sums,\n",
    "    .param .u64 p_out_hist,\n",
    "    .param .u64 p_out_luma,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_acc[768];\n",
    "    .shared .align 4 .u32 sm_hist[64];\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<20>;\n",
    "    .reg .u64 %rd<7>;\n",
    "    .reg .f32 %f<10>;\n",
    "    ld.param.u64 %rd0, [p_r10]; ld.param.u64 %rd1, [p_out_sums];\n",
    "    ld.param.u64 %rd4, [p_out_hist]; ld.param.u64 %rd5, [p_out_luma];\n",
    "    ld.param.u32 %r1, [p_w]; ld.param.u32 %r2, [p_h];\n",
    "    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y;\n",
    "    mad.lo.u32 %r5, %r4, 32, %r3;\n",
    "    setp.lt.u32 %p0, %r5, 64; @!%p0 bra S2_HZ;\n",
    "    mov.u32 %r13, sm_hist; shl.b32 %r14, %r5, 2; add.u32 %r15, %r13, %r14; st.shared.u32 [%r15], 0;\n",
    "S2_HZ:\n",
    "    bar.sync 0;\n",
    "    shr.u32 %r6, %r1, 1; mad.lo.u32 %r7, %r3, %r1, %r6; shr.u32 %r7, %r7, 5;\n",
    "    add.u32 %r8, %r1, 0xffffffff; min.u32 %r7, %r7, %r8;\n",
    "    shr.u32 %r6, %r2, 1; mad.lo.u32 %r9, %r4, %r2, %r6; div.u32 %r9, %r9, 24;\n",
    "    add.u32 %r8, %r2, 0xffffffff; min.u32 %r9, %r9, %r8;\n",
    "    mad.lo.u32 %r10, %r9, %r1, %r7; shl.b32 %r10, %r10, 2;\n",
    "    cvt.u64.u32 %rd2, %r10; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u32 %r11, [%rd2];\n",
    "    and.b32 %r12, %r11, 1023; cvt.rn.f32.u32 %f0, %r12; mul.f32 %f0, %f0, 0f3A802008;\n",
    "    shr.u32 %r12, %r11, 10; and.b32 %r12, %r12, 1023; cvt.rn.f32.u32 %f1, %r12; mul.f32 %f1, %f1, 0f3A802008;\n",
    "    shr.u32 %r12, %r11, 20; and.b32 %r12, %r12, 1023; cvt.rn.f32.u32 %f2, %r12; mul.f32 %f2, %f2, 0f3A802008;\n",
    "    mul.f32 %f3, %f0, %f0; mul.f32 %f4, %f1, %f1; mul.f32 %f5, %f2, %f2;\n",
    "    // Rec.709 luma -> 64-bin histogram + u8 saliency grid\n",
    "    mul.f32 %f9, %f0, 0f3E59B3D0; fma.rn.f32 %f9, %f1, 0f3F371759, %f9; fma.rn.f32 %f9, %f2, 0f3D93DD98, %f9;\n",
    "    max.f32 %f9, %f9, 0f00000000; min.f32 %f9, %f9, 0f3F800000;\n",
    "    mul.f32 %f8, %f9, 0f427C0000; cvt.rni.u32.f32 %r18, %f8; min.u32 %r18, %r18, 63;\n",
    "    mov.u32 %r13, sm_hist; shl.b32 %r14, %r18, 2; add.u32 %r15, %r13, %r14; atom.shared.add.u32 %r19, [%r15], 1;\n",
    "    mul.f32 %f8, %f9, 0f437F0000; cvt.rni.u32.f32 %r18, %f8; min.u32 %r18, %r18, 255;\n",
    "    cvt.u64.u32 %rd6, %r5; add.u64 %rd6, %rd5, %rd6; st.global.u8 [%rd6], %r18;\n",
    "    bar.sync 0;\n",
    "    setp.lt.u32 %p0, %r5, 64; @!%p0 bra S2_HS;\n",
    "    mov.u32 %r13, sm_hist; shl.b32 %r14, %r5, 2; add.u32 %r15, %r13, %r14; ld.shared.u32 %r18, [%r15];\n",
    "    cvt.u64.u32 %rd6, %r14; add.u64 %rd6, %rd4, %rd6; st.global.u32 [%rd6], %r18;\n",
    "S2_HS:\n",
    "    mov.u32 %r13, sm_acc; shl.b32 %r14, %r5, 2; add.u32 %r15, %r13, %r14;\n",
    "    mov.u32 %r16, 0;\n",
    "S2_CH:\n",
    "    setp.eq.u32 %p0, %r16, 0; selp.f32 %f6, %f0, %f5, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 1; selp.f32 %f6, %f1, %f6, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 2; selp.f32 %f6, %f2, %f6, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 3; selp.f32 %f6, %f3, %f6, %p0;\n",
    "    setp.eq.u32 %p0, %r16, 4; selp.f32 %f6, %f4, %f6, %p0;\n",
    "    st.shared.f32 [%r15], %f6;\n",
    "    bar.sync 0;\n",
    "    setp.lt.u32 %p0, %r5, 256; @!%p0 bra S2_F256;\n",
    "    ld.shared.f32 %f7, [%r15]; ld.shared.f32 %f8, [%r15 + 2048]; add.f32 %f7, %f7, %f8; st.shared.f32 [%r15], %f7;\n",
    "S2_F256:\n",
    "    bar.sync 0;\n",
    "    mov.u32 %r17, 256;\n",
    "S2_TREE:\n",
    "    setp.eq.u32 %p0, %r17, 0; @%p0 bra S2_STORE;\n",
    "    setp.lt.u32 %p1, %r5, %r17; @!%p1 bra S2_NEXT;\n",
    "    shl.b32 %r12, %r17, 2; add.u32 %r12, %r15, %r12;\n",
    "    ld.shared.f32 %f7, [%r15]; ld.shared.f32 %f8, [%r12]; add.f32 %f7, %f7, %f8; st.shared.f32 [%r15], %f7;\n",
    "S2_NEXT:\n",
    "    bar.sync 0;\n",
    "    shr.u32 %r17, %r17, 1;\n",
    "    bra S2_TREE;\n",
    "S2_STORE:\n",
    "    setp.eq.u32 %p0, %r5, 0; @!%p0 bra S2_CONT;\n",
    "    ld.shared.f32 %f9, [sm_acc]; shl.b32 %r12, %r16, 2; cvt.u64.u32 %rd3, %r12; add.u64 %rd3, %rd1, %rd3;\n",
    "    st.global.f32 [%rd3], %f9;\n",
    "S2_CONT:\n",
    "    bar.sync 0;\n",
    "    add.u32 %r16, %r16, 1; setp.lt.u32 %p0, %r16, 6; @%p0 bra S2_CH;\n",
    "    ret;\n",
    "}\n\n",
    "// Stages 2+3+4: Unified 10-bit RTX VSR -> P010LE with Curved Ada OFA, BalTrit64 HUD lock,\n",
    "// HyperTSR 2.0 S^3 conformal history fusion, scene-adaptive BT.2408 knee, hue-preserving\n",
    "// specular roll-off, R2 blue-noise shadow dither, and luma-guided 4:2:0 chroma.\n",
    ".visible .entry hc_vsr_r10_to_p010_4k_v2(\n",
    "    .param .u64 p_r10_prev,\n",
    "    .param .u64 p_r10_cur,\n",
    "    .param .u64 p_out_y,\n",
    "    .param .u64 p_out_uv,\n",
    "    .param .u64 p_flow_fwd,\n",
    "    .param .u64 p_cost_fwd,\n",
    "    .param .u64 p_flow_bwd,\n",
    "    .param .u64 p_cost_bwd,\n",
    "    .param .u64 p_flow_prev,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .u32 p_gw,\n",
    "    .param .u32 p_gh,\n",
    "    .param .u32 p_fstride,\n",
    "    .param .u32 p_cstride,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_tsr_str,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .f32 p_knee_start,\n",
    "    .param .f32 p_knee_inv_w,\n",
    "    .param .f32 p_sat_roll,\n",
    "    .param .f32 p_micro_str,\n",
    "    .param .u32 p_hdr_en,\n",
    "    .param .f32 p_gr, .param .f32 p_gg, .param .f32 p_gb,\n",
    "    .param .f32 p_cr, .param .f32 p_cg, .param .f32 p_cb,\n",
    "    .param .f32 p_mr, .param .f32 p_mg, .param .f32 p_mb,\n",
    "    .param .u32 p_frame_idx\n",
    ")\n{\n",
    "    .reg .pred %p<16>;\n",
    "    .reg .u32 %r<56>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<20>;\n",
    "    .reg .f32 %f<116>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    shr.u32 %r11, %r9, 1; shr.u32 %r12, %r10, 1;\n",
    "    setp.ge.u32 %p1, %r4, %r11; setp.ge.u32 %p2, %r8, %r12; or.pred %p3, %p1, %p2; @%p3 bra V2_DONE;\n",
    "    add.u32 %r47, %r9, 0xffffffff; add.u32 %r48, %r10, 0xffffffff;\n",
    "    cvt.rn.f32.u32 %f102, %r47; cvt.rn.f32.u32 %f103, %r48;\n",
    "    ld.param.u64 %rd0, [p_r10_prev]; ld.param.u64 %rd1, [p_r10_cur];\n",
    "    ld.param.u64 %rd2, [p_out_y]; ld.param.u64 %rd3, [p_out_uv];\n",
    "    ld.param.u64 %rd10, [p_flow_fwd]; ld.param.u64 %rd11, [p_cost_fwd];\n",
    "    ld.param.u64 %rd12, [p_flow_bwd]; ld.param.u64 %rd13, [p_cost_bwd];\n",
    "    ld.param.u64 %rd14, [p_flow_prev];\n",
    "    ld.param.u32 %r33, [p_gw]; ld.param.u32 %r34, [p_gh];\n",
    "    ld.param.u32 %r35, [p_fstride]; ld.param.u32 %r36, [p_cstride];\n",
    "    ld.param.f32 %f1, [p_alpha]; ld.param.f32 %f2, [p_tsr_str];\n",
    "    ld.param.f32 %f3, [p_peak_nits]; ld.param.u32 %r13, [p_hdr_en];\n",
    "    ld.param.f32 %f60, [p_knee_start]; ld.param.f32 %f61, [p_knee_inv_w];\n",
    "    ld.param.f32 %f62, [p_sat_roll]; ld.param.f32 %f63, [p_micro_str];\n",
    "    ld.param.f32 %f4, [p_gr]; ld.param.f32 %f5, [p_gg]; ld.param.f32 %f6, [p_gb];\n",
    "    ld.param.f32 %f7, [p_cr]; ld.param.f32 %f8, [p_cg]; ld.param.f32 %f9, [p_cb];\n",
    "    ld.param.f32 %f10, [p_mr]; ld.param.f32 %f11, [p_mg]; ld.param.f32 %f12, [p_mb];\n",
    "    ld.param.u32 %r14, [p_frame_idx];\n",
    "    add.f32 %f13, %f3, 0fC34B0000; max.f32 %f13, %f13, 0f00000000;\n",
    "    shl.b32 %r15, %r4, 1; shl.b32 %r16, %r8, 1;\n",
    "    // Scale factors from 1080p OFA space to destination (dw, dh)\n",
    "    cvt.rn.f32.u32 %f64, %r9; mul.f32 %f64, %f64, 0f3B088889; // dw / 1920\n",
    "    cvt.rn.f32.u32 %f65, %r10; mul.f32 %f65, %f65, 0f3A72B9D6; // dh / 1080\n",
    "    // Per-quad continuous bilinear OFA motion vector & confidence (shared across 2x2 pixels)\n",
    "    setp.ne.u64 %p4, %rd0, 0;\n",
    "    setp.gt.f32 %p5, %f1, 0f3A83126F;\n",
    "    setp.lt.f32 %p6, %f1, 0f3F7FBE77;\n",
    "    and.pred %p5, %p5, %p6; and.pred %p5, %p5, %p4; // cadence_on\n",
    "    setp.gt.f32 %p6, %f2, 0f3A83126F; and.pred %p6, %p6, %p4; // tsr_on\n",
    "    setp.le.f32 %p14, %f1, 0f3A83126F; and.pred %p14, %p14, %p4; // use_prev_base\n",
    "    setp.ne.u64 %p10, %rd10, 0; setp.gt.u32 %p7, %r33, 1; setp.gt.u32 %p8, %r34, 1;\n",
    "    and.pred %p10, %p10, %p7; and.pred %p10, %p10, %p8;\n",
    "    setp.ne.u64 %p11, %rd12, 0; and.pred %p11, %p11, %p10;\n",
    "    setp.ne.u64 %p12, %rd14, 0; and.pred %p12, %p12, %p10;\n",
    "    mov.f32 %f66, 0f00000000; mov.f32 %f67, 0f00000000; // mv_sym_4k (x, y)\n",
    "    mov.f32 %f68, 0f00000000; mov.f32 %f69, 0f00000000; // mv_bwd_4k (x, y)\n",
    "    mov.f32 %f97, 0f00000000; mov.f32 %f98, 0f00000000; // mv_fwd_4k (x, y)\n",
    "    mov.f32 %f70, 0f00000000; mov.f32 %f71, 0f00000000; // cost_fwd, cost_bwd\n",
    "    mov.f32 %f72, 0f00000000; mov.f32 %f73, 0f00000000; // acc_4k (x, y)\n",
    "    mov.f32 %f96, 0f00000000; // w_geom\n",
    "    @!%p10 bra V2_NO_FLOW;\n",
    "    add.u32 %r45, %r33, 0xffffffff; add.u32 %r46, %r34, 0xffffffff;\n",
    "    cvt.rn.f32.u32 %f100, %r45; cvt.rn.f32.u32 %f101, %r46;\n",
    "    // Quad center in OFA grid coordinates: ((q + 1.0) * gw / dw) - 0.5\n",
    "    cvt.rn.f32.u32 %f104, %r15; add.f32 %f104, %f104, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f106, %r33; mul.f32 %f104, %f104, %f106;\n",
    "    cvt.rn.f32.u32 %f107, %r9; div.rn.f32 %f104, %f104, %f107; add.f32 %f104, %f104, 0fBF000000;\n",
    "    max.f32 %f104, %f104, 0f00000000; min.f32 %f104, %f104, %f100; // gx\n",
    "    cvt.rn.f32.u32 %f105, %r16; add.f32 %f105, %f105, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f106, %r34; mul.f32 %f105, %f105, %f106;\n",
    "    cvt.rn.f32.u32 %f107, %r10; div.rn.f32 %f105, %f105, %f107; add.f32 %f105, %f105, 0fBF000000;\n",
    "    max.f32 %f105, %f105, 0f00000000; min.f32 %f105, %f105, %f101; // gy\n",
    "    // Bilinear forward flow (fx0, fy0) in 1080p px & cost c0\n",
    "    cvt.rmi.u32.f32 %r37, %f104; cvt.rmi.u32.f32 %r38, %f105;\n",
    "    add.u32 %r39, %r37, 1; min.u32 %r39, %r39, %r45;\n",
    "    add.u32 %r40, %r38, 1; min.u32 %r40, %r40, %r46;\n",
    "    cvt.rn.f32.u32 %f106, %r37; sub.f32 %f106, %f104, %f106; // tx\n",
    "    cvt.rn.f32.u32 %f107, %r38; sub.f32 %f107, %f105, %f107; // ty\n",
    "    shl.b32 %r41, %r37, 2; shl.b32 %r42, %r39, 2;\n",
    "    mad.lo.u32 %r43, %r38, %r35, %r41; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd10, %rd15; ld.global.s16 %s0, [%rd16]; ld.global.s16 %s4, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r38, %r35, %r42; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd10, %rd15; ld.global.s16 %s1, [%rd16]; ld.global.s16 %s5, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r40, %r35, %r41; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd10, %rd15; ld.global.s16 %s2, [%rd16]; ld.global.s16 %s6, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r40, %r35, %r42; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd10, %rd15; ld.global.s16 %s3, [%rd16]; ld.global.s16 %s7, [%rd16+2];\n",
    "    cvt.rn.f32.s32 %f108, %s0; cvt.rn.f32.s32 %f109, %s1; cvt.rn.f32.s32 %f110, %s2; cvt.rn.f32.s32 %f111, %s3;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f112, %f110, %f107, %f108; mul.f32 %f112, %f112, 0f3D000000; // fx0_1080\n",
    "    cvt.rn.f32.s32 %f108, %s4; cvt.rn.f32.s32 %f109, %s5; cvt.rn.f32.s32 %f110, %s6; cvt.rn.f32.s32 %f111, %s7;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f113, %f110, %f107, %f108; mul.f32 %f113, %f113, 0f3D000000; // fy0_1080\n",
    "    setp.ne.u64 %p13, %rd11, 0; @!%p13 bra V2_FPREV;\n",
    "    mad.lo.u32 %r43, %r38, %r36, %r37; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd11, %rd17; ld.global.u8 %r49, [%rd17];\n",
    "    mad.lo.u32 %r43, %r38, %r36, %r39; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd11, %rd17; ld.global.u8 %r50, [%rd17];\n",
    "    mad.lo.u32 %r43, %r40, %r36, %r37; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd11, %rd17; ld.global.u8 %r51, [%rd17];\n",
    "    mad.lo.u32 %r43, %r40, %r36, %r39; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd11, %rd17; ld.global.u8 %r52, [%rd17];\n",
    "    cvt.rn.f32.u32 %f108, %r49; cvt.rn.f32.u32 %f109, %r50; cvt.rn.f32.u32 %f110, %r51; cvt.rn.f32.u32 %f111, %r52;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f70, %f110, %f107, %f108; // c0\n",
    "V2_FPREV:\n",
    "    // Bilinear prev flow for curved PGA3D acceleration (reuse x0,y0,x1,y1,tx,ty)\n",
    "    @!%p12 bra V2_FBWD;\n",
    "    mad.lo.u32 %r43, %r38, %r35, %r41; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd14, %rd15; ld.global.s16 %s0, [%rd16]; ld.global.s16 %s4, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r38, %r35, %r42; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd14, %rd15; ld.global.s16 %s1, [%rd16]; ld.global.s16 %s5, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r40, %r35, %r41; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd14, %rd15; ld.global.s16 %s2, [%rd16]; ld.global.s16 %s6, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r40, %r35, %r42; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd14, %rd15; ld.global.s16 %s3, [%rd16]; ld.global.s16 %s7, [%rd16+2];\n",
    "    cvt.rn.f32.s32 %f108, %s0; cvt.rn.f32.s32 %f109, %s1; cvt.rn.f32.s32 %f110, %s2; cvt.rn.f32.s32 %f111, %s3;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f114, %f110, %f107, %f108; mul.f32 %f114, %f114, 0f3D000000;\n",
    "    sub.f32 %f114, %f112, %f114; mul.f32 %f114, %f114, 0f3F000000;\n",
    "    max.f32 %f114, %f114, 0fC0000000; min.f32 %f114, %f114, 0f40000000; mul.f32 %f72, %f114, %f64;\n",
    "    cvt.rn.f32.s32 %f108, %s4; cvt.rn.f32.s32 %f109, %s5; cvt.rn.f32.s32 %f110, %s6; cvt.rn.f32.s32 %f111, %s7;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f115, %f110, %f107, %f108; mul.f32 %f115, %f115, 0f3D000000;\n",
    "    sub.f32 %f115, %f113, %f115; mul.f32 %f115, %f115, 0f3F000000;\n",
    "    max.f32 %f115, %f115, 0fC0000000; min.f32 %f115, %f115, 0f40000000; mul.f32 %f73, %f115, %f65;\n",
    "V2_FBWD:\n",
    "    mov.f32 %f114, 0f00000000; mov.f32 %f115, 0f00000000; // fx1_1080, fy1_1080\n",
    "    @!%p11 bra V2_CALC_CONF;\n",
    "    // Warped grid coord: gx_w = clamp(gx + fx0_1080 * 0.25), gy_w = clamp(gy + fy0_1080 * 0.25)\n",
    "    fma.rn.f32 %f104, %f112, 0f3E800000, %f104; max.f32 %f104, %f104, 0f00000000; min.f32 %f104, %f104, %f100;\n",
    "    fma.rn.f32 %f105, %f113, 0f3E800000, %f105; max.f32 %f105, %f105, 0f00000000; min.f32 %f105, %f105, %f101;\n",
    "    cvt.rmi.u32.f32 %r37, %f104; cvt.rmi.u32.f32 %r38, %f105;\n",
    "    add.u32 %r39, %r37, 1; min.u32 %r39, %r39, %r45;\n",
    "    add.u32 %r40, %r38, 1; min.u32 %r40, %r40, %r46;\n",
    "    cvt.rn.f32.u32 %f106, %r37; sub.f32 %f106, %f104, %f106;\n",
    "    cvt.rn.f32.u32 %f107, %r38; sub.f32 %f107, %f105, %f107;\n",
    "    shl.b32 %r41, %r37, 2; shl.b32 %r42, %r39, 2;\n",
    "    mad.lo.u32 %r43, %r38, %r35, %r41; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd12, %rd15; ld.global.s16 %s0, [%rd16]; ld.global.s16 %s4, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r38, %r35, %r42; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd12, %rd15; ld.global.s16 %s1, [%rd16]; ld.global.s16 %s5, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r40, %r35, %r41; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd12, %rd15; ld.global.s16 %s2, [%rd16]; ld.global.s16 %s6, [%rd16+2];\n",
    "    mad.lo.u32 %r43, %r40, %r35, %r42; cvt.u64.u32 %rd15, %r43; add.u64 %rd16, %rd12, %rd15; ld.global.s16 %s3, [%rd16]; ld.global.s16 %s7, [%rd16+2];\n",
    "    cvt.rn.f32.s32 %f108, %s0; cvt.rn.f32.s32 %f109, %s1; cvt.rn.f32.s32 %f110, %s2; cvt.rn.f32.s32 %f111, %s3;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f114, %f110, %f107, %f108; mul.f32 %f114, %f114, 0f3D000000;\n",
    "    cvt.rn.f32.s32 %f108, %s4; cvt.rn.f32.s32 %f109, %s5; cvt.rn.f32.s32 %f110, %s6; cvt.rn.f32.s32 %f111, %s7;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f115, %f110, %f107, %f108; mul.f32 %f115, %f115, 0f3D000000;\n",
    "    setp.ne.u64 %p13, %rd13, 0; @!%p13 bra V2_CALC_CONF;\n",
    "    mad.lo.u32 %r43, %r38, %r36, %r37; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd13, %rd17; ld.global.u8 %r49, [%rd17];\n",
    "    mad.lo.u32 %r43, %r38, %r36, %r39; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd13, %rd17; ld.global.u8 %r50, [%rd17];\n",
    "    mad.lo.u32 %r43, %r40, %r36, %r37; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd13, %rd17; ld.global.u8 %r51, [%rd17];\n",
    "    mad.lo.u32 %r43, %r40, %r36, %r39; cvt.u64.u32 %rd17, %r43; add.u64 %rd17, %rd13, %rd17; ld.global.u8 %r52, [%rd17];\n",
    "    cvt.rn.f32.u32 %f108, %r49; cvt.rn.f32.u32 %f109, %r50; cvt.rn.f32.u32 %f110, %r51; cvt.rn.f32.u32 %f111, %r52;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108;\n",
    "    sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f71, %f110, %f107, %f108; // c1\n",
    "V2_CALC_CONF:\n",
    "    // Continuous geometric confidence w_geom = w_cost * w_fb\n",
    "    max.f32 %f108, %f70, %f71; sub.f32 %f108, 0f42100000, %f108; mul.f32 %f108, %f108, 0f3D2AAAAB;\n",
    "    max.f32 %f108, %f108, 0f00000000; min.f32 %f108, %f108, 0f3F800000; // w_cost\n",
    "    mov.f32 %f109, 0f3F800000; // w_fb\n",
    "    @!%p11 bra V2_MV_SCALE;\n",
    "    add.f32 %f110, %f112, %f114; abs.f32 %f110, %f110;\n",
    "    add.f32 %f111, %f113, %f115; abs.f32 %f111, %f111; add.f32 %f110, %f110, %f111;\n",
    "    sub.f32 %f109, 0f40400000, %f110; mul.f32 %f109, %f109, 0f3EE38E39;\n",
    "    max.f32 %f109, %f109, 0f00000000; min.f32 %f109, %f109, 0f3F800000;\n",
    "V2_MV_SCALE:\n",
    "    mul.f32 %f96, %f108, %f109; // w_geom\n",
    "    // Symmetric 1080p MV (clamped [-32, 32]) scaled to destination 4K\n",
    "    sub.f32 %f108, %f112, %f114; mul.f32 %f108, %f108, 0f3F000000; selp.f32 %f108, %f108, %f112, %p11;\n",
    "    sub.f32 %f109, %f113, %f115; mul.f32 %f109, %f109, 0f3F000000; selp.f32 %f109, %f109, %f113, %p11;\n",
    "    max.f32 %f108, %f108, 0fC2000000; min.f32 %f108, %f108, 0f42000000;\n",
    "    max.f32 %f109, %f109, 0fC2000000; min.f32 %f109, %f109, 0f42000000;\n",
    "    mul.f32 %f66, %f108, %f64; mul.f32 %f67, %f109, %f65; // mv_sym_4k\n",
    "    max.f32 %f112, %f112, 0fC2000000; min.f32 %f112, %f112, 0f42000000;\n",
    "    max.f32 %f113, %f113, 0fC2000000; min.f32 %f113, %f113, 0f42000000;\n",
    "    mul.f32 %f97, %f112, %f64; mul.f32 %f98, %f113, %f65; // mv_fwd_4k\n",
    "    max.f32 %f114, %f114, 0fC2000000; min.f32 %f114, %f114, 0f42000000;\n",
    "    max.f32 %f115, %f115, 0fC2000000; min.f32 %f115, %f115, 0f42000000;\n",
    "    mul.f32 %f68, %f114, %f64; mul.f32 %f69, %f115, %f65; // mv_bwd_4k\n",
    "V2_NO_FLOW:\n",
    "    // Quad accumulators for luma-guided 4:2:0 chroma\n",
    "    mov.f32 %f84, 0f00000000; mov.f32 %f85, 0f00000000; mov.f32 %f86, 0f00000000;\n",
    "    mov.f32 %f87, 0f00000000; mov.f32 %f88, 0f00000000; mov.f32 %f89, 0f00000000;\n",
    "    mov.f32 %f90, 0f00000000; mov.f32 %f91, 0f00000000; mov.f32 %f92, 0f00000000;\n",
    "    mov.f32 %f93, 0f00000000; mov.f32 %f94, 0f00000000; mov.f32 %f95, 0f00000000;\n",
    "    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000; mov.f32 %f76, 0f00000000;\n",
    "    mov.u32 %r17, 0;\n",
    "V2_QUAD:\n",
    "    and.b32 %r18, %r17, 1; add.u32 %r18, %r15, %r18;\n",
    "    shr.u32 %r19, %r17, 1; add.u32 %r19, %r16, %r19;\n",
    "    mad.lo.u32 %r20, %r19, %r9, %r18; shl.b32 %r21, %r20, 2; cvt.u64.u32 %rd4, %r21;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f16, %r23; mul.f32 %f16, %f16, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f17, %r23; mul.f32 %f17, %f17, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f18, %r23; mul.f32 %f18, %f18, 0f3A802008;\n",
    "    @%p5 bra V2_CADENCE;\n",
    "    @!%p14 bra V2_TSR_BASE_OK;\n",
    "    add.u64 %rd5, %rd0, %rd4; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f16, %r23; mul.f32 %f16, %f16, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f17, %r23; mul.f32 %f17, %f17, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f18, %r23; mul.f32 %f18, %f18, 0f3A802008;\n",
    "V2_TSR_BASE_OK:\n",
    "    @!%p6 bra V2_AFTER_TEMP;\n",
    "    // HyperTSR 2.0 multi-frame S^3 conformal history fusion (bilinear motion-warped)\n",
    "    selp.u64 %rd18, %rd0, %rd1, %p14; // base_ptr\n",
    "    selp.u64 %rd19, %rd1, %rd0, %p14; // neighbor_ptr\n",
    "    selp.f32 %f104, %f97, %f68, %p14; mul.f32 %f104, %f104, %f96; // wx\n",
    "    selp.f32 %f105, %f98, %f69, %p14; mul.f32 %f105, %f105, %f96; // wy\n",
    "    cvt.rn.f32.u32 %f106, %r18; add.f32 %f104, %f106, %f104; max.f32 %f104, %f104, 0f00000000; min.f32 %f104, %f104, %f102;\n",
    "    cvt.rn.f32.u32 %f107, %r19; add.f32 %f105, %f107, %f105; max.f32 %f105, %f105, 0f00000000; min.f32 %f105, %f105, %f103;\n",
    "    cvt.rmi.u32.f32 %r37, %f104; cvt.rmi.u32.f32 %r38, %f105;\n",
    "    add.u32 %r39, %r37, 1; min.u32 %r39, %r39, %r47; add.u32 %r40, %r38, 1; min.u32 %r40, %r40, %r48;\n",
    "    cvt.rn.f32.u32 %f106, %r37; sub.f32 %f106, %f104, %f106; cvt.rn.f32.u32 %f107, %r38; sub.f32 %f107, %f105, %f107;\n",
    "    mad.lo.u32 %r41, %r38, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd19, %rd5; ld.global.nc.u32 %r49, [%rd5];\n",
    "    mad.lo.u32 %r41, %r38, %r9, %r39; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd19, %rd5; ld.global.nc.u32 %r50, [%rd5];\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd19, %rd5; ld.global.nc.u32 %r51, [%rd5];\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r39; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd19, %rd5; ld.global.nc.u32 %r52, [%rd5];\n",
    "    and.b32 %r23, %r49, 1023; cvt.rn.f32.u32 %f108, %r23; and.b32 %r23, %r50, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    and.b32 %r23, %r51, 1023; cvt.rn.f32.u32 %f110, %r23; and.b32 %r23, %r52, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f19, %f110, %f107, %f108; mul.f32 %f19, %f19, 0f3A802008;\n",
    "    shr.u32 %r23, %r49, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f108, %r23; shr.u32 %r23, %r50, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    shr.u32 %r23, %r51, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f110, %r23; shr.u32 %r23, %r52, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f20, %f110, %f107, %f108; mul.f32 %f20, %f20, 0f3A802008;\n",
    "    shr.u32 %r23, %r49, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f108, %r23; shr.u32 %r23, %r50, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    shr.u32 %r23, %r51, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f110, %r23; shr.u32 %r23, %r52, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f21, %f110, %f107, %f108; mul.f32 %f21, %f21, 0f3A802008;\n",
    "    // Local 4-neighbor clamp envelope [min_nb, max_nb] on base frame (L, R, U, D)\n",
    "    mov.f32 %f77, %f16; mov.f32 %f78, %f17; mov.f32 %f79, %f18;\n",
    "    mov.f32 %f80, %f16; mov.f32 %f81, %f17; mov.f32 %f82, %f18;\n",
    "    mov.u32 %r37, 0; setp.ne.u32 %p7, %r18, 0; @%p7 sub.u32 %r37, %r18, 1;\n",
    "    add.u32 %r38, %r18, 1; min.u32 %r38, %r38, %r47;\n",
    "    mov.u32 %r39, 0; setp.ne.u32 %p7, %r19, 0; @%p7 sub.u32 %r39, %r19, 1;\n",
    "    add.u32 %r40, %r19, 1; min.u32 %r40, %r40, %r48;\n",
    "    mad.lo.u32 %r41, %r19, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd18, %rd5; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f77, %f77, %f22; max.f32 %f80, %f80, %f22;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f78, %f78, %f22; max.f32 %f81, %f81, %f22;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f79, %f79, %f22; max.f32 %f82, %f82, %f22;\n",
    "    mad.lo.u32 %r41, %r19, %r9, %r38; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd18, %rd5; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f77, %f77, %f22; max.f32 %f80, %f80, %f22;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f78, %f78, %f22; max.f32 %f81, %f81, %f22;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f79, %f79, %f22; max.f32 %f82, %f82, %f22;\n",
    "    mad.lo.u32 %r41, %r39, %r9, %r18; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd18, %rd5; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f77, %f77, %f22; max.f32 %f80, %f80, %f22;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f78, %f78, %f22; max.f32 %f81, %f81, %f22;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f79, %f79, %f22; max.f32 %f82, %f82, %f22;\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r18; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd18, %rd5; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f77, %f77, %f22; max.f32 %f80, %f80, %f22;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f78, %f78, %f22; max.f32 %f81, %f81, %f22;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f22, %r23; mul.f32 %f22, %f22, 0f3A802008; min.f32 %f79, %f79, %f22; max.f32 %f82, %f82, %f22;\n",
    "    max.f32 %f19, %f19, %f77; min.f32 %f19, %f19, %f80;\n",
    "    max.f32 %f20, %f20, %f78; min.f32 %f20, %f20, %f81;\n",
    "    max.f32 %f21, %f21, %f79; min.f32 %f21, %f21, %f82;\n",
    "    // Continuous S^3 inverse-stereographic cosine similarity gate (zero cliffs)\n",
    "    mul.f32 %f22, %f16, %f16; fma.rn.f32 %f22, %f17, %f17, %f22; fma.rn.f32 %f22, %f18, %f18, %f22; add.f32 %f23, %f22, 0f3F800000; rcp.approx.f32 %f23, %f23;\n",
    "    mul.f32 %f24, %f19, %f19; fma.rn.f32 %f24, %f20, %f20, %f24; fma.rn.f32 %f24, %f21, %f21, %f24; add.f32 %f25, %f24, 0f3F800000; rcp.approx.f32 %f25, %f25;\n",
    "    mul.f32 %f26, %f16, %f19; fma.rn.f32 %f26, %f17, %f20, %f26; fma.rn.f32 %f26, %f18, %f21, %f26; mul.f32 %f26, %f26, 0f40800000;\n",
    "    add.f32 %f27, %f22, 0fBF800000; add.f32 %f28, %f24, 0fBF800000; fma.rn.f32 %f26, %f27, %f28, %f26;\n",
    "    mul.f32 %f26, %f26, %f23; mul.f32 %f26, %f26, %f25;\n",
    "    sub.f32 %f26, %f26, 0f3F666666; mul.f32 %f26, %f26, 0f41200000;\n",
    "    max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f3F800000; mul.f32 %f23, %f26, %f2;\n",
    "    sub.f32 %f22, %f19, %f16; fma.rn.f32 %f16, %f22, %f23, %f16;\n",
    "    sub.f32 %f22, %f20, %f17; fma.rn.f32 %f17, %f22, %f23, %f17;\n",
    "    sub.f32 %f22, %f21, %f18; fma.rn.f32 %f18, %f22, %f23, %f18;\n",
    "    bra V2_AFTER_TEMP;\n",
    "V2_CADENCE:\n",
    "    // Co-located unwarped prev/cur baseline u_blend + coloc_l1\n",
    "    add.u64 %rd5, %rd0, %rd4; ld.global.nc.u32 %r22, [%rd5];\n",
    "    and.b32 %r23, %r22, 1023; cvt.rn.f32.u32 %f19, %r23; mul.f32 %f19, %f19, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f20, %r23; mul.f32 %f20, %f20, 0f3A802008;\n",
    "    shr.u32 %r23, %r22, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f21, %r23; mul.f32 %f21, %f21, 0f3A802008;\n",
    "    sub.f32 %f77, %f16, %f19; abs.f32 %f22, %f77; fma.rn.f32 %f16, %f77, %f1, %f19; // u_blend.r\n",
    "    sub.f32 %f77, %f17, %f20; abs.f32 %f23, %f77; fma.rn.f32 %f17, %f77, %f1, %f20; // u_blend.g\n",
    "    sub.f32 %f77, %f18, %f21; abs.f32 %f24, %f77; fma.rn.f32 %f18, %f77, %f1, %f21; // u_blend.b\n",
    "    add.f32 %f74, %f22, %f23; add.f32 %f74, %f74, %f24; // coloc_l1\n",
    "    setp.le.f32 %p7, %f96, 0f3A83126F; @!%p10 bra V2_AFTER_TEMP; @%p7 bra V2_AFTER_TEMP;\n",
    "    // Exact curved PGA3D Lagrange shift: dx_prev = alpha*mv + c_curve*acc, dx_cur = (alpha-1)*mv + c_curve*acc\n",
    "    sub.f32 %f77, %f1, 0f3F800000; // (alpha - 1.0)\n",
    "    mul.f32 %f78, %f77, %f1; mul.f32 %f78, %f78, 0f3F000000; // c_curve\n",
    "    mul.f32 %f79, %f66, %f1; fma.rn.f32 %f79, %f72, %f78, %f79; // dx_prev\n",
    "    mul.f32 %f80, %f67, %f1; fma.rn.f32 %f80, %f73, %f78, %f80; // dy_prev\n",
    "    mul.f32 %f81, %f66, %f77; fma.rn.f32 %f81, %f72, %f78, %f81; // dx_cur\n",
    "    mul.f32 %f82, %f67, %f77; fma.rn.f32 %f82, %f73, %f78, %f82; // dy_cur\n",
    "    // Bilinear 4-tap warped prev sample -> (%f19, %f20, %f21)\n",
    "    cvt.rn.f32.u32 %f104, %r18; sub.f32 %f104, %f104, %f79; max.f32 %f104, %f104, 0f00000000; min.f32 %f104, %f104, %f102;\n",
    "    cvt.rn.f32.u32 %f105, %r19; sub.f32 %f105, %f105, %f80; max.f32 %f105, %f105, 0f00000000; min.f32 %f105, %f105, %f103;\n",
    "    cvt.rmi.u32.f32 %r37, %f104; cvt.rmi.u32.f32 %r38, %f105;\n",
    "    add.u32 %r39, %r37, 1; min.u32 %r39, %r39, %r47; add.u32 %r40, %r38, 1; min.u32 %r40, %r40, %r48;\n",
    "    cvt.rn.f32.u32 %f106, %r37; sub.f32 %f106, %f104, %f106; cvt.rn.f32.u32 %f107, %r38; sub.f32 %f107, %f105, %f107;\n",
    "    mad.lo.u32 %r41, %r38, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u32 %r49, [%rd5];\n",
    "    mad.lo.u32 %r41, %r38, %r9, %r39; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u32 %r50, [%rd5];\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u32 %r51, [%rd5];\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r39; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u32 %r52, [%rd5];\n",
    "    and.b32 %r23, %r49, 1023; cvt.rn.f32.u32 %f108, %r23; and.b32 %r23, %r50, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    and.b32 %r23, %r51, 1023; cvt.rn.f32.u32 %f110, %r23; and.b32 %r23, %r52, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f19, %f110, %f107, %f108; mul.f32 %f19, %f19, 0f3A802008;\n",
    "    shr.u32 %r23, %r49, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f108, %r23; shr.u32 %r23, %r50, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    shr.u32 %r23, %r51, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f110, %r23; shr.u32 %r23, %r52, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f20, %f110, %f107, %f108; mul.f32 %f20, %f20, 0f3A802008;\n",
    "    shr.u32 %r23, %r49, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f108, %r23; shr.u32 %r23, %r50, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    shr.u32 %r23, %r51, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f110, %r23; shr.u32 %r23, %r52, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f21, %f110, %f107, %f108; mul.f32 %f21, %f21, 0f3A802008;\n",
    "    // Bilinear 4-tap warped cur sample -> (%f22, %f23, %f24)\n",
    "    cvt.rn.f32.u32 %f104, %r18; sub.f32 %f104, %f104, %f81; max.f32 %f104, %f104, 0f00000000; min.f32 %f104, %f104, %f102;\n",
    "    cvt.rn.f32.u32 %f105, %r19; sub.f32 %f105, %f105, %f82; max.f32 %f105, %f105, 0f00000000; min.f32 %f105, %f105, %f103;\n",
    "    cvt.rmi.u32.f32 %r37, %f104; cvt.rmi.u32.f32 %r38, %f105;\n",
    "    add.u32 %r39, %r37, 1; min.u32 %r39, %r39, %r47; add.u32 %r40, %r38, 1; min.u32 %r40, %r40, %r48;\n",
    "    cvt.rn.f32.u32 %f106, %r37; sub.f32 %f106, %f104, %f106; cvt.rn.f32.u32 %f107, %r38; sub.f32 %f107, %f105, %f107;\n",
    "    mad.lo.u32 %r41, %r38, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd1, %rd5; ld.global.nc.u32 %r49, [%rd5];\n",
    "    mad.lo.u32 %r41, %r38, %r9, %r39; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd1, %rd5; ld.global.nc.u32 %r50, [%rd5];\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r37; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd1, %rd5; ld.global.nc.u32 %r51, [%rd5];\n",
    "    mad.lo.u32 %r41, %r40, %r9, %r39; shl.b32 %r41, %r41, 2; cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd1, %rd5; ld.global.nc.u32 %r52, [%rd5];\n",
    "    and.b32 %r23, %r49, 1023; cvt.rn.f32.u32 %f108, %r23; and.b32 %r23, %r50, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    and.b32 %r23, %r51, 1023; cvt.rn.f32.u32 %f110, %r23; and.b32 %r23, %r52, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f22, %f110, %f107, %f108; mul.f32 %f22, %f22, 0f3A802008;\n",
    "    shr.u32 %r23, %r49, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f108, %r23; shr.u32 %r23, %r50, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    shr.u32 %r23, %r51, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f110, %r23; shr.u32 %r23, %r52, 10; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f23, %f110, %f107, %f108; mul.f32 %f23, %f23, 0f3A802008;\n",
    "    shr.u32 %r23, %r49, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f108, %r23; shr.u32 %r23, %r50, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f109, %r23;\n",
    "    shr.u32 %r23, %r51, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f110, %r23; shr.u32 %r23, %r52, 20; and.b32 %r23, %r23, 1023; cvt.rn.f32.u32 %f111, %r23;\n",
    "    sub.f32 %f109, %f109, %f108; fma.rn.f32 %f108, %f109, %f106, %f108; sub.f32 %f111, %f111, %f110; fma.rn.f32 %f110, %f111, %f106, %f110;\n",
    "    sub.f32 %f110, %f110, %f108; fma.rn.f32 %f24, %f110, %f107, %f108; mul.f32 %f24, %f24, 0f3A802008;\n",
    "    // Continuous multi-signal confidence: w_warp = w_geom * w_photo * w_gain * w_move (ZERO cliffs)\n",
    "    sub.f32 %f108, %f22, %f19; abs.f32 %f75, %f108; fma.rn.f32 %f19, %f108, %f1, %f19; // w_blend.r\n",
    "    sub.f32 %f108, %f23, %f20; abs.f32 %f109, %f108; add.f32 %f75, %f75, %f109; fma.rn.f32 %f20, %f108, %f1, %f20;\n",
    "    sub.f32 %f108, %f24, %f21; abs.f32 %f109, %f108; add.f32 %f75, %f75, %f109; fma.rn.f32 %f21, %f108, %f1, %f21;\n",
    "    sub.f32 %f108, 0f3E851EB8, %f75; mul.f32 %f108, %f108, 0f40C80000; max.f32 %f108, %f108, 0f00000000; min.f32 %f108, %f108, 0f3F800000; // w_photo\n",
    "    add.f32 %f109, %f74, 0f3DF5C28F; sub.f32 %f109, %f109, %f75; mul.f32 %f109, %f109, 0f41200000; max.f32 %f109, %f109, 0f00000000; min.f32 %f109, %f109, 0f3F800000; // w_gain\n",
    "    abs.f32 %f110, %f66; abs.f32 %f111, %f67; add.f32 %f110, %f110, %f111; add.f32 %f110, %f110, 0fBF4CCCCD; mul.f32 %f110, %f110, 0f3F4CCCCD; max.f32 %f110, %f110, 0f00000000; min.f32 %f110, %f110, 0f3F800000; // w_move\n",
    "    mul.f32 %f108, %f108, %f109; mul.f32 %f108, %f108, %f110; mul.f32 %f108, %f108, %f96; // w_warp\n",
    "    sub.f32 %f19, %f19, %f16; fma.rn.f32 %f16, %f19, %f108, %f16;\n",
    "    sub.f32 %f20, %f20, %f17; fma.rn.f32 %f17, %f20, %f108, %f17;\n",
    "    sub.f32 %f21, %f21, %f18; fma.rn.f32 %f18, %f21, %f108, %f18;\n",
    "V2_AFTER_TEMP:\n",
    "    // asinh RGB color/exposure lock\n",
    "    sub.f32 %f16, %f16, %f10; fma.rn.f32 %f16, %f16, %f7, %f10; mul.f32 %f16, %f16, %f4;\n",
    "    sub.f32 %f17, %f17, %f11; fma.rn.f32 %f17, %f17, %f8, %f11; mul.f32 %f17, %f17, %f5;\n",
    "    sub.f32 %f18, %f18, %f12; fma.rn.f32 %f18, %f18, %f9, %f12; mul.f32 %f18, %f18, %f6;\n",
    "    max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f3F800000;\n",
    "    max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    // Spatio-temporal R2 low-discrepancy blue-noise sequence\n",
    "    cvt.rn.f32.u32 %f26, %r18; cvt.rn.f32.u32 %f27, %r19; cvt.rn.f32.u32 %f28, %r14;\n",
    "    mul.f32 %f29, %f26, 0f3F413FFC; fma.rn.f32 %f29, %f27, 0f3F11E137, %f29; fma.rn.f32 %f29, %f28, 0f3F1E377A, %f29;\n",
    "    cvt.rmi.f32.f32 %f30, %f29; sub.f32 %f29, %f29, %f30;\n",
    "    add.f32 %f30, %f29, 0f3F000000; cvt.rmi.f32.f32 %f31, %f30; sub.f32 %f30, %f30, %f31; sub.f32 %f29, %f29, %f30; // [-1,1] R2 blue noise\n",
    "    // Adaptive midtone + dark-fog anti-banding micro-detail (strict pure-black zero guard)\n",
    "    mul.f32 %f25, %f16, 0f3E59B3D0; fma.rn.f32 %f25, %f17, 0f3F371759, %f25; fma.rn.f32 %f25, %f18, 0f3D93DD98, %f25;\n",
    "    sub.f32 %f27, 0f3F800000, %f25; mul.f32 %f30, %f27, %f25; mul.f32 %f30, %f30, 0f40800000;\n",
    "    add.f32 %f31, %f25, 0fBC75C28F; mul.f32 %f31, %f31, 0f41000000; max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000;\n",
    "    mul.f32 %f27, %f27, %f27; mul.f32 %f31, %f31, %f27; fma.rn.f32 %f27, %f31, 0f3F0CCCCD, %f30;\n",
    "    max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    mul.f32 %f26, %f29, %f27; mul.f32 %f26, %f26, %f63;\n",
    "    setp.gt.f32 %p8, %f25, 0f3B83126F; selp.f32 %f26, %f26, 0f00000000, %p8;\n",
    "    add.f32 %f16, %f16, %f26; max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f3F800000;\n",
    "    add.f32 %f17, %f17, %f26; max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    add.f32 %f18, %f18, %f26; max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    setp.eq.u32 %p8, %r13, 0; @%p8 bra V2_SDR_709;\n",
    "    // EOTF gamma 2.2 with pure-black zero guard\n",
    "    setp.le.f32 %p9, %f16, 0f33D6BF95; max.f32 %f28, %f16, 0f33D6BF95; lg2.approx.f32 %f28, %f28; mul.f32 %f28, %f28, 0f400CCCCD; ex2.approx.f32 %f28, %f28; selp.f32 %f28, 0f00000000, %f28, %p9;\n",
    "    setp.le.f32 %p9, %f17, 0f33D6BF95; max.f32 %f29, %f17, 0f33D6BF95; lg2.approx.f32 %f29, %f29; mul.f32 %f29, %f29, 0f400CCCCD; ex2.approx.f32 %f29, %f29; selp.f32 %f29, 0f00000000, %f29, %p9;\n",
    "    setp.le.f32 %p9, %f18, 0f33D6BF95; max.f32 %f30, %f18, 0f33D6BF95; lg2.approx.f32 %f30, %f30; mul.f32 %f30, %f30, 0f400CCCCD; ex2.approx.f32 %f30, %f30; selp.f32 %f30, 0f00000000, %f30, %p9;\n",
    "    // ITU-R BT.2087 Rec.709 -> BT.2020 linear\n",
    "    mul.f32 %f31, %f28, 0f3F209D8B; fma.rn.f32 %f31, %f29, 0f3EA897C8, %f31; fma.rn.f32 %f31, %f30, 0f3D316914, %f31;\n",
    "    mul.f32 %f32, %f28, 0f3D8D82E3; fma.rn.f32 %f32, %f29, 0f3F6B6700, %f32; fma.rn.f32 %f32, %f30, 0f3C3A28F1, %f32;\n",
    "    mul.f32 %f33, %f28, 0f3C864742; fma.rn.f32 %f33, %f29, 0f3DB44051, %f33; fma.rn.f32 %f33, %f30, 0f3F6545BC, %f33;\n",
    "    max.f32 %f31, %f31, 0f00000000; max.f32 %f32, %f32, 0f00000000; max.f32 %f33, %f33, 0f00000000;\n",
    "    // Scene-adaptive BT.2408 smoothstep specular boost\n",
    "    mul.f32 %f34, %f31, 0f3E86809D; fma.rn.f32 %f34, %f32, 0f3F2D9168, %f34; fma.rn.f32 %f34, %f33, 0f3D72E48F, %f34;\n",
    "    sub.f32 %f35, %f34, %f60; mul.f32 %f35, %f35, %f61; max.f32 %f35, %f35, 0f00000000; min.f32 %f35, %f35, 0f3F800000;\n",
    "    mul.f32 %f36, %f35, %f35; fma.rn.f32 %f37, %f35, 0fC0000000, 0f40400000; mul.f32 %f36, %f36, %f37;\n",
    "    fma.rn.f32 %f37, %f36, %f13, 0f434B0000; mul.f32 %f37, %f37, 0f38D1B717;\n",
    "    mul.f32 %f31, %f31, %f37; mul.f32 %f32, %f32, %f37; mul.f32 %f33, %f33, %f37;\n",
    "    // Constant-hue specular desaturation & soft highlight roll-off (prevents yellow/magenta twist)\n",
    "    mul.f32 %f34, %f31, 0f3E86809D; fma.rn.f32 %f34, %f32, 0f3F2D9168, %f34; fma.rn.f32 %f34, %f33, 0f3D72E48F, %f34;\n",
    "    mul.f32 %f35, %f36, %f62;\n",
    "    sub.f32 %f36, %f34, %f31; fma.rn.f32 %f31, %f36, %f35, %f31;\n",
    "    sub.f32 %f36, %f34, %f32; fma.rn.f32 %f32, %f36, %f35, %f32;\n",
    "    sub.f32 %f36, %f34, %f33; fma.rn.f32 %f33, %f36, %f35, %f33;\n",
    "    max.f32 %f35, %f31, %f32; max.f32 %f35, %f35, %f33;\n",
    "    setp.gt.f32 %p9, %f35, 0f3F800000; @!%p9 bra V2_PQ_OETF;\n",
    "    sub.f32 %f36, 0f3F800000, %f34; max.f32 %f36, %f36, 0f00000000;\n",
    "    sub.f32 %f37, %f35, %f34; max.f32 %f37, %f37, 0f358637BD; div.rn.f32 %f36, %f36, %f37;\n",
    "    sub.f32 %f31, %f31, %f34; fma.rn.f32 %f31, %f31, %f36, %f34;\n",
    "    sub.f32 %f32, %f32, %f34; fma.rn.f32 %f32, %f32, %f36, %f34;\n",
    "    sub.f32 %f33, %f33, %f34; fma.rn.f32 %f33, %f33, %f36, %f34;\n",
    "V2_PQ_OETF:\n",
    "    max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000;\n",
    "    max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f3F800000;\n",
    "    max.f32 %f33, %f33, 0f00000000; min.f32 %f33, %f33, 0f3F800000;\n",
    "    setp.le.f32 %p9, %f31, 0f33D6BF95; max.f32 %f38, %f31, 0f33D6BF95; lg2.approx.f32 %f38, %f38; mul.f32 %f38, %f38, 0f3E232000; ex2.approx.f32 %f38, %f38;\n",
    "    fma.rn.f32 %f39, %f38, 0f4196D000, 0f3F560000; fma.rn.f32 %f40, %f38, 0f41958000, 0f3F800000; div.rn.f32 %f39, %f39, %f40;\n",
    "    max.f32 %f39, %f39, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f429DB000; ex2.approx.f32 %f39, %f39; selp.f32 %f41, 0f00000000, %f39, %p9;\n",
    "    setp.le.f32 %p9, %f32, 0f33D6BF95; max.f32 %f38, %f32, 0f33D6BF95; lg2.approx.f32 %f38, %f38; mul.f32 %f38, %f38, 0f3E232000; ex2.approx.f32 %f38, %f38;\n",
    "    fma.rn.f32 %f39, %f38, 0f4196D000, 0f3F560000; fma.rn.f32 %f40, %f38, 0f41958000, 0f3F800000; div.rn.f32 %f39, %f39, %f40;\n",
    "    max.f32 %f39, %f39, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f429DB000; ex2.approx.f32 %f39, %f39; selp.f32 %f42, 0f00000000, %f39, %p9;\n",
    "    setp.le.f32 %p9, %f33, 0f33D6BF95; max.f32 %f38, %f33, 0f33D6BF95; lg2.approx.f32 %f38, %f38; mul.f32 %f38, %f38, 0f3E232000; ex2.approx.f32 %f38, %f38;\n",
    "    fma.rn.f32 %f39, %f38, 0f4196D000, 0f3F560000; fma.rn.f32 %f40, %f38, 0f41958000, 0f3F800000; div.rn.f32 %f39, %f39, %f40;\n",
    "    max.f32 %f39, %f39, 0f33D6BF95; lg2.approx.f32 %f39, %f39; mul.f32 %f39, %f39, 0f429DB000; ex2.approx.f32 %f39, %f39; selp.f32 %f43, 0f00000000, %f39, %p9;\n",
    "    max.f32 %f41, %f41, 0f00000000; min.f32 %f41, %f41, 0f3F800000;\n",
    "    max.f32 %f42, %f42, 0f00000000; min.f32 %f42, %f42, 0f3F800000;\n",
    "    max.f32 %f43, %f43, 0f00000000; min.f32 %f43, %f43, 0f3F800000;\n",
    "    // BT.2020 NCL Y'CbCr + R2 blue-noise sub-LSB PQ shadow dither\n",
    "    mul.f32 %f44, %f41, 0f3E86809D; fma.rn.f32 %f44, %f42, 0f3F2D9168, %f44; fma.rn.f32 %f44, %f43, 0f3D72E48F, %f44;\n",
    "    sub.f32 %f45, %f43, %f44; mul.f32 %f45, %f45, 0f3F0811A2;\n",
    "    sub.f32 %f46, %f41, %f44; mul.f32 %f46, %f46, 0f3F2D9B3D;\n",
    "    mul.f32 %f47, %f29, 0f3F000000;\n",
    "    setp.gt.f32 %p9, %f44, 0f3B03126F; selp.f32 %f47, %f47, 0f00000000, %p9;\n",
    "    fma.rn.f32 %f48, %f44, 0f445B0000, 0f42800000; add.f32 %f48, %f48, %f47;\n",
    "    bra V2_STORE_Y;\n",
    "V2_SDR_709:\n",
    "    mov.f32 %f44, %f25;\n",
    "    mul.f32 %f45, %f16, 0fBDEAA4C8; fma.rn.f32 %f45, %f17, 0fBEC556CE, %f45; fma.rn.f32 %f45, %f18, 0f3F000000, %f45;\n",
    "    mul.f32 %f46, %f16, 0f3F000000; fma.rn.f32 %f46, %f17, 0fBEE886BB, %f46; fma.rn.f32 %f46, %f18, 0fBD3BCA29, %f46;\n",
    "    fma.rn.f32 %f48, %f44, 0f445B0000, 0f42800000;\n",
    "V2_STORE_Y:\n",
    "    // Save (y, cb, cr) for luma-guided 4:2:0 chroma weighting\n",
    "    add.f32 %f84, %f84, %f44;\n",
    "    setp.eq.u32 %p9, %r17, 0; selp.f32 %f87, %f44, %f87, %p9; selp.f32 %f88, %f45, %f88, %p9; selp.f32 %f89, %f46, %f89, %p9;\n",
    "    setp.eq.u32 %p9, %r17, 1; selp.f32 %f90, %f44, %f90, %p9; selp.f32 %f91, %f45, %f91, %p9; selp.f32 %f92, %f46, %f92, %p9;\n",
    "    setp.eq.u32 %p9, %r17, 2; selp.f32 %f93, %f44, %f93, %p9; selp.f32 %f94, %f45, %f94, %p9; selp.f32 %f95, %f46, %f95, %p9;\n",
    "    setp.eq.u32 %p9, %r17, 3; selp.f32 %f14, %f44, %f14, %p9; selp.f32 %f15, %f45, %f15, %p9; selp.f32 %f76, %f46, %f76, %p9;\n",
    "    cvt.rni.u32.f32 %r28, %f48; max.u32 %r28, %r28, 64; min.u32 %r28, %r28, 940; shl.b32 %r28, %r28, 6;\n",
    "    shl.b32 %r29, %r20, 1; cvt.u64.u32 %rd6, %r29; add.u64 %rd6, %rd2, %rd6;\n",
    "    st.global.u16 [%rd6], %r28;\n",
    "    add.u32 %r17, %r17, 1; setp.lt.u32 %p9, %r17, 4; @%p9 bra V2_QUAD;\n",
    "    // Luma-guided 4:2:0 chroma weighting: w_i = 1 / (1 + 8 * |y_i - y_avg|)\n",
    "    mul.f32 %f84, %f84, 0f3E800000;\n",
    "    sub.f32 %f47, %f87, %f84; abs.f32 %f47, %f47; fma.rn.f32 %f47, %f47, 0f41000000, 0f3F800000; rcp.approx.f32 %f47, %f47;\n",
    "    mul.f32 %f85, %f88, %f47; mul.f32 %f86, %f89, %f47; mov.f32 %f48, %f47;\n",
    "    sub.f32 %f47, %f90, %f84; abs.f32 %f47, %f47; fma.rn.f32 %f47, %f47, 0f41000000, 0f3F800000; rcp.approx.f32 %f47, %f47;\n",
    "    fma.rn.f32 %f85, %f91, %f47, %f85; fma.rn.f32 %f86, %f92, %f47, %f86; add.f32 %f48, %f48, %f47;\n",
    "    sub.f32 %f47, %f93, %f84; abs.f32 %f47, %f47; fma.rn.f32 %f47, %f47, 0f41000000, 0f3F800000; rcp.approx.f32 %f47, %f47;\n",
    "    fma.rn.f32 %f85, %f94, %f47, %f85; fma.rn.f32 %f86, %f95, %f47, %f86; add.f32 %f48, %f48, %f47;\n",
    "    sub.f32 %f47, %f14, %f84; abs.f32 %f47, %f47; fma.rn.f32 %f47, %f47, 0f41000000, 0f3F800000; rcp.approx.f32 %f47, %f47;\n",
    "    fma.rn.f32 %f85, %f15, %f47, %f85; fma.rn.f32 %f86, %f76, %f47, %f86; add.f32 %f48, %f48, %f47;\n",
    "    div.rn.f32 %f85, %f85, %f48; fma.rn.f32 %f85, %f85, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r30, %f85; max.u32 %r30, %r30, 64; min.u32 %r30, %r30, 960; shl.b32 %r30, %r30, 6;\n",
    "    div.rn.f32 %f86, %f86, %f48; fma.rn.f32 %f86, %f86, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r31, %f86; max.u32 %r31, %r31, 64; min.u32 %r31, %r31, 960; shl.b32 %r31, %r31, 6;\n",
    "    mad.lo.u32 %r32, %r8, %r11, %r4; shl.b32 %r32, %r32, 2; cvt.u64.u32 %rd7, %r32; add.u64 %rd7, %rd3, %rd7;\n",
    "    st.global.u16 [%rd7], %r30; st.global.u16 [%rd7+2], %r31;\n",
    "V2_DONE:\n",
    "    ret;\n",
    "}\n\0",
);

/// Stage E2: Reusable CUDA PTX converter from Real-ESRGAN 4x RGB24 into 4K/1080p 10-bit `P010LE`
/// using contiguous `d_p010` (`dw*dh*3`) for zero-copy Direct NVENC encoding.
pub struct EsrganRgbToP010Cuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_esr: usize,
    stream: usize,
    d_prev: u64,
    d_cur: u64,
    d_p010: u64,
    alloc_rgb_bytes: usize,
    alloc_dw: usize,
    alloc_dh: usize,
    has_prev: bool,
}

impl EsrganRgbToP010Cuda {
    pub fn try_init(ew: usize, eh: usize, dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_esrgan_p010(ew, eh, dw, dh)
    }

    fn try_init_esrgan_p010(ew: usize, eh: usize, dw: usize, dh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_VSR_ESRGAN_4K_PTX.as_bytes()).ok()?;
        let fn_esr = rt.get_fn(module, b"hc_esrgan_rgb4x_to_p010_4k\0").ok()?;
        let stream = rt.create_stream().unwrap_or(0);
        let rgb_bytes = ew.max(4) * eh.max(4) * 3;
        let d_prev = rt.alloc_u64(rgb_bytes).ok()?;
        let d_cur = rt.alloc_u64(rgb_bytes).ok()?;
        let d_p010 = rt.alloc_u64(dw.max(16) * dh.max(16) * 3).ok()?;
        Some(Self {
            rt, module, fn_esr, stream, d_prev, d_cur, d_p010,
            alloc_rgb_bytes: rgb_bytes, alloc_dw: dw.max(16), alloc_dh: dh.max(16), has_prev: false,
        })
    }

    pub fn d_p010_ptr(&self) -> u64 {
        self.d_p010
    }

    pub fn d_rgb_prev_ptr(&self) -> u64 {
        self.d_prev
    }

    pub fn d_rgb_cur_ptr(&self) -> u64 {
        self.d_cur
    }

    pub fn upload_next_rgb(&mut self, rgb24: &[u8], ew: usize, eh: usize) -> Result<(), String> {
        let need = ew * eh * 3;
        if rgb24.len() < need || need > self.alloc_rgb_bytes {
            return Err("upload_next_rgb buffer mismatch".to_string());
        }
        std::mem::swap(&mut self.d_prev, &mut self.d_cur);
        self.rt.htod_slice(self.d_cur, &rgb24[..need])?;
        self.has_prev = true;
        Ok(())
    }

    pub fn upload_initial_pair(&mut self, rgb_prev: &[u8], rgb_cur: &[u8], ew: usize, eh: usize) -> Result<(), String> {
        let need = ew * eh * 3;
        if rgb_prev.len() < need || rgb_cur.len() < need || need > self.alloc_rgb_bytes {
            return Err("upload_initial_pair buffer mismatch".to_string());
        }
        self.rt.htod_slice(self.d_prev, &rgb_prev[..need])?;
        self.rt.htod_slice(self.d_cur, &rgb_cur[..need])?;
        self.has_prev = true;
        Ok(())
    }

    pub fn reset_prev(&mut self) {
        self.has_prev = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_device_p010(
        &self, ew: usize, eh: usize, dw: usize, dh: usize, alpha: f32, temp_str: f32, peak_nits: f32,
        hdr_en: bool, gain_rgb: [f32; 3], contrast_rgb: [f32; 3], mean_rgb: [f32; 3], frame_idx: u32,
    ) -> Result<u64, String> {
        self.esrgan_render_device_p010(ew, eh, dw, dh, alpha, temp_str, peak_nits, hdr_en, gain_rgb, contrast_rgb, mean_rgb, frame_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn esrgan_render_device_p010(
        &self,
        ew: usize,
        eh: usize,
        dw: usize,
        dh: usize,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        gain_rgb: [f32; 3],
        contrast_rgb: [f32; 3],
        mean_rgb: [f32; 3],
        frame_idx: u32,
    ) -> Result<u64, String> {
        if dw > self.alloc_dw || dh > self.alloc_dh {
            return Err("render_to_device_p010 buffer mismatch".to_string());
        }
        let mut p_prev = if self.has_prev { self.d_prev } else { 0u64 };
        let mut p_cur = self.d_cur;
        let mut p_oy = self.d_p010;
        let mut p_ouv = self.d_p010 + (dw * dh * 2) as u64;
        let (mut ew_u, mut eh_u, mut dw_u, mut dh_u) = (ew as u32, eh as u32, dw as u32, dh as u32);
        let (mut alpha_f, mut temp_f, mut peak_f) = (alpha, temp_str, peak_nits);
        let mut hdr_u = if hdr_en { 1u32 } else { 0u32 };
        let (mut gr, mut gg, mut gb) = (gain_rgb[0], gain_rgb[1], gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (contrast_rgb[0], contrast_rgb[1], contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (mean_rgb[0], mean_rgb[1], mean_rgb[2]);
        let mut fi = frame_idx;
        let mut params: [*mut c_void; 22] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_oy as *mut _ as *mut c_void,
            &mut p_ouv as *mut _ as *mut c_void,
            &mut ew_u as *mut _ as *mut c_void,
            &mut eh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void,
            &mut temp_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        let grid = [(dw_u / 2).div_ceil(16), (dh_u / 2).div_ceil(16), 1];
        // SAFETY: Exact 22-param PTX signature; device buffers match ew*eh*3 and contiguous P010LE dw*dh*3.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_esr, grid, [16, 16, 1], 0, self.stream, &mut params)?;
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        Ok(self.d_p010)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn convert_to_p010(
        &self,
        ew: usize,
        eh: usize,
        dw: usize,
        dh: usize,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        gain_rgb: [f32; 3],
        contrast_rgb: [f32; 3],
        mean_rgb: [f32; 3],
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        let need = dw * dh * 3;
        if out_p010.len() < need {
            return Err("convert_to_p010 buffer mismatch".to_string());
        }
        let d_ptr = self.render_to_device_p010(
            ew, eh, dw, dh, alpha, temp_str, peak_nits, hdr_en,
            gain_rgb, contrast_rgb, mean_rgb, frame_idx,
        )?;
        self.rt.dtoh_slice(&mut out_p010[..need], d_ptr)
    }
}

impl Drop for EsrganRgbToP010Cuda {
    fn drop(&mut self) {
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        for p in [self.d_prev, self.d_cur, self.d_p010] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

fn esr_cpu_pq_oetf(l: f32) -> f32 {
    if l <= 1.0e-7 {
        return 0.0;
    }
    let y = l.clamp(1.0e-7, 1.0).powf(0.15930176);
    let num = 0.8359375 + 18.8515625 * y;
    let den = 1.0 + 18.6875 * y;
    (num / den).max(1.0e-7).powf(78.84375).clamp(0.0, 1.0)
}

/// CPU parity fallback for `EsrganRgbToP010Cuda::convert_to_p010` when CUDA is unavailable.
#[allow(clippy::too_many_arguments)]
pub fn hc_esr_rgb4x_to_p010_cpu_fallback(
    rgb_prev: Option<&[u8]>,
    rgb_cur: &[u8],
    ew: usize,
    eh: usize,
    dw: usize,
    dh: usize,
    alpha: f32,
    temp_str: f32,
    peak_nits: f32,
    hdr_en: bool,
    gain_rgb: [f32; 3],
    contrast_rgb: [f32; 3],
    mean_rgb: [f32; 3],
    out_p010: &mut [u8],
) {
    let dy_b = dw * dh * 2;
    let duv_b = dw * (dh / 2) * 2;
    if ew == 0 || eh == 0 || dw < 2 || dh < 2 || rgb_cur.len() < ew * eh * 3 || out_p010.len() < dy_b + duv_b {
        return;
    }
    let sample = |buf: &[u8], ox: usize, oy: usize| -> [f32; 3] {
        let fx = (((ox as f32) + 0.5) * (ew as f32) / (dw as f32) - 0.5).max(0.0);
        let fy = (((oy as f32) + 0.5) * (eh as f32) / (dh as f32) - 0.5).max(0.0);
        let x0 = (fx.floor() as usize).min(ew - 1);
        let y0 = (fy.floor() as usize).min(eh - 1);
        let x1 = (x0 + 1).min(ew - 1);
        let y1 = (y0 + 1).min(eh - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let o00 = (y0 * ew + x0) * 3;
        let o10 = (y0 * ew + x1) * 3;
        let o01 = (y1 * ew + x0) * 3;
        let o11 = (y1 * ew + x1) * 3;
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            out[c] = buf[o00 + c] as f32 * w00
                + buf[o10 + c] as f32 * w10
                + buf[o01 + c] as f32 * w01
                + buf[o11 + c] as f32 * w11;
        }
        out
    };
    let peak_d = (peak_nits - 203.0).max(0.0);
    let cadence_on = rgb_prev.is_some() && alpha > 0.001 && alpha < 0.999;
    let temp_on = rgb_prev.is_some() && !cadence_on && temp_str > 0.001;
    let (cw, ch) = (dw / 2, dh / 2);
    for qy in 0..ch {
        for qx in 0..cw {
            let (mut cb_acc, mut cr_acc) = (0.0f32, 0.0f32);
            for q in 0..4usize {
                let ox = qx * 2 + (q & 1);
                let oy = qy * 2 + (q >> 1);
                let mut rgb = sample(rgb_cur, ox, oy);
                if let Some(prev) = rgb_prev {
                    if prev.len() >= ew * eh * 3 {
                        if cadence_on {
                            let p = sample(prev, ox, oy);
                            for c in 0..3 {
                                rgb[c] = p[c] + (rgb[c] - p[c]) * alpha;
                            }
                        } else if temp_on {
                            let p = sample(prev, ox, oy);
                            let diff = ((rgb[0] - p[0]).abs() + (rgb[1] - p[1]).abs() + (rgb[2] - p[2]).abs()) / 3.0;
                            let w = ((18.0 - diff) / 18.0).clamp(0.0, 1.0) * temp_str;
                            for c in 0..3 {
                                rgb[c] += (p[c] - rgb[c]) * w;
                            }
                        }
                    }
                }
                for c in 0..3 {
                    let v = rgb[c] / 255.0;
                    rgb[c] = (((v - mean_rgb[c]) * contrast_rgb[c] + mean_rgb[c]) * gain_rgb[c]).clamp(0.0, 1.0);
                }
                let (yq, cb, cr) = if hdr_en {
                    let lin = |x: f32| if x <= 1.0e-7 { 0.0 } else { x.powf(2.2) };
                    let (rl, gl, bl) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
                    let mut r20 = (0.6274039 * rl + 0.3292830 * gl + 0.0433131 * bl).max(0.0);
                    let mut g20 = (0.0690973 * rl + 0.9195404 * gl + 0.0113623 * bl).max(0.0);
                    let mut b20 = (0.0163914 * rl + 0.0880133 * gl + 0.8955953 * bl).max(0.0);
                    let y20 = 0.2627 * r20 + 0.6780 * g20 + 0.0593 * b20;
                    let t = ((y20 - 0.55) / 0.35).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    let gain = (203.0 + peak_d * s) / 10_000.0;
                    r20 = (r20 * gain).min(1.0);
                    g20 = (g20 * gain).min(1.0);
                    b20 = (b20 * gain).min(1.0);
                    let (rp, gp, bp) = (esr_cpu_pq_oetf(r20), esr_cpu_pq_oetf(g20), esr_cpu_pq_oetf(b20));
                    let yp = 0.2627 * rp + 0.6780 * gp + 0.0593 * bp;
                    (yp, (bp - yp) / 1.8814, (rp - yp) / 1.4746)
                } else {
                    let y7 = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    let cb = -0.11457211 * rgb[0] - 0.38542789 * rgb[1] + 0.5 * rgb[2];
                    let cr = 0.5 * rgb[0] - 0.45415291 * rgb[1] - 0.04584709 * rgb[2];
                    (y7, cb, cr)
                };
                cb_acc += cb;
                cr_acc += cr;
                let y10 = ((64.0 + yq * 876.0).round() as i32).clamp(64, 940) as u16;
                let yo = (oy * dw + ox) * 2;
                out_p010[yo..yo + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
            }
            let cb10 = ((512.0 + (cb_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let cr10 = ((512.0 + (cr_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let uvo = dy_b + (qy * cw + qx) * 4;
            out_p010[uvo..uvo + 2].copy_from_slice(&(cb10 << 6).to_le_bytes());
            out_p010[uvo + 2..uvo + 4].copy_from_slice(&(cr10 << 6).to_le_bytes());
        }
    }
}

/// Stage V2+: Zero-copy D3D11 `R10G10B10A2` -> CUDA contiguous 10-bit `P010LE` converter
/// with async stream, 1048B GPU stats/histogram/saliency reducer, Curved Ada OFA, and HyperTSR 2.0.
pub struct VsrR10ToP010Cuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_stats: usize,
    fn_stats_v2: usize,
    fn_vsr: usize,
    fn_vsr_v2: usize,
    stream: usize,
    d_r10: [u64; 2],
    d_stats: u64,
    d_hist: u64,
    d_luma: u64,
    d_p010: u64,
    dw: usize,
    dh: usize,
    prev_slot: usize,
    cur_slot: usize,
    has_cur: bool,
    has_prev: bool,
    cu_d3d_res: Option<usize>,
}

/// Parameters for `VsrR10ToP010Cuda::render_v2_to_device_p010` (leaf struct, no external crate deps).
#[derive(Clone, Copy, Debug)]
pub struct VsrV2RenderParams {
    pub d_flow_fwd: u64,
    pub d_cost_fwd: u64,
    pub d_flow_bwd: u64,
    pub d_cost_bwd: u64,
    pub d_flow_prev: u64,
    pub grid_w: u32,
    pub grid_h: u32,
    pub flow_stride: u32,
    pub cost_stride: u32,
    pub alpha: f32,
    pub tsr_str: f32,
    pub peak_nits: f32,
    pub knee_start: f32,
    pub knee_inv_w: f32,
    pub sat_roll: f32,
    pub micro_str: f32,
    pub hdr_en: bool,
    pub gain_rgb: [f32; 3],
    pub contrast_rgb: [f32; 3],
    pub mean_rgb: [f32; 3],
    pub frame_idx: u32,
}

impl VsrR10ToP010Cuda {
    pub fn try_init(dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_vsr_r10_p010(dw, dh)
    }

    fn try_init_vsr_r10_p010(dw: usize, dh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_VSR_ESRGAN_4K_PTX.as_bytes()).ok()?;
        let fn_stats = rt.get_fn(module, b"hc_r10_frame_stats\0").ok()?;
        let fn_stats_v2 = rt.get_fn(module, b"hc_r10_frame_stats_v2\0").ok()?;
        let fn_vsr = rt.get_fn(module, b"hc_vsr_r10_to_p010_4k\0").ok()?;
        let fn_vsr_v2 = rt.get_fn(module, b"hc_vsr_r10_to_p010_4k_v2\0").ok()?;
        let stream = rt.create_stream().unwrap_or(0);
        let r10_bytes = dw.max(16) * dh.max(16) * 4;
        let d_r10_0 = rt.alloc_u64(r10_bytes).ok()?;
        let d_r10_1 = match rt.alloc_u64(r10_bytes) {
            Ok(p) => p,
            Err(_) => {
                rt.free(d_r10_0);
                rt.unload_module(module);
                return None;
            }
        };
        let d_stats = rt.alloc_u64(24).ok()?;
        let d_hist = rt.alloc_u64(256).ok()?;
        let d_luma = rt.alloc_u64(768).ok()?;
        let d_p010 = rt.alloc_u64(dw.max(16) * dh.max(16) * 3).ok()?;
        Some(Self {
            rt,
            module,
            fn_stats,
            fn_stats_v2,
            fn_vsr,
            fn_vsr_v2,
            stream,
            d_r10: [d_r10_0, d_r10_1],
            d_stats,
            d_hist,
            d_luma,
            d_p010,
            dw: dw.max(16),
            dh: dh.max(16),
            prev_slot: 0,
            cur_slot: 0,
            has_cur: false,
            has_prev: false,
            cu_d3d_res: None,
        })
    }

    pub fn d_p010_ptr(&self) -> u64 {
        self.d_p010
    }

    pub fn d_r10_prev_ptr(&self) -> u64 {
        if self.has_prev && self.prev_slot != self.cur_slot {
            self.d_r10[self.prev_slot]
        } else {
            0
        }
    }

    pub fn d_r10_cur_ptr(&self) -> u64 {
        self.d_r10[self.cur_slot]
    }

    pub fn next_write_r10_ptr(&self) -> u64 {
        if !self.has_cur {
            self.d_r10[0]
        } else {
            self.d_r10[self.cur_slot ^ 1]
        }
    }

    pub fn commit_written_r10_v2(&mut self) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        if !self.has_cur {
            self.prev_slot = 0;
            self.cur_slot = 0;
            self.has_cur = true;
            self.has_prev = false;
        } else {
            let next = self.cur_slot ^ 1;
            self.prev_slot = self.cur_slot;
            self.cur_slot = next;
            self.has_prev = true;
        }
        self.compute_cur_stats_v2()
    }

    pub fn render_v2_to_host_p010(&self, p: &VsrV2RenderParams, out_p010: &mut [u8]) -> Result<(), String> {
        let need = self.dw * self.dh * 3;
        if out_p010.len() < need {
            return Err("render_v2_to_host_p010 buffer too small".to_string());
        }
        let d_ptr = self.render_v2_to_device_p010(p)?;
        self.rt.dtoh_slice(&mut out_p010[..need], d_ptr)
    }

    /// Registers a `D3D11_USAGE_DEFAULT` `R10G10B10A2` texture for zero-copy VRAM->CUDA transfers.
    ///
    /// # Safety
    /// `d3d11_tex` must be a valid `ID3D11Texture2D*` kept alive until `unregister_d3d11_output()` is called.
    pub unsafe fn register_d3d11_output(&mut self, d3d11_tex: *mut c_void) -> bool {
        self.register_d3d11_vsr_output(d3d11_tex)
    }

    unsafe fn register_d3d11_vsr_output(&mut self, d3d11_tex: *mut c_void) -> bool {
        self.unregister_d3d11_output();
        match self.rt.d3d11_register_resource(d3d11_tex) {
            Ok(res) => {
                self.cu_d3d_res = Some(res);
                true
            }
            Err(_) => false,
        }
    }

    /// Explicitly unregisters the D3D11 graphics resource BEFORE releasing the D3D11 device/texture.
    pub fn unregister_d3d11_output(&mut self) {
        if let Some(res) = self.cu_d3d_res.take() {
            self.rt.d3d11_unregister_resource(res);
        }
    }

    pub fn has_zero_copy_d3d11(&self) -> bool {
        self.cu_d3d_res.is_some()
    }

    pub fn reset_prev(&mut self) {
        self.has_prev = false;
    }

    /// Zero-copy `BalTrit64` static-frame reuse: keeps `cur_slot` holding the last upscaled frame
    /// without any GPU transfer or slot regression.
    pub fn reuse_prev_slot(&mut self) {
        self.has_prev = false;
    }

    fn compute_cur_stats(&self) -> Result<[f32; 6], String> {
        let mut p_r10 = self.d_r10[self.cur_slot];
        let mut p_out = self.d_stats;
        let mut w_u = self.dw as u32;
        let mut h_u = self.dh as u32;
        let mut params: [*mut c_void; 4] = [
            &mut p_r10 as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Exact 4-param PTX signature; d_stats is 6x f32 (24 bytes).
        unsafe {
            self.rt.launch_kernel(self.fn_stats, [1, 1, 1], [32, 24, 1], 0, &mut params)?;
        }
        self.rt.sync()?;
        let mut raw = [0u8; 24];
        self.rt.dtoh_slice(&mut raw, self.d_stats)?;
        let mut out = [0.0f32; 6];
        for i in 0..6 {
            out[i] = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
        }
        Ok(out)
    }

    fn compute_cur_stats_v2(&self) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let mut p_r10 = self.d_r10[self.cur_slot];
        let mut p_sums = self.d_stats;
        let mut p_hist = self.d_hist;
        let mut p_luma = self.d_luma;
        let mut w_u = self.dw as u32;
        let mut h_u = self.dh as u32;
        let mut params: [*mut c_void; 6] = [
            &mut p_r10 as *mut _ as *mut c_void,
            &mut p_sums as *mut _ as *mut c_void,
            &mut p_hist as *mut _ as *mut c_void,
            &mut p_luma as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Exact 6-param PTX signature; d_stats=24B, d_hist=256B, d_luma=768B.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_stats_v2, [1, 1, 1], [32, 24, 1], 0, self.stream, &mut params)?;
        }
        let mut raw_s = [0u8; 24];
        let mut raw_h = [0u8; 256];
        let mut luma = [0u8; 768];
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        self.rt.dtoh_slice(&mut raw_s, self.d_stats)?;
        self.rt.dtoh_slice(&mut raw_h, self.d_hist)?;
        self.rt.dtoh_slice(&mut luma, self.d_luma)?;
        let mut sums = [0.0f32; 6];
        for i in 0..6 {
            sums[i] = f32::from_le_bytes([raw_s[i * 4], raw_s[i * 4 + 1], raw_s[i * 4 + 2], raw_s[i * 4 + 3]]);
        }
        let mut hist = [0u32; 64];
        for i in 0..64 {
            hist[i] = u32::from_le_bytes([raw_h[i * 4], raw_h[i * 4 + 1], raw_h[i * 4 + 2], raw_h[i * 4 + 3]]);
        }
        Ok((sums, hist, luma))
    }

    /// Copies the registered D3D11 texture in VRAM and returns `(sums[6], hist[64], luma_32x24)`.
    pub fn ingest_from_d3d11_v2(&mut self) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let cu_res = self
            .cu_d3d_res
            .ok_or_else(|| "d3d11 output texture not registered with CUDA".to_string())?;
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt.d3d11_copy_subresource_to_dev_on_stream(
            cu_res,
            self.d_r10[next],
            self.dw * 4,
            self.dh,
            self.stream,
        )?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.compute_cur_stats_v2()
    }

    /// Copies the registered D3D11 `R10G10B10A2` texture inside VRAM into `d_r10[next]` and returns 6 RGB sums.
    pub fn ingest_from_d3d11(&mut self) -> Result<[f32; 6], String> {
        let cu_res = self
            .cu_d3d_res
            .ok_or_else(|| "d3d11 output texture not registered with CUDA".to_string())?;
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt
            .d3d11_copy_subresource_to_dev(cu_res, self.d_r10[next], self.dw * 4, self.dh)?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.compute_cur_stats()
    }

    /// Host-buffer fallback returning v2 `(sums, hist, luma_32x24)`.
    pub fn ingest_from_host_r10_v2(&mut self, r10_bytes: &[u8]) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("ingest_from_host_r10_v2 buffer too small".to_string());
        }
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt.htod_slice(self.d_r10[next], &r10_bytes[..need])?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.compute_cur_stats_v2()
    }

    /// Host-buffer fallback for frame 0 returning v2 `(sums, hist, luma_32x24)`.
    pub fn upload_first_host_r10_v2(&mut self, r10_bytes: &[u8]) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("upload_first_host_r10_v2 buffer too small".to_string());
        }
        self.prev_slot = 0;
        self.cur_slot = 0;
        self.has_cur = true;
        self.has_prev = false;
        self.rt.htod_slice(self.d_r10[0], &r10_bytes[..need])?;
        self.compute_cur_stats_v2()
    }

    /// Host-buffer fallback when CUDA-D3D11 interop is unavailable.
    pub fn ingest_from_host_r10(&mut self, r10_bytes: &[u8]) -> Result<[f32; 6], String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("ingest_from_host_r10 buffer too small".to_string());
        }
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt.htod_slice(self.d_r10[next], &r10_bytes[..need])?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.compute_cur_stats()
    }

    /// Uploads an initial single R10G10B10A2 frame without marking a prior frame valid.
    pub fn upload_first_host_r10(&mut self, r10_bytes: &[u8]) -> Result<[f32; 6], String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("upload_first_host_r10 buffer too small".to_string());
        }
        self.prev_slot = 0;
        self.cur_slot = 0;
        self.has_cur = true;
        self.has_prev = false;
        self.rt.htod_slice(self.d_r10[0], &r10_bytes[..need])?;
        self.compute_cur_stats()
    }

    /// Marks the current slot as the first valid frame (used for `ingest_from_d3d11` frame 0).
    pub fn mark_frame0_ready(&mut self) {
        self.prev_slot = self.cur_slot;
        self.has_cur = true;
        self.has_prev = false;
    }

    /// Stages 2+3+4 zero-copy render into contiguous `d_p010` (`dw*dh*3`), returning `CUdeviceptr`.
    pub fn render_v2_to_device_p010(&self, p: &VsrV2RenderParams) -> Result<u64, String> {
        let mut p_prev = if self.has_prev && self.prev_slot != self.cur_slot {
            self.d_r10[self.prev_slot]
        } else {
            0u64
        };
        let mut p_cur = self.d_r10[self.cur_slot];
        let mut p_oy = self.d_p010;
        let mut p_ouv = self.d_p010 + (self.dw * self.dh * 2) as u64;
        let mut p_ff = p.d_flow_fwd;
        let mut p_cf = p.d_cost_fwd;
        let mut p_fb = p.d_flow_bwd;
        let mut p_cb = p.d_cost_bwd;
        let mut p_fp = p.d_flow_prev;
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let (mut gw_u, mut gh_u) = (p.grid_w, p.grid_h);
        let (mut fs_u, mut cs_u) = (p.flow_stride, p.cost_stride);
        let (mut alpha_f, mut tsr_f, mut peak_f) = (p.alpha, p.tsr_str, p.peak_nits);
        let (mut ks_f, mut kiw_f, mut sr_f, mut ms_f) = (p.knee_start, p.knee_inv_w, p.sat_roll, p.micro_str);
        let mut hdr_u = if p.hdr_en { 1u32 } else { 0u32 };
        let (mut gr, mut gg, mut gb) = (p.gain_rgb[0], p.gain_rgb[1], p.gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (p.contrast_rgb[0], p.contrast_rgb[1], p.contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (p.mean_rgb[0], p.mean_rgb[1], p.mean_rgb[2]);
        let mut fi = p.frame_idx;
        let mut params: [*mut c_void; 33] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_oy as *mut _ as *mut c_void,
            &mut p_ouv as *mut _ as *mut c_void,
            &mut p_ff as *mut _ as *mut c_void,
            &mut p_cf as *mut _ as *mut c_void,
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_fp as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut gw_u as *mut _ as *mut c_void,
            &mut gh_u as *mut _ as *mut c_void,
            &mut fs_u as *mut _ as *mut c_void,
            &mut cs_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void,
            &mut tsr_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut ks_f as *mut _ as *mut c_void,
            &mut kiw_f as *mut _ as *mut c_void,
            &mut sr_f as *mut _ as *mut c_void,
            &mut ms_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        let grid = [(dw_u / 2).div_ceil(16), (dh_u / 2).div_ceil(16), 1];
        // SAFETY: Exact 33-param PTX signature matching hc_vsr_r10_to_p010_4k_v2.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_vsr_v2, grid, [16, 16, 1], 0, self.stream, &mut params)?;
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        Ok(self.d_p010)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn convert_to_p010(
        &self,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        gain_rgb: [f32; 3],
        contrast_rgb: [f32; 3],
        mean_rgb: [f32; 3],
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        let need = self.dw * self.dh * 3;
        if out_p010.len() < need {
            return Err("vsr convert_to_p010 output too small".to_string());
        }
        let mut p_prev = if self.has_prev && self.prev_slot != self.cur_slot {
            self.d_r10[self.prev_slot]
        } else {
            0u64
        };
        let mut p_cur = self.d_r10[self.cur_slot];
        let mut p_oy = self.d_p010;
        let mut p_ouv = self.d_p010 + (self.dw * self.dh * 2) as u64;
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let (mut alpha_f, mut temp_f, mut peak_f) = (alpha, temp_str, peak_nits);
        let mut hdr_u = if hdr_en { 1u32 } else { 0u32 };
        let (mut gr, mut gg, mut gb) = (gain_rgb[0], gain_rgb[1], gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (contrast_rgb[0], contrast_rgb[1], contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (mean_rgb[0], mean_rgb[1], mean_rgb[2]);
        let mut fi = frame_idx;
        let mut params: [*mut c_void; 20] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_oy as *mut _ as *mut c_void,
            &mut p_ouv as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void,
            &mut temp_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        let grid = [(dw_u / 2).div_ceil(16), (dh_u / 2).div_ceil(16), 1];
        // SAFETY: Exact 20-param PTX signature; device buffers match dw*dh*4 and contiguous P010LE dw*dh*3.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_vsr, grid, [16, 16, 1], 0, self.stream, &mut params)?;
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        self.rt.dtoh_slice(&mut out_p010[..need], self.d_p010)
    }
}

impl Drop for VsrR10ToP010Cuda {
    fn drop(&mut self) {
        self.unregister_d3d11_output();
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        for p in [self.d_r10[0], self.d_r10[1], self.d_stats, self.d_hist, self.d_luma, self.d_p010] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// CPU parity fallback for `VsrR10ToP010Cuda::convert_to_p010`.
#[allow(clippy::too_many_arguments)]
pub fn hc_vsr_r10_to_p010_cpu_fallback(
    r10_prev: Option<&[u8]>,
    r10_cur: &[u8],
    dw: usize,
    dh: usize,
    alpha: f32,
    temp_str: f32,
    peak_nits: f32,
    hdr_en: bool,
    gain_rgb: [f32; 3],
    contrast_rgb: [f32; 3],
    mean_rgb: [f32; 3],
    out_p010: &mut [u8],
) {
    let dy_b = dw * dh * 2;
    let duv_b = dw * (dh / 2) * 2;
    if dw < 2 || dh < 2 || r10_cur.len() < dw * dh * 4 || out_p010.len() < dy_b + duv_b {
        return;
    }
    let read_rgb = |buf: &[u8], idx: usize| -> [f32; 3] {
        let o = idx * 4;
        let w = u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        [
            (w & 1023) as f32 / 1023.0,
            ((w >> 10) & 1023) as f32 / 1023.0,
            ((w >> 20) & 1023) as f32 / 1023.0,
        ]
    };
    let peak_d = (peak_nits - 203.0).max(0.0);
    let cadence_on = r10_prev.is_some() && alpha > 0.001 && alpha < 0.999;
    let temp_on = r10_prev.is_some() && !cadence_on && temp_str > 0.001;
    let (cw, ch) = (dw / 2, dh / 2);
    for qy in 0..ch {
        for qx in 0..cw {
            let (mut cb_acc, mut cr_acc) = (0.0f32, 0.0f32);
            for q in 0..4usize {
                let ox = qx * 2 + (q & 1);
                let oy = qy * 2 + (q >> 1);
                let idx = oy * dw + ox;
                let mut rgb = read_rgb(r10_cur, idx);
                if let Some(prev) = r10_prev {
                    if prev.len() >= dw * dh * 4 {
                        if cadence_on {
                            let p = read_rgb(prev, idx);
                            for c in 0..3 {
                                rgb[c] = p[c] + (rgb[c] - p[c]) * alpha;
                            }
                        } else if temp_on {
                            let p = read_rgb(prev, idx);
                            let diff = ((rgb[0] - p[0]).abs() + (rgb[1] - p[1]).abs() + (rgb[2] - p[2]).abs()) / 3.0;
                            let w = ((0.07 - diff) / 0.07).clamp(0.0, 1.0) * temp_str;
                            for c in 0..3 {
                                rgb[c] += (p[c] - rgb[c]) * w;
                            }
                        }
                    }
                }
                for c in 0..3 {
                    rgb[c] = (((rgb[c] - mean_rgb[c]) * contrast_rgb[c] + mean_rgb[c]) * gain_rgb[c]).clamp(0.0, 1.0);
                }
                let (yq, cb, cr) = if hdr_en {
                    let lin = |x: f32| if x <= 1.0e-7 { 0.0 } else { x.powf(2.2) };
                    let (rl, gl, bl) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
                    let mut r20 = (0.6274039 * rl + 0.3292830 * gl + 0.0433131 * bl).max(0.0);
                    let mut g20 = (0.0690973 * rl + 0.9195404 * gl + 0.0113623 * bl).max(0.0);
                    let mut b20 = (0.0163914 * rl + 0.0880133 * gl + 0.8955953 * bl).max(0.0);
                    let y20 = 0.2627 * r20 + 0.6780 * g20 + 0.0593 * b20;
                    let t = ((y20 - 0.55) / 0.35).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    let gain = (203.0 + peak_d * s) / 10_000.0;
                    r20 = (r20 * gain).min(1.0);
                    g20 = (g20 * gain).min(1.0);
                    b20 = (b20 * gain).min(1.0);
                    let (rp, gp, bp) = (esr_cpu_pq_oetf(r20), esr_cpu_pq_oetf(g20), esr_cpu_pq_oetf(b20));
                    let yp = 0.2627 * rp + 0.6780 * gp + 0.0593 * bp;
                    (yp, (bp - yp) / 1.8814, (rp - yp) / 1.4746)
                } else {
                    let y7 = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    let cb = -0.11457211 * rgb[0] - 0.38542789 * rgb[1] + 0.5 * rgb[2];
                    let cr = 0.5 * rgb[0] - 0.45415291 * rgb[1] - 0.04584709 * rgb[2];
                    (y7, cb, cr)
                };
                cb_acc += cb;
                cr_acc += cr;
                let y10 = ((64.0 + yq * 876.0).round() as i32).clamp(64, 940) as u16;
                let yo = (oy * dw + ox) * 2;
                out_p010[yo..yo + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
            }
            let cb10 = ((512.0 + (cb_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let cr10 = ((512.0 + (cr_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let uvo = dy_b + (qy * cw + qx) * 4;
            out_p010[uvo..uvo + 2].copy_from_slice(&(cb10 << 6).to_le_bytes());
            out_p010[uvo + 2..uvo + 4].copy_from_slice(&(cr10 << 6).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clarity_esrgan_rgb4x_to_p010_colors_and_gpu_cpu_parity() {
        let (ew, eh, dw, dh) = (8usize, 2usize, 8usize, 2usize);
        // 4 swatches x 2px wide: black, saturated red (230,26,26), diffuse white (255,255,255), mid gray (128,128,128)
        let swatches: [[u8; 3]; 4] = [
            [0, 0, 0],
            [230, 26, 26],
            [255, 255, 255],
            [128, 128, 128],
        ];
        let mut rgb = vec![0u8; ew * eh * 3];
        for y in 0..eh {
            for x in 0..ew {
                let c = swatches[x / 2];
                let o = (y * ew + x) * 3;
                rgb[o..o + 3].copy_from_slice(&c);
            }
        }
        let mut cpu_out = vec![0u8; dw * dh * 3];
        hc_esr_rgb4x_to_p010_cpu_fallback(
            None,
            &rgb,
            ew,
            eh,
            dw,
            dh,
            1.0,
            0.0,
            1000.0,
            true,
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            &mut cpu_out,
        );
        let y_q = |buf: &[u8], q: usize| u16::from_le_bytes([buf[q * 4], buf[q * 4 + 1]]) >> 6;
        let u_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + q * 4;
            u16::from_le_bytes([buf[off], buf[off + 1]]) >> 6
        };
        let v_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + q * 4;
            u16::from_le_bytes([buf[off + 2], buf[off + 3]]) >> 6
        };
        assert_eq!((y_q(&cpu_out, 0), u_q(&cpu_out, 0), v_q(&cpu_out, 0)), (64, 512, 512), "cpu black");
        assert!((584..=620).contains(&v_q(&cpu_out, 1)), "cpu red V10={}", v_q(&cpu_out, 1));
        assert!((u_q(&cpu_out, 2) as i32 - 512).abs() <= 1 && (v_q(&cpu_out, 2) as i32 - 512).abs() <= 1, "cpu white");
        assert!(y_q(&cpu_out, 2) >= 700, "cpu white Y10={}", y_q(&cpu_out, 2));

        if let Some(mut gpu) = EsrganRgbToP010Cuda::try_init(ew, eh, dw, dh) {
            gpu.upload_next_rgb(&rgb, ew, eh).expect("upload rgb");
            gpu.reset_prev();
            let mut gpu_out = vec![0u8; dw * dh * 3];
            gpu.convert_to_p010(
                ew, eh, dw, dh, 1.0, 0.0, 1000.0, true,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0,
                &mut gpu_out,
            )
            .expect("gpu esrgan rgb->p010 hdr");
            assert_eq!((y_q(&gpu_out, 0), u_q(&gpu_out, 0), v_q(&gpu_out, 0)), (64, 512, 512), "gpu black");
            assert!((584..=620).contains(&v_q(&gpu_out, 1)), "gpu red V10={}", v_q(&gpu_out, 1));
            assert!((u_q(&gpu_out, 2) as i32 - 512).abs() <= 1 && (v_q(&gpu_out, 2) as i32 - 512).abs() <= 1, "gpu white");
            for q in 0..4 {
                assert!((y_q(&gpu_out, q) as i32 - y_q(&cpu_out, q) as i32).abs() <= 4, "HDR Y mismatch q={}", q);
                assert!((u_q(&gpu_out, q) as i32 - u_q(&cpu_out, q) as i32).abs() <= 3, "HDR U mismatch q={}", q);
                assert!((v_q(&gpu_out, q) as i32 - v_q(&cpu_out, q) as i32).abs() <= 3, "HDR V mismatch q={}", q);
            }
            // Also verify SDR Rec.709 path
            let mut gpu_sdr = vec![0u8; dw * dh * 3];
            let mut cpu_sdr = vec![0u8; dw * dh * 3];
            hc_esr_rgb4x_to_p010_cpu_fallback(
                None, &rgb, ew, eh, dw, dh, 1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], &mut cpu_sdr,
            );
            gpu.convert_to_p010(
                ew, eh, dw, dh, 1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0, &mut gpu_sdr,
            )
            .expect("gpu esrgan rgb->p010 sdr");
            for q in 0..4 {
                assert!((y_q(&gpu_sdr, q) as i32 - y_q(&cpu_sdr, q) as i32).abs() <= 4, "SDR Y mismatch q={}", q);
                assert!((u_q(&gpu_sdr, q) as i32 - u_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR U mismatch q={}", q);
                assert!((v_q(&gpu_sdr, q) as i32 - v_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR V mismatch q={}", q);
            }
            println!(
                "ESRGAN_PTX_OK|hdr_black=({},{},{})|hdr_red=({},{},{})|hdr_white=({},{},{})|sdr_red=({},{},{})",
                y_q(&gpu_out, 0), u_q(&gpu_out, 0), v_q(&gpu_out, 0),
                y_q(&gpu_out, 1), u_q(&gpu_out, 1), v_q(&gpu_out, 1),
                y_q(&gpu_out, 2), u_q(&gpu_out, 2), v_q(&gpu_out, 2),
                y_q(&gpu_sdr, 1), u_q(&gpu_sdr, 1), v_q(&gpu_sdr, 1),
            );
        }
    }

    #[test]
    fn clarity_vsr_r10_to_p010_colors_and_gpu_cpu_parity() {
        let (dw, dh) = (16usize, 16usize);
        let pack_r10 = |r: u32, g: u32, b: u32| -> [u8; 4] {
            let w = (r & 1023) | ((g & 1023) << 10) | ((b & 1023) << 20) | (3u32 << 30);
            w.to_le_bytes()
        };
        // 4 swatches x 4px wide: black, saturated red (230,26,26), diffuse white, mid gray
        let swatches: [[u8; 4]; 4] = [
            pack_r10(0, 0, 0),
            pack_r10(923, 104, 104),
            pack_r10(1023, 1023, 1023),
            pack_r10(512, 512, 512),
        ];
        let mut r10 = vec![0u8; dw * dh * 4];
        for y in 0..dh {
            for x in 0..dw {
                let o = (y * dw + x) * 4;
                r10[o..o + 4].copy_from_slice(&swatches[x / 4]);
            }
        }
        let mut cpu_out = vec![0u8; dw * dh * 3];
        hc_vsr_r10_to_p010_cpu_fallback(
            None, &r10, dw, dh, 1.0, 0.0, 1000.0, true,
            [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], &mut cpu_out,
        );
        // Sample center quad of each 4px swatch (chroma indices 0, 2, 4, 6)
        let cq = [0usize, 2usize, 4usize, 6usize];
        let y_q = |buf: &[u8], q: usize| {
            let px = cq[q] * 2;
            u16::from_le_bytes([buf[px * 2], buf[px * 2 + 1]]) >> 6
        };
        let u_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + cq[q] * 4;
            u16::from_le_bytes([buf[off], buf[off + 1]]) >> 6
        };
        let v_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + cq[q] * 4;
            u16::from_le_bytes([buf[off + 2], buf[off + 3]]) >> 6
        };
        assert_eq!((y_q(&cpu_out, 0), u_q(&cpu_out, 0), v_q(&cpu_out, 0)), (64, 512, 512), "cpu r10 black");
        assert!((584..=620).contains(&v_q(&cpu_out, 1)), "cpu r10 red V10={}", v_q(&cpu_out, 1));
        assert!((u_q(&cpu_out, 2) as i32 - 512).abs() <= 1 && (v_q(&cpu_out, 2) as i32 - 512).abs() <= 1, "cpu r10 white");
        assert!(y_q(&cpu_out, 2) >= 700, "cpu r10 white Y10={}", y_q(&cpu_out, 2));

        if let Some(mut gpu) = VsrR10ToP010Cuda::try_init(dw, dh) {
            let stats = gpu.upload_first_host_r10(&r10).expect("upload r10 & stats");
            // Mean R across 4 equal swatches: (0 + 923/1023 + 1.0 + 512/1023)/4 ~ 0.6007 -> sum * 768 ~ 461
            let mean_r = stats[0] / 768.0;
            assert!((mean_r - 0.6007).abs() < 0.05, "r10 stats mean_r={}", mean_r);

            let mut gpu_hdr = vec![0u8; dw * dh * 3];
            gpu.convert_to_p010(
                1.0, 0.0, 1000.0, true,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0, &mut gpu_hdr,
            )
            .expect("gpu r10->p010 hdr");
            assert_eq!((y_q(&gpu_hdr, 0), u_q(&gpu_hdr, 0), v_q(&gpu_hdr, 0)), (64, 512, 512), "gpu r10 black");
            assert!((584..=620).contains(&v_q(&gpu_hdr, 1)), "gpu r10 red V10={}", v_q(&gpu_hdr, 1));
            for q in 0..4 {
                assert!((y_q(&gpu_hdr, q) as i32 - y_q(&cpu_out, q) as i32).abs() <= 4, "HDR Y mismatch q={}", q);
                assert!((u_q(&gpu_hdr, q) as i32 - u_q(&cpu_out, q) as i32).abs() <= 3, "HDR U mismatch q={}", q);
                assert!((v_q(&gpu_hdr, q) as i32 - v_q(&cpu_out, q) as i32).abs() <= 3, "HDR V mismatch q={}", q);
            }
            let mut gpu_sdr = vec![0u8; dw * dh * 3];
            let mut cpu_sdr = vec![0u8; dw * dh * 3];
            hc_vsr_r10_to_p010_cpu_fallback(
                None, &r10, dw, dh, 1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], &mut cpu_sdr,
            );
            gpu.convert_to_p010(
                1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0, &mut gpu_sdr,
            )
            .expect("gpu r10->p010 sdr");
            for q in 0..4 {
                assert!((y_q(&gpu_sdr, q) as i32 - y_q(&cpu_sdr, q) as i32).abs() <= 4, "SDR Y mismatch q={}", q);
                assert!((u_q(&gpu_sdr, q) as i32 - u_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR U mismatch q={}", q);
                assert!((v_q(&gpu_sdr, q) as i32 - v_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR V mismatch q={}", q);
            }
            println!(
                "VSR_R10_PTX_OK|mean_r={:.3}|hdr_black=({},{},{})|hdr_red=({},{},{})|hdr_white=({},{},{})|sdr_red=({},{},{})",
                mean_r,
                y_q(&gpu_hdr, 0), u_q(&gpu_hdr, 0), v_q(&gpu_hdr, 0),
                y_q(&gpu_hdr, 1), u_q(&gpu_hdr, 1), v_q(&gpu_hdr, 1),
                y_q(&gpu_hdr, 2), u_q(&gpu_hdr, 2), v_q(&gpu_hdr, 2),
                y_q(&gpu_sdr, 1), u_q(&gpu_sdr, 1), v_q(&gpu_sdr, 1),
            );
            // Verify v2 stats reducer (histogram + 32x24 luma) and unified v2 PTX kernel!
            let (_s2, hist, luma) = gpu.upload_first_host_r10_v2(&r10).expect("upload r10 v2");
            let h_sum: u32 = hist.iter().sum();
            assert_eq!(h_sum, 768, "hist64 total must equal 32x24=768");
            assert!(luma.iter().any(|&v| v == 0) && luma.iter().any(|&v| v == 255));
            let vp = VsrV2RenderParams {
                d_flow_fwd: 0, d_cost_fwd: 0, d_flow_bwd: 0, d_cost_bwd: 0, d_flow_prev: 0,
                grid_w: 0, grid_h: 0, flow_stride: 0, cost_stride: 0,
                alpha: 1.0, tsr_str: 0.20, peak_nits: 1000.0,
                knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0028,
                hdr_en: true, gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0],
                mean_rgb: [0.5, 0.5, 0.5], frame_idx: 1,
            };
            let d_p010 = gpu.render_v2_to_device_p010(&vp).expect("render v2 device p010");
            assert_ne!(d_p010, 0);
            assert_eq!(d_p010, gpu.d_p010_ptr());
            let mut v2_hdr = vec![0u8; dw * dh * 3];
            gpu.rt.dtoh_slice(&mut v2_hdr, d_p010).expect("dtoh v2");
            assert_eq!((y_q(&v2_hdr, 0), u_q(&v2_hdr, 0), v_q(&v2_hdr, 0)), (64, 512, 512), "v2 black");
            assert!((580..=620).contains(&v_q(&v2_hdr, 1)), "v2 red V10={}", v_q(&v2_hdr, 1));
            assert!((u_q(&v2_hdr, 2) as i32 - 512).abs() <= 1 && (v_q(&v2_hdr, 2) as i32 - 512).abs() <= 1, "v2 white");
            println!("VSR_V2_PTX_OK|hist_sum={}|red=({},{},{})|white=({},{},{})",
                h_sum,
                y_q(&v2_hdr, 1), u_q(&v2_hdr, 1), v_q(&v2_hdr, 1),
                y_q(&v2_hdr, 2), u_q(&v2_hdr, 2), v_q(&v2_hdr, 2));
            // Exercise continuous bilinear OFA flow path for both alpha=0.5 (cadence) and alpha=0.0 (HyperTSR).
            let mut r10_next = r10.clone();
            for y in 0..dh {
                for x in 0..dw {
                    let sx = (x + 2).min(dw - 1);
                    let so = (y * dw + sx) * 4;
                    let doff = (y * dw + x) * 4;
                    r10_next[doff..doff + 4].copy_from_slice(&r10[so..so + 4]);
                }
            }
            let _ = gpu.ingest_from_host_r10_v2(&r10_next).expect("ingest shifted frame");
            let (gw, gh) = (4u32, 4u32);
            let fstride = gw * 4;
            let cstride = gw;
            let mut flow_f = vec![0u8; (fstride * gh) as usize];
            let mut flow_b = vec![0u8; (fstride * gh) as usize];
            let mut flow_p = vec![0u8; (fstride * gh) as usize];
            let cost = vec![8u8; (cstride * gh) as usize];
            for i in 0..((gw * gh) as usize) {
                let fx: i16 = -64; // -2.0 px in S10.5
                let bx: i16 = 64;
                flow_f[i * 4..i * 4 + 2].copy_from_slice(&fx.to_le_bytes());
                flow_b[i * 4..i * 4 + 2].copy_from_slice(&bx.to_le_bytes());
                flow_p[i * 4..i * 4 + 2].copy_from_slice(&fx.to_le_bytes());
            }
            let d_ff = gpu.rt.alloc_u64(flow_f.len()).expect("d_ff");
            let d_fb = gpu.rt.alloc_u64(flow_b.len()).expect("d_fb");
            let d_fp = gpu.rt.alloc_u64(flow_p.len()).expect("d_fp");
            let d_cf = gpu.rt.alloc_u64(cost.len()).expect("d_cf");
            let d_cb = gpu.rt.alloc_u64(cost.len()).expect("d_cb");
            let _ = gpu.rt.htod_slice(d_ff, &flow_f);
            let _ = gpu.rt.htod_slice(d_fb, &flow_b);
            let _ = gpu.rt.htod_slice(d_fp, &flow_p);
            let _ = gpu.rt.htod_slice(d_cf, &cost);
            let _ = gpu.rt.htod_slice(d_cb, &cost);
            for test_a in [0.5f32, 0.0f32] {
                let vp_flow = VsrV2RenderParams {
                    d_flow_fwd: d_ff, d_cost_fwd: d_cf, d_flow_bwd: d_fb, d_cost_bwd: d_cb, d_flow_prev: d_fp,
                    grid_w: gw, grid_h: gh, flow_stride: fstride, cost_stride: cstride,
                    alpha: test_a, tsr_str: 0.20, peak_nits: 1000.0,
                    knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0018,
                    hdr_en: true, gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0],
                    mean_rgb: [0.5, 0.5, 0.5], frame_idx: 2,
                };
                let dp = gpu.render_v2_to_device_p010(&vp_flow).expect("render v2 with OFA");
                let mut out_f = vec![0u8; dw * dh * 3];
                gpu.rt.dtoh_slice(&mut out_f, dp).expect("dtoh v2 flow");
                for px in 0..(dw * dh) {
                    let y10 = u16::from_le_bytes([out_f[px * 2], out_f[px * 2 + 1]]) >> 6;
                    assert!((64..=940).contains(&y10), "out of legal range y10={} at alpha={}", y10, test_a);
                }
            }
            for p in [d_ff, d_fb, d_fp, d_cf, d_cb] { gpu.rt.free(p); }
        }
    }

}

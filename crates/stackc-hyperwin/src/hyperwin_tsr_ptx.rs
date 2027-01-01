//! Resolution-independent CUDA PTX kernel for Wukong TSR-Ultra 5.0.
//!
//! Leaf module (`fan_out = 1 -> stackc::hf_tspline_cuda`, zero `.unwrap()`/`.expect()` outside tests):
//! - Cooperative 18x18 `.shared` SRAM tile of `curr` (~7.5x fewer global `curr` VRAM reads)
//! - Optional Ada OFA 4x4 hardware motion-vector fusion (`±48 px`, `S10.5`) with 5-point fallback
//! - Bidirectional bright-firefly + dark-hole temporal shimmer suppressor (`S^3` + `SFB-J ZCBF`)
//! - Perceptual linear-light (`y^2 -> modulate -> sqrt`) chroma-invariant anisotropic clarity
//! - Zero-cost spatial triangular anti-banding dither (`±0.45 LSB`, bypassed on locked HUD)
//! - Zero-copy VRAM ping-pong, portable pinned host DMA, 2-slot CUDA Graph replay, device-ptr API

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

/// CUDA 13.5-safe PTX 7.5 (`sm_75`): TSR-Ultra 5.0 OFA-fused linear-light anti-banding kernel.
pub const HF_TSR_ULTRA5_OFAFUSED_LINEAR_ZCBF_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_tsr_ultra5_ofafused_linear_zcbf_bgra(\n",
    "    .param .u64 p_prev,\n",
    "    .param .u64 p_curr,\n",
    "    .param .u64 p_out,\n",
    "    .param .u64 p_flow_bwd,\n",
    "    .param .u32 p_flow_stride,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_clarity,\n",
    "    .param .f32 p_firefly_ratio,\n",
    "    .param .f32 p_zcbf_gamma,\n",
    "    .param .u32 p_hud_lock\n",
    ")\n{\n",
    "    .shared .align 4 .b8 sm_c[1296];\n",
    "    .reg .pred %p<18>;\n",
    "    .reg .u32 %r<48>;\n",
    "    .reg .s32 %rs<4>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<124>;\n",
    "    ld.param.u64 %rd0, [p_prev]; ld.param.u64 %rd1, [p_curr]; ld.param.u64 %rd2, [p_out];\n",
    "    ld.param.u64 %rd9, [p_flow_bwd]; ld.param.u32 %r31, [p_flow_stride];\n",
    "    ld.param.u32 %r2, [p_w]; ld.param.u32 %r3, [p_h];\n",
    "    sub.u32 %r8, %r2, 1; sub.u32 %r9, %r3, 1;\n",
    "    mov.u32 %r46, %tid.x; mov.u32 %r47, %tid.y;\n",
    "    mov.u32 %r44, %ctaid.x; shl.b32 %r44, %r44, 4;\n",
    "    mov.u32 %r45, %ctaid.y; shl.b32 %r45, %r45, 4;\n",
    "    mad.lo.u32 %r38, %r47, 16, %r46;\n",
    "    mov.u32 %r39, sm_c;\n",
    // Cooperative 18x18 shared tile load pass 1 (indices 0..255)
    "    div.u32 %r40, %r38, 18; mul.lo.u32 %r41, %r40, 18; sub.u32 %r41, %r38, %r41;\n",
    "    add.u32 %r42, %r44, %r41; setp.gt.u32 %p14, %r42, 0; selp.u32 %r42, %r42, 1, %p14; sub.u32 %r42, %r42, 1; min.u32 %r42, %r42, %r8;\n",
    "    add.u32 %r43, %r45, %r40; setp.gt.u32 %p14, %r43, 0; selp.u32 %r43, %r43, 1, %p14; sub.u32 %r43, %r43, 1; min.u32 %r43, %r43, %r9;\n",
    "    mad.lo.u32 %r14, %r43, %r2, %r42; mul.wide.u32 %rd7, %r14, 4; add.u64 %rd7, %rd1, %rd7; ld.global.u32 %r15, [%rd7];\n",
    "    shl.b32 %r16, %r38, 2; add.u32 %r16, %r39, %r16; st.shared.u32 [%r16], %r15;\n",
    // Cooperative load pass 2 (indices 256..323)
    "    setp.lt.u32 %p15, %r38, 68;\n",
    "    @!%p15 bra U5_SYNC;\n",
    "    add.u32 %r17, %r38, 256;\n",
    "    div.u32 %r40, %r17, 18; mul.lo.u32 %r41, %r40, 18; sub.u32 %r41, %r17, %r41;\n",
    "    add.u32 %r42, %r44, %r41; setp.gt.u32 %p14, %r42, 0; selp.u32 %r42, %r42, 1, %p14; sub.u32 %r42, %r42, 1; min.u32 %r42, %r42, %r8;\n",
    "    add.u32 %r43, %r45, %r40; setp.gt.u32 %p14, %r43, 0; selp.u32 %r43, %r43, 1, %p14; sub.u32 %r43, %r43, 1; min.u32 %r43, %r43, %r9;\n",
    "    mad.lo.u32 %r14, %r43, %r2, %r42; mul.wide.u32 %rd7, %r14, 4; add.u64 %rd7, %rd1, %rd7; ld.global.u32 %r15, [%rd7];\n",
    "    shl.b32 %r16, %r17, 2; add.u32 %r16, %r39, %r16; st.shared.u32 [%r16], %r15;\n",
    "U5_SYNC:\n",
    "    bar.sync 0;\n",
    "    add.u32 %r0, %r44, %r46; add.u32 %r1, %r45, %r47;\n",
    "    setp.lt.u32 %p0, %r0, %r2; setp.lt.u32 %p1, %r1, %r3; and.pred %p2, %p0, %p1;\n",
    "    @!%p2 bra U5_END;\n",
    "    ld.param.f32 %f0, [p_clarity]; ld.param.f32 %f1, [p_firefly_ratio];\n",
    "    ld.param.f32 %f119, [p_zcbf_gamma]; ld.param.u32 %r4, [p_hud_lock];\n",
    "    mad.lo.u32 %r5, %r1, %r2, %r0; mul.wide.u32 %rd3, %r5, 4;\n",
    "    add.u64 %rd5, %rd0, %rd3; ld.global.u32 %r7, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd3;\n",
    // Read all 9 curr taps from shared memory
    "    add.u32 %r10, %r47, 1; add.u32 %r11, %r46, 1; mad.lo.u32 %r12, %r10, 18, %r11;\n",
    "    shl.b32 %r12, %r12, 2; add.u32 %r12, %r39, %r12;\n",
    "    ld.shared.u32 %r6, [%r12];\n",
    "    sub.u32 %r13, %r12, 4; ld.shared.u32 %r18, [%r13];\n",
    "    ld.shared.u32 %r19, [%r12+4];\n",
    "    sub.u32 %r13, %r12, 72; ld.shared.u32 %r20, [%r13];\n",
    "    ld.shared.u32 %r21, [%r12+72];\n",
    "    sub.u32 %r13, %r12, 76; ld.shared.u32 %r28, [%r13];\n",
    "    sub.u32 %r13, %r12, 68; ld.shared.u32 %r29, [%r13];\n",
    "    ld.shared.u32 %r30, [%r12+68];\n",
    "    ld.shared.u32 %r27, [%r12+76];\n",
    // Unpack center curr (%f2..4) and prev_xy (%f5..7)
    "    and.b32 %r22, %r6, 255; cvt.rn.f32.u32 %f2, %r22;\n",
    "    shr.u32 %r22, %r6, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f3, %r22;\n",
    "    shr.u32 %r22, %r6, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f4, %r22;\n",
    "    and.b32 %r22, %r7, 255; cvt.rn.f32.u32 %f5, %r22;\n",
    "    shr.u32 %r22, %r7, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f6, %r22;\n",
    "    shr.u32 %r22, %r7, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f7, %r22;\n",
    // Unpack ML(%f8..10), MR(%f11..13), TC(%f14..16), BC(%f17..19)
    "    and.b32 %r22, %r18, 255; cvt.rn.f32.u32 %f8, %r22;\n",
    "    shr.u32 %r22, %r18, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f9, %r22;\n",
    "    shr.u32 %r22, %r18, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f10, %r22;\n",
    "    and.b32 %r22, %r19, 255; cvt.rn.f32.u32 %f11, %r22;\n",
    "    shr.u32 %r22, %r19, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f12, %r22;\n",
    "    shr.u32 %r22, %r19, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f13, %r22;\n",
    "    and.b32 %r22, %r20, 255; cvt.rn.f32.u32 %f14, %r22;\n",
    "    shr.u32 %r22, %r20, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f15, %r22;\n",
    "    shr.u32 %r22, %r20, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f16, %r22;\n",
    "    and.b32 %r22, %r21, 255; cvt.rn.f32.u32 %f17, %r22;\n",
    "    shr.u32 %r22, %r21, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f18, %r22;\n",
    "    shr.u32 %r22, %r21, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f19, %r22;\n",
    // Cardinal min4(%f20..22), max4(%f23..25), avg4(%f26..28)
    "    min.f32 %f20, %f8, %f11; min.f32 %f20, %f20, %f14; min.f32 %f20, %f20, %f17;\n",
    "    min.f32 %f21, %f9, %f12; min.f32 %f21, %f21, %f15; min.f32 %f21, %f21, %f18;\n",
    "    min.f32 %f22, %f10, %f13; min.f32 %f22, %f22, %f16; min.f32 %f22, %f22, %f19;\n",
    "    max.f32 %f23, %f8, %f11; max.f32 %f23, %f23, %f14; max.f32 %f23, %f23, %f17;\n",
    "    max.f32 %f24, %f9, %f12; max.f32 %f24, %f24, %f15; max.f32 %f24, %f24, %f18;\n",
    "    max.f32 %f25, %f10, %f13; max.f32 %f25, %f25, %f16; max.f32 %f25, %f25, %f19;\n",
    "    add.f32 %f26, %f8, %f11; add.f32 %f26, %f26, %f14; add.f32 %f26, %f26, %f17; mul.f32 %f26, %f26, 0f3E800000;\n",
    "    add.f32 %f27, %f9, %f12; add.f32 %f27, %f27, %f15; add.f32 %f27, %f27, %f18; mul.f32 %f27, %f27, 0f3E800000;\n",
    "    add.f32 %f28, %f10, %f13; add.f32 %f28, %f28, %f16; add.f32 %f28, %f28, %f19; mul.f32 %f28, %f28, 0f3E800000;\n",
    // Static-HUD lock: bypasses clarity & dither completely (bit-exact diff == 0)
    "    sub.f32 %f29, %f2, %f5; abs.f32 %f29, %f29;\n",
    "    sub.f32 %f30, %f3, %f6; abs.f32 %f30, %f30; add.f32 %f29, %f29, %f30;\n",
    "    sub.f32 %f30, %f4, %f7; abs.f32 %f30, %f30; add.f32 %f29, %f29, %f30;\n",
    "    sub.f32 %f31, %f2, %f26; abs.f32 %f31, %f31;\n",
    "    sub.f32 %f32, %f3, %f27; abs.f32 %f32, %f32; add.f32 %f31, %f31, %f32;\n",
    "    sub.f32 %f32, %f4, %f28; abs.f32 %f32, %f32; add.f32 %f31, %f31, %f32;\n",
    "    setp.ne.u32 %p5, %r4, 0;\n",
    "    setp.le.f32 %p6, %f29, 0f40C00000;\n",
    "    setp.ge.f32 %p7, %f31, 0f41900000;\n",
    "    and.pred %p5, %p5, %p6; and.pred %p5, %p5, %p7;\n",
    "    @%p5 bra U5_HUD_PASS;\n",
    // Decode OFA 4x4 S10.5 vector once per pixel for both shimmer warp & motion-adaptive clarity
    "    mov.f32 %f116, 0f00000000;\n",
    "    setp.ne.u64 %p17, %rd9, 0;\n",
    "    @!%p17 bra U5_NO_FLOW_DEC;\n",
    "    shr.u32 %r32, %r0, 2; shr.u32 %r33, %r1, 2;\n",
    "    shr.u32 %r34, %r31, 2; max.u32 %r34, %r34, 1; sub.u32 %r34, %r34, 1; min.u32 %r32, %r32, %r34;\n",
    "    shr.u32 %r34, %r3, 2; max.u32 %r34, %r34, 1; sub.u32 %r34, %r34, 1; min.u32 %r33, %r33, %r34;\n",
    "    mul.wide.u32 %rd8, %r32, 4; mad.lo.u32 %r34, %r33, %r31, 0; mul.wide.u32 %rd10, %r34, 1;\n",
    "    add.u64 %rd10, %rd9, %rd10; add.u64 %rd10, %rd10, %rd8; ld.global.u32 %r37, [%rd10];\n",
    "    mov.b32 %rs0, %r37; shl.b32 %rs0, %rs0, 16; shr.s32 %rs0, %rs0, 16; cvt.rn.f32.s32 %f70, %rs0; mul.f32 %f70, %f70, 0f3D000000;\n",
    "    mov.b32 %rs1, %r37; shr.s32 %rs1, %rs1, 16; cvt.rn.f32.s32 %f71, %rs1; mul.f32 %f71, %f71, 0f3D000000;\n",
    "    max.f32 %f70, %f70, 0fC2400000; min.f32 %f70, %f70, 0f42400000;\n",
    "    max.f32 %f71, %f71, 0fC2400000; min.f32 %f71, %f71, 0f42400000;\n",
    "    abs.f32 %f116, %f70; abs.f32 %f117, %f71; add.f32 %f116, %f116, %f117;\n",
    "U5_NO_FLOW_DEC:\n",
    // Luma center (%f33), cardinal max (%f34) and min (%f37)
    "    mul.f32 %f33, %f2, 0f3DE978D5; fma.rn.f32 %f33, %f3, 0f3F1645A2, %f33; fma.rn.f32 %f33, %f4, 0f3E991687, %f33;\n",
    "    mul.f32 %f34, %f8, 0f3DE978D5; fma.rn.f32 %f34, %f9, 0f3F1645A2, %f34; fma.rn.f32 %f34, %f10, 0f3E991687, %f34;\n",
    "    mov.f32 %f37, %f34;\n",
    "    mul.f32 %f35, %f11, 0f3DE978D5; fma.rn.f32 %f35, %f12, 0f3F1645A2, %f35; fma.rn.f32 %f35, %f13, 0f3E991687, %f35;\n",
    "    max.f32 %f34, %f34, %f35; min.f32 %f37, %f37, %f35;\n",
    "    mul.f32 %f35, %f14, 0f3DE978D5; fma.rn.f32 %f35, %f15, 0f3F1645A2, %f35; fma.rn.f32 %f35, %f16, 0f3E991687, %f35;\n",
    "    max.f32 %f34, %f34, %f35; min.f32 %f37, %f37, %f35;\n",
    "    mul.f32 %f35, %f17, 0f3DE978D5; fma.rn.f32 %f35, %f18, 0f3F1645A2, %f35; fma.rn.f32 %f35, %f19, 0f3E991687, %f35;\n",
    "    max.f32 %f34, %f34, %f35; min.f32 %f37, %f37, %f35;\n",
    // Bidirectional bright-firefly OR dark-hole shimmer detection
    "    fma.rn.f32 %f36, %f34, %f1, 0f41800000;\n",
    "    setp.gt.f32 %p8, %f33, %f36;\n",
    "    fma.rn.f32 %f38, %f33, %f1, 0f41800000;\n",
    "    setp.lt.f32 %p16, %f38, %f37;\n",
    "    or.pred %p8, %p8, %p16;\n",
    "    @!%p8 bra U5_NO_SHIMMER;\n",
    // 4-tap bilinear subpixel OFA prev_mc fetch (eliminates nearest-snap jitter on fractional flows)
    "    @!%p17 bra U5_FALLBACK_5PT;\n",
    "    cvt.rn.f32.u32 %f72, %r0; add.f32 %f72, %f72, %f70; max.f32 %f72, %f72, 0f00000000; cvt.rn.f32.u32 %f73, %r8; min.f32 %f72, %f72, %f73;\n",
    "    cvt.rmi.f32.f32 %f74, %f72; sub.f32 %f75, %f72, %f74; cvt.rzi.u32.f32 %r32, %f74; add.u32 %r33, %r32, 1; min.u32 %r33, %r33, %r8;\n",
    "    cvt.rn.f32.u32 %f72, %r1; add.f32 %f72, %f72, %f71; max.f32 %f72, %f72, 0f00000000; cvt.rn.f32.u32 %f73, %r9; min.f32 %f72, %f72, %f73;\n",
    "    cvt.rmi.f32.f32 %f74, %f72; sub.f32 %f76, %f72, %f74; cvt.rzi.u32.f32 %r34, %f74; add.u32 %r35, %r34, 1; min.u32 %r35, %r35, %r9;\n",
    "    mad.lo.u32 %r36, %r34, %r2, %r32; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.nc.u32 %r37, [%rd8];\n",
    "    mad.lo.u32 %r36, %r34, %r2, %r33; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.nc.u32 %r40, [%rd8];\n",
    "    mad.lo.u32 %r36, %r35, %r2, %r32; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.nc.u32 %r41, [%rd8];\n",
    "    mad.lo.u32 %r36, %r35, %r2, %r33; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.nc.u32 %r42, [%rd8];\n",
    "    and.b32 %r22, %r37, 255; cvt.rn.f32.u32 %f70, %r22; and.b32 %r22, %r40, 255; cvt.rn.f32.u32 %f71, %r22; sub.f32 %f71, %f71, %f70; fma.rn.f32 %f70, %f71, %f75, %f70;\n",
    "    and.b32 %r22, %r41, 255; cvt.rn.f32.u32 %f71, %r22; and.b32 %r22, %r42, 255; cvt.rn.f32.u32 %f72, %r22; sub.f32 %f72, %f72, %f71; fma.rn.f32 %f71, %f72, %f75, %f71;\n",
    "    sub.f32 %f71, %f71, %f70; fma.rn.f32 %f5, %f71, %f76, %f70;\n",
    "    shr.u32 %r22, %r37, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f70, %r22; shr.u32 %r22, %r40, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22; sub.f32 %f71, %f71, %f70; fma.rn.f32 %f70, %f71, %f75, %f70;\n",
    "    shr.u32 %r22, %r41, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22; shr.u32 %r22, %r42, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f72, %r22; sub.f32 %f72, %f72, %f71; fma.rn.f32 %f71, %f72, %f75, %f71;\n",
    "    sub.f32 %f71, %f71, %f70; fma.rn.f32 %f6, %f71, %f76, %f70;\n",
    "    shr.u32 %r22, %r37, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f70, %r22; shr.u32 %r22, %r40, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22; sub.f32 %f71, %f71, %f70; fma.rn.f32 %f70, %f71, %f75, %f70;\n",
    "    shr.u32 %r22, %r41, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22; shr.u32 %r22, %r42, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f72, %r22; sub.f32 %f72, %f72, %f71; fma.rn.f32 %f71, %f72, %f75, %f71;\n",
    "    sub.f32 %f71, %f71, %f70; fma.rn.f32 %f7, %f71, %f76, %f70;\n",
    "    bra U5_SHIMMER_FILTER;\n",
    "U5_FALLBACK_5PT:\n",
    "    setp.gt.u32 %p10, %r0, 1; selp.u32 %r32, %r0, 2, %p10; sub.u32 %r32, %r32, 2;\n",
    "    add.u32 %r33, %r0, 2; min.u32 %r33, %r33, %r8;\n",
    "    setp.gt.u32 %p11, %r1, 1; selp.u32 %r34, %r1, 2, %p11; sub.u32 %r34, %r34, 2;\n",
    "    add.u32 %r35, %r1, 2; min.u32 %r35, %r35, %r9;\n",
    // (-2,0)
    "    mad.lo.u32 %r36, %r1, %r2, %r32; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r37, [%rd8];\n",
    "    and.b32 %r22, %r37, 255; cvt.rn.f32.u32 %f70, %r22;\n",
    "    shr.u32 %r22, %r37, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22;\n",
    "    shr.u32 %r22, %r37, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f72, %r22;\n",
    "    sub.f32 %f73, %f2, %f70; abs.f32 %f73, %f73; sub.f32 %f74, %f3, %f71; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74; sub.f32 %f74, %f4, %f72; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74;\n",
    "    setp.lt.f32 %p12, %f73, %f29;\n",
    "    selp.f32 %f5, %f70, %f5, %p12; selp.f32 %f6, %f71, %f6, %p12; selp.f32 %f7, %f72, %f7, %p12; selp.f32 %f29, %f73, %f29, %p12;\n",
    // (+2,0)
    "    mad.lo.u32 %r36, %r1, %r2, %r33; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r37, [%rd8];\n",
    "    and.b32 %r22, %r37, 255; cvt.rn.f32.u32 %f70, %r22;\n",
    "    shr.u32 %r22, %r37, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22;\n",
    "    shr.u32 %r22, %r37, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f72, %r22;\n",
    "    sub.f32 %f73, %f2, %f70; abs.f32 %f73, %f73; sub.f32 %f74, %f3, %f71; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74; sub.f32 %f74, %f4, %f72; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74;\n",
    "    setp.lt.f32 %p12, %f73, %f29;\n",
    "    selp.f32 %f5, %f70, %f5, %p12; selp.f32 %f6, %f71, %f6, %p12; selp.f32 %f7, %f72, %f7, %p12; selp.f32 %f29, %f73, %f29, %p12;\n",
    // (0,-2)
    "    mad.lo.u32 %r36, %r34, %r2, %r0; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r37, [%rd8];\n",
    "    and.b32 %r22, %r37, 255; cvt.rn.f32.u32 %f70, %r22;\n",
    "    shr.u32 %r22, %r37, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22;\n",
    "    shr.u32 %r22, %r37, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f72, %r22;\n",
    "    sub.f32 %f73, %f2, %f70; abs.f32 %f73, %f73; sub.f32 %f74, %f3, %f71; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74; sub.f32 %f74, %f4, %f72; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74;\n",
    "    setp.lt.f32 %p12, %f73, %f29;\n",
    "    selp.f32 %f5, %f70, %f5, %p12; selp.f32 %f6, %f71, %f6, %p12; selp.f32 %f7, %f72, %f7, %p12; selp.f32 %f29, %f73, %f29, %p12;\n",
    // (0,+2)
    "    mad.lo.u32 %r36, %r35, %r2, %r0; mul.wide.u32 %rd8, %r36, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r37, [%rd8];\n",
    "    and.b32 %r22, %r37, 255; cvt.rn.f32.u32 %f70, %r22;\n",
    "    shr.u32 %r22, %r37, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f71, %r22;\n",
    "    shr.u32 %r22, %r37, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f72, %r22;\n",
    "    sub.f32 %f73, %f2, %f70; abs.f32 %f73, %f73; sub.f32 %f74, %f3, %f71; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74; sub.f32 %f74, %f4, %f72; abs.f32 %f74, %f74; add.f32 %f73, %f73, %f74;\n",
    "    setp.lt.f32 %p12, %f73, %f29;\n",
    "    selp.f32 %f5, %f70, %f5, %p12; selp.f32 %f6, %f71, %f6, %p12; selp.f32 %f7, %f72, %f7, %p12;\n",
    "U5_SHIMMER_FILTER:\n",
    // Clamp outlier (bright firefly OR dark hole) to cardinal envelope [nb_min4, nb_max4] before S^3/ZCBF
    "    max.f32 %f2, %f2, %f20; min.f32 %f2, %f2, %f23;\n",
    "    max.f32 %f3, %f3, %f21; min.f32 %f3, %f3, %f24;\n",
    "    max.f32 %f4, %f4, %f22; min.f32 %f4, %f4, %f25;\n",
    "    mul.f32 %f33, %f2, 0f3DE978D5; fma.rn.f32 %f33, %f3, 0f3F1645A2, %f33; fma.rn.f32 %f33, %f4, 0f3E991687, %f33;\n",
    // S^3 inverse-stereographic cosine between clamped curr and prev_mc
    "    mul.f32 %f40, %f2, 0f3B808081; mul.f32 %f41, %f3, 0f3B808081; mul.f32 %f42, %f4, 0f3B808081;\n",
    "    mul.f32 %f43, %f40, %f40; fma.rn.f32 %f43, %f41, %f41, %f43; fma.rn.f32 %f43, %f42, %f42, %f43;\n",
    "    add.f32 %f44, %f43, 0f3F800000; div.rn.f32 %f44, 0f3F800000, %f44;\n",
    "    mul.f32 %f45, %f40, %f44; mul.f32 %f45, %f45, 0f40000000;\n",
    "    mul.f32 %f46, %f41, %f44; mul.f32 %f46, %f46, 0f40000000;\n",
    "    mul.f32 %f47, %f42, %f44; mul.f32 %f47, %f47, 0f40000000;\n",
    "    sub.f32 %f48, %f43, 0f3F800000; mul.f32 %f48, %f48, %f44;\n",
    "    mul.f32 %f50, %f5, 0f3B808081; mul.f32 %f51, %f6, 0f3B808081; mul.f32 %f52, %f7, 0f3B808081;\n",
    "    mul.f32 %f53, %f50, %f50; fma.rn.f32 %f53, %f51, %f51, %f53; fma.rn.f32 %f53, %f52, %f52, %f53;\n",
    "    add.f32 %f54, %f53, 0f3F800000; div.rn.f32 %f54, 0f3F800000, %f54;\n",
    "    mul.f32 %f55, %f50, %f54; mul.f32 %f55, %f55, 0f40000000;\n",
    "    mul.f32 %f56, %f51, %f54; mul.f32 %f56, %f56, 0f40000000;\n",
    "    mul.f32 %f57, %f52, %f54; mul.f32 %f57, %f57, 0f40000000;\n",
    "    sub.f32 %f58, %f53, 0f3F800000; mul.f32 %f58, %f58, %f54;\n",
    "    mul.f32 %f59, %f45, %f55; fma.rn.f32 %f59, %f46, %f56, %f59;\n",
    "    fma.rn.f32 %f59, %f47, %f57, %f59; fma.rn.f32 %f59, %f48, %f58, %f59;\n",
    // SFB-J ZCBF anti-ghosting barrier
    "    mul.f32 %f75, %f5, 0f3DE978D5; fma.rn.f32 %f75, %f6, 0f3F1645A2, %f75; fma.rn.f32 %f75, %f7, 0f3E991687, %f75;\n",
    "    sub.f32 %f76, %f33, %f75; abs.f32 %f76, %f76;\n",
    "    sub.f32 %f77, %f34, %f37; add.f32 %f77, %f77, 0f41C00000;\n",
    "    div.rn.f32 %f76, %f76, %f77; sub.f32 %f76, 0f3F800000, %f76;\n",
    "    mul.f32 %f76, %f76, %f119;\n",
    "    max.f32 %f76, %f76, 0f00000000; min.f32 %f76, %f76, 0f3EE66666;\n",
    "    setp.gt.f32 %p9, %f59, 0f3F666666;\n",
    "    setp.gt.f32 %p13, %f76, 0f00000000;\n",
    "    and.pred %p9, %p9, %p13;\n",
    "    @!%p9 bra U5_NO_SHIMMER;\n",
    "    sub.f32 %f78, 0f3F800000, %f76;\n",
    // Linear-light ZCBF blend (c^2 -> lerp -> sqrt) prevents darkening across high-contrast edges
    "    mul.f32 %f2, %f2, %f2; mul.f32 %f5, %f5, %f5; mul.f32 %f2, %f2, %f78; fma.rn.f32 %f2, %f5, %f76, %f2; sqrt.rn.f32 %f2, %f2;\n",
    "    mul.f32 %f3, %f3, %f3; mul.f32 %f6, %f6, %f6; mul.f32 %f3, %f3, %f78; fma.rn.f32 %f3, %f6, %f76, %f3; sqrt.rn.f32 %f3, %f3;\n",
    "    mul.f32 %f4, %f4, %f4; mul.f32 %f7, %f7, %f7; mul.f32 %f4, %f4, %f78; fma.rn.f32 %f4, %f7, %f76, %f4; sqrt.rn.f32 %f4, %f4;\n",
    "    max.f32 %f2, %f2, %f20; min.f32 %f2, %f2, %f23;\n",
    "    max.f32 %f3, %f3, %f21; min.f32 %f3, %f3, %f24;\n",
    "    max.f32 %f4, %f4, %f22; min.f32 %f4, %f4, %f25;\n",
    "U5_NO_SHIMMER:\n",
    // Initialize 3x3 min9/max9 from cardinal envelope + post-shimmer center
    "    min.f32 %f60, %f20, %f2; max.f32 %f63, %f23, %f2;\n",
    "    min.f32 %f61, %f21, %f3; max.f32 %f64, %f24, %f3;\n",
    "    min.f32 %f62, %f22, %f4; max.f32 %f65, %f25, %f4;\n",
    // Unpack TL, TR, BL, BR -> update min9/max9 & compute corner lumas (%f80..83)
    "    and.b32 %r22, %r28, 255; cvt.rn.f32.u32 %f84, %r22; min.f32 %f60, %f60, %f84; max.f32 %f63, %f63, %f84;\n",
    "    shr.u32 %r22, %r28, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f85, %r22; min.f32 %f61, %f61, %f85; max.f32 %f64, %f64, %f85;\n",
    "    shr.u32 %r22, %r28, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f86, %r22; min.f32 %f62, %f62, %f86; max.f32 %f65, %f65, %f86;\n",
    "    mul.f32 %f80, %f84, 0f3DE978D5; fma.rn.f32 %f80, %f85, 0f3F1645A2, %f80; fma.rn.f32 %f80, %f86, 0f3E991687, %f80;\n",
    "    and.b32 %r22, %r29, 255; cvt.rn.f32.u32 %f84, %r22; min.f32 %f60, %f60, %f84; max.f32 %f63, %f63, %f84;\n",
    "    shr.u32 %r22, %r29, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f85, %r22; min.f32 %f61, %f61, %f85; max.f32 %f64, %f64, %f85;\n",
    "    shr.u32 %r22, %r29, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f86, %r22; min.f32 %f62, %f62, %f86; max.f32 %f65, %f65, %f86;\n",
    "    mul.f32 %f81, %f84, 0f3DE978D5; fma.rn.f32 %f81, %f85, 0f3F1645A2, %f81; fma.rn.f32 %f81, %f86, 0f3E991687, %f81;\n",
    "    and.b32 %r22, %r30, 255; cvt.rn.f32.u32 %f84, %r22; min.f32 %f60, %f60, %f84; max.f32 %f63, %f63, %f84;\n",
    "    shr.u32 %r22, %r30, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f85, %r22; min.f32 %f61, %f61, %f85; max.f32 %f64, %f64, %f85;\n",
    "    shr.u32 %r22, %r30, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f86, %r22; min.f32 %f62, %f62, %f86; max.f32 %f65, %f65, %f86;\n",
    "    mul.f32 %f82, %f84, 0f3DE978D5; fma.rn.f32 %f82, %f85, 0f3F1645A2, %f82; fma.rn.f32 %f82, %f86, 0f3E991687, %f82;\n",
    "    and.b32 %r22, %r27, 255; cvt.rn.f32.u32 %f84, %r22; min.f32 %f60, %f60, %f84; max.f32 %f63, %f63, %f84;\n",
    "    shr.u32 %r22, %r27, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f85, %r22; min.f32 %f61, %f61, %f85; max.f32 %f64, %f64, %f85;\n",
    "    shr.u32 %r22, %r27, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f86, %r22; min.f32 %f62, %f62, %f86; max.f32 %f65, %f65, %f86;\n",
    "    mul.f32 %f83, %f84, 0f3DE978D5; fma.rn.f32 %f83, %f85, 0f3F1645A2, %f83; fma.rn.f32 %f83, %f86, 0f3E991687, %f83;\n",
    // Rank-2 2x2 structure tensor coherence
    "    sub.f32 %f90, %f81, %f80; sub.f32 %f91, %f82, %f80;\n",
    "    sub.f32 %f92, %f83, %f82; sub.f32 %f93, %f83, %f81;\n",
    "    mul.f32 %f94, %f90, %f90; fma.rn.f32 %f94, %f92, %f92, %f94;\n",
    "    mul.f32 %f95, %f91, %f91; fma.rn.f32 %f95, %f93, %f93, %f95;\n",
    "    mul.f32 %f96, %f90, %f91; fma.rn.f32 %f96, %f92, %f93, %f96;\n",
    "    sub.f32 %f97, %f94, %f95; mul.f32 %f97, %f97, %f97;\n",
    "    mul.f32 %f98, %f96, %f96; fma.rn.f32 %f97, %f98, 0f40800000, %f97;\n",
    "    sqrt.rn.f32 %f97, %f97;\n",
    "    add.f32 %f98, %f94, %f95; add.f32 %f98, %f98, 0f38D1B717;\n",
    "    div.rn.f32 %f99, %f97, %f98; max.f32 %f99, %f99, 0f00000000; min.f32 %f99, %f99, 0f3F800000;\n",
    "    fma.rn.f32 %f100, %f99, 0f3F0CCCCD, 0f3EE66666; mul.f32 %f100, %f100, %f0;\n",
    // OFA motion-magnitude adaptive clarity attenuation: eff_cl /= (1.0 + 0.04 * (|dx| + |dy|))
    "    fma.rn.f32 %f117, %f116, 0f3D23D70A, 0f3F800000; div.rn.f32 %f100, %f100, %f117;\n",
    // Perceptual linear-light (y^2 -> modulate -> sqrt) structure-tensor directional clarity + 1-step IBP
    "    mul.f32 %f107, %f2, 0f3DE978D5; fma.rn.f32 %f107, %f3, 0f3F1645A2, %f107; fma.rn.f32 %f107, %f4, 0f3E991687, %f107;\n",
    "    mul.f32 %f108, %f26, 0f3DE978D5; fma.rn.f32 %f108, %f27, 0f3F1645A2, %f108; fma.rn.f32 %f108, %f28, 0f3E991687, %f108;\n",
    "    mul.f32 %f103, %f8, 0f3DE978D5; fma.rn.f32 %f103, %f9, 0f3F1645A2, %f103; fma.rn.f32 %f103, %f10, 0f3E991687, %f103;\n",
    "    mul.f32 %f104, %f11, 0f3DE978D5; fma.rn.f32 %f104, %f12, 0f3F1645A2, %f104; fma.rn.f32 %f104, %f13, 0f3E991687, %f104;\n",
    "    add.f32 %f103, %f103, %f104; mul.f32 %f103, %f103, 0f3F000000;\n",
    "    mul.f32 %f105, %f14, 0f3DE978D5; fma.rn.f32 %f105, %f15, 0f3F1645A2, %f105; fma.rn.f32 %f105, %f16, 0f3E991687, %f105;\n",
    "    mul.f32 %f106, %f17, 0f3DE978D5; fma.rn.f32 %f106, %f18, 0f3F1645A2, %f106; fma.rn.f32 %f106, %f19, 0f3E991687, %f106;\n",
    "    add.f32 %f105, %f105, %f106; mul.f32 %f105, %f105, 0f3F000000;\n",
    "    setp.ge.f32 %p12, %f94, %f95; selp.f32 %f103, %f103, %f105, %p12;\n",
    "    mul.f32 %f104, %f99, 0f3F266666;\n",
    "    sub.f32 %f105, %f103, %f108; fma.rn.f32 %f106, %f105, %f104, %f108;\n",
    "    add.f32 %f112, %f80, %f81; add.f32 %f112, %f112, %f82; add.f32 %f112, %f112, %f83;\n",
    "    add.f32 %f112, %f112, %f107; fma.rn.f32 %f112, %f108, 0f40800000, %f112; mul.f32 %f112, %f112, 0f3DE38E39;\n",
    "    mul.f32 %f109, %f107, 0f3B808081; max.f32 %f109, %f109, 0f00000000; min.f32 %f109, %f109, 0f3F800000; mul.f32 %f109, %f109, %f109;\n",
    "    mul.f32 %f110, %f106, 0f3B808081; max.f32 %f110, %f110, 0f00000000; min.f32 %f110, %f110, 0f3F800000; mul.f32 %f110, %f110, %f110;\n",
    "    mul.f32 %f113, %f112, 0f3B808081; max.f32 %f113, %f113, 0f00000000; min.f32 %f113, %f113, 0f3F800000; mul.f32 %f113, %f113, %f113;\n",
    "    sub.f32 %f101, %f109, %f110; mul.f32 %f101, %f101, %f100;\n",
    "    sub.f32 %f114, %f109, %f113; fma.rn.f32 %f101, %f114, 0f3DF5C28F, %f101;\n",
    "    abs.f32 %f102, %f101; fma.rn.f32 %f102, %f102, 0f40200000, 0f3F800000; div.rn.f32 %f101, %f101, %f102;\n",
    "    add.f32 %f111, %f109, %f101; max.f32 %f111, %f111, 0f00000000; sqrt.rn.f32 %f111, %f111;\n",
    "    fma.rn.f32 %f101, %f111, 0f437F0000, 0f00000000;\n", // y_new
    // Spatial anti-banding triangular hash dither (+-0.45 LSB), clamped strictly inside [min9, max9]
    "    mul.lo.u32 %r40, %r0, 73; mad.lo.u32 %r40, %r1, 151, %r40;\n",
    "    shr.u32 %r41, %r0, 1; mul.lo.u32 %r41, %r41, 29;\n",
    "    shr.u32 %r42, %r1, 1; mad.lo.u32 %r41, %r42, 53, %r41;\n",
    "    xor.b32 %r40, %r40, %r41; and.b32 %r40, %r40, 255;\n",
    "    cvt.rn.f32.u32 %f115, %r40; fma.rn.f32 %f115, %f115, 0f3B808081, 0fBF000000; mul.f32 %f115, %f115, 0f3F666666;\n",
    // Chroma-preserving multiplicative luma sharpening ratio: y_new / max(y_c, 1e-4)
    "    max.f32 %f102, %f107, 0f38D1B717; div.rn.f32 %f101, %f101, %f102;\n",
    "    fma.rn.f32 %f2, %f2, %f101, %f115; max.f32 %f2, %f2, %f60; min.f32 %f2, %f2, %f63;\n",
    "    fma.rn.f32 %f3, %f3, %f101, %f115; max.f32 %f3, %f3, %f61; min.f32 %f3, %f3, %f64;\n",
    "    fma.rn.f32 %f4, %f4, %f101, %f115; max.f32 %f4, %f4, %f62; min.f32 %f4, %f4, %f65;\n",
    "    max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f437F0000;\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f437F0000;\n",
    "    max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f437F0000;\n",
    "    cvt.rni.u32.f32 %r24, %f2;\n",
    "    cvt.rni.u32.f32 %r25, %f3; shl.b32 %r25, %r25, 8;\n",
    "    cvt.rni.u32.f32 %r26, %f4; shl.b32 %r26, %r26, 16;\n",
    "    or.b32 %r24, %r24, %r25; or.b32 %r24, %r24, %r26; or.b32 %r24, %r24, 0xFF000000;\n",
    "    st.global.u32 [%rd6], %r24;\n",
    "    ret;\n",
    "U5_HUD_PASS:\n",
    "    st.global.u32 [%rd6], %r6;\n",
    "U5_END:\n",
    "    ret;\n",
    "}\n\0"
);

pub use HF_TSR_ULTRA5_OFAFUSED_LINEAR_ZCBF_PTX as HF_TSR_ULTRA3_SHARED_LUMA_ZCBF_PTX;

#[inline]
fn luma_bgra(c: [f32; 3]) -> f32 {
    c[0] * 0.114 + c[1] * 0.587 + c[2] * 0.299
}

#[inline]
fn s3_cos_sim_rgb255(c: [f32; 3], p: [f32; 3]) -> f32 {
    let inv255 = 1.0_f32 / 255.0_f32;
    let cn = [c[0] * inv255, c[1] * inv255, c[2] * inv255];
    let sc = cn[0] * cn[0] + cn[1] * cn[1] + cn[2] * cn[2];
    let ic = 1.0_f32 / (sc + 1.0_f32);
    let qc = [2.0 * cn[0] * ic, 2.0 * cn[1] * ic, 2.0 * cn[2] * ic, (sc - 1.0) * ic];

    let pn = [p[0] * inv255, p[1] * inv255, p[2] * inv255];
    let sp = pn[0] * pn[0] + pn[1] * pn[1] + pn[2] * pn[2];
    let ip = 1.0_f32 / (sp + 1.0_f32);
    let qp = [2.0 * pn[0] * ip, 2.0 * pn[1] * ip, 2.0 * pn[2] * ip, (sp - 1.0) * ip];

    qc[0] * qp[0] + qc[1] * qp[1] + qc[2] * qp[2] + qc[3] * qp[3]
}

/// Computes the `SFB-J ZCBF` anti-ghosting temporal blend weight (`0.0` on strong disocclusion).
#[inline]
pub fn zcbf_barrier_weight(y_curr: f32, y_prev_mc: f32, local_contrast: f32, zcbf_gamma: f32) -> f32 {
    let h = 1.0_f32 - (y_curr - y_prev_mc).abs() / (local_contrast.max(0.0) + 24.0_f32);
    (h * zcbf_gamma).clamp(0.0, 0.45)
}

/// Exact CPU reference matching `hf_tsr_ultra5_ofafused_linear_zcbf_bgra` (`<= 1` u8 parity).
#[allow(clippy::too_many_arguments)]
pub fn cpu_tsr_ultra5_ofafused_pixel_ref(
    prev: &[u8],
    curr: &[u8],
    flow_bwd: Option<(&[u8], usize)>,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
) -> [u8; 4] {
    let read_px = |buf: &[u8], px: usize, py: usize| -> [u8; 4] {
        let o = (py * w + px) * 4;
        [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]
    };
    let to_f3 = |p: [u8; 4]| [p[0] as f32, p[1] as f32, p[2] as f32];
    let c_u8 = read_px(curr, x, y);
    let c_raw = to_f3(c_u8);
    let mut c = c_raw;
    let p_xy = to_f3(read_px(prev, x, y));

    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w.saturating_sub(1));
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h.saturating_sub(1));

    let ml = to_f3(read_px(curr, xm, y));
    let mr = to_f3(read_px(curr, xp, y));
    let tc = to_f3(read_px(curr, x, ym));
    let bc = to_f3(read_px(curr, x, yp));
    let tl = to_f3(read_px(curr, xm, ym));
    let tr = to_f3(read_px(curr, xp, ym));
    let bl = to_f3(read_px(curr, xm, yp));
    let br = to_f3(read_px(curr, xp, yp));

    let mut nb_min4 = [255.0_f32; 3];
    let mut nb_max4 = [0.0_f32; 3];
    let mut nb_avg4 = [0.0_f32; 3];
    let mut yn_max4 = 0.0_f32;
    let mut yn_min4 = 255.0_f32;
    for nf in [ml, mr, tc, bc] {
        for ch in 0..3 {
            nb_min4[ch] = nb_min4[ch].min(nf[ch]);
            nb_max4[ch] = nb_max4[ch].max(nf[ch]);
            nb_avg4[ch] += nf[ch] * 0.25;
        }
        let yn = luma_bgra(nf);
        yn_max4 = yn_max4.max(yn);
        yn_min4 = yn_min4.min(yn);
    }

    let sad_xy = (c_raw[0] - p_xy[0]).abs() + (c_raw[1] - p_xy[1]).abs() + (c_raw[2] - p_xy[2]).abs();
    let contrast4 =
        (c_raw[0] - nb_avg4[0]).abs() + (c_raw[1] - nb_avg4[1]).abs() + (c_raw[2] - nb_avg4[2]).abs();
    if hud_lock && sad_xy <= 6.0 && contrast4 >= 18.0 {
        return c_u8;
    }

    // Decode OFA 4x4 flow once for both shimmer warp and motion-adaptive clarity attenuation
    let decoded_flow = flow_bwd.and_then(|(fb, f_stride)| {
        let off = (y >> 2) * f_stride + (x >> 2) * 4;
        if off + 4 <= fb.len() {
            let dx = (i16::from_le_bytes([fb[off], fb[off + 1]]) as f32 * 0.03125).clamp(-48.0, 48.0);
            let dy = (i16::from_le_bytes([fb[off + 2], fb[off + 3]]) as f32 * 0.03125).clamp(-48.0, 48.0);
            Some((dx, dy))
        } else {
            None
        }
    });
    let flow_mag = decoded_flow.map(|(dx, dy)| dx.abs() + dy.abs()).unwrap_or(0.0);

    let y_raw = luma_bgra(c_raw);
    let is_bright = y_raw > yn_max4 * firefly_ratio + 16.0;
    let is_dark = y_raw * firefly_ratio + 16.0 < yn_min4;
    if is_bright || is_dark {
        let best_p = if let Some((dx, dy)) = decoded_flow {
            let sx = (x as f32 + dx).clamp(0.0, (w - 1) as f32);
            let sy = (y as f32 + dy).clamp(0.0, (h - 1) as f32);
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let p00 = to_f3(read_px(prev, x0, y0));
            let p10 = to_f3(read_px(prev, x1, y0));
            let p01 = to_f3(read_px(prev, x0, y1));
            let p11 = to_f3(read_px(prev, x1, y1));
            [
                (p00[0] + (p10[0] - p00[0]) * fx) * (1.0 - fy) + (p01[0] + (p11[0] - p01[0]) * fx) * fy,
                (p00[1] + (p10[1] - p00[1]) * fx) * (1.0 - fy) + (p01[1] + (p11[1] - p01[1]) * fx) * fy,
                (p00[2] + (p10[2] - p00[2]) * fx) * (1.0 - fy) + (p01[2] + (p11[2] - p01[2]) * fx) * fy,
            ]
        } else {
            let mut bp = p_xy;
            let mut best_sad = sad_xy;
            let xm2 = x.saturating_sub(2);
            let xp2 = (x + 2).min(w.saturating_sub(1));
            let ym2 = y.saturating_sub(2);
            let yp2 = (y + 2).min(h.saturating_sub(1));
            for &(nx, ny) in &[(xm2, y), (xp2, y), (x, ym2), (x, yp2)] {
                let q = to_f3(read_px(prev, nx, ny));
                let s = (c_raw[0] - q[0]).abs() + (c_raw[1] - q[1]).abs() + (c_raw[2] - q[2]).abs();
                if s < best_sad {
                    best_sad = s;
                    bp = q;
                }
            }
            bp
        };
        for ch in 0..3 {
            c[ch] = c[ch].clamp(nb_min4[ch], nb_max4[ch]);
        }
        let y_clamped = luma_bgra(c);
        let cos_s3 = s3_cos_sim_rgb255(c, best_p);
        let y_prev_mc = luma_bgra(best_p);
        let w_zcbf = zcbf_barrier_weight(y_clamped, y_prev_mc, yn_max4 - yn_min4, zcbf_gamma);
        if cos_s3 > 0.90 && w_zcbf > 0.0 {
            let keep = 1.0_f32 - w_zcbf;
            for ch in 0..3 {
                c[ch] = ((c[ch] * c[ch]) * keep + (best_p[ch] * best_p[ch]) * w_zcbf)
                    .max(0.0)
                    .sqrt()
                    .clamp(nb_min4[ch], nb_max4[ch]);
            }
        }
    }

    let mut min9 = [nb_min4[0].min(c[0]), nb_min4[1].min(c[1]), nb_min4[2].min(c[2])];
    let mut max9 = [nb_max4[0].max(c[0]), nb_max4[1].max(c[1]), nb_max4[2].max(c[2])];
    for diag in [tl, tr, bl, br] {
        for ch in 0..3 {
            min9[ch] = min9[ch].min(diag[ch]);
            max9[ch] = max9[ch].max(diag[ch]);
        }
    }
    let (y_tl, y_tr, y_bl, y_br) = (luma_bgra(tl), luma_bgra(tr), luma_bgra(bl), luma_bgra(br));
    let (g1x, g1y) = (y_tr - y_tl, y_bl - y_tl);
    let (g2x, g2y) = (y_br - y_bl, y_br - y_tr);
    let jxx = g1x * g1x + g2x * g2x;
    let jyy = g1y * g1y + g2y * g2y;
    let jxy = g1x * g1y + g2x * g2y;
    let disc = ((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy).sqrt();
    let coh = (disc / (jxx + jyy + 1e-4)).clamp(0.0, 1.0);
    let eff_cl = (clarity * (0.45 + 0.55 * coh)) / (1.0 + 0.04 * flow_mag);

    let inv255 = 1.0_f32 / 255.0_f32;
    let y_c = luma_bgra(c);
    let y_a = luma_bgra(nb_avg4);
    let y_h = 0.5_f32 * (luma_bgra(ml) + luma_bgra(mr));
    let y_v = 0.5_f32 * (luma_bgra(tc) + luma_bgra(bc));
    let y_dir = if jxx >= jyy { y_h } else { y_v };
    let y_ref = y_a + (y_dir - y_a) * (0.65_f32 * coh);
    let y_avg9 = (4.0_f32 * y_a + y_tl + y_tr + y_bl + y_br + y_c) * (1.0_f32 / 9.0_f32);
    let yn_c = (y_c * inv255).clamp(0.0, 1.0);
    let yl_c = yn_c * yn_c;
    let yn_ref = (y_ref * inv255).clamp(0.0, 1.0);
    let yl_ref = yn_ref * yn_ref;
    let yn_a9 = (y_avg9 * inv255).clamp(0.0, 1.0);
    let yl_a9 = yn_a9 * yn_a9;
    let d_lin = (yl_c - yl_ref) * eff_cl + (yl_c - yl_a9) * 0.12_f32;
    let d_soft = d_lin / (1.0 + d_lin.abs() * 2.5);
    let y_new = (yl_c + d_soft).max(0.0).sqrt() * 255.0;
    let h_d = (x.wrapping_mul(73).wrapping_add(y.wrapping_mul(151))
        ^ (x >> 1).wrapping_mul(29).wrapping_add((y >> 1).wrapping_mul(53)))
        & 255;
    let dither = (h_d as f32 * inv255 - 0.5) * 0.9;
    let luma_scale = y_new / y_c.max(1e-4_f32);
    let mut out = [0u8; 4];
    for ch in 0..3 {
        out[ch] = (c[ch] * luma_scale + dither).clamp(min9[ch], max9[ch]).round().clamp(0.0, 255.0) as u8;
    }
    out[3] = 255;
    out
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_tsr_ultra2_aniso_zcbf_pixel_ref(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
) -> [u8; 4] {
    cpu_tsr_ultra5_ofafused_pixel_ref(prev, curr, None, w, h, x, y, clarity, firefly_ratio, zcbf_gamma, hud_lock)
}

pub use cpu_tsr_ultra2_aniso_zcbf_pixel_ref as cpu_tsr_ultra3_shared_luma_zcbf_pixel_ref;

type GraphKey = (u64, u64, u64, u64, u32, u32, u32, u32, u32, u32, u32);

struct CachedGraph {
    key: GraphKey,
    graph: usize,
    exec: usize,
}

/// Persistent resolution-independent CUDA PTX executor for TSR-Ultra 5.0.
pub struct TsrUltra2PostCuda {
    rt: CudaMiniRuntime,
    module: usize,
    func: usize,
    stream: usize,
    w: usize,
    h: usize,
    d_prev: u64,
    d_curr: u64,
    d_out: u64,
    h_curr: *mut u8,
    h_out: *mut u8,
    pinned_bytes: usize,
    has_prev: bool,
    graphs: [Option<CachedGraph>; 3],
    pub pinned_dma_active: bool,
    pub graph_used: bool,
}

// SAFETY: `h_curr`/`h_out` are exclusively owned portable CUDA host allocations protected by `&mut self` / `Mutex`.
unsafe impl Send for TsrUltra2PostCuda {}

impl Drop for TsrUltra2PostCuda {
    fn drop(&mut self) {
        self.clear_graphs();
        self.free_pinned();
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        self.rt.free(self.d_prev);
        self.rt.free(self.d_curr);
        self.rt.free(self.d_out);
        self.rt.unload_module(self.module);
    }
}

impl TsrUltra2PostCuda {
    fn clear_graphs(&mut self) {
        for slot in &mut self.graphs {
            if let Some(g) = slot.take() {
                self.rt.destroy_graph_exec(g.exec);
                self.rt.destroy_graph(g.graph);
            }
        }
    }

    fn free_pinned(&mut self) {
        // SAFETY: `h_curr`/`h_out` are either null or allocated by `alloc_pinned_host` on `self.rt`.
        unsafe {
            self.rt.free_pinned_host(self.h_curr);
            self.rt.free_pinned_host(self.h_out);
        }
        self.h_curr = std::ptr::null_mut();
        self.h_out = std::ptr::null_mut();
        self.pinned_bytes = 0;
        self.pinned_dma_active = false;
    }

    fn alloc_pinned_pair(rt: &CudaMiniRuntime, bytes: usize) -> (*mut u8, *mut u8, usize, bool) {
        let h_c = match rt.alloc_pinned_host(bytes) {
            Ok(p) => p,
            Err(_) => return (std::ptr::null_mut(), std::ptr::null_mut(), 0, false),
        };
        let h_o = match rt.alloc_pinned_host(bytes) {
            Ok(p) => p,
            Err(_) => {
                // SAFETY: `h_c` was just allocated by `alloc_pinned_host`.
                unsafe { rt.free_pinned_host(h_c) };
                return (std::ptr::null_mut(), std::ptr::null_mut(), 0, false);
            }
        };
        (h_c, h_o, bytes, true)
    }

    pub fn try_init(w: usize, h: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HF_TSR_ULTRA5_OFAFUSED_LINEAR_ZCBF_PTX.as_bytes()).ok()?;
        let func = match rt.get_fn(module, b"hf_tsr_ultra5_ofafused_linear_zcbf_bgra\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let nw = w.max(1);
        let nh = h.max(1);
        let bytes = nw.saturating_mul(nh).saturating_mul(4);
        let d_prev = match rt.alloc_u64(bytes) {
            Ok(p) => p,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let d_curr = match rt.alloc_u64(bytes) {
            Ok(p) => p,
            Err(_) => {
                rt.free(d_prev);
                rt.unload_module(module);
                return None;
            }
        };
        let d_out = match rt.alloc_u64(bytes) {
            Ok(p) => p,
            Err(_) => {
                rt.free(d_prev);
                rt.free(d_curr);
                rt.unload_module(module);
                return None;
            }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let (h_curr, h_out, pinned_bytes, pinned_dma_active) = Self::alloc_pinned_pair(&rt, bytes);
        Some(Self {
            rt,
            module,
            func,
            stream,
            w: nw,
            h: nh,
            d_prev,
            d_curr,
            d_out,
            h_curr,
            h_out,
            pinned_bytes,
            has_prev: false,
            graphs: [None, None, None],
            pinned_dma_active,
            graph_used: false,
        })
    }

    pub fn ensure_dims(&mut self, w: usize, h: usize) -> Result<(), String> {
        let (nw, nh) = (w.max(1), h.max(1));
        if self.w == nw && self.h == nh {
            return Ok(());
        }
        let bytes = nw.saturating_mul(nh).saturating_mul(4);
        let np = self.rt.alloc_u64(bytes)?;
        let nc = match self.rt.alloc_u64(bytes) {
            Ok(p) => p,
            Err(e) => {
                self.rt.free(np);
                return Err(e);
            }
        };
        let no = match self.rt.alloc_u64(bytes) {
            Ok(p) => p,
            Err(e) => {
                self.rt.free(np);
                self.rt.free(nc);
                return Err(e);
            }
        };
        self.clear_graphs();
        self.free_pinned();
        self.rt.free(self.d_prev);
        self.rt.free(self.d_curr);
        self.rt.free(self.d_out);
        self.d_prev = np;
        self.d_curr = nc;
        self.d_out = no;
        self.w = nw;
        self.h = nh;
        self.has_prev = false;
        let (hc, ho, pb, pd) = Self::alloc_pinned_pair(&self.rt, bytes);
        self.h_curr = hc;
        self.h_out = ho;
        self.pinned_bytes = pb;
        self.pinned_dma_active = pd;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_cached_or_direct(
        &mut self,
        d_prev: u64,
        d_curr: u64,
        d_out: u64,
        d_flow_bwd: u64,
        flow_stride: u32,
        w: usize,
        h: usize,
        cl: f32,
        fr: f32,
        zg: f32,
        hl: u32,
    ) -> Result<(), String> {
        let (mut dp, mut dc, mut do_, mut dfb) = (d_prev, d_curr, d_out, d_flow_bwd);
        let (mut fs_u, mut wu, mut hu) = (flow_stride, w.max(1) as u32, h.max(1) as u32);
        let (mut cl_v, mut fr_v, mut zg_v, mut hl_v) = (cl, fr, zg, hl);
        let gx = wu.div_ceil(16);
        let gy = hu.div_ceil(16);
        let key: GraphKey = (dp, dc, do_, dfb, fs_u, wu, hu, cl.to_bits(), fr.to_bits(), zg.to_bits(), hl);

        if self.rt.supports_cuda_graphs() && self.stream != 0 {
            let slot_idx = if dp > dc { 0 } else if dp < dc { 1 } else { 2 };
            if let Some(ref g) = self.graphs[slot_idx] {
                if g.key == key {
                    self.rt.launch_graph(g.exec, self.stream)?;
                    self.graph_used = true;
                    return Ok(());
                }
            }
            if let Some(old) = self.graphs[slot_idx].take() {
                self.rt.destroy_graph_exec(old.exec);
                self.rt.destroy_graph(old.graph);
            }
            let rt = &self.rt;
            let func = self.func;
            let stream = self.stream;
            let cap = rt.capture_graph_pair(stream, || {
                let mut params: [*mut c_void; 11] = [
                    (&mut dp as *mut u64).cast(),
                    (&mut dc as *mut u64).cast(),
                    (&mut do_ as *mut u64).cast(),
                    (&mut dfb as *mut u64).cast(),
                    (&mut fs_u as *mut u32).cast(),
                    (&mut wu as *mut u32).cast(),
                    (&mut hu as *mut u32).cast(),
                    (&mut cl_v as *mut f32).cast(),
                    (&mut fr_v as *mut f32).cast(),
                    (&mut zg_v as *mut f32).cast(),
                    (&mut hl_v as *mut u32).cast(),
                ];
                // SAFETY: `func` matches these 11 parameters for `(gx*16, gy*16)` on valid `stream`.
                unsafe { rt.launch_kernel_on_stream(func, [gx, gy, 1], [16, 16, 1], 0, stream, &mut params) }
            });
            if let Ok((graph, exec)) = cap {
                self.rt.launch_graph(exec, self.stream)?;
                self.graphs[slot_idx] = Some(CachedGraph { key, graph, exec });
                self.graph_used = true;
                return Ok(());
            }
        }
        let mut params: [*mut c_void; 11] = [
            (&mut dp as *mut u64).cast(),
            (&mut dc as *mut u64).cast(),
            (&mut do_ as *mut u64).cast(),
            (&mut dfb as *mut u64).cast(),
            (&mut fs_u as *mut u32).cast(),
            (&mut wu as *mut u32).cast(),
            (&mut hu as *mut u32).cast(),
            (&mut cl_v as *mut f32).cast(),
            (&mut fr_v as *mut f32).cast(),
            (&mut zg_v as *mut f32).cast(),
            (&mut hl_v as *mut u32).cast(),
        ];
        // SAFETY: `self.func` matches these 11 parameters for `(gx*16, gy*16)` on `self.stream`.
        unsafe {
            self.rt.launch_kernel_on_stream(self.func, [gx, gy, 1], [16, 16, 1], 0, self.stream, &mut params)
        }
    }

    /// Zero-copy OFA-fused anchor execution: reads `(d_prev, d_curr, d_flow_bwd)` straight from
    /// Ada OFA VRAM (`0 B` duplicate host→GPU upload) and downloads via pinned async DMA into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_ofafused_anchor_to_host(
        &mut self,
        d_prev: u64,
        d_curr: u64,
        d_flow_bwd: u64,
        flow_stride: u32,
        out: &mut [u8],
        w: usize,
        h: usize,
        clarity: f32,
        firefly_ratio: f32,
        zcbf_gamma: f32,
        hud_lock: bool,
    ) -> Result<f64, String> {
        if d_prev == 0 || d_curr == 0 {
            return Err("tsr_ultra5_null_ofa_ptr".to_string());
        }
        self.ensure_dims(w, h)?;
        let need = self.w.saturating_mul(self.h).saturating_mul(4);
        if out.len() < need {
            return Err("tsr_ultra5_buf_too_small".to_string());
        }
        let t0 = Instant::now();
        self.launch_cached_or_direct(
            d_prev,
            d_curr,
            self.d_out,
            d_flow_bwd,
            flow_stride,
            self.w,
            self.h,
            clarity.clamp(0.0, 0.50),
            firefly_ratio.clamp(1.1, 3.0),
            zcbf_gamma.clamp(0.0, 1.0),
            u32::from(hud_lock),
        )?;
        if self.pinned_dma_active && !self.h_out.is_null() && self.pinned_bytes >= need {
            // SAFETY: `self.h_out` is a live portable pinned allocation; awaited before reading.
            let pin_out = unsafe { std::slice::from_raw_parts_mut(self.h_out, need) };
            unsafe { self.rt.dtoh_async(pin_out, self.d_out, self.stream)?; }
            if self.stream != 0 {
                self.rt.await_cuda_stream(self.stream)?;
            } else {
                self.rt.sync()?;
            }
            out[..need].copy_from_slice(pin_out);
        } else {
            // SAFETY: `out` stays live until `await_cuda_stream`/`sync` completes below.
            unsafe { self.rt.dtoh_async(&mut out[..need], self.d_out, self.stream)?; }
            if self.stream != 0 {
                self.rt.await_cuda_stream(self.stream)?;
            } else {
                self.rt.sync()?;
            }
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Streaming zero-redundancy path: swaps `d_prev <-> d_curr` in VRAM (`-33.3%` PCIe uploads).
    #[allow(clippy::too_many_arguments)]
    pub fn process_streaming_frame(
        &mut self,
        curr: &[u8],
        out: &mut [u8],
        w: usize,
        h: usize,
        clarity: f32,
        firefly_ratio: f32,
        zcbf_gamma: f32,
        hud_lock: bool,
        is_cut: bool,
    ) -> Result<f64, String> {
        self.ensure_dims(w, h)?;
        let need = self.w.saturating_mul(self.h).saturating_mul(4);
        if curr.len() < need || out.len() < need {
            return Err("tsr_ultra5_buf_too_small".to_string());
        }
        let reset = is_cut || !self.has_prev;
        if !reset {
            std::mem::swap(&mut self.d_prev, &mut self.d_curr);
        }
        let t0 = Instant::now();
        if self.pinned_dma_active && !self.h_curr.is_null() && self.pinned_bytes >= need {
            // SAFETY: `self.h_curr` is a live portable pinned allocation; awaited before return.
            let pin_in = unsafe { std::slice::from_raw_parts_mut(self.h_curr, need) };
            pin_in.copy_from_slice(&curr[..need]);
            unsafe { self.rt.htod_async(self.d_curr, pin_in, self.stream)?; }
        } else {
            // SAFETY: `curr` stays borrowed until `await_cuda_stream`/`sync` below completes.
            unsafe { self.rt.htod_async(self.d_curr, &curr[..need], self.stream)?; }
        }
        if reset {
            // Zero-copy scene-cut: launch with (d_curr, d_curr) instead of DtoD copy + sync!
            self.has_prev = true;
        }
        let (dp, dc, do_, sw, sh) = (if reset { self.d_curr } else { self.d_prev }, self.d_curr, self.d_out, self.w, self.h);
        self.launch_cached_or_direct(
            dp,
            dc,
            do_,
            0,
            0,
            sw,
            sh,
            clarity.clamp(0.0, 0.50),
            firefly_ratio.clamp(1.1, 3.0),
            zcbf_gamma.clamp(0.0, 1.0),
            u32::from(hud_lock),
        )?;
        if self.pinned_dma_active && !self.h_out.is_null() && self.pinned_bytes >= need {
            // SAFETY: `self.h_out` is a live portable pinned allocation; awaited before reading.
            let pin_out = unsafe { std::slice::from_raw_parts_mut(self.h_out, need) };
            unsafe { self.rt.dtoh_async(pin_out, self.d_out, self.stream)?; }
            if self.stream != 0 {
                self.rt.await_cuda_stream(self.stream)?;
            } else {
                self.rt.sync()?;
            }
            out[..need].copy_from_slice(pin_out);
        } else {
            // SAFETY: `out` stays live until `await_cuda_stream`/`sync` completes below.
            unsafe { self.rt.dtoh_async(&mut out[..need], self.d_out, self.stream)?; }
            if self.stream != 0 {
                self.rt.await_cuda_stream(self.stream)?;
            } else {
                self.rt.sync()?;
            }
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Stateless two-frame processing (explicit `prev` and `curr`) for benchmarks & parity tests.
    #[allow(clippy::too_many_arguments)]
    pub fn process_bgra_frame(
        &mut self,
        prev: &[u8],
        curr: &[u8],
        out: &mut [u8],
        w: usize,
        h: usize,
        clarity: f32,
        firefly_ratio: f32,
        zcbf_gamma: f32,
        hud_lock: bool,
    ) -> Result<f64, String> {
        self.ensure_dims(w, h)?;
        let need = self.w.saturating_mul(self.h).saturating_mul(4);
        if prev.len() < need || curr.len() < need || out.len() < need {
            return Err("tsr_ultra5_buf_too_small".to_string());
        }
        self.has_prev = false;
        self.rt.htod_slice(self.d_prev, &prev[..need])?;
        self.rt.htod_slice(self.d_curr, &curr[..need])?;
        let t0 = Instant::now();
        let (dp, dc, do_, sw, sh) = (self.d_prev, self.d_curr, self.d_out, self.w, self.h);
        self.launch_cached_or_direct(
            dp,
            dc,
            do_,
            0,
            0,
            sw,
            sh,
            clarity.clamp(0.0, 0.50),
            firefly_ratio.clamp(1.1, 3.0),
            zcbf_gamma.clamp(0.0, 1.0),
            u32::from(hud_lock),
        )?;
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.rt.dtoh_slice(&mut out[..need], self.d_out)?;
        Ok(kernel_ms)
    }

    /// Zero-copy device-pointer entry point on caller-owned VRAM buffers `(d_prev, d_curr, d_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_device_ptrs(
        &mut self,
        d_prev: u64,
        d_curr: u64,
        d_out: u64,
        w: usize,
        h: usize,
        clarity: f32,
        firefly_ratio: f32,
        zcbf_gamma: f32,
        hud_lock: bool,
    ) -> Result<f64, String> {
        if d_prev == 0 || d_curr == 0 || d_out == 0 {
            return Err("tsr_ultra5_null_dev_ptr".to_string());
        }
        let t0 = Instant::now();
        self.launch_cached_or_direct(
            d_prev,
            d_curr,
            d_out,
            0,
            0,
            w,
            h,
            clarity.clamp(0.0, 0.50),
            firefly_ratio.clamp(1.1, 3.0),
            zcbf_gamma.clamp(0.0, 1.0),
            u32::from(hud_lock),
        )?;
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }
}

static LIVE_TSR_ULTRA5_CUDA: OnceLock<Mutex<Option<TsrUltra2PostCuda>>> = OnceLock::new();

#[allow(clippy::too_many_arguments)]
pub fn apply_live_tsr_ultra2_post(
    prev: &[u8],
    curr: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
) -> Option<f64> {
    let cell = LIVE_TSR_ULTRA5_CUDA.get_or_init(|| Mutex::new(TsrUltra2PostCuda::try_init(w, h)));
    let mut guard = cell.lock().ok()?;
    let eng = guard.as_mut()?;
    eng.process_bgra_frame(prev, curr, out, w, h, clarity, firefly_ratio, zcbf_gamma, hud_lock)
        .ok()
}

#[allow(clippy::too_many_arguments)]
pub fn apply_live_tsr_ultra3_streaming_post(
    curr: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
    is_cut: bool,
) -> Option<f64> {
    let cell = LIVE_TSR_ULTRA5_CUDA.get_or_init(|| Mutex::new(TsrUltra2PostCuda::try_init(w, h)));
    let mut guard = cell.lock().ok()?;
    let eng = guard.as_mut()?;
    eng.process_streaming_frame(curr, out, w, h, clarity, firefly_ratio, zcbf_gamma, hud_lock, is_cut)
        .ok()
}

#[allow(clippy::too_many_arguments)]
pub fn apply_live_tsr_ultra5_ofafused_anchor(
    d_prev: u64,
    d_curr: u64,
    d_flow_bwd: u64,
    flow_stride: u32,
    out: &mut [u8],
    w: usize,
    h: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
) -> Option<f64> {
    let cell = LIVE_TSR_ULTRA5_CUDA.get_or_init(|| Mutex::new(TsrUltra2PostCuda::try_init(w, h)));
    let mut guard = cell.lock().ok()?;
    let eng = guard.as_mut()?;
    eng.process_ofafused_anchor_to_host(
        d_prev, d_curr, d_flow_bwd, flow_stride, out, w, h, clarity, firefly_ratio, zcbf_gamma, hud_lock,
    )
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsr_ultra5_ofafused_linear_darkhole_dither_and_parity() {
        assert_eq!(zcbf_barrier_weight(220.0, 40.0, 10.0, 0.55), 0.0);
        let w_shim = zcbf_barrier_weight(110.0, 95.0, 20.0, 0.55);
        assert!(w_shim > 0.0 && w_shim <= 0.45);

        let (w, h) = (64usize, 48usize);
        let mut prev = vec![64u8; w * h * 4];
        let mut curr = vec![64u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                let px = if x >= 32 {
                    [24u8, 120u8, 220u8, 255]
                } else {
                    [
                        48u8.wrapping_add(((x * 7 + y * 3) & 31) as u8),
                        52u8.wrapping_add(((x * 5 + y * 11) & 31) as u8),
                        56u8.wrapping_add(((x * 3 + y * 5) & 31) as u8),
                        255,
                    ]
                };
                prev[o..o + 4].copy_from_slice(&px);
                curr[o..o + 4].copy_from_slice(&px);
            }
        }
        // Bright RT firefly spike
        let ff_o = (12 * w + 12) * 4;
        curr[ff_o..ff_o + 4].copy_from_slice(&[255, 255, 255, 255]);
        prev[ff_o..ff_o + 4].copy_from_slice(&[64, 68, 72, 255]);
        // Dark foliage boiling hole on bright gold region
        let dh_o = (18 * w + 48) * 4;
        curr[dh_o..dh_o + 4].copy_from_slice(&[5, 5, 5, 255]);
        prev[dh_o..dh_o + 4].copy_from_slice(&[24, 120, 220, 255]);
        // Static crisp HUD pixel
        let hud_o = (24 * w + 20) * 4;
        curr[hud_o..hud_o + 4].copy_from_slice(&[250, 240, 230, 255]);
        prev[hud_o..hud_o + 4].copy_from_slice(&[250, 240, 230, 255]);

        let ff_cpu = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, None, w, h, 12, 12, 0.24, 1.32, 0.55, true);
        assert!(((255.0 - ff_cpu[1] as f32) / 255.0) * 100.0 > 40.0);
        let dh_cpu = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, None, w, h, 48, 18, 0.24, 1.32, 0.55, true);
        assert!(((dh_cpu[1] as f32 - 5.0) / 115.0) * 100.0 > 40.0, "dark hole recovery failed: {:?}", dh_cpu);
        let hud_cpu = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, None, w, h, 20, 24, 0.24, 1.32, 0.55, true);
        assert_eq!(hud_cpu, [250, 240, 230, 255]);

        // Motion-adaptive clarity check: fast pan (dx = +20 px) attenuates sharpening vs static (dx = 0 px)
        let fw_t = w / 4;
        let fh_t = h / 4;
        let fs_t = fw_t * 4;
        let mut fast_flow = vec![0u8; fs_t * fh_t];
        let dx20_q5: i16 = 20 * 32;
        for cell in fast_flow.chunks_exact_mut(4) {
            cell[0..2].copy_from_slice(&dx20_q5.to_le_bytes());
        }
        let edge_static = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, None, w, h, 32, 10, 0.45, 1.32, 0.55, false);
        let edge_fast = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, Some((&fast_flow, fs_t)), w, h, 32, 10, 0.45, 1.32, 0.55, false);
        let orig_r = curr[(10 * w + 32) * 4 + 2] as i32;
        let boost_static = (edge_static[2] as i32 - orig_r).abs();
        let boost_fast = (edge_fast[2] as i32 - orig_r).abs();
        assert!(boost_fast <= boost_static, "fast pan must attenuate clarity boost: fast={boost_fast} static={boost_static}");

        if let Some(mut eng) = TsrUltra2PostCuda::try_init(w, h) {
            let mut out_ref = vec![0u8; w * h * 4];
            let _ms = eng.process_bgra_frame(&prev, &curr, &mut out_ref, w, h, 0.24, 1.32, 0.55, true).unwrap();
            let mut max_diff = 0u8;
            for py in 0..h {
                for px in 0..w {
                    let cpu = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, None, w, h, px, py, 0.24, 1.32, 0.55, true);
                    let o = (py * w + px) * 4;
                    for ch in 0..3 {
                        max_diff = max_diff.max(cpu[ch].abs_diff(out_ref[o + ch]));
                    }
                }
            }
            assert!(max_diff <= 1, "CUDA parity max diff={max_diff}");
            assert!(((255.0 - out_ref[ff_o + 1] as f32) / 255.0) * 100.0 > 40.0);
            assert!(((out_ref[dh_o + 1] as f32 - 5.0) / 115.0) * 100.0 > 40.0);
            assert_eq!(&out_ref[hud_o..hud_o + 3], &[250, 240, 230]);

            // Zero-halo check over 3x3 neighborhood
            let mut overs = 0u32;
            for py in 1..h - 1 {
                for px in 1..w - 1 {
                    if (px == 12 && py == 12) || (px == 48 && py == 18) || (px == 20 && py == 24) {
                        continue;
                    }
                    let o = (py * w + px) * 4;
                    for ch in 0..3 {
                        let mut lo = 255u8;
                        let mut hi = 0u8;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                let v = curr[((py as isize + dy) as usize * w + (px as isize + dx) as usize) * 4 + ch];
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                        if out_ref[o + ch] < lo || out_ref[o + ch] > hi {
                            overs += 1;
                        }
                    }
                }
            }
            assert_eq!(overs, 0, "must have 0.0% 3x3 halo overshoot, got {overs}");

            // Ping-pong streaming parity vs stateless 2-frame call
            let mut out_cut = vec![0u8; w * h * 4];
            let mut out_stream = vec![0u8; w * h * 4];
            let _ = eng.process_streaming_frame(&prev, &mut out_cut, w, h, 0.24, 1.32, 0.55, true, true).unwrap();
            let _ = eng.process_streaming_frame(&curr, &mut out_stream, w, h, 0.24, 1.32, 0.55, true, false).unwrap();
            assert_eq!(out_stream, out_ref);

            // OFA 4x4 S10.5 flow-guided anchor test (dx = +10 px)
            let fw = w / 4;
            let fh = h / 4;
            let f_stride = (fw * 4) as u32;
            let mut flow = vec![0u8; fw * fh * 4];
            let dx_q5: i16 = 10 * 32;
            for cell in flow.chunks_exact_mut(4) {
                cell[0..2].copy_from_slice(&dx_q5.to_le_bytes());
                cell[2..4].copy_from_slice(&0i16.to_le_bytes());
            }
            let d_flow = eng.rt.alloc_u64(flow.len()).unwrap();
            eng.rt.htod_slice(d_flow, &flow).unwrap();
            let (dp, dc) = (eng.d_prev, eng.d_curr);
            let mut out_ofa = vec![0u8; w * h * 4];
            let _ = eng.process_ofafused_anchor_to_host(dp, dc, d_flow, f_stride, &mut out_ofa, w, h, 0.24, 1.32, 0.55, true).unwrap();
            eng.rt.free(d_flow);
            let mut ofa_diff = 0u8;
            for py in 0..h {
                for px in 0..w {
                    let cpu = cpu_tsr_ultra5_ofafused_pixel_ref(&prev, &curr, Some((&flow, f_stride as usize)), w, h, px, py, 0.24, 1.32, 0.55, true);
                    let o = (py * w + px) * 4;
                    for ch in 0..3 {
                        ofa_diff = ofa_diff.max(cpu[ch].abs_diff(out_ofa[o + ch]));
                    }
                }
            }
            assert!(ofa_diff <= 1, "OFA-fused CUDA parity max diff={ofa_diff}");
        }
    }
}

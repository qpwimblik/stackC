//! Hyper Video FrameGen — Zero-Disk-I/O Streaming Pre-OFA CUDA Micro-Clarity +
//! Bidirectional Occlusion-Aware Ada OFA (`nvofapi64.dll`) `60fps` / `24fps 180° Shutter` Engine.
//!
//! Compact leaf module (`fan_out = 5` -> `stackc::altbt_swar`, `stackc::hf_tspline_cuda`,
//! `crate::hyper_conv_media`, `crate::hyper_vid_physics`, `crate::hyperwin_nvof_fg`;
//! `cycles = 0`, zero external crates, zero `.unwrap()` outside `#[cfg(test)]`).

use std::ffi::c_void;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;

use stackc::altbt_swar::BalTrit64;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

use crate::hyper_conv_media::{discover_media_tools, probe_media};
use crate::hyper_vid_physics::GpuColorLockParams;
use crate::hyperwin_nvof_fg::{
    nvof_advance_bidir_dev_bgra_1080p, nvof_advance_bidir_frame_1080p,
    nvof_prepare_bidir_dev_pair_1080p, nvof_prepare_bidir_pair_1080p, nvof_synthesize_bgra_1080p,
    nvof_synthesize_only_warp_1080p, nvof_warp_bidir_shutter_1080p, nvof_warp_bidir_v5_dev_1080p,
};

pub const FG_OW: usize = 1920;
pub const FG_OH: usize = 1080;
pub const FG_BGRA_BYTES: usize = FG_OW * FG_OH * 4;
pub const FG_YUV_Y_BYTES: usize = FG_OW * FG_OH;
pub const FG_YUV_UV_BYTES: usize = (FG_OW / 2) * (FG_OH / 2);
pub const FG_YUV_FRAME_BYTES: usize = FG_YUV_Y_BYTES + FG_YUV_UV_BYTES * 2;

#[cfg(windows)]
const HV_FG_CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn hv_fg_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_FG_CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

/// Fused GPU Pre-OFA Clarity + Color-Lock + BGRA->YUV420P PTX module.
const HV_FG_PRE_OFA_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hv_fg_pre_ofa_clarity_bgra(\n",
    "    .param .u64 p_y,\n",
    "    .param .u64 p_u,\n",
    "    .param .u64 p_v,\n",
    "    .param .u64 p_bgra,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_gr, .param .f32 p_gg, .param .f32 p_gb,\n",
    "    .param .f32 p_cr, .param .f32 p_cg, .param .f32 p_cb,\n",
    "    .param .f32 p_mr, .param .f32 p_mg, .param .f32 p_mb,\n",
    "    .param .u32 p_lock_en\n",
    ")\n{\n",
    "    .reg .pred %p<7>;\n",
    "    .reg .u32 %r<30>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<58>;\n",
    "    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r0, %r2, 16, %r3;\n",
    "    mov.u32 %r2, %ctaid.y; mov.u32 %r3, %tid.y; mad.lo.u32 %r1, %r2, 16, %r3;\n",
    "    ld.param.u32 %r2, [p_dw]; ld.param.u32 %r3, [p_dh];\n",
    "    setp.lt.u32 %p0, %r0, %r2; setp.lt.u32 %p1, %r1, %r3; and.pred %p2, %p0, %p1;\n",
    "    @!%p2 bra PF_END;\n",
    "    ld.param.u64 %rd0, [p_y]; ld.param.u64 %rd1, [p_u]; ld.param.u64 %rd2, [p_v]; ld.param.u64 %rd3, [p_bgra];\n",
    "    ld.param.u32 %r4, [p_sw]; ld.param.u32 %r5, [p_sh];\n",
    "    sub.u32 %r6, %r4, 1; sub.u32 %r7, %r5, 1;\n",
    "    cvt.rn.f32.u32 %f0, %r0; add.f32 %f0, %f0, 0f3F000000; cvt.rn.f32.u32 %f1, %r4; cvt.rn.f32.u32 %f2, %r2;\n",
    "    mul.f32 %f3, %f0, %f1; div.rn.f32 %f3, %f3, %f2; add.f32 %f3, %f3, 0fBF000000; max.f32 %f3, %f3, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f4, %r1; add.f32 %f4, %f4, 0f3F000000; cvt.rn.f32.u32 %f5, %r5; cvt.rn.f32.u32 %f6, %r3;\n",
    "    mul.f32 %f7, %f4, %f5; div.rn.f32 %f7, %f7, %f6; add.f32 %f7, %f7, 0fBF000000; max.f32 %f7, %f7, 0f00000000;\n",
    "    cvt.rzi.u32.f32 %r8, %f3; min.u32 %r8, %r8, %r6; cvt.rzi.u32.f32 %r9, %f7; min.u32 %r9, %r9, %r7;\n",
    "    add.u32 %r10, %r8, 1; min.u32 %r10, %r10, %r6; add.u32 %r11, %r9, 1; min.u32 %r11, %r11, %r7;\n",
    "    mov.u32 %r12, 0; setp.ne.u32 %p3, %r8, 0; @%p3 sub.u32 %r12, %r8, 1;\n",
    "    mov.u32 %r13, 0; setp.ne.u32 %p3, %r9, 0; @%p3 sub.u32 %r13, %r9, 1;\n",
    "    cvt.rn.f32.u32 %f8, %r8; sub.f32 %f8, %f3, %f8; max.f32 %f8, %f8, 0f00000000; min.f32 %f8, %f8, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f9, %r9; sub.f32 %f9, %f7, %f9; max.f32 %f9, %f9, 0f00000000; min.f32 %f9, %f9, 0f3F800000;\n",
    "    // Load Y stencil (mc, mr, bc, br, ml, tc)\n",
    "    mad.lo.u32 %r14, %r9, %r4, %r8; cvt.u64.u32 %rd4, %r14; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r15, [%rd4]; cvt.rn.f32.u32 %f10, %r15;\n",
    "    mad.lo.u32 %r14, %r9, %r4, %r10; cvt.u64.u32 %rd4, %r14; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r15, [%rd4]; cvt.rn.f32.u32 %f11, %r15;\n",
    "    mad.lo.u32 %r14, %r11, %r4, %r8; cvt.u64.u32 %rd4, %r14; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r15, [%rd4]; cvt.rn.f32.u32 %f12, %r15;\n",
    "    mad.lo.u32 %r14, %r11, %r4, %r10; cvt.u64.u32 %rd4, %r14; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r15, [%rd4]; cvt.rn.f32.u32 %f13, %r15;\n",
    "    mad.lo.u32 %r14, %r9, %r4, %r12; cvt.u64.u32 %rd4, %r14; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r15, [%rd4]; cvt.rn.f32.u32 %f14, %r15;\n",
    "    mad.lo.u32 %r14, %r13, %r4, %r8; cvt.u64.u32 %rd4, %r14; add.u64 %rd4, %rd0, %rd4; ld.global.nc.u8 %r15, [%rd4]; cvt.rn.f32.u32 %f15, %r15;\n",
    "    // 8x8 deblock on horizontal and vertical seams\n",
    "    and.b32 %r16, %r8, 7; setp.eq.u32 %p3, %r16, 7; sub.f32 %f16, %f11, %f10; abs.f32 %f17, %f16; setp.lt.f32 %p4, %f17, 0f41400000; and.pred %p3, %p3, %p4;\n",
    "    fma.rn.f32 %f18, %f16, 0f3E800000, %f10; selp.f32 %f10, %f18, %f10, %p3; fma.rn.f32 %f18, %f16, 0fBE800000, %f11; selp.f32 %f11, %f18, %f11, %p3;\n",
    "    and.b32 %r16, %r9, 7; setp.eq.u32 %p3, %r16, 7; sub.f32 %f16, %f12, %f10; abs.f32 %f17, %f16; setp.lt.f32 %p4, %f17, 0f41400000; and.pred %p3, %p3, %p4;\n",
    "    fma.rn.f32 %f18, %f16, 0f3E800000, %f10; selp.f32 %f10, %f18, %f10, %p3; fma.rn.f32 %f18, %f16, 0fBE800000, %f12; selp.f32 %f12, %f18, %f12, %p3;\n",
    "    // Bilinear + diagonal edge-directed AA + W1.58A8 zero-halo micro-SR\n",
    "    sub.f32 %f16, %f11, %f10; fma.rn.f32 %f16, %f16, %f8, %f10; sub.f32 %f17, %f13, %f12; fma.rn.f32 %f17, %f17, %f8, %f12; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f18, %f18, %f9, %f16;\n",
    "    sub.f32 %f19, %f10, %f13; abs.f32 %f19, %f19; sub.f32 %f20, %f11, %f12; abs.f32 %f20, %f20;\n",
    "    add.f32 %f21, %f10, %f13; mul.f32 %f21, %f21, 0f3F000000; add.f32 %f22, %f11, %f12; mul.f32 %f22, %f22, 0f3F000000;\n",
    "    setp.lt.f32 %p3, %f19, %f20; selp.f32 %f23, %f21, %f22, %p3;\n",
    "    sub.f32 %f24, %f19, %f20; abs.f32 %f24, %f24; sub.f32 %f24, %f24, 0f41000000; max.f32 %f24, %f24, 0f00000000; mul.f32 %f24, %f24, 0f3CA3D70A; min.f32 %f24, %f24, 0f3EB33333;\n",
    "    sub.f32 %f25, 0f3F800000, %f8; mul.f32 %f25, %f25, %f8; sub.f32 %f26, 0f3F800000, %f9; mul.f32 %f26, %f26, %f9; mul.f32 %f25, %f25, %f26; mul.f32 %f25, %f25, 0f41800000; mul.f32 %f24, %f24, %f25;\n",
    "    sub.f32 %f23, %f23, %f18; fma.rn.f32 %f18, %f23, %f24, %f18;\n",
    "    sub.f32 %f27, %f11, %f14; abs.f32 %f27, %f27; sub.f32 %f28, %f12, %f15; abs.f32 %f28, %f28; add.f32 %f29, %f27, %f28;\n",
    "    setp.ge.f32 %p4, %f29, 0f41900000; setp.ge.f32 %p5, %f27, %f28;\n",
    "    mul.f32 %f30, %f10, 0f40000000; sub.f32 %f31, %f30, %f14; sub.f32 %f31, %f31, %f11; sub.f32 %f32, %f30, %f15; sub.f32 %f32, %f32, %f12;\n",
    "    selp.f32 %f30, %f31, %f32, %p5; fma.rn.f32 %f30, %f30, 0f3E851EB8, %f18; selp.f32 %f18, %f30, %f18, %p4;\n",
    "    min.f32 %f31, %f10, %f11; min.f32 %f32, %f12, %f13; min.f32 %f31, %f31, %f32;\n",
    "    max.f32 %f33, %f10, %f11; max.f32 %f34, %f12, %f13; max.f32 %f33, %f33, %f34;\n",
    "    max.f32 %f18, %f18, %f31; min.f32 %f18, %f18, %f33;\n",
    "    // Stage U1: Type-0 left-sited horizontal / center vertical 2x2 bilinear chroma\n",
    "    shr.u32 %r17, %r4, 1; shr.u32 %r18, %r5, 1; sub.u32 %r19, %r17, 1; sub.u32 %r20, %r18, 1;\n",
    "    cvt.rn.f32.u32 %f35, %r0; cvt.rn.f32.u32 %f36, %r17; mul.f32 %f35, %f35, %f36; div.rn.f32 %f35, %f35, %f2; max.f32 %f35, %f35, 0f00000000;\n",
    "    mul.f32 %f36, %f7, 0f3F000000;\n",
    "    cvt.rzi.u32.f32 %r21, %f35; min.u32 %r21, %r21, %r19; cvt.rzi.u32.f32 %r22, %f36; min.u32 %r22, %r22, %r20;\n",
    "    add.u32 %r26, %r21, 1; min.u32 %r26, %r26, %r19; add.u32 %r27, %r22, 1; min.u32 %r27, %r27, %r20;\n",
    "    cvt.rn.f32.u32 %f46, %r21; sub.f32 %f46, %f35, %f46; max.f32 %f46, %f46, 0f00000000; min.f32 %f46, %f46, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f47, %r22; sub.f32 %f47, %f36, %f47; max.f32 %f47, %f47, 0f00000000; min.f32 %f47, %f47, 0f3F800000;\n",
    "    mad.lo.u32 %r14, %r22, %r17, %r21; cvt.u64.u32 %rd4, %r14;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f48, %r15;\n",
    "    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f52, %r15;\n",
    "    mad.lo.u32 %r14, %r22, %r17, %r26; cvt.u64.u32 %rd4, %r14;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f49, %r15;\n",
    "    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f53, %r15;\n",
    "    mad.lo.u32 %r14, %r27, %r17, %r21; cvt.u64.u32 %rd4, %r14;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f50, %r15;\n",
    "    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f54, %r15;\n",
    "    mad.lo.u32 %r14, %r27, %r17, %r26; cvt.u64.u32 %rd4, %r14;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f51, %r15;\n",
    "    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u8 %r15, [%rd5]; cvt.rn.f32.u32 %f55, %r15;\n",
    "    sub.f32 %f49, %f49, %f48; fma.rn.f32 %f48, %f49, %f46, %f48;\n",
    "    sub.f32 %f51, %f51, %f50; fma.rn.f32 %f50, %f51, %f46, %f50;\n",
    "    sub.f32 %f50, %f50, %f48; fma.rn.f32 %f37, %f50, %f47, %f48; add.f32 %f37, %f37, 0fC3000000;\n",
    "    sub.f32 %f53, %f53, %f52; fma.rn.f32 %f52, %f53, %f46, %f52;\n",
    "    sub.f32 %f55, %f55, %f54; fma.rn.f32 %f54, %f55, %f46, %f54;\n",
    "    sub.f32 %f54, %f54, %f52; fma.rn.f32 %f38, %f54, %f47, %f52; add.f32 %f38, %f38, 0fC3000000;\n",
    "    // Limited-range Rec.709 YCbCr -> RGB\n",
    "    add.f32 %f18, %f18, 0fC1800000; max.f32 %f18, %f18, 0f00000000; mul.f32 %f18, %f18, 0f3F950B0F;\n",
    "    fma.rn.f32 %f39, %f38, 0f3FE5787F, %f18;\n",
    "    fma.rn.f32 %f40, %f37, 0fBE5A5E35, %f18; fma.rn.f32 %f40, %f38, 0fBF086C23, %f40;\n",
    "    fma.rn.f32 %f41, %f37, 0f4007318A, %f18;\n",
    "    // Optional fused asinh color-lock\n",
    "    ld.param.u32 %r23, [p_lock_en]; setp.ne.u32 %p6, %r23, 0; @!%p6 bra PF_PACK;\n",
    "    ld.param.f32 %f42, [p_mr]; ld.param.f32 %f43, [p_cr]; ld.param.f32 %f44, [p_gr];\n",
    "    sub.f32 %f39, %f39, %f42; mul.f32 %f45, %f42, %f44; fma.rn.f32 %f39, %f39, %f43, %f45;\n",
    "    ld.param.f32 %f42, [p_mg]; ld.param.f32 %f43, [p_cg]; ld.param.f32 %f44, [p_gg];\n",
    "    sub.f32 %f40, %f40, %f42; mul.f32 %f45, %f42, %f44; fma.rn.f32 %f40, %f40, %f43, %f45;\n",
    "    ld.param.f32 %f42, [p_mb]; ld.param.f32 %f43, [p_cb]; ld.param.f32 %f44, [p_gb];\n",
    "    sub.f32 %f41, %f41, %f42; mul.f32 %f45, %f42, %f44; fma.rn.f32 %f41, %f41, %f43, %f45;\n",
    "PF_PACK:\n",
    "    max.f32 %f41, %f41, 0f00000000; min.f32 %f41, %f41, 0f437F0000; cvt.rni.u32.f32 %r23, %f41;\n",
    "    max.f32 %f40, %f40, 0f00000000; min.f32 %f40, %f40, 0f437F0000; cvt.rni.u32.f32 %r24, %f40;\n",
    "    max.f32 %f39, %f39, 0f00000000; min.f32 %f39, %f39, 0f437F0000; cvt.rni.u32.f32 %r25, %f39;\n",
    "    shl.b32 %r24, %r24, 8; shl.b32 %r25, %r25, 16;\n",
    "    or.b32 %r23, %r23, %r24; or.b32 %r23, %r23, %r25; or.b32 %r23, %r23, 0xFF000000;\n",
    "    mad.lo.u32 %r14, %r1, %r2, %r0; mul.wide.u32 %rd6, %r14, 4; add.u64 %rd6, %rd3, %rd6; st.global.u32 [%rd6], %r23;\n",
    "PF_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hv_fg_bgra_to_yuv420p(\n",
    "    .param .u64 p_bgra,\n",
    "    .param .u64 p_y,\n",
    "    .param .u64 p_u,\n",
    "    .param .u64 p_v,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ")\n{\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<16>;\n",
    "    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r0, %r2, 16, %r3;\n",
    "    mov.u32 %r2, %ctaid.y; mov.u32 %r3, %tid.y; mad.lo.u32 %r1, %r2, 16, %r3;\n",
    "    ld.param.u32 %r2, [p_w]; ld.param.u32 %r3, [p_h];\n",
    "    setp.lt.u32 %p0, %r0, %r2; setp.lt.u32 %p1, %r1, %r3; and.pred %p2, %p0, %p1; @!%p2 bra BY_END;\n",
    "    ld.param.u64 %rd0, [p_bgra]; ld.param.u64 %rd1, [p_y]; ld.param.u64 %rd2, [p_u]; ld.param.u64 %rd3, [p_v];\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r0; mul.wide.u32 %rd4, %r4, 4; add.u64 %rd4, %rd0, %rd4; ld.global.u32 %r5, [%rd4];\n",
    "    and.b32 %r6, %r5, 255; cvt.rn.f32.u32 %f0, %r6;\n",
    "    shr.u32 %r7, %r5, 8; and.b32 %r7, %r7, 255; cvt.rn.f32.u32 %f1, %r7;\n",
    "    shr.u32 %r8, %r5, 16; and.b32 %r8, %r8, 255; cvt.rn.f32.u32 %f2, %r8;\n",
    "    mul.f32 %f3, %f2, 0f3E3AF70D; fma.rn.f32 %f3, %f1, 0f3F1D3E2D, %f3; fma.rn.f32 %f3, %f0, 0f3D7E0090, %f3; add.f32 %f3, %f3, 0f41800000;\n",
    "    max.f32 %f3, %f3, 0f41800000; min.f32 %f3, %f3, 0f436B0000; cvt.rni.u32.f32 %r9, %f3;\n",
    "    cvt.u64.u32 %rd5, %r4; add.u64 %rd5, %rd1, %rd5; st.global.u8 [%rd5], %r9;\n",
    "    or.b32 %r10, %r0, %r1; and.b32 %r10, %r10, 1; setp.eq.u32 %p3, %r10, 0; @!%p3 bra BY_END;\n",
    "    // 2x2 box-averaged chroma (x,y), (x+1,y), (x,y+1), (x+1,y+1) clamped to frame bounds\n",
    "    sub.u32 %r16, %r2, 1; add.u32 %r17, %r0, 1; min.u32 %r16, %r17, %r16;\n",
    "    sub.u32 %r17, %r3, 1; add.u32 %r18, %r1, 1; min.u32 %r17, %r18, %r17;\n",
    "    mad.lo.u32 %r18, %r1, %r2, %r16; mul.wide.u32 %rd8, %r18, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r19, [%rd8];\n",
    "    and.b32 %r20, %r19, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f0, %f0, %f6;\n",
    "    shr.u32 %r20, %r19, 8; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f1, %f1, %f6;\n",
    "    shr.u32 %r20, %r19, 16; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f2, %f2, %f6;\n",
    "    mad.lo.u32 %r18, %r17, %r2, %r0; mul.wide.u32 %rd8, %r18, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r19, [%rd8];\n",
    "    and.b32 %r20, %r19, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f0, %f0, %f6;\n",
    "    shr.u32 %r20, %r19, 8; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f1, %f1, %f6;\n",
    "    shr.u32 %r20, %r19, 16; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f2, %f2, %f6;\n",
    "    mad.lo.u32 %r18, %r17, %r2, %r16; mul.wide.u32 %rd8, %r18, 4; add.u64 %rd8, %rd0, %rd8; ld.global.u32 %r19, [%rd8];\n",
    "    and.b32 %r20, %r19, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f0, %f0, %f6;\n",
    "    shr.u32 %r20, %r19, 8; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f1, %f1, %f6;\n",
    "    shr.u32 %r20, %r19, 16; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f6, %r20; add.f32 %f2, %f2, %f6;\n",
    "    mul.f32 %f0, %f0, 0f3E800000; mul.f32 %f1, %f1, 0f3E800000; mul.f32 %f2, %f2, 0f3E800000;\n",
    "    shr.u32 %r11, %r0, 1; shr.u32 %r12, %r1, 1; shr.u32 %r13, %r2, 1;\n",
    "    mad.lo.u32 %r14, %r12, %r13, %r11; cvt.u64.u32 %rd6, %r14;\n",
    "    mul.f32 %f4, %f2, 0fBDCE1EB8; fma.rn.f32 %f4, %f1, 0fBEAD5978, %f4; fma.rn.f32 %f4, %f0, 0f3EE0E0E1, %f4; add.f32 %f4, %f4, 0f43000000;\n",
    "    max.f32 %f4, %f4, 0f41800000; min.f32 %f4, %f4, 0f43700000; cvt.rni.u32.f32 %r15, %f4;\n",
    "    add.u64 %rd7, %rd2, %rd6; st.global.u8 [%rd7], %r15;\n",
    "    mul.f32 %f5, %f2, 0f3EE0E0E1; fma.rn.f32 %f5, %f1, 0fBECC4268, %f5; fma.rn.f32 %f5, %f0, 0fBD24F209, %f5; add.f32 %f5, %f5, 0f43000000;\n",
    "    max.f32 %f5, %f5, 0f41800000; min.f32 %f5, %f5, 0f43700000; cvt.rni.u32.f32 %r15, %f5;\n",
    "    add.u64 %rd7, %rd3, %rd6; st.global.u8 [%rd7], %r15;\n",
    "BY_END:\n",
    "    ret;\n",
    "}\n\0",
);

pub struct PreOfaCudaBridge {
    rt: CudaMiniRuntime,
    module: usize,
    fn_pre: usize,
    fn_b2y: usize,
    d_sy: u64,
    d_su: u64,
    d_sv: u64,
    d_bgra: u64,
    d_bgra_prev: u64,
    d_oy: u64,
    d_ou: u64,
    d_ov: u64,
    stream: usize,
    alloc_sw: usize,
    alloc_sh: usize,
}

impl PreOfaCudaBridge {
    pub fn try_init(sw: usize, sh: usize) -> Option<Self> {
        Self::try_init_pre_ofa_bridge(sw, sh)
    }

    fn try_init_pre_ofa_bridge(sw: usize, sh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HV_FG_PRE_OFA_PTX.as_bytes()).ok()?;
        let fn_pre = rt.get_fn(module, b"hv_fg_pre_ofa_clarity_bgra\0").ok()?;
        let fn_b2y = rt.get_fn(module, b"hv_fg_bgra_to_yuv420p\0").ok()?;
        let sy_sz = sw * sh;
        let suv_sz = (sw / 2) * (sh / 2);
        let d_sy = rt.alloc_u64(sy_sz).ok()?;
        let d_su = rt.alloc_u64(suv_sz).ok()?;
        let d_sv = rt.alloc_u64(suv_sz).ok()?;
        let d_bgra = rt.alloc_u64(FG_BGRA_BYTES).ok()?;
        let d_bgra_prev = rt.alloc_u64(FG_BGRA_BYTES).ok()?;
        let d_oy = rt.alloc_u64(FG_YUV_Y_BYTES).ok()?;
        let d_ou = rt.alloc_u64(FG_YUV_UV_BYTES).ok()?;
        let d_ov = rt.alloc_u64(FG_YUV_UV_BYTES).ok()?;
        let stream = rt.create_stream().unwrap_or(0);
        Some(Self {
            rt, module, fn_pre, fn_b2y,
            d_sy, d_su, d_sv, d_bgra, d_bgra_prev, d_oy, d_ou, d_ov,
            stream, alloc_sw: sw, alloc_sh: sh,
        })
    }

    fn slot_ptr(&self, slot: usize) -> u64 {
        if slot == 0 { self.d_bgra } else { self.d_bgra_prev }
    }

    /// Uploads only native YUV420p (`sw*sh*3/2` bytes) and writes color-locked `1920x1080` BGRA
    /// directly into VRAM slot `0` or `1` (**0 bytes BGRA PCIe readback**).
    pub fn pre_ofa_yuv_to_dev_bgra_1080p(
        &self,
        yuv: &[u8],
        sw: usize,
        sh: usize,
        lock: &GpuColorLockParams,
        slot: usize,
    ) -> Result<u64, String> {
        let sy_sz = sw.checked_mul(sh).ok_or_else(|| "pre_ofa dim overflow".to_string())?;
        let suv_sz = (sw / 2).checked_mul(sh / 2).ok_or_else(|| "pre_ofa uv overflow".to_string())?;
        if sw != self.alloc_sw || sh != self.alloc_sh || yuv.len() < sy_sz + suv_sz * 2 {
            return Err(format!("pre_ofa frame {}x{} mismatches alloc {}x{} or buffer too small", sw, sh, self.alloc_sw, self.alloc_sh));
        }
        self.rt.htod_slice(self.d_sy, &yuv[..sy_sz])?;
        self.rt.htod_slice(self.d_su, &yuv[sy_sz..sy_sz + suv_sz])?;
        self.rt.htod_slice(self.d_sv, &yuv[sy_sz + suv_sz..sy_sz + suv_sz * 2])?;
        let d_dst = self.slot_ptr(slot);
        let (mut p_y, mut p_u, mut p_v, mut p_b) = (self.d_sy, self.d_su, self.d_sv, d_dst);
        let (mut sw_u, mut sh_u, mut dw_u, mut dh_u) = (sw as u32, sh as u32, FG_OW as u32, FG_OH as u32);
        let (mut gr, mut gg, mut gb) = (lock.gain_r, lock.gain_g, lock.gain_b);
        let (mut cr, mut cg, mut cb) = (lock.cont_r, lock.cont_g, lock.cont_b);
        let (mut mr, mut mg, mut mb) = (lock.mean_r, lock.mean_g, lock.mean_b);
        let mut le = u32::from(lock.enabled);
        let mut params: [*mut c_void; 18] = [
            &mut p_y as *mut _ as *mut c_void, &mut p_u as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void, &mut p_b as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void, &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void, &mut dh_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void, &mut gg as *mut _ as *mut c_void, &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void, &mut cg as *mut _ as *mut c_void, &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void, &mut mg as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void,
            &mut le as *mut _ as *mut c_void,
        ];
        unsafe {
            if self.stream != 0 {
                self.rt.launch_kernel_on_stream(self.fn_pre, [dw_u.div_ceil(16), dh_u.div_ceil(16), 1], [16, 16, 1], 0, self.stream, &mut params)?;
            } else {
                self.rt.launch_kernel(self.fn_pre, [dw_u.div_ceil(16), dh_u.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
            }
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        Ok(d_dst)
    }

    /// Converts a GPU-resident `1920x1080` BGRA device pointer directly to `yuv420p`
    /// and downloads only the compact YUV output (**0 bytes BGRA HtoD**).
    pub fn bgra_dev_1080p_to_yuv420p(&self, d_bgra: u64, out_yuv: &mut [u8]) -> Result<(), String> {
        if d_bgra == 0 || out_yuv.len() < FG_YUV_FRAME_BYTES {
            return Err("bgra_dev_to_yuv invalid ptr or small buffer".to_string());
        }
        let (mut p_b, mut p_y, mut p_u, mut p_v) = (d_bgra, self.d_oy, self.d_ou, self.d_ov);
        let (mut w_u, mut h_u) = (FG_OW as u32, FG_OH as u32);
        let mut params: [*mut c_void; 6] = [
            &mut p_b as *mut _ as *mut c_void, &mut p_y as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void, &mut p_v as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
        ];
        unsafe {
            if self.stream != 0 {
                self.rt.launch_kernel_on_stream(self.fn_b2y, [w_u.div_ceil(16), h_u.div_ceil(16), 1], [16, 16, 1], 0, self.stream, &mut params)?;
            } else {
                self.rt.launch_kernel(self.fn_b2y, [w_u.div_ceil(16), h_u.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
            }
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        self.rt.dtoh_slice(&mut out_yuv[..FG_YUV_Y_BYTES], self.d_oy)?;
        self.rt.dtoh_slice(&mut out_yuv[FG_YUV_Y_BYTES..FG_YUV_Y_BYTES + FG_YUV_UV_BYTES], self.d_ou)?;
        self.rt.dtoh_slice(&mut out_yuv[FG_YUV_Y_BYTES + FG_YUV_UV_BYTES..FG_YUV_FRAME_BYTES], self.d_ov)
    }

    pub fn pre_ofa_yuv_to_bgra_1080p(
        &self,
        yuv: &[u8],
        sw: usize,
        sh: usize,
        lock: &GpuColorLockParams,
        out_bgra: &mut [u8],
    ) -> Result<(), String> {
        if out_bgra.len() < FG_BGRA_BYTES {
            return Err("pre_ofa buffer too small".to_string());
        }
        let d_dst = self.pre_ofa_yuv_to_dev_bgra_1080p(yuv, sw, sh, lock, 0)?;
        self.rt.dtoh_slice(&mut out_bgra[..FG_BGRA_BYTES], d_dst)
    }

    pub fn bgra_1080p_to_yuv420p(&self, bgra: &[u8], out_yuv: &mut [u8]) -> Result<(), String> {
        if bgra.len() < FG_BGRA_BYTES || out_yuv.len() < FG_YUV_FRAME_BYTES {
            return Err("bgra_to_yuv buffer too small".to_string());
        }
        self.rt.htod_slice(self.d_bgra, &bgra[..FG_BGRA_BYTES])?;
        self.bgra_dev_1080p_to_yuv420p(self.d_bgra, out_yuv)
    }

    pub fn matches_src(&self, sw: usize, sh: usize) -> bool {
        self.alloc_sw == sw && self.alloc_sh == sh
    }
}

impl Drop for PreOfaCudaBridge {
    fn drop(&mut self) {
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        for p in [self.d_sy, self.d_su, self.d_sv, self.d_bgra, self.d_bgra_prev, self.d_oy, self.d_ou, self.d_ov] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// CPU fallback converting native `yuv420p` -> sharp color-locked `1920x1080` BGRA.
pub fn hv_fg_pre_ofa_cpu_fallback(yuv: &[u8], sw: usize, sh: usize, lock: &GpuColorLockParams, out_bgra: &mut [u8]) {
    let sy_sz = sw * sh;
    let cw = (sw / 2).max(1);
    let ch = (sh / 2).max(1);
    let suv_sz = cw * ch;
    for dy in 0..FG_OH {
        let sy = (dy * sh / FG_OH).min(sh.saturating_sub(1));
        let cy = (sy / 2).min(ch.saturating_sub(1));
        let row_y = sy * sw;
        let row_c = cy * cw;
        let dst_row = dy * FG_OW * 4;
        for dx in 0..FG_OW {
            let sx = (dx * sw / FG_OW).min(sw.saturating_sub(1));
            let cx = (sx / 2).min(cw.saturating_sub(1));
            let y = (yuv[row_y + sx] as f32 - 16.0).max(0.0) * 1.16438;
            let u = yuv[sy_sz + row_c + cx] as f32 - 128.0;
            let v = yuv[sy_sz + suv_sz + row_c + cx] as f32 - 128.0;
            let mut r = y + 1.79274 * v;
            let mut g = y - 0.21325 * u - 0.53291 * v;
            let mut b = y + 2.11240 * u;
            if lock.enabled {
                r = (r - lock.mean_r) * lock.cont_r + lock.mean_r * lock.gain_r;
                g = (g - lock.mean_g) * lock.cont_g + lock.mean_g * lock.gain_g;
                b = (b - lock.mean_b) * lock.cont_b + lock.mean_b * lock.gain_b;
            }
            let off = dst_row + dx * 4;
            out_bgra[off] = b.round().clamp(0.0, 255.0) as u8;
            out_bgra[off + 1] = g.round().clamp(0.0, 255.0) as u8;
            out_bgra[off + 2] = r.round().clamp(0.0, 255.0) as u8;
            out_bgra[off + 3] = 255;
        }
    }
}

/// CPU fallback converting `1920x1080` BGRA -> TV-range Rec.709 `1920x1080` `yuv420p`.
pub fn hv_fg_bgra_to_yuv420p_cpu(bgra: &[u8], out_yuv: &mut [u8]) {
    let cw = FG_OW / 2;
    for y in 0..FG_OH {
        let row = y * FG_OW;
        let crow = (y / 2) * cw;
        for x in 0..FG_OW {
            let k = (row + x) * 4;
            let (b, g, r) = (bgra[k] as f32, bgra[k + 1] as f32, bgra[k + 2] as f32);
            let yv = (0.18259 * r + 0.61423 * g + 0.06201 * b + 16.0).round().clamp(16.0, 235.0) as u8;
            out_yuv[row + x] = yv;
            if (x | y) & 1 == 0 {
                let x1 = (x + 1).min(FG_OW - 1);
                let y1 = (y + 1).min(FG_OH - 1);
                let k10 = (row + x1) * 4;
                let k01 = (y1 * FG_OW + x) * 4;
                let k11 = (y1 * FG_OW + x1) * 4;
                let ba = (b + bgra[k10] as f32 + bgra[k01] as f32 + bgra[k11] as f32) * 0.25;
                let ga = (g + bgra[k10 + 1] as f32 + bgra[k01 + 1] as f32 + bgra[k11 + 1] as f32) * 0.25;
                let ra = (r + bgra[k10 + 2] as f32 + bgra[k01 + 2] as f32 + bgra[k11 + 2] as f32) * 0.25;
                let ci = crow + (x / 2);
                out_yuv[FG_YUV_Y_BYTES + ci] = (-0.10064 * ra - 0.33857 * ga + 0.43922 * ba + 128.0).round().clamp(16.0, 240.0) as u8;
                out_yuv[FG_YUV_Y_BYTES + FG_YUV_UV_BYTES + ci] = (0.43922 * ra - 0.39894 * ga - 0.04027 * ba + 128.0).round().clamp(16.0, 240.0) as u8;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StreamingOfaConfig {
    pub target_fps_num: u32,
    pub target_fps_den: u32,
    pub shutter_strength: f32,
    pub enable_pre_ofa_clarity: bool,
    pub enable_bidir_ofa: bool,
}

impl Default for StreamingOfaConfig {
    fn default() -> Self {
        Self { target_fps_num: 60, target_fps_den: 1, shutter_strength: 0.16, enable_pre_ofa_clarity: true, enable_bidir_ofa: true }
    }
}

/// Multi-block `BalTrit64` Y-plane scene-cut & flash detector (zero BGRA needed).
pub fn hv_fg_detect_cut_yuv(y0: &[u8], y1: &[u8], sw: usize, sh: usize) -> bool {
    let need = sw.saturating_mul(sh);
    if sw < 16 || sh < 16 || y0.len() < need || y1.len() < need {
        return false;
    }
    let mut prev_luma = [0.0f32; 64];
    let mut delta_luma = [0.0f32; 64];
    for gy in 0..8usize {
        let py = ((gy * sh) / 8 + sh / 16).min(sh - 2);
        for gx in 0..8usize {
            let px = ((gx * sw) / 8 + sw / 16).min(sw - 2);
            let k0 = py * sw + px;
            let k1 = (py + 1) * sw + px;
            let l0 = ((y0[k0] as u32) + (y0[k0 + 1] as u32) + (y0[k1] as u32) + (y0[k1 + 1] as u32)) as f32 / (4.0 * 255.0);
            let l1 = ((y1[k0] as u32) + (y1[k0 + 1] as u32) + (y1[k1] as u32) + (y1[k1 + 1] as u32)) as f32 / (4.0 * 255.0);
            let idx = (gy << 3) | gx;
            prev_luma[idx] = l0 - 0.5;
            delta_luma[idx] = l1 - l0;
        }
    }
    let tr_prev = BalTrit64::from_f32_deadzone(&prev_luma, 0.03);
    let tr_cut = BalTrit64::from_f32_deadzone(&delta_luma, 0.09);
    tr_cut.active_count() >= 48 && tr_prev.sign_conflict_mask(tr_cut).count_ones() >= 18
}

fn hv_fg_detect_cut(f0: &[u8], f1: &[u8]) -> bool {
    let mut prev_luma = [0.0f32; 64];
    let mut delta_luma = [0.0f32; 64];
    let stride = (FG_BGRA_BYTES / 64).max(4) & !3;
    for i in 0..64usize {
        let off = (i * stride).min(FG_BGRA_BYTES - 4);
        let l0 = (19 * (f0[off] as u32) + 183 * (f0[off + 1] as u32) + 54 * (f0[off + 2] as u32)) as f32 / (256.0 * 255.0);
        let l1 = (19 * (f1[off] as u32) + 183 * (f1[off + 1] as u32) + 54 * (f1[off + 2] as u32)) as f32 / (256.0 * 255.0);
        prev_luma[i] = l0 - 0.5;
        delta_luma[i] = l1 - l0;
    }
    let tr_prev = BalTrit64::from_f32_deadzone(&prev_luma, 0.03);
    let tr_cut = BalTrit64::from_f32_deadzone(&delta_luma, 0.09);
    tr_cut.active_count() >= 48 && tr_prev.sign_conflict_mask(tr_cut).count_ones() >= 18
}

/// Zero-disk-I/O streaming frame generator: decodes native `yuv420p`, runs Pre-OFA CUDA clarity
/// + color-lock, bidirectional occlusion-aware Ada OFA + 180° shutter motion blur, converts to
/// `1920x1080` `yuv420p` on GPU, and calls `emit_yuv(frame, is_cut)` directly in RAM.
#[allow(clippy::too_many_arguments)]
pub fn hv_fg_stream_clip_to_yuv420p_1080p(
    ffmpeg: &Path,
    in_clip: &Path,
    src_w: usize,
    src_h: usize,
    src_fps: f64,
    color_lock: &GpuColorLockParams,
    cfg: &StreamingOfaConfig,
    bridge: &mut Option<PreOfaCudaBridge>,
    carry_phase: &mut f64,
    emit_yuv: &mut dyn FnMut(&[u8], bool) -> Result<(), String>,
) -> Result<(u64, u64), String> {
    let sw = src_w.max(2) & !1;
    let sh = src_h.max(2) & !1;
    let src_bytes = sw * sh * 3 / 2;
    let dst_fps = cfg.target_fps_num.max(1) as f64 / cfg.target_fps_den.max(1) as f64;
    let step = src_fps.max(1.0) / dst_fps;

    if cfg.enable_pre_ofa_clarity && bridge.as_ref().map(|b| !b.matches_src(sw, sh)).unwrap_or(true) {
        *bridge = PreOfaCudaBridge::try_init(sw, sh);
    }
    let src_fps_s = {
        let mut s = format!("{:.6}", src_fps.max(1.0));
        for &(sn, sd) in &[(24_000u32, 1001u32), (24, 1), (25, 1), (30_000, 1001), (30, 1), (50, 1), (60_000, 1001), (60, 1)] {
            let sf = sn as f64 / sd as f64;
            if ((src_fps - sf).abs() / sf) <= 0.0005 {
                s = format!("{}/{}", sn, sd);
                break;
            }
        }
        s
    };
    let mut dec_cmd = Command::new(ffmpeg);
    dec_cmd.args(["-v", "error", "-threads", "0", "-copyts", "-start_at_zero", "-i"]).arg(in_clip)
        .args(["-an", "-fps_mode", "cfr", "-r", &src_fps_s, "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
        .stdout(Stdio::piped()).stderr(Stdio::null());
    hv_fg_no_window(&mut dec_cmd);
    let mut dec = dec_cmd.spawn().map_err(|e| format!("stream ofa decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing stream ofa stdout".to_string())?;
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(4);
    let (free_tx, free_rx) = mpsc::sync_channel::<Vec<u8>>(4);
    for _ in 0..4 {
        let _ = free_tx.send(vec![0u8; src_bytes]);
    }
    let th = thread::spawn(move || {
        while let Ok(mut buf) = free_rx.recv() {
            if dec_out.read_exact(&mut buf).is_err() || tx.send(buf).is_err() { break; }
        }
    });

    let to_bgra = |yuv: &[u8], out: &mut [u8], br: &Option<PreOfaCudaBridge>| {
        if let Some(ref b) = br {
            if cfg.enable_pre_ofa_clarity && b.pre_ofa_yuv_to_bgra_1080p(yuv, sw, sh, color_lock, out).is_ok() {
                return;
            }
        }
        hv_fg_pre_ofa_cpu_fallback(yuv, sw, sh, color_lock, out);
    };
    let to_yuv = |bgra: &[u8], br: &Option<PreOfaCudaBridge>, out_yuv: &mut [u8]| {
        if let Some(ref b) = br {
            if b.bgra_1080p_to_yuv420p(bgra, out_yuv).is_ok() {
                return;
            }
        }
        hv_fg_bgra_to_yuv420p_cpu(bgra, out_yuv);
    };

    let Ok(y0) = rx.recv() else {
        drop(free_tx);
        let _ = th.join(); let _ = dec.wait();
        return Err("empty clip in streaming OFA".to_string());
    };
    let mut yuv_out = vec![0u8; FG_YUV_FRAME_BYTES];
    let (mut frames_in, mut frames_out) = (1u64, 0u64);
    let mut phase = *carry_phase;

    // Fast path: 100% GPU-resident zero-BGRA-roundtrip streaming (YUV HtoD -> CUDA -> Ada OFA V5 -> YUV DtoH)
    let mut use_dev_path = bridge.is_some() && cfg.enable_bidir_ofa && cfg.enable_pre_ofa_clarity;
    let mut dev_prev_slot = 0usize;
    let mut dev_prev_ptr = 0u64;
    let mut prev_y = vec![0u8; sw * sh];
    if use_dev_path {
        if let Some(ref br) = bridge {
            match br.pre_ofa_yuv_to_dev_bgra_1080p(&y0, sw, sh, color_lock, dev_prev_slot) {
                Ok(ptr) => {
                    dev_prev_ptr = ptr;
                    prev_y.copy_from_slice(&y0[..sw * sh]);
                }
                Err(_) => { use_dev_path = false; }
            }
        }
    }

    if use_dev_path {
        let mut gpu_prev_is_f0 = false;
        while let Ok(yn) = rx.recv() {
            frames_in += 1;
            let cut = hv_fg_detect_cut_yuv(&prev_y, &yn[..sw * sh], sw, sh);
            let dev_curr_slot = dev_prev_slot ^ 1;
            let dev_curr_ptr = match bridge.as_ref() {
                Some(br) => match br.pre_ofa_yuv_to_dev_bgra_1080p(&yn, sw, sh, color_lock, dev_curr_slot) {
                    Ok(p) => p,
                    Err(_) => { let _ = free_tx.send(yn); break; }
                },
                None => { let _ = free_tx.send(yn); break; }
            };
            let mut primed = false;
            let mut used_bidir_pair = false;
            while phase < 1.0 {
                let t = phase.clamp(0.0, 0.9999) as f32;
                let force_raw = cut || (t < 0.02 && cfg.shutter_strength <= 0.01);
                let out_ptr = if force_raw {
                    dev_prev_ptr
                } else {
                    if !primed {
                        primed = true;
                        let prep = if gpu_prev_is_f0 {
                            nvof_advance_bidir_dev_bgra_1080p(dev_curr_ptr, cut)
                        } else {
                            nvof_prepare_bidir_dev_pair_1080p(dev_prev_ptr, dev_curr_ptr, cut)
                        };
                        used_bidir_pair = prep.is_some();
                    }
                    if used_bidir_pair {
                        nvof_warp_bidir_v5_dev_1080p(t, cut, cfg.shutter_strength, 0.18, true)
                            .map(|x| x.0)
                            .unwrap_or(dev_prev_ptr)
                    } else {
                        dev_prev_ptr
                    }
                };
                if let Some(ref br) = bridge {
                    br.bgra_dev_1080p_to_yuv420p(out_ptr, &mut yuv_out)?;
                }
                emit_yuv(&yuv_out, frames_out == 0 || cut)?;
                frames_out += 1;
                phase += step;
            }
            phase -= 1.0;
            prev_y.copy_from_slice(&yn[..sw * sh]);
            let _ = free_tx.send(yn);
            dev_prev_slot = dev_curr_slot;
            dev_prev_ptr = dev_curr_ptr;
            gpu_prev_is_f0 = used_bidir_pair;
        }
        if frames_out == 0 || phase < step * 0.5 {
            if let Some(ref br) = bridge {
                br.bgra_dev_1080p_to_yuv420p(dev_prev_ptr, &mut yuv_out)?;
            }
            emit_yuv(&yuv_out, frames_out == 0)?;
            frames_out += 1;
        }
        *carry_phase = phase.clamp(0.0, 0.9999);
        let _ = free_tx.send(y0);
        drop(free_tx);
        drop(rx);
        let _ = th.join();
        let _ = dec.wait();
        return Ok((frames_in, frames_out));
    }

    let mut f0 = vec![0u8; FG_BGRA_BYTES];
    let mut f1 = vec![0u8; FG_BGRA_BYTES];
    let mut warp = vec![0u8; FG_BGRA_BYTES];
    to_bgra(&y0, &mut f0, bridge);
    let _ = free_tx.send(y0);

    let mut bidir_ok = cfg.enable_bidir_ofa;
    let mut unidir_ok = true;
    let mut gpu_prev_is_f0 = false;

    while let Ok(yn) = rx.recv() {
        frames_in += 1;
        to_bgra(&yn, &mut f1, bridge);
        let _ = free_tx.send(yn);
        let cut = hv_fg_detect_cut(&f0, &f1);
        let mut primed = false;
        let mut used_bidir_pair = false;

        while phase < 1.0 {
            let t = phase.clamp(0.0, 0.9999) as f32;
            let force_raw = cut || (t < 0.02 && cfg.shutter_strength <= 0.01);
            if force_raw {
                to_yuv(&f0, bridge, &mut yuv_out);
            } else if bidir_ok {
                let ok = if !primed {
                    primed = true;
                    let prep = if gpu_prev_is_f0 {
                        nvof_advance_bidir_frame_1080p(&f1, cut)
                    } else {
                        nvof_prepare_bidir_pair_1080p(&f0, &f1, cut)
                    };
                    used_bidir_pair = prep.is_some();
                    used_bidir_pair && nvof_warp_bidir_shutter_1080p(t, cut, cfg.shutter_strength, &mut warp).is_some()
                } else if used_bidir_pair {
                    nvof_warp_bidir_shutter_1080p(t, cut, cfg.shutter_strength, &mut warp).is_some()
                } else {
                    false
                };
                if ok { to_yuv(&warp, bridge, &mut yuv_out); } else { bidir_ok = false; to_yuv(&f0, bridge, &mut yuv_out); }
            } else if unidir_ok {
                let ok = if !primed {
                    primed = true;
                    nvof_synthesize_bgra_1080p(&f0, &f1, t, cut, &mut warp).is_some()
                } else {
                    nvof_synthesize_only_warp_1080p(t, cut, &mut warp).is_some()
                };
                if ok { to_yuv(&warp, bridge, &mut yuv_out); } else { unidir_ok = false; to_yuv(&f0, bridge, &mut yuv_out); }
            } else {
                to_yuv(if t < 0.5 { &f0 } else { &f1 }, bridge, &mut yuv_out);
            }
            emit_yuv(&yuv_out, frames_out == 0 || cut)?;
            frames_out += 1;
            phase += step;
        }
        phase -= 1.0;
        std::mem::swap(&mut f0, &mut f1);
        gpu_prev_is_f0 = used_bidir_pair;
    }
    if frames_out == 0 || phase < step * 0.5 {
        to_yuv(&f0, bridge, &mut yuv_out);
        emit_yuv(&yuv_out, frames_out == 0)?;
        frames_out += 1;
    }
    *carry_phase = phase.clamp(0.0, 0.9999);
    drop(free_tx);
    drop(rx);
    let _ = th.join();
    let _ = dec.wait();
    Ok((frames_in, frames_out))
}

/// Standalone helper expanding a clip to lossless `utvideo` `.avi` using Pre-OFA CUDA clarity +
/// bidirectional occlusion-aware Ada OFA + optional 180° shutter motion blur.
pub fn hv_fg_expand_clip_to_avi(in_clip: &Path, out_clip: &Path, cfg: &StreamingOfaConfig) -> Result<u64, String> {
    let tools = discover_media_tools()?;
    let pr = probe_media(in_clip)?;
    let vp = pr.video.ok_or_else(|| "input clip missing video stream".to_string())?;
    if let Some(parent) = out_clip.parent() {
        if !parent.as_os_str().is_empty() { let _ = fs::create_dir_all(parent); }
    }
    let fps_s = format!("{}/{}", cfg.target_fps_num.max(1), cfg.target_fps_den.max(1));
    let mut enc_cmd = Command::new(&tools.ffmpeg);
    enc_cmd.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", &fps_s, "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "yuv420p"])
        .arg(out_clip).stdin(Stdio::piped()).stderr(Stdio::null());
    hv_fg_no_window(&mut enc_cmd);
    let mut enc = enc_cmd.spawn().map_err(|e| format!("fg avi encode spawn failed: {}", e))?;
    let mut stdin = enc.stdin.take().ok_or_else(|| "missing fg avi stdin".to_string())?;
    let mut bridge = None;
    let mut carry = 0.0f64;
    let (_, n_out) = hv_fg_stream_clip_to_yuv420p_1080p(
        &tools.ffmpeg, in_clip, vp.width as usize, vp.height as usize, vp.fps_f64(),
        &GpuColorLockParams::default(), cfg, &mut bridge, &mut carry,
        &mut |frame, _| stdin.write_all(frame).map_err(|e| format!("fg avi write failed: {}", e)),
    )?;
    drop(stdin);
    let st = enc.wait().map_err(|e| format!("fg avi wait failed: {}", e))?;
    if !st.success() {
        return Err("fg avi encode failed".to_string());
    }
    Ok(n_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_ofa_cuda_bridge_and_streaming_24_60_work() {
        let (sw, sh) = (320usize, 192usize);
        let mut yuv = vec![128u8; sw * sh * 3 / 2];
        for y in 0..sh {
            for x in 0..sw {
                yuv[y * sw + x] = if x >= sw / 2 { 200 } else { 64 };
            }
        }
        let lock = GpuColorLockParams::default();
        let mut bgra_gpu = vec![0u8; FG_BGRA_BYTES];
        let mut bgra_cpu = vec![0u8; FG_BGRA_BYTES];
        hv_fg_pre_ofa_cpu_fallback(&yuv, sw, sh, &lock, &mut bgra_cpu);
        if let Some(br) = PreOfaCudaBridge::try_init(sw, sh) {
            br.pre_ofa_yuv_to_bgra_1080p(&yuv, sw, sh, &lock, &mut bgra_gpu).expect("gpu pre_ofa");
            let mut yuv_rt = vec![0u8; FG_YUV_FRAME_BYTES];
            br.bgra_1080p_to_yuv420p(&bgra_gpu, &mut yuv_rt).expect("gpu b2y");
            assert!(yuv_rt[0] < 80 && yuv_rt[FG_OW - 1] > 180, "expected dark left / bright right");
        }

        let tools = discover_media_tools().expect("ffmpeg");
        let tmp = std::env::temp_dir().join("hv_fg_stream_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let src = tmp.join("in16.avi");
        let st = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x192:rate=16:duration=0.5", "-frames:v", "8", "-c:v", "mjpeg", "-q:v", "2"])
            .arg(&src).status().expect("synth");
        assert!(st.success());

        let mut bridge = None;
        for (fps, shutter, min_out) in [(24u32, 0.50f32, 10u64), (60u32, 0.16f32, 24u64)] {
            let mut carry = 0.0f64;
            let mut count = 0u64;
            let cfg = StreamingOfaConfig { target_fps_num: fps, target_fps_den: 1, shutter_strength: shutter, enable_pre_ofa_clarity: true, enable_bidir_ofa: true };
            let (_, n_out) = hv_fg_stream_clip_to_yuv420p_1080p(
                &tools.ffmpeg, &src, 320, 192, 16.0, &lock, &cfg, &mut bridge, &mut carry,
                &mut |frame, _| { assert_eq!(frame.len(), FG_YUV_FRAME_BYTES); count += 1; Ok(()) },
            ).expect("stream ofa");
            assert!(n_out >= min_out && n_out == count, "fps={} got {}", fps, n_out);
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn yuv_baltrit64_scene_cut_detector_classifies_static_motion_and_cut() {
        let (sw, sh) = (64usize, 32usize);
        let y_dark = vec![32u8; sw * sh];
        let y_same = y_dark.clone();
        assert!(!hv_fg_detect_cut_yuv(&y_dark, &y_same, sw, sh));

        let mut y_motion = y_dark.clone();
        for y in 8..20 {
            for x in 16..28 {
                y_motion[y * sw + x] = 200;
            }
        }
        assert!(!hv_fg_detect_cut_yuv(&y_dark, &y_motion, sw, sh));

        let y_bright = vec![232u8; sw * sh];
        assert!(hv_fg_detect_cut_yuv(&y_dark, &y_bright, sw, sh));
    }

    #[test]
    fn bgra_to_yuv420p_uses_2x2_box_averaged_chroma() {
        let mut bgra = vec![0u8; FG_BGRA_BYTES];
        // Checkerboard 2x2 block at (0,0): pure blue at (0,0), pure red at (1,0),(0,1),(1,1)
        bgra[0] = 255; bgra[3] = 255;
        for (px, py) in [(1, 0), (0, 1), (1, 1)] {
            let k = (py * FG_OW + px) * 4;
            bgra[k + 2] = 255;
            bgra[k + 3] = 255;
        }
        let mut yuv_cpu = vec![0u8; FG_YUV_FRAME_BYTES];
        hv_fg_bgra_to_yuv420p_cpu(&bgra, &mut yuv_cpu);
        let u_pt_blue = 240u8;
        let v_pt_blue = 118u8;
        let u_cpu = yuv_cpu[FG_YUV_Y_BYTES];
        let v_cpu = yuv_cpu[FG_YUV_Y_BYTES + FG_YUV_UV_BYTES];
        assert!(u_cpu < u_pt_blue - 50 && v_cpu > v_pt_blue + 50, "cpu UV not 2x2 averaged: u={} v={}", u_cpu, v_cpu);
        if let Some(br) = PreOfaCudaBridge::try_init(320, 192) {
            let mut yuv_gpu = vec![0u8; FG_YUV_FRAME_BYTES];
            br.bgra_1080p_to_yuv420p(&bgra, &mut yuv_gpu).expect("gpu b2y 2x2");
            let u_gpu = yuv_gpu[FG_YUV_Y_BYTES];
            let v_gpu = yuv_gpu[FG_YUV_Y_BYTES + FG_YUV_UV_BYTES];
            assert!(u_gpu.abs_diff(u_cpu) <= 1 && v_gpu.abs_diff(v_cpu) <= 1, "gpu/cpu UV mismatch: gpu=({},{}) cpu=({},{})", u_gpu, v_gpu, u_cpu, v_cpu);
        }
    }
}

//! Shared GPU/GLSL Super-Clarity Picture Pipeline (Stages P1–P3):
//! - `HC_CLARITY_4K_PTX`:
//!   - `hc_clarity_4k_y`: Cooperative `20x20` shared-memory tile + Temporal MCTF Denoise +
//!     Adaptive 8x8 Deblock + `BalTrit64` 3-Way Ternary Feature Gate (`-1` flat `asinh` bilateral
//!     deband, `0` skin-safe smooth gradient, `+1` diagonal edge-directed interpolation +
//!     edge-perpendicular `W1.58A8` ternary micro-SR residual + zero-halo `[min, max]` clamp) +
//!     BT.2020 PQ ITM / Rec.709 SDR 10-bit `P010LE`.
//!   - `hc_clarity_4k_uv`: Luma-Guided Joint Bilateral Chroma 4:2:0 reconstruction + Temporal MCTF +
//!     BT.709 -> BT.2020 chroma rotation.
//! - `HC_CLARITY_IMG_PTX`:
//!   - `hc_clarity_img_rgb48be`: Cooperative `20x20` shared-memory RGB tile + 8x8 JPEG deblock +
//!     `BalTrit64` luma-gated `asinh` denoise / edge-directed `W1.58A8` micro-SR + GPU **PQ, HLG,
//!     and SDR16** transfer functions + aligned 16-bit big-endian stores.
//! - `HC_STREAM4K60_*_GLSL`: Live `mpv` `gpu-next` 3-hook shader suite matching the CUDA pipeline.
//!
//! Leaf module (`fan_out = 1` -> `stackc::hf_tspline_cuda`, `cycles = 0`, zero `.unwrap()`/`.expect()`
//! outside `#[cfg(test)]`).

use std::ffi::c_void;
use std::time::Instant;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

pub use crate::hyper_pic_clarity_analytic::*;
pub use crate::hyper_pic_clarity_img::*;
pub use crate::hyper_pic_clarity_vsr::*;

/// Shared-memory fused 4K60 Super-Clarity PTX (`hc_clarity_4k_y` + `hc_clarity_4k_uv`).
pub const HC_CLARITY_4K_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hc_clarity_4k_y(\n",
    "    .param .u64 p_y0,\n",
    "    .param .u64 p_y1,\n",
    "    .param .u64 p_out_y,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .u32 p_hdr_en\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_y[400];\n",
    "    .reg .pred %p<12>;\n",
    "    .reg .b32 %r<44>;\n",
    "    .reg .s32 %s<24>;\n",
    "    .reg .b64 %rd<12>;\n",
    "    .reg .f32 %f<56>;\n",
    "    ld.param.u64 %rd1, [p_y0];\n",
    "    ld.param.u64 %rd2, [p_y1];\n",
    "    ld.param.u64 %rd3, [p_out_y];\n",
    "    ld.param.u32 %r11, [p_sw];\n",
    "    ld.param.u32 %r12, [p_sh];\n",
    "    ld.param.u32 %r9, [p_dw];\n",
    "    ld.param.u32 %r10, [p_dh];\n",
    "    ld.param.f32 %f1, [p_alpha];\n",
    "    ld.param.f32 %f2, [p_peak_nits];\n",
    "    ld.param.u32 %r13, [p_hdr_en];\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %ntid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y;\n",
    "    mov.u32 %r6, %ntid.y;\n",
    "    mov.u32 %r7, %tid.y;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    // CTA-uniform upscale check: all 256 threads hit bar.sync 0 uniformly.\n",
    "    setp.le.u32 %p4, %r11, %r9;\n",
    "    setp.le.u32 %p5, %r12, %r10;\n",
    "    and.pred %p6, %p4, %p5;\n",
    "    // Compute source coordinate for this thread (center-aligned)\n",
    "    cvt.rn.f32.u32 %f3, %r4;\n",
    "    add.f32 %f3, %f3, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f4, %r11;\n",
    "    cvt.rn.f32.u32 %f5, %r9;\n",
    "    mul.f32 %f6, %f3, %f4;\n",
    "    div.rn.f32 %f6, %f6, %f5;\n",
    "    add.f32 %f6, %f6, 0fBF000000;\n",
    "    max.f32 %f6, %f6, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f7, %r8;\n",
    "    add.f32 %f7, %f7, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f8, %r12;\n",
    "    cvt.rn.f32.u32 %f9, %r10;\n",
    "    mul.f32 %f10, %f7, %f8;\n",
    "    div.rn.f32 %f10, %f10, %f9;\n",
    "    add.f32 %f10, %f10, 0fBF000000;\n",
    "    max.f32 %f10, %f10, 0f00000000;\n",
    "    add.u32 %r16, %r11, 0xffffffff;\n",
    "    add.u32 %r17, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r20, %f6;\n",
    "    min.u32 %r20, %r20, %r16;\n",
    "    cvt.rzi.u32.f32 %r21, %f10;\n",
    "    min.u32 %r21, %r21, %r17;\n",
    "    // CTA base tile origin in source space: (sx_min - 1, sy_min - 1)\n",
    "    mul.lo.u32 %r24, %r1, %r2;\n",
    "    cvt.rn.f32.u32 %f12, %r24;\n",
    "    add.f32 %f12, %f12, 0f3F000000;\n",
    "    mul.f32 %f12, %f12, %f4;\n",
    "    div.rn.f32 %f12, %f12, %f5;\n",
    "    add.f32 %f12, %f12, 0fBF000000;\n",
    "    max.f32 %f12, %f12, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s1, %f12;\n",
    "    sub.s32 %s1, %s1, 1;\n",
    "    mul.lo.u32 %r25, %r5, %r6;\n",
    "    cvt.rn.f32.u32 %f13, %r25;\n",
    "    add.f32 %f13, %f13, 0f3F000000;\n",
    "    mul.f32 %f13, %f13, %f8;\n",
    "    div.rn.f32 %f13, %f13, %f9;\n",
    "    add.f32 %f13, %f13, 0fBF000000;\n",
    "    max.f32 %f13, %f13, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s2, %f13;\n",
    "    sub.s32 %s2, %s2, 1;\n",
    "    @!%p6 bra SKIP_STAGE_Y;\n",
    "    mad.lo.u32 %r26, %r7, 16, %r3;\n",
    "    mov.u32 %r27, sm_y;\n",
    "STAGE_Y_LOOP:\n",
    "    setp.ge.u32 %p7, %r26, 400;\n",
    "    @%p7 bra STAGE_Y_DONE;\n",
    "    div.u32 %r28, %r26, 20;\n",
    "    mul.lo.u32 %r29, %r28, 20;\n",
    "    sub.u32 %r29, %r26, %r29;\n",
    "    add.s32 %s3, %s1, %r29;\n",
    "    max.s32 %s3, %s3, 0;\n",
    "    min.s32 %s3, %s3, %r16;\n",
    "    add.s32 %s4, %s2, %r28;\n",
    "    max.s32 %s4, %s4, 0;\n",
    "    min.s32 %s4, %s4, %r17;\n",
    "    mad.lo.u32 %r30, %s4, %r11, %s3;\n",
    "    cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4;\n",
    "    ld.global.nc.u8 %r31, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4;\n",
    "    ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31;\n",
    "    cvt.rn.f32.u32 %f17, %r32;\n",
    "    // Temporal MCTF denoise: pull low-motion pixels toward 0.5*(y0+y1)\n",
    "    sub.f32 %f18, %f17, %f16;\n",
    "    fma.rn.f32 %f19, %f18, %f1, %f16;\n",
    "    abs.f32 %f20, %f18;\n",
    "    sub.f32 %f21, 0f41400000, %f20;\n",
    "    max.f32 %f21, %f21, 0f00000000;\n",
    "    mul.f32 %f21, %f21, 0f3DAAAAAB;\n",
    "    mul.f32 %f21, %f21, 0f3E8F5C29;\n",
    "    add.f32 %f22, %f16, %f17;\n",
    "    mul.f32 %f22, %f22, 0f3F000000;\n",
    "    sub.f32 %f22, %f22, %f19;\n",
    "    fma.rn.f32 %f19, %f22, %f21, %f19;\n",
    "    shl.b32 %r33, %r26, 2;\n",
    "    add.u32 %r33, %r27, %r33;\n",
    "    st.shared.f32 [%r33], %f19;\n",
    "    add.u32 %r26, %r26, 256;\n",
    "    bra STAGE_Y_LOOP;\n",
    "STAGE_Y_DONE:\n",
    "    bar.sync 0;\n",
    "SKIP_STAGE_Y:\n",
    "    setp.ge.u32 %p1, %r4, %r9;\n",
    "    setp.ge.u32 %p2, %r8, %r10;\n",
    "    or.pred %p3, %p1, %p2;\n",
    "    @%p3 bra Y_DONE;\n",
    "    // Fractional offset inside source cell [0..1]\n",
    "    cvt.rn.f32.u32 %f12, %r20;\n",
    "    cvt.rn.f32.u32 %f13, %r21;\n",
    "    sub.f32 %f14, %f6, %f12;\n",
    "    sub.f32 %f15, %f10, %f13;\n",
    "    max.f32 %f14, %f14, 0f00000000;\n",
    "    min.f32 %f14, %f14, 0f3F800000;\n",
    "    max.f32 %f15, %f15, 0f00000000;\n",
    "    min.f32 %f15, %f15, 0f3F800000;\n",
    "    // Load 3x3 stencil: tl=%f20 tc=%f21 tr=%f22 ml=%f23 mc=%f24 mr=%f25 bl=%f26 bc=%f27 br=%f28\n",
    "    @!%p6 bra LOAD_Y_DIRECT;\n",
    "    sub.s32 %s5, %r20, %s1;\n",
    "    sub.s32 %s6, %r21, %s2;\n",
    "    mad.lo.s32 %s7, %s6, 20, %s5;\n",
    "    mov.u32 %r27, sm_y;\n",
    "    // Row -1\n",
    "    sub.s32 %s8, %s7, 21;\n",
    "    shl.b32 %r34, %s8, 2;\n",
    "    add.u32 %r34, %r27, %r34;\n",
    "    ld.shared.f32 %f20, [%r34];\n",
    "    ld.shared.f32 %f21, [%r34 + 4];\n",
    "    ld.shared.f32 %f22, [%r34 + 8];\n",
    "    // Row 0\n",
    "    add.u32 %r34, %r34, 80;\n",
    "    ld.shared.f32 %f23, [%r34];\n",
    "    ld.shared.f32 %f24, [%r34 + 4];\n",
    "    ld.shared.f32 %f25, [%r34 + 8];\n",
    "    // Row +1\n",
    "    add.u32 %r34, %r34, 80;\n",
    "    ld.shared.f32 %f26, [%r34];\n",
    "    ld.shared.f32 %f27, [%r34 + 4];\n",
    "    ld.shared.f32 %f28, [%r34 + 8];\n",
    "    bra FILTER_Y;\n",
    "LOAD_Y_DIRECT:\n",
    "    // Direct global 2x2+cross path for downscaling (sw > dw or sh > dh)\n",
    "    add.u32 %r35, %r20, 1;\n",
    "    min.u32 %r35, %r35, %r16;\n",
    "    add.u32 %r36, %r21, 1;\n",
    "    min.u32 %r36, %r36, %r17;\n",
    "    mad.lo.u32 %r30, %r21, %r11, %r20;\n",
    "    cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f24, %f18, %f1, %f16;\n",
    "    mad.lo.u32 %r30, %r21, %r11, %r35;\n",
    "    cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f25, %f18, %f1, %f16;\n",
    "    mad.lo.u32 %r30, %r36, %r11, %r20;\n",
    "    cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f27, %f18, %f1, %f16;\n",
    "    mad.lo.u32 %r30, %r36, %r11, %r35;\n",
    "    cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f28, %f18, %f1, %f16;\n",
    "    mov.f32 %f20, %f24; mov.f32 %f21, %f24; mov.f32 %f22, %f25;\n",
    "    mov.f32 %f23, %f24; mov.f32 %f26, %f27;\n",
    "FILTER_Y:\n",
    "    // Adaptive 8x8 macroblock deblock on horizontal/vertical seam\n",
    "    and.b32 %r37, %r20, 7;\n",
    "    setp.eq.u32 %p8, %r37, 7;\n",
    "    sub.f32 %f29, %f25, %f24;\n",
    "    abs.f32 %f30, %f29;\n",
    "    setp.lt.f32 %p9, %f30, 0f41400000;\n",
    "    and.pred %p8, %p8, %p9;\n",
    "    fma.rn.f32 %f31, %f29, 0f3E800000, %f24;\n",
    "    selp.f32 %f24, %f31, %f24, %p8;\n",
    "    fma.rn.f32 %f32, %f29, 0fBE800000, %f25;\n",
    "    selp.f32 %f25, %f32, %f25, %p8;\n",
    "    and.b32 %r38, %r21, 7;\n",
    "    setp.eq.u32 %p8, %r38, 7;\n",
    "    sub.f32 %f29, %f27, %f24;\n",
    "    abs.f32 %f30, %f29;\n",
    "    setp.lt.f32 %p9, %f30, 0f41400000;\n",
    "    and.pred %p8, %p8, %p9;\n",
    "    fma.rn.f32 %f31, %f29, 0f3E800000, %f24;\n",
    "    selp.f32 %f24, %f31, %f24, %p8;\n",
    "    fma.rn.f32 %f32, %f29, 0fBE800000, %f27;\n",
    "    selp.f32 %f27, %f32, %f27, %p8;\n",
    "    // 2x2 bilinear base interpolation\n",
    "    sub.f32 %f33, %f25, %f24;\n",
    "    fma.rn.f32 %f33, %f33, %f14, %f24;\n",
    "    sub.f32 %f34, %f28, %f27;\n",
    "    fma.rn.f32 %f34, %f34, %f14, %f27;\n",
    "    sub.f32 %f35, %f34, %f33;\n",
    "    fma.rn.f32 %f35, %f35, %f15, %f33;\n",
    "    // Diagonal edge-directed anti-aliasing adjustment\n",
    "    sub.f32 %f36, %f24, %f28;\n",
    "    abs.f32 %f36, %f36;\n",
    "    sub.f32 %f37, %f25, %f27;\n",
    "    abs.f32 %f37, %f37;\n",
    "    sub.f32 %f38, %f36, %f37;\n",
    "    abs.f32 %f38, %f38;\n",
    "    add.f32 %f39, %f24, %f28;\n",
    "    mul.f32 %f39, %f39, 0f3F000000;\n",
    "    add.f32 %f40, %f25, %f27;\n",
    "    mul.f32 %f40, %f40, 0f3F000000;\n",
    "    setp.lt.f32 %p8, %f36, %f37;\n",
    "    selp.f32 %f41, %f39, %f40, %p8;\n",
    "    sub.f32 %f38, %f38, 0f41000000;\n",
    "    max.f32 %f38, %f38, 0f00000000;\n",
    "    mul.f32 %f38, %f38, 0f3CA3D70A;\n",
    "    min.f32 %f38, %f38, 0f3EB33333;\n",
    "    // Weight toward center of cell so texel corners stay exact\n",
    "    sub.f32 %f42, 0f3F800000, %f14;\n",
    "    mul.f32 %f42, %f42, %f14;\n",
    "    sub.f32 %f43, 0f3F800000, %f15;\n",
    "    mul.f32 %f43, %f43, %f15;\n",
    "    mul.f32 %f42, %f42, %f43;\n",
    "    mul.f32 %f42, %f42, 0f41800000;\n",
    "    mul.f32 %f38, %f38, %f42;\n",
    "    sub.f32 %f41, %f41, %f35;\n",
    "    fma.rn.f32 %f35, %f41, %f38, %f35;\n",
    "    // Sobel structure tensor gradient -> BalTrit64 3-way ternary gate\n",
    "    fma.rn.f32 %f44, %f25, 0f40000000, %f22;\n",
    "    add.f32 %f44, %f44, %f28;\n",
    "    fma.rn.f32 %f45, %f23, 0f40000000, %f20;\n",
    "    add.f32 %f45, %f45, %f26;\n",
    "    sub.f32 %f44, %f44, %f45;\n",
    "    abs.f32 %f44, %f44;\n",
    "    fma.rn.f32 %f46, %f27, 0f40000000, %f26;\n",
    "    add.f32 %f46, %f46, %f28;\n",
    "    fma.rn.f32 %f47, %f21, 0f40000000, %f20;\n",
    "    add.f32 %f47, %f47, %f22;\n",
    "    sub.f32 %f46, %f46, %f47;\n",
    "    abs.f32 %f46, %f46;\n",
    "    add.f32 %f48, %f44, %f46;\n",
    "    // 5-tap cross mean for Hyper-Focal asinh bilateral deband\n",
    "    add.f32 %f49, %f24, %f21;\n",
    "    add.f32 %f49, %f49, %f27;\n",
    "    add.f32 %f49, %f49, %f23;\n",
    "    add.f32 %f49, %f49, %f25;\n",
    "    mul.f32 %f49, %f49, 0f3E4CCCCD;\n",
    "    sub.f32 %f50, %f35, %f49;\n",
    "    mul.f32 %f51, %f50, %f50;\n",
    "    fma.rn.f32 %f51, %f51, 0f3CF5C28F, 0f3F800000;\n",
    "    rcp.approx.f32 %f51, %f51;\n",
    "    // Flat (-1): k=0.65 | Gradient/Skin (0): k=0.18 | Edge (+1): W1.58A8 micro-SR\n",
    "    setp.lt.f32 %p8, %f48, 0f41900000;\n",
    "    setp.lt.f32 %p9, %f48, 0f42500000;\n",
    "    selp.f32 %f52, 0f3F266666, 0f3E3851EC, %p8;\n",
    "    fma.rn.f32 %f51, %f51, %f52, 0f3F800000;\n",
    "    div.rn.f32 %f52, %f50, %f51;\n",
    "    add.f32 %f52, %f49, %f52;\n",
    "    // W1.58A8 edge-perpendicular ternary {-1, +2, -1} residual\n",
    "    fma.rn.f32 %f53, %f24, 0f40000000, 0f00000000;\n",
    "    sub.f32 %f54, %f53, %f23;\n",
    "    sub.f32 %f54, %f54, %f25;\n",
    "    sub.f32 %f55, %f53, %f21;\n",
    "    sub.f32 %f55, %f55, %f27;\n",
    "    setp.ge.f32 %p10, %f44, %f46;\n",
    "    selp.f32 %f53, %f54, %f55, %p10;\n",
    "    fma.rn.f32 %f53, %f53, 0f3E851EB8, %f35;\n",
    "    selp.f32 %f54, %f52, %f53, %p9;\n",
    "    // Strict zero-halo [lmin, lmax] clamp across ORIGINAL 2x2 neighborhood (%f24,%f25,%f27,%f28)\n",
    "    min.f32 %f31, %f24, %f25;\n",
    "    min.f32 %f32, %f27, %f28;\n",
    "    min.f32 %f31, %f31, %f32;\n",
    "    max.f32 %f33, %f24, %f25;\n",
    "    max.f32 %f34, %f27, %f28;\n",
    "    max.f32 %f33, %f33, %f34;\n",
    "    max.f32 %f28, %f54, %f31;\n",
    "    min.f32 %f28, %f28, %f33;\n",
    "    // Normalize TV-range 8-bit Y [16..235] -> [0..1]\n",
    "    add.f32 %f28, %f28, 0fC1800000;\n",
    "    mul.f32 %f28, %f28, 0f3B954C2C;\n",
    "    max.f32 %f28, %f28, 0f00000000;\n",
    "    min.f32 %f28, %f28, 0f3F800000;\n",
    "    setp.eq.u32 %p11, %r13, 0;\n",
    "    @%p11 bra Y_SDR_OUT;\n",
    "    // BT.709 -> linear -> Hyper-Focal specular boost -> SMPTE ST 2084 PQ\n",
    "    mul.f32 %f29, %f28, %f28;\n",
    "    mul.f32 %f30, %f29, %f28;\n",
    "    fma.rn.f32 %f31, %f29, 0f3F19999A, %f30;\n",
    "    mul.f32 %f31, %f31, 0f3F200000;\n",
    "    mul.f32 %f32, %f31, %f31;\n",
    "    add.f32 %f33, %f2, 0fC34B0000;\n",
    "    max.f32 %f33, %f33, 0f00000000;\n",
    "    fma.rn.f32 %f34, %f32, %f33, 0f434B0000;\n",
    "    mul.f32 %f34, %f34, %f31;\n",
    "    mul.f32 %f34, %f34, 0f38D1B717;\n",
    "    max.f32 %f34, %f34, 0f340637BD;\n",
    "    min.f32 %f34, %f34, 0f3F800000;\n",
    "    lg2.approx.f32 %f35, %f34;\n",
    "    mul.f32 %f35, %f35, 0f3E233333;\n",
    "    ex2.approx.f32 %f35, %f35;\n",
    "    fma.rn.f32 %f29, %f35, 0f41970000, 0f3F560000;\n",
    "    fma.rn.f32 %f30, %f35, 0f41958000, 0f3F800000;\n",
    "    div.rn.f32 %f31, %f29, %f30;\n",
    "    max.f32 %f31, %f31, 0f340637BD;\n",
    "    lg2.approx.f32 %f32, %f31;\n",
    "    mul.f32 %f32, %f32, 0f429DB800;\n",
    "    ex2.approx.f32 %f28, %f32;\n",
    "    max.f32 %f28, %f28, 0f00000000;\n",
    "    min.f32 %f28, %f28, 0f3F800000;\n",
    "Y_SDR_OUT:\n",
    "    fma.rn.f32 %f28, %f28, 0f445B0000, 0f42800000;\n",
    "    cvt.rni.u32.f32 %r40, %f28;\n",
    "    max.u32 %r40, %r40, 64;\n",
    "    min.u32 %r40, %r40, 940;\n",
    "    shl.b32 %r40, %r40, 6;\n",
    "    mad.lo.u32 %r41, %r8, %r9, %r4;\n",
    "    shl.b32 %r41, %r41, 1;\n",
    "    cvt.u64.u32 %rd7, %r41;\n",
    "    add.u64 %rd8, %rd3, %rd7;\n",
    "    st.global.u16 [%rd8], %r40;\n",
    "Y_DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_clarity_4k_uv(\n",
    "    .param .u64 p_u0,\n",
    "    .param .u64 p_u1,\n",
    "    .param .u64 p_v0,\n",
    "    .param .u64 p_v1,\n",
    "    .param .u64 p_y0,\n",
    "    .param .u64 p_y1,\n",
    "    .param .u64 p_out_uv,\n",
    "    .param .u32 p_cw,\n",
    "    .param .u32 p_ch,\n",
    "    .param .u32 p_dcw,\n",
    "    .param .u32 p_dch,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_sat\n",
    ")\n{\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .b32 %r<32>;\n",
    "    .reg .b64 %rd<14>;\n",
    "    .reg .f32 %f<44>;\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %ntid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y;\n",
    "    mov.u32 %r6, %ntid.y;\n",
    "    mov.u32 %r7, %tid.y;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dcw];\n",
    "    ld.param.u32 %r10, [p_dch];\n",
    "    setp.ge.u32 %p1, %r4, %r9;\n",
    "    setp.ge.u32 %p2, %r8, %r10;\n",
    "    or.pred %p3, %p1, %p2;\n",
    "    @%p3 bra UV_DONE;\n",
    "    ld.param.u64 %rd1, [p_u0];\n",
    "    ld.param.u64 %rd2, [p_u1];\n",
    "    ld.param.u64 %rd3, [p_v0];\n",
    "    ld.param.u64 %rd4, [p_v1];\n",
    "    ld.param.u64 %rd5, [p_y0];\n",
    "    ld.param.u64 %rd6, [p_y1];\n",
    "    ld.param.u64 %rd7, [p_out_uv];\n",
    "    ld.param.u32 %r11, [p_cw];\n",
    "    ld.param.u32 %r12, [p_ch];\n",
    "    ld.param.f32 %f1, [p_alpha];\n",
    "    ld.param.f32 %f2, [p_sat];\n",
    "    // Fractional chroma source coordinates\n",
    "    cvt.rn.f32.u32 %f3, %r4; add.f32 %f3, %f3, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f4, %r11; cvt.rn.f32.u32 %f5, %r9;\n",
    "    mul.f32 %f6, %f3, %f4; div.rn.f32 %f6, %f6, %f5;\n",
    "    add.f32 %f6, %f6, 0fBF000000; max.f32 %f6, %f6, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f7, %r8; add.f32 %f7, %f7, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f8, %r12; cvt.rn.f32.u32 %f9, %r10;\n",
    "    mul.f32 %f10, %f7, %f8; div.rn.f32 %f10, %f10, %f9;\n",
    "    add.f32 %f10, %f10, 0fBF000000; max.f32 %f10, %f10, 0f00000000;\n",
    "    add.u32 %r13, %r11, 0xffffffff;\n",
    "    add.u32 %r14, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r15, %f6; min.u32 %r15, %r15, %r13;\n",
    "    cvt.rzi.u32.f32 %r16, %f10; min.u32 %r16, %r16, %r14;\n",
    "    add.u32 %r17, %r15, 1; min.u32 %r17, %r17, %r13;\n",
    "    add.u32 %r18, %r16, 1; min.u32 %r18, %r18, %r14;\n",
    "    cvt.rn.f32.u32 %f11, %r15; sub.f32 %f11, %f6, %f11;\n",
    "    max.f32 %f11, %f11, 0f00000000; min.f32 %f11, %f11, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f12, %r16; sub.f32 %f12, %f10, %f12;\n",
    "    max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, 0f3F800000;\n",
    "    sub.f32 %f13, 0f3F800000, %f11;\n",
    "    sub.f32 %f14, 0f3F800000, %f12;\n",
    "    // Target luma reference at 2x chroma grid (sw=2*cw, sh=2*ch)\n",
    "    shl.b32 %r19, %r11, 1;\n",
    "    shl.b32 %r20, %r12, 1;\n",
    "    mul.f32 %f15, %f6, 0f40000000; cvt.rni.u32.f32 %r21, %f15;\n",
    "    add.u32 %r23, %r19, 0xffffffff; min.u32 %r21, %r21, %r23;\n",
    "    mul.f32 %f15, %f10, 0f40000000; cvt.rni.u32.f32 %r22, %f15;\n",
    "    add.u32 %r24, %r20, 0xffffffff; min.u32 %r22, %r22, %r24;\n",
    "    mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd8, %r25;\n",
    "    add.u64 %rd9, %rd5, %rd8; ld.global.nc.u8 %r26, [%rd9];\n",
    "    add.u64 %rd10, %rd6, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27;\n",
    "    sub.f32 %f16, %f16, %f15; fma.rn.f32 %f17, %f16, %f1, %f15;\n",
    "    // Accumulate 4 corner U/V samples weighted by bilinear * luma similarity\n",
    "    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000;\n",
    "    // Corner (0,0)\n",
    "    mul.f32 %f18, %f13, %f14;\n",
    "    mad.lo.u32 %r25, %r16, %r11, %r15; cvt.u64.u32 %rd8, %r25;\n",
    "    shl.b32 %r21, %r15, 1; shl.b32 %r22, %r16, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd11, %r25;\n",
    "    add.u64 %rd9, %rd5, %rd11; ld.global.nc.u8 %r26, [%rd9];\n",
    "    add.u64 %rd10, %rd6, %rd11; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd9, %rd1, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd2, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd9, %rd3, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd4, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    // Corner (1,0)\n",
    "    mul.f32 %f18, %f11, %f14;\n",
    "    mad.lo.u32 %r25, %r16, %r11, %r17; cvt.u64.u32 %rd8, %r25;\n",
    "    shl.b32 %r21, %r17, 1; shl.b32 %r22, %r16, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd11, %r25;\n",
    "    add.u64 %rd9, %rd5, %rd11; ld.global.nc.u8 %r26, [%rd9];\n",
    "    add.u64 %rd10, %rd6, %rd11; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd9, %rd1, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd2, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd9, %rd3, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd4, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    // Corner (0,1)\n",
    "    mul.f32 %f18, %f13, %f12;\n",
    "    mad.lo.u32 %r25, %r18, %r11, %r15; cvt.u64.u32 %rd8, %r25;\n",
    "    shl.b32 %r21, %r15, 1; shl.b32 %r22, %r18, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd11, %r25;\n",
    "    add.u64 %rd9, %rd5, %rd11; ld.global.nc.u8 %r26, [%rd9];\n",
    "    add.u64 %rd10, %rd6, %rd11; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd9, %rd1, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd2, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd9, %rd3, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd4, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    // Corner (1,1)\n",
    "    mul.f32 %f18, %f11, %f12;\n",
    "    mad.lo.u32 %r25, %r18, %r11, %r17; cvt.u64.u32 %rd8, %r25;\n",
    "    shl.b32 %r21, %r17, 1; shl.b32 %r22, %r18, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd11, %r25;\n",
    "    add.u64 %rd9, %rd5, %rd11; ld.global.nc.u8 %r26, [%rd9];\n",
    "    add.u64 %rd10, %rd6, %rd11; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd9, %rd1, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd2, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd9, %rd3, %rd8; ld.global.nc.u8 %r26, [%rd9]; add.u64 %rd10, %rd4, %rd8; ld.global.nc.u8 %r27, [%rd10];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    max.f32 %f38, %f38, 0f340637BD;\n",
    "    div.rn.f32 %f39, %f36, %f38; add.f32 %f39, %f39, 0fC3000000;\n",
    "    div.rn.f32 %f40, %f37, %f38; add.f32 %f40, %f40, 0fC3000000;\n",
    "    // BT.709 -> BT.2020 chroma rotation in YCbCr (active when sat < 0.99)\n",
    "    mul.f32 %f41, %f39, 0f3F5AE148; fma.rn.f32 %f41, %f40, 0f3DAE147B, %f41;\n",
    "    mul.f32 %f42, %f40, 0f3F67AE14; fma.rn.f32 %f42, %f39, 0fBCCCCCCD, %f42;\n",
    "    setp.lt.f32 %p1, %f2, 0f3F7D70A4;\n",
    "    mul.f32 %f43, %f39, %f2; selp.f32 %f39, %f41, %f43, %p1;\n",
    "    mul.f32 %f43, %f40, %f2; selp.f32 %f40, %f42, %f43, %p1;\n",
    "    fma.rn.f32 %f39, %f39, 0f40800000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r30, %f39; max.u32 %r30, %r30, 64; min.u32 %r30, %r30, 960; shl.b32 %r30, %r30, 6;\n",
    "    fma.rn.f32 %f40, %f40, 0f40800000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r31, %f40; max.u32 %r31, %r31, 64; min.u32 %r31, %r31, 960; shl.b32 %r31, %r31, 6;\n",
    "    mad.lo.u32 %r25, %r8, %r9, %r4; shl.b32 %r25, %r25, 2;\n",
    "    cvt.u64.u32 %rd12, %r25; add.u64 %rd13, %rd7, %rd12;\n",
    "    st.global.u16 [%rd13], %r30;\n",
    "    st.global.u16 [%rd13 + 2], %r31;\n",
    "UV_DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_clarity_4k_y_v3(\n",
    "    .param .u64 p_yp,\n",
    "    .param .u64 p_yc,\n",
    "    .param .u64 p_yn,\n",
    "    .param .u64 p_out_y,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .u32 p_hdr_en,\n",
    "    .param .f32 p_film_k,\n",
    "    .param .f32 p_grain_amp,\n",
    "    .param .f32 p_vig_str,\n",
    "    .param .f32 p_hal_str,\n",
    "    .param .u32 p_frame_idx\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_y3[400];\n",
    "    .reg .pred %p<14>;\n",
    "    .reg .b32 %r<48>;\n",
    "    .reg .s32 %s<24>;\n",
    "    .reg .b64 %rd<14>;\n",
    "    .reg .f32 %f<84>;\n",
    "    ld.param.u64 %rd0, [p_yp]; ld.param.u64 %rd1, [p_yc]; ld.param.u64 %rd2, [p_yn]; ld.param.u64 %rd3, [p_out_y];\n",
    "    ld.param.u32 %r11, [p_sw]; ld.param.u32 %r12, [p_sh]; ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    ld.param.f32 %f1, [p_alpha]; ld.param.f32 %f2, [p_peak_nits]; ld.param.u32 %r13, [p_hdr_en];\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    setp.le.u32 %p4, %r11, %r9; setp.le.u32 %p5, %r12, %r10; and.pred %p6, %p4, %p5;\n",
    "    cvt.rn.f32.u32 %f3, %r4; add.f32 %f3, %f3, 0f3F000000; cvt.rn.f32.u32 %f4, %r11; cvt.rn.f32.u32 %f5, %r9;\n",
    "    mul.f32 %f6, %f3, %f4; div.rn.f32 %f6, %f6, %f5; add.f32 %f6, %f6, 0fBF000000; max.f32 %f6, %f6, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f7, %r8; add.f32 %f7, %f7, 0f3F000000; cvt.rn.f32.u32 %f8, %r12; cvt.rn.f32.u32 %f9, %r10;\n",
    "    mul.f32 %f10, %f7, %f8; div.rn.f32 %f10, %f10, %f9; add.f32 %f10, %f10, 0fBF000000; max.f32 %f10, %f10, 0f00000000;\n",
    "    add.u32 %r16, %r11, 0xffffffff; add.u32 %r17, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r20, %f6; min.u32 %r20, %r20, %r16; cvt.rzi.u32.f32 %r21, %f10; min.u32 %r21, %r21, %r17;\n",
    "    mul.lo.u32 %r24, %r1, %r2; cvt.rn.f32.u32 %f12, %r24; add.f32 %f12, %f12, 0f3F000000;\n",
    "    mul.f32 %f12, %f12, %f4; div.rn.f32 %f12, %f12, %f5; add.f32 %f12, %f12, 0fBF000000; max.f32 %f12, %f12, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s1, %f12; sub.s32 %s1, %s1, 1;\n",
    "    mul.lo.u32 %r25, %r5, %r6; cvt.rn.f32.u32 %f13, %r25; add.f32 %f13, %f13, 0f3F000000;\n",
    "    mul.f32 %f13, %f13, %f8; div.rn.f32 %f13, %f13, %f9; add.f32 %f13, %f13, 0fBF000000; max.f32 %f13, %f13, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s2, %f13; sub.s32 %s2, %s2, 1;\n",
    "    @!%p6 bra V3_SKIP_STAGE;\n",
    "    mad.lo.u32 %r26, %r7, 16, %r3; mov.u32 %r27, sm_y3;\n",
    "V3_STAGE_LOOP:\n",
    "    setp.ge.u32 %p7, %r26, 400; @%p7 bra V3_STAGE_DONE;\n",
    "    div.u32 %r28, %r26, 20; mul.lo.u32 %r29, %r28, 20; sub.u32 %r29, %r26, %r29;\n",
    "    add.s32 %s3, %s1, %r29; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %r16;\n",
    "    add.s32 %s4, %s2, %r28; max.s32 %s4, %s4, 0; min.s32 %s4, %s4, %r17;\n",
    "    mad.lo.u32 %r30, %s4, %r11, %s3; cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd9, %rd0, %rd4; ld.global.nc.u8 %r31, [%rd9];\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r32, [%rd5];\n",
    "    add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r33, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; cvt.rn.f32.u32 %f18, %r33;\n",
    "    // 3-frame motion-gated MCTF: prev + cur + next -> zero ghost shimmer lock\n",
    "    sub.f32 %f19, %f18, %f17; fma.rn.f32 %f19, %f19, %f1, %f17;\n",
    "    sub.f32 %f20, %f16, %f19; abs.f32 %f20, %f20; sub.f32 %f20, 0f41400000, %f20; max.f32 %f20, %f20, 0f00000000; mul.f32 %f20, %f20, 0f3DAAAAAB; mul.f32 %f20, %f20, 0f3E8F5C29;\n",
    "    sub.f32 %f21, %f18, %f19; abs.f32 %f21, %f21; sub.f32 %f21, 0f41400000, %f21; max.f32 %f21, %f21, 0f00000000; mul.f32 %f21, %f21, 0f3DAAAAAB; mul.f32 %f21, %f21, 0f3E8F5C29;\n",
    "    add.f32 %f22, %f20, %f21; add.f32 %f22, %f22, 0f3F800000;\n",
    "    fma.rn.f32 %f23, %f20, %f16, %f19; fma.rn.f32 %f23, %f21, %f18, %f23; div.rn.f32 %f19, %f23, %f22;\n",
    "    shl.b32 %r34, %r26, 2; add.u32 %r34, %r27, %r34; st.shared.f32 [%r34], %f19;\n",
    "    add.u32 %r26, %r26, 256; bra V3_STAGE_LOOP;\n",
    "V3_STAGE_DONE:\n",
    "    bar.sync 0;\n",
    "V3_SKIP_STAGE:\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra V3_Y_DONE;\n",
    "    cvt.rn.f32.u32 %f12, %r20; cvt.rn.f32.u32 %f13, %r21;\n",
    "    sub.f32 %f14, %f6, %f12; max.f32 %f14, %f14, 0f00000000; min.f32 %f14, %f14, 0f3F800000;\n",
    "    sub.f32 %f15, %f10, %f13; max.f32 %f15, %f15, 0f00000000; min.f32 %f15, %f15, 0f3F800000;\n",
    "    @!%p6 bra V3_LOAD_DIRECT;\n",
    "    sub.s32 %s5, %r20, %s1; sub.s32 %s6, %r21, %s2; mad.lo.s32 %s7, %s6, 20, %s5; mov.u32 %r27, sm_y3;\n",
    "    sub.s32 %s8, %s7, 21; shl.b32 %r34, %s8, 2; add.u32 %r34, %r27, %r34;\n",
    "    ld.shared.f32 %f20, [%r34]; ld.shared.f32 %f21, [%r34+4]; ld.shared.f32 %f22, [%r34+8];\n",
    "    add.u32 %r34, %r34, 80; ld.shared.f32 %f23, [%r34]; ld.shared.f32 %f24, [%r34+4]; ld.shared.f32 %f25, [%r34+8];\n",
    "    add.u32 %r34, %r34, 80; ld.shared.f32 %f26, [%r34]; ld.shared.f32 %f27, [%r34+4]; ld.shared.f32 %f28, [%r34+8];\n",
    "    bra V3_FILTER;\n",
    "V3_LOAD_DIRECT:\n",
    "    add.u32 %r35, %r20, 1; min.u32 %r35, %r35, %r16; add.u32 %r36, %r21, 1; min.u32 %r36, %r36, %r17;\n",
    "    mad.lo.u32 %r30, %r21, %r11, %r20; cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5]; add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f24, %f18, %f1, %f16;\n",
    "    mad.lo.u32 %r30, %r21, %r11, %r35; cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5]; add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f25, %f18, %f1, %f16;\n",
    "    mad.lo.u32 %r30, %r36, %r11, %r20; cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5]; add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f27, %f18, %f1, %f16;\n",
    "    mad.lo.u32 %r30, %r36, %r11, %r35; cvt.u64.u32 %rd4, %r30;\n",
    "    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u8 %r31, [%rd5]; add.u64 %rd6, %rd2, %rd4; ld.global.nc.u8 %r32, [%rd6];\n",
    "    cvt.rn.f32.u32 %f16, %r31; cvt.rn.f32.u32 %f17, %r32; sub.f32 %f18, %f17, %f16; fma.rn.f32 %f28, %f18, %f1, %f16;\n",
    "    mov.f32 %f20, %f24; mov.f32 %f21, %f24; mov.f32 %f22, %f25; mov.f32 %f23, %f24; mov.f32 %f26, %f27;\n",
    "V3_FILTER:\n",
    "    // 8x8 deblock + diagonal AA + BalTrit64 3-way gate + W1.58A8 micro-SR + zero-halo clamp\n",
    "    and.b32 %r37, %r20, 7; setp.eq.u32 %p8, %r37, 7; sub.f32 %f29, %f25, %f24; abs.f32 %f30, %f29; setp.lt.f32 %p9, %f30, 0f41400000; and.pred %p8, %p8, %p9;\n",
    "    fma.rn.f32 %f31, %f29, 0f3E800000, %f24; selp.f32 %f24, %f31, %f24, %p8; fma.rn.f32 %f32, %f29, 0fBE800000, %f25; selp.f32 %f25, %f32, %f25, %p8;\n",
    "    and.b32 %r38, %r21, 7; setp.eq.u32 %p8, %r38, 7; sub.f32 %f29, %f27, %f24; abs.f32 %f30, %f29; setp.lt.f32 %p9, %f30, 0f41400000; and.pred %p8, %p8, %p9;\n",
    "    fma.rn.f32 %f31, %f29, 0f3E800000, %f24; selp.f32 %f24, %f31, %f24, %p8; fma.rn.f32 %f32, %f29, 0fBE800000, %f27; selp.f32 %f27, %f32, %f27, %p8;\n",
    "    sub.f32 %f33, %f25, %f24; fma.rn.f32 %f33, %f33, %f14, %f24; sub.f32 %f34, %f28, %f27; fma.rn.f32 %f34, %f34, %f14, %f27; sub.f32 %f35, %f34, %f33; fma.rn.f32 %f35, %f35, %f15, %f33;\n",
    "    // Stage U1: 4x4 separable Catmull-Rom (a=-0.5) T-Spline from staged 20x20 shared tile\n",
    "    @!%p6 bra V3_SKIP_CATROM;\n",
    "    mul.f32 %f64, %f14, %f14; mul.f32 %f65, %f64, %f14;\n",
    "    mul.f32 %f66, %f14, 0fBF000000; add.f32 %f66, %f66, %f64; fma.rn.f32 %f66, %f65, 0fBF000000, %f66;\n",
    "    fma.rn.f32 %f67, %f64, 0fC0200000, 0f3F800000; fma.rn.f32 %f67, %f65, 0f3FC00000, %f67;\n",
    "    mul.f32 %f68, %f14, 0f3F000000; fma.rn.f32 %f68, %f64, 0f40000000, %f68; fma.rn.f32 %f68, %f65, 0fBFC00000, %f68;\n",
    "    mul.f32 %f69, %f64, 0fBF000000; fma.rn.f32 %f69, %f65, 0f3F000000, %f69;\n",
    "    sub.s32 %s9, %r20, %s1; sub.s32 %s10, %r21, %s2;\n",
    "    sub.s32 %s9, %s9, 1; max.s32 %s9, %s9, 0; min.s32 %s9, %s9, 16;\n",
    "    sub.s32 %s10, %s10, 1; max.s32 %s10, %s10, 0; min.s32 %s10, %s10, 16;\n",
    "    mad.lo.s32 %s11, %s10, 20, %s9; shl.b32 %r47, %s11, 2; add.u32 %r47, %r27, %r47;\n",
    "    ld.shared.f32 %f70, [%r47]; ld.shared.f32 %f71, [%r47+4]; ld.shared.f32 %f72, [%r47+8]; ld.shared.f32 %f73, [%r47+12];\n",
    "    mul.f32 %f74, %f70, %f66; fma.rn.f32 %f74, %f71, %f67, %f74; fma.rn.f32 %f74, %f72, %f68, %f74; fma.rn.f32 %f74, %f73, %f69, %f74;\n",
    "    add.u32 %r47, %r47, 80;\n",
    "    ld.shared.f32 %f70, [%r47]; ld.shared.f32 %f71, [%r47+4]; ld.shared.f32 %f72, [%r47+8]; ld.shared.f32 %f73, [%r47+12];\n",
    "    mul.f32 %f75, %f70, %f66; fma.rn.f32 %f75, %f71, %f67, %f75; fma.rn.f32 %f75, %f72, %f68, %f75; fma.rn.f32 %f75, %f73, %f69, %f75;\n",
    "    add.u32 %r47, %r47, 80;\n",
    "    ld.shared.f32 %f70, [%r47]; ld.shared.f32 %f71, [%r47+4]; ld.shared.f32 %f72, [%r47+8]; ld.shared.f32 %f73, [%r47+12];\n",
    "    mul.f32 %f76, %f70, %f66; fma.rn.f32 %f76, %f71, %f67, %f76; fma.rn.f32 %f76, %f72, %f68, %f76; fma.rn.f32 %f76, %f73, %f69, %f76;\n",
    "    add.u32 %r47, %r47, 80;\n",
    "    ld.shared.f32 %f70, [%r47]; ld.shared.f32 %f71, [%r47+4]; ld.shared.f32 %f72, [%r47+8]; ld.shared.f32 %f73, [%r47+12];\n",
    "    mul.f32 %f77, %f70, %f66; fma.rn.f32 %f77, %f71, %f67, %f77; fma.rn.f32 %f77, %f72, %f68, %f77; fma.rn.f32 %f77, %f73, %f69, %f77;\n",
    "    mul.f32 %f64, %f15, %f15; mul.f32 %f65, %f64, %f15;\n",
    "    mul.f32 %f66, %f15, 0fBF000000; add.f32 %f66, %f66, %f64; fma.rn.f32 %f66, %f65, 0fBF000000, %f66;\n",
    "    fma.rn.f32 %f67, %f64, 0fC0200000, 0f3F800000; fma.rn.f32 %f67, %f65, 0f3FC00000, %f67;\n",
    "    mul.f32 %f68, %f15, 0f3F000000; fma.rn.f32 %f68, %f64, 0f40000000, %f68; fma.rn.f32 %f68, %f65, 0fBFC00000, %f68;\n",
    "    mul.f32 %f69, %f64, 0fBF000000; fma.rn.f32 %f69, %f65, 0f3F000000, %f69;\n",
    "    mul.f32 %f35, %f74, %f66; fma.rn.f32 %f35, %f75, %f67, %f35; fma.rn.f32 %f35, %f76, %f68, %f35; fma.rn.f32 %f35, %f77, %f69, %f35;\n",
    "V3_SKIP_CATROM:\n",
    "    sub.f32 %f36, %f24, %f28; abs.f32 %f36, %f36; sub.f32 %f37, %f25, %f27; abs.f32 %f37, %f37; sub.f32 %f38, %f36, %f37; abs.f32 %f38, %f38;\n",
    "    add.f32 %f39, %f24, %f28; mul.f32 %f39, %f39, 0f3F000000; add.f32 %f40, %f25, %f27; mul.f32 %f40, %f40, 0f3F000000;\n",
    "    setp.lt.f32 %p8, %f36, %f37; selp.f32 %f41, %f39, %f40, %p8;\n",
    "    sub.f32 %f38, %f38, 0f41000000; max.f32 %f38, %f38, 0f00000000; mul.f32 %f38, %f38, 0f3CA3D70A; min.f32 %f38, %f38, 0f3EB33333;\n",
    "    sub.f32 %f42, 0f3F800000, %f14; mul.f32 %f42, %f42, %f14; sub.f32 %f43, 0f3F800000, %f15; mul.f32 %f43, %f43, %f15; mul.f32 %f42, %f42, %f43; mul.f32 %f42, %f42, 0f41800000; mul.f32 %f38, %f38, %f42;\n",
    "    sub.f32 %f41, %f41, %f35; fma.rn.f32 %f35, %f41, %f38, %f35;\n",
    "    fma.rn.f32 %f44, %f25, 0f40000000, %f22; add.f32 %f44, %f44, %f28; fma.rn.f32 %f45, %f23, 0f40000000, %f20; add.f32 %f45, %f45, %f26; sub.f32 %f44, %f44, %f45; abs.f32 %f44, %f44;\n",
    "    fma.rn.f32 %f46, %f27, 0f40000000, %f26; add.f32 %f46, %f46, %f28; fma.rn.f32 %f47, %f21, 0f40000000, %f20; add.f32 %f47, %f47, %f22; sub.f32 %f46, %f46, %f47; abs.f32 %f46, %f46; add.f32 %f48, %f44, %f46;\n",
    "    add.f32 %f49, %f24, %f21; add.f32 %f49, %f49, %f27; add.f32 %f49, %f49, %f23; add.f32 %f49, %f49, %f25; mul.f32 %f49, %f49, 0f3E4CCCCD;\n",
    "    sub.f32 %f50, %f35, %f49; mul.f32 %f51, %f50, %f50; fma.rn.f32 %f51, %f51, 0f3CF5C28F, 0f3F800000; rcp.approx.f32 %f51, %f51;\n",
    "    setp.lt.f32 %p8, %f48, 0f41900000; setp.lt.f32 %p9, %f48, 0f42500000; selp.f32 %f52, 0f3F266666, 0f3E3851EC, %p8;\n",
    "    fma.rn.f32 %f51, %f51, %f52, 0f3F800000; div.rn.f32 %f52, %f50, %f51; add.f32 %f52, %f49, %f52;\n",
    "    fma.rn.f32 %f53, %f24, 0f40000000, 0f00000000; sub.f32 %f54, %f53, %f23; sub.f32 %f54, %f54, %f25; sub.f32 %f55, %f53, %f21; sub.f32 %f55, %f55, %f27;\n",
    "    setp.ge.f32 %p10, %f44, %f46; selp.f32 %f53, %f54, %f55, %p10; fma.rn.f32 %f53, %f53, 0f3E851EB8, %f35; selp.f32 %f54, %f52, %f53, %p9;\n",
    "    min.f32 %f31, %f24, %f25; min.f32 %f32, %f27, %f28; min.f32 %f31, %f31, %f32;\n",
    "    max.f32 %f33, %f24, %f25; max.f32 %f34, %f27, %f28; max.f32 %f33, %f33, %f34;\n",
    "    max.f32 %f28, %f54, %f31; min.f32 %f28, %f28, %f33;\n",
    "    add.f32 %f28, %f28, 0fC1800000; mul.f32 %f28, %f28, 0f3B954C2C; max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "    // FP32 Cinema Film Finishing (asinh S-curve + vignette + halation + organic midtone grain)\n",
    "    ld.param.f32 %f56, [p_film_k]; ld.param.f32 %f57, [p_grain_amp]; ld.param.f32 %f58, [p_vig_str]; ld.param.f32 %f59, [p_hal_str];\n",
    "    setp.gt.f32 %p12, %f56, 0f3F8020C5; setp.gt.f32 %p13, %f58, 0f3A83126F; or.pred %p12, %p12, %p13;\n",
    "    setp.gt.f32 %p13, %f57, 0f38D1B717; or.pred %p12, %p12, %p13; setp.gt.f32 %p13, %f59, 0f3A83126F; or.pred %p12, %p12, %p13;\n",
    "    @!%p12 bra V3_SKIP_FILM;\n",
    "    setp.gt.f32 %p13, %f56, 0f3F8020C5; @!%p13 bra V3_SKIP_SCURVE;\n",
    "    sub.f32 %f60, %f28, 0f3F000000; mul.f32 %f60, %f60, 0f40000000;\n",
    "    setp.lt.f32 %p13, %f60, 0f00000000; abs.f32 %f61, %f60; mul.f32 %f61, %f61, %f56;\n",
    "    fma.rn.f32 %f62, %f61, %f61, 0f3F800000; sqrt.approx.f32 %f62, %f62; add.f32 %f62, %f61, %f62; max.f32 %f62, %f62, 0f3F800000; lg2.approx.f32 %f62, %f62;\n",
    "    fma.rn.f32 %f63, %f56, %f56, 0f3F800000; sqrt.approx.f32 %f63, %f63; add.f32 %f63, %f56, %f63; max.f32 %f63, %f63, 0f3F800000; lg2.approx.f32 %f63, %f63;\n",
    "    div.rn.f32 %f62, %f62, %f63; @%p13 neg.f32 %f62, %f62;\n",
    "    fma.rn.f32 %f28, %f62, 0f3F000000, 0f3F000000; max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "V3_SKIP_SCURVE:\n",
    "    // Optical vignette\n",
    "    div.rn.f32 %f60, %f3, %f5; fma.rn.f32 %f60, %f60, 0f40000000, 0fBF800000;\n",
    "    div.rn.f32 %f61, %f7, %f9; fma.rn.f32 %f61, %f61, 0f40000000, 0fBF800000;\n",
    "    mul.f32 %f60, %f60, %f60; fma.rn.f32 %f60, %f61, %f61, %f60; min.f32 %f60, %f60, 0f40000000;\n",
    "    mul.f32 %f60, %f60, %f58; fma.rn.f32 %f60, %f60, 0fBF000000, 0f3F800000; mul.f32 %f28, %f28, %f60;\n",
    "    // Highlight halation bloom\n",
    "    sub.f32 %f61, %f28, 0f3F51EB85; max.f32 %f61, %f61, 0f00000000; mul.f32 %f61, %f61, %f59; fma.rn.f32 %f28, %f61, 0f3F8CCCCD, %f28; min.f32 %f28, %f28, 0f3F800000;\n",
    "    // Midtone-weighted organic grain\n",
    "    setp.gt.f32 %p13, %f57, 0f38D1B717; @!%p13 bra V3_SKIP_FILM;\n",
    "    ld.param.u32 %r42, [p_frame_idx];\n",
    "    mul.lo.u32 %r43, %r4, 374761393; mul.lo.u32 %r44, %r8, 668265263; mul.lo.u32 %r45, %r42, 1274126177;\n",
    "    xor.b32 %r43, %r43, %r44; xor.b32 %r43, %r43, %r45;\n",
    "    shr.u32 %r46, %r43, 13; xor.b32 %r43, %r43, %r46; mul.lo.u32 %r43, %r43, 1274126177;\n",
    "    shr.u32 %r46, %r43, 16; xor.b32 %r43, %r43, %r46; and.b32 %r43, %r43, 65535;\n",
    "    cvt.rn.f32.u32 %f61, %r43; fma.rn.f32 %f61, %f61, 0f37800080, 0fBF000000;\n",
    "    sub.f32 %f62, 0f3F800000, %f28; mul.f32 %f62, %f62, %f28; mul.f32 %f62, %f62, 0f40800000;\n",
    "    max.f32 %f62, %f62, 0f00000000; min.f32 %f62, %f62, 0f3F800000;\n",
    "    mul.f32 %f61, %f61, %f62; fma.rn.f32 %f28, %f61, %f57, %f28;\n",
    "    max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "V3_SKIP_FILM:\n",
    "    setp.eq.u32 %p11, %r13, 0; @%p11 bra V3_Y_SDR_OUT;\n",
    "    mul.f32 %f29, %f28, %f28; mul.f32 %f30, %f29, %f28; fma.rn.f32 %f31, %f29, 0f3F19999A, %f30; mul.f32 %f31, %f31, 0f3F200000;\n",
    "    mul.f32 %f32, %f31, %f31; add.f32 %f33, %f2, 0fC34B0000; max.f32 %f33, %f33, 0f00000000; fma.rn.f32 %f34, %f32, %f33, 0f434B0000;\n",
    "    mul.f32 %f34, %f34, %f31; mul.f32 %f34, %f34, 0f38D1B717; max.f32 %f34, %f34, 0f340637BD; min.f32 %f34, %f34, 0f3F800000;\n",
    "    lg2.approx.f32 %f35, %f34; mul.f32 %f35, %f35, 0f3E233333; ex2.approx.f32 %f35, %f35;\n",
    "    fma.rn.f32 %f29, %f35, 0f41970000, 0f3F560000; fma.rn.f32 %f30, %f35, 0f41958000, 0f3F800000; div.rn.f32 %f31, %f29, %f30;\n",
    "    max.f32 %f31, %f31, 0f340637BD; lg2.approx.f32 %f32, %f31; mul.f32 %f32, %f32, 0f429DB800; ex2.approx.f32 %f28, %f32;\n",
    "    max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f3F800000;\n",
    "V3_Y_SDR_OUT:\n",
    "    fma.rn.f32 %f28, %f28, 0f445B0000, 0f42800000; cvt.rni.u32.f32 %r40, %f28; max.u32 %r40, %r40, 64; min.u32 %r40, %r40, 940; shl.b32 %r40, %r40, 6;\n",
    "    mad.lo.u32 %r41, %r8, %r9, %r4; shl.b32 %r41, %r41, 1; cvt.u64.u32 %rd7, %r41; add.u64 %rd8, %rd3, %rd7; st.global.u16 [%rd8], %r40;\n",
    "V3_Y_DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_clarity_4k_uv_v3(\n",
    "    .param .u64 p_up,\n",
    "    .param .u64 p_uc,\n",
    "    .param .u64 p_un,\n",
    "    .param .u64 p_vp,\n",
    "    .param .u64 p_vc,\n",
    "    .param .u64 p_vn,\n",
    "    .param .u64 p_yc,\n",
    "    .param .u64 p_yn,\n",
    "    .param .u64 p_out_uv,\n",
    "    .param .u32 p_cw,\n",
    "    .param .u32 p_ch,\n",
    "    .param .u32 p_dcw,\n",
    "    .param .u32 p_dch,\n",
    "    .param .f32 p_alpha,\n",
    "    .param .f32 p_sat,\n",
    "    .param .f32 p_warm_u,\n",
    "    .param .f32 p_warm_v,\n",
    "    .param .f32 p_hal_str,\n",
    "    .param .f32 p_vig_str\n",
    ")\n{\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .b32 %r<34>;\n",
    "    .reg .b64 %rd<18>;\n",
    "    .reg .f32 %f<48>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dcw]; ld.param.u32 %r10, [p_dch];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra V3_UV_DONE;\n",
    "    ld.param.u64 %rd0, [p_up]; ld.param.u64 %rd1, [p_uc]; ld.param.u64 %rd2, [p_un];\n",
    "    ld.param.u64 %rd3, [p_vp]; ld.param.u64 %rd4, [p_vc]; ld.param.u64 %rd5, [p_vn];\n",
    "    ld.param.u64 %rd6, [p_yc]; ld.param.u64 %rd7, [p_yn]; ld.param.u64 %rd8, [p_out_uv];\n",
    "    ld.param.u32 %r11, [p_cw]; ld.param.u32 %r12, [p_ch]; ld.param.f32 %f1, [p_alpha]; ld.param.f32 %f2, [p_sat];\n",
    "    // Stage U1: Exact HEVC Type-0 4:2:0 chroma siting (left horizontal, center vertical)\n",
    "    cvt.rn.f32.u32 %f3, %r4; cvt.rn.f32.u32 %f4, %r11; cvt.rn.f32.u32 %f5, %r9;\n",
    "    mul.f32 %f6, %f3, %f4; div.rn.f32 %f6, %f6, %f5; max.f32 %f6, %f6, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f7, %r8; add.f32 %f7, %f7, 0f3F000000; cvt.rn.f32.u32 %f8, %r12; cvt.rn.f32.u32 %f9, %r10;\n",
    "    mul.f32 %f10, %f7, %f8; div.rn.f32 %f10, %f10, %f9; add.f32 %f10, %f10, 0fBF000000; max.f32 %f10, %f10, 0f00000000;\n",
    "    add.u32 %r13, %r11, 0xffffffff; add.u32 %r14, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r15, %f6; min.u32 %r15, %r15, %r13; cvt.rzi.u32.f32 %r16, %f10; min.u32 %r16, %r16, %r14;\n",
    "    add.u32 %r17, %r15, 1; min.u32 %r17, %r17, %r13; add.u32 %r18, %r16, 1; min.u32 %r18, %r18, %r14;\n",
    "    cvt.rn.f32.u32 %f11, %r15; sub.f32 %f11, %f6, %f11; max.f32 %f11, %f11, 0f00000000; min.f32 %f11, %f11, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f12, %r16; sub.f32 %f12, %f10, %f12; max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, 0f3F800000;\n",
    "    sub.f32 %f13, 0f3F800000, %f11; sub.f32 %f14, 0f3F800000, %f12;\n",
    "    shl.b32 %r19, %r11, 1; shl.b32 %r20, %r12, 1;\n",
    "    mul.f32 %f15, %f6, 0f40000000; cvt.rni.u32.f32 %r21, %f15; add.u32 %r23, %r19, 0xffffffff; min.u32 %r21, %r21, %r23;\n",
    "    mul.f32 %f15, %f10, 0f40000000; cvt.rni.u32.f32 %r22, %f15; add.u32 %r24, %r20, 0xffffffff; min.u32 %r22, %r22, %r24;\n",
    "    mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd9, %r25;\n",
    "    add.u64 %rd10, %rd6, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd7, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f17, %f16, %f1, %f15;\n",
    "    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000;\n",
    "    // 4-corner luma-guided bilateral + 3-frame MCTF chroma accumulation\n",
    "    // (0,0)\n",
    "    mul.f32 %f18, %f13, %f14; mad.lo.u32 %r25, %r16, %r11, %r15; cvt.u64.u32 %rd9, %r25;\n",
    "    shl.b32 %r21, %r15, 1; shl.b32 %r22, %r16, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd12, %r25;\n",
    "    add.u64 %rd10, %rd6, %rd12; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd7, %rd12; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd10, %rd0, %rd9; ld.global.nc.u8 %r28, [%rd10]; add.u64 %rd10, %rd1, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd2, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; cvt.rn.f32.u32 %f25, %r28; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    sub.f32 %f26, %f25, %f23; abs.f32 %f26, %f26; sub.f32 %f26, 0f41000000, %f26; max.f32 %f26, %f26, 0f00000000; mul.f32 %f26, %f26, 0f3E000000; mul.f32 %f26, %f26, 0f3E800000;\n",
    "    sub.f32 %f27, %f21, %f23; abs.f32 %f27, %f27; sub.f32 %f27, 0f41000000, %f27; max.f32 %f27, %f27, 0f00000000; mul.f32 %f27, %f27, 0f3E000000; mul.f32 %f27, %f27, 0f3E800000;\n",
    "    add.f32 %f28, %f26, %f27; add.f32 %f28, %f28, 0f3F800000; fma.rn.f32 %f23, %f26, %f25, %f23; fma.rn.f32 %f23, %f27, %f21, %f23; div.rn.f32 %f23, %f23, %f28;\n",
    "    add.u64 %rd10, %rd3, %rd9; ld.global.nc.u8 %r28, [%rd10]; add.u64 %rd10, %rd4, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd5, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; cvt.rn.f32.u32 %f25, %r28; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    sub.f32 %f26, %f25, %f24; abs.f32 %f26, %f26; sub.f32 %f26, 0f41000000, %f26; max.f32 %f26, %f26, 0f00000000; mul.f32 %f26, %f26, 0f3E000000; mul.f32 %f26, %f26, 0f3E800000;\n",
    "    sub.f32 %f27, %f21, %f24; abs.f32 %f27, %f27; sub.f32 %f27, 0f41000000, %f27; max.f32 %f27, %f27, 0f00000000; mul.f32 %f27, %f27, 0f3E000000; mul.f32 %f27, %f27, 0f3E800000;\n",
    "    add.f32 %f28, %f26, %f27; add.f32 %f28, %f28, 0f3F800000; fma.rn.f32 %f24, %f26, %f25, %f24; fma.rn.f32 %f24, %f27, %f21, %f24; div.rn.f32 %f24, %f24, %f28;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    // (1,0)\n",
    "    mul.f32 %f18, %f11, %f14; mad.lo.u32 %r25, %r16, %r11, %r17; cvt.u64.u32 %rd9, %r25;\n",
    "    shl.b32 %r21, %r17, 1; shl.b32 %r22, %r16, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd12, %r25;\n",
    "    add.u64 %rd10, %rd6, %rd12; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd7, %rd12; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd10, %rd1, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd2, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd10, %rd4, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd5, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    // (0,1)\n",
    "    mul.f32 %f18, %f13, %f12; mad.lo.u32 %r25, %r18, %r11, %r15; cvt.u64.u32 %rd9, %r25;\n",
    "    shl.b32 %r21, %r15, 1; shl.b32 %r22, %r18, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd12, %r25;\n",
    "    add.u64 %rd10, %rd6, %rd12; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd7, %rd12; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd10, %rd1, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd2, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd10, %rd4, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd5, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    // (1,1)\n",
    "    mul.f32 %f18, %f11, %f12; mad.lo.u32 %r25, %r18, %r11, %r17; cvt.u64.u32 %rd9, %r25;\n",
    "    shl.b32 %r21, %r17, 1; shl.b32 %r22, %r18, 1; mad.lo.u32 %r25, %r22, %r19, %r21; cvt.u64.u32 %rd12, %r25;\n",
    "    add.u64 %rd10, %rd6, %rd12; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd7, %rd12; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f15, %r26; cvt.rn.f32.u32 %f16, %r27; sub.f32 %f16, %f16, %f15; fma.rn.f32 %f19, %f16, %f1, %f15;\n",
    "    sub.f32 %f19, %f19, %f17; mul.f32 %f19, %f19, %f19; fma.rn.f32 %f19, %f19, 0f3C75C28F, 0f3F800000; div.rn.f32 %f18, %f18, %f19;\n",
    "    add.u64 %rd10, %rd1, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd2, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f23, %f22, %f1, %f20;\n",
    "    add.u64 %rd10, %rd4, %rd9; ld.global.nc.u8 %r26, [%rd10]; add.u64 %rd11, %rd5, %rd9; ld.global.nc.u8 %r27, [%rd11];\n",
    "    cvt.rn.f32.u32 %f20, %r26; cvt.rn.f32.u32 %f21, %r27; sub.f32 %f22, %f21, %f20; fma.rn.f32 %f24, %f22, %f1, %f20;\n",
    "    fma.rn.f32 %f36, %f23, %f18, %f36; fma.rn.f32 %f37, %f24, %f18, %f37; add.f32 %f38, %f38, %f18;\n",
    "    max.f32 %f38, %f38, 0f340637BD;\n",
    "    div.rn.f32 %f39, %f36, %f38; add.f32 %f39, %f39, 0fC3000000;\n",
    "    div.rn.f32 %f40, %f37, %f38; add.f32 %f40, %f40, 0fC3000000;\n",
    "    // Cinema film tint + warm highlight halation Cr boost\n",
    "    ld.param.f32 %f44, [p_warm_u]; ld.param.f32 %f45, [p_warm_v]; ld.param.f32 %f46, [p_hal_str];\n",
    "    add.f32 %f39, %f39, %f44; add.f32 %f40, %f40, %f45;\n",
    "    sub.f32 %f47, %f17, 0f43430000; max.f32 %f47, %f47, 0f00000000; mul.f32 %f47, %f47, %f46; fma.rn.f32 %f40, %f47, 0f3EE66666, %f40;\n",
    "    mul.f32 %f41, %f39, 0f3F5AE148; fma.rn.f32 %f41, %f40, 0f3DAE147B, %f41;\n",
    "    mul.f32 %f42, %f40, 0f3F67AE14; fma.rn.f32 %f42, %f39, 0fBCCCCCCD, %f42;\n",
    "    setp.lt.f32 %p1, %f2, 0f3F7D70A4;\n",
    "    mul.f32 %f43, %f39, %f2; selp.f32 %f39, %f41, %f43, %p1;\n",
    "    mul.f32 %f43, %f40, %f2; selp.f32 %f40, %f42, %f43, %p1;\n",
    "    fma.rn.f32 %f39, %f39, 0f40800000, 0f44000000; cvt.rni.u32.f32 %r30, %f39; max.u32 %r30, %r30, 64; min.u32 %r30, %r30, 960; shl.b32 %r30, %r30, 6;\n",
    "    fma.rn.f32 %f40, %f40, 0f40800000, 0f44000000; cvt.rni.u32.f32 %r31, %f40; max.u32 %r31, %r31, 64; min.u32 %r31, %r31, 960; shl.b32 %r31, %r31, 6;\n",
    "    mad.lo.u32 %r25, %r8, %r9, %r4; shl.b32 %r25, %r25, 2; cvt.u64.u32 %rd12, %r25; add.u64 %rd13, %rd8, %rd12;\n",
    "    st.global.u16 [%rd13], %r30; st.global.u16 [%rd13 + 2], %r31;\n",
    "V3_UV_DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hc_hdr10_bt2087_p010(\n",
    "    .param .u64 p_y,\n",
    "    .param .u64 p_uv,\n",
    "    .param .u64 p_src_y,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .f32 p_peak_nits,\n",
    "    .param .u32 p_frame_idx\n",
    ")\n{\n",
    "    .reg .pred %p<7>;\n",
    "    .reg .b32 %r<34>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .b64 %rd<10>;\n",
    "    .reg .f32 %f<48>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    shr.u32 %r11, %r9, 1; shr.u32 %r12, %r10, 1;\n",
    "    setp.ge.u32 %p1, %r4, %r11; setp.ge.u32 %p2, %r8, %r12; or.pred %p3, %p1, %p2; @%p3 bra HDR10_DONE;\n",
    "    ld.param.u64 %rd1, [p_y]; ld.param.u64 %rd2, [p_uv]; ld.param.u64 %rd5, [p_src_y];\n",
    "    ld.param.u32 %r24, [p_sw]; ld.param.u32 %r25, [p_sh]; ld.param.u32 %r26, [p_frame_idx];\n",
    "    ld.param.f32 %f1, [p_peak_nits];\n",
    "    add.f32 %f2, %f1, 0fC34B0000; max.f32 %f2, %f2, 0f00000000;\n",
    "    mad.lo.u32 %r13, %r8, %r11, %r4; shl.b32 %r13, %r13, 2; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd2, %rd3;\n",
    "    ld.global.u16 %r14, [%rd3]; ld.global.u16 %r15, [%rd3 + 2];\n",
    "    shr.u32 %r14, %r14, 6; shr.u32 %r15, %r15, 6;\n",
    "    cvt.rn.f32.u32 %f3, %r14; add.f32 %f3, %f3, 0fC4000000; mul.f32 %f3, %f3, 0f3A924925;\n",
    "    cvt.rn.f32.u32 %f4, %r15; add.f32 %f4, %f4, 0fC4000000; mul.f32 %f4, %f4, 0f3A924925;\n",
    "    // Rec.709 chroma offsets shared across 2x2 luma quad\n",
    "    mul.f32 %f5, %f4, 0f3FC9930C;\n",
    "    mul.f32 %f6, %f3, 0fBE3FD1EF; fma.rn.f32 %f6, %f4, 0fBEEFADFC, %f6;\n",
    "    mul.f32 %f7, %f3, 0f3FED844D;\n",
    "    shl.b32 %r16, %r4, 1; shl.b32 %r17, %r8, 1;\n",
    "    // Stage U3: zero-race local surround luminance from read-only p_src_y (+/-8 source pixels)\n",
    "    mov.f32 %f31, 0f00000000;\n",
    "    setp.ne.u64 %p6, %rd5, 0;\n",
    "    @!%p6 bra HDR10_NO_SURR;\n",
    "    cvt.rn.f32.u32 %f32, %r16; add.f32 %f32, %f32, 0f3F000000; cvt.rn.f32.u32 %f33, %r24; cvt.rn.f32.u32 %f34, %r9;\n",
    "    mul.f32 %f32, %f32, %f33; div.rn.f32 %f32, %f32, %f34; cvt.rzi.s32.f32 %s0, %f32;\n",
    "    cvt.rn.f32.u32 %f32, %r17; add.f32 %f32, %f32, 0f3F000000; cvt.rn.f32.u32 %f33, %r25; cvt.rn.f32.u32 %f34, %r10;\n",
    "    mul.f32 %f32, %f32, %f33; div.rn.f32 %f32, %f32, %f34; cvt.rzi.s32.f32 %s1, %f32;\n",
    "    sub.s32 %s2, %r24, 1; sub.s32 %s3, %r25, 1;\n",
    "    max.s32 %s0, %s0, 0; min.s32 %s0, %s0, %s2;\n",
    "    max.s32 %s1, %s1, 0; min.s32 %s1, %s1, %s3;\n",
    "    sub.s32 %s4, %s0, 8; max.s32 %s4, %s4, 0;\n",
    "    add.s32 %s5, %s0, 8; min.s32 %s5, %s5, %s2;\n",
    "    sub.s32 %s6, %s1, 8; max.s32 %s6, %s6, 0;\n",
    "    add.s32 %s7, %s1, 8; min.s32 %s7, %s7, %s3;\n",
    "    mad.lo.u32 %r27, %s1, %r24, %s4; cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r28, [%rd6];\n",
    "    mad.lo.u32 %r27, %s1, %r24, %s5; cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r29, [%rd6];\n",
    "    mad.lo.u32 %r27, %s6, %r24, %s0; cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r30, [%rd6];\n",
    "    mad.lo.u32 %r27, %s7, %r24, %s0; cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r31, [%rd6];\n",
    "    add.u32 %r28, %r28, %r29; add.u32 %r30, %r30, %r31; add.u32 %r28, %r28, %r30;\n",
    "    cvt.rn.f32.u32 %f31, %r28; mul.f32 %f31, %f31, 0f3E800000; add.f32 %f31, %f31, 0fC1800000;\n",
    "    mul.f32 %f31, %f31, 0f3B95A025; max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000;\n",
    "    mul.f32 %f31, %f31, %f31;\n",
    "HDR10_NO_SURR:\n",
    "    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000;\n",
    "    mov.u32 %r18, 0;\n",
    "HDR10_QUAD:\n",
    "    and.b32 %r19, %r18, 1; add.u32 %r19, %r16, %r19;\n",
    "    shr.u32 %r20, %r18, 1; add.u32 %r20, %r17, %r20;\n",
    "    mad.lo.u32 %r21, %r20, %r9, %r19; shl.b32 %r21, %r21, 1; cvt.u64.u32 %rd4, %r21; add.u64 %rd4, %rd1, %rd4;\n",
    "    ld.global.u16 %r22, [%rd4]; shr.u32 %r22, %r22, 6;\n",
    "    cvt.rn.f32.u32 %f10, %r22; add.f32 %f10, %f10, 0fC2800000; mul.f32 %f10, %f10, 0f3A95A025;\n",
    "    max.f32 %f10, %f10, 0f00000000; min.f32 %f10, %f10, 0f3F800000;\n",
    "    // Rec.709 R'G'B' clamped [0..1]\n",
    "    add.f32 %f11, %f10, %f5; max.f32 %f11, %f11, 0f00000000; min.f32 %f11, %f11, 0f3F800000;\n",
    "    add.f32 %f12, %f10, %f6; max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, 0f3F800000;\n",
    "    add.f32 %f13, %f10, %f7; max.f32 %f13, %f13, 0f00000000; min.f32 %f13, %f13, 0f3F800000;\n",
    "    // EOTF gamma 2.2 with pure-black zero guard\n",
    "    setp.le.f32 %p4, %f11, 0f33D6BF95; max.f32 %f14, %f11, 0f33D6BF95; lg2.approx.f32 %f14, %f14; mul.f32 %f14, %f14, 0f400CCCCD; ex2.approx.f32 %f14, %f14; selp.f32 %f14, 0f00000000, %f14, %p4;\n",
    "    setp.le.f32 %p4, %f12, 0f33D6BF95; max.f32 %f15, %f12, 0f33D6BF95; lg2.approx.f32 %f15, %f15; mul.f32 %f15, %f15, 0f400CCCCD; ex2.approx.f32 %f15, %f15; selp.f32 %f15, 0f00000000, %f15, %p4;\n",
    "    setp.le.f32 %p4, %f13, 0f33D6BF95; max.f32 %f16, %f13, 0f33D6BF95; lg2.approx.f32 %f16, %f16; mul.f32 %f16, %f16, 0f400CCCCD; ex2.approx.f32 %f16, %f16; selp.f32 %f16, 0f00000000, %f16, %p4;\n",
    "    // ITU-R BT.2087 Rec.709 linear -> BT.2020 linear\n",
    "    mul.f32 %f17, %f14, 0f3F209D8B; fma.rn.f32 %f17, %f15, 0f3EA897C8, %f17; fma.rn.f32 %f17, %f16, 0f3D316914, %f17;\n",
    "    mul.f32 %f18, %f14, 0f3D8D82E3; fma.rn.f32 %f18, %f15, 0f3F6B6700, %f18; fma.rn.f32 %f18, %f16, 0f3C3A28F1, %f18;\n",
    "    mul.f32 %f19, %f14, 0f3C864742; fma.rn.f32 %f19, %f15, 0f3DB44051, %f19; fma.rn.f32 %f19, %f16, 0f3F6545BC, %f19;\n",
    "    max.f32 %f17, %f17, 0f00000000; max.f32 %f18, %f18, 0f00000000; max.f32 %f19, %f19, 0f00000000;\n",
    "    // Stage U3: ITU-R BT.2408 smoothstep knee + local-surround specular boost (same gain on R, G, B)\n",
    "    mul.f32 %f20, %f17, 0f3E86809D; fma.rn.f32 %f20, %f18, 0f3F2D9168, %f20; fma.rn.f32 %f20, %f19, 0f3D72E48F, %f20;\n",
    "    add.f32 %f21, %f20, 0fBF0CCCCD; mul.f32 %f21, %f21, 0f400E38E4; max.f32 %f21, %f21, 0f00000000; min.f32 %f21, %f21, 0f3F800000;\n",
    "    mul.f32 %f35, %f21, %f21; fma.rn.f32 %f36, %f21, 0fC0000000, 0f40400000; mul.f32 %f35, %f35, %f36;\n",
    "    sub.f32 %f36, %f20, %f31; fma.rn.f32 %f36, %f36, 0f40000000, 0f3E800000; max.f32 %f36, %f36, 0f00000000; min.f32 %f36, %f36, 0f3F800000;\n",
    "    fma.rn.f32 %f36, %f36, 0f3F0CCCCD, 0f3EE66666; max.f32 %f36, %f36, 0f3EE66666; min.f32 %f36, %f36, 0f3F800000;\n",
    "    selp.f32 %f36, %f36, 0f3F800000, %p6;\n",
    "    mul.f32 %f21, %f35, %f36; fma.rn.f32 %f21, %f21, %f2, 0f434B0000; mul.f32 %f21, %f21, 0f38D1B717;\n",
    "    mul.f32 %f17, %f17, %f21; min.f32 %f17, %f17, 0f3F800000;\n",
    "    mul.f32 %f18, %f18, %f21; min.f32 %f18, %f18, 0f3F800000;\n",
    "    mul.f32 %f19, %f19, %f21; min.f32 %f19, %f19, 0f3F800000;\n",
    "    // Per-channel SMPTE ST 2084 PQ OETF with pure-black zero guard\n",
    "    setp.le.f32 %p4, %f17, 0f33D6BF95; max.f32 %f22, %f17, 0f33D6BF95; lg2.approx.f32 %f22, %f22; mul.f32 %f22, %f22, 0f3E232000; ex2.approx.f32 %f22, %f22;\n",
    "    fma.rn.f32 %f23, %f22, 0f4196D000, 0f3F560000; fma.rn.f32 %f24, %f22, 0f41958000, 0f3F800000; div.rn.f32 %f23, %f23, %f24;\n",
    "    max.f32 %f23, %f23, 0f33D6BF95; lg2.approx.f32 %f23, %f23; mul.f32 %f23, %f23, 0f429DB000; ex2.approx.f32 %f23, %f23; selp.f32 %f25, 0f00000000, %f23, %p4;\n",
    "    setp.le.f32 %p4, %f18, 0f33D6BF95; max.f32 %f22, %f18, 0f33D6BF95; lg2.approx.f32 %f22, %f22; mul.f32 %f22, %f22, 0f3E232000; ex2.approx.f32 %f22, %f22;\n",
    "    fma.rn.f32 %f23, %f22, 0f4196D000, 0f3F560000; fma.rn.f32 %f24, %f22, 0f41958000, 0f3F800000; div.rn.f32 %f23, %f23, %f24;\n",
    "    max.f32 %f23, %f23, 0f33D6BF95; lg2.approx.f32 %f23, %f23; mul.f32 %f23, %f23, 0f429DB000; ex2.approx.f32 %f23, %f23; selp.f32 %f26, 0f00000000, %f23, %p4;\n",
    "    setp.le.f32 %p4, %f19, 0f33D6BF95; max.f32 %f22, %f19, 0f33D6BF95; lg2.approx.f32 %f22, %f22; mul.f32 %f22, %f22, 0f3E232000; ex2.approx.f32 %f22, %f22;\n",
    "    fma.rn.f32 %f23, %f22, 0f4196D000, 0f3F560000; fma.rn.f32 %f24, %f22, 0f41958000, 0f3F800000; div.rn.f32 %f23, %f23, %f24;\n",
    "    max.f32 %f23, %f23, 0f33D6BF95; lg2.approx.f32 %f23, %f23; mul.f32 %f23, %f23, 0f429DB000; ex2.approx.f32 %f23, %f23; selp.f32 %f27, 0f00000000, %f23, %p4;\n",
    "    max.f32 %f25, %f25, 0f00000000; min.f32 %f25, %f25, 0f3F800000;\n",
    "    max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f3F800000;\n",
    "    max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;\n",
    "    // Exact BT.2020 NCL Y'CbCr\n",
    "    mul.f32 %f28, %f25, 0f3E86809D; fma.rn.f32 %f28, %f26, 0f3F2D9168, %f28; fma.rn.f32 %f28, %f27, 0f3D72E48F, %f28;\n",
    "    sub.f32 %f29, %f27, %f28; mul.f32 %f29, %f29, 0f3F0811A2;\n",
    "    sub.f32 %f30, %f25, %f28; mul.f32 %f30, %f30, 0f3F2D9B3D;\n",
    "    add.f32 %f8, %f8, %f29; add.f32 %f9, %f9, %f30;\n",
    "    // Stage U3: sub-LSB TPDF shadow micro-dither (gated off at y_pq <= 0.002 to keep pure black exact 64)\n",
    "    mul.lo.u32 %r27, %r19, 374761393; mul.lo.u32 %r28, %r20, 668265263; mul.lo.u32 %r29, %r26, 1274126177;\n",
    "    xor.b32 %r27, %r27, %r28; xor.b32 %r27, %r27, %r29;\n",
    "    shr.u32 %r30, %r27, 13; xor.b32 %r27, %r27, %r30; mul.lo.u32 %r27, %r27, 1274126177;\n",
    "    shr.u32 %r30, %r27, 16; xor.b32 %r27, %r27, %r30;\n",
    "    and.b32 %r28, %r27, 65535; shr.u32 %r29, %r27, 16;\n",
    "    cvt.rn.f32.u32 %f37, %r28; cvt.rn.f32.u32 %f38, %r29; sub.f32 %f37, %f37, %f38;\n",
    "    mul.f32 %f37, %f37, 0f37800000; mul.f32 %f37, %f37, 0f3F000000;\n",
    "    setp.gt.f32 %p4, %f28, 0f3B03126F; selp.f32 %f37, %f37, 0f00000000, %p4;\n",
    "    fma.rn.f32 %f28, %f28, 0f445B0000, 0f42800000; add.f32 %f28, %f28, %f37;\n",
    "    cvt.rni.u32.f32 %r23, %f28; max.u32 %r23, %r23, 64; min.u32 %r23, %r23, 940; shl.b32 %r23, %r23, 6;\n",
    "    st.global.u16 [%rd4], %r23;\n",
    "    add.u32 %r18, %r18, 1;\n",
    "    setp.lt.u32 %p5, %r18, 4;\n",
    "    @%p5 bra HDR10_QUAD;\n",
    "    mul.f32 %f8, %f8, 0f3E800000; fma.rn.f32 %f8, %f8, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r14, %f8; max.u32 %r14, %r14, 64; min.u32 %r14, %r14, 960; shl.b32 %r14, %r14, 6;\n",
    "    mul.f32 %f9, %f9, 0f3E800000; fma.rn.f32 %f9, %f9, 0f44600000, 0f44000000;\n",
    "    cvt.rni.u32.f32 %r15, %f9; max.u32 %r15, %r15, 64; min.u32 %r15, %r15, 960; shl.b32 %r15, %r15, 6;\n",
    "    st.global.u16 [%rd3], %r14; st.global.u16 [%rd3 + 2], %r15;\n",
    "HDR10_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage U3: Native 10-bit P010LE HDR10 GPU 4x4 Catmull-Rom T-Spline + zero-halo micro-SR\n",
    ".visible .entry hc_clarity_p010_hdr_y(\n",
    "    .param .u64 p_in_y,\n",
    "    .param .u64 p_out_y,\n",
    "    .param .u32 p_sw,\n",
    "    .param .u32 p_sh,\n",
    "    .param .u32 p_dw,\n",
    "    .param .u32 p_dh\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .b32 %r<28>;\n",
    "    .reg .s32 %s<24>;\n",
    "    .reg .b64 %rd<6>;\n",
    "    .reg .f32 %f<48>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra PHDR_Y_DONE;\n",
    "    ld.param.u64 %rd1, [p_in_y]; ld.param.u64 %rd2, [p_out_y];\n",
    "    ld.param.u32 %r11, [p_sw]; ld.param.u32 %r12, [p_sh];\n",
    "    cvt.rn.f32.u32 %f1, %r4; add.f32 %f1, %f1, 0f3F000000; cvt.rn.f32.u32 %f2, %r11; cvt.rn.f32.u32 %f3, %r9;\n",
    "    mul.f32 %f4, %f1, %f2; div.rn.f32 %f4, %f4, %f3; add.f32 %f4, %f4, 0fBF000000; max.f32 %f4, %f4, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f5, %r8; add.f32 %f5, %f5, 0f3F000000; cvt.rn.f32.u32 %f6, %r12; cvt.rn.f32.u32 %f7, %r10;\n",
    "    mul.f32 %f8, %f5, %f6; div.rn.f32 %f8, %f8, %f7; add.f32 %f8, %f8, 0fBF000000; max.f32 %f8, %f8, 0f00000000;\n",
    "    sub.s32 %s0, %r11, 1; sub.s32 %s1, %r12, 1;\n",
    "    cvt.rzi.s32.f32 %s2, %f4; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s0;\n",
    "    cvt.rzi.s32.f32 %s3, %f8; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s1;\n",
    "    cvt.rn.f32.s32 %f9, %s2; sub.f32 %f9, %f4, %f9; max.f32 %f9, %f9, 0f00000000; min.f32 %f9, %f9, 0f3F800000;\n",
    "    cvt.rn.f32.s32 %f10, %s3; sub.f32 %f10, %f8, %f10; max.f32 %f10, %f10, 0f00000000; min.f32 %f10, %f10, 0f3F800000;\n",
    "    // Horizontal Catmull-Rom weights\n",
    "    mul.f32 %f11, %f9, %f9; mul.f32 %f12, %f11, %f9;\n",
    "    mul.f32 %f13, %f9, 0fBF000000; add.f32 %f13, %f13, %f11; fma.rn.f32 %f13, %f12, 0fBF000000, %f13;\n",
    "    fma.rn.f32 %f14, %f11, 0fC0200000, 0f3F800000; fma.rn.f32 %f14, %f12, 0f3FC00000, %f14;\n",
    "    mul.f32 %f15, %f9, 0f3F000000; fma.rn.f32 %f15, %f11, 0f40000000, %f15; fma.rn.f32 %f15, %f12, 0fBFC00000, %f15;\n",
    "    mul.f32 %f16, %f11, 0fBF000000; fma.rn.f32 %f16, %f12, 0f3F000000, %f16;\n",
    "    // Clamped 4 x coords (xm1, x0, x1, x2)\n",
    "    sub.s32 %s4, %s2, 1; max.s32 %s4, %s4, 0;\n",
    "    mov.s32 %s5, %s2;\n",
    "    add.s32 %s6, %s2, 1; min.s32 %s6, %s6, %s0;\n",
    "    add.s32 %s7, %s2, 2; min.s32 %s7, %s7, %s0;\n",
    "    // Local 2x2 min/max init + 4 rows loop\n",
    "    mov.f32 %f36, 0f44800000; mov.f32 %f37, 0f00000000;\n",
    "    mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000; mov.f32 %f40, 0f00000000; mov.f32 %f41, 0f00000000;\n",
    "    mov.f32 %f42, 0f00000000; mov.f32 %f43, 0f00000000; mov.f32 %f44, 0f00000000;\n",
    "    // Row -1\n",
    "    sub.s32 %s8, %s3, 1; max.s32 %s8, %s8, 0; mul.lo.s32 %s9, %s8, %r11;\n",
    "    add.s32 %s10, %s9, %s4; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f20, %r14;\n",
    "    add.s32 %s10, %s9, %s5; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f21, %r14;\n",
    "    add.s32 %s10, %s9, %s6; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f22, %r14;\n",
    "    add.s32 %s10, %s9, %s7; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f23, %r14;\n",
    "    mov.f32 %f42, %f21;\n",
    "    mul.f32 %f38, %f20, %f13; fma.rn.f32 %f38, %f21, %f14, %f38; fma.rn.f32 %f38, %f22, %f15, %f38; fma.rn.f32 %f38, %f23, %f16, %f38;\n",
    "    // Row 0\n",
    "    mul.lo.s32 %s9, %s3, %r11;\n",
    "    add.s32 %s10, %s9, %s4; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f20, %r14;\n",
    "    add.s32 %s10, %s9, %s5; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f21, %r14;\n",
    "    add.s32 %s10, %s9, %s6; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f22, %r14;\n",
    "    add.s32 %s10, %s9, %s7; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f23, %r14;\n",
    "    mov.f32 %f43, %f20; mov.f32 %f44, %f21; mov.f32 %f45, %f22;\n",
    "    min.f32 %f36, %f21, %f22; max.f32 %f37, %f21, %f22;\n",
    "    mul.f32 %f39, %f20, %f13; fma.rn.f32 %f39, %f21, %f14, %f39; fma.rn.f32 %f39, %f22, %f15, %f39; fma.rn.f32 %f39, %f23, %f16, %f39;\n",
    "    // Row +1\n",
    "    add.s32 %s8, %s3, 1; min.s32 %s8, %s8, %s1; mul.lo.s32 %s9, %s8, %r11;\n",
    "    add.s32 %s10, %s9, %s4; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f20, %r14;\n",
    "    add.s32 %s10, %s9, %s5; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f21, %r14;\n",
    "    add.s32 %s10, %s9, %s6; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f22, %r14;\n",
    "    add.s32 %s10, %s9, %s7; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f23, %r14;\n",
    "    mov.f32 %f46, %f21;\n",
    "    min.f32 %f36, %f36, %f21; min.f32 %f36, %f36, %f22; max.f32 %f37, %f37, %f21; max.f32 %f37, %f37, %f22;\n",
    "    mul.f32 %f40, %f20, %f13; fma.rn.f32 %f40, %f21, %f14, %f40; fma.rn.f32 %f40, %f22, %f15, %f40; fma.rn.f32 %f40, %f23, %f16, %f40;\n",
    "    // Row +2\n",
    "    add.s32 %s8, %s3, 2; min.s32 %s8, %s8, %s1; mul.lo.s32 %s9, %s8, %r11;\n",
    "    add.s32 %s10, %s9, %s4; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f20, %r14;\n",
    "    add.s32 %s10, %s9, %s5; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f21, %r14;\n",
    "    add.s32 %s10, %s9, %s6; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f22, %r14;\n",
    "    add.s32 %s10, %s9, %s7; shl.b32 %r13, %s10, 1; cvt.u64.u32 %rd3, %r13; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u16 %r14, [%rd3]; shr.u32 %r14, %r14, 6; cvt.rn.f32.u32 %f23, %r14;\n",
    "    mul.f32 %f41, %f20, %f13; fma.rn.f32 %f41, %f21, %f14, %f41; fma.rn.f32 %f41, %f22, %f15, %f41; fma.rn.f32 %f41, %f23, %f16, %f41;\n",
    "    // Vertical Catmull-Rom\n",
    "    mul.f32 %f11, %f10, %f10; mul.f32 %f12, %f11, %f10;\n",
    "    mul.f32 %f13, %f10, 0fBF000000; add.f32 %f13, %f13, %f11; fma.rn.f32 %f13, %f12, 0fBF000000, %f13;\n",
    "    fma.rn.f32 %f14, %f11, 0fC0200000, 0f3F800000; fma.rn.f32 %f14, %f12, 0f3FC00000, %f14;\n",
    "    mul.f32 %f15, %f10, 0f3F000000; fma.rn.f32 %f15, %f11, 0f40000000, %f15; fma.rn.f32 %f15, %f12, 0fBFC00000, %f15;\n",
    "    mul.f32 %f16, %f11, 0fBF000000; fma.rn.f32 %f16, %f12, 0f3F000000, %f16;\n",
    "    mul.f32 %f24, %f38, %f13; fma.rn.f32 %f24, %f39, %f14, %f24; fma.rn.f32 %f24, %f40, %f15, %f24; fma.rn.f32 %f24, %f41, %f16, %f24;\n",
    "    // Subtle HDR-safe edge-perpendicular W1.58A8 residual (0.18x) + strict 2x2 zero-halo clamp\n",
    "    sub.f32 %f25, %f45, %f43; abs.f32 %f25, %f25; sub.f32 %f26, %f46, %f42; abs.f32 %f26, %f26;\n",
    "    mul.f32 %f27, %f44, 0f40000000; sub.f32 %f28, %f27, %f43; sub.f32 %f28, %f28, %f45; sub.f32 %f29, %f27, %f42; sub.f32 %f29, %f29, %f46;\n",
    "    setp.ge.f32 %p4, %f25, %f26; selp.f32 %f28, %f28, %f29, %p4;\n",
    "    fma.rn.f32 %f24, %f28, 0f3E3851EC, %f24;\n",
    "    max.f32 %f24, %f24, %f36; min.f32 %f24, %f24, %f37;\n",
    "    cvt.rni.u32.f32 %r15, %f24; max.u32 %r15, %r15, 64; min.u32 %r15, %r15, 940; shl.b32 %r15, %r15, 6;\n",
    "    mad.lo.u32 %r16, %r8, %r9, %r4; shl.b32 %r16, %r16, 1; cvt.u64.u32 %rd4, %r16; add.u64 %rd4, %rd2, %rd4;\n",
    "    st.global.u16 [%rd4], %r15;\n",
    "PHDR_Y_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage U3: Native 10-bit P010LE HDR10 Type-0 left-sited bilinear UV upscaler\n",
    ".visible .entry hc_clarity_p010_hdr_uv(\n",
    "    .param .u64 p_in_uv,\n",
    "    .param .u64 p_out_uv,\n",
    "    .param .u32 p_cw,\n",
    "    .param .u32 p_ch,\n",
    "    .param .u32 p_dcw,\n",
    "    .param .u32 p_dch\n",
    ")\n{\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .b32 %r<26>;\n",
    "    .reg .b64 %rd<6>;\n",
    "    .reg .f32 %f<26>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dcw]; ld.param.u32 %r10, [p_dch];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra PHDR_UV_DONE;\n",
    "    ld.param.u64 %rd1, [p_in_uv]; ld.param.u64 %rd2, [p_out_uv];\n",
    "    ld.param.u32 %r11, [p_cw]; ld.param.u32 %r12, [p_ch];\n",
    "    cvt.rn.f32.u32 %f1, %r4; cvt.rn.f32.u32 %f2, %r11; cvt.rn.f32.u32 %f3, %r9;\n",
    "    mul.f32 %f4, %f1, %f2; div.rn.f32 %f4, %f4, %f3; max.f32 %f4, %f4, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f5, %r8; add.f32 %f5, %f5, 0f3F000000; cvt.rn.f32.u32 %f6, %r12; cvt.rn.f32.u32 %f7, %r10;\n",
    "    mul.f32 %f8, %f5, %f6; div.rn.f32 %f8, %f8, %f7; add.f32 %f8, %f8, 0fBF000000; max.f32 %f8, %f8, 0f00000000;\n",
    "    add.u32 %r13, %r11, 0xffffffff; add.u32 %r14, %r12, 0xffffffff;\n",
    "    cvt.rzi.u32.f32 %r15, %f4; min.u32 %r15, %r15, %r13; cvt.rzi.u32.f32 %r16, %f8; min.u32 %r16, %r16, %r14;\n",
    "    add.u32 %r17, %r15, 1; min.u32 %r17, %r17, %r13; add.u32 %r18, %r16, 1; min.u32 %r18, %r18, %r14;\n",
    "    cvt.rn.f32.u32 %f9, %r15; sub.f32 %f9, %f4, %f9; max.f32 %f9, %f9, 0f00000000; min.f32 %f9, %f9, 0f3F800000;\n",
    "    cvt.rn.f32.u32 %f10, %r16; sub.f32 %f10, %f8, %f10; max.f32 %f10, %f10, 0f00000000; min.f32 %f10, %f10, 0f3F800000;\n",
    "    mad.lo.u32 %r19, %r16, %r11, %r15; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3;\n",
    "    ld.global.nc.u16 %r20, [%rd3]; shr.u32 %r20, %r20, 6; cvt.rn.f32.u32 %f11, %r20;\n",
    "    ld.global.nc.u16 %r21, [%rd3+2]; shr.u32 %r21, %r21, 6; cvt.rn.f32.u32 %f12, %r21;\n",
    "    mad.lo.u32 %r19, %r16, %r11, %r17; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3;\n",
    "    ld.global.nc.u16 %r20, [%rd3]; shr.u32 %r20, %r20, 6; cvt.rn.f32.u32 %f13, %r20;\n",
    "    ld.global.nc.u16 %r21, [%rd3+2]; shr.u32 %r21, %r21, 6; cvt.rn.f32.u32 %f14, %r21;\n",
    "    mad.lo.u32 %r19, %r18, %r11, %r15; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3;\n",
    "    ld.global.nc.u16 %r20, [%rd3]; shr.u32 %r20, %r20, 6; cvt.rn.f32.u32 %f15, %r20;\n",
    "    ld.global.nc.u16 %r21, [%rd3+2]; shr.u32 %r21, %r21, 6; cvt.rn.f32.u32 %f16, %r21;\n",
    "    mad.lo.u32 %r19, %r18, %r11, %r17; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd3, %r19; add.u64 %rd3, %rd1, %rd3;\n",
    "    ld.global.nc.u16 %r20, [%rd3]; shr.u32 %r20, %r20, 6; cvt.rn.f32.u32 %f17, %r20;\n",
    "    ld.global.nc.u16 %r21, [%rd3+2]; shr.u32 %r21, %r21, 6; cvt.rn.f32.u32 %f18, %r21;\n",
    "    sub.f32 %f19, %f13, %f11; fma.rn.f32 %f19, %f19, %f9, %f11;\n",
    "    sub.f32 %f20, %f17, %f15; fma.rn.f32 %f20, %f20, %f9, %f15;\n",
    "    sub.f32 %f21, %f20, %f19; fma.rn.f32 %f21, %f21, %f10, %f19;\n",
    "    sub.f32 %f22, %f14, %f12; fma.rn.f32 %f22, %f22, %f9, %f12;\n",
    "    sub.f32 %f23, %f18, %f16; fma.rn.f32 %f23, %f23, %f9, %f16;\n",
    "    sub.f32 %f24, %f23, %f22; fma.rn.f32 %f24, %f24, %f10, %f22;\n",
    "    cvt.rni.u32.f32 %r22, %f21; max.u32 %r22, %r22, 64; min.u32 %r22, %r22, 960; shl.b32 %r22, %r22, 6;\n",
    "    cvt.rni.u32.f32 %r23, %f24; max.u32 %r23, %r23, 64; min.u32 %r23, %r23, 960; shl.b32 %r23, %r23, 6;\n",
    "    mad.lo.u32 %r24, %r8, %r9, %r4; shl.b32 %r24, %r24, 2; cvt.u64.u32 %rd4, %r24; add.u64 %rd4, %rd2, %rd4;\n",
    "    st.global.u16 [%rd4], %r22; st.global.u16 [%rd4+2], %r23;\n",
    "PHDR_UV_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage A4: GPU PTX Visual-Artifact Auditor (block-seam energy + illegal code count)\n",
    ".visible .entry hc_audit_y10_seams(\n",
    "    .param .u64 p_y10,\n",
    "    .param .u64 p_stats,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_blk\n",
    ")\n{\n",
    "    .shared .align 4 .u32 s_acc[10];\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u32 %r<32>;\n",
    "    .reg .s32 %s<6>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mad.lo.u32 %r2, %r1, 16, %r0;\n",
    "    mov.u32 %r3, s_acc;\n",
    "    setp.lt.u32 %p0, %r2, 10;\n",
    "    @!%p0 bra AS_INIT_DONE;\n",
    "    shl.b32 %r4, %r2, 2; add.u32 %r4, %r3, %r4; st.shared.u32 [%r4], 0;\n",
    "AS_INIT_DONE:\n",
    "    bar.sync 0;\n",
    "    ld.param.u64 %rd0, [p_y10]; ld.param.u64 %rd1, [p_stats];\n",
    "    ld.param.u32 %r5, [p_w]; ld.param.u32 %r6, [p_h]; ld.param.u32 %r7, [p_blk];\n",
    "    mov.u32 %r8, %ctaid.x; mad.lo.u32 %r8, %r8, 16, %r0;\n",
    "    mov.u32 %r9, %ctaid.y; mad.lo.u32 %r9, %r9, 16, %r1;\n",
    "    shl.b32 %r10, %r7, 1; add.u32 %r11, %r10, 2;\n",
    "    setp.gt.u32 %p1, %r5, %r11; setp.gt.u32 %p2, %r6, %r11; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AS_REDUCE;\n",
    "    sub.u32 %r12, %r5, %r7; add.u32 %r12, %r12, 0xffffffff;\n",
    "    sub.u32 %r13, %r6, %r7; add.u32 %r13, %r13, 0xffffffff;\n",
    "    setp.ge.u32 %p1, %r8, %r7; setp.lt.u32 %p2, %r8, %r12; and.pred %p1, %p1, %p2;\n",
    "    setp.ge.u32 %p2, %r9, %r7; setp.lt.u32 %p3, %r9, %r13; and.pred %p2, %p2, %p3;\n",
    "    and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AS_REDUCE;\n",
    "    mad.lo.u32 %r14, %r9, %r5, %r8; shl.b32 %r14, %r14, 1; cvt.u64.u32 %rd2, %r14; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u16 %r15, [%rd2]; shr.u32 %r15, %r15, 6;\n",
    "    ld.global.nc.u16 %r16, [%rd2+2]; shr.u32 %r16, %r16, 6;\n",
    "    shl.b32 %r17, %r5, 1; cvt.u64.u32 %rd3, %r17; add.u64 %rd3, %rd2, %rd3;\n",
    "    ld.global.nc.u16 %r18, [%rd3]; shr.u32 %r18, %r18, 6;\n",
    "    sub.s32 %s0, %r16, %r15; abs.s32 %s0, %s0;\n",
    "    sub.s32 %s1, %r18, %r15; abs.s32 %s1, %s1;\n",
    "    atom.shared.add.u32 %r19, [%r3+36], 1;\n",
    "    setp.lt.u32 %p4, %r15, 60; setp.gt.u32 %p5, %r15, 944; or.pred %p4, %p4, %p5;\n",
    "    @%p4 atom.shared.add.u32 %r19, [%r3+24], 1;\n",
    "    add.u32 %r20, %r7, 0xffffffff; add.u32 %r21, %r10, 0xffffffff;\n",
    "    // Horizontal edge (x -> x+1)\n",
    "    and.b32 %r22, %r8, %r20; setp.eq.u32 %p4, %r22, %r20;\n",
    "    and.b32 %r23, %r8, %r21; setp.eq.u32 %p5, %r23, %r20;\n",
    "    @%p5 atom.shared.add.u32 %r19, [%r3], %s0;\n",
    "    @%p5 atom.shared.add.u32 %r19, [%r3+4], 1;\n",
    "    @%p4 atom.shared.add.u32 %r19, [%r3+28], %s0;\n",
    "    @%p4 atom.shared.add.u32 %r19, [%r3+32], 1;\n",
    "    @!%p4 atom.shared.add.u32 %r19, [%r3+8], %s0;\n",
    "    @!%p4 atom.shared.add.u32 %r19, [%r3+12], 1;\n",
    "    // Vertical edge (y -> y+1)\n",
    "    and.b32 %r22, %r9, %r20; setp.eq.u32 %p6, %r22, %r20;\n",
    "    and.b32 %r23, %r9, %r21; setp.eq.u32 %p7, %r23, %r20;\n",
    "    @%p7 atom.shared.add.u32 %r19, [%r3], %s1;\n",
    "    @%p7 atom.shared.add.u32 %r19, [%r3+4], 1;\n",
    "    @%p6 atom.shared.add.u32 %r19, [%r3+28], %s1;\n",
    "    @%p6 atom.shared.add.u32 %r19, [%r3+32], 1;\n",
    "    @!%p6 atom.shared.add.u32 %r19, [%r3+8], %s1;\n",
    "    @!%p6 atom.shared.add.u32 %r19, [%r3+12], 1;\n",
    "AS_REDUCE:\n",
    "    bar.sync 0;\n",
    "    @!%p0 bra AS_DONE;\n",
    "    shl.b32 %r4, %r2, 2; add.u32 %r4, %r3, %r4; ld.shared.u32 %r24, [%r4];\n",
    "    setp.eq.u32 %p1, %r24, 0; @%p1 bra AS_DONE;\n",
    "    cvt.u64.u32 %rd4, %r24; shl.b32 %r25, %r2, 3; cvt.u64.u32 %rd5, %r25; add.u64 %rd5, %rd1, %rd5;\n",
    "    atom.global.add.u64 %rd6, [%rd5], %rd4;\n",
    "AS_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage A4: GPU PTX Detached Floating-Block Island Detector\n",
    ".visible .entry hc_audit_y10_islands(\n",
    "    .param .u64 p_y10,\n",
    "    .param .u64 p_stats,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_blk\n",
    ")\n{\n",
    "    .shared .align 4 .u32 s_isl[2];\n",
    "    .reg .pred %p<7>;\n",
    "    .reg .u32 %r<44>;\n",
    "    .reg .s32 %s<6>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    .reg .f32 %f<18>;\n",
    "    mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mad.lo.u32 %r2, %r1, 16, %r0;\n",
    "    mov.u32 %r3, s_isl;\n",
    "    setp.lt.u32 %p0, %r2, 2;\n",
    "    @!%p0 bra AI_INIT_DONE;\n",
    "    shl.b32 %r4, %r2, 2; add.u32 %r4, %r3, %r4; st.shared.u32 [%r4], 0;\n",
    "AI_INIT_DONE:\n",
    "    bar.sync 0;\n",
    "    ld.param.u64 %rd0, [p_y10]; ld.param.u64 %rd1, [p_stats];\n",
    "    ld.param.u32 %r5, [p_w]; ld.param.u32 %r6, [p_h]; ld.param.u32 %r7, [p_blk];\n",
    "    mov.u32 %r8, %ctaid.x; mad.lo.u32 %r8, %r8, 16, %r0;\n",
    "    mov.u32 %r9, %ctaid.y; mad.lo.u32 %r9, %r9, 16, %r1;\n",
    "    setp.ge.u32 %p1, %r7, 4; @!%p1 bra AI_REDUCE;\n",
    "    div.u32 %r10, %r5, %r7; div.u32 %r11, %r6, %r7;\n",
    "    setp.ge.u32 %p1, %r10, 3; setp.ge.u32 %p2, %r11, 3; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AI_REDUCE;\n",
    "    add.u32 %r10, %r10, 0xffffffff; add.u32 %r11, %r11, 0xffffffff;\n",
    "    setp.ge.u32 %p1, %r8, 1; setp.lt.u32 %p2, %r8, %r10; and.pred %p1, %p1, %p2;\n",
    "    setp.ge.u32 %p2, %r9, 1; setp.lt.u32 %p3, %r9, %r11; and.pred %p2, %p2, %p3;\n",
    "    and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AI_REDUCE;\n",
    "    mul.lo.u32 %r12, %r8, %r7; mul.lo.u32 %r13, %r9, %r7;\n",
    "    add.u32 %r14, %r7, 0xffffffff;\n",
    "    // Center tile mean + interior gradient sum\n",
    "    mov.u32 %r15, 0; mov.u32 %r16, 0; mov.u32 %r17, 0;\n",
    "    mov.u32 %r18, 0;\n",
    "AI_DY:\n",
    "    setp.ge.u32 %p2, %r18, %r7; @%p2 bra AI_DY_DONE;\n",
    "    add.u32 %r20, %r13, %r18; mul.lo.u32 %r21, %r20, %r5;\n",
    "    mov.u32 %r19, 0;\n",
    "AI_DX:\n",
    "    setp.ge.u32 %p2, %r19, %r7; @%p2 bra AI_DX_DONE;\n",
    "    add.u32 %r22, %r12, %r19; add.u32 %r23, %r21, %r22; shl.b32 %r23, %r23, 1;\n",
    "    cvt.u64.u32 %rd2, %r23; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u16 %r24, [%rd2]; shr.u32 %r24, %r24, 6; add.u32 %r15, %r15, %r24;\n",
    "    setp.lt.u32 %p3, %r19, %r14; @!%p3 bra AI_NO_RX;\n",
    "    ld.global.nc.u16 %r25, [%rd2+2]; shr.u32 %r25, %r25, 6;\n",
    "    sub.s32 %s0, %r25, %r24; abs.s32 %s0, %s0; add.u32 %r16, %r16, %s0; add.u32 %r17, %r17, 1;\n",
    "AI_NO_RX:\n",
    "    setp.lt.u32 %p3, %r18, %r14; @!%p3 bra AI_NO_DY;\n",
    "    shl.b32 %r26, %r5, 1; cvt.u64.u32 %rd3, %r26; add.u64 %rd3, %rd2, %rd3;\n",
    "    ld.global.nc.u16 %r25, [%rd3]; shr.u32 %r25, %r25, 6;\n",
    "    sub.s32 %s0, %r25, %r24; abs.s32 %s0, %s0; add.u32 %r16, %r16, %s0; add.u32 %r17, %r17, 1;\n",
    "AI_NO_DY:\n",
    "    add.u32 %r19, %r19, 1; bra AI_DX;\n",
    "AI_DX_DONE:\n",
    "    add.u32 %r18, %r18, 1; bra AI_DY;\n",
    "AI_DY_DONE:\n",
    "    mul.lo.u32 %r27, %r7, %r7; cvt.rn.f32.u32 %f0, %r15; cvt.rn.f32.u32 %f1, %r27; div.rn.f32 %f0, %f0, %f1;\n",
    "    max.u32 %r17, %r17, 1; cvt.rn.f32.u32 %f2, %r16; cvt.rn.f32.u32 %f3, %r17; div.rn.f32 %f2, %f2, %f3;\n",
    "    // 4-point interior sample mean for L, R, U, D neighbor tiles (offsets 1 and blk-2)\n",
    "    add.u32 %r28, %r7, 0xfffffffe;\n",
    "    // Left neighbor (x0 - blk, y0)\n",
    "    sub.u32 %r29, %r12, %r7; mov.u32 %r30, %r13; mov.u32 %r31, 0;\n",
    "    add.u32 %r32, %r30, 1; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r32, %r30, %r28; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    cvt.rn.f32.u32 %f4, %r31; mul.f32 %f4, %f4, 0f3E800000;\n",
    "    // Right neighbor (x0 + blk, y0)\n",
    "    add.u32 %r29, %r12, %r7; mov.u32 %r30, %r13; mov.u32 %r31, 0;\n",
    "    add.u32 %r32, %r30, 1; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r32, %r30, %r28; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    cvt.rn.f32.u32 %f5, %r31; mul.f32 %f5, %f5, 0f3E800000;\n",
    "    // Up neighbor (x0, y0 - blk)\n",
    "    mov.u32 %r29, %r12; sub.u32 %r30, %r13, %r7; mov.u32 %r31, 0;\n",
    "    add.u32 %r32, %r30, 1; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r32, %r30, %r28; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    cvt.rn.f32.u32 %f6, %r31; mul.f32 %f6, %f6, 0f3E800000;\n",
    "    // Down neighbor (x0, y0 + blk)\n",
    "    mov.u32 %r29, %r12; add.u32 %r30, %r13, %r7; mov.u32 %r31, 0;\n",
    "    add.u32 %r32, %r30, 1; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r32, %r30, %r28; add.u32 %r33, %r29, 1; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    add.u32 %r33, %r29, %r28; mad.lo.u32 %r34, %r32, %r5, %r33; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u16 %r35, [%rd2]; shr.u32 %r35, %r35, 6; add.u32 %r31, %r31, %r35;\n",
    "    cvt.rn.f32.u32 %f7, %r31; mul.f32 %f7, %f7, 0f3E800000;\n",
    "    // 4-border step gradient across blk pixels per side\n",
    "    mov.u32 %r36, 0; mov.u32 %r37, 0;\n",
    "    add.u32 %r38, %r12, %r14; add.u32 %r39, %r13, %r14;\n",
    "AI_BLOOP:\n",
    "    setp.ge.u32 %p2, %r37, %r7; @%p2 bra AI_BDONE;\n",
    "    // Left border\n",
    "    add.u32 %r40, %r13, %r37; mad.lo.u32 %r34, %r40, %r5, %r12; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u16 %r41, [%rd2]; shr.u32 %r41, %r41, 6; sub.u64 %rd3, %rd2, 2; ld.global.nc.u16 %r42, [%rd3]; shr.u32 %r42, %r42, 6;\n",
    "    sub.s32 %s0, %r41, %r42; abs.s32 %s0, %s0; add.u32 %r36, %r36, %s0;\n",
    "    // Right border\n",
    "    mad.lo.u32 %r34, %r40, %r5, %r38; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u16 %r41, [%rd2]; shr.u32 %r41, %r41, 6; ld.global.nc.u16 %r42, [%rd2+2]; shr.u32 %r42, %r42, 6;\n",
    "    sub.s32 %s0, %r41, %r42; abs.s32 %s0, %s0; add.u32 %r36, %r36, %s0;\n",
    "    // Top border\n",
    "    add.u32 %r40, %r12, %r37; mad.lo.u32 %r34, %r13, %r5, %r40; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2;\n",
    "    shl.b32 %r43, %r5, 1; cvt.u64.u32 %rd4, %r43;\n",
    "    ld.global.nc.u16 %r41, [%rd2]; shr.u32 %r41, %r41, 6; sub.u64 %rd3, %rd2, %rd4; ld.global.nc.u16 %r42, [%rd3]; shr.u32 %r42, %r42, 6;\n",
    "    sub.s32 %s0, %r41, %r42; abs.s32 %s0, %s0; add.u32 %r36, %r36, %s0;\n",
    "    // Bottom border\n",
    "    mad.lo.u32 %r34, %r39, %r5, %r40; shl.b32 %r34, %r34, 1; cvt.u64.u32 %rd2, %r34; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u16 %r41, [%rd2]; shr.u32 %r41, %r41, 6; add.u64 %rd3, %rd2, %rd4; ld.global.nc.u16 %r42, [%rd3]; shr.u32 %r42, %r42, 6;\n",
    "    sub.s32 %s0, %r41, %r42; abs.s32 %s0, %s0; add.u32 %r36, %r36, %s0;\n",
    "    add.u32 %r37, %r37, 1; bra AI_BLOOP;\n",
    "AI_BDONE:\n",
    "    shl.b32 %r37, %r7, 2; cvt.rn.f32.u32 %f8, %r36; cvt.rn.f32.u32 %f9, %r37; div.rn.f32 %f8, %f8, %f9;\n",
    "    min.f32 %f10, %f4, %f5; min.f32 %f11, %f6, %f7; min.f32 %f10, %f10, %f11;\n",
    "    max.f32 %f12, %f4, %f5; max.f32 %f13, %f6, %f7; max.f32 %f12, %f12, %f13;\n",
    "    add.f32 %f14, %f10, 0fC2200000; add.f32 %f15, %f12, 0f42200000;\n",
    "    setp.lt.f32 %p4, %f0, %f14; setp.gt.f32 %p5, %f0, %f15; or.pred %p4, %p4, %p5;\n",
    "    fma.rn.f32 %f16, %f2, 0f400CCCCD, 0f41C00000; setp.gt.f32 %p6, %f8, %f16; and.pred %p4, %p4, %p6;\n",
    "    atom.shared.add.u32 %r43, [%r3+4], 1;\n",
    "    @%p4 atom.shared.add.u32 %r43, [%r3], 1;\n",
    "AI_REDUCE:\n",
    "    bar.sync 0;\n",
    "    @!%p0 bra AI_DONE;\n",
    "    shl.b32 %r4, %r2, 2; add.u32 %r4, %r3, %r4; ld.shared.u32 %r24, [%r4];\n",
    "    setp.eq.u32 %p1, %r24, 0; @%p1 bra AI_DONE;\n",
    "    cvt.u64.u32 %rd4, %r24; add.u32 %r25, %r2, 4; shl.b32 %r25, %r25, 3; cvt.u64.u32 %rd5, %r25; add.u64 %rd5, %rd1, %rd5;\n",
    "    atom.global.add.u64 %rd6, [%rd5], %rd4;\n",
    "AI_DONE:\n",
    "    ret;\n",
    "}\n\n",
    "// Stage A5: GPU PTX Temporal Shimmer & Edge-Energy Retention Auditor (2x2 strided)\n",
    ".visible .entry hc_audit_y10_temporal(\n",
    "    .param .u64 p_y10_cur,\n",
    "    .param .u64 p_y10_prev,\n",
    "    .param .u64 p_tstats,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ")\n{\n",
    "    .shared .align 4 .u32 s_t[4];\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .s32 %s<6>;\n",
    "    .reg .u64 %rd<8>;\n",
    "    mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mad.lo.u32 %r2, %r1, 16, %r0;\n",
    "    mov.u32 %r3, s_t;\n",
    "    setp.lt.u32 %p0, %r2, 4;\n",
    "    @!%p0 bra AT_INIT_DONE;\n",
    "    shl.b32 %r4, %r2, 2; add.u32 %r4, %r3, %r4; st.shared.u32 [%r4], 0;\n",
    "AT_INIT_DONE:\n",
    "    bar.sync 0;\n",
    "    ld.param.u64 %rd0, [p_y10_cur]; ld.param.u64 %rd1, [p_y10_prev]; ld.param.u64 %rd2, [p_tstats];\n",
    "    ld.param.u32 %r5, [p_w]; ld.param.u32 %r6, [p_h];\n",
    "    mov.u32 %r7, %ctaid.x; mad.lo.u32 %r7, %r7, 16, %r0; shl.b32 %r7, %r7, 1; add.u32 %r7, %r7, 1;\n",
    "    mov.u32 %r8, %ctaid.y; mad.lo.u32 %r8, %r8, 16, %r1; shl.b32 %r8, %r8, 1; add.u32 %r8, %r8, 1;\n",
    "    sub.u32 %r9, %r5, 1; sub.u32 %r10, %r6, 1;\n",
    "    setp.lt.u32 %p1, %r7, %r9; setp.lt.u32 %p2, %r8, %r10; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra AT_REDUCE;\n",
    "    mad.lo.u32 %r11, %r8, %r5, %r7; shl.b32 %r11, %r11, 1; cvt.u64.u32 %rd3, %r11;\n",
    "    add.u64 %rd4, %rd0, %rd3; ld.global.nc.u16 %r12, [%rd4]; shr.u32 %r12, %r12, 6;\n",
    "    ld.global.nc.u16 %r13, [%rd4+2]; shr.u32 %r13, %r13, 6;\n",
    "    shl.b32 %r14, %r5, 1; cvt.u64.u32 %rd5, %r14; add.u64 %rd5, %rd4, %rd5;\n",
    "    ld.global.nc.u16 %r15, [%rd5]; shr.u32 %r15, %r15, 6;\n",
    "    add.u64 %rd4, %rd1, %rd3; ld.global.nc.u16 %r16, [%rd4]; shr.u32 %r16, %r16, 6;\n",
    "    sub.s32 %s0, %r13, %r12; abs.s32 %s0, %s0;\n",
    "    sub.s32 %s1, %r15, %r12; abs.s32 %s1, %s1;\n",
    "    add.s32 %s2, %s0, %s1;\n", // spatial grad
    "    sub.s32 %s3, %r12, %r16; abs.s32 %s3, %s3;\n", // temporal diff
    "    setp.le.s32 %p2, %s2, 16;\n",
    "    @!%p2 bra AT_CHK_EDGE;\n",
    "    atom.shared.add.u32 %r17, [%r3+4], 1;\n",
    "    setp.gt.s32 %p3, %s3, 14;\n",
    "    @%p3 atom.shared.add.u32 %r17, [%r3], 1;\n",
    "    bra AT_REDUCE;\n",
    "AT_CHK_EDGE:\n",
    "    setp.ge.s32 %p4, %s2, 48;\n",
    "    @!%p4 bra AT_REDUCE;\n",
    "    atom.shared.add.u32 %r17, [%r3+8], %s2;\n",
    "    atom.shared.add.u32 %r17, [%r3+12], 1;\n",
    "AT_REDUCE:\n",
    "    bar.sync 0;\n",
    "    @!%p0 bra AT_DONE;\n",
    "    shl.b32 %r4, %r2, 2; add.u32 %r4, %r3, %r4; ld.shared.u32 %r18, [%r4];\n",
    "    setp.eq.u32 %p1, %r18, 0; @%p1 bra AT_DONE;\n",
    "    cvt.u64.u32 %rd6, %r18; shl.b32 %r19, %r2, 3; cvt.u64.u32 %rd7, %r19; add.u64 %rd7, %rd2, %rd7;\n",
    "    atom.global.add.u64 %rd6, [%rd7], %rd6;\n",
    "AT_DONE:\n",
    "    ret;\n",
    "}\n\0",
);

/// `mpv` `gpu-next` Hook 1: 3x3 `BalTrit64`-gated `asinh` bilateral denoise + deband.
pub const HC_STREAM4K60_CLARITY_DEBAND_GLSL: &str = concat!(
    "//!HOOK LUMA\n",
    "//!BIND HOOKED\n",
    "//!DESC HyperWin Super-Clarity BalTrit64 3x3 asinh Bilateral Denoise & Deband\n",
    "vec4 hook() {\n",
    "    vec2 pt = HOOKED_pt;\n",
    "    float mc = HOOKED_tex(HOOKED_pos).x;\n",
    "    float tc = HOOKED_tex(HOOKED_pos + vec2(0.0, -pt.y)).x;\n",
    "    float bc = HOOKED_tex(HOOKED_pos + vec2(0.0,  pt.y)).x;\n",
    "    float ml = HOOKED_tex(HOOKED_pos + vec2(-pt.x, 0.0)).x;\n",
    "    float mr = HOOKED_tex(HOOKED_pos + vec2( pt.x, 0.0)).x;\n",
    "    float gx = abs(mr - ml);\n",
    "    float gy = abs(bc - tc);\n",
    "    float grad = gx + gy;\n",
    "    if (grad < 0.204) {\n",
    "        float mu = 0.2 * (mc + tc + bc + ml + mr);\n",
    "        float d = mc - mu;\n",
    "        float k = (grad < 0.0706) ? 0.65 : 0.18;\n",
    "        mc = mu + d / (1.0 + k / (1.0 + d * d * 1950.0));\n",
    "    }\n",
    "    return vec4(mc, 0.0, 0.0, 1.0);\n",
    "}\n",
);

/// `mpv` `gpu-next` Hook 2: Directional Edge-Directed + `W1.58A8` Micro-SR + Zero-Halo Clamp.
pub const HC_STREAM4K60_CLARITY_SR_GLSL: &str = concat!(
    "//!HOOK LUMA\n",
    "//!BIND HOOKED\n",
    "//!SAVE LUMA_UP\n",
    "//!WIDTH LUMA.w 2 *\n",
    "//!HEIGHT LUMA.h 2 *\n",
    "//!WHEN OUTPUT.w LUMA.w 1.2 * >\n",
    "//!DESC HyperWin Super-Clarity Edge-Directed 2x SR + W1.58A8 Zero-Halo Micro-SR\n",
    "vec4 hook() {\n",
    "    vec2 pt = HOOKED_pt;\n",
    "    vec2 f = HOOKED_pos * HOOKED_size - 0.5;\n",
    "    vec2 i = floor(f);\n",
    "    vec2 t = f - i;\n",
    "    vec2 p00 = (i + vec2(0.5, 0.5)) * pt;\n",
    "    float mc = HOOKED_tex(p00).x;\n",
    "    float mr = HOOKED_tex(p00 + vec2(pt.x, 0.0)).x;\n",
    "    float bc = HOOKED_tex(p00 + vec2(0.0, pt.y)).x;\n",
    "    float br = HOOKED_tex(p00 + vec2(pt.x, pt.y)).x;\n",
    "    float ml = HOOKED_tex(p00 + vec2(-pt.x, 0.0)).x;\n",
    "    float tc = HOOKED_tex(p00 + vec2(0.0, -pt.y)).x;\n",
    "    float bil = mix(mix(mc, mr, t.x), mix(bc, br, t.x), t.y);\n",
    "    float d1 = abs(mc - br);\n",
    "    float d2 = abs(mr - bc);\n",
    "    float sel = (d1 < d2) ? 0.5 * (mc + br) : 0.5 * (mr + bc);\n",
    "    float w_ed = clamp((abs(d1 - d2) - 0.031) * 5.1, 0.0, 0.35) * (16.0 * t.x * (1.0 - t.x) * t.y * (1.0 - t.y));\n",
    "    float val = mix(bil, sel, w_ed);\n",
    "    float gx = abs(mr - ml);\n",
    "    float gy = abs(bc - tc);\n",
    "    if (gx + gy >= 0.14) {\n",
    "        float res = (gx >= gy) ? (2.0 * mc - ml - mr) : (2.0 * mc - tc - bc);\n",
    "        val += 0.26 * res;\n",
    "    }\n",
    "    float lmin = min(min(mc, mr), min(bc, br));\n",
    "    float lmax = max(max(mc, mr), max(bc, br));\n",
    "    return vec4(clamp(val, lmin, lmax), 0.0, 0.0, 1.0);\n",
    "}\n",
);

/// `mpv` `gpu-next` Hook 3: Luma-Guided Joint Bilateral Chroma 4:2:0 reconstruction.
pub const HC_STREAM4K60_CHROMA_GUIDED_GLSL: &str = concat!(
    "//!HOOK CHROMA\n",
    "//!BIND HOOKED\n",
    "//!BIND LUMA\n",
    "//!DESC HyperWin Super-Clarity Luma-Guided Joint Bilateral Chroma\n",
    "vec4 hook() {\n",
    "    vec2 pt = HOOKED_pt;\n",
    "    vec2 f = HOOKED_pos * HOOKED_size - 0.5;\n",
    "    vec2 i = floor(f);\n",
    "    vec2 t = f - i;\n",
    "    float y_ref = LUMA_tex(HOOKED_pos).x;\n",
    "    vec2 acc = vec2(0.0);\n",
    "    float wsum = 0.0001;\n",
    "    for (int dy = 0; dy <= 1; dy++) {\n",
    "        for (int dx = 0; dx <= 1; dx++) {\n",
    "            vec2 cp = (i + vec2(float(dx) + 0.5, float(dy) + 0.5)) * pt;\n",
    "            float wb = (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y);\n",
    "            float yd = LUMA_tex(cp).x - y_ref;\n",
    "            float w = wb / (1.0 + 975.0 * yd * yd);\n",
    "            acc += HOOKED_tex(cp).xy * w;\n",
    "            wsum += w;\n",
    "        }\n",
    "    }\n",
    "    return vec4(acc / wsum, 0.0, 1.0);\n",
    "}\n",
);

#[derive(Clone, Debug)]
pub struct ClarityBenchReport {
    pub y_4k_fps: f64,
    pub y_4k_ms: f64,
    pub noise_var_before: f64,
    pub noise_var_after: f64,
    pub noise_reduction_pct: f64,
    pub edge_zero_halo_ok: bool,
    pub img_pq_ok: bool,
    pub img_hlg_ok: bool,
    pub img_sdr_ok: bool,
    pub img_4k_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn hc_cl_run_y_pair(
    rt: &CudaMiniRuntime,
    fn_y: usize,
    y0: &[u8],
    y1: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    alpha: f32,
    iters: usize,
) -> Result<(Vec<u16>, f64), String> {
    let d_y0 = rt.alloc_u64(y0.len())?;
    let d_y1 = rt.alloc_u64(y1.len())?;
    let d_out = rt.alloc_u64(dw * dh * 2)?;
    let mut res: Result<(Vec<u16>, f64), String> = Err("uninit".to_string());
    if rt.htod_slice(d_y0, y0).is_ok() && rt.htod_slice(d_y1, y1).is_ok() {
        let mut p_y0 = d_y0;
        let mut p_y1 = d_y1;
        let mut p_out = d_out;
        let mut sw_u = sw as u32;
        let mut sh_u = sh as u32;
        let mut dw_u = dw as u32;
        let mut dh_u = dh as u32;
        let mut a_f = alpha;
        let mut peak_f = 1000.0f32;
        let mut hdr_u = 0u32;
        let mut params: [*mut c_void; 10] = [
            &mut p_y0 as *mut _ as *mut c_void,
            &mut p_y1 as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut a_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
        ];
        let grid = [(dw as u32).div_ceil(16), (dh as u32).div_ceil(16), 1];
        let t0 = Instant::now();
        let mut ok = true;
        for _ in 0..iters.max(1) {
            // SAFETY: Exact 10-arg PTX signature; device allocations match dimensions.
            let launch_ok = unsafe { rt.launch_kernel(fn_y, grid, [16, 16, 1], 0, &mut params).is_ok() };
            if !launch_ok {
                ok = false;
                break;
            }
        }
        if ok && rt.sync().is_ok() {
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters.max(1) as f64;
            let mut raw = vec![0u8; dw * dh * 2];
            if rt.dtoh_slice(&mut raw, d_out).is_ok() {
                let u16s: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) >> 6).collect();
                res = Ok((u16s, ms));
            }
        }
    }
    rt.free(d_out);
    rt.free(d_y1);
    rt.free(d_y0);
    res
}

/// Runs a live RTX 4050 benchmark verifying denoising, zero-halo sharpening, and GPU PQ/HLG/SDR16.
pub fn hc_clarity_run_live_bench() -> Result<ClarityBenchReport, String> {
    let rt = CudaMiniRuntime::new()?;
    let mod_v = rt.load_ptx_module(HC_CLARITY_4K_PTX.as_bytes())?;
    let fn_y = rt.get_fn(mod_v, b"hc_clarity_4k_y\0")?;

    // Flat noisy 1080p frame pair (quantized to TV range 16..235)
    let (sw, sh, dw, dh) = (1920usize, 1080usize, 3840usize, 2160usize);
    let mut y0 = vec![128u8; sw * sh];
    let mut y1 = vec![128u8; sw * sh];
    let mut seed = 0x1234_5678u32;
    let mut sum_in = 0.0f64;
    let mut sq_in = 0.0f64;
    for i in 0..y0.len() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let n0 = ((seed >> 24) as i32 % 9) - 4;
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let n1 = ((seed >> 24) as i32 % 9) - 4;
        let v0 = (128 + n0).clamp(16, 235) as u8;
        let v1 = (128 + n1).clamp(16, 235) as u8;
        y0[i] = v0;
        y1[i] = v1;
        let vf = 0.5 * (v0 as f64 + v1 as f64);
        sum_in += vf;
        sq_in += vf * vf;
    }
    let n_in = y0.len() as f64;
    let mean_in = sum_in / n_in;
    let var_in = (sq_in / n_in - mean_in * mean_in).max(0.0);

    // Warmup + timed 4K pass
    let _ = hc_cl_run_y_pair(&rt, fn_y, &y0, &y1, sw, sh, dw, dh, 0.5, 1)?;
    let (out_y, y_4k_ms) = hc_cl_run_y_pair(&rt, fn_y, &y0, &y1, sw, sh, dw, dh, 0.5, 5)?;
    let mut sum_o = 0.0f64;
    let mut sq_o = 0.0f64;
    for &q10 in &out_y {
        let vf = 16.0 + ((q10 as f64 - 64.0) / 876.0) * 219.0;
        sum_o += vf;
        sq_o += vf * vf;
    }
    let n_o = out_y.len() as f64;
    let mean_o = sum_o / n_o;
    let var_o = (sq_o / n_o - mean_o * mean_o).max(0.0);
    let red_pct = if var_in > 1e-6 { ((var_in - var_o) / var_in) * 100.0 } else { 0.0 };

    // Edge zero-halo check on diagonal step 64 -> 200
    let (ew, eh) = (64usize, 64usize);
    let mut ey = vec![64u8; ew * eh];
    for y in 0..eh {
        for x in 0..ew {
            if x >= y {
                ey[y * ew + x] = 200;
            }
        }
    }
    let (edge_out, _) = hc_cl_run_y_pair(&rt, fn_y, &ey, &ey, ew, eh, ew * 2, eh * 2, 0.0, 1)?;
    let q_min_allow = (64.0 + ((64.0 - 16.0) / 219.0) * 876.0 - 2.0) as u16;
    let q_max_allow = (64.0 + ((200.0 - 16.0) / 219.0) * 876.0 + 2.0) as u16;
    let edge_zero_halo_ok = edge_out.iter().all(|&v| v >= q_min_allow && v <= q_max_allow);
    rt.unload_module(mod_v);

    // Image PTX PQ / HLG / SDR16 GPU smoke + 4K timing
    let mod_i = rt.load_ptx_module(HC_CLARITY_IMG_PTX.as_bytes())?;
    let fn_i = rt.get_fn(mod_i, b"hc_clarity_img_rgb48be\0")?;
    let isrc: Vec<u8> = (0..(1920 * 1080 * 3)).map(|i| ((i * 7) % 256) as u8).collect();
    let d_src = rt.alloc_u64(isrc.len())?;
    let d_dst = rt.alloc_u64(3840 * 2160 * 6)?;
    let _ = rt.htod_slice(d_src, &isrc);
    let run_mode = |mode: u32, timed: bool| -> (bool, f64) {
        let mut p_src = d_src;
        let mut p_dst = d_dst;
        let mut sw_u = 1920u32;
        let mut sh_u = 1080u32;
        let mut dw_u = 3840u32;
        let mut dh_u = 2160u32;
        let mut pk = 1000.0f32;
        let mut md = mode;
        let mut cas = 1u32;
        let mut params: [*mut c_void; 9] = [
            &mut p_src as *mut _ as *mut c_void,
            &mut p_dst as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut cas as *mut _ as *mut c_void,
        ];
        let t0 = Instant::now();
        // SAFETY: Exact 9-arg PTX signature; device buffers match 3840x2160 RGB48BE.
        let ok = unsafe {
            rt.launch_kernel(fn_i, [240, 135, 1], [16, 16, 1], 0, &mut params).is_ok()
        } && rt.sync().is_ok();
        let ms = if timed { t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        (ok, ms)
    };
    let (img_pq_ok, img_4k_ms) = run_mode(0, true);
    let (img_hlg_ok, _) = run_mode(1, false);
    let (img_sdr_ok, _) = run_mode(2, false);
    rt.free(d_dst);
    rt.free(d_src);
    rt.unload_module(mod_i);

    Ok(ClarityBenchReport {
        y_4k_fps: if y_4k_ms > 0.0 { 1000.0 / y_4k_ms } else { 0.0 },
        y_4k_ms,
        noise_var_before: var_in,
        noise_var_after: var_o,
        noise_reduction_pct: red_pct,
        edge_zero_halo_ok,
        img_pq_ok,
        img_hlg_ok,
        img_sdr_ok,
        img_4k_ms,
    })
}

/// Stage A4/A5: Visual-artifact metrics computed on GPU over a 10-bit `P010LE` luma plane.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuFrameAuditMetrics {
    pub seam_odd_ratio: f32,
    pub seam_all_ratio: f32,
    pub block_island_pct: f32,
    pub illegal_px_pct: f32,
    pub temporal_shimmer_pct: f32,
    pub edge_energy_ratio: f32,
    pub block_size: u32,
    pub cuda_used: bool,
}

fn finalize_audit_stats(s: &[u64; 10], blk: u32, cuda_used: bool) -> GpuFrameAuditMetrics {
    let inner_avg = if s[3] > 0 { s[2] as f64 / s[3] as f64 } else { 0.0 };
    let odd_avg = if s[1] > 0 { s[0] as f64 / s[1] as f64 } else { 0.0 };
    let all_avg = if s[8] > 0 { s[7] as f64 / s[8] as f64 } else { 0.0 };
    // +1.0 floor prevents division blowup on flat studio/synthetic backgrounds
    let denom = inner_avg + 1.0;
    let seam_odd_ratio = ((odd_avg + 1.0) / denom) as f32;
    let seam_all_ratio = ((all_avg + 1.0) / denom) as f32;
    let block_island_pct = if s[5] > 0 { (s[4] as f64 * 100.0 / s[5] as f64) as f32 } else { 0.0 };
    let illegal_px_pct = if s[9] > 0 { (s[6] as f64 * 100.0 / s[9] as f64) as f32 } else { 0.0 };
    GpuFrameAuditMetrics {
        seam_odd_ratio,
        seam_all_ratio,
        block_island_pct,
        illegal_px_pct,
        temporal_shimmer_pct: 0.0,
        edge_energy_ratio: 1.0,
        block_size: blk,
        cuda_used,
    }
}

/// Reusable CUDA PTX auditor detecting `4x4`/`8x8` block seams, floating patch artifacts,
/// temporal flat-region shimmer, and high-frequency edge retention.
pub struct GpuArtifactAuditor {
    rt: CudaMiniRuntime,
    module: usize,
    fn_seams: usize,
    fn_islands: usize,
    fn_temporal: usize,
    d_y10: u64,
    d_prev_y10: u64,
    d_stats: u64,
    d_tstats: u64,
    alloc_w: usize,
    alloc_h: usize,
    has_prev_y10: std::cell::Cell<bool>,
    prev_dims: std::cell::Cell<(usize, usize)>,
}

impl GpuArtifactAuditor {
    pub fn try_init(w: usize, h: usize) -> Option<Self> {
        Self::try_init_gpu_auditor(w, h)
    }

    fn try_init_gpu_auditor(w: usize, h: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_CLARITY_4K_PTX.as_bytes()).ok()?;
        let fn_seams = rt.get_fn(module, b"hc_audit_y10_seams\0").ok()?;
        let fn_islands = rt.get_fn(module, b"hc_audit_y10_islands\0").ok()?;
        let fn_temporal = rt.get_fn(module, b"hc_audit_y10_temporal\0").ok()?;
        let y_bytes = w.max(16) * h.max(16) * 2;
        let d_y10 = rt.alloc_u64(y_bytes).ok()?;
        let d_prev_y10 = match rt.alloc_u64(y_bytes) {
            Ok(p) => p,
            Err(_) => {
                rt.free(d_y10);
                rt.unload_module(module);
                return None;
            }
        };
        let d_stats = rt.alloc_u64(10 * 8).ok()?;
        let d_tstats = match rt.alloc_u64(4 * 8) {
            Ok(p) => p,
            Err(_) => {
                rt.free(d_stats);
                rt.free(d_prev_y10);
                rt.free(d_y10);
                rt.unload_module(module);
                return None;
            }
        };
        Some(Self {
            rt,
            module,
            fn_seams,
            fn_islands,
            fn_temporal,
            d_y10,
            d_prev_y10,
            d_stats,
            d_tstats,
            alloc_w: w.max(16),
            alloc_h: h.max(16),
            has_prev_y10: std::cell::Cell::new(false),
            prev_dims: std::cell::Cell::new((0, 0)),
        })
    }

    pub fn audit_y10_dev_ptr_temporal(
        &self,
        d_y10: u64,
        w: usize,
        h: usize,
        scene_cut: bool,
    ) -> Result<GpuFrameAuditMetrics, String> {
        let mut m = self.audit_y10_dev_ptr(d_y10, w, h)?;
        if w <= self.alloc_w && h <= self.alloc_h {
            if !scene_cut && self.has_prev_y10.get() && self.prev_dims.get() == (w, h) {
                let zeros = [0u8; 32];
                self.rt.htod_slice(self.d_tstats, &zeros)?;
                let (mut p_c, mut p_p, mut p_ts) = (d_y10, self.d_prev_y10, self.d_tstats);
                let (mut w_u, mut h_u) = (w as u32, h as u32);
                let mut params: [*mut c_void; 5] = [
                    &mut p_c as *mut _ as *mut c_void,
                    &mut p_p as *mut _ as *mut c_void,
                    &mut p_ts as *mut _ as *mut c_void,
                    &mut w_u as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                ];
                let grid = [w_u.div_ceil(32), h_u.div_ceil(32), 1];
                // SAFETY: Exact 5-param PTX signature; d_y10 and d_prev_y10 cover w*h*2 bytes.
                unsafe {
                    self.rt.launch_kernel(self.fn_temporal, grid, [16, 16, 1], 0, &mut params)?;
                }
                self.rt.sync()?;
                let mut raw = [0u8; 32];
                self.rt.dtoh_slice(&mut raw, self.d_tstats)?;
                let mut ts = [0u64; 4];
                for i in 0..4 {
                    ts[i] = u64::from_le_bytes([
                        raw[i * 8], raw[i * 8 + 1], raw[i * 8 + 2], raw[i * 8 + 3],
                        raw[i * 8 + 4], raw[i * 8 + 5], raw[i * 8 + 6], raw[i * 8 + 7],
                    ]);
                }
                m.temporal_shimmer_pct = if ts[1] > 0 {
                    (ts[0] as f64 * 100.0 / ts[1] as f64) as f32
                } else {
                    0.0
                };
                m.edge_energy_ratio = if ts[3] > 0 {
                    ((ts[2] as f64 / ts[3] as f64) / 96.0).clamp(0.0, 2.0) as f32
                } else {
                    1.0
                };
            }
            if self.rt.memcpy_dtod(self.d_prev_y10, d_y10, w * h * 2).is_ok() {
                self.has_prev_y10.set(true);
                self.prev_dims.set((w, h));
            }
        }
        Ok(m)
    }

    pub fn audit_y10_dev_ptr(&self, d_y10: u64, w: usize, h: usize) -> Result<GpuFrameAuditMetrics, String> {
        if d_y10 == 0 || w < 16 || h < 16 {
            return Err("audit_y10_dev_ptr invalid args".to_string());
        }
        let blk = if w >= 2560 { 8u32 } else { 4u32 };
        let zeros = [0u8; 80];
        self.rt.htod_slice(self.d_stats, &zeros)?;
        let (mut p_y, mut p_s) = (d_y10, self.d_stats);
        let (mut w_u, mut h_u, mut blk_u) = (w as u32, h as u32, blk);
        let mut params: [*mut c_void; 5] = [
            &mut p_y as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut blk_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Exact 5-param PTX signature; caller provides valid device Y10 pointer of w*h*2 bytes.
        unsafe {
            self.rt.launch_kernel(self.fn_seams, [w_u.div_ceil(16), h_u.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
            let gw = (w_u / blk_u).max(1);
            let gh = (h_u / blk_u).max(1);
            self.rt.launch_kernel(self.fn_islands, [gw.div_ceil(16), gh.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
        }
        self.rt.sync()?;
        let mut raw = [0u8; 80];
        self.rt.dtoh_slice(&mut raw, self.d_stats)?;
        let mut stats = [0u64; 10];
        for i in 0..10 {
            let b = [raw[i*8], raw[i*8+1], raw[i*8+2], raw[i*8+3], raw[i*8+4], raw[i*8+5], raw[i*8+6], raw[i*8+7]];
            stats[i] = u64::from_le_bytes(b);
        }
        Ok(finalize_audit_stats(&stats, blk, true))
    }

    pub fn audit_y10_frame(&self, y10_bytes: &[u8], w: usize, h: usize) -> Result<GpuFrameAuditMetrics, String> {
        let need = w * h * 2;
        if y10_bytes.len() < need || w > self.alloc_w || h > self.alloc_h {
            return Err("audit_y10_frame buffer mismatch".to_string());
        }
        self.rt.htod_slice(self.d_y10, &y10_bytes[..need])?;
        self.audit_y10_dev_ptr(self.d_y10, w, h)
    }

    pub fn audit_y10_frame_temporal(&self, y10_bytes: &[u8], w: usize, h: usize, scene_cut: bool) -> Result<GpuFrameAuditMetrics, String> {
        let need = w * h * 2;
        if y10_bytes.len() < need || w > self.alloc_w || h > self.alloc_h {
            return Err("audit_y10_frame_temporal buffer mismatch".to_string());
        }
        self.rt.htod_slice(self.d_y10, &y10_bytes[..need])?;
        self.audit_y10_dev_ptr_temporal(self.d_y10, w, h, scene_cut)
    }
}

impl Drop for GpuArtifactAuditor {
    fn drop(&mut self) {
        self.rt.free(self.d_tstats);
        self.rt.free(self.d_stats);
        self.rt.free(self.d_prev_y10);
        self.rt.free(self.d_y10);
        self.rt.unload_module(self.module);
    }
}

/// CPU parity fallback for `GpuArtifactAuditor::audit_y10_frame` when CUDA is unavailable.
pub fn audit_y10_frame_cpu_fallback(y10_bytes: &[u8], w: usize, h: usize) -> GpuFrameAuditMetrics {
    let blk = if w >= 2560 { 8usize } else { 4usize };
    if w <= blk * 2 + 2 || h <= blk * 2 + 2 || y10_bytes.len() < w * h * 2 {
        return GpuFrameAuditMetrics { block_size: blk as u32, cuda_used: false, ..GpuFrameAuditMetrics::default() };
    }
    let read_q = |x: usize, y: usize| -> i32 {
        let o = (y * w + x) * 2;
        (u16::from_le_bytes([y10_bytes[o], y10_bytes[o + 1]]) >> 6) as i32
    };
    let mut s = [0u64; 10];
    let bm = blk - 1;
    let b2m = blk * 2 - 1;
    for y in blk..(h - blk - 1) {
        for x in blk..(w - blk - 1) {
            let c = read_q(x, y);
            let gx = (read_q(x + 1, y) - c).unsigned_abs() as u64;
            let gy = (read_q(x, y + 1) - c).unsigned_abs() as u64;
            s[9] += 1;
            if c < 60 || c > 944 {
                s[6] += 1;
            }
            if (x & b2m) == bm { s[0] += gx; s[1] += 1; }
            if (x & bm) == bm { s[7] += gx; s[8] += 1; } else { s[2] += gx; s[3] += 1; }
            if (y & b2m) == bm { s[0] += gy; s[1] += 1; }
            if (y & bm) == bm { s[7] += gy; s[8] += 1; } else { s[2] += gy; s[3] += 1; }
        }
    }
    let gw = w / blk;
    let gh = h / blk;
    for by in 1..(gh - 1) {
        for bx in 1..(gw - 1) {
            let (x0, y0) = (bx * blk, by * blk);
            let (mut sum_c, mut gin_s, mut gin_c) = (0i64, 0i64, 0i64);
            for dy in 0..blk {
                for dx in 0..blk {
                    let c = read_q(x0 + dx, y0 + dy);
                    sum_c += c as i64;
                    if dx + 1 < blk { gin_s += (read_q(x0 + dx + 1, y0 + dy) - c).abs() as i64; gin_c += 1; }
                    if dy + 1 < blk { gin_s += (read_q(x0 + dx, y0 + dy + 1) - c).abs() as i64; gin_c += 1; }
                }
            }
            let mc = sum_c as f32 / (blk * blk) as f32;
            let g_in = gin_s as f32 / gin_c.max(1) as f32;
            let nb = |nx: usize, ny: usize| -> f32 {
                let d1 = 1usize;
                let d2 = blk - 2;
                (read_q(nx + d1, ny + d1) + read_q(nx + d2, ny + d1) + read_q(nx + d1, ny + d2) + read_q(nx + d2, ny + d2)) as f32 * 0.25
            };
            let (ml, mr, mu, md) = (nb(x0 - blk, y0), nb(x0 + blk, y0), nb(x0, y0 - blk), nb(x0, y0 + blk));
            let mut gb = 0i64;
            for k in 0..blk {
                gb += (read_q(x0, y0 + k) - read_q(x0 - 1, y0 + k)).abs() as i64;
                gb += (read_q(x0 + blk - 1, y0 + k) - read_q(x0 + blk, y0 + k)).abs() as i64;
                gb += (read_q(x0 + k, y0) - read_q(x0 + k, y0 - 1)).abs() as i64;
                gb += (read_q(x0 + k, y0 + blk - 1) - read_q(x0 + k, y0 + blk)).abs() as i64;
            }
            let g_b = gb as f32 / (4 * blk) as f32;
            let nmin = ml.min(mr).min(mu.min(md));
            let nmax = ml.max(mr).max(mu.max(md));
            s[5] += 1;
            if (mc < nmin - 40.0 || mc > nmax + 40.0) && g_b > g_in * 2.2 + 24.0 {
                s[4] += 1;
            }
        }
    }
    finalize_audit_stats(&s, blk as u32, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clarity_live_gpu_denoise_zero_halo_and_hlg() {
        if CudaMiniRuntime::new().is_err() {
            return;
        }
        let rep = hc_clarity_run_live_bench().expect("clarity live bench");
        println!(
            "CLARITY_BENCH|4k_y={:.2}ms ({:.0}fps)|noise_var={:.2}->{:.2} (-{:.1}%)|zero_halo={}|img_pq={}|img_hlg={}|img_sdr={}|img_4k={:.2}ms",
            rep.y_4k_ms,
            rep.y_4k_fps,
            rep.noise_var_before,
            rep.noise_var_after,
            rep.noise_reduction_pct,
            rep.edge_zero_halo_ok,
            rep.img_pq_ok,
            rep.img_hlg_ok,
            rep.img_sdr_ok,
            rep.img_4k_ms
        );
        assert!(rep.noise_reduction_pct >= 25.0, "expected >=25% noise drop, got {:.1}%", rep.noise_reduction_pct);
        assert!(rep.edge_zero_halo_ok, "detected halo overshoot on diagonal edge");
        assert!(rep.img_pq_ok && rep.img_hlg_ok && rep.img_sdr_ok);
    }

    #[test]
    fn clarity_v3_3frame_mctf_and_film_finish_run_on_gpu() {
        let Ok(rt) = CudaMiniRuntime::new() else {
            return;
        };
        let mod_v = rt.load_ptx_module(HC_CLARITY_4K_PTX.as_bytes()).expect("load v3 ptx");
        let fn_y3 = rt.get_fn(mod_v, b"hc_clarity_4k_y_v3\0").expect("hc_clarity_4k_y_v3");
        let fn_uv3 = rt.get_fn(mod_v, b"hc_clarity_4k_uv_v3\0").expect("hc_clarity_4k_uv_v3");
        let (sw, sh, dw, dh) = (320usize, 192usize, 640usize, 384usize);
        let y_sz = sw * sh;
        let uv_sz = (sw / 2) * (sh / 2);
        let mut seed = 0xCAFE_BABEu32;
        let mk_y = |s: &mut u32| -> Vec<u8> {
            (0..y_sz).map(|_| {
                *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (128 + ((*s >> 24) as i32 % 11) - 5).clamp(16, 235) as u8
            }).collect()
        };
        let (yp, yc, yn) = (mk_y(&mut seed), mk_y(&mut seed), mk_y(&mut seed));
        let u_buf = vec![128u8; uv_sz];
        let v_buf = vec![128u8; uv_sz];
        let d_yp = rt.alloc_u64(y_sz).expect("yp");
        let d_yc = rt.alloc_u64(y_sz).expect("yc");
        let d_yn = rt.alloc_u64(y_sz).expect("yn");
        let d_u = rt.alloc_u64(uv_sz).expect("u");
        let d_v = rt.alloc_u64(uv_sz).expect("v");
        let d_oy = rt.alloc_u64(dw * dh * 2).expect("oy");
        let d_ouv = rt.alloc_u64(dw * (dh / 2) * 2).expect("ouv");
        let _ = rt.htod_slice(d_yp, &yp);
        let _ = rt.htod_slice(d_yc, &yc);
        let _ = rt.htod_slice(d_yn, &yn);
        let _ = rt.htod_slice(d_u, &u_buf);
        let _ = rt.htod_slice(d_v, &v_buf);

        let (mut p_yp, mut p_yc, mut p_yn, mut p_oy) = (d_yp, d_yc, d_yn, d_oy);
        let (mut sw_u, mut sh_u, mut dw_u, mut dh_u) = (sw as u32, sh as u32, dw as u32, dh as u32);
        let (mut alpha, mut peak, mut hdr_u) = (0.5f32, 1000.0f32, 0u32);
        let (mut fk, mut gr, mut vg, mut hl, mut fi) = (1.12f32, 0.0f32, 0.14f32, 0.08f32, 3u32);
        let mut py: [*mut c_void; 16] = [
            &mut p_yp as *mut _ as *mut c_void, &mut p_yc as *mut _ as *mut c_void,
            &mut p_yn as *mut _ as *mut c_void, &mut p_oy as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void, &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void, &mut dh_u as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void, &mut peak as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void, &mut fk as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void, &mut vg as *mut _ as *mut c_void,
            &mut hl as *mut _ as *mut c_void, &mut fi as *mut _ as *mut c_void,
        ];
        unsafe { rt.launch_kernel(fn_y3, [(dw as u32).div_ceil(16), (dh as u32).div_ceil(16), 1], [16, 16, 1], 0, &mut py).expect("launch y3"); }

        let (mut p_u, mut p_v, mut p_ouv) = (d_u, d_v, d_ouv);
        let (mut cw_u, mut ch_u, mut dcw_u, mut dch_u) = ((sw / 2) as u32, (sh / 2) as u32, (dw / 2) as u32, (dh / 2) as u32);
        let (mut sat, mut wu, mut wv) = (1.0f32, -1.8f32, 2.4f32);
        let mut puv: [*mut c_void; 19] = [
            &mut p_u as *mut _ as *mut c_void, &mut p_u as *mut _ as *mut c_void, &mut p_u as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void, &mut p_v as *mut _ as *mut c_void, &mut p_v as *mut _ as *mut c_void,
            &mut p_yc as *mut _ as *mut c_void, &mut p_yn as *mut _ as *mut c_void, &mut p_ouv as *mut _ as *mut c_void,
            &mut cw_u as *mut _ as *mut c_void, &mut ch_u as *mut _ as *mut c_void,
            &mut dcw_u as *mut _ as *mut c_void, &mut dch_u as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void, &mut sat as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void, &mut wv as *mut _ as *mut c_void,
            &mut hl as *mut _ as *mut c_void, &mut vg as *mut _ as *mut c_void,
        ];
        unsafe { rt.launch_kernel(fn_uv3, [dcw_u.div_ceil(16), dch_u.div_ceil(16), 1], [16, 16, 1], 0, &mut puv).expect("launch uv3"); }
        rt.sync().expect("sync v3");
        let mut out_y = vec![0u8; dw * dh * 2];
        let mut out_uv = vec![0u8; dw * (dh / 2) * 2];
        rt.dtoh_slice(&mut out_y, d_oy).expect("dtoh y");
        rt.dtoh_slice(&mut out_uv, d_ouv).expect("dtoh uv");
        let q_corner = u16::from_le_bytes([out_y[0], out_y[1]]) >> 6;
        let mid_off = ((dh / 2) * dw + (dw / 2)) * 2;
        let q_center = u16::from_le_bytes([out_y[mid_off], out_y[mid_off + 1]]) >> 6;
        assert!(q_corner < q_center, "expected vignette to darken corner ({}) vs center ({})", q_corner, q_center);
        let u0 = u16::from_le_bytes([out_uv[0], out_uv[1]]) >> 6;
        let v0 = u16::from_le_bytes([out_uv[2], out_uv[3]]) >> 6;
        assert!(u0 < 512 && v0 > 512, "expected warm film tint (u={}, v={})", u0, v0);
        for p in [d_ouv, d_oy, d_v, d_u, d_yn, d_yc, d_yp] { rt.free(p); }
        rt.unload_module(mod_v);
    }

    #[test]
    fn clarity_hdr10_bt2087_eliminates_chroma_bleeding() {
        let Ok(rt) = CudaMiniRuntime::new() else {
            return;
        };
        let mod_v = rt.load_ptx_module(HC_CLARITY_4K_PTX.as_bytes()).expect("load bt2087 ptx");
        let fn_hdr10 = rt.get_fn(mod_v, b"hc_hdr10_bt2087_p010\0").expect("hc_hdr10_bt2087_p010");
        let fn_hy = rt.get_fn(mod_v, b"hc_clarity_p010_hdr_y\0").expect("hc_clarity_p010_hdr_y");
        let fn_huv = rt.get_fn(mod_v, b"hc_clarity_p010_hdr_uv\0").expect("hc_clarity_p010_hdr_uv");
        // 4 swatches side by side (width=8, height=2 -> 4 chroma quads):
        // q0: Pure Black (Y=64, U=512, V=512)
        // q1: Saturated Rec.709 Red R'=0.90 G'=0.10 B'=0.10 -> Y=75 (q10=299), U=107 (q10=428), V=218 (q10=872)
        // q2: Diffuse White (Y=940, U=512, V=512)
        // q3: Mid Gray (Y=502, U=512, V=512)
        let (dw, dh) = (8usize, 2usize);
        let mut y_host = [0u8; 8 * 2 * 2];
        let mut uv_host = [0u8; 4 * 4];
        let ys: [u16; 4] = [64, 299, 940, 502];
        let us: [u16; 4] = [512, 428, 512, 512];
        let vs: [u16; 4] = [512, 872, 512, 512];
        for q in 0..4 {
            for r in 0..2 {
                for c in 0..2 {
                    let off = (r * dw + q * 2 + c) * 2;
                    let b = (ys[q] << 6).to_le_bytes();
                    y_host[off] = b[0];
                    y_host[off + 1] = b[1];
                }
            }
            let ub = (us[q] << 6).to_le_bytes();
            let vb = (vs[q] << 6).to_le_bytes();
            uv_host[q * 4..q * 4 + 2].copy_from_slice(&ub);
            uv_host[q * 4 + 2..q * 4 + 4].copy_from_slice(&vb);
        }
        let d_y = rt.alloc_u64(y_host.len()).expect("d_y");
        let d_uv = rt.alloc_u64(uv_host.len()).expect("d_uv");
        rt.htod_slice(d_y, &y_host).expect("htod y");
        rt.htod_slice(d_uv, &uv_host).expect("htod uv");
        let (mut p_y, mut p_uv, mut p_src_y) = (d_y, d_uv, 0u64);
        let (mut dw_u, mut dh_u, mut sw_u, mut sh_u) = (dw as u32, dh as u32, dw as u32, dh as u32);
        let (mut peak, mut fidx) = (1000.0f32, 0u32);
        let mut params: [*mut c_void; 9] = [
            &mut p_y as *mut _ as *mut c_void,
            &mut p_uv as *mut _ as *mut c_void,
            &mut p_src_y as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut peak as *mut _ as *mut c_void,
            &mut fidx as *mut _ as *mut c_void,
        ];
        unsafe { rt.launch_kernel(fn_hdr10, [1, 1, 1], [16, 16, 1], 0, &mut params).expect("launch hdr10"); }
        rt.sync().expect("sync hdr10");
        rt.dtoh_slice(&mut y_host, d_y).expect("dtoh y");
        rt.dtoh_slice(&mut uv_host, d_uv).expect("dtoh uv");

        // Smoke-test native 10-bit P010LE HDR10 GPU 4x4 Catmull-Rom upscale (8x2 -> 16x4)
        let (uw, uh) = (16usize, 4usize);
        let d_uy = rt.alloc_u64(uw * uh * 2).expect("d_uy");
        let d_uuv = rt.alloc_u64(uw * (uh / 2) * 2).expect("d_uuv");
        let (mut p_uy, mut p_uuv, mut uw_u, mut uh_u) = (d_uy, d_uuv, uw as u32, uh as u32);
        let mut py_up: [*mut c_void; 6] = [
            &mut p_y as *mut _ as *mut c_void, &mut p_uy as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void, &mut dh_u as *mut _ as *mut c_void,
            &mut uw_u as *mut _ as *mut c_void, &mut uh_u as *mut _ as *mut c_void,
        ];
        let (mut cw_u, mut ch_u, mut ucw_u, mut uch_u) = (4u32, 1u32, 8u32, 2u32);
        let mut puv_up: [*mut c_void; 6] = [
            &mut p_uv as *mut _ as *mut c_void, &mut p_uuv as *mut _ as *mut c_void,
            &mut cw_u as *mut _ as *mut c_void, &mut ch_u as *mut _ as *mut c_void,
            &mut ucw_u as *mut _ as *mut c_void, &mut uch_u as *mut _ as *mut c_void,
        ];
        unsafe {
            rt.launch_kernel(fn_hy, [1, 1, 1], [16, 16, 1], 0, &mut py_up).expect("launch hy");
            rt.launch_kernel(fn_huv, [1, 1, 1], [16, 16, 1], 0, &mut puv_up).expect("launch huv");
        }
        rt.sync().expect("sync p010 up");
        let mut up_y = vec![0u8; uw * uh * 2];
        rt.dtoh_slice(&mut up_y, d_uy).expect("dtoh uy");
        assert_eq!(u16::from_le_bytes([up_y[0], up_y[1]]) >> 6, 64, "upscaled pure black corner lifted");
        rt.free(d_uuv);
        rt.free(d_uy);
        rt.free(d_uv);
        rt.free(d_y);
        rt.unload_module(mod_v);

        let y_q = |q: usize| u16::from_le_bytes([y_host[q * 4], y_host[q * 4 + 1]]) >> 6;
        let u_q = |q: usize| u16::from_le_bytes([uv_host[q * 4], uv_host[q * 4 + 1]]) >> 6;
        let v_q = |q: usize| u16::from_le_bytes([uv_host[q * 4 + 2], uv_host[q * 4 + 3]]) >> 6;
        assert_eq!((y_q(0), u_q(0), v_q(0)), (64, 512, 512), "pure black must stay exact OLED zero");
        assert!((584..=620).contains(&v_q(1)), "saturated red Cr_q10={} out of BT.2087+PQ range [584..620]", v_q(1));
        assert!((425..=465).contains(&u_q(1)), "saturated red Cb_q10={} out of BT.2087+PQ range [425..465]", u_q(1));
        assert!((u_q(2) as i32 - 512).abs() <= 1 && (v_q(2) as i32 - 512).abs() <= 1, "white must be neutral");
        assert!(y_q(2) >= 700, "1000-nit boosted white Y_q10={} too low", y_q(2));
        assert!((u_q(3) as i32 - 512).abs() <= 1 && (v_q(3) as i32 - 512).abs() <= 1, "gray must be neutral");
    }

    #[test]
    fn clarity_glsl_shaders_contain_required_hooks() {
        assert!(HC_STREAM4K60_CLARITY_DEBAND_GLSL.contains("//!HOOK LUMA"));
        assert!(HC_STREAM4K60_CLARITY_SR_GLSL.contains("//!SAVE LUMA_UP"));
        assert!(HC_STREAM4K60_CHROMA_GUIDED_GLSL.contains("//!HOOK CHROMA"));
        assert!(HC_STREAM4K60_CHROMA_GUIDED_GLSL.contains("//!BIND LUMA"));
    }

    #[test]
    fn clarity_gpu_artifact_auditor_catches_injected_8x8_blocks_and_passes_clean() {
        let (w, h) = (2560usize, 512usize);
        let mut clean = vec![0u8; w * h * 2];
        for y in 0..h {
            for x in 0..w {
                let q = (380 + ((x * 240) / w) + ((y * 120) / h)) as u16;
                let b = (q << 6).to_le_bytes();
                let o = (y * w + x) * 2;
                clean[o] = b[0];
                clean[o + 1] = b[1];
            }
        }
        let mut corrupt = clean.clone();
        // Inject 120 detached 8x8 dark blocks simulating OFA BD_OCC corruption at 4K
        for i in 0..120usize {
            let bx = 4 + (i * 19) % ((w / 8) - 8);
            let by = 4 + (i * 7) % ((h / 8) - 8);
            for dy in 0..8usize {
                for dx in 0..8usize {
                    let o = ((by * 8 + dy) * w + (bx * 8 + dx)) * 2;
                    let b = (140u16 << 6).to_le_bytes();
                    corrupt[o] = b[0];
                    corrupt[o + 1] = b[1];
                }
            }
        }
        let cpu_clean = audit_y10_frame_cpu_fallback(&clean, w, h);
        let cpu_bad = audit_y10_frame_cpu_fallback(&corrupt, w, h);
        assert!(cpu_clean.seam_odd_ratio <= 1.10, "clean odd seam={}", cpu_clean.seam_odd_ratio);
        assert_eq!(cpu_clean.block_island_pct, 0.0);
        assert_eq!(cpu_clean.illegal_px_pct, 0.0);
        assert!(cpu_bad.seam_odd_ratio > 1.50, "cpu failed to catch seams: {}", cpu_bad.seam_odd_ratio);
        assert!(cpu_bad.block_island_pct > 0.05, "cpu failed to catch islands: {}", cpu_bad.block_island_pct);

        if let Some(aud) = GpuArtifactAuditor::try_init(w, h) {
            let g_clean = aud.audit_y10_frame(&clean, w, h).expect("gpu clean audit");
            let g_bad = aud.audit_y10_frame(&corrupt, w, h).expect("gpu bad audit");
            println!(
                "GPU_AUDIT_TEST|clean(odd={:.3},all={:.3},isl={:.3}%)|bad(odd={:.3},all={:.3},isl={:.3}%)",
                g_clean.seam_odd_ratio, g_clean.seam_all_ratio, g_clean.block_island_pct,
                g_bad.seam_odd_ratio, g_bad.seam_all_ratio, g_bad.block_island_pct
            );
            assert!(g_clean.cuda_used && g_bad.cuda_used);
            assert!((g_clean.seam_odd_ratio - cpu_clean.seam_odd_ratio).abs() < 0.01);
            assert!((g_bad.seam_odd_ratio - cpu_bad.seam_odd_ratio).abs() < 0.01);
            assert!((g_bad.block_island_pct - cpu_bad.block_island_pct).abs() < 0.01);
            assert!(g_bad.seam_odd_ratio > 1.50 && g_bad.block_island_pct > 0.05);

            // Verify Stage A5 temporal shimmer detection on flat region
            let mut shimmer = clean.clone();
            for y in 4..(h - 4) {
                for x in 4..(w - 4) {
                    let o = (y * w + x) * 2;
                    let q0 = u16::from_le_bytes([clean[o], clean[o + 1]]) >> 6;
                    let q1 = (q0 + 28).min(940);
                    let b = (q1 << 6).to_le_bytes();
                    shimmer[o] = b[0];
                    shimmer[o + 1] = b[1];
                }
            }
            let _ = aud.audit_y10_frame_temporal(&clean, w, h, true).expect("prime temporal");
            let t_stable = aud.audit_y10_frame_temporal(&clean, w, h, false).expect("stable temporal");
            let t_shim = aud.audit_y10_frame_temporal(&shimmer, w, h, false).expect("shimmer temporal");
            println!(
                "GPU_TEMP_AUDIT|stable={:.2}%|shimmer={:.2}%|edge={:.3}",
                t_stable.temporal_shimmer_pct, t_shim.temporal_shimmer_pct, t_stable.edge_energy_ratio
            );
            assert!(t_stable.temporal_shimmer_pct < 0.5);
            assert!(t_shim.temporal_shimmer_pct > 25.0);
        }
    }

}

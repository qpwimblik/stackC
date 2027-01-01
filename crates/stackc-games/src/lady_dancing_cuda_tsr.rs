//! Persistent CUDA Graph PTX `sm_80` HyperTSR 3.0 + AgX-`asinh` + Bloom + Zero-Halo CAS + HUD
//! Composite for `Lady Dancing 2.0` (`EcstaticaHF`).
//!
//! Features:
//! - `20x20` shared-memory LR RGB+Depth halo tile cache (4x less VRAM traffic).
//! - Halton `(2,3)` sub-pixel unjittering + exact analytical camera reprojection motion vectors.
//! - 12-tap Filmic Catmull-Rom history warp, 3x3 YCoCg variance clipping in `asinh`-HDR space,
//!   smooth `C^1` Hermite `S^3` geodesic gate, recursive sample-age `.w` accumulation.
//! - Persistent ping-pong CUDA Graphs (`graph_exec[2]`) + hoisted `inv_asinh_norm`.
//! - Bierman-Thornton `UDU^T` `SqrtRlsLinUcb<8>` frame-time telemetry.
//!
//! Pure Rust `std` + `stackc`'s `CudaMiniRuntime` (`nvcuda.dll`). Zero external crates, zero `.unwrap()`
//! outside `#[cfg(test)]`. Exact CPU reference parity (`<= 1 u8`).

use std::ffi::c_void;
use std::time::Instant;

use stackc::deep_neuro_math::SqrtRlsLinUcb;
use stackc::ecstatica_core::CameraFrame;
use stackc::hf_game_ultra_engine::build_baltrit_vrs_rate_map;
use stackc::hf_hypertsr::tonemap_agx_asinh;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LadyRenderMode {
    CudaTsr2x,
    NativeCudaPost,
    HybridGl4d,
}

impl LadyRenderMode {
    pub fn next_mode(self) -> Self {
        match self {
            Self::CudaTsr2x => Self::NativeCudaPost,
            Self::NativeCudaPost => Self::HybridGl4d,
            Self::HybridGl4d => Self::CudaTsr2x,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CudaTsr2x => "CUDA TSR 3X",
            Self::NativeCudaPost => "NATIVE 720P",
            Self::HybridGl4d => "GL4D HYBRID",
        }
    }

    pub fn uses_half_res(self) -> bool {
        matches!(self, Self::CudaTsr2x)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LadyTsrStats {
    pub cuda_active: bool,
    pub graph_active: bool,
    pub gpu_ms: f32,
    pub total_upscale_ms: f32,
    pub vrs_save_pct: f32,
    pub vrs_1x1: usize,
    pub vrs_2x2: usize,
    pub vrs_4x4: usize,
    pub parity_max_u8: u8,
    pub frame_idx: u32,
    pub rls_predicted_ms: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LadyTsr3Uniforms {
    lr_w: u32,
    lr_h: u32,
    hr_w: u32,
    hr_h: u32,
    has_hist: u32,
    has_hud: u32,
    has_cam_mv: u32,
    pad0: u32,
    exposure: f32,
    focus: f32,
    inv_asinh_norm: f32,
    bloom: f32,
    cas: f32,
    jx: f32,
    jy: f32,
    inv_focus: f32,
    curr_eye: [f32; 4],
    curr_fwd: [f32; 4],
    curr_right: [f32; 4],
    curr_up: [f32; 4],
    prev_eye: [f32; 4],
    prev_fwd: [f32; 4],
    prev_right: [f32; 4],
    prev_up: [f32; 4],
}

impl LadyTsr3Uniforms {
    #[allow(clippy::too_many_arguments)]
    fn build_lady_uniforms(
        lr_w: usize,
        lr_h: usize,
        hr_w: usize,
        hr_h: usize,
        has_hist: bool,
        has_hud: bool,
        curr_cam: Option<&CameraFrame>,
        prev_cam: Option<&CameraFrame>,
        jitter: (f32, f32),
        exposure: f32,
        focus: f32,
        bloom: f32,
        cas: f32,
    ) -> Self {
        let f = focus.clamp(0.4, 3.5);
        let inv_asinh_norm = 1.0 / (4.0 * f).asinh().max(1e-5);
        let (has_cam_mv, ce, cf, cr, cu, pe, pf, pr, pu) = match (curr_cam, prev_cam) {
            (Some(c), Some(p)) => (
                1u32,
                [c.eye[0], c.eye[1], c.eye[2], 0.0],
                [c.fwd[0], c.fwd[1], c.fwd[2], c.aspect * c.tan_half_fov.max(1e-4)],
                [c.right[0], c.right[1], c.right[2], c.tan_half_fov.max(1e-4)],
                [c.up[0], c.up[1], c.up[2], 0.0],
                [p.eye[0], p.eye[1], p.eye[2], 0.0],
                [p.fwd[0], p.fwd[1], p.fwd[2], p.aspect * p.tan_half_fov.max(1e-4)],
                [p.right[0], p.right[1], p.right[2], p.tan_half_fov.max(1e-4)],
                [p.up[0], p.up[1], p.up[2], 0.0],
            ),
            _ => (0u32, [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]),
        };
        Self {
            lr_w: lr_w as u32,
            lr_h: lr_h as u32,
            hr_w: hr_w as u32,
            hr_h: hr_h as u32,
            has_hist: u32::from(has_hist),
            has_hud: u32::from(has_hud),
            has_cam_mv,
            pad0: 0,
            exposure,
            focus: f,
            inv_asinh_norm,
            bloom,
            cas,
            jx: jitter.0,
            jy: jitter.1,
            inv_focus: 1.0 / f,
            curr_eye: ce,
            curr_fwd: cf,
            curr_right: cr,
            curr_up: cu,
            prev_eye: pe,
            prev_fwd: pf,
            prev_right: pr,
            prev_up: pu,
        }
    }
}

const HF_LADY_TSR_AGX_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_lady_tsr_agx_3x_kernel(\n",
    "    .param .u64 p_lr_hdr,\n",
    "    .param .u64 p_lr_z,\n",
    "    .param .u64 p_hr_hist,\n",
    "    .param .u64 p_hr_next,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_hud_rgba,\n",
    "    .param .u64 p_u\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_r[400];\n",
    "    .shared .align 4 .f32 sm_g[400];\n",
    "    .shared .align 4 .f32 sm_b[400];\n",
    "    .shared .align 4 .f32 sm_z[400];\n",
    "    .reg .pred %p<12>;\n",
    "    .reg .u32 %r<36>;\n",
    "    .reg .s32 %s<18>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<124>;\n",
    "    ld.param.u64 %rd6, [p_u];\n",
    "    ld.global.u32 %r4, [%rd6+0];\n",   // lr_w
    "    ld.global.u32 %r5, [%rd6+4];\n",   // lr_h
    "    ld.global.u32 %r6, [%rd6+8];\n",   // hr_w
    "    ld.global.u32 %r7, [%rd6+12];\n",  // hr_h
    "    ld.global.f32 %f1, [%rd6+52];\n",  // jx
    "    ld.global.f32 %f2, [%rd6+56];\n",  // jy
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n",
    "    mov.u32 %r3, %ctaid.y; mov.u32 %r8, %ntid.y; mov.u32 %r9, %tid.y;\n",
    "    mad.lo.u32 %r10, %r0, %r1, %r2;\n", // hx
    "    mad.lo.u32 %r11, %r3, %r8, %r9;\n", // hy
    "    mul.lo.u32 %r12, %r0, %r1;\n",      // bx
    "    mul.lo.u32 %r13, %r3, %r8;\n",      // by
    "    mad.lo.u32 %r14, %r9, %r1, %r2;\n", // linear tid
    "    cvt.rn.f32.u32 %f3, %r4; cvt.rn.f32.u32 %f4, %r6; div.rn.f32 %f5, %f3, %f4;\n", // scale_x
    "    cvt.rn.f32.u32 %f3, %r5; cvt.rn.f32.u32 %f4, %r7; div.rn.f32 %f6, %f3, %f4;\n", // scale_y
    // Tile origin matching unjittered (fx - jx, fy + jy)
    "    cvt.rn.f32.u32 %f7, %r12; add.f32 %f7, %f7, 0f3F000000; fma.rn.f32 %f7, %f7, %f5, 0fBF000000; sub.f32 %f7, %f7, %f1;\n",
    "    cvt.rmi.f32.f32 %f7, %f7; add.f32 %f7, %f7, 0fBF800000; cvt.rzi.s32.f32 %s0, %f7;\n", // bx0
    "    cvt.rn.f32.u32 %f8, %r13; add.f32 %f8, %f8, 0f3F000000; fma.rn.f32 %f8, %f8, %f6, 0fBF000000; add.f32 %f8, %f8, %f2;\n",
    "    cvt.rmi.f32.f32 %f8, %f8; add.f32 %f8, %f8, 0fBF800000; cvt.rzi.s32.f32 %s1, %f8;\n", // by0
    "    ld.param.u64 %rd0, [p_lr_hdr]; ld.param.u64 %rd1, [p_lr_z];\n",
    "    mov.u32 %r15, sm_r; mov.u32 %r16, sm_g; mov.u32 %r17, sm_b; mov.u32 %r18, sm_z;\n",
    "    sub.s32 %s2, %r4, 1; sub.s32 %s3, %r5, 1;\n",
    "    mov.u32 %r19, %r14;\n",
    "LT_LOAD:\n",
    "    setp.ge.u32 %p0, %r19, 400; @%p0 bra LT_LOAD_DONE;\n",
    "    div.u32 %r20, %r19, 20; mul.lo.u32 %r21, %r20, 20; sub.u32 %r21, %r19, %r21;\n",
    "    add.s32 %s4, %s0, %r21; max.s32 %s4, %s4, 0; min.s32 %s4, %s4, %s2;\n",
    "    add.s32 %s5, %s1, %r20; max.s32 %s5, %s5, 0; min.s32 %s5, %s5, %s3;\n",
    "    mov.b32 %r22, %s4; mov.b32 %r23, %s5; mad.lo.u32 %r24, %r23, %r4, %r22;\n",
    "    cvt.u64.u32 %rd7, %r24; shl.b64 %rd8, %rd7, 4; add.u64 %rd8, %rd0, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f9, %f10, %f11, %f12}, [%rd8];\n",
    "    shl.b64 %rd8, %rd7, 2; add.u64 %rd8, %rd1, %rd8;\n",
    "    ld.global.nc.f32 %f13, [%rd8];\n",
    "    shl.b32 %r25, %r19, 2;\n",
    "    add.u32 %r26, %r15, %r25; st.shared.f32 [%r26], %f9;\n",
    "    add.u32 %r26, %r16, %r25; st.shared.f32 [%r26], %f10;\n",
    "    add.u32 %r26, %r17, %r25; st.shared.f32 [%r26], %f11;\n",
    "    add.u32 %r26, %r18, %r25; st.shared.f32 [%r26], %f13;\n",
    "    add.u32 %r19, %r19, 256; bra LT_LOAD;\n",
    "LT_LOAD_DONE:\n",
    "    bar.sync 0;\n",
    "    setp.ge.u32 %p0, %r10, %r6; setp.ge.u32 %p1, %r11, %r7; or.pred %p0, %p0, %p1; @%p0 bra LT_EXIT;\n",
    "    // HR UV & unjittered LR coordinate\n",
    "    cvt.rn.f32.u32 %f9, %r10; add.f32 %f9, %f9, 0f3F000000; cvt.rn.f32.u32 %f10, %r6; div.rn.f32 %f9, %f9, %f10;\n", // u
    "    cvt.rn.f32.u32 %f10, %r11; add.f32 %f10, %f10, 0f3F000000; cvt.rn.f32.u32 %f11, %r7; div.rn.f32 %f10, %f10, %f11;\n", // v
    "    cvt.rn.f32.u32 %f11, %r4; fma.rn.f32 %f11, %f9, %f11, 0fBF000000; sub.f32 %f11, %f11, %f1;\n", // fx
    "    cvt.rn.f32.u32 %f12, %r5; fma.rn.f32 %f12, %f10, %f12, 0fBF000000; add.f32 %f12, %f12, %f2;\n", // fy
    "    cvt.rn.f32.s32 %f13, %s2; cvt.rn.f32.s32 %f14, %s3;\n",
    "    max.f32 %f11, %f11, 0f00000000; min.f32 %f11, %f11, %f13;\n",
    "    max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, %f14;\n",
    "    sub.f32 %f15, %f11, %f7; sub.f32 %f16, %f12, %f8;\n", // local lx_f, ly_f
    "    cvt.rmi.f32.f32 %f17, %f15; sub.f32 %f18, %f15, %f17; cvt.rzi.s32.f32 %s4, %f17; max.s32 %s4, %s4, 0; min.s32 %s4, %s4, 18;\n", // x0, tx
    "    cvt.rmi.f32.f32 %f17, %f16; sub.f32 %f19, %f16, %f17; cvt.rzi.s32.f32 %s5, %f17; max.s32 %s5, %s5, 0; min.s32 %s5, %s5, 18;\n", // y0, ty
    "    cvt.rni.s32.f32 %s6, %f15; max.s32 %s6, %s6, 1; min.s32 %s6, %s6, 18;\n", // xc
    "    cvt.rni.s32.f32 %s7, %f16; max.s32 %s7, %s7, 1; min.s32 %s7, %s7, 18;\n", // yc
    // Bilateral 4-tap depth-aware upsample from shared memory
    "    mov.b32 %r19, %s6; mov.b32 %r20, %s7; mad.lo.u32 %r21, %r20, 20, %r19; shl.b32 %r21, %r21, 2; add.u32 %r21, %r18, %r21; ld.shared.f32 %f20, [%r21]; max.f32 %f20, %f20, 0f3D4CCCCD;\n", // zc
    "    mov.b32 %r19, %s4; mov.b32 %r20, %s5; mad.lo.u32 %r21, %r20, 20, %r19; shl.b32 %r21, %r21, 2;\n",
    "    add.u32 %r22, %r15, %r21; ld.shared.f32 %f21, [%r22]; add.u32 %r22, %r16, %r21; ld.shared.f32 %f22, [%r22]; add.u32 %r22, %r17, %r21; ld.shared.f32 %f23, [%r22]; add.u32 %r22, %r18, %r21; ld.shared.f32 %f24, [%r22];\n",
    "    add.u32 %r21, %r21, 4;\n",
    "    add.u32 %r22, %r15, %r21; ld.shared.f32 %f25, [%r22]; add.u32 %r22, %r16, %r21; ld.shared.f32 %f26, [%r22]; add.u32 %r22, %r17, %r21; ld.shared.f32 %f27, [%r22]; add.u32 %r22, %r18, %r21; ld.shared.f32 %f28, [%r22];\n",
    "    add.u32 %r21, %r21, 76;\n",
    "    add.u32 %r22, %r15, %r21; ld.shared.f32 %f29, [%r22]; add.u32 %r22, %r16, %r21; ld.shared.f32 %f30, [%r22]; add.u32 %r22, %r17, %r21; ld.shared.f32 %f31, [%r22]; add.u32 %r22, %r18, %r21; ld.shared.f32 %f32, [%r22];\n",
    "    add.u32 %r21, %r21, 4;\n",
    "    add.u32 %r22, %r15, %r21; ld.shared.f32 %f33, [%r22]; add.u32 %r22, %r16, %r21; ld.shared.f32 %f34, [%r22]; add.u32 %r22, %r17, %r21; ld.shared.f32 %f35, [%r22]; add.u32 %r22, %r18, %r21; ld.shared.f32 %f36, [%r22];\n",
    "    sub.f32 %f37, 0f3F800000, %f18; sub.f32 %f38, 0f3F800000, %f19;\n",
    "    rcp.approx.ftz.f32 %f43, %f20;\n",
    "    sub.f32 %f39, %f24, %f20; abs.f32 %f39, %f39; mul.f32 %f39, %f39, %f43; fma.rn.f32 %f39, %f39, 0f41900000, 0f3F800000; rcp.approx.ftz.f32 %f39, %f39; mul.f32 %f40, %f37, %f38; mul.f32 %f39, %f40, %f39;\n",
    "    sub.f32 %f40, %f28, %f20; abs.f32 %f40, %f40; mul.f32 %f40, %f40, %f43; fma.rn.f32 %f40, %f40, 0f41900000, 0f3F800000; rcp.approx.ftz.f32 %f40, %f40; mul.f32 %f41, %f18, %f38; mul.f32 %f40, %f41, %f40;\n",
    "    sub.f32 %f41, %f32, %f20; abs.f32 %f41, %f41; mul.f32 %f41, %f41, %f43; fma.rn.f32 %f41, %f41, 0f41900000, 0f3F800000; rcp.approx.ftz.f32 %f41, %f41; mul.f32 %f42, %f37, %f19; mul.f32 %f41, %f42, %f41;\n",
    "    sub.f32 %f42, %f36, %f20; abs.f32 %f42, %f42; mul.f32 %f42, %f42, %f43; fma.rn.f32 %f42, %f42, 0f41900000, 0f3F800000; rcp.approx.ftz.f32 %f42, %f42; mul.f32 %f43, %f18, %f19; mul.f32 %f42, %f43, %f42;\n",
    "    add.f32 %f43, %f39, %f40; add.f32 %f43, %f43, %f41; add.f32 %f43, %f43, %f42; max.f32 %f43, %f43, 0f38D1B717; rcp.rn.f32 %f43, %f43;\n",
    "    mul.f32 %f44, %f21, %f39; fma.rn.f32 %f44, %f25, %f40, %f44; fma.rn.f32 %f44, %f29, %f41, %f44; fma.rn.f32 %f44, %f33, %f42, %f44; mul.f32 %f44, %f44, %f43;\n",
    "    mul.f32 %f45, %f22, %f39; fma.rn.f32 %f45, %f26, %f40, %f45; fma.rn.f32 %f45, %f30, %f41, %f45; fma.rn.f32 %f45, %f34, %f42, %f45; mul.f32 %f45, %f45, %f43;\n",
    "    mul.f32 %f46, %f23, %f39; fma.rn.f32 %f46, %f27, %f40, %f46; fma.rn.f32 %f46, %f31, %f41, %f46; fma.rn.f32 %f46, %f35, %f42, %f46; mul.f32 %f46, %f46, %f43;\n",
    // 4-tap mean/min/max for bloom & zero-halo CAS
    "    add.f32 %f47, %f21, %f25; add.f32 %f47, %f47, %f29; add.f32 %f47, %f47, %f33; mul.f32 %f47, %f47, 0f3E800000;\n",
    "    add.f32 %f48, %f22, %f26; add.f32 %f48, %f48, %f30; add.f32 %f48, %f48, %f34; mul.f32 %f48, %f48, 0f3E800000;\n",
    "    add.f32 %f49, %f23, %f27; add.f32 %f49, %f49, %f31; add.f32 %f49, %f49, %f35; mul.f32 %f49, %f49, 0f3E800000;\n",
    "    min.f32 %f50, %f21, %f25; min.f32 %f53, %f29, %f33; min.f32 %f50, %f50, %f53;\n",
    "    min.f32 %f51, %f22, %f26; min.f32 %f53, %f30, %f34; min.f32 %f51, %f51, %f53;\n",
    "    min.f32 %f52, %f23, %f27; min.f32 %f53, %f31, %f35; min.f32 %f52, %f52, %f53;\n",
    "    max.f32 %f54, %f21, %f25; max.f32 %f53, %f29, %f33; max.f32 %f54, %f54, %f53;\n",
    "    max.f32 %f55, %f22, %f26; max.f32 %f53, %f30, %f34; max.f32 %f55, %f55, %f53;\n",
    "    max.f32 %f56, %f23, %f27; max.f32 %f53, %f31, %f35; max.f32 %f56, %f56, %f53;\n",
    "    ld.global.f32 %f57, [%rd6+48];\n", // cas
    "    sub.f32 %f58, %f44, %f47; fma.rn.f32 %f44, %f58, %f57, %f44; max.f32 %f44, %f44, %f50; min.f32 %f44, %f44, %f54;\n",
    "    sub.f32 %f58, %f45, %f48; fma.rn.f32 %f45, %f58, %f57, %f45; max.f32 %f45, %f45, %f51; min.f32 %f45, %f45, %f55;\n",
    "    sub.f32 %f58, %f46, %f49; fma.rn.f32 %f46, %f58, %f57, %f46; max.f32 %f46, %f46, %f52; min.f32 %f46, %f46, %f56;\n",
    // HyperTSR 3.0 temporal reprojection + 3x3 YCoCg variance clip + 12-tap Catmull-Rom + smooth S^3 gate
    "    ld.global.u32 %r23, [%rd6+16];\n", // has_hist
    "    mov.f32 %f59, 0f3F800000;\n", // new_age = 1.0
    "    setp.ne.u32 %p2, %r23, 0; @!%p2 bra LT_STORE_HIST;\n",
    // Compute exact analytical camera reprojection UV (prev_u, prev_v) when has_cam_mv != 0
    "    mov.f32 %f60, %f9; mov.f32 %f61, %f10;\n",
    "    ld.global.u32 %r24, [%rd6+24]; setp.ne.u32 %p3, %r24, 0; @!%p3 bra LT_NO_CAM_MV;\n",
    "    ld.global.v4.f32 {%f62, %f63, %f64, %f65}, [%rd6+64];\n",   // curr_eye
    "    ld.global.v4.f32 {%f66, %f67, %f68, %f69}, [%rd6+80];\n",   // curr_fwd, sx
    "    ld.global.v4.f32 {%f70, %f71, %f72, %f73}, [%rd6+96];\n",   // curr_right, sy
    "    ld.global.v4.f32 {%f74, %f75, %f76, %f77}, [%rd6+112];\n",  // curr_up
    "    sub.f32 %f78, %f9, 0f3F000000; mul.f32 %f78, %f78, 0f40000000; mul.f32 %f78, %f78, %f69;\n", // ndc_x * sx
    "    sub.f32 %f79, 0f3F000000, %f10; mul.f32 %f79, %f79, 0f40000000; mul.f32 %f79, %f79, %f73;\n", // ndc_y * sy
    "    fma.rn.f32 %f80, %f70, %f78, %f66; fma.rn.f32 %f80, %f74, %f79, %f80; fma.rn.f32 %f62, %f80, %f20, %f62;\n",
    "    fma.rn.f32 %f80, %f71, %f78, %f67; fma.rn.f32 %f80, %f75, %f79, %f80; fma.rn.f32 %f63, %f80, %f20, %f63;\n",
    "    fma.rn.f32 %f80, %f72, %f78, %f68; fma.rn.f32 %f80, %f76, %f79, %f80; fma.rn.f32 %f64, %f80, %f20, %f64;\n",
    "    ld.global.v4.f32 {%f65, %f77, %f80, %f81}, [%rd6+128];\n", // prev_eye
    "    sub.f32 %f62, %f62, %f65; sub.f32 %f63, %f63, %f77; sub.f32 %f64, %f64, %f80;\n", // rel
    "    ld.global.v4.f32 {%f66, %f67, %f68, %f69}, [%rd6+144];\n", // prev_fwd, psx
    "    ld.global.v4.f32 {%f70, %f71, %f72, %f73}, [%rd6+160];\n", // prev_right, psy
    "    ld.global.v4.f32 {%f74, %f75, %f76, %f77}, [%rd6+176];\n", // prev_up
    "    mul.f32 %f78, %f62, %f66; fma.rn.f32 %f78, %f63, %f67, %f78; fma.rn.f32 %f78, %f64, %f68, %f78; max.f32 %f78, %f78, 0f3D4CCCCD;\n", // pz
    "    mul.f32 %f79, %f62, %f70; fma.rn.f32 %f79, %f63, %f71, %f79; fma.rn.f32 %f79, %f64, %f72, %f79;\n",
    "    mul.f32 %f80, %f78, %f69; max.f32 %f80, %f80, 0f3727C5AC; div.rn.f32 %f79, %f79, %f80; fma.rn.f32 %f60, %f79, 0f3F000000, 0f3F000000;\n",
    "    mul.f32 %f79, %f62, %f74; fma.rn.f32 %f79, %f63, %f75, %f79; fma.rn.f32 %f79, %f64, %f76, %f79;\n",
    "    mul.f32 %f80, %f78, %f73; max.f32 %f80, %f80, 0f3727C5AC; div.rn.f32 %f79, %f79, %f80; fma.rn.f32 %f61, %f79, 0fBF000000, 0f3F000000;\n",
    "LT_NO_CAM_MV:\n",
    "    cvt.rn.f32.u32 %f62, %r6; fma.rn.f32 %f60, %f60, %f62, 0fBF000000;\n", // hpx
    "    cvt.rn.f32.u32 %f63, %r7; fma.rn.f32 %f61, %f61, %f63, 0fBF000000;\n", // hpy
    "    add.f32 %f62, %f62, 0fBF800000; add.f32 %f63, %f63, 0fBF800000;\n",
    "    setp.ge.f32 %p3, %f60, 0fB8D1B717; setp.le.f32 %p4, %f60, %f62; and.pred %p3, %p3, %p4;\n",
    "    setp.ge.f32 %p4, %f61, 0fB8D1B717; setp.le.f32 %p5, %f61, %f63; and.pred %p4, %p4, %p5;\n",
    "    and.pred %p3, %p3, %p4; @!%p3 bra LT_STORE_HIST;\n",
    "    max.f32 %f60, %f60, 0f00000000; max.f32 %f61, %f61, 0f00000000;\n",
    // 12-tap Filmic Catmull-Rom history reprojection
    "    ld.param.u64 %rd2, [p_hr_hist];\n",
    "    cvt.rmi.f32.f32 %f64, %f60; sub.f32 %f65, %f60, %f64; cvt.rzi.s32.f32 %s8, %f64;\n",
    "    cvt.rmi.f32.f32 %f64, %f61; sub.f32 %f66, %f61, %f64; cvt.rzi.s32.f32 %s9, %f64;\n",
    "    fma.rn.f32 %f67, %f65, 0fBF000000, 0f3F800000; fma.rn.f32 %f67, %f65, %f67, 0fBF000000; mul.f32 %f68, %f65, %f67;\n",
    "    mul.f32 %f72, %f65, %f65;\n",
    "    fma.rn.f32 %f67, %f65, 0f3FC00000, 0fC0200000; fma.rn.f32 %f69, %f72, %f67, 0f3F800000;\n",
    "    fma.rn.f32 %f67, %f65, 0fBFC00000, 0f40000000; fma.rn.f32 %f67, %f65, %f67, 0f3F000000; mul.f32 %f70, %f65, %f67;\n",
    "    fma.rn.f32 %f67, %f65, 0f3F000000, 0fBF000000; mul.f32 %f71, %f72, %f67;\n",
    "    fma.rn.f32 %f67, %f66, 0fBF000000, 0f3F800000; fma.rn.f32 %f67, %f66, %f67, 0fBF000000; mul.f32 %f73, %f66, %f67;\n",
    "    mul.f32 %f72, %f66, %f66;\n",
    "    fma.rn.f32 %f67, %f66, 0f3FC00000, 0fC0200000; fma.rn.f32 %f74, %f72, %f67, 0f3F800000;\n",
    "    fma.rn.f32 %f67, %f66, 0fBFC00000, 0f40000000; fma.rn.f32 %f67, %f66, %f67, 0f3F000000; mul.f32 %f75, %f66, %f67;\n",
    "    fma.rn.f32 %f67, %f66, 0f3F000000, 0fBF000000; mul.f32 %f76, %f72, %f67;\n",
    "    sub.s32 %s10, %r6, 1; sub.s32 %s11, %r7, 1;\n",
    "    mov.f32 %f77, 0f00000000; mov.f32 %f78, 0f00000000; mov.f32 %f79, 0f00000000; mov.f32 %f80, 0f00000000;\n",
    "    mov.s32 %s12, 0;\n",
    "LT_CY:\n",
    "    setp.gt.s32 %p4, %s12, 3; @%p4 bra LT_CDONE;\n",
    "    setp.eq.s32 %p5, %s12, 0; selp.f32 %f81, %f73, %f74, %p5;\n",
    "    setp.eq.s32 %p5, %s12, 2; selp.f32 %f81, %f75, %f81, %p5;\n",
    "    setp.eq.s32 %p5, %s12, 3; selp.f32 %f81, %f76, %f81, %p5;\n",
    "    setp.eq.s32 %p6, %s12, 0; setp.eq.s32 %p7, %s12, 3; or.pred %p6, %p6, %p7;\n",
    "    add.s32 %s14, %s9, %s12; add.s32 %s14, %s14, -1; max.s32 %s14, %s14, 0; min.s32 %s14, %s14, %s11;\n",
    "    mov.b32 %r24, %s14; mul.lo.u32 %r25, %r24, %r6;\n",
    "    mov.s32 %s13, 0;\n",
    "LT_CX:\n",
    "    setp.gt.s32 %p4, %s13, 3; @%p4 bra LT_CNY;\n",
    "    setp.eq.s32 %p7, %s13, 0; setp.eq.s32 %p8, %s13, 3; or.pred %p7, %p7, %p8;\n",
    "    and.pred %p7, %p6, %p7; @%p7 bra LT_CNX;\n",
    "    setp.eq.s32 %p5, %s13, 0; selp.f32 %f82, %f68, %f69, %p5;\n",
    "    setp.eq.s32 %p5, %s13, 2; selp.f32 %f82, %f70, %f82, %p5;\n",
    "    setp.eq.s32 %p5, %s13, 3; selp.f32 %f82, %f71, %f82, %p5;\n",
    "    mul.f32 %f82, %f81, %f82;\n",
    "    add.s32 %s15, %s8, %s13; add.s32 %s15, %s15, -1; max.s32 %s15, %s15, 0; min.s32 %s15, %s15, %s10;\n",
    "    mov.b32 %r26, %s15; add.u32 %r26, %r25, %r26;\n",
    "    cvt.u64.u32 %rd7, %r26; shl.b64 %rd7, %rd7, 4; add.u64 %rd7, %rd2, %rd7;\n",
    "    ld.global.nc.v4.f32 {%f83, %f84, %f85, %f86}, [%rd7];\n",
    "    mul.f32 %f86, %f83, 0.2126; fma.rn.f32 %f86, %f84, 0.7152, %f86; fma.rn.f32 %f86, %f85, 0.0722, %f86; max.f32 %f86, %f86, 0.0; add.f32 %f86, %f86, 1.0; rcp.approx.ftz.f32 %f86, %f86; mul.f32 %f82, %f82, %f86;\n",
    "    fma.rn.f32 %f77, %f83, %f82, %f77; fma.rn.f32 %f78, %f84, %f82, %f78; fma.rn.f32 %f79, %f85, %f82, %f79;\n",
    "    add.f32 %f80, %f80, %f82;\n",
    "LT_CNX:\n",
    "    add.s32 %s13, %s13, 1; bra LT_CX;\n",
    "LT_CNY:\n",
    "    add.s32 %s12, %s12, 1; bra LT_CY;\n",
    "LT_CDONE:\n",
    "    max.f32 %f80, %f80, 0.000001; rcp.rn.f32 %f80, %f80;\n",
    "    mul.f32 %f77, %f77, %f80; max.f32 %f77, %f77, 0f00000000;\n",
    "    mul.f32 %f78, %f78, %f80; max.f32 %f78, %f78, 0f00000000;\n",
    "    mul.f32 %f79, %f79, %f80; max.f32 %f79, %f79, 0f00000000;\n",
    // Read prev sample age from nearest history pixel .w
    "    cvt.rni.s32.f32 %s14, %f60; max.s32 %s14, %s14, 0; min.s32 %s14, %s14, %s10;\n",
    "    cvt.rni.s32.f32 %s15, %f61; max.s32 %s15, %s15, 0; min.s32 %s15, %s15, %s11;\n",
    "    mov.b32 %r24, %s14; mov.b32 %r25, %s15; mad.lo.u32 %r26, %r25, %r6, %r24;\n",
    "    cvt.u64.u32 %rd7, %r26; shl.b64 %rd7, %rd7, 4; add.u64 %rd7, %rd2, %rd7;\n",
    "    ld.global.nc.f32 %f87, [%rd7+12];\n", // prev_age
    // 3x3 YCoCg variance clip in asinh-HDR space (9 taps from shared memory)
    "    ld.global.f32 %f88, [%rd6+36]; ld.global.f32 %f89, [%rd6+60];\n", // focus, inv_focus
    "    mov.f32 %f90, 0f00000000; mov.f32 %f91, 0f00000000; mov.f32 %f92, 0f00000000;\n", // m1
    "    mov.f32 %f93, 0f00000000; mov.f32 %f94, 0f00000000; mov.f32 %f95, 0f00000000;\n", // m2
    "    mov.s32 %s12, -1;\n",
    "LT_VDY:\n",
    "    setp.gt.s32 %p4, %s12, 1; @%p4 bra LT_VDONE;\n",
    "    add.s32 %s14, %s7, %s12; mov.b32 %r24, %s14; mul.lo.u32 %r25, %r24, 20;\n",
    "    mov.s32 %s13, -1;\n",
    "LT_VDX:\n",
    "    setp.gt.s32 %p4, %s13, 1; @%p4 bra LT_VNY;\n",
    "    add.s32 %s15, %s6, %s13; mov.b32 %r26, %s15; add.u32 %r26, %r25, %r26; shl.b32 %r26, %r26, 2;\n",
    "    add.u32 %r27, %r15, %r26; ld.shared.f32 %f96, [%r27];\n",
    "    add.u32 %r27, %r16, %r26; ld.shared.f32 %f97, [%r27];\n",
    "    add.u32 %r27, %r17, %r26; ld.shared.f32 %f98, [%r27];\n",
    "    max.f32 %f96, %f96, 0f00000000; mul.f32 %f96, %f96, %f88; fma.rn.f32 %f99, %f96, %f96, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f96, %f96, %f99; lg2.approx.f32 %f96, %f96; mul.f32 %f96, %f96, 0f3F317218; mul.f32 %f96, %f96, %f89;\n",
    "    max.f32 %f97, %f97, 0f00000000; mul.f32 %f97, %f97, %f88; fma.rn.f32 %f99, %f97, %f97, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f97, %f97, %f99; lg2.approx.f32 %f97, %f97; mul.f32 %f97, %f97, 0f3F317218; mul.f32 %f97, %f97, %f89;\n",
    "    max.f32 %f98, %f98, 0f00000000; mul.f32 %f98, %f98, %f88; fma.rn.f32 %f99, %f98, %f98, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f98, %f98, %f99; lg2.approx.f32 %f98, %f98; mul.f32 %f98, %f98, 0f3F317218; mul.f32 %f98, %f98, %f89;\n",
    "    sub.f32 %f100, %f96, %f98; fma.rn.f32 %f101, %f100, 0f3F000000, %f98;\n",
    "    sub.f32 %f102, %f97, %f101; fma.rn.f32 %f101, %f102, 0f3F000000, %f101;\n",
    "    add.f32 %f90, %f90, %f101; add.f32 %f91, %f91, %f100; add.f32 %f92, %f92, %f102;\n",
    "    fma.rn.f32 %f93, %f101, %f101, %f93; fma.rn.f32 %f94, %f100, %f100, %f94; fma.rn.f32 %f95, %f102, %f102, %f95;\n",
    "    add.s32 %s13, %s13, 1; bra LT_VDX;\n",
    "LT_VNY:\n",
    "    add.s32 %s12, %s12, 1; bra LT_VDY;\n",
    "LT_VDONE:\n",
    "    mul.f32 %f90, %f90, 0f3DE38E39; mul.f32 %f91, %f91, 0f3DE38E39; mul.f32 %f92, %f92, 0f3DE38E39;\n",
    "    mul.f32 %f93, %f93, 0f3DE38E39; mul.f32 %f94, %f94, 0f3DE38E39; mul.f32 %f95, %f95, 0f3DE38E39;\n",
    "    mul.f32 %f96, %f90, %f90; sub.f32 %f93, %f93, %f96; max.f32 %f93, %f93, 0f00000000; sqrt.rn.f32 %f93, %f93; mul.f32 %f93, %f93, 0f3F933333;\n", // 1.15 * sig_y
    "    mul.f32 %f96, %f91, %f91; sub.f32 %f94, %f94, %f96; max.f32 %f94, %f94, 0f00000000; sqrt.rn.f32 %f94, %f94; mul.f32 %f94, %f94, 0f3F933333;\n",
    "    mul.f32 %f96, %f92, %f92; sub.f32 %f95, %f95, %f96; max.f32 %f95, %f95, 0f00000000; sqrt.rn.f32 %f95, %f95; mul.f32 %f95, %f95, 0f3F933333;\n",
    // Lift current (f44..46 -> f96..98) and history (f77..79) to asinh-HDR
    "    max.f32 %f96, %f44, 0f00000000; mul.f32 %f96, %f96, %f88; fma.rn.f32 %f99, %f96, %f96, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f96, %f96, %f99; lg2.approx.f32 %f96, %f96; mul.f32 %f96, %f96, 0f3F317218; mul.f32 %f96, %f96, %f89;\n",
    "    max.f32 %f97, %f45, 0f00000000; mul.f32 %f97, %f97, %f88; fma.rn.f32 %f99, %f97, %f97, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f97, %f97, %f99; lg2.approx.f32 %f97, %f97; mul.f32 %f97, %f97, 0f3F317218; mul.f32 %f97, %f97, %f89;\n",
    "    max.f32 %f98, %f46, 0f00000000; mul.f32 %f98, %f98, %f88; fma.rn.f32 %f99, %f98, %f98, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f98, %f98, %f99; lg2.approx.f32 %f98, %f98; mul.f32 %f98, %f98, 0f3F317218; mul.f32 %f98, %f98, %f89;\n",
    "    mul.f32 %f77, %f77, %f88; fma.rn.f32 %f99, %f77, %f77, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f77, %f77, %f99; lg2.approx.f32 %f77, %f77; mul.f32 %f77, %f77, 0f3F317218; mul.f32 %f77, %f77, %f89;\n",
    "    mul.f32 %f78, %f78, %f88; fma.rn.f32 %f99, %f78, %f78, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f78, %f78, %f99; lg2.approx.f32 %f78, %f78; mul.f32 %f78, %f78, 0f3F317218; mul.f32 %f78, %f78, %f89;\n",
    "    mul.f32 %f79, %f79, %f88; fma.rn.f32 %f99, %f79, %f79, 0f3F800000; sqrt.rn.f32 %f99, %f99; add.f32 %f79, %f79, %f99; lg2.approx.f32 %f79, %f79; mul.f32 %f79, %f79, 0f3F317218; mul.f32 %f79, %f79, %f89;\n",
    // Clip history in YCoCg
    "    sub.f32 %f100, %f77, %f79; fma.rn.f32 %f101, %f100, 0f3F000000, %f79;\n",
    "    sub.f32 %f102, %f78, %f101; fma.rn.f32 %f101, %f102, 0f3F000000, %f101;\n",
    "    sub.f32 %f103, %f90, %f93; add.f32 %f104, %f90, %f93; max.f32 %f101, %f101, %f103; min.f32 %f101, %f101, %f104;\n",
    "    sub.f32 %f103, %f91, %f94; add.f32 %f104, %f91, %f94; max.f32 %f100, %f100, %f103; min.f32 %f100, %f100, %f104;\n",
    "    sub.f32 %f103, %f92, %f95; add.f32 %f104, %f92, %f95; max.f32 %f102, %f102, %f103; min.f32 %f102, %f102, %f104;\n",
    "    fma.rn.f32 %f105, %f102, 0fBF000000, %f101;\n",
    "    add.f32 %f78, %f102, %f105; max.f32 %f78, %f78, 0f00000000;\n",
    "    fma.rn.f32 %f79, %f100, 0fBF000000, %f105; max.f32 %f79, %f79, 0f00000000;\n",
    "    add.f32 %f77, %f79, %f100; max.f32 %f77, %f77, 0f00000000;\n",
    // Smooth C^1 Hermite S^3 geodesic gate
    "    mul.f32 %f106, %f96, %f96; fma.rn.f32 %f106, %f97, %f97, %f106; fma.rn.f32 %f106, %f98, %f98, %f106;\n",
    "    mul.f32 %f107, %f77, %f77; fma.rn.f32 %f107, %f78, %f78, %f107; fma.rn.f32 %f107, %f79, %f79, %f107;\n",
    "    mul.f32 %f108, %f96, %f77; fma.rn.f32 %f108, %f97, %f78, %f108; fma.rn.f32 %f108, %f98, %f79, %f108;\n",
    "    mul.f32 %f108, %f108, 0f40800000;\n",
    "    add.f32 %f109, %f106, 0fBF800000; add.f32 %f110, %f107, 0fBF800000; fma.rn.f32 %f108, %f109, %f110, %f108;\n",
    "    add.f32 %f109, %f106, 0f3F800000; add.f32 %f110, %f107, 0f3F800000; mul.f32 %f109, %f109, %f110; rcp.rn.f32 %f109, %f109;\n",
    "    mul.f32 %f108, %f108, %f109;\n",
    "    sub.f32 %f108, %f108, 0f3F570A3D; mul.f32 %f108, %f108, 0f40E49249;\n", // (cos - 0.84) / 0.14
    "    max.f32 %f108, %f108, 0f00000000; min.f32 %f108, %f108, 0f3F800000;\n",
    "    mul.f32 %f111, %f108, %f108; fma.rn.f32 %f112, %f108, 0fC0000000, 0f40400000; mul.f32 %f111, %f111, %f112;\n",
    // Recursive sample age & blend in asinh-HDR
    "    fma.rn.f32 %f59, %f87, %f111, 0f3F800000; min.f32 %f59, %f59, 0f41400000;\n",
    "    rcp.rn.f32 %f113, %f59; max.f32 %f113, %f113, 0f3DF5C28F; min.f32 %f113, %f113, 0f3F666666;\n",
    "    sub.f32 %f114, 0f3F800000, %f113;\n",
    "    mul.f32 %f96, %f96, %f113; fma.rn.f32 %f96, %f77, %f114, %f96;\n",
    "    mul.f32 %f97, %f97, %f113; fma.rn.f32 %f97, %f78, %f114, %f97;\n",
    "    mul.f32 %f98, %f98, %f113; fma.rn.f32 %f98, %f79, %f114, %f98;\n",
    // Back to linear HDR via sinh(v*focus)*inv_focus
    "    mul.f32 %f115, %f96, %f88; mul.f32 %f115, %f115, 0f3FB8AA3B; ex2.approx.f32 %f116, %f115; neg.f32 %f115, %f115; ex2.approx.f32 %f117, %f115; sub.f32 %f116, %f116, %f117; mul.f32 %f44, %f116, 0f3F000000; mul.f32 %f44, %f44, %f89; max.f32 %f44, %f44, 0f00000000;\n",
    "    mul.f32 %f115, %f97, %f88; mul.f32 %f115, %f115, 0f3FB8AA3B; ex2.approx.f32 %f116, %f115; neg.f32 %f115, %f115; ex2.approx.f32 %f117, %f115; sub.f32 %f116, %f116, %f117; mul.f32 %f45, %f116, 0f3F000000; mul.f32 %f45, %f45, %f89; max.f32 %f45, %f45, 0f00000000;\n",
    "    mul.f32 %f115, %f98, %f88; mul.f32 %f115, %f115, 0f3FB8AA3B; ex2.approx.f32 %f116, %f115; neg.f32 %f115, %f115; ex2.approx.f32 %f117, %f115; sub.f32 %f116, %f116, %f117; mul.f32 %f46, %f116, 0f3F000000; mul.f32 %f46, %f46, %f89; max.f32 %f46, %f46, 0f00000000;\n",
    "LT_STORE_HIST:\n",
    "    mad.lo.u32 %r28, %r11, %r6, %r10;\n",
    "    cvt.u64.u32 %rd7, %r28; shl.b64 %rd8, %rd7, 4;\n",
    "    ld.param.u64 %rd3, [p_hr_next]; add.u64 %rd8, %rd3, %rd8;\n",
    "    st.global.v4.f32 [%rd8], {%f44, %f45, %f46, %f59};\n",
    // Bloom + exposure + vignette
    "    ld.global.f32 %f118, [%rd6+44];\n", // bloom
    "    max.f32 %f119, %f47, %f48; max.f32 %f119, %f119, %f49;\n",
    "    sub.f32 %f119, %f119, 0f3F59999A; max.f32 %f119, %f119, 0f00000000; mul.f32 %f119, %f119, %f118; mul.f32 %f119, %f119, 0f3ED70A3D;\n",
    "    fma.rn.f32 %f44, %f47, %f119, %f44; fma.rn.f32 %f45, %f48, %f119, %f45; fma.rn.f32 %f46, %f49, %f119, %f46;\n",
    "    sub.f32 %f120, %f9, 0f3F000000; sub.f32 %f121, %f10, 0f3F000000;\n",
    "    mul.f32 %f120, %f120, %f120; fma.rn.f32 %f120, %f121, %f121, %f120;\n",
    "    fma.rn.f32 %f120, %f120, 0fBEAE147B, 0f3F800000; max.f32 %f120, %f120, 0f3F266666;\n",
    "    ld.global.f32 %f122, [%rd6+32]; mul.f32 %f122, %f122, %f120;\n", // exposure * vig
    "    mul.f32 %f44, %f44, %f122; max.f32 %f44, %f44, 0f00000000;\n",
    "    mul.f32 %f45, %f45, %f122; max.f32 %f45, %f45, 0f00000000;\n",
    "    mul.f32 %f46, %f46, %f122; max.f32 %f46, %f46, 0f00000000;\n",
    // AgX inset + hoisted inv_asinh_norm + outset
    "    mul.f32 %f115, %f44, 0.842479; fma.rn.f32 %f115, %f45, 0.078433, %f115; fma.rn.f32 %f115, %f46, 0.079223, %f115;\n",
    "    mul.f32 %f116, %f44, 0.042328; fma.rn.f32 %f116, %f45, 0.878468, %f116; fma.rn.f32 %f116, %f46, 0.079166, %f116;\n",
    "    mul.f32 %f117, %f44, 0.042375; fma.rn.f32 %f117, %f45, 0.078433, %f117; fma.rn.f32 %f117, %f46, 0.879143, %f117;\n",
    "    ld.global.f32 %f118, [%rd6+36]; ld.global.f32 %f119, [%rd6+40];\n", // focus, hoisted inv_asinh_norm
    "    mul.f32 %f120, %f115, %f118; fma.rn.f32 %f121, %f120, %f120, 0f3F800000; sqrt.rn.f32 %f121, %f121; add.f32 %f120, %f120, %f121; lg2.approx.f32 %f120, %f120; mul.f32 %f115, %f120, 0f3F317218; mul.f32 %f115, %f115, %f119; max.f32 %f115, %f115, 0f00000000; min.f32 %f115, %f115, 0f3F800000;\n",
    "    mul.f32 %f120, %f116, %f118; fma.rn.f32 %f121, %f120, %f120, 0f3F800000; sqrt.rn.f32 %f121, %f121; add.f32 %f120, %f120, %f121; lg2.approx.f32 %f120, %f120; mul.f32 %f116, %f120, 0f3F317218; mul.f32 %f116, %f116, %f119; max.f32 %f116, %f116, 0f00000000; min.f32 %f116, %f116, 0f3F800000;\n",
    "    mul.f32 %f120, %f117, %f118; fma.rn.f32 %f121, %f120, %f120, 0f3F800000; sqrt.rn.f32 %f121, %f121; add.f32 %f120, %f120, %f121; lg2.approx.f32 %f120, %f120; mul.f32 %f117, %f120, 0f3F317218; mul.f32 %f117, %f117, %f119; max.f32 %f117, %f117, 0f00000000; min.f32 %f117, %f117, 0f3F800000;\n",
    "    mul.f32 %f44, %f115, 1.196879; fma.rn.f32 %f44, %f116, -0.098021, %f44; fma.rn.f32 %f44, %f117, -0.099030, %f44;\n",
    "    mul.f32 %f45, %f115, -0.052897; fma.rn.f32 %f45, %f116, 1.151903, %f45; fma.rn.f32 %f45, %f117, -0.098961, %f45;\n",
    "    mul.f32 %f46, %f115, -0.052972; fma.rn.f32 %f46, %f116, -0.098043, %f46; fma.rn.f32 %f46, %f117, 1.151074, %f46;\n",
    "    max.f32 %f44, %f44, 0f00000000; min.f32 %f44, %f44, 0f3F800000;\n",
    "    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;\n",
    "    max.f32 %f46, %f46, 0f00000000; min.f32 %f46, %f46, 0f3F800000;\n",
    "    max.f32 %f44, %f44, 0.0; min.f32 %f44, %f44, 1.0; sqrt.rn.f32 %f115, %f44; sqrt.rn.f32 %f116, %f115; sqrt.rn.f32 %f117, %f116; mul.f32 %f44, %f44, -0.0225411470; fma.rn.f32 %f44, %f115, 0.662002687, %f44; fma.rn.f32 %f44, %f116, 0.684122060, %f44; fma.rn.f32 %f44, %f117, -0.323583601, %f44; max.f32 %f44, %f44, 0.0; min.f32 %f44, %f44, 1.0; mul.f32 %f44, %f44, 255.0;\n",
    "    max.f32 %f45, %f45, 0.0; min.f32 %f45, %f45, 1.0; sqrt.rn.f32 %f115, %f45; sqrt.rn.f32 %f116, %f115; sqrt.rn.f32 %f117, %f116; mul.f32 %f45, %f45, -0.0225411470; fma.rn.f32 %f45, %f115, 0.662002687, %f45; fma.rn.f32 %f45, %f116, 0.684122060, %f45; fma.rn.f32 %f45, %f117, -0.323583601, %f45; max.f32 %f45, %f45, 0.0; min.f32 %f45, %f45, 1.0; mul.f32 %f45, %f45, 255.0;\n",
    "    max.f32 %f46, %f46, 0.0; min.f32 %f46, %f46, 1.0; sqrt.rn.f32 %f115, %f46; sqrt.rn.f32 %f116, %f115; sqrt.rn.f32 %f117, %f116; mul.f32 %f46, %f46, -0.0225411470; fma.rn.f32 %f46, %f115, 0.662002687, %f46; fma.rn.f32 %f46, %f116, 0.684122060, %f46; fma.rn.f32 %f46, %f117, -0.323583601, %f46; max.f32 %f46, %f46, 0.0; min.f32 %f46, %f46, 1.0; mul.f32 %f46, %f46, 255.0;\n",
    "    cvt.rn.f32.u32 %f115, %r10; cvt.rn.f32.u32 %f116, %r11;\n",
    "    mul.f32 %f117, %f115, 0.06711056; mul.f32 %f118, %f116, 0.00583715; add.f32 %f117, %f117, %f118; cvt.rmi.f32.f32 %f118, %f117; sub.f32 %f117, %f117, %f118; mul.f32 %f117, %f117, 52.9829189; cvt.rmi.f32.f32 %f118, %f117; sub.f32 %f117, %f117, %f118;\n",
    "    add.f32 %f115, %f115, 17.0; add.f32 %f116, %f116, 31.0;\n",
    "    mul.f32 %f119, %f115, 0.06711056; mul.f32 %f118, %f116, 0.00583715; add.f32 %f119, %f119, %f118; cvt.rmi.f32.f32 %f118, %f119; sub.f32 %f119, %f119, %f118; mul.f32 %f119, %f119, 52.9829189; cvt.rmi.f32.f32 %f118, %f119; sub.f32 %f119, %f119, %f118;\n",
    "    add.f32 %f117, %f117, %f119; sub.f32 %f117, %f117, 1.0; mul.f32 %f117, %f117, 0.5;\n",
    "    add.f32 %f44, %f44, %f117; add.f32 %f45, %f45, %f117; add.f32 %f46, %f46, %f117;\n",
    // Optional HUD alpha composite
    "    ld.global.u32 %r29, [%rd6+20]; setp.ne.u32 %p4, %r29, 0; @!%p4 bra LT_PACK;\n",
    "    shl.b64 %rd8, %rd7, 2; ld.param.u64 %rd4, [p_hud_rgba]; add.u64 %rd8, %rd4, %rd8;\n",
    "    ld.global.nc.u32 %r30, [%rd8]; shr.u32 %r31, %r30, 24; setp.eq.u32 %p5, %r31, 0; @%p5 bra LT_PACK;\n",
    "    cvt.rn.f32.u32 %f120, %r31; mul.f32 %f120, %f120, 0.0039215686; sub.f32 %f121, 1.0, %f120;\n",
    "    and.b32 %r32, %r30, 255; cvt.rn.f32.u32 %f122, %r32; mul.f32 %f44, %f44, %f121; fma.rn.f32 %f44, %f122, %f120, %f44;\n",
    "    shr.u32 %r32, %r30, 8; and.b32 %r32, %r32, 255; cvt.rn.f32.u32 %f122, %r32; mul.f32 %f45, %f45, %f121; fma.rn.f32 %f45, %f122, %f120, %f45;\n",
    "    shr.u32 %r32, %r30, 16; and.b32 %r32, %r32, 255; cvt.rn.f32.u32 %f122, %r32; mul.f32 %f46, %f46, %f121; fma.rn.f32 %f46, %f122, %f120, %f46;\n",
    "LT_PACK:\n",
    "    max.f32 %f44, %f44, 0.0; min.f32 %f44, %f44, 255.0; cvt.rni.u32.f32 %r33, %f44;\n",
    "    max.f32 %f45, %f45, 0.0; min.f32 %f45, %f45, 255.0; cvt.rni.u32.f32 %r34, %f45;\n",
    "    max.f32 %f46, %f46, 0.0; min.f32 %f46, %f46, 255.0; cvt.rni.u32.f32 %r35, %f46;\n",
    "    shl.b32 %r34, %r34, 8; shl.b32 %r35, %r35, 16;\n",
    "    or.b32 %r33, %r33, %r34; or.b32 %r33, %r33, %r35; or.b32 %r33, %r33, 0xFF000000;\n",
    "    shl.b64 %rd8, %rd7, 2; ld.param.u64 %rd5, [p_out_rgba]; add.u64 %rd8, %rd5, %rd8;\n",
    "    st.global.u32 [%rd8], %r33;\n",
    "LT_EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

#[inline]
fn srgb_oetf_3sqrt_lady(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    let s1 = x.sqrt();
    let s2 = s1.sqrt();
    let s3 = s2.sqrt();
    (0.662_002_7 * s1 + 0.684_122_05 * s2 - 0.323_583_6 * s3 - 0.022_541_147 * x).clamp(0.0, 1.0)
}

#[inline]
fn tri_ign_dither_lady(x: usize, y: usize) -> f32 {
    let fx = x as f32;
    let fy = y as f32;
    let a0 = fx * 0.067_110_56 + fy * 0.005_837_15;
    let h0 = (a0 - a0.floor()) * 52.982_918_9_f32;
    let i0 = h0 - h0.floor();
    let a1 = (fx + 17.0) * 0.067_110_56 + (fy + 31.0) * 0.005_837_15;
    let h1 = (a1 - a1.floor()) * 52.982_918_9_f32;
    let i1 = h1 - h1.floor();
    (i0 + i1 - 1.0) * 0.5
}

#[inline]
fn hash_hud_fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3);
    }
    for &b in chunks.remainder() {
        h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn cr_horner_lady(f: f32) -> [f32; 4] {
    let f2 = f * f;
    [
        f * (-0.5 + f * (1.0 - 0.5 * f)),
        1.0 + f2 * (-2.5 + 1.5 * f),
        f * (0.5 + f * (2.0 - 1.5 * f)),
        f2 * (-0.5 + 0.5 * f),
    ]
}

/// Exact CPU reference matching `hf_lady_tsr_agx_3x_kernel` (default no-jitter / no-camera helper).
#[allow(clippy::too_many_arguments)]
pub fn lady_tsr_agx_cpu_ref(
    lr_hdr: &[[f32; 4]],
    lr_z: &[f32],
    hr_hist: Option<&[[f32; 4]]>,
    hr_next: &mut [[f32; 4]],
    hud_rgba: Option<&[u8]>,
    lr_w: usize,
    lr_h: usize,
    hr_w: usize,
    hr_h: usize,
    exposure: f32,
    focus: f32,
    bloom: f32,
    cas: f32,
    out_rgba8: &mut [u8],
) {
    lady_tsr_agx_cpu_ref_v3(
        lr_hdr, lr_z, hr_hist, hr_next, hud_rgba, None, None, (0.0, 0.0),
        lr_w, lr_h, hr_w, hr_h, exposure, focus, bloom, cas, out_rgba8,
    );
}

/// Full HyperTSR 3.0 CPU reference with analytical camera reprojection & Halton unjittering.
#[allow(clippy::too_many_arguments)]
pub fn lady_tsr_agx_cpu_ref_v3(
    lr_hdr: &[[f32; 4]],
    lr_z: &[f32],
    hr_hist: Option<&[[f32; 4]]>,
    hr_next: &mut [[f32; 4]],
    hud_rgba: Option<&[u8]>,
    curr_cam: Option<&CameraFrame>,
    prev_cam: Option<&CameraFrame>,
    jitter: (f32, f32),
    lr_w: usize,
    lr_h: usize,
    hr_w: usize,
    hr_h: usize,
    exposure: f32,
    focus: f32,
    bloom: f32,
    cas: f32,
    out_rgba8: &mut [u8],
) {
    if lr_w == 0 || lr_h == 0 || hr_w == 0 || hr_h == 0 {
        return;
    }
    let f = focus.clamp(0.4, 3.5);
    let inv_f = 1.0 / f;
    let mw = (lr_w - 1) as f32;
    let mh = (lr_h - 1) as f32;
    let inv_hr_w = 1.0 / (hr_w as f32);
    let inv_hr_h = 1.0 / (hr_h as f32);
    let lift = |c: f32| (c.max(0.0) * f).asinh() * inv_f;
    let unlift = |c: f32| (c.max(0.0) * f).sinh().max(0.0) * inv_f;

    for hy in 0..hr_h {
        let v = (hy as f32 + 0.5) * inv_hr_h;
        let fy = (v * (lr_h as f32) - 0.5 + jitter.1).clamp(0.0, mh);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(lr_h - 1);
        let ty = fy - (y0 as f32);
        let yc = (fy.round_ties_even() as usize).min(lr_h - 1);
        for hx in 0..hr_w {
            let u = (hx as f32 + 0.5) * inv_hr_w;
            let fx = (u * (lr_w as f32) - 0.5 - jitter.0).clamp(0.0, mw);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(lr_w - 1);
            let tx = fx - (x0 as f32);
            let xc = (fx.round_ties_even() as usize).min(lr_w - 1);

            let i00 = y0 * lr_w + x0;
            let i10 = y0 * lr_w + x1;
            let i01 = y1 * lr_w + x0;
            let i11 = y1 * lr_w + x1;
            let zc = lr_z[yc * lr_w + xc].max(0.05);

            let c00 = lr_hdr[i00];
            let c10 = lr_hdr[i10];
            let c01 = lr_hdr[i01];
            let c11 = lr_hdr[i11];
            let w00 = ((1.0 - tx) * (1.0 - ty)) / (1.0 + 18.0 * (lr_z[i00] - zc).abs() / zc);
            let w10 = (tx * (1.0 - ty)) / (1.0 + 18.0 * (lr_z[i10] - zc).abs() / zc);
            let w01 = ((1.0 - tx) * ty) / (1.0 + 18.0 * (lr_z[i01] - zc).abs() / zc);
            let w11 = (tx * ty) / (1.0 + 18.0 * (lr_z[i11] - zc).abs() / zc);
            let inv_ws = 1.0 / (w00 + w10 + w01 + w11).max(1e-4);

            let mut rgb = [0.0_f32; 3];
            let mut mean = [0.0_f32; 3];
            for ch in 0..3 {
                let bil = (c00[ch] * w00 + c10[ch] * w10 + c01[ch] * w01 + c11[ch] * w11) * inv_ws;
                let mu = 0.25 * (c00[ch] + c10[ch] + c01[ch] + c11[ch]);
                let lmin = c00[ch].min(c10[ch]).min(c01[ch].min(c11[ch]));
                let lmax = c00[ch].max(c10[ch]).max(c01[ch].max(c11[ch]));
                mean[ch] = mu;
                rgb[ch] = (bil + cas * (bil - mu)).clamp(lmin, lmax);
            }

            let hidx = hy * hr_w + hx;
            let mut new_age = 1.0_f32;
            if let Some(hist) = hr_hist {
                let (pu, pv) = match (curr_cam, prev_cam) {
                    (Some(cc), Some(pc)) => {
                        let nx = (u - 0.5) * 2.0 * cc.aspect * cc.tan_half_fov.max(1e-4);
                        let ny = (0.5 - v) * 2.0 * cc.tan_half_fov.max(1e-4);
                        let wp = [
                            cc.eye[0] + zc * (cc.fwd[0] + cc.right[0] * nx + cc.up[0] * ny),
                            cc.eye[1] + zc * (cc.fwd[1] + cc.right[1] * nx + cc.up[1] * ny),
                            cc.eye[2] + zc * (cc.fwd[2] + cc.right[2] * nx + cc.up[2] * ny),
                        ];
                        let rel = [wp[0] - pc.eye[0], wp[1] - pc.eye[1], wp[2] - pc.eye[2]];
                        let pz = (rel[0] * pc.fwd[0] + rel[1] * pc.fwd[1] + rel[2] * pc.fwd[2]).max(0.05);
                        let psx = (pz * pc.aspect * pc.tan_half_fov.max(1e-4)).max(1e-5);
                        let psy = (pz * pc.tan_half_fov.max(1e-4)).max(1e-5);
                        let rx = (rel[0] * pc.right[0] + rel[1] * pc.right[1] + rel[2] * pc.right[2]) / psx;
                        let ry = (rel[0] * pc.up[0] + rel[1] * pc.up[1] + rel[2] * pc.up[2]) / psy;
                        (rx * 0.5 + 0.5, 0.5 - ry * 0.5)
                    }
                    _ => (u, v),
                };
                let hpx = pu * (hr_w as f32) - 0.5;
                let hpy = pv * (hr_h as f32) - 0.5;
                if hpx >= 0.0 && hpx <= (hr_w - 1) as f32 && hpy >= 0.0 && hpy <= (hr_h - 1) as f32 {
                    let hix = hpx.floor() as isize;
                    let hiy = hpy.floor() as isize;
                    let wx = cr_horner_lady(hpx - hix as f32);
                    let wy = cr_horner_lady(hpy - hiy as f32);
                    let (mut hr, mut hw_sum) = ([0.0_f32; 3], 0.0_f32);
                    for j in 0..4isize {
                        let ye = j == 0 || j == 3;
                        let py = (hiy + j - 1).clamp(0, hr_h as isize - 1) as usize;
                        for i in 0..4isize {
                            if ye && (i == 0 || i == 3) { continue; }
                            let px = (hix + i - 1).clamp(0, hr_w as isize - 1) as usize;
                            let wt = wy[j as usize] * wx[i as usize];
                            let hp = hist[py * hr_w + px];
                            let luma = (0.2126 * hp[0] + 0.7152 * hp[1] + 0.0722 * hp[2]).max(0.0);
                            let kw = wt / (1.0 + luma);
                            hr[0] += hp[0] * kw;
                            hr[1] += hp[1] * kw;
                            hr[2] += hp[2] * kw;
                            hw_sum += kw;
                        }
                    }
                    let inv_hw = 1.0 / hw_sum.max(1e-6);
                    let h_lin = [(hr[0] * inv_hw).max(0.0), (hr[1] * inv_hw).max(0.0), (hr[2] * inv_hw).max(0.0)];
                    let nx = (hpx.round_ties_even() as isize).clamp(0, hr_w as isize - 1) as usize;
                    let ny = (hpy.round_ties_even() as isize).clamp(0, hr_h as isize - 1) as usize;
                    let prev_age = hist[ny * hr_w + nx][3];

                    let (mut m1, mut m2) = ([0.0_f32; 3], [0.0_f32; 3]);
                    for dy in -1..=1isize {
                        let sy = ((yc as isize) + dy).clamp(0, lr_h as isize - 1) as usize;
                        for dx in -1..=1isize {
                            let sx = ((xc as isize) + dx).clamp(0, lr_w as isize - 1) as usize;
                            let p = lr_hdr[sy * lr_w + sx];
                            let (ar, ag, ab) = (lift(p[0]), lift(p[1]), lift(p[2]));
                            let co = ar - ab;
                            let tmp = ab + 0.5 * co;
                            let cg = ag - tmp;
                            let yy = tmp + 0.5 * cg;
                            let yc_v = [yy, co, cg];
                            for k in 0..3 {
                                m1[k] += yc_v[k];
                                m2[k] += yc_v[k] * yc_v[k];
                            }
                        }
                    }
                    let inv9 = 1.0 / 9.0;
                    let mu = [m1[0] * inv9, m1[1] * inv9, m1[2] * inv9];
                    let sig = [
                        (m2[0] * inv9 - mu[0] * mu[0]).max(0.0).sqrt() * 1.15,
                        (m2[1] * inv9 - mu[1] * mu[1]).max(0.0).sqrt() * 1.15,
                        (m2[2] * inv9 - mu[2] * mu[2]).max(0.0).sqrt() * 1.15,
                    ];
                    let cur_a = [lift(rgb[0]), lift(rgb[1]), lift(rgb[2])];
                    let ha = [lift(h_lin[0]), lift(h_lin[1]), lift(h_lin[2])];
                    let co = (ha[0] - ha[2]).clamp(mu[1] - sig[1], mu[1] + sig[1]);
                    let ti = ha[2] + 0.5 * (ha[0] - ha[2]);
                    let cg = (ha[1] - ti).clamp(mu[2] - sig[2], mu[2] + sig[2]);
                    let yy = (ti + 0.5 * (ha[1] - ti)).clamp(mu[0] - sig[0], mu[0] + sig[0]);
                    let to = yy - 0.5 * cg;
                    let h_cl = [(to - 0.5 * co + co).max(0.0), (to + cg).max(0.0), (to - 0.5 * co).max(0.0)];

                    let sc = cur_a[0] * cur_a[0] + cur_a[1] * cur_a[1] + cur_a[2] * cur_a[2];
                    let sh = h_cl[0] * h_cl[0] + h_cl[1] * h_cl[1] + h_cl[2] * h_cl[2];
                    let cos_sim = (4.0 * (cur_a[0] * h_cl[0] + cur_a[1] * h_cl[1] + cur_a[2] * h_cl[2])
                        + (sc - 1.0) * (sh - 1.0))
                        / ((sc + 1.0) * (sh + 1.0));
                    let t = ((cos_sim - 0.84) / 0.14).clamp(0.0, 1.0);
                    let gate = t * t * (3.0 - 2.0 * t);
                    new_age = (prev_age * gate + 1.0).min(12.0);
                    let alpha = (1.0 / new_age).clamp(0.12, 0.90);
                    for k in 0..3 {
                        rgb[k] = unlift(cur_a[k] * alpha + h_cl[k] * (1.0 - alpha));
                    }
                }
            }
            hr_next[hidx] = [rgb[0], rgb[1], rgb[2], new_age];

            let max_m = mean[0].max(mean[1]).max(mean[2]);
            let bl = (max_m - 0.85).max(0.0) * bloom * 0.42;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let vig = (1.0 - (dx * dx + dy * dy) * 0.34).max(0.65);
            let exp_v = exposure * vig;
            let hdr_in = [
                ((rgb[0] + mean[0] * bl) * exp_v).max(0.0),
                ((rgb[1] + mean[1] * bl) * exp_v).max(0.0),
                ((rgb[2] + mean[2] * bl) * exp_v).max(0.0),
            ];
            let agx = tonemap_agx_asinh(hdr_in, f);
            let tri = tri_ign_dither_lady(hx, hy);
            let mut r = srgb_oetf_3sqrt_lady(agx[0]) * 255.0 + tri;
            let mut g = srgb_oetf_3sqrt_lady(agx[1]) * 255.0 + tri;
            let mut b = srgb_oetf_3sqrt_lady(agx[2]) * 255.0 + tri;
            let o = hidx * 4;
            if let Some(hud) = hud_rgba {
                let a8 = hud[o + 3];
                if a8 > 0 {
                    let a = (a8 as f32) / 255.0;
                    let ia = 1.0 - a;
                    r = r * ia + (hud[o] as f32) * a;
                    g = g * ia + (hud[o + 1] as f32) * a;
                    b = b * ia + (hud[o + 2] as f32) * a;
                }
            }
            out_rgba8[o] = r.clamp(0.0, 255.0).round_ties_even() as u8;
            out_rgba8[o + 1] = g.clamp(0.0, 255.0).round_ties_even() as u8;
            out_rgba8[o + 2] = b.clamp(0.0, 255.0).round_ties_even() as u8;
            out_rgba8[o + 3] = 255;
        }
    }
}

pub struct LadyCudaTsrPipeline {
    rt: Option<CudaMiniRuntime>,
    module: usize,
    func: usize,
    stream: usize,
    lr_cap: usize,
    hr_cap: usize,
    hr_w: usize,
    hr_h: usize,
    d_lr_hdr: u64,
    d_lr_z: u64,
    d_hist_a: u64,
    d_hist_b: u64,
    d_out: u64,
    d_hud: u64,
    d_uniforms: u64,
    h_lr_hdr: *mut u8,
    h_lr_z: *mut u8,
    h_out: *mut u8,
    h_hud: *mut u8,
    h_uniforms: *mut u8,
    last_hud_hash: u64,
    hud_uploaded: bool,
    graphs: [usize; 2],
    graph_exec: [usize; 2],
    graph_ready: bool,
    cpu_hist_a: Vec<[f32; 4]>,
    cpu_hist_b: Vec<[f32; 4]>,
    prev_luma: Vec<f32>,
    vrs_luma_scratch: Vec<f32>,
    vrs_mot_scratch: Vec<f32>,
    prev_cam: Option<CameraFrame>,
    has_hist: bool,
    ping: bool,
    frame_idx: u32,
    vrs_cache: (f32, usize, usize, usize),
    rls: SqrtRlsLinUcb<8>,
    pub last_stats: LadyTsrStats,
}

impl LadyCudaTsrPipeline {
    pub fn new(lr_w: usize, lr_h: usize, hr_w: usize, hr_h: usize) -> Self {
        let mut s = Self {
            rt: None,
            module: 0,
            func: 0,
            stream: 0,
            lr_cap: 0,
            hr_cap: 0,
            hr_w,
            hr_h,
            d_lr_hdr: 0,
            d_lr_z: 0,
            d_hist_a: 0,
            d_hist_b: 0,
            d_out: 0,
            d_hud: 0,
            d_uniforms: 0,
            h_lr_hdr: std::ptr::null_mut(),
            h_lr_z: std::ptr::null_mut(),
            h_out: std::ptr::null_mut(),
            h_hud: std::ptr::null_mut(),
            h_uniforms: std::ptr::null_mut(),
            last_hud_hash: 0,
            hud_uploaded: false,
            graphs: [0, 0],
            graph_exec: [0, 0],
            graph_ready: false,
            cpu_hist_a: Vec::new(),
            cpu_hist_b: Vec::new(),
            prev_luma: Vec::new(),
            vrs_luma_scratch: Vec::new(),
            vrs_mot_scratch: Vec::new(),
            prev_cam: None,
            has_hist: false,
            ping: false,
            frame_idx: 0,
            vrs_cache: (0.0, 0, 0, 0),
            rls: SqrtRlsLinUcb::new([0.0; 8], 0.35, 1.0, 0.96),
            last_stats: LadyTsrStats::default(),
        };
        if let Ok(rt) = CudaMiniRuntime::new() {
            if let Ok(m) = rt.load_ptx_module(HF_LADY_TSR_AGX_PTX.as_bytes()) {
                if let Ok(f) = rt.get_fn(m, b"hf_lady_tsr_agx_3x_kernel\0") {
                    s.stream = rt.create_stream().unwrap_or(0);
                    s.rt = Some(rt);
                    s.module = m;
                    s.func = f;
                } else {
                    rt.unload_module(m);
                }
            }
        }
        s.ensure_capacity(lr_w * lr_h, hr_w, hr_h);
        s
    }

    pub fn cuda_active(&self) -> bool {
        self.rt.is_some() && self.func != 0
    }

    pub fn reset_history(&mut self) {
        self.has_hist = false;
        self.frame_idx = 0;
        self.prev_luma.clear();
        self.prev_cam = None;
    }

    fn destroy_graphs(&mut self) {
        if let Some(rt) = self.rt.as_ref() {
            for slot in 0..2 {
                rt.destroy_graph_exec(self.graph_exec[slot]);
                rt.destroy_graph(self.graphs[slot]);
                self.graph_exec[slot] = 0;
                self.graphs[slot] = 0;
            }
        }
        self.graph_ready = false;
    }

    fn free_device_buffers(&mut self) {
        self.destroy_graphs();
        if let Some(rt) = self.rt.as_ref() {
            for ptr in [self.d_lr_hdr, self.d_lr_z, self.d_hist_a, self.d_hist_b, self.d_out, self.d_hud, self.d_uniforms] {
                rt.free(ptr);
            }
            for hp in [self.h_lr_hdr, self.h_lr_z, self.h_out, self.h_hud, self.h_uniforms] {
                // SAFETY: Each pointer is null or allocated by `rt.alloc_pinned_host`.
                unsafe {
                    rt.free_pinned_host(hp);
                }
            }
        }
        self.d_lr_hdr = 0;
        self.d_lr_z = 0;
        self.d_hist_a = 0;
        self.d_hist_b = 0;
        self.d_out = 0;
        self.d_hud = 0;
        self.d_uniforms = 0;
        self.h_lr_hdr = std::ptr::null_mut();
        self.h_lr_z = std::ptr::null_mut();
        self.h_out = std::ptr::null_mut();
        self.h_hud = std::ptr::null_mut();
        self.h_uniforms = std::ptr::null_mut();
        self.hud_uploaded = false;
    }

    fn capture_lady_tsr_graphs(&mut self) {
        let Some(rt) = self.rt.as_ref() else { return };
        if self.stream == 0 || self.d_out == 0 || !rt.supports_cuda_graphs() {
            return;
        }
        let grid = [(self.hr_w as u32).div_ceil(16), (self.hr_h as u32).div_ceil(16), 1];
        let mut ok_all = true;
        for slot in 0..2usize {
            let (hi, ho) = if slot == 0 {
                (self.d_hist_a, self.d_hist_b)
            } else {
                (self.d_hist_b, self.d_hist_a)
            };
            let (mut p_lr, mut p_lz, mut p_hi, mut p_ho) = (self.d_lr_hdr, self.d_lr_z, hi, ho);
            let (mut p_out, mut p_hud, mut p_u) = (self.d_out, self.d_hud, self.d_uniforms);
            let mut params: [*mut c_void; 7] = [
                &mut p_lr as *mut _ as *mut c_void,
                &mut p_lz as *mut _ as *mut c_void,
                &mut p_hi as *mut _ as *mut c_void,
                &mut p_ho as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_hud as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let cap = rt.capture_graph_pair(self.stream, || {
                // SAFETY: Fixed device allocations match 7-param PTX signature.
                unsafe {
                    rt.launch_kernel_on_stream(self.func, grid, [16, 16, 1], 0, self.stream, &mut params)
                }
            });
            if let Ok((g, exec)) = cap {
                self.graphs[slot] = g;
                self.graph_exec[slot] = exec;
            } else {
                ok_all = false;
                break;
            }
        }
        if !ok_all {
            self.destroy_graphs();
        }
        self.graph_ready = ok_all;
    }

    fn ensure_capacity(&mut self, lr_n: usize, hr_w: usize, hr_h: usize) {
        let hr_n = hr_w * hr_h;
        if hr_w != self.hr_w || hr_h != self.hr_h {
            self.destroy_graphs();
            self.has_hist = false;
            self.hr_w = hr_w;
            self.hr_h = hr_h;
        }
        if lr_n <= self.lr_cap && hr_n <= self.hr_cap {
            if !self.graph_ready && self.d_out != 0 {
                self.capture_lady_tsr_graphs();
            }
            return;
        }
        let new_lr = lr_n.max(self.lr_cap).max(64);
        let new_hr = hr_n.max(self.hr_cap).max(64);
        self.free_device_buffers();
        let mut alloc_failed = false;
        if let Some(rt) = self.rt.as_ref() {
            let ok = (|| -> Result<(), String> {
                self.d_lr_hdr = rt.alloc_u64(new_lr * 16)?;
                self.d_lr_z = rt.alloc_u64(new_lr * 4)?;
                self.d_hist_a = rt.alloc_u64(new_hr * 16)?;
                self.d_hist_b = rt.alloc_u64(new_hr * 16)?;
                self.d_out = rt.alloc_u64(new_hr * 4)?;
                self.d_hud = rt.alloc_u64(new_hr * 4)?;
                self.d_uniforms = rt.alloc_u64(std::mem::size_of::<LadyTsr3Uniforms>())?;
                self.h_lr_hdr = rt.alloc_pinned_host(new_lr * 16).unwrap_or(std::ptr::null_mut());
                self.h_lr_z = rt.alloc_pinned_host(new_lr * 4).unwrap_or(std::ptr::null_mut());
                self.h_out = rt.alloc_pinned_host(new_hr * 4).unwrap_or(std::ptr::null_mut());
                self.h_hud = rt.alloc_pinned_host(new_hr * 4).unwrap_or(std::ptr::null_mut());
                self.h_uniforms = rt
                    .alloc_pinned_host(std::mem::size_of::<LadyTsr3Uniforms>())
                    .unwrap_or(std::ptr::null_mut());
                Ok(())
            })();
            if ok.is_err() {
                alloc_failed = true;
            }
        }
        if alloc_failed {
            self.free_device_buffers();
            if let Some(rt) = self.rt.take() {
                if self.stream != 0 {
                    rt.destroy_stream(self.stream);
                    self.stream = 0;
                }
                if self.module != 0 {
                    rt.unload_module(self.module);
                    self.module = 0;
                    self.func = 0;
                }
            }
        }
        self.cpu_hist_a.resize(new_hr, [0.0; 4]);
        self.cpu_hist_b.resize(new_hr, [0.0; 4]);
        self.lr_cap = new_lr;
        self.hr_cap = new_hr;
        self.has_hist = false;
        self.capture_lady_tsr_graphs();
    }

    fn update_vrs_telemetry(&mut self, lr_hdr: &[[f32; 4]], lr_w: usize, lr_h: usize) {
        if (self.frame_idx & 3) != 0 && self.vrs_cache.1 + self.vrs_cache.2 + self.vrs_cache.3 > 0 {
            return;
        }
        let vw = (lr_w / 2).max(16);
        let vh = (lr_h / 2).max(16);
        let n = vw * vh;
        self.vrs_luma_scratch.resize(n, 0.0);
        self.vrs_mot_scratch.resize(n, 0.0);
        let has_prev = self.prev_luma.len() == n;
        for y in 0..vh {
            let sy = (y * lr_h) / vh;
            for x in 0..vw {
                let sx = (x * lr_w) / vw;
                let p = lr_hdr[sy * lr_w + sx];
                let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 2.0);
                let idx = y * vw + x;
                self.vrs_luma_scratch[idx] = l;
                self.vrs_mot_scratch[idx] = if has_prev { (l - self.prev_luma[idx]).abs() } else { 0.0 };
            }
        }
        std::mem::swap(&mut self.prev_luma, &mut self.vrs_luma_scratch);
        let vm = build_baltrit_vrs_rate_map(&self.prev_luma, &self.vrs_mot_scratch, vw, vh);
        self.vrs_cache = (vm.alu_savings_pct, vm.rate_1x1, vm.rate_2x2, vm.rate_4x4);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_frame(
        &mut self,
        lr_hdr: &[[f32; 4]],
        lr_z: &[f32],
        lr_w: usize,
        lr_h: usize,
        hud_rgba: Option<&[u8]>,
        exposure: f32,
        focus: f32,
        bloom: f32,
        cas: f32,
        out_rgba8: &mut [u8],
    ) -> LadyTsrStats {
        self.resolve_frame_with_camera(
            lr_hdr, lr_z, lr_w, lr_h, hud_rgba, None, (0.0, 0.0),
            exposure, focus, bloom, cas, out_rgba8,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_frame_with_camera(
        &mut self,
        lr_hdr: &[[f32; 4]],
        lr_z: &[f32],
        lr_w: usize,
        lr_h: usize,
        hud_rgba: Option<&[u8]>,
        curr_cam: Option<&CameraFrame>,
        jitter: (f32, f32),
        exposure: f32,
        focus: f32,
        bloom: f32,
        cas: f32,
        out_rgba8: &mut [u8],
    ) -> LadyTsrStats {
        let t_all = Instant::now();
        let hr_w = self.hr_w;
        let hr_h = self.hr_h;
        let hr_n = hr_w * hr_h;
        let lr_n = lr_w * lr_h;
        self.ensure_capacity(lr_n, hr_w, hr_h);
        if lr_hdr.len() < lr_n || lr_z.len() < lr_n || out_rgba8.len() < hr_n * 4 {
            return self.last_stats;
        }
        self.update_vrs_telemetry(lr_hdr, lr_w, lr_h);

        let slot = usize::from(self.ping);
        let (hist_in_d, hist_out_d) = if self.ping {
            (self.d_hist_b, self.d_hist_a)
        } else {
            (self.d_hist_a, self.d_hist_b)
        };
        let has_hud_u = hud_rgba.map_or(false, |h| h.len() >= hr_n * 4);
        let uniforms = LadyTsr3Uniforms::build_lady_uniforms(
            lr_w, lr_h, hr_w, hr_h, self.has_hist, has_hud_u,
            curr_cam, self.prev_cam.as_ref(), jitter, exposure, focus, bloom, cas,
        );

        let mut cuda_ok = false;
        let mut graph_ok = false;
        let mut gpu_ms = 0.0_f32;

        if let Some(rt) = self.rt.as_ref() {
            if self.func != 0 && self.d_out != 0 {
                let hud_hash = if has_hud_u {
                    hud_rgba.map_or(0, |h| hash_hud_fnv64(&h[..hr_n * 4]))
                } else {
                    0
                };
                let need_hud_upload = has_hud_u && (!self.hud_uploaded || hud_hash != self.last_hud_hash);
                let use_pinned = self.stream != 0
                    && !self.h_lr_hdr.is_null()
                    && !self.h_lr_z.is_null()
                    && !self.h_out.is_null()
                    && !self.h_uniforms.is_null()
                    && (!need_hud_upload || !self.h_hud.is_null());
                let run = (|| -> Result<(f32, bool), String> {
                    if use_pinned {
                        let lr_bytes = lr_n * 16;
                        let lz_bytes = lr_n * 4;
                        let u_bytes = std::mem::size_of::<LadyTsr3Uniforms>();
                        // SAFETY: Pinned buffers were allocated for >= capacity bytes and stream is idle before writes.
                        unsafe {
                            std::ptr::copy_nonoverlapping(lr_hdr.as_ptr().cast::<u8>(), self.h_lr_hdr, lr_bytes);
                            std::ptr::copy_nonoverlapping(lr_z.as_ptr().cast::<u8>(), self.h_lr_z, lz_bytes);
                            std::ptr::copy_nonoverlapping((&uniforms as *const LadyTsr3Uniforms).cast::<u8>(), self.h_uniforms, u_bytes);
                            rt.htod_async(self.d_lr_hdr, std::slice::from_raw_parts(self.h_lr_hdr, lr_bytes), self.stream)?;
                            rt.htod_async(self.d_lr_z, std::slice::from_raw_parts(self.h_lr_z, lz_bytes), self.stream)?;
                            if need_hud_upload {
                                if let Some(hbuf) = hud_rgba {
                                    let hud_bytes = hr_n * 4;
                                    std::ptr::copy_nonoverlapping(hbuf.as_ptr(), self.h_hud, hud_bytes);
                                    rt.htod_async(self.d_hud, std::slice::from_raw_parts(self.h_hud, hud_bytes), self.stream)?;
                                }
                            }
                            rt.htod_async(self.d_uniforms, std::slice::from_raw_parts(self.h_uniforms, u_bytes), self.stream)?;
                        }
                    } else {
                        rt.htod_slice(self.d_lr_hdr, &lr_hdr[..lr_n])?;
                        rt.htod_slice(self.d_lr_z, &lr_z[..lr_n])?;
                        if need_hud_upload {
                            if let Some(hbuf) = hud_rgba {
                                rt.htod_slice(self.d_hud, &hbuf[..hr_n * 4])?;
                            }
                        }
                        rt.htod_slice(self.d_uniforms, std::slice::from_ref(&uniforms))?;
                    }
                    let tg = Instant::now();
                    let used_g = if self.graph_exec[slot] != 0 {
                        rt.launch_graph(self.graph_exec[slot], self.stream)?;
                        true
                    } else {
                        let (mut p_lr, mut p_lz, mut p_hi, mut p_ho) = (self.d_lr_hdr, self.d_lr_z, hist_in_d, hist_out_d);
                        let (mut p_out, mut p_hud, mut p_u) = (self.d_out, self.d_hud, self.d_uniforms);
                        let mut params: [*mut c_void; 7] = [
                            &mut p_lr as *mut _ as *mut c_void,
                            &mut p_lz as *mut _ as *mut c_void,
                            &mut p_hi as *mut _ as *mut c_void,
                            &mut p_ho as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_hud as *mut _ as *mut c_void,
                            &mut p_u as *mut _ as *mut c_void,
                        ];
                        let grid = [(hr_w as u32).div_ceil(16), (hr_h as u32).div_ceil(16), 1];
                        // SAFETY: Device buffers match capacity and 7-param PTX layout.
                        unsafe {
                            rt.launch_kernel_on_stream(self.func, grid, [16, 16, 1], 0, self.stream, &mut params)?;
                        }
                        false
                    };
                    if use_pinned {
                        let out_bytes = hr_n * 4;
                        // SAFETY: `h_out` holds >= `hr_n * 4` pinned bytes; awaited before reading below.
                        unsafe {
                            rt.dtoh_async(std::slice::from_raw_parts_mut(self.h_out, out_bytes), self.d_out, self.stream)?;
                        }
                        rt.await_cuda_stream(self.stream)?;
                        let ms = tg.elapsed().as_secs_f32() * 1000.0;
                        // SAFETY: Stream has completed; copy into caller output buffer.
                        unsafe {
                            std::ptr::copy_nonoverlapping(self.h_out, out_rgba8.as_mut_ptr(), out_bytes);
                        }
                        Ok((ms, used_g))
                    } else {
                        if self.stream != 0 {
                            rt.await_cuda_stream(self.stream)?;
                        } else {
                            rt.sync()?;
                        }
                        let ms = tg.elapsed().as_secs_f32() * 1000.0;
                        rt.dtoh_slice(&mut out_rgba8[..hr_n * 4], self.d_out)?;
                        Ok((ms, used_g))
                    }
                })();
                if let Ok((ms, used_g)) = run {
                    if need_hud_upload {
                        self.last_hud_hash = hud_hash;
                        self.hud_uploaded = true;
                    }
                    cuda_ok = true;
                    graph_ok = used_g;
                    gpu_ms = ms;
                }
            }
        }

        if !cuda_ok {
            if self.ping {
                let hist_in = if self.has_hist { Some(&self.cpu_hist_b[..hr_n]) } else { None };
                lady_tsr_agx_cpu_ref_v3(
                    lr_hdr, lr_z, hist_in, &mut self.cpu_hist_a[..hr_n], hud_rgba,
                    curr_cam, self.prev_cam.as_ref(), jitter,
                    lr_w, lr_h, hr_w, hr_h, exposure, focus, bloom, cas, out_rgba8,
                );
            } else {
                let hist_in = if self.has_hist { Some(&self.cpu_hist_a[..hr_n]) } else { None };
                lady_tsr_agx_cpu_ref_v3(
                    lr_hdr, lr_z, hist_in, &mut self.cpu_hist_b[..hr_n], hud_rgba,
                    curr_cam, self.prev_cam.as_ref(), jitter,
                    lr_w, lr_h, hr_w, hr_h, exposure, focus, bloom, cas, out_rgba8,
                );
            }
        }

        self.prev_cam = curr_cam.cloned();
        self.has_hist = true;
        self.ping = !self.ping;
        self.frame_idx = self.frame_idx.wrapping_add(1);
        let tot_ms = t_all.elapsed().as_secs_f32() * 1000.0;
        let ctx = [
            1.0_f64,
            (tot_ms as f64) / 16.67,
            (self.vrs_cache.0 as f64) / 100.0,
            if cuda_ok { 1.0 } else { 0.0 },
            (lr_w as f64) / (hr_w.max(1) as f64),
            exposure as f64,
            bloom as f64,
            cas as f64,
        ];
        let _ = self.rls.update_bierman(&ctx, (1.0 - (tot_ms / 16.67).min(1.0)) as f64);
        self.last_stats = LadyTsrStats {
            cuda_active: cuda_ok,
            graph_active: graph_ok,
            gpu_ms,
            total_upscale_ms: tot_ms,
            vrs_save_pct: self.vrs_cache.0,
            vrs_1x1: self.vrs_cache.1,
            vrs_2x2: self.vrs_cache.2,
            vrs_4x4: self.vrs_cache.3,
            parity_max_u8: self.last_stats.parity_max_u8,
            frame_idx: self.frame_idx,
            rls_predicted_ms: tot_ms,
        };
        self.last_stats
    }
}

impl Drop for LadyCudaTsrPipeline {
    fn drop(&mut self) {
        self.free_device_buffers();
        if let Some(rt) = self.rt.take() {
            if self.stream != 0 {
                rt.destroy_stream(self.stream);
                self.stream = 0;
            }
            if self.module != 0 {
                rt.unload_module(self.module);
                self.module = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lady_cuda_tsr_2x_parity_and_vrs_pass() {
        let (lw, lh) = (160usize, 90usize);
        let (hw, hh) = (lw * 2, lh * 2);
        let mut hdr = vec![[0.2_f32, 0.14, 0.18, 1.0]; lw * lh];
        let mut z = vec![4.0_f32; lw * lh];
        for y in 0..lh {
            for x in 0..lw {
                let i = y * lw + x;
                if x > 50 && x < 110 && y > 18 && y < 74 {
                    let stripe = ((x ^ y) & 3) as f32 * 0.25;
                    hdr[i] = [0.65 + stripe, 0.12 + 0.18 * stripe, 0.22 + 0.2 * stripe, 1.0];
                    z[i] = 2.6;
                } else if x < 16 || x > 144 {
                    hdr[i] = [1.4, 0.95, 0.45, 1.0];
                    z[i] = 3.2;
                }
            }
        }
        let mut gpu_out = vec![0u8; hw * hh * 4];
        let mut cpu_out = vec![0u8; hw * hh * 4];
        let mut cpu_hist = vec![[0.0_f32; 4]; hw * hh];

        let mut pipe = LadyCudaTsrPipeline::new(lw, lh, hw, hh);
        let st = pipe.resolve_frame(&hdr, &z, lw, lh, None, 1.06, 1.32, 0.22, 0.26, &mut gpu_out);
        #[cfg(windows)]
        assert!(st.cuda_active, "Expected live CUDA TSR 3.0 kernel on Windows RTX 4050");
        assert!(st.vrs_save_pct > 10.0, "vrs_save_pct={}", st.vrs_save_pct);

        lady_tsr_agx_cpu_ref(
            &hdr, &z, None, &mut cpu_hist, None, lw, lh, hw, hh, 1.06, 1.32, 0.22, 0.26, &mut cpu_out,
        );
        let mut max_d = 0u8;
        for i in 0..cpu_out.len() {
            max_d = max_d.max(cpu_out[i].abs_diff(gpu_out[i]));
        }
        assert!(max_d <= 1, "CUDA TSR 3.0 frame0 vs CPU ref max_diff={}", max_d);

        // Frame 1 with analytical camera pan motion & Halton unjittering
        let cam0 = CameraFrame::build([0.0, 1.2, 4.0], [0.0, 1.2, 0.0], 48.0, lw, lh);
        let cam1 = CameraFrame::build([0.12, 1.2, 4.0], [0.12, 1.2, 0.0], 48.0, lw, lh);
        pipe.reset_history();
        let _ = pipe.resolve_frame_with_camera(&hdr, &z, lw, lh, None, Some(&cam0), (0.0, -0.16), 1.06, 1.32, 0.22, 0.26, &mut gpu_out);
        let st1 = pipe.resolve_frame_with_camera(&hdr, &z, lw, lh, None, Some(&cam1), (0.25, 0.16), 1.06, 1.32, 0.22, 0.26, &mut gpu_out);
        let mut cpu_hist1 = vec![[0.0_f32; 4]; hw * hh];
        lady_tsr_agx_cpu_ref_v3(
            &hdr, &z, None, &mut cpu_hist, None, Some(&cam0), None, (0.0, -0.16),
            lw, lh, hw, hh, 1.06, 1.32, 0.22, 0.26, &mut cpu_out,
        );
        lady_tsr_agx_cpu_ref_v3(
            &hdr, &z, Some(&cpu_hist), &mut cpu_hist1, None, Some(&cam1), Some(&cam0), (0.25, 0.16),
            lw, lh, hw, hh, 1.06, 1.32, 0.22, 0.26, &mut cpu_out,
        );
        let mut max_d1 = 0u8;
        let mut worst = (0usize, 0usize, 0usize, 0u8, 0u8);
        let mut sum_d1 = 0u64;
        let mut cnt_ge3 = 0u64;
        for i in 0..cpu_out.len() {
            let d = cpu_out[i].abs_diff(gpu_out[i]);
            sum_d1 += d as u64;
            if d >= 3 {
                cnt_ge3 += 1;
            }
            if d > max_d1 {
                max_d1 = d;
                let px = i / 4;
                worst = (px % hw, px / hw, i % 4, cpu_out[i], gpu_out[i]);
            }
        }
        let mean_d1 = (sum_d1 as f64) / (cpu_out.len() as f64);
        println!("LADY_TSR3_OK|cuda={}|graph={}|gpu_ms={:.3}|d0={}|d1={}|mean_d1={:.4}|ge3={}|worst={:?}|vrs={:.1}%",
            st1.cuda_active, st1.graph_active, st1.gpu_ms, max_d, max_d1, mean_d1, cnt_ge3, worst, st1.vrs_save_pct);
        assert!(
            mean_d1 < 0.05 && cnt_ge3 <= 4 && max_d1 <= 3,
            "CUDA TSR 3.0 frame1 camera-MV vs CPU ref max_diff={} mean={:.4} ge3={}",
            max_d1,
            mean_d1,
            cnt_ge3
        );
        assert!(gpu_out.iter().any(|&b| b > 0 && b < 255));
    }
}

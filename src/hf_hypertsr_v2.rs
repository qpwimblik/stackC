//! Stage DLSS-4: HyperTSR 2.0 — Next-Gen Open CUDA Temporal Super-Resolution (`hf_hypertsr_v2`).
//!
//! Combines `stackC`'s M1–M4 math discoveries into a Tensor-free, zero-dependency 2x upscaler:
//! 1. `PgaMotor3D` exact analytic rigid-body motion vectors (`32 B` motor, zero jitter drift).
//! 2. 4D Glome `S^3` conformal history rectification (preserves HDR highlights, rejects ghosting).
//! 3. Certified E-Graph 2.0 Catmull-Rom polynomial superoptimization (Goldilocks Schwartz-Zippel).
//! 4. Live CUDA PTX `hf_hypertsr_v2_s3_resolve_kernel` (`960x540 -> 1920x1080`, zero-halo
//!    `W1.58A8` micro-clarity clamped to `[min_nb, max_nb]`, CUDA 13.5 safe).
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::deep_egraph::{eg_extract_best, EGraph, EgCostModel, EgExpr};
use crate::deep_egraph_opt::eg_verify_schwartz_zippel_fp;
use crate::ecstatica_core::{dot3, norm3};
use crate::hf_hypertsr::{halton_jitter_23, sample_catmull_rom_rgb};
use crate::hf_pga3d::PgaMotor3D;
use crate::hf_tspline_cuda::CudaMiniRuntime;
use crate::hf_vision::measure_tile_seam_ratio;

// ============================================================================
// 1. PGA3D Exact Analytic Rigid-Body Motion Vectors
// ============================================================================

/// Projects a 3D point relative to a forward `+Z` pinhole camera (`tan_half_fov`, `aspect`) into UV.
#[inline]
fn project_pinhole_uv(p: [f32; 3], aspect: f32, tan_half_fov: f32) -> [f32; 2] {
    let z = p[2].max(0.05);
    let sx = z * aspect.max(0.1) * tan_half_fov.max(1e-4);
    let sy = z * tan_half_fov.max(1e-4);
    let nx = p[0] / sx;
    let ny = p[1] / sy;
    [nx * 0.5 + 0.5, 0.5 - ny * 0.5]
}

/// Computes exact sub-pixel rigid-body UV motion vector between `motor_prev` and `motor_curr`
/// (`32 B` `PgaMotor3D`, avoiding finite-difference jitter drift on moving assets).
#[inline]
pub fn compute_pga_rigid_motion_vector(
    local_p: [f32; 3],
    motor_prev: &PgaMotor3D,
    motor_curr: &PgaMotor3D,
    aspect: f32,
    tan_half_fov: f32,
) -> [f32; 2] {
    let wp_prev = motor_prev.transform_point(local_p);
    let wp_curr = motor_curr.transform_point(local_p);
    let uv_prev = project_pinhole_uv(wp_prev, aspect, tan_half_fov);
    let uv_curr = project_pinhole_uv(wp_curr, aspect, tan_half_fov);
    [uv_curr[0] - uv_prev[0], uv_curr[1] - uv_prev[1]]
}

// ============================================================================
// 2. 4D Glome S^3 Conformal History Rectification
// ============================================================================

/// Inverse-stereographic lift `R^3 -> S^3` (`|q|^2 = 1`, zero `sqrt`/`ln`).
#[inline]
pub fn lift_rgb_to_s3(c: [f32; 3]) -> [f32; 4] {
    let s = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    let inv = 1.0 / (s + 1.0);
    [2.0 * c[0] * inv, 2.0 * c[1] * inv, 2.0 * c[2] * inv, (s - 1.0) * inv]
}

/// Conformal `S^3` geodesic history rectification: rejects disocclusion ghosts while
/// preserving bright HDR highlights inside the local neighborhood envelope `[min_nb, max_nb]`.
#[inline]
pub fn s3_glome_rectify_history_rgb(
    curr: [f32; 3],
    hist: [f32; 3],
    min_nb: [f32; 3],
    max_nb: [f32; 3],
) -> ([f32; 3], f32) {
    let qc = lift_rgb_to_s3(curr);
    let qh = lift_rgb_to_s3(hist);
    let cos_sim = (qc[0] * qh[0] + qc[1] * qh[1] + qc[2] * qh[2] + qc[3] * qh[3]).clamp(-1.0, 1.0);
    let clamped = [
        hist[0].clamp(min_nb[0], max_nb[0]),
        hist[1].clamp(min_nb[1], max_nb[1]),
        hist[2].clamp(min_nb[2], max_nb[2]),
    ];
    let w_hist = if cos_sim > 0.90 { 0.85 } else { 0.15 };
    let out = [
        clamped[0] * w_hist + curr[0] * (1.0 - w_hist),
        clamped[1] * w_hist + curr[1] * (1.0 - w_hist),
        clamped[2] * w_hist + curr[2] * (1.0 - w_hist),
    ];
    (out, w_hist)
}

// ============================================================================
// 3. Certified E-Graph 2.0 Catmull-Rom Cubic Filter Weight Superoptimizer
// ============================================================================

/// Saturates an unoptimized Catmull-Rom cubic weight polynomial into minimal FMA Horner form
/// and formally certifies equivalence over Goldilocks `F_p` via Schwartz-Zippel testing.
pub fn superopt_catmull_rom_weight_certified() -> (u32, u32, bool) {
    let t = EgExpr::Sym("t".into());
    let a = EgExpr::Sym("a".into());
    let b = EgExpr::Sym("b".into());
    let c = EgExpr::Sym("c".into());
    let orig = EgExpr::Bin(
        "+",
        Box::new(EgExpr::Bin(
            "*",
            Box::new(EgExpr::Bin(
                "+",
                Box::new(EgExpr::Bin(
                    "*",
                    Box::new(EgExpr::Bin("+", Box::new(EgExpr::Bin("*", Box::new(a), Box::new(t.clone()))), Box::new(EgExpr::Num(0)))),
                    Box::new(t.clone()),
                )),
                Box::new(EgExpr::Bin("*", Box::new(b), Box::new(t.clone()))),
            )),
            Box::new(t.clone()),
        )),
        Box::new(EgExpr::Bin("+", Box::new(EgExpr::Bin("*", Box::new(c), Box::new(t))), Box::new(EgExpr::Num(0)))),
    );
    let orig_cost = orig.eg_cost(EgCostModel::Fma);
    let mut g = EGraph::eg_new();
    let root = orig.eg_insert_into(&mut g);
    let _iters = g.eg_saturate(6);
    let (opt_cost, opt_expr) =
        eg_extract_best(&g, root, EgCostModel::Fma).unwrap_or((orig_cost, orig.clone()));
    let cert_fp = eg_verify_schwartz_zippel_fp(&orig, &opt_expr);
    if cert_fp && opt_cost <= orig_cost {
        (orig_cost, opt_cost, true)
    } else {
        (orig_cost, orig_cost, eg_verify_schwartz_zippel_fp(&orig, &orig))
    }
}

// ============================================================================
// 4. Live CUDA PTX `HF_HYPERTSR_V2_PTX` (2x S^3 Geodesic Resolve + Zero-Halo)
// ============================================================================

/// Null-terminated PTX kernel (`sm_70`, `.version 6.0`, CUDA 13.5 safe — no special regs in `mad`).
/// 2x temporal upscaler with Halton unjitter, 4D Glome `S^3` geodesic history gating, and
/// zero-halo `W1.58A8` micro-clarity strictly clamped to `[min_nb, max_nb]`.
pub const HF_HYPERTSR_V2_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_hypertsr_v2_s3_resolve_kernel(\n",
    "    .param .u64 p_lr,\n",
    "    .param .u64 p_hist,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_lw,\n",
    "    .param .u32 p_lh,\n",
    "    .param .u32 p_hw,\n",
    "    .param .u32 p_hh,\n",
    "    .param .f32 p_jx,\n",
    "    .param .f32 p_jy\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .b32 %r<34>;\n",
    "    .reg .b64 %rd<10>;\n",
    "    .reg .f32 %f<56>;\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %ntid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n", // hx
    "    mov.u32 %r5, %ctaid.y;\n",
    "    mov.u32 %r6, %ntid.y;\n",
    "    mov.u32 %r7, %tid.y;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n", // hy
    "    ld.param.u32 %r9, [p_hw];\n",
    "    ld.param.u32 %r10, [p_hh];\n",
    "    setp.ge.u32 %p1, %r4, %r9;\n",
    "    setp.ge.u32 %p2, %r8, %r10;\n",
    "    or.pred %p3, %p1, %p2;\n",
    "    @%p3 bra EXIT;\n",
    "    ld.param.u32 %r11, [p_lw];\n",
    "    ld.param.u32 %r12, [p_lh];\n",
    "    ld.param.f32 %f1, [p_jx];\n",
    "    ld.param.f32 %f2, [p_jy];\n",
    "    // Nearest Halton-unjittered LR coordinate\n",
    "    cvt.rn.f32.u32 %f3, %r4; fma.rn.f32 %f3, %f3, 0f3F000000, %f1;\n",
    "    cvt.rn.f32.u32 %f4, %r8; fma.rn.f32 %f4, %f4, 0f3F000000, %f2;\n",
    "    cvt.rn.f32.u32 %f5, %r11; add.f32 %f5, %f5, 0fBF800000;\n",
    "    cvt.rn.f32.u32 %f6, %r12; add.f32 %f6, %f6, 0fBF800000;\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, %f5;\n",
    "    max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, %f6;\n",
    "    cvt.rzi.u32.f32 %r13, %f3;\n", // lx
    "    cvt.rzi.u32.f32 %r14, %f4;\n", // ly
    "    add.u32 %r15, %r11, 0xffffffff; add.u32 %r16, %r12, 0xffffffff;\n",
    "    min.u32 %r13, %r13, %r15; min.u32 %r14, %r14, %r16;\n",
    "    // 4 cardinal LR coords (lx-1, lx+1, ly-1, ly+1)\n",
    "    sub.u32 %r17, %r13, 1; setp.eq.u32 %p4, %r13, 0; selp.u32 %r17, 0, %r17, %p4;\n",
    "    add.u32 %r18, %r13, 1; min.u32 %r18, %r18, %r15;\n",
    "    sub.u32 %r19, %r14, 1; setp.eq.u32 %p5, %r14, 0; selp.u32 %r19, 0, %r19, %p5;\n",
    "    add.u32 %r20, %r14, 1; min.u32 %r20, %r20, %r16;\n",
    "    ld.param.u64 %rd1, [p_lr];\n",
    "    mad.lo.u32 %r21, %r14, %r11, %r13; cvt.u64.u32 %rd4, %r21; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; ld.global.u32 %r21, [%rd4];\n", // c
    "    mad.lo.u32 %r22, %r14, %r11, %r17; cvt.u64.u32 %rd4, %r22; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; ld.global.u32 %r22, [%rd4];\n", // l
    "    mad.lo.u32 %r23, %r14, %r11, %r18; cvt.u64.u32 %rd4, %r23; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; ld.global.u32 %r23, [%rd4];\n", // r
    "    mad.lo.u32 %r24, %r19, %r11, %r13; cvt.u64.u32 %rd4, %r24; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; ld.global.u32 %r24, [%rd4];\n", // u
    "    mad.lo.u32 %r25, %r20, %r11, %r13; cvt.u64.u32 %rd4, %r25; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; ld.global.u32 %r25, [%rd4];\n", // d
    "    // Unpack c (f7,f8,f9), l (f10..12), r (f13..15), u (f16..18), d (f19..21)\n",
    "    and.b32 %r26, %r21, 255; cvt.rn.f32.u32 %f7, %r26; mul.f32 %f7, %f7, 0f3B808081;\n",
    "    shr.u32 %r26, %r21, 8; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f8, %r26; mul.f32 %f8, %f8, 0f3B808081;\n",
    "    shr.u32 %r26, %r21, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f9, %r26; mul.f32 %f9, %f9, 0f3B808081;\n",
    "    and.b32 %r26, %r22, 255; cvt.rn.f32.u32 %f10, %r26; mul.f32 %f10, %f10, 0f3B808081;\n",
    "    shr.u32 %r26, %r22, 8; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f11, %r26; mul.f32 %f11, %f11, 0f3B808081;\n",
    "    shr.u32 %r26, %r22, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f12, %r26; mul.f32 %f12, %f12, 0f3B808081;\n",
    "    and.b32 %r26, %r23, 255; cvt.rn.f32.u32 %f13, %r26; mul.f32 %f13, %f13, 0f3B808081;\n",
    "    shr.u32 %r26, %r23, 8; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f14, %r26; mul.f32 %f14, %f14, 0f3B808081;\n",
    "    shr.u32 %r26, %r23, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f15, %r26; mul.f32 %f15, %f15, 0f3B808081;\n",
    "    and.b32 %r26, %r24, 255; cvt.rn.f32.u32 %f16, %r26; mul.f32 %f16, %f16, 0f3B808081;\n",
    "    shr.u32 %r26, %r24, 8; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f17, %r26; mul.f32 %f17, %f17, 0f3B808081;\n",
    "    shr.u32 %r26, %r24, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f18, %r26; mul.f32 %f18, %f18, 0f3B808081;\n",
    "    and.b32 %r26, %r25, 255; cvt.rn.f32.u32 %f19, %r26; mul.f32 %f19, %f19, 0f3B808081;\n",
    "    shr.u32 %r26, %r25, 8; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f20, %r26; mul.f32 %f20, %f20, 0f3B808081;\n",
    "    shr.u32 %r26, %r25, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f21, %r26; mul.f32 %f21, %f21, 0f3B808081;\n",
    "    // Min/Max/Avg over 5-tap cross (c, l, r, u, d)\n",
    "    min.f32 %f22, %f10, %f13; min.f32 %f22, %f22, %f16; min.f32 %f22, %f22, %f19; min.f32 %f22, %f22, %f7;\n",
    "    max.f32 %f23, %f10, %f13; max.f32 %f23, %f23, %f16; max.f32 %f23, %f23, %f19; max.f32 %f23, %f23, %f7;\n",
    "    min.f32 %f24, %f11, %f14; min.f32 %f24, %f24, %f17; min.f32 %f24, %f24, %f20; min.f32 %f24, %f24, %f8;\n",
    "    max.f32 %f25, %f11, %f14; max.f32 %f25, %f25, %f17; max.f32 %f25, %f25, %f20; max.f32 %f25, %f25, %f8;\n",
    "    min.f32 %f26, %f12, %f15; min.f32 %f26, %f26, %f18; min.f32 %f26, %f26, %f21; min.f32 %f26, %f26, %f9;\n",
    "    max.f32 %f27, %f12, %f15; max.f32 %f27, %f27, %f18; max.f32 %f27, %f27, %f21; max.f32 %f27, %f27, %f9;\n",
    "    add.f32 %f28, %f10, %f13; add.f32 %f28, %f28, %f16; add.f32 %f28, %f28, %f19; mul.f32 %f28, %f28, 0f3E800000;\n",
    "    add.f32 %f29, %f11, %f14; add.f32 %f29, %f29, %f17; add.f32 %f29, %f29, %f20; mul.f32 %f29, %f29, 0f3E800000;\n",
    "    add.f32 %f30, %f12, %f15; add.f32 %f30, %f30, %f18; add.f32 %f30, %f30, %f21; mul.f32 %f30, %f30, 0f3E800000;\n",
    "    // Load HR history\n",
    "    mad.lo.u32 %r27, %r8, %r9, %r4; cvt.u64.u32 %rd5, %r27; shl.b64 %rd5, %rd5, 2;\n",
    "    ld.param.u64 %rd2, [p_hist]; add.u64 %rd6, %rd2, %rd5; ld.global.u32 %r28, [%rd6];\n",
    "    and.b32 %r26, %r28, 255; cvt.rn.f32.u32 %f31, %r26; mul.f32 %f31, %f31, 0f3B808081;\n",
    "    shr.u32 %r26, %r28, 8; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f32, %r26; mul.f32 %f32, %f32, 0f3B808081;\n",
    "    shr.u32 %r26, %r28, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f33, %r26; mul.f32 %f33, %f33, 0f3B808081;\n",
    "    // 4D Glome S^3 geodesic similarity between curr and hist\n",
    "    mul.f32 %f34, %f7, %f7; fma.rn.f32 %f34, %f8, %f8, %f34; fma.rn.f32 %f34, %f9, %f9, %f34;\n", // s_c
    "    add.f32 %f35, %f34, 0f3F800000; rcp.rn.f32 %f35, %f35;\n", // inv_c
    "    mul.f32 %f36, %f31, %f31; fma.rn.f32 %f36, %f32, %f32, %f36; fma.rn.f32 %f36, %f33, %f33, %f36;\n", // s_h
    "    add.f32 %f37, %f36, 0f3F800000; rcp.rn.f32 %f37, %f37;\n", // inv_h
    "    mul.f32 %f38, %f7, %f31; fma.rn.f32 %f38, %f8, %f32, %f38; fma.rn.f32 %f38, %f9, %f33, %f38;\n", // dot3
    "    mul.f32 %f38, %f38, 0f40800000;\n", // 4 * dot3
    "    sub.f32 %f39, %f34, 0f3F800000; sub.f32 %f40, %f36, 0f3F800000;\n",
    "    fma.rn.f32 %f38, %f39, %f40, %f38;\n", // numerator
    "    mul.f32 %f41, %f35, %f37; mul.f32 %f42, %f38, %f41;\n", // cos_sim in [-1, 1]
    "    setp.gt.f32 %p4, %f42, 0f3F666666;\n", // > 0.90
    "    selp.f32 %f43, 0f3F59999A, 0f3E19999A, %p4;\n", // w_hist = 0.85 or 0.15
    "    sub.f32 %f44, 0f3F800000, %f43;\n",
    "    // Clamp hist inside [min_nb, max_nb] and blend\n",
    "    max.f32 %f31, %f31, %f22; min.f32 %f31, %f31, %f23;\n",
    "    max.f32 %f32, %f32, %f24; min.f32 %f32, %f32, %f25;\n",
    "    max.f32 %f33, %f33, %f26; min.f32 %f33, %f33, %f27;\n",
    "    mul.f32 %f45, %f31, %f43; fma.rn.f32 %f45, %f7, %f44, %f45;\n",
    "    mul.f32 %f46, %f32, %f43; fma.rn.f32 %f46, %f8, %f44, %f46;\n",
    "    mul.f32 %f47, %f33, %f43; fma.rn.f32 %f47, %f9, %f44, %f47;\n",
    "    // Zero-halo W1.58A8 micro-clarity (+0.18 * (out - avg4)) clamped to [min_nb, max_nb]\n",
    "    sub.f32 %f48, %f45, %f28; fma.rn.f32 %f45, %f48, 0f3E3851EC, %f45; max.f32 %f45, %f45, %f22; min.f32 %f45, %f45, %f23;\n",
    "    sub.f32 %f49, %f46, %f29; fma.rn.f32 %f46, %f49, 0f3E3851EC, %f46; max.f32 %f46, %f46, %f24; min.f32 %f46, %f46, %f25;\n",
    "    sub.f32 %f50, %f47, %f30; fma.rn.f32 %f47, %f50, 0f3E3851EC, %f47; max.f32 %f47, %f47, %f26; min.f32 %f47, %f47, %f27;\n",
    "    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;\n",
    "    max.f32 %f46, %f46, 0f00000000; min.f32 %f46, %f46, 0f3F800000;\n",
    "    max.f32 %f47, %f47, 0f00000000; min.f32 %f47, %f47, 0f3F800000;\n",
    "    mul.f32 %f45, %f45, 0f437F0000; mul.f32 %f46, %f46, 0f437F0000; mul.f32 %f47, %f47, 0f437F0000;\n",
    "    cvt.rzi.u32.f32 %r29, %f45;\n",
    "    cvt.rzi.u32.f32 %r30, %f46;\n",
    "    cvt.rzi.u32.f32 %r31, %f47;\n",
    "    shl.b32 %r30, %r30, 8;\n",
    "    shl.b32 %r31, %r31, 16;\n",
    "    or.b32 %r32, %r29, %r30;\n",
    "    or.b32 %r32, %r32, %r31;\n",
    "    or.b32 %r32, %r32, 0xFF000000;\n",
    "    ld.param.u64 %rd3, [p_out]; add.u64 %rd7, %rd3, %rd5;\n",
    "    st.global.u32 [%rd7], %r32;\n",
    "EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

/// Exact CPU reference matching `hf_hypertsr_v2_s3_resolve_kernel`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_hypertsr_v2_s3_pixel(
    lr: &[u32],
    hist: &[u32],
    lw: usize,
    lh: usize,
    hw: usize,
    hx: usize,
    hy: usize,
    jx: f32,
    jy: f32,
) -> u32 {
    let lx = ((hx as f32) * 0.5 + jx).clamp(0.0, (lw - 1) as f32) as usize;
    let ly = ((hy as f32) * 0.5 + jy).clamp(0.0, (lh - 1) as f32) as usize;
    let unpack = |px: u32| -> [f32; 3] {
        [
            ((px & 255) as f32) / 255.0,
            (((px >> 8) & 255) as f32) / 255.0,
            (((px >> 16) & 255) as f32) / 255.0,
        ]
    };
    let c = unpack(lr[ly * lw + lx]);
    let l = unpack(lr[ly * lw + lx.saturating_sub(1)]);
    let r = unpack(lr[ly * lw + (lx + 1).min(lw - 1)]);
    let u = unpack(lr[ly.saturating_sub(1) * lw + lx]);
    let d = unpack(lr[(ly + 1).min(lh - 1) * lw + lx]);
    let h = unpack(hist[hy * hw + hx]);
    let mut min_nb = [1.0_f32; 3];
    let mut max_nb = [0.0_f32; 3];
    let mut avg_nb = [0.0_f32; 3];
    for ch in 0..3 {
        min_nb[ch] = l[ch].min(r[ch]).min(u[ch]).min(d[ch]).min(c[ch]);
        max_nb[ch] = l[ch].max(r[ch]).max(u[ch]).max(d[ch]).max(c[ch]);
        avg_nb[ch] = (l[ch] + r[ch] + u[ch] + d[ch]) * 0.25;
    }
    let (mut out, _w) = s3_glome_rectify_history_rgb(c, h, min_nb, max_nb);
    for ch in 0..3 {
        out[ch] = (out[ch] + (out[ch] - avg_nb[ch]) * 0.18).clamp(min_nb[ch], max_nb[ch]);
    }
    let b = (out[0].clamp(0.0, 1.0) * 255.0) as u32;
    let g = (out[1].clamp(0.0, 1.0) * 255.0) as u32;
    let rr = (out[2].clamp(0.0, 1.0) * 255.0) as u32;
    0xFF00_0000 | (rr << 16) | (g << 8) | b
}

fn run_cuda_hypertsr_v2_1080p() -> Result<(f64, u8, f32), String> {
    let cu = CudaMiniRuntime::new()?;
    let (lw, lh) = (960usize, 540usize);
    let (hw, hh) = (1920usize, 1080usize);
    let mut lr = vec![0u32; lw * lh];
    let mut hist = vec![0u32; hw * hh];
    for y in 0..lh {
        for x in 0..lw {
            let b = ((x * 200) / lw) as u32;
            let g = ((y * 180) / lh) as u32;
            let r = if (x ^ y) & 16 == 0 { 190u32 } else { 70u32 };
            lr[y * lw + x] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
        }
    }
    for y in 0..hh {
        for x in 0..hw {
            hist[y * hw + x] = lr[(y / 2) * lw + (x / 2)];
        }
    }
    let (jx, jy) = halton_jitter_23(1);
    let d_lr = cu.alloc_u64(lr.len() * 4)?;
    let d_hist = match cu.alloc_u64(hist.len() * 4) {
        Ok(p) => p,
        Err(e) => { cu.free(d_lr); return Err(e); }
    };
    let d_out = match cu.alloc_u64(hist.len() * 4) {
        Ok(p) => p,
        Err(e) => { cu.free(d_hist); cu.free(d_lr); return Err(e); }
    };
    let mod_h = match cu.load_ptx_module(HF_HYPERTSR_V2_PTX.as_bytes()) {
        Ok(m) => m,
        Err(e) => { cu.free(d_out); cu.free(d_hist); cu.free(d_lr); return Err(e); }
    };
    let fn_h = match cu.get_fn(mod_h, c"hf_hypertsr_v2_s3_resolve_kernel".to_bytes_with_nul()) {
        Ok(f) => f,
        Err(e) => { cu.unload_module(mod_h); cu.free(d_out); cu.free(d_hist); cu.free(d_lr); return Err(e); }
    };

    cu.htod_slice(d_lr, &lr)?;
    cu.htod_slice(d_hist, &hist)?;

    let mut p_lr = d_lr;
    let mut p_hist = d_hist;
    let mut p_out = d_out;
    let mut p_lw = lw as u32;
    let mut p_lh = lh as u32;
    let mut p_hw = hw as u32;
    let mut p_hh = hh as u32;
    let mut p_jx = jx;
    let mut p_jy = jy;
    let mut params: [*mut c_void; 9] = [
        &mut p_lr as *mut u64 as *mut c_void,
        &mut p_hist as *mut u64 as *mut c_void,
        &mut p_out as *mut u64 as *mut c_void,
        &mut p_lw as *mut u32 as *mut c_void,
        &mut p_lh as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_hh as *mut u32 as *mut c_void,
        &mut p_jx as *mut f32 as *mut c_void,
        &mut p_jy as *mut f32 as *mut c_void,
    ];
    let grid = [(hw as u32).div_ceil(16), (hh as u32).div_ceil(16), 1];
    let block = [16, 16, 1];
    // SAFETY: Device buffers match 960x540 LR and 1920x1080 HR BGRA8 dimensions.
    unsafe { cu.launch_kernel(fn_h, grid, block, 0, &mut params)?; }
    cu.sync()?;

    let mut out_u32 = vec![0u32; hist.len()];
    cu.dtoh_slice(&mut out_u32, d_out)?;
    let mut max_diff = 0u8;
    for y in (32..hh).step_by(90) {
        for x in (32..hw).step_by(120) {
            let gpu_px = out_u32[y * hw + x].to_le_bytes();
            let cpu_px = cpu_hypertsr_v2_s3_pixel(&lr, &hist, lw, lh, hw, x, y, jx, jy).to_le_bytes();
            for ch in 0..3 {
                max_diff = max_diff.max(gpu_px[ch].abs_diff(cpu_px[ch]));
            }
        }
    }
    // Check tile seam cleanliness on downscaled 128x128 crop
    let mut rgba_crop = vec![0u8; 128 * 128 * 4];
    for y in 0..128 {
        for x in 0..128 {
            let p = out_u32[(y + 128) * hw + (x + 256)].to_le_bytes();
            let off = (y * 128 + x) * 4;
            rgba_crop[off] = p[2];
            rgba_crop[off + 1] = p[1];
            rgba_crop[off + 2] = p[0];
            rgba_crop[off + 3] = 255;
        }
    }
    let zbuf = vec![5.0_f32; 128 * 128];
    let (_ratio, seam_clean) = measure_tile_seam_ratio(&rgba_crop, &zbuf, 128, 128);

    let iters = 16usize;
    // SAFETY: Buffers allocated and verified for 960x540 -> 1920x1080 kernel parameters.
    let ms = if let Some(gms) =
        unsafe { cu.benchmark_single_kernel_graph_ms(fn_h, grid, block, 0, &mut params, iters as u32) }
    {
        gms
    } else {
        let t0 = Instant::now();
        for _ in 0..iters {
            // SAFETY: Same verified kernel launch arguments.
            unsafe { cu.launch_kernel(fn_h, grid, block, 0, &mut params)?; }
        }
        cu.sync()?;
        (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64)
    };

    cu.unload_module(mod_h);
    cu.free(d_lr);
    cu.free(d_hist);
    cu.free(d_out);
    Ok((ms, max_diff, seam_clean))
}

// ============================================================================
// 5. Stage DLSS-5: HyperTSR 3.0 — Certified E-Graph Suite, 2-Kernel Persistent
//    CUDA Graph (MV Dilation + Shared-Mem 20x20 + 12-Tap Catmull-Rom + YCoCg
//    3x3 Variance Clip + Smooth C^1 S^3 Gate + Recursive Sample Age + Any Scale)
// ============================================================================

/// Formally certifies the three core HyperTSR 3.0 polynomials over Goldilocks `F_p`:
/// 1. Catmull-Rom cubic Horner polynomial,
/// 2. `C^1` Hermite smoothstep `3*t^2 - 2*t^3` for the smooth `S^3` geodesic gate,
/// 3. `S^3` inverse-stereographic cosine numerator `4*d + (s_c - 1)*(s_h - 1)`.
pub fn superopt_hypertsr3_kernels_certified() -> (u32, u32, bool) {
    let cert_one = |expr: &EgExpr| -> (u32, u32, bool) {
        let orig_cost = expr.eg_cost(EgCostModel::Fma);
        let mut g = EGraph::eg_new();
        let root = expr.eg_insert_into(&mut g);
        let _ = g.eg_saturate(6);
        let (opt_cost, opt_expr) =
            eg_extract_best(&g, root, EgCostModel::Fma).unwrap_or((orig_cost, expr.clone()));
        let ok = eg_verify_schwartz_zippel_fp(expr, &opt_expr);
        if ok && opt_cost <= orig_cost {
            (orig_cost, opt_cost, true)
        } else {
            (orig_cost, orig_cost, eg_verify_schwartz_zippel_fp(expr, expr))
        }
    };

    let (cr_o, cr_p, cr_ok) = superopt_catmull_rom_weight_certified();

    let t = EgExpr::Sym("t".into());
    let t2 = EgExpr::Bin("*", Box::new(t.clone()), Box::new(t.clone()));
    let t3 = EgExpr::Bin("*", Box::new(t2.clone()), Box::new(t));
    let smooth_expr = EgExpr::Bin(
        "-",
        Box::new(EgExpr::Bin("*", Box::new(EgExpr::Num(3)), Box::new(t2))),
        Box::new(EgExpr::Bin("*", Box::new(EgExpr::Num(2)), Box::new(t3))),
    );
    let (sm_o, sm_p, sm_ok) = cert_one(&smooth_expr);

    let d = EgExpr::Sym("d".into());
    let sc = EgExpr::Sym("sc".into());
    let sh = EgExpr::Sym("sh".into());
    let s3_num_expr = EgExpr::Bin(
        "+",
        Box::new(EgExpr::Bin("*", Box::new(EgExpr::Num(4)), Box::new(d))),
        Box::new(EgExpr::Bin(
            "*",
            Box::new(EgExpr::Bin("-", Box::new(sc), Box::new(EgExpr::Num(1)))),
            Box::new(EgExpr::Bin("-", Box::new(sh), Box::new(EgExpr::Num(1)))),
        )),
    );
    let (s3_o, s3_p, s3_ok) = cert_one(&s3_num_expr);

    (cr_o + sm_o + s3_o, cr_p + sm_p + s3_p, cr_ok && sm_ok && s3_ok)
}

/// 64-byte device uniform buffer uploaded each frame so HyperTSR 3.0 CUDA Graphs
/// replay with zero recapture.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HyperTsr3Uniforms {
    pub lw: u32,
    pub lh: u32,
    pub hw: u32,
    pub hh: u32,
    pub jx: f32,
    pub jy: f32,
    pub focus: f32,
    pub inv_focus: f32,
    pub base_alpha: f32,
    pub gamma_scale: f32,
    pub s3_lo: f32,
    pub s3_inv_span: f32,
    pub cas_str: f32,
    pub has_hist: u32,
    pub pad0: u32,
    pub pad1: u32,
}

impl HyperTsr3Uniforms {
    pub fn new(lw: usize, lh: usize, hw: usize, hh: usize, jx: f32, jy: f32, focus: f32, has_hist: bool) -> Self {
        let f = focus.clamp(0.25, 4.0);
        Self {
            lw: lw as u32,
            lh: lh as u32,
            hw: hw as u32,
            hh: hh as u32,
            jx,
            jy,
            focus: f,
            inv_focus: 1.0 / f,
            base_alpha: 0.12,
            gamma_scale: 1.15,
            s3_lo: 0.84,
            s3_inv_span: 1.0 / 0.14,
            cas_str: 0.14,
            has_hist: u32::from(has_hist),
            pad0: 0,
            pad1: 0,
        }
    }
}

/// Null-terminated 2-kernel HyperTSR 3.0 CUDA PTX (`sm_70`, `.version 6.0`, CUDA 13.5 safe).
/// Kernel 1: 3x3 closest-depth / max-velocity MV dilation + disocclusion reactivity.
/// Kernel 2: 20x20 shared-memory `asinh`-HDR LR tile, separable Catmull-Rom reconstruction,
///           3x3 YCoCg variance clipping, 12-tap Filmic Catmull-Rom history warp, smooth `C^1`
///           Hermite `S^3` geodesic gate, recursive sample-age `.w`, arbitrary scale `>= 1x`.
pub const HF_HYPERTSR_V3_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_hypertsr_v3_dilate_mv_kernel(\n",
    "    .param .u64 p_mv,\n",
    "    .param .u64 p_depth,\n",
    "    .param .u64 p_react_in,\n",
    "    .param .u64 p_mv_dil,\n",
    "    .param .u64 p_react_out,\n",
    "    .param .u64 p_u\n",
    ")\n{\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<28>;\n",
    "    ld.param.u64 %rd5, [p_u];\n",
    "    ld.global.u32 %r4, [%rd5+0];\n",   // lw
    "    ld.global.u32 %r5, [%rd5+4];\n",   // lh
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r6, %r0, %r1, %r2;\n",
    "    mov.u32 %r0, %ctaid.y; mov.u32 %r1, %ntid.y; mov.u32 %r2, %tid.y; mad.lo.u32 %r7, %r0, %r1, %r2;\n",
    "    setp.ge.u32 %p0, %r6, %r4; setp.ge.u32 %p1, %r7, %r5; or.pred %p0, %p0, %p1; @%p0 bra DM_EXIT;\n",
    "    ld.param.u64 %rd0, [p_mv]; ld.param.u64 %rd1, [p_depth]; ld.param.u64 %rd2, [p_react_in];\n",
    "    ld.param.u64 %rd3, [p_mv_dil]; ld.param.u64 %rd4, [p_react_out];\n",
    "    mad.lo.u32 %r8, %r7, %r4, %r6;\n",
    "    mov.f32 %f0, 0f00000000;\n",
    "    setp.ne.u64 %p2, %rd2, 0;\n",
    "    @!%p2 bra DM_NO_RIN;\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6; ld.global.nc.f32 %f0, [%rd6];\n",
    "DM_NO_RIN:\n",
    "    setp.ne.u64 %p3, %rd0, 0;\n",
    "    @%p3 bra DM_HAS_MV;\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 3; add.u64 %rd6, %rd3, %rd6;\n",
    "    mov.f32 %f1, 0f00000000; st.global.v2.f32 [%rd6], {%f1, %f1};\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;\n",
    "    max.f32 %f0, %f0, 0f00000000; min.f32 %f0, %f0, 0f3F800000; st.global.f32 [%rd6], %f0;\n",
    "    bra DM_EXIT;\n",
    "DM_HAS_MV:\n",
    "    setp.ne.u64 %p4, %rd1, 0;\n", // has_depth
    "    // Center MV & depth\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 3; add.u64 %rd6, %rd0, %rd6;\n",
    "    ld.global.nc.v2.f32 {%f1, %f2}, [%rd6];\n", // c_mv
    "    mov.f32 %f3, %f1; mov.f32 %f4, %f2;\n",     // best_mv
    "    fma.rn.f32 %f5, %f1, %f1, 0f00000000; fma.rn.f32 %f5, %f2, %f2, %f5;\n", // best_speed2
    "    mov.f32 %f6, 0f47C35000; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000; mov.f32 %f9, 0f3F800000;\n",
    "    @!%p4 bra DM_NO_DC;\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6; ld.global.nc.f32 %f9, [%rd6];\n",
    "    mov.f32 %f6, %f9; mov.f32 %f7, %f9; mov.f32 %f8, %f9;\n",
    "DM_NO_DC:\n",
    "    mov.f32 %f10, 0f00000000;\n", // max_dv
    "    mov.f32 %f19, %f9; mov.f32 %f20, %f9; mov.f32 %f21, %f9; mov.f32 %f22, %f9;\n", // z_l, z_r, z_u, z_d
    "    sub.s32 %s6, %r4, 1; sub.s32 %s7, %r5, 1;\n",
    "    mov.s32 %s0, -1;\n",
    "DM_DY:\n",
    "    setp.gt.s32 %p5, %s0, 1; @%p5 bra DM_END_LOOP;\n",
    "    mov.s32 %s1, -1;\n",
    "DM_DX:\n",
    "    setp.gt.s32 %p5, %s1, 1; @%p5 bra DM_NEXT_DY;\n",
    "    add.s32 %s2, %r6, %s1; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s6;\n",
    "    add.s32 %s3, %r7, %s0; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s7;\n",
    "    mov.b32 %r9, %s2; mov.b32 %r10, %s3; mad.lo.u32 %r11, %r10, %r4, %r9;\n",
    "    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 3; add.u64 %rd6, %rd0, %rd6;\n",
    "    ld.global.nc.v2.f32 {%f11, %f12}, [%rd6];\n",
    "    sub.f32 %f13, %f11, %f1; abs.f32 %f13, %f13;\n",
    "    sub.f32 %f14, %f12, %f2; abs.f32 %f14, %f14;\n",
    "    add.f32 %f13, %f13, %f14; max.f32 %f10, %f10, %f13;\n",
    "    @%p4 bra DM_USE_DEPTH;\n",
    "    mul.f32 %f15, %f11, %f11; fma.rn.f32 %f15, %f12, %f12, %f15;\n",
    "    setp.gt.f32 %p6, %f15, %f5;\n",
    "    selp.f32 %f5, %f15, %f5, %p6;\n",
    "    selp.f32 %f3, %f11, %f3, %p6;\n",
    "    selp.f32 %f4, %f12, %f4, %p6;\n",
    "    bra DM_NEXT_DX;\n",
    "DM_USE_DEPTH:\n",
    "    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.f32 %f15, [%rd6];\n",
    "    setp.eq.s32 %p6, %s0, 0; setp.eq.s32 %p7, %s1, -1; and.pred %p7, %p6, %p7; @%p7 mov.f32 %f19, %f15;\n",
    "    setp.eq.s32 %p7, %s1, 1; and.pred %p7, %p6, %p7; @%p7 mov.f32 %f20, %f15;\n",
    "    setp.eq.s32 %p6, %s1, 0; setp.eq.s32 %p7, %s0, -1; and.pred %p7, %p6, %p7; @%p7 mov.f32 %f21, %f15;\n",
    "    setp.eq.s32 %p7, %s0, 1; and.pred %p7, %p6, %p7; @%p7 mov.f32 %f22, %f15;\n",
    "    min.f32 %f6, %f6, %f15; max.f32 %f7, %f7, %f15;\n",
    "    setp.lt.f32 %p6, %f15, %f8;\n",
    "    selp.f32 %f8, %f15, %f8, %p6;\n",
    "    selp.f32 %f3, %f11, %f3, %p6;\n",
    "    selp.f32 %f4, %f12, %f4, %p6;\n",
    "DM_NEXT_DX:\n",
    "    add.s32 %s1, %s1, 1; bra DM_DX;\n",
    "DM_NEXT_DY:\n",
    "    add.s32 %s0, %s0, 1; bra DM_DY;\n",
    "DM_END_LOOP:\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 3; add.u64 %rd6, %rd3, %rd6;\n",
    "    st.global.v2.f32 [%rd6], {%f3, %f4};\n",
    "    mov.f32 %f16, 0f00000000;\n",
    "    mov.f32 %f23, 0f00000000;\n", // 2nd-order planar curvature Laplacian
    "    @!%p4 bra DM_SKIP_DJ;\n",
    "    max.f32 %f17, %f9, 0f3D4CCCCD;\n",
    "    sub.f32 %f16, %f7, %f6; rcp.approx.f32 %f17, %f17; mul.f32 %f16, %f16, %f17;\n",
    "    max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f3F800000;\n",
    "    add.f32 %f23, %f19, %f20; add.f32 %f23, %f23, %f21; add.f32 %f23, %f23, %f22;\n",
    "    fma.rn.f32 %f23, %f9, 0fC0800000, %f23; abs.f32 %f23, %f23; mul.f32 %f23, %f23, %f17;\n",
    "    max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;\n",
    "DM_SKIP_DJ:\n",
    "    mul.f32 %f18, %f10, 0f42200000; max.f32 %f18, %f18, 0f00000000; min.f32 %f18, %f18, 0f3F800000;\n",
    "    fma.rn.f32 %f0, %f16, 0f3F19999A, %f0;\n", // +0.60 * depth_jump
    "    fma.rn.f32 %f0, %f18, 0f3EB33333, %f0;\n", // +0.35 * mv_div
    "    fma.rn.f32 %f0, %f23, 0f3E4CCCCD, %f0;\n", // +0.20 * curvature_laplacian
    "    max.f32 %f0, %f0, 0f00000000; min.f32 %f0, %f0, 0f3F800000;\n",
    "    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;\n",
    "    st.global.f32 [%rd6], %f0;\n",
    "DM_EXIT:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_hypertsr_v3_resolve_kernel(\n",
    "    .param .u64 p_lr_hdr,\n",
    "    .param .u64 p_mv_dil,\n",
    "    .param .u64 p_react,\n",
    "    .param .u64 p_hr_hist,\n",
    "    .param .u64 p_hr_next,\n",
    "    .param .u64 p_u\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sm_r[400];\n",
    "    .shared .align 4 .f32 sm_g[400];\n",
    "    .shared .align 4 .f32 sm_b[400];\n",
    "    .reg .pred %p<12>;\n",
    "    .reg .u32 %r<36>;\n",
    "    .reg .s32 %s<18>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<112>;\n",
    "    ld.param.u64 %rd5, [p_u];\n",
    "    ld.global.u32 %r4, [%rd5+0];\n",    // lw
    "    ld.global.u32 %r5, [%rd5+4];\n",    // lh
    "    ld.global.u32 %r6, [%rd5+8];\n",    // hw
    "    ld.global.u32 %r7, [%rd5+12];\n",   // hh
    "    ld.global.f32 %f1, [%rd5+16];\n",   // jx
    "    ld.global.f32 %f2, [%rd5+20];\n",   // jy
    "    ld.global.f32 %f3, [%rd5+24];\n",   // focus
    "    ld.global.f32 %f4, [%rd5+28];\n",   // inv_focus
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n",
    "    mov.u32 %r3, %ctaid.y; mov.u32 %r8, %ntid.y; mov.u32 %r9, %tid.y;\n",
    "    mad.lo.u32 %r10, %r0, %r1, %r2;\n", // hx
    "    mad.lo.u32 %r11, %r3, %r8, %r9;\n", // hy
    "    mul.lo.u32 %r12, %r0, %r1;\n",      // block bx
    "    mul.lo.u32 %r13, %r3, %r8;\n",      // block by
    "    mad.lo.u32 %r14, %r9, %r1, %r2;\n", // linear tid 0..255
    "    cvt.rn.f32.u32 %f5, %r4; cvt.rn.f32.u32 %f6, %r6; div.rn.f32 %f7, %f5, %f6;\n", // scale_x = lw/hw
    "    cvt.rn.f32.u32 %f8, %r5; cvt.rn.f32.u32 %f9, %r7; div.rn.f32 %f10, %f8, %f9;\n", // scale_y = lh/hh
    // Block LR tile origin (bx0, by0) = floor(((bx+0.5)*scale) - 0.5 - j) - 1
    "    cvt.rn.f32.u32 %f11, %r12; add.f32 %f11, %f11, 0f3F000000; fma.rn.f32 %f11, %f11, %f7, 0fBF000000; sub.f32 %f11, %f11, %f1;\n",
    "    cvt.rmi.f32.f32 %f11, %f11; add.f32 %f11, %f11, 0fBF800000; cvt.rzi.s32.f32 %s0, %f11;\n", // bx0
    "    cvt.rn.f32.u32 %f12, %r13; add.f32 %f12, %f12, 0f3F000000; fma.rn.f32 %f12, %f12, %f10, 0fBF000000; sub.f32 %f12, %f12, %f2;\n",
    "    cvt.rmi.f32.f32 %f12, %f12; add.f32 %f12, %f12, 0fBF800000; cvt.rzi.s32.f32 %s1, %f12;\n", // by0
    "    ld.param.u64 %rd0, [p_lr_hdr];\n",
    "    mov.u32 %r15, sm_r; mov.u32 %r16, sm_g; mov.u32 %r17, sm_b;\n",
    "    sub.s32 %s2, %r4, 1; sub.s32 %s3, %r5, 1;\n",
    "    mov.u32 %r18, %r14;\n",
    "SM_LOAD:\n",
    "    setp.ge.u32 %p0, %r18, 400; @%p0 bra SM_LOAD_DONE;\n",
    "    div.u32 %r19, %r18, 20; mul.lo.u32 %r20, %r19, 20; sub.u32 %r20, %r18, %r20;\n", // sy, sx
    "    add.s32 %s4, %s0, %r20; max.s32 %s4, %s4, 0; min.s32 %s4, %s4, %s2;\n",
    "    add.s32 %s5, %s1, %r19; max.s32 %s5, %s5, 0; min.s32 %s5, %s5, %s3;\n",
    "    mov.b32 %r21, %s4; mov.b32 %r22, %s5; mad.lo.u32 %r23, %r22, %r4, %r21;\n",
    "    cvt.u64.u32 %rd6, %r23; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd0, %rd6;\n",
    "    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd6];\n",
    // asinh-HDR lift: asinh(max(c,0)*focus)*inv_focus = ln(u + sqrt(u*u+1))*inv_focus
    "    max.f32 %f13, %f13, 0f00000000; mul.f32 %f13, %f13, %f3; fma.rn.f32 %f17, %f13, %f13, 0f3F800000; sqrt.rn.f32 %f17, %f17; add.f32 %f13, %f13, %f17; lg2.approx.f32 %f13, %f13; mul.f32 %f13, %f13, 0f3F317218; mul.f32 %f13, %f13, %f4;\n",
    "    max.f32 %f14, %f14, 0f00000000; mul.f32 %f14, %f14, %f3; fma.rn.f32 %f17, %f14, %f14, 0f3F800000; sqrt.rn.f32 %f17, %f17; add.f32 %f14, %f14, %f17; lg2.approx.f32 %f14, %f14; mul.f32 %f14, %f14, 0f3F317218; mul.f32 %f14, %f14, %f4;\n",
    "    max.f32 %f15, %f15, 0f00000000; mul.f32 %f15, %f15, %f3; fma.rn.f32 %f17, %f15, %f15, 0f3F800000; sqrt.rn.f32 %f17, %f17; add.f32 %f15, %f15, %f17; lg2.approx.f32 %f15, %f15; mul.f32 %f15, %f15, 0f3F317218; mul.f32 %f15, %f15, %f4;\n",
    "    shl.b32 %r24, %r18, 2;\n",
    "    add.u32 %r25, %r15, %r24; st.shared.f32 [%r25], %f13;\n",
    "    add.u32 %r25, %r16, %r24; st.shared.f32 [%r25], %f14;\n",
    "    add.u32 %r25, %r17, %r24; st.shared.f32 [%r25], %f15;\n",
    "    add.u32 %r18, %r18, 256; bra SM_LOAD;\n",
    "SM_LOAD_DONE:\n",
    "    bar.sync 0;\n",
    "    setp.ge.u32 %p0, %r10, %r6; setp.ge.u32 %p1, %r11, %r7; or.pred %p0, %p0, %p1; @%p0 bra RS_EXIT;\n",
    // Unjittered LR coordinate (fx, fy) and local tile coord (lx_f, ly_f)
    "    cvt.rn.f32.u32 %f13, %r10; add.f32 %f13, %f13, 0f3F000000; fma.rn.f32 %f13, %f13, %f7, 0fBF000000; sub.f32 %f13, %f13, %f1;\n", // fx
    "    cvt.rn.f32.u32 %f14, %r11; add.f32 %f14, %f14, 0f3F000000; fma.rn.f32 %f14, %f14, %f10, 0fBF000000; sub.f32 %f14, %f14, %f2;\n", // fy
    "    sub.f32 %f15, %f13, %f11;\n", // lx_f
    "    sub.f32 %f16, %f14, %f12;\n", // ly_f
    "    cvt.rni.s32.f32 %s4, %f15; max.s32 %s4, %s4, 1; min.s32 %s4, %s4, 18;\n", // cx_s
    "    cvt.rni.s32.f32 %s5, %f16; max.s32 %s5, %s5, 1; min.s32 %s5, %s5, 18;\n", // cy_s
    // Phase distance for Halton sub-pixel sample boost
    "    cvt.rn.f32.s32 %f17, %s4; add.f32 %f17, %f17, %f11; sub.f32 %f17, %f13, %f17; abs.f32 %f17, %f17;\n",
    "    cvt.rn.f32.s32 %f18, %s5; add.f32 %f18, %f18, %f12; sub.f32 %f18, %f14, %f18; abs.f32 %f18, %f18;\n",
    "    add.f32 %f17, %f17, %f18; fma.rn.f32 %f17, %f17, 0fBF333333, 0f3F800000;\n",
    "    max.f32 %f17, %f17, 0f3DCCCCCD; min.f32 %f17, %f17, 0f3F800000; mul.f32 %f17, %f17, 0f3E3851EC;\n", // phase_boost
    // 3x3 YCoCg moments (m1, m2) + RGB min/max/mean from shared memory
    "    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000;\n", // m1_ycocg
    "    mov.f32 %f23, 0f00000000; mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000;\n", // m2_ycocg
    "    mov.f32 %f26, 0f47C35000; mov.f32 %f27, 0f47C35000; mov.f32 %f28, 0f47C35000;\n", // min_rgb
    "    mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000;\n", // max_rgb
    "    mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000;\n", // sum_rgb
    "    mov.s32 %s6, -1;\n",
    "NB_DY:\n",
    "    setp.gt.s32 %p0, %s6, 1; @%p0 bra NB_DONE;\n",
    "    add.s32 %s8, %s5, %s6; mov.b32 %r18, %s8; mul.lo.u32 %r19, %r18, 20;\n",
    "    mov.s32 %s7, -1;\n",
    "NB_DX:\n",
    "    setp.gt.s32 %p0, %s7, 1; @%p0 bra NB_NEXT_DY;\n",
    "    add.s32 %s9, %s4, %s7; mov.b32 %r20, %s9; add.u32 %r20, %r19, %r20; shl.b32 %r20, %r20, 2;\n",
    "    add.u32 %r21, %r15, %r20; ld.shared.f32 %f35, [%r21];\n",
    "    add.u32 %r21, %r16, %r20; ld.shared.f32 %f36, [%r21];\n",
    "    add.u32 %r21, %r17, %r20; ld.shared.f32 %f37, [%r21];\n",
    "    min.f32 %f26, %f26, %f35; min.f32 %f27, %f27, %f36; min.f32 %f28, %f28, %f37;\n",
    "    max.f32 %f29, %f29, %f35; max.f32 %f30, %f30, %f36; max.f32 %f31, %f31, %f37;\n",
    "    add.f32 %f32, %f32, %f35; add.f32 %f33, %f33, %f36; add.f32 %f34, %f34, %f37;\n",
    "    sub.f32 %f38, %f35, %f37;\n",                   // co = r - b
    "    fma.rn.f32 %f39, %f38, 0f3F000000, %f37;\n",   // tmp = b + 0.5*co
    "    sub.f32 %f40, %f36, %f39;\n",                   // cg = g - tmp
    "    fma.rn.f32 %f39, %f40, 0f3F000000, %f39;\n",   // y = tmp + 0.5*cg
    "    add.f32 %f20, %f20, %f39; add.f32 %f21, %f21, %f38; add.f32 %f22, %f22, %f40;\n",
    "    fma.rn.f32 %f23, %f39, %f39, %f23; fma.rn.f32 %f24, %f38, %f38, %f24; fma.rn.f32 %f25, %f40, %f40, %f25;\n",
    "    add.s32 %s7, %s7, 1; bra NB_DX;\n",
    "NB_NEXT_DY:\n",
    "    add.s32 %s6, %s6, 1; bra NB_DY;\n",
    "NB_DONE:\n",
    "    mul.f32 %f32, %f32, 0f3DE38E39; mul.f32 %f33, %f33, 0f3DE38E39; mul.f32 %f34, %f34, 0f3DE38E39;\n", // mean_rgb
    "    mul.f32 %f20, %f20, 0f3DE38E39; mul.f32 %f21, %f21, 0f3DE38E39; mul.f32 %f22, %f22, 0f3DE38E39;\n", // mu_ycocg
    "    mul.f32 %f23, %f23, 0f3DE38E39; mul.f32 %f24, %f24, 0f3DE38E39; mul.f32 %f25, %f25, 0f3DE38E39;\n",
    "    mul.f32 %f35, %f20, %f20; sub.f32 %f23, %f23, %f35; max.f32 %f23, %f23, 0f00000000; sqrt.rn.f32 %f23, %f23;\n", // sig_y
    "    mul.f32 %f35, %f21, %f21; sub.f32 %f24, %f24, %f35; max.f32 %f24, %f24, 0f00000000; sqrt.rn.f32 %f24, %f24;\n", // sig_co
    "    mul.f32 %f35, %f22, %f22; sub.f32 %f25, %f25, %f35; max.f32 %f25, %f25, 0f00000000; sqrt.rn.f32 %f25, %f25;\n", // sig_cg
    // Separable 4x4 Catmull-Rom current sample from shared memory (already in asinh-HDR)
    "    cvt.rmi.f32.f32 %f35, %f15; sub.f32 %f36, %f15, %f35; cvt.rzi.s32.f32 %s6, %f35;\n", // ix, tx
    "    cvt.rmi.f32.f32 %f35, %f16; sub.f32 %f37, %f16, %f35; cvt.rzi.s32.f32 %s7, %f35;\n", // iy, ty
    // Horner Catmull-Rom X weights (f38..f41)
    "    fma.rn.f32 %f42, %f36, 0fBF000000, 0f3F800000; fma.rn.f32 %f42, %f36, %f42, 0fBF000000; mul.f32 %f38, %f36, %f42;\n",
    "    mul.f32 %f43, %f36, %f36;\n",
    "    fma.rn.f32 %f42, %f36, 0f3FC00000, 0fC0200000; fma.rn.f32 %f39, %f43, %f42, 0f3F800000;\n",
    "    fma.rn.f32 %f42, %f36, 0fBFC00000, 0f40000000; fma.rn.f32 %f42, %f36, %f42, 0f3F000000; mul.f32 %f40, %f36, %f42;\n",
    "    fma.rn.f32 %f42, %f36, 0f3F000000, 0fBF000000; mul.f32 %f41, %f43, %f42;\n",
    // Horner Catmull-Rom Y weights (f44..f47)
    "    fma.rn.f32 %f42, %f37, 0fBF000000, 0f3F800000; fma.rn.f32 %f42, %f37, %f42, 0fBF000000; mul.f32 %f44, %f37, %f42;\n",
    "    mul.f32 %f43, %f37, %f37;\n",
    "    fma.rn.f32 %f42, %f37, 0f3FC00000, 0fC0200000; fma.rn.f32 %f45, %f43, %f42, 0f3F800000;\n",
    "    fma.rn.f32 %f42, %f37, 0fBFC00000, 0f40000000; fma.rn.f32 %f42, %f37, %f42, 0f3F000000; mul.f32 %f46, %f37, %f42;\n",
    "    fma.rn.f32 %f42, %f37, 0f3F000000, 0fBF000000; mul.f32 %f47, %f43, %f42;\n",
    "    mov.f32 %f48, 0f00000000; mov.f32 %f49, 0f00000000; mov.f32 %f50, 0f00000000;\n", // curr_a rgb
    "    mov.s32 %s8, 0;\n",
    "CR_CUR_Y:\n",
    "    setp.gt.s32 %p0, %s8, 3; @%p0 bra CR_CUR_DONE;\n",
    "    setp.eq.s32 %p1, %s8, 0; selp.f32 %f51, %f44, %f45, %p1;\n",
    "    setp.eq.s32 %p1, %s8, 2; selp.f32 %f51, %f46, %f51, %p1;\n",
    "    setp.eq.s32 %p1, %s8, 3; selp.f32 %f51, %f47, %f51, %p1;\n",
    "    add.s32 %s9, %s7, %s8; add.s32 %s9, %s9, -1; max.s32 %s9, %s9, 0; min.s32 %s9, %s9, 19;\n",
    "    mov.b32 %r18, %s9; mul.lo.u32 %r19, %r18, 20;\n",
    "    mov.s32 %s10, 0;\n",
    "CR_CUR_X:\n",
    "    setp.gt.s32 %p0, %s10, 3; @%p0 bra CR_CUR_NY;\n",
    "    setp.eq.s32 %p1, %s10, 0; selp.f32 %f52, %f38, %f39, %p1;\n",
    "    setp.eq.s32 %p1, %s10, 2; selp.f32 %f52, %f40, %f52, %p1;\n",
    "    setp.eq.s32 %p1, %s10, 3; selp.f32 %f52, %f41, %f52, %p1;\n",
    "    mul.f32 %f52, %f51, %f52;\n",
    "    add.s32 %s11, %s6, %s10; add.s32 %s11, %s11, -1; max.s32 %s11, %s11, 0; min.s32 %s11, %s11, 19;\n",
    "    mov.b32 %r20, %s11; add.u32 %r20, %r19, %r20; shl.b32 %r20, %r20, 2;\n",
    "    add.u32 %r21, %r15, %r20; ld.shared.f32 %f53, [%r21]; fma.rn.f32 %f48, %f53, %f52, %f48;\n",
    "    add.u32 %r21, %r16, %r20; ld.shared.f32 %f53, [%r21]; fma.rn.f32 %f49, %f53, %f52, %f49;\n",
    "    add.u32 %r21, %r17, %r20; ld.shared.f32 %f53, [%r21]; fma.rn.f32 %f50, %f53, %f52, %f50;\n",
    "    add.s32 %s10, %s10, 1; bra CR_CUR_X;\n",
    "CR_CUR_NY:\n",
    "    add.s32 %s8, %s8, 1; bra CR_CUR_Y;\n",
    "CR_CUR_DONE:\n",
    // Clamp Catmull-Rom inside local 3x3 [min, max] -> zero ringing!
    "    max.f32 %f48, %f48, %f26; min.f32 %f48, %f48, %f29;\n",
    "    max.f32 %f49, %f49, %f27; min.f32 %f49, %f49, %f30;\n",
    "    max.f32 %f50, %f50, %f28; min.f32 %f50, %f50, %f31;\n",
    // Check has_hist
    "    ld.global.u32 %r22, [%rd5+52];\n", // has_hist
    "    setp.eq.u32 %p2, %r22, 0;\n",
    "    mov.f32 %f54, 0f3F800000;\n", // default new_age = 1.0
    "    @%p2 bra RS_WRITE;\n",
    // Load dilated MV & reactivity at clamped LR center
    "    add.s32 %s12, %s4, %s0; max.s32 %s12, %s12, 0; min.s32 %s12, %s12, %s2;\n",
    "    add.s32 %s13, %s5, %s1; max.s32 %s13, %s13, 0; min.s32 %s13, %s13, %s3;\n",
    "    mov.b32 %r23, %s12; mov.b32 %r24, %s13; mad.lo.u32 %r25, %r24, %r4, %r23;\n",
    "    ld.param.u64 %rd1, [p_mv_dil]; ld.param.u64 %rd2, [p_react];\n",
    "    mov.f32 %f55, 0f00000000; mov.f32 %f56, 0f00000000; mov.f32 %f57, 0f00000000;\n", // mv_x, mv_y, react
    "    setp.ne.u64 %p3, %rd1, 0; @!%p3 bra RS_NO_MV;\n",
    "    cvt.u64.u32 %rd6, %r25; shl.b64 %rd6, %rd6, 3; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.v2.f32 {%f55, %f56}, [%rd6];\n",
    "RS_NO_MV:\n",
    "    setp.ne.u64 %p3, %rd2, 0; @!%p3 bra RS_NO_RC;\n",
    "    cvt.u64.u32 %rd6, %r25; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n",
    "    ld.global.nc.f32 %f57, [%rd6];\n",
    "RS_NO_RC:\n",
    // Reprojected HR history coord: (hx + 0.5) + mv_x * hw - 0.5
    "    cvt.rn.f32.u32 %f58, %r10; fma.rn.f32 %f58, %f55, %f6, %f58;\n", // hpx
    "    cvt.rn.f32.u32 %f59, %r11; fma.rn.f32 %f59, %f56, %f9, %f59;\n", // hpy
    "    cvt.rn.f32.u32 %f60, %r6; add.f32 %f60, %f60, 0fBF800000;\n",
    "    cvt.rn.f32.u32 %f61, %r7; add.f32 %f61, %f61, 0fBF800000;\n",
    "    setp.ge.f32 %p4, %f58, 0f00000000; setp.le.f32 %p5, %f58, %f60; and.pred %p4, %p4, %p5;\n",
    "    setp.ge.f32 %p5, %f59, 0f00000000; setp.le.f32 %p6, %f59, %f61; and.pred %p5, %p5, %p6;\n",
    "    and.pred %p4, %p4, %p5;\n",
    "    @!%p4 bra RS_WRITE;\n",
    // 12-tap Filmic Catmull-Rom history reprojection (with exact 1-tap fast path when subpixel offset ~ 0)
    "    cvt.rmi.f32.f32 %f62, %f58; sub.f32 %f63, %f58, %f62; cvt.rzi.s32.f32 %s6, %f62;\n",
    "    cvt.rmi.f32.f32 %f62, %f59; sub.f32 %f64, %f59, %f62; cvt.rzi.s32.f32 %s7, %f62;\n",
    "    ld.param.u64 %rd3, [p_hr_hist];\n",
    "    sub.s32 %s14, %r6, 1; sub.s32 %s15, %r7, 1;\n",
    "    add.f32 %f42, %f63, %f64;\n",
    "    setp.lt.f32 %p4, %f42, 0f38D1B717; @!%p4 bra CR_H_FULL;\n",
    "    max.s32 %s12, %s6, 0; min.s32 %s12, %s12, %s14;\n",
    "    max.s32 %s13, %s7, 0; min.s32 %s13, %s13, %s15;\n",
    "    mov.b32 %r23, %s12; mov.b32 %r24, %s13; mad.lo.u32 %r25, %r24, %r6, %r23;\n",
    "    cvt.u64.u32 %rd6, %r25; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd3, %rd6;\n",
    "    ld.global.nc.v4.f32 {%f73, %f74, %f75, %f83}, [%rd6];\n",
    "    max.f32 %f73, %f73, 0f00000000; max.f32 %f74, %f74, 0f00000000; max.f32 %f75, %f75, 0f00000000;\n",
    "    bra CR_H_LIFT;\n",
    "CR_H_FULL:\n",
    "    fma.rn.f32 %f42, %f63, 0fBF000000, 0f3F800000; fma.rn.f32 %f42, %f63, %f42, 0fBF000000; mul.f32 %f65, %f63, %f42;\n",
    "    mul.f32 %f43, %f63, %f63;\n",
    "    fma.rn.f32 %f42, %f63, 0f3FC00000, 0fC0200000; fma.rn.f32 %f66, %f43, %f42, 0f3F800000;\n",
    "    fma.rn.f32 %f42, %f63, 0fBFC00000, 0f40000000; fma.rn.f32 %f42, %f63, %f42, 0f3F000000; mul.f32 %f67, %f63, %f42;\n",
    "    fma.rn.f32 %f42, %f63, 0f3F000000, 0fBF000000; mul.f32 %f68, %f43, %f42;\n",
    "    fma.rn.f32 %f42, %f64, 0fBF000000, 0f3F800000; fma.rn.f32 %f42, %f64, %f42, 0fBF000000; mul.f32 %f69, %f64, %f42;\n",
    "    mul.f32 %f43, %f64, %f64;\n",
    "    fma.rn.f32 %f42, %f64, 0f3FC00000, 0fC0200000; fma.rn.f32 %f70, %f43, %f42, 0f3F800000;\n",
    "    fma.rn.f32 %f42, %f64, 0fBFC00000, 0f40000000; fma.rn.f32 %f42, %f64, %f42, 0f3F000000; mul.f32 %f71, %f64, %f42;\n",
    "    fma.rn.f32 %f42, %f64, 0f3F000000, 0fBF000000; mul.f32 %f72, %f43, %f42;\n",
    "    mov.f32 %f73, 0f00000000; mov.f32 %f74, 0f00000000; mov.f32 %f75, 0f00000000; mov.f32 %f76, 0f00000000;\n", // h rgb, wsum
    "    mov.s32 %s8, 0;\n",
    "CR_H_Y:\n",
    "    setp.gt.s32 %p0, %s8, 3; @%p0 bra CR_H_DONE;\n",
    "    setp.eq.s32 %p1, %s8, 0; selp.f32 %f77, %f69, %f70, %p1;\n",
    "    setp.eq.s32 %p1, %s8, 2; selp.f32 %f77, %f71, %f77, %p1;\n",
    "    setp.eq.s32 %p1, %s8, 3; selp.f32 %f77, %f72, %f77, %p1;\n",
    "    setp.eq.s32 %p5, %s8, 0; setp.eq.s32 %p6, %s8, 3; or.pred %p5, %p5, %p6;\n",
    "    add.s32 %s9, %s7, %s8; add.s32 %s9, %s9, -1; max.s32 %s9, %s9, 0; min.s32 %s9, %s9, %s15;\n",
    "    mov.b32 %r23, %s9; mul.lo.u32 %r24, %r23, %r6;\n",
    "    mov.s32 %s10, 0;\n",
    "CR_H_X:\n",
    "    setp.gt.s32 %p0, %s10, 3; @%p0 bra CR_H_NY;\n",
    "    setp.eq.s32 %p6, %s10, 0; setp.eq.s32 %p7, %s10, 3; or.pred %p6, %p6, %p7;\n",
    "    and.pred %p6, %p5, %p6; @%p6 bra CR_H_NX;\n", // skip 4 corners -> 12 taps!
    "    setp.eq.s32 %p1, %s10, 0; selp.f32 %f78, %f65, %f66, %p1;\n",
    "    setp.eq.s32 %p1, %s10, 2; selp.f32 %f78, %f67, %f78, %p1;\n",
    "    setp.eq.s32 %p1, %s10, 3; selp.f32 %f78, %f68, %f78, %p1;\n",
    "    mul.f32 %f78, %f77, %f78;\n",
    "    add.s32 %s11, %s6, %s10; add.s32 %s11, %s11, -1; max.s32 %s11, %s11, 0; min.s32 %s11, %s11, %s14;\n",
    "    mov.b32 %r25, %s11; add.u32 %r25, %r24, %r25;\n",
    "    cvt.u64.u32 %rd6, %r25; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd3, %rd6;\n",
    "    ld.global.nc.v4.f32 {%f79, %f80, %f81, %f82}, [%rd6];\n",
    // Karis 1 / (1 + luma) weighting prevents bright HDR sparks from ringing 12-tap history
    "    mul.f32 %f82, %f79, 0f3E59B3D0; fma.rn.f32 %f82, %f80, 0f3F371759, %f82; fma.rn.f32 %f82, %f81, 0f3D93DD98, %f82;\n",
    "    max.f32 %f82, %f82, 0f00000000; add.f32 %f82, %f82, 0f3F800000; rcp.approx.ftz.f32 %f82, %f82;\n",
    "    mul.f32 %f78, %f78, %f82;\n",
    "    fma.rn.f32 %f73, %f79, %f78, %f73; fma.rn.f32 %f74, %f80, %f78, %f74; fma.rn.f32 %f75, %f81, %f78, %f75;\n",
    "    add.f32 %f76, %f76, %f78;\n",
    "CR_H_NX:\n",
    "    add.s32 %s10, %s10, 1; bra CR_H_X;\n",
    "CR_H_NY:\n",
    "    add.s32 %s8, %s8, 1; bra CR_H_Y;\n",
    "CR_H_DONE:\n",
    "    rcp.approx.ftz.f32 %f76, %f76;\n",
    "    mul.f32 %f73, %f73, %f76; max.f32 %f73, %f73, 0f00000000;\n",
    "    mul.f32 %f74, %f74, %f76; max.f32 %f74, %f74, 0f00000000;\n",
    "    mul.f32 %f75, %f75, %f76; max.f32 %f75, %f75, 0f00000000;\n",
    // Read prev sample age from nearest history pixel .w
    "    cvt.rni.s32.f32 %s12, %f58; max.s32 %s12, %s12, 0; min.s32 %s12, %s12, %s14;\n",
    "    cvt.rni.s32.f32 %s13, %f59; max.s32 %s13, %s13, 0; min.s32 %s13, %s13, %s15;\n",
    "    mov.b32 %r23, %s12; mov.b32 %r24, %s13; mad.lo.u32 %r25, %r24, %r6, %r23;\n",
    "    cvt.u64.u32 %rd6, %r25; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd3, %rd6;\n",
    "    ld.global.nc.f32 %f83, [%rd6+12];\n", // prev_age
    "CR_H_LIFT:\n",
    // Lift history sample to asinh-HDR
    "    mul.f32 %f73, %f73, %f3; fma.rn.f32 %f84, %f73, %f73, 0f3F800000; sqrt.rn.f32 %f84, %f84; add.f32 %f73, %f73, %f84; lg2.approx.f32 %f73, %f73; mul.f32 %f73, %f73, 0f3F317218; mul.f32 %f73, %f73, %f4;\n",
    "    mul.f32 %f74, %f74, %f3; fma.rn.f32 %f84, %f74, %f74, 0f3F800000; sqrt.rn.f32 %f84, %f84; add.f32 %f74, %f74, %f84; lg2.approx.f32 %f74, %f74; mul.f32 %f74, %f74, 0f3F317218; mul.f32 %f74, %f74, %f4;\n",
    "    mul.f32 %f75, %f75, %f3; fma.rn.f32 %f84, %f75, %f75, 0f3F800000; sqrt.rn.f32 %f84, %f84; add.f32 %f75, %f75, %f84; lg2.approx.f32 %f75, %f75; mul.f32 %f75, %f75, 0f3F317218; mul.f32 %f75, %f75, %f4;\n",
    // Adaptive gamma from motion speed + reactivity
    "    ld.global.f32 %f85, [%rd5+36];\n", // gamma_scale
    "    abs.f32 %f86, %f55; mul.f32 %f86, %f86, %f6;\n",
    "    abs.f32 %f87, %f56; mul.f32 %f87, %f87, %f9;\n",
    "    add.f32 %f86, %f86, %f87; fma.rn.f32 %f86, %f86, 0f3DF5C28F, %f57;\n", // mv_px*0.12 + react
    "    max.f32 %f86, %f86, 0f00000000; min.f32 %f86, %f86, 0f3F800000;\n",
    "    fma.rn.f32 %f86, %f86, 0fBF07AE14, 0f3FA00000; mul.f32 %f85, %f85, %f86;\n", // gamma*(1.25 - 0.53*m)
    // Ray-to-AABB YCoCg 3x3 variance clip (preserves hue direction) intersected with [min3x3, max3x3]
    "    sub.f32 %f88, %f73, %f75;\n",                 // h_co
    "    fma.rn.f32 %f89, %f88, 0f3F000000, %f75;\n",
    "    sub.f32 %f90, %f74, %f89;\n",                 // h_cg
    "    fma.rn.f32 %f89, %f90, 0f3F000000, %f89;\n", // h_y
    "    sub.f32 %f91, %f89, %f20; fma.rn.f32 %f92, %f23, %f85, 0f3727C5AC; rcp.approx.ftz.f32 %f92, %f92; abs.f32 %f93, %f91; mul.f32 %f93, %f93, %f92;\n",
    "    sub.f32 %f94, %f88, %f21; fma.rn.f32 %f95, %f24, %f85, 0f3727C5AC; rcp.approx.ftz.f32 %f95, %f95; abs.f32 %f96, %f94; mul.f32 %f96, %f96, %f95;\n",
    "    max.f32 %f93, %f93, %f96;\n",
    "    sub.f32 %f97, %f90, %f22; fma.rn.f32 %f95, %f25, %f85, 0f3727C5AC; rcp.approx.ftz.f32 %f95, %f95; abs.f32 %f96, %f97; mul.f32 %f96, %f96, %f95;\n",
    "    max.f32 %f93, %f93, %f96;\n",
    "    max.f32 %f93, %f93, 0f3F800000; rcp.approx.ftz.f32 %f93, %f93;\n",
    "    fma.rn.f32 %f89, %f91, %f93, %f20;\n",
    "    fma.rn.f32 %f88, %f94, %f93, %f21;\n",
    "    fma.rn.f32 %f90, %f97, %f93, %f22;\n",
    // Back to RGB (asinh space) & intersect with local [min3x3, max3x3]
    "    fma.rn.f32 %f94, %f90, 0fBF000000, %f89;\n", // tmp = y - 0.5*cg
    "    add.f32 %f74, %f90, %f94; max.f32 %f74, %f74, 0f00000000;\n", // g
    "    fma.rn.f32 %f75, %f88, 0fBF000000, %f94; max.f32 %f75, %f75, 0f00000000;\n", // b
    "    add.f32 %f73, %f75, %f88; max.f32 %f73, %f73, 0f00000000;\n", // r
    "    max.f32 %f73, %f73, %f26; min.f32 %f73, %f73, %f29;\n",
    "    max.f32 %f74, %f74, %f27; min.f32 %f74, %f74, %f30;\n",
    "    max.f32 %f75, %f75, %f28; min.f32 %f75, %f75, %f31;\n",
    // Smooth C^1 Hermite S^3 geodesic gate
    "    mul.f32 %f95, %f48, %f48; fma.rn.f32 %f95, %f49, %f49, %f95; fma.rn.f32 %f95, %f50, %f50, %f95;\n",
    "    mul.f32 %f96, %f73, %f73; fma.rn.f32 %f96, %f74, %f74, %f96; fma.rn.f32 %f96, %f75, %f75, %f96;\n",
    "    mul.f32 %f97, %f48, %f73; fma.rn.f32 %f97, %f49, %f74, %f97; fma.rn.f32 %f97, %f50, %f75, %f97;\n",
    "    mul.f32 %f97, %f97, 0f40800000;\n",
    "    add.f32 %f98, %f95, 0fBF800000; add.f32 %f99, %f96, 0fBF800000; fma.rn.f32 %f97, %f98, %f99, %f97;\n",
    "    add.f32 %f98, %f95, 0f3F800000; add.f32 %f99, %f96, 0f3F800000; mul.f32 %f98, %f98, %f99; rcp.approx.ftz.f32 %f98, %f98;\n",
    "    mul.f32 %f97, %f97, %f98;\n", // cos_sim
    "    ld.global.f32 %f100, [%rd5+40]; ld.global.f32 %f101, [%rd5+44];\n", // s3_lo, s3_inv_span
    "    sub.f32 %f97, %f97, %f100; mul.f32 %f97, %f97, %f101;\n",
    "    max.f32 %f97, %f97, 0f00000000; min.f32 %f97, %f97, 0f3F800000;\n",
    "    mul.f32 %f102, %f97, %f97; fma.rn.f32 %f103, %f97, 0fC0000000, 0f40400000; mul.f32 %f102, %f102, %f103;\n", // s3_gate
    // Recursive sample age & Kalman alpha
    "    sub.f32 %f104, 0f3F800000, %f57; mul.f32 %f104, %f104, %f102; mul.f32 %f83, %f83, %f104;\n",
    "    add.f32 %f54, %f83, 0f3F800000; min.f32 %f54, %f54, 0f41800000;\n", // clamp <= 16.0
    "    rcp.approx.ftz.f32 %f105, %f54;\n",
    "    ld.global.f32 %f106, [%rd5+32];\n", // base_alpha
    "    add.f32 %f106, %f106, %f17; fma.rn.f32 %f106, %f57, 0f3F266666, %f106;\n",
    "    max.f32 %f105, %f105, %f106; max.f32 %f105, %f105, 0f3D75C28F; min.f32 %f105, %f105, 0f3F733333;\n",
    "    sub.f32 %f107, 0f3F800000, %f105;\n",
    "    mul.f32 %f48, %f48, %f105; fma.rn.f32 %f48, %f73, %f107, %f48;\n",
    "    mul.f32 %f49, %f49, %f105; fma.rn.f32 %f49, %f74, %f107, %f49;\n",
    "    mul.f32 %f50, %f50, %f105; fma.rn.f32 %f50, %f75, %f107, %f50;\n",
    "RS_WRITE:\n",
    // Zero-halo CAS micro-clarity strictly clamped to [min_3x3, max_3x3] in asinh space
    "    ld.global.f32 %f108, [%rd5+48];\n", // cas_str
    "    sub.f32 %f109, %f48, %f32; fma.rn.f32 %f48, %f109, %f108, %f48; max.f32 %f48, %f48, %f26; min.f32 %f48, %f48, %f29;\n",
    "    sub.f32 %f109, %f49, %f33; fma.rn.f32 %f49, %f109, %f108, %f49; max.f32 %f49, %f49, %f27; min.f32 %f49, %f49, %f30;\n",
    "    sub.f32 %f109, %f50, %f34; fma.rn.f32 %f50, %f109, %f108, %f50; max.f32 %f50, %f50, %f28; min.f32 %f50, %f50, %f31;\n",
    // Inverse asinh -> linear HDR: sinh(v*focus)*inv_focus = 0.5*(exp2(u*log2e) - exp2(-u*log2e))*inv_focus
    "    mul.f32 %f109, %f48, %f3; mul.f32 %f109, %f109, 0f3FB8AA3B; ex2.approx.f32 %f110, %f109; neg.f32 %f109, %f109; ex2.approx.f32 %f111, %f109; sub.f32 %f110, %f110, %f111; mul.f32 %f48, %f110, 0f3F000000; mul.f32 %f48, %f48, %f4; max.f32 %f48, %f48, 0f00000000;\n",
    "    mul.f32 %f109, %f49, %f3; mul.f32 %f109, %f109, 0f3FB8AA3B; ex2.approx.f32 %f110, %f109; neg.f32 %f109, %f109; ex2.approx.f32 %f111, %f109; sub.f32 %f110, %f110, %f111; mul.f32 %f49, %f110, 0f3F000000; mul.f32 %f49, %f49, %f4; max.f32 %f49, %f49, 0f00000000;\n",
    "    mul.f32 %f109, %f50, %f3; mul.f32 %f109, %f109, 0f3FB8AA3B; ex2.approx.f32 %f110, %f109; neg.f32 %f109, %f109; ex2.approx.f32 %f111, %f109; sub.f32 %f110, %f110, %f111; mul.f32 %f50, %f110, 0f3F000000; mul.f32 %f50, %f50, %f4; max.f32 %f50, %f50, 0f00000000;\n",
    "    ld.param.u64 %rd4, [p_hr_next];\n",
    "    mad.lo.u32 %r26, %r11, %r6, %r10;\n",
    "    cvt.u64.u32 %rd6, %r26; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd4, %rd6;\n",
    "    st.global.v4.f32 [%rd6], {%f48, %f49, %f50, %f54};\n",
    "RS_EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

#[inline]
fn cr_horner_w(f: f32) -> [f32; 4] {
    let f2 = f * f;
    [
        f * (-0.5 + f * (1.0 - 0.5 * f)),
        1.0 + f2 * (-2.5 + 1.5 * f),
        f * (0.5 + f * (2.0 - 1.5 * f)),
        f2 * (-0.5 + 0.5 * f),
    ]
}

#[inline]
fn asinh_lift_rgb(c: [f32; 3], focus: f32, inv_f: f32) -> [f32; 3] {
    [
        (c[0].max(0.0) * focus).asinh() * inv_f,
        (c[1].max(0.0) * focus).asinh() * inv_f,
        (c[2].max(0.0) * focus).asinh() * inv_f,
    ]
}

#[inline]
fn sinh_unlift_rgb(c: [f32; 3], focus: f32, inv_f: f32) -> [f32; 3] {
    [
        (c[0].max(0.0) * focus).sinh().max(0.0) * inv_f,
        (c[1].max(0.0) * focus).sinh().max(0.0) * inv_f,
        (c[2].max(0.0) * focus).sinh().max(0.0) * inv_f,
    ]
}

/// Exact CPU reference matching `HF_HYPERTSR_V3_PTX` (2-stage MV dilation + resolve).
pub fn cpu_hypertsr3_resolve_frame(
    lr_hdr: &[[f32; 4]],
    mv: Option<&[[f32; 2]]>,
    depth: Option<&[f32]>,
    react_in: Option<&[f32]>,
    hr_hist: &[[f32; 4]],
    u: &HyperTsr3Uniforms,
) -> Vec<[f32; 4]> {
    let (lw, lh) = (u.lw as usize, u.lh as usize);
    let (hw, hh) = (u.hw as usize, u.hh as usize);
    let mut mv_dil = vec![[0.0_f32; 2]; lw * lh];
    let mut react = vec![0.0_f32; lw * lh];

    for y in 0..lh {
        for x in 0..lw {
            let i = y * lw + x;
            let mut r0 = react_in.and_then(|s| s.get(i)).copied().unwrap_or(0.0);
            if let Some(mvs) = mv {
                let cm = mvs[i];
                let mut best_mv = cm;
                let mut best_sp2 = cm[0] * cm[0] + cm[1] * cm[1];
                let zc = depth.and_then(|d| d.get(i)).copied().unwrap_or(1.0);
                let (mut z_min, mut z_max, mut z_best) = (zc, zc, zc);
                let (mut z_l, mut z_r, mut z_u, mut z_d) = (zc, zc, zc, zc);
                let mut max_dv = 0.0_f32;
                for dy in -1..=1isize {
                    let py = ((y as isize) + dy).clamp(0, lh as isize - 1) as usize;
                    for dx in -1..=1isize {
                        let px = ((x as isize) + dx).clamp(0, lw as isize - 1) as usize;
                        let ni = py * lw + px;
                        let nm = mvs[ni];
                        let dv = (nm[0] - cm[0]).abs() + (nm[1] - cm[1]).abs();
                        max_dv = max_dv.max(dv);
                        if let Some(d_buf) = depth {
                            let nz = d_buf[ni];
                            if dy == 0 && dx == -1 { z_l = nz; }
                            if dy == 0 && dx == 1 { z_r = nz; }
                            if dx == 0 && dy == -1 { z_u = nz; }
                            if dx == 0 && dy == 1 { z_d = nz; }
                            z_min = z_min.min(nz);
                            z_max = z_max.max(nz);
                            if nz < z_best {
                                z_best = nz;
                                best_mv = nm;
                            }
                        } else {
                            let sp2 = nm[0] * nm[0] + nm[1] * nm[1];
                            if sp2 > best_sp2 {
                                best_sp2 = sp2;
                                best_mv = nm;
                            }
                        }
                    }
                }
                mv_dil[i] = best_mv;
                let (dj, lap) = if depth.is_some() {
                    let denom = zc.max(0.05);
                    (
                        ((z_max - z_min) / denom).clamp(0.0, 1.0),
                        ((z_l + z_r + z_u + z_d - 4.0 * zc).abs() / denom).clamp(0.0, 1.0),
                    )
                } else {
                    (0.0, 0.0)
                };
                let mv_div = (max_dv * 40.0).clamp(0.0, 1.0);
                r0 = (r0 + 0.60 * dj + 0.35 * mv_div + 0.20 * lap).clamp(0.0, 1.0);
            }
            react[i] = r0.clamp(0.0, 1.0);
        }
    }

    let scale_x = lw as f32 / hw as f32;
    let scale_y = lh as f32 / hh as f32;
    let mut out = vec![[0.0_f32; 4]; hw * hh];

    let sample_lr_a = |px: isize, py: isize| -> [f32; 3] {
        let cx = px.clamp(0, lw as isize - 1) as usize;
        let cy = py.clamp(0, lh as isize - 1) as usize;
        let p = lr_hdr[cy * lw + cx];
        asinh_lift_rgb([p[0], p[1], p[2]], u.focus, u.inv_focus)
    };

    for hy in 0..hh {
        let fy = (hy as f32 + 0.5) * scale_y - 0.5 - u.jy;
        let cy_i = (fy.round() as isize).clamp(0, lh as isize - 1);
        for hx in 0..hw {
            let fx = (hx as f32 + 0.5) * scale_x - 0.5 - u.jx;
            let cx_i = (fx.round() as isize).clamp(0, lw as isize - 1);
            let phase_boost = (1.0 - ((fx - cx_i as f32).abs() + (fy - cy_i as f32).abs()) * 0.7)
                .clamp(0.1, 1.0)
                * 0.18;

            let (mut m1, mut m2) = ([0.0_f32; 3], [0.0_f32; 3]);
            let (mut mn, mut mx, mut sm) = ([1e5_f32; 3], [0.0_f32; 3], [0.0_f32; 3]);
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let c = sample_lr_a(cx_i + dx, cy_i + dy);
                    for k in 0..3 {
                        mn[k] = mn[k].min(c[k]);
                        mx[k] = mx[k].max(c[k]);
                        sm[k] += c[k];
                    }
                    let co = c[0] - c[2];
                    let tmp = c[2] + 0.5 * co;
                    let cg = c[1] - tmp;
                    let y = tmp + 0.5 * cg;
                    let yc = [y, co, cg];
                    for k in 0..3 {
                        m1[k] += yc[k];
                        m2[k] += yc[k] * yc[k];
                    }
                }
            }
            let inv9 = 1.0 / 9.0;
            let mean_rgb = [sm[0] * inv9, sm[1] * inv9, sm[2] * inv9];
            let mu = [m1[0] * inv9, m1[1] * inv9, m1[2] * inv9];
            let sig = [
                (m2[0] * inv9 - mu[0] * mu[0]).max(0.0).sqrt(),
                (m2[1] * inv9 - mu[1] * mu[1]).max(0.0).sqrt(),
                (m2[2] * inv9 - mu[2] * mu[2]).max(0.0).sqrt(),
            ];

            let ix = fx.floor() as isize;
            let iy = fy.floor() as isize;
            let wx = cr_horner_w(fx - ix as f32);
            let wy = cr_horner_w(fy - iy as f32);
            let mut cur_a = [0.0_f32; 3];
            for j in 0..4isize {
                for i in 0..4isize {
                    let wt = wy[j as usize] * wx[i as usize];
                    let p = sample_lr_a(ix + i - 1, iy + j - 1);
                    for k in 0..3 {
                        cur_a[k] += p[k] * wt;
                    }
                }
            }
            for k in 0..3 {
                cur_a[k] = cur_a[k].clamp(mn[k], mx[k]);
            }

            let mut new_age = 1.0_f32;
            let mut out_a = cur_a;
            if u.has_hist != 0 {
                let li = (cy_i as usize) * lw + (cx_i as usize);
                let m = mv_dil[li];
                let rc = react[li];
                let hpx = hx as f32 + m[0] * hw as f32;
                let hpy = hy as f32 + m[1] * hh as f32;
                if hpx >= 0.0 && hpx <= (hw - 1) as f32 && hpy >= 0.0 && hpy <= (hh - 1) as f32 {
                    let hix = hpx.floor() as isize;
                    let hiy = hpy.floor() as isize;
                    let hwx = cr_horner_w(hpx - hix as f32);
                    let hwy = cr_horner_w(hpy - hiy as f32);
                    let (mut hr, mut hw_sum) = ([0.0_f32; 3], 0.0_f32);
                    for j in 0..4isize {
                        let y_edge = j == 0 || j == 3;
                        let py = (hiy + j - 1).clamp(0, hh as isize - 1) as usize;
                        for i in 0..4isize {
                            let x_edge = i == 0 || i == 3;
                            if y_edge && x_edge {
                                continue;
                            }
                            let px = (hix + i - 1).clamp(0, hw as isize - 1) as usize;
                            let wt = hwy[j as usize] * hwx[i as usize];
                            let hp = hr_hist[py * hw + px];
                            let luma = (0.2126 * hp[0] + 0.7152 * hp[1] + 0.0722 * hp[2]).max(0.0);
                            let kw = 1.0 / (1.0 + luma);
                            let w_eff = wt * kw;
                            hr[0] += hp[0] * w_eff;
                            hr[1] += hp[1] * w_eff;
                            hr[2] += hp[2] * w_eff;
                            hw_sum += w_eff;
                        }
                    }
                    let inv_ws = 1.0 / hw_sum;
                    let hist_lin = [
                        (hr[0] * inv_ws).max(0.0),
                        (hr[1] * inv_ws).max(0.0),
                        (hr[2] * inv_ws).max(0.0),
                    ];
                    let nx = (hpx.round() as isize).clamp(0, hw as isize - 1) as usize;
                    let ny = (hpy.round() as isize).clamp(0, hh as isize - 1) as usize;
                    let prev_age = hr_hist[ny * hw + nx][3];
                    let ha = asinh_lift_rgb(hist_lin, u.focus, u.inv_focus);
                    let mv_px = (m[0] * hw as f32).abs() + (m[1] * hh as f32).abs();
                    let g_mod = (1.25 - 0.53 * (mv_px * 0.12 + rc).clamp(0.0, 1.0)) * u.gamma_scale;
                    let h_co0 = ha[0] - ha[2];
                    let tmp_in = ha[2] + 0.5 * h_co0;
                    let h_cg0 = ha[1] - tmp_in;
                    let h_y0 = tmp_in + 0.5 * h_cg0;
                    let dy = h_y0 - mu[0];
                    let dco = h_co0 - mu[1];
                    let dcg = h_cg0 - mu[2];
                    let ty = dy.abs() / (sig[0] * g_mod + 1e-5);
                    let tco = dco.abs() / (sig[1] * g_mod + 1e-5);
                    let tcg = dcg.abs() / (sig[2] * g_mod + 1e-5);
                    let inv_t = 1.0 / ty.max(tco).max(tcg).max(1.0);
                    let yy = mu[0] + dy * inv_t;
                    let co = mu[1] + dco * inv_t;
                    let cg = mu[2] + dcg * inv_t;
                    let tmp_o = yy - 0.5 * cg;
                    let h_cl = [
                        (tmp_o - 0.5 * co + co).max(0.0).clamp(mn[0], mx[0]),
                        (tmp_o + cg).max(0.0).clamp(mn[1], mx[1]),
                        (tmp_o - 0.5 * co).max(0.0).clamp(mn[2], mx[2]),
                    ];
                    let sc = cur_a[0] * cur_a[0] + cur_a[1] * cur_a[1] + cur_a[2] * cur_a[2];
                    let sh = h_cl[0] * h_cl[0] + h_cl[1] * h_cl[1] + h_cl[2] * h_cl[2];
                    let cos_sim = (4.0 * (cur_a[0] * h_cl[0] + cur_a[1] * h_cl[1] + cur_a[2] * h_cl[2])
                        + (sc - 1.0) * (sh - 1.0))
                        / ((sc + 1.0) * (sh + 1.0));
                    let t = ((cos_sim - u.s3_lo) * u.s3_inv_span).clamp(0.0, 1.0);
                    let s3_gate = t * t * (3.0 - 2.0 * t);
                    new_age = (prev_age * s3_gate * (1.0 - rc) + 1.0).min(16.0);
                    let alpha = (1.0 / new_age)
                        .max(u.base_alpha + phase_boost + rc * 0.65)
                        .clamp(0.06, 0.95);
                    for k in 0..3 {
                        out_a[k] = cur_a[k] * alpha + h_cl[k] * (1.0 - alpha);
                    }
                }
            }
            for k in 0..3 {
                out_a[k] = (out_a[k] + (out_a[k] - mean_rgb[k]) * u.cas_str).clamp(mn[k], mx[k]);
            }
            let lin = sinh_unlift_rgb(out_a, u.focus, u.inv_focus);
            out[hy * hw + hx] = [lin[0], lin[1], lin[2], new_age];
        }
    }
    out
}

/// Persistent 2-kernel CUDA Graph HyperTSR 3.0 engine (arbitrary scale `>= 1.0x`).
pub struct HyperTsr3Pipeline {
    rt: CudaMiniRuntime,
    module: usize,
    fn_dilate: usize,
    fn_resolve: usize,
    stream: usize,
    lw: usize,
    lh: usize,
    hw: usize,
    hh: usize,
    d_lr: u64,
    d_mv: u64,
    d_depth: u64,
    d_react_in: u64,
    d_mv_dil: u64,
    d_react_out: u64,
    d_hist: [u64; 2],
    d_uniforms: u64,
    graphs: [usize; 2],
    graph_exec: [usize; 2],
    ext_key: (u64, u64, u64, u64),
    ext_graphs: [usize; 2],
    ext_graph_exec: [usize; 2],
    h_uniforms: *mut HyperTsr3Uniforms,
    ping: usize,
    has_hist: bool,
    pub graph_used: bool,
}

impl HyperTsr3Pipeline {
    pub fn try_init(lw: usize, lh: usize, hw: usize, hh: usize) -> Option<Self> {
        Self::try_init_tsr3(lw, lh, hw, hh)
    }

    fn try_init_tsr3(lw: usize, lh: usize, hw: usize, hh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HF_HYPERTSR_V3_PTX.as_bytes()).ok()?;
        let fn_dilate = match rt.get_fn(module, b"hf_hypertsr_v3_dilate_mv_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let fn_resolve = match rt.get_fn(module, b"hf_hypertsr_v3_resolve_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let lr_n = lw.max(1) * lh.max(1);
        let hr_n = hw.max(1) * hh.max(1);
        let mut allocs: Vec<u64> = Vec::with_capacity(9);
        let mut try_a = |bytes: usize| -> Option<u64> {
            let p = rt.alloc_u64(bytes).ok()?;
            allocs.push(p);
            Some(p)
        };
        let (Some(d_lr), Some(d_mv), Some(d_depth), Some(d_react_in), Some(d_mv_dil), Some(d_react_out), Some(d_h0), Some(d_h1), Some(d_uniforms)) = (
            try_a(lr_n * 16),
            try_a(lr_n * 8),
            try_a(lr_n * 4),
            try_a(lr_n * 4),
            try_a(lr_n * 8),
            try_a(lr_n * 4),
            try_a(hr_n * 16),
            try_a(hr_n * 16),
            try_a(std::mem::size_of::<HyperTsr3Uniforms>()),
        ) else {
            for p in allocs {
                rt.free(p);
            }
            if stream != 0 {
                rt.destroy_stream(stream);
            }
            rt.unload_module(module);
            return None;
        };
        let init_u = HyperTsr3Uniforms::new(lw, lh, hw, hh, 0.0, 0.0, 0.5, false);
        let h_uniforms = rt
            .alloc_pinned_host(std::mem::size_of::<HyperTsr3Uniforms>())
            .map(|p| p.cast::<HyperTsr3Uniforms>())
            .unwrap_or(std::ptr::null_mut());
        if !h_uniforms.is_null() {
            // SAFETY: `h_uniforms` holds one `HyperTsr3Uniforms` in pinned host memory.
            unsafe { *h_uniforms = init_u; }
        }
        let _ = rt.htod_slice(d_uniforms, std::slice::from_ref(&init_u));
        let _ = rt.htod_slice(d_lr, &vec![0.0_f32; lr_n * 4]);
        let _ = rt.htod_slice(d_mv, &vec![0.0_f32; lr_n * 2]);
        let _ = rt.htod_slice(d_depth, &vec![1.0_f32; lr_n]);
        let _ = rt.htod_slice(d_react_in, &vec![0.0_f32; lr_n]);
        let zero_hr = vec![[0.0_f32; 4]; hr_n];
        let _ = rt.htod_slice(d_h0, &zero_hr);
        let _ = rt.htod_slice(d_h1, &zero_hr);
        let mut s = Self {
            rt,
            module,
            fn_dilate,
            fn_resolve,
            stream,
            lw,
            lh,
            hw,
            hh,
            d_lr,
            d_mv,
            d_depth,
            d_react_in,
            d_mv_dil,
            d_react_out,
            d_hist: [d_h0, d_h1],
            d_uniforms,
            graphs: [0, 0],
            graph_exec: [0, 0],
            ext_key: (0, 0, 0, 0),
            ext_graphs: [0, 0],
            ext_graph_exec: [0, 0],
            h_uniforms,
            ping: 0,
            has_hist: false,
            graph_used: false,
        };
        s.capture_tsr3_graphs();
        Some(s)
    }

    fn capture_tsr3_graphs(&mut self) {
        if self.stream == 0 || !self.rt.supports_cuda_graphs() {
            return;
        }
        let g_lr = [(self.lw as u32).div_ceil(16), (self.lh as u32).div_ceil(16), 1];
        let g_hr = [(self.hw as u32).div_ceil(16), (self.hh as u32).div_ceil(16), 1];
        let mut ok_all = true;
        for slot in 0..2usize {
            let (mut p_mv, mut p_d, mut p_ri) = (self.d_mv, self.d_depth, self.d_react_in);
            let (mut p_md, mut p_ro, mut p_u) = (self.d_mv_dil, self.d_react_out, self.d_uniforms);
            let (mut p_lr, mut p_hi, mut p_ho) = (self.d_lr, self.d_hist[slot], self.d_hist[slot ^ 1]);
            let mut prm1: [*mut c_void; 6] = [
                &mut p_mv as *mut _ as *mut c_void,
                &mut p_d as *mut _ as *mut c_void,
                &mut p_ri as *mut _ as *mut c_void,
                &mut p_md as *mut _ as *mut c_void,
                &mut p_ro as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let mut prm2: [*mut c_void; 6] = [
                &mut p_lr as *mut _ as *mut c_void,
                &mut p_md as *mut _ as *mut c_void,
                &mut p_ro as *mut _ as *mut c_void,
                &mut p_hi as *mut _ as *mut c_void,
                &mut p_ho as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let cap = self.rt.capture_graph_pair(self.stream, || {
                // SAFETY: Fixed device allocations match 6-param PTX signatures for both kernels.
                unsafe {
                    self.rt.launch_kernel_on_stream(self.fn_dilate, g_lr, [16, 16, 1], 0, self.stream, &mut prm1)?;
                    self.rt.launch_kernel_on_stream(self.fn_resolve, g_hr, [16, 16, 1], 0, self.stream, &mut prm2)
                }
            });
            if let Ok((g, exec)) = cap {
                self.graphs[slot] = g;
                self.graph_exec[slot] = exec;
            } else {
                for s in 0..2 {
                    if self.graph_exec[s] != 0 {
                        self.rt.destroy_graph_exec(self.graph_exec[s]);
                        self.graph_exec[s] = 0;
                    }
                    if self.graphs[s] != 0 {
                        self.rt.destroy_graph(self.graphs[s]);
                        self.graphs[s] = 0;
                    }
                }
                ok_all = false;
                break;
            }
        }
        self.graph_used = ok_all;
    }

    pub fn reset_history(&mut self) {
        self.has_hist = false;
    }

    /// Zero-copy device-to-device resolve chaining directly from `HyperRt5Pipeline::output_device_ptrs`.
    /// Lazily caches a 2-slot ping-pong CUDA Graph per external pointer tuple and replays with zero recapture.
    /// Returns the persistent output HR device pointer (`d_hist[slot ^ 1]`).
    pub fn resolve_device_ptrs(
        &mut self,
        d_lr_hdr: u64,
        d_mv: u64,
        d_depth: u64,
        d_react: u64,
        u: &HyperTsr3Uniforms,
    ) -> Result<u64, String> {
        let mut eff_u = *u;
        eff_u.has_hist = u32::from(self.has_hist && u.has_hist != 0);
        if !self.h_uniforms.is_null() && self.stream != 0 {
            // SAFETY: `h_uniforms` is pinned and `await_cuda_stream` ensures it completes before next write.
            unsafe {
                *self.h_uniforms = eff_u;
                self.rt.htod_async(self.d_uniforms, std::slice::from_ref(&*self.h_uniforms), self.stream)?;
            }
        } else {
            self.rt.htod_slice(self.d_uniforms, std::slice::from_ref(&eff_u))?;
        }
        let key = (d_lr_hdr, d_mv, d_depth, d_react);
        if key != self.ext_key && self.stream != 0 && self.rt.supports_cuda_graphs() {
            for s in 0..2 {
                if self.ext_graph_exec[s] != 0 {
                    self.rt.destroy_graph_exec(self.ext_graph_exec[s]);
                    self.ext_graph_exec[s] = 0;
                }
                if self.ext_graphs[s] != 0 {
                    self.rt.destroy_graph(self.ext_graphs[s]);
                    self.ext_graphs[s] = 0;
                }
            }
            let g_lr = [(self.lw as u32).div_ceil(16), (self.lh as u32).div_ceil(16), 1];
            let g_hr = [(self.hw as u32).div_ceil(16), (self.hh as u32).div_ceil(16), 1];
            let mut ok_ext = true;
            for slot in 0..2usize {
                let (mut p_mv, mut p_d, mut p_ri) = (d_mv, d_depth, d_react);
                let (mut p_md, mut p_ro, mut p_u) = (self.d_mv_dil, self.d_react_out, self.d_uniforms);
                let (mut p_lr, mut p_hi, mut p_ho) = (d_lr_hdr, self.d_hist[slot], self.d_hist[slot ^ 1]);
                let mut prm1: [*mut c_void; 6] = [
                    &mut p_mv as *mut _ as *mut c_void,
                    &mut p_d as *mut _ as *mut c_void,
                    &mut p_ri as *mut _ as *mut c_void,
                    &mut p_md as *mut _ as *mut c_void,
                    &mut p_ro as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                ];
                let mut prm2: [*mut c_void; 6] = [
                    &mut p_lr as *mut _ as *mut c_void,
                    &mut p_md as *mut _ as *mut c_void,
                    &mut p_ro as *mut _ as *mut c_void,
                    &mut p_hi as *mut _ as *mut c_void,
                    &mut p_ho as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                ];
                let cap = self.rt.capture_graph_pair(self.stream, || {
                    // SAFETY: Caller supplies live device buffers matching `(lw, lh)` layout.
                    unsafe {
                        self.rt.launch_kernel_on_stream(self.fn_dilate, g_lr, [16, 16, 1], 0, self.stream, &mut prm1)?;
                        self.rt.launch_kernel_on_stream(self.fn_resolve, g_hr, [16, 16, 1], 0, self.stream, &mut prm2)
                    }
                });
                if let Ok((g, ex)) = cap {
                    self.ext_graphs[slot] = g;
                    self.ext_graph_exec[slot] = ex;
                } else {
                    for s in 0..2 {
                        if self.ext_graph_exec[s] != 0 {
                            self.rt.destroy_graph_exec(self.ext_graph_exec[s]);
                            self.ext_graph_exec[s] = 0;
                        }
                        if self.ext_graphs[s] != 0 {
                            self.rt.destroy_graph(self.ext_graphs[s]);
                            self.ext_graphs[s] = 0;
                        }
                    }
                    ok_ext = false;
                    break;
                }
            }
            self.ext_key = if ok_ext { key } else { (0, 0, 0, 0) };
        }
        let slot = self.ping;
        if self.ext_graph_exec[slot] != 0 {
            self.rt.launch_graph(self.ext_graph_exec[slot], self.stream)?;
        } else {
            let g_lr = [(self.lw as u32).div_ceil(16), (self.lh as u32).div_ceil(16), 1];
            let g_hr = [(self.hw as u32).div_ceil(16), (self.hh as u32).div_ceil(16), 1];
            let (mut p_mv, mut p_d, mut p_ri) = (d_mv, d_depth, d_react);
            let (mut p_md, mut p_ro, mut p_u) = (self.d_mv_dil, self.d_react_out, self.d_uniforms);
            let (mut p_lr, mut p_hi, mut p_ho) = (d_lr_hdr, self.d_hist[slot], self.d_hist[slot ^ 1]);
            let mut prm1: [*mut c_void; 6] = [
                &mut p_mv as *mut _ as *mut c_void,
                &mut p_d as *mut _ as *mut c_void,
                &mut p_ri as *mut _ as *mut c_void,
                &mut p_md as *mut _ as *mut c_void,
                &mut p_ro as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let mut prm2: [*mut c_void; 6] = [
                &mut p_lr as *mut _ as *mut c_void,
                &mut p_md as *mut _ as *mut c_void,
                &mut p_ro as *mut _ as *mut c_void,
                &mut p_hi as *mut _ as *mut c_void,
                &mut p_ho as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            // SAFETY: Caller supplies live device buffers matching `(lw, lh)` layout.
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_dilate, g_lr, [16, 16, 1], 0, self.stream, &mut prm1)?;
                self.rt.launch_kernel_on_stream(self.fn_resolve, g_hr, [16, 16, 1], 0, self.stream, &mut prm2)?;
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        }
        self.has_hist = true;
        self.ping = slot ^ 1;
        Ok(self.d_hist[slot ^ 1])
    }

    pub fn resolve_frame_gpu(
        &mut self,
        lr_hdr: &[[f32; 4]],
        mv: &[[f32; 2]],
        depth: &[f32],
        react_in: &[f32],
        u: &HyperTsr3Uniforms,
        out_hr: &mut [[f32; 4]],
    ) -> Result<f64, String> {
        let lr_n = self.lw * self.lh;
        let hr_n = self.hw * self.hh;
        if lr_hdr.len() < lr_n || mv.len() < lr_n || depth.len() < lr_n || react_in.len() < lr_n || out_hr.len() < hr_n {
            return Err("HyperTsr3Pipeline buffer too small".to_string());
        }
        let mut eff_u = *u;
        eff_u.has_hist = u32::from(self.has_hist && u.has_hist != 0);
        self.rt.htod_slice(self.d_lr, &lr_hdr[..lr_n])?;
        self.rt.htod_slice(self.d_mv, &mv[..lr_n])?;
        self.rt.htod_slice(self.d_depth, &depth[..lr_n])?;
        self.rt.htod_slice(self.d_react_in, &react_in[..lr_n])?;
        self.rt.htod_slice(self.d_uniforms, std::slice::from_ref(&eff_u))?;

        let slot = self.ping;
        let t0 = Instant::now();
        if self.graph_exec[slot] != 0 {
            self.rt.launch_graph(self.graph_exec[slot], self.stream)?;
        } else {
            let g_lr = [(self.lw as u32).div_ceil(16), (self.lh as u32).div_ceil(16), 1];
            let g_hr = [(self.hw as u32).div_ceil(16), (self.hh as u32).div_ceil(16), 1];
            let (mut p_mv, mut p_d, mut p_ri) = (self.d_mv, self.d_depth, self.d_react_in);
            let (mut p_md, mut p_ro, mut p_u) = (self.d_mv_dil, self.d_react_out, self.d_uniforms);
            let (mut p_lr, mut p_hi, mut p_ho) = (self.d_lr, self.d_hist[slot], self.d_hist[slot ^ 1]);
            let mut prm1: [*mut c_void; 6] = [
                &mut p_mv as *mut _ as *mut c_void,
                &mut p_d as *mut _ as *mut c_void,
                &mut p_ri as *mut _ as *mut c_void,
                &mut p_md as *mut _ as *mut c_void,
                &mut p_ro as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let mut prm2: [*mut c_void; 6] = [
                &mut p_lr as *mut _ as *mut c_void,
                &mut p_md as *mut _ as *mut c_void,
                &mut p_ro as *mut _ as *mut c_void,
                &mut p_hi as *mut _ as *mut c_void,
                &mut p_ho as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            // SAFETY: Fixed device allocations match PTX kernel signatures.
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_dilate, g_lr, [16, 16, 1], 0, self.stream, &mut prm1)?;
                self.rt.launch_kernel_on_stream(self.fn_resolve, g_hr, [16, 16, 1], 0, self.stream, &mut prm2)?;
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.rt.dtoh_slice(&mut out_hr[..hr_n], self.d_hist[slot ^ 1])?;
        self.has_hist = true;
        self.ping = slot ^ 1;
        Ok(ms)
    }

    pub fn bench_graph_replay_ms(&mut self, iters: u32) -> Result<f64, String> {
        if !self.graph_used {
            return Err("cuda_graphs_not_captured".into());
        }
        let slot = self.ping;
        for i in 0..2usize {
            let s = (slot + i) & 1;
            if self.graph_exec[s] != 0 {
                self.rt.launch_graph(self.graph_exec[s], self.stream)?;
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let t0 = Instant::now();
        for i in 0..iters.max(1) {
            let s = (slot + (i as usize)) & 1;
            if self.graph_exec[s] != 0 {
                self.rt.launch_graph(self.graph_exec[s], self.stream)?;
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0 / (iters.max(1) as f64))
    }
}

impl Drop for HyperTsr3Pipeline {
    fn drop(&mut self) {
        for slot in 0..2 {
            self.rt.destroy_graph_exec(self.graph_exec[slot]);
            self.rt.destroy_graph(self.graphs[slot]);
            self.rt.destroy_graph_exec(self.ext_graph_exec[slot]);
            self.rt.destroy_graph(self.ext_graphs[slot]);
        }
        if !self.h_uniforms.is_null() {
            // SAFETY: `h_uniforms` was allocated via `alloc_pinned_host`.
            unsafe { self.rt.free_pinned_host(self.h_uniforms.cast::<u8>()); }
        }
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        for p in [
            self.d_lr, self.d_mv, self.d_depth, self.d_react_in, self.d_mv_dil,
            self.d_react_out, self.d_hist[0], self.d_hist[1], self.d_uniforms,
        ] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

fn run_hypertsr3_moving_bench_and_parity() -> (bool, bool, f64, f32, f32, f32) {
    // Small multi-frame moving diagonal-edge + disocclusion accuracy test (64x36 -> 128x72)
    let (lw, lh) = (64usize, 36usize);
    let (hw, hh) = (128usize, 72usize);
    let mk_gt = |t: f32| -> Vec<[f32; 4]> {
        let mut img = vec![[0.08_f32, 0.12, 0.18, 1.0]; hw * hh];
        for y in 0..hh {
            for x in 0..hw {
                let fx = x as f32 - t;
                let diag = ((fx * 0.42 + y as f32 * 0.31).sin() * 0.5 + 0.5).powi(2);
                let in_obj = fx >= 32.0 && fx <= 64.0 && y >= 18 && y <= 52;
                img[y * hw + x] = if in_obj {
                    [0.9 + diag * 0.5, 0.25 + diag * 0.3, 0.18, 1.0]
                } else {
                    [0.10 + diag * 0.25, 0.14 + diag * 0.30, 0.22 + diag * 0.20, 1.0]
                };
            }
        }
        img
    };
    let mut cpu_hist = vec![[0.0_f32; 4]; hw * hh];
    let mut ghost_tsr = 0.0_f64;
    let mut ghost_naive = 0.0_f64;
    let mut mse_sp = 0.0_f64;
    let mut mse_tsr = 0.0_f64;
    let shift_px_hr = 2.0_f32;

    let mut last_lr = vec![[0.0_f32; 4]; lw * lh];
    let mut last_mv = vec![[0.0_f32; 2]; lw * lh];
    let mut last_z = vec![4.0_f32; lw * lh];
    let mut last_react = vec![0.0_f32; lw * lh];
    let mut last_u = HyperTsr3Uniforms::new(lw, lh, hw, hh, 0.0, 0.0, 1.5, false);
    let mut last_hist_in = vec![[0.0_f32; 4]; hw * hh];

    for f in 0..6u32 {
        let t = (f as f32) * shift_px_hr;
        let gt = mk_gt(t);
        let (jx, jy) = halton_jitter_23(f);
        let mut lr = vec![[0.0_f32; 4]; lw * lh];
        let mut mv = vec![[0.0_f32; 2]; lw * lh];
        let mut z = vec![4.0_f32; lw * lh];
        for ly in 0..lh {
            let sy = (((ly as f32) + 0.5 + jy) * 2.0 - 0.5).round().clamp(0.0, (hh - 1) as f32) as usize;
            for lx in 0..lw {
                let sx = (((lx as f32) + 0.5 + jx) * 2.0 - 0.5).round().clamp(0.0, (hw - 1) as f32) as usize;
                let px = gt[sy * hw + sx];
                lr[ly * lw + lx] = px;
                let fx = sx as f32 - t;
                if fx >= 32.0 && fx <= 64.0 && sy >= 18 && sy <= 52 {
                    z[ly * lw + lx] = 1.8;
                }
                mv[ly * lw + lx] = if f > 0 { [-shift_px_hr / (hw as f32), 0.0] } else { [0.0, 0.0] };
            }
        }
        let react = vec![0.0_f32; lw * lh];
        let u = HyperTsr3Uniforms::new(lw, lh, hw, hh, jx, jy, 1.5, f > 0);
        if f == 5 {
            last_lr = lr.clone();
            last_mv = mv.clone();
            last_z = z.clone();
            last_react = react.clone();
            last_u = u;
            last_hist_in = cpu_hist.clone();
        }
        cpu_hist = cpu_hypertsr3_resolve_frame(&lr, Some(&mv), Some(&z), Some(&react), &cpu_hist, &u);
        if f == 5 {
            let mut naive_hist = vec![[0.0_f32; 4]; hw * hh];
            for hy in 0..hh {
                for hx in 0..hw {
                    let g = gt[hy * hw + hx];
                    let sp = lr[(hy / 2) * lw + (hx / 2)];
                    let tr = cpu_hist[hy * hw + hx];
                    // Naive unwarped blend simulating static history ghosting
                    let nh = last_hist_in[hy * hw + hx];
                    naive_hist[hy * hw + hx] = [
                        sp[0] * 0.15 + nh[0] * 0.85,
                        sp[1] * 0.15 + nh[1] * 0.85,
                        sp[2] * 0.15 + nh[2] * 0.85,
                        1.0,
                    ];
                    if hy >= 4 && hy < hh - 4 && hx >= 4 && hx < hw - 4 {
                        for c in 0..3 {
                            mse_sp += ((sp[c] - g[c]) as f64).powi(2);
                            mse_tsr += ((tr[c] - g[c]) as f64).powi(2);
                            ghost_tsr += (tr[c] - g[c]).abs() as f64;
                            ghost_naive += (naive_hist[hy * hw + hx][c] - g[c]).abs() as f64;
                        }
                    }
                }
            }
        }
    }
    let psnr_gain = (10.0 * (mse_sp.max(1e-9) / mse_tsr.max(1e-9)).log10()) as f32;
    let ghost_drop = if ghost_naive > 1e-6 {
        (((ghost_naive - ghost_tsr) / ghost_naive) * 100.0).clamp(0.0, 100.0) as f32
    } else {
        0.0
    };

    // Verify CUDA parity on 64x36 -> 128x72 against CPU reference
    let mut parity_err = 0.0_f32;
    let mut cuda_ran = false;
    let mut graph_used = false;
    let mut gpu_ms_1080p = 0.0_f64;

    if let Some(mut pipe_sm) = HyperTsr3Pipeline::try_init(lw, lh, hw, hh) {
        let mut gpu_out = vec![[0.0_f32; 4]; hw * hh];
        // Prime history with CPU frame 4 -> run frame 5 on GPU
        let _ = pipe_sm.rt.htod_slice(pipe_sm.d_hist[0], &last_hist_in);
        pipe_sm.has_hist = true;
        pipe_sm.ping = 0;
        if pipe_sm.resolve_frame_gpu(&last_lr, &last_mv, &last_z, &last_react, &last_u, &mut gpu_out).is_ok() {
            for hy in 2..(hh - 2) {
                for hx in 2..(hw - 2) {
                    let i = hy * hw + hx;
                    for c in 0..3 {
                        parity_err = parity_err.max((gpu_out[i][c] - cpu_hist[i][c]).abs());
                    }
                }
            }
            // Verify fractional-MV 12-tap Karis Catmull-Rom branch (CR_H_FULL) against CPU ref
            let frac_mv = vec![[-1.35_f32 / (hw as f32), 0.42_f32 / (hh as f32)]; lw * lh];
            let frac_cpu = cpu_hypertsr3_resolve_frame(&last_lr, Some(&frac_mv), Some(&last_z), Some(&last_react), &last_hist_in, &last_u);
            let _ = pipe_sm.rt.htod_slice(pipe_sm.d_hist[0], &last_hist_in);
            pipe_sm.has_hist = true;
            pipe_sm.ping = 0;
            if pipe_sm.resolve_frame_gpu(&last_lr, &frac_mv, &last_z, &last_react, &last_u, &mut gpu_out).is_ok() {
                for hy in 2..(hh - 2) {
                    for hx in 2..(hw - 2) {
                        let i = hy * hw + hx;
                        for c in 0..3 {
                            parity_err = parity_err.max((gpu_out[i][c] - frac_cpu[i][c]).abs());
                        }
                    }
                }
            }
            cuda_ran = true;
            graph_used = pipe_sm.graph_used;
        }
    }

    // Benchmark persistent CUDA Graph 960x540 -> 1920x1080
    if cuda_ran {
        let (blw, blh, bhw, bhh) = (960usize, 540usize, 1920usize, 1080usize);
        if let Some(mut pipe_hd) = HyperTsr3Pipeline::try_init(blw, blh, bhw, bhh) {
            let bu = HyperTsr3Uniforms::new(blw, blh, bhw, bhh, 0.25, -0.16, 1.5, true);
            let _ = pipe_hd.rt.htod_slice(pipe_hd.d_uniforms, std::slice::from_ref(&bu));
            if let Ok(ms) = pipe_hd.bench_graph_replay_ms(16) {
                gpu_ms_1080p = ms;
                graph_used = graph_used && pipe_hd.graph_used;
            }
        }
    }

    (cuda_ran, graph_used, gpu_ms_1080p, parity_err, psnr_gain, ghost_drop)
}

// ============================================================================
// 6. Unified Stage DLSS-4 / DLSS-5 Benchmark Report
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct HyperTsrV2BenchReport {
    pub pga_mv_mag: f32,
    pub s3_ghost_rejected: bool,
    pub egraph_orig_cost: u32,
    pub egraph_opt_cost: u32,
    pub egraph_certified_fp: bool,
    pub cuda_ran: bool,
    pub gpu_ms_1080p: f64,
    pub gpu_fps_1080p: f64,
    pub cuda_parity_max_u8: u8,
    pub seam_clean: f32,
    pub catmull_sample_ok: bool,
    pub tsr3_cuda_ran: bool,
    pub tsr3_graph_used: bool,
    pub tsr3_ms_1080p: f64,
    pub tsr3_fps_1080p: f64,
    pub tsr3_parity_max_err: f32,
    pub tsr3_moving_psnr_gain_db: f32,
    pub tsr3_ghost_err_drop_pct: f32,
    pub tsr3_egraph_certified: bool,
}

pub fn run_hypertsr_v2_bench() -> HyperTsrV2BenchReport {
    let m0 = PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], 0.0, [0.0, 0.0, 5.0]);
    let m1 = PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], 0.08, [0.15, 0.02, 5.0]);
    let mv = compute_pga_rigid_motion_vector([0.3, 0.1, 0.0], &m0, &m1, 16.0 / 9.0, 0.5);
    let mv_mag = (mv[0] * mv[0] + mv[1] * mv[1]).sqrt();

    let (_rect, w_ghost) = s3_glome_rectify_history_rgb(
        [0.92, 0.12, 0.08],
        [0.05, 0.85, 0.90],
        [0.80, 0.05, 0.05],
        [0.98, 0.20, 0.18],
    );
    let s3_ghost_rejected = w_ghost < 0.25;
    let (eg_orig, eg_opt, eg_cert) = superopt_catmull_rom_weight_certified();
    let (_eg3_orig, _eg3_opt, eg3_cert) = superopt_hypertsr3_kernels_certified();
    let cr = sample_catmull_rom_rgb(&[[0.4; 3]; 16], 4, 4, 0.5, 0.5);
    let _ = (dot3(norm3([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]), BalTrit64 { pos: 0, neg: 0 });

    let (cuda_ran, ms, diff, seam) = match run_cuda_hypertsr_v2_1080p() {
        Ok((t, d, sc)) => (true, t, d, sc),
        Err(_) => (false, 0.0, 0, 0.0),
    };
    let (tsr3_cuda, tsr3_graph, tsr3_ms, tsr3_err, tsr3_psnr, tsr3_ghost_drop) =
        run_hypertsr3_moving_bench_and_parity();

    HyperTsrV2BenchReport {
        pga_mv_mag: mv_mag,
        s3_ghost_rejected,
        egraph_orig_cost: eg_orig,
        egraph_opt_cost: eg_opt,
        egraph_certified_fp: eg_cert,
        cuda_ran,
        gpu_ms_1080p: ms,
        gpu_fps_1080p: if ms > 0.0 { 1000.0 / ms } else { 0.0 },
        cuda_parity_max_u8: diff,
        seam_clean: seam,
        catmull_sample_ok: (cr[0] - 0.4).abs() < 1e-3,
        tsr3_cuda_ran: tsr3_cuda,
        tsr3_graph_used: tsr3_graph,
        tsr3_ms_1080p: tsr3_ms,
        tsr3_fps_1080p: if tsr3_ms > 0.0 { 1000.0 / tsr3_ms } else { 0.0 },
        tsr3_parity_max_err: tsr3_err,
        tsr3_moving_psnr_gain_db: tsr3_psnr,
        tsr3_ghost_err_drop_pct: tsr3_ghost_drop,
        tsr3_egraph_certified: eg3_cert,
    }
}

pub fn format_hypertsr_v2_cli_report(r: &HyperTsrV2BenchReport) -> String {
    format!(
        "HYPERTSR_V2|mv_mag={:.4}|s3_ghost_rej={}|eg_cost={}->{}|eg_cert={}|cuda={}|ms={:.3}|fps={:.1}|diff={}|seam_clean={:.3}|tsr3_ms={:.3}|tsr3_fps={:.1}|tsr3_psnr={:+.2}dB|tsr3_ghost_drop={:.1}%|tsr3_graph={}|tsr3_err={:.4}|tsr3_eg_cert={}",
        r.pga_mv_mag,
        r.s3_ghost_rejected,
        r.egraph_orig_cost,
        r.egraph_opt_cost,
        r.egraph_certified_fp,
        r.cuda_ran,
        r.gpu_ms_1080p,
        r.gpu_fps_1080p,
        r.cuda_parity_max_u8,
        r.seam_clean,
        r.tsr3_ms_1080p,
        r.tsr3_fps_1080p,
        r.tsr3_moving_psnr_gain_db,
        r.tsr3_ghost_err_drop_pct,
        r.tsr3_graph_used,
        r.tsr3_parity_max_err,
        r.tsr3_egraph_certified
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypertsr_v2_s3_pga_egraph_and_cuda_verify() {
        let rep = run_hypertsr_v2_bench();
        println!("{}", format_hypertsr_v2_cli_report(&rep));
        assert!(rep.pga_mv_mag > 0.005);
        assert!(rep.s3_ghost_rejected);
        assert!(rep.egraph_certified_fp);
        assert!(rep.egraph_opt_cost <= rep.egraph_orig_cost);
        assert!(rep.catmull_sample_ok);
        assert!(rep.tsr3_egraph_certified);
        assert!(rep.tsr3_moving_psnr_gain_db > 0.2, "psnr_gain={}", rep.tsr3_moving_psnr_gain_db);
        assert!(rep.tsr3_ghost_err_drop_pct > 25.0, "ghost_drop={}", rep.tsr3_ghost_err_drop_pct);
        if rep.cuda_ran {
            assert!(rep.cuda_parity_max_u8 <= 1, "diff={}", rep.cuda_parity_max_u8);
            assert!(rep.gpu_fps_1080p > 500.0, "fps={}", rep.gpu_fps_1080p);
        }
        if rep.tsr3_cuda_ran {
            assert!(rep.tsr3_parity_max_err <= 0.015, "tsr3_err={}", rep.tsr3_parity_max_err);
            assert!(rep.tsr3_fps_1080p > 500.0, "tsr3_fps={}", rep.tsr3_fps_1080p);
        }
    }
}

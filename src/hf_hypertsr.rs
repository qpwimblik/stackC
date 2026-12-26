//! Phase A & Phase C: Next-Gen HyperTSR (`asinh`-HDR Halton Temporal Super-Resolution),
//! `W1.58A8` Neural Ray-Reconstruction CUDA PTX Kernel, Tangent Zero-Halo Sharpening,
//! Morton-23 Sparse Radiance Probe GI Cache, Curvature Specular AA & AgX-`asinh` Tonemap.
//!
//! Pure Rust `std` + shared `CudaMiniRuntime` (`nvcuda.dll`). Zero external crates, zero new FFI.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::morton23_enc;
use crate::ecstatica_core::{dot3, norm3, CameraFrame};
use crate::hf_tspline_cuda::CudaMiniRuntime;
use crate::hyperfocal::halton;

// ============================================================================
// 1. Halton (2,3) Sub-Pixel Jitter & Analytical 3D Motion Vectors
// ============================================================================

#[inline]
pub fn halton_jitter_23(frame_idx: u32) -> (f32, f32) {
    let idx = (frame_idx as usize).saturating_add(1);
    let jx = (halton(idx, 2) as f32) - 0.5;
    let jy = (halton(idx, 3) as f32) - 0.5;
    (jx, jy)
}

#[inline]
fn project_uv(world_p: [f32; 3], cam: &CameraFrame) -> [f32; 2] {
    let rx = world_p[0] - cam.eye[0];
    let ry = world_p[1] - cam.eye[1];
    let rz = world_p[2] - cam.eye[2];
    let rel = [rx, ry, rz];
    let z = dot3(rel, cam.fwd).max(0.05);
    let sx = z * cam.aspect * cam.tan_half_fov.max(1e-4);
    let sy = z * cam.tan_half_fov.max(1e-4);
    let ndc_x = dot3(rel, cam.right) / sx.max(1e-5);
    let ndc_y = dot3(rel, cam.up) / sy.max(1e-5);
    [ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5]
}

/// Exact analytical UV motion vector from `curr_cam` back to `prev_cam` at `world_p`.
#[inline]
pub fn compute_analytical_motion_vector(
    world_p: [f32; 3],
    prev_cam: &CameraFrame,
    curr_cam: &CameraFrame,
) -> [f32; 2] {
    let uv_prev = project_uv(world_p, prev_cam);
    let uv_curr = project_uv(world_p, curr_cam);
    [uv_prev[0] - uv_curr[0], uv_prev[1] - uv_curr[1]]
}

// ============================================================================
// 2. Catmull-Rom History Resampling, YCoCg Clipping & asinh-HDR HyperTSR
// ============================================================================

#[inline]
fn cr_weights(f: f32) -> [f32; 4] {
    let f2 = f * f;
    let f3 = f2 * f;
    [
        -0.5 * f + f2 - 0.5 * f3,
        1.0 - 2.5 * f2 + 1.5 * f3,
        0.5 * f + 2.0 * f2 - 1.5 * f3,
        -0.5 * f2 + 0.5 * f3,
    ]
}

pub fn sample_catmull_rom_rgb(img: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32) -> [f32; 3] {
    if w == 0 || h == 0 || img.len() < w * h {
        return [0.0; 3];
    }
    let sx = (u.clamp(0.0, 1.0) * (w as f32)) - 0.5;
    let sy = (v.clamp(0.0, 1.0) * (h as f32)) - 0.5;
    let ix = sx.floor() as isize;
    let iy = sy.floor() as isize;
    let wx = cr_weights(sx - (ix as f32));
    let wy = cr_weights(sy - (iy as f32));
    let wi = (w - 1) as isize;
    let hi = (h - 1) as isize;
    let mut out = [0.0_f32; 3];
    for dy in -1..=2isize {
        let py = (iy + dy).clamp(0, hi) as usize;
        let wy_d = wy[(dy + 1) as usize];
        for dx in -1..=2isize {
            let px = (ix + dx).clamp(0, wi) as usize;
            let wt = wy_d * wx[(dx + 1) as usize];
            let p = img[py * w + px];
            out[0] += p[0] * wt;
            out[1] += p[1] * wt;
            out[2] += p[2] * wt;
        }
    }
    [out[0].max(0.0), out[1].max(0.0), out[2].max(0.0)]
}

#[inline]
pub fn rgb_to_ycocg(c: [f32; 3]) -> [f32; 3] {
    let co = c[0] - c[2];
    let tmp = c[2] + co * 0.5;
    let cg = c[1] - tmp;
    let y = tmp + cg * 0.5;
    [y, co, cg]
}

#[inline]
pub fn ycocg_to_rgb(c: [f32; 3]) -> [f32; 3] {
    let tmp = c[0] - c[2] * 0.5;
    let g = c[2] + tmp;
    let b = tmp - c[1] * 0.5;
    let r = b + c[1];
    [r.max(0.0), g.max(0.0), b.max(0.0)]
}

pub fn ycocg_variance_clip_3x3(
    curr: &[[f32; 3]],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    hist: [f32; 3],
    gamma: f32,
) -> [f32; 3] {
    if w == 0 || h == 0 || curr.len() < w * h {
        return hist;
    }
    let mut m1 = [0.0_f32; 3];
    let mut m2 = [0.0_f32; 3];
    let wi = (w - 1) as isize;
    let hi = (h - 1) as isize;
    for dy in -1..=1isize {
        let py = ((y as isize) + dy).clamp(0, hi) as usize;
        for dx in -1..=1isize {
            let px = ((x as isize) + dx).clamp(0, wi) as usize;
            let yc = rgb_to_ycocg(curr[py * w + px]);
            for c in 0..3 {
                m1[c] += yc[c];
                m2[c] += yc[c] * yc[c];
            }
        }
    }
    let inv9 = 1.0 / 9.0;
    let hyc = rgb_to_ycocg(hist);
    let mut clipped = [0.0_f32; 3];
    for c in 0..3 {
        let mean = m1[c] * inv9;
        let var = (m2[c] * inv9 - mean * mean).max(0.0);
        let sigma = var.sqrt() * gamma.max(0.5);
        clipped[c] = hyc[c].clamp(mean - sigma, mean + sigma);
    }
    ycocg_to_rgb(clipped)
}

#[inline]
fn hdr_to_asinh_space(c: [f32; 3], focus: f32) -> [f32; 3] {
    let f = focus.max(0.25);
    let inv_f = 1.0 / f;
    [
        (c[0].max(0.0) * f).asinh() * inv_f,
        (c[1].max(0.0) * f).asinh() * inv_f,
        (c[2].max(0.0) * f).asinh() * inv_f,
    ]
}

#[inline]
fn asinh_space_to_hdr(c: [f32; 3], focus: f32) -> [f32; 3] {
    let f = focus.max(0.25);
    let inv_f = 1.0 / f;
    [
        (c[0].max(0.0) * f).sinh() * inv_f,
        (c[1].max(0.0) * f).sinh() * inv_f,
        (c[2].max(0.0) * f).sinh() * inv_f,
    ]
}

/// 2x Temporal Super-Resolution (`HyperTSR`) in `asinh` perceptual HDR space.
#[allow(clippy::too_many_arguments)]
pub fn resolve_hypertsr_asinh_frame(
    lr_curr: &[[f32; 3]],
    lr_mv: &[[f32; 2]],
    lr_reactive: &[f32],
    hr_history: &[[f32; 3]],
    lr_w: usize,
    lr_h: usize,
    frame_idx: u32,
    focus: f32,
) -> Vec<[f32; 3]> {
    let hr_w = lr_w * 2;
    let hr_h = lr_h * 2;
    let (jx, jy) = halton_jitter_23(frame_idx);
    let mut out = vec![[0.0_f32; 3]; hr_w * hr_h];
    for hy in 0..hr_h {
        let v = (hy as f32 + 0.5) / (hr_h as f32);
        let ly_f = (hy as f32 + 0.5) * 0.5 - 0.5 - jy;
        let ly = (ly_f.round().clamp(0.0, (lr_h - 1) as f32)) as usize;
        for hx in 0..hr_w {
            let u = (hx as f32 + 0.5) / (hr_w as f32);
            let lx_f = (hx as f32 + 0.5) * 0.5 - 0.5 - jx;
            let lx = (lx_f.round().clamp(0.0, (lr_w - 1) as f32)) as usize;
            let li = ly * lr_w + lx;
            let mv = lr_mv.get(li).copied().unwrap_or([0.0, 0.0]);
            let react = lr_reactive.get(li).copied().unwrap_or(0.0).clamp(0.0, 1.0);

            let cur_lin = sample_catmull_rom_rgb(lr_curr, lr_w, lr_h, u - jx / (hr_w as f32), v - jy / (hr_h as f32));
            let h_sample = sample_catmull_rom_rgb(hr_history, hr_w, hr_h, u + mv[0], v + mv[1]);
            let h_clipped = ycocg_variance_clip_3x3(lr_curr, lr_w, lr_h, lx, ly, h_sample, 1.15);

            // Exact jitter sample alignment boosts current sample weight when pixel hits Halton phase
            let dx = ((hx as f32 + 0.5) * 0.5 - 0.5 - (lx as f32 + jx)).abs();
            let dy = ((hy as f32 + 0.5) * 0.5 - 0.5 - (ly as f32 + jy)).abs();
            let align = ((1.0 - (dx + dy) * 0.7).clamp(0.1, 1.0)) * 0.25;
            let alpha = (0.12 + align + react * 0.65).clamp(0.08, 0.92);

            let ca = hdr_to_asinh_space(cur_lin, focus);
            let ha = hdr_to_asinh_space(h_clipped, focus);
            let blended = [
                ha[0] * (1.0 - alpha) + ca[0] * alpha,
                ha[1] * (1.0 - alpha) + ca[1] * alpha,
                ha[2] * (1.0 - alpha) + ca[2] * alpha,
            ];
            out[hy * hr_w + hx] = asinh_space_to_hdr(blended, focus);
        }
    }
    out
}

// ============================================================================
// 3. Unified W1.58A8 Neural Ray-Reconstruction + 2x CUDA PTX Kernel & CPU Ref
// ============================================================================

const HF_W158_RR_PTX_SRC: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n\n",
    "// Shared-memory 10x10 LR halo tiled, 8-neighbor steerable W1.58A8 ray-reconstruction (zero div.s32).\n",
    ".visible .entry hf_w158_neural_rr_2x_kernel(\n",
    "    .param .u64 p_lr_curr,\n",
    "    .param .u64 p_hr_hist,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_lr_w,\n",
    "    .param .u32 p_lr_h,\n",
    "    .param .u32 p_hr_w,\n",
    "    .param .u32 p_hr_h\n",
    ")\n{\n",
    "    .shared .align 4 .u32 sm_lr[100];\n",
    "    .reg .pred %p<12>;\n",
    "    .reg .u32 %r<36>;\n",
    "    .reg .s32 %s<28>;\n",
    "    .reg .f32 %f<10>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    ld.param.u32 %r8, [p_hr_w]; ld.param.u32 %r9, [p_hr_h];\n",
    "    ld.param.u32 %r10, [p_lr_w]; ld.param.u32 %r11, [p_lr_h];\n",
    "    ld.param.u64 %rd0, [p_lr_curr];\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y;\n",
    "    mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    // Cooperative 10x10 LR halo load into shared memory (base_lx = ctaid.x*8 - 1)\n",
    "    mul.lo.u32 %r12, %r0, %r1; shr.u32 %r12, %r12, 1;\n",
    "    mul.lo.u32 %r13, %r4, %r5; shr.u32 %r13, %r13, 1;\n",
    "    mad.lo.u32 %r14, %r6, %r1, %r2;\n", // linear tid 0..255
    "    setp.lt.u32 %p0, %r14, 100;\n",
    "    @!%p0 bra SM_READY;\n",
    "    div.u32 %r15, %r14, 10;\n", // sy 0..9
    "    mul.lo.u32 %r16, %r15, 10; sub.u32 %r16, %r14, %r16;\n", // sx 0..9
    "    sub.s32 %s0, %r10, 1; sub.s32 %s1, %r11, 1;\n",
    "    add.s32 %s2, %r12, %r16; add.s32 %s2, %s2, -1; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s0;\n",
    "    add.s32 %s3, %r13, %r15; add.s32 %s3, %s3, -1; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s1;\n",
    "    mov.b32 %r17, %s2; mov.b32 %r18, %s3;\n",
    "    mul.wide.u32 %rd1, %r18, %r10; cvt.u64.u32 %rd2, %r17; add.u64 %rd1, %rd1, %rd2; shl.b64 %rd1, %rd1, 2;\n",
    "    add.u64 %rd3, %rd0, %rd1; ld.global.nc.u32 %r19, [%rd3];\n",
    "    shl.b32 %r20, %r14, 2; st.shared.u32 [sm_lr + %r20], %r19;\n",
    "SM_READY:\n",
    "    bar.sync 0;\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra DONE;\n",
    "    // Local coordinates inside 10x10 halo tile: (tx>>1)+1, (ty>>1)+1\n",
    "    shr.u32 %r12, %r2, 1; add.u32 %r12, %r12, 1;\n",
    "    shr.u32 %r13, %r6, 1; add.u32 %r13, %r13, 1;\n",
    "    mad.lo.u32 %r14, %r13, 10, %r12; shl.b32 %r14, %r14, 2;\n",
    "    ld.shared.u32 %r15, [sm_lr + %r14];\n", // c
    "    add.u32 %r16, %r14, -4;  ld.shared.u32 %r19, [sm_lr + %r16];\n", // l
    "    add.u32 %r16, %r14, 4;   ld.shared.u32 %r20, [sm_lr + %r16];\n", // r
    "    add.u32 %r16, %r14, -40; ld.shared.u32 %r21, [sm_lr + %r16];\n", // u
    "    add.u32 %r16, %r14, 40;  ld.shared.u32 %r22, [sm_lr + %r16];\n", // d
    "    add.u32 %r16, %r14, -44; ld.shared.u32 %r27, [sm_lr + %r16];\n", // ul
    "    add.u32 %r16, %r14, -36; ld.shared.u32 %r28, [sm_lr + %r16];\n", // ur
    "    add.u32 %r16, %r14, 36;  ld.shared.u32 %r29, [sm_lr + %r16];\n", // dl
    "    add.u32 %r16, %r14, 44;  ld.shared.u32 %r30, [sm_lr + %r16];\n", // dr
    "    mul.wide.u32 %rd6, %r7, %r8; cvt.u64.u32 %rd7, %r3; add.u64 %rd6, %rd6, %rd7; shl.b64 %rd6, %rd6, 2;\n",
    "    ld.param.u64 %rd8, [p_hr_hist]; add.u64 %rd8, %rd8, %rd6; ld.global.nc.u32 %r23, [%rd8];\n",
    "    ld.param.u64 %rd9, [p_out]; add.u64 %rd9, %rd9, %rd6;\n",
    "    mov.u32 %r24, 0;\n",
    "    mov.u32 %r31, 0;\n",
    "CH_LOOP:\n",
    "    mul.lo.u32 %r32, %r31, 8;\n",
    "    shr.u32 %r25, %r15, %r32; and.b32 %s0, %r25, 255;\n",
    "    shr.u32 %r25, %r19, %r32; and.b32 %s1, %r25, 255;\n",
    "    shr.u32 %r25, %r20, %r32; and.b32 %s2, %r25, 255;\n",
    "    shr.u32 %r25, %r21, %r32; and.b32 %s3, %r25, 255;\n",
    "    shr.u32 %r25, %r22, %r32; and.b32 %s4, %r25, 255;\n",
    "    shr.u32 %r25, %r27, %r32; and.b32 %s16, %r25, 255;\n",
    "    shr.u32 %r25, %r28, %r32; and.b32 %s17, %r25, 255;\n",
    "    shr.u32 %r25, %r29, %r32; and.b32 %s18, %r25, 255;\n",
    "    shr.u32 %r25, %r30, %r32; and.b32 %s19, %r25, 255;\n",
    "    shr.u32 %r25, %r23, %r32; and.b32 %s5, %r25, 255;\n",
    // Cardinal ternary W1.58A8 weights (|v - c| <= 48 -> 1 else 0)
    "    sub.s32 %s6, %s1, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 48; selp.s32 %s7, 1, 0, %p2;\n",
    "    sub.s32 %s6, %s2, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 48; selp.s32 %s8, 1, 0, %p2;\n",
    "    sub.s32 %s6, %s3, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 48; selp.s32 %s9, 1, 0, %p2;\n",
    "    sub.s32 %s6, %s4, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 48; selp.s32 %s10, 1, 0, %p2;\n",
    // Diagonal steerable ternary W1.58A8 weights (|v - c| <= 40 -> 1 else 0)
    "    sub.s32 %s6, %s16, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 40; selp.s32 %s20, 1, 0, %p2;\n",
    "    sub.s32 %s6, %s17, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 40; selp.s32 %s21, 1, 0, %p2;\n",
    "    sub.s32 %s6, %s18, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 40; selp.s32 %s22, 1, 0, %p2;\n",
    "    sub.s32 %s6, %s19, %s0; abs.s32 %s6, %s6; setp.le.s32 %p2, %s6, 40; selp.s32 %s23, 1, 0, %p2;\n",
    "    shl.b32 %s11, %s0, 1;\n",
    "    mad.lo.s32 %s11, %s1, %s7, %s11; mad.lo.s32 %s11, %s2, %s8, %s11;\n",
    "    mad.lo.s32 %s11, %s3, %s9, %s11; mad.lo.s32 %s11, %s4, %s10, %s11;\n",
    "    mad.lo.s32 %s11, %s16, %s20, %s11; mad.lo.s32 %s11, %s17, %s21, %s11;\n",
    "    mad.lo.s32 %s11, %s18, %s22, %s11; mad.lo.s32 %s11, %s19, %s23, %s11;\n",
    "    add.s32 %s12, 2, %s7; add.s32 %s12, %s12, %s8; add.s32 %s12, %s12, %s9; add.s32 %s12, %s12, %s10;\n",
    "    add.s32 %s12, %s12, %s20; add.s32 %s12, %s12, %s21; add.s32 %s12, %s12, %s22; add.s32 %s12, %s12, %s23;\n",
    // Float reciprocal divide (eliminates slow div.s32; matches CPU IEEE f32 bit-for-bit)
    "    cvt.rn.f32.s32 %f0, %s11; cvt.rn.f32.s32 %f1, %s12; div.rn.f32 %f0, %f0, %f1;\n",
    "    cvt.rzi.s32.f32 %s13, %f0;\n",
    "    sub.s32 %s6, %s5, %s13; abs.s32 %s6, %s6; setp.le.s32 %p3, %s6, 36;\n",
    "    mul.lo.s32 %s14, %s5, 7; mad.lo.s32 %s14, %s13, 3, %s14;\n",
    "    cvt.rn.f32.s32 %f2, %s14; mul.f32 %f2, %f2, 0f3DCCCCCD; cvt.rzi.s32.f32 %s14, %f2;\n",
    "    selp.s32 %s15, %s14, %s13, %p3;\n",
    "    max.s32 %s15, %s15, 0; min.s32 %s15, %s15, 255;\n",
    "    mov.b32 %r26, %s15; shl.b32 %r26, %r26, %r32; or.b32 %r24, %r24, %r26;\n",
    "    add.u32 %r31, %r31, 1; setp.lt.u32 %p4, %r31, 3; @%p4 bra CH_LOOP;\n",
    "    or.b32 %r24, %r24, 0xFF000000; st.global.u32 [%rd9], %r24;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

#[inline]
#[allow(clippy::too_many_arguments)]
fn rr_channel(
    c: u32,
    l: u32,
    r: u32,
    u: u32,
    d: u32,
    ul: u32,
    ur: u32,
    dl: u32,
    dr: u32,
    h: u32,
    sh: u32,
) -> u32 {
    let ch = |v: u32| ((v >> sh) & 255) as i32;
    let (v0, vl, vr, vu, vd, vh) = (ch(c), ch(l), ch(r), ch(u), ch(d), ch(h));
    let (vul, vur, vdl, vdr) = (ch(ul), ch(ur), ch(dl), ch(dr));
    let wl = i32::from((vl - v0).abs() <= 48);
    let wr = i32::from((vr - v0).abs() <= 48);
    let wu = i32::from((vu - v0).abs() <= 48);
    let wd = i32::from((vd - v0).abs() <= 48);
    let wul = i32::from((vul - v0).abs() <= 40);
    let wur = i32::from((vur - v0).abs() <= 40);
    let wdl = i32::from((vdl - v0).abs() <= 40);
    let wdr = i32::from((vdr - v0).abs() <= 40);
    let num = (v0 << 1)
        + vl * wl
        + vr * wr
        + vu * wu
        + vd * wd
        + vul * wul
        + vur * wur
        + vdl * wdl
        + vdr * wdr;
    let den = 2 + wl + wr + wu + wd + wul + wur + wdl + wdr;
    let denoise = ((num as f32) / (den as f32)) as i32;
    let out = if (vh - denoise).abs() <= 36 {
        (((vh * 7 + denoise * 3) as f32) * 0.1_f32) as i32
    } else {
        denoise
    };
    (out.clamp(0, 255) as u32) << sh
}

pub fn w158_neural_rr_2x_cpu_ref(lr_curr: &[u32], hr_hist: &[u32], lr_w: usize, lr_h: usize) -> Vec<u32> {
    let hr_w = lr_w * 2;
    let hr_h = lr_h * 2;
    let mut out = vec![0u32; hr_w * hr_h];
    for hy in 0..hr_h {
        let ly = (hy >> 1).min(lr_h.saturating_sub(1));
        let ly0 = ly.saturating_sub(1);
        let ly1 = (ly + 1).min(lr_h - 1);
        for hx in 0..hr_w {
            let lx = (hx >> 1).min(lr_w.saturating_sub(1));
            let lx0 = lx.saturating_sub(1);
            let lx1 = (lx + 1).min(lr_w - 1);
            let c = lr_curr[ly * lr_w + lx];
            let l = lr_curr[ly * lr_w + lx0];
            let r = lr_curr[ly * lr_w + lx1];
            let u = lr_curr[ly0 * lr_w + lx];
            let d = lr_curr[ly1 * lr_w + lx];
            let ul = lr_curr[ly0 * lr_w + lx0];
            let ur = lr_curr[ly0 * lr_w + lx1];
            let dl = lr_curr[ly1 * lr_w + lx0];
            let dr = lr_curr[ly1 * lr_w + lx1];
            let h = hr_hist[hy * hr_w + hx];
            out[hy * hr_w + hx] = 0xFF00_0000
                | rr_channel(c, l, r, u, d, ul, ur, dl, dr, h, 0)
                | rr_channel(c, l, r, u, d, ul, ur, dl, dr, h, 8)
                | rr_channel(c, l, r, u, d, ul, ur, dl, dr, h, 16);
        }
    }
    out
}

pub fn w158_neural_rr_2x_cuda(
    rt: &CudaMiniRuntime,
    lr_curr: &[u32],
    hr_hist: &[u32],
    lr_w: usize,
    lr_h: usize,
) -> Result<(Vec<u32>, f32), String> {
    let hr_w = lr_w * 2;
    let hr_h = lr_h * 2;
    let module = rt.load_ptx_module(HF_W158_RR_PTX_SRC.as_bytes())?;
    let func = match rt.get_fn(module, b"hf_w158_neural_rr_2x_kernel\0") {
        Ok(f) => f,
        Err(e) => {
            rt.unload_module(module);
            return Err(e);
        }
    };
    let d_curr = rt.alloc_u64(lr_curr.len().max(1) * 4)?;
    let d_hist = rt.alloc_u64(hr_hist.len().max(1) * 4)?;
    let d_out = rt.alloc_u64((hr_w * hr_h).max(1) * 4)?;
    let res = (|| -> Result<(Vec<u32>, f32), String> {
        rt.htod_slice(d_curr, lr_curr)?;
        rt.htod_slice(d_hist, hr_hist)?;
        let (mut p0, mut p1, mut p2) = (d_curr, d_hist, d_out);
        let (mut plw, mut plh, mut phw, mut phh) = (lr_w as u32, lr_h as u32, hr_w as u32, hr_h as u32);
        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut u64 as *mut c_void,
            &mut p1 as *mut u64 as *mut c_void,
            &mut p2 as *mut u64 as *mut c_void,
            &mut plw as *mut u32 as *mut c_void,
            &mut plh as *mut u32 as *mut c_void,
            &mut phw as *mut u32 as *mut c_void,
            &mut phh as *mut u32 as *mut c_void,
        ];
        let t0 = Instant::now();
        // SAFETY: PTX argument pointers match signature and allocations cover full LR/HR buffers.
        unsafe {
            rt.launch_kernel(func, [(phw + 15) / 16, (phh + 15) / 16, 1], [16, 16, 1], 0, &mut params)?;
        }
        rt.sync()?;
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut out = vec![0u32; hr_w * hr_h];
        rt.dtoh_slice(&mut out, d_out)?;
        Ok((out, gpu_ms))
    })();
    rt.free(d_curr);
    rt.free(d_hist);
    rt.free(d_out);
    rt.unload_module(module);
    res
}

/// Curvature/tangent-directed zero-halo sharpening clamped within the 3x3 depth-consistent neighborhood.
pub fn tangent_directed_sharpen_zero_halo(
    rgb: &[[f32; 3]],
    depth: &[f32],
    w: usize,
    h: usize,
    strength: f32,
) -> Vec<[f32; 3]> {
    let mut out = rgb.to_vec();
    if w < 3 || h < 3 || rgb.len() < w * h || depth.len() < w * h {
        return out;
    }
    let st = strength.clamp(0.0, 1.0);
    let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let zc = depth[idx].max(1e-3);
            let c = rgb[idx];
            let l = rgb[idx - 1];
            let r = rgb[idx + 1];
            let u = rgb[idx - w];
            let d = rgb[idx + w];
            let dz_h = ((depth[idx + 1] - depth[idx - 1]) / zc).abs();
            let dz_v = ((depth[idx + w] - depth[idx - w]) / zc).abs();
            let gx = (lum(r) - lum(l)).abs();
            let gy = (lum(d) - lum(u)).abs();
            // Choose tangent direction (minimal gradient pair), gating across depth edges
            let (na, nb, gate) = if gx <= gy {
                (l, r, dz_h < 0.08)
            } else {
                (u, d, dz_v < 0.08)
            };
            if !gate {
                continue;
            }
            for ch in 0..3 {
                let nmin = c[ch].min(na[ch]).min(nb[ch]);
                let nmax = c[ch].max(na[ch]).max(nb[ch]);
                let high = c[ch] - 0.5 * (na[ch] + nb[ch]);
                out[idx][ch] = (c[ch] + high * st).clamp(nmin, nmax);
            }
        }
    }
    out
}

// ============================================================================
// 4. Phase C: Sparse Radiance Probe GI Cache, Curvature Specular AA & AgX-asinh
// ============================================================================

#[derive(Clone, Debug)]
pub struct SparseRadianceProbeCache {
    keys: Vec<u64>,
    probes: Vec<[f32; 12]>,
    mask: usize,
    pub cell_size: f32,
    pub occupied: usize,
}

impl SparseRadianceProbeCache {
    pub fn new(capacity_pow2: usize, cell_size: f32) -> Self {
        let cap = capacity_pow2.max(64).next_power_of_two();
        Self {
            keys: vec![u64::MAX; cap],
            probes: vec![[0.0_f32; 12]; cap],
            mask: cap - 1,
            cell_size: cell_size.max(0.25),
            occupied: 0,
        }
    }

    #[inline]
    fn key_for(&self, p: [f32; 3]) -> u64 {
        let inv = 1.0 / self.cell_size;
        let qx = ((p[0] * inv).floor() as i32 + 512).max(0) as u32;
        let qy = ((p[1] * inv).floor() as i32 + 512).max(0) as u32;
        let qz = ((p[2] * inv).floor() as i32 + 512).max(0) as u32;
        (((qz as u64) & 0xFFFF) << 44) | morton23_enc(qx, qy, (qz % 3) as u8)
    }

    pub fn update_probe(&mut self, world_p: [f32; 3], dir: [f32; 3], radiance: [f32; 3], blend: f32) {
        let k = self.key_for(world_p);
        let d = norm3(dir);
        let b = blend.clamp(0.02, 0.5);
        let mut idx = (k as usize).wrapping_mul(0x9E37_79B9) & self.mask;
        for _ in 0..8usize {
            if self.keys[idx] == k || self.keys[idx] == u64::MAX {
                if self.keys[idx] == u64::MAX {
                    self.keys[idx] = k;
                    self.occupied += 1;
                }
                let pr = &mut self.probes[idx];
                let tgt = [
                    radiance[0], radiance[1], radiance[2],
                    radiance[0] * d[0], radiance[1] * d[0], radiance[2] * d[0],
                    radiance[0] * d[1], radiance[1] * d[1], radiance[2] * d[1],
                    radiance[0] * d[2], radiance[1] * d[2], radiance[2] * d[2],
                ];
                for c in 0..12 {
                    pr[c] = pr[c] * (1.0 - b) + tgt[c] * b;
                }
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub fn query_irradiance(&self, world_p: [f32; 3], normal: [f32; 3]) -> [f32; 3] {
        let k = self.key_for(world_p);
        let n = norm3(normal);
        let mut idx = (k as usize).wrapping_mul(0x9E37_79B9) & self.mask;
        for _ in 0..8usize {
            if self.keys[idx] == k {
                let p = &self.probes[idx];
                return [
                    (p[0] + p[3] * n[0] + p[6] * n[1] + p[9] * n[2]).max(0.0),
                    (p[1] + p[4] * n[0] + p[7] * n[1] + p[10] * n[2]).max(0.0),
                    (p[2] + p[5] * n[0] + p[8] * n[1] + p[11] * n[2]).max(0.0),
                ];
            }
            if self.keys[idx] == u64::MAX {
                break;
            }
            idx = (idx + 1) & self.mask;
        }
        [0.0; 3]
    }
}

/// Analytic curvature-driven GGX specular anti-aliasing (eliminates high-frequency glint shimmer).
#[inline]
pub fn curvature_toksvig_roughness(base_rough: f32, normal_grad_sq: f32) -> f32 {
    let r = base_rough.clamp(0.02, 1.0);
    (r * r + normal_grad_sq.clamp(0.0, 2.0) * 0.35).min(1.0).sqrt()
}

/// AgX chromaticity-preserving inset matrix paired with Hyper-Focal `asinh` highlight rolloff.
#[inline]
pub fn tonemap_agx_asinh(hdr: [f32; 3], focus: f32) -> [f32; 3] {
    let r = hdr[0].max(0.0);
    let g = hdr[1].max(0.0);
    let b = hdr[2].max(0.0);
    let in_r = 0.842_479_f32 * r + 0.078_433 * g + 0.079_223 * b;
    let in_g = 0.042_328 * r + 0.878_468 * g + 0.079_166 * b;
    let in_b = 0.042_375 * r + 0.078_433 * g + 0.879_143 * b;
    let f = focus.clamp(0.4, 3.5);
    let inv_norm = 1.0 / (4.0 * f).asinh();
    let tr = ((in_r * f).asinh() * inv_norm).clamp(0.0, 1.0);
    let tg = ((in_g * f).asinh() * inv_norm).clamp(0.0, 1.0);
    let tb = ((in_b * f).asinh() * inv_norm).clamp(0.0, 1.0);
    let out_r = 1.196_879 * tr - 0.098_021 * tg - 0.099_030 * tb;
    let out_g = -0.052_897 * tr + 1.151_903 * tg - 0.098_961 * tb;
    let out_b = -0.052_972 * tr - 0.098_043 * tg + 1.151_074 * tb;
    [out_r.clamp(0.0, 1.0), out_g.clamp(0.0, 1.0), out_b.clamp(0.0, 1.0)]
}

// ============================================================================
// 5. Phase A + C Unified Benchmark & Unit Tests
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct HyperTsrGraphicsBenchReport {
    pub hypertsr_psnr_gain_db: f32,
    pub w158_cuda_ran: bool,
    pub w158_cuda_ms: f32,
    pub w158_parity_u8: u8,
    pub probe_cache_occupied: usize,
    pub agx_hue_preserve_ok: bool,
}

pub fn run_hypertsr_graphics_bench() -> HyperTsrGraphicsBenchReport {
    let (lr_w, lr_h) = (64usize, 36usize);
    let (hr_w, hr_h) = (lr_w * 2, lr_h * 2);
    let mut gt = vec![[0.0_f32; 3]; hr_w * hr_h];
    for y in 0..hr_h {
        for x in 0..hr_w {
            let pat = ((((x as f32) * 0.38).sin() * ((y as f32) * 0.34).cos()) * 0.5 + 0.5).powi(2);
            gt[y * hr_w + x] = [pat * 1.4, (1.0 - pat) * 0.9, 0.25 + pat * 0.5];
        }
    }

    let mut hist = vec![[0.0_f32; 3]; hr_w * hr_h];
    let lr_mv = vec![[0.0_f32, 0.0]; lr_w * lr_h];
    let lr_react = vec![0.0_f32; lr_w * lr_h];
    let mut first_lr = vec![[0.0_f32; 3]; lr_w * lr_h];
    for f in 0..6u32 {
        let (jx, jy) = halton_jitter_23(f);
        let mut lr = vec![[0.0_f32; 3]; lr_w * lr_h];
        for ly in 0..lr_h {
            let sy = ((ly as f32) + 0.5 + jy) * 2.0 - 0.5;
            let hy = (sy.round().clamp(0.0, (hr_h - 1) as f32)) as usize;
            for lx in 0..lr_w {
                let sx = ((lx as f32) + 0.5 + jx) * 2.0 - 0.5;
                let hx = (sx.round().clamp(0.0, (hr_w - 1) as f32)) as usize;
                lr[ly * lr_w + lx] = gt[hy * hr_w + hx];
            }
        }
        if f == 0 {
            first_lr.clone_from(&lr);
            for hy in 0..hr_h {
                for hx in 0..hr_w {
                    hist[hy * hr_w + hx] = sample_catmull_rom_rgb(
                        &lr,
                        lr_w,
                        lr_h,
                        (hx as f32 + 0.5) / (hr_w as f32),
                        (hy as f32 + 0.5) / (hr_h as f32),
                    );
                }
            }
        }
        hist = resolve_hypertsr_asinh_frame(&lr, &lr_mv, &lr_react, &hist, lr_w, lr_h, f, 1.5);
    }

    let mut mse_sp = 0.0_f64;
    let mut mse_tsr = 0.0_f64;
    for hy in 2..(hr_h - 2) {
        for hx in 2..(hr_w - 2) {
            let g = gt[hy * hr_w + hx];
            let r = hist[hy * hr_w + hx];
            let sp = first_lr[(hy / 2) * lr_w + (hx / 2)];
            for c in 0..3 {
                mse_sp += ((sp[c] - g[c]) as f64).powi(2);
                mse_tsr += ((r[c] - g[c]) as f64).powi(2);
            }
        }
    }
    let psnr_gain = (10.0 * (mse_sp.max(1e-9) / mse_tsr.max(1e-9)).log10()) as f32;

    // Live CUDA W1.58A8 neural ray-reconstruction bench & CPU parity (960x540 -> 1920x1080)
    let (wl, hl) = (960usize, 540usize);
    let lr_u32: Vec<u32> = (0..(wl * hl))
        .map(|i| {
            let v = ((i * 17) & 127) as u32 + 40;
            0xFF00_0000 | v | (v << 8) | (v << 16)
        })
        .collect();
    let hr_hist_u32 = vec![0xFF55_5555u32; (wl * 2) * (hl * 2)];
    let mut w158_cuda_ran = false;
    let mut w158_cuda_ms = 0.0_f32;
    let mut w158_parity = 0u8;
    if let Ok(rt) = CudaMiniRuntime::new() {
        if let Ok((gpu_out, ms)) = w158_neural_rr_2x_cuda(&rt, &lr_u32, &hr_hist_u32, wl, hl) {
            let cpu_ref = w158_neural_rr_2x_cpu_ref(&lr_u32, &hr_hist_u32, wl, hl);
            for i in (0..gpu_out.len()).step_by(64) {
                for sh in [0, 8, 16] {
                    let gv = ((gpu_out[i] >> sh) & 0xFF) as i32;
                    let cv = ((cpu_ref[i] >> sh) & 0xFF) as i32;
                    w158_parity = w158_parity.max((gv - cv).unsigned_abs() as u8);
                }
            }
            w158_cuda_ran = true;
            w158_cuda_ms = ms;
        }
    }

    let mut probes = SparseRadianceProbeCache::new(256, 1.0);
    for step in 0..8usize {
        probes.update_probe([0.5, 1.2, -0.4], [0.0, 1.0, 0.0], [0.8, 0.6, 0.4], 0.35 + (step as f32) * 0.0);
    }
    let irr = probes.query_irradiance([0.5, 1.2, -0.4], [0.0, 1.0, 0.0]);
    let tm_hi = tonemap_agx_asinh([12.0, 3.0, 1.5], 1.4);
    let agx_ok = irr[0] > 0.3 && tm_hi[0] > tm_hi[1] && tm_hi[1] > tm_hi[2] && tm_hi[0] <= 1.0;

    HyperTsrGraphicsBenchReport {
        hypertsr_psnr_gain_db: psnr_gain,
        w158_cuda_ran,
        w158_cuda_ms,
        w158_parity_u8: w158_parity,
        probe_cache_occupied: probes.occupied,
        agx_hue_preserve_ok: agx_ok,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypertsr_w158_cuda_probes_sharpen_and_agx_verify() {
        let j0 = halton_jitter_23(0);
        assert!((j0.0 - 0.0).abs() < 1e-4 && (j0.1 - (-1.0 / 6.0)).abs() < 1e-3);

        let cr = sample_catmull_rom_rgb(&[[0.2; 3]; 16], 4, 4, 0.5, 0.5);
        assert!((cr[0] - 0.2).abs() < 1e-4);

        let mut img = vec![[0.2_f32; 3]; 25];
        img[12] = [0.8, 0.8, 0.8];
        let mut z = vec![5.0_f32; 25];
        z[13] = 25.0; // depth edge at neighbor should prevent halo
        let sh = tangent_directed_sharpen_zero_halo(&img, &z, 5, 5, 0.5);
        assert!(sh[12][0] <= 0.8001 && sh[12][0] >= 0.2);

        assert!(curvature_toksvig_roughness(0.15, 0.8) > 0.15);

        let rep = run_hypertsr_graphics_bench();
        assert!(rep.hypertsr_psnr_gain_db > 0.5, "expected positive HyperTSR PSNR gain, got {}", rep.hypertsr_psnr_gain_db);
        assert!(rep.agx_hue_preserve_ok);
        if rep.w158_cuda_ran {
            assert_eq!(rep.w158_parity_u8, 0, "W1.58A8 CUDA/CPU parity mismatch={}", rep.w158_parity_u8);
        }
    }
}

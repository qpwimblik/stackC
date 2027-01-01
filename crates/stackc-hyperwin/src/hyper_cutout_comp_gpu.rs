//! HyperCutout GPU Compositor v1.3 — Fused Single-Pass CUDA PTX (CUDA 13.5 safe) with Strict
//! Parity (`<= 3 u8` vs CPU), GPU-Resident Clean-Plate `S^3`/Guided/Temporal/Choke/Blur Kernels,
//! Full Universal D3D11 HLSL SM5.0 Compositor (Intel / AMD / NVIDIA), and Multi-Threaded CPU Ref.
//!
//! Cinema Linear-Light Optical Pipeline:
//! 1. Foreground edge decontamination (transition-band neighbor unmixing)
//! 2. Original-room wall spill suppression (unmixing beige/gray halos from semi-transparent hair)
//! 3. Zero-halo foreground unsharp mask (`edge_sharpen`, attenuated by `a^2`)
//! 4. Skin-safe Oklab-inspired exposure match + left/right 8-sector split ambient harmonization
//! 5. 2.5D SDF-alpha normal estimation + directional rim/key relighting
//! 6. 2-Band multi-scale linear-light wrap (tight 4px hair wrap + wide 16px atmospheric spill)
//! 7. Grounded distance-fading contact shadow / AO anchored toward lower frame
//! 8. Layer 0 (micro-parallax) + Layer 1 (relit subject) + optional Layer 2 (occluder)
//! 9. Exact IEC 61966-2-1 linear->sRGB + vignette + luminance-weighted deterministic film grain
//! 10. 2x2 box-averaged BT.709 chroma write + 10-bit triangular dithering for `P010LE`.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `cycles = 0`.

use std::ffi::c_void;
use std::time::Instant;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

use crate::hyper_cutout_core::{
    linear_to_srgb, luma_linear, BgLightProbe8, CutoutOpticalSettings, CutoutQpStats,
};

/// Packed uniform parameters passed identically to CPU ref, CUDA PTX, and D3D11 HLSL SM5.0.
#[derive(Clone, Copy, Debug)]
pub struct CutoutCompUniforms {
    pub light_wrap: f32,
    pub wrap_wide: f32,
    pub harmonize: f32,
    pub exposure_match: f32,
    pub rim_relight: f32,
    pub contact_shadow: f32,
    pub film_grain: f32,
    pub vignette: f32,
    pub edge_sharpen: f32,
    pub decontam: f32,
    pub wall_spill_suppress: f32,
    pub fg_luma_mean: f32,
    pub bg_luma_target: f32,
    pub orig_wall_rgb: [f32; 3],
    pub sector_left_lin: [f32; 3],
    pub sector_right_lin: [f32; 3],
    pub parallax_dx: f32,
    pub parallax_dy: f32,
    pub bg_ambient_lin: [f32; 3],
    pub bg_black_lin: [f32; 3],
    pub key_dir: [f32; 2],
    pub face_rect: [f32; 4],
    pub subject_offset_x: f32,
    pub subject_offset_y: f32,
    pub subject_scale: f32,
    pub frame_idx: u32,
    pub has_l2: bool,
    pub is_p010: bool,
}

#[inline]
fn avg3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
}

impl CutoutCompUniforms {
    pub fn from_settings(
        opt: &CutoutOpticalSettings,
        probe: &BgLightProbe8,
        face_rect: [f32; 4],
        head_offset: [f32; 2],
        frame_idx: u32,
        has_l2: bool,
        is_p010: bool,
    ) -> Self {
        let o = opt.clamped();
        let px_shift = if has_l2 { o.parallax_strength * 14.0 } else { 0.0 };
        let bg_luma_target = luma_linear(probe.ambient_lin).clamp(0.06, 0.72);
        let sector_right_lin = avg3(probe.sectors_lin[1], probe.sectors_lin[2], probe.sectors_lin[3]);
        let sector_left_lin = avg3(probe.sectors_lin[5], probe.sectors_lin[6], probe.sectors_lin[7]);
        Self {
            light_wrap: o.light_wrap,
            wrap_wide: o.wrap_wide_strength,
            harmonize: o.harmonize_strength,
            exposure_match: o.exposure_match,
            rim_relight: o.rim_relight,
            contact_shadow: o.contact_shadow,
            film_grain: o.film_grain,
            vignette: o.vignette,
            edge_sharpen: o.edge_sharpen,
            decontam: o.decontam_strength,
            wall_spill_suppress: o.wall_spill_suppress,
            fg_luma_mean: bg_luma_target, // neutral until `with_subject_stats` is supplied
            bg_luma_target,
            orig_wall_rgb: [0.62, 0.60, 0.58],
            sector_left_lin,
            sector_right_lin,
            parallax_dx: -head_offset[0] * px_shift,
            parallax_dy: -head_offset[1] * px_shift * 0.5,
            bg_ambient_lin: probe.ambient_lin,
            bg_black_lin: probe.black_floor_lin,
            key_dir: o.key_dir_override.unwrap_or(probe.key_dir),
            face_rect,
            subject_offset_x: o.subject_offset_x,
            subject_offset_y: o.subject_offset_y,
            subject_scale: o.subject_scale,
            frame_idx,
            has_l2,
            is_p010,
        }
    }

    /// Attaches live subject linear luminance & detected original room wall color for
    /// skin-safe exposure matching and wall-spill unmixing.
    pub fn with_subject_stats(mut self, fg_luma_mean: f32, orig_wall_rgb: [f32; 3]) -> Self {
        self.fg_luma_mean = fg_luma_mean.clamp(0.04, 0.85);
        self.orig_wall_rgb = [
            orig_wall_rgb[0].clamp(0.0, 1.0),
            orig_wall_rgb[1].clamp(0.0, 1.0),
            orig_wall_rgb[2].clamp(0.0, 1.0),
        ];
        self
    }
}

// ============================================================================
// Exact Multi-Threaded CPU Reference (1:1 parity target for CUDA PTX & HLSL)
// ============================================================================

#[inline]
fn srgb_fast_to_lin(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.040_45 {
        x * (1.0 / 12.92)
    } else {
        ((x + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

#[inline]
fn sample_rgba_clamped(buf: &[u8], w: usize, h: usize, x: i32, y: i32) -> [f32; 4] {
    let cx = x.clamp(0, (w as i32) - 1) as usize;
    let cy = y.clamp(0, (h as i32) - 1) as usize;
    let p = (cy * w + cx) * 4;
    const INV: f32 = 1.0 / 255.0;
    [
        buf[p] as f32 * INV,
        buf[p + 1] as f32 * INV,
        buf[p + 2] as f32 * INV,
        buf[p + 3] as f32 * INV,
    ]
}

#[inline]
fn sample_alpha_clamped(buf: &[f32], w: usize, h: usize, x: i32, y: i32) -> f32 {
    let cx = x.clamp(0, (w as i32) - 1) as usize;
    let cy = y.clamp(0, (h as i32) - 1) as usize;
    buf[cy * w + cx].clamp(0.0, 1.0)
}

#[inline]
fn hash_noise(x: u32, y: u32, f: u32) -> f32 {
    let mut n = x.wrapping_mul(374_761_393)
        ^ y.wrapping_mul(668_265_263)
        ^ f.wrapping_mul(1_274_126_177);
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    let u = (n ^ (n >> 16)) & 0xFFFF;
    (u as f32) / 32767.5 - 1.0
}

#[inline]
fn rgb_srgb_to_bt709_yuv_f32(r_srgb: f32, g_srgb: f32, b_srgb: f32) -> (f32, f32, f32) {
    let y = 16.0 + 219.0 * (0.2126 * r_srgb + 0.7152 * g_srgb + 0.0722 * b_srgb);
    let u = 128.0 + 224.0 * (-0.1146 * r_srgb - 0.3854 * g_srgb + 0.5000 * b_srgb);
    let v = 128.0 + 224.0 * (0.5000 * r_srgb - 0.4542 * g_srgb - 0.0458 * b_srgb);
    (y.clamp(16.0, 235.0), u.clamp(16.0, 240.0), v.clamp(16.0, 240.0))
}

#[inline]
fn luma_srgb(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[allow(clippy::too_many_arguments)]
fn eval_cutout_pixel(
    fg_rgba: &[u8],
    alpha_f32: &[f32],
    bg_l0_rgba: &[u8],
    bg_wrap_rgba: &[u8],
    bg_wrap_wide_rgba: &[u8],
    bg_l2_rgba: &[u8],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    u: &CutoutCompUniforms,
) -> [f32; 3] {
    let xi = x as i32;
    let yi = y as i32;
    const INV: f32 = 1.0 / 255.0;

    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let inv_s = 1.0 / u.subject_scale.clamp(0.45, 1.80);
    let sx_f = ((x as f32 - wf * 0.5) * inv_s) - u.subject_offset_x * wf + wf * 0.5;
    let sy_f = ((y as f32 - hf * 0.5) * inv_s) - u.subject_offset_y * hf + hf * 0.5;
    let is_xform = (u.subject_scale - 1.0).abs() > 0.001
        || u.subject_offset_x.abs() > 0.0005
        || u.subject_offset_y.abs() > 0.0005;
    let (sxi, syi, in_sub, a, mut fg_r, mut fg_g, mut fg_b) = if !is_xform {
        let ix = sx_f.round() as i32;
        let iy = sy_f.round() as i32;
        let inside = ix >= 0 && ix < w as i32 && iy >= 0 && iy < h as i32;
        if inside {
            let s_idx = (iy as usize) * w + (ix as usize);
            let sp = s_idx * 4;
            (
                ix, iy, true,
                alpha_f32[s_idx].clamp(0.0, 1.0),
                fg_rgba[sp] as f32 * INV,
                fg_rgba[sp + 1] as f32 * INV,
                fg_rgba[sp + 2] as f32 * INV,
            )
        } else {
            (ix, iy, false, 0.0, 0.0, 0.0, 0.0)
        }
    } else {
        let ix = sx_f.round() as i32;
        let iy = sy_f.round() as i32;
        let inside = sx_f >= 0.0 && sx_f <= (w as f32 - 1.0) && sy_f >= 0.0 && sy_f <= (h as f32 - 1.0);
        if inside {
            let x0 = sx_f.floor() as i32;
            let y0 = sy_f.floor() as i32;
            let x1 = (x0 + 1).min(w as i32 - 1);
            let y1 = (y0 + 1).min(h as i32 - 1);
            let tx = (sx_f - x0 as f32).clamp(0.0, 1.0);
            let ty = (sy_f - y0 as f32).clamp(0.0, 1.0);
            let a00 = sample_alpha_clamped(alpha_f32, w, h, x0, y0);
            let a10 = sample_alpha_clamped(alpha_f32, w, h, x1, y0);
            let a01 = sample_alpha_clamped(alpha_f32, w, h, x0, y1);
            let a11 = sample_alpha_clamped(alpha_f32, w, h, x1, y1);
            let ba = (a00 * (1.0 - tx) + a10 * tx) * (1.0 - ty) + (a01 * (1.0 - tx) + a11 * tx) * ty;
            let c00 = sample_rgba_clamped(fg_rgba, w, h, x0, y0);
            let c10 = sample_rgba_clamped(fg_rgba, w, h, x1, y0);
            let c01 = sample_rgba_clamped(fg_rgba, w, h, x0, y1);
            let c11 = sample_rgba_clamped(fg_rgba, w, h, x1, y1);
            let br = (c00[0] * (1.0 - tx) + c10[0] * tx) * (1.0 - ty) + (c01[0] * (1.0 - tx) + c11[0] * tx) * ty;
            let bg = (c00[1] * (1.0 - tx) + c10[1] * tx) * (1.0 - ty) + (c01[1] * (1.0 - tx) + c11[1] * tx) * ty;
            let bb = (c00[2] * (1.0 - tx) + c10[2] * tx) * (1.0 - ty) + (c01[2] * (1.0 - tx) + c11[2] * tx) * ty;
            (ix, iy, true, ba.clamp(0.0, 1.0), br, bg, bb)
        } else {
            (ix, iy, false, 0.0, 0.0, 0.0, 0.0)
        }
    };

    // 1. Local foreground decontamination inside semi-transparent transition band.
    let rad_scale = ((w.min(h) as f32) / 1080.0).clamp(0.4, 2.5);
    let dc_r = (3.0 * rad_scale).round().max(1.0) as i32;
    if in_sub && a > 0.02 && a < 0.98 && u.decontam > 0.01 {
        let mut sr = 0.0f32;
        let mut sg = 0.0f32;
        let mut sb = 0.0f32;
        let mut sw = 0.0f32;
        for &(ox, oy) in &[(-dc_r, 0), (dc_r, 0), (0, -dc_r), (0, dc_r)] {
            let nb_a = sample_alpha_clamped(alpha_f32, w, h, sxi + ox, syi + oy);
            if nb_a > a + 0.08 || nb_a > 0.85 {
                let nc = sample_rgba_clamped(fg_rgba, w, h, sxi + ox, syi + oy);
                sr += nc[0] * nb_a;
                sg += nc[1] * nb_a;
                sb += nc[2] * nb_a;
                sw += nb_a;
            }
        }
        if sw > 0.05 {
            let k = u.decontam * (1.0 - a) * 0.85;
            fg_r = fg_r * (1.0 - k) + (sr / sw) * k;
            fg_g = fg_g * (1.0 - k) + (sg / sw) * k;
            fg_b = fg_b * (1.0 - k) + (sb / sw) * k;
        }
    }

    // 2. Original-room wall spill suppression along semi-transparent edges.
    if in_sub && a > 0.02 && a < 0.96 && u.wall_spill_suppress > 0.01 {
        let inv_a = 1.0 / a.max(0.28);
        let one_m_a = 1.0 - a;
        let ur = ((fg_r - one_m_a * u.orig_wall_rgb[0] * 0.72) * inv_a).clamp(0.0, 1.0);
        let ug = ((fg_g - one_m_a * u.orig_wall_rgb[1] * 0.72) * inv_a).clamp(0.0, 1.0);
        let ub = ((fg_b - one_m_a * u.orig_wall_rgb[2] * 0.72) * inv_a).clamp(0.0, 1.0);
        let wk = u.wall_spill_suppress * one_m_a * 0.70;
        fg_r = fg_r * (1.0 - wk) + ur * wk;
        fg_g = fg_g * (1.0 - wk) + ug * wk;
        fg_b = fg_b * (1.0 - wk) + ub * wk;
    }

    // 3. Zero-halo foreground edge sharpening (attenuated by a^2).
    if in_sub && a > 0.05 && u.edge_sharpen > 0.01 {
        let lc = 0.2126 * fg_r + 0.7152 * fg_g + 0.0722 * fg_b;
        let l_l = luma_srgb(sample_rgba_clamped(fg_rgba, w, h, sxi - 1, syi));
        let l_r = luma_srgb(sample_rgba_clamped(fg_rgba, w, h, sxi + 1, syi));
        let l_u = luma_srgb(sample_rgba_clamped(fg_rgba, w, h, sxi, syi - 1));
        let l_d = luma_srgb(sample_rgba_clamped(fg_rgba, w, h, sxi, syi + 1));
        let lap = lc - 0.25 * (l_l + l_r + l_u + l_d);
        let boost = (lap * u.edge_sharpen * 0.42 * a * a).clamp(-0.18, 0.18);
        fg_r = (fg_r + boost).clamp(0.0, 1.0);
        fg_g = (fg_g + boost).clamp(0.0, 1.0);
        fg_b = (fg_b + boost).clamp(0.0, 1.0);
    }

    // 4. Layer 0 background + tight & wide wrap plates (with micro-parallax).
    let bx = (xi + u.parallax_dx.round() as i32).clamp(0, (w as i32) - 1);
    let by = (yi + u.parallax_dy.round() as i32).clamp(0, (h as i32) - 1);
    let bg_s = sample_rgba_clamped(bg_l0_rgba, w, h, bx, by);
    let wrap_s = sample_rgba_clamped(bg_wrap_rgba, w, h, bx, by);
    let wide_src = if bg_wrap_wide_rgba.len() >= w * h * 4 { bg_wrap_wide_rgba } else { bg_wrap_rgba };
    let wide_s = sample_rgba_clamped(wide_src, w, h, bx, by);

    let mut l0 = [srgb_fast_to_lin(bg_s[0]), srgb_fast_to_lin(bg_s[1]), srgb_fast_to_lin(bg_s[2])];
    let wrap_lin = [srgb_fast_to_lin(wrap_s[0]), srgb_fast_to_lin(wrap_s[1]), srgb_fast_to_lin(wrap_s[2])];
    let wide_lin = [srgb_fast_to_lin(wide_s[0]), srgb_fast_to_lin(wide_s[1]), srgb_fast_to_lin(wide_s[2])];
    let mut fg_lin = [srgb_fast_to_lin(fg_r), srgb_fast_to_lin(fg_g), srgb_fast_to_lin(fg_b)];

    let nx = x as f32 / wf;
    let ny = y as f32 / hf;
    let snx = sx_f / wf;
    let sny = sy_f / hf;

    // 5. Soft 3-tap grounded distance-fading contact shadow / AO opposite key light.
    if u.contact_shadow > 0.01 && a < 0.99 {
        let tap_a = |dist: f32| -> f32 {
            let sd = dist * rad_scale;
            let sx = sxi - (u.key_dir[0] * sd * inv_s).round() as i32;
            let sy = syi - (u.key_dir[1] * sd * inv_s).round() as i32;
            if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                sample_alpha_clamped(alpha_f32, w, h, sx, sy)
            } else {
                0.0
            }
        };
        let sh_a = 0.45 * tap_a(6.0) + 0.35 * tap_a(14.0) + 0.20 * tap_a(24.0);
        let ground_wt = 0.35 + 0.65 * ny;
        let sh_k = (sh_a * u.contact_shadow * 0.55 * ground_wt).clamp(0.0, 0.72);
        l0[0] *= 1.0 - sh_k;
        l0[1] *= 1.0 - sh_k;
        l0[2] *= 1.0 - sh_k;
    }

    // 6. Skin-safe exposure match + directional left/right 8-sector split ambient harmonization.
    if a > 0.01 && (u.harmonize > 0.01 || u.exposure_match > 0.01) {
        let in_face = snx >= u.face_rect[0] && snx <= u.face_rect[2] && sny >= u.face_rect[1] && sny <= u.face_rect[3];
        let is_warm_skin = fg_r > fg_g && fg_g > fg_b * 0.85 && (fg_r - fg_b) > 0.08;
        let skin_damp = if in_face && is_warm_skin { 0.35 } else if in_face || is_warm_skin { 0.58 } else { 1.0 };

        if u.exposure_match > 0.01 {
            let ratio = (u.bg_luma_target / u.fg_luma_mean.max(0.05)).clamp(0.62, 1.55);
            let ek = (u.exposure_match * skin_damp * 0.55).clamp(0.0, 0.55);
            let gain = 1.0 + (ratio - 1.0) * ek;
            fg_lin[0] = (fg_lin[0] * gain).clamp(0.0, 1.0);
            fg_lin[1] = (fg_lin[1] * gain).clamp(0.0, 1.0);
            fg_lin[2] = (fg_lin[2] * gain).clamp(0.0, 1.0);
        }

        if u.harmonize > 0.01 {
            let hk = u.harmonize * skin_damp;
            let side_t = nx.clamp(0.0, 1.0);
            let dir_amb = [
                u.bg_ambient_lin[0] * 0.55 + (u.sector_left_lin[0] * (1.0 - side_t) + u.sector_right_lin[0] * side_t) * 0.45,
                u.bg_ambient_lin[1] * 0.55 + (u.sector_left_lin[1] * (1.0 - side_t) + u.sector_right_lin[1] * side_t) * 0.45,
                u.bg_ambient_lin[2] * 0.55 + (u.sector_left_lin[2] * (1.0 - side_t) + u.sector_right_lin[2] * side_t) * 0.45,
            ];
            let amb_l = luma_linear(dir_amb).max(0.06);
            let tint_r = (dir_amb[0] / amb_l).clamp(0.65, 1.45);
            let tint_g = (dir_amb[1] / amb_l).clamp(0.65, 1.45);
            let tint_b = (dir_amb[2] / amb_l).clamp(0.65, 1.45);

            let lift_r = u.bg_black_lin[0] * 0.65 * hk;
            let lift_g = u.bg_black_lin[1] * 0.65 * hk;
            let lift_b = u.bg_black_lin[2] * 0.65 * hk;

            fg_lin[0] = (fg_lin[0] * (1.0 - 0.38 * hk + 0.38 * hk * tint_r) + lift_r).clamp(0.0, 1.0);
            fg_lin[1] = (fg_lin[1] * (1.0 - 0.38 * hk + 0.38 * hk * tint_g) + lift_g).clamp(0.0, 1.0);
            fg_lin[2] = (fg_lin[2] * (1.0 - 0.38 * hk + 0.38 * hk * tint_b) + lift_b).clamp(0.0, 1.0);
        }
    }

    // 7. 2.5D SDF-alpha normal estimation + directional rim relighting.
    if in_sub && a > 0.02 && u.rim_relight > 0.01 {
        let rm_r = (2.0 * rad_scale).round().max(1.0) as i32;
        let al = sample_alpha_clamped(alpha_f32, w, h, sxi - rm_r, syi);
        let ar = sample_alpha_clamped(alpha_f32, w, h, sxi + rm_r, syi);
        let au = sample_alpha_clamped(alpha_f32, w, h, sxi, syi - rm_r);
        let ad = sample_alpha_clamped(alpha_f32, w, h, sxi, syi + rm_r);
        let gx = ar - al;
        let gy = ad - au;
        let gmag = (gx * gx + gy * gy).sqrt();
        if gmag > 0.015 {
            let nx_n = -gx / gmag;
            let ny_n = -gy / gmag;
            let ndl = (nx_n * u.key_dir[0] + ny_n * u.key_dir[1]).max(0.0);
            let rim = (ndl * gmag * u.rim_relight * 0.85).clamp(0.0, 0.75);
            fg_lin[0] = (fg_lin[0] + wrap_lin[0] * rim).clamp(0.0, 1.0);
            fg_lin[1] = (fg_lin[1] + wrap_lin[1] * rim).clamp(0.0, 1.0);
            fg_lin[2] = (fg_lin[2] + wrap_lin[2] * rim).clamp(0.0, 1.0);
        }
    }

    // 8. 2-Band multi-scale linear-light wrap (tight hair wrap + wide atmospheric spill).
    if a > 0.01 && a < 0.99 && (u.light_wrap > 0.01 || u.wrap_wide > 0.01) {
        let bg_l = luma_linear(wrap_lin);
        let edge_w = (4.0 * a * (1.0 - a)).clamp(0.0, 1.0);
        let wk = (edge_w * bg_l * u.light_wrap * 0.72).clamp(0.0, 0.55);
        fg_lin[0] = (fg_lin[0] * (1.0 - wk) + wrap_lin[0] * wk).clamp(0.0, 1.0);
        fg_lin[1] = (fg_lin[1] * (1.0 - wk) + wrap_lin[1] * wk).clamp(0.0, 1.0);
        fg_lin[2] = (fg_lin[2] * (1.0 - wk) + wrap_lin[2] * wk).clamp(0.0, 1.0);

        let wide_l = luma_linear(wide_lin);
        let wide_band = ((1.0 - a * a) * a * 2.2).clamp(0.0, 1.0);
        let wwk = (wide_band * wide_l * u.wrap_wide * 0.52).clamp(0.0, 0.42);
        fg_lin[0] = (fg_lin[0] * (1.0 - wwk) + wide_lin[0] * wwk).clamp(0.0, 1.0);
        fg_lin[1] = (fg_lin[1] * (1.0 - wwk) + wide_lin[1] * wwk).clamp(0.0, 1.0);
        fg_lin[2] = (fg_lin[2] * (1.0 - wwk) + wide_lin[2] * wwk).clamp(0.0, 1.0);
    }

    // 9. Linear composite: Layer 0 -> Layer 1 -> optional Layer 2.
    let inv_a = 1.0 - a;
    let mut comp = [
        l0[0] * inv_a + fg_lin[0] * a,
        l0[1] * inv_a + fg_lin[1] * a,
        l0[2] * inv_a + fg_lin[2] * a,
    ];
    let idx = y * w + x;
    let p = idx * 4;
    if u.has_l2 && bg_l2_rgba.len() >= (idx + 1) * 4 {
        let a2 = bg_l2_rgba[p + 3] as f32 * INV;
        if a2 > 0.005 {
            let l2 = [
                srgb_fast_to_lin(bg_l2_rgba[p] as f32 * INV),
                srgb_fast_to_lin(bg_l2_rgba[p + 1] as f32 * INV),
                srgb_fast_to_lin(bg_l2_rgba[p + 2] as f32 * INV),
            ];
            let inv_a2 = 1.0 - a2;
            comp[0] = comp[0] * inv_a2 + l2[0] * a2;
            comp[1] = comp[1] * inv_a2 + l2[1] * a2;
            comp[2] = comp[2] * inv_a2 + l2[2] * a2;
        }
    }

    // 10. Exact IEC 61966-2-1 linear->sRGB + subtle vignette + luminance-weighted grain.
    let mut sr = linear_to_srgb(comp[0]);
    let mut sg = linear_to_srgb(comp[1]);
    let mut sb = linear_to_srgb(comp[2]);

    if u.vignette > 0.01 {
        let dx = nx - 0.5;
        let dy = ny - 0.5;
        let vf = (1.0 - (dx * dx + dy * dy) * 1.35 * u.vignette).clamp(0.55, 1.0);
        sr *= vf;
        sg *= vf;
        sb *= vf;
    }

    if u.film_grain > 0.005 {
        let lum = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
        let t = lum * 2.0 - 1.0;
        let mid_wt = (1.0 - t * t).max(0.0);
        let g = hash_noise(x as u32, y as u32, u.frame_idx) * u.film_grain * 0.032 * (0.35 + 0.65 * mid_wt);
        sr = (sr + g).clamp(0.0, 1.0);
        sg = (sg + g).clamp(0.0, 1.0);
        sb = (sb + g).clamp(0.0, 1.0);
    }

    [sr, sg, sb]
}

/// Multi-threaded CPU reference compositor with optional wide wrap plate (`bg_wrap_wide_rgba`).
#[allow(clippy::too_many_arguments)]
pub fn cutout_composite_frame_cpu_ref_wide(
    fg_rgba: &[u8],
    alpha_f32: &[f32],
    bg_l0_rgba: &[u8],
    bg_wrap_rgba: &[u8],
    bg_wrap_wide_rgba: &[u8],
    bg_l2_rgba: &[u8],
    w: usize,
    h: usize,
    u: &CutoutCompUniforms,
    out_bgra: Option<&mut [u8]>,
    out_yuv_bytes: Option<&mut [u8]>,
) {
    if w < 2
        || h < 2
        || fg_rgba.len() < w * h * 4
        || alpha_f32.len() < w * h
        || bg_l0_rgba.len() < w * h * 4
        || bg_wrap_rgba.len() < w * h * 4
    {
        return;
    }
    let y_px = w * h;
    let mut rgb_srgb = vec![[0.0f32; 3]; y_px];
    if h >= 128 {
        let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
        std::thread::scope(|s| {
            for (ti, chunk) in rgb_srgb.chunks_mut(rows_per * w).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || {
                    let rows = chunk.len() / w;
                    for ry in 0..rows {
                        let y = y0 + ry;
                        let out_row = &mut chunk[ry * w..(ry + 1) * w];
                        for (x, slot) in out_row.iter_mut().enumerate() {
                            *slot = eval_cutout_pixel(
                                fg_rgba, alpha_f32, bg_l0_rgba, bg_wrap_rgba,
                                bg_wrap_wide_rgba, bg_l2_rgba, w, h, x, y, u,
                            );
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            for x in 0..w {
                rgb_srgb[y * w + x] = eval_cutout_pixel(
                    fg_rgba, alpha_f32, bg_l0_rgba, bg_wrap_rgba,
                    bg_wrap_wide_rgba, bg_l2_rgba, w, h, x, y, u,
                );
            }
        }
    }

    if let Some(bgra) = out_bgra {
        if bgra.len() >= y_px * 4 {
            for (i, c) in rgb_srgb.iter().enumerate() {
                let p = i * 4;
                bgra[p] = (c[2] * 255.0).round().clamp(0.0, 255.0) as u8;
                bgra[p + 1] = (c[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                bgra[p + 2] = (c[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                bgra[p + 3] = 255;
            }
        }
    }

    if let Some(yuv) = out_yuv_bytes {
        if u.is_p010 {
            let need = y_px * 3;
            if yuv.len() < need {
                return;
            }
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let c = rgb_srgb[i];
                    let (yf, _, _) = rgb_srgb_to_bt709_yuv_f32(c[0], c[1], c[2]);
                    let dither = hash_noise(x as u32, y as u32, u.frame_idx.wrapping_add(17)) * 0.5;
                    let y10 = (yf * 4.0 + dither).round().clamp(64.0, 940.0) as u16;
                    let [lo, hi] = (y10 << 6).to_le_bytes();
                    yuv[i * 2] = lo;
                    yuv[i * 2 + 1] = hi;
                }
            }
            let uv_off = y_px * 2;
            for uy in 0..(h / 2) {
                for ux in 0..(w / 2) {
                    let y0 = uy * 2;
                    let x0 = ux * 2;
                    let c00 = rgb_srgb[y0 * w + x0];
                    let c10 = rgb_srgb[y0 * w + x0 + 1];
                    let c01 = rgb_srgb[(y0 + 1) * w + x0];
                    let c11 = rgb_srgb[(y0 + 1) * w + x0 + 1];
                    let ar = 0.25 * (c00[0] + c10[0] + c01[0] + c11[0]);
                    let ag = 0.25 * (c00[1] + c10[1] + c01[1] + c11[1]);
                    let ab = 0.25 * (c00[2] + c10[2] + c01[2] + c11[2]);
                    let (_, uf, vf) = rgb_srgb_to_bt709_yuv_f32(ar, ag, ab);
                    let u10 = (uf * 4.0).round().clamp(64.0, 960.0) as u16;
                    let v10 = (vf * 4.0).round().clamp(64.0, 960.0) as u16;
                    let dst = uv_off + (uy * w + ux * 2) * 2;
                    let [ulo, uhi] = (u10 << 6).to_le_bytes();
                    let [vlo, vhi] = (v10 << 6).to_le_bytes();
                    yuv[dst] = ulo; yuv[dst + 1] = uhi; yuv[dst + 2] = vlo; yuv[dst + 3] = vhi;
                }
            }
        } else {
            let need = y_px + w * (h / 2);
            if yuv.len() < need {
                return;
            }
            for i in 0..y_px {
                let c = rgb_srgb[i];
                let (yf, _, _) = rgb_srgb_to_bt709_yuv_f32(c[0], c[1], c[2]);
                yuv[i] = yf.round().clamp(16.0, 235.0) as u8;
            }
            let uv_off = y_px;
            for uy in 0..(h / 2) {
                for ux in 0..(w / 2) {
                    let y0 = uy * 2;
                    let x0 = ux * 2;
                    let c00 = rgb_srgb[y0 * w + x0];
                    let c10 = rgb_srgb[y0 * w + x0 + 1];
                    let c01 = rgb_srgb[(y0 + 1) * w + x0];
                    let c11 = rgb_srgb[(y0 + 1) * w + x0 + 1];
                    let ar = 0.25 * (c00[0] + c10[0] + c01[0] + c11[0]);
                    let ag = 0.25 * (c00[1] + c10[1] + c01[1] + c11[1]);
                    let ab = 0.25 * (c00[2] + c10[2] + c01[2] + c11[2]);
                    let (_, uf, vf) = rgb_srgb_to_bt709_yuv_f32(ar, ag, ab);
                    let dst = uv_off + uy * w + ux * 2;
                    yuv[dst] = uf.round().clamp(16.0, 240.0) as u8;
                    yuv[dst + 1] = vf.round().clamp(16.0, 240.0) as u8;
                }
            }
        }
    }
}

/// Backwards-compatible CPU reference compositor delegating to `cutout_composite_frame_cpu_ref_wide`.
#[allow(clippy::too_many_arguments)]
pub fn cutout_composite_frame_cpu_ref(
    fg_rgba: &[u8],
    alpha_f32: &[f32],
    bg_l0_rgba: &[u8],
    bg_wrap_rgba: &[u8],
    bg_l2_rgba: &[u8],
    w: usize,
    h: usize,
    u: &CutoutCompUniforms,
    out_bgra: Option<&mut [u8]>,
    out_yuv_bytes: Option<&mut [u8]>,
) {
    cutout_composite_frame_cpu_ref_wide(
        fg_rgba, alpha_f32, bg_l0_rgba, bg_wrap_rgba, bg_wrap_rgba,
        bg_l2_rgba, w, h, u, out_bgra, out_yuv_bytes,
    );
}

/// Multi-threaded exact fixed-point integer BT.709 limited-range BGRA8 -> NV12 conversion
/// (used for D3D11 SM5.0, Windows Media Foundation, and FFmpeg paths).
pub fn bgra_to_nv12_bt709(bgra: &[u8], w: usize, h: usize, out_nv12: &mut [u8]) {
    let y_px = w * h;
    let half_h = h / 2;
    if w < 2 || h < 2 || bgra.len() < y_px * 4 || out_nv12.len() < y_px + w * half_h {
        return;
    }
    let (y_plane, uv_plane) = out_nv12.split_at_mut(y_px);
    let run_pairs = |y_dst: &mut [u8], uv_dst: &mut [u8], pair_y0: usize| {
        let pairs = uv_dst.len() / w;
        for py in 0..pairs {
            let y0 = (pair_y0 + py) * 2;
            let row0_p = y0 * w * 4;
            let row1_p = (y0 + 1) * w * 4;
            let dy0 = py * 2 * w;
            let dy1 = dy0 + w;
            let duv = py * w;
            for ux in 0..(w / 2) {
                let x0 = ux * 2;
                let p00 = row0_p + x0 * 4;
                let p10 = p00 + 4;
                let p01 = row1_p + x0 * 4;
                let p11 = p01 + 4;

                let (b00, g00, r00) = (bgra[p00] as i32, bgra[p00 + 1] as i32, bgra[p00 + 2] as i32);
                let (b10, g10, r10) = (bgra[p10] as i32, bgra[p10 + 1] as i32, bgra[p10 + 2] as i32);
                let (b01, g01, r01) = (bgra[p01] as i32, bgra[p01 + 1] as i32, bgra[p01 + 2] as i32);
                let (b11, g11, r11) = (bgra[p11] as i32, bgra[p11 + 1] as i32, bgra[p11 + 2] as i32);

                y_dst[dy0 + x0]     = (((47 * r00 + 157 * g00 + 16 * b00 + 128) >> 8) + 16).clamp(16, 235) as u8;
                y_dst[dy0 + x0 + 1] = (((47 * r10 + 157 * g10 + 16 * b10 + 128) >> 8) + 16).clamp(16, 235) as u8;
                y_dst[dy1 + x0]     = (((47 * r01 + 157 * g01 + 16 * b01 + 128) >> 8) + 16).clamp(16, 235) as u8;
                y_dst[dy1 + x0 + 1] = (((47 * r11 + 157 * g11 + 16 * b11 + 128) >> 8) + 16).clamp(16, 235) as u8;

                let ar = (r00 + r10 + r01 + r11 + 2) >> 2;
                let ag = (g00 + g10 + g01 + g11 + 2) >> 2;
                let ab = (b00 + b10 + b01 + b11 + 2) >> 2;
                uv_dst[duv + x0]     = (((-26 * ar - 87 * ag + 112 * ab + 128) >> 8) + 128).clamp(16, 240) as u8;
                uv_dst[duv + x0 + 1] = (((112 * ar - 102 * ag - 10 * ab + 128) >> 8) + 128).clamp(16, 240) as u8;
            }
        }
    };
    if half_h >= 64 {
        let pairs_per = half_h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
        let uv_chunk = pairs_per * w;
        let y_chunk = pairs_per * 2 * w;
        std::thread::scope(|s| {
            let mut y_rest = y_plane;
            let mut uv_rest = &mut uv_plane[..w * half_h];
            let mut py0 = 0usize;
            while !uv_rest.is_empty() {
                let take_uv = uv_chunk.min(uv_rest.len());
                let take_y = y_chunk.min(y_rest.len());
                let (yc, yn) = y_rest.split_at_mut(take_y);
                let (uc, un) = uv_rest.split_at_mut(take_uv);
                let cur_py = py0;
                s.spawn(move || run_pairs(yc, uc, cur_py));
                py0 += take_uv / w;
                y_rest = yn;
                uv_rest = un;
            }
        });
    } else {
        run_pairs(y_plane, &mut uv_plane[..w * half_h], 0);
    }
}

// ============================================================================
// Fused CUDA 13.5-Safe PTX Compositor v1.3 (`sm_70`, `.version 7.8`, Full Parity)
// ============================================================================

pub const HC_CUTOUT_COMP_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hc_cutout_comp_kernel(\n",
    "    .param .u64 p_fg,\n",
    "    .param .u64 p_alpha,\n",
    "    .param .u64 p_bg0,\n",
    "    .param .u64 p_wrap,\n",
    "    .param .u64 p_wrap_wide,\n",
    "    .param .u64 p_bg2,\n",
    "    .param .u64 p_out_yuv,\n",
    "    .param .u64 p_out_bgra,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_light_wrap,\n",
    "    .param .f32 p_wrap_wide_s,\n",
    "    .param .f32 p_harmonize,\n",
    "    .param .f32 p_exposure_m,\n",
    "    .param .f32 p_rim,\n",
    "    .param .f32 p_shadow,\n",
    "    .param .f32 p_grain,\n",
    "    .param .f32 p_vignette,\n",
    "    .param .f32 p_decontam,\n",
    "    .param .f32 p_wall_spill,\n",
    "    .param .f32 p_edge_sharpen,\n",
    "    .param .f32 p_fg_luma,\n",
    "    .param .f32 p_bg_luma_tgt,\n",
    "    .param .f32 p_wall_r,\n",
    "    .param .f32 p_wall_g,\n",
    "    .param .f32 p_wall_b,\n",
    "    .param .f32 p_sl_r,\n",
    "    .param .f32 p_sl_g,\n",
    "    .param .f32 p_sl_b,\n",
    "    .param .f32 p_sr_r,\n",
    "    .param .f32 p_sr_g,\n",
    "    .param .f32 p_sr_b,\n",
    "    .param .f32 p_pdx,\n",
    "    .param .f32 p_pdy,\n",
    "    .param .f32 p_amb_r,\n",
    "    .param .f32 p_amb_g,\n",
    "    .param .f32 p_amb_b,\n",
    "    .param .f32 p_blk_r,\n",
    "    .param .f32 p_blk_g,\n",
    "    .param .f32 p_blk_b,\n",
    "    .param .f32 p_key_x,\n",
    "    .param .f32 p_key_y,\n",
    "    .param .f32 p_face_x0,\n",
    "    .param .f32 p_face_y0,\n",
    "    .param .f32 p_face_x1,\n",
    "    .param .f32 p_face_y1,\n",
    "    .param .u32 p_frame_idx,\n",
    "    .param .u32 p_has_l2,\n",
    "    .param .u32 p_is_p010,\n",
    "    .param .f32 p_sub_ox,\n",
    "    .param .f32 p_sub_oy,\n",
    "    .param .f32 p_sub_inv_s\n",
    ")\n{\n",
    "    .shared .align 4 .f32 smem_r[256];\n",
    "    .shared .align 4 .f32 smem_g[256];\n",
    "    .shared .align 4 .f32 smem_b[256];\n",
    "    .reg .pred %p<32>;\n",
    "    .reg .b32 %r<88>;\n",
    "    .reg .b64 %rd<32>;\n",
    "    .reg .f32 %f<184>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    shl.b32 %r60, %r7, 4; or.b32 %r60, %r60, %r3;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.lt.u32 %p1, %r4, %r9; setp.lt.u32 %p2, %r8, %r10; and.pred %p0, %p1, %p2;\n",
    "    mov.f32 %f60, 0f00000000; mov.f32 %f61, 0f00000000; mov.f32 %f62, 0f00000000;\n",
    "    @!%p0 bra STORE_SMEM;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd1, %r11; shl.b64 %rd2, %rd1, 2;\n",
    "    add.s32 %r18, %r9, -1; add.s32 %r19, %r10, -1;\n",
    "    cvt.rn.f32.u32 %f80, %r9; cvt.rn.f32.u32 %f81, %r10;\n",
    "    mul.f32 %f82, %f80, 0f3F000000; mul.f32 %f83, %f81, 0f3F000000;\n",
    "    cvt.rn.f32.u32 %f102, %r4; div.rn.f32 %f102, %f102, %f80;\n", // nx
    "    cvt.rn.f32.u32 %f103, %r8; div.rn.f32 %f103, %f103, %f81;\n", // ny
    "    ld.param.f32 %f84, [p_sub_ox]; ld.param.f32 %f85, [p_sub_oy]; ld.param.f32 %f86, [p_sub_inv_s];\n",
    "    cvt.rn.f32.u32 %f87, %r4; sub.f32 %f87, %f87, %f82; fma.rn.f32 %f87, %f87, %f86, %f82; mul.f32 %f140, %f84, %f80; sub.f32 %f141, %f87, %f140;\n",
    "    cvt.rni.s32.f32 %r46, %f141;\n",
    "    cvt.rn.f32.u32 %f87, %r8; sub.f32 %f87, %f87, %f83; fma.rn.f32 %f87, %f87, %f86, %f83; mul.f32 %f140, %f85, %f81; sub.f32 %f142, %f87, %f140;\n",
    "    cvt.rni.s32.f32 %r47, %f142;\n",
    "    // Resolution-normalized radius scale = clamp(min(w, h) / 1080.0, 0.4, 2.5) + subject-space UV\n",
    "    min.u32 %r55, %r9, %r10; cvt.rn.f32.u32 %f157, %r55; div.rn.f32 %f157, %f157, 0f44870000;\n",
    "    max.f32 %f157, %f157, 0f3ECCCCCD; min.f32 %f157, %f157, 0f40200000;\n",
    "    mul.f32 %f160, %f157, 0f40400000; cvt.rni.s32.f32 %r55, %f160; max.s32 %r55, %r55, 1;\n", // dc_r = max(1, round(3*s))
    "    mul.f32 %f160, %f157, 0f40000000; cvt.rni.s32.f32 %r56, %f160; max.s32 %r56, %r56, 1;\n", // rm_r = max(1, round(2*s))
    "    div.rn.f32 %f158, %f141, %f80; div.rn.f32 %f159, %f142, %f81;\n", // snx, sny
    "    // Detect subject transform for bilinear resampling fast path\n",
    "    sub.f32 %f143, %f86, 0f3F800000; abs.f32 %f143, %f143; setp.gt.f32 %p24, %f143, 0f3A83126F;\n",
    "    abs.f32 %f143, %f84; setp.gt.f32 %p25, %f143, 0f3A03126F; or.pred %p24, %p24, %p25;\n",
    "    abs.f32 %f143, %f85; setp.gt.f32 %p25, %f143, 0f3A03126F; or.pred %p24, %p24, %p25;\n",
    "    ld.param.u64 %rd3, [p_alpha]; ld.param.u64 %rd5, [p_fg];\n",
    "    mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000;\n",
    "    @%p24 bra SUB_BILIN;\n",
    "    setp.ge.s32 %p11, %r46, 0; setp.lt.s32 %p12, %r46, %r9; and.pred %p11, %p11, %p12;\n",
    "    setp.ge.s32 %p12, %r47, 0; and.pred %p11, %p11, %p12; setp.lt.s32 %p12, %r47, %r10; and.pred %p11, %p11, %p12;\n",
    "    @!%p11 bra SKIP_SUB_LOAD;\n",
    "    mad.lo.u32 %r48, %r47, %r9, %r46; cvt.u64.u32 %rd4, %r48; shl.b64 %rd4, %rd4, 2;\n",
    "    add.u64 %rd6, %rd3, %rd4; ld.global.f32 %f1, [%rd6]; max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f3F800000;\n",
    "    add.u64 %rd6, %rd5, %rd4; ld.global.u32 %r12, [%rd6];\n",
    "    and.b32 %r13, %r12, 255; cvt.rn.f32.u32 %f2, %r13; mul.f32 %f2, %f2, 0f3B808080;\n",
    "    shr.u32 %r13, %r12, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f3, %r13; mul.f32 %f3, %f3, 0f3B808080;\n",
    "    shr.u32 %r13, %r12, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f4, %r13; mul.f32 %f4, %f4, 0f3B808080;\n",
    "    bra SUB_READY;\n",
    "SUB_BILIN:\n",
    "    cvt.rn.f32.s32 %f144, %r18; cvt.rn.f32.s32 %f145, %r19;\n",
    "    setp.ge.f32 %p11, %f141, 0f00000000; setp.le.f32 %p12, %f141, %f144; and.pred %p11, %p11, %p12;\n",
    "    setp.ge.f32 %p12, %f142, 0f00000000; and.pred %p11, %p11, %p12; setp.le.f32 %p12, %f142, %f145; and.pred %p11, %p11, %p12;\n",
    "    @!%p11 bra SKIP_SUB_LOAD;\n",
    "    cvt.rmi.s32.f32 %r76, %f141; cvt.rmi.s32.f32 %r77, %f142;\n",
    "    add.s32 %r78, %r76, 1; min.s32 %r78, %r78, %r18; add.s32 %r79, %r77, 1; min.s32 %r79, %r79, %r19;\n",
    "    cvt.rn.f32.s32 %f146, %r76; sub.f32 %f146, %f141, %f146; max.f32 %f146, %f146, 0f00000000; min.f32 %f146, %f146, 0f3F800000; sub.f32 %f147, 0f3F800000, %f146;\n",
    "    cvt.rn.f32.s32 %f148, %r77; sub.f32 %f148, %f142, %f148; max.f32 %f148, %f148, 0f00000000; min.f32 %f148, %f148, 0f3F800000; sub.f32 %f149, 0f3F800000, %f148;\n",
    "    mad.lo.u32 %r80, %r77, %r9, %r76; cvt.u64.u32 %rd26, %r80; shl.b64 %rd26, %rd26, 2;\n",
    "    mad.lo.u32 %r81, %r77, %r9, %r78; cvt.u64.u32 %rd27, %r81; shl.b64 %rd27, %rd27, 2;\n",
    "    mad.lo.u32 %r82, %r79, %r9, %r76; cvt.u64.u32 %rd28, %r82; shl.b64 %rd28, %rd28, 2;\n",
    "    mad.lo.u32 %r83, %r79, %r9, %r78; cvt.u64.u32 %rd29, %r83; shl.b64 %rd29, %rd29, 2;\n",
    "    add.u64 %rd6, %rd3, %rd26; ld.global.f32 %f150, [%rd6]; max.f32 %f150, %f150, 0f00000000; min.f32 %f150, %f150, 0f3F800000;\n",
    "    add.u64 %rd6, %rd3, %rd27; ld.global.f32 %f151, [%rd6]; max.f32 %f151, %f151, 0f00000000; min.f32 %f151, %f151, 0f3F800000;\n",
    "    add.u64 %rd6, %rd3, %rd28; ld.global.f32 %f152, [%rd6]; max.f32 %f152, %f152, 0f00000000; min.f32 %f152, %f152, 0f3F800000;\n",
    "    add.u64 %rd6, %rd3, %rd29; ld.global.f32 %f153, [%rd6]; max.f32 %f153, %f153, 0f00000000; min.f32 %f153, %f153, 0f3F800000;\n",
    "    mul.f32 %f154, %f150, %f147; fma.rn.f32 %f154, %f151, %f146, %f154; mul.f32 %f155, %f152, %f147; fma.rn.f32 %f155, %f153, %f146, %f155;\n",
    "    mul.f32 %f1, %f154, %f149; fma.rn.f32 %f1, %f155, %f148, %f1; max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f3F800000;\n",
    "    add.u64 %rd6, %rd5, %rd26; ld.global.u32 %r84, [%rd6]; add.u64 %rd6, %rd5, %rd27; ld.global.u32 %r85, [%rd6];\n",
    "    add.u64 %rd6, %rd5, %rd28; ld.global.u32 %r86, [%rd6]; add.u64 %rd6, %rd5, %rd29; ld.global.u32 %r87, [%rd6];\n",
    "    // R bilinear\n",
    "    and.b32 %r13, %r84, 255; cvt.rn.f32.u32 %f150, %r13; and.b32 %r13, %r85, 255; cvt.rn.f32.u32 %f151, %r13;\n",
    "    and.b32 %r13, %r86, 255; cvt.rn.f32.u32 %f152, %r13; and.b32 %r13, %r87, 255; cvt.rn.f32.u32 %f153, %r13;\n",
    "    mul.f32 %f154, %f150, %f147; fma.rn.f32 %f154, %f151, %f146, %f154; mul.f32 %f155, %f152, %f147; fma.rn.f32 %f155, %f153, %f146, %f155;\n",
    "    mul.f32 %f2, %f154, %f149; fma.rn.f32 %f2, %f155, %f148, %f2; mul.f32 %f2, %f2, 0f3B808080;\n",
    "    // G bilinear\n",
    "    shr.u32 %r13, %r84, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f150, %r13; shr.u32 %r13, %r85, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f151, %r13;\n",
    "    shr.u32 %r13, %r86, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f152, %r13; shr.u32 %r13, %r87, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f153, %r13;\n",
    "    mul.f32 %f154, %f150, %f147; fma.rn.f32 %f154, %f151, %f146, %f154; mul.f32 %f155, %f152, %f147; fma.rn.f32 %f155, %f153, %f146, %f155;\n",
    "    mul.f32 %f3, %f154, %f149; fma.rn.f32 %f3, %f155, %f148, %f3; mul.f32 %f3, %f3, 0f3B808080;\n",
    "    // B bilinear\n",
    "    shr.u32 %r13, %r84, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f150, %r13; shr.u32 %r13, %r85, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f151, %r13;\n",
    "    shr.u32 %r13, %r86, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f152, %r13; shr.u32 %r13, %r87, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f153, %r13;\n",
    "    mul.f32 %f154, %f150, %f147; fma.rn.f32 %f154, %f151, %f146, %f154; mul.f32 %f155, %f152, %f147; fma.rn.f32 %f155, %f153, %f146, %f155;\n",
    "    mul.f32 %f4, %f154, %f149; fma.rn.f32 %f4, %f155, %f148, %f4; mul.f32 %f4, %f4, 0f3B808080;\n",
    "SUB_READY:\n",
    "    // 1. Edge decontamination\n",
    "    ld.param.f32 %f88, [p_decontam];\n",
    "    setp.gt.f32 %p14, %f1, 0f3CA3D70A; setp.lt.f32 %p15, %f1, 0f3F7AE148; and.pred %p14, %p14, %p15;\n",
    "    setp.gt.f32 %p15, %f88, 0f3C23D70A; and.pred %p14, %p14, %p15;\n",
    "    @!%p14 bra SKIP_DECONTAM;\n",
    "    mov.f32 %f89, 0f00000000; mov.f32 %f90, 0f00000000; mov.f32 %f91, 0f00000000; mov.f32 %f92, 0f00000000;\n",
    "    add.f32 %f93, %f1, 0f3DA3D70A;\n",
    "    sub.s32 %r50, %r46, %r55; max.s32 %r50, %r50, 0; mad.lo.u32 %r52, %r47, %r9, %r50;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd3, %rd18; ld.global.f32 %f94, [%rd19]; max.f32 %f94, %f94, 0f00000000; min.f32 %f94, %f94, 0f3F800000;\n",
    "    setp.gt.f32 %p16, %f94, %f93; setp.gt.f32 %p17, %f94, 0f3F59999A; or.pred %p16, %p16, %p17; @!%p16 bra DC1;\n",
    "    add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f89, %f95, %f94, %f89;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f90, %f95, %f94, %f90;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f91, %f95, %f94, %f91;\n",
    "    add.f32 %f92, %f92, %f94;\n",
    "DC1:\n",
    "    add.s32 %r50, %r46, %r55; min.s32 %r50, %r50, %r18; mad.lo.u32 %r52, %r47, %r9, %r50;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd3, %rd18; ld.global.f32 %f94, [%rd19]; max.f32 %f94, %f94, 0f00000000; min.f32 %f94, %f94, 0f3F800000;\n",
    "    setp.gt.f32 %p16, %f94, %f93; setp.gt.f32 %p17, %f94, 0f3F59999A; or.pred %p16, %p16, %p17; @!%p16 bra DC2;\n",
    "    add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f89, %f95, %f94, %f89;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f90, %f95, %f94, %f90;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f91, %f95, %f94, %f91;\n",
    "    add.f32 %f92, %f92, %f94;\n",
    "DC2:\n",
    "    sub.s32 %r51, %r47, %r55; max.s32 %r51, %r51, 0; mad.lo.u32 %r52, %r51, %r9, %r46;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd3, %rd18; ld.global.f32 %f94, [%rd19]; max.f32 %f94, %f94, 0f00000000; min.f32 %f94, %f94, 0f3F800000;\n",
    "    setp.gt.f32 %p16, %f94, %f93; setp.gt.f32 %p17, %f94, 0f3F59999A; or.pred %p16, %p16, %p17; @!%p16 bra DC3;\n",
    "    add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f89, %f95, %f94, %f89;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f90, %f95, %f94, %f90;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f91, %f95, %f94, %f91;\n",
    "    add.f32 %f92, %f92, %f94;\n",
    "DC3:\n",
    "    add.s32 %r51, %r47, %r55; min.s32 %r51, %r51, %r19; mad.lo.u32 %r52, %r51, %r9, %r46;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd3, %rd18; ld.global.f32 %f94, [%rd19]; max.f32 %f94, %f94, 0f00000000; min.f32 %f94, %f94, 0f3F800000;\n",
    "    setp.gt.f32 %p16, %f94, %f93; setp.gt.f32 %p17, %f94, 0f3F59999A; or.pred %p16, %p16, %p17; @!%p16 bra DC4;\n",
    "    add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f89, %f95, %f94, %f89;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f90, %f95, %f94, %f90;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f95, %r54; mul.f32 %f95, %f95, 0f3B808080; fma.rn.f32 %f91, %f95, %f94, %f91;\n",
    "    add.f32 %f92, %f92, %f94;\n",
    "DC4:\n",
    "    setp.gt.f32 %p16, %f92, 0f3D4CCCCD; @!%p16 bra SKIP_DECONTAM;\n",
    "    rcp.rn.f32 %f92, %f92; sub.f32 %f96, 0f3F800000, %f1; mul.f32 %f96, %f96, %f88; mul.f32 %f96, %f96, 0f3F59999A; sub.f32 %f97, 0f3F800000, %f96;\n",
    "    mul.f32 %f89, %f89, %f92; mul.f32 %f90, %f90, %f92; mul.f32 %f91, %f91, %f92;\n",
    "    mul.f32 %f2, %f2, %f97; fma.rn.f32 %f2, %f89, %f96, %f2;\n",
    "    mul.f32 %f3, %f3, %f97; fma.rn.f32 %f3, %f90, %f96, %f3;\n",
    "    mul.f32 %f4, %f4, %f97; fma.rn.f32 %f4, %f91, %f96, %f4;\n",
    "SKIP_DECONTAM:\n",
    "    // 2. Original-room wall spill suppression inside 0.02 < a < 0.96\n",
    "    ld.param.f32 %f115, [p_wall_spill];\n",
    "    setp.gt.f32 %p14, %f1, 0f3CA3D70A; setp.lt.f32 %p15, %f1, 0f3F75C28F; and.pred %p14, %p14, %p15;\n",
    "    setp.gt.f32 %p15, %f115, 0f3C23D70A; and.pred %p14, %p14, %p15;\n",
    "    @!%p14 bra SKIP_WALL;\n",
    "    max.f32 %f116, %f1, 0f3E8F5C29; rcp.rn.f32 %f116, %f116;\n", // 1 / max(a, 0.28)
    "    sub.f32 %f117, 0f3F800000, %f1;\n",
    "    mul.f32 %f118, %f117, 0f3F3851EC;\n", // one_m_a * 0.72
    "    mul.f32 %f119, %f117, %f115; mul.f32 %f119, %f119, 0f3F333333; sub.f32 %f120, 0f3F800000, %f119;\n", // wk, 1-wk
    "    ld.param.f32 %f121, [p_wall_r]; fma.rn.f32 %f121, %f121, 0fBF800000, 0f00000000;\n",
    "    mul.f32 %f121, %f121, %f118; add.f32 %f121, %f2, %f121; mul.f32 %f121, %f121, %f116; max.f32 %f121, %f121, 0f00000000; min.f32 %f121, %f121, 0f3F800000;\n",
    "    mul.f32 %f2, %f2, %f120; fma.rn.f32 %f2, %f121, %f119, %f2;\n",
    "    ld.param.f32 %f121, [p_wall_g]; fma.rn.f32 %f121, %f121, 0fBF800000, 0f00000000;\n",
    "    mul.f32 %f121, %f121, %f118; add.f32 %f121, %f3, %f121; mul.f32 %f121, %f121, %f116; max.f32 %f121, %f121, 0f00000000; min.f32 %f121, %f121, 0f3F800000;\n",
    "    mul.f32 %f3, %f3, %f120; fma.rn.f32 %f3, %f121, %f119, %f3;\n",
    "    ld.param.f32 %f121, [p_wall_b]; fma.rn.f32 %f121, %f121, 0fBF800000, 0f00000000;\n",
    "    mul.f32 %f121, %f121, %f118; add.f32 %f121, %f4, %f121; mul.f32 %f121, %f121, %f116; max.f32 %f121, %f121, 0f00000000; min.f32 %f121, %f121, 0f3F800000;\n",
    "    mul.f32 %f4, %f4, %f120; fma.rn.f32 %f4, %f121, %f119, %f4;\n",
    "SKIP_WALL:\n",
    "    // 3. Zero-halo foreground unsharp mask\n",
    "    ld.param.f32 %f98, [p_edge_sharpen];\n",
    "    setp.gt.f32 %p14, %f1, 0f3D4CCCCD; setp.gt.f32 %p15, %f98, 0f3C23D70A; and.pred %p14, %p14, %p15; @!%p14 bra SKIP_SHARP;\n",
    "    mul.f32 %f99, %f2, 0f3E59B3D0; fma.rn.f32 %f99, %f3, 0f3F371759, %f99; fma.rn.f32 %f99, %f4, 0f3D93DD98, %f99;\n",
    "    add.s32 %r50, %r46, -1; max.s32 %r50, %r50, 0; mad.lo.u32 %r52, %r47, %r9, %r50;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f100, %r54; mul.f32 %f100, %f100, 0f3E59B3D0;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3F371759, %f100;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3D93DD98, %f100;\n",
    "    add.s32 %r50, %r46, 1; min.s32 %r50, %r50, %r18; mad.lo.u32 %r52, %r47, %r9, %r50;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3E59B3D0, %f100;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3F371759, %f100;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3D93DD98, %f100;\n",
    "    add.s32 %r51, %r47, -1; max.s32 %r51, %r51, 0; mad.lo.u32 %r52, %r51, %r9, %r46;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3E59B3D0, %f100;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3F371759, %f100;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3D93DD98, %f100;\n",
    "    add.s32 %r51, %r47, 1; min.s32 %r51, %r51, %r19; mad.lo.u32 %r52, %r51, %r9, %r46;\n",
    "    cvt.u64.u32 %rd18, %r52; shl.b64 %rd18, %rd18, 2; add.u64 %rd19, %rd5, %rd18; ld.global.u32 %r53, [%rd19];\n",
    "    and.b32 %r54, %r53, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3E59B3D0, %f100;\n",
    "    shr.u32 %r54, %r53, 8; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3F371759, %f100;\n",
    "    shr.u32 %r54, %r53, 16; and.b32 %r54, %r54, 255; cvt.rn.f32.u32 %f101, %r54; fma.rn.f32 %f100, %f101, 0f3D93DD98, %f100;\n",
    "    mul.f32 %f100, %f100, 0f3B808080; mul.f32 %f100, %f100, 0f3E800000;\n",
    "    sub.f32 %f99, %f99, %f100; mul.f32 %f99, %f99, %f98; mul.f32 %f99, %f99, 0f3ED70A3D; mul.f32 %f99, %f99, %f1; mul.f32 %f99, %f99, %f1;\n",
    "    max.f32 %f99, %f99, 0fBE3851EC; min.f32 %f99, %f99, 0f3E3851EC;\n",
    "    add.f32 %f2, %f2, %f99; max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    add.f32 %f3, %f3, %f99; max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    add.f32 %f4, %f4, %f99; max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000;\n",
    "SKIP_SHARP:\n",
    "SKIP_SUB_LOAD:\n",
    "    // Skin-damp check (subject-space face box)\n",
    "    ld.param.f32 %f104, [p_face_x0]; ld.param.f32 %f105, [p_face_y0]; ld.param.f32 %f106, [p_face_x1]; ld.param.f32 %f107, [p_face_y1];\n",
    "    setp.ge.f32 %p18, %f158, %f104; setp.le.f32 %p19, %f158, %f106; and.pred %p18, %p18, %p19;\n",
    "    setp.ge.f32 %p19, %f159, %f105; and.pred %p18, %p18, %p19; setp.le.f32 %p19, %f159, %f107; and.pred %p18, %p18, %p19;\n",
    "    mul.f32 %f108, %f4, 0f3F59999A; sub.f32 %f109, %f2, %f4;\n",
    "    setp.gt.f32 %p20, %f2, %f3; setp.gt.f32 %p21, %f3, %f108; and.pred %p20, %p20, %p21; setp.gt.f32 %p21, %f109, 0f3DA3D70A; and.pred %p20, %p20, %p21;\n",
    "    and.pred %p22, %p18, %p20; or.pred %p23, %p18, %p20;\n",
    "    mov.f32 %f110, 0f3F800000; @%p23 mov.f32 %f110, 0f3F147AE1; @%p22 mov.f32 %f110, 0f3EB33333;\n",
    "    // Parallax BG load: bg0, wrap_tight, wrap_wide\n",
    "    ld.param.f32 %f10, [p_pdx]; ld.param.f32 %f11, [p_pdy]; cvt.rni.s32.f32 %r14, %f10; cvt.rni.s32.f32 %r15, %f11;\n",
    "    add.s32 %r16, %r4, %r14; add.s32 %r17, %r8, %r15;\n",
    "    max.s32 %r16, %r16, 0; min.s32 %r16, %r16, %r18; max.s32 %r17, %r17, 0; min.s32 %r17, %r17, %r19;\n",
    "    mad.lo.u32 %r20, %r17, %r9, %r16; cvt.u64.u32 %rd7, %r20; shl.b64 %rd7, %rd7, 2;\n",
    "    ld.param.u64 %rd8, [p_bg0]; add.u64 %rd9, %rd8, %rd7; ld.global.u32 %r21, [%rd9];\n",
    "    and.b32 %r13, %r21, 255; cvt.rn.f32.u32 %f5, %r13; mul.f32 %f5, %f5, 0f3B808080;\n",
    "    shr.u32 %r13, %r21, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f6, %r13; mul.f32 %f6, %f6, 0f3B808080;\n",
    "    shr.u32 %r13, %r21, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f7, %r13; mul.f32 %f7, %f7, 0f3B808080;\n",
    "    ld.param.u64 %rd10, [p_wrap]; add.u64 %rd11, %rd10, %rd7; ld.global.u32 %r22, [%rd11];\n",
    "    and.b32 %r13, %r22, 255; cvt.rn.f32.u32 %f12, %r13; mul.f32 %f12, %f12, 0f3B808080;\n",
    "    shr.u32 %r13, %r22, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f13, %r13; mul.f32 %f13, %f13, 0f3B808080;\n",
    "    shr.u32 %r13, %r22, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f14, %r13; mul.f32 %f14, %f14, 0f3B808080;\n",
    "    ld.param.u64 %rd22, [p_wrap_wide]; add.u64 %rd23, %rd22, %rd7; ld.global.u32 %r66, [%rd23];\n",
    "    and.b32 %r13, %r66, 255; cvt.rn.f32.u32 %f122, %r13; mul.f32 %f122, %f122, 0f3B808080;\n",
    "    shr.u32 %r13, %r66, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f123, %r13; mul.f32 %f123, %f123, 0f3B808080;\n",
    "    shr.u32 %r13, %r66, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f124, %r13; mul.f32 %f124, %f124, 0f3B808080;\n",
    "    // Exact IEC 61966-2-1 srgb_fast_to_lin on fg, bg0, wrap_tight, wrap_wide\n",
    "    setp.le.f32 %p14, %f2, 0f3D25AEE6; add.f32 %f20, %f2, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f2, 0f3D9E8391; selp.f32 %f2, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f3, 0f3D25AEE6; add.f32 %f20, %f3, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f3, 0f3D9E8391; selp.f32 %f3, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f4, 0f3D25AEE6; add.f32 %f20, %f4, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f4, 0f3D9E8391; selp.f32 %f4, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f5, 0f3D25AEE6; add.f32 %f20, %f5, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f5, 0f3D9E8391; selp.f32 %f5, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f6, 0f3D25AEE6; add.f32 %f20, %f6, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f6, 0f3D9E8391; selp.f32 %f6, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f7, 0f3D25AEE6; add.f32 %f20, %f7, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f7, 0f3D9E8391; selp.f32 %f7, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f12, 0f3D25AEE6; add.f32 %f20, %f12, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f12, 0f3D9E8391; selp.f32 %f12, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f13, 0f3D25AEE6; add.f32 %f20, %f13, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f13, 0f3D9E8391; selp.f32 %f13, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f14, 0f3D25AEE6; add.f32 %f20, %f14, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f14, 0f3D9E8391; selp.f32 %f14, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f122, 0f3D25AEE6; add.f32 %f20, %f122, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f122, 0f3D9E8391; selp.f32 %f122, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f123, 0f3D25AEE6; add.f32 %f20, %f123, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f123, 0f3D9E8391; selp.f32 %f123, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f124, 0f3D25AEE6; add.f32 %f20, %f124, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f124, 0f3D9E8391; selp.f32 %f124, %f68, %f20, %p14;\n",
    "    // 5. Soft 3-tap grounded distance-fading contact shadow (6, 14, 24 px; weights 0.45, 0.35, 0.20)\n",
    "    ld.param.f32 %f21, [p_shadow]; ld.param.f32 %f22, [p_key_x]; ld.param.f32 %f23, [p_key_y];\n",
    "    setp.gt.f32 %p14, %f21, 0f3C23D70A; setp.lt.f32 %p15, %f1, 0f3F7D70A4; and.pred %p14, %p14, %p15; @!%p14 bra SKIP_SHADOW;\n",
    "    mov.f32 %f26, 0f00000000;\n",
    "    // Tap 1: dist=6*rad_scale, wt=0.45\n",
    "    mul.f32 %f160, %f157, 0f40C00000;\n",
    "    mul.f32 %f24, %f22, %f160; mul.f32 %f24, %f24, %f86; mul.f32 %f25, %f23, %f160; mul.f32 %f25, %f25, %f86;\n",
    "    cvt.rni.s32.f32 %r23, %f24; cvt.rni.s32.f32 %r24, %f25; sub.s32 %r25, %r46, %r23; sub.s32 %r26, %r47, %r24;\n",
    "    setp.ge.s32 %p12, %r25, 0; setp.lt.s32 %p13, %r25, %r9; and.pred %p12, %p12, %p13;\n",
    "    setp.ge.s32 %p13, %r26, 0; and.pred %p12, %p12, %p13; setp.lt.s32 %p13, %r26, %r10; and.pred %p12, %p12, %p13;\n",
    "    @!%p12 bra SH_T2;\n",
    "    mad.lo.u32 %r27, %r26, %r9, %r25; cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n",
    "    ld.global.f32 %f156, [%rd12]; max.f32 %f156, %f156, 0f00000000; min.f32 %f156, %f156, 0f3F800000; fma.rn.f32 %f26, %f156, 0f3EE66666, %f26;\n",
    "SH_T2:\n",
    "    // Tap 2: dist=14*rad_scale, wt=0.35\n",
    "    mul.f32 %f160, %f157, 0f41600000;\n",
    "    mul.f32 %f24, %f22, %f160; mul.f32 %f24, %f24, %f86; mul.f32 %f25, %f23, %f160; mul.f32 %f25, %f25, %f86;\n",
    "    cvt.rni.s32.f32 %r23, %f24; cvt.rni.s32.f32 %r24, %f25; sub.s32 %r25, %r46, %r23; sub.s32 %r26, %r47, %r24;\n",
    "    setp.ge.s32 %p12, %r25, 0; setp.lt.s32 %p13, %r25, %r9; and.pred %p12, %p12, %p13;\n",
    "    setp.ge.s32 %p13, %r26, 0; and.pred %p12, %p12, %p13; setp.lt.s32 %p13, %r26, %r10; and.pred %p12, %p12, %p13;\n",
    "    @!%p12 bra SH_T3;\n",
    "    mad.lo.u32 %r27, %r26, %r9, %r25; cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n",
    "    ld.global.f32 %f156, [%rd12]; max.f32 %f156, %f156, 0f00000000; min.f32 %f156, %f156, 0f3F800000; fma.rn.f32 %f26, %f156, 0f3EB33333, %f26;\n",
    "SH_T3:\n",
    "    // Tap 3: dist=24*rad_scale, wt=0.20\n",
    "    mul.f32 %f160, %f157, 0f41C00000;\n",
    "    mul.f32 %f24, %f22, %f160; mul.f32 %f24, %f24, %f86; mul.f32 %f25, %f23, %f160; mul.f32 %f25, %f25, %f86;\n",
    "    cvt.rni.s32.f32 %r23, %f24; cvt.rni.s32.f32 %r24, %f25; sub.s32 %r25, %r46, %r23; sub.s32 %r26, %r47, %r24;\n",
    "    setp.ge.s32 %p12, %r25, 0; setp.lt.s32 %p13, %r25, %r9; and.pred %p12, %p12, %p13;\n",
    "    setp.ge.s32 %p13, %r26, 0; and.pred %p12, %p12, %p13; setp.lt.s32 %p13, %r26, %r10; and.pred %p12, %p12, %p13;\n",
    "    @!%p12 bra SHADOW_APPLY;\n",
    "    mad.lo.u32 %r27, %r26, %r9, %r25; cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n",
    "    ld.global.f32 %f156, [%rd12]; max.f32 %f156, %f156, 0f00000000; min.f32 %f156, %f156, 0f3F800000; fma.rn.f32 %f26, %f156, 0f3E4CCCCD, %f26;\n",
    "SHADOW_APPLY:\n",
    "    fma.rn.f32 %f125, %f103, 0f3F266666, 0f3EB33333;\n", // 0.35 + 0.65 * ny
    "    mul.f32 %f27, %f26, %f21; mul.f32 %f27, %f27, 0f3F0CCCCD; mul.f32 %f27, %f27, %f125; min.f32 %f27, %f27, 0f3F3851EC;\n",
    "    sub.f32 %f27, 0f3F800000, %f27;\n",
    "    mul.f32 %f5, %f5, %f27; mul.f32 %f6, %f6, %f27; mul.f32 %f7, %f7, %f27;\n",
    "SKIP_SHADOW:\n",
    "    // 6a. Skin-safe exposure match\n",
    "    ld.param.f32 %f126, [p_exposure_m];\n",
    "    setp.gt.f32 %p14, %f1, 0f3C23D70A; setp.gt.f32 %p15, %f126, 0f3C23D70A; and.pred %p14, %p14, %p15; @!%p14 bra SKIP_EXP;\n",
    "    ld.param.f32 %f127, [p_bg_luma_tgt]; ld.param.f32 %f128, [p_fg_luma]; max.f32 %f128, %f128, 0f3D4CCCCD;\n",
    "    div.rn.f32 %f129, %f127, %f128; max.f32 %f129, %f129, 0f3F1EB852; min.f32 %f129, %f129, 0f3FC66666;\n",
    "    mul.f32 %f130, %f126, %f110; mul.f32 %f130, %f130, 0f3F0CCCCD; min.f32 %f130, %f130, 0f3F0CCCCD;\n",
    "    sub.f32 %f129, %f129, 0f3F800000; fma.rn.f32 %f129, %f129, %f130, 0f3F800000;\n",
    "    mul.f32 %f2, %f2, %f129; max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    mul.f32 %f3, %f3, %f129; max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    mul.f32 %f4, %f4, %f129; max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000;\n",
    "SKIP_EXP:\n",
    "    // 6b. Skin-safe directional L/R split ambient harmonization\n",
    "    ld.param.f32 %f28, [p_harmonize];\n",
    "    setp.gt.f32 %p14, %f1, 0f3C23D70A; setp.gt.f32 %p15, %f28, 0f3C23D70A; and.pred %p14, %p14, %p15; @!%p14 bra SKIP_HARM;\n",
    "    mul.f32 %f28, %f28, %f110;\n",
    "    sub.f32 %f131, 0f3F800000, %f102;\n",
    "    ld.param.f32 %f132, [p_sl_r]; ld.param.f32 %f133, [p_sr_r]; mul.f32 %f134, %f132, %f131; fma.rn.f32 %f134, %f133, %f102, %f134;\n",
    "    ld.param.f32 %f29, [p_amb_r]; mul.f32 %f29, %f29, 0f3F0CCCCD; fma.rn.f32 %f29, %f134, 0f3EE66666, %f29;\n",
    "    ld.param.f32 %f132, [p_sl_g]; ld.param.f32 %f133, [p_sr_g]; mul.f32 %f134, %f132, %f131; fma.rn.f32 %f134, %f133, %f102, %f134;\n",
    "    ld.param.f32 %f30, [p_amb_g]; mul.f32 %f30, %f30, 0f3F0CCCCD; fma.rn.f32 %f30, %f134, 0f3EE66666, %f30;\n",
    "    ld.param.f32 %f132, [p_sl_b]; ld.param.f32 %f133, [p_sr_b]; mul.f32 %f134, %f132, %f131; fma.rn.f32 %f134, %f133, %f102, %f134;\n",
    "    ld.param.f32 %f31, [p_amb_b]; mul.f32 %f31, %f31, 0f3F0CCCCD; fma.rn.f32 %f31, %f134, 0f3EE66666, %f31;\n",
    "    mul.f32 %f32, %f29, 0f3E59B3D0; fma.rn.f32 %f32, %f30, 0f3F371759, %f32; fma.rn.f32 %f32, %f31, 0f3D93DD98, %f32;\n",
    "    max.f32 %f32, %f32, 0f3D75C28F; rcp.rn.f32 %f32, %f32;\n",
    "    mul.f32 %f33, %f29, %f32; max.f32 %f33, %f33, 0f3F266666; min.f32 %f33, %f33, 0f3FB9999A;\n",
    "    mul.f32 %f34, %f30, %f32; max.f32 %f34, %f34, 0f3F266666; min.f32 %f34, %f34, 0f3FB9999A;\n",
    "    mul.f32 %f35, %f31, %f32; max.f32 %f35, %f35, 0f3F266666; min.f32 %f35, %f35, 0f3FB9999A;\n",
    "    mul.f32 %f36, %f28, 0f3EC28F5C; sub.f32 %f37, 0f3F800000, %f36;\n",
    "    ld.param.f32 %f38, [p_blk_r]; ld.param.f32 %f39, [p_blk_g]; ld.param.f32 %f40, [p_blk_b];\n",
    "    mul.f32 %f41, %f28, 0f3F266666;\n",
    "    fma.rn.f32 %f42, %f36, %f33, %f37; mul.f32 %f2, %f2, %f42; fma.rn.f32 %f2, %f38, %f41, %f2;\n",
    "    fma.rn.f32 %f42, %f36, %f34, %f37; mul.f32 %f3, %f3, %f42; fma.rn.f32 %f3, %f39, %f41, %f3;\n",
    "    fma.rn.f32 %f42, %f36, %f35, %f37; mul.f32 %f4, %f4, %f42; fma.rn.f32 %f4, %f40, %f41, %f4;\n",
    "    max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000;\n",
    "SKIP_HARM:\n",
    "    // 7. Directional rim relight from 2.5D SDF-alpha gradient\n",
    "    ld.param.f32 %f43, [p_rim];\n",
    "    setp.gt.f32 %p14, %f1, 0f3CA3D70A; setp.gt.f32 %p15, %f43, 0f3C23D70A; and.pred %p14, %p14, %p15; and.pred %p14, %p14, %p11; @!%p14 bra SKIP_RIM;\n",
    "    add.s32 %r28, %r46, 0; sub.s32 %r28, %r28, %r56; max.s32 %r28, %r28, 0; add.s32 %r29, %r46, %r56; min.s32 %r29, %r29, %r18;\n",
    "    add.s32 %r30, %r47, 0; sub.s32 %r30, %r30, %r56; max.s32 %r30, %r30, 0; add.s32 %r31, %r47, %r56; min.s32 %r31, %r31, %r19;\n",
    "    mad.lo.u32 %r32, %r47, %r9, %r28; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13; ld.global.f32 %f44, [%rd13];\n",
    "    mad.lo.u32 %r32, %r47, %r9, %r29; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13; ld.global.f32 %f45, [%rd13];\n",
    "    mad.lo.u32 %r32, %r30, %r9, %r46; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13; ld.global.f32 %f46, [%rd13];\n",
    "    mad.lo.u32 %r32, %r31, %r9, %r46; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13; ld.global.f32 %f47, [%rd13];\n",
    "    max.f32 %f44, %f44, 0f00000000; min.f32 %f44, %f44, 0f3F800000;\n",
    "    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;\n",
    "    max.f32 %f46, %f46, 0f00000000; min.f32 %f46, %f46, 0f3F800000;\n",
    "    max.f32 %f47, %f47, 0f00000000; min.f32 %f47, %f47, 0f3F800000;\n",
    "    sub.f32 %f48, %f44, %f45; sub.f32 %f49, %f46, %f47;\n",
    "    mul.f32 %f111, %f48, %f48; fma.rn.f32 %f111, %f49, %f49, %f111; sqrt.rn.f32 %f111, %f111;\n",
    "    setp.gt.f32 %p15, %f111, 0f3C75C28F; @!%p15 bra SKIP_RIM;\n",
    "    mul.f32 %f50, %f48, %f22; fma.rn.f32 %f50, %f49, %f23, %f50; max.f32 %f50, %f50, 0f00000000;\n",
    "    mul.f32 %f50, %f50, %f43; mul.f32 %f50, %f50, 0f3F59999A; min.f32 %f50, %f50, 0f3F400000;\n",
    "    fma.rn.f32 %f2, %f12, %f50, %f2; fma.rn.f32 %f3, %f13, %f50, %f3; fma.rn.f32 %f4, %f14, %f50, %f4;\n",
    "    max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000;\n",
    "SKIP_RIM:\n",
    "    // 8. 2-Band multi-scale linear light wrap\n",
    "    ld.param.f32 %f51, [p_light_wrap]; ld.param.f32 %f135, [p_wrap_wide_s];\n",
    "    sub.f32 %f52, 0f3F800000, %f1;\n",
    "    setp.gt.f32 %p14, %f1, 0f3C23D70A; setp.lt.f32 %p15, %f1, 0f3F7D70A4; and.pred %p14, %p14, %p15; @!%p14 bra SKIP_WRAP;\n",
    "    mul.f32 %f53, %f1, %f52; mul.f32 %f53, %f53, 0f40800000;\n",
    "    mul.f32 %f54, %f12, 0f3E59B3D0; fma.rn.f32 %f54, %f13, 0f3F371759, %f54; fma.rn.f32 %f54, %f14, 0f3D93DD98, %f54;\n",
    "    mul.f32 %f53, %f53, %f54; mul.f32 %f53, %f53, %f51; mul.f32 %f53, %f53, 0f3F3851EC;\n",
    "    min.f32 %f53, %f53, 0f3F0CCCCD; sub.f32 %f55, 0f3F800000, %f53;\n",
    "    mul.f32 %f2, %f2, %f55; fma.rn.f32 %f2, %f12, %f53, %f2;\n",
    "    mul.f32 %f3, %f3, %f55; fma.rn.f32 %f3, %f13, %f53, %f3;\n",
    "    mul.f32 %f4, %f4, %f55; fma.rn.f32 %f4, %f14, %f53, %f4;\n",
    "    // Wide atmospheric spill band: (1 - a*a) * a * 2.2\n",
    "    mul.f32 %f136, %f122, 0f3E59B3D0; fma.rn.f32 %f136, %f123, 0f3F371759, %f136; fma.rn.f32 %f136, %f124, 0f3D93DD98, %f136;\n",
    "    mul.f32 %f137, %f1, %f1; sub.f32 %f137, 0f3F800000, %f137; mul.f32 %f137, %f137, %f1; mul.f32 %f137, %f137, 0f400CCCCD;\n",
    "    min.f32 %f137, %f137, 0f3F800000;\n",
    "    mul.f32 %f137, %f137, %f136; mul.f32 %f137, %f137, %f135; mul.f32 %f137, %f137, 0f3F051EB8;\n",
    "    min.f32 %f137, %f137, 0f3ED70A3D; sub.f32 %f138, 0f3F800000, %f137;\n",
    "    mul.f32 %f2, %f2, %f138; fma.rn.f32 %f2, %f122, %f137, %f2;\n",
    "    mul.f32 %f3, %f3, %f138; fma.rn.f32 %f3, %f123, %f137, %f3;\n",
    "    mul.f32 %f4, %f4, %f138; fma.rn.f32 %f4, %f124, %f137, %f4;\n",
    "    max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000;\n",
    "SKIP_WRAP:\n",
    "    mul.f32 %f60, %f5, %f52; fma.rn.f32 %f60, %f2, %f1, %f60;\n",
    "    mul.f32 %f61, %f6, %f52; fma.rn.f32 %f61, %f3, %f1, %f61;\n",
    "    mul.f32 %f62, %f7, %f52; fma.rn.f32 %f62, %f4, %f1, %f62;\n",
    "    ld.param.u32 %r33, [p_has_l2]; setp.ne.u32 %p4, %r33, 0; @!%p4 bra POST;\n",
    "    ld.param.u64 %rd14, [p_bg2]; add.u64 %rd15, %rd14, %rd2; ld.global.u32 %r34, [%rd15];\n",
    "    shr.u32 %r13, %r34, 24; cvt.rn.f32.u32 %f63, %r13; mul.f32 %f63, %f63, 0f3B808080;\n",
    "    setp.le.f32 %p5, %f63, 0f3BA3D70A; @%p5 bra POST;\n",
    "    and.b32 %r13, %r34, 255; cvt.rn.f32.u32 %f64, %r13; mul.f32 %f64, %f64, 0f3B808080;\n",
    "    shr.u32 %r13, %r34, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f65, %r13; mul.f32 %f65, %f65, 0f3B808080;\n",
    "    shr.u32 %r13, %r34, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f66, %r13; mul.f32 %f66, %f66, 0f3B808080;\n",
    "    setp.le.f32 %p14, %f64, 0f3D25AEE6; add.f32 %f20, %f64, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f64, 0f3D9E8391; selp.f32 %f64, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f65, 0f3D25AEE6; add.f32 %f20, %f65, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f65, 0f3D9E8391; selp.f32 %f65, %f68, %f20, %p14;\n",
    "    setp.le.f32 %p14, %f66, 0f3D25AEE6; add.f32 %f20, %f66, 0f3D6147AE; mul.f32 %f20, %f20, 0f3F72A76E; max.f32 %f20, %f20, 0f33D6BF95; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f4019999A; ex2.approx.f32 %f20, %f20; mul.f32 %f68, %f66, 0f3D9E8391; selp.f32 %f66, %f68, %f20, %p14;\n",
    "    sub.f32 %f67, 0f3F800000, %f63;\n",
    "    mul.f32 %f60, %f60, %f67; fma.rn.f32 %f60, %f64, %f63, %f60;\n",
    "    mul.f32 %f61, %f61, %f67; fma.rn.f32 %f61, %f65, %f63, %f61;\n",
    "    mul.f32 %f62, %f62, %f67; fma.rn.f32 %f62, %f66, %f63, %f62;\n",
    "POST:\n",
    "    max.f32 %f60, %f60, 0f00000000; min.f32 %f60, %f60, 0f3F800000;\n",
    "    max.f32 %f61, %f61, 0f00000000; min.f32 %f61, %f61, 0f3F800000;\n",
    "    max.f32 %f62, %f62, 0f00000000; min.f32 %f62, %f62, 0f3F800000;\n",
    "    setp.le.f32 %p14, %f60, 0f3B4D2E1C; mul.f32 %f68, %f60, 0f414EB852; @%p14 bra SRGB_R_DONE;\n",
    "    lg2.approx.f32 %f68, %f60; mul.f32 %f68, %f68, 0f3ED55555; ex2.approx.f32 %f68, %f68; fma.rn.f32 %f68, %f68, 0f3F870A3D, 0fBD6147AE;\n",
    "SRGB_R_DONE: max.f32 %f60, %f68, 0f00000000; min.f32 %f60, %f60, 0f3F800000;\n",
    "    setp.le.f32 %p14, %f61, 0f3B4D2E1C; mul.f32 %f68, %f61, 0f414EB852; @%p14 bra SRGB_G_DONE;\n",
    "    lg2.approx.f32 %f68, %f61; mul.f32 %f68, %f68, 0f3ED55555; ex2.approx.f32 %f68, %f68; fma.rn.f32 %f68, %f68, 0f3F870A3D, 0fBD6147AE;\n",
    "SRGB_G_DONE: max.f32 %f61, %f68, 0f00000000; min.f32 %f61, %f61, 0f3F800000;\n",
    "    setp.le.f32 %p14, %f62, 0f3B4D2E1C; mul.f32 %f68, %f62, 0f414EB852; @%p14 bra SRGB_B_DONE;\n",
    "    lg2.approx.f32 %f68, %f62; mul.f32 %f68, %f68, 0f3ED55555; ex2.approx.f32 %f68, %f68; fma.rn.f32 %f68, %f68, 0f3F870A3D, 0fBD6147AE;\n",
    "SRGB_B_DONE: max.f32 %f62, %f68, 0f00000000; min.f32 %f62, %f62, 0f3F800000;\n",
    "    ld.param.f32 %f69, [p_vignette]; setp.gt.f32 %p14, %f69, 0f3C23D70A; @!%p14 bra SKIP_VIG;\n",
    "    sub.f32 %f70, %f102, 0f3F000000; sub.f32 %f72, %f103, 0f3F000000;\n",
    "    mul.f32 %f70, %f70, %f70; fma.rn.f32 %f70, %f72, %f72, %f70;\n",
    "    mul.f32 %f70, %f70, 0f3FACCCCD; mul.f32 %f70, %f70, %f69; sub.f32 %f70, 0f3F800000, %f70; max.f32 %f70, %f70, 0f3F0CCCCD;\n",
    "    mul.f32 %f60, %f60, %f70; mul.f32 %f61, %f61, %f70; mul.f32 %f62, %f62, %f70;\n",
    "SKIP_VIG:\n",
    "    ld.param.f32 %f112, [p_grain]; setp.gt.f32 %p14, %f112, 0f3BA3D70A; @!%p14 bra SKIP_GRAIN;\n",
    "    ld.param.u32 %r61, [p_frame_idx];\n",
    "    mul.lo.u32 %r62, %r4, 374761393; mul.lo.u32 %r63, %r8, 668265263; mul.lo.u32 %r64, %r61, 1274126177;\n",
    "    xor.b32 %r62, %r62, %r63; xor.b32 %r62, %r62, %r64;\n",
    "    shr.u32 %r63, %r62, 13; xor.b32 %r62, %r62, %r63; mul.lo.u32 %r62, %r62, 1274126177;\n",
    "    shr.u32 %r63, %r62, 16; xor.b32 %r62, %r62, %r63; and.b32 %r62, %r62, 65535;\n",
    "    cvt.rn.f32.u32 %f113, %r62; fma.rn.f32 %f113, %f113, 0f38000080, 0fBF800000;\n",
    "    mul.f32 %f114, %f60, 0f3E59B3D0; fma.rn.f32 %f114, %f61, 0f3F371759, %f114; fma.rn.f32 %f114, %f62, 0f3D93DD98, %f114;\n",
    "    fma.rn.f32 %f114, %f114, 0f40000000, 0fBF800000; mul.f32 %f114, %f114, %f114;\n",
    "    sub.f32 %f114, 0f3F800000, %f114; max.f32 %f114, %f114, 0f00000000;\n",
    "    fma.rn.f32 %f114, %f114, 0f3F266666, 0f3EB33333;\n",
    "    mul.f32 %f113, %f113, %f112; mul.f32 %f113, %f113, 0f3D03126F; mul.f32 %f113, %f113, %f114;\n",
    "    add.f32 %f60, %f60, %f113; max.f32 %f60, %f60, 0f00000000; min.f32 %f60, %f60, 0f3F800000;\n",
    "    add.f32 %f61, %f61, %f113; max.f32 %f61, %f61, 0f00000000; min.f32 %f61, %f61, 0f3F800000;\n",
    "    add.f32 %f62, %f62, %f113; max.f32 %f62, %f62, 0f00000000; min.f32 %f62, %f62, 0f3F800000;\n",
    "SKIP_GRAIN:\n",
    "    ld.param.u64 %rd16, [p_out_bgra]; setp.eq.u64 %p6, %rd16, 0; @%p6 bra STORE_SMEM;\n",
    "    mul.f32 %f74, %f62, 0f437F0000; cvt.rni.u32.f32 %r35, %f74; min.u32 %r35, %r35, 255;\n",
    "    mul.f32 %f74, %f61, 0f437F0000; cvt.rni.u32.f32 %r36, %f74; min.u32 %r36, %r36, 255;\n",
    "    mul.f32 %f74, %f60, 0f437F0000; cvt.rni.u32.f32 %r37, %f74; min.u32 %r37, %r37, 255;\n",
    "    shl.b32 %r36, %r36, 8; shl.b32 %r37, %r37, 16; or.b32 %r35, %r35, %r36; or.b32 %r35, %r35, %r37; or.b32 %r35, %r35, 0xFF000000;\n",
    "    add.u64 %rd17, %rd16, %rd2; st.global.u32 [%rd17], %r35;\n",
    "STORE_SMEM:\n",
    "    cvt.u64.u32 %rd20, %r60; shl.b64 %rd20, %rd20, 2;\n",
    "    mov.u64 %rd21, smem_r; add.u64 %rd21, %rd21, %rd20; st.shared.f32 [%rd21], %f60;\n",
    "    mov.u64 %rd21, smem_g; add.u64 %rd21, %rd21, %rd20; st.shared.f32 [%rd21], %f61;\n",
    "    mov.u64 %rd21, smem_b; add.u64 %rd21, %rd21, %rd20; st.shared.f32 [%rd21], %f62;\n",
    "    bar.sync 0;\n",
    "    @!%p0 bra EXIT;\n",
    "    ld.param.u64 %rd16, [p_out_yuv]; setp.eq.u64 %p7, %rd16, 0; @%p7 bra EXIT;\n",
    "    mul.f32 %f74, %f60, 0f3E59B3D0; fma.rn.f32 %f74, %f61, 0f3F371759, %f74; fma.rn.f32 %f74, %f62, 0f3D93DD98, %f74;\n",
    "    fma.rn.f32 %f74, %f74, 0f435B0000, 0f41800000; max.f32 %f74, %f74, 0f41800000; min.f32 %f74, %f74, 0f436B0000;\n",
    "    ld.param.u32 %r38, [p_is_p010]; setp.ne.u32 %p8, %r38, 0;\n",
    "    and.b32 %r40, %r4, 1; and.b32 %r41, %r8, 1; or.b32 %r40, %r40, %r41; setp.ne.u32 %p9, %r40, 0;\n",
    "    @%p8 bra WRITE_P010_Y;\n",
    "    cvt.rni.u32.f32 %r39, %f74; add.u64 %rd17, %rd16, %rd1; st.global.u8 [%rd17], %r39;\n",
    "    @%p9 bra EXIT; bra COMPUTE_UV_2X2;\n",
    "WRITE_P010_Y:\n",
    "    // 10-bit triangular dither (+/- 0.5 LSB)\n",
    "    ld.param.u32 %r67, [p_frame_idx]; add.u32 %r67, %r67, 17;\n",
    "    mul.lo.u32 %r68, %r4, 374761393; mul.lo.u32 %r69, %r8, 668265263; mul.lo.u32 %r70, %r67, 1274126177;\n",
    "    xor.b32 %r68, %r68, %r69; xor.b32 %r68, %r68, %r70;\n",
    "    shr.u32 %r69, %r68, 13; xor.b32 %r68, %r68, %r69; mul.lo.u32 %r68, %r68, 1274126177;\n",
    "    shr.u32 %r69, %r68, 16; xor.b32 %r68, %r68, %r69; and.b32 %r68, %r68, 65535;\n",
    "    cvt.rn.f32.u32 %f139, %r68; fma.rn.f32 %f139, %f139, 0f38000080, 0fBF800000; mul.f32 %f139, %f139, 0f3F000000;\n",
    "    fma.rn.f32 %f74, %f74, 0f40800000, %f139; max.f32 %f74, %f74, 0f42800000; min.f32 %f74, %f74, 0f446B0000;\n",
    "    cvt.rni.u32.f32 %r39, %f74; shl.b32 %r39, %r39, 6;\n",
    "    shl.b64 %rd17, %rd1, 1; add.u64 %rd17, %rd16, %rd17; st.global.u16 [%rd17], %r39;\n",
    "    @%p9 bra EXIT;\n",
    "COMPUTE_UV_2X2:\n",
    "    add.u32 %r57, %r4, 1; add.u32 %r58, %r8, 1;\n",
    "    setp.lt.u32 %p26, %r57, %r9; setp.lt.u32 %p27, %r58, %r10; and.pred %p26, %p26, %p27; @!%p26 bra EXIT;\n",
    "    mov.u64 %rd21, smem_r; add.u64 %rd21, %rd21, %rd20;\n",
    "    ld.shared.f32 %f75, [%rd21]; ld.shared.f32 %f76, [%rd21+4]; add.f32 %f75, %f75, %f76;\n",
    "    ld.shared.f32 %f76, [%rd21+64]; add.f32 %f75, %f75, %f76; ld.shared.f32 %f76, [%rd21+68]; add.f32 %f75, %f75, %f76; mul.f32 %f60, %f75, 0f3E800000;\n",
    "    mov.u64 %rd21, smem_g; add.u64 %rd21, %rd21, %rd20;\n",
    "    ld.shared.f32 %f75, [%rd21]; ld.shared.f32 %f76, [%rd21+4]; add.f32 %f75, %f75, %f76;\n",
    "    ld.shared.f32 %f76, [%rd21+64]; add.f32 %f75, %f75, %f76; ld.shared.f32 %f76, [%rd21+68]; add.f32 %f75, %f75, %f76; mul.f32 %f61, %f75, 0f3E800000;\n",
    "    mov.u64 %rd21, smem_b; add.u64 %rd21, %rd21, %rd20;\n",
    "    ld.shared.f32 %f75, [%rd21]; ld.shared.f32 %f76, [%rd21+4]; add.f32 %f75, %f75, %f76;\n",
    "    ld.shared.f32 %f76, [%rd21+64]; add.f32 %f75, %f75, %f76; ld.shared.f32 %f76, [%rd21+68]; add.f32 %f75, %f75, %f76; mul.f32 %f62, %f75, 0f3E800000;\n",
    "    mul.f32 %f75, %f60, 0fBDEAB368; fma.rn.f32 %f75, %f61, 0fBEC55326, %f75; fma.rn.f32 %f75, %f62, 0f3F000000, %f75;\n",
    "    fma.rn.f32 %f75, %f75, 0f43600000, 0f43000000; max.f32 %f75, %f75, 0f41800000; min.f32 %f75, %f75, 0f43700000;\n",
    "    mul.f32 %f76, %f60, 0f3F000000; fma.rn.f32 %f76, %f61, 0fBEE88CE7, %f76; fma.rn.f32 %f76, %f62, 0fBD3B98C8, %f76;\n",
    "    fma.rn.f32 %f76, %f76, 0f43600000, 0f43000000; max.f32 %f76, %f76, 0f41800000; min.f32 %f76, %f76, 0f43700000;\n",
    "    mul.lo.u32 %r42, %r9, %r10; shr.u32 %r43, %r8, 1; mad.lo.u32 %r42, %r43, %r9, %r42; add.u32 %r42, %r42, %r4;\n",
    "    @%p8 bra WRITE_P010_UV;\n",
    "    cvt.u64.u32 %rd17, %r42; add.u64 %rd17, %rd16, %rd17;\n",
    "    cvt.rni.u32.f32 %r44, %f75; st.global.u8 [%rd17], %r44; cvt.rni.u32.f32 %r45, %f76; st.global.u8 [%rd17+1], %r45; bra EXIT;\n",
    "WRITE_P010_UV:\n",
    "    cvt.u64.u32 %rd17, %r42; shl.b64 %rd17, %rd17, 1; add.u64 %rd17, %rd16, %rd17;\n",
    "    mul.f32 %f75, %f75, 0f40800000; cvt.rni.u32.f32 %r44, %f75; shl.b32 %r44, %r44, 6; st.global.u16 [%rd17], %r44;\n",
    "    mul.f32 %f76, %f76, 0f40800000; cvt.rni.u32.f32 %r45, %f76; shl.b32 %r45, %r45, 6; st.global.u16 [%rd17+2], %r45;\n",
    "EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

/// Auxiliary CUDA 13.5-safe PTX kernels v1.4:
/// - `hc_clean_plate_s3_kernel`: exposure/WB-compensated S^3 + chromaticity + shadow rejection
/// - `hc_despeckle_alpha_kernel`: 3x3 outlier dot suppression & 1px pinhole fill
/// - `hc_guided_refine_kernel`: full 3-channel RGB 3x3 covariance Color Guided Filter
/// - `hc_cp_unmix_fg_kernel`: pixel-exact clean-plate foreground unmixing into `d_fg_clean`
/// - `hc_temporal_s3_kernel`: 4D Glome S^3 geodesic temporal lock
/// - `hc_alpha_choke_feather_kernel`: edge choke & Gaussian-like feather
/// - `hc_alpha_qp_stats_kernel`: per-CTU QP delta map + 12 atomic scene/boundary stats in VRAM
/// - `hc_adaptive_matte_kernel`: multi-cluster GrabCut-style S^3 Tier-3 matte (12 BG + 4 FG protos)
/// - `hc_box_blur_h_kernel` / `hc_box_blur_v_kernel`: O(1)-per-pixel sliding-window running-sum blur
pub const HC_CUTOUT_GPU_AUX_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hc_clean_plate_s3_kernel(\n",
    "    .param .u64 p_fg, .param .u64 p_cp, .param .u64 p_alpha_out, .param .u32 p_w, .param .u32 p_h,\n",
    "    .param .f32 p_gr, .param .f32 p_gg, .param .f32 p_gb\n",
    ")\n{\n",
    "    .reg .pred %p<6>; .reg .b32 %r<16>; .reg .b64 %rd<10>; .reg .f32 %f<36>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra CP_EXIT;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd1, %r11; shl.b64 %rd1, %rd1, 2;\n",
    "    ld.param.u64 %rd2, [p_fg]; add.u64 %rd3, %rd2, %rd1; ld.global.u32 %r12, [%rd3];\n",
    "    ld.param.u64 %rd4, [p_cp]; add.u64 %rd5, %rd4, %rd1; ld.global.u32 %r13, [%rd5];\n",
    "    ld.param.f32 %f31, [p_gr]; ld.param.f32 %f32, [p_gg]; ld.param.f32 %f33, [p_gb];\n",
    "    and.b32 %r14, %r12, 255; cvt.rn.f32.u32 %f1, %r14; mul.f32 %f1, %f1, 0f3B808080;\n",
    "    shr.u32 %r14, %r12, 8; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f2, %r14; mul.f32 %f2, %f2, 0f3B808080;\n",
    "    shr.u32 %r14, %r12, 16; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f3, %r14; mul.f32 %f3, %f3, 0f3B808080;\n",
    "    and.b32 %r14, %r13, 255; cvt.rn.f32.u32 %f4, %r14; mul.f32 %f4, %f4, 0f3B808080; mul.f32 %f4, %f4, %f31; max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000;\n",
    "    shr.u32 %r14, %r13, 8; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f5, %r14; mul.f32 %f5, %f5, 0f3B808080; mul.f32 %f5, %f5, %f32; max.f32 %f5, %f5, 0f00000000; min.f32 %f5, %f5, 0f3F800000;\n",
    "    shr.u32 %r14, %r13, 16; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f6, %r14; mul.f32 %f6, %f6, 0f3B808080; mul.f32 %f6, %f6, %f33; max.f32 %f6, %f6, 0f00000000; min.f32 %f6, %f6, 0f3F800000;\n",
    "    mul.f32 %f7, %f1, %f1; fma.rn.f32 %f7, %f2, %f2, %f7; fma.rn.f32 %f7, %f3, %f3, %f7;\n",
    "    add.f32 %f8, %f7, 0f3F800000; rcp.rn.f32 %f8, %f8;\n",
    "    mul.f32 %f9, %f1, 0f40000000; mul.f32 %f9, %f9, %f8; mul.f32 %f10, %f2, 0f40000000; mul.f32 %f10, %f10, %f8;\n",
    "    mul.f32 %f11, %f3, 0f40000000; mul.f32 %f11, %f11, %f8; sub.f32 %f12, %f7, 0f3F800000; mul.f32 %f12, %f12, %f8;\n",
    "    mul.f32 %f13, %f4, %f4; fma.rn.f32 %f13, %f5, %f5, %f13; fma.rn.f32 %f13, %f6, %f6, %f13;\n",
    "    add.f32 %f14, %f13, 0f3F800000; rcp.rn.f32 %f14, %f14;\n",
    "    mul.f32 %f15, %f4, 0f40000000; mul.f32 %f15, %f15, %f14; mul.f32 %f16, %f5, 0f40000000; mul.f32 %f16, %f16, %f14;\n",
    "    mul.f32 %f17, %f6, 0f40000000; mul.f32 %f17, %f17, %f14; sub.f32 %f18, %f13, 0f3F800000; mul.f32 %f18, %f18, %f14;\n",
    "    mul.f32 %f19, %f9, %f15; fma.rn.f32 %f19, %f10, %f16, %f19; fma.rn.f32 %f19, %f11, %f17, %f19; fma.rn.f32 %f19, %f12, %f18, %f19;\n",
    "    sub.f32 %f19, 0f3F800000, %f19; max.f32 %f19, %f19, 0f00000000; sqrt.rn.f32 %f19, %f19;\n",
    "    add.f32 %f20, %f1, %f2; add.f32 %f20, %f20, %f3; max.f32 %f20, %f20, 0f3D4CCCCD; rcp.rn.f32 %f20, %f20;\n",
    "    add.f32 %f21, %f4, %f5; add.f32 %f21, %f21, %f6; max.f32 %f21, %f21, 0f3D4CCCCD; rcp.rn.f32 %f21, %f21;\n",
    "    mul.f32 %f22, %f1, %f20; mul.f32 %f23, %f4, %f21; sub.f32 %f22, %f22, %f23; abs.f32 %f22, %f22;\n",
    "    mul.f32 %f23, %f2, %f20; mul.f32 %f24, %f5, %f21; sub.f32 %f23, %f23, %f24; abs.f32 %f23, %f23; add.f32 %f22, %f22, %f23;\n",
    "    mul.f32 %f23, %f3, %f20; mul.f32 %f24, %f6, %f21; sub.f32 %f23, %f23, %f24; abs.f32 %f23, %f23; add.f32 %f22, %f22, %f23;\n",
    "    mul.f32 %f25, %f1, 0f3E59B3D0; fma.rn.f32 %f25, %f2, 0f3F371759, %f25; fma.rn.f32 %f25, %f3, 0f3D93DD98, %f25;\n",
    "    mul.f32 %f26, %f4, 0f3E59B3D0; fma.rn.f32 %f26, %f5, 0f3F371759, %f26; fma.rn.f32 %f26, %f6, 0f3D93DD98, %f26;\n",
    "    mul.f32 %f27, %f26, 0f3ED70A3D;\n",
    "    setp.lt.f32 %p4, %f25, %f26; setp.gt.f32 %p5, %f25, %f27; and.pred %p4, %p4, %p5; setp.lt.f32 %p5, %f22, 0f3D99999A; and.pred %p4, %p4, %p5;\n",
    "    mul.f32 %f28, %f19, 0f3F3851EC; fma.rn.f32 %f28, %f22, 0f3F59999A, %f28; mul.f32 %f29, %f22, 0f3FCCCCCD;\n",
    "    selp.f32 %f30, %f29, %f28, %p4;\n",
    "    sub.f32 %f30, %f30, 0f3D6147AE; mul.f32 %f30, %f30, 0f40E49249; max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000;\n",
    "    ld.param.u64 %rd6, [p_alpha_out]; add.u64 %rd7, %rd6, %rd1; st.global.f32 [%rd7], %f30;\n",
    "CP_EXIT: ret;\n}\n\n",
    ".visible .entry hc_despeckle_alpha_kernel(\n",
    "    .param .u64 p_a_in, .param .u64 p_a_out, .param .u32 p_w, .param .u32 p_h\n",
    ")\n{\n",
    "    .reg .pred %p<6>; .reg .b32 %r<24>; .reg .b64 %rd<8>; .reg .f32 %f<6>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra DS_EXIT;\n",
    "    ld.param.u64 %rd1, [p_a_in]; ld.param.u64 %rd2, [p_a_out];\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd3, %r11; shl.b64 %rd3, %rd3, 2;\n",
    "    add.u64 %rd4, %rd1, %rd3; ld.global.f32 %f1, [%rd4];\n",
    "    add.s32 %r12, %r9, -1; add.s32 %r13, %r10, -1;\n",
    "    mov.u32 %r14, 0; mov.f32 %f2, 0f00000000; mov.s32 %r15, -1;\n",
    "DS_LY: setp.gt.s32 %p4, %r15, 1; @%p4 bra DS_DONE;\n",
    "    add.s32 %r16, %r8, %r15; max.s32 %r16, %r16, 0; min.s32 %r16, %r16, %r13; mov.s32 %r17, -1;\n",
    "DS_LX: setp.gt.s32 %p5, %r17, 1; @%p5 bra DS_NY;\n",
    "    add.s32 %r18, %r4, %r17; max.s32 %r18, %r18, 0; min.s32 %r18, %r18, %r12;\n",
    "    mad.lo.u32 %r19, %r16, %r9, %r18; cvt.u64.u32 %rd5, %r19; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;\n",
    "    ld.global.f32 %f3, [%rd5]; add.f32 %f2, %f2, %f3;\n",
    "    setp.gt.f32 %p4, %f3, 0f3F000000; @%p4 add.u32 %r14, %r14, 1;\n",
    "    add.s32 %r17, %r17, 1; bra DS_LX;\n",
    "DS_NY: add.s32 %r15, %r15, 1; bra DS_LY;\n",
    "DS_DONE:\n",
    "    setp.gt.f32 %p4, %f1, 0f3F000000; setp.le.u32 %p5, %r14, 2; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f1, 0f00000000;\n",
    "    setp.lt.f32 %p4, %f1, 0f3F000000; setp.ge.u32 %p5, %r14, 7; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f1, 0f3F800000;\n",
    "    add.u64 %rd6, %rd2, %rd3; st.global.f32 [%rd6], %f1;\n",
    "DS_EXIT: ret;\n}\n\n",
    ".visible .entry hc_guided_refine_kernel(\n",
    "    .param .u64 p_a_in, .param .u64 p_fg, .param .u64 p_a_out, .param .u32 p_w, .param .u32 p_h\n",
    ")\n{\n",
    "    .reg .pred %p<8>; .reg .b32 %r<28>; .reg .b64 %rd<12>; .reg .f32 %f<56>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra GF_EXIT;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd1, %r11; shl.b64 %rd1, %rd1, 2;\n",
    "    ld.param.u64 %rd2, [p_a_in]; add.u64 %rd3, %rd2, %rd1; ld.global.f32 %f1, [%rd3];\n",
    "    ld.param.u64 %rd4, [p_a_out]; add.u64 %rd5, %rd4, %rd1;\n",
    "    setp.le.f32 %p4, %f1, 0f3BA3D70A; setp.ge.f32 %p5, %f1, 0f3F7EB852; or.pred %p4, %p4, %p5;\n",
    "    @!%p4 bra GF_WORK; st.global.f32 [%rd5], %f1; bra GF_EXIT;\n",
    "GF_WORK:\n",
    "    ld.param.u64 %rd6, [p_fg]; add.s32 %r12, %r9, -1; add.s32 %r13, %r10, -1;\n",
    "    // Accumulate mr,mg,mb,mp, srr,srg,srb,sgg,sgb,sbb, crp,cgp,cbp, cnt\n",
    "    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;\n",
    "    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f00000000;\n",
    "    mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;\n",
    "    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;\n",
    "    mov.s32 %r14, -2;\n",
    "GF_LY: setp.gt.s32 %p6, %r14, 2; @%p6 bra GF_SOLVE;\n",
    "    add.s32 %r15, %r8, %r14; max.s32 %r15, %r15, 0; min.s32 %r15, %r15, %r13; mov.s32 %r16, -2;\n",
    "GF_LX: setp.gt.s32 %p7, %r16, 2; @%p7 bra GF_NY;\n",
    "    add.s32 %r17, %r4, %r16; max.s32 %r17, %r17, 0; min.s32 %r17, %r17, %r12;\n",
    "    mad.lo.u32 %r18, %r15, %r9, %r17; cvt.u64.u32 %rd7, %r18; shl.b64 %rd7, %rd7, 2;\n",
    "    add.u64 %rd8, %rd6, %rd7; ld.global.u32 %r19, [%rd8];\n",
    "    and.b32 %r20, %r19, 255; cvt.rn.f32.u32 %f16, %r20; mul.f32 %f16, %f16, 0f3B808080;\n",
    "    shr.u32 %r20, %r19, 8; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f17, %r20; mul.f32 %f17, %f17, 0f3B808080;\n",
    "    shr.u32 %r20, %r19, 16; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f18, %r20; mul.f32 %f18, %f18, 0f3B808080;\n",
    "    add.u64 %rd8, %rd2, %rd7; ld.global.f32 %f19, [%rd8];\n",
    "    add.f32 %f2, %f2, %f16; add.f32 %f3, %f3, %f17; add.f32 %f4, %f4, %f18; add.f32 %f5, %f5, %f19;\n",
    "    fma.rn.f32 %f6, %f16, %f16, %f6; fma.rn.f32 %f7, %f16, %f17, %f7; fma.rn.f32 %f8, %f16, %f18, %f8;\n",
    "    fma.rn.f32 %f9, %f17, %f17, %f9; fma.rn.f32 %f10, %f17, %f18, %f10; fma.rn.f32 %f11, %f18, %f18, %f11;\n",
    "    fma.rn.f32 %f12, %f16, %f19, %f12; fma.rn.f32 %f13, %f17, %f19, %f13; fma.rn.f32 %f14, %f18, %f19, %f14;\n",
    "    add.f32 %f15, %f15, 0f3F800000; add.s32 %r16, %r16, 1; bra GF_LX;\n",
    "GF_NY: add.s32 %r14, %r14, 1; bra GF_LY;\n",
    "GF_SOLVE:\n",
    "    rcp.rn.f32 %f20, %f15;\n",
    "    mul.f32 %f2, %f2, %f20; mul.f32 %f3, %f3, %f20; mul.f32 %f4, %f4, %f20; mul.f32 %f5, %f5, %f20;\n",
    "    // Symmetric 3x3 covariance + eps=0.0022 (0f3B102DE0)\n",
    "    mul.f32 %f21, %f2, %f2; fma.rn.f32 %f22, %f6, %f20, 0f3B102DE0; sub.f32 %f22, %f22, %f21;\n", // a00
    "    mul.f32 %f21, %f2, %f3; mul.f32 %f23, %f7, %f20; sub.f32 %f23, %f23, %f21;\n",              // a01
    "    mul.f32 %f21, %f2, %f4; mul.f32 %f24, %f8, %f20; sub.f32 %f24, %f24, %f21;\n",              // a02
    "    mul.f32 %f21, %f3, %f3; fma.rn.f32 %f25, %f9, %f20, 0f3B102DE0; sub.f32 %f25, %f25, %f21;\n", // a11
    "    mul.f32 %f21, %f3, %f4; mul.f32 %f26, %f10, %f20; sub.f32 %f26, %f26, %f21;\n",             // a12
    "    mul.f32 %f21, %f4, %f4; fma.rn.f32 %f27, %f11, %f20, 0f3B102DE0; sub.f32 %f27, %f27, %f21;\n", // a22
    "    mul.f32 %f21, %f2, %f5; mul.f32 %f28, %f12, %f20; sub.f32 %f28, %f28, %f21;\n",             // v0
    "    mul.f32 %f21, %f3, %f5; mul.f32 %f29, %f13, %f20; sub.f32 %f29, %f29, %f21;\n",             // v1
    "    mul.f32 %f21, %f4, %f5; mul.f32 %f30, %f14, %f20; sub.f32 %f30, %f30, %f21;\n",             // v2
    "    // Cofactors c00..c22\n",
    "    mul.f32 %f31, %f25, %f27; mul.f32 %f32, %f26, %f26; sub.f32 %f31, %f31, %f32;\n", // c00
    "    mul.f32 %f33, %f24, %f26; mul.f32 %f34, %f23, %f27; sub.f32 %f33, %f33, %f34;\n", // c01 = a02*a12 - a01*a22
    "    mul.f32 %f35, %f23, %f26; mul.f32 %f36, %f24, %f25; sub.f32 %f35, %f35, %f36;\n", // c02 = a01*a12 - a02*a11
    "    mul.f32 %f37, %f22, %f27; mul.f32 %f38, %f24, %f24; sub.f32 %f37, %f37, %f38;\n", // c11
    "    mul.f32 %f39, %f23, %f24; mul.f32 %f40, %f22, %f26; sub.f32 %f39, %f39, %f40;\n", // c12 = a01*a02 - a00*a12
    "    mul.f32 %f41, %f22, %f25; mul.f32 %f42, %f23, %f23; sub.f32 %f41, %f41, %f42;\n", // c22
    "    mul.f32 %f43, %f22, %f31; fma.rn.f32 %f43, %f23, %f33, %f43; fma.rn.f32 %f43, %f24, %f35, %f43;\n", // det
    "    abs.f32 %f44, %f43; setp.lt.f32 %p4, %f44, 0f322BCC77; @%p4 bra GF_KEEP;\n",
    "    rcp.rn.f32 %f45, %f43;\n",
    "    mul.f32 %f46, %f31, %f28; fma.rn.f32 %f46, %f33, %f29, %f46; fma.rn.f32 %f46, %f35, %f30, %f46; mul.f32 %f46, %f46, %f45;\n", // ar
    "    mul.f32 %f47, %f33, %f28; fma.rn.f32 %f47, %f37, %f29, %f47; fma.rn.f32 %f47, %f39, %f30, %f47; mul.f32 %f47, %f47, %f45;\n", // ag
    "    mul.f32 %f48, %f35, %f28; fma.rn.f32 %f48, %f39, %f29, %f48; fma.rn.f32 %f48, %f41, %f30, %f48; mul.f32 %f48, %f48, %f45;\n", // ab
    "    mul.f32 %f49, %f46, %f2; fma.rn.f32 %f49, %f47, %f3, %f49; fma.rn.f32 %f49, %f48, %f4, %f49; sub.f32 %f49, %f5, %f49;\n",     // b_coef
    "    add.u64 %rd8, %rd6, %rd1; ld.global.u32 %r19, [%rd8];\n",
    "    and.b32 %r20, %r19, 255; cvt.rn.f32.u32 %f50, %r20; mul.f32 %f50, %f50, 0f3B808080;\n",
    "    shr.u32 %r20, %r19, 8; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f51, %r20; mul.f32 %f51, %f51, 0f3B808080;\n",
    "    shr.u32 %r20, %r19, 16; and.b32 %r20, %r20, 255; cvt.rn.f32.u32 %f52, %r20; mul.f32 %f52, %f52, 0f3B808080;\n",
    "    fma.rn.f32 %f53, %f46, %f50, %f49; fma.rn.f32 %f53, %f47, %f51, %f53; fma.rn.f32 %f53, %f48, %f52, %f53;\n",
    "    max.f32 %f53, %f53, 0f00000000; min.f32 %f53, %f53, 0f3F800000;\n",
    "    mul.f32 %f53, %f53, 0f3F51EB85; fma.rn.f32 %f53, %f1, 0f3E3851EC, %f53; st.global.f32 [%rd5], %f53; bra GF_EXIT;\n",
    "GF_KEEP: st.global.f32 [%rd5], %f1;\n",
    "GF_EXIT: ret;\n}\n\n",
    ".visible .entry hc_cp_unmix_fg_kernel(\n",
    "    .param .u64 p_fg, .param .u64 p_cp, .param .u64 p_alpha, .param .u64 p_out,\n",
    "    .param .u32 p_w, .param .u32 p_h, .param .f32 p_gr, .param .f32 p_gg, .param .f32 p_gb, .param .f32 p_strength\n",
    ")\n{\n",
    "    .reg .pred %p<6>; .reg .b32 %r<20>; .reg .b64 %rd<12>; .reg .f32 %f<18>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra UX_EXIT;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd1, %r11; shl.b64 %rd1, %rd1, 2;\n",
    "    ld.param.u64 %rd2, [p_fg]; add.u64 %rd3, %rd2, %rd1; ld.global.u32 %r12, [%rd3];\n",
    "    ld.param.u64 %rd4, [p_out]; add.u64 %rd5, %rd4, %rd1;\n",
    "    ld.param.u64 %rd6, [p_alpha]; add.u64 %rd7, %rd6, %rd1; ld.global.f32 %f1, [%rd7];\n",
    "    setp.le.f32 %p4, %f1, 0f3CA3D70A; setp.ge.f32 %p5, %f1, 0f3F75C28F; or.pred %p4, %p4, %p5;\n",
    "    @%p4 bra UX_COPY;\n",
    "    ld.param.u64 %rd8, [p_cp]; add.u64 %rd9, %rd8, %rd1; ld.global.u32 %r13, [%rd9];\n",
    "    ld.param.f32 %f2, [p_gr]; ld.param.f32 %f3, [p_gg]; ld.param.f32 %f4, [p_gb]; ld.param.f32 %f5, [p_strength];\n",
    "    sub.f32 %f6, 0f3F800000, %f1; max.f32 %f7, %f1, 0f3E6147AE; rcp.rn.f32 %f7, %f7;\n",
    "    mul.f32 %f8, %f5, %f6; mul.f32 %f8, %f8, 0f3F6147AE; min.f32 %f8, %f8, 0f3F6B851F; sub.f32 %f9, 0f3F800000, %f8;\n",
    "    // R\n",
    "    and.b32 %r14, %r12, 255; cvt.rn.f32.u32 %f10, %r14; mul.f32 %f10, %f10, 0f3B808080;\n",
    "    and.b32 %r14, %r13, 255; cvt.rn.f32.u32 %f11, %r14; mul.f32 %f11, %f11, 0f3B808080; mul.f32 %f11, %f11, %f2; min.f32 %f11, %f11, 0f3F800000;\n",
    "    mul.f32 %f12, %f11, %f6; sub.f32 %f12, %f10, %f12; mul.f32 %f12, %f12, %f7; max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, 0f3F800000;\n",
    "    mul.f32 %f10, %f10, %f9; fma.rn.f32 %f10, %f12, %f8, %f10; mul.f32 %f10, %f10, 0f437F0000; cvt.rni.u32.f32 %r15, %f10; min.u32 %r15, %r15, 255;\n",
    "    // G\n",
    "    shr.u32 %r14, %r12, 8; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f10, %r14; mul.f32 %f10, %f10, 0f3B808080;\n",
    "    shr.u32 %r14, %r13, 8; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f11, %r14; mul.f32 %f11, %f11, 0f3B808080; mul.f32 %f11, %f11, %f3; min.f32 %f11, %f11, 0f3F800000;\n",
    "    mul.f32 %f12, %f11, %f6; sub.f32 %f12, %f10, %f12; mul.f32 %f12, %f12, %f7; max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, 0f3F800000;\n",
    "    mul.f32 %f10, %f10, %f9; fma.rn.f32 %f10, %f12, %f8, %f10; mul.f32 %f10, %f10, 0f437F0000; cvt.rni.u32.f32 %r16, %f10; min.u32 %r16, %r16, 255;\n",
    "    // B\n",
    "    shr.u32 %r14, %r12, 16; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f10, %r14; mul.f32 %f10, %f10, 0f3B808080;\n",
    "    shr.u32 %r14, %r13, 16; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f11, %r14; mul.f32 %f11, %f11, 0f3B808080; mul.f32 %f11, %f11, %f4; min.f32 %f11, %f11, 0f3F800000;\n",
    "    mul.f32 %f12, %f11, %f6; sub.f32 %f12, %f10, %f12; mul.f32 %f12, %f12, %f7; max.f32 %f12, %f12, 0f00000000; min.f32 %f12, %f12, 0f3F800000;\n",
    "    mul.f32 %f10, %f10, %f9; fma.rn.f32 %f10, %f12, %f8, %f10; mul.f32 %f10, %f10, 0f437F0000; cvt.rni.u32.f32 %r17, %f10; min.u32 %r17, %r17, 255;\n",
    "    shl.b32 %r16, %r16, 8; shl.b32 %r17, %r17, 16; or.b32 %r15, %r15, %r16; or.b32 %r15, %r15, %r17; or.b32 %r15, %r15, 0xFF000000;\n",
    "    st.global.u32 [%rd5], %r15; bra UX_EXIT;\n",
    "UX_COPY: st.global.u32 [%rd5], %r12;\n",
    "UX_EXIT: ret;\n}\n\n",
    ".visible .entry hc_alpha_qp_stats_kernel(\n",
    "    .param .u64 p_alpha, .param .u64 p_fg, .param .u64 p_qp_out, .param .u64 p_stats,\n",
    "    .param .u32 p_w, .param .u32 p_h, .param .u32 p_bw, .param .u32 p_bh, .param .u32 p_bs,\n",
    "    .param .f32 p_fx0, .param .f32 p_fy0, .param .f32 p_fx1, .param .f32 p_fy1, .param .s32 p_bg_qp\n",
    ")\n{\n",
    "    .reg .pred %p<10>; .reg .b32 %r<34>; .reg .b64 %rd<12>; .reg .f32 %f<20>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_bw]; ld.param.u32 %r10, [p_bh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra QP_EXIT;\n",
    "    ld.param.u32 %r11, [p_w]; ld.param.u32 %r12, [p_h]; ld.param.u32 %r13, [p_bs];\n",
    "    mul.lo.u32 %r14, %r4, %r13; add.u32 %r15, %r14, %r13; min.u32 %r15, %r15, %r11;\n",
    "    mul.lo.u32 %r16, %r8, %r13; add.u32 %r17, %r16, %r13; min.u32 %r17, %r17, %r12;\n",
    "    setp.ge.u32 %p4, %r13, 32; selp.u32 %r18, 2, 1, %p4;\n", // step
    "    ld.param.u64 %rd1, [p_alpha]; ld.param.u64 %rd2, [p_fg]; ld.param.u64 %rd4, [p_stats];\n",
    "    mov.f32 %f1, 0f3F800000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.u32 %r19, 0;\n",
    "    mov.u32 %r20, %r16;\n",
    "QP_LY: setp.ge.u32 %p5, %r20, %r17; @%p5 bra QP_EVAL;\n",
    "    mov.u32 %r21, %r14;\n",
    "QP_LX: setp.ge.u32 %p6, %r21, %r15; @%p6 bra QP_NY;\n",
    "    mad.lo.u32 %r22, %r20, %r11, %r21; cvt.u64.u32 %rd3, %r22; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;\n",
    "    ld.global.f32 %f4, [%rd3]; min.f32 %f1, %f1, %f4; max.f32 %f2, %f2, %f4; add.f32 %f3, %f3, %f4; add.u32 %r19, %r19, 1;\n",
    "    add.u32 %r21, %r21, %r18; bra QP_LX;\n",
    "QP_NY: add.u32 %r20, %r20, %r18; bra QP_LY;\n",
    "QP_EVAL:\n",
    "    cvt.rn.f32.u32 %f5, %r19; max.f32 %f5, %f5, 0f3F800000; div.rn.f32 %f6, %f3, %f5;\n", // mean_a
    "    cvt.rn.f32.u32 %f7, %r11; cvt.rn.f32.u32 %f8, %r12;\n",
    "    cvt.rn.f32.u32 %f9, %r14; div.rn.f32 %f9, %f9, %f7; cvt.rn.f32.u32 %f10, %r15; div.rn.f32 %f10, %f10, %f7;\n",
    "    cvt.rn.f32.u32 %f11, %r16; div.rn.f32 %f11, %f11, %f8; cvt.rn.f32.u32 %f12, %r17; div.rn.f32 %f12, %f12, %f8;\n",
    "    ld.param.f32 %f13, [p_fx0]; ld.param.f32 %f14, [p_fy0]; ld.param.f32 %f15, [p_fx1]; ld.param.f32 %f16, [p_fy1];\n",
    "    setp.ge.f32 %p7, %f10, %f13; setp.le.f32 %p8, %f9, %f15; and.pred %p7, %p7, %p8;\n",
    "    setp.ge.f32 %p8, %f12, %f14; and.pred %p7, %p7, %p8; setp.le.f32 %p8, %f11, %f16; and.pred %p7, %p7, %p8;\n",
    "    // stats layout: [0]=bnd, [1]=face, [2]=edge, [3]=body, [4]=bg, [5]=fg_lum_q10, [6]=fg_cnt, [7]=wr_q10, [8]=wg_q10, [9]=wb_q10, [10]=bg_cnt, [11]=sum_qp_plus16\n",
    "    setp.gt.f32 %p8, %f2, 0f3CA3D70A; setp.lt.f32 %p9, %f1, 0f3F7AE148; and.pred %p8, %p8, %p9;\n", // is_edge
    "    @%p8 atom.global.add.u32 %r23, [%rd4+0], 1;\n",
    "    setp.gt.f32 %p9, %f2, 0f3DCCCCCD; and.pred %p7, %p7, %p9;\n", // in_face && max_a > 0.10
    "    @%p7 bra QP_FACE; @%p8 bra QP_EDGE; setp.ge.f32 %p9, %f6, 0f3F733333; @%p9 bra QP_BODY;\n",
    "    ld.param.s32 %r24, [p_bg_qp]; atom.global.add.u32 %r23, [%rd4+16], 1; bra QP_STORE;\n",
    "QP_FACE: mov.s32 %r24, -7; atom.global.add.u32 %r23, [%rd4+4], 1; bra QP_STORE;\n",
    "QP_EDGE: mov.s32 %r24, -6; atom.global.add.u32 %r23, [%rd4+8], 1; bra QP_STORE;\n",
    "QP_BODY: mov.s32 %r24, -4; atom.global.add.u32 %r23, [%rd4+12], 1;\n",
    "QP_STORE:\n",
    "    ld.param.u64 %rd5, [p_qp_out]; mad.lo.u32 %r25, %r8, %r9, %r4; cvt.u64.u32 %rd6, %r25; add.u64 %rd6, %rd5, %rd6;\n",
    "    st.global.s8 [%rd6], %r24;\n",
    "    add.s32 %r26, %r24, 16; atom.global.add.u32 %r23, [%rd4+44], %r26;\n",
    "    // Sample block center for wall color / FG luma stats\n",
    "    add.u32 %r27, %r14, %r15; shr.u32 %r27, %r27, 1; add.u32 %r28, %r16, %r17; shr.u32 %r28, %r28, 1;\n",
    "    mad.lo.u32 %r29, %r28, %r11, %r27; cvt.u64.u32 %rd7, %r29; shl.b64 %rd7, %rd7, 2;\n",
    "    add.u64 %rd8, %rd2, %rd7; ld.global.u32 %r30, [%rd8];\n",
    "    and.b32 %r31, %r30, 255; cvt.rn.f32.u32 %f17, %r31; mul.f32 %f17, %f17, 0f3B808080;\n",
    "    shr.u32 %r31, %r30, 8; and.b32 %r31, %r31, 255; cvt.rn.f32.u32 %f18, %r31; mul.f32 %f18, %f18, 0f3B808080;\n",
    "    shr.u32 %r31, %r30, 16; and.b32 %r31, %r31, 255; cvt.rn.f32.u32 %f19, %r31; mul.f32 %f19, %f19, 0f3B808080;\n",
    "    setp.lt.f32 %p9, %f6, 0f3DA3D70A; @!%p9 bra QP_CHK_FG;\n",
    "    mul.f32 %f17, %f17, 0f44800000; cvt.rni.u32.f32 %r31, %f17; atom.global.add.u32 %r23, [%rd4+28], %r31;\n",
    "    mul.f32 %f18, %f18, 0f44800000; cvt.rni.u32.f32 %r31, %f18; atom.global.add.u32 %r23, [%rd4+32], %r31;\n",
    "    mul.f32 %f19, %f19, 0f44800000; cvt.rni.u32.f32 %r31, %f19; atom.global.add.u32 %r23, [%rd4+36], %r31;\n",
    "    atom.global.add.u32 %r23, [%rd4+40], 1; bra QP_EXIT;\n",
    "QP_CHK_FG:\n",
    "    setp.gt.f32 %p9, %f6, 0f3F59999A; @!%p9 bra QP_EXIT;\n",
    "    mul.f32 %f17, %f17, %f17; mul.f32 %f18, %f18, %f18; mul.f32 %f19, %f19, %f19;\n",
    "    mul.f32 %f17, %f17, 0f3E59B3D0; fma.rn.f32 %f17, %f18, 0f3F371759, %f17; fma.rn.f32 %f17, %f19, 0f3D93DD98, %f17;\n",
    "    mul.f32 %f17, %f17, 0f44800000; cvt.rni.u32.f32 %r31, %f17;\n",
    "    atom.global.add.u32 %r23, [%rd4+20], %r31; atom.global.add.u32 %r23, [%rd4+24], 1;\n",
    "QP_EXIT: ret;\n}\n\n",
    ".visible .entry hc_adaptive_matte_kernel(\n",
    "    .param .u64 p_fg, .param .u64 p_protos, .param .u64 p_alpha_out,\n",
    "    .param .u32 p_w, .param .u32 p_h, .param .u64 p_mot_bits,\n",
    "    .param .f32 p_fx0, .param .f32 p_fy0, .param .f32 p_fx1, .param .f32 p_fy1\n",
    ")\n{\n",
    "    .reg .pred %p<8>; .reg .b32 %r<22>; .reg .b64 %rd<12>; .reg .f32 %f<40>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra AD_EXIT;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd1, %r11; shl.b64 %rd1, %rd1, 2;\n",
    "    ld.param.u64 %rd2, [p_fg]; add.u64 %rd3, %rd2, %rd1; ld.global.u32 %r12, [%rd3];\n",
    "    and.b32 %r13, %r12, 255; cvt.rn.f32.u32 %f1, %r13; mul.f32 %f1, %f1, 0f3B808080;\n",
    "    shr.u32 %r13, %r12, 8; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f2, %r13; mul.f32 %f2, %f2, 0f3B808080;\n",
    "    shr.u32 %r13, %r12, 16; and.b32 %r13, %r13, 255; cvt.rn.f32.u32 %f3, %r13; mul.f32 %f3, %f3, 0f3B808080;\n",
    "    // Lift pixel to S^3\n",
    "    mul.f32 %f4, %f1, %f1; fma.rn.f32 %f4, %f2, %f2, %f4; fma.rn.f32 %f4, %f3, %f3, %f4;\n",
    "    add.f32 %f5, %f4, 0f3F800000; rcp.rn.f32 %f5, %f5;\n",
    "    mul.f32 %f6, %f1, 0f40000000; mul.f32 %f6, %f6, %f5; mul.f32 %f7, %f2, 0f40000000; mul.f32 %f7, %f7, %f5;\n",
    "    mul.f32 %f8, %f3, 0f40000000; mul.f32 %f8, %f8, %f5; sub.f32 %f9, %f4, 0f3F800000; mul.f32 %f9, %f9, %f5;\n",
    "    // Prototypes stored as 16x4 floats (S^3 vectors): [0..12] = BG, [12..16] = FG\n",
    "    ld.param.u64 %rd4, [p_protos];\n",
    "    mov.f32 %f10, 0f40000000; mov.u32 %r14, 0;\n",
    "AD_BG: setp.ge.u32 %p4, %r14, 12; @%p4 bra AD_BG_DONE;\n",
    "    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 4; add.u64 %rd5, %rd4, %rd5;\n",
    "    ld.global.v4.f32 {%f11, %f12, %f13, %f14}, [%rd5];\n",
    "    mul.f32 %f15, %f6, %f11; fma.rn.f32 %f15, %f7, %f12, %f15; fma.rn.f32 %f15, %f8, %f13, %f15; fma.rn.f32 %f15, %f9, %f14, %f15;\n",
    "    sub.f32 %f15, 0f3F800000, %f15; max.f32 %f15, %f15, 0f00000000; min.f32 %f10, %f10, %f15;\n",
    "    add.u32 %r14, %r14, 1; bra AD_BG;\n",
    "AD_BG_DONE: sqrt.rn.f32 %f10, %f10;\n",
    "    mov.f32 %f16, 0f40000000; mov.u32 %r14, 12;\n",
    "AD_FG: setp.ge.u32 %p4, %r14, 16; @%p4 bra AD_FG_DONE;\n",
    "    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 4; add.u64 %rd5, %rd4, %rd5;\n",
    "    ld.global.v4.f32 {%f11, %f12, %f13, %f14}, [%rd5];\n",
    "    mul.f32 %f15, %f6, %f11; fma.rn.f32 %f15, %f7, %f12, %f15; fma.rn.f32 %f15, %f8, %f13, %f15; fma.rn.f32 %f15, %f9, %f14, %f15;\n",
    "    sub.f32 %f15, 0f3F800000, %f15; max.f32 %f15, %f15, 0f00000000; min.f32 %f16, %f16, %f15;\n",
    "    add.u32 %r14, %r14, 1; bra AD_FG;\n",
    "AD_FG_DONE: sqrt.rn.f32 %f16, %f16;\n",
    "    // Background-gated Bayesian S^3 LLR prob + bg_clear -> color_fg\n",
    "    add.f32 %f18, %f10, %f16; add.f32 %f18, %f18, 0f3CF5C28F; div.rn.f32 %f17, %f10, %f18;\n",
    "    max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f3F800000;\n",
    "    sub.f32 %f35, %f10, 0f3D0F5C29; mul.f32 %f35, %f35, 0f41186186;\n",
    "    max.f32 %f35, %f35, 0f00000000; min.f32 %f35, %f35, 0f3F800000;\n",
    "    mul.f32 %f36, %f17, 0f3F266666; fma.rn.f32 %f36, %f35, 0f3EB33333, %f36;\n",
    "    // Head + torso prior\n",
    "    cvt.rn.f32.u32 %f19, %r9; cvt.rn.f32.u32 %f20, %r10;\n",
    "    cvt.rn.f32.u32 %f21, %r4; div.rn.f32 %f21, %f21, %f19; cvt.rn.f32.u32 %f22, %r8; div.rn.f32 %f22, %f22, %f20;\n",
    "    ld.param.f32 %f23, [p_fx0]; ld.param.f32 %f24, [p_fy0]; ld.param.f32 %f25, [p_fx1]; ld.param.f32 %f26, [p_fy1];\n",
    "    add.f32 %f27, %f23, %f25; mul.f32 %f27, %f27, 0f3F000000;\n", // fcx
    "    add.f32 %f28, %f24, %f26; mul.f32 %f28, %f28, 0f3F000000;\n", // fcy
    "    sub.f32 %f29, %f25, %f23; max.f32 %f29, %f29, 0f3E23D70A;\n", // fw
    "    sub.f32 %f30, %f26, %f24; max.f32 %f30, %f30, 0f3E6147AE;\n", // fh
    "    sub.f32 %f31, %f21, %f27; mul.f32 %f32, %f29, 0f3F59999A; div.rn.f32 %f31, %f31, %f32;\n",
    "    sub.f32 %f32, %f22, %f28; mul.f32 %f33, %f30, 0f3F666666; div.rn.f32 %f32, %f32, %f33;\n",
    "    mul.f32 %f31, %f31, %f31; fma.rn.f32 %f31, %f32, %f32, %f31; sqrt.rn.f32 %f31, %f31;\n",
    "    sub.f32 %f31, 0f3FB5C28F, %f31; max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000;\n", // head_p
    "    sub.f32 %f32, %f21, %f27; mul.f32 %f33, %f29, 0f3FD33333; div.rn.f32 %f32, %f32, %f33;\n",
    "    fma.rn.f32 %f33, %f30, 0f3FB9999A, %f28; sub.f32 %f33, %f22, %f33; mul.f32 %f34, %f30, 0f3FF9999A; div.rn.f32 %f33, %f33, %f34;\n",
    "    mul.f32 %f32, %f32, %f32; fma.rn.f32 %f32, %f33, %f33, %f32; sqrt.rn.f32 %f32, %f32;\n",
    "    sub.f32 %f32, 0f3FA147AE, %f32; max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f3F800000;\n", // torso_p
    "    max.f32 %f31, %f31, %f32;\n", // prior
    "    // Skin (gated on d_bg > 0.085 so warm beige walls never trigger skin) + motion\n",
    "    mov.f32 %f32, 0f00000000;\n",
    "    setp.gt.f32 %p4, %f10, 0f3DAE147B;\n",
    "    setp.gt.f32 %p5, %f1, 0f3E8F5C29; and.pred %p4, %p4, %p5;\n",
    "    add.f32 %f33, %f2, 0f3D0F5C29; setp.gt.f32 %p5, %f1, %f33; and.pred %p4, %p4, %p5;\n",
    "    mul.f32 %f33, %f3, 0f3F666666; setp.gt.f32 %p5, %f2, %f33; and.pred %p4, %p4, %p5;\n",
    "    sub.f32 %f38, %f1, %f3; setp.gt.f32 %p5, %f38, 0f3DE147AE; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mul.f32 %f32, %f38, 0f3FCCCCCD; @%p4 max.f32 %f32, %f32, 0f00000000; @%p4 min.f32 %f32, %f32, 0f3E8F5C29;\n",
    "    shl.b32 %r15, %r4, 3; div.u32 %r15, %r15, %r9; min.u32 %r15, %r15, 7;\n",
    "    shl.b32 %r16, %r8, 3; div.u32 %r16, %r16, %r10; min.u32 %r16, %r16, 7;\n",
    "    mad.lo.u32 %r17, %r16, 8, %r15; ld.param.u64 %rd6, [p_mot_bits]; shr.u64 %rd6, %rd6, %r17; and.b64 %rd6, %rd6, 1;\n",
    "    setp.ne.u64 %p6, %rd6, 0; selp.f32 %f33, 0f3E23D70A, 0f00000000, %p6;\n",
    "    fma.rn.f32 %f34, %f31, 0f3F147AE1, 0f3ED70A3D; mul.f32 %f34, %f34, %f36;\n",
    "    mul.f32 %f37, %f31, %f35;\n",
    "    fma.rn.f32 %f34, %f37, 0f3E6147AE, %f34;\n",
    "    fma.rn.f32 %f34, %f32, %f31, %f34;\n",
    "    fma.rn.f32 %f34, %f33, %f37, %f34;\n",
    "    sub.f32 %f34, %f34, 0f3EB851EC; mul.f32 %f34, %f34, 0f4091745D; max.f32 %f34, %f34, 0f00000000; min.f32 %f34, %f34, 0f3F800000;\n",
    "    ld.param.u64 %rd7, [p_alpha_out]; add.u64 %rd8, %rd7, %rd1; st.global.f32 [%rd8], %f34;\n",
    "AD_EXIT: ret;\n}\n\n",
    ".visible .entry hc_temporal_s3_kernel(\n",
    "    .param .u64 p_a_cur, .param .u64 p_a_prev, .param .u64 p_fg_cur, .param .u64 p_fg_prev, .param .u64 p_a_out, .param .u32 p_w, .param .u32 p_h\n",
    ")\n{\n",
    "    .reg .pred %p<10>; .reg .b32 %r<22>; .reg .b64 %rd<16>; .reg .f32 %f<34>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra TM_EXIT;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd1, %r11; shl.b64 %rd1, %rd1, 2;\n",
    "    ld.param.u64 %rd2, [p_a_cur]; add.u64 %rd3, %rd2, %rd1; ld.global.f32 %f1, [%rd3];\n",
    "    ld.param.u64 %rd4, [p_a_prev]; add.u64 %rd5, %rd4, %rd1; ld.global.f32 %f2, [%rd5];\n",
    "    ld.param.u64 %rd6, [p_a_out]; add.u64 %rd7, %rd6, %rd1;\n",
    "    sub.f32 %f3, %f1, %f2; abs.f32 %f3, %f3; setp.lt.f32 %p4, %f3, 0f3C03126F;\n",
    "    @!%p4 bra TM_CHK_BDR; st.global.f32 [%rd7], %f2; bra TM_EXIT;\n",
    "TM_CHK_BDR:\n",
    "    setp.eq.u32 %p5, %r4, 0; setp.eq.u32 %p6, %r8, 0; or.pred %p5, %p5, %p6;\n",
    "    add.s32 %r12, %r9, -1; add.s32 %r13, %r10, -1;\n",
    "    setp.eq.u32 %p6, %r4, %r12; or.pred %p5, %p5, %p6; setp.eq.u32 %p6, %r8, %r13; or.pred %p5, %p5, %p6;\n",
    "    @!%p5 bra TM_WORK; st.global.f32 [%rd7], %f1; bra TM_EXIT;\n",
    "TM_WORK:\n",
    "    ld.param.u64 %rd8, [p_fg_cur]; add.u64 %rd9, %rd8, %rd1; ld.global.u32 %r14, [%rd9];\n",
    "    ld.param.u64 %rd10, [p_fg_prev]; add.u64 %rd11, %rd10, %rd1; ld.global.u32 %r15, [%rd11];\n",
    "    and.b32 %r16, %r14, 255; cvt.rn.f32.u32 %f4, %r16; mul.f32 %f4, %f4, 0f3B808080;\n",
    "    shr.u32 %r16, %r14, 8; and.b32 %r16, %r16, 255; cvt.rn.f32.u32 %f5, %r16; mul.f32 %f5, %f5, 0f3B808080;\n",
    "    shr.u32 %r16, %r14, 16; and.b32 %r16, %r16, 255; cvt.rn.f32.u32 %f6, %r16; mul.f32 %f6, %f6, 0f3B808080;\n",
    "    and.b32 %r16, %r15, 255; cvt.rn.f32.u32 %f7, %r16; mul.f32 %f7, %f7, 0f3B808080;\n",
    "    shr.u32 %r16, %r15, 8; and.b32 %r16, %r16, 255; cvt.rn.f32.u32 %f8, %r16; mul.f32 %f8, %f8, 0f3B808080;\n",
    "    shr.u32 %r16, %r15, 16; and.b32 %r16, %r16, 255; cvt.rn.f32.u32 %f9, %r16; mul.f32 %f9, %f9, 0f3B808080;\n",
    "    mul.f32 %f10, %f4, %f4; fma.rn.f32 %f10, %f5, %f5, %f10; fma.rn.f32 %f10, %f6, %f6, %f10;\n",
    "    add.f32 %f11, %f10, 0f3F800000; rcp.rn.f32 %f11, %f11;\n",
    "    mul.f32 %f12, %f4, 0f40000000; mul.f32 %f12, %f12, %f11; mul.f32 %f13, %f5, 0f40000000; mul.f32 %f13, %f13, %f11;\n",
    "    mul.f32 %f14, %f6, 0f40000000; mul.f32 %f14, %f14, %f11; sub.f32 %f15, %f10, 0f3F800000; mul.f32 %f15, %f15, %f11;\n",
    "    mul.f32 %f16, %f7, %f7; fma.rn.f32 %f16, %f8, %f8, %f16; fma.rn.f32 %f16, %f9, %f9, %f16;\n",
    "    add.f32 %f17, %f16, 0f3F800000; rcp.rn.f32 %f17, %f17;\n",
    "    mul.f32 %f18, %f7, 0f40000000; mul.f32 %f18, %f18, %f17; mul.f32 %f19, %f8, 0f40000000; mul.f32 %f19, %f19, %f17;\n",
    "    mul.f32 %f20, %f9, 0f40000000; mul.f32 %f20, %f20, %f17; sub.f32 %f21, %f16, 0f3F800000; mul.f32 %f21, %f21, %f17;\n",
    "    mul.f32 %f22, %f12, %f18; fma.rn.f32 %f22, %f13, %f19, %f22; fma.rn.f32 %f22, %f14, %f20, %f22; fma.rn.f32 %f22, %f15, %f21, %f22;\n",
    "    setp.gt.f32 %p7, %f22, 0f3F6B851F; @!%p7 bra TM_KEEP;\n",
    "    add.u64 %rd12, %rd3, -4; ld.global.f32 %f23, [%rd12]; ld.global.f32 %f24, [%rd3+4];\n",
    "    cvt.u64.u32 %rd13, %r9; shl.b64 %rd13, %rd13, 2;\n",
    "    sub.u64 %rd14, %rd3, %rd13; ld.global.f32 %f25, [%rd14]; add.u64 %rd15, %rd3, %rd13; ld.global.f32 %f26, [%rd15];\n",
    "    min.f32 %f27, %f1, %f23; min.f32 %f27, %f27, %f24; min.f32 %f27, %f27, %f25; min.f32 %f27, %f27, %f26;\n",
    "    max.f32 %f28, %f1, %f23; max.f32 %f28, %f28, %f24; max.f32 %f28, %f28, %f25; max.f32 %f28, %f28, %f26;\n",
    "    max.f32 %f29, %f2, %f27; min.f32 %f29, %f29, %f28;\n",
    "    setp.gt.f32 %p8, %f22, 0f3F7C28F6; selp.f32 %f30, 0f3F266666, 0f3EB33333, %p8; sub.f32 %f31, 0f3F800000, %f30;\n",
    "    mul.f32 %f32, %f1, %f31; fma.rn.f32 %f32, %f29, %f30, %f32; st.global.f32 [%rd7], %f32; bra TM_EXIT;\n",
    "TM_KEEP: st.global.f32 [%rd7], %f1;\n",
    "TM_EXIT: ret;\n}\n\n",
    ".visible .entry hc_alpha_choke_feather_kernel(\n",
    "    .param .u64 p_a_in, .param .u64 p_a_out, .param .u32 p_w, .param .u32 p_h, .param .f32 p_choke, .param .f32 p_feather\n",
    ")\n{\n",
    "    .reg .pred %p<6>; .reg .b32 %r<22>; .reg .b64 %rd<10>; .reg .f32 %f<22>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra CF_EXIT;\n",
    "    ld.param.u64 %rd1, [p_a_in]; ld.param.u64 %rd2, [p_a_out];\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd3, %r11; shl.b64 %rd3, %rd3, 2;\n",
    "    add.u64 %rd4, %rd1, %rd3; ld.global.f32 %f1, [%rd4];\n",
    "    add.s32 %r12, %r9, -1; add.s32 %r13, %r10, -1;\n",
    "    add.s32 %r14, %r4, -1; max.s32 %r14, %r14, 0; add.s32 %r15, %r4, 1; min.s32 %r15, %r15, %r12;\n",
    "    add.s32 %r16, %r8, -1; max.s32 %r16, %r16, 0; add.s32 %r17, %r8, 1; min.s32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r18, %r8, %r9, %r14; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f2, [%rd5];\n",
    "    mad.lo.u32 %r18, %r8, %r9, %r15; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f3, [%rd5];\n",
    "    mad.lo.u32 %r18, %r16, %r9, %r4; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f4, [%rd5];\n",
    "    mad.lo.u32 %r18, %r17, %r9, %r4; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f5, [%rd5];\n",
    "    mad.lo.u32 %r18, %r16, %r9, %r14; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f16, [%rd5];\n",
    "    mad.lo.u32 %r18, %r16, %r9, %r15; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f17, [%rd5];\n",
    "    mad.lo.u32 %r18, %r17, %r9, %r14; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f18, [%rd5];\n",
    "    mad.lo.u32 %r18, %r17, %r9, %r15; cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; ld.global.f32 %f19, [%rd5];\n",
    "    min.f32 %f6, %f1, %f2; min.f32 %f6, %f6, %f3; min.f32 %f6, %f6, %f4; min.f32 %f6, %f6, %f5;\n",
    "    max.f32 %f7, %f1, %f2; max.f32 %f7, %f7, %f3; max.f32 %f7, %f7, %f4; max.f32 %f7, %f7, %f5;\n",
    "    // 3x3 Gaussian kernel: (4*c + 2*(l+r+u+d) + (ul+ur+dl+dr)) / 16\n",
    "    add.f32 %f8, %f2, %f3; add.f32 %f8, %f8, %f4; add.f32 %f8, %f8, %f5; mul.f32 %f8, %f8, 0f40000000;\n",
    "    fma.rn.f32 %f8, %f1, 0f40800000, %f8;\n",
    "    add.f32 %f20, %f16, %f17; add.f32 %f20, %f20, %f18; add.f32 %f20, %f20, %f19; add.f32 %f8, %f8, %f20;\n",
    "    mul.f32 %f8, %f8, 0f3D800000;\n",
    "    ld.param.f32 %f9, [p_choke]; setp.ge.f32 %p4, %f9, 0f00000000;\n",
    "    selp.f32 %f10, %f6, %f7, %p4; abs.f32 %f11, %f9; min.f32 %f11, %f11, 0f3F800000; sub.f32 %f12, 0f3F800000, %f11;\n",
    "    mul.f32 %f13, %f1, %f12; fma.rn.f32 %f13, %f10, %f11, %f13;\n",
    "    ld.param.f32 %f14, [p_feather]; mul.f32 %f14, %f14, 0f3F3851EC; sub.f32 %f15, 0f3F800000, %f14;\n",
    "    mul.f32 %f13, %f13, %f15; fma.rn.f32 %f13, %f8, %f14, %f13;\n",
    "    max.f32 %f13, %f13, 0f00000000; min.f32 %f13, %f13, 0f3F800000;\n",
    "    add.u64 %rd6, %rd2, %rd3; st.global.f32 [%rd6], %f13;\n",
    "CF_EXIT: ret;\n}\n\n",
    ".visible .entry hc_box_blur_h_kernel(\n",
    "    .param .u64 p_src, .param .u64 p_dst, .param .u32 p_w, .param .u32 p_h, .param .s32 p_rad\n",
    ")\n{\n",
    "    // 4-tile parallel O(1)-per-pixel sliding-window horizontal blur (%ctaid.y = tile 0..3)\n",
    "    .reg .pred %p<5>; .reg .b32 %r<30>; .reg .b64 %rd<8>; .reg .f32 %f<4>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r8, %r1, %r2, %r3;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h]; ld.param.s32 %r11, [p_rad];\n",
    "    setp.ge.u32 %p1, %r8, %r10; @%p1 bra BH_EXIT;\n",
    "    mov.u32 %r26, %ctaid.y;\n",
    "    add.u32 %r27, %r9, 3; shr.u32 %r27, %r27, 2; mul.lo.u32 %r4, %r26, %r27; add.u32 %r28, %r4, %r27; min.u32 %r28, %r28, %r9;\n",
    "    setp.ge.u32 %p4, %r4, %r28; @%p4 bra BH_EXIT;\n",
    "    ld.param.u64 %rd1, [p_src]; ld.param.u64 %rd2, [p_dst];\n",
    "    mul.lo.u32 %r12, %r8, %r9; cvt.u64.u32 %rd3, %r12; shl.b64 %rd3, %rd3, 2; add.u64 %rd1, %rd1, %rd3; add.u64 %rd2, %rd2, %rd3;\n",
    "    add.s32 %r13, %r9, -1; shl.b32 %r14, %r11, 1; add.u32 %r14, %r14, 1; cvt.rn.f32.u32 %f1, %r14; rcp.rn.f32 %f1, %f1;\n",
    "    mov.u32 %r15, 0; mov.u32 %r16, 0; mov.u32 %r17, 0; sub.s32 %r18, %r4, %r11; add.s32 %r29, %r4, %r11;\n",
    "BH_INIT: setp.gt.s32 %p2, %r18, %r29; @%p2 bra BH_SLIDE;\n",
    "    max.s32 %r19, %r18, 0; min.s32 %r19, %r19, %r13; cvt.u64.s32 %rd4, %r19; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd1, %rd4;\n",
    "    ld.global.u32 %r20, [%rd5];\n",
    "    and.b32 %r21, %r20, 255; add.u32 %r15, %r15, %r21;\n",
    "    shr.u32 %r21, %r20, 8; and.b32 %r21, %r21, 255; add.u32 %r16, %r16, %r21;\n",
    "    shr.u32 %r21, %r20, 16; and.b32 %r21, %r21, 255; add.u32 %r17, %r17, %r21;\n",
    "    add.s32 %r18, %r18, 1; bra BH_INIT;\n",
    "BH_SLIDE: setp.ge.u32 %p3, %r4, %r28; @%p3 bra BH_EXIT;\n",
    "    cvt.rn.f32.u32 %f2, %r15; mul.f32 %f2, %f2, %f1; cvt.rni.u32.f32 %r22, %f2;\n",
    "    cvt.rn.f32.u32 %f2, %r16; mul.f32 %f2, %f2, %f1; cvt.rni.u32.f32 %r23, %f2; shl.b32 %r23, %r23, 8;\n",
    "    cvt.rn.f32.u32 %f2, %r17; mul.f32 %f2, %f2, %f1; cvt.rni.u32.f32 %r24, %f2; shl.b32 %r24, %r24, 16;\n",
    "    or.b32 %r22, %r22, %r23; or.b32 %r22, %r22, %r24; or.b32 %r22, %r22, 0xFF000000;\n",
    "    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd2, %rd4; st.global.u32 [%rd5], %r22;\n",
    "    // Add x + r + 1, subtract x - r\n",
    "    add.s32 %r19, %r4, %r11; add.s32 %r19, %r19, 1; min.s32 %r19, %r19, %r13; cvt.u64.s32 %rd4, %r19; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd1, %rd4; ld.global.u32 %r20, [%rd5];\n",
    "    and.b32 %r21, %r20, 255; add.u32 %r15, %r15, %r21; shr.u32 %r21, %r20, 8; and.b32 %r21, %r21, 255; add.u32 %r16, %r16, %r21; shr.u32 %r21, %r20, 16; and.b32 %r21, %r21, 255; add.u32 %r17, %r17, %r21;\n",
    "    sub.s32 %r19, %r4, %r11; max.s32 %r19, %r19, 0; cvt.u64.s32 %rd4, %r19; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd1, %rd4; ld.global.u32 %r20, [%rd5];\n",
    "    and.b32 %r21, %r20, 255; sub.u32 %r15, %r15, %r21; shr.u32 %r21, %r20, 8; and.b32 %r21, %r21, 255; sub.u32 %r16, %r16, %r21; shr.u32 %r21, %r20, 16; and.b32 %r21, %r21, 255; sub.u32 %r17, %r17, %r21;\n",
    "    add.u32 %r4, %r4, 1; bra BH_SLIDE;\n",
    "BH_EXIT: ret;\n}\n\n",
    ".visible .entry hc_box_blur_v_kernel(\n",
    "    .param .u64 p_src, .param .u64 p_dst, .param .u32 p_w, .param .u32 p_h, .param .s32 p_rad\n",
    ")\n{\n",
    "    // 4-tile parallel O(1)-per-pixel sliding-window vertical blur (%ctaid.y = tile 0..3)\n",
    "    .reg .pred %p<5>; .reg .b32 %r<30>; .reg .b64 %rd<8>; .reg .f32 %f<4>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h]; ld.param.s32 %r11, [p_rad];\n",
    "    setp.ge.u32 %p1, %r4, %r9; @%p1 bra BV_EXIT;\n",
    "    mov.u32 %r26, %ctaid.y;\n",
    "    add.u32 %r27, %r10, 3; shr.u32 %r27, %r27, 2; mul.lo.u32 %r8, %r26, %r27; add.u32 %r28, %r8, %r27; min.u32 %r28, %r28, %r10;\n",
    "    setp.ge.u32 %p4, %r8, %r28; @%p4 bra BV_EXIT;\n",
    "    ld.param.u64 %rd1, [p_src]; ld.param.u64 %rd2, [p_dst];\n",
    "    cvt.u64.u32 %rd3, %r4; shl.b64 %rd3, %rd3, 2; add.u64 %rd1, %rd1, %rd3; add.u64 %rd2, %rd2, %rd3;\n",
    "    cvt.u64.u32 %rd6, %r9; shl.b64 %rd6, %rd6, 2;\n", // row stride bytes
    "    add.s32 %r13, %r10, -1; shl.b32 %r14, %r11, 1; add.u32 %r14, %r14, 1; cvt.rn.f32.u32 %f1, %r14; rcp.rn.f32 %f1, %f1;\n",
    "    mov.u32 %r15, 0; mov.u32 %r16, 0; mov.u32 %r17, 0; sub.s32 %r18, %r8, %r11; add.s32 %r29, %r8, %r11;\n",
    "BV_INIT: setp.gt.s32 %p2, %r18, %r29; @%p2 bra BV_SLIDE;\n",
    "    max.s32 %r19, %r18, 0; min.s32 %r19, %r19, %r13; cvt.u64.s32 %rd4, %r19; mul.lo.u64 %rd4, %rd4, %rd6; add.u64 %rd5, %rd1, %rd4;\n",
    "    ld.global.u32 %r20, [%rd5];\n",
    "    and.b32 %r21, %r20, 255; add.u32 %r15, %r15, %r21;\n",
    "    shr.u32 %r21, %r20, 8; and.b32 %r21, %r21, 255; add.u32 %r16, %r16, %r21;\n",
    "    shr.u32 %r21, %r20, 16; and.b32 %r21, %r21, 255; add.u32 %r17, %r17, %r21;\n",
    "    add.s32 %r18, %r18, 1; bra BV_INIT;\n",
    "BV_SLIDE: setp.ge.u32 %p3, %r8, %r28; @%p3 bra BV_EXIT;\n",
    "    cvt.rn.f32.u32 %f2, %r15; mul.f32 %f2, %f2, %f1; cvt.rni.u32.f32 %r22, %f2;\n",
    "    cvt.rn.f32.u32 %f2, %r16; mul.f32 %f2, %f2, %f1; cvt.rni.u32.f32 %r23, %f2; shl.b32 %r23, %r23, 8;\n",
    "    cvt.rn.f32.u32 %f2, %r17; mul.f32 %f2, %f2, %f1; cvt.rni.u32.f32 %r24, %f2; shl.b32 %r24, %r24, 16;\n",
    "    or.b32 %r22, %r22, %r23; or.b32 %r22, %r22, %r24; or.b32 %r22, %r22, 0xFF000000;\n",
    "    cvt.u64.u32 %rd4, %r8; mul.lo.u64 %rd4, %rd4, %rd6; add.u64 %rd5, %rd2, %rd4; st.global.u32 [%rd5], %r22;\n",
    "    // Add y + r + 1, subtract y - r\n",
    "    add.s32 %r19, %r8, %r11; add.s32 %r19, %r19, 1; min.s32 %r19, %r19, %r13; cvt.u64.s32 %rd4, %r19; mul.lo.u64 %rd4, %rd4, %rd6; add.u64 %rd5, %rd1, %rd4; ld.global.u32 %r20, [%rd5];\n",
    "    and.b32 %r21, %r20, 255; add.u32 %r15, %r15, %r21; shr.u32 %r21, %r20, 8; and.b32 %r21, %r21, 255; add.u32 %r16, %r16, %r21; shr.u32 %r21, %r20, 16; and.b32 %r21, %r21, 255; add.u32 %r17, %r17, %r21;\n",
    "    sub.s32 %r19, %r8, %r11; max.s32 %r19, %r19, 0; cvt.u64.s32 %rd4, %r19; mul.lo.u64 %rd4, %rd4, %rd6; add.u64 %rd5, %rd1, %rd4; ld.global.u32 %r20, [%rd5];\n",
    "    and.b32 %r21, %r20, 255; sub.u32 %r15, %r15, %r21; shr.u32 %r21, %r20, 8; and.b32 %r21, %r21, 255; sub.u32 %r16, %r16, %r21; shr.u32 %r21, %r20, 16; and.b32 %r21, %r21, 255; sub.u32 %r17, %r17, %r21;\n",
    "    add.u32 %r8, %r8, 1; bra BV_SLIDE;\n",
    "BV_EXIT: ret;\n}\n\0"
);

pub struct CudaCutoutCompositor {
    rt: CudaMiniRuntime,
    stream: usize,
    module: usize,
    fn_comp: usize,
    aux_module: usize,
    fn_cp_s3: usize,
    fn_despeckle: usize,
    fn_guided: usize,
    fn_unmix: usize,
    fn_temporal: usize,
    fn_choke: usize,
    fn_qp_stats: usize,
    fn_adaptive: usize,
    fn_blur_h: usize,
    fn_blur_v: usize,
    h_fg_pinned: *mut u8,
    h_alpha_pinned: *mut f32,
    h_bgra_pinned: *mut u8,
    h_yuv_pinned: *mut u8,
    h_qp_pinned: *mut i8,
    h_stats_pinned: *mut u32,
    qp_cap: usize,
    d_fg: u64,
    d_fg_clean: u64,
    d_fg_prev: u64,
    d_cp: u64,
    d_alpha: u64,
    d_alpha_tmp: u64,
    d_alpha_prev: u64,
    d_bg0: u64,
    d_wrap: u64,
    d_wrap_wide: u64,
    d_bg2: u64,
    d_bg_tmp: u64,
    d_qp_map: u64,
    d_stats: u64,
    d_protos: u64,
    d_out_yuv: u64,
    d_out_bgra: u64,
    pub width: usize,
    pub height: usize,
    yuv_bytes: usize,
    pub is_p010: bool,
    pub static_bg_uploaded: bool,
    pub has_clean_plate_gpu: bool,
    has_prev_gpu: bool,
    has_matte_current: bool,
}

unsafe impl Send for CudaCutoutCompositor {}

impl CudaCutoutCompositor {
    pub fn try_new(w: usize, h: usize, is_p010: bool) -> Result<Self, String> {
        if w < 2 || h < 2 || (w & 1) != 0 || (h & 1) != 0 || w > 16384 || h > 16384 {
            return Err(format!("invalid CUDA compositor dims {w}x{h} (must be even 2..=16384)"));
        }
        let rt = CudaMiniRuntime::new()?;
        let stream = rt.create_stream().unwrap_or(0);
        let px = w * h;
        let rgba_b = px * 4;
        let qp_cap = w.div_ceil(16) * h.div_ceil(16);
        let yuv_bytes = if is_p010 { px * 3 } else { px + w * (h / 2) };

        // Construct Self with zero/null handles first so Drop cleans up EVERY partial allocation on any `?` error!
        let mut s = Self {
            rt, stream, module: 0, fn_comp: 0, aux_module: 0,
            fn_cp_s3: 0, fn_despeckle: 0, fn_guided: 0, fn_unmix: 0, fn_temporal: 0,
            fn_choke: 0, fn_qp_stats: 0, fn_adaptive: 0, fn_blur_h: 0, fn_blur_v: 0,
            h_fg_pinned: std::ptr::null_mut(), h_alpha_pinned: std::ptr::null_mut(),
            h_bgra_pinned: std::ptr::null_mut(), h_yuv_pinned: std::ptr::null_mut(),
            h_qp_pinned: std::ptr::null_mut(), h_stats_pinned: std::ptr::null_mut(),
            qp_cap,
            d_fg: 0, d_fg_clean: 0, d_fg_prev: 0, d_cp: 0,
            d_alpha: 0, d_alpha_tmp: 0, d_alpha_prev: 0,
            d_bg0: 0, d_wrap: 0, d_wrap_wide: 0, d_bg2: 0, d_bg_tmp: 0,
            d_qp_map: 0, d_stats: 0, d_protos: 0, d_out_yuv: 0, d_out_bgra: 0,
            width: w, height: h, yuv_bytes, is_p010,
            static_bg_uploaded: false, has_clean_plate_gpu: false,
            has_prev_gpu: false, has_matte_current: false,
        };

        s.module = s.rt.load_ptx_module(HC_CUTOUT_COMP_PTX.as_bytes())?;
        s.fn_comp = s.rt.get_fn(s.module, b"hc_cutout_comp_kernel\0")?;
        s.aux_module = s.rt.load_ptx_module(HC_CUTOUT_GPU_AUX_PTX.as_bytes())?;
        s.fn_cp_s3 = s.rt.get_fn(s.aux_module, b"hc_clean_plate_s3_kernel\0")?;
        s.fn_despeckle = s.rt.get_fn(s.aux_module, b"hc_despeckle_alpha_kernel\0")?;
        s.fn_guided = s.rt.get_fn(s.aux_module, b"hc_guided_refine_kernel\0")?;
        s.fn_unmix = s.rt.get_fn(s.aux_module, b"hc_cp_unmix_fg_kernel\0")?;
        s.fn_temporal = s.rt.get_fn(s.aux_module, b"hc_temporal_s3_kernel\0")?;
        s.fn_choke = s.rt.get_fn(s.aux_module, b"hc_alpha_choke_feather_kernel\0")?;
        s.fn_qp_stats = s.rt.get_fn(s.aux_module, b"hc_alpha_qp_stats_kernel\0")?;
        s.fn_adaptive = s.rt.get_fn(s.aux_module, b"hc_adaptive_matte_kernel\0")?;
        s.fn_blur_h = s.rt.get_fn(s.aux_module, b"hc_box_blur_h_kernel\0")?;
        s.fn_blur_v = s.rt.get_fn(s.aux_module, b"hc_box_blur_v_kernel\0")?;

        s.h_fg_pinned = s.rt.alloc_pinned_host(rgba_b).unwrap_or(std::ptr::null_mut());
        s.h_alpha_pinned = s.rt.alloc_pinned_host(px * 4).unwrap_or(std::ptr::null_mut()) as *mut f32;
        s.h_bgra_pinned = s.rt.alloc_pinned_host(rgba_b).unwrap_or(std::ptr::null_mut());
        s.h_yuv_pinned = s.rt.alloc_pinned_host(yuv_bytes).unwrap_or(std::ptr::null_mut());
        s.h_qp_pinned = s.rt.alloc_pinned_host(qp_cap.max(16)).unwrap_or(std::ptr::null_mut()) as *mut i8;
        s.h_stats_pinned = s.rt.alloc_pinned_host(12 * 4).unwrap_or(std::ptr::null_mut()) as *mut u32;

        s.d_fg = s.rt.alloc_u64(rgba_b)?;
        s.d_fg_clean = s.rt.alloc_u64(rgba_b)?;
        s.d_fg_prev = s.rt.alloc_u64(rgba_b)?;
        s.d_cp = s.rt.alloc_u64(rgba_b)?;
        s.d_alpha = s.rt.alloc_u64(px * 4)?;
        s.d_alpha_tmp = s.rt.alloc_u64(px * 4)?;
        s.d_alpha_prev = s.rt.alloc_u64(px * 4)?;
        s.d_bg0 = s.rt.alloc_u64(rgba_b)?;
        s.d_wrap = s.rt.alloc_u64(rgba_b)?;
        s.d_wrap_wide = s.rt.alloc_u64(rgba_b)?;
        s.d_bg2 = s.rt.alloc_u64(rgba_b)?;
        s.d_bg_tmp = s.rt.alloc_u64(rgba_b)?;
        s.d_qp_map = s.rt.alloc_u64(qp_cap.max(16))?;
        s.d_stats = s.rt.alloc_u64(12 * 4)?;
        s.d_protos = s.rt.alloc_u64(16 * 16)?;
        s.d_out_yuv = s.rt.alloc_u64(yuv_bytes)?;
        s.d_out_bgra = s.rt.alloc_u64(rgba_b)?;
        Ok(s)
    }

    #[inline]
    fn sync_stream(&self) -> Result<(), String> {
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)
        } else {
            self.rt.sync()
        }
    }

    #[inline]
    fn upload_fg_staged(&self, fg_rgba: &[u8]) -> Result<(), String> {
        let need = self.width * self.height * 4;
        if fg_rgba.len() < need {
            return Err("fg buffer too small".to_string());
        }
        if !self.h_fg_pinned.is_null() && self.stream != 0 {
            self.sync_stream()?;
            unsafe {
                // SAFETY: `self.h_fg_pinned` is allocated for `need` bytes; stream was synchronized immediately above.
                std::ptr::copy_nonoverlapping(fg_rgba.as_ptr(), self.h_fg_pinned, need);
                let pinned_slice = std::slice::from_raw_parts(self.h_fg_pinned, need);
                self.rt.htod_async(self.d_fg, pinned_slice, self.stream)
            }
        } else {
            // SAFETY: `fg_rgba` stays live until `self.sync_stream()` completes immediately below.
            unsafe { self.rt.htod_async(self.d_fg, &fg_rgba[..need], self.stream)?; }
            self.sync_stream()
        }
    }

    pub fn upload_bg_layers_wide(
        &mut self,
        bg_l0_rgba: &[u8],
        bg_wrap_tight: &[u8],
        bg_wrap_wide: &[u8],
        bg_l2_opt: Option<&[u8]>,
    ) -> Result<(), String> {
        let need = self.width * self.height * 4;
        if bg_l0_rgba.len() < need || bg_wrap_tight.len() < need || bg_wrap_wide.len() < need {
            return Err("bg layer buffer too small".to_string());
        }
        // SAFETY: All source slices stay live until `self.sync_stream()` completes below.
        unsafe {
            self.rt.htod_async(self.d_bg0, &bg_l0_rgba[..need], self.stream)?;
            self.rt.htod_async(self.d_wrap, &bg_wrap_tight[..need], self.stream)?;
            self.rt.htod_async(self.d_wrap_wide, &bg_wrap_wide[..need], self.stream)?;
            if let Some(l2) = bg_l2_opt {
                if l2.len() >= need {
                    self.rt.htod_async(self.d_bg2, &l2[..need], self.stream)?;
                }
            }
        }
        self.sync_stream()?;
        self.static_bg_uploaded = true;
        Ok(())
    }

    pub fn upload_bg_layers(
        &mut self,
        bg_l0_rgba: &[u8],
        bg_wrap_rgba: &[u8],
        bg_l2_opt: Option<&[u8]>,
    ) -> Result<(), String> {
        self.upload_bg_layers_wide(bg_l0_rgba, bg_wrap_rgba, bg_wrap_rgba, bg_l2_opt)
    }

    pub fn upload_clean_plate(&mut self, cp_rgba: &[u8]) -> Result<(), String> {
        let need = self.width * self.height * 4;
        if cp_rgba.len() < need {
            return Err("clean plate buffer too small".to_string());
        }
        // SAFETY: `cp_rgba` stays live until `self.sync_stream()` completes immediately below.
        unsafe { self.rt.htod_async(self.d_cp, &cp_rgba[..need], self.stream)?; }
        self.sync_stream()?;
        self.has_clean_plate_gpu = true;
        self.has_prev_gpu = false;
        self.has_matte_current = false;
        Ok(())
    }

    /// Runs GPU alpha choke/feather in VRAM on `d_alpha`.
    pub fn apply_alpha_choke_feather_gpu(&mut self, choke: f32, feather: f32) -> Result<(), String> {
        if choke.abs() < 0.01 && feather < 0.01 {
            return Ok(());
        }
        let mut w_u = self.width as u32;
        let mut h_u = self.height as u32;
        let (mut p_in, mut p_out) = (self.d_alpha, self.d_alpha_tmp);
        let mut ch = choke.clamp(-1.0, 1.0);
        let mut fe = feather.clamp(0.0, 1.0);
        let mut params: [*mut c_void; 6] = [
            &mut p_in as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut fe as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_choke, [w_u.div_ceil(16), h_u.div_ceil(16), 1], [16, 16, 1], 0, self.stream, &mut params)?;
        }
        std::mem::swap(&mut self.d_alpha, &mut self.d_alpha_tmp);
        Ok(())
    }

    /// Uploads raw dynamic video BG once to VRAM and runs O(1)-per-pixel sliding-window GPU
    /// separable blur for bokeh, tight wrap (r=4), and wide atmospheric wrap (r=10) in VRAM.
    pub fn upload_and_blur_video_bg_gpu(
        &mut self,
        raw_bg_rgba: &[u8],
        bokeh_radius: u32,
    ) -> Result<(), String> {
        let need = self.width * self.height * 4;
        if raw_bg_rgba.len() < need {
            return Err("video bg buffer too small".to_string());
        }
        let mut w_u = self.width as u32;
        let mut h_u = self.height as u32;
        let grid_h = [h_u.div_ceil(16), 4, 1];
        let grid_v = [w_u.div_ceil(16), 4, 1];
        let block = [16, 1, 1];
        let stream = self.stream;
        let mut launch_blur = |src: u64, dst: u64, tmp: u64, rad: i32| -> Result<(), String> {
            let (mut s0, mut dt, mut d0, mut r0) = (src, tmp, dst, rad);
            let mut ph: [*mut c_void; 5] = [
                &mut s0 as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
                &mut r0 as *mut _ as *mut c_void,
            ];
            let mut pv: [*mut c_void; 5] = [
                &mut dt as *mut _ as *mut c_void, &mut d0 as *mut _ as *mut c_void,
                &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
                &mut r0 as *mut _ as *mut c_void,
            ];
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_blur_h, grid_h, block, 0, stream, &mut ph)?;
                self.rt.launch_kernel_on_stream(self.fn_blur_v, grid_v, block, 0, stream, &mut pv)?;
            }
            Ok(())
        };

        // SAFETY: `raw_bg_rgba` stays live until `self.sync_stream()` completes immediately below.
        unsafe { self.rt.htod_async(self.d_bg0, &raw_bg_rgba[..need], self.stream)?; }
        // Synchronize upload before caller recycles/drops `raw_bg_rgba`, and scale wrap radii by resolution.
        self.sync_stream()?;
        let rad_scale = ((self.width.min(self.height) as f32) / 1080.0).clamp(0.4, 2.5);
        let tight_r = (4.0 * rad_scale).round().clamp(2.0, 12.0) as i32;
        let wide_r = (10.0 * rad_scale).round().clamp(5.0, 24.0) as i32;
        if bokeh_radius > 0 {
            let b_r = ((bokeh_radius as f32) * rad_scale).round().clamp(1.0, 20.0) as i32;
            launch_blur(self.d_bg0, self.d_bg0, self.d_bg_tmp, b_r)?;
        }
        launch_blur(self.d_bg0, self.d_wrap, self.d_bg_tmp, tight_r)?;
        launch_blur(self.d_wrap, self.d_wrap_wide, self.d_bg_tmp, wide_r)?;
        Ok(())
    }

    /// v1.4 GPU-resident Clean-Plate pipeline: exposure/WB-compensated S^3 -> despeckle ->
    /// 3-channel RGB Color Guided Filter -> S^3 temporal lock -> optional choke/feather ->
    /// optional pixel-exact clean-plate foreground unmixing into `d_fg_clean`.
    /// Returns `true` when `d_fg_clean` was populated.
    pub fn compute_clean_plate_matte_gpu_v14(
        &mut self,
        fg_rgba: &[u8],
        gain: [f32; 3],
        wall_spill_strength: f32,
        choke: f32,
        feather: f32,
        out_alpha_host: Option<&mut [f32]>,
    ) -> Result<bool, String> {
        if !self.has_clean_plate_gpu {
            return Err("clean plate not uploaded to GPU".to_string());
        }
        let px = self.width * self.height;
        if self.has_matte_current {
            std::mem::swap(&mut self.d_fg, &mut self.d_fg_prev);
            std::mem::swap(&mut self.d_alpha, &mut self.d_alpha_prev);
            self.has_prev_gpu = true;
        }
        self.upload_fg_staged(fg_rgba)?;

        let mut w_u = self.width as u32;
        let mut h_u = self.height as u32;
        let grid = [w_u.div_ceil(16), h_u.div_ceil(16), 1];
        let block = [16, 16, 1];
        let (mut p_fg, mut p_cp) = (self.d_fg, self.d_cp);
        let (mut p_a, mut p_at) = (self.d_alpha, self.d_alpha_tmp);
        let (mut gr, mut gg, mut gb) = (gain[0].clamp(0.75, 1.35), gain[1].clamp(0.75, 1.35), gain[2].clamp(0.75, 1.35));

        let mut c_p: [*mut c_void; 8] = [
            &mut p_fg as *mut _ as *mut c_void, &mut p_cp as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void, &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void, &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void, &mut gb as *mut _ as *mut c_void,
        ];
        let mut d_p: [*mut c_void; 4] = [
            &mut p_a as *mut _ as *mut c_void, &mut p_at as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
        ];
        let mut g_p: [*mut c_void; 5] = [
            &mut p_at as *mut _ as *mut c_void, &mut p_fg as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void, &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_cp_s3, grid, block, 0, self.stream, &mut c_p)?;
            self.rt.launch_kernel_on_stream(self.fn_despeckle, grid, block, 0, self.stream, &mut d_p)?;
            self.rt.launch_kernel_on_stream(self.fn_guided, grid, block, 0, self.stream, &mut g_p)?;
        }
        if self.has_prev_gpu {
            let (mut p_ap, mut p_fp) = (self.d_alpha_prev, self.d_fg_prev);
            let mut t_p: [*mut c_void; 7] = [
                &mut p_a as *mut _ as *mut c_void, &mut p_ap as *mut _ as *mut c_void,
                &mut p_fg as *mut _ as *mut c_void, &mut p_fp as *mut _ as *mut c_void,
                &mut p_at as *mut _ as *mut c_void, &mut w_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_temporal, grid, block, 0, self.stream, &mut t_p)?;
            }
            std::mem::swap(&mut self.d_alpha, &mut self.d_alpha_tmp);
        }
        if choke.abs() >= 0.01 || feather >= 0.01 {
            self.apply_alpha_choke_feather_gpu(choke, feather)?;
        }

        let used_unmix = wall_spill_strength > 0.01;
        if used_unmix {
            let mut p_a_cur = self.d_alpha;
            let mut p_out_fg = self.d_fg_clean;
            let mut st = wall_spill_strength.clamp(0.0, 1.0);
            let mut u_p: [*mut c_void; 10] = [
                &mut p_fg as *mut _ as *mut c_void, &mut p_cp as *mut _ as *mut c_void,
                &mut p_a_cur as *mut _ as *mut c_void, &mut p_out_fg as *mut _ as *mut c_void,
                &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
                &mut gr as *mut _ as *mut c_void, &mut gg as *mut _ as *mut c_void,
                &mut gb as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void,
            ];
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_unmix, grid, block, 0, self.stream, &mut u_p)?;
            }
        }
        self.has_matte_current = true;
        if let Some(dst) = out_alpha_host {
            if dst.len() >= px {
                // SAFETY: `dst` has at least `px` `f32` elements (`px * 4` valid writable bytes) synced below.
                let dst_bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, px * 4) };
                // SAFETY: `dst_bytes` stays live until `self.sync_stream()` completes immediately below.
                unsafe { self.rt.dtoh_async(dst_bytes, self.d_alpha, self.stream)?; }
                self.sync_stream()?;
            }
        }
        Ok(used_unmix)
    }

    /// Backwards-compatible wrapper with unit gain & zero extra unmix.
    pub fn compute_clean_plate_matte_gpu(
        &mut self,
        fg_rgba: &[u8],
        out_alpha_host: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let _ = self.compute_clean_plate_matte_gpu_v14(fg_rgba, [1.0, 1.0, 1.0], 0.0, 0.0, 0.0, out_alpha_host)?;
        Ok(())
    }

    /// 100% GPU Tier-3 Multi-Cluster GrabCut-style `S^3` adaptive matte.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_adaptive_matte_gpu(
        &mut self,
        fg_rgba: &[u8],
        bg_protos: &[[f32; 3]; 12],
        fg_protos: &[[f32; 3]; 4],
        face: [f32; 4],
        motion_bits: u64,
        choke: f32,
        feather: f32,
    ) -> Result<(), String> {
        if self.has_matte_current {
            std::mem::swap(&mut self.d_fg, &mut self.d_fg_prev);
            std::mem::swap(&mut self.d_alpha, &mut self.d_alpha_prev);
            self.has_prev_gpu = true;
        }
        self.upload_fg_staged(fg_rgba)?;
        let mut s3_protos = [[0.0f32; 4]; 16];
        for k in 0..12 { s3_protos[k] = stackc::hf_hypertsr_v2::lift_rgb_to_s3(bg_protos[k]); }
        for m in 0..4 { s3_protos[12 + m] = stackc::hf_hypertsr_v2::lift_rgb_to_s3(fg_protos[m]); }
        // SAFETY: `s3_protos` is a 256-byte (`16 * 16`) initialized stack array copied synchronously via `htod_slice`.
        let pb: &[u8] = unsafe { std::slice::from_raw_parts(s3_protos.as_ptr() as *const u8, 16 * 16) };
        // Synchronous HtoD for tiny 256-byte stack-local buffer (zero async stack use-after-return).
        self.rt.htod_slice(self.d_protos, pb)?;

        let mut w_u = self.width as u32;
        let mut h_u = self.height as u32;
        let grid = [w_u.div_ceil(16), h_u.div_ceil(16), 1];
        let block = [16, 16, 1];
        let (mut p_fg, mut p_pr, mut p_a, mut p_at) = (self.d_fg, self.d_protos, self.d_alpha, self.d_alpha_tmp);
        let mut mot = motion_bits;
        let (mut fx0, mut fy0, mut fx1, mut fy1) = (face[0], face[1], face[2], face[3]);
        let mut a_p: [*mut c_void; 10] = [
            &mut p_fg as *mut _ as *mut c_void, &mut p_pr as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void, &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void, &mut mot as *mut _ as *mut c_void,
            &mut fx0 as *mut _ as *mut c_void, &mut fy0 as *mut _ as *mut c_void,
            &mut fx1 as *mut _ as *mut c_void, &mut fy1 as *mut _ as *mut c_void,
        ];
        let mut d_p: [*mut c_void; 4] = [
            &mut p_a as *mut _ as *mut c_void, &mut p_at as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
        ];
        let mut g_p: [*mut c_void; 5] = [
            &mut p_at as *mut _ as *mut c_void, &mut p_fg as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void, &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_adaptive, grid, block, 0, self.stream, &mut a_p)?;
            self.rt.launch_kernel_on_stream(self.fn_despeckle, grid, block, 0, self.stream, &mut d_p)?;
            self.rt.launch_kernel_on_stream(self.fn_guided, grid, block, 0, self.stream, &mut g_p)?;
        }
        if self.has_prev_gpu {
            let (mut p_ap, mut p_fp) = (self.d_alpha_prev, self.d_fg_prev);
            let mut t_p: [*mut c_void; 7] = [
                &mut p_a as *mut _ as *mut c_void, &mut p_ap as *mut _ as *mut c_void,
                &mut p_fg as *mut _ as *mut c_void, &mut p_fp as *mut _ as *mut c_void,
                &mut p_at as *mut _ as *mut c_void, &mut w_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_temporal, grid, block, 0, self.stream, &mut t_p)?;
            }
            std::mem::swap(&mut self.d_alpha, &mut self.d_alpha_tmp);
        }
        if choke.abs() >= 0.01 || feather >= 0.01 {
            self.apply_alpha_choke_feather_gpu(choke, feather)?;
        }
        self.has_matte_current = true;
        Ok(())
    }

    /// Zero-stall GPU per-CTU Alpha-QP map & scene stats: downloads ONLY ~2 KB `qp_map` + 48 B stats
    /// (zero full-frame alpha D2H transfer!).
    /// Returns `(qp_stats, boundary_tile_pct, fg_luma_mean, orig_wall_rgb)`.
    pub fn compute_alpha_qp_and_stats_gpu(
        &mut self,
        face: [f32; 4],
        block_size: u32,
        is_static_pic: bool,
        bg_bokeh: f32,
        out_qp_map: &mut Vec<i8>,
    ) -> Result<(CutoutQpStats, f32, f32, [f32; 3]), String> {
        let bs = block_size.clamp(16, 64);
        let bw = self.width.div_ceil(bs as usize).max(1);
        let bh = self.height.div_ceil(bs as usize).max(1);
        let total = (bw * bh).min(self.qp_cap);
        let bg_qp: i32 = if is_static_pic {
            if bg_bokeh > 0.25 { 10 } else { 9 }
        } else if bg_bokeh > 0.25 {
            6
        } else {
            5
        };

        let zero = [0u32; 12];
        self.rt.htod_slice(self.d_stats, &zero)?;
        let (mut p_a, mut p_fg, mut p_qp, mut p_st) = (self.d_alpha, self.d_fg, self.d_qp_map, self.d_stats);
        let (mut w_u, mut h_u, mut bw_u, mut bh_u, mut bs_u) = (self.width as u32, self.height as u32, bw as u32, bh as u32, bs);
        let (mut fx0, mut fy0, mut fx1, mut fy1) = (face[0], face[1], face[2], face[3]);
        let mut bq = bg_qp;
        let mut params: [*mut c_void; 14] = [
            &mut p_a as *mut _ as *mut c_void, &mut p_fg as *mut _ as *mut c_void,
            &mut p_qp as *mut _ as *mut c_void, &mut p_st as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
            &mut bw_u as *mut _ as *mut c_void, &mut bh_u as *mut _ as *mut c_void,
            &mut bs_u as *mut _ as *mut c_void,
            &mut fx0 as *mut _ as *mut c_void, &mut fy0 as *mut _ as *mut c_void,
            &mut fx1 as *mut _ as *mut c_void, &mut fy1 as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_qp_stats, [bw_u.div_ceil(8), bh_u.div_ceil(8), 1], [8, 8, 1], 0, self.stream, &mut params)?;
        }

        out_qp_map.resize(total, 0);
        let mut stats = [0u32; 12];
        if !self.h_qp_pinned.is_null() && !self.h_stats_pinned.is_null() && self.stream != 0 {
            unsafe {
                // SAFETY: `self.h_qp_pinned` and `self.h_stats_pinned` are allocated for `total` and `12` elements respectively.
                let qp_p = std::slice::from_raw_parts_mut(self.h_qp_pinned, total);
                let st_p = std::slice::from_raw_parts_mut(self.h_stats_pinned, 12);
                self.rt.dtoh_async(qp_p, self.d_qp_map, self.stream)?;
                self.rt.dtoh_async(st_p, self.d_stats, self.stream)?;
                self.sync_stream()?;
                out_qp_map[..total].copy_from_slice(qp_p);
                stats.copy_from_slice(st_p);
            }
        } else {
            // SAFETY: `out_qp_map` and `stats` stay live until `self.sync_stream()` completes below.
            unsafe {
                self.rt.dtoh_async(&mut out_qp_map[..total], self.d_qp_map, self.stream)?;
                self.rt.dtoh_async(&mut stats, self.d_stats, self.stream)?;
            }
            self.sync_stream()?;
        }

        let bnd_blocks = stats[0] as usize;
        let face_blocks = stats[1] as usize;
        let edge_blocks = stats[2] as usize;
        let body_blocks = stats[3] as usize;
        let bg_blocks = stats[4] as usize;
        let fg_luma_mean = if stats[6] > 0 {
            ((stats[5] as f32 / stats[6] as f32) / 1024.0).clamp(0.04, 0.85)
        } else {
            0.24
        };
        let orig_wall = if stats[10] > 0 {
            let ic = 1.0 / (stats[10] as f32 * 1024.0);
            [(stats[7] as f32 * ic).clamp(0.0, 1.0), (stats[8] as f32 * ic).clamp(0.0, 1.0), (stats[9] as f32 * ic).clamp(0.0, 1.0)]
        } else {
            [0.62, 0.60, 0.58]
        };
        let tot_f = total.max(1) as f32;
        let mean_qp = (stats[11] as f32 / tot_f) - 16.0;
        let bg_pct = bg_blocks as f32 / tot_f;
        let swing = (bg_qp as f32 + 6.0).abs();
        let est_gain = (bg_pct * swing * 3.8 + if is_static_pic { 8.0 } else { 2.0 }).clamp(5.0, 58.0);
        let bnd_pct = (bnd_blocks as f32 * 100.0) / tot_f;

        Ok((
            CutoutQpStats {
                width: self.width as u32,
                height: self.height as u32,
                block_size: bs,
                blocks_w: bw,
                blocks_h: bh,
                total_blocks: total,
                face_blocks,
                edge_blocks,
                body_blocks,
                bg_blocks,
                mean_qp,
                est_bitrate_gain_pct: est_gain,
            },
            bnd_pct,
            fg_luma_mean,
            orig_wall,
        ))
    }

    pub fn composite_from_dev_yuv(&self, u: &CutoutCompUniforms, want_bgra: bool) -> Result<u64, String> {
        self.composite_from_dev_clean_yuv(u, false, want_bgra)
    }

    pub fn composite_from_dev_clean_yuv(&self, u: &CutoutCompUniforms, use_clean_fg: bool, want_bgra: bool) -> Result<u64, String> {
        let mut p_fg = if use_clean_fg { self.d_fg_clean } else { self.d_fg };
        let (mut p_a, mut p_bg0, mut p_wrap, mut p_wide, mut p_bg2) =
            (self.d_alpha, self.d_bg0, self.d_wrap, self.d_wrap_wide, self.d_bg2);
        let mut p_yuv = self.d_out_yuv;
        let mut p_bgra = if want_bgra { self.d_out_bgra } else { 0u64 };
        let (mut w_u, mut h_u) = (self.width as u32, self.height as u32);
        let (mut lw, mut lww, mut hm, mut em) = (u.light_wrap, u.wrap_wide, u.harmonize, u.exposure_match);
        let (mut rm, mut sh, mut gr, mut vg) = (u.rim_relight, u.contact_shadow, u.film_grain, u.vignette);
        let (mut dc, mut ws, mut es) = (u.decontam, u.wall_spill_suppress, u.edge_sharpen);
        let (mut fgl, mut bgl) = (u.fg_luma_mean, u.bg_luma_target);
        let (mut wr, mut wg, mut wb) = (u.orig_wall_rgb[0], u.orig_wall_rgb[1], u.orig_wall_rgb[2]);
        let (mut slr, mut slg, mut slb) = (u.sector_left_lin[0], u.sector_left_lin[1], u.sector_left_lin[2]);
        let (mut srr, mut srg, mut srb) = (u.sector_right_lin[0], u.sector_right_lin[1], u.sector_right_lin[2]);
        let (mut pdx, mut pdy) = (u.parallax_dx, u.parallax_dy);
        let (mut ar, mut ag, mut ab) = (u.bg_ambient_lin[0], u.bg_ambient_lin[1], u.bg_ambient_lin[2]);
        let (mut br, mut bg, mut bb) = (u.bg_black_lin[0], u.bg_black_lin[1], u.bg_black_lin[2]);
        let (mut kx, mut ky) = (u.key_dir[0], u.key_dir[1]);
        let (mut fx0, mut fy0, mut fx1, mut fy1) = (u.face_rect[0], u.face_rect[1], u.face_rect[2], u.face_rect[3]);
        let mut fi = u.frame_idx;
        let mut hl2 = u32::from(u.has_l2);
        let mut p10 = u32::from(self.is_p010);
        let mut sub_ox = u.subject_offset_x;
        let mut sub_oy = u.subject_offset_y;
        let mut sub_inv_s = 1.0f32 / u.subject_scale.clamp(0.45, 1.80);

        let mut params: [*mut c_void; 52] = [
            &mut p_fg as *mut _ as *mut c_void, &mut p_a as *mut _ as *mut c_void,
            &mut p_bg0 as *mut _ as *mut c_void, &mut p_wrap as *mut _ as *mut c_void,
            &mut p_wide as *mut _ as *mut c_void, &mut p_bg2 as *mut _ as *mut c_void,
            &mut p_yuv as *mut _ as *mut c_void, &mut p_bgra as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void,
            &mut lw as *mut _ as *mut c_void, &mut lww as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void, &mut em as *mut _ as *mut c_void,
            &mut rm as *mut _ as *mut c_void, &mut sh as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void, &mut vg as *mut _ as *mut c_void,
            &mut dc as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut es as *mut _ as *mut c_void, &mut fgl as *mut _ as *mut c_void,
            &mut bgl as *mut _ as *mut c_void,
            &mut wr as *mut _ as *mut c_void, &mut wg as *mut _ as *mut c_void, &mut wb as *mut _ as *mut c_void,
            &mut slr as *mut _ as *mut c_void, &mut slg as *mut _ as *mut c_void, &mut slb as *mut _ as *mut c_void,
            &mut srr as *mut _ as *mut c_void, &mut srg as *mut _ as *mut c_void, &mut srb as *mut _ as *mut c_void,
            &mut pdx as *mut _ as *mut c_void, &mut pdy as *mut _ as *mut c_void,
            &mut ar as *mut _ as *mut c_void, &mut ag as *mut _ as *mut c_void, &mut ab as *mut _ as *mut c_void,
            &mut br as *mut _ as *mut c_void, &mut bg as *mut _ as *mut c_void, &mut bb as *mut _ as *mut c_void,
            &mut kx as *mut _ as *mut c_void, &mut ky as *mut _ as *mut c_void,
            &mut fx0 as *mut _ as *mut c_void, &mut fy0 as *mut _ as *mut c_void,
            &mut fx1 as *mut _ as *mut c_void, &mut fy1 as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void, &mut hl2 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void, &mut sub_ox as *mut _ as *mut c_void,
            &mut sub_oy as *mut _ as *mut c_void, &mut sub_inv_s as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_comp, [w_u.div_ceil(16), h_u.div_ceil(16), 1], [16, 16, 1], 0, self.stream, &mut params)?;
        }
        self.sync_stream()?;
        Ok(self.d_out_yuv)
    }

    pub fn composite_to_dev_yuv(
        &self,
        fg_rgba: &[u8],
        alpha_f32: &[f32],
        u: &CutoutCompUniforms,
        want_bgra: bool,
    ) -> Result<u64, String> {
        let px = self.width * self.height;
        let rgba_b = px * 4;
        if fg_rgba.len() < rgba_b || alpha_f32.len() < px {
            return Err("fg/alpha buffer too small".to_string());
        }
        self.upload_fg_staged(fg_rgba)?;
        if !self.h_alpha_pinned.is_null() && self.stream != 0 {
            self.sync_stream()?;
            unsafe {
                // SAFETY: `self.h_alpha_pinned` holds `px` `f32` (`px * 4` bytes); stream was synchronized immediately above.
                std::ptr::copy_nonoverlapping(alpha_f32.as_ptr(), self.h_alpha_pinned, px);
                let ab = std::slice::from_raw_parts(self.h_alpha_pinned as *const u8, px * 4);
                self.rt.htod_async(self.d_alpha, ab, self.stream)?;
            }
        } else {
            // SAFETY: `alpha_f32` has length >= `px` (`px * 4` valid readable bytes) synced below.
            let alpha_bytes: &[u8] = unsafe { std::slice::from_raw_parts(alpha_f32.as_ptr() as *const u8, px * 4) };
            // SAFETY: `alpha_bytes` stays live until `self.sync_stream()` completes immediately below.
            unsafe { self.rt.htod_async(self.d_alpha, alpha_bytes, self.stream)?; }
            self.sync_stream()?;
        }
        self.composite_from_dev_yuv(u, want_bgra)
    }

    pub fn download_yuv(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() < self.yuv_bytes {
            return Err("download_yuv buffer too small".to_string());
        }
        if !self.h_yuv_pinned.is_null() && self.stream != 0 {
            unsafe {
                // SAFETY: `self.h_yuv_pinned` is allocated for `self.yuv_bytes` bytes and synced before copy.
                let pin = std::slice::from_raw_parts_mut(self.h_yuv_pinned, self.yuv_bytes);
                self.rt.dtoh_async(pin, self.d_out_yuv, self.stream)?;
                self.sync_stream()?;
                dst[..self.yuv_bytes].copy_from_slice(pin);
            }
            Ok(())
        } else {
            self.rt.dtoh_slice(&mut dst[..self.yuv_bytes], self.d_out_yuv)
        }
    }

    pub fn download_bgra(&self, dst: &mut [u8]) -> Result<(), String> {
        let need = self.width * self.height * 4;
        if dst.len() < need {
            return Err("download_bgra buffer too small".to_string());
        }
        if !self.h_bgra_pinned.is_null() && self.stream != 0 {
            unsafe {
                // SAFETY: `self.h_bgra_pinned` is allocated for `need` bytes and synced before copy.
                let pin = std::slice::from_raw_parts_mut(self.h_bgra_pinned, need);
                self.rt.dtoh_async(pin, self.d_out_bgra, self.stream)?;
                self.sync_stream()?;
                dst[..need].copy_from_slice(pin);
            }
            Ok(())
        } else {
            self.rt.dtoh_slice(&mut dst[..need], self.d_out_bgra)
        }
    }
}

impl Drop for CudaCutoutCompositor {
    fn drop(&mut self) {
        let _ = self.sync_stream();
        self.rt.free(self.d_fg); self.rt.free(self.d_fg_clean); self.rt.free(self.d_fg_prev); self.rt.free(self.d_cp);
        self.rt.free(self.d_alpha); self.rt.free(self.d_alpha_tmp); self.rt.free(self.d_alpha_prev);
        self.rt.free(self.d_bg0); self.rt.free(self.d_wrap); self.rt.free(self.d_wrap_wide);
        self.rt.free(self.d_bg2); self.rt.free(self.d_bg_tmp);
        self.rt.free(self.d_qp_map); self.rt.free(self.d_stats); self.rt.free(self.d_protos);
        self.rt.free(self.d_out_yuv); self.rt.free(self.d_out_bgra);
        unsafe {
            self.rt.free_pinned_host(self.h_fg_pinned);
            self.rt.free_pinned_host(self.h_alpha_pinned as *mut u8);
            self.rt.free_pinned_host(self.h_bgra_pinned);
            self.rt.free_pinned_host(self.h_yuv_pinned);
            self.rt.free_pinned_host(self.h_qp_pinned as *mut u8);
            self.rt.free_pinned_host(self.h_stats_pinned as *mut u8);
        }
        self.rt.unload_module(self.aux_module);
        self.rt.unload_module(self.module);
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
    }
}

// ============================================================================
// Universal D3D11 + HLSL Shader Model 5.0 Compositor v1.3 (Intel / AMD / NVIDIA)
// ============================================================================

pub const HLSL_VS_CUTOUT: &str = r#"
struct VsOut {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
"#;

pub const HLSL_PS_CUTOUT_COMP: &str = r#"
Texture2D<float4> texFg       : register(t0);
Texture2D<float>  texA        : register(t1);
Texture2D<float4> texBg0      : register(t2);
Texture2D<float4> texWrap     : register(t3);
Texture2D<float4> texBg2      : register(t4);
Texture2D<float4> texWrapWide : register(t5);
SamplerState      linS        : register(s0);

cbuffer CutoutCB : register(b0) {
    float2 texel;
    float  lightWrap;
    float  wrapWide;
    float  harmonize;
    float  exposureMatch;
    float  rimRelight;
    float  contactShadow;
    float  filmGrain;
    float  vignette;
    float  decontam;
    float  wallSpill;
    float  edgeSharpen;
    float  fgLumaMean;
    float  bgLumaTarget;
    float  hasL2;
    float2 parallaxUv;
    float2 keyDir;
    float4 bgAmb;
    float4 bgBlk;
    float4 sectorLeft;
    float4 sectorRight;
    float4 origWall; // w = frameIdx
    float4 faceRect;
    float2 subOffset;
    float  subInvScale;
    float  padSub;
};

struct PsIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

float3 srgbToLin(float3 c) { float3 x = saturate(c); return lerp(pow(max((x + 0.055) / 1.055, 1e-6), 2.4), x / 12.92, step(x, 0.04045)); }
float3 linToSrgb(float3 c) {
    float3 x = saturate(c);
    float3 lo = x * 12.92;
    float3 hi = 1.055 * pow(max(x, 0.00001), 1.0 / 2.4) - 0.055;
    return saturate(lerp(hi, lo, step(x, 0.0031308.xxx)));
}
float hashNoise(uint x, uint y, uint f) {
    uint n = (x * 374761393u) ^ (y * 668265263u) ^ (f * 1274126177u);
    n = (n ^ (n >> 13)) * 1274126177u;
    return (float)((n ^ (n >> 16)) & 65535u) / 32767.5 - 1.0;
}

float4 main(PsIn i) : SV_TARGET {
    float2 suvFg = (i.uv - 0.5) * subInvScale - subOffset + 0.5;
    bool inSub = suvFg.x >= 0.0 && suvFg.x <= 1.0 && suvFg.y >= 0.0 && suvFg.y <= 1.0;
    float a = inSub ? saturate(texA.SampleLevel(linS, suvFg, 0)) : 0.0;
    float3 fgSrgb = inSub ? texFg.SampleLevel(linS, suvFg, 0).rgb : 0.0.xxx;
    float radScale = clamp(min(1.0 / max(texel.x, 1e-6), 1.0 / max(texel.y, 1e-6)) / 1080.0, 0.4, 2.5);

    if (inSub && a > 0.02 && a < 0.98 && decontam > 0.01) {
        float3 s = 0.0.xxx; float sw = 0.0;
        float dcStep = max(1.0, round(3.0 * radScale));
        float2 offs[4] = { float2(-dcStep, 0), float2(dcStep, 0), float2(0, -dcStep), float2(0, dcStep) };
        [unroll] for (int k = 0; k < 4; ++k) {
            float2 nuv = clamp(suvFg + offs[k] * texel, 0.0, 1.0);
            float na = saturate(texA.SampleLevel(linS, nuv, 0));
            if (na > a + 0.08 || na > 0.85) { s += texFg.SampleLevel(linS, nuv, 0).rgb * na; sw += na; }
        }
        if (sw > 0.05) fgSrgb = lerp(fgSrgb, s / sw, decontam * (1.0 - a) * 0.85);
    }

    if (inSub && a > 0.02 && a < 0.96 && wallSpill > 0.01) {
        float oneMA = 1.0 - a;
        float3 unmix = saturate((fgSrgb - oneMA * origWall.rgb * 0.72) / max(a, 0.28));
        fgSrgb = lerp(fgSrgb, unmix, wallSpill * oneMA * 0.70);
    }

    if (inSub && a > 0.05 && edgeSharpen > 0.01) {
        float3 wL = float3(0.2126, 0.7152, 0.0722);
        float lc = dot(fgSrgb, wL);
        float ll = dot(texFg.SampleLevel(linS, clamp(suvFg - float2(texel.x, 0.0), 0.0, 1.0), 0).rgb, wL);
        float lr = dot(texFg.SampleLevel(linS, clamp(suvFg + float2(texel.x, 0.0), 0.0, 1.0), 0).rgb, wL);
        float lu = dot(texFg.SampleLevel(linS, clamp(suvFg - float2(0.0, texel.y), 0.0, 1.0), 0).rgb, wL);
        float ld = dot(texFg.SampleLevel(linS, clamp(suvFg + float2(0.0, texel.y), 0.0, 1.0), 0).rgb, wL);
        fgSrgb = saturate(fgSrgb + clamp((lc - 0.25 * (ll + lr + lu + ld)) * edgeSharpen * 0.42 * a * a, -0.18, 0.18));
    }

    bool inFace = suvFg.x >= faceRect.x && suvFg.x <= faceRect.z && suvFg.y >= faceRect.y && suvFg.y <= faceRect.w;
    bool warmSkin = fgSrgb.r > fgSrgb.g && fgSrgb.g > fgSrgb.b * 0.85 && (fgSrgb.r - fgSrgb.b) > 0.08;
    float skinDamp = (inFace && warmSkin) ? 0.35 : ((inFace || warmSkin) ? 0.58 : 1.0);

    float3 fg = srgbToLin(fgSrgb);
    float2 buv = clamp(i.uv + parallaxUv, 0.0, 1.0);
    float3 l0 = srgbToLin(texBg0.SampleLevel(linS, buv, 0).rgb);
    float3 wr = srgbToLin(texWrap.SampleLevel(linS, buv, 0).rgb);
    float3 ww = srgbToLin(texWrapWide.SampleLevel(linS, buv, 0).rgb);

    if (contactShadow > 0.01 && a < 0.99) {
        float2 s1 = suvFg - keyDir * texel * (6.0 * radScale) * subInvScale;
        float2 s2 = suvFg - keyDir * texel * (14.0 * radScale) * subInvScale;
        float2 s3 = suvFg - keyDir * texel * (24.0 * radScale) * subInvScale;
        float a1 = (s1.x >= 0.0 && s1.x <= 1.0 && s1.y >= 0.0 && s1.y <= 1.0) ? saturate(texA.SampleLevel(linS, s1, 0)) : 0.0;
        float a2 = (s2.x >= 0.0 && s2.x <= 1.0 && s2.y >= 0.0 && s2.y <= 1.0) ? saturate(texA.SampleLevel(linS, s2, 0)) : 0.0;
        float a3 = (s3.x >= 0.0 && s3.x <= 1.0 && s3.y >= 0.0 && s3.y <= 1.0) ? saturate(texA.SampleLevel(linS, s3, 0)) : 0.0;
        float shA = 0.45 * a1 + 0.35 * a2 + 0.20 * a3;
        l0 *= (1.0 - clamp(shA * contactShadow * 0.55 * (0.35 + 0.65 * i.uv.y), 0.0, 0.72));
    }

    if (a > 0.01 && exposureMatch > 0.01) {
        float ratio = clamp(bgLumaTarget / max(fgLumaMean, 0.05), 0.62, 1.55);
        float ek = clamp(exposureMatch * skinDamp * 0.55, 0.0, 0.55);
        fg = saturate(fg * (1.0 + (ratio - 1.0) * ek));
    }

    if (a > 0.01 && harmonize > 0.01) {
        float hk = harmonize * skinDamp;
        float3 dirAmb = bgAmb.rgb * 0.55 + lerp(sectorLeft.rgb, sectorRight.rgb, saturate(i.uv.x)) * 0.45;
        float ambL = max(dot(dirAmb, float3(0.2126, 0.7152, 0.0722)), 0.06);
        float3 tint = clamp(dirAmb / ambL, 0.65, 1.45);
        fg = saturate(fg * lerp(1.0.xxx, tint, 0.38 * hk) + bgBlk.rgb * (0.65 * hk));
    }

    if (inSub && a > 0.02 && rimRelight > 0.01) {
        float rmStep = max(1.0, round(2.0 * radScale));
        float gx = texA.SampleLevel(linS, clamp(suvFg + float2(rmStep * texel.x, 0.0), 0.0, 1.0), 0)
                 - texA.SampleLevel(linS, clamp(suvFg - float2(rmStep * texel.x, 0.0), 0.0, 1.0), 0);
        float gy = texA.SampleLevel(linS, clamp(suvFg + float2(0.0, rmStep * texel.y), 0.0, 1.0), 0)
                 - texA.SampleLevel(linS, clamp(suvFg - float2(0.0, rmStep * texel.y), 0.0, 1.0), 0);
        if (length(float2(gx, gy)) > 0.015) {
            fg = saturate(fg + wr * clamp(dot(float2(-gx, -gy), keyDir) * rimRelight * 0.85, 0.0, 0.75));
        }
    }

    if (a > 0.01 && a < 0.99) {
        float wk = clamp(4.0 * a * (1.0 - a) * dot(wr, float3(0.2126, 0.7152, 0.0722)) * lightWrap * 0.72, 0.0, 0.55);
        fg = lerp(fg, wr, wk);
        float wwk = clamp(saturate((1.0 - a * a) * a * 2.2) * dot(ww, float3(0.2126, 0.7152, 0.0722)) * wrapWide * 0.52, 0.0, 0.42);
        fg = lerp(fg, ww, wwk);
    }

    float3 comp = lerp(l0, fg, a);
    if (hasL2 > 0.5) {
        float4 l2 = texBg2.SampleLevel(linS, i.uv, 0);
        if (l2.a > 0.005) comp = lerp(comp, srgbToLin(l2.rgb), l2.a);
    }

    float3 outRgb = linToSrgb(comp);
    if (vignette > 0.01) {
        float2 d = i.uv - 0.5;
        outRgb *= clamp(1.0 - dot(d, d) * 1.35 * vignette, 0.55, 1.0);
    }
    if (filmGrain > 0.005) {
        float lum = dot(outRgb, float3(0.2126, 0.7152, 0.0722));
        float midWt = max(1.0 - (lum * 2.0 - 1.0) * (lum * 2.0 - 1.0), 0.0);
        outRgb = saturate(outRgb + hashNoise((uint)i.pos.x, (uint)i.pos.y, (uint)origWall.w) * filmGrain * 0.032 * (0.35 + 0.65 * midWt));
    }
    return float4(outRgb, 1.0);
}
"#;

pub const HLSL_PS_CUTOUT_MATTE_CP: &str = r#"
Texture2D<float4> texFg : register(t0);
Texture2D<float4> texCp : register(t1);
SamplerState      linS  : register(s0);

cbuffer MatteCpCB : register(b0) {
    float4 gainRgb; // xyz = per-channel exposure/WB drift gain, w = unused
};

struct PsIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

float4 liftS3(float3 rgb) {
    float r2 = dot(rgb, rgb);
    float inv = 1.0 / (r2 + 1.0);
    return float4(rgb.x * 2.0 * inv, rgb.y * 2.0 * inv, rgb.z * 2.0 * inv, (r2 - 1.0) * inv);
}

float main(PsIn i) : SV_TARGET {
    float3 f = saturate(texFg.SampleLevel(linS, i.uv, 0).rgb);
    float3 b = saturate(texCp.SampleLevel(linS, i.uv, 0).rgb * gainRgb.xyz);
    float4 qf = liftS3(f);
    float4 qb = liftS3(b);
    float s3d = sqrt(max(1.0 - dot(qf, qb), 0.0));
    float sf = max(f.r + f.g + f.b, 0.05);
    float sb = max(b.r + b.g + b.b, 0.05);
    float chrd = abs(f.r / sf - b.r / sb) + abs(f.g / sf - b.g / sb) + abs(f.b / sf - b.b / sb);
    float lf = dot(f, float3(0.2126, 0.7152, 0.0722));
    float lb = dot(b, float3(0.2126, 0.7152, 0.0722));
    bool isShadow = (lf < lb) && (lf > lb * 0.42) && (chrd < 0.075);
    float metric = isShadow ? (chrd * 1.6) : (s3d * 0.72 + chrd * 0.85);
    return saturate((metric - 0.055) / 0.14);
}
"#;

#[derive(Clone, Debug, Default)]
pub struct D3d11CutoutBench {
    pub compiled_ok: bool,
    pub adapter_ok: bool,
    pub adapter_name: String,
    pub vendor_id: u32,
    pub frame_ms: f64,
    pub fps: f64,
    pub note: String,
}

#[cfg(windows)]
mod d3d11_cutout {
    use super::*;
    use std::sync::OnceLock;

    #[inline]
    unsafe fn vfn<T: Copy>(obj: *mut c_void, slot: usize) -> T {
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*const c_void>());
        // SAFETY: Caller supplies a valid COM interface pointer and verified vtable slot index.
        let vtbl = *(obj as *const *const *const c_void);
        let entry = *vtbl.add(slot);
        std::mem::transmute_copy(&entry)
    }

    #[inline]
    unsafe fn rel(obj: *mut c_void) {
        if !obj.is_null() {
            type Rel = unsafe extern "system" fn(*mut c_void) -> u32;
            let f: Rel = vfn(obj, 2);
            let _ = f(obj);
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            p_adapter: *mut c_void, driver_type: u32, software: *mut c_void, flags: u32,
            p_feature_levels: *const u32, feature_levels: u32, sdk_version: u32,
            pp_device: *mut *mut c_void, p_feature_level: *mut u32, pp_immediate_context: *mut *mut c_void,
        ) -> i32;
    }

    type FnD3dCompile = unsafe extern "system" fn(
        *const u8, usize, *const u8, *const c_void, *const c_void,
        *const u8, *const u8, u32, u32, *mut *mut c_void, *mut *mut c_void,
    ) -> i32;

    static D3D_COMPILE_PTR: OnceLock<usize> = OnceLock::new();

    fn get_d3d_compile() -> Option<FnD3dCompile> {
        let addr = *D3D_COMPILE_PTR.get_or_init(|| unsafe {
            let mut h = stackc::deep_hw::load_system_dll_a(b"d3dcompiler_47.dll\0");
            if h == 0 { h = stackc::deep_hw::load_system_dll_a(b"d3dcompiler_43.dll\0"); }
            if h == 0 { return 0; }
            GetProcAddress(h, b"D3DCompile\0".as_ptr()) as usize
        });
        if addr == 0 { None } else {
            let ptr = addr as *const c_void;
            // SAFETY: `ptr` is non-null cached `D3DCompile` symbol matching `FnD3dCompile`.
            Some(unsafe { std::mem::transmute_copy(&ptr) })
        }
    }

    unsafe fn compile_shader(src: &str, target: &[u8]) -> Result<Vec<u8>, String> {
        let comp = get_d3d_compile().ok_or_else(|| "d3dcompiler_47/43.dll unavailable".to_string())?;
        let mut blob: *mut c_void = std::ptr::null_mut();
        let mut errs: *mut c_void = std::ptr::null_mut();
        let hr = comp(
            src.as_ptr(), src.len(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            b"main\0".as_ptr(), target.as_ptr(), 1 << 15, 0, &mut blob, &mut errs,
        );
        if !errs.is_null() { rel(errs); }
        if hr < 0 || blob.is_null() {
            return Err(format!("D3DCompile failed hr=0x{:08X}", hr as u32));
        }
        type FnPtr = unsafe extern "system" fn(*mut c_void) -> *const u8;
        type FnSz = unsafe extern "system" fn(*mut c_void) -> usize;
        let fp: FnPtr = vfn(blob, 3);
        let fs: FnSz = vfn(blob, 4);
        let p = fp(blob);
        let sz = fs(blob);
        if p.is_null() || sz == 0 {
            rel(blob);
            return Err("D3DCompile returned empty bytecode blob".to_string());
        }
        // SAFETY: `blob` succeeded `D3DCompile` and `p` is non-null for `sz` bytes until `rel(blob)`.
        let bytes = std::slice::from_raw_parts(p, sz).to_vec();
        rel(blob);
        Ok(bytes)
    }

    #[repr(C)] struct Tex2dDesc { width: u32, height: u32, mip_levels: u32, array_size: u32, format: u32, sample_count: u32, sample_quality: u32, usage: u32, bind_flags: u32, cpu_access_flags: u32, misc_flags: u32 }
    #[repr(C)] struct BufferDesc { byte_width: u32, usage: u32, bind_flags: u32, cpu_access_flags: u32, misc_flags: u32, structure_byte_stride: u32 }
    #[repr(C)] struct SamplerDesc { filter: u32, address_u: u32, address_v: u32, address_w: u32, mip_lod_bias: f32, max_anisotropy: u32, comparison_func: u32, border_color: [f32; 4], min_lod: f32, max_lod: f32 }
    #[repr(C)] struct Viewport { top_left_x: f32, top_left_y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32 }
    #[repr(C)] struct MappedSubresource { p_data: *mut u8, row_pitch: u32, depth_pitch: u32 }

    #[repr(C, align(16))]
    struct CutoutCb {
        texel: [f32; 2], light_wrap: f32, wrap_wide: f32,
        harmonize: f32, exposure_match: f32, rim_relight: f32, contact_shadow: f32,
        film_grain: f32, vignette: f32, decontam: f32, wall_spill: f32,
        edge_sharpen: f32, fg_luma_mean: f32, bg_luma_target: f32, has_l2: f32,
        parallax_uv: [f32; 2], key_dir: [f32; 2],
        bg_amb: [f32; 4],
        bg_blk: [f32; 4],
        sector_left: [f32; 4],
        sector_right: [f32; 4],
        orig_wall: [f32; 4],
        face_rect: [f32; 4],
        sub_offset: [f32; 2], sub_inv_scale: f32, pad_sub: f32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
        flags: u32,
    }

    #[repr(C)]
    struct GuidDxgi { d1: u32, d2: u16, d3: u16, d4: [u8; 8] }

    const IID_IDXGIFACTORY1: GuidDxgi = GuidDxgi {
        d1: 0x770AAE78, d2: 0xF26F, d3: 0x4DBA, d4: [0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87],
    };

    static DXGI_LIB: OnceLock<isize> = OnceLock::new();

    unsafe fn pick_best_dxgi_adapter() -> (*mut c_void, String, u32) {
        let h_dxgi = *DXGI_LIB.get_or_init(|| stackc::deep_hw::load_system_dll_a(b"dxgi.dll\0"));
        if h_dxgi == 0 {
            return (std::ptr::null_mut(), String::from("Default HW"), 0);
        }
        let p_create = GetProcAddress(h_dxgi, b"CreateDXGIFactory1\0".as_ptr());
        if p_create.is_null() {
            return (std::ptr::null_mut(), String::from("Default HW"), 0);
        }
        type FnCreateFac = unsafe extern "system" fn(*const GuidDxgi, *mut *mut c_void) -> i32;
        // SAFETY: `p_create` is non-null `CreateDXGIFactory1` from `dxgi.dll`.
        let create_fac: FnCreateFac = std::mem::transmute_copy(&p_create);
        let mut fac: *mut c_void = std::ptr::null_mut();
        if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null() {
            return (std::ptr::null_mut(), String::from("Default HW"), 0);
        }
        // IDXGIFactory1::EnumAdapters1 = slot 12, IDXGIAdapter1::GetDesc1 = slot 10
        type FnEnum1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type FnDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        let enum1: FnEnum1 = vfn(fac, 12);
        let mut best_ad: *mut c_void = std::ptr::null_mut();
        let mut best_vram: usize = 0;
        let mut best_name = String::from("Default HW");
        let mut best_vid = 0u32;
        for i in 0..8u32 {
            let mut ad: *mut c_void = std::ptr::null_mut();
            if enum1(fac, i, &mut ad) < 0 || ad.is_null() {
                break;
            }
            let get_desc: FnDesc1 = vfn(ad, 10);
            let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
            if get_desc(ad, &mut desc) >= 0 && (desc.flags & 2) == 0 {
                let len = desc.description.iter().position(|&c| c == 0).unwrap_or(desc.description.len());
                let name = String::from_utf16_lossy(&desc.description[..len]);
                if best_ad.is_null() || desc.dedicated_video_memory > best_vram {
                    if !best_ad.is_null() { rel(best_ad); }
                    best_ad = ad;
                    best_vram = desc.dedicated_video_memory;
                    best_name = name;
                    best_vid = desc.vendor_id;
                    continue;
                }
            }
            rel(ad);
        }
        rel(fac);
        (best_ad, best_name, best_vid)
    }

    #[repr(C, align(16))]
    struct MatteCpCb {
        gain_rgb: [f32; 4],
    }

    pub struct D3d11CompositorInner {
        dev: *mut c_void, ctx: *mut c_void, vs: *mut c_void, ps: *mut c_void, ps_cp: *mut c_void,
        cb: *mut c_void, cb_cp: *mut c_void, sampler: *mut c_void,
        t_fg: *mut c_void, srv_fg: *mut c_void,
        t_a: *mut c_void, srv_a: *mut c_void,
        t_cp: *mut c_void, srv_cp: *mut c_void,
        t_a_gpu: *mut c_void, rtv_a_gpu: *mut c_void, srv_a_gpu: *mut c_void,
        t_bg0: *mut c_void, srv_bg0: *mut c_void,
        t_wrap: *mut c_void, srv_wrap: *mut c_void,
        t_bg2: *mut c_void, srv_bg2: *mut c_void,
        t_wide: *mut c_void, srv_wide: *mut c_void,
        t_rt: *mut c_void, rtv: *mut c_void, t_stage: *mut c_void,
        pub width: usize, pub height: usize, pub vs_bytes: usize, pub ps_bytes: usize,
        pub adapter_name: String, pub vendor_id: u32,
    }

    unsafe impl Send for D3d11CompositorInner {}

    impl D3d11CompositorInner {
        pub fn try_new(w: usize, h: usize) -> Result<Self, String> {
            let vs_bc = unsafe { compile_shader(HLSL_VS_CUTOUT, b"vs_5_0\0") }?;
            let ps_bc = unsafe { compile_shader(HLSL_PS_CUTOUT_COMP, b"ps_5_0\0") }?;
            let ps_cp_bc = unsafe { compile_shader(HLSL_PS_CUTOUT_MATTE_CP, b"ps_5_0\0") }?;
            unsafe {
                let fls = [0xB000u32, 0xA100, 0xA000];
                let mut dev: *mut c_void = std::ptr::null_mut();
                let mut ctx: *mut c_void = std::ptr::null_mut();
                let mut fl = 0u32;
                let (best_ad, mut adapter_name, mut vendor_id) = pick_best_dxgi_adapter();
                let mut hr = -1i32;
                if !best_ad.is_null() {
                    // Explicit adapter requires D3D_DRIVER_TYPE_UNKNOWN (0)!
                    hr = D3D11CreateDevice(best_ad, 0, std::ptr::null_mut(), 0, fls.as_ptr(), 3, 7, &mut dev, &mut fl, &mut ctx);
                    rel(best_ad);
                }
                if hr < 0 || dev.is_null() {
                    hr = D3D11CreateDevice(std::ptr::null_mut(), 1, std::ptr::null_mut(), 0, fls.as_ptr(), 3, 7, &mut dev, &mut fl, &mut ctx);
                }
                if hr < 0 || dev.is_null() {
                    hr = D3D11CreateDevice(std::ptr::null_mut(), 5, std::ptr::null_mut(), 0, fls.as_ptr(), 3, 7, &mut dev, &mut fl, &mut ctx);
                    if hr >= 0 && !dev.is_null() {
                        adapter_name = String::from("Microsoft WARP (Software)");
                        vendor_id = 0x1414;
                    }
                }
                if hr < 0 || dev.is_null() || ctx.is_null() {
                    return Err(format!("D3D11CreateDevice hr=0x{:08X}", hr as u32));
                }
                type FnCbuf = unsafe extern "system" fn(*mut c_void, *const BufferDesc, *const c_void, *mut *mut c_void) -> i32;
                type FnCtex = unsafe extern "system" fn(*mut c_void, *const Tex2dDesc, *const c_void, *mut *mut c_void) -> i32;
                type FnCsrv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> i32;
                type FnCrtv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> i32;
                type FnCvs = unsafe extern "system" fn(*mut c_void, *const u8, usize, *mut c_void, *mut *mut c_void) -> i32;
                type FnCps = unsafe extern "system" fn(*mut c_void, *const u8, usize, *mut c_void, *mut *mut c_void) -> i32;
                type FnCsamp = unsafe extern "system" fn(*mut c_void, *const SamplerDesc, *mut *mut c_void) -> i32;

                let cbuf: FnCbuf = vfn(dev, 3); let ctex: FnCtex = vfn(dev, 5);
                let csrv: FnCsrv = vfn(dev, 7); let crtv: FnCrtv = vfn(dev, 9);
                let cvs: FnCvs = vfn(dev, 12); let cps: FnCps = vfn(dev, 15);
                let csamp: FnCsamp = vfn(dev, 23);

                let (mut vs, mut ps, mut ps_cp, mut cb, mut cb_cp, mut sampler) = (
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                );
                let cbd = BufferDesc { byte_width: std::mem::size_of::<CutoutCb>() as u32, usage: 2, bind_flags: 4, cpu_access_flags: 0x10000, misc_flags: 0, structure_byte_stride: 0 };
                let cbd_cp = BufferDesc { byte_width: std::mem::size_of::<MatteCpCb>() as u32, usage: 2, bind_flags: 4, cpu_access_flags: 0x10000, misc_flags: 0, structure_byte_stride: 0 };
                let sd = SamplerDesc { filter: 21, address_u: 3, address_v: 3, address_w: 3, mip_lod_bias: 0.0, max_anisotropy: 1, comparison_func: 1, border_color: [0.0; 4], min_lod: 0.0, max_lod: f32::MAX };
                let mut ok = cvs(dev, vs_bc.as_ptr(), vs_bc.len(), std::ptr::null_mut(), &mut vs) >= 0
                    && cps(dev, ps_bc.as_ptr(), ps_bc.len(), std::ptr::null_mut(), &mut ps) >= 0
                    && cps(dev, ps_cp_bc.as_ptr(), ps_cp_bc.len(), std::ptr::null_mut(), &mut ps_cp) >= 0
                    && cbuf(dev, &cbd, std::ptr::null(), &mut cb) >= 0
                    && cbuf(dev, &cbd_cp, std::ptr::null(), &mut cb_cp) >= 0
                    && csamp(dev, &sd, &mut sampler) >= 0;

                let mk_tex_srv = |fmt: u32, dynamic: bool| -> (*mut c_void, *mut c_void) {
                    let d = Tex2dDesc {
                        width: w as u32, height: h as u32, mip_levels: 1, array_size: 1, format: fmt,
                        sample_count: 1, sample_quality: 0,
                        usage: if dynamic { 2 } else { 0 },
                        bind_flags: 0x08,
                        cpu_access_flags: if dynamic { 0x10000 } else { 0 },
                        misc_flags: 0,
                    };
                    let (mut t, mut s) = (std::ptr::null_mut(), std::ptr::null_mut());
                    if ctex(dev, &d, std::ptr::null(), &mut t) >= 0 && !t.is_null() { let _ = csrv(dev, t, std::ptr::null(), &mut s); }
                    (t, s)
                };
                // USAGE_DYNAMIC + WRITE_DISCARD for per-frame uploads (t_fg, t_a)
                let (t_fg, srv_fg) = mk_tex_srv(28, true);
                let (t_a, srv_a) = mk_tex_srv(41, true);
                // Static GPU textures for clean plate & background layers
                let (t_cp, srv_cp) = mk_tex_srv(28, false);
                let (t_bg0, srv_bg0) = mk_tex_srv(28, false);
                let (t_wrap, srv_wrap) = mk_tex_srv(28, false);
                let (t_bg2, srv_bg2) = mk_tex_srv(28, false);
                let (t_wide, srv_wide) = mk_tex_srv(28, false);

                // GPU R32_FLOAT render target for D3D11 Clean-Plate S^3 matte shader
                let ag_d = Tex2dDesc { width: w as u32, height: h as u32, mip_levels: 1, array_size: 1, format: 41, sample_count: 1, sample_quality: 0, usage: 0, bind_flags: 0x28, cpu_access_flags: 0, misc_flags: 0 };
                let (mut t_a_gpu, mut rtv_a_gpu, mut srv_a_gpu) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
                if ctex(dev, &ag_d, std::ptr::null(), &mut t_a_gpu) >= 0 && !t_a_gpu.is_null() {
                    let _ = crtv(dev, t_a_gpu, std::ptr::null(), &mut rtv_a_gpu);
                    let _ = csrv(dev, t_a_gpu, std::ptr::null(), &mut srv_a_gpu);
                }

                let rt_d = Tex2dDesc { width: w as u32, height: h as u32, mip_levels: 1, array_size: 1, format: 87, sample_count: 1, sample_quality: 0, usage: 0, bind_flags: 0x20, cpu_access_flags: 0, misc_flags: 0 };
                let st_d = Tex2dDesc { width: w as u32, height: h as u32, mip_levels: 1, array_size: 1, format: 87, sample_count: 1, sample_quality: 0, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0 };
                let (mut t_rt, mut rtv, mut t_stage) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
                if ctex(dev, &rt_d, std::ptr::null(), &mut t_rt) >= 0 && !t_rt.is_null() { let _ = crtv(dev, t_rt, std::ptr::null(), &mut rtv); }
                let _ = ctex(dev, &st_d, std::ptr::null(), &mut t_stage);

                ok = ok && !srv_fg.is_null() && !srv_a.is_null() && !srv_cp.is_null()
                    && !rtv_a_gpu.is_null() && !srv_a_gpu.is_null()
                    && !srv_bg0.is_null() && !srv_wrap.is_null() && !srv_bg2.is_null()
                    && !srv_wide.is_null() && !rtv.is_null() && !t_stage.is_null();
                let inner = Self {
                    dev, ctx, vs, ps, ps_cp, cb, cb_cp, sampler,
                    t_fg, srv_fg, t_a, srv_a, t_cp, srv_cp,
                    t_a_gpu, rtv_a_gpu, srv_a_gpu,
                    t_bg0, srv_bg0, t_wrap, srv_wrap, t_bg2, srv_bg2, t_wide, srv_wide,
                    t_rt, rtv, t_stage, width: w, height: h, vs_bytes: vs_bc.len(), ps_bytes: ps_bc.len(),
                    adapter_name, vendor_id,
                };
                if !ok { return Err("D3D11 resource creation incomplete".to_string()); }
                Ok(inner)
            }
        }

        pub fn upload_clean_plate(&self, cp_rgba: &[u8]) -> Result<(), String> {
            let need = self.width * self.height * 4;
            if cp_rgba.len() < need {
                return Err("D3D11 clean plate buffer too small".to_string());
            }
            type FnUpd = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
            let upd: FnUpd = unsafe { vfn(self.ctx, 48) };
            unsafe {
                upd(self.ctx, self.t_cp, 0, std::ptr::null(), cp_rgba.as_ptr() as *const c_void, (self.width * 4) as u32, 0);
            }
            Ok(())
        }

        unsafe fn map_write_tex_rows(&self, tex: *mut c_void, src: *const u8, row_bytes: usize) -> Result<(), String> {
            type FnMap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubresource) -> i32;
            type FnUnmap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
            let map: FnMap = vfn(self.ctx, 14);
            let unmap: FnUnmap = vfn(self.ctx, 15);
            let mut m = MappedSubresource { p_data: std::ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
            let hr = map(self.ctx, tex, 0, 4 /* MAP_WRITE_DISCARD */, 0, &mut m);
            if hr < 0 || m.p_data.is_null() {
                return Err(format!("D3D11 dynamic Map failed hr=0x{:08X}", hr as u32));
            }
            let pitch = m.row_pitch as usize;
            if pitch < row_bytes {
                unmap(self.ctx, tex, 0);
                return Err(format!("D3D11 dynamic Map row_pitch {pitch} < row_bytes {row_bytes}"));
            }
            if pitch == row_bytes {
                // SAFETY: caller guarantees `src` holds `row_bytes * self.height` bytes and driver mapped `pitch * height`.
                std::ptr::copy_nonoverlapping(src, m.p_data, row_bytes * self.height);
            } else {
                for y in 0..self.height {
                    // SAFETY: `pitch >= row_bytes`; row slices are disjoint within mapped texture.
                    std::ptr::copy_nonoverlapping(src.add(y * row_bytes), m.p_data.add(y * pitch), row_bytes);
                }
            }
            unmap(self.ctx, tex, 0);
            Ok(())
        }

        unsafe fn map_write_cb<T>(&self, buf: *mut c_void, val: &T) -> Result<(), String> {
            type FnMap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubresource) -> i32;
            type FnUnmap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
            let map: FnMap = vfn(self.ctx, 14);
            let unmap: FnUnmap = vfn(self.ctx, 15);
            let mut m = MappedSubresource { p_data: std::ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
            let hr = map(self.ctx, buf, 0, 4 /* MAP_WRITE_DISCARD */, 0, &mut m);
            if hr < 0 || m.p_data.is_null() {
                return Err(format!("D3D11 CB Map failed hr=0x{:08X}", hr as u32));
            }
            // SAFETY: `val` is a valid initialized CB struct and D3D11 constant buffer size >= `size_of::<T>()`.
            std::ptr::copy_nonoverlapping(val as *const T as *const u8, m.p_data, std::mem::size_of::<T>());
            unmap(self.ctx, buf, 0);
            Ok(())
        }

        pub fn upload_bg_layers_wide(&self, bg0: &[u8], wrap: &[u8], wide: &[u8], l2_opt: Option<&[u8]>) -> Result<(), String> {
            let need = self.width * self.height * 4;
            if bg0.len() < need || wrap.len() < need || wide.len() < need {
                return Err("D3D11 bg buffer too small".to_string());
            }
            type FnUpd = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
            let upd: FnUpd = unsafe { vfn(self.ctx, 48) };
            let pitch = (self.width * 4) as u32;
            unsafe {
                upd(self.ctx, self.t_bg0, 0, std::ptr::null(), bg0.as_ptr() as *const c_void, pitch, 0);
                upd(self.ctx, self.t_wrap, 0, std::ptr::null(), wrap.as_ptr() as *const c_void, pitch, 0);
                upd(self.ctx, self.t_wide, 0, std::ptr::null(), wide.as_ptr() as *const c_void, pitch, 0);
                if let Some(l2) = l2_opt {
                    if l2.len() >= need {
                        upd(self.ctx, self.t_bg2, 0, std::ptr::null(), l2.as_ptr() as *const c_void, pitch, 0);
                    }
                }
            }
            Ok(())
        }

        unsafe fn run_comp_draw(&self, alpha_srv: *mut c_void, u: &CutoutCompUniforms, out_bgra: &mut [u8]) -> Result<(), String> {
            let cb = CutoutCb {
                texel: [1.0 / self.width.max(1) as f32, 1.0 / self.height.max(1) as f32],
                light_wrap: u.light_wrap, wrap_wide: u.wrap_wide,
                harmonize: u.harmonize, exposure_match: u.exposure_match,
                rim_relight: u.rim_relight, contact_shadow: u.contact_shadow,
                film_grain: u.film_grain, vignette: u.vignette,
                decontam: u.decontam, wall_spill: u.wall_spill_suppress,
                edge_sharpen: u.edge_sharpen, fg_luma_mean: u.fg_luma_mean,
                bg_luma_target: u.bg_luma_target, has_l2: if u.has_l2 { 1.0 } else { 0.0 },
                parallax_uv: [u.parallax_dx / self.width.max(1) as f32, u.parallax_dy / self.height.max(1) as f32],
                key_dir: u.key_dir,
                bg_amb: [u.bg_ambient_lin[0], u.bg_ambient_lin[1], u.bg_ambient_lin[2], 1.0],
                bg_blk: [u.bg_black_lin[0], u.bg_black_lin[1], u.bg_black_lin[2], 1.0],
                sector_left: [u.sector_left_lin[0], u.sector_left_lin[1], u.sector_left_lin[2], 1.0],
                sector_right: [u.sector_right_lin[0], u.sector_right_lin[1], u.sector_right_lin[2], 1.0],
                orig_wall: [u.orig_wall_rgb[0], u.orig_wall_rgb[1], u.orig_wall_rgb[2], u.frame_idx as f32],
                face_rect: u.face_rect,
                sub_offset: [u.subject_offset_x, u.subject_offset_y],
                sub_inv_scale: 1.0 / u.subject_scale.clamp(0.45, 1.80), pad_sub: 0.0,
            };
            self.map_write_cb(self.cb, &cb)?;

            type FnSetSrv = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
            type FnSetPs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
            type FnSetSamp = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
            type FnSetVs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
            type FnDraw = unsafe extern "system" fn(*mut c_void, u32, u32);
            type FnMap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubresource) -> i32;
            type FnUnmap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
            type FnSetCb = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
            type FnSetTopo = unsafe extern "system" fn(*mut c_void, u32);
            type FnSetRt = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void);
            type FnSetVp = unsafe extern "system" fn(*mut c_void, u32, *const Viewport);
            type FnCopy = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);

            let vp = Viewport { top_left_x: 0.0, top_left_y: 0.0, width: self.width as f32, height: self.height as f32, min_depth: 0.0, max_depth: 1.0 };
            let set_topo: FnSetTopo = vfn(self.ctx, 24); let set_vp: FnSetVp = vfn(self.ctx, 44);
            let set_rt: FnSetRt = vfn(self.ctx, 33); let set_vs: FnSetVs = vfn(self.ctx, 11);
            let set_ps: FnSetPs = vfn(self.ctx, 9); let set_cb: FnSetCb = vfn(self.ctx, 16);
            let set_samp: FnSetSamp = vfn(self.ctx, 10); let set_srv: FnSetSrv = vfn(self.ctx, 8);
            let draw: FnDraw = vfn(self.ctx, 13); let copy: FnCopy = vfn(self.ctx, 47);
            let map: FnMap = vfn(self.ctx, 14); let unmap: FnUnmap = vfn(self.ctx, 15);

            set_topo(self.ctx, 4); set_vp(self.ctx, 1, &vp);
            set_rt(self.ctx, 1, &self.rtv, std::ptr::null_mut());
            set_vs(self.ctx, self.vs, std::ptr::null(), 0);
            set_ps(self.ctx, self.ps, std::ptr::null(), 0);
            set_cb(self.ctx, 0, 1, &self.cb);
            set_samp(self.ctx, 0, 1, &self.sampler);
            let srvs = [self.srv_fg, alpha_srv, self.srv_bg0, self.srv_wrap, self.srv_bg2, self.srv_wide];
            set_srv(self.ctx, 0, 6, srvs.as_ptr());
            draw(self.ctx, 3, 0);

            // Unbind SRVs cleanly so subsequent RTV writes never trigger D3D11 hazards.
            let nulls = [std::ptr::null_mut(); 6];
            set_srv(self.ctx, 0, 6, nulls.as_ptr());

            copy(self.ctx, self.t_stage, self.t_rt);
            let mut mapped = MappedSubresource { p_data: std::ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
            let hr = map(self.ctx, self.t_stage, 0, 1, 0, &mut mapped);
            if hr < 0 || mapped.p_data.is_null() {
                return Err(format!("D3D11 Map staging failed hr=0x{:08X}", hr as u32));
            }
            let row_bytes = self.width * 4;
            let src_pitch = mapped.row_pitch as usize;
            let need_out = row_bytes.saturating_mul(self.height);
            if src_pitch < row_bytes || out_bgra.len() < need_out {
                unmap(self.ctx, self.t_stage, 0);
                return Err(format!("D3D11 staging bounds invalid: pitch={src_pitch} row={row_bytes} out={}", out_bgra.len()));
            }
            if src_pitch == row_bytes {
                // SAFETY: `src_pitch == row_bytes` and `out_bgra.len() >= row_bytes * self.height`.
                std::ptr::copy_nonoverlapping(mapped.p_data, out_bgra.as_mut_ptr(), need_out);
            } else {
                for y in 0..self.height {
                    // SAFETY: `src_pitch >= row_bytes`; row `y` is within mapped staging texture.
                    let src_row = std::slice::from_raw_parts(mapped.p_data.add(y * src_pitch), row_bytes);
                    out_bgra[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src_row);
                }
            }
            unmap(self.ctx, self.t_stage, 0);
            Ok(())
        }

        pub fn composite_to_bgra(&self, fg_rgba: &[u8], alpha_f32: &[f32], u: &CutoutCompUniforms, out_bgra: &mut [u8]) -> Result<(), String> {
            let px = self.width * self.height;
            if fg_rgba.len() < px * 4 || alpha_f32.len() < px || out_bgra.len() < px * 4 {
                return Err("D3D11 composite buffer too small".to_string());
            }
            unsafe {
                self.map_write_tex_rows(self.t_fg, fg_rgba.as_ptr(), self.width * 4)?;
                self.map_write_tex_rows(self.t_a, alpha_f32.as_ptr() as *const u8, self.width * 4)?;
                self.run_comp_draw(self.srv_a, u, out_bgra)
            }
        }

        pub fn composite_clean_plate_gpu_to_bgra(&self, fg_rgba: &[u8], gain: [f32; 3], u: &CutoutCompUniforms, out_bgra: &mut [u8]) -> Result<(), String> {
            let px = self.width * self.height;
            if fg_rgba.len() < px * 4 || out_bgra.len() < px * 4 {
                return Err("D3D11 GPU clean-plate buffer too small".to_string());
            }
            unsafe {
                self.map_write_tex_rows(self.t_fg, fg_rgba.as_ptr(), self.width * 4)?;
                let cb_cp = MatteCpCb { gain_rgb: [gain[0].clamp(0.75, 1.35), gain[1].clamp(0.75, 1.35), gain[2].clamp(0.75, 1.35), 0.0] };
                self.map_write_cb(self.cb_cp, &cb_cp)?;

                type FnSetSrv = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                type FnSetPs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
                type FnSetSamp = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                type FnSetVs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
                type FnDraw = unsafe extern "system" fn(*mut c_void, u32, u32);
                type FnSetCb = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                type FnSetTopo = unsafe extern "system" fn(*mut c_void, u32);
                type FnSetRt = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void);
                type FnSetVp = unsafe extern "system" fn(*mut c_void, u32, *const Viewport);

                let set_topo: FnSetTopo = vfn(self.ctx, 24); let set_vp: FnSetVp = vfn(self.ctx, 44);
                let set_rt: FnSetRt = vfn(self.ctx, 33); let set_vs: FnSetVs = vfn(self.ctx, 11);
                let set_ps: FnSetPs = vfn(self.ctx, 9); let set_cb: FnSetCb = vfn(self.ctx, 16);
                let set_samp: FnSetSamp = vfn(self.ctx, 10); let set_srv: FnSetSrv = vfn(self.ctx, 8);
                let draw: FnDraw = vfn(self.ctx, 13);

                let null_srvs = [std::ptr::null_mut(); 6];
                set_srv(self.ctx, 0, 6, null_srvs.as_ptr());
                let vp = Viewport { top_left_x: 0.0, top_left_y: 0.0, width: self.width as f32, height: self.height as f32, min_depth: 0.0, max_depth: 1.0 };
                set_topo(self.ctx, 4); set_vp(self.ctx, 1, &vp);
                set_rt(self.ctx, 1, &self.rtv_a_gpu, std::ptr::null_mut());
                set_vs(self.ctx, self.vs, std::ptr::null(), 0);
                set_ps(self.ctx, self.ps_cp, std::ptr::null(), 0);
                set_cb(self.ctx, 0, 1, &self.cb_cp);
                set_samp(self.ctx, 0, 1, &self.sampler);
                let srvs_cp = [self.srv_fg, self.srv_cp];
                set_srv(self.ctx, 0, 2, srvs_cp.as_ptr());
                draw(self.ctx, 3, 0);

                // Unbind rtv_a_gpu before binding srv_a_gpu in the composite pass!
                let null_rt: *mut c_void = std::ptr::null_mut();
                set_rt(self.ctx, 1, &null_rt, std::ptr::null_mut());
                self.run_comp_draw(self.srv_a_gpu, u, out_bgra)
            }
        }
    }

    impl Drop for D3d11CompositorInner {
        fn drop(&mut self) {
            unsafe {
                rel(self.t_stage); rel(self.rtv); rel(self.t_rt);
                rel(self.srv_a_gpu); rel(self.rtv_a_gpu); rel(self.t_a_gpu);
                rel(self.srv_cp); rel(self.t_cp);
                rel(self.srv_wide); rel(self.t_wide);
                rel(self.srv_bg2); rel(self.t_bg2);
                rel(self.srv_wrap); rel(self.t_wrap);
                rel(self.srv_bg0); rel(self.t_bg0);
                rel(self.srv_a); rel(self.t_a);
                rel(self.srv_fg); rel(self.t_fg);
                rel(self.sampler); rel(self.cb_cp); rel(self.cb);
                rel(self.ps_cp); rel(self.ps); rel(self.vs);
                rel(self.ctx); rel(self.dev);
            }
        }
    }

    pub fn bench_d3d11_sm50(w: u32, h: u32) -> D3d11CutoutBench {
        let comp = match D3d11CompositorInner::try_new(w as usize, h as usize) {
            Ok(c) => c,
            Err(e) => return D3d11CutoutBench { note: e, ..Default::default() },
        };
        let px = (w as usize) * (h as usize);
        let bg = vec![64u8; px * 4];
        let fg = vec![180u8; px * 4];
        let alpha = vec![0.5f32; px];
        let mut out = vec![0u8; px * 4];
        let _ = comp.upload_bg_layers_wide(&bg, &bg, &bg, None);
        let u = CutoutCompUniforms::from_settings(
            &CutoutOpticalSettings::default(), &BgLightProbe8::default(),
            [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 0, false, false,
        );
        let _ = comp.composite_to_bgra(&fg, &alpha, &u, &mut out);
        let t0 = Instant::now();
        let mut ok_draw = true;
        for _ in 0..6 {
            if comp.composite_to_bgra(&fg, &alpha, &u, &mut out).is_err() { ok_draw = false; break; }
        }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0 / 6.0).max(0.05);
        D3d11CutoutBench {
            compiled_ok: ok_draw, adapter_ok: true,
            adapter_name: comp.adapter_name.clone(), vendor_id: comp.vendor_id,
            frame_ms: ms, fps: 1000.0 / ms,
            note: format!("SM5.0 VS+PS ({}/{} B) | {} | {}x{} dynamic draw+readback {:.2} ms/frame", comp.vs_bytes, comp.ps_bytes, comp.adapter_name, w, h, ms),
        }
    }
}

pub struct D3d11CutoutCompositor {
    #[cfg(windows)]
    inner: d3d11_cutout::D3d11CompositorInner,
    pub width: usize,
    pub height: usize,
    pub bg_uploaded: bool,
    pub has_clean_plate_gpu: bool,
}

impl D3d11CutoutCompositor {
    pub fn try_new(w: usize, h: usize) -> Result<Self, String> {
        if w < 2 || h < 2 || (w & 1) != 0 || (h & 1) != 0 || w > 16384 || h > 16384 {
            return Err(format!("invalid D3D11 compositor dims {w}x{h} (must be even 2..=16384)"));
        }
        #[cfg(windows)]
        {
            let inner = d3d11_cutout::D3d11CompositorInner::try_new(w, h)?;
            Ok(Self { inner, width: w, height: h, bg_uploaded: false, has_clean_plate_gpu: false })
        }
        #[cfg(not(windows))]
        { let _ = (w, h); Err("Windows D3D11 unavailable".to_string()) }
    }

    pub fn upload_bg_layers_wide(&mut self, bg0: &[u8], wrap: &[u8], wide: &[u8], l2_opt: Option<&[u8]>) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.upload_bg_layers_wide(bg0, wrap, wide, l2_opt)?;
            self.bg_uploaded = true;
            Ok(())
        }
        #[cfg(not(windows))]
        { let _ = (bg0, wrap, wide, l2_opt); Err("Windows D3D11 unavailable".to_string()) }
    }

    pub fn upload_bg_layers(&mut self, bg0: &[u8], wrap: &[u8], l2_opt: Option<&[u8]>) -> Result<(), String> {
        self.upload_bg_layers_wide(bg0, wrap, wrap, l2_opt)
    }

    pub fn upload_clean_plate(&mut self, cp_rgba: &[u8]) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.upload_clean_plate(cp_rgba)?;
            self.has_clean_plate_gpu = true;
            Ok(())
        }
        #[cfg(not(windows))]
        { let _ = cp_rgba; Err("Windows D3D11 unavailable".to_string()) }
    }

    pub fn composite_to_bgra(&self, fg_rgba: &[u8], alpha_f32: &[f32], u: &CutoutCompUniforms, out_bgra: &mut [u8]) -> Result<(), String> {
        #[cfg(windows)]
        { self.inner.composite_to_bgra(fg_rgba, alpha_f32, u, out_bgra) }
        #[cfg(not(windows))]
        { let _ = (fg_rgba, alpha_f32, u, out_bgra); Err("Windows D3D11 unavailable".to_string()) }
    }

    pub fn composite_clean_plate_gpu_to_bgra(&self, fg_rgba: &[u8], gain: [f32; 3], u: &CutoutCompUniforms, out_bgra: &mut [u8]) -> Result<(), String> {
        #[cfg(windows)]
        {
            if !self.has_clean_plate_gpu {
                return Err("D3D11 clean plate not uploaded".to_string());
            }
            self.inner.composite_clean_plate_gpu_to_bgra(fg_rgba, gain, u, out_bgra)
        }
        #[cfg(not(windows))]
        { let _ = (fg_rgba, gain, u, out_bgra); Err("Windows D3D11 unavailable".to_string()) }
    }
}

pub fn probe_and_bench_d3d11_cutout(w: u32, h: u32) -> D3d11CutoutBench {
    #[cfg(windows)]
    { d3d11_cutout::bench_d3d11_sm50(w, h) }
    #[cfg(not(windows))]
    { let _ = (w, h); D3d11CutoutBench { note: "Windows D3D11 unavailable".to_string(), ..Default::default() } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_ref_produces_valid_bgra_nv12_and_p010() {
        let (w, h) = (64usize, 48usize);
        let fg = vec![190u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 12..36 { for x in 18..46 { alpha[y * w + x] = 1.0; } }
        let bg0 = vec![40u8; w * h * 4];
        let wrap = vec![60u8; w * h * 4];
        let mut l2 = vec![0u8; w * h * 4];
        for y in 34..48 { for x in 0..w { let p = (y * w + x) * 4; l2[p] = 10; l2[p + 1] = 200; l2[p + 2] = 30; l2[p + 3] = 255; } }
        let u = CutoutCompUniforms::from_settings(&CutoutOpticalSettings::default(), &BgLightProbe8::default(), [0.3, 0.2, 0.7, 0.5], [0.0, 0.0], 1, true, true);
        let mut bgra = vec![0u8; w * h * 4];
        let mut p010 = vec![0u8; w * h * 3];
        cutout_composite_frame_cpu_ref(&fg, &alpha, &bg0, &wrap, &l2, w, h, &u, Some(&mut bgra), Some(&mut p010));
        let p_bot = (42 * w + 32) * 4;
        assert!(bgra[p_bot + 1] > bgra[p_bot + 2] && bgra[p_bot + 1] > bgra[p_bot]);
        assert!(p010[0] != 0 || p010[1] != 0);
    }

    #[test]
    fn cuda_ptx_v13_strict_parity_all_features() {
        if CudaMiniRuntime::new().is_err() { return; }
        let _p010_check = CudaCutoutCompositor::try_new(128, 96, true).expect("CUDA PTX P010 load");
        let mut comp = CudaCutoutCompositor::try_new(128, 96, false).expect("CUDA PTX load");
        let (w, h) = (128usize, 96usize);
        let mut fg = vec![0u8; w * h * 4];
        let mut bg0 = vec![0u8; w * h * 4];
        let mut wrap = vec![0u8; w * h * 4];
        let mut wide = vec![0u8; w * h * 4];
        let mut l2 = vec![0u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                fg[p] = (140 + (x * 7) % 90) as u8; fg[p + 1] = (120 + (y * 5) % 80) as u8; fg[p + 2] = 110; fg[p + 3] = 255;
                bg0[p] = 35; bg0[p + 1] = 75; bg0[p + 2] = 150; bg0[p + 3] = 255;
                wrap[p] = 60; wrap[p + 1] = 110; wrap[p + 2] = 190; wrap[p + 3] = 255;
                wide[p] = 85; wide[p + 1] = 130; wide[p + 2] = 210; wide[p + 3] = 255;
                if y > 76 { l2[p] = 20; l2[p + 1] = 180; l2[p + 2] = 45; l2[p + 3] = 255; }
                if x > 36 && x < 92 && y > 18 && y < 80 { alpha[y * w + x] = 1.0; }
                else if x >= 32 && x <= 96 && y >= 14 && y <= 84 { alpha[y * w + x] = 0.45; }
            }
        }
        comp.upload_bg_layers_wide(&bg0, &wrap, &wide, Some(&l2)).expect("upload bg wide");
        let u = CutoutCompUniforms::from_settings(
            &CutoutOpticalSettings {
                film_grain: 0.22, decontam_strength: 0.85, wall_spill_suppress: 0.68,
                edge_sharpen: 0.38, harmonize_strength: 0.65, exposure_match: 0.60,
                wrap_wide_strength: 0.55, ..CutoutOpticalSettings::default()
            },
            &BgLightProbe8::default(), [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 5, true, false,
        ).with_subject_stats(0.42, [0.64, 0.60, 0.56]);
        comp.composite_to_dev_yuv(&fg, &alpha, &u, true).expect("cuda comp v13");
        let mut gpu_bgra = vec![0u8; w * h * 4];
        comp.download_bgra(&mut gpu_bgra).expect("dl bgra");

        let mut cpu_bgra = vec![0u8; w * h * 4];
        cutout_composite_frame_cpu_ref_wide(&fg, &alpha, &bg0, &wrap, &wide, &l2, w, h, &u, Some(&mut cpu_bgra), None);

        let max_diff = gpu_bgra.iter().zip(cpu_bgra.iter()).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(255);
        assert!(max_diff <= 3, "v1.3 GPU/CPU strict parity failed: max_diff={max_diff}");
    }

    #[test]
    fn cuda_ptx_v14_strict_parity_all_features() {
        if CudaMiniRuntime::new().is_err() { return; }
        let (w, h) = (160usize, 120usize);
        let mut comp = CudaCutoutCompositor::try_new(w, h, false).expect("CUDA PTX v1.4 load");
        let mut fg = vec![0u8; w * h * 4];
        let mut bg0 = vec![0u8; w * h * 4];
        let mut wrap = vec![0u8; w * h * 4];
        let mut wide = vec![0u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                fg[p] = (110 + (x * 5) % 120) as u8;
                fg[p + 1] = (100 + (y * 3) % 110) as u8;
                fg[p + 2] = 95;
                fg[p + 3] = 255;
                bg0[p] = 40; bg0[p + 1] = 80; bg0[p + 2] = 160; bg0[p + 3] = 255;
                wrap[p] = 65; wrap[p + 1] = 115; wrap[p + 2] = 195; wrap[p + 3] = 255;
                wide[p] = 85; wide[p + 1] = 135; wide[p + 2] = 215; wide[p + 3] = 255;
                let dx = (x as f32 - 80.0) / 34.0;
                let dy = (y as f32 - 60.0) / 42.0;
                let d = (dx * dx + dy * dy).sqrt();
                alpha[y * w + x] = ((1.08 - d) / 0.16).clamp(0.0, 1.0);
            }
        }
        comp.upload_bg_layers_wide(&bg0, &wrap, &wide, None).expect("upload");
        let u = CutoutCompUniforms::from_settings(
            &CutoutOpticalSettings {
                film_grain: 0.18, decontam_strength: 0.85, wall_spill_suppress: 0.65,
                edge_sharpen: 0.35, harmonize_strength: 0.60, exposure_match: 0.55,
                wrap_wide_strength: 0.50, contact_shadow: 0.65,
                subject_scale: 0.88, subject_offset_x: 0.06, subject_offset_y: -0.04,
                ..CutoutOpticalSettings::default()
            },
            &BgLightProbe8::default(), [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 7, false, false,
        ).with_subject_stats(0.36, [0.62, 0.58, 0.54]);
        comp.composite_to_dev_yuv(&fg, &alpha, &u, true).expect("cuda v14 comp");
        let mut gpu = vec![0u8; w * h * 4];
        comp.download_bgra(&mut gpu).expect("dl");
        let mut cpu = vec![0u8; w * h * 4];
        cutout_composite_frame_cpu_ref_wide(&fg, &alpha, &bg0, &wrap, &wide, &[], w, h, &u, Some(&mut cpu), None);
        let max_diff = gpu.iter().zip(cpu.iter()).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(255);
        assert!(max_diff <= 3, "v1.4 bilinear+3tap shadow GPU/CPU parity failed: max_diff={max_diff}");
    }

    #[test]
    fn cuda_gpu_zero_stall_alpha_qp_matches_cpu() {
        if CudaMiniRuntime::new().is_err() { return; }
        let (w, h) = (320usize, 192usize);
        let mut comp = CudaCutoutCompositor::try_new(w, h, false).expect("cuda init");
        let mut fg = vec![0u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                if x >= 110 && x < 210 && y >= 28 && y < 180 {
                    fg[p] = 210; fg[p + 1] = 160; fg[p + 2] = 130; alpha[y * w + x] = 1.0;
                } else {
                    fg[p] = 150; fg[p + 1] = 148; fg[p + 2] = 142;
                }
                fg[p + 3] = 255;
            }
        }
        let face = [0.38f32, 0.16, 0.62, 0.44];
        let u = CutoutCompUniforms::from_settings(&CutoutOpticalSettings::default(), &BgLightProbe8::default(), face, [0.0, 0.0], 0, false, false);
        comp.composite_to_dev_yuv(&fg, &alpha, &u, false).expect("upload fg+alpha");
        let mut gpu_qp = Vec::new();
        let (gst, bnd_pct, fg_lum, wall) = comp.compute_alpha_qp_and_stats_gpu(face, 32, true, 0.35, &mut gpu_qp).expect("gpu qp");
        let (cpu_qp, _cst) = crate::hyper_cutout_core::build_alpha_driven_qp_delta_map(&alpha, w, h, &[face], 32, true, 0.35);
        assert_eq!(gpu_qp.len(), cpu_qp.len());
        let exact = gpu_qp.iter().zip(cpu_qp.iter()).filter(|(a, b)| a == b).count();
        let ratio = exact as f32 / cpu_qp.len().max(1) as f32;
        assert!(ratio >= 0.99, "GPU Alpha-QP parity {ratio:.3} < 0.99 (gst={gst:?})");
        assert!(bnd_pct > 0.0 && fg_lum > 0.25 && (wall[0] - 150.0 / 255.0).abs() < 0.05);
    }

    #[test]
    fn cuda_gpu_adaptive_matte_and_slide_blur_run() {
        if CudaMiniRuntime::new().is_err() { return; }
        let (w, h) = (160usize, 120usize);
        let mut comp = CudaCutoutCompositor::try_new(w, h, false).expect("cuda init");
        let mut fg = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                if x >= 56 && x < 104 && y >= 22 && y < 108 {
                    fg[p] = 220; fg[p + 1] = 165; fg[p + 2] = 135;
                } else {
                    fg[p] = 140; fg[p + 1] = 145; fg[p + 2] = 152;
                }
                fg[p + 3] = 255;
            }
        }
        let face = [0.40f32, 0.18, 0.60, 0.46];
        let (bg_p, fg_p) = crate::hyper_cutout_matte::extract_adaptive_color_models(&fg, face, w, h);
        comp.compute_adaptive_matte_gpu(&fg, &bg_p, &fg_p, face, 0, 0.1, 0.1).expect("gpu adaptive");
        comp.upload_and_blur_video_bg_gpu(&fg, 4).expect("o1 sliding blur");
        let mut qp = Vec::new();
        let (st, _, _, _) = comp.compute_alpha_qp_and_stats_gpu(face, 32, false, 0.3, &mut qp).expect("qp after adaptive");
        assert!(st.bg_blocks > 0 && st.face_blocks > 0);
    }

    #[test]
    fn cuda_gpu_matte_choke_and_blur_kernels_run() {
        if CudaMiniRuntime::new().is_err() { return; }
        let (w, h) = (128usize, 96usize);
        let mut comp = CudaCutoutCompositor::try_new(w, h, false).expect("cuda init");
        let mut cp = vec![0u8; w * h * 4];
        for i in 0..(w * h) { cp[i * 4] = 175; cp[i * 4 + 1] = 180; cp[i * 4 + 2] = 190; cp[i * 4 + 3] = 255; }
        let mut fg = cp.clone();
        for y in 20..76 { for x in 42..86 { let p = (y * w + x) * 4; fg[p] = 215; fg[p + 1] = 135; fg[p + 2] = 105; } }
        comp.upload_clean_plate(&cp).expect("upload cp");
        let mut alpha0 = vec![0.0f32; w * h];
        comp.compute_clean_plate_matte_gpu(&fg, Some(&mut alpha0)).expect("gpu matte f0");
        comp.apply_alpha_choke_feather_gpu(0.25, 0.20).expect("gpu choke/feather");
        comp.upload_and_blur_video_bg_gpu(&fg, 3).expect("gpu blur");
        let u = CutoutCompUniforms::from_settings(&CutoutOpticalSettings::default(), &BgLightProbe8::default(), [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 1, false, false);
        comp.composite_from_dev_yuv(&u, true).expect("gpu comp from dev");
        let mut out = vec![0u8; w * h * 4];
        comp.download_bgra(&mut out).expect("dl bgra");
        assert!(alpha0[48 * w + 64] > 0.85 && out[48 * w * 4 + 64 * 4 + 3] == 255);
    }

    #[test]
    fn d3d11_sm50_real_compositor_renders_pixels() {
        let rep = probe_and_bench_d3d11_cutout(320, 180);
        #[cfg(windows)]
        {
            assert!(rep.compiled_ok, "D3D11 SM5.0 failed: {}", rep.note);
            let mut dc = D3d11CutoutCompositor::try_new(128, 96).expect("d3d11 init");
            let bg = vec![30u8; 128 * 96 * 4];
            let mut l2 = vec![0u8; 128 * 96 * 4];
            for y in 72..96 { for x in 0..128 { let p = (y * 128 + x) * 4; l2[p] = 10; l2[p + 1] = 210; l2[p + 2] = 30; l2[p + 3] = 255; } }
            let fg = vec![190u8; 128 * 96 * 4];
            let alpha = vec![1.0f32; 128 * 96];
            dc.upload_bg_layers_wide(&bg, &bg, &bg, Some(&l2)).expect("d3d11 upload bg");
            let u = CutoutCompUniforms::from_settings(&CutoutOpticalSettings::default(), &BgLightProbe8::default(), [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 0, true, false);
            let mut out = vec![0u8; 128 * 96 * 4];
            dc.composite_to_bgra(&fg, &alpha, &u, &mut out).expect("d3d11 draw");
            let p_bot = (84 * 128 + 64) * 4;
            assert!(out[p_bot + 1] > out[p_bot + 2] && out[p_bot + 1] > out[p_bot], "D3D11 L2 green failed");
        }
        let _ = rep;
    }

    #[test]
    fn d3d11_gpu_clean_plate_and_fast_nv12_parity() {
        let (w, h) = (128usize, 96usize);
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                bgra[p] = ((x * 2) % 256) as u8;
                bgra[p + 1] = ((y * 2 + x) % 256) as u8;
                bgra[p + 2] = ((y * 3) % 256) as u8;
                bgra[p + 3] = 255;
            }
        }
        let mut nv12_fast = vec![0u8; w * h + w * (h / 2)];
        bgra_to_nv12_bt709(&bgra, w, h, &mut nv12_fast);
        let mut max_y_diff = 0u8;
        for i in 0..(w * h) {
            let p = i * 4;
            let b = bgra[p] as f32 / 255.0;
            let g = bgra[p + 1] as f32 / 255.0;
            let r = bgra[p + 2] as f32 / 255.0;
            let ref_y = (16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)).round().clamp(16.0, 235.0) as u8;
            max_y_diff = max_y_diff.max(nv12_fast[i].abs_diff(ref_y));
        }
        assert!(max_y_diff <= 2, "integer BT.709 NV12 Y max_diff={max_y_diff}");

        #[cfg(windows)]
        if let Ok(mut dc) = D3d11CutoutCompositor::try_new(w, h) {
            let bg = vec![40u8; w * h * 4];
            let cp = vec![160u8; w * h * 4];
            let mut fg = cp.clone();
            for y in 20..76 {
                for x in 42..86 {
                    let p = (y * w + x) * 4;
                    fg[p] = 215; fg[p + 1] = 120; fg[p + 2] = 95;
                }
            }
            dc.upload_bg_layers_wide(&bg, &bg, &bg, None).expect("d3d11 bg");
            dc.upload_clean_plate(&cp).expect("d3d11 cp");
            let u = CutoutCompUniforms::from_settings(
                &CutoutOpticalSettings::default(), &BgLightProbe8::default(),
                [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 0, false, false,
            );
            let mut out = vec![0u8; w * h * 4];
            dc.composite_clean_plate_gpu_to_bgra(&fg, [1.0, 1.0, 1.0], &u, &mut out).expect("d3d11 cp gpu");
            let pc = (48 * w + 64) * 4;
            let pb = (8 * w + 8) * 4;
            assert!(out[pc + 2] > out[pb + 2] + 60, "D3D11 GPU clean-plate subject should key cleanly");
        }
    }
}

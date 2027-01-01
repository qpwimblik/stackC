//! Hyper-Focal Retinotopic Vision, 4D Glome `S^3` Conformal Visual Descriptors,
//! Confocal Dual-Pole Attention, `BalTrit64` 2.0 bpw Signatures, `Poly4` Snake Tokens,
//! and Closed-Loop Visual Fitness Oracles for AlphaEvolve.
//!
//! Pure-Rust leaf module (`std`-only, zero external crates, zero `.unwrap()`/`.expect()` in
//! non-test paths, zero dependency cycles).

use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
use crate::ecstatica_models::{ModelKind, ModelSceneState};
use crate::hf_tspline_core::hf_4d_glome_lift_8x_soa_f32;
use crate::hyperfocal::{hf_4d_glome_lift_f32, hf_asinh_fast_f32, hf_view_lod_f32, hf_z_encode_f32};

#[derive(Clone, Debug)]
pub struct HfVisionConfig {
    pub foveal_focus: f32,
    pub glome_scale: f32,
    pub trit_deadzone: f32,
    pub seam_weight: f32,
    pub dual_pole_sep: f32,
    pub snake_ring_bias: f32,
}

impl Default for HfVisionConfig {
    fn default() -> Self {
        Self {
            foveal_focus: 8.0444,
            glome_scale: 0.7773,
            trit_deadzone: 0.1948,
            seam_weight: 0.5982,
            dual_pole_sep: 0.4500,
            snake_ring_bias: 0.5611,
        }
    }
}

impl HfVisionConfig {
    pub fn from_genome(g: &[f64; 6]) -> Self {
        Self {
            foveal_focus: (g[0] as f32).clamp(2.0, 28.0),
            glome_scale: (g[1] as f32).clamp(0.20, 1.50),
            trit_deadzone: (g[2] as f32).clamp(0.02, 0.30),
            seam_weight: (g[3] as f32).clamp(0.10, 0.70),
            dual_pole_sep: (g[4] as f32).clamp(0.12, 0.50),
            snake_ring_bias: (g[5] as f32).clamp(0.10, 0.90),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HfDualPoleSaliency {
    pub pole1: [f32; 2],
    pub pole2: [f32; 2],
    pub separation: f32,
    pub ellipse_energy: f32,
    pub hyperbola_split: f32,
    pub z_edge_sharpness: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HfVisualSignature {
    pub trit64: BalTrit64,
    pub seam_trit64: BalTrit64,
    pub glome_mean_w: f32,
    pub glome_eq_ratio: f32,
    pub active_trits: u32,
}

impl HfVisualSignature {
    #[inline]
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        self.trit64.cosine_f32(other.trit64)
    }

    #[inline]
    pub fn conflict_ratio(&self, other: &Self) -> f32 {
        let union = (self.trit64.pos | self.trit64.neg | other.trit64.pos | other.trit64.neg).count_ones();
        if union == 0 {
            return 0.0;
        }
        let conflicts = self.trit64.sign_conflict_mask(other.trit64).count_ones();
        conflicts as f32 / union as f32
    }

    #[inline]
    pub fn seam_conflict_ratio(&self, other: &Self) -> f32 {
        let union = (self.seam_trit64.pos
            | self.seam_trit64.neg
            | other.seam_trit64.pos
            | other.seam_trit64.neg)
            .count_ones();
        if union == 0 {
            return 0.0;
        }
        let diff = (self.seam_trit64.pos ^ other.seam_trit64.pos)
            | (self.seam_trit64.neg ^ other.seam_trit64.neg);
        diff.count_ones() as f32 / union as f32
    }
}

#[derive(Clone, Debug, Default)]
pub struct HfFrameVisionMetrics {
    pub width: usize,
    pub height: usize,
    pub foveal_psnr_db: f32,
    pub uniform_psnr_db: f32,
    pub foveal_gain_db: f32,
    pub foveal_ssim: f32,
    pub seam_ratio: f32,
    pub seam_free_score: f32,
    pub glome_contrast: f32,
    pub dual_pole: HfDualPoleSaliency,
    pub snake_locality_gain: f32,
    pub compression_ratio: f32,
    pub signature: HfVisualSignature,
    pub overall_score: f64,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct HfVisionOracleReport {
    pub score: f64,
    pub foveal_gain_db: f32,
    pub clean_seam_free: f32,
    pub injected_seam_detect: f32,
    pub trit_conflict_detect: f32,
    pub dual_pole_sep: f32,
    pub snake_locality_gain: f32,
    pub elapsed_ms: f64,
    pub summary: String,
}

// ===========================================================================
// 1. Bijective `asinh` Foveal Retinotopy & Separable Warp
// ===========================================================================

/// Forward bijective hyper-focal `asinh` retinotopic warp along 1D `[0, 1]` centered at `center`.
/// Smooth (`C^inf`) at `x == center` with zero log-polar singularity.
#[inline]
pub fn hf_foveal_warp_1d(x: f32, center: f32, focus: f32) -> f32 {
    let xc = x.clamp(0.0, 1.0);
    let c = center.clamp(0.02, 0.98);
    let k = focus.abs().max(0.25);
    let s_min = hf_asinh_fast_f32(-c * k);
    let s_max = hf_asinh_fast_f32((1.0 - c) * k);
    let denom = (s_max - s_min).max(1e-5);
    let s_x = hf_asinh_fast_f32((xc - c) * k);
    ((s_x - s_min) / denom).clamp(0.0, 1.0)
}

/// Exact analytical inverse of `hf_foveal_warp_1d` mapping warped token coordinate `u in [0, 1]`
/// back into image coordinate `x in [0, 1]`.
#[inline]
pub fn hf_foveal_inv_warp_1d(u: f32, center: f32, focus: f32) -> f32 {
    let uc = u.clamp(0.0, 1.0);
    let c = center.clamp(0.02, 0.98);
    let k = focus.abs().max(0.25);
    let s_min = hf_asinh_fast_f32(-c * k);
    let s_max = hf_asinh_fast_f32((1.0 - c) * k);
    let s = s_min + uc * (s_max - s_min);
    (c + s.sinh() / k).clamp(0.0, 1.0)
}

#[inline]
fn px_rgb_only(rgba8: &[u8], w: usize, h: usize, x: usize, y: usize) -> [f32; 3] {
    let xc = x.min(w.saturating_sub(1));
    let yc = y.min(h.saturating_sub(1));
    let idx = (yc * w + xc) * 4;
    if idx + 2 >= rgba8.len() {
        return [0.0; 3];
    }
    const INV_255: f32 = 1.0 / 255.0;
    [
        rgba8[idx] as f32 * INV_255,
        rgba8[idx + 1] as f32 * INV_255,
        rgba8[idx + 2] as f32 * INV_255,
    ]
}

#[inline]
fn px_rgb_luma(rgba8: &[u8], w: usize, h: usize, x: usize, y: usize) -> ([f32; 3], f32) {
    let rgb = px_rgb_only(rgba8, w, h, x, y);
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    (rgb, luma)
}

fn sample_bilinear_rgba(rgba8: &[u8], w: usize, h: usize, nx: f32, ny: f32) -> [f32; 3] {
    if w == 0 || h == 0 || rgba8.len() < w * h * 4 {
        return [0.0; 3];
    }
    let fx = (nx.clamp(0.0, 1.0) * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
    let fy = (ny.clamp(0.0, 1.0) * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = px_rgb_only(rgba8, w, h, x0, y0);
    let c10 = px_rgb_only(rgba8, w, h, x1, y0);
    let c01 = px_rgb_only(rgba8, w, h, x0, y1);
    let c11 = px_rgb_only(rgba8, w, h, x1, y1);
    let mut out = [0.0_f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + tx * (c10[ch] - c00[ch]);
        let bot = c01[ch] + tx * (c11[ch] - c01[ch]);
        out[ch] = top + ty * (bot - top);
    }
    out
}

// ===========================================================================
// 2. Confocal Dual-Pole Visual Saliency & Z-Edge Sharpness
// ===========================================================================

/// Locates primary and secondary visual attention poles `(pole1, pole2)` in `[0, 1]^2`
/// and scores confocal elliptic-hyperbolic object separation + logarithmic Z-depth edges.
pub fn detect_dual_pole_saliency(
    rgba8: &[u8],
    hf_zbuf: &[f32],
    w: usize,
    h: usize,
    min_sep: f32,
) -> HfDualPoleSaliency {
    if w < 8 || h < 8 || rgba8.len() < w * h * 4 {
        return HfDualPoleSaliency::default();
    }
    const GW: usize = 32;
    const GH: usize = 24;
    let has_z = hf_zbuf.len() >= w * h;
    let mut sal = [0.0_f32; GW * GH];
    let mut gx_pts = [0.0_f32; GW * GH];
    let mut gy_pts = [0.0_f32; GW * GH];

    let mut p1_idx = (GH / 2) * GW + (GW / 2);

    for gy in 0..GH {
        let py = ((gy as f32 + 0.5) / GH as f32 * (h - 1) as f32) as usize;
        let py_up = py.saturating_sub(2);
        let py_dn = (py + 2).min(h - 1);
        for gx in 0..GW {
            let px = ((gx as f32 + 0.5) / GW as f32 * (w - 1) as f32) as usize;
            let px_l = px.saturating_sub(2);
            let px_r = (px + 2).min(w - 1);
            let (rgb, l_c) = px_rgb_luma(rgba8, w, h, px, py);
            let (_, l_l) = px_rgb_luma(rgba8, w, h, px_l, py);
            let (_, l_r) = px_rgb_luma(rgba8, w, h, px_r, py);
            let (_, l_u) = px_rgb_luma(rgba8, w, h, px, py_up);
            let (_, l_d) = px_rgb_luma(rgba8, w, h, px, py_dn);
            let grad = (l_r - l_l).abs() + (l_d - l_u).abs();
            let cmax = rgb[0].max(rgb[1]).max(rgb[2]);
            let cmin = rgb[0].min(rgb[1]).min(rgb[2]);
            let chroma = cmax - cmin;
            let z_edge = if has_z {
                let z0 = hf_z_encode_f32(hf_zbuf[py * w + px].abs().max(0.05), 0.05, 4800.0, 1.4);
                let zl = hf_z_encode_f32(hf_zbuf[py * w + px_l].abs().max(0.05), 0.05, 4800.0, 1.4);
                let zu = hf_z_encode_f32(hf_zbuf[py_up * w + px].abs().max(0.05), 0.05, 4800.0, 1.4);
                (z0 - zl).abs() + (z0 - zu).abs()
            } else {
                0.0
            };
            // Edge gradient + chromatic salience + center-prior slight stabilization
            let nx = (px as f32) / ((w - 1) as f32);
            let ny = (py as f32) / ((h - 1) as f32);
            let s = 0.50 * grad + 0.30 * chroma + 0.20 * z_edge + 0.08 * l_c;
            let idx = gy * GW + gx;
            sal[idx] = s;
            gx_pts[idx] = nx;
            gy_pts[idx] = ny;
        }
    }

    // 3x3 separable [1,2,1] saliency smoothing prevents 1-pixel rim spikes from pulling poles off center.
    let mut smooth = [0.0_f32; GW * GH];
    let mut max_sm = -1.0_f32;
    for gy in 0..GH {
        let ym = gy.saturating_sub(1);
        let yp = (gy + 1).min(GH - 1);
        for gx in 0..GW {
            let xm = gx.saturating_sub(1);
            let xp = (gx + 1).min(GW - 1);
            let sm = (sal[ym * GW + xm]
                + 2.0 * sal[ym * GW + gx]
                + sal[ym * GW + xp]
                + 2.0 * sal[gy * GW + xm]
                + 4.0 * sal[gy * GW + gx]
                + 2.0 * sal[gy * GW + xp]
                + sal[yp * GW + xm]
                + 2.0 * sal[yp * GW + gx]
                + sal[yp * GW + xp])
                * (1.0 / 16.0);
            let idx = gy * GW + gx;
            smooth[idx] = sm;
            if sm > max_sm {
                max_sm = sm;
                p1_idx = idx;
            }
        }
    }

    let pole1 = [gx_pts[p1_idx], gy_pts[p1_idx]];
    let min_sep2 = min_sep.clamp(0.10, 0.65).powi(2);
    let mut best2_s = -1.0_f32;
    let mut p2_idx = (p1_idx + GW / 3) % (GW * GH);
    for idx in 0..(GW * GH) {
        let dx = gx_pts[idx] - pole1[0];
        let dy = gy_pts[idx] - pole1[1];
        if dx * dx + dy * dy >= min_sep2 && smooth[idx] > best2_s {
            best2_s = smooth[idx];
            p2_idx = idx;
        }
    }
    let pole2 = [gx_pts[p2_idx], gy_pts[p2_idx]];
    let sep = ((pole2[0] - pole1[0]).powi(2) + (pole2[1] - pole1[1]).powi(2)).sqrt();
    let half_c = (0.5 * sep).max(0.04);

    let mut total_s = 0.0_f32;
    let mut ell_s = 0.0_f32;
    let mut hyp_s = 0.0_f32;
    let mut hyp_n = 0.0_f32;
    let mut z_sharp_sum = 0.0_f32;

    for idx in 0..(GW * GH) {
        let s = sal[idx];
        total_s += s;
        let x = gx_pts[idx];
        let y = gy_pts[idx];
        let d1 = ((x - pole1[0]).powi(2) + (y - pole1[1]).powi(2)).sqrt();
        let d2 = ((x - pole2[0]).powi(2) + (y - pole2[1]).powi(2)).sqrt();
        let xi = (d1 + d2) / (2.0 * half_c);
        let eta = (d1 - d2) / (2.0 * half_c);
        if xi < 1.85 {
            ell_s += s;
        }
        if eta.abs() < 0.28 {
            hyp_s += s;
            hyp_n += 1.0;
        }
        z_sharp_sum += s * hf_view_lod_f32(xi * 18.0, 1.35, 1.45);
    }

    let ellipse_energy = if total_s > 1e-6 { (ell_s / total_s).clamp(0.0, 1.0) } else { 0.5 };
    let mean_all = total_s / (GW * GH) as f32;
    let mean_mid = if hyp_n > 0.0 { hyp_s / hyp_n } else { mean_all };
    let hyperbola_split = if mean_all > 1e-6 {
        (1.0 - (mean_mid / (mean_all * 1.45)).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let z_edge_sharpness = if total_s > 1e-6 {
        (z_sharp_sum / total_s).clamp(0.0, 1.0)
    } else {
        0.5
    };

    HfDualPoleSaliency {
        pole1,
        pole2,
        separation: sep,
        ellipse_energy,
        hyperbola_split,
        z_edge_sharpness,
    }
}

// ===========================================================================
// 3. Foveal Reconstruction, 4D Glome S^3 Signature & Seam Detector
// ===========================================================================

fn eval_foveal_vs_uniform(
    rgba8: &[u8],
    w: usize,
    h: usize,
    pole1: [f32; 2],
    focus: f32,
) -> ([[f32; 3]; 256], f32, f32, f32, f32) {
    let mut fov_grid = [[0.0_f32; 3]; 256];
    let mut uni_grid = [[0.0_f32; 3]; 256];
    if w == 0 || h == 0 {
        return (fov_grid, 0.0, 0.0, 0.0, 0.0);
    }
    let mut nx_fov_lut = [0.0_f32; 16];
    let mut ny_fov_lut = [0.0_f32; 16];
    for i in 0..16 {
        let t = (i as f32) / 15.0;
        nx_fov_lut[i] = hf_foveal_inv_warp_1d(t, pole1[0], focus);
        ny_fov_lut[i] = hf_foveal_inv_warp_1d(t, pole1[1], focus);
    }
    for gy in 0..16 {
        let v = (gy as f32) / 15.0;
        let ny_fov = ny_fov_lut[gy];
        for gx in 0..16 {
            let u = (gx as f32) / 15.0;
            let nx_fov = nx_fov_lut[gx];
            fov_grid[gy * 16 + gx] = sample_bilinear_rgba(rgba8, w, h, nx_fov, ny_fov);
            uni_grid[gy * 16 + gx] = sample_bilinear_rgba(rgba8, w, h, u, v);
        }
    }

    // Compare weighted reconstruction fidelity centered around the fovea (precomputed 1D warp & bilinear coord LUTs)
    let sw = w.min(80);
    let sh = h.min(48);
    let wm1 = (w - 1) as f32;
    let hm1 = (h - 1) as f32;
    let mut nx_lut = [0.0_f32; 80];
    let mut u_lut = [0.0_f32; 80];
    let mut rx_lut = [(0usize, 0usize, 0.0_f32); 80];
    let mut fx_lut = [(0usize, 0usize, 0.0_f32); 80];
    let mut ux_lut = [(0usize, 0usize, 0.0_f32); 80];
    for sx in 0..sw {
        let nx = (sx as f32 + 0.5) / sw as f32;
        let u_fov = hf_foveal_warp_1d(nx, pole1[0], focus);
        nx_lut[sx] = nx;
        u_lut[sx] = u_fov;

        let rfx = (nx.clamp(0.0, 1.0) * wm1).clamp(0.0, wm1);
        let rx0 = rfx.floor() as usize;
        rx_lut[sx] = (rx0, (rx0 + 1).min(w - 1), rfx - rx0 as f32);

        let ffx = (u_fov.clamp(0.0, 1.0) * 15.0).clamp(0.0, 15.0);
        let fx0 = ffx.floor() as usize;
        fx_lut[sx] = (fx0, (fx0 + 1).min(15), ffx - fx0 as f32);

        let ufx = (nx.clamp(0.0, 1.0) * 15.0).clamp(0.0, 15.0);
        let ux0 = ufx.floor() as usize;
        ux_lut[sx] = (ux0, (ux0 + 1).min(15), ufx - ux0 as f32);
    }
    let mut fov_mse = 0.0_f32;
    let mut uni_mse = 0.0_f32;
    let mut w_sum = 0.0_f32;
    let mut s_fov = 0.0_f32;

    for sy in 0..sh {
        let ny = (sy as f32 + 0.5) / sh as f32;
        let v_fov = hf_foveal_warp_1d(ny, pole1[1], focus);
        let dy = ny - pole1[1];
        let dy2 = dy * dy;

        let rfy = (ny.clamp(0.0, 1.0) * hm1).clamp(0.0, hm1);
        let ry0 = rfy.floor() as usize;
        let ry1 = (ry0 + 1).min(h - 1);
        let rty = rfy - ry0 as f32;

        let ffy = (v_fov.clamp(0.0, 1.0) * 15.0).clamp(0.0, 15.0);
        let fy0 = ffy.floor() as usize;
        let fy1 = (fy0 + 1).min(15);
        let fty = ffy - fy0 as f32;

        let ufy = (ny.clamp(0.0, 1.0) * 15.0).clamp(0.0, 15.0);
        let uy0 = ufy.floor() as usize;
        let uy1 = (uy0 + 1).min(15);
        let uty = ufy - uy0 as f32;

        for sx in 0..sw {
            let dx = nx_lut[sx] - pole1[0];
            let r2 = dx * dx + dy2;
            let fov_wt = 1.0 / (1.0 + r2 * 24.0);

            let (rx0, rx1, rtx) = rx_lut[sx];
            let rc00 = px_rgb_only(rgba8, w, h, rx0, ry0);
            let rc10 = px_rgb_only(rgba8, w, h, rx1, ry0);
            let rc01 = px_rgb_only(rgba8, w, h, rx0, ry1);
            let rc11 = px_rgb_only(rgba8, w, h, rx1, ry1);
            let gt = [
                (rc00[0] + rtx * (rc10[0] - rc00[0])) + rty * ((rc01[0] + rtx * (rc11[0] - rc01[0])) - (rc00[0] + rtx * (rc10[0] - rc00[0]))),
                (rc00[1] + rtx * (rc10[1] - rc00[1])) + rty * ((rc01[1] + rtx * (rc11[1] - rc01[1])) - (rc00[1] + rtx * (rc10[1] - rc00[1]))),
                (rc00[2] + rtx * (rc10[2] - rc00[2])) + rty * ((rc01[2] + rtx * (rc11[2] - rc01[2])) - (rc00[2] + rtx * (rc10[2] - rc00[2]))),
            ];

            let (fx0, fx1, ftx) = fx_lut[sx];
            let fc00 = fov_grid[fy0 * 16 + fx0];
            let fc10 = fov_grid[fy0 * 16 + fx1];
            let fc01 = fov_grid[fy1 * 16 + fx0];
            let fc11 = fov_grid[fy1 * 16 + fx1];
            let rf = [
                (fc00[0] + ftx * (fc10[0] - fc00[0])) * (1.0 - fty) + (fc01[0] + ftx * (fc11[0] - fc01[0])) * fty,
                (fc00[1] + ftx * (fc10[1] - fc00[1])) * (1.0 - fty) + (fc01[1] + ftx * (fc11[1] - fc01[1])) * fty,
                (fc00[2] + ftx * (fc10[2] - fc00[2])) * (1.0 - fty) + (fc01[2] + ftx * (fc11[2] - fc01[2])) * fty,
            ];

            let (ux0, ux1, utx) = ux_lut[sx];
            let uc00 = uni_grid[uy0 * 16 + ux0];
            let uc10 = uni_grid[uy0 * 16 + ux1];
            let uc01 = uni_grid[uy1 * 16 + ux0];
            let uc11 = uni_grid[uy1 * 16 + ux1];
            let ru = [
                (uc00[0] + utx * (uc10[0] - uc00[0])) * (1.0 - uty) + (uc01[0] + utx * (uc11[0] - uc01[0])) * uty,
                (uc00[1] + utx * (uc10[1] - uc00[1])) * (1.0 - uty) + (uc01[1] + utx * (uc11[1] - uc01[1])) * uty,
                (uc00[2] + utx * (uc10[2] - uc00[2])) * (1.0 - uty) + (uc01[2] + utx * (uc11[2] - uc01[2])) * uty,
            ];

            let ef = ((gt[0] - rf[0]).powi(2) + (gt[1] - rf[1]).powi(2) + (gt[2] - rf[2]).powi(2)) * (1.0 / 3.0);
            let eu = ((gt[0] - ru[0]).powi(2) + (gt[1] - ru[1]).powi(2) + (gt[2] - ru[2]).powi(2)) * (1.0 / 3.0);

            fov_mse += fov_wt * ef;
            uni_mse += fov_wt * eu;
            s_fov += fov_wt * (1.0 / (1.0 + ef * 28.0));
            w_sum += fov_wt;
        }
    }

    let nf = (fov_mse / w_sum.max(1e-6)).max(1e-7);
    let nu = (uni_mse / w_sum.max(1e-6)).max(1e-7);
    let fov_psnr = (-10.0 * nf.log10()).clamp(0.0, 60.0);
    let uni_psnr = (-10.0 * nu.log10()).clamp(0.0, 60.0);
    let fov_ssim = (s_fov / w_sum.max(1e-6)).clamp(0.0, 1.0);
    (fov_grid, fov_psnr, uni_psnr, fov_psnr - uni_psnr, fov_ssim)
}

/// Modulates `BalTrit64` deadzone dynamically from live $S^3$ equatorial patch density and contrast:
/// smooth T-spline surfaces keep higher deadzone (`~0.14`) while high-frequency foliage tightens
/// the deadzone to recover fine geometric discrimination.
#[inline]
pub fn adaptive_s3_deadzone(base_dz: f32, glome_eq_ratio: f32, glome_contrast: f32) -> f32 {
    let eq_term = 0.38 * (glome_eq_ratio - 0.35).clamp(0.0, 0.65);
    let con_term = 0.12 * (glome_contrast - 0.50).clamp(0.0, 0.50);
    (base_dz * (1.0 - eq_term - con_term)).clamp(0.04, 0.25)
}

/// Extracts an 8x8 = 64-D 4D Glome `S^3` conformal descriptor quantized into a 128-bit `BalTrit64`.
pub fn extract_glome_trit_signature(
    fov_grid: &[[f32; 3]; 256],
    cfg: &HfVisionConfig,
) -> (HfVisualSignature, f32) {
    let mut feat64 = [0.0_f32; 64];
    let mut w_sum = 0.0_f32;
    let mut eq_cnt = 0usize;
    let mut contrast_sum = 0.0_f32;

    for by in 0..8 {
        let y0 = by * 2;
        let mut xs = [0.0_f32; 8];
        let mut ys = [0.0_f32; 8];
        let mut zs = [0.0_f32; 8];
        for bx in 0..8usize {
            let x0 = bx * 2;
            let mut avg = [0.0_f32; 3];
            for dy in 0..2 {
                for dx in 0..2 {
                    let c = fov_grid[(y0 + dy) * 16 + (x0 + dx)];
                    avg[0] += c[0] * 0.25;
                    avg[1] += c[1] * 0.25;
                    avg[2] += c[2] * 0.25;
                }
            }
            let c_l = fov_grid[(y0 + 1) * 16 + x0];
            let c_r = fov_grid[(y0 + 1) * 16 + (x0 + 1)];
            let c_u = fov_grid[y0 * 16 + (x0 + 1)];
            let lum = 0.2126 * avg[0] + 0.7152 * avg[1] + 0.0722 * avg[2];
            let lum_l = 0.2126 * c_l[0] + 0.7152 * c_l[1] + 0.0722 * c_l[2];
            let lum_r = 0.2126 * c_r[0] + 0.7152 * c_r[1] + 0.0722 * c_r[2];
            let lum_u = 0.2126 * c_u[0] + 0.7152 * c_u[1] + 0.0722 * c_u[2];
            xs[bx] = lum - 0.5;
            ys[bx] = (lum_r - lum_l) * 2.4;
            zs[bx] = (lum_r - lum_u) * 2.4;
        }
        let (qx, qy, qz, qw) = hf_4d_glome_lift_8x_soa_f32(&xs, &ys, &zs, [0.0, 0.0, 0.0], cfg.glome_scale);
        for bx in 0..8usize {
            w_sum += qw[bx];
            if qw[bx].abs() < 0.45 {
                eq_cnt += 1;
            }
            contrast_sum += (qx[bx] * qx[bx] + qy[bx] * qy[bx] + qz[bx] * qz[bx]).sqrt();
            // Signed conformal energy projection preserving both polarity and edge direction
            feat64[by * 8 + bx] = (qx[bx] + qy[bx] + 0.5 * qz[bx]) * (1.15 - 0.5 * qw[bx]);
        }
    }

    let glome_eq_ratio = (eq_cnt as f32) / 64.0;
    let glome_contrast = (contrast_sum / 64.0).clamp(0.0, 1.0);
    let eff_dz = adaptive_s3_deadzone(cfg.trit_deadzone, glome_eq_ratio, glome_contrast);
    let trit64 = BalTrit64::from_f32_deadzone(&feat64, eff_dz);
    let active_trits = trit64.active_count();
    let sig = HfVisualSignature {
        trit64,
        seam_trit64: BalTrit64::ZERO,
        glome_mean_w: w_sum / 64.0,
        glome_eq_ratio,
        active_trits,
    };
    (sig, glome_contrast)
}

fn compute_tile_seam_stats(
    rgba8: &[u8],
    hf_zbuf: &[f32],
    w: usize,
    h: usize,
    dz: f32,
) -> (f32, f32, BalTrit64) {
    if w < 16 || h < 16 || rgba8.len() < w * h * 4 {
        return (1.0, 1.0, BalTrit64::ZERO);
    }
    let has_z = hf_zbuf.len() >= w * h;
    let mut bnd_sum = 0.0_f64;
    let mut nbr_sum = 0.0_f64;
    let mut pairs = 0usize;
    let mut bkt_sum = [0.0_f32; 64];
    let mut bkt_cnt = [0usize; 64];

    let step_delta = |x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
        let a = px_rgb_only(rgba8, w, h, x0, y0);
        let b = px_rgb_only(rgba8, w, h, x1, y1);
        let mut d = ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) as f64;
        if has_z && (hf_zbuf[y0 * w + x0] - hf_zbuf[y1 * w + x1]).abs() > 8.0 {
            d *= 0.25;
        }
        d
    };

    for y in 2..(h - 2) {
        if y % 8 == 0 {
            let by = ((y * 8) / h).min(7);
            for x in 2..(w - 2) {
                let d_bnd = step_delta(x, y, x, y - 1);
                let d_nbr = 0.5 * (step_delta(x, y - 1, x, y - 2) + step_delta(x, y + 1, x, y));
                bnd_sum += d_bnd;
                nbr_sum += d_nbr;
                pairs += 1;
                let bi = by * 8 + ((x * 8) / w).min(7);
                bkt_sum[bi] += (d_bnd - d_nbr) as f32;
                bkt_cnt[bi] += 1;
            }
        }
    }
    for x in 2..(w - 2) {
        if x % 8 == 0 {
            let bx = ((x * 8) / w).min(7);
            for y in 2..(h - 2) {
                let d_bnd = step_delta(x, y, x - 1, y);
                let d_nbr = 0.5 * (step_delta(x - 1, y, x - 2, y) + step_delta(x + 1, y, x, y));
                bnd_sum += d_bnd;
                nbr_sum += d_nbr;
                pairs += 1;
                let bi = ((y * 8) / h).min(7) * 8 + bx;
                bkt_sum[bi] += (d_bnd - d_nbr) as f32;
                bkt_cnt[bi] += 1;
            }
        }
    }

    let mut feat64 = [0.0_f32; 64];
    for bi in 0..64 {
        if bkt_cnt[bi] > 0 {
            feat64[bi] = bkt_sum[bi] / (bkt_cnt[bi] as f32);
        }
    }
    let seam_trit64 = BalTrit64::from_f32_deadzone(&feat64, dz.clamp(0.008, 0.06));
    let bnd_mean = if pairs > 0 { (bnd_sum / pairs as f64) * 255.0 } else { 0.0 };
    let nbr_mean = if pairs > 0 { (nbr_sum / pairs as f64) * 255.0 } else { 0.0 };
    let ratio = ((bnd_mean + 0.75) / (nbr_mean + 0.75)) as f32;
    let seam_free = (1.0 - ((ratio - 1.12).max(0.0) / 0.85)).clamp(0.0, 1.0);
    (ratio, seam_free, seam_trit64)
}

/// Measures `8x8` tile-boundary discontinuity ratio vs immediately adjacent interior pixel
/// steps across RGBA8 + `hf_zbuf`, cancelling real diagonal/curved image edges.
pub fn measure_tile_seam_ratio(rgba8: &[u8], hf_zbuf: &[f32], w: usize, h: usize) -> (f32, f32) {
    let (ratio, seam_free, _) = compute_tile_seam_stats(rgba8, hf_zbuf, w, h, 0.02);
    (ratio, seam_free)
}

/// Extracts a 64-bucket spatial `8x8`-tile boundary residual signature into `BalTrit64`.
pub fn extract_tile_seam_trit64(
    rgba8: &[u8],
    hf_zbuf: &[f32],
    w: usize,
    h: usize,
    deadzone: f32,
) -> BalTrit64 {
    compute_tile_seam_stats(rgba8, hf_zbuf, w, h, deadzone).2
}

// ===========================================================================
// 4. `Poly4` Hamiltonian Snake Vision Token Serialization
// ===========================================================================

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn hilbert16_d2xy(mut d: usize) -> (usize, usize) {
    let (mut x, mut y) = (0usize, 0usize);
    let mut s = 1usize;
    while s < 16 {
        let rx = (d >> 1) & 1;
        let ry = (d ^ rx) & 1;
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        x += s * rx;
        y += s * ry;
        d >>= 2;
        s <<= 1;
    }
    (x, y)
}

/// Serializes the 16x16 (`256`) foveal tokens along an exact order-16 Hamiltonian row-serpentine
/// bijection so every sequential token transition moves strictly 1 grid step with zero raster wraparound jumps.
pub fn serialize_foveal_snake_tokens(fov_grid: &[[f32; 3]; 256]) -> [[f32; 3]; 256] {
    let mut seq = [[0.0_f32; 3]; 256];
    for d in 0..256 {
        let gy = d >> 4;
        let lx = d & 15;
        let gx = if (gy & 1) == 0 { lx } else { 15 - lx };
        seq[d] = fov_grid[gy * 16 + gx];
    }
    seq
}

/// Measures sequential L1 transition smoothness gain of `Poly4` Snake vs row-major raster order.
pub fn measure_snake_locality_gain(fov_grid: &[[f32; 3]; 256]) -> f32 {
    let snake = serialize_foveal_snake_tokens(fov_grid);
    let mut raster_jump = 0.0_f32;
    let mut snake_jump = 0.0_f32;
    for i in 1..256 {
        let ra = fov_grid[i - 1];
        let rb = fov_grid[i];
        raster_jump += (ra[0] - rb[0]).abs() + (ra[1] - rb[1]).abs() + (ra[2] - rb[2]).abs();
        let sa = snake[i - 1];
        let sb = snake[i];
        snake_jump += (sa[0] - sb[0]).abs() + (sa[1] - sb[1]).abs() + (sa[2] - sb[2]).abs();
    }
    ((raster_jump + 1e-4) / (snake_jump + 1e-4)).clamp(0.5, 4.0)
}

// ===========================================================================
// 5. Complete Frame Quality Oracle & AlphaEvolve Vision Evaluation
// ===========================================================================

/// Runs all Hyper-Focal Vision analyzers on an `RGBA8` (+ optional `hf_zbuf`) frame in `< 1 ms`.
pub fn eval_hf_vision_frame_quality(
    rgba8: &[u8],
    hf_zbuf: &[f32],
    w: usize,
    h: usize,
    cfg: &HfVisionConfig,
) -> HfFrameVisionMetrics {
    let t0 = Instant::now();
    let dual_pole = detect_dual_pole_saliency(rgba8, hf_zbuf, w, h, cfg.dual_pole_sep);
    let (fov_grid, foveal_psnr_db, uniform_psnr_db, foveal_gain_db, foveal_ssim) =
        eval_foveal_vs_uniform(rgba8, w, h, dual_pole.pole1, cfg.foveal_focus);
    let (mut signature, glome_contrast) = extract_glome_trit_signature(&fov_grid, cfg);
    let (seam_ratio, seam_free_score, seam_trit64) =
        compute_tile_seam_stats(rgba8, hf_zbuf, w, h, cfg.trit_deadzone * 0.25);
    signature.seam_trit64 = seam_trit64;
    let snake_locality_gain = measure_snake_locality_gain(&fov_grid);
    let raw_px = (w * h).max(256) as f32;
    let compression_ratio = raw_px / 256.0;

    let gain_norm = ((foveal_gain_db + 1.0) / 7.0).clamp(0.0, 1.0);
    let snake_norm = ((snake_locality_gain - 0.85) / 0.50).clamp(0.0, 1.0);
    // Wire `seam_weight` and `snake_ring_bias` smoothly around neutral midpoints so all 6 genes participate.
    let seam_mul = (0.85 + 0.30 * (cfg.seam_weight.clamp(0.10, 0.70) - 0.10) / 0.60) as f64;
    let snake_mul = (0.85 + 0.30 * (cfg.snake_ring_bias.clamp(0.10, 0.90) - 0.10) / 0.80) as f64;
    let overall_score = (28.0 * foveal_ssim as f64
        + 26.0 * seam_mul * seam_free_score as f64
        + 18.0 * gain_norm as f64
        + 12.0 * dual_pole.ellipse_energy as f64
        + 8.0 * glome_contrast as f64
        + 8.0 * snake_mul * snake_norm as f64)
        .clamp(0.0, 100.0);

    HfFrameVisionMetrics {
        width: w,
        height: h,
        foveal_psnr_db,
        uniform_psnr_db,
        foveal_gain_db,
        foveal_ssim,
        seam_ratio,
        seam_free_score,
        glome_contrast,
        dual_pole,
        snake_locality_gain,
        compression_ratio,
        signature,
        overall_score,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn render_probe_scene_into(
    pool: &ParallelPool,
    st: &mut ModelSceneState,
    grid: &mut TileGrid,
    cpu: &mut CpuEcstaticaRenderer,
    kind: ModelKind,
    w: usize,
    h: usize,
) -> f32 {
    st.switch_model(kind);
    st.step(0.05);
    let cam = st.camera_frame(w, h);
    let rp = st.render_params(&cam);
    grid.set_volumes(&st.plumes, &st.motes);
    let stats = cpu.render_parallel_with_tsplines(
        pool,
        &cam,
        &st.tsplines,
        &st.track,
        grid,
        &rp,
        &st.lanterns,
        None,
    );
    stats.total_ms
}

struct CachedVisionProbes {
    rgba_tp: Vec<u8>,
    z_tp: Vec<f32>,
    ms_tp: f32,
    rgba_mb: Vec<u8>,
    z_mb: Vec<f32>,
    ms_mb: f32,
    rgba_art: Vec<u8>,
}

fn get_cached_vision_probes(pool: &ParallelPool) -> &'static CachedVisionProbes {
    static CACHE: std::sync::OnceLock<CachedVisionProbes> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let mut st = ModelSceneState::new(0, 0);
        let mut grid = TileGrid::new(160, 90);
        let mut cpu = CpuEcstaticaRenderer::new(160, 90);
        // Warm-start thread pool and LUT caches once before timing so cold init does not skew tp_ms.
        let _ = render_probe_scene_into(pool, &mut st, &mut grid, &mut cpu, ModelKind::SteamingTeapot, 160, 90);

        let ms_tp = render_probe_scene_into(pool, &mut st, &mut grid, &mut cpu, ModelKind::SteamingTeapot, 160, 90);
        let rgba_tp = cpu.rgba8.clone();
        let z_tp = cpu.hf_zbuf.clone();

        let ms_mb = render_probe_scene_into(pool, &mut st, &mut grid, &mut cpu, ModelKind::MaleUpperBody, 160, 90);
        let rgba_mb = cpu.rgba8.clone();
        let z_mb = cpu.hf_zbuf.clone();

        // Inject calibrated 8x8 tile checker perturbation onto copy of teapot frame to verify detector ROC
        let mut rgba_art = rgba_tp.clone();
        for y in 0..90 {
            for x in 0..160 {
                let parity = ((x / 8) ^ (y / 8)) & 1;
                if parity == 1 {
                    let idx = (y * 160 + x) * 4;
                    if idx + 2 < rgba_art.len() {
                        rgba_art[idx] = rgba_art[idx].saturating_add(16);
                        rgba_art[idx + 1] = rgba_art[idx + 1].saturating_sub(10);
                    }
                }
            }
        }

        CachedVisionProbes {
            rgba_tp,
            z_tp,
            ms_tp,
            rgba_mb,
            z_mb,
            ms_mb,
            rgba_art,
        }
    })
}

/// Evaluates an AlphaEvolve `evo_hf_vision_optics` genome against live EcstaticaHF frames
/// (`SteamingTeapot` + `MaleUpperBody`) AND a synthetic `8x8` tile-seam perturbation oracle.
pub fn eval_hf_vision_alpha_oracle(pool: &ParallelPool, genome: &[f64; 6]) -> HfVisionOracleReport {
    let t0 = Instant::now();
    let cfg = HfVisionConfig::from_genome(genome);
    let probes = get_cached_vision_probes(pool);

    let m_tp = eval_hf_vision_frame_quality(&probes.rgba_tp, &probes.z_tp, 160, 90, &cfg);
    let m_mb = eval_hf_vision_frame_quality(&probes.rgba_mb, &probes.z_mb, 160, 90, &cfg);
    let m_art = eval_hf_vision_frame_quality(&probes.rgba_art, &probes.z_tp, 160, 90, &cfg);
    let ms_tp = probes.ms_tp;
    let ms_mb = probes.ms_mb;

    let foveal_gain_db = 0.5 * (m_tp.foveal_gain_db + m_mb.foveal_gain_db);
    let clean_seam_free = 0.5 * (m_tp.seam_free_score + m_mb.seam_free_score);
    let injected_seam_detect = (m_art.seam_ratio - m_tp.seam_ratio).clamp(0.0, 2.0);
    let trit_conflict_detect = m_tp.signature.seam_conflict_ratio(&m_art.signature).clamp(0.0, 1.0);
    let cross_scene_sep = (1.0 - m_tp.signature.cosine_similarity(&m_mb.signature).abs()).clamp(0.0, 1.0);
    let dual_pole_sep = 0.5 * (m_tp.dual_pole.separation + m_mb.dual_pole.separation);
    let snake_locality_gain = 0.5 * (m_tp.snake_locality_gain + m_mb.snake_locality_gain);

    let gain_s = ((foveal_gain_db + 0.5) / 5.5).clamp(0.0, 1.0);
    let detect_s = (injected_seam_detect / 0.60).clamp(0.0, 1.0);
    let snake_s = ((snake_locality_gain - 0.90) / 0.45).clamp(0.0, 1.0);
    let active_trit_s = (0.5 * (m_tp.signature.active_trits + m_mb.signature.active_trits) as f32 / 36.0).clamp(0.0, 1.0);

    let score = (24.0 * gain_s as f64
        + 20.0 * clean_seam_free as f64
        + 16.0 * detect_s as f64
        + 12.0 * trit_conflict_detect as f64
        + 12.0 * cross_scene_sep as f64
        + 8.0 * snake_s as f64
        + 8.0 * active_trit_s as f64)
        .clamp(0.0, 100.0);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = format!(
        "score={:.2}|fov_gain={:+.2}dB|seam_clean={:.3}|seam_det=+{:.2}x|trit_conf={:.2}|xsep={:.2}|pole_sep={:.2}|snake={:.2}x|tp_ms={:.2}|mb_ms={:.2}|eval_ms={:.2}",
        score,
        foveal_gain_db,
        clean_seam_free,
        injected_seam_detect,
        trit_conflict_detect,
        cross_scene_sep,
        dual_pole_sep,
        snake_locality_gain,
        ms_tp,
        ms_mb,
        elapsed_ms
    );

    HfVisionOracleReport {
        score,
        foveal_gain_db,
        clean_seam_free,
        injected_seam_detect,
        trit_conflict_detect,
        dual_pole_sep,
        snake_locality_gain,
        elapsed_ms,
        summary,
    }
}

/// Renders the 3 canonical EcstaticaHF probes (`SteamingTeapot`, `MaleUpperBody`,
/// `OrganicFractalTree`) at `160x90` and returns their live `HfFrameVisionMetrics`.
pub fn probe_three_ecstatica_vision_scenes(
    pool: &ParallelPool,
    cfg: &HfVisionConfig,
) -> [HfFrameVisionMetrics; 3] {
    let mut st = ModelSceneState::new(0, 0);
    let mut grid = TileGrid::new(160, 90);
    let mut cpu = CpuEcstaticaRenderer::new(160, 90);
    let ms_tp = render_probe_scene_into(pool, &mut st, &mut grid, &mut cpu, ModelKind::SteamingTeapot, 160, 90);
    let mut m_tp = eval_hf_vision_frame_quality(&cpu.rgba8, &cpu.hf_zbuf, 160, 90, cfg);
    let ms_mb = render_probe_scene_into(pool, &mut st, &mut grid, &mut cpu, ModelKind::MaleUpperBody, 160, 90);
    let mut m_mb = eval_hf_vision_frame_quality(&cpu.rgba8, &cpu.hf_zbuf, 160, 90, cfg);
    let ms_tr = render_probe_scene_into(pool, &mut st, &mut grid, &mut cpu, ModelKind::OrganicFractalTree, 160, 90);
    let mut m_tr = eval_hf_vision_frame_quality(&cpu.rgba8, &cpu.hf_zbuf, 160, 90, cfg);
    m_tp.elapsed_ms = ms_tp as f64;
    m_mb.elapsed_ms = ms_mb as f64;
    m_tr.elapsed_ms = ms_tr as f64;
    [m_tp, m_mb, m_tr]
}

/// Quantifies the `S^3` Glome Conformal Vision upgrade on live EcstaticaHF scenes
/// (`SteamingTeapot`, `MaleUpperBody`, `FractalTree`) and scalar vs 4-wide SIMD glome parity/speedup.
pub fn eval_s3_glome_ecstatica_impact(pool: &ParallelPool) -> String {
    let base_g = [12.0_f64, 0.55, 0.08, 0.35, 0.28, 0.50];
    let d = HfVisionConfig::default();
    let opt_g = [
        d.foveal_focus as f64,
        d.glome_scale as f64,
        d.trit_deadzone as f64,
        d.seam_weight as f64,
        d.dual_pole_sep as f64,
        d.snake_ring_bias as f64,
    ];
    let cfg_base = HfVisionConfig::from_genome(&base_g);
    let rep_base = eval_hf_vision_alpha_oracle(pool, &base_g);
    let rep_opt = eval_hf_vision_alpha_oracle(pool, &opt_g);

    let scenes_base = probe_three_ecstatica_vision_scenes(pool, &cfg_base);
    let scenes_opt = probe_three_ecstatica_vision_scenes(pool, &d);
    let eff_dz_tp = adaptive_s3_deadzone(
        d.trit_deadzone,
        scenes_opt[0].signature.glome_eq_ratio,
        scenes_opt[0].glome_contrast,
    );
    let eff_dz_tr = adaptive_s3_deadzone(
        d.trit_deadzone,
        scenes_opt[2].signature.glome_eq_ratio,
        scenes_opt[2].glome_contrast,
    );

    let mut cell_pts = [[0.0_f32; 3]; 64];
    for i in 0..64 {
        let f = (i as f32) * (1.0 / 64.0) - 0.5;
        cell_pts[i] = [f, (f * 1.7).sin() * 0.45, (f * 2.3).cos() * 0.45];
    }
    let mut cx = [[0.0_f32; 8]; 8];
    let mut cy = [[0.0_f32; 8]; 8];
    let mut cz = [[0.0_f32; 8]; 8];
    for g8 in 0..8 {
        let b = g8 * 8;
        for lane in 0..8 {
            cx[g8][lane] = cell_pts[b + lane][0];
            cy[g8][lane] = cell_pts[b + lane][1];
            cz[g8][lane] = cell_pts[b + lane][2];
        }
    }
    let mut scalar_sum = 0.0_f32;
    let mut scalar_qs = [[0.0_f32; 4]; 64];
    let t_sc = Instant::now();
    for _ in 0..256 {
        for i in 0..64 {
            let q = hf_4d_glome_lift_f32(std::hint::black_box(cell_pts[i]), [0.0, 0.0, 0.0], d.glome_scale);
            scalar_qs[i] = q;
            scalar_sum += q[0] + q[3];
        }
    }
    let scalar_sum = std::hint::black_box(scalar_sum);
    let scalar_ms = (t_sc.elapsed().as_secs_f64() * 1000.0).max(1e-4);

    let mut simd_sum = 0.0_f32;
    let mut simd_qs = [[0.0_f32; 4]; 64];
    let t_s8 = Instant::now();
    for _ in 0..256 {
        for g8 in 0..8 {
            let b = g8 * 8;
            let (qx, qy, qz, qw) = hf_4d_glome_lift_8x_soa_f32(
                std::hint::black_box(&cx[g8]),
                std::hint::black_box(&cy[g8]),
                std::hint::black_box(&cz[g8]),
                [0.0, 0.0, 0.0],
                d.glome_scale,
            );
            for lane in 0..8 {
                simd_qs[b + lane] = [qx[lane], qy[lane], qz[lane], qw[lane]];
                simd_sum += qx[lane] + qw[lane];
            }
        }
    }
    let simd_sum = std::hint::black_box(simd_sum);
    let simd4_ms = (t_s8.elapsed().as_secs_f64() * 1000.0).max(1e-4);

    let mut max_diff = 0.0_f32;
    for i in 0..64 {
        for c in 0..4 {
            max_diff = max_diff.max((scalar_qs[i][c] - simd_qs[i][c]).abs());
        }
    }
    let _ = (scalar_sum - simd_sum).abs();
    let simd4_x = (scalar_ms / simd4_ms).clamp(0.1, 16.0);
    let render_3s_ms = scenes_opt[0].elapsed_ms + scenes_opt[1].elapsed_ms + scenes_opt[2].elapsed_ms;

    format!(
        "mode=glome_impact|base_score={:.2}|opt_score={:.2}|delta={:+.2}|base_fov={:+.2}dB|opt_fov={:+.2}dB|trit_conf={:.2}->{:.2}|tree_score={:.2}->{:.2}|adapt_dz=tp:{:.3},tr:{:.3}|simd4_x={:.2}x|simd4_err={:.2e}|ecstatica_3s_ms={:.2}",
        rep_base.score,
        rep_opt.score,
        rep_opt.score - rep_base.score,
        rep_base.foveal_gain_db,
        rep_opt.foveal_gain_db,
        rep_base.trit_conflict_detect,
        rep_opt.trit_conflict_detect,
        scenes_base[2].overall_score,
        scenes_opt[2].overall_score,
        eff_dz_tp,
        eff_dz_tr,
        simd4_x,
        max_diff,
        render_3s_ms,
    )
}

/// CLI entrypoint for `Y:hfvision(audit|bench|glome_impact|evolve|focus=...,glome=...,dz=...)`.
pub fn run_hf_vision_cli_audit(pool: &ParallelPool, spec: &str) -> String {
    let clean = spec.trim().trim_matches('"');
    if clean.eq_ignore_ascii_case("glome_impact") {
        return eval_s3_glome_ecstatica_impact(pool);
    }
    let d = HfVisionConfig::default();
    let mut genome = [
        d.foveal_focus as f64,
        d.glome_scale as f64,
        d.trit_deadzone as f64,
        d.seam_weight as f64,
        d.dual_pole_sep as f64,
        d.snake_ring_bias as f64,
    ];
    for part in clean.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "focus" | "f" => genome[0] = val,
                    "glome" | "g" => genome[1] = val,
                    "dz" | "deadzone" => genome[2] = val,
                    "seam" => genome[3] = val,
                    "sep" => genome[4] = val,
                    "snake" => genome[5] = val,
                    _ => {}
                }
            }
        }
    }
    let rep = eval_hf_vision_alpha_oracle(pool, &genome);
    let mode = if clean.is_empty() { "audit" } else { clean };
    format!("mode={}|{}", mode, rep.summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly_swar::poly4_snake_enc;

    fn make_synthetic_frame(w: usize, h: usize, seam_offset: i16) -> (Vec<u8>, Vec<f32>) {
        let mut rgba = vec![0u8; w * h * 4];
        let mut zbuf = vec![120.0_f32; w * h];
        for y in 0..h {
            let ny = y as f32 / (h.max(1) as f32);
            for x in 0..w {
                let nx = x as f32 / (w.max(1) as f32);
                let dx1 = nx - 0.32;
                let dy1 = ny - 0.36;
                let dx2 = nx - 0.72;
                let dy2 = ny - 0.64;
                let d1 = (dx1 * dx1 + dy1 * dy1).sqrt();
                let d2 = (dx2 * dx2 + dy2 * dy2).sqrt();
                // High-frequency focal target around pole1 + gentle secondary disc at pole2
                let ring1 = if d1 < 0.14 {
                    0.5 + 0.5 * ((d1 * 115.0).sin() * (dx1 * 95.0).cos())
                } else {
                    0.0
                };
                let ring2 = if d2 < 0.11 { 0.75 } else { 0.0 };
                let bg_r = 0.15 + 0.25 * nx;
                let bg_g = 0.18 + 0.20 * ny;
                let bg_b = 0.28 + 0.15 * (1.0 - nx);
                let parity = if ((x / 8) ^ (y / 8)) & 1 == 1 { seam_offset } else { 0 };
                let r = ((bg_r + 0.55 * ring1 + 0.20 * ring2) * 255.0).round() as i16 + parity;
                let g = ((bg_g + 0.30 * ring1 + 0.55 * ring2) * 255.0).round() as i16 - parity / 2;
                let b = ((bg_b + 0.15 * ring1 + 0.10 * ring2) * 255.0).round() as i16;
                let idx = (y * w + x) * 4;
                rgba[idx] = r.clamp(0, 255) as u8;
                rgba[idx + 1] = g.clamp(0, 255) as u8;
                rgba[idx + 2] = b.clamp(0, 255) as u8;
                rgba[idx + 3] = 255;
                if d1 < 0.14 {
                    zbuf[y * w + x] = 3.2;
                } else if d2 < 0.11 {
                    zbuf[y * w + x] = 5.4;
                }
            }
        }
        (rgba, zbuf)
    }

    #[test]
    fn asinh_foveal_warp_bijection_roundtrip() {
        for &c in &[0.18_f32, 0.50, 0.82] {
            for &focus in &[1.5_f32, 3.4, 6.0] {
                for step in 0..=40 {
                    let x = step as f32 / 40.0;
                    let u = hf_foveal_warp_1d(x, c, focus);
                    let x_rec = hf_foveal_inv_warp_1d(u, c, focus);
                    assert!(
                        (x - x_rec).abs() < 2e-4,
                        "roundtrip err at x={} c={} focus={}: got {}",
                        x, c, focus, x_rec
                    );
                }
            }
        }
    }

    #[test]
    fn glome_s3_norm_and_trit_signature_invariance() {
        let q = hf_4d_glome_lift_f32([0.32, -0.45, 0.61], [0.0, 0.0, 0.0], 0.55);
        let norm2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        assert!((norm2 - 1.0).abs() < 1e-4, "S^3 norm2={}", norm2);

        let (rgba, zbuf) = make_synthetic_frame(160, 96, 0);
        let cfg = HfVisionConfig::default();
        let m_base = eval_hf_vision_frame_quality(&rgba, &zbuf, 160, 96, &cfg);

        // Mild +2 brightness shift stays highly consistent in BalTrit64 signature
        let mut rgba_shift = rgba.clone();
        for px in rgba_shift.chunks_exact_mut(4) {
            px[0] = px[0].saturating_add(2);
            px[1] = px[1].saturating_add(2);
            px[2] = px[2].saturating_add(2);
        }
        let m_shift = eval_hf_vision_frame_quality(&rgba_shift, &zbuf, 160, 96, &cfg);
        let sim = m_base.signature.cosine_similarity(&m_shift.signature);
        assert!(sim > 0.85, "expected high trit cosine similarity, got {}", sim);

        // Contrast-inverted frame yields clear polarity conflict
        let mut rgba_inv = rgba.clone();
        for px in rgba_inv.chunks_exact_mut(4) {
            px[0] = 255 - px[0];
            px[1] = 255 - px[1];
            px[2] = 255 - px[2];
        }
        let m_inv = eval_hf_vision_frame_quality(&rgba_inv, &zbuf, 160, 96, &cfg);
        assert!(
            m_base.signature.conflict_ratio(&m_inv.signature) > 0.15,
            "expected substantial conflict against inverted frame"
        );
    }

    #[test]
    fn seam_detector_catches_8x8_tile_artifact() {
        let (clean_rgba, clean_z) = make_synthetic_frame(160, 96, 0);
        let (art_rgba, _) = make_synthetic_frame(160, 96, 22);
        let (clean_ratio, clean_score) = measure_tile_seam_ratio(&clean_rgba, &clean_z, 160, 96);
        let (art_ratio, art_score) = measure_tile_seam_ratio(&art_rgba, &clean_z, 160, 96);
        assert!(clean_score > 0.85, "clean_ratio={} clean_score={}", clean_ratio, clean_score);
        assert!(art_ratio > clean_ratio + 0.45, "clean={} art={}", clean_ratio, art_ratio);
        assert!(art_score < clean_score - 0.25, "clean={} art={}", clean_score, art_score);
    }

    #[test]
    fn poly4_snake_token_bijection_and_locality() {
        let mut fov_grid = [[0.0_f32; 3]; 256];
        let mut seen = [false; 256];
        for by in 0u8..4 {
            for bx in 0u8..4 {
                let bs = poly4_snake_enc(by, bx) as usize;
                for ly in 0u8..4 {
                    for lx in 0u8..4 {
                        let cs = poly4_snake_enc(ly, lx) as usize;
                        let slot = bs * 16 + cs;
                        assert!(slot < 256 && !seen[slot], "duplicate/oob slot {}", slot);
                        seen[slot] = true;
                        let gy = (by as usize) * 4 + (ly as usize);
                        let gx = (bx as usize) * 4 + (lx as usize);
                        let fy = gy as f32 / 15.0;
                        let fx = gx as f32 / 15.0;
                        fov_grid[gy * 16 + gx] = [fx, fy, 0.5 * (fx + fy)];
                    }
                }
            }
        }
        assert!(seen.iter().all(|&b| b), "missing snake slots");
        let seq = serialize_foveal_snake_tokens(&fov_grid);
        assert_eq!(seq[0], fov_grid[0]);
        let gain = measure_snake_locality_gain(&fov_grid);
        assert!(gain > 1.05, "expected Snake locality gain > 1.05, got {}", gain);
    }

    #[test]
    fn foveal_asinh_beats_uniform_on_focal_detail() {
        let (rgba, _) = make_synthetic_frame(192, 128, 0);
        let (_, fov_psnr, uni_psnr, gain_db, _) =
            eval_foveal_vs_uniform(&rgba, 192, 128, [0.32, 0.36], 12.0);
        assert!(
            gain_db > 1.0,
            "expected positive foveal PSNR gain: fov={:.2} uni={:.2} gain={:+.2}",
            fov_psnr, uni_psnr, gain_db
        );
    }

    #[test]
    fn dual_pole_confocal_locates_two_salient_targets() {
        let (rgba, zbuf) = make_synthetic_frame(192, 128, 0);
        let sal = detect_dual_pole_saliency(&rgba, &zbuf, 192, 128, 0.25);
        assert!(sal.separation >= 0.25, "pole sep={}", sal.separation);
        let d_a = ((sal.pole1[0] - 0.32).powi(2) + (sal.pole1[1] - 0.36).powi(2)).sqrt();
        let d_b = ((sal.pole2[0] - 0.32).powi(2) + (sal.pole2[1] - 0.36).powi(2)).sqrt();
        assert!(d_a.min(d_b) < 0.14, "primary target missed: pole1={:?} pole2={:?}", sal.pole1, sal.pole2);
    }

    #[test]
    fn seam_trit64_detects_block_artifact_in_popcnt() {
        let (clean_rgba, clean_z) = make_synthetic_frame(160, 96, 0);
        let (art_rgba, _) = make_synthetic_frame(160, 96, 20);
        let cfg = HfVisionConfig::default();
        let m_clean = eval_hf_vision_frame_quality(&clean_rgba, &clean_z, 160, 96, &cfg);
        let m_art = eval_hf_vision_frame_quality(&art_rgba, &clean_z, 160, 96, &cfg);
        assert_eq!(m_clean.signature.seam_conflict_ratio(&m_clean.signature), 0.0);
        let diff = m_clean.signature.seam_conflict_ratio(&m_art.signature);
        assert!(diff > 0.25, "expected seam_trit64 POPCNT divergence > 0.25, got {}", diff);
    }

    #[test]
    fn glome_4x_vision_signature_exact_scalar_parity() {
        let (rgba, zbuf) = make_synthetic_frame(160, 96, 0);
        let cfg = HfVisionConfig::default();
        let dp = detect_dual_pole_saliency(&rgba, &zbuf, 160, 96, cfg.dual_pole_sep);
        let (fov_grid, _, _, _, _) = eval_foveal_vs_uniform(&rgba, 160, 96, dp.pole1, cfg.foveal_focus);
        let (sig, contrast) = extract_glome_trit_signature(&fov_grid, &cfg);

        let mut feat64 = [0.0_f32; 64];
        let mut w_sum = 0.0_f32;
        let mut c_sum = 0.0_f32;
        let mut eq_cnt = 0usize;
        for by in 0..8 {
            for bx in 0..8 {
                let x0 = bx * 2;
                let y0 = by * 2;
                let mut avg = [0.0_f32; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let c = fov_grid[(y0 + dy) * 16 + (x0 + dx)];
                        avg[0] += c[0] * 0.25;
                        avg[1] += c[1] * 0.25;
                        avg[2] += c[2] * 0.25;
                    }
                }
                let c_l = fov_grid[(y0 + 1) * 16 + x0];
                let c_r = fov_grid[(y0 + 1) * 16 + (x0 + 1)];
                let c_u = fov_grid[y0 * 16 + (x0 + 1)];
                let lum = 0.2126 * avg[0] + 0.7152 * avg[1] + 0.0722 * avg[2];
                let lum_l = 0.2126 * c_l[0] + 0.7152 * c_l[1] + 0.0722 * c_l[2];
                let lum_r = 0.2126 * c_r[0] + 0.7152 * c_r[1] + 0.0722 * c_r[2];
                let lum_u = 0.2126 * c_u[0] + 0.7152 * c_u[1] + 0.0722 * c_u[2];
                let q = hf_4d_glome_lift_f32(
                    [lum - 0.5, (lum_r - lum_l) * 2.4, (lum_r - lum_u) * 2.4],
                    [0.0, 0.0, 0.0],
                    cfg.glome_scale,
                );
                w_sum += q[3];
                if q[3].abs() < 0.45 {
                    eq_cnt += 1;
                }
                c_sum += (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                feat64[by * 8 + bx] = (q[0] + q[1] + 0.5 * q[2]) * (1.15 - 0.5 * q[3]);
            }
        }
        let eq_ratio = (eq_cnt as f32) / 64.0;
        let glome_con = (c_sum / 64.0).clamp(0.0, 1.0);
        let eff_dz = adaptive_s3_deadzone(cfg.trit_deadzone, eq_ratio, glome_con);
        let ref_trit64 = BalTrit64::from_f32_deadzone(&feat64, eff_dz);
        assert_eq!(sig.trit64, ref_trit64);
        assert!((sig.glome_mean_w - w_sum / 64.0).abs() < 1e-5);
        assert!((contrast - glome_con).abs() < 1e-5);
    }

    #[test]
    fn test_adaptive_s3_deadzone_preserves_foliage_and_smooth_bounds() {
        let base = 0.1432_f32;
        let smooth_dz = adaptive_s3_deadzone(base, 0.20, 0.40);
        let foliage_dz = adaptive_s3_deadzone(base, 0.90, 0.85);
        assert!((smooth_dz - base).abs() < 1e-6);
        assert!(foliage_dz < smooth_dz);
        assert!((0.04..=0.25).contains(&foliage_dz));
    }

    #[test]
    fn test_hilbert16_foveal_snake_is_exact_hamiltonian_bijection() {
        let mut seen = [[false; 16]; 16];
        let (mut px, mut py) = hilbert16_d2xy(0);
        assert_eq!((px, py), (0, 0));
        seen[py][px] = true;
        for d in 1..256 {
            let (x, y) = hilbert16_d2xy(d);
            assert!(x < 16 && y < 16);
            assert!(!seen[y][x], "duplicate coord ({}, {}) at d={}", x, y, d);
            seen[y][x] = true;
            let manhattan = px.abs_diff(x) + py.abs_diff(y);
            assert_eq!(manhattan, 1, "non-Hamiltonian jump at d={}: ({},{})->({},{})", d, px, py, x, y);
            px = x;
            py = y;
        }
    }

    #[test]
    fn test_foveal_serpentine_snake_is_exact_hamiltonian_and_beats_raster() {
        let mut h_grid = [[0.0_f32; 3]; 256];
        let mut v_grid = [[0.0_f32; 3]; 256];
        let mut d_grid = [[0.0_f32; 3]; 256];
        for y in 0..16 {
            for x in 0..16 {
                let fx = x as f32 / 15.0;
                let fy = y as f32 / 15.0;
                h_grid[y * 16 + x] = [fx, 0.25 * fx, 0.5 * fx];
                v_grid[y * 16 + x] = [fy, 0.25 * fy, 0.5 * fy];
                d_grid[y * 16 + x] = [fx, 0.5 * fx + 0.5 * fy, 0.25 * fx + 0.15 * fy];
            }
        }
        let mut seen = [[false; 16]; 16];
        let (mut px, mut py) = (0usize, 0usize);
        for d in 0..256 {
            let gy = d >> 4;
            let lx = d & 15;
            let gx = if (gy & 1) == 0 { lx } else { 15 - lx };
            assert!(gx < 16 && gy < 16);
            assert!(!seen[gy][gx], "duplicate serpentine coord ({}, {}) at d={}", gx, gy, d);
            seen[gy][gx] = true;
            if d == 0 {
                assert_eq!((gx, gy), (0, 0));
            } else {
                let manhattan = px.abs_diff(gx) + py.abs_diff(gy);
                assert_eq!(manhattan, 1, "non-Hamiltonian serpentine jump at d={}", d);
            }
            px = gx;
            py = gy;
        }
        assert!(seen.iter().flatten().all(|&b| b));
        let h_seq = serialize_foveal_snake_tokens(&h_grid);
        assert_eq!(h_seq[0], h_grid[0]);
        let gain_h = measure_snake_locality_gain(&h_grid);
        let gain_v = measure_snake_locality_gain(&v_grid);
        let gain_d = measure_snake_locality_gain(&d_grid);
        assert!(gain_h > 1.25, "expected horizontal gradient snake gain > 1.25, got {}", gain_h);
        assert!(gain_v >= 1.0, "expected vertical gradient snake gain >= 1.0, got {}", gain_v);
        assert!(gain_d > 1.25, "expected 2D gradient snake gain > 1.25, got {}", gain_d);
    }
}

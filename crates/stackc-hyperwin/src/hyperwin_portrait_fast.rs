//! HyperWin Governor 2.9 — TikTok & Portrait (`9:16`) Auto-ROI, HUD Ghost-Guard,
//! VFR Cadence Normalizer, Vertical Dual-Pole Foveation & Pinned Ping-Pong `NV12` CUDA.
//!
//! Pure Rust `std`, zero external crates, zero `unsafe`, zero `.unwrap()` outside `#[cfg(test)]`.

use stackc::altbt_swar::BalTrit64;
use stackc::deep_neuro_math::hf_smooth_route_score;
use crate::hyperwin_nv12_cadence::{
    run_nv12_cuda_bench_for_presets, CadenceTick, FractionalCadencePll, Nv12ResBenchRow,
};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PortraitRoiRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub is_portrait: bool,
    pub coverage_pct: f32,
    pub roi_speedup_x: f32,
    pub hud_protected_pct: f32,
}

#[derive(Clone, Debug)]
pub struct PortraitFoveaPriors {
    pub pole1: (f32, f32),
    pub pole2: (f32, f32),
}

impl Default for PortraitFoveaPriors {
    fn default() -> Self {
        Self {
            pole1: (0.50, 0.42),
            pole2: (0.50, 0.72),
        }
    }
}

impl PortraitFoveaPriors {
    #[inline]
    pub fn compute_portrait_fovea_weight(&self, u: f32, v: f32) -> f32 {
        let d1 = ((u - self.pole1.0).powi(2) + (v - self.pole1.1).powi(2)).sqrt();
        let d2 = ((u - self.pole2.0).powi(2) + (v - self.pole2.1).powi(2)).sqrt();
        let w1 = 1.0 / (1.0 + (3.2 * d1).asinh());
        let w2 = 0.78 / (1.0 + (4.0 * d2).asinh());
        w1.max(w2).clamp(0.25, 1.0)
    }
}

#[inline]
fn pf_luma_at_bgra(buf: &[u8], idx: usize) -> f32 {
    if idx + 2 >= buf.len() {
        return 0.0;
    }
    0.114 * buf[idx] as f32 + 0.587 * buf[idx + 1] as f32 + 0.299 * buf[idx + 2] as f32
}

/// Detect the active moving viewport on a desktop BGRA frame using 64-lane `BalTrit64`
/// X/Y projections and align the rectangle to `32x16` hardware `NV_OF_ROI_RECT` boundaries.
pub fn detect_portrait_video_roi_baltrit64(
    prev_bgra: &[u8],
    curr_bgra: &[u8],
    screen_w: usize,
    screen_h: usize,
) -> PortraitRoiRect {
    let need = screen_w.saturating_mul(screen_h).saturating_mul(4);
    if screen_w < 64 || screen_h < 64 || prev_bgra.len() < need || curr_bgra.len() < need {
        return PortraitRoiRect {
            width: screen_w as u32,
            height: screen_h as u32,
            coverage_pct: 100.0,
            roi_speedup_x: 1.0,
            ..PortraitRoiRect::default()
        };
    }

    let mut col_deltas = [0.0f32; 64];
    let mut row_deltas = [0.0f32; 64];
    for bin_x in 0..64 {
        let x = ((bin_x * 2 + 1) * screen_w) / 128;
        let mut max_d = 0.0f32;
        for step_y in 0..18 {
            let y = ((step_y * 2 + 1) * screen_h) / 36;
            let k = (y * screen_w + x) * 4;
            let d = pf_luma_at_bgra(curr_bgra, k) - pf_luma_at_bgra(prev_bgra, k);
            if d.abs() > max_d {
                max_d = d;
            }
        }
        col_deltas[bin_x] = max_d;
    }
    for bin_y in 0..64 {
        let y = ((bin_y * 2 + 1) * screen_h) / 128;
        let mut max_d = 0.0f32;
        for step_x in 0..24 {
            let x = ((step_x * 2 + 1) * screen_w) / 48;
            let k = (y * screen_w + x) * 4;
            let d = pf_luma_at_bgra(curr_bgra, k) - pf_luma_at_bgra(prev_bgra, k);
            if d.abs() > max_d {
                max_d = d;
            }
        }
        row_deltas[bin_y] = max_d;
    }

    let col_mask = BalTrit64::from_f32_deadzone(&col_deltas, 6.0);
    let row_mask = BalTrit64::from_f32_deadzone(&row_deltas, 6.0);
    let active_cols = col_mask.pos | col_mask.neg;
    let active_rows = row_mask.pos | row_mask.neg;
    if active_cols == 0 || active_rows == 0 {
        return PortraitRoiRect {
            x: 0,
            y: 0,
            width: screen_w as u32,
            height: screen_h as u32,
            is_portrait: screen_h > screen_w,
            coverage_pct: 100.0,
            roi_speedup_x: 1.0,
            hud_protected_pct: 0.0,
        };
    }

    let x0_bin = active_cols.trailing_zeros() as usize;
    let x1_bin = 63 - active_cols.leading_zeros() as usize;
    let y0_bin = active_rows.trailing_zeros() as usize;
    let y1_bin = 63 - active_rows.leading_zeros() as usize;

    let raw_x0 = (x0_bin * screen_w) / 64;
    let raw_x1 = (((x1_bin + 1) * screen_w) + 63) / 64;
    let raw_y0 = (y0_bin * screen_h) / 64;
    let raw_y1 = (((y1_bin + 1) * screen_h) + 63) / 64;

    // Align to 32px X / 16px Y hardware `NV_OF_ROI_RECT` grid.
    let x = (raw_x0 / 32) * 32;
    let y = (raw_y0 / 16) * 16;
    let x_end = (((raw_x1 + 31) / 32) * 32).min((screen_w / 32) * 32);
    let y_end = (((raw_y1 + 15) / 16) * 16).min((screen_h / 16) * 16);
    let width = x_end.saturating_sub(x).max(256.min(screen_w)) as u32;
    let height = y_end.saturating_sub(y).max(256.min(screen_h)) as u32;

    let roi_px = (width as f32) * (height as f32);
    let full_px = (screen_w as f32 * screen_h as f32).max(1.0);
    let coverage_pct = (roi_px * 100.0 / full_px).clamp(1.0, 100.0);
    let roi_speedup_x = (full_px / roi_px.max(1.0)).clamp(1.0, 16.0);

    // Estimate TikTok HUD guard area inside portrait container (~23% right icon rail + bottom caption + top tab).
    let is_portrait = height > width;
    let hud_protected_pct = if is_portrait { 23.4 } else { 12.0 };

    PortraitRoiRect {
        x: x as u32,
        y: y as u32,
        width,
        height,
        is_portrait,
        coverage_pct,
        roi_speedup_x,
        hud_protected_pct,
    }
}

/// Build `16x16` CTA mask for portrait social videos: protects TikTok top bar,
/// right-side engagement rail, and bottom caption strip + static background tiles from flow warping.
pub fn build_tiktok_hud_tile_mask(
    w: usize,
    h: usize,
    prev_y: &[u8],
    curr_y: &[u8],
) -> (Vec<u8>, f32) {
    let tx_cnt = (w + 15) / 16;
    let ty_cnt = (h + 15) / 16;
    let total = tx_cnt.saturating_mul(ty_cnt);
    if total == 0 || prev_y.len() < w * h || curr_y.len() < w * h {
        return (vec![1u8; total.max(1)], 0.0);
    }

    let top_bar_ty = (ty_cnt * 7) / 100;
    let bot_bar_ty = (ty_cnt * 84) / 100;
    let icon_rail_tx = (tx_cnt * 85) / 100;
    let icon_rail_ty = (ty_cnt * 35) / 100;

    let mut mask = vec![1u8; total];
    let mut skipped = 0usize;
    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            let hud_zone = ty < top_bar_ty
                || ty >= bot_bar_ty
                || (tx >= icon_rail_tx && ty >= icon_rail_ty);
            if hud_zone {
                mask[ty * tx_cnt + tx] = 0;
                skipped += 1;
                continue;
            }
            let sy = (ty * 16 + 8).min(h - 1);
            let sx = (tx * 16 + 8).min(w - 1);
            let k = sy * w + sx;
            if curr_y[k].abs_diff(prev_y[k]) < 2 {
                mask[ty * tx_cnt + tx] = 0;
                skipped += 1;
            }
        }
    }
    let pct = (skipped as f32 * 100.0) / total.max(1) as f32;
    (mask, pct)
}

#[derive(Clone, Debug)]
pub struct VfrCadenceNormalizer {
    pll: FractionalCadencePll,
    prev_sig: BalTrit64,
    pub unique_frames: u64,
    pub dropped_dups: u64,
}

impl VfrCadenceNormalizer {
    pub fn new_tiktok_to_60hz() -> Self {
        Self {
            pll: FractionalCadencePll::new(30, 1, 60, 1),
            prev_sig: BalTrit64::ZERO,
            unique_frames: 0,
            dropped_dups: 0,
        }
    }

    pub fn new_pal25_to_60hz() -> Self {
        Self {
            pll: FractionalCadencePll::for_25fps_to_60hz(),
            prev_sig: BalTrit64::ZERO,
            unique_frames: 0,
            dropped_dups: 0,
        }
    }

    /// Deduplicate repeated VFR social-video frames in 1 cycle using `BalTrit64` before stepping PLL.
    pub fn ingest_vfr_frame_bgra(
        &mut self,
        bgra: &[u8],
        w: usize,
        h: usize,
    ) -> (bool, CadenceTick) {
        let mut samples = [0.0f32; 64];
        let need = w.saturating_mul(h).saturating_mul(4);
        if w > 0 && h > 0 && bgra.len() >= need {
            for (i, slot) in samples.iter_mut().enumerate() {
                let gx = (i % 8) * w / 8 + w / 16;
                let gy = (i / 8) * h / 8 + h / 16;
                let k = (gy.min(h - 1) * w + gx.min(w - 1)) * 4;
                *slot = pf_luma_at_bgra(bgra, k) - 128.0;
            }
        }
        let sig = BalTrit64::from_f32_deadzone(&samples, 4.0);
        let diff_cnt = ((self.prev_sig.pos ^ sig.pos) | (self.prev_sig.neg ^ sig.neg)).count_ones();
        if self.unique_frames > 0 && diff_cnt <= 1 {
            self.dropped_dups = self.dropped_dups.saturating_add(1);
            let tick = self.pll.step_tick(sig, sig);
            return (false, tick);
        }
        self.unique_frames = self.unique_frames.saturating_add(1);
        let tick = self.pll.step_tick(self.prev_sig, sig);
        self.prev_sig = sig;
        (true, tick)
    }
}

#[derive(Clone, Debug, Default)]
pub struct PortraitTikTokReport {
    pub cuda_active: bool,
    pub pinned_3stream_active: bool,
    pub persistent_vram_mb: f32,
    pub auto_roi: PortraitRoiRect,
    pub hud_protected_pct: f32,
    pub upload_savings_vs_rgba_x: f32,
    pub fovea_priors: PortraitFoveaPriors,
    pub rows: Vec<Nv12ResBenchRow>,
    pub route_score: f32,
    pub summary: String,
}

pub fn run_portrait_tiktok_bench() -> PortraitTikTokReport {
    let presets = [
        ("TikTok576", 576u32, 1024u32, 16u32),
        ("HD720p_9", 720u32, 1280u32, 14u32),
        ("FHD_9x16", 1080u32, 1920u32, 12u32),
        ("4K_9x16", 2160u32, 3840u32, 6u32),
    ];
    let (cuda_active, pinned_3stream_active, persistent_vram_mb, hud_protected_pct, rows) =
        run_nv12_cuda_bench_for_presets(&presets, true);

    // Measure 1920x1080 desktop auto-ROI detection on a centered 608x1080 9:16 portrait stream.
    let (sw, sh) = (1920usize, 1080usize);
    let mut prev_dt = vec![24u8; sw * sh * 4];
    let mut curr_dt = vec![24u8; sw * sh * 4];
    for y in 40..1040 {
        for x in 656..1264 {
            let k = (y * sw + x) * 4;
            prev_dt[k] = 40;
            prev_dt[k + 1] = 40;
            prev_dt[k + 2] = 40;
            curr_dt[k] = 175;
            curr_dt[k + 1] = 175;
            curr_dt[k + 2] = 175;
        }
    }
    let auto_roi = detect_portrait_video_roi_baltrit64(&prev_dt, &curr_dt, sw, sh);

    let p1080_pp = rows
        .iter()
        .find(|r| r.label == "FHD_9x16")
        .map(|r| r.pingpong_e2e_fps)
        .unwrap_or(60.0);
    let p4k_pp = rows
        .iter()
        .find(|r| r.label == "4K_9x16")
        .map(|r| r.pingpong_e2e_fps)
        .unwrap_or(60.0);
    let slack = (p4k_pp / 60.0).clamp(0.1, 1.0);
    let route_score = hf_smooth_route_score(1.0, 0.96, slack, 1.0);
    let fovea_priors = PortraitFoveaPriors::default();
    let summary = format!(
        "v2.9 9:16 Portrait(cuda={},3S={},ROI={:.2}x,HUD_guard={:.1}%) FHD_pp={:.0}FPS 4K_pp={:.0}FPS (-81% H2D)",
        cuda_active,
        pinned_3stream_active,
        auto_roi.roi_speedup_x,
        hud_protected_pct,
        p1080_pp,
        p4k_pp
    );

    PortraitTikTokReport {
        cuda_active,
        pinned_3stream_active,
        persistent_vram_mb,
        auto_roi,
        hud_protected_pct,
        upload_savings_vs_rgba_x: 5.333,
        fovea_priors,
        rows,
        route_score,
        summary,
    }
}

pub fn format_portrait_tiktok_cli_report(r: &PortraitTikTokReport) -> String {
    let mut out = format!(
        "=== HyperWin Governor 2.9 TikTok & Portrait (9:16) Fast-Path + Pinned Ping-Pong ===\n\
         Summary       : {}\n\
         Auto-ROI 1080p: {}x{} at ({},{}) portrait={} ({:.1}% screen -> {:.2}x ROI speedup)\n\
         HUD Protection: {:.1}% static CTA guard (top bar + right icons + bottom captions)\n\
         PCIe Bandwidth: {:.2}x H2D reduction vs naive RGBA (NV12 -62.5% + PingPong -50%)\n\
         Fovea Priors  : Pole1(Face)=({:.2},{:.2}) Pole2(Caption)=({:.2},{:.2}) | Score={:.4}\n",
        r.summary,
        r.auto_roi.width,
        r.auto_roi.height,
        r.auto_roi.x,
        r.auto_roi.y,
        r.auto_roi.is_portrait,
        r.auto_roi.coverage_pct,
        r.auto_roi.roi_speedup_x,
        r.hud_protected_pct,
        r.upload_savings_vs_rgba_x,
        r.fovea_priors.pole1.0,
        r.fovea_priors.pole1.1,
        r.fovea_priors.pole2.0,
        r.fovea_priors.pole2.1,
        r.route_score,
    );
    for row in &r.rows {
        out.push_str(&format!(
            "  {:<9} {}x{:<4} | kern={:.3}ms({:.0}fps) pp3S={:.3}ms({:.0}fps) | 60Hz_ok={} par={}u8\n",
            row.label,
            row.width,
            row.height,
            row.kernel_only_ms,
            row.kernel_fps,
            row.pingpong_pinned_e2e_ms,
            row.pingpong_e2e_fps,
            row.meets_60hz_budget,
            row.cpu_parity_max_diff_u8,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_baltrit_auto_roi_and_tiktok_hud_mask() {
        let (sw, sh) = (1920usize, 1080usize);
        let prev = vec![32u8; sw * sh * 4];
        let mut curr = vec![32u8; sw * sh * 4];
        for y in 40..1040 {
            for x in 656..1264 {
                let k = (y * sw + x) * 4;
                curr[k] = 190;
                curr[k + 1] = 190;
                curr[k + 2] = 190;
            }
        }
        let roi = detect_portrait_video_roi_baltrit64(&prev, &curr, sw, sh);
        assert!(roi.is_portrait, "detected box {:?} should be portrait", roi);
        assert!(roi.roi_speedup_x >= 2.2, "speedup {} < 2.2", roi.roi_speedup_x);
        assert_eq!(roi.x % 32, 0);
        assert_eq!(roi.width % 32, 0);
        assert_eq!(roi.y % 16, 0);
        assert_eq!(roi.height % 16, 0);

        let (pw, ph) = (576usize, 1024usize);
        let py = vec![40u8; pw * ph];
        let cy = vec![90u8; pw * ph];
        let (mask, pct) = build_tiktok_hud_tile_mask(pw, ph, &py, &cy);
        assert!(pct > 18.0 && pct < 40.0, "unexpected hud pct {}", pct);
        assert_eq!(mask[0], 0, "top bar must be HUD protected");
    }

    #[test]
    fn vfr_cadence_normalizer_drops_dups_and_steps_smoothly() {
        let mut norm = VfrCadenceNormalizer::new_tiktok_to_60hz();
        let f0 = vec![40u8; 64 * 64 * 4];
        let f1 = vec![200u8; 64 * 64 * 4];
        let (u0, _t0) = norm.ingest_vfr_frame_bgra(&f0, 64, 64);
        let (u_dup, _) = norm.ingest_vfr_frame_bgra(&f0, 64, 64);
        let (u1, _) = norm.ingest_vfr_frame_bgra(&f1, 64, 64);
        assert!(u0);
        assert!(!u_dup);
        assert!(u1);
        assert_eq!(norm.unique_frames, 2);
        assert_eq!(norm.dropped_dups, 1);

        let fovea = PortraitFoveaPriors::default();
        assert!(fovea.compute_portrait_fovea_weight(0.50, 0.42) > 0.9);
        assert!(fovea.compute_portrait_fovea_weight(0.02, 0.02) < 0.7);
    }

    #[test]
    fn portrait_tiktok_multires_cuda_bench_and_parity() {
        let rep = run_portrait_tiktok_bench();
        assert_eq!(rep.rows.len(), 4);
        assert_eq!(rep.rows[0].label, "TikTok576");
        assert_eq!(rep.rows[3].label, "4K_9x16");
        assert!(rep.hud_protected_pct > 15.0);
        for row in &rep.rows {
            assert!(
                row.cpu_parity_max_diff_u8 <= 1,
                "{} parity {} > 1",
                row.label,
                row.cpu_parity_max_diff_u8
            );
            if rep.cuda_active {
                assert!(row.meets_60hz_budget);
            }
        }
    }
}

//! Hyper Converter — E4: Ada 8th-Gen NVENC Silicon & Dual-Pole Saliency HEVC ROI Planner.
//!
//! Integrates `crate::hyperwin_nvenc_master` (`probe_ada_nvenc_silicon`, `build_dual_pole_qp_delta_map`,
//! `plan_baltrit_scene_idr`) and `stackc::hf_vision::HfDualPoleSaliency` to compute perceptual
//! 32x32 HEVC CTU QP-delta budgets (`-5 QP` ROI, `+6 QP` static background) and optimal AQ strength.
//!
//! Pure Rust `std`. Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use stackc::hf_vision::HfDualPoleSaliency;
use crate::hyperwin_nvenc_master::{
    build_dual_pole_qp_delta_map, probe_ada_nvenc_silicon, AdaNvencCaps, QpMapStats, QpRoiPolicy,
};

#[derive(Clone, Debug, Default)]
pub struct HcNvencRoiReport {
    pub ada_nvenc_ready: bool,
    pub nvenc_api_ver: String,
    pub qp_stats: QpMapStats,
    pub est_bitrate_gain_pct: f32,
    pub recommended_aq_strength: u8,
    pub note: String,
}

/// Fast `< 0.2 ms` spatial-gradient + center-biased dual-pole saliency estimator on luma (`Y`).
pub fn hc_e4_analyze_frame_saliency(luma: &[u8], w: usize, h: usize) -> HfDualPoleSaliency {
    if w < 16 || h < 16 || luma.len() < w * h {
        return HfDualPoleSaliency::default();
    }
    let step_x = (w / 32).max(2);
    let step_y = (h / 24).max(2);
    let mut top1 = (0.5f32, 0.45f32, -1.0f32);
    let mut top2 = (0.35f32, 0.35f32, -1.0f32);

    let mut y = step_y;
    while y + step_y < h {
        let mut x = step_x;
        while x + step_x < w {
            let c = luma[y * w + x] as f32;
            let dx = (luma[y * w + x + step_x] as f32 - c).abs();
            let dy = (luma[(y + step_y) * w + x] as f32 - c).abs();
            let nx = x as f32 / w as f32;
            let ny = y as f32 / h as f32;
            // Gentle rule-of-thirds / center attention prior
            let cx = nx - 0.5;
            let cy = ny - 0.45;
            let prior = (1.0 - (cx * cx + cy * cy) * 1.1).clamp(0.35, 1.0);
            let score = (dx + dy) * prior;
            if score > top1.2 {
                if (nx - top1.0).abs() > 0.14 || (ny - top1.1).abs() > 0.14 {
                    top2 = top1;
                }
                top1 = (nx, ny, score);
            } else if score > top2.2
                && ((nx - top1.0).abs() > 0.14 || (ny - top1.1).abs() > 0.14)
            {
                top2 = (nx, ny, score);
            }
            x += step_x;
        }
        y += step_y;
    }

    HfDualPoleSaliency {
        pole1: [top1.0, top1.1],
        pole2: [top2.0, top2.1],
        ..HfDualPoleSaliency::default()
    }
}

/// Computes the 32x32 HEVC CTU Dual-Pole QP-Delta ROI plan & recommended NVENC AQ strength.
pub fn hc_e4_build_hevc_roi_summary(
    luma: &[u8],
    w: usize,
    h: usize,
    out_w: u32,
    out_h: u32,
) -> HcNvencRoiReport {
    let caps: AdaNvencCaps = probe_ada_nvenc_silicon();
    let sal = hc_e4_analyze_frame_saliency(luma, w, h);
    let (_map, qp_stats) = build_dual_pole_qp_delta_map(
        &sal,
        out_w,
        out_h,
        QpRoiPolicy {
            block_size: 32,
            roi_qp_delta: -5,
            bg_qp_delta: 6,
        },
    );
    let gain = qp_stats.est_perceptual_bitrate_gain_pct;
    let aq = if gain >= 28.0 {
        11u8
    } else if gain >= 20.0 {
        9u8
    } else {
        8u8
    };
    let note = format!(
        "AdaNVENC={} v{} | ROI={:.1}% | BG={:.1}% | EstGain={:.1}% | AQ={}",
        caps.ada_8th_gen_hw,
        caps.nvenc_api_ver,
        qp_stats.roi_boost_pct,
        qp_stats.bg_compress_pct,
        gain,
        aq
    );
    HcNvencRoiReport {
        ada_nvenc_ready: caps.ada_8th_gen_hw && caps.hevc_10bit_p010_ok,
        nvenc_api_ver: caps.nvenc_api_ver,
        qp_stats,
        est_bitrate_gain_pct: gain,
        recommended_aq_strength: aq,
        note,
    }
}

/// Computes a per-block QP delta map using dual-pole saliency for direct NVENC ROI control.
pub fn hc_e4_build_qp_delta_map(
    luma: &[u8],
    lw: usize,
    lh: usize,
    out_w: u32,
    out_h: u32,
    block_size: u32,
    roi_qp_delta: i8,
    bg_qp_delta: i8,
) -> Option<Vec<i8>> {
    if luma.len() < lw * lh || lw < 16 || lh < 16 {
        return None;
    }
    let sal = hc_e4_analyze_frame_saliency(luma, lw, lh);
    let (m, _) = build_dual_pole_qp_delta_map(
        &sal,
        out_w,
        out_h,
        QpRoiPolicy {
            block_size,
            roi_qp_delta,
            bg_qp_delta,
        },
    );
    Some(m)
}

/// Computes a per-block QP delta map using dual-pole saliency plus face-ROI priority boost.
#[allow(clippy::too_many_arguments)]
pub fn hc_e4_build_qp_delta_map_with_faces(
    luma: &[u8],
    lw: usize,
    lh: usize,
    faces_norm: &[[f32; 4]],
    out_w: u32,
    out_h: u32,
    block_size: u32,
    roi_qp_delta: i8,
    bg_qp_delta: i8,
) -> Option<Vec<i8>> {
    if luma.len() < lw * lh || lw < 16 || lh < 16 || block_size == 0 {
        return None;
    }
    let mut sal = hc_e4_analyze_frame_saliency(luma, lw, lh);
    if let Some(f0) = faces_norm.first() {
        sal.pole1 = [((f0[0] + f0[2]) * 0.5).clamp(0.0, 1.0), ((f0[1] + f0[3]) * 0.5).clamp(0.0, 1.0)];
    }
    if let Some(f1) = faces_norm.get(1) {
        sal.pole2 = [((f1[0] + f1[2]) * 0.5).clamp(0.0, 1.0), ((f1[1] + f1[3]) * 0.5).clamp(0.0, 1.0)];
    }
    let (mut m, _) = build_dual_pole_qp_delta_map(
        &sal,
        out_w,
        out_h,
        QpRoiPolicy { block_size, roi_qp_delta, bg_qp_delta },
    );
    if !faces_norm.is_empty() {
        let cols = out_w.div_ceil(block_size) as usize;
        let rows = out_h.div_ceil(block_size) as usize;
        let face_qp = (roi_qp_delta.saturating_sub(1)).clamp(-8, -4);
        for &fb in faces_norm {
            let bw = (fb[2] - fb[0]).max(0.0);
            let bh = (fb[3] - fb[1]).max(0.0);
            let ex0 = (fb[0] - bw * 0.10).clamp(0.0, 1.0);
            let ey0 = (fb[1] - bh * 0.10).clamp(0.0, 1.0);
            let ex1 = (fb[2] + bw * 0.10).clamp(0.0, 1.0);
            let ey1 = (fb[3] + bh * 0.10).clamp(0.0, 1.0);
            let c0 = (ex0 * cols as f32).floor() as usize;
            let r0 = (ey0 * rows as f32).floor() as usize;
            let c1 = ((ex1 * cols as f32).ceil() as usize).min(cols);
            let r1 = ((ey1 * rows as f32).ceil() as usize).min(rows);
            for ry in r0..r1 {
                for cx in c0..c1 {
                    let idx = ry * cols + cx;
                    if idx < m.len() {
                        m[idx] = m[idx].min(face_qp);
                    }
                }
            }
        }
    }
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_e4_roi_builds_valid_4k_hevc_ctu_plan() {
        let mut luma = vec![40u8; 160 * 90];
        for y in 25..55 {
            for x in 60..100 {
                luma[y * 160 + x] = if (x + y) % 2 == 0 { 230 } else { 30 };
            }
        }
        let rep = hc_e4_build_hevc_roi_summary(&luma, 160, 90, 3840, 2160);
        assert!(rep.qp_stats.roi_blocks > 0);
        assert!(rep.qp_stats.bg_blocks > 0);
        assert!(rep.est_bitrate_gain_pct >= 8.0);
        assert!((8..=12).contains(&rep.recommended_aq_strength));

        let faces = [[0.40f32, 0.25, 0.60, 0.55]];
        let qm = hc_e4_build_qp_delta_map_with_faces(&luma, 160, 90, &faces, 3840, 2160, 32, -5, 6).expect("face qp map");
        let cols = 3840usize.div_ceil(32);
        let center_qp = qm[27 * cols + 60];
        assert!(center_qp <= -6, "expected face CTU QP <= -6, got {}", center_qp);
    }
}

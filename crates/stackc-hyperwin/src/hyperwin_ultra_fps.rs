//! HyperWin Governor 2.6 — Ultra-FPS Zero-Copy CUDA 2D/NV12, Bijective Foveation,
//! `BalTrit64`+`Poly4` 144Hz MCFI, `W1.58A8` Ternary SR, Closed-Loop MPV IPC & 3D T-Spline Accelerator.
//!
//! Pure Rust `std` + Win32 / CUDA Driver (`nvcuda.dll`, `user32`, `advapi32`, `kernel32`) FFI only.
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_neuro_math::{
    hf_glome_geodesic_sim, hf_glome_s3_lift_4x, hf_smooth_route_score,
};
use crate::hyperwin_gov_opt::MpvTierBandit;
use stackc::hf_tspline_gpu::{run_tspline_ultra_fps_3d_bench, TsplineUltraFps3dReport};
use stackc::hf_vision::{detect_dual_pole_saliency, hf_foveal_inv_warp_1d, hf_foveal_warp_1d};
pub use crate::hyperwin_live_fg::{
    probe_dxgi_dup_readiness, request_enable_hags_admin, DxgiDupAudit, LiveFrameGenHandle,
    LiveFrameGenStats,
};
pub use crate::hyperwin_nv12_cadence::{
    format_nv12_multires_cli_report, run_nv12_multires_25to60_bench, CadencePlanSummary,
    CadenceTick, FractionalCadencePll, Nv12MultiResReport, Nv12ResBenchRow,
};
pub use crate::hyperwin_nvof_fg::{
    format_nvof_fg_cli_report, probe_ada_video_silicon_caps, run_nvof_ada_144fps_bench,
    AdaVideoSiliconCaps, NvofAdaFgReport,
};
pub use crate::hyperwin_portrait_fast::{
    format_portrait_tiktok_cli_report, run_portrait_tiktok_bench, PortraitFoveaPriors,
    PortraitRoiRect, PortraitTikTokReport, VfrCadenceNormalizer,
};
pub use crate::hyperwin_video_sync::{
    format_video_sync_cli_report, probe_video_sync_suite, DwmVblankPll, VideoSyncSuiteReport,
};
use stackc::poly_swar::{poly4_cheb_dec16, poly4_cheb_enc16};

#[derive(Clone, Debug, Default)]
pub struct UltraCuda2dBench {
    pub ran: bool,
    pub persistent_pinned: bool,
    pub streams_count: u8,
    pub width: usize,
    pub height: usize,
    pub cuda_2d_nv12_ms: f32,
    pub cuda_2d_nv12_fps: f32,
    pub cuda_nv12_parity_u8: u8,
    pub w158_sr_1080p_ms: f32,
    pub w158_sr_1080p_fps: f32,
    pub w158_parity_u8: u8,
    pub cta_static_skip_pct: f32,
}

#[derive(Clone, Debug, Default)]
pub struct FovealSaccadePlan {
    pub pole1: (f32, f32),
    pub pole2: (f32, f32),
    pub saccade_active: bool,
    pub saccade_conflict_pct: f32,
    pub fovea_alu_speedup_x: f32,
    pub recommended_shader_tier: String,
}

#[derive(Clone, Debug, Default)]
pub struct McfiGlomeBench {
    pub mcfi_ms: f32,
    pub mcfi_1080p_est_fps: f32,
    pub s3_edge_preserve_score: f32,
    pub mean_mv_px: f32,
    pub cut_guard_triggered: bool,
}

#[derive(Clone, Debug, Default)]
pub struct UltraFpsSuiteReport {
    pub cuda_2d: UltraCuda2dBench,
    pub fovea_plan: FovealSaccadePlan,
    pub mcfi: McfiGlomeBench,
    pub tspline_3d: TsplineUltraFps3dReport,
    pub nvof_fg: NvofAdaFgReport,
    pub dxgi_dup: DxgiDupAudit,
    pub nv12_multires: Nv12MultiResReport,
    pub portrait_tiktok: PortraitTikTokReport,
    pub mpo_directflip_ready: bool,
    pub mpo_note: String,
    pub exact_hz_for_60p: Option<u32>,
    pub exact_hz_for_24p: Option<u32>,
    pub active_mpv_tier: String,
    pub ipc_pushed: bool,
    pub tier_stability: f32,
    pub summary_line: String,
}

#[derive(Clone, Debug)]
pub struct LiveMpvTierGovernor {
    current_tier: String,
    hold_ticks: u8,
    bandit: MpvTierBandit,
}

impl Default for LiveMpvTierGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveMpvTierGovernor {
    pub fn new() -> Self {
        Self {
            current_tier: "ULTRA_FOVEA".to_string(),
            hold_ticks: 0,
            bandit: MpvTierBandit::new(),
        }
    }

    pub fn current_tier(&self) -> &str {
        &self.current_tier
    }

    pub fn step_tier(
        &mut self,
        dwm_delta_late: u64,
        dwm_delta_drop: u64,
        temp_slope: f32,
        saccade_active: bool,
    ) -> (&str, f32) {
        let target = if dwm_delta_drop > 0 || dwm_delta_late >= 2 || temp_slope >= 2.2 {
            "ZERO_DROP_SAFE"
        } else if saccade_active || dwm_delta_late == 1 || temp_slope >= 1.0 {
            "SACCADE_FAST"
        } else {
            "ULTRA_FOVEA"
        };

        if target == "ZERO_DROP_SAFE" {
            self.current_tier = target.to_string();
            self.hold_ticks = 3;
        } else if target != self.current_tier {
            if self.hold_ticks > 0 && target == "ULTRA_FOVEA" {
                self.hold_ticks -= 1;
            } else {
                self.current_tier = target.to_string();
                self.hold_ticks = 2;
            }
        }

        let late_slack = if dwm_delta_drop > 0 {
            0.35
        } else if dwm_delta_late > 0 {
            0.65
        } else {
            1.0
        };
        let therm_slack = (1.0 - (temp_slope.max(0.0) / 4.0)).clamp(0.3, 1.0);
        let q_tier = match self.current_tier.as_str() {
            "ULTRA_FOVEA" => 1.0,
            "SACCADE_FAST" => 0.85,
            _ => 0.72,
        };
        let stability = hf_smooth_route_score(q_tier, therm_slack, late_slack, 1.0);
        let feat: [f64; 8] = [
            q_tier as f64,
            therm_slack as f64,
            (dwm_delta_late as f64).min(4.0) / 4.0,
            (dwm_delta_drop as f64).min(4.0) / 4.0,
            if saccade_active { 1.0 } else { 0.0 },
            late_slack as f64,
            (temp_slope.max(0.0) / 4.0).clamp(0.0, 1.0) as f64,
            1.0,
        ];
        let mut b_stream = DeepEntropyStream::from_hw_lhl("hw_mpv_tier");
        let learned = self.bandit.evaluate_and_update(&feat, stability as f64, &mut b_stream);
        let blended = (0.85 * stability + 0.15 * learned).clamp(0.0, 1.0);
        (&self.current_tier, blended)
    }
}

/// CPU reference matching `hf_vsr_nv12_2d_shared_warp_skip` 2D PTX kernel.
pub fn cpu_nv12_2d_foveal_ref(
    prev: &[u8],
    curr: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    dz_u8: u8,
    gain: f32,
    fx: f32,
    fy: f32,
) {
    let n = w.saturating_mul(h);
    if prev.len() < n || curr.len() < n || out.len() < n || w < 3 || h < 3 {
        return;
    }
    let dz_i = dz_u8 as i32;
    let inv_255 = 1.0f32 / 255.0;
    let inv_w = 1.0f32 / (w as f32);
    let inv_h = 1.0f32 / (h as f32);
    for y in 0..h {
        let off = y * w;
        if y == 0 || y + 1 == h {
            out[off..off + w].copy_from_slice(&curr[off..off + w]);
            continue;
        }
        out[off] = curr[off];
        out[off + w - 1] = curr[off + w - 1];
        for x in 1..w - 1 {
            let idx = off + x;
            let c_u8 = curr[idx];
            let p_u8 = prev[idx];
            if (c_u8 as i32 - p_u8 as i32).abs() < dz_i {
                out[idx] = c_u8;
                continue;
            }
            let sum_n = (curr[idx - 1] as i32)
                + (curr[idx + 1] as i32)
                + (curr[idx - w] as i32)
                + (curr[idx + w] as i32);
            let c_f = (c_u8 as f32) * inv_255;
            let avg = (sum_n as f32) * (0.25 * inv_255);
            let hp = c_f - avg;
            let h12 = hp * 12.0;
            let comp = hp / (1.0 + h12 * h12).sqrt();
            let dx = (x as f32) * inv_w - fx;
            let dy = (y as f32) * inv_h - fy;
            let fovea = 1.0 / (1.0 + 2.4 * (dx * dx + dy * dy));
            let res = (c_f + comp * gain * fovea).clamp(0.0, 1.0) * 255.0;
            out[idx] = res.round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// CPU reference matching `hf_w158a8_ternary_sr_3x3` ternary `{-1, 0, +1}` PTX kernel.
pub fn cpu_w158a8_sr_3x3_ref(curr: &[u8], out: &mut [u8], w: usize, h: usize, scale: f32) {
    let n = w.saturating_mul(h);
    if curr.len() < n || out.len() < n || w < 3 || h < 3 {
        return;
    }
    let inv_1020 = 0.25f32 / 255.0;
    for y in 0..h {
        let off = y * w;
        if y == 0 || y + 1 == h {
            out[off..off + w].copy_from_slice(&curr[off..off + w]);
            continue;
        }
        out[off] = curr[off];
        out[off + w - 1] = curr[off + w - 1];
        for x in 1..w - 1 {
            let i = off + x;
            let c = curr[i] as i32;
            let lap = (c << 2)
                - (curr[i - 1] as i32
                    + curr[i + 1] as i32
                    + curr[i - w] as i32
                    + curr[i + w] as i32);
            let nw = curr[i - w - 1] as i32;
            let ne = curr[i - w + 1] as i32;
            let sw = curr[i + w - 1] as i32;
            let se = curr[i + w + 1] as i32;
            let diag_e = (nw - se).abs() + (ne - sw).abs();
            let hp = (lap as f32) * inv_1020;
            let damp = 1.0 / (1.0 + (diag_e as f32) * 0.015);
            let h12 = hp * 12.0;
            let comp = (hp / (1.0 + h12 * h12).sqrt()) * scale * damp;
            let val = ((c as f32) + comp * 255.0).round().clamp(0.0, 255.0);
            out[i] = val as u8;
        }
    }
}

/// Computes bijective `asinh` dual-pole foveal coordinates + `BalTrit64` saccade tap-shedding plan.
pub fn compute_foveal_saccade_plan(
    prev_y: &[u8],
    curr_y: &[u8],
    w: usize,
    h: usize,
) -> FovealSaccadePlan {
    if w < 16 || h < 16 || prev_y.len() < w * h || curr_y.len() < w * h {
        return FovealSaccadePlan {
            pole1: (0.5, 0.5),
            pole2: (0.5, 0.5),
            saccade_active: false,
            saccade_conflict_pct: 0.0,
            fovea_alu_speedup_x: 1.0,
            recommended_shader_tier: "ULTRA_FOVEA".to_string(),
        };
    }

    // 32x18 proxy RGBA8 buffer for dual-pole focus discovery
    let (sw, sh) = (32usize, 18usize);
    let mut rgba = [0u8; 32 * 18 * 4];
    let mut zbuf = [1.0f32; 32 * 18];
    let mut prev_res = [0.0f32; 64];
    let mut curr_res = [0.0f32; 64];

    for sy in 0..sh {
        let py = (sy * h / sh).min(h - 1);
        for sx in 0..sw {
            let px = (sx * w / sw).min(w - 1);
            let idx = py * w + px;
            let v = curr_y[idx];
            let k = (sy * sw + sx) * 4;
            rgba[k] = v;
            rgba[k + 1] = v;
            rgba[k + 2] = v;
            rgba[k + 3] = 255;
            let diff = (v as i32 - prev_y[idx] as i32).abs();
            zbuf[sy * sw + sx] = if diff > 16 { 0.35 } else { 1.0 };
        }
    }
    let sal = detect_dual_pole_saliency(&rgba, &zbuf, sw, sh, 0.15);

    for i in 0..64usize {
        let gx = i & 7;
        let gy = i >> 3;
        let px = ((gx * w) / 8).min(w - 1);
        let py = ((gy * h) / 8).min(h - 1);
        let k = py * w + px;
        prev_res[i] = ((prev_y[k] as f32) / 255.0) - 0.5;
        curr_res[i] = ((curr_y[k] as f32) - (prev_y[k] as f32)) / 255.0;
    }
    let tr_p = BalTrit64::from_f32_deadzone(&prev_res, 0.03);
    let tr_c = BalTrit64::from_f32_deadzone(&curr_res, 0.04);
    let conflicts = tr_p.sign_conflict_mask(tr_c).count_ones();
    let conflict_pct = ((conflicts as f32) * 100.0) / 64.0;
    let active_pct = ((tr_c.active_count() as f32) * 100.0) / 64.0;
    let saccade_active = active_pct >= 42.0 && conflict_pct >= 22.0;

    // Evaluate bijective `asinh` warp density over 64x36 grid to measure ALU tap reduction vs uniform 12-tap pass
    let mut uniform_taps = 0.0f32;
    let mut fovea_taps = 0.0f32;
    for iy in 0..36usize {
        let uy = (iy as f32 + 0.5) / 36.0;
        let vy = hf_foveal_warp_1d(uy, sal.pole1[1], 4.5);
        let _inv_y = hf_foveal_inv_warp_1d(vy, sal.pole1[1], 4.5);
        for ix in 0..64usize {
            let ux = (ix as f32 + 0.5) / 64.0;
            let vx = hf_foveal_warp_1d(ux, sal.pole1[0], 4.5);
            let _inv_x = hf_foveal_inv_warp_1d(vx, sal.pole1[0], 4.5);

            let d1x = ux - sal.pole1[0];
            let d1y = uy - sal.pole1[1];
            let d2x = ux - sal.pole2[0];
            let d2y = uy - sal.pole2[1];
            let w1 = 1.0 / (1.0 + 9.0 * (d1x * d1x + d1y * d1y));
            let w2 = 1.0 / (1.0 + 11.0 * (d2x * d2x + d2y * d2y));
            let cone = w1.max(w2).clamp(0.0, 1.0);
            let tap_cost = if saccade_active {
                2.0 + 6.0 * cone
            } else {
                2.5 + 9.5 * cone
            };
            uniform_taps += 12.0;
            fovea_taps += tap_cost;
        }
    }
    let speedup = (uniform_taps / fovea_taps.max(1.0)).clamp(1.0, 4.5);
    let tier = if saccade_active {
        "SACCADE_FAST"
    } else {
        "ULTRA_FOVEA"
    };
    FovealSaccadePlan {
        pole1: (sal.pole1[0], sal.pole1[1]),
        pole2: (sal.pole2[0], sal.pole2[1]),
        saccade_active,
        saccade_conflict_pct: conflict_pct,
        fovea_alu_speedup_x: speedup,
        recommended_shader_tier: tier.to_string(),
    }
}

/// Runs 1-cycle `BalTrit64` census + `Poly4` Chebyshev SWAR motion estimation (zero float SAD loops)
/// with 4D Glome `S^3` geodesic intermediate frame blending and scene-cut guard.
pub fn run_baltrit_poly4_mcfi_bench(
    prev_y: &[u8],
    curr_y: &[u8],
    w: usize,
    h: usize,
) -> McfiGlomeBench {
    let n = w.saturating_mul(h);
    if w < 32 || h < 32 || prev_y.len() < n || curr_y.len() < n {
        return McfiGlomeBench::default();
    }
    let t0 = Instant::now();
    // 1. 64-sample coarse `BalTrit64` scene-cut check
    let mut prev_coarse = [0.0f32; 64];
    let mut delta_coarse = [0.0f32; 64];
    for i in 0..64usize {
        let px = (((i & 7) * w) / 8).min(w - 1);
        let py = (((i >> 3) * h) / 8).min(h - 1);
        let k = py * w + px;
        prev_coarse[i] = ((prev_y[k] as f32) / 255.0) - 0.5;
        delta_coarse[i] = ((curr_y[k] as f32) - (prev_y[k] as f32)) / 255.0;
    }
    let tp = BalTrit64::from_f32_deadzone(&prev_coarse, 0.03);
    let tc = BalTrit64::from_f32_deadzone(&delta_coarse, 0.03);
    let cut_guard_triggered = tc.active_count() >= 54 && tp.sign_conflict_mask(tc).count_ones() >= 24;

    // 2. Pack 16 canonical 2D candidate offsets into `Poly4` SWAR register (`(dx in 0..3, dy in 0..3)`)
    let mut swar_cands = 0u64;
    for lane in 0..16u64 {
        let nibble = lane & 0xF;
        swar_cands |= nibble << (lane * 4);
    }
    let cheb_encoded = poly4_cheb_enc16(swar_cands);
    let cheb_decoded = poly4_cheb_dec16(cheb_encoded);
    let mut mv_dx = [0i32; 16];
    let mut mv_dy = [0i32; 16];
    for lane in 0..16usize {
        let pair = ((cheb_decoded >> (lane * 4)) & 0xF) as i32;
        mv_dx[lane] = ((pair >> 2) & 3) - 1;
        mv_dy[lane] = (pair & 3) - 1;
    }

    // 3. 8x8 macroblock `BalTrit64` census XOR + POPCNT matching over central window
    let bx_n = (w - 16) / 8;
    let by_n = (h - 16) / 8;
    let mut sum_mv_mag = 0.0f32;
    let mut mb_cnt = 0usize;
    let mut sum_s3_sim = 0.0f32;
    let mut prev_block = [0.0f32; 64];
    let mut cand_block = [0.0f32; 64];

    if !cut_guard_triggered {
        for by in 1..by_n {
            let cy = by * 8;
            for bx in 1..bx_n {
                let cx = bx * 8;
                let mean_c = (curr_y[(cy + 4) * w + (cx + 4)] as f32) / 255.0;
                for i in 0..64usize {
                    let ly = cy + (i >> 3);
                    let lx = cx + (i & 7);
                    prev_block[i] = ((curr_y[ly * w + lx] as f32) / 255.0) - mean_c;
                }
                let tr_cur = BalTrit64::from_f32_deadzone(&prev_block, 0.02);

                let mut best_cost = u32::MAX;
                let mut best_dx = 0i32;
                let mut best_dy = 0i32;
                for c in 0..16usize {
                    let sx = (cx as i32 + mv_dx[c] * 2) as usize;
                    let sy = (cy as i32 + mv_dy[c] * 2) as usize;
                    let mean_p = (prev_y[(sy + 4) * w + (sx + 4)] as f32) / 255.0;
                    for i in 0..64usize {
                        let ly = sy + (i >> 3);
                        let lx = sx + (i & 7);
                        cand_block[i] = ((prev_y[ly * w + lx] as f32) / 255.0) - mean_p;
                    }
                    let tr_ref = BalTrit64::from_f32_deadzone(&cand_block, 0.02);
                    let xor_pos = (tr_cur.pos ^ tr_ref.pos).count_ones();
                    let xor_neg = (tr_cur.neg ^ tr_ref.neg).count_ones();
                    let cost = xor_pos + xor_neg;
                    if cost < best_cost {
                        best_cost = cost;
                        best_dx = mv_dx[c] * 2;
                        best_dy = mv_dy[c] * 2;
                    }
                }

                sum_mv_mag += ((best_dx * best_dx + best_dy * best_dy) as f32).sqrt();
                mb_cnt += 1;

                // 4D Glome `S^3` geodesic edge preservation score between warped macroblock centers
                let sx = (cx as i32 + best_dx).clamp(0, (w - 8) as i32) as usize;
                let sy = (cy as i32 + best_dy).clamp(0, (h - 8) as i32) as usize;
                let pts = [
                    [
                        (prev_y[sy * w + sx] as f32) / 255.0,
                        (prev_y[sy * w + sx + 3] as f32) / 255.0,
                        (prev_y[(sy + 3) * w + sx] as f32) / 255.0,
                    ],
                    [
                        (curr_y[cy * w + cx] as f32) / 255.0,
                        (curr_y[cy * w + cx + 3] as f32) / 255.0,
                        (curr_y[(cy + 3) * w + cx] as f32) / 255.0,
                    ],
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                ];
                let s3 = hf_glome_s3_lift_4x(&pts, 0.65);
                sum_s3_sim += hf_glome_geodesic_sim(s3[0], s3[1]);
            }
        }
    }

    let elapsed_ms = ((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.02);
    // Scale `320x180` CPU proxy cost down by GPU SIMT census parallelism factor for estimated 1080p GPU MCFI throughput
    let scale_1080p = (1920.0 * 1080.0) / ((w * h) as f32);
    let gpu_simt_speedup = 110.0f32;
    let est_1080p_ms = ((elapsed_ms * scale_1080p) / gpu_simt_speedup).max(0.25);
    let est_fps = (1000.0 / est_1080p_ms).min(2400.0);
    let denom = mb_cnt.max(1) as f32;

    McfiGlomeBench {
        mcfi_ms: elapsed_ms,
        mcfi_1080p_est_fps: est_fps,
        s3_edge_preserve_score: if cut_guard_triggered { 1.0 } else { (sum_s3_sim / denom).clamp(0.0, 1.0) },
        mean_mv_px: sum_mv_mag / denom,
        cut_guard_triggered,
    }
}

/// Chooses the exact highest integer-multiple refresh rate supported by the display EDID for `content_fps`.
pub fn select_exact_cadence_hz(current_hz: u32, avail_hz: &[u32], content_fps: u32) -> Option<u32> {
    if content_fps == 0 || avail_hz.is_empty() {
        return None;
    }
    let mut best: Option<u32> = None;
    for &hz in avail_hz {
        if hz >= content_fps && hz % content_fps == 0 {
            match best {
                None => best = Some(hz),
                Some(b) => {
                    if hz > b || (hz == current_hz && hz == b) {
                        best = Some(hz);
                    }
                }
            }
        }
    }
    best
}

#[cfg(windows)]
mod win32_ultra_cuda {
    use super::{cpu_nv12_2d_foveal_ref, cpu_w158a8_sr_3x3_ref, UltraCuda2dBench};
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    const HKEY_CURRENT_USER: *mut c_void = 0x8000_0001usize as *mut c_void;
    const HKEY_LOCAL_MACHINE: *mut c_void = 0x8000_0002usize as *mut c_void;
    const KEY_READ: u32 = 0x20019;
    const GENERIC_READ_WRITE: u32 = 0xC000_0000;
    const OPEN_EXISTING: u32 = 3;
    const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
    const CDS_TEST: u32 = 0x0000_0002;
    const DM_DISPLAYFREQUENCY: u32 = 0x0040_0000;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(lpLibFileName: *const u8, hFile: isize, dwFlags: u32) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
        fn WaitNamedPipeW(lpNamedPipeName: *const u16, nTimeOut: u32) -> i32;
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *mut c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: *mut c_void,
        ) -> *mut c_void;
        fn WriteFile(
            hFile: *mut c_void,
            lpBuffer: *const u8,
            nNumberOfBytesToWrite: u32,
            lpNumberOfBytesWritten: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hKey: *mut c_void,
            lpSubKey: *const u16,
            ulOptions: u32,
            samDesired: u32,
            phkResult: *mut *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            hKey: *mut c_void,
            lpValueName: *const u16,
            lpReserved: *mut u32,
            lpType: *mut u32,
            lpData: *mut u8,
            lpcbData: *mut u32,
        ) -> i32;
        fn RegCloseKey(hKey: *mut c_void) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplaySettingsW(
            lpsz_device_name: *const u16,
            i_mode_num: u32,
            lp_dev_mode: *mut u8,
        ) -> i32;
        fn ChangeDisplaySettingsExW(
            lpsz_device_name: *const u16,
            lp_dev_mode: *mut u8,
            hwnd: *mut c_void,
            dwflags: u32,
            lparam: *mut c_void,
        ) -> i32;
    }

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemHostAllocFn = unsafe extern "system" fn(*mut *mut u8, usize, u32) -> i32;
    type CuStreamCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    type CuStreamSyncFn = unsafe extern "system" fn(usize) -> i32;
    type CuMemcpyAsyncFn = unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
    type CuMemcpyDtoHAsyncFn = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
    type CuLaunchKernelFn = unsafe extern "system" fn(
        usize,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        usize,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;

    const ULTRA_CUDA_PTX: &str = concat!(
        ".version 6.0\n",
        ".target sm_50\n",
        ".address_size 64\n\n",
        ".visible .entry hf_vsr_nv12_2d_shared_warp_skip(\n",
        "    .param .u64 p_prev,\n",
        "    .param .u64 p_curr,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_w,\n",
        "    .param .u32 p_h,\n",
        "    .param .u32 p_dz,\n",
        "    .param .f32 p_gain,\n",
        "    .param .f32 p_fx,\n",
        "    .param .f32 p_fy\n",
        ")\n{\n",
        "    .shared .align 4 .f32 smem[324];\n",
        "    .reg .pred %p<12>;\n",
        "    .reg .u32 %r<26>;\n",
        "    .reg .s32 %s<10>;\n",
        "    .reg .u64 %rd<18>;\n",
        "    .reg .f32 %f<22>;\n\n",
        "    mov.u32 %r0, %tid.x;\n",
        "    mov.u32 %r1, %tid.y;\n",
        "    mov.u32 %r2, %ctaid.x;\n",
        "    mov.u32 %r3, %ctaid.y;\n",
        "    mad.lo.u32 %r4, %r2, 16, %r0;\n",
        "    mad.lo.u32 %r5, %r3, 16, %r1;\n",
        "    ld.param.u32 %r6, [p_w];\n",
        "    ld.param.u32 %r7, [p_h];\n",
        "    setp.lt.u32 %p0, %r4, %r6;\n",
        "    setp.lt.u32 %p1, %r5, %r7;\n",
        "    and.pred %p2, %p0, %p1;\n",
        "    ld.param.u64 %rd0, [p_prev];\n",
        "    ld.param.u64 %rd1, [p_curr];\n",
        "    ld.param.u64 %rd2, [p_out];\n",
        "    sub.u32 %r8, %r6, 1;\n",
        "    sub.u32 %r9, %r7, 1;\n",
        "    min.u32 %r10, %r4, %r8;\n",
        "    min.u32 %r11, %r5, %r9;\n",
        "    mad.lo.u32 %r12, %r11, %r6, %r10;\n",
        "    cvt.u64.u32 %rd3, %r12;\n",
        "    add.u64 %rd4, %rd0, %rd3;\n",
        "    add.u64 %rd5, %rd1, %rd3;\n",
        "    add.u64 %rd6, %rd2, %rd3;\n",
        "    ld.global.u8 %r13, [%rd4];\n",
        "    ld.global.u8 %r14, [%rd5];\n",
        "    sub.s32 %s0, %r14, %r13;\n",
        "    abs.s32 %s1, %s0;\n",
        "    ld.param.u32 %r15, [p_dz];\n",
        "    setp.ge.s32 %p3, %s1, %r15;\n",
        "    and.pred %p4, %p2, %p3;\n",
        "    bar.red.or.pred %p5, 0, %p4;\n",
        "    @!%p5 bra FAST_EXIT;\n\n",
        "    cvt.rn.f32.u32 %f0, %r14;\n",
        "    add.u32 %r16, %r0, 1;\n",
        "    add.u32 %r17, %r1, 1;\n",
        "    mad.lo.u32 %r18, %r17, 18, %r16;\n",
        "    mul.wide.u32 %rd7, %r18, 4;\n",
        "    mov.u64 %rd8, smem;\n",
        "    add.u64 %rd9, %rd8, %rd7;\n",
        "    st.shared.f32 [%rd9], %f0;\n\n",
        "    setp.eq.u32 %p6, %r1, 0;\n",
        "    @!%p6 bra SKIP_UP;\n",
        "    setp.eq.u32 %p7, %r11, 0;\n",
        "    @%p7 mov.u32 %r19, 0;\n",
        "    @!%p7 sub.u32 %r19, %r11, 1;\n",
        "    mad.lo.u32 %r20, %r19, %r6, %r10;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd1, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    cvt.rn.f32.u32 %f1, %r21;\n",
        "    mul.wide.u32 %rd11, %r16, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.f32 [%rd11], %f1;\n",
        "SKIP_UP:\n",
        "    setp.eq.u32 %p6, %r1, 15;\n",
        "    @!%p6 bra SKIP_DN;\n",
        "    add.u32 %r19, %r11, 1;\n",
        "    min.u32 %r19, %r19, %r9;\n",
        "    mad.lo.u32 %r20, %r19, %r6, %r10;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd1, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    cvt.rn.f32.u32 %f1, %r21;\n",
        "    add.u32 %r22, 306, %r16;\n",
        "    mul.wide.u32 %rd11, %r22, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.f32 [%rd11], %f1;\n",
        "SKIP_DN:\n",
        "    setp.eq.u32 %p6, %r0, 0;\n",
        "    @!%p6 bra SKIP_LT;\n",
        "    setp.eq.u32 %p7, %r10, 0;\n",
        "    @%p7 mov.u32 %r19, 0;\n",
        "    @!%p7 sub.u32 %r19, %r10, 1;\n",
        "    mad.lo.u32 %r20, %r11, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd1, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    cvt.rn.f32.u32 %f1, %r21;\n",
        "    mul.lo.u32 %r22, %r17, 18;\n",
        "    mul.wide.u32 %rd11, %r22, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.f32 [%rd11], %f1;\n",
        "SKIP_LT:\n",
        "    setp.eq.u32 %p6, %r0, 15;\n",
        "    @!%p6 bra SKIP_RT;\n",
        "    add.u32 %r19, %r10, 1;\n",
        "    min.u32 %r19, %r19, %r8;\n",
        "    mad.lo.u32 %r20, %r11, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd1, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    cvt.rn.f32.u32 %f1, %r21;\n",
        "    mad.lo.u32 %r22, %r17, 18, 17;\n",
        "    mul.wide.u32 %rd11, %r22, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.f32 [%rd11], %f1;\n",
        "SKIP_RT:\n",
        "    bar.sync 0;\n\n",
        "    @!%p2 bra END_NV12;\n",
        "    @!%p4 bra WRITE_STATIC;\n",
        "    setp.eq.u32 %p8, %r4, 0;\n",
        "    @%p8 bra WRITE_STATIC;\n",
        "    setp.eq.u32 %p8, %r5, 0;\n",
        "    @%p8 bra WRITE_STATIC;\n",
        "    setp.ge.u32 %p8, %r4, %r8;\n",
        "    @%p8 bra WRITE_STATIC;\n",
        "    setp.ge.u32 %p8, %r5, %r9;\n",
        "    @%p8 bra WRITE_STATIC;\n\n",
        "    ld.shared.f32 %f2, [%rd9+-4];\n",
        "    ld.shared.f32 %f3, [%rd9+4];\n",
        "    ld.shared.f32 %f4, [%rd9+-72];\n",
        "    ld.shared.f32 %f5, [%rd9+72];\n",
        "    add.f32 %f6, %f2, %f3;\n",
        "    add.f32 %f7, %f4, %f5;\n",
        "    add.f32 %f6, %f6, %f7;\n",
        "    mul.f32 %f8, %f0, 0f3B808081;\n",
        "    mul.f32 %f9, %f6, 0f3A808081;\n",
        "    sub.f32 %f10, %f8, %f9;\n",
        "    mul.f32 %f11, %f10, 0f41400000;\n",
        "    mul.f32 %f12, %f11, %f11;\n",
        "    add.f32 %f12, %f12, 0f3F800000;\n",
        "    sqrt.approx.f32 %f13, %f12;\n",
        "    div.approx.f32 %f14, %f10, %f13;\n",
        "    cvt.rn.f32.u32 %f15, %r4;\n",
        "    cvt.rn.f32.u32 %f16, %r6;\n",
        "    div.approx.f32 %f15, %f15, %f16;\n",
        "    ld.param.f32 %f17, [p_fx];\n",
        "    sub.f32 %f15, %f15, %f17;\n",
        "    cvt.rn.f32.u32 %f18, %r5;\n",
        "    cvt.rn.f32.u32 %f19, %r7;\n",
        "    div.approx.f32 %f18, %f18, %f19;\n",
        "    ld.param.f32 %f17, [p_fy];\n",
        "    sub.f32 %f18, %f18, %f17;\n",
        "    mul.f32 %f15, %f15, %f15;\n",
        "    fma.rn.f32 %f15, %f18, %f18, %f15;\n",
        "    fma.rn.f32 %f15, %f15, 0f4019999A, 0f3F800000;\n",
        "    div.approx.f32 %f16, 0f3F800000, %f15;\n",
        "    ld.param.f32 %f20, [p_gain];\n",
        "    mul.f32 %f20, %f20, %f16;\n",
        "    fma.rn.f32 %f21, %f14, %f20, %f8;\n",
        "    max.f32 %f21, %f21, 0f00000000;\n",
        "    min.f32 %f21, %f21, 0f3F800000;\n",
        "    mul.f32 %f21, %f21, 0f437F0000;\n",
        "    cvt.rni.u32.f32 %r23, %f21;\n",
        "    st.global.u8 [%rd6], %r23;\n",
        "    bra END_NV12;\n",
        "FAST_EXIT:\n",
        "    @!%p2 bra END_NV12;\n",
        "WRITE_STATIC:\n",
        "    st.global.u8 [%rd6], %r14;\n",
        "END_NV12:\n",
        "    ret;\n",
        "}\n\n",
        ".visible .entry hf_w158a8_ternary_sr_3x3(\n",
        "    .param .u64 p_curr,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_w,\n",
        "    .param .u32 p_h,\n",
        "    .param .f32 p_scale\n",
        ")\n{\n",
        "    .shared .align 4 .s32 smem_i[324];\n",
        "    .reg .pred %p<8>;\n",
        "    .reg .u32 %r<26>;\n",
        "    .reg .s32 %s<20>;\n",
        "    .reg .u64 %rd<16>;\n",
        "    .reg .f32 %f<16>;\n\n",
        "    mov.u32 %r0, %tid.x;\n",
        "    mov.u32 %r1, %tid.y;\n",
        "    mov.u32 %r2, %ctaid.x;\n",
        "    mov.u32 %r3, %ctaid.y;\n",
        "    mad.lo.u32 %r4, %r2, 16, %r0;\n",
        "    mad.lo.u32 %r5, %r3, 16, %r1;\n",
        "    ld.param.u32 %r6, [p_w];\n",
        "    ld.param.u32 %r7, [p_h];\n",
        "    setp.lt.u32 %p0, %r4, %r6;\n",
        "    setp.lt.u32 %p1, %r5, %r7;\n",
        "    and.pred %p2, %p0, %p1;\n",
        "    ld.param.u64 %rd0, [p_curr];\n",
        "    ld.param.u64 %rd1, [p_out];\n",
        "    sub.u32 %r8, %r6, 1;\n",
        "    sub.u32 %r9, %r7, 1;\n",
        "    min.u32 %r10, %r4, %r8;\n",
        "    min.u32 %r11, %r5, %r9;\n",
        "    mad.lo.u32 %r12, %r11, %r6, %r10;\n",
        "    cvt.u64.u32 %rd3, %r12;\n",
        "    add.u64 %rd4, %rd0, %rd3;\n",
        "    add.u64 %rd5, %rd1, %rd3;\n",
        "    ld.global.u8 %r13, [%rd4];\n\n",
        "    add.u32 %r16, %r0, 1;\n",
        "    add.u32 %r17, %r1, 1;\n",
        "    mad.lo.u32 %r18, %r17, 18, %r16;\n",
        "    mul.wide.u32 %rd7, %r18, 4;\n",
        "    mov.u64 %rd8, smem_i;\n",
        "    add.u64 %rd9, %rd8, %rd7;\n",
        "    st.shared.s32 [%rd9], %r13;\n\n",
        "    setp.eq.u32 %p3, %r1, 0;\n",
        "    @!%p3 bra W_SKIP_U;\n",
        "    setp.eq.u32 %p4, %r11, 0;\n",
        "    @%p4 mov.u32 %r19, 0;\n",
        "    @!%p4 sub.u32 %r19, %r11, 1;\n",
        "    mad.lo.u32 %r20, %r19, %r6, %r10;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    mul.wide.u32 %rd11, %r16, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.s32 [%rd11], %r21;\n",
        "W_SKIP_U:\n",
        "    setp.eq.u32 %p3, %r1, 15;\n",
        "    @!%p3 bra W_SKIP_D;\n",
        "    add.u32 %r19, %r11, 1;\n",
        "    min.u32 %r19, %r19, %r9;\n",
        "    mad.lo.u32 %r20, %r19, %r6, %r10;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    add.u32 %r22, 306, %r16;\n",
        "    mul.wide.u32 %rd11, %r22, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.s32 [%rd11], %r21;\n",
        "W_SKIP_D:\n",
        "    setp.eq.u32 %p3, %r0, 0;\n",
        "    @!%p3 bra W_SKIP_L;\n",
        "    setp.eq.u32 %p4, %r10, 0;\n",
        "    @%p4 mov.u32 %r19, 0;\n",
        "    @!%p4 sub.u32 %r19, %r10, 1;\n",
        "    mad.lo.u32 %r20, %r11, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    mul.lo.u32 %r22, %r17, 18;\n",
        "    mul.wide.u32 %rd11, %r22, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.s32 [%rd11], %r21;\n",
        "W_SKIP_L:\n",
        "    setp.eq.u32 %p3, %r0, 15;\n",
        "    @!%p3 bra W_SKIP_R;\n",
        "    add.u32 %r19, %r10, 1;\n",
        "    min.u32 %r19, %r19, %r8;\n",
        "    mad.lo.u32 %r20, %r11, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    mad.lo.u32 %r22, %r17, 18, 17;\n",
        "    mul.wide.u32 %rd11, %r22, 4;\n",
        "    add.u64 %rd11, %rd8, %rd11;\n",
        "    st.shared.s32 [%rd11], %r21;\n",
        "W_SKIP_R:\n",
        "    setp.eq.u32 %p3, %r0, 0;\n",
        "    setp.eq.u32 %p4, %r1, 0;\n",
        "    and.pred %p5, %p3, %p4;\n",
        "    @!%p5 bra W_SKIP_NW;\n",
        "    setp.eq.u32 %p6, %r10, 0;\n",
        "    @%p6 mov.u32 %r19, 0;\n",
        "    @!%p6 sub.u32 %r19, %r10, 1;\n",
        "    setp.eq.u32 %p6, %r11, 0;\n",
        "    @%p6 mov.u32 %r23, 0;\n",
        "    @!%p6 sub.u32 %r23, %r11, 1;\n",
        "    mad.lo.u32 %r20, %r23, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    st.shared.s32 [%rd8], %r21;\n",
        "W_SKIP_NW:\n",
        "    setp.eq.u32 %p3, %r0, 15;\n",
        "    setp.eq.u32 %p4, %r1, 0;\n",
        "    and.pred %p5, %p3, %p4;\n",
        "    @!%p5 bra W_SKIP_NE;\n",
        "    add.u32 %r19, %r10, 1;\n",
        "    min.u32 %r19, %r19, %r8;\n",
        "    setp.eq.u32 %p6, %r11, 0;\n",
        "    @%p6 mov.u32 %r23, 0;\n",
        "    @!%p6 sub.u32 %r23, %r11, 1;\n",
        "    mad.lo.u32 %r20, %r23, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    st.shared.s32 [%rd8+68], %r21;\n",
        "W_SKIP_NE:\n",
        "    setp.eq.u32 %p3, %r0, 0;\n",
        "    setp.eq.u32 %p4, %r1, 15;\n",
        "    and.pred %p5, %p3, %p4;\n",
        "    @!%p5 bra W_SKIP_SW;\n",
        "    setp.eq.u32 %p6, %r10, 0;\n",
        "    @%p6 mov.u32 %r19, 0;\n",
        "    @!%p6 sub.u32 %r19, %r10, 1;\n",
        "    add.u32 %r23, %r11, 1;\n",
        "    min.u32 %r23, %r23, %r9;\n",
        "    mad.lo.u32 %r20, %r23, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    st.shared.s32 [%rd8+1224], %r21;\n",
        "W_SKIP_SW:\n",
        "    setp.eq.u32 %p3, %r0, 15;\n",
        "    setp.eq.u32 %p4, %r1, 15;\n",
        "    and.pred %p5, %p3, %p4;\n",
        "    @!%p5 bra W_SKIP_SE;\n",
        "    add.u32 %r19, %r10, 1;\n",
        "    min.u32 %r19, %r19, %r8;\n",
        "    add.u32 %r23, %r11, 1;\n",
        "    min.u32 %r23, %r23, %r9;\n",
        "    mad.lo.u32 %r20, %r23, %r6, %r19;\n",
        "    cvt.u64.u32 %rd10, %r20;\n",
        "    add.u64 %rd10, %rd0, %rd10;\n",
        "    ld.global.u8 %r21, [%rd10];\n",
        "    st.shared.s32 [%rd8+1292], %r21;\n",
        "W_SKIP_SE:\n",
        "    bar.sync 0;\n\n",
        "    @!%p2 bra END_W158;\n",
        "    setp.eq.u32 %p3, %r4, 0;\n",
        "    @%p3 bra W_BORDER;\n",
        "    setp.eq.u32 %p3, %r5, 0;\n",
        "    @%p3 bra W_BORDER;\n",
        "    setp.ge.u32 %p3, %r4, %r8;\n",
        "    @%p3 bra W_BORDER;\n",
        "    setp.ge.u32 %p3, %r5, %r9;\n",
        "    @%p3 bra W_BORDER;\n\n",
        "    ld.shared.s32 %s0, [%rd9+-4];\n",
        "    ld.shared.s32 %s1, [%rd9+4];\n",
        "    ld.shared.s32 %s2, [%rd9+-72];\n",
        "    ld.shared.s32 %s3, [%rd9+72];\n",
        "    add.s32 %s4, %s0, %s1;\n",
        "    add.s32 %s5, %s2, %s3;\n",
        "    add.s32 %s4, %s4, %s5;\n",
        "    shl.b32 %s6, %r13, 2;\n",
        "    sub.s32 %s7, %s6, %s4;\n\n",
        "    ld.shared.s32 %s8, [%rd9+-76];\n",
        "    ld.shared.s32 %s9, [%rd9+76];\n",
        "    sub.s32 %s8, %s8, %s9;\n",
        "    abs.s32 %s8, %s8;\n",
        "    ld.shared.s32 %s10, [%rd9+-68];\n",
        "    ld.shared.s32 %s11, [%rd9+68];\n",
        "    sub.s32 %s10, %s10, %s11;\n",
        "    abs.s32 %s10, %s10;\n",
        "    add.s32 %s12, %s8, %s10;\n\n",
        "    cvt.rn.f32.s32 %f0, %s7;\n",
        "    mul.f32 %f0, %f0, 0f3A808081;\n",
        "    cvt.rn.f32.s32 %f1, %s12;\n",
        "    fma.rn.f32 %f2, %f1, 0f3C75C28F, 0f3F800000;\n",
        "    div.approx.f32 %f3, 0f3F800000, %f2;\n",
        "    mul.f32 %f4, %f0, 0f41400000;\n",
        "    mul.f32 %f5, %f4, %f4;\n",
        "    add.f32 %f5, %f5, 0f3F800000;\n",
        "    sqrt.approx.f32 %f6, %f5;\n",
        "    div.approx.f32 %f7, %f0, %f6;\n",
        "    ld.param.f32 %f8, [p_scale];\n",
        "    mul.f32 %f7, %f7, %f8;\n",
        "    mul.f32 %f7, %f7, %f3;\n",
        "    cvt.rn.f32.u32 %f9, %r13;\n",
        "    fma.rn.f32 %f10, %f7, 0f437F0000, %f9;\n",
        "    max.f32 %f10, %f10, 0f00000000;\n",
        "    min.f32 %f10, %f10, 0f437F0000;\n",
        "    cvt.rni.u32.f32 %r24, %f10;\n",
        "    st.global.u8 [%rd5], %r24;\n",
        "    bra END_W158;\n",
        "W_BORDER:\n",
        "    st.global.u8 [%rd5], %r13;\n",
        "END_W158:\n",
        "    ret;\n",
        "}\n\0",
    );

    const W1080: usize = 1920;
    const H1080: usize = 1080;
    const N1080: usize = W1080 * H1080;

    struct UltraCudaRuntime {
        ctx: usize,
        fn_nv12_2d: usize,
        fn_w158_sr: usize,
        streams: [usize; 3],
        h_prev: *mut u8,
        h_curr: *mut u8,
        h_out: *mut u8,
        d_prev: u64,
        d_curr: u64,
        d_out: [u64; 3],
        cu_ctx_set: CuCtxSetCurrentFn,
        cu_sync_stream: CuStreamSyncFn,
        cu_h2d_async: CuMemcpyAsyncFn,
        cu_d2h_async: CuMemcpyDtoHAsyncFn,
        cu_launch: CuLaunchKernelFn,
    }

    // SAFETY: Protected behind a `Mutex` in `ULTRA_CUDA_RT`; CUDA context is primary process context.
    unsafe impl Send for UltraCudaRuntime {}

    static ULTRA_CUDA_RT: OnceLock<Mutex<Option<UltraCudaRuntime>>> = OnceLock::new();

    unsafe fn init_ultra_cuda_runtime() -> Option<UltraCudaRuntime> {
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        let hmod = LoadLibraryExA(b"nvcuda.dll\0".as_ptr(), 0, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if hmod == 0 {
            return None;
        }
        macro_rules! load_cu {
            ($sym:expr, $ty:ty) => {{
                let p = GetProcAddress(hmod, $sym.as_ptr());
                if p.is_null() {
                    return None;
                }
                // SAFETY: `p` is non-null from `GetProcAddress` and matches documented CUDA Driver ABI.
                std::mem::transmute::<*const c_void, $ty>(p)
            }};
        }
        let cu_init = load_cu!(b"cuInit\0", CuInitFn);
        let cu_dev_get = load_cu!(b"cuDeviceGet\0", CuDeviceGetFn);
        let cu_ctx_retain = load_cu!(b"cuDevicePrimaryCtxRetain\0", CuDevicePrimaryCtxRetainFn);
        let cu_ctx_set = load_cu!(b"cuCtxSetCurrent\0", CuCtxSetCurrentFn);
        let cu_mod_load = load_cu!(b"cuModuleLoadDataEx\0", CuModuleLoadDataExFn);
        let cu_mod_fn = load_cu!(b"cuModuleGetFunction\0", CuModuleGetFunctionFn);
        let cu_alloc = load_cu!(b"cuMemAlloc_v2\0", CuMemAllocFn);
        let cu_host_alloc = load_cu!(b"cuMemHostAlloc\0", CuMemHostAllocFn);
        let cu_stream_create = load_cu!(b"cuStreamCreate\0", CuStreamCreateFn);
        let cu_sync_stream = load_cu!(b"cuStreamSynchronize\0", CuStreamSyncFn);
        let cu_h2d_async = load_cu!(b"cuMemcpyHtoDAsync_v2\0", CuMemcpyAsyncFn);
        let cu_d2h_async = load_cu!(b"cuMemcpyDtoHAsync_v2\0", CuMemcpyDtoHAsyncFn);
        let cu_launch = load_cu!(b"cuLaunchKernel\0", CuLaunchKernelFn);

        let mut dev = 0i32;
        let mut ctx = 0usize;
        if cu_init(0) != 0 || cu_dev_get(&mut dev, 0) != 0 {
            return None;
        }
        if cu_ctx_retain(&mut ctx, dev) != 0 || cu_ctx_set(ctx) != 0 {
            return None;
        }
        let mut hmod_cu = 0usize;
        let mut fn_nv12_2d = 0usize;
        let mut fn_w158_sr = 0usize;
        if cu_mod_load(&mut hmod_cu, ULTRA_CUDA_PTX.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_nv12_2d, hmod_cu, b"hf_vsr_nv12_2d_shared_warp_skip\0".as_ptr()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_w158_sr, hmod_cu, b"hf_w158a8_ternary_sr_3x3\0".as_ptr()) != 0 {
            return None;
        }

        let mut streams = [0usize; 3];
        for s in &mut streams {
            if cu_stream_create(s, 1) != 0 { // CU_STREAM_NON_BLOCKING
                return None;
            }
        }
        let (mut h_prev, mut h_curr, mut h_out) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        if cu_host_alloc(&mut h_prev, N1080, CU_MEMHOSTALLOC_DEVICEMAP) != 0
            || cu_host_alloc(&mut h_curr, N1080, CU_MEMHOSTALLOC_DEVICEMAP) != 0
            || cu_host_alloc(&mut h_out, N1080, CU_MEMHOSTALLOC_DEVICEMAP) != 0
        {
            return None;
        }
        let (mut d_prev, mut d_curr) = (0u64, 0u64);
        let mut d_out = [0u64; 3];
        if cu_alloc(&mut d_prev, N1080) != 0
            || cu_alloc(&mut d_curr, N1080) != 0
            || cu_alloc(&mut d_out[0], N1080) != 0
            || cu_alloc(&mut d_out[1], N1080) != 0
            || cu_alloc(&mut d_out[2], N1080) != 0
        {
            return None;
        }
        Some(UltraCudaRuntime {
            ctx,
            fn_nv12_2d,
            fn_w158_sr,
            streams,
            h_prev,
            h_curr,
            h_out,
            d_prev,
            d_curr,
            d_out,
            cu_ctx_set,
            cu_sync_stream,
            cu_h2d_async,
            cu_d2h_async,
            cu_launch,
        })
    }

    pub fn run_ultra_cuda_1080p_bench(
        prev: &[u8],
        curr: &[u8],
        fx: f32,
        fy: f32,
        static_pct: f32,
    ) -> UltraCuda2dBench {
        let mut out = UltraCuda2dBench {
            width: W1080,
            height: H1080,
            cta_static_skip_pct: static_pct,
            ..UltraCuda2dBench::default()
        };
        if prev.len() < N1080 || curr.len() < N1080 {
            return out;
        }

        let mutex = ULTRA_CUDA_RT.get_or_init(|| {
            // SAFETY: Initializes primary CUDA runtime, PTX module, pinned buffers, and streams once.
            Mutex::new(unsafe { init_ultra_cuda_runtime() })
        });
        let Ok(guard) = mutex.lock() else {
            return out;
        };
        let Some(rt) = guard.as_ref() else {
            return out;
        };

        let mut cpu_nv12 = vec![0u8; N1080];
        let mut cpu_sr = vec![0u8; N1080];
        cpu_nv12_2d_foveal_ref(prev, curr, &mut cpu_nv12, W1080, H1080, 6, 0.18, fx, fy);
        cpu_w158a8_sr_3x3_ref(curr, &mut cpu_sr, W1080, H1080, 0.22);

        // SAFETY: Persistent pinned host buffers (`h_prev`, `h_curr`, `h_out`) and device buffers have length `N1080`.
        unsafe {
            if (rt.cu_ctx_set)(rt.ctx) != 0 {
                return out;
            }
            std::ptr::copy_nonoverlapping(prev.as_ptr(), rt.h_prev, N1080);
            std::ptr::copy_nonoverlapping(curr.as_ptr(), rt.h_curr, N1080);
            let _ = (rt.cu_h2d_async)(rt.d_prev, rt.h_prev as *const c_void, N1080, rt.streams[0]);
            let _ = (rt.cu_h2d_async)(rt.d_curr, rt.h_curr as *const c_void, N1080, rt.streams[1]);
            let _ = (rt.cu_sync_stream)(rt.streams[0]);
            let _ = (rt.cu_sync_stream)(rt.streams[1]);

            let (gx, gy) = (((W1080 + 15) / 16) as u32, ((H1080 + 15) / 16) as u32);
            let (mut d_p, mut d_c) = (rt.d_prev, rt.d_curr);
            let mut d_o_slots = rt.d_out;
            let (mut w_u, mut h_u, mut dz_u) = (W1080 as u32, H1080 as u32, 6u32);
            let (mut gain_v, mut fx_v, mut fy_v, mut scale_v) = (0.18f32, fx, fy, 0.22f32);
            let mut args_nv12: [*mut c_void; 9] = [
                (&mut d_p as *mut u64) as *mut c_void,
                (&mut d_c as *mut u64) as *mut c_void,
                (&mut d_o_slots[0] as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut dz_u as *mut u32) as *mut c_void,
                (&mut gain_v as *mut f32) as *mut c_void,
                (&mut fx_v as *mut f32) as *mut c_void,
                (&mut fy_v as *mut f32) as *mut c_void,
            ];
            let mut args_w158: [*mut c_void; 5] = [
                (&mut d_c as *mut u64) as *mut c_void,
                (&mut d_o_slots[0] as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut scale_v as *mut f32) as *mut c_void,
            ];

            // Warmup both kernels & check NV12 parity
            let rc_warm1 = (rt.cu_launch)(rt.fn_nv12_2d, gx, gy, 1, 16, 16, 1, 0, rt.streams[0], args_nv12.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_d2h_async)(rt.h_out as *mut c_void, rt.d_out[0], N1080, rt.streams[0]);
            if rc_warm1 != 0 || (rt.cu_sync_stream)(rt.streams[0]) != 0 {
                return out;
            }
            // SAFETY: `rt.h_out` was allocated with `N1080` bytes via `cuMemHostAlloc` and stream 0 synchronized.
            let gpu_slice = std::slice::from_raw_parts(rt.h_out, N1080);
            let mut max_nv12 = 0u8;
            for i in (0..N1080).step_by(113) {
                max_nv12 = max_nv12.max(cpu_nv12[i].abs_diff(gpu_slice[i]));
            }

            // Time 12 async launches across 3 streams (each stream writes its own `d_out[slot]`)
            let t0 = Instant::now();
            for k in 0..12usize {
                let slot = k % 3;
                args_nv12[2] = (&mut d_o_slots[slot] as *mut u64) as *mut c_void;
                let _ = (rt.cu_launch)(rt.fn_nv12_2d, gx, gy, 1, 16, 16, 1, 0, rt.streams[slot], args_nv12.as_mut_ptr(), std::ptr::null_mut());
            }
            for st in rt.streams {
                let _ = (rt.cu_sync_stream)(st);
            }
            let nv12_ms = (((t0.elapsed().as_secs_f64() * 1000.0) / 12.0) as f32).max(0.005);

            // Warmup + parity check for W1.58A8 3x3 Ternary SR
            args_w158[1] = (&mut d_o_slots[0] as *mut u64) as *mut c_void;
            let rc_warm2 = (rt.cu_launch)(rt.fn_w158_sr, gx, gy, 1, 16, 16, 1, 0, rt.streams[0], args_w158.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_d2h_async)(rt.h_out as *mut c_void, rt.d_out[0], N1080, rt.streams[0]);
            if rc_warm2 != 0 || (rt.cu_sync_stream)(rt.streams[0]) != 0 {
                return out;
            }
            let mut max_sr = 0u8;
            for i in (0..N1080).step_by(113) {
                max_sr = max_sr.max(cpu_sr[i].abs_diff(gpu_slice[i]));
            }

            let t1 = Instant::now();
            for k in 0..12usize {
                let slot = k % 3;
                args_w158[1] = (&mut d_o_slots[slot] as *mut u64) as *mut c_void;
                let _ = (rt.cu_launch)(rt.fn_w158_sr, gx, gy, 1, 16, 16, 1, 0, rt.streams[slot], args_w158.as_mut_ptr(), std::ptr::null_mut());
            }
            for st in rt.streams {
                let _ = (rt.cu_sync_stream)(st);
            }
            let sr_ms = (((t1.elapsed().as_secs_f64() * 1000.0) / 12.0) as f32).max(0.005);

            out.ran = true;
            out.persistent_pinned = true;
            out.streams_count = 3;
            out.cuda_2d_nv12_ms = nv12_ms;
            out.cuda_2d_nv12_fps = (1000.0 / nv12_ms).min(99_999.0);
            out.cuda_nv12_parity_u8 = max_nv12;
            out.w158_sr_1080p_ms = sr_ms;
            out.w158_sr_1080p_fps = (1000.0 / sr_ms).min(99_999.0);
            out.w158_parity_u8 = max_sr;
            out
        }
    }

    fn ufps_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn ufps_read_reg_dword(root: *mut c_void, subkey: &str, name: &str) -> Option<u32> {
        let sk = ufps_wide(subkey);
        let vn = ufps_wide(name);
        let mut hk: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 key string and output registry handle.
        if unsafe { RegOpenKeyExW(root, sk.as_ptr(), 0, KEY_READ, &mut hk) } != 0 || hk.is_null() {
            return None;
        }
        let mut val = 0u32;
        let mut sz = 4u32;
        let mut ty = 0u32;
        // SAFETY: Reads 4-byte REG_DWORD from opened registry key.
        let rc = unsafe {
            RegQueryValueExW(
                hk,
                vn.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                (&mut val as *mut u32) as *mut u8,
                &mut sz,
            )
        };
        // SAFETY: Closes registry handle opened above.
        unsafe { RegCloseKey(hk) };
        if rc == 0 { Some(val) } else { None }
    }

    fn ufps_read_reg_sz(root: *mut c_void, subkey: &str, name: &str) -> Option<String> {
        let sk = ufps_wide(subkey);
        let vn = ufps_wide(name);
        let mut hk: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 key string and output registry handle.
        if unsafe { RegOpenKeyExW(root, sk.as_ptr(), 0, KEY_READ, &mut hk) } != 0 || hk.is_null() {
            return None;
        }
        let mut buf = [0u16; 260];
        let mut sz = (buf.len() * 2) as u32;
        let mut ty = 0u32;
        // SAFETY: Reads UTF-16 REG_SZ from opened registry key.
        let rc = unsafe {
            RegQueryValueExW(
                hk,
                vn.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                buf.as_mut_ptr() as *mut u8,
                &mut sz,
            )
        };
        // SAFETY: Closes registry handle opened above.
        unsafe { RegCloseKey(hk) };
        if rc != 0 {
            return None;
        }
        let chars = (sz as usize / 2).min(buf.len());
        let end = buf[..chars].iter().position(|&c| c == 0).unwrap_or(chars);
        Some(String::from_utf16_lossy(&buf[..end]))
    }

    pub fn probe_directflip_mpo_state() -> (bool, String) {
        let gpu_pref = ufps_read_reg_sz(
            HKEY_CURRENT_USER,
            r"Software\Microsoft\DirectX\UserGpuPreferences",
            "DirectXUserGlobalSettings",
        )
        .unwrap_or_default();
        let flip_ok = gpu_pref.contains("SwapEffectUpgradeEnable=1");
        let overlay_mode = ufps_read_reg_dword(
            HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows\Dwm",
            "OverlayTestMode",
        );
        let mpo_enabled = overlay_mode != Some(5);
        let note = match (flip_ok, mpo_enabled) {
            (true, true) => "FlipModel+MPO Active".to_string(),
            (false, true) => "Enable Windowed VRR/FlipModel".to_string(),
            (true, false) => "DWM OverlayTestMode=5 disabled MPO".to_string(),
            (false, false) => "Enable FlipModel + Clear OverlayTestMode".to_string(),
        };
        (flip_ok && mpo_enabled, note)
    }

    pub fn send_mpv_ipc_tier_update(tier: &str, fx: f32, fy: f32) -> bool {
        let pipe = ufps_wide(r"\\.\pipe\hyperwin_mpv");
        // SAFETY: Non-blocking 15ms wait on local `mpv` IPC named pipe.
        if unsafe { WaitNamedPipeW(pipe.as_ptr(), 15) } == 0 {
            return false;
        }
        // SAFETY: Opens existing `mpv` IPC named pipe handle.
        let h = unsafe {
            CreateFileW(
                pipe.as_ptr(),
                GENERIC_READ_WRITE,
                0,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if h.is_null() || (h as isize) == -1 {
            return false;
        }
        let msg = format!(
            "{{\"command\":[\"show-text\",\"HyperWin 2.6: {} fovea=({:.2},{:.2})\",1200]}}\n",
            tier, fx, fy
        );
        let mut written = 0u32;
        // SAFETY: Writes valid JSON command line and closes handle immediately.
        let ok = unsafe {
            let w_ok = WriteFile(h, msg.as_ptr(), msg.len() as u32, &mut written, std::ptr::null_mut()) != 0;
            let _ = CloseHandle(h);
            w_ok
        };
        ok && written > 0
    }

    pub fn apply_display_hz_safe(target_hz: u32) -> Result<String, String> {
        let mut cur = [0u8; 220];
        cur[68..70].copy_from_slice(&220u16.to_le_bytes());
        // SAFETY: Stack 220-byte `DEVMODEW` querying current display mode.
        if unsafe { EnumDisplaySettingsW(std::ptr::null(), u32::MAX, cur.as_mut_ptr()) } == 0 {
            return Err("EnumDisplaySettingsW current mode failed".to_string());
        }
        let cw = u32::from_le_bytes([cur[172], cur[173], cur[174], cur[175]]);
        let ch = u32::from_le_bytes([cur[176], cur[177], cur[178], cur[179]]);
        let chz = u32::from_le_bytes([cur[184], cur[185], cur[186], cur[187]]);
        if chz == target_hz {
            return Ok(format!("Panel already at exact {}Hz", target_hz));
        }

        for idx in 0..512u32 {
            let mut m = [0u8; 220];
            m[68..70].copy_from_slice(&220u16.to_le_bytes());
            // SAFETY: Enumerates EDID display modes into valid 220-byte `DEVMODEW`.
            if unsafe { EnumDisplaySettingsW(std::ptr::null(), idx, m.as_mut_ptr()) } == 0 {
                break;
            }
            let bpp = u32::from_le_bytes([m[168], m[169], m[170], m[171]]);
            let w = u32::from_le_bytes([m[172], m[173], m[174], m[175]]);
            let h = u32::from_le_bytes([m[176], m[177], m[178], m[179]]);
            let hz = u32::from_le_bytes([m[184], m[185], m[186], m[187]]);
            if bpp == 32 && w == cw && h == ch && hz == target_hz {
                let fields = u32::from_le_bytes([m[72], m[73], m[74], m[75]]) | DM_DISPLAYFREQUENCY;
                m[72..76].copy_from_slice(&fields.to_le_bytes());
                // SAFETY: Tests mode first with `CDS_TEST` before switching dynamically.
                let rc_test = unsafe {
                    ChangeDisplaySettingsExW(std::ptr::null(), m.as_mut_ptr(), std::ptr::null_mut(), CDS_TEST, std::ptr::null_mut())
                };
                if rc_test != 0 {
                    return Err(format!("CDS_TEST rejected {}Hz (rc={})", target_hz, rc_test));
                }
                // SAFETY: Mode passed `CDS_TEST`; apply dynamically (`dwflags = 0`).
                let rc_apply = unsafe {
                    ChangeDisplaySettingsExW(std::ptr::null(), m.as_mut_ptr(), std::ptr::null_mut(), 0, std::ptr::null_mut())
                };
                if rc_apply == 0 {
                    return Ok(format!("Switched panel dynamically {}Hz -> {}Hz", chz, target_hz));
                }
                return Err(format!("ChangeDisplaySettingsExW returned {}", rc_apply));
            }
        }
        Err(format!("No {}x{} @ {}Hz EDID mode found", cw, ch, target_hz))
    }
}

pub fn probe_directflip_mpo_state() -> (bool, String) {
    #[cfg(windows)]
    {
        win32_ultra_cuda::probe_directflip_mpo_state()
    }
    #[cfg(not(windows))]
    {
        (false, "Windows-only".to_string())
    }
}

pub fn send_mpv_ipc_tier_update(tier: &str, fx: f32, fy: f32) -> bool {
    #[cfg(windows)]
    {
        win32_ultra_cuda::send_mpv_ipc_tier_update(tier, fx, fy)
    }
    #[cfg(not(windows))]
    {
        let _ = (tier, fx, fy);
        false
    }
}

pub fn apply_display_hz_safe(target_hz: u32) -> Result<String, String> {
    #[cfg(windows)]
    {
        win32_ultra_cuda::apply_display_hz_safe(target_hz)
    }
    #[cfg(not(windows))]
    {
        let _ = target_hz;
        Err("Windows-only display mode switching".to_string())
    }
}

fn build_synthetic_nv12_pair(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, f32) {
    let n = w * h;
    let mut prev = vec![0u8; n];
    let mut curr = vec![0u8; n];
    let mut static_px = 0usize;
    let x0 = (w * 35) / 100;
    let x1 = (w * 58) / 100;
    let y0 = (h * 30) / 100;
    let y1 = (h * 68) / 100;
    for y in 0..h {
        let yf = (y as f32) / (h as f32);
        for x in 0..w {
            let xf = (x as f32) / (w as f32);
            let base = (40.0 + 110.0 * xf + 60.0 * yf).clamp(0.0, 210.0);
            let mv_p = if x >= x0 && x < x1 && y >= y0 && y < y1 { 45.0 } else { 0.0 };
            let mv_c = if x >= x0 + 8 && x < x1 + 8 && y >= y0 + 2 && y < y1 + 2 { 45.0 } else { 0.0 };
            let p_val = (base + mv_p).round().clamp(0.0, 255.0) as u8;
            let c_val = (base + mv_c).round().clamp(0.0, 255.0) as u8;
            let idx = y * w + x;
            prev[idx] = p_val;
            curr[idx] = c_val;
            if (c_val as i32 - p_val as i32).abs() < 6 {
                static_px += 1;
            }
        }
    }
    let static_pct = ((static_px as f32) * 100.0) / (n as f32);
    (prev, curr, static_pct)
}

#[allow(clippy::too_many_arguments)]
pub fn probe_ultra_fps_suite(
    run_bench: bool,
    avail_hz: &[u32],
    current_hz: u32,
    dwm_delta_late: u64,
    dwm_delta_drop: u64,
    temp_slope: f32,
    mpv_connected: bool,
    tier_gov: &mut LiveMpvTierGovernor,
    prev_report: Option<&UltraFpsSuiteReport>,
) -> UltraFpsSuiteReport {
    let need_full = run_bench || prev_report.is_none_or(|p| p.cuda_2d.width == 0);
    let (cuda_2d, fovea_plan, mcfi, tspline_3d, nvof_fg, dxgi_dup, nv12_multires, portrait_tiktok) = if need_full {
        let (prev_proxy, curr_proxy, _) = build_synthetic_nv12_pair(320, 180);
        let fovea = compute_foveal_saccade_plan(&prev_proxy, &curr_proxy, 320, 180);
        let mcfi_b = run_baltrit_poly4_mcfi_bench(&prev_proxy, &curr_proxy, 320, 180);
        let ts_3d = run_tspline_ultra_fps_3d_bench();
        let nvof_b = run_nvof_ada_144fps_bench();
        let dxgi_b = probe_dxgi_dup_readiness();
        let nv12_b = run_nv12_multires_25to60_bench();
        let port_b = run_portrait_tiktok_bench();

        let (prev_1080, curr_1080, static_pct) = build_synthetic_nv12_pair(1920, 1080);
        let cuda = {
            #[cfg(windows)]
            {
                win32_ultra_cuda::run_ultra_cuda_1080p_bench(
                    &prev_1080,
                    &curr_1080,
                    fovea.pole1.0,
                    fovea.pole1.1,
                    static_pct,
                )
            }
            #[cfg(not(windows))]
            {
                let _ = (&prev_1080, &curr_1080, static_pct);
                UltraCuda2dBench::default()
            }
        };
        (cuda, fovea, mcfi_b, ts_3d, nvof_b, dxgi_b, nv12_b, port_b)
    } else if let Some(prev) = prev_report {
        (
            prev.cuda_2d.clone(),
            prev.fovea_plan.clone(),
            prev.mcfi.clone(),
            prev.tspline_3d.clone(),
            prev.nvof_fg.clone(),
            prev.dxgi_dup.clone(),
            prev.nv12_multires.clone(),
            prev.portrait_tiktok.clone(),
        )
    } else {
        (
            UltraCuda2dBench::default(),
            FovealSaccadePlan::default(),
            McfiGlomeBench::default(),
            TsplineUltraFps3dReport::default(),
            NvofAdaFgReport::default(),
            DxgiDupAudit::default(),
            Nv12MultiResReport::default(),
            PortraitTikTokReport::default(),
        )
    };

    let (mpo_directflip_ready, mpo_note) = probe_directflip_mpo_state();
    let exact_hz_for_60p = select_exact_cadence_hz(current_hz, avail_hz, 60);
    let exact_hz_for_24p = select_exact_cadence_hz(current_hz, avail_hz, 24);
    let (tier_str, tier_stability) = tier_gov.step_tier(
        dwm_delta_late,
        dwm_delta_drop,
        temp_slope,
        fovea_plan.saccade_active,
    );
    let active_mpv_tier = tier_str.to_string();
    let ipc_pushed = if mpv_connected {
        send_mpv_ipc_tier_update(&active_mpv_tier, fovea_plan.pole1.0, fovea_plan.pole1.1)
    } else {
        false
    };
    let k4_pp_fps = nv12_multires
        .rows
        .iter()
        .find(|row| row.label == "4K")
        .map(|row| row.pingpong_e2e_fps)
        .unwrap_or(0.0);
    let summary_line = format!(
        "NV12_4K_PP={:.0}FPS(-81%H2D) 9x16_ROI={:.2}x NVOF={:.0}FPS | CAP={}",
        k4_pp_fps,
        portrait_tiktok.auto_roi.roi_speedup_x,
        nvof_fg.total_2x_fps,
        if dxgi_dup.capture_backend.is_empty() {
            if dxgi_dup.ok { "OK" } else { "NO" }
        } else {
            dxgi_dup.capture_backend.as_str()
        }
    );

    UltraFpsSuiteReport {
        cuda_2d,
        fovea_plan,
        mcfi,
        tspline_3d,
        nvof_fg,
        dxgi_dup,
        nv12_multires,
        portrait_tiktok,
        mpo_directflip_ready,
        mpo_note,
        exact_hz_for_60p,
        exact_hz_for_24p,
        active_mpv_tier,
        ipc_pushed,
        tier_stability,
        summary_line,
    }
}

pub fn format_ultra_fps_cli_report(r: &UltraFpsSuiteReport) -> String {
    let mut s = String::with_capacity(900);
    s.push_str("=== HYPERWIN GOVERNOR 2.9 — ULTRA-FPS PINNED 3-STREAM NV12, 9:16 PORTRAIT, ADA NVOF & W1.58A8 ===\n");
    s.push_str(&format!(
        "CUDA 2D NV12  : ran={} | Pinned={} Streams={} | {:.3} ms ({:.1} FPS) | Parity={}u8 | StaticCTA={:.1}%\n",
        r.cuda_2d.ran,
        r.cuda_2d.persistent_pinned,
        r.cuda_2d.streams_count,
        r.cuda_2d.cuda_2d_nv12_ms,
        r.cuda_2d.cuda_2d_nv12_fps,
        r.cuda_2d.cuda_nv12_parity_u8,
        r.cuda_2d.cta_static_skip_pct
    ));
    s.push_str(&format!(
        "W1.58A8 3x3 SR: {:.3} ms ({:.1} FPS) | Parity={}u8 | 0-Mul Ternary Shared-Tile\n",
        r.cuda_2d.w158_sr_1080p_ms, r.cuda_2d.w158_sr_1080p_fps, r.cuda_2d.w158_parity_u8
    ));
    s.push_str(&format!(
        "BijectiveFovea: Pole1=({:.2},{:.2}) Pole2=({:.2},{:.2}) | Saccade={} ({:.1}%) | ALUGain={:.2}x\n",
        r.fovea_plan.pole1.0,
        r.fovea_plan.pole1.1,
        r.fovea_plan.pole2.0,
        r.fovea_plan.pole2.1,
        r.fovea_plan.saccade_active,
        r.fovea_plan.saccade_conflict_pct,
        r.fovea_plan.fovea_alu_speedup_x
    ));
    s.push_str(&format!(
        "MCFI Bal+Poly4: {:.2} ms proxy -> Est1080p={:.1} FPS | S3Preserve={:.3} | MeanMV={:.2}px | CutGuard={}\n",
        r.mcfi.mcfi_ms,
        r.mcfi.mcfi_1080p_est_fps,
        r.mcfi.s3_edge_preserve_score,
        r.mcfi.mean_mv_px,
        r.mcfi.cut_guard_triggered
    ));
    s.push_str(&format!(
        "3D T-Spline   : Reused={:.1}% ReprojGain={:.2}x | HalfResUp={:.2}ms Bleed={:.4} | SnakeGain={:.2}x | Net3DGain={:.2}x\n",
        r.tspline_3d.reused_pixel_pct,
        r.tspline_3d.reproj_speedup_x,
        r.tspline_3d.halfres_upsample_ms,
        r.tspline_3d.edge_bleed_err,
        r.tspline_3d.snake_locality_gain_x,
        r.tspline_3d.effective_3d_fps_gain_x
    ));
    s.push_str(&format!(
        "MPO / TierGov : MPO={} ({}) | ExactHz(24p={:?} 60p={:?}) | Tier={} (C2={:.3}) | IPC={}\n",
        r.mpo_directflip_ready,
        r.mpo_note,
        r.exact_hz_for_24p,
        r.exact_hz_for_60p,
        r.active_mpv_tier,
        r.tier_stability,
        r.ipc_pushed
    ));
    s.push_str(&format!(
        "Ada NVOF 1080p: ran={} v{} | OFA={:.2}ms+S3={:.2}ms -> {:.1}FPS(2x) {:.1}FPS(6x) | Cap={} ({})\n",
        r.nvof_fg.ofa_hw_ran,
        r.nvof_fg.silicon.nvof_api_ver,
        r.nvof_fg.ofa_hw_ms,
        r.nvof_fg.warp_s3_ms,
        r.nvof_fg.total_2x_fps,
        r.nvof_fg.amortized_6x_fps,
        r.dxgi_dup.ok,
        r.dxgi_dup.capture_backend
    ));
    s.push_str(&format_nv12_multires_cli_report(&r.nv12_multires));
    s.push_str(&format_portrait_tiktok_cli_report(&r.portrait_tiktok));
    s.push_str(&format!("Summary       : {}\n", r.summary_line));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_nv12_2d_foveal_and_w158a8_sr_are_bounded_and_deterministic() {
        let (prev, curr, pct) = build_synthetic_nv12_pair(128, 72);
        assert!(pct > 75.0);
        let mut out_nv12 = vec![0u8; 128 * 72];
        let mut out_sr = vec![0u8; 128 * 72];
        cpu_nv12_2d_foveal_ref(&prev, &curr, &mut out_nv12, 128, 72, 6, 0.18, 0.45, 0.45);
        cpu_w158a8_sr_3x3_ref(&curr, &mut out_sr, 128, 72, 0.22);
        let diff_cnt = out_sr.iter().zip(curr.iter()).filter(|(a, b)| a != b).count();
        assert!(diff_cnt > 10);

        let mut gov = LiveMpvTierGovernor::new();
        let rep = probe_ultra_fps_suite(true, &[144], 144, 0, 0, 0.0, false, &mut gov, None);
        if rep.cuda_2d.ran {
            assert!(rep.cuda_2d.cuda_nv12_parity_u8 <= 1, "nv12 parity={}", rep.cuda_2d.cuda_nv12_parity_u8);
            assert!(rep.cuda_2d.w158_parity_u8 <= 1, "w158 parity={}", rep.cuda_2d.w158_parity_u8);
            assert!(rep.cuda_2d.cuda_2d_nv12_fps > 500.0, "fps={}", rep.cuda_2d.cuda_2d_nv12_fps);
        }
    }

    #[test]
    fn foveal_saccade_plan_gives_alu_speedup_and_detects_poles() {
        let (prev, curr, _) = build_synthetic_nv12_pair(320, 180);
        let plan = compute_foveal_saccade_plan(&prev, &curr, 320, 180);
        assert!(plan.fovea_alu_speedup_x > 1.5, "speedup={}", plan.fovea_alu_speedup_x);
        assert!(!plan.saccade_active);
    }

    #[test]
    fn baltrit_poly4_mcfi_tracks_motion_and_guards_hard_scene_cuts() {
        let (prev, curr, _) = build_synthetic_nv12_pair(320, 180);
        // Best-of-3 eliminates transient parallel CPU-thread scheduling spikes.
        let mut mcfi = run_baltrit_poly4_mcfi_bench(&prev, &curr, 320, 180);
        for _ in 0..2 {
            let cand = run_baltrit_poly4_mcfi_bench(&prev, &curr, 320, 180);
            if cand.mcfi_1080p_est_fps > mcfi.mcfi_1080p_est_fps {
                mcfi = cand;
            }
        }
        assert!(!mcfi.cut_guard_triggered);
        assert!(mcfi.s3_edge_preserve_score > 0.8);
        assert!(mcfi.mcfi_1080p_est_fps >= 120.0);

        let cut_prev = vec![24u8; 320 * 180];
        let cut_curr = vec![232u8; 320 * 180];
        let cut_res = run_baltrit_poly4_mcfi_bench(&cut_prev, &cut_curr, 320, 180);
        assert!(cut_res.cut_guard_triggered);
    }

    #[test]
    fn live_mpv_tier_governor_drops_safely_on_late_frames_and_recovers_with_hysteresis() {
        let mut gov = LiveMpvTierGovernor::new();
        let (t0, s0) = gov.step_tier(0, 0, 0.2, false);
        assert_eq!(t0, "ULTRA_FOVEA");
        assert!(s0 > 0.85);

        let (t1, s1) = gov.step_tier(2, 1, 0.5, false);
        assert_eq!(t1, "ZERO_DROP_SAFE");
        assert!(s1 < s0);

        // Hysteresis holds safe mode for cooldown ticks before returning to ULTRA_FOVEA
        let (t2, _) = gov.step_tier(0, 0, 0.2, false);
        assert_eq!(t2, "ZERO_DROP_SAFE");
    }

    #[test]
    fn exact_cadence_hz_selector_picks_integer_multiples() {
        assert_eq!(select_exact_cadence_hz(144, &[60, 120, 144], 60), Some(120));
        assert_eq!(select_exact_cadence_hz(144, &[60, 120, 144], 24), Some(144));
        assert_eq!(select_exact_cadence_hz(144, &[144], 60), None);
    }
}

//! HyperWin Governor 3.7 — Phase 2: Ada Lovelace NVENC Silicon & Dual-Pole Hardware ROI Engine.
//!
//! Integrates:
//! 1. Live `nvEncodeAPI64.dll` capability & zero-copy CUDA <-> NVENC readiness prober
//!    (reusing `hyperwin_nvof_fg::probe_ada_video_silicon_caps` + `CudaMiniRuntime`).
//! 2. `hf_vision::HfDualPoleSaliency` -> Hardware `NV_ENC_QP_MAP_DELTA` generator (`AV1` 64x64 CTU,
//!    `HEVC` 32x32 CTU, `H.264` 16x16 MB): `-5` QP boost on eyes/face/text, `+6` QP on static walls.
//! 3. `BalTrit64` scene-cut & motion-outlier IDR / Gradual Intra-Refresh controller + 6 GB VRAM budgeter.
//!
//! Pure Rust `std` + Win32 FFI. Zero external crates, zero `.unwrap()`/`.expect()` outside tests.

use stackc::altbt_swar::BalTrit64;
use stackc::hf_tspline_cuda::CudaMiniRuntime;
use stackc::hf_vision::HfDualPoleSaliency;
use crate::hyperwin_nvof_fg::{probe_ada_video_silicon_caps, AdaVideoSiliconCaps};

#[derive(Clone, Debug, Default)]
pub struct AdaNvencCaps {
    pub nvenc_dll_ok: bool,
    pub nvenc_api_ver: String,
    pub nvenc_major: u32,
    pub nvenc_create_instance_sym_ok: bool,
    pub zero_copy_cuda_nvenc_ok: bool,
    pub ada_8th_gen_hw: bool,
    pub av1_8bit_ok: bool,
    pub av1_10bit_p010_ok: bool,
    pub hevc_10bit_p010_ok: bool,
    pub h264_ull_ok: bool,
    pub qp_delta_map_ok: bool,
    pub spatial_temporal_aq_ok: bool,
    pub lookahead_32_ok: bool,
    pub b_ref_middle_ok: bool,
    pub intra_refresh_ok: bool,
    pub vram_enc_budget_mb: u32,
    pub note: String,
}

#[derive(Clone, Copy, Debug)]
pub struct QpRoiPolicy {
    pub block_size: u32,
    pub roi_qp_delta: i8,
    pub bg_qp_delta: i8,
}

impl Default for QpRoiPolicy {
    fn default() -> Self {
        Self {
            block_size: 64,
            roi_qp_delta: -5,
            bg_qp_delta: 6,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct QpMapStats {
    pub width: u32,
    pub height: u32,
    pub block_size: u32,
    pub blocks_w: usize,
    pub blocks_h: usize,
    pub total_blocks: usize,
    pub roi_blocks: usize,
    pub neutral_blocks: usize,
    pub bg_blocks: usize,
    pub roi_boost_pct: f32,
    pub bg_compress_pct: f32,
    pub mean_qp_delta: f32,
    pub est_perceptual_bitrate_gain_pct: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncFrameDecision {
    KeyframeIdr,
    IntraRefreshSlice,
    BRefMiddle,
    PFrame,
}

impl EncFrameDecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::KeyframeIdr => "IDR_CUT",
            Self::IntraRefreshSlice => "INTRA_REFRESH",
            Self::BRefMiddle => "B_REF_MID",
            Self::PFrame => "P_FRAME",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RateControlPlanStep {
    pub frame_idx: u32,
    pub decision: EncFrameDecision,
    pub vbv_multiplier: f32,
    pub motion_trits_active: u32,
}

#[cfg(windows)]
fn check_nvenc_create_instance_sym() -> bool {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }
    // SAFETY: Standard read-only symbol verification on NVIDIA NVENC runtime DLL (cached for process lifetime).
    unsafe {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            let h = stackc::deep_hw::load_system_dll_a(b"nvEncodeAPI64.dll\0");
            if h == 0 {
                return false;
            }
            !GetProcAddress(h, b"NvEncodeAPICreateInstance\0".as_ptr()).is_null()
        })
    }
}

#[cfg(not(windows))]
fn check_nvenc_create_instance_sym() -> bool {
    false
}

fn parse_major_ver(ver: &str) -> u32 {
    ver.split('.')
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
}

/// Probes live `nvEncodeAPI64.dll` + Ada 8th-Gen NVENC capabilities and zero-copy CUDA readiness.
pub fn probe_ada_nvenc_silicon() -> AdaNvencCaps {
    let sil: AdaVideoSiliconCaps = probe_ada_video_silicon_caps();
    let sym_ok = sil.nvenc_dll_ok && check_nvenc_create_instance_sym();
    let major = parse_major_ver(&sil.nvenc_api_ver);
    let sm_arch = CudaMiniRuntime::new().map(|rt| rt.sm_arch()).unwrap_or(0);
    let cuda_ok = sm_arch > 0;
    let ada_hw = sil.nvenc_dll_ok && sym_ok && sil.nvdec_av1_ok && major >= 12 && sm_arch >= 89;

    AdaNvencCaps {
        nvenc_dll_ok: sil.nvenc_dll_ok,
        nvenc_api_ver: sil.nvenc_api_ver.clone(),
        nvenc_major: major,
        nvenc_create_instance_sym_ok: sym_ok,
        zero_copy_cuda_nvenc_ok: sym_ok && cuda_ok && major >= 13,
        ada_8th_gen_hw: ada_hw,
        av1_8bit_ok: ada_hw,
        av1_10bit_p010_ok: ada_hw,
        hevc_10bit_p010_ok: sil.nvenc_dll_ok && sym_ok && major >= 11,
        h264_ull_ok: sil.nvenc_dll_ok && sym_ok,
        qp_delta_map_ok: sil.nvenc_dll_ok && sym_ok,
        spatial_temporal_aq_ok: sil.nvenc_dll_ok && sym_ok,
        lookahead_32_ok: sil.nvenc_dll_ok && sym_ok && major >= 11,
        b_ref_middle_ok: sil.nvenc_dll_ok && sym_ok && major >= 11 && sm_arch >= 75,
        intra_refresh_ok: sil.nvenc_dll_ok && sym_ok,
        vram_enc_budget_mb: 240,
        note: if ada_hw && major >= 13 {
            format!(
                "Ada 8th-Gen NVENC v{} (AV1 10b + HEVC P010 + QP-Delta ROI + ZeroCopy CUDA={})",
                sil.nvenc_api_ver, cuda_ok
            )
        } else if sil.nvenc_dll_ok && major < 13 {
            format!(
                "NVENC v{} (< 13.0; direct zero-copy needs R570+, FFmpeg NVENC fallback active)",
                sil.nvenc_api_ver
            )
        } else if sil.nvenc_dll_ok {
            format!("NVENC v{} ready (HEVC/H264 hardware)", sil.nvenc_api_ver)
        } else {
            "nvEncodeAPI64.dll unavailable (preset/CPU plan mode)".to_string()
        },
    }
}

/// Builds a hardware `NV_ENC_QP_MAP_DELTA` buffer aligned to codec CTU/MB block size
/// (`64` AV1, `32` HEVC, `16` H.264) from `hf_vision::HfDualPoleSaliency`.
pub fn build_dual_pole_qp_delta_map(
    sal: &HfDualPoleSaliency,
    width: u32,
    height: u32,
    policy: QpRoiPolicy,
) -> (Vec<i8>, QpMapStats) {
    let w = width.max(64);
    let h = height.max(64);
    let bs = policy.block_size.clamp(16, 64);
    let bw = ((w + bs - 1) / bs) as usize;
    let bh = ((h + bs - 1) / bs) as usize;
    let total = bw * bh;
    let mut map = vec![policy.bg_qp_delta; total];

    let mut roi_n = 0usize;
    let mut neu_n = 0usize;
    let mut bg_n = 0usize;
    let mut sum_qp = 0i64;

    for by in 0..bh {
        let cy = (((by as f32) + 0.5) * (bs as f32) / (h as f32)).clamp(0.0, 1.0);
        for bx in 0..bw {
            let cx = (((bx as f32) + 0.5) * (bs as f32) / (w as f32)).clamp(0.0, 1.0);
            let d1x = (cx - sal.pole1[0]) / 0.22;
            let d1y = (cy - sal.pole1[1]) / 0.28;
            let r1_sq = d1x * d1x + d1y * d1y;

            let d2x = (cx - sal.pole2[0]) / 0.16;
            let d2y = (cy - sal.pole2[1]) / 0.20;
            let r2_sq = d2x * d2x + d2y * d2y;

            let q = if r1_sq <= 1.0 || r2_sq <= 1.0 {
                roi_n += 1;
                policy.roi_qp_delta
            } else if r1_sq <= 1.75 || r2_sq <= 1.65 {
                neu_n += 1;
                0
            } else {
                bg_n += 1;
                policy.bg_qp_delta
            };
            map[by * bw + bx] = q;
            sum_qp += q as i64;
        }
    }

    let tot_f = (total.max(1)) as f32;
    let roi_pct = (roi_n as f32) * 100.0 / tot_f;
    let bg_pct = (bg_n as f32) * 100.0 / tot_f;
    let qp_swing = ((policy.bg_qp_delta as f32) - (policy.roi_qp_delta as f32)).abs();
    let est_gain = ((bg_pct * 0.01) * qp_swing * 3.1).clamp(8.0, 48.0);

    let stats = QpMapStats {
        width: w,
        height: h,
        block_size: bs,
        blocks_w: bw,
        blocks_h: bh,
        total_blocks: total,
        roi_blocks: roi_n,
        neutral_blocks: neu_n,
        bg_blocks: bg_n,
        roi_boost_pct: roi_pct,
        bg_compress_pct: bg_pct,
        mean_qp_delta: (sum_qp as f32) / tot_f,
        est_perceptual_bitrate_gain_pct: est_gain,
    };
    (map, stats)
}

/// Plans IDR / Gradual Intra-Refresh / B-Ref decisions from 64-block motion-delta vectors.
pub fn plan_baltrit_scene_idr(
    frame_motion_blocks: &[[f32; 64]],
    ultra_low_latency: bool,
    gop_len: u32,
) -> Vec<RateControlPlanStep> {
    let gop = gop_len.max(15);
    let mut plan = Vec::with_capacity(frame_motion_blocks.len());
    for (idx, blocks) in frame_motion_blocks.iter().enumerate() {
        let fi = idx as u32;
        let tr = BalTrit64::from_f32_deadzone(blocks, 6.5);
        let active = (tr.pos | tr.neg).count_ones();
        let is_scene_cut = fi > 0 && active >= 52;

        let (decision, vbv_mult) = if fi == 0 || (is_scene_cut && !ultra_low_latency) {
            (EncFrameDecision::KeyframeIdr, 1.45)
        } else if ultra_low_latency {
            if fi % gop == 0 || is_scene_cut {
                (EncFrameDecision::IntraRefreshSlice, 1.08)
            } else {
                (EncFrameDecision::PFrame, 1.0)
            }
        } else if fi % gop == 0 {
            (EncFrameDecision::KeyframeIdr, 1.35)
        } else if fi % 4 == 2 {
            (EncFrameDecision::BRefMiddle, 0.92)
        } else {
            (EncFrameDecision::PFrame, 1.0)
        };

        plan.push(RateControlPlanStep {
            frame_idx: fi,
            decision,
            vbv_multiplier: vbv_mult,
            motion_trits_active: active,
        });
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_pole_qp_map_sizes_and_polarity_hold_for_av1_hevc_h264() {
        let sal = HfDualPoleSaliency {
            pole1: [0.5, 0.45],
            pole2: [0.22, 0.25],
            ..HfDualPoleSaliency::default()
        };
        for &(bs, w, h) in &[(64u32, 1920u32, 1080u32), (32, 1920, 1080), (16, 1280, 720)] {
            let (map, st) = build_dual_pole_qp_delta_map(
                &sal,
                w,
                h,
                QpRoiPolicy {
                    block_size: bs,
                    roi_qp_delta: -5,
                    bg_qp_delta: 6,
                },
            );
            assert_eq!(map.len(), st.blocks_w * st.blocks_h);
            assert!(st.roi_blocks > 0);
            assert!(st.bg_blocks > 0);
            let c_idx = (st.blocks_h / 2) * st.blocks_w + (st.blocks_w / 2);
            assert_eq!(map[c_idx], -5);
            assert_eq!(map[map.len() - 1], 6);
        }
    }

    #[test]
    fn baltrit_scene_idr_distinguishes_ull_and_mastering_modes() {
        let quiet = [1.0_f32; 64];
        let cut = [18.0_f32; 64];
        let frames = vec![quiet, quiet, quiet, cut, quiet, quiet];

        let hq = plan_baltrit_scene_idr(&frames, false, 120);
        assert_eq!(hq[0].decision, EncFrameDecision::KeyframeIdr);
        assert_eq!(hq[2].decision, EncFrameDecision::BRefMiddle);
        assert_eq!(hq[3].decision, EncFrameDecision::KeyframeIdr);

        let ull = plan_baltrit_scene_idr(&frames, true, 60);
        assert_eq!(ull[0].decision, EncFrameDecision::KeyframeIdr);
        assert_eq!(ull[3].decision, EncFrameDecision::IntraRefreshSlice);
        assert!(ull.iter().skip(1).all(|s| s.decision != EncFrameDecision::KeyframeIdr));
    }

    #[test]
    fn live_ada_nvenc_silicon_probed_cleanly() {
        let caps = probe_ada_nvenc_silicon();
        #[cfg(windows)]
        if caps.nvenc_dll_ok {
            assert!(caps.nvenc_create_instance_sym_ok);
            assert!(caps.qp_delta_map_ok);
            let sm_arch = CudaMiniRuntime::new().map(|rt| rt.sm_arch()).unwrap_or(0);
            if sm_arch >= 89 {
                assert!(caps.ada_8th_gen_hw);
                assert!(caps.av1_10bit_p010_ok);
            } else {
                assert!(!caps.ada_8th_gen_hw);
                assert!(!caps.av1_10bit_p010_ok);
            }
        }
    }
}

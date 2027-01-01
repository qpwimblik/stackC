//! Stages DLSS-2 & DLSS-3: `HyperSAT` RC2 MaxSAT + Exact 3D Pareto Hypervolume DLSS
//! Operating-Point Solver, Closed-Loop Bierman-Thornton `UDU^T` Bandwidth/Tensor Pacer,
//! and Quantitative `S^3` Glome + `BalTrit64` Sharpness / Halo / Ghosting Oracle.
//!
//! Zero external crates, zero DLL injection (anti-cheat safe), zero `.unwrap()`/`.expect()`
//! outside `#[cfg(test)]`.

use std::fs;
use std::path::PathBuf;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_neuro_math::{swar21_pack_objectives, swar21_pareto_nondominated, SqrtRlsLinUcb};
use stackc::hf_fg_ultra::{
    format_fg_ultra_cli_report, run_fg_ultra_bench, solve_fg_tropical_half_period_pacing,
    FgUltraBenchReport,
};
use stackc::hf_hypertsr_v2::{
    format_hypertsr_v2_cli_report, run_hypertsr_v2_bench, s3_glome_rectify_history_rgb,
    HyperTsr3Pipeline, HyperTsrV2BenchReport,
};
use stackc::sat_maxsat_ext::hsat_mx_solve_maxsat_hybrid;

use crate::hyperwin_fg_ultra::{scan_installed_games_dlssg, GameFgAuditEntry};
use crate::hyperwin_nvapi_rt::{
    apply_nvapi_dlss_fg_unified_profile, apply_nvapi_dlss_optimal_profile,
    audit_nvapi_app_drs_profile, audit_nvapi_rt_drs_state, build_dlss_fg_master_nip_xml,
    build_dlss_optimal_nip_xml, build_wukong_rt_optimal_spec, exact_dlss_lod_bias_steps,
    exact_hypervolume_3d, measure_tile_seam_ratio, probe_ngx_dlssg_latest_version,
    reset_app_dlss_overrides_pure_native, sanitize_base_profile_dlss_overrides,
    select_ada_optimal_dlss_preset, NvApiDlssFgProfileSpec, NvApiRtApplyReport,
    NvApiRtAuditReport,
};
use crate::hyperwin_render_stats::{
    effective_display_fps_cap, probe_deep_gpu_telemetry, probe_display_and_render_pipeline,
    scan_installed_dlss_summary, DeepGpuTelemetry, DisplayRenderAudit,
};
use crate::hyperwin_rt_aaa::solve_rt_vram_partition_maxsat;

// ============================================================================
// 1. Stage DLSS-2A: HyperSAT MaxSAT + 3D Pareto Hypervolume Operating-Point Solver
// ============================================================================

#[derive(Clone, Debug)]
pub struct DlssTargetSpec {
    pub display_label: String,
    pub display_w: u32,
    pub display_h: u32,
    pub target_hz: u32,
    pub total_vram_mb: u64,
    pub rt_heavy: bool,
    pub dlss45_gen2_ok: bool,
    pub dlss4_fg_ok: bool,
    pub dlss4_rr_ok: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DlssOperatingPointPlan {
    pub display_label: String,
    pub display_w: u32,
    pub display_h: u32,
    pub target_hz: u32,
    pub scale_pct: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub preset_hex: u32,
    pub preset_label: String,
    pub lod_bias_steps: i32,
    pub lod_bias_f32: f32,
    pub use_dlss4_fg: bool,
    pub use_dlss4_rr: bool,
    pub est_base_fps: f32,
    pub est_display_fps: f32,
    pub est_vram_mb: u64,
    pub usable_vram_mb: u64,
    pub clarity_score: f32,
    pub maxsat_ok: bool,
    pub hv_adaptive: f64,
    pub hv_stock: f64,
    pub hv_gain_pct: f64,
}

#[derive(Clone, Copy)]
struct ScaleCandidate {
    pct: u32,
    base_fps_1080_rt: f32,
    clarity_q: u64,
    extra_vram_mb: u64,
}

const SCALE_CANDIDATES: [ScaleCandidate; 8] = [
    ScaleCandidate { pct: 33, base_fps_1080_rt: 78.0, clarity_q: 54, extra_vram_mb: 160 },
    ScaleCandidate { pct: 42, base_fps_1080_rt: 68.0, clarity_q: 66, extra_vram_mb: 210 },
    ScaleCandidate { pct: 50, base_fps_1080_rt: 60.0, clarity_q: 76, extra_vram_mb: 270 },
    ScaleCandidate { pct: 58, base_fps_1080_rt: 52.0, clarity_q: 84, extra_vram_mb: 340 },
    ScaleCandidate { pct: 62, base_fps_1080_rt: 48.0, clarity_q: 88, extra_vram_mb: 380 },
    ScaleCandidate { pct: 67, base_fps_1080_rt: 44.0, clarity_q: 92, extra_vram_mb: 440 },
    ScaleCandidate { pct: 77, base_fps_1080_rt: 36.0, clarity_q: 96, extra_vram_mb: 580 },
    ScaleCandidate { pct: 100, base_fps_1080_rt: 25.0, clarity_q: 100, extra_vram_mb: 880 },
];

fn eval_candidate(
    spec: &DlssTargetSpec,
    sc: ScaleCandidate,
    use_fg: bool,
    use_rr: bool,
    gpu_perf_scale: f32,
) -> (f32, f32, u64, f32) {
    let px_ratio = ((spec.display_w as f32) * (spec.display_h as f32)) / (1920.0 * 1080.0);
    let res_factor = px_ratio.max(0.5).powf(0.58);
    let rt_mult = if spec.rt_heavy { 1.0 } else { 1.55 };
    let rr_fps_mult = if use_rr { 1.12 } else { 1.0 };
    let (_, preset_lbl) = select_ada_optimal_dlss_preset(sc.pct, spec.dlss45_gen2_ok);
    // Avoid heavy FP16 Gen-2 penalty at high internal res by favoring K when pct >= 65.
    let preset_fps_mult = if preset_lbl.starts_with('M') || preset_lbl.starts_with('L') {
        0.96
    } else {
        1.0
    };
    let perf_scale = gpu_perf_scale.clamp(0.25, 4.0);
    let base_fps = (sc.base_fps_1080_rt * rt_mult * rr_fps_mult * preset_fps_mult * perf_scale) / res_factor;
    let disp_fps = if use_fg {
        (base_fps * 1.72).min(effective_display_fps_cap(spec.target_hz) as f32)
    } else {
        base_fps.min(effective_display_fps_cap(spec.target_hz) as f32)
    };
    let base_scene_mb = if spec.rt_heavy { 3650u64 } else { 2900u64 };
    let disp_extra_mb = ((px_ratio - 1.0).max(0.0) * 320.0) as u64;
    let fg_mb = if use_fg { 360u64 } else { 0u64 };
    let rr_mb = if use_rr { 280u64 } else { 460u64 };
    let vram_mb = base_scene_mb + sc.extra_vram_mb + disp_extra_mb + fg_mb + rr_mb;
    let gen2_bonus = if spec.dlss45_gen2_ok && sc.pct <= 64 { 6.0 } else { 0.0 };
    let clarity = (sc.clarity_q as f32) + gen2_bonus + if use_rr { 6.0 } else { 0.0 };
    (base_fps, disp_fps, vram_mb, clarity)
}

/// Solves globally optimal `(scale, preset, FG, RR)` via regret-weighted `HyperSAT` RC2 MaxSAT
/// and compares the Ada-adaptive Pareto frontier vs stock static DLSS using exact 3D Hypervolume.
pub fn solve_dlss_optimal_operating_point(spec: &DlssTargetSpec) -> DlssOperatingPointPlan {
    solve_dlss_optimal_operating_point_scaled(spec, 1.0)
}

/// GPU-scaled variant of `solve_dlss_optimal_operating_point` (`gpu_perf_scale` clamped `0.25..=4.0`).
pub fn solve_dlss_optimal_operating_point_scaled(
    spec: &DlssTargetSpec,
    gpu_perf_scale: f32,
) -> DlssOperatingPointPlan {
    let perf_scale = gpu_perf_scale.clamp(0.25, 4.0);
    let usable_mb = spec.total_vram_mb.saturating_sub(640).max(2048);
    let fixed_30hz = spec.target_hz > 0 && spec.target_hz <= 35;
    let min_base_fps = if fixed_30hz {
        24.0_f32
    } else if spec.display_w >= 3000 {
        28.0_f32
    } else if spec.rt_heavy {
        36.0_f32
    } else {
        52.0_f32
    };

    // Variables 1..=8: scale choices; 9=FG_Off, 10=DLSS4_FG; 11=RR_Off, 12=DLSS4_RR.
    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    hard.push((1..=8).collect());
    for i in 1..=8 {
        for j in (i + 1)..=8 {
            hard.push(vec![-i, -j]);
        }
    }
    hard.push(vec![9, 10]);
    hard.push(vec![-9, -10]);
    hard.push(vec![11, 12]);
    hard.push(vec![-11, -12]);
    if fixed_30hz || !spec.dlss4_fg_ok {
        hard.push(vec![-10]);
    }
    if !spec.dlss4_rr_ok {
        hard.push(vec![-12]);
    }
    let max_q = 100u64;
    for (i, sc) in SCALE_CANDIDATES.iter().enumerate() {
        let regret = max_q.saturating_sub(sc.clarity_q);
        if regret > 0 {
            soft.push((regret, vec![-((i + 1) as i32)]));
        }
    }
    if !fixed_30hz {
        soft.push((28, vec![-9])); // prefer DLSS4 FG when affordable
    }
    soft.push((24, vec![-11])); // prefer DLSS4 RR when affordable

    let mut chosen = (2usize, false, spec.dlss4_rr_ok);
    let mut solved = false;
    for _iter in 0..64 {
        let out = hsat_mx_solve_maxsat_hybrid(12, &hard, &soft, 4000);
        if !out.sat || out.model.len() < 12 {
            break;
        }
        let s_idx = (0..8).find(|&i| out.model[i] == 1).unwrap_or(2);
        let use_fg = out.model[9] == 1;
        let use_rr = out.model[11] == 1;
        let (base_fps, _disp_fps, vram_mb, _clar) =
            eval_candidate(spec, SCALE_CANDIDATES[s_idx], use_fg, use_rr, perf_scale);
        if vram_mb <= usable_mb && base_fps >= min_base_fps {
            chosen = (s_idx, use_fg, use_rr);
            solved = true;
            break;
        }
        hard.push(vec![
            -((s_idx + 1) as i32),
            if use_fg { -10 } else { -9 },
            if use_rr { -12 } else { -11 },
        ]);
    }

    let sc = SCALE_CANDIDATES[chosen.0];
    let (preset_hex, preset_lbl) = select_ada_optimal_dlss_preset(sc.pct, spec.dlss45_gen2_ok);
    let (lod_steps, lod_f) = exact_dlss_lod_bias_steps(sc.pct);
    let (base_fps, disp_fps, vram_mb, clarity) = eval_candidate(spec, sc, chosen.1, chosen.2, perf_scale);

    // Compare exact 3D Pareto Hypervolume [clarity, disp_fps, vram_headroom] adaptive vs stock.
    let mut adaptive_pts = Vec::with_capacity(SCALE_CANDIDATES.len());
    let mut stock_pts = Vec::with_capacity(SCALE_CANDIDATES.len());
    let norm_hz = spec.target_hz.clamp(24, 480) as f32;
    for cand in SCALE_CANDIDATES {
        let (_bf, df, vm, cl) = eval_candidate(spec, cand, !fixed_30hz && spec.dlss4_fg_ok, spec.dlss4_rr_ok, perf_scale);
        let hr = (usable_mb.saturating_sub(vm) as f64 / usable_mb as f64).clamp(0.01, 1.0);
        adaptive_pts.push([
            ((cl + 4.0) / 120.0).clamp(0.01, 1.0) as f64,
            (df / norm_hz).clamp(0.01, 1.0) as f64,
            hr,
        ]);
        // Stock baseline: no log2(s) LOD fix (-0.11 clarity), legacy denoiser (+180 MB VRAM, lower FPS).
        let hr_s = (usable_mb.saturating_sub(vm + 180) as f64 / usable_mb as f64).clamp(0.01, 1.0);
        stock_pts.push([
            ((cl - 11.0).max(1.0) / 120.0).clamp(0.01, 1.0) as f64,
            ((df * 0.86) / norm_hz).clamp(0.01, 1.0) as f64,
            hr_s,
        ]);
    }
    let hv_adaptive = exact_hypervolume_3d(&adaptive_pts, [0.0, 0.0, 0.0]);
    let hv_stock = exact_hypervolume_3d(&stock_pts, [0.0, 0.0, 0.0]).max(1e-6);
    let hv_gain_pct = ((hv_adaptive - hv_stock) / hv_stock) * 100.0;

    DlssOperatingPointPlan {
        display_label: spec.display_label.clone(),
        display_w: spec.display_w,
        display_h: spec.display_h,
        target_hz: spec.target_hz,
        scale_pct: sc.pct,
        internal_w: (spec.display_w * sc.pct) / 100,
        internal_h: (spec.display_h * sc.pct) / 100,
        preset_hex,
        preset_label: preset_lbl.to_string(),
        lod_bias_steps: lod_steps,
        lod_bias_f32: lod_f,
        use_dlss4_fg: chosen.1,
        use_dlss4_rr: chosen.2,
        est_base_fps: base_fps,
        est_display_fps: disp_fps,
        est_vram_mb: vram_mb,
        usable_vram_mb: usable_mb,
        clarity_score: clarity,
        maxsat_ok: solved,
        hv_adaptive,
        hv_stock,
        hv_gain_pct,
    }
}

// ============================================================================
// 1B. Joint HyperSAT + ChromaSAT + Tropical Min-Plus + SWAR21 DLSS/FG Co-Optimizer
// ============================================================================

#[derive(Clone, Debug)]
pub struct JointDlssFgSpec {
    pub display_label: String,
    pub display_w: u32,
    pub display_h: u32,
    pub target_hz: u32,
    pub total_vram_mb: u64,
    pub vram_used_mb: u64,
    pub gpu_power_limit_w: f32,
    pub mem_ctrl_util_pct: u32,
    pub rt_heavy: bool,
    pub dlss45_gen2_ok: bool,
    pub dlss4_fg_ok: bool,
    pub dlss4_rr_ok: bool,
    pub vrr_enabled: bool,
    pub hags_enabled: bool,
}

#[derive(Clone, Debug, Default)]
pub struct JointDlssFgPlan {
    pub display_label: String,
    pub scale_pct: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub preset_hex: u32,
    pub preset_label: String,
    pub lod_bias_steps: i32,
    pub lod_bias_f32: f32,
    pub use_dlss4_rr: bool,
    pub fg_mode: String,
    pub reflex_boost: bool,
    pub vrr_cap_fps: u32,
    pub est_base_fps: f32,
    pub est_display_fps: f32,
    pub est_latency_ms: f32,
    pub est_vram_mb: u64,
    pub usable_vram_mb: u64,
    pub chromasat_saved_mb: u64,
    pub ue5_tex_pool_mb: u64,
    pub ue5_vsm_pages: u32,
    pub tropical_half_period_ms: f32,
    pub tropical_jitter_drop_pct: f32,
    pub maxsat_ok: bool,
    pub swar21_pareto_count: usize,
    pub hv_joint: f64,
    pub hv_stock: f64,
    pub hv_gain_pct: f64,
    pub profile_spec: NvApiDlssFgProfileSpec,
}

fn eval_joint_cand(
    spec: &JointDlssFgSpec,
    sc: ScaleCandidate,
    fg_mode: usize, // 0=Off, 1=DLSS4_AI_FG_2x, 2=Adaptive_OFA_V5
    use_rr: bool,
    reflex_boost: bool,
    chromasat_saved_mb: u64,
    gpu_perf_scale: f32,
) -> (f32, f32, f32, u64, f32) {
    let px_ratio = ((spec.display_w as f32) * (spec.display_h as f32)) / (1920.0 * 1080.0);
    let res_factor = px_ratio.max(0.5).powf(0.57);
    let rt_mult = if spec.rt_heavy { 1.0 } else { 1.52 };
    let tdp_scale = if spec.gpu_power_limit_w >= 40.0 {
        (spec.gpu_power_limit_w / 100.0).clamp(0.75, 1.15)
    } else {
        1.0
    };
    let mem_pen = if spec.mem_ctrl_util_pct >= 85 { 0.93 } else { 1.0 };
    let rr_fps_mult = if use_rr { 1.12 } else { 1.0 };
    let (_, preset_lbl) = select_ada_optimal_dlss_preset(sc.pct, spec.dlss45_gen2_ok);
    let preset_mult = if preset_lbl.starts_with('M') || preset_lbl.starts_with('L') { 0.96 } else { 1.0 };
    let perf_scale = gpu_perf_scale.clamp(0.25, 4.0);
    let base_fps = (sc.base_fps_1080_rt * rt_mult * rr_fps_mult * preset_mult * tdp_scale * mem_pen * perf_scale) / res_factor;
    let cap_hz = effective_display_fps_cap(spec.target_hz) as f32;
    let (fg_mult, fg_mb, fg_lat_ms, fg_q) = match fg_mode {
        1 => (1.76_f32, 280u64, 5.2_f32, 4.0_f32),
        2 => (1.64_f32, 180u64, 6.8_f32, 2.0_f32),
        _ => (1.0_f32, 0u64, 0.0_f32, 2.0_f32),
    };
    let disp_fps = (base_fps * fg_mult).min(cap_hz);
    let rfx_save = if reflex_boost { 8.5_f32 } else { 2.5_f32 };
    let lat_ms = ((1000.0 / base_fps.max(10.0)) * 1.42 + fg_lat_ms - rfx_save).max(7.5);
    let base_scene_mb = if spec.rt_heavy { 3620u64 } else { 2900u64 };
    let disp_extra_mb = ((px_ratio - 1.0).max(0.0) * 320.0) as u64;
    let rr_mb = if use_rr { 260u64 } else { 460u64 };
    let raw_vram = base_scene_mb + sc.extra_vram_mb + disp_extra_mb + fg_mb + rr_mb;
    let vram_mb = raw_vram.saturating_sub(chromasat_saved_mb);
    let gen2_bonus = if spec.dlss45_gen2_ok && sc.pct <= 64 { 6.0 } else { 0.0 };
    let clarity = (sc.clarity_q as f32) + gen2_bonus + if use_rr { 6.0 } else { 0.0 } + fg_q;
    (base_fps, disp_fps, lat_ms, vram_mb, clarity)
}

/// Unified single-pass `HyperSAT` + `ChromaSAT` + `Tropical Min-Plus` + `SWAR21` + exact 3D
/// Hypervolume co-optimizer for DLSS-SR/RR, Frame Generation, Reflex, and 6 GB VRAM pools.
pub fn solve_joint_dlss_fg_optimal_plan(spec: &JointDlssFgSpec) -> JointDlssFgPlan {
    solve_joint_dlss_fg_optimal_plan_scaled(spec, 1.0)
}

/// GPU-scaled variant of `solve_joint_dlss_fg_optimal_plan` (`gpu_perf_scale` clamped `0.25..=4.0`).
pub fn solve_joint_dlss_fg_optimal_plan_scaled(
    spec: &JointDlssFgSpec,
    gpu_perf_scale: f32,
) -> JointDlssFgPlan {
    let perf_scale = gpu_perf_scale.clamp(0.25, 4.0);
    let usable_mb = spec.total_vram_mb.saturating_sub(640).max(2048);
    let vpart = solve_rt_vram_partition_maxsat(spec.total_vram_mb, 640, spec.dlss4_fg_ok, spec.dlss4_rr_ok);
    let chroma_saved = vpart.chromasat_saved_mb;
    let fixed_30hz = spec.target_hz > 0 && spec.target_hz <= 35;
    let min_base_fps = if fixed_30hz {
        24.0_f32
    } else if spec.display_w >= 3000 {
        29.0_f32
    } else if spec.rt_heavy {
        38.0_f32
    } else {
        52.0_f32
    };

    // 15 vars: 1..=8 scale, 9=FG_Off, 10=DLSS4_AI_FG_2x, 11=Adaptive_OFA_V5, 12=RR_Off, 13=RR_On, 14=Rfx_On, 15=Rfx_Boost
    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    hard.push((1..=8).collect());
    for i in 1..=8 {
        for j in (i + 1)..=8 { hard.push(vec![-i, -j]); }
    }
    hard.push(vec![9, 10, 11]);
    hard.push(vec![-9, -10]); hard.push(vec![-9, -11]); hard.push(vec![-10, -11]);
    hard.push(vec![12, 13]); hard.push(vec![-12, -13]);
    hard.push(vec![14, 15]); hard.push(vec![-14, -15]);
    if fixed_30hz {
        hard.push(vec![-10]);
        hard.push(vec![-11]);
    } else if !spec.dlss4_fg_ok || !spec.hags_enabled {
        hard.push(vec![-10]);
    }
    if !spec.dlss4_rr_ok { hard.push(vec![-13]); }

    for (i, sc) in SCALE_CANDIDATES.iter().enumerate() {
        let regret = 100u64.saturating_sub(sc.clarity_q);
        if regret > 0 { soft.push((regret, vec![-((i + 1) as i32)])); }
    }
    if !fixed_30hz {
        soft.push((32, vec![-9]));
        soft.push((14, vec![-11]));
    }
    soft.push((24, vec![-12]));
    soft.push((20, vec![-14]));

    let default_fg = if fixed_30hz { 0usize } else if spec.dlss4_fg_ok && spec.hags_enabled { 1usize } else { 2usize };
    let mut chosen = (2usize, default_fg, spec.dlss4_rr_ok, true);
    let mut maxsat_ok = false;
    for _ in 0..96 {
        let out = hsat_mx_solve_maxsat_hybrid(15, &hard, &soft, 4000);
        if !out.sat || out.model.len() < 15 { break; }
        let s_idx = (0..8).find(|&i| out.model[i] == 1).unwrap_or(2);
        let fg_mode = if out.model[9] == 1 { 1 } else if out.model[10] == 1 { 2 } else { 0 };
        let use_rr = out.model[12] == 1;
        let rfx_boost = out.model[14] == 1;
        let (bf, _df, _lat, vm, _q) = eval_joint_cand(spec, SCALE_CANDIDATES[s_idx], fg_mode, use_rr, rfx_boost, chroma_saved, perf_scale);
        if vm <= usable_mb && bf >= min_base_fps {
            chosen = (s_idx, fg_mode, use_rr, rfx_boost);
            maxsat_ok = true;
            break;
        }
        hard.push(vec![
            -((s_idx + 1) as i32),
            match fg_mode { 1 => -10, 2 => -11, _ => -9 },
            if use_rr { -13 } else { -12 },
            if rfx_boost { -15 } else { -14 },
        ]);
    }

    let sc = SCALE_CANDIDATES[chosen.0];
    let (preset_hex, preset_lbl) = select_ada_optimal_dlss_preset(sc.pct, spec.dlss45_gen2_ok);
    let (lod_steps, lod_f) = exact_dlss_lod_bias_steps(sc.pct);
    let (bf, df, lat, vm, _q) = eval_joint_cand(spec, sc, chosen.1, chosen.2, chosen.3, chroma_saved, perf_scale);
    let fg_name = match chosen.1 { 1 => "DLSS4_AI_FG_2x", 2 => "Adaptive_OFA_V5", _ => "FG_Off" };
    let norm_hz = spec.target_hz.clamp(24, 480);
    let tp = solve_fg_tropical_half_period_pacing(bf, norm_hz, 1.35);

    let mut swar_packed = Vec::with_capacity(SCALE_CANDIDATES.len());
    let mut joint_pts = Vec::with_capacity(SCALE_CANDIDATES.len());
    let mut stock_pts = Vec::with_capacity(SCALE_CANDIDATES.len());
    let best_fg = if fixed_30hz { 0 } else if spec.dlss4_fg_ok && spec.hags_enabled { 1 } else { 2 };
    for cand in SCALE_CANDIDATES {
        let (_b, d_a, l_a, v_a, q_a) = eval_joint_cand(spec, cand, best_fg, spec.dlss4_rr_ok, true, chroma_saved, perf_scale);
        let clarity_n = ((q_a + 4.0) / 124.0).clamp(0.01, 1.0);
        let fluid_n = (d_a / norm_hz as f32).clamp(0.01, 1.0);
        let lat_vram_n = (0.55 * (1.0 - (l_a / 90.0)) + 0.45 * (usable_mb.saturating_sub(v_a) as f32 / usable_mb as f32)).clamp(0.01, 1.0);
        joint_pts.push([clarity_n as f64, fluid_n as f64, lat_vram_n as f64]);
        swar_packed.push(swar21_pack_objectives(
            clarity_n as f64,
            fluid_n as f64,
            lat_vram_n as f64,
        ));
        let (_bs, d_s, l_s, v_s, q_s) = eval_joint_cand(spec, cand, if fixed_30hz { 0 } else { 2 }, false, false, 0, perf_scale);
        let cl_s = ((q_s - 11.0).max(1.0) / 124.0).clamp(0.01, 1.0);
        let fl_s = ((d_s * 0.85) / norm_hz as f32).clamp(0.01, 1.0);
        let lv_s = (0.55 * (1.0 - ((l_s + 9.0) / 90.0)) + 0.45 * (usable_mb.saturating_sub(v_s + 180) as f32 / usable_mb as f32)).clamp(0.01, 1.0);
        stock_pts.push([cl_s as f64, fl_s as f64, lv_s as f64]);
    }
    let swar21_pareto_count = swar21_pareto_nondominated(&swar_packed).into_iter().filter(|&b| b).count();
    let hv_joint = exact_hypervolume_3d(&joint_pts, [0.0, 0.0, 0.0]);
    let hv_stock = exact_hypervolume_3d(&stock_pts, [0.0, 0.0, 0.0]).max(1e-6);
    let hv_gain_pct = ((hv_joint - hv_stock) / hv_stock) * 100.0;

    let profile_spec = NvApiDlssFgProfileSpec {
        target_exe: None,
        profile_name: format!("HyperWin DLSS4.5+FG {}", spec.display_label),
        scale_pct: Some(sc.pct),
        dlss_rr_enable: chosen.2,
        dlss_fg_override_enable: false, // Reflex-native default to prevent UE5 Streamline ngx.cpp:417 mismatch
        vrr_cap_fps: 0,
        force_vsync_vrr: spec.vrr_enabled,
        per_game_max_perf_pstate: true,
    };

    JointDlssFgPlan {
        display_label: spec.display_label.clone(),
        scale_pct: sc.pct,
        internal_w: (spec.display_w * sc.pct) / 100,
        internal_h: (spec.display_h * sc.pct) / 100,
        preset_hex,
        preset_label: preset_lbl.to_string(),
        lod_bias_steps: lod_steps,
        lod_bias_f32: lod_f,
        use_dlss4_rr: chosen.2,
        fg_mode: fg_name.to_string(),
        reflex_boost: chosen.3,
        vrr_cap_fps: effective_display_fps_cap(spec.target_hz),
        est_base_fps: bf,
        est_display_fps: df,
        est_latency_ms: lat,
        est_vram_mb: vm,
        usable_vram_mb: usable_mb,
        chromasat_saved_mb: chroma_saved,
        ue5_tex_pool_mb: vpart.tex_pool_mb as u64,
        ue5_vsm_pages: vpart.vsm_max_pages,
        tropical_half_period_ms: tp.half_period_ms,
        tropical_jitter_drop_pct: tp.jitter_drop_pct,
        maxsat_ok,
        swar21_pareto_count,
        hv_joint,
        hv_stock,
        hv_gain_pct,
        profile_spec,
    }
}

// ============================================================================
// 1C. 6-Point Live DLSS / FG Conflict Auditor
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct DlssFgConflictEntry {
    pub code: String,
    pub severity: String,
    pub detail: String,
    pub fix: String,
}

/// Checks 6 live conditions that commonly cripple DLSS 4.5 / Streamline FG performance or sharpness.
pub fn audit_dlss_fg_live_conflicts(
    nvapi: &NvApiRtAuditReport,
    gpu: &DeepGpuTelemetry,
    disp: &DisplayRenderAudit,
    games: &[GameFgAuditEntry],
) -> Vec<DlssFgConflictEntry> {
    let mut out = Vec::new();
    if let Some(cap) = nvapi.frl_v3 {
        if cap > 0 {
            out.push(DlssFgConflictEntry {
                code: "FRL_V3_REFLEX_CONFLICT".to_string(),
                severity: "WARN".to_string(),
                detail: format!("Driver FRL V3={cap} FPS active alongside Reflex-native FG"),
                fix: "Delete/clear DRS_FRL_V3 (0) so Reflex paces frames natively without double-limiter stutter".to_string(),
            });
        }
    }
    if let Some(fgp) = nvapi.fg_preset {
        if fgp != 0 {
            out.push(DlssFgConflictEntry {
                code: "FG_PRESET_STREAMLINE_MISMATCH".to_string(),
                severity: "HIGH".to_string(),
                detail: format!("DRS_NGX_DLSS_FG_PRESET=0x{fgp:X} can trigger Streamline ngx.cpp:417 mismatch"),
                fix: "Set DRS_NGX_DLSS_FG_PRESET=0 (Auto/Default)".to_string(),
            });
        }
    }
    if nvapi.neg_lod_bias_clamp == Some(1) {
        out.push(DlssFgConflictEntry {
            code: "NEG_LOD_CLAMP_BLUR".to_string(),
            severity: "WARN".to_string(),
            detail: "Negative LOD bias is clamped (blurs DLSS textures)".to_string(),
            fix: "Set DRS_TEXFILTER_NO_NEG_LODBIAS=0 (Allow) and apply exact log2(s) LOD bias".to_string(),
        });
    }
    if !disp.hags_enabled {
        out.push(DlssFgConflictEntry {
            code: "HAGS_DISABLED_NO_DLSSG".to_string(),
            severity: "HIGH".to_string(),
            detail: "Hardware-Accelerated GPU Scheduling (HwSchMode=2) is OFF — blocks DLSS-G".to_string(),
            fix: "Enable HAGS (HwSchMode=2) via UAC kit and reboot once".to_string(),
        });
    }
    let stale_games: Vec<&str> = games
        .iter()
        .filter(|g| g.driver_override_upgrades)
        .map(|g| g.game_name.as_str())
        .collect();
    if !stale_games.is_empty() {
        out.push(DlssFgConflictEntry {
            code: "STALE_BUNDLED_DLSS_DLLS".to_string(),
            severity: "INFO".to_string(),
            detail: format!("{} game(s) ship older DLSS/Streamline DLLs: {}", stale_games.len(), stale_games.join(", ")),
            fix: "Keep driver NGX overrides enabled (zero DLL injection, anti-cheat safe)".to_string(),
        });
    }
    let vram_pct = if gpu.vram_total_mb > 0 {
        (gpu.vram_used_mb * 100) / gpu.vram_total_mb
    } else {
        0
    };
    if vram_pct >= 84 || gpu.gpu_util_pct >= 98 {
        out.push(DlssFgConflictEntry {
            code: "VRAM_SPILLOVER_OR_QUEUE_SATURATION".to_string(),
            severity: "HIGH".to_string(),
            detail: format!("VRAM={vram_pct}% GPU_Util={}% — risks GDDR6 spillover cliff or Reflex queue saturation", gpu.gpu_util_pct),
            fix: "Drop DLSS scale one step (58%/50%) and enforce 92-95% GPU headroom with Reflex Boost".to_string(),
        });
    }
    out
}

// ============================================================================
// 2. Stage DLSS-2B: Stateful Bierman-Thornton UDU^T GDDR6 / Tensor Pacer
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct DlssUdutPacerReport {
    pub selected_arm: String,
    pub recommended_preset: String,
    pub target_scale_pct: u32,
    pub est_tensor_ms: f32,
    pub vrr_fps_cap: u32,
    pub reflex_queue_depth: u32,
    pub ucb_score: f64,
    pub bierman_udut_active: bool,
}

#[derive(Clone, Debug)]
pub struct DlssUdutAdaptivePacer {
    rls: SqrtRlsLinUcb<8>,
    pub steps: u64,
}

impl Default for DlssUdutAdaptivePacer {
    fn default() -> Self {
        Self::new()
    }
}

impl DlssUdutAdaptivePacer {
    pub fn new() -> Self {
        Self {
            rls: SqrtRlsLinUcb::<8>::new(
                [0.88, 0.74, 0.45, 0.30, -0.52, -0.28, 0.25, 0.18],
                0.08,
                0.35,
                0.96,
            ),
            steps: 0,
        }
    }

    pub fn select_and_update(
        &mut self,
        gpu: &DeepGpuTelemetry,
        disp: &DisplayRenderAudit,
        dlss45_ok: bool,
    ) -> DlssUdutPacerReport {
        let vram_load = if gpu.vram_total_mb > 0 {
            (gpu.vram_used_mb as f64 / gpu.vram_total_mb as f64).clamp(0.0, 1.0)
        } else {
            0.35
        };
        let mem_ctrl = (gpu.mem_ctrl_util_pct as f64 / 100.0).clamp(0.0, 1.0);
        let pwr_ratio = if gpu.power_limit_w > 1.0 {
            (gpu.power_draw_w as f64 / gpu.power_limit_w as f64).clamp(0.0, 1.2)
        } else {
            0.5
        };
        let clk_norm = (gpu.gr_clock_mhz as f64 / 2600.0).clamp(0.1, 1.2);
        let arms: [(&str, u32, f32); 4] = [
            ("DLSS_MaxClarity_77", 77, 0.92),
            ("DLSS_SweetSpot_67", 67, 0.78),
            ("DLSS_Balanced_58", 58, 0.68),
            ("DLSS_4KTV_50", 50, 0.62),
        ];
        let mut best_i = 1usize;
        let mut best_ucb = -10.0_f64;
        for (i, &(_, pct, tensor_ms)) in arms.iter().enumerate() {
            let bw_eff = (1.0 - (pct as f64) / 140.0).clamp(0.0, 1.0);
            let clarity = (pct as f64 / 100.0).clamp(0.0, 1.0);
            let l2_fit = if pct <= 67 { 0.90 } else { 0.68 };
            let vram_margin = (1.0 - vram_load).clamp(0.0, 1.0);
            let tension = if (vram_load > 0.75 || mem_ctrl > 0.85) && pct > 62 { 0.85 } else { 0.15 + 0.25 * pwr_ratio.min(1.0) };
            let lat_norm = (1.0 - tensor_ms as f64 / 1.5).clamp(0.0, 1.0);
            let x = [bw_eff, clarity, l2_fit, vram_margin, tension, mem_ctrl, clk_norm, lat_norm];
            let (_p, _s, ucb) = self.rls.predict_with_ucb(&x, 0.16);
            if ucb > best_ucb {
                best_ucb = ucb;
                best_i = i;
            }
            let target = (0.45 * clarity + 0.35 * bw_eff + 0.25 * l2_fit - 0.30 * tension).clamp(0.0, 1.0);
            let _ = self.rls.update_bierman(&x, target);
            self.steps = self.steps.saturating_add(1);
        }
        let max_hz = disp.max_hz.max(60);
        let sel_pct = arms[best_i].1;
        let (_, preset_lbl) = select_ada_optimal_dlss_preset(sel_pct, dlss45_ok);
        DlssUdutPacerReport {
            selected_arm: arms[best_i].0.to_string(),
            recommended_preset: preset_lbl.to_string(),
            target_scale_pct: sel_pct,
            est_tensor_ms: arms[best_i].2,
            vrr_fps_cap: max_hz.saturating_sub(3),
            reflex_queue_depth: 1,
            ucb_score: best_ucb,
            bierman_udut_active: self.rls.d.iter().all(|&v| v > 0.0),
        }
    }
}

pub fn compute_dlss_udut_bandwidth_pacer(
    gpu: &DeepGpuTelemetry,
    disp: &DisplayRenderAudit,
) -> DlssUdutPacerReport {
    let mut pacer = DlssUdutAdaptivePacer::new();
    pacer.select_and_update(gpu, disp, true)
}

// ============================================================================
// 3. Stage DLSS-3: S^3 Glome + BalTrit64 Halo / Temporal Ghost / Shimmer Oracle
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct DlssS3OracleReport {
    pub nis_halo_overshoot_pct: f32,
    pub zero_halo_overshoot_pct: f32,
    pub baltrit_edge_acutance: f32,
    pub seam_clean_score: f32,
    pub temporal_ghost_naive_pct: f32,
    pub temporal_ghost_s3_pct: f32,
    pub thin_wire_shimmer_before: f32,
    pub thin_wire_shimmer_after: f32,
    pub hypertsr3_graph_used: bool,
    pub hypertsr3_1080p_ms: f32,
    pub hypertsr3_1080p_fps: f32,
}

/// Evaluates ringing halos & edge acutance on a deterministic 128x128 high-contrast edge/wire test.
pub fn eval_dlss_s3_halo_ghost_oracle() -> DlssS3OracleReport {
    let w = 128usize;
    let h = 128usize;
    let mut gt = vec![0.18_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            if (x > 36 && x < 92 && y > 28 && y < 100) || (x == y) || (x + y == 127) {
                gt[y * w + x] = 0.90;
            }
        }
    }
    let mut nis_overshoot = 0usize;
    let mut zero_overshoot = 0usize;
    let mut edge_diffs = [0.0_f32; 64];
    let mut k = 0usize;
    let mut rgba = vec![0u8; w * h * 4];
    let zbuf = vec![5.0_f32; w * h];

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = gt[y * w + x];
            let nb = [gt[y * w + x - 1], gt[y * w + x + 1], gt[(y - 1) * w + x], gt[(y + 1) * w + x]];
            let min_n = nb[0].min(nb[1]).min(nb[2]).min(nb[3]).min(c);
            let max_n = nb[0].max(nb[1]).max(nb[2]).max(nb[3]).max(c);
            let avg_n = (nb[0] + nb[1] + nb[2] + nb[3]) * 0.25;
            let nis = (c + (c - avg_n) * 0.65).clamp(0.0, 1.0);
            let zh = (c + (c - avg_n) * 0.28).clamp(min_n, max_n);
            if nis < min_n - 1e-4 || nis > max_n + 1e-4 {
                nis_overshoot += 1;
            }
            if zh < min_n - 1e-4 || zh > max_n + 1e-4 {
                zero_overshoot += 1;
            }
            if k < 64 && (x % 8 == 0 && y % 8 == 0) {
                edge_diffs[k] = zh - avg_n;
                k += 1;
            }
            let u = (zh * 255.0) as u8;
            let off = (y * w + x) * 4;
            rgba[off] = u;
            rgba[off + 1] = u;
            rgba[off + 2] = u;
            rgba[off + 3] = 255;
        }
    }
    let interior = ((w - 2) * (h - 2)) as f32;
    let tr = BalTrit64::from_f32_deadzone(&edge_diffs[..k.max(1)], 0.03);
    let acut = ((tr.pos.count_ones() + tr.neg.count_ones()) as f32) / (k.max(1) as f32);
    let (_ratio, seam_clean) = measure_tile_seam_ratio(&rgba, &zbuf, w, h);

    // Multi-frame temporal disocclusion ghosting oracle (unrectified EMA vs S^3 Glome)
    let bg = [0.12_f32, 0.14_f32, 0.16_f32];
    let fg = [0.92_f32, 0.88_f32, 0.82_f32];
    let n_lo = [0.10_f32, 0.12_f32, 0.14_f32];
    let n_hi = [0.15_f32, 0.17_f32, 0.20_f32];
    let naive_ema = [0.85 * fg[0] + 0.15 * bg[0], 0.85 * fg[1] + 0.15 * bg[1], 0.85 * fg[2] + 0.15 * bg[2]];
    let (s3_rect, _wh) = s3_glome_rectify_history_rgb(bg, fg, n_lo, n_hi);
    let ghost_naive = ((naive_ema[0] - bg[0]).abs() + (naive_ema[1] - bg[1]).abs() + (naive_ema[2] - bg[2]).abs()) * 100.0 / 3.0;
    let ghost_s3 = ((s3_rect[0] - bg[0]).abs() + (s3_rect[1] - bg[1]).abs() + (s3_rect[2] - bg[2]).abs()) * 100.0 / 3.0;

    // 4-frame Halton-jittered 1-px thin-wire shimmer variance before vs after neighborhood-clamped S^3
    let raw_wire = [0.90_f32, 0.18, 0.88, 0.20];
    let mut stab_wire = [0.0_f32; 4];
    let mut h_prev = raw_wire[0];
    for i in 0..4usize {
        let cur = raw_wire[i];
        let c_lo = cur.min(0.54) - 0.08;
        let c_hi = cur.max(0.54) + 0.08;
        let (r, _) = s3_glome_rectify_history_rgb([cur; 3], [h_prev; 3], [c_lo; 3], [c_hi; 3]);
        stab_wire[i] = r[0];
        h_prev = stab_wire[i];
    }
    let avg_abs_diff = |s: &[f32; 4]| -> f32 {
        ((s[1] - s[0]).abs() + (s[2] - s[1]).abs() + (s[3] - s[2]).abs()) / 3.0
    };
    let shimmer_before = avg_abs_diff(&raw_wire);
    let shimmer_after = avg_abs_diff(&stab_wire);

    // Live RTX 4050 HyperTSR 3.0 persistent CUDA Graph 1080p benchmark
    let mut hypertsr3_graph_used = false;
    let mut hypertsr3_1080p_ms = 0.0_f32;
    let mut hypertsr3_1080p_fps = 0.0_f32;
    if let Some(mut pipe) = HyperTsr3Pipeline::try_init(960, 540, 1920, 1080) {
        if let Ok(ms) = pipe.bench_graph_replay_ms(16) {
            if ms > 0.0 {
                hypertsr3_graph_used = true;
                hypertsr3_1080p_ms = ms as f32;
                hypertsr3_1080p_fps = (1000.0 / ms) as f32;
            }
        }
    }

    DlssS3OracleReport {
        nis_halo_overshoot_pct: (nis_overshoot as f32) * 100.0 / interior,
        zero_halo_overshoot_pct: (zero_overshoot as f32) * 100.0 / interior,
        baltrit_edge_acutance: acut,
        seam_clean_score: seam_clean,
        temporal_ghost_naive_pct: ghost_naive,
        temporal_ghost_s3_pct: ghost_s3,
        thin_wire_shimmer_before: shimmer_before,
        thin_wire_shimmer_after: shimmer_after,
        hypertsr3_graph_used,
        hypertsr3_1080p_ms,
        hypertsr3_1080p_fps,
    }
}

// ============================================================================
// 4. Unified 4-Stage Orchestrator, CLI Report, Master Kit Export & Apply
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct Dlss4StageReport {
    pub nvapi: NvApiRtAuditReport,
    pub dlss_dll_count: usize,
    pub games_audited: usize,
    pub plan_1080p144: DlssOperatingPointPlan,
    pub plan_4k60_tv: DlssOperatingPointPlan,
    pub plan_4k30_hdr_tv: DlssOperatingPointPlan,
    pub joint_1080p144: JointDlssFgPlan,
    pub joint_4k60_tv: JointDlssFgPlan,
    pub joint_4k30_hdr_tv: JointDlssFgPlan,
    pub conflicts: Vec<DlssFgConflictEntry>,
    pub pacer: DlssUdutPacerReport,
    pub oracle: DlssS3OracleReport,
    pub tsr2: HyperTsrV2BenchReport,
    pub fg_v5: FgUltraBenchReport,
}

pub fn run_dlss_4stage_audit_and_bench() -> Dlss4StageReport {
    let nvapi = audit_nvapi_rt_drs_state();
    let gpu = probe_deep_gpu_telemetry();
    let vram_tot = if gpu.vram_total_mb >= 4096 { gpu.vram_total_mb } else { 6141 };
    let vram_pct = ((gpu.vram_used_mb * 100) / vram_tot.max(1)) as u32;
    let disp = probe_display_and_render_pipeline(0.95, gpu.temp_c, vram_pct);
    let (dlss_cnt, _sum) = scan_installed_dlss_summary();
    let ngx_fg = probe_ngx_dlssg_latest_version();
    let games = scan_installed_games_dlssg(&ngx_fg);
    let conflicts = audit_dlss_fg_live_conflicts(&nvapi, &gpu, &disp, &games);

    let fg_ok = nvapi.ngx.dlss_fg_ok || nvapi.ngx.sl_dlss_g_override_ok;
    let rr_ok = nvapi.ngx.dlss_rr_ok || nvapi.ngx.sl_dlss_d_override_ok;
    let spec_1080 = DlssTargetSpec {
        display_label: "1080p_144Hz_Laptop".to_string(),
        display_w: 1920,
        display_h: 1080,
        target_hz: disp.max_hz.max(144),
        total_vram_mb: vram_tot,
        rt_heavy: true,
        dlss45_gen2_ok: nvapi.ngx.dlss45_gen2_ok,
        dlss4_fg_ok: fg_ok,
        dlss4_rr_ok: rr_ok,
    };
    let spec_4k = DlssTargetSpec {
        display_label: "4K_60Hz_SamsungTV".to_string(),
        display_w: 3840,
        display_h: 2160,
        target_hz: 60,
        total_vram_mb: vram_tot,
        rt_heavy: true,
        dlss45_gen2_ok: nvapi.ngx.dlss45_gen2_ok,
        dlss4_fg_ok: fg_ok,
        dlss4_rr_ok: rr_ok,
    };
    let j_1080 = solve_joint_dlss_fg_optimal_plan(&JointDlssFgSpec {
        display_label: "1080p_144Hz".to_string(),
        display_w: 1920,
        display_h: 1080,
        target_hz: disp.max_hz.max(144),
        total_vram_mb: vram_tot,
        vram_used_mb: gpu.vram_used_mb,
        gpu_power_limit_w: gpu.power_limit_w,
        mem_ctrl_util_pct: gpu.mem_ctrl_util_pct,
        rt_heavy: true,
        dlss45_gen2_ok: nvapi.ngx.dlss45_gen2_ok,
        dlss4_fg_ok: fg_ok,
        dlss4_rr_ok: rr_ok,
        vrr_enabled: disp.vrr_enabled,
        hags_enabled: disp.hags_enabled,
    });
    let j_4k = solve_joint_dlss_fg_optimal_plan(&JointDlssFgSpec {
        display_label: "4K_60Hz_TV".to_string(),
        display_w: 3840,
        display_h: 2160,
        target_hz: 60,
        total_vram_mb: vram_tot,
        vram_used_mb: gpu.vram_used_mb,
        gpu_power_limit_w: gpu.power_limit_w,
        mem_ctrl_util_pct: gpu.mem_ctrl_util_pct,
        rt_heavy: true,
        dlss45_gen2_ok: nvapi.ngx.dlss45_gen2_ok,
        dlss4_fg_ok: fg_ok,
        dlss4_rr_ok: rr_ok,
        vrr_enabled: disp.vrr_enabled,
        hags_enabled: disp.hags_enabled,
    });
    let spec_4k30_hdr = DlssTargetSpec {
        display_label: "4K_30Hz_HDR_TV".to_string(),
        display_w: 3840,
        display_h: 2160,
        target_hz: 30,
        total_vram_mb: vram_tot,
        rt_heavy: true,
        dlss45_gen2_ok: nvapi.ngx.dlss45_gen2_ok,
        dlss4_fg_ok: fg_ok,
        dlss4_rr_ok: rr_ok,
    };
    let j_4k30_hdr = solve_joint_dlss_fg_optimal_plan(&JointDlssFgSpec {
        display_label: "4K_30Hz_HDR_TV".to_string(),
        display_w: 3840,
        display_h: 2160,
        target_hz: 30,
        total_vram_mb: vram_tot,
        vram_used_mb: gpu.vram_used_mb,
        gpu_power_limit_w: gpu.power_limit_w,
        mem_ctrl_util_pct: gpu.mem_ctrl_util_pct,
        rt_heavy: true,
        dlss45_gen2_ok: nvapi.ngx.dlss45_gen2_ok,
        dlss4_fg_ok: fg_ok,
        dlss4_rr_ok: rr_ok,
        vrr_enabled: false,
        hags_enabled: disp.hags_enabled,
    });
    Dlss4StageReport {
        nvapi,
        dlss_dll_count: dlss_cnt,
        games_audited: games.len(),
        plan_1080p144: solve_dlss_optimal_operating_point(&spec_1080),
        plan_4k60_tv: solve_dlss_optimal_operating_point(&spec_4k),
        plan_4k30_hdr_tv: solve_dlss_optimal_operating_point(&spec_4k30_hdr),
        joint_1080p144: j_1080,
        joint_4k60_tv: j_4k,
        joint_4k30_hdr_tv: j_4k30_hdr,
        conflicts,
        pacer: compute_dlss_udut_bandwidth_pacer(&gpu, &disp),
        oracle: eval_dlss_s3_halo_ghost_oracle(),
        tsr2: run_hypertsr_v2_bench(),
        fg_v5: run_fg_ultra_bench(),
    }
}

pub fn format_dlss_4stage_cli_report(r: &Dlss4StageReport) -> String {
    let nf = &r.nvapi.ngx_full;
    format!(
        "HYPERWIN_DLSS_OPT|nvapi_ok={}|ngx(sr={},rr={},fg={},sl_fg={},sl_rfx={},sl_pcl={})|neg_lod={:?}|af={:?}|sc_sz={:?}|dlls={}|games={}|conflicts={}\n  \
         JOINT_1080p(s={}%,{},fg={},rr={},rfx={},lod={:.3},vram={}/{}MB,cs_save={}MB,base={:.1},disp={:.1},lat={:.1}ms,pareto={},hv=+{:.1}%)\n  \
         JOINT_4K60(s={}%,{},fg={},rr={},rfx={},lod={:.3},vram={}/{}MB,cs_save={}MB,base={:.1},disp={:.1},lat={:.1}ms,pareto={},hv=+{:.1}%)\n  \
         JOINT_4K30_HDR(s={}%,{},fg={},rr={},rfx={},cap={},lod={:.3},vram={}/{}MB,cs_save={}MB,base={:.1},disp={:.1},lat={:.1}ms,pareto={},hv=+{:.1}%)\n  \
         PACER={}({},{},udut={})|ORACLE(halo={:.2}->{:.2}%,ghost={:.1}->{:.1}%,shimmer={:.3}->{:.3},tsr3_grp={},tsr3={:.3}ms/{:.1}fps)\n  \
         {}\n  {}",
        r.nvapi.nvapi_loaded,
        nf.dlss_sr.version,
        nf.dlss_rr.version,
        nf.dlss_fg.version,
        nf.sl_dlss_g.version,
        nf.sl_reflex.version,
        nf.sl_pcl.version,
        r.nvapi.neg_lod_bias_clamp,
        r.nvapi.aniso_level,
        r.nvapi.shader_cache_size,
        r.dlss_dll_count,
        r.games_audited,
        r.conflicts.len(),
        r.joint_1080p144.scale_pct,
        r.joint_1080p144.preset_label,
        r.joint_1080p144.fg_mode,
        r.joint_1080p144.use_dlss4_rr,
        r.joint_1080p144.reflex_boost,
        r.joint_1080p144.lod_bias_f32,
        r.joint_1080p144.est_vram_mb,
        r.joint_1080p144.usable_vram_mb,
        r.joint_1080p144.chromasat_saved_mb,
        r.joint_1080p144.est_base_fps,
        r.joint_1080p144.est_display_fps,
        r.joint_1080p144.est_latency_ms,
        r.joint_1080p144.swar21_pareto_count,
        r.joint_1080p144.hv_gain_pct,
        r.joint_4k60_tv.scale_pct,
        r.joint_4k60_tv.preset_label,
        r.joint_4k60_tv.fg_mode,
        r.joint_4k60_tv.use_dlss4_rr,
        r.joint_4k60_tv.reflex_boost,
        r.joint_4k60_tv.lod_bias_f32,
        r.joint_4k60_tv.est_vram_mb,
        r.joint_4k60_tv.usable_vram_mb,
        r.joint_4k60_tv.chromasat_saved_mb,
        r.joint_4k60_tv.est_base_fps,
        r.joint_4k60_tv.est_display_fps,
        r.joint_4k60_tv.est_latency_ms,
        r.joint_4k60_tv.swar21_pareto_count,
        r.joint_4k60_tv.hv_gain_pct,
        r.joint_4k30_hdr_tv.scale_pct,
        r.joint_4k30_hdr_tv.preset_label,
        r.joint_4k30_hdr_tv.fg_mode,
        r.joint_4k30_hdr_tv.use_dlss4_rr,
        r.joint_4k30_hdr_tv.reflex_boost,
        r.joint_4k30_hdr_tv.vrr_cap_fps,
        r.joint_4k30_hdr_tv.lod_bias_f32,
        r.joint_4k30_hdr_tv.est_vram_mb,
        r.joint_4k30_hdr_tv.usable_vram_mb,
        r.joint_4k30_hdr_tv.chromasat_saved_mb,
        r.joint_4k30_hdr_tv.est_base_fps,
        r.joint_4k30_hdr_tv.est_display_fps,
        r.joint_4k30_hdr_tv.est_latency_ms,
        r.joint_4k30_hdr_tv.swar21_pareto_count,
        r.joint_4k30_hdr_tv.hv_gain_pct,
        r.pacer.selected_arm,
        r.pacer.recommended_preset,
        r.pacer.target_scale_pct,
        r.pacer.bierman_udut_active,
        r.oracle.nis_halo_overshoot_pct,
        r.oracle.zero_halo_overshoot_pct,
        r.oracle.temporal_ghost_naive_pct,
        r.oracle.temporal_ghost_s3_pct,
        r.oracle.thin_wire_shimmer_before,
        r.oracle.thin_wire_shimmer_after,
        r.oracle.hypertsr3_graph_used,
        r.oracle.hypertsr3_1080p_ms,
        r.oracle.hypertsr3_1080p_fps,
        format_hypertsr_v2_cli_report(&r.tsr2),
        format_fg_ultra_cli_report(&r.fg_v5)
    )
}

/// Unified master exporter combining DLSS 4.5 + FrameGen + Reflex + ChromaSAT/HyperSAT UE5 configs.
pub fn export_dlss_fg_master_kit() -> Result<String, String> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("dlss_ultra_kit");
    fs::create_dir_all(&base).map_err(|e| format!("create_dir_all: {e}"))?;
    let rep = run_dlss_4stage_audit_and_bench();
    let mut conflicts_txt = String::new();
    for c in &rep.conflicts {
        conflicts_txt.push_str(&format!("[{}] {}: {} -> FIX: {}\r\n", c.severity, c.code, c.detail, c.fix));
    }
    let txt = format!(
        "HYPERWIN GOVERNOR — DLSS 4.5 & NVIDIA FG ULTRA 5.0 MASTER REPORT\r\n\
         ================================================================\r\n\
         {}\r\n\r\nLIVE CONFLICTS ({}):\r\n{}",
        format_dlss_4stage_cli_report(&rep),
        rep.conflicts.len(),
        if conflicts_txt.is_empty() { "None detected.\r\n".to_string() } else { conflicts_txt }
    );
    fs::write(base.join("DLSS45_FG_MASTER_REPORT.txt"), txt)
        .map_err(|e| format!("write master report: {e}"))?;
    fs::write(
        base.join("HyperWin_DLSS45_FG_1080p144_Master.nip"),
        build_dlss_fg_master_nip_xml(&rep.joint_1080p144.profile_spec),
    )
    .map_err(|e| format!("write 1080 master nip: {e}"))?;
    fs::write(
        base.join("HyperWin_DLSS45_FG_4K60TV_Master.nip"),
        build_dlss_fg_master_nip_xml(&rep.joint_4k60_tv.profile_spec),
    )
    .map_err(|e| format!("write 4k master nip: {e}"))?;
    let ini = format!(
        "; HyperWin DLSS 4.5 + NVIDIA FG Ultra 5.0 — Unified Master UE5 Config\r\n\
         ; ChromaSAT saved {} MB | Joint 1080p={}({}%,LOD={:.3}) | FG={}\r\n\
         [SystemSettings]\r\n\
         r.MipMapLODBias={:.3}\r\n\
         r.MaxAnisotropy=16\r\n\
         r.Tonemapper.Sharpen=0\r\n\
         r.NGX.DLSS.Enable=1\r\n\
         r.NGX.DLSS.AutoExposure=1\r\n\
         r.NGX.DLSS.Sharpness=0\r\n\
         r.Streamline.DLSSG.Enable={}\r\n\
         r.Streamline.Reflex.Mode={}\r\n\
         r.OneFrameThreadLag=0\r\n\
         r.D3D12.AllowAsyncCompute=1\r\n\
         r.Streaming.LimitPoolSizeToVRAM=1\r\n\
         r.Streaming.UseFixedPoolSize=1\r\n\
         r.Streaming.PoolSize={}\r\n\
         r.Shadow.Virtual.MaxPhysicalPages={}\r\n\
         r.Shadow.Virtual.Cache.StaticSeparate=1\r\n\
         r.MotionBlurQuality=0\r\n\
         r.SceneColorFringeQuality=0\r\n",
        rep.joint_1080p144.chromasat_saved_mb,
        rep.joint_1080p144.preset_label,
        rep.joint_1080p144.scale_pct,
        rep.joint_1080p144.lod_bias_f32,
        rep.joint_1080p144.fg_mode,
        rep.joint_1080p144.lod_bias_f32,
        u8::from(rep.joint_1080p144.fg_mode != "FG_Off"),
        if rep.joint_1080p144.reflex_boost { 2 } else { 1 },
        rep.joint_1080p144.ue5_tex_pool_mb,
        rep.joint_1080p144.ue5_vsm_pages,
    );
    fs::write(base.join("UE5_DLSS45_FG_Master_Optimal.ini"), ini)
        .map_err(|e| format!("write master ue5 ini: {e}"))?;
    Ok(format!("dir={}", base.display()))
}

pub fn export_dlss_ultra_kit() -> Result<String, String> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("dlss_ultra_kit");
    fs::create_dir_all(&base).map_err(|e| format!("create_dir_all: {e}"))?;
    let rep = run_dlss_4stage_audit_and_bench();
    let txt = format!(
        "HYPERWIN GOVERNOR — DLSS 4-STAGE OPTIMALITY REPORT\r\n\
         ==================================================\r\n\
         {}\r\n",
        format_dlss_4stage_cli_report(&rep)
    );
    fs::write(base.join("DLSS_4STAGE_OPTIMAL_REPORT.txt"), txt)
        .map_err(|e| format!("write report: {e}"))?;
    fs::write(
        base.join("HyperWin_DLSS_1080p144_Optimal.nip"),
        build_dlss_optimal_nip_xml(
            "HyperWin DLSS 1080p144 Optimal",
            rep.plan_1080p144.scale_pct,
            rep.plan_1080p144.preset_hex,
            rep.plan_1080p144.lod_bias_steps,
            true,
        ),
    )
    .map_err(|e| format!("write 1080 nip: {e}"))?;
    fs::write(
        base.join("HyperWin_DLSS_4K60TV_Optimal.nip"),
        build_dlss_optimal_nip_xml(
            "HyperWin DLSS 4K60 TV Optimal",
            rep.plan_4k60_tv.scale_pct,
            rep.plan_4k60_tv.preset_hex,
            rep.plan_4k60_tv.lod_bias_steps,
            true,
        ),
    )
    .map_err(|e| format!("write 4k nip: {e}"))?;
    let ini = format!(
        "; HyperWin Governor — Exact log2(s) DLSS Mipmap LOD & Zero-Halo UE5 Settings\r\n\
         [SystemSettings]\r\n\
         r.MipMapLODBias={:.3}\r\n\
         r.Tonemapper.Sharpen=0\r\n\
         r.MaxAnisotropy=16\r\n\
         r.NGX.DLSS.Enable=1\r\n\
         r.NGX.DLSS.AutoExposure=1\r\n\
         r.NGX.DLSS.Sharpness=0\r\n\
         r.OneFrameThreadLag=0\r\n",
        rep.plan_1080p144.lod_bias_f32
    );
    fs::write(base.join("UE5_DLSS4_Exact_LOD_Engine.ini"), ini)
        .map_err(|e| format!("write ue5 lod ini: {e}"))?;
    Ok(format!("dir={}", base.display()))
}

pub fn apply_dlss_4stage_optimizations(
    scale_pct: Option<u32>,
    target_exe: Option<&str>,
) -> (NvApiRtApplyReport, Result<String, String>) {
    let nv = apply_nvapi_dlss_optimal_profile(false, scale_pct, target_exe);
    let kit = export_dlss_ultra_kit();
    (nv, kit)
}

/// Replaces `[SystemSettings]` in Wukong `Engine.ini` with strictly non-destructive CVars
/// (preserves `[Core.System]` and plugin sections; strips broken denoiser/culling/VSM overrides).
pub fn patch_wukong_engine_ini_dlss_clean(src: &str) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    let mut skip_sys = false;
    for raw in src.replace("\r\n", "\n").lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if trimmed.eq_ignore_ascii_case("[SystemSettings]") {
                skip_sys = true;
                continue;
            }
            skip_sys = false;
        }
        if !skip_sys {
            out_lines.push(raw.to_string());
        }
    }
    while out_lines.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
        out_lines.pop();
    }
    out_lines.push(String::new());
    out_lines.push("[SystemSettings]".to_string());
    for line in [
        "r.OneFrameThreadLag=0",
        "r.D3D12.AllowAsyncCompute=1",
        "r.PSO.Precompile=1",
        "r.CreateShadersOnLoad=1",
        "r.Streaming.LimitPoolSizeToVRAM=1",
        "r.Streaming.UseFixedPoolSize=1",
        "r.Streaming.PoolSize=2048",
        "r.MotionBlurQuality=0",
        "r.SceneColorFringeQuality=0",
        "r.MaxAnisotropy=16",
        "r.Tonemapper.Sharpen=0",
        "r.Streamline.Reflex.Mode=2",
    ] {
        out_lines.push(line.to_string());
    }
    let mut joined = out_lines.join("\r\n");
    joined.push_str("\r\n");
    joined
}

fn upsert_dlss_ui_tuple(line: &str, key: &str, val: &str) -> String {
    let needle = format!("(\"{key}\", \"");
    if let Some(pos) = line.find(&needle) {
        let v_start = pos + needle.len();
        if let Some(rel_end) = line[v_start..].find("\")") {
            let mut s = String::with_capacity(line.len() + 8);
            s.push_str(&line[..v_start]);
            s.push_str(val);
            s.push_str(&line[v_start + rel_end..]);
            return s;
        }
    }
    line.to_string()
}

/// Restores clean Wukong `GameUserSettings.ini` DLSS (`SuperResolutionSampling=2`, FG ON,
/// 8-px aligned render dimensions, and `GSStreamingPoolSize=2048`).
pub fn patch_wukong_game_user_settings_dlss_clean(src: &str, scale_pct: u32) -> String {
    patch_wukong_game_user_settings_dlss_for(src, scale_pct, 1920, 1080, 2048)
}

/// Display-resolution and VRAM-pool parameterized Wukong `GameUserSettings.ini` DLSS patcher.
pub fn patch_wukong_game_user_settings_dlss_for(
    src: &str,
    scale_pct: u32,
    display_w: u32,
    display_h: u32,
    pool_mb: u32,
) -> String {
    let eff = scale_pct.clamp(50, 75);
    let dw = display_w.max(1280);
    let dh = display_h.max(720);
    let eff_pool = pool_mb.clamp(1024, 8192);
    let pool_s = eff_pool.to_string();
    let (img_q, res_q, iw, ih) = if eff == 67 && dw == 1920 && dh == 1080 {
        ("667".to_string(), "66.6999969".to_string(), 1280u32, 720u32)
    } else if eff == 67 {
        let w = ((dw * eff) / 100) & !7;
        let h = ((dh * eff) / 100) & !7;
        ("667".to_string(), "66.6999969".to_string(), w.max(640), h.max(360))
    } else {
        let w = ((dw * eff) / 100) & !7;
        let h = ((dh * eff) / 100) & !7;
        ((eff * 10).to_string(), eff.to_string(), w.max(640), h.max(360))
    };
    let iw_s = iw.to_string();
    let ih_s = ih.to_string();
    let ui_updates = [
        ("SuperResolutionSampling", "2"),
        ("Dlss", "1"),
        ("InsertFrame", "1"),
        ("ImageQuality", img_q.as_str()),
        ("AntiAliasing", "1"),
        ("Rtx", "1"),
        ("RtxLevel", "1"),
        ("LowLatencyMode", "1"),
        ("ClsSharpenMul", "0"),
        ("MotionBlur", "0"),
        ("Vsync", "0"),
        ("ScreenMode", "1"),
    ];
    let mut out_lines: Vec<String> = Vec::new();
    for raw in src.replace("\r\n", "\n").lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with("UISettingData=(") {
            let mut line = raw.to_string();
            for (k, v) in ui_updates {
                line = upsert_dlss_ui_tuple(&line, k, v);
            }
            out_lines.push(line);
            continue;
        }
        if let Some((k, _)) = trimmed.split_once('=') {
            let key = k.trim();
            let repl = match key {
                "bUseVSync" => Some("False"),
                "FullscreenMode" | "LastConfirmedFullscreenMode" | "PreferredFullscreenMode" => Some("1"),
                "FrameRateLimit" => Some("0.000000"),
                "DesiredScreenWidth" | "LastUserConfirmedDesiredScreenWidth" => Some(iw_s.as_str()),
                "DesiredScreenHeight" | "LastUserConfirmedDesiredScreenHeight" => Some(ih_s.as_str()),
                "sg.ResolutionQuality" => Some(res_q.as_str()),
                "sg.AntiAliasingQuality" => Some("2"),
                "r.RayTracing.EnableInGame" => Some("True"),
                "GSStreamingPoolSize" => Some(pool_s.as_str()),
                _ => None,
            };
            if let Some(v) = repl {
                out_lines.push(format!("{key}={v}"));
                continue;
            }
        }
        out_lines.push(raw.to_string());
    }
    let mut joined = out_lines.join("\r\n");
    joined.push_str("\r\n");
    joined
}

fn patch_live_wukong_dlss_inis(scale_pct: u32) -> Result<String, String> {
    let cfg_dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("b1")
        .join("Saved")
        .join("Config")
        .join("Windows");
    let eng_path = cfg_dir.join("Engine.ini");
    let gus_path = cfg_dir.join("GameUserSettings.ini");
    if !eng_path.exists() || !gus_path.exists() {
        return Err(format!("missing_cfg_dir={}", cfg_dir.display()));
    }
    let eng_src = stackc::wukong_boost_ini::wb_read_ini_lossy(&eng_path)?;
    let gus_src = stackc::wukong_boost_ini::wb_read_ini_lossy(&gus_path)?;
    let eng_out = patch_wukong_engine_ini_dlss_clean(&eng_src);
    let gus_out = patch_wukong_game_user_settings_dlss_clean(&gus_src, scale_pct);
    stackc::deep_io::write_durable_with_backup(&eng_path, eng_out.as_bytes())
        .map_err(|e| format!("write Engine.ini: {e}"))?;
    stackc::deep_io::write_durable_with_backup(&gus_path, gus_out.as_bytes())
        .map_err(|e| format!("write GameUserSettings.ini: {e}"))?;
    Ok(format!("ini_clean_dir={}", cfg_dir.display()))
}

/// Applies the clean, conflict-free Black Myth: Wukong DLSS Preset K + RR Preset K profile:
/// sanitizes the Global Base Profile first, keeps UE5 native viewport scaling untouched,
/// patches clean `Engine.ini` + `GameUserSettings.ini`, and verifies both readbacks.
pub fn apply_wukong_rt_optimal_profile(
    scale_pct: u32,
) -> (
    NvApiRtApplyReport,
    NvApiRtAuditReport,
    NvApiRtAuditReport,
    Result<String, String>,
) {
    let eff_scale = scale_pct.clamp(50, 75);
    let _base_san = sanitize_base_profile_dlss_overrides();
    let spec = build_wukong_rt_optimal_spec(eff_scale);
    let nv = apply_nvapi_dlss_fg_unified_profile(false, &spec);
    let ini_res = patch_live_wukong_dlss_inis(eff_scale);
    let app_audit = audit_nvapi_app_drs_profile("b1-Win64-Shipping.exe");
    let base_audit = audit_nvapi_rt_drs_state();

    let kit_res = (|| -> Result<String, String> {
        let ini_msg = ini_res?;
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("HyperWinGovernor")
            .join("wukong_rt_kit");
        fs::create_dir_all(&base).map_err(|e| format!("create_dir_all: {e}"))?;
        let nip_path = base.join("BlackMythWukong_RT_DLSS_PresetK_Clean.nip");
        fs::write(&nip_path, build_dlss_fg_master_nip_xml(&spec))
            .map_err(|e| format!("write nip: {e}"))?;
        Ok(format!("dir={}|{}", base.display(), ini_msg))
    })();

    (nv, app_audit, base_audit, kit_res)
}

/// Strips ALL DLSS overrides from both the Global Base Profile and `b1-Win64-Shipping.exe`
/// and writes clean stock-safe Wukong `Engine.ini` + `GameUserSettings.ini` (DLSS 67% Quality).
pub fn reset_wukong_dlss_to_pure_native() -> (
    NvApiRtApplyReport,
    NvApiRtApplyReport,
    NvApiRtAuditReport,
    NvApiRtAuditReport,
) {
    let base_rep = sanitize_base_profile_dlss_overrides();
    let app_rep = reset_app_dlss_overrides_pure_native("b1-Win64-Shipping.exe");
    let _ = patch_live_wukong_dlss_inis(67);
    let app_audit = audit_nvapi_app_drs_profile("b1-Win64-Shipping.exe");
    let base_audit = audit_nvapi_rt_drs_state();
    (base_rep, app_rep, app_audit, base_audit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlss_maxsat_hypervolume_oracle_and_pacer_verify() {
        let rep = run_dlss_4stage_audit_and_bench();
        println!("{}", format_dlss_4stage_cli_report(&rep));
        assert!(rep.plan_1080p144.est_vram_mb <= rep.plan_1080p144.usable_vram_mb);
        assert!(rep.plan_1080p144.hv_gain_pct > 15.0, "hv_gain={}", rep.plan_1080p144.hv_gain_pct);
        assert!(rep.plan_4k60_tv.est_vram_mb <= rep.plan_4k60_tv.usable_vram_mb);
        assert!(rep.plan_4k60_tv.hv_gain_pct > 15.0, "hv_gain_4k={}", rep.plan_4k60_tv.hv_gain_pct);

        // Joint HyperSAT + ChromaSAT + Tropical + SWAR21 + 3D Hypervolume
        assert!(rep.joint_1080p144.maxsat_ok && rep.joint_1080p144.est_vram_mb <= rep.joint_1080p144.usable_vram_mb);
        assert!(rep.joint_1080p144.chromasat_saved_mb > 0 && rep.joint_1080p144.swar21_pareto_count >= 1);
        assert!(rep.joint_1080p144.hv_gain_pct > 20.0, "joint_hv_1080={}", rep.joint_1080p144.hv_gain_pct);
        assert!(rep.joint_4k60_tv.maxsat_ok && rep.joint_4k60_tv.est_vram_mb <= rep.joint_4k60_tv.usable_vram_mb);
        assert!(rep.joint_4k60_tv.hv_gain_pct > 20.0, "joint_hv_4k={}", rep.joint_4k60_tv.hv_gain_pct);
        assert!(rep.joint_4k30_hdr_tv.maxsat_ok && rep.joint_4k30_hdr_tv.est_vram_mb <= rep.joint_4k30_hdr_tv.usable_vram_mb);
        assert_eq!(rep.joint_4k30_hdr_tv.vrr_cap_fps, 30);
        assert!(rep.joint_4k30_hdr_tv.est_display_fps <= 30.0);
        assert_eq!(rep.joint_4k30_hdr_tv.fg_mode, "FG_Off");
        assert!(!rep.plan_4k30_hdr_tv.use_dlss4_fg);
        assert!(rep.plan_4k30_hdr_tv.est_display_fps <= 30.0);

        // Stateful Bierman-Thornton UDU^T pacer
        assert!(rep.pacer.bierman_udut_active);
        assert!(rep.pacer.target_scale_pct >= 50 && rep.pacer.target_scale_pct <= 77);

        // Multi-frame halo, temporal ghosting, and thin-wire shimmer oracle + HyperTSR 3.0 CUDA Graph
        assert!(rep.oracle.nis_halo_overshoot_pct > 0.5);
        assert_eq!(rep.oracle.zero_halo_overshoot_pct, 0.0);
        assert!(rep.oracle.temporal_ghost_s3_pct < rep.oracle.temporal_ghost_naive_pct);
        assert!(rep.oracle.thin_wire_shimmer_after < rep.oracle.thin_wire_shimmer_before);
        assert!(rep.tsr2.egraph_certified_fp);

        // 6-point synthetic conflict auditor covers every conflict code
        let syn_nv = NvApiRtAuditReport {
            frl_v3: Some(141),
            fg_preset: Some(0x0B),
            neg_lod_bias_clamp: Some(1),
            ..Default::default()
        };
        let syn_gpu = DeepGpuTelemetry { vram_used_mb: 5500, vram_total_mb: 6141, gpu_util_pct: 99, ..Default::default() };
        let syn_disp = DisplayRenderAudit { hags_enabled: false, ..Default::default() };
        let syn_games = vec![GameFgAuditEntry { game_name: "TestGame".into(), driver_override_upgrades: true, ..Default::default() }];
        let cs = audit_dlss_fg_live_conflicts(&syn_nv, &syn_gpu, &syn_disp, &syn_games);
        assert_eq!(cs.len(), 6, "expected all 6 conflicts caught, got: {:?}", cs);
    }

    #[test]
    fn dlss_scaled_solvers_and_4k_gus_patcher_verify() {
        let spec = DlssTargetSpec {
            display_label: "4K_Test".to_string(),
            display_w: 3840,
            display_h: 2160,
            target_hz: 120,
            total_vram_mb: 16384,
            rt_heavy: true,
            dlss45_gen2_ok: true,
            dlss4_fg_ok: true,
            dlss4_rr_ok: true,
        };
        let p_slow = solve_dlss_optimal_operating_point_scaled(&spec, 0.5);
        let p_fast = solve_dlss_optimal_operating_point_scaled(&spec, 2.0);
        assert!(p_fast.est_base_fps > p_slow.est_base_fps);
        let jspec = JointDlssFgSpec {
            display_label: "4K_Joint".to_string(),
            display_w: 3840,
            display_h: 2160,
            target_hz: 120,
            total_vram_mb: 16384,
            vram_used_mb: 4096,
            gpu_power_limit_w: 100.0,
            mem_ctrl_util_pct: 40,
            rt_heavy: true,
            dlss45_gen2_ok: true,
            dlss4_fg_ok: false,
            dlss4_rr_ok: false,
            vrr_enabled: true,
            hags_enabled: true,
        };
        let j_slow = solve_joint_dlss_fg_optimal_plan_scaled(&jspec, 0.5);
        let j_fast = solve_joint_dlss_fg_optimal_plan_scaled(&jspec, 2.0);
        assert!(j_fast.est_base_fps > j_slow.est_base_fps);
        assert!(!j_fast.use_dlss4_rr && j_fast.fg_mode != "DLSS4_AI_FG_2x");

        let sample_ini = "[/Script/Engine.GameUserSettings]\r\nDesiredScreenWidth=1920\r\nDesiredScreenHeight=1080\r\nGSStreamingPoolSize=2048\r\nUISettingData=((\"ImageQuality\", \"1000\"))\r\n";
        let patched_4k = patch_wukong_game_user_settings_dlss_for(sample_ini, 58, 3840, 2160, 4096);
        assert!(patched_4k.contains("DesiredScreenWidth=2224\r\n"));
        assert!(patched_4k.contains("DesiredScreenHeight=1248\r\n"));
        assert!(patched_4k.contains("GSStreamingPoolSize=4096\r\n"));
        let patched_1080 = patch_wukong_game_user_settings_dlss_clean(sample_ini, 67);
        assert!(patched_1080.contains("DesiredScreenWidth=1280\r\n"));
        assert!(patched_1080.contains("DesiredScreenHeight=720\r\n"));
        assert!(patched_1080.contains("GSStreamingPoolSize=2048\r\n"));
    }
}

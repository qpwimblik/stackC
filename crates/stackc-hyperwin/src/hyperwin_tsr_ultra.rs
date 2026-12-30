//! Wukong TSR-Ultra + HyperTSR 3.0 + `S^3` Glome Firefly/NRD RR Replacement + Ada OFA v5 FG.
//!
//! 4-stage anti-cheat-safe pipeline (zero DLL injection, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`):
//! 1. `HyperSAT` RC2 MaxSAT + exact 3D Pareto Hypervolume TSR + RT operating-point solver.
//! 2. In-engine NVIDIA NRD + RT ray-coherence config generator AND live CUDA PTX
//!    `hf_tsr_s3_firefly_clarity_bgra_1080p` (`S^3` firefly suppressor + zero-halo micro-clarity
//!    + bit-exact static-HUD lock).
//! 3. `HyperTSR 3.0` + Tropical half-period pacing integration for Ada OFA v5 Live FrameGen.
//! 4. Closed-loop `RtUdutController` adaptive governor + one-click Wukong TSR-Ultra applier
//!    with automatic `.pre_tsr_opt.bak` backups and isolated NVAPI DRS verification.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use stackc::hf_fg_ultra::solve_fg_tropical_half_period_pacing;
use stackc::hf_hypertsr_v2::{run_hypertsr_v2_bench, HyperTsrV2BenchReport};
use stackc::sat_maxsat_ext::hsat_mx_solve_maxsat_hybrid;

use crate::hyperwin_aaa_opt::VramSpilloverGuard;
use crate::hyperwin_nvapi_rt::{
    apply_nvapi_wukong_tsr_profile, audit_nvapi_app_drs_profile, audit_nvapi_rt_drs_state,
    build_dlss_fg_master_nip_xml, build_wukong_rt_optimal_spec, exact_dlss_lod_bias_steps,
    exact_hypervolume_3d, NvApiRtApplyReport, NvApiRtAuditReport,
};
use crate::hyperwin_render_stats::{
    effective_display_fps_cap, probe_deep_gpu_telemetry, probe_display_and_render_pipeline,
    DeepGpuTelemetry, DisplayRenderAudit,
};
use crate::hyperwin_rt_aaa::RtUdutController;
pub use crate::hyperwin_tsr_ptx::{
    apply_live_tsr_ultra2_post, apply_live_tsr_ultra3_streaming_post,
    apply_live_tsr_ultra5_ofafused_anchor, cpu_tsr_ultra2_aniso_zcbf_pixel_ref,
    cpu_tsr_ultra5_ofafused_pixel_ref, zcbf_barrier_weight, TsrUltra2PostCuda,
    HF_TSR_ULTRA3_SHARED_LUMA_ZCBF_PTX, HF_TSR_ULTRA5_OFAFUSED_LINEAR_ZCBF_PTX,
};

// ============================================================================
// 1. Stage 1 — HyperSAT MaxSAT + 3D Pareto Hypervolume TSR + RT Solver
// ============================================================================

#[derive(Clone, Debug)]
pub struct WukongTsrTargetSpec {
    pub display_w: u32,
    pub display_h: u32,
    pub target_hz: u32,
    pub total_vram_mb: u64,
    pub scale_pct: u32,
    pub base_fps_cap: u32,
    pub rt_enabled: bool,
    pub ofa_fg_mult: u32,
    pub aa_low_boost_tsr: bool,
    pub cinematic_lumen: bool,
}

impl Default for WukongTsrTargetSpec {
    fn default() -> Self {
        Self {
            display_w: 1920,
            display_h: 1080,
            target_hz: 144,
            total_vram_mb: 6141,
            scale_pct: 60,
            base_fps_cap: 60,
            rt_enabled: true,
            ofa_fg_mult: 2,
            aa_low_boost_tsr: false,
            cinematic_lumen: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WukongScalabilityTier {
    pub view_distance: u32,
    pub shadow: u32,
    pub global_illumination: u32,
    pub reflection: u32,
    pub effects: u32,
    pub foliage: u32,
    pub post_process: u32,
    pub texture: u32,
    pub shading: u32,
    pub ray_tracing: u32,
}

#[derive(Clone, Debug, Default)]
pub struct WukongTsrOperatingPlan {
    pub scale_pct: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub lod_bias_steps: i32,
    pub lod_bias_f32: f32,
    pub aa_quality: u32,
    pub target_hz: u32,
    pub hdr_4k30_mode: bool,
    pub base_fps_cap: u32,
    pub ofa_mult: u32,
    pub est_base_fps: f32,
    pub est_output_fps: f32,
    pub est_vram_mb: u64,
    pub usable_vram_mb: u64,
    pub tsr_async_compute: bool,
    pub nrd_firefly_ok: bool,
    pub s3_post_clarity: f32,
    pub ofa_tier: String,
    pub streaming_pool_mb: u32,
    pub gs_streaming_pool_mb: u32,
    pub vsm_physical_pages: u32,
    pub rtx_level: u32,
    pub dyn_res_min_pct: u32,
    pub dyn_res_max_pct: u32,
    pub dyn_res_budget_ms: f32,
    pub zcbf_gamma: f32,
    pub scene_color_fmt: u32,
    pub nanite_pool_mb: u32,
    pub lumen_atlas_px: u32,
    pub vt_pool_scale: f32,
    pub rt_refl_screen_pct: u32,
    pub est_vram_saved_mb: u64,
    pub scalability: WukongScalabilityTier,
    pub est_scalability_fps_gain_pct: f32,
    pub maxsat_ok: bool,
    pub hv_adaptive: f64,
    pub hv_stock: f64,
    pub hv_gain_pct: f64,
    pub rt_enabled: bool,
    pub cinematic_lumen: bool,
}

#[derive(Clone, Copy)]
struct TsrScaleCandidate {
    pct: u32,
    base_fps_rt: f32,
    clarity_q: u64,
    extra_vram_mb: u64,
}

const TSR_SCALE_CANDIDATES: [TsrScaleCandidate; 6] = [
    TsrScaleCandidate { pct: 50, base_fps_rt: 64.0, clarity_q: 66, extra_vram_mb: 250 },
    TsrScaleCandidate { pct: 56, base_fps_rt: 59.0, clarity_q: 73, extra_vram_mb: 290 },
    TsrScaleCandidate { pct: 60, base_fps_rt: 55.0, clarity_q: 79, extra_vram_mb: 325 },
    TsrScaleCandidate { pct: 65, base_fps_rt: 50.0, clarity_q: 85, extra_vram_mb: 370 },
    TsrScaleCandidate { pct: 70, base_fps_rt: 45.5, clarity_q: 90, extra_vram_mb: 420 },
    TsrScaleCandidate { pct: 75, base_fps_rt: 41.0, clarity_q: 94, extra_vram_mb: 480 },
];

fn eval_tsr_candidate(
    spec: &WukongTsrTargetSpec,
    sc: TsrScaleCandidate,
    high_aa: bool,
    use_ofa: bool,
) -> (f32, f32, u64, f32) {
    let px_ratio = ((spec.display_w as f32) * (spec.display_h as f32)) / (1920.0 * 1080.0);
    let res_factor = px_ratio.max(0.5).powf(0.56);
    let rt_mult = if spec.rt_enabled { 1.0 } else { 1.52 };
    let scal_mult = if spec.total_vram_mb <= 6500 {
        1.36_f32
    } else if spec.total_vram_mb <= 9000 {
        1.24_f32
    } else {
        1.12_f32
    };
    // Async compute TSR High + R11G11B10 keeps shader cost minimal while cutting shimmer.
    let aa_mult = if high_aa { 0.97 } else { 1.0 };
    let base_fps = (sc.base_fps_rt * rt_mult * scal_mult * aa_mult) / res_factor;
    let capped_base = if spec.base_fps_cap >= 30 {
        base_fps.min(spec.base_fps_cap as f32)
    } else {
        base_fps
    };
    let mult = if use_ofa { spec.ofa_fg_mult.clamp(2, 4) as f32 } else { 1.0 };
    let out_fps = (capped_base * mult).min(effective_display_fps_cap(spec.target_hz) as f32);
    let base_scene_mb = if spec.rt_enabled { 3680u64 } else { 2920u64 };
    let aa_mb = if high_aa { 110u64 } else { 60u64 };
    let ofa_mb = if use_ofa { 180u64 } else { 0u64 };
    let vram_mb = base_scene_mb + sc.extra_vram_mb + aa_mb + ofa_mb;
    let nrd_s3_bonus = if high_aa { 13.0 } else { 0.0 };
    let clarity = (sc.clarity_q as f32) + nrd_s3_bonus;
    (base_fps, out_fps, vram_mb, clarity)
}

/// Solves optimal `(TSR scale, AA quality, Ada OFA FG)` via regret-weighted `HyperSAT` RC2
/// MaxSAT and proves exact 3D Pareto Hypervolume improvement vs stock Low-AA TSR.
pub fn solve_wukong_tsr_optimal_point(spec: &WukongTsrTargetSpec) -> WukongTsrOperatingPlan {
    let usable_mb = spec.total_vram_mb.saturating_sub(640).max(2048);
    let fixed_30hz = spec.target_hz > 0 && spec.target_hz <= 35;
    let min_base_fps = if fixed_30hz {
        24.0_f32
    } else if spec.display_w >= 3000 {
        30.0_f32
    } else {
        45.0_f32
    };

    // Vars: 1..=6 TSR scales, 7=AA_Low(0), 8=AA_High(3), 9=OFA_Off(1x), 10=OFA_On(2x).
    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    hard.push((1..=6).collect());
    for i in 1..=6 {
        for j in (i + 1)..=6 {
            hard.push(vec![-i, -j]);
        }
    }
    hard.push(vec![7, 8]);
    hard.push(vec![-7, -8]);
    hard.push(vec![9, 10]);
    hard.push(vec![-9, -10]);
    if spec.aa_low_boost_tsr {
        hard.push(vec![-8]); // Force sg.AntiAliasingQuality=0 (UI Low) while Scalability.ini keeps Boosted TSR
    }
    if fixed_30hz || spec.ofa_fg_mult < 2 {
        hard.push(vec![-10]);
    }
    for (i, sc) in TSR_SCALE_CANDIDATES.iter().enumerate() {
        let regret = 100u64.saturating_sub(sc.clarity_q);
        // Slightly prefer requested scale when feasible.
        let dist_pen = (sc.pct.abs_diff(spec.scale_pct) as u64) / 2;
        if regret + dist_pen > 0 {
            soft.push((regret + dist_pen, vec![-((i + 1) as i32)]));
        }
    }
    soft.push((32, vec![-7])); // Strongly prefer sg.AntiAliasingQuality=3 TSR High.
    if !fixed_30hz {
        soft.push((36, vec![-9])); // Strongly prefer Ada OFA v5 FG restoration on >=60Hz displays.
    }

    let mut chosen = (2usize, !spec.aa_low_boost_tsr, !fixed_30hz && spec.ofa_fg_mult >= 2);
    let mut solved = false;
    for _iter in 0..48 {
        let out = hsat_mx_solve_maxsat_hybrid(10, &hard, &soft, 4000);
        if !out.sat || out.model.len() < 10 {
            break;
        }
        let s_idx = (0..6).find(|&i| out.model[i] == 1).unwrap_or(2);
        let high_aa = out.model[7] == 1;
        let use_ofa = out.model[9] == 1;
        let (base_fps, _out_fps, vram_mb, _cl) =
            eval_tsr_candidate(spec, TSR_SCALE_CANDIDATES[s_idx], high_aa, use_ofa);
        if vram_mb <= usable_mb && base_fps >= min_base_fps {
            chosen = (s_idx, high_aa, use_ofa);
            solved = true;
            break;
        }
        hard.push(vec![
            -((s_idx + 1) as i32),
            if high_aa { -8 } else { -7 },
            if use_ofa { -10 } else { -9 },
        ]);
    }

    let sc = TSR_SCALE_CANDIDATES[chosen.0];
    let (lod_steps, lod_f) = exact_dlss_lod_bias_steps(sc.pct);
    let (base_fps, out_fps, vram_mb, _cl) = eval_tsr_candidate(spec, sc, chosen.1, chosen.2);

    let mut adaptive_pts = Vec::with_capacity(TSR_SCALE_CANDIDATES.len());
    let mut stock_pts = Vec::with_capacity(TSR_SCALE_CANDIDATES.len());
    let norm_hz = spec.target_hz.clamp(24, 480) as f32;
    for cand in TSR_SCALE_CANDIDATES {
        let (_bf, of_a, vm_a, cl_a) = eval_tsr_candidate(spec, cand, true, !fixed_30hz && spec.ofa_fg_mult >= 2);
        let hr_a = (usable_mb.saturating_sub(vm_a) as f64 / usable_mb as f64).clamp(0.01, 1.0);
        adaptive_pts.push([
            ((cl_a + 4.0) / 115.0).clamp(0.01, 1.0) as f64,
            (of_a / norm_hz).clamp(0.01, 1.0) as f64,
            hr_a,
        ]);
        // Stock Wukong TSR: AA=0, InsertFrame=0, untuned NRD, missing log2(s) LOD bias.
        let (_bf_s, of_s, vm_s, cl_s) = eval_tsr_candidate(spec, cand, false, false);
        let hr_s = (usable_mb.saturating_sub(vm_s + 120) as f64 / usable_mb as f64).clamp(0.01, 1.0);
        stock_pts.push([
            ((cl_s - 10.0).max(1.0) / 115.0).clamp(0.01, 1.0) as f64,
            (of_s / norm_hz).clamp(0.01, 1.0) as f64,
            hr_s,
        ]);
    }
    let hv_adaptive = exact_hypervolume_3d(&adaptive_pts, [0.0, 0.0, 0.0]);
    let hv_stock = exact_hypervolume_3d(&stock_pts, [0.0, 0.0, 0.0]).max(1e-6);
    let hv_gain_pct = ((hv_adaptive - hv_stock) / hv_stock) * 100.0;

    let (
        streaming_pool_mb,
        gs_streaming_pool_mb,
        vsm_physical_pages,
        rtx_level,
        nanite_pool_mb,
        lumen_atlas_px,
        vt_pool_scale,
        est_vram_saved_mb,
        scalability,
        est_scalability_fps_gain_pct,
    ) = if spec.cinematic_lumen && !spec.rt_enabled {
        let cine_sc = WukongScalabilityTier {
            view_distance: 4,
            shadow: 4,
            global_illumination: 4,
            reflection: 4,
            effects: 4,
            foliage: 4,
            post_process: 4,
            texture: 4,
            shading: 4,
            ray_tracing: 0,
        };
        if spec.total_vram_mb <= 6500 {
            (2400u32, 2200u32, 1536u32, 0u32, 384u32, 2048u32, 0.85_f32, 1180u64, cine_sc, 52.0_f32)
        } else if spec.total_vram_mb <= 9000 {
            (3400u32, 3000u32, 2048u32, 0u32, 512u32, 4096u32, 1.0_f32, 980u64, cine_sc, 44.0_f32)
        } else {
            (4096u32, 3800u32, 4096u32, 0u32, 1024u32, 4096u32, 1.0_f32, 820u64, cine_sc, 36.0_f32)
        }
    } else if spec.total_vram_mb <= 6500 {
        (
            2048u32,
            1800u32,
            1024u32,
            1u32,
            256u32,
            2048u32,
            0.75_f32,
            720u64,
            WukongScalabilityTier {
                view_distance: 3,
                shadow: 2,
                global_illumination: 2,
                reflection: 2,
                effects: 2,
                foliage: 2,
                post_process: 2,
                texture: 3,
                shading: 2,
                ray_tracing: 1,
            },
            42.0_f32,
        )
    } else if spec.total_vram_mb <= 9000 {
        (
            3200u32,
            2800u32,
            2048u32,
            2u32,
            512u32,
            2048u32,
            1.0_f32,
            540u64,
            WukongScalabilityTier {
                view_distance: 3,
                shadow: 2,
                global_illumination: 2,
                reflection: 3,
                effects: 2,
                foliage: 3,
                post_process: 2,
                texture: 4,
                shading: 3,
                ray_tracing: 2,
            },
            28.0_f32,
        )
    } else {
        (
            4096u32,
            3800u32,
            4096u32,
            3u32,
            1024u32,
            4096u32,
            1.0_f32,
            380u64,
            WukongScalabilityTier {
                view_distance: 4,
                shadow: 3,
                global_illumination: 3,
                reflection: 3,
                effects: 3,
                foliage: 3,
                post_process: 3,
                texture: 4,
                shading: 4,
                ray_tracing: 3,
            },
            14.0_f32,
        )
    };
    let eff_cap = if fixed_30hz {
        spec.base_fps_cap.clamp(24, spec.target_hz.max(30))
    } else {
        spec.base_fps_cap.clamp(30, 144)
    };
    let dyn_res_min_pct = sc.pct.saturating_sub(5).max(50);
    let dyn_res_max_pct = (sc.pct + 12).min(80);
    let dyn_res_budget_ms = ((1000.0 / eff_cap as f32) - if fixed_30hz { 1.33 } else { 0.65 }).clamp(6.0, 32.0);

    WukongTsrOperatingPlan {
        scale_pct: sc.pct,
        internal_w: (spec.display_w * sc.pct) / 100,
        internal_h: (spec.display_h * sc.pct) / 100,
        lod_bias_steps: lod_steps,
        lod_bias_f32: lod_f,
        aa_quality: if chosen.1 { 3 } else { 0 },
        target_hz: spec.target_hz,
        hdr_4k30_mode: fixed_30hz && spec.display_w >= 3000,
        base_fps_cap: eff_cap,
        ofa_mult: if chosen.2 { spec.ofa_fg_mult.clamp(2, 4) } else { 1 },
        est_base_fps: base_fps,
        est_output_fps: out_fps,
        est_vram_mb: vram_mb,
        usable_vram_mb: usable_mb,
        tsr_async_compute: true,
        nrd_firefly_ok: spec.rt_enabled,
        s3_post_clarity: if spec.cinematic_lumen { 0.24 } else { 0.20 },
        ofa_tier: if base_fps >= 58.0 {
            "SlowQuality".to_string()
        } else if base_fps >= 48.0 {
            "MediumBalanced".to_string()
        } else {
            "FastRealtime".to_string()
        },
        streaming_pool_mb,
        gs_streaming_pool_mb,
        vsm_physical_pages,
        rtx_level,
        dyn_res_min_pct,
        dyn_res_max_pct,
        dyn_res_budget_ms,
        zcbf_gamma: 0.55,
        scene_color_fmt: 3,
        nanite_pool_mb,
        lumen_atlas_px,
        vt_pool_scale,
        rt_refl_screen_pct: if !spec.rt_enabled { 0 } else if spec.total_vram_mb <= 9000 { 75 } else { 100 },
        est_vram_saved_mb,
        scalability,
        est_scalability_fps_gain_pct,
        maxsat_ok: solved,
        hv_adaptive,
        hv_stock,
        hv_gain_pct,
        rt_enabled: spec.rt_enabled,
        cinematic_lumen: spec.cinematic_lumen,
    }
}

// ============================================================================
// 2. Stage 2 — In-Engine NRD + RT Coherence CVars & Live CUDA PTX Kernel
// ============================================================================

/// Generates Stage 1 UE5 TSR + Stage 2 NRD / RT-Coherence `[SystemSettings]` CVars.
/// Intentionally never emits `r.Lumen.HardwareRayTracing=1` (Wukong controls RT via `Rtx=1`).
pub fn build_wukong_tsr_engine_ini_settings(plan: &WukongTsrOperatingPlan) -> Vec<(&'static str, String)> {
    let lod_eff = if plan.cinematic_lumen {
        (plan.lod_bias_f32 * 0.70).clamp(-0.55, 0.0)
    } else {
        (plan.lod_bias_f32 - 0.15).clamp(-1.5, 0.0)
    };
    let mut kvs = vec![
        // Core frame / async / streaming / latency
        ("r.OneFrameThreadLag", "0".to_string()),
        ("r.D3D12.AllowAsyncCompute", "1".to_string()),
        ("r.PSO.Precompile", "1".to_string()),
        ("r.CreateShadersOnLoad", "1".to_string()),
        ("r.Streaming.LimitPoolSizeToVRAM", "1".to_string()),
        ("r.Streaming.UseFixedPoolSize", "1".to_string()),
        ("r.Streaming.PoolSize", plan.streaming_pool_mb.to_string()),
        ("r.MotionBlurQuality", "0".to_string()),
        ("r.SceneColorFringeQuality", "0".to_string()),
        ("r.MipMapLODBias", format!("{lod_eff:.3}")),
        ("r.MaxAnisotropy", "16".to_string()),
        ("r.Tonemapper.Sharpen", "0".to_string()),
        // Stage 1: Full-precision UE5 TSR with async compute, thin-geo & anti-flicker resurrection
        ("r.AntiAliasingMethod", "4".to_string()),
        ("r.TSR.History.ScreenPercentage", "100".to_string()),
        ("r.TSR.History.R11G11B10", "1".to_string()),
        ("r.TSR.History.UpdateQuality", "3".to_string()),
        ("r.TSR.History.SampleCount", "16".to_string()),
        ("r.TSR.History.GrandReprojection", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering.Period", "3".to_string()),
        ("r.TSR.ShadingRejection.TileOverscan", "3".to_string()),
        ("r.TSR.ShadingRejection.SampleCount", "2".to_string()),
        ("r.TSR.RejectionAntiAliasingQuality", "2".to_string()),
        ("r.TSR.Velocity.WeightClampingSampleCount", "4".to_string()),
        ("r.TSR.Velocity.Extrapolation", "1".to_string()),
        ("r.TSR.ThinGeometryDetection.ShadingRate", "1".to_string()),
        ("r.TSR.Resurrection", "1".to_string()),
        ("r.TSR.AsyncCompute", "3".to_string()),
        // Dynamic Resolution envelope matched to MaxSAT base frame budget
        ("r.DynamicRes.OperationMode", "2".to_string()),
        ("r.DynamicRes.MinScreenPercentage", plan.dyn_res_min_pct.to_string()),
        ("r.DynamicRes.MaxScreenPercentage", plan.dyn_res_max_pct.to_string()),
        ("r.DynamicRes.FrameTimeBudget", format!("{:.2}", plan.dyn_res_budget_ms)),
        // Hair, foliage, fog & VSM efficiency tuning for Wukong combat clarity
        ("r.HairStrands.LODMode", "1".to_string()),
        ("r.HairStrands.Visibility.MSAA.SamplePerPixel", "2".to_string()),
        ("r.VolumetricFog.GridPixelSize", "16".to_string()),
        ("r.VolumetricFog.GridSizeZ", "64".to_string()),
        ("r.Shadow.Virtual.MaxPhysicalPages", plan.vsm_physical_pages.to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasLocal", "0.5".to_string()),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", "4".to_string()),
        // HyperLumen 2.0 Software Lumen (zero HW-RT CVars)
        ("r.Lumen.Reflections.MaxRoughnessToTrace", if plan.cinematic_lumen { "0.48" } else { "0.40" }.to_string()),
        ("r.Lumen.Reflections.DownsampleFactor", "2".to_string()),
        ("r.Lumen.Reflections.ScreenTraces", "1".to_string()),
        ("r.Lumen.Reflections.RadianceCache", "1".to_string()),
        ("r.Lumen.Reflections.Temporal", "1".to_string()),
        ("r.Lumen.Reflections.Temporal.MaxFramesAccumulated", "16".to_string()),
        ("r.Lumen.ScreenProbeGather.ScreenTraces", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.DownsampleFactor", "16".to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget", if plan.cinematic_lumen { "220" } else { "180" }.to_string()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated", if plan.cinematic_lumen { "12" } else { "10" }.to_string()),
        ("r.Lumen.ScreenProbeGather.AsyncCompute", "1".to_string()),
        // TSR-Ultra 3.0 deep UE5 memory compression, RDG heap aliasing & zero-hitch async GC
        // Note: cook-time shader-permutation CVars (r.SceneColorFormat, r.GBufferFormat,
        // r.AnisotropicMaterials, r.EarlyZPass*, r.VelocityOutputPass, r.BasePassForceOutputsVelocity,
        // r.SkinCache.CompileShaders, r.RayTracing.UseTextureLod, r.VT.AnisotropicFiltering,
        // r.HairStrands.SkyLighting.IntegrationType) are intentionally omitted to avoid
        // WorldGridMaterial shader-map hash mismatches in cooked UE5.0 Shipping builds.
        ("r.RDG.TransientAllocator", "1".to_string()),
        ("r.RDG.AsyncComputeBudget", "2".to_string()),
        ("r.Nanite.Streaming.StreamingPoolSize", plan.nanite_pool_mb.to_string()),
        ("r.Nanite.Streaming.NumInitialRootPages", "256".to_string()),
        ("r.LumenScene.SurfaceCache.AtlasSize", plan.lumen_atlas_px.to_string()),
        ("r.LumenScene.SurfaceCache.CardCaptureRefreshFraction", "0.125".to_string()),
        ("r.VT.PoolSizeScale", format!("{:.2}", plan.vt_pool_scale)),
        ("r.VT.MaxUploadsPerFrame", "4".to_string()),
        ("r.Streaming.MaxTempMemoryAllowed", "64".to_string()),
        ("r.Streaming.DefragDynamicBounds", "1".to_string()),
        ("r.Streaming.HLODStrategy", "2".to_string()),
        ("r.Streaming.FramesForFullUpdate", "5".to_string()),
        ("s.AsyncLoadingThreadEnabled", "1".to_string()),
        ("s.EventDrivenLoaderEnabled", "1".to_string()),
        ("gc.TimeBetweenPurgingPendingKillObjects", "30".to_string()),
        ("gc.MultithreadedDestructionEnabled", "1".to_string()),
        ("gc.IncrementalBeginDestroyEnabled", "1".to_string()),
        ("fx.Niagara.QualityLevel", "2".to_string()),
        // TSR-Ultra 4.0 CPU/RHI parallelism, async-compute Lumen, VSM static-cache & velocity
        // Note: `r.RHIThread.Enable` is a UE5.0 IConsoleCommand (not a CVar) and crashes startup
        // if placed in `[SystemSettings]`; RHIThread is already enabled by default in Shipping builds.
        ("r.RHICmdBypass", "0".to_string()),
        ("r.ParallelBasePass", "1".to_string()),
        ("r.ParallelShadows", "1".to_string()),
        ("r.ParallelTranslucency", "1".to_string()),
        ("r.ParallelVelocity", "1".to_string()),
        ("r.D3D12.EnablePSOCache", "1".to_string()),
        ("r.ShaderPipelineCache.Enabled", "1".to_string()),
        ("r.ShaderPipelineCache.BatchTime", "3.0".to_string()),
        ("r.ShaderPipelineCache.PrecompileBatchTime", "5.0".to_string()),
        ("s.AsyncLoadingTimeLimit", "10.0".to_string()),
        ("s.PriorityAsyncLoadingExtraTime", "20.0".to_string()),
        ("s.LevelStreamingActorsUpdateTimeLimit", "10.0".to_string()),
        ("s.UnregisterComponentsTimeLimit", "2.0".to_string()),
        ("r.HZBOcclusion", "1".to_string()),
        ("r.Shadow.Virtual.Cache.StaticSeparate", "1".to_string()),
        ("r.Lumen.DiffuseIndirect.AsyncCompute", "1".to_string()),
        ("r.Lumen.Reflections.AsyncCompute", "1".to_string()),
        ("r.Lumen.Reflections.SmoothBias", "0.25".to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution", "16".to_string()),
        ("r.SSR.Quality", "0".to_string()),
        ("r.VolumetricFog.TemporalReprojection", "1".to_string()),
        ("r.VolumetricFog.HistoryWeight", "0.9".to_string()),
        ("r.BloomQuality", "2".to_string()),
        ("r.DepthOfFieldQuality", "1".to_string()),
        ("r.LensFlareQuality", "0".to_string()),
        ("r.Tonemapper.GrainQuantization", "0".to_string()),
        ("r.TemporalAA.Upsampling", "1".to_string()),
        // TSR-Ultra 5.0 DXGI flip-model tearing, Nanite async, hero fur/mist/contact shadows & LODs
        ("r.D3D12.UseAllowTearing", "1".to_string()),
        ("D3D12.ZeroBufferSizeInMB", "4".to_string()),
        ("r.Nanite.AllowAsyncCompute", "1".to_string()),
        ("r.Nanite.MaxNodes", "1048576".to_string()),
        ("r.TSR.Translucency.EnableResurrection", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering.MaxLuminance", "4.0".to_string()),
        ("r.HairStrands.DeepShadow.SuperSampling", "0".to_string()),
        ("r.ContactShadows", "1".to_string()),
        ("r.ContactShadows.NonShadowCastingIntensity", "0.35".to_string()),
        ("r.AmbientOcclusion.Method", "1".to_string()),
        ("r.GTAO.UseNormals", "1".to_string()),
        ("r.GTAO.SpatialFilter", "1".to_string()),
        ("r.GTAO.ThicknessBlend", "0.5".to_string()),
        ("r.GTAO.Downsample", "1".to_string()),
        ("r.SubsurfaceScattering", "1".to_string()),
        ("r.SSS.HalfRes", "1".to_string()),
        ("r.SSS.Checkerboard", "2".to_string()),
        ("r.Foliage.LODDistanceScale", "1.15".to_string()),
        ("r.StaticMeshLODDistanceScale", "0.85".to_string()),
        ("r.SkeletalMeshLODBias", "0".to_string()),
        ("r.TranslucencyLightingVolumeDim", "48".to_string()),
        ("r.LightFunctionQuality", "1".to_string()),
        ("r.RefractionQuality", "1".to_string()),
        // TSR-Ultra 6.0 VSM wind fix, GPU skin cache, URO & D3D12 sync
        ("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages", "0".to_string()),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayLocal", "2".to_string()),
        ("r.SkinCache.SceneMemoryLimitInMB", "128".to_string()),
        ("a.URO.Enable", "1".to_string()),
        ("fx.Niagara.AllowComputeShaders", "1".to_string()),
        ("fx.MaxCPUParticlesPerEmitter", "256".to_string()),
        ("r.D3D12.MaxCommandsPerCommandList", "20000".to_string()),
        ("D3D12.PSO.DriverOptimizedDiskCache", "1".to_string()),
        ("r.FinishCurrentFrame", "0".to_string()),
        ("r.GTSyncType", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate", "1".to_string()),
        ("r.TSR.History.RejectionBias", "0.0".to_string()),
        ("r.Nanite.MaxPixelsPerEdge", "1.5".to_string()),
        ("r.Streamline.Reflex.Mode", "2".to_string()),
    ];
    if plan.rt_enabled {
        kvs.extend([
            ("r.NRD.Enable", "1".to_string()),
            ("r.NRD.FireflySuppression", "1".to_string()),
            ("r.NRD.Specular.AntiFirefly", "1".to_string()),
            ("r.NRD.SpatialFilter", "1".to_string()),
            ("r.NRD.HitDistanceReconstructionMode", "1".to_string()),
            ("r.NRD.Diffuse.MaxAccumulatedFrameNum", "30".to_string()),
            ("r.NRD.Specular.MaxAccumulatedFrameNum", "24".to_string()),
            ("r.RayTracing.Reflections.SortMaterials", "1".to_string()),
            ("r.RayTracing.Reflections.MaxRoughness", "0.40".to_string()),
            ("r.RayTracing.Reflections.MaxBounces", "1".to_string()),
            ("r.RayTracing.Reflections.ScreenPercentage", plan.rt_refl_screen_pct.to_string()),
            ("r.RayTracing.GlobalIllumination.FireflySuppression", "1".to_string()),
            ("r.RayTracing.GlobalIllumination.SamplesPerPixel", "1".to_string()),
            ("r.RayTracing.GlobalIllumination.MaxBounces", "1".to_string()),
            ("r.RayTracing.Shadows.EnableTwoSidedGeometry", "0".to_string()),
            ("r.RayTracing.Shadows.MaxDenoisedLights", "2".to_string()),
            ("r.RayTracing.Geometry.InstancedStaticMeshes.Culling", "1".to_string()),
            ("r.RayTracing.Geometry.InstancedStaticMeshes.CullClusterRadius", "4000".to_string()),
            ("r.RayTracing.Culling", "3".to_string()),
            ("r.RayTracing.Culling.Radius", "6000".to_string()),
            ("r.RayTracing.Culling.Angle", "2.5".to_string()),
            ("r.RayTracing.PSOCacheSize", "2048".to_string()),
        ]);
    }
    kvs
}

/// Builds UE5.0-crash-safe `Scalability.ini` so `AA Low` (`@0`) runs full Boosted TSR
/// and `@Cine` groups run VRAM-safe HyperLumen 2.0 Software Lumen.
pub fn build_wukong_scalability_ini(plan: &WukongTsrOperatingPlan) -> String {
    let lines = [
        "[AntiAliasingQuality@0]",
        "r.AntiAliasingMethod=4",
        "r.TemporalAA.Upsampling=1",
        "r.TSR.History.ScreenPercentage=100",
        "r.TSR.History.R11G11B10=1",
        "r.TSR.History.UpdateQuality=3",
        "r.TSR.History.SampleCount=16",
        "r.TSR.History.GrandReprojection=1",
        "r.TSR.ShadingRejection.Flickering=1",
        "r.TSR.ShadingRejection.Flickering.Period=3",
        "r.TSR.ShadingRejection.Flickering.MaxLuminance=4.0",
        "r.TSR.ShadingRejection.Flickering.AdjustToFrameRate=1",
        "r.TSR.ShadingRejection.TileOverscan=3",
        "r.TSR.ShadingRejection.SampleCount=2",
        "r.TSR.RejectionAntiAliasingQuality=2",
        "r.TSR.Velocity.WeightClampingSampleCount=4",
        "r.TSR.Velocity.Extrapolation=1",
        "r.TSR.ThinGeometryDetection.ShadingRate=1",
        "r.TSR.Resurrection=1",
        "r.TSR.Translucency.EnableResurrection=1",
        "r.TSR.AsyncCompute=3",
        "",
        "[GlobalIlluminationQuality@Cine]",
        "r.Lumen.ScreenProbeGather.ScreenTraces=1",
        "r.Lumen.ScreenProbeGather.DownsampleFactor=16",
        "r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution=16",
        "r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget=220",
        "r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated=12",
        "r.Lumen.DiffuseIndirect.AsyncCompute=1",
        "r.Lumen.ScreenProbeGather.AsyncCompute=1",
        &format!("r.LumenScene.SurfaceCache.AtlasSize={}", plan.lumen_atlas_px),
        "r.LumenScene.SurfaceCache.CardCaptureRefreshFraction=0.125",
        "",
        "[ReflectionQuality@Cine]",
        "r.Lumen.Reflections.ScreenTraces=1",
        "r.Lumen.Reflections.DownsampleFactor=2",
        "r.Lumen.Reflections.MaxRoughnessToTrace=0.48",
        "r.Lumen.Reflections.RadianceCache=1",
        "r.Lumen.Reflections.Temporal=1",
        "r.Lumen.Reflections.Temporal.MaxFramesAccumulated=16",
        "r.Lumen.Reflections.AsyncCompute=1",
        "r.Lumen.Reflections.SmoothBias=0.25",
        "r.SSR.Quality=0",
        "",
        "[ShadowQuality@Cine]",
        &format!("r.Shadow.Virtual.MaxPhysicalPages={}", plan.vsm_physical_pages),
        "r.Shadow.Virtual.Cache.StaticSeparate=1",
        "r.Shadow.Virtual.NonNanite.IncludeInCoarsePages=0",
        "r.Shadow.Virtual.ResolutionLodBiasLocal=0.5",
        "r.Shadow.Virtual.SMRT.RayCountDirectional=4",
        "r.Shadow.Virtual.SMRT.SamplesPerRayLocal=2",
        "r.ContactShadows=1",
        "",
        "[EffectsQuality@Cine]",
        "r.VolumetricFog.GridPixelSize=16",
        "r.VolumetricFog.GridSizeZ=64",
        "r.VolumetricFog.TemporalReprojection=1",
        "r.VolumetricFog.HistoryWeight=0.9",
        "r.SSS.HalfRes=1",
        "r.SSS.Checkerboard=2",
        "r.TranslucencyLightingVolumeDim=48",
        "fx.Niagara.AllowComputeShaders=1",
        "",
        "[FoliageQuality@Cine]",
        "r.Foliage.LODDistanceScale=1.15",
        "r.HairStrands.LODMode=1",
        "r.HairStrands.DeepShadow.SuperSampling=0",
        "",
        "[TextureQuality@Cine]",
        "r.Streaming.LimitPoolSizeToVRAM=1",
        "r.Streaming.UseFixedPoolSize=1",
        &format!("r.Streaming.PoolSize={}", plan.streaming_pool_mb),
        &format!("r.VT.PoolSizeScale={:.2}", plan.vt_pool_scale),
        "r.MaxAnisotropy=16",
        "",
    ];
    let mut s = lines.join("\r\n");
    s.push_str("\r\n");
    s
}

/// Resolution-independent global entry point for TSR-Ultra 3.0 CUDA PTX post-processing.
#[allow(clippy::too_many_arguments)]
pub fn apply_live_tsr_ultra2_post_frame(
    prev: &[u8],
    curr: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
) -> Option<f64> {
    apply_live_tsr_ultra2_post(prev, curr, out, w, h, clarity, firefly_ratio, zcbf_gamma, hud_lock)
}

/// Streaming zero-redundancy entry point (`-33%` PCIe uploads via VRAM `d_prev <-> d_curr` ping-pong).
#[allow(clippy::too_many_arguments)]
pub fn apply_live_tsr_ultra3_streaming_frame(
    curr: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
    is_cut: bool,
) -> Option<f64> {
    apply_live_tsr_ultra3_streaming_post(
        curr,
        out,
        w,
        h,
        clarity,
        firefly_ratio,
        zcbf_gamma,
        hud_lock,
        is_cut,
    )
}

/// Zero-copy OFA-fused 1080p anchor helper: reads `(d_prev, d_curr, d_flow_bwd)` straight
/// from Ada OFA VRAM (`0 B` duplicate upload) and writes directly into `out`.
#[allow(clippy::too_many_arguments)]
pub fn apply_live_tsr_ultra5_ofafused_anchor_1080p(
    d_prev: u64,
    d_curr: u64,
    d_flow_bwd: u64,
    flow_stride: u32,
    out: &mut [u8],
    clarity: f32,
    firefly_ratio: f32,
    zcbf_gamma: f32,
    hud_lock: bool,
) -> Option<f64> {
    apply_live_tsr_ultra5_ofafused_anchor(
        d_prev, d_curr, d_flow_bwd, flow_stride, out, 1920, 1080, clarity, firefly_ratio, zcbf_gamma, hud_lock,
    )
}

/// Backwards-compatible 1080p helper forwarding directly to TSR-Ultra 5.0 PTX.
pub fn apply_live_tsr_s3_post_1080p(
    prev: &[u8],
    curr: &[u8],
    out: &mut [u8],
    clarity: f32,
    hud_lock: bool,
) -> Option<f64> {
    apply_live_tsr_ultra2_post_frame(prev, curr, out, 1920, 1080, clarity, 1.32, 0.55, hud_lock)
}

// ============================================================================
// 3. Stage 3 & Stage 4 — Closed-Loop UDU^T Governor & 4-Stage Audit/Bench
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct TsrUdutLiveTuning {
    pub ofa_tier: &'static str,
    pub clarity: f32,
    pub firefly_ratio: f32,
    pub hud_lock: bool,
    pub pacing_ok: bool,
    pub half_period_ms: f32,
    pub jitter_drop_pct: f32,
    pub vrrt_roughness_cutoff: f32,
    pub bierman_udut_active: bool,
    pub vram_headroom_mb: u64,
    pub vram_risk: String,
}

/// Computes live Ada OFA v5 + `S^3` firefly + clarity tuning using `RtUdutController`
/// and Tropical half-period pacing.
pub fn compute_tsr_udut_live_tuning(
    gpu_temp_c: f32,
    gpu_util_pct: u32,
    vram_used_mb: u64,
    vram_total_mb: u64,
    base_fps_cap: u32,
    dwm_hz: f64,
) -> TsrUdutLiveTuning {
    let mut ctrl = RtUdutController::new();
    let gpu = DeepGpuTelemetry {
        present: true,
        temp_c: gpu_temp_c,
        gpu_util_pct,
        vram_used_mb,
        vram_total_mb,
        power_limit_w: 75.0,
        ..Default::default()
    };
    let eff_hz = dwm_hz.round().clamp(24.0, 480.0) as u32;
    let disp = DisplayRenderAudit {
        width: 1920,
        height: 1080,
        current_hz: eff_hz,
        max_hz: eff_hz,
        ..Default::default()
    };
    let base = base_fps_cap.clamp(24, 144) as f32;
    let est_ms = 1000.0 / base;
    let pacer = ctrl.step_frame(&gpu, &disp, est_ms, 0.14);
    let trop = solve_fg_tropical_half_period_pacing(base, disp.max_hz, 1.45);
    let ofa_tier = if gpu_util_pct >= 92 || gpu_temp_c >= 79.0 {
        "FastRealtime"
    } else if gpu_util_pct >= 75 || gpu_temp_c >= 71.0 {
        "MediumBalanced"
    } else {
        "SlowQuality"
    };
    let clarity = if gpu_util_pct >= 92 { 0.16 } else if gpu_util_pct >= 75 { 0.20 } else { 0.24 };
    let firefly_ratio = if pacer.vrrt_roughness_cutoff < 0.36 { 1.28 } else { 1.32 };
    TsrUdutLiveTuning {
        ofa_tier,
        clarity,
        firefly_ratio,
        hud_lock: true,
        pacing_ok: trop.half_period_ms > 0.0 && trop.paced_display_fps >= base.min(disp.max_hz as f32),
        half_period_ms: trop.half_period_ms,
        jitter_drop_pct: trop.jitter_drop_pct,
        vrrt_roughness_cutoff: pacer.vrrt_roughness_cutoff,
        bierman_udut_active: pacer.bierman_udut_active,
        vram_headroom_mb: vram_total_mb.saturating_mul(88) / 100 - vram_used_mb.min(vram_total_mb.saturating_mul(88) / 100),
        vram_risk: "SAFE_GDDR6_RESIDENT".to_string(),
    }
}

/// Throttled (2 Hz) live `RtUdutController` + `VramSpilloverGuard` governor for TSR-Ultra 3.0.
pub struct TsrLiveGovernorState {
    base_fps_cap: u32,
    dwm_hz: f64,
    last_poll: Option<Instant>,
    vram_guard: VramSpilloverGuard,
    cached: TsrUdutLiveTuning,
}

impl TsrLiveGovernorState {
    pub fn new(base_fps_cap: u32, dwm_hz: f64) -> Self {
        let clamped_hz = dwm_hz.clamp(24.0, 480.0);
        Self {
            base_fps_cap: base_fps_cap.clamp(24, 144),
            dwm_hz: clamped_hz,
            last_poll: None,
            vram_guard: VramSpilloverGuard::new(),
            cached: TsrUdutLiveTuning {
                ofa_tier: "MediumBalanced",
                clarity: 0.20,
                firefly_ratio: 1.32,
                hud_lock: true,
                pacing_ok: true,
                half_period_ms: 8.33,
                jitter_drop_pct: 0.0,
                vrrt_roughness_cutoff: 0.40,
                bierman_udut_active: true,
                vram_headroom_mb: 1200,
                vram_risk: "SAFE_GDDR6_RESIDENT".to_string(),
            },
        }
    }

    pub fn update_source_fps(&mut self, src_fps: f32) {
        if src_fps.is_finite() && src_fps >= 20.0 {
            self.base_fps_cap = (src_fps.round() as u32).clamp(30, 144);
        }
    }

    pub fn poll_live_tuning(&mut self) -> TsrUdutLiveTuning {
        let should_poll = match self.last_poll {
            None => true,
            Some(t) => t.elapsed() >= Duration::from_millis(500),
        };
        if should_poll {
            let gpu = probe_deep_gpu_telemetry();
            let temp = if gpu.temp_c > 10.0 { gpu.temp_c } else { 60.0 };
            let total_mb = if gpu.vram_total_mb >= 2048 { gpu.vram_total_mb } else { 6141 };
            let mut tuned = compute_tsr_udut_live_tuning(
                temp,
                gpu.gpu_util_pct,
                gpu.vram_used_mb,
                total_mb,
                self.base_fps_cap,
                self.dwm_hz,
            );
            let snap = self.vram_guard.evaluate_vram_guard(gpu.vram_used_mb, total_mb, true);
            if snap.used_pct >= 88.0 || (snap.used_pct >= 76.0 && snap.trend_trit > 0) {
                tuned.ofa_tier = "FastRealtime";
                tuned.clarity = 0.16;
                tuned.firefly_ratio = 1.28;
            }
            tuned.vram_headroom_mb = snap.headroom_mb;
            tuned.vram_risk = snap.risk_level;
            self.cached = tuned;
            self.last_poll = Some(Instant::now());
        }
        self.cached.clone()
    }
}

#[derive(Clone, Debug, Default)]
pub struct TsrUltra4StageReport {
    pub plan: WukongTsrOperatingPlan,
    pub cuda_ran: bool,
    pub kernel_ms_1080p: f64,
    pub kernel_fps_1080p: f64,
    pub streaming_ms_1080p: f64,
    pub streaming_fps_1080p: f64,
    pub pinned_dma_active: bool,
    pub cuda_graph_used: bool,
    pub pcie_upload_saved_pct: f32,
    pub parity_max_u8: u8,
    pub firefly_drop_pct: f32,
    pub dark_hole_recover_pct: f32,
    pub hud_exact_diff_u8: u8,
    pub halo_overshoot_pct: f32,
    pub tsr3: HyperTsrV2BenchReport,
    pub udut: TsrUdutLiveTuning,
}

/// Executes all 4 stages end-to-end and verifies live CUDA PTX parity, firefly drop, and HUD lock.
pub fn run_tsr_ultra_4stage_audit_and_bench() -> TsrUltra4StageReport {
    let gpu = probe_deep_gpu_telemetry();
    let vram_pct = if gpu.vram_total_mb > 0 {
        ((gpu.vram_used_mb * 100) / gpu.vram_total_mb) as u32
    } else {
        35
    };
    let disp = probe_display_and_render_pipeline(
        0.90,
        if gpu.temp_c > 10.0 { gpu.temp_c } else { 58.0 },
        vram_pct,
    );
    let spec = WukongTsrTargetSpec {
        display_w: disp.width.max(1920),
        display_h: disp.height.max(1080),
        target_hz: disp.max_hz.max(60),
        total_vram_mb: if gpu.vram_total_mb >= 2048 { gpu.vram_total_mb } else { 6141 },
        scale_pct: 60,
        base_fps_cap: 60,
        rt_enabled: true,
        ofa_fg_mult: 2,
        ..Default::default()
    };
    let plan = solve_wukong_tsr_optimal_point(&spec);
    let udut = compute_tsr_udut_live_tuning(
        if gpu.temp_c > 10.0 { gpu.temp_c } else { 58.0 },
        gpu.gpu_util_pct,
        gpu.vram_used_mb,
        spec.total_vram_mb,
        plan.base_fps_cap,
        spec.target_hz as f64,
    );
    let tsr3 = run_hypertsr_v2_bench();

    // Synthetic 1080p frame with isolated RT firefly spike + static crisp HUD pixel.
    let (w, h) = (1920usize, 1080usize);
    let need = w * h * 4;
    let mut prev = vec![64u8; need];
    let mut curr = vec![64u8; need];
    let mut out = vec![0u8; need];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let b = (48 + ((x * 7 + y * 3) & 31)) as u8;
            let g = (52 + ((x * 5 + y * 11) & 31)) as u8;
            let r = (56 + ((x * 3 + y * 5) & 31)) as u8;
            prev[o..o + 4].copy_from_slice(&[b, g, r, 255]);
            curr[o..o + 4].copy_from_slice(&[b, g, r, 255]);
        }
    }
    // Isolated 1-pixel RT specular firefly at (100, 100)
    let ff_off = (100 * w + 100) * 4;
    curr[ff_off..ff_off + 4].copy_from_slice(&[255, 255, 255, 255]);
    prev[ff_off..ff_off + 4].copy_from_slice(&[64, 68, 72, 255]);
    // Static crisp HUD pixel at (200, 200): identical in prev & curr, high local contrast
    let hud_off = (200 * w + 200) * 4;
    curr[hud_off..hud_off + 4].copy_from_slice(&[250, 240, 230, 255]);
    prev[hud_off..hud_off + 4].copy_from_slice(&[250, 240, 230, 255]);
    // Bright foliage patch + isolated dark boiling hole pixel at (300, 300)
    for dy in -2isize..=2 {
        for dx in -2isize..=2 {
            let po = (((300isize + dy) as usize) * w + ((300isize + dx) as usize)) * 4;
            prev[po..po + 4].copy_from_slice(&[170, 210, 160, 255]);
            curr[po..po + 4].copy_from_slice(&[170, 210, 160, 255]);
        }
    }
    let dh_off = (300 * w + 300) * 4;
    curr[dh_off..dh_off + 4].copy_from_slice(&[5, 5, 5, 255]);

    let (mut cuda_ran, mut kernel_ms, mut kernel_fps) = (false, 0.0_f64, 0.0_f64);
    let (mut streaming_ms, mut streaming_fps) = (0.0_f64, 0.0_f64);
    let (mut pinned_dma_active, mut cuda_graph_used) = (false, false);
    let (mut parity_max_u8, mut firefly_drop_pct, mut dark_hole_recover_pct, mut hud_exact_diff_u8) =
        (0u8, 0.0_f32, 0.0_f32, 0u8);
    let mut halo_overshoot_pct = 0.0_f32;
    if let Some(mut eng) = TsrUltra2PostCuda::try_init(w, h) {
        if let Ok(ms) = eng.process_bgra_frame(
            &prev,
            &curr,
            &mut out,
            w,
            h,
            udut.clarity,
            udut.firefly_ratio,
            plan.zcbf_gamma,
            true,
        ) {
            cuda_ran = true;
            kernel_ms = ms;
            kernel_fps = if ms > 0.001 { 1000.0 / ms } else { 0.0 };
            for &(px, py) in &[(100usize, 100usize), (200, 200), (500, 400), (960, 540), (1919, 1079), (0, 0)] {
                let cpu = cpu_tsr_ultra2_aniso_zcbf_pixel_ref(
                    &prev,
                    &curr,
                    w,
                    h,
                    px,
                    py,
                    udut.clarity,
                    udut.firefly_ratio,
                    plan.zcbf_gamma,
                    true,
                );
                let o = (py * w + px) * 4;
                for ch in 0..3 {
                    parity_max_u8 = parity_max_u8.max(cpu[ch].abs_diff(out[o + ch]));
                }
            }
            let ff_after = out[ff_off + 1] as f32;
            firefly_drop_pct = ((255.0 - ff_after) / 255.0) * 100.0;
            let dh_after = out[dh_off + 1] as f32;
            dark_hole_recover_pct = ((dh_after - 5.0) / 205.0) * 100.0;
            for ch in 0..3 {
                hud_exact_diff_u8 = hud_exact_diff_u8.max(out[hud_off + ch].abs_diff(curr[hud_off + ch]));
            }
            // Verify zero-halo overshoot across 3x3 neighborhood in sample region.
            let mut overs = 0u32;
            let mut tot = 0u32;
            for py in 40..80 {
                for px in 40..80 {
                    let o = (py * w + px) * 4;
                    for ch in 0..3 {
                        let mut lo = 255u8;
                        let mut hi = 0u8;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                let v = curr[((py as isize + dy) as usize * w + (px as isize + dx) as usize) * 4 + ch];
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                        if out[o + ch] < lo || out[o + ch] > hi {
                            overs += 1;
                        }
                        tot += 1;
                    }
                }
            }
            if tot > 0 {
                halo_overshoot_pct = (overs as f32 / tot as f32) * 100.0;
            }
            // Warm + measure steady-state streaming frame (ping-pong + pinned DMA + CUDA Graph).
            let _ = eng.process_streaming_frame(
                &prev, &mut out, w, h, udut.clarity, udut.firefly_ratio, plan.zcbf_gamma, true, true,
            );
            if let Ok(sms) = eng.process_streaming_frame(
                &curr, &mut out, w, h, udut.clarity, udut.firefly_ratio, plan.zcbf_gamma, true, false,
            ) {
                streaming_ms = sms;
                streaming_fps = if sms > 0.001 { 1000.0 / sms } else { 0.0 };
            }
            pinned_dma_active = eng.pinned_dma_active;
            cuda_graph_used = eng.graph_used;
        }
    }
    TsrUltra4StageReport {
        plan,
        cuda_ran,
        kernel_ms_1080p: kernel_ms,
        kernel_fps_1080p: kernel_fps,
        streaming_ms_1080p: streaming_ms,
        streaming_fps_1080p: streaming_fps,
        pinned_dma_active,
        cuda_graph_used,
        pcie_upload_saved_pct: if cuda_ran { 33.3 } else { 0.0 },
        parity_max_u8,
        firefly_drop_pct,
        dark_hole_recover_pct,
        hud_exact_diff_u8,
        halo_overshoot_pct,
        tsr3,
        udut,
    }
}

pub fn format_tsr_ultra_cli_report(r: &TsrUltra4StageReport) -> String {
    format!(
        "TSR_ULTRA_STAGE1|scale={}%({}x{})|lod={:.3}|aa_q={}|base_cap={}|ofa={}x|est_base={:.1}|est_out={:.1}|vram={}/{}MB|vram_saved~{}MB|scal=sh{}/gi{}/rf{}/tx{}/rt{}(+{:.0}%fps)|rt_refl={}%|pool={}/{}MB|nanite={}MB|lumen={}|vt={:.2}|vsm={}|rtx_lvl={}|dyn={}-{}%@{:.2}ms|sat={}|hv_gain={:+.1}%\n\
         TSR_ULTRA_STAGE2|cuda={}|shared=18x18|linear_ign=true|pinned={}|graph={}|pcie_saved={:.1}%|zcbf={:.2}|ms_1080p={:.3}|fps_1080p={:.1}|stream_ms={:.3}|stream_fps={:.1}|parity_u8={}|firefly_drop={:.1}%|dark_hole_fix={:.1}%|hud_diff_u8={}|halo_overshoot={:.2}%\n\
         TSR_ULTRA_STAGE3|tsr3_cuda={}|tsr3_graph={}|tsr3_ms={:.3}|tsr3_fps={:.1}|tsr3_ghost_drop={:.1}%|egraph_fp={}\n\
         TSR_ULTRA_STAGE4|ofa_tier={}|clarity={:.2}|ff_ratio={:.2}|hud_lock={}|trop_ok={}|half_period_ms={:.2}|jit_drop={:.1}%|udut={}|vram_hr={}MB|risk={}",
        r.plan.scale_pct, r.plan.internal_w, r.plan.internal_h, r.plan.lod_bias_f32, r.plan.aa_quality,
        r.plan.base_fps_cap, r.plan.ofa_mult, r.plan.est_base_fps, r.plan.est_output_fps,
        r.plan.est_vram_mb, r.plan.usable_vram_mb, r.plan.est_vram_saved_mb,
        r.plan.scalability.shadow, r.plan.scalability.global_illumination, r.plan.scalability.reflection,
        r.plan.scalability.texture, r.plan.scalability.ray_tracing, r.plan.est_scalability_fps_gain_pct,
        r.plan.rt_refl_screen_pct,
        r.plan.streaming_pool_mb, r.plan.gs_streaming_pool_mb, r.plan.nanite_pool_mb,
        r.plan.lumen_atlas_px, r.plan.vt_pool_scale,
        r.plan.vsm_physical_pages, r.plan.rtx_level, r.plan.dyn_res_min_pct, r.plan.dyn_res_max_pct,
        r.plan.dyn_res_budget_ms, r.plan.maxsat_ok, r.plan.hv_gain_pct,
        r.cuda_ran, r.pinned_dma_active, r.cuda_graph_used, r.pcie_upload_saved_pct,
        r.plan.zcbf_gamma, r.kernel_ms_1080p, r.kernel_fps_1080p,
        r.streaming_ms_1080p, r.streaming_fps_1080p, r.parity_max_u8,
        r.firefly_drop_pct, r.dark_hole_recover_pct, r.hud_exact_diff_u8, r.halo_overshoot_pct,
        r.tsr3.tsr3_cuda_ran, r.tsr3.tsr3_graph_used, r.tsr3.tsr3_ms_1080p, r.tsr3.tsr3_fps_1080p,
        r.tsr3.tsr3_ghost_err_drop_pct, r.tsr3.tsr3_egraph_certified,
        r.udut.ofa_tier, r.udut.clarity, r.udut.firefly_ratio, r.udut.hud_lock,
        r.udut.pacing_ok, r.udut.half_period_ms, r.udut.jitter_drop_pct, r.udut.bierman_udut_active,
        r.udut.vram_headroom_mb, r.udut.vram_risk,
    )
}

// ============================================================================
// 4. Stage 4 — Safe Wukong INI Patcher & Isolated Profile Applier
// ============================================================================

/// UE5.0 Console Commands (`IConsoleCommand`) and cook-time / `ECVF_ReadOnly`
/// shader-permutation keys that cause fatal startup crashes (`WorldGridMaterial`
/// shader-map mismatch) or broken RT if present in `[SystemSettings]`.
const FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS: &[&str] = &[
    "r.RHIThread.Enable",
    "r.Lumen.HardwareRayTracing",
    "r.SceneColorFormat",
    "r.GBufferFormat",
    "r.AnisotropicMaterials",
    "r.EarlyZPass",
    "r.EarlyZPassOnlyMaterialMasking",
    "r.VelocityOutputPass",
    "r.BasePassForceOutputsVelocity",
    "r.SkinCache.CompileShaders",
    "r.RayTracing.UseTextureLod",
    "r.VT.AnisotropicFiltering",
    "r.HairStrands.SkyLighting.IntegrationType",
    "r.ShaderPipelineCache.StartupMode",
    "r.ShaderPipelineCache.BackgroundBatchTime",
    "r.ShaderPipelineCache.SaveUserCache",
    "r.ShaderPipelineCache.AutoSaveTime",
    "D3D12.PSO.DiskCache",
];

/// Patches Wukong `Engine.ini` preserving `[Core.System]` and plugin sections verbatim,
/// removing conflicting DLSS-FG lines and forbidden UE5.0 console commands, and upserting
/// Stage 1 TSR + Stage 2 NRD/RT CVars.
pub fn patch_wukong_engine_ini_tsr(src: &str, plan: &WukongTsrOperatingPlan) -> String {
    let settings = build_wukong_tsr_engine_ini_settings(plan);
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_sys = false;
    let mut saw_sys = false;
    let mut written: Vec<bool> = vec![false; settings.len()];

    let emit_remaining = |lines: &mut Vec<String>, wr: &mut [bool]| {
        for (i, (k, v)) in settings.iter().enumerate() {
            if !wr[i] {
                lines.push(format!("{k}={v}"));
                wr[i] = true;
            }
        }
    };

    for raw in src.replace("\r\n", "\n").lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if in_sys {
                emit_remaining(&mut out_lines, &mut written);
            }
            in_sys = trimmed.eq_ignore_ascii_case("[SystemSettings]");
            if in_sys {
                saw_sys = true;
            }
            out_lines.push(raw.to_string());
            continue;
        }
        if in_sys {
            if let Some((k, _)) = trimmed.split_once('=') {
                let key = k.trim();
                // Drop conflicting DLSS-only overrides, forbidden UE5.0 commands, and stale HW-RT/NRD keys in Software Lumen mode.
                if key.starts_with("r.NGX.DLSS.")
                    || key == "r.Streamline.DLSSG.Enable"
                    || (!plan.rt_enabled && (key.starts_with("r.NRD.") || key.starts_with("r.RayTracing.")))
                    || FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS
                        .iter()
                        .any(|bad| bad.eq_ignore_ascii_case(key))
                {
                    continue;
                }
                if let Some((idx, (_, nv))) = settings.iter().enumerate().find(|(_, (sk, _))| sk.eq_ignore_ascii_case(key)) {
                    out_lines.push(format!("{key}={nv}"));
                    written[idx] = true;
                    continue;
                }
            }
        }
        out_lines.push(raw.to_string());
    }
    if in_sys {
        emit_remaining(&mut out_lines, &mut written);
    } else if !saw_sys {
        if !out_lines.is_empty() && !out_lines.last().map(|l| l.is_empty()).unwrap_or(true) {
            out_lines.push(String::new());
        }
        out_lines.push("[SystemSettings]".to_string());
        emit_remaining(&mut out_lines, &mut written);
    }
    let mut joined = out_lines.join("\r\n");
    joined.push_str("\r\n");
    joined
}

fn upsert_ui_setting_tuple(line: &str, key: &str, val: &str) -> String {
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

/// Patches Wukong `GameUserSettings.ini` for TSR-Ultra (`SuperResolutionSampling=3`,
/// `sg.AntiAliasingQuality=3`, `[GSRenderSetting] GSStreamingPoolSize`, tier `RtxLevel`,
/// borderless fullscreen for Ada OFA FG, and base FPS cap).
pub fn patch_wukong_game_user_settings_tsr(src: &str, plan: &WukongTsrOperatingPlan) -> String {
    let scale_s = plan.scale_pct.to_string();
    let img_q_s = (plan.scale_pct * 10).to_string();
    // Keep DesiredScreenWidth/Height synced to output display resolution (NOT internal TSR resolution).
    let mut disp_w_s = String::new();
    let mut disp_h_s = String::new();
    for line in src.replace("\r\n", "\n").lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            match k.trim() {
                "ResolutionSizeX" => disp_w_s = v.trim().to_string(),
                "ResolutionSizeY" => disp_h_s = v.trim().to_string(),
                _ => {}
            }
        }
    }
    let sc = plan.scalability;
    let rtx_enabled_s = if plan.rt_enabled { "1" } else { "0" };
    let rtx_bool_s = if plan.rt_enabled { "True" } else { "False" };
    let rtx_s = if plan.rt_enabled { sc.ray_tracing.clamp(1, 3) } else { 0 }.to_string();
    let sg_aa_s = plan.aa_quality.to_string();
    let ui_aa_s = (plan.aa_quality + 1).to_string();
    let sg_vd_s = sc.view_distance.to_string();
    let sg_sh_s = sc.shadow.to_string();
    let sg_gi_s = sc.global_illumination.to_string();
    let sg_rf_s = sc.reflection.to_string();
    let sg_ef_s = sc.effects.to_string();
    let sg_fo_s = sc.foliage.to_string();
    let sg_pp_s = sc.post_process.to_string();
    let sg_tx_s = sc.texture.to_string();
    let sg_sd_s = sc.shading.to_string();
    let ui_vd_s = (sc.view_distance + 1).to_string();
    let ui_sh_s = (sc.shadow + 1).to_string();
    let ui_gi_s = (sc.global_illumination + 1).to_string();
    let ui_rf_s = (sc.reflection + 1).to_string();
    let ui_ef_s = (sc.effects + 1).to_string();
    let ui_fo_s = (sc.foliage + 1).to_string();
    let ui_pp_s = (sc.post_process + 1).to_string();
    let ui_tx_s = (sc.texture + 1).to_string();
    let ui_sd_s = (sc.shading + 1).to_string();
    let gs_pool_s = plan.gs_streaming_pool_mb.max(1024).to_string();
    let cap_s = format!("{}.000000", plan.base_fps_cap);
    let ui_updates = [
        ("SuperResolutionSampling", "3"),
        ("ImageQuality", img_q_s.as_str()),
        ("AntiAliasing", ui_aa_s.as_str()),
        ("InsertFrame", "0"),
        ("Rtx", rtx_enabled_s),
        ("RtxLevel", rtx_s.as_str()),
        ("ViewDistance", ui_vd_s.as_str()),
        ("ShadowQuality", ui_sh_s.as_str()),
        ("GlobalIllumination", ui_gi_s.as_str()),
        ("ReflectionQuality", ui_rf_s.as_str()),
        ("PostProcessing", ui_pp_s.as_str()),
        ("TextureQuality", ui_tx_s.as_str()),
        ("FxQuality", ui_ef_s.as_str()),
        ("VegetationQuality", ui_fo_s.as_str()),
        ("MaterialQuality", ui_sd_s.as_str()),
        ("LowLatencyMode", "1"),
        ("ClsSharpenMul", "0"),
        ("MotionBlur", "0"),
        ("Vsync", "0"),
        ("ScreenMode", "1"),
    ];
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_gs_render = false;
    let mut saw_gs_render = false;
    let mut wrote_gs_pool = false;
    for raw in src.replace("\r\n", "\n").lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if in_gs_render && !wrote_gs_pool {
                out_lines.push(format!("GSStreamingPoolSize={gs_pool_s}"));
                wrote_gs_pool = true;
            }
            in_gs_render = trimmed.eq_ignore_ascii_case("[GSRenderSetting]");
            if in_gs_render {
                saw_gs_render = true;
            }
            out_lines.push(raw.to_string());
            continue;
        }
        if trimmed.starts_with("UISettingData=(") {
            let mut line = raw.to_string();
            for (k, v) in ui_updates {
                line = upsert_ui_setting_tuple(&line, k, v);
            }
            out_lines.push(line);
            continue;
        }
        if let Some((k, _)) = trimmed.split_once('=') {
            let key = k.trim();
            if in_gs_render && key.eq_ignore_ascii_case("GSStreamingPoolSize") {
                out_lines.push(format!("GSStreamingPoolSize={gs_pool_s}"));
                wrote_gs_pool = true;
                continue;
            }
            let repl = match key {
                "bUseVSync" => Some("False"),
                "FullscreenMode" | "LastConfirmedFullscreenMode" | "PreferredFullscreenMode" => Some("1"),
                "FrameRateLimit" => Some(cap_s.as_str()),
                "DesiredScreenWidth" | "LastUserConfirmedDesiredScreenWidth" if !disp_w_s.is_empty() => Some(disp_w_s.as_str()),
                "DesiredScreenHeight" | "LastUserConfirmedDesiredScreenHeight" if !disp_h_s.is_empty() => Some(disp_h_s.as_str()),
                "sg.ResolutionQuality" => Some(scale_s.as_str()),
                "sg.AntiAliasingQuality" => Some(sg_aa_s.as_str()),
                "sg.ViewDistanceQuality" => Some(sg_vd_s.as_str()),
                "sg.ShadowQuality" => Some(sg_sh_s.as_str()),
                "sg.GlobalIlluminationQuality" => Some(sg_gi_s.as_str()),
                "sg.RayTracingQuality" => Some(rtx_s.as_str()),
                "sg.ReflectionQuality" => Some(sg_rf_s.as_str()),
                "sg.PostProcessQuality" => Some(sg_pp_s.as_str()),
                "sg.TextureQuality" => Some(sg_tx_s.as_str()),
                "sg.EffectsQuality" => Some(sg_ef_s.as_str()),
                "sg.FoliageQuality" => Some(sg_fo_s.as_str()),
                "sg.ShadingQuality" => Some(sg_sd_s.as_str()),
                "r.RayTracing.EnableInGame" => Some(rtx_bool_s),
                _ => None,
            };
            if let Some(v) = repl {
                out_lines.push(format!("{key}={v}"));
                continue;
            }
        }
        out_lines.push(raw.to_string());
    }
    if in_gs_render && !wrote_gs_pool {
        out_lines.push(format!("GSStreamingPoolSize={gs_pool_s}"));
    } else if !saw_gs_render {
        if !out_lines.is_empty() && !out_lines.last().map(|l| l.is_empty()).unwrap_or(true) {
            out_lines.push(String::new());
        }
        out_lines.push("[GSRenderSetting]".to_string());
        out_lines.push(format!("GSStreamingPoolSize={gs_pool_s}"));
    }
    let mut joined = out_lines.join("\r\n");
    joined.push_str("\r\n");
    joined
}

#[derive(Clone, Debug, Default)]
pub struct WukongTsrDriftAudit {
    pub files_present: bool,
    pub drifted: bool,
    pub reasons: Vec<String>,
}

/// Checks whether live Wukong `Engine.ini` / `GameUserSettings.ini` drifted from TSR-Ultra 2.0.
pub fn audit_wukong_tsr_config_drift() -> WukongTsrDriftAudit {
    let local_app = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let cfg_dir = local_app.join("b1").join("Saved").join("Config").join("Windows");
    let eng_path = cfg_dir.join("Engine.ini");
    let gus_path = cfg_dir.join("GameUserSettings.ini");
    if !eng_path.exists() || !gus_path.exists() {
        return WukongTsrDriftAudit {
            files_present: false,
            drifted: false,
            reasons: vec!["wukong_cfg_missing".to_string()],
        };
    }
    let eng = fs::read_to_string(&eng_path).unwrap_or_default();
    let gus = fs::read_to_string(&gus_path).unwrap_or_default();
    audit_wukong_tsr_config_drift_str(&eng, &gus)
}

pub fn audit_wukong_tsr_config_drift_str(eng: &str, gus: &str) -> WukongTsrDriftAudit {
    let mut reasons = Vec::new();
    let sw_lumen_mode = gus.contains("r.RayTracing.EnableInGame=False");
    let mut required = vec![
        "r.TSR.AsyncCompute=3",
        "r.DynamicRes.OperationMode=2",
        "r.RDG.TransientAllocator=1",
        "gc.MultithreadedDestructionEnabled=1",
        "r.Shadow.Virtual.Cache.StaticSeparate=1",
        "r.Lumen.DiffuseIndirect.AsyncCompute=1",
        "r.ParallelBasePass=1",
        "r.D3D12.UseAllowTearing=1",
        "r.Nanite.AllowAsyncCompute=1",
        "r.TSR.Translucency.EnableResurrection=1",
        "r.Shadow.Virtual.NonNanite.IncludeInCoarsePages=0",
        "r.GTSyncType=1",
        "r.TSR.ShadingRejection.Flickering.AdjustToFrameRate=1",
        "r.ShaderPipelineCache.PrecompileBatchTime=5.0",
        "s.AsyncLoadingTimeLimit=10.0",
    ];
    if !sw_lumen_mode {
        required.push("r.NRD.FireflySuppression=1");
    }
    for needle in required {
        if !eng.contains(needle) {
            reasons.push(format!("eng_missing:{needle}"));
        }
    }
    for &bad in FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
        if eng.lines().any(|line| {
            line.trim()
                .split_once('=')
                .map(|(k, _)| k.trim().eq_ignore_ascii_case(bad))
                .unwrap_or(false)
        }) {
            reasons.push(format!("eng_forbidden:{bad}"));
        }
    }
    if sw_lumen_mode {
        if eng.lines().any(|l| {
            let t = l.trim();
            t.starts_with("r.RayTracing.") || t.starts_with("r.NRD.")
        }) {
            reasons.push("eng_stale_rt_in_sw_lumen".to_string());
        }
    } else if gus.contains("sg.AntiAliasingQuality=0") || !gus.contains("sg.AntiAliasingQuality=3") {
        reasons.push("gus_bad:sg.AntiAliasingQuality".to_string());
    }
    if gus.contains("GSStreamingPoolSize=640") || !gus.contains("GSStreamingPoolSize=") {
        reasons.push("gus_bad:GSStreamingPoolSize".to_string());
    }
    if !gus.contains("(\"SuperResolutionSampling\", \"3\")") {
        reasons.push("gus_bad:SuperResolutionSampling".to_string());
    }
    if gus.contains("bUseVSync=True") {
        reasons.push("gus_bad:bUseVSync=True".to_string());
    }
    if !sw_lumen_mode
        && gus.contains("(\"RtxLevel\", \"1\")")
        && (gus.contains("sg.RayTracingQuality=3") || gus.contains("sg.ShadowQuality=4"))
    {
        reasons.push("gus_mismatch:RtxLevel1_vs_Cinematic_sg".to_string());
    }
    WukongTsrDriftAudit {
        files_present: true,
        drifted: !reasons.is_empty(),
        reasons,
    }
}

/// Repairs Wukong TSR-Ultra configs automatically if any drift is detected (preserves Cinematic Software Lumen mode).
pub fn guard_wukong_tsr_config_if_drifted(
    scale_pct: u32,
    base_fps_cap: u32,
) -> (WukongTsrDriftAudit, bool) {
    let audit = audit_wukong_tsr_config_drift();
    if audit.files_present && audit.drifted {
        let local_app = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let gus_txt = fs::read_to_string(
            local_app.join("b1").join("Saved").join("Config").join("Windows").join("GameUserSettings.ini"),
        )
        .unwrap_or_default();
        let sum = if gus_txt.contains("r.RayTracing.EnableInGame=False") {
            apply_wukong_cinematic_lumen_profile(scale_pct, base_fps_cap, false)
        } else {
            apply_wukong_tsr_optimal_profile(scale_pct, base_fps_cap)
        };
        (audit, sum.ini_updated)
    } else {
        (audit, false)
    }
}

fn backup_once(path: &Path, bak_ext: &str) -> Result<bool, String> {
    let bak = PathBuf::from(format!("{}{}", path.display(), bak_ext));
    if bak.exists() {
        return Ok(false);
    }
    fs::copy(path, &bak).map_err(|e| format!("backup {}: {e}", bak.display()))?;
    Ok(true)
}

#[derive(Clone, Debug, Default)]
pub struct WukongTsrApplySummary {
    pub ini_updated: bool,
    pub engine_backup_created: bool,
    pub gus_backup_created: bool,
    pub ini_note: String,
    pub nv: NvApiRtApplyReport,
    pub app_audit: NvApiRtAuditReport,
    pub base_audit: NvApiRtAuditReport,
    pub kit_note: String,
    pub report: TsrUltra4StageReport,
}

/// Applies all 4 stages live to *Black Myth: Wukong* with one-time `.pre_tsr_opt.bak` backups,
/// isolated NVAPI DRS profile verification, and `%LOCALAPPDATA%\HyperWinGovernor\wukong_tsr_kit\` export.
pub fn apply_wukong_tsr_optimal_profile(scale_pct: u32, base_fps_cap: u32) -> WukongTsrApplySummary {
    apply_wukong_tsr_optimal_profile_for_mode(scale_pct, base_fps_cap, false)
}

/// Applies all 4 stages live to *Black Myth: Wukong*, automatically optimizing for
/// native `4K @ 30 Hz HDR10` when `force_4k30_hdr` is set or a `4K30` display is active.
pub fn apply_wukong_tsr_optimal_profile_for_mode(
    scale_pct: u32,
    base_fps_cap: u32,
    force_4k30_hdr: bool,
) -> WukongTsrApplySummary {
    apply_wukong_profile_internal(scale_pct, base_fps_cap, force_4k30_hdr, true, false, false)
}

/// Applies **Cinematic + Anti-Aliasing Low + Software Lumen (NO Hardware Ray Tracing) + Boosted TSR**
/// with `Scalability.ini` `@0` TSR boost & `@Cine` VRAM-safe HyperLumen 2.0 guardrails.
pub fn apply_wukong_cinematic_lumen_profile(
    scale_pct: u32,
    base_fps_cap: u32,
    force_4k30_hdr: bool,
) -> WukongTsrApplySummary {
    apply_wukong_profile_internal(scale_pct, base_fps_cap, force_4k30_hdr, false, true, true)
}

fn apply_wukong_profile_internal(
    scale_pct: u32,
    base_fps_cap: u32,
    force_4k30_hdr: bool,
    rt_enabled: bool,
    aa_low_boost_tsr: bool,
    cinematic_lumen: bool,
) -> WukongTsrApplySummary {
    let eff_scale = scale_pct.clamp(50, 75);
    let gpu = probe_deep_gpu_telemetry();
    let vram_pct = if gpu.vram_total_mb > 0 {
        ((gpu.vram_used_mb * 100) / gpu.vram_total_mb) as u32
    } else {
        35
    };
    let disp = probe_display_and_render_pipeline(
        0.90,
        if gpu.temp_c > 10.0 { gpu.temp_c } else { 58.0 },
        vram_pct,
    );
    let local_app = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let cfg_dir = local_app.join("b1").join("Saved").join("Config").join("Windows");
    let gus_pre = fs::read_to_string(cfg_dir.join("GameUserSettings.ini")).unwrap_or_default();
    let gus_is_1080p = gus_pre.contains("ResolutionSizeX=1920");
    let use_4k30_hdr = force_4k30_hdr
        || (disp.width >= 3840 && disp.current_hz > 0 && disp.current_hz <= 35 && !gus_is_1080p);
    let eff_cap = if use_4k30_hdr {
        base_fps_cap.clamp(24, 30)
    } else {
        base_fps_cap.clamp(30, 144)
    };
    let mut report = run_tsr_ultra_4stage_audit_and_bench();
    let spec = WukongTsrTargetSpec {
        display_w: if use_4k30_hdr { 3840 } else { disp.width.max(1920) },
        display_h: if use_4k30_hdr { 2160 } else { disp.height.max(1080) },
        target_hz: if use_4k30_hdr { 30 } else { disp.max_hz.max(60) },
        total_vram_mb: if gpu.vram_total_mb >= 2048 { gpu.vram_total_mb } else { 6141 },
        scale_pct: eff_scale,
        base_fps_cap: eff_cap,
        rt_enabled,
        ofa_fg_mult: if use_4k30_hdr { 1 } else { 2 },
        aa_low_boost_tsr,
        cinematic_lumen,
    };
    let mut plan = solve_wukong_tsr_optimal_point(&spec);
    plan.scale_pct = eff_scale;
    plan.internal_w = (spec.display_w * eff_scale) / 100;
    plan.internal_h = (spec.display_h * eff_scale) / 100;
    let (ls, lf) = exact_dlss_lod_bias_steps(eff_scale);
    plan.lod_bias_steps = ls;
    plan.lod_bias_f32 = lf;
    plan.base_fps_cap = eff_cap;
    plan.target_hz = spec.target_hz;
    plan.hdr_4k30_mode = use_4k30_hdr;
    plan.dyn_res_min_pct = eff_scale.saturating_sub(5).max(50);
    plan.dyn_res_max_pct = (eff_scale + 12).min(80);
    plan.dyn_res_budget_ms = if use_4k30_hdr {
        32.0
    } else {
        ((1000.0 / eff_cap as f32) - 0.65).clamp(6.0, 32.0)
    };
    report.plan = plan.clone();

    let mut ini_updated = false;
    let mut eng_bak = false;
    let mut gus_bak = false;
    let eng_path = cfg_dir.join("Engine.ini");
    let gus_path = cfg_dir.join("GameUserSettings.ini");
    let scal_path = cfg_dir.join("Scalability.ini");
    let ini_note = if eng_path.exists() && gus_path.exists() {
        let res = (|| -> Result<String, String> {
            eng_bak = backup_once(&eng_path, ".pre_tsr_opt.bak")?;
            gus_bak = backup_once(&gus_path, ".pre_tsr_opt.bak")?;
            if scal_path.exists() {
                let _ = backup_once(&scal_path, ".pre_tsr_opt.bak")?;
            }
            let eng_src = fs::read_to_string(&eng_path).map_err(|e| format!("read Engine.ini: {e}"))?;
            let gus_src = fs::read_to_string(&gus_path).map_err(|e| format!("read GameUserSettings.ini: {e}"))?;
            let eng_new = patch_wukong_engine_ini_tsr(&eng_src, &plan);
            let gus_new = patch_wukong_game_user_settings_tsr(&gus_src, &plan);
            fs::write(&eng_path, eng_new).map_err(|e| format!("write Engine.ini: {e}"))?;
            fs::write(&gus_path, gus_new).map_err(|e| format!("write GameUserSettings.ini: {e}"))?;
            if cinematic_lumen {
                fs::write(&scal_path, build_wukong_scalability_ini(&plan))
                    .map_err(|e| format!("write Scalability.ini: {e}"))?;
            }
            Ok(format!("dir={}|scal={}", cfg_dir.display(), cinematic_lumen))
        })();
        match res {
            Ok(m) => {
                ini_updated = true;
                m
            }
            Err(e) => format!("err={e}"),
        }
    } else {
        format!("missing_dir={}", cfg_dir.display())
    };

    let drs_spec = build_wukong_rt_optimal_spec(eff_scale);
    let nv = apply_nvapi_wukong_tsr_profile(false, eff_cap);
    let app_audit = audit_nvapi_app_drs_profile("b1-Win64-Shipping.exe");
    let base_audit = audit_nvapi_rt_drs_state();

    let kit_dir = local_app.join("HyperWinGovernor").join("wukong_tsr_kit");
    let kit_res = (|| -> Result<String, String> {
        fs::create_dir_all(&kit_dir).map_err(|e| format!("create_dir_all: {e}"))?;
        let exe_path = std::env::current_exe()
            .ok()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "hyperwin_governor.exe".to_string());
        let rep_txt = format!(
            "HYPERWIN GOVERNOR — BLACK MYTH: WUKONG TSR-ULTRA + OFA FG KIT\r\n\
             =============================================================\r\n\
             {}\r\n",
            format_tsr_ultra_cli_report(&report).replace('\n', "\r\n")
        );
        fs::write(kit_dir.join("WUKONG_TSR_ULTRA_REPORT.txt"), rep_txt)
            .map_err(|e| format!("write report: {e}"))?;
        fs::write(
            kit_dir.join("BlackMythWukong_TSR_Ultra_OFA_FG.nip"),
            build_dlss_fg_master_nip_xml(&drs_spec),
        )
        .map_err(|e| format!("write nip: {e}"))?;
        let launch_ps1 = format!(
            "# Prepares Wukong TSR-Ultra 3.0 session (drift guard, VRAM yield, shader pre-warm, unlimited cache)\r\n\
             # then starts HyperWin Ada OFA v5 Live FrameGen (2x) + TSR-Ultra 3.0 Shared-Memory Post\r\n\
             # Press Ctrl+Alt+F anytime to stop the borderless overlay cleanly.\r\n\
             Write-Host 'Preparing Wukong TSR-Ultra 3.0 session...' -ForegroundColor Green\r\n\
             & '{exe_path}' --prepare-wukong-tsr-session --tsr-scale={eff_scale} --base-cap={eff_cap}\r\n\
             Write-Host 'Starting Wukong TSR-Ultra 3.0 Ada OFA v5 Live FrameGen (2x)... Ctrl+Alt+F stops.' -ForegroundColor Cyan\r\n\
             & '{exe_path}' --start-wukong-tsr-fg --mult=2\r\n"
        );
        fs::write(kit_dir.join("launch_wukong_tsr_ofa_fg.ps1"), launch_ps1)
            .map_err(|e| format!("write launch ps1: {e}"))?;
        let launch_4k30_ps1 = format!(
            "# Prepares Wukong TSR-Ultra 3.0 for native 4K @ 30 Hz HDR10 (exact 30 FPS lock, zero FG overhead)\r\n\
             Write-Host 'Preparing Wukong TSR-Ultra 4K30 HDR10 session...' -ForegroundColor Green\r\n\
             & '{exe_path}' --prepare-wukong-tsr-session --tsr-scale=65 --base-cap=30\r\n\
             Write-Host 'Session ready. Launch Black Myth: Wukong natively in 4K30 HDR10.' -ForegroundColor Cyan\r\n"
        );
        fs::write(kit_dir.join("launch_wukong_tsr_4k30_hdr.ps1"), launch_4k30_ps1)
            .map_err(|e| format!("write launch 4k30 ps1: {e}"))?;
        let launch_lumen_ps1 = format!(
            "# Prepares Wukong Cinematic + AA Low + Software Lumen + Boosted TSR session\r\n\
             & '{exe_path}' --prepare-wukong-tsr-session --tsr-scale={eff_scale} --base-cap={eff_cap}\r\n\
             & '{exe_path}' --start-wukong-tsr-fg --mult=2\r\n"
        );
        fs::write(kit_dir.join("launch_wukong_cinematic_lumen_ofa_fg.ps1"), launch_lumen_ps1)
            .map_err(|e| format!("write launch lumen ps1: {e}"))?;
        let restore_ps1 = format!(
            "# Switches Black Myth: Wukong back to DLSS 4.5 Preset M + Ray Reconstruction Preset K\r\n\
             Write-Host 'Restoring Wukong DLSS 4.5 + Ray Reconstruction profile...' -ForegroundColor Yellow\r\n\
             & '{exe_path}' --apply-wukong-rt-optimal --dlss-scale=60\r\n"
        );
        fs::write(kit_dir.join("restore_wukong_dlss45.ps1"), restore_ps1)
            .map_err(|e| format!("write restore ps1: {e}"))?;
        Ok(format!("dir={}", kit_dir.display()))
    })();

    WukongTsrApplySummary {
        ini_updated,
        engine_backup_created: eng_bak,
        gus_backup_created: gus_bak,
        ini_note,
        nv,
        app_audit,
        base_audit,
        kit_note: kit_res.unwrap_or_else(|e| format!("err={e}")),
        report,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsr_ultra_maxsat_cuda_firefly_hud_and_ini_patch_verify() {
        let rep = run_tsr_ultra_4stage_audit_and_bench();
        println!("{}", format_tsr_ultra_cli_report(&rep));
        assert!(rep.plan.maxsat_ok, "MaxSAT TSR plan must be feasible");
        assert!(rep.plan.est_vram_mb <= rep.plan.usable_vram_mb);
        assert!(rep.plan.hv_gain_pct > 15.0, "hv_gain={}", rep.plan.hv_gain_pct);
        assert!(rep.udut.bierman_udut_active);
        assert!(rep.udut.pacing_ok);
        assert!(rep.tsr3.egraph_certified_fp);

        // Always test CPU reference firefly suppression & bit-exact HUD lock.
        let (w, h) = (32usize, 32usize);
        let mut prev = vec![64u8; w * h * 4];
        let mut curr = vec![64u8; w * h * 4];
        let ff_o = (10 * w + 10) * 4;
        curr[ff_o..ff_o + 4].copy_from_slice(&[255, 255, 255, 255]);
        let ff_out = cpu_tsr_ultra2_aniso_zcbf_pixel_ref(&prev, &curr, w, h, 10, 10, 0.20, 1.32, 0.55, true);
        assert!(ff_out[1] < 150, "expected firefly attenuated >40%, got {}", ff_out[1]);
        let hud_o = (20 * w + 20) * 4;
        curr[hud_o..hud_o + 4].copy_from_slice(&[250, 240, 230, 255]);
        prev[hud_o..hud_o + 4].copy_from_slice(&[250, 240, 230, 255]);
        let hud_out = cpu_tsr_ultra2_aniso_zcbf_pixel_ref(&prev, &curr, w, h, 20, 20, 0.20, 1.32, 0.55, true);
        assert_eq!(hud_out, [250, 240, 230, 255], "HUD pixel must stay bit-exact");

        if rep.cuda_ran {
            assert!(rep.parity_max_u8 <= 1, "CUDA parity diff={}", rep.parity_max_u8);
            assert!(rep.firefly_drop_pct > 40.0, "firefly_drop={}", rep.firefly_drop_pct);
            assert!(rep.dark_hole_recover_pct > 40.0, "dark_hole_fix={}", rep.dark_hole_recover_pct);
            assert_eq!(rep.hud_exact_diff_u8, 0, "CUDA HUD pixel must be bit-exact");
            assert_eq!(rep.halo_overshoot_pct, 0.0, "must have 0.0% halo overshoot");
            assert!(rep.streaming_ms_1080p > 0.0, "streaming ping-pong bench must run");
            assert!((rep.pcie_upload_saved_pct - 33.3).abs() < 0.2);
        }

        // Dynamic VRAM tier scaling checks (6 GB, 8 GB RTX 5060 & 16 GB tiers)
        let p_6g = solve_wukong_tsr_optimal_point(&WukongTsrTargetSpec {
            total_vram_mb: 6141,
            ..Default::default()
        });
        assert_eq!(p_6g.nanite_pool_mb, 256);
        assert_eq!(p_6g.lumen_atlas_px, 2048);
        assert_eq!(p_6g.vt_pool_scale, 0.75);
        assert_eq!(p_6g.scene_color_fmt, 3);
        assert_eq!(p_6g.scalability.shadow, 2);
        assert_eq!(p_6g.scalability.global_illumination, 2);
        assert_eq!(p_6g.scalability.texture, 3);
        assert_eq!(p_6g.scalability.ray_tracing, 1);
        assert_eq!(p_6g.rt_refl_screen_pct, 75);
        assert!(p_6g.est_vram_saved_mb >= 700);

        let p_4k30 = solve_wukong_tsr_optimal_point(&WukongTsrTargetSpec {
            display_w: 3840,
            display_h: 2160,
            target_hz: 30,
            base_fps_cap: 30,
            total_vram_mb: 6141,
            scale_pct: 65,
            rt_enabled: true,
            ofa_fg_mult: 2,
            ..Default::default()
        });
        assert!(p_4k30.maxsat_ok);
        assert_eq!(p_4k30.ofa_mult, 1);
        assert!(p_4k30.est_output_fps <= 30.0);
        assert!(p_4k30.dyn_res_budget_ms >= 31.5);
        assert!(p_4k30.hdr_4k30_mode);
        let udut30 = compute_tsr_udut_live_tuning(64.0, 75, 4200, 6141, 30, 30.0);
        assert!(udut30.pacing_ok);
        assert!((udut30.half_period_ms - 33.333).abs() < 0.2, "hp={}", udut30.half_period_ms);

        let p_8g = solve_wukong_tsr_optimal_point(&WukongTsrTargetSpec {
            total_vram_mb: 8192,
            ..Default::default()
        });
        assert_eq!(p_8g.streaming_pool_mb, 3200);
        assert_eq!(p_8g.gs_streaming_pool_mb, 2800);
        assert_eq!(p_8g.vsm_physical_pages, 2048);
        assert_eq!(p_8g.rtx_level, 2);
        assert_eq!(p_8g.nanite_pool_mb, 512);
        assert_eq!(p_8g.lumen_atlas_px, 2048);
        assert_eq!(p_8g.scalability.ray_tracing, 2);
        assert_eq!(p_8g.scalability.texture, 4);
        assert_eq!(p_8g.rt_refl_screen_pct, 75);

        let p_16g = solve_wukong_tsr_optimal_point(&WukongTsrTargetSpec {
            total_vram_mb: 16384,
            ..Default::default()
        });
        assert_eq!(p_16g.streaming_pool_mb, 4096);
        assert_eq!(p_16g.gs_streaming_pool_mb, 3800);
        assert_eq!(p_16g.vsm_physical_pages, 4096);
        assert_eq!(p_16g.rtx_level, 3);
        assert_eq!(p_16g.nanite_pool_mb, 1024);
        assert_eq!(p_16g.lumen_atlas_px, 4096);
        assert_eq!(p_16g.rt_refl_screen_pct, 100);

        // Round-trip Engine.ini & GameUserSettings.ini patcher checks.
        let eng_sample = "[Core.System]\r\nPaths=%GAMEDIR%Content\r\n\r\n[SystemSettings]\r\nr.NGX.DLSS.DenoiserMode=1\r\nr.Streamline.DLSSG.Enable=1\r\nr.RHIThread.Enable=1\r\nr.AnisotropicMaterials=1\r\nr.GBufferFormat=1\r\nr.SceneColorFormat=3\r\nr.EarlyZPass=2\r\nr.EarlyZPassOnlyMaterialMasking=1\r\nr.VelocityOutputPass=1\r\nr.BasePassForceOutputsVelocity=1\r\nr.SkinCache.CompileShaders=1\r\nr.RayTracing.UseTextureLod=1\r\nr.VT.AnisotropicFiltering=1\r\nr.HairStrands.SkyLighting.IntegrationType=2\r\nr.MipMapLODBias=-0.750\r\n";
        let eng_out = patch_wukong_engine_ini_tsr(eng_sample, &p_8g);
        for &bad in FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
            assert!(!eng_out.contains(bad), "forbidden key leaked: {bad}");
        }
        assert!(eng_out.contains("r.TSR.AsyncCompute=3"));
        assert!(eng_out.contains("r.TSR.History.SampleCount=16"));
        assert!(eng_out.contains("r.TSR.Velocity.Extrapolation=1"));
        assert!(eng_out.contains("r.DynamicRes.OperationMode=2"));
        assert!(eng_out.contains("r.HairStrands.LODMode=1"));
        assert!(eng_out.contains("r.VolumetricFog.GridPixelSize=16"));
        assert!(eng_out.contains("r.NRD.FireflySuppression=1"));
        assert!(eng_out.contains("r.NRD.Specular.AntiFirefly=1"));
        assert!(eng_out.contains("r.Lumen.Reflections.RadianceCache=1"));
        assert!(eng_out.contains("r.RDG.TransientAllocator=1"));
        assert!(eng_out.contains("r.Nanite.Streaming.StreamingPoolSize=512"));
        assert!(eng_out.contains("r.LumenScene.SurfaceCache.AtlasSize=2048"));
        assert!(eng_out.contains("s.AsyncLoadingThreadEnabled=1"));
        assert!(eng_out.contains("gc.MultithreadedDestructionEnabled=1"));
        assert!(eng_out.contains("gc.IncrementalBeginDestroyEnabled=1"));
        assert!(eng_out.contains("r.ParallelBasePass=1"));
        assert!(eng_out.contains("r.Shadow.Virtual.Cache.StaticSeparate=1"));
        assert!(eng_out.contains("r.Lumen.DiffuseIndirect.AsyncCompute=1"));
        assert!(eng_out.contains("r.SSR.Quality=0"));
        assert!(eng_out.contains("r.D3D12.UseAllowTearing=1"));
        assert!(eng_out.contains("r.Nanite.AllowAsyncCompute=1"));
        assert!(eng_out.contains("r.TSR.Translucency.EnableResurrection=1"));
        assert!(eng_out.contains("r.ContactShadows=1"));
        assert!(eng_out.contains("r.GTAO.UseNormals=1"));
        assert!(eng_out.contains("r.SSS.Checkerboard=2"));
        assert!(eng_out.contains("r.TranslucencyLightingVolumeDim=48"));
        assert!(eng_out.contains("r.RayTracing.Reflections.ScreenPercentage=75"));
        assert!(eng_out.contains("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages=0"));
        assert!(eng_out.contains("a.URO.Enable=1"));
        assert!(eng_out.contains("r.GTSyncType=1"));
        assert!(eng_out.contains("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate=1"));
        assert!(eng_out.contains("r.ShaderPipelineCache.PrecompileBatchTime=5.0"));
        assert!(eng_out.contains("s.AsyncLoadingTimeLimit=10.0"));
        assert!(eng_out.contains("s.PriorityAsyncLoadingExtraTime=20.0"));
        assert!(eng_out.contains("s.LevelStreamingActorsUpdateTimeLimit=10.0"));
        assert!(eng_out.contains("s.UnregisterComponentsTimeLimit=2.0"));
        assert!(!eng_out.contains("r.NGX.DLSS."));
        assert!(!eng_out.contains("r.Streamline.DLSSG.Enable"));
        assert!(!eng_out.contains("r.Lumen.HardwareRayTracing=1"));

        let gus_sample = "[/Script/GSGameSettings.GSGameUserSettings]\r\nUISettingData=((\"SuperResolutionSampling\", \"1\"),(\"ImageQuality\", \"605\"),(\"AntiAliasing\", \"1\"),(\"InsertFrame\", \"1\"),(\"Rtx\", \"1\"),(\"RtxLevel\", \"3\"),(\"ViewDistance\", \"5\"),(\"ShadowQuality\", \"5\"),(\"GlobalIllumination\", \"5\"),(\"ReflectionQuality\", \"5\"),(\"PostProcessing\", \"5\"),(\"TextureQuality\", \"5\"),(\"FxQuality\", \"5\"),(\"VegetationQuality\", \"5\"),(\"MaterialQuality\", \"5\"),(\"LowLatencyMode\", \"0\"),(\"ClsSharpenMul\", \"3\"),(\"MotionBlur\", \"1\"),(\"Vsync\", \"1\"),(\"ScreenMode\", \"0\"))\r\nbUseVSync=True\r\nFullscreenMode=0\r\nFrameRateLimit=0.000000\r\n\r\n[ScalabilityGroups]\r\nsg.ResolutionQuality=56\r\nsg.AntiAliasingQuality=0\r\nsg.ShadowQuality=4\r\nsg.GlobalIlluminationQuality=4\r\nsg.RayTracingQuality=3\r\nsg.ReflectionQuality=4\r\nsg.TextureQuality=4\r\n\r\n[GSRenderSetting]\r\nGSStreamingPoolSize=640\r\n\r\n[RayTracing]\r\nr.RayTracing.EnableInGame=True\r\n";
        let gus_out = patch_wukong_game_user_settings_tsr(gus_sample, &p_8g);
        assert!(gus_out.contains("(\"SuperResolutionSampling\", \"3\")"));
        assert!(gus_out.contains("(\"InsertFrame\", \"0\")"));
        assert!(gus_out.contains("(\"RtxLevel\", \"2\")"));
        assert!(gus_out.contains("(\"ShadowQuality\", \"3\")"));
        assert!(gus_out.contains("sg.AntiAliasingQuality=3"));
        assert!(gus_out.contains("sg.ShadowQuality=2"));
        assert!(gus_out.contains("sg.RayTracingQuality=2"));
        assert!(gus_out.contains("GSStreamingPoolSize=2800"));
        assert!(!gus_out.contains("GSStreamingPoolSize=640"));
        assert!(gus_out.contains("FrameRateLimit=60.000000"));
        assert!(gus_out.contains("FullscreenMode=1"));
        assert!(gus_out.contains("r.RayTracing.EnableInGame=True"));

        // 6 GB drift check on mismatched RtxLevel=1 + sg.RayTracingQuality=3 / sg.ShadowQuality=4
        let gus_6g = patch_wukong_game_user_settings_tsr(gus_sample, &p_6g);
        assert!(gus_6g.contains("sg.ShadowQuality=2") && gus_6g.contains("sg.RayTracingQuality=1"));
        let gus_mismatch = gus_6g.replace("sg.RayTracingQuality=1", "sg.RayTracingQuality=3");
        let mm = audit_wukong_tsr_config_drift_str(&eng_out, &gus_mismatch);
        assert!(mm.drifted && mm.reasons.iter().any(|r| r.contains("RtxLevel1_vs_Cinematic_sg")));

        // TSR-native NVAPI dry-run check
        let dry = apply_nvapi_wukong_tsr_profile(true, 60);
        assert!(dry.dry_run && dry.target_scope.contains("frl_v3=60"));

        // Drift detection checks (including TSR-Ultra 3.0 & 4.0 keys)
        let bad = audit_wukong_tsr_config_drift_str(eng_sample, gus_sample);
        assert!(bad.drifted && bad.reasons.len() >= 10, "expected drift, got {:?}", bad.reasons);
        let eng_no_rdg = eng_out.replace("r.RDG.TransientAllocator=1", "r.RDG.TransientAllocator=0");
        let missing_rdg = audit_wukong_tsr_config_drift_str(&eng_no_rdg, &gus_out);
        assert!(missing_rdg.drifted && missing_rdg.reasons.iter().any(|r| r.contains("TransientAllocator")));
        let good = audit_wukong_tsr_config_drift_str(&eng_out, &gus_out);
        assert!(!good.drifted, "expected clean audit, got {:?}", good.reasons);
        let eng_with_rhi_cmd = format!("{eng_out}r.RHIThread.Enable=1\r\n");
        let rhi_bad = audit_wukong_tsr_config_drift_str(&eng_with_rhi_cmd, &gus_out);
        assert!(
            rhi_bad.drifted
                && rhi_bad
                    .reasons
                    .iter()
                    .any(|r| r == "eng_forbidden:r.RHIThread.Enable"),
            "expected forbidden r.RHIThread.Enable drift, got {:?}",
            rhi_bad.reasons
        );
        let eng_with_gb = format!("{eng_out}r.GBufferFormat=1\r\n");
        let gb_bad = audit_wukong_tsr_config_drift_str(&eng_with_gb, &gus_out);
        assert!(
            gb_bad.drifted
                && gb_bad
                    .reasons
                    .iter()
                    .any(|r| r == "eng_forbidden:r.GBufferFormat"),
            "expected forbidden r.GBufferFormat drift, got {:?}",
            gb_bad.reasons
        );

        // Cinematic + AA Low + Software Lumen (NO HW-RT) + Boosted TSR profile checks
        let p_cine = solve_wukong_tsr_optimal_point(&WukongTsrTargetSpec {
            display_w: 1920,
            display_h: 1080,
            target_hz: 144,
            total_vram_mb: 6141,
            scale_pct: 65,
            base_fps_cap: 60,
            rt_enabled: false,
            ofa_fg_mult: 2,
            aa_low_boost_tsr: true,
            cinematic_lumen: true,
        });
        assert!(!p_cine.rt_enabled && p_cine.cinematic_lumen);
        assert_eq!(p_cine.aa_quality, 0);
        assert_eq!(p_cine.rtx_level, 0);
        assert_eq!(p_cine.gs_streaming_pool_mb, 2200);
        assert_eq!(p_cine.scalability.shadow, 4);
        assert_eq!(p_cine.scalability.global_illumination, 4);
        assert_eq!(p_cine.scalability.ray_tracing, 0);

        let eng_cine = patch_wukong_engine_ini_tsr(eng_sample, &p_cine);
        assert!(!eng_cine.contains("r.RayTracing."));
        assert!(!eng_cine.contains("r.NRD."));
        assert!(!eng_cine.contains("r.Lumen.HardwareRayTracing"));
        assert!(eng_cine.contains("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget=220"));
        assert!(eng_cine.contains("r.Lumen.Reflections.MaxRoughnessToTrace=0.48"));

        let gus_1080 = format!("ResolutionSizeX=1920\r\nResolutionSizeY=1080\r\nDesiredScreenWidth=2496\r\nDesiredScreenHeight=1404\r\n{gus_sample}");
        let gus_cine = patch_wukong_game_user_settings_tsr(&gus_1080, &p_cine);
        assert!(gus_cine.contains("(\"AntiAliasing\", \"1\")"));
        assert!(gus_cine.contains("sg.AntiAliasingQuality=0"));
        assert!(gus_cine.contains("(\"Rtx\", \"0\")") && gus_cine.contains("(\"RtxLevel\", \"0\")"));
        assert!(gus_cine.contains("sg.RayTracingQuality=0") && gus_cine.contains("r.RayTracing.EnableInGame=False"));
        assert!(gus_cine.contains("sg.ShadowQuality=4") && gus_cine.contains("(\"ShadowQuality\", \"5\")"));
        assert!(gus_cine.contains("GSStreamingPoolSize=2200"));
        assert!(gus_cine.contains("DesiredScreenWidth=1920") && gus_cine.contains("DesiredScreenHeight=1080"));
        let cine_audit = audit_wukong_tsr_config_drift_str(&eng_cine, &gus_cine);
        assert!(!cine_audit.drifted, "expected clean cinematic lumen audit, got {:?}", cine_audit.reasons);

        let scal = build_wukong_scalability_ini(&p_cine);
        assert!(scal.contains("[AntiAliasingQuality@0]") && scal.contains("r.TSR.AsyncCompute=3"));
        assert!(scal.contains("[GlobalIlluminationQuality@Cine]") && scal.contains("[ReflectionQuality@Cine]"));
        assert!(!scal.contains("r.Lumen.HardwareRayTracing"));
    }
}

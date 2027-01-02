//! ArkBoost v2.13.0 — Coupled Weighted MaxSAT Solver & Plan Synthesis.
//!
//! `fan_out = 5`: `crate::ark_boost_probe`, `crate::ark_boost_types`,
//! `crate::deep_entropy_stream`, `crate::sat_maxsat_ext`, `crate::ue5_boost_stoch`.

use crate::ark_boost_probe::{detect_active_ark_map_hint, load_ark_ingame_prefs};
use crate::ark_boost_types::*;
use crate::sat_maxsat_ext::{hsat_mx_encode_cardinality, hsat_mx_solve_maxsat_hybrid, HsatCardKind};

#[allow(clippy::too_many_arguments)]
pub(crate) fn ark_estimate_vram_mb(
    tier: ArkGpuTier,
    disp_w: u32,
    disp_h: u32,
    scale_pct: u32,
    stream_pool_mb: u32,
    nanite_pool_mb: u32,
    vsm_pages: u32,
    atlas_px: u32,
    fp16_history: bool,
    vol_clouds: bool,
    vol_fog: bool,
    global_sdf_res: u32,
    card_max_res: u32,
    lumen_gi_method: u32,
) -> u64 {
    let base_engine = if tier <= ArkGpuTier::Tier1Budget2Tflop { 720u64 } else { 1_050u64 };
    let out_mp = ((disp_w as f64 * disp_h as f64) / (1920.0 * 1080.0)).clamp(0.45, 8.5);
    let out_rt_mb = out_mp * if fp16_history { 160.0 } else { 96.0 };
    let int_rt_mb = out_mp * (scale_pct as f64 / 100.0).powi(2) * 380.0;
    let vol_mb = if vol_clouds { 140.0 } else { 0.0 } + if vol_fog { 85.0 } else { 0.0 };
    let vsm_mb = (vsm_pages as u64 / 8).max(48);
    let atlas_mb = ((atlas_px as u64 * atlas_px as u64) / 43_690).max(24);
    let sdf_delta_mb: i64 = if lumen_gi_method == 0 {
        -110
    } else if global_sdf_res <= 128 {
        -64
    } else if global_sdf_res >= 384 {
        220
    } else {
        0
    };
    let card_delta_mb: i64 = if lumen_gi_method == 0 {
        0
    } else if card_max_res <= 128 {
        -32
    } else if card_max_res >= 512 {
        96
    } else {
        0
    };
    let raw = base_engine as i64
        + stream_pool_mb as i64
        + nanite_pool_mb as i64
        + vsm_mb as i64
        + atlas_mb as i64
        + (out_rt_mb + int_rt_mb + vol_mb).round() as i64
        + sdf_delta_mb
        + card_delta_mb;
    raw.max(512) as u64
}

pub(crate) fn ark_compute_usable_vram_mb(audit: &ArkHostAudit) -> (bool, u64, u64, u64) {
    let is_uma = audit.is_integrated || audit.vram_mb <= 1024 || is_known_uma_adapter_name(&audit.gpu_name);
    let ram_mb = audit.ram_mb.max(4_096);
    let base_vram_mb = if is_uma {
        let cap = if ram_mb <= 8_500 {
            2_560
        } else if ram_mb <= 12_500 {
            4_096
        } else {
            (ram_mb / 2).clamp(2_048, 16_384)
        };
        audit.vram_mb.max((ram_mb / 3).min(cap))
    } else if audit.live_vram_budget_mb >= 1_536 {
        if audit.vram_mb >= 1_536 {
            audit.live_vram_budget_mb.min(audit.vram_mb)
        } else {
            audit.live_vram_budget_mb
        }
    } else {
        audit.vram_mb.max(2_048)
    };
    let desktop_vram_reserved_mb = if !is_uma && audit.live_vram_usage_mb > 768 {
        (audit.live_vram_usage_mb - 512).min(base_vram_mb / 3)
    } else if is_uma && audit.live_vram_usage_mb > 1_024 {
        (audit.live_vram_usage_mb - 768).min(base_vram_mb / 4)
    } else {
        0
    };
    let usable_vram_mb = base_vram_mb
        .saturating_sub(if is_uma { 512 } else { 640 })
        .saturating_sub(desktop_vram_reserved_mb)
        .max(1_280);
    (is_uma, base_vram_mb, usable_vram_mb, desktop_vram_reserved_mb)
}

/// Backwards-compatible wrapper defaulting Frame Generation to `ArkFrameGenMode::Auto`.
pub fn solve_ark_boost_plan_for(
    audit: &ArkHostAudit,
    mode: ArkBoostMode,
    policy: ArkPolicyMode,
    requested_upscaler: ArkUpscaler,
) -> ArkBoostPlan {
    solve_ark_boost_plan_full(audit, mode, policy, requested_upscaler, ArkFrameGenMode::Auto)
}

/// Solves the optimal ARK: Survival Ascended (UE 5.5) operating point via `hsat_mx_solve_maxsat_hybrid`,
/// incorporating `HyperPath` Lumen reuse parameters and Optical Flow / Dual-GPU Offload VRR cadence.
pub fn solve_ark_boost_plan_full(
    audit: &ArkHostAudit,
    mode: ArkBoostMode,
    policy: ArkPolicyMode,
    requested_upscaler: ArkUpscaler,
    fg_mode: ArkFrameGenMode,
) -> ArkBoostPlan {
    solve_ark_boost_plan_with_lumen(audit, mode, policy, requested_upscaler, fg_mode, ArkLumenQuality::Auto)
}

/// Solver-integrated variant that applies `lumen_quality` **before** the 3D MaxSAT/Pareto solve
/// so saved/added Lumen GPU and VRAM cost automatically adjusts resolution scale, FPS, and HV.
pub fn solve_ark_boost_plan_with_lumen(
    audit: &ArkHostAudit,
    mode: ArkBoostMode,
    policy: ArkPolicyMode,
    requested_upscaler: ArkUpscaler,
    fg_mode: ArkFrameGenMode,
    lumen_quality: ArkLumenQuality,
) -> ArkBoostPlan {
    solve_ark_boost_plan_opts(
        audit,
        &ArkSolveOpts {
            mode,
            policy,
            upscaler: requested_upscaler,
            fg_mode,
            lumen_quality,
            ..ArkSolveOpts::default()
        },
    )
}

/// Exact non-dominated 3D Pareto filter maximizing `(Clarity, FrameHeadroom, VramMargin)`.
pub(crate) fn filter_pareto_frontier_3d(pts: &[(f64, f64, f64)]) -> Vec<(f64, f64, f64)> {
    let mut out = Vec::new();
    for (i, &p) in pts.iter().enumerate() {
        let dominated = pts.iter().enumerate().any(|(j, &q)| {
            if i == j {
                return false;
            }
            q.0 >= p.0 - 1e-12
                && q.1 >= p.1 - 1e-12
                && q.2 >= p.2 - 1e-12
                && (q.0 > p.0 + 1e-12 || q.1 > p.1 + 1e-12 || q.2 > p.2 + 1e-12)
        });
        if !dominated && !out.iter().any(|&(a, b, c): &(f64, f64, f64)| (a - p.0).abs() < 1e-9 && (b - p.1).abs() < 1e-9 && (c - p.2).abs() < 1e-9) {
            out.push(p);
        }
    }
    out
}

/// Full ArkBoost v2.10.0 coupled multi-subsystem solver supporting `--keep-all-on`,
/// `--respect-ingame`, map-biome weighting, pre-launch desktop VRAM reservation, thermal
/// throttle scaling, 37-var MaxSAT with full wire-back, vendor upscaler sweet-spot snapping,
/// self-healing log calibration, and multi-subsystem 3D Pareto frontier.
pub fn solve_ark_boost_plan_opts(audit: &ArkHostAudit, opts: &ArkSolveOpts) -> ArkBoostPlan {
    let mode = opts.mode;
    let policy = opts.policy;
    let requested_upscaler = opts.upscaler;
    let fg_mode = opts.fg_mode;
    let lumen_quality = opts.lumen_quality;
    let map_biome = opts
        .map_hint
        .as_deref()
        .map(classify_ark_map_biome)
        .or_else(|| {
            detect_active_ark_map_hint(&audit.config_dir, audit.game_root.as_deref())
                .map(|m| classify_ark_map_biome(&m))
        })
        .unwrap_or(ArkMapBiome::Generic);
    let (upscaler, upscaler_fallback) =
        sanitize_upscaler_for_gpu(requested_upscaler, &audit.gpu_name, audit.gpu_vendor);
    let tier = match mode {
        ArkBoostMode::Auto => audit.tier,
        ArkBoostMode::PerceivedEpic1Tflop => ArkGpuTier::Tier0Ultra1Tflop,
        ArkBoostMode::MaxFps1Tflop => ArkGpuTier::Tier1Budget2Tflop,
        ArkBoostMode::BalancedApuMid => ArkGpuTier::Tier2ApuMid6Gb,
        ArkBoostMode::EpicHighEnd => ArkGpuTier::Tier4Enthusiast16Gb,
        ArkBoostMode::BeyondEpic35Tf => ArkGpuTier::Tier5Flagship35Tf,
        ArkBoostMode::Tv4k30Hdr => audit.tier,
    };
    let is_perceived_epic_1tf = mode == ArkBoostMode::PerceivedEpic1Tflop
        || (mode == ArkBoostMode::Auto && audit.tier == ArkGpuTier::Tier0Ultra1Tflop);
    let is_max_fps_1tf = mode == ArkBoostMode::MaxFps1Tflop;
    let is_flagship_35tf = tier == ArkGpuTier::Tier5Flagship35Tf;
    let hdr4k30 = mode == ArkBoostMode::Tv4k30Hdr;
    let (is_uma, base_vram_mb, raw_usable_vram_mb, desktop_vram_reserved_mb) =
        ark_compute_usable_vram_mb(audit);

    // Mod-list & active save-world complexity VRAM reservation (prevents modded Keep-All-ON OOM)
    let mods_gb_mb = if audit.curseforge_mods_gb.is_finite() && audit.curseforge_mods_gb > 0.0 {
        (audit.curseforge_mods_gb * 64.0).round().clamp(0.0, 16_384.0) as u64
    } else {
        0
    };
    let mut mod_vram_reserved_mb = ((audit.curseforge_mod_count as u64)
        .saturating_mul(28)
        .saturating_add(mods_gb_mb)
        .saturating_add(if audit.active_save_mb >= 100.0 {
            192
        } else if audit.active_save_mb >= 40.0 {
            96
        } else {
            0
        }))
    .min(base_vram_mb / 5);
    if opts.profile == ArkGameplayProfile::ModdedHeavy {
        mod_vram_reserved_mb = mod_vram_reserved_mb.max(512.min(base_vram_mb / 5));
    }

    // Closed-loop session calibration intake (including self-healing ShooterGame.log hangs & FPS factor)
    let mut usable_vram_mb = raw_usable_vram_mb.saturating_sub(mod_vram_reserved_mb).max(1_280);
    let mut calib_applied = false;
    let mut calib_quality_boost = 0i64;
    let mut log_gpu_hang_heal = false;
    let mut host_fps_calib: Option<f32> = None;
    if let Some(cal) = &audit.session_calib {
        if cal.log_gpu_hangs > 0 {
            log_gpu_hang_heal = true;
        }
        if cal.spill_events > 0 || cal.peak_vram_pct >= 93.0 || cal.log_gpu_hangs > 0 {
            usable_vram_mb = ((usable_vram_mb as f64) * 0.88).round().max(1_280.0) as u64;
            calib_applied = true;
        } else if cal.peak_vram_pct > 15.0 && cal.peak_vram_pct <= 70.0 && cal.spill_events == 0 && cal.log_gpu_hangs == 0 {
            calib_quality_boost = 5;
            calib_applied = true;
        }
        if cal.fps_calib_factor.is_finite()
            && (0.60..=1.35).contains(&cal.fps_calib_factor)
            && (cal.fps_calib_factor - 1.0).abs() >= 0.04
        {
            host_fps_calib = Some(cal.fps_calib_factor);
            calib_applied = true;
        }
        // Wasserstein-DRO worst-case 1%-low VRAM safety margin (deterministic seed; only active with session_calib).
        let p01_ratio = (cal.p01_low_fps / cal.avg_fps.max(1.0)).clamp(0.3, 1.0) as f64;
        let vram_m = (1.0 - (cal.peak_vram_pct as f64 / 100.0)).clamp(0.0, 1.0);
        let mut dro_rng = crate::deep_entropy_stream::DeepEntropyStream::from_seed_bytes([0xA5; 32], "ark_dro", false);
        let dro = crate::ue5_boost_stoch::eval_ue5_dro_profile(0.70, 0.65, vram_m, cal.spill_events, p01_ratio, &mut dro_rng);
        if dro.spill_risk_prob >= 0.35 {
            usable_vram_mb = ((usable_vram_mb as f64) * 0.96).round().max(1_280.0) as u64;
            calib_applied = true;
        }
    }

    // Resolve user in-game preferences & feature locks
    let loaded_prefs = if opts.respect_ingame {
        Some(
            opts.ingame_prefs
                .clone()
                .unwrap_or_else(|| load_ark_ingame_prefs(&audit.config_dir)),
        )
    } else {
        opts.ingame_prefs.clone()
    };
    let resolve_lock = |explicit: ArkFeatureToggle, ingame_on: Option<bool>| -> ArkFeatureToggle {
        if explicit != ArkFeatureToggle::Auto {
            explicit
        } else if opts.keep_all_on || (opts.respect_ingame && ingame_on == Some(true)) {
            ArkFeatureToggle::On
        } else if opts.respect_ingame && ingame_on == Some(false) {
            ArkFeatureToggle::Off
        } else {
            ArkFeatureToggle::Auto
        }
    };
    let mut clouds_lock = resolve_lock(opts.clouds, loaded_prefs.as_ref().and_then(|p| p.volumetric_clouds));
    if opts.profile == ArkGameplayProfile::Pvp
        && opts.clouds == ArkFeatureToggle::Auto
        && !opts.keep_all_on
    {
        clouds_lock = ArkFeatureToggle::Off;
    }
    let eff_bias = if !opts.bias_explicit && opts.quality_bias == ArkQualityBias::Balanced {
        match opts.profile {
            ArkGameplayProfile::Pvp | ArkGameplayProfile::BossRaid => ArkQualityBias::Performance,
            ArkGameplayProfile::PveScenic => ArkQualityBias::Quality,
            _ => ArkQualityBias::Balanced,
        }
    } else {
        opts.quality_bias
    };
    let fog_lock = resolve_lock(opts.fog, loaded_prefs.as_ref().and_then(|p| p.volumetric_fog));
    let interact_ingame = loaded_prefs
        .as_ref()
        .and_then(|p| match (p.foliage_interaction, p.fluid_interaction) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        });
    let interact_lock = resolve_lock(opts.interactions, interact_ingame);
    let async_compute = if log_gpu_hang_heal || tier <= ArkGpuTier::Tier1Budget2Tflop || is_max_fps_1tf || is_perceived_epic_1tf {
        false
    } else {
        audit.async_compute_safe
    };

    let clean_hz = if audit.display_hz.is_finite() && audit.display_hz >= 23.0 {
        audit.display_hz.clamp(23.0, 540.0)
    } else {
        60.0
    };
    let clean_est_tf = if audit.est_tflops.is_finite() && audit.est_tflops > 0.1 {
        audit.est_tflops
    } else {
        1.0
    };
    let disp_w = if hdr4k30 { 3840 } else { audit.display_w.max(800) };
    let disp_h = if hdr4k30 { 2160 } else { audit.display_h.max(600) };
    let out_mp = (disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0);
    let thermal_tr = audit
        .thermal_throttle_ratio
        .filter(|v| v.is_finite() && *v > 0.3 && *v < 0.92);
    let eff_tf = (audit
        .measured_tflops
        .filter(|v| v.is_finite() && *v > 0.05)
        .unwrap_or(clean_est_tf)
        * thermal_tr.unwrap_or(1.0)
        * host_fps_calib.unwrap_or(1.0))
        .clamp(0.4, 250.0);

    // Base ASA preset parameters per tier
    let (mut min_s, mut max_s, mut fps_cap, mut probe_ds, mut trace_b, mut atlas_px, refl_ds, mut refl_rough,
         mut p_acc, mut r_acc, mut vsm_pages, mut smrt_rays, mut vol_clouds, mut cloud_steps, mut cloud_shadow,
         mut vol_fog, mut fog_px, mut fog_z, mut nanite_edge, mut nanite_pool, mut stream_temp,
         mut vt_scale, vt_up, aniso, zero_gpu, mut allow_fp16, mut wpo_dist, mut fol_lod,
         mut fol_interact, mut fluid_interact) = match tier {
        ArkGpuTier::Tier0Ultra1Tflop => (
            35u32, 52u32, 30u32, 32u32, 64u32, 1024u32, 2u32, 0.25f32,
            16u32, 16u32, 512u32, 1u32, false, 16u32, false,
            false, 24u32, 32u32, 2.50f32, 192u32, 24u32,
            0.50f32, 2u32, 8u32, true, false, 1800u32, 0.70f32,
            false, false,
        ),
        ArkGpuTier::Tier1Budget2Tflop => (
            40, 58, 36, 32, 96, 1024, 2, 0.30,
            14, 14, 768, 2, false, 20, false,
            false, 20, 48, 2.25, 256, 32,
            0.65, 2, 16, true, false, 2200, 0.75,
            false, false,
        ),
        ArkGpuTier::Tier2ApuMid6Gb => (
            50, 67, 60, 16, 180, 2048, 2, 0.45,
            12, 14, 1536, 2, true, 32, false,
            true, 16, 64, 1.50, 384, 64,
            0.85, 4, 16, false, false, 4000, 0.90,
            true, true,
        ),
        ArkGpuTier::Tier3UpperMid10Gb => (
            56, 75, 60, 16, 240, 4096, 2, 0.52,
            12, 16, 2048, 4, true, 48, true,
            true, 12, 64, 1.25, 512, 96,
            1.00, 6, 16, false, false, 6000, 1.00,
            true, true,
        ),
        ArkGpuTier::Tier4Enthusiast16Gb => (
            62, 75, (clean_hz.round() as u32).clamp(60, 540), 16, 320, 4096, 1, 0.60,
            14, 18, 4096, 4, true, 64, true,
            true, 8, 128, 1.00, 768, 128,
            1.25, 8, 16, false, true, 8500, 1.00,
            true, true,
        ),
        ArkGpuTier::Tier5Flagship35Tf => {
            let (f_atlas, f_vsm, f_nanite_pool, f_nanite_edge, f_trace, f_vt, f_temp) =
                if base_vram_mb >= 20_000 {
                    (8192u32, 8192u32, 1536u32, 0.50f32, 600u32, 2.00f32, 512u32)
                } else if base_vram_mb >= 15_000 {
                    (4096, 6144, 1024, 0.65, 480, 1.50, 256)
                } else {
                    (4096, 4096, 768, 0.75, 420, 1.25, 192)
                };
            let f_probe = if eff_tf >= 50.0 { 8u32 } else { 16u32 };
            let f_clouds = if eff_tf >= 50.0 { 128u32 } else { 96u32 };
            let f_fog_px = if eff_tf >= 50.0 { 4u32 } else { 8u32 };
            let f_fog_z = if eff_tf >= 50.0 { 192u32 } else { 128u32 };
            (
                75u32, 100u32, (clean_hz.round() as u32).clamp(60, 540), f_probe, f_trace, f_atlas, 1u32, 0.75f32,
                16u32, 18u32, f_vsm, 8u32, true, f_clouds, true,
                true, f_fog_px, f_fog_z, f_nanite_edge, f_nanite_pool, f_temp,
                f_vt, 16u32, 16u32, false, true, 16000u32, 1.35f32,
                true, true,
            )
        }
    };

    // Perceived-Epic 1–2TF mode keeps subtle volumetric haze & software Lumen bounce;
    // Max-FPS 1–2TF mode strips volumetrics completely and minimizes GI overhead.
    let mut lumen_gi_method = 1u32;
    let mut sp_disable_base_fog = false;
    let mut sp_grass_density = 1.0f32;
    let mut sp_grass_size = 1.0f32;
    if is_perceived_epic_1tf && !is_max_fps_1tf {
        vol_clouds = false;
        cloud_shadow = false;
        vol_fog = true;
        fog_px = 32;
        fog_z = 32;
        nanite_edge = 2.00;
        fol_lod = 0.85;
        wpo_dist = 2000;
        lumen_gi_method = 1;
    } else if is_max_fps_1tf {
        vol_clouds = false;
        cloud_steps = 12;
        cloud_shadow = false;
        vol_fog = false;
        fog_px = 32;
        fog_z = 32;
        nanite_edge = 2.75;
        fol_lod = 0.55;
        wpo_dist = 1200;
        fol_interact = false;
        fluid_interact = false;
        smrt_rays = 1;
        fps_cap = if clean_hz >= 115.0 { 40 } else { 45 };
        if policy == ArkPolicyMode::SinglePlayerMax {
            lumen_gi_method = 0; // Disable Lumen GI completely for maximum SP FPS
            sp_disable_base_fog = true;
            sp_grass_density = 0.35;
            sp_grass_size = 0.65;
        }
    } else if policy == ArkPolicyMode::SinglePlayerMax && tier <= ArkGpuTier::Tier1Budget2Tflop {
        vol_fog = false;
        sp_disable_base_fog = true;
        sp_grass_density = 0.55;
        sp_grass_size = 0.75;
    }

    // Resolution-aware scale bounds for 1440p / 4K targets
    if out_mp >= 3.2 {
        match tier {
            ArkGpuTier::Tier0Ultra1Tflop => { min_s = 35; max_s = 45; }
            ArkGpuTier::Tier1Budget2Tflop => { min_s = 35; max_s = 50; }
            ArkGpuTier::Tier2ApuMid6Gb => { min_s = 40; max_s = 56; }
            ArkGpuTier::Tier3UpperMid10Gb => { min_s = 45; max_s = 62; }
            ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf => {}
        }
    } else if out_mp >= 1.6 && matches!(tier, ArkGpuTier::Tier1Budget2Tflop | ArkGpuTier::Tier2ApuMid6Gb) {
        min_s = min_s.saturating_sub(5).max(35);
    }
    if thermal_tr.is_some() {
        min_s = min_s.saturating_sub(5).max(35);
    }

    // Continuous Roofline scaling across ALL tiers (including Tier 5)
    let bw_gbs = audit
        .measured_bw_gbs
        .filter(|v| v.is_finite() && *v > 5.0)
        .unwrap_or_else(|| estimate_ark_gpu_bw_gbs(eff_tf, base_vram_mb, is_uma))
        .clamp(10.0, 4_000.0);
    let rf_class = classify_ark_roofline(eff_tf, bw_gbs);
    let tf_norm = ((eff_tf - 1.0) / 30.0).clamp(0.0, 1.0);
    let bw_norm = (bw_gbs / 450.0).clamp(0.08, 2.5);
    let cont_tf_norm = (eff_tf / 25.0).clamp(0.04, 3.0);
    if !is_flagship_35tf {
        trace_b = ((trace_b as f32) * (0.85 + 0.30 * tf_norm)).round().clamp(48.0, 384.0) as u32;
    } else if bw_norm < 1.1 {
        atlas_px = atlas_px.min(4096);
    }

    match rf_class {
        ArkRooflineClass::BandwidthBound => {
            atlas_px = (atlas_px / 2).max(1024);
            vsm_pages = ((vsm_pages as f32 * 0.78).round() as u32).max(512);
            fog_px = (fog_px + 4).min(48);
            vt_scale = (vt_scale * 0.85).max(0.45);
            allow_fp16 = false;
        }
        ArkRooflineClass::ComputeBound => {
            if !is_flagship_35tf {
                probe_ds = 32;
                trace_b = ((trace_b as f32 * 0.85).round() as u32).max(48);
                refl_rough = (refl_rough - 0.06).max(0.20);
                nanite_edge = (nanite_edge + 0.25).min(3.0);
            }
        }
        ArkRooflineClass::Balanced => {}
    }

    // VRR / G-Sync & handheld cadence intelligence + battery guard
    if tier == ArkGpuTier::Tier1Budget2Tflop && clean_hz >= 115.0 {
        fps_cap = 40; // Exact 3:1 cadence on 120 Hz handhelds / laptops
    } else if matches!(tier, ArkGpuTier::Tier3UpperMid10Gb | ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf)
        && clean_hz >= 100.0
    {
        fps_cap = ((clean_hz.round() as u32).saturating_sub(3)).clamp(60, 537);
    }
    if mode == ArkBoostMode::Auto {
        if audit.sys_env.on_battery {
            fps_cap = if tier == ArkGpuTier::Tier0Ultra1Tflop { 30 } else { fps_cap.min(40) };
        }
        fps_cap = fps_cap.min((clean_hz.round() as u32).max(30));
    }
    if (audit.hdr10_active || hdr4k30) && !is_uma && usable_vram_mb >= 4_500 {
        allow_fp16 = true;
    }

    let mut final_cap = if hdr4k30 { 30 } else { fps_cap };
    let disp_hz = if hdr4k30 && audit.display_w < 3840 { 30.0 } else { clean_hz };

    // Optimal Optical Flow / Frame-Gen backend selection (100% BattlEye-safe external paths + optional engine FG)
    let suppress_auto_fg = (mode == ArkBoostMode::Auto && audit.sys_env.on_battery) || disp_hz < 55.0;
    let (optiflow_backend, optiflow_multiplier, optiflow_adapter_idx, optiflow_adapter_name) =
        if hdr4k30 || fg_mode == ArkFrameGenMode::Off {
            (ArkOptiFlowBackend::Off, 1u32, audit.selected_gpu_idx, audit.gpu_name.clone())
        } else if fg_mode == ArkFrameGenMode::InEngineFg {
            (ArkOptiFlowBackend::InEngineFsr3Fg, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
        } else if fg_mode == ArkFrameGenMode::External2x {
            if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
                (ArkOptiFlowBackend::DualGpuOffloadSm5, 2u32, si, sn.clone())
            } else if audit.gpu_vendor == GpuVendor::Nvidia && audit.nvof_silicon_available {
                (ArkOptiFlowBackend::NvidiaOfaSilicon, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            } else {
                (ArkOptiFlowBackend::SingleGpuSm5, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            }
        } else if suppress_auto_fg {
            (ArkOptiFlowBackend::Off, 1u32, audit.selected_gpu_idx, audit.gpu_name.clone())
        } else {
            // Auto: enable 2x Optical Flow on Tier 0/1 (30->60 FPS!) or on >=100 Hz rigs with Dual-GPU / OFA silicon
            if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
                let sec_tf = audit
                    .all_gpus
                    .iter()
                    .find(|g| g.index == si)
                    .map(|g| estimate_ark_gpu_tflops(&g.name, g.vendor, g.dedicated_vram_mb, g.shared_ram_mb, g.is_integrated))
                    .unwrap_or(1.0);
                let prefer_ofa = audit.gpu_vendor == GpuVendor::Nvidia
                    && audit.nvof_silicon_available
                    && sec_tf < 3.0;
                if prefer_ofa && disp_hz >= 100.0 {
                    (ArkOptiFlowBackend::NvidiaOfaSilicon, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
                } else if disp_hz >= 100.0 || tier <= ArkGpuTier::Tier1Budget2Tflop {
                    (ArkOptiFlowBackend::DualGpuOffloadSm5, 2u32, si, sn.clone())
                } else {
                    (ArkOptiFlowBackend::Off, 1u32, si, sn.clone())
                }
            } else if audit.gpu_vendor == GpuVendor::Nvidia && audit.nvof_silicon_available && disp_hz >= 100.0 {
                (ArkOptiFlowBackend::NvidiaOfaSilicon, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            } else if tier <= ArkGpuTier::Tier1Budget2Tflop {
                (ArkOptiFlowBackend::SingleGpuSm5, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            } else {
                (ArkOptiFlowBackend::Off, 1u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            }
        };

    // Exact VRR Frame-Gen Cadence Coupling: stay strictly inside G-Sync/FreeSync window!
    if optiflow_multiplier == 2 {
        final_cap = if disp_hz < 55.0 {
            ((disp_hz.round() as u32) / 2).max(12)
        } else if tier == ArkGpuTier::Tier0Ultra1Tflop {
            30
        } else if tier == ArkGpuTier::Tier1Budget2Tflop {
            if disp_hz >= 115.0 { 40 } else { 30 }
        } else if disp_hz >= 100.0 {
            let vrr_ceil = (disp_hz.round() as u32).saturating_sub(3);
            (vrr_ceil / 2).clamp(30, 268)
        } else {
            30
        };
    }
    let presented_fps_target = final_cap * optiflow_multiplier;

    let uma_total_ram_mb = if is_uma && audit.ram_mb > 0 {
        audit.ram_mb.saturating_add(if audit.vram_mb >= 1_024 { audit.vram_mb } else { 0 })
    } else {
        audit.ram_mb
    };
    let is_constrained_uma = is_uma && (tier <= ArkGpuTier::Tier1Budget2Tflop || uma_total_ram_mb <= 17_000);
    let logical_cores = if audit.logical_cores > 0 { audit.logical_cores } else { 8 };

    let mut stream_pool = if is_uma {
        let max_uma_pool = if uma_total_ram_mb > 0 && uma_total_ram_mb <= 8_500 {
            640
        } else if uma_total_ram_mb > 0 && uma_total_ram_mb <= 12_500 {
            1_024
        } else if uma_total_ram_mb <= 17_000 || tier <= ArkGpuTier::Tier1Budget2Tflop {
            1_536
        } else if uma_total_ram_mb >= 48_000 && tier >= ArkGpuTier::Tier3UpperMid10Gb {
            4_096
        } else {
            3_072
        };
        (usable_vram_mb / 3).clamp(if usable_vram_mb <= 2_048 { 256 } else { 512 }, max_uma_pool) as u32
    } else if is_flagship_35tf {
        let pool_basis = usable_vram_mb.min(base_vram_mb);
        let max_flagship_pool = if base_vram_mb >= 20_000 {
            10_240
        } else if base_vram_mb >= 15_000 {
            6_144
        } else {
            4_096
        };
        ((pool_basis as f32 * 0.34).round() as u32).clamp(2_048, max_flagship_pool)
    } else {
        let pool_basis = usable_vram_mb.min(base_vram_mb);
        let max_pool = if base_vram_mb >= 15_000 { 6_144 } else { 4_096 };
        ((pool_basis as f32 * 0.34).round() as u32).clamp(if usable_vram_mb <= 2_048 { 256 } else { 512 }, max_pool)
    };
    if usable_vram_mb <= 2_048 {
        nanite_pool = nanite_pool.min(128);
    }
    let mut flagship_vram_clamped = false;
    if is_flagship_35tf && (is_uma || usable_vram_mb < 8_000) {
        // Guard against OOM when BeyondEpic35Tf is manually forced on low-VRAM / iGPU hosts
        flagship_vram_clamped = true;
        allow_fp16 = false;
        vol_clouds = false;
        vol_fog = false;
        min_s = 40;
        max_s = 67;
        atlas_px = atlas_px.min(1024);
        vsm_pages = vsm_pages.min(512);
        smrt_rays = smrt_rays.min(2);
        nanite_pool = nanite_pool.min(128);
        stream_temp = stream_temp.min(24);
        stream_pool = stream_pool.min((usable_vram_mb / 5).clamp(256, 512) as u32);
    } else if is_flagship_35tf && !is_uma && base_vram_mb >= 11_500 {
        allow_fp16 = true;
    }

    // Hardware-adaptive UE 5.5 Chaos Physics & exact integer-harmonic Frame-Gen cadence
    // Evaluated AFTER `flagship_vram_clamped` so forced Ultra on low-VRAM/UMA never promotes to Flagship.
    let auto_physics_tier = if is_constrained_uma
        || flagship_vram_clamped
        || tier <= ArkGpuTier::Tier1Budget2Tflop
        || is_max_fps_1tf
        || audit.sys_env.on_battery
        || logical_cores <= 6
    {
        ArkPhysicsTier::CompactUma
    } else if (is_flagship_35tf && !flagship_vram_clamped)
        || (tier >= ArkGpuTier::Tier4Enthusiast16Gb && logical_cores >= 12)
    {
        ArkPhysicsTier::FlagshipHighRate
    } else {
        ArkPhysicsTier::BalancedParallel
    };
    let physics_tier = opts.physics_override.unwrap_or(auto_physics_tier);
    let chaos_async_physics = policy == ArkPolicyMode::SinglePlayerMax
        && !matches!(opts.async_physics_override, Some(ArkFeatureToggle::Off));
    let target_phys_hz: u32 = match physics_tier {
        ArkPhysicsTier::CompactUma => 60,
        ArkPhysicsTier::BalancedParallel => 120,
        ArkPhysicsTier::FlagshipHighRate => 180,
    };
    let base_fps = final_cap.max(12);
    let phys_harmonic_hz = if base_fps > 240 {
        let div = base_fps.div_ceil(240);
        (base_fps / div).clamp(60, 240)
    } else {
        let mut harm_mult = target_phys_hz.div_ceil(base_fps).clamp(1, 4);
        while harm_mult > 1 && base_fps.saturating_mul(harm_mult) > 240 {
            harm_mult -= 1;
        }
        base_fps.saturating_mul(harm_mult)
    };
    let phys_max_substep_dt = (1.0 / phys_harmonic_hz.clamp(30, 240) as f32).clamp(1.0 / 240.0, 1.0 / 30.0);
    let phys_max_delta_time = 0.050_000f32;
    // Guarantee `MaxSubsteps * MaxSubstepDeltaTime >= MaxPhysicsDeltaTime` (zero slow-motion on hitches).
    let phys_substeps = ((phys_max_delta_time / phys_max_substep_dt).ceil() as u32).clamp(2, 12);
    // UE 5.5 Quasi-PBD iterations (Position, Velocity, Projection) + Clustering PerAdvanceBreaksAllowed
    let (
        chaos_solver_iterations,
        chaos_pushout_iterations,
        chaos_projection_iterations,
        chaos_debris_budget,
        chaos_cloth_min_batch,
        chaos_rban_substeps,
        chaos_aabb_slice_sec,
        chaos_constraint_pool_warm,
    ) = match physics_tier {
        ArkPhysicsTier::CompactUma => (6u32, 1u32, 1u32, 8u32, 1_000u32, 1u32, 0.000_5f32, 256u32),
        ArkPhysicsTier::BalancedParallel => (8u32, 2u32, 1u32, 24u32, 500u32, 2u32, 0.001_0f32, 1_024u32),
        ArkPhysicsTier::FlagshipHighRate => (10u32, 3u32, 2u32, 64u32, 250u32, 4u32, 0.001_5f32, 2_048u32),
    };
    let chaos_use_manifolds = true;
    let chaos_sleep_enabled = true;
    let chaos_parallel_anim_blend = true;
    let shed_cosmetic_phys = is_max_fps_1tf
        || (opts.profile == ArkGameplayProfile::Pvp && tier <= ArkGpuTier::Tier1Budget2Tflop);
    let chaos_cloth_enabled = !shed_cosmetic_phys;
    let chaos_cloth_parallel = chaos_cloth_enabled && logical_cores >= 6;
    let chaos_rban_enabled = !shed_cosmetic_phys;
    let chaos_min_parallel_task_size = if logical_cores <= 6 {
        64u32
    } else if logical_cores <= 12 {
        32u32
    } else {
        16u32
    };
    let chaos_worker_threads = if audit.sys_env.has_asymmetric_l3 && audit.sys_env.vcache_ccd_mask != 0 {
        audit.sys_env.vcache_ccd_mask.count_ones().clamp(4, 16)
    } else if audit.topology.is_hybrid && audit.topology.p_core_threads > 0 {
        (audit.topology.p_core_threads as u32).clamp(2, 12)
    } else if audit.topology.is_hybrid && audit.topology.p_core_mask != 0 {
        audit.topology.p_core_mask.count_ones().clamp(2, 12)
    } else {
        logical_cores.saturating_sub(2).clamp(2, 16)
    };
    let phys_offload_backend: &'static str = if audit.secondary_gpu_idx.is_some() {
        "Dual-GPU SM5.0 XPBD+Morton60"
    } else if !is_uma {
        "GPU SM5.0 XPBD+Morton60"
    } else {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                "UMA SM5.0 + AVX2 SoA XPBD"
            } else {
                "UMA SM5.0 + Scalar SoA XPBD"
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            "UMA SM5.0 + NEON SoA XPBD"
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            "UMA SM5.0 + Scalar SoA XPBD"
        }
    };
    let is_low_vram_dgpu = !is_uma && !flagship_vram_clamped && usable_vram_mb < 3_900;
    if is_low_vram_dgpu {
        allow_fp16 = false;
        vol_clouds = false;
        cloud_shadow = false;
        atlas_px = atlas_px.min(1024);
        vsm_pages = vsm_pages.min(1024);
        smrt_rays = smrt_rays.min(2);
        nanite_pool = nanite_pool.min(256);
        stream_temp = stream_temp.min(32);
        stream_pool = stream_pool.min((usable_vram_mb / 3).clamp(512, 1_024) as u32);
    }
    let flagship_full = is_flagship_35tf && !flagship_vram_clamped;
    if is_uma && uma_total_ram_mb > 0 && uma_total_ram_mb <= 8_500 {
        nanite_pool = nanite_pool.min(192);
        stream_temp = stream_temp.min(24);
        vsm_pages = vsm_pages.min(512);
        atlas_px = 1024;
    }

    let tsr_flicker_period = if final_cap <= 42 {
        p_acc = p_acc.min(12);
        r_acc = r_acc.min(14);
        2u32
    } else {
        3u32
    };
    // UE 5.5 Surface Cache UpdateFactors (HIGHER divisor = fewer texels/frame = CHEAPER; UE defaults 32/64)
    let (mut lumen_direct_lighting_update, mut lumen_radiosity_update) =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            (64u32, 128u32)
        } else if flagship_full {
            (16u32, 32u32)
        } else {
            (32u32, 64u32)
        };
    let mut lumen_srao_bent_normal = tier >= ArkGpuTier::Tier2ApuMid6Gb && !is_max_fps_1tf;
    let mut lumen_srao_downsample = if flagship_full { 1u32 } else { 2u32 };
    let lumen_srao_temporal = true;
    let mut lumen_srao_foliage_strength = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.45f32
    } else if flagship_full {
        0.65f32
    } else {
        0.55f32
    };
    let lumen_srao_max_multibounce_albedo = 0.85f32;
    let mut lumen_refl_foliage_max_rough =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.0f32
        } else if flagship_full {
            0.20f32
        } else {
            0.10f32
        };
    let mut lumen_rough_spec_max_rough =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.40f32
        } else if flagship_full {
            0.80f32
        } else {
            0.60f32
        };
    let mut lumen_refl_smooth_bias = if tier <= ArkGpuTier::Tier2ApuMid6Gb { 0.12f32 } else { 0.0f32 };
    let lumen_refl_bilateral_filter = true;
    let mut lumen_stochastic_interp = tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma;
    let mut lumen_radiosity_probe_spacing =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            8u32
        } else if flagship_full {
            2u32
        } else {
            4u32
        };
    let mut lumen_global_sdf_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma || usable_vram_mb < 6_500 {
            128u32
        } else if flagship_full && base_vram_mb >= 16_000 {
            384u32
        } else {
            252u32
        };
    let mut lumen_translucency_grid_px =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            64u32
        } else if flagship_full {
            16u32
        } else {
            32u32
        };
    // Deep UE 5.5 Lumen ray, Mesh SDF, Heightfield, Radiance Cache & Translucency defaults
    let mut lumen_trace_oct_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            4u32
        } else if flagship_full {
            12u32
        } else {
            8u32
        };
    let mut lumen_adaptive_probe_frac =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.25f32
        } else if flagship_full {
            0.75f32
        } else {
            0.50f32
        };
    let mut lumen_irradiance_format = u32::from(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_trace_mesh_sdfs = !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_mesh_sdf_dist_cm =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            80.0f32
        } else if flagship_full {
            240.0f32
        } else {
            120.0f32
        };
    let mut lumen_heightfield_steps =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            16u32
        } else if flagship_full {
            48u32
        } else {
            24u32
        };
    let mut lumen_card_max_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma || usable_vram_mb < 6_500 {
            128u32
        } else if flagship_full && base_vram_mb >= 16_000 {
            512u32
        } else {
            256u32
        };
    let mut lumen_rad_cache_grid_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            32u32
        } else if flagship_full {
            64u32
        } else {
            48u32
        };
    let mut lumen_rad_cache_keep_frames =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            48u32
        } else if flagship_full {
            16u32
        } else {
            32u32
        };
    let mut lumen_trans_front_layer = !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_trans_grid_z =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            32u32
        } else if flagship_full {
            128u32
        } else {
            64u32
        };
    let mut lumen_trans_trace_from_vol = !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_refl_temporal_dist_thresh =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.040f32
        } else if flagship_full {
            0.015f32
        } else {
            0.025f32
        };
    let mut lumen_diffuse_ssao_pre =
        tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma || is_max_fps_1tf;

    // Apply --lumen / GUI preset BEFORE MaxSAT so GPU/VRAM changes re-solve scale_pct, FPS & HV.
    match lumen_quality {
        ArkLumenQuality::Auto => {}
        ArkLumenQuality::Perf => {
            lumen_direct_lighting_update = 64;
            lumen_radiosity_update = 128;
            lumen_stochastic_interp = true;
            lumen_radiosity_probe_spacing = 8;
            lumen_global_sdf_res = 128;
            lumen_translucency_grid_px = 64;
            lumen_refl_foliage_max_rough = 0.0;
            lumen_rough_spec_max_rough = 0.40;
            lumen_refl_smooth_bias = 0.12;
            lumen_srao_bent_normal = false;
            lumen_srao_downsample = 2;
            lumen_srao_foliage_strength = 0.45;
            lumen_diffuse_ssao_pre = true;
            lumen_trace_oct_res = 4;
            lumen_adaptive_probe_frac = 0.25;
            lumen_irradiance_format = 1;
            lumen_trace_mesh_sdfs = false;
            lumen_mesh_sdf_dist_cm = 80.0;
            lumen_heightfield_steps = 16;
            lumen_card_max_res = 128;
            lumen_rad_cache_grid_res = 32;
            lumen_rad_cache_keep_frames = 48;
            lumen_trans_front_layer = false;
            lumen_trans_grid_z = 32;
            lumen_trans_trace_from_vol = false;
            lumen_refl_temporal_dist_thresh = 0.040;
        }
        ArkLumenQuality::Balanced => {
            lumen_direct_lighting_update = 32;
            lumen_radiosity_update = 64;
            lumen_stochastic_interp = false;
            lumen_radiosity_probe_spacing = 4;
            lumen_global_sdf_res = if usable_vram_mb < 6_500 { 128 } else { 252 };
            lumen_translucency_grid_px = 32;
            lumen_refl_foliage_max_rough = 0.10;
            lumen_rough_spec_max_rough = 0.60;
            lumen_refl_smooth_bias = 0.05;
            lumen_srao_bent_normal = true;
            lumen_srao_downsample = 2;
            lumen_srao_foliage_strength = 0.55;
            lumen_diffuse_ssao_pre = false;
            lumen_trace_oct_res = 8;
            lumen_adaptive_probe_frac = 0.50;
            lumen_irradiance_format = 0;
            lumen_trace_mesh_sdfs = true;
            lumen_mesh_sdf_dist_cm = 120.0;
            lumen_heightfield_steps = 24;
            lumen_card_max_res = if usable_vram_mb < 6_500 { 128 } else { 256 };
            lumen_rad_cache_grid_res = 48;
            lumen_rad_cache_keep_frames = 32;
            lumen_trans_front_layer = true;
            lumen_trans_grid_z = 64;
            lumen_trans_trace_from_vol = true;
            lumen_refl_temporal_dist_thresh = 0.025;
        }
        ArkLumenQuality::Cinematic => {
            lumen_direct_lighting_update = 16;
            lumen_radiosity_update = 32;
            lumen_stochastic_interp = false;
            lumen_radiosity_probe_spacing = if usable_vram_mb >= 10_000 { 2 } else { 4 };
            lumen_global_sdf_res = if usable_vram_mb >= 14_000 {
                384
            } else if usable_vram_mb >= 6_500 {
                252
            } else {
                128
            };
            lumen_translucency_grid_px = if usable_vram_mb >= 10_000 { 16 } else { 32 };
            lumen_refl_foliage_max_rough = 0.20;
            lumen_rough_spec_max_rough = 0.80;
            lumen_refl_smooth_bias = 0.0;
            lumen_srao_bent_normal = true;
            lumen_srao_downsample = if usable_vram_mb >= 10_000 { 1 } else { 2 };
            lumen_srao_foliage_strength = 0.65;
            lumen_diffuse_ssao_pre = false;
            lumen_trace_oct_res = 12;
            lumen_adaptive_probe_frac = 0.75;
            lumen_irradiance_format = 0;
            lumen_trace_mesh_sdfs = true;
            lumen_mesh_sdf_dist_cm = 240.0;
            lumen_heightfield_steps = 48;
            lumen_card_max_res = if usable_vram_mb >= 14_000 {
                512
            } else if usable_vram_mb >= 6_500 {
                256
            } else {
                128
            };
            lumen_rad_cache_grid_res = 64;
            lumen_rad_cache_keep_frames = 16;
            lumen_trans_front_layer = true;
            lumen_trans_grid_z = if usable_vram_mb >= 10_000 { 128 } else { 64 };
            lumen_trans_trace_from_vol = true;
            lumen_refl_temporal_dist_thresh = 0.015;
        }
    }
    if lumen_diffuse_ssao_pre {
        lumen_srao_bent_normal = false;
    }

    let vrs_tier2_ok = supports_vrs_tier2(&audit.gpu_name, audit.gpu_vendor);
    let lumen_opt_delta: f32 = if lumen_gi_method == 0 {
        0.0
    } else {
        (if lumen_direct_lighting_update >= 64 && lumen_radiosity_update >= 128 {
            0.06
        } else if lumen_direct_lighting_update <= 16 {
            -0.04
        } else {
            0.0
        })
        + if lumen_stochastic_interp { 0.05 } else { 0.0 }
        + (if lumen_radiosity_probe_spacing >= 8 {
            0.06
        } else if lumen_radiosity_probe_spacing <= 2 {
            -0.06
        } else {
            0.0
        })
        + if lumen_refl_foliage_max_rough <= 0.05 { 0.04 } else { 0.0 }
        + if lumen_srao_downsample >= 2 { 0.03 } else { 0.0 }
        + (if lumen_trace_oct_res <= 4 {
            0.10
        } else if lumen_trace_oct_res >= 12 {
            -0.04
        } else {
            0.0
        })
        + (if !lumen_trace_mesh_sdfs {
            0.07
        } else if lumen_mesh_sdf_dist_cm >= 220.0 {
            -0.02
        } else {
            0.0
        })
        + (if lumen_heightfield_steps <= 16 {
            0.03
        } else if lumen_heightfield_steps >= 48 {
            -0.015
        } else {
            0.0
        })
        + if !lumen_trans_front_layer { 0.02 } else { 0.0 }
    };
    let budget_ms = ((1000.0 / final_cap.max(24) as f32) * 0.88).clamp(1.85, 38.0);
    let frame_ms = (1000.0 / final_cap.max(30) as f32).clamp(6.94, 33.33);
    let stream_async_time_limit_ms = (frame_ms * 0.18).clamp(1.5, 4.5);
    let stream_priority_extra_ms = (frame_ms * 0.30).clamp(2.5, 8.0);
    let stream_actors_update_ms = (frame_ms * 0.16).clamp(1.5, 4.0);
    let stream_unreg_comp_ms = (frame_ms * 0.12).clamp(1.0, 3.0);

    // CPU-bound ceiling model (logical cores, V-Cache X3D, Hybrid P/E, Chaos tier, mega-base save density)
    let est_cpu_fps_cap = {
        let mut c_fps = 48.0 + (logical_cores.min(16) as f32) * 8.5;
        if audit.sys_env.has_asymmetric_l3 {
            c_fps *= 1.25;
        }
        if audit.topology.is_hybrid {
            c_fps *= 1.12;
        }
        if audit.sys_env.on_battery {
            c_fps *= 0.72;
        }
        if is_max_fps_1tf {
            c_fps *= 1.15;
        }
        match physics_tier {
            ArkPhysicsTier::CompactUma => c_fps *= 1.06,
            ArkPhysicsTier::BalancedParallel => {}
            ArkPhysicsTier::FlagshipHighRate => c_fps *= 0.94,
        }
        if audit.active_save_mb > 150.0 {
            c_fps *= (1.0 - ((audit.active_save_mb as f32 - 150.0) / 2_500.0).clamp(0.0, 0.14)).max(0.86);
        }
        if matches!(opts.profile, ArkGameplayProfile::BossRaid | ArkGameplayProfile::ModdedHeavy) {
            c_fps *= 0.93;
        }
        c_fps.clamp(45.0, 540.0)
    };
    let _cpu_bound_early = eff_tf >= 15.0 && est_cpu_fps_cap < (final_cap as f32) * 1.15;

    // TSR 200% super-sampled history unlocked on >=16 GB flagship rigs OR by pixel/VRAM budget for TSR
    let disp_px = disp_w as u64 * disp_h as u64;
    let allow_tsr_200 = !is_uma
        && allow_fp16
        && !flagship_vram_clamped
        && ((flagship_full && base_vram_mb >= 16_000)
            || (upscaler == ArkUpscaler::Tsr && usable_vram_mb >= 9_000 && disp_px <= 3_700_000));

    // Resolve cloud/fog/interaction defaults before MaxSAT so Auto preserves existing tier behavior
    let default_clouds_level: usize = if !vol_clouds {
        0
    } else if flagship_full && eff_tf >= 50.0 {
        2
    } else {
        1
    };
    let default_fog_level: usize = if !vol_fog {
        0
    } else if flagship_full && fog_px <= 8 {
        2
    } else {
        1
    };
    let default_interact_level: usize = if !(fol_interact || fluid_interact) {
        0
    } else if flagship_full || tier >= ArkGpuTier::Tier3UpperMid10Gb {
        2
    } else {
        1
    };
    let default_vsm_level: usize = if vsm_pages <= 768 {
        0
    } else if vsm_pages >= 4096 {
        2
    } else {
        1
    };
    let default_nanite_level: usize = if nanite_edge >= 2.0 {
        0
    } else if nanite_edge <= 0.85 {
        2
    } else {
        1
    };
    let default_post_level: usize = if tier <= ArkGpuTier::Tier1Budget2Tflop || is_max_fps_1tf {
        0
    } else if flagship_full {
        2
    } else {
        1
    };
    let default_lumen_level: usize = match lumen_quality {
        ArkLumenQuality::Perf => 0,
        ArkLumenQuality::Balanced => 1,
        ArkLumenQuality::Cinematic => 3,
        ArkLumenQuality::Auto => {
            if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
                0
            } else if flagship_full {
                3
            } else if tier >= ArkGpuTier::Tier3UpperMid10Gb {
                2
            } else {
                1
            }
        }
    };

    // 37-variable Coupled Weighted MaxSAT + Generalized Totalizer/Sequential Cardinality:
    //   1..=12 : internal scale [35, 40, 45, 50, 58, 62, 67, 72, 77, 85, 92, 100]
    //  13..=15 : TSR history (13=R11G11B10 100%, 14=FP16 100%, 15=FP16 200%)
    //  16..=19 : Lumen level (0=Perf, 1=Balanced, 2=High, 3=Cinematic)
    //  20..=22 : Volumetric Clouds (0=Off, 1=Fast Quarter-Res Temporal ON, 2=High-Step ON)
    //  23..=25 : Volumetric Fog (0=Off, 1=Coarse Conservative-Depth ON, 2=Fine Froxel ON)
    //  26..=28 : VSM/SMRT (0=Compact, 1=Balanced, 2=Epic)
    //  29..=31 : Nanite/VRS (0=Speed+VRS, 1=Balanced, 2=Ultra)
    //  32..=34 : Foliage+Fluid Interaction (0=Off, 1=Local-Radius ON, 2=Full-Radius ON)
    //  35..=37 : Post/AO/SSS/Water (0=Fast, 1=Balanced, 2=Full)
    let scales: [u32; 12] = [35, 40, 45, 50, 58, 62, 67, 72, 77, 85, 92, 100];
    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    let mut next_var: usize = 37;

    let groups: &[(usize, usize)] = &[
        (1, 12),
        (13, 15),
        (16, 19),
        (20, 22),
        (23, 25),
        (26, 28),
        (29, 31),
        (32, 34),
        (35, 37),
    ];
    for &(lo, hi) in groups {
        let lits: Vec<i32> = (lo as i32..=hi as i32).collect();
        hsat_mx_encode_cardinality(&lits, HsatCardKind::ExactlyK(1), &mut next_var, &mut hard);
    }

    // Hard user/hardware feasibility constraints
    if !allow_fp16 {
        hard.push(vec![13]);
    }
    if !allow_tsr_200 {
        hard.push(vec![-15]);
    }
    match lumen_quality {
        ArkLumenQuality::Perf => hard.push(vec![16]),
        ArkLumenQuality::Balanced => hard.push(vec![17]),
        ArkLumenQuality::Cinematic => hard.push(vec![19]),
        ArkLumenQuality::Auto => {}
    }
    match clouds_lock {
        ArkFeatureToggle::On => hard.push(vec![-20]),
        ArkFeatureToggle::Off => hard.push(vec![20]),
        ArkFeatureToggle::Auto => {
            if is_perceived_epic_1tf || is_max_fps_1tf {
                hard.push(vec![20]);
            }
        }
    }
    match fog_lock {
        ArkFeatureToggle::On => hard.push(vec![-23]),
        ArkFeatureToggle::Off => hard.push(vec![23]),
        ArkFeatureToggle::Auto => {
            if is_max_fps_1tf {
                hard.push(vec![23]);
            }
        }
    }
    match interact_lock {
        ArkFeatureToggle::On => hard.push(vec![-32]),
        ArkFeatureToggle::Off => hard.push(vec![32]),
        ArkFeatureToggle::Auto => {}
    }
    // Pairwise OOM guards on tight VRAM hosts (keeps MaxSAT strictly feasible even with all ON)
    if usable_vram_mb < 6_500 {
        hard.push(vec![-19, -28]); // Avoid Cinematic Lumen + Epic VSM simultaneously on <6.5 GB
        hard.push(vec![-12, -22]); // Avoid 100% native + High-Step Clouds simultaneously on <6.5 GB
    }

    let clouds_on_effective = match clouds_lock {
        ArkFeatureToggle::On => true,
        ArkFeatureToggle::Off => false,
        ArkFeatureToggle::Auto => vol_clouds && map_biome != ArkMapBiome::AberrationCave,
    };
    let fog_on_effective = match fog_lock {
        ArkFeatureToggle::On => true,
        ArkFeatureToggle::Off => false,
        ArkFeatureToggle::Auto => vol_fog,
    };

    // Waste-free volumetric overhead factor (quarter-res temporal clouds & conservative-depth fog
    // cut 60-75% of stock cost when locked ON on low/mid GPUs).
    let cloud_relief = if !clouds_on_effective {
        0.48
    } else if is_flagship_35tf && !flagship_vram_clamped && eff_tf >= 50.0 {
        0.0
    } else {
        0.28
    };
    let fog_relief = if !fog_on_effective {
        0.22
    } else if fog_px >= 24 {
        0.16
    } else {
        0.06
    };

    let aspect = (disp_w as f32 / disp_h.max(1) as f32).clamp(1.0, 4.0);
    let uw_fov_mul = if aspect > 1.95 {
        (1.0 + (aspect - 1.778) * 0.14).clamp(1.0, 1.28)
    } else {
        1.0
    };
    let px_ratio = ((disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0)).max(0.35).powf(0.55) * uw_fov_mul;
    let opt_relief = (1.0f32
        + cloud_relief
        + fog_relief
        + if lumen_gi_method == 0 { 0.40 } else if probe_ds >= 32 { 0.25 } else { 0.0 }
        + if vsm_pages <= 768 { 0.16 } else { 0.0 }
        + if nanite_edge >= 2.0 { 0.12 } else { 0.0 }
        + lumen_opt_delta)
        .max(0.75);

    let (fps_w_mul, q_w_mul) = match eff_bias {
        ArkQualityBias::Quality => (0.62f32, 1.48f32),
        ArkQualityBias::Performance => (1.40f32, 0.68f32),
        ArkQualityBias::Balanced => (1.0f32, 1.0f32),
    };
    let eff_q_mul = (q_w_mul + (calib_quality_boost as f32) * 0.015).clamp(0.6, 1.65);
    let is_vendor_upscaler = upscaler != ArkUpscaler::Tsr;

    let fg_vram_pre_mb: u64 = if optiflow_backend == ArkOptiFlowBackend::InEngineFsr3Fg {
        280
    } else if optiflow_backend == ArkOptiFlowBackend::SingleGpuSm5 && optiflow_multiplier == 2 {
        140
    } else {
        0
    };
    let fg_base_pre_mul: f32 = if optiflow_backend == ArkOptiFlowBackend::InEngineFsr3Fg {
        0.90
    } else {
        1.0
    };
    let software_pt_active = opts.rt_mode == ArkRtMode::SoftwarePt
        && opts.lumen_quality != ArkLumenQuality::Perf
        && lumen_gi_method != 0;
    let hw_rt_pre_ok = if lumen_gi_method == 0 {
        false
    } else {
        match opts.rt_mode {
            ArkRtMode::SoftwarePt => false,
            ArkRtMode::HybridHwRt => !is_uma && usable_vram_mb >= 7_500 && !log_gpu_hang_heal && vrs_tier2_ok,
            ArkRtMode::NativeHwRt => !is_uma && usable_vram_mb >= 10_000 && !log_gpu_hang_heal && vrs_tier2_ok,
            ArkRtMode::Auto => flagship_full
                && base_vram_mb >= 16_000
                && !log_gpu_hang_heal
                && opts.lumen_quality != ArkLumenQuality::Perf
                && eff_bias != ArkQualityBias::Performance
                && opts.profile != ArkGameplayProfile::Pvp
                && vrs_tier2_ok
                && ((audit.gpu_vendor == GpuVendor::Nvidia
                    && audit.gpu_name.to_ascii_lowercase().contains("rtx")
                    && eff_tf >= 40.0)
                    || (audit.gpu_vendor != GpuVendor::Nvidia && eff_tf >= 50.0)),
        }
    };
    let hw_rt_pre_vram: u64 = if hw_rt_pre_ok {
        if opts.rt_mode == ArkRtMode::HybridHwRt { 320 } else { 520 }
    } else {
        0
    };
    let hit_lighting_clears_cap = (eff_tf * 8.2 * opt_relief * fg_base_pre_mul * 0.68
        / ((85.0_f32 / 56.0).powf(1.85) * px_ratio))
        >= (final_cap as f32);
    let hw_rt_hit_lighting_ok = hw_rt_pre_ok
        && opts.rt_mode != ArkRtMode::HybridHwRt
        && base_vram_mb >= 20_000
        && eff_tf >= 70.0
        && (mode == ArkBoostMode::BeyondEpic35Tf
            || eff_bias == ArkQualityBias::Quality
            || opts.lumen_quality == ArkLumenQuality::Cinematic
            || hit_lighting_clears_cap);
    let hw_rt_pre_mode: u32 = if hw_rt_hit_lighting_ok { 2 } else { 0 };
    let hw_rt_pre_mul: f32 = if !hw_rt_pre_ok {
        1.0
    } else if opts.rt_mode == ArkRtMode::HybridHwRt {
        0.90
    } else if hw_rt_pre_mode == 2 {
        0.68
    } else {
        0.82
    };
    let tsr_turbo_eff = opts.tsr_turbo && upscaler == ArkUpscaler::Tsr;
    let turbo_fps_pre_mul: f32 = if tsr_turbo_eff { 1.14 } else { 1.0 };
    let pre_fps_mul = opt_relief * fg_base_pre_mul * hw_rt_pre_mul * turbo_fps_pre_mul;
    let pre_vram_overhead = fg_vram_pre_mb + hw_rt_pre_vram;

    // Continuous Roofline dynamic headroom unlock (ONLY in Auto mode so explicit tier presets keep ceilings!)
    let fps_at_max = (eff_tf * 8.2 * pre_fps_mul / ((max_s as f32 / 56.0).powf(1.85) * px_ratio))
        .clamp(10.0, 540.0);
    if mode == ArkBoostMode::Auto && !is_perceived_epic_1tf && !is_max_fps_1tf && !hdr4k30 {
        let dyn_ceil = match eff_bias {
            ArkQualityBias::Quality if fps_at_max > (final_cap as f32) * 1.05 => match tier {
                ArkGpuTier::Tier2ApuMid6Gb => 85u32,
                ArkGpuTier::Tier3UpperMid10Gb => 92u32,
                ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf => 100u32,
                _ => max_s,
            },
            ArkQualityBias::Balanced if fps_at_max > (final_cap as f32) * 1.18 => match tier {
                ArkGpuTier::Tier2ApuMid6Gb => 77u32,
                ArkGpuTier::Tier3UpperMid10Gb => 85u32,
                ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf => 100u32,
                _ => max_s,
            },
            _ => max_s,
        };
        if dyn_ceil > max_s {
            let fps_floor = (final_cap as f32)
                * if eff_bias == ArkQualityBias::Quality { 0.90 } else { 1.00 };
            for &cand_s in &scales {
                if cand_s > max_s && cand_s <= dyn_ceil {
                    let c_fps = (eff_tf * 8.2 * pre_fps_mul / ((cand_s as f32 / 56.0).powf(1.85) * px_ratio))
                        .clamp(10.0, 540.0);
                    let c_vram = ark_estimate_vram_mb(
                        tier, disp_w, disp_h, cand_s, stream_pool, nanite_pool, vsm_pages, atlas_px,
                        allow_fp16, clouds_on_effective, fog_on_effective, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
                    ) + pre_vram_overhead;
                    if c_fps >= fps_floor && c_vram <= usable_vram_mb {
                        max_s = cand_s;
                    }
                }
            }
        }
    }
    let fps_target_for_bias = if eff_bias == ArkQualityBias::Performance
        && matches!(tier, ArkGpuTier::Tier2ApuMid6Gb | ArkGpuTier::Tier3UpperMid10Gb)
    {
        (final_cap as f32) * 1.35
    } else {
        final_cap as f32
    };
    let fps_pressure = ((fps_target_for_bias / fps_at_max.max(10.0)).clamp(0.45, 2.50)) * fps_w_mul;
    let vram_margin_mb = usable_vram_mb.saturating_sub(
        ark_estimate_vram_mb(
            tier, disp_w, disp_h, max_s, stream_pool, nanite_pool, vsm_pages, atlas_px,
            allow_fp16, clouds_on_effective, fog_on_effective, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
        ) + pre_vram_overhead
    );
    let vram_pressure = if vram_margin_mb < 512 { 1.8f32 } else if vram_margin_mb < 1_024 { 1.1f32 } else { 0.45f32 };

    for (idx, &sc) in scales.iter().enumerate() {
        let v = (idx + 1) as i32;
        let gpu_fps = (eff_tf * 8.2 * pre_fps_mul / ((sc as f32 / 56.0).powf(1.85) * px_ratio))
            .clamp(10.0, 540.0);
        let eff_fps = gpu_fps.min(est_cpu_fps_cap);
        let est_vram = ark_estimate_vram_mb(
            tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px,
            allow_fp16, clouds_on_effective, fog_on_effective, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
        ) + pre_vram_overhead;
        if sc < min_s || sc > max_s {
            soft.push((360, vec![-v]));
        }
        if est_vram > usable_vram_mb {
            let pen = ((est_vram - usable_vram_mb) / 2).clamp(450, 2_000);
            soft.push((pen, vec![-v]));
        }
        let fps_short = (fps_target_for_bias - eff_fps).max(0.0);
        let q_cost = ((100 - sc) as f32 * 7.2 * eff_q_mul).round() as u64;
        let f_cost = (fps_short * 52.0 * fps_w_mul).round() as u64;
        // Vendor upscaler sweet-spot preference (DLSS/FSR/XeSS: 50, 58, 67, 77, 100)
        let snap_pen = if is_vendor_upscaler && !matches!(sc, 50 | 58 | 67 | 77 | 100) {
            28u64
        } else {
            0u64
        };
        let cost = q_cost + f_cost + snap_pen;
        if cost > 0 {
            soft.push((cost, vec![-v]));
        }
    }

    // Soft preferences for TSR history format
    if allow_tsr_200 {
        soft.push((110, vec![15]));
    } else if allow_fp16 {
        soft.push((65, vec![14]));
    } else {
        soft.push((65, vec![13]));
    }

    // Coupled (Δms, ΔMB, ΔJND) pricing for ALL 7 subsystem groups (replaces static single-literal weights)
    let price_group = |soft: &mut Vec<(u64, Vec<i32>)>,
                       base_var: i32,
                       pref: usize,
                       anchor_w: u64,
                       ms_cost: &[f32],
                       mb_cost: &[f32],
                       jnd_val: &[f32]| {
        for k in 0..ms_cost.len() {
            let v = base_var + k as i32;
            let pen = (ms_cost[k] * 14.0 * fps_pressure + mb_cost[k] * 0.25 * vram_pressure).round() as i64;
            let rew = (jnd_val[k] * 22.0 * eff_q_mul).round() as i64;
            let net = rew - pen;
            if net > 0 {
                soft.push((net as u64, vec![v]));
            } else if net < 0 {
                soft.push(((-net) as u64, vec![-v]));
            }
            if k == pref {
                soft.push((anchor_w, vec![v]));
            }
        }
    };
    let biome_lumen_pref = if map_biome == ArkMapBiome::AberrationCave && lumen_quality == ArkLumenQuality::Auto {
        (default_lumen_level + usize::from(tier >= ArkGpuTier::Tier2ApuMid6Gb)).min(3)
    } else {
        default_lumen_level
    };
    price_group(
        &mut soft,
        16,
        biome_lumen_pref,
        if map_biome == ArkMapBiome::AberrationCave { 62 } else { 48 },
        &[0.0, 1.1, 2.2, 3.8],
        &[0.0, 96.0, 220.0, 420.0],
        &[0.0, 1.8, 3.1, 4.4],
    );
    let pref_clouds = if clouds_lock == ArkFeatureToggle::On {
        if (is_flagship_35tf && !flagship_vram_clamped && cont_tf_norm >= 1.8)
            || (eff_bias == ArkQualityBias::Quality && tier >= ArkGpuTier::Tier4Enthusiast16Gb)
        {
            2
        } else {
            1
        }
    } else if clouds_lock == ArkFeatureToggle::Off
        || (map_biome == ArkMapBiome::AberrationCave && clouds_lock == ArkFeatureToggle::Auto)
    {
        0
    } else {
        default_clouds_level
    };
    price_group(
        &mut soft,
        20,
        pref_clouds,
        58,
        &[0.0, 0.9, 2.6],
        &[0.0, 48.0, 140.0],
        &[0.0, 2.0, 3.3],
    );
    let pref_fog = if fog_lock == ArkFeatureToggle::On {
        if (is_flagship_35tf && !flagship_vram_clamped && bw_norm >= 1.2)
            || (eff_bias == ArkQualityBias::Quality && tier >= ArkGpuTier::Tier4Enthusiast16Gb)
        {
            2
        } else {
            1
        }
    } else if fog_lock == ArkFeatureToggle::Off {
        0
    } else {
        default_fog_level
    };
    price_group(
        &mut soft,
        23,
        pref_fog,
        if map_biome == ArkMapBiome::AberrationCave { 65 } else { 56 },
        &[0.0, 0.5, 1.6],
        &[0.0, 36.0, 96.0],
        &[0.0, 1.6, 2.6],
    );
    let biome_vsm_pref = if map_biome == ArkMapBiome::OceanForest && tier >= ArkGpuTier::Tier3UpperMid10Gb {
        default_vsm_level.max(1)
    } else {
        default_vsm_level
    };
    price_group(
        &mut soft,
        26,
        biome_vsm_pref,
        if bw_norm >= 1.0 || map_biome == ArkMapBiome::OceanForest { 52 } else { 40 },
        &[0.0, 0.7, 1.8],
        &[0.0, 110.0, 260.0],
        &[0.0, 1.5, 2.8],
    );
    price_group(
        &mut soft,
        29,
        default_nanite_level,
        42,
        &[0.0, 0.6, 1.5],
        &[0.0, 48.0, 128.0],
        &[0.0, 1.3, 2.3],
    );
    let pref_interact = if interact_lock == ArkFeatureToggle::On {
        if tier >= ArkGpuTier::Tier3UpperMid10Gb { 2 } else { 1 }
    } else {
        default_interact_level
    };
    price_group(
        &mut soft,
        32,
        pref_interact,
        52,
        &[0.0, 0.4, 1.0],
        &[0.0, 16.0, 36.0],
        &[0.0, 1.2, 1.9],
    );
    let biome_post_pref = if map_biome == ArkMapBiome::OceanForest && tier >= ArkGpuTier::Tier2ApuMid6Gb {
        default_post_level.max(1)
    } else {
        default_post_level
    };
    price_group(
        &mut soft,
        35,
        biome_post_pref,
        if map_biome == ArkMapBiome::OceanForest { 48 } else { 40 },
        &[0.0, 0.5, 1.3],
        &[0.0, 24.0, 72.0],
        &[0.0, 1.3, 2.4],
    );

    // Pairwise soft budget guards when GPU headroom or VRAM margin is tight at high scales
    if fps_at_max < (final_cap as f32) * 1.12 || vram_margin_mb < 1_024 {
        for (idx, &sc) in scales.iter().enumerate() {
            if sc >= 77 {
                let sv = (idx + 1) as i32;
                soft.push((45, vec![-sv, -19])); // avoid high scale + Cinematic Lumen
                soft.push((40, vec![-sv, -22])); // avoid high scale + High-Step Clouds
                soft.push((35, vec![-sv, -25])); // avoid high scale + Fine Fog
                soft.push((35, vec![-sv, -28])); // avoid high scale + Epic VSM
            }
        }
    }

    let sat = hsat_mx_solve_maxsat_hybrid(next_var, &hard, &soft, 4096);
    let mut scale_idx = scales
        .iter()
        .position(|&s| s >= (min_s + max_s) / 2)
        .unwrap_or(0);
    let mut tsr_sel = usize::from(allow_fp16);
    let mut lumen_sel = biome_lumen_pref;
    let mut clouds_sel = pref_clouds;
    let mut fog_sel = pref_fog;
    let mut vsm_sel = biome_vsm_pref;
    let mut nanite_sel = default_nanite_level;
    let mut interact_sel = pref_interact;
    let mut post_sel = biome_post_pref;
    if sat.sat && sat.model.len() >= 37 {
        for i in 0..12 {
            if sat.model[i] > 0 {
                scale_idx = i;
                break;
            }
        }
        if sat.model[14] > 0 && allow_tsr_200 {
            tsr_sel = 2;
        } else if sat.model[13] > 0 && allow_fp16 {
            tsr_sel = 1;
        } else {
            tsr_sel = 0;
        }
        for i in 0..4 {
            if sat.model[15 + i] > 0 { lumen_sel = i; }
        }
        for i in 0..3 {
            if sat.model[19 + i] > 0 { clouds_sel = i; }
            if sat.model[22 + i] > 0 { fog_sel = i; }
            if sat.model[25 + i] > 0 { vsm_sel = i; }
            if sat.model[28 + i] > 0 { nanite_sel = i; }
            if sat.model[31 + i] > 0 { interact_sel = i; }
            if sat.model[34 + i] > 0 { post_sel = i; }
        }
    }
    let mut use_fp16 = tsr_sel >= 1;

    // Apply coupled subsystem decisions for user-locked features
    vol_clouds = match clouds_lock {
        ArkFeatureToggle::On => true,
        ArkFeatureToggle::Off => false,
        ArkFeatureToggle::Auto => clouds_sel > 0,
    };
    vol_fog = match fog_lock {
        ArkFeatureToggle::On => true,
        ArkFeatureToggle::Off => false,
        ArkFeatureToggle::Auto => fog_sel > 0,
    };
    match interact_lock {
        ArkFeatureToggle::On => {
            fol_interact = true;
            fluid_interact = true;
        }
        ArkFeatureToggle::Off => {
            fol_interact = false;
            fluid_interact = false;
        }
        ArkFeatureToggle::Auto => {
            fol_interact = interact_sel > 0;
            fluid_interact = interact_sel > 0;
        }
    }

    // Waste-free Volumetric Clouds ON tuning (quarter-res temporal target cuts ~60-75% GPU cost)
    let (cloud_rt_mode, cloud_empty_space_step, cloud_refl_ray_steps, mut cloud_shadow_res, mut cloud_sky_ao) =
        if vol_clouds && flagship_full && cont_tf_norm >= 1.8 && clouds_sel >= 2 {
            (1u32, 1.5f32, 24u32, 1024u32, true)
        } else if vol_clouds && tier >= ArkGpuTier::Tier3UpperMid10Gb {
            cloud_steps = cloud_steps.min(36);
            (0u32, 2.0f32, 16u32, 512u32, false)
        } else if vol_clouds {
            cloud_steps = cloud_steps.min(16);
            cloud_shadow = false;
            (0u32, 2.0f32, 12u32, 512u32, false)
        } else {
            cloud_shadow = false;
            (0u32, 2.0f32, 12u32, 512u32, false)
        };
    // True Keep-All-ON / PvE-Scenic visual parity elevation (waste-free cloud shadow + sky AO)
    let keep_all_parity_elevated = if vol_clouds && (opts.keep_all_on || opts.profile == ArkGameplayProfile::PveScenic) && !cloud_shadow {
        cloud_shadow = true;
        cloud_shadow_res = cloud_shadow_res.max(512);
        cloud_sky_ao = true;
        true
    } else {
        false
    };

    // Waste-free Volumetric Fog ON tuning (conservative depth culls occluded froxels for free)
    let fog_conservative_depth = true;
    let fog_inject_sep_lights = false; // huge base-light win in ASA torch/lamp bases
    let fog_jitter = true;
    if vol_fog && tier <= ArkGpuTier::Tier1Budget2Tflop {
        fog_px = fog_px.max(32);
        fog_z = fog_z.min(32);
    }

    // Waste-free Virtual Shadow Map ON tuning
    let vsm_use_receiver_mask = true;
    let vsm_one_pass_proj = true;
    let vsm_smrt_adaptive = true;
    let vsm_smrt_dither_scale = if flagship_full && vsm_sel >= 2 { 1.0f32 } else { 2.0f32 };
    let vsm_invalidate_use_hzb = true;
    let vsm_lod_bias_dir = if flagship_full {
        -0.50f32
    } else if tier >= ArkGpuTier::Tier3UpperMid10Gb {
        0.0f32
    } else {
        0.50f32
    };

    // Smoothly scaled Foliage/Fluid Interaction parameters when ON (tighter radius for PvP/BossRaid)
    let (foliage_interact_dist, foliage_interact_dist_limit, foliage_interact_qty_limit) =
        if fol_interact && matches!(opts.profile, ArkGameplayProfile::Pvp | ArkGameplayProfile::BossRaid) {
            (0.65f32, 1.25f32, 0.85f32)
        } else if fol_interact && (interact_sel >= 2 || tier >= ArkGpuTier::Tier3UpperMid10Gb) {
            (1.00f32, 2.50f32, 2.00f32)
        } else if fol_interact {
            (0.75f32, 1.50f32, 1.00f32)
        } else {
            (0.50f32, 1.00f32, 0.50f32)
        };
    let water_depth_prepass = true;

    // Recompute effective FPS & VRAM directly from the actual solved 9-group subsystem vector
    let d_lumen = lumen_sel as f32 - biome_lumen_pref as f32;
    let d_clouds = clouds_sel as f32 - pref_clouds as f32;
    let d_fog = fog_sel as f32 - pref_fog as f32;
    let d_vsm = vsm_sel as f32 - biome_vsm_pref as f32;
    let d_nanite = nanite_sel as f32 - default_nanite_level as f32;
    let d_interact = interact_sel as f32 - pref_interact as f32;
    let d_post = post_sel as f32 - biome_post_pref as f32;
    let solved_sub_relief = (1.0f32
        - d_lumen * 0.045
        - d_clouds * 0.040
        - d_fog * 0.025
        - d_vsm * 0.030
        - d_nanite * 0.025
        - d_interact * 0.015
        - d_post * 0.020)
        .clamp(0.75, 1.30);
    let solved_sub_vram_delta = (d_lumen * 96.0
        + d_clouds * 48.0
        + d_fog * 28.0
        + d_vsm * 96.0
        + d_nanite * 36.0
        + d_interact * 14.0
        + d_post * 20.0)
        .round() as i64;
    let mut scale_pct = scales[scale_idx];
    if scale_pct < min_s {
        let min_vram = ((ark_estimate_vram_mb(
            tier, disp_w, disp_h, min_s, stream_pool, nanite_pool, vsm_pages, atlas_px,
            use_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
        ) + fg_vram_pre_mb + hw_rt_pre_vram) as i64 + solved_sub_vram_delta)
            .max(512) as u64;
        if min_vram <= usable_vram_mb {
            scale_pct = min_s;
        } else {
            min_s = min_s.min(scale_pct);
        }
    } else if scale_pct > max_s {
        scale_pct = max_s;
    }
    if opts.scale_step_delta != 0 {
        let target = ((scale_pct as i32) + opts.scale_step_delta).clamp(35, 100) as u32;
        scale_pct = target;
        min_s = min_s.min(scale_pct);
        max_s = max_s.max(scale_pct);
    }
    if opts.scale_step_delta == 0 && is_vendor_upscaler && !matches!(scale_pct, 50 | 58 | 67 | 77 | 100) {
        let presets: [u32; 5] = [50, 58, 67, 77, 100];
        if let Some(&best_p) = presets
            .iter()
            .filter(|&&p| p >= min_s && p <= max_s)
            .min_by_key(|&&p| p.abs_diff(scale_pct))
        {
            let p_vram = ((ark_estimate_vram_mb(
                tier, disp_w, disp_h, best_p, stream_pool, nanite_pool, vsm_pages, atlas_px,
                use_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
            ) + fg_vram_pre_mb + hw_rt_pre_vram) as i64 + solved_sub_vram_delta)
            .max(512) as u64;
            let p_vram = p_vram
            .saturating_sub(if vol_clouds && cloud_rt_mode == 0 { 92 } else { 0 })
            .saturating_sub(if vol_fog && fog_px >= 24 { 40 } else { 0 });
            if p_vram <= usable_vram_mb || best_p < scale_pct {
                scale_pct = best_p;
            }
        }
    }
    // Upgrade cloud steps / VSM pool in Auto mode when coupled MaxSAT chose higher tiers & VRAM fits
    if mode == ArkBoostMode::Auto && clouds_sel == 2 && vol_clouds && usable_vram_mb >= 4_000 {
        cloud_steps = cloud_steps.max(36);
    }
    if mode == ArkBoostMode::Auto && vsm_sel == 2 && tier >= ArkGpuTier::Tier2ApuMid6Gb && usable_vram_mb >= 4_200 {
        vsm_pages = vsm_pages.max(2048);
    }
    let mut lumen_hw_raytracing = hw_rt_pre_ok;
    let fg_vram_mb = fg_vram_pre_mb;
    let fg_base_mul = fg_base_pre_mul;
    let mut parity_vram_mb: i64 = if keep_all_parity_elevated { 32 } else { 0 };
    let mut parity_relief_mul: f32 = if keep_all_parity_elevated { 0.96 } else { 1.0 };

    let mut eff_relief = (opt_relief * solved_sub_relief * parity_relief_mul).max(0.65);
    // Account for waste-free quarter-res cloud & conservative-depth fog VRAM savings when ON
    let raw_vram_mb = ark_estimate_vram_mb(
        tier, disp_w, disp_h, scale_pct, stream_pool, nanite_pool, vsm_pages, atlas_px,
        use_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
    );
    let wf_vram_save = if vol_clouds && cloud_rt_mode == 0 { 92u64 } else { 0u64 }
        + if vol_fog && fog_px >= 24 { 40u64 } else { 0u64 };
    let mut base_vram_est = ((raw_vram_mb as i64) + solved_sub_vram_delta + parity_vram_mb
        + fg_vram_mb as i64 - (wf_vram_save as i64))
        .max(512) as u64;
    if keep_all_parity_elevated && base_vram_est > usable_vram_mb {
        cloud_shadow = false;
        cloud_sky_ao = false;
        parity_vram_mb = 0;
        parity_relief_mul = 1.0;
        eff_relief = (opt_relief * solved_sub_relief * parity_relief_mul).max(0.65);
        base_vram_est = ((raw_vram_mb as i64) + solved_sub_vram_delta
            + fg_vram_mb as i64 - (wf_vram_save as i64))
            .max(512) as u64;
    }
    let hw_rt_vram_mb: u64 = if lumen_hw_raytracing {
        if opts.rt_mode == ArkRtMode::HybridHwRt { 320 } else { 520 }
    } else {
        0
    };
    let mut est_vram_mb = base_vram_est + hw_rt_vram_mb;
    if lumen_hw_raytracing && est_vram_mb > usable_vram_mb {
        lumen_hw_raytracing = false;
        est_vram_mb = base_vram_est;
    }
    let min_pool = if usable_vram_mb <= 2_048 { 256u32 } else { 512u32 };
    if est_vram_mb > usable_vram_mb && stream_pool > min_pool {
        let over = est_vram_mb - usable_vram_mb;
        let pct_trim = ((stream_pool as u64) * 15 / 100) as u32;
        let trim = (over as u32).max(pct_trim).min(stream_pool - min_pool);
        stream_pool -= trim;
        est_vram_mb = est_vram_mb.saturating_sub(trim as u64);
    }
    let hw_rt_lighting_mode = if lumen_hw_raytracing && hw_rt_hit_lighting_ok && opts.rt_mode != ArkRtMode::HybridHwRt {
        2u32
    } else {
        0u32
    };
    let hw_rt_fps_mul: f32 = if !lumen_hw_raytracing {
        1.0
    } else if opts.rt_mode == ArkRtMode::HybridHwRt {
        0.90
    } else if hw_rt_lighting_mode == 2 {
        0.68
    } else {
        0.82
    };
    let turbo_fps_mul: f32 = if tsr_turbo_eff { 1.14 } else { 1.0 };
    let mut est_base_fps = (eff_tf * 8.2 * eff_relief * hw_rt_fps_mul * fg_base_mul * turbo_fps_mul
        / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
        .clamp(10.0, 540.0);

    // Free GPU-Quality Reinvestment when CPU-bound (Auto mode only)
    let mut cpu_bound_reinvested = false;
    let mut tsr_history_pct_bonus = false;
    if mode == ArkBoostMode::Auto
        && opts.scale_step_delta == 0
        && !is_perceived_epic_1tf
        && !is_max_fps_1tf
        && !hdr4k30
        && est_base_fps > est_cpu_fps_cap * 1.12
    {
        let mut best_sc = scale_pct;
        for &cand_s in &scales {
            if cand_s <= scale_pct {
                continue;
            }
            if is_vendor_upscaler && !matches!(cand_s, 50 | 58 | 67 | 77 | 100) {
                continue;
            }
            let c_fps = (eff_tf * 8.2 * eff_relief * hw_rt_fps_mul * fg_base_mul * turbo_fps_mul
                / ((cand_s as f32 / 56.0).powf(1.85) * px_ratio))
                .clamp(10.0, 540.0);
            let c_vram_raw = ark_estimate_vram_mb(
                tier, disp_w, disp_h, cand_s, stream_pool, nanite_pool, vsm_pages, atlas_px,
                use_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
            );
            let c_vram = ((c_vram_raw as i64) + solved_sub_vram_delta + parity_vram_mb
                + fg_vram_mb as i64
                + hw_rt_vram_mb as i64
                - (wf_vram_save as i64))
                .max(512) as u64;
            if c_fps >= est_cpu_fps_cap * 1.08 && c_vram <= usable_vram_mb {
                best_sc = cand_s;
                est_base_fps = c_fps;
                est_vram_mb = c_vram;
            }
        }
        if best_sc > scale_pct {
            scale_pct = best_sc;
            max_s = max_s.max(scale_pct);
            cpu_bound_reinvested = true;
        }
        let tsr_200_extra_mb: u64 = if disp_px > 3_700_000 { 384 } else { 160 };
        let tsr_200_ok = allow_tsr_200
            || (disp_px <= 3_700_000 && usable_vram_mb >= 7_000)
            || usable_vram_mb >= 14_000;
        if !is_uma
            && !tsr_turbo_eff
            && allow_fp16
            && tsr_200_ok
            && upscaler == ArkUpscaler::Tsr
            && tsr_sel < 2
            && est_vram_mb.saturating_add(tsr_200_extra_mb) <= usable_vram_mb
        {
            est_vram_mb = est_vram_mb.saturating_add(tsr_200_extra_mb);
            tsr_history_pct_bonus = true;
            cpu_bound_reinvested = true;
        }
    }
    let mut auto_bandit_delta = 0i32;
    let mut bandit_updates = 0u64;
    let mut bandit_arm_idx = 2usize;
    let mut bandit_lumen_shift = 0i8;
    let mut bandit_note = String::new();
    if opts.auto_bandit && opts.scale_step_delta == 0 {
        let bandit = crate::ue5_boost_stoch::Ue5SessionBandit::load_for_game("ark");
        bandit_updates = bandit.updates;
        bandit_arm_idx = bandit.last_applied_arm.min(4);
        if bandit.updates >= 3 {
            let (v_pct, g_pct, avg_f, p01_f, spills) = if let Some(cal) = &audit.session_calib {
                (cal.peak_vram_pct as f64, cal.gpu_util_pct as f64, cal.avg_fps as f64, cal.p01_low_fps as f64, cal.spill_events)
            } else {
                (65.0, 85.0, est_base_fps as f64, (est_base_fps * 0.85) as f64, 0)
            };
            let feat8 = crate::ue5_boost_stoch::ue5_bandit_feat8(
                v_pct, g_pct, avg_f, p01_f, disp_hz.clamp(30.0, 360.0),
                spills, is_uma, (audit.ram_mb as f64) / 1024.0,
            );
            let mut b_rng = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_auto_bandit");
            let (mut cand_sc, mut delta, picked_arm, l_shift) = crate::ue5_boost_stoch::apply_ue5_bandit_tuning(
                &bandit, &feat8, scale_pct, min_s, max_s, &mut b_rng,
            );
            if delta != 0 && is_vendor_upscaler && !matches!(cand_sc, 50 | 58 | 67 | 77 | 100) {
                let presets: [u32; 5] = [50, 58, 67, 77, 100];
                if let Some(&snapped) = presets
                    .iter()
                    .filter(|&&p| p >= min_s && p <= max_s)
                    .min_by_key(|&&p| p.abs_diff(cand_sc))
                {
                    cand_sc = snapped;
                    delta = cand_sc as i32 - scale_pct as i32;
                }
            }
            if delta != 0 {
                let c_vram_raw = ark_estimate_vram_mb(
                    tier, disp_w, disp_h, cand_sc, stream_pool, nanite_pool, vsm_pages, atlas_px,
                    use_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
                );
                let c_vram = ((c_vram_raw as i64) + solved_sub_vram_delta + parity_vram_mb
                    + fg_vram_mb as i64
                    + hw_rt_vram_mb as i64
                    - (wf_vram_save as i64))
                    .max(512) as u64;
                if c_vram <= usable_vram_mb || cand_sc < scale_pct {
                    scale_pct = cand_sc;
                    auto_bandit_delta = delta;
                    bandit_arm_idx = picked_arm;
                    bandit_lumen_shift = l_shift;
                    est_base_fps = (eff_tf * 8.2 * eff_relief * hw_rt_fps_mul * fg_base_mul * turbo_fps_mul
                        / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
                        .clamp(10.0, 540.0);
                    est_vram_mb = c_vram;
                    bandit_note = format!(" | AutoBandit({delta:+}%, arm={bandit_arm_idx}, n={bandit_updates})");
                } else {
                    bandit_arm_idx = 2;
                }
            } else {
                bandit_arm_idx = picked_arm;
                bandit_lumen_shift = l_shift;
                if bandit.rollback_recommended {
                    bandit_note = format!(" | AutoBandit(rollback arm={bandit_arm_idx}, n={bandit_updates})");
                }
            }
        }
    }
    let cpu_bound_likely = est_base_fps >= est_cpu_fps_cap * 0.92
        && est_cpu_fps_cap < (final_cap as f32) * 1.15;
    let d3d12_max_frame_latency = if cpu_bound_likely
        || cpu_bound_reinvested
        || hdr4k30
        || optiflow_backend != ArkOptiFlowBackend::Off
        || !(audit.gpu_vendor == GpuVendor::Nvidia && !zero_gpu)
        || tier <= ArkGpuTier::Tier1Budget2Tflop
        || is_uma
    {
        2u32
    } else {
        1u32
    };
    let internal_w = (((disp_w as f32 * scale_pct as f32) / 100.0).round() as u32).max(480);
    let internal_h = (((disp_h as f32 * scale_pct as f32) / 100.0).round() as u32).max(270);

    // Cross-Setting Invariant Matrix:
    // 1. Native 100% scale => 0.0 mip bias (prevents foliage shimmer).
    // 2. Per-upscaler mip bias & DynamicRes operation mode.
    let dyn_res_decoupled = hdr4k30
        || scale_pct >= 100
        || opts.scale_step_delta != 0
        || optiflow_backend != ArkOptiFlowBackend::Off;
    let (mip_lod_bias, view_mip_bias_offset, dyn_res_op_mode) = if scale_pct >= 100 {
        (0.0f32, 0.0f32, if upscaler == ArkUpscaler::Tsr && !dyn_res_decoupled { 2u32 } else { 0u32 })
    } else if upscaler == ArkUpscaler::Tsr {
        (
            ((scale_pct as f32 / 100.0).log2() * 0.78).clamp(-1.35, -0.15),
            ((scale_pct as f32 / 100.0).log2() * 0.58).clamp(-0.95, -0.10),
            if dyn_res_decoupled { 0u32 } else { 2u32 },
        )
    } else {
        // DLSS / FSR / XeSS apply their own internal negative bias — keep residual bias gentle.
        (
            ((scale_pct as f32 / 100.0).log2() * 0.25).clamp(-0.40, -0.05),
            ((scale_pct as f32 / 100.0).log2() * 0.20).clamp(-0.30, -0.04),
            if dyn_res_decoupled { 0u32 } else { 1u32 },
        )
    };

    // Stock ASA Epic comparison + Multi-Point 3D Pareto Frontier
    let stock_load_mul = (1.0f32
        + if !vol_clouds { 0.48 } else if cloud_rt_mode == 0 { 0.28 } else { 0.0 }
        + if !vol_fog { 0.22 } else if fog_px >= 24 { 0.12 } else { 0.05 }
        + if lumen_gi_method == 0 { 0.40 } else if probe_ds >= 32 { 0.25 } else { 0.0 }
        + if vsm_pages < 4096 { 0.14 } else { 0.0 }
        + if atlas_px < 4096 { 0.08 } else { 0.0 }
        + if !use_fp16 { 0.08 } else { 0.0 }
        + if nanite_edge >= 2.0 { 0.12 } else { 0.0 }
        + lumen_opt_delta.max(0.0))
        .max(1.0);
    let est_stock_base_fps = (eff_tf * 8.2 * eff_relief * fg_base_mul
        / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
        .clamp(10.0, 540.0);
    let est_stock_fps = (est_stock_base_fps / stock_load_mul).clamp(4.0, 540.0);
    let est_stock_vram_mb = ark_estimate_vram_mb(
        ArkGpuTier::Tier4Enthusiast16Gb, disp_w, disp_h, scale_pct,
        stream_pool.max(2_048) + 768, 768, 4096, 4096, true, true, true, 252, 256, 1,
    );

    let pt_for = |sc: u32, vram: u64, fps: f32| -> (f64, f64, f64) {
        let c = ((sc as f64 / 100.0) * 0.72
            + if flagship_full { 0.28 } else if is_perceived_epic_1tf || tier >= ArkGpuTier::Tier2ApuMid6Gb { 0.22 } else { 0.14 })
            .clamp(0.10, 1.0);
        let h = (fps.min(est_cpu_fps_cap) as f64 / final_cap.max(24) as f64).clamp(0.10, 1.0);
        let v = (1.0 - (vram as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.06, 1.0);
        (c, h, v)
    };
    // Real discrete 4-state subsystem grid for 3D Pareto frontier (Eco, Mid, Solved, Ultra)
    let mut cand_pts: Vec<(f64, f64, f64)> = Vec::with_capacity(scales.len() * 4 + 1);
    let discrete_states: [(u32, bool, bool, u32, f64); 4] = [
        (0, false, false, 0, -0.10), // Eco
        (1, true, true, 1, -0.02),   // Mid
        (lumen_sel as u32, vol_clouds, vol_fog, vsm_sel as u32, 0.0), // Solved
        (3, true, true, 2, 0.07),    // Ultra
    ];
    for &(st_lumen, st_cl, st_fg, st_vsm, st_jnd) in &discrete_states {
        if (!st_cl && (opts.keep_all_on || clouds_lock == ArkFeatureToggle::On))
            || (!st_fg && (opts.keep_all_on || fog_lock == ArkFeatureToggle::On))
        {
            continue;
        }
        let st_relief = (1.0f32
            + if !st_cl { 0.30 } else { 0.0 }
            + if !st_fg { 0.14 } else { 0.0 }
            - (st_lumen as f32 - 1.0) * 0.05
            - (st_vsm as f32 - 1.0) * 0.03)
            .clamp(0.72, 1.45);
        let st_vram_delta: i64 = (st_lumen as i64 - 1) * 96 + (st_vsm as i64 - 1) * 96;
        let st_wf_save = if st_cl && cloud_rt_mode == 0 { 92u64 } else { 0u64 }
            + if st_fg && fog_px >= 24 { 40u64 } else { 0u64 };
        for &sc in &scales {
            if st_lumen == lumen_sel as u32
                && st_cl == vol_clouds
                && st_fg == vol_fog
                && st_vsm == vsm_sel as u32
                && sc == scale_pct
            {
                continue;
            }
            let c_fps = (eff_tf * 8.2 * st_relief * hw_rt_fps_mul * fg_base_mul * turbo_fps_mul
                / ((sc as f32 / 56.0).powf(1.85) * px_ratio))
                .clamp(10.0, 540.0);
            let c_vram_raw = ark_estimate_vram_mb(
                tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px,
                use_fp16, st_cl, st_fg, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
            );
            let c_vram = ((c_vram_raw as i64) + st_vram_delta + fg_vram_mb as i64
                + hw_rt_vram_mb as i64 - (st_wf_save as i64))
                .max(512) as u64;
            if c_vram <= usable_vram_mb || sc == scale_pct {
                let mut pt = pt_for(sc, c_vram, c_fps);
                pt.0 = (pt.0 + st_jnd).clamp(0.10, 1.0);
                cand_pts.push(pt);
            }
        }
    }
    let solved_pt = pt_for(scale_pct, est_vram_mb, est_base_fps);
    cand_pts.push(solved_pt);
    let frontier = filter_pareto_frontier_3d(&cand_pts);
    let pareto_frontier_size = frontier.len();
    let c_stock = (solved_pt.0 * 0.78).clamp(0.10, 0.92);
    let h_stock = (est_stock_fps as f64 / final_cap.max(24) as f64).clamp(0.06, 1.0);
    let v_stock = (1.0 - (est_stock_vram_mb as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.04, 1.0);
    let hv_boost = ark_pareto_hypervolume_3d(&frontier);
    let hv_stock = ark_pareto_hypervolume_3d(&[(c_stock, h_stock, v_stock)]);
    let hv_gain_pct = if hv_stock > 1e-6 { ((hv_boost - hv_stock) / hv_stock) * 100.0 } else { 0.0 };

    // Epic-preserving GameUserSettings [ScalabilityGroups]
    // Textures & ViewDistance stay High/Epic even on 1–2 TFLOP Perceived-Epic!
    let (mut sg_texture, mut sg_view_distance, mut sg_foliage, mut sg_gi, mut sg_shadow, mut sg_reflection, mut sg_effects, mut sg_postprocess, mut sg_shading, mut sg_aa) =
        if is_max_fps_1tf {
            (2, 2, 0, if lumen_gi_method == 0 { 0 } else { 1 }, 0, 0, 0, 1, 1, 1)
        } else {
            match tier {
                ArkGpuTier::Tier0Ultra1Tflop => (3, 3, 2, 1, 1, 1, 1, 2, 2, 2),
                ArkGpuTier::Tier1Budget2Tflop => (3, 3, 2, 2, 1, 1, 1, 2, 2, 2),
                ArkGpuTier::Tier2ApuMid6Gb => (3, 3, 2, 2, 2, 2, 2, 2, 2, 2),
                ArkGpuTier::Tier3UpperMid10Gb => (3, 3, 3, 2, 2, 2, 2, 3, 3, 3),
                ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf => (3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
            }
        };
    // Cross-Setting Invariant #5: honor user's in-game sliders (safe via all-10-group Scalability.ini)
    if opts.keep_all_on {
        sg_texture = sg_texture.max(2);
        sg_view_distance = sg_view_distance.max(2);
        sg_foliage = sg_foliage.max(2);
        sg_gi = sg_gi.max(2);
        sg_shadow = sg_shadow.max(2);
        sg_reflection = sg_reflection.max(2);
        sg_effects = sg_effects.max(2);
        sg_postprocess = sg_postprocess.max(2);
        sg_shading = sg_shading.max(2);
        sg_aa = sg_aa.max(2);
    }
    if opts.respect_ingame {
        if let Some(ip) = &loaded_prefs {
            let merge_sg = |cur: u32, v: u32| if opts.keep_all_on { cur.max(v) } else { v.min(4) };
            if let Some(v) = ip.sg_texture { sg_texture = merge_sg(sg_texture, v); }
            if let Some(v) = ip.sg_view_distance { sg_view_distance = merge_sg(sg_view_distance, v); }
            if let Some(v) = ip.sg_foliage { sg_foliage = merge_sg(sg_foliage, v); }
            if let Some(v) = ip.sg_gi { sg_gi = merge_sg(sg_gi, v); }
            if let Some(v) = ip.sg_shadow { sg_shadow = merge_sg(sg_shadow, v); }
            if let Some(v) = ip.sg_reflection { sg_reflection = merge_sg(sg_reflection, v); }
            if let Some(v) = ip.sg_effects { sg_effects = merge_sg(sg_effects, v); }
            if let Some(v) = ip.sg_postprocess { sg_postprocess = merge_sg(sg_postprocess, v); }
            if let Some(v) = ip.sg_shading { sg_shading = merge_sg(sg_shading, v); }
            if let Some(v) = ip.sg_aa { sg_aa = merge_sg(sg_aa, v); }
        }
    }

    if software_pt_active {
        lumen_trace_mesh_sdfs = true;
        lumen_mesh_sdf_dist_cm = lumen_mesh_sdf_dist_cm.max(240.0);
        lumen_srao_bent_normal = !lumen_diffuse_ssao_pre;
        lumen_trans_front_layer = true;
        lumen_refl_foliage_max_rough = 0.0;
        lumen_radiosity_update = (lumen_radiosity_update / 2).max(16);
    }
    let hw_rt_skip_backface = opts.rt_mode == ArkRtMode::HybridHwRt;
    let hw_rt_far_field = opts.rt_mode != ArkRtMode::HybridHwRt && flagship_full;
    let hw_rt_sw_gather_hybrid = opts.rt_mode == ArkRtMode::HybridHwRt;
    let hw_rt_translucent_refract = opts.rt_mode == ArkRtMode::NativeHwRt && flagship_full;
    if opts.rt_mode == ArkRtMode::HybridHwRt {
        lumen_refl_foliage_max_rough = 0.0;
    }
    let hdr10_mode = hdr4k30 || audit.hdr10_active;
    let (tsr_history_pct, tsr_sample_count, tsr_rejection_samples, tsr_update_quality, tsr_rejection_aa_quality, tsr_tile_overscan, tsr_velocity_clamp_samples, vrs_conservative) =
        if tsr_turbo_eff {
            if !hdr10_mode {
                use_fp16 = false;
            }
            lumen_refl_foliage_max_rough = 0.0;
            lumen_srao_downsample = 2;
            if !lumen_srao_bent_normal {
                lumen_irradiance_format = 1;
            }
            probe_ds = probe_ds.max(32);
            (100u32, 8u32, 1u32, 2u32, 1u32, 2u32, 2u32, false)
        } else {
            let h_pct = if tsr_sel >= 2 || tsr_history_pct_bonus { 200 } else { 100 };
            let r_smp = if flagship_full { 3 } else { 2 };
            let s_cnt = if is_max_fps_1tf { 8 } else if tier >= ArkGpuTier::Tier3UpperMid10Gb { 32 } else { 16 };
            (h_pct, s_cnt, r_smp, 3u32, 2u32, 3u32, 4u32, true)
        };
    if lumen_quality == ArkLumenQuality::Auto {
        if bandit_lumen_shift < 0 {
            probe_ds = (probe_ds * 2).min(32);
        } else if bandit_lumen_shift > 0 && !tsr_turbo_eff {
            probe_ds = (probe_ds / 2).max(probe_ds.min(16));
        }
    }
    let (chaos_cloth_substeps, chaos_cloth_iters) = match physics_tier {
        ArkPhysicsTier::CompactUma => (1u32, 2u32),
        ArkPhysicsTier::BalancedParallel => (2u32, 3u32),
        ArkPhysicsTier::FlagshipHighRate => (3u32, 4u32),
    };
    let lumen_radiance_probe_res = if flagship_full { 32 } else { 16 };
    let lumen_card_refresh = if flagship_full { 0.25 } else { 0.125 };
    let vsm_lod_bias_local = if flagship_full { -0.50 } else if tier == ArkGpuTier::Tier4Enthusiast16Gb { 0.0 } else { 0.50 };
    let vsm_samples_local = if flagship_full { 4 } else { 2 };
    let vsm_wpo_disable_lod_bias = match tier {
        ArkGpuTier::Tier0Ultra1Tflop | ArkGpuTier::Tier1Budget2Tflop => 0,
        ArkGpuTier::Tier2ApuMid6Gb | ArkGpuTier::Tier3UpperMid10Gb => 1,
        ArkGpuTier::Tier4Enthusiast16Gb => 2,
        ArkGpuTier::Tier5Flagship35Tf => if flagship_full { 3 } else { 0 },
    };
    // Cross-Setting Invariant #4: keep OneFrameThreadLag enabled (WukongBoost v3.6.0 parity — eliminates 20-35% CPU stall)
    let one_frame_thread_lag = true;
    let use_vsync = hdr4k30;
    let tsr_flicker_max_luma = if map_biome == ArkMapBiome::AberrationCave || hdr10_mode {
        2.5f32
    } else {
        4.0f32
    };
    // Cross-Setting Invariant #3: cap tonemap sharpen under HDR10 to avoid bright specular halos;
    // compensate +0.10 sharpness when Turbo-TSR softens temporal history.
    let base_sharpen: f32 = if scale_pct <= 56 { 0.45 } else { 0.0 };
    let raw_sharpen: f32 = if tsr_turbo_eff && scale_pct <= 56 {
        0.55
    } else if tsr_turbo_eff {
        0.10
    } else {
        base_sharpen
    };
    let tonemap_sharpen = if hdr10_mode { raw_sharpen.min(0.25) } else { raw_sharpen };
    let skeletal_mesh_lod_bias = if tier <= ArkGpuTier::Tier1Budget2Tflop || flagship_vram_clamped { 1u32 } else { 0u32 };
    let mut bloom_quality = if tier <= ArkGpuTier::Tier1Budget2Tflop || flagship_vram_clamped { 1u32 } else if flagship_full { 4u32 } else { 2u32 };
    let translucency_vol_dim = if tier <= ArkGpuTier::Tier1Budget2Tflop || flagship_vram_clamped { 32u32 } else if flagship_full { 64u32 } else { 48u32 };
    let gtao_downsample = if flagship_full { 0 } else { 1 };
    let sss_half_res = !flagship_full;
    let mut water_single_layer_refl = tier >= ArkGpuTier::Tier2ApuMid6Gb;
    if opts.keep_all_on || opts.profile == ArkGameplayProfile::PveScenic || software_pt_active {
        water_single_layer_refl = true;
    }
    let mut view_distance_scale = if flagship_full { 1.25f32 } else { 1.0f32 };
    let mut hlod_distance_scale = if flagship_full { 1.25f32 } else if tier <= ArkGpuTier::Tier1Budget2Tflop { 0.85f32 } else { 1.00f32 };
    if opts.profile == ArkGameplayProfile::PveScenic {
        view_distance_scale = (view_distance_scale * 1.10).min(1.35);
        hlod_distance_scale = (hlod_distance_scale * 1.10).min(1.35);
    }
    if opts.profile == ArkGameplayProfile::Pvp {
        wpo_dist = wpo_dist.min(2_200);
    }
    let streaming_frames_update = if flagship_full { 3 } else { 5 };
    // HyperPath runtime-safe UE 5.5 Lumen ray-reuse parameters
    let lumen_jitter_width = if tier <= ArkGpuTier::Tier2ApuMid6Gb { 1.0 } else { 0.5 };
    let lumen_temporal_dist_thresh = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.05
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        0.025
    } else {
        0.015
    };
    let lumen_foliage_backface = !is_max_fps_1tf;
    let lumen_refl_screen_steps = match tier {
        ArkGpuTier::Tier0Ultra1Tflop | ArkGpuTier::Tier1Budget2Tflop => 16,
        ArkGpuTier::Tier2ApuMid6Gb => 32,
        ArkGpuTier::Tier3UpperMid10Gb | ArkGpuTier::Tier4Enthusiast16Gb => 48,
        ArkGpuTier::Tier5Flagship35Tf => 64,
    };
    let lumen_surface_min_hits = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        16
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        8
    } else {
        4
    };
    let lumen_diffuse_ssao = lumen_diffuse_ssao_pre;
    let nanite_tessellation =
        !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_max_fps_1tf || flagship_vram_clamped);
    let mut vrs_contrast_adaptive = supports_vrs_tier2(&audit.gpu_name, audit.gpu_vendor)
        && (tier <= ArkGpuTier::Tier3UpperMid10Gb || flagship_vram_clamped);

    // v2.10.0 Full 9-group MaxSAT wire-back & 18 untapped safe UE 5.5 runtime CVars
    let rt_pool_multi_alias = true;
    let nanite_vsm_invalidate_lod = false;
    let parallel_prepass_post = true;
    let lazy_load_shaders = true;
    let lumen_hzb_fullres_depth = tier >= ArkGpuTier::Tier4Enthusiast16Gb
        && !flagship_vram_clamped
        && map_biome != ArkMapBiome::AberrationCave;
    let mut lumen_fast_update_amount = if map_biome == ArkMapBiome::AberrationCave
        || tier <= ArkGpuTier::Tier1Budget2Tflop
    {
        0.85f32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        0.70f32
    } else {
        0.50f32
    };
    let mut lumen_far_field = tier >= ArkGpuTier::Tier3UpperMid10Gb
        || (tier == ArkGpuTier::Tier2ApuMid6Gb
            && (matches!(map_biome, ArkMapBiome::OceanForest | ArkMapBiome::DesertExpanse)
                || opts.keep_all_on));
    if is_uma && tier <= ArkGpuTier::Tier1Budget2Tflop {
        lumen_far_field = false;
    }
    let mut lumen_card_texel_density = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        60u32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        90u32
    } else if flagship_full {
        150u32
    } else {
        120u32
    };
    if lumen_quality == ArkLumenQuality::Auto && lumen_gi_method == 1 {
        match lumen_sel {
            0 => {
                lumen_card_texel_density = lumen_card_texel_density.min(60);
                lumen_fast_update_amount = lumen_fast_update_amount.max(0.85);
                if tier <= ArkGpuTier::Tier2ApuMid6Gb {
                    lumen_far_field = false;
                }
            }
            1 => {
                lumen_card_texel_density = lumen_card_texel_density.clamp(75, 100);
            }
            2 => {
                lumen_card_texel_density = lumen_card_texel_density.max(100);
                if !is_uma && tier >= ArkGpuTier::Tier2ApuMid6Gb {
                    lumen_far_field = true;
                }
            }
            _ => {
                lumen_card_texel_density = if flagship_full { 150 } else { 120 };
                if !is_uma && tier >= ArkGpuTier::Tier2ApuMid6Gb {
                    lumen_far_field = true;
                }
            }
        }
    }
    if opts.rt_mode == ArkRtMode::HybridHwRt {
        lumen_far_field = false;
    }
    let mut water_refract_ds = if tier <= ArkGpuTier::Tier2ApuMid6Gb
        || map_biome == ArkMapBiome::DesertExpanse
    {
        2u32
    } else {
        1u32
    };
    let mut water_vsm_filter = !is_uma && tier >= ArkGpuTier::Tier2ApuMid6Gb;
    let sky_sample_max = if tier <= ArkGpuTier::Tier1Budget2Tflop
        || map_biome == ArkMapBiome::AberrationCave
    {
        16u32
    } else if flagship_full
        || (map_biome == ArkMapBiome::DesertExpanse && tier >= ArkGpuTier::Tier3UpperMid10Gb)
    {
        48u32
    } else {
        24u32
    };
    let sky_aerial_lut_w = if tier <= ArkGpuTier::Tier1Budget2Tflop { 16u32 } else { 32u32 };
    let cloud_sample_min = 2u32;
    let cloud_dist_max = 15.0f32;
    let mut vsm_max_light_age = if vsm_sel == 0 || tier <= ArkGpuTier::Tier2ApuMid6Gb {
        2u32
    } else if flagship_full && vsm_sel >= 2 {
        4u32
    } else {
        3u32
    };
    if opts.profile == ArkGameplayProfile::BossRaid {
        vsm_max_light_age = 2;
        lumen_fast_update_amount = 0.85;
    }
    let shadow_radius_thresh = if vsm_sel == 0 || tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.040f32
    } else if vsm_sel >= 2 && tier >= ArkGpuTier::Tier4Enthusiast16Gb && !flagship_vram_clamped {
        0.010f32
    } else {
        0.025f32
    };
    if nanite_sel == 0 && supports_vrs_tier2(&audit.gpu_name, audit.gpu_vendor) {
        vrs_contrast_adaptive = true;
    } else if nanite_sel >= 2 && flagship_full {
        vrs_contrast_adaptive = false;
    }
    let mut light_max_draw_dist = if tier <= ArkGpuTier::Tier1Budget2Tflop
        || (map_biome == ArkMapBiome::AberrationCave && tier <= ArkGpuTier::Tier2ApuMid6Gb)
    {
        0.75f32
    } else if flagship_full {
        1.25f32
    } else {
        1.00f32
    };
    match post_sel {
        0 => {
            water_refract_ds = 2;
            light_max_draw_dist = light_max_draw_dist.min(0.85);
            bloom_quality = bloom_quality.min(1);
        }
        2 if !is_uma && tier >= ArkGpuTier::Tier3UpperMid10Gb => {
            water_refract_ds = 1;
            water_vsm_filter = true;
            if flagship_full {
                light_max_draw_dist = light_max_draw_dist.max(1.25);
                bloom_quality = bloom_quality.max(3);
            }
        }
        _ => {}
    }
    let tsr_exposure_offset = 2.0f32;
    // v2.11.0 Zero-loss RDG, D3D12, HW RT Lumen, Tiled Water, Spike Guards & Upscaler Hygiene
    let rdg_cull_merge_parallel = true;
    let d3d12_cmd_batch_discard = true;
    let nanite_stream_async = async_compute;
    let lumen_refl_ssr_reconstruct = true;
    let lumen_refl_ssr_rough_scale = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.50f32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        0.75f32
    } else {
        1.00f32
    };
    let lumen_card_capture_factor = if tier <= ArkGpuTier::Tier1Budget2Tflop || flagship_vram_clamped {
        128.0f32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        64.0f32
    } else {
        32.0f32
    };
    let lumen_rad_cache_extent_cm = if map_biome == ArkMapBiome::AberrationCave
        || tier <= ArkGpuTier::Tier1Budget2Tflop
        || flagship_vram_clamped
    {
        2_000u32
    } else if tier >= ArkGpuTier::Tier4Enthusiast16Gb
        || (map_biome == ArkMapBiome::DesertExpanse && tier >= ArkGpuTier::Tier3UpperMid10Gb)
    {
        3_500u32
    } else {
        2_500u32
    };
    let water_tiled_composite = true;
    let cloud_shadow_spatial_filter = true;
    let cloud_hq_aerial = flagship_full
        || (tier >= ArkGpuTier::Tier3UpperMid10Gb && map_biome == ArkMapBiome::DesertExpanse);
    let vsm_max_ray_angle_deg = if tier <= ArkGpuTier::Tier1Budget2Tflop || flagship_vram_clamped {
        0.03f32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        0.04f32
    } else {
        0.05f32
    };
    let vsm_max_pages_evict = if tier <= ArkGpuTier::Tier2ApuMid6Gb { 16u32 } else { 32u32 };
    let landscape_lod_dist_scale = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.75f32
    } else if flagship_full {
        1.25f32
    } else {
        1.00f32
    };
    let foliage_min_screen_size = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.020f32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        0.012f32
    } else {
        0.005f32
    };
    let grass_max_async_tasks = logical_cores.clamp(2, 8);
    let mut niagara_max_gpu_spawn = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        250_000u32
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        500_000u32
    } else {
        1_000_000u32
    };
    if mod_vram_reserved_mb > 0 {
        niagara_max_gpu_spawn = (niagara_max_gpu_spawn * 80) / 100;
    }
    if opts.profile == ArkGameplayProfile::Pvp {
        niagara_max_gpu_spawn = (niagara_max_gpu_spawn * 70) / 100;
    } else if opts.profile == ArkGameplayProfile::BossRaid {
        niagara_max_gpu_spawn = (niagara_max_gpu_spawn * 65) / 100;
    }
    let tsr_separate_translucency = upscaler == ArkUpscaler::Tsr;
    let upscale_quality_level = if tier >= ArkGpuTier::Tier4Enthusiast16Gb {
        5u32
    } else if tier >= ArkGpuTier::Tier2ApuMid6Gb {
        4u32
    } else {
        3u32
    };
    // v2.12.0 Anti-stutter, moving-shadow VSM, HW RT lighting, SSS/TSR/Niagara & residency fields
    let skylight_capture_timeslice = true;
    let wp_block_on_slow_streaming = false;
    let stream_overlap_asset_level = true;
    let d3d12_residency_budget_mgmt = true;
    let vsm_lod_add = if tier <= ArkGpuTier::Tier1Budget2Tflop { 1.0f32 } else { 0.5f32 };
    let vsm_lod_bias_dir_moving = vsm_lod_bias_dir + vsm_lod_add;
    let vsm_lod_bias_local_moving = vsm_lod_bias_local + vsm_lod_add;
    let vsm_mark_coarse_pages = true;
    let hw_rt_max_iterations = if base_vram_mb >= 20_000 && opts.rt_mode != ArkRtMode::HybridHwRt {
        8_192u32
    } else {
        4_096u32
    };
    let hw_rt_pullback_bias = 8.0f32;
    let sss_checkerboard = !flagship_full;
    let gtao_thickness_blend = 0.50f32;
    let tsr_velocity_hole_filling = true;
    let occlusion_parallel_prim_fetch = true;
    let mesh_draw_use_cached = true;
    let bloom_async_compute = async_compute;
    let sky_transmittance_small_fmt = !flagship_full;
    let cloud_sky_ao_filter = true;
    let niagara_force_auto_pooling = true;
    // UE 5.5 `fx.Niagara.Scalability.TotalConcurrentEmitterBudget` is float MILLISECONDS (stock 10.0 ms).
    let niagara_concurrent_emitter_budget: f32 = if tier <= ArkGpuTier::Tier1Budget2Tflop
        || matches!(opts.profile, ArkGameplayProfile::BossRaid | ArkGameplayProfile::Pvp)
    {
        2.5
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        5.0
    } else {
        8.0
    };
    let niagara_global_sdf_trace = !is_constrained_uma && tier >= ArkGpuTier::Tier2ApuMid6Gb;
    let decal_fade_screen_size_mult = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        1.50f32
    } else if flagship_full {
        0.75f32
    } else {
        1.00f32
    };

    let use_reflex = audit.gpu_vendor == GpuVendor::Nvidia && !zero_gpu;
    let reflex_boost = use_reflex && !audit.sys_env.on_battery;
    let mut note = if audit.rebar_warning {
        "WARNING: Intel Arc Resizable BAR looks disabled — enable ReBAR in BIOS for major UE 5.5 gains".to_string()
    } else if flagship_vram_clamped {
        "WARNING: Beyond-Epic forced on <8GB/UMA host — pools clamped to prevent OOM crash".to_string()
    } else if is_flagship_35tf {
        format!(
            "35+TF Beyond-Epic: {}% {} TSR + full-res GTAO/SSS + {}K Lumen/VSM + VRR Reflex",
            tsr_history_pct,
            if use_fp16 { "FP16" } else { "R11G11B10" },
            atlas_px / 1024
        )
    } else if is_max_fps_1tf && policy == ArkPolicyMode::SinglePlayerMax {
        let cf_tag = if vol_clouds { "quarter-res clouds ON" } else { "clouds/fog off" };
        format!("1–2TF Max-FPS (Single-Player): {cf_tag} + Lumen stripped + thinned grass for peak FPS")
    } else if is_max_fps_1tf {
        let cf_tag = if vol_clouds { "quarter-res clouds ON" } else { "clouds off" };
        format!("1–2TF Max-FPS (BattlEye-Safe): {cf_tag} + R11G11B10 TSR + UMA VRAM guard")
    } else if is_perceived_epic_1tf {
        let cf_tag = if vol_clouds { "quarter-res clouds ON" } else { "clouds off" };
        format!("1–2TF Perceived-Epic: Epic textures + sharp MipBias + Software Lumen + R11G11B10 TSR + {cf_tag}")
    } else if hdr4k30 {
        "4K 30 Hz HDR TV lock: exact 33.33 ms pacing + sharp negative LOD + Software Lumen".to_string()
    } else if mode == ArkBoostMode::Auto && audit.sys_env.on_battery {
        "Battery Eco mode active: capped FPS for smooth handheld/laptop endurance".to_string()
    } else {
        "Balanced ASA UE 5.5 MaxSAT operating point (BattlEye-safe, zero injection)".to_string()
    };
    if opts.keep_all_on {
        note.push_str(" | Keep-All-ON (waste-free)");
    } else if opts.respect_ingame {
        note.push_str(" | Respect-InGame");
    }
    if upscaler_fallback {
        note.push_str(" | DLSS requires NVIDIA RTX — safely fell back to TSR");
    }
    if log_gpu_hang_heal {
        note.push_str(" | Self-heal: async compute off after GPU hang log");
    }
    if let Some(tr) = thermal_tr {
        note.push_str(&format!(" | Thermal throttle {:.2}x applied", tr));
    }
    if let Some(cf) = host_fps_calib {
        note.push_str(&format!(" | HostCalib={:.2}x", cf));
    }
    if mod_vram_reserved_mb > 0 {
        note.push_str(&format!(" | ModRes={}MB", mod_vram_reserved_mb));
    }
    if cpu_bound_reinvested {
        note.push_str(" | CPU-bound free GPU quality boost");
    }
    if opts.profile != ArkGameplayProfile::Standard {
        note.push_str(&format!(" | Profile={}", opts.profile.label()));
    }
    if !bandit_note.is_empty() {
        note.push_str(&bandit_note);
    }

    let storage_kind = audit.storage_kind;
    let storage_qd = audit.storage_qd.clamp(1, 12);
    let stream_amortize_copy = true;
    let mesh_draw_dynamic_instancing = true;
    let is_slow_disk = audit.storage_kind == ArkStorageKind::Hdd;
    let (stream_max_tex_per_frame, stream_static_comp_per_frame) =
        if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop || is_slow_disk {
            (2u32, 25u32)
        } else if is_flagship_35tf && !flagship_vram_clamped {
            (8u32, 100u32)
        } else {
            (4u32, 50u32)
        };
    let mut nanite_bw_limit_mb_s = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop || is_slow_disk {
        1.5f32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        12.0f32
    } else if tier >= ArkGpuTier::Tier3UpperMid10Gb {
        6.0f32
    } else {
        3.0f32
    };
    let mut stream_max_tex_per_frame = stream_max_tex_per_frame;
    if let Some(d_seq) = audit.measured_disk_seq_mb_s.filter(|v| v.is_finite() && *v > 0.0) {
        if d_seq < 250.0 {
            nanite_bw_limit_mb_s = nanite_bw_limit_mb_s.min(1.5);
            stream_max_tex_per_frame = stream_max_tex_per_frame.min(2);
        } else if d_seq >= 2_500.0 && !is_constrained_uma {
            nanite_bw_limit_mb_s = (nanite_bw_limit_mb_s * 1.25).min(16.0);
        }
    }
    let (vt_max_tiles_per_frame, vt_feedback_factor, lumen_mesh_cards_min_size) =
        if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop || usable_vram_mb < 6_500 {
            (4u32, 16u32, 40u32)
        } else if is_flagship_35tf && !flagship_vram_clamped {
            (16u32, 4u32, 10u32)
        } else {
            (8u32, 8u32, 20u32)
        };
    let sky_aerial_fast_opaque = !(is_flagship_35tf && !flagship_vram_clamped);
    let gc_clustering = true;
    let stream_hidden_prim_scale = if is_flagship_35tf && !flagship_vram_clamped {
        1.00f32
    } else if tier == ArkGpuTier::Tier4Enthusiast16Gb {
        0.75f32
    } else {
        0.50f32
    };
    let rt_pool_min_mb = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop {
        128u32
    } else if is_low_vram_dgpu {
        256u32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        1_000u32
    } else {
        400u32
    };
    let audio_max_channels = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop {
        32u32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        128u32
    } else {
        64u32
    };
    let net_max_client_rate = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop {
        100_000u32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        150_000u32
    } else {
        120_000u32
    };

    // UE 5.5 Fast-Loading IoDispatcher, Level Streaming & Async PSO Precaching
    let io_disp_buffer_mb = if audit.ram_mb >= 48_000 {
        128u32
    } else if audit.ram_mb >= 28_000 {
        64u32
    } else {
        32u32
    };
    let mut io_disp_cache_mb = if audit.ram_mb >= 48_000 {
        512u32
    } else if audit.ram_mb >= 28_000 {
        256u32
    } else if audit.ram_mb >= 14_000 {
        128u32
    } else {
        64u32
    };
    if mod_vram_reserved_mb > 0 && audit.ram_mb >= 16_000 {
        io_disp_cache_mb = (io_disp_cache_mb + 64).min(576);
    }
    let mut io_disp_buffer_kb = match storage_kind {
        ArkStorageKind::NvmeSsd => 512u32,
        ArkStorageKind::SataSsd | ArkStorageKind::Unknown => 256u32,
        ArkStorageKind::Hdd => 128u32,
    };
    if let Some(m_kb) = audit.measured_io_buf_kb.filter(|&k| (128..=512).contains(&k)) {
        io_disp_buffer_kb = m_kb;
    }
    if (64..=512).contains(&audit.utoc_block_kb) {
        let blk = audit.utoc_block_kb;
        let aligned = (io_disp_buffer_kb / blk).max(1) * blk;
        io_disp_buffer_kb = aligned.clamp(128, 512);
    }
    let io_disp_decomp_workers = logical_cores.saturating_sub(2).clamp(2, 12);
    let io_disp_sort_by_offset = storage_kind == ArkStorageKind::Hdd;
    let (level_stream_reg_granularity, level_stream_unreg_granularity) =
        if audit.ram_mb >= 28_000 && !is_slow_disk {
            (25u32, 15u32)
        } else {
            (15u32, 10u32)
        };
    let pso_precache_proxy_delay = if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
        1u32
    } else {
        0u32
    };
    let io_disp_decomp_on_starvation = true;
    let fast_load_priority_only =
        storage_kind == ArkStorageKind::Hdd || is_constrained_uma || audit.ram_mb <= 16_500;
    let pso_keep_in_memory = audit.gpu_vendor == GpuVendor::Nvidia;
    let (mut pso_keep_graphics_max, pso_keep_compute_max) = if audit.ram_mb >= 48_000 {
        (4_000u32, 1_024u32)
    } else if audit.ram_mb >= 28_000 {
        (2_000u32, 512u32)
    } else {
        (1_000u32, 256u32)
    };
    if mod_vram_reserved_mb > 0 {
        pso_keep_graphics_max = (pso_keep_graphics_max * 125) / 100;
    }
    let force_gc_after_stream_out = audit.ram_mb == 0 || audit.ram_mb <= 20_000;
    let cont_inc_gc_pending_purge = audit.ram_mb == 0 || audit.ram_mb < 28_000;

    ArkBoostPlan {
        mode,
        policy,
        upscaler,
        frame_gen_mode: fg_mode,
        optiflow_backend,
        optiflow_multiplier,
        presented_fps_target,
        optiflow_adapter_idx,
        optiflow_adapter_name,
        effective_tier: tier,
        vendor: audit.gpu_vendor,
        disp_w,
        disp_h,
        display_hz: disp_hz,
        hdr10_mode,
        is_uma,
        async_compute,
        use_reflex,
        reflex_boost,
        one_frame_thread_lag,
        use_vsync,
        tonemap_sharpen,
        zero_gpu_companion: zero_gpu,
        scale_pct,
        dyn_res_op_mode,
        dyn_res_min_pct: min_s,
        dyn_res_max_pct: max_s,
        dyn_res_budget_ms: budget_ms,
        keep_all_on: opts.keep_all_on,
        respect_ingame: opts.respect_ingame,
        quality_bias: eff_bias,
        gameplay_profile: opts.profile,
        cpu_bound_reinvested,
        map_biome,
        desktop_vram_reserved_mb,
        mod_vram_reserved_mb,
        fps_cap: final_cap,
        internal_w,
        internal_h,
        mip_lod_bias,
        view_mip_bias_offset,
        tsr_history_pct,
        tsr_r11g11b10: !use_fp16,
        tsr_sample_count,
        tsr_rejection_samples,
        tsr_flicker_period,
        tsr_flicker_max_luma,
        volumetric_clouds: vol_clouds,
        cloud_ray_steps: cloud_steps,
        cloud_shadow_map: cloud_shadow,
        cloud_rt_mode,
        cloud_empty_space_step,
        cloud_refl_ray_steps,
        cloud_shadow_res,
        cloud_sky_ao,
        volumetric_fog: vol_fog,
        fog_grid_px: fog_px,
        fog_grid_z: fog_z,
        fog_conservative_depth,
        fog_inject_sep_lights,
        fog_jitter,
        lumen_gi_method,
        lumen_probe_ds: probe_ds,
        lumen_radiance_probe_res,
        lumen_trace_budget: trace_b,
        lumen_atlas_px: atlas_px,
        lumen_card_refresh,
        lumen_refl_ds: refl_ds,
        lumen_refl_max_rough: refl_rough,
        lumen_probe_accum: p_acc,
        lumen_refl_accum: r_acc,
        lumen_direct_lighting_update,
        lumen_radiosity_update,
        lumen_quality,
        lumen_jitter_width,
        lumen_temporal_dist_thresh,
        lumen_foliage_backface,
        lumen_refl_screen_steps,
        lumen_surface_min_hits,
        lumen_diffuse_ssao,
        lumen_srao_bent_normal,
        lumen_srao_downsample,
        lumen_srao_temporal,
        lumen_srao_foliage_strength,
        lumen_srao_max_multibounce_albedo,
        lumen_refl_foliage_max_rough,
        lumen_rough_spec_max_rough,
        lumen_refl_smooth_bias,
        lumen_refl_bilateral_filter,
        lumen_stochastic_interp,
        lumen_radiosity_probe_spacing,
        lumen_global_sdf_res,
        lumen_translucency_grid_px,
        lumen_trace_oct_res,
        lumen_adaptive_probe_frac,
        lumen_irradiance_format,
        lumen_trace_mesh_sdfs,
        lumen_mesh_sdf_dist_cm,
        lumen_heightfield_steps,
        lumen_card_max_res,
        lumen_rad_cache_grid_res,
        lumen_rad_cache_keep_frames,
        lumen_trans_front_layer,
        lumen_trans_grid_z,
        lumen_trans_trace_from_vol,
        lumen_refl_temporal_dist_thresh,
        vsm_physical_pages: vsm_pages,
        vsm_lod_bias_local,
        vsm_lod_bias_dir,
        vsm_smrt_rays: smrt_rays,
        vsm_samples_local,
        vsm_wpo_disable_lod_bias,
        vsm_use_receiver_mask,
        vsm_one_pass_proj,
        vsm_smrt_adaptive,
        vsm_smrt_dither_scale,
        vsm_invalidate_use_hzb,
        gtao_downsample,
        sss_half_res,
        water_single_layer_refl,
        water_depth_prepass,
        view_distance_scale,
        foliage_wpo_disable_dist: wpo_dist,
        foliage_lod_scale: fol_lod,
        foliage_interaction: fol_interact,
        foliage_interact_dist,
        foliage_interact_dist_limit,
        foliage_interact_qty_limit,
        fluid_interaction: fluid_interact,
        skeletal_mesh_lod_bias,
        hlod_distance_scale,
        bloom_quality,
        translucency_vol_dim,
        sp_disable_base_fog,
        sp_grass_density_scale: sp_grass_density,
        sp_grass_size_scale: sp_grass_size,
        nanite_max_px_per_edge: nanite_edge,
        nanite_pool_mb: nanite_pool,
        nanite_tessellation,
        vrs_contrast_adaptive,
        streaming_pool_mb: stream_pool,
        streaming_temp_mb: stream_temp,
        streaming_frames_update,
        fast_load: false,
        stream_async_time_limit_ms,
        stream_priority_extra_ms,
        stream_actors_update_ms,
        stream_unreg_comp_ms,
        d3d12_max_frame_latency,
        auto_bandit_delta,
        bandit_updates,
        bandit_arm_idx,
        bandit_lumen_shift,
        vt_pool_scale: vt_scale,
        vt_max_uploads: vt_up,
        max_anisotropy: aniso,
        sg_texture,
        sg_view_distance,
        sg_foliage,
        sg_gi,
        sg_shadow,
        sg_reflection,
        sg_effects,
        sg_postprocess,
        sg_shading,
        sg_aa,
        physics_tier,
        chaos_async_physics,
        phys_harmonic_hz,
        phys_substeps,
        phys_max_substep_dt,
        phys_max_delta_time,
        chaos_solver_iterations,
        chaos_pushout_iterations,
        chaos_projection_iterations,
        chaos_use_manifolds,
        chaos_sleep_enabled,
        chaos_parallel_anim_blend,
        chaos_cloth_parallel,
        chaos_cloth_enabled,
        chaos_cloth_min_batch,
        chaos_cloth_substeps,
        chaos_cloth_iters,
        chaos_rban_enabled,
        chaos_rban_substeps,
        chaos_aabb_slice_sec,
        chaos_constraint_pool_warm,
        chaos_min_parallel_task_size,
        chaos_debris_budget,
        chaos_worker_threads,
        phys_offload_backend,
        storage_kind,
        storage_qd,
        stream_amortize_copy,
        stream_max_tex_per_frame,
        stream_static_comp_per_frame,
        nanite_bw_limit_mb_s,
        vt_max_tiles_per_frame,
        vt_feedback_factor,
        lumen_mesh_cards_min_size,
        sky_aerial_fast_opaque,
        mesh_draw_dynamic_instancing,
        gc_clustering,
        stream_hidden_prim_scale,
        rt_pool_min_mb,
        audio_max_channels,
        net_max_client_rate,
        io_disp_buffer_mb,
        io_disp_cache_mb,
        io_disp_buffer_kb,
        io_disp_decomp_workers,
        io_disp_sort_by_offset,
        level_stream_reg_granularity,
        level_stream_unreg_granularity,
        pso_precache_proxy_delay,
        io_disp_decomp_on_starvation,
        fast_load_priority_only,
        pso_keep_in_memory,
        pso_keep_graphics_max,
        pso_keep_compute_max,
        force_gc_after_stream_out,
        cont_inc_gc_pending_purge,
        rt_pool_multi_alias,
        nanite_vsm_invalidate_lod,
        parallel_prepass_post,
        lazy_load_shaders,
        lumen_hzb_fullres_depth,
        lumen_fast_update_amount,
        lumen_far_field,
        lumen_card_texel_density,
        water_refract_ds,
        water_vsm_filter,
        sky_sample_max,
        sky_aerial_lut_w,
        cloud_sample_min,
        cloud_dist_max,
        vsm_max_light_age,
        shadow_radius_thresh,
        light_max_draw_dist,
        tsr_exposure_offset,
        rdg_cull_merge_parallel,
        d3d12_cmd_batch_discard,
        nanite_stream_async,
        lumen_hw_raytracing,
        lumen_refl_ssr_reconstruct,
        lumen_refl_ssr_rough_scale,
        lumen_card_capture_factor,
        lumen_rad_cache_extent_cm,
        water_tiled_composite,
        cloud_shadow_spatial_filter,
        cloud_hq_aerial,
        vsm_max_ray_angle_deg,
        vsm_max_pages_evict,
        landscape_lod_dist_scale,
        foliage_min_screen_size,
        grass_max_async_tasks,
        niagara_max_gpu_spawn,
        tsr_separate_translucency,
        upscale_quality_level,
        skylight_capture_timeslice,
        wp_block_on_slow_streaming,
        stream_overlap_asset_level,
        d3d12_residency_budget_mgmt,
        vsm_lod_bias_dir_moving,
        vsm_lod_bias_local_moving,
        vsm_mark_coarse_pages,
        hw_rt_lighting_mode,
        hw_rt_max_iterations,
        hw_rt_pullback_bias,
        rt_mode: opts.rt_mode,
        software_pt_active,
        tsr_turbo: tsr_turbo_eff,
        tsr_update_quality,
        tsr_rejection_aa_quality,
        tsr_tile_overscan,
        tsr_velocity_clamp_samples,
        hw_rt_skip_backface,
        hw_rt_far_field,
        hw_rt_sw_gather_hybrid,
        hw_rt_translucent_refract,
        vrs_conservative,
        sss_checkerboard,
        gtao_thickness_blend,
        tsr_velocity_hole_filling,
        occlusion_parallel_prim_fetch,
        mesh_draw_use_cached,
        bloom_async_compute,
        sky_transmittance_small_fmt,
        cloud_sky_ao_filter,
        niagara_force_auto_pooling,
        niagara_concurrent_emitter_budget,
        niagara_global_sdf_trace,
        decal_fade_screen_size_mult,
        maxsat_ok: sat.sat,
        pareto_frontier_size,
        est_cpu_fps_cap,
        cpu_bound_likely,
        calib_applied,
        hv_boost,
        hv_stock,
        hv_gain_pct,
        est_vram_mb,
        est_base_fps,
        est_stock_fps,
        est_stock_vram_mb,
        usable_vram_mb,
        note,
    }
}


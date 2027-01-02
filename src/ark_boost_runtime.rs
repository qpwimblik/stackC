//! ArkBoost v2.13.0 — Runtime Win32 Governance, Atomic Apply/Restore, NVAPI DRS,
//! Batched Active-Map Pre-Warmer, Overlapped Launch & Load-Burst Profiler.
//!
//! `fan_out = 6`: `crate::ark_boost_core`, `crate::ark_boost_ini`, `crate::ark_boost_winrt`,
//! `crate::deep_entropy_stream`, `crate::deep_hw`, `crate::ue5_boost_stoch`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::ark_boost_core::{
    classify_ark_gpu_tier, classify_ark_roofline, discover_ark_curseforge_mod_dirs,
    estimate_ark_gpu_tflops, inspect_ue5_utoc_file, load_ark_session_calib,
    probe_ark_host, probe_live_battery_state, query_live_vram_pressure, resolve_ark_saved_dir,
    save_ark_session_calib, save_ark_storage_bench_cache, solve_ark_boost_plan_for,
    solve_ark_boost_plan_full, supports_safe_async_compute, ArkBoostMode, ArkBoostPlan,
    ArkFrameGenMode, ArkHostAudit,
    ArkOptiFlowBackend, ArkPolicyMode, ArkSessionCalib, ArkStorageKind, ArkUpscaler, GpuVendor,
    ARK_BOOST_VERSION,
};
pub use crate::ark_boost_ini::{
    audit_vendor_driver_parity, format_ark_live_console_presets, preview_ark_ini_diff,
};
use crate::ark_boost_ini::{
    ark_read_ini_lossy, build_ark_engine_cvars, clear_readonly_if_needed, write_atomic_bytes, write_atomic_str, build_ark_scalability_ini, has_active_ini_key_ci, has_active_ini_kv_ci,
    has_active_ini_prefix, has_exact_ini_line, has_exact_ini_line_in_section, is_symlink_path,
    patch_ark_engine_ini, patch_ark_game_user_settings, ArkApplyReport, ArkDriftReport,
    ARK_MANAGED_BEGIN, ARK_MANAGED_END, ARK_NET_BEGIN, ARK_NET_END, ARK_PHYS_BEGIN, ARK_PHYS_END,
};
use crate::deep_hw::{
    bench_unbuffered_file_win32, prefetch_file_standby_win32,
    prefetch_files_standby_batched_win32, query_file_first_lcn_win32, sample_memory_stats,
};


static WATCH_STOP: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
unsafe extern "system" fn ark_ctrl_handler(_ctrl_type: u32) -> i32 {
    WATCH_STOP.store(true, Ordering::Relaxed);
    1
}

#[derive(Clone, Debug, Default)]
pub struct ArkPrewarmReport {
    pub files_found: usize,
    pub files_warmed: usize,
    pub budget_mb: u64,
    pub storage_qd: usize,
    pub warmed_mb: f64,
    pub prefetch_api_hits: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
    pub active_map: String,
}

#[derive(Clone, Debug, Default)]
pub struct ArkLoadBenchReport {
    pub fixture_mb: u64,
    pub storage_kind: String,
    pub storage_qd: usize,
    pub phys_unbuffered_ok: bool,
    pub phys_seq_mb_s: f64,
    pub phys_seq_us_per_chunk: f64,
    pub phys_rand_mb_s: f64,
    pub phys_rand_us_per_chunk: f64,
    pub recommended_qd: usize,
    pub recommended_io_buf_kb: u32,
    pub prefetch_mb_s: f64,
    pub prefetch_api_hit: bool,
    pub seq_read_mb_s: f64,
    pub seq_us_per_chunk: f64,
    pub rand_read_mb_s: f64,
    pub rand_us_per_chunk: f64,
    pub elapsed_ms: f64,
    pub note: String,
}


pub fn is_ark_running() -> bool {
    !crate::ark_boost_winrt::find_ark_pids().is_empty()
}

pub fn apply_ark_boost_to_dir(
    cfg_dir: &Path,
    plan: &ArkBoostPlan,
    force: bool,
) -> Result<ArkApplyReport, String> {
    if !force && is_ark_running() {
        return Err("ArkAscended.exe is running — close the game before applying (or pass --force).".into());
    }
    fs::create_dir_all(cfg_dir).map_err(|e| format!("mkdir {}: {e}", cfg_dir.display()))?;
    let mut rep = ArkApplyReport {
        config_dir: cfg_dir.display().to_string(),
        ..ArkApplyReport::default()
    };

    let files: [(&str, &str); 3] = [
        ("Engine.ini", "Engine.ini.pre_ark_boost.bak"),
        ("GameUserSettings.ini", "GameUserSettings.ini.pre_ark_boost.bak"),
        ("Scalability.ini", "Scalability.ini.pre_ark_boost.bak"),
    ];
    for (name, bak_name) in files {
        let target = cfg_dir.join(name);
        let bak = cfg_dir.join(bak_name);
        if is_symlink_path(&target) || is_symlink_path(&bak) {
            return Err(format!("Refusing to modify symlinked config file: {}", target.display()));
        }
        if clear_readonly_if_needed(&target) {
            rep.readonly_cleared += 1;
        }
        if target.is_file() && !bak.is_file() {
            let bytes = fs::read(&target)
                .map_err(|e| format!("backup read {}: {e}", target.display()))?;
            write_atomic_bytes(&bak, &bytes)
                .map_err(|e| format!("backup write {}: {e}", bak.display()))?;
            match name {
                "Engine.ini" => rep.engine_backup = true,
                "GameUserSettings.ini" => rep.gus_backup = true,
                _ => rep.scalability_backup = true,
            }
        }
    }

    let eng_path = cfg_dir.join("Engine.ini");
    let eng_raw_bytes = fs::read(&eng_path).ok();
    let eng_src = ark_read_ini_lossy(&eng_path)?;
    let eng_new = patch_ark_engine_ini(&eng_src, plan);
    let eng_count = build_ark_engine_cvars(plan).len()
        + 2
        + if plan.policy == ArkPolicyMode::SinglePlayerMax {
            if plan.chaos_async_physics { 4 } else { 5 }
        } else {
            0
        };
    if eng_raw_bytes.as_deref() != Some(eng_new.as_bytes()) {
        write_atomic_str(&eng_path, &eng_new)?;
        rep.settings_written += eng_count;
    }

    let gus_path = cfg_dir.join("GameUserSettings.ini");
    let gus_raw_bytes = fs::read(&gus_path).ok();
    let gus_src = ark_read_ini_lossy(&gus_path)?;
    let gus_new = patch_ark_game_user_settings(&gus_src, plan);
    if gus_raw_bytes.as_deref() != Some(gus_new.as_bytes()) {
        write_atomic_str(&gus_path, &gus_new)?;
        rep.settings_written += 26; // 15 ShooterGameUserSettings + 11 ScalabilityGroups
    }

    let sca_path = cfg_dir.join("Scalability.ini");
    let sca_raw_bytes = fs::read(&sca_path).ok();
    let sca_new = build_ark_scalability_ini(plan);
    if sca_raw_bytes.as_deref() != Some(sca_new.as_bytes()) {
        write_atomic_str(&sca_path, &sca_new)?;
        rep.settings_written += sca_new
            .lines()
            .filter(|l| {
                let t = l.trim();
                !t.is_empty() && !t.starts_with(';') && !t.starts_with('[') && t.contains('=')
            })
            .count();
    }

    Ok(rep)
}



pub fn audit_ark_boost_drift(cfg_dir: &Path, plan: &ArkBoostPlan) -> ArkDriftReport {
    let mut rep = ArkDriftReport::default();
    let eng_path = cfg_dir.join("Engine.ini");
    if eng_path.is_file() {
        rep.files_present += 1;
        if let Ok(txt) = ark_read_ini_lossy(&eng_path) {
            if !has_exact_ini_line(&txt, ARK_MANAGED_BEGIN)
                || !has_exact_ini_line(&txt, ARK_MANAGED_END)
            {
                rep.drifted = true;
                rep.reasons.push("Engine.ini missing ark_boost managed block".into());
            } else {
                for (sec, expect) in [
                    ("[SystemSettings]", format!("r.VolumetricCloud={}", if plan.volumetric_clouds { 1 } else { 0 })),
                    ("[SystemSettings]", format!("r.TSR.History.R11G11B10={}", if plan.tsr_r11g11b10 { 1 } else { 0 })),
                    ("[SystemSettings]", format!("r.TSR.History.ScreenPercentage={}", plan.tsr_history_pct)),
                    ("[SystemSettings]", format!("r.Shadow.Virtual.MaxPhysicalPages={}", plan.vsm_physical_pages)),
                    ("[SystemSettings]", format!("r.LumenScene.SurfaceCache.AtlasSize={}", plan.lumen_atlas_px)),
                    ("[SystemSettings]", format!("r.LumenScene.DirectLighting.UpdateFactor={}", plan.lumen_direct_lighting_update)),
                    ("[SystemSettings]", format!("r.LumenScene.Radiosity.UpdateFactor={}", plan.lumen_radiosity_update)),
                    ("[SystemSettings]", format!("r.LumenScene.Radiosity.ProbeSpacing={}", plan.lumen_radiosity_probe_spacing)),
                    ("[SystemSettings]", format!("r.LumenScene.GlobalSDF.Resolution={}", plan.lumen_global_sdf_res)),
                    ("[SystemSettings]", format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={}", plan.lumen_trace_oct_res)),
                    ("[SystemSettings]", format!("r.Lumen.TraceMeshSDFs={}", u8::from(plan.lumen_trace_mesh_sdfs))),
                    ("[SystemSettings]", format!("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength={:.2}", plan.lumen_srao_foliage_strength)),
                    ("[SystemSettings]", format!("r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations={}", plan.lumen_refl_screen_steps)),
                    ("[SystemSettings]", format!("r.Nanite.Tessellation={}", if plan.nanite_tessellation { 1 } else { 0 })),
                    ("[SystemSettings]", format!("r.VRS.ContrastAdaptiveShading={}", if plan.vrs_contrast_adaptive { 1 } else { 0 })),
                    ("[SystemSettings]", format!("r.GTAO.Downsample={}", plan.gtao_downsample)),
                    ("[SystemSettings]", format!("p.Chaos.Solver.Collision.UseManifolds={}", u8::from(plan.chaos_use_manifolds))),
                    ("[SystemSettings]", format!("p.Chaos.MaxNumWorkers={}", plan.chaos_worker_threads)),
                    ("[SystemSettings]", format!("fx.Niagara.Scalability.TotalConcurrentEmitterBudget={:.1}", plan.niagara_concurrent_emitter_budget)),
                    ("[SystemSettings]", format!("gc.CreateGCClusters={}", if plan.gc_clustering { 1 } else { 0 })),
                    ("[/Script/OnlineSubsystemUtils.IpNetDriver]", format!("MaxClientRate={}", plan.net_max_client_rate)),
                    ("[SystemSettings]", "r.PSOPrecaching=1".to_string()),
                    ("[SystemSettings]", format!("s.IoDispatcherBufferMemoryMB={}", plan.io_disp_buffer_mb)),
                    ("[SystemSettings]", format!("s.IoDispatcherCacheSizeMB={}", plan.io_disp_cache_mb)),
                    ("[SystemSettings]", format!("s.IoDispatcherCanDecompressOnStarvation={}", u8::from(plan.io_disp_decomp_on_starvation))),
                    ("[SystemSettings]", format!("s.ForceGCAfterLevelStreamedOut={}", if plan.force_gc_after_stream_out { 1 } else { 0 })),
                    ("[SystemSettings]", format!("r.Shadow.Virtual.OnePassProjection={}", u8::from(plan.vsm_one_pass_proj))),
                    ("[SystemSettings]", format!("r.VolumetricFog.ConservativeDepth={}", u8::from(plan.fog_conservative_depth))),
                    ("[SystemSettings]", format!("r.MeshDrawCommands.ParallelPassSetup={}", u8::from(plan.parallel_prepass_post))),
                    ("[SystemSettings]", format!("r.RenderTargetPool.AllowMultipleAliasing={}", u8::from(plan.rt_pool_multi_alias))),
                    ("[SystemSettings]", format!("r.Nanite.VSMInvalidateOnLODDelta={}", u8::from(plan.nanite_vsm_invalidate_lod))),
                    ("[SystemSettings]", format!("r.RDG.CullPasses={}", u8::from(plan.rdg_cull_merge_parallel))),
                    ("[SystemSettings]", format!("D3D12.CommandListBatchingMode={}", u8::from(plan.d3d12_cmd_batch_discard))),
                    ("[SystemSettings]", format!("r.Water.SingleLayer.TiledComposite={}", u8::from(plan.water_tiled_composite))),
                    ("[SystemSettings]", format!("r.SkyLight.RealTimeReflectionCapture.TimeSlice={}", u8::from(plan.skylight_capture_timeslice))),
                    ("[SystemSettings]", format!("wp.Runtime.BlockOnSlowStreaming={}", u8::from(plan.wp_block_on_slow_streaming))),
                    ("[SystemSettings]", format!("D3D12.ResidencyManagement={}", u8::from(plan.d3d12_residency_budget_mgmt))),
                    ("[SystemSettings]", format!("r.TSR.Velocity.HoleFill={}", u8::from(plan.tsr_velocity_hole_filling))),
                    ("[SystemSettings]", format!("r.TSR.History.UpdateQuality={}", plan.tsr_update_quality)),
                    ("[SystemSettings]", format!("r.Tonemapper.Sharpen={:.2}", plan.tonemap_sharpen)),
                    ("[SystemSettings]", format!("D3D12.MaximumFrameLatency={}", plan.d3d12_max_frame_latency)),
                    ("[SystemSettings]", format!("r.ShaderPipelineCache.BatchTime={}", if plan.fast_load { "24.0" } else { "16.0" })),
                    ("[SystemSettings]", format!("r.ShaderPipelineCache.PrecompileBatchTime={}", if plan.fast_load { "24.0" } else { "16.0" })),
                    ("[SystemSettings]", format!("s.AsyncLoadingUseFullTimeLimit={}", u8::from(plan.fast_load))),
                    ("[SystemSettings]", format!("s.AsyncLoadingTimeLimit={:.1}", plan.stream_async_time_limit_ms)),
                    ("[SystemSettings]", format!("s.LevelStreamingActorsUpdateTimeLimit={:.1}", plan.stream_actors_update_ms)),
                ] {
                    if !has_exact_ini_line_in_section(&txt, sec, &expect) {
                        rep.drifted = true;
                        rep.reasons.push(format!("Engine.ini drift ({sec}): expected {expect}"));
                    }
                }
                if plan.lumen_hw_raytracing
                    && !has_exact_ini_line_in_section(&txt, "[SystemSettings]", "r.Lumen.HardwareRayTracing=1")
                {
                    rep.drifted = true;
                    rep.reasons.push("Engine.ini drift ([SystemSettings]): expected r.Lumen.HardwareRayTracing=1".into());
                }
                if has_active_ini_key_ci(&txt, "r.lumenscene.lighting.updatefactor")
                    || has_active_ini_prefix(&txt, "r.lumenscene.lighting.updatefactor=")
                {
                    rep.drifted = true;
                    rep.reasons.push("Engine.ini contains legacy inverted r.LumenScene.Lighting.UpdateFactor".into());
                }
                if plan.policy == ArkPolicyMode::MultiplayerSafe
                    && (has_active_ini_kv_ci(&txt, "r.fog", "0")
                        || has_active_ini_kv_ci(&txt, "r.fog", "0.0")
                        || has_active_ini_kv_ci(&txt, "r.fog", "false")
                        || has_active_ini_key_ci(&txt, "grass.densityscale")
                        || has_active_ini_key_ci(&txt, "grass.sizescale")
                        || has_active_ini_key_ci(&txt, "r.dynamicglobalilluminationmethod")
                        || has_active_ini_key_ci(&txt, "p.asyncinterpolationmultiplier")
                        || has_active_ini_key_ci(&txt, "p.asyncsceneenabled")
                        || has_exact_ini_line_in_section(&txt, "[/Script/Engine.PhysicsSettings]", "bSubstepping=True")
                        || has_exact_ini_line_in_section(&txt, "[/Script/Engine.PhysicsSettings]", "bTickPhysicsAsync=True")
                        || has_active_ini_kv_ci(&txt, "bsubstepping", "true")
                        || has_active_ini_kv_ci(&txt, "btickphysicsasync", "true"))
                {
                    rep.drifted = true;
                    rep.reasons.push("Engine.ini contains SP-only CVars under MultiplayerSafe policy".into());
                } else if plan.policy == ArkPolicyMode::SinglePlayerMax {
                    if plan.chaos_async_physics
                        && !has_exact_ini_line_in_section(&txt, "[/Script/Engine.PhysicsSettings]", "bTickPhysicsAsync=True")
                    {
                        rep.drifted = true;
                        rep.reasons.push("Engine.ini missing SP bTickPhysicsAsync=True".into());
                    } else if !plan.chaos_async_physics
                        && !has_exact_ini_line_in_section(&txt, "[/Script/Engine.PhysicsSettings]", "bSubstepping=True")
                    {
                        rep.drifted = true;
                        rep.reasons.push("Engine.ini missing SP bSubstepping=True".into());
                    }
                }
            }
        }
    } else {
        rep.drifted = true;
        rep.reasons.push("Engine.ini not found".into());
    }

    let gus_path = cfg_dir.join("GameUserSettings.ini");
    if gus_path.is_file() {
        rep.files_present += 1;
        if let Ok(txt) = ark_read_ini_lossy(&gus_path) {
            for (sec, expect) in [
                ("[ScalabilityGroups]", format!("sg.TextureQuality={}", plan.sg_texture)),
                ("[ScalabilityGroups]", format!("sg.ResolutionQuality={:.6}", plan.scale_pct as f64)),
                ("[/Script/ShooterGame.ShooterGameUserSettings]", format!("FrameRateLimit={:.6}", plan.fps_cap as f64)),
                ("[/Script/ShooterGame.ShooterGameUserSettings]", format!("bDisableVolumetricClouds={}", if plan.volumetric_clouds { "False" } else { "True" })),
                ("[/Script/ShooterGame.ShooterGameUserSettings]", format!("bEnableFoliageInteraction={}", if plan.foliage_interaction { "True" } else { "False" })),
                ("[/Script/ShooterGame.ShooterGameUserSettings]", format!("bEnableFluidInteraction={}", if plan.fluid_interaction { "True" } else { "False" })),
            ] {
                if !has_exact_ini_line_in_section(&txt, sec, &expect) {
                    rep.drifted = true;
                    rep.reasons.push(format!("GameUserSettings.ini drift ({sec}): expected {expect}"));
                }
            }
        }
    } else {
        rep.drifted = true;
        rep.reasons.push("GameUserSettings.ini not found".into());
    }

    let sca_path = cfg_dir.join("Scalability.ini");
    if sca_path.is_file() {
        rep.files_present += 1;
        if let Ok(txt) = ark_read_ini_lossy(&sca_path) {
            if !has_exact_ini_line(&txt, ARK_MANAGED_BEGIN) {
                rep.drifted = true;
                rep.reasons.push("Scalability.ini missing ark_boost managed block".into());
            } else {
                let gi_sec = format!("[GlobalIlluminationQuality@{}]", plan.sg_gi.min(3));
                let sh_sec = format!("[ShadowQuality@{}]", plan.sg_shadow.min(3));
                let expect_oct = match plan.sg_gi.min(3) {
                    0 => plan.lumen_trace_oct_res.min(4),
                    1 => plan.lumen_trace_oct_res.min(6),
                    2 => plan.lumen_trace_oct_res.min(8),
                    _ => plan.lumen_trace_oct_res,
                };
                let sh_vsm_pct = match plan.sg_shadow.min(3) {
                    0 => 40u64,
                    1 => 60,
                    2 => 80,
                    _ => 100,
                };
                let expect_vsm = ((((plan.vsm_physical_pages as u64 * sh_vsm_pct) / 100) / 64) * 64)
                    .clamp(256, plan.vsm_physical_pages.max(256) as u64) as u32;
                for (sec, expect) in [
                    (gi_sec.as_str(), format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={expect_oct}")),
                    (gi_sec.as_str(), format!("r.LumenScene.DirectLighting.UpdateFactor={}", plan.lumen_direct_lighting_update)),
                    (gi_sec.as_str(), format!("r.Lumen.ScreenProbeGather.ShortRangeAO={}", if plan.lumen_diffuse_ssao { 0 } else { 1 })),
                    (gi_sec.as_str(), format!("r.LumenScene.Radiosity.UpdateFactor={}", plan.lumen_radiosity_update)),
                    (sh_sec.as_str(), format!("r.Shadow.Virtual.MaxPhysicalPages={expect_vsm}")),
                ] {
                    if !has_exact_ini_line_in_section(&txt, sec, &expect) {
                        rep.drifted = true;
                        rep.reasons.push(format!("Scalability.ini drift ({sec}): expected {expect}"));
                    }
                }
                for expect in [
                    "[ViewDistanceQuality@3]".to_string(),
                    "[EffectsQuality@3]".to_string(),
                    "[PostProcessQuality@3]".to_string(),
                    "[ShadingQuality@3]".to_string(),
                    "[TextureQuality@3]".to_string(),
                ] {
                    if !has_exact_ini_line(&txt, &expect) {
                        rep.drifted = true;
                        rep.reasons.push(format!("Scalability.ini drift: expected {expect}"));
                    }
                }
            }
        }
    } else {
        rep.drifted = true;
        rep.reasons.push("Scalability.ini not found".into());
    }
    rep
}

pub fn guard_ark_boost_config(
    cfg_dir: &Path,
    plan: &ArkBoostPlan,
    force: bool,
) -> Result<(ArkDriftReport, bool), String> {
    let dr = audit_ark_boost_drift(cfg_dir, plan);
    if dr.drifted {
        apply_ark_boost_to_dir(cfg_dir, plan, force)?;
        Ok((dr, true))
    } else {
        Ok((dr, false))
    }
}

pub fn restore_ark_configs(cfg_dir: &Path, force: bool) -> Result<String, String> {
    if !force && is_ark_running() {
        return Err("ArkAscended.exe is running — close the game before restoring.".into());
    }
    let mut restored = 0usize;
    let mut removed = 0usize;
    for (name, bak_name) in [
        ("Engine.ini", "Engine.ini.pre_ark_boost.bak"),
        ("GameUserSettings.ini", "GameUserSettings.ini.pre_ark_boost.bak"),
        ("Scalability.ini", "Scalability.ini.pre_ark_boost.bak"),
    ] {
        let target = cfg_dir.join(name);
        let bak = cfg_dir.join(bak_name);
        if is_symlink_path(&target) || is_symlink_path(&bak) {
            return Err(format!("Refusing to modify symlinked config file: {}", target.display()));
        }
        clear_readonly_if_needed(&target);
        if bak.is_file() {
            clear_readonly_if_needed(&bak);
            let bytes = fs::read(&bak).map_err(|e| format!("read {}: {e}", bak.display()))?;
            write_atomic_bytes(&target, &bytes).map_err(|e| format!("restore {}: {e}", target.display()))?;
            fs::remove_file(&bak).map_err(|e| format!("remove backup {}: {e}", bak.display()))?;
            restored += 1;
        } else if name == "Scalability.ini" && target.is_file() {
            if let Ok(txt) = ark_read_ini_lossy(&target) {
                if txt.contains(ARK_MANAGED_BEGIN) {
                    fs::remove_file(&target).map_err(|e| format!("remove {}: {e}", target.display()))?;
                    removed += 1;
                }
            }
        } else if name == "Engine.ini" && target.is_file() {
            if let Ok(txt) = ark_read_ini_lossy(&target) {
                if txt.contains(ARK_MANAGED_BEGIN)
                    || txt.contains(ARK_PHYS_BEGIN)
                    || txt.contains(ARK_NET_BEGIN)
                {
                    let norm = txt.replace("\r\n", "\n");
                    let mut kept = Vec::new();
                    let mut in_managed = false;
                    let mut in_phys_managed = false;
                    let mut in_net_managed = false;
                    for raw in norm.lines() {
                        let tr = raw.trim();
                        if tr == ARK_MANAGED_BEGIN { in_managed = true; continue; }
                        if tr == ARK_MANAGED_END { in_managed = false; continue; }
                        if tr == ARK_PHYS_BEGIN { in_phys_managed = true; continue; }
                        if tr == ARK_PHYS_END { in_phys_managed = false; continue; }
                        if tr == ARK_NET_BEGIN { in_net_managed = true; continue; }
                        if tr == ARK_NET_END { in_net_managed = false; continue; }
                        if tr.starts_with('[') && tr.ends_with(']') {
                            in_managed = false;
                            in_phys_managed = false;
                            in_net_managed = false;
                        }
                        if !in_managed && !in_phys_managed && !in_net_managed { kept.push(raw); }
                    }
                    let only_headers = kept.iter().all(|l| {
                        let t = l.trim();
                        t.is_empty()
                            || t.eq_ignore_ascii_case("[SystemSettings]")
                            || t.eq_ignore_ascii_case("[/Script/Engine.PhysicsSettings]")
                            || t.eq_ignore_ascii_case("[/Script/OnlineSubsystemUtils.IpNetDriver]")
                    });
                    if only_headers {
                        fs::remove_file(&target).map_err(|e| format!("remove {}: {e}", target.display()))?;
                        removed += 1;
                    } else {
                        write_atomic_str(&target, &(kept.join("\r\n") + "\r\n"))
                            .map_err(|e| format!("restore {}: {e}", target.display()))?;
                        restored += 1;
                    }
                }
            }
        }
    }
    Ok(format!("RESTORE_OK|restored={restored}|removed_managed={removed}|dir={}", cfg_dir.display()))
}

pub fn recommended_ark_prewarm_budget_mb_live(
    ram_mb: u64,
    avail_ram_mb: u64,
    override_mb: Option<u64>,
) -> u64 {
    if let Some(m) = override_mb {
        return m.clamp(64, 4_096);
    }
    let base = if ram_mb <= 8_500 {
        384
    } else if ram_mb <= 16_500 {
        1_024
    } else if ram_mb >= 30_000 {
        (ram_mb / 8).clamp(2_048, 4_096)
    } else {
        (ram_mb / 6).clamp(1_024, 2_048)
    };
    if avail_ram_mb > 0 {
        // Reserve ~2 GiB headroom so pre-warming never pushes Windows into paging.
        let safe_cap = avail_ram_mb.saturating_sub(2_048).clamp(256, 4_096);
        base.min(safe_cap)
    } else {
        base
    }
}

pub fn recommended_ark_prewarm_budget_mb(ram_mb: u64, override_mb: Option<u64>) -> u64 {
    recommended_ark_prewarm_budget_mb_live(ram_mb, 0, override_mb)
}

/// Discovers the most recently modified `.ark` save stem inside `Saved/SavedArksLocal` or `Saved/SavedArks`
/// (including 1-level `<Map>_WP/<Map>_WP.ark` subdirectories, skipping symlinks).
pub fn discover_ark_active_map_hint(saved_dir: &Path) -> Option<String> {
    let mut best: Option<(std::time::SystemTime, String)> = None;
    let mut consider = |p: &Path, meta: &fs::Metadata| {
        if !meta.is_file() { return; }
        if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) != Some(true) { return; }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()).filter(|s| !s.is_empty()) else { return };
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        let norm = stem.strip_suffix("_WP").unwrap_or(stem).to_string();
        if best.as_ref().map(|(bt, _)| mtime > *bt).unwrap_or(true) {
            best = Some((mtime, norm));
        }
    };
    for sub in ["SavedArksLocal", "SavedArks"] {
        let dir = saved_dir.join(sub);
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten().take(256) {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() { continue; }
            let p = ent.path();
            if ft.is_dir() {
                if let Ok(sub_rd) = fs::read_dir(&p) {
                    for sub_ent in sub_rd.flatten().take(64) {
                        let Ok(sft) = sub_ent.file_type() else { continue };
                        if sft.is_symlink() || !sft.is_file() { continue; }
                        if let Ok(sm) = sub_ent.metadata() {
                            consider(&sub_ent.path(), &sm);
                        }
                    }
                }
            } else if ft.is_file() {
                if let Ok(m) = ent.metadata() {
                    consider(&p, &m);
                }
            }
        }
    }
    best.map(|(_, s)| s)
}

/// Isolated per-app NVIDIA DRS tuning (`ArkAscended.exe` only — NEVER Base/Global profile).
/// Cleanly skips on AMD, Intel, or systems without `nvapi64.dll`.
#[cfg(windows)]
pub fn apply_ark_nvapi_drs_isolated(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> String {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(lpLibFileName: *const u8, hFile: *mut c_void, dwFlags: u32) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    if audit.gpu_vendor != GpuVendor::Nvidia {
        return "NV_DRS_SKIPPED|non_nvidia_gpu".to_string();
    }
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    static NVMOD: OnceLock<isize> = OnceLock::new();
    static NV_INIT_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static NV_INIT_LOCK: Mutex<()> = Mutex::new(());
    let _nv_guard = NV_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: cached process-lifetime handle to System32 `nvapi64.dll`.
    let h = *NVMOD.get_or_init(|| unsafe {
        LoadLibraryExA(c"nvapi64.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
    });
    if h == 0 {
        return "NV_DRS_SKIPPED|nvapi64_missing".to_string();
    }
    // SAFETY: queries standard NVAPI DRS entrypoints; every pointer is null-checked before call.
    unsafe {
        let qi_ptr = GetProcAddress(h, c"nvapi_QueryInterface".as_ptr().cast());
        if qi_ptr.is_null() {
            return "NV_DRS_SKIPPED|qi_missing".to_string();
        }
        let qi: unsafe extern "system" fn(u32) -> *const c_void = std::mem::transmute_copy(&qi_ptr);
        let (p_init, p_cs, p_ds, p_ld, p_sv, p_fp, p_fa, p_ss) = (
            qi(0x0150_E828), qi(0x0694_D52E), qi(0xDAD9_CFF8), qi(0x375D_BD6B),
            qi(0xFCBC_7E14), qi(0x7E4A_9A0B), qi(0xEEE5_66B2), qi(0x577D_D202),
        );
        if p_init.is_null() || p_cs.is_null() || p_ds.is_null() || p_ld.is_null()
            || p_sv.is_null() || p_fp.is_null() || p_fa.is_null() || p_ss.is_null()
        {
            return "NV_DRS_SKIPPED|symbols_missing".to_string();
        }
        let f_init: unsafe extern "system" fn() -> i32 = std::mem::transmute_copy(&p_init);
        let f_cs: unsafe extern "system" fn(*mut *mut c_void) -> i32 = std::mem::transmute_copy(&p_cs);
        let f_ds: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute_copy(&p_ds);
        let f_ld: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute_copy(&p_ld);
        let f_sv: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute_copy(&p_sv);
        let f_fp: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32 =
            std::mem::transmute_copy(&p_fp);
        let f_fa: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void, *mut NvDrsApplication) -> i32 =
            std::mem::transmute_copy(&p_fa);
        let f_ss: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut NvDrsSetting) -> i32 =
            std::mem::transmute_copy(&p_ss);

        #[repr(C)]
        struct NvDrsApplication {
            version: u32,
            is_predefined: u32,
            app_name: [u16; 2048],
            friendly_name: [u16; 2048],
            launcher: [u16; 2048],
            file_in_folder: [u16; 2048],
            flags: u32,
            command_line: [u16; 2048],
        }
        #[repr(C)]
        struct NvDrsSetting {
            version: u32,
            name: [u16; 2048],
            setting_id: u32,
            setting_type: u32,
            location: u32,
            is_cur_predef: u32,
            is_predef_valid: u32,
            predef_raw: [u8; 4100],
            cur_raw: [u8; 4100],
        }
        let mk = |id: u32, val: u32| -> Box<NvDrsSetting> {
            let mut s = Box::new(NvDrsSetting {
                version: (std::mem::size_of::<NvDrsSetting>() as u32) | (1u32 << 16),
                name: [0u16; 2048],
                setting_id: id,
                setting_type: 0,
                location: 0,
                is_cur_predef: 0,
                is_predef_valid: 0,
                predef_raw: [0u8; 4100],
                cur_raw: [0u8; 4100],
            });
            s.cur_raw[0..4].copy_from_slice(&val.to_le_bytes());
            s
        };
        let to_w2048 = |s: &str| -> Vec<u16> {
            let mut b = vec![0u16; 2048];
            for (i, u) in s.encode_utf16().take(2047).enumerate() {
                b[i] = u;
            }
            b
        };

        if !NV_INIT_OK.load(Ordering::Acquire) {
            if f_init() != 0 {
                return "NV_DRS_ERR|init_failed".to_string();
            }
            NV_INIT_OK.store(true, Ordering::Release);
        }
        let mut sess: *mut c_void = null_mut();
        if f_cs(&mut sess) != 0 || sess.is_null() {
            return "NV_DRS_ERR|session_failed".to_string();
        }
        let msg = if f_ld(sess) == 0 {
            let mut prof: *mut c_void = null_mut();
            let mut matched = "";
            for cand in ["ARK: Survival Ascended", "Ark: Survival Ascended"] {
                let pn = to_w2048(cand);
                if f_fp(sess, pn.as_ptr(), &mut prof) == 0 && !prof.is_null() {
                    matched = cand;
                    break;
                }
            }
            if prof.is_null() {
                let mut app_cands: Vec<String> = Vec::new();
                if let Some(exe) = &audit.game_exe {
                    app_cands.push(crate::wukong_boost_hw::wb_normalize_win32_path(exe));
                }
                app_cands.push("ArkAscended.exe".to_string());
                for cand in app_cands {
                    let exe_w = to_w2048(&cand);
                    let mut app = Box::new(NvDrsApplication {
                        version: (std::mem::size_of::<NvDrsApplication>() as u32) | (4u32 << 16),
                        is_predefined: 0,
                        app_name: [0u16; 2048],
                        friendly_name: [0u16; 2048],
                        launcher: [0u16; 2048],
                        file_in_folder: [0u16; 2048],
                        flags: 0,
                        command_line: [0u16; 2048],
                    });
                    if f_fa(sess, exe_w.as_ptr(), &mut prof, app.as_mut()) == 0 && !prof.is_null() {
                        matched = "ArkAscended.exe";
                        break;
                    }
                }
            }
            if !prof.is_null() {
                let pairs: Vec<(u32, u32)> = vec![
                    (0x0019_BB68u32, 0u32), // Negative LOD Bias = Allow (preserves TSR/DLSS sharpness)
                    (0x10D2_BB16u32, 1u32), // Aniso Selector = User
                    (0x101E_61A9u32, plan.max_anisotropy),
                    (0x1057_EB71u32, if probe_live_battery_state().0 { 0u32 } else { 1u32 }), // Adaptive on live battery / Max Perf on AC
                    (0x007B_A09Eu32, if plan.use_reflex { 0u32 } else { 1u32 }), // PRERENDERLIMIT_ID: 0=App/Reflex, 1=Low Latency On
                ];
                let total = pairs.len();
                let mut ok_n = 0u32;
                for (sid, val) in pairs {
                    let mut st = mk(sid, val);
                    if f_ss(sess, prof, st.as_mut()) == 0 {
                        ok_n += 1;
                    }
                }
                let mut sc_st = mk(0x0019_8FFF, 1); // PS_SHADERDISKCACHE = 1 (On)
                let sc_tag = if f_ss(sess, prof, sc_st.as_mut()) == 0 {
                    "ok"
                } else {
                    "global"
                };
                let mut csz_st = mk(0x00AC_8497, 16_384); // PS_SHADERDISKCACHE_MAX_SIZE_ID = 16 GB
                let cache_sz_tag = if f_ss(sess, prof, csz_st.as_mut()) == 0 {
                    "16GB"
                } else {
                    "global"
                };
                let sv = if ok_n == 0 { -1 } else { f_sv(sess) };
                if ok_n == 0 {
                    format!("NV_DRS_WARN|profile={matched}|applied=0/{total}|saved=false|shader_cache={sc_tag}|cache_sz={cache_sz_tag}")
                } else if sv == 0 {
                    format!("NV_DRS_OK|profile={matched}|applied={ok_n}/{total}|saved=true|rc=0|shader_cache={sc_tag}|cache_sz={cache_sz_tag}")
                } else {
                    format!("NV_DRS_WARN|profile={matched}|applied={ok_n}/{total}|saved=false|rc={sv}|shader_cache={sc_tag}|cache_sz={cache_sz_tag}")
                }
            } else {
                "NV_DRS_SKIPPED|ark_profile_not_found".to_string()
            }
        } else {
            "NV_DRS_ERR|load_failed".to_string()
        };
        let _ = f_ds(sess);
        msg
    }
}

#[cfg(not(windows))]
pub fn apply_ark_nvapi_drs_isolated(_audit: &ArkHostAudit, _plan: &ArkBoostPlan) -> String {
    "NV_DRS_SKIPPED|non_windows".to_string()
}

/// Selects preferred Win10+ CPU Set IDs for soft `SetProcessDefaultCpuSets` biasing.
/// Tuple layout: `(cpu_set_id, group, logical_processor_idx, efficiency_class, llc_idx)`.
/// Works across 4–6 P-core hybrid laptops AND multi-group (`>64`-thread) X3D/workstation CPUs.
pub fn select_ark_gameplay_affinity(
    is_hybrid: bool,
    p_core_mask: u64,
    has_asym_l3: bool,
    vcache_mask: u64,
    processor_groups: u16,
    logical_cpus: usize,
) -> Option<usize> {
    if processor_groups > 1 || logical_cpus == 0 {
        return None;
    }
    if has_asym_l3 && vcache_mask.count_ones() >= 6 {
        return Some(vcache_mask as usize);
    }
    if is_hybrid && p_core_mask.count_ones() >= 8 {
        return Some(p_core_mask as usize);
    }
    None
}

fn collect_cache_files(dir: &Path, out: &mut Vec<(PathBuf, u64)>, depth: usize) {
    if depth > 2 || out.len() >= 256 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            collect_cache_files(&p, out, depth + 1);
        } else if ft.is_file() {
            if let Ok(meta) = entry.metadata() {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(ext.as_str(), "upipelinecache" | "ushaderbytecode" | "bin" | "toc" | "nvph" | "nv_cache" | "dx12" | "cache")
                    || meta.len() >= 1_048_576
                {
                    out.push((p, meta.len()));
                }
            }
        }
    }
}

/// Storage-QD-aware priority-tiered Win32 `PrefetchVirtualMemory` pre-warmer:
/// Tier 0a warms `ArkAscended.exe`, Tier 0b warms `.utoc`/`.pak` headers (incl. Mods/),
/// Tier 0c warms the active `.ark` map save + matching `.ucas` lead blocks,
/// Tier 0d warms UE PSO caches, and Tier 1 warms driver shader caches up to the live RAM-safe budget.
pub fn prewarm_ark_caches_for_map(
    audit: &ArkHostAudit,
    budget_mb_opt: Option<u64>,
    map_hint_opt: Option<&str>,
) -> ArkPrewarmReport {
    let t0 = Instant::now();
    let (_, avail_ram_mb, _) = sample_memory_stats();
    let budget_mb = recommended_ark_prewarm_budget_mb_live(audit.ram_mb, avail_ram_mb, budget_mb_opt);
    let budget_bytes = budget_mb * 1024 * 1024;
    let qd = audit.storage_qd.clamp(1, 12);
    let saved_opt = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref());
    let active_map = map_hint_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.strip_suffix("_WP").unwrap_or(s).to_string())
        .or_else(|| saved_opt.as_deref().and_then(discover_ark_active_map_hint))
        .unwrap_or_default();
    let map_needle = active_map.to_ascii_lowercase();

    let mut queued: Vec<(PathBuf, u64)> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut planned = 0u64;
    let mut files_found = 0usize;
    let mut push_file = |p: PathBuf, sz: u64, cap: u64| {
        if planned >= budget_bytes {
            return;
        }
        let key = p.to_string_lossy().to_ascii_lowercase();
        if !seen_paths.insert(key) {
            return;
        }
        let take = sz.min(cap).min(budget_bytes - planned);
        if take > 0 {
            queued.push((p, take));
            planned += take;
        }
    };

    // Tier 0a: ArkAscended.exe header/code pages
    if let Some(exe) = &audit.game_exe {
        if let Ok(m) = exe.metadata() {
            files_found += 1;
            push_file(exe.clone(), m.len(), 48 * 1024 * 1024);
        }
    }
    // Tier 0b: .utoc / .pak IoStore index headers (incl. Paks/Mods and ShooterGame/Mods)
    let mut pak_dirs: Vec<PathBuf> = Vec::new();
    if let Some(paks) = &audit.paks_dir {
        pak_dirs.push(paks.clone());
        let p_mods = paks.join("Mods");
        if p_mods.is_dir() {
            pak_dirs.push(p_mods);
        }
        if let Some(sg) = paks.parent().and_then(|c| c.parent()) {
            let sg_mods = sg.join("Mods");
            if sg_mods.is_dir() {
                pak_dirs.push(sg_mods);
            }
        }
    }
    let mut idx_files: Vec<(PathBuf, u64)> = Vec::new();
    let mut ucas_files: Vec<(PathBuf, u64, u32)> = Vec::new();
    let mut mod_ucas_files: Vec<(PathBuf, u64)> = Vec::new();
    for dir in &pak_dirs {
        let Ok(rd) = fs::read_dir(dir) else { continue };
        for ent in rd.flatten().take(512) {
            let p = ent.path();
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "utoc" || ext == "pak" {
                if let Ok(m) = ent.metadata() {
                    if m.is_file() {
                        idx_files.push((p, m.len()));
                    }
                }
            } else if ext == "ucas" {
                if let Ok(m) = ent.metadata() {
                    if m.is_file() {
                        let entries = inspect_ue5_utoc_file(&p.with_extension("utoc"))
                            .map(|h| h.entry_count)
                            .unwrap_or(0);
                        ucas_files.push((p, m.len(), entries));
                    }
                }
            }
        }
    }
    // CurseForge ASA Mods/83374 (active library.json IDs prioritized first)
    if let Some(gr) = &audit.game_root {
        let (cf_dirs, _, _) = discover_ark_curseforge_mod_dirs(gr);
        fn walk_mod_iocontainer(
            dir: &Path,
            depth: usize,
            utocs: &mut Vec<(PathBuf, u64)>,
            ucas: &mut Vec<(PathBuf, u64)>,
        ) {
            if depth > 2 || (utocs.len() >= 128 && ucas.len() >= 64) {
                return;
            }
            let Ok(rd) = fs::read_dir(dir) else { return };
            for ent in rd.flatten().take(256) {
                let Ok(ft) = ent.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                let p = ent.path();
                if ft.is_dir() {
                    walk_mod_iocontainer(&p, depth + 1, utocs, ucas);
                } else if ft.is_file() {
                    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                    if ext == "utoc" && utocs.len() < 128 {
                        if let Ok(m) = ent.metadata() {
                            utocs.push((p, m.len()));
                        }
                    } else if ext == "ucas" && ucas.len() < 64 {
                        if let Ok(m) = ent.metadata() {
                            ucas.push((p, m.len()));
                        }
                    }
                }
            }
        }
        let mut cf_utocs: Vec<(PathBuf, u64)> = Vec::new();
        for md in cf_dirs.into_iter().take(64) {
            walk_mod_iocontainer(&md, 0, &mut cf_utocs, &mut mod_ucas_files);
        }
        idx_files.extend(cf_utocs.into_iter().take(64));
    }
    idx_files.sort_by_key(|(p, sz)| {
        let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_global = name_lo == "global.utoc";
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        (!is_global, ext != "utoc", std::cmp::Reverse(*sz), p.clone())
    });
    for (p, sz) in idx_files.into_iter().take(96) {
        files_found += 1;
        push_file(p, sz, 8 * 1024 * 1024);
    }
    // Tier 0c: active .ark save + global.ucas + up to 8 matching .ucas lead blocks (128 MiB each) + 16 active mod .ucas (32 MiB)
    if let Some(saved) = &saved_opt {
        for sub in ["SavedArksLocal", "SavedArks"] {
            let d = saved.join(sub);
            let Ok(rd) = fs::read_dir(&d) else { continue };
            for ent in rd.flatten().take(128) {
                let Ok(ft) = ent.file_type() else { continue };
                if ft.is_symlink() { continue; }
                let p = ent.path();
                if ft.is_dir() {
                    let Ok(sub_rd) = fs::read_dir(&p) else { continue };
                    for sub_ent in sub_rd.flatten().take(64) {
                        let Ok(sft) = sub_ent.file_type() else { continue };
                        if sft.is_symlink() || !sft.is_file() { continue; }
                        let sp = sub_ent.path();
                        if sp.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) == Some(true) {
                            let name_lo = sp.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                            if map_needle.is_empty() || name_lo.contains(&map_needle) {
                                if let Ok(m) = sub_ent.metadata() {
                                    files_found += 1;
                                    push_file(sp, m.len(), 128 * 1024 * 1024);
                                }
                            }
                        }
                    }
                    continue;
                }
                if ft.is_file() && p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) == Some(true) {
                    let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                    if map_needle.is_empty() || name_lo.contains(&map_needle) {
                        if let Ok(m) = ent.metadata() {
                            files_found += 1;
                            push_file(p, m.len(), 128 * 1024 * 1024);
                        }
                    }
                }
            }
        }
    }
    ucas_files.sort_by_key(|(p, sz, entries)| {
        let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_global = name_lo == "global.ucas";
        let is_match = !map_needle.is_empty() && name_lo.contains(&map_needle);
        (!is_global, !is_match, std::cmp::Reverse(*entries), std::cmp::Reverse(*sz), p.clone())
    });
    let ucas_take: Vec<(PathBuf, u64)> = ucas_files
        .into_iter()
        .filter(|(p, _, _)| {
            let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
            name_lo == "global.ucas" || map_needle.is_empty() || name_lo.contains(&map_needle)
        })
        .take(8)
        .map(|(p, sz, _)| (p, sz))
        .collect();
    for (p, sz) in ucas_take {
        files_found += 1;
        push_file(p, sz, 128 * 1024 * 1024);
    }
    for (p, sz) in mod_ucas_files.into_iter().take(16) {
        files_found += 1;
        push_file(p, sz, 32 * 1024 * 1024);
    }
    // Tier 0d: UE PSO caches in Saved/
    if let Some(saved) = &saved_opt {
        if let Ok(rd) = fs::read_dir(saved) {
            for ent in rd.flatten() {
                let p = ent.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if ext == "upipelinecache" || ext == "ushaderprecache" {
                    if let Ok(m) = ent.metadata() {
                        if m.is_file() {
                            files_found += 1;
                            push_file(p, m.len(), 128 * 1024 * 1024);
                        }
                    }
                }
            }
        }
    }
    // Tier 1: GPU driver shader caches largest-first
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    for dir in &audit.shader_cache_dirs {
        collect_cache_files(dir, &mut files, 0);
    }
    files.sort_by_key(|f| std::cmp::Reverse(f.1));
    if files.len() > 2 {
        let mut pw_rng = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_prewarm_ares");
        // Keep the largest top shader caches strictly first; A-Res diversify only the tail.
        let keep_head = 2usize;
        crate::ue5_boost_stoch::PrewarmPriorityBandit::boost_same_tier_order(
            &mut files[keep_head..],
            |(_, sz)| ((*sz as f64) / (1024.0 * 1024.0)).clamp(0.1, 32.0),
            &mut pw_rng,
        );
    }
    files_found += files.len();
    for (p, sz) in files {
        push_file(p, sz, 64 * 1024 * 1024);
    }

    if audit.storage_kind == ArkStorageKind::Hdd && queued.len() > 1 {
        let mut keyed: Vec<(u8, u64, PathBuf, u64)> = queued
            .into_iter()
            .map(|(p, cap)| {
                let ps = p.to_string_lossy();
                let s = ps.strip_prefix("\\\\?\\").unwrap_or(ps.as_ref());
                let sb = s.as_bytes();
                let drv = if sb.len() >= 2 && sb[1] == b':' && sb[0].is_ascii_alphabetic() {
                    sb[0].to_ascii_uppercase()
                } else {
                    0u8
                };
                (drv, query_file_first_lcn_win32(&p).unwrap_or(u64::MAX), p, cap)
            })
            .collect();
        keyed.sort_by_key(|(drv, lcn, p, _)| (*drv, *lcn, p.clone()));
        queued = keyed.into_iter().map(|(_, _, p, cap)| (p, cap)).collect();
    }

    let warmed_bytes = AtomicU64::new(0);
    let api_hits = AtomicUsize::new(0);
    let files_warmed = AtomicUsize::new(0);
    let run_slice = |slice: &[(PathBuf, u64)]| {
        if slice.is_empty() {
            return;
        }
        let (wb, fw, ah) = prefetch_files_standby_batched_win32(slice);
        if fw > 0 || wb > 0 {
            warmed_bytes.fetch_add(wb, Ordering::Relaxed);
            files_warmed.fetch_add(fw, Ordering::Relaxed);
            api_hits.fetch_add(ah, Ordering::Relaxed);
            return;
        }
        let mut buf = vec![0u8; 256 * 1024];
        for (path, cap) in slice {
            if let Ok(mut f) = fs::File::open(path) {
                let mut left = *cap;
                let mut total = 0u64;
                while left > 0 {
                    let want = (buf.len() as u64).min(left) as usize;
                    match f.read(&mut buf[..want]) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            total += n as u64;
                            left -= n as u64;
                        }
                    }
                }
                warmed_bytes.fetch_add(total, Ordering::Relaxed);
                files_warmed.fetch_add(1, Ordering::Relaxed);
            }
        }
    };

    if qd <= 1 || queued.len() <= 2 {
        run_slice(&queued);
    } else {
        let workers = qd.clamp(2, 8).min(queued.len());
        let mut buckets: Vec<Vec<(PathBuf, u64)>> = vec![Vec::new(); workers];
        let mut loads = vec![0u64; workers];
        for item in queued {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|(_, &l)| l)
                .map(|(i, _)| i)
                .unwrap_or(0);
            loads[best] = loads[best].saturating_add(item.1);
            buckets[best].push(item);
        }
        std::thread::scope(|sc| {
            for bucket in &buckets {
                if !bucket.is_empty() {
                    sc.spawn(move || run_slice(bucket));
                }
            }
        });
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mb = warmed_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    let tp = if elapsed_ms > 0.1 { mb / (elapsed_ms / 1000.0) } else { 0.0 };
    ArkPrewarmReport {
        files_found,
        files_warmed: files_warmed.load(Ordering::Relaxed),
        budget_mb,
        storage_qd: qd,
        warmed_mb: mb,
        prefetch_api_hits: api_hits.load(Ordering::Relaxed),
        elapsed_ms,
        throughput_mb_s: tp,
        active_map,
    }
}

/// Fast Stage-1 blocking critical-path pre-warm (`<= 128 MiB`: `ArkAscended.exe`, `global.utoc`,
/// top 16 `.utoc` headers, UE `.upipelinecache`) completed before spawning the game.
pub fn prewarm_ark_stage1_critical(audit: &ArkHostAudit) -> ArkPrewarmReport {
    let t0 = Instant::now();
    const STAGE1_CAP: u64 = 128 * 1024 * 1024;
    let mut queued: Vec<(PathBuf, u64)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut planned = 0u64;
    let mut push = |p: PathBuf, sz: u64, cap: u64| {
        if planned >= STAGE1_CAP {
            return;
        }
        let k = p.to_string_lossy().to_ascii_lowercase();
        if !seen.insert(k) {
            return;
        }
        let take = sz.min(cap).min(STAGE1_CAP - planned);
        if take > 0 {
            queued.push((p, take));
            planned += take;
        }
    };
    if let Some(exe) = &audit.game_exe {
        if let Ok(m) = exe.metadata() {
            push(exe.clone(), m.len(), 48 * 1024 * 1024);
        }
    }
    if let Some(paks) = &audit.paks_dir {
        let mut utocs: Vec<(PathBuf, u64)> = Vec::new();
        if let Ok(rd) = fs::read_dir(paks) {
            for ent in rd.flatten().take(256) {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("utoc")) == Some(true) {
                    if let Ok(m) = ent.metadata() {
                        if m.is_file() {
                            utocs.push((p, m.len()));
                        }
                    }
                }
            }
        }
        utocs.sort_by_key(|(p, sz)| {
            let is_g = p.file_name().and_then(|n| n.to_str()).map(|n| n.eq_ignore_ascii_case("global.utoc")).unwrap_or(false);
            (!is_g, std::cmp::Reverse(*sz), p.clone())
        });
        for (p, sz) in utocs.into_iter().take(16) {
            push(p, sz, 4 * 1024 * 1024);
        }
    }
    if let Some(saved) = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref()) {
        if let Ok(rd) = fs::read_dir(saved) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("upipelinecache")) == Some(true) {
                    if let Ok(m) = ent.metadata() {
                        if m.is_file() {
                            push(p, m.len(), 32 * 1024 * 1024);
                        }
                    }
                }
            }
        }
    }
    let files_found = queued.len();
    let (wb, fw, ah) = prefetch_files_standby_batched_win32(&queued);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mb = wb as f64 / (1024.0 * 1024.0);
    ArkPrewarmReport {
        files_found,
        files_warmed: fw,
        budget_mb: 128,
        storage_qd: audit.storage_qd.clamp(1, 12),
        warmed_mb: mb,
        prefetch_api_hits: ah,
        elapsed_ms,
        throughput_mb_s: if elapsed_ms > 0.1 { mb / (elapsed_ms / 1000.0) } else { 0.0 },
        active_map: String::new(),
    }
}

fn is_ark_io_bursting() -> bool {
    crate::ark_boost_winrt::find_ark_pids()
        .into_iter()
        .any(|pid| crate::ark_boost_winrt::sample_ark_io_mb_s(pid) >= 20.0)
}

pub fn prewarm_ark_caches(audit: &ArkHostAudit, budget_mb_opt: Option<u64>) -> ArkPrewarmReport {
    prewarm_ark_caches_for_map(audit, budget_mb_opt, None)
}

/// Measures prefetch, sequential 256 KiB, and random 256 KiB read bandwidth on a 16 MiB temp fixture.
pub fn run_ark_load_bench(audit: &ArkHostAudit) -> ArkLoadBenchReport {
    use std::io::{Seek as _, SeekFrom, Write as _};

    const FIXTURE_BYTES: usize = 16 * 1024 * 1024;
    const CHUNK: usize = 256 * 1024;
    const CHUNKS: usize = FIXTURE_BYTES / CHUNK;

    let t_all = Instant::now();
    let mut row = vec![0u8; CHUNK];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in row.as_chunks_mut::<8>().0 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        chunk.copy_from_slice(&rng.to_le_bytes());
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(pk) = &audit.paks_dir {
        if pk.is_dir() {
            candidates.push(pk.clone());
        }
    }
    if let Some(gr) = &audit.game_root {
        if gr.is_dir() {
            candidates.push(gr.clone());
        }
    }
    if audit.config_dir_exists && audit.config_dir.is_dir() {
        candidates.push(audit.config_dir.clone());
    }
    candidates.push(std::env::temp_dir());

    static BENCH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut chosen_path: Option<PathBuf> = None;
    let mut last_err = String::new();
    for dir in candidates {
        let seq = BENCH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cand = dir.join(format!("ark_load_bench_{}_{seq}.bin", std::process::id()));
        let wres = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
            .and_then(|mut f| {
                for i in 0..CHUNKS {
                    row[0] = i as u8;
                    f.write_all(&row)?;
                }
                f.flush()?;
                f.sync_all()
            });
        match wres {
            Ok(()) => {
                chosen_path = Some(cand);
                break;
            }
            Err(e) => {
                let _ = fs::remove_file(&cand);
                last_err = format!("{e}");
            }
        }
    }
    let Some(fixture_path) = chosen_path else {
        return ArkLoadBenchReport {
            fixture_mb: (FIXTURE_BYTES / (1024 * 1024)) as u64,
            storage_kind: audit.storage_kind.label().to_string(),
            storage_qd: audit.storage_qd.clamp(1, 12),
            note: format!("fixture write failed: {last_err}"),
            ..ArkLoadBenchReport::default()
        };
    };
    struct RemoveOnDrop(PathBuf);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _cleanup = RemoveOnDrop(fixture_path.clone());
    let bench_loc = crate::ark_boost_core::ark_drive_key(&fixture_path);

    let (phys_unbuffered_ok, phys_seq_mb_s, phys_seq_us_per_chunk, phys_rand_mb_s, phys_rand_us_per_chunk) =
        match bench_unbuffered_file_win32(&fixture_path, CHUNK) {
            Some((ps, psu, pr, pru)) => (true, ps, psu, pr, pru),
            None => (false, 0.0, 0.0, 0.0, 0.0),
        };
    let (recommended_qd, recommended_io_buf_kb) = if phys_unbuffered_ok {
        let (rq, rb) = if phys_seq_mb_s >= 750.0 || phys_rand_mb_s >= 180.0 {
            (12usize, 512u32)
        } else if phys_seq_mb_s >= 300.0 {
            (4usize, 256u32)
        } else {
            (1usize, 128u32)
        };
        let _ = save_ark_storage_bench_cache(&bench_loc, phys_seq_mb_s, phys_rand_mb_s, rq, rb);
        (rq, rb)
    } else {
        (audit.storage_kind.recommended_qd(), match audit.storage_kind {
            ArkStorageKind::NvmeSsd => 512,
            ArkStorageKind::SataSsd | ArkStorageKind::Unknown => 256,
            ArkStorageKind::Hdd => 128,
        })
    };

    let t_pf = Instant::now();
    let (pf_bytes, pf_hit) = prefetch_file_standby_win32(&fixture_path, FIXTURE_BYTES as u64)
        .unwrap_or((0, false));
    let pf_s = t_pf.elapsed().as_secs_f64().max(1e-6);
    let prefetch_mb_s = (pf_bytes as f64 / (1024.0 * 1024.0)) / pf_s;

    let mut buf = vec![0u8; CHUNK];
    let t_seq = Instant::now();
    let mut seq_bytes = 0u64;
    let mut seq_ops = 0usize;
    if let Ok(mut f) = fs::File::open(&fixture_path) {
        while let Ok(n) = f.read(&mut buf) {
            if n == 0 {
                break;
            }
            seq_bytes += n as u64;
            seq_ops += 1;
        }
    }
    let seq_s = t_seq.elapsed().as_secs_f64().max(1e-6);
    let seq_read_mb_s = (seq_bytes as f64 / (1024.0 * 1024.0)) / seq_s;
    let seq_us_per_chunk = if seq_ops > 0 { (seq_s * 1_000_000.0) / seq_ops as f64 } else { 0.0 };

    let t_rnd = Instant::now();
    let mut rnd_bytes = 0u64;
    let mut rnd_ops = 0usize;
    if let Ok(mut f) = fs::File::open(&fixture_path) {
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        for _ in 0..CHUNKS {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let idx = (s as usize) % CHUNKS;
            if f.seek(SeekFrom::Start((idx * CHUNK) as u64)).is_ok() {
                if let Ok(n) = f.read(&mut buf) {
                    rnd_bytes += n as u64;
                    rnd_ops += 1;
                }
            }
        }
    }
    let rnd_s = t_rnd.elapsed().as_secs_f64().max(1e-6);
    let rand_read_mb_s = (rnd_bytes as f64 / (1024.0 * 1024.0)) / rnd_s;
    let rand_us_per_chunk = if rnd_ops > 0 { (rnd_s * 1_000_000.0) / rnd_ops as f64 } else { 0.0 };

    ArkLoadBenchReport {
        fixture_mb: (FIXTURE_BYTES / (1024 * 1024)) as u64,
        storage_kind: audit.storage_kind.label().to_string(),
        storage_qd: audit.storage_qd.clamp(1, 12),
        phys_unbuffered_ok,
        phys_seq_mb_s,
        phys_seq_us_per_chunk,
        phys_rand_mb_s,
        phys_rand_us_per_chunk,
        recommended_qd,
        recommended_io_buf_kb,
        prefetch_mb_s,
        prefetch_api_hit: pf_hit,
        seq_read_mb_s,
        seq_us_per_chunk,
        rand_read_mb_s,
        rand_us_per_chunk,
        elapsed_ms: t_all.elapsed().as_secs_f64() * 1000.0,
        note: format!("16 MiB fixture on {bench_loc} (unbuffered FILE_FLAG_NO_BUFFERING physical pass + standby API + warm cache)"),
    }
}

pub(crate) fn classify_govern_phase(applied: usize, denied: usize, any_burst: bool) -> &'static str {
    if applied == 0 && denied > 0 {
        if any_burst {
            "battleye_loading_burst"
        } else {
            "battleye_protected"
        }
    } else if any_burst {
        "loading_burst"
    } else {
        "gameplay"
    }
}

pub(crate) fn estimate_ark_live_vram(
    audit: &ArkHostAudit,
    budget_mb: u64,
    raw_usage_mb: u64,
    avail_ram_mb: u64,
) -> (u64, u64, f64) {
    if !audit.is_integrated && audit.vram_mb > 0 && budget_mb > 0 {
        let used = audit.vram_mb.saturating_sub(budget_mb).max(raw_usage_mb).min(audit.vram_mb);
        let pct = ((used as f64 * 100.0) / audit.vram_mb as f64).clamp(0.0, 100.0);
        (used, audit.vram_mb, pct)
    } else if audit.is_integrated && raw_usage_mb == 0 && audit.ram_mb > 0 && avail_ram_mb > 0 {
        let used = audit.ram_mb.saturating_sub(avail_ram_mb);
        let pct = ((used as f64 * 100.0) / audit.ram_mb as f64).clamp(0.0, 100.0);
        (used, audit.ram_mb, pct)
    } else {
        let pct = if budget_mb > 0 {
            ((raw_usage_mb as f64 * 100.0) / budget_mb as f64).clamp(0.0, 100.0)
        } else {
            0.0
        };
        (raw_usage_mb, budget_mb, pct)
    }
}

pub fn govern_ark_once(audit: &ArkHostAudit) -> String {
    govern_ark_once_inner(audit, true)
}

fn govern_ark_once_inner(audit: &ArkHostAudit, credit_bandit: bool) -> String {
    let pids = crate::ark_boost_winrt::find_ark_pids();
    if pids.is_empty() {
        return "GOVERN|state=not_running|pids=0".into();
    }
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let aff = select_ark_gameplay_affinity(
        audit.topology.is_hybrid,
        audit.topology.p_core_mask,
        audit.sys_env.has_asymmetric_l3,
        audit.sys_env.vcache_ccd_mask,
        audit.sys_env.processor_groups,
        logical,
    );
    let (_, avail_ram_mb, _) = sample_memory_stats();
    let (raw_budget_mb, raw_usage_mb) = query_live_vram_pressure(audit.selected_gpu_idx);
    let (usage_mb, budget_mb, vram_pct) = estimate_ark_live_vram(audit, raw_budget_mb, raw_usage_mb, avail_ram_mb);
    static PREV_VRAM_MB: AtomicU64 = AtomicU64::new(0);
    static PREV_VRAM_GPU: AtomicU64 = AtomicU64::new(u64::MAX);
    let prev_gpu = PREV_VRAM_GPU.swap(audit.selected_gpu_idx as u64, Ordering::Relaxed);
    let prev_mb = PREV_VRAM_MB.swap(usage_mb, Ordering::Relaxed);
    let gpu_changed = prev_gpu != audit.selected_gpu_idx as u64;
    let vram_delta_mb: i64 = if gpu_changed || prev_mb == 0 {
        0
    } else {
        usage_mb as i64 - prev_mb as i64
    };
    static ARK_VRAM_PF: Mutex<Option<crate::ue5_boost_stoch::Ue5ThermalVramParticleFilter>> = Mutex::new(None);
    let (vram_pred_p95, vram_spill_pred) = if budget_mb > 0 {
        let mut pf_rng = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_vram_pf");
        if let Ok(mut guard) = ARK_VRAM_PF.lock() {
            if gpu_changed {
                *guard = None;
            }
            let pf = guard.get_or_insert_with(|| crate::ue5_boost_stoch::Ue5ThermalVramParticleFilter::new(vram_pct));
            let (_, p95, sp) = pf.update(vram_pct, &mut pf_rng);
            (p95, sp)
        } else {
            (vram_pct, false)
        }
    } else {
        (0.0, false)
    };
    let vram_warn = budget_mb > 0 && vram_pct >= 90.0;
    let vram_spill_risk = budget_mb > 0 && (vram_pct >= 92.0 || (vram_pct >= 88.0 && vram_delta_mb > 64));
    let (live_on_batt, _live_batt_pct) = probe_live_battery_state();
    let power_state = if live_on_batt { "battery" } else { "ac" };
    let ram_warn = avail_ram_mb > 0 && avail_ram_mb < 2_048;
    let (fps_est, gpu3d_pct) = crate::ark_boost_winrt::sample_live_dwm_fps_and_gpu3d(&pids);
    let bottleneck = if fps_est >= 12.0 && gpu3d_pct > 1.0 && gpu3d_pct < 82.0 {
        "cpu"
    } else if gpu3d_pct >= 88.0 {
        "gpu"
    } else {
        "balanced"
    };

    let mut applied = 0usize;
    let mut denied = 0usize;
    let mut any_burst = false;
    let mut max_io_mb_s = 0.0f64;
    let mut sched_tag: &'static str = "os";
    let allow_affinity = audit.sys_env.processor_groups == 1
        && (if audit.logical_cores > 0 { audit.logical_cores } else { 8 }) <= 64;
    for pid in &pids {
        let (ok, is_burst, is_denied, io_mb_s, st) = crate::ark_boost_winrt::apply_ark_process_policy(
            *pid,
            1,
            aff,
            allow_affinity,
            audit.sys_env.has_asymmetric_l3,
            audit.sys_env.vcache_ccd_mask,
            audit.topology.is_hybrid,
        );
        if ok {
            applied += 1;
        }
        if is_denied {
            denied += 1;
        }
        if is_burst {
            any_burst = true;
        }
        if io_mb_s > max_io_mb_s {
            max_io_mb_s = io_mb_s;
        }
        if st != "os" {
            sched_tag = st;
        }
    }

    // Closed-loop calibration write v=2 (skips FPS calibration during loading bursts; throttled >=30s).
    static LAST_CAL_PEAK: AtomicU64 = AtomicU64::new(0);
    static LAST_CAL_SAVE_MS: AtomicU64 = AtomicU64::new(0);
    static CACHED_PRED_FPS_X10: AtomicU64 = AtomicU64::new(0);
    static CACHED_PRED_TS_MS: AtomicU64 = AtomicU64::new(0);
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let base_fps_cap = audit.display_hz.clamp(30.0, 360.0) as f32;
    let fps_calib_ok = fps_est >= 20.0
        && !any_burst
        && gpu3d_pct >= 85.0
        && (fps_est - base_fps_cap).abs() >= 1.5
        && fps_est < base_fps_cap * 0.95;
    if (budget_mb > 0 && vram_pct >= 10.0) || fps_calib_ok {
        let pct_i = (vram_pct * 10.0).round() as u64;
        let prev_peak = LAST_CAL_PEAK.load(Ordering::Relaxed);
        let last_save = LAST_CAL_SAVE_MS.load(Ordering::Relaxed);
        let time_due = now_ms.saturating_sub(last_save) >= 30_000;
        if vram_spill_risk || pct_i > prev_peak.saturating_add(50) || (fps_calib_ok && time_due) {
            if pct_i > prev_peak {
                LAST_CAL_PEAK.store(pct_i, Ordering::Relaxed);
            }
            let mut cal = load_ark_session_calib(&audit.gpu_name).unwrap_or_else(|| ArkSessionCalib {
                gpu_name: audit.gpu_name.clone(),
                ..ArkSessionCalib::default()
            });
            cal.peak_vram_pct = cal.peak_vram_pct.max(vram_pct as f32);
            if vram_spill_risk {
                cal.spill_events = cal.spill_events.saturating_add(1);
            }
            if avail_ram_mb > 0 && (cal.min_avail_ram_mb == 0 || avail_ram_mb < cal.min_avail_ram_mb) {
                cal.min_avail_ram_mb = avail_ram_mb;
            }
            let prev_factor = cal.fps_calib_factor;
            if fps_calib_ok {
                cal.avg_fps = if cal.avg_fps > 1.0 { cal.avg_fps * 0.8 + fps_est * 0.2 } else { fps_est };
                cal.p01_low_fps = if cal.p01_low_fps <= 1.0 {
                    fps_est
                } else if fps_est < cal.p01_low_fps {
                    cal.p01_low_fps * 0.75 + fps_est * 0.25
                } else {
                    cal.p01_low_fps * 0.98 + fps_est * 0.02
                };
                let pred_ts = CACHED_PRED_TS_MS.load(Ordering::Relaxed);
                let cached_pred = CACHED_PRED_FPS_X10.load(Ordering::Relaxed);
                let pred = if cached_pred >= 100 && now_ms.saturating_sub(pred_ts) < 60_000 {
                    cached_pred as f32 / 10.0
                } else {
                    let mut base_audit = audit.clone();
                    base_audit.session_calib = None;
                    let est_plan = solve_ark_boost_plan_for(&base_audit, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
                    let pf = est_plan.est_base_fps.max(10.0);
                    CACHED_PRED_FPS_X10.store((pf * 10.0).round() as u64, Ordering::Relaxed);
                    CACHED_PRED_TS_MS.store(now_ms, Ordering::Relaxed);
                    pf
                };
                let raw_ratio = (cal.avg_fps / pred).clamp(0.60, 1.35);
                cal.fps_calib_factor = (cal.fps_calib_factor * 0.75 + raw_ratio * 0.25).clamp(0.60, 1.35);
            }
            if gpu3d_pct > 0.0 {
                cal.gpu_util_pct = gpu3d_pct;
            }
            let factor_delta = (cal.fps_calib_factor - prev_factor).abs() >= 0.05;
            if vram_spill_risk || pct_i > prev_peak.saturating_add(50) || time_due || factor_delta {
                LAST_CAL_SAVE_MS.store(now_ms, Ordering::Relaxed);
                let _ = save_ark_session_calib(&cal);
                if credit_bandit && fps_calib_ok && time_due {
                    let feat8 = crate::ue5_boost_stoch::ue5_bandit_feat8(
                        vram_pct,
                        gpu3d_pct as f64,
                        cal.avg_fps as f64,
                        cal.p01_low_fps as f64,
                        base_fps_cap as f64,
                        cal.spill_events,
                        audit.is_integrated,
                        (audit.ram_mb as f64) / 1024.0,
                    );
                    let reward = 0.50 * (cal.p01_low_fps as f64 / base_fps_cap as f64).clamp(0.0, 1.0)
                        + 0.35 * (cal.avg_fps as f64 / base_fps_cap as f64).clamp(0.0, 1.0)
                        + 0.15 * if vram_spill_risk { 0.0 } else { 1.0 };
                    let rollback = vram_spill_risk || reward < 0.38;
                    crate::ue5_boost_stoch::record_ue5_session_bandit_active_arm("ark", &feat8, reward, rollback);
                }
            }
        }
    }
    let phase = classify_govern_phase(applied, denied, any_burst);
    format!(
        "GOVERN|state={phase}|pids={}|applied={applied}|access_denied={denied}|io_mb_s={max_io_mb_s:.1}|sched={sched_tag}|affinity={:?}|vram={usage_mb}/{budget_mb}MB|vram_pct={vram_pct:.1}%|vram_warn={vram_warn}|vram_p95={vram_pred_p95:.1}%|spill_pred={vram_spill_pred}|vram_delta={vram_delta_mb:+}MB|spill_risk={vram_spill_risk}|avail_ram_mb={avail_ram_mb}|ram_warn={ram_warn}|power={power_state}|fps_est={fps_est:.1}|gpu3d={gpu3d_pct:.0}%|bottleneck={bottleneck}",
        pids.len(),
        if phase.contains("loading_burst") || phase == "battleye_protected" { None } else { aff }
    )
}

pub fn watch_ark_session_with_etw(
    audit: &ArkHostAudit,
    ticks: usize,
    interval_ms: u64,
    use_etw: bool,
) -> String {
    WATCH_STOP.store(false, Ordering::Relaxed);
    #[cfg(windows)]
    struct ArkCtrlGuard;
    #[cfg(windows)]
    impl Drop for ArkCtrlGuard {
        fn drop(&mut self) {
            #[link(name = "kernel32")]
            extern "system" { fn SetConsoleCtrlHandler(cb: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32; }
            unsafe { let _ = SetConsoleCtrlHandler(Some(ark_ctrl_handler), 0); }
        }
    }
    #[cfg(windows)]
    let _ctrl_guard = {
        #[link(name = "kernel32")]
        extern "system" { fn SetConsoleCtrlHandler(cb: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32; }
        // SAFETY: installs process ctrl-c handler for clean watch loop shutdown; removed on Drop.
        unsafe { let _ = SetConsoleCtrlHandler(Some(ark_ctrl_handler), 1); }
        ArkCtrlGuard
    };
    let _pacer = crate::ue5_boost_stoch::RaiiPrecisionPacer::acquire();
    let etw_probe = crate::ue5_boost_stoch::EtwPresentProbe::start("ark", use_etw);
    let mut ft_pacer = crate::ue5_boost_stoch::Ue5FrametimePacer::new();
    let mut early_fps_sum = 0.0f64;
    let mut early_fps_n = 0u32;
    let mut late_fps_window: std::collections::VecDeque<f64> = std::collections::VecDeque::with_capacity(4);
    let mut gpu_sum = 0.0f64;
    let mut gpu_n = 0u64;
    let mut thermal_drift_warned = false;
    let watch_started = Instant::now();
    let max_ticks = ticks.max(1);
    let iv = Duration::from_millis(interval_ms.clamp(250, 10_000));
    let mut log = String::new();
    let mut in_burst = false;
    let mut burst_start: Option<Instant> = None;
    let mut peak_io = 0.0f64;
    let mut calm_ticks = 0usize;
    let mut any_spill = false;
    for t in 1..=max_ticks {
        if WATCH_STOP.load(Ordering::Relaxed) {
            let _ = writeln!(log, "WATCH_STOPPED|tick={t}/{max_ticks}");
            break;
        }
        let mut line = govern_ark_once_inner(audit, false);
        if line.contains("spill_risk=true") || line.contains("vram_warn=true") {
            any_spill = true;
        }
        let fps_val = line
            .split('|')
            .find_map(|tok| tok.strip_prefix("fps_est="))
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let gpu_val = line
            .split('|')
            .find_map(|tok| tok.strip_prefix("gpu3d="))
            .and_then(|s| s.trim_end_matches('%').parse::<f64>().ok())
            .unwrap_or(0.0);
        if gpu_val > 0.0 && !line.contains("loading_burst") {
            gpu_sum += gpu_val;
            gpu_n += 1;
        }
        if gpu_val >= 80.0 && fps_val >= 10.0 && !line.contains("loading_burst") {
            if early_fps_n < 3 {
                early_fps_sum += fps_val;
                early_fps_n += 1;
            } else {
                if late_fps_window.len() == 4 {
                    late_fps_window.pop_front();
                }
                late_fps_window.push_back(fps_val);
                let early_avg = early_fps_sum / early_fps_n as f64;
                if !thermal_drift_warned
                    && watch_started.elapsed() >= Duration::from_secs(45)
                    && late_fps_window.len() >= 4
                {
                    let late_avg = late_fps_window.iter().sum::<f64>() / late_fps_window.len() as f64;
                    if late_avg < early_avg * 0.90 {
                        thermal_drift_warned = true;
                        let _ = write!(line, "|THERMAL_DRIFT_WARN({early_avg:.1}->{late_avg:.1})");
                    }
                }
            }
        }
        let _ = write!(line, "|etw={}", etw_probe.status());
        let st = ft_pacer.stats();
        if st.samples >= 5 {
            let _ = write!(
                line,
                "|p01={:.1}|p001={:.1}|max_ms={:.1}|stutter={:.1}%|timer_us={}|mmcss={}",
                st.p01_low_fps, st.p001_low_fps, st.max_ms, st.stutter_pct,
                _pacer.resolution_us(), _pacer.mmcss_active()
            );
        } else {
            let _ = write!(line, "|timer_us={}|mmcss={}", _pacer.resolution_us(), _pacer.mmcss_active());
        }
        let _ = writeln!(log, "tick={t}/{max_ticks}|{line}");
        let io_val = line
            .split('|')
            .find_map(|tok| tok.strip_prefix("io_mb_s="))
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let is_burst = line.contains("loading_burst") || io_val >= 20.0;
        if is_burst {
            if !in_burst {
                in_burst = true;
                burst_start = Some(Instant::now());
                peak_io = io_val;
            } else if io_val > peak_io {
                peak_io = io_val;
            }
            calm_ticks = 0;
        } else if in_burst {
            if io_val < 5.0 {
                calm_ticks += 1;
                if calm_ticks >= 3 {
                    let secs = burst_start.map(|s| s.elapsed().as_secs_f64()).unwrap_or(0.0);
                    let _ = writeln!(log, "LOAD_PROFILE|burst_secs={secs:.1}|peak_io_mb_s={peak_io:.1}");
                    in_burst = false;
                    burst_start = None;
                    peak_io = 0.0;
                    calm_ticks = 0;
                }
            } else {
                calm_ticks = 0;
            }
        }
        if t < max_ticks {
            let pids = crate::ark_boost_winrt::find_ark_pids();
            let mut rem = iv;
            let step = Duration::from_millis(100);
            while !rem.is_zero() && !WATCH_STOP.load(Ordering::Relaxed) {
                let sl = rem.min(step);
                std::thread::sleep(sl);
                rem = rem.saturating_sub(sl);
                if !pids.is_empty() && !is_burst {
                    if let Some((df, dt)) = crate::ark_boost_winrt::sample_live_dwm_burst(&pids) {
                        ft_pacer.push_dwm_burst(df, dt);
                    }
                }
            }
        }
    }
    let final_st = ft_pacer.stats();
    let mean_gpu3d = if gpu_n > 0 { gpu_sum / gpu_n as f64 } else { 0.0 };
    let gpu_bound = mean_gpu3d >= 80.0;
    let hz_ref = audit.display_hz.clamp(30.0, 360.0);
    let dwm_bypass = final_st.avg_fps < 20.0 || (final_st.avg_fps - hz_ref as f32).abs() < 1.5;
    if final_st.samples >= 10 && gpu_bound && !dwm_bypass {
        let (_, avail_ram_mb, _) = sample_memory_stats();
        let (b_mb, u_mb) = query_live_vram_pressure(audit.selected_gpu_idx);
        let (_, _, v_pct) = estimate_ark_live_vram(audit, b_mb, u_mb, avail_ram_mb);
        let feat8 = crate::ue5_boost_stoch::ue5_bandit_feat8(
            v_pct, mean_gpu3d, final_st.avg_fps as f64, final_st.p01_low_fps as f64,
            hz_ref, u32::from(any_spill), audit.is_integrated, (audit.ram_mb as f64) / 1024.0,
        );
        let reward = final_st.smoothness_reward(hz_ref, any_spill);
        let rollback = any_spill || reward < 0.38;
        crate::ue5_boost_stoch::record_ue5_session_bandit_active_arm("ark", &feat8, reward, rollback);
    }
    drop(etw_probe);
    log
}

pub fn watch_ark_session(audit: &ArkHostAudit, ticks: usize, interval_ms: u64) -> String {
    watch_ark_session_with_etw(audit, ticks, interval_ms, false)
}

fn is_safe_steam_launch_uri(uri: &str) -> bool {
    let Some(id) = uri.strip_prefix("steam://rungameid/") else {
        return false;
    };
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit())
}

fn resolve_ark_launch_exe_and_cwd(audit: &ArkHostAudit) -> Option<(PathBuf, PathBuf)> {
    let exe = audit.game_exe.as_ref()?;
    let is_wingdk = audit.storefront.to_ascii_lowercase().contains("wingdk")
        || audit.storefront.to_ascii_lowercase().contains("xbox")
        || exe.to_string_lossy().to_ascii_lowercase().contains("\\wingdk\\");
    if is_wingdk {
        if let Some(gr) = &audit.game_root {
            let helper = gr.join("gamelaunchhelper.exe");
            if helper.is_file() {
                return Some((helper, gr.clone()));
            }
        }
    }
    let cwd = exe
        .parent()
        .map(Path::to_path_buf)
        .or_else(|| audit.game_root.clone())
        .unwrap_or_else(|| PathBuf::from("."));
    Some((exe.clone(), cwd))
}

/// Two-stage overlapped "Warm-While-Booting" launcher:
/// Stage 1 blocks briefly (`<= 128 MiB`) to warm critical boot files; Stage 2 streams
/// remaining caches in small waves while ASA boots, pausing if ASA crosses `20 MB/s` read I/O.
pub fn launch_ark_boosted_parallel(
    audit: &ArkHostAudit,
    plan: &ArkBoostPlan,
    no_splash: bool,
    map_hint: Option<&str>,
    wait_stage2: bool,
) -> Result<String, String> {
    if is_ark_running() {
        return Err("ArkAscended.exe is already running.".into());
    }
    let s1 = prewarm_ark_stage1_critical(audit);
    let mut launch_msg = if !audit.launch_uri.is_empty() {
        if !is_safe_steam_launch_uri(&audit.launch_uri) {
            return Err(format!("Refusing unsafe launch URI: {}", audit.launch_uri));
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", &audit.launch_uri])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn()
                .map_err(|e| format!("launch {}: {e}", audit.launch_uri))?;
            format!(
                "LAUNCH_OK|uri={}|mode={}|no_splash=false|steam_tip=-NoSplash|stage1={:.1}MB/{:.0}ms",
                audit.launch_uri, plan.mode.slug(), s1.warmed_mb, s1.elapsed_ms
            )
        }
        #[cfg(not(windows))]
        {
            return Err("URI launch is only supported on Windows".to_string());
        }
    } else if let Some((exe, cwd)) = resolve_ark_launch_exe_and_cwd(audit) {
        let mut cmd = std::process::Command::new(&exe);
        cmd.current_dir(&cwd);
        if no_splash {
            cmd.arg("-NoSplash");
        }
        cmd.spawn()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
        format!(
            "LAUNCH_OK|exe={}|mode={}|no_splash={no_splash}|stage1={:.1}MB/{:.0}ms",
            exe.display(), plan.mode.slug(), s1.warmed_mb, s1.elapsed_ms
        )
    } else {
        return Err("ARK: Survival Ascended install not found — pass --game-dir=<path>.".into());
    };

    let a_bg = audit.clone();
    let map_owned = map_hint.map(str::to_string);
    let jh = std::thread::spawn(move || {
        let t_s2 = Instant::now();
        let (_, avail_ram_mb, _) = sample_memory_stats();
        let s2_budget_bytes = recommended_ark_prewarm_budget_mb_live(a_bg.ram_mb, avail_ram_mb, None)
            .saturating_sub(128)
            .max(64)
            * 1024
            * 1024;
        let mut s2_planned = 0u64;
        let mut stage2_items: Vec<(PathBuf, u64)> = Vec::new();
        let mut seen_s2: HashSet<String> = HashSet::new();
        let mut add_s2 = |p: PathBuf, sz: u64, cap: u64| {
            if s2_planned >= s2_budget_bytes {
                return;
            }
            let k = p.to_string_lossy().to_ascii_lowercase();
            if seen_s2.insert(k) {
                let take = sz.min(cap).min(s2_budget_bytes - s2_planned);
                if take > 0 {
                    stage2_items.push((p, take));
                    s2_planned += take;
                }
            }
        };
        let saved_opt = resolve_ark_saved_dir(&a_bg.config_dir, a_bg.game_root.as_deref());
        let active_map = map_owned
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.strip_suffix("_WP").unwrap_or(s).to_string())
            .or_else(|| saved_opt.as_deref().and_then(discover_ark_active_map_hint))
            .unwrap_or_default();
        let map_needle = active_map.to_ascii_lowercase();
        if let Some(saved) = &saved_opt {
            for sub in ["SavedArksLocal", "SavedArks"] {
                if let Ok(rd) = fs::read_dir(saved.join(sub)) {
                    for ent in rd.flatten().take(64) {
                        let Ok(ft) = ent.file_type() else { continue };
                        if ft.is_symlink() { continue; }
                        let p = ent.path();
                        if ft.is_dir() {
                            if let Ok(sub_rd) = fs::read_dir(&p) {
                                for sub_ent in sub_rd.flatten().take(64) {
                                    let Ok(sft) = sub_ent.file_type() else { continue };
                                    if sft.is_symlink() || !sft.is_file() { continue; }
                                    let sp = sub_ent.path();
                                    if sp.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) == Some(true) {
                                        let name_lo = sp.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                                        if map_needle.is_empty() || name_lo.contains(&map_needle) {
                                            if let Ok(m) = sub_ent.metadata() {
                                                add_s2(sp, m.len(), 64 * 1024 * 1024);
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if ft.is_file() && p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) == Some(true) {
                            let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                            if map_needle.is_empty() || name_lo.contains(&map_needle) {
                                if let Ok(m) = ent.metadata() {
                                    add_s2(p, m.len(), 64 * 1024 * 1024);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(paks) = &a_bg.paks_dir {
            let mut ucas_cand: Vec<(PathBuf, u64)> = Vec::new();
            if let Ok(rd) = fs::read_dir(paks) {
                for ent in rd.flatten().take(256) {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ucas")) == Some(true) {
                        let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                        if name_lo == "global.ucas" || (!map_needle.is_empty() && name_lo.contains(&map_needle)) {
                            if let Ok(m) = ent.metadata() {
                                if m.is_file() {
                                    ucas_cand.push((p, m.len()));
                                }
                            }
                        }
                    }
                }
            }
            for (p, sz) in ucas_cand.into_iter().take(4) {
                add_s2(p, sz, 64 * 1024 * 1024);
            }
        }
        if let Some(gr) = &a_bg.game_root {
            let (cf_dirs, _, _) = discover_ark_curseforge_mod_dirs(gr);
            fn walk_s2_mod(dir: &Path, depth: usize, out: &mut Vec<(PathBuf, u64)>) {
                if depth > 2 || out.len() >= 32 {
                    return;
                }
                let Ok(rd) = fs::read_dir(dir) else { return };
                for ent in rd.flatten().take(64) {
                    let Ok(ft) = ent.file_type() else { continue };
                    if ft.is_symlink() {
                        continue;
                    }
                    let p = ent.path();
                    if ft.is_dir() {
                        walk_s2_mod(&p, depth + 1, out);
                    } else if ft.is_file() {
                        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                        if (ext == "utoc" || ext == "ucas") && out.len() < 32 {
                            if let Ok(m) = ent.metadata() {
                                out.push((p, m.len()));
                            }
                        }
                    }
                }
            }
            let mut cf_items: Vec<(PathBuf, u64)> = Vec::new();
            for md in cf_dirs.into_iter().take(16) {
                walk_s2_mod(&md, 0, &mut cf_items);
            }
            for (p, sz) in cf_items {
                add_s2(p, sz, 32 * 1024 * 1024);
            }
        }
        let mut drv_files: Vec<(PathBuf, u64)> = Vec::new();
        for dir in &a_bg.shader_cache_dirs {
            collect_cache_files(dir, &mut drv_files, 0);
        }
        drv_files.sort_by_key(|f| std::cmp::Reverse(f.1));
        for (p, sz) in drv_files.into_iter().take(32) {
            add_s2(p, sz, 32 * 1024 * 1024);
        }
        let mut total_bytes = 0u64;
        let mut paused = false;
        for wave in stage2_items.chunks(4) {
            if t_s2.elapsed() >= Duration::from_secs(15) || is_ark_io_bursting() {
                paused = true;
                break;
            }
            let (wb, _, _) = prefetch_files_standby_batched_win32(wave);
            total_bytes = total_bytes.saturating_add(wb);
        }
        (total_bytes as f64 / (1024.0 * 1024.0), t_s2.elapsed().as_secs_f64() * 1000.0, paused)
    });

    if wait_stage2 {
        if let Ok((s2_mb, s2_ms, paused)) = jh.join() {
            let _ = write!(launch_msg, "|stage2={s2_mb:.1}MB/{s2_ms:.0}ms|stage2_yielded={paused}");
        }
    } else {
        launch_msg.push_str("|stage2=background");
    }
    Ok(launch_msg)
}

pub fn launch_ark_boosted_opts(
    audit: &ArkHostAudit,
    plan: &ArkBoostPlan,
    no_splash: bool,
    map_hint: Option<&str>,
) -> Result<String, String> {
    if is_ark_running() {
        return Err("ArkAscended.exe is already running.".into());
    }
    let pw = prewarm_ark_caches_for_map(audit, None, map_hint);
    if !audit.launch_uri.is_empty() {
        if !is_safe_steam_launch_uri(&audit.launch_uri) {
            return Err(format!("Refusing unsafe launch URI: {}", audit.launch_uri));
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", &audit.launch_uri])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn()
                .map_err(|e| format!("launch {}: {e}", audit.launch_uri))?;
            return Ok(format!(
                "LAUNCH_OK|uri={}|mode={}|map={}|no_splash={}|prewarm={:.1}MB/{:.0}ms",
                audit.launch_uri, plan.mode.slug(), pw.active_map, false, pw.warmed_mb, pw.elapsed_ms
            ));
        }
    }
    if let Some((exe, cwd)) = resolve_ark_launch_exe_and_cwd(audit) {
        let mut cmd = std::process::Command::new(&exe);
        cmd.current_dir(&cwd);
        if no_splash {
            cmd.arg("-NoSplash");
        }
        cmd.spawn()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
        return Ok(format!(
            "LAUNCH_OK|exe={}|mode={}|map={}|no_splash={no_splash}|prewarm={:.1}MB/{:.0}ms",
            exe.display(), plan.mode.slug(), pw.active_map, pw.warmed_mb, pw.elapsed_ms
        ));
    }
    Err("ARK: Survival Ascended install not found — pass --game-dir=<path>.".into())
}

pub fn launch_ark_boosted(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> Result<String, String> {
    launch_ark_boosted_opts(audit, plan, false, None)
}

fn ps_single_quote_safe(s: &str) -> String {
    let stripped = s
        .strip_prefix(r"\\?\UNC\")
        .map(|r| format!(r"\\{r}"))
        .or_else(|| s.strip_prefix(r"\\?\").map(|r| r.to_string()))
        .unwrap_or_else(|| s.to_string());
    let mut out = String::with_capacity(stripped.len() + 2);
    out.push('\'');
    for ch in stripped.chars() {
        match ch {
            '\r' | '\n' | '\0' => {}
            '\'' => out.push_str("''"),
            '\u{2018}' => out.push_str("\u{2018}\u{2018}"),
            '\u{2019}' => out.push_str("\u{2019}\u{2019}"),
            '\u{201A}' => out.push_str("\u{201A}\u{201A}"),
            '\u{201B}' => out.push_str("\u{201B}\u{201B}"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

pub fn export_ark_defender_script(out_dir: &Path, audit: &ArkHostAudit) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let p = out_dir.join("add_ark_defender_exclusions.ps1");
    let mut seen: HashSet<String> = HashSet::new();
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut add_path = |pb: PathBuf| {
        let key = pb.to_string_lossy().to_ascii_lowercase();
        if !key.is_empty() && seen.insert(key) {
            paths.push(pb);
        }
    };
    if let Some(gr) = &audit.game_root {
        add_path(gr.clone());
        for rel in [
            "ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374",
            "ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374",
            "ShooterGame\\Binaries\\WinGDK\\ShooterGame\\Mods\\83374",
            "ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374",
        ] {
            let sub = gr.join(rel);
            if sub.is_dir() {
                add_path(sub);
            }
        }
    }
    if let Some(saved) = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref()) {
        for sub in ["SavedArksLocal", "Mods", "Cache"] {
            let sub_dir = saved.join(sub);
            if sub_dir.is_dir() {
                add_path(sub_dir);
            }
        }
    }
    if let Some(paks) = &audit.paks_dir {
        if let Some(sg_mods) = paks.parent().and_then(|c| c.parent()).map(|sg| sg.join("Mods")) {
            if sg_mods.is_dir() {
                add_path(sg_mods);
            }
        }
    }
    for cd in &audit.shader_cache_dirs {
        add_path(cd.clone());
    }
    let mut lines = vec![
        "\u{FEFF}param([switch]$Revert)".to_string(),
        "# Auditable Windows Defender exclusion helper for ARK: Survival Ascended".to_string(),
        "# Review carefully and run in an elevated PowerShell window if desired.".to_string(),
        "$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)".to_string(),
        "if (-not $isAdmin) { Write-Error 'Run this script in an elevated (Administrator) PowerShell window.'; exit 1 }".to_string(),
        "$paths = @(".to_string(),
    ];
    for pb in &paths {
        lines.push(format!("  {}", ps_single_quote_safe(&pb.to_string_lossy())));
    }
    lines.push(")".to_string());
    lines.push("if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) { Write-Error 'Microsoft Defender PowerShell module is unavailable on this system.'; exit 1 }".to_string());
    lines.push("if ($Revert) {".to_string());
    lines.push("  $warn = 0".to_string());
    lines.push("  foreach ($ep in $paths) { try { Remove-MpPreference -ExclusionPath $ep -ErrorAction Stop } catch { $warn++ } }".to_string());
    lines.push("  try { Remove-MpPreference -ExclusionProcess 'ArkAscended.exe' -ErrorAction Stop } catch { $warn++ }".to_string());
    lines.push("  Write-Output \"DEFENDER_REVERT_DONE|warn=$warn\"".to_string());
    lines.push("} else {".to_string());
    lines.push("  $warn = 0".to_string());
    lines.push("  foreach ($ep in $paths) { try { Add-MpPreference -ExclusionPath $ep -ErrorAction Stop } catch { Write-Warning \"Failed to exclude $ep : $_\"; $warn++ } }".to_string());
    lines.push("  try { Add-MpPreference -ExclusionProcess 'ArkAscended.exe' -ErrorAction Stop } catch { Write-Warning \"Failed to exclude ArkAscended.exe : $_\"; $warn++ }".to_string());
    lines.push("  Write-Output \"DEFENDER_APPLY_DONE|warn=$warn\"".to_string());
    lines.push("}".to_string());
    let body = lines.join("\r\n") + "\r\n";
    write_atomic_str(&p, &body)?;
    Ok(p.display().to_string())
}

/// Universal deterministic self-test verifying 14/14 SAT on host, 4 canonical GPU profiles,
/// UTF-16 LE BOM round-trip, drift detection across mode changes, and byte-exact / fresh restore.
pub fn run_ark_self_test() -> Result<String, String> {
    let audit = probe_ark_host();
    let modes = [
        ArkBoostMode::Auto,
        ArkBoostMode::PerceivedEpic1Tflop,
        ArkBoostMode::MaxFps1Tflop,
        ArkBoostMode::BalancedApuMid,
        ArkBoostMode::EpicHighEnd,
        ArkBoostMode::BeyondEpic35Tf,
        ArkBoostMode::Tv4k30Hdr,
    ];
    let mut sat_ok = 0usize;
    let total = modes.len() * 2;
    for mode in modes {
        for policy in [ArkPolicyMode::MultiplayerSafe, ArkPolicyMode::SinglePlayerMax] {
            let p = solve_ark_boost_plan_for(&audit, mode, policy, ArkUpscaler::Tsr);
            if p.maxsat_ok {
                sat_ok += 1;
            }
            let eng = patch_ark_engine_ini("[SystemSettings]\r\nr.SceneColorFormat=9\r\nr.fog=0\r\n", &p);
            if eng.contains("r.SceneColorFormat=") {
                return Err("Forbidden key r.SceneColorFormat survived sanitization".into());
            }
            if policy == ArkPolicyMode::MultiplayerSafe && eng.contains("r.fog=0") {
                return Err("MP policy leaked SP-only r.fog=0".into());
            }
        }
    }

    // 4 canonical synthetic hardware profiles (independent of local host GPU)
    let synth = |name: &str, v: GpuVendor, vram: u64, sh: u64, ram: u64, uma: bool, w: u32, h: u32, hz: f64| {
        let tf = estimate_ark_gpu_tflops(name, v, vram, sh, uma);
        let tier = classify_ark_gpu_tier(tf, vram, sh, uma);
        ArkHostAudit {
            gpu_name: name.to_string(), gpu_vendor: v, vram_mb: vram, shared_ram_mb: sh,
            is_integrated: uma, est_tflops: tf, measured_tflops: None, measured_bw_gbs: None,
            roofline_class: classify_ark_roofline(tf, if uma { 45.0 } else { 512.0 }),
            live_vram_budget_mb: if uma { 0 } else { vram.saturating_sub(512) },
            live_vram_usage_mb: 0, rebar_warning: false,
            all_gpus: Vec::new(), selected_gpu_idx: 0, all_displays: Vec::new(), selected_display_idx: 0,
            tier, async_compute_safe: supports_safe_async_compute(name, v, tier),
            display_w: w, display_h: h, display_hz: hz, hdr10_active: false,
            ram_mb: ram, pagefile_risk: false,
            config_dir: PathBuf::new(), config_dir_exists: false, storefront: "Test",
            launch_uri: String::new(), game_root: None, game_exe: None, paks_dir: None,
            high_perf_gpu_pref_set: false, shader_cache_dirs: Vec::new(),
            ..ArkHostAudit::default()
        }
    };
    let profiles = [
        (synth("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0), ArkBoostMode::PerceivedEpic1Tflop),
        (synth("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0), ArkBoostMode::Auto),
        (synth("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12288, 16384, 32768, false, 2560, 1440, 165.0), ArkBoostMode::Auto),
        (synth("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0), ArkBoostMode::BeyondEpic35Tf),
    ];
    for (idx, (sa, sm)) in profiles.iter().enumerate() {
        let sp = solve_ark_boost_plan_for(sa, *sm, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("", &sp);
        if !sp.maxsat_ok {
            return Err(format!("Canonical profile #{idx} ({}) failed MaxSAT", sa.gpu_name));
        }
        if !(sp.phys_harmonic_hz.is_multiple_of(sp.fps_cap) || sp.fps_cap.is_multiple_of(sp.phys_harmonic_hz)) {
            return Err(format!("Canonical profile #{idx} physics cadence not harmonic"));
        }
        if !eng.contains("p.Chaos.Solver.Collision.UseManifolds=1")
            || eng.contains("bSubstepping=True")
            || eng.contains("bTickPhysicsAsync=True")
            || eng.contains("p.AsyncSceneEnabled=")
        {
            return Err(format!("Canonical profile #{idx} Chaos MP policy check failed"));
        }
        if sp.niagara_concurrent_emitter_budget > 10.0 {
            return Err(format!("Canonical profile #{idx} Niagara ms budget > 10.0ms"));
        }
        if idx == 3 {
            for req in [
                "r.TSR.History.ScreenPercentage=200",
                "r.GTAO.Downsample=0",
                "r.SSS.HalfRes=0",
                "r.Shadow.Virtual.ResolutionLodBiasLocal=-0.50",
            ] {
                if !eng.contains(req) {
                    return Err(format!("Canonical RTX 5090 missing {req}"));
                }
            }
        }
    }

    // Round-trip apply -> drift check (incl. mode switch) -> byte-exact restore + UTF-16 LE BOM
    let tmp = std::env::temp_dir().join(format!("ark_boost_selftest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| format!("mkdir tmp: {e}"))?;
    let orig_eng = "[/Script/Engine.Engine]\r\nKeepMe=42\r\n[SystemSettings]\r\nr.GBufferFormat=5\r\n";
    let orig_gus = "[/Script/ShooterGame.ShooterGameUserSettings]\r\nCustomServer=1\r\n";
    fs::write(tmp.join("Engine.ini"), orig_eng).map_err(|e| e.to_string())?;
    fs::write(tmp.join("GameUserSettings.ini"), orig_gus).map_err(|e| e.to_string())?;

    // UTF-16 LE BOM test
    let utf16_path = tmp.join("utf16_probe.ini");
    let mut u16_bytes = vec![0xFFu8, 0xFEu8];
    for ch in "[SystemSettings]\r\nHello=World\r\n".encode_utf16() {
        u16_bytes.extend_from_slice(&ch.to_le_bytes());
    }
    fs::write(&utf16_path, &u16_bytes).map_err(|e| e.to_string())?;
    if !ark_read_ini_lossy(&utf16_path)?.contains("Hello=World") {
        let _ = fs::remove_dir_all(&tmp);
        return Err("UTF-16 LE BOM decode failed".into());
    }

    let p = solve_ark_boost_plan_for(&audit, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
    apply_ark_boost_to_dir(&tmp, &p, true)?;
    let dr_clean = audit_ark_boost_drift(&tmp, &p);
    if dr_clean.drifted {
        let _ = fs::remove_dir_all(&tmp);
        return Err(format!("Fresh apply reported drift: {:?}", dr_clean.reasons));
    }
    let p_other = solve_ark_boost_plan_for(&profiles[3].0, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
    if !audit_ark_boost_drift(&tmp, &p_other).drifted {
        let _ = fs::remove_dir_all(&tmp);
        return Err("Drift detector missed mode transition".into());
    }
    let eng_after = ark_read_ini_lossy(&tmp.join("Engine.ini"))?;
    let gus_after = ark_read_ini_lossy(&tmp.join("GameUserSettings.ini"))?;
    if !eng_after.contains("KeepMe=42") || !gus_after.contains("CustomServer=1") {
        let _ = fs::remove_dir_all(&tmp);
        return Err("Unrelated user settings were lost during patch".into());
    }
    restore_ark_configs(&tmp, true)?;
    let eng_rest = fs::read_to_string(tmp.join("Engine.ini")).map_err(|e| e.to_string())?;
    let gus_rest = fs::read_to_string(tmp.join("GameUserSettings.ini")).map_err(|e| e.to_string())?;
    if eng_rest != orig_eng || gus_rest != orig_gus {
        let _ = fs::remove_dir_all(&tmp);
        return Err("Restore was not byte-exact".into());
    }

    // Fresh-dir restore test (no .bak exists → removes managed Engine.ini & Scalability.ini)
    let tmp_fresh = tmp.join("fresh");
    fs::create_dir_all(&tmp_fresh).map_err(|e| e.to_string())?;
    apply_ark_boost_to_dir(&tmp_fresh, &p, true)?;
    restore_ark_configs(&tmp_fresh, true)?;
    let fresh_left = tmp_fresh.join("Engine.ini").is_file() || tmp_fresh.join("Scalability.ini").is_file();
    let _ = fs::remove_dir_all(&tmp);
    if fresh_left {
        return Err("Fresh-dir restore left managed INI behind".into());
    }

    // Verify HyperPath Lumen CVars + Dual-GPU Optical Flow 144Hz -> 70x2=140Hz VRR cadence
    let mut dual_a = profiles[2].0.clone();
    dual_a.display_hz = 144.0;
    dual_a.secondary_gpu_idx = Some(1);
    dual_a.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
    let dual_p = solve_ark_boost_plan_full(&dual_a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
    if dual_p.optiflow_backend != ArkOptiFlowBackend::DualGpuOffloadSm5 || dual_p.fps_cap != 70 || dual_p.presented_fps_target != 140 {
        return Err("Dual-GPU Optical Flow VRR cadence check failed".into());
    }
    let dual_eng = patch_ark_engine_ini("", &dual_p);
    for req in [
        "r.Lumen.ScreenProbeGather.FullResolutionJitterWidth=",
        "r.Lumen.ScreenProbeGather.Temporal.DistanceThreshold=",
        "r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations=",
        "r.Nanite.Tessellation=",
        "r.VRS.ContrastAdaptiveShading=",
        "r.LumenScene.SurfaceCache.Feedback.MinPageHits=",
        "r.Lumen.DiffuseIndirect.SSAO=",
    ] {
        if !dual_eng.contains(req) {
            return Err(format!("Missing HyperPath Lumen CVar: {req}"));
        }
    }

    // Verify SP async/substepping isolation (SP emits bTickPhysicsAsync=True -> MP strips it cleanly with no orphan header)
    let sp_plan = solve_ark_boost_plan_for(&profiles[2].0, ArkBoostMode::BalancedApuMid, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
    let sp_eng = patch_ark_engine_ini("", &sp_plan);
    if !sp_eng.contains("bTickPhysicsAsync=True")
        || !sp_eng.contains("AsyncFixedTimeStepSize=")
        || !sp_eng.contains("p.AsyncInterpolationMultiplier=2.0")
        || sp_eng.contains("p.AsyncSceneEnabled=")
    {
        return Err("SP async physics settings block invalid".into());
    }
    let mp_back = patch_ark_engine_ini(&sp_eng, &dual_p);
    if mp_back.contains("bSubstepping=True")
        || mp_back.contains("bTickPhysicsAsync=True")
        || mp_back.contains("p.AsyncSceneEnabled=")
        || mp_back.contains("[/Script/Engine.PhysicsSettings]")
    {
        return Err("SP physics settings leaked back into MP mode".into());
    }

    // Verify UE 5.5 data-efficiency & amortized streaming CVars
    for req in [
        "r.Streaming.AmortizeCPUToGPUCopy=1",
        "r.Nanite.Streaming.BandwidthLimit=",
        "r.VT.FeedbackFactor=",
        "r.LumenScene.SurfaceCache.MeshCardsMinSize=",
        "r.MeshDrawCommands.DynamicInstancing=1",
    ] {
        if !dual_eng.contains(req) {
            return Err(format!("Missing data-efficiency CVar: {req}"));
        }
    }

    // Verify GC clustering, occluded-mip VRAM, audio & network hygiene CVars
    for req in [
        "gc.CreateGCClusters=1",
        "r.Streaming.HiddenPrimitiveScale=",
        "au.MaxChannels=",
        "net.AllowAsyncLoading=1",
        "MaxClientRate=",
    ] {
        if !dual_eng.contains(req) {
            return Err(format!("Missing net/audio/GC hygiene CVar: {req}"));
        }
    }

    Ok(format!(
        "ARK_BOOST_SELF_TEST|version={ARK_BOOST_VERSION}|status=PASS|sat={sat_ok}/{total}|profiles=4/4|hyperpath=ok|optiflow_vrr=ok|chaos_phys=ok|data_io=ok|net_mem=ok|utf16=ok|policy_iso=true|forbidden_strip=true|roundtrip=exact"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ark_boost_core::*;
    use crate::ark_boost_ini::*;
    use crate::ark_boost_winrt::{parse_pdh_gpu_engine_pid, select_preferred_cpu_set_ids};
    use crate::ark_boost_core::probe_ark_host_with_options;

    #[test]
    fn engine_ini_strips_forbidden_and_sp_only_keys_in_mp_mode() {
        let a = probe_ark_host_with_options(None, None, false);
        let mp = solve_ark_boost_plan_for(&a, ArkBoostMode::MaxFps1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let src = "[SystemSettings]\r\nr.SceneColorFormat=10\r\nr.Lumen.HardwareRayTracing=1\r\nr.fog=0\r\ngrass.densityScale=0.1\r\nUserKeep=1\r\n";
        let out = patch_ark_engine_ini(src, &mp);
        assert!(!out.contains("r.SceneColorFormat="));
        assert!(!out.contains("r.Lumen.HardwareRayTracing="));
        assert!(!out.contains("r.fog=0"));
        assert!(!out.contains("grass.densityScale="));
        assert!(out.contains("UserKeep=1"));
        assert!(out.contains("r.VolumetricCloud=0"));
        assert!(out.contains("r.TSR.History.R11G11B10=1"));
    }

    #[test]
    fn sp_max_emits_culling_cvars_when_requested() {
        let a = probe_ark_host_with_options(None, None, false);
        let sp = solve_ark_boost_plan_for(&a, ArkBoostMode::MaxFps1Tflop, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
        let out = patch_ark_engine_ini("", &sp);
        assert!(out.contains("r.DynamicGlobalIlluminationMethod=0"));
        assert!(out.contains("r.fog=0"));
        assert!(out.contains("grass.densityScale="));
    }

    #[test]
    fn game_user_settings_preserves_custom_keys() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let src = "[/Script/ShooterGame.ShooterGameUserSettings]\r\nDifficultyOffset=1.0\r\nFrameRateLimit=60.0\r\n[ScalabilityGroups]\r\nsg.TextureQuality=0\r\n[ServerSettings]\r\nRCONEnabled=True\r\n";
        let out = patch_ark_game_user_settings(src, &p);
        assert!(out.contains("DifficultyOffset=1.0"));
        assert!(out.contains("RCONEnabled=True"));
        assert!(out.contains("sg.TextureQuality=3"));
        assert!(out.contains("bDisableVolumetricClouds=True"));
        assert!(out.contains("bEnableFluidInteraction=False"));
        assert!(out.contains("FoliageInteractionDistance="));
    }

    #[test]
    fn steam_uri_validation_rejects_shell_metacharacters() {
        assert!(is_safe_steam_launch_uri("steam://rungameid/2399830"));
        assert!(!is_safe_steam_launch_uri("steam://rungameid/2399830&calc.exe"));
        assert!(!is_safe_steam_launch_uri("http://example.com"));
        assert!(!is_safe_steam_launch_uri("steam://rungameid/"));
    }

    #[test]
    fn beyond_epic_tier5_emits_flagship_cvars_and_skips_non_nvidia_drs() {
        let mut a = probe_ark_host_with_options(None, None, false);
        a.gpu_vendor = GpuVendor::Amd;
        a.gpu_name = "AMD Radeon RX 7900 XTX".to_string();
        a.vram_mb = 24_576;
        a.live_vram_budget_mb = 24_000;
        a.est_tflops = 61.4;
        a.is_integrated = false;
        a.ram_mb = 65_536;
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr);
        let eng = patch_ark_engine_ini("", &p);
        assert!(eng.contains("r.TSR.History.ScreenPercentage=200"));
        assert!(eng.contains("r.GTAO.Downsample=0"));
        assert!(eng.contains("r.SSS.HalfRes=0"));
        assert!(eng.contains("r.Shadow.Virtual.ResolutionLodBiasLocal=-0.50"));
        assert!(eng.contains("r.Streaming.FramesForFullUpdate=3"));
        assert!(eng.contains("r.ViewDistanceScale=1.25"));
        assert_eq!(recommended_ark_prewarm_budget_mb(65_536, None), 4_096);
        assert_eq!(apply_ark_nvapi_drs_isolated(&a, &p), "NV_DRS_SKIPPED|non_nvidia_gpu");
    }

    #[test]
    fn sp_substepping_is_strictly_isolated_from_mp_and_restores_cleanly() {
        let a = probe_ark_host_with_options(None, None, false);
        let sp = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
        let mp = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let sp_ini = patch_ark_engine_ini("", &sp);
        assert!(sp_ini.contains("p.Chaos.Solver.Collision.UseManifolds=1"));
        assert!(sp_ini.contains("bTickPhysicsAsync=True"));
        assert!(sp_ini.contains("p.AsyncInterpolationMultiplier=2.0"));
        assert!(!sp_ini.contains("p.AsyncSceneEnabled="));
        let mp_ini = patch_ark_engine_ini(&sp_ini, &mp);
        assert!(mp_ini.contains("p.Chaos.Solver.Collision.UseManifolds=1"));
        assert!(!mp_ini.contains("bSubstepping=True"));
        assert!(!mp_ini.contains("bTickPhysicsAsync=True"));
        assert!(!mp_ini.contains("p.AsyncSceneEnabled="));
        assert!(!mp_ini.contains("[/Script/Engine.PhysicsSettings]"));

        let dir = std::env::temp_dir().join(format!("ark_phys_restore_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        apply_ark_boost_to_dir(&dir, &sp, true).expect("apply");
        assert!(!audit_ark_boost_drift(&dir, &sp).drifted);
        restore_ark_configs(&dir, true).expect("restore");
        assert!(!dir.join("Engine.ini").is_file());
        assert!(!dir.join("Scalability.ini").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_test_passes_end_to_end() {
        let res = run_ark_self_test();
        assert!(res.is_ok(), "self-test failed: {:?}", res);
        let line = res.unwrap();
        assert!(line.contains("status=PASS"));
    }

    #[test]
    fn drift_audit_catches_prefix_collision_commented_keys_and_missing_files() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let dir = std::env::temp_dir().join(format!("ark_drift_exact_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        apply_ark_boost_to_dir(&dir, &p, true).expect("apply");
        assert!(!audit_ark_boost_drift(&dir, &p).drifted);

        // Comment out r.VolumetricCloud=0 -> must detect drift even though substring exists
        let eng_p = dir.join("Engine.ini");
        let eng = ark_read_ini_lossy(&eng_p).expect("read");
        let commented = eng.replace("r.VolumetricCloud=0", ";r.VolumetricCloud=0");
        fs::write(&eng_p, &commented).expect("write");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);

        // Restore Engine.ini, append '0' to MaxPhysicalPages -> prefix collision must detect drift
        let pages_key = format!("r.Shadow.Virtual.MaxPhysicalPages={}", p.vsm_physical_pages);
        let collided = eng.replace(&pages_key, &format!("{pages_key}0"));
        fs::write(&eng_p, &collided).expect("write");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);

        // Restore Engine.ini, delete Scalability.ini -> missing file must detect drift
        fs::write(&eng_p, &eng).expect("write");
        fs::remove_file(dir.join("Scalability.ini")).expect("rm sca");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn patch_engine_and_gus_are_byte_idempotent() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
        let e1 = patch_ark_engine_ini("[/Script/Engine.Engine]\r\nKeep=1\r\n", &p);
        let e2 = patch_ark_engine_ini(&e1, &p);
        assert_eq!(e1, e2, "Engine.ini patch must be byte-idempotent");

        let g1 = patch_ark_game_user_settings("[ServerSettings]\r\nFoo=Bar\r\n", &p);
        let g2 = patch_ark_game_user_settings(&g1, &p);
        assert_eq!(g1, g2, "GameUserSettings.ini patch must be byte-idempotent");
    }

    #[test]
    fn unclosed_managed_block_never_deletes_following_sections() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let broken = format!(
            "[SystemSettings]\r\n{ARK_MANAGED_BEGIN}\r\nr.VolumetricCloud=1\r\n[CustomSection]\r\nKeepMe=99\r\n"
        );
        let patched = patch_ark_engine_ini(&broken, &p);
        assert!(patched.contains("[CustomSection]") && patched.contains("KeepMe=99"));

        let dir = std::env::temp_dir().join(format!("ark_unclosed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Engine.ini"), &broken).expect("write broken");
        restore_ark_configs(&dir, true).expect("restore");
        let after = ark_read_ini_lossy(&dir.join("Engine.ini")).expect("read after");
        assert!(after.contains("[CustomSection]") && after.contains("KeepMe=99"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ue55_reflex_shortrange_ao_tsr_and_dither_cvars_are_exact() {
        let mut nv = probe_ark_host_with_options(None, None, false);
        nv.gpu_vendor = GpuVendor::Nvidia;
        nv.gpu_name = "NVIDIA GeForce RTX 4090".to_string();
        nv.vram_mb = 24_576;
        nv.live_vram_budget_mb = 24_000;
        nv.est_tflops = 82.6;
        nv.is_integrated = false;
        nv.tier = crate::ark_boost_core::ArkGpuTier::Tier5Flagship35Tf;
        let p_nv = solve_ark_boost_plan_for(&nv, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let stale = "[SystemSettings]\r\nr.Streamline.Reflex.Mode=2\r\nr.TSR.History.GrandReprojection=1\r\nr.TSR.ThinGeometryDetection.ShadingRate=1\r\n";
        let eng_nv = patch_ark_engine_ini(stale, &p_nv);
        assert!(eng_nv.contains("t.Streamline.Reflex.Enable=1"));
        assert!(eng_nv.contains("t.Streamline.Reflex.Mode=2"));
        assert!(!eng_nv.contains("r.Streamline.Reflex.Mode="));
        assert!(!eng_nv.contains("r.TSR.History.GrandReprojection="));
        assert!(!eng_nv.contains("r.TSR.ThinGeometryDetection.ShadingRate="));
        assert!(!eng_nv.contains("r.TSR.ThinGeometryDetection="));
        assert!(eng_nv.contains("r.Tonemapper.GrainQuantization=1"));
        let pos_sr_nv = eng_nv.find("r.Lumen.ScreenProbeGather.ShortRangeAO=1").expect("ShortRangeAO=1");
        let pos_ssao_nv = eng_nv.find("r.Lumen.DiffuseIndirect.SSAO=0").expect("SSAO=0");
        assert!(pos_sr_nv < pos_ssao_nv);

        let mut amd = nv;
        amd.gpu_vendor = GpuVendor::Amd;
        amd.gpu_name = "AMD Radeon 680M".to_string();
        amd.vram_mb = 4_096;
        amd.is_integrated = true;
        amd.est_tflops = 3.4;
        amd.tier = crate::ark_boost_core::ArkGpuTier::Tier1Budget2Tflop;
        let p_amd = solve_ark_boost_plan_for(&amd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let stale_t = "[SystemSettings]\r\nt.Streamline.Reflex.Enable=1\r\nt.Streamline.Reflex.Mode=2\r\n";
        let eng_amd = patch_ark_engine_ini(stale_t, &p_amd);
        assert!(!eng_amd.contains("t.Streamline.Reflex."));
        let pos_sr_amd = eng_amd.find("r.Lumen.ScreenProbeGather.ShortRangeAO=0").expect("ShortRangeAO=0");
        let pos_ssao_amd = eng_amd.find("r.Lumen.DiffuseIndirect.SSAO=1").expect("SSAO=1");
        assert!(pos_sr_amd < pos_ssao_amd);

        let sca = build_ark_scalability_ini(&p_amd);
        assert!(!sca.contains("r.TSR.ThinGeometryDetection="));
        assert!(!sca.contains("ShadingRate"));
    }

    #[test]
    fn apply_skips_unchanged_rewrites_and_strips_allow_tessellation() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("[SystemSettings]\r\nr.Nanite.AllowTessellation=1\r\n", &p);
        assert!(!eng.contains("r.Nanite.AllowTessellation="));
        assert!(eng.contains("r.Nanite.Tessellation="));
        assert!(eng.contains("r.VRS.ContrastAdaptiveShading="));

        let dir = std::env::temp_dir().join(format!("ark_skip_write_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let r1 = apply_ark_boost_to_dir(&dir, &p, true).expect("first apply");
        assert!(r1.settings_written > 0);
        let r2 = apply_ark_boost_to_dir(&dir, &p, true).expect("second apply");
        assert_eq!(r2.settings_written, 0, "expected zero rewrites on byte-identical re-apply");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lumen_max_iterations_replaces_screen_steps_and_drift_checks_vrs_nanite_and_gus() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("[SystemSettings]\r\nr.Lumen.Reflections.ScreenTraces.MaxSteps=32\r\n", &p);
        assert!(!eng.contains("r.Lumen.Reflections.ScreenTraces.MaxSteps="));
        assert!(eng.contains(&format!(
            "r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations={}",
            p.lumen_refl_screen_steps
        )));

        let dir = std::env::temp_dir().join(format!("ark_drift_v246_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        apply_ark_boost_to_dir(&dir, &p, true).expect("apply");
        assert!(!audit_ark_boost_drift(&dir, &p).drifted);

        let eng_p = dir.join("Engine.ini");
        let eng_orig = ark_read_ini_lossy(&eng_p).expect("read eng");
        let nt_cur = format!("r.Nanite.Tessellation={}", if p.nanite_tessellation { 1 } else { 0 });
        let nt_flip = format!("r.Nanite.Tessellation={}", if p.nanite_tessellation { 0 } else { 1 });
        fs::write(&eng_p, eng_orig.replace(&nt_cur, &nt_flip)).expect("write eng nt");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);

        let vc_cur = format!("r.VRS.ContrastAdaptiveShading={}", if p.vrs_contrast_adaptive { 1 } else { 0 });
        let vc_flip = format!("r.VRS.ContrastAdaptiveShading={}", if p.vrs_contrast_adaptive { 0 } else { 1 });
        fs::write(&eng_p, eng_orig.replace(&vc_cur, &vc_flip)).expect("write eng vc");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);
        fs::write(&eng_p, &eng_orig).expect("restore eng");

        let gus_p = dir.join("GameUserSettings.ini");
        let gus_orig = ark_read_ini_lossy(&gus_p).expect("read gus");
        let fps_cur = format!("FrameRateLimit={:.6}", p.fps_cap as f64);
        fs::write(&gus_p, gus_orig.replace(&fps_cur, "FrameRateLimit=10.000000")).expect("write gus fps");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);

        let sq_cur = format!("sg.ResolutionQuality={:.6}", p.scale_pct as f64);
        fs::write(&gus_p, gus_orig.replace(&sq_cur, "sg.ResolutionQuality=100.000000")).expect("write gus sq");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_load_iodispatcher_pso_and_active_map_prewarm_work() {
        let mut a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("[SystemSettings]\r\nD3D12.PSO.DriverOptimizedDiskCache=1\r\n", &p);
        assert!(eng.contains("r.D3D12.PSO.DriverOptimizedDiskCache=1"));
        assert!(!eng.contains("\r\nD3D12.PSO.DriverOptimizedDiskCache="));
        assert!(eng.contains("r.PSOPrecaching=1"));
        assert!(eng.contains("r.PSOPrecache.Components=1"));
        assert!(eng.contains("r.PSOPrecache.GlobalShaders=1"));
        assert!(eng.contains("r.PSOPrecache.ProxyCreationWhenPSOReady=1"));
        assert!(eng.contains("r.pso.EnableAsyncCacheConsolidation=1"));
        assert!(eng.contains(&format!("s.IoDispatcherBufferMemoryMB={}", p.io_disp_buffer_mb)));
        assert!(eng.contains(&format!("s.IoDispatcherCacheSizeMB={}", p.io_disp_cache_mb)));
        assert!(eng.contains("s.AsyncLoadingUseFullTimeLimit=0"));
        let mut p_fl = p.clone();
        p_fl.fast_load = true;
        assert!(patch_ark_engine_ini("", &p_fl).contains("s.AsyncLoadingUseFullTimeLimit=1"));

        // Live available-RAM budget capping
        assert_eq!(recommended_ark_prewarm_budget_mb_live(65_536, 3_072, None), 1_024);
        assert_eq!(recommended_ark_prewarm_budget_mb_live(65_536, 32_768, None), 4_096);

        // Synthetic ASA Saved/ + Paks/ active-map pre-warm
        let root = std::env::temp_dir().join(format!("ark_fastload_prewarm_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg = root.join("ShooterGame/Saved/Config/Windows");
        let saves = root.join("ShooterGame/Saved/SavedArksLocal");
        let paks = root.join("ShooterGame/Content/Paks");
        let paks_mods = paks.join("Mods");
        fs::create_dir_all(&cfg).expect("cfg");
        fs::create_dir_all(&saves).expect("saves");
        fs::create_dir_all(&paks_mods).expect("paks_mods");
        fs::write(saves.join("ScorchedEarth_WP.ark"), vec![1u8; 64 * 1024]).expect("ark");
        fs::write(paks.join("ScorchedEarth_WP.ucas"), vec![2u8; 128 * 1024]).expect("ucas_hit");
        fs::write(paks.join("OtherMap_WP.ucas"), vec![3u8; 128 * 1024]).expect("ucas_miss");
        fs::write(paks_mods.join("MyMod.utoc"), vec![4u8; 16 * 1024]).expect("mod_utoc");

        a.game_root = Some(root.clone());
        a.config_dir = cfg;
        a.paks_dir = Some(paks);
        a.game_exe = None;
        a.shader_cache_dirs.clear();
        a.storage_qd = 4;

        let map = discover_ark_active_map_hint(&root.join("ShooterGame/Saved"));
        assert_eq!(map.as_deref(), Some("ScorchedEarth"));
        let pw = prewarm_ark_caches_for_map(&a, Some(64), None);
        assert_eq!(pw.active_map, "ScorchedEarth");
        assert!(pw.files_warmed >= 3, "expected save + ucas + mod utoc warmed, got {}", pw.files_warmed);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v260_fast_load_cvars_lcn_batched_prewarm_and_physical_load_bench_work() {
        let mut a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("", &p);
        assert!(eng.contains("r.PSOPrecache.Resources=0"));
        assert!(eng.contains("r.PSOPrecaching.WaitForHighPriorityRequestsOnly="));
        assert!(eng.contains("r.PSOPrecache.KeepInMemoryUntilUsed="));
        assert!(eng.contains("r.PSOPrecache.KeepInMemoryGraphicsMaxNum="));
        assert!(eng.contains("r.PSOPrecache.KeepInMemoryComputeMaxNum="));
        assert!(eng.contains("s.IoDispatcherCanDecompressOnStarvation=1"));
        assert!(eng.contains("s.ForceGCAfterLevelStreamedOut="));
        assert!(eng.contains("s.ContinuouslyIncrementalGCWhileLevelsPendingPurge="));

        // Synthetic CurseForge Mods/83374 + Saved/Cache defender export & batched pre-warm
        let root = std::env::temp_dir().join(format!("ark_v260_ini_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cf = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374\\929110");
        let ud = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374");
        let cache = root.join("ShooterGame\\Saved\\Cache");
        let cfg = root.join("ShooterGame\\Saved\\Config\\Windows");
        let paks = root.join("ShooterGame\\Content\\Paks");
        fs::create_dir_all(&cf).expect("cf");
        fs::create_dir_all(&ud).expect("ud");
        fs::create_dir_all(&cache).expect("cache");
        fs::create_dir_all(&cfg).expect("cfg");
        fs::create_dir_all(&paks).expect("paks");
        fs::write(cf.join("mod.utoc"), vec![0xAAu8; 4096]).expect("mod utoc");
        fs::write(cf.join("mod.ucas"), vec![0xBBu8; 64 * 1024]).expect("mod ucas");
        fs::write(paks.join("global.utoc"), vec![0xCCu8; 4096]).expect("global utoc");
        a.game_root = Some(root.clone());
        a.config_dir = cfg;
        a.paks_dir = Some(paks);
        a.game_exe = None;
        a.shader_cache_dirs.clear();
        a.storage_kind = ArkStorageKind::NvmeSsd;
        a.storage_qd = 4;

        let s1 = prewarm_ark_stage1_critical(&a);
        assert!(s1.files_warmed >= 1);
        let pw = prewarm_ark_caches_for_map(&a, Some(64), None);
        assert!(pw.files_warmed >= 3);
        let def_p = export_ark_defender_script(&root, &a).expect("defender");
        let def_txt = fs::read_to_string(&def_p).expect("read def");
        assert!(def_txt.contains("83374") && def_txt.contains("ModsUserData") && def_txt.contains("Cache"));

        let lb = run_ark_load_bench(&a);
        #[cfg(windows)]
        {
            assert!(lb.phys_unbuffered_ok);
            assert!(lb.phys_seq_mb_s > 0.0 && lb.phys_rand_mb_s > 0.0);
        }
        assert!(matches!(lb.recommended_qd, 1 | 4 | 12));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v270_lumen_exact_cvars_strip_legacy_lighting_update_and_sync_scalability() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("[SystemSettings]\r\nr.LumenScene.Lighting.UpdateFactor=0.45\r\n", &p);
        assert!(!eng.contains("r.LumenScene.Lighting.UpdateFactor="));
        assert!(eng.contains(&format!("r.LumenScene.DirectLighting.UpdateFactor={}", p.lumen_direct_lighting_update)));
        assert!(eng.contains(&format!("r.LumenScene.Radiosity.UpdateFactor={}", p.lumen_radiosity_update)));
        assert!(eng.contains(&format!("r.LumenScene.Radiosity.ProbeSpacing={}", p.lumen_radiosity_probe_spacing)));
        assert!(eng.contains(&format!("r.LumenScene.GlobalSDF.Resolution={}", p.lumen_global_sdf_res)));
        assert!(eng.contains(&format!("r.Lumen.TranslucencyVolume.GridPixelSize={}", p.lumen_translucency_grid_px)));
        assert!(eng.contains("r.Lumen.ScreenProbeGather.ShortRangeAO.BentNormal="));
        assert!(eng.contains("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength="));
        assert!(eng.contains("r.Lumen.ScreenProbeGather.ShortRangeAO.MaxMultibounceAlbedo=0.85"));
        assert!(eng.contains("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage="));
        assert!(eng.contains("r.Lumen.Reflections.BilateralFilter=1"));
        assert!(eng.contains("r.Lumen.ScreenProbeGather.StochasticInterpolation="));

        let sca = build_ark_scalability_ini(&p);
        assert!(sca.contains("[ReflectionQuality@3]"));
        assert!(sca.contains(&format!("r.LumenScene.DirectLighting.UpdateFactor={}", p.lumen_direct_lighting_update)));
        assert!(sca.contains("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage="));

        let dir = std::env::temp_dir().join(format!("ark_v270_drift_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        apply_ark_boost_to_dir(&dir, &p, true).expect("apply");
        assert!(!audit_ark_boost_drift(&dir, &p).drifted);
        let eng_p = dir.join("Engine.ini");
        let bad = ark_read_ini_lossy(&eng_p).expect("read") + "\r\nr.LumenScene.Lighting.UpdateFactor=0.50\r\n";
        fs::write(&eng_p, &bad).expect("write bad");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v280_deep_lumen_octahedron_sdf_radiance_and_translucency_cvars_emit_cleanly() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("", &p);
        for req in [
            "r.Lumen.ScreenProbeGather.TracingOctahedronResolution=",
            "r.Lumen.ScreenProbeGather.AdaptiveProbeAllocationFraction=",
            "r.Lumen.ScreenProbeGather.IrradianceFormat=",
            "r.Lumen.TraceMeshSDFs=",
            "r.Lumen.TraceMeshSDFs.TraceDistance=",
            "r.LumenScene.Heightfield.MaxTracingSteps=",
            "r.LumenScene.SurfaceCache.CardMaxResolution=",
            "r.Lumen.ScreenProbeGather.RadianceCache.GridResolution=",
            "r.Lumen.ScreenProbeGather.RadianceCache.NumFramesToKeepCachedProbes=",
            "r.Lumen.TranslucencyReflections.FrontLayer.Allow=",
            "r.Lumen.TranslucencyVolume.GridSizeZ=",
            "r.Lumen.TranslucencyVolume.TraceFromVolume=",
            "r.Lumen.Reflections.Temporal.DistanceThreshold=",
        ] {
            assert!(eng.contains(req), "missing deep Lumen CVar {req}");
        }
        let sca = build_ark_scalability_ini(&p);
        assert!(sca.contains("r.Lumen.ScreenProbeGather.TracingOctahedronResolution="));
        assert!(sca.contains("r.Lumen.TranslucencyReflections.FrontLayer.Allow="));
    }

    #[test]
    fn v281_multi_group_affinity_and_load_bench_target_drive_work() {
        assert_eq!(select_ark_gameplay_affinity(true, 0x0F, false, 0, 2, 128), None);
        assert_eq!(select_ark_gameplay_affinity(true, 0x0F, false, 0, 1, 16), None);
        assert_eq!(select_ark_gameplay_affinity(true, 0xFF, false, 0, 1, 16), Some(0xFF));

        let dir = std::env::temp_dir().join(format!("ark_v281_lbench_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let mut a = probe_ark_host_with_options(None, None, false);
        a.config_dir = dir.clone();
        a.config_dir_exists = true;
        a.game_root = Some(dir.clone());
        let lb = run_ark_load_bench(&a);
        assert!(lb.seq_read_mb_s > 0.0 && lb.rand_read_mb_s > 0.0);
        let prefix: String = dir.to_string_lossy().chars().take(2).collect();
        assert!(lb.note.contains(&prefix), "expected drive prefix {prefix} in {}", lb.note);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v282_wingdk_gamelaunchhelper_and_scalability_value_drift_work() {
        let root = std::env::temp_dir().join(format!("ark_v282_gdk_drift_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg = root.join("ShooterGame\\Saved\\Config\\WinGDK");
        let bin = root.join("ShooterGame\\Binaries\\WinGDK");
        fs::create_dir_all(&cfg).expect("cfg");
        fs::create_dir_all(&bin).expect("bin");
        let helper = root.join("gamelaunchhelper.exe");
        let exe = bin.join("ArkAscended.exe");
        fs::write(&helper, b"MZ").expect("helper");
        fs::write(&exe, b"MZ").expect("exe");

        let mut a = probe_ark_host_with_options(None, None, false);
        a.storefront = "Xbox / WinGDK";
        a.game_root = Some(root.clone());
        a.game_exe = Some(exe.clone());
        a.config_dir = cfg.clone();
        let (picked_exe, picked_cwd) = resolve_ark_launch_exe_and_cwd(&a).expect("launch pair");
        assert_eq!(picked_exe, helper);
        assert_eq!(picked_cwd, root);

        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        apply_ark_boost_to_dir(&cfg, &p, true).expect("apply");
        assert!(!audit_ark_boost_drift(&cfg, &p).drifted);

        // Whitespace around '=' on SP CVar must still trigger drift under MultiplayerSafe.
        let eng_p = cfg.join("Engine.ini");
        let eng_orig = ark_read_ini_lossy(&eng_p).expect("read eng");
        fs::write(&eng_p, format!("{eng_orig}\r\nr.fog = 0\r\n")).expect("write eng");
        assert!(audit_ark_boost_drift(&cfg, &p).drifted);
        fs::write(&eng_p, &eng_orig).expect("restore eng");

        // Scalability.ini value drift (with managed marker intact) must trigger drift.
        let sca_p = cfg.join("Scalability.ini");
        let sca_orig = ark_read_ini_lossy(&sca_p).expect("read sca");
        let oct_cur = format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={}", p.lumen_trace_oct_res);
        fs::write(&sca_p, sca_orig.replace(&oct_cur, "r.Lumen.ScreenProbeGather.TracingOctahedronResolution=99")).expect("write sca");
        let dr_sca = audit_ark_boost_drift(&cfg, &p);
        assert!(dr_sca.drifted);
        assert!(dr_sca.reasons.iter().any(|r| r.contains("Scalability.ini drift")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v283_scalability_srao_reflex_battery_and_hybrid_starvation_guard() {
        let mut a = probe_ark_host_with_options(None, None, false);
        a.gpu_vendor = GpuVendor::Nvidia;
        a.gpu_name = "NVIDIA GeForce RTX 4060 Laptop GPU".to_string();
        a.is_integrated = false;
        a.vram_mb = 8_192;
        a.sys_env.on_battery = true;
        let p_batt = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let eng_batt = patch_ark_engine_ini("", &p_batt);
        assert!(eng_batt.contains("t.Streamline.Reflex.Mode=1"));
        a.sys_env.on_battery = false;
        let p_ac = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let eng_ac = patch_ark_engine_ini("", &p_ac);
        assert!(eng_ac.contains("t.Streamline.Reflex.Mode=2"));

        let sca = build_ark_scalability_ini(&p_ac);
        let expect_srao = format!("r.Lumen.ScreenProbeGather.ShortRangeAO={}", if p_ac.lumen_diffuse_ssao { 0 } else { 1 });
        let expect_ssao = format!("r.Lumen.DiffuseIndirect.SSAO={}", if p_ac.lumen_diffuse_ssao { 1 } else { 0 });
        assert!(sca.contains(&expect_srao));
        assert!(sca.contains(&expect_ssao));
        assert!(sca.contains(&format!("r.Lumen.ScreenProbeGather.IrradianceFormat={}", p_ac.lumen_irradiance_format)));

        // Malformed ARK_PHYS_BEGIN without end marker must recover on next [/Script/Engine.PhysicsSettings].
        let broken = format!(
            "[SystemSettings]\r\n\r\n[/Script/Engine.PhysicsSettings]\r\n{ARK_PHYS_BEGIN}\r\nstale=1\r\n[/Script/Engine.PhysicsSettings]\r\nCustomKeep=42\r\n"
        );
        let repaired = patch_ark_engine_ini(&broken, &p_ac);
        assert!(repaired.contains("CustomKeep=42"), "section after malformed phys marker must not be swallowed");

        // Hybrid 4-thread P-core mask stays unpinned; >=8-thread P-core mask pins cleanly.
        assert_eq!(select_ark_gameplay_affinity(true, 0x0F, false, 0, 1, 12), None);
        assert_eq!(select_ark_gameplay_affinity(true, 0xFF, false, 0, 1, 16), Some(0xFF));
        assert_eq!(select_ark_gameplay_affinity(false, 0, true, 0x0F, 1, 16), None);
        assert_eq!(select_ark_gameplay_affinity(false, 0, true, 0x3F, 1, 16), Some(0x3F));
    }

    #[test]
    fn v284_battleye_loading_burst_state_preserved() {
        assert_eq!(classify_govern_phase(0, 1, true), "battleye_loading_burst");
        assert_eq!(classify_govern_phase(0, 1, false), "battleye_protected");
        assert_eq!(classify_govern_phase(1, 0, true), "loading_burst");
        assert_eq!(classify_govern_phase(1, 0, false), "gameplay");
    }

    #[test]
    fn v290_all_ten_scalability_groups_waste_free_cvars_and_cpu_sets() {
        let a = probe_ark_host_with_options(None, None, false);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BalancedApuMid, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let eng = patch_ark_engine_ini("", &p);
        for req in [
            "r.VolumetricRenderTarget.Mode=",
            "r.VolumetricCloud.EmptySpaceSkipping=1",
            "r.VolumetricCloud.StepSizeOnZeroConservativeDensity=",
            "r.VolumetricFog.ConservativeDepth=1",
            "r.VolumetricFog.InjectShadowedLightsSeparately=0",
            "r.Shadow.Virtual.OnePassProjection=1",
            "r.Shadow.Virtual.SMRT.AdaptiveRayCount=1",
            "r.Shadow.Virtual.Cache.InvalidateUseHZB=1",
            "r.Water.SingleLayer.DepthPrepass=1",
            "r.MeshDrawCommands.ParallelPassSetup=1",
            "r.ParallelInitViews=1",
            "r.ParallelShadowsNonWholeScene=1",
            "a.URO.ForceInterpolation=1",
            "r.DepthOfFieldQuality=0",
            "r.SkyAtmosphere.FastSkyLUT=1",
        ] {
            assert!(eng.contains(req), "missing v2.9.0 CVar: {req}");
        }

        let sca = build_ark_scalability_ini(&p);
        for grp in [
            "AntiAliasingQuality",
            "GlobalIlluminationQuality",
            "ReflectionQuality",
            "ShadowQuality",
            "FoliageQuality",
            "ViewDistanceQuality",
            "EffectsQuality",
            "PostProcessQuality",
            "ShadingQuality",
            "TextureQuality",
        ] {
            for sfx in ["@0", "@1", "@2", "@3", "@Cine"] {
                let hdr = format!("[{grp}{sfx}]");
                assert!(sca.contains(&hdr), "missing Scalability section {hdr}");
            }
        }
        assert!(sca.contains("r.Streaming.LimitPoolSizeToVRAM=1"));

        // Drift audit catches missing new Scalability group.
        let dir = std::env::temp_dir().join(format!("ark_v290_drift_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        apply_ark_boost_to_dir(&dir, &p, true).expect("apply");
        assert!(!audit_ark_boost_drift(&dir, &p).drifted);
        let sca_p = dir.join("Scalability.ini");
        let sca_orig = ark_read_ini_lossy(&sca_p).expect("read sca");
        fs::write(&sca_p, sca_orig.replace("[EffectsQuality@3]", "[RemovedGroup@3]")).expect("tamper");
        assert!(audit_ark_boost_drift(&dir, &p).drifted);
        let _ = fs::remove_dir_all(&dir);

        // Soft CPU Set selection handles 4-P-core hybrid laptops AND multi-group X3D CPUs.
        let hybrid_4p_8e = vec![
            (256, 0, 0, 1, 0), (257, 0, 1, 1, 0), (258, 0, 2, 1, 0), (259, 0, 3, 1, 0),
            (260, 0, 4, 0, 0), (261, 0, 5, 0, 0), (262, 0, 6, 0, 0), (263, 0, 7, 0, 0),
        ];
        assert_eq!(
            select_preferred_cpu_set_ids(&hybrid_4p_8e, false, 0, true),
            vec![256, 257, 258, 259]
        );
        let x3d_multi_group = vec![
            (10, 0, 0, 0, 0), (11, 0, 1, 0, 0), (12, 0, 2, 0, 0), (13, 0, 3, 0, 0),
            (20, 1, 0, 0, 1), (21, 1, 1, 0, 1), (22, 1, 2, 0, 1), (23, 1, 3, 0, 1),
        ];
        assert_eq!(
            select_preferred_cpu_set_ids(&x3d_multi_group, true, 0x0F, false),
            vec![10, 11, 12, 13]
        );
    }

    #[test]
    fn v2100_monotonic_ten_group_scalability_and_sixteen_new_cvars() {
        let a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4070 SUPER".into(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 12_288,
            shared_ram_mb: 16_384,
            is_integrated: false,
            est_tflops: 35.5,
            live_vram_budget_mb: 11_776,
            tier: crate::ark_boost_core::ArkGpuTier::Tier5Flagship35Tf,
            async_compute_safe: true,
            display_w: 2560,
            display_h: 1440,
            display_hz: 165.0,
            ram_mb: 32_768,
            ..ArkHostAudit::default()
        };
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let cvars = build_ark_engine_cvars(&p);
        for key in [
            "r.RenderTargetPool.AllowMultipleAliasing",
            "r.Nanite.VSMInvalidateOnLODDelta",
            "r.ParallelPrePass",
            "r.ShaderPipelineCache.LazyLoadShadersWhenPSOCacheIsPresent",
            "r.Lumen.ScreenProbeGather.ScreenTraces.HZBTraversal.FullResDepth",
            "r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount",
            "r.LumenScene.FarField",
            "r.LumenScene.SurfaceCache.CardTexelDensityScale",
            "r.Water.SingleLayer.RefractionDownsampleFactor",
            "r.Water.SingleLayer.VSMFiltering",
            "r.SkyAtmosphere.SampleCountMax",
            "r.SkyAtmosphere.AerialPerspectiveLUT.Width",
            "r.VolumetricCloud.SampleMinCount",
            "r.VolumetricCloud.DistanceToSampleMaxCount",
            "r.Shadow.Virtual.Cache.MaxLightAgeSinceLastRequest",
            "r.Shadow.RadiusThreshold",
            "r.LightMaxDrawDistanceScale",
            "r.TSR.ShadingRejection.ExposureOffset",
        ] {
            assert!(cvars.iter().any(|(k, _)| *k == key), "missing CVar {key}");
        }

        let sca = build_ark_scalability_ini(&p);
        let grab = |sec: &str, key: &str| -> u64 {
            let mut in_sec = false;
            for line in sca.lines() {
                let t = line.trim();
                if t.starts_with('[') {
                    in_sec = t == sec;
                    continue;
                }
                if in_sec {
                    if let Some((k, v)) = t.split_once('=') {
                        if k.trim() == key {
                            return v.trim().parse::<u64>().expect("numeric");
                        }
                    }
                }
            }
            panic!("missing {key} in {sec}");
        };
        let sfxs = ["@0", "@1", "@2", "@3", "@Cine"];
        for (grp, key, ceiling) in [
            ("GlobalIlluminationQuality", "r.LumenScene.SurfaceCache.AtlasSize", p.lumen_atlas_px as u64),
            ("GlobalIlluminationQuality", "r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget", p.lumen_trace_budget as u64),
            ("ShadowQuality", "r.Shadow.Virtual.MaxPhysicalPages", p.vsm_physical_pages as u64),
            ("FoliageQuality", "r.WPO.DisableDistance", p.foliage_wpo_disable_dist as u64),
            ("AntiAliasingQuality", "r.TSR.History.SampleCount", p.tsr_sample_count as u64),
            ("TextureQuality", "r.Streaming.PoolSize", p.streaming_pool_mb as u64),
        ] {
            let vals: Vec<u64> = sfxs.iter().map(|s| grab(&format!("[{grp}{s}]"), key)).collect();
            for w in vals.windows(2) {
                assert!(w[0] <= w[1], "non-monotonic {grp}.{key}: {vals:?}");
            }
            if key == "r.LumenScene.SurfaceCache.AtlasSize" {
                assert!(vals.iter().all(|&v| v.is_power_of_two()), "AtlasSize not Po2: {vals:?}");
            } else {
                assert!(vals[0] < vals[1] && vals[1] < vals[2] && vals[2] < vals[3], "not strictly graded @0..@3 for {grp}.{key}: {vals:?}");
            }
            assert!(vals[4] <= ceiling, "@Cine exceeded ceiling {ceiling} for {grp}.{key}: {vals:?}");
            if key == "r.Shadow.Virtual.MaxPhysicalPages" {
                assert!(vals.iter().all(|&v| v % 64 == 0), "MaxPhysicalPages not 64-page aligned: {vals:?}");
            }
        }
        assert!(sca.contains(&format!("; Upscaler={}", p.upscaler.label())));
    }

    #[test]
    fn v2110_rdg_d3d12_hwrt_cvars_live_console_presets_and_vendor_parity() {
        let base_a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4060".into(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 8_192,
            shared_ram_mb: 16_384,
            est_tflops: 15.1,
            live_vram_budget_mb: 7_680,
            tier: crate::ark_boost_core::ArkGpuTier::Tier3UpperMid10Gb,
            async_compute_safe: true,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            ram_mb: 32_768,
            ..ArkHostAudit::default()
        };
        let p = solve_ark_boost_plan_for(&base_a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let cvars = build_ark_engine_cvars(&p);
        for key in [
            "r.RDG.CullPasses",
            "r.RDG.MergeRenderPasses",
            "r.RDG.ParallelSetup",
            "r.RDG.ParallelExecute",
            "D3D12.CommandListBatchingMode",
            "D3D12.AllowDiscardResources",
            "r.AllowMultiThreadedShaderCreation",
            "r.Nanite.Streaming.AsyncCompute",
            "r.Lumen.Reflections.ScreenSpaceReconstruction",
            "r.Lumen.Reflections.ScreenSpaceReconstruction.RoughnessScale",
            "r.LumenScene.SurfaceCache.CardCaptureFactor",
            "r.Lumen.ScreenProbeGather.RadianceCache.ClipmapWorldExtent",
            "r.Water.SingleLayer.TiledComposite",
            "r.VolumetricCloud.ShadowMap.SpatialFiltering",
            "r.VolumetricCloud.HighQualityAerialPerspective",
            "r.Shadow.Virtual.SMRT.MaxRayAngleFromLight",
            "r.LandscapeLODDistributionScale",
            "foliage.MinimumScreenSize",
            "r.Grass.MaxAsyncTasks",
            "fx.MaxNiagaraGPUParticlesSpawnPerFrame",
            "r.Upscale.Quality",
        ] {
            assert!(cvars.iter().any(|(k, _)| *k == key), "missing v2.11.0 CVar {key}");
        }
        // Non-flagship RTX 4060 (8 GB) must NOT emit r.Lumen.HardwareRayTracing=1
        assert!(!cvars.iter().any(|(k, _)| *k == "r.Lumen.HardwareRayTracing"));
        // Flagship RTX 5090 (32 GB, 104 TF) unlocks r.Lumen.HardwareRayTracing=1
        let mut r5090 = base_a.clone();
        r5090.gpu_name = "NVIDIA GeForce RTX 5090".into();
        r5090.vram_mb = 32_768;
        r5090.live_vram_budget_mb = 32_000;
        r5090.est_tflops = 104.0;
        r5090.tier = crate::ark_boost_core::ArkGpuTier::Tier5Flagship35Tf;
        let p5090 = solve_ark_boost_plan_for(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(build_ark_engine_cvars(&p5090).iter().any(|(k, v)| *k == "r.Lumen.HardwareRayTracing" && v == "1"));

        // Live console strips contain zero StartupOnly keys and zero SP-only keys under MP policy.
        let presets = build_ark_live_console_presets(&p);
        assert_eq!(presets.len(), 5);
        for (name, strip) in &presets {
            assert!(!strip.is_empty(), "empty preset {name}");
            assert!(!strip.contains("AtlasSize"), "StartupOnly leaked in {name}");
            assert!(!strip.contains("R11G11B10"), "StartupOnly leaked in {name}");
            assert!(!strip.contains("HardwareRayTracing"), "StartupOnly leaked in {name}");
            assert!(!strip.contains("r.fog 0"), "SP-only leaked in {name}");
            assert!(!strip.contains("grass.densityScale"), "SP-only leaked in {name}");
        }

        // Vendor parity covers NVIDIA, AMD, and Intel Arc cleanly.
        assert!(audit_vendor_driver_parity(&base_a, &p).contains("NVAPI DRS"));
        let mut amd_a = base_a.clone();
        amd_a.gpu_vendor = GpuVendor::Amd;
        amd_a.gpu_name = "AMD Radeon RX 7800 XT".into();
        assert!(audit_vendor_driver_parity(&amd_a, &p).contains("ReBAR/SAM"));
        let mut intel_a = base_a.clone();
        intel_a.gpu_vendor = GpuVendor::Intel;
        intel_a.gpu_name = "Intel(R) Arc(TM) A770".into();
        intel_a.rebar_warning = true;
        assert!(audit_vendor_driver_parity(&intel_a, &p).contains("ENABLE Resizable BAR"));
    }

    #[test]
    fn v2120_anti_stutter_cvars_scalability_parity_pdh_pid_and_ini_diff() {
        let base_a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4070 SUPER".into(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 12_288,
            shared_ram_mb: 16_384,
            est_tflops: 35.5,
            live_vram_budget_mb: 11_776,
            tier: crate::ark_boost_core::ArkGpuTier::Tier5Flagship35Tf,
            async_compute_safe: true,
            display_w: 2560,
            display_h: 1440,
            display_hz: 165.0,
            ram_mb: 32_768,
            ..ArkHostAudit::default()
        };
        let p = solve_ark_boost_plan_for(&base_a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let cvars = build_ark_engine_cvars(&p);
        for key in [
            "r.SkyLight.RealTimeReflectionCapture.TimeSlice",
            "wp.Runtime.BlockOnSlowStreaming",
            "D3D12.ResidencyManagement",
            "D3D12.AdjustTexturePoolSizeBasedOnBudget",
            "D3D12.TexturePoolOnlyAccountStreamableTexture",
            "r.Shadow.Virtual.ResolutionLodBiasDirectionalMoving",
            "r.Shadow.Virtual.ResolutionLodBiasLocalMoving",
            "r.Shadow.Virtual.MarkCoarsePagesDirectional",
            "r.Shadow.Virtual.MarkCoarsePagesLocal",
            "r.SSS.Checkerboard",
            "r.GTAO.ThicknessBlend",
            "r.TSR.Velocity.HoleFill",
            "r.OcclusionCullParallelPrimFetch",
            "r.MeshDrawCommands.UseCachedMeshDrawCommands",
            "r.Bloom.AsyncCompute",
            "r.SkyAtmosphere.TransmittanceLUT.UseSmallFormat",
            "r.VolumetricCloud.SkyAO.Filtering",
            "fx.Niagara.ForceAutoPooling",
            "fx.Niagara.Scalability.TotalConcurrentEmitterBudget",
            "r.Decal.FadeScreenSizeMult",
        ] {
            assert!(cvars.iter().any(|(k, _)| *k == key), "missing v2.12.0 CVar {key}");
        }
        // Scalability parity
        let sca = build_ark_scalability_ini(&p);
        for needle in [
            "r.TSR.Velocity.HoleFill=1",
            "r.Lumen.Reflections.ScreenSpaceReconstruction=",
            "r.Shadow.Virtual.ResolutionLodBiasDirectionalMoving=",
            "r.SkyLight.RealTimeReflectionCapture.TimeSlice=1",
            "r.SSS.Checkerboard=",
            "r.Water.SingleLayer.TiledComposite=1",
            "foliage.MinimumScreenSize=",
        ] {
            assert!(sca.contains(needle), "missing Scalability parity key {needle}");
        }
        // PDH GPU Engine PID extraction
        assert_eq!(parse_pdh_gpu_engine_pid("pid_12345_luid_0x00000000_0x00012345_phys_0_eng_0_engtype_3D"), Some(12345));
        assert_eq!(parse_pdh_gpu_engine_pid("PID_42_engtype_3d"), Some(42));
        assert_eq!(parse_pdh_gpu_engine_pid("nopid_engtype_3D"), None);

        // Read-only dry-run INI diff preview must not write or alter files
        let dir = std::env::temp_dir().join(format!("ark_v2120_diff_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let eng_p = dir.join("Engine.ini");
        fs::write(&eng_p, "[SystemSettings]\r\nr.SceneColorFormat=10\r\nr.VolumetricCloud=0\r\n").expect("write");
        let diff = preview_ark_ini_diff(&dir, &p);
        assert!(diff.contains("[Engine.ini]"));
        assert!(diff.contains("added"));
        assert!(diff.contains("stripped"));
        assert!(fs::read_to_string(&eng_p).expect("read").contains("r.SceneColorFormat=10"));
        assert!(!dir.join("Scalability.ini").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2121_d3d12_prefix_cave_preset_section_drift_and_hwrt_strip() {
        let a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 5_920,
            shared_ram_mb: 8_052,
            est_tflops: 12.1,
            live_vram_budget_mb: 5_400,
            tier: crate::ark_boost_core::ArkGpuTier::Tier2ApuMid6Gb,
            async_compute_safe: true,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            ram_mb: 16_104,
            ..ArkHostAudit::default()
        };
        let p = solve_ark_boost_plan_for(
            &a,
            ArkBoostMode::Auto,
            ArkPolicyMode::MultiplayerSafe,
            ArkUpscaler::Tsr,
        );
        // 1. D3D12.* CVars must not carry a bogus `r.` prefix.
        let cvars = build_ark_engine_cvars(&p);
        for key in [
            "D3D12.ResidencyManagement",
            "D3D12.AdjustTexturePoolSizeBasedOnBudget",
            "D3D12.TexturePoolOnlyAccountStreamableTexture",
        ] {
            assert!(cvars.iter().any(|(k, _)| *k == key), "missing {key}");
            assert!(!cvars.iter().any(|(k, _)| *k == format!("r.{key}")), "bogus r.{key} present");
        }
        // 2. Cave live preset must emit r.LumenScene.Radiosity.UpdateFactor.
        let cave_out = format_ark_live_console_presets(&p, Some("cave"));
        assert!(cave_out.contains("r.LumenScene.Radiosity.UpdateFactor"), "cave preset missing Radiosity.UpdateFactor: {cave_out}");

        // 3. Section-scoped drift check ignores key placed in another section.
        let ini_txt = "[OtherSection]\r\nr.VolumetricCloud=1\r\n[SystemSettings]\r\nr.VolumetricCloud=0\r\n";
        assert!(!has_exact_ini_line_in_section(ini_txt, "[SystemSettings]", "r.VolumetricCloud=1"));
        assert!(has_exact_ini_line_in_section(ini_txt, "[SystemSettings]", "r.VolumetricCloud=0"));

        // 4. Disabling HW RT strips stale r.Lumen.HardwareRayTracing.* lines on apply/merge.
        assert!(!p.lumen_hw_raytracing);
        let dir = std::env::temp_dir().join(format!("ark_v2121_hwrt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(
            dir.join("Engine.ini"),
            "[SystemSettings]\r\nr.Lumen.HardwareRayTracing=1\r\nr.Lumen.HardwareRayTracing.LightingMode=2\r\n",
        ).expect("write");
        let _ = apply_ark_boost_to_dir(&dir, &p, true);
        let merged = fs::read_to_string(dir.join("Engine.ini")).expect("read");
        let _ = fs::remove_dir_all(&dir);
        let has_stale_hwrt = merged.lines().any(|l| {
            let t = l.trim().to_ascii_lowercase();
            !t.starts_with(';') && (t == "r.lumen.hardwareraytracing=1" || t.starts_with("r.lumen.hardwareraytracing.lightingmode="))
        });
        assert!(!has_stale_hwrt, "stale HW RT line survived merge:\n{merged}");

        // 5. HDR10 active mode emits calibrated UE5 HDR10 output CVars.
        let mut p_hdr = p;
        p_hdr.hdr10_mode = true;
        let hdr_cvars = build_ark_engine_cvars(&p_hdr);
        assert!(hdr_cvars.iter().any(|(k, v)| *k == "r.AllowHDR" && v == "1"));
        assert!(hdr_cvars.iter().any(|(k, v)| *k == "r.HDR.EnableHDROutput" && v == "1"));
    }

    #[test]
    fn deep_audit_restore_unclosed_block_and_sanitize_console_vars() {
        // 1. patch_ark_engine_ini strips bogus/forbidden keys from [ConsoleVariables].
        let a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4070".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 12_288,
            ram_mb: 32_768,
            display_w: 2560,
            display_h: 1440,
            display_hz: 144.0,
            ..ArkHostAudit::default()
        };
        let p = solve_ark_boost_plan_for(
            &a,
            ArkBoostMode::Auto,
            ArkPolicyMode::MultiplayerSafe,
            ArkUpscaler::Tsr,
        );
        let dirty = "[ConsoleVariables]\r\nr.Fog=0\r\nr.D3D12.GCommandListBatching=1\r\nr.VolumetricCloud=1\r\n";
        let patched = patch_ark_engine_ini(dirty, &p);
        let has_bogus_cv = patched.lines().any(|l| {
            let t = l.trim().to_ascii_lowercase();
            !t.starts_with(';') && (t == "r.fog=0" || t.starts_with("r.d3d12.gcommandlistbatching="))
        });
        assert!(!has_bogus_cv, "bogus key survived [ConsoleVariables] sanitization:\n{patched}");

        // 2. restore_ark_configs removes an unclosed managed ArkBoost block without losing user lines.
        let dir = std::env::temp_dir().join(format!("ark_unclosed_restore_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(
            dir.join("Engine.ini"),
            format!("[UserSection]\r\nCustomKey=42\r\n{ARK_MANAGED_BEGIN}\r\nr.SomeManagedKey=1\r\n"),
        ).expect("write");
        let _ = restore_ark_configs(&dir, true).expect("restore");
        let after = fs::read_to_string(dir.join("Engine.ini")).expect("read");
        let _ = fs::remove_dir_all(&dir);
        assert!(after.contains("CustomKey=42"), "user line lost:\n{after}");
        assert!(!after.contains("r.SomeManagedKey=1"), "unclosed managed line survived:\n{after}");
    }

    #[test]
    fn pass2_live_vram_pct_and_8k_scalability_atlas() {
        let a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 32_768,
            live_vram_budget_mb: 31_000,
            measured_bw_gbs: Some(1_792.0),
            ram_mb: 65_536,
            is_integrated: false,
            est_tflops: 104.0,
            tier: crate::ark_boost_core::ArkGpuTier::Tier5Flagship35Tf,
            display_w: 3840,
            display_h: 2160,
            display_hz: 144.0,
            ..ArkHostAudit::default()
        };
        let (_, _, pct0) = estimate_ark_live_vram(&a, 16_384, 0, 32_768);
        assert!((pct0 - 50.0).abs() < 0.1, "expected 50.0% VRAM usage (raw=0), got {pct0}");
        let (_, _, pct64) = estimate_ark_live_vram(&a, 16_384, 64, 32_768);
        assert!((pct64 - 50.0).abs() < 0.1, "expected 50.0% VRAM usage (raw=64), got {pct64}");

        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let sca = build_ark_scalability_ini(&p);
        assert!(sca.contains("r.LumenScene.SurfaceCache.AtlasSize=8192"), "8K atlas missing:\n{sca}");
    }
}

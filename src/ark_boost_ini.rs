//! ArkBoost v2.8.4 — Crash-Safe UE 5.5 INI Patcher, BattlEye-Safe Policy Isolation,
//! Chaos Physics & Harmonic Substeps, Data-Efficiency Streaming + Net/Audio/GC Hygiene,
//! Fast-Loading IoDispatcher + Async PSO Precaching + Level-Unload GC, Batched + LCN
//! Active-Map/CurseForge Pre-Warmer, Two-Stage Overlapped Launch & Load-Burst Profiler.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 4`: `crate::ark_boost_core`, `crate::deep_hw`, `crate::deep_io`, `crate::wukong_boost_hw`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::ark_boost_core::{
    classify_ark_gpu_tier, classify_ark_roofline, discover_ark_curseforge_mod_dirs,
    estimate_ark_gpu_tflops, inspect_ue5_utoc_file, probe_ark_host, resolve_ark_saved_dir,
    solve_ark_boost_plan_for, solve_ark_boost_plan_full, supports_safe_async_compute,
    ArkBoostMode, ArkBoostPlan, ArkFrameGenMode, ArkHostAudit, ArkOptiFlowBackend, ArkPolicyMode,
    ArkStorageKind, ArkUpscaler, GpuVendor, ARK_BOOST_VERSION,
};
use crate::deep_hw::{
    bench_unbuffered_file_win32, prefetch_file_standby_win32,
    prefetch_files_standby_batched_win32, query_file_first_lcn_win32, sample_memory_stats,
};
use crate::deep_io::{write_atomic_bytes, write_atomic_str};
use crate::wukong_boost_hw::query_live_vram_pressure;

pub const ARK_MANAGED_BEGIN: &str = "; >>> ark_boost managed >>>";
pub const ARK_MANAGED_END: &str = "; <<< ark_boost managed <<<";
pub const ARK_PHYS_BEGIN: &str = "; >>> ark_boost physics managed >>>";
pub const ARK_PHYS_END: &str = "; <<< ark_boost physics managed <<<";
pub const ARK_NET_BEGIN: &str = "; >>> ark_boost net managed >>>";
pub const ARK_NET_END: &str = "; <<< ark_boost net managed <<<";

/// Cook-time / shader-permutation / crash-prone UE 5.5 keys stripped on patch.
pub const FORBIDDEN_ASA_UE55_KEYS: &[&str] = &[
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
    "r.ShaderPipelineCache.StartupMode",
    "r.ShaderPipelineCache.BackgroundBatchTime",
    "r.ShaderPipelineCache.SaveUserCache",
    "r.ShaderPipelineCache.AutoSaveTime",
    "r.Nanite.AllowTessellation",
    "r.LumenScene.Lighting.UpdateFactor",
    "D3D12.PSO.DiskCache",
    "D3D12.PSO.DriverOptimizedDiskCache",
];

#[derive(Clone, Debug, Default)]
pub struct ArkApplyReport {
    pub config_dir: String,
    pub engine_backup: bool,
    pub gus_backup: bool,
    pub scalability_backup: bool,
    pub readonly_cleared: usize,
    pub settings_written: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ArkDriftReport {
    pub files_present: usize,
    pub drifted: bool,
    pub reasons: Vec<String>,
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

/// Reads an INI file handling UTF-16 LE/BE BOM, BOM-less UTF-16 LE, UTF-8 BOM, and lossy UTF-8.
pub fn ark_read_ini_lossy(path: &Path) -> Result<String, String> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return Ok(String::from_utf16_lossy(&u16s));
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return Ok(String::from_utf16_lossy(&u16s));
    }
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Ok(String::from_utf8_lossy(&bytes[3..]).into_owned());
    }
    if bytes.len() >= 4 && bytes.len() % 2 == 0 {
        let zero_odd = bytes.iter().skip(1).step_by(2).filter(|&&b| b == 0).count();
        if zero_odd * 100 > (bytes.len() / 2) * 35 {
            let u16s: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            return Ok(String::from_utf16_lossy(&u16s));
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn is_symlink_path(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn clear_readonly_if_needed(path: &Path) -> bool {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return false;
        }
        let mut perms = meta.permissions();
        if perms.readonly() {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            return fs::set_permissions(path, perms).is_ok();
        }
    }
    false
}

/// Builds `[SystemSettings]` CVars strictly honoring `plan.policy` (BattlEye-safe vs SP Max).
pub fn build_ark_engine_cvars(p: &ArkBoostPlan) -> Vec<(&'static str, String)> {
    let async_val = if p.async_compute { "1" } else { "0" };
    let tsr_async = if p.async_compute { "3" } else { "0" };
    let r11 = if p.tsr_r11g11b10 { "1" } else { "0" };
    let mut kvs = vec![
        ("r.OneFrameThreadLag", if p.one_frame_thread_lag { "1" } else { "0" }.to_string()),
        ("r.FinishCurrentFrame", "0".to_string()),
        ("r.GTSyncType", "1".to_string()),
        ("r.D3D12.AllowAsyncCompute", async_val.to_string()),
        ("r.D3D12.UseAllowTearing", "1".to_string()),
        ("r.D3D12.EnablePSOCache", "1".to_string()),
        ("r.D3D12.PSO.DriverOptimizedDiskCache", "1".to_string()),
        ("D3D12.ZeroBufferSizeInMB", "4".to_string()),
        ("r.PSO.Precompile", "1".to_string()),
        ("r.PSOPrecaching", "1".to_string()),
        ("r.PSOPrecache.Components", "1".to_string()),
        ("r.PSOPrecache.GlobalShaders", "1".to_string()),
        ("r.PSOPrecache.Resources", "0".to_string()),
        ("r.PSOPrecache.ProxyCreationWhenPSOReady", "1".to_string()),
        ("r.PSOPrecache.ProxyCreationDelayStrategy", p.pso_precache_proxy_delay.to_string()),
        ("r.PSOPrecaching.WaitForHighPriorityRequestsOnly", if p.fast_load_priority_only { "1" } else { "0" }.to_string()),
        ("r.PSOPrecache.KeepInMemoryUntilUsed", if p.pso_keep_in_memory { "1" } else { "0" }.to_string()),
        ("r.PSOPrecache.KeepInMemoryGraphicsMaxNum", p.pso_keep_graphics_max.to_string()),
        ("r.PSOPrecache.KeepInMemoryComputeMaxNum", p.pso_keep_compute_max.to_string()),
        ("r.pso.EnableAsyncCacheConsolidation", "1".to_string()),
        ("r.CreateShadersOnLoad", "1".to_string()),
        ("r.ShaderPipelineCache.Enabled", "1".to_string()),
        ("r.ShaderPipelineCache.BatchTime", "3.0".to_string()),
        ("r.ShaderPipelineCache.PrecompileBatchTime", "5.0".to_string()),
        ("r.RDG.TransientAllocator", "1".to_string()),
        ("r.RDG.AsyncComputeBudget", if p.async_compute { "2" } else { "0" }.to_string()),
        // Memory & UMA crash-guard pools
        ("r.Streaming.LimitPoolSizeToVRAM", "1".to_string()),
        ("r.Streaming.UseFixedPoolSize", "1".to_string()),
        ("r.Streaming.PoolSize", p.streaming_pool_mb.to_string()),
        ("r.Streaming.MaxTempMemoryAllowed", p.streaming_temp_mb.to_string()),
        ("r.Streaming.DefragDynamicBounds", "1".to_string()),
        ("r.Streaming.HLODStrategy", "2".to_string()),
        ("r.Streaming.FramesForFullUpdate", p.streaming_frames_update.to_string()),
        ("r.Streaming.AmortizeCPUToGPUCopy", if p.stream_amortize_copy { "1" } else { "0" }.to_string()),
        ("r.Streaming.MaxNumTexturesToStreamPerFrame", p.stream_max_tex_per_frame.to_string()),
        ("r.Streaming.NumStaticComponentsProcessedPerFrame", p.stream_static_comp_per_frame.to_string()),
        ("r.Streaming.FullyLoadUsedTextures", "0".to_string()),
        ("r.Nanite.Streaming.StreamingPoolSize", p.nanite_pool_mb.to_string()),
        ("r.Nanite.Streaming.BandwidthLimit", format!("{:.1}", p.nanite_bw_limit_mb_s)),
        ("r.Nanite.Streaming.NumInitialRootPages", "256".to_string()),
        ("r.Nanite.AllowAsyncCompute", async_val.to_string()),
        ("r.Nanite.MaxPixelsPerEdge", format!("{:.2}", p.nanite_max_px_per_edge)),
        ("r.Nanite.Tessellation", if p.nanite_tessellation { "1" } else { "0" }.to_string()),
        ("r.VRS.Enable", if p.vrs_contrast_adaptive { "1" } else { "0" }.to_string()),
        ("r.VRS.EnableImage", if p.vrs_contrast_adaptive { "1" } else { "0" }.to_string()),
        ("r.VRS.ContrastAdaptiveShading", if p.vrs_contrast_adaptive { "1" } else { "0" }.to_string()),
        ("r.VT.PoolSizeScale", format!("{:.2}", p.vt_pool_scale)),
        ("r.VT.MaxUploadsPerFrame", p.vt_max_uploads.to_string()),
        ("r.VT.MaxTilesProducedPerFrame", p.vt_max_tiles_per_frame.to_string()),
        ("r.VT.FeedbackFactor", p.vt_feedback_factor.to_string()),
        ("r.LumenScene.SurfaceCache.MeshCardsMinSize", p.lumen_mesh_cards_min_size.to_string()),
        ("r.SkyAtmosphere.AerialPerspectiveLUT.FastApplyOnOpaque", if p.sky_aerial_fast_opaque { "1" } else { "0" }.to_string()),
        ("r.MeshDrawCommands.DynamicInstancing", if p.mesh_draw_dynamic_instancing { "1" } else { "0" }.to_string()),
        ("r.MipMapLODBias", format!("{:.3}", p.mip_lod_bias)),
        ("r.ViewTextureMipBias.Offset", format!("{:.3}", p.view_mip_bias_offset)),
        ("r.ViewTextureMipBias.Quantization", "1024".to_string()),
        ("r.MaxAnisotropy", p.max_anisotropy.to_string()),
        // Zero-stutter async loading, UE 5.5 IoDispatcher & incremental GC
        ("s.AsyncLoadingThreadEnabled", "1".to_string()),
        ("s.EventDrivenLoaderEnabled", "1".to_string()),
        ("s.AsyncLoadingUseFullTimeLimit", "1".to_string()),
        ("s.AsyncLoadingTimeLimit", "10.0".to_string()),
        ("s.PriorityAsyncLoadingExtraTime", "20.0".to_string()),
        ("s.LevelStreamingActorsUpdateTimeLimit", "10.0".to_string()),
        ("s.UnregisterComponentsTimeLimit", "5.0".to_string()),
        ("s.LevelStreamingComponentsRegistrationGranularity", p.level_stream_reg_granularity.to_string()),
        ("s.LevelStreamingComponentsUnregistrationGranularity", p.level_stream_unreg_granularity.to_string()),
        ("s.IoDispatcherBufferMemoryMB", p.io_disp_buffer_mb.to_string()),
        ("s.IoDispatcherBufferSizeKB", p.io_disp_buffer_kb.to_string()),
        ("s.IoDispatcherCacheSizeMB", p.io_disp_cache_mb.to_string()),
        ("s.IoDispatcherDecompressionWorkerCount", p.io_disp_decomp_workers.to_string()),
        ("s.IoDispatcherCanDecompressOnStarvation", if p.io_disp_decomp_on_starvation { "1" } else { "0" }.to_string()),
        ("s.IoDispatcherSortRequestsByOffset", if p.io_disp_sort_by_offset { "1" } else { "0" }.to_string()),
        ("s.ForceGCAfterLevelStreamedOut", if p.force_gc_after_stream_out { "1" } else { "0" }.to_string()),
        ("s.ContinuouslyIncrementalGCWhileLevelsPendingPurge", if p.cont_inc_gc_pending_purge { "1" } else { "0" }.to_string()),
        ("gc.TimeBetweenPurgingPendingKillObjects", "30".to_string()),
        ("gc.MultithreadedDestructionEnabled", "1".to_string()),
        ("gc.IncrementalBeginDestroyEnabled", "1".to_string()),
        ("gc.CreateGCClusters", if p.gc_clustering { "1" } else { "0" }.to_string()),
        ("gc.ActorClusteringEnabled", if p.gc_clustering { "1" } else { "0" }.to_string()),
        ("gc.BlueprintClusteringEnabled", if p.gc_clustering { "1" } else { "0" }.to_string()),
        // Occluded-mip VRAM savings, RT pool sizing, audio & network hygiene
        ("r.Streaming.HiddenPrimitiveScale", format!("{:.2}", p.stream_hidden_prim_scale)),
        ("r.RenderTargetPoolMin", p.rt_pool_min_mb.to_string()),
        ("au.streamcache.ForceBlockForLoad", "0".to_string()),
        ("au.DisableParallelSourceProcessing", "0".to_string()),
        ("au.MaxChannels", p.audio_max_channels.to_string()),
        ("net.AllowAsyncLoading", "1".to_string()),
        ("net.UseAdaptiveNetUpdateFrequency", "1".to_string()),
        ("net.DormancyEnable", "1".to_string()),
        ("r.RHICmdBypass", "0".to_string()),
        ("r.ParallelBasePass", "1".to_string()),
        ("r.ParallelShadows", "1".to_string()),
        ("r.ParallelTranslucency", "1".to_string()),
        ("r.ParallelVelocity", "1".to_string()),
        ("r.HZBOcclusion", "1".to_string()),
        // UE 5.5 TSR-Ultra (R11G11B10 cuts UMA history bandwidth by 50%)
        ("r.AntiAliasingMethod", "4".to_string()),
        ("r.TemporalAA.Upsampling", "1".to_string()),
        ("r.TSR.History.ScreenPercentage", p.tsr_history_pct.to_string()),
        ("r.TSR.History.R11G11B10", r11.to_string()),
        ("r.TSR.History.UpdateQuality", "3".to_string()),
        ("r.TSR.History.SampleCount", p.tsr_sample_count.to_string()),
        ("r.TSR.History.RejectionBias", "0.0".to_string()),
        ("r.TSR.ShadingRejection.Flickering", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering.Period", p.tsr_flicker_period.to_string()),
        ("r.TSR.ShadingRejection.Flickering.MaxLuminance", "4.0".to_string()),
        ("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate", "1".to_string()),
        ("r.TSR.ShadingRejection.TileOverscan", "3".to_string()),
        ("r.TSR.ShadingRejection.SampleCount", p.tsr_rejection_samples.to_string()),
        ("r.TSR.RejectionAntiAliasingQuality", "2".to_string()),
        ("r.TSR.Velocity.WeightClampingSampleCount", "4".to_string()),
        ("r.TSR.Velocity.Extrapolation", "1".to_string()),
        ("r.TSR.ThinGeometryDetection", "1".to_string()),
        ("r.TSR.Resurrection", "1".to_string()),
        ("r.TSR.Translucency.EnableResurrection", "1".to_string()),
        ("r.TSR.AsyncCompute", tsr_async.to_string()),
        ("r.DynamicRes.OperationMode", if p.upscaler == ArkUpscaler::Tsr { "2" } else { "0" }.to_string()),
        ("r.DynamicRes.MinScreenPercentage", p.dyn_res_min_pct.to_string()),
        ("r.DynamicRes.MaxScreenPercentage", p.dyn_res_max_pct.to_string()),
        ("r.DynamicRes.FrameTimeBudget", format!("{:.2}", p.dyn_res_budget_ms)),
        // ASA Volumetric Clouds & Fog
        ("r.VolumetricCloud", if p.volumetric_clouds { "1" } else { "0" }.to_string()),
        ("r.VolumetricCloud.ViewRaySampleMaxCount", p.cloud_ray_steps.to_string()),
        ("r.VolumetricCloud.ShadowMap", if p.cloud_shadow_map { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog", if p.volumetric_fog { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog.GridPixelSize", p.fog_grid_px.to_string()),
        ("r.VolumetricFog.GridSizeZ", p.fog_grid_z.to_string()),
        ("r.VolumetricFog.TemporalReprojection", "1".to_string()),
        ("r.VolumetricFog.HistoryWeight", "0.92".to_string()),
        // Lumen Software GI, Surface Cache, SRAO & Reflections (UE 5.5 exact divisors: higher = cheaper)
        ("r.Lumen.ScreenProbeGather.ScreenTraces", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.SpatialFilterProbes", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.TracingOctahedronResolution", p.lumen_trace_oct_res.to_string()),
        ("r.Lumen.ScreenProbeGather.AdaptiveProbeAllocationFraction", format!("{:.2}", p.lumen_adaptive_probe_frac)),
        ("r.Lumen.ScreenProbeGather.IrradianceFormat", p.lumen_irradiance_format.to_string()),
        ("r.Lumen.ScreenProbeGather.StochasticInterpolation", if p.lumen_stochastic_interp { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.MaxRoughnessToEvaluateRoughSpecular", format!("{:.2}", p.lumen_rough_spec_max_rough)),
        ("r.Lumen.TraceMeshSDFs", if p.lumen_trace_mesh_sdfs { "1" } else { "0" }.to_string()),
        ("r.Lumen.TraceMeshSDFs.TraceDistance", format!("{:.1}", p.lumen_mesh_sdf_dist_cm)),
        ("r.LumenScene.Heightfield.MaxTracingSteps", p.lumen_heightfield_steps.to_string()),
        ("r.LumenScene.DirectLighting.UpdateFactor", p.lumen_direct_lighting_update.to_string()),
        ("r.LumenScene.Radiosity.UpdateFactor", p.lumen_radiosity_update.to_string()),
        ("r.LumenScene.Radiosity.ProbeSpacing", p.lumen_radiosity_probe_spacing.to_string()),
        ("r.LumenScene.GlobalSDF.Resolution", p.lumen_global_sdf_res.to_string()),
        ("r.Lumen.TranslucencyVolume.GridPixelSize", p.lumen_translucency_grid_px.to_string()),
        ("r.Lumen.TranslucencyVolume.GridSizeZ", p.lumen_trans_grid_z.to_string()),
        ("r.Lumen.TranslucencyVolume.TraceFromVolume", if p.lumen_trans_trace_from_vol { "1" } else { "0" }.to_string()),
        ("r.Lumen.TranslucencyReflections.FrontLayer.Allow", if p.lumen_trans_front_layer { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.DownsampleFactor", p.lumen_probe_ds.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution", p.lumen_radiance_probe_res.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.GridResolution", p.lumen_rad_cache_grid_res.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumFramesToKeepCachedProbes", p.lumen_rad_cache_keep_frames.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget", p.lumen_trace_budget.to_string()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated", p.lumen_probe_accum.to_string()),
        ("r.Lumen.ScreenProbeGather.AsyncCompute", async_val.to_string()),
        ("r.Lumen.DiffuseIndirect.AsyncCompute", async_val.to_string()),
        ("r.Lumen.Reflections.ScreenTraces", "1".to_string()),
        ("r.Lumen.Reflections.DownsampleFactor", p.lumen_refl_ds.to_string()),
        ("r.Lumen.Reflections.MaxRoughnessToTrace", format!("{:.2}", p.lumen_refl_max_rough)),
        ("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage", format!("{:.2}", p.lumen_refl_foliage_max_rough)),
        ("r.Lumen.Reflections.SmoothBias", format!("{:.2}", p.lumen_refl_smooth_bias)),
        ("r.Lumen.Reflections.BilateralFilter", if p.lumen_refl_bilateral_filter { "1" } else { "0" }.to_string()),
        ("r.Lumen.Reflections.RadianceCache", "1".to_string()),
        ("r.Lumen.Reflections.Temporal", "1".to_string()),
        ("r.Lumen.Reflections.Temporal.MaxFramesAccumulated", p.lumen_refl_accum.to_string()),
        ("r.Lumen.Reflections.Temporal.DistanceThreshold", format!("{:.3}", p.lumen_refl_temporal_dist_thresh)),
        ("r.Lumen.Reflections.AsyncCompute", async_val.to_string()),
        ("r.LumenScene.SurfaceCache.AtlasSize", p.lumen_atlas_px.to_string()),
        ("r.LumenScene.SurfaceCache.CardMaxResolution", p.lumen_card_max_res.to_string()),
        ("r.LumenScene.SurfaceCache.CardCaptureRefreshFraction", format!("{:.3}", p.lumen_card_refresh)),
        ("r.LumenScene.SurfaceCache.Feedback.MinPageHits", p.lumen_surface_min_hits.to_string()),
        ("r.Lumen.ScreenProbeGather.FullResolutionJitterWidth", format!("{:.2}", p.lumen_jitter_width)),
        ("r.Lumen.ScreenProbeGather.Temporal.DistanceThreshold", format!("{:.3}", p.lumen_temporal_dist_thresh)),
        ("r.Lumen.ScreenProbeGather.TwoSidedFoliageBackfaceDiffuse", if p.lumen_foliage_backface { "1" } else { "0" }.to_string()),
        ("r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations", p.lumen_refl_screen_steps.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO", if p.lumen_diffuse_ssao { "0" } else { "1" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.BentNormal", if p.lumen_srao_bent_normal { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.DownsampleFactor", p.lumen_srao_downsample.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.Temporal", if p.lumen_srao_temporal { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength", format!("{:.2}", p.lumen_srao_foliage_strength)),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.MaxMultibounceAlbedo", format!("{:.2}", p.lumen_srao_max_multibounce_albedo)),
        ("r.Lumen.DiffuseIndirect.SSAO", if p.lumen_diffuse_ssao { "1" } else { "0" }.to_string()),
        ("r.SSR.Quality", "0".to_string()),
        // Virtual Shadow Maps (page-pool guard)
        ("r.Shadow.Virtual.MaxPhysicalPages", p.vsm_physical_pages.to_string()),
        ("r.Shadow.Virtual.Cache.StaticSeparate", "1".to_string()),
        ("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages", "0".to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasLocal", format!("{:.2}", p.vsm_lod_bias_local)),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", p.vsm_smrt_rays.to_string()),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayLocal", p.vsm_samples_local.to_string()),
        // Foliage WPO, VSM WPO clipmap caching, full-res micro-detail & post-processing hygiene
        ("r.WPO.DisableDistance", p.foliage_wpo_disable_dist.to_string()),
        ("r.Shadow.Virtual.Clipmap.WPODisableDistance", "1".to_string()),
        ("r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias", p.vsm_wpo_disable_lod_bias.to_string()),
        ("foliage.LODDistanceScale", format!("{:.2}", p.foliage_lod_scale)),
        ("r.ViewDistanceScale", format!("{:.2}", p.view_distance_scale)),
        ("r.Water.SingleLayer.Reflection", if p.water_single_layer_refl { "1" } else { "0" }.to_string()),
        ("r.ContactShadows", "1".to_string()),
        ("r.AmbientOcclusion.Method", "1".to_string()),
        ("r.GTAO.UseNormals", "1".to_string()),
        ("r.GTAO.SpatialFilter", "1".to_string()),
        ("r.GTAO.Downsample", p.gtao_downsample.to_string()),
        ("r.SubsurfaceScattering", "1".to_string()),
        ("r.SSS.HalfRes", if p.sss_half_res { "1" } else { "0" }.to_string()),
        ("r.MotionBlurQuality", "0".to_string()),
        ("r.SceneColorFringeQuality", "0".to_string()),
        ("r.LensFlareQuality", "0".to_string()),
        ("r.Tonemapper.GrainQuantization", "1".to_string()),
        ("r.Tonemapper.Sharpen", format!("{:.2}", p.tonemap_sharpen)),
        ("fx.Niagara.AllowComputeShaders", "1".to_string()),
        ("a.URO.Enable", "1".to_string()),
        // BattlEye-safe client-side UE 5.5 Chaos Physics & parallel animation/blend hygiene
        ("p.Chaos.Collision.UseManifolds", if p.chaos_use_manifolds { "1" } else { "0" }.to_string()),
        ("p.Chaos.Collision.EnableReuse", "1".to_string()),
        ("p.Chaos.EnableAsyncInitBody", "1".to_string()),
        ("p.Chaos.Solver.SleepEnabled", if p.chaos_sleep_enabled { "1" } else { "0" }.to_string()),
        ("p.Chaos.Solver.Iterations", p.chaos_solver_iterations.to_string()),
        ("p.Chaos.Solver.PushOutIterations", p.chaos_pushout_iterations.to_string()),
        ("p.ChaosCloth.ParallelSimulation", if p.chaos_cloth_parallel { "1" } else { "0" }.to_string()),
        ("p.Chaos.GC.MaxActiveClusters", p.chaos_debris_budget.to_string()),
        ("a.ParallelAnimEvaluation", if p.chaos_parallel_anim_blend { "1" } else { "0" }.to_string()),
        ("a.ParallelAnimUpdate", if p.chaos_parallel_anim_blend { "1" } else { "0" }.to_string()),
        ("a.ParallelBlendPhysics", if p.chaos_parallel_anim_blend { "1" } else { "0" }.to_string()),
    ];

    if p.use_reflex && p.vendor == GpuVendor::Nvidia {
        kvs.push(("t.Streamline.Reflex.Enable", "1".to_string()));
        kvs.push(("t.Streamline.Reflex.Mode", if p.reflex_boost { "2" } else { "1" }.to_string()));
    }

    // Strict policy boundary: ONLY SinglePlayerMax emits aggressive visibility/GI culling & async physics CVars!
    if p.policy == ArkPolicyMode::SinglePlayerMax {
        kvs.push(("p.Chaos.Solver.AsyncInterpolationMultiplier", "1.0".to_string()));
        kvs.push(("p.AsyncSceneEnabled", "1".to_string()));
        kvs.push(("r.DynamicGlobalIlluminationMethod", p.lumen_gi_method.to_string()));
        if p.sp_disable_base_fog {
            kvs.push(("r.fog", "0".to_string()));
        }
        if p.sp_grass_density_scale < 0.99 {
            kvs.push(("grass.densityScale", format!("{:.2}", p.sp_grass_density_scale)));
            kvs.push(("grass.sizeScale", format!("{:.2}", p.sp_grass_size_scale)));
        }
    }
    kvs
}

fn is_forbidden_or_conflicting_key(key: &str, plan: &ArkBoostPlan) -> bool {
    let kl = key.to_ascii_lowercase();
    FORBIDDEN_ASA_UE55_KEYS.iter().any(|f| f.eq_ignore_ascii_case(key))
        || kl.starts_with("r.ngx.dlss.")
        || kl == "r.streamline.dlssg.enable"
        || kl == "r.streamline.reflex.mode"
        || kl == "r.tsr.history.grandreprojection"
        || kl == "r.tsr.thingeometrydetection.shadingrate"
        || kl == "r.lumen.reflections.screentraces.maxsteps"
        || kl == "r.lumenscene.lighting.updatefactor"
        || kl.starts_with("r.nrd.")
        || kl.starts_with("r.raytracing.")
        || (!plan.use_reflex
            && matches!(kl.as_str(), "t.streamline.reflex.enable" | "t.streamline.reflex.mode"))
        || (plan.policy == ArkPolicyMode::MultiplayerSafe
            && matches!(
                kl.as_str(),
                "r.fog"
                    | "grass.densityscale"
                    | "grass.sizescale"
                    | "r.dynamicglobalilluminationmethod"
                    | "p.asyncsceneenabled"
                    | "p.chaos.solver.asyncinterpolationmultiplier"
            ))
}

/// Patches ASA `Engine.ini` inside `[SystemSettings]` (plus isolated SP-only `[/Script/Engine.PhysicsSettings]`
/// substepping block), stripping BOM, forbidden & conflicting keys.
pub fn patch_ark_engine_ini(src: &str, plan: &ArkBoostPlan) -> String {
    let clean_src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let settings = build_ark_engine_cvars(plan);
    let sp_substep = plan.policy == ArkPolicyMode::SinglePlayerMax;
    let mut out: Vec<String> = Vec::new();
    let mut in_sys = false;
    let mut in_phys = false;
    let mut in_net = false;
    let mut saw_sys = false;
    let mut saw_phys = false;
    let mut saw_net = false;
    let mut in_managed = false;
    let mut in_phys_managed = false;
    let mut in_net_managed = false;
    let mut written = false;
    let mut written_phys = false;
    let mut written_net = false;

    let push_managed = |dst: &mut Vec<String>| {
        dst.push(ARK_MANAGED_BEGIN.to_string());
        for (k, v) in &settings {
            dst.push(format!("{k}={v}"));
        }
        dst.push(ARK_MANAGED_END.to_string());
    };
    let push_phys_managed = |dst: &mut Vec<String>| {
        dst.push(ARK_PHYS_BEGIN.to_string());
        dst.push("bSubstepping=True".to_string());
        dst.push(format!("MaxSubstepDeltaTime={:.6}", plan.phys_max_substep_dt));
        dst.push(format!("MaxSubsteps={}", plan.phys_substeps));
        dst.push(ARK_PHYS_END.to_string());
    };
    let push_net_managed = |dst: &mut Vec<String>| {
        dst.push(ARK_NET_BEGIN.to_string());
        dst.push(format!("MaxClientRate={}", plan.net_max_client_rate));
        dst.push(format!("MaxInternetClientRate={}", plan.net_max_client_rate));
        dst.push(ARK_NET_END.to_string());
    };

    for raw in clean_src.replace("\r\n", "\n").lines() {
        let tr = raw.trim();
        if tr == ARK_MANAGED_BEGIN {
            in_managed = true;
            continue;
        }
        if tr == ARK_MANAGED_END {
            in_managed = false;
            continue;
        }
        if tr == ARK_PHYS_BEGIN {
            in_phys_managed = true;
            continue;
        }
        if tr == ARK_PHYS_END {
            in_phys_managed = false;
            continue;
        }
        if tr == ARK_NET_BEGIN {
            in_net_managed = true;
            continue;
        }
        if tr == ARK_NET_END {
            in_net_managed = false;
            continue;
        }
        if in_managed || in_phys_managed || in_net_managed {
            if tr.starts_with('[') && tr.ends_with(']') {
                // Guard against user-deleted end markers so subsequent sections are never swallowed.
                in_managed = false;
                in_phys_managed = false;
                in_net_managed = false;
            } else {
                continue;
            }
        }
        if tr.starts_with('[') && tr.ends_with(']') {
            if in_sys && !written {
                while out.last().map(|l| l.is_empty()).unwrap_or(false) {
                    out.pop();
                }
                push_managed(&mut out);
                out.push(String::new());
                written = true;
            }
            if in_phys && sp_substep && !written_phys {
                while out.last().map(|l| l.is_empty()).unwrap_or(false) {
                    out.pop();
                }
                push_phys_managed(&mut out);
                out.push(String::new());
                written_phys = true;
            }
            if in_net && !written_net {
                while out.last().map(|l| l.is_empty()).unwrap_or(false) {
                    out.pop();
                }
                push_net_managed(&mut out);
                out.push(String::new());
                written_net = true;
            }
            in_sys = tr.eq_ignore_ascii_case("[SystemSettings]");
            in_phys = tr.eq_ignore_ascii_case("[/Script/Engine.PhysicsSettings]");
            in_net = tr.eq_ignore_ascii_case("[/Script/OnlineSubsystemUtils.IpNetDriver]");
            if in_sys {
                saw_sys = true;
            }
            if in_phys {
                saw_phys = true;
            }
            if in_net {
                saw_net = true;
            }
            out.push(raw.to_string());
            continue;
        }
        if in_sys {
            if let Some((k, _)) = tr.split_once('=') {
                let key = k.trim();
                if is_forbidden_or_conflicting_key(key, plan)
                    || settings.iter().any(|(sk, _)| sk.eq_ignore_ascii_case(key))
                {
                    continue;
                }
            }
        }
        if in_phys && sp_substep {
            if let Some((k, _)) = tr.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if matches!(kl.as_str(), "bsubstepping" | "maxsubstepdeltatime" | "maxsubsteps") {
                    continue;
                }
            }
        }
        if in_net {
            if let Some((k, _)) = tr.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if matches!(kl.as_str(), "maxclientrate" | "maxinternetclientrate") {
                    continue;
                }
            }
        }
        out.push(raw.to_string());
    }
    if in_sys && !written {
        while out.last().map(|l| l.is_empty()).unwrap_or(false) {
            out.pop();
        }
        push_managed(&mut out);
    } else if !saw_sys {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
            out.push(String::new());
        }
        out.push("[SystemSettings]".to_string());
        push_managed(&mut out);
    }
    if in_net && !written_net {
        while out.last().map(|l| l.is_empty()).unwrap_or(false) {
            out.pop();
        }
        push_net_managed(&mut out);
    } else if !saw_net {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
            out.push(String::new());
        }
        out.push("[/Script/OnlineSubsystemUtils.IpNetDriver]".to_string());
        push_net_managed(&mut out);
    }
    if sp_substep {
        if in_phys && !written_phys {
            while out.last().map(|l| l.is_empty()).unwrap_or(false) {
                out.pop();
            }
            push_phys_managed(&mut out);
        } else if !saw_phys {
            if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
                out.push(String::new());
            }
            out.push("[/Script/Engine.PhysicsSettings]".to_string());
            push_phys_managed(&mut out);
        }
    }
    let mut s = out.join("\r\n");
    s.push_str("\r\n");
    s
}

/// Patches ASA `GameUserSettings.ini` (`ShooterGameUserSettings` + `[ScalabilityGroups]`)
/// while preserving all unrelated server, mod, input, and profile lines.
pub fn patch_ark_game_user_settings(src: &str, plan: &ArkBoostPlan) -> String {
    let clean_src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let shooter_updates: Vec<(&'static str, String)> = vec![
        ("ResolutionSizeX", plan.disp_w.to_string()),
        ("ResolutionSizeY", plan.disp_h.to_string()),
        ("LastUserConfirmedResolutionSizeX", plan.disp_w.to_string()),
        ("LastUserConfirmedResolutionSizeY", plan.disp_h.to_string()),
        ("FrameRateLimit", format!("{:.6}", plan.fps_cap as f64)),
        ("bUseDynamicResolution", if plan.upscaler == ArkUpscaler::Tsr { "True" } else { "False" }.to_string()),
        ("bDisableVolumetricClouds", if plan.volumetric_clouds { "False" } else { "True" }.to_string()),
        ("bDisableVolumetricFog", if plan.volumetric_fog { "False" } else { "True" }.to_string()),
        ("bEnableFoliageInteraction", if plan.foliage_interaction { "True" } else { "False" }.to_string()),
        ("bEnableFluidInteraction", if plan.fluid_interaction { "True" } else { "False" }.to_string()),
        ("FoliageInteractionDistance", if plan.foliage_interaction { "1.000000" } else { "0.500000" }.to_string()),
        ("FoliageInteractionDistanceLimit", if plan.foliage_interaction { "2.500000" } else { "1.000000" }.to_string()),
        ("FoliageInteractionQuantityLimit", if plan.foliage_interaction { "2.000000" } else { "0.500000" }.to_string()),
        ("bUseVSync", if plan.use_vsync { "True" } else { "False" }.to_string()),
        ("FullscreenMode", "1".to_string()),
    ];
    let sg_updates: Vec<(&'static str, String)> = vec![
        ("sg.ResolutionQuality", format!("{:.6}", plan.scale_pct as f64)),
        ("sg.ViewDistanceQuality", plan.sg_view_distance.to_string()),
        ("sg.AntiAliasingQuality", plan.sg_aa.to_string()),
        ("sg.ShadowQuality", plan.sg_shadow.to_string()),
        ("sg.GlobalIlluminationQuality", plan.sg_gi.to_string()),
        ("sg.ReflectionQuality", plan.sg_reflection.to_string()),
        ("sg.PostProcessQuality", plan.sg_postprocess.to_string()),
        ("sg.TextureQuality", plan.sg_texture.to_string()),
        ("sg.EffectsQuality", plan.sg_effects.to_string()),
        ("sg.FoliageQuality", plan.sg_foliage.to_string()),
        ("sg.ShadingQuality", plan.sg_shading.to_string()),
    ];

    const SEC_SHOOTER: &str = "[/Script/ShooterGame.ShooterGameUserSettings]";
    const SEC_SG: &str = "[ScalabilityGroups]";

    let mut out: Vec<String> = Vec::new();
    let mut cur_sec = 0u8; // 0 = other, 1 = shooter, 2 = sg
    let mut saw_shooter = false;
    let mut saw_sg = false;
    let mut wrote_shooter = false;
    let mut wrote_sg = false;
    let mut seen_shooter: HashSet<String> = HashSet::new();
    let mut seen_sg: HashSet<String> = HashSet::new();

    let flush_missing = |dst: &mut Vec<String>, sec: u8, seen: &HashSet<String>| {
        let updates = if sec == 1 { &shooter_updates } else { &sg_updates };
        for (k, v) in updates {
            if !seen.contains(&k.to_ascii_lowercase()) {
                dst.push(format!("{k}={v}"));
            }
        }
    };

    for raw in clean_src.replace("\r\n", "\n").lines() {
        let tr = raw.trim();
        if tr.starts_with('[') && tr.ends_with(']') {
            if cur_sec == 1 && !wrote_shooter {
                flush_missing(&mut out, 1, &seen_shooter);
                wrote_shooter = true;
            } else if cur_sec == 2 && !wrote_sg {
                flush_missing(&mut out, 2, &seen_sg);
                wrote_sg = true;
            }
            if tr.eq_ignore_ascii_case(SEC_SHOOTER) {
                cur_sec = 1;
                saw_shooter = true;
            } else if tr.eq_ignore_ascii_case(SEC_SG) {
                cur_sec = 2;
                saw_sg = true;
            } else {
                cur_sec = 0;
            }
            out.push(raw.to_string());
            continue;
        }
        if (cur_sec == 1 || cur_sec == 2) && !tr.starts_with(';') {
            if let Some((k, _)) = tr.split_once('=') {
                let key = k.trim();
                let updates = if cur_sec == 1 { &shooter_updates } else { &sg_updates };
                if let Some((canon_k, val)) = updates.iter().find(|(uk, _)| uk.eq_ignore_ascii_case(key)) {
                    let seen = if cur_sec == 1 { &mut seen_shooter } else { &mut seen_sg };
                    if seen.insert(canon_k.to_ascii_lowercase()) {
                        out.push(format!("{canon_k}={val}"));
                    }
                    continue;
                }
            }
        }
        out.push(raw.to_string());
    }
    if cur_sec == 1 && !wrote_shooter {
        flush_missing(&mut out, 1, &seen_shooter);
    } else if cur_sec == 2 && !wrote_sg {
        flush_missing(&mut out, 2, &seen_sg);
    }
    if !saw_shooter {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
            out.push(String::new());
        }
        out.push(SEC_SHOOTER.to_string());
        flush_missing(&mut out, 1, &seen_shooter);
    }
    if !saw_sg {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
            out.push(String::new());
        }
        out.push(SEC_SG.to_string());
        flush_missing(&mut out, 2, &seen_sg);
    }
    let mut s = out.join("\r\n");
    s.push_str("\r\n");
    s
}

/// Builds complete all-tier (`@0..@Cine`) ASA `Scalability.ini` covering TSR, Lumen, VSM & Foliage.
pub fn build_ark_scalability_ini(p: &ArkBoostPlan) -> String {
    let async_val = if p.async_compute { "1" } else { "0" };
    let tsr_async = if p.async_compute { "3" } else { "0" };
    let r11 = if p.tsr_r11g11b10 { "1" } else { "0" };
    let mut lines: Vec<String> = Vec::new();
    let mut add = |l: &str| lines.push(l.to_string());

    add(ARK_MANAGED_BEGIN);
    for suffix in ["@0", "@1", "@2", "@3", "@Cine"] {
        add(&format!("[AntiAliasingQuality{suffix}]"));
        add("r.AntiAliasingMethod=4");
        add("r.TemporalAA.Upsampling=1");
        add(&format!("r.TSR.History.ScreenPercentage={}", p.tsr_history_pct));
        add(&format!("r.TSR.History.R11G11B10={r11}"));
        add("r.TSR.History.UpdateQuality=3");
        add(&format!("r.ViewTextureMipBias.Offset={:.3}", p.view_mip_bias_offset));
        add(&format!("r.TSR.History.SampleCount={}", p.tsr_sample_count));
        add("r.TSR.ShadingRejection.Flickering=1");
        add(&format!("r.TSR.ShadingRejection.Flickering.Period={}", p.tsr_flicker_period));
        add("r.TSR.ThinGeometryDetection=1");
        add("r.TSR.Resurrection=1");
        add(&format!("r.TSR.AsyncCompute={tsr_async}"));
        add("");
    }
    for (suffix, ds_mul, atlas_div) in [("@0", 2u32, 2u32), ("@1", 1, 1), ("@2", 1, 1), ("@3", 1, 1), ("@Cine", 1, 1)] {
        add(&format!("[GlobalIlluminationQuality{suffix}]"));
        add(&format!("r.Lumen.ScreenProbeGather.DownsampleFactor={}", (p.lumen_probe_ds * ds_mul).min(32)));
        add(&format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={}", p.lumen_trace_oct_res));
        add(&format!("r.Lumen.ScreenProbeGather.AdaptiveProbeAllocationFraction={:.2}", p.lumen_adaptive_probe_frac));
        add(&format!("r.Lumen.TraceMeshSDFs={}", u8::from(p.lumen_trace_mesh_sdfs)));
        add(&format!("r.LumenScene.Heightfield.MaxTracingSteps={}", p.lumen_heightfield_steps));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution={}", p.lumen_radiance_probe_res));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.GridResolution={}", p.lumen_rad_cache_grid_res));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget={}", p.lumen_trace_budget));
        add(&format!("r.LumenScene.SurfaceCache.AtlasSize={}", (p.lumen_atlas_px / atlas_div).max(1024)));
        add(&format!("r.LumenScene.SurfaceCache.CardMaxResolution={}", p.lumen_card_max_res));
        add(&format!("r.LumenScene.DirectLighting.UpdateFactor={}", p.lumen_direct_lighting_update));
        add(&format!("r.LumenScene.Radiosity.UpdateFactor={}", p.lumen_radiosity_update));
        add(&format!("r.LumenScene.Radiosity.ProbeSpacing={}", p.lumen_radiosity_probe_spacing));
        add(&format!("r.LumenScene.GlobalSDF.Resolution={}", p.lumen_global_sdf_res));
        add(&format!("r.Lumen.ScreenProbeGather.StochasticInterpolation={}", u8::from(p.lumen_stochastic_interp)));
        add(&format!("r.Lumen.ScreenProbeGather.IrradianceFormat={}", p.lumen_irradiance_format));
        add(&format!("r.Lumen.ScreenProbeGather.ShortRangeAO={}", if p.lumen_diffuse_ssao { 0 } else { 1 }));
        add(&format!("r.Lumen.DiffuseIndirect.SSAO={}", if p.lumen_diffuse_ssao { 1 } else { 0 }));
        add(&format!("r.Lumen.ScreenProbeGather.ShortRangeAO.BentNormal={}", u8::from(p.lumen_srao_bent_normal)));
        add(&format!("r.Lumen.ScreenProbeGather.ShortRangeAO.DownsampleFactor={}", p.lumen_srao_downsample));
        add(&format!("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength={:.2}", p.lumen_srao_foliage_strength));
        add(&format!("r.Lumen.ScreenProbeGather.AsyncCompute={async_val}"));
        add("");
        add(&format!("[ReflectionQuality{suffix}]"));
        add(&format!("r.Lumen.Reflections.DownsampleFactor={}", p.lumen_refl_ds));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTrace={:.2}", p.lumen_refl_max_rough));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage={:.2}", p.lumen_refl_foliage_max_rough));
        add(&format!("r.Lumen.Reflections.SmoothBias={:.2}", p.lumen_refl_smooth_bias));
        add(&format!("r.Lumen.Reflections.BilateralFilter={}", u8::from(p.lumen_refl_bilateral_filter)));
        add(&format!("r.Lumen.Reflections.Temporal.DistanceThreshold={:.3}", p.lumen_refl_temporal_dist_thresh));
        add(&format!("r.Lumen.TranslucencyReflections.FrontLayer.Allow={}", u8::from(p.lumen_trans_front_layer)));
        add("");
        add(&format!("[ShadowQuality{suffix}]"));
        add(&format!("r.Shadow.Virtual.MaxPhysicalPages={}", p.vsm_physical_pages));
        add("r.Shadow.Virtual.Cache.StaticSeparate=1");
        add(&format!("r.Shadow.Virtual.ResolutionLodBiasLocal={:.2}", p.vsm_lod_bias_local));
        add(&format!("r.Shadow.Virtual.SMRT.RayCountDirectional={}", p.vsm_smrt_rays));
        add("");
        add(&format!("[FoliageQuality{suffix}]"));
        add(&format!("r.WPO.DisableDistance={}", p.foliage_wpo_disable_dist));
        add("r.Shadow.Virtual.Clipmap.WPODisableDistance=1");
        add(&format!("r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias={}", p.vsm_wpo_disable_lod_bias));
        add(&format!("foliage.LODDistanceScale={:.2}", p.foliage_lod_scale));
        add("");
    }
    add(ARK_MANAGED_END);
    let mut s = lines.join("\r\n");
    s.push_str("\r\n");
    s
}

#[cfg(windows)]
mod win_rt {
    use std::ffi::c_void;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE: isize = -1;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
    const PROCESS_POWER_THROTTLING_INFO_CLASS: u32 = 4;
    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
    const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    struct ProcessPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    #[repr(C)]
    struct FileTime {
        dw_low: u32,
        dw_high: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }

    static LAST_IO_SAMPLES: std::sync::Mutex<Vec<(u32, u64, std::time::Instant)>> =
        std::sync::Mutex::new(Vec::new());

    fn record_and_compute_io_mb_s(pid: u32, read_bytes: u64) -> f64 {
        let now_i = std::time::Instant::now();
        let mut io_mb_s = 0.0f64;
        if let Ok(mut g) = LAST_IO_SAMPLES.lock() {
            if let Some(slot) = g.iter_mut().find(|(p, _, _)| *p == pid) {
                let dt = now_i.duration_since(slot.2).as_secs_f64();
                if dt >= 0.05 && read_bytes >= slot.1 {
                    io_mb_s = ((read_bytes - slot.1) as f64 / (1024.0 * 1024.0)) / dt;
                }
                slot.1 = read_bytes;
                slot.2 = now_i;
            } else {
                if g.len() >= 16 {
                    g.remove(0);
                }
                g.push((pid, read_bytes, now_i));
            }
        }
        io_mb_s
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        #[allow(clashing_extern_declarations)]
        fn Process32FirstW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        #[allow(clashing_extern_declarations)]
        fn Process32NextW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn SetPriorityClass(proc_h: *mut c_void, cls: u32) -> i32;
        fn GetProcessAffinityMask(proc_h: *mut c_void, proc_mask: *mut usize, sys_mask: *mut usize) -> i32;
        fn SetProcessAffinityMask(proc_h: *mut c_void, mask: usize) -> i32;
        fn SetProcessInformation(proc_h: *mut c_void, cls: u32, info: *const c_void, sz: u32) -> i32;
        #[allow(clashing_extern_declarations)]
        fn GetProcessTimes(
            proc_h: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetProcessIoCounters(proc_h: *mut c_void, io: *mut IoCounters) -> i32;
        fn GetSystemTimeAsFileTime(ft: *mut FileTime);
        fn GetLastError() -> u32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }

    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(ms: u32) -> u32;
        fn timeEndPeriod(ms: u32) -> u32;
    }

    pub struct RaiiTimer1ms(bool);
    impl RaiiTimer1ms {
        pub fn acquire() -> Self {
            // SAFETY: balanced winmm period request released on Drop.
            let ok = unsafe { timeBeginPeriod(1) == 0 };
            Self(ok)
        }
    }
    impl Drop for RaiiTimer1ms {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: matches successful timeBeginPeriod(1).
                unsafe {
                    let _ = timeEndPeriod(1);
                }
            }
        }
    }

    pub fn find_ark_pids() -> Vec<u32> {
        let mut pids = Vec::new();
        // SAFETY: valid Toolhelp32 snapshot handle closed before return.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap as isize == INVALID_HANDLE {
                return pids;
            }
            let mut pe: ProcessEntry32W = std::mem::zeroed();
            pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let end = pe.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(260);
                    let name = String::from_utf16_lossy(&pe.sz_exe_file[..end]);
                    if name.eq_ignore_ascii_case("ArkAscended.exe") {
                        pids.push(pe.th32_process_id);
                    }
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }
        pids
    }

    /// Returns `(applied_ok, is_loading_burst, access_denied, io_mb_s)`.
    /// Processes younger than 45s OR reading >= 20 MB/s (map/server transition) run unpinned on all
    /// cores at `HIGH_PRIORITY_CLASS`; steady-state gameplay restores `gameplay_affinity` & `ABOVE_NORMAL`.
    pub fn apply_ark_process_policy(
        pid: u32,
        boost_mode: u8,
        gameplay_affinity: Option<usize>,
        allow_affinity: bool,
    ) -> (bool, bool, bool, f64) {
        // SAFETY: opens target process with limited query + set-info only; closes handle cleanly.
        unsafe {
            let h = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                let access_denied = GetLastError() == 5;
                if access_denied {
                    let hq = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                    if !hq.is_null() {
                        let mut c_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut e_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut k_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut u_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut now_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut uptime_secs = 999u64;
                        if GetProcessTimes(hq, &mut c_ft, &mut e_ft, &mut k_ft, &mut u_ft) != 0 {
                            GetSystemTimeAsFileTime(&mut now_ft);
                            let created = ((c_ft.dw_high as u64) << 32) | (c_ft.dw_low as u64);
                            let now = ((now_ft.dw_high as u64) << 32) | (now_ft.dw_low as u64);
                            uptime_secs = now.saturating_sub(created) / 10_000_000;
                        }
                        let mut io = IoCounters {
                            read_ops: 0, write_ops: 0, other_ops: 0,
                            read_bytes: 0, write_bytes: 0, other_bytes: 0,
                        };
                        let mut io_mb_s = 0.0f64;
                        if GetProcessIoCounters(hq, &mut io) != 0 {
                            io_mb_s = record_and_compute_io_mb_s(pid, io.read_bytes);
                        }
                        let loading_burst = uptime_secs < 45 || io_mb_s >= 20.0;
                        let _ = CloseHandle(hq);
                        return (false, loading_burst, true, io_mb_s);
                    }
                }
                return (false, false, access_denied, 0.0);
            }
            let mut c_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut e_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut k_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut u_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut now_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut uptime_secs = 999u64;
            if GetProcessTimes(h, &mut c_ft, &mut e_ft, &mut k_ft, &mut u_ft) != 0 {
                GetSystemTimeAsFileTime(&mut now_ft);
                let created = ((c_ft.dw_high as u64) << 32) | (c_ft.dw_low as u64);
                let now = ((now_ft.dw_high as u64) << 32) | (now_ft.dw_low as u64);
                uptime_secs = now.saturating_sub(created) / 10_000_000;
            }
            let mut io = IoCounters {
                read_ops: 0, write_ops: 0, other_ops: 0,
                read_bytes: 0, write_bytes: 0, other_bytes: 0,
            };
            let mut io_mb_s = 0.0f64;
            if GetProcessIoCounters(h, &mut io) != 0 {
                io_mb_s = record_and_compute_io_mb_s(pid, io.read_bytes);
            }
            let loading_burst = uptime_secs < 45 || io_mb_s >= 20.0;
            let prio = if loading_burst {
                HIGH_PRIORITY_CLASS
            } else {
                match boost_mode {
                    2 => HIGH_PRIORITY_CLASS,
                    1 => ABOVE_NORMAL_PRIORITY_CLASS,
                    _ => NORMAL_PRIORITY_CLASS,
                }
            };
            let ok_prio = SetPriorityClass(h, prio) != 0;
            let pts = ProcessPowerThrottlingState {
                version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                state_mask: 0, // disable EcoQoS throttling while game is active
            };
            let _ = SetProcessInformation(
                h,
                PROCESS_POWER_THROTTLING_INFO_CLASS,
                (&pts as *const ProcessPowerThrottlingState).cast(),
                std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            );
            if allow_affinity {
                if loading_burst {
                    let mut pm = 0usize;
                    let mut sm = 0usize;
                    if GetProcessAffinityMask(h, &mut pm, &mut sm) != 0 && pm != 0 && sm != 0 && pm != sm {
                        let _ = SetProcessAffinityMask(h, sm);
                    }
                } else if let Some(mask) = gameplay_affinity {
                    if mask != 0 {
                        let _ = SetProcessAffinityMask(h, mask);
                    }
                }
            }
            let _ = CloseHandle(h);
            (ok_prio, loading_burst, false, io_mb_s)
        }
    }

    pub fn sample_ark_io_mb_s(pid: u32) -> f64 {
        // SAFETY: limited-info query only; closes handle before return.
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return 0.0;
            }
            let mut io = IoCounters {
                read_ops: 0, write_ops: 0, other_ops: 0,
                read_bytes: 0, write_bytes: 0, other_bytes: 0,
            };
            let mut io_mb_s = 0.0f64;
            if GetProcessIoCounters(h, &mut io) != 0 {
                io_mb_s = record_and_compute_io_mb_s(pid, io.read_bytes);
            }
            let _ = CloseHandle(h);
            io_mb_s
        }
    }
}

#[cfg(not(windows))]
mod win_rt {
    pub struct RaiiTimer1ms;
    impl RaiiTimer1ms {
        pub fn acquire() -> Self {
            Self
        }
    }
    pub fn find_ark_pids() -> Vec<u32> {
        Vec::new()
    }
    pub fn apply_ark_process_policy(
        _pid: u32,
        _boost_mode: u8,
        _affinity: Option<usize>,
        _allow_affinity: bool,
    ) -> (bool, bool, bool, f64) {
        (false, false, false, 0.0)
    }
    pub fn sample_ark_io_mb_s(_pid: u32) -> f64 {
        0.0
    }
}

pub fn is_ark_running() -> bool {
    !win_rt::find_ark_pids().is_empty()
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
        + usize::from(plan.policy == ArkPolicyMode::SinglePlayerMax) * 3;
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

fn has_exact_ini_line(txt: &str, expect: &str) -> bool {
    txt.lines().any(|l| l.trim().eq_ignore_ascii_case(expect))
}

fn has_active_ini_prefix(txt: &str, prefix_lc: &str) -> bool {
    txt.lines().any(|l| {
        let t = l.trim();
        !t.starts_with(';') && t.to_ascii_lowercase().starts_with(prefix_lc)
    })
}

fn has_active_ini_key_ci(txt: &str, key_lc: &str) -> bool {
    txt.lines().any(|l| {
        let t = l.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with('[') {
            return false;
        }
        t.split_once('=')
            .map(|(k, _)| k.trim().eq_ignore_ascii_case(key_lc))
            .unwrap_or(false)
    })
}

fn has_active_ini_kv_ci(txt: &str, key_lc: &str, val_lc: &str) -> bool {
    txt.lines().any(|l| {
        let t = l.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with('[') {
            return false;
        }
        t.split_once('=')
            .map(|(k, v)| {
                k.trim().eq_ignore_ascii_case(key_lc)
                    && v.trim().eq_ignore_ascii_case(val_lc)
            })
            .unwrap_or(false)
    })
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
                for expect in [
                    format!("r.VolumetricCloud={}", if plan.volumetric_clouds { 1 } else { 0 }),
                    format!("r.TSR.History.R11G11B10={}", if plan.tsr_r11g11b10 { 1 } else { 0 }),
                    format!("r.TSR.History.ScreenPercentage={}", plan.tsr_history_pct),
                    format!("r.Shadow.Virtual.MaxPhysicalPages={}", plan.vsm_physical_pages),
                    format!("r.LumenScene.SurfaceCache.AtlasSize={}", plan.lumen_atlas_px),
                    format!("r.LumenScene.DirectLighting.UpdateFactor={}", plan.lumen_direct_lighting_update),
                    format!("r.LumenScene.Radiosity.UpdateFactor={}", plan.lumen_radiosity_update),
                    format!("r.LumenScene.Radiosity.ProbeSpacing={}", plan.lumen_radiosity_probe_spacing),
                    format!("r.LumenScene.GlobalSDF.Resolution={}", plan.lumen_global_sdf_res),
                    format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={}", plan.lumen_trace_oct_res),
                    format!("r.Lumen.TraceMeshSDFs={}", u8::from(plan.lumen_trace_mesh_sdfs)),
                    format!("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength={:.2}", plan.lumen_srao_foliage_strength),
                    format!("r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations={}", plan.lumen_refl_screen_steps),
                    format!("r.Nanite.Tessellation={}", if plan.nanite_tessellation { 1 } else { 0 }),
                    format!("r.VRS.ContrastAdaptiveShading={}", if plan.vrs_contrast_adaptive { 1 } else { 0 }),
                    format!("r.GTAO.Downsample={}", plan.gtao_downsample),
                    format!("p.Chaos.Solver.Iterations={}", plan.chaos_solver_iterations),
                    format!("gc.CreateGCClusters={}", if plan.gc_clustering { 1 } else { 0 }),
                    format!("MaxClientRate={}", plan.net_max_client_rate),
                    "r.PSOPrecaching=1".to_string(),
                    format!("s.IoDispatcherBufferMemoryMB={}", plan.io_disp_buffer_mb),
                    format!("s.IoDispatcherCacheSizeMB={}", plan.io_disp_cache_mb),
                    "s.IoDispatcherCanDecompressOnStarvation=1".to_string(),
                    format!("s.ForceGCAfterLevelStreamedOut={}", if plan.force_gc_after_stream_out { 1 } else { 0 }),
                ] {
                    if !has_exact_ini_line(&txt, &expect) {
                        rep.drifted = true;
                        rep.reasons.push(format!("Engine.ini drift: expected {expect}"));
                    }
                }
                if has_active_ini_key_ci(&txt, "r.lumenscene.lighting.updatefactor")
                    || has_active_ini_prefix(&txt, "r.lumenscene.lighting.updatefactor=")
                {
                    rep.drifted = true;
                    rep.reasons.push("Engine.ini contains legacy inverted r.LumenScene.Lighting.UpdateFactor".into());
                }
                if plan.policy == ArkPolicyMode::MultiplayerSafe
                    && (has_active_ini_kv_ci(&txt, "r.fog", "0")
                        || has_active_ini_key_ci(&txt, "grass.densityscale")
                        || (has_exact_ini_line(&txt, ARK_PHYS_BEGIN)
                            && has_active_ini_kv_ci(&txt, "bsubstepping", "true")))
                {
                    rep.drifted = true;
                    rep.reasons.push("Engine.ini contains SP-only CVars under MultiplayerSafe policy".into());
                } else if plan.policy == ArkPolicyMode::SinglePlayerMax
                    && !has_active_ini_kv_ci(&txt, "bsubstepping", "true")
                {
                    rep.drifted = true;
                    rep.reasons.push("Engine.ini missing SP bSubstepping=True".into());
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
            for expect in [
                format!("sg.TextureQuality={}", plan.sg_texture),
                format!("sg.ResolutionQuality={:.6}", plan.scale_pct as f64),
                format!("FrameRateLimit={:.6}", plan.fps_cap as f64),
                format!("bDisableVolumetricClouds={}", if plan.volumetric_clouds { "False" } else { "True" }),
            ] {
                if !has_exact_ini_line(&txt, &expect) {
                    rep.drifted = true;
                    rep.reasons.push(format!("GameUserSettings.ini drift: expected {expect}"));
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
                for expect in [
                    format!("r.LumenScene.DirectLighting.UpdateFactor={}", plan.lumen_direct_lighting_update),
                    format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={}", plan.lumen_trace_oct_res),
                    format!("r.Lumen.ScreenProbeGather.ShortRangeAO={}", if plan.lumen_diffuse_ssao { 0 } else { 1 }),
                    format!("r.Shadow.Virtual.MaxPhysicalPages={}", plan.vsm_physical_pages),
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
            let bytes = fs::read(&bak).map_err(|e| format!("read {}: {e}", bak.display()))?;
            write_atomic_bytes(&target, &bytes).map_err(|e| format!("restore {}: {e}", target.display()))?;
            let _ = fs::remove_file(&bak);
            restored += 1;
        } else if name == "Scalability.ini" && target.is_file() {
            if let Ok(txt) = ark_read_ini_lossy(&target) {
                if txt.contains(ARK_MANAGED_BEGIN) && txt.contains(ARK_MANAGED_END) {
                    let _ = fs::remove_file(&target);
                    removed += 1;
                }
            }
        } else if name == "Engine.ini" && target.is_file() {
            if let Ok(txt) = ark_read_ini_lossy(&target) {
                if (txt.contains(ARK_MANAGED_BEGIN) && txt.contains(ARK_MANAGED_END))
                    || (txt.contains(ARK_PHYS_BEGIN) && txt.contains(ARK_PHYS_END))
                    || (txt.contains(ARK_NET_BEGIN) && txt.contains(ARK_NET_END))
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
                        let _ = fs::remove_file(&target);
                        removed += 1;
                    } else {
                        let _ = write_atomic_str(&target, &(kept.join("\r\n") + "\r\n"));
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

/// Discovers the most recently modified `.ark` save stem inside `Saved/SavedArksLocal` or `Saved/SavedArks`.
pub fn discover_ark_active_map_hint(saved_dir: &Path) -> Option<String> {
    let mut best: Option<(std::time::SystemTime, String)> = None;
    for sub in ["SavedArksLocal", "SavedArks"] {
        let dir = saved_dir.join(sub);
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten().take(256) {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) != Some(true) {
                continue;
            }
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()).filter(|s| !s.is_empty()) else {
                continue;
            };
            let Ok(meta) = ent.metadata() else { continue };
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            let norm = stem.strip_suffix("_WP").unwrap_or(stem).to_string();
            if best.as_ref().map(|(bt, _)| mtime > *bt).unwrap_or(true) {
                best = Some((mtime, norm));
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
        fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    if audit.gpu_vendor != GpuVendor::Nvidia {
        return "NV_DRS_SKIPPED|non_nvidia_gpu".to_string();
    }
    static NVMOD: OnceLock<isize> = OnceLock::new();
    static NV_INIT_OK: OnceLock<bool> = OnceLock::new();
    // SAFETY: cached process-lifetime handle to system `nvapi64.dll`.
    let h = *NVMOD.get_or_init(|| unsafe { LoadLibraryA(c"nvapi64.dll".as_ptr().cast()) });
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

        if !*NV_INIT_OK.get_or_init(|| f_init() == 0) {
            return "NV_DRS_ERR|init_failed".to_string();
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
                let exe_w = to_w2048("ArkAscended.exe");
                let mut app = Box::new(NvDrsApplication {
                    version: (std::mem::size_of::<NvDrsApplication>() as u32) | (1u32 << 16),
                    is_predefined: 0,
                    app_name: [0u16; 2048],
                    friendly_name: [0u16; 2048],
                    launcher: [0u16; 2048],
                });
                if f_fa(sess, exe_w.as_ptr(), &mut prof, app.as_mut()) == 0 && !prof.is_null() {
                    matched = "ArkAscended.exe";
                }
            }
            if !prof.is_null() {
                let pairs: Vec<(u32, u32)> = vec![
                    (0x0019_BB68u32, 0u32), // Negative LOD Bias = Allow (preserves TSR/DLSS sharpness)
                    (0x10D2_BB16u32, 1u32), // Aniso Selector = User
                    (0x101E_61A9u32, plan.max_anisotropy),
                    (0x1057_EB71u32, if audit.sys_env.on_battery { 0u32 } else { 1u32 }), // Adaptive on battery / Max Perf on AC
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
                let sv = f_sv(sess);
                if sv == 0 {
                    format!("NV_DRS_OK|profile={matched}|applied={ok_n}/{total}|saved=true|rc=0|shader_cache={sc_tag}")
                } else {
                    format!("NV_DRS_WARN|profile={matched}|applied={ok_n}/{total}|saved=false|rc={sv}|shader_cache={sc_tag}")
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
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) == Some(true) {
                    let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                    if map_needle.is_empty() || name_lo.contains(&map_needle) {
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
    win_rt::find_ark_pids()
        .into_iter()
        .any(|pid| win_rt::sample_ark_io_mb_s(pid) >= 20.0)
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
    if audit.config_dir_exists && audit.config_dir.is_dir() {
        candidates.push(audit.config_dir.clone());
    }
    if let Some(gr) = &audit.game_root {
        if gr.is_dir() {
            candidates.push(gr.clone());
        }
    }
    candidates.push(std::env::temp_dir());

    let mut chosen_path: Option<PathBuf> = None;
    let mut last_err = String::new();
    for dir in candidates {
        let cand = dir.join(format!("ark_load_bench_{}.bin", std::process::id()));
        let wres = fs::File::create(&cand).and_then(|mut f| {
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
    let bench_loc = fixture_path
        .to_string_lossy()
        .chars()
        .take(2)
        .collect::<String>();

    let (phys_unbuffered_ok, phys_seq_mb_s, phys_seq_us_per_chunk, phys_rand_mb_s, phys_rand_us_per_chunk) =
        match bench_unbuffered_file_win32(&fixture_path, CHUNK) {
            Some((ps, psu, pr, pru)) => (true, ps, psu, pr, pru),
            None => (false, 0.0, 0.0, 0.0, 0.0),
        };
    let (recommended_qd, recommended_io_buf_kb) = if phys_unbuffered_ok {
        if phys_seq_mb_s >= 1_500.0 {
            (12usize, 512u32)
        } else if phys_seq_mb_s >= 350.0 {
            (4usize, 256u32)
        } else {
            (1usize, 128u32)
        }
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

pub fn govern_ark_once(audit: &ArkHostAudit) -> String {
    let pids = win_rt::find_ark_pids();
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
    let (budget_mb, usage_mb) = query_live_vram_pressure(audit.selected_gpu_idx);
    static PREV_VRAM_MB: AtomicU64 = AtomicU64::new(0);
    static PREV_VRAM_GPU: AtomicU64 = AtomicU64::new(u64::MAX);
    let prev_gpu = PREV_VRAM_GPU.swap(audit.selected_gpu_idx as u64, Ordering::Relaxed);
    let prev_mb = PREV_VRAM_MB.swap(usage_mb, Ordering::Relaxed);
    let vram_delta_mb: i64 = if prev_gpu != audit.selected_gpu_idx as u64 || prev_mb == 0 {
        0
    } else {
        usage_mb as i64 - prev_mb as i64
    };
    let vram_pct = if budget_mb > 0 { (usage_mb as f64 * 100.0) / budget_mb as f64 } else { 0.0 };
    let vram_warn = budget_mb > 0 && vram_pct >= 90.0;
    let vram_spill_risk = budget_mb > 0 && (vram_pct >= 92.0 || (vram_pct >= 88.0 && vram_delta_mb > 64));
    let power_state = if audit.sys_env.on_battery { "battery" } else { "ac" };
    let mut applied = 0usize;
    let mut denied = 0usize;
    let mut any_burst = false;
    let mut max_io_mb_s = 0.0f64;
    let allow_affinity = audit.sys_env.processor_groups <= 1;
    for pid in &pids {
        let (ok, is_burst, is_denied, io_mb_s) =
            win_rt::apply_ark_process_policy(*pid, 1, aff, allow_affinity);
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
    }
    let phase = classify_govern_phase(applied, denied, any_burst);
    format!(
        "GOVERN|state={phase}|pids={}|applied={applied}|access_denied={denied}|io_mb_s={max_io_mb_s:.1}|affinity={:?}|vram={usage_mb}/{budget_mb}MB|vram_pct={vram_pct:.1}%|vram_warn={vram_warn}|vram_delta={vram_delta_mb:+}MB|spill_risk={vram_spill_risk}|power={power_state}",
        pids.len(),
        if phase.contains("loading_burst") || phase == "battleye_protected" { None } else { aff }
    )
}

pub fn watch_ark_session(audit: &ArkHostAudit, ticks: usize, interval_ms: u64) -> String {
    let _timer = win_rt::RaiiTimer1ms::acquire();
    let max_ticks = ticks.max(1);
    let iv = Duration::from_millis(interval_ms.clamp(250, 10_000));
    let mut log = String::new();
    let mut in_burst = false;
    let mut burst_start: Option<Instant> = None;
    let mut peak_io = 0.0f64;
    let mut calm_ticks = 0usize;
    for t in 1..=max_ticks {
        let line = govern_ark_once(audit);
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
            std::thread::sleep(iv);
        }
    }
    log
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
            String::new()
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
                        let p = ent.path();
                        if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("ark")) == Some(true) {
                            let name_lo = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                            if map_needle.is_empty() || name_lo.contains(&map_needle) {
                                if let Ok(m) = ent.metadata() {
                                    if m.is_file() {
                                        add_s2(p, m.len(), 64 * 1024 * 1024);
                                    }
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

pub fn export_ark_defender_script(out_dir: &Path, audit: &ArkHostAudit) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let p = out_dir.join("add_ark_defender_exclusions.ps1");
    let mut lines = vec![
        "# Auditable Windows Defender exclusion helper for ARK: Survival Ascended".to_string(),
        "# Review carefully and run in an elevated PowerShell window if desired.".to_string(),
    ];
    if let Some(gr) = &audit.game_root {
        lines.push(format!("Add-MpPreference -ExclusionPath '{}'", gr.display().to_string().replace('\'', "''")));
        for rel in [
            "ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374",
            "ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374",
            "ShooterGame\\Binaries\\WinGDK\\ShooterGame\\Mods\\83374",
            "ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374",
        ] {
            let sub = gr.join(rel);
            if sub.is_dir() {
                lines.push(format!("Add-MpPreference -ExclusionPath '{}'", sub.display().to_string().replace('\'', "''")));
            }
        }
    }
    if let Some(saved) = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref()) {
        for sub in ["SavedArksLocal", "Mods", "Cache"] {
            let sub_dir = saved.join(sub);
            if sub_dir.is_dir() {
                lines.push(format!("Add-MpPreference -ExclusionPath '{}'", sub_dir.display().to_string().replace('\'', "''")));
            }
        }
    }
    if let Some(paks) = &audit.paks_dir {
        if let Some(sg_mods) = paks.parent().and_then(|c| c.parent()).map(|sg| sg.join("Mods")) {
            if sg_mods.is_dir() {
                lines.push(format!("Add-MpPreference -ExclusionPath '{}'", sg_mods.display().to_string().replace('\'', "''")));
            }
        }
    }
    for cd in &audit.shader_cache_dirs {
        lines.push(format!("Add-MpPreference -ExclusionPath '{}'", cd.display().to_string().replace('\'', "''")));
    }
    lines.push("Add-MpPreference -ExclusionProcess 'ArkAscended.exe'".to_string());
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
        if !sp.phys_harmonic_hz.is_multiple_of(sp.fps_cap) {
            return Err(format!("Canonical profile #{idx} physics cadence not harmonic"));
        }
        if !eng.contains("p.Chaos.Collision.UseManifolds=1") || eng.contains("bSubstepping=True") {
            return Err(format!("Canonical profile #{idx} Chaos MP policy check failed"));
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

    // Verify SP substepping isolation (SP emits bSubstepping=True -> MP strips it cleanly)
    let sp_plan = solve_ark_boost_plan_for(&profiles[2].0, ArkBoostMode::BalancedApuMid, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
    let sp_eng = patch_ark_engine_ini("", &sp_plan);
    if !sp_eng.contains("bSubstepping=True") || !sp_eng.contains("MaxSubstepDeltaTime=") || !sp_eng.contains("MaxSubsteps=") {
        return Err("SP physics substepping block missing".into());
    }
    let mp_back = patch_ark_engine_ini(&sp_eng, &dual_p);
    if mp_back.contains("bSubstepping=True") || mp_back.contains("p.AsyncSceneEnabled=1") {
        return Err("SP physics substepping leaked back into MP mode".into());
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
        assert!(sp_ini.contains("p.Chaos.Collision.UseManifolds=1"));
        assert!(sp_ini.contains("bSubstepping=True"));
        assert!(sp_ini.contains("p.AsyncSceneEnabled=1"));
        let mp_ini = patch_ark_engine_ini(&sp_ini, &mp);
        assert!(mp_ini.contains("p.Chaos.Collision.UseManifolds=1"));
        assert!(!mp_ini.contains("bSubstepping=True"));
        assert!(!mp_ini.contains("p.AsyncSceneEnabled=1"));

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
        assert!(eng_nv.contains("r.TSR.ThinGeometryDetection=1"));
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
        assert!(sca.contains("r.TSR.ThinGeometryDetection=1"));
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
        assert!(eng.contains("s.AsyncLoadingUseFullTimeLimit=1"));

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
}

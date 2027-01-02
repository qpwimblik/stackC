//! ArkBoost v2.13.0 — Pure Crash-Safe UE 5.5 INI Patcher, BattlEye-Safe Policy Isolation,
//! Waste-Free Any-Setting-ON CVars, Live Console Strips, Vendor Parity & Dry-Run Diff.
//!
//! Runtime Win32/NVAPI/Prewarm/Launch lives in `ark_boost_runtime` (strictly acyclic).
//! `fan_out = 2`: `crate::ark_boost_core`, `crate::deep_io`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::ark_boost_core::{ArkBoostPlan, ArkHostAudit, ArkPolicyMode, GpuVendor, ARK_BOOST_VERSION};
pub(crate) use crate::deep_io::{clear_readonly_if_needed, write_atomic_bytes, write_atomic_str};

pub const ARK_MANAGED_BEGIN: &str = "; >>> ark_boost managed >>>";
pub const ARK_MANAGED_END: &str = "; <<< ark_boost managed <<<";
pub const ARK_PHYS_BEGIN: &str = "; >>> ark_boost physics managed >>>";
pub const ARK_PHYS_END: &str = "; <<< ark_boost physics managed <<<";
pub const ARK_NET_BEGIN: &str = "; >>> ark_boost net managed >>>";
pub const ARK_NET_END: &str = "; <<< ark_boost net managed <<<";

/// Cook-time / shader-permutation / crash-prone UE 5.5 keys stripped on patch.
pub const FORBIDDEN_ASA_UE55_KEYS: &[&str] = &[
    "r.RHIThread.Enable",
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
    "r.Water.SingleLayer.ShadersSupportVSMFiltering",
    "r.Lumen.HardwareRayTracing.FarField",
    "r.Lumen.HardwareRayTracing.SkipBackFaceHits",
    "r.D3D12.EnablePSOCache",
    "r.PSO.Precompile",
    "r.TSR.History.RejectionBias",
    "r.RHITransientResourceAllocator",
    "r.ParallelPostProcessing",
    "r.Streaming.OverlapAssetAndLevelStreaming",
    "r.Shadow.Virtual.Cache.MaxPagesToEvict",
    "r.Shadow.Virtual.UseReceiverMask",
    "r.TSR.ThinGeometryDetection",
    "r.TSR.History.SeparateTranslucency",
    "p.Chaos.Solver.CollisionScratchUninitialized",
    "p.Chaos.EnableAsyncInitBody",
    "p.Chaos.Solver.Sleep.WakeOnMovingOnly",
    "r.RDG.AsyncComputeBudget",
    "r.Shadow.Virtual.Cache.MaxLightAge",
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

pub(crate) fn is_symlink_path(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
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
        ("D3D12.MaximumFrameLatency", p.d3d12_max_frame_latency.to_string()),
        ("r.D3D12.PSO.DriverOptimizedDiskCache", "1".to_string()),
        ("D3D12.ZeroBufferSizeInMB", "4".to_string()),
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
        ("r.ShaderPipelineCache.BatchTime", if p.fast_load { "24.0" } else { "16.0" }.to_string()),
        ("r.ShaderPipelineCache.BatchSize", "50".to_string()),
        ("r.ShaderPipelineCache.PrecompileBatchTime", if p.fast_load { "24.0" } else { "16.0" }.to_string()),
        ("r.RDG.TransientAllocator", "1".to_string()),
        ("r.RDG.AsyncCompute", if p.async_compute { "1" } else { "0" }.to_string()),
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
        ("r.Streaming.UseBackgroundThreadPool", "1".to_string()),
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
        ("r.VRS.ContrastAdaptiveShading.Conservative", if p.vrs_contrast_adaptive && p.vrs_conservative { "1" } else { "0" }.to_string()),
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
        ("s.AsyncLoadingUseFullTimeLimit", if p.fast_load { "1" } else { "0" }.to_string()),
        ("s.AsyncLoadingTimeLimit", format!("{:.1}", p.stream_async_time_limit_ms)),
        ("s.PriorityAsyncLoadingExtraTime", format!("{:.1}", p.stream_priority_extra_ms)),
        ("s.LevelStreamingActorsUpdateTimeLimit", format!("{:.1}", p.stream_actors_update_ms)),
        ("s.UnregisterComponentsTimeLimit", format!("{:.1}", p.stream_unreg_comp_ms)),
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
        ("gc.FlushStreamingOnGC", "0".to_string()),
        ("gc.AllowParallelGC", "1".to_string()),
        ("gc.MinDesiredObjectsPerSubTask", "128".to_string()),
        ("gc.TimeBetweenPurgingPendingKillObjects", "30".to_string()),
        ("gc.MultithreadedDestructionEnabled", "1".to_string()),
        ("gc.IncrementalBeginDestroyEnabled", "1".to_string()),
        ("gc.IncrementalBeginDestroyTimeLimit", "0.002".to_string()),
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
        ("r.RHICmdUseParallelAlgorithms", "1".to_string()),
        ("r.RHICmdBufferWriteLocks", "1".to_string()),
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
        ("r.TSR.History.UpdateQuality", p.tsr_update_quality.to_string()),
        ("r.TSR.History.SampleCount", p.tsr_sample_count.to_string()),
        ("r.TSR.ShadingRejection.Flickering", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering.Period", p.tsr_flicker_period.to_string()),
        ("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate", "1".to_string()),
        ("r.TSR.ShadingRejection.TileOverscan", p.tsr_tile_overscan.to_string()),
        ("r.TSR.ShadingRejection.SampleCount", p.tsr_rejection_samples.to_string()),
        ("r.TSR.RejectionAntiAliasingQuality", p.tsr_rejection_aa_quality.to_string()),
        ("r.TSR.Velocity.WeightClampingSampleCount", p.tsr_velocity_clamp_samples.to_string()),
        ("r.TSR.Velocity.Extrapolation", "1".to_string()),
        ("r.TSR.Resurrection", "1".to_string()),
        ("r.TSR.Translucency.EnableResurrection", "1".to_string()),
        ("r.TSR.AsyncCompute", tsr_async.to_string()),
        ("r.DynamicRes.OperationMode", p.dyn_res_op_mode.to_string()),
        ("r.DynamicRes.MinScreenPercentage", p.dyn_res_min_pct.to_string()),
        ("r.DynamicRes.MaxScreenPercentage", p.dyn_res_max_pct.to_string()),
        ("r.DynamicRes.FrameTimeBudget", format!("{:.2}", p.dyn_res_budget_ms)),
        // ASA Volumetric Clouds & Fog (waste-free tuning when ON)
        ("r.VolumetricCloud", if p.volumetric_clouds { "1" } else { "0" }.to_string()),
        ("r.VolumetricCloud.ViewRaySampleMaxCount", p.cloud_ray_steps.to_string()),
        ("r.VolumetricCloud.ShadowMap", if p.cloud_shadow_map { "1" } else { "0" }.to_string()),
        ("r.VolumetricRenderTarget.Mode", p.cloud_rt_mode.to_string()),
        ("r.VolumetricCloud.EmptySpaceSkipping", "1".to_string()),
        ("r.VolumetricCloud.StepSizeOnZeroConservativeDensity", format!("{:.1}", p.cloud_empty_space_step)),
        ("r.VolumetricCloud.ReflectionRaySampleMaxCount", p.cloud_refl_ray_steps.to_string()),
        ("r.VolumetricCloud.ShadowMap.Resolution", p.cloud_shadow_res.to_string()),
        ("r.VolumetricCloud.SkyAO", if p.cloud_sky_ao { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog", if p.volumetric_fog { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog.GridPixelSize", p.fog_grid_px.to_string()),
        ("r.VolumetricFog.GridSizeZ", p.fog_grid_z.to_string()),
        ("r.VolumetricFog.TemporalReprojection", "1".to_string()),
        ("r.VolumetricFog.HistoryWeight", "0.92".to_string()),
        ("r.VolumetricFog.ConservativeDepth", if p.fog_conservative_depth { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog.InjectShadowedLightsSeparately", if p.fog_inject_sep_lights { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog.Jitter", if p.fog_jitter { "1" } else { "0" }.to_string()),
        ("r.SkyAtmosphere.FastSkyLUT", "1".to_string()),
        ("r.TranslucencyLightingVolumeDim", p.translucency_vol_dim.to_string()),
    ];
    push_ark_lumen_vsm_cvars(p, async_val, &mut kvs);
    push_ark_chaos_and_policy_cvars(p, &mut kvs);
    kvs
}

fn push_ark_lumen_vsm_cvars(p: &ArkBoostPlan, async_val: &str, kvs: &mut Vec<(&'static str, String)>) {
    kvs.extend([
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
        // Virtual Shadow Maps (page-pool guard + waste-free receiver mask & adaptive SMRT)
        ("r.Shadow.Virtual.MaxPhysicalPages", p.vsm_physical_pages.to_string()),
        ("r.Shadow.Virtual.Cache.StaticSeparate", "1".to_string()),
        ("r.Shadow.Virtual.Cache.InvalidateUseHZB", if p.vsm_invalidate_use_hzb { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages", "0".to_string()),
        ("r.Shadow.Virtual.OnePassProjection", if p.vsm_one_pass_proj { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasLocal", format!("{:.2}", p.vsm_lod_bias_local)),
        ("r.Shadow.Virtual.ResolutionLodBiasDirectional", format!("{:.2}", p.vsm_lod_bias_dir)),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", p.vsm_smrt_rays.to_string()),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayLocal", p.vsm_samples_local.to_string()),
        ("r.Shadow.Virtual.SMRT.AdaptiveRayCount", if p.vsm_smrt_adaptive { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.SMRT.TexelDitherScaleDirectional", format!("{:.1}", p.vsm_smrt_dither_scale)),
        ("r.Shadow.Virtual.SMRT.TexelDitherScaleLocal", "1.0".to_string()),
        // Foliage WPO, VSM WPO clipmap caching, CPU parallelism & post-processing hygiene
        ("r.WPO.DisableDistance", p.foliage_wpo_disable_dist.to_string()),
        ("r.Shadow.Virtual.Clipmap.WPODisableDistance", "1".to_string()),
        ("r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias", p.vsm_wpo_disable_lod_bias.to_string()),
        ("foliage.LODDistanceScale", format!("{:.2}", p.foliage_lod_scale)),
        ("r.ViewDistanceScale", format!("{:.2}", p.view_distance_scale)),
        ("r.SkeletalMeshLODBias", p.skeletal_mesh_lod_bias.to_string()),
        ("r.HLOD.DistanceScale", format!("{:.2}", p.hlod_distance_scale)),
        ("r.Water.SingleLayer.Reflection", if p.water_single_layer_refl { "1" } else { "0" }.to_string()),
        ("r.Water.SingleLayer.DepthPrepass", if p.water_depth_prepass { "1" } else { "0" }.to_string()),
        ("r.ContactShadows", "1".to_string()),
        ("r.AmbientOcclusion.Method", "1".to_string()),
        ("r.GTAO.UseNormals", "1".to_string()),
        ("r.GTAO.SpatialFilter", "1".to_string()),
        ("r.GTAO.Downsample", p.gtao_downsample.to_string()),
        ("r.SubsurfaceScattering", "1".to_string()),
        ("r.SSS.HalfRes", if p.sss_half_res { "1" } else { "0" }.to_string()),
        ("r.BloomQuality", p.bloom_quality.to_string()),
        ("r.DepthOfFieldQuality", "0".to_string()),
        ("r.MotionBlurQuality", "0".to_string()),
        ("r.SceneColorFringeQuality", "0".to_string()),
        ("r.LensFlareQuality", "0".to_string()),
        ("r.Tonemapper.GrainQuantization", "1".to_string()),
        ("r.FilmGrain", "0".to_string()),
        ("r.EyeAdaptation.ExponentialTransitionDistance", "1.5".to_string()),
        ("r.AmbientOcclusionRadiusScale", "0.85".to_string()),
        ("r.Tonemapper.Sharpen", format!("{:.2}", p.tonemap_sharpen)),
        ("fx.Niagara.AllowComputeShaders", "1".to_string()),
        ("FX.AllowAsyncTick", "1".to_string()),
        ("fx.Niagara.SystemSimulation.BatchGPUTickSubmit", "1".to_string()),
        ("fx.Niagara.DebugDraw.Enabled", "0".to_string()),
        ("r.MeshDrawCommands.ParallelPassSetup", "1".to_string()),
        ("r.ParallelInitViews", "1".to_string()),
        ("r.ParallelShadowsNonWholeScene", "1".to_string()),
        ("a.URO.Enable", "1".to_string()),
        ("a.URO.ForceInterpolation", "1".to_string()),
    ]);
}

fn push_ark_chaos_and_policy_cvars(p: &ArkBoostPlan, kvs: &mut Vec<(&'static str, String)>) {
    kvs.extend([
        // BattlEye-safe client-side UE 5.5 Chaos Physics, RBAN, Cloth, AABBTree & parallel anim hygiene
        ("p.Chaos.Solver.Collision.UseManifolds", if p.chaos_use_manifolds { "1" } else { "0" }.to_string()),
        ("p.Chaos.Solver.Collision.UseIncrementalManifolds", "1".to_string()),
        ("p.Chaos.Solver.Joint.ShockPropagation", "1".to_string()),
        ("p.Chaos.Solver.Joint.UseLinearSolver", "1".to_string()),
        ("p.Chaos.ImmPhys.Collision.UseManifolds", if p.chaos_use_manifolds { "1" } else { "0" }.to_string()),
        ("p.Chaos.Collision.ReuseMeshContactGenerator", "1".to_string()),
        ("p.Chaos.Collision.GenericMidPhase.Memo", "1".to_string()),
        ("p.Chaos.BroadPhase.MidPhaseRedistributionEnabled", "1".to_string()),
        ("p.Chaos.Collision.CCD.UseTightBoundingBox", "1".to_string()),
        ("p.EnableFastOverlapCheck", "1".to_string()),
        ("p.Chaos.Collision.ConstraintPoolWarmItems", p.chaos_constraint_pool_warm.to_string()),
        ("p.Chaos.Solver.Sleep.Enabled", if p.chaos_sleep_enabled { "1" } else { "0" }.to_string()),
        ("p.Chaos.Solver.Sleep.PartialIslandSleep", if p.chaos_sleep_enabled { "1" } else { "0" }.to_string()),
        ("p.Chaos.Solver.UseISPC", "1".to_string()),
        ("p.Chaos.Joint.UseISPC", "1".to_string()),
        ("p.Chaos.Solver.Joint.UseSimd", "1".to_string()),
        ("p.Chaos.AABBTransform.ISPC", "1".to_string()),
        ("p.Chaos.MaxNumWorkers", p.chaos_worker_threads.to_string()),
        ("p.Chaos.MinParallelTaskSize", p.chaos_min_parallel_task_size.to_string()),
        ("p.Chaos.Clustering.PerAdvanceBreaksAllowed", p.chaos_debris_budget.to_string()),
        ("p.Chaos.Clustering.BreakOnlyStrained", "1".to_string()),
        ("p.Chaos.GC.EnableRootProxyComponents", "1".to_string()),
        ("p.Chaos.DebugDraw.Enabled", "0".to_string()),
        ("p.ClothPhysics", if p.chaos_cloth_enabled { "1" } else { "0" }.to_string()),
        ("p.ClothPhysics.UseTaskThread", if p.chaos_cloth_parallel { "1" } else { "0" }.to_string()),
        ("p.ClothPhysics.WaitForParallelClothTask", "0".to_string()),
        ("p.ChaosCloth.Solver.ParallelClothUpdate", if p.chaos_cloth_parallel { "1" } else { "0" }.to_string()),
        ("p.ChaosCloth.Solver.ParallelClothPreUpdate", if p.chaos_cloth_parallel { "1" } else { "0" }.to_string()),
        ("p.ChaosCloth.Solver.ParallelClothPostUpdate", if p.chaos_cloth_parallel { "1" } else { "0" }.to_string()),
        ("p.ChaosCloth.Solver.MinParallelBatchSize", p.chaos_cloth_min_batch.to_string()),
        ("p.ChaosCloth.Solver.UseImprovedTimeStepSmoothing", "1".to_string()),
        ("p.RigidBodyNode", if p.chaos_rban_enabled { "1" } else { "0" }.to_string()),
        ("p.RigidBodyNode.MaxSubSteps", p.chaos_rban_substeps.to_string()),
        ("p.aabbtree.MaxProcessingTimePerSliceSeconds", format!("{:.4}", p.chaos_aabb_slice_sec)),
        ("p.aabbtree.DynamicTreeLeafEnlargePercent", "0.10".to_string()),
        ("p.aabbtree.DynamicTreeBoundingBoxPadding", "5.0".to_string()),
        ("a.ParallelAnimEvaluation", if p.chaos_parallel_anim_blend { "1" } else { "0" }.to_string()),
        ("a.ParallelAnimUpdate", if p.chaos_parallel_anim_blend { "1" } else { "0" }.to_string()),
        ("a.ParallelBlendPhysics", if p.chaos_parallel_anim_blend { "1" } else { "0" }.to_string()),
        // v2.10.0 Untapped safe UE 5.5 runtime CVars
        ("r.RenderTargetPool.AllowMultipleAliasing", if p.rt_pool_multi_alias { "1" } else { "0" }.to_string()),
        ("r.Nanite.VSMInvalidateOnLODDelta", if p.nanite_vsm_invalidate_lod { "1" } else { "0" }.to_string()),
        ("r.ParallelPrePass", if p.parallel_prepass_post { "1" } else { "0" }.to_string()),
        ("r.ShaderPipelineCache.LazyLoadShadersWhenPSOCacheIsPresent", if p.lazy_load_shaders { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ScreenTraces.HZBTraversal.FullResDepth", if p.lumen_hzb_fullres_depth { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount", format!("{:.2}", p.lumen_fast_update_amount)),
        ("r.LumenScene.FarField", if p.lumen_far_field { "1" } else { "0" }.to_string()),
        ("r.LumenScene.SurfaceCache.CardTexelDensityScale", p.lumen_card_texel_density.to_string()),
        ("r.Water.SingleLayer.RefractionDownsampleFactor", p.water_refract_ds.to_string()),
        ("r.Water.SingleLayer.VSMFiltering", if p.water_vsm_filter { "1" } else { "0" }.to_string()),
        ("r.SkyAtmosphere.SampleCountMax", p.sky_sample_max.to_string()),
        ("r.SkyAtmosphere.AerialPerspectiveLUT.Width", p.sky_aerial_lut_w.to_string()),
        ("r.VolumetricCloud.SampleMinCount", p.cloud_sample_min.to_string()),
        ("r.VolumetricCloud.DistanceToSampleMaxCount", format!("{:.1}", p.cloud_dist_max)),
        ("r.Shadow.Virtual.Cache.MaxLightAgeSinceLastRequest", p.vsm_max_light_age.to_string()),
        ("r.Shadow.RadiusThreshold", format!("{:.3}", p.shadow_radius_thresh)),
        ("r.LightMaxDrawDistanceScale", format!("{:.2}", p.light_max_draw_dist)),
        ("r.TSR.ShadingRejection.ExposureOffset", format!("{:.1}", p.tsr_exposure_offset)),
        // v2.11.0 Zero-loss RDG, D3D12, HW RT Lumen, Tiled Water, Spike Guards & Upscaler Hygiene
        ("r.RDG.CullPasses", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("r.RDG.MergeRenderPasses", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("r.RDG.ParallelSetup", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("r.RDG.ParallelExecute", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("D3D12.CommandListBatchingMode", if p.d3d12_cmd_batch_discard { "1" } else { "0" }.to_string()),
        ("D3D12.AllowDiscardResources", if p.d3d12_cmd_batch_discard { "1" } else { "0" }.to_string()),
        ("r.AllowMultiThreadedShaderCreation", if p.parallel_prepass_post { "1" } else { "0" }.to_string()),
        ("r.Nanite.Streaming.AsyncCompute", if p.nanite_stream_async { "1" } else { "0" }.to_string()),
        ("r.Lumen.Reflections.ScreenSpaceReconstruction", if p.lumen_refl_ssr_reconstruct { "1" } else { "0" }.to_string()),
        ("r.Lumen.Reflections.ScreenSpaceReconstruction.RoughnessScale", format!("{:.2}", p.lumen_refl_ssr_rough_scale)),
        ("r.LumenScene.SurfaceCache.CardCaptureFactor", format!("{:.2}", p.lumen_card_capture_factor)),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ClipmapWorldExtent", p.lumen_rad_cache_extent_cm.to_string()),
        ("r.Water.SingleLayer.TiledComposite", if p.water_tiled_composite { "1" } else { "0" }.to_string()),
        ("r.VolumetricCloud.ShadowMap.SpatialFiltering", if p.cloud_shadow_spatial_filter { "1" } else { "0" }.to_string()),
        ("r.VolumetricCloud.HighQualityAerialPerspective", if p.cloud_hq_aerial { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.SMRT.MaxRayAngleFromLight", format!("{:.2}", p.vsm_max_ray_angle_deg)),
        ("r.LandscapeLODDistributionScale", format!("{:.2}", p.landscape_lod_dist_scale)),
        ("foliage.MinimumScreenSize", format!("{:.3}", p.foliage_min_screen_size)),
        ("r.Grass.MaxAsyncTasks", p.grass_max_async_tasks.to_string()),
        ("fx.MaxNiagaraGPUParticlesSpawnPerFrame", p.niagara_max_gpu_spawn.to_string()),
        ("r.Upscale.Quality", p.upscale_quality_level.to_string()),
        // v2.12.0 Anti-stutter, moving-shadow VSM, SSS/TSR/Niagara & DX12 residency
        ("r.SkyLight.RealTimeReflectionCapture.TimeSlice", if p.skylight_capture_timeslice { "1" } else { "0" }.to_string()),
        ("wp.Runtime.BlockOnSlowStreaming", if p.wp_block_on_slow_streaming { "1" } else { "0" }.to_string()),
        ("D3D12.ResidencyManagement", if p.d3d12_residency_budget_mgmt { "1" } else { "0" }.to_string()),
        ("D3D12.AdjustTexturePoolSizeBasedOnBudget", if p.d3d12_residency_budget_mgmt { "1" } else { "0" }.to_string()),
        ("D3D12.TexturePoolOnlyAccountStreamableTexture", if p.d3d12_residency_budget_mgmt { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasDirectionalMoving", format!("{:.2}", p.vsm_lod_bias_dir_moving)),
        ("r.Shadow.Virtual.ResolutionLodBiasLocalMoving", format!("{:.2}", p.vsm_lod_bias_local_moving)),
        ("r.Shadow.Virtual.MarkCoarsePagesDirectional", if p.vsm_mark_coarse_pages { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.MarkCoarsePagesLocal", if p.vsm_mark_coarse_pages { "1" } else { "0" }.to_string()),
        ("r.SSS.Checkerboard", if p.sss_checkerboard { "1" } else { "0" }.to_string()),
        ("r.GTAO.ThicknessBlend", format!("{:.2}", p.gtao_thickness_blend)),
        ("r.TSR.Velocity.HoleFill", if p.tsr_velocity_hole_filling { "1" } else { "0" }.to_string()),
        ("r.OcclusionCullParallelPrimFetch", if p.occlusion_parallel_prim_fetch { "1" } else { "0" }.to_string()),
        ("r.MeshDrawCommands.UseCachedMeshDrawCommands", if p.mesh_draw_use_cached { "1" } else { "0" }.to_string()),
        ("r.Bloom.AsyncCompute", if p.bloom_async_compute { "1" } else { "0" }.to_string()),
        ("r.SkyAtmosphere.TransmittanceLUT.UseSmallFormat", if p.sky_transmittance_small_fmt { "1" } else { "0" }.to_string()),
        ("r.VolumetricCloud.SkyAO.Filtering", if p.cloud_sky_ao_filter { "1" } else { "0" }.to_string()),
        ("fx.Niagara.ForceAutoPooling", if p.niagara_force_auto_pooling { "1" } else { "0" }.to_string()),
        ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", format!("{:.1}", p.niagara_concurrent_emitter_budget)),
        ("fx.Niagara.Scalability.GlobalBudgetCulling", "1".to_string()),
        ("fx.Niagara.UseGlobalFXBudget", "1".to_string()),
        ("fx.Niagara.Scalability.DistanceCulling", "1".to_string()),
        ("fx.Niagara.Scalability.VisibilityCulling", "1".to_string()),
        ("fx.Niagara.AsyncGpuTrace.GlobalSdfEnabled", if p.niagara_global_sdf_trace { "1" } else { "0" }.to_string()),
        ("r.Decal.FadeScreenSizeMult", format!("{:.2}", p.decal_fade_screen_size_mult)),
    ]);

    if p.hdr10_mode {
        kvs.push(("r.AllowHDR", "1".to_string()));
        kvs.push(("r.HDR.EnableHDROutput", "1".to_string()));
        kvs.push(("r.HDR.Display.OutputDevice", "5".to_string()));
        kvs.push(("r.HDR.Display.ColorGamut", "2".to_string()));
        kvs.push(("r.HDR.UI.CompositeMode", "1".to_string()));
    }
    if p.use_reflex && p.vendor == GpuVendor::Nvidia {
        kvs.push(("t.Streamline.Reflex.Enable", "1".to_string()));
        kvs.push(("t.Streamline.Reflex.Mode", if p.reflex_boost { "2" } else { "1" }.to_string()));
    }
    if p.software_pt_active {
        if !p.lumen_hw_raytracing {
            kvs.push(("r.Lumen.HardwareRayTracing", "0".to_string()));
        }
        kvs.push(("r.LumenScene.Radiosity", "1".to_string()));
        kvs.push(("r.LumenScene.Radiosity.Temporal", "1".to_string()));
    }
    if p.lumen_hw_raytracing {
        kvs.push(("r.Lumen.HardwareRayTracing", "1".to_string()));
        kvs.push(("r.Lumen.HardwareRayTracing.LightingMode", p.hw_rt_lighting_mode.to_string()));
        kvs.push(("r.Lumen.HardwareRayTracing.MaxIterations", p.hw_rt_max_iterations.to_string()));
        kvs.push(("r.Lumen.HardwareRayTracing.PullbackBias", format!("{:.1}", p.hw_rt_pullback_bias)));
        kvs.push(("r.Lumen.HardwareRayTracing.AvoidSelfIntersections", if p.hw_rt_skip_backface { "3" } else { "1" }.to_string()));
        kvs.push(("r.Lumen.ScreenProbeGather.HardwareRayTracing", if p.hw_rt_sw_gather_hybrid { "0" } else { "1" }.to_string()));
        kvs.push(("r.Lumen.Reflections.HardwareRayTracing", "1".to_string()));
    }

    // Strict policy boundary: ONLY SinglePlayerMax emits aggressive visibility/GI culling & async physics CVars!
    if p.policy == ArkPolicyMode::SinglePlayerMax {
        kvs.push(("p.Chaos.Solver.Deterministic", "0".to_string()));
        kvs.push(("p.Chaos.Solver.Iterations.Position", p.chaos_solver_iterations.to_string()));
        kvs.push(("p.Chaos.Solver.Iterations.Velocity", p.chaos_pushout_iterations.to_string()));
        kvs.push(("p.Chaos.Solver.Iterations.Projection", p.chaos_projection_iterations.to_string()));
        kvs.push(("p.Chaos.Solver.Collision.SolverType", "1".to_string()));
        if p.chaos_async_physics {
            kvs.push(("p.AsyncInterpolationMultiplier", "2.0".to_string()));
        }
        kvs.push(("r.DynamicGlobalIlluminationMethod", p.lumen_gi_method.to_string()));
        if p.sp_disable_base_fog {
            kvs.push(("r.fog", "0".to_string()));
        }
        if p.sp_grass_density_scale < 0.99 {
            kvs.push(("grass.densityScale", format!("{:.2}", p.sp_grass_density_scale)));
            kvs.push(("grass.sizeScale", format!("{:.2}", p.sp_grass_size_scale)));
        }
    }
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
        || matches!(
            kl.as_str(),
            "p.chaos.collision.usemanifolds"
                | "p.chaos.collision.enablereuse"
                | "p.chaos.solver.sleepenabled"
                | "p.chaos.solver.iterations"
                | "p.chaos.solver.pushoutiterations"
                | "p.chaoscloth.parallelsimulation"
                | "p.chaos.gc.maxactiveclusters"
                | "p.asyncsceneenabled"
                | "p.chaos.solver.asyncinterpolationmultiplier"
                | "p.chaos.startvdrecording"
                | "r.d3d12.gcommandlistbatching"
                | "r.d3d12.allowdiscardresources"
                | "a.forceparallelanimupdate"
                | "r.texturestreaming.usebackgroundthreadpool"
                | "r.tsr.velocity.holefilling"
                | "r.tsr.shadingrejection.flickering.maxluminance"
                | "r.volumetriccloud.rendertarget.mode"
                | "p.chaos.joint.uselinearsolver"
                | "fx.niagara.allowasynctick"
                | "p.rigidbodynode.space"
                | "p.chaos.solver.collision.allowmanifoldreuse"
                | "p.chaos.solver.collision.useshockpropagation"
                | "p.chaoscloth.enabletethers"
                | "p.chaoscloth.solver.uselegacywind"
                | "p.chaoscloth.solver.numsubsteps"
                | "p.chaoscloth.solver.maxnumiterations"
                | "r.lumen.hardwareraytracing.screenprobegather.softwareraytracingallow"
                | "r.lumen.reflections.hardwareraytracing.translucent.refraction.enableforproject"
        )
        || (!plan.hdr10_mode && (kl == "r.allowhdr" || kl.starts_with("r.hdr.")))
        || (!(plan.policy == ArkPolicyMode::SinglePlayerMax && plan.chaos_async_physics)
            && kl == "p.asyncinterpolationmultiplier")
        || (plan.policy == ArkPolicyMode::MultiplayerSafe && kl == "p.chaos.solver.deterministic")
        || (!plan.lumen_hw_raytracing
            && (((!plan.software_pt_active) && kl == "r.lumen.hardwareraytracing")
                || kl.starts_with("r.lumen.hardwareraytracing.")
                || kl == "r.lumen.reflections.hardwareraytracing"
                || kl.starts_with("r.lumen.reflections.hardwareraytracing.")
                || kl == "r.lumen.screenprobegather.hardwareraytracing"))
        || (!plan.use_reflex
            && matches!(kl.as_str(), "t.streamline.reflex.enable" | "t.streamline.reflex.mode"))
        || (plan.policy == ArkPolicyMode::MultiplayerSafe
            && matches!(
                kl.as_str(),
                "r.fog"
                    | "grass.densityscale"
                    | "grass.sizescale"
                    | "r.dynamicglobalilluminationmethod"
                    | "p.asyncinterpolationmultiplier"
                    | "p.chaos.solver.iterations.position"
                    | "p.chaos.solver.iterations.velocity"
                    | "p.chaos.solver.iterations.projection"
                    | "p.chaos.solver.collision.solvertype"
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
        if plan.chaos_async_physics {
            dst.push("bTickPhysicsAsync=True".to_string());
            dst.push(format!("AsyncFixedTimeStepSize={:.6}", plan.phys_max_substep_dt));
            dst.push("bSubstepping=False".to_string());
            dst.push(format!("MaxPhysicsDeltaTime={:.6}", plan.phys_max_delta_time));
        } else {
            dst.push("bTickPhysicsAsync=False".to_string());
            dst.push("bSubstepping=True".to_string());
            dst.push(format!("MaxSubstepDeltaTime={:.6}", plan.phys_max_substep_dt));
            dst.push(format!("MaxSubsteps={}", plan.phys_substeps));
            dst.push(format!("MaxPhysicsDeltaTime={:.6}", plan.phys_max_delta_time));
        }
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
        // UE 5.5 also loads CVars from `[ConsoleVariables]`; strip forbidden/conflicting keys there too.
        if !in_sys && !in_phys && !in_net {
            if let Some(last_sec) = out.iter().rev().find(|l| {
                let t = l.trim();
                t.starts_with('[') && t.ends_with(']')
            }) {
                if last_sec.trim().eq_ignore_ascii_case("[ConsoleVariables]") {
                    if let Some((k, _)) = tr.split_once('=') {
                        let key = k.trim();
                        if is_forbidden_or_conflicting_key(key, plan)
                            || settings.iter().any(|(sk, _)| sk.eq_ignore_ascii_case(key))
                        {
                            continue;
                        }
                    }
                }
            }
        }
        if in_phys {
            if let Some((k, _)) = tr.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if matches!(
                    kl.as_str(),
                    "btickphysicsasync"
                        | "asyncfixedtimestepsize"
                        | "bsubstepping"
                        | "maxsubstepdeltatime"
                        | "maxsubsteps"
                        | "maxphysicsdeltatime"
                ) {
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
    // Prune empty orphan [/Script/Engine.PhysicsSettings] header left behind on SP -> MP transitions.
    if !sp_substep {
        let mut pruned: Vec<String> = Vec::with_capacity(out.len());
        let mut i = 0usize;
        while i < out.len() {
            if out[i].trim().eq_ignore_ascii_case("[/Script/Engine.PhysicsSettings]") {
                let mut j = i + 1;
                while j < out.len() && out[j].trim().is_empty() {
                    j += 1;
                }
                let section_empty = j >= out.len() || (out[j].trim().starts_with('[') && out[j].trim().ends_with(']'));
                if section_empty {
                    while pruned.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
                        pruned.pop();
                    }
                    i = j;
                    continue;
                }
            }
            pruned.push(out[i].clone());
            i += 1;
        }
        out = pruned;
    }
    let mut s = out.join("\r\n");
    s.push_str("\r\n");
    s
}

/// Patches ASA `GameUserSettings.ini` (`ShooterGameUserSettings` + `[ScalabilityGroups]`)
/// while preserving all unrelated server, mod, input, and profile lines.
pub fn patch_ark_game_user_settings(src: &str, plan: &ArkBoostPlan) -> String {
    let clean_src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let mut shooter_updates: Vec<(&'static str, String)> = vec![
        ("ResolutionSizeX", plan.disp_w.to_string()),
        ("ResolutionSizeY", plan.disp_h.to_string()),
        ("LastUserConfirmedResolutionSizeX", plan.disp_w.to_string()),
        ("LastUserConfirmedResolutionSizeY", plan.disp_h.to_string()),
        ("FrameRateLimit", format!("{:.6}", plan.fps_cap as f64)),
        ("bUseDynamicResolution", if plan.dyn_res_op_mode > 0 { "True" } else { "False" }.to_string()),
        ("bDisableVolumetricClouds", if plan.volumetric_clouds { "False" } else { "True" }.to_string()),
        ("bDisableVolumetricFog", if plan.volumetric_fog { "False" } else { "True" }.to_string()),
        ("bEnableFoliageInteraction", if plan.foliage_interaction { "True" } else { "False" }.to_string()),
        ("bEnableFluidInteraction", if plan.fluid_interaction { "True" } else { "False" }.to_string()),
        ("FoliageInteractionDistance", format!("{:.6}", plan.foliage_interact_dist)),
        ("FoliageInteractionDistanceLimit", format!("{:.6}", plan.foliage_interact_dist_limit)),
        ("FoliageInteractionQuantityLimit", format!("{:.6}", plan.foliage_interact_qty_limit)),
        ("bUseVSync", if plan.use_vsync { "True" } else { "False" }.to_string()),
        ("bUseHDRDisplayOutput", if plan.hdr10_mode { "True" } else { "False" }.to_string()),
    ];
    let has_fullscreen_mode = {
        let mut in_sh = false;
        clean_src.lines().any(|l| {
            let t = l.trim();
            if t.starts_with('[') && t.ends_with(']') {
                in_sh = t.eq_ignore_ascii_case("[/Script/ShooterGame.ShooterGameUserSettings]");
                return false;
            }
            in_sh
                && !t.starts_with(';')
                && t.split_once('=')
                    .map(|(k, _)| k.trim().eq_ignore_ascii_case("FullscreenMode"))
                    .unwrap_or(false)
        })
    };
    if !has_fullscreen_mode {
        shooter_updates.push(("FullscreenMode", "1".to_string()));
    }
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

    let flush_missing = |dst: &mut Vec<String>, sec: u8, seen: &mut HashSet<String>| {
        let updates = if sec == 1 { &shooter_updates } else { &sg_updates };
        for (k, v) in updates {
            if seen.insert(k.to_ascii_lowercase()) {
                dst.push(format!("{k}={v}"));
            }
        }
    };

    for raw in clean_src.replace("\r\n", "\n").lines() {
        let tr = raw.trim();
        if tr.starts_with('[') && tr.ends_with(']') {
            if cur_sec == 1 && !wrote_shooter {
                flush_missing(&mut out, 1, &mut seen_shooter);
                wrote_shooter = true;
            } else if cur_sec == 2 && !wrote_sg {
                flush_missing(&mut out, 2, &mut seen_sg);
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
        flush_missing(&mut out, 1, &mut seen_shooter);
    } else if cur_sec == 2 && !wrote_sg {
        flush_missing(&mut out, 2, &mut seen_sg);
    }
    if !saw_shooter {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
            out.push(String::new());
        }
        out.push(SEC_SHOOTER.to_string());
        flush_missing(&mut out, 1, &mut seen_shooter);
    }
    if !saw_sg {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) {
            out.push(String::new());
        }
        out.push(SEC_SG.to_string());
        flush_missing(&mut out, 2, &mut seen_sg);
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
    for (suffix, tsr_pct_mul, tsr_sc_div) in [
        ("@0", 0.70f32, 4u32),
        ("@1", 0.80f32, 3u32),
        ("@2", 0.90f32, 2u32),
        ("@3", 1.00f32, 1u32),
        ("@Cine", 1.00f32, 1u32),
    ] {
        add(&format!("[AntiAliasingQuality{suffix}]"));
        add(&format!("; Upscaler={}", p.upscaler.label()));
        add("r.AntiAliasingMethod=4");
        add("r.TemporalAA.Upsampling=1");
        let graded_tsr_pct = ((p.tsr_history_pct as f32 * tsr_pct_mul).round() as u32)
            .clamp(100, p.tsr_history_pct.max(100));
        let graded_tsr_sc = (p.tsr_sample_count / tsr_sc_div).clamp(4, p.tsr_sample_count.max(4));
        add(&format!("r.TSR.History.ScreenPercentage={graded_tsr_pct}"));
        add(&format!("r.TSR.History.R11G11B10={r11}"));
        add(&format!("r.TSR.History.UpdateQuality={}", p.tsr_update_quality));
        add(&format!("r.ViewTextureMipBias.Offset={:.3}", p.view_mip_bias_offset));
        add(&format!("r.TSR.History.SampleCount={graded_tsr_sc}"));
        add("r.TSR.ShadingRejection.Flickering=1");
        add(&format!("r.TSR.ShadingRejection.Flickering.Period={}", p.tsr_flicker_period));
        add(&format!("r.TSR.ShadingRejection.ExposureOffset={:.1}", p.tsr_exposure_offset));
        add(&format!("r.TSR.ShadingRejection.TileOverscan={}", p.tsr_tile_overscan));
        add(&format!("r.TSR.ShadingRejection.SampleCount={}", p.tsr_rejection_samples));
        add(&format!("r.TSR.RejectionAntiAliasingQuality={}", p.tsr_rejection_aa_quality));
        add(&format!("r.TSR.Velocity.WeightClampingSampleCount={}", p.tsr_velocity_clamp_samples));
        add(&format!("r.TSR.Velocity.HoleFill={}", u8::from(p.tsr_velocity_hole_filling)));
        add("r.TSR.Resurrection=1");
        add(&format!("r.TSR.AsyncCompute={tsr_async}"));
        add("");
    }
    let snap_po2 = |v: u32, choices: &[u32]| -> u32 {
        *choices.iter().min_by_key(|&&c| c.abs_diff(v)).unwrap_or(&choices[0])
    };
    for (suffix, _ds_mul, atlas_pct, budget_pct, vsm_pct, wpo_pct, refl_ds_add) in [
        ("@0", 2u32, 50u32, 40u32, 40u32, 50u32, 2u32),
        ("@1", 1u32, 65u32, 60u32, 60u32, 70u32, 1u32),
        ("@2", 1u32, 85u32, 80u32, 80u32, 85u32, 1u32),
        ("@3", 1u32, 100u32, 100u32, 100u32, 100u32, 0u32),
        ("@Cine", 1u32, 100u32, 100u32, 100u32, 100u32, 0u32),
    ] {
        let g_atlas = snap_po2((p.lumen_atlas_px as u64 * atlas_pct as u64 / 100) as u32, &[1024, 2048, 4096, 8192]);
        let g_budget = ((p.lumen_trace_budget as u64 * budget_pct as u64) / 100)
            .clamp(24, p.lumen_trace_budget.max(24) as u64) as u32;
        let g_oct = match suffix {
            "@0" => p.lumen_trace_oct_res.min(4),
            "@1" => p.lumen_trace_oct_res.min(6),
            "@2" => p.lumen_trace_oct_res.min(8),
            _ => p.lumen_trace_oct_res,
        };
        let g_ds = snap_po2(p.lumen_probe_ds, &[8, 16, 32]);
        let g_card_dens = ((p.lumen_card_texel_density as u64 * budget_pct as u64) / 100)
            .clamp(30, p.lumen_card_texel_density.max(30) as u64) as u32;
        let g_vsm_pages = ((((p.vsm_physical_pages as u64 * vsm_pct as u64) / 100) / 64) * 64)
            .clamp(256, p.vsm_physical_pages.max(256) as u64) as u32;
        let g_smrt = match suffix {
            "@0" => 1u32,
            "@1" => p.vsm_smrt_rays.min(2),
            "@2" => p.vsm_smrt_rays.min(4),
            _ => p.vsm_smrt_rays,
        };
        let g_wpo = ((p.foliage_wpo_disable_dist as u64 * wpo_pct as u64) / 100)
            .clamp(600, p.foliage_wpo_disable_dist.max(600) as u64) as u32;
        let g_fol_lod = (p.foliage_lod_scale * (wpo_pct as f32 / 100.0)).clamp(0.35, p.foliage_lod_scale.max(0.35));
        let g_refl_ds = snap_po2(p.lumen_refl_ds.saturating_add(if suffix == "@0" { refl_ds_add } else { 0 }).min(4), &[1, 2, 4]);
        let g_refl_rough = (p.lumen_refl_max_rough * (budget_pct as f32 / 100.0))
            .clamp(0.15, p.lumen_refl_max_rough.max(0.15));
        add(&format!("[GlobalIlluminationQuality{suffix}]"));
        add(&format!("r.Lumen.ScreenProbeGather.DownsampleFactor={g_ds}"));
        add(&format!("r.Lumen.ScreenProbeGather.TracingOctahedronResolution={g_oct}"));
        add(&format!("r.Lumen.ScreenProbeGather.AdaptiveProbeAllocationFraction={:.2}", p.lumen_adaptive_probe_frac));
        add(&format!("r.Lumen.TraceMeshSDFs={}", u8::from(p.lumen_trace_mesh_sdfs)));
        add(&format!("r.LumenScene.Heightfield.MaxTracingSteps={}", p.lumen_heightfield_steps));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution={}", p.lumen_radiance_probe_res));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.GridResolution={}", p.lumen_rad_cache_grid_res));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget={g_budget}"));
        add(&format!("r.LumenScene.SurfaceCache.AtlasSize={g_atlas}"));
        add(&format!("r.LumenScene.SurfaceCache.CardMaxResolution={}", p.lumen_card_max_res));
        add(&format!("r.LumenScene.SurfaceCache.CardTexelDensityScale={g_card_dens}"));
        add(&format!("r.LumenScene.SurfaceCache.CardCaptureFactor={:.2}", p.lumen_card_capture_factor));
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.ClipmapWorldExtent={}", p.lumen_rad_cache_extent_cm));
        add(&format!("r.LumenScene.FarField={}", u8::from(p.lumen_far_field && matches!(suffix, "@2" | "@3" | "@Cine"))));
        add(&format!("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount={:.2}", p.lumen_fast_update_amount));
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
        add(&format!("r.Lumen.Reflections.DownsampleFactor={g_refl_ds}"));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTrace={g_refl_rough:.2}"));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage={:.2}", p.lumen_refl_foliage_max_rough));
        add(&format!("r.Lumen.Reflections.SmoothBias={:.2}", p.lumen_refl_smooth_bias));
        add(&format!("r.Lumen.Reflections.BilateralFilter={}", u8::from(p.lumen_refl_bilateral_filter)));
        add(&format!("r.Lumen.Reflections.ScreenSpaceReconstruction={}", u8::from(p.lumen_refl_ssr_reconstruct)));
        add(&format!("r.Lumen.Reflections.ScreenSpaceReconstruction.RoughnessScale={:.2}", p.lumen_refl_ssr_rough_scale));
        add(&format!("r.Lumen.Reflections.Temporal.DistanceThreshold={:.3}", p.lumen_refl_temporal_dist_thresh));
        add(&format!("r.Lumen.TranslucencyReflections.FrontLayer.Allow={}", u8::from(p.lumen_trans_front_layer)));
        add("");
        add(&format!("[ShadowQuality{suffix}]"));
        add(&format!("r.Shadow.Virtual.MaxPhysicalPages={g_vsm_pages}"));
        add("r.Shadow.Virtual.Cache.StaticSeparate=1");
        add(&format!("r.Shadow.Virtual.Cache.InvalidateUseHZB={}", u8::from(p.vsm_invalidate_use_hzb)));
        add(&format!("r.Shadow.Virtual.Cache.MaxLightAgeSinceLastRequest={}", p.vsm_max_light_age));
        add(&format!("r.Shadow.RadiusThreshold={:.3}", p.shadow_radius_thresh));
        add(&format!("r.Shadow.Virtual.OnePassProjection={}", u8::from(p.vsm_one_pass_proj)));
        add(&format!("r.Shadow.Virtual.ResolutionLodBiasLocal={:.2}", p.vsm_lod_bias_local));
        add(&format!("r.Shadow.Virtual.ResolutionLodBiasDirectional={:.2}", p.vsm_lod_bias_dir));
        add(&format!("r.Shadow.Virtual.ResolutionLodBiasLocalMoving={:.2}", p.vsm_lod_bias_local_moving));
        add(&format!("r.Shadow.Virtual.ResolutionLodBiasDirectionalMoving={:.2}", p.vsm_lod_bias_dir_moving));
        add(&format!("r.Shadow.Virtual.SMRT.MaxRayAngleFromLight={:.2}", p.vsm_max_ray_angle_deg));
        add(&format!("r.Shadow.Virtual.SMRT.RayCountDirectional={g_smrt}"));
        add(&format!("r.Shadow.Virtual.SMRT.AdaptiveRayCount={}", u8::from(p.vsm_smrt_adaptive)));
        add(&format!("r.Shadow.Virtual.SMRT.TexelDitherScaleDirectional={:.1}", p.vsm_smrt_dither_scale));
        add("");
        add(&format!("[FoliageQuality{suffix}]"));
        add(&format!("r.WPO.DisableDistance={g_wpo}"));
        add("r.Shadow.Virtual.Clipmap.WPODisableDistance=1");
        add(&format!("r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias={}", p.vsm_wpo_disable_lod_bias));
        add(&format!("foliage.LODDistanceScale={g_fol_lod:.2}"));
        add(&format!("foliage.MinimumScreenSize={:.3}", p.foliage_min_screen_size));
        add("");
        // Remaining 5 UE 5.5 Scalability Groups graded monotonically & hard-capped to VRAM-safe ceilings
        let (vd_mul, fx_steps_div, pp_bloom_cap, tex_pool_pct, aniso_cap) = match suffix {
            "@0" => (0.65f32, 2u32, 1u32, 65u64, 4u32),
            "@1" => (0.80f32, 1u32, 2u32, 80u64, 8u32),
            "@2" => (0.90f32, 1u32, 2u32, 90u64, 12u32),
            _ => (1.00f32, 1u32, 4u32, 100u64, 16u32),
        };
        add(&format!("[ViewDistanceQuality{suffix}]"));
        add(&format!("r.ViewDistanceScale={:.2}", (p.view_distance_scale * vd_mul).clamp(0.5, 1.5)));
        add(&format!("r.HLOD.DistanceScale={:.2}", (p.hlod_distance_scale * vd_mul).clamp(0.5, 1.5)));
        add(&format!("r.LandscapeLODDistributionScale={:.2}", (p.landscape_lod_dist_scale * vd_mul).clamp(0.5, 1.5)));
        add(&format!("r.SkeletalMeshLODBias={}", if suffix == "@0" { p.skeletal_mesh_lod_bias.max(1) } else { p.skeletal_mesh_lod_bias }));
        add(&format!("r.StaticMeshLODDistanceScale={:.2}", if suffix == "@0" { 1.35 } else if suffix == "@1" { 1.15 } else { 1.00 }));
        add("");
        add(&format!("[EffectsQuality{suffix}]"));
        add(&format!("r.VolumetricCloud={}", u8::from(p.volumetric_clouds)));
        add(&format!("r.VolumetricRenderTarget.Mode={}", p.cloud_rt_mode));
        add("r.VolumetricCloud.EmptySpaceSkipping=1");
        add(&format!("r.VolumetricCloud.StepSizeOnZeroConservativeDensity={:.1}", p.cloud_empty_space_step));
        add(&format!("r.VolumetricCloud.SampleMinCount={}", p.cloud_sample_min));
        add(&format!("r.VolumetricCloud.DistanceToSampleMaxCount={:.1}", p.cloud_dist_max));
        add(&format!("r.VolumetricCloud.ViewRaySampleMaxCount={}", (p.cloud_ray_steps / fx_steps_div).max(8)));
        add(&format!("r.VolumetricCloud.ShadowMap.SpatialFiltering={}", u8::from(p.cloud_shadow_spatial_filter)));
        add(&format!("r.VolumetricCloud.SkyAO.Filtering={}", u8::from(p.cloud_sky_ao_filter)));
        add(&format!("r.SkyLight.RealTimeReflectionCapture.TimeSlice={}", u8::from(p.skylight_capture_timeslice)));
        add(&format!("fx.Niagara.Scalability.TotalConcurrentEmitterBudget={:.1}", p.niagara_concurrent_emitter_budget));
        add(&format!("fx.MaxNiagaraGPUParticlesSpawnPerFrame={}", p.niagara_max_gpu_spawn));
        add(&format!("r.VolumetricFog={}", u8::from(p.volumetric_fog)));
        add(&format!("r.VolumetricFog.ConservativeDepth={}", u8::from(p.fog_conservative_depth)));
        add(&format!("r.VolumetricFog.InjectShadowedLightsSeparately={}", u8::from(p.fog_inject_sep_lights)));
        add(&format!("r.VolumetricFog.Jitter={}", u8::from(p.fog_jitter)));
        add("r.SkyAtmosphere.FastSkyLUT=1");
        add(&format!("r.SkyAtmosphere.SampleCountMax={}", (p.sky_sample_max / fx_steps_div).max(16)));
        add(&format!("r.SkyAtmosphere.AerialPerspectiveLUT.Width={}", p.sky_aerial_lut_w));
        add(&format!("r.TranslucencyLightingVolumeDim={}", (p.translucency_vol_dim / fx_steps_div).max(24)));
        add("fx.Niagara.AllowComputeShaders=1");
        add("");
        add(&format!("[PostProcessQuality{suffix}]"));
        add("r.MotionBlurQuality=0");
        add("r.SceneColorFringeQuality=0");
        add("r.LensFlareQuality=0");
        add("r.DepthOfFieldQuality=0");
        add(&format!("r.BloomQuality={}", p.bloom_quality.min(pp_bloom_cap)));
        add(&format!("r.GTAO.Downsample={}", p.gtao_downsample));
        add(&format!("r.SSS.HalfRes={}", u8::from(p.sss_half_res)));
        add(&format!("r.SSS.Checkerboard={}", u8::from(p.sss_checkerboard)));
        add(&format!("r.GTAO.ThicknessBlend={:.2}", p.gtao_thickness_blend));
        add("r.Tonemapper.GrainQuantization=1");
        add("r.FilmGrain=0");
        add(&format!("r.Tonemapper.Sharpen={:.2}", p.tonemap_sharpen));
        add("");
        add(&format!("[ShadingQuality{suffix}]"));
        add(&format!("r.Water.SingleLayer.Reflection={}", u8::from(p.water_single_layer_refl)));
        add(&format!("r.Water.SingleLayer.DepthPrepass={}", u8::from(p.water_depth_prepass)));
        add(&format!("r.Water.SingleLayer.TiledComposite={}", u8::from(p.water_tiled_composite)));
        add(&format!("r.Water.SingleLayer.RefractionDownsampleFactor={}", if suffix == "@0" { 2 } else { p.water_refract_ds }));
        add(&format!("r.Water.SingleLayer.VSMFiltering={}", u8::from(p.water_vsm_filter)));
        add(&format!("r.LightMaxDrawDistanceScale={:.2}", (p.light_max_draw_dist * vd_mul).clamp(0.5, 1.5)));
        add(&format!("r.SkyAtmosphere.AerialPerspectiveLUT.FastApplyOnOpaque={}", u8::from(p.sky_aerial_fast_opaque)));
        add("r.ContactShadows=1");
        add("");
        add(&format!("[TextureQuality{suffix}]"));
        add("r.Streaming.LimitPoolSizeToVRAM=1");
        add("r.Streaming.UseFixedPoolSize=1");
        let capped_pool = ((p.streaming_pool_mb as u64 * tex_pool_pct) / 100).max(512).min(p.streaming_pool_mb as u64);
        add(&format!("r.Streaming.PoolSize={capped_pool}"));
        add(&format!("r.MaxAnisotropy={}", p.max_anisotropy.min(aniso_cap)));
        add(&format!("r.VT.PoolSizeScale={:.2}", p.vt_pool_scale));
        add("");
    }
    add(ARK_MANAGED_END);
    let mut s = lines.join("\r\n");
    s.push_str("\r\n");
    s
}


pub(crate) fn has_exact_ini_line(txt: &str, expect: &str) -> bool {
    txt.lines().any(|l| l.trim().eq_ignore_ascii_case(expect))
}

pub(crate) fn has_exact_ini_line_in_section(txt: &str, section: &str, expect: &str) -> bool {
    let mut in_sec = false;
    for l in txt.lines() {
        let t = l.trim();
        if t.starts_with('[') && t.ends_with(']') {
            in_sec = t.eq_ignore_ascii_case(section);
            continue;
        }
        if in_sec && t.eq_ignore_ascii_case(expect) {
            return true;
        }
    }
    false
}

pub(crate) fn has_active_ini_prefix(txt: &str, prefix_lc: &str) -> bool {
    txt.lines().any(|l| {
        let t = l.trim();
        !t.starts_with(';') && t.to_ascii_lowercase().starts_with(prefix_lc)
    })
}

pub(crate) fn has_active_ini_key_ci(txt: &str, key_lc: &str) -> bool {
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

pub(crate) fn has_active_ini_kv_ci(txt: &str, key_lc: &str, val_lc: &str) -> bool {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArkCvarMut {
    StartupOnly,
    RuntimeSafe,
}

/// Classifies a UE 5.5 CVar for safe live console execution (`~`) without restarting ASA.
pub fn classify_ark_cvar_mutability(key: &str) -> ArkCvarMut {
    let kl = key.trim().to_ascii_lowercase();
    if kl.contains("atlassize")
        || kl.contains("r11g11b10")
        || kl.contains("iodispatcher")
        || kl.contains("psoprecach")
        || kl.contains("hardwareraytracing")
        || kl == "r.createshadersonload"
        || kl == "s.asyncloadingthreadenabled"
        || kl == "s.eventdrivenloaderenabled"
        || kl == "r.rhitransientresourceallocator"
        || kl == "r.rdg.transientallocator"
        || kl == "r.allowmultithreadedshadercreation"
        || kl == "r.shaderpipelinecache.enabled"
        || kl == "r.nanite.streaming.numinitialrootpages"
        || kl == "gc.creategcclusters"
        || kl == "gc.actorclusteringenabled"
        || kl == "gc.blueprintclusteringenabled"
        || kl == "p.chaos.enableasyncinitbody"
        || kl.starts_with("r.d3d12.")
        || kl.starts_with("d3d12.")
        || kl.starts_with("r.pso.")
    {
        ArkCvarMut::StartupOnly
    } else {
        ArkCvarMut::RuntimeSafe
    }
}

/// Builds 5 zero-restart, strictly `RuntimeSafe`, policy-compliant `|`-chained console strips.
pub fn build_ark_live_console_presets(p: &ArkBoostPlan) -> Vec<(&'static str, String)> {
    let filter_safe = |pairs: &[(&str, String)]| -> String {
        pairs
            .iter()
            .filter(|(k, _)| classify_ark_cvar_mutability(k) == ArkCvarMut::RuntimeSafe)
            .filter(|(k, v)| {
                let vl = v.trim().to_ascii_lowercase();
                !(p.policy == ArkPolicyMode::MultiplayerSafe
                    && ((k.eq_ignore_ascii_case("r.fog") && matches!(vl.as_str(), "0" | "0.0" | "false"))
                        || k.eq_ignore_ascii_case("grass.densityScale")
                        || k.eq_ignore_ascii_case("grass.sizeScale")
                        || k.eq_ignore_ascii_case("r.DynamicGlobalIlluminationMethod")
                        || k.eq_ignore_ascii_case("p.AsyncInterpolationMultiplier")))
            })
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let combat: Vec<(&str, String)> = vec![
        ("r.VolumetricCloud", "0".into()),
        ("r.VolumetricFog", "0".into()),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", "1".into()),
        ("r.Shadow.Virtual.Cache.MaxLightAgeSinceLastRequest", "2".into()),
        ("r.Lumen.Reflections.MaxRoughnessToTrace", "0.20".into()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount", "0.85".into()),
        ("r.Water.SingleLayer.TiledComposite", "1".into()),
        ("r.WPO.DisableDistance", "1800".into()),
        ("fx.MaxNiagaraGPUParticlesSpawnPerFrame", "200000".into()),
    ];
    let balanced: Vec<(&str, String)> = vec![
        ("r.VolumetricCloud", u8::from(p.volumetric_clouds).to_string()),
        ("r.VolumetricRenderTarget.Mode", p.cloud_rt_mode.to_string()),
        ("r.VolumetricFog", u8::from(p.volumetric_fog).to_string()),
        ("r.VolumetricFog.ConservativeDepth", "1".into()),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", p.vsm_smrt_rays.to_string()),
        ("r.Water.SingleLayer.TiledComposite", "1".into()),
        ("r.Lumen.Reflections.ScreenSpaceReconstruction", "1".into()),
        ("r.WPO.DisableDistance", p.foliage_wpo_disable_dist.to_string()),
    ];
    let cave: Vec<(&str, String)> = vec![
        ("r.VolumetricCloud", "0".into()),
        ("r.VolumetricFog", "1".into()),
        ("r.VolumetricFog.GridPixelSize", "24".into()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount", "0.90".into()),
        ("r.LumenScene.Radiosity.UpdateFactor", "64".into()),
        ("r.SkyAtmosphere.SampleCountMax", "16".into()),
        ("r.LightMaxDrawDistanceScale", "0.85".into()),
        ("r.Water.SingleLayer.RefractionDownsampleFactor", "2".into()),
    ];
    let scenic: Vec<(&str, String)> = vec![
        ("r.VolumetricCloud", "1".into()),
        ("r.VolumetricCloud.ViewRaySampleMaxCount", p.cloud_ray_steps.max(48).to_string()),
        ("r.VolumetricCloud.ShadowMap.SpatialFiltering", "1".into()),
        ("r.VolumetricFog", "1".into()),
        ("r.VolumetricFog.ConservativeDepth", "1".into()),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", p.vsm_smrt_rays.max(4).to_string()),
        ("r.Lumen.Reflections.MaxRoughnessToTrace", format!("{:.2}", p.lumen_refl_max_rough.max(0.50))),
        ("r.Water.SingleLayer.TiledComposite", "1".into()),
        ("r.WPO.DisableDistance", p.foliage_wpo_disable_dist.max(4000).to_string()),
    ];
    let physics_combat: Vec<(&str, String)> = vec![
        ("p.Chaos.Solver.Sleep.PartialIslandSleep", "1".into()),
        ("p.Chaos.Clustering.PerAdvanceBreaksAllowed", "8".into()),
        ("p.RigidBodyNode", "0".into()),
        ("p.ClothPhysics", "0".into()),
        ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", "2.5".into()),
        ("fx.MaxNiagaraGPUParticlesSpawnPerFrame", "150000".into()),
    ];
    vec![
        ("combat", filter_safe(&combat)),
        ("physics_combat", filter_safe(&physics_combat)),
        ("balanced", filter_safe(&balanced)),
        ("cave", filter_safe(&cave)),
        ("scenic", filter_safe(&scenic)),
    ]
}

/// Formats BattlEye-safe zero-restart live console preset strips (optionally filtered by name).
pub fn format_ark_live_console_presets(p: &ArkBoostPlan, preset_filter: Option<&str>) -> String {
    let all = build_ark_live_console_presets(p);
    let flt = preset_filter
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "all")
        .map(|s| if s == "physics" { "physics_combat".to_string() } else { s });
    let mut out = String::new();
    let _ = writeln!(out, "=== ArkBoost v{ARK_BOOST_VERSION} — Zero-Restart Live Console Strips ===");
    let _ = writeln!(
        out,
        "Policy: {} | All commands verified RuntimeSafe (paste into ASA console `~`)",
        p.policy.label()
    );
    let mut matched = 0usize;
    for (name, strip) in all {
        if let Some(ref f) = flt {
            if !name.eq_ignore_ascii_case(f) {
                continue;
            }
        }
        matched += 1;
        let lbl = match name {
            "combat" => "Combat_1%Low",
            "physics_combat" => "Physics_Combat",
            "balanced" => "AnyON_Balanced",
            "cave" => "Cave_Biolume",
            _ => "Scenic_Epic",
        };
        let _ = writeln!(out, "\n[{lbl}] ({name})\n{strip}");
    }
    if matched == 0 {
        let _ = writeln!(out, "No preset matched filter — valid: combat | physics_combat | balanced | cave | scenic | all");
    }
    out
}

/// Cross-vendor driver & upscaler parity audit across NVIDIA RTX, AMD Radeon & Intel Arc.
pub fn audit_vendor_driver_parity(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Cross-Vendor Driver & Upscaler Parity ===");
    let _ = writeln!(
        s,
        "GPU: {} [{}] | Upscaler={} | SepTrans={} | UpscaleQ={} | HW_RT={}",
        audit.gpu_name,
        match audit.gpu_vendor {
            GpuVendor::Nvidia => "NVIDIA",
            GpuVendor::Amd => "AMD",
            GpuVendor::Intel => "Intel",
            GpuVendor::Other => "Other",
        },
        plan.upscaler.label(),
        plan.tsr_separate_translucency,
        plan.upscale_quality_level,
        plan.lumen_hw_raytracing
    );
    match audit.gpu_vendor {
        GpuVendor::Nvidia => {
            let _ = writeln!(s, "  [INFO] NVAPI DRS  : isolated ArkAscended.exe profile (`ark_boost nv-drs`)");
            let _ = writeln!(s, "  [{}] Reflex     : enable={} boost={}", if plan.use_reflex { "PASS" } else { "INFO" }, plan.use_reflex, plan.reflex_boost);
            let _ = writeln!(s, "  [{}] DX Flip/VRR: set={} (`ark_boost dx-prefs --set`)", if audit.dx_flip_vrr_pref_set { "PASS" } else { "WARN" }, audit.dx_flip_vrr_pref_set);
            let _ = writeln!(s, "  [PASS] ShaderCache: {} dir(s) | {} sep_trans={}", audit.shader_cache_dirs.len(), plan.upscaler.slug().to_ascii_uppercase(), plan.tsr_separate_translucency);
        }
        GpuVendor::Amd => {
            let _ = writeln!(s, "  [{}] ReBAR/SAM  : {}", if audit.rebar_warning { "WARN" } else { "PASS" }, if audit.rebar_warning { "Check BIOS Smart Access Memory" } else { "No restriction detected" });
            let _ = writeln!(s, "  [{}] DX Flip/VRR: set={} (`ark_boost dx-prefs --set`)", if audit.dx_flip_vrr_pref_set { "PASS" } else { "WARN" }, audit.dx_flip_vrr_pref_set);
            let _ = writeln!(s, "  [INFO] Anti-Lag/FG: Recommend AMD Anti-Lag 2 + FreeSync; FSR3 sep_trans={}", plan.tsr_separate_translucency);
            let _ = writeln!(s, "  [PASS] ShaderCache: {} dir(s) (DXCache/VkCache)", audit.shader_cache_dirs.len());
        }
        GpuVendor::Intel => {
            let _ = writeln!(s, "  [{}] ReBAR (Arc): {}", if audit.rebar_warning { "WARN" } else { "PASS" }, if audit.rebar_warning { "ENABLE Resizable BAR in BIOS (huge UE 5.5 gain)" } else { "OK" });
            let _ = writeln!(s, "  [{}] DX Flip/VRR: set={} (`ark_boost dx-prefs --set`)", if audit.dx_flip_vrr_pref_set { "PASS" } else { "WARN" }, audit.dx_flip_vrr_pref_set);
            let _ = writeln!(s, "  [INFO] XeSS/OptiFl: XeSS recommended on Arc; sep_trans={}", plan.tsr_separate_translucency);
            let _ = writeln!(s, "  [PASS] ShaderCache: {} dir(s) (Intel ShaderCache)", audit.shader_cache_dirs.len());
        }
        GpuVendor::Other => {
            let _ = writeln!(s, "  [INFO] Generic DX12: use TSR + `ark_boost dx-prefs --set`");
        }
    }
    let _ = writeln!(
        s,
        "  [PASS] HighPerfGPU : set={} (`ark_boost gpu-pref --set`)",
        audit.high_perf_gpu_pref_set
    );
    s
}

/// Read-only dry-run diff comparing existing INI files in `cfg_dir` against the solved plan.
pub fn preview_ark_ini_diff(cfg_dir: &Path, plan: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Dry-Run INI Diff Preview ===");
    let _ = writeln!(s, "Config Dir: {} (read-only preview; no files modified)", cfg_dir.display());
    for (name, target_kind) in [
        ("Engine.ini", 0u8),
        ("GameUserSettings.ini", 1u8),
        ("Scalability.ini", 2u8),
    ] {
        let p = cfg_dir.join(name);
        let cur = if p.is_file() {
            ark_read_ini_lossy(&p).unwrap_or_default()
        } else {
            String::new()
        };
        let next = match target_kind {
            0 => patch_ark_engine_ini(&cur, plan),
            1 => patch_ark_game_user_settings(&cur, plan),
            _ => build_ark_scalability_ini(plan),
        };
        let kv_map = |txt: &str| -> std::collections::BTreeMap<String, (String, String)> {
            let mut m = std::collections::BTreeMap::new();
            let mut sec = String::new();
            for raw in txt.lines() {
                let tr = raw.trim();
                if tr.is_empty() || tr.starts_with(';') {
                    continue;
                }
                if tr.starts_with('[') && tr.ends_with(']') {
                    sec = tr.to_ascii_lowercase();
                    continue;
                }
                if let Some((k, v)) = tr.split_once('=') {
                    let key_id = format!("{sec}|{}", k.trim().to_ascii_lowercase());
                    m.insert(key_id, (k.trim().to_string(), v.trim().to_string()));
                }
            }
            m
        };
        let before = kv_map(&cur);
        let after = kv_map(&next);
        let mut added = 0usize;
        let mut changed = 0usize;
        let mut stripped = 0usize;
        let mut samples: Vec<String> = Vec::new();
        for (id, (k, av)) in &after {
            match before.get(id) {
                None => {
                    added += 1;
                    if samples.len() < 6 {
                        samples.push(format!("  + {k}={av}"));
                    }
                }
                Some((_, bv)) if bv != av => {
                    changed += 1;
                    if samples.len() < 6 {
                        samples.push(format!("  ~ {k}: {bv} -> {av}"));
                    }
                }
                _ => {}
            }
        }
        for (id, (k, bv)) in &before {
            if !after.contains_key(id) {
                stripped += 1;
                if samples.len() < 6 {
                    samples.push(format!("  - {k}={bv}"));
                }
            }
        }
        let _ = writeln!(
            s,
            "\n[{name}] exists={} | +{added} added | ~{changed} changed | -{stripped} stripped",
            p.is_file()
        );
        for line in samples {
            let _ = writeln!(s, "{line}");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ark_boost_core::{
        apply_ark_fast_load_override, solve_ark_boost_plan_opts, ArkGpuTier, ArkRtMode,
        ArkSolveOpts,
    };

    #[test]
    fn ark_smoothness_scalability_tsr_sync_and_quality_fixes() {
        let a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4060 Laptop GPU".into(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 8_192,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            tier: ArkGpuTier::Tier2ApuMid6Gb,
            async_compute_safe: true,
            ..Default::default()
        };
        let mut p = solve_ark_boost_plan_opts(
            &a,
            &ArkSolveOpts {
                rt_mode: ArkRtMode::SoftwarePt,
                tsr_turbo: true,
                ..Default::default()
            },
        );
        // Gameplay streaming budgets stay tight (<= 4.5 ms)
        assert!(p.stream_async_time_limit_ms <= 4.5 && p.stream_async_time_limit_ms >= 1.5);
        assert!(p.d3d12_max_frame_latency == 1 || p.d3d12_max_frame_latency == 2);
        let eng = patch_ark_engine_ini("", &p);
        for req in [
            "gc.FlushStreamingOnGC=0",
            "gc.AllowParallelGC=1",
            "gc.MinDesiredObjectsPerSubTask=128",
            "gc.IncrementalBeginDestroyTimeLimit=0.002",
            "D3D12.MaximumFrameLatency=",
            "r.FilmGrain=0",
            "r.EyeAdaptation.ExponentialTransitionDistance=1.5",
            "r.AmbientOcclusionRadiusScale=0.85",
            "r.Shadow.Virtual.SMRT.TexelDitherScaleLocal=1.0",
        ] {
            assert!(eng.contains(req), "missing {req}");
        }
        // Scalability.ini MUST respect dynamic Turbo-TSR fields (no hardcoded UpdateQuality=3!)
        let scl = build_ark_scalability_ini(&p);
        assert!(scl.contains(&format!("r.TSR.History.UpdateQuality={}", p.tsr_update_quality)));
        assert!(!scl.contains("r.TSR.History.UpdateQuality=3\r\n"));
        assert!(scl.contains(&format!("r.TSR.ShadingRejection.TileOverscan={}", p.tsr_tile_overscan)));
        assert!(scl.contains(&format!("r.TSR.ShadingRejection.SampleCount={}", p.tsr_rejection_samples)));
        assert!(scl.contains(&format!("r.TSR.RejectionAntiAliasingQuality={}", p.tsr_rejection_aa_quality)));
        assert!(scl.contains(&format!("r.TSR.Velocity.WeightClampingSampleCount={}", p.tsr_velocity_clamp_samples)));
        assert!(scl.contains("r.Tonemapper.GrainQuantization=1") && scl.contains("r.FilmGrain=0"));

        // --fast-load unlocks burst streaming caps
        apply_ark_fast_load_override(&mut p, true);
        assert!((p.stream_async_time_limit_ms - 10.0).abs() < 0.01);
        assert!(p.fast_load);
    }

    #[test]
    fn ark_cross_pollinated_cvars_cave_flicker_and_turbo_sharpen() {
        use crate::ark_boost_core::{solve_ark_boost_plan_opts, ArkRtMode, ArkSolveOpts, ArkUpscaler};
        let a = ArkHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 6144,
            ram_mb: 16384,
            display_w: 1920,
            display_h: 1080,
            display_hz: 120.0,
            hdr10_active: false,
            est_tflops: 9.0,
            ..Default::default()
        };
        let p = solve_ark_boost_plan_opts(
            &a,
            &ArkSolveOpts {
                upscaler: ArkUpscaler::Tsr,
                rt_mode: ArkRtMode::SoftwarePt,
                tsr_turbo: true,
                map_hint: Some("Aberration_WP".to_string()),
                ..Default::default()
            },
        );
        assert!((p.tsr_flicker_max_luma - 2.5).abs() < 0.01);
        assert!(p.tonemap_sharpen > 0.0 && p.tonemap_sharpen <= 0.55, "sharpen={}", p.tonemap_sharpen);
        assert!(p.lumen_radiosity_update >= 16, "rad_upd={}", p.lumen_radiosity_update);
        assert!(p.lumen_card_capture_factor >= 32.0, "cap_fac={}", p.lumen_card_capture_factor);
        assert!(p.lumen_card_texel_density >= 60, "tex_dens={}", p.lumen_card_texel_density);
        assert!(p.lumen_rad_cache_extent_cm <= 4000, "extent={}", p.lumen_rad_cache_extent_cm);
        let eng = patch_ark_engine_ini("", &p);
        for req in [
            "FX.AllowAsyncTick=1",
            "fx.Niagara.SystemSimulation.BatchGPUTickSubmit=1",
            "fx.Niagara.DebugDraw.Enabled=0",
            "p.Chaos.Solver.Collision.UseIncrementalManifolds=1",
            "p.Chaos.Solver.Joint.ShockPropagation=1",
            "p.Chaos.Solver.Joint.UseLinearSolver=1",
            "r.RHICmdUseParallelAlgorithms=1",
            "r.RHICmdBufferWriteLocks=1",
            "r.Streaming.UseBackgroundThreadPool=1",
            "r.ShaderPipelineCache.BatchSize=50",
            "r.TSR.Velocity.HoleFill=1",
            "r.VolumetricRenderTarget.Mode=",
        ] {
            assert!(eng.contains(req), "missing ARK CVar {req}");
        }
        assert!(!eng.contains("p.Chaos.Solver.Deterministic="), "Deterministic must not be emitted in MP-safe mode");
        assert!(!eng.contains("r.TSR.ShadingRejection.Flickering.MaxLuminance="));
        let scl = build_ark_scalability_ini(&p);
        assert!(!scl.contains("r.TSR.ShadingRejection.Flickering.MaxLuminance="));

        // Verify all GUI live-preset rec_keys resolve to real console presets.
        for rec_key in ["combat", "physics_combat", "scenic", "cave", "balanced"] {
            let txt = format_ark_live_console_presets(&p, Some(rec_key));
            assert!(!txt.contains("No preset matched"), "unmatched preset key {rec_key}: {txt}");
        }

        // Verify vsm_max_ray_angle_deg monotonicity (Tier1 <= Tier2 <= Tier4).
        let mk_tier = |name: &str, vram: u64, tf: f32| ArkHostAudit {
            gpu_name: name.to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: vram,
            live_vram_budget_mb: vram.saturating_sub(512),
            ram_mb: 32_768,
            est_tflops: tf,
            display_w: 1920,
            display_h: 1080,
            display_hz: 120.0,
            ..Default::default()
        };
        let p_t1 = solve_ark_boost_plan_opts(&mk_tier("NVIDIA GTX 1050", 2_048, 1.9), &ArkSolveOpts::default());
        let p_t2 = solve_ark_boost_plan_opts(&mk_tier("NVIDIA RTX 4050", 6_144, 9.0), &ArkSolveOpts::default());
        let p_t4 = solve_ark_boost_plan_opts(&mk_tier("NVIDIA RTX 4090", 24_576, 82.6), &ArkSolveOpts::default());
        assert!(p_t1.vsm_max_ray_angle_deg <= p_t2.vsm_max_ray_angle_deg + 1e-6);
        assert!(p_t2.vsm_max_ray_angle_deg <= p_t4.vsm_max_ray_angle_deg + 1e-6);
    }
}

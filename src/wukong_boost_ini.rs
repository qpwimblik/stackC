//! WukongBoost v3.5.0 — Crash-Safe UE5.0/5.1 INI Patcher, UTF-16/UTF-8 BOM-Safe Reader,
//! Real Wukong `GSGameUserSettings` + Quote-Aware `UISettingData` (`Rtx`+`RtxLevel`) Patcher,
//! Borderless-Safe ScRGB HDR10, `[ConsoleVariables]` Dedup, Deep SW Lumen/Volumetric/TSR Parity,
//! Harmonic Chaos `PhysicsSettings`, Po2 10-Group × 5-Tier `Scalability.ini`, Dry-Run Diff with
//! CVar Mutability Tagging, Runtime-Safe Live Console Presets, Drift Guard & Unclosed-Block-Safe Restore.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 2`: `crate::deep_io`, `crate::wukong_boost_core`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::deep_io::{write_atomic_bytes, write_atomic_str};
use crate::wukong_boost_core::{
    GpuVendor, WbFrameGenMode, WbFullRtLevel, WukongBoostMode, WukongBoostPlan, WukongGpuTier,
    WukongUpscaler, WUKONG_BOOST_VERSION,
};

/// Reads an INI file handling UTF-16 LE/BE BOM, BOM-less UTF-16 LE, UTF-8 BOM, and lossy UTF-8.
/// Returns `Ok("")` only for `NotFound`; propagates real permission/lock errors.
pub fn wb_read_ini_lossy(path: &Path) -> Result<String, String> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let u16s: Vec<u16> = bytes[2..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        return Ok(String::from_utf16_lossy(&u16s));
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let u16s: Vec<u16> = bytes[2..].chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
        return Ok(String::from_utf16_lossy(&u16s));
    }
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Ok(String::from_utf8_lossy(&bytes[3..]).into_owned());
    }
    if bytes.len() >= 4 && bytes.len() % 2 == 0 {
        let half = bytes.len() / 2;
        let zero_odd = bytes.iter().skip(1).step_by(2).filter(|&&b| b == 0).count();
        let zero_even = bytes.iter().step_by(2).filter(|&&b| b == 0).count();
        if zero_odd * 100 > half * 35 && zero_odd > zero_even * 2 {
            let u16s: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            return Ok(String::from_utf16_lossy(&u16s));
        }
        if zero_even * 100 > half * 35 && zero_even > zero_odd * 2 {
            let u16s: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
            return Ok(String::from_utf16_lossy(&u16s));
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_ini_section_header(tr: &str) -> Option<&str> {
    if !tr.starts_with('[') {
        return None;
    }
    let close = tr.find(']')?;
    let tail = tr[close + 1..].trim();
    if tail.is_empty() || tail.starts_with(';') || tail.starts_with('#') {
        Some(&tr[..=close])
    } else {
        None
    }
}

fn last_key_val_in_section<'a>(text: &'a str, target_sec: &str, target_key: &str) -> Option<&'a str> {
    let mut in_sec = false;
    let mut last: Option<&'a str> = None;
    for raw in text.lines() {
        let tr = raw.trim();
        if tr.is_empty() || tr.starts_with(';') || tr.starts_with('#') {
            continue;
        }
        if let Some(hdr) = parse_ini_section_header(tr) {
            in_sec = hdr.eq_ignore_ascii_case(target_sec);
            continue;
        }
        if in_sec {
            if let Some((k, v)) = tr.split_once('=') {
                if k.trim().eq_ignore_ascii_case(target_key) {
                    last = Some(v.trim());
                }
            }
        }
    }
    last
}
const MANAGED_BEGIN: &str = "; >>> wukong_boost managed >>>";
const MANAGED_END: &str = "; <<< wukong_boost managed <<<";
const PHYS_MANAGED_BEGIN: &str = "; >>> wukong_boost physics managed >>>";
const PHYS_MANAGED_END: &str = "; <<< wukong_boost physics managed <<<";

/// Exact 19-key UE5.0 `IConsoleCommand` & cook-time shader-permutation blocklist.
pub const FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS: &[&str] = &[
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
    "p.AsyncSceneEnabled",
    "r.LumenScene.Lighting.UpdateFactor",
    "r.Water.SingleLayer.ShadersSupportVSMFiltering",
];

#[derive(Clone, Debug, Default)]
pub struct WukongApplyReport {
    pub config_dir: String,
    pub engine_backup: bool,
    pub gus_backup: bool,
    pub scalability_backup: bool,
    pub readonly_cleared: usize,
    pub settings_written: usize,
}

#[derive(Clone, Debug, Default)]
pub struct WukongDriftReport {
    pub files_present: usize,
    pub drifted: bool,
    pub reasons: Vec<String>,
}

pub fn build_wukong_engine_cvars(p: &WukongBoostPlan) -> Vec<(&'static str, String)> {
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
        ("D3D12.PSO.DriverOptimizedDiskCache", "1".to_string()),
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
        ("r.CreateShadersOnLoad", "1".to_string()),
        ("r.ShaderPipelineCache.Enabled", "1".to_string()),
        ("r.ShaderPipelineCache.BatchTime", if p.fast_load { "24.0" } else { "16.0" }.to_string()),
        ("r.ShaderPipelineCache.BatchSize", "50".to_string()),
        ("r.ShaderPipelineCache.PrecompileBatchTime", if p.fast_load { "24.0" } else { "16.0" }.to_string()),
        ("r.RDG.TransientAllocator", "1".to_string()),
        ("r.RDG.AsyncCompute", async_val.to_string()),
        ("r.RDG.CullPasses", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("r.RDG.MergeRenderPasses", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("r.RDG.ParallelSetup", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("r.RDG.ParallelExecute", if p.rdg_cull_merge_parallel { "1" } else { "0" }.to_string()),
        ("D3D12.CommandListBatchingMode", if p.d3d12_cmd_batch_discard { "1" } else { "0" }.to_string()),
        ("D3D12.AllowDiscardResources", if p.d3d12_cmd_batch_discard { "1" } else { "0" }.to_string()),
        ("r.Streaming.LimitPoolSizeToVRAM", "1".to_string()),
        ("r.Streaming.UseFixedPoolSize", "1".to_string()),
        ("r.Streaming.PoolSize", p.streaming_pool_mb.to_string()),
        ("r.Streaming.MaxTempMemoryAllowed", p.streaming_temp_mb.to_string()),
        ("r.Streaming.DefragDynamicBounds", "1".to_string()),
        ("r.Streaming.HLODStrategy", "2".to_string()),
        ("r.Streaming.FramesForFullUpdate", "5".to_string()),
        ("r.Streaming.AmortizeCPUToGPUCopy", if p.stream_amortize_copy { "1" } else { "0" }.to_string()),
        ("r.Streaming.MaxNumTexturesToStreamPerFrame", p.stream_max_tex_per_frame.to_string()),
        ("r.Streaming.NumStaticComponentsProcessedPerFrame", p.stream_static_comp_per_frame.to_string()),
        ("r.Streaming.UseBackgroundThreadPool", "1".to_string()),
        ("r.Streaming.HiddenPrimitiveScale", format!("{:.2}", p.stream_hidden_prim_scale)),
        ("r.Streaming.FullyLoadUsedTextures", "0".to_string()),
        ("r.Nanite.Streaming.StreamingPoolSize", p.nanite_pool_mb.to_string()),
        ("r.Nanite.Streaming.BandwidthLimit", format!("{:.1}", p.nanite_bw_limit_mb_s)),
        ("r.Nanite.Streaming.AsyncCompute", if p.nanite_stream_async { "1" } else { "0" }.to_string()),
        ("r.Nanite.Streaming.NumInitialRootPages", "256".to_string()),
        ("r.Nanite.AllowAsyncCompute", async_val.to_string()),
        ("r.Nanite.MaxPixelsPerEdge", format!("{:.2}", p.nanite_max_px_per_edge)),
        ("r.VRS.Enable", if p.vrs_contrast_adaptive { "1" } else { "0" }.to_string()),
        ("r.VRS.EnableImage", if p.vrs_contrast_adaptive { "1" } else { "0" }.to_string()),
        ("r.VRS.ContrastAdaptiveShading", if p.vrs_contrast_adaptive { "1" } else { "0" }.to_string()),
        ("r.VRS.ContrastAdaptiveShading.Conservative", if p.vrs_contrast_adaptive && p.vrs_conservative { "1" } else { "0" }.to_string()),
        ("r.VT.PoolSizeScale", format!("{:.2}", p.vt_pool_scale)),
        ("r.VT.MaxUploadsPerFrame", p.vt_max_uploads.to_string()),
        ("r.VT.MaxTilesProducedPerFrame", p.vt_max_tiles_per_frame.to_string()),
        ("r.VT.FeedbackFactor", p.vt_feedback_factor.to_string()),
        ("r.MipMapLODBias", format!("{:.3}", p.mip_lod_bias)),
        ("r.ViewTextureMipBias.Offset", format!("{:.3}", p.view_mip_bias_offset)),
        ("r.ViewTextureMipBias.Quantization", "1024".to_string()),
        ("r.MaxAnisotropy", p.max_anisotropy.to_string()),
        ("s.AsyncLoadingThreadEnabled", "1".to_string()),
        ("s.EventDrivenLoaderEnabled", "1".to_string()),
        ("s.AsyncLoadingTimeLimit", format!("{:.1}", p.stream_async_time_limit_ms)),
        ("s.PriorityAsyncLoadingExtraTime", format!("{:.1}", p.stream_priority_extra_ms)),
        ("s.LevelStreamingActorsUpdateTimeLimit", format!("{:.1}", p.stream_actors_update_ms)),
        ("s.UnregisterComponentsTimeLimit", format!("{:.1}", p.stream_unreg_comp_ms)),
        ("s.LevelStreamingComponentsRegistrationGranularity", p.level_stream_reg_granularity.to_string()),
        ("s.LevelStreamingComponentsUnregistrationGranularity", p.level_stream_unreg_granularity.to_string()),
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
        ("au.streamcache.ForceBlockForLoad", "0".to_string()),
        ("au.DisableParallelSourceProcessing", "0".to_string()),
        ("au.MaxChannels", p.audio_max_channels.to_string()),
        ("r.RHICmdBypass", "0".to_string()),
        ("r.RHICmdUseParallelAlgorithms", "1".to_string()),
        ("r.RHICmdBufferWriteLocks", "1".to_string()),
        ("r.ParallelBasePass", "1".to_string()),
        ("r.ParallelShadows", "1".to_string()),
        ("r.ParallelShadowsNonWholeScene", "1".to_string()),
        ("r.ParallelInitViews", "1".to_string()),
        ("r.ParallelTranslucency", "1".to_string()),
        ("r.ParallelVelocity", "1".to_string()),
        ("r.OcclusionCullParallelPrimFetch", if p.occlusion_parallel_prim_fetch { "1" } else { "0" }.to_string()),
        ("r.MeshDrawCommands.DynamicInstancing", if p.mesh_draw_dynamic_instancing { "1" } else { "0" }.to_string()),
        ("r.MeshDrawCommands.UseCachedMeshDrawCommands", if p.mesh_draw_use_cached { "1" } else { "0" }.to_string()),
        ("r.HZBOcclusion", "1".to_string()),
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
        ("r.DynamicRes.OperationMode", if p.dynamic_res_enabled { "2" } else { "0" }.to_string()),
        ("r.DynamicRes.MinScreenPercentage", p.dyn_res_min_pct.to_string()),
        ("r.DynamicRes.MaxScreenPercentage", p.dyn_res_max_pct.to_string()),
        ("r.DynamicRes.FrameTimeBudget", format!("{:.2}", p.dyn_res_budget_ms)),
        ("r.Lumen.ScreenProbeGather.ScreenTraces", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.SpatialFilterProbes", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.MaxRoughnessToEvaluateRoughSpecular", format!("{:.2}", p.lumen_rough_spec_max_rough)),
        ("r.Lumen.ScreenProbeGather.TracingOctahedronResolution", p.lumen_trace_oct_res.to_string()),
        ("r.Lumen.ScreenProbeGather.AdaptiveProbeAllocationFraction", format!("{:.2}", p.lumen_adaptive_probe_frac)),
        ("r.Lumen.ScreenProbeGather.StochasticInterpolation", if p.lumen_stochastic_interp { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.FullResolutionJitterWidth", format!("{:.2}", p.lumen_jitter_width)),
        ("r.Lumen.ScreenProbeGather.Temporal.DistanceThreshold", format!("{:.3}", p.lumen_temporal_dist_thresh)),
        ("r.Lumen.ScreenProbeGather.TwoSidedFoliageBackfaceDiffuse", if p.lumen_foliage_backface { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO", if p.lumen_diffuse_ssao { "0" } else { "1" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.BentNormal", if p.lumen_srao_bent_normal { "1" } else { "0" }.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.DownsampleFactor", p.lumen_srao_downsample.to_string()),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.Temporal", if p.lumen_srao_temporal { "1" } else { "0" }.to_string()),
        ("r.Lumen.DiffuseIndirect.SSAO", if p.lumen_diffuse_ssao { "1" } else { "0" }.to_string()),
        ("r.Lumen.TraceMeshSDFs", if p.lumen_trace_mesh_sdfs { "1" } else { "0" }.to_string()),
        ("r.Lumen.TraceMeshSDFs.TraceDistance", format!("{:.1}", p.lumen_mesh_sdf_dist_cm)),
        ("r.LumenScene.DirectLighting.UpdateFactor", p.lumen_direct_lighting_update.to_string()),
        ("r.LumenScene.Radiosity.UpdateFactor", p.lumen_radiosity_update.to_string()),
        ("r.LumenScene.Radiosity.ProbeSpacing", p.lumen_radiosity_probe_spacing.to_string()),
        ("r.LumenScene.GlobalSDF.Resolution", p.lumen_global_sdf_res.to_string()),
        ("r.LumenScene.SurfaceCache.CardMaxResolution", p.lumen_card_max_res.to_string()),
        ("r.LumenScene.SurfaceCache.Feedback.MinPageHits", p.lumen_surface_min_hits.to_string()),
        ("r.LumenScene.SurfaceCache.MeshCardsMinSize", p.lumen_mesh_cards_min_size.to_string()),
        ("r.Lumen.TranslucencyVolume.GridPixelSize", p.lumen_translucency_grid_px.to_string()),
        ("r.Lumen.TranslucencyVolume.GridSizeZ", p.lumen_trans_grid_z.to_string()),
        ("r.Lumen.ScreenProbeGather.DownsampleFactor", p.lumen_probe_ds.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution", "16".to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget", p.lumen_trace_budget.to_string()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated", p.lumen_probe_accum.to_string()),
        ("r.Lumen.ScreenProbeGather.AsyncCompute", async_val.to_string()),
        ("r.Lumen.DiffuseIndirect.AsyncCompute", async_val.to_string()),
        ("r.Lumen.Reflections.ScreenTraces", "1".to_string()),
        ("r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations", p.lumen_refl_screen_steps.to_string()),
        ("r.Lumen.Reflections.BilateralFilter", if p.lumen_refl_bilateral_filter { "1" } else { "0" }.to_string()),
        ("r.Lumen.Reflections.Temporal.DistanceThreshold", format!("{:.3}", p.lumen_refl_temporal_dist_thresh)),
        ("r.Lumen.Reflections.DownsampleFactor", p.lumen_refl_ds.to_string()),
        ("r.Lumen.Reflections.MaxRoughnessToTrace", format!("{:.2}", p.lumen_refl_max_rough)),
        ("r.Lumen.Reflections.RadianceCache", "1".to_string()),
        ("r.Lumen.Reflections.Temporal", "1".to_string()),
        ("r.Lumen.Reflections.Temporal.MaxFramesAccumulated", p.lumen_refl_accum.to_string()),
        ("r.Lumen.Reflections.AsyncCompute", async_val.to_string()),
        ("r.Lumen.Reflections.SmoothBias", "0.25".to_string()),
        ("r.LumenScene.SurfaceCache.AtlasSize", p.lumen_atlas_px.to_string()),
        ("r.LumenScene.SurfaceCache.CardCaptureRefreshFraction", "0.125".to_string()),
        ("r.SSR.Quality", "0".to_string()),
        ("r.Shadow.Virtual.MaxPhysicalPages", p.vsm_physical_pages.to_string()),
        ("r.Shadow.Virtual.Cache.StaticSeparate", "1".to_string()),
        ("r.Shadow.Virtual.Cache.InvalidateUseHZB", if p.vsm_invalidate_use_hzb { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.Cache.MaxLightAgeSinceLastRequest", p.vsm_max_light_age.to_string()),
        ("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages", "0".to_string()),
        ("r.Shadow.Virtual.MarkCoarsePagesDirectional", if p.vsm_mark_coarse_pages { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.MarkCoarsePagesLocal", if p.vsm_mark_coarse_pages { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasLocal", "0.5".to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasDirectional", format!("{:.2}", p.vsm_lod_bias_dir)),
        ("r.Shadow.Virtual.ResolutionLodBiasDirectionalMoving", format!("{:.2}", p.vsm_lod_bias_dir_moving)),
        ("r.Shadow.Virtual.ResolutionLodBiasLocalMoving", format!("{:.2}", p.vsm_lod_bias_local_moving)),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", p.vsm_smrt_rays.to_string()),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayLocal", "2".to_string()),
        ("r.Shadow.Virtual.SMRT.AdaptiveRayCount", if p.vsm_smrt_adaptive { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.SMRT.TexelDitherScaleDirectional", format!("{:.1}", p.vsm_smrt_dither_scale)),
        ("r.Shadow.Virtual.SMRT.TexelDitherScaleLocal", "1.0".to_string()),
        ("r.WPO.DisableDistance", p.foliage_wpo_disable_dist.to_string()),
        ("foliage.LODDistanceScale", format!("{:.2}", p.foliage_lod_scale)),
        ("foliage.MinimumScreenSize", format!("{:.3}", p.foliage_min_screen_size)),
        ("r.Decal.FadeScreenSizeMult", format!("{:.2}", p.decal_fade_screen_size_mult)),
        ("r.VolumetricFog", if p.volumetric_fog { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog.GridPixelSize", p.fog_grid_px.to_string()),
        ("r.VolumetricFog.GridSizeZ", p.fog_grid_z.to_string()),
        ("r.VolumetricFog.TemporalReprojection", "1".to_string()),
        ("r.VolumetricFog.HistoryWeight", "0.9".to_string()),
        ("r.HairStrands.Enable", if p.hair_strands_enabled { "1" } else { "0" }.to_string()),
        ("r.HairStrands.LODMode", p.hair_lod_mode.to_string()),
        ("r.HairStrands.Visibility.MSAA.SamplePerPixel", p.hair_msaa_spp.to_string()),
        ("r.HairStrands.SkyLighting.SampleCount", p.hair_sky_samples.to_string()),
        ("r.HairStrands.DeepShadow.SuperSampling", "0".to_string()),
        ("r.HairStrands.Simulation", if p.hair_strands_enabled { "1" } else { "0" }.to_string()),
        ("r.HairStrands.Cluster.Culling", "1".to_string()),
        ("r.HairStrands.Interpolation.UseSingleGuide", if p.hair_use_single_guide { "1" } else { "0" }.to_string()),
        ("r.ContactShadows", "1".to_string()),
        ("r.AmbientOcclusion.Method", "1".to_string()),
        ("r.GTAO.UseNormals", "1".to_string()),
        ("r.GTAO.SpatialFilter", "1".to_string()),
        ("r.GTAO.ThicknessBlend", "0.5".to_string()),
        ("r.GTAO.Downsample", "1".to_string()),
        ("r.SubsurfaceScattering", "1".to_string()),
        ("r.SSS.HalfRes", "1".to_string()),
        ("r.SSS.Checkerboard", "2".to_string()),
        ("r.BloomQuality", "2".to_string()),
        ("r.Bloom.AsyncCompute", if p.bloom_async_compute { "1" } else { "0" }.to_string()),
        ("r.DepthOfFieldQuality", "1".to_string()),
        ("r.MotionBlurQuality", p.motion_blur_quality.to_string()),
        ("r.SceneColorFringeQuality", "0".to_string()),
        ("r.LensFlareQuality", "0".to_string()),
        ("r.Tonemapper.GrainQuantization", "1".to_string()),
        ("r.FilmGrain", "0".to_string()),
        ("r.EyeAdaptation.ExponentialTransitionDistance", "1.5".to_string()),
        ("r.AmbientOcclusionRadiusScale", "0.85".to_string()),
        ("r.Tonemapper.Sharpen", format!("{:.2}", p.tonemap_sharpen)),
        ("fx.Niagara.AllowComputeShaders", "1".to_string()),
        ("fx.Niagara.Scalability.GlobalBudgetCulling", "1".to_string()),
        ("fx.Niagara.UseGlobalFXBudget", "1".to_string()),
        ("fx.Niagara.Scalability.DistanceCulling", "1".to_string()),
        ("fx.Niagara.Scalability.VisibilityCulling", "1".to_string()),
        ("a.URO.Enable", "1".to_string()),
        ("a.URO.ForceInterpolation", "1".to_string()),
        ("p.Chaos.Solver.Collision.UseManifolds", "1".to_string()),
        ("p.Chaos.ImmPhys.Collision.UseManifolds", "1".to_string()),
        ("p.Chaos.Collision.ReuseMeshContactGenerator", "1".to_string()),
        ("p.Chaos.Collision.GenericMidPhase.Memo", "1".to_string()),
        ("p.Chaos.BroadPhase.MidPhaseRedistributionEnabled", "1".to_string()),
        ("p.Chaos.Collision.ConstraintPoolWarmItems", p.chaos_constraint_pool_warm.to_string()),
        ("p.Chaos.Solver.Sleep.Enabled", "1".to_string()),
        ("p.Chaos.Solver.UseISPC", "1".to_string()),
        ("p.Chaos.Joint.UseISPC", "1".to_string()),
        ("p.Chaos.Solver.Joint.UseSimd", "1".to_string()),
        ("p.Chaos.AABBTransform.ISPC", "1".to_string()),
        ("p.Chaos.MinParallelTaskSize", p.chaos_min_parallel_task_size.to_string()),
        ("p.ClothPhysics", if p.chaos_cloth_enabled { "1" } else { "0" }.to_string()),
        ("p.ClothPhysics.UseTaskThread", "1".to_string()),
        ("p.ClothPhysics.WaitForParallelClothTask", "0".to_string()),
        ("p.ChaosCloth.Solver.ParallelClothUpdate", "1".to_string()),
        ("p.ChaosCloth.Solver.ParallelClothPreUpdate", "1".to_string()),
        ("p.ChaosCloth.Solver.ParallelClothPostUpdate", "1".to_string()),
        ("p.ChaosCloth.Solver.MinParallelBatchSize", p.chaos_cloth_min_batch.to_string()),
        ("p.ChaosCloth.Solver.UseImprovedTimeStepSmoothing", "1".to_string()),
        ("p.RigidBodyNode", if p.chaos_rban_enabled { "1" } else { "0" }.to_string()),
        ("p.RigidBodyNode.MaxSubSteps", p.chaos_rban_substeps.to_string()),
        ("p.aabbtree.MaxProcessingTimePerSliceSeconds", format!("{:.4}", p.chaos_aabb_slice_sec)),
        ("a.ParallelAnimEvaluation", "1".to_string()),
        ("a.ParallelAnimUpdate", "1".to_string()),
        ("a.ParallelBlendPhysics", "1".to_string()),
        ("fx.Niagara.ForceAutoPooling", "1".to_string()),
        ("fx.MaxNiagaraGPUParticlesSpawnPerFrame",
            match p.tier {
                WukongGpuTier::Tier0Ultra1Tflop => "25000",
                WukongGpuTier::Tier1Budget2Tflop => "50000",
                WukongGpuTier::Tier2Mainstream6Gb => "100000",
                WukongGpuTier::Tier3UpperMid10Gb => "150000",
                WukongGpuTier::Tier4Enthusiast16Gb => "250000",
            }
            .to_string(),
        ),
        // v3.1.0 UE 5.0/5.1-safe IO Dispatcher & fast-loading CVars
        ("s.IoDispatcherBufferMemoryMB", p.io_disp_buffer_mb.to_string()),
        ("s.IoDispatcherBufferSizeKB", p.io_disp_buffer_kb.to_string()),
        ("s.IoDispatcherCacheSizeMB", p.io_disp_cache_mb.to_string()),
        ("s.IoDispatcherDecompressionWorkerCount", p.io_disp_decomp_workers.to_string()),
        ("s.IoDispatcherCanDecompressOnStarvation", if p.io_disp_decomp_on_starvation { "1" } else { "0" }.to_string()),
        ("s.IoDispatcherSortRequestsByOffset", if p.io_disp_sort_by_offset { "1" } else { "0" }.to_string()),
        ("s.ForceGCAfterLevelStreamedOut", if p.force_gc_after_stream_out { "1" } else { "0" }.to_string()),
        ("r.ShaderPipelineCache.LazyLoadShadersWhenPSOCacheIsPresent", "1".to_string()),
        // v3.1.0 Waste-free rendering, anti-stutter & D3D12 residency
        ("r.RenderTargetPoolMin", p.rt_pool_min_mb.to_string()),
        ("r.RenderTargetPool.AllowMultipleAliasing", if p.rt_pool_multi_alias { "1" } else { "0" }.to_string()),
        ("r.SkyLight.RealTimeReflectionCapture.TimeSlice", if p.skylight_capture_timeslice { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.OnePassProjection", if p.vsm_one_pass_proj { "1" } else { "0" }.to_string()),
        ("r.VolumetricFog.ConservativeDepth", if p.fog_conservative_depth { "1" } else { "0" }.to_string()),
        ("r.MeshDrawCommands.ParallelPassSetup", if p.parallel_prepass_post { "1" } else { "0" }.to_string()),
        ("r.ParallelPrePass", if p.parallel_prepass_post { "1" } else { "0" }.to_string()),
        ("D3D12.ResidencyManagement", if p.d3d12_residency_mgmt { "1" } else { "0" }.to_string()),
        ("D3D12.AdjustTexturePoolSizeBasedOnBudget", if p.d3d12_residency_mgmt { "1" } else { "0" }.to_string()),
        ("D3D12.TexturePoolOnlyAccountStreamableTexture", if p.d3d12_residency_mgmt { "1" } else { "0" }.to_string()),
        ("r.AllowMultiThreadedShaderCreation", "1".to_string()),
        // v3.2.0 Harmonic Chaos Physics, Deep Cloth/CCD/Destruction & Niagara spike guards
        ("p.Chaos.Solver.Iterations.Position", p.chaos_solver_iterations.to_string()),
        ("p.Chaos.Solver.Iterations.Velocity", p.chaos_pushout_iterations.to_string()),
        ("p.Chaos.Solver.Iterations.Projection", p.chaos_projection_iterations.to_string()),
        ("p.Chaos.Solver.Collision.SolverType", "1".to_string()),
        ("p.Chaos.Collision.CCD.UseTightBoundingBox", if p.chaos_ccd_tight_bbox { "1" } else { "0" }.to_string()),
        ("p.EnableFastOverlapCheck", "1".to_string()),
        ("p.Chaos.MaxNumWorkers", p.chaos_worker_threads.to_string()),
        ("p.Chaos.Solver.Sleep.PartialIslandSleep", if p.chaos_partial_island_sleep { "1" } else { "0" }.to_string()),
        ("p.Chaos.Clustering.PerAdvanceBreaksAllowed", p.chaos_per_advance_breaks.to_string()),
        ("p.Chaos.Clustering.BreakOnlyStrained", if p.chaos_break_only_strained { "1" } else { "0" }.to_string()),
        ("p.Chaos.GC.EnableRootProxyComponents", "1".to_string()),
        ("p.Chaos.DebugDraw.Enabled", "0".to_string()),
        ("p.aabbtree.DynamicTreeLeafEnlargePercent", "0.10".to_string()),
        ("p.aabbtree.DynamicTreeBoundingBoxPadding", "5.0".to_string()),
        ("p.Chaos.Solver.Collision.UseIncrementalManifolds", "1".to_string()),
        ("p.Chaos.Solver.Joint.ShockPropagation", "1".to_string()),
        ("p.Chaos.Solver.Joint.UseLinearSolver", "1".to_string()),
        ("p.Chaos.Solver.Deterministic", "0".to_string()),
        ("fx.Niagara.AsyncGpuTrace.GlobalSdfEnabled", if p.niagara_global_sdf_trace { "1" } else { "0" }.to_string()),
        ("FX.AllowAsyncTick", "1".to_string()),
        ("fx.Niagara.SystemSimulation.BatchGPUTickSubmit", "1".to_string()),
        ("fx.Niagara.DebugDraw.Enabled", "0".to_string()),
        ("r.Water.SingleLayer.DepthPrepass", "1".to_string()),
        ("r.Water.SingleLayer.RefractionDownsampleFactor", p.water_refract_ds.to_string()),
        ("r.Water.SingleLayer.VSMFiltering", if p.water_vsm_filter { "1" } else { "0" }.to_string()),
        ("r.Shadow.Virtual.Clipmap.WPODisableDistance", "1".to_string()),
        ("r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias", p.vsm_wpo_lod_bias.to_string()),
        ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", format!("{:.1}", p.niagara_emitter_budget)),
        // v3.4.0 Deep SW Lumen, TSR Clarity, VSM/Nanite Lock, Volumetric Clouds, SkyAtmosphere, Water & LOD
        ("r.Lumen.ScreenProbeGather.IrradianceFormat", p.lumen_irradiance_format.to_string()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount", format!("{:.2}", p.lumen_fast_update_amount)),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.MaxMultibounceAlbedo", format!("{:.2}", p.lumen_srao_max_albedo)),
        ("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength", format!("{:.2}", p.lumen_srao_foliage_strength)),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ClipmapWorldExtent", format!("{:.1}", p.lumen_rc_clipmap_extent)),
        ("r.Lumen.ScreenProbeGather.RadianceCache.GridResolution", p.lumen_rc_grid_res.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumFramesToKeepCachedProbes", p.lumen_rc_keep_frames.to_string()),
        ("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage", format!("{:.2}", p.lumen_refl_foliage_max_rough)),
        ("r.Lumen.Reflections.ScreenSpaceReconstruction", if p.lumen_refl_ss_recon { "1" } else { "0" }.to_string()),
        ("r.Lumen.Reflections.ScreenSpaceReconstruction.RoughnessScale", format!("{:.2}", p.lumen_refl_ss_rough_scale)),
        ("r.Lumen.TranslucencyReflections.FrontLayer.Allow", if p.lumen_trans_front_refl { "1" } else { "0" }.to_string()),
        ("r.Lumen.TranslucencyVolume.TraceFromVolume", "1".to_string()),
        ("r.LumenScene.FarField", if p.lumen_far_field { "1" } else { "0" }.to_string()),
        ("r.LumenScene.Heightfield.MaxTracingSteps", p.lumen_heightfield_steps.to_string()),
        ("r.LumenScene.SurfaceCache.CardCaptureFactor", format!("{:.2}", p.lumen_card_capture_factor)),
        ("r.LumenScene.SurfaceCache.CardTexelDensityScale", format!("{:.2}", p.lumen_card_texel_density)),
        ("r.TSR.Velocity.HoleFill", "1".to_string()),
        ("r.TSR.ShadingRejection.ExposureOffset", format!("{:.2}", p.tsr_exposure_offset)),
        ("r.Upscale.Quality", p.upscale_quality.to_string()),
        ("r.Nanite.VSMInvalidateOnLODDelta", "0".to_string()),
        ("r.Shadow.Virtual.SMRT.MaxRayAngleFromLight", format!("{:.3}", p.vsm_smrt_max_ray_angle)),
        ("r.Shadow.RadiusThreshold", format!("{:.3}", p.shadow_radius_threshold)),
        ("r.VolumetricCloud.EmptySpaceSkipping", "1".to_string()),
        ("r.VolumetricCloud.StepSizeOnZeroConservativeDensity", "2".to_string()),
        ("r.VolumetricCloud.SampleMinCount", p.cloud_sample_min.to_string()),
        ("r.VolumetricCloud.ViewRaySampleMaxCount", p.cloud_view_max_samples.to_string()),
        ("r.VolumetricCloud.DistanceToSampleMaxCount", format!("{:.1}", p.cloud_dist_max_samples)),
        ("r.VolumetricRenderTarget.Mode", p.cloud_rt_mode.to_string()),
        ("r.VolumetricCloud.ShadowMap.SpatialFiltering", "1".to_string()),
        ("r.VolumetricCloud.SkyAO.Filtering", "1".to_string()),
        ("r.SkyAtmosphere.FastSkyLUT", "1".to_string()),
        ("r.SkyAtmosphere.TransmittanceLUT.UseSmallFormat", if p.sky_transmittance_small_fmt { "1" } else { "0" }.to_string()),
        ("r.TranslucencyLightingVolumeDim", p.translucency_vol_dim.to_string()),
        ("r.SkyAtmosphere.AerialPerspectiveLUT.FastApplyOnOpaque", "1".to_string()),
        ("r.SkyAtmosphere.AerialPerspectiveLUT.Width", p.sky_aerial_lut_width.to_string()),
        ("r.SkyAtmosphere.SampleCountMax", format!("{:.1}", p.sky_sample_count_max)),
        ("r.VolumetricFog.Jitter", "1".to_string()),
        ("r.VolumetricFog.InjectShadowedLightsSeparately", if p.fog_inject_shadowed_sep { "1" } else { "0" }.to_string()),
        ("r.Water.SingleLayer.TiledComposite", "1".to_string()),
        ("r.Water.SingleLayer.Reflection", if p.water_reflection { "1" } else { "0" }.to_string()),
        ("r.ViewDistanceScale", format!("{:.2}", p.view_distance_scale)),
        ("r.HLOD.DistanceScale", format!("{:.2}", p.hlod_distance_scale)),
        ("r.SkeletalMeshLODBias", p.skeletal_mesh_lod_bias.to_string()),
        ("r.LandscapeLODDistributionScale", format!("{:.2}", p.landscape_lod_dist_scale)),
        ("r.LightMaxDrawDistanceScale", format!("{:.2}", p.light_max_draw_dist_scale)),
        ("r.pso.EnableAsyncCacheConsolidation", "1".to_string()),
        ("s.AsyncLoadingUseFullTimeLimit", if p.fast_load { "1" } else { "0" }.to_string()),
    ];
    if p.hdr10_mode {
        kvs.push(("r.AllowHDR", "1".to_string()));
        kvs.push(("r.HDR.EnableHDROutput", "1".to_string()));
        kvs.push(("r.HDR.Display.OutputDevice", "5".to_string()));
        kvs.push(("r.HDR.Display.ColorGamut", "2".to_string()));
        kvs.push(("r.HDR.UI.CompositeMode", "1".to_string()));
    }
    if p.chaos_async_physics {
        kvs.push(("p.AsyncInterpolationMultiplier", "2.0".to_string()));
    }
    if p.software_pt_active {
        kvs.push(("r.LumenScene.Radiosity", "1".to_string()));
        kvs.push(("r.LumenScene.Radiosity.Temporal", "1".to_string()));
    }
    if p.use_reflex && p.vendor == GpuVendor::Nvidia {
        let rm = if p.reflex_mode == 1 { "1" } else { "2" };
        kvs.push(("t.Streamline.Reflex.Enable", "1".to_string()));
        kvs.push(("t.Streamline.Reflex.Mode", rm.to_string()));
    }
    kvs
}

fn is_forbidden_or_conflicting_key(key: &str, plan: &WukongBoostPlan) -> bool {
    let kl = key.to_ascii_lowercase();
    FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS.iter().any(|f| f.eq_ignore_ascii_case(key))
        || kl.starts_with("r.ngx.dlss.")
        || kl == "r.streamline.dlssg.enable"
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
                | "p.chaos.solver.asyncinterpolationmultiplier"
                | "p.chaos.startvdrecording"
                | "a.forceparallelanimupdate"
                | "r.texturestreaming.usebackgroundthreadpool"
                | "r.tsr.velocity.holefilling"
                | "r.tsr.shadingrejection.flickering.maxluminance"
                | "r.lumen.screenprobegather.screentraces.hzbtraversal.fullresdepth"
                | "p.chaoscloth.enabletethers"
                | "p.chaoscloth.solver.uselegacywind"
                | "p.chaoscloth.solver.numsubsteps"
                | "p.chaoscloth.solver.maxnumiterations"
                | "p.chaos.solver.collision.allowmanifoldreuse"
                | "p.chaos.solver.collision.useshockpropagation"
                | "p.chaos.joint.uselinearsolver"
                | "p.rigidbodynode.space"
                | "fx.niagara.allowasynctick"
                | "r.streamline.reflex.mode"
                | "r.d3d12.enablepsocache"
                | "r.pso.precompile"
                | "r.rdg.asynccomputebudget"
                | "r.tsr.history.rejectionbias"
                | "r.rhitransientresourceallocator"
                | "r.parallelpostprocessing"
                | "r.streaming.overlapassetandlevelstreaming"
                | "r.shadow.virtual.cache.maxlightage"
                | "r.shadow.virtual.cache.maxpagestoevict"
                | "r.shadow.virtual.usereceivermask"
                | "r.tsr.thingeometrydetection"
                | "r.tsr.history.separatetranslucency"
                | "p.chaos.solver.collisionscratchuninitialized"
                | "p.chaos.enableasyncinitbody"
                | "p.chaos.solver.sleep.wakeonmovingonly"
                | "r.hairstrands.solver.substeps"
                | "r.hairstrands.solver.iterationcount"
                | "r.hairstrands.solver.collision"
                | "r.water.singlelayer.shaderssupportvsmfiltering"
        )
        || kl == "r.volumetriccloud.rendertarget.mode"
        || (!plan.hdr10_mode && (kl == "r.allowhdr" || kl.starts_with("r.hdr.")))
        || (!plan.use_reflex && kl.starts_with("t.streamline.reflex."))
        || (!plan.chaos_async_physics && kl == "p.asyncinterpolationmultiplier")
}

/// Patches Wukong `Engine.ini` (strips UTF-8 BOM, sanitizes forbidden keys in both
/// `[SystemSettings]` and `[ConsoleVariables]`, writes `[/Script/Engine.PhysicsSettings]`).
pub fn patch_wukong_engine_ini(src: &str, plan: &WukongBoostPlan) -> String {
    patch_wukong_engine_ini_counted(src, plan).0
}

fn patch_wukong_engine_ini_counted(src: &str, plan: &WukongBoostPlan) -> (String, usize) {
    let clean_src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let settings = build_wukong_engine_cvars(plan);
    let settings_len = settings.len();
    let settings_keys_lc: std::collections::HashSet<String> = settings
        .iter()
        .map(|(k, _)| k.to_ascii_lowercase())
        .collect();
    let phys_dedup_keys: [&str; 6] = [
        "bTickPhysicsAsync",
        "AsyncFixedTimeStepSize",
        "bSubstepping",
        "MaxSubstepDeltaTime",
        "MaxSubsteps",
        "MaxPhysicsDeltaTime",
    ];
    let phys_kvs: Vec<(&str, String)> = if plan.chaos_async_physics {
        vec![
            ("bTickPhysicsAsync", "True".to_string()),
            ("AsyncFixedTimeStepSize", format!("{:.6}", plan.phys_max_substep_dt)),
            ("bSubstepping", "False".to_string()),
            ("MaxPhysicsDeltaTime", format!("{:.6}", plan.phys_max_delta_time)),
        ]
    } else {
        vec![
            ("bTickPhysicsAsync", "False".to_string()),
            ("bSubstepping", "True".to_string()),
            ("MaxSubstepDeltaTime", format!("{:.6}", plan.phys_max_substep_dt)),
            ("MaxSubsteps", plan.phys_substeps.to_string()),
            ("MaxPhysicsDeltaTime", format!("{:.6}", plan.phys_max_delta_time)),
        ]
    };
    let mut out: Vec<String> = Vec::new();
    let mut in_sys = false;
    let mut in_cvars = false;
    let mut in_phys = false;
    let mut saw_sys = false;
    let mut saw_phys = false;
    let mut in_managed = false;
    let mut in_phys_managed = false;
    let mut written = false;
    let mut phys_written = false;

    let push_managed = |dst: &mut Vec<String>| {
        dst.push(MANAGED_BEGIN.to_string());
        for (k, v) in &settings { dst.push(format!("{k}={v}")); }
        dst.push(MANAGED_END.to_string());
    };
    let push_phys = |dst: &mut Vec<String>| {
        dst.push(PHYS_MANAGED_BEGIN.to_string());
        for (k, v) in &phys_kvs { dst.push(format!("{k}={v}")); }
        dst.push(PHYS_MANAGED_END.to_string());
    };

    for raw in clean_src.replace("\r\n", "\n").lines() {
        let tr = raw.trim();
        if tr == MANAGED_BEGIN { in_managed = true; continue; }
        if tr == MANAGED_END { in_managed = false; continue; }
        if tr == PHYS_MANAGED_BEGIN { in_phys_managed = true; continue; }
        if tr == PHYS_MANAGED_END { in_phys_managed = false; continue; }
        if tr.starts_with('[') && tr.ends_with(']') {
            in_managed = false;
            in_phys_managed = false;
            if in_sys && !written { push_managed(&mut out); written = true; }
            if in_phys && !phys_written { push_phys(&mut out); phys_written = true; }
            in_sys = tr.eq_ignore_ascii_case("[SystemSettings]");
            in_cvars = tr.eq_ignore_ascii_case("[ConsoleVariables]");
            in_phys = tr.eq_ignore_ascii_case("[/Script/Engine.PhysicsSettings]");
            if in_sys { saw_sys = true; }
            if in_phys { saw_phys = true; }
            out.push(raw.to_string());
            continue;
        }
        if in_managed || in_phys_managed { continue; }
        if in_sys || in_cvars {
            if let Some((k, _)) = tr.split_once('=') {
                let key = k.trim();
                if is_forbidden_or_conflicting_key(key, plan)
                    || settings_keys_lc.contains(&key.to_ascii_lowercase())
                {
                    continue;
                }
            }
        } else if in_phys {
            if let Some((k, _)) = tr.split_once('=') {
                let key = k.trim();
                if phys_dedup_keys.iter().any(|sk| sk.eq_ignore_ascii_case(key)) {
                    continue;
                }
            }
        }
        out.push(raw.to_string());
    }
    if in_sys && !written { push_managed(&mut out); }
    if in_phys && !phys_written { push_phys(&mut out); }
    if !saw_sys {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) { out.push(String::new()); }
        out.push("[SystemSettings]".to_string());
        push_managed(&mut out);
    }
    if !saw_phys {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) { out.push(String::new()); }
        out.push("[/Script/Engine.PhysicsSettings]".to_string());
        push_phys(&mut out);
    }
    let mut s = out.join("\r\n");
    s.push_str("\r\n");
    (s, settings_len)
}

/// Builds complete all-group (`9 + AA`) × all-tier (`@0..@Cine`) `Scalability.ini` so every
/// in-game setting benefits, while `AA Low` (`@0`) + `@Cine` remains the flagship synergy.
pub fn build_wb_all_tier_scalability_ini(p: &WukongBoostPlan) -> String {
    let async_val = if p.async_compute { "1" } else { "0" };
    let tsr_async = if p.async_compute { "3" } else { "0" };
    let r11 = if p.tsr_r11g11b10 { "1" } else { "0" };
    let mut lines: Vec<String> = Vec::new();
    let mut add = |l: &str| lines.push(l.to_string());

    add(MANAGED_BEGIN);
    let tiers = ["@0", "@1", "@2", "@3", "@Cine"];
    for suffix in tiers {
        add(&format!("[AntiAliasingQuality{suffix}]"));
        add("r.AntiAliasingMethod=4");
        add("r.TemporalAA.Upsampling=1");
        add(&format!("r.TSR.History.ScreenPercentage={}", p.tsr_history_pct));
        add(&format!("r.TSR.History.R11G11B10={r11}"));
        add(&format!("r.TSR.History.UpdateQuality={}", p.tsr_update_quality));
        add(&format!("r.TSR.History.SampleCount={}", p.tsr_sample_count));
        add("r.TSR.ShadingRejection.Flickering=1");
        add(&format!("r.TSR.ShadingRejection.Flickering.Period={}", p.tsr_flicker_period));
        add("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate=1");
        add(&format!("r.TSR.ShadingRejection.ExposureOffset={:.2}", p.tsr_exposure_offset));
        add(&format!("r.TSR.ShadingRejection.TileOverscan={}", p.tsr_tile_overscan));
        add(&format!("r.TSR.ShadingRejection.SampleCount={}", p.tsr_rejection_samples));
        add(&format!("r.TSR.RejectionAntiAliasingQuality={}", p.tsr_rejection_aa_quality));
        add(&format!("r.TSR.Velocity.WeightClampingSampleCount={}", p.tsr_velocity_clamp_samples));
        add("r.TSR.Velocity.Extrapolation=1");
        add("r.TSR.Velocity.HoleFill=1");
        add("r.TSR.Resurrection=1");
        add("r.TSR.Translucency.EnableResurrection=1");
        add(&format!("r.Upscale.Quality={}", p.upscale_quality));
        add(&format!("r.TSR.AsyncCompute={tsr_async}"));
        add("");
    }
    for (suffix, ds_mul, budget_div, atlas_div) in [("@0", 2, 2, 2), ("@1", 2, 2, 2), ("@2", 1, 1, 1), ("@3", 1, 1, 1), ("@Cine", 1, 1, 1)] {
        add(&format!("[GlobalIlluminationQuality{suffix}]"));
        add("r.Lumen.ScreenProbeGather.ScreenTraces=1");
        add("r.Lumen.ScreenProbeGather.SpatialFilterProbes=1");
        add(&format!("r.Lumen.ScreenProbeGather.IrradianceFormat={}", p.lumen_irradiance_format));
        add(&format!("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount={:.2}", p.lumen_fast_update_amount));
        add(&format!("r.Lumen.ScreenProbeGather.ShortRangeAO.MaxMultibounceAlbedo={:.2}", p.lumen_srao_max_albedo));
        add(&format!("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength={:.2}", p.lumen_srao_foliage_strength));
        add(&format!("r.LumenScene.DirectLighting.UpdateFactor={}", p.lumen_direct_lighting_update));
        add(&format!("r.LumenScene.Radiosity.UpdateFactor={}", p.lumen_radiosity_update));
        add(&format!("r.Lumen.ScreenProbeGather.DownsampleFactor={}", (p.lumen_probe_ds * ds_mul).min(64)));
        add("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution=16");
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget={}", (p.lumen_trace_budget / budget_div).max(48)));
        add(&format!("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated={}", p.lumen_probe_accum));
        add(&format!("r.Lumen.DiffuseIndirect.AsyncCompute={async_val}"));
        add(&format!("r.Lumen.ScreenProbeGather.AsyncCompute={async_val}"));
        add(&format!("r.LumenScene.SurfaceCache.AtlasSize={}", (p.lumen_atlas_px / atlas_div).max(1024)));
        add(&format!("r.LumenScene.SurfaceCache.CardCaptureFactor={:.2}", p.lumen_card_capture_factor));
        add("r.LumenScene.SurfaceCache.CardCaptureRefreshFraction=0.125");
        add("");
    }
    for (suffix, ds_mul) in [("@0", 2), ("@1", 2), ("@2", 1), ("@3", 1), ("@Cine", 1)] {
        add(&format!("[ReflectionQuality{suffix}]"));
        add("r.Lumen.Reflections.ScreenTraces=1");
        add(&format!("r.Lumen.Reflections.DownsampleFactor={}", (p.lumen_refl_ds * ds_mul).min(4)));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTrace={:.2}", p.lumen_refl_max_rough));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage={:.2}", p.lumen_refl_foliage_max_rough));
        add(&format!("r.Lumen.Reflections.ScreenSpaceReconstruction={}", if p.lumen_refl_ss_recon { 1 } else { 0 }));
        add(&format!("r.Lumen.Reflections.ScreenSpaceReconstruction.RoughnessScale={:.2}", p.lumen_refl_ss_rough_scale));
        add(&format!("r.Lumen.TranslucencyReflections.FrontLayer.Allow={}", if p.lumen_trans_front_refl { 1 } else { 0 }));
        add("r.Lumen.Reflections.RadianceCache=1");
        add("r.Lumen.Reflections.Temporal=1");
        add(&format!("r.Lumen.Reflections.Temporal.MaxFramesAccumulated={}", p.lumen_refl_accum));
        add(&format!("r.Lumen.Reflections.AsyncCompute={async_val}"));
        add("r.Lumen.Reflections.SmoothBias=0.25");
        add("r.SSR.Quality=0");
        add("");
    }
    for (suffix, vsm_div) in [("@0", 2), ("@1", 2), ("@2", 1), ("@3", 1), ("@Cine", 1)] {
        add(&format!("[ShadowQuality{suffix}]"));
        add(&format!("r.Shadow.Virtual.MaxPhysicalPages={}", (p.vsm_physical_pages / vsm_div).max(512)));
        add("r.Shadow.Virtual.Cache.StaticSeparate=1");
        add("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages=0");
        add("r.Shadow.Virtual.ResolutionLodBiasLocal=0.5");
        add("r.Nanite.VSMInvalidateOnLODDelta=0");
        add(&format!("r.Shadow.Virtual.SMRT.AdaptiveRayCount={}", u8::from(p.vsm_smrt_adaptive)));
        add(&format!("r.Shadow.Virtual.SMRT.MaxRayAngleFromLight={:.3}", p.vsm_smrt_max_ray_angle));
        add(&format!("r.Shadow.Virtual.SMRT.RayCountDirectional={}", p.vsm_smrt_rays));
        add("r.Shadow.Virtual.SMRT.SamplesPerRayLocal=2");
        add(&format!("r.Shadow.RadiusThreshold={:.3}", p.shadow_radius_threshold));
        add("r.ContactShadows=1");
        add("");
    }
    for (suffix, fog_add, z_div) in [("@0", 16, 2), ("@1", 8, 2), ("@2", 4, 1), ("@3", 0, 1), ("@Cine", 0, 1)] {
        add(&format!("[EffectsQuality{suffix}]"));
        add(&format!("r.VolumetricFog={}", u8::from(p.volumetric_fog)));
        add(&format!("r.VolumetricFog.GridPixelSize={}", (p.fog_grid_px + fog_add).min(48)));
        add(&format!("r.VolumetricFog.GridSizeZ={}", (p.fog_grid_z / z_div).max(24)));
        add("r.VolumetricFog.TemporalReprojection=1");
        add("r.VolumetricFog.HistoryWeight=0.9");
        add("r.VolumetricFog.Jitter=1");
        add("r.VolumetricCloud.EmptySpaceSkipping=1");
        add(&format!("r.VolumetricRenderTarget.Mode={}", p.cloud_rt_mode));
        add("r.SkyAtmosphere.FastSkyLUT=1");
        add("r.Water.SingleLayer.TiledComposite=1");
        add("r.SSS.HalfRes=1");
        add("r.SSS.Checkerboard=2");
        add(&format!("r.TranslucencyLightingVolumeDim={}", p.translucency_vol_dim));
        add("fx.Niagara.AllowComputeShaders=1");
        add("fx.Niagara.ForceAutoPooling=1");
        add(&format!("fx.Niagara.Scalability.TotalConcurrentEmitterBudget={:.1}", p.niagara_emitter_budget));
        add("");
    }
    for (suffix, fol_mul) in [("@0", 0.70f32), ("@1", 0.80), ("@2", 0.90), ("@3", 0.95), ("@Cine", 1.00)] {
        add(&format!("[FoliageQuality{suffix}]"));
        add(&format!("foliage.LODDistanceScale={:.2}", (p.foliage_lod_scale * fol_mul).clamp(0.45, 1.25)));
        add(&format!("r.WPO.DisableDistance={}", p.foliage_wpo_disable_dist));
        add(&format!("r.HairStrands.Enable={}", u8::from(p.hair_strands_enabled)));
        add(&format!("r.HairStrands.LODMode={}", p.hair_lod_mode));
        add(&format!("r.HairStrands.Visibility.MSAA.SamplePerPixel={}", p.hair_msaa_spp));
        add(&format!("r.HairStrands.SkyLighting.SampleCount={}", p.hair_sky_samples));
        add("r.HairStrands.DeepShadow.SuperSampling=0");
        add("");
    }
    for (suffix, pool_div) in [("@0", 2), ("@1", 2), ("@2", 1), ("@3", 1), ("@Cine", 1)] {
        add(&format!("[TextureQuality{suffix}]"));
        add("r.Streaming.LimitPoolSizeToVRAM=1");
        add("r.Streaming.UseFixedPoolSize=1");
        add(&format!("r.Streaming.PoolSize={}", (p.streaming_pool_mb / pool_div).max(512)));
        add(&format!("r.VT.PoolSizeScale={:.2}", p.vt_pool_scale));
        add(&format!("r.MaxAnisotropy={}", p.max_anisotropy));
        add("");
    }
    let cine_mesh_lod: f32 = if p.tier <= WukongGpuTier::Tier1Budget2Tflop {
        1.15
    } else if p.tier == WukongGpuTier::Tier2Mainstream6Gb {
        1.00
    } else {
        0.85
    };
    for (suffix, edge_add, lod_add) in [
        ("@0", 1.0f32, 0.35f32),
        ("@1", 0.75, 0.25),
        ("@2", 0.35, 0.15),
        ("@3", 0.15, 0.05),
        ("@Cine", 0.0, 0.0),
    ] {
        add(&format!("[ViewDistanceQuality{suffix}]"));
        add(&format!("r.Nanite.MaxPixelsPerEdge={:.2}", (p.nanite_max_px_per_edge + edge_add).min(3.5)));
        add(&format!("r.ViewDistanceScale={:.2}", p.view_distance_scale));
        add(&format!("r.HLOD.DistanceScale={:.2}", p.hlod_distance_scale));
        add(&format!("r.SkeletalMeshLODBias={}", p.skeletal_mesh_lod_bias));
        add(&format!("r.StaticMeshLODDistanceScale={:.2}", cine_mesh_lod + lod_add));
        add("");
    }
    for suffix in tiers {
        add(&format!("[PostProcessQuality{suffix}]"));
        add("r.BloomQuality=2");
        add("r.DepthOfFieldQuality=1");
        add(&format!("r.MotionBlurQuality={}", p.motion_blur_quality));
        add("r.SceneColorFringeQuality=0");
        add("r.LensFlareQuality=0");
        add("r.Tonemapper.GrainQuantization=1");
        add("r.FilmGrain=0");
        add(&format!("r.Tonemapper.Sharpen={:.2}", p.tonemap_sharpen));
        add("");
        add(&format!("[ShadingQuality{suffix}]"));
        add("r.AmbientOcclusion.Method=1");
        add("r.GTAO.UseNormals=1");
        add("r.GTAO.SpatialFilter=1");
        add("r.GTAO.ThicknessBlend=0.5");
        add("r.GTAO.Downsample=1");
        add("");
    }
    add(MANAGED_END);
    let mut s = lines.join("\r\n");
    s.push_str("\r\n");
    s
}

fn wb_escape_ui_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

/// Quote-aware patcher for Wukong's `UISettingData=(("Key", "Val"),...)` tuple map.
/// Safely handles values containing `(` or `)` inside quotes (e.g. `"Headphones (USB)"`),
/// stops at unquoted `)` so malformed tuples never consume the next tuple, and escapes `\`/`"`.
fn wb_patch_ui_setting_data(line: &str, updates: &[(&str, String)]) -> String {
    let mut entries: Vec<(String, String)> = Vec::new();
    let inner = line
        .trim()
        .split_once('=')
        .filter(|(k, _)| k.trim().eq_ignore_ascii_case("UISettingData"))
        .map(|(_, v)| v.trim())
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or("");
    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0usize;
    let parse_q = |pos: &mut usize| -> Option<String> {
        while *pos < chars.len() && chars[*pos] != '"' {
            if chars[*pos] == ')' { return None; }
            *pos += 1;
        }
        if *pos >= chars.len() { return None; }
        *pos += 1;
        let mut s = String::new();
        let mut esc = false;
        while *pos < chars.len() {
            let ch = chars[*pos];
            *pos += 1;
            if esc { s.push(ch); esc = false; continue; }
            if ch == '\\' { esc = true; continue; }
            if ch == '"' { return Some(s); }
            s.push(ch);
        }
        None
    };
    while i < chars.len() {
        if chars[i] == '(' {
            i += 1;
            if let (Some(k), Some(v)) = (parse_q(&mut i), parse_q(&mut i)) {
                entries.push((k, v));
            }
            let mut in_q = false;
            let mut esc = false;
            while i < chars.len() {
                let ch = chars[i];
                if esc { esc = false; i += 1; continue; }
                if ch == '\\' && in_q { esc = true; i += 1; continue; }
                if ch == '"' { in_q = !in_q; i += 1; continue; }
                if ch == ')' && !in_q { i += 1; break; }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    for (uk, uv) in updates {
        let mut found = false;
        let mut idx = 0usize;
        while idx < entries.len() {
            if entries[idx].0.eq_ignore_ascii_case(uk) {
                if !found {
                    entries[idx].1 = uv.clone();
                    found = true;
                    idx += 1;
                } else {
                    entries.remove(idx);
                }
            } else {
                idx += 1;
            }
        }
        if !found {
            entries.push(((*uk).to_string(), uv.clone()));
        }
    }
    let body: Vec<String> = entries
        .iter()
        .map(|(k, v)| format!("(\"{}\", \"{}\")", wb_escape_ui_str(k), wb_escape_ui_str(v)))
        .collect();
    format!("UISettingData=({})", body.join(","))
}

/// Patches REAL Wukong `GameUserSettings.ini` (`[/Script/GSGameSettings.GSGameUserSettings]`,
/// `UISettingData=(...)`, `[ScalabilityGroups]`, `[RayTracing]`, and `[GSRenderSetting]`).
pub fn patch_wukong_game_user_settings(src: &str, plan: &WukongBoostPlan) -> String {
    let clean_src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let norm = clean_src.replace("\r\n", "\n");
    let mut src_rx = 0u32;
    let mut src_ry = 0u32;
    for raw in norm.lines() {
        if let Some((k, v)) = raw.trim().split_once('=') {
            let kt = k.trim();
            if kt.eq_ignore_ascii_case("ResolutionSizeX") { src_rx = v.trim().parse::<u32>().unwrap_or(0); }
            else if kt.eq_ignore_ascii_case("ResolutionSizeY") { src_ry = v.trim().parse::<u32>().unwrap_or(0); }
        }
    }
    let (rw, rh) = if plan.mode != WukongBoostMode::Hdr4k30
        && src_rx >= 800
        && src_ry >= 600
        && src_rx <= plan.display_w
        && src_ry <= plan.display_h
    {
        (src_rx, src_ry)
    } else {
        (plan.display_w, plan.display_h)
    };
    let desired_w = (((rw as f32 * plan.scale_pct as f32) / 100.0).round() as u32).max(480);
    let desired_h = (((rh as f32 * plan.scale_pct as f32) / 100.0).round() as u32).max(270);

    let rt_code = plan.full_rt_level.code();
    let fg_val = if (plan.frame_gen == WbFrameGenMode::DlssG && plan.upscaler == WukongUpscaler::Dlss)
        || (plan.frame_gen == WbFrameGenMode::Fsr3Fg && plan.upscaler == WukongUpscaler::Fsr)
    {
        "1"
    } else {
        "0"
    };
    let mut ui_updates: Vec<(&str, String)> = vec![
        ("SuperResolutionSampling", plan.upscaler.code().to_string()),
        ("ImageQuality", desired_h.to_string()),
        ("InsertFrame", fg_val.to_string()),
        ("Rtx", if rt_code == 0 { "0" } else { "1" }.to_string()),
        ("RtxLevel", rt_code.max(1).to_string()),
        ("QualityLevel", "6".to_string()),
        ("AntiAliasing", "1".to_string()),
        ("ViewDistance", "5".to_string()),
        ("PostProcessing", "5".to_string()),
        ("ShadowQuality", "5".to_string()),
        ("TextureQuality", "5".to_string()),
        ("FxQuality", "5".to_string()),
        ("MaterialQuality", "5".to_string()),
        ("VegetationQuality", "5".to_string()),
        ("GlobalIllumination", "5".to_string()),
        ("ReflectionQuality", "5".to_string()),
        ("MotionBlur", plan.motion_blur_quality.to_string()),
        ("LowLatencyMode", if plan.use_reflex { "1" } else { "0" }.to_string()),
    ];
    let mut gs_kvs: Vec<(&str, String)> = vec![
        ("FrameRateLimit", format!("{:.6}", plan.fps_cap as f64)),
        ("DesiredScreenWidth", desired_w.to_string()),
        ("DesiredScreenHeight", desired_h.to_string()),
        ("LastUserConfirmedDesiredScreenWidth", desired_w.to_string()),
        ("LastUserConfirmedDesiredScreenHeight", desired_h.to_string()),
    ];
    if plan.mode == WukongBoostMode::Hdr4k30 {
        ui_updates.push(("Hdr", if plan.hdr10_mode { "1" } else { "0" }.to_string()));
        gs_kvs.push(("ResolutionSizeX", "3840".to_string()));
        gs_kvs.push(("ResolutionSizeY", "2160".to_string()));
        gs_kvs.push(("LastUserConfirmedResolutionSizeX", "3840".to_string()));
        gs_kvs.push(("LastUserConfirmedResolutionSizeY", "2160".to_string()));
        gs_kvs.push(("bUseHDRDisplayOutput", if plan.hdr10_mode { "True" } else { "False" }.to_string()));
    } else {
        if src_rx > plan.display_w || src_ry > plan.display_h {
            gs_kvs.push(("ResolutionSizeX", plan.display_w.to_string()));
            gs_kvs.push(("ResolutionSizeY", plan.display_h.to_string()));
            gs_kvs.push(("LastUserConfirmedResolutionSizeX", plan.display_w.to_string()));
            gs_kvs.push(("LastUserConfirmedResolutionSizeY", plan.display_h.to_string()));
        }
        if plan.hdr10_mode {
            ui_updates.push(("Hdr", "1".to_string()));
            gs_kvs.push(("bUseHDRDisplayOutput", "True".to_string()));
        } else {
            ui_updates.push(("Hdr", "0".to_string()));
            gs_kvs.push(("bUseHDRDisplayOutput", "False".to_string()));
        }
    }
    let scal_kvs: [(&str, String); 12] = [
        ("sg.ResolutionQuality", plan.scale_pct.to_string()),
        ("sg.ViewDistanceQuality", "4".to_string()),
        ("sg.AntiAliasingQuality", "0".to_string()),
        ("sg.ShadowQuality", "4".to_string()),
        ("sg.GlobalIlluminationQuality", "4".to_string()),
        ("sg.RayTracingQuality", rt_code.to_string()),
        ("sg.ReflectionQuality", "4".to_string()),
        ("sg.PostProcessQuality", "4".to_string()),
        ("sg.TextureQuality", "4".to_string()),
        ("sg.EffectsQuality", "4".to_string()),
        ("sg.FoliageQuality", "4".to_string()),
        ("sg.ShadingQuality", "4".to_string()),
    ];
    let rt_kvs: [(&str, String); 1] = [(
        "r.RayTracing.EnableInGame",
        if plan.full_rt_level == WbFullRtLevel::Off { "False" } else { "True" }.to_string(),
    )];
    let pool_kvs: [(&str, String); 1] = [("GSStreamingPoolSize", plan.streaming_pool_mb.to_string())];

    const SEC_GS: &str = "[/Script/GSGameSettings.GSGameUserSettings]";
    const SEC_SCAL: &str = "[ScalabilityGroups]";
    const SEC_RT: &str = "[RayTracing]";
    const SEC_POOL: &str = "[GSRenderSetting]";

    let mut out: Vec<String> = Vec::new();
    let mut section = String::new();
    let (mut saw_gs, mut saw_scal, mut saw_rt, mut saw_pool) = (false, false, false, false);
    let (mut w_gs, mut w_scal, mut w_rt, mut w_pool, mut w_ui) = (false, false, false, false, false);
    let flush = |sec: &str, dst: &mut Vec<String>, wgs: &mut bool, ws: &mut bool, wrt: &mut bool, wp: &mut bool, wui: &mut bool| {
        if sec.eq_ignore_ascii_case(SEC_GS) && !*wgs {
            if !*wui { dst.push(wb_patch_ui_setting_data("UISettingData=()", &ui_updates)); *wui = true; }
            for (k, v) in &gs_kvs { dst.push(format!("{k}={v}")); }
            *wgs = true;
        } else if sec.eq_ignore_ascii_case(SEC_SCAL) && !*ws {
            for (k, v) in &scal_kvs { dst.push(format!("{k}={v}")); }
            *ws = true;
        } else if sec.eq_ignore_ascii_case(SEC_RT) && !*wrt {
            for (k, v) in &rt_kvs { dst.push(format!("{k}={v}")); }
            *wrt = true;
        } else if sec.eq_ignore_ascii_case(SEC_POOL) && !*wp {
            for (k, v) in &pool_kvs { dst.push(format!("{k}={v}")); }
            *wp = true;
        }
    };

    for raw in norm.lines() {
        let tr = raw.trim();
        if let Some(hdr) = parse_ini_section_header(tr) {
            flush(&section, &mut out, &mut w_gs, &mut w_scal, &mut w_rt, &mut w_pool, &mut w_ui);
            section = hdr.to_string();
            if section.eq_ignore_ascii_case(SEC_GS) { saw_gs = true; }
            else if section.eq_ignore_ascii_case(SEC_SCAL) { saw_scal = true; }
            else if section.eq_ignore_ascii_case(SEC_RT) { saw_rt = true; }
            else if section.eq_ignore_ascii_case(SEC_POOL) { saw_pool = true; }
            out.push(raw.to_string());
            continue;
        }
        if section.eq_ignore_ascii_case(SEC_GS)
            && tr.split_once('=').is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("UISettingData"))
        {
            if !w_ui {
                out.push(wb_patch_ui_setting_data(tr, &ui_updates));
                w_ui = true;
            }
            continue;
        }
        if let Some((k, _)) = tr.split_once('=') {
            let key = k.trim();
            if (section.eq_ignore_ascii_case(SEC_GS) && gs_kvs.iter().any(|(sk, _)| sk.eq_ignore_ascii_case(key)))
                || (section.eq_ignore_ascii_case(SEC_SCAL) && scal_kvs.iter().any(|(sk, _)| sk.eq_ignore_ascii_case(key)))
                || (section.eq_ignore_ascii_case(SEC_RT) && rt_kvs.iter().any(|(sk, _)| sk.eq_ignore_ascii_case(key)))
                || (section.eq_ignore_ascii_case(SEC_POOL) && pool_kvs.iter().any(|(sk, _)| sk.eq_ignore_ascii_case(key)))
            {
                continue;
            }
        }
        out.push(raw.to_string());
    }
    flush(&section, &mut out, &mut w_gs, &mut w_scal, &mut w_rt, &mut w_pool, &mut w_ui);
    if !saw_gs {
        out.push(String::new()); out.push(SEC_GS.to_string());
        out.push(wb_patch_ui_setting_data("UISettingData=()", &ui_updates));
        for (k, v) in &gs_kvs { out.push(format!("{k}={v}")); }
    }
    if !saw_scal {
        out.push(String::new()); out.push(SEC_SCAL.to_string());
        for (k, v) in &scal_kvs { out.push(format!("{k}={v}")); }
    }
    if !saw_rt {
        out.push(String::new()); out.push(SEC_RT.to_string());
        for (k, v) in &rt_kvs { out.push(format!("{k}={v}")); }
    }
    if !saw_pool {
        out.push(String::new()); out.push(SEC_POOL.to_string());
        for (k, v) in &pool_kvs { out.push(format!("{k}={v}")); }
    }
    let mut s = out.join("\r\n");
    s.push_str("\r\n");
    s
}

#[allow(clippy::permissions_set_readonly_false)]
#[inline]
fn clear_readonly_if_needed(path: &Path) -> bool {
    crate::deep_io::clear_readonly_if_needed(path)
}

fn wb_backup_ini_once(path: &Path, skip_if_managed: bool) -> Result<bool, String> {
    if !path.is_file() { return Ok(false); }
    let bak = PathBuf::from(format!("{}.pre_wukong_boost.bak", path.display()));
    if bak.exists() { return Ok(false); }
    if skip_if_managed {
        if wb_read_ini_lossy(path)
            .map(|t| t.contains(MANAGED_BEGIN) || t.contains(PHYS_MANAGED_BEGIN))
            .unwrap_or(false)
        {
            return Ok(false);
        }
    }
    fs::copy(path, &bak).map_err(|e| format!("backup {}: {e}", path.display()))?;
    Ok(true)
}

pub fn apply_wukong_boost_to_dir(cfg_dir: &Path, plan: &WukongBoostPlan) -> Result<WukongApplyReport, String> {
    fs::create_dir_all(cfg_dir).map_err(|e| format!("mkdir {}: {e}", cfg_dir.display()))?;
    let eng_p = cfg_dir.join("Engine.ini");
    let gus_p = cfg_dir.join("GameUserSettings.ini");
    let scl_p = cfg_dir.join("Scalability.ini");

    let mut ro_cleared = 0usize;
    let mut created_markers: Vec<PathBuf> = Vec::new();
    for p in [&eng_p, &gus_p, &scl_p] {
        if !p.exists() {
            created_markers.push(PathBuf::from(format!("{}.pre_wukong_boost.created", p.display())));
        }
        if clear_readonly_if_needed(p) { ro_cleared += 1; }
    }
    let eng_bak = wb_backup_ini_once(&eng_p, true)?;
    let gus_bak = wb_backup_ini_once(&gus_p, false)?;
    let scl_bak = wb_backup_ini_once(&scl_p, true)?;

    let eng_src = wb_read_ini_lossy(&eng_p)?;
    let gus_src = wb_read_ini_lossy(&gus_p)?;

    let (eng_patched, settings_written) = patch_wukong_engine_ini_counted(&eng_src, plan);
    write_atomic_str(&eng_p, &eng_patched)?;
    write_atomic_str(&gus_p, &patch_wukong_game_user_settings(&gus_src, plan))?;
    write_atomic_str(&scl_p, &build_wb_all_tier_scalability_ini(plan))?;
    for m in created_markers {
        let _ = write_atomic_str(&m, "1\r\n");
    }

    Ok(WukongApplyReport {
        config_dir: cfg_dir.display().to_string(),
        engine_backup: eng_bak, gus_backup: gus_bak, scalability_backup: scl_bak,
        readonly_cleared: ro_cleared, settings_written,
    })
}

fn wb_lookup_ui_setting(ui_line: &str, key: &str) -> Option<String> {
    let inner = ui_line
        .split_once('=')
        .map(|(_, v)| v.trim())
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))?;
    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0usize;
    let parse_q = |pos: &mut usize| -> Option<String> {
        while *pos < chars.len() && chars[*pos] != '"' {
            if chars[*pos] == ')' { return None; }
            *pos += 1;
        }
        if *pos >= chars.len() { return None; }
        *pos += 1;
        let mut s = String::new();
        let mut esc = false;
        while *pos < chars.len() {
            let ch = chars[*pos];
            *pos += 1;
            if esc { s.push(ch); esc = false; continue; }
            if ch == '\\' { esc = true; continue; }
            if ch == '"' { return Some(s); }
            s.push(ch);
        }
        None
    };
    while i < chars.len() {
        if chars[i] == '(' {
            i += 1;
            if let (Some(k), Some(v)) = (parse_q(&mut i), parse_q(&mut i)) {
                if k.eq_ignore_ascii_case(key) {
                    return Some(v);
                }
            }
            let mut in_q = false;
            let mut esc = false;
            while i < chars.len() {
                let ch = chars[i];
                if esc { esc = false; i += 1; continue; }
                if ch == '\\' && in_q { esc = true; i += 1; continue; }
                if ch == '"' { in_q = !in_q; i += 1; continue; }
                if ch == ')' && !in_q { i += 1; break; }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    None
}

fn has_active_line(text: &str, needle: &str) -> bool {
    text.lines().any(|raw| {
        let tr = raw.trim();
        !tr.is_empty() && !tr.starts_with(';') && !tr.starts_with('#') && tr == needle
    })
}

pub fn audit_wukong_boost_drift(cfg_dir: &Path, plan: &WukongBoostPlan) -> WukongDriftReport {
    let eng_p = cfg_dir.join("Engine.ini");
    let gus_p = cfg_dir.join("GameUserSettings.ini");
    let scl_p = cfg_dir.join("Scalability.ini");
    let mut files = 0usize;
    let mut reasons = Vec::new();

    if eng_p.is_file() {
        files += 1;
        let t = wb_read_ini_lossy(&eng_p).unwrap_or_default();
        if !t.contains(MANAGED_BEGIN) { reasons.push("engine_managed_block_missing".to_string()); }
        if !t.contains(MANAGED_END) { reasons.push("engine_managed_end_missing".to_string()); }
        if !t.contains(PHYS_MANAGED_BEGIN) { reasons.push("engine_physics_block_missing".to_string()); }
        if !t.contains(PHYS_MANAGED_END) { reasons.push("engine_physics_end_missing".to_string()); }
        if last_key_val_in_section(&t, "[SystemSettings]", "r.Streaming.PoolSize").and_then(|v| v.parse::<u32>().ok()) != Some(plan.streaming_pool_mb) {
            reasons.push("engine_pool_drifted".to_string());
        }
        let exp_dres = if plan.dynamic_res_enabled { "2" } else { "0" };
        if last_key_val_in_section(&t, "[SystemSettings]", "r.DynamicRes.OperationMode") != Some(exp_dres) {
            reasons.push("engine_dynres_drifted".to_string());
        }
        let exp_async = if plan.chaos_async_physics { "true" } else { "false" };
        if !last_key_val_in_section(&t, "[/Script/Engine.PhysicsSettings]", "bTickPhysicsAsync")
            .is_some_and(|v| v.eq_ignore_ascii_case(exp_async))
        {
            reasons.push("engine_physics_drifted".to_string());
        }
        if last_key_val_in_section(&t, "[SystemSettings]", "r.TSR.History.UpdateQuality").and_then(|v| v.parse::<u32>().ok()) != Some(plan.tsr_update_quality) {
            reasons.push("engine_tsr_quality_drifted".to_string());
        }
        if !last_key_val_in_section(&t, "[SystemSettings]", "s.AsyncLoadingTimeLimit")
            .and_then(|v| v.parse::<f32>().ok())
            .is_some_and(|f| (f - plan.stream_async_time_limit_ms).abs() < 0.15)
        {
            reasons.push("engine_async_load_drifted".to_string());
        }
        if last_key_val_in_section(&t, "[SystemSettings]", "D3D12.MaximumFrameLatency").and_then(|v| v.parse::<u32>().ok()) != Some(plan.d3d12_max_frame_latency) {
            reasons.push("engine_max_latency_drifted".to_string());
        }
        let mut in_sys = false;
        let mut in_cv = false;
        for raw in t.lines() {
            let tr = raw.trim();
            if tr.is_empty() || tr.starts_with(';') || tr.starts_with('#') { continue; }
            if let Some(hdr) = parse_ini_section_header(tr) {
                in_sys = hdr.eq_ignore_ascii_case("[SystemSettings]");
                in_cv = hdr.eq_ignore_ascii_case("[ConsoleVariables]");
                continue;
            }
            if in_sys || in_cv {
                if let Some((k, _)) = tr.split_once('=') {
                    let kt = k.trim();
                    if is_forbidden_or_conflicting_key(kt, plan) {
                        reasons.push(format!("forbidden_key:{kt}"));
                    }
                }
            }
        }
    } else { reasons.push("engine_ini_missing".to_string()); }

    if gus_p.is_file() {
        files += 1;
        let t = wb_read_ini_lossy(&gus_p).unwrap_or_default();
        const SEC_GS: &str = "[/Script/GSGameSettings.GSGameUserSettings]";
        let mut in_gs = false;
        let mut ui_line = "";
        for raw in t.lines() {
            let tr = raw.trim();
            if tr.is_empty() || tr.starts_with(';') || tr.starts_with('#') { continue; }
            if let Some(hdr) = parse_ini_section_header(tr) {
                in_gs = hdr.eq_ignore_ascii_case(SEC_GS);
                continue;
            }
            if in_gs && tr.split_once('=').is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("UISettingData")) {
                ui_line = tr;
            }
        }
        if last_key_val_in_section(&t, "[ScalabilityGroups]", "sg.AntiAliasingQuality") != Some("0") { reasons.push("aa_low_not_set".to_string()); }
        if wb_lookup_ui_setting(ui_line, "AntiAliasing").as_deref() != Some("1") { reasons.push("ui_aa_low_not_set".to_string()); }
        let exp_up = plan.upscaler.code().to_string();
        if wb_lookup_ui_setting(ui_line, "SuperResolutionSampling").as_deref() != Some(exp_up.as_str()) { reasons.push("upscaler_drifted".to_string()); }
        let rt_c = plan.full_rt_level.code();
        let exp_rtx = if rt_c == 0 { "0" } else { "1" };
        let exp_rtx_lvl = rt_c.max(1).to_string();
        let exp_rt_en = if plan.full_rt_level == WbFullRtLevel::Off { "false" } else { "true" };
        if wb_lookup_ui_setting(ui_line, "Rtx").as_deref() != Some(exp_rtx)
            || (rt_c > 0 && wb_lookup_ui_setting(ui_line, "RtxLevel").as_deref() != Some(exp_rtx_lvl.as_str()))
            || !last_key_val_in_section(&t, "[RayTracing]", "r.RayTracing.EnableInGame")
                .is_some_and(|v| v.eq_ignore_ascii_case(exp_rt_en))
        {
            reasons.push("rt_setting_drifted".to_string());
        }
        if last_key_val_in_section(&t, "[GSRenderSetting]", "GSStreamingPoolSize").and_then(|v| v.parse::<u32>().ok()) != Some(plan.streaming_pool_mb) {
            reasons.push("streaming_pool_drifted".to_string());
        }
        if !last_key_val_in_section(&t, "[ScalabilityGroups]", "sg.ResolutionQuality")
            .and_then(|v| v.parse::<f32>().ok())
            .is_some_and(|f| (f - plan.scale_pct as f32).abs() < 0.5)
        {
            reasons.push("resolution_quality_drifted".to_string());
        }
        let exp_hdr = if plan.hdr10_mode { "true" } else { "false" };
        if !last_key_val_in_section(&t, SEC_GS, "bUseHDRDisplayOutput")
            .is_some_and(|v| v.eq_ignore_ascii_case(exp_hdr))
        {
            reasons.push("hdr_output_drifted".to_string());
        }
    } else { reasons.push("gus_ini_missing".to_string()); }

    if scl_p.is_file() {
        files += 1;
        let t = wb_read_ini_lossy(&scl_p).unwrap_or_default();
        let cine_atlas = last_key_val_in_section(&t, "[GlobalIlluminationQuality@Cine]", "r.LumenScene.SurfaceCache.AtlasSize")
            .and_then(|v| v.parse::<u32>().ok());
        let cine_ds = last_key_val_in_section(&t, "[GlobalIlluminationQuality@Cine]", "r.Lumen.ScreenProbeGather.DownsampleFactor")
            .and_then(|v| v.parse::<u32>().ok());
        let gi_cine_ok = cine_atlas == Some(plan.lumen_atlas_px) && cine_ds == Some(plan.lumen_probe_ds);
        if !has_active_line(&t, "[EffectsQuality@0]")
            || !has_active_line(&t, "[ViewDistanceQuality@Cine]")
            || !gi_cine_ok
            || last_key_val_in_section(&t, "[GlobalIlluminationQuality@Cine]", "r.Lumen.ScreenProbeGather.SpatialFilterProbes") != Some("1")
        {
            reasons.push("scalability_drifted".to_string());
        }
    } else { reasons.push("scalability_ini_missing".to_string()); }

    WukongDriftReport { files_present: files, drifted: !reasons.is_empty(), reasons }
}

pub fn guard_wukong_boost_config(cfg_dir: &Path, plan: &WukongBoostPlan) -> Result<(WukongDriftReport, bool), String> {
    let audit = audit_wukong_boost_drift(cfg_dir, plan);
    if audit.drifted {
        apply_wukong_boost_to_dir(cfg_dir, plan)?;
        return Ok((audit, true));
    }
    Ok((audit, false))
}

/// Mutability classification distinguishing restart-required CVars from live console CVars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WbCvarMut {
    StartupOnly,
    RuntimeSafe,
}

/// Classifies a UE 5.0/5.1 CVar for safe live console execution without restarting Wukong.
pub fn classify_wb_cvar_mutability(key: &str) -> WbCvarMut {
    let kl = key.trim().to_ascii_lowercase();
    if kl.contains("atlassize")
        || kl.contains("r11g11b10")
        || kl.contains("radiancecache.gridresolution")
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
        || kl == "r.allowhdr"
        || kl == "r.hairstrands.enable"
        || kl == "r.water.singlelayer.shaderssupportvsmfiltering"
        || kl == "au.maxchannels"
        || kl == "btickphysicsasync"
        || kl == "asyncfixedtimestepsize"
        || kl.starts_with("r.d3d12.")
        || kl.starts_with("d3d12.")
        || kl.starts_with("r.pso.")
    {
        WbCvarMut::StartupOnly
    } else {
        WbCvarMut::RuntimeSafe
    }
}

/// Read-only dry-run diff preview across `Engine.ini`, `GameUserSettings.ini`, and `Scalability.ini`
/// with `[Live]` vs `[Restart]` CVar mutability annotations.
pub fn preview_wukong_ini_diff(cfg_dir: &Path, plan: &WukongBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Dry-Run INI Diff ({}) ===", cfg_dir.display());
    for (name, after) in [
        ("Engine.ini", patch_wukong_engine_ini(&wb_read_ini_lossy(&cfg_dir.join("Engine.ini")).unwrap_or_default(), plan)),
        ("GameUserSettings.ini", patch_wukong_game_user_settings(&wb_read_ini_lossy(&cfg_dir.join("GameUserSettings.ini")).unwrap_or_default(), plan)),
        ("Scalability.ini", build_wb_all_tier_scalability_ini(plan)),
    ] {
        let before = wb_read_ini_lossy(&cfg_dir.join(name)).unwrap_or_default();
        let b_lines: std::collections::HashSet<&str> = before.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let a_lines: std::collections::HashSet<&str> = after.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut live_n = 0usize;
        let mut restart_n = 0usize;
        let _ = writeln!(s, "\n--- {name} ---");
        for l in after.lines().map(str::trim) {
            if !l.is_empty() && !b_lines.contains(l) {
                added += 1;
                let tag = if !l.starts_with(';') && !l.starts_with('[') {
                    if let Some((k, _)) = l.split_once('=') {
                        if name == "Engine.ini" && !k.contains("Substep") && !k.contains("PhysicsDelta") && !k.eq_ignore_ascii_case("bTickPhysicsAsync") && !k.eq_ignore_ascii_case("AsyncFixedTimeStepSize") {
                            match classify_wb_cvar_mutability(k) {
                                WbCvarMut::RuntimeSafe => { live_n += 1; "[Live] " }
                                WbCvarMut::StartupOnly => { restart_n += 1; "[Restart] " }
                            }
                        } else { "" }
                    } else { "" }
                } else { "" };
                if added <= 24 { let _ = writeln!(s, "  + {tag}{l}"); }
            }
        }
        for l in before.lines().map(str::trim) {
            if !l.is_empty() && !a_lines.contains(l) {
                removed += 1;
                if removed <= 10 { let _ = writeln!(s, "  - {l}"); }
            }
        }
        if name == "Engine.ini" {
            let _ = writeln!(s, "  (summary: +{added} / -{removed} lines | Live={live_n}, Restart={restart_n})");
        } else {
            let _ = writeln!(s, "  (summary: +{added} / -{removed} lines)");
        }
    }
    s
}

/// Optional live UE5 console command strips (strictly `RuntimeSafe` CVars only).
pub fn format_wukong_live_console_presets(plan: &WukongBoostPlan, preset: Option<&str>) -> String {
    let want = preset.unwrap_or("all").trim().to_ascii_lowercase();
    let filter_safe = |pairs: &[(&str, String)]| -> String {
        pairs
            .iter()
            .filter(|(k, _)| classify_wb_cvar_mutability(k) == WbCvarMut::RuntimeSafe)
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Optional Single-Player Live Console Strips (RuntimeSafe) ===");
    let blocks: [(&str, &str, Vec<(&str, String)>); 12] = [
        ("boss", "Boss-Rush (low latency)", vec![
            ("r.VolumetricFog.GridPixelSize", plan.fog_grid_px.max(16).to_string()),
            ("r.Shadow.Virtual.SMRT.RayCountDirectional", plan.vsm_smrt_rays.min(2).to_string()),
            ("r.Shadow.Virtual.Cache.MaxLightAgeSinceLastRequest", "2".into()),
            ("r.Lumen.Reflections.DownsampleFactor", "2".into()),
            ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", "2.5".into()),
        ]),
        ("balanced", "Balanced", vec![
            ("r.VolumetricFog.GridPixelSize", plan.fog_grid_px.to_string()),
            ("r.VolumetricFog.ConservativeDepth", "1".into()),
            ("r.Lumen.ScreenProbeGather.DownsampleFactor", plan.lumen_probe_ds.to_string()),
            ("r.LumenScene.Radiosity.UpdateFactor", plan.lumen_radiosity_update.to_string()),
        ]),
        ("snow_ch3", "Chapter 3 Snow/Fog", vec![
            ("r.VolumetricFog.ConservativeDepth", "1".into()),
            ("r.VolumetricFog.GridPixelSize", plan.fog_grid_px.max(16).to_string()),
            ("r.Lumen.TranslucencyVolume.GridPixelSize", "64".into()),
            ("r.HairStrands.LODMode", plan.hair_lod_mode.to_string()),
        ]),
        ("chapter_cave", "Chapter 4 Webbed Hollow (Cave)", vec![
            ("r.VolumetricFog.GridPixelSize", "24".into()),
            ("r.Lumen.ScreenProbeGather.DownsampleFactor", "16".into()),
            ("r.LumenScene.Radiosity.UpdateFactor", "128".into()),
            ("r.Shadow.Virtual.Cache.InvalidateUseHZB", "1".into()),
        ]),
        ("scenic", "Scenic (Full Quality)", vec![
            ("r.Lumen.ScreenProbeGather.DownsampleFactor", "16".into()),
            ("r.LumenScene.Radiosity.UpdateFactor", plan.lumen_radiosity_update.min(64).to_string()),
            ("r.Lumen.Reflections.MaxRoughnessToTrace", format!("{:.2}", plan.lumen_refl_max_rough.max(0.5))),
            ("r.WPO.DisableDistance", plan.foliage_wpo_disable_dist.max(4000).to_string()),
        ]),
        ("physics_combat", "Physics_Combat (cape/particles)", vec![
            ("p.Chaos.Solver.Sleep.PartialIslandSleep", "1".into()),
            ("p.Chaos.Clustering.PerAdvanceBreaksAllowed", plan.chaos_per_advance_breaks.min(12).to_string()),
            ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", plan.niagara_emitter_budget.min(3.0).to_string()),
            ("fx.MaxNiagaraGPUParticlesSpawnPerFrame", "100000".into()),
        ]),
        ("physics_ch2_sand", "Ch2 Yellow Wind Sand Physics", vec![
            ("p.Chaos.Clustering.PerAdvanceBreaksAllowed", "12".into()),
            ("FX.AllowAsyncTick", "1".into()),
            ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", "3.0".into()),
        ]),
        ("physics_ch3_snow", "Ch3 New West Snow/Fur Physics", vec![
            ("r.HairStrands.Cluster.Culling", "1".into()),
            ("p.Chaos.Solver.Sleep.PartialIslandSleep", "1".into()),
        ]),
        ("physics_ch5_fire", "Ch5 Flaming Mountains Fire/Debris Physics", vec![
            ("p.Chaos.Clustering.BreakOnlyStrained", "1".into()),
            ("p.Chaos.Clustering.PerAdvanceBreaksAllowed", "8".into()),
            ("fx.Niagara.AsyncGpuTrace.GlobalSdfEnabled", if plan.niagara_global_sdf_trace { "1" } else { "0" }.into()),
            ("fx.Niagara.SystemSimulation.BatchGPUTickSubmit", "1".into()),
            ("fx.Niagara.Scalability.TotalConcurrentEmitterBudget", "2.5".into()),
        ]),
        ("physics_boss_parry", "Boss Parry & Low-Jitter Cloth/Combat", vec![
            ("p.Chaos.Solver.Joint.ShockPropagation", "1".into()),
            ("p.Chaos.Solver.Collision.UseIncrementalManifolds", "1".into()),
            ("p.Chaos.Collision.CCD.UseTightBoundingBox", "1".into()),
        ]),
        ("render_lumen_cinematic", "Lumen Cinematic Quality (SW-Safe)", vec![
            ("r.Lumen.ScreenProbeGather.ShortRangeAO.MaxMultibounceAlbedo", "0.85".into()),
            ("r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength", "0.55".into()),
            ("r.Lumen.ScreenProbeGather.IrradianceFormat", "0".into()),
            ("r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount", "0.90".into()),
            ("r.Lumen.Reflections.ScreenSpaceReconstruction", "1".into()),
            ("r.Lumen.TranslucencyReflections.FrontLayer.Allow", "1".into()),
            ("r.Nanite.VSMInvalidateOnLODDelta", "0".into()),
        ]),
        ("render_boss_clarity", "Boss Clarity & Zero-Waste Frame Pacing", vec![
            ("r.TSR.Velocity.HoleFill", "1".into()),
            ("r.VolumetricCloud.EmptySpaceSkipping", "1".into()),
            ("r.Lumen.Reflections.MaxRoughnessToTraceForFoliage", "0.00".into()),
            ("r.VolumetricFog.Jitter", "1".into()),
            ("r.Shadow.Virtual.SMRT.RayCountDirectional", "2".into()),
            ("r.Nanite.VSMInvalidateOnLODDelta", "0".into()),
        ]),
    ];
    for (id, title, pairs) in blocks {
        let hit = want == "all" || want == id
            || (want == "physics" && id == "physics_combat")
            || (want == "snow" && id == "snow_ch3")
            || (want == "cave" && id == "chapter_cave")
            || (want == "render_lumen" && id == "render_lumen_cinematic")
            || (want == "render_clarity" && id == "render_boss_clarity");
        if hit {
            let _ = writeln!(s, "\n[{title}] ({id})\n{}", filter_safe(&pairs));
        }
    }
    s
}

fn strip_managed_blocks_unclosed(text: &str) -> (String, bool) {
    let mut out: Vec<&str> = Vec::new();
    let mut in_blk = false;
    let mut changed = false;
    for raw in text.lines() {
        let tr = raw.trim();
        if tr == MANAGED_BEGIN || tr == PHYS_MANAGED_BEGIN {
            in_blk = true;
            changed = true;
            continue;
        }
        if tr == MANAGED_END || tr == PHYS_MANAGED_END {
            in_blk = false;
            changed = true;
            continue;
        }
        if in_blk && tr.starts_with('[') && tr.ends_with(']') {
            in_blk = false;
            out.push(raw);
            continue;
        }
        if in_blk {
            changed = true;
            continue;
        }
        out.push(raw);
    }
    let mut joined = out.join("\r\n");
    if !joined.is_empty() { joined.push_str("\r\n"); }
    (joined, changed)
}

pub fn restore_wukong_configs(cfg_dir: &Path) -> Result<String, String> {
    let mut restored = 0usize;
    let mut removed = 0usize;
    for name in ["Engine.ini", "GameUserSettings.ini", "Scalability.ini"] {
        let p = cfg_dir.join(name);
        let bak = PathBuf::from(format!("{}.pre_wukong_boost.bak", p.display()));
        let created_mk = PathBuf::from(format!("{}.pre_wukong_boost.created", p.display()));
        if bak.is_file() {
            let _ = clear_readonly_if_needed(&p);
            let _ = clear_readonly_if_needed(&bak);
            let raw = fs::read(&bak).map_err(|e| format!("read bak {name}: {e}"))?;
            write_atomic_bytes(&p, &raw).map_err(|e| format!("restore {name}: {e}"))?;
            let _ = fs::remove_file(&bak);
            let _ = fs::remove_file(&created_mk);
            restored += 1;
        } else if created_mk.is_file() {
            if p.is_file() {
                let _ = clear_readonly_if_needed(&p);
                fs::remove_file(&p).map_err(|e| format!("remove {name}: {e}"))?;
                removed += 1;
            }
            let _ = fs::remove_file(&created_mk);
        } else if name == "Scalability.ini" && p.is_file() {
            let txt = wb_read_ini_lossy(&p).unwrap_or_default();
            if txt.contains(MANAGED_BEGIN) {
                let _ = clear_readonly_if_needed(&p);
                fs::remove_file(&p).map_err(|e| format!("remove {name}: {e}"))?;
                removed += 1;
            }
        } else if p.is_file() {
            let txt = wb_read_ini_lossy(&p).unwrap_or_default();
            if txt.contains(MANAGED_BEGIN) || txt.contains(PHYS_MANAGED_BEGIN) {
                let (clean, changed) = strip_managed_blocks_unclosed(&txt);
                if changed {
                    let _ = clear_readonly_if_needed(&p);
                    write_atomic_str(&p, &clean).map_err(|e| format!("strip {name}: {e}"))?;
                    restored += 1;
                }
            }
        }
    }
    Ok(format!("restored={restored}|removed={removed}|dir={}", cfg_dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wukong_boost_core::{solve_wukong_boost_plan_for, WukongBoostMode, WukongHostAudit, WukongUpscaler};

    fn test_plan(vendor: GpuVendor, tflops: f32, vram: u64, up: WukongUpscaler) -> WukongBoostPlan {
        let a = WukongHostAudit {
            gpu_vendor: vendor, est_tflops: tflops, vram_mb: vram, shared_ram_mb: 8192,
            is_integrated: vram <= 1024,
            tier: crate::wukong_boost_core::classify_gpu_tier(tflops, vram, 8192, vram <= 1024),
            async_compute_safe: true, display_w: 1920, display_h: 1080, display_hz: 60.0, ram_mb: 16384,
            ..Default::default()
        };
        solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, up)
    }

    #[test]
    fn engine_ini_strips_bom_and_18_forbidden_keys() {
        let p = test_plan(GpuVendor::Amd, 14.0, 8192, WukongUpscaler::Tsr);
        let src = "\u{feff}[Core.System]\r\nKeep=1\r\n[SystemSettings]\r\nr.RHIThread.Enable=1\r\nr.Streamline.Reflex.Mode=2\r\nr.CustomKeep=42\r\n";
        let out = patch_wukong_engine_ini(src, &p);
        assert!(!out.starts_with('\u{feff}'));
        assert!(out.contains("Keep=1") && out.contains("r.CustomKeep=42"));
        assert!(!out.contains("r.RHIThread.Enable=") && !out.contains("r.Streamline.Reflex.Mode="));
        assert_eq!(patch_wukong_engine_ini(&out, &p).matches(MANAGED_BEGIN).count(), 1);
    }

    #[test]
    fn scalability_covers_all_9_groups_and_all_5_tiers() {
        let p = test_plan(GpuVendor::Nvidia, 1.4, 512, WukongUpscaler::Tsr);
        let s = build_wb_all_tier_scalability_ini(&p);
        for grp in ["AntiAliasingQuality", "GlobalIlluminationQuality", "ReflectionQuality", "ShadowQuality", "EffectsQuality", "FoliageQuality", "TextureQuality", "ViewDistanceQuality", "PostProcessQuality", "ShadingQuality"] {
            for t in ["@0", "@1", "@2", "@3", "@Cine"] {
                let hdr = format!("[{grp}{t}]");
                assert!(s.contains(&hdr), "missing {hdr}");
            }
        }
    }

    #[test]
    fn gus_strips_bom_and_patches_real_wukong_sections() {
        let p = test_plan(GpuVendor::Intel, 12.0, 8192, WukongUpscaler::Xess);
        let real = "\u{feff}[/Script/GSGameSettings.GSGameUserSettings]\r\nMainMonitorID=\"BOE0910\"\r\nUISettingData=((\"SoundVolume\", \"88\"),(\"AntiAliasing\", \"2\"),(\"SuperResolutionSampling\", \"3\"),(\"Rtx\", \"1\"))\r\nResolutionSizeX=1920\r\nResolutionSizeY=1080\r\n[ScalabilityGroups]\r\nsg.AntiAliasingQuality=3\r\n[RayTracing]\r\nr.RayTracing.EnableInGame=True\r\n[GSRenderSetting]\r\nGSStreamingPoolSize=640\r\n";
        let out = patch_wukong_game_user_settings(real, &p);
        assert!(!out.starts_with('\u{feff}'));
        assert!(out.contains("MainMonitorID=\"BOE0910\"") && out.contains("(\"SoundVolume\", \"88\")"));
        assert!(out.contains("sg.AntiAliasingQuality=0") && out.contains("(\"AntiAliasing\", \"1\")"));
        assert!(out.contains("(\"SuperResolutionSampling\", \"4\")") && out.contains("(\"Rtx\", \"0\")"));
        assert!(out.contains("r.RayTracing.EnableInGame=False"));
        assert!(out.contains(&format!("GSStreamingPoolSize={}", p.streaming_pool_mb)));
        assert!(!out.contains("BGWGameUserSettings"));
        let eng = patch_wukong_engine_ini("", &p);
        assert!(eng.contains("r.DynamicRes.OperationMode=0"), "non-TSR must disable UE5 DynamicRes");
    }

    #[test]
    fn apply_clears_readonly_guards_and_restores() {
        let dir = std::env::temp_dir().join(format!("wb_v11_ini_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let eng = dir.join("Engine.ini");
        fs::write(&eng, "[Core.System]\r\nKeep=1\r\n").expect("eng");
        let mut perms = fs::metadata(&eng).expect("meta").permissions();
        perms.set_readonly(true);
        fs::set_permissions(&eng, perms).expect("set ro");

        let p = test_plan(GpuVendor::Nvidia, 9.0, 6141, WukongUpscaler::Tsr);
        let rep = apply_wukong_boost_to_dir(&dir, &p).expect("apply");
        assert_eq!(rep.readonly_cleared, 1);
        assert!(!audit_wukong_boost_drift(&dir, &p).drifted);
        let _ = restore_wukong_configs(&dir).expect("restore");
        assert!(!dir.join("Scalability.ini").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_quality_cvars_present_and_zero_forbidden() {
        let p = test_plan(GpuVendor::Nvidia, 9.0, 6141, WukongUpscaler::Tsr);
        let out = patch_wukong_engine_ini("", &p);
        for req in ["r.ViewTextureMipBias.Offset=", "r.ViewTextureMipBias.Quantization=1024", "r.Lumen.ScreenProbeGather.SpatialFilterProbes=1", "r.LumenScene.DirectLighting.UpdateFactor=", "r.HairStrands.Visibility.MSAA.SamplePerPixel="] {
            assert!(out.contains(req), "missing {req}");
        }
        for bad in FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
            assert!(!out.contains(&format!("{bad}=")), "forbidden {bad}");
        }
    }

    #[test]
    fn utf16_ini_roundtrip_and_quoted_parens_and_po2_scalability() {
        let dir = std::env::temp_dir().join(format!("wb_v22_utf16_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let eng = dir.join("Engine.ini");
        let orig = "[Core.System]\r\nKeepUtf16=1\r\n";
        let mut raw = vec![0xFFu8, 0xFEu8];
        for u in orig.encode_utf16() { raw.extend_from_slice(&u.to_le_bytes()); }
        fs::write(&eng, &raw).expect("write utf16");
        let p = test_plan(GpuVendor::Amd, 4.1, 4096, WukongUpscaler::Tsr);
        let _ = apply_wukong_boost_to_dir(&dir, &p).expect("apply utf16");
        let patched = wb_read_ini_lossy(&eng).expect("read patched");
        assert!(patched.contains("KeepUtf16=1") && patched.contains(MANAGED_BEGIN));
        let _ = restore_wukong_configs(&dir).expect("restore utf16");
        assert_eq!(fs::read(&eng).expect("read restored"), raw);
        let _ = fs::remove_dir_all(&dir);

        let ui = "UISettingData=((\"AudioOutputDevice\", \"Headphones (USB)\"),(\"AntiAliasing\", \"2\"))";
        let pu = wb_patch_ui_setting_data(ui, &[("AntiAliasing", "1".to_string())]);
        assert!(pu.contains("(\"AudioOutputDevice\", \"Headphones (USB)\")") && pu.contains("(\"AntiAliasing\", \"1\")"));

        let sc = build_wb_all_tier_scalability_ini(&p);
        for line in sc.lines() {
            if let Some(v) = line.strip_prefix("r.Lumen.ScreenProbeGather.DownsampleFactor=") {
                let n: u32 = v.parse().expect("ds int");
                assert!(matches!(n, 16 | 32 | 64), "non-Po2 Scalability probe_ds={n}");
            }
        }
    }

    #[test]
    fn malformed_tuple_escape_hdr4k30_and_comment_drift_guards() {
        // Malformed tuple must not swallow next tuple's key
        let bad_ui = "UISettingData=((\"Bad\", 123),(\"SoundVolume\", \"88\"))";
        let fixed_ui = wb_patch_ui_setting_data(bad_ui, &[("AntiAliasing", "1".to_string())]);
        assert!(fixed_ui.contains("(\"SoundVolume\", \"88\")") && fixed_ui.contains("(\"AntiAliasing\", \"1\")"));
        assert!(!fixed_ui.contains("(\"Bad\", \"SoundVolume\")"));

        // Escaped quotes & backslashes round-trip cleanly
        let esc_ui = "UISettingData=((\"AudioPath\", \"C:\\\\Audio\\\\\\\"Hi\\\"\"))";
        let esc_out = wb_patch_ui_setting_data(esc_ui, &[("Rtx", "0".to_string())]);
        assert!(esc_out.contains("(\"AudioPath\", \"C:\\\\Audio\\\\\\\"Hi\\\"\")") && esc_out.contains("(\"Rtx\", \"0\")"));

        // Hdr4k30 syncs ResolutionSizeX/Y, LastUserConfirmed*, bUseHDRDisplayOutput, and ("Hdr", "1")
        let a = WukongHostAudit {
            gpu_vendor: GpuVendor::Nvidia, est_tflops: 9.0, vram_mb: 6141, shared_ram_mb: 8192,
            tier: crate::wukong_boost_core::WukongGpuTier::Tier2Mainstream6Gb,
            async_compute_safe: true, display_w: 1920, display_h: 1080, display_hz: 144.0, ram_mb: 16384,
            ..Default::default()
        };
        let p4k = solve_wukong_boost_plan_for(&a, WukongBoostMode::Hdr4k30, WukongUpscaler::Tsr);
        let gus4k = patch_wukong_game_user_settings("[/Script/GSGameSettings.GSGameUserSettings]\r\nResolutionSizeX=1920\r\nResolutionSizeY=1080\r\n", &p4k);
        assert!(gus4k.contains("ResolutionSizeX=3840") && gus4k.contains("ResolutionSizeY=2160"));
        assert!(gus4k.contains("LastUserConfirmedResolutionSizeX=3840") && gus4k.contains("bUseHDRDisplayOutput=True"));
        assert!(gus4k.contains("LastUserConfirmedDesiredScreenWidth=") && gus4k.contains("(\"Hdr\", \"1\")"));

        // Commented-out settings must NOT fool drift detection
        let dir = std::env::temp_dir().join(format!("wb_v23_drift_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Engine.ini"), format!("{MANAGED_BEGIN}\r\n{MANAGED_END}\r\n")).expect("eng");
        fs::write(dir.join("GameUserSettings.ini"), format!(
            ";sg.AntiAliasingQuality=0\r\n;r.RayTracing.EnableInGame=False\r\n;GSStreamingPoolSize={}\r\n",
            p4k.streaming_pool_mb
        )).expect("gus");
        fs::write(dir.join("Scalability.ini"), ";[EffectsQuality@0]\r\n").expect("scl");
        let drift = audit_wukong_boost_drift(&dir, &p4k);
        assert!(drift.drifted);
        assert!(drift.reasons.contains(&"aa_low_not_set".to_string()));
        assert!(drift.reasons.contains(&"scalability_drifted".to_string()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v300_console_vars_sanitize_physics_block_full_rt_diff_and_unclosed_restore() {
        let mut a = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 5090".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 32_768,
            shared_ram_mb: 32_768,
            est_tflops: 104.0,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            display_w: 2560,
            display_h: 1440,
            display_hz: 144.0,
            ram_mb: 65_536,
            logical_cores: 32,
            ..Default::default()
        };
        a.config_dir = std::env::temp_dir().join(format!("wb_v300_ini_{}", std::process::id()));
        let p_pt = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts {
            profile: crate::wukong_boost_core::WbGameplayProfile::PathTracing,
            ..Default::default()
        });
        assert_eq!(p_pt.full_rt_level, WbFullRtLevel::High);

        let dirty = "[ConsoleVariables]\r\nr.RHIThread.Enable=1\r\nr.Lumen.HardwareRayTracing=1\r\nr.CustomKeep=9\r\n";
        let eng = patch_wukong_engine_ini(dirty, &p_pt);
        assert!(!eng.contains("r.RHIThread.Enable=") && !eng.contains("r.Lumen.HardwareRayTracing="));
        assert!(eng.contains("[/Script/Engine.PhysicsSettings]") && eng.contains("bTickPhysicsAsync=False") && eng.contains("bSubstepping=True"));

        let gus = patch_wukong_game_user_settings("", &p_pt);
        assert!(gus.contains("(\"Rtx\", \"1\")") && gus.contains("(\"RtxLevel\", \"3\")") && gus.contains("r.RayTracing.EnableInGame=True"));

        let live = format_wukong_live_console_presets(&p_pt, Some("physics_combat"));
        assert!(live.contains("[Physics_Combat (cape/particles)]"));

        let _ = fs::remove_dir_all(&a.config_dir);
        fs::create_dir_all(&a.config_dir).expect("mkdir");
        let diff = preview_wukong_ini_diff(&a.config_dir, &p_pt);
        assert!(diff.contains("Engine.ini") && diff.contains("GameUserSettings.ini"));
        fs::write(a.config_dir.join("Engine.ini"), format!("[User]\r\nKeep=7\r\n{MANAGED_BEGIN}\r\nr.Managed=1\r\n")).expect("write");
        let _ = restore_wukong_configs(&a.config_dir).expect("restore");
        let after = fs::read_to_string(a.config_dir.join("Engine.ini")).expect("read");
        let _ = fs::remove_dir_all(&a.config_dir);
        assert!(after.contains("Keep=7") && !after.contains("r.Managed=1"));
    }

    #[test]
    fn v310_expanded_cvars_zero_forbidden_and_mutability_tags() {
        let mut a = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4080".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16_384,
            shared_ram_mb: 16_384,
            est_tflops: 48.7,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            vrs_tier2_safe: true,
            hdr10_active: true,
            display_w: 3840,
            display_h: 2160,
            display_hz: 120.0,
            ram_mb: 32_768,
            logical_cores: 16,
            ..Default::default()
        };
        a.config_dir = std::env::temp_dir().join(format!("wb_v310_ini_{}", std::process::id()));
        let p = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts {
            fast_load: true,
            async_physics: crate::wukong_boost_core::WbFeatureToggle::On,
            ..Default::default()
        });
        let cvars = build_wukong_engine_cvars(&p);
        assert!(cvars.len() >= 190, "expected >=190 CVars, got {}", cvars.len());
        for (k, _) in &cvars {
            assert!(!FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS.iter().any(|f| f.eq_ignore_ascii_case(k)), "forbidden key emitted: {k}");
            assert!(!k.to_ascii_lowercase().starts_with("r.raytracing."), "forbidden RT key emitted: {k}");
        }
        let eng = patch_wukong_engine_ini("", &p);
        for req in ["r.RDG.CullPasses=1", "r.VRS.ContrastAdaptiveShading=1", "r.AllowHDR=1", "p.Chaos.Solver.UseISPC=1", "r.PSOPrecaching=1", "s.IoDispatcherBufferSizeKB="] {
            assert!(eng.contains(req), "missing {req}");
        }
        assert_eq!(classify_wb_cvar_mutability("s.IoDispatcherBufferSizeKB"), WbCvarMut::StartupOnly);
        assert_eq!(classify_wb_cvar_mutability("r.VolumetricFog.GridPixelSize"), WbCvarMut::RuntimeSafe);
        let diff = preview_wukong_ini_diff(&a.config_dir, &p);
        assert!(diff.contains("[Live]") && diff.contains("[Restart]"));
        let cave = format_wukong_live_console_presets(&p, Some("chapter_cave"));
        assert!(cave.contains("Webbed Hollow") && !cave.contains("IoDispatcher"));
    }

    #[test]
    fn v320_async_physics_toggle_pushout_fix_and_groom_chaos_cvars() {
        let mut a = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4080".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16_384,
            shared_ram_mb: 16_384,
            est_tflops: 48.7,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            display_w: 2560,
            display_h: 1440,
            display_hz: 144.0,
            ram_mb: 32_768,
            logical_cores: 16,
            ..Default::default()
        };
        a.config_dir = std::env::temp_dir().join(format!("wb_v320_ini_{}", std::process::id()));
        let p_async = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts {
            async_physics: crate::wukong_boost_core::WbFeatureToggle::On,
            ..Default::default()
        });
        let p_sync = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts {
            async_physics: crate::wukong_boost_core::WbFeatureToggle::Off,
            ..Default::default()
        });
        let eng_async = patch_wukong_engine_ini("[/Script/Engine.PhysicsSettings]\r\nMaxSubsteps=9\r\nMaxSubstepDeltaTime=0.01\r\n", &p_async);
        assert!(eng_async.contains("bTickPhysicsAsync=True") && eng_async.contains("bSubstepping=False") && eng_async.contains("AsyncFixedTimeStepSize="));
        assert!(!eng_async.contains("MaxSubsteps=") && !eng_async.contains("MaxSubstepDeltaTime="));
        assert!(eng_async.contains("p.AsyncInterpolationMultiplier=2.0"));
        assert!(eng_async.contains(&format!("p.Chaos.Solver.Iterations.Velocity={}", p_async.chaos_pushout_iterations)));

        let eng_sync = patch_wukong_engine_ini(&eng_async, &p_sync);
        assert!(eng_sync.contains("bTickPhysicsAsync=False") && eng_sync.contains("bSubstepping=True") && eng_sync.contains("MaxSubsteps="));
        assert!(!eng_sync.contains("p.AsyncInterpolationMultiplier="));

        for req in [
            "r.HairStrands.Simulation=", "r.HairStrands.Cluster.Culling=1",
            "r.HairStrands.Interpolation.UseSingleGuide=",
            "p.Chaos.Solver.Collision.SolverType=1",
            "p.Chaos.Collision.CCD.UseTightBoundingBox=1", "p.EnableFastOverlapCheck=1",
            "p.Chaos.Clustering.BreakOnlyStrained=1", "p.Chaos.GC.EnableRootProxyComponents=1",
            "p.Chaos.DebugDraw.Enabled=0", "p.aabbtree.DynamicTreeLeafEnlargePercent=0.10",
            "p.aabbtree.DynamicTreeBoundingBoxPadding=5.0",
        ] {
            assert!(eng_async.contains(req), "missing {req}");
        }
        for bad in FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
            assert!(!eng_async.contains(&format!("{bad}=")), "forbidden {bad}");
        }
        let combat = format_wukong_live_console_presets(&p_async, Some("physics_combat"));
        assert!(combat.contains("p.Chaos.Solver.Sleep.PartialIslandSleep 1") && !combat.contains("HairStrands.Solver.SubSteps"));
    }

    #[test]
    fn v330_async_max_dt_fix_stale_chaos_sanitize_water_wpo_and_presets() {
        let a = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4080".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16_384,
            shared_ram_mb: 16_384,
            est_tflops: 48.7,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            display_w: 2560,
            display_h: 1440,
            display_hz: 144.0,
            ram_mb: 32_768,
            logical_cores: 16,
            ..Default::default()
        };
        let p = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts {
            frame_gen: crate::wukong_boost_core::WbFrameGenMode::DlssG,
            async_physics: crate::wukong_boost_core::WbFeatureToggle::On,
            ..Default::default()
        });
        let dirty = "[SystemSettings]\r\np.Chaos.StartVDRecording=1\r\np.Chaos.Solver.PushOutIterations=4\r\np.ChaosCloth.ParallelSimulation=1\r\np.Chaos.Solver.AsyncInterpolationMultiplier=2.0\r\np.Chaos.GC.MaxActiveClusters=99\r\n";
        let eng = patch_wukong_engine_ini(dirty, &p);
        assert!(eng.contains("bTickPhysicsAsync=True") && eng.contains("bSubstepping=False"));
        assert!(eng.contains("AsyncFixedTimeStepSize=") && eng.contains("MaxPhysicsDeltaTime=0.050000"), "async MaxPhysicsDeltaTime must be 0.050000:\n{eng}");
        for stale in [
            "p.Chaos.StartVDRecording=", "p.Chaos.Solver.PushOutIterations=",
            "p.ChaosCloth.ParallelSimulation=", "p.Chaos.Solver.AsyncInterpolationMultiplier=",
            "p.Chaos.GC.MaxActiveClusters=",
        ] {
            assert!(!eng.contains(stale), "stale Chaos key leaked: {stale}");
        }
        for req in [
            "p.Chaos.Solver.Collision.UseIncrementalManifolds=1",
            "p.Chaos.Solver.Joint.ShockPropagation=1",
            "p.Chaos.Solver.Joint.UseLinearSolver=1",
            "p.Chaos.Solver.Deterministic=0",
            "fx.Niagara.AsyncGpuTrace.GlobalSdfEnabled=1",
            "FX.AllowAsyncTick=1",
            "fx.Niagara.SystemSimulation.BatchGPUTickSubmit=1", "fx.Niagara.DebugDraw.Enabled=0",
            "r.Water.SingleLayer.DepthPrepass=1", "r.Water.SingleLayer.RefractionDownsampleFactor=1",
            "r.Water.SingleLayer.VSMFiltering=1",
            "r.Shadow.Virtual.Clipmap.WPODisableDistance=1", "r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias=2",
        ] {
            assert!(eng.contains(req), "missing {req}");
        }
        for bad in FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
            assert!(!eng.contains(&format!("{bad}=")), "forbidden {bad}");
        }
        let sca = build_wb_all_tier_scalability_ini(&p);
        assert!(!sca.contains("r.HairStrands.Solver.SubSteps=") && !sca.contains("r.HairStrands.Solver.IterationCount="));
        assert!(sca.contains("r.WPO.DisableDistance=") && sca.contains("fx.Niagara.ForceAutoPooling=1"));
        assert!(sca.contains("fx.Niagara.Scalability.TotalConcurrentEmitterBudget="));
        for pr in ["physics_ch2_sand", "physics_ch3_snow", "physics_ch5_fire", "physics_boss_parry"] {
            let txt = format_wukong_live_console_presets(&p, Some(pr));
            assert!(txt.contains(&format!("({pr})")), "missing preset {pr}");
            assert!(!txt.contains("IoDispatcher"), "StartupOnly key leaked in {pr}");
        }
    }

    #[test]
    fn v340_scalability_sharpen_parity_deep_lumen_clouds_tsr_and_render_presets() {
        let mid = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 6_141,
            shared_ram_mb: 8_000,
            est_tflops: 8.6,
            tier: WukongGpuTier::Tier2Mainstream6Gb,
            async_compute_safe: true,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            ram_mb: 16_384,
            logical_cores: 16,
            ..Default::default()
        };
        let p = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&mid, &crate::wukong_boost_core::WbSolveOpts::default());
        let eng = patch_wukong_engine_ini("", &p);
        let sca = build_wb_all_tier_scalability_ini(&p);
        let expected_sharp = format!("r.Tonemapper.Sharpen={:.2}", p.tonemap_sharpen);
        assert!(p.tonemap_sharpen > 0.0);
        assert!(eng.contains(&expected_sharp), "missing {expected_sharp} in Engine.ini");
        assert!(sca.contains(&expected_sharp), "missing {expected_sharp} in Scalability.ini");
        assert!(!sca.contains("r.Tonemapper.Sharpen=0\r\n"), "hardcoded sharpen=0 leaked in Scalability.ini");
        for req in [
            "r.Lumen.ScreenProbeGather.IrradianceFormat=",
            "r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount=",
            "r.Lumen.ScreenProbeGather.ShortRangeAO.MaxMultibounceAlbedo=",
            "r.Lumen.ScreenProbeGather.ShortRangeAO.FoliageOcclusionStrength=",
            "r.Lumen.Reflections.MaxRoughnessToTraceForFoliage=",
            "r.Lumen.Reflections.ScreenSpaceReconstruction=1",
            "r.Lumen.TranslucencyReflections.FrontLayer.Allow=",
            "r.Lumen.TranslucencyVolume.TraceFromVolume=1",
            "r.LumenScene.DirectLighting.UpdateFactor=",
            "r.LumenScene.FarField=",
            "r.LumenScene.SurfaceCache.CardCaptureFactor=",
            "r.TSR.Velocity.HoleFill=1",
            "r.TSR.ShadingRejection.ExposureOffset=",
            "r.Upscale.Quality=",
            "r.Nanite.VSMInvalidateOnLODDelta=0",
            "r.VolumetricCloud.EmptySpaceSkipping=1",
            "r.VolumetricRenderTarget.Mode=",
            "r.SkyAtmosphere.FastSkyLUT=1",
            "r.VolumetricFog.Jitter=1",
            "r.Water.SingleLayer.TiledComposite=1",
            "r.pso.EnableAsyncCacheConsolidation=1",
            "s.AsyncLoadingUseFullTimeLimit=0",
        ] {
            assert!(eng.contains(req), "missing {req}");
        }
        for bad in FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
            assert!(!eng.contains(&format!("{bad}=")), "forbidden {bad}");
        }
        assert_eq!(classify_wb_cvar_mutability("r.Lumen.ScreenProbeGather.RadianceCache.GridResolution"), WbCvarMut::StartupOnly);
        for pr in ["render_lumen_cinematic", "render_boss_clarity"] {
            let txt = format_wukong_live_console_presets(&p, Some(pr));
            assert!(txt.contains(&format!("({pr})")), "missing preset {pr}");
            assert!(!txt.contains("GridResolution"), "StartupOnly key leaked in {pr}");
        }
        // Flagship 200% TSR history is preserved across Scalability tiers (not clamped to 100!)
        let flag = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 5090".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 32_768,
            shared_ram_mb: 32_768,
            est_tflops: 104.0,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            display_w: 2560,
            display_h: 1440,
            display_hz: 144.0,
            ram_mb: 65_536,
            logical_cores: 32,
            ..Default::default()
        };
        let pf = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&flag, &crate::wukong_boost_core::WbSolveOpts::default());
        let scaf = build_wb_all_tier_scalability_ini(&pf);
        if pf.tsr_history_pct == 200 {
            assert!(!scaf.contains("r.TSR.History.ScreenPercentage=100"), "Scalability clamped 200% TSR history to 100%");
        }
    }

    #[test]
    fn v350_ini_compat_rtx_level_hdr_scrgb_cvar_dedup_unclosed_section_and_case_ui() {
        let mut a = WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4080".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16_384,
            shared_ram_mb: 16_384,
            est_tflops: 48.7,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            hdr10_active: true,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            ram_mb: 32_768,
            logical_cores: 16,
            ..Default::default()
        };
        let p_hdr = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts {
            profile: crate::wukong_boost_core::WbGameplayProfile::PathTracing,
            ..Default::default()
        });
        let dirty = format!(
            "[SystemSettings]\r\n{MANAGED_BEGIN}\r\nr.Old=1\r\n[ConsoleVariables]\r\nr.Streaming.PoolSize=100\r\nr.VolumetricCloud.RenderTarget.Mode=1\r\n[KeepMe]\r\nFoo=Bar\r\n"
        );
        let eng_hdr = patch_wukong_engine_ini(&dirty, &p_hdr);
        assert!(eng_hdr.contains("[KeepMe]\r\nFoo=Bar"), "unclosed managed block ate [KeepMe]!\n{eng_hdr}");
        assert!(!eng_hdr.contains("r.Streaming.PoolSize=100"), "[ConsoleVariables] duplicate not removed!");
        assert!(!eng_hdr.contains("r.VolumetricCloud.RenderTarget.Mode="), "misspelled CVar leaked!");
        assert!(eng_hdr.contains("r.HDR.Display.OutputDevice=5") && eng_hdr.contains("r.HDR.UI.CompositeMode=1"));
        assert!(eng_hdr.contains("r.VolumetricRenderTarget.Mode=1"));

        // Switching to SDR strips leftover HDR keys and resets GUS Hdr/bUseHDRDisplayOutput/resolution.
        a.hdr10_active = false;
        let p_sdr = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts::default());
        let eng_sdr = patch_wukong_engine_ini(&eng_hdr, &p_sdr);
        assert!(!eng_sdr.contains("r.AllowHDR=") && !eng_sdr.contains("r.HDR.EnableHDROutput="));

        // Case-insensitive UISettingData= preserves sibling settings & clamps stale 4K resolution.
        let gus_in = "[/Script/GSGameSettings.GSGameUserSettings]\r\nResolutionSizeX=3840\r\nResolutionSizeY=2160\r\nbUseHDRDisplayOutput=True\r\nuisettingdata=((\"SoundVolume\", \"77\"),(\"Hdr\", \"1\"))\r\n";
        let gus_out = patch_wukong_game_user_settings(gus_in, &p_sdr);
        assert!(gus_out.contains("(\"SoundVolume\", \"77\")"), "case-insensitive UISettingData wiped siblings!");
        assert!(gus_out.contains("(\"Hdr\", \"0\")") && gus_out.contains("bUseHDRDisplayOutput=False"));
        assert!(gus_out.contains("(\"Rtx\", \"0\")") && gus_out.contains("(\"RtxLevel\", \"1\")"));
        assert!(gus_out.contains("DesiredScreenWidth=1920") || !gus_out.contains("DesiredScreenWidth=3840"));

        // Unclosed restore preserves subsequent [KeepMe] section.
        let (clean, changed) = strip_managed_blocks_unclosed(&dirty);
        assert!(changed && clean.contains("[KeepMe]\r\nFoo=Bar"));

        // Drift detector catches missing MANAGED_END / stale PoolSize.
        let dir = std::env::temp_dir().join(format!("wb_v350_drift_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Engine.ini"), format!("{MANAGED_BEGIN}\r\nr.Streaming.PoolSize=100\r\n")).expect("eng");
        let drift = audit_wukong_boost_drift(&dir, &p_sdr);
        let _ = fs::remove_dir_all(&dir);
        assert!(drift.reasons.contains(&"engine_managed_end_missing".to_string()));
        assert!(drift.reasons.contains(&"engine_pool_drifted".to_string()));
    }

    #[test]
    fn v360_engine_backup_guard_gus_hdr_res_clamp_scalability_lod_and_ws_drift() {
        let mut a = crate::wukong_boost_core::WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4080".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16_384,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            hdr10_active: true,
            tier: WukongGpuTier::Tier3UpperMid10Gb,
            async_compute_safe: true,
            ..Default::default()
        };
        let p_hdr = crate::wukong_boost_core::solve_wukong_boost_plan_opts(&a, &crate::wukong_boost_core::WbSolveOpts::default());
        // 1. Standard HDR10 emits Hdr=1 & bUseHDRDisplayOutput=True and clamps stale 4K ResolutionSizeX/Y.
        let gus_in = "[/Script/GSGameSettings.GSGameUserSettings]\r\nResolutionSizeX=3840\r\nResolutionSizeY=2160\r\nUISettingData = ((\"Rtx\",\"1\"),(\"Rtx\",\"0\"),(\"AntiAliasing\",\"1\"))\r\n";
        let gus_out = patch_wukong_game_user_settings(gus_in, &p_hdr);
        assert!(gus_out.contains("ResolutionSizeX=1920") && gus_out.contains("ResolutionSizeY=1080"));
        assert!(gus_out.contains("LastUserConfirmedResolutionSizeX=1920"));
        assert!(gus_out.contains("(\"Hdr\", \"1\")") && gus_out.contains("bUseHDRDisplayOutput=True"));
        assert_eq!(gus_out.matches("\"Rtx\"").count(), 1);
        assert_eq!(gus_out.matches("UISettingData=").count(), 1);

        // 2. Second apply on fresh install does NOT poison Engine.ini.pre_wukong_boost.bak.
        let dir = std::env::temp_dir().join(format!("wb_v360_bak_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let r1 = apply_wukong_boost_to_dir(&dir, &p_hdr).expect("apply1");
        let r2 = apply_wukong_boost_to_dir(&dir, &p_hdr).expect("apply2");
        assert!(!r1.engine_backup && !r2.engine_backup);
        assert!(!dir.join("Engine.ini.pre_wukong_boost.bak").exists());

        // 3. Scalability.ini uses proper UE5 LOD polarity.
        let scl = build_wb_all_tier_scalability_ini(&p_hdr);
        assert!(scl.contains("r.StaticMeshLODDistanceScale=1.20") && scl.contains("r.StaticMeshLODDistanceScale=0.85"));
        assert!(scl.contains(&format!("foliage.LODDistanceScale={:.2}", p_hdr.foliage_lod_scale)));

        // 4. Whitespace-agnostic UISettingData drift check passes on compact tuples.
        a.hdr10_active = false;
        let compact_gus = gus_out.replace("\", \"", "\",\"");
        fs::write(dir.join("GameUserSettings.ini"), compact_gus).expect("gus");
        let drift = audit_wukong_boost_drift(&dir, &p_hdr);
        let _ = fs::remove_dir_all(&dir);
        assert!(!drift.reasons.contains(&"ui_aa_low_not_set".to_string()));
        assert!(!drift.reasons.contains(&"upscaler_drifted".to_string()));
    }

    #[test]
    fn lumen_update_factors_integer_and_legacy_key_scrubbed() {
        let a = crate::wukong_boost_core::WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4080".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 16_384,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            tier: WukongGpuTier::Tier4Enthusiast16Gb,
            async_compute_safe: true,
            ..Default::default()
        };
        let p = crate::wukong_boost_core::solve_wukong_boost_plan_opts(
            &a,
            &crate::wukong_boost_core::WbSolveOpts::default(),
        );
        assert!(p.lumen_direct_lighting_update >= 16);
        assert!(p.lumen_radiosity_update >= 32);
        let dirty = "[SystemSettings]\r\nr.LumenScene.Lighting.UpdateFactor=0.5\r\n";
        let eng = patch_wukong_engine_ini(dirty, &p);
        assert!(!eng.contains("r.LumenScene.Lighting.UpdateFactor="));
        assert!(eng.contains(&format!(
            "r.LumenScene.DirectLighting.UpdateFactor={}",
            p.lumen_direct_lighting_update
        )));
        assert!(eng.contains(&format!(
            "r.LumenScene.Radiosity.UpdateFactor={}",
            p.lumen_radiosity_update
        )));
    }

    #[test]
    fn v361_smoothness_gc_banding_fix_and_fast_load_limits() {
        let a = crate::wukong_boost_core::WukongHostAudit {
            gpu_name: "NVIDIA GeForce RTX 4060 Laptop GPU".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_mb: 8_192,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            tier: WukongGpuTier::Tier2Mainstream6Gb,
            async_compute_safe: true,
            ..Default::default()
        };
        let p_play = crate::wukong_boost_core::solve_wukong_boost_plan_opts(
            &a,
            &crate::wukong_boost_core::WbSolveOpts::default(),
        );
        let p_fast = crate::wukong_boost_core::solve_wukong_boost_plan_opts(
            &a,
            &crate::wukong_boost_core::WbSolveOpts { fast_load: true, ..Default::default() },
        );
        // Gameplay streaming budgets stay tight (<= 4.5 ms async), --fast-load unlocks 10/20 ms burst
        assert!(p_play.stream_async_time_limit_ms <= 4.5 && p_play.stream_async_time_limit_ms >= 1.5);
        assert!((p_fast.stream_async_time_limit_ms - 10.0).abs() < 0.01);
        assert!(p_play.dyn_res_budget_ms >= 8.0);
        // Tier 1 aniso upgraded to 16
        let p_t1 = test_plan(GpuVendor::Amd, 2.2, 4_096, WukongUpscaler::Tsr);
        assert_eq!(p_t1.max_anisotropy, 16);

        let eng = patch_wukong_engine_ini("", &p_play);
        for req in [
            "gc.FlushStreamingOnGC=0",
            "gc.AllowParallelGC=1",
            "gc.MinDesiredObjectsPerSubTask=128",
            "gc.IncrementalBeginDestroyTimeLimit=0.002",
            "D3D12.MaximumFrameLatency=",
            "r.Tonemapper.GrainQuantization=1",
            "r.FilmGrain=0",
            "r.EyeAdaptation.ExponentialTransitionDistance=1.5",
            "r.AmbientOcclusionRadiusScale=0.85",
            "r.Shadow.Virtual.SMRT.TexelDitherScaleLocal=1.0",
            "s.UnregisterComponentsTimeLimit=",
        ] {
            assert!(eng.contains(req), "missing {req}");
        }
        assert!(!eng.contains("r.Tonemapper.GrainQuantization=0"));
        assert_eq!(eng.matches("r.LumenScene.DirectLighting.UpdateFactor=").count(), 1);
        let scl = build_wb_all_tier_scalability_ini(&p_play);
        assert!(scl.contains("r.Tonemapper.GrainQuantization=1") && scl.contains("r.FilmGrain=0"));
        assert!(!scl.contains("r.Tonemapper.GrainQuantization=0"));
    }

    #[test]
    fn pass2_wukong_reflex_ns_vsm_water_and_spaced_uisettingdata() {
        let p = test_plan(GpuVendor::Nvidia, 48.7, 16_384, WukongUpscaler::Dlss);
        let eng = patch_wukong_engine_ini("", &p);
        assert!(eng.contains("t.Streamline.Reflex.Mode="), "missing t.Streamline.Reflex.Mode:\n{eng}");
        assert!(eng.contains("r.Water.SingleLayer.VSMFiltering="), "missing r.Water.SingleLayer.VSMFiltering:\n{eng}");
        assert!(!eng.contains("r.Water.SingleLayer.ShadersSupportVSMFiltering="));
        let dir = std::env::temp_dir().join(format!("wb_pass2_spaced_ui_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(
            dir.join("GameUserSettings.ini"),
            "[/Script/GSGameSettings.GSGameUserSettings]\r\nFrameRateLimit = 90.0\r\nUISettingData = ((\"Rtx\",\"1\"),(\"RtxLevel\",\"2\"))\r\n",
        ).expect("write");
        let prefs = crate::wukong_boost_core::load_wb_ingame_prefs(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(prefs.fps_limit, 90);
        assert!(prefs.rtx_present && prefs.rtx_level == 2);
    }
}

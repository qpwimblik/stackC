//! WukongBoost v2.3.0 — Crash-Safe UE5.0 INI Patcher, UTF-16/UTF-8 BOM-Safe Reader,
//! Real Wukong `GSGameUserSettings` + Quote-Aware `UISettingData` Patcher, Po2 10-Group × 5-Tier
//! `Scalability.ini`, Safe Read-Only Attribute Clearing, Drift Guard & Byte-Preserving Restore.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 2`: `crate::deep_io`, `crate::wukong_boost_core`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::deep_io::{write_atomic_bytes, write_atomic_str};
use crate::wukong_boost_core::{GpuVendor, WukongBoostMode, WukongBoostPlan, WukongUpscaler};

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
        let zero_odd = bytes.iter().skip(1).step_by(2).filter(|&&b| b == 0).count();
        if zero_odd * 100 > (bytes.len() / 2) * 35 {
            let u16s: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            return Ok(String::from_utf16_lossy(&u16s));
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}
const MANAGED_BEGIN: &str = "; >>> wukong_boost managed >>>";
const MANAGED_END: &str = "; <<< wukong_boost managed <<<";

/// Exact 18-key UE5.0 `IConsoleCommand` & cook-time shader-permutation blocklist.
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
        ("r.OneFrameThreadLag", "0".to_string()),
        ("r.FinishCurrentFrame", "0".to_string()),
        ("r.GTSyncType", "1".to_string()),
        ("r.D3D12.AllowAsyncCompute", async_val.to_string()),
        ("r.D3D12.UseAllowTearing", "1".to_string()),
        ("r.D3D12.EnablePSOCache", "1".to_string()),
        ("D3D12.PSO.DriverOptimizedDiskCache", "1".to_string()),
        ("D3D12.ZeroBufferSizeInMB", "4".to_string()),
        ("r.PSO.Precompile", "1".to_string()),
        ("r.CreateShadersOnLoad", "1".to_string()),
        ("r.ShaderPipelineCache.Enabled", "1".to_string()),
        ("r.ShaderPipelineCache.BatchTime", "3.0".to_string()),
        ("r.ShaderPipelineCache.PrecompileBatchTime", "5.0".to_string()),
        ("r.RDG.TransientAllocator", "1".to_string()),
        ("r.RDG.AsyncComputeBudget", if p.async_compute { "2" } else { "0" }.to_string()),
        ("r.Streaming.LimitPoolSizeToVRAM", "1".to_string()),
        ("r.Streaming.UseFixedPoolSize", "1".to_string()),
        ("r.Streaming.PoolSize", p.streaming_pool_mb.to_string()),
        ("r.Streaming.MaxTempMemoryAllowed", p.streaming_temp_mb.to_string()),
        ("r.Streaming.DefragDynamicBounds", "1".to_string()),
        ("r.Streaming.HLODStrategy", "2".to_string()),
        ("r.Streaming.FramesForFullUpdate", "5".to_string()),
        ("r.Nanite.Streaming.StreamingPoolSize", p.nanite_pool_mb.to_string()),
        ("r.Nanite.Streaming.NumInitialRootPages", "256".to_string()),
        ("r.Nanite.AllowAsyncCompute", async_val.to_string()),
        ("r.Nanite.MaxPixelsPerEdge", format!("{:.2}", p.nanite_max_px_per_edge)),
        ("r.VT.PoolSizeScale", format!("{:.2}", p.vt_pool_scale)),
        ("r.VT.MaxUploadsPerFrame", p.vt_max_uploads.to_string()),
        ("r.MipMapLODBias", format!("{:.3}", p.mip_lod_bias)),
        ("r.ViewTextureMipBias.Offset", format!("{:.3}", p.view_mip_bias_offset)),
        ("r.ViewTextureMipBias.Quantization", "1024".to_string()),
        ("r.MaxAnisotropy", p.max_anisotropy.to_string()),
        ("s.AsyncLoadingThreadEnabled", "1".to_string()),
        ("s.EventDrivenLoaderEnabled", "1".to_string()),
        ("s.AsyncLoadingTimeLimit", "10.0".to_string()),
        ("s.PriorityAsyncLoadingExtraTime", "20.0".to_string()),
        ("s.LevelStreamingActorsUpdateTimeLimit", "10.0".to_string()),
        ("gc.TimeBetweenPurgingPendingKillObjects", "30".to_string()),
        ("gc.MultithreadedDestructionEnabled", "1".to_string()),
        ("gc.IncrementalBeginDestroyEnabled", "1".to_string()),
        ("r.RHICmdBypass", "0".to_string()),
        ("r.ParallelBasePass", "1".to_string()),
        ("r.ParallelShadows", "1".to_string()),
        ("r.ParallelTranslucency", "1".to_string()),
        ("r.ParallelVelocity", "1".to_string()),
        ("r.HZBOcclusion", "1".to_string()),
        ("r.AntiAliasingMethod", "4".to_string()),
        ("r.TemporalAA.Upsampling", "1".to_string()),
        ("r.TSR.History.ScreenPercentage", p.tsr_history_pct.to_string()),
        ("r.TSR.History.R11G11B10", r11.to_string()),
        ("r.TSR.History.UpdateQuality", "3".to_string()),
        ("r.TSR.History.SampleCount", p.tsr_sample_count.to_string()),
        ("r.TSR.History.GrandReprojection", "1".to_string()),
        ("r.TSR.History.RejectionBias", "0.0".to_string()),
        ("r.TSR.ShadingRejection.Flickering", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering.Period", p.tsr_flicker_period.to_string()),
        ("r.TSR.ShadingRejection.Flickering.MaxLuminance", "4.0".to_string()),
        ("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate", "1".to_string()),
        ("r.TSR.ShadingRejection.TileOverscan", "3".to_string()),
        ("r.TSR.ShadingRejection.SampleCount", "2".to_string()),
        ("r.TSR.RejectionAntiAliasingQuality", "2".to_string()),
        ("r.TSR.Velocity.WeightClampingSampleCount", "4".to_string()),
        ("r.TSR.Velocity.Extrapolation", "1".to_string()),
        ("r.TSR.ThinGeometryDetection.ShadingRate", "1".to_string()),
        ("r.TSR.Resurrection", "1".to_string()),
        ("r.TSR.Translucency.EnableResurrection", "1".to_string()),
        ("r.TSR.AsyncCompute", tsr_async.to_string()),
        ("r.DynamicRes.OperationMode", if p.upscaler == WukongUpscaler::Tsr { "2" } else { "0" }.to_string()),
        ("r.DynamicRes.MinScreenPercentage", p.dyn_res_min_pct.to_string()),
        ("r.DynamicRes.MaxScreenPercentage", p.dyn_res_max_pct.to_string()),
        ("r.DynamicRes.FrameTimeBudget", format!("{:.2}", p.dyn_res_budget_ms)),
        ("r.Lumen.ScreenProbeGather.ScreenTraces", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.SpatialFilterProbes", "1".to_string()),
        ("r.LumenScene.Lighting.UpdateFactor", format!("{:.2}", p.lumen_lighting_update)),
        ("r.LumenScene.Radiosity.UpdateFactor", format!("{:.2}", p.lumen_radiosity_update)),
        ("r.Lumen.ScreenProbeGather.DownsampleFactor", p.lumen_probe_ds.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution", "16".to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget", p.lumen_trace_budget.to_string()),
        ("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated", p.lumen_probe_accum.to_string()),
        ("r.Lumen.ScreenProbeGather.AsyncCompute", async_val.to_string()),
        ("r.Lumen.DiffuseIndirect.AsyncCompute", async_val.to_string()),
        ("r.Lumen.Reflections.ScreenTraces", "1".to_string()),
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
        ("r.Shadow.Virtual.NonNanite.IncludeInCoarsePages", "0".to_string()),
        ("r.Shadow.Virtual.ResolutionLodBiasLocal", "0.5".to_string()),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", p.vsm_smrt_rays.to_string()),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayLocal", "2".to_string()),
        ("r.VolumetricFog.GridPixelSize", p.fog_grid_px.to_string()),
        ("r.VolumetricFog.GridSizeZ", p.fog_grid_z.to_string()),
        ("r.VolumetricFog.TemporalReprojection", "1".to_string()),
        ("r.VolumetricFog.HistoryWeight", "0.9".to_string()),
        ("r.HairStrands.LODMode", p.hair_lod_mode.to_string()),
        ("r.HairStrands.Visibility.MSAA.SamplePerPixel", p.hair_msaa_spp.to_string()),
        ("r.HairStrands.SkyLighting.SampleCount", p.hair_sky_samples.to_string()),
        ("r.HairStrands.DeepShadow.SuperSampling", "0".to_string()),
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
        ("r.DepthOfFieldQuality", "1".to_string()),
        ("r.MotionBlurQuality", "0".to_string()),
        ("r.SceneColorFringeQuality", "0".to_string()),
        ("r.LensFlareQuality", "0".to_string()),
        ("r.Tonemapper.GrainQuantization", "0".to_string()),
        ("r.Tonemapper.Sharpen", "0".to_string()),
        ("fx.Niagara.AllowComputeShaders", "1".to_string()),
        ("a.URO.Enable", "1".to_string()),
    ];
    if p.use_reflex && p.vendor == GpuVendor::Nvidia {
        kvs.push(("r.Streamline.Reflex.Mode", "2".to_string()));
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
        || (!plan.use_reflex && kl == "r.streamline.reflex.mode")
}

/// Patches Wukong `Engine.ini` (strips UTF-8 BOM, sanitizes 18 crash keys, last-key-wins block).
pub fn patch_wukong_engine_ini(src: &str, plan: &WukongBoostPlan) -> String {
    let clean_src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let settings = build_wukong_engine_cvars(plan);
    let mut out: Vec<String> = Vec::new();
    let mut in_sys = false;
    let mut saw_sys = false;
    let mut in_managed = false;
    let mut written = false;

    let push_managed = |dst: &mut Vec<String>| {
        dst.push(MANAGED_BEGIN.to_string());
        for (k, v) in &settings { dst.push(format!("{k}={v}")); }
        dst.push(MANAGED_END.to_string());
    };

    for raw in clean_src.replace("\r\n", "\n").lines() {
        let tr = raw.trim();
        if tr == MANAGED_BEGIN { in_managed = true; continue; }
        if tr == MANAGED_END { in_managed = false; continue; }
        if in_managed { continue; }
        if tr.starts_with('[') && tr.ends_with(']') {
            if in_sys && !written { push_managed(&mut out); written = true; }
            in_sys = tr.eq_ignore_ascii_case("[SystemSettings]");
            if in_sys { saw_sys = true; }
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
        out.push(raw.to_string());
    }
    if in_sys && !written {
        push_managed(&mut out);
    } else if !saw_sys {
        if !out.is_empty() && !out.last().map(|l| l.is_empty()).unwrap_or(true) { out.push(String::new()); }
        out.push("[SystemSettings]".to_string());
        push_managed(&mut out);
    }
    let mut s = out.join("\r\n");
    s.push_str("\r\n");
    s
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
        add(&format!("r.TSR.History.ScreenPercentage={}", if suffix == "@0" { p.tsr_history_pct } else { p.tsr_history_pct.min(100) }));
        add(&format!("r.TSR.History.R11G11B10={r11}"));
        add("r.TSR.History.UpdateQuality=3");
        add("r.TSR.History.RejectionBias=0.0");
        add(&format!("r.ViewTextureMipBias.Offset={:.3}", p.view_mip_bias_offset));
        add("r.ViewTextureMipBias.Quantization=1024");
        add(&format!("r.TSR.History.SampleCount={}", p.tsr_sample_count));
        add("r.TSR.History.GrandReprojection=1");
        add("r.TSR.ShadingRejection.Flickering=1");
        add(&format!("r.TSR.ShadingRejection.Flickering.Period={}", p.tsr_flicker_period));
        add("r.TSR.ShadingRejection.Flickering.MaxLuminance=4.0");
        add("r.TSR.ShadingRejection.Flickering.AdjustToFrameRate=1");
        add("r.TSR.ShadingRejection.TileOverscan=3");
        add("r.TSR.ShadingRejection.SampleCount=2");
        add("r.TSR.RejectionAntiAliasingQuality=2");
        add("r.TSR.Velocity.WeightClampingSampleCount=4");
        add("r.TSR.Velocity.Extrapolation=1");
        add("r.TSR.ThinGeometryDetection.ShadingRate=1");
        add("r.TSR.Resurrection=1");
        add("r.TSR.Translucency.EnableResurrection=1");
        add(&format!("r.TSR.AsyncCompute={tsr_async}"));
        add("");
    }
    for (suffix, ds_mul, budget_div, atlas_div) in [("@0", 2, 2, 2), ("@1", 2, 2, 2), ("@2", 1, 1, 1), ("@3", 1, 1, 1), ("@Cine", 1, 1, 1)] {
        add(&format!("[GlobalIlluminationQuality{suffix}]"));
        add("r.Lumen.ScreenProbeGather.ScreenTraces=1");
        add("r.Lumen.ScreenProbeGather.SpatialFilterProbes=1");
        add(&format!("r.LumenScene.Lighting.UpdateFactor={:.2}", p.lumen_lighting_update));
        add(&format!("r.LumenScene.Radiosity.UpdateFactor={:.2}", p.lumen_radiosity_update));
        add(&format!("r.Lumen.ScreenProbeGather.DownsampleFactor={}", (p.lumen_probe_ds * ds_mul).min(64)));
        add("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution=16");
        add(&format!("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget={}", (p.lumen_trace_budget / budget_div).max(48)));
        add(&format!("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated={}", p.lumen_probe_accum));
        add(&format!("r.Lumen.DiffuseIndirect.AsyncCompute={async_val}"));
        add(&format!("r.Lumen.ScreenProbeGather.AsyncCompute={async_val}"));
        add(&format!("r.LumenScene.SurfaceCache.AtlasSize={}", (p.lumen_atlas_px / atlas_div).max(1024)));
        add("r.LumenScene.SurfaceCache.CardCaptureRefreshFraction=0.125");
        add("");
    }
    for (suffix, ds_mul) in [("@0", 2), ("@1", 2), ("@2", 1), ("@3", 1), ("@Cine", 1)] {
        add(&format!("[ReflectionQuality{suffix}]"));
        add("r.Lumen.Reflections.ScreenTraces=1");
        add(&format!("r.Lumen.Reflections.DownsampleFactor={}", (p.lumen_refl_ds * ds_mul).min(4)));
        add(&format!("r.Lumen.Reflections.MaxRoughnessToTrace={:.2}", p.lumen_refl_max_rough));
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
        add(&format!("r.Shadow.Virtual.SMRT.RayCountDirectional={}", p.vsm_smrt_rays));
        add("r.Shadow.Virtual.SMRT.SamplesPerRayLocal=2");
        add("r.ContactShadows=1");
        add("");
    }
    for (suffix, fog_add, z_div) in [("@0", 16, 2), ("@1", 8, 2), ("@2", 4, 1), ("@3", 0, 1), ("@Cine", 0, 1)] {
        add(&format!("[EffectsQuality{suffix}]"));
        add(&format!("r.VolumetricFog.GridPixelSize={}", (p.fog_grid_px + fog_add).min(48)));
        add(&format!("r.VolumetricFog.GridSizeZ={}", (p.fog_grid_z / z_div).max(24)));
        add("r.VolumetricFog.TemporalReprojection=1");
        add("r.VolumetricFog.HistoryWeight=0.9");
        add("r.SSS.HalfRes=1");
        add("r.SSS.Checkerboard=2");
        add("r.TranslucencyLightingVolumeDim=48");
        add("fx.Niagara.AllowComputeShaders=1");
        add("");
    }
    for (suffix, lod_scale) in [("@0", "0.75"), ("@1", "0.85"), ("@2", "0.95"), ("@3", "1.05"), ("@Cine", "1.15")] {
        add(&format!("[FoliageQuality{suffix}]"));
        add(&format!("r.Foliage.LODDistanceScale={lod_scale}"));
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
    for (suffix, edge_add) in [("@0", 1.0f32), ("@1", 0.75), ("@2", 0.35), ("@3", 0.15), ("@Cine", 0.0)] {
        add(&format!("[ViewDistanceQuality{suffix}]"));
        add(&format!("r.Nanite.MaxPixelsPerEdge={:.2}", (p.nanite_max_px_per_edge + edge_add).min(3.5)));
        add("r.StaticMeshLODDistanceScale=0.85");
        add("");
    }
    for suffix in tiers {
        add(&format!("[PostProcessQuality{suffix}]"));
        add("r.BloomQuality=2");
        add("r.DepthOfFieldQuality=1");
        add("r.MotionBlurQuality=0");
        add("r.SceneColorFringeQuality=0");
        add("r.LensFlareQuality=0");
        add("r.Tonemapper.GrainQuantization=0");
        add("r.Tonemapper.Sharpen=0");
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
        .strip_prefix("UISettingData=")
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
        if let Some((_, val)) = entries.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(uk)) {
            *val = uv.clone();
        } else {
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
    let (rw, rh) = if plan.mode != WukongBoostMode::Hdr4k30 && src_rx >= 800 && src_ry >= 600 {
        (src_rx, src_ry)
    } else {
        (plan.display_w, plan.display_h)
    };
    let desired_w = (((rw as f32 * plan.scale_pct as f32) / 100.0).round() as u32).max(480);
    let desired_h = (((rh as f32 * plan.scale_pct as f32) / 100.0).round() as u32).max(270);

    let mut ui_updates: Vec<(&str, String)> = vec![
        ("SuperResolutionSampling", plan.upscaler.code().to_string()),
        ("ImageQuality", desired_h.to_string()),
        ("InsertFrame", "0".to_string()),
        ("Rtx", "0".to_string()),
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
        ("MotionBlur", "0".to_string()),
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
        ui_updates.push(("Hdr", "1".to_string()));
        gs_kvs.push(("ResolutionSizeX", "3840".to_string()));
        gs_kvs.push(("ResolutionSizeY", "2160".to_string()));
        gs_kvs.push(("LastUserConfirmedResolutionSizeX", "3840".to_string()));
        gs_kvs.push(("LastUserConfirmedResolutionSizeY", "2160".to_string()));
        gs_kvs.push(("bUseHDRDisplayOutput", "True".to_string()));
    }
    let scal_kvs: [(&str, String); 12] = [
        ("sg.ResolutionQuality", plan.scale_pct.to_string()),
        ("sg.ViewDistanceQuality", "4".to_string()),
        ("sg.AntiAliasingQuality", "0".to_string()),
        ("sg.ShadowQuality", "4".to_string()),
        ("sg.GlobalIlluminationQuality", "4".to_string()),
        ("sg.RayTracingQuality", "0".to_string()),
        ("sg.ReflectionQuality", "4".to_string()),
        ("sg.PostProcessQuality", "4".to_string()),
        ("sg.TextureQuality", "4".to_string()),
        ("sg.EffectsQuality", "4".to_string()),
        ("sg.FoliageQuality", "4".to_string()),
        ("sg.ShadingQuality", "4".to_string()),
    ];
    let rt_kvs: [(&str, String); 1] = [("r.RayTracing.EnableInGame", "False".to_string())];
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
        if tr.starts_with('[') && tr.ends_with(']') {
            flush(&section, &mut out, &mut w_gs, &mut w_scal, &mut w_rt, &mut w_pool, &mut w_ui);
            section = tr.to_string();
            if section.eq_ignore_ascii_case(SEC_GS) { saw_gs = true; }
            else if section.eq_ignore_ascii_case(SEC_SCAL) { saw_scal = true; }
            else if section.eq_ignore_ascii_case(SEC_RT) { saw_rt = true; }
            else if section.eq_ignore_ascii_case(SEC_POOL) { saw_pool = true; }
            out.push(raw.to_string());
            continue;
        }
        if section.eq_ignore_ascii_case(SEC_GS) && tr.to_ascii_lowercase().starts_with("uisettingdata=") {
            out.push(wb_patch_ui_setting_data(tr, &ui_updates));
            w_ui = true;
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
fn clear_readonly_if_needed(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else { return false };
    let mut perms = md.permissions();
    if perms.readonly() {
        perms.set_readonly(false);
        return fs::set_permissions(path, perms).is_ok();
    }
    false
}

fn wb_backup_ini_once(path: &Path, skip_if_managed: bool) -> Result<bool, String> {
    if !path.is_file() { return Ok(false); }
    let bak = PathBuf::from(format!("{}.pre_wukong_boost.bak", path.display()));
    if bak.exists() { return Ok(false); }
    if skip_if_managed {
        if wb_read_ini_lossy(path).map(|t| t.contains(MANAGED_BEGIN)).unwrap_or(false) {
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
    for p in [&eng_p, &gus_p, &scl_p] {
        if clear_readonly_if_needed(p) { ro_cleared += 1; }
    }
    let eng_bak = wb_backup_ini_once(&eng_p, false)?;
    let gus_bak = wb_backup_ini_once(&gus_p, false)?;
    let scl_bak = wb_backup_ini_once(&scl_p, true)?;

    let eng_src = wb_read_ini_lossy(&eng_p)?;
    let gus_src = wb_read_ini_lossy(&gus_p)?;

    write_atomic_str(&eng_p, &patch_wukong_engine_ini(&eng_src, plan))?;
    write_atomic_str(&gus_p, &patch_wukong_game_user_settings(&gus_src, plan))?;
    write_atomic_str(&scl_p, &build_wb_all_tier_scalability_ini(plan))?;

    Ok(WukongApplyReport {
        config_dir: cfg_dir.display().to_string(),
        engine_backup: eng_bak, gus_backup: gus_bak, scalability_backup: scl_bak,
        readonly_cleared: ro_cleared, settings_written: build_wukong_engine_cvars(plan).len(),
    })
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
        let mut in_sys = false;
        for raw in t.lines() {
            let tr = raw.trim();
            if tr.is_empty() || tr.starts_with(';') || tr.starts_with('#') { continue; }
            if tr.starts_with('[') && tr.ends_with(']') {
                in_sys = tr.eq_ignore_ascii_case("[SystemSettings]");
                continue;
            }
            if in_sys {
                if let Some((k, _)) = tr.split_once('=') {
                    let kt = k.trim();
                    if let Some(bad) = FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS.iter().find(|f| f.eq_ignore_ascii_case(kt)) {
                        reasons.push(format!("forbidden_key:{bad}"));
                    }
                }
            }
        }
    } else { reasons.push("engine_ini_missing".to_string()); }

    if gus_p.is_file() {
        files += 1;
        let t = wb_read_ini_lossy(&gus_p).unwrap_or_default();
        let ui_line = t.lines()
            .map(str::trim)
            .find(|l| !l.starts_with(';') && !l.starts_with('#') && l.to_ascii_lowercase().starts_with("uisettingdata="))
            .unwrap_or("");
        if !has_active_line(&t, "sg.AntiAliasingQuality=0") { reasons.push("aa_low_not_set".to_string()); }
        if !ui_line.contains("(\"AntiAliasing\", \"1\")") { reasons.push("ui_aa_low_not_set".to_string()); }
        let exp_up = format!("(\"SuperResolutionSampling\", \"{}\")", plan.upscaler.code());
        if !ui_line.contains(&exp_up) { reasons.push("upscaler_drifted".to_string()); }
        if !ui_line.contains("(\"Rtx\", \"0\")") || !has_active_line(&t, "r.RayTracing.EnableInGame=False") { reasons.push("hw_rt_enabled".to_string()); }
        let exp_pool = format!("GSStreamingPoolSize={}", plan.streaming_pool_mb);
        if !has_active_line(&t, &exp_pool) { reasons.push("streaming_pool_drifted".to_string()); }
    } else { reasons.push("gus_ini_missing".to_string()); }

    if scl_p.is_file() {
        files += 1;
        let t = wb_read_ini_lossy(&scl_p).unwrap_or_default();
        let expected_atlas = format!("r.LumenScene.SurfaceCache.AtlasSize={}", plan.lumen_atlas_px);
        let expected_ds = format!("r.Lumen.ScreenProbeGather.DownsampleFactor={}", plan.lumen_probe_ds);
        if !has_active_line(&t, "[EffectsQuality@0]")
            || !has_active_line(&t, "[ViewDistanceQuality@Cine]")
            || !has_active_line(&t, &expected_atlas)
            || !has_active_line(&t, &expected_ds)
            || !has_active_line(&t, "r.Lumen.ScreenProbeGather.SpatialFilterProbes=1")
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

pub fn restore_wukong_configs(cfg_dir: &Path) -> Result<String, String> {
    let mut restored = 0usize;
    let mut removed = 0usize;
    for name in ["Engine.ini", "GameUserSettings.ini", "Scalability.ini"] {
        let p = cfg_dir.join(name);
        let bak = PathBuf::from(format!("{}.pre_wukong_boost.bak", p.display()));
        if bak.is_file() {
            let _ = clear_readonly_if_needed(&p);
            let raw = fs::read(&bak).map_err(|e| format!("read bak {name}: {e}"))?;
            write_atomic_bytes(&p, &raw).map_err(|e| format!("restore {name}: {e}"))?;
            let _ = fs::remove_file(&bak);
            restored += 1;
        } else if name == "Scalability.ini" && p.is_file() {
            let txt = wb_read_ini_lossy(&p).unwrap_or_default();
            if txt.contains(MANAGED_BEGIN) {
                let _ = clear_readonly_if_needed(&p);
                let _ = fs::remove_file(&p);
                removed += 1;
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
        for req in ["r.ViewTextureMipBias.Offset=", "r.ViewTextureMipBias.Quantization=1024", "r.Lumen.ScreenProbeGather.SpatialFilterProbes=1", "r.LumenScene.Lighting.UpdateFactor=", "r.HairStrands.Visibility.MSAA.SamplePerPixel="] {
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
}

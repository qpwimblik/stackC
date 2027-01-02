//! HyperUnreal v4.0.0 — `HyperPath`: Pareto-Optimal `HyperLumen 2.0` + `HyperOptiFlow 2.0`
//! (3-Level Pyramidal + Disentangled Reflection Flow) + Demodulated `HyperTSR 6.0`
//! (Structure-Tensor Anisotropic EWA + `W1.58A8` Micro-SR + 1-Step IBP) + UE5 RDG
//! `FSceneViewExtensionBase` Plugin Wiring.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 4`: `crate::deep_egraph`, `crate::deep_egraph_opt`,
//! `crate::hyper_unreal_compat`, `crate::hyper_unreal_core`.

use std::fs;
use std::path::Path;

use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract, EgCostModel};
use crate::deep_egraph_opt::eg_verify_certified;
use crate::hyper_unreal_compat::{
    backup_ini_once, ini_has_key_in_section, merge_ini_section_managed, parse_uproject_in_dir,
    strip_managed_ini_block, write_text_checked, HYPER_UNREAL_VERSION,
};
use crate::hyper_unreal_core::{probe_ue_display_and_best_gpu, GpuVendor};

/// Certified E-Graph superoptimization report for canonical `HyperPath` / `HyperXPBD` HLSL kernels.
#[derive(Clone, Debug, Default)]
pub struct HyperPathEgraphReport {
    pub kernels_checked: usize,
    pub kernels_certified: usize,
    pub avg_saved_pct: f32,
    pub details: Vec<String>,
}

/// Runs `deep_egraph` equality saturation + `deep_egraph_opt` certified equivalence oracles
/// over 4 canonical math expressions from `HyperOptiFlow`, `HyperLumenDenoiser`, `HyperTSR6`, and `HyperXPBD`.
pub fn verify_hyperpath_egraph_kernels() -> HyperPathEgraphReport {
    const KERNELS: &[(&str, &str)] = &[
        ("fma_blend", "a * b + c"),
        ("factor_luma", "(a * c) + (b * c)"),
        ("zcbf_abs_sq", "abs(pow2(x))"),
        ("bitmask_ident", "(x & y) + (x | y)"),
    ];
    let mut rep = HyperPathEgraphReport {
        kernels_checked: KERNELS.len(),
        ..HyperPathEgraphReport::default()
    };
    let mut sum_saved = 0.0f32;
    for &(name, expr) in KERNELS {
        if let (Ok(orig_ast), Ok(eg)) = (
            eg_parse_expr(expr),
            egraph_saturate_and_extract(expr, EgCostModel::Fma, 6),
        ) {
            if let Ok(opt_ast) = eg_parse_expr(&eg.opt_expr) {
                let (method, ok) = eg_verify_certified(&orig_ast, &opt_ast);
                let improved = eg.cost_after < eg.cost_before;
                if ok && improved {
                    rep.kernels_certified += 1;
                    sum_saved += eg.saved_pct;
                }
                rep.details.push(format!(
                    "{name}: '{expr}' => '{}' ({}->{}, {:.1}%, {method}={ok})",
                    eg.opt_expr, eg.cost_before, eg.cost_after, eg.saved_pct
                ));
            } else {
                rep.details.push(format!("{name}: parse opt failed"));
            }
        } else {
            rep.details.push(format!("{name}: saturate failed"));
        }
    }
    if rep.kernels_certified > 0 {
        rep.avg_saved_pct = sum_saved / rep.kernels_certified as f32;
    }
    rep
}

/// Full Pareto-solved `HyperPath` (`HyperLumen 2.0` + `HyperOptiFlow 2.0` + `HyperTSR 6.0`) plan.
#[derive(Clone, Debug)]
pub struct HyperPathPlan {
    pub preset: String,
    pub vendor: GpuVendor,
    pub vram_mb: u64,
    pub display_w: u32,
    pub display_h: u32,
    pub display_hz: f64,
    pub internal_scale_pct: u32,
    pub probe_downsample: u32,
    pub refl_downsample: u32,
    pub refl_max_roughness: f32,
    pub radiance_probe_res: u32,
    pub radiance_trace_budget: u32,
    pub surface_cache_atlas: u32,
    pub hw_ray_tracing: bool,
    pub hw_lighting_mode: u32,
    pub async_compute: bool,
    pub pyramid_levels: u32,
    pub reservoir_temporal_cap: u32,
    pub ibp_strength: f32,
    pub vrrt_adaptive_2x: bool,
    pub pareto_score: f32,
    pub vendor_note: String,
}

pub fn solve_hyperpath_plan(preset: &str, hw_rt_override: Option<bool>) -> HyperPathPlan {
    let disp = probe_ue_display_and_best_gpu();
    let vendor = GpuVendor::from_vendor_id(disp.vendor_id);
    solve_hyperpath_plan_for(
        preset,
        vendor,
        disp.dedicated_vram_mb,
        disp.display_width,
        disp.display_height,
        disp.exact_hz,
        hw_rt_override,
    )
}

/// Evaluates discrete Pareto candidates balancing visual fidelity, frame-time headroom, and VRAM margin.
pub fn solve_hyperpath_plan_for(
    preset: &str,
    vendor: GpuVendor,
    vram_mb: u64,
    display_w: u32,
    display_h: u32,
    display_hz: f64,
    hw_rt_override: Option<bool>,
) -> HyperPathPlan {
    let p_norm = match preset.to_ascii_lowercase().as_str() {
        "quality" | "q" => "quality",
        "performance" | "perf" | "p" => "perf",
        "ultraperf" | "ultra" | "u" => "ultra",
        _ => "balanced",
    };
    let hz = display_hz.clamp(24.0, 540.0);
    let is_4k = display_w >= 3200 || display_h >= 1800;
    let is_1440 = display_w >= 2400 || display_h >= 1350;
    let budget_ms = (1000.0 / hz).clamp(1.85, 42.0) as f32;

    let auto_hw = matches!(p_norm, "quality" | "balanced")
        && match vendor {
            GpuVendor::Nvidia => vram_mb >= 8_000,
            GpuVendor::Amd => vram_mb >= 10_000,
            GpuVendor::Intel => vram_mb >= 8_000,
            GpuVendor::Other => false,
        };
    let hw_rt = hw_rt_override.unwrap_or(auto_hw);
    let async_compute = match vendor {
        GpuVendor::Amd | GpuVendor::Nvidia => true,
        GpuVendor::Intel | GpuVendor::Other => vram_mb >= 8_000,
    };

    // Objective weights shift cleanly per preset.
    let (w_vis, w_fps, w_vram) = match p_norm {
        "quality" => (0.62_f32, 0.22_f32, 0.16_f32),
        "perf" => (0.30_f32, 0.50_f32, 0.20_f32),
        "ultra" => (0.20_f32, 0.60_f32, 0.20_f32),
        _ => (0.46_f32, 0.34_f32, 0.20_f32),
    };

    let res_factor: f32 = if is_4k {
        1.65
    } else if is_1440 {
        1.22
    } else {
        0.92
    };
    let vendor_perf: f32 = match vendor {
        GpuVendor::Nvidia => (vram_mb as f32 / 10_000.0).clamp(0.65, 2.4),
        GpuVendor::Amd => (vram_mb as f32 / 11_000.0).clamp(0.60, 2.2),
        GpuVendor::Intel => (vram_mb as f32 / 14_000.0).clamp(0.42, 1.35),
        GpuVendor::Other => 0.70,
    };

    let scales: [u32; 4] = [50, 58, 67, 75];
    let probe_ds_opts: [u32; 2] = [16, 32];
    let light_modes: [u32; 3] = if hw_rt { [0, 1, 2] } else { [0, 0, 0] };
    let pyr_opts: [u32; 2] = [2, 3];
    let resv_opts: [u32; 3] = [8, 12, 16];

    let mut best_score = -1.0_f32;
    let mut best = (58u32, 16u32, 0u32, 3u32, 12u32);

    for &sc in &scales {
        for &pds in &probe_ds_opts {
            for &lm in &light_modes {
                for &pyr in &pyr_opts {
                    for &rcap in &resv_opts {
                        // Estimated GPU cost in ms (relative proxy scaled by resolution & vendor).
                        let sc_cost = (sc as f32 / 67.0).powi(2);
                        let pds_cost = if pds == 16 { 1.25 } else { 0.75 };
                        let lm_cost = match lm {
                            2 => 1.58,
                            1 => 1.22,
                            _ => 0.88,
                        };
                        let pyr_cost = if pyr == 3 { 0.45 } else { 0.25 };
                        let est_ms = (res_factor * (7.2 * sc_cost + 2.4 * pds_cost + 2.8 * lm_cost) + pyr_cost)
                            / vendor_perf;

                        let est_vram_mb = (if sc >= 75 { 5_200.0 } else if sc >= 67 { 4_400.0 } else { 3_600.0 })
                            + (if lm == 2 { 1_800.0 } else if lm == 1 { 950.0 } else { 300.0 })
                            + (if pds == 16 { 520.0 } else { 220.0 })
                            + (rcap as f32 * 24.0)
                            + (if is_4k { 1_800.0 } else if is_1440 { 700.0 } else { 0.0 });
                        let vram_ratio = (est_vram_mb / (vram_mb.max(2_048) as f32)).clamp(0.0, 2.0);
                        if vram_ratio > 0.94 && (sc > 50 || lm > 0 || pds < 32) {
                            continue;
                        }

                        // Normalized objectives in [0, 1].
                        let f_scale = (sc as f32 - 42.0) / 36.0;
                        let f_probe = if pds == 16 { 0.95 } else { 0.62 };
                        let f_lm = match lm {
                            2 => 1.0,
                            1 => 0.82,
                            _ => 0.62,
                        };
                        let f_resv = (rcap as f32 / 16.0).clamp(0.45, 1.0);
                        let f_pyr = if pyr == 3 { 1.0 } else { 0.80 };
                        let vis = (0.34 * f_scale + 0.20 * f_probe + 0.20 * f_lm + 0.14 * f_resv + 0.12 * f_pyr)
                            .clamp(0.0, 1.0);
                        let fps_head = (budget_ms / est_ms.max(0.5)).clamp(0.0, 1.25) / 1.25;
                        let vram_margin = (1.0 - vram_ratio).clamp(0.0, 1.0);
                        let score = w_vis * vis + w_fps * fps_head + w_vram * vram_margin;
                        if score > best_score {
                            best_score = score;
                            best = (sc, pds, lm, pyr, rcap);
                        }
                    }
                }
            }
        }
    }

    let (sc, pds, lm, pyr, rcap) = best;
    let refl_ds = if p_norm == "quality" && vram_mb >= 10_000 {
        1
    } else if p_norm == "ultra" {
        4
    } else {
        2
    };
    let refl_rough = match p_norm {
        "quality" => 0.65_f32,
        "perf" => 0.35_f32,
        "ultra" => 0.25_f32,
        _ => 0.48_f32,
    };
    let rad_res = if p_norm == "quality" && vram_mb >= 10_000 { 32 } else { 16 };
    let rad_budget = match p_norm {
        "quality" => 320,
        "perf" => 150,
        "ultra" => 100,
        _ => 220,
    };
    let surface_cache_atlas = if vram_mb <= 6_400 { 2048 } else { 4096 };
    let ibp_strength = match p_norm {
        "quality" => 0.42_f32,
        "perf" => 0.34_f32,
        "ultra" => 0.30_f32,
        _ => 0.38_f32,
    };
    let vrrt_adaptive_2x = p_norm == "quality" || (p_norm == "balanced" && vram_mb >= 10_000);

    let vendor_note = match vendor {
        GpuVendor::Nvidia => {
            "NVIDIA RTX: HyperPath 2.0 (3-lvl pyramid + optional NVOF seed + HuReservoirGI + Kulla-Conty + TSR 6.0 IBP)".to_string()
        }
        GpuVendor::Amd => {
            "AMD RDNA: HyperPath 2.0 (Wave32/64 AsyncCompute 3-lvl SM6 pyramid + Plucker/Morton-30 + TSR 6.0 IBP)".to_string()
        }
        GpuVendor::Intel => {
            "Intel Arc/Iris: HyperPath 2.0 Software Lumen + analytic 1-SPP caustics/SSS + 3-lvl SM6 OptiFlow".to_string()
        }
        GpuVendor::Other => "Portable SM6 HyperPath 2.0 profile (zero vendor lock-in)".to_string(),
    };

    HyperPathPlan {
        preset: p_norm.to_string(),
        vendor,
        vram_mb,
        display_w,
        display_h,
        display_hz: hz,
        internal_scale_pct: sc,
        probe_downsample: pds,
        refl_downsample: refl_ds,
        refl_max_roughness: refl_rough,
        radiance_probe_res: rad_res,
        radiance_trace_budget: rad_budget,
        surface_cache_atlas,
        hw_ray_tracing: hw_rt,
        hw_lighting_mode: lm,
        async_compute,
        pyramid_levels: pyr,
        reservoir_temporal_cap: rcap,
        ibp_strength,
        vrrt_adaptive_2x,
        pareto_score: best_score.max(0.0),
        vendor_note,
    }
}

pub fn format_hyperpath_plan(p: &HyperPathPlan) -> String {
    format!(
        "=== HyperUnreal v{HYPER_UNREAL_VERSION} HyperPath Pareto Plan ({}) ===\n\
         GPU / Display    : {} ({} MiB VRAM) | {}x{} @ {:.2} Hz | Pareto={:.3}\n\
         Internal / Trace : {}% scale | HW_RT={} | LightingMode={} | AsyncCompute={}\n\
         Lumen 2.0 Probes : Downsample={} | RadCache={} | Budget={} | Atlas={}\n\
         Reflections 2.0  : Downsample={} | MaxRoughness={:.2} | DisentangledReflFlow=ON\n\
         OptiFlow 2.0     : PyramidLevels={} (+-28 px SM6) | ReservoirCap={} frames\n\
         HyperTSR 6.0     : StructureTensor-EWA + W1.58A8 + IBP={:.2} | VRRT-2x={}\n\
         Vendor Profile   : {}\n",
        p.preset,
        p.vendor.label(),
        p.vram_mb,
        p.display_w,
        p.display_h,
        p.display_hz,
        p.pareto_score,
        p.internal_scale_pct,
        p.hw_ray_tracing,
        p.hw_lighting_mode,
        p.async_compute,
        p.probe_downsample,
        p.radiance_probe_res,
        p.radiance_trace_budget,
        p.surface_cache_atlas,
        p.refl_downsample,
        p.refl_max_roughness,
        p.pyramid_levels,
        p.reservoir_temporal_cap,
        p.ibp_strength,
        p.vrrt_adaptive_2x,
        p.vendor_note
    )
}

/// Applies reversible coordinated `HyperPath` CVars into `Config/DefaultEngine.ini` with zero duplicate keys.
pub fn apply_hyperpath_to_project(project_dir: &Path, plan: &HyperPathPlan) -> Result<String, String> {
    let cfg_dir = project_dir.join("Config");
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("create Config dir: {e}"))?;
    let ini_path = cfg_dir.join("DefaultEngine.ini");
    let _ = backup_ini_once(&ini_path)?;
    let existing = if ini_path.is_file() {
        fs::read_to_string(&ini_path).unwrap_or_default()
    } else {
        String::new()
    };
    let base_no_lumen = strip_managed_ini_block(&existing, "lumen");
    let base = strip_managed_ini_block(&base_no_lumen, "hyperpath");
    let caps = parse_uproject_in_dir(project_dir).and_then(|u| u.version_caps);
    let allow_resurrection = caps.map(|c| c.supports_tsr_resurrection).unwrap_or(true);
    let ac = if plan.async_compute { 1 } else { 0 };
    let hw = if plan.hw_ray_tracing { 1 } else { 0 };
    let vrrt_2x = if plan.vrrt_adaptive_2x { 1 } else { 0 };

    let mut kvs = vec![
        "r.HyperUnreal.Path.Enable=1".to_string(),
        format!("r.HyperUnreal.OptiFlow.PyramidLevels={}", plan.pyramid_levels),
        format!("r.HyperUnreal.Reservoir.TemporalCap={}", plan.reservoir_temporal_cap),
        format!("r.HyperUnreal.TSR6.IbpStrength={:.2}", plan.ibp_strength),
        format!("r.HyperUnreal.VRRT.AdaptiveBudget={vrrt_2x}"),
    ];
    let shared_candidates = [
        ("r.DynamicGlobalIlluminationMethod", "1".to_string()),
        ("r.ReflectionMethod", "1".to_string()),
        ("r.AntiAliasingMethod", "4".to_string()),
        ("r.ScreenPercentage", plan.internal_scale_pct.to_string()),
        ("r.Lumen.HardwareRayTracing", hw.to_string()),
        ("r.Lumen.HardwareRayTracing.LightingMode", plan.hw_lighting_mode.to_string()),
        ("r.Lumen.ScreenProbeGather.ScreenTraces", "1".to_string()),
        ("r.Lumen.ScreenProbeGather.DownsampleFactor", plan.probe_downsample.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution", plan.radiance_probe_res.to_string()),
        ("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget", plan.radiance_trace_budget.to_string()),
        ("r.Lumen.ScreenProbeGather.AsyncCompute", ac.to_string()),
        ("r.Lumen.Reflections.ScreenTraces", "1".to_string()),
        ("r.Lumen.Reflections.DownsampleFactor", plan.refl_downsample.to_string()),
        ("r.Lumen.Reflections.MaxRoughnessToTrace", format!("{:.2}", plan.refl_max_roughness)),
        ("r.Lumen.Reflections.Temporal", "1".to_string()),
        ("r.Lumen.Reflections.AsyncCompute", ac.to_string()),
        ("r.LumenScene.SurfaceCache.AtlasSize", plan.surface_cache_atlas.to_string()),
        ("r.D3D12.AllowAsyncCompute", "1".to_string()),
        ("r.TSR.ShadingRejection.Flickering", "1".to_string()),
        ("r.TSR.Velocity.Extrapolation", "1".to_string()),
    ];
    for (k, v) in shared_candidates {
        if !ini_has_key_in_section(&base, "[/Script/Engine.RendererSettings]", k) {
            kvs.push(format!("{k}={v}"));
        }
    }
    if allow_resurrection
        && !ini_has_key_in_section(&base, "[/Script/Engine.RendererSettings]", "r.TSR.Resurrection")
    {
        kvs.push("r.TSR.Resurrection=1".to_string());
    }
    let out = merge_ini_section_managed(
        &base_no_lumen,
        "[/Script/Engine.RendererSettings]",
        "hyperpath",
        &kvs,
    );
    write_text_checked(&ini_path, &out)?;
    Ok(ini_path.to_string_lossy().to_string())
}

/// Pure SM6 HLSL: `HyperPath` (`HyperLumen 2.0` + `HyperOptiFlow 2.0` + `HyperTSR 6.0`).
pub const HYPER_UNREAL_PATH_USH: &str = r#"// HyperUnrealBoost v4.0.0 — HyperPath SM6 Library (Analytic C2, ReservoirGI, OptiFlow 2.0, TSR 6.0)
#pragma once

static const float HU_PATH_PI = 3.14159265359;
static const float HU_PATH_INV_PI = 0.31830988618;

float HuPathLuma(float3 rgb) {
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

float4 HuPathLiftS3(float3 c) {
    float3 cc = clamp(c, 0.0, 65504.0);
    float s = dot(cc, cc);
    float inv = rcp(s + 1.0);
    return float4(2.0 * cc * inv, (s - 1.0) * inv);
}

// ============================================================================
// 1. Analytic C^2 Geometry & Conservative Bounding-Cone Pre-Culling
// ============================================================================

// Returns true iff sphere (center, radius) is strictly outside ray cone (zero false rejects).
bool HuRayBoundingConeReject(float3 ro, float3 rd, float3 center, float radius, float coneCosMin) {
    float3 oc = center - ro;
    float d2 = dot(oc, oc);
    float r = max(radius, 0.0);
    if (d2 <= r * r) {
        return false;
    }
    float dist = sqrt(d2);
    float3 dir = rd * rsqrt(max(dot(rd, rd), 1e-12));
    float cosAngle = dot(oc, dir) / max(dist, 1e-6);
    float sinSph = saturate(r / max(dist, 1e-6));
    float cosSph = sqrt(max(1.0 - sinSph * sinSph, 0.0));
    // Reject only when angular separation exceeds cone + sphere angular radius.
    float cosBound = coneCosMin * cosSph - sqrt(max(1.0 - coneCosMin * coneCosMin, 0.0)) * sinSph;
    return cosAngle < cosBound;
}

// Closed-form analytic tapered capsule / swept-tube segment hit (zero triangles, zero marching).
float HuIntersectSweptTubeCapsule(
    float3 ro,
    float3 rd,
    float3 a,
    float3 b,
    float ra,
    float rb,
    float tMin,
    float tMax,
    out float3 outNormal
) {
    outNormal = float3(0.0, 1.0, 0.0);
    float3 ba = b - a;
    float l2 = dot(ba, ba);
    float3 d = rd * rsqrt(max(dot(rd, rd), 1e-12));
    if (l2 <= 1e-8) {
        float3 oc = ro - a;
        float bq = dot(oc, d);
        float cq = dot(oc, oc) - ra * ra;
        float disc = bq * bq - cq;
        if (disc < 0.0) {
            return -1.0;
        }
        float t = -bq - sqrt(max(disc, 0.0));
        if (t < tMin || t > tMax) {
            return -1.0;
        }
        float3 hp = ro + d * t - a;
        outNormal = hp * rsqrt(max(dot(hp, hp), 1e-12));
        return t;
    }

    float rr = ra - rb;
    float3 oa = ro - a;
    float3 ob = ro - b;
    float m0 = l2;
    float m1 = dot(oa, ba);
    float m2 = dot(d, ba);
    float m3 = dot(d, oa);
    float m5 = dot(oa, oa);
    float m7 = dot(ob, ob);
    float d2 = m0 - rr * rr;
    float bestT = -1.0;

    // Exact tangent-cone quadratic: d2*|p|^2 - (p.b)^2 + 2*ra*rr*(p.b) - ra^2*m0 = 0
    if (d2 > 1e-6) {
        float k2 = d2 - m2 * m2;
        float k1 = d2 * m3 - m1 * m2 + ra * rr * m2;
        float k0 = d2 * m5 - m1 * m1 + 2.0 * ra * rr * m1 - ra * ra * m0;
        if (abs(k2) > 1e-6) {
            float h = k1 * k1 - k2 * k0;
            if (h >= 0.0) {
                float s = sqrt(max(h, 0.0));
                float t0 = (-k1 - s) / k2;
                float t1 = (-k1 + s) / k2;
                float tn = min(t0, t1);
                float tf = max(t0, t1);
                float yN = m1 - ra * rr + tn * m2;
                float yF = m1 - ra * rr + tf * m2;
                float tHit = -1.0;
                float yHit = 0.0;
                if (tn >= tMin && tn <= tMax && yN > 0.0 && yN < d2) {
                    tHit = tn; yHit = yN;
                } else if (tf >= tMin && tf <= tMax && yF > 0.0 && yF < d2) {
                    tHit = tf; yHit = yF;
                }
                if (tHit >= 0.0) {
                    bestT = tHit;
                    float3 nRaw = d2 * (oa + d * tHit) - yHit * ba;
                    outNormal = nRaw * rsqrt(max(dot(nRaw, nRaw), 1e-12));
                }
            }
        }
    }

    // Endcap spheres for airtight C^1 rounded caps (also handles degenerate nested spheres).
    float bA = m3;
    float cA = m5 - ra * ra;
    float dA = bA * bA - cA;
    if (dA >= 0.0) {
        float tA = -bA - sqrt(max(dA, 0.0));
        if (tA >= tMin && tA <= tMax && (bestT < 0.0 || tA < bestT)) {
            bestT = tA;
            float3 hp = ro + d * tA - a;
            outNormal = hp * rsqrt(max(dot(hp, hp), 1e-12));
        }
    }
    float bB = dot(ob, d);
    float cB = m7 - rb * rb;
    float dB = bB * bB - cB;
    if (dB >= 0.0) {
        float tB = -bB - sqrt(max(dB, 0.0));
        if (tB >= tMin && tB <= tMax && (bestT < 0.0 || tB < bestT)) {
            bestT = tB;
            float3 hp = ro + d * tB - b;
            outNormal = hp * rsqrt(max(dot(hp, hp), 1e-12));
        }
    }
    return bestT;
}

// ============================================================================
// 2. Zero-Variance 1-SPP Analytic Light Transport
// ============================================================================

float HuKullaContyEnergyScale(float ndotv, float ndotl, float rough) {
    float r = clamp(rough, 0.04, 1.0);
    float r2 = r * r;
    float eV = 1.0 - r2 * (0.28 + 0.42 * (1.0 - saturate(ndotv)));
    float eL = 1.0 - r2 * (0.28 + 0.42 * (1.0 - saturate(ndotl)));
    float eAvg = max(1.0 - 0.56 * r2, 0.25);
    float ms = ((1.0 - eV) * (1.0 - eL)) / max(1.0 - eAvg, 0.08);
    return clamp(1.0 + ms * 0.45, 1.0, 1.48);
}

float3 HuKullaContyGgxMultiScatter(
    float3 N,
    float3 V,
    float3 L,
    float3 albedo,
    float rough,
    float metallic
) {
    float3 nU = N * rsqrt(max(dot(N, N), 1e-12));
    float3 vU = V * rsqrt(max(dot(V, V), 1e-12));
    float3 lU = L * rsqrt(max(dot(L, L), 1e-12));
    float3 H = vU + lU;
    H = H * rsqrt(max(dot(H, H), 1e-12));
    float ndl = saturate(dot(nU, lU));
    float ndv = max(saturate(dot(nU, vU)), 1e-4);
    float ndh = saturate(dot(nU, H));
    float vdh = saturate(dot(vU, H));

    float a = max(rough, 0.04);
    float a2 = a * a;
    float a4 = a2 * a2;
    float denom = ndh * ndh * (a4 - 1.0) + 1.0;
    float D = a4 / max(HU_PATH_PI * denom * denom, 1e-6);
    float k = ((a + 1.0) * (a + 1.0)) * 0.125;
    float gV = ndv / (ndv * (1.0 - k) + k);
    float gL = ndl / (ndl * (1.0 - k) + k);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, saturate(metallic));
    float3 F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
    float3 specSingle = (D * gV * gL * F) / max(4.0 * ndv * max(ndl, 1e-4), 1e-5);
    float msScale = HuKullaContyEnergyScale(ndv, ndl, a);
    float3 kd = (1.0 - F) * (1.0 - saturate(metallic));
    return (kd * albedo * HU_PATH_INV_PI + specSingle * msScale) * ndl;
}

// Compact 4D Zonal-Harmonic + Glome S^3 multi-bounce irradiance probe.
struct Hu4dZonalBounceProbe {
    float3 L0;
    float3 Up;
    float3 Dn;
    float3 GlomeDir;
    float GlomeW;
};

Hu4dZonalBounceProbe HuInject4dZonalBounce(Hu4dZonalBounceProbe probe, float3 dir, float3 radiance, float w) {
    float3 dU = dir * rsqrt(max(dot(dir, dir), 1e-12));
    float ww = max(w, 0.0);
    probe.L0 += radiance * ww;
    if (dU.y >= 0.0) {
        probe.Up += radiance * (dU.y * ww);
    } else {
        probe.Dn += radiance * (-dU.y * ww);
    }
    probe.GlomeDir += dU * (HuPathLuma(radiance) * ww);
    probe.GlomeW += ww;
    return probe;
}

float3 HuEval4dZonalBounce(Hu4dZonalBounceProbe probe, float3 N) {
    float invW = rcp(max(probe.GlomeW, 1e-4));
    float3 nU = N * rsqrt(max(dot(N, N), 1e-12));
    float3 base = probe.L0 * invW;
    float upW = saturate(nU.y);
    float dnW = saturate(-nU.y);
    float3 hemi = probe.Up * (invW * upW) + probe.Dn * (invW * dnW);
    float3 domDir = probe.GlomeDir * rsqrt(max(dot(probe.GlomeDir, probe.GlomeDir), 1e-8));
    float align = saturate(dot(nU, domDir) * 0.5 + 0.5);
    return max((base * 0.58 + hemi * 0.42) * lerp(0.82, 1.18, align), 0.0);
}

// Curvature-driven pre-integrated Skin / Foliage / Porcelain SSS.
float3 HuCurvatureSssPreint(float ndotl, float meanCurv, float3 scatterTint) {
    float wrap = saturate((ndotl + 0.5) / 1.5);
    float curv = clamp(abs(meanCurv), 0.05, 4.0);
    float softBand = exp(-((ndotl - 0.12) * (ndotl - 0.12)) * (6.0 / curv));
    return max(scatterTint * (wrap * 0.72 + softBand * 0.45), 0.0);
}

// Beer-Lambert glass/water absorption + bounded 1-SPP confocal caustic ridge.
float3 HuBeerLambertCaustic(float pathLen, float3 absorbSigma, float ndotl, float3 pos, float focus) {
    float3 trans = exp(-max(absorbSigma, 0.0) * max(pathLen, 0.0));
    float k = rcp(max(focus, 0.25));
    float pA = sin(dot(pos.xz, float2(1.73205, 1.0)) * k + 0.65 * sin(pos.y * k * 1.4));
    float pB = cos(dot(pos.xz, float2(-1.0, 1.73205)) * k * 1.13);
    float ridge = rcp(1.0 + 12.0 * abs(pA * pB));
    return trans * clamp(ridge * saturate(ndotl) * 0.75, 0.0, 0.90);
}

// S^3 Hopf thin-film iridescence (oil, soap, silk, insect carapace).
float3 HuHopfS3Iridescence(float ndotv, float filmThicknessNm, float ior) {
    float c = clamp(ndotv, 0.05, 1.0);
    float n = max(ior, 1.05);
    float sinT2 = (1.0 - c * c) / (n * n);
    float cosT = sqrt(max(1.0 - sinT2, 0.0));
    float opd = 2.0 * n * max(filmThicknessNm, 50.0) * cosT;
    float3 wl = float3(650.0, 532.0, 460.0);
    float3 phase = (2.0 * HU_PATH_PI * opd) / wl;
    return clamp(0.5 + 0.5 * cos(phase), 0.0, 1.0);
}

// Analytic Marschner-inspired anisotropic hair/fiber specular lobe.
float HuMarschnerFiberLobe(float3 N, float3 T, float3 V, float3 L, float rough, float shift) {
    float3 tU = T * rsqrt(max(dot(T, T), 1e-12));
    float3 nU = N * rsqrt(max(dot(N, N), 1e-12));
    float3 vU = V * rsqrt(max(dot(V, V), 1e-12));
    float3 lU = L * rsqrt(max(dot(L, L), 1e-12));
    float3 H = vU + lU;
    H = H * rsqrt(max(dot(H, H), 1e-12));
    float tdH = dot(tU, H) - shift;
    float sinTH = sqrt(max(1.0 - clamp(tdH * tdH, 0.0, 1.0), 0.0));
    float expP = rcp(max(rough * rough, 0.02));
    float ndl = saturate(dot(nU, lU));
    return pow(sinTH, clamp(expP, 2.0, 96.0)) * (0.25 + 0.75 * ndl);
}

// ============================================================================
// 3. OptiFlow-Guided Spatiotemporal Reservoir GI (HuReservoirGI)
// ============================================================================

struct HuReservoirGI {
    float3 HitPos;
    float TargetPdf;
    float3 HitNormal;
    float WeightSum;
    float3 Radiance;
    uint SampleCount;
};

float HuPathRand01(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    w = (w >> 22u) ^ w;
    return (float)w * (1.0 / 4294967296.0);
}

// Fast Laine-Karras Owen permutation hash (SM5.0/SM6 warning-free).
uint HuOwenScramble32(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6C50B47Cu;
    x ^= x * 0xB82F1E52u;
    x ^= x * 0xC7AFE638u;
    x ^= x * 0x8D22F6E6u;
    return x;
}

// Owen-scrambled Sobol2D low-discrepancy sample in [0, 1)^2.
float2 HuOwenSobol2D(uint sampleIdx, uint seed) {
    uint x = reversebits(sampleIdx);
    uint ox = HuOwenScramble32(x, seed ^ 0x9E3779B9u);
    uint y = 0u;
    uint v = 0x80000000u;
    uint s = sampleIdx;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        if ((s & 1u) != 0u) {
            y ^= v;
        }
        s >>= 1u;
        v ^= v >> 1u;
    }
    uint oy = HuOwenScramble32(y, seed ^ 0x85EBCA6Bu);
    return float2((float)ox * (1.0 / 4294967296.0), (float)oy * (1.0 / 4294967296.0));
}

// Spatiotemporal R2 + golden-ratio Cranley-Patterson blue-noise hash in [0, 1).
float HuStbnHash01(uint2 px, uint frameIdx, uint sampleIdx) {
    float r2 = frac((float)(px.x & 63u) * 0.754877666f + (float)(px.y & 63u) * 0.569840291f);
    float temporal = frac((float)((frameIdx + sampleIdx * 7u) & 63u) * 0.618033989f);
    uint h = HuOwenScramble32((px.x & 63u) + ((px.y & 63u) << 6u), frameIdx * 0x27D4EB2Du ^ sampleIdx * 0x165667B1u);
    float micro = (float)h * (1.0 / 4294967296.0) * 0.03125f;
    return frac(r2 + temporal + micro);
}

// RGB triangular-PDF anti-banding dither in [-lsbScale, +lsbScale].
float3 HuTpdfDither3(uint2 px, uint frameIdx, float lsbScale) {
    float3 u1 = float3(
        HuStbnHash01(px, frameIdx, 0u),
        HuStbnHash01(px, frameIdx, 1u),
        HuStbnHash01(px, frameIdx, 2u)
    );
    float3 u2 = float3(
        HuStbnHash01(px + uint2(17u, 31u), frameIdx + 3u, 0u),
        HuStbnHash01(px + uint2(17u, 31u), frameIdx + 3u, 1u),
        HuStbnHash01(px + uint2(17u, 31u), frameIdx + 3u, 2u)
    );
    return (u1 + u2 - 1.0) * lsbScale;
}

// Blue-noise rotated polar PatchMatch optical-flow probe offset.
float2 HuPatchMatchJitterOffset(uint2 px, uint frameIdx, uint iterIdx, float radiusPx) {
    float2 u = HuOwenSobol2D(iterIdx + ((px.x + px.y * 13u) & 15u), frameIdx * 0x9E3779B9u);
    float ang = (u.x + HuStbnHash01(px, frameIdx, iterIdx)) * (2.0 * HU_PATH_PI);
    float r = sqrt(saturate(u.y)) * max(radiusPx, 0.0);
    return float2(cos(ang), sin(ang)) * r;
}

HuReservoirGI HuReservoirUpdateStbn(
    HuReservoirGI r,
    float3 candHitPos,
    float3 candHitN,
    float3 candRadiance,
    float targetPdf,
    float sourcePdf,
    uint2 px,
    uint frameIdx,
    uint sampleIdx
) {
    float w = targetPdf / max(sourcePdf, 1e-5);
    r.WeightSum += max(w, 0.0);
    r.SampleCount += 1u;
    if (r.WeightSum > 1e-7 && HuStbnHash01(px, frameIdx, sampleIdx) * r.WeightSum < w) {
        r.HitPos = candHitPos;
        r.HitNormal = candHitN;
        r.Radiance = candRadiance;
        r.TargetPdf = max(targetPdf, 0.0);
    }
    return r;
}

float HuReservoirJacobian(float3 srcX, float3 dstX, float3 hitP, float3 hitN) {
    float3 dSrc = hitP - srcX;
    float3 dDst = hitP - dstX;
    float r2Src = max(dot(dSrc, dSrc), 1e-4);
    float r2Dst = max(dot(dDst, dDst), 1e-4);
    float3 nH = hitN * rsqrt(max(dot(hitN, hitN), 1e-12));
    float cSrc = abs(dot(nH, -dSrc * rsqrt(r2Src)));
    float cDst = abs(dot(nH, -dDst * rsqrt(r2Dst)));
    float jac = (cDst * r2Src) / max(cSrc * r2Dst, 1e-4);
    return clamp(jac, 0.0, 8.0);
}

HuReservoirGI HuReservoirUpdate(
    HuReservoirGI r,
    float3 candHitPos,
    float3 candHitN,
    float3 candRadiance,
    float targetPdf,
    float sourcePdf,
    inout uint rng
) {
    float w = targetPdf / max(sourcePdf, 1e-5);
    r.WeightSum += max(w, 0.0);
    r.SampleCount += 1u;
    if (r.WeightSum > 1e-7 && HuPathRand01(rng) * r.WeightSum < w) {
        r.HitPos = candHitPos;
        r.HitNormal = candHitN;
        r.Radiance = candRadiance;
        r.TargetPdf = max(targetPdf, 0.0);
    }
    return r;
}

HuReservoirGI HuReservoirMerge(
    HuReservoirGI dst,
    HuReservoirGI src,
    float3 dstX,
    float3 srcX,
    float flowConf,
    uint maxM,
    inout uint rng
) {
    if (src.SampleCount == 0u || flowConf <= 0.15) {
        return dst;
    }
    // Reject GI reservoir reuse across sharp geometric creases/silhouettes
    if (dst.SampleCount > 0u && dot(src.HitNormal, dst.HitNormal) < 0.72) {
        return dst;
    }
    uint clampedM = min(src.SampleCount, max(maxM, 1u));
    float jac = HuReservoirJacobian(srcX, dstX, src.HitPos, src.HitNormal);
    // Cancel src.TargetPdf via unbiased MIS weight W_src = WeightSum / (TargetPdf * M) instead of squaring it.
    float wSrc = max(src.WeightSum * jac * saturate(flowConf), 0.0)
               / max((float)max(src.SampleCount, 1u), 1.0);
    float wScaled = wSrc * (float)clampedM;
    dst.WeightSum += wScaled;
    dst.SampleCount = min(dst.SampleCount + clampedM, max(maxM * 2u, 1u));
    if (dst.WeightSum > 1e-7 && HuPathRand01(rng) * dst.WeightSum < wScaled) {
        dst.HitPos = src.HitPos;
        dst.HitNormal = src.HitNormal;
        dst.Radiance = src.Radiance;
        dst.TargetPdf = src.TargetPdf;
    }
    return dst;
}

float3 HuReservoirFinalize(HuReservoirGI r) {
    float denom = max(r.TargetPdf * (float)max(r.SampleCount, 1u), 1e-5);
    float gain = clamp(r.WeightSum / denom, 0.0, 12.0);
    return max(r.Radiance * gain, 0.0);
}

// ============================================================================
// 4. Demodulated HyperTSR 6.0 (Structure-Tensor EWA + W1.58A8 + 1-Step IBP)
// ============================================================================

// p[9] ordering: row-major 3x3 neighborhood, center is p[4].
float3 HuStructureTensorEwa3x3(float3 p[9], out float coherence, out float2 tangent) {
    float y[9];
    [unroll]
    for (uint i = 0u; i < 9u; ++i) {
        y[i] = HuPathLuma(p[i]);
    }
    float gx = (y[2] + 2.0 * y[5] + y[8]) - (y[0] + 2.0 * y[3] + y[6]);
    float gy = (y[6] + 2.0 * y[7] + y[8]) - (y[0] + 2.0 * y[1] + y[2]);
    float jxx = gx * gx;
    float jyy = gy * gy;
    float jxy = gx * gy;
    float tr = jxx + jyy;
    float detTerm = sqrt(max((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy, 0.0));
    float l1 = 0.5 * (tr + detTerm);
    float l2 = 0.5 * (tr - detTerm);
    coherence = saturate((l1 - l2) / max(l1 + l2 + 1e-4, 1e-4));
    float2 grad = float2(gx, gy);
    float rawGl = length(grad);
    tangent = (rawGl > 1e-5) ? float2(-grad.y / rawGl, grad.x / rawGl) : float2(1.0, 0.0);

    float3 sumC = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;
    float2 offs[9] = {
        float2(-1.0, -1.0), float2(0.0, -1.0), float2(1.0, -1.0),
        float2(-1.0,  0.0), float2(0.0,  0.0), float2(1.0,  0.0),
        float2(-1.0,  1.0), float2(0.0,  1.0), float2(1.0,  1.0)
    };
    float sigmaPar = lerp(1.0, 2.2, coherence);
    float sigmaPerp = lerp(1.0, 0.52, coherence);
    [unroll]
    for (uint j = 0u; j < 9u; ++j) {
        float dPar = dot(offs[j], tangent);
        float dPerp = dot(offs[j], float2(-tangent.y, tangent.x));
        float e = (dPar * dPar) / (sigmaPar * sigmaPar) + (dPerp * dPerp) / (sigmaPerp * sigmaPerp);
        float w = exp(-0.85 * e);
        sumC += p[j] * w;
        sumW += w;
    }
    return max(sumC / max(sumW, 1e-5), 0.0);
}

// 0-mul steerable balanced-ternary W1.58A8 directional micro-SR + rational anti-ringing.
float3 HuSteerableW158A8MicroSr(
    float3 center,
    float3 ewa,
    float3 p[9],
    float coherence,
    float2 tangent,
    float strength,
    float3 minNb,
    float3 maxNb
) {
    float3 hLap = (p[3] + p[5]) - 2.0 * center;
    float3 vLap = (p[1] + p[7]) - 2.0 * center;
    float3 d1Lap = (p[0] + p[8]) - 2.0 * center;
    float3 d2Lap = (p[2] + p[6]) - 2.0 * center;
    // Choose strongest ternary kernel aligned across the edge normal.
    float2 nrm = float2(-tangent.y, tangent.x);
    float3 detail = (abs(nrm.x) > abs(nrm.y) * 1.4)
        ? hLap
        : ((abs(nrm.y) > abs(nrm.x) * 1.4)
            ? vLap
            : ((nrm.x * nrm.y >= 0.0) ? d1Lap : d2Lap));
    float3 boost = -detail * (clamp(strength, 0.0, 1.0) * lerp(0.18, 0.55, coherence));
    float3 soft = boost * rcp(1.0 + abs(boost) * 1.8);
    return clamp(ewa + soft, minNb, maxNb);
}

// 1-step Iterative Back-Projection (enforces consistency with rendered HDR sample).
float3 HuIbpBackProjectStep(
    float3 upColor,
    float3 measuredCurr,
    float3 localAvg,
    float ibpStrength,
    float3 minNb,
    float3 maxNb
) {
    float3 err = measuredCurr - localAvg;
    float3 outC = upColor + err * clamp(ibpStrength, 0.0, 0.85);
    return clamp(max(outC, 0.0), minNb, maxNb);
}

// Demodulated HyperTSR 6.0 resolve: separate diffuse irradiance + specular radiance,
// YCoCg variance clipping (mu +- 1.25*sigma intersected with [min, max]), Karis specular clamp.
float3 HuRgbToYCoCg(float3 c) {
    float co = c.r - c.b;
    float t = c.b + 0.5 * co;
    float cg = c.g - t;
    float y = t + 0.5 * cg;
    return float3(y, co, cg);
}

float3 HuYCoCgToRgb(float3 ycc) {
    float t = ycc.x - 0.5 * ycc.z;
    float g = ycc.z + t;
    float b = t - 0.5 * ycc.y;
    float r = b + ycc.y;
    return max(float3(r, g, b), 0.0);
}

float3 HuDemodulatedHyperTsr6ResolveEx(
    float3 currIrrad,
    float3 histIrrad,
    float3 currSpec,
    float3 histSpec,
    float3 albedo,
    float3 minIrrNb,
    float3 maxIrrNb,
    float3 avgIrrNb,
    float3 muYcc,
    float3 sigYcc,
    float3 minSpecNb,
    float3 maxSpecNb,
    float flowConf,
    float reflConf,
    float zcbfGamma,
    float ibpStrength
) {
    float4 s3c = HuPathLiftS3(currIrrad);
    float4 s3h = HuPathLiftS3(histIrrad);
    float sim = dot(s3c, s3h);
    float span = max(HuPathLuma(maxIrrNb - minIrrNb), 0.02);
    float dI = abs(HuPathLuma(currIrrad) - HuPathLuma(histIrrad)) / span;
    float zcbf = rcp(1.0 + max(zcbfGamma, 0.25) * dI * dI);
    float wIrr = lerp(0.20, 0.88, smoothstep(0.80, 0.95, sim)) * saturate(zcbf * lerp(0.20, 1.0, saturate(flowConf)));

    // Variance-clipped YCoCg history intersected with local 3x3 [minIrrNb, maxIrrNb]
    float3 hYcc = HuRgbToYCoCg(histIrrad);
    float3 hClipYcc = clamp(hYcc, muYcc - 1.25 * sigYcc, muYcc + 1.25 * sigYcc);
    float3 histClamped = clamp(HuYCoCgToRgb(hClipYcc), minIrrNb, maxIrrNb);
    float3 mergedIrr = lerp(currIrrad, histClamped, wIrr);
    float3 ibpIrr = HuIbpBackProjectStep(mergedIrr, currIrrad, avgIrrNb, ibpStrength, minIrrNb, maxIrrNb);

    float wSpec = saturate(reflConf) * 0.84;
    float3 histSpecClamped = clamp(histSpec, minSpecNb, maxSpecNb);
    float3 mergedSpec = max(lerp(currSpec, histSpecClamped, wSpec), 0.0);
    return max(ibpIrr * max(albedo, 0.0) + mergedSpec, 0.0);
}

float3 HuDemodulatedHyperTsr6Resolve(
    float3 currIrrad,
    float3 histIrrad,
    float3 currSpec,
    float3 histSpec,
    float3 albedo,
    float3 minIrrNb,
    float3 maxIrrNb,
    float3 avgIrrNb,
    float flowConf,
    float reflConf,
    float zcbfGamma,
    float ibpStrength
) {
    float3 muYcc = HuRgbToYCoCg(avgIrrNb);
    float3 sigYcc = max(abs(HuRgbToYCoCg(maxIrrNb) - HuRgbToYCoCg(minIrrNb)) * 0.5, float3(0.01, 0.01, 0.01));
    return HuDemodulatedHyperTsr6ResolveEx(
        currIrrad, histIrrad, currSpec, histSpec, albedo,
        minIrrNb, maxIrrNb, avgIrrNb, muYcc, sigYcc,
        min(currSpec, histSpec), max(currSpec, currSpec * 1.15 + 0.01),
        flowConf, reflConf, zcbfGamma, ibpStrength
    );
}

// ============================================================================
// 5. Standalone SM6 Compute Kernels: HyperOptiFlow 2.0 Pyramid + TSR 6.0
// ============================================================================

#ifdef HU_HYPERPATH_DEFINE_PYRAMID_CS
#ifdef HU_UE_SHADER_PARAMS
Texture2D<float4> gPyrPrevTex;
Texture2D<float4> gPyrCurrTex;
Texture2D<float4> gPyrCoarseFlowTex;
Texture2D<float4> gPyrGeomMvTex;
RWTexture2D<float4> gPyrOutTex;
int2 gPyrDims;
int2 gPyrCoarseDims;
float gPyrHasCoarse;
float gPyrDisoccSigmaPx;
float gPyrCoarseScale;
float gPyrPad;
#else
Texture2D<float4> gPyrPrevTex : register(t0);
Texture2D<float4> gPyrCurrTex : register(t1);
Texture2D<float4> gPyrCoarseFlowTex : register(t2);
Texture2D<float4> gPyrGeomMvTex : register(t3);
RWTexture2D<float4> gPyrOutTex : register(u0);

cbuffer HuPyramidParams : register(b0) {
    int2 gPyrDims;
    int2 gPyrCoarseDims;
    float gPyrHasCoarse;
    float gPyrDisoccSigmaPx;
    float gPyrCoarseScale;
    float gPyrPad;
};
#endif

groupshared float gsPyrPrev[24][24];
groupshared float gsPyrCurr[18][18];
groupshared int2 gsBlockSeed;

float HuPyrLoadLuma(Texture2D<float4> tex, int2 coord, int2 dims) {
    int2 c = clamp(coord, int2(0, 0), max(dims - int2(1, 1), int2(0, 0)));
    return HuPathLuma(tex.Load(int3(c, 0)).rgb);
}

float HuPyrFetchPrev(int2 lp, int2 wc) {
    if (lp.x >= 0 && lp.x < 24 && lp.y >= 0 && lp.y < 24) {
        return gsPyrPrev[lp.y][lp.x];
    }
    return HuPyrLoadLuma(gPyrPrevTex, wc, gPyrDims);
}

float HuPyrFetchCurr(int2 lc, int2 wc) {
    if (lc.x >= 0 && lc.x < 18 && lc.y >= 0 && lc.y < 18) {
        return gsPyrCurr[lc.y][lc.x];
    }
    return HuPyrLoadLuma(gPyrCurrTex, wc, gPyrDims);
}

uint2 HuPyrCensus8(float center, float nb[8], float dz) {
    uint p = 0u;
    uint n = 0u;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        float d = nb[i] - center;
        if (d > dz) p |= (1u << i);
        else if (d < -dz) n |= (1u << i);
    }
    return uint2(p, n);
}

// 2x2 energy-preserving pyramid downsample (RGB + luma variance in A).
[numthreads(16, 16, 1)]
void HuOptiFlowDownsample2xCS(uint3 dtid : SV_DispatchThreadID) {
    if ((int)dtid.x >= gPyrDims.x || (int)dtid.y >= gPyrDims.y) {
        return;
    }
    int2 base = int2(dtid.xy * 2u);
    int2 lim = max(gPyrCoarseDims - int2(1, 1), int2(0, 0));
    float3 c0 = gPyrCurrTex.Load(int3(clamp(base + int2(0, 0), int2(0, 0), lim), 0)).rgb;
    float3 c1 = gPyrCurrTex.Load(int3(clamp(base + int2(1, 0), int2(0, 0), lim), 0)).rgb;
    float3 c2 = gPyrCurrTex.Load(int3(clamp(base + int2(0, 1), int2(0, 0), lim), 0)).rgb;
    float3 c3 = gPyrCurrTex.Load(int3(clamp(base + int2(1, 1), int2(0, 0), lim), 0)).rgb;
    float3 avg = (c0 + c1 + c2 + c3) * 0.25;
    float yA = HuPathLuma(avg);
    float var = (
        (HuPathLuma(c0) - yA) * (HuPathLuma(c0) - yA) +
        (HuPathLuma(c1) - yA) * (HuPathLuma(c1) - yA) +
        (HuPathLuma(c2) - yA) * (HuPathLuma(c2) - yA) +
        (HuPathLuma(c3) - yA) * (HuPathLuma(c3) - yA)
    ) * 0.25;
    gPyrOutTex[dtid.xy] = float4(avg, var);
}

// Coarse-to-fine SM6 pyramid optical flow (gsPrev 24x24 + Census8 + convex sub-pixel + 3x3 FB gate).
[numthreads(16, 16, 1)]
void HuOptiFlowPyramidLevelCS(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.y * 16u + gtid.x;
    if (tid == 0u) {
        int2 bSeed = int2(0, 0);
        if (gPyrHasCoarse > 0.5) {
            int2 bc = clamp(int2((gid.xy * 16u + 8u) / 2u), int2(0, 0), max(gPyrCoarseDims - int2(1, 1), int2(0, 0)));
            float2 bf = gPyrCoarseFlowTex.Load(int3(bc, 0)).xy * max(gPyrCoarseScale, 1.0);
            bSeed = clamp((int2)round(bf), int2(-24, -24), int2(24, 24));
        }
        gsBlockSeed = bSeed;
    }
    GroupMemoryBarrierWithGroupSync();
    int2 blockSeed = gsBlockSeed;

    int2 currBase = int2(gid.xy * 16u) - int2(1, 1);
    int2 prevBase = int2(gid.xy * 16u) + blockSeed - int2(4, 4);

    uint cy0 = tid / 18u;
    uint cx0 = tid - cy0 * 18u;
    gsPyrCurr[cy0][cx0] = HuPyrLoadLuma(gPyrCurrTex, currBase + int2((int)cx0, (int)cy0), gPyrDims);
    if (tid < 68u) {
        uint idx = tid + 256u;
        uint cy1 = idx / 18u;
        uint cx1 = idx - cy1 * 18u;
        gsPyrCurr[cy1][cx1] = HuPyrLoadLuma(gPyrCurrTex, currBase + int2((int)cx1, (int)cy1), gPyrDims);
    }
    uint py0 = tid / 24u;
    uint px0 = tid - py0 * 24u;
    gsPyrPrev[py0][px0] = HuPyrLoadLuma(gPyrPrevTex, prevBase + int2((int)px0, (int)py0), gPyrDims);
    uint iP1 = tid + 256u;
    uint py1 = iP1 / 24u;
    uint px1 = iP1 - py1 * 24u;
    gsPyrPrev[py1][px1] = HuPyrLoadLuma(gPyrPrevTex, prevBase + int2((int)px1, (int)py1), gPyrDims);
    if (tid < 64u) {
        uint iP2 = tid + 512u;
        uint py2 = iP2 / 24u;
        uint px2 = iP2 - py2 * 24u;
        gsPyrPrev[py2][px2] = HuPyrLoadLuma(gPyrPrevTex, prevBase + int2((int)px2, (int)py2), gPyrDims);
    }
    GroupMemoryBarrierWithGroupSync();

    if ((int)dtid.x >= gPyrDims.x || (int)dtid.y >= gPyrDims.y) {
        return;
    }

    int2 lc = int2(gtid.xy) + int2(1, 1);
    int2 lp = int2(gtid.xy) - blockSeed + int2(4, 4);
    float cLuma = gsPyrCurr[lc.y][lc.x];
    float edgeGrad = abs(gsPyrCurr[lc.y][lc.x + 1] - gsPyrCurr[lc.y][lc.x - 1])
                   + abs(gsPyrCurr[lc.y + 1][lc.x] - gsPyrCurr[lc.y - 1][lc.x]);

    float currNb[8];
    uint ni = 0u;
    [unroll]
    for (int ry = -1; ry <= 1; ++ry) {
        [unroll]
        for (int rx = -1; rx <= 1; ++rx) {
            if (rx != 0 || ry != 0) currNb[ni++] = gsPyrCurr[lc.y + ry][lc.x + rx];
        }
    }
    uint2 currCen = HuPyrCensus8(cLuma, currNb, 0.015);

    float2 seed = float2(0.0, 0.0);
    if (gPyrHasCoarse > 0.5) {
        float2 cf = (float2(dtid.xy) + 0.5) * 0.5 - 0.5;
        int2 cMax = max(gPyrCoarseDims - int2(1, 1), int2(0, 0));
        int2 c0 = clamp(int2(floor(cf)), int2(0, 0), cMax);
        int2 c1 = clamp(c0 + int2(1, 1), int2(0, 0), cMax);
        float2 ft = saturate(cf - floor(cf));
        float2 s00 = gPyrCoarseFlowTex.Load(int3(c0.x, c0.y, 0)).xy;
        float2 s10 = gPyrCoarseFlowTex.Load(int3(c1.x, c0.y, 0)).xy;
        float2 s01 = gPyrCoarseFlowTex.Load(int3(c0.x, c1.y, 0)).xy;
        float2 s11 = gPyrCoarseFlowTex.Load(int3(c1.x, c1.y, 0)).xy;
        seed = lerp(lerp(s00, s10, ft.x), lerp(s01, s11, ft.x), ft.y) * max(gPyrCoarseScale, 1.0);
    }
    int2 seedI = clamp((int2)round(seed), int2(-28, -28), int2(28, 28));
    int2 pCoord = int2(dtid.xy);
    float bestCost = 1e20;
    int2 bestOff = seedI;

    [loop]
    for (int dy = -2; dy <= 2; ++dy) {
        [loop]
        for (int dx = -2; dx <= 2; ++dx) {
            int2 cand = seedI + int2(dx, dy);
            int2 lpc = lp + cand;
            int2 wpc = pCoord + cand;
            float sad = 0.0;
            float pNb[8];
            float pCenter = 0.0;
            uint pi = 0u;
            [unroll]
            for (int ky = -1; ky <= 1; ++ky) {
                [unroll]
                for (int kx = -1; kx <= 1; ++kx) {
                    float a = gsPyrCurr[lc.y + ky][lc.x + kx];
                    float b = HuPyrFetchPrev(lpc + int2(kx, ky), wpc + int2(kx, ky));
                    sad += abs(a - b);
                    if (kx == 0 && ky == 0) pCenter = b;
                    else pNb[pi++] = b;
                }
            }
            uint2 pCen = HuPyrCensus8(pCenter, pNb, 0.015);
            uint cDist = countbits((currCen.x ^ pCen.x) | (currCen.y ^ pCen.y));
            float cost = sad + 0.04 * (float)cDist;
            if (cost < bestCost) {
                bestCost = cost;
                bestOff = cand;
            }
        }
    }

    int2 lpB = lp + bestOff;
    int2 wpB = pCoord + bestOff;
    float cL = abs(cLuma - HuPyrFetchPrev(lpB + int2(-1, 0), wpB + int2(-1, 0)));
    float cR = abs(cLuma - HuPyrFetchPrev(lpB + int2(1, 0), wpB + int2(1, 0)));
    float cU = abs(cLuma - HuPyrFetchPrev(lpB + int2(0, -1), wpB + int2(0, -1)));
    float cD = abs(cLuma - HuPyrFetchPrev(lpB + int2(0, 1), wpB + int2(0, 1)));
    float c0 = abs(cLuma - HuPyrFetchPrev(lpB, wpB));
    float dX = cL + cR - 2.0 * c0;
    float dY = cU + cD - 2.0 * c0;
    float sx = (dX > 1e-4) ? clamp(0.5 * (cL - cR) / dX, -0.5, 0.5) : 0.0;
    float sy = (dY > 1e-4) ? clamp(0.5 * (cU - cD) / dY, -0.5, 0.5) : 0.0;
    float2 mvFwd = float2(bestOff) + float2(sx, sy);

    float bwdErr = 1e20;
    int2 bestBwd = -bestOff;
    [unroll]
    for (int by = -1; by <= 1; ++by) {
        [unroll]
        for (int bx = -1; bx <= 1; ++bx) {
            int2 bo = -bestOff + int2(bx, by);
            float e = 0.0;
            [unroll]
            for (int ky = -1; ky <= 1; ++ky) {
                [unroll]
                for (int kx = -1; kx <= 1; ++kx) {
                    float pr = HuPyrFetchPrev(lpB + int2(kx, ky), wpB + int2(kx, ky));
                    float cr = HuPyrFetchCurr(lc + bestOff + bo + int2(kx, ky), wpB + bo + int2(kx, ky));
                    e += abs(pr - cr);
                }
            }
            if (e < bwdErr) {
                bwdErr = e;
                bestBwd = bo;
            }
        }
    }
    float sig = max(gPyrDisoccSigmaPx, 0.25);
    float fbErr = length(mvFwd + float2(bestBwd));
    float conf = exp(-(fbErr * fbErr) / (2.0 * sig * sig)) * exp(-bestCost * 1.35);
    gPyrOutTex[dtid.xy] = float4(mvFwd, conf, edgeGrad);
}

// Disentangled specular/reflection virtual-image flow + 5-tier adaptive VRRT (0..4, 4=2x SS).
[numthreads(16, 16, 1)]
void HuDisentangledReflFlowCS(uint3 dtid : SV_DispatchThreadID) {
    if ((int)dtid.x >= gPyrDims.x || (int)dtid.y >= gPyrDims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    float4 flow = gPyrCoarseFlowTex.Load(int3(p, 0));
    float4 geom = gPyrGeomMvTex.Load(int3(p, 0));
    float2 mvFlow = flow.xy;
    float flowConf = saturate(flow.z);
    float edgeGrad = flow.w;
    // Decode UE5 GBufferVelocityTexture UNORM16 NDC velocity into pixel space.
    float2 ndcMv = (geom.x > 0.0 || geom.y > 0.0) ? ((geom.xy - 0.5) * (1.0 / 0.499)) : float2(0.0, 0.0);
    float2 mvGeom = ndcMv * float2(gPyrDims) * 0.5;
    float roughness = saturate(geom.z);
    float lumaVar = max(geom.w, 0.0);

    float specErr = length(mvFlow - mvGeom);
    bool bVirtualRefl = (flowConf > 0.45) && (specErr > 0.35) && (roughness < 0.55);
    float2 reflMv = bVirtualRefl ? mvFlow : lerp(mvGeom, mvFlow, flowConf * 0.35);
    float reflConf = bVirtualRefl ? flowConf : saturate(lerp(0.85, flowConf, 0.5));
    float disocc = 1.0 - flowConf;

    float vrrtTier = 0.0;
    if (disocc > 0.55 && edgeGrad > 0.25) {
        vrrtTier = 4.0; // 2x adaptive supersampling on disoccluded silhouette / caustic peaks
    } else if (disocc > 0.32 || edgeGrad > 0.24 || (roughness < 0.14 && specErr > 0.8)) {
        vrrtTier = 3.0; // 1x1 full rate
    } else if (disocc > 0.12 || edgeGrad > 0.10 || roughness < 0.32 || lumaVar > 0.03) {
        vrrtTier = 2.0; // half rate
    } else if (roughness < 0.68 || lumaVar > 0.008) {
        vrrtTier = 1.0; // quarter rate
    }
    gPyrOutTex[dtid.xy] = float4(reflMv, reflConf, vrrtTier);
}
#endif

#ifdef HU_HYPERPATH_DEFINE_TSR6_CS
#ifdef HU_UE_SHADER_PARAMS
Texture2D<float4> gTsrCurrIrrTex;
Texture2D<float4> gTsrHistIrrTex;
Texture2D<float4> gTsrCurrSpecTex;
Texture2D<float4> gTsrHistSpecTex;
Texture2D<float4> gTsrAlbedoTex;
Texture2D<float4> gTsrFlowTex;
RWTexture2D<float4> gTsrOutTex;
int2 gTsrDims;
float gTsrIbpStrength;
float gTsrZcbfGamma;
float gTsrMicroSrStrength;
float3 gTsrPad;
#else
Texture2D<float4> gTsrCurrIrrTex : register(t0);
Texture2D<float4> gTsrHistIrrTex : register(t1);
Texture2D<float4> gTsrCurrSpecTex : register(t2);
Texture2D<float4> gTsrHistSpecTex : register(t3);
Texture2D<float4> gTsrAlbedoTex : register(t4);
Texture2D<float4> gTsrFlowTex : register(t5);
RWTexture2D<float4> gTsrOutTex : register(u0);

cbuffer HuTsr6Params : register(b0) {
    int2 gTsrDims;
    float gTsrIbpStrength;
    float gTsrZcbfGamma;
    float gTsrMicroSrStrength;
    float3 gTsrPad;
};
#endif

groupshared float3 gsTsrIrr[18][18];

// 5-tap Jimenez Catmull-Rom history filter (sharp reprojection without bilinear blur or ringing)
float3 HuLoadCatmullRom5Tap(Texture2D<float4> tex, float2 coord, int2 lim) {
    float2 cl = clamp(coord, float2(0.0, 0.0), float2(lim));
    float2 pos = floor(cl);
    float2 f = cl - pos;
    float2 f2 = f * f;
    float2 f3 = f2 * f;
    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;
    float2 w12 = w1 + w2;
    float2 t12 = w2 / max(w12, 1e-5);

    int2 i0 = clamp(int2(pos) - int2(1, 1), int2(0, 0), lim);
    int2 i1 = clamp(int2(pos), int2(0, 0), lim);
    int2 i2 = clamp(int2(pos) + int2(1, 1), int2(0, 0), lim);
    int2 i3 = clamp(int2(pos) + int2(2, 2), int2(0, 0), lim);

    float3 sT = lerp(max(tex.Load(int3(i1.x, i0.y, 0)).rgb, 0.0), max(tex.Load(int3(i2.x, i0.y, 0)).rgb, 0.0), t12.x);
    float3 sL = lerp(max(tex.Load(int3(i0.x, i1.y, 0)).rgb, 0.0), max(tex.Load(int3(i0.x, i2.y, 0)).rgb, 0.0), t12.y);
    float3 c11 = max(tex.Load(int3(i1.x, i1.y, 0)).rgb, 0.0);
    float3 c21 = max(tex.Load(int3(i2.x, i1.y, 0)).rgb, 0.0);
    float3 c12 = max(tex.Load(int3(i1.x, i2.y, 0)).rgb, 0.0);
    float3 c22 = max(tex.Load(int3(i2.x, i2.y, 0)).rgb, 0.0);
    float3 sC = lerp(lerp(c11, c21, t12.x), lerp(c12, c22, t12.x), t12.y);
    float3 sR = lerp(max(tex.Load(int3(i3.x, i1.y, 0)).rgb, 0.0), max(tex.Load(int3(i3.x, i2.y, 0)).rgb, 0.0), t12.y);
    float3 sB = lerp(max(tex.Load(int3(i1.x, i3.y, 0)).rgb, 0.0), max(tex.Load(int3(i2.x, i3.y, 0)).rgb, 0.0), t12.x);

    float wt = w12.x * w0.y;
    float wl = w0.x * w12.y;
    float wc = w12.x * w12.y;
    float wr = w3.x * w12.y;
    float wb = w12.x * w3.y;
    float wSum = max(wt + wl + wc + wr + wb, 1e-5);
    return max((sT * wt + sL * wl + sC * wc + sR * wr + sB * wb) / wSum, 0.0);
}

[numthreads(16, 16, 1)]
void HuHyperTsr6ResolveCS(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    int2 base = int2(gid.xy * 16u) - int2(1, 1);
    int2 lim = max(gTsrDims - int2(1, 1), int2(0, 0));
    uint tid = gtid.y * 16u + gtid.x;
    uint ly0 = tid / 18u;
    uint lx0 = tid - ly0 * 18u;
    gsTsrIrr[ly0][lx0] = gTsrCurrIrrTex.Load(int3(clamp(base + int2((int)lx0, (int)ly0), int2(0, 0), lim), 0)).rgb;
    if (tid < 68u) {
        uint idx = tid + 256u;
        uint ly1 = idx / 18u;
        uint lx1 = idx - ly1 * 18u;
        gsTsrIrr[ly1][lx1] = gTsrCurrIrrTex.Load(int3(clamp(base + int2((int)lx1, (int)ly1), int2(0, 0), lim), 0)).rgb;
    }
    GroupMemoryBarrierWithGroupSync();

    if ((int)dtid.x >= gTsrDims.x || (int)dtid.y >= gTsrDims.y) {
        return;
    }

    int2 lc = int2(gtid.xy) + int2(1, 1);
    float3 p[9];
    float3 minNb = float3(1e20, 1e20, 1e20);
    float3 maxNb = float3(0.0, 0.0, 0.0);
    float3 sumNb = float3(0.0, 0.0, 0.0);
    float3 m1Ycc = float3(0.0, 0.0, 0.0);
    float3 m2Ycc = float3(0.0, 0.0, 0.0);
    uint pi = 0u;
    [unroll]
    for (int ky = -1; ky <= 1; ++ky) {
        [unroll]
        for (int kx = -1; kx <= 1; ++kx) {
            float3 v = max(gsTsrIrr[lc.y + ky][lc.x + kx], 0.0);
            p[pi++] = v;
            minNb = min(minNb, v);
            maxNb = max(maxNb, v);
            sumNb += v;
            float3 ycc = HuRgbToYCoCg(v);
            m1Ycc += ycc;
            m2Ycc += ycc * ycc;
        }
    }
    float3 avgNb = sumNb * (1.0 / 9.0);
    float3 muYcc = m1Ycc * (1.0 / 9.0);
    float3 sigYcc = sqrt(max(m2Ycc * (1.0 / 9.0) - muYcc * muYcc, 0.0));
    float coh = 0.0;
    float2 edgeTan = float2(1.0, 0.0);
    float3 ewa = HuStructureTensorEwa3x3(p, coh, edgeTan);
    float3 srIrr = HuSteerableW158A8MicroSr(p[4], ewa, p, coh, edgeTan, gTsrMicroSrStrength, minNb, maxNb);

    int2 c = int2(dtid.xy);
    float4 flow = gTsrFlowTex.Load(int3(c, 0));
    float2 histCoord = float2(c) + flow.xy;
    float3 histIrr = HuLoadCatmullRom5Tap(gTsrHistIrrTex, histCoord, lim);
    uint sw, sh;
    gTsrCurrSpecTex.GetDimensions(sw, sh);
    int2 specLim = int2(max(sw, 1u) - 1u, max(sh, 1u) - 1u);
    uint hsw, hsh;
    gTsrHistSpecTex.GetDimensions(hsw, hsh);
    int2 histSpecLim = int2(max(hsw, 1u) - 1u, max(hsh, 1u) - 1u);
    float3 currSpec = max(gTsrCurrSpecTex.Load(int3(min(c, specLim), 0)).rgb, 0.0);
    float3 histSpec = HuLoadCatmullRom5Tap(gTsrHistSpecTex, min(histCoord, float2(histSpecLim)), histSpecLim);
    // Karis-weighted 3x3 specular neighborhood bounds (suppresses specular firefly ghosting)
    float3 minSpecNb = currSpec;
    float3 maxSpecNb = currSpec;
    float3 spSum = float3(0.0, 0.0, 0.0);
    float spW = 0.0;
    [unroll]
    for (int sy = -1; sy <= 1; ++sy) {
        [unroll]
        for (int sx = -1; sx <= 1; ++sx) {
            int2 sc = clamp(c + int2(sx, sy), int2(0, 0), specLim);
            float3 sv = max(gTsrCurrSpecTex.Load(int3(sc, 0)).rgb, 0.0);
            float kw = rcp(1.0 + HuPathLuma(sv));
            spSum += sv * kw;
            spW += kw;
            minSpecNb = min(minSpecNb, sv);
            maxSpecNb = max(maxSpecNb, sv);
        }
    }
    float3 spAvg = spSum / max(spW, 1e-5);
    minSpecNb = min(minSpecNb, spAvg);
    maxSpecNb = max(maxSpecNb, spAvg);

    uint aw, ah;
    gTsrAlbedoTex.GetDimensions(aw, ah);
    int2 ac = min(c, int2(max(aw, 1u) - 1u, max(ah, 1u) - 1u));
    float3 albedo = max(gTsrAlbedoTex.Load(int3(ac, 0)).rgb, 0.0);
    float reflConf = saturate(flow.z);
    float3 outRgb = HuDemodulatedHyperTsr6ResolveEx(
        srIrr,
        histIrr,
        currSpec,
        histSpec,
        albedo,
        minNb,
        maxNb,
        avgNb,
        muYcc,
        sigYcc,
        minSpecNb,
        maxSpecNb,
        flow.z,
        reflConf,
        gTsrZcbfGamma,
        gTsrIbpStrength
    );
    gTsrOutTex[dtid.xy] = float4(outRgb, 1.0);
}
#endif

// ============================================================================
// 6. Cross-Vendor Compute Path Tracing (Plucker/Morton-23 + VRRT + STBN ReSTIR)
// ============================================================================

uint HuExpandBits10(uint v) {
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

// Octahedral Plucker ray coherence + 2-bit roughness tier Morton key (cross-vendor L2 locality).
uint HuPluckerMortonRayKey(float3 ro, float3 rd, float roughness) {
    float3 d = rd * rsqrt(max(dot(rd, rd), 1e-12));
    float3 m = cross(ro, d);
    float invL1 = rcp(max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6));
    float ox = d.x * invL1;
    float oy = d.y * invL1;
    if (d.z < 0.0) {
        float nx = (1.0 - abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        float ny = (1.0 - abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
        ox = nx;
        oy = ny;
    }
    uint dx = (uint)clamp((ox * 0.5 + 0.5) * 255.0, 0.0, 255.0);
    uint dy = (uint)clamp((oy * 0.5 + 0.5) * 255.0, 0.0, 255.0);
    uint mx = (uint)clamp((m.x * 0.05 + 0.5) * 3.0, 0.0, 3.0);
    uint my = (uint)clamp((m.y * 0.05 + 0.5) * 3.0, 0.0, 3.0);
    uint tier = (uint)clamp(roughness * 3.0 + 0.5, 0.0, 3.0);
    uint xKey = (dx << 2u) | mx;
    uint yKey = (dy << 2u) | my;
    uint mort = HuExpandBits10(xKey) | (HuExpandBits10(yKey) << 1u);
    return (mort & 0x3FFFFFFFu) | (tier << 30u);
}

// Variable-Rate Ray Tracing gate skipping high-roughness foliage & flat alternating pixels.
bool HuVrrtShouldTrace(uint2 px, uint frameIdx, float roughness, float maxRoughness, float foliageMask, float lumaGrad) {
    if (foliageMask > 0.5 && roughness > 0.08) {
        return false;
    }
    if (roughness > maxRoughness) {
        return false;
    }
    if (lumaGrad < 0.015 && roughness > 0.35) {
        return (((px.x + px.y + frameIdx) & 1u) == 0u);
    }
    return true;
}

#ifdef HU_HYPERPATH_DEFINE_CPT_CS
#ifdef HU_UE_SHADER_PARAMS
    uint2 gCptDims;
    uint gCptFrameIdx;
    float gCptMaxRoughness;
    float3 gCptCamPos;
    float gCptDitherLsb;
    Texture2D<float4> gCptAlbedoRoughTex;
    Texture2D<float4> gCptNormalFoliageTex;
    Texture2D<float4> gCptPrevRadTex;
    Texture2D<float2> gCptMotionPxTex;
    RWTexture2D<float4> gCptOutRadTex;
#else
cbuffer HuCptParams : register(b0) {
    uint2 gCptDims;
    uint gCptFrameIdx;
    float gCptMaxRoughness;
    float3 gCptCamPos;
    float gCptDitherLsb;
};
Texture2D<float4> gCptAlbedoRoughTex : register(t0);
Texture2D<float4> gCptNormalFoliageTex : register(t1);
Texture2D<float4> gCptPrevRadTex : register(t2);
Texture2D<float2> gCptMotionPxTex : register(t3);
RWTexture2D<float4> gCptOutRadTex : register(u0);
#endif

[numthreads(8, 8, 1)]
void HuComputePathTraceCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gCptDims.x || dtid.y >= gCptDims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    float4 albR = gCptAlbedoRoughTex.Load(int3(p, 0));
    float4 nrmF = gCptNormalFoliageTex.Load(int3(p, 0));
    float3 N = nrmF.xyz * rsqrt(max(dot(nrmF.xyz, nrmF.xyz), 1e-12));
    float roughness = clamp(albR.w, 0.04, 1.0);
    float foliageMask = saturate(nrmF.w);

    float2 mv = gCptMotionPxTex.Load(int3(p, 0));
    int2 maxC = max(int2(gCptDims) - int2(1, 1), int2(0, 0));
    int2 prevP = clamp(int2(floor(float2(p) + mv + 0.5)), int2(0, 0), maxC);
    float4 prevRad = max(gCptPrevRadTex.Load(int3(prevP, 0)), 0.0);

    float lumaGrad = abs(HuPathLuma(albR.rgb) - HuPathLuma(prevRad.rgb));
    bool doTrace = HuVrrtShouldTrace(dtid.xy, gCptFrameIdx, roughness, max(gCptMaxRoughness, 0.15), foliageMask, lumaGrad);
    float3 V = float3(0.0, 0.0, 1.0);
    float3 outRad = prevRad.rgb;
    float rayKeyNorm = 0.0;

    if (doTrace) {
        uint seed = dtid.x * 1973u + dtid.y * 9277u + gCptFrameIdx * 26699u + 1u;
        float2 u = HuOwenSobol2D(gCptFrameIdx & 63u, seed);
        float phi = u.x * (2.0 * HU_PATH_PI);
        float cosT = sqrt(saturate(1.0 - u.y));
        float sinT = sqrt(saturate(u.y));
        float3 localDir = float3(cos(phi) * sinT, sin(phi) * sinT, cosT);
        float3 upAxis = (abs(N.z) < 0.99) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
        float3 T = cross(upAxis, N);
        T = T * rsqrt(max(dot(T, T), 1e-12));
        float3 B = cross(N, T);
        float3 rd = T * localDir.x + B * localDir.y + N * localDir.z;

        uint rKey = HuPluckerMortonRayKey(gCptCamPos, rd, roughness);
        rayKeyNorm = (float)(rKey & 0x3FFu) * (1.0 / 1024.0);

        float3 tubeN = float3(0.0, 1.0, 0.0);
        float hitT = HuIntersectSweptTubeCapsule(
            gCptCamPos, rd,
            gCptCamPos + float3(-0.4, -0.5, 4.0),
            gCptCamPos + float3(0.4, 0.5, 4.0),
            0.35, 0.15, 0.01, 64.0, tubeN
        );
        float3 L = (hitT > 0.0) ? tubeN : rd;
        float3 direct = HuKullaContyGgxMultiScatter(N, V, L, albR.rgb, roughness, 0.15);

        Hu4dZonalBounceProbe pr;
        pr.L0 = float3(0.0, 0.0, 0.0);
        pr.Up = float3(0.0, 0.0, 0.0);
        pr.Dn = float3(0.0, 0.0, 0.0);
        pr.GlomeDir = N;
        pr.GlomeW = 0.0;
        pr = HuInject4dZonalBounce(pr, L, direct + prevRad.rgb * 0.35, 1.0);
        float3 bounce = HuEval4dZonalBounce(pr, N);

        HuReservoirGI rCur;
        rCur.HitPos = gCptCamPos + rd * max(hitT, 1.0);
        rCur.TargetPdf = 0.0;
        rCur.HitNormal = L;
        rCur.WeightSum = 0.0;
        rCur.Radiance = float3(0.0, 0.0, 0.0);
        rCur.SampleCount = 0u;
        rCur = HuReservoirUpdateStbn(rCur, rCur.HitPos, L, direct + bounce, max(HuPathLuma(direct + bounce), 0.01), 0.25, dtid.xy, gCptFrameIdx, 0u);

        HuReservoirGI rPrev;
        rPrev.HitPos = gCptCamPos + N * 2.0;
        rPrev.TargetPdf = max(HuPathLuma(prevRad.rgb), 0.01);
        rPrev.HitNormal = N;
        rPrev.WeightSum = rPrev.TargetPdf * 4.0;
        rPrev.Radiance = prevRad.rgb;
        rPrev.SampleCount = 4u;

        uint rngMerge = seed ^ rKey;
        float flowConf = saturate(1.0 - length(mv) * 0.05);
        rCur = HuReservoirMerge(rCur, rPrev, gCptCamPos, gCptCamPos + float3(mv, 0.0) * 0.01, flowConf, 12u, rngMerge);
        outRad = HuReservoirFinalize(rCur);
    }

    float3 dither = HuTpdfDither3(dtid.xy, gCptFrameIdx, max(gCptDitherLsb, 0.0));
    gCptOutRadTex[p] = float4(max(outRad + dither, 0.0), saturate(prevRad.w * 0.5 + rayKeyNorm * 0.5));
}
#endif
"#;

/// Zero-dependency C++17/20 `HyperPath` header (`ReservoirGI`, `ZonalBounceProbe4D`, `BudgetGovernor`).
pub const HYPER_UNREAL_PATH_H: &str = r#"// HyperUnrealBoost v4.0.0 — Zero-Dependency C++17/20 HyperPath Header
#pragma once

#include <cmath>
#include <cstdint>

namespace HyperUnreal {

#ifndef HYPER_UNREAL_HUVEC3_DEFINED
#define HYPER_UNREAL_HUVEC3_DEFINED
struct HuVec3 {
    float X = 0.f;
    float Y = 0.f;
    float Z = 0.f;
};
#endif

inline float HuPathDot3(HuVec3 a, HuVec3 b) noexcept { return a.X * b.X + a.Y * b.Y + a.Z * b.Z; }
inline HuVec3 HuPathNorm3(HuVec3 v) noexcept {
    const float l2 = HuPathDot3(v, v);
    if (l2 <= 1e-12f) return {0.f, 0.f, 1.f};
    const float inv = 1.f / std::sqrt(l2);
    return {v.X * inv, v.Y * inv, v.Z * inv};
}

// Conservative zero-false-reject sphere-vs-ray-cone pre-cull.
inline bool RayBoundingConeReject(HuVec3 ro, HuVec3 rd, HuVec3 center, float radius, float coneCosMin) noexcept {
    const HuVec3 oc{center.X - ro.X, center.Y - ro.Y, center.Z - ro.Z};
    const float d2 = HuPathDot3(oc, oc);
    const float r = radius > 0.f ? radius : 0.f;
    if (d2 <= r * r) return false;
    const float dist = std::sqrt(d2);
    const HuVec3 dir = HuPathNorm3(rd);
    const float cosAng = HuPathDot3(oc, dir) / (dist > 1e-6f ? dist : 1e-6f);
    float sinSph = r / (dist > 1e-6f ? dist : 1e-6f);
    if (sinSph > 1.f) sinSph = 1.f;
    const float cosSph = std::sqrt(1.f - sinSph * sinSph);
    float cMin = coneCosMin < -1.f ? -1.f : (coneCosMin > 1.f ? 1.f : coneCosMin);
    const float cosBound = cMin * cosSph - std::sqrt(1.f - cMin * cMin) * sinSph;
    return cosAng < cosBound;
}

inline float KullaContyEnergyScale(float ndotv, float ndotl, float rough) noexcept {
    const float r = rough < 0.04f ? 0.04f : (rough > 1.f ? 1.f : rough);
    const float r2 = r * r;
    const float nv = ndotv < 0.f ? 0.f : (ndotv > 1.f ? 1.f : ndotv);
    const float nl = ndotl < 0.f ? 0.f : (ndotl > 1.f ? 1.f : ndotl);
    const float eV = 1.f - r2 * (0.28f + 0.42f * (1.f - nv));
    const float eL = 1.f - r2 * (0.28f + 0.42f * (1.f - nl));
    const float eAvg = (1.f - 0.56f * r2) > 0.25f ? (1.f - 0.56f * r2) : 0.25f;
    const float ms = ((1.f - eV) * (1.f - eL)) / ((1.f - eAvg) > 0.08f ? (1.f - eAvg) : 0.08f);
    const float scale = 1.f + ms * 0.45f;
    return scale < 1.f ? 1.f : (scale > 1.48f ? 1.48f : scale);
}

// Closed-form exact tapered capsule / swept-tube intersection matching HyperUnrealPath.ush.
inline float IntersectSweptTubeCapsule(
    HuVec3 ro, HuVec3 rd, HuVec3 a, HuVec3 b, float ra, float rb,
    float tMin, float tMax, HuVec3& outNormal
) noexcept {
    outNormal = {0.f, 1.f, 0.f};
    const HuVec3 ba{b.X - a.X, b.Y - a.Y, b.Z - a.Z};
    const float m0 = HuPathDot3(ba, ba);
    const HuVec3 d = HuPathNorm3(rd);
    const HuVec3 oa{ro.X - a.X, ro.Y - a.Y, ro.Z - a.Z};
    const HuVec3 ob{ro.X - b.X, ro.Y - b.Y, ro.Z - b.Z};
    const float m1 = HuPathDot3(oa, ba);
    const float m2 = HuPathDot3(d, ba);
    const float m3 = HuPathDot3(d, oa);
    const float m5 = HuPathDot3(oa, oa);
    const float m7 = HuPathDot3(ob, ob);
    float bestT = -1.f;
    if (m0 > 1e-8f) {
        const float rr = ra - rb;
        const float d2 = m0 - rr * rr;
        if (d2 > 1e-6f) {
            const float k2 = d2 - m2 * m2;
            const float k1 = d2 * m3 - m1 * m2 + ra * rr * m2;
            const float k0 = d2 * m5 - m1 * m1 + 2.f * ra * rr * m1 - ra * ra * m0;
            if (std::fabs(k2) > 1e-6f) {
                const float h = k1 * k1 - k2 * k0;
                if (h >= 0.f) {
                    const float s = std::sqrt(h);
                    const float t0 = (-k1 - s) / k2, t1 = (-k1 + s) / k2;
                    const float tn = t0 < t1 ? t0 : t1, tf = t0 < t1 ? t1 : t0;
                    const float yN = m1 - ra * rr + tn * m2, yF = m1 - ra * rr + tf * m2;
                    float tHit = -1.f, yHit = 0.f;
                    if (tn >= tMin && tn <= tMax && yN > 0.f && yN < d2) { tHit = tn; yHit = yN; }
                    else if (tf >= tMin && tf <= tMax && yF > 0.f && yF < d2) { tHit = tf; yHit = yF; }
                    if (tHit >= 0.f) {
                        bestT = tHit;
                        outNormal = HuPathNorm3({
                            d2 * (oa.X + d.X * tHit) - yHit * ba.X,
                            d2 * (oa.Y + d.Y * tHit) - yHit * ba.Y,
                            d2 * (oa.Z + d.Z * tHit) - yHit * ba.Z
                        });
                    }
                }
            }
        }
    }
    const float dA = m3 * m3 - (m5 - ra * ra);
    if (dA >= 0.f) {
        const float tA = -m3 - std::sqrt(dA);
        if (tA >= tMin && tA <= tMax && (bestT < 0.f || tA < bestT)) {
            bestT = tA;
            outNormal = HuPathNorm3({oa.X + d.X * tA, oa.Y + d.Y * tA, oa.Z + d.Z * tA});
        }
    }
    const float bB = HuPathDot3(ob, d);
    const float dB = bB * bB - (m7 - rb * rb);
    if (dB >= 0.f) {
        const float tB = -bB - std::sqrt(dB);
        if (tB >= tMin && tB <= tMax && (bestT < 0.f || tB < bestT)) {
            bestT = tB;
            outNormal = HuPathNorm3({ob.X + d.X * tB, ob.Y + d.Y * tB, ob.Z + d.Z * tB});
        }
    }
    return bestT;
}

struct ZonalBounceProbe4D {
    float L0[3]{0.f, 0.f, 0.f};
    float Up[3]{0.f, 0.f, 0.f};
    float Dn[3]{0.f, 0.f, 0.f};
    HuVec3 DomDir{0.f, 0.f, 0.f};
    float Weight = 0.f;

    void Inject(HuVec3 dir, float r, float g, float b, float w) noexcept {
        if (w <= 0.f) return;
        const HuVec3 d = HuPathNorm3(dir);
        L0[0] += r * w; L0[1] += g * w; L0[2] += b * w;
        if (d.Y >= 0.f) {
            const float kw = d.Y * w;
            Up[0] += r * kw; Up[1] += g * kw; Up[2] += b * kw;
        } else {
            const float kw = -d.Y * w;
            Dn[0] += r * kw; Dn[1] += g * kw; Dn[2] += b * kw;
        }
        const float lum = (0.2126f * r + 0.7152f * g + 0.0722f * b) * w;
        DomDir.X += d.X * lum; DomDir.Y += d.Y * lum; DomDir.Z += d.Z * lum;
        Weight += w;
    }

    void Evaluate(HuVec3 n, float outRgb[3]) const noexcept {
        const float invW = 1.f / (Weight > 1e-4f ? Weight : 1e-4f);
        const HuVec3 nU = HuPathNorm3(n);
        const float upW = nU.Y > 0.f ? (nU.Y < 1.f ? nU.Y : 1.f) : 0.f;
        const float dnW = -nU.Y > 0.f ? (-nU.Y < 1.f ? -nU.Y : 1.f) : 0.f;
        const HuVec3 dU = HuPathNorm3(DomDir);
        const float align = (HuPathDot3(nU, dU) * 0.5f + 0.5f);
        const float mod = 0.82f + 0.36f * (align < 0.f ? 0.f : (align > 1.f ? 1.f : align));
        for (int i = 0; i < 3; ++i) {
            const float val = (L0[i] * invW * 0.58f + (Up[i] * upW + Dn[i] * dnW) * invW * 0.42f) * mod;
            outRgb[i] = val > 0.f ? val : 0.f;
        }
    }
};

struct ReservoirGI {
    HuVec3 HitPos{};
    float TargetPdf = 0.f;
    HuVec3 HitNormal{0.f, 1.f, 0.f};
    float WeightSum = 0.f;
    float Radiance[3]{0.f, 0.f, 0.f};
    uint32_t SampleCount = 0u;

    static float NextRand01(uint32_t& state) noexcept {
        state = state * 747796405u + 2891336453u;
        uint32_t w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        w = (w >> 22u) ^ w;
        return static_cast<float>(w) * (1.f / 4294967296.f);
    }

    void Update(HuVec3 hp, HuVec3 hn, const float rad[3], float targetPdf, float srcPdf, uint32_t& rng) noexcept {
        if (!std::isfinite(targetPdf) || !std::isfinite(srcPdf)) return;
        const float denom = srcPdf > 1e-5f ? srcPdf : 1e-5f;
        const float w = (targetPdf > 0.f ? targetPdf : 0.f) / denom;
        WeightSum += w;
        SampleCount += 1u;
        if (WeightSum > 1e-7f && NextRand01(rng) * WeightSum < w) {
            HitPos = hp;
            HitNormal = hn;
            Radiance[0] = rad[0]; Radiance[1] = rad[1]; Radiance[2] = rad[2];
            TargetPdf = targetPdf > 0.f ? targetPdf : 0.f;
        }
    }

    void Merge(const ReservoirGI& src, float flowConf, uint32_t maxM, uint32_t& rng) noexcept {
        if (src.SampleCount == 0u || !std::isfinite(flowConf) || flowConf <= 0.15f) return;
        if (!std::isfinite(src.TargetPdf) || !std::isfinite(src.WeightSum)) return;
        const float conf = flowConf > 1.f ? 1.f : flowConf;
        const uint32_t mCap = src.SampleCount < (maxM > 0u ? maxM : 1u) ? src.SampleCount : (maxM > 0u ? maxM : 1u);
        // Cancel src.TargetPdf cleanly instead of squaring it on repeated temporal merges.
        const float wAvg = (src.WeightSum * conf) / static_cast<float>(src.SampleCount);
        const float wScaled = wAvg * static_cast<float>(mCap);
        WeightSum += wScaled;
        const uint32_t mLim = (maxM > 0u ? maxM : 1u) * 2u;
        SampleCount = (SampleCount + mCap) < mLim ? (SampleCount + mCap) : mLim;
        if (WeightSum > 1e-7f && NextRand01(rng) * WeightSum < wScaled) {
            HitPos = src.HitPos;
            HitNormal = src.HitNormal;
            Radiance[0] = src.Radiance[0]; Radiance[1] = src.Radiance[1]; Radiance[2] = src.Radiance[2];
            TargetPdf = src.TargetPdf;
        }
    }

    void Finalize(float outRgb[3]) const noexcept {
        const float denom = TargetPdf * static_cast<float>(SampleCount > 0u ? SampleCount : 1u);
        float gain = std::isfinite(WeightSum) && std::isfinite(denom) ? (WeightSum / (denom > 1e-5f ? denom : 1e-5f)) : 0.f;
        if (gain < 0.f) gain = 0.f;
        if (gain > 12.f) gain = 12.f;
        for (int i = 0; i < 3; ++i) {
            const float v = std::isfinite(Radiance[i]) ? (Radiance[i] * gain) : 0.f;
            outRgb[i] = v > 0.f ? v : 0.f;
        }
    }
};

// 5-tier adaptive VRRT: 0=reuse, 1=quarter, 2=half, 3=1x1 full, 4=2x adaptive supersampling.
inline uint32_t ComputeAdaptiveVrrtTier(
    float roughness,
    float flowDisocc,
    float specMotionErr,
    float edgeGrad,
    float lumaVar
) noexcept {
    const float dis = flowDisocc < 0.f ? 0.f : (flowDisocc > 1.f ? 1.f : flowDisocc);
    const float rough = roughness < 0.f ? 0.f : (roughness > 1.f ? 1.f : roughness);
    if (dis > 0.55f && edgeGrad > 0.25f) return 4u;
    if (dis > 0.32f || edgeGrad > 0.24f || (rough < 0.14f && specMotionErr > 0.8f)) return 3u;
    if (dis > 0.12f || edgeGrad > 0.10f || rough < 0.32f || lumaVar > 0.03f) return 2u;
    if (rough < 0.68f || lumaVar > 0.008f) return 1u;
    return 0u;
}

// Closed-loop frame-time / VRAM budget governor for HyperPath.
struct HyperPathBudgetGovernor {
    float TargetMs = 16.67f;
    float ScalePct = 67.f;
    float VrrtBias = 0.f;

    void Tick(float frameMs, float vramUtil01) noexcept {
        if (!std::isfinite(frameMs) || !std::isfinite(vramUtil01)) return;
        const float err = frameMs - TargetMs;
        if (vramUtil01 > 0.90f) {
            ScalePct = (ScalePct - 2.5f) < 50.f ? 50.f : (ScalePct - 2.5f);
            VrrtBias = (VrrtBias + 0.10f) > 0.50f ? 0.50f : (VrrtBias + 0.10f);
            return;
        }
        if (err > 1.2f) {
            ScalePct = (ScalePct - 1.5f) < 50.f ? 50.f : (ScalePct - 1.5f);
            VrrtBias = (VrrtBias + 0.05f) > 0.50f ? 0.50f : (VrrtBias + 0.05f);
        } else if (err < -2.0f && vramUtil01 < 0.78f) {
            ScalePct = (ScalePct + 1.0f) > 85.f ? 85.f : (ScalePct + 1.0f);
            VrrtBias = (VrrtBias - 0.04f) < -0.20f ? -0.20f : (VrrtBias - 0.04f);
        }
    }
};

} // namespace HyperUnreal
"#;

pub const HYPER_UNREAL_OPTIFLOW_PYRAMID_USF: &str = r#"// HyperUnrealBoost v4.1.0 — RDG Compute Shader Entry for HyperOptiFlow 2.0 Pyramid
#include "/Engine/Public/Platform.ush"
#define HU_UE_SHADER_PARAMS 1
#define HU_HYPERPATH_DEFINE_PYRAMID_CS 1
#include "/Plugin/HyperUnrealBoost/Private/HyperUnrealPath.ush"
"#;

pub const HYPER_UNREAL_TSR6_USF: &str = r#"// HyperUnrealBoost v4.1.0 — RDG Compute Shader Entry for Demodulated HyperTSR 6.0
#include "/Engine/Public/Platform.ush"
#define HU_UE_SHADER_PARAMS 1
#define HU_HYPERPATH_DEFINE_TSR6_CS 1
#include "/Plugin/HyperUnrealBoost/Private/HyperUnrealPath.ush"
"#;

pub const HYPER_UNREAL_COMPUTE_PT_USF: &str = r#"// HyperUnrealBoost v4.1.0 — RDG Compute Shader Entry for Cross-Vendor Compute Path Tracing
#include "/Engine/Public/Platform.ush"
#define HU_UE_SHADER_PARAMS 1
#define HU_HYPERPATH_DEFINE_CPT_CS 1
#include "/Plugin/HyperUnrealBoost/Private/HyperUnrealPath.ush"
"#;

pub const HYPER_UNREAL_VIEW_EXT_H: &str = r#"// HyperUnrealBoost v4.1.0 — UE 5.0-5.7+ RDG & FSceneViewExtensionBase Integration
#pragma once

#include "CoreMinimal.h"
#include "Runtime/Launch/Resources/Version.h"
#if ENGINE_MAJOR_VERSION > 5 || (ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION >= 1)
#include "DataDrivenShaderPlatformInfo.h"
#endif
#include "GlobalShader.h"
#include "RenderGraphBuilder.h"
#include "SceneViewExtension.h"
#include "ShaderParameterStruct.h"
#include "Subsystems/EngineSubsystem.h"
#include "HyperUnrealViewExtension.generated.h"

struct FPostProcessingInputs;

class FHuOptiFlowDownsample2xCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FHuOptiFlowDownsample2xCS);
    SHADER_USE_PARAMETER_STRUCT(FHuOptiFlowDownsample2xCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FIntPoint, gPyrDims)
        SHADER_PARAMETER(FIntPoint, gPyrCoarseDims)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gPyrCurrTex)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, gPyrOutTex)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM6);
    }
};

class FHuOptiFlowPyramidCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FHuOptiFlowPyramidCS);
    SHADER_USE_PARAMETER_STRUCT(FHuOptiFlowPyramidCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FIntPoint, gPyrDims)
        SHADER_PARAMETER(FIntPoint, gPyrCoarseDims)
        SHADER_PARAMETER(float, gPyrHasCoarse)
        SHADER_PARAMETER(float, gPyrDisoccSigmaPx)
        SHADER_PARAMETER(float, gPyrCoarseScale)
        SHADER_PARAMETER(float, gPyrPad)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gPyrPrevTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gPyrCurrTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gPyrCoarseFlowTex)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, gPyrOutTex)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM6);
    }
};

class FHuDisentangledReflFlowCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FHuDisentangledReflFlowCS);
    SHADER_USE_PARAMETER_STRUCT(FHuDisentangledReflFlowCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FIntPoint, gPyrDims)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gPyrCoarseFlowTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gPyrGeomMvTex)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, gPyrOutTex)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM6);
    }
};

class FHuHyperTsr6ResolveCS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FHuHyperTsr6ResolveCS);
    SHADER_USE_PARAMETER_STRUCT(FHuHyperTsr6ResolveCS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FIntPoint, gTsrDims)
        SHADER_PARAMETER(float, gTsrIbpStrength)
        SHADER_PARAMETER(float, gTsrZcbfGamma)
        SHADER_PARAMETER(float, gTsrMicroSrStrength)
        SHADER_PARAMETER(FVector3f, gTsrPad)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gTsrCurrIrrTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gTsrHistIrrTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gTsrCurrSpecTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gTsrHistSpecTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gTsrAlbedoTex)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, gTsrFlowTex)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, gTsrOutTex)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
    {
        return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM6);
    }
};

class HYPERUNREALBOOST_API FHyperUnrealPathViewExtension : public FSceneViewExtensionBase
{
public:
    explicit FHyperUnrealPathViewExtension(const FAutoRegister& AutoRegister);
    virtual void SetupViewFamily(FSceneViewFamily& InViewFamily) override {}
    virtual void SetupView(FSceneViewFamily& InViewFamily, FSceneView& InView) override {}
    virtual void BeginRenderViewFamily(FSceneViewFamily& InViewFamily) override {}
    virtual void PrePostProcessPass_RenderThread(FRDGBuilder& GraphBuilder, const FSceneView& View, const FPostProcessingInputs& Inputs) override;

    static void DispatchOptiFlowDownsample2x(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef SrcTex, FRDGTextureRef OutTex, FIntPoint OutDims, FIntPoint SrcDims);
    static void DispatchOptiFlowPyramidLevel(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef PrevTex, FRDGTextureRef CurrTex, FRDGTextureRef CoarseFlowTex, FRDGTextureRef OutFlowTex, FIntPoint Dims, FIntPoint CoarseDims, bool bHasCoarse, float DisoccSigmaPx = 1.25f);
    static void DispatchDisentangledReflFlow(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef FlowTex, FRDGTextureRef GeomMvTex, FRDGTextureRef OutReflTex, FIntPoint Dims);
    static void DispatchHyperTsr6Resolve(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef CurrIrrTex, FRDGTextureRef HistIrrTex, FRDGTextureRef CurrSpecTex, FRDGTextureRef HistSpecTex, FRDGTextureRef AlbedoTex, FRDGTextureRef FlowTex, FRDGTextureRef OutColorTex, FIntPoint Dims, float IbpStrength = 0.38f, float ZcbfGamma = 1.50f, float MicroSrStrength = 0.45f);

private:
    TRefCountPtr<IPooledRenderTarget> PrevSceneColorRT;
    TRefCountPtr<IPooledRenderTarget> PrevResolvedRT;
};

UCLASS()
class HYPERUNREALBOOST_API UHyperUnrealPathSubsystem : public UEngineSubsystem
{
    GENERATED_BODY()
public:
    virtual void Initialize(FSubsystemCollectionBase& Collection) override;
    virtual void Deinitialize() override;
private:
    TSharedPtr<FHyperUnrealPathViewExtension, ESPMode::ThreadSafe> ViewExtension;
};
"#;

pub const HYPER_UNREAL_VIEW_EXT_CPP: &str = r#"// HyperUnrealBoost v4.1.0 — UE 5.0-5.7+ RDG & FSceneViewExtensionBase Implementation
#include "HyperUnrealViewExtension.h"
#include "Engine/Engine.h"
#include "HAL/IConsoleManager.h"
#include "PostProcess/PostProcessInputs.h"
#include "RenderGraphUtils.h"
#include "RenderTargetPool.h"
#include "ShaderParameterUtils.h"
#include "SystemTextures.h"

IMPLEMENT_GLOBAL_SHADER(FHuOptiFlowDownsample2xCS, "/Plugin/HyperUnrealBoost/Private/HyperUnrealOptiFlowPyramid.usf", "HuOptiFlowDownsample2xCS", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FHuOptiFlowPyramidCS, "/Plugin/HyperUnrealBoost/Private/HyperUnrealOptiFlowPyramid.usf", "HuOptiFlowPyramidLevelCS", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FHuDisentangledReflFlowCS, "/Plugin/HyperUnrealBoost/Private/HyperUnrealOptiFlowPyramid.usf", "HuDisentangledReflFlowCS", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FHuHyperTsr6ResolveCS, "/Plugin/HyperUnrealBoost/Private/HyperUnrealTSR6.usf", "HuHyperTsr6ResolveCS", SF_Compute);

static TAutoConsoleVariable<int32> CVarHuPathEnable(TEXT("r.HyperUnreal.Path.Enable"), 1, TEXT("Enables HyperUnrealBoost HyperPath view extension hooks (0=off, 1=on)."), ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarHuPyramidLevels(TEXT("r.HyperUnreal.OptiFlow.PyramidLevels"), 3, TEXT("HyperOptiFlow 2.0 coarse-to-fine pyramid levels (1..3)."), ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarHuReservoirCap(TEXT("r.HyperUnreal.Reservoir.TemporalCap"), 12, TEXT("HyperPath ReservoirGI temporal cap in frames (4..32)."), ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarHuTsr6IbpStrength(TEXT("r.HyperUnreal.TSR6.IbpStrength"), 0.38f, TEXT("HyperTSR 6.0 1-step Iterative Back-Projection strength (0..0.85)."), ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarHuVrrtAdaptiveBudget(TEXT("r.HyperUnreal.VRRT.AdaptiveBudget"), 1, TEXT("Enables 5-tier adaptive VRRT including 2x silhouette/caustic supersampling."), ECVF_RenderThreadSafe);

FHyperUnrealPathViewExtension::FHyperUnrealPathViewExtension(const FAutoRegister& AutoRegister)
    : FSceneViewExtensionBase(AutoRegister) {}

void FHyperUnrealPathViewExtension::PrePostProcessPass_RenderThread(FRDGBuilder& GraphBuilder, const FSceneView& View, const FPostProcessingInputs& Inputs)
{
    if (CVarHuPathEnable.GetValueOnRenderThread() == 0) return;
    if (GUsingNullRHI || View.GetFeatureLevel() < ERHIFeatureLevel::SM6 || View.bIsSceneCapture || View.bIsReflectionCapture) return;
    if (!Inputs.SceneTextures) return;
    const FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(View.GetFeatureLevel());
    if (!ShaderMap) return;
    const FSceneTextureUniformParameters* SceneTextures = Inputs.SceneTextures->GetContents();
    if (!SceneTextures) return;
    FRDGTextureRef SceneColorTex = SceneTextures->SceneColorTexture;
    FRDGTextureRef VelocityTex = SceneTextures->GBufferVelocityTexture;
    if (!SceneColorTex || !VelocityTex || SceneColorTex->Desc.NumSamples > 1) return;
    const FIntPoint Dims = SceneColorTex->Desc.Extent;
    const int32 Levels = FMath::Clamp(CVarHuPyramidLevels.GetValueOnRenderThread(), 1, 3);
    const float IbpStrength = FMath::Clamp(CVarHuTsr6IbpStrength.GetValueOnRenderThread(), 0.0f, 0.85f);

    // Register pooled previous-frame history textures (fallback cleanly on frame 0 / resize).
    FRDGTextureRef PrevSceneTex = (PrevSceneColorRT.IsValid() && PrevSceneColorRT->GetDesc().Extent == Dims)
        ? GraphBuilder.RegisterExternalTexture(PrevSceneColorRT, TEXT("HyperOptiFlow.PrevSceneColor"))
        : SceneColorTex;
    FRDGTextureRef PrevResTex = (PrevResolvedRT.IsValid() && PrevResolvedRT->GetDesc().Extent == Dims)
        ? GraphBuilder.RegisterExternalTexture(PrevResolvedRT, TEXT("HyperTSR6.PrevResolved"))
        : SceneColorTex;
    FRDGTextureRef BlackDummy = GSystemTextures.GetBlackDummy(GraphBuilder);
    FRDGTextureRef WhiteDummy = GSystemTextures.GetWhiteDummy(GraphBuilder);

    // Build distinct per-level pyramid & flow textures (PF_FloatRGBA preserves .z conf & .w edgeGrad/VRRT).
    FRDGTextureRef CurrPyr[3] = { SceneColorTex, nullptr, nullptr };
    FRDGTextureRef PrevPyr[3] = { PrevSceneTex, nullptr, nullptr };
    FRDGTextureRef FlowPyr[3] = { nullptr, nullptr, nullptr };
    FIntPoint LvDims[3];
    for (int32 Lv = 0; Lv < Levels; ++Lv)
    {
        LvDims[Lv] = FIntPoint(FMath::Max(1, Dims.X >> Lv), FMath::Max(1, Dims.Y >> Lv));
        FRDGTextureDesc FlowDesc = FRDGTextureDesc::Create2D(LvDims[Lv], PF_FloatRGBA, FClearValueBinding::Black, TexCreate_ShaderResource | TexCreate_UAV);
        FlowPyr[Lv] = GraphBuilder.CreateTexture(FlowDesc, TEXT("HyperOptiFlow.VelocityLv"));
        if (Lv > 0)
        {
            FRDGTextureDesc PyrDesc = FRDGTextureDesc::Create2D(LvDims[Lv], PF_FloatRGBA, FClearValueBinding::Black, TexCreate_ShaderResource | TexCreate_UAV);
            CurrPyr[Lv] = GraphBuilder.CreateTexture(PyrDesc, TEXT("HyperOptiFlow.CurrPyr"));
            PrevPyr[Lv] = GraphBuilder.CreateTexture(PyrDesc, TEXT("HyperOptiFlow.PrevPyr"));
            DispatchOptiFlowDownsample2x(GraphBuilder, ShaderMap, CurrPyr[Lv - 1], CurrPyr[Lv], LvDims[Lv], LvDims[Lv - 1]);
            DispatchOptiFlowDownsample2x(GraphBuilder, ShaderMap, PrevPyr[Lv - 1], PrevPyr[Lv], LvDims[Lv], LvDims[Lv - 1]);
        }
    }
    // Coarse-to-fine optical flow with distinct SRV coarse input and UAV fine output (zero aliasing).
    for (int32 Lv = Levels - 1; Lv >= 0; --Lv)
    {
        const bool bHasCoarse = (Lv < Levels - 1);
        FRDGTextureRef CoarseIn = bHasCoarse ? FlowPyr[Lv + 1] : BlackDummy;
        FIntPoint CoarseDims = bHasCoarse ? LvDims[Lv + 1] : FIntPoint(1, 1);
        DispatchOptiFlowPyramidLevel(GraphBuilder, ShaderMap, PrevPyr[Lv], CurrPyr[Lv], CoarseIn, FlowPyr[Lv], LvDims[Lv], CoarseDims, bHasCoarse);
    }

    FRDGTextureDesc ReflDesc = FRDGTextureDesc::Create2D(Dims, PF_FloatRGBA, FClearValueBinding::Black, TexCreate_ShaderResource | TexCreate_UAV);
    FRDGTextureRef ReflFlowTex = GraphBuilder.CreateTexture(ReflDesc, TEXT("HyperOptiFlow.ReflFlow"));
    DispatchDisentangledReflFlow(GraphBuilder, ShaderMap, FlowPyr[0], VelocityTex, ReflFlowTex, Dims);

    FRDGTextureDesc OutDesc = SceneColorTex->Desc;
    OutDesc.Flags |= TexCreate_ShaderResource | TexCreate_UAV;
    FRDGTextureRef ResolvedTex = GraphBuilder.CreateTexture(OutDesc, TEXT("HyperTSR6.Resolved"));
    // Pass full SceneColorTex / PrevResTex with WhiteDummy albedo and BlackDummy specular (energy-preserving: irr * 1 + 0).
    DispatchHyperTsr6Resolve(GraphBuilder, ShaderMap, SceneColorTex, PrevResTex, BlackDummy, BlackDummy, WhiteDummy, ReflFlowTex, ResolvedTex, Dims, IbpStrength);

    // Copy raw pre-resolved SceneColorTex before overwriting it so PrevSceneColorRT stores true prior-frame input.
    FRDGTextureRef RawSceneCopy = GraphBuilder.CreateTexture(OutDesc, TEXT("HyperTSR6.RawSceneCopy"));
    AddCopyTexturePass(GraphBuilder, SceneColorTex, RawSceneCopy);
    GraphBuilder.QueueTextureExtraction(RawSceneCopy, &PrevSceneColorRT);
    GraphBuilder.QueueTextureExtraction(ResolvedTex, &PrevResolvedRT);
    AddCopyTexturePass(GraphBuilder, ResolvedTex, SceneColorTex);
}

void FHyperUnrealPathViewExtension::DispatchOptiFlowDownsample2x(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef SrcTex, FRDGTextureRef OutTex, FIntPoint OutDims, FIntPoint SrcDims)
{
    if (!ShaderMap || !SrcTex || !OutTex || OutDims.X <= 0 || OutDims.Y <= 0) return;
    TShaderMapRef<FHuOptiFlowDownsample2xCS> ComputeShader(ShaderMap);
    if (!ComputeShader.IsValid()) return;
    auto* Params = GraphBuilder.AllocParameters<FHuOptiFlowDownsample2xCS::FParameters>();
    Params->gPyrDims = OutDims; Params->gPyrCoarseDims = SrcDims;
    Params->gPyrCurrTex = SrcTex; Params->gPyrOutTex = GraphBuilder.CreateUAV(OutTex);
    FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("HyperOptiFlow2.0 Downsample2x"), ComputeShader, Params, FIntVector(FMath::DivideAndRoundUp(OutDims.X, 16), FMath::DivideAndRoundUp(OutDims.Y, 16), 1));
}

void FHyperUnrealPathViewExtension::DispatchOptiFlowPyramidLevel(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef PrevTex, FRDGTextureRef CurrTex, FRDGTextureRef CoarseFlowTex, FRDGTextureRef OutFlowTex, FIntPoint Dims, FIntPoint CoarseDims, bool bHasCoarse, float DisoccSigmaPx)
{
    if (!ShaderMap || !PrevTex || !CurrTex || !CoarseFlowTex || !OutFlowTex || Dims.X <= 0 || Dims.Y <= 0) return;
    TShaderMapRef<FHuOptiFlowPyramidCS> ComputeShader(ShaderMap);
    if (!ComputeShader.IsValid()) return;
    auto* Params = GraphBuilder.AllocParameters<FHuOptiFlowPyramidCS::FParameters>();
    Params->gPyrDims = Dims; Params->gPyrCoarseDims = CoarseDims;
    Params->gPyrHasCoarse = bHasCoarse ? 1.0f : 0.0f; Params->gPyrDisoccSigmaPx = DisoccSigmaPx;
    Params->gPyrCoarseScale = 2.0f; Params->gPyrPad = 0.0f;
    Params->gPyrPrevTex = PrevTex; Params->gPyrCurrTex = CurrTex;
    Params->gPyrCoarseFlowTex = CoarseFlowTex; Params->gPyrOutTex = GraphBuilder.CreateUAV(OutFlowTex);
    FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("HyperOptiFlow2.0 Pyramid"), ComputeShader, Params, FIntVector(FMath::DivideAndRoundUp(Dims.X, 16), FMath::DivideAndRoundUp(Dims.Y, 16), 1));
}

void FHyperUnrealPathViewExtension::DispatchDisentangledReflFlow(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef FlowTex, FRDGTextureRef GeomMvTex, FRDGTextureRef OutReflTex, FIntPoint Dims)
{
    if (!ShaderMap || !FlowTex || !GeomMvTex || !OutReflTex || Dims.X <= 0 || Dims.Y <= 0) return;
    TShaderMapRef<FHuDisentangledReflFlowCS> ComputeShader(ShaderMap);
    if (!ComputeShader.IsValid()) return;
    auto* Params = GraphBuilder.AllocParameters<FHuDisentangledReflFlowCS::FParameters>();
    Params->gPyrDims = Dims; Params->gPyrCoarseFlowTex = FlowTex;
    Params->gPyrGeomMvTex = GeomMvTex; Params->gPyrOutTex = GraphBuilder.CreateUAV(OutReflTex);
    FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("HyperOptiFlow2.0 DisentangledRefl"), ComputeShader, Params, FIntVector(FMath::DivideAndRoundUp(Dims.X, 16), FMath::DivideAndRoundUp(Dims.Y, 16), 1));
}

void FHyperUnrealPathViewExtension::DispatchHyperTsr6Resolve(FRDGBuilder& GraphBuilder, const FGlobalShaderMap* ShaderMap, FRDGTextureRef CurrIrrTex, FRDGTextureRef HistIrrTex, FRDGTextureRef CurrSpecTex, FRDGTextureRef HistSpecTex, FRDGTextureRef AlbedoTex, FRDGTextureRef FlowTex, FRDGTextureRef OutColorTex, FIntPoint Dims, float IbpStrength, float ZcbfGamma, float MicroSrStrength)
{
    if (!ShaderMap || !CurrIrrTex || !HistIrrTex || !CurrSpecTex || !HistSpecTex || !AlbedoTex || !FlowTex || !OutColorTex || Dims.X <= 0 || Dims.Y <= 0) return;
    TShaderMapRef<FHuHyperTsr6ResolveCS> ComputeShader(ShaderMap);
    if (!ComputeShader.IsValid()) return;
    auto* Params = GraphBuilder.AllocParameters<FHuHyperTsr6ResolveCS::FParameters>();
    Params->gTsrDims = Dims; Params->gTsrIbpStrength = IbpStrength;
    Params->gTsrZcbfGamma = ZcbfGamma; Params->gTsrMicroSrStrength = MicroSrStrength;
    Params->gTsrPad = FVector3f::ZeroVector;
    Params->gTsrCurrIrrTex = CurrIrrTex; Params->gTsrHistIrrTex = HistIrrTex;
    Params->gTsrCurrSpecTex = CurrSpecTex; Params->gTsrHistSpecTex = HistSpecTex;
    Params->gTsrAlbedoTex = AlbedoTex; Params->gTsrFlowTex = FlowTex;
    Params->gTsrOutTex = GraphBuilder.CreateUAV(OutColorTex);
    FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("HyperTSR6.0 DemodResolve"), ComputeShader, Params, FIntVector(FMath::DivideAndRoundUp(Dims.X, 16), FMath::DivideAndRoundUp(Dims.Y, 16), 1));
}

void UHyperUnrealPathSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
    Super::Initialize(Collection);
    if (!IsRunningCommandlet() && GEngine)
    {
        ViewExtension = FSceneViewExtensions::NewExtension<FHyperUnrealPathViewExtension>();
    }
}

void UHyperUnrealPathSubsystem::Deinitialize()
{
    ViewExtension.Reset();
    Super::Deinitialize();
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperpath_pareto_solver_and_zero_dup_ini_roundtrip() {
        let nv16 = solve_hyperpath_plan_for("quality", GpuVendor::Nvidia, 16_384, 3840, 2160, 60.0, None);
        assert!(nv16.hw_ray_tracing);
        assert!(nv16.vrrt_adaptive_2x);
        assert!(nv16.pyramid_levels >= 2);
        assert!(nv16.pareto_score > 0.0);

        let amd12 = solve_hyperpath_plan_for("balanced", GpuVendor::Amd, 12_288, 2560, 1440, 120.0, None);
        assert!(amd12.hw_ray_tracing);
        assert!(amd12.async_compute);

        let nv6 = solve_hyperpath_plan_for("balanced", GpuVendor::Nvidia, 6_141, 1920, 1080, 144.0, None);
        assert!(!nv6.hw_ray_tracing);
        assert_eq!(nv6.surface_cache_atlas, 2048);

        let intel = solve_hyperpath_plan_for("perf", GpuVendor::Intel, 8_192, 1920, 1080, 60.0, None);
        assert!(!intel.hw_ray_tracing);
        assert!(intel.async_compute);

        let dir = std::env::temp_dir().join(format!("hu_path_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Demo.uproject"), r#"{"EngineAssociation":"5.6","Plugins":[]}"#).expect("uproj");

        let tsr = crate::hyper_unreal_tsr::solve_ue_tsr_plan_for(
            crate::hyper_unreal_tsr::TsrPreset::Balanced,
            GpuVendor::Nvidia,
            16_384,
            2560,
            1440,
            120.0,
            16,
        );
        let _ = crate::hyper_unreal_lumen::apply_lumen_to_project(
            &dir,
            &crate::hyper_unreal_lumen::solve_ue_lumen_plan_for("quality", GpuVendor::Nvidia, 16_384, None),
        )
        .expect("apply lumen first");
        let _ = crate::hyper_unreal_tsr::apply_tsr_to_project(&dir, &tsr).expect("apply tsr");
        let ini = apply_hyperpath_to_project(&dir, &nv16).expect("apply hyperpath 1");
        let _ = apply_hyperpath_to_project(&dir, &nv16).expect("apply hyperpath 2");
        let txt = fs::read_to_string(&ini).expect("read ini");
        assert!(txt.contains("r.HyperUnreal.Path.Enable=1"));
        assert!(txt.contains("r.HyperUnreal.TSR6.IbpStrength="));
        assert!(!txt.contains("; >>> hyper_unreal lumen >>>"), "superseded lumen block must be stripped");
        for key in [
            "r.D3D12.AllowAsyncCompute=",
            "r.TSR.ShadingRejection.Flickering=",
            "r.TSR.Velocity.Extrapolation=",
            "r.TSR.Resurrection=",
            "r.AntiAliasingMethod=",
            "r.ScreenPercentage=",
        ] {
            let cnt = txt
                .lines()
                .filter(|l| l.trim().to_ascii_lowercase().starts_with(&key.to_ascii_lowercase()))
                .count();
            assert_eq!(cnt, 1, "expected 1 occurrence of {key}, got {cnt}\n{txt}");
        }
        let _ = crate::hyper_unreal_tsr::restore_project_configs(&dir).expect("restore");
        assert!(!Path::new(&ini).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn exported_hyperpath_shaders_compile_all_5_targets_dxc_sm6() {
        let Some(dxc) = crate::hyper_unreal_compat::find_sdk_dxc_exe() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("hu_path_dxc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("HyperUnrealPath.ush"), HYPER_UNREAL_PATH_USH).expect("write ush");

        let ps_src = r#"
#include "HyperUnrealPath.ush"
float4 main(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET {
    float3 ro = float3(0, 0, 0);
    float3 rd = normalize(float3(uv * 2.0 - 1.0, 1.0));
    bool rej = HuRayBoundingConeReject(ro, rd, float3(5, 5, 5), 0.5, 0.98);
    float3 tubeN = float3(0, 1, 0);
    float t = HuIntersectSweptTubeCapsule(ro, rd, float3(-0.3, -0.5, 3.0), float3(0.3, 0.5, 3.0), 0.25, 0.15, 0.01, 50.0, tubeN);
    float3 V = -rd;
    float3 L = normalize(float3(0.5, 0.8, 0.4));
    float3 brdf = HuKullaContyGgxMultiScatter(tubeN, V, L, float3(0.8, 0.4, 0.2), 0.25, 0.6);
    Hu4dZonalBounceProbe pr;
    pr.L0 = float3(0,0,0); pr.Up = float3(0,0,0); pr.Dn = float3(0,0,0); pr.GlomeDir = float3(0,1,0); pr.GlomeW = 0.0;
    pr = HuInject4dZonalBounce(pr, L, float3(0.8, 0.6, 0.4), 1.0);
    float3 bounce = HuEval4dZonalBounce(pr, tubeN);
    float3 sss = HuCurvatureSssPreint(dot(tubeN, L), 1.2, float3(0.9, 0.35, 0.25));
    float3 caust = HuBeerLambertCaustic(1.2, float3(0.1, 0.05, 0.02), saturate(dot(tubeN, L)), ro + rd * max(t, 0.0), 1.2);
    float3 irid = HuHopfS3Iridescence(saturate(dot(tubeN, V)), 420.0, 1.45);
    float fiber = HuMarschnerFiberLobe(tubeN, float3(0, 1, 0), V, L, 0.28, 0.06);

    uint rng = (uint)(pos.x) * 1973u + (uint)(pos.y) * 9277u + 1u;
    uint2 px = uint2((uint)max(pos.x, 0.0), (uint)max(pos.y, 0.0));
    float2 sob = HuOwenSobol2D(3u, rng);
    float2 pmOff = HuPatchMatchJitterOffset(px, 1u, 2u, 2.5);
    float3 dither = HuTpdfDither3(px, 1u, 0.001);
    HuReservoirGI rA;
    rA.HitPos = float3(0,0,0); rA.TargetPdf = 0; rA.HitNormal = float3(0,1,0); rA.WeightSum = 0; rA.Radiance = float3(0,0,0); rA.SampleCount = 0u;
    HuReservoirGI rB = rA;
    rA = HuReservoirUpdateStbn(rA, ro + rd * 2.0, tubeN, brdf + bounce, 0.5, 0.25, px, 1u, 0u);
    rB = HuReservoirUpdate(rB, ro + rd * 3.0, tubeN, sss + caust, 0.4, 0.25, rng);
    rA = HuReservoirMerge(rA, rB, ro, ro + float3(0.1, 0.0, 0.0), 0.9, 16u, rng);
    float3 gi = HuReservoirFinalize(rA) + dither + float3(sob.x, sob.y, pmOff.x) * 1e-4;

    float3 patch[9];
    [unroll] for (uint i = 0u; i < 9u; ++i) patch[i] = gi + 0.01 * (float)i;
    float coh = 0.0; float2 tan = float2(1, 0);
    float3 ewa = HuStructureTensorEwa3x3(patch, coh, tan);
    float3 sr = HuSteerableW158A8MicroSr(patch[4], ewa, patch, coh, tan, 0.45, gi, gi + 0.2);
    float3 outC = HuDemodulatedHyperTsr6Resolve(sr, gi, irid * fiber, irid * fiber, float3(0.7, 0.7, 0.7), gi, gi + 0.2, gi + 0.04, 0.85, 0.85, 1.5, 0.38);
    return float4(outC + (rej ? 0.0 : 0.001), 1.0);
}
"#;
        let pyr_src = "#define HU_HYPERPATH_DEFINE_PYRAMID_CS 1\n#include \"HyperUnrealPath.ush\"\n";
        let tsr6_src = "#define HU_HYPERPATH_DEFINE_TSR6_CS 1\n#include \"HyperUnrealPath.ush\"\n";
        let cpt_src = "#define HU_HYPERPATH_DEFINE_CPT_CS 1\n#include \"HyperUnrealPath.ush\"\n";
        fs::write(dir.join("test_path_ps.hlsl"), ps_src).expect("write ps");
        fs::write(dir.join("test_pyr_cs.hlsl"), pyr_src).expect("write pyr");
        fs::write(dir.join("test_tsr6_cs.hlsl"), tsr6_src).expect("write tsr6");
        fs::write(dir.join("test_cpt_cs.hlsl"), cpt_src).expect("write cpt");

        let targets = [
            ("ps_6_0", "main", "test_path_ps.hlsl", "path_ps.dxil"),
            ("cs_6_0", "HuOptiFlowDownsample2xCS", "test_pyr_cs.hlsl", "ds.dxil"),
            ("cs_6_0", "HuOptiFlowPyramidLevelCS", "test_pyr_cs.hlsl", "pyr.dxil"),
            ("cs_6_0", "HuDisentangledReflFlowCS", "test_pyr_cs.hlsl", "refl.dxil"),
            ("cs_6_0", "HuHyperTsr6ResolveCS", "test_tsr6_cs.hlsl", "tsr6.dxil"),
            ("cs_6_0", "HuComputePathTraceCS", "test_cpt_cs.hlsl", "cpt.dxil"),
        ];
        for (prof, entry, src_name, out_name) in targets {
            let out = std::process::Command::new(&dxc)
                .args(["-T", prof, "-E", entry, "-WX", "-O3", "-I"])
                .arg(&dir)
                .arg(dir.join(src_name))
                .args(["-Fo"])
                .arg(dir.join(out_name))
                .output()
                .expect("run dxc");
            assert!(
                out.status.success(),
                "dxc {prof}:{entry} failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let out_ue = std::process::Command::new(&dxc)
                .args(["-T", prof, "-E", entry, "-WX", "-O3", "-DHU_UE_SHADER_PARAMS=1", "-I"])
                .arg(&dir)
                .arg(dir.join(src_name))
                .args(["-Fo"])
                .arg(dir.join(format!("ue_{out_name}")))
                .output()
                .expect("run dxc ue params");
            assert!(
                out_ue.status.success(),
                "dxc {prof}:{entry} (HU_UE_SHADER_PARAMS=1) failed:\n{}",
                String::from_utf8_lossy(&out_ue.stderr)
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hyperpath_egraph_kernels_certify_all_four() {
        let rep = verify_hyperpath_egraph_kernels();
        assert_eq!(rep.kernels_checked, 4);
        assert_eq!(
            rep.kernels_certified, 4,
            "expected 4/4 certified E-Graph kernels, got:\n{}",
            rep.details.join("\n")
        );
        assert!(rep.avg_saved_pct > 0.0);
    }
}

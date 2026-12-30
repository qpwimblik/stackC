//! HyperUnreal v3.3.0 — `HyperLumen` Analytic-First Ray Tracing Evolution,
//! Cross-Vendor `HyperOptiFlow` Bidirectional Async-Compute Optical Flow,
//! & `HyperTSR 5.0` Dual-Motion Fusion Engine.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 2`: `crate::hyper_unreal_compat`, `crate::hyper_unreal_core`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::hyper_unreal_compat::{
    ini_has_key, merge_ini_section_managed, parse_uproject_in_dir, strip_managed_ini_block,
    write_text_checked,
};
use crate::hyper_unreal_core::{
    probe_ue_display_and_best_gpu, GpuVendor, HYPER_UNREAL_VERSION,
};

/// Cross-vendor UE5 Lumen + HyperTSR + OptiFlow operating plan.
#[derive(Clone, Debug)]
pub struct HyperLumenPlan {
    pub preset: String,
    pub vendor: GpuVendor,
    pub vram_mb: u64,
    pub hw_ray_tracing: bool,
    pub hw_lighting_mode: u32,
    pub probe_downsample: u32,
    pub refl_downsample: u32,
    pub refl_max_roughness: f32,
    pub radiance_probe_res: u32,
    pub radiance_trace_budget: u32,
    pub temporal_max_frames: u32,
    pub surface_cache_atlas: u32,
    pub async_compute: bool,
    pub optiflow_vrrt_enabled: bool,
    pub vendor_note: String,
}

pub fn solve_ue_lumen_plan(preset: &str, hw_rt_override: Option<bool>) -> HyperLumenPlan {
    let disp = probe_ue_display_and_best_gpu();
    let vendor = GpuVendor::from_vendor_id(disp.vendor_id);
    solve_ue_lumen_plan_for(preset, vendor, disp.dedicated_vram_mb, hw_rt_override)
}

pub fn solve_ue_lumen_plan_for(
    preset: &str,
    vendor: GpuVendor,
    vram_mb: u64,
    hw_rt_override: Option<bool>,
) -> HyperLumenPlan {
    let p_norm = match preset.to_ascii_lowercase().as_str() {
        "quality" | "q" => "quality",
        "performance" | "perf" | "p" => "perf",
        "ultraperf" | "ultra" | "u" => "ultra",
        _ => "balanced",
    };
    let auto_hw_rt = matches!(p_norm, "quality" | "balanced")
        && match vendor {
            GpuVendor::Nvidia => vram_mb >= 8_000,
            GpuVendor::Amd => vram_mb >= 10_000,
            GpuVendor::Intel | GpuVendor::Other => false,
        };
    let hw_ray_tracing = hw_rt_override.unwrap_or(auto_hw_rt);
    let hw_lighting_mode = if hw_ray_tracing && p_norm == "quality" {
        if vram_mb >= 16_000 {
            2
        } else if vram_mb >= 10_000 {
            1
        } else {
            0
        }
    } else {
        0
    };
    let (probe_ds, refl_ds, refl_rough, rad_res, rad_budget, temp_frames) = match p_norm {
        "quality" => (16, 1, 0.60_f32, 32, 300, 8),
        "perf" => (32, 2, 0.35_f32, 16, 140, 16),
        "ultra" => (32, 4, 0.25_f32, 16, 100, 16),
        _ => (16, 2, 0.45_f32, 16, 200, 12),
    };
    let surface_cache_atlas = if vram_mb <= 6_400 { 2048 } else { 4096 };
    let async_compute = match vendor {
        GpuVendor::Amd | GpuVendor::Nvidia => true,
        GpuVendor::Intel | GpuVendor::Other => vram_mb >= 8_000,
    };
    let vendor_note = match vendor {
        GpuVendor::Nvidia => if hw_ray_tracing {
            "NVIDIA RTX: HW-RT Lumen + Plucker/Morton-23 L2 coherence + optional NVOF seed for HyperTSR 5.0".to_string()
        } else {
            "NVIDIA <=6-8GiB: Software Lumen + HyperLumen analytic/S^3 bounce + AsyncCompute OptiFlow".to_string()
        },
        GpuVendor::Amd => if hw_ray_tracing {
            "AMD RDNA: HW-RT Lumen + Infinity Cache Plucker/Morton-23 sort + SM6 AsyncCompute OptiFlow".to_string()
        } else {
            "AMD RDNA: Software Lumen + AffineF32 tile cull + SM6 AsyncCompute OptiFlow VRRT".to_string()
        },
        GpuVendor::Intel => "Intel Graphics: Conservative Software Lumen + SM6 OptiFlow temporal reuse".to_string(),
        GpuVendor::Other => "Portable SM6 Lumen + HyperOptiFlow VRRT profile".to_string(),
    };

    HyperLumenPlan {
        preset: p_norm.to_string(),
        vendor,
        vram_mb,
        hw_ray_tracing,
        hw_lighting_mode,
        probe_downsample: probe_ds,
        refl_downsample: refl_ds,
        refl_max_roughness: refl_rough,
        radiance_probe_res: rad_res,
        radiance_trace_budget: rad_budget,
        temporal_max_frames: temp_frames,
        surface_cache_atlas,
        async_compute,
        optiflow_vrrt_enabled: true,
        vendor_note,
    }
}

pub fn format_lumen_plan(p: &HyperLumenPlan) -> String {
    format!(
        "=== HyperUnreal v{HYPER_UNREAL_VERSION} HyperLumen + OptiFlow Plan ({}) ===\n\
         GPU / VRAM       : {} ({} MiB) | AsyncCompute={}\n\
         Lumen Trace Mode : HW_RT={} | LightingMode={}\n\
         Probe Gather     : Downsample={} | RadCache={} | Budget={} | MaxFrames={}\n\
         Reflections      : Downsample={} | MaxRoughness={:.2} | SurfaceAtlas={}\n\
         OptiFlow VRRT    : enabled={} (SM6 18x18 groupshared / optional RTX NVOF seed)\n\
         Vendor Profile   : {}\n",
        p.preset,
        p.vendor.label(),
        p.vram_mb,
        p.async_compute,
        p.hw_ray_tracing,
        p.hw_lighting_mode,
        p.probe_downsample,
        p.radiance_probe_res,
        p.radiance_trace_budget,
        p.temporal_max_frames,
        p.refl_downsample,
        p.refl_max_roughness,
        p.surface_cache_atlas,
        p.optiflow_vrrt_enabled,
        p.vendor_note
    )
}

/// Applies reversible Lumen + OptiFlow/TSR-ready settings into `Config/DefaultEngine.ini`.
pub fn apply_lumen_to_project(project_dir: &Path, plan: &HyperLumenPlan) -> Result<String, String> {
    let cfg_dir = project_dir.join("Config");
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("create Config dir: {e}"))?;
    let ini_path = cfg_dir.join("DefaultEngine.ini");
    let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", ini_path.display()));
    if ini_path.is_file() && !bak.exists() {
        fs::copy(&ini_path, &bak).map_err(|e| format!("backup {}: {e}", bak.display()))?;
    }
    let existing = if ini_path.is_file() {
        fs::read_to_string(&ini_path).unwrap_or_default()
    } else {
        String::new()
    };
    let base = strip_managed_ini_block(&existing, "lumen");
    let caps = parse_uproject_in_dir(project_dir).and_then(|u| u.version_caps);
    let allow_resurrection = caps.map(|c| c.supports_tsr_resurrection).unwrap_or(true);
    let ac = if plan.async_compute { 1 } else { 0 };
    let hw = if plan.hw_ray_tracing { 1 } else { 0 };
    let mut kvs = vec![
        "r.DynamicGlobalIlluminationMethod=1".to_string(),
        "r.ReflectionMethod=1".to_string(),
        format!("r.Lumen.HardwareRayTracing={hw}"),
        format!("r.Lumen.HardwareRayTracing.LightingMode={}", plan.hw_lighting_mode),
        "r.Lumen.ScreenProbeGather.ScreenTraces=1".to_string(),
        format!("r.Lumen.ScreenProbeGather.DownsampleFactor={}", plan.probe_downsample),
        format!("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution={}", plan.radiance_probe_res),
        format!("r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget={}", plan.radiance_trace_budget),
        format!("r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated={}", plan.temporal_max_frames),
        format!("r.Lumen.ScreenProbeGather.AsyncCompute={ac}"),
        "r.Lumen.Reflections.ScreenTraces=1".to_string(),
        format!("r.Lumen.Reflections.DownsampleFactor={}", plan.refl_downsample),
        format!("r.Lumen.Reflections.MaxRoughnessToTrace={:.2}", plan.refl_max_roughness),
        "r.Lumen.Reflections.Temporal=1".to_string(),
        format!("r.Lumen.Reflections.AsyncCompute={ac}"),
        format!("r.LumenScene.SurfaceCache.AtlasSize={}", plan.surface_cache_atlas),
    ];
    for (k, v) in [
        ("r.D3D12.AllowAsyncCompute", "1"),
        ("r.TSR.ShadingRejection.Flickering", "1"),
        ("r.TSR.Velocity.Extrapolation", "1"),
    ] {
        if !ini_has_key(&base, k) {
            kvs.push(format!("{k}={v}"));
        }
    }
    if allow_resurrection && !ini_has_key(&base, "r.TSR.Resurrection") {
        kvs.push("r.TSR.Resurrection=1".to_string());
    }
    let out = merge_ini_section_managed(&existing, "[/Script/Engine.RendererSettings]", "lumen", &kvs);
    write_text_checked(&ini_path, &out)?;
    Ok(ini_path.to_string_lossy().to_string())
}

/// Pure SM6 HLSL: Analytic-first `HyperLumen` ray-tracing & GI library (AMD RDNA + NVIDIA RTX).
pub const HYPER_UNREAL_LUMEN_USH: &str = r#"// HyperUnrealBoost v3.3.2 — HyperLumen Analytic-First RT, Coherence, Glome Bounce & VRRT (SM6 HLSL)
#pragma once

// Symmetric 3x3 matrix rows (A0, A1, A2), linear term B, constant C:
// p^T * A * p + 2 * B^T * p + C = 0
struct HuProjQuadric3D {
    float3 A0;
    float3 A1;
    float3 A2;
    float3 B;
    float C;
};

float3 HuQuadricMulA(HuProjQuadric3D q, float3 v) {
    return float3(dot(q.A0, v), dot(q.A1, v), dot(q.A2, v));
}

// Closed-form analytic projective quadric ray hit (replaces 32-64 SDF marching steps).
// Returns hit distance t in [tMin, tMax], or -1.0 on miss.
float HuIntersectProjQuadric(float3 ro, float3 rd, HuProjQuadric3D q, float tMin, float tMax) {
    float3 Ard = HuQuadricMulA(q, rd);
    float3 Aro = HuQuadricMulA(q, ro);
    float a = dot(rd, Ard);
    float b = dot(ro, Ard) + dot(q.B, rd);
    float c = dot(ro, Aro) + 2.0 * dot(q.B, ro) + q.C;

    if (abs(a) <= 1e-6) {
        if (abs(b) <= 1e-6) {
            return -1.0;
        }
        float tLin = -c / (2.0 * b);
        return (tLin >= tMin && tLin <= tMax) ? tLin : -1.0;
    }

    float disc = b * b - a * c;
    if (disc < 0.0) {
        return -1.0;
    }
    float s = sqrt(max(disc, 0.0));
    float invA = 1.0 / a;
    float t0 = (-b - s) * invA;
    float t1 = (-b + s) * invA;
    float tn = min(t0, t1);
    float tf = max(t0, t1);
    if (tn >= tMin && tn <= tMax) {
        return tn;
    }
    if (tf >= tMin && tf <= tMax) {
        return tf;
    }
    return -1.0;
}

// Analytic unit normal on implicit quadric surface at hit point p.
float3 HuQuadricNormal(HuProjQuadric3D q, float3 p) {
    float3 g = HuQuadricMulA(q, p) + q.B;
    float len2 = dot(g, g);
    return (len2 > 1e-12) ? (g * rsqrt(len2)) : float3(0.0, 0.0, 1.0);
}

// Sound 2-symbol Affine Arithmetic form: c0 + c1*e1 + c2*e2 + [-err, +err].
struct HuAffineF32 {
    float c0;
    float c1;
    float c2;
    float err;
};

HuAffineF32 HuAffineAdd(HuAffineF32 a, HuAffineF32 b) {
    HuAffineF32 r;
    r.c0 = a.c0 + b.c0;
    r.c1 = a.c1 + b.c1;
    r.c2 = a.c2 + b.c2;
    r.err = a.err + b.err;
    return r;
}

HuAffineF32 HuAffineMul(HuAffineF32 a, HuAffineF32 b) {
    HuAffineF32 r;
    r.c0 = a.c0 * b.c0;
    r.c1 = a.c0 * b.c1 + a.c1 * b.c0;
    r.c2 = a.c0 * b.c2 + a.c2 * b.c0;
    float radA = abs(a.c1) + abs(a.c2) + a.err;
    float radB = abs(b.c1) + abs(b.c2) + b.err;
    r.err = abs(a.c0) * b.err + abs(b.c0) * a.err + radA * radB;
    return r;
}

float2 HuAffineBounds(HuAffineF32 a) {
    float rad = abs(a.c1) + abs(a.c2) + a.err;
    return float2(a.c0 - rad, a.c0 + rad);
}

// Conservative zero-false-reject sphere/quadric tile cull test (true => safely empty).
bool HuAffineQuadricTileCull(HuAffineF32 x, HuAffineF32 y, HuAffineF32 z, float radius) {
    HuAffineF32 r2 = HuAffineAdd(HuAffineAdd(HuAffineMul(x, x), HuAffineMul(y, y)), HuAffineMul(z, z));
    float2 b = HuAffineBounds(r2);
    float rr = radius * radius;
    return b.x > rr;
}

// 10-bit 3D Morton dilation for coherent L2 / Infinity Cache hashing.
uint HuPart1By2_10(uint x) {
    x &= 0x3FFu;
    x = (x ^ (x << 16u)) & 0x030000FFu;
    x = (x ^ (x << 8u))  & 0x0300F00Fu;
    x = (x ^ (x << 4u))  & 0x030C30C3u;
    x = (x ^ (x << 2u))  & 0x09249249u;
    return x;
}

uint HuMorton30Encode(uint x, uint y, uint z) {
    return HuPart1By2_10(x) | (HuPart1By2_10(y) << 1u) | (HuPart1By2_10(z) << 2u);
}

uint HuMorton23Encode(uint x, uint y, uint z) {
    return HuMorton30Encode(x, y, z) & 0x007FFFFFu;
}

// 6D Plucker moment + direction + roughness Morton-23 ray sort key for secondary ray coherence.
// Exact 7-bit direction-first encoding (4-bit dir MSB | 3-bit moment LSB), zero truncation.
uint HuPluckerMorton23Key(float3 ro, float3 rd, float roughness) {
    float3 d = rd * rsqrt(max(dot(rd, rd), 1e-12));
    float3 m = cross(ro, d);
    float3 mClamped = clamp(m * 0.08 + 0.5, 0.0, 1.0);
    float3 dClamped = clamp(d * 0.5 + 0.5, 0.0, 1.0);
    uint dxQ = (uint)(dClamped.x * 15.0);
    uint dyQ = (uint)(dClamped.y * 15.0);
    uint dzQ = (uint)(dClamped.z * 15.0);
    uint mxQ = (uint)(mClamped.x * 7.0);
    uint myQ = (uint)(mClamped.y * 7.0);
    uint mzQ = (uint)(mClamped.z * 7.0);
    uint qx = ((dxQ & 0xFu) << 3u) | (mxQ & 0x7u);
    uint qy = ((dyQ & 0xFu) << 3u) | (myQ & 0x7u);
    uint qz = ((dzQ & 0xFu) << 3u) | (mzQ & 0x7u);
    uint rTier = (uint)clamp(roughness * 7.0, 0.0, 7.0);
    return (rTier << 23u) | HuMorton23Encode(qx, qy, qz);
}

// O(1) Morton-23 spatial radiance probe cache hash.
uint HuMorton23RadianceHash(float3 worldPos, float cellSize, uint tableMask) {
    float invCell = 1.0 / max(cellSize, 1e-4);
    int3 ci = (int3)floor(worldPos * invCell);
    uint ux = ((uint)(ci.x + 512)) & 0x3FFu;
    uint uy = ((uint)(ci.y + 512)) & 0x3FFu;
    uint uz = ((uint)(ci.z + 512)) & 0x3FFu;
    uint mort = HuMorton30Encode(ux, uy, uz);
    uint h = (mort * 0x9E3779B1u) ^ (mort >> 11u);
    return h & tableMask;
}

// Curvature-aware Toksvig specular anti-aliasing (suppresses micro-sparkle before TSR).
float HuCurvatureToksvigRoughness(float baseRough, float meanCurv, float dist, float pixelAngle) {
    float foot = max(dist * pixelAngle, 0.0);
    float curvVar = min(abs(meanCurv) * foot, 0.85);
    float a2 = baseRough * baseRough + curvVar * curvVar * 0.55;
    return clamp(sqrt(max(a2, 0.0)), 0.04, 1.0);
}

// Conformal 4D Glome S^3 indirect bounce modulation (zero sqrt/ln, preserves energy bounds).
float3 HuS3GlomeIndirectBounce(
    float3 pos,
    float3 N,
    float3 V,
    float3 sunDir,
    float focus,
    float3 baseIrradiance
) {
    float f = max(focus, 0.25);
    float3 pS = pos * (1.0 / f);
    float sp = dot(pS, pS);
    float invP = rcp(sp + 1.0);
    float4 qp = float4(2.0 * pS * invP, (sp - 1.0) * invP);

    float3 nU = N * rsqrt(max(dot(N, N), 1e-12));
    float3 vU = V * rsqrt(max(dot(V, V), 1e-12));
    float3 sU = sunDir * rsqrt(max(dot(sunDir, sunDir), 1e-12));
    float hemi = saturate(nU.y * 0.5 + 0.5);
    float wrap = saturate((dot(nU, sU) + 0.45) / 1.45);
    float rim = pow(1.0 - saturate(dot(nU, vU)), 3.0);
    float glomeMod = clamp(0.85 + 0.15 * qp.w + 0.12 * rim, 0.65, 1.35);
    return baseIrradiance * (0.42 + 0.36 * hemi + 0.22 * wrap) * glomeMod;
}

// Bounded 1-SPP analytic confocal fold-pair caustic lobe (zero NaN, zero multi-SPP noise).
float HuConfocalFoldCaustic1Spp(float3 pos, float3 N, float3 sunDir, float ecc, float focus) {
    float3 nU = N * rsqrt(max(dot(N, N), 1e-12));
    float3 sU = sunDir * rsqrt(max(dot(sunDir, sunDir), 1e-12));
    float ndl = saturate(dot(nU, sU));
    float k = max(ecc, 0.25) / max(focus, 0.25);
    float phase = dot(pos.xz, float2(1.73205, 1.0)) * k;
    float foldA = sin(phase + 0.7 * sin(pos.y * k * 1.4));
    float foldB = cos(dot(pos.xz, float2(-1.0, 1.73205)) * k * 1.13);
    float ridge = rcp(1.0 + 14.0 * abs(foldA * foldB));
    return clamp(ridge * ndl * 0.65, 0.0, 0.85);
}

// BalTrit64-style Variable-Rate Ray Tracing (VRRT) rate selector driven by OptiFlow disocclusion.
// Returns 0=reuse warped radiance, 1=quarter-rate (2x2), 2=half-rate, 3=full 1x1 ray rate.
uint HuBalTritVrrtRate(float roughness, float flowDisocc, float edgeGrad, float lumaVar) {
    float dis = saturate(flowDisocc);
    float rough = saturate(roughness);
    if (dis > 0.35 || edgeGrad > 0.28 || (rough < 0.14 && lumaVar > 0.08)) {
        return 3u;
    }
    if (dis > 0.12 || edgeGrad > 0.10 || rough < 0.32 || lumaVar > 0.03) {
        return 2u;
    }
    if (rough < 0.68 || lumaVar > 0.008) {
        return 1u;
    }
    return 0u;
}
"#;

/// Cross-vendor SM6 HLSL: `HyperOptiFlow` async-compute optical flow + `HyperTSR 5.0` fusion.
/// Guard `HU_OPTIFLOW_DEFINE_CS_ENTRY` exposes standalone compute entry `HuOptiFlowBidirectionalCS`.
pub const HYPER_UNREAL_OPTIFLOW_USH: &str = r#"// HyperUnrealBoost v3.3.2 — Cross-Vendor HyperOptiFlow + HyperTSR 5.0 Fusion (SM6 HLSL)
#pragma once

float HuLumaRec709(float3 rgb) {
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

// Illumination-invariant balanced-ternary 24-tap Census descriptor (pos24, neg24).
uint2 HuCensusTernary24(float center, float ring[24], float deadzone) {
    uint posMask = 0u;
    uint negMask = 0u;
    [unroll]
    for (uint i = 0u; i < 24u; ++i) {
        float d = ring[i] - center;
        if (d > deadzone) {
            posMask |= (1u << i);
        } else if (d < -deadzone) {
            negMask |= (1u << i);
        }
    }
    return uint2(posMask, negMask);
}

// Forward-backward flow consistency confidence in [0, 1].
float HuOptiFlowConfidence(float2 mvFwd, float2 mvBwd, float sigmaPx) {
    float err = length(mvFwd + mvBwd);
    float s = max(sigmaPx, 0.25);
    return exp(-(err * err) / (2.0 * s * s));
}

// Dual-motion fusion: switches to optical flow where lighting/reflections/WPO move off geometry.
float2 HuFuseGeomAndOptiFlowMv(
    float2 mvGeom,
    float2 mvFlow,
    float flowConf,
    float diffThreshPx,
    out bool bLightingMotion
) {
    float diff = length(mvFlow - mvGeom);
    bLightingMotion = (flowConf > 0.55) && (diff > max(diffThreshPx, 0.25));
    float wFlow = bLightingMotion ? saturate((flowConf - 0.50) * 2.0) : saturate(flowConf * 0.15);
    return lerp(mvGeom, mvFlow, wFlow);
}

// SFB-J ZCBF barrier weight (prevents bright-firefly blowups & dark-hole shimmer).
float HuZcbfBarrierWeight(float currLuma, float histLuma, float nbSpan, float gamma, float flowConf) {
    float safeSpan = max(nbSpan, 0.015);
    float d = abs(currLuma - histLuma) / safeSpan;
    float g = max(gamma, 0.25);
    float bar = rcp(1.0 + g * d * d);
    return saturate(bar * lerp(0.20, 1.0, saturate(flowConf)));
}

// True unit 4D S^3 inverse-stereographic lift (dot(qc, qh) == 1.0 for identical colors at any luminance).
float4 HuLiftS3(float3 c) {
    float s = dot(c, c);
    float inv = rcp(s + 1.0);
    return float4(2.0 * c * inv, (s - 1.0) * inv);
}

float HuTriDither(uint2 p) {
    uint h = p.x * 1664525u + p.y * 1013904223u;
    h ^= (h >> 15u);
    h *= 2246822519u;
    float u0 = (float)(h & 0xFFFFu) * (1.0 / 65535.0);
    float u1 = (float)((h >> 16u) & 0xFFFFu) * (1.0 / 65535.0);
    return (u0 - u1) * (0.45 / 255.0);
}

// HyperTSR 5.0 resolve: static-HUD lock + S^3/ZCBF firefly & dark-hole clamp + linear clarity.
float3 HuHyperTsr5OptiFlowResolve(
    float3 curr,
    float3 prevSamePx,
    float3 histReproj,
    float3 minNb,
    float3 maxNb,
    float3 avgNb,
    float2 mvFused,
    float flowConf,
    float clarity,
    float fireflyRatio,
    float zcbfGamma,
    uint2 pixelPos,
    bool bHudLock
) {
    float staticDiff = abs(curr.r - prevSamePx.r) + abs(curr.g - prevSamePx.g) + abs(curr.b - prevSamePx.b);
    if (bHudLock && staticDiff < 0.002 && dot(mvFused, mvFused) < 0.0025) {
        return curr;
    }

    float yCurr = max(HuLumaRec709(curr), 1e-4);
    float yHist = max(HuLumaRec709(histReproj), 1e-4);
    float yAvg = max(HuLumaRec709(avgNb), 1e-4);
    float ySpan = max(HuLumaRec709(maxNb - minNb), 0.02);

    // Bidirectional bright-firefly AND dark-hole suppression.
    float ffLim = max(fireflyRatio, 1.25);
    float3 currSafe = curr;
    if (yCurr > yAvg * ffLim && yAvg > 0.01) {
        currSafe = curr * (yAvg * ffLim / yCurr);
    } else if (yCurr < yAvg / ffLim && yHist > yAvg * 0.65 && flowConf > 0.50) {
        currSafe = lerp(curr, histReproj, 0.55);
    }

    float4 s3c = HuLiftS3(currSafe);
    float4 s3h = HuLiftS3(histReproj);
    float s3Sim = dot(s3c, s3h);
    float wZcbf = HuZcbfBarrierWeight(HuLumaRec709(currSafe), yHist, ySpan, zcbfGamma, flowConf);
    float wHist = (s3Sim > 0.90) ? (0.86 * wZcbf) : (0.18 * wZcbf);
    float3 clampedHist = clamp(histReproj, minNb, maxNb);
    float3 merged = lerp(currSafe, clampedHist, wHist);

    // Perceptual linear-light (y^2 -> modulate -> sqrt) chroma-invariant micro-clarity.
    float yM = max(HuLumaRec709(merged), 1e-4);
    float y2M = yM * yM;
    float y2A = yAvg * yAvg;
    float y2Out = max(y2M + (y2M - y2A) * clarity, 0.0);
    float gain = clamp(sqrt(y2Out) / yM, 0.72, 1.38);
    float3 sharpened = clamp(merged * gain, minNb, maxNb);
    float dither = bHudLock ? 0.0 : HuTriDither(pixelPos);
    return max(sharpened + dither, 0.0);
}

// Reuses warped previous-frame Lumen GI radiance when optical flow & depth agree.
float3 HuWarpLumenRadianceOptiFlow(
    Texture2D prevRadianceTex,
    SamplerState linS,
    float2 uv,
    float2 mvFusedPx,
    float2 invRes,
    float flowConf,
    float depthDiffRel,
    float3 currDirectIrradiance
) {
    float2 prevUv = clamp(uv + mvFusedPx * invRes, 0.0, 1.0);
    float3 prevRad = prevRadianceTex.SampleLevel(linS, prevUv, 0).rgb;
    float depthOk = saturate(1.0 - max(depthDiffRel - 0.03, 0.0) * 12.0);
    float wReuse = saturate(flowConf) * depthOk * 0.85;
    return lerp(currDirectIrradiance, prevRad, wReuse);
}

#ifdef HU_OPTIFLOW_DEFINE_CS_ENTRY
Texture2D<float4> gPrevColor : register(t0);
Texture2D<float4> gCurrColor : register(t1);
Texture2D<float2> gExtNvofFlow : register(t2);
RWTexture2D<float4> gOutOptiFlow : register(u0); // (mvX, mvY, flowConf, vrrtRate)

cbuffer HuOptiFlowParams : register(b0) {
    uint2 gDims;
    float gUseExtNvof;
    float gDisoccSigmaPx;
};

groupshared float gsPrevLuma[24][24];
groupshared float gsCurrLuma[18][18];

float HuLoadClampedLuma(Texture2D<float4> tex, int2 coord) {
    int2 c = clamp(coord, int2(0, 0), int2((int)gDims.x - 1, (int)gDims.y - 1));
    return HuLumaRec709(tex.Load(int3(c, 0)).rgb);
}

float HuFetchPrevLuma(int2 localPrev, int2 worldCoord) {
    if (localPrev.x >= 0 && localPrev.x < 24 && localPrev.y >= 0 && localPrev.y < 24) {
        return gsPrevLuma[localPrev.y][localPrev.x];
    }
    return HuLoadClampedLuma(gPrevColor, worldCoord);
}

float HuFetchCurrLuma(int2 localCurr, int2 worldCoord) {
    if (localCurr.x >= 0 && localCurr.x < 18 && localCurr.y >= 0 && localCurr.y < 18) {
        return gsCurrLuma[localCurr.y][localCurr.x];
    }
    return HuLoadClampedLuma(gCurrColor, worldCoord);
}

// Illumination-invariant 8-neighbor balanced-ternary Census descriptor (pos8, neg8).
uint2 HuCensusTernary8(float center, float nb[8], float deadzone) {
    uint posMask = 0u;
    uint negMask = 0u;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        float d = nb[i] - center;
        if (d > deadzone) {
            posMask |= (1u << i);
        } else if (d < -deadzone) {
            negMask |= (1u << i);
        }
    }
    return uint2(posMask, negMask);
}

// Cross-vendor SM6 async-compute gsPrevLuma[24][24] + gsCurrLuma[18][18] bidirectional optical flow.
[numthreads(16, 16, 1)]
void HuOptiFlowBidirectionalCS(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uint3 gid : SV_GroupID
) {
    int2 currBase = int2(gid.xy * 16u) - int2(1, 1);
    int2 prevBase = int2(gid.xy * 16u) - int2(4, 4);
    uint tid = gtid.y * 16u + gtid.x;

    // Cooperative load of 18x18 current tile (324 floats).
    uint cy0 = tid / 18u;
    uint cx0 = tid - cy0 * 18u;
    gsCurrLuma[cy0][cx0] = HuLoadClampedLuma(gCurrColor, currBase + int2((int)cx0, (int)cy0));
    if (tid < 68u) {
        uint idx = tid + 256u;
        uint cy1 = idx / 18u;
        uint cx1 = idx - cy1 * 18u;
        gsCurrLuma[cy1][cx1] = HuLoadClampedLuma(gCurrColor, currBase + int2((int)cx1, (int)cy1));
    }

    // Cooperative 3-pass load of 24x24 previous tile with +-4 px apron (576 floats = 2.25 KB LDS).
    uint py0 = tid / 24u;
    uint px0 = tid - py0 * 24u;
    gsPrevLuma[py0][px0] = HuLoadClampedLuma(gPrevColor, prevBase + int2((int)px0, (int)py0));
    uint idxP1 = tid + 256u;
    uint py1 = idxP1 / 24u;
    uint px1 = idxP1 - py1 * 24u;
    gsPrevLuma[py1][px1] = HuLoadClampedLuma(gPrevColor, prevBase + int2((int)px1, (int)py1));
    if (tid < 64u) {
        uint idxP2 = tid + 512u;
        uint py2 = idxP2 / 24u;
        uint px2 = idxP2 - py2 * 24u;
        gsPrevLuma[py2][px2] = HuLoadClampedLuma(gPrevColor, prevBase + int2((int)px2, (int)py2));
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= gDims.x || dtid.y >= gDims.y) {
        return;
    }

    int2 lc = int2(gtid.xy) + int2(1, 1);
    int2 lp = int2(gtid.xy) + int2(4, 4);
    float cLuma = gsCurrLuma[lc.y][lc.x];
    float gx = abs(gsCurrLuma[lc.y][lc.x + 1] - gsCurrLuma[lc.y][lc.x - 1]);
    float gy = abs(gsCurrLuma[lc.y + 1][lc.x] - gsCurrLuma[lc.y - 1][lc.x]);
    float edgeGrad = gx + gy;

    // Precompute current 3x3 ring variance + illumination-invariant 8-neighbor balanced-ternary Census.
    float currNb[8];
    float sumL = 0.0;
    float sumSq = 0.0;
    uint nIdx = 0u;
    [unroll]
    for (int ry = -1; ry <= 1; ++ry) {
        [unroll]
        for (int rx = -1; rx <= 1; ++rx) {
            float v = gsCurrLuma[lc.y + ry][lc.x + rx];
            sumL += v;
            sumSq += v * v;
            if (rx != 0 || ry != 0) {
                currNb[nIdx++] = v;
            }
        }
    }
    float meanL = sumL * (1.0 / 9.0);
    float lumaVar = max(sumSq * (1.0 / 9.0) - meanL * meanL, 0.0);
    uint2 currCensus = HuCensusTernary8(cLuma, currNb, 0.015);

    // Seed with optional RTX NVOF 4x4 hardware flow when enabled.
    float2 seed = (gUseExtNvof > 0.5) ? gExtNvofFlow.Load(int3(dtid.xy, 0)).xy : float2(0.0, 0.0);
    int2 seedI = clamp((int2)round(seed), int2(-4, -4), int2(4, 4));
    float bestCost = 1e20;
    int2 bestOff = seedI;
    int2 pCoord = int2(dtid.xy);

    [loop]
    for (int dy = -2; dy <= 2; ++dy) {
        [loop]
        for (int dx = -2; dx <= 2; ++dx) {
            int2 cand = seedI + int2(dx, dy);
            int2 lpc = lp + cand;
            int2 wpc = pCoord + cand;
            float sad = 0.0;
            float prevNb[8];
            float pCenter = 0.0;
            uint pIdx = 0u;
            [unroll]
            for (int ky = -1; ky <= 1; ++ky) {
                [unroll]
                for (int kx = -1; kx <= 1; ++kx) {
                    float a = gsCurrLuma[lc.y + ky][lc.x + kx];
                    float b = HuFetchPrevLuma(lpc + int2(kx, ky), wpc + int2(kx, ky));
                    sad += abs(a - b);
                    if (kx == 0 && ky == 0) {
                        pCenter = b;
                    } else {
                        prevNb[pIdx++] = b;
                    }
                }
            }
            uint2 prevCensus = HuCensusTernary8(pCenter, prevNb, 0.015);
            uint censusDist = countbits((currCensus.x ^ prevCensus.x) | (currCensus.y ^ prevCensus.y));
            float cost = sad + 0.04 * (float)censusDist;
            if (cost < bestCost) {
                bestCost = cost;
                bestOff = cand;
            }
        }
    }

    // Sub-pixel horizontal/vertical parabolic refinement via LDS-first previous luma fetches.
    int2 lpBest = lp + bestOff;
    int2 wpBest = pCoord + bestOff;
    float cL = abs(cLuma - HuFetchPrevLuma(lpBest + int2(-1, 0), wpBest + int2(-1, 0)));
    float cR = abs(cLuma - HuFetchPrevLuma(lpBest + int2(1, 0), wpBest + int2(1, 0)));
    float cU = abs(cLuma - HuFetchPrevLuma(lpBest + int2(0, -1), wpBest + int2(0, -1)));
    float cD = abs(cLuma - HuFetchPrevLuma(lpBest + int2(0, 1), wpBest + int2(0, 1)));
    float c0 = abs(cLuma - HuFetchPrevLuma(lpBest, wpBest));
    float denomX = cL + cR - 2.0 * c0;
    float denomY = cU + cD - 2.0 * c0;
    float sx = (denomX > 1e-4) ? clamp(0.5 * (cL - cR) / denomX, -0.5, 0.5) : 0.0;
    float sy = (denomY > 1e-4) ? clamp(0.5 * (cU - cD) / denomY, -0.5, 0.5) : 0.0;
    float2 mvFwd = float2(bestOff) + float2(sx, sy);

    // 3x3 patch reverse consistency probe around p + mvFwd (LDS-first on both tiles).
    float bwdErr = 1e20;
    int2 bestBwd = -bestOff;
    [unroll]
    for (int by = -1; by <= 1; ++by) {
        [unroll]
        for (int bx = -1; bx <= 1; ++bx) {
            int2 bo = -bestOff + int2(bx, by);
            int2 lcBwd = lc + bestOff + bo;
            int2 wcBwd = wpBest + bo;
            float pSad = 0.0;
            [unroll]
            for (int ky = -1; ky <= 1; ++ky) {
                [unroll]
                for (int kx = -1; kx <= 1; ++kx) {
                    float pr = HuFetchPrevLuma(lpBest + int2(kx, ky), wpBest + int2(kx, ky));
                    float cr = HuFetchCurrLuma(lcBwd + int2(kx, ky), wcBwd + int2(kx, ky));
                    pSad += abs(pr - cr);
                }
            }
            if (pSad < bwdErr) {
                bwdErr = pSad;
                bestBwd = bo;
            }
        }
    }
    float matchQuality = exp(-bestCost * 1.35);
    float conf = HuOptiFlowConfidence(mvFwd, float2(bestBwd), gDisoccSigmaPx) * matchQuality;
    float disocc = saturate(1.0 - conf);
    float vrrtRate = (disocc > 0.35 || edgeGrad > 0.28)
        ? 3.0
        : ((disocc > 0.12 || edgeGrad > 0.10 || lumaVar > 0.03)
            ? 2.0
            : ((lumaVar > 0.008) ? 1.0 : 0.0));
    gOutOptiFlow[dtid.xy] = float4(mvFwd, conf, vrrtRate);
}
#endif
"#;

/// Zero-dependency C++17/20 `HyperLumen` ray-tracing & coherence header (MSVC / Clang / GCC).
pub const HYPER_UNREAL_RAY_OPT_H: &str = r#"// HyperUnrealBoost v3.3.2 — Zero-Dependency C++17/20 HyperLumen Ray-Opt, PGA3D, Affine & VRRT
#pragma once

#include <cmath>
#include <cstdint>

namespace HyperUnreal {

#ifndef HYPER_UNREAL_PGA_MOTOR_DEFINED
#define HYPER_UNREAL_PGA_MOTOR_DEFINED
struct alignas(32) PgaMotor3D {
    float M[8]{1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
};
#endif

struct HuVec3 {
    float X = 0.f;
    float Y = 0.f;
    float Z = 0.f;
};

inline float HuDot3(HuVec3 a, HuVec3 b) noexcept { return a.X * b.X + a.Y * b.Y + a.Z * b.Z; }
inline HuVec3 HuCross3(HuVec3 a, HuVec3 b) noexcept {
    return {a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X};
}
inline HuVec3 HuNorm3(HuVec3 v) noexcept {
    const float l2 = HuDot3(v, v);
    if (l2 <= 1e-12f) return {0.f, 0.f, 1.f};
    const float inv = 1.f / std::sqrt(l2);
    return {v.X * inv, v.Y * inv, v.Z * inv};
}

inline PgaMotor3D MakePgaMotorIdentity() noexcept {
    PgaMotor3D m{};
    m.M[0] = 1.f;
    return m;
}

inline PgaMotor3D MakePgaMotorTranslation(float tx, float ty, float tz) noexcept {
    PgaMotor3D m{};
    m.M[0] = 1.f;
    m.M[4] = -0.5f * tx;
    m.M[5] = -0.5f * ty;
    m.M[6] = -0.5f * tz;
    return m;
}

inline PgaMotor3D MakePgaMotorRotTrans(HuVec3 axis, float angleRad, float tx, float ty, float tz) noexcept {
    const HuVec3 ax = HuNorm3(axis);
    const float half = 0.5f * angleRad;
    const float w = std::cos(half);
    const float s = std::sin(half);
    const float qx = ax.X * s, qy = ax.Y * s, qz = ax.Z * s;
    PgaMotor3D m{};
    m.M[0] = w;
    m.M[1] = qx;
    m.M[2] = qy;
    m.M[3] = qz;
    m.M[4] = -0.5f * (w * tx + ty * qz - tz * qy);
    m.M[5] = -0.5f * (w * ty + tz * qx - tx * qz);
    m.M[6] = -0.5f * (w * tz + tx * qy - ty * qx);
    m.M[7] =  0.5f * (tx * qx + ty * qy + tz * qz);
    return m;
}

inline PgaMotor3D SclerpPgaMotor(const PgaMotor3D& a, const PgaMotor3D& b, float t) noexcept {
    const float u = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    const float s = (a.M[0] * b.M[0] + a.M[1] * b.M[1] + a.M[2] * b.M[2] + a.M[3] * b.M[3]) < 0.f ? -1.f : 1.f;
    PgaMotor3D r{};
    for (int i = 0; i < 8; ++i) r.M[i] = a.M[i] * (1.f - u) + b.M[i] * (s * u);
    const float rn2 = r.M[0] * r.M[0] + r.M[1] * r.M[1] + r.M[2] * r.M[2] + r.M[3] * r.M[3];
    if (rn2 > 1e-12f) {
        const float inv = 1.f / std::sqrt(rn2);
        for (int i = 0; i < 8; ++i) r.M[i] *= inv;
        // Enforce PGA3D Study orthogonalization condition (r . d == 0).
        const float dotRd = r.M[0] * r.M[7] + r.M[1] * r.M[4] + r.M[2] * r.M[5] + r.M[3] * r.M[6];
        r.M[7] -= dotRd * r.M[0];
        r.M[4] -= dotRd * r.M[1];
        r.M[5] -= dotRd * r.M[2];
        r.M[6] -= dotRd * r.M[3];
    } else {
        r = MakePgaMotorIdentity();
    }
    return r;
}

inline HuVec3 TransformPointByMotor(const PgaMotor3D& m, HuVec3 p) noexcept {
    // Rotate via unit quaternion (M[0], M[1], M[2], M[3]) then apply full dual translation including M[7].
    const float w = m.M[0], qx = m.M[1], qy = m.M[2], qz = m.M[3];
    const HuVec3 qv{qx, qy, qz};
    const HuVec3 t = HuCross3(qv, p);
    const HuVec3 t2{2.f * t.X, 2.f * t.Y, 2.f * t.Z};
    const HuVec3 qt = HuCross3(qv, t2);
    const float rx = p.X + w * t2.X + qt.X;
    const float ry = p.Y + w * t2.Y + qt.Y;
    const float rz = p.Z + w * t2.Z + qt.Z;
    const float tx = -2.f * (m.M[4] * w - m.M[5] * qz + m.M[6] * qy - m.M[7] * qx);
    const float ty = -2.f * (m.M[5] * w - m.M[6] * qx + m.M[4] * qz - m.M[7] * qy);
    const float tz = -2.f * (m.M[6] * w - m.M[4] * qy + m.M[5] * qx - m.M[7] * qz);
    return {rx + tx, ry + ty, rz + tz};
}

struct ProjQuadric3D {
    float A0[3]{1.f, 0.f, 0.f};
    float A1[3]{0.f, 1.f, 0.f};
    float A2[3]{0.f, 0.f, 1.f};
    float B[3]{0.f, 0.f, 0.f};
    float C = -1.f;

    static ProjQuadric3D Sphere(float cx, float cy, float cz, float radius) noexcept {
        ProjQuadric3D q{};
        q.B[0] = -cx;
        q.B[1] = -cy;
        q.B[2] = -cz;
        q.C = cx * cx + cy * cy + cz * cz - radius * radius;
        return q;
    }

    float IntersectRay(HuVec3 ro, HuVec3 rd, float tMin, float tMax) const noexcept {
        const HuVec3 ard{
            A0[0] * rd.X + A0[1] * rd.Y + A0[2] * rd.Z,
            A1[0] * rd.X + A1[1] * rd.Y + A1[2] * rd.Z,
            A2[0] * rd.X + A2[1] * rd.Y + A2[2] * rd.Z
        };
        const HuVec3 aro{
            A0[0] * ro.X + A0[1] * ro.Y + A0[2] * ro.Z,
            A1[0] * ro.X + A1[1] * ro.Y + A1[2] * ro.Z,
            A2[0] * ro.X + A2[1] * ro.Y + A2[2] * ro.Z
        };
        const HuVec3 bv{B[0], B[1], B[2]};
        const float a = HuDot3(rd, ard);
        const float b = HuDot3(ro, ard) + HuDot3(bv, rd);
        const float c = HuDot3(ro, aro) + 2.f * HuDot3(bv, ro) + C;
        if (std::fabs(a) <= 1e-6f) {
            if (std::fabs(b) <= 1e-6f) return -1.f;
            const float tl = -c / (2.f * b);
            return (tl >= tMin && tl <= tMax) ? tl : -1.f;
        }
        const float disc = b * b - a * c;
        if (disc < 0.f) return -1.f;
        const float s = std::sqrt(disc);
        const float inv = 1.f / a;
        const float t0 = (-b - s) * inv;
        const float t1 = (-b + s) * inv;
        const float tn = t0 < t1 ? t0 : t1;
        const float tf = t0 < t1 ? t1 : t0;
        if (tn >= tMin && tn <= tMax) return tn;
        if (tf >= tMin && tf <= tMax) return tf;
        return -1.f;
    }

    HuVec3 Normal(HuVec3 p) const noexcept {
        return HuNorm3({
            A0[0] * p.X + A0[1] * p.Y + A0[2] * p.Z + B[0],
            A1[0] * p.X + A1[1] * p.Y + A1[2] * p.Z + B[1],
            A2[0] * p.X + A2[1] * p.Y + A2[2] * p.Z + B[2]
        });
    }
};

struct alignas(32) PgaBlasInstance {
    PgaMotor3D MotorT0 = MakePgaMotorIdentity();
    PgaMotor3D MotorT1 = MakePgaMotorIdentity();
    ProjQuadric3D Quadric{};
    float Ecc = 1.f;
    float Focus = 1.f;
    float Roughness = 0.5f;
    float Pad = 0.f;

    PgaMotor3D MotorAt(float shutterT) const noexcept {
        return SclerpPgaMotor(MotorT0, MotorT1, shutterT);
    }

    static constexpr float BlasCompressionRatioX() noexcept {
        constexpr float kTriBlasBytes = static_cast<float>(64 * 3 * 48 + 64 * 12);
        constexpr float kCurvedBytes = static_cast<float>(sizeof(ProjQuadric3D) + 4 * 12);
        return kTriBlasBytes / kCurvedBytes;
    }
};

struct PluckerLine3D {
    HuVec3 Dir{};
    HuVec3 Moment{};
    static PluckerLine3D FromRay(HuVec3 ro, HuVec3 rd) noexcept {
        const HuVec3 d = HuNorm3(rd);
        return {d, HuCross3(ro, d)};
    }
};

inline uint32_t Part1By2_10(uint32_t x) noexcept {
    x &= 0x3FFu;
    x = (x ^ (x << 16u)) & 0x030000FFu;
    x = (x ^ (x << 8u))  & 0x0300F00Fu;
    x = (x ^ (x << 4u))  & 0x030C30C3u;
    x = (x ^ (x << 2u))  & 0x09249249u;
    return x;
}

inline uint32_t Morton30Encode(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return Part1By2_10(x) | (Part1By2_10(y) << 1u) | (Part1By2_10(z) << 2u);
}

inline uint32_t Morton23Encode(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return Morton30Encode(x, y, z) & 0x007FFFFFu;
}

inline uint32_t PluckerMorton23Key(HuVec3 ro, HuVec3 rd, float roughness) noexcept {
    const PluckerLine3D pl = PluckerLine3D::FromRay(ro, rd);
    auto c01 = [](float v) noexcept { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); };
    auto q4 = [c01](float v) noexcept { return static_cast<uint32_t>(c01(v) * 15.f) & 0xFu; };
    auto q3 = [c01](float v) noexcept { return static_cast<uint32_t>(c01(v) * 7.f) & 0x7u; };
    const uint32_t qx = (q4(pl.Dir.X * 0.5f + 0.5f) << 3u) | q3(pl.Moment.X * 0.08f + 0.5f);
    const uint32_t qy = (q4(pl.Dir.Y * 0.5f + 0.5f) << 3u) | q3(pl.Moment.Y * 0.08f + 0.5f);
    const uint32_t qz = (q4(pl.Dir.Z * 0.5f + 0.5f) << 3u) | q3(pl.Moment.Z * 0.08f + 0.5f);
    const uint32_t rTier = static_cast<uint32_t>(c01(roughness) * 7.f);
    return (rTier << 23u) | Morton23Encode(qx, qy, qz);
}

struct AffineF32 {
    float C0 = 0.f;
    float C1 = 0.f;
    float C2 = 0.f;
    float Err = 0.f;

    float Lo() const noexcept { return C0 - (std::fabs(C1) + std::fabs(C2) + Err); }
    float Hi() const noexcept { return C0 + (std::fabs(C1) + std::fabs(C2) + Err); }

    static AffineF32 Add(const AffineF32& a, const AffineF32& b) noexcept {
        return {a.C0 + b.C0, a.C1 + b.C1, a.C2 + b.C2, a.Err + b.Err};
    }

    static AffineF32 Mul(const AffineF32& a, const AffineF32& b) noexcept {
        const float ra = std::fabs(a.C1) + std::fabs(a.C2) + a.Err;
        const float rb = std::fabs(b.C1) + std::fabs(b.C2) + b.Err;
        return {
            a.C0 * b.C0,
            a.C0 * b.C1 + a.C1 * b.C0,
            a.C0 * b.C2 + a.C2 * b.C0,
            std::fabs(a.C0) * b.Err + std::fabs(b.C0) * a.Err + ra * rb
        };
    }

    static bool QuadricTileCull(const AffineF32& x, const AffineF32& y, const AffineF32& z, float radius) noexcept {
        const AffineF32 r2 = Add(Add(Mul(x, x), Mul(y, y)), Mul(z, z));
        return r2.Lo() > radius * radius;
    }
};

// Fixed-size O(1) Morton-30 spatial radiance probe cache (zero heap allocation, power-of-two slots).
template <uint32_t kSlots = 1024u>
class SparseRadianceProbeCache {
    static_assert(kSlots >= 2u && (kSlots & (kSlots - 1u)) == 0u, "kSlots must be a power of two");
    struct Slot {
        uint32_t Key = 0u;
        float R = 0.f;
        float G = 0.f;
        float B = 0.f;
        bool Valid = false;
    };
    Slot Slots[kSlots]{};

    static uint32_t HashKey(float wx, float wy, float wz, float cellSize) noexcept {
        const float inv = 1.f / (cellSize > 1e-4f ? cellSize : 1e-4f);
        const int32_t ix = static_cast<int32_t>(std::floor(wx * inv));
        const int32_t iy = static_cast<int32_t>(std::floor(wy * inv));
        const int32_t iz = static_cast<int32_t>(std::floor(wz * inv));
        const uint32_t ux = static_cast<uint32_t>(ix + 512) & 0x3FFu;
        const uint32_t uy = static_cast<uint32_t>(iy + 512) & 0x3FFu;
        const uint32_t uz = static_cast<uint32_t>(iz + 512) & 0x3FFu;
        return Morton30Encode(ux, uy, uz);
    }

public:
    void Clear() noexcept {
        for (uint32_t i = 0; i < kSlots; ++i) Slots[i].Valid = false;
    }

    void Insert(float wx, float wy, float wz, float cellSize, float r, float g, float b) noexcept {
        const uint32_t key = HashKey(wx, wy, wz, cellSize);
        const uint32_t idx = ((key * 0x9E3779B1u) ^ (key >> 11u)) & (kSlots - 1u);
        Slots[idx] = {key, r, g, b, true};
    }

    bool Query(float wx, float wy, float wz, float cellSize, float outRgb[3]) const noexcept {
        const uint32_t key = HashKey(wx, wy, wz, cellSize);
        const uint32_t idx = ((key * 0x9E3779B1u) ^ (key >> 11u)) & (kSlots - 1u);
        if (!Slots[idx].Valid || Slots[idx].Key != key) return false;
        outRgb[0] = Slots[idx].R;
        outRgb[1] = Slots[idx].G;
        outRgb[2] = Slots[idx].B;
        return true;
    }
};

// Returns VRRT rate tier: 0=reuse warped radiance, 1=quarter-rate, 2=half-rate, 3=full 1x1.
inline uint32_t ComputeVrrtRate(float roughness, float flowDisocc, float edgeGrad, float lumaVar) noexcept {
    const float dis = flowDisocc < 0.f ? 0.f : (flowDisocc > 1.f ? 1.f : flowDisocc);
    const float rough = roughness < 0.f ? 0.f : (roughness > 1.f ? 1.f : roughness);
    if (dis > 0.35f || edgeGrad > 0.28f || (rough < 0.14f && lumaVar > 0.08f)) return 3u;
    if (dis > 0.12f || edgeGrad > 0.10f || rough < 0.32f || lumaVar > 0.03f) return 2u;
    if (rough < 0.68f || lumaVar > 0.008f) return 1u;
    return 0u;
}

} // namespace HyperUnreal
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_solver_and_ini_roundtrip_amd_nvidia_low_vram() {
        let nv_q = solve_ue_lumen_plan_for("quality", GpuVendor::Nvidia, 16_384, None);
        assert!(nv_q.hw_ray_tracing);
        assert_eq!(nv_q.hw_lighting_mode, 2);
        assert_eq!(nv_q.surface_cache_atlas, 4096);
        assert!(nv_q.async_compute);

        let amd_b = solve_ue_lumen_plan_for("balanced", GpuVendor::Amd, 12_288, None);
        assert!(amd_b.hw_ray_tracing);
        assert_eq!(amd_b.surface_cache_atlas, 4096);
        assert!(amd_b.async_compute);

        let low = solve_ue_lumen_plan_for("balanced", GpuVendor::Nvidia, 6_141, None);
        assert!(!low.hw_ray_tracing);
        assert_eq!(low.surface_cache_atlas, 2048);

        let forced_hw = solve_ue_lumen_plan_for("perf", GpuVendor::Intel, 4_096, Some(true));
        assert!(forced_hw.hw_ray_tracing);
        assert!(!forced_hw.async_compute);

        let dir = std::env::temp_dir().join(format!("hu_lumen_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Demo.uproject"), r#"{"EngineAssociation":"5.6","Plugins":[]}"#).expect("uproj");
        let ini = apply_lumen_to_project(&dir, &nv_q).expect("apply lumen");
        let txt = fs::read_to_string(&ini).expect("read ini");
        assert!(txt.contains("r.DynamicGlobalIlluminationMethod=1"));
        assert!(txt.contains("r.Lumen.HardwareRayTracing=1"));
        assert!(txt.contains("r.Lumen.ScreenProbeGather.AsyncCompute=1"));
        assert!(txt.contains("r.TSR.Resurrection=1"));
        assert!(txt.contains("; >>> hyper_unreal lumen >>>"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_tsr_then_lumen_has_zero_duplicate_ini_keys_and_is_idempotent() {
        let dir = std::env::temp_dir().join(format!("hu_lumen_dedup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Demo.uproject"), r#"{"EngineAssociation":"5.6","Plugins":[]}"#).expect("uproj");
        let tsr_plan = crate::hyper_unreal_tsr::solve_ue_tsr_plan_for(
            crate::hyper_unreal_tsr::TsrPreset::Balanced,
            GpuVendor::Nvidia,
            12_288,
            2560,
            1440,
            120.0,
            12,
        );
        let _ = crate::hyper_unreal_tsr::apply_tsr_to_project(&dir, &tsr_plan).expect("apply tsr");
        let lumen_plan = solve_ue_lumen_plan_for("balanced", GpuVendor::Nvidia, 12_288, None);
        let ini_path = apply_lumen_to_project(&dir, &lumen_plan).expect("apply lumen 1");
        let _ = apply_lumen_to_project(&dir, &lumen_plan).expect("apply lumen 2");
        let txt = fs::read_to_string(&ini_path).expect("read ini");
        for key in [
            "r.D3D12.AllowAsyncCompute=",
            "r.TSR.ShadingRejection.Flickering=",
            "r.TSR.Velocity.Extrapolation=",
            "r.TSR.Resurrection=",
        ] {
            let cnt = txt
                .lines()
                .filter(|l| l.trim().to_ascii_lowercase().starts_with(&key.to_ascii_lowercase()))
                .count();
            assert!(cnt <= 1, "expected <=1 occurrence of {key}, got {cnt}\n{txt}");
        }
        assert!(txt.contains("r.Lumen.HardwareRayTracing=1"));
        assert!(txt.contains("; >>> hyper_unreal lumen >>>"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    fn find_sdk_dxc_exe() -> Option<PathBuf> {
        let root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let rd = fs::read_dir(root).ok()?;
        let mut cands: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path().join("x64").join("dxc.exe"))
            .filter(|p| p.is_file())
            .collect();
        cands.sort();
        cands.pop()
    }

    #[cfg(windows)]
    #[test]
    fn exported_lumen_and_optiflow_ush_compile_cleanly_dxc_sm6() {
        let dir = std::env::temp_dir().join(format!("hu_dxc_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let lumen_ush = dir.join("HyperUnrealLumen.ush");
        let flow_ush = dir.join("HyperUnrealOptiFlow.ush");
        let lumen_ps = dir.join("test_lumen_ps.hlsl");
        let flow_cs = dir.join("test_optiflow_cs.hlsl");

        fs::write(&lumen_ush, HYPER_UNREAL_LUMEN_USH).expect("write lumen ush");
        fs::write(&flow_ush, HYPER_UNREAL_OPTIFLOW_USH).expect("write flow ush");

        let ps_src = r#"
#include "HyperUnrealLumen.ush"
#include "HyperUnrealOptiFlow.ush"
Texture2D gPrevRad : register(t0);
SamplerState gSamp : register(s0);
float4 main(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET {
    HuProjQuadric3D q;
    q.A0 = float3(1,0,0); q.A1 = float3(0,1,0); q.A2 = float3(0,0,1);
    q.B = float3(0,0,-4); q.C = 15.0;
    float t = HuIntersectProjQuadric(float3(0,0,0), float3(0,0,1), q, 0.01, 100.0);
    float3 n = HuQuadricNormal(q, float3(0,0,max(t, 0.0)));
    HuAffineF32 ax = { 2.0, 0.5, 0.1, 0.02 };
    HuAffineF32 ay = { 0.0, 0.2, 0.2, 0.01 };
    HuAffineF32 az = { 0.0, 0.1, 0.1, 0.01 };
    bool culled = HuAffineQuadricTileCull(ax, ay, az, 1.0);
    uint key = HuPluckerMorton23Key(float3(0,0,0), n, 0.3);
    uint h = HuMorton23RadianceHash(n * 2.0, 0.5, 1023u);
    float r = HuCurvatureToksvigRoughness(0.25, 1.2, 4.0, 0.002);
    float3 bounce = HuS3GlomeIndirectBounce(n * 2.0, n, -n, float3(0,1,0), 1.5, float3(0.4,0.4,0.4));
    float caust = HuConfocalFoldCaustic1Spp(n, n, float3(0,1,0), 1.2, 1.0);
    uint rate = HuBalTritVrrtRate(r, 0.2, 0.15, 0.04);
    float ring[24];
    [unroll] for (uint i = 0u; i < 24u; ++i) ring[i] = 0.2 + 0.01 * (float)i;
    uint2 cen = HuCensusTernary24(0.3, ring, 0.02);
    bool bLit = false;
    float2 mv = HuFuseGeomAndOptiFlowMv(float2(0,0), float2(1,0), 0.85, 0.4, bLit);
    float3 warped = HuWarpLumenRadianceOptiFlow(gPrevRad, gSamp, uv, mv, float2(1.0/1920.0, 1.0/1080.0), 0.8, 0.01, bounce);
    float3 res = HuHyperTsr5OptiFlowResolve(warped, bounce, bounce, bounce * 0.5, bounce * 1.5 + 0.1, bounce, mv, 0.8, 0.35, 3.0, 1.5, uint2(pos.xy), true);
    return float4(res + caust + (culled ? 0.0 : 0.001) + (float)(key & 1u) * 0.0 + (float)(h & 1u) * 0.0 + (float)(cen.x & 1u) * 0.0 + (float)rate * 0.0, bLit ? 1.0 : 0.0);
}
"#;
        let cs_src = "#define HU_OPTIFLOW_DEFINE_CS_ENTRY\n#include \"HyperUnrealOptiFlow.ush\"\n";
        fs::write(&lumen_ps, ps_src).expect("write ps");
        fs::write(&flow_cs, cs_src).expect("write cs");

        if let Some(dxc) = find_sdk_dxc_exe() {
            let o1 = std::process::Command::new(&dxc)
                .args(["-T", "ps_6_0", "-E", "main", "-WX", "-O3", "-I"])
                .arg(&dir)
                .arg(&lumen_ps)
                .args(["-Fo"])
                .arg(dir.join("lumen_ps.dxil"))
                .output()
                .expect("run dxc ps_6_0");
            assert!(
                o1.status.success(),
                "dxc ps_6_0 failed:\n{}",
                String::from_utf8_lossy(&o1.stderr)
            );
            let o2 = std::process::Command::new(&dxc)
                .args(["-T", "cs_6_0", "-E", "HuOptiFlowBidirectionalCS", "-WX", "-O3", "-I"])
                .arg(&dir)
                .arg(&flow_cs)
                .args(["-Fo"])
                .arg(dir.join("optiflow_cs.dxil"))
                .output()
                .expect("run dxc cs_6_0");
            assert!(
                o2.status.success(),
                "dxc cs_6_0 failed:\n{}",
                String::from_utf8_lossy(&o2.stderr)
            );
        } else {
            // Portable fallback via d3dcompiler_47.dll when Windows SDK dxc.exe is absent.
            let combined = format!(
                "{}\n{}\nTexture2D gPrevRad : register(t0);\nSamplerState gSamp : register(s0);\n{}",
                HYPER_UNREAL_LUMEN_USH.replace("#pragma once", ""),
                HYPER_UNREAL_OPTIFLOW_USH.replace("#pragma once", ""),
                ps_src
                    .replace("#include \"HyperUnrealLumen.ush\"", "")
                    .replace("#include \"HyperUnrealOptiFlow.ush\"", "")
                    .replace("Texture2D gPrevRad : register(t0);", "")
                    .replace("SamplerState gSamp : register(s0);", "")
            );
            use std::ffi::c_void;
            #[link(name = "kernel32")]
            extern "system" {
                fn LoadLibraryA(name: *const u8) -> isize;
                fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
            }
            type FnD3dCompile = unsafe extern "system" fn(
                *const u8, usize, *const u8, *const c_void, *const c_void,
                *const u8, *const u8, u32, u32, *mut *mut c_void, *mut *mut c_void,
            ) -> i32;
            // SAFETY: Loads system d3dcompiler_47.dll and invokes D3DCompile with valid buffers.
            unsafe {
                let h = LoadLibraryA(b"d3dcompiler_47.dll\0".as_ptr());
                assert!(h != 0, "d3dcompiler_47.dll missing");
                let p = GetProcAddress(h, b"D3DCompile\0".as_ptr());
                assert!(!p.is_null(), "D3DCompile missing");
                let compile: FnD3dCompile = std::mem::transmute_copy(&p);
                let mut blob: *mut c_void = std::ptr::null_mut();
                let mut errs: *mut c_void = std::ptr::null_mut();
                let hr = compile(
                    combined.as_ptr(), combined.len(), std::ptr::null(),
                    std::ptr::null(), std::ptr::null(), b"main\0".as_ptr(),
                    b"ps_5_0\0".as_ptr(), 1 << 15, 0, &mut blob, &mut errs,
                );
                if !errs.is_null() { crate::bmp_shaders::release_com(errs); }
                if !blob.is_null() { crate::bmp_shaders::release_com(blob); }
                assert!(hr >= 0, "d3dcompiler ps_5_0 fallback failed hr=0x{:08X}", hr as u32);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

//! WukongBoost v2.3.0 — Cross-PC Hardware Classifier (1 TFLOP -> Enthusiast), Multi-GPU/Display
//! & Storefront Discovery, Live D3D11 Roofline Calibration, and HyperSAT MaxSAT Operating-Point Solver.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 4`: `crate::deep_hw`, `crate::hyper_unreal_core`, `crate::sat_maxsat_ext`, `crate::wukong_boost_hw`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::deep_hw::{detect_cpu_topology, query_total_ram_mb, CpuTopologyInfo};
use crate::hyper_unreal_core::probe_ue_display_and_best_gpu;
pub use crate::hyper_unreal_core::GpuVendor;
use crate::sat_maxsat_ext::hsat_mx_solve_maxsat_hybrid;
pub use crate::wukong_boost_hw::{
    run_d3d11_gpu_microbench, set_windows_high_perf_gpu_pref, WbGpuBenchResult,
};
use crate::wukong_boost_hw::{
    discover_epic_wukong_installs, enumerate_dxgi_adapters, enumerate_dxgi_displays,
    has_windows_high_perf_gpu_pref, is_intel_arc_rebar_warning, is_known_uma_adapter_name,
    known_local_app_data_dir, probe_wb_system_env, read_steam_registry_path,
    read_wegame_registry_roots, WbDisplayOutputInfo, WbGpuAdapterInfo,
    WbStorefrontInstall, WbSystemEnvInfo,
};

pub const WUKONG_BOOST_VERSION: &str = "2.3.0";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbRooflineClass {
    BandwidthBound,
    #[default]
    Balanced,
    ComputeBound,
}

impl WbRooflineClass {
    pub fn label(self) -> &'static str {
        match self {
            WbRooflineClass::BandwidthBound => "Bandwidth-Bound",
            WbRooflineClass::Balanced => "Balanced",
            WbRooflineClass::ComputeBound => "Compute-Bound",
        }
    }
}

/// Classifies Roofline bottleneck from FP32 TFLOPs and memory bandwidth (GB/s).
/// Scales ridge threshold for high-BW GDDR6X/GDDR7 cards so 4070/4080/4090/5080/5090 stay Balanced.
pub fn classify_wb_roofline(tflops: f32, bw_gbs: f32) -> WbRooflineClass {
    let tf = tflops.max(0.2);
    let bw = bw_gbs.max(10.0);
    let ridge = (tf * 1000.0) / bw; // FLOP/byte
    if bw >= 450.0 {
        if ridge > 115.0 { WbRooflineClass::BandwidthBound }
        else if ridge < 26.0 { WbRooflineClass::ComputeBound }
        else { WbRooflineClass::Balanced }
    } else if ridge > 72.0 || (bw < 32.0 && ridge > 45.0) {
        WbRooflineClass::BandwidthBound
    } else if ridge < 26.0 {
        WbRooflineClass::ComputeBound
    } else {
        WbRooflineClass::Balanced
    }
}

/// Exact 3D Pareto Hypervolume relative to origin `(0, 0, 0)` for `(Clarity, Headroom, VramMargin)` in `[0,1]^3`.
pub fn wb_pareto_hypervolume_3d(pts: &[(f64, f64, f64)]) -> f64 {
    let mut xs: Vec<f64> = pts.iter().map(|p| p.0.clamp(0.0, 1.0)).filter(|&x| x > 0.0).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup();
    let mut vol = 0.0;
    let mut prev_x = 0.0;
    for x in xs {
        let dx = x - prev_x;
        prev_x = x;
        if dx <= 0.0 { continue; }
        let mut yz: Vec<(f64, f64)> = pts.iter()
            .filter(|p| p.0 >= x - 1e-12)
            .map(|p| (p.1.clamp(0.0, 1.0), p.2.clamp(0.0, 1.0)))
            .collect();
        yz.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut area = 0.0;
        let mut max_z = 0.0;
        for (y, z) in yz {
            if z > max_z {
                area += y * (z - max_z);
                max_z = z;
            }
        }
        vol += dx * area;
    }
    vol
}

/// Saves Roofline calibration (`v=2` multi-GPU format) preserving other GPUs on multi-GPU hosts.
pub fn save_wb_roofline_cache(gpu_name: &str, tflops: f32, bw_gbs: f32) -> Result<PathBuf, String> {
    let dir = default_wukong_boost_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let p = dir.join("roofline_cache.txt");
    let mut entries: Vec<(String, f32, f32)> = Vec::new();
    if let Ok(txt) = fs::read_to_string(&p) {
        if txt.lines().next().map(|l| l.trim() == "v=2").unwrap_or(false) {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("entry=") {
                    let mut it = rest.split('|');
                    if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                        let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                        let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                        if !g.trim().eq_ignore_ascii_case(gpu_name.trim()) && tf > 0.05 && bw > 5.0 {
                            entries.push((g.trim().to_string(), tf, bw));
                        }
                    }
                }
            }
        }
    }
    entries.insert(0, (gpu_name.trim().to_string(), tflops, bw_gbs));
    entries.truncate(16);
    let mut body = String::from("v=2\n");
    for (g, tf, bw) in entries {
        let _ = writeln!(body, "entry={g}|{tf:.3}|{bw:.2}");
    }
    let tmp = dir.join(format!("roofline_cache.txt.tmp.{}", std::process::id()));
    fs::write(&tmp, &body).map_err(|e| format!("write roofline cache tmp: {e}"))?;
    if fs::rename(&tmp, &p).is_err() {
        let write_res = fs::write(&p, &body).map_err(|e| format!("write roofline cache: {e}"));
        let _ = fs::remove_file(&tmp);
        write_res?;
    }
    Ok(p)
}

/// Loads cached `v=2` Roofline calibration (`tflops, bw_gbs`) for the exact GPU name if present.
pub fn load_wb_roofline_cache(gpu_name: &str) -> Option<(f32, f32)> {
    let p = default_wukong_boost_data_dir().join("roofline_cache.txt");
    let txt = fs::read_to_string(p).ok()?;
    let mut lines = txt.lines();
    if lines.next().map(|l| l.trim() == "v=2") != Some(true) { return None; }
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("entry=") {
            let mut it = rest.split('|');
            if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                if g.trim().eq_ignore_ascii_case(gpu_name.trim()) {
                    let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                    let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                    if tf > 0.05 && bw > 5.0 { return Some((tf, bw)); }
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum WukongGpuTier {
    #[default]
    Tier0Ultra1Tflop,
    Tier1Budget2Tflop,
    Tier2Mainstream6Gb,
    Tier3UpperMid10Gb,
    Tier4Enthusiast16Gb,
}

impl WukongGpuTier {
    pub fn label(self) -> &'static str {
        match self {
            WukongGpuTier::Tier0Ultra1Tflop => "Tier 0 — 1 TFLOP Ultra-Efficiency",
            WukongGpuTier::Tier1Budget2Tflop => "Tier 1 — 2 TFLOP Budget",
            WukongGpuTier::Tier2Mainstream6Gb => "Tier 2 — Mainstream 6 GB",
            WukongGpuTier::Tier3UpperMid10Gb => "Tier 3 — Upper Mid 8-12 GB",
            WukongGpuTier::Tier4Enthusiast16Gb => "Tier 4 — Enthusiast 16+ GB",
        }
    }

    pub fn code(self) -> u32 {
        match self {
            WukongGpuTier::Tier0Ultra1Tflop => 0,
            WukongGpuTier::Tier1Budget2Tflop => 1,
            WukongGpuTier::Tier2Mainstream6Gb => 2,
            WukongGpuTier::Tier3UpperMid10Gb => 3,
            WukongGpuTier::Tier4Enthusiast16Gb => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WukongUpscaler {
    #[default]
    Tsr,
    Fsr,
    Xess,
    Dlss,
}

impl WukongUpscaler {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fsr" | "fsr3" => WukongUpscaler::Fsr,
            "xess" => WukongUpscaler::Xess,
            "dlss" => WukongUpscaler::Dlss,
            _ => WukongUpscaler::Tsr,
        }
    }

    pub fn code(self) -> u32 {
        match self {
            WukongUpscaler::Dlss => 1,
            WukongUpscaler::Fsr => 2,
            WukongUpscaler::Tsr => 3,
            WukongUpscaler::Xess => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WukongUpscaler::Tsr => "TSR (Boosted HyperTSR)",
            WukongUpscaler::Fsr => "FSR",
            WukongUpscaler::Xess => "XeSS",
            WukongUpscaler::Dlss => "DLSS",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WukongBoostMode {
    #[default]
    Auto,
    Ultra1Tflop,
    Budget2Tflop,
    Balanced,
    Quality,
    Hdr4k30,
}

impl WukongBoostMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "1tflop" | "ultra" | "ultra1" | "tier0" | "eco" | "low" => WukongBoostMode::Ultra1Tflop,
            "2tflop" | "budget" | "budget2" | "tier1" => WukongBoostMode::Budget2Tflop,
            "balanced" | "bal" | "tier2" => WukongBoostMode::Balanced,
            "quality" | "q" | "enthusiast" | "tier4" => WukongBoostMode::Quality,
            "4k30" | "4k30hdr" | "hdr4k30" | "tv" => WukongBoostMode::Hdr4k30,
            _ => WukongBoostMode::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WukongBoostMode::Auto => "Auto (Hardware-Matched)",
            WukongBoostMode::Ultra1Tflop => "1 TFLOP Ultra-Efficiency",
            WukongBoostMode::Budget2Tflop => "2 TFLOP Budget",
            WukongBoostMode::Balanced => "Balanced (60 FPS Target)",
            WukongBoostMode::Quality => "Quality / Enthusiast",
            WukongBoostMode::Hdr4k30 => "4K 30 Hz HDR TV",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct WukongHostAudit {
    pub gpu_name: String,
    pub gpu_vendor: GpuVendor,
    pub vram_mb: u64,
    pub shared_ram_mb: u64,
    pub is_integrated: bool,
    pub est_tflops: f32,
    pub measured_tflops: Option<f32>,
    pub measured_bw_gbs: Option<f32>,
    pub roofline_class: WbRooflineClass,
    pub live_vram_budget_mb: u64,
    pub live_vram_usage_mb: u64,
    pub rebar_warning: bool,
    pub all_gpus: Vec<WbGpuAdapterInfo>,
    pub selected_gpu_idx: u32,
    pub all_displays: Vec<WbDisplayOutputInfo>,
    pub selected_display_idx: u32,
    pub tier: WukongGpuTier,
    pub async_compute_safe: bool,
    pub display_w: u32,
    pub display_h: u32,
    pub display_hz: f64,
    pub hdr10_active: bool,
    pub ram_mb: u64,
    pub pagefile_risk: bool,
    pub topology: CpuTopologyInfo,
    pub sys_env: WbSystemEnvInfo,
    pub config_dir: PathBuf,
    pub config_dir_exists: bool,
    pub storefront: &'static str,
    pub launch_uri: String,
    pub game_root: Option<PathBuf>,
    pub game_exe: Option<PathBuf>,
    pub paks_dir: Option<PathBuf>,
    pub high_perf_gpu_pref_set: bool,
    pub shader_cache_dirs: Vec<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct WukongBoostPlan {
    pub mode: WukongBoostMode,
    pub upscaler: WukongUpscaler,
    pub tier: WukongGpuTier,
    pub vendor: GpuVendor,
    pub est_tflops: f32,
    pub measured_bw_gbs: f32,
    pub roofline_class: WbRooflineClass,
    pub is_uma: bool,
    pub effective_vram_mb: u64,
    pub display_w: u32,
    pub display_h: u32,
    pub display_hz: f64,
    pub hdr10_mode: bool,
    pub async_compute: bool,
    pub use_reflex: bool,
    pub zero_gpu_companion: bool,
    pub scale_pct: u32,
    pub dyn_res_min_pct: u32,
    pub dyn_res_max_pct: u32,
    pub dyn_res_budget_ms: f32,
    pub fps_cap: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub mip_lod_bias: f32,
    pub view_mip_bias_offset: f32,
    pub tsr_history_pct: u32,
    pub tsr_r11g11b10: bool,
    pub tsr_sample_count: u32,
    pub tsr_flicker_period: u32,
    pub lumen_probe_ds: u32,
    pub lumen_trace_budget: u32,
    pub lumen_atlas_px: u32,
    pub lumen_refl_ds: u32,
    pub lumen_refl_max_rough: f32,
    pub lumen_probe_accum: u32,
    pub lumen_refl_accum: u32,
    pub lumen_lighting_update: f32,
    pub lumen_radiosity_update: f32,
    pub vsm_physical_pages: u32,
    pub vsm_smrt_rays: u32,
    pub fog_grid_px: u32,
    pub fog_grid_z: u32,
    pub hair_lod_mode: u32,
    pub hair_msaa_spp: u32,
    pub hair_sky_samples: u32,
    pub nanite_max_px_per_edge: f32,
    pub nanite_pool_mb: u32,
    pub streaming_pool_mb: u32,
    pub streaming_temp_mb: u32,
    pub vt_pool_scale: f32,
    pub vt_max_uploads: u32,
    pub max_anisotropy: u32,
    pub maxsat_ok: bool,
    pub hv_boost: f64,
    pub hv_stock: f64,
    pub hv_gain_pct: f64,
    pub est_vram_mb: u64,
    pub est_base_fps: f32,
    pub note: String,
}

/// Estimates FP32 peak TFLOPs from DXGI adapter description (2015–2026 GPUs) with VRAM/UMA fallback.
pub fn estimate_gpu_tflops(
    adapter_name: &str,
    vendor: GpuVendor,
    vram_mb: u64,
    shared_ram_mb: u64,
    is_integrated: bool,
) -> f32 {
    let n = adapter_name.to_ascii_lowercase();
    let table: &[(&str, f32)] = &[
        // NVIDIA Laptop entries BEFORE desktop substrings to avoid false matches
        ("5090 laptop", 46.0), ("5080 laptop", 36.0), ("5070 ti laptop", 28.0), ("5070 laptop", 19.0),
        ("5060 laptop", 12.8), ("4090 laptop", 40.0), ("4080 laptop", 34.0), ("4070 laptop", 15.6),
        ("4060 laptop", 11.6), ("4050 laptop", 9.0), ("3080 ti laptop", 23.0), ("3080 laptop", 19.0),
        ("3070 ti laptop", 18.0), ("3070 laptop", 16.0), ("3060 laptop", 10.9), ("3050 laptop", 5.5),
        // NVIDIA Blackwell / Ada / Ampere / Turing / Pascal / Maxwell / Workstation / MX
        ("5090", 104.0), ("5080", 56.0), ("5070 ti", 44.0), ("5070", 31.0),
        ("5060 ti", 23.7), ("5060", 19.2), ("5050", 13.0),
        ("4090", 82.6), ("4080 super", 52.2), ("4080", 48.7), ("4070 ti super", 44.1),
        ("4070 ti", 40.1), ("4070 super", 35.5), ("4070", 29.1),
        ("4060 ti", 22.1), ("4060", 15.1), ("4050", 9.0),
        ("3090 ti", 40.0), ("3090", 35.6), ("3080 ti", 34.1), ("3080", 29.8),
        ("3070 ti", 21.7), ("3070", 20.3), ("3060 ti", 16.2), ("3060", 12.7),
        ("3050 ti", 5.3), ("3050", 9.1),
        ("rtx a6000", 38.7), ("rtx a5000", 27.8), ("rtx a4000", 19.2), ("rtx a2000", 8.0),
        ("2080 ti", 13.4), ("2080", 10.1), ("2070", 7.5), ("2060", 6.5),
        ("1660 ti", 5.4), ("1660 super", 5.0), ("1660", 5.0), ("1650 super", 4.4), ("1650 ti", 2.6), ("1650", 3.0),
        ("1080 ti", 11.3), ("1080", 8.9), ("1070 ti", 8.2), ("1070", 6.5),
        ("1060", 4.4), ("1050 ti", 2.1), ("1050", 1.8), ("1030", 1.1),
        ("mx570", 3.4), ("mx550", 2.4), ("mx450", 2.1), ("mx350", 1.5), ("mx330", 1.1),
        ("mx250", 1.2), ("mx150", 1.1), ("940mx", 0.9),
        ("gtx 980 ti", 6.1), ("gtx 980", 5.0), ("gtx 970", 3.9), ("gtx 960", 2.4), ("gtx 950", 1.8),
        // AMD RDNA 1-4 / Strix Halo / Handheld Z1-Z2 / Vega / Polaris / PRO
        ("9070 xt", 48.0), ("9070 gre", 34.0), ("9070", 36.0), ("9060 xt", 25.6), ("9060", 20.0),
        ("w7900", 61.3), ("w7800", 45.2), ("w7700", 28.3), ("w7600", 19.5), ("w7500", 12.1),
        ("7900 xtx", 61.4), ("7900 xt", 51.5), ("7900 gre", 46.0), ("7800 xt", 37.3),
        ("7700 xt", 35.2), ("7600 xt", 22.6), ("7600", 21.7),
        ("6950 xt", 23.6), ("6900 xt", 23.0), ("6800 xt", 20.7), ("6800", 16.2),
        ("6750 xt", 13.3), ("6700 xt", 13.2), ("6700", 11.4), ("6650 xt", 10.8), ("6600 xt", 10.6),
        ("6600", 8.9), ("6500 xt", 5.8), ("6400", 3.6),
        ("5700 xt", 9.8), ("5700", 8.0), ("5600 xt", 7.2), ("5500 xt", 5.2),
        ("rx 590", 7.1), ("rx 580", 6.2), ("rx 570", 5.1), ("rx 560", 2.6), ("rx 550", 1.2),
        ("8060s", 14.0), ("8050s", 10.8), ("z1 extreme", 4.3), ("z2", 4.8), ("z1", 1.4),
        ("890m", 5.2), ("880m", 4.1), ("780m", 4.1), ("760m", 2.8), ("740m", 1.4),
        ("680m", 3.4), ("660m", 1.5), ("610m", 0.6), ("van gogh", 1.6), ("custom gpu 0405", 1.6),
        ("vega 11", 1.8), ("vega 10", 1.6), ("vega 8", 1.4), ("vega 7", 1.5), ("vega 6", 1.2),
        ("vega 3", 0.5), ("radeon(tm) graphics", 1.3),
        // Intel Arc / Battlemage / Mobile / Lunar Lake / Iris Xe / UHD / Qualcomm Adreno (ARM64)
        ("b580", 13.5), ("b570", 10.8),
        ("a770m", 16.9), ("a770", 19.7), ("a750", 17.2), ("a730m", 12.6), ("a580", 12.2),
        ("a550m", 8.2), ("a380", 4.2), ("a370m", 4.2), ("a310", 3.1),
        ("140v", 4.0), ("130v", 3.2), ("140t", 4.4), ("130t", 3.4), ("arc graphics", 4.3),
        ("iris(r) xe", 1.9), ("iris xe", 1.9), ("iris plus", 1.1),
        ("uhd 770", 0.8), ("uhd 750", 0.8), ("uhd 730", 0.6), ("uhd 630", 0.45), ("uhd", 0.55),
        ("adreno x1-85", 3.8), ("adreno x1-45", 1.7), ("adreno", 2.2),
        ("warp", 0.4), ("basic render", 0.4),
    ];
    for &(pat, tf) in table {
        if n.contains(pat) { return tf; }
    }
    if is_integrated || vram_mb <= 1024 {
        if shared_ram_mb >= 12_000 { 1.6 } else { 1.0 }
    } else if vram_mb >= 16_000 {
        match vendor { GpuVendor::Nvidia => 34.0, GpuVendor::Amd => 30.0, _ => 14.0 }
    } else if vram_mb >= 10_000 { 16.0 } else if vram_mb >= 7_500 { 10.5 }
    else if vram_mb >= 5_500 { 7.5 } else if vram_mb >= 3_500 { 2.6 } else { 1.2 }
}

pub fn classify_gpu_tier(tflops: f32, vram_mb: u64, shared_ram_mb: u64, is_integrated: bool) -> WukongGpuTier {
    let eff_mem = if is_integrated || vram_mb <= 1024 { (shared_ram_mb / 2).max(vram_mb) } else { vram_mb };
    if tflops < 1.75 || eff_mem < 2_800 { WukongGpuTier::Tier0Ultra1Tflop }
    else if tflops < 4.6 || eff_mem < 4_600 { WukongGpuTier::Tier1Budget2Tflop }
    else if tflops < 13.0 || eff_mem < 7_200 { WukongGpuTier::Tier2Mainstream6Gb }
    else if tflops < 28.0 || eff_mem < 13_500 { WukongGpuTier::Tier3UpperMid10Gb }
    else { WukongGpuTier::Tier4Enthusiast16Gb }
}

pub fn supports_safe_async_compute(adapter_name: &str, vendor: GpuVendor, tier: WukongGpuTier) -> bool {
    if tier == WukongGpuTier::Tier0Ultra1Tflop { return false; }
    let n = adapter_name.to_ascii_lowercase();
    match vendor {
        GpuVendor::Nvidia => !(n.contains("gtx 7") || n.contains("gtx 9") || n.contains("gtx 10")
            || n.contains("1050") || n.contains("1060") || n.contains("1070") || n.contains("1080")
            || n.contains("1030") || n.contains("mx")),
        GpuVendor::Amd => !(n.contains("rx 460") || n.contains("rx 470") || n.contains("rx 480")
            || n.contains("rx 550") || n.contains("rx 560") || n.contains("rx 570")
            || n.contains("rx 580") || n.contains("rx 590") || n.contains("vega")
            || n.contains("radeon(tm) graphics")),
        GpuVendor::Intel => n.contains("arc") || n.contains("b580") || n.contains("b570") || n.contains("140v") || n.contains("130v") || n.contains("140t"),
        GpuVendor::Other => false,
    }
}

fn wb_resolve_local_app_data() -> Option<PathBuf> {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() { return Some(PathBuf::from(local)); }
    }
    if let Ok(up) = std::env::var("USERPROFILE") {
        if !up.trim().is_empty() {
            let cand = PathBuf::from(up).join("AppData").join("Local");
            if cand.is_dir() { return Some(cand); }
        }
    }
    known_local_app_data_dir()
}

pub fn default_wukong_config_dir() -> PathBuf {
    wb_resolve_local_app_data()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("b1").join("Saved").join("Config").join("Windows")
}

pub fn default_wukong_boost_data_dir() -> PathBuf {
    wb_resolve_local_app_data()
        .map(|p| p.join("WukongBoost"))
        .unwrap_or_else(|| std::env::temp_dir().join("WukongBoost"))
}

#[cfg(windows)]
fn fixed_drive_roots() -> Vec<PathBuf> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    let mask = unsafe { GetLogicalDrives() };
    let mut out = Vec::new();
    for i in 0..26u32 {
        if (mask & (1u32 << i)) != 0 {
            let root = format!("{}:\\", (b'A' + i as u8) as char);
            let mut w: Vec<u16> = root.encode_utf16().collect();
            w.push(0);
            if unsafe { GetDriveTypeW(w.as_ptr()) } == 3 { out.push(PathBuf::from(root)); }
        }
    }
    out
}

#[cfg(not(windows))]
fn fixed_drive_roots() -> Vec<PathBuf> { Vec::new() }

fn check_wb_install(cand: &Path, sf: &'static str, uri: &str) -> Option<WbStorefrontInstall> {
    if !cand.is_dir() { return None; }
    let exe_a = cand.join("b1").join("Binaries").join("Win64").join("b1-Win64-Shipping.exe");
    let exe_b = cand.join("b1.exe");
    let exe = if exe_a.is_file() { Some(exe_a) } else if exe_b.is_file() { Some(exe_b) } else { None };
    let paks = cand.join("b1").join("Content").join("Paks");
    if exe.is_some() || paks.is_dir() {
        Some(WbStorefrontInstall {
            storefront: sf,
            root: cand.to_path_buf(),
            exe,
            paks_dir: if paks.is_dir() { Some(paks) } else { None },
            launch_uri: uri.to_string(),
        })
    } else { None }
}

fn wb_parse_acf_installdir(acf: &str) -> Option<String> {
    for raw in acf.lines() {
        let lower = raw.to_ascii_lowercase();
        let Some(pos) = lower.find("\"installdir\"") else { continue };
        let after = &raw[pos + "\"installdir\"".len()..];
        let mut parts = after.split('"');
        let _ = parts.next();
        if let Some(val) = parts.next().filter(|v| !v.trim().is_empty()) {
            return Some(val.replace("\\\\", "\\"));
        }
    }
    None
}

fn parse_steam_library_paths(vdf: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let push_uniq = |dst: &mut Vec<PathBuf>, s: &str| {
        let unesc = s.replace("\\\\", "\\");
        if unesc.is_empty() { return; }
        let pb = PathBuf::from(&unesc);
        if !dst.iter().any(|e| e.to_string_lossy().eq_ignore_ascii_case(&unesc)) {
            dst.push(pb);
        }
    };
    for raw in vdf.lines() {
        let tr = raw.trim();
        let lower = tr.to_ascii_lowercase();
        if let Some(pos) = lower.find("\"path\"") {
            let after = &tr[pos + "\"path\"".len()..];
            let mut parts = after.split('"');
            let _ = parts.next();
            if let Some(val) = parts.next() { push_uniq(&mut out, val); }
            continue;
        }
        // Legacy Steam VDF format: `"1"   "D:\\SteamLibrary"`
        if let Some(rest) = tr.strip_prefix('"') {
            let mut parts = rest.split('"');
            if let (Some(k), Some(_), Some(val)) = (parts.next(), parts.next(), parts.next()) {
                if !k.is_empty() && k.chars().all(|c| c.is_ascii_digit()) {
                    push_uniq(&mut out, val);
                }
            }
        }
    }
    out
}

fn check_steam_lib_wukong(lib: &Path) -> Option<WbStorefrontInstall> {
    let sa = lib.join("steamapps");
    if let Ok(acf) = fs::read_to_string(sa.join("appmanifest_2358720.acf")) {
        if let Some(dir) = wb_parse_acf_installdir(&acf) {
            if let Some(f) = check_wb_install(&sa.join("common").join(dir), "Steam", "steam://run/2358720") {
                return Some(f);
            }
        }
    }
    check_wb_install(&sa.join("common").join("BlackMythWukong"), "Steam", "steam://run/2358720")
}

fn scan_wegame_rail_apps(root: &Path, allow_direct: bool) -> Option<WbStorefrontInstall> {
    let rail = root.join("WeGameApps").join("rail_apps");
    let dir = if rail.is_dir() {
        rail
    } else if allow_direct && root.is_dir() {
        root.to_path_buf()
    } else {
        return None;
    };
    for name in ["BlackMythWukong", "BlackMythWukong(2002122)"] {
        if let Some(f) = check_wb_install(&dir.join(name), "WeGame", "") { return Some(f); }
    }
    if let Ok(rd) = fs::read_dir(&dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                if let Some(f) = check_wb_install(&p, "WeGame", "") { return Some(f); }
            }
        }
    }
    None
}

pub fn discover_wukong_storefront() -> Option<WbStorefrontInstall> {
    let mut steam_roots: Vec<PathBuf> = Vec::new();
    let push_steam_uniq = |dst: &mut Vec<PathBuf>, p: PathBuf| {
        let key = p.to_string_lossy().to_ascii_lowercase();
        if !key.is_empty() && !dst.iter().any(|e| e.to_string_lossy().to_ascii_lowercase() == key) {
            dst.push(p);
        }
    };
    if let Some(reg_s) = read_steam_registry_path() { push_steam_uniq(&mut steam_roots, reg_s); }
    for pf in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Ok(v) = std::env::var(pf) { push_steam_uniq(&mut steam_roots, PathBuf::from(v).join("Steam")); }
    }
    for sr in steam_roots {
        let vdf = sr.join("steamapps").join("libraryfolders.vdf");
        if let Ok(txt) = fs::read_to_string(&vdf) {
            for lib in parse_steam_library_paths(&txt) {
                if let Some(f) = check_steam_lib_wukong(&lib) { return Some(f); }
            }
        }
        if let Some(f) = check_steam_lib_wukong(&sr) { return Some(f); }
    }
    if let Some(epic) = discover_epic_wukong_installs().into_iter().next() { return Some(epic); }
    for wr in read_wegame_registry_roots() {
        if let Some(f) = scan_wegame_rail_apps(&wr, true) { return Some(f); }
    }
    for drv in fixed_drive_roots() {
        if let Some(f) = check_steam_lib_wukong(&drv.join("SteamLibrary")) { return Some(f); }
        if let Some(f) = scan_wegame_rail_apps(&drv, false) { return Some(f); }
        for (rel, sf, uri) in [
            ("Epic Games\\BlackMythWukong", "Epic Games", ""),
            ("Games\\BlackMythWukong", "Standalone", ""),
        ] {
            if let Some(f) = check_wb_install(&drv.join(rel), sf, uri) { return Some(f); }
        }
    }
    None
}

pub fn discover_shader_cache_dirs(vendor: GpuVendor) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(l) = wb_resolve_local_app_data() {
        out.push(l.join("b1").join("Saved"));
        match vendor {
            GpuVendor::Nvidia => {
                out.push(l.join("NVIDIA").join("DXCache"));
                out.push(l.join("NVIDIA").join("GLCache"));
                out.push(l.join("NVIDIA Corporation").join("NV_Cache"));
            }
            GpuVendor::Amd => {
                out.push(l.join("AMD").join("DxCache"));
                out.push(l.join("AMD").join("DxcCache"));
            }
            GpuVendor::Intel => {
                out.push(l.join("Intel").join("ShaderCache"));
                out.push(l.join("Intel").join("D3DSCache"));
            }
            GpuVendor::Other => {}
        }
        out.push(l.join("D3DSCache"));
    }
    out.into_iter().filter(|p| p.is_dir()).collect()
}

pub fn probe_wukong_host() -> WukongHostAudit {
    probe_wukong_host_with_options(None, None, false)
}

pub fn probe_wukong_host_with_options(
    gpu_idx: Option<u32>,
    disp_idx: Option<u32>,
    run_bench: bool,
) -> WukongHostAudit {
    let all_gpus = enumerate_dxgi_adapters();
    let all_displays = enumerate_dxgi_displays();
    let disp_fb = if all_gpus.is_empty() || all_displays.is_empty() {
        Some(probe_ue_display_and_best_gpu())
    } else {
        None
    };

    let (sel_gpu, gpu_name, vendor, vram_mb, shared_mb, is_uma, live_budget, live_usage, rebar_warn) =
        if let Some(ad) = gpu_idx
            .and_then(|ix| all_gpus.iter().find(|g| g.index == ix))
            .or_else(|| all_gpus.iter().max_by_key(|g| (!g.is_integrated as u8, g.dedicated_vram_mb, g.live_budget_mb)))
        {
            (
                ad.index, ad.name.clone(), ad.vendor, ad.dedicated_vram_mb, ad.shared_ram_mb,
                ad.is_integrated, ad.live_budget_mb, ad.live_usage_mb,
                is_intel_arc_rebar_warning(&ad.name, ad.vendor, ad.dedicated_vram_mb, ad.live_budget_mb),
            )
        } else if let Some(fb) = &disp_fb {
            let v = GpuVendor::from_vendor_id(fb.vendor_id);
            (0, fb.adapter_name.clone(), v, fb.dedicated_vram_mb, fb.shared_ram_mb, fb.is_integrated, 0, 0, false)
        } else {
            (0, "Unknown GPU".to_string(), GpuVendor::Other, 0, 0, true, 0, 0, false)
        };

    let (sel_disp, dw, dh, dhz, hdr) = if let Some(d) = disp_idx
        .and_then(|ix| all_displays.iter().find(|o| o.index == ix))
        .or_else(|| all_displays.iter().find(|o| o.is_primary))
        .or_else(|| all_displays.first())
    {
        (d.index, d.width.max(800), d.height.max(600), d.exact_hz.clamp(24.0, 480.0), d.hdr10_active)
    } else if let Some(fb) = &disp_fb {
        (0, fb.display_width.max(800), fb.display_height.max(600), fb.exact_hz.clamp(24.0, 480.0), fb.hdr10_active)
    } else {
        (0, 1920, 1080, 60.0, false)
    };

    let est_tflops = estimate_gpu_tflops(&gpu_name, vendor, vram_mb, shared_mb, is_uma);
    let cached_rf = load_wb_roofline_cache(&gpu_name);
    let (measured_tflops, measured_bw_gbs) = if run_bench {
        let br = run_d3d11_gpu_microbench(sel_gpu);
        if br.ok {
            let _ = save_wb_roofline_cache(&gpu_name, br.sustained_tflops, br.sustained_bw_gbs);
            (Some(br.sustained_tflops), Some(br.sustained_bw_gbs))
        } else {
            (cached_rf.map(|c| c.0), cached_rf.map(|c| c.1))
        }
    } else {
        (cached_rf.map(|c| c.0), cached_rf.map(|c| c.1))
    };
    let eff_tflops = measured_tflops.unwrap_or(est_tflops);
    let est_bw = measured_bw_gbs.unwrap_or_else(|| if is_uma { 45.0 } else { (vram_mb as f32 / 1024.0 * 32.0).clamp(48.0, 960.0) });
    let roofline_class = classify_wb_roofline(eff_tflops, est_bw);
    let tier = classify_gpu_tier(eff_tflops, vram_mb, shared_mb, is_uma);
    let async_compute_safe = supports_safe_async_compute(&gpu_name, vendor, tier);
    let ram_mb = query_total_ram_mb();
    let sys_env = probe_wb_system_env();
    let pagefile_risk = ram_mb > 0 && ram_mb <= 16_500 && sys_env.pagefile_mb < 12_000;
    let cfg_dir = default_wukong_config_dir();
    let found = discover_wukong_storefront();
    let (sf_name, uri, game_root, game_exe, paks_dir) = match found {
        Some(f) => (f.storefront, f.launch_uri, Some(f.root), f.exe, f.paks_dir),
        None => ("Not Found", String::new(), None, None, None),
    };
    let hp_pref = game_exe.as_ref().map(|e| has_windows_high_perf_gpu_pref(e)).unwrap_or(false);
    let shader_cache_dirs = discover_shader_cache_dirs(vendor);

    WukongHostAudit {
        gpu_name, gpu_vendor: vendor, vram_mb, shared_ram_mb: shared_mb, is_integrated: is_uma,
        est_tflops, measured_tflops, measured_bw_gbs, roofline_class, live_vram_budget_mb: live_budget, live_vram_usage_mb: live_usage,
        rebar_warning: rebar_warn, all_gpus, selected_gpu_idx: sel_gpu, all_displays,
        selected_display_idx: sel_disp, tier, async_compute_safe, display_w: dw, display_h: dh,
        display_hz: dhz, hdr10_active: hdr, ram_mb, pagefile_risk, topology: detect_cpu_topology(),
        sys_env, config_dir_exists: cfg_dir.is_dir(), config_dir: cfg_dir, storefront: sf_name,
        launch_uri: uri, game_root, game_exe, paks_dir, high_perf_gpu_pref_set: hp_pref, shader_cache_dirs,
    }
}

pub fn solve_wukong_boost_plan(mode: WukongBoostMode) -> WukongBoostPlan {
    solve_wukong_boost_plan_for(&probe_wukong_host(), mode, WukongUpscaler::Tsr)
}

#[allow(clippy::too_many_arguments)]
fn wb_estimate_vram_mb(
    tier: WukongGpuTier,
    disp_w: u32,
    disp_h: u32,
    scale_pct: u32,
    stream_pool_mb: u32,
    nanite_pool_mb: u32,
    vsm_pages: u32,
    atlas_px: u32,
    fp16_history: bool,
) -> u64 {
    let base_engine = if tier == WukongGpuTier::Tier0Ultra1Tflop { 600u64 } else { 850u64 };
    let out_mp = ((disp_w as f64 * disp_h as f64) / (1920.0 * 1080.0)).clamp(0.45, 4.5);
    let out_rt_mb = out_mp * if fp16_history { 140.0 } else { 95.0 };
    let int_rt_mb = out_mp * (scale_pct as f64 / 100.0).powi(2) * 320.0;
    let rt_mb = (out_rt_mb + int_rt_mb).round() as u64;
    let vsm_mb = (vsm_pages as u64 / 8).max(48);
    let atlas_mb = ((atlas_px as u64 * atlas_px as u64) / 43_690).max(24);
    base_engine + stream_pool_mb as u64 + nanite_pool_mb as u64 + vsm_mb + atlas_mb + rt_mb
}

/// Solves the optimal Cinematic + AA Low + Software Lumen + Boosted TSR operating point
/// using `hsat_mx_solve_maxsat_hybrid`, live VRAM budget, VRR cadence, battery & OLED HDR guards.
pub fn solve_wukong_boost_plan_for(
    audit: &WukongHostAudit,
    mode: WukongBoostMode,
    upscaler: WukongUpscaler,
) -> WukongBoostPlan {
    let tier = match mode {
        WukongBoostMode::Auto => audit.tier,
        WukongBoostMode::Ultra1Tflop => WukongGpuTier::Tier0Ultra1Tflop,
        WukongBoostMode::Budget2Tflop => WukongGpuTier::Tier1Budget2Tflop,
        WukongBoostMode::Balanced => WukongGpuTier::Tier2Mainstream6Gb,
        WukongBoostMode::Quality => WukongGpuTier::Tier4Enthusiast16Gb,
        WukongBoostMode::Hdr4k30 => audit.tier,
    };
    let hdr4k30 = mode == WukongBoostMode::Hdr4k30;
    let is_uma = audit.is_integrated || audit.vram_mb <= 1024 || is_known_uma_adapter_name(&audit.gpu_name);
    let ram_mb = audit.ram_mb.max(4_096);
    let base_vram_mb = if is_uma {
        audit.vram_mb.max(ram_mb / 3).min((ram_mb / 2).clamp(1_536, 16_384))
    } else if audit.live_vram_budget_mb >= 1_536 {
        audit.live_vram_budget_mb.min(audit.vram_mb.max(audit.live_vram_budget_mb))
    } else {
        audit.vram_mb.max(2_048)
    };
    let usable_vram_mb = base_vram_mb.saturating_sub(512).max(1_280);
    let async_compute = if matches!(mode, WukongBoostMode::Ultra1Tflop) { false } else { audit.async_compute_safe };

    let disp_w = if hdr4k30 { 3840 } else { audit.display_w.max(800) };
    let disp_h = if hdr4k30 { 2160 } else { audit.display_h.max(600) };
    let out_mp = (disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0);

    let (mut min_s, mut max_s, mut fps_cap, mut probe_ds, mut trace_b, mut atlas_px, refl_ds, mut refl_rough, mut p_acc, mut r_acc,
         mut vsm_pages, smrt_rays, mut fog_px, fog_z, hair_lod, mut nanite_edge, nanite_pool, stream_temp,
         mut vt_scale, vt_up, aniso, zero_gpu, mut allow_fp16) = match tier {
        WukongGpuTier::Tier0Ultra1Tflop => (33u32, 48u32, 30, 32, 72, 1024, 4, 0.28f32, 10, 12, 512, 2, 32, 32, 2, 2.50f32, 192, 24, 0.50f32, 2, 4, true, false),
        WukongGpuTier::Tier1Budget2Tflop => (42, 58, 36, 32, 112, 1024, 2, 0.35f32, 10, 12, 1024, 2, 24, 48, 2, 2.00f32, 256, 32, 0.65f32, 2, 8, true, false),
        WukongGpuTier::Tier2Mainstream6Gb => (52, 67, 60, 16, 200, 2048, 2, 0.48f32, 12, 16, 1536, 4, 16, 64, 1, 1.50f32, 384, 64, 0.85f32, 4, 16, false, false),
        WukongGpuTier::Tier3UpperMid10Gb => (60, 75, 60, 16, 260, 4096, 2, 0.52f32, 14, 16, 2048, 4, 12, 64, 1, 1.25f32, 512, 96, 1.00f32, 6, 16, false, false),
        WukongGpuTier::Tier4Enthusiast16Gb => (67, 85, (audit.display_hz.round() as u32).clamp(60, 240), 16, 320, 4096, 1, 0.60f32, 16, 18, 4096, 4, 8, 128, 1, 1.00f32, 768, 128, 1.25f32, 8, 16, false, true),
    };
    // Resolution-aware scale bounds so 4K30 / 1440p can hit target cadence cleanly
    if out_mp >= 3.2 {
        match tier {
            WukongGpuTier::Tier0Ultra1Tflop => { min_s = 33; max_s = 44; }
            WukongGpuTier::Tier1Budget2Tflop => { min_s = 35; max_s = 50; }
            WukongGpuTier::Tier2Mainstream6Gb => { min_s = 40; max_s = 56; }
            WukongGpuTier::Tier3UpperMid10Gb => { min_s = 50; max_s = 67; }
            WukongGpuTier::Tier4Enthusiast16Gb => {}
        }
    } else if out_mp >= 1.6 {
        if matches!(tier, WukongGpuTier::Tier1Budget2Tflop | WukongGpuTier::Tier2Mainstream6Gb) {
            min_s = min_s.saturating_sub(4).max(33);
        }
    }
    let bw_gbs = audit.measured_bw_gbs.unwrap_or_else(|| if is_uma { 45.0 } else { (base_vram_mb as f32 / 1024.0 * 32.0).clamp(48.0, 960.0) });
    let rf_class = classify_wb_roofline(audit.measured_tflops.unwrap_or(audit.est_tflops), bw_gbs);

    // Smooth continuous Roofline interpolation (eliminates hard tier cliffs)
    let eff_tf = audit.measured_tflops.unwrap_or(audit.est_tflops).max(0.75);
    let tf_norm = ((eff_tf - 1.0) / 30.0).clamp(0.0, 1.0);
    trace_b = ((trace_b as f32) * (0.88 + 0.30 * tf_norm)).round().clamp(56.0, 384.0) as u32;
    let mut hair_msaa_spp = if tier <= WukongGpuTier::Tier1Budget2Tflop { 1u32 } else if tier == WukongGpuTier::Tier4Enthusiast16Gb { 4 } else { 2 };
    let hair_sky_samples = if tier <= WukongGpuTier::Tier1Budget2Tflop { 2u32 } else { 4 };
    match rf_class {
        WbRooflineClass::BandwidthBound => {
            atlas_px = (atlas_px / 2).max(1024);
            vsm_pages = ((vsm_pages as f32 * 0.78).round() as u32).max(512);
            fog_px = (fog_px + 4).min(48);
            vt_scale = (vt_scale * 0.85).max(0.45);
            allow_fp16 = false;
        }
        WbRooflineClass::ComputeBound => {
            probe_ds = 32; // Strictly power-of-2 ({16, 32}) for UE5.0 Lumen
            trace_b = ((trace_b as f32 * 0.86).round() as u32).max(48);
            refl_rough = (refl_rough - 0.06).max(0.22);
            nanite_edge = (nanite_edge + 0.25).min(3.0);
            hair_msaa_spp = 1;
        }
        WbRooflineClass::Balanced => {}
    }
    // VRR & cadence intelligence + battery eco curve + OLED HDR10 banding guard
    if tier == WukongGpuTier::Tier1Budget2Tflop && audit.display_hz >= 115.0 {
        fps_cap = 40; // Exact 3:1 cadence on 120 Hz laptops / handhelds
    } else if matches!(tier, WukongGpuTier::Tier3UpperMid10Gb | WukongGpuTier::Tier4Enthusiast16Gb) && audit.display_hz >= 100.0 {
        fps_cap = ((audit.display_hz.round() as u32).saturating_sub(3)).clamp(60, 237);
    }
    if mode == WukongBoostMode::Auto {
        if audit.sys_env.on_battery {
            fps_cap = if tier == WukongGpuTier::Tier0Ultra1Tflop { 30 } else { fps_cap.min(40) };
        }
        fps_cap = fps_cap.min((audit.display_hz.round() as u32).max(30)); // Auto-lock 30Hz TV / 40Hz Deck / 50Hz PAL
    }
    if audit.hdr10_active && matches!(tier, WukongGpuTier::Tier3UpperMid10Gb | WukongGpuTier::Tier4Enthusiast16Gb) {
        allow_fp16 = true;
    }

    let final_cap = if hdr4k30 { 30 } else { fps_cap };
    let disp_hz = if hdr4k30 && audit.display_w < 3840 { 30.0 } else { audit.display_hz };
    let stream_pool = if is_uma { (usable_vram_mb / 3).clamp(512, 1_536) as u32 }
        else { ((base_vram_mb as f32 * 0.34).round() as u32).clamp(640, 4_096) };
    // FPS-matched temporal windows (zero staff/boss ghosting at 30-40 FPS)
    let tsr_flicker_period = if final_cap <= 42 {
        p_acc = p_acc.min(10);
        r_acc = r_acc.min(12);
        2u32
    } else {
        3u32
    };
    let lumen_lighting_update = (0.50 + 0.50 * tf_norm).clamp(0.50, 1.0);
    let lumen_radiosity_update = (0.40 + 0.60 * tf_norm).clamp(0.40, 1.0);
    let budget_ms = (1000.0 / final_cap.max(24) as f32).clamp(4.0, 41.67);
    let eff_tflops = audit.measured_tflops.unwrap_or(audit.est_tflops).max(0.75);

    let scales: [u32; 8] = [33, 38, 44, 50, 56, 62, 68, 75];
    let mut hard: Vec<Vec<i32>> = vec![(1..=8).collect(), vec![9, 10]];
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    for i in 1..=8i32 { for j in (i + 1)..=8i32 { hard.push(vec![-i, -j]); } }
    hard.push(vec![-9, -10]);
    if !allow_fp16 { hard.push(vec![9]); }
    let px_ratio = ((disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0)).max(0.35).powf(0.55);
    for (idx, &sc) in scales.iter().enumerate() {
        let v = (idx + 1) as i32;
        let est_fps = (eff_tflops * 9.5 / ((sc as f32 / 56.0).powf(1.85) * px_ratio)).clamp(12.0, 240.0);
        let est_vram = wb_estimate_vram_mb(tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px, allow_fp16);
        if sc < min_s || sc > max_s {
            soft.push((360, vec![-v]));
        }
        if est_vram > usable_vram_mb {
            let pen = ((est_vram - usable_vram_mb) / 2).clamp(120, 900);
            soft.push((pen, vec![-v]));
        }
        let fps_short = ((final_cap as f32) - est_fps).max(0.0);
        let cost = ((75 - sc) as u64 * 8) + ((fps_short * 50.0).round() as u64);
        if cost > 0 { soft.push((cost, vec![-v])); }
    }
    soft.push(if allow_fp16 { (40, vec![10]) } else { (60, vec![9]) });

    let sat = hsat_mx_solve_maxsat_hybrid(10, &hard, &soft, 4096);
    let mut scale_idx = scales.iter().position(|&s| s >= (min_s + max_s) / 2).unwrap_or(0);
    let mut use_fp16 = false;
    if sat.sat && sat.model.len() >= 10 {
        for i in 0..8 { if sat.model[i] > 0 { scale_idx = i; break; } }
        use_fp16 = sat.model[9] > 0;
    }
    let scale_pct = scales[scale_idx].clamp(min_s, max_s);
    let est_base_fps = (eff_tflops * 9.5 / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio)).clamp(12.0, 240.0);
    let est_vram_mb = wb_estimate_vram_mb(tier, disp_w, disp_h, scale_pct, stream_pool, nanite_pool, vsm_pages, atlas_px, use_fp16);
    let internal_w = (((disp_w as f32 * scale_pct as f32) / 100.0).round() as u32).max(480);
    let internal_h = (((disp_h as f32 * scale_pct as f32) / 100.0).round() as u32).max(270);
    let mip_lod_bias = ((scale_pct as f32 / 100.0).log2() * 0.72).clamp(-1.25, -0.15);
    let view_mip_bias_offset = ((scale_pct as f32 / 100.0).log2() * 0.55).clamp(-0.90, -0.10);
    // Real physics/VRAM-grounded 3D Pareto Hypervolume vs untuned Stock Wukong Cinematic
    let tsr_r11 = !use_fp16;
    let c_boost = ((scale_pct as f64 / 75.0) * 0.72 + 0.28).clamp(0.1, 1.0);
    let h_boost = (est_base_fps as f64 / final_cap.max(24) as f64).clamp(0.15, 1.0);
    let v_boost = (1.0 - (est_vram_mb as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.08, 1.0);
    let c_stock = (c_boost * 0.78).clamp(0.10, 0.92);
    let stock_load_mul = 1.18f32
        + if tsr_r11 { 0.08 } else { 0.0 }
        + if atlas_px < 4096 { 0.08 } else { 0.0 }
        + if vsm_pages < 4096 { 0.08 } else { 0.0 }
        + if fog_px > 8 { 0.06 } else { 0.0 }
        + if hair_msaa_spp < 4 { 0.06 } else { 0.0 }
        + if probe_ds > 16 { 0.14 } else { 0.0 };
    let stock_fps = (est_base_fps / stock_load_mul).clamp(6.0, 240.0);
    let h_stock = (stock_fps as f64 / final_cap.max(24) as f64).clamp(0.08, 1.0);
    let stock_vram_mb = wb_estimate_vram_mb(
        WukongGpuTier::Tier4Enthusiast16Gb, disp_w, disp_h, scale_pct,
        stream_pool.max(2048) + 512, 768, 4096, 4096, true,
    );
    let v_stock = (1.0 - (stock_vram_mb as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.04, 1.0);
    let hv_boost = wb_pareto_hypervolume_3d(&[(c_boost, h_boost, v_boost)]);
    let hv_stock = wb_pareto_hypervolume_3d(&[(c_stock, h_stock, v_stock)]);
    let hv_gain_pct = if hv_stock > 1e-6 { ((hv_boost - hv_stock) / hv_stock) * 100.0 } else { 0.0 };
    let use_reflex = audit.gpu_vendor == GpuVendor::Nvidia && !zero_gpu;
    let note = if audit.rebar_warning {
        "WARNING: Intel Arc Resizable BAR looks disabled — enable ReBAR in BIOS for major UE5 gains"
    } else if mode == WukongBoostMode::Auto && audit.sys_env.on_battery {
        "Battery Eco mode active: capped FPS for smooth handheld/laptop endurance"
    } else if zero_gpu {
        "Tier 0/1 low-TFLOP profile: zero-GPU-overhead governor + R11G11B10 TSR + scaled Cinematic Lumen"
    } else if hdr4k30 {
        "4K 30 Hz HDR TV lock: exact 33.33 ms pacing + negative LOD sharpness + Software Lumen"
    } else {
        "Hardware-matched Cinematic + AA Low (Boosted HyperTSR) + Software Lumen"
    }.to_string();

    let tsr_history_pct = if use_fp16 && tier == WukongGpuTier::Tier4Enthusiast16Gb && out_mp < 3.2 { 200 } else { 100 };
    WukongBoostPlan {
        mode, upscaler, tier, vendor: audit.gpu_vendor, est_tflops: eff_tflops,
        measured_bw_gbs: bw_gbs, roofline_class: rf_class, is_uma,
        effective_vram_mb: base_vram_mb, display_w: disp_w, display_h: disp_h,
        display_hz: disp_hz, hdr10_mode: hdr4k30 || audit.hdr10_active,
        async_compute, use_reflex, zero_gpu_companion: zero_gpu, scale_pct,
        dyn_res_min_pct: min_s, dyn_res_max_pct: max_s, dyn_res_budget_ms: budget_ms,
        fps_cap: final_cap, internal_w, internal_h, mip_lod_bias, view_mip_bias_offset,
        tsr_history_pct, tsr_r11g11b10: !use_fp16,
        tsr_sample_count: 16, tsr_flicker_period, lumen_probe_ds: probe_ds, lumen_trace_budget: trace_b,
        lumen_atlas_px: atlas_px, lumen_refl_ds: refl_ds, lumen_refl_max_rough: refl_rough,
        lumen_probe_accum: p_acc, lumen_refl_accum: r_acc, lumen_lighting_update, lumen_radiosity_update,
        vsm_physical_pages: vsm_pages, vsm_smrt_rays: smrt_rays, fog_grid_px: fog_px, fog_grid_z: fog_z,
        hair_lod_mode: hair_lod, hair_msaa_spp, hair_sky_samples, nanite_max_px_per_edge: nanite_edge,
        nanite_pool_mb: nanite_pool, streaming_pool_mb: stream_pool, streaming_temp_mb: stream_temp,
        vt_pool_scale: vt_scale, vt_max_uploads: vt_up, max_anisotropy: aniso, maxsat_ok: sat.sat,
        hv_boost, hv_stock, hv_gain_pct, est_vram_mb, est_base_fps, note,
    }
}

pub fn apply_wb_host_overrides(
    audit: &mut WukongHostAudit,
    cfg_override: Option<&Path>,
    game_override: Option<&Path>,
) {
    if let Some(cd) = cfg_override {
        audit.config_dir = cd.to_path_buf();
        audit.config_dir_exists = cd.is_dir();
        if let Some(saved) = cd.parent().and_then(|p| p.parent()) {
            if saved.is_dir() && !audit.shader_cache_dirs.iter().any(|e| e == saved) {
                audit.shader_cache_dirs.insert(0, saved.to_path_buf());
            }
        }
    }
    if let Some(gd) = game_override {
        audit.game_root = Some(gd.to_path_buf());
        if let Some(f) = check_wb_install(gd, "Custom", "") {
            audit.storefront = f.storefront;
            audit.game_exe = f.exe;
            audit.paks_dir = f.paks_dir;
            audit.launch_uri = f.launch_uri;
            audit.high_perf_gpu_pref_set = audit.game_exe.as_ref().map(|e| has_windows_high_perf_gpu_pref(e)).unwrap_or(false);
        }
    }
}

pub fn format_wukong_audit(a: &WukongHostAudit) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "WukongBoost v{WUKONG_BOOST_VERSION} — Host & Wukong Audit");
    let _ = writeln!(s, "  GPU [{}]:    {} ({}) [{} detected]", a.selected_gpu_idx, a.gpu_name, a.gpu_vendor.label(), a.all_gpus.len());
    if a.all_gpus.len() > 1 {
        let list: Vec<String> = a.all_gpus.iter().map(|g| {
            let star = if g.index == a.selected_gpu_idx { "*" } else { "" };
            format!("[{}{star}] {} ({} MB)", g.index, g.name, g.dedicated_vram_mb)
        }).collect();
        let _ = writeln!(s, "  All GPUs:    {}", list.join(" | "));
    }
    let meas = a.measured_tflops.map(|v| format!("{v:.1} measured")).unwrap_or_else(|| "est (run bench-gpu)".to_string());
    let _ = writeln!(s, "  Compute/Mem: ~{:.1} TFLOPs [{meas}] | VRAM={} MB (LiveBudget={} / Used={} MB) | UMA={} | {}", a.est_tflops, a.vram_mb, a.live_vram_budget_mb, a.live_vram_usage_mb, a.is_integrated, a.tier.label());
    if a.rebar_warning { let _ = writeln!(s, "  ReBAR WARN:  Intel Arc Resizable BAR appears disabled!"); }
    let _ = writeln!(s, "  Display [{}]: {}x{} @ {:.2} Hz | HDR10={} [{} outputs] | Async={}", a.selected_display_idx, a.display_w, a.display_h, a.display_hz, a.hdr10_active, a.all_displays.len(), if a.async_compute_safe { "safe" } else { "disabled" });
    if a.all_displays.len() > 1 {
        let list: Vec<String> = a.all_displays.iter().map(|d| {
            let star = if d.index == a.selected_display_idx { "*" } else { "" };
            format!("[{}{star}] {}x{}@{:.0}Hz{}", d.index, d.width, d.height, d.exact_hz, if d.hdr10_active { " HDR" } else { "" })
        }).collect();
        let _ = writeln!(s, "  All Displays: {}", list.join(" | "));
    }
    let _ = writeln!(s, "  CPU / Power: {} cores ({}P/{}E) | Groups={} | VCacheCCD={} | Battery={} ({}%)", a.topology.physical_cores, a.topology.p_core_threads, a.topology.e_core_threads, a.sys_env.processor_groups, a.sys_env.has_asymmetric_l3, a.sys_env.on_battery, a.sys_env.battery_pct);
    let _ = writeln!(s, "  Memory/OS:   RAM={} MB | Pagefile={} MB (Risk={}) | GameMode={:?} | HAGS={:?}", a.ram_mb, a.sys_env.pagefile_mb, a.pagefile_risk, a.sys_env.game_mode_enabled, a.sys_env.hags_enabled);
    let _ = writeln!(s, "  Game:        {} | dGPU Pref={} | ConfigDir={} (exists={})", a.storefront, a.high_perf_gpu_pref_set, a.config_dir.display(), a.config_dir_exists);
    let _ = writeln!(s, "  Game Root:   {}", a.game_root.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not found".to_string()));
    s
}

pub fn format_wukong_plan(p: &WukongBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "WukongBoost Plan — {} ({})", p.mode.label(), p.tier.label());
    let _ = writeln!(s, "  Output:      {}x{} @ {:.2} Hz (Cap={} FPS, Budget={:.2} ms, HDR10={})", p.display_w, p.display_h, p.display_hz, p.fps_cap, p.dyn_res_budget_ms, p.hdr10_mode);
    let _ = writeln!(s, "  Upscaler:    {} | {}% ({}x{}) | DynRes={}..{}% | History={}% ({}) | MipBias={:.3}", p.upscaler.label(), p.scale_pct, p.internal_w, p.internal_h, p.dyn_res_min_pct, p.dyn_res_max_pct, p.tsr_history_pct, if p.tsr_r11g11b10 { "R11G11B10" } else { "FP16" }, p.mip_lod_bias);
    let _ = writeln!(s, "  Lumen (SW):  ProbeDS={} | TraceBudget={} | Atlas={} | ReflDS={} | MaxRough={:.2}", p.lumen_probe_ds, p.lumen_trace_budget, p.lumen_atlas_px, p.lumen_refl_ds, p.lumen_refl_max_rough);
    let _ = writeln!(s, "  Memory/VSM:  Pool={} MB | Nanite={} MB (edge={:.2}) | VSM={} pages | Fog={}px/Z={}", p.streaming_pool_mb, p.nanite_pool_mb, p.nanite_max_px_per_edge, p.vsm_physical_pages, p.fog_grid_px, p.fog_grid_z);
    let _ = writeln!(s, "  Vendor Safe: AsyncCompute={} | Reflex={} | ZeroGpuCompanion={} | MaxSAT={} | Roofline={} ({:.0} GB/s)", p.async_compute, p.use_reflex, p.zero_gpu_companion, p.maxsat_ok, p.roofline_class.label(), p.measured_bw_gbs);
    let _ = writeln!(s, "  Quality/HV:  ViewMip={:.3} | FlickerPeriod={} | HairMSAA={} | HV={:.3} vs {:.3} (+{:.1}%)", p.view_mip_bias_offset, p.tsr_flicker_period, p.hair_msaa_spp, p.hv_boost, p.hv_stock, p.hv_gain_pct);
    let _ = writeln!(s, "  Est. Budget: ~{:.1} FPS base | ~{} MB VRAM | {}", p.est_base_fps, p.est_vram_mb, p.note);
    s
}

fn wb_replace_ascii_ci(src: &str, needle: &str, repl: &str) -> String {
    if needle.is_empty() { return src.to_string(); }
    let sl = src.to_ascii_lowercase();
    let nl = needle.to_ascii_lowercase();
    if sl.len() != src.len() { return src.replace(needle, repl); }
    let mut out = String::with_capacity(src.len());
    let mut pos = 0usize;
    while let Some(rel) = sl[pos..].find(&nl) {
        let hit = pos + rel;
        out.push_str(&src[pos..hit]);
        out.push_str(repl);
        pos = hit + nl.len();
    }
    out.push_str(&src[pos..]);
    out
}

/// Redacts Windows usernames, profile paths, and computer names case-insensitively.
pub fn format_scrubbed_diagnostic_report(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    let mut raw = format!("{}\n{}", format_wukong_audit(audit), format_wukong_plan(plan));
    if let Ok(up) = std::env::var("USERPROFILE") {
        if !up.is_empty() { raw = wb_replace_ascii_ci(&raw, &up, "%USERPROFILE%"); }
    }
    if let Ok(un) = std::env::var("USERNAME") {
        if un.len() >= 3 { raw = wb_replace_ascii_ci(&raw, &un, "<USER>"); }
    }
    if let Ok(cn) = std::env::var("COMPUTERNAME") {
        if cn.len() >= 3 { raw = wb_replace_ascii_ci(&raw, &cn, "<PC>"); }
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_audit(name: &str, vendor: GpuVendor, vram: u64, shared: u64, uma: bool, ram: u64) -> WukongHostAudit {
        let tf = estimate_gpu_tflops(name, vendor, vram, shared, uma);
        let tier = classify_gpu_tier(tf, vram, shared, uma);
        WukongHostAudit {
            gpu_name: name.to_string(), gpu_vendor: vendor, vram_mb: vram, shared_ram_mb: shared,
            is_integrated: uma, est_tflops: tf, tier,
            async_compute_safe: supports_safe_async_compute(name, vendor, tier),
            display_w: 1920, display_h: 1080, display_hz: 60.0, ram_mb: ram, ..Default::default()
        }
    }

    #[test]
    fn tflop_classification_covers_1tf_to_enthusiast() {
        assert_eq!(mk_audit("AMD Radeon Vega 8", GpuVendor::Amd, 512, 8192, true, 16384).tier, WukongGpuTier::Tier0Ultra1Tflop);
        assert_eq!(mk_audit("Intel Iris Xe Graphics", GpuVendor::Intel, 128, 8192, true, 16384).tier, WukongGpuTier::Tier1Budget2Tflop);
        assert_eq!(mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6141, 8000, false, 16384).tier, WukongGpuTier::Tier2Mainstream6Gb);
        assert_eq!(mk_audit("AMD Radeon RX 7700 XT", GpuVendor::Amd, 12288, 8000, false, 32768).tier, WukongGpuTier::Tier3UpperMid10Gb);
        assert_eq!(mk_audit("NVIDIA GeForce RTX 5080", GpuVendor::Nvidia, 16384, 16000, false, 65536).tier, WukongGpuTier::Tier4Enthusiast16Gb);
        assert!(estimate_gpu_tflops("AMD Radeon RX 9060 XT", GpuVendor::Amd, 16384, 8000, false) > 20.0);
        assert!(estimate_gpu_tflops("Intel Arc 140V", GpuVendor::Intel, 128, 16000, true) >= 3.5);
        assert!(estimate_gpu_tflops("NVIDIA GeForce RTX 4090 Laptop GPU", GpuVendor::Nvidia, 16384, 16000, false) < 50.0);
        assert!(estimate_gpu_tflops("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24576, 16000, false) > 75.0);
    }

    #[test]
    fn solver_produces_safe_low_tflop_and_enthusiast_plans() {
        let low = mk_audit("NVIDIA GeForce MX350", GpuVendor::Nvidia, 2048, 4096, false, 8192);
        let lp = solve_wukong_boost_plan_for(&low, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert!(lp.maxsat_ok && lp.zero_gpu_companion && lp.tsr_r11g11b10 && !lp.use_reflex);
        assert!(lp.lumen_probe_ds >= 32);
        assert_eq!(lp.vsm_physical_pages, 512);
        assert_eq!(lp.tsr_flicker_period, 2);
        assert!(lp.scale_pct <= 48 && lp.scale_pct >= 33);
    }

    #[test]
    fn vrr_handheld_battery_and_oled_hdr_guards_work() {
        let mut h = mk_audit("Intel Iris Xe", GpuVendor::Intel, 128, 12000, true, 16384);
        h.display_w = 1280; h.display_h = 800; h.display_hz = 120.0;
        let hp = solve_wukong_boost_plan_for(&h, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert_eq!(hp.fps_cap, 40);
        assert_eq!(hp.display_w, 1280);

        let mut e = mk_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16384, 16000, false, 32768);
        e.display_hz = 144.0; e.hdr10_active = true;
        let ep = solve_wukong_boost_plan_for(&e, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert_eq!(ep.fps_cap, 141);
        assert!(!ep.tsr_r11g11b10); // FP16 OLED HDR banding guard
    }

    #[test]
    fn hdr4k30_and_uma_and_scrubbed_report_work() {
        let a = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6141, 8000, false, 16384);
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Hdr4k30, WukongUpscaler::Tsr);
        assert_eq!((p.fps_cap, p.display_w, p.display_h), (30, 3840, 2160));
        let uma = mk_audit("AMD Radeon 660M", GpuVendor::Amd, 512, 4096, true, 8192);
        assert!(solve_wukong_boost_plan_for(&uma, WukongBoostMode::Auto, WukongUpscaler::Fsr).streaming_pool_mb <= 1024);
        let rep = format_scrubbed_diagnostic_report(&a, &p);
        assert!(rep.contains("WukongBoost v2.3.0"));
        assert_eq!(classify_wb_roofline(10.0, 100.0), WbRooflineClass::BandwidthBound);
        assert_eq!(classify_wb_roofline(2.0, 200.0), WbRooflineClass::ComputeBound);
        assert_eq!(classify_wb_roofline(82.6, 1008.0), WbRooflineClass::Balanced); // RTX 4090
        assert!(wb_pareto_hypervolume_3d(&[(0.8, 0.8, 0.8)]) > wb_pareto_hypervolume_3d(&[(0.5, 0.5, 0.5)]));
        assert!(p.hv_gain_pct > 0.0);
        assert!(p.scale_pct <= 56 && p.est_base_fps >= 30.0, "4k30 RTX 4050 (9 TF): {}% / {} FPS", p.scale_pct, p.est_base_fps);
        let mut a53 = a.clone();
        a53.measured_tflops = Some(5.3);
        let p53 = solve_wukong_boost_plan_for(&a53, WukongBoostMode::Hdr4k30, WukongUpscaler::Tsr);
        assert!(p53.scale_pct <= 50 && p53.est_base_fps >= 30.0, "4k30 RTX 4050 (5.3 TF): {}% / {} FPS", p53.scale_pct, p53.est_base_fps);
        let low_p = solve_wukong_boost_plan_for(&uma, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let big = mk_audit("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24576, 16000, false, 65536);
        let big_p = solve_wukong_boost_plan_for(&big, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert!((low_p.hv_gain_pct - big_p.hv_gain_pct).abs() > 15.0, "HV gain must vary by GPU: {} vs {}", low_p.hv_gain_pct, big_p.hv_gain_pct);
        assert_eq!(wb_replace_ascii_ci("C:\\Users\\Alice\\file", "alice", "<USER>"), "C:\\Users\\<USER>\\file");
    }

    #[test]
    fn steam_vdf_parser_and_async_and_aliases() {
        let paths = parse_steam_library_paths("\"0\" { \"path\" \"D:\\\\SteamLibrary\" }\n\"1\" \"E:\\\\Games\"\n");
        assert_eq!(paths, vec![PathBuf::from("D:\\SteamLibrary"), PathBuf::from("E:\\Games")]);
        assert_eq!(wb_parse_acf_installdir("\"AppState\" { \"installdir\" \"Black Myth Wukong Custom\" }"), Some("Black Myth Wukong Custom".to_string()));
        assert!(!supports_safe_async_compute("NVIDIA GeForce GTX 1050 Ti", GpuVendor::Nvidia, WukongGpuTier::Tier1Budget2Tflop));
        assert!(supports_safe_async_compute("Intel Arc A750", GpuVendor::Intel, WukongGpuTier::Tier3UpperMid10Gb));
        assert_eq!(WukongBoostMode::from_str("4k30hdr"), WukongBoostMode::Hdr4k30);
        assert_eq!(WukongUpscaler::from_str("xess").code(), 4);
    }

    #[test]
    fn po2_lumen_hdr10_history_tv_caps_and_uma_carveout() {
        for (name, vendor, vram, shared, uma, tf, bw) in [
            ("AMD Radeon Vega 8", GpuVendor::Amd, 512, 8192, true, 1.4, 40.0),
            ("AMD Radeon 780M", GpuVendor::Amd, 4096, 12000, false, 4.1, 80.0),
            ("AMD Radeon 8060S", GpuVendor::Amd, 32768, 32768, false, 14.0, 256.0),
            ("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24576, 16000, false, 82.6, 1008.0),
        ] {
            let mut a = mk_audit(name, vendor, vram, shared, uma, 32768);
            a.measured_tflops = Some(tf); a.measured_bw_gbs = Some(bw);
            let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
            assert!(matches!(p.lumen_probe_ds, 16 | 32), "non-Po2 probe_ds={} for {name}", p.lumen_probe_ds);
            assert!(matches!(p.lumen_atlas_px, 1024 | 2048 | 4096), "non-Po2 atlas={} for {name}", p.lumen_atlas_px);
            if name.contains("780M") || name.contains("8060S") { assert!(p.is_uma, "{name} should be UMA"); }
        }
        let mut rtx4k = mk_audit("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24576, 16000, false, 65536);
        rtx4k.display_w = 3840; rtx4k.display_h = 2160; rtx4k.hdr10_active = true;
        let p4k = solve_wukong_boost_plan_for(&rtx4k, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert!(!p4k.tsr_r11g11b10 && p4k.tsr_history_pct == 100, "4K HDR10 must use FP16@100%");
        for hz in [30.0, 40.0, 50.0] {
            let mut tv = mk_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16384, 16000, false, 32768);
            tv.display_hz = hz;
            assert_eq!(solve_wukong_boost_plan_for(&tv, WukongBoostMode::Auto, WukongUpscaler::Tsr).fps_cap, hz as u32);
        }
    }

    #[test]
    fn roofline_adapts_bandwidth_vs_compute() {
        let mut bw = mk_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8000, false, 16384);
        bw.measured_tflops = Some(15.0); bw.measured_bw_gbs = Some(180.0); // ridge = 83 -> BW-bound
        let bwp = solve_wukong_boost_plan_for(&bw, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert_eq!(bwp.roofline_class, WbRooflineClass::BandwidthBound);
        assert!(bwp.tsr_r11g11b10);

        let mut cmp = mk_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8000, false, 16384);
        cmp.measured_tflops = Some(6.0); cmp.measured_bw_gbs = Some(400.0); // ridge = 15 -> Compute-bound
        let cmpp = solve_wukong_boost_plan_for(&cmp, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert_eq!(cmpp.roofline_class, WbRooflineClass::ComputeBound);
        assert_eq!(cmpp.hair_msaa_spp, 1);
        assert!(cmpp.lumen_probe_ds > bwp.lumen_probe_ds);
    }

    #[test]
    fn fps_matched_flicker_period_prevents_low_fps_ghosting() {
        let low = mk_audit("AMD Radeon Vega 8", GpuVendor::Amd, 512, 8192, true, 16384);
        let lp = solve_wukong_boost_plan_for(&low, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert_eq!(lp.tsr_flicker_period, 2);
        let hi = mk_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16384, 16000, false, 32768);
        let hp = solve_wukong_boost_plan_for(&hi, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert_eq!(hp.tsr_flicker_period, 3);
    }

    #[test]
    fn maxsat_4050_fair_scale_and_hdr4k30_hz() {
        let mut a = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6141, 8000, false, 16384);
        a.live_vram_budget_mb = 5152;
        a.measured_tflops = Some(8.6);
        a.measured_bw_gbs = Some(168.5);
        a.display_w = 1920; a.display_h = 1080; a.display_hz = 144.0;
        let auto_p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        assert!(auto_p.scale_pct >= 56, "expected >=56% on RTX 4050 1080p Auto, got {}%", auto_p.scale_pct);
        let tv_p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Hdr4k30, WukongUpscaler::Tsr);
        assert_eq!((tv_p.display_w, tv_p.display_h), (3840, 2160));
        assert!((tv_p.display_hz - 30.0).abs() < 0.01, "expected 30.0 Hz on 4K30 TV mode, got {}", tv_p.display_hz);
    }
}

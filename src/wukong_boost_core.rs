//! WukongBoost v3.6.1 — Cross-PC Hardware Classifier (1 TFLOP -> Enthusiast), Multi-GPU/Display
//! & Storefront Discovery, Sustained Thermal Roofline Calibration, DLSS/DLSS-G/RDNA1/UMA Guards,
//! Non-Dominated 3D Pareto Pruning & Coupled 36-Variable HyperSAT MaxSAT Operating-Point Solver.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 6`: `crate::deep_entropy_stream`, `crate::deep_hw`, `crate::hyper_unreal_core`,
//! `crate::sat_maxsat_ext`, `crate::ue5_boost_stoch`, `crate::wukong_boost_hw`.

use std::fmt::Write as _;
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub use crate::deep_hw::{
    bench_unbuffered_file_win32, prefetch_files_standby_batched_win32,
    read_defender_exclusions_status, sample_memory_stats,
};
use crate::deep_hw::{
    detect_cpu_topology, prefetch_file_standby_win32, query_total_ram_mb, CpuTopologyInfo,
};
use crate::hyper_unreal_core::probe_ue_display_and_best_gpu;
pub use crate::hyper_unreal_core::GpuVendor;
use crate::sat_maxsat_ext::hsat_mx_solve_maxsat_hybrid;
#[cfg(windows)]
pub(crate) use crate::wukong_boost_hw::{
    com_vfn, load_dx_syms, release_com, FnCreateDxgiFactory1, FnD3d11CreateDevice, FnD3dCompile,
};
#[cfg(windows)]
pub use crate::deep_hw::load_system_dll_a;
pub use crate::wukong_boost_hw::{
    clear_windows_dx_flip_vrr_prefs, clear_windows_high_perf_gpu_pref,
    has_windows_dx_flip_vrr_prefs, is_virtual_display_adapter, query_live_vram_pressure,
    run_d3d11_gpu_microbench, set_windows_dx_flip_vrr_prefs, set_windows_high_perf_gpu_pref,
    WbGpuBenchResult,
};
use crate::wukong_boost_hw::{
    discover_epic_wukong_installs, enumerate_dxgi_adapters_and_displays,
    has_windows_high_perf_gpu_pref, is_known_uma_adapter_name,
    known_local_app_data_dir, probe_wb_system_env, read_steam_registry_path,
    read_wegame_registry_roots, wb_normalize_win32_path, WbDisplayOutputInfo,
    WbGpuAdapterInfo, WbStorefrontInstall, WbSystemEnvInfo,
};

pub const WUKONG_BOOST_VERSION: &str = "3.6.1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbGameplayProfile {
    #[default]
    Standard,
    BossRush,
    ChapterScenic,
    PathTracing,
}

impl WbGameplayProfile {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "standard" | "default" | "auto" => Some(Self::Standard),
            "boss" | "boss-rush" | "boss_rush" | "bossrush" | "combat" => Some(Self::BossRush),
            "scenic" | "chapter-scenic" | "chapter_scenic" | "story" | "explore" => Some(Self::ChapterScenic),
            "pt" | "rt" | "path-tracing" | "path_tracing" | "pathtracing" | "full-rt" => Some(Self::PathTracing),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::BossRush => "Boss-Rush",
            Self::ChapterScenic => "Chapter-Scenic",
            Self::PathTracing => "Path-Tracing",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbQualityBias {
    #[default]
    Balanced,
    Quality,
    Performance,
}

impl WbQualityBias {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "balanced" | "auto" | "bal" => Some(Self::Balanced),
            "quality" | "qual" | "epic" | "visual" => Some(Self::Quality),
            "perf" | "performance" | "fps" | "speed" => Some(Self::Performance),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "Balanced",
            Self::Quality => "Quality",
            Self::Performance => "Performance",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbLumenQuality {
    #[default]
    Auto,
    Perf,
    Balanced,
    Quality,
    Ultra,
}

impl WbLumenQuality {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "perf" | "performance" | "low" => Some(Self::Perf),
            "balanced" | "bal" | "mid" => Some(Self::Balanced),
            "quality" | "qual" | "high" => Some(Self::Quality),
            "ultra" | "cine" | "cinematic" => Some(Self::Ultra),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Perf => "Perf",
            Self::Balanced => "Balanced",
            Self::Quality => "Quality",
            Self::Ultra => "Ultra",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum WbPhysicsTier {
    CompactUma,
    #[default]
    BalancedParallel,
    FlagshipHighRate,
}

impl WbPhysicsTier {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compact" | "compactuma" | "uma" | "low" => Some(Self::CompactUma),
            "balanced" | "balancedparallel" | "mid" => Some(Self::BalancedParallel),
            "flagship" | "flagshiphighrate" | "high" | "ultra" => Some(Self::FlagshipHighRate),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::CompactUma => "Compact UMA",
            Self::BalancedParallel => "Balanced Parallel",
            Self::FlagshipHighRate => "Flagship High-Rate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbFrameGenMode {
    #[default]
    Auto,
    Off,
    DlssG,
    Fsr3Fg,
    DualGpuOptiFlow,
}

impl WbFrameGenMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "off" | "none" | "0" => Some(Self::Off),
            "dlss" | "dlss-g" | "dlssg" | "nvof" => Some(Self::DlssG),
            "fsr" | "fsr3" | "fsr3-fg" | "fsr3fg" => Some(Self::Fsr3Fg),
            "dual" | "dualgpu" | "optiflow" => Some(Self::DualGpuOptiFlow),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::DlssG => "DLSS-G",
            Self::Fsr3Fg => "FSR3 FG",
            Self::DualGpuOptiFlow => "Dual-GPU OptiFlow",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum WbFullRtLevel {
    #[default]
    Off,
    Low,
    Medium,
    High,
}

impl WbFullRtLevel {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" | "sw" => Some(Self::Off),
            "low" | "1" => Some(Self::Low),
            "med" | "medium" | "2" => Some(Self::Medium),
            "high" | "veryhigh" | "ultra" | "3" => Some(Self::High),
            _ => None,
        }
    }
    pub fn code(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off (SW Lumen)",
            Self::Low => "Full RT Low",
            Self::Medium => "Full RT Medium",
            Self::High => "Full RT High",
        }
    }
}

/// Ray-tracing execution mode replacing NVIDIA RTXDI/NRD in TSR mode with cross-vendor Software-PT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbRtMode {
    #[default]
    Auto,
    SoftwarePt,
    Native,
}

impl WbRtMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "software-pt" | "sw-pt" | "swpt" | "hyper-pt" | "replace" | "pseudo-pt" => Some(Self::SoftwarePt),
            "native" | "nvidia" | "rtx" => Some(Self::Native),
            _ => None,
        }
    }
    pub fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::SoftwarePt => "software-pt",
            Self::Native => "native",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::SoftwarePt,
            Self::SoftwarePt => Self::Native,
            Self::Native => Self::Auto,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::SoftwarePt => "Software-PT (HyperLumen)",
            Self::Native => "Native RTX",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbStorageKind {
    Nvme,
    SataSsd,
    Hdd,
    #[default]
    Unknown,
}

impl WbStorageKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Nvme => "NVMe SSD",
            Self::SataSsd => "SATA SSD",
            Self::Hdd => "HDD/SD",
            Self::Unknown => "Unknown",
        }
    }
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nvme" | "nvme ssd" => Self::Nvme,
            "sata" | "ssd" | "sata ssd" => Self::SataSsd,
            "hdd" | "hdd/sd" => Self::Hdd,
            _ => Self::Unknown,
        }
    }
    pub fn recommended_qd(self) -> usize {
        match self {
            Self::Nvme => 12,
            Self::SataSsd | Self::Unknown => 4,
            Self::Hdd => 1,
        }
    }
}

/// *Black Myth: Wukong* chapter/biome scene profiles tuning fog, Lumen, foliage, VSM & Niagara.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbChapterScene {
    #[default]
    Auto,
    Ch1BlackWindForest,
    Ch2YellowWind,
    Ch3NewWestSnow,
    Ch4WebbedHollow,
    Ch5FlamingMountains,
    Ch6MountHuaguo,
}

impl WbChapterScene {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "ch1" | "forest" | "blackwind" | "black-wind" => Some(Self::Ch1BlackWindForest),
            "ch2" | "desert" | "sand" | "yellowwind" | "yellow-wind" => Some(Self::Ch2YellowWind),
            "ch3" | "snow" | "pagoda" | "newwest" | "new-west" => Some(Self::Ch3NewWestSnow),
            "ch4" | "cave" | "webbed" | "hollow" | "webbed-hollow" => Some(Self::Ch4WebbedHollow),
            "ch5" | "fire" | "flame" | "flaming" | "flaming-mountains" => Some(Self::Ch5FlamingMountains),
            "ch6" | "huaguo" | "mount-huaguo" | "open" => Some(Self::Ch6MountHuaguo),
            _ => None,
        }
    }
    pub fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ch1BlackWindForest => "ch1",
            Self::Ch2YellowWind => "ch2",
            Self::Ch3NewWestSnow => "ch3",
            Self::Ch4WebbedHollow => "ch4",
            Self::Ch5FlamingMountains => "ch5",
            Self::Ch6MountHuaguo => "ch6",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Ch1BlackWindForest => "Ch1 Forest",
            Self::Ch2YellowWind => "Ch2 Yellow Wind",
            Self::Ch3NewWestSnow => "Ch3 Snow/Fog",
            Self::Ch4WebbedHollow => "Ch4 Webbed Cave",
            Self::Ch5FlamingMountains => "Ch5 Flaming Mtn",
            Self::Ch6MountHuaguo => "Ch6 Mt Huaguo",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::Ch1BlackWindForest,
            Self::Ch1BlackWindForest => Self::Ch2YellowWind,
            Self::Ch2YellowWind => Self::Ch3NewWestSnow,
            Self::Ch3NewWestSnow => Self::Ch4WebbedHollow,
            Self::Ch4WebbedHollow => Self::Ch5FlamingMountains,
            Self::Ch5FlamingMountains => Self::Ch6MountHuaguo,
            Self::Ch6MountHuaguo => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WbFeatureToggle {
    #[default]
    Auto,
    On,
    Off,
}

impl WbFeatureToggle {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "on" | "1" | "true" | "enable" | "yes" => Some(Self::On),
            "off" | "0" | "false" | "disable" | "no" => Some(Self::Off),
            _ => None,
        }
    }
    pub fn slug(self) -> &'static str {
        match self { Self::Auto => "auto", Self::On => "on", Self::Off => "off" }
    }
    pub fn label(self) -> &'static str {
        match self { Self::Auto => "Auto", Self::On => "On", Self::Off => "Off" }
    }
    pub fn next(self) -> Self {
        match self { Self::Auto => Self::On, Self::On => Self::Off, Self::Off => Self::Auto }
    }
}

#[derive(Clone, Debug, Default)]
pub struct WbSolveOpts {
    pub mode: WukongBoostMode,
    pub upscaler: WukongUpscaler,
    pub upscaler_explicit: bool,
    pub profile: WbGameplayProfile,
    pub chapter: WbChapterScene,
    pub quality_bias: WbQualityBias,
    pub bias_explicit: bool,
    pub lumen_quality: WbLumenQuality,
    pub physics_override: Option<WbPhysicsTier>,
    pub frame_gen: WbFrameGenMode,
    pub full_rt_override: Option<WbFullRtLevel>,
    pub rt_mode: WbRtMode,
    pub tsr_turbo: bool,
    pub auto_bandit: bool,
    pub fog_toggle: WbFeatureToggle,
    pub hair_toggle: WbFeatureToggle,
    pub cloth_toggle: WbFeatureToggle,
    pub async_physics: WbFeatureToggle,
    pub fast_load: bool,
    pub keep_all_on: bool,
    pub respect_ingame: bool,
    pub scale_step_delta: i32,
    pub fixed_scale_override: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct WbSessionCalib {
    pub gpu_name: String,
    pub avg_fps: f32,
    pub p01_low_fps: f32,
    pub gpu_util_pct: f32,
    pub fps_calib_factor: f32,
    pub samples: u32,
}

#[derive(Clone, Debug, Default)]
pub struct WbLogDiagnostic {
    pub log_found: bool,
    pub gpu_hang_detected: bool,
    pub vram_oom_detected: bool,
    pub shader_warnings: usize,
}

/// Parsed UE 5.0/5.1 IoStore `.utoc` (`FIoStoreTocHeader`) metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WbUtocHeaderInfo {
    pub version: u8,
    pub entry_count: u32,
    pub compressed_block_count: u32,
    pub compression_block_size: u32,
    pub partition_count: u32,
    pub container_flags: u8,
    pub is_compressed: bool,
    pub is_encrypted: bool,
    pub is_indexed: bool,
}

/// Parses the first 84+ bytes of a UE5 IoStore `.utoc` header without external crates.
pub fn parse_ue5_utoc_header(bytes: &[u8]) -> Option<WbUtocHeaderInfo> {
    if bytes.len() < 84 || &bytes[0..16] != b"-==--==--==--==-" {
        return None;
    }
    let u32_le = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let version = bytes[16];
    let entry_count = u32_le(24);
    let compressed_block_count = u32_le(28);
    let compression_method_count = u32_le(36);
    let compression_block_size = u32_le(44);
    let partition_count = u32_le(52);
    let container_flags = bytes[80];
    Some(WbUtocHeaderInfo {
        version,
        entry_count,
        compressed_block_count,
        compression_block_size,
        partition_count,
        container_flags,
        is_compressed: (container_flags & 1) != 0 || compression_method_count > 0,
        is_encrypted: (container_flags & 2) != 0,
        is_indexed: (container_flags & 8) != 0,
    })
}

/// Reads only the leading 144 bytes of a `.utoc` file (symlink-safe) and parses its header.
pub fn inspect_ue5_utoc_file(path: &Path) -> Option<WbUtocHeaderInfo> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let mut f = fs::File::open(path).ok()?;
    let mut buf = [0u8; 144];
    let mut filled = 0usize;
    while filled < 84 {
        match f.read(&mut buf[filled..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => filled += n,
        }
    }
    parse_ue5_utoc_header(&buf[..filled])
}

#[derive(Clone, Debug, Default)]
pub struct WbUtocMeta {
    pub utoc_count: usize,
    pub total_toc_mb: f64,
    pub compressed_blocks: u64,
    pub block_kb: u32,
    pub compressed_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct WbLoadBenchReport {
    pub seq_mb_s: f64,
    pub rand_mb_s: f64,
    pub seq_us_per_chunk: f64,
    pub rand_us_per_chunk: f64,
    pub prefetch_mb_s: f64,
    pub prefetch_hit: bool,
    pub unbuffered_ok: bool,
    pub recommended_qd: usize,
    pub recommended_io_buf_kb: u32,
    pub storage_kind: WbStorageKind,
    pub elapsed_ms: f64,
    pub fixture_mb: u64,
    pub dir: String,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct WbIngamePrefs {
    pub parsed: bool,
    pub rtx_level: u8,
    pub rtx_present: bool,
    pub aa_level: u8,
    pub fps_limit: u32,
    pub upscaler_code: Option<u8>,
    pub insert_frame: Option<bool>,
    pub motion_blur: Option<u8>,
}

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
    let mut xs: Vec<f64> = pts
        .iter()
        .filter(|p| p.0.is_finite() && p.1.is_finite() && p.2.is_finite())
        .map(|p| p.0.clamp(0.0, 1.0))
        .filter(|&x| x > 0.0)
        .collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup();
    let mut vol = 0.0;
    let mut prev_x = 0.0;
    let mut yz: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for x in xs {
        let dx = x - prev_x;
        prev_x = x;
        if dx <= 0.0 { continue; }
        yz.clear();
        for p in pts {
            if p.0.is_finite() && p.1.is_finite() && p.2.is_finite() && p.0 >= x - 1e-12 {
                yz.push((p.1.clamp(0.0, 1.0), p.2.clamp(0.0, 1.0)));
            }
        }
        yz.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut area = 0.0;
        let mut max_z = 0.0;
        for &(y, z) in &yz {
            if z > max_z {
                area += y * (z - max_z);
                max_z = z;
            }
        }
        vol += dx * area;
    }
    vol
}

/// Prunes dominated and near-duplicate points in `[0, 1]^3` to return the exact non-dominated 3D Pareto front.
pub fn wb_prune_pareto_3d(pts: &[(f64, f64, f64)]) -> Vec<(f64, f64, f64)> {
    let clean: Vec<(f64, f64, f64)> = pts
        .iter()
        .filter(|p| p.0.is_finite() && p.1.is_finite() && p.2.is_finite())
        .map(|p| (p.0.clamp(0.0, 1.0), p.1.clamp(0.0, 1.0), p.2.clamp(0.0, 1.0)))
        .collect();
    let mut front: Vec<(f64, f64, f64)> = Vec::with_capacity(clean.len());
    for (i, &p) in clean.iter().enumerate() {
        let dominated = clean.iter().enumerate().any(|(j, &q)| {
            i != j
                && q.0 >= p.0 - 1e-12
                && q.1 >= p.1 - 1e-12
                && q.2 >= p.2 - 1e-12
                && (q.0 > p.0 + 1e-12 || q.1 > p.1 + 1e-12 || q.2 > p.2 + 1e-12)
        });
        if dominated {
            continue;
        }
        let dup = front.iter().any(|&f| {
            (f.0 - p.0).abs() < 1e-9 && (f.1 - p.1).abs() < 1e-9 && (f.2 - p.2).abs() < 1e-9
        });
        if !dup {
            front.push(p);
        }
    }
    front
}

fn wb_sanitize_cache_field(s: &str) -> String {
    s.trim()
        .replace(['|', '\r', '\n', '\t'], " ")
        .trim()
        .to_string()
}

fn wb_read_cache_file_safe(path: &Path) -> Option<String> {
    let md = fs::symlink_metadata(path).ok()?;
    if md.file_type().is_symlink() || !md.is_file() || md.len() > 1024 * 1024 {
        return None;
    }
    fs::read_to_string(path).ok()
}

/// Saves Roofline calibration (`v=3` multi-GPU format with optional `throttle_ratio`).
pub fn save_wb_roofline_cache_with_throttle(
    gpu_name: &str,
    tflops: f32,
    bw_gbs: f32,
    throttle_ratio: Option<f32>,
) -> Result<PathBuf, String> {
    if !tflops.is_finite() || !bw_gbs.is_finite() || tflops <= 0.05 || bw_gbs <= 5.0 {
        return Err("Refusing to cache non-finite or zero roofline metrics".to_string());
    }
    let dir = default_wukong_boost_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let p = dir.join("roofline_cache.txt");
    let clean_name = wb_sanitize_cache_field(gpu_name);
    let mut existing_thr: Option<f32> = None;
    let mut entries: Vec<(String, f32, f32, Option<f32>)> = Vec::new();
    if let Some(txt) = wb_read_cache_file_safe(&p) {
        let ver = txt.lines().next().map(str::trim).unwrap_or("");
        if ver == "v=2" || ver == "v=3" {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("entry=") {
                    let mut it = rest.split('|');
                    if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                        let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                        let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                        let tr = it
                            .next()
                            .and_then(|s| s.parse::<f32>().ok())
                            .filter(|v| v.is_finite() && *v > 0.1 && *v <= 1.2);
                        if g.trim().eq_ignore_ascii_case(&clean_name) {
                            existing_thr = tr;
                        } else if tf.is_finite() && bw.is_finite() && tf > 0.05 && bw > 5.0 {
                            entries.push((wb_sanitize_cache_field(g), tf, bw, tr));
                        }
                    }
                }
            }
        }
    }
    let final_thr = throttle_ratio
        .filter(|v| v.is_finite() && *v > 0.1 && *v <= 1.2)
        .or(existing_thr);
    entries.insert(0, (clean_name, tflops, bw_gbs, final_thr));
    entries.truncate(16);
    let mut body = String::from("v=3\n");
    for (g, tf, bw, tr) in entries {
        if let Some(r) = tr {
            let _ = writeln!(body, "entry={g}|{tf:.3}|{bw:.2}|{r:.3}");
        } else {
            let _ = writeln!(body, "entry={g}|{tf:.3}|{bw:.2}");
        }
    }
    wb_write_atomic_str_core(&p, &body)?;
    Ok(p)
}

/// Self-contained atomic file writer (unique `.tmp.<pid>.<seq>`, `sync_all`, Win32 `MoveFileExW` retry)
/// keeping `wukong_boost_core` at `fan_out = 4` (no `deep_io` dependency).
fn wb_write_atomic_str_core(target: &Path, body: &str) -> Result<(), String> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp.{}.{id}", std::process::id()));
    let tmp = target.with_file_name(name);
    {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("create tmp {}: {e}", tmp.display()))?;
        if let Err(e) = f.write_all(body.as_bytes()).and_then(|_| f.sync_all()) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("write tmp {}: {e}", tmp.display()));
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
            fn GetLastError() -> u32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        let src_w: Vec<u16> = tmp.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let dst_w: Vec<u16> = target.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut last_err = 0u32;
        for &delay_ms in &[0u64, 25, 50, 100, 200] {
            if delay_ms > 0 { std::thread::sleep(std::time::Duration::from_millis(delay_ms)); }
            if unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } != 0 {
                return Ok(());
            }
            last_err = unsafe { GetLastError() };
            if !matches!(last_err, 5 | 32 | 33) { break; }
        }
        let _ = fs::remove_file(&tmp);
        return Err(format!("MoveFileExW {} -> {} failed ({last_err})", tmp.display(), target.display()));
    }
    #[cfg(not(windows))]
    {
        if let Err(e) = fs::rename(&tmp, target) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("rename {} -> {}: {e}", tmp.display(), target.display()));
        }
        Ok(())
    }
}

/// Saves Roofline calibration (`v=3` multi-GPU format) preserving any prior `throttle_ratio`.
pub fn save_wb_roofline_cache(gpu_name: &str, tflops: f32, bw_gbs: f32) -> Result<PathBuf, String> {
    save_wb_roofline_cache_with_throttle(gpu_name, tflops, bw_gbs, None)
}

/// Loads cached `v=2`/`v=3` Roofline calibration (`tflops, bw_gbs, throttle_ratio`) for exact GPU name.
pub fn load_wb_roofline_cache_ex(gpu_name: &str) -> Option<(f32, f32, Option<f32>)> {
    let p = default_wukong_boost_data_dir().join("roofline_cache.txt");
    let txt = wb_read_cache_file_safe(&p)?;
    let mut lines = txt.lines();
    let ver = lines.next().map(str::trim).unwrap_or("");
    if ver != "v=2" && ver != "v=3" { return None; }
    let clean_name = wb_sanitize_cache_field(gpu_name);
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("entry=") {
            let mut it = rest.split('|');
            if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                if g.trim().eq_ignore_ascii_case(&clean_name) {
                    let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                    let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                    let tr = it
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v > 0.1 && *v <= 1.2);
                    if tf.is_finite() && bw.is_finite() && tf > 0.05 && bw > 5.0 {
                        return Some((tf, bw, tr));
                    }
                }
            }
        }
    }
    None
}

/// Loads cached Roofline calibration (`tflops, bw_gbs`) for the exact GPU name if present.
pub fn load_wb_roofline_cache(gpu_name: &str) -> Option<(f32, f32)> {
    load_wb_roofline_cache_ex(gpu_name).map(|(tf, bw, _)| (tf, bw))
}

pub fn wb_drive_key(path: &Path) -> String {
    let s = path.to_string_lossy();
    let raw = s.trim();
    if raw.len() >= 8 && raw.as_bytes()[..8].eq_ignore_ascii_case(b"\\\\?\\UNC\\") {
        let rest = &raw[8..];
        let mut parts = rest.split(['\\', '/']).filter(|p| !p.is_empty());
        if let (Some(srv), Some(sh)) = (parts.next(), parts.next()) {
            return format!(r"\\{srv}\{sh}");
        }
    }
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(raw);
    if stripped.starts_with(r"\\") {
        let rest = &stripped[2..];
        let mut parts = rest.split(['\\', '/']).filter(|p| !p.is_empty());
        if let (Some(srv), Some(sh)) = (parts.next(), parts.next()) {
            return format!(r"\\{srv}\{sh}");
        }
    }
    let b = stripped.as_bytes();
    if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
        return format!("{}:", (b[0] as char).to_ascii_uppercase());
    }
    std::env::current_dir()
        .ok()
        .and_then(|c| {
            let cs = c.to_string_lossy();
            let cb = cs.strip_prefix(r"\\?\").unwrap_or(&cs).as_bytes();
            if cb.len() >= 2 && cb[1] == b':' && cb[0].is_ascii_alphabetic() {
                Some(format!("{}:", (cb[0] as char).to_ascii_uppercase()))
            } else {
                None
            }
        })
        .unwrap_or_else(|| "LOCAL".to_string())
}

pub fn save_wb_storage_bench_cache(
    drive_key: &str,
    seq_mb_s: f64,
    rand_mb_s: f64,
    recommended_qd: usize,
    io_buf_kb: u32,
    kind: WbStorageKind,
) -> Result<PathBuf, String> {
    if !seq_mb_s.is_finite() || seq_mb_s <= 1.0 {
        return Err("invalid disk bench speed".to_string());
    }
    let rand_clean = if rand_mb_s.is_finite() && rand_mb_s >= 0.0 { rand_mb_s } else { 0.0 };
    let qd_clean = recommended_qd.clamp(1, 16);
    let buf_clean = io_buf_kb.clamp(64, 1024);
    let dir = default_wukong_boost_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let p = dir.join("load_bench_cache.txt");
    let dk = wb_sanitize_cache_field(drive_key).to_ascii_uppercase();
    let mut rows: Vec<(String, f64, f64, usize, u32, WbStorageKind)> = Vec::new();
    if let Some(txt) = wb_read_cache_file_safe(&p) {
        let ver = txt.lines().next().map(str::trim);
        if matches!(ver, Some("v=1") | Some("v=2")) {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("drive=") {
                    let parts: Vec<&str> = rest.split('|').collect();
                    if parts.len() >= 3 && !parts[0].trim().eq_ignore_ascii_case(&dk) {
                        if let Ok(sv) = parts[1].parse::<f64>() {
                            if sv.is_finite() && sv > 1.0 {
                                if parts.len() >= 6 {
                                    let rv = parts[2].parse::<f64>().unwrap_or(0.0).max(0.0);
                                    let qd = parts[3].parse::<usize>().unwrap_or(4).clamp(1, 16);
                                    let bk = parts[4].parse::<u32>().unwrap_or(256).clamp(64, 1024);
                                    rows.push((parts[0].trim().to_ascii_uppercase(), sv, rv, qd, bk, WbStorageKind::parse(parts[5])));
                                } else {
                                    let kd = WbStorageKind::parse(parts[2]);
                                    let bk = match kd { WbStorageKind::Nvme => 512, WbStorageKind::Hdd => 128, _ => 256 };
                                    rows.push((parts[0].trim().to_ascii_uppercase(), sv, 0.0, kd.recommended_qd(), bk, kd));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    rows.insert(0, (dk, seq_mb_s, rand_clean, qd_clean, buf_clean, kind));
    rows.truncate(16);
    let mut body = String::from("v=2\n");
    for (k, sp, rp, qd, bk, kd) in rows {
        let _ = writeln!(body, "drive={k}|{sp:.1}|{rp:.1}|{qd}|{bk}|{}", kd.label());
    }
    wb_write_atomic_str_core(&p, &body)?;
    Ok(p)
}

pub fn load_wb_storage_bench_cache(drive_key: &str) -> Option<(f64, f64, usize, u32, WbStorageKind)> {
    let p = default_wukong_boost_data_dir().join("load_bench_cache.txt");
    let txt = wb_read_cache_file_safe(&p)?;
    let mut lines = txt.lines();
    let ver = lines.next().map(str::trim)?;
    if !matches!(ver, "v=1" | "v=2") { return None; }
    let dk = wb_sanitize_cache_field(drive_key);
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("drive=") {
            let parts: Vec<&str> = rest.split('|').collect();
            if parts.len() >= 3 && parts[0].trim().eq_ignore_ascii_case(&dk) {
                let sv = parts[1].parse::<f64>().ok()?;
                if sv.is_finite() && sv > 1.0 {
                    if parts.len() >= 6 {
                        let rv = parts[2].parse::<f64>().unwrap_or(0.0).max(0.0);
                        let qd = parts[3].parse::<usize>().unwrap_or(4).clamp(1, 16);
                        let bk = parts[4].parse::<u32>().unwrap_or(256).clamp(64, 1024);
                        return Some((sv, rv, qd, bk, WbStorageKind::parse(parts[5])));
                    }
                    let kd = WbStorageKind::parse(parts[2]);
                    let bk = match kd { WbStorageKind::Nvme => 512, WbStorageKind::Hdd => 128, _ => 256 };
                    return Some((sv, 0.0, kd.recommended_qd(), bk, kd));
                }
            }
        }
    }
    None
}

pub fn save_wb_load_bench_cache(drive_key: &str, mb_s: f64, kind: WbStorageKind) -> Result<PathBuf, String> {
    let bk = match kind { WbStorageKind::Nvme => 512, WbStorageKind::Hdd => 128, _ => 256 };
    save_wb_storage_bench_cache(drive_key, mb_s, 0.0, kind.recommended_qd(), bk, kind)
}

pub fn load_wb_load_bench_cache(drive_key: &str) -> Option<(f64, WbStorageKind)> {
    load_wb_storage_bench_cache(drive_key).map(|(seq, _, _, _, kind)| (seq, kind))
}

pub fn save_wb_session_calib(calib: &WbSessionCalib) -> Result<PathBuf, String> {
    if !calib.avg_fps.is_finite() || calib.avg_fps < 5.0 || calib.samples == 0 {
        return Err("invalid session calibration sample".to_string());
    }
    let dir = default_wukong_boost_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let p = dir.join("session_calib_cache.txt");
    let gn = wb_sanitize_cache_field(&calib.gpu_name);
    let mut rows: Vec<WbSessionCalib> = Vec::new();
    if let Some(txt) = wb_read_cache_file_safe(&p) {
        if txt.lines().next().map(str::trim) == Some("v=2") {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("calib=") {
                    let mut it = rest.split('|');
                    if let (Some(g), Some(af), Some(p1), Some(gu), Some(cf), Some(sm)) =
                        (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
                    {
                        if !g.trim().eq_ignore_ascii_case(&gn) {
                            rows.push(WbSessionCalib {
                                gpu_name: wb_sanitize_cache_field(g),
                                avg_fps: af.parse().unwrap_or(0.0),
                                p01_low_fps: p1.parse().unwrap_or(0.0),
                                gpu_util_pct: gu.parse().unwrap_or(0.0),
                                fps_calib_factor: cf.parse::<f32>().unwrap_or(1.0).clamp(0.4, 2.2),
                                samples: sm.parse().unwrap_or(0),
                            });
                        }
                    }
                }
            }
        }
    }
    rows.insert(0, WbSessionCalib {
        gpu_name: gn,
        avg_fps: calib.avg_fps.clamp(1.0, 1000.0),
        p01_low_fps: if calib.p01_low_fps.is_finite() { calib.p01_low_fps.clamp(1.0, 1000.0) } else { calib.avg_fps },
        gpu_util_pct: if calib.gpu_util_pct.is_finite() { calib.gpu_util_pct.clamp(0.0, 100.0) } else { 0.0 },
        fps_calib_factor: if calib.fps_calib_factor.is_finite() { calib.fps_calib_factor.clamp(0.4, 2.2) } else { 1.0 },
        samples: calib.samples,
    });
    rows.truncate(16);
    let mut body = String::from("v=2\n");
    for r in rows {
        let _ = writeln!(
            body,
            "calib={}|{:.2}|{:.2}|{:.1}|{:.3}|{}",
            r.gpu_name, r.avg_fps, r.p01_low_fps, r.gpu_util_pct, r.fps_calib_factor, r.samples
        );
    }
    wb_write_atomic_str_core(&p, &body)?;
    Ok(p)
}

pub fn load_wb_session_calib(gpu_name: &str) -> Option<WbSessionCalib> {
    let p = default_wukong_boost_data_dir().join("session_calib_cache.txt");
    let txt = wb_read_cache_file_safe(&p)?;
    let mut lines = txt.lines();
    if lines.next().map(str::trim) != Some("v=2") { return None; }
    let gn = wb_sanitize_cache_field(gpu_name);
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("calib=") {
            let mut it = rest.split('|');
            if let (Some(g), Some(af), Some(p1), Some(gu), Some(cf), Some(sm)) =
                (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
            {
                if g.trim().eq_ignore_ascii_case(&gn) {
                    let avg = af.parse::<f32>().ok()?;
                    let fac = cf.parse::<f32>().unwrap_or(1.0);
                    if avg.is_finite() && avg >= 5.0 && fac.is_finite() {
                        return Some(WbSessionCalib {
                            gpu_name: gn,
                            avg_fps: avg,
                            p01_low_fps: p1.parse().unwrap_or(avg),
                            gpu_util_pct: gu.parse().unwrap_or(0.0),
                            fps_calib_factor: fac.clamp(0.4, 2.2),
                            samples: sm.parse().unwrap_or(1),
                        });
                    }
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
    pub secondary_gpu_idx: Option<u32>,
    pub secondary_gpu_name: Option<String>,
    pub nvof_dll_present: bool,
    pub all_displays: Vec<WbDisplayOutputInfo>,
    pub selected_display_idx: u32,
    pub tier: WukongGpuTier,
    pub async_compute_safe: bool,
    pub display_w: u32,
    pub display_h: u32,
    pub display_hz: f64,
    pub hdr10_active: bool,
    pub ram_mb: u64,
    pub logical_cores: usize,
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
    pub dx_flip_vrr_pref_set: bool,
    pub desktop_vram_reserved_mb: u64,
    pub storage_kind: WbStorageKind,
    pub storage_free_gb: f64,
    pub storage_qd: usize,
    pub measured_disk_mb_s: Option<f64>,
    pub measured_disk_rand_mb_s: Option<f64>,
    pub measured_io_buf_kb: Option<u32>,
    pub vrs_tier2_safe: bool,
    pub utoc_meta: WbUtocMeta,
    pub log_diag: WbLogDiagnostic,
    pub session_calib: Option<WbSessionCalib>,
    pub throttle_ratio: Option<f32>,
    pub shader_cache_dirs: Vec<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct WukongBoostPlan {
    pub mode: WukongBoostMode,
    pub upscaler: WukongUpscaler,
    pub profile: WbGameplayProfile,
    pub chapter: WbChapterScene,
    pub quality_bias: WbQualityBias,
    pub lumen_quality: WbLumenQuality,
    pub frame_gen: WbFrameGenMode,
    pub full_rt_level: WbFullRtLevel,
    pub rt_mode: WbRtMode,
    pub software_pt_active: bool,
    pub tsr_turbo: bool,
    pub tsr_update_quality: u32,
    pub tsr_rejection_aa_quality: u32,
    pub tsr_tile_overscan: u32,
    pub tsr_rejection_samples: u32,
    pub tsr_velocity_clamp_samples: u32,
    pub vrs_conservative: bool,
    pub keep_all_on: bool,
    pub respect_ingame: bool,
    pub fast_load: bool,
    pub ultrawide_active: bool,
    pub cpu_bound_reinvested: bool,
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
    pub reflex_mode: u8,
    pub one_frame_thread_lag: bool,
    pub tonemap_sharpen: f32,
    pub vrs_contrast_adaptive: bool,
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
    pub lumen_lighting_update: u32,
    pub lumen_radiosity_update: u32,
    // Deep UE 5.0/5.1 Software Lumen, ShortRangeAO & Translucency
    pub lumen_trace_oct_res: u32,
    pub lumen_adaptive_probe_frac: f32,
    pub lumen_stochastic_interp: bool,
    pub lumen_jitter_width: f32,
    pub lumen_temporal_dist_thresh: f32,
    pub lumen_foliage_backface: bool,
    pub lumen_diffuse_ssao: bool,
    pub lumen_srao_bent_normal: bool,
    pub lumen_srao_downsample: u32,
    pub lumen_srao_temporal: bool,
    pub lumen_trace_mesh_sdfs: bool,
    pub lumen_mesh_sdf_dist_cm: f32,
    pub lumen_card_max_res: u32,
    pub lumen_surface_min_hits: u32,
    pub lumen_mesh_cards_min_size: u32,
    pub lumen_global_sdf_res: u32,
    pub lumen_radiosity_probe_spacing: u32,
    pub lumen_refl_screen_steps: u32,
    pub lumen_refl_bilateral_filter: bool,
    pub lumen_refl_temporal_dist_thresh: f32,
    pub lumen_translucency_grid_px: u32,
    pub lumen_trans_grid_z: u32,
    // VSM, Foliage, Fog, Hair, Niagara & Decals
    pub vsm_physical_pages: u32,
    pub vsm_smrt_rays: u32,
    pub vsm_use_receiver_mask: bool,
    pub vsm_one_pass_proj: bool,
    pub vsm_invalidate_use_hzb: bool,
    pub vsm_smrt_adaptive: bool,
    pub vsm_smrt_dither_scale: f32,
    pub vsm_lod_bias_dir: f32,
    pub vsm_lod_bias_dir_moving: f32,
    pub vsm_lod_bias_local_moving: f32,
    pub vsm_mark_coarse_pages: bool,
    pub vsm_max_light_age: u32,
    pub vsm_max_pages_evict: u32,
    pub foliage_wpo_disable_dist: u32,
    pub foliage_lod_scale: f32,
    pub foliage_min_screen_size: f32,
    pub decal_fade_screen_size_mult: f32,
    pub volumetric_fog: bool,
    pub fog_grid_px: u32,
    pub fog_grid_z: u32,
    pub fog_conservative_depth: bool,
    pub hair_strands_enabled: bool,
    pub hair_lod_mode: u32,
    pub hair_msaa_spp: u32,
    pub hair_sky_samples: u32,
    pub hair_sim_substeps: u32,
    pub hair_sim_iters: u32,
    pub hair_use_single_guide: bool,
    // RDG, Streaming, Nanite, VT, GC, Audio & IO Dispatcher
    pub nanite_max_px_per_edge: f32,
    pub nanite_pool_mb: u32,
    pub nanite_bw_limit_mb_s: f32,
    pub nanite_stream_async: bool,
    pub streaming_pool_mb: u32,
    pub streaming_temp_mb: u32,
    pub stream_async_time_limit_ms: f32,
    pub stream_priority_extra_ms: f32,
    pub stream_actors_update_ms: f32,
    pub stream_unreg_comp_ms: f32,
    pub d3d12_max_frame_latency: u32,
    pub auto_bandit_delta: i32,
    pub bandit_updates: u64,
    pub bandit_arm_idx: usize,
    pub bandit_lumen_shift: i8,
    pub stream_amortize_copy: bool,
    pub stream_max_tex_per_frame: u32,
    pub stream_static_comp_per_frame: u32,
    pub stream_hidden_prim_scale: f32,
    pub lumen_rough_spec_max_rough: f32,
    pub lumen_hzb_fullres_depth: bool,
    pub sky_transmittance_small_fmt: bool,
    pub translucency_vol_dim: u32,
    pub tsr_flicker_max_luma: f32,
    pub vt_pool_scale: f32,
    pub vt_max_uploads: u32,
    pub vt_max_tiles_per_frame: u32,
    pub vt_feedback_factor: u32,
    pub max_anisotropy: u32,
    pub rdg_cull_merge_parallel: bool,
    pub d3d12_cmd_batch_discard: bool,
    pub occlusion_parallel_prim_fetch: bool,
    pub mesh_draw_dynamic_instancing: bool,
    pub mesh_draw_use_cached: bool,
    pub bloom_async_compute: bool,
    pub gc_clustering: bool,
    pub audio_max_channels: u32,
    pub io_disp_buffer_mb: u32,
    pub io_disp_buffer_kb: u32,
    pub io_disp_cache_mb: u32,
    pub io_disp_decomp_workers: u32,
    pub io_disp_decomp_on_starvation: bool,
    pub io_disp_sort_by_offset: bool,
    pub level_stream_reg_granularity: u32,
    pub level_stream_unreg_granularity: u32,
    pub pso_precache_proxy_delay: u32,
    pub fast_load_priority_only: bool,
    pub pso_keep_in_memory: bool,
    pub pso_keep_graphics_max: u32,
    pub pso_keep_compute_max: u32,
    pub overlap_level_streaming: bool,
    pub force_gc_after_stream_out: bool,
    pub cont_inc_gc_pending_purge: bool,
    pub rt_pool_min_mb: u32,
    pub rt_pool_multi_alias: bool,
    pub skylight_capture_timeslice: bool,
    pub parallel_prepass_post: bool,
    pub d3d12_residency_mgmt: bool,
    // Deep Chaos Physics / Cloth / RBAN / AABB
    pub physics_tier: WbPhysicsTier,
    pub chaos_async_physics: bool,
    pub presented_fps_target: u32,
    pub phys_harmonic_hz: u32,
    pub phys_substeps: u32,
    pub phys_max_substep_dt: f32,
    pub phys_max_delta_time: f32,
    pub chaos_solver_iterations: u32,
    pub chaos_pushout_iterations: u32,
    pub chaos_projection_iterations: u32,
    pub chaos_constraint_pool_warm: u32,
    pub chaos_min_parallel_task_size: u32,
    pub chaos_cloth_enabled: bool,
    pub chaos_cloth_tethers: bool,
    pub chaos_cloth_min_batch: u32,
    pub chaos_cloth_substeps: u32,
    pub chaos_cloth_iters: u32,
    pub chaos_ccd_tight_bbox: bool,
    pub chaos_break_only_strained: bool,
    pub chaos_max_active_clusters: u32,
    pub chaos_rban_enabled: bool,
    pub chaos_rban_substeps: u32,
    pub chaos_aabb_slice_sec: f32,
    pub chaos_worker_threads: u32,
    pub chaos_partial_island_sleep: bool,
    pub chaos_per_advance_breaks: u32,
    pub niagara_emitter_budget: f32,
    pub niagara_global_sdf_trace: bool,
    pub water_refract_ds: u32,
    pub water_vsm_filter: bool,
    pub vsm_wpo_lod_bias: u32,
    pub phys_offload_backend: &'static str,
    // v3.4.0 Optimality, Thermal Scaling & Deep Quality/Performance CVars
    pub thermal_throttle_applied: bool,
    pub thermal_scale: f32,
    pub dynamic_res_enabled: bool,
    pub motion_blur_quality: u32,
    pub lumen_irradiance_format: u32,
    pub lumen_fast_update_amount: f32,
    pub lumen_srao_max_albedo: f32,
    pub lumen_srao_foliage_strength: f32,
    pub lumen_rc_clipmap_extent: f32,
    pub lumen_rc_grid_res: u32,
    pub lumen_rc_keep_frames: u32,
    pub lumen_refl_foliage_max_rough: f32,
    pub lumen_refl_ss_recon: bool,
    pub lumen_refl_ss_rough_scale: f32,
    pub lumen_trans_front_refl: bool,
    pub lumen_direct_lighting_update: u32,
    pub lumen_far_field: bool,
    pub lumen_heightfield_steps: u32,
    pub lumen_card_capture_factor: f32,
    pub lumen_card_texel_density: f32,
    pub tsr_separate_translucency: bool,
    pub tsr_exposure_offset: f32,
    pub upscale_quality: u32,
    pub vsm_smrt_max_ray_angle: f32,
    pub shadow_radius_threshold: f32,
    pub cloud_sample_min: u32,
    pub cloud_view_max_samples: u32,
    pub cloud_dist_max_samples: f32,
    pub cloud_rt_mode: u32,
    pub sky_aerial_lut_width: u32,
    pub sky_sample_count_max: f32,
    pub fog_inject_shadowed_sep: bool,
    pub water_reflection: bool,
    pub view_distance_scale: f32,
    pub hlod_distance_scale: f32,
    pub skeletal_mesh_lod_bias: u32,
    pub landscape_lod_dist_scale: f32,
    pub light_max_draw_dist_scale: f32,
    // Coupled MaxSAT / Pareto metrics
    pub lumen_solved_lvl: u8,
    pub hair_solved_lvl: u8,
    pub vsm_solved_lvl: u8,
    pub fog_solved_lvl: u8,
    pub nanite_solved_lvl: u8,
    pub post_solved_lvl: u8,
    pub maxsat_ok: bool,
    pub pareto_frontier_size: usize,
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
    let nv_table: &[(&str, f32)] = &[
        // NVIDIA Laptop entries BEFORE desktop substrings to avoid false matches
        ("5090 laptop", 46.0), ("5080 laptop", 36.0), ("5070 ti laptop", 28.0), ("5070 laptop", 19.0),
        ("5060 laptop", 12.8), ("5050 laptop", 9.5), ("4090 laptop", 40.0), ("4080 laptop", 34.0), ("4070 laptop", 15.6),
        ("4060 laptop", 11.6), ("4050 laptop", 9.0), ("3080 ti laptop", 23.0), ("3080 laptop", 19.0),
        ("3070 ti laptop", 18.0), ("3070 laptop", 16.0), ("3060 laptop", 10.9), ("3050 6gb laptop", 6.8),
        ("3050 laptop", 5.5), ("2050", 4.8),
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
        ("titan rtx", 16.3), ("titan v", 14.9), ("gv100", 14.8), ("titan xp", 12.1),
        ("titan x", 11.0), ("rtx pro 6000", 125.0), ("rtx pro 5000", 70.0), ("rtx pro 4500", 50.0), ("rtx pro 4000", 36.0),
        ("rtx 6000 ada", 91.1), ("rtx 5000 ada", 65.3), ("rtx 4500 ada", 39.6), ("rtx 4000 sff ada", 19.2), ("rtx 4000 ada", 26.7), ("rtx 2000 ada", 12.0),
        ("quadro rtx 8000", 16.3), ("quadro rtx 6000", 16.3), ("quadro rtx 5000", 11.2), ("quadro rtx 4000", 7.1),
        ("2080 max-q", 7.5), ("2070 max-q", 5.8), ("2060 max-q", 5.2),
        ("2080 super", 11.2), ("2080 ti", 13.4), ("2080", 10.1),
        ("2070 super", 9.1), ("2070", 7.5), ("2060 super", 7.2), ("2060", 6.5),
        ("1660 ti", 5.4), ("1660 super", 5.0), ("1660", 5.0), ("1650 super", 4.4), ("1650 ti", 2.6), ("1650", 3.0),
        ("1080 ti", 11.3), ("1080", 8.9), ("1070 ti", 8.2), ("1070", 6.5),
        ("1060", 4.4), ("1050 ti", 2.1), ("1050", 1.8), ("1030", 1.1),
        ("mx570", 3.4), ("mx550", 2.4), ("mx450", 2.1), ("mx350", 1.5), ("mx330", 1.1),
        ("mx250", 1.2), ("mx150", 1.1), ("940mx", 0.9),
        ("gtx 980 ti", 6.1), ("gtx 980", 5.0), ("gtx 970", 3.9), ("gtx 960", 2.4), ("gtx 950", 1.8),
        ("gtx 880m", 2.8), ("gtx 780m", 2.4), ("gtx 680m", 1.9), ("gtx 760m", 1.1),
    ];
    let amd_table: &[(&str, f32)] = &[
        // AMD RDNA 1-4 / Strix Halo / Krackan / Handheld Z1-Z2 / Vega / Polaris / PRO
        ("9070 xt", 48.0), ("9070 gre", 34.0), ("9070", 36.0), ("9060 xt", 25.6), ("9060", 20.0),
        ("w7900", 61.3), ("w7800", 45.2), ("w7700", 28.3), ("w7600", 19.5), ("w7500", 12.1),
        ("7900m", 32.0), ("7700s", 22.0), ("7600m", 16.0), ("7600s", 16.0),
        ("7900 xtx", 61.4), ("7900 xt", 51.5), ("7900 gre", 46.0), ("7800 xt", 37.3),
        ("7700 xt", 35.2), ("7600 xt", 22.6), ("7600", 21.7),
        ("6800m", 13.5), ("6700m", 9.0), ("6600m", 7.3),
        ("6950 xt", 23.6), ("6900 xt", 23.0), ("6800 xt", 20.7), ("6800", 16.2),
        ("6750 xt", 13.3), ("6700 xt", 13.2), ("6700", 11.4), ("6650 xt", 10.8), ("6600 xt", 10.6),
        ("6600", 8.9), ("6500 xt", 5.8), ("6400", 3.6),
        // RX 5500/5600/5700 MUST precede RX 550/560/570 substring checks
        ("5700 xt", 9.8), ("5700m", 7.9), ("5700", 8.0), ("5600 xt", 7.2), ("5600m", 6.2), ("5600", 7.0), ("5500 xt", 5.2), ("5500m", 4.6), ("5500", 5.0),
        ("radeon vii", 13.8),
        ("vega 64", 12.7), ("vega 56", 10.5),
        ("rx 590", 7.1), ("rx 580", 6.2), ("rx 570", 5.1), ("rx 560", 2.6), ("rx 550", 1.2),
        ("8060s", 14.0), ("8050s", 10.8), ("8040s", 8.6), ("8030s", 7.2), ("8020s", 5.6),
        ("z1 extreme", 4.3), ("z2 extreme", 4.8), ("z2 go", 2.9), ("z2", 4.8), ("z1", 1.4),
        ("890m", 5.2), ("880m", 4.1), ("860m", 3.1), ("840m", 1.5), ("820m", 0.8),
        ("780m", 4.1), ("760m", 2.8), ("740m", 1.4),
        ("680m", 3.4), ("660m", 1.5), ("610m", 0.6),
        ("van gogh", 1.6), ("custom gpu 0405", 1.6), ("custom gpu 0932", 1.7),
        ("vega 11", 1.8), ("vega 10", 1.6), ("vega 8", 1.4), ("vega 7", 1.5), ("vega 6", 1.2),
        ("vega 3", 0.5), ("radeon(tm) graphics", 1.3), ("amd radeon graphics", 1.3),
    ];
    let intel_table: &[(&str, f32)] = &[
        // Intel Arc / Battlemage / Mobile / Meteor Lake / Lunar Lake / Iris Xe / UHD
        ("b580", 13.5), ("b570", 10.8), ("b390", 6.8), ("b380", 6.0), ("b370", 5.2), ("b350", 4.2),
        ("a770m", 16.9), ("a770", 19.7), ("a750", 17.2), ("a730m", 12.6), ("a580", 12.2),
        ("a550m", 8.2), ("a380", 4.2), ("a370m", 4.2), ("a310", 3.1),
        ("140v", 4.0), ("130v", 3.2), ("120v", 2.6), ("140t", 4.4), ("130t", 3.4), ("120t", 2.7),
        ("arc(tm) graphics", 4.3), ("arc graphics", 4.3),
        ("iris(r) xe", 1.9), ("iris xe", 1.9), ("iris(r) plus", 1.1), ("iris plus", 1.1),
        ("uhd graphics 770", 0.8), ("uhd 770", 0.8),
        ("uhd graphics 750", 0.8), ("uhd 750", 0.8),
        ("uhd graphics 730", 0.6), ("uhd 730", 0.6),
        ("uhd graphics 630", 0.45), ("uhd 630", 0.45), ("uhd", 0.55),
    ];
    let other_table: &[(&str, f32)] = &[
        ("adreno x2", 5.5), ("adreno x1-85", 3.8), ("adreno x1-45", 1.7), ("x1-85", 3.8), ("x1-45", 1.7), ("adreno", 2.2),
        ("warp", 0.4), ("basic render", 0.4),
    ];
    if matches!(vendor, GpuVendor::Nvidia | GpuVendor::Other) {
        if n.contains("3050") && n.contains("laptop") {
            return if n.contains("6gb") || vram_mb >= 5_500 { 6.8 } else { 5.5 };
        }
        for &(pat, tf) in nv_table { if n.contains(pat) { return tf; } }
    }
    if matches!(vendor, GpuVendor::Amd | GpuVendor::Other) {
        for &(pat, tf) in amd_table { if n.contains(pat) { return tf; } }
    }
    if matches!(vendor, GpuVendor::Intel | GpuVendor::Other) {
        for &(pat, tf) in intel_table { if n.contains(pat) { return tf; } }
    }
    for &(pat, tf) in other_table {
        if n.contains(pat) { return tf; }
    }
    if is_integrated || vram_mb <= 512 {
        if shared_ram_mb >= 12_000 { 1.6 } else { 1.0 }
    } else if vram_mb >= 16_000 {
        match vendor { GpuVendor::Nvidia => 34.0, GpuVendor::Amd => 30.0, _ => 14.0 }
    } else if vram_mb >= 10_000 { 16.0 } else if vram_mb >= 7_500 { 10.5 }
    else if vram_mb >= 5_500 { 7.5 } else if vram_mb >= 3_500 { 2.6 } else { 1.2 }
}

pub fn estimate_wb_gpu_bw_gbs(eff_tflops: f32, vram_mb: u64, is_uma: bool) -> f32 {
    if is_uma {
        if eff_tflops >= 6.0 { 220.0 }
        else if eff_tflops >= 2.8 { 96.0 }
        else if eff_tflops >= 1.3 { 54.0 }
        else { 34.0 }
    } else if eff_tflops >= 35.0 {
        (vram_mb as f32 / 1024.0 * 44.0).clamp(480.0, 1_800.0)
    } else {
        (vram_mb as f32 / 1024.0 * 32.0).clamp(48.0, 960.0)
    }
}

pub fn classify_gpu_tier(tflops: f32, vram_mb: u64, shared_ram_mb: u64, is_integrated: bool) -> WukongGpuTier {
    let tflops = if tflops.is_finite() { tflops.max(0.0) } else { 0.5 };
    // Windows WDDM already sets DXGI SharedSystemMemory = TotalSystemRAM / 2; apply 3/4 headroom (not /2 again).
    let eff_mem = if is_integrated || vram_mb <= 512 { ((shared_ram_mb * 3) / 4).max(vram_mb) } else { vram_mb };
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
        GpuVendor::Nvidia => !(n.contains("gtx 7") || n.contains("gtx 8") || n.contains("gtx 9") || n.contains("gtx 10")
            || n.contains("1050") || n.contains("1060") || n.contains("1070") || n.contains("1080")
            || n.contains("1030") || n.contains("gt 1030") || n.contains("titan x")
            || n.contains("quadro p") || n.contains("quadro m") || wb_is_legacy_geforce_mx(&n)),
        GpuVendor::Amd => {
            let is_rdna1_5k = n.contains("5500") || n.contains("5600") || n.contains("5700");
            let is_polaris_5xx = !is_rdna1_5k && (n.contains("rx 550") || n.contains("rx 560") || n.contains("rx 570"));
            !(n.contains("rx 460") || n.contains("rx 470") || n.contains("rx 480")
                || is_polaris_5xx
                || n.contains("rx 580") || n.contains("rx 590") || n.contains("vega")
                || n.contains("radeon(tm) graphics") || n.contains("amd radeon graphics"))
        }
        GpuVendor::Intel => n.contains("arc") || n.contains("b580") || n.contains("b570") || n.contains("b390")
            || n.contains("140v") || n.contains("130v") || n.contains("140t") || n.contains("130t"),
        GpuVendor::Other => false,
    }
}

/// Returns `true` for GPUs with hardware NVIDIA Tensor Cores supporting DLSS Super Resolution.
pub fn supports_dlss(adapter_name: &str, vendor: GpuVendor) -> bool {
    if vendor != GpuVendor::Nvidia { return false; }
    let n = adapter_name.to_ascii_lowercase();
    n.contains("rtx")
}

/// Returns `true` for GPUs supporting DLSS Frame Generation (RTX 40/50 Ada/Blackwell + HAGS not disabled).
pub fn supports_dlss_g(adapter_name: &str, vendor: GpuVendor, hags_enabled: Option<bool>) -> bool {
    if vendor != GpuVendor::Nvidia || hags_enabled == Some(false) { return false; }
    let n = adapter_name.to_ascii_lowercase();
    const PATS: &[&str] = &[
        "4050", "4060", "4070", "4080", "4090",
        "5050", "5060", "5070", "5080", "5090",
        "ada", "pro 6000", "pro 5000", "pro 4500", "pro 4000", "pro 2000", "blackwell",
    ];
    n.contains("rtx") && PATS.iter().any(|p| n.contains(p))
}

fn wb_is_legacy_geforce_mx(n: &str) -> bool {
    n.contains("mx110") || n.contains("mx130") || n.contains("mx150") || n.contains("mx230")
        || n.contains("mx250") || n.contains("mx330") || n.contains("mx350") || n.contains("mx450")
        || n.contains("mx550") || n.contains("mx570") || n.contains("940mx") || n.contains("930mx")
}

/// Returns `true` for GPUs with hardware DirectX 12 Variable Rate Shading Tier 2 support.
pub fn supports_vrs_tier2(name: &str, vendor: GpuVendor) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("warp") || n.contains("basic render") || n.contains("uhd")
        || n.contains("hd graphics") || n.contains("iris plus") || n.contains("gtx 9")
        || n.contains("gtx 10") || wb_is_legacy_geforce_mx(&n) || n.contains("vega")
        || n.contains("rx 550") || n.contains("rx 560") || n.contains("rx 570")
        || n.contains("rx 580") || n.contains("rx 590")
        || n.contains("radeon(tm) graphics") || n.contains("amd radeon graphics")
    {
        return false;
    }
    match vendor {
        GpuVendor::Nvidia => n.contains("rtx") || n.contains("gtx 16") || n.contains("1660") || n.contains("1650"),
        GpuVendor::Amd => {
            if n.contains("5500") || n.contains("5600") || n.contains("5700") { return false; }
            n.contains("rx 6") || n.contains("rx 7") || n.contains("rx 9")
                || n.contains("6400") || n.contains("6500") || n.contains("6600") || n.contains("6650")
                || n.contains("6700") || n.contains("6750") || n.contains("6800") || n.contains("6900")
                || n.contains("6950") || n.contains("7600") || n.contains("7700") || n.contains("7800")
                || n.contains("7900") || n.contains("9060") || n.contains("9070")
                || n.contains("610m") || n.contains("660m") || n.contains("680m")
                || n.contains("740m") || n.contains("760m") || n.contains("780m")
                || n.contains("820m") || n.contains("840m") || n.contains("860m")
                || n.contains("880m") || n.contains("890m")
                || n.contains("6550") || n.contains("6850")
                || n.contains("w6600") || n.contains("w6800") || n.contains("w7500")
                || n.contains("w7600") || n.contains("w7700") || n.contains("w7800") || n.contains("w7900")
                || n.contains("8020s") || n.contains("8030s") || n.contains("8040s")
                || n.contains("8050s") || n.contains("8060s")
                || n.contains("van gogh") || n.contains("custom gpu 0405") || n.contains("custom gpu 0932")
                || n.contains("ryzen z1") || n.contains("z1 extreme") || n.contains("z2 extreme") || n.contains("z2 go")
        }
        GpuVendor::Intel => {
            n.contains("arc") || n.contains("b570") || n.contains("b580")
                || n.contains("b350") || n.contains("b370") || n.contains("b380") || n.contains("b390")
                || n.contains("a310") || n.contains("a370") || n.contains("a380")
                || n.contains("a550") || n.contains("a580") || n.contains("a730") || n.contains("a750") || n.contains("a770")
                || n.contains("120v") || n.contains("130v") || n.contains("140v")
                || n.contains("120t") || n.contains("130t") || n.contains("140t")
        }
        GpuVendor::Other => false,
    }
}

/// Selects the strongest adapter, preventing weak dGPUs (e.g. MX150/GT 1030/GTX 1050 Ti) from beating strong >=6 TF APUs.
pub fn select_preferred_wb_gpu_index(gpus: &[WbGpuAdapterInfo]) -> Option<usize> {
    gpus.iter()
        .enumerate()
        .max_by_key(|(_, g)| {
            let tf = estimate_gpu_tflops(
                &g.name,
                g.vendor,
                g.dedicated_vram_mb,
                g.shared_ram_mb,
                g.is_integrated,
            )
            .max(0.0);
            let tier_pref = if tf >= 6.0 || (!g.is_integrated && tf > 4.0) {
                2u8
            } else if tf >= 2.5 {
                1u8
            } else {
                0u8
            };
            (tier_pref, (tf * 10.0) as u32, (!g.is_integrated) as u8, g.dedicated_vram_mb, g.live_budget_mb)
        })
        .map(|(i, _)| i)
}

fn probe_wb_nvof_dll_present() -> bool {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryExA(name: *const u8, hfile: *mut std::ffi::c_void, flags: u32) -> isize;
            fn FreeLibrary(hmod: isize) -> i32;
        }
        const LOAD_LIBRARY_AS_DATAFILE: u32 = 0x0000_0002;
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        static HAS_NVOF: OnceLock<bool> = OnceLock::new();
        *HAS_NVOF.get_or_init(|| unsafe {
            let h = LoadLibraryExA(
                c"nvofapi64.dll".as_ptr().cast(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_AS_DATAFILE,
            );
            if h != 0 {
                let _ = FreeLibrary(h);
                true
            } else {
                false
            }
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Probes physical storage class (NVMe / SATA SSD / HDD-SD) and free GB with UNC timeout guard.
pub fn probe_wb_storage_info(target_path: &Path) -> (WbStorageKind, f64) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::ptr::null_mut;
        #[repr(C)]
        struct StoragePropertyQuery { property_id: u32, query_type: u32, additional: [u8; 4] }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(dir: *const u16, free_avail: *mut u64, total: *mut u64, total_free: *mut u64) -> i32;
            fn GetVolumePathNameW(file: *const u16, vol: *mut u16, len: u32) -> i32;
            fn GetVolumeNameForVolumeMountPointW(mp: *const u16, vol: *mut u16, len: u32) -> i32;
            fn CreateFileW(name: *const u16, access: u32, share: u32, sec: *mut c_void, disp: u32, flags: u32, tmpl: *mut c_void) -> *mut c_void;
            fn DeviceIoControl(dev: *mut c_void, code: u32, in_b: *const c_void, in_sz: u32, out_b: *mut c_void, out_sz: u32, ret: *mut u32, ovl: *mut c_void) -> i32;
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
        let to_w = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let resolved_buf;
        let path_s = if target_path.is_relative() {
            resolved_buf = std::env::current_dir().map(|c| c.join(target_path)).unwrap_or_else(|_| target_path.to_path_buf());
            resolved_buf.to_string_lossy()
        } else {
            target_path.to_string_lossy()
        };
        let norm_s = path_s.as_ref();
        let is_unc = (norm_s.len() >= 8 && norm_s.as_bytes()[..8].eq_ignore_ascii_case(b"\\\\?\\UNC\\"))
            || (norm_s.starts_with(r"\\") && !norm_s.starts_with(r"\\?\"));
        if is_unc {
            return (WbStorageKind::Unknown, 0.0);
        }
        let stripped = norm_s.strip_prefix(r"\\?\").unwrap_or(norm_s);
        let b = stripped.as_bytes();
        let Some(dl) = (if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
            Some((b[0] as char).to_ascii_uppercase())
        } else { None }) else {
            return (WbStorageKind::Unknown, 0.0);
        };
        let root_str = format!("{dl}:\\");
        let mut dev_path = format!(r"\\.\{dl}:");
        let mut vol_mp = [0u16; 1024];
        let mut vol_guid = [0u16; 64];
        let mut free_root = root_str.clone();
        let w_in = to_w(stripped);
        unsafe {
            if GetVolumePathNameW(w_in.as_ptr(), vol_mp.as_mut_ptr(), vol_mp.len() as u32) != 0 {
                let mn = vol_mp.iter().position(|&c| c == 0).unwrap_or(0);
                if mn >= 2 {
                    free_root = String::from_utf16_lossy(&vol_mp[..mn]);
                }
                if GetVolumeNameForVolumeMountPointW(vol_mp.as_ptr(), vol_guid.as_mut_ptr(), vol_guid.len() as u32) != 0 {
                    let n = vol_guid.iter().position(|&c| c == 0).unwrap_or(0);
                    if n > 4 {
                        let s = String::from_utf16_lossy(&vol_guid[..n]);
                        dev_path = s.trim_end_matches('\\').to_string();
                    }
                }
            }
        }
        let w_root = to_w(&free_root);
        let (mut free_avail, mut total_b, mut total_f) = (0u64, 0u64, 0u64);
        let free_gb = unsafe {
            if GetDiskFreeSpaceExW(w_root.as_ptr(), &mut free_avail, &mut total_b, &mut total_f) != 0 {
                free_avail as f64 / (1024.0 * 1024.0 * 1024.0)
            } else { 0.0 }
        };
        let w_dev = to_w(&dev_path);
        let mut kind = WbStorageKind::Unknown;
        unsafe {
            let h = CreateFileW(w_dev.as_ptr(), 0, 3, null_mut(), 3, 0, null_mut());
            if !h.is_null() && h as isize != -1 {
                let q = StoragePropertyQuery { property_id: 0, query_type: 0, additional: [0; 4] };
                let mut out = [0u8; 512];
                let mut ret = 0u32;
                if DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, (&q as *const StoragePropertyQuery).cast(), std::mem::size_of::<StoragePropertyQuery>() as u32, out.as_mut_ptr().cast(), out.len() as u32, &mut ret, null_mut()) != 0
                    && ret >= 32
                {
                    let bus_type = out[28];
                    if matches!(bus_type, 17 | 18 | 19) {
                        kind = WbStorageKind::Nvme;
                    } else if bus_type == 12 || bus_type == 13 {
                        kind = WbStorageKind::Hdd; // SD / MMC cards
                    } else {
                        let qs = StoragePropertyQuery { property_id: 7, query_type: 0, additional: [0; 4] };
                        let mut out_s = [0u8; 16];
                        let mut ret_s = 0u32;
                        if DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, (&qs as *const StoragePropertyQuery).cast(), std::mem::size_of::<StoragePropertyQuery>() as u32, out_s.as_mut_ptr().cast(), out_s.len() as u32, &mut ret_s, null_mut()) != 0
                            && ret_s >= 12
                        {
                            kind = if out_s[8] != 0 { WbStorageKind::Hdd } else { WbStorageKind::SataSsd };
                        } else {
                            kind = WbStorageKind::SataSsd;
                        }
                    }
                }
                CloseHandle(h);
            }
        }
        (kind, free_gb)
    }
    #[cfg(not(windows))]
    {
        let _ = target_path;
        (WbStorageKind::Unknown, 0.0)
    }
}

/// Benchmarks unbuffered sequential + random 256 KiB reads and standby prefetch on a 16 MiB temp fixture.
pub fn run_wb_load_bench_full(target_dir: &Path) -> Result<WbLoadBenchReport, String> {
    use std::io::Write as _;
    use std::time::Instant;
    const FIXTURE_BYTES: usize = 16 * 1024 * 1024;
    const CHUNK: usize = 256 * 1024;
    const CHUNKS: usize = FIXTURE_BYTES / CHUNK;

    let t0 = Instant::now();
    let dir = if target_dir.is_dir() { target_dir.to_path_buf() } else { default_wukong_boost_data_dir() };
    let _ = fs::create_dir_all(&dir);
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut temp_guard: Option<PathBuf> = None;
    let probe_cand = dir.join(format!("wb_load_bench_{}_{}.tmp", std::process::id(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut row = vec![0u8; CHUNK];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in row.as_chunks_mut::<8>().0 {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        chunk.copy_from_slice(&rng.to_le_bytes());
    }
    let find_ro_fixture = |root: &Path| -> Option<PathBuf> {
        let paks = root.join("b1").join("Content").join("Paks");
        for search_dir in [root, paks.as_path()] {
            let Ok(rd) = fs::read_dir(search_dir) else { continue };
            for ent in rd.flatten().take(64) {
                let p = ent.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if matches!(ext.as_str(), "ucas" | "pak") {
                    if let Ok(md) = ent.metadata() {
                        if md.is_file() && md.len() >= FIXTURE_BYTES as u64 {
                            return Some(p);
                        }
                    }
                }
            }
        }
        None
    };
    let (probe, bench_dir) = match fs::OpenOptions::new().write(true).create_new(true).open(&probe_cand) {
        Ok(mut f) => {
            for i in 0..CHUNKS {
                row[0] = i as u8;
                f.write_all(&row).map_err(|e| format!("write bench file: {e}"))?;
            }
            let _ = f.flush();
            let _ = f.sync_all();
            temp_guard = Some(probe_cand.clone());
            (probe_cand, dir.clone())
        }
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            if let Some(ro) = find_ro_fixture(&dir) {
                (ro, dir.clone())
            } else {
                let fb_dir = default_wukong_boost_data_dir();
                fs::create_dir_all(&fb_dir).map_err(|e2| format!("mkdir {}: {e2}", fb_dir.display()))?;
                let fb_probe = fb_dir.join(format!("wb_load_bench_{}_{}.tmp", std::process::id(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
                let mut f = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&fb_probe)
                    .map_err(|e2| format!("create bench file: {e2}"))?;
                for i in 0..CHUNKS {
                    row[0] = i as u8;
                    f.write_all(&row).map_err(|e2| format!("write bench file: {e2}"))?;
                }
                let _ = f.flush();
                let _ = f.sync_all();
                temp_guard = Some(fb_probe.clone());
                (fb_probe, fb_dir)
            }
        }
        Err(e) => return Err(format!("create bench file: {e}")),
    };
    struct RemoveOnDrop(Option<PathBuf>);
    impl Drop for RemoveOnDrop { fn drop(&mut self) { if let Some(p) = self.0.take() { let _ = fs::remove_file(p); } } }
    let _cleanup = RemoveOnDrop(temp_guard);

    let t_pf = Instant::now();
    let (pf_bytes, prefetch_hit) = prefetch_file_standby_win32(&probe, FIXTURE_BYTES as u64).unwrap_or((0, false));
    let prefetch_mb_s = (pf_bytes as f64 / (1024.0 * 1024.0)) / t_pf.elapsed().as_secs_f64().max(1e-6);

    let (unbuffered_ok, seq_mb_s, seq_us_per_chunk, rand_mb_s, rand_us_per_chunk) =
        match bench_unbuffered_file_win32(&probe, CHUNK) {
            Some((sm, su, rm, ru)) => (true, sm, su, rm, ru),
            None => (false, 0.0, 0.0, 0.0, 0.0),
        };
    let eff_seq = if unbuffered_ok && seq_mb_s > 1.0 { seq_mb_s } else {
        let tr = Instant::now();
        let mut got = 0u64;
        if let Ok(mut f) = fs::File::open(&probe) {
            while got < FIXTURE_BYTES as u64 {
                match f.read(&mut row) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got += n as u64,
                }
            }
        }
        (got as f64 / (1024.0 * 1024.0)) / tr.elapsed().as_secs_f64().max(1e-6)
    };
    // Only classify & cache storage_kind from unbuffered I/O; 256 KiB random on SATA SSD exceeds 300 MB/s,
    // so use sequential throughput (>=750 MB/s -> NVMe, >=170 MB/s -> SATA SSD).
    let storage_kind = if !unbuffered_ok {
        probe_wb_storage_info(&bench_dir).0
    } else if eff_seq >= 750.0 {
        WbStorageKind::Nvme
    } else if eff_seq >= 170.0 {
        WbStorageKind::SataSsd
    } else {
        WbStorageKind::Hdd
    };
    let (recommended_qd, recommended_io_buf_kb) = if storage_kind == WbStorageKind::Nvme {
        (12usize, 512u32)
    } else if storage_kind == WbStorageKind::SataSsd {
        (4usize, 256u32)
    } else {
        (1usize, 128u32)
    };
    if unbuffered_ok {
        let dk = wb_drive_key(&bench_dir);
        let _ = save_wb_storage_bench_cache(&dk, eff_seq, rand_mb_s, recommended_qd, recommended_io_buf_kb, storage_kind);
    }
    Ok(WbLoadBenchReport {
        seq_mb_s: eff_seq,
        rand_mb_s,
        seq_us_per_chunk,
        rand_us_per_chunk,
        prefetch_mb_s,
        prefetch_hit,
        unbuffered_ok,
        recommended_qd,
        recommended_io_buf_kb,
        storage_kind,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        fixture_mb: (FIXTURE_BYTES / (1024 * 1024)) as u64,
        dir: bench_dir.display().to_string(),
        note: if unbuffered_ok { "unbuffered+prefetch".to_string() } else { "buffered-fallback (not cached)".to_string() },
    })
}

/// Backward-compatible wrapper returning `(seq_mb_s, storage_kind)`.
pub fn run_wb_load_bench(target_dir: &Path) -> Result<(f64, WbStorageKind), String> {
    run_wb_load_bench_full(target_dir).map(|r| (r.seq_mb_s, r.storage_kind))
}

/// Scans UE5 IoStore `.utoc` headers in `b1\Content\Paks` (validates magic + dominant block KB).
pub fn probe_wb_utoc_metadata(paks_dir: &Path) -> WbUtocMeta {
    let mut meta = WbUtocMeta::default();
    let Ok(rd) = fs::read_dir(paks_dir) else { return meta };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| {
            e.file_type().map(|t| !t.is_symlink() && t.is_file()).unwrap_or(false)
                && e.path().extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("utoc"))
        })
        .map(|e| e.path())
        .take(256)
        .collect();
    files.sort();
    let mut block_kbs: Vec<u32> = Vec::new();
    for p in files {
        let Ok(md) = fs::metadata(&p) else { continue };
        meta.utoc_count += 1;
        meta.total_toc_mb += md.len() as f64 / (1024.0 * 1024.0);
        if let Some(hdr) = inspect_ue5_utoc_file(&p) {
            if hdr.is_compressed {
                meta.compressed_count += 1;
                meta.compressed_blocks = meta.compressed_blocks.saturating_add(hdr.compressed_block_count as u64);
            }
            if hdr.compression_block_size >= 4096 && hdr.compression_block_size.is_power_of_two() {
                block_kbs.push((hdr.compression_block_size / 1024).clamp(16, 1024));
            }
        }
    }
    meta.block_kb = if block_kbs.is_empty() {
        64
    } else {
        block_kbs.sort_unstable();
        block_kbs[block_kbs.len() / 2]
    };
    meta
}

/// Inspects tail of `b1\Saved\Logs\b1.log` for D3D12 device-hung / VRAM OOM / shader warnings.
pub fn inspect_wb_b1_log(saved_dir: &Path) -> WbLogDiagnostic {
    let mut diag = WbLogDiagnostic::default();
    let log_p = saved_dir.join("Logs").join("b1.log");
    let Ok(md) = fs::symlink_metadata(&log_p) else { return diag };
    if md.file_type().is_symlink() || !md.is_file() { return diag; }
    let Ok(mut f) = fs::File::open(&log_p) else { return diag };
    diag.log_found = true;
    const TAIL: u64 = 128 * 1024;
    let start = md.len().saturating_sub(TAIL);
    if start > 0 && f.seek(SeekFrom::Start(start)).is_err() { return diag; }
    let mut buf = Vec::new();
    if f.take(TAIL).read_to_end(&mut buf).is_err() { return diag; }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.lines();
    if start > 0 { let _ = lines.next(); } // discard partial first line
    for raw in lines {
        let lo = raw.to_ascii_lowercase();
        if lo.contains("dxgi_error_device_hung")
            || lo.contains("dxgi_error_device_removed")
            || lo.contains("d3d12 device removed")
            || lo.contains("gpu crash dump")
        {
            diag.gpu_hang_detected = true;
        }
        if lo.contains("out of video memory") || lo.contains("ran out of memory allocating") {
            diag.vram_oom_detected = true;
        }
        if lo.contains("logshadercompilers") && lo.contains("warning") {
            diag.shader_warnings = diag.shader_warnings.saturating_add(1);
        }
    }
    diag
}

/// Quote-aware lookup for a key inside Wukong's `UISettingData=(("Key", "Val"),...)` tuple map.
fn extract_wb_ui_val(line: &str, target_key: &str) -> Option<String> {
    let (k, v) = line.trim().split_once('=')?;
    if !k.trim().eq_ignore_ascii_case("UISettingData") { return None; }
    let inner = v.trim().strip_prefix('(')?.strip_suffix(')')?;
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
                if k.eq_ignore_ascii_case(target_key) {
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

/// Reads lightweight user preferences from `GameUserSettings.ini` (UTF-8 / UTF-16 LE/BE safe).
pub fn load_wb_ingame_prefs(cfg_dir: &Path) -> WbIngamePrefs {
    let mut prefs = WbIngamePrefs::default();
    let p = cfg_dir.join("GameUserSettings.ini");
    let Ok(md) = fs::symlink_metadata(&p) else { return prefs };
    if md.file_type().is_symlink() || !md.is_file() || md.len() > 2 * 1024 * 1024 { return prefs; }
    let Ok(text) = crate::wukong_boost_ini::wb_read_ini_lossy(&p) else { return prefs };
    prefs.parsed = true;
    let mut in_gs = false;
    for line in text.lines() {
        let tr = line.trim();
        if tr.starts_with('[') {
            let hdr = tr.split([';', '#']).next().unwrap_or(tr).trim();
            if hdr.ends_with(']') {
                in_gs = hdr.eq_ignore_ascii_case("[/Script/GSGameSettings.GSGameUserSettings]");
                continue;
            }
        }
        if !in_gs { continue; }
        if let Some((k, v)) = tr.split_once('=') {
            if k.trim().eq_ignore_ascii_case("FrameRateLimit") {
                if let Ok(f) = v.trim().parse::<f64>() {
                    if f.is_finite() && f >= 24.0 && f <= 540.0 {
                        prefs.fps_limit = f.round() as u32;
                    }
                }
            }
        }
        if tr.split_once('=').is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("UISettingData")) {
            let rtx_lvl_opt = extract_wb_ui_val(tr, "RtxLevel")
                .and_then(|v| v.trim().parse::<u8>().ok())
                .map(|n| n.clamp(1, 3));
            if let Some(v) = extract_wb_ui_val(tr, "Rtx") {
                if let Ok(n) = v.trim().parse::<u8>() {
                    prefs.rtx_level = match n {
                        0 => 0,
                        1 => rtx_lvl_opt.unwrap_or(1),
                        other => other.min(3),
                    };
                    prefs.rtx_present = true;
                }
            } else if let Some(lvl) = rtx_lvl_opt {
                prefs.rtx_level = lvl;
                prefs.rtx_present = true;
            }
            if let Some(v) = extract_wb_ui_val(tr, "AntiAliasing") {
                if let Ok(n) = v.trim().parse::<u8>() {
                    prefs.aa_level = n.min(5);
                }
            }
            if let Some(v) = extract_wb_ui_val(tr, "SuperResolutionSampling") {
                if let Ok(n) = v.trim().parse::<u8>() {
                    prefs.upscaler_code = Some(n);
                }
            }
            if let Some(v) = extract_wb_ui_val(tr, "InsertFrame") {
                prefs.insert_frame = match v.trim() {
                    "1" => Some(true),
                    "0" => Some(false),
                    _ => None,
                };
            }
            if let Some(v) = extract_wb_ui_val(tr, "MotionBlur") {
                if let Ok(n) = v.trim().parse::<u8>() {
                    prefs.motion_blur = Some(n.min(3));
                }
            }
        }
    }
    prefs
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

fn fixed_drive_roots() -> Vec<PathBuf> {
    crate::deep_hw::fixed_drive_roots().into_iter().map(PathBuf::from).collect()
}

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
        let unesc = wb_normalize_win32_path(Path::new(&s.replace("\\\\", "\\")));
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
        // Legacy Steam VDF format: `"1"   "D:\\SteamLibrary"` (skip `"apps"` byte sizes!)
        if let Some(rest) = tr.strip_prefix('"') {
            let mut parts = rest.split('"');
            if let (Some(k), Some(_), Some(val)) = (parts.next(), parts.next(), parts.next()) {
                if !k.is_empty() && k.chars().all(|c| c.is_ascii_digit())
                    && (val.contains(':') || val.starts_with("\\\\") || val.starts_with('/'))
                {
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
                let nm = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let nml = nm.to_ascii_lowercase();
                if nml.contains("benchmark") || nm.contains("性能测试") {
                    continue;
                }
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
    let (all_gpus, all_displays) = enumerate_dxgi_adapters_and_displays();
    let disp_fb = if all_gpus.is_empty() || all_displays.is_empty() {
        Some(probe_ue_display_and_best_gpu())
    } else {
        None
    };

    let (sel_gpu, gpu_name, vendor, vram_mb, shared_mb, is_uma, live_budget, live_usage, rebar_warn) =
        if let Some(ad) = gpu_idx
            .and_then(|ix| all_gpus.iter().find(|g| g.index == ix))
            .or_else(|| select_preferred_wb_gpu_index(&all_gpus).and_then(|i| all_gpus.get(i)))
        {
            (
                ad.index, ad.name.clone(), ad.vendor, ad.dedicated_vram_mb, ad.shared_ram_mb,
                ad.is_integrated, ad.live_budget_mb, ad.live_usage_mb, !ad.rebar_likely,
            )
        } else if let Some(fb) = &disp_fb {
            let v = GpuVendor::from_vendor_id(fb.vendor_id);
            (0, fb.adapter_name.clone(), v, fb.dedicated_vram_mb, fb.shared_ram_mb, fb.is_integrated, 0, 0, false)
        } else {
            (0, "Unknown GPU".to_string(), GpuVendor::Other, 0, 0, true, 0, 0, false)
        };

    // Detect secondary adapter for Dual-GPU OptiFlow & XPBD offload (prefer stronger secondary dGPU over 0.5 TF iGPU).
    let (secondary_gpu_idx, secondary_gpu_name) = all_gpus
        .iter()
        .filter(|g| g.index != sel_gpu)
        .max_by(|a, b| {
            let tfa = estimate_gpu_tflops(&a.name, a.vendor, a.dedicated_vram_mb, a.shared_ram_mb, a.is_integrated).max(0.0);
            let tfb = estimate_gpu_tflops(&b.name, b.vendor, b.dedicated_vram_mb, b.shared_ram_mb, b.is_integrated).max(0.0);
            if (tfa - tfb).abs() > 1.5 {
                tfa.partial_cmp(&tfb).unwrap_or(std::cmp::Ordering::Equal)
            } else {
                (a.is_integrated as u8, (tfa * 10.0) as u32, a.dedicated_vram_mb)
                    .cmp(&(b.is_integrated as u8, (tfb * 10.0) as u32, b.dedicated_vram_mb))
            }
        })
        .map(|g| (Some(g.index), Some(g.name.clone())))
        .unwrap_or((None, None));

    let (sel_disp, dw, dh, dhz, hdr) = if let Some(d) = disp_idx
        .and_then(|ix| all_displays.iter().find(|o| o.index == ix))
        .or_else(|| all_displays.iter().find(|o| o.is_primary))
        .or_else(|| all_displays.first())
    {
        (d.index, d.width.max(800), d.height.max(600), d.exact_hz.clamp(24.0, 540.0), d.hdr10_active)
    } else if let Some(fb) = &disp_fb {
        (0, fb.display_width.max(800), fb.display_height.max(600), fb.exact_hz.clamp(24.0, 540.0), fb.hdr10_active)
    } else {
        (0, 1920, 1080, 60.0, false)
    };

    let est_tflops = estimate_gpu_tflops(&gpu_name, vendor, vram_mb, shared_mb, is_uma);
    let cached_rf = load_wb_roofline_cache_ex(&gpu_name);
    let (measured_tflops, measured_bw_gbs, throttle_ratio) = if run_bench {
        let br = run_d3d11_gpu_microbench(sel_gpu);
        if br.ok {
            let _ = save_wb_roofline_cache(&gpu_name, br.sustained_tflops, br.sustained_bw_gbs);
            (Some(br.sustained_tflops), Some(br.sustained_bw_gbs), cached_rf.and_then(|c| c.2))
        } else {
            (cached_rf.map(|c| c.0), cached_rf.map(|c| c.1), cached_rf.and_then(|c| c.2))
        }
    } else {
        (cached_rf.map(|c| c.0), cached_rf.map(|c| c.1), cached_rf.and_then(|c| c.2))
    };
    let eff_tflops = measured_tflops.unwrap_or(est_tflops);
    let est_bw = measured_bw_gbs.unwrap_or_else(|| estimate_wb_gpu_bw_gbs(eff_tflops, vram_mb, is_uma));
    let roofline_class = classify_wb_roofline(eff_tflops, est_bw);
    let tier = classify_gpu_tier(eff_tflops, vram_mb, shared_mb, is_uma);
    let topology = detect_cpu_topology();
    let logical_cores = (topology.p_core_threads + topology.e_core_threads)
        .max(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
    let cfg_dir = default_wukong_config_dir();
    let saved_dir = cfg_dir.parent().and_then(|p| p.parent());
    let log_diag = saved_dir.map(inspect_wb_b1_log).unwrap_or_default();
    let async_compute_safe = supports_safe_async_compute(&gpu_name, vendor, tier) && !log_diag.gpu_hang_detected;
    let ram_mb = query_total_ram_mb();
    let sys_env = probe_wb_system_env();
    let pagefile_risk = ram_mb > 0 && ram_mb <= 16_500 && sys_env.pagefile_mb < 12_000;
    let found = discover_wukong_storefront();
    let (sf_name, uri, game_root, game_exe, paks_dir) = match found {
        Some(f) => (f.storefront, f.launch_uri, Some(f.root), f.exe, f.paks_dir),
        None => ("Not Found", String::new(), None, None, None),
    };
    let hp_pref = game_exe.as_ref().map(|e| has_windows_high_perf_gpu_pref(e)).unwrap_or(false);
    let dx_flip_pref = game_exe.as_ref().map(|e| has_windows_dx_flip_vrr_prefs(e)).unwrap_or(false);
    let nvof_dll_present = probe_wb_nvof_dll_present();
    let probe_path = game_root.as_deref().unwrap_or(&cfg_dir);
    let (storage_kind, storage_free_gb) = probe_wb_storage_info(probe_path);
    let dk = wb_drive_key(probe_path);
    let cached_disk = load_wb_storage_bench_cache(&dk);
    let measured_disk_mb_s = cached_disk.map(|(seq, _, _, _, _)| seq);
    let measured_disk_rand_mb_s = cached_disk.map(|(_, rnd, _, _, _)| rnd).filter(|&v| v > 0.0);
    let measured_io_buf_kb = cached_disk.map(|(_, _, _, bk, _)| bk);
    let eff_storage_kind = if let Some((seq, _, _, _, ck)) = cached_disk {
        if ck == WbStorageKind::Nvme && seq >= 750.0 && storage_kind == WbStorageKind::SataSsd {
            WbStorageKind::Nvme // Allow real unbuffered bench to upgrade Intel VMD / RAID / USB4 NVMe
        } else if storage_kind != WbStorageKind::Unknown {
            storage_kind
        } else {
            ck
        }
    } else {
        storage_kind
    };
    let storage_qd = cached_disk
        .map(|(_, _, qd, _, _)| qd.clamp(1, 12))
        .unwrap_or_else(|| eff_storage_kind.recommended_qd())
        .max(eff_storage_kind.recommended_qd());
    let vrs_tier2_safe = supports_vrs_tier2(&gpu_name, vendor);
    let utoc_meta = paks_dir.as_deref().map(probe_wb_utoc_metadata).unwrap_or_default();
    let session_calib = load_wb_session_calib(&gpu_name);
    // DXGI QueryVideoMemoryInfo().Budget already excludes DWM & other processes;
    // CurrentUsage is this process's own usage, so never double-deduct it.
    let desktop_vram_reserved_mb = 0u64;
    let shader_cache_dirs = discover_shader_cache_dirs(vendor);

    WukongHostAudit {
        gpu_name, gpu_vendor: vendor, vram_mb, shared_ram_mb: shared_mb, is_integrated: is_uma,
        est_tflops, measured_tflops, measured_bw_gbs, roofline_class, live_vram_budget_mb: live_budget, live_vram_usage_mb: live_usage,
        rebar_warning: rebar_warn, all_gpus, selected_gpu_idx: sel_gpu,
        secondary_gpu_idx, secondary_gpu_name, nvof_dll_present,
        all_displays, selected_display_idx: sel_disp, tier, async_compute_safe, display_w: dw, display_h: dh,
        display_hz: dhz, hdr10_active: hdr, ram_mb, logical_cores, pagefile_risk, topology,
        sys_env, config_dir_exists: cfg_dir.is_dir(), config_dir: cfg_dir, storefront: sf_name,
        launch_uri: uri, game_root, game_exe, paks_dir,
        high_perf_gpu_pref_set: hp_pref, dx_flip_vrr_pref_set: dx_flip_pref,
        desktop_vram_reserved_mb, storage_kind: eff_storage_kind, storage_free_gb, storage_qd,
        measured_disk_mb_s, measured_disk_rand_mb_s, measured_io_buf_kb, vrs_tier2_safe,
        utoc_meta, log_diag, session_calib, throttle_ratio,
        shader_cache_dirs,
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

#[allow(clippy::too_many_arguments)]
fn wb_snap_upscaler_scale(sc: u32, upscaler: WukongUpscaler, min_s: u32, max_s: u32) -> u32 {
    if upscaler == WukongUpscaler::Tsr {
        return sc.clamp(min_s, max_s);
    }
    const PRESETS: [u32; 5] = [50, 58, 67, 77, 100];
    let mut best = sc;
    let mut best_d = u32::MAX;
    for &p in &PRESETS {
        if p >= min_s && p <= max_s {
            let d = p.abs_diff(sc);
            if d < best_d {
                best_d = d;
                best = p;
            }
        }
    }
    if best_d <= 6 { best } else { sc.clamp(min_s, max_s) }
}

/// Thin backward-compatible wrapper around the v3.0.0 36-variable coupled MaxSAT solver.
pub fn solve_wukong_boost_plan_for(
    audit: &WukongHostAudit,
    mode: WukongBoostMode,
    upscaler: WukongUpscaler,
) -> WukongBoostPlan {
    solve_wukong_boost_plan_opts(
        audit,
        &WbSolveOpts {
            mode,
            upscaler,
            ..WbSolveOpts::default()
        },
    )
}

/// Solves the optimal WukongBoost v3.0.0 operating point using a 36-variable coupled Weighted
/// MaxSAT solver (`12` scale + `3` TSR history + `3` Lumen + `3` Hair + `3` VSM + `3` Fog +
/// `3` Nanite + `3` Post + `3` Chaos Physics), Full RT gating, Frame Gen, Ultrawide,
/// CPU-bound reinvestment, IO Dispatcher, and 4-state 3D Pareto frontier.
pub fn solve_wukong_boost_plan_opts(
    audit: &WukongHostAudit,
    opts: &WbSolveOpts,
) -> WukongBoostPlan {
    solve_wukong_boost_plan_with_ingame(audit, opts, None)
}

fn solve_wukong_boost_plan_with_ingame(
    audit: &WukongHostAudit,
    opts: &WbSolveOpts,
    cached_ingame: Option<&WbIngamePrefs>,
) -> WukongBoostPlan {
    let mode = opts.mode;
    let mut upscaler = opts.upscaler;
    let loaded_ig;
    let ingame = if opts.respect_ingame {
        if let Some(ig) = cached_ingame {
            ig
        } else {
            loaded_ig = load_wb_ingame_prefs(&audit.config_dir);
            &loaded_ig
        }
    } else {
        loaded_ig = WbIngamePrefs::default();
        &loaded_ig
    };
    if opts.respect_ingame && ingame.parsed && !opts.upscaler_explicit {
        upscaler = match ingame.upscaler_code {
            Some(1) => WukongUpscaler::Dlss,
            Some(2) => WukongUpscaler::Fsr,
            Some(3) => WukongUpscaler::Tsr,
            Some(4) => WukongUpscaler::Xess,
            _ => upscaler,
        };
    }
    if upscaler == WukongUpscaler::Dlss && !supports_dlss(&audit.gpu_name, audit.gpu_vendor) {
        upscaler = WukongUpscaler::Tsr;
    }
    let tier = match mode {
        WukongBoostMode::Auto => audit.tier,
        WukongBoostMode::Ultra1Tflop => WukongGpuTier::Tier0Ultra1Tflop,
        WukongBoostMode::Budget2Tflop => WukongGpuTier::Tier1Budget2Tflop,
        WukongBoostMode::Balanced => WukongGpuTier::Tier2Mainstream6Gb,
        WukongBoostMode::Quality => WukongGpuTier::Tier4Enthusiast16Gb,
        WukongBoostMode::Hdr4k30 => audit.tier,
    };
    let hdr4k30 = mode == WukongBoostMode::Hdr4k30;
    let is_uma = audit.is_integrated || audit.vram_mb <= 512 || is_known_uma_adapter_name(&audit.gpu_name);
    let ram_mb = audit.ram_mb.max(4_096);
    let uma_total_mb = if audit.vram_mb >= 2_048 && ram_mb < 24_000 {
        ram_mb.saturating_add(audit.vram_mb)
    } else {
        ram_mb
    };
    let base_vram_mb = if is_uma {
        audit
            .vram_mb
            .max(uma_total_mb / 3)
            .min((uma_total_mb / 2).clamp(1_536, 16_384))
            .max(audit.vram_mb.min(16_384))
    } else if audit.live_vram_budget_mb >= 1_536 {
        if audit.vram_mb >= 1_536 {
            audit.live_vram_budget_mb.min(audit.vram_mb)
        } else {
            audit.live_vram_budget_mb
        }
    } else {
        audit.vram_mb.max(2_048)
    };
    let reserve_mb = 512u64
        .saturating_add(if audit.log_diag.vram_oom_detected { 384 } else { 0 })
        .saturating_add(if !is_uma && audit.live_vram_budget_mb == 0 {
            (audit.desktop_vram_reserved_mb / 2).min(512)
        } else {
            0
        });
    let mut usable_vram_mb = base_vram_mb.saturating_sub(reserve_mb).max(1_280);
    if let Some(cal) = &audit.session_calib {
        let p01_ratio = (cal.p01_low_fps / cal.avg_fps.max(1.0)).clamp(0.3, 1.0) as f64;
        let spills = u32::from(audit.log_diag.vram_oom_detected);
        let vram_m = (usable_vram_mb as f64 / base_vram_mb.max(1) as f64).clamp(0.0, 1.0);
        let mut dro_rng = crate::deep_entropy_stream::DeepEntropyStream::from_seed_bytes([0xA5; 32], "wb_dro", false);
        let dro = crate::ue5_boost_stoch::eval_ue5_dro_profile(0.70, 0.65, vram_m, spills, p01_ratio, &mut dro_rng);
        if dro.spill_risk_prob >= 0.35 {
            usable_vram_mb = ((usable_vram_mb as f64) * 0.96).round().max(1_280.0) as u64;
        }
    }
    let async_compute = if matches!(mode, WukongBoostMode::Ultra1Tflop) || audit.log_diag.gpu_hang_detected {
        false
    } else {
        audit.async_compute_safe
    };

    let disp_w = if hdr4k30 { 3840 } else { audit.display_w.max(800) };
    let disp_h = if hdr4k30 { 2160 } else { audit.display_h.max(600) };
    let aspect = disp_w as f32 / disp_h.max(1) as f32;
    let ultrawide_active = aspect > 1.95;
    let out_mp = (disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0);

    let eff_bias = if opts.bias_explicit {
        opts.quality_bias
    } else {
        match opts.profile {
            WbGameplayProfile::BossRush => WbQualityBias::Performance,
            WbGameplayProfile::ChapterScenic | WbGameplayProfile::PathTracing => WbQualityBias::Quality,
            WbGameplayProfile::Standard => opts.quality_bias,
        }
    };

    let (mut min_s, mut max_s, mut fps_cap, mut probe_ds, mut trace_b, mut atlas_px, mut refl_ds, mut refl_rough, mut p_acc, mut r_acc,
         mut vsm_pages, smrt_rays, mut fog_px, mut fog_z, _hair_lod, mut nanite_edge, nanite_pool, stream_temp,
         mut vt_scale, vt_up, aniso, zero_gpu, mut allow_fp16) = match tier {
        WukongGpuTier::Tier0Ultra1Tflop => (33u32, 48u32, 30, 32, 72, 1024, 4, 0.28f32, 10, 12, 512, 2, 32, 32, 2, 2.50f32, 192, 24, 0.50f32, 2, 8, true, false),
        WukongGpuTier::Tier1Budget2Tflop => (42, 58, 36, 32, 112, 1024, 2, 0.35f32, 10, 12, 1024, 2, 24, 48, 2, 2.00f32, 256, 32, 0.65f32, 2, 16, true, false),
        WukongGpuTier::Tier2Mainstream6Gb => (52, 67, 60, 16, 200, 2048, 2, 0.48f32, 12, 16, 1536, 4, 16, 64, 1, 1.50f32, 384, 64, 0.85f32, 4, 16, false, false),
        WukongGpuTier::Tier3UpperMid10Gb => (60, 77, 60, 16, 260, 4096, 2, 0.52f32, 14, 16, 2048, 4, 12, 64, 1, 1.25f32, 512, 96, 1.00f32, 6, 16, false, false),
        WukongGpuTier::Tier4Enthusiast16Gb => (67, 100, (audit.display_hz.round() as u32).clamp(60, 240), 16, 320, 4096, 1, 0.60f32, 16, 18, 4096, 4, 8, 128, 1, 1.00f32, 768, 128, 1.25f32, 8, 16, false, true),
    };
    if out_mp >= 3.2 {
        match tier {
            WukongGpuTier::Tier0Ultra1Tflop => { min_s = 33; max_s = 44; }
            WukongGpuTier::Tier1Budget2Tflop => { min_s = 35; max_s = 50; }
            WukongGpuTier::Tier2Mainstream6Gb => { min_s = 40; max_s = 56; }
            WukongGpuTier::Tier3UpperMid10Gb => { min_s = 50; max_s = 67; }
            WukongGpuTier::Tier4Enthusiast16Gb => {}
        }
    } else if out_mp >= 1.6 && matches!(tier, WukongGpuTier::Tier1Budget2Tflop | WukongGpuTier::Tier2Mainstream6Gb) {
        min_s = min_s.saturating_sub(4).max(33);
    }

    let raw_eff_tf = audit.measured_tflops.unwrap_or(audit.est_tflops).max(0.75);
    let thermal_scale = audit
        .throttle_ratio
        .filter(|v| v.is_finite() && *v >= 0.40 && *v < 0.98)
        .map(|v| v.clamp(0.55, 1.0))
        .unwrap_or(1.0);
    let thermal_throttle_applied = thermal_scale < 0.98;
    let eff_tf = (raw_eff_tf * thermal_scale).max(0.75);
    let bw_gbs = audit.measured_bw_gbs.unwrap_or_else(|| estimate_wb_gpu_bw_gbs(eff_tf, base_vram_mb, is_uma));
    let rf_class = classify_wb_roofline(eff_tf, bw_gbs);

    let tf_norm = ((eff_tf - 1.0) / 30.0).clamp(0.0, 1.0);
    trace_b = ((trace_b as f32) * (0.88 + 0.30 * tf_norm)).round().clamp(56.0, 384.0) as u32;
    match rf_class {
        WbRooflineClass::BandwidthBound => {
            vt_scale = (vt_scale * 0.85).max(0.45);
            allow_fp16 = false;
        }
        WbRooflineClass::ComputeBound => {
            probe_ds = 32; // Strictly power-of-2 ({16, 32}) for UE5.0 Lumen
            trace_b = ((trace_b as f32 * 0.86).round() as u32).max(48);
            refl_rough = (refl_rough - 0.06).max(0.22);
        }
        WbRooflineClass::Balanced => {}
    }

    // Apply explicit Lumen quality override (preserving strict Po2 invariants!)
    match opts.lumen_quality {
        WbLumenQuality::Perf => { probe_ds = 32; trace_b = trace_b.min(128); atlas_px = atlas_px.min(2048); refl_ds = refl_ds.max(2); }
        WbLumenQuality::Balanced => {}
        WbLumenQuality::Quality => { probe_ds = 16; trace_b = trace_b.max(220).min(384); atlas_px = atlas_px.max(2048); }
        WbLumenQuality::Ultra => { probe_ds = 16; trace_b = trace_b.max(300).min(384); atlas_px = 4096; refl_ds = 1; }
        WbLumenQuality::Auto => {}
    }

    // VRR & cadence intelligence + battery eco curve + OLED HDR10 banding guard
    if tier == WukongGpuTier::Tier1Budget2Tflop && audit.display_hz >= 115.0 {
        fps_cap = 40;
    } else if matches!(tier, WukongGpuTier::Tier3UpperMid10Gb | WukongGpuTier::Tier4Enthusiast16Gb) && audit.display_hz >= 100.0 {
        fps_cap = ((audit.display_hz.round() as u32).saturating_sub(3)).clamp(60, 537);
    }
    if mode == WukongBoostMode::Auto {
        if audit.sys_env.on_battery {
            fps_cap = if tier == WukongGpuTier::Tier0Ultra1Tflop { 30 } else { fps_cap.min(40) };
        }
        fps_cap = fps_cap.min((audit.display_hz.round() as u32).max(30));
    }
    if (audit.hdr10_active || hdr4k30) && matches!(tier, WukongGpuTier::Tier3UpperMid10Gb | WukongGpuTier::Tier4Enthusiast16Gb) {
        allow_fp16 = true;
    }
    if ingame.parsed && ingame.fps_limit >= 24 && mode == WukongBoostMode::Auto {
        fps_cap = fps_cap.min(ingame.fps_limit);
    }

    // Conditional Full RT (Wukong controls Full RT via GUS ("Rtx", "0"|"1"|"2"|"3"), NOT Engine.ini!)
    let gpu_lc = audit.gpu_name.to_ascii_lowercase();
    let dxr11_capable = match audit.gpu_vendor {
        GpuVendor::Nvidia => gpu_lc.contains("rtx"),
        GpuVendor::Amd => {
            gpu_lc.contains("7900") || gpu_lc.contains("9070") || gpu_lc.contains("9060")
                || (base_vram_mb >= 11_500 && (gpu_lc.contains("7800") || gpu_lc.contains("7700") || gpu_lc.contains("6800") || gpu_lc.contains("6900") || gpu_lc.contains("6950")))
        }
        GpuVendor::Intel => gpu_lc.contains("b580") || gpu_lc.contains("b570") || gpu_lc.contains("a770"),
        GpuVendor::Other => false,
    };
    let rtx_capable_strict = audit.gpu_vendor == GpuVendor::Nvidia
        && gpu_lc.contains("rtx")
        && base_vram_mb >= 11_500
        && !is_uma
        && !audit.log_diag.gpu_hang_detected;
    let rtx_capable_explicit = dxr11_capable
        && base_vram_mb >= 11_500
        && !is_uma
        && !audit.log_diag.gpu_hang_detected;
    let mut software_pt_active = false;
    let mut full_rt_level = if opts.rt_mode == WbRtMode::SoftwarePt {
        software_pt_active = true;
        WbFullRtLevel::Off
    } else if let Some(ov) = opts.full_rt_override {
        if rtx_capable_explicit { ov } else { WbFullRtLevel::Off }
    } else if !rtx_capable_strict || eff_bias == WbQualityBias::Performance || opts.profile == WbGameplayProfile::BossRush {
        WbFullRtLevel::Off
    } else if opts.respect_ingame && ingame.parsed && ingame.rtx_present && opts.profile == WbGameplayProfile::Standard {
        match ingame.rtx_level {
            0 => WbFullRtLevel::Off,
            1 => WbFullRtLevel::Low,
            2 => WbFullRtLevel::Medium,
            _ => WbFullRtLevel::High,
        }
    } else if opts.profile == WbGameplayProfile::PathTracing {
        if base_vram_mb >= 20_000 { WbFullRtLevel::High }
        else if base_vram_mb >= 15_000 { WbFullRtLevel::Medium }
        else { WbFullRtLevel::Low }
    } else {
        WbFullRtLevel::Off
    };
    if full_rt_level != WbFullRtLevel::Off && usable_vram_mb < 9_500 {
        full_rt_level = WbFullRtLevel::Off;
    }
    let motion_blur_quality = if opts.respect_ingame && ingame.parsed {
        ingame.motion_blur.unwrap_or(0).min(3) as u32
    } else {
        0
    };

    // Resolve Frame Gen backend + upscaler alignment + VRAM/FPS overhead
    let dlss_g_ok = supports_dlss_g(&audit.gpu_name, audit.gpu_vendor, audit.sys_env.hags_enabled)
        && !is_uma
        && tier >= WukongGpuTier::Tier2Mainstream6Gb;
    let fsr3_fg_ok = tier >= WukongGpuTier::Tier2Mainstream6Gb
        || (opts.frame_gen == WbFrameGenMode::Fsr3Fg && tier >= WukongGpuTier::Tier1Budget2Tflop);
    let mut frame_gen = match opts.frame_gen {
        WbFrameGenMode::Off => WbFrameGenMode::Off,
        WbFrameGenMode::DlssG if dlss_g_ok => WbFrameGenMode::DlssG,
        WbFrameGenMode::DlssG if fsr3_fg_ok && upscaler == WukongUpscaler::Fsr => WbFrameGenMode::Fsr3Fg,
        WbFrameGenMode::Fsr3Fg if fsr3_fg_ok => WbFrameGenMode::Fsr3Fg,
        WbFrameGenMode::DualGpuOptiFlow if audit.secondary_gpu_idx.is_some() => WbFrameGenMode::DualGpuOptiFlow,
        WbFrameGenMode::Auto if opts.respect_ingame && ingame.parsed && ingame.insert_frame.is_some() => {
            if ingame.insert_frame == Some(true) {
                if dlss_g_ok && upscaler == WukongUpscaler::Dlss {
                    WbFrameGenMode::DlssG
                } else if fsr3_fg_ok && upscaler == WukongUpscaler::Fsr {
                    WbFrameGenMode::Fsr3Fg
                } else {
                    WbFrameGenMode::Off
                }
            } else {
                WbFrameGenMode::Off
            }
        }
        _ => WbFrameGenMode::Off,
    };
    if frame_gen == WbFrameGenMode::DlssG {
        if !opts.upscaler_explicit {
            upscaler = WukongUpscaler::Dlss;
        } else if upscaler != WukongUpscaler::Dlss {
            frame_gen = WbFrameGenMode::Off;
        }
    } else if frame_gen == WbFrameGenMode::Fsr3Fg {
        if !opts.upscaler_explicit {
            upscaler = WukongUpscaler::Fsr;
        } else if upscaler != WukongUpscaler::Fsr {
            frame_gen = WbFrameGenMode::Off;
        }
    }
    let fg_vram_mb: u64 = match frame_gen {
        WbFrameGenMode::DlssG | WbFrameGenMode::Fsr3Fg => 320,
        WbFrameGenMode::DualGpuOptiFlow => 96,
        _ => 0,
    };
    let rt_vram_mb: u64 = match full_rt_level {
        WbFullRtLevel::Off => 0,
        WbFullRtLevel::Low => 640,
        WbFullRtLevel::Medium => 1_150,
        WbFullRtLevel::High => 1_750,
    };
    let rt_fps_mul: f32 = match full_rt_level {
        WbFullRtLevel::Off => 1.0,
        WbFullRtLevel::Low => 0.78,
        WbFullRtLevel::Medium => 0.64,
        WbFullRtLevel::High => 0.52,
    };
    let fg_fps_mul: f32 = match frame_gen {
        WbFrameGenMode::DlssG | WbFrameGenMode::Fsr3Fg => 0.94, // base FPS slight overhead before 2x interp
        WbFrameGenMode::DualGpuOptiFlow => 0.98,
        _ => 1.0,
    };

    let fg_active = matches!(
        frame_gen,
        WbFrameGenMode::DlssG | WbFrameGenMode::Fsr3Fg | WbFrameGenMode::DualGpuOptiFlow
    );
    let disp_hz_u = (audit.display_hz.round() as u32).max(30);
    let mut final_cap = if hdr4k30 { 30 } else { fps_cap };
    let presented_fps_target = if fg_active {
        let p_tgt = (final_cap.saturating_mul(2)).min(disp_hz_u).min(240);
        let fg_base_cap = (p_tgt / 2).max(30);
        final_cap = final_cap.min(fg_base_cap);
        p_tgt
    } else {
        final_cap
    };
    // Decouple display VRR ceiling (`final_cap`) from achievable base render target used by MaxSAT & DynamicRes.
    let base_render_target_fps = if hdr4k30 {
        30
    } else {
        let tier_tgt = match tier {
            WukongGpuTier::Tier0Ultra1Tflop => 40,
            WukongGpuTier::Tier1Budget2Tflop => 50,
            WukongGpuTier::Tier2Mainstream6Gb => 72,
            WukongGpuTier::Tier3UpperMid10Gb => if out_mp >= 3.2 { 75 } else { 100 },
            WukongGpuTier::Tier4Enthusiast16Gb => if out_mp >= 3.2 { 90 } else { 120 },
        };
        final_cap.min(tier_tgt)
    };
    let disp_hz = if hdr4k30 && audit.display_w < 3840 { 30.0 } else { audit.display_hz };
    let stream_pool = if is_uma {
        (usable_vram_mb / 3).clamp(512, 1_536) as u32
    } else {
        let base_pool = ((base_vram_mb as f32 * 0.34).round() as u32).clamp(640, 4_096);
        if audit.log_diag.vram_oom_detected {
            (base_pool.saturating_mul(85) / 100).max(640)
        } else {
            base_pool
        }
    };
    let tsr_flicker_period = if final_cap <= 42 {
        p_acc = p_acc.min(10);
        r_acc = r_acc.min(12);
        2u32
    } else {
        3u32
    };
    let (lumen_lighting_update, mut lumen_radiosity_update): (u32, u32) = match tier {
        WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => (64, 128),
        WukongGpuTier::Tier2Mainstream6Gb | WukongGpuTier::Tier3UpperMid10Gb => (32, 64),
        WukongGpuTier::Tier4Enthusiast16Gb => (16, 32),
    };
    let budget_ms = ((1000.0 / base_render_target_fps.max(24) as f32) * 0.88).clamp(8.0, 38.0);
    let frame_ms = (1000.0 / base_render_target_fps.max(30) as f32).clamp(6.94, 33.33);
    let (stream_async_time_limit_ms, stream_priority_extra_ms, stream_actors_update_ms, stream_unreg_comp_ms) = if opts.fast_load {
        (10.0f32, 20.0f32, 10.0f32, 5.0f32)
    } else {
        (
            (frame_ms * 0.18).clamp(1.5, 4.5),
            (frame_ms * 0.30).clamp(2.5, 8.0),
            (frame_ms * 0.16).clamp(1.5, 4.0),
            (frame_ms * 0.12).clamp(1.0, 3.0),
        )
    };
    let calib_mul = audit.session_calib.as_ref().map(|c| c.fps_calib_factor.clamp(0.55, 1.75)).unwrap_or(1.0);
    let _pre_phys_tier_est = opts.physics_override.unwrap_or(match tier {
        WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => WbPhysicsTier::CompactUma,
        WukongGpuTier::Tier4Enthusiast16Gb if !is_uma => WbPhysicsTier::FlagshipHighRate,
        _ => WbPhysicsTier::BalancedParallel,
    });
    let pre_async_phys = match opts.async_physics {
        WbFeatureToggle::On => true,
        WbFeatureToggle::Off | WbFeatureToggle::Auto => false,
    };
    let chaos_cloth_enabled = match opts.cloth_toggle {
        WbFeatureToggle::Off => false,
        WbFeatureToggle::On | WbFeatureToggle::Auto => true,
    };
    let calc_cpu_chaos_cap = |async_on: bool| -> f32 {
        let bonus = if async_on && audit.logical_cores >= 8 { 1.035 } else { 1.0 };
        if audit.topology.physical_cores > 0 {
            let c = audit.topology.physical_cores as f32;
            ((c * 16.0 + if audit.topology.is_hybrid { 20.0 } else { 12.0 }) * bonus).clamp(45.0, 240.0)
        } else {
            (match tier {
                WukongGpuTier::Tier0Ultra1Tflop => 60.0,
                WukongGpuTier::Tier1Budget2Tflop => 90.0,
                WukongGpuTier::Tier2Mainstream6Gb => 120.0,
                WukongGpuTier::Tier3UpperMid10Gb => 165.0,
                WukongGpuTier::Tier4Enthusiast16Gb => 240.0,
            } * bonus).min(240.0)
        }
    };
    let pre_cpu_chaos_fps_cap = calc_cpu_chaos_cap(pre_async_phys);
    let uw_factor = if ultrawide_active { 1.08 } else { 1.0 };
    let px_ratio = ((disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0)).max(0.35).powf(0.55) * uw_factor;

    // 36-Variable Coupled Weighted MaxSAT:
    //  1..=12 : scale_pct in [33, 38, 44, 50, 56, 62, 67, 72, 77, 85, 92, 100]
    // 13..=15 : TSR history (R11G11B10, FP16@100, FP16@200)
    // 16..=18 : Lumen tier (Eco/Balanced/Ultra)
    // 19..=21 : Hair/Fur tier (Eco/Balanced/Ultra)
    // 22..=24 : VSM tier (Eco/Balanced/Ultra)
    // 25..=27 : Fog tier (Eco/Balanced/Ultra)
    // 28..=30 : Nanite tier (Eco/Balanced/Ultra)
    // 31..=33 : Post/AO tier (Eco/Balanced/Ultra)
    // 34..=36 : Chaos Physics tier (Compact/Balanced/Flagship)
    const SCALES: [u32; 12] = [33, 38, 44, 50, 56, 62, 67, 72, 77, 85, 92, 100];
    let mut hard: Vec<Vec<i32>> = Vec::with_capacity(140);
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::with_capacity(112);
    hard.push((1..=12).collect());
    for i in 1..=12i32 { for j in (i + 1)..=12i32 { hard.push(vec![-i, -j]); } }
    for grp_base in [13i32, 16, 19, 22, 25, 28, 31, 34] {
        hard.push(vec![grp_base, grp_base + 1, grp_base + 2]);
        hard.push(vec![-grp_base, -(grp_base + 1)]);
        hard.push(vec![-grp_base, -(grp_base + 2)]);
        hard.push(vec![-(grp_base + 1), -(grp_base + 2)]);
    }
    if !allow_fp16 {
        hard.push(vec![13]); // forbid FP16 history on low/BW-bound tiers
    }
    if !allow_fp16 || tier < WukongGpuTier::Tier4Enthusiast16Gb || out_mp >= 3.2 {
        hard.push(vec![-15]); // FP16@200% only on >=16 GB flagship <4K
    }

    // Desired per-subsystem levels driven by tier, bias, lumen override, chapter, toggles & VRAM.
    let target_sub: usize = match (tier, eff_bias) {
        (WukongGpuTier::Tier0Ultra1Tflop, _) | (WukongGpuTier::Tier1Budget2Tflop, WbQualityBias::Performance) => 0,
        (WukongGpuTier::Tier1Budget2Tflop, _) | (WukongGpuTier::Tier2Mainstream6Gb, WbQualityBias::Performance) => 0,
        (WukongGpuTier::Tier2Mainstream6Gb, WbQualityBias::Quality) => 2,
        (WukongGpuTier::Tier2Mainstream6Gb, _) => 1,
        (WukongGpuTier::Tier3UpperMid10Gb, WbQualityBias::Performance) => 1,
        _ => 2,
    };
    let keep_promote = opts.keep_all_on && usable_vram_mb >= 3_000;
    let mut want_lumen: usize = match opts.lumen_quality {
        WbLumenQuality::Perf => 0,
        WbLumenQuality::Balanced => 1,
        WbLumenQuality::Quality | WbLumenQuality::Ultra => 2,
        WbLumenQuality::Auto => match opts.chapter {
            WbChapterScene::Ch4WebbedHollow => target_sub.max(1),
            _ => target_sub,
        },
    };
    let mut want_hair: usize = match opts.hair_toggle {
        WbFeatureToggle::Off => 0,
        WbFeatureToggle::On => target_sub.max(1),
        WbFeatureToggle::Auto => if opts.profile == WbGameplayProfile::BossRush { target_sub.saturating_sub(1) } else { target_sub },
    };
    let mut want_vsm: usize = match opts.chapter {
        WbChapterScene::Ch1BlackWindForest | WbChapterScene::Ch6MountHuaguo => target_sub.max(1),
        _ => target_sub,
    };
    let mut want_fog: usize = match opts.fog_toggle {
        WbFeatureToggle::Off => 0,
        WbFeatureToggle::On => target_sub.max(1),
        WbFeatureToggle::Auto => match opts.chapter {
            WbChapterScene::Ch2YellowWind | WbChapterScene::Ch3NewWestSnow => target_sub.min(1),
            _ => target_sub,
        },
    };
    let mut want_nanite: usize = match opts.chapter {
        WbChapterScene::Ch6MountHuaguo => target_sub.max(1),
        _ => target_sub,
    };
    let want_post: usize = if opts.keep_all_on { target_sub.max(1) } else { target_sub };
    if keep_promote {
        if opts.lumen_quality == WbLumenQuality::Auto { want_lumen = want_lumen.max(1); }
        if opts.hair_toggle != WbFeatureToggle::Off { want_hair = want_hair.max(1); }
        want_vsm = want_vsm.max(1);
        if opts.fog_toggle != WbFeatureToggle::Off { want_fog = want_fog.max(1); }
        want_nanite = want_nanite.max(1);
    }
    let want_phys: usize = match opts.physics_override {
        Some(WbPhysicsTier::CompactUma) => 0,
        Some(WbPhysicsTier::BalancedParallel) => 1,
        Some(WbPhysicsTier::FlagshipHighRate) => 2,
        None => if opts.chapter == WbChapterScene::Ch5FlamingMountains { target_sub.min(1) } else { target_sub },
    };

    // Pin explicit overrides as hard clauses so MaxSAT guarantees exact compliance.
    match opts.lumen_quality {
        WbLumenQuality::Perf => hard.push(vec![16]),
        WbLumenQuality::Balanced => hard.push(vec![17]),
        WbLumenQuality::Quality | WbLumenQuality::Ultra => hard.push(vec![18]),
        WbLumenQuality::Auto => {}
    }
    if let Some(po) = opts.physics_override {
        hard.push(vec![34 + match po { WbPhysicsTier::CompactUma => 0, WbPhysicsTier::BalancedParallel => 1, WbPhysicsTier::FlagshipHighRate => 2 }]);
    }
    if opts.fog_toggle == WbFeatureToggle::Off { hard.push(vec![25]); }
    if opts.hair_toggle == WbFeatureToggle::Off { hard.push(vec![19]); }

    // Coupled subsystem FPS multiplier & VRAM delta model (used in MaxSAT, final plan, Pareto & explain!)
    let volumetric_fog = match opts.fog_toggle {
        WbFeatureToggle::Off => false,
        WbFeatureToggle::On => true,
        WbFeatureToggle::Auto => true,
    };
    let hair_strands_enabled = match opts.hair_toggle {
        WbFeatureToggle::Off => false,
        WbFeatureToggle::On => true,
        WbFeatureToggle::Auto => true,
    };
    let wb_sub_fps_mul = |lum: usize, hair: usize, vsm: usize, fog: usize, nan: usize, post: usize, phys: usize, async_on: bool| -> f32 {
        let mut m = 1.0f32;
        m *= match lum { 0 => 1.08, 1 => 1.00, _ => 0.90 };
        if !hair_strands_enabled {
            m *= 1.07;
        } else {
            m *= match hair { 0 => 1.03, 1 => 1.00, _ => 0.95 };
        }
        m *= match vsm { 0 => 1.05, 1 => 1.00, _ => 0.94 };
        if !volumetric_fog {
            m *= 1.09;
        } else {
            m *= match fog { 0 => 1.04, 1 => 1.00, _ => 0.94 };
        }
        m *= match nan { 0 => 1.03, 1 => 1.00, _ => 0.97 };
        m *= match post { 0 => 1.02, 1 => 1.00, _ => 0.98 };
        m *= match phys { 0 => 1.03, 1 => 1.00, _ => 0.96 };
        if !chaos_cloth_enabled { m *= 1.025; }
        if async_on { m *= 1.015; }
        m
    };
    let wb_sub_vram_delta = |lum: usize, hair: usize, vsm: usize, fog: usize, nan: usize, phys: usize, async_on: bool| -> i64 {
        let mut d = 0i64;
        d += match lum { 0 => -128, 1 => 0, _ => 224 };
        d += if !hair_strands_enabled { -192 } else { match hair { 0 => -64, 1 => 0, _ => 112 } };
        d += match vsm { 0 => -96, 1 => 0, _ => 192 };
        d += if !volumetric_fog { -144 } else { match fog { 0 => -48, 1 => 0, _ => 96 } };
        d += match nan { 0 => -64, 1 => 0, _ => 128 };
        d += match phys { 0 => -64, 1 => 0, _ => 96 };
        if !chaos_cloth_enabled { d -= 48; }
        if async_on { d += 24; }
        d
    };

    let eff_w = |w: usize| if usable_vram_mb < 4_600 && w == 2 { 1 } else { w };
    let pre_sub_mul = wb_sub_fps_mul(
        eff_w(want_lumen), eff_w(want_hair), eff_w(want_vsm), eff_w(want_fog),
        eff_w(want_nanite), eff_w(want_post), eff_w(want_phys), pre_async_phys,
    );
    let pre_sub_vram = wb_sub_vram_delta(
        eff_w(want_lumen), eff_w(want_hair), eff_w(want_vsm), eff_w(want_fog),
        eff_w(want_nanite), eff_w(want_phys), pre_async_phys,
    );

    let fps_margin_mul = match eff_bias {
        WbQualityBias::Performance => 1.35f32,
        WbQualityBias::Balanced => 1.08,
        WbQualityBias::Quality => 1.00,
    };
    let tsr_turbo_eff = opts.tsr_turbo && upscaler == WukongUpscaler::Tsr;
    let turbo_fps_mul: f32 = if tsr_turbo_eff { 1.14 } else { 1.0 };
    let fps_target_margin = (base_render_target_fps as f32 * fps_margin_mul).min(pre_cpu_chaos_fps_cap);
    for (idx, &sc) in SCALES.iter().enumerate() {
        let v = (idx + 1) as i32;
        let raw_fps = (eff_tf * 9.5 * rt_fps_mul * fg_fps_mul * calib_mul * pre_sub_mul * turbo_fps_mul
            / ((sc as f32 / 56.0).powf(1.85) * px_ratio))
            .clamp(8.0, 240.0)
            .min(pre_cpu_chaos_fps_cap);
        let est_vram = (wb_estimate_vram_mb(tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px, allow_fp16)
            + fg_vram_mb + rt_vram_mb) as i64 + pre_sub_vram;
        let est_vram_u = est_vram.max(512) as u64;
        if sc < min_s || sc > max_s {
            soft.push((380, vec![-v]));
        }
        if est_vram_u > usable_vram_mb {
            let pen = ((est_vram_u - usable_vram_mb) / 2).clamp(140, 1_100);
            soft.push((pen, vec![-v]));
        }
        let fps_short = (fps_target_margin - raw_fps).max(0.0);
        let q_weight: u64 = match eff_bias {
            WbQualityBias::Quality => 12,
            WbQualityBias::Balanced => 8,
            WbQualityBias::Performance => 5,
        };
        let s_weight: u64 = match eff_bias {
            WbQualityBias::Quality => 38,
            WbQualityBias::Balanced => 50,
            WbQualityBias::Performance => 78,
        };
        let cost = ((100 - sc) as u64 * q_weight) + ((fps_short * s_weight as f32).round() as u64);
        if cost > 0 { soft.push((cost, vec![-v])); }
    }
    soft.push(if allow_fp16 { (45, vec![14]) } else { (60, vec![13]) });
    if allow_fp16 && tier == WukongGpuTier::Tier4Enthusiast16Gb && out_mp < 3.2 && eff_bias != WbQualityBias::Performance {
        soft.push((55, vec![15]));
    }
    let wants = [
        (16i32, want_lumen), (19, want_hair), (22, want_vsm),
        (25, want_fog), (28, want_nanite), (31, want_post), (34, want_phys),
    ];
    for (grp_base, want) in wants {
        soft.push((65, vec![grp_base + want as i32]));
        if opts.keep_all_on && want == 0 {
            soft.push((30, vec![grp_base + 1]));
        }
        if usable_vram_mb < 4_600 && want == 2 {
            soft.push((90, vec![-(grp_base + 2)]));
            soft.push((35, vec![grp_base + 1])); // Deterministic Balanced > Eco tie-break
        }
    }
    // True cross-group VRAM coupling clauses between render scale and level-2 subsystems.
    for (idx, &sc) in SCALES.iter().enumerate() {
        let v = (idx + 1) as i32;
        let base_sc_vram = (wb_estimate_vram_mb(tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px, allow_fp16)
            + fg_vram_mb + rt_vram_mb) as i64 + pre_sub_vram;
        for (grp_base, extra_mb) in [(16i32, 224i64), (19, 112), (22, 192), (25, 96), (28, 128), (34, 96)] {
            if base_sc_vram + extra_mb > usable_vram_mb as i64 {
                soft.push((180, vec![-v, -(grp_base + 2)]));
            }
        }
    }

    let sat = hsat_mx_solve_maxsat_hybrid(36, &hard, &soft, 4096);
    let mut scale_idx = SCALES.iter().position(|&s| s >= (min_s + max_s) / 2).unwrap_or(0);
    let mut use_fp16 = false;
    let mut use_fp16_200 = false;
    let decode_lvl = |model: &[i8], base_zero: usize, fallback: usize| -> usize {
        if model.get(base_zero + 2).is_some_and(|&x| x > 0) { 2 }
        else if model.get(base_zero + 1).is_some_and(|&x| x > 0) { 1 }
        else if model.get(base_zero).is_some_and(|&x| x > 0) { 0 }
        else { fallback }
    };
    let (mut lumen_lvl, mut hair_lvl, mut vsm_lvl, mut fog_lvl, mut nanite_lvl, mut post_lvl, mut phys_lvl) =
        (want_lumen, want_hair, want_vsm, want_fog, want_nanite, want_post, want_phys);
    if sat.sat && sat.model.len() >= 36 {
        for i in 0..12 { if sat.model[i] > 0 { scale_idx = i; break; } }
        use_fp16 = sat.model[13] > 0 || sat.model[14] > 0;
        use_fp16_200 = sat.model[14] > 0;
        lumen_lvl = decode_lvl(&sat.model, 15, want_lumen);
        hair_lvl = decode_lvl(&sat.model, 18, want_hair);
        vsm_lvl = decode_lvl(&sat.model, 21, want_vsm);
        fog_lvl = decode_lvl(&sat.model, 24, want_fog);
        nanite_lvl = decode_lvl(&sat.model, 27, want_nanite);
        post_lvl = decode_lvl(&sat.model, 30, want_post);
        phys_lvl = decode_lvl(&sat.model, 33, want_phys);
    }

    // Apply ALL solved subsystem levels back to concrete UE 5.0/5.1-safe plan parameters (preserving Po2!)
    match lumen_lvl {
        0 => {
            probe_ds = 32;
            trace_b = trace_b.min(128).max(48);
            atlas_px = atlas_px.min(2048);
            refl_ds = refl_ds.max(2);
            refl_rough = refl_rough.min(0.40);
        }
        1 => {
            if matches!(opts.lumen_quality, WbLumenQuality::Balanced) {
                probe_ds = 16;
                atlas_px = atlas_px.max(2048);
            }
        }
        _ => {
            probe_ds = 16;
            trace_b = trace_b.max(if opts.lumen_quality == WbLumenQuality::Ultra { 300 } else { 240 }).min(384);
            atlas_px = 4096;
            if opts.lumen_quality == WbLumenQuality::Ultra || tier >= WukongGpuTier::Tier4Enthusiast16Gb {
                refl_ds = 1;
                refl_rough = refl_rough.max(0.58);
            }
        }
    }
    if rf_class == WbRooflineClass::ComputeBound && opts.lumen_quality == WbLumenQuality::Auto {
        probe_ds = 32;
    }
    let hair_msaa_spp = if rf_class == WbRooflineClass::ComputeBound {
        1
    } else {
        match hair_lvl {
            0 => 1,
            1 => 2,
            _ => if tier >= WukongGpuTier::Tier3UpperMid10Gb { 4 } else { 2 },
        }
    };
    let hair_lod = if !hair_strands_enabled || hair_lvl == 0 { 2 } else { 1 };
    let hair_sky_samples = if !hair_strands_enabled || hair_lvl == 0 { 2 } else if hair_lvl == 2 { 4 } else { 3 };
    match vsm_lvl {
        0 => { vsm_pages = vsm_pages.min(1024).max(512); }
        1 => { vsm_pages = vsm_pages.max(1536).min(2048); }
        _ => { vsm_pages = vsm_pages.max(2048).min(4096); }
    }
    let smrt_rays = match vsm_lvl { 0 => 2, 1 => smrt_rays.clamp(2, 4), _ => 4 };
    match fog_lvl {
        0 => { fog_px = fog_px.max(24).min(32); fog_z = fog_z.min(48).max(32); }
        1 => { fog_px = fog_px.clamp(12, 16); fog_z = fog_z.max(64).min(96); }
        _ => { fog_px = fog_px.min(12).max(8); fog_z = fog_z.max(96).min(128); }
    }
    match nanite_lvl {
        0 => { nanite_edge = nanite_edge.max(1.75).min(2.75); }
        1 => { nanite_edge = nanite_edge.clamp(1.25, 1.75); }
        _ => { nanite_edge = nanite_edge.min(1.10).max(0.75); }
    }
    if opts.keep_all_on && tier == WukongGpuTier::Tier0Ultra1Tflop {
        fog_z = fog_z.max(48);
        nanite_edge = nanite_edge.min(2.0);
    }
    // Re-apply Roofline bottleneck adjustments AFTER MaxSAT subsystem mapping so they are never clobbered.
    match rf_class {
        WbRooflineClass::BandwidthBound => {
            atlas_px = (atlas_px / 2).max(1024);
            vsm_pages = ((vsm_pages as f32 * 0.78).round() as u32).max(512);
            fog_px = (fog_px + 4).min(48);
        }
        WbRooflineClass::ComputeBound => {
            nanite_edge = (nanite_edge + 0.25).min(3.0);
        }
        WbRooflineClass::Balanced => {}
    }

    // Authoritative post-MaxSAT physics tier & async flag (single source of truth for FPS/VRAM/Pareto/INI).
    let physics_tier = opts.physics_override.unwrap_or(match (tier, phys_lvl) {
        (WukongGpuTier::Tier0Ultra1Tflop, _) | (WukongGpuTier::Tier1Budget2Tflop, _) => WbPhysicsTier::CompactUma,
        (WukongGpuTier::Tier4Enthusiast16Gb, _) if !is_uma => WbPhysicsTier::FlagshipHighRate,
        (_, 2) if tier >= WukongGpuTier::Tier3UpperMid10Gb => WbPhysicsTier::FlagshipHighRate,
        _ => WbPhysicsTier::BalancedParallel,
    });
    let chaos_async_physics = match opts.async_physics {
        WbFeatureToggle::On => true,
        WbFeatureToggle::Off | WbFeatureToggle::Auto => false,
    };
    let cpu_chaos_fps_cap = calc_cpu_chaos_cap(chaos_async_physics);
    let sub_fps_mul = wb_sub_fps_mul(lumen_lvl, hair_lvl, vsm_lvl, fog_lvl, nanite_lvl, post_lvl, phys_lvl, chaos_async_physics);
    let sub_vram_delta = wb_sub_vram_delta(lumen_lvl, hair_lvl, vsm_lvl, fog_lvl, nanite_lvl, phys_lvl, chaos_async_physics);

    let mut scale_pct = SCALES[scale_idx].clamp(min_s, max_s);
    if let Some(fs) = opts.fixed_scale_override {
        scale_pct = fs.clamp(33, 100);
    } else if opts.scale_step_delta != 0 {
        let shifted = (scale_pct as i32 + opts.scale_step_delta).clamp(33, 100) as u32;
        scale_pct = shifted;
    } else if opts.mode == WukongBoostMode::Auto {
        scale_pct = wb_snap_upscaler_scale(scale_pct, upscaler, min_s, max_s);
    }

    let mut est_base_fps = (eff_tf * 9.5 * rt_fps_mul * fg_fps_mul * calib_mul * sub_fps_mul * turbo_fps_mul
        / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
        .clamp(8.0, 240.0)
        .min(cpu_chaos_fps_cap);

    // Free GPU-quality reinvestment when CPU-bound in Auto mode.
    let mut cpu_bound_reinvested = false;
    if opts.mode == WukongBoostMode::Auto
        && opts.fixed_scale_override.is_none()
        && opts.scale_step_delta == 0
        && eff_bias != WbQualityBias::Performance
        && (eff_tf * 9.5 * rt_fps_mul * fg_fps_mul * calib_mul * sub_fps_mul * turbo_fps_mul
            / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio)) > cpu_chaos_fps_cap * 1.12
    {
        if let Some(&higher) = SCALES.iter().find(|&&s| s > scale_pct && s <= max_s) {
            let v_hi = (wb_estimate_vram_mb(tier, disp_w, disp_h, higher, stream_pool, nanite_pool, vsm_pages, atlas_px, use_fp16)
                + fg_vram_mb + rt_vram_mb) as i64 + sub_vram_delta;
            if v_hi.max(0) as u64 <= usable_vram_mb {
                scale_pct = higher;
                cpu_bound_reinvested = true;
                est_base_fps = (eff_tf * 9.5 * rt_fps_mul * fg_fps_mul * calib_mul * sub_fps_mul * turbo_fps_mul
                    / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
                    .clamp(8.0, 240.0)
                    .min(cpu_chaos_fps_cap);
            }
        }
    }
    let mut auto_bandit_delta = 0i32;
    let mut bandit_updates = 0u64;
    let mut bandit_arm_idx = 2usize;
    let mut bandit_lumen_shift = 0i8;
    let mut bandit_note = String::new();
    if opts.auto_bandit && opts.scale_step_delta == 0 && opts.fixed_scale_override.is_none() {
        let bandit = crate::ue5_boost_stoch::Ue5SessionBandit::load_for_game("wukong");
        bandit_updates = bandit.updates;
        bandit_arm_idx = bandit.last_applied_arm.min(4);
        if bandit.updates >= 3 {
            let (v_pct, g_pct, avg_f, p01_f) = if let Some(cal) = &audit.session_calib {
                let est_vp = if base_vram_mb > 0 && audit.live_vram_usage_mb > 0 {
                    (audit.live_vram_usage_mb as f64 * 100.0) / base_vram_mb as f64
                } else {
                    65.0
                };
                (est_vp, cal.gpu_util_pct as f64, cal.avg_fps as f64, cal.p01_low_fps as f64)
            } else {
                (65.0, 85.0, est_base_fps as f64, (est_base_fps * 0.85) as f64)
            };
            let feat8 = crate::ue5_boost_stoch::ue5_bandit_feat8(
                v_pct, g_pct, avg_f, p01_f, disp_hz.clamp(30.0, 360.0),
                u32::from(audit.log_diag.vram_oom_detected), is_uma, (ram_mb as f64) / 1024.0,
            );
            let mut b_rng = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_auto_bandit");
            let (cand_sc, delta, picked_arm, l_shift) = crate::ue5_boost_stoch::apply_ue5_bandit_tuning(
                &bandit, &feat8, scale_pct, min_s, max_s, &mut b_rng,
            );
            if delta != 0 {
                let cand_vram = ((wb_estimate_vram_mb(tier, disp_w, disp_h, cand_sc, stream_pool, nanite_pool, vsm_pages, atlas_px, use_fp16)
                    + fg_vram_mb + rt_vram_mb) as i64 + sub_vram_delta)
                    .max(512) as u64;
                if cand_vram <= usable_vram_mb || cand_sc < scale_pct {
                    scale_pct = cand_sc;
                    auto_bandit_delta = delta;
                    bandit_arm_idx = picked_arm;
                    bandit_lumen_shift = l_shift;
                    est_base_fps = (eff_tf * 9.5 * rt_fps_mul * fg_fps_mul * calib_mul * sub_fps_mul * turbo_fps_mul
                        / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
                        .clamp(8.0, 240.0)
                        .min(cpu_chaos_fps_cap);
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
    let use_reflex_early = audit.gpu_vendor == GpuVendor::Nvidia && !zero_gpu;
    let d3d12_max_frame_latency = if cpu_bound_reinvested || fg_active || hdr4k30 || !use_reflex_early || tier <= WukongGpuTier::Tier1Budget2Tflop || is_uma {
        2u32
    } else {
        1u32
    };
    let dynamic_res_enabled = upscaler == WukongUpscaler::Tsr
        && scale_pct < 100
        && opts.scale_step_delta == 0
        && opts.fixed_scale_override.is_none()
        && !hdr4k30;

    let internal_w = (((disp_w as f32 * scale_pct as f32) / 100.0).round() as u32).max(480);
    let internal_h = (((disp_h as f32 * scale_pct as f32) / 100.0).round() as u32).max(270);
    // Gate mip bias by upscaler & native 100% (zero blur/double-sharpen)
    let (mip_lod_bias, view_mip_bias_offset) = if scale_pct >= 100 {
        (0.0, 0.0)
    } else {
        match upscaler {
            WukongUpscaler::Tsr => (
                ((scale_pct as f32 / 100.0).log2() * 0.72).clamp(-1.25, -0.15),
                ((scale_pct as f32 / 100.0).log2() * 0.55).clamp(-0.90, -0.10),
            ),
            _ => (0.0, 0.0),
        }
    };

    // IO Dispatcher & fast-loading tuning aligned to parsed .utoc block size, RAM & storage class
    let fast_ssd = matches!(audit.storage_kind, WbStorageKind::Nvme);
    let is_hdd = audit.storage_kind == WbStorageKind::Hdd;
    let (mut io_disp_buffer_mb, mut io_disp_cache_mb) = match (fast_ssd, ram_mb >= 24_000) {
        (true, true) => (64, 256),
        (true, false) => (32, if ram_mb >= 14_000 { 128 } else { 64 }),
        (false, _) if is_hdd => (16, 48),
        _ => (32, if ram_mb >= 16_000 { 128 } else { 64 }),
    };
    if opts.fast_load && ram_mb >= 14_000 {
        io_disp_buffer_mb = (io_disp_buffer_mb + 16).min(96);
        io_disp_cache_mb = (io_disp_cache_mb + 64).min(384);
    }
    let io_disp_buffer_kb = audit
        .measured_io_buf_kb
        .unwrap_or(if fast_ssd { 512 } else if is_hdd { 128 } else { 256 })
        .max(audit.utoc_meta.block_kb.clamp(64, 512));
    let io_disp_decomp_workers = (audit.logical_cores as u32 / 2).clamp(2, 16);
    let io_disp_decomp_on_starvation = true;
    let io_disp_sort_by_offset = is_hdd;
    let level_stream_reg_granularity = if opts.fast_load || fast_ssd { 20 } else { 10 };
    let level_stream_unreg_granularity = if opts.fast_load || fast_ssd { 20 } else { 10 };
    let pso_precache_proxy_delay = if opts.fast_load { 1 } else { 2 };
    let fast_load_priority_only = opts.fast_load || is_hdd;
    let pso_keep_in_memory = ram_mb >= 16_000;
    let (pso_keep_graphics_max, pso_keep_compute_max) = if ram_mb >= 28_000 { (4000, 1500) } else if ram_mb >= 16_000 { (2000, 750) } else { (1000, 350) };
    let overlap_level_streaming = ram_mb >= 12_000 && !is_uma;
    let force_gc_after_stream_out = ram_mb <= 16_500 || is_uma;
    let cont_inc_gc_pending_purge = !is_uma && ram_mb >= 12_000;
    let rt_pool_min_mb = if is_uma || tier <= WukongGpuTier::Tier1Budget2Tflop { 128 }
        else if tier == WukongGpuTier::Tier2Mainstream6Gb { 256 }
        else if tier == WukongGpuTier::Tier3UpperMid10Gb { 400 }
        else { 1_000 };

    // Deep UE 5.0/5.1 Software Lumen, ShortRangeAO & Translucency
    let lumen_trace_oct_res = match lumen_lvl { 0 => 4, 1 => 8, _ => 8 };
    let lumen_adaptive_probe_frac = match lumen_lvl { 0 => 0.35, 1 => 0.50, _ => 0.75 };
    let mut lumen_stochastic_interp = lumen_lvl <= 1;
    let lumen_jitter_width = if lumen_lvl == 0 { 1.0 } else { 0.5 };
    let lumen_temporal_dist_thresh = if lumen_lvl == 0 { 0.02 } else { 0.01 };
    let lumen_foliage_backface = true;
    let lumen_diffuse_ssao = tier == WukongGpuTier::Tier0Ultra1Tflop;
    let mut lumen_srao_bent_normal = !lumen_diffuse_ssao && tier >= WukongGpuTier::Tier2Mainstream6Gb && lumen_lvl >= 1;
    let mut lumen_srao_downsample = if lumen_lvl >= 2 { 1 } else { 2 };
    let lumen_srao_temporal = true;
    let mut lumen_trace_mesh_sdfs = tier >= WukongGpuTier::Tier2Mainstream6Gb && lumen_lvl >= 1;
    let mut lumen_mesh_sdf_dist_cm: f32 = match lumen_lvl { 0 => 100.0, 1 => 200.0, _ => 300.0 };
    let lumen_card_max_res = match lumen_lvl { 0 => 128, 1 => 256, _ => 512 };
    let lumen_surface_min_hits = if lumen_lvl == 0 { 4 } else { 2 };
    let lumen_mesh_cards_min_size = if lumen_lvl == 0 { 24 } else { 16 };
    let lumen_global_sdf_res = match lumen_lvl { 0 => 160, 1 => 200, _ => 256 };
    let lumen_radiosity_probe_spacing = match lumen_lvl { 0 => 8, 1 => 4, _ => 4 };
    let lumen_refl_screen_steps = match lumen_lvl { 0 => 16, 1 => 28, _ => 40 };
    let lumen_refl_bilateral_filter = true;
    let lumen_refl_temporal_dist_thresh = 0.01f32;
    let (lumen_translucency_grid_px, lumen_trans_grid_z) = if opts.chapter == WbChapterScene::Ch3NewWestSnow || fog_lvl == 0 {
        (64, 32)
    } else if lumen_lvl >= 2 {
        (32, 48)
    } else {
        (48, 32)
    };

    // Deep VSM, Foliage, Decals, RDG, Streaming & Audio
    let vsm_lod_bias_dir: f32 = match vsm_lvl { 0 => 0.75, 1 => 0.0, _ => -0.5 };
    let vsm_lod_bias_dir_moving = (vsm_lod_bias_dir + 0.5).clamp(-0.25, 1.5);
    let vsm_lod_bias_local_moving = if vsm_lvl == 0 { 1.0 } else { 0.5 };
    let vsm_max_light_age = if opts.profile == WbGameplayProfile::BossRush || vsm_lvl == 0 { 2 } else { 4 };
    let vsm_max_pages_evict = if is_uma || vsm_lvl == 0 { 128 } else { 256 };
    let (foliage_wpo_disable_dist, foliage_lod_scale, foliage_min_screen_size) = match opts.chapter {
        WbChapterScene::Ch1BlackWindForest | WbChapterScene::Ch6MountHuaguo => {
            if vsm_lvl == 0 { (2200, 0.85, 0.025) } else { (4000, 1.0, 0.015) }
        }
        _ => if vsm_lvl == 0 { (1800, 0.80, 0.030) } else { (3200, 0.95, 0.018) },
    };
    let decal_fade_screen_size_mult = match post_lvl { 0 => 1.5, 1 => 1.0, _ => 0.8 };
    let stream_amortize_copy = !fast_ssd || is_uma;
    let stream_max_tex_per_frame = if fast_ssd && !is_uma { 64 } else { 24 };
    let stream_hidden_prim_scale = if is_uma || base_vram_mb < 6_500 { 0.50 } else { 0.75 };
    let nanite_bw_limit_mb_s = if fast_ssd { 1024.0 } else if is_hdd { 128.0 } else { 384.0 };
    let nanite_stream_async = async_compute && !is_uma;
    let vt_max_tiles_per_frame = if tier <= WukongGpuTier::Tier1Budget2Tflop { 2 } else { 6 };
    let vt_feedback_factor = if is_uma || rf_class == WbRooflineClass::BandwidthBound { 32 } else { 16 };
    let audio_max_channels = if audit.logical_cores >= 8 { 64 } else { 32 };
    let vrs_contrast_adaptive = audit.vrs_tier2_safe && !zero_gpu;
    let hdr10_mode = hdr4k30 || audit.hdr10_active;
    let stream_static_comp_per_frame = if is_uma || tier <= WukongGpuTier::Tier1Budget2Tflop || is_hdd {
        25u32
    } else if tier >= WukongGpuTier::Tier4Enthusiast16Gb {
        100u32
    } else {
        50u32
    };
    let lumen_rough_spec_max_rough = if is_uma || tier <= WukongGpuTier::Tier1Budget2Tflop {
        0.40f32
    } else if tier >= WukongGpuTier::Tier4Enthusiast16Gb {
        0.80f32
    } else {
        0.60f32
    };
    let lumen_hzb_fullres_depth = tier >= WukongGpuTier::Tier4Enthusiast16Gb
        && !is_uma
        && opts.chapter != WbChapterScene::Ch4WebbedHollow;
    let sky_transmittance_small_fmt = tier < WukongGpuTier::Tier4Enthusiast16Gb || is_uma;
    let translucency_vol_dim = if tier <= WukongGpuTier::Tier1Budget2Tflop || is_uma {
        32u32
    } else if tier >= WukongGpuTier::Tier4Enthusiast16Gb {
        64u32
    } else {
        48u32
    };
    let tsr_flicker_max_luma = if opts.chapter == WbChapterScene::Ch4WebbedHollow || hdr10_mode {
        2.5f32
    } else {
        4.0f32
    };
    let one_frame_thread_lag = true;
    let raw_sharpen = if scale_pct < 100 && upscaler == WukongUpscaler::Tsr { 0.25f32 } else { 0.0f32 }
        + if scale_pct < 100 && tsr_turbo_eff { 0.10f32 } else { 0.0f32 };
    let tonemap_sharpen = if hdr10_mode { raw_sharpen.min(0.25) } else { raw_sharpen.min(0.35) };

    // Harmonic Chaos Physics (Cape/Fur/Destructibles) + Deep Cloth / RBAN / AABB
    let phys_harmonic_hz = match physics_tier {
        WbPhysicsTier::CompactUma => final_cap.clamp(30, 70),
        WbPhysicsTier::BalancedParallel => presented_fps_target.clamp(60, 120),
        WbPhysicsTier::FlagshipHighRate => {
            if chaos_async_physics {
                presented_fps_target.clamp(120, 240)
            } else {
                presented_fps_target.clamp(60, 120)
            }
        }
    };
    let (chaos_cloth_substeps, chaos_cloth_iters) = match physics_tier {
        WbPhysicsTier::CompactUma => (1u32, 2u32),
        WbPhysicsTier::BalancedParallel => (2u32, 3u32),
        WbPhysicsTier::FlagshipHighRate => (3u32, 4u32),
    };
    let niagara_global_sdf_trace = tier >= WukongGpuTier::Tier2Mainstream6Gb && !is_uma;
    let water_refract_ds = if tier <= WukongGpuTier::Tier1Budget2Tflop || rf_class == WbRooflineClass::BandwidthBound { 2u32 } else { 1u32 };
    let water_vsm_filter = tier >= WukongGpuTier::Tier3UpperMid10Gb;
    let vsm_wpo_lod_bias = match tier {
        WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 0u32,
        WukongGpuTier::Tier2Mainstream6Gb | WukongGpuTier::Tier3UpperMid10Gb => 1u32,
        WukongGpuTier::Tier4Enthusiast16Gb => 2u32,
    };
    let (hair_sim_substeps, hair_sim_iters) = match physics_tier {
        WbPhysicsTier::CompactUma => (1u32, 1u32),
        WbPhysicsTier::BalancedParallel => (2u32, 2u32),
        WbPhysicsTier::FlagshipHighRate => (3u32, 4u32),
    };
    let hair_use_single_guide = is_uma
        || tier <= WukongGpuTier::Tier1Budget2Tflop
        || physics_tier == WbPhysicsTier::CompactUma;
    let heavy_fx_scene = opts.chapter == WbChapterScene::Ch5FlamingMountains
        || opts.profile == WbGameplayProfile::BossRush;
    let chaos_max_active_clusters = match physics_tier {
        WbPhysicsTier::CompactUma => 24u32,
        WbPhysicsTier::BalancedParallel => if heavy_fx_scene { 32 } else { 48 },
        WbPhysicsTier::FlagshipHighRate => if heavy_fx_scene { 64 } else { 96 },
    };
    let phys_max_delta_time = 0.050f32;
    let phys_max_substep_dt = (1.0 / phys_harmonic_hz.max(30) as f32).clamp(1.0 / 240.0, 1.0 / 30.0);
    let phys_substeps = ((phys_max_delta_time / phys_max_substep_dt).ceil() as u32).clamp(2, 12);
    let (chaos_solver_iterations, chaos_pushout_iterations, chaos_projection_iterations, chaos_constraint_pool_warm, chaos_min_parallel_task_size, chaos_cloth_min_batch, chaos_rban_substeps, chaos_aabb_slice_sec, chaos_per_advance_breaks, niagara_emitter_budget) = match physics_tier {
        WbPhysicsTier::CompactUma => (6, 1, 1, 1024, 1024, 16, 1, 0.0005f32, 8, 2.5f32),
        WbPhysicsTier::BalancedParallel => (8, 2, 1, 2048, 512, 8, 2, 0.0010f32, 16, 4.0f32),
        WbPhysicsTier::FlagshipHighRate => (10, 3, 2, 4096, 256, 4, 4, 0.0015f32, 24, 6.0f32),
    };
    let p_threads = if audit.topology.p_core_threads > 0 { audit.topology.p_core_threads } else { audit.logical_cores.max(4) };
    let chaos_worker_threads = (p_threads.saturating_sub(2) as u32).clamp(2, 16);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let phys_offload_backend = if audit.secondary_gpu_idx.is_some() {
        "Dual-GPU SM5.0 XPBD+Morton23"
    } else if std::arch::is_x86_feature_detected!("avx2") {
        "CPU AVX2+FMA SoA XPBD+PGA3D"
    } else {
        "CPU Scalar SoA XPBD+PGA3D"
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let phys_offload_backend = if audit.secondary_gpu_idx.is_some() {
        "Dual-GPU SM5.0 XPBD+Morton23"
    } else if cfg!(target_arch = "aarch64") {
        "CPU NEON SoA XPBD+PGA3D"
    } else {
        "CPU Scalar SoA XPBD+PGA3D"
    };

    // v3.4.0/v3.5.0 Deep SW Lumen, TSR, Shadows, Volumetric Clouds/SkyAtmosphere, Water & LOD/Draw-Call
    // UE5 r.Lumen.ScreenProbeGather.IrradianceFormat: 0 = SH3 (higher quality), 1 = Octahedral (faster)
    let mut lumen_irradiance_format = if (tier >= WukongGpuTier::Tier3UpperMid10Gb || opts.chapter == WbChapterScene::Ch4WebbedHollow) && lumen_lvl >= 1 { 0 } else { 1 };
    let lumen_fast_update_amount = if matches!(opts.chapter, WbChapterScene::Ch4WebbedHollow | WbChapterScene::Ch5FlamingMountains) { 0.90 } else if lumen_lvl == 0 { 0.75 } else { 0.85 };
    let mut lumen_srao_max_albedo: f32 = if tier >= WukongGpuTier::Tier3UpperMid10Gb { 0.85 } else if tier == WukongGpuTier::Tier2Mainstream6Gb { 0.78 } else { 0.68 };
    let lumen_srao_foliage_strength = if matches!(opts.chapter, WbChapterScene::Ch1BlackWindForest | WbChapterScene::Ch6MountHuaguo) { 0.55 } else { 0.65 };
    let lumen_rc_clipmap_extent = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 2500.0, WukongGpuTier::Tier2Mainstream6Gb => 3200.0, _ => 4000.0 };
    let lumen_rc_grid_res = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 32, WukongGpuTier::Tier2Mainstream6Gb => 40, _ => 48 };
    let lumen_rc_keep_frames = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 16, WukongGpuTier::Tier2Mainstream6Gb => 12, _ => 8 };
    let mut lumen_refl_foliage_max_rough = match lumen_lvl { 0 => 0.00, 1 => 0.15, _ => 0.25 };
    let lumen_refl_ss_recon = true;
    let lumen_refl_ss_rough_scale = match lumen_lvl { 0 => 0.60, 1 => 0.75, _ => 0.90 };
    let mut lumen_trans_front_refl = tier >= WukongGpuTier::Tier2Mainstream6Gb && lumen_lvl >= 1;
    let lumen_direct_lighting_update = lumen_lighting_update;
    let lumen_far_field = tier >= WukongGpuTier::Tier2Mainstream6Gb && lumen_lvl >= 1 && !is_uma;
    let lumen_heightfield_steps = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 16, WukongGpuTier::Tier2Mainstream6Gb => 24, _ => 32 };
    let lumen_card_capture_factor = match lumen_lvl { 0 => 128.0, 1 => 64.0, _ => 32.0 };
    let lumen_card_texel_density = match lumen_lvl { 0 => 75.0, 1 => 100.0, _ => 115.0 };
    let tsr_separate_translucency = tier >= WukongGpuTier::Tier2Mainstream6Gb && !is_uma;
    let tsr_exposure_offset = if opts.chapter == WbChapterScene::Ch4WebbedHollow { -1.50 } else if lumen_lvl == 0 { -0.50 } else { -1.00 };
    let upscale_quality = if tier >= WukongGpuTier::Tier2Mainstream6Gb { 5 } else { 3 };
    let vsm_smrt_max_ray_angle = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 0.03, WukongGpuTier::Tier2Mainstream6Gb => 0.04, _ => 0.05 };
    let shadow_radius_threshold = match tier { WukongGpuTier::Tier0Ultra1Tflop => 0.04, WukongGpuTier::Tier1Budget2Tflop => 0.03, WukongGpuTier::Tier2Mainstream6Gb => 0.02, _ => 0.01 };
    let cloud_sample_min = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 2, WukongGpuTier::Tier2Mainstream6Gb => 3, _ => 4 };
    let cloud_view_max_samples = match tier { WukongGpuTier::Tier0Ultra1Tflop => 32, WukongGpuTier::Tier1Budget2Tflop => 48, WukongGpuTier::Tier2Mainstream6Gb => 64, WukongGpuTier::Tier3UpperMid10Gb => 80, WukongGpuTier::Tier4Enthusiast16Gb => 96 };
    let cloud_dist_max_samples = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 12.0, WukongGpuTier::Tier2Mainstream6Gb => 15.0, _ => 20.0 };
    // UE5 r.VolumetricRenderTarget.Mode: 0 = quarter-res trace/half-res recon (faster), 1 = half-res trace/full-res (higher quality)
    let cloud_rt_mode = if tier >= WukongGpuTier::Tier3UpperMid10Gb { 1 } else { 0 };
    let sky_aerial_lut_width = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 16, WukongGpuTier::Tier2Mainstream6Gb => 24, _ => 32 };
    let sky_sample_count_max = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 4.0, WukongGpuTier::Tier2Mainstream6Gb => 6.0, _ => 8.0 };
    let fog_inject_shadowed_sep = tier >= WukongGpuTier::Tier3UpperMid10Gb && fog_lvl >= 1;
    let mut water_reflection = tier >= WukongGpuTier::Tier1Budget2Tflop;
    if software_pt_active {
        lumen_trace_mesh_sdfs = true;
        lumen_mesh_sdf_dist_cm = lumen_mesh_sdf_dist_cm.max(300.0);
        lumen_stochastic_interp = true;
        lumen_srao_bent_normal = !lumen_diffuse_ssao;
        lumen_srao_max_albedo = lumen_srao_max_albedo.max(0.78);
        lumen_trans_front_refl = true;
        water_reflection = true;
        lumen_radiosity_update = (lumen_radiosity_update / 2).max(16);
        lumen_refl_foliage_max_rough = 0.0;
    }
    let (tsr_update_quality, tsr_sample_count, tsr_rejection_aa_quality, tsr_tile_overscan, tsr_rejection_samples, tsr_velocity_clamp_samples, vrs_conservative) =
        if tsr_turbo_eff {
            if !(audit.hdr10_active || hdr4k30) {
                use_fp16 = false;
                use_fp16_200 = false;
            }
            lumen_refl_foliage_max_rough = 0.0;
            lumen_srao_downsample = 2;
            lumen_irradiance_format = 1;
            probe_ds = probe_ds.max(32);
            (2u32, 8u32, 1u32, 2u32, 1u32, 2u32, false)
        } else {
            (3u32, 16u32, 2u32, 3u32, 2u32, 4u32, true)
        };
    if opts.lumen_quality == WbLumenQuality::Auto && rf_class != WbRooflineClass::ComputeBound {
        if bandit_lumen_shift < 0 {
            probe_ds = (probe_ds * 2).min(32);
        } else if bandit_lumen_shift > 0 && !tsr_turbo_eff {
            probe_ds = (probe_ds / 2).max(probe_ds.min(16));
        }
    }
    let est_vram_mb = ((wb_estimate_vram_mb(tier, disp_w, disp_h, scale_pct, stream_pool, nanite_pool, vsm_pages, atlas_px, use_fp16)
        + fg_vram_mb + rt_vram_mb) as i64 + sub_vram_delta)
        .max(512) as u64;
    let view_distance_scale = (match tier { WukongGpuTier::Tier0Ultra1Tflop => 0.75, WukongGpuTier::Tier1Budget2Tflop => 0.85, WukongGpuTier::Tier2Mainstream6Gb => 0.95, WukongGpuTier::Tier3UpperMid10Gb => 1.00, WukongGpuTier::Tier4Enthusiast16Gb => 1.05 } + if opts.chapter == WbChapterScene::Ch6MountHuaguo { 0.05 } else { 0.0f32 }).min(1.10);
    let hlod_distance_scale = match tier { WukongGpuTier::Tier0Ultra1Tflop => 0.80, WukongGpuTier::Tier1Budget2Tflop => 0.90, WukongGpuTier::Tier2Mainstream6Gb | WukongGpuTier::Tier3UpperMid10Gb => 1.00, WukongGpuTier::Tier4Enthusiast16Gb => 1.05 };
    let skeletal_mesh_lod_bias = if tier == WukongGpuTier::Tier0Ultra1Tflop { 1 } else { 0 };
    let landscape_lod_dist_scale = match tier { WukongGpuTier::Tier0Ultra1Tflop | WukongGpuTier::Tier1Budget2Tflop => 1.0, WukongGpuTier::Tier2Mainstream6Gb => 1.5, _ => 2.0 };
    let light_max_draw_dist_scale = match tier { WukongGpuTier::Tier0Ultra1Tflop => 0.75, WukongGpuTier::Tier1Budget2Tflop => 0.85, WukongGpuTier::Tier2Mainstream6Gb => 0.95, _ => 1.00 };

    // Discrete 4-state 3D Pareto frontier evaluation across candidate scales (non-dominated pruned!).
    let tsr_r11 = !use_fp16;
    let mut candidates: Vec<(f64, f64, f64)> = Vec::with_capacity(49);
    for &sc in &SCALES {
        for &(c_mul, h_mul, v_off) in &[(0.82, 1.18, -220i64), (0.94, 1.06, -80), (1.0, 1.0, 0), (1.10, 0.88, 220)] {
            let fps_p = (eff_tf * 9.5 * rt_fps_mul * fg_fps_mul * calib_mul * sub_fps_mul * turbo_fps_mul * h_mul
                / ((sc as f32 / 56.0).powf(1.85) * px_ratio))
                .clamp(8.0, 240.0)
                .min(cpu_chaos_fps_cap);
            let v_p = (wb_estimate_vram_mb(tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px, use_fp16)
                + fg_vram_mb + rt_vram_mb) as i64 + sub_vram_delta + v_off;
            let c_p = ((sc as f64 / 75.0) * 0.72 * c_mul + 0.28).clamp(0.1, 1.0);
            let h_p = (fps_p as f64 / final_cap.max(24) as f64).clamp(0.15, 1.0);
            let m_p = (1.0 - (v_p.max(0) as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.05, 1.0);
            candidates.push((c_p, h_p, m_p));
        }
    }
    let c_boost = ((scale_pct as f64 / 75.0) * 0.72 + 0.28).clamp(0.1, 1.0);
    let h_boost = (est_base_fps as f64 / final_cap.max(24) as f64).clamp(0.15, 1.0);
    let v_boost = (1.0 - (est_vram_mb as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.08, 1.0);
    candidates.push((c_boost, h_boost, v_boost));
    let frontier = wb_prune_pareto_3d(&candidates);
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
    let hv_boost = wb_pareto_hypervolume_3d(&frontier);
    let hv_stock = wb_pareto_hypervolume_3d(&[(c_stock, h_stock, v_stock)]);
    let hv_gain_pct = if hv_stock > 1e-6 { ((hv_boost - hv_stock) / hv_stock) * 100.0 } else { 0.0 };
    let use_reflex = audit.gpu_vendor == GpuVendor::Nvidia && !zero_gpu;
    let reflex_mode: u8 = if !use_reflex { 0 } else if audit.sys_env.on_battery { 1 } else { 2 };
    let mut note = if audit.log_diag.gpu_hang_detected {
        "SELF-HEAL: b1.log GPU hang detected — async compute & Full RT disabled for stability"
    } else if audit.rebar_warning {
        "WARNING: Intel Arc Resizable BAR looks disabled — enable ReBAR in BIOS for major UE5 gains"
    } else if mode == WukongBoostMode::Auto && audit.sys_env.on_battery {
        "Battery Eco mode active: capped FPS for smooth handheld/laptop endurance"
    } else if zero_gpu {
        "Tier 0/1 low-TFLOP profile: zero-GPU-overhead governor + R11G11B10 TSR + scaled Cinematic Lumen"
    } else if hdr4k30 {
        "4K 30 Hz HDR TV lock: exact 33.33 ms pacing + negative LOD sharpness + Software Lumen"
    } else if full_rt_level != WbFullRtLevel::Off {
        "Flagship Full RT enabled (GUS Rtx) with coupled 36-var MaxSAT VRAM/cadence budget"
    } else {
        "Coupled 36-var MaxSAT Cinematic + AA Low (HyperTSR) + Deep SW Lumen + Harmonic Chaos"
    }.to_string();
    if !bandit_note.is_empty() {
        note.push_str(&bandit_note);
    }

    let tsr_history_pct = if use_fp16_200 { 200 } else { 100 };
    let dyn_res_max_pct = if cpu_bound_reinvested { max_s.max(scale_pct) } else { max_s };
    WukongBoostPlan {
        mode, upscaler, profile: opts.profile, chapter: opts.chapter, quality_bias: eff_bias,
        lumen_quality: opts.lumen_quality, frame_gen, full_rt_level,
        rt_mode: opts.rt_mode, software_pt_active, tsr_turbo: tsr_turbo_eff,
        tsr_update_quality, tsr_rejection_aa_quality, tsr_tile_overscan,
        tsr_rejection_samples, tsr_velocity_clamp_samples, vrs_conservative,
        keep_all_on: opts.keep_all_on, respect_ingame: opts.respect_ingame,
        fast_load: opts.fast_load, ultrawide_active, cpu_bound_reinvested,
        tier, vendor: audit.gpu_vendor, est_tflops: eff_tf,
        measured_bw_gbs: bw_gbs, roofline_class: rf_class, is_uma,
        effective_vram_mb: base_vram_mb, display_w: disp_w, display_h: disp_h,
        display_hz: disp_hz, hdr10_mode,
        async_compute, use_reflex, reflex_mode, one_frame_thread_lag, tonemap_sharpen,
        vrs_contrast_adaptive, zero_gpu_companion: zero_gpu, scale_pct,
        dyn_res_min_pct: min_s, dyn_res_max_pct, dyn_res_budget_ms: budget_ms,
        fps_cap: final_cap, internal_w, internal_h, mip_lod_bias, view_mip_bias_offset,
        tsr_history_pct, tsr_r11g11b10: !use_fp16,
        tsr_sample_count, tsr_flicker_period, lumen_probe_ds: probe_ds, lumen_trace_budget: trace_b,
        lumen_atlas_px: atlas_px, lumen_refl_ds: refl_ds, lumen_refl_max_rough: refl_rough,
        lumen_probe_accum: p_acc, lumen_refl_accum: r_acc, lumen_lighting_update, lumen_radiosity_update,
        lumen_trace_oct_res, lumen_adaptive_probe_frac, lumen_stochastic_interp,
        lumen_jitter_width, lumen_temporal_dist_thresh, lumen_foliage_backface,
        lumen_diffuse_ssao, lumen_srao_bent_normal, lumen_srao_downsample,
        lumen_srao_temporal, lumen_trace_mesh_sdfs, lumen_mesh_sdf_dist_cm,
        lumen_card_max_res, lumen_surface_min_hits, lumen_mesh_cards_min_size,
        lumen_global_sdf_res, lumen_radiosity_probe_spacing, lumen_refl_screen_steps,
        lumen_refl_bilateral_filter, lumen_refl_temporal_dist_thresh,
        lumen_translucency_grid_px, lumen_trans_grid_z,
        vsm_physical_pages: vsm_pages, vsm_smrt_rays: smrt_rays,
        vsm_use_receiver_mask: true, vsm_one_pass_proj: true,
        vsm_invalidate_use_hzb: true, vsm_smrt_adaptive: true, vsm_smrt_dither_scale: 1.0,
        vsm_lod_bias_dir, vsm_lod_bias_dir_moving, vsm_lod_bias_local_moving,
        vsm_mark_coarse_pages: true, vsm_max_light_age, vsm_max_pages_evict,
        foliage_wpo_disable_dist, foliage_lod_scale, foliage_min_screen_size,
        decal_fade_screen_size_mult,
        volumetric_fog, fog_grid_px: fog_px, fog_grid_z: fog_z, fog_conservative_depth: true,
        hair_strands_enabled, hair_lod_mode: hair_lod, hair_msaa_spp, hair_sky_samples,
        hair_sim_substeps, hair_sim_iters, hair_use_single_guide,
        nanite_max_px_per_edge: nanite_edge, nanite_pool_mb: nanite_pool,
        nanite_bw_limit_mb_s, nanite_stream_async,
        streaming_pool_mb: stream_pool, streaming_temp_mb: stream_temp,
        stream_async_time_limit_ms, stream_priority_extra_ms,
        stream_actors_update_ms, stream_unreg_comp_ms,
        d3d12_max_frame_latency, auto_bandit_delta, bandit_updates, bandit_arm_idx, bandit_lumen_shift,
        stream_amortize_copy, stream_max_tex_per_frame, stream_static_comp_per_frame, stream_hidden_prim_scale,
        lumen_rough_spec_max_rough, lumen_hzb_fullres_depth, sky_transmittance_small_fmt,
        translucency_vol_dim, tsr_flicker_max_luma,
        vt_pool_scale: vt_scale, vt_max_uploads: vt_up, vt_max_tiles_per_frame, vt_feedback_factor,
        max_anisotropy: aniso,
        rdg_cull_merge_parallel: true, d3d12_cmd_batch_discard: true,
        occlusion_parallel_prim_fetch: true, mesh_draw_dynamic_instancing: true,
        mesh_draw_use_cached: true, bloom_async_compute: async_compute,
        gc_clustering: true, audio_max_channels,
        io_disp_buffer_mb, io_disp_buffer_kb, io_disp_cache_mb, io_disp_decomp_workers,
        io_disp_decomp_on_starvation, io_disp_sort_by_offset,
        level_stream_reg_granularity, level_stream_unreg_granularity,
        pso_precache_proxy_delay, fast_load_priority_only,
        pso_keep_in_memory, pso_keep_graphics_max, pso_keep_compute_max,
        overlap_level_streaming, force_gc_after_stream_out, cont_inc_gc_pending_purge,
        rt_pool_min_mb, rt_pool_multi_alias: true, skylight_capture_timeslice: true,
        parallel_prepass_post: true, d3d12_residency_mgmt: true,
        physics_tier, chaos_async_physics, presented_fps_target, phys_harmonic_hz, phys_substeps,
        phys_max_substep_dt, phys_max_delta_time, chaos_solver_iterations,
        chaos_pushout_iterations, chaos_projection_iterations,
        chaos_constraint_pool_warm, chaos_min_parallel_task_size,
        chaos_cloth_enabled, chaos_cloth_tethers: true, chaos_cloth_min_batch,
        chaos_cloth_substeps, chaos_cloth_iters,
        chaos_ccd_tight_bbox: true, chaos_break_only_strained: true, chaos_max_active_clusters,
        chaos_rban_enabled: true, chaos_rban_substeps, chaos_aabb_slice_sec,
        chaos_worker_threads, chaos_partial_island_sleep: true,
        chaos_per_advance_breaks, niagara_emitter_budget,
        niagara_global_sdf_trace, water_refract_ds, water_vsm_filter, vsm_wpo_lod_bias,
        phys_offload_backend,
        thermal_throttle_applied, thermal_scale, dynamic_res_enabled, motion_blur_quality,
        lumen_irradiance_format, lumen_fast_update_amount, lumen_srao_max_albedo,
        lumen_srao_foliage_strength, lumen_rc_clipmap_extent, lumen_rc_grid_res,
        lumen_rc_keep_frames, lumen_refl_foliage_max_rough, lumen_refl_ss_recon,
        lumen_refl_ss_rough_scale, lumen_trans_front_refl, lumen_direct_lighting_update,
        lumen_far_field, lumen_heightfield_steps, lumen_card_capture_factor,
        lumen_card_texel_density, tsr_separate_translucency, tsr_exposure_offset,
        upscale_quality, vsm_smrt_max_ray_angle, shadow_radius_threshold,
        cloud_sample_min, cloud_view_max_samples, cloud_dist_max_samples, cloud_rt_mode,
        sky_aerial_lut_width, sky_sample_count_max, fog_inject_shadowed_sep,
        water_reflection, view_distance_scale, hlod_distance_scale,
        skeletal_mesh_lod_bias, landscape_lod_dist_scale, light_max_draw_dist_scale,
        lumen_solved_lvl: lumen_lvl as u8, hair_solved_lvl: hair_lvl as u8,
        vsm_solved_lvl: vsm_lvl as u8, fog_solved_lvl: fog_lvl as u8,
        nanite_solved_lvl: nanite_lvl as u8, post_solved_lvl: post_lvl as u8,
        maxsat_ok: sat.sat, pareto_frontier_size: frontier.len(),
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
            audit.log_diag = inspect_wb_b1_log(saved);
            audit.async_compute_safe = supports_safe_async_compute(&audit.gpu_name, audit.gpu_vendor, audit.tier) && !audit.log_diag.gpu_hang_detected;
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
            audit.dx_flip_vrr_pref_set = audit.game_exe.as_ref().map(|e| has_windows_dx_flip_vrr_prefs(e)).unwrap_or(false);
            let (sk, fg) = probe_wb_storage_info(gd);
            let dk = wb_drive_key(gd);
            let cached_disk = load_wb_storage_bench_cache(&dk);
            audit.measured_disk_mb_s = cached_disk.map(|(seq, _, _, _, _)| seq);
            audit.measured_disk_rand_mb_s = cached_disk.map(|(_, rnd, _, _, _)| rnd).filter(|&v| v > 0.0);
            audit.measured_io_buf_kb = cached_disk.map(|(_, _, _, bk, _)| bk);
            audit.storage_kind = if let Some((seq, _, _, _, ck)) = cached_disk {
                if ck == WbStorageKind::Nvme && seq >= 750.0 && sk == WbStorageKind::SataSsd {
                    WbStorageKind::Nvme
                } else if sk != WbStorageKind::Unknown {
                    sk
                } else {
                    ck
                }
            } else {
                sk
            };
            audit.storage_qd = cached_disk
                .map(|(_, _, qd, _, _)| qd.clamp(1, 12))
                .unwrap_or_else(|| audit.storage_kind.recommended_qd())
                .max(audit.storage_kind.recommended_qd());
            audit.storage_free_gb = fg;
            audit.utoc_meta = audit.paks_dir.as_deref().map(probe_wb_utoc_metadata).unwrap_or_default();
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
    let _ = writeln!(s, "  Game:        {} | dGPU Pref={} | DXFlip/VRR={} | ConfigDir={} (exists={})", a.storefront, a.high_perf_gpu_pref_set, a.dx_flip_vrr_pref_set, a.config_dir.display(), a.config_dir_exists);
    let _ = writeln!(s, "  Storage/Log: {} QD={} ({:.1} GB free) | UTOC={} ({:.1} MB, {}KB blk) | VRS2={} | b1.log hang={} oom={}", a.storage_kind.label(), a.storage_qd.max(1), a.storage_free_gb, a.utoc_meta.utoc_count, a.utoc_meta.total_toc_mb, a.utoc_meta.block_kb.max(64), a.vrs_tier2_safe, a.log_diag.gpu_hang_detected, a.log_diag.vram_oom_detected);
    let _ = writeln!(s, "  Game Root:   {}", a.game_root.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not found".to_string()));
    s
}

/// Formats the storage/IoStore fast-loading profile for the current host and plan.
pub fn format_wukong_load_profile(a: &WukongHostAudit, p: &WukongBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Fast-Loading & IoDispatcher Profile ===");
    let _ = writeln!(
        s,
        "  Storage      : {} | QD={} | Free={:.1} GB | Seq={} | Rand={}",
        a.storage_kind.label(),
        a.storage_qd.max(1),
        a.storage_free_gb,
        a.measured_disk_mb_s.map(|v| format!("{v:.1} MB/s")).unwrap_or_else(|| "n/a (run load-bench)".into()),
        a.measured_disk_rand_mb_s.map(|v| format!("{v:.1} MB/s")).unwrap_or_else(|| "n/a".into())
    );
    let _ = writeln!(
        s,
        "  UTOC Headers : {} files | {:.1} MB | {} compressed ({} blocks) | block={} KB",
        a.utoc_meta.utoc_count, a.utoc_meta.total_toc_mb, a.utoc_meta.compressed_count,
        a.utoc_meta.compressed_blocks, a.utoc_meta.block_kb.max(64)
    );
    let _ = writeln!(
        s,
        "  IoDispatcher : Buf={} MB | BufKB={} KB | Cache={} MB | Workers={} | SortByOffset={}",
        p.io_disp_buffer_mb, p.io_disp_buffer_kb, p.io_disp_cache_mb,
        p.io_disp_decomp_workers, p.io_disp_sort_by_offset
    );
    let _ = writeln!(
        s,
        "  PSO/Stream   : FastLoad={} | PriorityOnly={} | DelayStrategy={} | KeepPSO={} (G={}/C={})",
        p.fast_load, p.fast_load_priority_only, p.pso_precache_proxy_delay,
        p.pso_keep_in_memory, p.pso_keep_graphics_max, p.pso_keep_compute_max
    );
    let _ = writeln!(
        s,
        "  Level Stream : RegGran={} | UnregGran={} | Overlap={} | ForceGC={} | ContIncGC={}",
        p.level_stream_reg_granularity, p.level_stream_unreg_granularity,
        p.overlap_level_streaming, p.force_gc_after_stream_out, p.cont_inc_gc_pending_purge
    );
    s
}

pub fn format_wukong_plan(p: &WukongBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "WukongBoost Plan — {} ({})", p.mode.label(), p.tier.label());
    let _ = writeln!(s, "  Output:      {}x{} @ {:.2} Hz (Cap={} FPS, Budget={:.2} ms, HDR10={})", p.display_w, p.display_h, p.display_hz, p.fps_cap, p.dyn_res_budget_ms, p.hdr10_mode);
    let _ = writeln!(s, "  Upscaler:    {} | {}% ({}x{}) | DynRes={} ({}..{}%) | History={}% ({}) | MipBias={:.3}", p.upscaler.label(), p.scale_pct, p.internal_w, p.internal_h, if p.dynamic_res_enabled { "ON" } else { "OFF" }, p.dyn_res_min_pct, p.dyn_res_max_pct, p.tsr_history_pct, if p.tsr_r11g11b10 { "R11G11B10" } else { "FP16" }, p.mip_lod_bias);
    let _ = writeln!(s, "  Lumen (SW):  ProbeDS={} | TraceBudget={} | Atlas={} | ReflDS={} | MaxRough={:.2} | Lvl={} | IrrFmt={}", p.lumen_probe_ds, p.lumen_trace_budget, p.lumen_atlas_px, p.lumen_refl_ds, p.lumen_refl_max_rough, p.lumen_solved_lvl, p.lumen_irradiance_format);
    let _ = writeln!(s, "  Memory/VSM:  Pool={} MB | Nanite={} MB (edge={:.2}) | VSM={} pages | Fog={}({}px/Z={}) | Hair={}({}spp)", p.streaming_pool_mb, p.nanite_pool_mb, p.nanite_max_px_per_edge, p.vsm_physical_pages, if p.volumetric_fog { "ON" } else { "OFF" }, p.fog_grid_px, p.fog_grid_z, if p.hair_strands_enabled { "ON" } else { "OFF" }, p.hair_msaa_spp);
    let therm_s = if p.thermal_throttle_applied { format!(" | Thermal={:.2}x", p.thermal_scale) } else { String::new() };
    let _ = writeln!(s, "  Vendor Safe: AsyncCompute={} | VRS2={} | Reflex={} | ZeroGpu={} | MaxSAT={} (Front={}) | Roofline={} ({:.0} GB/s){therm_s}", p.async_compute, p.vrs_contrast_adaptive, p.use_reflex, p.zero_gpu_companion, p.maxsat_ok, p.pareto_frontier_size, p.roofline_class.label(), p.measured_bw_gbs);
    let _ = writeln!(s, "  Clouds/LOD:  Cloud={}..{} (RT={}) | SkyLUT={} | ViewDist={:.2} | HLOD={:.2} | LightDist={:.2} | MB={}", p.cloud_sample_min, p.cloud_view_max_samples, p.cloud_rt_mode, p.sky_aerial_lut_width, p.view_distance_scale, p.hlod_distance_scale, p.light_max_draw_dist_scale, p.motion_blur_quality);
    let _ = writeln!(s, "  Scene/RT:    {} / {} | Bias={} | FullRT={} | RtMode={} | TurboTSR={} | FG={} | KeepAll={} | FastLoad={} | Reinvest={}", p.profile.label(), p.chapter.label(), p.quality_bias.label(), p.full_rt_level.label(), p.rt_mode.label(), if p.tsr_turbo { "ON" } else { "OFF" }, p.frame_gen.label(), p.keep_all_on, p.fast_load, p.cpu_bound_reinvested);
    let _ = writeln!(s, "  Smoothness:  AsyncLim={:.1}ms | PrioExtra={:.1}ms | ActorsLim={:.1}ms | UnregLim={:.1}ms | D3D12Lat={} | AutoBandit={:+}% (n={})", p.stream_async_time_limit_ms, p.stream_priority_extra_ms, p.stream_actors_update_ms, p.stream_unreg_comp_ms, p.d3d12_max_frame_latency, p.auto_bandit_delta, p.bandit_updates);
    if p.upscaler == WukongUpscaler::Tsr && (p.software_pt_active || p.tsr_turbo) {
        let _ = writeln!(s, "  TSR Tip:     Run `wukong_boost fg-companion` for cross-vendor 2x frame gen on TSR.");
    }
    let _ = writeln!(s, "  Physics/IO:  {} {}Hz (Async={}, {}x{:.4}s) iter={}/{}/{} breaks={} clusters={} Cloth={}x{} HairSim={}x{} | IoBuf={}MB/{}KB Cache={}MB Dec={}", p.physics_tier.label(), p.phys_harmonic_hz, p.chaos_async_physics, p.phys_substeps, p.phys_max_substep_dt, p.chaos_solver_iterations, p.chaos_pushout_iterations, p.chaos_projection_iterations, p.chaos_per_advance_breaks, p.chaos_max_active_clusters, p.chaos_cloth_substeps, p.chaos_cloth_iters, p.hair_sim_substeps, p.hair_sim_iters, p.io_disp_buffer_mb, p.io_disp_buffer_kb, p.io_disp_cache_mb, p.io_disp_decomp_workers);
    let _ = writeln!(s, "  Quality/HV:  ViewMip={:.3} | FlickerPeriod={} | HairMSAA={} | HV={:.3} vs {:.3} (+{:.1}%)", p.view_mip_bias_offset, p.tsr_flicker_period, p.hair_msaa_spp, p.hv_boost, p.hv_stock, p.hv_gain_pct);
    let _ = writeln!(s, "  Est. Budget: ~{:.1} FPS base | ~{} MB VRAM | {}", p.est_base_fps, p.est_vram_mb, p.note);
    s
}

/// Per-setting Cost X-Ray showing BOTH Fixed-Scale toggle cost and Auto-Rescaled cost (`dFPS`, `dVRAM MB`, `dHV%`).
pub fn explain_wukong_plan_costs(audit: &WukongHostAudit, opts: &WbSolveOpts) -> String {
    let cached_ig = opts.respect_ingame.then(|| load_wb_ingame_prefs(&audit.config_dir));
    let base = solve_wukong_boost_plan_with_ingame(audit, opts, cached_ig.as_ref());
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Cost X-Ray ({}) ===", audit.gpu_name);
    let _ = writeln!(s, "  Base: {}% ({}x{}) | ~{:.1} FPS | ~{} MB VRAM | Lumen=L{} | Hair=L{} | VSM=L{} | Fog=L{} | RT={} | Phys={} | Thermal={:.2}x", base.scale_pct, base.internal_w, base.internal_h, base.est_base_fps, base.est_vram_mb, base.lumen_solved_lvl, base.hair_solved_lvl, base.vsm_solved_lvl, base.fog_solved_lvl, base.full_rt_level.label(), base.physics_tier.label(), base.thermal_scale);
    let cases: Vec<(&str, WbSolveOpts)> = vec![
        ("Bias=Performance", WbSolveOpts { quality_bias: WbQualityBias::Performance, bias_explicit: true, ..opts.clone() }),
        ("Bias=Quality", WbSolveOpts { quality_bias: WbQualityBias::Quality, bias_explicit: true, ..opts.clone() }),
        ("Lumen=Perf", WbSolveOpts { lumen_quality: WbLumenQuality::Perf, ..opts.clone() }),
        ("Lumen=Ultra", WbSolveOpts { lumen_quality: WbLumenQuality::Ultra, ..opts.clone() }),
        ("Fog=Off", WbSolveOpts { fog_toggle: WbFeatureToggle::Off, ..opts.clone() }),
        ("Hair=Off", WbSolveOpts { hair_toggle: WbFeatureToggle::Off, ..opts.clone() }),
        ("Physics=Compact", WbSolveOpts { physics_override: Some(WbPhysicsTier::CompactUma), ..opts.clone() }),
        ("AsyncPhysics=On", WbSolveOpts { async_physics: WbFeatureToggle::On, ..opts.clone() }),
        ("AsyncPhysics=Off", WbSolveOpts { async_physics: WbFeatureToggle::Off, ..opts.clone() }),
        ("Cloth=Off", WbSolveOpts { cloth_toggle: WbFeatureToggle::Off, ..opts.clone() }),
        ("FullRT=Medium", WbSolveOpts { full_rt_override: Some(WbFullRtLevel::Medium), ..opts.clone() }),
        ("FrameGen=Off", WbSolveOpts { frame_gen: WbFrameGenMode::Off, ..opts.clone() }),
    ];
    for (label, o) in cases {
        let p_fix = solve_wukong_boost_plan_with_ingame(audit, &WbSolveOpts { fixed_scale_override: Some(base.scale_pct), ..o.clone() }, cached_ig.as_ref());
        let p = solve_wukong_boost_plan_with_ingame(audit, &o, cached_ig.as_ref());
        let fix_dfps = p_fix.est_base_fps - base.est_base_fps;
        let dfps = p.est_base_fps - base.est_base_fps;
        let dvram = p.est_vram_mb as i64 - base.est_vram_mb as i64;
        let dhv = p.hv_gain_pct - base.hv_gain_pct;
        let _ = writeln!(s, "  {label:<18} | Fix={fix_dfps:+6.1} | Auto={:>3}% dFPS={dfps:+6.1} | dVRAM={dvram:+5} MB | dHV={dhv:+6.1}% | RT={}", p.scale_pct, p.full_rt_level.code());
    }
    s
}

/// 9-cell What-If Matrix (`3 profiles x 3 biases`) showing scale, FPS, VRAM, and HV gain.
pub fn simulate_wukong_whatif_matrix(audit: &WukongHostAudit, opts: &WbSolveOpts) -> String {
    let cached_ig = opts.respect_ingame.then(|| load_wb_ingame_prefs(&audit.config_dir));
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — 9-Cell What-If Pareto Matrix ({}) ===", audit.gpu_name);
    for prof in [WbGameplayProfile::Standard, WbGameplayProfile::BossRush, WbGameplayProfile::ChapterScenic] {
        for bias in [WbQualityBias::Performance, WbQualityBias::Balanced, WbQualityBias::Quality] {
            let p = solve_wukong_boost_plan_with_ingame(audit, &WbSolveOpts {
                profile: prof,
                quality_bias: bias,
                bias_explicit: true,
                ..opts.clone()
            }, cached_ig.as_ref());
            let _ = writeln!(
                s,
                "  {:<14} / {:<11} | {:>3}% | ~{:>5.1} FPS | {:>5} MB | RT={:<14} | HV={:+.1}%",
                prof.label(), bias.label(), p.scale_pct, p.est_base_fps, p.est_vram_mb, p.full_rt_level.label(), p.hv_gain_pct
            );
        }
    }
    s
}

/// Cross-vendor driver, upscaler, Frame Gen, and Full RT parity summary.
pub fn format_wukong_vendor_parity(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Cross-Vendor Parity ({}) ===", audit.gpu_name);
    let _ = writeln!(s, "  Vendor       : {} | UMA={} | AsyncSafe={}", audit.gpu_vendor.label(), plan.is_uma, audit.async_compute_safe);
    let _ = writeln!(s, "  Upscalers    : TSR (Universal) | FSR 3 (Universal) | XeSS (Universal) | DLSS ({})", if audit.gpu_vendor == GpuVendor::Nvidia { "Native" } else { "Fallback->TSR" });
    let _ = writeln!(s, "  Frame Gen    : {} | nvof_dll={} | SecondaryGPU={}", plan.frame_gen.label(), audit.nvof_dll_present, audit.secondary_gpu_name.as_deref().unwrap_or("none"));
    let _ = writeln!(s, "  Full RT      : {} | Reflex={} | DXFlip/VRR={}", plan.full_rt_level.label(), plan.use_reflex, audit.dx_flip_vrr_pref_set);
    let _ = writeln!(s, "  Physics Path : {} | Workers={} | Substeps={}x{:.4}s", plan.phys_offload_backend, plan.chaos_worker_threads, plan.phys_substeps, plan.phys_max_substep_dt);
    s
}

/// Self-test verifying solver invariants, Pareto monotonicity, hardware classification, and caches.
pub fn self_test_wukong_boost() -> String {
    let uma = WukongHostAudit {
        gpu_name: "AMD Radeon Vega 8".to_string(),
        gpu_vendor: GpuVendor::Amd,
        vram_mb: 512,
        shared_ram_mb: 8_192,
        is_integrated: true,
        est_tflops: 1.4,
        tier: WukongGpuTier::Tier0Ultra1Tflop,
        display_w: 1920,
        display_h: 1080,
        display_hz: 60.0,
        ram_mb: 16_384,
        logical_cores: 8,
        ..Default::default()
    };
    let flag = WukongHostAudit {
        gpu_name: "NVIDIA GeForce RTX 5090".to_string(),
        gpu_vendor: GpuVendor::Nvidia,
        vram_mb: 32_768,
        shared_ram_mb: 32_768,
        est_tflops: 104.0,
        tier: WukongGpuTier::Tier4Enthusiast16Gb,
        async_compute_safe: true,
        display_w: 3840,
        display_h: 2160,
        display_hz: 144.0,
        ram_mb: 65_536,
        logical_cores: 32,
        ..Default::default()
    };
    let mid6 = WukongHostAudit {
        gpu_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
        gpu_vendor: GpuVendor::Nvidia,
        vram_mb: 6_141,
        shared_ram_mb: 8_192,
        est_tflops: 8.6,
        tier: WukongGpuTier::Tier2Mainstream6Gb,
        async_compute_safe: true,
        vrs_tier2_safe: supports_vrs_tier2("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia),
        display_w: 1920,
        display_h: 1080,
        display_hz: 144.0,
        ram_mb: 16_384,
        logical_cores: 16,
        ..Default::default()
    };
    let pu = solve_wukong_boost_plan_opts(&uma, &WbSolveOpts::default());
    let pf = solve_wukong_boost_plan_opts(&flag, &WbSolveOpts::default());
    let pt = solve_wukong_boost_plan_opts(&flag, &WbSolveOpts { profile: WbGameplayProfile::PathTracing, ..Default::default() });
    let m_base = solve_wukong_boost_plan_opts(&mid6, &WbSolveOpts::default());
    let m_nofog = solve_wukong_boost_plan_opts(&mid6, &WbSolveOpts { fog_toggle: WbFeatureToggle::Off, ..Default::default() });
    let m_nohair = solve_wukong_boost_plan_opts(&mid6, &WbSolveOpts { hair_toggle: WbFeatureToggle::Off, ..Default::default() });
    let mut utoc_buf = [0u8; 96];
    utoc_buf[0..16].copy_from_slice(b"-==--==--==--==-");
    utoc_buf[16] = 5;
    utoc_buf[24..28].copy_from_slice(&12u32.to_le_bytes());
    utoc_buf[28..32].copy_from_slice(&64u32.to_le_bytes());
    utoc_buf[44..48].copy_from_slice(&65_536u32.to_le_bytes());
    utoc_buf[80] = 1 | 8;
    let utoc_ok = parse_ue5_utoc_header(&utoc_buf)
        .is_some_and(|h| h.version == 5 && h.compression_block_size == 65_536 && h.is_compressed && h.is_indexed);
    let vrs_ok = supports_vrs_tier2("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia)
        && !supports_vrs_tier2("Intel(R) UHD Graphics", GpuVendor::Intel)
        && !supports_vrs_tier2("NVIDIA GeForce GTX 1060", GpuVendor::Nvidia);
    let explain_nonzero = m_nofog.est_vram_mb < m_base.est_vram_mb
        && m_nohair.est_vram_mb < m_base.est_vram_mb
        && ((m_nofog.est_base_fps - m_base.est_base_fps).abs() > 0.5 || m_nofog.scale_pct > m_base.scale_pct)
        && ((m_nohair.est_base_fps - m_base.est_base_fps).abs() > 0.5 || m_nohair.scale_pct > m_base.scale_pct);
    let m_fg = solve_wukong_boost_plan_opts(&mid6, &WbSolveOpts { frame_gen: WbFrameGenMode::DlssG, ..Default::default() });
    let fg_harm_ok = m_fg.presented_fps_target == (m_fg.fps_cap * 2).min(240)
        && m_fg.phys_harmonic_hz == m_fg.presented_fps_target.clamp(60, 120);
    let cloth_mono_ok = pu.chaos_cloth_substeps <= m_base.chaos_cloth_substeps
        && m_base.chaos_cloth_substeps <= pf.chaos_cloth_substeps
        && pu.chaos_cloth_iters <= m_base.chaos_cloth_iters
        && m_base.chaos_cloth_iters <= pf.chaos_cloth_iters;
    let mut t3_a = mid6.clone();
    t3_a.gpu_name = "NVIDIA GeForce RTX 4070".to_string();
    t3_a.vram_mb = 12_288; t3_a.est_tflops = 29.1; t3_a.tier = WukongGpuTier::Tier3UpperMid10Gb;
    let t3_on = solve_wukong_boost_plan_opts(&t3_a, &WbSolveOpts { async_physics: WbFeatureToggle::On, ..Default::default() });
    let t3_off = solve_wukong_boost_plan_opts(&t3_a, &WbSolveOpts { async_physics: WbFeatureToggle::Off, ..Default::default() });
    let async_cons_ok = t3_on.chaos_async_physics && !t3_off.chaos_async_physics
        && t3_on.est_vram_mb >= t3_off.est_vram_mb
        && !pf.chaos_async_physics;
    let mut mid_thr = mid6.clone();
    mid_thr.throttle_ratio = Some(0.75);
    let m_thr = solve_wukong_boost_plan_opts(&mid_thr, &WbSolveOpts::default());
    let thermal_ok = m_thr.thermal_throttle_applied && m_thr.est_tflops < m_base.est_tflops;
    let pareto_pruned_ok = pf.pareto_frontier_size > 0 && pf.pareto_frontier_size < 49;
    let m_perf = solve_wukong_boost_plan_opts(&mid6, &WbSolveOpts { quality_bias: WbQualityBias::Performance, bias_explicit: true, ..Default::default() });
    let perf_headroom_ok = m_perf.est_base_fps >= m_base.est_base_fps;
    let ok = pu.maxsat_ok
        && pf.maxsat_ok
        && pu.tsr_r11g11b10
        && !pu.use_reflex
        && pu.full_rt_level == WbFullRtLevel::Off
        && pt.full_rt_level != WbFullRtLevel::Off
        && matches!(pu.lumen_probe_ds, 16 | 32)
        && matches!(pf.lumen_probe_ds, 16 | 32)
        && (2..=12).contains(&pu.phys_substeps)
        && (2..=12).contains(&pf.phys_substeps)
        && pf.hv_boost > pf.hv_stock
        && utoc_ok
        && vrs_ok
        && explain_nonzero
        && fg_harm_ok
        && cloth_mono_ok
        && async_cons_ok
        && thermal_ok
        && pareto_pruned_ok
        && perf_headroom_ok
        && wb_pareto_hypervolume_3d(&[(0.8, 0.8, 0.8)]) > wb_pareto_hypervolume_3d(&[(0.5, 0.5, 0.5)]);
    format!(
        "WUKONG_BOOST_SELF_TEST|version={WUKONG_BOOST_VERSION}|status={}|sat=36var|uma_ok={}|flag_ok={}|pt_rt={}|front={}|utoc_ok={utoc_ok}|vrs_ok={vrs_ok}|explain_delta_ok={explain_nonzero}|fg_harm_ok={fg_harm_ok}|cloth_ok={cloth_mono_ok}|async_ok={async_cons_ok}|thermal_ok={thermal_ok}|pareto_ok={pareto_pruned_ok}|perf_ok={perf_headroom_ok}",
        if ok { "PASS" } else { "FAIL" },
        pu.maxsat_ok,
        pf.maxsat_ok,
        pt.full_rt_level.code(),
        pf.pareto_frontier_size
    )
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
        assert!(rep.contains(&format!("WukongBoost v{WUKONG_BOOST_VERSION}")));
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

    #[test]
    fn v300_36var_native_full_rt_profiles_apu_select_and_selftest() {
        // 1. Strong APU (8060S) beats weak 2 GB MX150 discrete card.
        let gpus = vec![
            WbGpuAdapterInfo { index: 0, name: "NVIDIA GeForce MX150".into(), vendor: GpuVendor::Nvidia, dedicated_vram_mb: 2048, shared_ram_mb: 8192, is_integrated: false, ..Default::default() },
            WbGpuAdapterInfo { index: 1, name: "AMD Radeon 8060S Graphics".into(), vendor: GpuVendor::Amd, dedicated_vram_mb: 512, shared_ram_mb: 32768, is_integrated: true, ..Default::default() },
        ];
        assert_eq!(select_preferred_wb_gpu_index(&gpus), Some(1));

        // 2. RTX 5090 1440p PathTracing enables Full RT & BossRush disables it.
        let mut r5090 = mk_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, false, 65_536);
        r5090.display_w = 2560; r5090.display_h = 1440; r5090.display_hz = 240.0;
        let pt = solve_wukong_boost_plan_opts(&r5090, &WbSolveOpts { profile: WbGameplayProfile::PathTracing, ..Default::default() });
        assert_eq!(pt.full_rt_level, WbFullRtLevel::High);
        let boss = solve_wukong_boost_plan_opts(&r5090, &WbSolveOpts { profile: WbGameplayProfile::BossRush, ..Default::default() });
        assert_eq!(boss.full_rt_level, WbFullRtLevel::Off);

        // 3. 100% native unlock possible on RTX 5090 1080p Auto.
        let mut r5090_1080 = r5090.clone();
        r5090_1080.display_w = 1920; r5090_1080.display_h = 1080;
        let p_nat = solve_wukong_boost_plan_opts(&r5090_1080, &WbSolveOpts { upscaler: WukongUpscaler::Dlss, ..Default::default() });
        assert!(p_nat.scale_pct >= 85 && p_nat.pareto_frontier_size >= 10);

        // 4. Self-test & transparency helpers pass.
        assert!(self_test_wukong_boost().contains("status=PASS"));
        assert!(explain_wukong_plan_costs(&r5090, &WbSolveOpts::default()).contains("dFPS="));
        assert!(simulate_wukong_whatif_matrix(&r5090, &WbSolveOpts::default()).contains("Boss-Rush"));
        assert!(format_wukong_vendor_parity(&r5090, &pt).contains("Cross-Vendor Parity"));
    }

    #[test]
    fn v310_utoc_vrs_chapter_and_coupled_explain_deltas() {
        // 1. UE5 .utoc header parser round-trip & magic guard.
        let mut buf = [0u8; 96];
        buf[0..16].copy_from_slice(b"-==--==--==--==-");
        buf[16] = 5;
        buf[24..28].copy_from_slice(&42u32.to_le_bytes());
        buf[28..32].copy_from_slice(&128u32.to_le_bytes());
        buf[36..40].copy_from_slice(&1u32.to_le_bytes());
        buf[44..48].copy_from_slice(&65_536u32.to_le_bytes());
        buf[52..56].copy_from_slice(&2u32.to_le_bytes());
        buf[80] = 0x09; // compressed + indexed
        let hdr = parse_ue5_utoc_header(&buf).unwrap();
        assert_eq!(hdr.version, 5);
        assert_eq!(hdr.entry_count, 42);
        assert_eq!(hdr.compression_block_size, 65_536);
        assert!(hdr.is_compressed && hdr.is_indexed && !hdr.is_encrypted);
        assert!(parse_ue5_utoc_header(&buf[..40]).is_none());

        // 2. VRS Tier 2 allow/deny gating.
        assert!(supports_vrs_tier2("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia));
        assert!(supports_vrs_tier2("AMD Radeon RX 7800 XT", GpuVendor::Amd));
        assert!(supports_vrs_tier2("Intel Arc B580", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("NVIDIA GeForce GTX 1060", GpuVendor::Nvidia));
        assert!(!supports_vrs_tier2("AMD Radeon RX 580", GpuVendor::Amd));

        // 3. Coupled 36-var solver produces real non-zero FPS/VRAM deltas on 6 GB RTX 4050.
        let mut a = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6_141, 8_000, false, 16_384);
        a.measured_tflops = Some(8.6);
        a.vrs_tier2_safe = true;
        let base = solve_wukong_boost_plan_opts(&a, &WbSolveOpts::default());
        let no_fog = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { fog_toggle: WbFeatureToggle::Off, ..Default::default() });
        let no_hair = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { hair_toggle: WbFeatureToggle::Off, ..Default::default() });
        let lum_perf = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { lumen_quality: WbLumenQuality::Perf, ..Default::default() });
        let lum_ultra = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { lumen_quality: WbLumenQuality::Ultra, ..Default::default() });
        assert!(base.vrs_contrast_adaptive);
        assert!(no_fog.est_vram_mb < base.est_vram_mb && (no_fog.est_base_fps > base.est_base_fps || no_fog.scale_pct > base.scale_pct));
        assert!(no_hair.est_vram_mb < base.est_vram_mb && (no_hair.est_base_fps > base.est_base_fps || no_hair.scale_pct > base.scale_pct));
        assert_eq!(lum_perf.lumen_probe_ds, 32);
        assert_eq!(lum_ultra.lumen_probe_ds, 16);
        let lum_perf_fix = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { lumen_quality: WbLumenQuality::Perf, fixed_scale_override: Some(base.scale_pct), ..Default::default() });
        let lum_ultra_fix = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { lumen_quality: WbLumenQuality::Ultra, fixed_scale_override: Some(base.scale_pct), ..Default::default() });
        assert!(lum_perf_fix.est_base_fps > lum_ultra_fix.est_base_fps);
        assert!(lum_perf.est_base_fps > lum_ultra.est_base_fps || lum_perf.scale_pct > lum_ultra.scale_pct);
        assert!(lum_ultra.est_vram_mb > lum_perf.est_vram_mb);
        assert!(base.hv_boost > base.hv_stock);
        assert!(format_wukong_load_profile(&a, &base).contains("IoDispatcher"));
    }

    #[test]
    fn v320_fg_harmonic_lock_cloth_and_async_physics_model() {
        let mut a = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6_141, 8_000, false, 16_384);
        a.measured_tflops = Some(8.6);
        a.display_hz = 144.0;
        let base = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { async_physics: WbFeatureToggle::Off, ..Default::default() });
        let fg = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { frame_gen: WbFrameGenMode::DlssG, ..Default::default() });
        assert_eq!(fg.frame_gen, WbFrameGenMode::DlssG);
        assert_eq!(fg.presented_fps_target, (fg.fps_cap * 2).min(240));
        assert_eq!(fg.phys_harmonic_hz, fg.presented_fps_target.clamp(60, 120));
        let no_cloth = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { cloth_toggle: WbFeatureToggle::Off, async_physics: WbFeatureToggle::Off, ..Default::default() });
        assert!(!no_cloth.chaos_cloth_enabled);
        assert!(no_cloth.est_vram_mb < base.est_vram_mb);
        assert!(no_cloth.est_base_fps > base.est_base_fps || no_cloth.scale_pct > base.scale_pct);
        let async_on = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { async_physics: WbFeatureToggle::On, ..Default::default() });
        assert!(async_on.chaos_async_physics && async_on.est_vram_mb >= base.est_vram_mb);
        let exp = explain_wukong_plan_costs(&a, &WbSolveOpts::default());
        assert!(exp.contains("AsyncPhysics=On") && exp.contains("Cloth=Off"));
        let ch5 = solve_wukong_boost_plan_opts(&a, &WbSolveOpts { chapter: WbChapterScene::Ch5FlamingMountains, physics_override: Some(WbPhysicsTier::BalancedParallel), ..Default::default() });
        assert_eq!(ch5.chaos_max_active_clusters, 32);
    }

    #[test]
    fn v330_async_consistency_cloth_substeps_and_water_wpo_plan() {
        let t0 = mk_audit("AMD Radeon Vega 8", GpuVendor::Amd, 512, 8_192, true, 16_384);
        let t1 = mk_audit("Intel Iris Xe Graphics", GpuVendor::Intel, 128, 8_192, true, 16_384);
        let t2 = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6_141, 8_000, false, 16_384);
        let t3 = mk_audit("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12_288, 16_000, false, 32_768);
        let t4 = mk_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, false, 65_536);
        let p0 = solve_wukong_boost_plan_opts(&t0, &WbSolveOpts::default());
        let p1 = solve_wukong_boost_plan_opts(&t1, &WbSolveOpts::default());
        let p2 = solve_wukong_boost_plan_opts(&t2, &WbSolveOpts::default());
        let p3 = solve_wukong_boost_plan_opts(&t3, &WbSolveOpts::default());
        let p4 = solve_wukong_boost_plan_opts(&t4, &WbSolveOpts::default());
        assert_eq!((p0.chaos_cloth_substeps, p0.chaos_cloth_iters), (1, 2));
        assert_eq!((p2.chaos_cloth_substeps, p2.chaos_cloth_iters), (2, 3));
        assert_eq!((p4.chaos_cloth_substeps, p4.chaos_cloth_iters), (3, 4));
        assert!(!p0.niagara_global_sdf_trace && !p1.niagara_global_sdf_trace);
        assert!(p2.niagara_global_sdf_trace && p3.niagara_global_sdf_trace && p4.niagara_global_sdf_trace);
        assert_eq!((p1.water_refract_ds, p2.water_refract_ds), (2, 1));
        assert!(!p2.water_vsm_filter && p3.water_vsm_filter && p4.water_vsm_filter);
        assert_eq!((p0.vsm_wpo_lod_bias, p2.vsm_wpo_lod_bias, p4.vsm_wpo_lod_bias), (0, 1, 2));

        // Pre/post-MaxSAT async consistency check on Tier 3 & Tier 4
        let mut t3_hi = t3.clone();
        t3_hi.logical_cores = 16;
        let t3_on = solve_wukong_boost_plan_opts(&t3_hi, &WbSolveOpts { async_physics: WbFeatureToggle::On, ..Default::default() });
        let t3_off = solve_wukong_boost_plan_opts(&t3_hi, &WbSolveOpts { async_physics: WbFeatureToggle::Off, ..Default::default() });
        assert!(t3_on.chaos_async_physics && !t3_off.chaos_async_physics);
        assert!(t3_on.est_vram_mb > t3_off.est_vram_mb);
        assert!(t3_on.est_base_fps >= t3_off.est_base_fps);
        let t4_on = solve_wukong_boost_plan_opts(&t4, &WbSolveOpts { async_physics: WbFeatureToggle::On, ..Default::default() });
        let t4_off = solve_wukong_boost_plan_opts(&t4, &WbSolveOpts { async_physics: WbFeatureToggle::Off, ..Default::default() });
        assert!(t4_on.est_vram_mb > t4_off.est_vram_mb);
        assert!(format_wukong_plan(&p2).contains("clusters=") && format_wukong_plan(&p2).contains("Cloth=2x3"));
    }

    #[test]
    fn v340_thermal_throttle_pareto_pruning_respect_ingame_and_headroom_monotonicity() {
        // 1. Sustained thermal throttle scales eff_tf.
        let mut a = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6_141, 8_000, false, 16_384);
        a.measured_tflops = Some(8.6);
        a.display_hz = 144.0;
        let cold = solve_wukong_boost_plan_opts(&a, &WbSolveOpts::default());
        a.throttle_ratio = Some(0.75);
        let warm = solve_wukong_boost_plan_opts(&a, &WbSolveOpts::default());
        assert!(!cold.thermal_throttle_applied && (cold.thermal_scale - 1.0).abs() < 1e-4);
        assert!(warm.thermal_throttle_applied && (warm.thermal_scale - 0.75).abs() < 1e-4);
        assert!(warm.est_tflops < cold.est_tflops);

        // 2. Non-dominated 3D Pareto pruning drops dominated points and preserves HV.
        let raw = vec![(0.8, 0.8, 0.8), (0.5, 0.5, 0.5), (0.8, 0.8, 0.8), (0.9, 0.6, 0.7), (0.4, 0.6, 0.5)];
        let pruned = wb_prune_pareto_3d(&raw);
        assert_eq!(pruned.len(), 2);
        assert!((wb_pareto_hypervolume_3d(&raw) - wb_pareto_hypervolume_3d(&pruned)).abs() < 1e-9);
        assert!(cold.pareto_frontier_size > 0 && cold.pareto_frontier_size < 49);

        // 3. Respect in-game prefs honors upscaler, Rtx, InsertFrame, and MotionBlur.
        let tmp = std::env::temp_dir().join(format!("wb_v340_ig_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        fs::write(
            tmp.join("GameUserSettings.ini"),
            "[/Script/GSGameSettings.GSGameUserSettings]\r\nFrameRateLimit=60.000000\r\nUISettingData=((\"SuperResolutionSampling\", \"2\"),(\"Rtx\", \"1\"),(\"RtxLevel\", \"2\"),(\"InsertFrame\", \"0\"),(\"MotionBlur\", \"2\"))\r\n",
        ).expect("write gus");
        let mut rtx = mk_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16_384, 16_000, false, 32_768);
        rtx.config_dir = tmp.clone();
        rtx.display_hz = 144.0;
        let ig_plan = solve_wukong_boost_plan_opts(&rtx, &WbSolveOpts { respect_ingame: true, ..Default::default() });
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(ig_plan.upscaler, WukongUpscaler::Fsr);
        assert_eq!(ig_plan.full_rt_level, WbFullRtLevel::Medium);
        assert_eq!(ig_plan.frame_gen, WbFrameGenMode::Off);
        assert_eq!(ig_plan.motion_blur_quality, 2);
        assert_eq!(ig_plan.fps_cap, 60);

        // 4. Native 100% and Hdr4k30 disable DynamicRes; Performance bias preserves headroom; dual Cost X-Ray output.
        let p_perf = solve_wukong_boost_plan_opts(&cold_audit_helper(), &WbSolveOpts { quality_bias: WbQualityBias::Performance, bias_explicit: true, ..Default::default() });
        let p_bal = solve_wukong_boost_plan_opts(&cold_audit_helper(), &WbSolveOpts::default());
        assert!(p_perf.est_base_fps >= p_bal.est_base_fps);
        let p4k = solve_wukong_boost_plan_opts(&cold_audit_helper(), &WbSolveOpts { mode: WukongBoostMode::Hdr4k30, ..Default::default() });
        assert!(!p4k.dynamic_res_enabled);
        let exp = explain_wukong_plan_costs(&cold_audit_helper(), &WbSolveOpts::default());
        assert!(exp.contains("Fix=") && exp.contains("Auto=") && exp.contains("Thermal="));
    }

    fn cold_audit_helper() -> WukongHostAudit {
        let mut a = mk_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 6_141, 8_000, false, 16_384);
        a.measured_tflops = Some(8.6);
        a.display_hz = 144.0;
        a
    }

    #[test]
    fn v350_cross_pc_compat_dlss_fg_rdna1_uma_vdf_and_cvar_polarity() {
        // 1. DLSS & DLSS-G hardware guards (RTX 30/20/GTX 16/AMD/HAGS-off).
        assert!(supports_dlss("NVIDIA GeForce RTX 3060", GpuVendor::Nvidia));
        assert!(!supports_dlss("NVIDIA GeForce GTX 1660 Ti", GpuVendor::Nvidia));
        assert!(!supports_dlss("AMD Radeon RX 7800 XT", GpuVendor::Amd));
        assert!(supports_dlss_g("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, Some(true)));
        assert!(!supports_dlss_g("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, Some(false)));
        assert!(!supports_dlss_g("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, Some(true)));
        let rx = mk_audit("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16_384, 16_000, false, 32_768);
        let p_rx = solve_wukong_boost_plan_opts(&rx, &WbSolveOpts { upscaler: WukongUpscaler::Dlss, upscaler_explicit: true, ..Default::default() });
        assert_eq!(p_rx.upscaler, WukongUpscaler::Tsr);

        // 2. RDNA 1 RX 5500/5600/5700 keep async compute safe.
        assert!(supports_safe_async_compute("AMD Radeon RX 5700 XT", GpuVendor::Amd, WukongGpuTier::Tier2Mainstream6Gb));
        assert!(supports_safe_async_compute("AMD Radeon RX 5600 XT", GpuVendor::Amd, WukongGpuTier::Tier2Mainstream6Gb));
        assert!(!supports_safe_async_compute("AMD Radeon RX 570", GpuVendor::Amd, WukongGpuTier::Tier1Budget2Tflop));

        // 3. Modern DXGI (TM) strings & vendor-scoped table matching.
        assert!(estimate_gpu_tflops("Intel(R) Arc(TM) Graphics", GpuVendor::Intel, 128, 16_000, true) >= 4.0);
        assert!((estimate_gpu_tflops("Qualcomm(R) Adreno(TM) X1-85 GPU", GpuVendor::Other, 128, 16_000, true) - 3.8).abs() < 0.1);
        assert!((estimate_gpu_tflops("AMD Radeon 8040S Graphics", GpuVendor::Amd, 512, 16_000, true) - 8.6).abs() < 0.1);
        assert!((estimate_gpu_tflops("NVIDIA GeForce RTX 5050 Laptop GPU", GpuVendor::Nvidia, 8_192, 8_000, false) - 9.5).abs() < 0.1);
        assert!((estimate_gpu_tflops("AMD Ryzen Z2 Go", GpuVendor::Amd, 512, 16_000, true) - 2.9).abs() < 0.1);
        assert!((estimate_gpu_tflops("NVIDIA GeForce GTX 780M", GpuVendor::Nvidia, 4_096, 8_000, false) - 2.4).abs() < 0.1);

        // 4. Handheld 16 GB RAM with 8 GB BIOS UMA carve-out preserves full 8 GB VRAM.
        let ally = mk_audit("AMD Radeon 780M Graphics", GpuVendor::Amd, 8_192, 8_192, true, 8_192);
        let p_ally = solve_wukong_boost_plan_opts(&ally, &WbSolveOpts::default());
        assert!(p_ally.effective_vram_mb >= 8_000, "UMA carve-out truncated: {}", p_ally.effective_vram_mb);

        // 5. Steam VDF parser ignores `"apps"` byte sizes.
        let vdf = "\"libraryfolders\"\n{\n  \"0\" { \"path\" \"C:\\\\Program Files (x86)\\\\Steam\"\n    \"apps\" { \"2358720\" \"138123456789\" }\n  }\n}\n";
        let libs = parse_steam_library_paths(vdf);
        assert_eq!(libs.len(), 1);
        assert!(libs[0].to_string_lossy().contains("Steam"));

        // 6. CVar polarity & safe UE5.0 async default.
        let t1 = mk_audit("Intel Iris Xe Graphics", GpuVendor::Intel, 128, 8_192, true, 16_384);
        let t4 = mk_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, false, 65_536);
        let p1 = solve_wukong_boost_plan_opts(&t1, &WbSolveOpts::default());
        let p4 = solve_wukong_boost_plan_opts(&t4, &WbSolveOpts::default());
        assert_eq!(p1.lumen_irradiance_format, 1); // faster Octahedral on Tier 1
        assert_eq!(p4.lumen_irradiance_format, 0); // higher-quality SH3 on Tier 4
        assert_eq!(p1.cloud_rt_mode, 0); // faster quarter-res trace on Tier 1
        assert_eq!(p4.cloud_rt_mode, 1); // higher-quality half-res trace on Tier 4
        assert!(!p4.chaos_async_physics); // safe UE5.0 sync default
        assert!(p4.phys_harmonic_hz <= 120);
        // Auto Frame Gen never picks phantom DualGpuOptiFlow
        let mut opt = cold_audit_helper();
        opt.secondary_gpu_idx = Some(1);
        opt.secondary_gpu_name = Some("AMD Radeon 780M Graphics".to_string());
        let p_opt = solve_wukong_boost_plan_opts(&opt, &WbSolveOpts::default());
        assert_eq!(p_opt.frame_gen, WbFrameGenMode::Off);
    }

    #[test]
    fn v360_one_frame_lag_vrr_decouple_uma_tier_coupled_maxsat_storage_and_gpu_caps() {
        // 1. r.OneFrameThreadLag=1 kept on across all tiers/profiles (incl. BossRush).
        let rtx = mk_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16_384, 16_000, false, 32_768);
        let p_boss = solve_wukong_boost_plan_opts(&rtx, &WbSolveOpts { profile: WbGameplayProfile::BossRush, ..Default::default() });
        assert!(p_boss.one_frame_thread_lag);

        // 2. High-Hz VRR ceiling decoupled from DynamicRes FrameTimeBudget.
        let mut oled240 = mk_audit("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24_576, 16_000, false, 65_536);
        oled240.display_hz = 240.0;
        let p240 = solve_wukong_boost_plan_opts(&oled240, &WbSolveOpts::default());
        assert_eq!(p240.fps_cap, 237);
        assert!(p240.dyn_res_budget_ms >= 8.0, "budget_ms slammed by VRR Hz: {}", p240.dyn_res_budget_ms);

        // 3. Battery Eco drops Reflex to Mode 1 (On without Boost).
        let mut bat = mk_audit("NVIDIA GeForce RTX 4060 Laptop GPU", GpuVendor::Nvidia, 8_192, 8_000, false, 16_384);
        bat.sys_env.on_battery = true;
        assert_eq!(solve_wukong_boost_plan_opts(&bat, &WbSolveOpts::default()).reflex_mode, 1);

        // 4. UMA SharedSystemMemory not double-halved (16 GB 890M -> Tier 2; 32 GB 8060S -> Tier 3).
        assert_eq!(classify_gpu_tier(5.2, 512, 8_000, true), WukongGpuTier::Tier2Mainstream6Gb);
        assert_eq!(classify_gpu_tier(14.0, 4_096, 14_336, true), WukongGpuTier::Tier3UpperMid10Gb);

        // 5. TITAN V does not advertise DLSS; 3050 6GB Laptop matched accurately; GTX 8xx async disabled.
        assert!(!supports_dlss("NVIDIA TITAN V", GpuVendor::Nvidia));
        assert!((estimate_gpu_tflops("NVIDIA GeForce RTX 3050 6GB Laptop GPU", GpuVendor::Nvidia, 6_144, 8_000, false) - 6.8).abs() < 0.1);
        assert!(!supports_safe_async_compute("NVIDIA GeForce GTX 880M", GpuVendor::Nvidia, WukongGpuTier::Tier1Budget2Tflop));

        // 6. Strong 8060S APU beats weak GTX 1050 Ti dGPU.
        let gpus = vec![
            WbGpuAdapterInfo { index: 0, name: "NVIDIA GeForce GTX 1050 Ti".into(), vendor: GpuVendor::Nvidia, dedicated_vram_mb: 4_096, shared_ram_mb: 8_000, is_integrated: false, ..Default::default() },
            WbGpuAdapterInfo { index: 1, name: "AMD Radeon 8060S Graphics".into(), vendor: GpuVendor::Amd, dedicated_vram_mb: 512, shared_ram_mb: 32_768, is_integrated: true, ..Default::default() },
        ];
        assert_eq!(select_preferred_wb_gpu_index(&gpus), Some(1));

        // 7. 4 GB discrete GPU in Quality mode deterministically prefers Balanced (L1) over Eco (L0).
        let gtx4 = mk_audit("NVIDIA GeForce RTX 3050", GpuVendor::Nvidia, 4_096, 8_000, false, 16_384);
        let p4g = solve_wukong_boost_plan_opts(&gtx4, &WbSolveOpts { quality_bias: WbQualityBias::Quality, bias_explicit: true, ..Default::default() });
        assert!(p4g.lumen_solved_lvl <= 1 && p4g.maxsat_ok);

        // 8. OOM flag shrinks discrete streaming_pool_mb.
        let p_norm = solve_wukong_boost_plan_opts(&rtx, &WbSolveOpts::default());
        let mut rtx_oom = rtx.clone();
        rtx_oom.log_diag.vram_oom_detected = true;
        let p_oom = solve_wukong_boost_plan_opts(&rtx_oom, &WbSolveOpts::default());
        assert!(p_oom.streaming_pool_mb < p_norm.streaming_pool_mb);
    }

    #[test]
    fn software_pt_and_tsr_turbo_replace_nvidia_rt_and_boost_fps() {
        let mut r5090 = mk_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, false, 65_536);
        r5090.display_w = 3840;
        r5090.display_h = 2160;
        r5090.display_hz = 120.0;
        let p_native_rt = solve_wukong_boost_plan_opts(&r5090, &WbSolveOpts {
            profile: WbGameplayProfile::PathTracing,
            upscaler: WukongUpscaler::Tsr,
            upscaler_explicit: true,
            ..Default::default()
        });
        assert_eq!(p_native_rt.full_rt_level, WbFullRtLevel::High);

        let p_sw_pt = solve_wukong_boost_plan_opts(&r5090, &WbSolveOpts {
            profile: WbGameplayProfile::PathTracing,
            upscaler: WukongUpscaler::Tsr,
            upscaler_explicit: true,
            rt_mode: WbRtMode::SoftwarePt,
            ..Default::default()
        });
        assert_eq!(p_sw_pt.full_rt_level, WbFullRtLevel::Off);
        assert!(p_sw_pt.software_pt_active);
        assert!(p_sw_pt.lumen_trace_mesh_sdfs && p_sw_pt.lumen_srao_bent_normal);
        let iso_tp = |p: &WukongBoostPlan| p.est_base_fps * (p.scale_pct as f32 / 56.0).powf(1.85);
        assert!(iso_tp(&p_sw_pt) > iso_tp(&p_native_rt) * 1.35, "sw_pt_iso={} ({}%) vs native_rt_iso={} ({}%)", iso_tp(&p_sw_pt), p_sw_pt.scale_pct, iso_tp(&p_native_rt), p_native_rt.scale_pct);

        let p_turbo = solve_wukong_boost_plan_opts(&r5090, &WbSolveOpts {
            profile: WbGameplayProfile::PathTracing,
            upscaler: WukongUpscaler::Tsr,
            upscaler_explicit: true,
            rt_mode: WbRtMode::SoftwarePt,
            tsr_turbo: true,
            ..Default::default()
        });
        assert!(p_turbo.tsr_turbo && p_turbo.tsr_r11g11b10);
        assert_eq!(p_turbo.tsr_update_quality, 2);
        assert_eq!(p_turbo.tsr_sample_count, 8);
        assert!(!p_turbo.vrs_conservative);
        assert!(iso_tp(&p_turbo) > iso_tp(&p_sw_pt), "turbo_iso={} ({}%) vs sw_pt_iso={} ({}%)", iso_tp(&p_turbo), p_turbo.scale_pct, iso_tp(&p_sw_pt), p_sw_pt.scale_pct);

        let cvars = crate::wukong_boost_ini::build_wukong_engine_cvars(&p_turbo);
        assert!(cvars.iter().any(|(k, v)| *k == "r.LumenScene.Radiosity" && v == "1"));
        assert!(cvars.iter().any(|(k, v)| *k == "r.TSR.History.UpdateQuality" && v == "2"));
        assert!(cvars.iter().any(|(k, v)| *k == "r.VRS.ContrastAdaptiveShading.Conservative" && v == "0"));
        for f in crate::wukong_boost_ini::FORBIDDEN_UE5_SYSTEM_SETTINGS_KEYS {
            assert!(!cvars.iter().any(|(k, _)| k.eq_ignore_ascii_case(f)), "forbidden key emitted: {f}");
        }
    }
}

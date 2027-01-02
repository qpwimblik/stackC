//! ArkBoost v2.13.0 — Pure Types, Constants, GPU Tables & Classification Helpers.
//!
//! Leaf module (`fan_out = 2`: `crate::deep_hw`, `crate::wukong_boost_hw`).

#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;

pub use crate::deep_hw::{is_known_uma_adapter_name, CpuTopologyInfo, GpuVendor};
pub use crate::wukong_boost_hw::{
    WbDisplayOutputInfo, WbGpuAdapterInfo, WbGpuBenchResult, WbStorefrontInstall, WbSystemEnvInfo,
};

pub const ARK_BOOST_VERSION: &str = "2.13.0";

/// Named gameplay scenario profile composing cleanly with `--keep-all-on`, `--respect-ingame`, and `--map`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArkGameplayProfile {
    #[default]
    Standard,
    Pvp,
    PveScenic,
    BossRaid,
    ModdedHeavy,
}

impl ArkGameplayProfile {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pvp" => Self::Pvp,
            "pve-scenic" | "pve_scenic" | "scenic" | "pve" => Self::PveScenic,
            "boss-raid" | "boss_raid" | "boss" | "raid" => Self::BossRaid,
            "modded-heavy" | "modded_heavy" | "modded" | "mods" => Self::ModdedHeavy,
            _ => Self::Standard,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Pvp => "pvp",
            Self::PveScenic => "pve-scenic",
            Self::BossRaid => "boss-raid",
            Self::ModdedHeavy => "modded-heavy",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Pvp => "PvP",
            Self::PveScenic => "PvE-Scenic",
            Self::BossRaid => "Boss-Raid",
            Self::ModdedHeavy => "Modded-Heavy",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Standard => Self::Pvp,
            Self::Pvp => Self::PveScenic,
            Self::PveScenic => Self::BossRaid,
            Self::BossRaid => Self::ModdedHeavy,
            Self::ModdedHeavy => Self::Standard,
        }
    }
}

/// Map-aware biome archetype for steering UE 5.5 pass budgets (clouds, Lumen, water, sky).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArkMapBiome {
    #[default]
    Generic,
    AberrationCave,
    OceanForest,
    DesertExpanse,
}

impl ArkMapBiome {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::AberrationCave => "aberration_cave",
            Self::OceanForest => "ocean_forest",
            Self::DesertExpanse => "desert_expanse",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Generic => "Generic",
            Self::AberrationCave => "AberrationCave",
            Self::OceanForest => "OceanForest",
            Self::DesertExpanse => "DesertExpanse",
        }
    }
}

/// Classifies an ARK map name or save stem into a rendering biome archetype.
pub fn classify_ark_map_biome(map: &str) -> ArkMapBiome {
    let m = map.trim().to_ascii_lowercase();
    if m.contains("aberration") || m.contains("cave") || m.contains("underground") || m.contains("radiation") || m.contains("radzone") {
        ArkMapBiome::AberrationCave
    } else if m.contains("island")
        || m.contains("center")
        || m.contains("ragnarok")
        || m.contains("fjordur")
        || m.contains("valguero")
        || m.contains("genesis")
        || m.contains("ocean")
        || m.contains("lostisland")
        || m.contains("astraeos")
    {
        ArkMapBiome::OceanForest
    } else if m.contains("scorched")
        || m.contains("extinction")
        || m.contains("desert")
        || m.contains("wasteland")
    {
        ArkMapBiome::DesertExpanse
    } else {
        ArkMapBiome::Generic
    }
}


/// Optional per-feature lock (`Auto`, force `On` with waste-free tuning, or force `Off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkFeatureToggle {
    #[default]
    Auto,
    On,
    Off,
}

impl ArkFeatureToggle {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "on" | "1" | "true" | "keep" | "enable" => Self::On,
            "off" | "0" | "false" | "disable" => Self::Off,
            _ => Self::Auto,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::On => "ON",
            Self::Off => "OFF",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::On,
            Self::On => Self::Off,
            Self::Off => Self::Auto,
        }
    }
}

/// Optional objective bias for the coupled MaxSAT & 3D Pareto knee-point selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkQualityBias {
    #[default]
    Balanced,
    Quality,
    Performance,
}

impl ArkQualityBias {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "quality" | "q" | "visual" | "clarity" => Self::Quality,
            "perf" | "performance" | "fps" | "speed" => Self::Performance,
            _ => Self::Balanced,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Quality => "quality",
            Self::Performance => "perf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "Balanced",
            Self::Quality => "Quality",
            Self::Performance => "Perf",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Balanced => Self::Quality,
            Self::Quality => Self::Performance,
            Self::Performance => Self::Balanced,
        }
    }
}

/// Parsed user preferences from `GameUserSettings.ini` for `--respect-ingame`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArkIngamePrefs {
    pub volumetric_clouds: Option<bool>,
    pub volumetric_fog: Option<bool>,
    pub foliage_interaction: Option<bool>,
    pub fluid_interaction: Option<bool>,
    pub sg_texture: Option<u32>,
    pub sg_view_distance: Option<u32>,
    pub sg_foliage: Option<u32>,
    pub sg_gi: Option<u32>,
    pub sg_shadow: Option<u32>,
    pub sg_reflection: Option<u32>,
    pub sg_effects: Option<u32>,
    pub sg_postprocess: Option<u32>,
    pub sg_shading: Option<u32>,
    pub sg_aa: Option<u32>,
}

/// Parses active feature flags and `sg.*` scalability levels from `GameUserSettings.ini` text.
pub fn parse_ark_ingame_prefs(ini_src: &str) -> ArkIngamePrefs {
    let mut out = ArkIngamePrefs::default();
    let parse_bool = |v: &str| -> Option<bool> {
        match v.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => None,
        }
    };
    let parse_sg = |v: &str| -> Option<u32> {
        v.trim()
            .parse::<f32>()
            .ok()
            .filter(|n| n.is_finite())
            .map(|n| n.round().clamp(0.0, 4.0) as u32)
    };
    for raw in ini_src.strip_prefix('\u{feff}').unwrap_or(ini_src).lines() {
        let tr = raw.trim();
        if tr.is_empty() || tr.starts_with(';') || tr.starts_with('[') {
            continue;
        }
        let Some((k, v)) = tr.split_once('=') else {
            continue;
        };
        let kl = k.trim().to_ascii_lowercase();
        match kl.as_str() {
            "bdisablevolumetricclouds" => out.volumetric_clouds = parse_bool(v).map(|b| !b),
            "bdisablevolumetricfog" => out.volumetric_fog = parse_bool(v).map(|b| !b),
            "benablefoliageinteraction" => out.foliage_interaction = parse_bool(v),
            "benablefluidinteraction" => out.fluid_interaction = parse_bool(v),
            "sg.texturequality" => out.sg_texture = parse_sg(v),
            "sg.viewdistancequality" => out.sg_view_distance = parse_sg(v),
            "sg.foliagequality" => out.sg_foliage = parse_sg(v),
            "sg.globalilluminationquality" => out.sg_gi = parse_sg(v),
            "sg.shadowquality" => out.sg_shadow = parse_sg(v),
            "sg.reflectionquality" => out.sg_reflection = parse_sg(v),
            "sg.effectsquality" => out.sg_effects = parse_sg(v),
            "sg.postprocessquality" => out.sg_postprocess = parse_sg(v),
            "sg.shadingquality" => out.sg_shading = parse_sg(v),
            "sg.antialiasingquality" => out.sg_aa = parse_sg(v),
            _ => {}
        }
    }
    out
}


/// Full solver options supporting arbitrary user-enabled features and Pareto bias.
#[derive(Clone, Debug, Default)]
pub struct ArkSolveOpts {
    pub mode: ArkBoostMode,
    pub policy: ArkPolicyMode,
    pub upscaler: ArkUpscaler,
    pub fg_mode: ArkFrameGenMode,
    pub lumen_quality: ArkLumenQuality,
    pub keep_all_on: bool,
    pub respect_ingame: bool,
    pub clouds: ArkFeatureToggle,
    pub fog: ArkFeatureToggle,
    pub interactions: ArkFeatureToggle,
    pub quality_bias: ArkQualityBias,
    pub ingame_prefs: Option<ArkIngamePrefs>,
    pub map_hint: Option<String>,
    pub profile: ArkGameplayProfile,
    pub bias_explicit: bool,
    pub scale_step_delta: i32,
    pub physics_override: Option<ArkPhysicsTier>,
    pub async_physics_override: Option<ArkFeatureToggle>,
    pub rt_mode: ArkRtMode,
    pub tsr_turbo: bool,
    pub auto_bandit: bool,
}

/// Closed-loop session telemetry persisted per GPU (`v=2`) to refine future solves automatically.
#[derive(Clone, Debug)]
pub struct ArkSessionCalib {
    pub gpu_name: String,
    pub peak_vram_pct: f32,
    pub spill_events: u32,
    pub min_avail_ram_mb: u64,
    pub log_shader_stalls: u32,
    pub log_gpu_hangs: u32,
    pub avg_fps: f32,
    pub p01_low_fps: f32,
    pub gpu_util_pct: f32,
    pub fps_calib_factor: f32,
}

impl Default for ArkSessionCalib {
    fn default() -> Self {
        Self {
            gpu_name: String::new(),
            peak_vram_pct: 0.0,
            spill_events: 0,
            min_avail_ram_mb: 0,
            log_shader_stalls: 0,
            log_gpu_hangs: 0,
            avg_fps: 0.0,
            p01_low_fps: 0.0,
            gpu_util_pct: 0.0,
            fps_calib_factor: 1.0,
        }
    }
}

/// Optional user override for UE 5.5 Lumen quality/performance tradeoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkLumenQuality {
    #[default]
    Auto,
    Perf,
    Balanced,
    Cinematic,
}

impl ArkLumenQuality {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "perf" | "performance" | "fast" => Self::Perf,
            "balanced" | "bal" | "med" => Self::Balanced,
            "cinematic" | "cine" | "ultra" | "high" => Self::Cinematic,
            _ => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Perf => "Perf",
            Self::Balanced => "Balanced",
            Self::Cinematic => "Cinematic",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::Perf,
            Self::Perf => Self::Balanced,
            Self::Balanced => Self::Cinematic,
            Self::Cinematic => Self::Auto,
        }
    }
}

/// Ray-tracing execution mode for UE 5.5 (`Software-PT`, `Hybrid-Culled Cross-Vendor DXR`, or `Native`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkRtMode {
    #[default]
    Auto,
    SoftwarePt,
    HybridHwRt,
    NativeHwRt,
}

impl ArkRtMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "software-pt" | "sw-pt" | "swpt" | "replace" | "pseudo-pt" => Some(Self::SoftwarePt),
            "hybrid" | "hybrid-hw" | "hybrid-rt" | "dxr-fast" => Some(Self::HybridHwRt),
            "native" | "hw" | "hw-rt" | "full" => Some(Self::NativeHwRt),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::SoftwarePt => "software-pt",
            Self::HybridHwRt => "hybrid-hw",
            Self::NativeHwRt => "native",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::SoftwarePt,
            Self::SoftwarePt => Self::HybridHwRt,
            Self::HybridHwRt => Self::NativeHwRt,
            Self::NativeHwRt => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::SoftwarePt => "Software-PT (HyperLumen)",
            Self::HybridHwRt => "Hybrid-DXR (SurfaceCache)",
            Self::NativeHwRt => "Native DXR HW-RT",
        }
    }
}

/// Parsed UE 5.5 IoStore `.utoc` (`FIoStoreTocHeader`) metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArkUtocHeaderInfo {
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

/// Parses the first 84+ bytes of a UE 5.5 IoStore `.utoc` header without external crates.
pub fn parse_ue5_utoc_header(bytes: &[u8]) -> Option<ArkUtocHeaderInfo> {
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
    Some(ArkUtocHeaderInfo {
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


#[derive(Clone, Debug, Default)]
pub struct ArkLogLoadDiagnostic {
    pub log_found: bool,
    pub mod_load_warnings: Vec<String>,
    pub shader_compile_lines: usize,
    pub gpu_hang_lines: usize,
    pub physics_warn_count: usize,
    pub slowest_hint: String,
}


pub const ASA_STEAM_APP_ID: &str = "2399830";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkRooflineClass {
    BandwidthBound,
    #[default]
    Balanced,
    ComputeBound,
}

impl ArkRooflineClass {
    pub fn label(self) -> &'static str {
        match self {
            ArkRooflineClass::BandwidthBound => "Bandwidth-Bound",
            ArkRooflineClass::Balanced => "Balanced",
            ArkRooflineClass::ComputeBound => "Compute-Bound",
        }
    }
}

/// Classifies Roofline bottleneck from FP32 TFLOPs and memory bandwidth (GB/s).
pub fn classify_ark_roofline(tflops: f32, bw_gbs: f32) -> ArkRooflineClass {
    let tf = tflops.max(0.2);
    let bw = bw_gbs.max(10.0);
    let ridge = (tf * 1000.0) / bw; // FLOP/byte
    if bw >= 450.0 {
        if ridge > 115.0 {
            ArkRooflineClass::BandwidthBound
        } else if ridge < 26.0 {
            ArkRooflineClass::ComputeBound
        } else {
            ArkRooflineClass::Balanced
        }
    } else if ridge > 72.0 || (bw < 32.0 && ridge > 45.0) {
        ArkRooflineClass::BandwidthBound
    } else if ridge < 26.0 {
        ArkRooflineClass::ComputeBound
    } else {
        ArkRooflineClass::Balanced
    }
}

/// Exact 3D Pareto Hypervolume relative to origin `(0, 0, 0)` for `(Clarity, FrameHeadroom, UmaVramMargin)`.
pub fn ark_pareto_hypervolume_3d(pts: &[(f64, f64, f64)]) -> f64 {
    let clean: Vec<(f64, f64, f64)> = pts
        .iter()
        .copied()
        .filter(|p| p.0.is_finite() && p.1.is_finite() && p.2.is_finite())
        .map(|p| (p.0.clamp(0.0, 1.0), p.1.clamp(0.0, 1.0), p.2.clamp(0.0, 1.0)))
        .collect();
    let mut xs: Vec<f64> = clean.iter().map(|p| p.0).filter(|&x| x > 0.0).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
    let mut yz: Vec<(f64, f64)> = Vec::with_capacity(clean.len());
    let mut vol = 0.0;
    let mut prev_x = 0.0;
    for x in xs {
        let dx = x - prev_x;
        prev_x = x;
        if dx <= 0.0 {
            continue;
        }
        yz.clear();
        yz.extend(clean.iter().filter(|p| p.0 >= x).map(|p| (p.1, p.2)));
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


#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum ArkGpuTier {
    #[default]
    Tier0Ultra1Tflop,
    Tier1Budget2Tflop,
    Tier2ApuMid6Gb,
    Tier3UpperMid10Gb,
    Tier4Enthusiast16Gb,
    Tier5Flagship35Tf,
}

impl ArkGpuTier {
    pub fn label(self) -> &'static str {
        match self {
            ArkGpuTier::Tier0Ultra1Tflop => "Tier 0 — 1 TFLOP iGPU / No-dGPU",
            ArkGpuTier::Tier1Budget2Tflop => "Tier 1 — 2 TFLOP APU / Handheld",
            ArkGpuTier::Tier2ApuMid6Gb => "Tier 2 — Strong APU / Mainstream 6 GB",
            ArkGpuTier::Tier3UpperMid10Gb => "Tier 3 — Upper Mid 8–12 GB dGPU",
            ArkGpuTier::Tier4Enthusiast16Gb => "Tier 4 — Enthusiast 16+ GB dGPU",
            ArkGpuTier::Tier5Flagship35Tf => "Tier 5 — Flagship 35+ TFLOP",
        }
    }

    pub fn code(self) -> u32 {
        match self {
            ArkGpuTier::Tier0Ultra1Tflop => 0,
            ArkGpuTier::Tier1Budget2Tflop => 1,
            ArkGpuTier::Tier2ApuMid6Gb => 2,
            ArkGpuTier::Tier3UpperMid10Gb => 3,
            ArkGpuTier::Tier4Enthusiast16Gb => 4,
            ArkGpuTier::Tier5Flagship35Tf => 5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkBoostMode {
    #[default]
    Auto,
    PerceivedEpic1Tflop,
    MaxFps1Tflop,
    BalancedApuMid,
    EpicHighEnd,
    BeyondEpic35Tf,
    Tv4k30Hdr,
}

impl ArkBoostMode {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "1tf-epic" | "1tf_epic" | "perceived-epic" | "perceived_epic" | "1tflop" | "tier0"
            | "igpu-epic" => ArkBoostMode::PerceivedEpic1Tflop,
            "1tf-fps" | "1tf_fps" | "max-fps" | "max_fps" | "survival" | "2tflop" | "tier1"
            | "low" | "eco" => ArkBoostMode::MaxFps1Tflop,
            "balanced" | "bal" | "mid" | "apu" | "tier2" => ArkBoostMode::BalancedApuMid,
            "epic" | "high" | "quality" | "ultra" | "enthusiast" | "tier4" => {
                ArkBoostMode::EpicHighEnd
            }
            "beyond-epic" | "beyond_epic" | "beyond" | "35tf" | "flagship" | "tier5" => {
                ArkBoostMode::BeyondEpic35Tf
            }
            "4k30" | "4k30hdr" | "hdr4k30" | "tv" => ArkBoostMode::Tv4k30Hdr,
            _ => ArkBoostMode::Auto,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            ArkBoostMode::Auto => "auto",
            ArkBoostMode::PerceivedEpic1Tflop => "1tf-epic",
            ArkBoostMode::MaxFps1Tflop => "1tf-fps",
            ArkBoostMode::BalancedApuMid => "balanced",
            ArkBoostMode::EpicHighEnd => "epic",
            ArkBoostMode::BeyondEpic35Tf => "beyond-epic",
            ArkBoostMode::Tv4k30Hdr => "4k30",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ArkBoostMode::Auto => "Auto (Hardware-Matched)",
            ArkBoostMode::PerceivedEpic1Tflop => "1–2TF Perceived-Epic",
            ArkBoostMode::MaxFps1Tflop => "1–2TF Max-FPS Survival",
            ArkBoostMode::BalancedApuMid => "Balanced APU / Mid dGPU",
            ArkBoostMode::EpicHighEnd => "Epic High-End",
            ArkBoostMode::BeyondEpic35Tf => "35+TF Beyond-Epic",
            ArkBoostMode::Tv4k30Hdr => "4K 30 Hz HDR TV",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkPolicyMode {
    /// Universal rendering/scalability/streaming settings safe for BattlEye & official servers.
    #[default]
    MultiplayerSafe,
    /// Single-player / private servers: permits aggressive fog/grass/GI culling CVars.
    SinglePlayerMax,
}

impl ArkPolicyMode {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "sp" | "single" | "singleplayer" | "single-player" | "max" | "offline" => {
                ArkPolicyMode::SinglePlayerMax
            }
            _ => ArkPolicyMode::MultiplayerSafe,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            ArkPolicyMode::MultiplayerSafe => "mp",
            ArkPolicyMode::SinglePlayerMax => "sp",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ArkPolicyMode::MultiplayerSafe => "BattlEye-Safe (MP/Official)",
            ArkPolicyMode::SinglePlayerMax => "Single-Player Max",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkUpscaler {
    #[default]
    Tsr,
    Fsr,
    Xess,
    Dlss,
}

impl ArkUpscaler {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fsr" | "fsr3" => ArkUpscaler::Fsr,
            "xess" => ArkUpscaler::Xess,
            "dlss" => ArkUpscaler::Dlss,
            _ => ArkUpscaler::Tsr,
        }
    }

    pub fn next(self) -> Self {
        match self {
            ArkUpscaler::Tsr => ArkUpscaler::Fsr,
            ArkUpscaler::Fsr => ArkUpscaler::Xess,
            ArkUpscaler::Xess => ArkUpscaler::Dlss,
            ArkUpscaler::Dlss => ArkUpscaler::Tsr,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            ArkUpscaler::Tsr => "tsr",
            ArkUpscaler::Fsr => "fsr",
            ArkUpscaler::Xess => "xess",
            ArkUpscaler::Dlss => "dlss",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ArkUpscaler::Tsr => "TSR (R11G11B10)",
            ArkUpscaler::Fsr => "FSR 3",
            ArkUpscaler::Xess => "XeSS",
            ArkUpscaler::Dlss => "DLSS",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkStorageKind {
    NvmeSsd,
    SataSsd,
    Hdd,
    #[default]
    Unknown,
}

impl ArkStorageKind {
    pub fn label(self) -> &'static str {
        match self {
            ArkStorageKind::NvmeSsd => "NVMe SSD",
            ArkStorageKind::SataSsd => "SATA/Flash SSD",
            ArkStorageKind::Hdd => "HDD (Mechanical)",
            ArkStorageKind::Unknown => "Unknown Storage",
        }
    }

    pub fn recommended_qd(self) -> usize {
        match self {
            ArkStorageKind::NvmeSsd => 12,
            ArkStorageKind::SataSsd => 4,
            ArkStorageKind::Hdd => 1,
            ArkStorageKind::Unknown => 4,
        }
    }
}


#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkPhysicsTier {
    CompactUma,
    #[default]
    BalancedParallel,
    FlagshipHighRate,
}

impl ArkPhysicsTier {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compact" | "compactuma" | "uma" | "low" => Some(ArkPhysicsTier::CompactUma),
            "balanced" | "balancedparallel" | "mid" => Some(ArkPhysicsTier::BalancedParallel),
            "flagship" | "flagshiphighrate" | "high" | "ultra" => Some(ArkPhysicsTier::FlagshipHighRate),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ArkPhysicsTier::CompactUma => "Compact UMA",
            ArkPhysicsTier::BalancedParallel => "Balanced Parallel",
            ArkPhysicsTier::FlagshipHighRate => "Flagship High-Rate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkOptiFlowBackend {
    #[default]
    Off,
    DualGpuOffloadSm5,
    NvidiaOfaSilicon,
    InEngineFsr3Fg,
    SingleGpuSm5,
}

impl ArkOptiFlowBackend {
    pub fn label(self) -> &'static str {
        match self {
            ArkOptiFlowBackend::Off => "Off (Native Cadence)",
            ArkOptiFlowBackend::DualGpuOffloadSm5 => "Dual-GPU iGPU Offload (SM5.0 S^3)",
            ArkOptiFlowBackend::NvidiaOfaSilicon => "NVIDIA OFA Silicon (nvofapi64)",
            ArkOptiFlowBackend::InEngineFsr3Fg => "In-Engine FSR3/DLSS Frame Gen",
            ArkOptiFlowBackend::SingleGpuSm5 => "Single-GPU SM5.0 S^3 Optical Flow",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArkFrameGenMode {
    #[default]
    Auto,
    Off,
    External2x,
    InEngineFg,
}

impl ArkFrameGenMode {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" | "1x" => ArkFrameGenMode::Off,
            "2x" | "ext" | "external" | "optiflow" | "sm5" => ArkFrameGenMode::External2x,
            "engine" | "fsr3" | "dlssg" | "in-engine" | "inengine" => ArkFrameGenMode::InEngineFg,
            _ => ArkFrameGenMode::Auto,
        }
    }

    pub fn next(self) -> Self {
        match self {
            ArkFrameGenMode::Auto => ArkFrameGenMode::External2x,
            ArkFrameGenMode::External2x => ArkFrameGenMode::InEngineFg,
            ArkFrameGenMode::InEngineFg => ArkFrameGenMode::Off,
            ArkFrameGenMode::Off => ArkFrameGenMode::Auto,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            ArkFrameGenMode::Auto => "auto",
            ArkFrameGenMode::Off => "off",
            ArkFrameGenMode::External2x => "2x",
            ArkFrameGenMode::InEngineFg => "engine",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ArkFrameGenMode::Auto => "Auto",
            ArkFrameGenMode::Off => "Off",
            ArkFrameGenMode::External2x => "OptiFlow 2x",
            ArkFrameGenMode::InEngineFg => "Engine FG",
        }
    }
}


#[derive(Clone, Debug, Default)]
pub struct ArkHostAudit {
    pub gpu_name: String,
    pub gpu_vendor: GpuVendor,
    pub vram_mb: u64,
    pub shared_ram_mb: u64,
    pub is_integrated: bool,
    pub est_tflops: f32,
    pub measured_tflops: Option<f32>,
    pub measured_bw_gbs: Option<f32>,
    pub thermal_throttle_ratio: Option<f32>,
    pub roofline_class: ArkRooflineClass,
    pub live_vram_budget_mb: u64,
    pub live_vram_usage_mb: u64,
    pub rebar_warning: bool,
    pub all_gpus: Vec<WbGpuAdapterInfo>,
    pub selected_gpu_idx: u32,
    pub secondary_gpu_idx: Option<u32>,
    pub secondary_gpu_name: Option<String>,
    pub nvof_silicon_available: bool,
    pub all_displays: Vec<WbDisplayOutputInfo>,
    pub selected_display_idx: u32,
    pub tier: ArkGpuTier,
    pub async_compute_safe: bool,
    pub display_w: u32,
    pub display_h: u32,
    pub display_hz: f64,
    pub hdr10_active: bool,
    pub ram_mb: u64,
    pub pagefile_risk: bool,
    pub logical_cores: u32,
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
    pub shader_cache_dirs: Vec<PathBuf>,
    pub storage_kind: ArkStorageKind,
    pub storage_free_gb: f64,
    pub storage_qd: usize,
    pub measured_disk_seq_mb_s: Option<f64>,
    pub measured_disk_rand_mb_s: Option<f64>,
    pub measured_io_buf_kb: Option<u32>,
    pub session_calib: Option<ArkSessionCalib>,
    pub utoc_block_kb: u32,
    pub utoc_compressed_count: usize,
    pub curseforge_mod_count: usize,
    pub curseforge_mods_gb: f64,
    pub active_save_mb: f64,
    pub saved_cache_mb: f64,
}

#[derive(Clone, Debug)]
pub struct ArkBoostPlan {
    pub mode: ArkBoostMode,
    pub policy: ArkPolicyMode,
    pub upscaler: ArkUpscaler,
    pub frame_gen_mode: ArkFrameGenMode,
    pub optiflow_backend: ArkOptiFlowBackend,
    pub optiflow_multiplier: u32,
    pub presented_fps_target: u32,
    pub optiflow_adapter_idx: u32,
    pub optiflow_adapter_name: String,
    pub effective_tier: ArkGpuTier,
    pub vendor: GpuVendor,
    pub disp_w: u32,
    pub disp_h: u32,
    pub display_hz: f64,
    pub hdr10_mode: bool,
    pub is_uma: bool,
    pub async_compute: bool,
    pub use_reflex: bool,
    pub reflex_boost: bool,
    pub one_frame_thread_lag: bool,
    pub use_vsync: bool,
    pub tonemap_sharpen: f32,
    pub zero_gpu_companion: bool,
    pub scale_pct: u32,
    pub dyn_res_op_mode: u32,
    pub dyn_res_min_pct: u32,
    pub dyn_res_max_pct: u32,
    pub dyn_res_budget_ms: f32,
    pub keep_all_on: bool,
    pub respect_ingame: bool,
    pub quality_bias: ArkQualityBias,
    pub gameplay_profile: ArkGameplayProfile,
    pub cpu_bound_reinvested: bool,
    pub map_biome: ArkMapBiome,
    pub desktop_vram_reserved_mb: u64,
    pub mod_vram_reserved_mb: u64,
    pub fps_cap: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub mip_lod_bias: f32,
    pub view_mip_bias_offset: f32,
    pub tsr_history_pct: u32,
    pub tsr_r11g11b10: bool,
    pub tsr_sample_count: u32,
    pub tsr_rejection_samples: u32,
    pub tsr_flicker_period: u32,
    pub tsr_flicker_max_luma: f32,
    // ASA-specific volumetric, Lumen, VSM & foliage tuning
    pub volumetric_clouds: bool,
    pub cloud_ray_steps: u32,
    pub cloud_shadow_map: bool,
    pub cloud_rt_mode: u32,
    pub cloud_empty_space_step: f32,
    pub cloud_refl_ray_steps: u32,
    pub cloud_shadow_res: u32,
    pub cloud_sky_ao: bool,
    pub volumetric_fog: bool,
    pub fog_grid_px: u32,
    pub fog_grid_z: u32,
    pub fog_conservative_depth: bool,
    pub fog_inject_sep_lights: bool,
    pub fog_jitter: bool,
    pub lumen_gi_method: u32, // 0 = None (SP only), 1 = Lumen Software
    pub lumen_probe_ds: u32,
    pub lumen_radiance_probe_res: u32,
    pub lumen_trace_budget: u32,
    pub lumen_atlas_px: u32,
    pub lumen_card_refresh: f32,
    pub lumen_refl_ds: u32,
    pub lumen_refl_max_rough: f32,
    pub lumen_probe_accum: u32,
    pub lumen_refl_accum: u32,
    pub lumen_direct_lighting_update: u32,
    pub lumen_radiosity_update: u32,
    // HyperPath runtime-safe UE 5.5 Lumen ray-reuse, SRAO & analytic AO controls
    pub lumen_quality: ArkLumenQuality,
    pub lumen_jitter_width: f32,
    pub lumen_temporal_dist_thresh: f32,
    pub lumen_foliage_backface: bool,
    pub lumen_refl_screen_steps: u32,
    pub lumen_surface_min_hits: u32,
    pub lumen_diffuse_ssao: bool,
    pub lumen_srao_bent_normal: bool,
    pub lumen_srao_downsample: u32,
    pub lumen_srao_temporal: bool,
    pub lumen_srao_foliage_strength: f32,
    pub lumen_srao_max_multibounce_albedo: f32,
    pub lumen_refl_foliage_max_rough: f32,
    pub lumen_rough_spec_max_rough: f32,
    pub lumen_refl_smooth_bias: f32,
    pub lumen_refl_bilateral_filter: bool,
    pub lumen_stochastic_interp: bool,
    pub lumen_radiosity_probe_spacing: u32,
    pub lumen_global_sdf_res: u32,
    pub lumen_translucency_grid_px: u32,
    // Deep UE 5.5 Lumen ray, Mesh SDF, Heightfield, Radiance Cache & Translucency controls
    pub lumen_trace_oct_res: u32,
    pub lumen_adaptive_probe_frac: f32,
    pub lumen_irradiance_format: u32,
    pub lumen_trace_mesh_sdfs: bool,
    pub lumen_mesh_sdf_dist_cm: f32,
    pub lumen_heightfield_steps: u32,
    pub lumen_card_max_res: u32,
    pub lumen_rad_cache_grid_res: u32,
    pub lumen_rad_cache_keep_frames: u32,
    pub lumen_trans_front_layer: bool,
    pub lumen_trans_grid_z: u32,
    pub lumen_trans_trace_from_vol: bool,
    pub lumen_refl_temporal_dist_thresh: f32,
    pub vsm_physical_pages: u32,
    pub vsm_lod_bias_local: f32,
    pub vsm_lod_bias_dir: f32,
    pub vsm_smrt_rays: u32,
    pub vsm_samples_local: u32,
    pub vsm_wpo_disable_lod_bias: u32,
    pub vsm_use_receiver_mask: bool,
    pub vsm_one_pass_proj: bool,
    pub vsm_smrt_adaptive: bool,
    pub vsm_smrt_dither_scale: f32,
    pub vsm_invalidate_use_hzb: bool,
    pub gtao_downsample: u32,
    pub sss_half_res: bool,
    pub water_single_layer_refl: bool,
    pub water_depth_prepass: bool,
    pub view_distance_scale: f32,
    pub foliage_wpo_disable_dist: u32,
    pub foliage_lod_scale: f32,
    pub foliage_interaction: bool,
    pub foliage_interact_dist: f32,
    pub foliage_interact_dist_limit: f32,
    pub foliage_interact_qty_limit: f32,
    pub fluid_interaction: bool,
    pub skeletal_mesh_lod_bias: u32,
    pub hlod_distance_scale: f32,
    pub bloom_quality: u32,
    pub translucency_vol_dim: u32,
    // Single-player-only aggressive visibility CVars
    pub sp_disable_base_fog: bool,
    pub sp_grass_density_scale: f32,
    pub sp_grass_size_scale: f32,
    // Nanite & streaming pools
    pub nanite_max_px_per_edge: f32,
    pub nanite_pool_mb: u32,
    pub nanite_tessellation: bool,
    pub vrs_contrast_adaptive: bool,
    pub streaming_pool_mb: u32,
    pub streaming_temp_mb: u32,
    pub streaming_frames_update: u32,
    pub fast_load: bool,
    pub stream_async_time_limit_ms: f32,
    pub stream_priority_extra_ms: f32,
    pub stream_actors_update_ms: f32,
    pub stream_unreg_comp_ms: f32,
    pub d3d12_max_frame_latency: u32,
    pub auto_bandit_delta: i32,
    pub bandit_updates: u64,
    pub bandit_arm_idx: usize,
    pub bandit_lumen_shift: i8,
    pub vt_pool_scale: f32,
    pub vt_max_uploads: u32,
    pub max_anisotropy: u32,
    // Epic-preserving GameUserSettings [ScalabilityGroups] (0=Low,1=Med,2=High,3=Epic)
    pub sg_texture: u32,
    pub sg_view_distance: u32,
    pub sg_foliage: u32,
    pub sg_gi: u32,
    pub sg_shadow: u32,
    pub sg_reflection: u32,
    pub sg_effects: u32,
    pub sg_postprocess: u32,
    pub sg_shading: u32,
    pub sg_aa: u32,
    // UE 5.5 Chaos Physics & Harmonic Frame-Gen Substep Synchronization
    pub physics_tier: ArkPhysicsTier,
    pub chaos_async_physics: bool,
    pub phys_harmonic_hz: u32,
    pub phys_substeps: u32,
    pub phys_max_substep_dt: f32,
    pub phys_max_delta_time: f32,
    pub chaos_solver_iterations: u32,
    pub chaos_pushout_iterations: u32,
    pub chaos_projection_iterations: u32,
    pub chaos_use_manifolds: bool,
    pub chaos_sleep_enabled: bool,
    pub chaos_parallel_anim_blend: bool,
    pub chaos_cloth_parallel: bool,
    pub chaos_cloth_enabled: bool,
    pub chaos_cloth_min_batch: u32,
    pub chaos_cloth_substeps: u32,
    pub chaos_cloth_iters: u32,
    pub chaos_rban_enabled: bool,
    pub chaos_rban_substeps: u32,
    pub chaos_aabb_slice_sec: f32,
    pub chaos_constraint_pool_warm: u32,
    pub chaos_min_parallel_task_size: u32,
    pub chaos_debris_budget: u32,
    pub chaos_worker_threads: u32,
    pub phys_offload_backend: &'static str,
    // UE 5.5 Data-Efficiency, Amortized Streaming & Storage Pacing
    pub storage_kind: ArkStorageKind,
    pub storage_qd: usize,
    pub stream_amortize_copy: bool,
    pub stream_max_tex_per_frame: u32,
    pub stream_static_comp_per_frame: u32,
    pub nanite_bw_limit_mb_s: f32,
    pub vt_max_tiles_per_frame: u32,
    pub vt_feedback_factor: u32,
    pub lumen_mesh_cards_min_size: u32,
    pub sky_aerial_fast_opaque: bool,
    pub mesh_draw_dynamic_instancing: bool,
    // UE 5.5 GC Clustering, Occluded-Mip VRAM, RT Pool, Audio & Network Replication
    pub gc_clustering: bool,
    pub stream_hidden_prim_scale: f32,
    pub rt_pool_min_mb: u32,
    pub audio_max_channels: u32,
    pub net_max_client_rate: u32,
    // UE 5.5 Fast-Loading IoDispatcher, Level Streaming & PSO Precaching
    pub io_disp_buffer_mb: u32,
    pub io_disp_cache_mb: u32,
    pub io_disp_buffer_kb: u32,
    pub io_disp_decomp_workers: u32,
    pub io_disp_sort_by_offset: bool,
    pub level_stream_reg_granularity: u32,
    pub level_stream_unreg_granularity: u32,
    pub pso_precache_proxy_delay: u32,
    pub io_disp_decomp_on_starvation: bool,
    pub fast_load_priority_only: bool,
    pub pso_keep_in_memory: bool,
    pub pso_keep_graphics_max: u32,
    pub pso_keep_compute_max: u32,
    pub force_gc_after_stream_out: bool,
    pub cont_inc_gc_pending_purge: bool,
    // v2.10.0 Untapped safe UE 5.5 runtime CVar fields
    pub rt_pool_multi_alias: bool,
    pub nanite_vsm_invalidate_lod: bool,
    pub parallel_prepass_post: bool,
    pub lazy_load_shaders: bool,
    pub lumen_hzb_fullres_depth: bool,
    pub lumen_fast_update_amount: f32,
    pub lumen_far_field: bool,
    pub lumen_card_texel_density: u32,
    pub water_refract_ds: u32,
    pub water_vsm_filter: bool,
    pub sky_sample_max: u32,
    pub sky_aerial_lut_w: u32,
    pub cloud_sample_min: u32,
    pub cloud_dist_max: f32,
    pub vsm_max_light_age: u32,
    pub shadow_radius_thresh: f32,
    pub light_max_draw_dist: f32,
    pub tsr_exposure_offset: f32,
    // v2.11.0 Zero-loss RDG / D3D12 / HW RT / Tiled Water / Spike-Guard / Upscaler fields
    pub rdg_cull_merge_parallel: bool,
    pub d3d12_cmd_batch_discard: bool,
    pub nanite_stream_async: bool,
    pub lumen_hw_raytracing: bool,
    pub lumen_refl_ssr_reconstruct: bool,
    pub lumen_refl_ssr_rough_scale: f32,
    pub lumen_card_capture_factor: f32,
    pub lumen_rad_cache_extent_cm: u32,
    pub water_tiled_composite: bool,
    pub cloud_shadow_spatial_filter: bool,
    pub cloud_hq_aerial: bool,
    pub vsm_max_ray_angle_deg: f32,
    pub vsm_max_pages_evict: u32,
    pub landscape_lod_dist_scale: f32,
    pub foliage_min_screen_size: f32,
    pub grass_max_async_tasks: u32,
    pub niagara_max_gpu_spawn: u32,
    pub tsr_separate_translucency: bool,
    pub upscale_quality_level: u32,
    // v2.12.0 Anti-stutter, moving-shadow VSM, HW RT lighting, SSS/TSR/Niagara & residency fields
    pub skylight_capture_timeslice: bool,
    pub wp_block_on_slow_streaming: bool,
    pub stream_overlap_asset_level: bool,
    pub d3d12_residency_budget_mgmt: bool,
    pub vsm_lod_bias_dir_moving: f32,
    pub vsm_lod_bias_local_moving: f32,
    pub vsm_mark_coarse_pages: bool,
    pub hw_rt_lighting_mode: u32,
    pub hw_rt_max_iterations: u32,
    pub hw_rt_pullback_bias: f32,
    pub rt_mode: ArkRtMode,
    pub software_pt_active: bool,
    pub tsr_turbo: bool,
    pub tsr_update_quality: u32,
    pub tsr_rejection_aa_quality: u32,
    pub tsr_tile_overscan: u32,
    pub tsr_velocity_clamp_samples: u32,
    pub hw_rt_skip_backface: bool,
    pub hw_rt_far_field: bool,
    pub hw_rt_sw_gather_hybrid: bool,
    pub hw_rt_translucent_refract: bool,
    pub vrs_conservative: bool,
    pub sss_checkerboard: bool,
    pub gtao_thickness_blend: f32,
    pub tsr_velocity_hole_filling: bool,
    pub occlusion_parallel_prim_fetch: bool,
    pub mesh_draw_use_cached: bool,
    pub bloom_async_compute: bool,
    pub sky_transmittance_small_fmt: bool,
    pub cloud_sky_ao_filter: bool,
    pub niagara_force_auto_pooling: bool,
    pub niagara_concurrent_emitter_budget: f32,
    pub niagara_global_sdf_trace: bool,
    pub decal_fade_screen_size_mult: f32,
    // Solver metrics
    pub maxsat_ok: bool,
    pub pareto_frontier_size: usize,
    pub est_cpu_fps_cap: f32,
    pub cpu_bound_likely: bool,
    pub calib_applied: bool,
    pub hv_boost: f64,
    pub hv_stock: f64,
    pub hv_gain_pct: f64,
    pub est_vram_mb: u64,
    pub est_base_fps: f32,
    pub est_stock_fps: f32,
    pub est_stock_vram_mb: u64,
    pub usable_vram_mb: u64,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct ArkRooflineBench {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub tflops_median: f32,
    pub bw_gbs_median: f32,
    pub throttle_ratio: f32,
    pub roofline_class: ArkRooflineClass,
    pub elapsed_ms: f64,
    pub ok: bool,
    pub cache_path: String,
    pub note: String,
}

impl Default for ArkRooflineBench {
    fn default() -> Self {
        Self {
            adapter_index: 0,
            adapter_name: String::new(),
            tflops_median: 0.0,
            bw_gbs_median: 0.0,
            throttle_ratio: 1.0,
            roofline_class: ArkRooflineClass::default(),
            elapsed_ms: 0.0,
            ok: false,
            cache_path: String::new(),
            note: String::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ArkDoctorCheck {
    pub id: &'static str,
    pub status: &'static str,
    pub detail: String,
}


/// Estimates FP32 peak TFLOPs from DXGI adapter description (2015–2026 GPUs) with VRAM/UMA fallback.
pub fn estimate_ark_gpu_tflops(
    adapter_name: &str,
    vendor: GpuVendor,
    vram_mb: u64,
    shared_ram_mb: u64,
    is_integrated: bool,
) -> f32 {
    let n = adapter_name.to_ascii_lowercase();
    let is_mobile = n.contains("laptop") || n.contains("max-q") || n.contains("mobile");
    let nv_table: &[(&str, f32)] = &[
        // NVIDIA Laptop entries BEFORE desktop substrings
        ("5090 laptop", 46.0), ("5080 laptop", 36.0), ("5070 ti laptop", 28.0), ("5070 laptop", 19.0),
        ("5060 laptop", 12.8), ("4090 laptop", 40.0), ("4080 laptop", 34.0), ("4070 laptop", 15.6),
        ("4060 laptop", 11.6), ("4050 laptop", 9.0), ("3080 ti laptop", 23.0), ("3080 laptop", 19.0),
        ("3070 ti laptop", 18.0), ("3070 laptop", 16.0), ("3060 laptop", 10.9), ("3050 6gb laptop", 6.8), ("3050 laptop", 5.5),
        // NVIDIA Desktop / Workstation / TITAN / MX
        ("rtx pro 6000", 125.0), ("rtx pro 5000", 70.0), ("rtx pro 4500", 50.0), ("rtx pro 4000", 36.0),
        ("rtx 6000 ada", 91.1), ("rtx 5000 ada", 65.3), ("rtx 4500 ada", 39.6), ("rtx 4000 sff ada", 19.2), ("rtx 4000 ada", 26.7),
        ("rtx 2000 ada", 12.0),
        ("rtx a6000", 38.7), ("rtx a5500", 34.1), ("rtx a5000", 27.8), ("rtx a4500", 23.7),
        ("rtx a4000", 19.2), ("rtx a3000", 11.0), ("rtx a2000", 8.0), ("rtx a1000", 6.7),
        ("quadro rtx 8000", 16.3), ("quadro rtx 6000", 16.3), ("quadro rtx 5000", 11.2), ("quadro rtx 4000", 7.1),
        ("titan rtx", 16.3), ("titan v", 14.9), ("gv100", 14.8), ("titan xp", 12.1), ("titan x", 10.9),
        ("5090", 104.0), ("5080", 56.0), ("5070 ti", 44.0), ("5070", 31.0),
        ("5060 ti", 23.7), ("5060", 19.2), ("5050 laptop", 12.0), ("5050", 13.0),
        ("4090", 82.6), ("4080 super", 52.2), ("4080", 48.7), ("4070 ti super", 44.1),
        ("4070 ti", 40.1), ("4070 super", 35.5), ("4070", 29.1),
        ("4060 ti", 22.1), ("4060", 15.1), ("4050", 9.0),
        ("3090 ti", 40.0), ("3090", 35.6), ("3080 ti", 34.1), ("3080", 29.8),
        ("3070 ti", 21.7), ("3070", 20.3), ("3060 ti", 16.2), ("3060", 12.7),
        ("3050 ti", 5.3), ("3050", 9.1),
        ("2050 laptop", 5.5), ("rtx 2050", 5.5),
        ("2080 max-q", 7.5), ("2070 max-q", 5.8), ("2060 max-q", 5.2),
        ("2080 super", 11.2), ("2080 ti", 13.4), ("2080", 10.1),
        ("2070 super", 9.1), ("2070", 7.5),
        ("2060 super", 7.2), ("2060", 6.5),
        ("1660 ti", 5.4), ("1660 super", 5.0), ("1660", 5.0), ("1650 super", 4.4), ("1650 ti", 2.6), ("1650", 3.0),
        ("1080 ti", 11.3), ("1080", 8.9), ("1070 ti", 8.2), ("1070", 6.5),
        ("1060", 4.4), ("1050 ti", 2.1), ("1050", 1.8), ("1030", 1.1),
        ("mx570", 3.4), ("mx550", 2.4), ("mx450", 2.1), ("mx350", 1.5), ("mx330", 1.1),
        ("mx250", 1.2), ("mx150", 1.1),
        ("gtx 980 ti", 6.1), ("gtx 980m", 3.2), ("gtx 980", 4.9), ("gtx 970m", 2.3), ("gtx 970", 3.9),
        ("gtx 960m", 1.4), ("gtx 960", 2.3), ("gtx 950", 1.6), ("940mx", 0.9),
        ("gtx 880m", 2.9), ("gtx 870m", 2.6), ("gtx 860m", 1.3),
        ("gtx 780 ti", 5.0), ("gtx 780", 3.9), ("gtx 770", 3.2), ("gtx 750 ti", 1.3),
        ("gtx 680m", 2.2), ("gtx 680", 3.1), ("gtx 670", 2.5),
    ];
    let amd_table: &[(&str, f32)] = &[
        // AMD RDNA 1-4 / Discrete Vega / Mobile / Strix Halo / Handheld / APU
        ("rx vega 64", 12.7), ("vega 64", 12.7), ("rx vega 56", 10.5), ("vega 56", 10.5),
        ("w7900", 61.0), ("w7800", 45.0), ("w7700", 28.0), ("w7600", 20.0), ("w7500", 12.0),
        ("w6800", 17.8), ("w6600", 10.4),
        ("radeon vii", 13.8), ("7900m", 32.0), ("7700s", 22.0), ("7600m", 16.0), ("7600s", 16.0),
        ("6800m", 13.5), ("rx 6850m", 14.4), ("6700m", 10.6), ("6600m", 8.5), ("rx 6550m", 5.8), ("5700m", 7.9), ("5600m", 6.4), ("5500m", 4.6),
        ("9070 xt", 48.0), ("9070 gre", 34.0), ("9070", 36.0), ("9060 xt", 25.6), ("9060", 20.0),
        ("7900 xtx", 61.4), ("7900 xt", 51.5), ("7900 gre", 46.0), ("7800 xt", 37.3),
        ("7700 xt", 26.0), ("7600 xt", 22.6), ("7600", 21.7),
        ("6950 xt", 23.6), ("6900 xt", 23.0), ("6800 xt", 20.7), ("6800", 16.2),
        ("6750 xt", 13.3), ("6700 xt", 13.2), ("6700", 11.4), ("6650 xt", 10.8), ("6600 xt", 10.6),
        ("6600", 8.9), ("6500 xt", 5.8), ("6400", 3.6),
        ("5700 xt", 9.8), ("5700", 8.0), ("5600 xt", 7.2), ("rx 5600", 7.2), ("5600", 7.2),
        ("5500 xt", 5.2), ("rx 5500", 5.2), ("5500", 5.2),
        ("rx 590", 7.1), ("rx 580", 6.2), ("rx 570", 5.1), ("rx 560", 2.6), ("rx 550", 1.2),
        ("8060s", 14.0), ("8050s", 10.8), ("8040s", 6.5), ("8030s", 5.2), ("8020s", 4.0),
        ("z1 extreme", 4.3), ("z2 extreme", 4.8), ("z2 go", 3.6), ("ryzen z1", 1.4),
        ("890m", 5.2), ("880m", 4.1), ("860m", 2.9), ("840m", 1.5), ("820m", 1.2), ("780m", 4.1), ("760m", 2.8), ("740m", 1.4),
        ("680m", 3.4), ("660m", 1.5), ("610m", 0.6),
        ("van gogh", 1.6), ("custom gpu 0405", 1.6), ("custom gpu 0932", 1.6),
        ("vega 11", 1.8), ("vega 10", 1.6), ("vega 8", 1.4), ("vega 7", 1.5), ("vega 6", 1.2),
        ("vega 3", 0.5), ("radeon(tm) vega", 1.3), ("radeon(tm) graphics", 1.3), ("amd radeon graphics", 1.3),
    ];
    let intel_table: &[(&str, f32)] = &[
        // Intel Arc / Battlemage / Lunar Lake / Panther Lake / Iris Xe / UHD
        ("b580", 13.5), ("b570", 10.8), ("b390", 5.4), ("b380", 4.9), ("b370", 4.4), ("b350", 3.4),
        ("a770m", 16.9), ("a770", 19.7), ("a750", 17.2), ("a730m", 12.6), ("a580", 12.2),
        ("a550m", 8.2), ("a380", 4.2), ("a370m", 4.2), ("a310", 3.1),
        ("140v", 4.0), ("130v", 3.2), ("120v", 2.8), ("140t", 4.4), ("130t", 3.4), ("120t", 2.8),
        ("arc graphics", 4.3), ("arc(tm) graphics", 4.3),
        ("iris(r) xe", 1.9), ("iris xe", 1.9), ("iris(r) plus", 1.1), ("iris plus", 1.1),
        ("uhd graphics 770", 0.8), ("uhd 770", 0.8),
        ("uhd graphics 750", 0.8), ("uhd 750", 0.8),
        ("uhd graphics 730", 0.6), ("uhd 730", 0.6),
        ("uhd graphics 630", 0.45), ("uhd 630", 0.45), ("uhd", 0.55),
        ("hd graphics", 0.45),
        ("intel(r) graphics", 1.2), ("intel graphics", 1.2),
    ];
    let other_table: &[(&str, f32)] = &[
        ("adreno x2", 5.5), ("adreno x1-85", 3.8), ("adreno x1-45", 1.7), ("adreno", 2.2),
        ("warp", 0.4), ("basic render", 0.4),
    ];
    let scan_table = |tbl: &[(&str, f32)], nv_mob: bool| -> Option<f32> {
        for &(pat, tf) in tbl {
            if n.contains(pat) {
                if nv_mob && is_mobile && !pat.contains("laptop") && !pat.contains("max-q") {
                    if pat == "3050" { return Some(5.5); }
                    if pat == "2080" { return Some(7.5); }
                    if pat == "2070" { return Some(5.8); }
                    if pat == "2060" { return Some(5.2); }
                }
                return Some(tf);
            }
        }
        None
    };
    let matched = match vendor {
        GpuVendor::Nvidia => scan_table(nv_table, true),
        GpuVendor::Amd => scan_table(amd_table, false),
        GpuVendor::Intel => scan_table(intel_table, false),
        GpuVendor::Other => scan_table(amd_table, false)
            .or_else(|| scan_table(intel_table, false))
            .or_else(|| scan_table(nv_table, false))
            .or_else(|| scan_table(other_table, false)),
    };
    if let Some(tf) = matched {
        return tf;
    }
    if vendor != GpuVendor::Other {
        if let Some(tf) = scan_table(other_table, false) {
            return tf;
        }
    }
    if is_integrated || vram_mb <= 1024 {
        if shared_ram_mb >= 12_000 { 1.6 } else { 1.0 }
    } else if vendor == GpuVendor::Nvidia {
        (vram_mb as f32 / 1024.0 * 2.1).clamp(1.5, 45.0)
    } else {
        (vram_mb as f32 / 1024.0 * 1.6).clamp(1.2, 40.0)
    }
}

pub(crate) fn estimate_ark_gpu_bw_gbs(eff_tflops: f32, vram_mb: u64, is_uma: bool) -> f32 {
    if is_uma {
        if eff_tflops >= 6.0 {
            220.0 // Strix Halo / 8060S / 8050S class LPDDR5X-8000
        } else if eff_tflops >= 2.8 {
            96.0 // RDNA2/3/3.5 (680M/780M/880M/890M) & Core Ultra Arc 140V/140T
        } else if eff_tflops >= 1.3 {
            54.0 // Iris Xe / Vega 7-11 / Van Gogh
        } else {
            34.0 // Entry single-channel DDR4 / UHD
        }
    } else if eff_tflops >= 35.0 {
        (vram_mb as f32 / 1024.0 * 44.0).clamp(480.0, 1_800.0)
    } else {
        (vram_mb as f32 / 1024.0 * 32.0).clamp(48.0, 960.0)
    }
}

pub fn classify_ark_gpu_tier(
    tflops: f32,
    vram_mb: u64,
    shared_ram_mb: u64,
    is_integrated: bool,
) -> ArkGpuTier {
    let tflops = if tflops.is_finite() { tflops.max(0.0) } else { 0.5 };
    let eff_mem_mb = if is_integrated || vram_mb <= 1024 {
        ((shared_ram_mb * 3) / 4).max(vram_mb)
    } else {
        vram_mb
    };
    if tflops < 1.35 || (is_integrated && tflops < 1.6 && shared_ram_mb < 8_192) {
        ArkGpuTier::Tier0Ultra1Tflop
    } else if tflops < 3.6 || (is_integrated && vram_mb < 4_096 && tflops < 3.8) {
        ArkGpuTier::Tier1Budget2Tflop
    } else if tflops < 10.5 || eff_mem_mb < 7_000 {
        ArkGpuTier::Tier2ApuMid6Gb
    } else if tflops < 24.0 || eff_mem_mb < 14_000 {
        if tflops >= 35.0 && vram_mb >= 11_500 && !is_integrated {
            ArkGpuTier::Tier5Flagship35Tf
        } else {
            ArkGpuTier::Tier3UpperMid10Gb
        }
    } else if tflops >= 35.0 && !is_integrated {
        ArkGpuTier::Tier5Flagship35Tf
    } else {
        ArkGpuTier::Tier4Enthusiast16Gb
    }
}

pub(crate) fn is_legacy_geforce_mx(n: &str) -> bool {
    const MX_PATS: &[&str] = &[
        "geforce mx", "mx150", "mx230", "mx250", "mx330", "mx350",
        "mx450", "mx550", "mx570", "940mx", "930mx", "920mx",
    ];
    MX_PATS.iter().any(|p| n.contains(p))
}

pub fn supports_safe_async_compute(name: &str, vendor: GpuVendor, tier: ArkGpuTier) -> bool {
    let n = name.to_ascii_lowercase();
    if tier <= ArkGpuTier::Tier1Budget2Tflop {
        return false; // iGPUs & 1–2 TFLOP APUs stall on async compute queue switching
    }
    if n.contains("uhd") || n.contains("hd graphics") || n.contains("iris") || n.contains("warp") {
        return false;
    }
    match vendor {
        GpuVendor::Nvidia => !(n.contains("gtx 6")
            || n.contains("gtx 7")
            || n.contains("gtx 8")
            || n.contains("gtx 9")
            || n.contains("gtx 10")
            || n.contains("1050")
            || n.contains("1060")
            || n.contains("1070")
            || n.contains("1080")
            || n.contains("1030")
            || n.contains("gt 1030")
            || n.contains("titan x")
            || n.contains("quadro p")
            || n.contains("quadro m")
            || is_legacy_geforce_mx(&n)),
        GpuVendor::Amd => {
            let is_rdna1_5k = n.contains("5500") || n.contains("5600") || n.contains("5700");
            let is_polaris_5xx = !is_rdna1_5k && (n.contains("rx 550") || n.contains("rx 560") || n.contains("rx 570"));
            !(n.contains("rx 460") || n.contains("rx 470") || n.contains("rx 480")
                || is_polaris_5xx
                || n.contains("rx 580") || n.contains("rx 590") || n.contains("vega")
                || n.contains("radeon(tm) graphics") || n.contains("amd radeon graphics"))
        }
        GpuVendor::Intel => n.contains("arc") || n.contains("b580") || n.contains("b570")
            || n.contains("b390") || n.contains("b380")
            || n.contains("140v") || n.contains("130v") || n.contains("140t") || n.contains("130t"),
        GpuVendor::Other => false,
    }
}

/// Returns `true` for GPUs with hardware NVIDIA Tensor Cores supporting DLSS.
pub fn supports_dlss(name: &str, vendor: GpuVendor) -> bool {
    vendor == GpuVendor::Nvidia && name.to_ascii_lowercase().contains("rtx")
}

/// Returns `true` for GPUs with hardware DirectX 12 Variable Rate Shading Tier 2 support:
/// NVIDIA RTX / GTX 16, AMD RDNA2–4 discrete & APU, and Intel Arc / Lunar Lake.
/// Rejects Intel Iris Xe (VRS Tier 1 only) / UHD / HD / Iris Plus, GTX 9/10 / legacy GeForce MX,
/// AMD Vega / RX 500–5700, and WARP.
pub fn supports_vrs_tier2(name: &str, vendor: GpuVendor) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("warp")
        || n.contains("basic render")
        || n.contains("uhd")
        || n.contains("hd graphics")
        || n.contains("iris plus")
        || n.contains("gtx 9")
        || n.contains("gtx 10")
        || is_legacy_geforce_mx(&n)
        || n.contains("vega")
        || n.contains("rx 550")
        || n.contains("rx 560")
        || n.contains("rx 570")
        || n.contains("rx 580")
        || n.contains("rx 590")
        || n.contains("radeon(tm) graphics")
        || n.contains("amd radeon graphics")
    {
        return false;
    }
    match vendor {
        GpuVendor::Nvidia => {
            n.contains("rtx") || n.contains("gtx 16") || n.contains("1660") || n.contains("1650")
        }
        GpuVendor::Amd => {
            if n.contains("5500") || n.contains("5600") || n.contains("5700") {
                return false;
            }
            n.contains("rx 6")
                || n.contains("rx 7")
                || n.contains("rx 9")
                || n.contains("6400")
                || n.contains("6500")
                || n.contains("6600")
                || n.contains("6650")
                || n.contains("6700")
                || n.contains("6750")
                || n.contains("6800")
                || n.contains("6900")
                || n.contains("6950")
                || n.contains("7600")
                || n.contains("7700")
                || n.contains("7800")
                || n.contains("7900")
                || n.contains("9060")
                || n.contains("9070")
                || n.contains("610m")
                || n.contains("660m")
                || n.contains("680m")
                || n.contains("740m")
                || n.contains("760m")
                || n.contains("780m")
                || n.contains("820m")
                || n.contains("840m")
                || n.contains("860m")
                || n.contains("880m")
                || n.contains("890m")
                || n.contains("6550")
                || n.contains("6850")
                || n.contains("w6600")
                || n.contains("w6800")
                || n.contains("w7500")
                || n.contains("w7600")
                || n.contains("w7700")
                || n.contains("w7800")
                || n.contains("w7900")
                || n.contains("8040s")
                || n.contains("8050s")
                || n.contains("8060s")
                || n.contains("8030s")
                || n.contains("8020s")
                || n.contains("van gogh")
                || n.contains("custom gpu 0405")
                || n.contains("custom gpu 0932")
                || n.contains("ryzen z1")
                || n.contains("z1 extreme")
                || n.contains("z2 extreme")
                || n.contains("z2 go")
        }
        GpuVendor::Intel => {
            n.contains("arc")
                || n.contains("b570")
                || n.contains("b580")
                || n.contains("b350")
                || n.contains("b370")
                || n.contains("b390")
                || n.contains("a310")
                || n.contains("a370")
                || n.contains("a380")
                || n.contains("a550")
                || n.contains("a580")
                || n.contains("a730")
                || n.contains("a750")
                || n.contains("a770")
                || n.contains("120v")
                || n.contains("130v")
                || n.contains("140v")
                || n.contains("120t")
                || n.contains("130t")
                || n.contains("140t")
        }
        GpuVendor::Other => false,
    }
}

/// Returns `Dlss` only on NVIDIA RTX adapters; safely falls back to `Tsr` elsewhere.
pub fn sanitize_upscaler_for_gpu(
    requested: ArkUpscaler,
    gpu_name: &str,
    vendor: GpuVendor,
) -> (ArkUpscaler, bool) {
    if requested == ArkUpscaler::Dlss {
        let is_rtx = vendor == GpuVendor::Nvidia && gpu_name.to_ascii_lowercase().contains("rtx");
        if !is_rtx {
            return (ArkUpscaler::Tsr, true);
        }
    }
    (requested, false)
}


pub(crate) fn gpu_supports_nvof_silicon(
    vendor: GpuVendor,
    gpu_name: &str,
    dll_present: bool,
) -> bool {
    vendor == GpuVendor::Nvidia && dll_present && gpu_name.to_ascii_lowercase().contains("rtx")
}

pub(crate) fn is_path_covered_by_defender_entry(target_norm: &str, entry: &str) -> bool {
    let t = entry.trim();
    let t = t.strip_prefix(r"\\?\").unwrap_or(t);
    let ex = t.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    !ex.is_empty()
        && target_norm
            .strip_prefix(&ex)
            .is_some_and(|r| r.is_empty() || r.starts_with('\\'))
}

#[cfg(test)]
pub(crate) fn is_path_covered_by_defender_exclusions(path: &Path, def_lower: &str) -> bool {
    let s = path.to_string_lossy();
    let t = s.trim();
    let t = t.strip_prefix(r"\\?\").unwrap_or(t);
    let target = t.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    if target.is_empty() || def_lower.trim().is_empty() {
        return false;
    }
    def_lower
        .split(';')
        .any(|entry| is_path_covered_by_defender_entry(&target, entry))
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    #[test]
    fn gpu_tflops_vendor_partition_no_misclassification() {
        let cases = [
            ("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16_384u64, 16_384u64, false, 30.0_f32),
            ("AMD Radeon RX 6700 XT", GpuVendor::Amd, 12_288u64, 16_384u64, false, 10.0_f32),
            ("AMD Radeon 780M Graphics", GpuVendor::Amd, 2_048u64, 16_384u64, true, 4.0_f32),
            ("Intel Arc A770 Graphics", GpuVendor::Intel, 16_384u64, 16_384u64, false, 15.0_f32),
            ("Intel UHD Graphics 770", GpuVendor::Intel, 128u64, 16_384u64, true, 0.5_f32),
        ];
        for (name, vendor, vram, shared, igpu, min_expected) in cases {
            let t = estimate_ark_gpu_tflops(name, vendor, vram, shared, igpu);
            assert!(
                t >= min_expected,
                "{name} misclassified as {t} TFLOPs (< {min_expected})"
            );
        }
    }
}

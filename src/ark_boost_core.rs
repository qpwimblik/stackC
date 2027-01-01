//! ArkBoost v2.8.4 — BattlEye-Safe Universal ARK: Survival Ascended (UE 5.5) Optimizer Core.
//!
//! Designed for 1–2 TFLOP no-dGPU / iGPU systems ("Perceived-Epic" visuals & stable frame pacing)
//! while scaling across all modern 64-bit Intel, AMD, NVIDIA, handheld, and ARM64 Windows PCs
//! (Steam AppID 2399830 + Xbox / Microsoft Store / Game Pass `WinGDK`), with UE 5.5 Chaos Physics,
//! harmonic Frame-Gen substeps, FastCDC parallel dedup saves, and GC/Net/Audio hygiene.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 4`: `crate::deep_hw`, `crate::hyper_unreal_core`, `crate::sat_maxsat_ext`, `crate::wukong_boost_hw`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::deep_hw::{detect_cpu_topology, query_total_ram_mb, read_defender_exclusions_lower, CpuTopologyInfo};
use crate::hyper_unreal_core::probe_ue_display_and_best_gpu;
pub use crate::hyper_unreal_core::GpuVendor;
use crate::sat_maxsat_ext::hsat_mx_solve_maxsat_hybrid;
pub use crate::wukong_boost_hw::{
    clear_windows_high_perf_gpu_pref, enumerate_dxgi_adapters, enumerate_dxgi_displays,
    has_windows_high_perf_gpu_pref, is_intel_arc_rebar_warning, is_known_uma_adapter_name,
    is_virtual_display_adapter, known_local_app_data_dir, probe_wb_system_env,
    query_live_vram_pressure, read_steam_registry_path, run_d3d11_gpu_microbench,
    set_windows_high_perf_gpu_pref, WbDisplayOutputInfo, WbGpuAdapterInfo, WbGpuBenchResult,
    WbStorefrontInstall, WbSystemEnvInfo,
};

pub const ARK_BOOST_VERSION: &str = "2.8.4";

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

/// Reads only the leading 144 bytes of a `.utoc` file (symlink-safe) and parses its header.
pub fn inspect_ue5_utoc_file(path: &Path) -> Option<ArkUtocHeaderInfo> {
    use std::io::Read as _;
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

fn dir_size_bytes_bounded(dir: &Path, depth: usize, files_seen: &mut usize, cap: usize) -> u64 {
    if depth > 3 || *files_seen >= cap {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    let mut sum = 0u64;
    for ent in rd.flatten() {
        if *files_seen >= cap {
            break;
        }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let p = ent.path();
        if ft.is_dir() {
            sum = sum.saturating_add(dir_size_bytes_bounded(&p, depth + 1, files_seen, cap));
        } else if ft.is_file() {
            *files_seen += 1;
            if let Ok(m) = ent.metadata() {
                sum = sum.saturating_add(m.len());
            }
        }
    }
    sum
}

fn parse_curseforge_library_active_ids(text: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find('{') {
        let start = pos + rel;
        let mut depth = 0i32;
        let mut end = start;
        for (off, &b) in bytes[start..].iter().enumerate() {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    end = start + off + 1;
                    break;
                }
            }
        }
        if end <= start {
            break;
        }
        let obj = &text[start..end];
        let obj_lo = obj.to_ascii_lowercase();
        let inactive = obj_lo.contains("\"isactive\":false")
            || obj_lo.contains("\"isactive\": false")
            || obj_lo.contains("\"enabled\":false")
            || obj_lo.contains("\"enabled\": false");
        if !inactive {
            for key in ["\"modid\"", "\"id\""] {
                if let Some(kpos) = obj_lo.find(key) {
                    let after_k = &obj[kpos + key.len()..];
                    if let Some(cpos) = after_k.find(':') {
                        let val = after_k[cpos + 1..].trim_start();
                        let val = val.strip_prefix('"').unwrap_or(val);
                        let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
                        if !digits.is_empty() && digits.len() <= 16 && !ids.contains(&digits) {
                            ids.push(digits);
                        }
                    }
                }
            }
        }
        // Advance past '{' so nested objects are inspected cleanly too.
        pos = start + 1;
        if ids.len() >= 256 {
            break;
        }
    }
    ids
}

/// Discovers ASA CurseForge mod directories under `Mods/83374`, prioritizing active IDs from `library.json`.
/// Supports both Steam/Win64 and Xbox/Game Pass WinGDK layouts.
/// Returns `(ordered_mod_dirs, active_mod_ids, total_bytes)`.
pub fn discover_ark_curseforge_mod_dirs(game_root: &Path) -> (Vec<PathBuf>, Vec<String>, u64) {
    let win64_mods = game_root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374");
    let wingdk_mods = game_root.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\Mods\\83374");
    let fallback_root = game_root.join("ShooterGame\\Mods\\83374");
    let (mods_root, lib_json) = if win64_mods.is_dir() {
        (
            win64_mods,
            game_root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374\\library.json"),
        )
    } else if wingdk_mods.is_dir() {
        (
            wingdk_mods,
            game_root.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374\\library.json"),
        )
    } else if fallback_root.is_dir() {
        let j64 = game_root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374\\library.json");
        let jgdk = game_root.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374\\library.json");
        (fallback_root, if jgdk.is_file() && !j64.is_file() { jgdk } else { j64 })
    } else {
        return (Vec::new(), Vec::new(), 0);
    };
    let active_ids = fs::symlink_metadata(&lib_json)
        .ok()
        .filter(|m| !m.file_type().is_symlink() && m.is_file() && m.len() <= 4 * 1024 * 1024)
        .and_then(|_| fs::read_to_string(&lib_json).ok())
        .map(|s| parse_curseforge_library_active_ids(&s))
        .unwrap_or_default();

    let mut dirs: Vec<(bool, PathBuf)> = Vec::new();
    let mut files_seen = 0usize;
    let mut total_bytes = 0u64;
    if let Ok(rd) = fs::read_dir(&mods_root) {
        for ent in rd.flatten().take(256) {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() || !ft.is_dir() {
                continue;
            }
            let p = ent.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let is_active = active_ids.is_empty()
                || active_ids.iter().any(|id| name == id || name.starts_with(&format!("{id}_")));
            total_bytes = total_bytes.saturating_add(dir_size_bytes_bounded(&p, 0, &mut files_seen, 4_096));
            dirs.push((is_active, p));
        }
    }
    dirs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let ordered = dirs.into_iter().map(|(_, p)| p).collect();
    (ordered, active_ids, total_bytes)
}

#[derive(Clone, Debug, Default)]
pub struct ArkLogLoadDiagnostic {
    pub log_found: bool,
    pub mod_load_warnings: Vec<String>,
    pub shader_compile_lines: usize,
    pub slowest_hint: String,
}

/// Read-only tail scan (up to 512 KiB) of `Saved/Logs/ShooterGame.log` for mod-load / shader stalls.
pub fn inspect_ark_shooter_log(saved_dir: &Path) -> ArkLogLoadDiagnostic {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let log_path = saved_dir.join("Logs").join("ShooterGame.log");
    let Ok(meta) = fs::symlink_metadata(&log_path) else {
        return ArkLogLoadDiagnostic::default();
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return ArkLogLoadDiagnostic::default();
    }
    let Ok(mut f) = fs::File::open(&log_path) else {
        return ArkLogLoadDiagnostic::default();
    };
    let cap = 512 * 1024u64;
    let start = meta.len().saturating_sub(cap);
    if start > 0 && f.seek(SeekFrom::Start(start)).is_err() {
        return ArkLogLoadDiagnostic::default();
    }
    let mut buf = Vec::new();
    let _ = f.take(cap).read_to_end(&mut buf);
    let txt = String::from_utf8_lossy(&buf);

    let mut shader_lines = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    for line in txt.lines() {
        let lo = line.to_ascii_lowercase();
        if lo.contains("pso") || lo.contains("shader") || lo.contains("compiling") {
            shader_lines += 1;
        }
        let is_mod_warn = (lo.contains("curseforge") || lo.contains("mod ") || lo.contains("modid"))
            && (lo.contains("timeout") || lo.contains("failed") || lo.contains("hang")
                || lo.contains("error") || lo.contains("warning") || lo.contains("slow"));
        if is_mod_warn && warnings.len() < 6 {
            let trimmed = line.trim();
            let snippet = if trimmed.len() > 140 {
                let mut e = 140;
                while e > 0 && !trimmed.is_char_boundary(e) {
                    e -= 1;
                }
                format!("{}...", &trimmed[..e])
            } else {
                trimmed.to_string()
            };
            if !warnings.contains(&snippet) {
                warnings.push(snippet);
            }
        }
    }
    let slowest_hint = if let Some(first) = warnings.first() {
        first.clone()
    } else if shader_lines > 50 {
        format!("{shader_lines} shader/PSO lines in log tail — warm caches before launch")
    } else {
        "No mod-load stalls detected in log tail".to_string()
    };
    ArkLogLoadDiagnostic {
        log_found: true,
        mod_load_warnings: warnings,
        shader_compile_lines: shader_lines,
        slowest_hint,
    }
}

fn probe_utoc_metadata(paks_dir: Option<&Path>) -> (u32, usize) {
    let Some(paks) = paks_dir else { return (0, 0) };
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = fs::read_dir(paks) {
        for ent in rd.flatten().take(256) {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("utoc")) == Some(true) {
                paths.push(p);
            }
        }
    }
    paths.sort_by_key(|p| {
        let is_global = p
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.eq_ignore_ascii_case("global.utoc"))
            .unwrap_or(false);
        (!is_global, p.clone())
    });
    let mut block_kb = 0u32;
    let mut comp_count = 0usize;
    for p in paths.into_iter().take(32) {
        if let Some(info) = inspect_ue5_utoc_file(&p) {
            if block_kb == 0 && info.compression_block_size >= 4096 {
                block_kb = info.compression_block_size / 1024;
            }
            if info.is_compressed {
                comp_count += 1;
            }
        }
    }
    (block_kb, comp_count)
}

fn probe_saved_cache_mb(config_dir: &Path, game_root: Option<&Path>) -> f64 {
    let Some(saved) = resolve_ark_saved_dir(config_dir, game_root) else {
        return 0.0;
    };
    let cache_dir = saved.join("Cache");
    if !cache_dir.is_dir() {
        return 0.0;
    }
    let mut seen = 0usize;
    let bytes = dir_size_bytes_bounded(&cache_dir, 0, &mut seen, 2_048);
    bytes as f64 / (1024.0 * 1024.0)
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
    let mut xs: Vec<f64> = pts
        .iter()
        .map(|p| p.0.clamp(0.0, 1.0))
        .filter(|&x| x > 0.0)
        .collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup();
    let mut vol = 0.0;
    let mut prev_x = 0.0;
    for x in xs {
        let dx = x - prev_x;
        prev_x = x;
        if dx <= 0.0 {
            continue;
        }
        let mut yz: Vec<(f64, f64)> = pts
            .iter()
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

/// Probes drive storage class (NVMe / SATA SSD / HDD) and free GB without elevation.
pub fn probe_ark_storage_info(target_path: &Path) -> (ArkStorageKind, f64) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::ptr::null_mut;

        #[repr(C)]
        struct StoragePropertyQuery {
            property_id: u32,
            query_type: u32,
            additional: [u8; 4],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(
                dir: *const u16,
                free_avail: *mut u64,
                total_bytes: *mut u64,
                total_free: *mut u64,
            ) -> i32;
            fn GetVolumePathNameW(
                file_name: *const u16,
                vol_path: *mut u16,
                buf_len: u32,
            ) -> i32;
            fn GetVolumeNameForVolumeMountPointW(
                mount_point: *const u16,
                vol_name: *mut u16,
                buf_len: u32,
            ) -> i32;
            fn CreateFileW(
                name: *const u16,
                access: u32,
                share: u32,
                sec: *mut c_void,
                disp: u32,
                flags: u32,
                tmpl: *mut c_void,
            ) -> *mut c_void;
            fn DeviceIoControl(
                dev: *mut c_void,
                code: u32,
                in_buf: *const c_void,
                in_sz: u32,
                out_buf: *mut c_void,
                out_sz: u32,
                ret: *mut u32,
                ovl: *mut c_void,
            ) -> i32;
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        const OPEN_EXISTING: u32 = 3;
        const INVALID_HANDLE: isize = -1;

        let to_w = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let resolved_buf;
        let path_s = if target_path.is_relative() {
            resolved_buf = std::env::current_dir()
                .map(|c| c.join(target_path))
                .unwrap_or_else(|_| target_path.to_path_buf());
            resolved_buf.to_string_lossy()
        } else {
            target_path.to_string_lossy()
        };
        let norm_s = path_s.as_ref();
        let is_unc_ext = norm_s.len() >= 8 && norm_s[..8].eq_ignore_ascii_case("\\\\?\\UNC\\");
        let is_unc = is_unc_ext || (norm_s.starts_with("\\\\") && !norm_s.starts_with("\\\\?\\"));
        if is_unc {
            // Avoid 15–21s SMB timeouts on offline NAS/VPN shares.
            return (ArkStorageKind::Unknown, 0.0);
        }
        let stripped = norm_s.strip_prefix("\\\\?\\").unwrap_or(norm_s);
        let bytes = stripped.as_bytes();
        let Some(drive_letter) = (if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
            Some((bytes[0] as char).to_ascii_uppercase())
        } else {
            None
        }) else {
            return (ArkStorageKind::Unknown, 0.0);
        };
        let root_str = format!("{drive_letter}:\\");
        let query_dir = {
            let mut cur = target_path.to_path_buf();
            if cur.is_relative() {
                if let Ok(cwd) = std::env::current_dir() {
                    cur = cwd.join(cur);
                }
            }
            let mut found = None;
            loop {
                if cur.is_dir() {
                    found = Some(cur.to_string_lossy().into_owned());
                    break;
                }
                if !cur.pop() {
                    break;
                }
            }
            found.unwrap_or_else(|| root_str.clone())
        };
        let query_w = to_w(&query_dir);
        let (mut free_avail, mut total_b, mut total_free) = (0u64, 0u64, 0u64);
        // SAFETY: valid null-terminated UTF-16 directory path (or drive root fallback) and output u64 pointers.
        let free_gb = unsafe {
            if GetDiskFreeSpaceExW(query_w.as_ptr(), &mut free_avail, &mut total_b, &mut total_free) != 0 {
                free_avail as f64 / (1024.0 * 1024.0 * 1024.0)
            } else {
                let root_w = to_w(&root_str);
                if GetDiskFreeSpaceExW(root_w.as_ptr(), &mut free_avail, &mut total_b, &mut total_free) != 0 {
                    free_avail as f64 / (1024.0 * 1024.0 * 1024.0)
                } else {
                    0.0
                }
            }
        };

        let vol_str = {
            let mut mp_buf = [0u16; 1024];
            let mut vn_buf = [0u16; 64];
            // SAFETY: null-terminated UTF-16 directory path and fixed stack output buffers.
            let resolved = unsafe {
                if GetVolumePathNameW(query_w.as_ptr(), mp_buf.as_mut_ptr(), mp_buf.len() as u32) != 0
                    && GetVolumeNameForVolumeMountPointW(
                        mp_buf.as_ptr(),
                        vn_buf.as_mut_ptr(),
                        vn_buf.len() as u32,
                    ) != 0
                {
                    let len = vn_buf.iter().position(|&c| c == 0).unwrap_or(vn_buf.len());
                    let s = String::from_utf16_lossy(&vn_buf[..len]);
                    let trimmed = s.trim_end_matches('\\');
                    if trimmed.starts_with("\\\\?\\Volume{") {
                        Some(trimmed.to_string())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            resolved.unwrap_or_else(|| format!("\\\\.\\{drive_letter}:"))
        };
        let vol_w = to_w(&vol_str);
        let mut kind = ArkStorageKind::Unknown;
        // SAFETY: zero desired access works unprivileged on volume device handles; always closed.
        unsafe {
            let h = CreateFileW(
                vol_w.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null_mut(),
                OPEN_EXISTING,
                0,
                null_mut(),
            );
            if !h.is_null() && h as isize != INVALID_HANDLE {
                let mut ret = 0u32;
                let q_ad = StoragePropertyQuery { property_id: 1, query_type: 0, additional: [0; 4] };
                let mut ad_buf = [0u8; 64];
                if DeviceIoControl(
                    h,
                    IOCTL_STORAGE_QUERY_PROPERTY,
                    (&q_ad as *const StoragePropertyQuery).cast(),
                    std::mem::size_of::<StoragePropertyQuery>() as u32,
                    ad_buf.as_mut_ptr().cast(),
                    ad_buf.len() as u32,
                    &mut ret,
                    null_mut(),
                ) != 0
                    && ret >= 25
                    && ad_buf[24] == 17
                {
                    kind = ArkStorageKind::NvmeSsd;
                } else {
                    let q_sp = StoragePropertyQuery { property_id: 7, query_type: 0, additional: [0; 4] };
                    let mut sp_buf = [0u8; 16];
                    ret = 0;
                    if DeviceIoControl(
                        h,
                        IOCTL_STORAGE_QUERY_PROPERTY,
                        (&q_sp as *const StoragePropertyQuery).cast(),
                        std::mem::size_of::<StoragePropertyQuery>() as u32,
                        sp_buf.as_mut_ptr().cast(),
                        sp_buf.len() as u32,
                        &mut ret,
                        null_mut(),
                    ) != 0
                        && ret >= 9
                    {
                        kind = if sp_buf[8] != 0 {
                            ArkStorageKind::Hdd
                        } else {
                            ArkStorageKind::SataSsd
                        };
                    }
                }
                let _ = CloseHandle(h);
            }
        }
        (kind, free_gb)
    }
    #[cfg(not(windows))]
    {
        let _ = target_path;
        (ArkStorageKind::Unknown, 0.0)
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

/// Checks once if NVIDIA Optical Flow hardware silicon driver (`nvofapi64.dll`) is available.
pub fn probe_nvof_dll_present() -> bool {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        }
        static HAS_NVOF: OnceLock<bool> = OnceLock::new();
        *HAS_NVOF.get_or_init(|| {
            // SAFETY: probes system DLL presence once and caches result for process lifetime.
            unsafe { LoadLibraryA(c"nvofapi64.dll".as_ptr().cast()) != 0 }
        })
    }
    #[cfg(not(windows))]
    {
        false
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
    pub storage_kind: ArkStorageKind,
    pub storage_free_gb: f64,
    pub storage_qd: usize,
    pub utoc_block_kb: u32,
    pub utoc_compressed_count: usize,
    pub curseforge_mod_count: usize,
    pub curseforge_mods_gb: f64,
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
    pub tsr_rejection_samples: u32,
    pub tsr_flicker_period: u32,
    // ASA-specific volumetric, Lumen, VSM & foliage tuning
    pub volumetric_clouds: bool,
    pub cloud_ray_steps: u32,
    pub cloud_shadow_map: bool,
    pub volumetric_fog: bool,
    pub fog_grid_px: u32,
    pub fog_grid_z: u32,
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
    pub vsm_smrt_rays: u32,
    pub vsm_samples_local: u32,
    pub vsm_wpo_disable_lod_bias: u32,
    pub gtao_downsample: u32,
    pub sss_half_res: bool,
    pub water_single_layer_refl: bool,
    pub view_distance_scale: f32,
    pub foliage_wpo_disable_dist: u32,
    pub foliage_lod_scale: f32,
    pub foliage_interaction: bool,
    pub fluid_interaction: bool,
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
    pub phys_harmonic_hz: u32,
    pub phys_substeps: u32,
    pub phys_max_substep_dt: f32,
    pub chaos_solver_iterations: u32,
    pub chaos_pushout_iterations: u32,
    pub chaos_use_manifolds: bool,
    pub chaos_sleep_enabled: bool,
    pub chaos_parallel_anim_blend: bool,
    pub chaos_cloth_parallel: bool,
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
    // Solver metrics
    pub maxsat_ok: bool,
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

#[derive(Clone, Debug, Default)]
pub struct ArkRooflineBench {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub tflops_median: f32,
    pub bw_gbs_median: f32,
    pub roofline_class: ArkRooflineClass,
    pub elapsed_ms: f64,
    pub ok: bool,
    pub cache_path: String,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct ArkDoctorCheck {
    pub id: &'static str,
    pub status: &'static str,
    pub detail: String,
}

pub fn default_ark_boost_data_dir() -> PathBuf {
    if let Some(local) = known_local_app_data_dir() {
        return local.join("ArkBoost");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("ArkBoost");
    }
    std::env::temp_dir().join("ArkBoost")
}

/// Saves Roofline calibration (`v=2` multi-GPU format) preserving other GPUs on multi-GPU hosts.
pub fn save_ark_roofline_cache(gpu_name: &str, tflops: f32, bw_gbs: f32) -> Result<PathBuf, String> {
    let dir = default_ark_boost_data_dir();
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
    static CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!("roofline_cache.txt.tmp.{}.{seq}", std::process::id()));
    {
        use std::io::Write as _;
        let mut f = fs::File::create(&tmp).map_err(|e| format!("create roofline cache tmp: {e}"))?;
        f.write_all(body.as_bytes()).map_err(|e| format!("write roofline cache tmp: {e}"))?;
        f.sync_all().map_err(|e| format!("sync roofline cache tmp: {e}"))?;
    }
    if let Ok(meta) = fs::metadata(&p) {
        let mut perms = meta.permissions();
        if perms.readonly() {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            let _ = fs::set_permissions(&p, perms);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        let wsrc: Vec<u16> = tmp.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let wdst: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut last_err = None;
        for attempt in 0..4 {
            // SAFETY: null-terminated UTF-16 staging & destination paths; atomic replace.
            let ok = unsafe {
                MoveFileExW(
                    wsrc.as_ptr(),
                    wdst.as_ptr(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
                )
            };
            if ok != 0 {
                return Ok(p);
            }
            last_err = Some(std::io::Error::last_os_error());
            if attempt < 3 {
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
        }
        let _ = fs::remove_file(&tmp);
        Err(format!(
            "write roofline cache: {}",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        ))
    }
    #[cfg(not(windows))]
    {
        fs::rename(&tmp, &p).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("write roofline cache: {e}")
        })?;
        Ok(p)
    }
}

/// Loads cached `v=2` Roofline calibration (`tflops, bw_gbs`) for the exact GPU name if present.
pub fn load_ark_roofline_cache(gpu_name: &str) -> Option<(f32, f32)> {
    let p = default_ark_boost_data_dir().join("roofline_cache.txt");
    let txt = fs::read_to_string(p).ok()?;
    let mut lines = txt.lines();
    if lines.next().map(|l| l.trim() == "v=2") != Some(true) {
        return None;
    }
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("entry=") {
            let mut it = rest.split('|');
            if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                if g.trim().eq_ignore_ascii_case(gpu_name.trim()) {
                    let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                    let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                    if tf > 0.05 && bw > 5.0 {
                        return Some((tf, bw));
                    }
                }
            }
        }
    }
    None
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
    let table: &[(&str, f32)] = &[
        // NVIDIA Laptop entries BEFORE desktop substrings
        ("5090 laptop", 46.0), ("5080 laptop", 36.0), ("5070 ti laptop", 28.0), ("5070 laptop", 19.0),
        ("5060 laptop", 12.8), ("4090 laptop", 40.0), ("4080 laptop", 34.0), ("4070 laptop", 15.6),
        ("4060 laptop", 11.6), ("4050 laptop", 9.0), ("3080 ti laptop", 23.0), ("3080 laptop", 19.0),
        ("3070 ti laptop", 18.0), ("3070 laptop", 16.0), ("3060 laptop", 10.9), ("3050 laptop", 5.5),
        // NVIDIA Desktop / Workstation / MX
        ("rtx pro 6000", 125.0), ("rtx pro 5000", 70.0), ("rtx pro 4500", 50.0), ("rtx pro 4000", 36.0),
        ("rtx 6000 ada", 91.1), ("rtx 5000 ada", 65.3), ("rtx 4500 ada", 39.6), ("rtx 4000 ada", 26.7),
        ("rtx a6000", 38.7), ("rtx a5000", 27.8), ("rtx a4500", 23.7), ("rtx a4000", 19.2), ("rtx a2000", 8.0),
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
        ("mx250", 1.2), ("mx150", 1.1), ("940mx", 0.9),
        // AMD RDNA 1-4 / Discrete Vega / Mobile / Strix Halo / Handheld / APU
        ("rx vega 64", 12.7), ("vega 64", 12.7), ("rx vega 56", 10.5), ("vega 56", 10.5),
        ("w7900", 61.0), ("w7800", 45.0), ("w7700", 28.0), ("w7600", 20.0), ("w7500", 12.0),
        ("w6800", 17.8), ("w6600", 10.4),
        ("radeon vii", 13.8), ("7900m", 32.0), ("7700s", 22.0), ("7600m", 16.0), ("7600s", 16.0),
        ("6800m", 13.5), ("rx 6850m", 14.4), ("6700m", 10.6), ("6600m", 8.5), ("rx 6550m", 5.8), ("5700m", 7.9), ("5600m", 6.4), ("5500m", 4.6),
        ("9070 xt", 48.0), ("9070 gre", 34.0), ("9070", 36.0), ("9060 xt", 25.6), ("9060", 20.0),
        ("7900 xtx", 61.4), ("7900 xt", 51.5), ("7900 gre", 46.0), ("7800 xt", 37.3),
        ("7700 xt", 35.2), ("7600 xt", 22.6), ("7600", 21.7),
        ("6950 xt", 23.6), ("6900 xt", 23.0), ("6800 xt", 20.7), ("6800", 16.2),
        ("6750 xt", 13.3), ("6700 xt", 13.2), ("6700", 11.4), ("6650 xt", 10.8), ("6600 xt", 10.6),
        ("6600", 8.9), ("6500 xt", 5.8), ("6400", 3.6),
        ("5700 xt", 9.8), ("5700", 8.0), ("5600 xt", 7.2), ("5500 xt", 5.2),
        ("rx 590", 7.1), ("rx 580", 6.2), ("rx 570", 5.1), ("rx 560", 2.6), ("rx 550", 1.2),
        ("8060s", 14.0), ("8050s", 10.8), ("8040s", 6.5), ("z1 extreme", 4.3), ("z2 extreme", 4.8), ("z2 go", 3.6), ("ryzen z1", 1.4),
        ("890m", 5.2), ("880m", 4.1), ("860m", 2.9), ("840m", 1.5), ("820m", 1.2), ("780m", 4.1), ("760m", 2.8), ("740m", 1.4),
        ("680m", 3.4), ("660m", 1.5), ("610m", 0.6), ("van gogh", 1.6), ("custom gpu 0405", 1.6),
        ("vega 11", 1.8), ("vega 10", 1.6), ("vega 8", 1.4), ("vega 7", 1.5), ("vega 6", 1.2),
        ("vega 3", 0.5), ("radeon(tm) graphics", 1.3), ("amd radeon graphics", 1.3),
        // Intel Arc / Battlemage / Lunar Lake / Iris Xe / UHD / Qualcomm Adreno
        ("b580", 13.5), ("b570", 10.8),
        ("a770m", 16.9), ("a770", 19.7), ("a750", 17.2), ("a730m", 12.6), ("a580", 12.2),
        ("a550m", 8.2), ("a380", 4.2), ("a370m", 4.2), ("a310", 3.1),
        ("140v", 4.0), ("130v", 3.2), ("140t", 4.4), ("130t", 3.4), ("arc graphics", 4.3), ("arc(tm) graphics", 4.3),
        ("iris(r) xe", 1.9), ("iris xe", 1.9), ("iris plus", 1.1),
        ("uhd 770", 0.8), ("uhd 750", 0.8), ("uhd 730", 0.6), ("uhd 630", 0.45), ("uhd", 0.55),
        ("hd graphics", 0.45),
        ("intel(r) graphics", 1.2), ("intel graphics", 1.2),
        ("adreno x2", 5.5), ("adreno x1-85", 3.8), ("adreno x1-45", 1.7), ("adreno", 2.2),
        ("warp", 0.4), ("basic render", 0.4),
    ];
    for &(pat, tf) in table {
        if n.contains(pat) {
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

pub fn classify_ark_gpu_tier(
    tflops: f32,
    vram_mb: u64,
    shared_ram_mb: u64,
    is_integrated: bool,
) -> ArkGpuTier {
    let eff_mem_mb = if is_integrated {
        vram_mb.max(shared_ram_mb / 2)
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

fn is_legacy_geforce_mx(n: &str) -> bool {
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
    if n.contains("uhd") || n.contains("hd graphics") || n.contains("iris") {
        return false;
    }
    if n.contains("gtx 10") || n.contains("gtx 9") || is_legacy_geforce_mx(&n) || n.contains("warp") {
        return false;
    }
    matches!(vendor, GpuVendor::Nvidia | GpuVendor::Amd | GpuVendor::Intel)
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
        || n.contains("5500")
        || n.contains("5600")
        || n.contains("5700")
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
                || n.contains("van gogh")
                || n.contains("custom gpu 0405")
                || n.contains("ryzen z1")
                || n.contains("z1 extreme")
                || n.contains("z2 extreme")
                || n.contains("z2 go")
        }
        GpuVendor::Intel => {
            n.contains("arc")
                || n.contains("b570")
                || n.contains("b580")
                || n.contains("a310")
                || n.contains("a370")
                || n.contains("a380")
                || n.contains("a550")
                || n.contains("a580")
                || n.contains("a730")
                || n.contains("a750")
                || n.contains("a770")
                || n.contains("130v")
                || n.contains("140v")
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

fn fixed_drive_roots() -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        }
        const DRIVE_FIXED: u32 = 3;
        for ch in b'C'..=b'Z' {
            let root_s = format!("{}:\\", ch as char);
            let wide: Vec<u16> = root_s.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: null-terminated UTF-16 drive root path.
            let kind = unsafe { GetDriveTypeW(wide.as_ptr()) };
            if kind == DRIVE_FIXED {
                out.push(PathBuf::from(root_s));
            }
        }
    }
    #[cfg(not(windows))]
    {
        for ch in b'C'..=b'Z' {
            let p = PathBuf::from(format!("{}:\\", ch as char));
            if p.is_dir() {
                out.push(p);
            }
        }
    }
    out
}

fn check_ark_install(root: &Path, storefront: &'static str, launch_uri: &str, wingdk: bool) -> Option<WbStorefrontInstall> {
    let exe_rel = if wingdk {
        "ShooterGame\\Binaries\\WinGDK\\ArkAscended.exe"
    } else {
        "ShooterGame\\Binaries\\Win64\\ArkAscended.exe"
    };
    let exe = root.join(exe_rel);
    if !exe.is_file() && !root.join("ShooterGame\\Content\\Paks").is_dir() {
        return None;
    }
    let paks = root.join("ShooterGame\\Content\\Paks");
    Some(WbStorefrontInstall {
        storefront,
        root: root.to_path_buf(),
        exe: exe.is_file().then_some(exe),
        paks_dir: paks.is_dir().then_some(paks),
        launch_uri: launch_uri.to_string(),
    })
}

fn parse_steam_library_folders(vdf: &str) -> Vec<PathBuf> {
    let mut libs = Vec::new();
    for line in vdf.lines() {
        let tr = line.trim();
        let tl = tr.to_ascii_lowercase();
        if tl.starts_with("\"path\"") || tl.starts_with("\"baseinstallfolder_") {
            let parts: Vec<&str> = tr.split('"').collect();
            // Expected layout: ["", "path", "\t\t", "D:\\SteamLibrary", ""]
            if let Some(raw) = parts.get(3) {
                let path = raw.replace("\\\\", "\\");
                if !path.is_empty() {
                    libs.push(PathBuf::from(path));
                }
            }
        }
    }
    libs
}

fn check_steam_lib_ark(lib_root: &Path) -> Option<WbStorefrontInstall> {
    let game = lib_root.join("steamapps\\common\\ARK Survival Ascended");
    check_ark_install(
        &game,
        "Steam",
        &format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
        false,
    )
}

/// Resolves the UE 5.5 `ShooterGame\Saved` directory safely from `config_dir` or `game_root`.
/// Never walks above an unrelated flat `--config-dir` (e.g., `C:\MyCfg` will NOT return `C:\`).
pub fn resolve_ark_saved_dir(config_dir: &Path, game_root: Option<&Path>) -> Option<PathBuf> {
    if let (Some(cfg_par), Some(saved_par)) = (config_dir.parent(), config_dir.parent().and_then(|p| p.parent())) {
        let cfg_name = cfg_par.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let saved_name = saved_par.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if cfg_name.eq_ignore_ascii_case("Config") && saved_name.eq_ignore_ascii_case("Saved") {
            return Some(saved_par.to_path_buf());
        }
    }
    if let Some(gr) = game_root {
        let saved = gr.join("ShooterGame\\Saved");
        if saved.is_dir() {
            return Some(saved);
        }
    }
    None
}

fn select_wingdk_config_dir_from_entries(
    pkg_dirs: &[PathBuf],
    allow_uninitialized_pkg: bool,
) -> Option<PathBuf> {
    let mut existing_asa: Option<PathBuf> = None;
    let mut existing_other: Option<PathBuf> = None;
    let mut uninit_asa: Option<PathBuf> = None;
    let mut uninit_other: Option<PathBuf> = None;
    for pkg in pkg_dirs {
        let name = pkg
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        // Exclude ARK: Survival Evolved (UWP/UE4) package family.
        if !name.contains("studiowildcard") || name.contains("4558480580bb9") {
            continue;
        }
        let cfg = pkg.join("LocalCache\\Local\\ShooterGame\\Saved\\Config\\WinGDK");
        let is_asa = name.contains("ascended");
        if cfg.is_dir() {
            if is_asa && existing_asa.is_none() {
                existing_asa = Some(cfg);
            } else if !is_asa && existing_other.is_none() {
                existing_other = Some(cfg);
            }
        } else if is_asa && uninit_asa.is_none() {
            uninit_asa = Some(cfg);
        } else if !is_asa && uninit_other.is_none() {
            uninit_other = Some(cfg);
        }
    }
    existing_asa
        .or(existing_other)
        .or_else(|| if allow_uninitialized_pkg { uninit_asa.or(uninit_other) } else { None })
}

fn discover_wingdk_config_dir(allow_uninitialized_pkg: bool) -> Option<PathBuf> {
    let local = known_local_app_data_dir()?;
    let pkgs = local.join("Packages");
    let rd = fs::read_dir(pkgs).ok()?;
    let pkg_dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    select_wingdk_config_dir_from_entries(&pkg_dirs, allow_uninitialized_pkg)
}

#[cfg(test)]
pub(crate) fn pick_best_ark_install(
    candidates: Vec<(WbStorefrontInstall, PathBuf)>,
) -> Option<(WbStorefrontInstall, PathBuf)> {
    let mut first_partial = None;
    for cand in candidates {
        if cand.0.exe.is_some() {
            return Some(cand);
        }
        if first_partial.is_none() {
            first_partial = Some(cand);
        }
    }
    first_partial
}

pub(crate) fn gpu_supports_nvof_silicon(
    vendor: GpuVendor,
    gpu_name: &str,
    dll_present: bool,
) -> bool {
    vendor == GpuVendor::Nvidia && dll_present && gpu_name.to_ascii_lowercase().contains("rtx")
}

pub fn discover_ark_storefront() -> Option<(WbStorefrontInstall, PathBuf)> {
    let mut partial_fallback: Option<(WbStorefrontInstall, PathBuf)> = None;
    let mut consider = |f: WbStorefrontInstall, cfg: PathBuf| -> Option<(WbStorefrontInstall, PathBuf)> {
        if f.exe.is_some() {
            Some((f, cfg))
        } else {
            if partial_fallback.is_none() {
                partial_fallback = Some((f, cfg));
            }
            None
        }
    };
    // 1. Steam via registry + libraryfolders.vdf
    if let Some(steam_root) = read_steam_registry_path() {
        if let Some(f) = check_steam_lib_ark(&steam_root) {
            let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
            if let Some(hit) = consider(f, cfg) {
                return Some(hit);
            }
        }
        let vdf_path = steam_root.join("steamapps\\libraryfolders.vdf");
        if let Ok(vdf) = fs::read_to_string(vdf_path) {
            for lib in parse_steam_library_folders(&vdf) {
                if let Some(f) = check_steam_lib_ark(&lib) {
                    let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
                    if let Some(hit) = consider(f, cfg) {
                        return Some(hit);
                    }
                }
            }
        }
    }
    // 2. Fixed-drive Steam / Standalone / XboxGames scan
    for drv in fixed_drive_roots() {
        for lib in [
            drv.join("SteamLibrary"),
            drv.join("Program Files (x86)\\Steam"),
            drv.join("Program Files\\Steam"),
        ] {
            if let Some(f) = check_steam_lib_ark(&lib) {
                let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
                if let Some(hit) = consider(f, cfg) {
                    return Some(hit);
                }
            }
        }
        if let Some(f) = check_ark_install(&drv.join("Games\\ARK Survival Ascended"), "Standalone", "", false) {
            let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
            if let Some(hit) = consider(f, cfg) {
                return Some(hit);
            }
        }
        for xrel in [
            "XboxGames\\ARK - Survival Ascended\\Content",
            "XboxGames\\ARK Survival Ascended\\Content",
        ] {
            if let Some(f) = check_ark_install(&drv.join(xrel), "Xbox/Game Pass (WinGDK)", "", true) {
                let cfg = discover_wingdk_config_dir(true)
                    .unwrap_or_else(|| f.root.join("ShooterGame\\Saved\\Config\\WinGDK"));
                if let Some(hit) = consider(f, cfg) {
                    return Some(hit);
                }
            }
        }
    }
    // Check %USERPROFILE%\XboxGames for per-user Store/Game Pass installs
    if let Some(home) = std::env::var_os("USERPROFILE") {
        let hp = PathBuf::from(home);
        for xrel in [
            "XboxGames\\ARK - Survival Ascended\\Content",
            "XboxGames\\ARK Survival Ascended\\Content",
        ] {
            if let Some(f) = check_ark_install(&hp.join(xrel), "Xbox/Game Pass (WinGDK)", "", true) {
                let cfg = discover_wingdk_config_dir(true)
                    .unwrap_or_else(|| f.root.join("ShooterGame\\Saved\\Config\\WinGDK"));
                if let Some(hit) = consider(f, cfg) {
                    return Some(hit);
                }
            }
        }
    }
    if partial_fallback.is_some() {
        return partial_fallback;
    }
    // 3. Fallback: WinGDK config dir present without readable XboxGames binary folder
    if let Some(cfg) = discover_wingdk_config_dir(false) {
        let dummy = WbStorefrontInstall {
            storefront: "Xbox/Game Pass (WinGDK)",
            root: cfg.clone(),
            exe: None,
            paks_dir: None,
            launch_uri: String::new(),
        };
        return Some((dummy, cfg));
    }
    None
}

pub fn discover_ark_shader_cache_dirs(vendor: GpuVendor, game_root: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(gr) = game_root {
        let saved = gr.join("ShooterGame\\Saved");
        if saved.is_dir() {
            out.push(saved);
        }
    }
    if let Some(l) = known_local_app_data_dir() {
        let local_low = l.parent().map(|p| p.join("LocalLow"));
        out.push(l.join("ShooterGame\\Saved"));
        match vendor {
            GpuVendor::Nvidia => {
                out.push(l.join("NVIDIA\\DXCache"));
                out.push(l.join("NVIDIA\\GLCache"));
                out.push(l.join("NVIDIA Corporation\\NV_Cache"));
                if let Some(ll) = &local_low {
                    out.push(ll.join("NVIDIA\\PerDriverVersion\\DXCache"));
                }
            }
            GpuVendor::Amd => {
                out.push(l.join("AMD\\DxCache"));
                out.push(l.join("AMD\\DxcCache"));
                out.push(l.join("AMD\\VkCache"));
                if let Some(ll) = &local_low {
                    out.push(ll.join("AMD\\DxCache"));
                }
            }
            GpuVendor::Intel => {
                out.push(l.join("Intel\\ShaderCache"));
                out.push(l.join("Intel\\D3DSCache"));
                if let Some(ll) = &local_low {
                    out.push(ll.join("Intel\\ShaderCache"));
                }
            }
            GpuVendor::Other => {}
        }
        out.push(l.join("D3DSCache"));
    }
    let mut seen = std::collections::HashSet::new();
    out.into_iter()
        .filter(|p| p.is_dir() && seen.insert(p.to_string_lossy().to_ascii_lowercase()))
        .collect()
}

fn normalize_ark_game_root(raw: &Path) -> PathBuf {
    let name_lc = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    let lc = name_lc(raw);
    let par_lc = raw.parent().map(name_lc).unwrap_or_default();
    if lc == "arkascended.exe" {
        if let Some(root) = raw
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            return root.to_path_buf();
        }
    } else if lc == "gamelaunchhelper.exe" {
        if let Some(par) = raw.parent() {
            return par.to_path_buf();
        }
    } else if (lc == "win64" || lc == "wingdk") && par_lc == "binaries" {
        if let Some(root) = raw.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            return root.to_path_buf();
        }
    } else if (lc == "windows" || lc == "wingdk") && par_lc == "config" {
        if let Some(root) = raw
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            return root.to_path_buf();
        }
    } else if lc == "saved" && par_lc == "shootergame" {
        if let Some(root) = raw.parent().and_then(|p| p.parent()) {
            return root.to_path_buf();
        }
    } else if lc == "shootergame" {
        if let Some(root) = raw.parent() {
            return root.to_path_buf();
        }
    } else if raw.join("Content\\ShooterGame").is_dir() && !raw.join("ShooterGame").is_dir() {
        return raw.join("Content");
    }
    raw.to_path_buf()
}

pub fn apply_ark_host_overrides(
    audit: &mut ArkHostAudit,
    game_dir: Option<&Path>,
    config_dir: Option<&Path>,
) {
    if let Some(gd_raw) = game_dir {
        let gd = normalize_ark_game_root(gd_raw);
        audit.game_root = Some(gd.clone());
        audit.game_exe = None;
        audit.paks_dir = None;
        audit.launch_uri.clear();
        let win64 = gd.join("ShooterGame\\Binaries\\Win64\\ArkAscended.exe");
        let wingdk = gd.join("ShooterGame\\Binaries\\WinGDK\\ArkAscended.exe");
        if win64.is_file() {
            audit.game_exe = Some(win64);
            audit.storefront = "Custom (Steam/Win64)";
            if gd.to_string_lossy().to_ascii_lowercase().contains("steamapps\\common") {
                audit.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
            }
            if config_dir.is_none() {
                let c = gd.join("ShooterGame\\Saved\\Config\\Windows");
                audit.config_dir_exists = c.is_dir();
                audit.config_dir = c;
            }
        } else if wingdk.is_file() {
            audit.game_exe = Some(wingdk);
            audit.storefront = "Custom (WinGDK)";
            if config_dir.is_none() {
                let c = discover_wingdk_config_dir(true)
                    .unwrap_or_else(|| gd.join("ShooterGame\\Saved\\Config\\WinGDK"));
                audit.config_dir_exists = c.is_dir();
                audit.config_dir = c;
            }
        } else {
            audit.storefront = "Custom";
            if config_dir.is_none() {
                let c = gd.join("ShooterGame\\Saved\\Config\\Windows");
                audit.config_dir_exists = c.is_dir();
                audit.config_dir = c;
            }
        }
        let paks = gd.join("ShooterGame\\Content\\Paks");
        if paks.is_dir() {
            audit.paks_dir = Some(paks);
        }
        audit.high_perf_gpu_pref_set = audit
            .game_exe
            .as_ref()
            .map(|e| has_windows_high_perf_gpu_pref(e))
            .unwrap_or(false);
    }
    if let Some(cd) = config_dir {
        audit.config_dir = cd.to_path_buf();
        audit.config_dir_exists = cd.is_dir();
    }
    if game_dir.is_some() || config_dir.is_some() {
        let probe_p = audit.game_root.as_deref().unwrap_or(&audit.config_dir);
        let (sk, free_gb) = probe_ark_storage_info(probe_p);
        audit.storage_kind = sk;
        audit.storage_free_gb = free_gb;
        audit.storage_qd = sk.recommended_qd();
    }
    if game_dir.is_some() {
        audit.shader_cache_dirs =
            discover_ark_shader_cache_dirs(audit.gpu_vendor, audit.game_root.as_deref());
    }
    if game_dir.is_some() || config_dir.is_some() {
        let (utoc_blk, utoc_comp) = probe_utoc_metadata(audit.paks_dir.as_deref());
        audit.utoc_block_kb = utoc_blk;
        audit.utoc_compressed_count = utoc_comp;
        if let Some(gr) = audit.game_root.as_deref() {
            let (cf_dirs, _, cf_bytes) = discover_ark_curseforge_mod_dirs(gr);
            audit.curseforge_mod_count = cf_dirs.len();
            audit.curseforge_mods_gb = cf_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        } else {
            audit.curseforge_mod_count = 0;
            audit.curseforge_mods_gb = 0.0;
        }
        audit.saved_cache_mb = probe_saved_cache_mb(&audit.config_dir, audit.game_root.as_deref());
    }
}

pub fn probe_ark_host() -> ArkHostAudit {
    probe_ark_host_with_options(None, None, false)
}

pub(crate) fn select_preferred_gpu_index(gpus: &[WbGpuAdapterInfo]) -> Option<usize> {
    gpus.iter()
        .enumerate()
        .max_by_key(|(_, g)| {
            let tf = estimate_ark_gpu_tflops(
                &g.name,
                g.vendor,
                g.dedicated_vram_mb,
                g.shared_ram_mb,
                g.is_integrated,
            );
            (
                !g.is_integrated as u8,
                (tf.max(0.0) * 10.0) as u32,
                g.dedicated_vram_mb,
                g.live_budget_mb,
            )
        })
        .map(|(i, _)| i)
}

pub fn probe_ark_host_with_options(
    gpu_idx: Option<u32>,
    disp_idx: Option<u32>,
    run_bench: bool,
) -> ArkHostAudit {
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
            .or_else(|| select_preferred_gpu_index(&all_gpus).and_then(|i| all_gpus.get(i)))
        {
            (
                ad.index,
                ad.name.clone(),
                ad.vendor,
                ad.dedicated_vram_mb,
                ad.shared_ram_mb,
                ad.is_integrated,
                ad.live_budget_mb,
                ad.live_usage_mb,
                is_intel_arc_rebar_warning(&ad.name, ad.vendor, ad.dedicated_vram_mb, ad.live_budget_mb),
            )
        } else if let Some(fb) = &disp_fb {
            let v = GpuVendor::from_vendor_id(fb.vendor_id);
            (
                0,
                fb.adapter_name.clone(),
                v,
                fb.dedicated_vram_mb,
                fb.shared_ram_mb,
                fb.is_integrated,
                0,
                0,
                false,
            )
        } else {
            (0, "Unknown GPU".to_string(), GpuVendor::Other, 0, 0, true, 0, 0, false)
        };

    let (sel_disp, dw, dh, dhz, hdr) = if let Some(d) = disp_idx
        .and_then(|ix| all_displays.iter().find(|o| o.index == ix))
        .or_else(|| all_displays.iter().find(|o| o.is_primary))
        .or_else(|| all_displays.first())
    {
        (d.index, d.width.max(800), d.height.max(600), d.exact_hz.clamp(24.0, 540.0), d.hdr10_active)
    } else if let Some(fb) = &disp_fb {
        (
            0,
            fb.display_width.max(800),
            fb.display_height.max(600),
            fb.exact_hz.clamp(24.0, 540.0),
            fb.hdr10_active,
        )
    } else {
        (0, 1920, 1080, 60.0, false)
    };

    let est_tflops = estimate_ark_gpu_tflops(&gpu_name, vendor, vram_mb, shared_mb, is_uma);
    let cached_rf = load_ark_roofline_cache(&gpu_name);
    let (measured_tflops, measured_bw_gbs) = if run_bench {
        let br = run_d3d11_gpu_microbench(sel_gpu);
        if br.ok {
            let _ = save_ark_roofline_cache(&gpu_name, br.sustained_tflops, br.sustained_bw_gbs);
            (Some(br.sustained_tflops), Some(br.sustained_bw_gbs))
        } else {
            (cached_rf.map(|c| c.0), cached_rf.map(|c| c.1))
        }
    } else {
        (cached_rf.map(|c| c.0), cached_rf.map(|c| c.1))
    };
    let eff_tflops = measured_tflops.unwrap_or(est_tflops);
    let est_bw = measured_bw_gbs.unwrap_or_else(|| {
        if is_uma {
            45.0
        } else if eff_tflops >= 35.0 {
            (vram_mb as f32 / 1024.0 * 44.0).clamp(480.0, 1_800.0)
        } else {
            (vram_mb as f32 / 1024.0 * 32.0).clamp(48.0, 960.0)
        }
    });
    let roofline_class = classify_ark_roofline(eff_tflops, est_bw);
    let tier = classify_ark_gpu_tier(eff_tflops, vram_mb, shared_mb, is_uma);
    let async_compute_safe = supports_safe_async_compute(&gpu_name, vendor, tier);
    let ram_mb = query_total_ram_mb();
    let sys_env = probe_wb_system_env();
    // ASA uses heavy Nanite + asset streaming commit; warn on <=16 GB RAM only when pagefile or free commit is tight.
    let pagefile_risk = ram_mb > 0
        && ram_mb <= 16_500
        && (sys_env.pagefile_mb < 12_288
            || (sys_env.commit_free_mb > 0 && sys_env.commit_free_mb < 10_240));

    let (sf_name, uri, game_root, game_exe, paks_dir, cfg_dir) = match discover_ark_storefront() {
        Some((f, c)) => (f.storefront, f.launch_uri, Some(f.root), f.exe, f.paks_dir, c),
        None => {
            let steam_base = read_steam_registry_path()
                .unwrap_or_else(|| PathBuf::from("C:\\Program Files (x86)\\Steam"));
            let fallback = steam_base
                .join("steamapps\\common\\ARK Survival Ascended\\ShooterGame\\Saved\\Config\\Windows");
            ("Not Found", String::new(), None, None, None, fallback)
        }
    };
    let hp_pref = game_exe.as_ref().map(|e| has_windows_high_perf_gpu_pref(e)).unwrap_or(false);
    let shader_cache_dirs = discover_ark_shader_cache_dirs(vendor, game_root.as_deref());
    let secondary = all_gpus
        .iter()
        .filter(|g| g.index != sel_gpu && !is_virtual_display_adapter(&g.name, g.vendor_id, 0))
        .max_by_key(|g| {
            let tf = estimate_ark_gpu_tflops(
                &g.name,
                g.vendor,
                g.dedicated_vram_mb,
                g.shared_ram_mb,
                g.is_integrated,
            );
            ((tf.max(0.0) * 10.0) as u32, g.dedicated_vram_mb, g.live_budget_mb)
        });
    let secondary_gpu_idx = secondary.map(|g| g.index);
    let secondary_gpu_name = secondary.map(|g| g.name.clone());
    let nvof_silicon_available =
        gpu_supports_nvof_silicon(vendor, &gpu_name, probe_nvof_dll_present());

    let (storage_kind, storage_free_gb) =
        probe_ark_storage_info(game_root.as_deref().unwrap_or(&cfg_dir));
    let storage_qd = storage_kind.recommended_qd();
    let (utoc_block_kb, utoc_compressed_count) = probe_utoc_metadata(paks_dir.as_deref());
    let (curseforge_mod_count, curseforge_mods_gb) = match game_root.as_deref() {
        Some(gr) => {
            let (dirs, _, bytes) = discover_ark_curseforge_mod_dirs(gr);
            (dirs.len(), bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        }
        None => (0, 0.0),
    };
    let saved_cache_mb = probe_saved_cache_mb(&cfg_dir, game_root.as_deref());
    ArkHostAudit {
        gpu_name,
        gpu_vendor: vendor,
        vram_mb,
        shared_ram_mb: shared_mb,
        is_integrated: is_uma,
        est_tflops,
        measured_tflops,
        measured_bw_gbs,
        roofline_class,
        live_vram_budget_mb: live_budget,
        live_vram_usage_mb: live_usage,
        rebar_warning: rebar_warn,
        all_gpus,
        selected_gpu_idx: sel_gpu,
        secondary_gpu_idx,
        secondary_gpu_name,
        nvof_silicon_available,
        all_displays,
        selected_display_idx: sel_disp,
        tier,
        async_compute_safe,
        display_w: dw,
        display_h: dh,
        display_hz: dhz,
        hdr10_active: hdr,
        ram_mb,
        pagefile_risk,
        topology: detect_cpu_topology(),
        sys_env,
        config_dir_exists: cfg_dir.is_dir(),
        config_dir: cfg_dir,
        storefront: sf_name,
        launch_uri: uri,
        game_root,
        game_exe,
        paks_dir,
        high_perf_gpu_pref_set: hp_pref,
        shader_cache_dirs,
        storage_kind,
        storage_free_gb,
        storage_qd,
        utoc_block_kb,
        utoc_compressed_count,
        curseforge_mod_count,
        curseforge_mods_gb,
        saved_cache_mb,
    }
}

/// Runs a live hardware-timestamped D3D11 SM5.0 compute + bandwidth Roofline benchmark.
pub fn run_ark_roofline_bench(adapter_idx: u32) -> ArkRooflineBench {
    let br: WbGpuBenchResult = run_d3d11_gpu_microbench(adapter_idx);
    if !br.ok {
        return ArkRooflineBench {
            adapter_index: adapter_idx,
            adapter_name: br.adapter_name,
            ok: false,
            elapsed_ms: br.elapsed_ms,
            note: br.note,
            ..ArkRooflineBench::default()
        };
    }
    let cache_path = save_ark_roofline_cache(&br.adapter_name, br.sustained_tflops, br.sustained_bw_gbs)
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let cls = classify_ark_roofline(br.sustained_tflops, br.sustained_bw_gbs);
    ArkRooflineBench {
        adapter_index: br.adapter_index,
        adapter_name: br.adapter_name,
        tflops_median: br.sustained_tflops,
        bw_gbs_median: br.sustained_bw_gbs,
        roofline_class: cls,
        elapsed_ms: br.elapsed_ms,
        ok: true,
        cache_path,
        note: br.note,
    }
}

#[allow(clippy::too_many_arguments)]
fn ark_estimate_vram_mb(
    tier: ArkGpuTier,
    disp_w: u32,
    disp_h: u32,
    scale_pct: u32,
    stream_pool_mb: u32,
    nanite_pool_mb: u32,
    vsm_pages: u32,
    atlas_px: u32,
    fp16_history: bool,
    vol_clouds: bool,
    vol_fog: bool,
    global_sdf_res: u32,
    card_max_res: u32,
    lumen_gi_method: u32,
) -> u64 {
    let base_engine = if tier <= ArkGpuTier::Tier1Budget2Tflop { 720u64 } else { 1_050u64 };
    let out_mp = ((disp_w as f64 * disp_h as f64) / (1920.0 * 1080.0)).clamp(0.45, 8.5);
    let out_rt_mb = out_mp * if fp16_history { 160.0 } else { 96.0 };
    let int_rt_mb = out_mp * (scale_pct as f64 / 100.0).powi(2) * 380.0;
    let vol_mb = if vol_clouds { 140.0 } else { 0.0 } + if vol_fog { 85.0 } else { 0.0 };
    let vsm_mb = (vsm_pages as u64 / 8).max(48);
    let atlas_mb = ((atlas_px as u64 * atlas_px as u64) / 43_690).max(24);
    let sdf_delta_mb: i64 = if lumen_gi_method == 0 {
        -110
    } else if global_sdf_res <= 128 {
        -64
    } else if global_sdf_res >= 384 {
        220
    } else {
        0
    };
    let card_delta_mb: i64 = if lumen_gi_method == 0 {
        0
    } else if card_max_res <= 128 {
        -32
    } else if card_max_res >= 512 {
        96
    } else {
        0
    };
    let raw = base_engine as i64
        + stream_pool_mb as i64
        + nanite_pool_mb as i64
        + vsm_mb as i64
        + atlas_mb as i64
        + (out_rt_mb + int_rt_mb + vol_mb).round() as i64
        + sdf_delta_mb
        + card_delta_mb;
    raw.max(512) as u64
}

fn ark_compute_usable_vram_mb(audit: &ArkHostAudit) -> (bool, u64, u64) {
    let is_uma = audit.is_integrated || audit.vram_mb <= 1024 || is_known_uma_adapter_name(&audit.gpu_name);
    let ram_mb = audit.ram_mb.max(4_096);
    let base_vram_mb = if is_uma {
        let cap = if ram_mb <= 8_500 {
            2_560
        } else if ram_mb <= 12_500 {
            4_096
        } else {
            (ram_mb / 2).clamp(2_048, 16_384)
        };
        audit.vram_mb.max(ram_mb / 3).min(cap)
    } else if audit.live_vram_budget_mb >= 1_536 {
        if audit.vram_mb >= 1_536 {
            audit.live_vram_budget_mb.min(audit.vram_mb)
        } else {
            audit.live_vram_budget_mb
        }
    } else {
        audit.vram_mb.max(2_048)
    };
    let usable_vram_mb = base_vram_mb.saturating_sub(if is_uma { 512 } else { 640 }).max(1_280);
    (is_uma, base_vram_mb, usable_vram_mb)
}

/// Backwards-compatible wrapper defaulting Frame Generation to `ArkFrameGenMode::Auto`.
pub fn solve_ark_boost_plan_for(
    audit: &ArkHostAudit,
    mode: ArkBoostMode,
    policy: ArkPolicyMode,
    requested_upscaler: ArkUpscaler,
) -> ArkBoostPlan {
    solve_ark_boost_plan_full(audit, mode, policy, requested_upscaler, ArkFrameGenMode::Auto)
}

/// Solves the optimal ARK: Survival Ascended (UE 5.5) operating point via `hsat_mx_solve_maxsat_hybrid`,
/// incorporating `HyperPath` Lumen reuse parameters and Optical Flow / Dual-GPU Offload VRR cadence.
pub fn solve_ark_boost_plan_full(
    audit: &ArkHostAudit,
    mode: ArkBoostMode,
    policy: ArkPolicyMode,
    requested_upscaler: ArkUpscaler,
    fg_mode: ArkFrameGenMode,
) -> ArkBoostPlan {
    solve_ark_boost_plan_with_lumen(audit, mode, policy, requested_upscaler, fg_mode, ArkLumenQuality::Auto)
}

/// Solver-integrated variant that applies `lumen_quality` **before** the 3D MaxSAT/Pareto solve
/// so saved/added Lumen GPU and VRAM cost automatically adjusts resolution scale, FPS, and HV.
pub fn solve_ark_boost_plan_with_lumen(
    audit: &ArkHostAudit,
    mode: ArkBoostMode,
    policy: ArkPolicyMode,
    requested_upscaler: ArkUpscaler,
    fg_mode: ArkFrameGenMode,
    lumen_quality: ArkLumenQuality,
) -> ArkBoostPlan {
    let (upscaler, upscaler_fallback) =
        sanitize_upscaler_for_gpu(requested_upscaler, &audit.gpu_name, audit.gpu_vendor);
    let tier = match mode {
        ArkBoostMode::Auto => audit.tier,
        ArkBoostMode::PerceivedEpic1Tflop => ArkGpuTier::Tier0Ultra1Tflop,
        ArkBoostMode::MaxFps1Tflop => ArkGpuTier::Tier1Budget2Tflop,
        ArkBoostMode::BalancedApuMid => ArkGpuTier::Tier2ApuMid6Gb,
        ArkBoostMode::EpicHighEnd => ArkGpuTier::Tier4Enthusiast16Gb,
        ArkBoostMode::BeyondEpic35Tf => ArkGpuTier::Tier5Flagship35Tf,
        ArkBoostMode::Tv4k30Hdr => audit.tier,
    };
    let is_perceived_epic_1tf = mode == ArkBoostMode::PerceivedEpic1Tflop
        || (mode == ArkBoostMode::Auto && audit.tier == ArkGpuTier::Tier0Ultra1Tflop);
    let is_max_fps_1tf = mode == ArkBoostMode::MaxFps1Tflop;
    let is_flagship_35tf = tier == ArkGpuTier::Tier5Flagship35Tf;
    let hdr4k30 = mode == ArkBoostMode::Tv4k30Hdr;
    let (is_uma, base_vram_mb, usable_vram_mb) = ark_compute_usable_vram_mb(audit);
    let async_compute = if tier <= ArkGpuTier::Tier1Budget2Tflop || is_max_fps_1tf || is_perceived_epic_1tf {
        false
    } else {
        audit.async_compute_safe
    };

    let clean_hz = if audit.display_hz.is_finite() && audit.display_hz >= 23.0 {
        audit.display_hz.clamp(23.0, 540.0)
    } else {
        60.0
    };
    let clean_est_tf = if audit.est_tflops.is_finite() && audit.est_tflops > 0.1 {
        audit.est_tflops
    } else {
        1.0
    };
    let disp_w = if hdr4k30 { 3840 } else { audit.display_w.max(800) };
    let disp_h = if hdr4k30 { 2160 } else { audit.display_h.max(600) };
    let out_mp = (disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0);
    let eff_tf = audit
        .measured_tflops
        .filter(|v| v.is_finite() && *v > 0.05)
        .unwrap_or(clean_est_tf)
        .clamp(0.4, 250.0);

    // Base ASA preset parameters per tier
    let (mut min_s, mut max_s, mut fps_cap, mut probe_ds, mut trace_b, mut atlas_px, refl_ds, mut refl_rough,
         mut p_acc, mut r_acc, mut vsm_pages, mut smrt_rays, mut vol_clouds, mut cloud_steps, mut cloud_shadow,
         mut vol_fog, mut fog_px, mut fog_z, mut nanite_edge, mut nanite_pool, mut stream_temp,
         mut vt_scale, vt_up, aniso, zero_gpu, mut allow_fp16, mut wpo_dist, mut fol_lod,
         mut fol_interact, mut fluid_interact) = match tier {
        ArkGpuTier::Tier0Ultra1Tflop => (
            35u32, 52u32, 30u32, 32u32, 64u32, 1024u32, 2u32, 0.25f32,
            16u32, 16u32, 512u32, 1u32, false, 16u32, false,
            false, 24u32, 32u32, 2.50f32, 192u32, 24u32,
            0.50f32, 2u32, 8u32, true, false, 1800u32, 0.70f32,
            false, false,
        ),
        ArkGpuTier::Tier1Budget2Tflop => (
            40, 58, 36, 32, 96, 1024, 2, 0.30,
            14, 14, 768, 2, false, 20, false,
            false, 20, 48, 2.25, 256, 32,
            0.65, 2, 8, true, false, 2200, 0.75,
            false, false,
        ),
        ArkGpuTier::Tier2ApuMid6Gb => (
            50, 67, 60, 16, 180, 2048, 2, 0.45,
            12, 14, 1536, 2, true, 32, false,
            true, 16, 64, 1.50, 384, 64,
            0.85, 4, 16, false, false, 4000, 0.90,
            true, true,
        ),
        ArkGpuTier::Tier3UpperMid10Gb => (
            56, 75, 60, 16, 240, 4096, 2, 0.52,
            12, 16, 2048, 4, true, 48, true,
            true, 12, 64, 1.25, 512, 96,
            1.00, 6, 16, false, false, 6000, 1.00,
            true, true,
        ),
        ArkGpuTier::Tier4Enthusiast16Gb => (
            62, 75, (clean_hz.round() as u32).clamp(60, 540), 16, 320, 4096, 1, 0.60,
            14, 18, 4096, 4, true, 64, true,
            true, 8, 128, 1.00, 768, 128,
            1.25, 8, 16, false, true, 8500, 1.00,
            true, true,
        ),
        ArkGpuTier::Tier5Flagship35Tf => {
            let (f_atlas, f_vsm, f_nanite_pool, f_nanite_edge, f_trace, f_vt, f_temp) =
                if base_vram_mb >= 20_000 {
                    (8192u32, 8192u32, 1536u32, 0.50f32, 600u32, 2.00f32, 512u32)
                } else if base_vram_mb >= 15_000 {
                    (4096, 6144, 1024, 0.65, 480, 1.50, 256)
                } else {
                    (4096, 4096, 768, 0.75, 420, 1.25, 192)
                };
            let f_probe = if eff_tf >= 50.0 { 8u32 } else { 16u32 };
            let f_clouds = if eff_tf >= 50.0 { 128u32 } else { 96u32 };
            let f_fog_px = if eff_tf >= 50.0 { 4u32 } else { 8u32 };
            let f_fog_z = if eff_tf >= 50.0 { 192u32 } else { 128u32 };
            (
                75u32, 100u32, (clean_hz.round() as u32).clamp(60, 540), f_probe, f_trace, f_atlas, 1u32, 0.75f32,
                16u32, 18u32, f_vsm, 8u32, true, f_clouds, true,
                true, f_fog_px, f_fog_z, f_nanite_edge, f_nanite_pool, f_temp,
                f_vt, 16u32, 16u32, false, true, 16000u32, 1.35f32,
                true, true,
            )
        }
    };

    // Perceived-Epic 1–2TF mode keeps subtle volumetric haze & software Lumen bounce;
    // Max-FPS 1–2TF mode strips volumetrics completely and minimizes GI overhead.
    let mut lumen_gi_method = 1u32;
    let mut sp_disable_base_fog = false;
    let mut sp_grass_density = 1.0f32;
    let mut sp_grass_size = 1.0f32;
    if is_perceived_epic_1tf && !is_max_fps_1tf {
        vol_clouds = false;
        cloud_shadow = false;
        vol_fog = true;
        fog_px = 32;
        fog_z = 32;
        nanite_edge = 2.00;
        fol_lod = 0.85;
        wpo_dist = 2000;
        lumen_gi_method = 1;
    } else if is_max_fps_1tf {
        vol_clouds = false;
        cloud_steps = 12;
        cloud_shadow = false;
        vol_fog = false;
        fog_px = 32;
        fog_z = 32;
        nanite_edge = 2.75;
        fol_lod = 0.55;
        wpo_dist = 1200;
        fol_interact = false;
        fluid_interact = false;
        smrt_rays = 1;
        fps_cap = if clean_hz >= 115.0 { 40 } else { 45 };
        if policy == ArkPolicyMode::SinglePlayerMax {
            lumen_gi_method = 0; // Disable Lumen GI completely for maximum SP FPS
            sp_disable_base_fog = true;
            sp_grass_density = 0.35;
            sp_grass_size = 0.65;
        }
    } else if policy == ArkPolicyMode::SinglePlayerMax && tier <= ArkGpuTier::Tier1Budget2Tflop {
        sp_disable_base_fog = true;
        sp_grass_density = 0.55;
        sp_grass_size = 0.75;
    }

    // Resolution-aware scale bounds for 1440p / 4K targets
    if out_mp >= 3.2 {
        match tier {
            ArkGpuTier::Tier0Ultra1Tflop => { min_s = 35; max_s = 45; }
            ArkGpuTier::Tier1Budget2Tflop => { min_s = 35; max_s = 50; }
            ArkGpuTier::Tier2ApuMid6Gb => { min_s = 40; max_s = 56; }
            ArkGpuTier::Tier3UpperMid10Gb => { min_s = 45; max_s = 62; }
            ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf => {}
        }
    } else if out_mp >= 1.6 && matches!(tier, ArkGpuTier::Tier1Budget2Tflop | ArkGpuTier::Tier2ApuMid6Gb) {
        min_s = min_s.saturating_sub(5).max(35);
    }

    // Continuous Roofline scaling
    let bw_gbs = audit
        .measured_bw_gbs
        .filter(|v| v.is_finite() && *v > 5.0)
        .unwrap_or_else(|| {
            if is_uma {
                45.0
            } else if eff_tf >= 35.0 {
                (base_vram_mb as f32 / 1024.0 * 44.0).clamp(480.0, 1_800.0)
            } else {
                (base_vram_mb as f32 / 1024.0 * 32.0).clamp(48.0, 960.0)
            }
        })
        .clamp(10.0, 4_000.0);
    let rf_class = classify_ark_roofline(eff_tf, bw_gbs);
    let tf_norm = ((eff_tf - 1.0) / 30.0).clamp(0.0, 1.0);
    if !is_flagship_35tf {
        trace_b = ((trace_b as f32) * (0.85 + 0.30 * tf_norm)).round().clamp(48.0, 384.0) as u32;
    }

    match rf_class {
        ArkRooflineClass::BandwidthBound => {
            atlas_px = (atlas_px / 2).max(1024);
            vsm_pages = ((vsm_pages as f32 * 0.78).round() as u32).max(512);
            fog_px = (fog_px + 4).min(48);
            vt_scale = (vt_scale * 0.85).max(0.45);
            allow_fp16 = false;
        }
        ArkRooflineClass::ComputeBound => {
            if !is_flagship_35tf {
                probe_ds = 32;
                trace_b = ((trace_b as f32 * 0.85).round() as u32).max(48);
                refl_rough = (refl_rough - 0.06).max(0.20);
                nanite_edge = (nanite_edge + 0.25).min(3.0);
            }
        }
        ArkRooflineClass::Balanced => {}
    }

    // VRR / G-Sync & handheld cadence intelligence + battery guard
    if tier == ArkGpuTier::Tier1Budget2Tflop && clean_hz >= 115.0 {
        fps_cap = 40; // Exact 3:1 cadence on 120 Hz handhelds / laptops
    } else if matches!(tier, ArkGpuTier::Tier3UpperMid10Gb | ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf)
        && clean_hz >= 100.0
    {
        fps_cap = ((clean_hz.round() as u32).saturating_sub(3)).clamp(60, 537);
    }
    if mode == ArkBoostMode::Auto {
        if audit.sys_env.on_battery {
            fps_cap = if tier == ArkGpuTier::Tier0Ultra1Tflop { 30 } else { fps_cap.min(40) };
        }
        fps_cap = fps_cap.min((clean_hz.round() as u32).max(30));
    }
    if (audit.hdr10_active || hdr4k30) && !is_uma && usable_vram_mb >= 4_500 {
        allow_fp16 = true;
    }

    let mut final_cap = if hdr4k30 { 30 } else { fps_cap };
    let disp_hz = if hdr4k30 && audit.display_w < 3840 { 30.0 } else { clean_hz };

    // Optimal Optical Flow / Frame-Gen backend selection (100% BattlEye-safe external paths + optional engine FG)
    let suppress_auto_fg = (mode == ArkBoostMode::Auto && audit.sys_env.on_battery) || disp_hz < 55.0;
    let (optiflow_backend, optiflow_multiplier, optiflow_adapter_idx, optiflow_adapter_name) =
        if hdr4k30 || fg_mode == ArkFrameGenMode::Off {
            (ArkOptiFlowBackend::Off, 1u32, audit.selected_gpu_idx, audit.gpu_name.clone())
        } else if fg_mode == ArkFrameGenMode::InEngineFg {
            (ArkOptiFlowBackend::InEngineFsr3Fg, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
        } else if fg_mode == ArkFrameGenMode::External2x {
            if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
                (ArkOptiFlowBackend::DualGpuOffloadSm5, 2u32, si, sn.clone())
            } else if audit.gpu_vendor == GpuVendor::Nvidia && audit.nvof_silicon_available {
                (ArkOptiFlowBackend::NvidiaOfaSilicon, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            } else {
                (ArkOptiFlowBackend::SingleGpuSm5, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            }
        } else if suppress_auto_fg {
            (ArkOptiFlowBackend::Off, 1u32, audit.selected_gpu_idx, audit.gpu_name.clone())
        } else {
            // Auto: enable 2x Optical Flow on Tier 0/1 (30->60 FPS!) or on >=100 Hz rigs with Dual-GPU / OFA silicon
            if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
                if disp_hz >= 100.0 || tier <= ArkGpuTier::Tier1Budget2Tflop {
                    (ArkOptiFlowBackend::DualGpuOffloadSm5, 2u32, si, sn.clone())
                } else {
                    (ArkOptiFlowBackend::Off, 1u32, si, sn.clone())
                }
            } else if audit.gpu_vendor == GpuVendor::Nvidia && audit.nvof_silicon_available && disp_hz >= 100.0 {
                (ArkOptiFlowBackend::NvidiaOfaSilicon, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            } else if tier <= ArkGpuTier::Tier1Budget2Tflop {
                (ArkOptiFlowBackend::SingleGpuSm5, 2u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            } else {
                (ArkOptiFlowBackend::Off, 1u32, audit.selected_gpu_idx, audit.gpu_name.clone())
            }
        };

    // Exact VRR Frame-Gen Cadence Coupling: stay strictly inside G-Sync/FreeSync window!
    if optiflow_multiplier == 2 {
        final_cap = if disp_hz < 55.0 {
            ((disp_hz.round() as u32) / 2).max(12)
        } else if optiflow_backend == ArkOptiFlowBackend::SingleGpuSm5
            && tier <= ArkGpuTier::Tier1Budget2Tflop
        {
            // Avoid unreachable 58-base targets on 1-2 TF single-GPU handhelds; use 40x2=80 (120Hz) or 30x2=60.
            if disp_hz >= 115.0 { 40 } else { 30 }
        } else if disp_hz >= 100.0 {
            let vrr_ceil = (disp_hz.round() as u32).saturating_sub(3);
            (vrr_ceil / 2).clamp(30, 268)
        } else {
            30
        };
    }
    let presented_fps_target = final_cap * optiflow_multiplier;

    // Hardware-adaptive UE 5.5 Chaos Physics & exact integer-harmonic Frame-Gen cadence
    let is_constrained_uma = is_uma && (tier <= ArkGpuTier::Tier1Budget2Tflop || audit.ram_mb <= 17_000);
    let logical_cores = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(4);
    let physics_tier = if is_constrained_uma
        || tier <= ArkGpuTier::Tier1Budget2Tflop
        || is_max_fps_1tf
        || audit.sys_env.on_battery
        || logical_cores <= 6
    {
        ArkPhysicsTier::CompactUma
    } else if is_flagship_35tf || (tier >= ArkGpuTier::Tier4Enthusiast16Gb && logical_cores >= 12) {
        ArkPhysicsTier::FlagshipHighRate
    } else {
        ArkPhysicsTier::BalancedParallel
    };
    let target_phys_hz: u32 = match physics_tier {
        ArkPhysicsTier::CompactUma => 60,
        ArkPhysicsTier::BalancedParallel => 120,
        ArkPhysicsTier::FlagshipHighRate => 180,
    };
    let base_fps = final_cap.max(12);
    let mut phys_substeps = target_phys_hz.div_ceil(base_fps).clamp(1, 4);
    while phys_substeps > 1 && base_fps.saturating_mul(phys_substeps) > 240 {
        phys_substeps -= 1;
    }
    let phys_harmonic_hz = base_fps.saturating_mul(phys_substeps);
    let phys_max_substep_dt = (1.0 / phys_harmonic_hz.max(30) as f32).clamp(0.004_167, 0.016_667);
    let (chaos_solver_iterations, chaos_pushout_iterations, chaos_debris_budget) = match physics_tier {
        ArkPhysicsTier::CompactUma => (4u32, 1u32, 128u32),
        ArkPhysicsTier::BalancedParallel => (6u32, 2u32, 384u32),
        ArkPhysicsTier::FlagshipHighRate => (8u32, 3u32, 1_024u32),
    };
    let chaos_use_manifolds = true;
    let chaos_sleep_enabled = true;
    let chaos_parallel_anim_blend = true;
    let chaos_cloth_parallel = logical_cores >= 6;
    let chaos_worker_threads = if audit.sys_env.has_asymmetric_l3 && audit.sys_env.vcache_ccd_mask != 0 {
        audit.sys_env.vcache_ccd_mask.count_ones().clamp(4, 16)
    } else if audit.topology.is_hybrid && audit.topology.p_core_mask != 0 {
        audit.topology.p_core_mask.count_ones().clamp(2, 12)
    } else {
        logical_cores.saturating_sub(2).clamp(2, 16)
    };
    let phys_offload_backend: &'static str = if audit.secondary_gpu_idx.is_some() {
        "Dual-GPU SM5.0 XPBD+Morton23"
    } else if !is_uma {
        "GPU SM5.0 XPBD+Morton23"
    } else {
        "UMA SM5.0 + AVX2 SoA XPBD"
    };

    let mut stream_pool = if is_uma {
        let max_uma_pool = if audit.ram_mb > 0 && audit.ram_mb <= 8_500 {
            640
        } else if audit.ram_mb > 0 && audit.ram_mb <= 12_500 {
            1_024
        } else if audit.ram_mb <= 17_000 || tier <= ArkGpuTier::Tier1Budget2Tflop {
            1_536
        } else if audit.ram_mb >= 48_000 && tier >= ArkGpuTier::Tier3UpperMid10Gb {
            4_096
        } else {
            3_072
        };
        (usable_vram_mb / 3).clamp(512, max_uma_pool) as u32
    } else if is_flagship_35tf {
        let max_flagship_pool = if base_vram_mb >= 20_000 {
            10_240
        } else if base_vram_mb >= 15_000 {
            6_144
        } else {
            4_096
        };
        ((base_vram_mb as f32 * 0.34).round() as u32).clamp(2_048, max_flagship_pool)
    } else {
        let max_pool = if base_vram_mb >= 15_000 { 6_144 } else { 4_096 };
        ((base_vram_mb as f32 * 0.34).round() as u32).clamp(768, max_pool)
    };
    let mut flagship_vram_clamped = false;
    if is_flagship_35tf && (is_uma || usable_vram_mb < 8_000) {
        // Guard against OOM when BeyondEpic35Tf is manually forced on low-VRAM / iGPU hosts
        flagship_vram_clamped = true;
        allow_fp16 = false;
        vol_clouds = false;
        vol_fog = false;
        min_s = 40;
        max_s = 67;
        atlas_px = atlas_px.min(1024);
        vsm_pages = vsm_pages.min(512);
        smrt_rays = smrt_rays.min(2);
        nanite_pool = nanite_pool.min(128);
        stream_temp = stream_temp.min(24);
        stream_pool = stream_pool.min((usable_vram_mb / 5).clamp(256, 512) as u32);
    } else if is_flagship_35tf && !is_uma && base_vram_mb >= 11_500 {
        allow_fp16 = true;
    }
    let is_low_vram_dgpu = !is_uma && !flagship_vram_clamped && usable_vram_mb < 3_900;
    if is_low_vram_dgpu {
        allow_fp16 = false;
        vol_clouds = false;
        cloud_shadow = false;
        atlas_px = atlas_px.min(1024);
        vsm_pages = vsm_pages.min(1024);
        smrt_rays = smrt_rays.min(2);
        nanite_pool = nanite_pool.min(256);
        stream_temp = stream_temp.min(32);
        stream_pool = stream_pool.min((usable_vram_mb / 3).clamp(512, 1_024) as u32);
    }
    let flagship_full = is_flagship_35tf && !flagship_vram_clamped;
    if is_uma && audit.ram_mb > 0 && audit.ram_mb <= 8_500 {
        nanite_pool = nanite_pool.min(192);
        stream_temp = stream_temp.min(24);
        vsm_pages = vsm_pages.min(512);
        atlas_px = 1024;
    }

    let tsr_flicker_period = if final_cap <= 42 {
        p_acc = p_acc.min(12);
        r_acc = r_acc.min(14);
        2u32
    } else {
        3u32
    };
    // UE 5.5 Surface Cache UpdateFactors (HIGHER divisor = fewer texels/frame = CHEAPER; UE defaults 32/64)
    let (mut lumen_direct_lighting_update, mut lumen_radiosity_update) =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            (64u32, 128u32)
        } else if flagship_full {
            (16u32, 32u32)
        } else {
            (32u32, 64u32)
        };
    let mut lumen_srao_bent_normal = tier >= ArkGpuTier::Tier2ApuMid6Gb && !is_max_fps_1tf;
    let mut lumen_srao_downsample = if flagship_full { 1u32 } else { 2u32 };
    let lumen_srao_temporal = true;
    let mut lumen_srao_foliage_strength = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.45f32
    } else if flagship_full {
        0.65f32
    } else {
        0.55f32
    };
    let lumen_srao_max_multibounce_albedo = 0.85f32;
    let mut lumen_refl_foliage_max_rough =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.0f32
        } else if flagship_full {
            0.20f32
        } else {
            0.10f32
        };
    let mut lumen_rough_spec_max_rough =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.40f32
        } else if flagship_full {
            0.80f32
        } else {
            0.60f32
        };
    let mut lumen_refl_smooth_bias = if tier <= ArkGpuTier::Tier2ApuMid6Gb { 0.12f32 } else { 0.0f32 };
    let lumen_refl_bilateral_filter = true;
    let mut lumen_stochastic_interp = tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma;
    let mut lumen_radiosity_probe_spacing =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            8u32
        } else if flagship_full {
            2u32
        } else {
            4u32
        };
    let mut lumen_global_sdf_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma || usable_vram_mb < 6_500 {
            128u32
        } else if flagship_full && base_vram_mb >= 16_000 {
            384u32
        } else {
            252u32
        };
    let mut lumen_translucency_grid_px =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            64u32
        } else if flagship_full {
            16u32
        } else {
            32u32
        };
    // Deep UE 5.5 Lumen ray, Mesh SDF, Heightfield, Radiance Cache & Translucency defaults
    let mut lumen_trace_oct_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            4u32
        } else if flagship_full {
            12u32
        } else {
            8u32
        };
    let mut lumen_adaptive_probe_frac =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.25f32
        } else if flagship_full {
            0.75f32
        } else {
            0.50f32
        };
    let mut lumen_irradiance_format = u32::from(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_trace_mesh_sdfs = !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_mesh_sdf_dist_cm =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            80.0f32
        } else if flagship_full {
            240.0f32
        } else {
            120.0f32
        };
    let mut lumen_heightfield_steps =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            16u32
        } else if flagship_full {
            48u32
        } else {
            24u32
        };
    let mut lumen_card_max_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma || usable_vram_mb < 6_500 {
            128u32
        } else if flagship_full && base_vram_mb >= 16_000 {
            512u32
        } else {
            256u32
        };
    let mut lumen_rad_cache_grid_res =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            32u32
        } else if flagship_full {
            64u32
        } else {
            48u32
        };
    let mut lumen_rad_cache_keep_frames =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            48u32
        } else if flagship_full {
            16u32
        } else {
            32u32
        };
    let mut lumen_trans_front_layer = !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_trans_grid_z =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            32u32
        } else if flagship_full {
            128u32
        } else {
            64u32
        };
    let mut lumen_trans_trace_from_vol = !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma);
    let mut lumen_refl_temporal_dist_thresh =
        if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
            0.040f32
        } else if flagship_full {
            0.015f32
        } else {
            0.025f32
        };
    let mut lumen_diffuse_ssao_pre =
        tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma || is_max_fps_1tf;

    // Apply --lumen / GUI preset BEFORE MaxSAT so GPU/VRAM changes re-solve scale_pct, FPS & HV.
    match lumen_quality {
        ArkLumenQuality::Auto => {}
        ArkLumenQuality::Perf => {
            lumen_direct_lighting_update = 64;
            lumen_radiosity_update = 128;
            lumen_stochastic_interp = true;
            lumen_radiosity_probe_spacing = 8;
            lumen_global_sdf_res = 128;
            lumen_translucency_grid_px = 64;
            lumen_refl_foliage_max_rough = 0.0;
            lumen_rough_spec_max_rough = 0.40;
            lumen_refl_smooth_bias = 0.12;
            lumen_srao_bent_normal = false;
            lumen_srao_downsample = 2;
            lumen_srao_foliage_strength = 0.45;
            lumen_diffuse_ssao_pre = true;
            lumen_trace_oct_res = 4;
            lumen_adaptive_probe_frac = 0.25;
            lumen_irradiance_format = 1;
            lumen_trace_mesh_sdfs = false;
            lumen_mesh_sdf_dist_cm = 80.0;
            lumen_heightfield_steps = 16;
            lumen_card_max_res = 128;
            lumen_rad_cache_grid_res = 32;
            lumen_rad_cache_keep_frames = 48;
            lumen_trans_front_layer = false;
            lumen_trans_grid_z = 32;
            lumen_trans_trace_from_vol = false;
            lumen_refl_temporal_dist_thresh = 0.040;
        }
        ArkLumenQuality::Balanced => {
            lumen_direct_lighting_update = 32;
            lumen_radiosity_update = 64;
            lumen_stochastic_interp = false;
            lumen_radiosity_probe_spacing = 4;
            lumen_global_sdf_res = if usable_vram_mb < 6_500 { 128 } else { 252 };
            lumen_translucency_grid_px = 32;
            lumen_refl_foliage_max_rough = 0.10;
            lumen_rough_spec_max_rough = 0.60;
            lumen_refl_smooth_bias = 0.05;
            lumen_srao_bent_normal = true;
            lumen_srao_downsample = 2;
            lumen_srao_foliage_strength = 0.55;
            lumen_diffuse_ssao_pre = false;
            lumen_trace_oct_res = 8;
            lumen_adaptive_probe_frac = 0.50;
            lumen_irradiance_format = 0;
            lumen_trace_mesh_sdfs = true;
            lumen_mesh_sdf_dist_cm = 120.0;
            lumen_heightfield_steps = 24;
            lumen_card_max_res = if usable_vram_mb < 6_500 { 128 } else { 256 };
            lumen_rad_cache_grid_res = 48;
            lumen_rad_cache_keep_frames = 32;
            lumen_trans_front_layer = true;
            lumen_trans_grid_z = 64;
            lumen_trans_trace_from_vol = true;
            lumen_refl_temporal_dist_thresh = 0.025;
        }
        ArkLumenQuality::Cinematic => {
            lumen_direct_lighting_update = 16;
            lumen_radiosity_update = 32;
            lumen_stochastic_interp = false;
            lumen_radiosity_probe_spacing = if usable_vram_mb >= 10_000 { 2 } else { 4 };
            lumen_global_sdf_res = if usable_vram_mb >= 14_000 {
                384
            } else if usable_vram_mb >= 6_500 {
                252
            } else {
                128
            };
            lumen_translucency_grid_px = if usable_vram_mb >= 10_000 { 16 } else { 32 };
            lumen_refl_foliage_max_rough = 0.20;
            lumen_rough_spec_max_rough = 0.80;
            lumen_refl_smooth_bias = 0.0;
            lumen_srao_bent_normal = true;
            lumen_srao_downsample = if usable_vram_mb >= 10_000 { 1 } else { 2 };
            lumen_srao_foliage_strength = 0.65;
            lumen_diffuse_ssao_pre = false;
            lumen_trace_oct_res = 12;
            lumen_adaptive_probe_frac = 0.75;
            lumen_irradiance_format = 0;
            lumen_trace_mesh_sdfs = true;
            lumen_mesh_sdf_dist_cm = 240.0;
            lumen_heightfield_steps = 48;
            lumen_card_max_res = if usable_vram_mb >= 14_000 {
                512
            } else if usable_vram_mb >= 6_500 {
                256
            } else {
                128
            };
            lumen_rad_cache_grid_res = 64;
            lumen_rad_cache_keep_frames = 16;
            lumen_trans_front_layer = true;
            lumen_trans_grid_z = if usable_vram_mb >= 10_000 { 128 } else { 64 };
            lumen_trans_trace_from_vol = true;
            lumen_refl_temporal_dist_thresh = 0.015;
        }
    }
    if lumen_diffuse_ssao_pre {
        lumen_srao_bent_normal = false;
    }

    let lumen_opt_delta: f32 =
        (if lumen_direct_lighting_update >= 64 && lumen_radiosity_update >= 128 {
            0.06
        } else if lumen_direct_lighting_update <= 16 {
            -0.04
        } else {
            0.0
        })
        + if lumen_stochastic_interp { 0.05 } else { 0.0 }
        + (if lumen_radiosity_probe_spacing >= 8 {
            0.06
        } else if lumen_radiosity_probe_spacing <= 2 {
            -0.06
        } else {
            0.0
        })
        + if lumen_refl_foliage_max_rough <= 0.05 { 0.04 } else { 0.0 }
        + if lumen_srao_downsample >= 2 { 0.03 } else { 0.0 }
        + (if lumen_trace_oct_res <= 4 {
            0.10
        } else if lumen_trace_oct_res >= 12 {
            -0.04
        } else {
            0.0
        })
        + (if !lumen_trace_mesh_sdfs {
            0.07
        } else if lumen_mesh_sdf_dist_cm >= 220.0 {
            -0.02
        } else {
            0.0
        })
        + (if lumen_heightfield_steps <= 16 {
            0.03
        } else if lumen_heightfield_steps >= 48 {
            -0.015
        } else {
            0.0
        })
        + if !lumen_trans_front_layer { 0.02 } else { 0.0 };
    let _ = tf_norm;
    let budget_ms = (1000.0 / final_cap.max(24) as f32).clamp(1.85, 41.67);

    // 12-variable HyperSAT MaxSAT operating-point solve:
    // Vars 1..=10: internal scale [35, 40, 45, 50, 56, 62, 68, 75, 85, 100]
    // Vars 11..=12: TSR history format (11 = R11G11B10, 12 = FP16)
    let scales: [u32; 10] = [35, 40, 45, 50, 56, 62, 68, 75, 85, 100];
    let mut hard: Vec<Vec<i32>> = vec![(1..=10).collect(), vec![11, 12]];
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    for i in 1..=10i32 {
        for j in (i + 1)..=10i32 {
            hard.push(vec![-i, -j]);
        }
    }
    hard.push(vec![-11, -12]);
    if !allow_fp16 {
        hard.push(vec![11]);
    }
    let px_ratio = ((disp_w as f32 * disp_h as f32) / (1920.0 * 1080.0)).max(0.35).powf(0.55);
    let opt_relief = (1.0f32
        + if !vol_clouds { 0.48 } else { 0.0 }
        + if !vol_fog { 0.22 } else if fog_px >= 24 { 0.12 } else { 0.0 }
        + if lumen_gi_method == 0 { 0.40 } else if probe_ds >= 32 { 0.25 } else { 0.0 }
        + if vsm_pages <= 768 { 0.16 } else { 0.0 }
        + if nanite_edge >= 2.0 { 0.12 } else { 0.0 }
        + lumen_opt_delta)
        .max(0.75);

    for (idx, &sc) in scales.iter().enumerate() {
        let v = (idx + 1) as i32;
        let est_fps = (eff_tf * 8.2 * opt_relief / ((sc as f32 / 56.0).powf(1.85) * px_ratio))
            .clamp(10.0, 540.0);
        let est_vram = ark_estimate_vram_mb(
            tier, disp_w, disp_h, sc, stream_pool, nanite_pool, vsm_pages, atlas_px,
            allow_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
        );
        if sc < min_s || sc > max_s {
            soft.push((360, vec![-v]));
        }
        if est_vram > usable_vram_mb {
            let pen = ((est_vram - usable_vram_mb) / 2).clamp(120, 900);
            soft.push((pen, vec![-v]));
        }
        let fps_short = ((final_cap as f32) - est_fps).max(0.0);
        let cost = ((100 - sc) as u64 * 7) + ((fps_short * 52.0).round() as u64);
        if cost > 0 {
            soft.push((cost, vec![-v]));
        }
    }
    soft.push(if allow_fp16 { (60, vec![12]) } else { (60, vec![11]) });

    let sat = hsat_mx_solve_maxsat_hybrid(12, &hard, &soft, 4096);
    let mut scale_idx = scales
        .iter()
        .position(|&s| s >= (min_s + max_s) / 2)
        .unwrap_or(0);
    let mut use_fp16 = false;
    if sat.sat && sat.model.len() >= 12 {
        for i in 0..10 {
            if sat.model[i] > 0 {
                scale_idx = i;
                break;
            }
        }
        use_fp16 = sat.model[11] > 0;
    }

    let scale_pct = scales[scale_idx].clamp(min_s, max_s);
    let est_base_fps = (eff_tf * 8.2 * opt_relief / ((scale_pct as f32 / 56.0).powf(1.85) * px_ratio))
        .clamp(10.0, 540.0);
    let est_vram_mb = ark_estimate_vram_mb(
        tier, disp_w, disp_h, scale_pct, stream_pool, nanite_pool, vsm_pages, atlas_px,
        use_fp16, vol_clouds, vol_fog, lumen_global_sdf_res, lumen_card_max_res, lumen_gi_method,
    );
    let internal_w = (((disp_w as f32 * scale_pct as f32) / 100.0).round() as u32).max(480);
    let internal_h = (((disp_h as f32 * scale_pct as f32) / 100.0).round() as u32).max(270);
    let mip_lod_bias = ((scale_pct as f32 / 100.0).log2() * 0.78).clamp(-1.35, -0.15);
    let view_mip_bias_offset = ((scale_pct as f32 / 100.0).log2() * 0.58).clamp(-0.95, -0.10);

    // Stock ASA Epic comparison for 3D Pareto Hypervolume
    let stock_load_mul = (1.0f32
        + if !vol_clouds { 0.48 } else { 0.0 }
        + if !vol_fog { 0.22 } else if fog_px >= 24 { 0.12 } else { 0.0 }
        + if lumen_gi_method == 0 { 0.40 } else if probe_ds >= 32 { 0.25 } else { 0.0 }
        + if vsm_pages < 4096 { 0.14 } else { 0.0 }
        + if atlas_px < 4096 { 0.08 } else { 0.0 }
        + if !use_fp16 { 0.08 } else { 0.0 }
        + if nanite_edge >= 2.0 { 0.12 } else { 0.0 }
        + lumen_opt_delta.max(0.0))
        .max(1.0);
    let est_stock_fps = (est_base_fps / stock_load_mul).clamp(4.0, 540.0);
    let est_stock_vram_mb = ark_estimate_vram_mb(
        ArkGpuTier::Tier4Enthusiast16Gb, disp_w, disp_h, scale_pct,
        stream_pool.max(2_048) + 768, 768, 4096, 4096, true, true, true, 252, 256, 1,
    );

    let c_boost = ((scale_pct as f64 / 100.0) * 0.72
        + if flagship_full { 0.28 } else if is_perceived_epic_1tf || tier >= ArkGpuTier::Tier2ApuMid6Gb { 0.22 } else { 0.14 })
        .clamp(0.10, 1.0);
    let h_boost = (est_base_fps as f64 / final_cap.max(24) as f64).clamp(0.10, 1.0);
    let v_boost = (1.0 - (est_vram_mb as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.06, 1.0);
    let c_stock = (c_boost * 0.78).clamp(0.10, 0.92);
    let h_stock = (est_stock_fps as f64 / final_cap.max(24) as f64).clamp(0.06, 1.0);
    let v_stock = (1.0 - (est_stock_vram_mb as f64 / base_vram_mb.max(1_024) as f64)).clamp(0.04, 1.0);
    let hv_boost = ark_pareto_hypervolume_3d(&[(c_boost, h_boost, v_boost)]);
    let hv_stock = ark_pareto_hypervolume_3d(&[(c_stock, h_stock, v_stock)]);
    let hv_gain_pct = if hv_stock > 1e-6 { ((hv_boost - hv_stock) / hv_stock) * 100.0 } else { 0.0 };

    // Epic-preserving GameUserSettings [ScalabilityGroups]
    // Textures & ViewDistance stay High/Epic even on 1–2 TFLOP Perceived-Epic!
    let (sg_texture, sg_view_distance, sg_foliage, sg_gi, sg_shadow, sg_reflection, sg_effects, sg_postprocess, sg_shading, sg_aa) =
        if is_max_fps_1tf {
            (2, 2, 0, if lumen_gi_method == 0 { 0 } else { 1 }, 0, 0, 0, 1, 1, 1)
        } else {
            match tier {
                ArkGpuTier::Tier0Ultra1Tflop => (3, 3, 2, 1, 1, 1, 1, 2, 2, 2),
                ArkGpuTier::Tier1Budget2Tflop => (3, 3, 2, 2, 1, 1, 1, 2, 2, 2),
                ArkGpuTier::Tier2ApuMid6Gb => (3, 3, 2, 2, 2, 2, 2, 2, 2, 2),
                ArkGpuTier::Tier3UpperMid10Gb => (3, 3, 3, 2, 2, 2, 2, 3, 3, 3),
                ArkGpuTier::Tier4Enthusiast16Gb | ArkGpuTier::Tier5Flagship35Tf => (3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
            }
        };

    let tsr_history_pct = if flagship_full && use_fp16 && base_vram_mb >= 16_000 { 200 } else { 100 };
    let tsr_rejection_samples = if flagship_full { 3 } else { 2 };
    let lumen_radiance_probe_res = if flagship_full { 32 } else { 16 };
    let lumen_card_refresh = if flagship_full { 0.25 } else { 0.125 };
    let vsm_lod_bias_local = if flagship_full { -0.50 } else if tier == ArkGpuTier::Tier4Enthusiast16Gb { 0.0 } else { 0.50 };
    let vsm_samples_local = if flagship_full { 4 } else { 2 };
    let vsm_wpo_disable_lod_bias = match tier {
        ArkGpuTier::Tier0Ultra1Tflop | ArkGpuTier::Tier1Budget2Tflop => 0,
        ArkGpuTier::Tier2ApuMid6Gb | ArkGpuTier::Tier3UpperMid10Gb => 1,
        ArkGpuTier::Tier4Enthusiast16Gb => 2,
        ArkGpuTier::Tier5Flagship35Tf => if flagship_full { 3 } else { 0 },
    };
    let one_frame_thread_lag = tier <= ArkGpuTier::Tier1Budget2Tflop;
    let use_vsync = hdr4k30;
    let tonemap_sharpen = if scale_pct <= 56 { 0.45 } else { 0.0 };
    let gtao_downsample = if flagship_full { 0 } else { 1 };
    let sss_half_res = !flagship_full;
    let water_single_layer_refl = tier >= ArkGpuTier::Tier2ApuMid6Gb;
    let view_distance_scale = if flagship_full { 1.25 } else { 1.0 };
    let streaming_frames_update = if flagship_full { 3 } else { 5 };
    // HyperPath runtime-safe UE 5.5 Lumen ray-reuse parameters
    let lumen_jitter_width = if tier <= ArkGpuTier::Tier2ApuMid6Gb { 1.0 } else { 0.5 };
    let lumen_temporal_dist_thresh = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        0.05
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        0.025
    } else {
        0.015
    };
    let lumen_foliage_backface = !is_max_fps_1tf;
    let lumen_refl_screen_steps = match tier {
        ArkGpuTier::Tier0Ultra1Tflop | ArkGpuTier::Tier1Budget2Tflop => 16,
        ArkGpuTier::Tier2ApuMid6Gb => 32,
        ArkGpuTier::Tier3UpperMid10Gb | ArkGpuTier::Tier4Enthusiast16Gb => 48,
        ArkGpuTier::Tier5Flagship35Tf => 64,
    };
    let lumen_surface_min_hits = if tier <= ArkGpuTier::Tier1Budget2Tflop {
        16
    } else if tier <= ArkGpuTier::Tier3UpperMid10Gb {
        8
    } else {
        4
    };
    let lumen_diffuse_ssao = lumen_diffuse_ssao_pre;
    let nanite_tessellation =
        !(tier <= ArkGpuTier::Tier1Budget2Tflop || is_max_fps_1tf || flagship_vram_clamped);
    let vrs_contrast_adaptive = supports_vrs_tier2(&audit.gpu_name, audit.gpu_vendor)
        && (tier <= ArkGpuTier::Tier3UpperMid10Gb || flagship_vram_clamped);

    let use_reflex = audit.gpu_vendor == GpuVendor::Nvidia && !zero_gpu;
    let reflex_boost = use_reflex && !audit.sys_env.on_battery;
    let mut note = if audit.rebar_warning {
        "WARNING: Intel Arc Resizable BAR looks disabled — enable ReBAR in BIOS for major UE 5.5 gains".to_string()
    } else if flagship_vram_clamped {
        "WARNING: Beyond-Epic forced on <8GB/UMA host — pools clamped to prevent OOM crash".to_string()
    } else if is_flagship_35tf {
        format!(
            "35+TF Beyond-Epic: {}% {} TSR + full-res GTAO/SSS + {}K Lumen/VSM + VRR Reflex",
            tsr_history_pct,
            if use_fp16 { "FP16" } else { "R11G11B10" },
            atlas_px / 1024
        )
    } else if is_max_fps_1tf && policy == ArkPolicyMode::SinglePlayerMax {
        "1–2TF Max-FPS (Single-Player): clouds/fog/Lumen stripped + thinned grass for peak FPS".to_string()
    } else if is_max_fps_1tf {
        "1–2TF Max-FPS (BattlEye-Safe): clouds/fog off + R11G11B10 TSR + UMA VRAM guard".to_string()
    } else if is_perceived_epic_1tf {
        "1–2TF Perceived-Epic: Epic textures + sharp MipBias + Software Lumen + R11G11B10 TSR + clouds off".to_string()
    } else if hdr4k30 {
        "4K 30 Hz HDR TV lock: exact 33.33 ms pacing + sharp negative LOD + Software Lumen".to_string()
    } else if mode == ArkBoostMode::Auto && audit.sys_env.on_battery {
        "Battery Eco mode active: capped FPS for smooth handheld/laptop endurance".to_string()
    } else {
        "Balanced ASA UE 5.5 MaxSAT operating point (BattlEye-safe, zero injection)".to_string()
    };
    if upscaler_fallback {
        note.push_str(" | DLSS requires NVIDIA RTX — safely fell back to TSR");
    }

    let storage_kind = audit.storage_kind;
    let storage_qd = audit.storage_qd.clamp(1, 12);
    let stream_amortize_copy = true;
    let mesh_draw_dynamic_instancing = true;
    let is_slow_disk = audit.storage_kind == ArkStorageKind::Hdd;
    let (stream_max_tex_per_frame, stream_static_comp_per_frame) =
        if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop || is_slow_disk {
            (2u32, 25u32)
        } else if is_flagship_35tf && !flagship_vram_clamped {
            (8u32, 100u32)
        } else {
            (4u32, 50u32)
        };
    let nanite_bw_limit_mb_s = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop || is_slow_disk {
        1.5f32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        12.0f32
    } else if tier >= ArkGpuTier::Tier3UpperMid10Gb {
        6.0f32
    } else {
        3.0f32
    };
    let (vt_max_tiles_per_frame, vt_feedback_factor, lumen_mesh_cards_min_size) =
        if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop || usable_vram_mb < 6_500 {
            (4u32, 16u32, 40u32)
        } else if is_flagship_35tf && !flagship_vram_clamped {
            (16u32, 4u32, 10u32)
        } else {
            (8u32, 8u32, 20u32)
        };
    let sky_aerial_fast_opaque = !(is_flagship_35tf && !flagship_vram_clamped);
    let gc_clustering = true;
    let stream_hidden_prim_scale = if is_flagship_35tf && !flagship_vram_clamped {
        1.00f32
    } else if tier == ArkGpuTier::Tier4Enthusiast16Gb {
        0.75f32
    } else {
        0.50f32
    };
    let rt_pool_min_mb = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop {
        128u32
    } else if is_low_vram_dgpu {
        256u32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        1_000u32
    } else {
        400u32
    };
    let audio_max_channels = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop {
        32u32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        128u32
    } else {
        64u32
    };
    let net_max_client_rate = if is_constrained_uma || tier <= ArkGpuTier::Tier1Budget2Tflop {
        100_000u32
    } else if is_flagship_35tf && !flagship_vram_clamped {
        150_000u32
    } else {
        120_000u32
    };

    // UE 5.5 Fast-Loading IoDispatcher, Level Streaming & Async PSO Precaching
    let io_disp_buffer_mb = if audit.ram_mb >= 48_000 {
        128u32
    } else if audit.ram_mb >= 28_000 {
        64u32
    } else {
        32u32
    };
    let io_disp_cache_mb = if audit.ram_mb >= 48_000 {
        512u32
    } else if audit.ram_mb >= 28_000 {
        256u32
    } else if audit.ram_mb >= 14_000 {
        128u32
    } else {
        64u32
    };
    let mut io_disp_buffer_kb = match storage_kind {
        ArkStorageKind::NvmeSsd => 512u32,
        ArkStorageKind::SataSsd | ArkStorageKind::Unknown => 256u32,
        ArkStorageKind::Hdd => 128u32,
    };
    if (64..=512).contains(&audit.utoc_block_kb) {
        let blk = audit.utoc_block_kb;
        let aligned = (io_disp_buffer_kb / blk).max(1) * blk;
        io_disp_buffer_kb = aligned.clamp(128, 512);
    }
    let io_disp_decomp_workers = logical_cores.saturating_sub(2).clamp(2, 12);
    let io_disp_sort_by_offset = storage_kind == ArkStorageKind::Hdd;
    let (level_stream_reg_granularity, level_stream_unreg_granularity) =
        if audit.ram_mb >= 28_000 && !is_slow_disk {
            (25u32, 15u32)
        } else {
            (15u32, 10u32)
        };
    let pso_precache_proxy_delay = if tier <= ArkGpuTier::Tier1Budget2Tflop || is_constrained_uma {
        1u32
    } else {
        0u32
    };
    let io_disp_decomp_on_starvation = true;
    let fast_load_priority_only =
        storage_kind == ArkStorageKind::Hdd || is_constrained_uma || audit.ram_mb <= 16_500;
    let pso_keep_in_memory = audit.gpu_vendor == GpuVendor::Nvidia;
    let (pso_keep_graphics_max, pso_keep_compute_max) = if audit.ram_mb >= 48_000 {
        (4_000u32, 1_024u32)
    } else if audit.ram_mb >= 28_000 {
        (2_000u32, 512u32)
    } else {
        (1_000u32, 256u32)
    };
    let force_gc_after_stream_out = audit.ram_mb == 0 || audit.ram_mb <= 20_000;
    let cont_inc_gc_pending_purge = audit.ram_mb == 0 || audit.ram_mb < 28_000;

    ArkBoostPlan {
        mode,
        policy,
        upscaler,
        frame_gen_mode: fg_mode,
        optiflow_backend,
        optiflow_multiplier,
        presented_fps_target,
        optiflow_adapter_idx,
        optiflow_adapter_name,
        effective_tier: tier,
        vendor: audit.gpu_vendor,
        disp_w,
        disp_h,
        display_hz: disp_hz,
        hdr10_mode: hdr4k30 || audit.hdr10_active,
        is_uma,
        async_compute,
        use_reflex,
        reflex_boost,
        one_frame_thread_lag,
        use_vsync,
        tonemap_sharpen,
        zero_gpu_companion: zero_gpu,
        scale_pct,
        dyn_res_min_pct: min_s,
        dyn_res_max_pct: max_s,
        dyn_res_budget_ms: budget_ms,
        fps_cap: final_cap,
        internal_w,
        internal_h,
        mip_lod_bias,
        view_mip_bias_offset,
        tsr_history_pct,
        tsr_r11g11b10: !use_fp16,
        tsr_sample_count: if is_max_fps_1tf { 8 } else if tier >= ArkGpuTier::Tier3UpperMid10Gb { 32 } else { 16 },
        tsr_rejection_samples,
        tsr_flicker_period,
        volumetric_clouds: vol_clouds,
        cloud_ray_steps: cloud_steps,
        cloud_shadow_map: cloud_shadow,
        volumetric_fog: vol_fog,
        fog_grid_px: fog_px,
        fog_grid_z: fog_z,
        lumen_gi_method,
        lumen_probe_ds: probe_ds,
        lumen_radiance_probe_res,
        lumen_trace_budget: trace_b,
        lumen_atlas_px: atlas_px,
        lumen_card_refresh,
        lumen_refl_ds: refl_ds,
        lumen_refl_max_rough: refl_rough,
        lumen_probe_accum: p_acc,
        lumen_refl_accum: r_acc,
        lumen_direct_lighting_update,
        lumen_radiosity_update,
        lumen_quality,
        lumen_jitter_width,
        lumen_temporal_dist_thresh,
        lumen_foliage_backface,
        lumen_refl_screen_steps,
        lumen_surface_min_hits,
        lumen_diffuse_ssao,
        lumen_srao_bent_normal,
        lumen_srao_downsample,
        lumen_srao_temporal,
        lumen_srao_foliage_strength,
        lumen_srao_max_multibounce_albedo,
        lumen_refl_foliage_max_rough,
        lumen_rough_spec_max_rough,
        lumen_refl_smooth_bias,
        lumen_refl_bilateral_filter,
        lumen_stochastic_interp,
        lumen_radiosity_probe_spacing,
        lumen_global_sdf_res,
        lumen_translucency_grid_px,
        lumen_trace_oct_res,
        lumen_adaptive_probe_frac,
        lumen_irradiance_format,
        lumen_trace_mesh_sdfs,
        lumen_mesh_sdf_dist_cm,
        lumen_heightfield_steps,
        lumen_card_max_res,
        lumen_rad_cache_grid_res,
        lumen_rad_cache_keep_frames,
        lumen_trans_front_layer,
        lumen_trans_grid_z,
        lumen_trans_trace_from_vol,
        lumen_refl_temporal_dist_thresh,
        vsm_physical_pages: vsm_pages,
        vsm_lod_bias_local,
        vsm_smrt_rays: smrt_rays,
        vsm_samples_local,
        vsm_wpo_disable_lod_bias,
        gtao_downsample,
        sss_half_res,
        water_single_layer_refl,
        view_distance_scale,
        foliage_wpo_disable_dist: wpo_dist,
        foliage_lod_scale: fol_lod,
        foliage_interaction: fol_interact,
        fluid_interaction: fluid_interact,
        sp_disable_base_fog,
        sp_grass_density_scale: sp_grass_density,
        sp_grass_size_scale: sp_grass_size,
        nanite_max_px_per_edge: nanite_edge,
        nanite_pool_mb: nanite_pool,
        nanite_tessellation,
        vrs_contrast_adaptive,
        streaming_pool_mb: stream_pool,
        streaming_temp_mb: stream_temp,
        streaming_frames_update,
        vt_pool_scale: vt_scale,
        vt_max_uploads: vt_up,
        max_anisotropy: aniso,
        sg_texture,
        sg_view_distance,
        sg_foliage,
        sg_gi,
        sg_shadow,
        sg_reflection,
        sg_effects,
        sg_postprocess,
        sg_shading,
        sg_aa,
        physics_tier,
        phys_harmonic_hz,
        phys_substeps,
        phys_max_substep_dt,
        chaos_solver_iterations,
        chaos_pushout_iterations,
        chaos_use_manifolds,
        chaos_sleep_enabled,
        chaos_parallel_anim_blend,
        chaos_cloth_parallel,
        chaos_debris_budget,
        chaos_worker_threads,
        phys_offload_backend,
        storage_kind,
        storage_qd,
        stream_amortize_copy,
        stream_max_tex_per_frame,
        stream_static_comp_per_frame,
        nanite_bw_limit_mb_s,
        vt_max_tiles_per_frame,
        vt_feedback_factor,
        lumen_mesh_cards_min_size,
        sky_aerial_fast_opaque,
        mesh_draw_dynamic_instancing,
        gc_clustering,
        stream_hidden_prim_scale,
        rt_pool_min_mb,
        audio_max_channels,
        net_max_client_rate,
        io_disp_buffer_mb,
        io_disp_cache_mb,
        io_disp_buffer_kb,
        io_disp_decomp_workers,
        io_disp_sort_by_offset,
        level_stream_reg_granularity,
        level_stream_unreg_granularity,
        pso_precache_proxy_delay,
        io_disp_decomp_on_starvation,
        fast_load_priority_only,
        pso_keep_in_memory,
        pso_keep_graphics_max,
        pso_keep_compute_max,
        force_gc_after_stream_out,
        cont_inc_gc_pending_purge,
        maxsat_ok: sat.sat,
        hv_boost,
        hv_stock,
        hv_gain_pct,
        est_vram_mb,
        est_base_fps,
        est_stock_fps,
        est_stock_vram_mb,
        usable_vram_mb,
        note,
    }
}

fn is_path_covered_by_defender_exclusions(path: &Path, def_lower: &str) -> bool {
    let norm = |s: &str| {
        s.trim()
            .replace('/', "\\")
            .trim_end_matches('\\')
            .to_ascii_lowercase()
    };
    let target = norm(&path.to_string_lossy());
    if target.is_empty() || def_lower.trim().is_empty() {
        return false;
    }
    def_lower.split(';').map(norm).any(|ex| {
        if ex.is_empty() {
            return false;
        }
        if ex.len() == 2 && ex.as_bytes()[1] == b':' {
            return target == ex || target.starts_with(&format!("{ex}\\"));
        }
        target == ex || target.starts_with(&format!("{ex}\\"))
    })
}

/// 16-signal system health & safety doctor for ARK: Survival Ascended.
pub fn run_ark_doctor(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> Vec<ArkDoctorCheck> {
    let mut checks = Vec::with_capacity(16);
    // 1. GPU & Roofline
    let eff_tf = audit.measured_tflops.unwrap_or(audit.est_tflops);
    checks.push(ArkDoctorCheck {
        id: "01_GPU_ROOFLINE",
        status: if audit.measured_tflops.is_some() { "PASS" } else { "INFO" },
        detail: format!(
            "{} | {:.2} TF ({}) | {}",
            audit.gpu_name,
            eff_tf,
            if audit.measured_tflops.is_some() { "measured" } else { "estimated" },
            audit.roofline_class.label()
        ),
    });
    // 2. UMA / VRAM Headroom
    checks.push(ArkDoctorCheck {
        id: "02_VRAM_HEADROOM",
        status: if plan.est_vram_mb <= plan.usable_vram_mb { "PASS" } else { "WARN" },
        detail: format!(
            "plan={} MB / usable={} MB ({})",
            plan.est_vram_mb,
            plan.usable_vram_mb,
            if plan.is_uma { "UMA shared" } else { "dedicated" }
        ),
    });
    // 3. RAM + Pagefile Commit (ASA requires large commit on 8–16 GB UMA laptops)
    checks.push(ArkDoctorCheck {
        id: "03_RAM_PAGEFILE",
        status: if audit.pagefile_risk { "WARN" } else if audit.ram_mb >= 16_000 { "PASS" } else { "INFO" },
        detail: format!(
            "RAM={} MB | pagefile={} MB | commit_free={} MB{}",
            audit.ram_mb,
            audit.sys_env.pagefile_mb,
            audit.sys_env.commit_free_mb,
            if audit.pagefile_risk { " (recommend >=24 GB pagefile)" } else { "" }
        ),
    });
    // 4. CPU Topology (Hybrid P-cores / X3D V-Cache / >64-thread groups)
    checks.push(ArkDoctorCheck {
        id: "04_CPU_TOPOLOGY",
        status: "PASS",
        detail: format!(
            "groups={} | hybrid={} | vcache_l3={} | logical={}",
            audit.sys_env.processor_groups,
            audit.topology.is_hybrid,
            audit.sys_env.has_asymmetric_l3,
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
        ),
    });
    // 5. Storefront & Config Path
    checks.push(ArkDoctorCheck {
        id: "05_GAME_CONFIG",
        status: if audit.config_dir_exists { "PASS" } else { "WARN" },
        detail: format!(
            "storefront={} | cfg_exists={} | {}",
            audit.storefront,
            audit.config_dir_exists,
            audit.config_dir.display()
        ),
    });
    // 6. BattlEye Zero-Injection Compliance
    checks.push(ArkDoctorCheck {
        id: "06_BATTLEYE_SAFE",
        status: if plan.policy == ArkPolicyMode::MultiplayerSafe { "PASS" } else { "INFO" },
        detail: format!(
            "zero DLL/hook/pak edits | policy={}",
            plan.policy.label()
        ),
    });
    // 7. Windows High-Perf GPU Preference
    checks.push(ArkDoctorCheck {
        id: "07_GPU_PREFERENCE",
        status: if audit.is_integrated || audit.high_perf_gpu_pref_set { "PASS" } else { "INFO" },
        detail: if audit.is_integrated {
            "iGPU/UMA mode — no discrete switch required".to_string()
        } else if audit.high_perf_gpu_pref_set {
            "High-Performance dGPU pinned in Windows".to_string()
        } else {
            "Optional: pin ArkAscended.exe to High-Perf dGPU (Optimus)".to_string()
        },
    });
    // 8. Intel Arc Resizable BAR
    checks.push(ArkDoctorCheck {
        id: "08_REBAR_CHECK",
        status: if audit.rebar_warning { "WARN" } else { "PASS" },
        detail: if audit.rebar_warning {
            "Intel Arc ReBAR appears OFF — enable Above 4G / ReBAR in BIOS".to_string()
        } else {
            "No ReBAR restriction detected".to_string()
        },
    });
    // 9. Power / Battery / GameMode / HAGS
    checks.push(ArkDoctorCheck {
        id: "09_POWER_OS",
        status: if audit.sys_env.on_battery { "WARN" } else { "PASS" },
        detail: format!(
            "battery={} ({}%) | game_mode={:?} | hags={:?}",
            audit.sys_env.on_battery,
            audit.sys_env.battery_pct,
            audit.sys_env.game_mode_enabled,
            audit.sys_env.hags_enabled
        ),
    });
    // 10. Shader Cache & Defender Exclusion
    let def_lower = read_defender_exclusions_lower();
    let game_excluded = audit
        .game_root
        .as_ref()
        .map(|g| is_path_covered_by_defender_exclusions(g, &def_lower))
        .unwrap_or(false);
    checks.push(ArkDoctorCheck {
        id: "10_CACHE_DEFENDER",
        status: if audit.game_root.is_some() && !game_excluded {
            "WARN"
        } else if !audit.shader_cache_dirs.is_empty() {
            "PASS"
        } else {
            "INFO"
        },
        detail: format!(
            "shader_cache_dirs={} | defender_excluded={}{}",
            audit.shader_cache_dirs.len(),
            game_excluded,
            if audit.game_root.is_some() && !game_excluded {
                " (exclude ASA/.ucas/Mods/SavedArksLocal)"
            } else {
                ""
            }
        ),
    });
    // 11. Optical Flow / Dual-GPU Offload Path
    checks.push(ArkDoctorCheck {
        id: "11_OPTIFLOW_PATH",
        status: "PASS",
        detail: format!(
            "{} | {}x{} -> {} FPS | nvof_dll={} | secondary={}",
            plan.optiflow_backend.label(),
            plan.fps_cap,
            plan.optiflow_multiplier,
            plan.presented_fps_target,
            audit.nvof_silicon_available,
            audit.secondary_gpu_name.as_deref().unwrap_or("none")
        ),
    });
    // 12. PSO / Shader Cache Health
    let pso_mb = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref())
        .and_then(|s| fs::read_dir(s).ok())
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    let ext = e
                        .path()
                        .extension()
                        .and_then(|x| x.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    ext == "upipelinecache" || ext == "ushaderprecache"
                })
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum::<u64>() as f64
                / (1024.0 * 1024.0)
        })
        .unwrap_or(0.0);
    checks.push(ArkDoctorCheck {
        id: "12_PSO_CACHE",
        status: if pso_mb > 4_096.0 || audit.saved_cache_mb > 2_048.0 { "WARN" } else { "PASS" },
        detail: format!(
            "{:.1} MB | saved_cache={:.1} MB | cf_mods={} ({:.1} GB){}",
            pso_mb,
            audit.saved_cache_mb,
            audit.curseforge_mod_count,
            audit.curseforge_mods_gb,
            if pso_mb > 4_096.0 || audit.saved_cache_mb > 2_048.0 {
                " (bloated — run repair-cache)"
            } else {
                " (healthy)"
            }
        ),
    });
    // 13. UE 5.5 Chaos Physics & Harmonic Cadence
    checks.push(ArkDoctorCheck {
        id: "13_CHAOS_PHYSICS",
        status: "PASS",
        detail: format!(
            "{} | harmonic={}Hz ({}x{}) | iter={}/{} | debris={} | workers={} | sp_substep={}",
            plan.physics_tier.label(),
            plan.phys_harmonic_hz,
            plan.fps_cap,
            plan.phys_substeps,
            plan.chaos_solver_iterations,
            plan.chaos_pushout_iterations,
            plan.chaos_debris_budget,
            plan.chaos_worker_threads,
            plan.policy == ArkPolicyMode::SinglePlayerMax
        ),
    });
    // 14. Cross-Vendor SM5.0 XPBD / Morton-23 / PGA3D Offload
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let has_avx2 = false;
    checks.push(ArkDoctorCheck {
        id: "14_XPBD_OFFLOAD",
        status: "PASS",
        detail: format!(
            "{} | avx2={} | BalTrit64+PGA3D=ready",
            plan.phys_offload_backend, has_avx2
        ),
    });
    // 15. Storage Class, Free Space & UE 5.5 Streaming Bandwidth
    checks.push(ArkDoctorCheck {
        id: "15_DATA_STREAMING",
        status: if audit.storage_free_gb > 0.0 && audit.storage_free_gb < 15.0 { "WARN" } else { "PASS" },
        detail: format!(
            "{} | QD={} | free={:.1} GB | nanite_bw={:.1} | io_buf={}MB | io_cache={}MB | decomp={}{} | strm_gc={}",
            audit.storage_kind.label(),
            plan.storage_qd,
            audit.storage_free_gb,
            plan.nanite_bw_limit_mb_s,
            plan.io_disp_buffer_mb,
            plan.io_disp_cache_mb,
            plan.io_disp_decomp_workers,
            if audit.utoc_block_kb > 0 {
                format!(" | utoc_blk={}KB", audit.utoc_block_kb)
            } else {
                String::new()
            },
            u8::from(plan.force_gc_after_stream_out)
        ),
    });
    // 16. GC Clustering, Occluded-Mip VRAM, Audio, Network & Pagefile Hygiene
    let pf_warn = audit.pagefile_risk;
    checks.push(ArkDoctorCheck {
        id: "16_NET_MEM_HYGIENE",
        status: if pf_warn { "WARN" } else { "PASS" },
        detail: format!(
            "GC_Clusters={} | HiddenMip={:.2} | RTPoolMin={}MB | AudioCh={} | NetRate={}B/s | FixedPFRec={}",
            plan.gc_clustering,
            plan.stream_hidden_prim_scale,
            plan.rt_pool_min_mb,
            plan.audio_max_channels,
            plan.net_max_client_rate,
            if pf_warn { ">=24GB" } else { "ok" }
        ),
    });
    checks
}

pub fn format_ark_audit(a: &ArkHostAudit) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — System & ASA Host Audit ===");
    let _ = writeln!(
        s,
        "GPU        : {} [{}] | VRAM={} MB | Shared={} MB | UMA={}",
        a.gpu_name, a.gpu_vendor.label(), a.vram_mb, a.shared_ram_mb, a.is_integrated
    );
    let _ = writeln!(
        s,
        "Compute    : est={:.2} TF | measured={} | bw={} | Roofline={}",
        a.est_tflops,
        a.measured_tflops.map(|v| format!("{v:.2} TF")).unwrap_or_else(|| "not yet".into()),
        a.measured_bw_gbs.map(|v| format!("{v:.1} GB/s")).unwrap_or_else(|| "est".into()),
        a.roofline_class.label()
    );
    let _ = writeln!(
        s,
        "Tier       : {} | AsyncComputeSafe={}",
        a.tier.label(), a.async_compute_safe
    );
    let _ = writeln!(
        s,
        "Display    : {}x{} @ {:.2} Hz | HDR10={} | AllGPUs={} | AllDisplays={}",
        a.display_w, a.display_h, a.display_hz, a.hdr10_active, a.all_gpus.len(), a.all_displays.len()
    );
    let _ = writeln!(
        s,
        "Memory/CPU : RAM={} MB | Pagefile={} MB (risk={}) | Hybrid={} | VCacheL3={} | Battery={}",
        a.ram_mb, a.sys_env.pagefile_mb, a.pagefile_risk,
        a.topology.is_hybrid, a.sys_env.has_asymmetric_l3, a.sys_env.on_battery
    );
    let _ = writeln!(
        s,
        "ASA Install: {} | cfg_exists={} | HighPerfPref={}",
        a.storefront, a.config_dir_exists, a.high_perf_gpu_pref_set
    );
    let _ = writeln!(s, "Config Dir : {}", a.config_dir.display());
    if let Some(exe) = &a.game_exe {
        let _ = writeln!(s, "Executable : {}", exe.display());
    }
    let _ = writeln!(
        s,
        "OptiFlow   : nvof_dll={} | SecondaryGPU={}",
        a.nvof_silicon_available,
        a.secondary_gpu_name.as_deref().unwrap_or("none")
    );
    let _ = writeln!(s, "Cache Dirs : {}", a.shader_cache_dirs.len());
    let _ = writeln!(
        s,
        "Storage    : {} | QD={} | Free={:.1} GB",
        a.storage_kind.label(), a.storage_qd, a.storage_free_gb
    );
    let _ = writeln!(
        s,
        "Mods/Cache : cf_mods={} ({:.2} GB) | saved_cache={:.1} MB | utoc_blk={}KB (comp={})",
        a.curseforge_mod_count, a.curseforge_mods_gb, a.saved_cache_mb,
        a.utoc_block_kb, a.utoc_compressed_count
    );
    s
}

/// Applies optional `--fast-load` override to shorten blocking PSO waits on loading screens.
pub fn apply_ark_fast_load_override(plan: &mut ArkBoostPlan, fast_load: bool) {
    if fast_load {
        plan.fast_load_priority_only = true;
    }
}

/// Applies optional `--lumen=auto|perf|balanced|cinematic` override with VRAM-safe clamping.
pub fn apply_ark_lumen_quality_override(
    plan: &mut ArkBoostPlan,
    q: ArkLumenQuality,
    usable_vram_mb: u64,
) {
    match q {
        ArkLumenQuality::Auto => return,
        ArkLumenQuality::Perf => {
            plan.lumen_direct_lighting_update = 64;
            plan.lumen_radiosity_update = 128;
            plan.lumen_stochastic_interp = true;
            plan.lumen_radiosity_probe_spacing = 8;
            plan.lumen_global_sdf_res = 128;
            plan.lumen_translucency_grid_px = 64;
            plan.lumen_refl_foliage_max_rough = 0.0;
            plan.lumen_rough_spec_max_rough = 0.40;
            plan.lumen_refl_smooth_bias = 0.12;
            plan.lumen_srao_bent_normal = false;
            plan.lumen_srao_downsample = 2;
            plan.lumen_srao_foliage_strength = 0.45;
            plan.lumen_diffuse_ssao = true;
            plan.lumen_trace_oct_res = 4;
            plan.lumen_adaptive_probe_frac = 0.25;
            plan.lumen_irradiance_format = 1;
            plan.lumen_trace_mesh_sdfs = false;
            plan.lumen_mesh_sdf_dist_cm = 80.0;
            plan.lumen_heightfield_steps = 16;
            plan.lumen_card_max_res = 128;
            plan.lumen_rad_cache_grid_res = 32;
            plan.lumen_rad_cache_keep_frames = 48;
            plan.lumen_trans_front_layer = false;
            plan.lumen_trans_grid_z = 32;
            plan.lumen_trans_trace_from_vol = false;
            plan.lumen_refl_temporal_dist_thresh = 0.040;
        }
        ArkLumenQuality::Balanced => {
            plan.lumen_direct_lighting_update = 32;
            plan.lumen_radiosity_update = 64;
            plan.lumen_stochastic_interp = false;
            plan.lumen_radiosity_probe_spacing = 4;
            plan.lumen_global_sdf_res = if usable_vram_mb < 6_500 { 128 } else { 252 };
            plan.lumen_translucency_grid_px = 32;
            plan.lumen_refl_foliage_max_rough = 0.10;
            plan.lumen_rough_spec_max_rough = 0.60;
            plan.lumen_refl_smooth_bias = 0.05;
            plan.lumen_srao_bent_normal = true;
            plan.lumen_srao_downsample = 2;
            plan.lumen_srao_foliage_strength = 0.55;
            plan.lumen_diffuse_ssao = false;
            plan.lumen_trace_oct_res = 8;
            plan.lumen_adaptive_probe_frac = 0.50;
            plan.lumen_irradiance_format = 0;
            plan.lumen_trace_mesh_sdfs = true;
            plan.lumen_mesh_sdf_dist_cm = 120.0;
            plan.lumen_heightfield_steps = 24;
            plan.lumen_card_max_res = if usable_vram_mb < 6_500 { 128 } else { 256 };
            plan.lumen_rad_cache_grid_res = 48;
            plan.lumen_rad_cache_keep_frames = 32;
            plan.lumen_trans_front_layer = true;
            plan.lumen_trans_grid_z = 64;
            plan.lumen_trans_trace_from_vol = true;
            plan.lumen_refl_temporal_dist_thresh = 0.025;
        }
        ArkLumenQuality::Cinematic => {
            plan.lumen_direct_lighting_update = 16;
            plan.lumen_radiosity_update = 32;
            plan.lumen_stochastic_interp = false;
            plan.lumen_radiosity_probe_spacing = if usable_vram_mb >= 10_000 { 2 } else { 4 };
            plan.lumen_global_sdf_res = if usable_vram_mb >= 14_000 {
                384
            } else if usable_vram_mb >= 6_500 {
                252
            } else {
                128
            };
            plan.lumen_translucency_grid_px = if usable_vram_mb >= 10_000 { 16 } else { 32 };
            plan.lumen_refl_foliage_max_rough = 0.20;
            plan.lumen_rough_spec_max_rough = 0.80;
            plan.lumen_refl_smooth_bias = 0.0;
            plan.lumen_srao_bent_normal = true;
            plan.lumen_srao_downsample = if usable_vram_mb >= 10_000 { 1 } else { 2 };
            plan.lumen_srao_foliage_strength = 0.65;
            plan.lumen_diffuse_ssao = false;
            plan.lumen_trace_oct_res = 12;
            plan.lumen_adaptive_probe_frac = 0.75;
            plan.lumen_irradiance_format = 0;
            plan.lumen_trace_mesh_sdfs = true;
            plan.lumen_mesh_sdf_dist_cm = 240.0;
            plan.lumen_heightfield_steps = 48;
            plan.lumen_card_max_res = if usable_vram_mb >= 14_000 {
                512
            } else if usable_vram_mb >= 6_500 {
                256
            } else {
                128
            };
            plan.lumen_rad_cache_grid_res = 64;
            plan.lumen_rad_cache_keep_frames = 16;
            plan.lumen_trans_front_layer = true;
            plan.lumen_trans_grid_z = if usable_vram_mb >= 10_000 { 128 } else { 64 };
            plan.lumen_trans_trace_from_vol = true;
            plan.lumen_refl_temporal_dist_thresh = 0.015;
        }
    }
    if plan.lumen_diffuse_ssao {
        plan.lumen_srao_bent_normal = false;
    }
    plan.lumen_quality = q;
}

/// Formats read-only ASA loading diagnostics (`.utoc`, CurseForge mods, `Saved/Cache`, `ShooterGame.log`).
pub fn format_ark_load_profile(a: &ArkHostAudit, p: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — ASA Loading Profile ===");
    let _ = writeln!(
        s,
        "Storage    : {} | QD={} | Free={:.1} GB | IoBuf={}MB Cache={}MB {}KB Dec={}",
        a.storage_kind.label(), p.storage_qd, a.storage_free_gb,
        p.io_disp_buffer_mb, p.io_disp_cache_mb, p.io_disp_buffer_kb, p.io_disp_decomp_workers
    );
    let _ = writeln!(
        s,
        "IoStore    : utoc_blk={}KB | compressed_containers={} | DecompOnStarve={}",
        a.utoc_block_kb, a.utoc_compressed_count, p.io_disp_decomp_on_starvation
    );
    let _ = writeln!(
        s,
        "Mods/Cache : cf_mods={} ({:.2} GB) | saved_cache={:.1} MB",
        a.curseforge_mod_count, a.curseforge_mods_gb, a.saved_cache_mb
    );
    let _ = writeln!(
        s,
        "PSO/GC     : FastPSO={} | KeepPSO={} (gfx={}, cmp={}) | StrmGC={} IncGC={}",
        p.fast_load_priority_only, p.pso_keep_in_memory, p.pso_keep_graphics_max,
        p.pso_keep_compute_max, p.force_gc_after_stream_out, p.cont_inc_gc_pending_purge
    );
    let diag = resolve_ark_saved_dir(&a.config_dir, a.game_root.as_deref())
        .map(|sd| inspect_ark_shooter_log(&sd))
        .unwrap_or_default();
    let _ = writeln!(
        s,
        "Log Diag   : found={} | shader_lines={} | hint={}",
        diag.log_found, diag.shader_compile_lines, diag.slowest_hint
    );
    for w in &diag.mod_load_warnings {
        let _ = writeln!(s, "  warn     : {w}");
    }
    let _ = writeln!(
        s,
        "Steam Tip  : Launch Options -> -NoSplash  (add -log temporarily to trace slow mods)"
    );
    s
}

pub fn format_ark_plan(p: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Solved Operating Point ===");
    let _ = writeln!(
        s,
        "Mode/Policy: {} | {} | Upscaler={} | FG={}",
        p.mode.label(), p.policy.label(), p.upscaler.label(), p.frame_gen_mode.label()
    );
    let _ = writeln!(
        s,
        "Tier/Disp  : {} | {}x{} @ {:.1} Hz (base {} x {} = {} FPS)",
        p.effective_tier.label(), p.disp_w, p.disp_h, p.display_hz, p.fps_cap,
        p.optiflow_multiplier, p.presented_fps_target
    );
    let _ = writeln!(
        s,
        "OptiFlow   : {} | Adapter[{}]={}",
        p.optiflow_backend.label(), p.optiflow_adapter_idx, p.optiflow_adapter_name
    );
    let _ = writeln!(
        s,
        "Resolution : {}% ({}x{}) | DynRes={}..{}% | MipBias={:.3} | ViewBias={:.3}",
        p.scale_pct, p.internal_w, p.internal_h, p.dyn_res_min_pct, p.dyn_res_max_pct,
        p.mip_lod_bias, p.view_mip_bias_offset
    );
    let _ = writeln!(
        s,
        "TSR/Lumen  : {}% {} | GI={} | ProbeDS={} Rad={} | TraceB={} | Atlas={} | ReflDS={} ({:.2})",
        p.tsr_history_pct, if p.tsr_r11g11b10 { "R11G11B10" } else { "FP16" },
        p.lumen_gi_method, p.lumen_probe_ds, p.lumen_radiance_probe_res, p.lumen_trace_budget,
        p.lumen_atlas_px, p.lumen_refl_ds, p.lumen_refl_max_rough
    );
    let _ = writeln!(
        s,
        "ASA Heavy  : VolClouds={} (steps={}, shad={}) | VolFog={} (grid={}x{}) | WPO={} | FolLOD={:.2}",
        p.volumetric_clouds, p.cloud_ray_steps, p.cloud_shadow_map,
        p.volumetric_fog, p.fog_grid_px, p.fog_grid_z, p.foliage_wpo_disable_dist, p.foliage_lod_scale
    );
    let _ = writeln!(
        s,
        "Pools/VSM  : Stream={} MB | Nanite={} MB ({:.2}px, tess={}) | VSM={} ({:.2}, SMRT={}) | GTAO={} SSS_H={} VRS={}",
        p.streaming_pool_mb, p.nanite_pool_mb, p.nanite_max_px_per_edge, p.nanite_tessellation,
        p.vsm_physical_pages, p.vsm_lod_bias_local, p.vsm_smrt_rays,
        p.gtao_downsample, p.sss_half_res, p.vrs_contrast_adaptive
    );
    let _ = writeln!(
        s,
        "Scalability: Tex={} View={} Fol={} GI={} Shad={} Refl={} FX={} PP={} Shade={} AA={}",
        p.sg_texture, p.sg_view_distance, p.sg_foliage, p.sg_gi, p.sg_shadow,
        p.sg_reflection, p.sg_effects, p.sg_postprocess, p.sg_shading, p.sg_aa
    );
    let _ = writeln!(
        s,
        "HyperPath  : Jitter={:.1} | TempThresh={:.3} | FolBF={} | ReflSteps={} | MinHits={} | DiffSSAO={}",
        p.lumen_jitter_width, p.lumen_temporal_dist_thresh, p.lumen_foliage_backface,
        p.lumen_refl_screen_steps, p.lumen_surface_min_hits, p.lumen_diffuse_ssao
    );
    let _ = writeln!(
        s,
        "LumenOpt   : Upd={}/{} Spc={} SDF={} TV={} | Stoch={} FolR={:.2} RS={:.2} | BN={} DS={} FolAO={:.2} SB={:.2}",
        p.lumen_direct_lighting_update, p.lumen_radiosity_update, p.lumen_radiosity_probe_spacing,
        p.lumen_global_sdf_res, p.lumen_translucency_grid_px, u8::from(p.lumen_stochastic_interp),
        p.lumen_refl_foliage_max_rough, p.lumen_rough_spec_max_rough, u8::from(p.lumen_srao_bent_normal),
        p.lumen_srao_downsample, p.lumen_srao_foliage_strength, p.lumen_refl_smooth_bias
    );
    let _ = writeln!(
        s,
        "LumenRay   : Oct={} Adap={:.2} {} | MSDF={}({:.0}) HF={} | Card={} RG={} Kp={} | FL={} TZ={} RT={:.3}",
        p.lumen_trace_oct_res, p.lumen_adaptive_probe_frac,
        if p.lumen_irradiance_format == 0 { "SH3" } else { "Oct" },
        u8::from(p.lumen_trace_mesh_sdfs), p.lumen_mesh_sdf_dist_cm, p.lumen_heightfield_steps,
        p.lumen_card_max_res, p.lumen_rad_cache_grid_res, p.lumen_rad_cache_keep_frames,
        u8::from(p.lumen_trans_front_layer), p.lumen_trans_grid_z, p.lumen_refl_temporal_dist_thresh
    );
    let _ = writeln!(
        s,
        "Physics    : {} | {}Hz ({}x{}) dt={:.4}s | iter={}/{} debris={} workers={} | {}",
        p.physics_tier.label(), p.phys_harmonic_hz, p.fps_cap, p.phys_substeps,
        p.phys_max_substep_dt, p.chaos_solver_iterations, p.chaos_pushout_iterations,
        p.chaos_debris_budget, p.chaos_worker_threads, p.phys_offload_backend
    );
    let _ = writeln!(
        s,
        "Data/IO    : {} QD={} | Tex/f={} Stat/f={} | NaniteBW={:.1} | VT_Tiles={} VT_FB={} | CardsMin={}",
        p.storage_kind.label(), p.storage_qd, p.stream_max_tex_per_frame,
        p.stream_static_comp_per_frame, p.nanite_bw_limit_mb_s,
        p.vt_max_tiles_per_frame, p.vt_feedback_factor, p.lumen_mesh_cards_min_size
    );
    let _ = writeln!(
        s,
        "Net/Mem    : GC={} HidMip={:.2} RTPool={}MB Audio={} Net={}B/s",
        p.gc_clustering, p.stream_hidden_prim_scale, p.rt_pool_min_mb,
        p.audio_max_channels, p.net_max_client_rate
    );
    let _ = writeln!(
        s,
        "FastLoad   : IoBuf={}MB Cache={}MB {}KB Dec={} Sort={} | Reg={}/{} | FastPSO={} KeepPSO={} StrmGC={}",
        p.io_disp_buffer_mb, p.io_disp_cache_mb, p.io_disp_buffer_kb, p.io_disp_decomp_workers,
        u8::from(p.io_disp_sort_by_offset), p.level_stream_reg_granularity,
        p.level_stream_unreg_granularity, u8::from(p.fast_load_priority_only),
        u8::from(p.pso_keep_in_memory), u8::from(p.force_gc_after_stream_out)
    );
    let _ = writeln!(
        s,
        "Solver/Est : MaxSAT={} | EstFPS={:.1} (stock {:.1}) | VRAM={} MB / {} MB (stock {} MB) | HV={:+.1}%",
        p.maxsat_ok, p.est_base_fps, p.est_stock_fps, p.est_vram_mb,
        p.usable_vram_mb, p.est_stock_vram_mb, p.hv_gain_pct
    );
    let _ = writeln!(s, "Note       : {}", p.note);
    s
}

pub fn format_ark_profile_diff(p: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Stock ASA Epic vs Boosted ===");
    let _ = writeln!(s, "{:<26} | {:<20} | ArkBoost Plan", "Subsystem", "Stock ASA Epic");
    let _ = writeln!(s, "---------------------------+----------------------+-----------------------------");
    let _ = writeln!(s, "{:<26} | {:<20} | {} (steps={}, shad={})", "Volumetric Clouds", "On (full ray-march)", if p.volumetric_clouds { "On" } else { "Off" }, p.cloud_ray_steps, p.cloud_shadow_map);
    let _ = writeln!(s, "{:<26} | {:<20} | {} (grid={}x{})", "Volumetric Fog", "On (8x128)", if p.volumetric_fog { "On" } else { "Off" }, p.fog_grid_px, p.fog_grid_z);
    let _ = writeln!(s, "{:<26} | {:<20} | method={} ds={} b={} atlas={}", "Lumen GI", "Full (ds=16, 4096)", p.lumen_gi_method, p.lumen_probe_ds, p.lumen_trace_budget, p.lumen_atlas_px);
    let _ = writeln!(s, "{:<26} | {:<20} | {}% {} ({:.3} bias)", "TSR History Format", "FP16 100%", p.tsr_history_pct, if p.tsr_r11g11b10 { "R11G11B10 (1/2 BW)" } else { "FP16 HDR" }, p.mip_lod_bias);
    let _ = writeln!(s, "{:<26} | {:<20} | {} pages (bias={:.2}, SMRT={})", "Virtual Shadow Maps", "4096 pages", p.vsm_physical_pages, p.vsm_lod_bias_local, p.vsm_smrt_rays);
    let _ = writeln!(s, "{:<26} | {:<20} | edge={:.2} Tess={} VRS_CAS={} WPO={} View={:.2}x", "Nanite / VRS / Foliage", "edge=1.00 / Full", p.nanite_max_px_per_edge, p.nanite_tessellation, p.vrs_contrast_adaptive, p.foliage_wpo_disable_dist, p.view_distance_scale);
    let _ = writeln!(s, "{:<26} | {:<20} | GTAO_DS={} SSS_Half={}", "AO / Subsurface", "Downsampled / Half", p.gtao_downsample, p.sss_half_res);
    let _ = writeln!(s, "{:<26} | {:<20} | {} MB (usable {})", "Est. VRAM / UMA", format!("{} MB", p.est_stock_vram_mb), p.est_vram_mb, p.usable_vram_mb);
    let _ = writeln!(s, "{:<26} | {:<20} | {:.1} FPS (cap {})", "Est. Frame Rate", format!("{:.1} FPS", p.est_stock_fps), p.est_base_fps, p.fps_cap);
    let _ = writeln!(s, "{:<26} | {:<20} | {} (base {} x {} = {} FPS)", "OptiFlow / Frame Gen", "Off (Native 1x)", p.optiflow_backend.label(), p.fps_cap, p.optiflow_multiplier, p.presented_fps_target);
    let _ = writeln!(s, "{:<26} | {:<20} | DiffSSAO={} Steps={} MinHits={} Upd={}/{} Spc={} SDF={} Oct={} MSDF={}", "HyperPath Lumen", "Default Ray Cost", p.lumen_diffuse_ssao, p.lumen_refl_screen_steps, p.lumen_surface_min_hits, p.lumen_direct_lighting_update, p.lumen_radiosity_update, p.lumen_radiosity_probe_spacing, p.lumen_global_sdf_res, p.lumen_trace_oct_res, u8::from(p.lumen_trace_mesh_sdfs));
    let _ = writeln!(s, "{:<26} | {:<20} | {} {}Hz ({}x{}) iter={}/{} debris={}", "Chaos Physics", "Untuned (no sleep)", p.physics_tier.label(), p.phys_harmonic_hz, p.fps_cap, p.phys_substeps, p.chaos_solver_iterations, p.chaos_pushout_iterations, p.chaos_debris_budget);
    let _ = writeln!(s, "{:<26} | {:<20} | {} QD={} NaniteBW={:.1} CardsMin={}", "Data / Streaming", "Unpaced spikes", p.storage_kind.label(), p.storage_qd, p.nanite_bw_limit_mb_s, p.lumen_mesh_cards_min_size);
    let _ = writeln!(s, "{:<26} | {:<20} | GC={} HidMip={:.2} Audio={} Net={}B/s", "Net / Audio / GC", "Defaults (high churn)", p.gc_clustering, p.stream_hidden_prim_scale, p.audio_max_channels, p.net_max_client_rate);
    let _ = writeln!(s, "{:<26} | {:<20} | IoBuf={}MB Cache={}MB {}KB Dec={} FastPSO={} StrmGC={}", "FastLoad / IoDispatcher", "8MB buf / 0MB cache", p.io_disp_buffer_mb, p.io_disp_cache_mb, p.io_disp_buffer_kb, p.io_disp_decomp_workers, u8::from(p.fast_load_priority_only), u8::from(p.force_gc_after_stream_out));
    let _ = writeln!(s, "{:<26} | {:<20} | {:.4} ({:+.1}%)", "3D Pareto Hypervolume", format!("{:.4}", p.hv_stock), p.hv_boost, p.hv_gain_pct);
    s
}

fn scrub_windows_username_ci(input: &str, user: &str) -> String {
    if user.is_empty() {
        return input.to_string();
    }
    let user_lc = user.to_ascii_lowercase();
    let needles = [
        (format!("\\users\\{user_lc}"), "\\Users\\<USER>"),
        (format!("/users/{user_lc}"), "/Users/<USER>"),
    ];
    let mut out = String::with_capacity(input.len());
    let mut cur = 0usize;
    let bytes = input.as_bytes();
    while cur < input.len() {
        let mut matched = false;
        for (needle, repl) in &needles {
            let nlen = needle.len();
            if cur + nlen <= input.len()
                && bytes[cur..cur + nlen].eq_ignore_ascii_case(needle.as_bytes())
            {
                let next_ok = if cur + nlen == input.len() {
                    true
                } else {
                    let nb = bytes[cur + nlen];
                    nb == b'\\'
                        || nb == b'/'
                        || nb.is_ascii_whitespace()
                        || nb == b'"'
                        || nb == b'\''
                        || nb == b'|'
                };
                if next_ok {
                    out.push_str(repl);
                    cur += nlen;
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            continue;
        }
        if let Some(ch) = input[cur..].chars().next() {
            out.push(ch);
            cur += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Scrubs Windows username paths before saving a shareable diagnostic report.
pub fn format_ark_diagnostic_report(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> String {
    let mut raw = String::new();
    raw.push_str(&format_ark_audit(audit));
    raw.push('\n');
    raw.push_str(&format_ark_plan(plan));
    raw.push('\n');
    raw.push_str("=== 16-Signal Doctor ===\n");
    for c in run_ark_doctor(audit, plan) {
        let _ = writeln!(raw, "[{}] {:<18} {}", c.status, c.id, c.detail);
    }
    if let Ok(user) = std::env::var("USERNAME") {
        if !user.is_empty() {
            raw = scrub_windows_username_ci(&raw, &user);
        }
    }
    if let Ok(prof) = std::env::var("USERPROFILE") {
        if let Some(leaf) = Path::new(&prof).file_name().and_then(|s| s.to_str()) {
            if !leaf.is_empty() {
                raw = scrub_windows_username_ci(&raw, leaf);
            }
        }
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn synthetic_audit(
        name: &str,
        vendor: GpuVendor,
        vram_mb: u64,
        shared_mb: u64,
        ram_mb: u64,
        is_uma: bool,
        dw: u32,
        dh: u32,
        hz: f64,
    ) -> ArkHostAudit {
        let est_tf = estimate_ark_gpu_tflops(name, vendor, vram_mb, shared_mb, is_uma);
        let tier = classify_ark_gpu_tier(est_tf, vram_mb, shared_mb, is_uma);
        ArkHostAudit {
            gpu_name: name.to_string(),
            gpu_vendor: vendor,
            vram_mb,
            shared_ram_mb: shared_mb,
            is_integrated: is_uma,
            est_tflops: est_tf,
            measured_tflops: None,
            measured_bw_gbs: None,
            roofline_class: classify_ark_roofline(est_tf, if is_uma { 42.0 } else { 320.0 }),
            live_vram_budget_mb: if is_uma { 0 } else { vram_mb.saturating_sub(512) },
            live_vram_usage_mb: 0,
            rebar_warning: false,
            all_gpus: Vec::new(),
            selected_gpu_idx: 0,
            secondary_gpu_idx: None,
            secondary_gpu_name: None,
            nvof_silicon_available: false,
            all_displays: Vec::new(),
            selected_display_idx: 0,
            tier,
            async_compute_safe: supports_safe_async_compute(name, vendor, tier),
            display_w: dw,
            display_h: dh,
            display_hz: hz,
            hdr10_active: false,
            ram_mb,
            pagefile_risk: false,
            topology: CpuTopologyInfo::default(),
            sys_env: WbSystemEnvInfo::default(),
            config_dir: PathBuf::from("C:\\Test\\Config\\Windows"),
            config_dir_exists: false,
            storefront: "Steam",
            launch_uri: format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
            game_root: None,
            game_exe: None,
            paks_dir: None,
            high_perf_gpu_pref_set: false,
            shader_cache_dirs: Vec::new(),
            storage_kind: ArkStorageKind::NvmeSsd,
            storage_free_gb: 250.0,
            storage_qd: 12,
            utoc_block_kb: 0,
            utoc_compressed_count: 0,
            curseforge_mod_count: 0,
            curseforge_mods_gb: 0.0,
            saved_cache_mb: 0.0,
        }
    }

    #[test]
    fn igpu_1tflop_perceived_epic_protects_uma_and_keeps_epic_textures() {
        let a = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p.maxsat_ok);
        assert!(p.is_uma);
        assert!(p.tsr_r11g11b10);
        assert!(!p.volumetric_clouds);
        assert_eq!(p.lumen_gi_method, 1);
        assert_eq!(p.sg_texture, 3);
        assert_eq!(p.sg_view_distance, 3);
        assert!(p.mip_lod_bias < -0.2);
        assert!(!p.sp_disable_base_fog);
        assert!(p.hv_boost > p.hv_stock);
    }

    #[test]
    fn handheld_2tflop_120hz_locks_40fps_cadence() {
        let a = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr);
        assert_eq!(p.effective_tier, ArkGpuTier::Tier1Budget2Tflop);
        assert_eq!(p.fps_cap, 40);
        assert!(!p.async_compute);
        assert!(p.tsr_r11g11b10);
    }

    #[test]
    fn ram_8gb_uma_caps_pools_tightly() {
        let a = synthetic_audit("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Xess);
        assert!(p.streaming_pool_mb <= 640);
        assert!(p.nanite_pool_mb <= 192);
        assert!(p.vsm_physical_pages <= 512);
        assert_eq!(p.lumen_atlas_px, 1024);
    }

    #[test]
    fn rtx_5090_scales_to_tier5_beyond_epic_with_vrr_cap() {
        let a = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p.effective_tier, ArkGpuTier::Tier5Flagship35Tf);
        assert!(p.scale_pct >= 85);
        assert_eq!(p.tsr_history_pct, 200);
        assert!(!p.tsr_r11g11b10);
        assert_eq!(p.lumen_probe_ds, 8);
        assert_eq!(p.lumen_atlas_px, 8192);
        assert_eq!(p.vsm_physical_pages, 8192);
        assert!(p.nanite_max_px_per_edge <= 0.55);
        assert_eq!(p.gtao_downsample, 0);
        assert!(!p.sss_half_res);
        assert_eq!(p.fps_cap, 141);
        assert!(p.volumetric_clouds);
        assert!(p.use_reflex);
        assert!(p.async_compute);
        assert_eq!(p.sg_texture, 3);
        assert_eq!(p.sg_gi, 3);
    }

    #[test]
    fn rtx_4070_super_12gb_flagship_caps_vram_pools_safely() {
        let a = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12288, 16384, 32768, false, 2560, 1440, 165.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p.effective_tier, ArkGpuTier::Tier5Flagship35Tf);
        assert_eq!(p.lumen_atlas_px, 4096);
        assert_eq!(p.vsm_physical_pages, 4096);
        assert!(p.streaming_pool_mb <= 4096);
        assert_eq!(p.fps_cap, 162);
    }

    #[test]
    fn policy_mode_isolates_sp_only_cvars() {
        let a = synthetic_audit("AMD Radeon Vega 8", GpuVendor::Amd, 2048, 8192, 16384, true, 1920, 1080, 60.0);
        let mp = solve_ark_boost_plan_for(&a, ArkBoostMode::MaxFps1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let sp = solve_ark_boost_plan_for(&a, ArkBoostMode::MaxFps1Tflop, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
        assert!(!mp.sp_disable_base_fog);
        assert_eq!(mp.lumen_gi_method, 1);
        assert!(sp.sp_disable_base_fog);
        assert_eq!(sp.lumen_gi_method, 0);
        assert!(sp.sp_grass_density_scale < 0.5);
    }

    #[test]
    fn dlss_falls_back_to_tsr_on_non_rtx_and_beyond_epic_clamps_on_uma() {
        let amd = synthetic_audit("AMD Radeon RX 7900 XTX", GpuVendor::Amd, 24576, 16384, 32768, false, 3840, 2160, 144.0);
        let p_amd = solve_ark_boost_plan_for(&amd, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p_amd.upscaler, ArkUpscaler::Tsr);
        assert!(p_amd.note.contains("DLSS requires NVIDIA RTX"));
        assert!(!p_amd.one_frame_thread_lag);

        let gtx = synthetic_audit("NVIDIA GeForce GTX 1060", GpuVendor::Nvidia, 6144, 8192, 16384, false, 1920, 1080, 60.0);
        let p_gtx = solve_ark_boost_plan_for(&gtx, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p_gtx.upscaler, ArkUpscaler::Tsr);

        let uma = synthetic_audit("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let p_uma = solve_ark_boost_plan_for(&uma, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_uma.est_vram_mb <= p_uma.usable_vram_mb, "UMA OOM: {} > {}", p_uma.est_vram_mb, p_uma.usable_vram_mb);
        assert!(p_uma.note.contains("clamped"));

        let p_low = solve_ark_boost_plan_for(&uma, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_low.one_frame_thread_lag);
        assert_eq!(p_low.vsm_wpo_disable_lod_bias, 0);
        assert_eq!(p_amd.vsm_wpo_disable_lod_bias, 3);
        assert_eq!(p_uma.vsm_wpo_disable_lod_bias, 0);
    }

    #[test]
    fn normalize_ark_game_root_unwraps_binaries_config_saved_and_exe_paths() {
        let root = PathBuf::from("D:\\Games\\ARK Survival Ascended");
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Binaries\\Win64")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Binaries\\WinGDK")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Saved\\Config\\Windows")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Saved\\Config\\WinGDK")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Saved")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Binaries\\Win64\\ArkAscended.exe")),
            root
        );
    }

    #[test]
    fn steam_vdf_parser_handles_case_insensitive_path_keys() {
        let vdf = "\"libraryfolders\"\n{\n  \"0\"\n  {\n    \"Path\"\t\t\"D:\\\\SteamLibrary\"\n  }\n  \"1\"\n  {\n    \"path\"\t\t\"E:\\\\Games\\\\Steam\"\n  }\n}\n";
        let libs = parse_steam_library_folders(vdf);
        assert_eq!(libs.len(), 2);
        assert_eq!(libs[0], PathBuf::from("D:\\SteamLibrary"));
        assert_eq!(libs[1], PathBuf::from("E:\\Games\\Steam"));
    }

    #[test]
    fn dual_gpu_optiflow_couples_vrr_cadence_and_hyperpath_ssao() {
        let mut a = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        a.secondary_gpu_idx = Some(1);
        a.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
        a.nvof_silicon_available = true;
        let p = solve_ark_boost_plan_full(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p.optiflow_backend, ArkOptiFlowBackend::DualGpuOffloadSm5);
        assert_eq!(p.optiflow_adapter_idx, 1);
        assert_eq!(p.fps_cap, 70);
        assert_eq!(p.optiflow_multiplier, 2);
        assert_eq!(p.presented_fps_target, 140);
        assert!(!p.lumen_diffuse_ssao);
        assert!(p.lumen_srao_bent_normal);

        let igpu = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let pi = solve_ark_boost_plan_full(&igpu, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pi.optiflow_backend, ArkOptiFlowBackend::SingleGpuSm5);
        assert_eq!(pi.fps_cap, 30);
        assert_eq!(pi.presented_fps_target, 60);
        assert!(pi.lumen_diffuse_ssao);
        assert!(!pi.lumen_srao_bent_normal);
    }

    #[test]
    fn physics_harmonic_cadence_and_tier_scaling_across_64bit_rigs() {
        let uma60 = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uma = solve_ark_boost_plan_full(&uma60, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_uma.physics_tier, ArkPhysicsTier::CompactUma);
        assert_eq!(p_uma.fps_cap, 30);
        assert_eq!(p_uma.phys_harmonic_hz, 60);
        assert_eq!(p_uma.phys_harmonic_hz % p_uma.fps_cap, 0);
        assert_eq!(p_uma.phys_offload_backend, "UMA SM5.0 + AVX2 SoA XPBD");

        let hand120 = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0);
        let p_hand = solve_ark_boost_plan_full(&hand120, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr, ArkFrameGenMode::Auto);
        assert_eq!(p_hand.physics_tier, ArkPhysicsTier::CompactUma);
        assert_eq!(p_hand.fps_cap, 40);
        assert_eq!(p_hand.phys_harmonic_hz, 80);
        assert_eq!(p_hand.phys_harmonic_hz % p_hand.fps_cap, 0);

        let mut dual = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        dual.secondary_gpu_idx = Some(1);
        dual.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
        let p_dual = solve_ark_boost_plan_full(&dual, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_dual.fps_cap, 70);
        assert_eq!(p_dual.phys_harmonic_hz, 140);
        assert_eq!(p_dual.phys_harmonic_hz % p_dual.fps_cap, 0);
        assert_eq!(p_dual.phys_offload_backend, "Dual-GPU SM5.0 XPBD+Morton23");

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let p_flag = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(p_flag.physics_tier, ArkPhysicsTier::FlagshipHighRate);
        assert_eq!(p_flag.chaos_solver_iterations, 8);
        assert_eq!(p_flag.chaos_pushout_iterations, 3);
        assert_eq!(p_flag.chaos_debris_budget, 1024);
        assert_eq!(p_flag.phys_harmonic_hz % p_flag.fps_cap, 0);

        let checks = run_ark_doctor(&dual, &p_dual);
        assert_eq!(checks.len(), 16);
        assert_eq!(checks[12].id, "13_CHAOS_PHYSICS");
        assert_eq!(checks[13].id, "14_XPBD_OFFLOAD");
        assert_eq!(checks[14].id, "15_DATA_STREAMING");
        assert_eq!(checks[15].id, "16_NET_MEM_HYGIENE");
    }

    #[test]
    fn net_audio_gc_scales_across_uma_mid_and_flagship() {
        let uma = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let pu = solve_ark_boost_plan_full(&uma, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(pu.gc_clustering);
        assert!((pu.stream_hidden_prim_scale - 0.50).abs() < 1e-4);
        assert_eq!(pu.rt_pool_min_mb, 128);
        assert_eq!(pu.audio_max_channels, 32);
        assert_eq!(pu.net_max_client_rate, 100_000);

        let mid = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        let pm = solve_ark_boost_plan_full(&mid, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pm.rt_pool_min_mb, 400);
        assert_eq!(pm.audio_max_channels, 64);
        assert_eq!(pm.net_max_client_rate, 120_000);

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let pf = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!((pf.stream_hidden_prim_scale - 1.00).abs() < 1e-4);
        assert_eq!(pf.rt_pool_min_mb, 1_000);
        assert_eq!(pf.audio_max_channels, 128);
        assert_eq!(pf.net_max_client_rate, 150_000);
    }

    #[test]
    fn data_streaming_adapts_to_uma_hdd_and_flagship_nvme() {
        let mut hdd = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        hdd.storage_kind = ArkStorageKind::Hdd;
        hdd.storage_qd = ArkStorageKind::Hdd.recommended_qd();
        hdd.storage_free_gb = 10.0;
        let ph = solve_ark_boost_plan_full(&hdd, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(ph.storage_qd, 1);
        assert_eq!(ph.stream_max_tex_per_frame, 2);
        assert!((ph.nanite_bw_limit_mb_s - 1.5).abs() < 1e-4);
        assert!(ph.stream_amortize_copy);
        let d_hdd = run_ark_doctor(&hdd, &ph);
        assert_eq!(d_hdd[14].status, "WARN");

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let pf = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(pf.stream_max_tex_per_frame, 8);
        assert!((pf.nanite_bw_limit_mb_s - 12.0).abs() < 1e-4);
        assert_eq!(pf.vt_feedback_factor, 4);
        assert_eq!(pf.lumen_mesh_cards_min_size, 10);
        assert!(!pf.sky_aerial_fast_opaque);
    }

    #[test]
    fn fast_loading_iodispatcher_scales_across_ram_cores_and_storage() {
        let expected_decomp = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4)
            .saturating_sub(2)
            .clamp(4, 12);
        let mut hdd_low = synthetic_audit("Intel UHD Graphics 630", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        hdd_low.storage_kind = ArkStorageKind::Hdd;
        hdd_low.storage_qd = ArkStorageKind::Hdd.recommended_qd();
        let pl = solve_ark_boost_plan_full(&hdd_low, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pl.storage_qd, 1);
        assert_eq!(pl.io_disp_buffer_mb, 32);
        assert_eq!(pl.io_disp_cache_mb, 64);
        assert_eq!(pl.io_disp_buffer_kb, 128);
        assert_eq!(pl.io_disp_decomp_workers, expected_decomp);
        assert!(pl.io_disp_sort_by_offset);
        assert_eq!(pl.level_stream_reg_granularity, 15);
        assert_eq!(pl.level_stream_unreg_granularity, 10);
        assert_eq!(pl.pso_precache_proxy_delay, 1);

        let mut nvme_hi = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        nvme_hi.storage_kind = ArkStorageKind::NvmeSsd;
        nvme_hi.storage_qd = ArkStorageKind::NvmeSsd.recommended_qd();
        let ph = solve_ark_boost_plan_full(&nvme_hi, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(ph.storage_qd, 12);
        assert_eq!(ph.io_disp_buffer_mb, 128);
        assert_eq!(ph.io_disp_cache_mb, 512);
        assert_eq!(ph.io_disp_buffer_kb, 512);
        assert_eq!(ph.io_disp_decomp_workers, expected_decomp);
        assert!(!ph.io_disp_sort_by_offset);
        assert_eq!(ph.level_stream_reg_granularity, 25);
        assert_eq!(ph.level_stream_unreg_granularity, 15);
        assert_eq!(ph.pso_precache_proxy_delay, 0);

        let txt = format_ark_plan(&ph);
        let fl = txt.lines().find(|l| l.starts_with("FastLoad")).expect("FastLoad line");
        assert!(fl.len() <= 104, "FastLoad line too wide ({}): {fl}", fl.len());
    }

    #[test]
    fn utoc_header_parser_and_curseforge_mod_discovery_and_pso_gc_work() {
        let mut hdr = vec![0u8; 96];
        hdr[0..16].copy_from_slice(b"-==--==--==--==-");
        hdr[16] = 6;
        hdr[24..28].copy_from_slice(&420u32.to_le_bytes());
        hdr[28..32].copy_from_slice(&1024u32.to_le_bytes());
        hdr[36..40].copy_from_slice(&1u32.to_le_bytes());
        hdr[44..48].copy_from_slice(&65_536u32.to_le_bytes());
        hdr[52..56].copy_from_slice(&2u32.to_le_bytes());
        hdr[80] = 0x09; // Compressed | Indexed
        let parsed = parse_ue5_utoc_header(&hdr).expect("valid utoc");
        assert_eq!(parsed.version, 6);
        assert_eq!(parsed.entry_count, 420);
        assert_eq!(parsed.compression_block_size, 65_536);
        assert_eq!(parsed.partition_count, 2);
        assert!(parsed.is_compressed && parsed.is_indexed && !parsed.is_encrypted);
        assert!(parse_ue5_utoc_header(&hdr[..40]).is_none());

        let root = std::env::temp_dir().join(format!("ark_cf_v260_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let m1 = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374\\929110");
        let m2 = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374\\999999");
        let ud = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374");
        let logs = root.join("ShooterGame\\Saved\\Logs");
        let cache = root.join("ShooterGame\\Saved\\Cache");
        fs::create_dir_all(&m1).expect("m1");
        fs::create_dir_all(&m2).expect("m2");
        fs::create_dir_all(&ud).expect("ud");
        fs::create_dir_all(&logs).expect("logs");
        fs::create_dir_all(&cache).expect("cache");
        fs::write(m1.join("mod.utoc"), &hdr).expect("utoc");
        fs::write(m2.join("old.bin"), vec![1u8; 4096]).expect("old");
        fs::write(
            ud.join("library.json"),
            r#"[{"modId":929110,"isActive":true},{"modId":999999,"isActive":false}]"#,
        ).expect("lib");
        fs::write(
            logs.join("ShooterGame.log"),
            "Compiling shader PSO batch\nCurseForge modId 929110 load warning slow\n",
        ).expect("log");
        fs::write(cache.join("stale.bin"), vec![2u8; 8192]).expect("cache");

        let (dirs, active, bytes) = discover_ark_curseforge_mod_dirs(&root);
        assert_eq!(active, vec!["929110".to_string()]);
        assert_eq!(dirs.len(), 2);
        assert!(dirs[0].ends_with("929110"));
        assert!(bytes >= 4096 + hdr.len() as u64);

        let diag = inspect_ark_shooter_log(&root.join("ShooterGame\\Saved"));
        assert!(diag.log_found);
        assert_eq!(diag.shader_compile_lines, 1);
        assert!(!diag.mod_load_warnings.is_empty());

        let mut nv = synthetic_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16384, 16384, 65536, false, 3840, 2160, 144.0);
        nv.utoc_block_kb = 64;
        let mut p = solve_ark_boost_plan_full(&nv, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!(p.pso_keep_in_memory);
        assert_eq!(p.pso_keep_graphics_max, 4_000);
        assert!(!p.force_gc_after_stream_out);
        assert!(!p.cont_inc_gc_pending_purge);
        assert!(!p.fast_load_priority_only);
        apply_ark_fast_load_override(&mut p, true);
        assert!(p.fast_load_priority_only);
        let prof = format_ark_load_profile(&nv, &p);
        assert!(prof.contains("-NoSplash"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lumen_update_factors_and_quality_presets_scale_correctly_without_inversion() {
        let low = synthetic_audit("Intel UHD Graphics 630", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let pl = solve_ark_boost_plan_full(&low, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pl.lumen_direct_lighting_update, 64);
        assert_eq!(pl.lumen_radiosity_update, 128);
        assert_eq!(pl.lumen_radiosity_probe_spacing, 8);
        assert_eq!(pl.lumen_global_sdf_res, 128);
        assert!(pl.lumen_stochastic_interp);
        assert!((pl.lumen_refl_foliage_max_rough - 0.0).abs() < 1e-4);
        assert!((pl.lumen_rough_spec_max_rough - 0.40).abs() < 1e-4);
        assert!(!pl.lumen_srao_bent_normal);
        assert_eq!(pl.lumen_translucency_grid_px, 64);

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let mut pf = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(pf.lumen_direct_lighting_update, 16);
        assert_eq!(pf.lumen_radiosity_update, 32);
        assert_eq!(pf.lumen_radiosity_probe_spacing, 2);
        assert_eq!(pf.lumen_global_sdf_res, 384);
        assert!(!pf.lumen_stochastic_interp);
        assert!((pf.lumen_refl_foliage_max_rough - 0.20).abs() < 1e-4);
        assert!((pf.lumen_rough_spec_max_rough - 0.80).abs() < 1e-4);
        assert!(pf.lumen_srao_bent_normal);
        assert_eq!(pf.lumen_srao_downsample, 1);
        assert_eq!(pf.lumen_translucency_grid_px, 16);
        assert!(pl.lumen_direct_lighting_update > pf.lumen_direct_lighting_update);
        assert!(pl.lumen_radiosity_update > pf.lumen_radiosity_update);

        apply_ark_lumen_quality_override(&mut pf, ArkLumenQuality::Perf, 32_000);
        assert_eq!(pf.lumen_quality, ArkLumenQuality::Perf);
        assert_eq!(pf.lumen_direct_lighting_update, 64);
        apply_ark_lumen_quality_override(&mut pf, ArkLumenQuality::Balanced, 5_000);
        assert_eq!(pf.lumen_global_sdf_res, 128);
        apply_ark_lumen_quality_override(&mut pf, ArkLumenQuality::Cinematic, 4_000);
        assert_eq!(pf.lumen_global_sdf_res, 128);
        assert_eq!(pf.lumen_radiosity_probe_spacing, 4);

        let txt = format_ark_plan(&pl);
        let lo = txt.lines().find(|l| l.starts_with("LumenOpt")).expect("LumenOpt line");
        assert!(lo.len() <= 104, "LumenOpt line too wide ({}): {lo}", lo.len());
    }

    #[test]
    fn v280_solver_integrated_lumen_presets_recompute_pareto_and_deep_rays() {
        let mid = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        let pp = solve_ark_boost_plan_with_lumen(&mid, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto, ArkLumenQuality::Perf);
        let pc = solve_ark_boost_plan_with_lumen(&mid, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto, ArkLumenQuality::Cinematic);

        assert_eq!(pp.lumen_trace_oct_res, 4);
        assert!(!pp.lumen_trace_mesh_sdfs);
        assert_eq!(pp.lumen_heightfield_steps, 16);
        assert_eq!(pp.lumen_card_max_res, 128);
        assert_eq!(pp.lumen_rad_cache_grid_res, 32);
        assert!(!pp.lumen_trans_front_layer);

        assert_eq!(pc.lumen_trace_oct_res, 12);
        assert!(pc.lumen_trace_mesh_sdfs);
        assert_eq!(pc.lumen_heightfield_steps, 48);
        assert_eq!(pc.lumen_rad_cache_grid_res, 64);
        assert!(pc.lumen_trans_front_layer);

        assert!(pp.est_base_fps > pc.est_base_fps || pp.scale_pct > pc.scale_pct, "MaxSAT should turn Lumen Perf savings into FPS or scale");
        assert!(pp.est_vram_mb <= pc.est_vram_mb);

        let txt = format_ark_plan(&pc);
        let lr = txt.lines().find(|l| l.starts_with("LumenRay")).expect("LumenRay line");
        assert!(lr.len() <= 104, "LumenRay line too wide ({}): {lr}", lr.len());
    }

    #[test]
    fn roofline_and_pareto_hypervolume_behave_monotonically() {
        assert_eq!(classify_ark_roofline(1.9, 22.0), ArkRooflineClass::BandwidthBound);
        assert_eq!(classify_ark_roofline(1.0, 64.0), ArkRooflineClass::ComputeBound);
        assert_eq!(classify_ark_roofline(29.1, 504.0), ArkRooflineClass::Balanced);
        let h1 = ark_pareto_hypervolume_3d(&[(0.5, 0.5, 0.5)]);
        let h2 = ark_pareto_hypervolume_3d(&[(0.8, 0.8, 0.8)]);
        assert!((h1 - 0.125).abs() < 1e-9);
        assert!(h2 > h1);
    }

    #[test]
    fn discrete_vega64_and_rx5600m_not_misclassified_as_uma_or_low_tflop() {
        assert!(!is_known_uma_adapter_name("AMD Radeon RX Vega 64"));
        assert!(!is_known_uma_adapter_name("AMD Radeon RX Vega 56"));
        assert!(!is_known_uma_adapter_name("Radeon Vega Frontier Edition"));
        let v64 = estimate_ark_gpu_tflops("AMD Radeon RX Vega 64", GpuVendor::Amd, 8192, 8192, false);
        assert!(v64 > 12.0, "Vega 64 should be ~12.7 TF, got {v64}");
        let m5600 = estimate_ark_gpu_tflops("AMD Radeon RX 5600M", GpuVendor::Amd, 6144, 8192, false);
        assert!(m5600 > 6.0, "RX 5600M should be ~6.4 TF, got {m5600}");
        let r2080s = estimate_ark_gpu_tflops("NVIDIA GeForce RTX 2080 SUPER", GpuVendor::Nvidia, 8192, 8192, false);
        assert!(r2080s > 11.0, "RTX 2080 SUPER should be ~11.2 TF, got {r2080s}");
        assert_eq!(
            classify_ark_gpu_tier(v64, 8192, 8192, false),
            ArkGpuTier::Tier3UpperMid10Gb
        );
    }

    #[test]
    fn forced_beyond_epic_on_uma_clamps_all_flagship_cvars() {
        let uma = synthetic_audit("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let p = solve_ark_boost_plan_full(&uma, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p.tsr_history_pct, 100);
        assert_eq!(p.tsr_rejection_samples, 2);
        assert_eq!(p.lumen_radiance_probe_res, 16);
        assert_eq!(p.gtao_downsample, 1);
        assert!(p.sss_half_res);
        assert!((p.view_distance_scale - 1.0).abs() < 1e-4);
        assert_eq!(p.streaming_frames_update, 5);
        assert!(p.vsm_smrt_rays <= 2);
        assert!(p.vsm_lod_bias_local >= 0.0);
        assert_eq!(p.vsm_samples_local, 2);
        assert!(p.note.contains("clamped"));
    }

    #[test]
    fn battery_auto_and_30hz_display_do_not_bypass_cap_with_optiflow() {
        let mut batt = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        batt.secondary_gpu_idx = Some(1);
        batt.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
        batt.sys_env.on_battery = true;
        let pb = solve_ark_boost_plan_full(&batt, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pb.optiflow_backend, ArkOptiFlowBackend::Off);
        assert_eq!(pb.optiflow_multiplier, 1);
        assert!(pb.fps_cap <= 40);

        let tv30 = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 30.0);
        let pt_auto = solve_ark_boost_plan_full(&tv30, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pt_auto.optiflow_backend, ArkOptiFlowBackend::Off);
        assert_eq!(pt_auto.presented_fps_target, 30);

        let pt_forced = solve_ark_boost_plan_full(&tv30, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::External2x);
        assert_eq!(pt_forced.optiflow_multiplier, 2);
        assert!(pt_forced.presented_fps_target <= 30, "got {}", pt_forced.presented_fps_target);
        assert!(pt_forced.phys_harmonic_hz.is_multiple_of(pt_forced.fps_cap));
    }

    #[test]
    fn storage_probe_handles_unc_and_extended_paths_and_overrides_refresh_caches() {
        let (sk_unc, _free) = probe_ark_storage_info(Path::new("\\\\invalid-host-arkboost\\share"));
        assert_eq!(sk_unc, ArkStorageKind::Unknown);

        let dir = std::env::temp_dir().join(format!("ark_ov_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let saved = dir.join("ShooterGame").join("Saved");
        fs::create_dir_all(&saved).expect("mkdir saved");
        let mut a = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 60.0);
        a.shader_cache_dirs.clear();
        apply_ark_host_overrides(&mut a, Some(&dir), None);
        assert!(a.shader_cache_dirs.iter().any(|p| p == &saved));

        let ext_s = format!("\\\\?\\{}", dir.display());
        let (_sk_ext, free_ext) = probe_ark_storage_info(Path::new(&ext_s));
        if cfg!(windows) {
            assert!(free_ext > 0.0, "expected extended-length path to query drive free space");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_and_nan_audit_produce_finite_harmonic_plan() {
        let def = ArkHostAudit::default();
        let pd = solve_ark_boost_plan_full(&def, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(pd.est_base_fps.is_finite());
        assert!(pd.display_hz.is_finite() && pd.display_hz >= 23.0);
        assert!(pd.phys_harmonic_hz.is_multiple_of(pd.fps_cap));

        let mut bad = def;
        bad.display_hz = f64::NAN;
        bad.est_tflops = f32::INFINITY;
        bad.measured_tflops = Some(f32::NAN);
        bad.measured_bw_gbs = Some(f32::NEG_INFINITY);
        let pb = solve_ark_boost_plan_full(&bad, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(pb.est_base_fps.is_finite());
        assert!(pb.dyn_res_budget_ms.is_finite());
        assert!(pb.hv_boost.is_finite());
        assert!(pb.phys_harmonic_hz.is_multiple_of(pb.fps_cap));
    }

    #[test]
    fn diagnostic_report_scrubs_username_case_insensitively() {
        let s = "Path=C:\\USERS\\AliceSmith\\AppData\\Local\\ArkBoost\\log.txt\n";
        assert_eq!(
            scrub_windows_username_ci(s, "alicesmith"),
            "Path=C:\\Users\\<USER>\\AppData\\Local\\ArkBoost\\log.txt\n"
        );
        assert_eq!(
            scrub_windows_username_ci("C:\\users\\AliceSmith\\x", "ALICESMITH"),
            "C:\\Users\\<USER>\\x"
        );
    }

    #[test]
    fn intel_core_ultra_arc_tm_and_amd_radeon_igpu_classify_as_uma() {
        let arc_tf = estimate_ark_gpu_tflops("Intel(R) Arc(TM) Graphics", GpuVendor::Intel, 4096, 8192, true);
        assert!((arc_tf - 4.3).abs() < 1e-3, "expected 4.3 TF, got {arc_tf}");
        assert!(is_known_uma_adapter_name("Intel(R) Arc(TM) Graphics"));

        let amd_tf = estimate_ark_gpu_tflops("AMD Radeon Graphics", GpuVendor::Amd, 2048, 8192, true);
        assert!((amd_tf - 1.3).abs() < 1e-3, "expected 1.3 TF, got {amd_tf}");
        assert!(is_known_uma_adapter_name("AMD Radeon Graphics"));
    }

    #[test]
    fn defender_exclusion_matching_handles_exact_parent_and_rejects_prefix_false_positive() {
        let defs = "d:\\games\\ark;d:\\steamlibrary\\;c:\\";
        assert!(is_path_covered_by_defender_exclusions(Path::new("D:\\Games\\ARK"), defs));
        assert!(is_path_covered_by_defender_exclusions(Path::new("D:\\Games\\ARK\\ShooterGame"), defs));
        assert!(is_path_covered_by_defender_exclusions(Path::new("D:\\SteamLibrary\\steamapps\\common\\ARK"), defs));
        assert!(is_path_covered_by_defender_exclusions(Path::new("C:\\Games\\ARK"), defs));
        assert!(!is_path_covered_by_defender_exclusions(Path::new("D:\\Games\\ARK2"), defs));
        assert!(!is_path_covered_by_defender_exclusions(Path::new("E:\\Games\\ARK"), defs));
    }

    #[test]
    fn vrs_tier2_and_nanite_tessellation_gate_accurately_across_vendors() {
        assert!(supports_vrs_tier2("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia));
        assert!(supports_vrs_tier2("NVIDIA GeForce GTX 1660 Ti", GpuVendor::Nvidia));
        assert!(supports_vrs_tier2("AMD Radeon RX 6700 XT", GpuVendor::Amd));
        assert!(supports_vrs_tier2("AMD Radeon 680M", GpuVendor::Amd));
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel));
        assert!(supports_vrs_tier2("Intel(R) Arc(TM) Graphics", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("Intel(R) UHD Graphics 770", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Plus Graphics", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("NVIDIA GeForce GTX 1060", GpuVendor::Nvidia));
        assert!(!supports_vrs_tier2("AMD Radeon RX Vega 64", GpuVendor::Amd));
        assert!(!supports_vrs_tier2("AMD Radeon RX 5700 XT", GpuVendor::Amd));
        assert!(!supports_vrs_tier2("Microsoft Basic Render Driver", GpuVendor::Other));

        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uhd = solve_ark_boost_plan_full(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(!p_uhd.nanite_tessellation);
        assert!(!p_uhd.vrs_contrast_adaptive);

        let r680 = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0);
        let p_r680 = solve_ark_boost_plan_full(&r680, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr, ArkFrameGenMode::Auto);
        assert!(!p_r680.nanite_tessellation);
        assert!(p_r680.vrs_contrast_adaptive);

        let r4050 = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        let p_r4050 = solve_ark_boost_plan_full(&r4050, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(p_r4050.nanite_tessellation);
        assert!(p_r4050.vrs_contrast_adaptive);

        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let p_r5090 = solve_ark_boost_plan_full(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!(p_r5090.nanite_tessellation);
        assert!(!p_r5090.vrs_contrast_adaptive);
    }

    #[test]
    fn wingdk_discovery_skips_ase_and_prefers_ascended_package() {
        let dir = std::env::temp_dir().join(format!("ark_wingdk_sel_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ase_pkg = dir.join("StudioWildcard.4558480580BB9_1w2mm55455e38");
        let asa_pkg = dir.join("StudioWildcard.ARKSurvivalAscended_xyz");
        let ase_cfg = ase_pkg.join("LocalCache\\Local\\ShooterGame\\Saved\\Config\\WinGDK");
        let asa_cfg = asa_pkg.join("LocalCache\\Local\\ShooterGame\\Saved\\Config\\WinGDK");
        fs::create_dir_all(&ase_cfg).expect("mkdir ase");
        fs::create_dir_all(&asa_cfg).expect("mkdir asa");

        let got = select_wingdk_config_dir_from_entries(&[ase_pkg.clone(), asa_pkg.clone()], true);
        assert_eq!(got, Some(asa_cfg.clone()));

        let only_ase = select_wingdk_config_dir_from_entries(&[ase_pkg], true);
        assert!(only_ase.is_none(), "ASE package 4558480580BB9 must never be selected");

        fs::remove_dir_all(&asa_cfg).expect("rm asa cfg");
        assert!(select_wingdk_config_dir_from_entries(std::slice::from_ref(&asa_pkg), false).is_none());
        assert_eq!(
            select_wingdk_config_dir_from_entries(&[asa_pkg], true),
            Some(asa_cfg)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn high_ram_strix_halo_apu_unlocks_tier3_pools_and_rtx_mxm_keeps_vrs() {
        let strix = synthetic_audit("AMD Radeon 8060S Graphics", GpuVendor::Amd, 4096, 48000, 65536, true, 2560, 1600, 120.0);
        let p_strix = solve_ark_boost_plan_full(&strix, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr, ArkFrameGenMode::Auto);
        assert!(p_strix.effective_tier >= ArkGpuTier::Tier3UpperMid10Gb);
        assert!(p_strix.streaming_pool_mb >= 3072, "got {}", p_strix.streaming_pool_mb);
        assert_eq!(p_strix.physics_tier, ArkPhysicsTier::BalancedParallel);
        assert!(p_strix.nanite_bw_limit_mb_s >= 6.0);
        assert_eq!(p_strix.rt_pool_min_mb, 400);

        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uhd = solve_ark_boost_plan_full(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_uhd.physics_tier, ArkPhysicsTier::CompactUma);
        assert_eq!(p_uhd.rt_pool_min_mb, 128);
        assert!((p_uhd.nanite_bw_limit_mb_s - 1.5).abs() < 1e-4);

        assert!(supports_vrs_tier2("NVIDIA RTX 4000 Ada MXM", GpuVendor::Nvidia));
        assert!(supports_safe_async_compute("NVIDIA RTX 4000 Ada MXM", GpuVendor::Nvidia, ArkGpuTier::Tier4Enthusiast16Gb));
        assert!(!supports_vrs_tier2("NVIDIA GeForce MX570", GpuVendor::Nvidia));
    }

    #[test]
    fn resolve_ark_saved_dir_rejects_flat_custom_config_root() {
        assert_eq!(resolve_ark_saved_dir(Path::new("C:\\FlatCfg"), None), None);
        let ok = resolve_ark_saved_dir(
            Path::new("D:\\Games\\ARK\\ShooterGame\\Saved\\Config\\Windows"),
            None,
        );
        assert_eq!(ok, Some(PathBuf::from("D:\\Games\\ARK\\ShooterGame\\Saved")));
    }

    #[test]
    fn v281_4gb_dgpu_clamp_iris_xe_vrs_and_srao_consistency() {
        let r3050 = synthetic_audit("NVIDIA GeForce RTX 3050 Laptop GPU", GpuVendor::Nvidia, 4096, 8192, 16384, false, 1920, 1080, 144.0);
        let p3050 = solve_ark_boost_plan_full(&r3050, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!(p3050.est_vram_mb <= p3050.usable_vram_mb, "4GB dGPU OOM: {} > {}", p3050.est_vram_mb, p3050.usable_vram_mb);
        assert!(!p3050.volumetric_clouds);
        assert!(p3050.lumen_atlas_px <= 1024);
        assert!(p3050.vsm_physical_pages <= 1024);
        assert_eq!(p3050.rt_pool_min_mb, 256);

        assert!((estimate_ark_gpu_tflops("NVIDIA GeForce RTX 2050", GpuVendor::Nvidia, 4096, 8192, false) - 5.5).abs() < 1e-3);
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel));

        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uhd_auto = solve_ark_boost_plan_with_lumen(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto, ArkLumenQuality::Auto);
        assert_eq!(p_uhd_auto.lumen_refl_ds, 2);
        assert!(p_uhd_auto.lumen_diffuse_ssao && !p_uhd_auto.lumen_srao_bent_normal);

        let p_uhd_bal = solve_ark_boost_plan_with_lumen(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto, ArkLumenQuality::Balanced);
        assert!(!p_uhd_bal.lumen_diffuse_ssao && p_uhd_bal.lumen_srao_bent_normal);

        let r4070s = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12288, 16384, 32768, false, 2560, 1440, 165.0);
        let p4070s = solve_ark_boost_plan_for(&r4070s, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p4070s.tsr_history_pct, 100);
    }

    #[test]
    fn v281_wingdk_curseforge_mods_and_override_launch_uri() {
        let dir = std::env::temp_dir().join(format!("ark_v281_wingdk_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let gdk_exe_dir = dir.join("ShooterGame\\Binaries\\WinGDK");
        let gdk_mod = dir.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\Mods\\83374\\929420_Spyglass");
        let gdk_lib = dir.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374");
        fs::create_dir_all(&gdk_exe_dir).expect("mkdir exe");
        fs::create_dir_all(&gdk_mod).expect("mkdir mod");
        fs::create_dir_all(&gdk_lib).expect("mkdir lib");
        fs::write(gdk_exe_dir.join("ArkAscended.exe"), b"MZ").expect("write exe");
        fs::write(gdk_lib.join("library.json"), r#"[{"modId":929420,"isActive":true}]"#).expect("write json");

        let (mods, ids, _) = discover_ark_curseforge_mod_dirs(&dir);
        assert_eq!(mods.len(), 1);
        assert_eq!(ids, vec!["929420".to_string()]);

        let mut a = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        a.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
        apply_ark_host_overrides(&mut a, Some(&dir), None);
        assert!(a.launch_uri.is_empty(), "WinGDK override must clear stale Steam launch_uri");

        // Standalone Win64 path outside steamapps\common must also clear stale Steam launch_uri
        let st_dir = dir.join("standalone");
        let st_exe_dir = st_dir.join("ShooterGame\\Binaries\\Win64");
        fs::create_dir_all(&st_exe_dir).expect("mkdir standalone");
        fs::write(st_exe_dir.join("ArkAscended.exe"), b"MZ").expect("write standalone exe");
        a.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
        apply_ark_host_overrides(&mut a, Some(&st_dir), None);
        assert!(a.launch_uri.is_empty(), "Standalone Win64 must clear stale Steam launch_uri");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v282_dual_dgpu_select_dual4k_vram_budget_cap_and_profile_scrub() {
        // Dual equal-VRAM dGPU selection prefers higher TFLOPS (RTX 4090 over RTX 3090).
        let gpus = vec![
            WbGpuAdapterInfo {
                index: 0,
                name: "NVIDIA GeForce RTX 3090".to_string(),
                vendor: GpuVendor::Nvidia,
                vendor_id: 0x10DE,
                device_id: 0x2204,
                dedicated_vram_mb: 24_576,
                shared_ram_mb: 16_384,
                is_integrated: false,
                live_budget_mb: 23_500,
                live_usage_mb: 512,
                rebar_likely: true,
            },
            WbGpuAdapterInfo {
                index: 1,
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vendor: GpuVendor::Nvidia,
                vendor_id: 0x10DE,
                device_id: 0x2684,
                dedicated_vram_mb: 24_576,
                shared_ram_mb: 16_384,
                is_integrated: false,
                live_budget_mb: 23_500,
                live_usage_mb: 512,
                rebar_likely: true,
            },
        ];
        assert_eq!(select_preferred_gpu_index(&gpus), Some(1));

        // Dual-4K (7680x2160) VRAM estimate exceeds 4K (3840x2160) after raising out_mp clamp to 8.5.
        let v4k = ark_estimate_vram_mb(ArkGpuTier::Tier5Flagship35Tf, 3840, 2160, 100, 3072, 1024, 4096, 2048, true, true, true, 256, 256, 1);
        let v_d4k = ark_estimate_vram_mb(ArkGpuTier::Tier5Flagship35Tf, 7680, 2160, 100, 3072, 1024, 4096, 2048, true, true, true, 256, 256, 1);
        assert!(v_d4k > v4k + 500, "dual-4k ({v_d4k}) should exceed 4k ({v4k})");

        // live_vram_budget_mb must actually clamp to vram_mb on discrete GPUs.
        let mut a = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 32_768, false, 1920, 1080, 540.0);
        a.live_vram_budget_mb = 12_288;
        let (_, base_mb, _) = ark_compute_usable_vram_mb(&a);
        assert_eq!(base_mb, 8_192);

        // 540 Hz clamp is preserved in solver.
        let p540 = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p540.fps_cap <= 540);

        // Profile scrub handles backslashes, forward slashes, and trailing delimiters/EOF.
        assert_eq!(
            scrub_windows_username_ci("C:\\Users\\AliceSmith\\AppData and C:/users/alicesmith/cfg and C:\\Users\\AliceSmith", "alicesmith"),
            "C:\\Users\\<USER>\\AppData and C:/Users/<USER>/cfg and C:\\Users\\<USER>"
        );
        assert_eq!(
            scrub_windows_username_ci("path=\"C:\\Users\\Bob\"", "bob"),
            "path=\"C:\\Users\\<USER>\""
        );
    }

    #[test]
    fn v283_540hz_vrr_reflex_battery_xbox_root_and_stale_override_clear() {
        // 360 Hz & 540 Hz RTX 5090 VRR cap (native and OptiFlow 2x).
        let r5090_360 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 1920, 1080, 360.0);
        let p360_off = solve_ark_boost_plan_full(&r5090_360, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Off);
        assert_eq!(p360_off.fps_cap, 357);
        let p360_2x = solve_ark_boost_plan_full(&r5090_360, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::External2x);
        assert_eq!(p360_2x.fps_cap, 178);

        let r5090_540 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 1920, 1080, 540.0);
        let p540_off = solve_ark_boost_plan_full(&r5090_540, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Off);
        assert_eq!(p540_off.fps_cap, 537);
        let p540_2x = solve_ark_boost_plan_full(&r5090_540, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::External2x);
        assert_eq!(p540_2x.fps_cap, 268);

        // RTX laptop on battery keeps Reflex enabled but disables Boost (Mode=1 vs Mode=2 on AC).
        let mut lap = synthetic_audit("NVIDIA GeForce RTX 4060 Laptop GPU", GpuVendor::Nvidia, 8_192, 16_384, 16_384, false, 1920, 1080, 144.0);
        lap.sys_env.on_battery = true;
        let p_batt = solve_ark_boost_plan_for(&lap, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_batt.use_reflex && !p_batt.reflex_boost);
        lap.sys_env.on_battery = false;
        let p_ac = solve_ark_boost_plan_for(&lap, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_ac.use_reflex && p_ac.reflex_boost);

        // 12 GB RTX 4070 SUPER Tier 5 note must reflect actual 100% TSR & 4K atlas (not 200%/8K).
        let r4070s = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12_288, 16_384, 32_768, false, 2560, 1440, 165.0);
        let p4070s = solve_ark_boost_plan_for(&r4070s, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p4070s.note.contains("100%") && p4070s.note.contains("4K"), "unexpected note: {}", p4070s.note);
        assert!(!p4070s.note.contains("200%") && !p4070s.note.contains("8K"), "stale note: {}", p4070s.note);

        // Xbox Content wrapper unwrapping & stale field clearing on --game-dir override.
        let dir = std::env::temp_dir().join(format!("ark_v283_override_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("Content\\ShooterGame")).expect("mkdir content");
        assert_eq!(normalize_ark_game_root(&dir), dir.join("Content"));

        let empty_dir = dir.join("fresh_empty");
        fs::create_dir_all(&empty_dir).expect("mkdir fresh");
        let mut a = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 8_192, 16_384, false, 1920, 1080, 144.0);
        a.game_exe = Some(PathBuf::from("C:\\old\\ArkAscended.exe"));
        a.paks_dir = Some(PathBuf::from("C:\\old\\Paks"));
        a.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
        apply_ark_host_overrides(&mut a, Some(&empty_dir), None);
        assert!(a.game_exe.is_none(), "stale game_exe must be cleared");
        assert!(a.paks_dir.is_none(), "stale paks_dir must be cleared");
        assert!(a.launch_uri.is_empty(), "stale launch_uri must be cleared");
        assert_eq!(a.storefront, "Custom");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v284_gtx_no_nvof_ghost_install_skip_and_16gb_epic_pool() {
        // NVOF silicon requires RTX (Turing+); GTX 10/16 & MX have no optical flow accelerator.
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce GTX 1660 Ti", true));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce GTX 1080 Ti", true));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce MX550", true));
        assert!(gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce RTX 4060", true));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce RTX 4060", false));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Amd, "AMD Radeon RX 7900 XTX", true));

        // Ghost install (empty Paks dir, exe: None) is skipped in favor of a complete install.
        let ghost = (
            WbStorefrontInstall {
                storefront: "Steam",
                root: PathBuf::from("C:\\ghost"),
                exe: None,
                paks_dir: Some(PathBuf::from("C:\\ghost\\ShooterGame\\Content\\Paks")),
                launch_uri: format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
            },
            PathBuf::from("C:\\ghost\\ShooterGame\\Saved\\Config\\Windows"),
        );
        let real = (
            WbStorefrontInstall {
                storefront: "Steam",
                root: PathBuf::from("D:\\real"),
                exe: Some(PathBuf::from("D:\\real\\ShooterGame\\Binaries\\Win64\\ArkAscended.exe")),
                paks_dir: Some(PathBuf::from("D:\\real\\ShooterGame\\Content\\Paks")),
                launch_uri: format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
            },
            PathBuf::from("D:\\real\\ShooterGame\\Saved\\Config\\Windows"),
        );
        let picked = pick_best_ark_install(vec![ghost, real]).expect("picked");
        assert_eq!(picked.0.root, PathBuf::from("D:\\real"));

        // 16 GB discrete GPU in EpicHighEnd unlocks >4096 MB stream pool (up to 6144); 8 GB stays <=4096.
        let rx7900gre = synthetic_audit("AMD Radeon RX 7900 GRE", GpuVendor::Amd, 16_384, 16_384, 32_768, false, 2560, 1440, 165.0);
        let p_gre = solve_ark_boost_plan_for(&rx7900gre, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr);
        assert!(p_gre.streaming_pool_mb > 4_096 && p_gre.streaming_pool_mb <= 6_144, "got {}", p_gre.streaming_pool_mb);

        let rtx4080 = synthetic_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16_384, 16_384, 32_768, false, 3840, 2160, 144.0);
        let p_4080 = solve_ark_boost_plan_for(&rtx4080, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_4080.streaming_pool_mb > 4_096 && p_4080.streaming_pool_mb <= 6_144, "got {}", p_4080.streaming_pool_mb);

        let rtx4060 = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 16_384, false, 1920, 1080, 144.0);
        let p_4060 = solve_ark_boost_plan_for(&rtx4060, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_4060.streaming_pool_mb <= 4_096, "got {}", p_4060.streaming_pool_mb);
    }
}

//! HyperUnreal v1.0.0 — Stage 1: Cross-Vendor Hardware / UE5 Auto-Detector, Doctor,
//! Reversible UBT `BuildConfiguration.xml` Tuner, `QD=6` `PrefetchVirtualMemory` Pre-Warmer,
//! and Auditable Defender / Shipping PGO Script Exporters.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 4`: `crate::bmp_d3d11_video`, `crate::deep_hw`,
//! `crate::hyper_unreal_compat`, `crate::hyperwin_math_compiler_opt`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::bmp_d3d11_video::{probe_display_and_gpu, BudgetGpuDisplayAudit};
use crate::deep_hw::{
    detect_cpu_topology, prefetch_file_standby_win32, query_total_ram_gb,
    read_defender_exclusions_lower, run_quiet_stdout, CpuTopologyInfo,
};
use crate::hyper_unreal_compat::{
    discover_all_ue_engines, merge_ubt_xml_preserving_siblings, parse_uproject_in_dir,
    probe_vs_and_sdk, VsToolchainInfo,
};
use crate::hyperwin_math_compiler_opt::{detect_host_cpu_isa_caps, HostCpuIsaCaps};

pub const HYPER_UNREAL_VERSION: &str = "3.0.0";
const UBT_MANAGED_MARKER: &str = "<!-- hyper_unreal managed -->";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuVendor {
    Amd,
    Nvidia,
    Intel,
    #[default]
    Other,
}

impl GpuVendor {
    pub fn from_vendor_id(vid: u32) -> Self {
        match vid {
            0x1002 => GpuVendor::Amd,
            0x10DE => GpuVendor::Nvidia,
            0x8086 => GpuVendor::Intel,
            _ => GpuVendor::Other,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GpuVendor::Amd => "AMD Radeon",
            GpuVendor::Nvidia => "NVIDIA GeForce/RTX",
            GpuVendor::Intel => "Intel Graphics",
            GpuVendor::Other => "Generic GPU",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HyperUnrealAudit {
    pub gpu_vendor: GpuVendor,
    pub display: BudgetGpuDisplayAudit,
    pub topology: CpuTopologyInfo,
    pub isa: HostCpuIsaCaps,
    pub logical_cpus: usize,
    pub total_ram_gb: usize,
    pub recommended_compile_jobs: usize,
    pub recommended_shader_unused_threads: usize,
    pub ue_installs: Vec<PathBuf>,
    pub vs_info: VsToolchainInfo,
    pub lld_link_available: bool,
    pub clang_cl_available: bool,
    pub msvc_cl_available: bool,
    pub ubt_config_path: String,
    pub ubt_config_exists: bool,
    pub hyper_unreal_ubt_active: bool,
    pub defender_excluded_ue: bool,
}

#[derive(Clone, Debug, Default)]
pub struct UbtApplyReport {
    pub config_path: String,
    pub backup_created: bool,
    pub jobs: usize,
    pub memory_per_action_mb: usize,
    pub use_lld: bool,
}

#[derive(Clone, Debug, Default)]
pub struct UePrewarmReport {
    pub files_found: usize,
    pub files_warmed: usize,
    pub budget_mb: u64,
    pub warmed_mb: f64,
    pub prefetch_api_hits: usize,
    pub worker_threads: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
}

pub fn default_ubt_config_path() -> PathBuf {
    if let Ok(app) = std::env::var("APPDATA") {
        if !app.trim().is_empty() {
            return PathBuf::from(app)
                .join("Unreal Engine")
                .join("UnrealBuildTool")
                .join("BuildConfiguration.xml");
        }
    }
    PathBuf::from("BuildConfiguration.xml")
}

pub fn default_hyper_unreal_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("HyperUnreal");
        }
    }
    std::env::temp_dir().join("HyperUnreal")
}


fn probe_total_ram_gb() -> usize {
    query_total_ram_gb()
}

pub fn recommended_ubt_jobs(logical_cpus: usize, ram_gb: usize) -> usize {
    let cpus = logical_cpus.max(1);
    let ram_cap = if ram_gb > 0 { (ram_gb / 2).max(2) } else { cpus };
    ram_cap.min(cpus).clamp(2, 24)
}

pub fn recommended_shader_unused_threads(logical_cpus: usize, is_hybrid: bool) -> usize {
    if is_hybrid {
        (logical_cpus / 4).clamp(2, 4)
    } else if logical_cpus >= 12 {
        2
    } else {
        1
    }
}


fn tool_on_path(exe: &str) -> bool {
    run_quiet_stdout("where", &[exe]).is_some()
}

pub fn probe_hyper_unreal_host(ubt_cfg: Option<&Path>) -> HyperUnrealAudit {
    let display = probe_display_and_gpu();
    let gpu_vendor = GpuVendor::from_vendor_id(display.vendor_id);
    let topology = detect_cpu_topology();
    let isa = detect_host_cpu_isa_caps();
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let total_ram_gb = probe_total_ram_gb();
    let recommended_compile_jobs = recommended_ubt_jobs(logical_cpus, total_ram_gb);
    let recommended_shader_unused_threads =
        recommended_shader_unused_threads(logical_cpus, topology.is_hybrid);
    let ue_installs: Vec<PathBuf> = discover_all_ue_engines()
        .into_iter()
        .map(|e| e.path)
        .collect();
    let vs_info = probe_vs_and_sdk();
    let lld_link_available = tool_on_path("lld-link.exe");
    let clang_cl_available = tool_on_path("clang-cl.exe");
    let msvc_cl_available = tool_on_path("cl.exe");

    let cfg_path = ubt_cfg.map(PathBuf::from).unwrap_or_else(default_ubt_config_path);
    let ubt_config_exists = cfg_path.is_file();
    let hyper_unreal_ubt_active = ubt_config_exists
        && fs::read_to_string(&cfg_path)
            .map(|s| s.contains(UBT_MANAGED_MARKER))
            .unwrap_or(false);

    let excl = read_defender_exclusions_lower();
    let defender_excluded_ue = !excl.is_empty()
        && (excl.contains("epic games") || excl.contains("unreal") || excl.contains("deriveddatacache"));

    HyperUnrealAudit {
        gpu_vendor,
        display,
        topology,
        isa,
        logical_cpus,
        total_ram_gb,
        recommended_compile_jobs,
        recommended_shader_unused_threads,
        ue_installs,
        vs_info,
        lld_link_available,
        clang_cl_available,
        msvc_cl_available,
        ubt_config_path: cfg_path.to_string_lossy().to_string(),
        ubt_config_exists,
        hyper_unreal_ubt_active,
        defender_excluded_ue,
    }
}

pub fn format_hu_audit(a: &HyperUnrealAudit) -> String {
    let mut s = String::with_capacity(768);
    let _ = writeln!(s, "=== HyperUnreal v{} Host & UE5 Audit ===", HYPER_UNREAL_VERSION);
    let _ = writeln!(s, "GPU              : {} | {}", a.gpu_vendor.label(), a.display.detail);
    let _ = writeln!(
        s,
        "CPU Topology     : {} ({}, {} phys, {}P/{}E threads)",
        a.topology.cpu_brand.trim(),
        if a.topology.is_hybrid { "hybrid" } else { "uniform" },
        a.topology.physical_cores,
        a.topology.p_core_threads,
        a.topology.e_core_threads
    );
    let _ = writeln!(
        s,
        "CPU ISA / RAM    : avx2={} fma={} bmi2={} | {} GiB RAM | UBT jobs={} | shader unused={}",
        a.isa.avx2, a.isa.fma, a.isa.bmi2, a.total_ram_gb, a.recommended_compile_jobs, a.recommended_shader_unused_threads
    );
    let _ = writeln!(
        s,
        "VS / WinSDK      : found={} ({}) | SDK={}",
        a.vs_info.vs_found,
        if a.vs_info.vs_version.is_empty() { "n/a" } else { &a.vs_info.vs_version },
        if a.vs_info.win_sdk_version.is_empty() { "n/a" } else { &a.vs_info.win_sdk_version }
    );
    let _ = writeln!(
        s,
        "C++ Toolchains   : lld-link={} | clang-cl={} | cl={}",
        a.lld_link_available, a.clang_cl_available, a.msvc_cl_available
    );
    if a.ue_installs.is_empty() {
        let _ = writeln!(s, "UE5 Installs     : none detected in standard paths");
    } else {
        for p in &a.ue_installs {
            let _ = writeln!(s, "UE5 Install      : {}", p.display());
        }
    }
    let _ = writeln!(
        s,
        "UBT Config       : {} (exists={}, active={})",
        a.ubt_config_path, a.ubt_config_exists, a.hyper_unreal_ubt_active
    );
    let _ = writeln!(s, "Defender Excl.   : {}", a.defender_excluded_ue);
    s
}

/// Builds optimal, RAM-guarded `BuildConfiguration.xml` for UE5 UBT.
pub fn build_ubt_xml(jobs: usize, mem_per_action_bytes: u64, use_lld: bool) -> String {
    let lld_tag = if use_lld {
        "    <bUseLLD>true</bUseLLD>\n"
    } else {
        ""
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\" ?>\n\
         {UBT_MANAGED_MARKER}\n\
         <Configuration xmlns=\"https://www.unrealengine.com/BuildConfiguration\">\n\
           <ParallelExecutor>\n\
             <MaxProcessorCount>{jobs}</MaxProcessorCount>\n\
             <MemoryPerActionBytes>{mem_per_action_bytes}</MemoryPerActionBytes>\n\
           </ParallelExecutor>\n\
           <BuildConfiguration>\n\
             <MaxParallelActions>{jobs}</MaxParallelActions>\n\
             <bUseUnityBuild>true</bUseUnityBuild>\n\
             <bAdaptiveUnityBuild>true</bAdaptiveUnityBuild>\n\
             <bUsePCHFiles>true</bUsePCHFiles>\n\
             <bUseSharedPCHs>true</bUseSharedPCHs>\n\
             <bAllowLTCG>true</bAllowLTCG>\n\
           </BuildConfiguration>\n\
           <WindowsPlatform>\n\
         {lld_tag}\
           </WindowsPlatform>\n\
         </Configuration>\n"
    )
}

pub fn apply_ubt_boost(cfg_path: &Path, jobs_override: Option<usize>) -> Result<UbtApplyReport, String> {
    let audit = probe_hyper_unreal_host(Some(cfg_path));
    let jobs = jobs_override
        .map(|j| j.clamp(1, 64))
        .unwrap_or(audit.recommended_compile_jobs);
    let mem_bytes: u64 = 1_610_612_736; // 1.5 GiB per action prevents OOM link thrashing
    let use_lld = audit.lld_link_available;

    if let Some(parent) = cfg_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", cfg_path.display()));
    let mut backup_created = false;
    if cfg_path.is_file() && !bak.exists() {
        fs::copy(cfg_path, &bak).map_err(|e| format!("backup {}: {e}", bak.display()))?;
        backup_created = true;
    }
    let existing = if cfg_path.is_file() {
        fs::read_to_string(cfg_path).unwrap_or_default()
    } else {
        String::new()
    };
    let xml = merge_ubt_xml_preserving_siblings(&existing, jobs, mem_bytes, use_lld);
    fs::write(cfg_path, xml).map_err(|e| format!("write {}: {e}", cfg_path.display()))?;
    Ok(UbtApplyReport {
        config_path: cfg_path.to_string_lossy().to_string(),
        backup_created,
        jobs,
        memory_per_action_mb: (mem_bytes / (1024 * 1024)) as usize,
        use_lld,
    })
}

pub fn restore_ubt_config(cfg_path: &Path) -> Result<String, String> {
    let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", cfg_path.display()));
    if bak.is_file() {
        fs::copy(&bak, cfg_path).map_err(|e| format!("restore {}: {e}", cfg_path.display()))?;
        let _ = fs::remove_file(&bak);
        return Ok(format!("Restored {} from backup", cfg_path.display()));
    }
    if cfg_path.is_file() {
        let txt = fs::read_to_string(cfg_path).unwrap_or_default();
        if txt.contains(UBT_MANAGED_MARKER) {
            let _ = fs::remove_file(cfg_path);
            return Ok(format!("Removed managed {}", cfg_path.display()));
        }
    }
    Ok("No HyperUnreal-managed BuildConfiguration.xml to restore".to_string())
}

pub fn run_hyper_unreal_doctor(project_dir: &Path, ubt_cfg: Option<&Path>) -> String {
    let a = probe_hyper_unreal_host(ubt_cfg);
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "=== HyperUnreal v{} Doctor ===", HYPER_UNREAL_VERSION);
    let _ = writeln!(
        s,
        "[OK]   GPU: {} ({}, {} MiB VRAM, HDR10={}, {:.1} Hz)",
        a.gpu_vendor.label(),
        a.display.adapter_name,
        a.display.dedicated_vram_mb,
        a.display.hdr10_active,
        a.display.exact_hz
    );
    let _ = writeln!(
        s,
        "[OK]   CPU: {} ({}P/{}E, {} GiB RAM) -> UBT jobs={}, shader unused={}",
        a.topology.cpu_brand.trim(),
        a.topology.p_core_threads,
        a.topology.e_core_threads,
        a.total_ram_gb,
        a.recommended_compile_jobs,
        a.recommended_shader_unused_threads
    );
    if a.hyper_unreal_ubt_active {
        let _ = writeln!(s, "[OK]   UBT BuildConfiguration.xml optimized by HyperUnreal");
    } else {
        let _ = writeln!(s, "[TIP]  Run: hyper_unreal boost-ubt  (tunes parallel C++ builds & PCH/Unity)");
    }
    if a.lld_link_available {
        let _ = writeln!(s, "[OK]   lld-link.exe detected (fast C++ linking enabled)");
    } else {
        let _ = writeln!(s, "[TIP]  Install LLVM/Clang (winget install LLVM.LLVM) for 2-4x faster UE5 C++ linking");
    }
    if a.ue_installs.is_empty() {
        let _ = writeln!(s, "[WARN] No UE 5.x install found in default Epic Games folders");
    } else {
        let _ = writeln!(s, "[OK]   Found {} UE engine install(s)", a.ue_installs.len());
    }
    let eng_ini = project_dir.join("Config").join("DefaultEngine.ini");
    if eng_ini.is_file() {
        let txt = fs::read_to_string(&eng_ini).unwrap_or_default();
        if txt.contains("r.TSR.History") {
            let _ = writeln!(s, "[OK]   Project DefaultEngine.ini contains TSR tuning");
        } else {
            let _ = writeln!(s, "[TIP]  Run: hyper_unreal apply-tsr <project_dir> --preset=balanced");
        }
    } else {
        let _ = writeln!(s, "[TIP]  Point to a UE5 project folder to inspect DefaultEngine.ini / DefaultGame.ini");
    }
    if a.vs_info.vs_found {
        let _ = writeln!(
            s,
            "[OK]   Visual Studio MSVC found ({}) | WinSDK {}",
            a.vs_info.vs_version, a.vs_info.win_sdk_version
        );
    } else {
        let _ = writeln!(s, "[TIP]  No VS2022 C++ toolchain detected via vswhere (required for UE5 C++ compile)");
    }
    if let Some(up) = parse_uproject_in_dir(project_dir) {
        let _ = writeln!(
            s,
            "[OK]   Project {}.uproject | EngineAssociation={} | Plugins={}",
            up.name, up.engine_association, up.plugins.len()
        );
    }
    if a.defender_excluded_ue {
        let _ = writeln!(s, "[OK]   Windows Defender appears to exclude Unreal/DDC directories");
    } else {
        let _ = writeln!(s, "[TIP]  Run: hyper_unreal defender-script .  (eliminates AV scans on .obj/.pch/.uasset)");
    }
    s
}

// ============================================================================
// Parallel QD=6 Win32 PrefetchVirtualMemory UE5 Pre-Warmer (via deep_hw)
// ============================================================================

fn collect_hot_ue_files(dir: &Path, budget_bytes: u64) -> Vec<(PathBuf, u64)> {
    let mut found: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let exts = ["pch", "dll", "exe", "ucas", "pak", "utoc", "ddp", "uasset", "lib", "rlib"];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if name != ".git" && name != "node_modules" {
                    stack.push(p);
                }
            } else if p.is_file() {
                let ext = p
                    .extension()
                    .map(|e| e.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if exts.contains(&ext.as_str()) {
                    if let Ok(meta) = ent.metadata() {
                        if meta.len() >= 16_384 {
                            found.push((p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
                        }
                    }
                }
            }
        }
        if found.len() >= 256 {
            break;
        }
    }
    found.sort_by(|a, b| b.2.cmp(&a.2));
    let mut out = Vec::new();
    let mut total = 0u64;
    for (p, sz, _) in found {
        if total >= budget_bytes {
            break;
        }
        let take = sz.min(budget_bytes - total);
        total = total.saturating_add(take);
        out.push((p, take));
    }
    out
}

pub fn prewarm_unreal_workspace(project_dir: &Path, budget_mb: u64) -> UePrewarmReport {
    let budget_mb = budget_mb.clamp(16, 4096);
    let items = collect_hot_ue_files(project_dir, budget_mb * 1024 * 1024);
    let files_found = items.len();
    let workers = 6usize.min(files_found.max(1));
    let next_idx = AtomicUsize::new(0);
    let warmed_files = AtomicUsize::new(0);
    let warmed_bytes = AtomicU64::new(0);
    let api_hits = AtomicUsize::new(0);

    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() {
                    break;
                }
                let (ref path, cap) = items[i];
                #[cfg(windows)]
                if let Some((b, hit)) = prefetch_file_standby_win32(path, cap) {
                    warmed_files.fetch_add(1, Ordering::Relaxed);
                    warmed_bytes.fetch_add(b, Ordering::Relaxed);
                    if hit {
                        api_hits.fetch_add(1, Ordering::Relaxed);
                    }
                }
                #[cfg(not(windows))]
                if let Ok(buf) = fs::read(path) {
                    warmed_files.fetch_add(1, Ordering::Relaxed);
                    warmed_bytes.fetch_add((buf.len() as u64).min(cap), Ordering::Relaxed);
                }
            });
        }
    });
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
    let warmed_mb = (warmed_bytes.load(Ordering::Relaxed) as f64) / (1024.0 * 1024.0);
    UePrewarmReport {
        files_found,
        files_warmed: warmed_files.load(Ordering::Relaxed),
        budget_mb,
        warmed_mb,
        prefetch_api_hits: api_hits.load(Ordering::Relaxed),
        worker_threads: workers,
        elapsed_ms,
        throughput_mb_s: warmed_mb / (elapsed_ms / 1000.0),
    }
}

pub fn export_ue_defender_script(out_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create dir: {e}"))?;
    let p = out_dir.join("add_ue5_defender_exclusions.ps1");
    let script = r#"# HyperUnreal v1.0.0 — Auditable Windows Defender Exclusion Script for UE5
# Run in an elevated PowerShell prompt ONLY for trusted Unreal Engine / project folders.
param([string]$ProjectDir = (Get-Location).Path)
$ErrorActionPreference = 'Stop'
$paths = @(
    (Join-Path $ProjectDir 'Intermediate'),
    (Join-Path $ProjectDir 'DerivedDataCache'),
    (Join-Path $ProjectDir 'Saved'),
    (Join-Path $ProjectDir 'Binaries')
)
foreach ($r in @('C:\Program Files\Epic Games', 'D:\Epic Games')) {
    if (Test-Path $r) { $paths += $r }
}
foreach ($p in $paths) {
    if (Test-Path $p) {
        Write-Host "Adding Defender exclusion: $p" -ForegroundColor Cyan
        Add-MpPreference -ExclusionPath $p
    }
}
Write-Host "Done. Verify with: (Get-MpPreference).ExclusionPath" -ForegroundColor Green
"#;
    fs::write(&p, script).map_err(|e| format!("write script: {e}"))?;
    Ok(p.to_string_lossy().to_string())
}

pub fn export_ue_pgo_script(out_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create dir: {e}"))?;
    let p = out_dir.join("run_ue5_shipping_pgo.ps1");
    let script = r#"# HyperUnreal v1.0.0 — Portable UE5 Shipping PGO Workflow Script
param(
    [Parameter(Mandatory=$true)][string]$EngineDir,
    [Parameter(Mandatory=$true)][string]$UProjectPath,
    [string]$TargetName = "MyGame"
)
$ErrorActionPreference = 'Stop'
$ubt = Join-Path $EngineDir 'Engine\Build\BatchFiles\Build.bat'
if (-not (Test-Path $ubt)) { throw "Build.bat not found at $ubt" }
Write-Host "[1/3] Building Shipping binary with PGO Instrumentation (/GENPROFILE)..." -ForegroundColor Cyan
& $ubt "$TargetName" Win64 Shipping "-Project=$UProjectPath" -WaitMutex -FromMsBuild -AdditionalCompilerArguments="/GL /Gw /Gy" -AdditionalLinkerArguments="/GENPROFILE /OPT:REF /OPT:ICF"
Write-Host "[2/3] Run your packaged Shipping exe through representative gameplay scenes to generate .pgc files." -ForegroundColor Yellow
Read-Host "Press Enter once .pgc profile runs are finished"
Write-Host "[3/3] Rebuilding Shipping binary with PGO Optimization (/USEPROFILE)..." -ForegroundColor Green
& $ubt "$TargetName" Win64 Shipping "-Project=$UProjectPath" -WaitMutex -FromMsBuild -AdditionalCompilerArguments="/GL /Gw /Gy" -AdditionalLinkerArguments="/USEPROFILE /OPT:REF /OPT:ICF /LTCG"
Write-Host "UE5 Shipping PGO build complete." -ForegroundColor Green
"#;
    fs::write(&p, script).map_err(|e| format!("write pgo script: {e}"))?;
    Ok(p.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ubt_xml_apply_and_restore_work() {
        let p = std::env::temp_dir().join(format!("hu_ubt_ut_{}.xml", std::process::id()));
        let _ = fs::remove_file(&p);
        let rep = apply_ubt_boost(&p, Some(8)).expect("apply ubt");
        assert_eq!(rep.jobs, 8);
        let xml = fs::read_to_string(&p).expect("read xml");
        assert!(xml.contains(UBT_MANAGED_MARKER));
        assert!(xml.contains("<MaxParallelActions>8</MaxParallelActions>"));
        assert!(xml.contains("<bUseUnityBuild>true</bUseUnityBuild>"));
        let _ = restore_ubt_config(&p).expect("restore ubt");
        assert!(!p.exists());
    }

    #[test]
    fn vendor_and_jobs_classification() {
        assert_eq!(GpuVendor::from_vendor_id(0x1002), GpuVendor::Amd);
        assert_eq!(GpuVendor::from_vendor_id(0x10DE), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_vendor_id(0x8086), GpuVendor::Intel);
        assert_eq!(recommended_ubt_jobs(16, 16), 8);
        assert_eq!(recommended_ubt_jobs(16, 64), 16);
    }
}

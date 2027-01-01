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

use crate::bmp_d3d11_video::{com_vfn, probe_display_and_gpu, release_com, BudgetGpuDisplayAudit};
use crate::deep_hw::{
    detect_cpu_topology, is_known_uma_adapter_name, is_virtual_display_adapter, load_system_dll_a,
    prefetch_file_standby_win32, query_total_ram_gb, query_total_ram_mb,
    read_defender_exclusions_lower, CpuTopologyInfo,
};
pub use crate::deep_hw::GpuVendor;
use crate::hyper_unreal_compat::{
    discover_all_ue_engines, merge_ubt_xml_preserving_siblings, parse_uproject_in_dir,
    probe_vs_and_sdk, write_text_checked, VsToolchainInfo,
};
pub use crate::hyper_unreal_compat::HYPER_UNREAL_VERSION;
use crate::hyperwin_math_compiler_opt::{detect_host_cpu_isa_caps, HostCpuIsaCaps};

const UBT_MANAGED_MARKER: &str = "<!-- hyper_unreal managed -->";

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
    pub enable_uba: bool,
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


pub fn recommended_ubt_jobs(logical_cpus: usize, ram_gb: usize) -> usize {
    let cpus = logical_cpus.max(1);
    let ram_cap = if ram_gb > 0 { (ram_gb / 2).max(2) } else { cpus };
    ram_cap.min(cpus).clamp(2, 256)
}

pub fn recommended_ubt_mem_per_action_bytes(ram_gb: usize) -> u64 {
    if ram_gb >= 32 {
        1_073_741_824 // 1.0 GiB prevents UBT from under-utilizing 32-64 GiB workstations
    } else if ram_gb >= 20 {
        1_342_177_280 // 1.25 GiB
    } else {
        1_610_612_736 // 1.5 GiB guards 16 GiB laptops against OOM link thrashing
    }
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

#[cfg(windows)]
fn probe_best_ue_gpu() -> Option<(u32, String, u64)> {
    use std::ffi::c_void;
    const IID_IDXGIFACTORY1: [u8; 16] = [
        0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87,
    ];
    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
        flags: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }
    type FnCreateDxgi = unsafe extern "system" fn(*const [u8; 16], *mut *mut c_void) -> i32;
    fn cached_create_dxgi_factory1() -> Option<FnCreateDxgi> {
        static FN: std::sync::OnceLock<Option<FnCreateDxgi>> = std::sync::OnceLock::new();
        *FN.get_or_init(|| unsafe {
            let h_dxgi = load_system_dll_a(b"dxgi.dll\0");
            if h_dxgi == 0 {
                return None;
            }
            let p_create = GetProcAddress(h_dxgi, c"CreateDXGIFactory1".as_ptr().cast());
            if p_create.is_null() {
                return None;
            }
            // SAFETY: `p_create` is non-null `CreateDXGIFactory1` from `dxgi.dll` matching `FnCreateDxgi`.
            Some(std::mem::transmute_copy(&p_create))
        })
    }
    // SAFETY: Valid dynamic DXGI factory & adapter enumeration with guaranteed Release calls.
    unsafe {
        let create_fn = cached_create_dxgi_factory1()?;
        let mut fac: *mut c_void = std::ptr::null_mut();
        if create_fn(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null() {
            return None;
        }
        type FnEnum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type FnDesc = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        let enum_fn: FnEnum = com_vfn(fac, 12);
        let mut best: Option<(u32, String, u64)> = None;
        for idx in 0..16u32 {
            let mut adp: *mut c_void = std::ptr::null_mut();
            if enum_fn(fac, idx, &mut adp) < 0 || adp.is_null() {
                break;
            }
            let desc_fn: FnDesc = com_vfn(adp, 10);
            let mut desc = std::mem::zeroed::<DxgiAdapterDesc1>();
            if desc_fn(adp, &mut desc) == 0 && (desc.flags & 3) == 0 {
                let end = desc.description.iter().position(|&c| c == 0).unwrap_or(128);
                let name = String::from_utf16_lossy(&desc.description[..end])
                    .trim()
                    .to_string();
                let vram_mb = (desc.dedicated_video_memory as u64) / (1024 * 1024);
                let nl = name.to_ascii_lowercase();
                if is_virtual_display_adapter(&name, desc.vendor_id, desc.flags) {
                    release_com(adp);
                    continue;
                }
                let is_uma = is_known_uma_adapter_name(&name) || vram_mb < 1024;
                let is_discrete = !is_uma
                    && (matches!(desc.vendor_id, 0x10DE | 0x1002)
                        || (desc.vendor_id == 0x8086 && vram_mb >= 2_048 && nl.contains("arc")));
                let take = match &best {
                    None => true,
                    Some((bv, bn, bm)) => {
                        let b_uma = is_known_uma_adapter_name(bn) || *bm < 1024;
                        let b_disc = !b_uma
                            && (matches!(*bv, 0x10DE | 0x1002)
                                || (*bv == 0x8086 && *bm >= 2_048 && bn.to_ascii_lowercase().contains("arc")));
                        if is_discrete != b_disc {
                            is_discrete
                        } else {
                            vram_mb > *bm
                        }
                    }
                };
                if take {
                    best = Some((desc.vendor_id, name, vram_mb));
                }
            }
            release_com(adp);
        }
        release_com(fac);
        best
    }
}

#[cfg(not(windows))]
fn probe_best_ue_gpu() -> Option<(u32, String, u64)> {
    None
}

/// Returns monitor display metrics paired with the highest-VRAM hardware GPU (for hybrid laptops).
pub fn probe_ue_display_and_best_gpu() -> BudgetGpuDisplayAudit {
    let mut display = probe_display_and_gpu();
    if let Some((vid, name, vram_mb)) = probe_best_ue_gpu() {
        let cur_uma = is_known_uma_adapter_name(&display.adapter_name) || display.dedicated_vram_mb < 1024;
        let new_uma = is_known_uma_adapter_name(&name) || vram_mb < 1024;
        let cur_disc = !cur_uma && matches!(display.vendor_id, 0x10DE | 0x1002 | 0x8086);
        let new_disc = !new_uma && matches!(vid, 0x10DE | 0x1002 | 0x8086);
        if (new_disc && !cur_disc) || (new_disc == cur_disc && vram_mb > display.dedicated_vram_mb) {
            display.vendor_id = vid;
            display.adapter_name = name;
            display.dedicated_vram_mb = vram_mb;
            display.is_integrated = new_uma;
            display.detail = format!(
                "{} ({} MiB VRAM) | {}x{} @ {:.2} Hz | HDR10={} ({} bpc, {:.0} nits) | SM5.0={}",
                display.adapter_name,
                display.dedicated_vram_mb,
                display.display_width,
                display.display_height,
                display.exact_hz,
                display.hdr10_active,
                display.bits_per_color,
                display.max_luminance_nits,
                display.d3dcompiler_ok
            );
        }
    }
    display
}

fn tool_on_path(exe: &str) -> bool {
    let Some(path_os) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_os).any(|d| !d.as_os_str().is_empty() && d.join(exe).is_file())
}

fn detect_vs_msvc_cl(vs_path: &str) -> bool {
    if vs_path.is_empty() {
        return false;
    }
    let msvc_root = Path::new(vs_path).join("VC").join("Tools").join("MSVC");
    let Ok(rd) = fs::read_dir(&msvc_root) else {
        return false;
    };
    rd.flatten()
        .any(|e| e.path().join("bin").join("Hostx64").join("x64").join("cl.exe").is_file())
}

fn detect_llvm_tool(vs_path: &str, exe: &str) -> bool {
    if tool_on_path(exe) {
        return true;
    }
    if !vs_path.is_empty() {
        let vs_llvm = Path::new(vs_path)
            .join("VC")
            .join("Tools")
            .join("Llvm")
            .join("x64")
            .join("bin")
            .join(exe);
        if vs_llvm.is_file() {
            return true;
        }
    }
    if let Ok(pf) = std::env::var("ProgramFiles") {
        if !pf.trim().is_empty() {
            if Path::new(&pf).join("LLVM").join("bin").join(exe).is_file() {
                return true;
            }
        }
    }
    Path::new(r"C:\Program Files\LLVM\bin").join(exe).is_file()
}

pub fn probe_hyper_unreal_host(ubt_cfg: Option<&Path>) -> HyperUnrealAudit {
    let display = probe_ue_display_and_best_gpu();
    let gpu_vendor = GpuVendor::from_vendor_id(display.vendor_id);
    let topology = detect_cpu_topology();
    let isa = detect_host_cpu_isa_caps();
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mb = query_total_ram_mb();
    let total_ram_gb = if mb > 0 {
        ((mb + 512) / 1024) as usize
    } else {
        query_total_ram_gb()
    };
    let recommended_compile_jobs = recommended_ubt_jobs(logical_cpus, total_ram_gb);
    let recommended_shader_unused_threads =
        recommended_shader_unused_threads(logical_cpus, topology.is_hybrid);
    let ue_installs: Vec<PathBuf> = discover_all_ue_engines()
        .into_iter()
        .map(|e| e.path)
        .collect();
    let vs_info = probe_vs_and_sdk();
    let lld_link_available = detect_llvm_tool(&vs_info.vs_path, "lld-link.exe");
    let clang_cl_available = detect_llvm_tool(&vs_info.vs_path, "clang-cl.exe");
    let msvc_cl_available = tool_on_path("cl.exe") || detect_vs_msvc_cl(&vs_info.vs_path);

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
        "VS / WinSDK      : found={} ({}) | MSVC={} | SDK={}",
        a.vs_info.vs_found,
        if a.vs_info.vs_version.is_empty() { "n/a" } else { &a.vs_info.vs_version },
        if a.vs_info.msvc_toolset_version.is_empty() { "n/a" } else { &a.vs_info.msvc_toolset_version },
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

pub fn apply_ubt_boost(
    cfg_path: &Path,
    jobs_override: Option<usize>,
    enable_uba: bool,
) -> Result<UbtApplyReport, String> {
    let audit = probe_hyper_unreal_host(Some(cfg_path));
    let jobs = jobs_override
        .map(|j| j.clamp(1, 256))
        .unwrap_or(audit.recommended_compile_jobs);
    let mem_bytes = recommended_ubt_mem_per_action_bytes(audit.total_ram_gb);

    if let Some(parent) = cfg_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    let existing = if cfg_path.is_file() {
        fs::read_to_string(cfg_path).unwrap_or_default()
    } else {
        String::new()
    };
    let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", cfg_path.display()));
    let mut backup_created = false;
    if cfg_path.is_file() && !bak.exists() && !existing.contains(UBT_MANAGED_MARKER) {
        fs::copy(cfg_path, &bak).map_err(|e| format!("backup {}: {e}", bak.display()))?;
        backup_created = true;
    }
    let xml = merge_ubt_xml_preserving_siblings(&existing, jobs, mem_bytes, enable_uba);
    write_text_checked(cfg_path, &xml)?;
    Ok(UbtApplyReport {
        config_path: cfg_path.to_string_lossy().to_string(),
        backup_created,
        jobs,
        memory_per_action_mb: (mem_bytes / (1024 * 1024)) as usize,
        enable_uba,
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
        let ubt_txt = fs::read_to_string(&a.ubt_config_path).unwrap_or_default();
        if ubt_txt.contains("<bUseLLD>") || ubt_txt.contains("<bAdaptiveUnityBuild>") {
            let _ = writeln!(s, "[WARN] Legacy UBT tags (<bUseLLD>/<bAdaptiveUnityBuild>) detected — re-run: hyper_unreal boost-ubt");
        } else {
            let _ = writeln!(s, "[OK]   UBT BuildConfiguration.xml optimized by HyperUnreal v{HYPER_UNREAL_VERSION}");
        }
    } else {
        let _ = writeln!(s, "[TIP]  Run: hyper_unreal boost-ubt  (tunes parallel C++ builds & PCH/Unity; add --uba on UE 5.5+)");
    }
    if a.lld_link_available {
        let _ = writeln!(s, "[OK]   lld-link.exe detected (available for Clang/cross-compile toolchains)");
    } else {
        let _ = writeln!(s, "[TIP]  Optional: install LLVM/Clang (winget install LLVM.LLVM) for clang-cl/lld toolchains");
    }
    let has_ue55_plus = a.ue_installs.iter().any(|p| {
        let n = p.to_string_lossy();
        n.contains("UE_5.5") || n.contains("UE_5.6") || n.contains("UE_5.7") || n.contains("UE_6.")
    });
    if has_ue55_plus {
        let _ = writeln!(s, "[TIP]  UE 5.5+ detected — you can enable UnrealBuildAccelerator via: hyper_unreal boost-ubt --uba");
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
        if txt.contains("; >>> hyper_unreal hyperpath >>>") {
            let _ = writeln!(s, "[OK]   Project DefaultEngine.ini contains HyperPath v4.0 tuning");
        } else if txt.contains("; >>> hyper_unreal lumen >>>") || txt.contains("r.Lumen.HardwareRayTracing=") {
            let _ = writeln!(s, "[OK]   Project DefaultEngine.ini contains HyperLumen tuning");
        } else {
            let _ = writeln!(s, "[TIP]  Run: hyper_unreal apply-hyperpath <project_dir> --preset=balanced");
        }
    } else {
        let _ = writeln!(s, "[TIP]  Point to a UE5 project folder to inspect DefaultEngine.ini / DefaultGame.ini");
    }
    let uplugin_path = project_dir
        .join("Plugins")
        .join("HyperUnrealBoost")
        .join("HyperUnrealBoost.uplugin");
    if uplugin_path.is_file() {
        let _ = writeln!(s, "[OK]   HyperUnrealBoost plugin installed in project");
    } else if project_dir.is_dir() {
        let _ = writeln!(s, "[TIP]  Run: hyper_unreal install-plugin <project_dir> (adds HyperLumen/OptiFlow/TSR/Math plugin)");
    }
    if a.vs_info.vs_found {
        let _ = writeln!(
            s,
            "[OK]   Visual Studio MSVC found ({}) | toolset {} | WinSDK {}",
            a.vs_info.vs_version,
            if a.vs_info.msvc_toolset_version.is_empty() { "n/a" } else { &a.vs_info.msvc_toolset_version },
            a.vs_info.win_sdk_version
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
        if let Some(caps) = up.version_caps {
            if (caps.major > 5 || (caps.major == 5 && caps.minor >= 4))
                && !a.vs_info.msvc_toolset_version.is_empty()
            {
                let mut mp = a.vs_info.msvc_toolset_version.split('.');
                let maj = mp.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
                let min = mp.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
                if maj < 14 || (maj == 14 && min < 38) {
                    let _ = writeln!(
                        s,
                        "[WARN] UE {}.{} requires MSVC toolset >= 14.38 (found {}) — update VS2022 C++ Build Tools",
                        caps.major, caps.minor, a.vs_info.msvc_toolset_version
                    );
                }
            }
        }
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
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_dir() {
                let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if name != ".git" && name != "node_modules" {
                    stack.push(p);
                }
            } else if ft.is_file() {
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
        if found.len() >= 4096 {
            break;
        }
    }
    found.sort_by_key(|x| std::cmp::Reverse(x.2));
    found.truncate(256);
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
    let mut extra_engines = String::new();
    for e in discover_all_ue_engines() {
        let esc = e.path.to_string_lossy().replace('\'', "''");
        let _ = writeln!(extra_engines, "    '{esc}',");
    }
    let script = format!(
        "# HyperUnreal v{HYPER_UNREAL_VERSION} — Auditable Windows Defender Exclusion Script for UE5\n\
         # Run in an elevated PowerShell prompt ONLY for trusted Unreal Engine / project folders.\n\
         param([string]$ProjectDir = (Get-Location).Path)\n\
         $ErrorActionPreference = 'Stop'\n\
         $paths = @(\n\
             (Join-Path $ProjectDir 'Intermediate'),\n\
             (Join-Path $ProjectDir 'DerivedDataCache'),\n\
             (Join-Path $ProjectDir 'Saved'),\n\
             (Join-Path $ProjectDir 'Saved\\UnrealBuildTool'),\n\
             (Join-Path $ProjectDir 'Binaries'),\n\
             (Join-Path $env:LOCALAPPDATA 'UnrealEngine\\Common\\DerivedDataCache'),\n\
             (Join-Path $env:LOCALAPPDATA 'UnrealEngine\\Common\\Zen'),\n\
             (Join-Path $env:LOCALAPPDATA 'UnrealBuildAccelerator'),\n\
         {extra_engines}\
             (Join-Path $env:ProgramFiles 'Epic Games'),\n\
             'C:\\Program Files\\Epic Games'\n\
         )\n\
         foreach ($drv in [char[]](67..90)) {{\n\
             $r = \"${{drv}}:\\Epic Games\"\n\
             if (Test-Path $r) {{ $paths += $r }}\n\
         }}\n\
         $seen = @{{}}\n\
         foreach ($p in $paths) {{\n\
             if ($p -and (Test-Path $p) -and -not $seen.ContainsKey($p.ToLowerInvariant())) {{\n\
                 $seen[$p.ToLowerInvariant()] = $true\n\
                 Write-Host \"Adding Defender path exclusion: $p\" -ForegroundColor Cyan\n\
                 Add-MpPreference -ExclusionPath $p\n\
             }}\n\
         }}\n\
         $procs = @('UnrealEditor.exe','UnrealBuildTool.exe','ShaderCompileWorker.exe','zenserver.exe','UbaAgent.exe','UbaHost.exe','cl.exe','link.exe','lld-link.exe','clang-cl.exe')\n\
         foreach ($proc in $procs) {{\n\
             Write-Host \"Adding Defender process exclusion: $proc\" -ForegroundColor Cyan\n\
             Add-MpPreference -ExclusionProcess $proc\n\
         }}\n\
         Write-Host 'Done. Verify with: (Get-MpPreference).ExclusionPath' -ForegroundColor Green\n"
    );
    write_text_checked(&p, &script)?;
    Ok(p.to_string_lossy().to_string())
}

pub fn export_ue_pgo_script(out_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create dir: {e}"))?;
    let uproj = parse_uproject_in_dir(out_dir);
    let default_proj = uproj
        .as_ref()
        .map(|u| u.path.to_string_lossy().replace('\'', "''"))
        .unwrap_or_default();
    let default_name = uproj
        .as_ref()
        .map(|u| u.name.replace('\'', "''"))
        .unwrap_or_else(|| "MyGame".to_string());
    let default_eng = uproj
        .and_then(|u| u.matched_engine)
        .map(|p| p.to_string_lossy().replace('\'', "''"))
        .unwrap_or_default();
    let p = out_dir.join("run_ue5_shipping_pgo.ps1");
    let script = format!(
        "# HyperUnreal v{HYPER_UNREAL_VERSION} — Portable UE5 Shipping PGO Workflow Script\n\
         param(\n\
             [string]$EngineDir = '{default_eng}',\n\
             [string]$UProjectPath = '{default_proj}',\n\
             [string]$TargetName = '{default_name}'\n\
         )\n\
         $ErrorActionPreference = 'Stop'\n\
         if (-not $EngineDir -or -not (Test-Path $EngineDir)) {{ throw 'Pass -EngineDir pointing to your UE5 installation.' }}\n\
         if (-not $UProjectPath -or -not (Test-Path $UProjectPath)) {{ throw 'Pass -UProjectPath pointing to your .uproject file.' }}\n\
         $ubt = Join-Path $EngineDir 'Engine\\Build\\BatchFiles\\Build.bat'\n\
         if (-not (Test-Path $ubt)) {{ throw \"Build.bat not found at $ubt\" }}\n\
         Write-Host '[1/3] Building Shipping binary with PGO Instrumentation (-PGOProfile)...' -ForegroundColor Cyan\n\
         & $ubt \"$TargetName\" Win64 Shipping \"-Project=$UProjectPath\" -WaitMutex -FromMsBuild -PGOProfile\n\
         if ($LASTEXITCODE -ne 0) {{ throw \"PGO profile build failed ($LASTEXITCODE)\" }}\n\
         Write-Host '[2/3] Run your packaged Shipping exe through representative gameplay scenes to generate .pgc files.' -ForegroundColor Yellow\n\
         Read-Host 'Press Enter once .pgc profile runs are finished'\n\
         Write-Host '[3/3] Rebuilding Shipping binary with PGO Optimization (-PGOOptimize)...' -ForegroundColor Green\n\
         & $ubt \"$TargetName\" Win64 Shipping \"-Project=$UProjectPath\" -WaitMutex -FromMsBuild -PGOOptimize\n\
         if ($LASTEXITCODE -ne 0) {{ throw \"PGO optimize build failed ($LASTEXITCODE)\" }}\n\
         Write-Host 'UE5 Shipping PGO build complete.' -ForegroundColor Green\n"
    );
    write_text_checked(&p, &script)?;
    Ok(p.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ubt_xml_apply_and_restore_work() {
        let p = std::env::temp_dir().join(format!("hu_ubt_ut_{}.xml", std::process::id()));
        let _ = fs::remove_file(&p);
        let rep = apply_ubt_boost(&p, Some(8), true).expect("apply ubt");
        assert_eq!(rep.jobs, 8);
        assert!(rep.enable_uba);
        let xml = fs::read_to_string(&p).expect("read xml");
        assert!(xml.contains(UBT_MANAGED_MARKER));
        assert!(xml.contains("<MaxParallelActions>8</MaxParallelActions>"));
        assert!(xml.contains("<bUseUnityBuild>true</bUseUnityBuild>"));
        assert!(xml.contains("<bUseAdaptiveUnityBuild>true</bUseAdaptiveUnityBuild>"));
        assert!(xml.contains("<bAllowUBAExecutor>true</bAllowUBAExecutor>"));
        assert!(!xml.contains("<bUseLLD>"));
        // Re-running on a managed-only XML must NOT create a bogus .bak file.
        let rep2 = apply_ubt_boost(&p, Some(6), false).expect("reapply ubt");
        assert!(!rep2.backup_created);
        assert!(!rep2.enable_uba);
        let xml2 = fs::read_to_string(&p).expect("read xml2");
        assert!(!xml2.contains("<bAllowUBAExecutor>"));
        assert!(!xml2.contains("<UnrealBuildAccelerator>"));
        let _ = restore_ubt_config(&p).expect("restore");
        assert!(!p.exists(), "managed-only XML should be removed on restore");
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
        assert_eq!(recommended_ubt_jobs(32, 128), 32);
    }
}

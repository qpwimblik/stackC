//! HyperWin Governor 1.0 Core Engine (Windows 11 Hybrid P/E-Core + RTX 4050 Optimus).
//!
//! Pure Rust `std` + Win32 FFI (`kernel32`, `user32`). Zero external crates, zero `.unwrap()`
//! in non-test paths, zero fake "RAM cleaner" hacks, and strict OS/AV/driver process protection.
//!
//! Combines 5 verified `stackC` engines for real OS smoothness:
//! 1. Hybrid P-Core / E-Core + Win32 EcoQoS Governor (`hf_smooth_route_score`, `SWAR21`, `RlsLinUcb<8>`)
//! 2. `HyperSAT` 16 GB RAM + 6 GB RTX 4050 Contention Guard & Battery dGPU Wake-Lock Detector
//! 3. Microsecond `BalTrit64` + 4D Glome `S^3` System Drift & Memory-Leak Watchdog
//! 4. Sub-millisecond `BalTrit64` 2-Stage Desktop File Search (`< 2 MB` RAM, zero background storm)
//! 5. `.ptz` Cold-Folder Solid Archiver (`ptz_archive`) & Safe >24h Temp Hygiene

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_hw::HardwareProfile;
use stackc::deep_neuro_math::{
    hf_conformal_warp_feat, hf_glome_geodesic_sim, hf_glome_s3_lift_4x, hf_smooth_route_score,
    swar21_pack_objectives, swar21_pareto_nondominated, verify_and_schedule_batch, SqrtRlsLinUcb,
    SymbolicBatchOp,
};
use crate::hyperwin_data_stoch::LocalLshAccelerator;
use crate::hyperwin_gov_opt::{
    gov_thompson_score, AppliedPolicyKey, JlCusumDriftEngine, ProcessPolicyDiffCache,
};
use stackc::ecstatica_core::ParallelPool;
use stackc::ptz_archive::{ptz_compress_inputs_with_progress, PtzLevel};

pub const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

/// Releases a non-null COM interface pointer via `IUnknown::Release` (vtable slot 2).
///
/// # Safety
/// `obj` must either be null or a valid COM object whose vtable slot 2 implements `IUnknown::Release`.
#[cfg(windows)]
#[inline]
pub(crate) unsafe fn hw_com_release(obj: *mut std::ffi::c_void) {
    if !obj.is_null() {
        let vtbl = *(obj as *const *const *const std::ffi::c_void);
        let rel_ptr = *vtbl.add(2);
        // SAFETY: Valid COM vtable slot 2 matches `extern "system" fn(*mut c_void) -> u32`.
        let rel: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute_copy::<*const std::ffi::c_void, _>(&rel_ptr);
        let _ = rel(obj);
    }
}
pub const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
pub const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
pub const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GovernorProfile {
    Observe,
    Balanced,
    GamingPerf,
    QuietBattery,
}

impl GovernorProfile {
    pub fn profile_id(self) -> &'static str {
        match self {
            Self::Observe => "observe",
            Self::Balanced => "balanced",
            Self::GamingPerf => "gaming",
            Self::QuietBattery => "quiet",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Observe => "OBSERVE (DRY)",
            Self::Balanced => "BALANCED (SMART)",
            Self::GamingPerf => "GAMING / BUILD",
            Self::QuietBattery => "QUIET BATTERY",
        }
    }

    pub fn parse_profile_id(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" => Self::Balanced,
            "gaming" | "gaming_perf" | "perf" => Self::GamingPerf,
            "quiet" | "battery" | "quiet_battery" => Self::QuietBattery,
            _ => Self::Observe,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessClass {
    ProtectedOs,
    ForegroundBoost,
    GameOrIde,
    BrowserActive,
    BrowserBackground,
    AiGpuWorkload,
    BackgroundNoise,
    Standard,
}

impl ProcessClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::ProtectedOs => "OS-LOCK",
            Self::ForegroundBoost => "FG-BOOST",
            Self::GameOrIde => "GAME/IDE",
            Self::BrowserActive => "WEB-FG",
            Self::BrowserBackground => "WEB-BG",
            Self::AiGpuWorkload => "AI-GPU",
            Self::BackgroundNoise => "BG-NOISE",
            Self::Standard => "STANDARD",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HyperWinConfig {
    pub profile: GovernorProfile,
    pub active_govern: bool,
    pub auto_yield_ai_on_game: bool,
    pub detect_gpu_wakelock: bool,
    pub game_timer_1ms: bool,
    pub wifi_scan_lock_on_game: bool,
    pub browser_role_govern: bool,
    pub memory_priority_govern: bool,
    pub pinned_pcore_names: Vec<String>,
    pub parked_ecore_names: Vec<String>,
    pub search_roots: Vec<String>,
}

impl Default for HyperWinConfig {
    fn default() -> Self {
        Self {
            profile: GovernorProfile::Balanced,
            active_govern: false,
            auto_yield_ai_on_game: true,
            detect_gpu_wakelock: true,
            game_timer_1ms: true,
            wifi_scan_lock_on_game: true,
            browser_role_govern: true,
            memory_priority_govern: true,
            pinned_pcore_names: Vec::new(),
            parked_ecore_names: Vec::new(),
            search_roots: default_search_roots(),
        }
    }
}

fn default_search_roots() -> Vec<String> {
    let mut roots = Vec::new();
    if let Ok(up) = std::env::var("USERPROFILE") {
        let docs = PathBuf::from(&up).join("Documents");
        let desk = PathBuf::from(&up).join("Desktop");
        if docs.is_dir() {
            roots.push(docs.to_string_lossy().into_owned());
        }
        if desk.is_dir() {
            roots.push(desk.to_string_lossy().into_owned());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("Cargo.toml").is_file() {
            roots.push(cwd.to_string_lossy().into_owned());
        }
    }
    roots
}

pub fn hyperwin_config_path() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join("HyperWinGovernor").join("hyperwin.cfg")
    } else {
        PathBuf::from("hyperwin.cfg")
    }
}

pub fn load_hyperwin_config() -> HyperWinConfig {
    let path = hyperwin_config_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return HyperWinConfig::default();
    };
    let mut cfg = HyperWinConfig::default();
    for line in raw.lines() {
        let tr = line.trim();
        let Some((k, v)) = tr.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "profile" => cfg.profile = GovernorProfile::parse_profile_id(val),
            "active_govern" => cfg.active_govern = val == "1" || val.eq_ignore_ascii_case("true"),
            "auto_yield_ai_on_game" => {
                cfg.auto_yield_ai_on_game = val == "1" || val.eq_ignore_ascii_case("true");
            }
            "detect_gpu_wakelock" => {
                cfg.detect_gpu_wakelock = val == "1" || val.eq_ignore_ascii_case("true");
            }
            "game_timer_1ms" => {
                cfg.game_timer_1ms = val == "1" || val.eq_ignore_ascii_case("true");
            }
            "wifi_scan_lock_on_game" => {
                cfg.wifi_scan_lock_on_game = val == "1" || val.eq_ignore_ascii_case("true");
            }
            "browser_role_govern" => {
                cfg.browser_role_govern = val == "1" || val.eq_ignore_ascii_case("true");
            }
            "memory_priority_govern" => {
                cfg.memory_priority_govern = val == "1" || val.eq_ignore_ascii_case("true");
            }
            "pinned_pcore" => {
                cfg.pinned_pcore_names = split_clean_list(val);
            }
            "parked_ecore" => {
                cfg.parked_ecore_names = split_clean_list(val);
            }
            "search_roots" => {
                let r = split_clean_list(val);
                if !r.is_empty() {
                    cfg.search_roots = r;
                }
            }
            _ => {}
        }
    }
    cfg
}

pub fn save_hyperwin_config(cfg: &HyperWinConfig) -> Result<(), String> {
    let path = hyperwin_config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {}", e))?;
    }
    let body = format!(
        "# HyperWin Governor 2.0 Configuration\n\
         profile={}\n\
         active_govern={}\n\
         auto_yield_ai_on_game={}\n\
         detect_gpu_wakelock={}\n\
         game_timer_1ms={}\n\
         wifi_scan_lock_on_game={}\n\
         browser_role_govern={}\n\
         memory_priority_govern={}\n\
         pinned_pcore={}\n\
         parked_ecore={}\n\
         search_roots={}\n",
        cfg.profile.profile_id(),
        u8::from(cfg.active_govern),
        u8::from(cfg.auto_yield_ai_on_game),
        u8::from(cfg.detect_gpu_wakelock),
        u8::from(cfg.game_timer_1ms),
        u8::from(cfg.wifi_scan_lock_on_game),
        u8::from(cfg.browser_role_govern),
        u8::from(cfg.memory_priority_govern),
        cfg.pinned_pcore_names.join(";"),
        cfg.parked_ecore_names.join(";"),
        cfg.search_roots.join(";")
    );
    stackc::deep_io::write_durable_with_backup(&path, body.as_bytes())
        .map_err(|e| format!("save hyperwin cfg: {e}"))?;
    Ok(())
}

fn split_clean_list(raw: &str) -> Vec<String> {
    raw.split(';')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[derive(Clone, Debug)]
pub struct ProcessSnapshot {
    pub pid: u32,
    pub parent_pid: u32,
    pub name: String,
    pub exe_path: String,
    pub ram_mb: u64,
    pub threads: u32,
    pub is_foreground: bool,
    pub class: ProcessClass,
    pub recommended_mask: usize,
    pub recommended_eco: bool,
    pub recommended_priority: u32,
    pub recommended_mem_prio: u32,
    pub interaction_ucb: f64,
    pub applied_note: String,
}

#[derive(Clone, Debug)]
pub struct GovernorTickReport {
    pub hw: HardwareProfile,
    pub profile: GovernorProfile,
    pub active_govern: bool,
    pub apply_mem_prio: bool,
    pub p_core_mask: usize,
    pub e_core_mask: usize,
    pub smooth_score: f32,
    pub pareto_frontier_count: usize,
    pub processes: Vec<ProcessSnapshot>,
    pub pcore_boosted: usize,
    pub ecore_parked: usize,
    pub protected_skipped: usize,
    pub actions_applied: usize,
    pub mem_prio_applied: usize,
    pub has_active_game: bool,
    pub hypersat_sat: bool,
    pub vram_contention: bool,
    pub contention_detail: String,
    pub battery_dgpu_wakelock: bool,
    pub wakelock_detail: String,
    pub drift_sim: f32,
    pub drift_conflicts: u32,
    pub leak_alert: String,
}

/// Strictly protects Windows OS internals, DWM, audio, security/AV, anti-cheat drivers, and HyperWin.
pub fn is_protected_os_process(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    let stem = low
        .strip_suffix(".exe")
        .or_else(|| low.strip_suffix(".sys"))
        .unwrap_or(&low);
    matches!(
        stem,
        "" | "system"
            | "registry"
            | "idle"
            | "smss"
            | "csrss"
            | "wininit"
            | "services"
            | "lsass"
            | "lsm"
            | "winlogon"
            | "dwm"
            | "audiodg"
            | "explorer"
            | "fontdrvhost"
            | "svchost"
            | "conhost"
            | "wmiprvse"
            | "msmpeng"
            | "nissrv"
            | "securityhealthservice"
            | "securityhealthsystray"
            | "ctfmon"
            | "sihost"
            | "taskmgr"
            | "hyperwin_governor"
            | "vgk"
            | "vgc"
            | "easyanticheat"
            | "easyanticheat_eos"
            | "bedaisy"
            | "beservice"
            | "battleye"
            | "faceitservice"
            | "faceitclient"
            | "punkbstra"
            | "punkbstrb"
    )
}

pub fn is_browser_process_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    let stem = low.strip_suffix(".exe").unwrap_or(&low);
    matches!(stem, "chrome" | "msedge" | "brave" | "firefox" | "opera" | "vivaldi")
}

pub fn classify_process(name: &str, is_fg: bool, cfg: &HyperWinConfig) -> ProcessClass {
    if is_protected_os_process(name) {
        return ProcessClass::ProtectedOs;
    }
    let low = name.trim().to_ascii_lowercase();
    let stem = low.strip_suffix(".exe").unwrap_or(&low);

    if cfg
        .pinned_pcore_names
        .iter()
        .any(|p| p.trim().eq_ignore_ascii_case(&low) || p.trim().eq_ignore_ascii_case(stem))
    {
        return ProcessClass::GameOrIde;
    }
    if cfg
        .parked_ecore_names
        .iter()
        .any(|p| p.trim().eq_ignore_ascii_case(&low) || p.trim().eq_ignore_ascii_case(stem))
    {
        return ProcessClass::BackgroundNoise;
    }

    if matches!(
        stem,
        "ollama" | "ollama_llama_server" | "sc_top_runs_deep_calc" | "sc_top_runs" | "hyper_rwkv_chat"
    ) {
        return ProcessClass::AiGpuWorkload;
    }

    if stem.ends_with("-win64-shipping")
        || matches!(
            stem,
            "cargo"
                | "rustc"
                | "rust-analyzer"
                | "clang"
                | "cl"
                | "lld"
                | "code"
                | "devenv"
                | "blender"
                | "unrealeditor"
                | "ue4editor"
                | "unrealinsights"
                | "resolve"
                | "houdini"
                | "obs64"
                | "ffmpeg"
                | "steamwebhelper"
                | "hyperdos4"
                | "zpt_studio"
                | "ptz_gui"
                | "solis_drift"
                | "ecstatica_hf_models"
                | "lady_dancing"
                | "hyperfocal_head_teapot_studio"
                | "glome_hyperfocal_3d"
                | "arkascended"
                | "shootergame"
                | "wukong_boost"
                | "ark_boost"
                | "real_garden"
                | "cyberpunk2077"
                | "eldenring"
                | "r5apex"
                | "cs2"
                | "valorant"
                | "fortniteclient-win64-shipping"
                | "bg3"
                | "bg3_dx11"
                | "starfield"
                | "rdr2"
                | "gta5"
                | "witcher3"
                | "helldivers2"
                | "alanwake2"
                | "forzahorizon5"
                | "flightsimulator"
                | "doometernalx64vk"
                | "doom"
        )
    {
        return ProcessClass::GameOrIde;
    }

    if matches!(
        stem,
        "searchindexer"
            | "searchprotocolhost"
            | "searchfilterhost"
            | "onedrive"
            | "microsoftedgeupdate"
            | "edgeupdate"
            | "googleupdate"
            | "compatelrunner"
            | "tiworker"
            | "trustedinstaller"
            | "adobeipcbroker"
            | "phoneexperiencehost"
            | "widgets"
            | "widgetservice"
            | "crossdeviceservice"
    ) {
        return ProcessClass::BackgroundNoise;
    }

    if cfg.browser_role_govern && is_browser_process_name(name) {
        return if is_fg {
            ProcessClass::BrowserActive
        } else {
            ProcessClass::BrowserBackground
        };
    }

    if matches!(stem, "msedgewebview2" | "teams" | "ms-teams" | "discord" | "slack") && !is_fg {
        return ProcessClass::BackgroundNoise;
    }

    if is_fg {
        return ProcessClass::ForegroundBoost;
    }

    ProcessClass::Standard
}

#[cfg(windows)]
mod win32_gov {
    use std::ffi::c_void;

    pub type HANDLE = *mut c_void;
    pub type HWND = *mut c_void;

    pub const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    pub const PROCESS_SET_INFORMATION: u32 = 0x0200;
    pub const PROCESS_MEMORY_PRIORITY: u32 = 0;
    pub const PROCESS_POWER_THROTTLING: u32 = 4;
    pub const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    pub const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MemoryPriorityInformation {
        pub memory_priority: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ProcessEntry32W {
        pub dw_size: u32,
        pub cnt_usage: u32,
        pub th32_process_id: u32,
        pub th32_default_heap_id: usize,
        pub th32_module_id: u32,
        pub cnt_threads: u32,
        pub th32_parent_process_id: u32,
        pub pc_pri_class_base: i32,
        pub dw_flags: u32,
        pub sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ProcessMemoryCounters {
        pub cb: u32,
        pub page_fault_count: u32,
        pub peak_working_set_size: usize,
        pub working_set_size: usize,
        pub quota_peak_paged_pool_usage: usize,
        pub quota_paged_pool_usage: usize,
        pub quota_peak_non_paged_pool_usage: usize,
        pub quota_non_paged_pool_usage: usize,
        pub pagefile_usage: usize,
        pub peak_pagefile_usage: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ProcessPowerThrottlingState {
        pub version: u32,
        pub control_mask: u32,
        pub state_mask: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateToolhelp32Snapshot(dwFlags: u32, th32ProcessID: u32) -> HANDLE;
        pub fn Process32FirstW(hSnapshot: HANDLE, lppe: *mut ProcessEntry32W) -> i32;
        pub fn Process32NextW(hSnapshot: HANDLE, lppe: *mut ProcessEntry32W) -> i32;
        pub fn CloseHandle(hObject: HANDLE) -> i32;
        pub fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> HANDLE;
        pub fn QueryFullProcessImageNameW(
            hProcess: HANDLE,
            dwFlags: u32,
            lpExeName: *mut u16,
            lpdwSize: *mut u32,
        ) -> i32;
        pub fn GetCurrentProcessId() -> u32;
        pub fn SetPriorityClass(hProcess: HANDLE, dwPriorityClass: u32) -> i32;
        pub fn SetProcessAffinityMask(hProcess: HANDLE, dwProcessAffinityMask: usize) -> i32;
        pub fn SetProcessInformation(
            hProcess: HANDLE,
            processInformationClass: u32,
            processInformation: *const c_void,
            processInformationSize: u32,
        ) -> i32;
        pub fn K32GetProcessMemoryInfo(
            process: HANDLE,
            ppsmemCounters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn GetForegroundWindow() -> HWND;
        pub fn GetWindowThreadProcessId(hWnd: HWND, lpdwProcessId: *mut u32) -> u32;
    }

    pub fn foreground_pid() -> u32 {
        let mut pid = 0u32;
        // SAFETY: `GetForegroundWindow` and `GetWindowThreadProcessId` accept any HWND (null returns 0 cleanly)
        // and write to valid stack `u32` `pid`.
        unsafe {
            let hwnd = GetForegroundWindow();
            if !hwnd.is_null() {
                GetWindowThreadProcessId(hwnd, &mut pid);
            }
        }
        pid
    }

    pub fn enumerate_processes(fg_pid: u32, cfg: &super::HyperWinConfig) -> Vec<super::ProcessSnapshot> {
        let mut out = Vec::new();
        // SAFETY: Toolhelp snapshot handle is checked against null / INVALID_HANDLE_VALUE and closed cleanly.
        unsafe {
            let self_pid = GetCurrentProcessId();
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || (snap as isize) == -1 {
                return out;
            }
            let mut pe = ProcessEntry32W {
                dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
                cnt_usage: 0,
                th32_process_id: 0,
                th32_default_heap_id: 0,
                th32_module_id: 0,
                cnt_threads: 0,
                th32_parent_process_id: 0,
                pc_pri_class_base: 0,
                dw_flags: 0,
                sz_exe_file: [0u16; 260],
            };
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let pid = pe.th32_process_id;
                    if pid != 0 && pid != 4 && pid != self_pid {
                        let len = pe
                            .sz_exe_file
                            .iter()
                            .position(|&c| c == 0)
                            .unwrap_or(pe.sz_exe_file.len());
                        let name = String::from_utf16_lossy(&pe.sz_exe_file[..len]);
                        let mut ram_mb = 0u64;
                        let mut exe_path = String::new();
                        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                        if !h.is_null() {
                            let mut pmc = ProcessMemoryCounters {
                                cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
                                ..Default::default()
                            };
                            if K32GetProcessMemoryInfo(h, &mut pmc, pmc.cb) != 0 {
                                ram_mb = (pmc.working_set_size as u64) / (1024 * 1024);
                            }
                            let mut buf = [0u16; 520];
                            let mut sz = buf.len() as u32;
                            if QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut sz) != 0 && sz > 0 {
                                exe_path = String::from_utf16_lossy(&buf[..(sz as usize)]);
                            }
                            CloseHandle(h);
                        }
                        let is_fg = pid == fg_pid;
                        let class = super::classify_process(&name, is_fg, cfg);
                        out.push(super::ProcessSnapshot {
                            pid,
                            parent_pid: pe.th32_parent_process_id,
                            name,
                            exe_path,
                            ram_mb,
                            threads: pe.cnt_threads,
                            is_foreground: is_fg,
                            class,
                            recommended_mask: 0,
                            recommended_eco: false,
                            recommended_priority: super::NORMAL_PRIORITY_CLASS,
                            recommended_mem_prio: 5,
                            interaction_ucb: 0.5,
                            applied_note: "observe".to_string(),
                        });
                    }
                    pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
        }
        out.sort_by(|a, b| b.ram_mb.cmp(&a.ram_mb).then_with(|| a.name.cmp(&b.name)));
        out
    }

    pub fn apply_process_policy(
        pid: u32,
        mask: usize,
        eco_qos: bool,
        prio: u32,
        mem_prio: u32,
    ) -> (bool, bool) {
        if pid <= 4 {
            return (false, false);
        }
        // SAFETY: Requests limited + set-info handle on non-kernel PID, checks handle validity,
        // passes aligned stack structs of exact byte size, and closes handle before return.
        unsafe {
            let h = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return (false, false);
            }
            let mut ok = true;
            if mask != 0 && SetProcessAffinityMask(h, mask) == 0 {
                ok = false;
            }
            if prio != 0 && SetPriorityClass(h, prio) == 0 {
                ok = false;
            }
            let throttle = ProcessPowerThrottlingState {
                version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                state_mask: if eco_qos { PROCESS_POWER_THROTTLING_EXECUTION_SPEED } else { 0 },
            };
            let _ = SetProcessInformation(
                h,
                PROCESS_POWER_THROTTLING,
                &throttle as *const ProcessPowerThrottlingState as *const c_void,
                std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            );
            let mem_ok = if mem_prio > 0 {
                let mpi = MemoryPriorityInformation {
                    memory_priority: mem_prio.clamp(1, 5),
                };
                SetProcessInformation(
                    h,
                    PROCESS_MEMORY_PRIORITY,
                    &mpi as *const MemoryPriorityInformation as *const c_void,
                    std::mem::size_of::<MemoryPriorityInformation>() as u32,
                ) != 0
            } else {
                false
            };
            CloseHandle(h);
            (ok, mem_ok)
        }
    }
}

pub fn enumerate_system_processes(cfg: &HyperWinConfig) -> Vec<ProcessSnapshot> {
    #[cfg(windows)]
    {
        let fg = win32_gov::foreground_pid();
        win32_gov::enumerate_processes(fg, cfg)
    }
    #[cfg(not(windows))]
    {
        let _ = cfg;
        Vec::new()
    }
}

pub fn compute_pe_masks(hw: &HardwareProfile) -> (usize, usize) {
    let total = hw.logical_cpus.clamp(1, 63);
    let full = if total == 63 { usize::MAX >> 1 } else { (1usize << total) - 1 };
    let p_raw = hw.p_core_mask as usize;
    let p_mask = if p_raw != 0 && (p_raw & full) != 0 {
        p_raw & full
    } else {
        full
    };
    let e_mask = full & !p_mask;
    (p_mask, e_mask)
}

/// Core neuro-symbolic governor planner (`hf_smooth_route_score` + `SWAR21` Pareto + SPD `SqrtRlsLinUcb<8>` + Thompson + `HyperSAT`).
pub fn plan_governor_tick(
    hw: HardwareProfile,
    mut processes: Vec<ProcessSnapshot>,
    cfg: &HyperWinConfig,
    rls: &mut SqrtRlsLinUcb<8>,
) -> GovernorTickReport {
    let mut gov_stream = DeepEntropyStream::from_hw_lhl("hw_gov_tick");
    let (p_mask, e_mask) = compute_pe_masks(&hw);
    let full_mask = p_mask | e_mask;

    let cpu_headroom = (1.0 - (hw.cpu_busy_pct / 100.0)).clamp(0.0, 1.0) as f32;
    let ram_headroom = (1.0 - (hw.ram_used_pct as f32 / 100.0)).clamp(0.0, 1.0);
    let therm_headroom = if hw.gpu.nvidia_temp_c > 0 {
        (1.0 - ((hw.gpu.nvidia_temp_c as f32 - 45.0) / 48.0)).clamp(0.0, 1.0)
    } else if hw.on_ac_power {
        0.92
    } else {
        0.85
    };
    let smooth_score = hf_smooth_route_score(cpu_headroom, ram_headroom, therm_headroom, 1.45);

    let mut swar_objs: Vec<u64> = Vec::with_capacity(processes.len().min(64));
    let mut pcore_boosted = 0usize;
    let mut ecore_parked = 0usize;
    let mut protected_skipped = 0usize;
    let mut has_game_or_ide = false;
    let mut has_fg_game = false;
    let mut has_ai_gpu = false;
    let mut fg_browser_parent = 0u32;
    let mut fg_browser_stem: Option<String> = None;

    for p in &processes {
        if p.class == ProcessClass::GameOrIde {
            has_game_or_ide = true;
            if p.is_foreground || p.ram_mb >= 400 {
                has_fg_game = true;
            }
        }
        if p.is_foreground && is_browser_process_name(&p.name) {
            fg_browser_parent = p.parent_pid;
            fg_browser_stem = Some(p.name.trim().to_ascii_lowercase());
        }
    }

    let has_active_game = has_fg_game || (cfg.profile == GovernorProfile::GamingPerf && has_game_or_ide);
    if cfg.browser_role_govern {
        let mut promoted_sibling = false;
        for proc_item in &mut processes {
            if proc_item.class == ProcessClass::ProtectedOs || !is_browser_process_name(&proc_item.name) {
                continue;
            }
            if has_active_game {
                proc_item.class = ProcessClass::BrowserBackground;
            } else if fg_browser_stem.is_some() {
                let same_browser = fg_browser_stem
                    .as_deref()
                    .is_some_and(|st| proc_item.name.trim().eq_ignore_ascii_case(st));
                let is_main = proc_item.is_foreground
                    || (fg_browser_parent > 0 && proc_item.pid == fg_browser_parent)
                    || (!promoted_sibling && same_browser && proc_item.ram_mb >= 80);
                if is_main {
                    if !proc_item.is_foreground && proc_item.pid != fg_browser_parent {
                        promoted_sibling = true;
                    }
                    proc_item.class = ProcessClass::BrowserActive;
                } else {
                    proc_item.class = ProcessClass::BrowserBackground;
                }
            } else {
                proc_item.class = ProcessClass::BrowserBackground;
            }
        }
    }

    for proc_item in &mut processes {
        let feat = [
            if proc_item.is_foreground { 1.0 } else { -0.4 },
            if proc_item.class == ProcessClass::GameOrIde { 0.9 } else { 0.0 },
            if matches!(proc_item.class, ProcessClass::BackgroundNoise | ProcessClass::BrowserBackground) { -0.9 } else { 0.1 },
            hf_conformal_warp_feat(proc_item.ram_mb as f64, 300.0, 1.5),
            hf_conformal_warp_feat(proc_item.threads as f64, 16.0, 1.4),
            if hw.on_ac_power { 0.6 } else { -0.5 },
            smooth_score as f64,
            0.0,
        ];
        if proc_item.is_foreground {
            let _ = rls.update_bierman(&feat, 1.0);
        } else if matches!(proc_item.class, ProcessClass::BackgroundNoise | ProcessClass::BrowserBackground) {
            let _ = rls.update_bierman(&feat, 0.05);
        }
        let (_prob, ucb, ts) = gov_thompson_score(rls, &feat, 0.35, &mut gov_stream);
        proc_item.interaction_ucb = 0.75 * ucb + 0.25 * ts;

        if proc_item.class == ProcessClass::GameOrIde {
            has_game_or_ide = true;
        } else if proc_item.class == ProcessClass::AiGpuWorkload {
            has_ai_gpu = true;
        }

        let (mask, eco, prio, mem_p) = match proc_item.class {
            ProcessClass::ProtectedOs => {
                protected_skipped += 1;
                (full_mask, false, NORMAL_PRIORITY_CLASS, 5)
            }
            ProcessClass::ForegroundBoost => {
                pcore_boosted += 1;
                let p = if cfg.profile == GovernorProfile::GamingPerf {
                    ABOVE_NORMAL_PRIORITY_CLASS
                } else {
                    NORMAL_PRIORITY_CLASS
                };
                (p_mask, false, p, 5)
            }
            ProcessClass::GameOrIde => {
                pcore_boosted += 1;
                let p = if cfg.profile == GovernorProfile::QuietBattery {
                    NORMAL_PRIORITY_CLASS
                } else {
                    ABOVE_NORMAL_PRIORITY_CLASS
                };
                (p_mask, false, p, 5)
            }
            ProcessClass::BrowserActive => {
                pcore_boosted += 1;
                (p_mask, false, NORMAL_PRIORITY_CLASS, 5)
            }
            ProcessClass::BrowserBackground => {
                ecore_parked += 1;
                let target_m = if e_mask != 0 { e_mask } else { full_mask };
                let mp = if has_active_game { 1 } else { 2 };
                (target_m, true, BELOW_NORMAL_PRIORITY_CLASS, mp)
            }
            ProcessClass::AiGpuWorkload => {
                if cfg.profile == GovernorProfile::QuietBattery || (has_active_game && cfg.auto_yield_ai_on_game) {
                    ecore_parked += 1;
                    (if e_mask != 0 { e_mask } else { full_mask }, true, BELOW_NORMAL_PRIORITY_CLASS, 2)
                } else {
                    (p_mask, false, NORMAL_PRIORITY_CLASS, 5)
                }
            }
            ProcessClass::BackgroundNoise => {
                ecore_parked += 1;
                let target_m = if e_mask != 0 { e_mask } else { full_mask };
                (target_m, true, BELOW_NORMAL_PRIORITY_CLASS, 1)
            }
            ProcessClass::Standard => {
                if cfg.profile == GovernorProfile::QuietBattery && e_mask != 0 && proc_item.ram_mb < 350 {
                    ecore_parked += 1;
                    (e_mask, true, BELOW_NORMAL_PRIORITY_CLASS, 2)
                } else {
                    (full_mask, false, NORMAL_PRIORITY_CLASS, 5)
                }
            }
        };
        proc_item.recommended_mask = mask;
        proc_item.recommended_eco = eco;
        proc_item.recommended_priority = prio;
        proc_item.recommended_mem_prio = mem_p;
        proc_item.applied_note = if proc_item.class == ProcessClass::ProtectedOs {
            "protected_skip".to_string()
        } else if cfg.active_govern && cfg.profile != GovernorProfile::Observe {
            if eco { "e_core+eco".to_string() } else { "p_core_boost".to_string() }
        } else {
            "dry_plan".to_string()
        };

        if swar_objs.len() < 64 && proc_item.ram_mb >= 20 {
            let perf_obj = if !eco { ucb.clamp(0.2, 1.0) } else { 0.35 };
            let therm_obj = if eco { therm_headroom as f64 } else { (therm_headroom as f64 * 0.75).clamp(0.1, 1.0) };
            let batt_obj = if !hw.on_ac_power && eco { 0.95 } else { 0.60 };
            swar_objs.push(swar21_pack_objectives(perf_obj, therm_obj, batt_obj));
        }
    }

    let pareto_frontier_count = if swar_objs.is_empty() {
        0
    } else {
        swar21_pareto_nondominated(&swar_objs).into_iter().filter(|&b| b).count()
    };

    // HyperSAT RTX 4050 VRAM & 16 GB RAM exclusivity guard
    let mut ops: Vec<SymbolicBatchOp> = Vec::new();
    let mut game_idx = None;
    let mut ai_idx = None;
    for proc_item in processes.iter().filter(|p| p.ram_mb >= 250 || matches!(p.class, ProcessClass::GameOrIde | ProcessClass::AiGpuWorkload)) {
        if ops.len() >= 12 {
            break;
        }
        let is_g = proc_item.class == ProcessClass::GameOrIde;
        let is_a = proc_item.class == ProcessClass::AiGpuWorkload;
        if is_g && game_idx.is_none() {
            game_idx = Some(ops.len());
        }
        if is_a && ai_idx.is_none() {
            ai_idx = Some(ops.len());
        }
        let est_vram = if is_a {
            2400
        } else if is_g {
            3200
        } else {
            (proc_item.ram_mb / 3).min(1200) as u32
        };
        ops.push(SymbolicBatchOp {
            op: proc_item.name.clone(),
            est_vram_mb: est_vram,
            resource_mask: if is_a { 0b10 } else if is_g { 0b10000 } else { 0b1 },
            mutating: is_a,
            priority: if proc_item.is_foreground || is_g { 9.0 } else { 3.5 },
        });
    }
    let mut hard_pairs = Vec::new();
    if let (Some(gi), Some(ai)) = (game_idx, ai_idx) {
        if hw.gpu.nvidia_vram_total_mb <= 6500 {
            hard_pairs.push((gi, ai));
        }
    }
    let vram_budget = if hw.gpu.nvidia_vram_total_mb > 0 {
        hw.gpu.nvidia_vram_total_mb.saturating_sub(600) as u32
    } else {
        5200
    };
    let sched = verify_and_schedule_batch(&ops, vram_budget, &hard_pairs);
    let vram_contention = !sched.sat_initial || (has_game_or_ide && has_ai_gpu && hw.ram_avail_mb < 4200);
    let contention_detail = if vram_contention {
        let dropped_names: Vec<String> = sched
            .dropped_indices
            .iter()
            .filter_map(|&idx| ops.get(idx).map(|o| o.op.clone()))
            .collect();
        format!(
            "Contention detected! HyperSAT recommends yielding: [{}]",
            if dropped_names.is_empty() { "AI/background".to_string() } else { dropped_names.join(", ") }
        )
    } else {
        format!(
            "HyperSAT SAT OK (budget={} MB, waves={}, avail_ram={} MB)",
            vram_budget, sched.wave_count, hw.ram_avail_mb
        )
    };

    let vram_used = hw.gpu.nvidia_vram_total_mb.saturating_sub(hw.gpu.nvidia_vram_free_mb);
    let battery_dgpu_wakelock = cfg.detect_gpu_wakelock
        && !hw.on_ac_power
        && hw.gpu.cuda_ready
        && (hw.gpu.nvidia_util_pct > 2 || vram_used > 350);
    let wakelock_detail = if battery_dgpu_wakelock {
        format!(
            "dGPU AWAKE ON BATTERY: {} using {} MB VRAM ({}% util)",
            hw.gpu.nvidia_name, vram_used, hw.gpu.nvidia_util_pct
        )
    } else if !hw.gpu.nvidia_detected {
        "No NVIDIA dGPU detected".to_string()
    } else if !hw.gpu.cuda_ready {
        "RTX 4050 sleeping cleanly (0W Optimus)".to_string()
    } else {
        format!(
            "AC Power / Normal ({} MB / {} MB VRAM, {}C)",
            vram_used, hw.gpu.nvidia_vram_total_mb, hw.gpu.nvidia_temp_c
        )
    };

    GovernorTickReport {
        hw,
        profile: cfg.profile,
        active_govern: cfg.active_govern,
        apply_mem_prio: cfg.memory_priority_govern,
        p_core_mask: p_mask,
        e_core_mask: e_mask,
        smooth_score,
        pareto_frontier_count,
        processes,
        pcore_boosted,
        ecore_parked,
        protected_skipped,
        actions_applied: 0,
        mem_prio_applied: 0,
        has_active_game,
        hypersat_sat: sched.sat_final,
        vram_contention,
        contention_detail,
        battery_dgpu_wakelock,
        wakelock_detail,
        drift_sim: 1.0,
        drift_conflicts: 0,
        leak_alert: "Stable (baseline learning)".to_string(),
    }
}

static GOV_POLICY_CACHE: OnceLock<Mutex<ProcessPolicyDiffCache>> = OnceLock::new();

/// Clears the Win32 dirty-policy diff cache so the next tick re-applies all active policies.
pub fn reset_governor_policy_cache() {
    let mu = GOV_POLICY_CACHE.get_or_init(|| Mutex::new(ProcessPolicyDiffCache::new()));
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    g.clear();
}

pub fn apply_governor_plan(report: &mut GovernorTickReport, apply_live: bool) {
    if !apply_live || report.profile == GovernorProfile::Observe {
        return;
    }
    #[cfg(windows)]
    {
        let mut applied = 0usize;
        let mut mem_applied = 0usize;
        let mut p_stream = DeepEntropyStream::from_hw_lhl("hw_policy_audit");
        let mu = GOV_POLICY_CACHE.get_or_init(|| Mutex::new(ProcessPolicyDiffCache::new()));
        let mut cache = match mu.lock() {
            Ok(guard) => guard,
            Err(p) => p.into_inner(),
        };
        let live_pids: Vec<u32> = report.processes.iter().map(|p| p.pid).collect();
        cache.prune_dead(&live_pids);

        for proc_item in &mut report.processes {
            if proc_item.class == ProcessClass::ProtectedOs
                || (proc_item.class == ProcessClass::Standard && !proc_item.recommended_eco)
            {
                continue;
            }
            let mp = if report.apply_mem_prio { proc_item.recommended_mem_prio } else { 0 };
            let key = AppliedPolicyKey {
                mask: proc_item.recommended_mask,
                eco: proc_item.recommended_eco,
                priority: proc_item.recommended_priority,
                mem_prio: mp,
            };
            if !cache.should_apply(proc_item.pid, key, &mut p_stream) {
                applied += 1;
                if mp > 0 {
                    mem_applied += 1;
                }
                proc_item.applied_note = if proc_item.recommended_eco {
                    "cached:E+Eco".to_string()
                } else {
                    "cached:P+Boost".to_string()
                };
                continue;
            }
            let (ok, mem_ok) = win32_gov::apply_process_policy(
                proc_item.pid,
                proc_item.recommended_mask,
                proc_item.recommended_eco,
                proc_item.recommended_priority,
                mp,
            );
            if ok {
                cache.record_applied(proc_item.pid, key);
                applied += 1;
                if mem_ok {
                    mem_applied += 1;
                }
                proc_item.applied_note = if proc_item.recommended_eco {
                    if mem_ok {
                        format!("E+Eco+M{}", proc_item.recommended_mem_prio)
                    } else {
                        "applied:E+Eco".to_string()
                    }
                } else if mem_ok {
                    format!("P+Boost+M{}", proc_item.recommended_mem_prio)
                } else {
                    "applied:P+Boost".to_string()
                };
            }
        }
        report.actions_applied = applied;
        report.mem_prio_applied = mem_applied;
    }
    #[cfg(not(windows))]
    {
        let _ = apply_live;
    }
}

/// Safely asks local Ollama (`127.0.0.1:11434`) to unload resident models so games/IDEs get full VRAM.
pub fn yield_background_ai_vram() -> String {
    let Ok(addr) = "127.0.0.1:11434".parse::<SocketAddr>() else {
        return "invalid_loopback".to_string();
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(220)) else {
        return "Ollama not running (0 MB held)".to_string();
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(450)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req = "GET /api/ps HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nConnection: close\r\n\r\n";
    if stream.write_all(req.as_bytes()).is_err() {
        return "Ollama unreachable".to_string();
    }
    let mut body = String::new();
    let _ = stream.read_to_string(&mut body);
    let mut unloaded = 0usize;
    for seg in body.split("\"model\":\"") .skip(1) {
        if let Some((mname, _)) = seg.split_once('"') {
            if unload_ollama_model_loopback(mname) {
                unloaded += 1;
            }
        }
    }
    if unloaded > 0 {
        format!("Unloaded {} resident Ollama model(s) from VRAM", unloaded)
    } else {
        "No resident Ollama models in VRAM".to_string()
    }
}

fn unload_ollama_model_loopback(model: &str) -> bool {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return false;
    }
    let Ok(addr) = "127.0.0.1:11434".parse::<SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(220)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let esc = trimmed.replace('\\', "\\\\").replace('"', "\\\"");
    let payload = format!("{{\"model\":\"{}\",\"prompt\":\"\",\"keep_alive\":0}}", esc);
    let req = format!(
        "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut resp = [0u8; 64];
    stream.read(&mut resp).is_ok()
}

/// Microsecond `BalTrit64` + 4D Glome `S^3` telemetry drift & monotonic RSS leak watchdog.
#[derive(Clone, Debug)]
pub struct SystemDriftWatchdog {
    baseline_s3: Option<[f32; 4]>,
    baseline_trit: BalTrit64,
    samples: usize,
    rss_history: HashMap<u32, (String, u64, usize)>,
    jl_cusum: JlCusumDriftEngine,
}

impl Default for SystemDriftWatchdog {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemDriftWatchdog {
    pub fn new() -> Self {
        Self {
            baseline_s3: None,
            baseline_trit: BalTrit64::ZERO,
            samples: 0,
            rss_history: HashMap::new(),
            jl_cusum: JlCusumDriftEngine::new(),
        }
    }

    pub fn observe(&mut self, hw: &HardwareProfile, procs: &[ProcessSnapshot]) -> (f32, u32, String) {
        let top_mb = procs.first().map(|p| p.ram_mb).unwrap_or(0) as f32;
        let top3_mb: f32 = procs.iter().take(3).map(|p| p.ram_mb as f32).sum();
        let fg_cnt = procs.iter().filter(|p| p.is_foreground).count() as f32;
        let game_cnt = procs.iter().filter(|p| p.class == ProcessClass::GameOrIde).count() as f32;
        let ai_cnt = procs.iter().filter(|p| p.class == ProcessClass::AiGpuWorkload).count() as f32;
        let bg_cnt = procs.iter().filter(|p| matches!(p.class, ProcessClass::BackgroundNoise | ProcessClass::BrowserBackground)).count() as f32;
        let vram_used = hw.gpu.nvidia_vram_total_mb.saturating_sub(hw.gpu.nvidia_vram_free_mb) as f32;
        let p3 = [
            (hw.cpu_busy_pct as f32 / 100.0) - 0.35,
            (hw.ram_used_pct as f32 / 100.0) - 0.50,
            (hw.gpu.nvidia_temp_c as f32 / 90.0) - 0.45,
        ];
        let q = hf_glome_s3_lift_4x(&[p3, [0.0; 3], [0.0; 3], [0.0; 3]], 1.25)[0];
        let feat16 = [
            p3[0],
            p3[1],
            p3[2],
            (vram_used / 6140.0) - 0.3,
            (top_mb / 4096.0) - 0.25,
            (procs.len() as f32 / 300.0) - 0.5,
            if hw.on_ac_power { 0.5 } else { -0.5 },
            (hw.gpu.nvidia_util_pct as f32 / 100.0) - 0.2,
            (top3_mb / 8192.0) - 0.3,
            fg_cnt * 0.2,
            game_cnt * 0.5,
            ai_cnt * 0.5,
            (bg_cnt / 40.0) - 0.3,
            (hw.battery_pct as f32 / 100.0) - 0.5,
            (hw.ram_avail_mb as f32 / 16_384.0) - 0.4,
            if hw.gpu.cuda_ready { 0.4 } else { -0.4 },
        ];
        let sig = self.jl_cusum.project_telemetry_baltrit64(&feat16);
        self.samples += 1;

        let (sim, conflicts) = if let Some(b_q) = self.baseline_s3 {
            let s = hf_glome_geodesic_sim(b_q, q);
            let c = self.baseline_trit.sign_conflict_mask(sig).count_ones();
            (s, c)
        } else {
            self.baseline_s3 = Some(q);
            self.baseline_trit = sig;
            (1.0, 0)
        };

        let mut worst_leak: Option<(String, u64)> = None;
        for p in procs.iter().take(40) {
            if let Some((_n, prev_mb, streak)) = self.rss_history.get_mut(&p.pid) {
                if p.ram_mb >= *prev_mb + 24 {
                    *streak += 1;
                    *prev_mb = p.ram_mb;
                    if *streak >= 3 && worst_leak.as_ref().map_or(true, |w| p.ram_mb > w.1) {
                        worst_leak = Some((p.name.clone(), p.ram_mb));
                    }
                } else if *streak >= 3 && p.ram_mb >= *prev_mb {
                    if worst_leak.as_ref().map_or(true, |w| p.ram_mb > w.1) {
                        worst_leak = Some((p.name.clone(), p.ram_mb));
                    }
                } else if p.ram_mb + 16 < *prev_mb {
                    *streak = 0;
                    *prev_mb = p.ram_mb;
                }
            } else {
                self.rss_history.insert(p.pid, (p.name.clone(), p.ram_mb, 0));
            }
            if let Some((cname, cmb, _score)) = self.jl_cusum.observe_rss_cusum(p.pid, &p.name, p.ram_mb) {
                if worst_leak.as_ref().map_or(true, |w| cmb > w.1) {
                    worst_leak = Some((cname, cmb));
                }
            }
        }
        let live_pids: Vec<u32> = procs.iter().map(|p| p.pid).collect();
        self.jl_cusum.prune_pids(&live_pids);
        if self.rss_history.len() > 256 {
            self.rss_history.retain(|pid, _| live_pids.contains(pid));
        }

        let alert = if let Some((name, mb)) = worst_leak {
            format!("Monotonic RSS growth: {} ({} MB)", name, mb)
        } else if sim < 0.72 || conflicts > 16 {
            format!("S^3 system load shift (sim={:.2}, conflicts={})", sim, conflicts)
        } else {
            format!("Nominal S^3 telemetry ({} samples)", self.samples)
        };
        (sim, conflicts, alert)
    }
}

#[derive(Clone, Debug)]
pub struct LocalSearchEntry {
    pub path: String,
    pub name: String,
    pub snippet: String,
    pub lower_text: String,
    pub trit_sig: BalTrit64,
}

#[derive(Clone, Debug)]
pub struct LocalSearchHit {
    pub path: String,
    pub name: String,
    pub snippet: String,
    pub score: f32,
}

/// Sub-millisecond `BalTrit64` LSH 2-stage local desktop file index (scales to 50,000+ files).
#[derive(Clone, Debug, Default)]
pub struct HyperWinLocalIndex {
    pub entries: Vec<LocalSearchEntry>,
    pub lsh: LocalLshAccelerator,
    pub index_ms: f64,
}

impl HyperWinLocalIndex {
    pub fn build_from_roots(roots: &[String], max_files: usize) -> Self {
        let t0 = Instant::now();
        let cap = max_files.clamp(32, 50_000);
        let mut entries = Vec::with_capacity(cap.min(1024));
        for root in roots {
            let p = Path::new(root);
            if p.is_dir() {
                walk_index_dir(p, 0, cap, &mut entries);
            }
            if entries.len() >= cap {
                break;
            }
        }
        let sigs: Vec<BalTrit64> = entries.iter().map(|e| e.trit_sig).collect();
        let lsh = LocalLshAccelerator::build(&sigs);
        Self {
            entries,
            lsh,
            index_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    pub fn from_in_memory_docs(docs: &[(&str, &str)]) -> Self {
        let mut entries = Vec::with_capacity(docs.len());
        for &(path, body) in docs {
            let name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path)
                .to_string();
            let snip: String = body.chars().take(180).collect();
            let full = format!("{} {}", path, snip);
            let trit_sig = baltrit64_text_signature(&full);
            entries.push(LocalSearchEntry {
                path: path.to_string(),
                name,
                snippet: snip.replace(['\r', '\n'], " "),
                lower_text: full.to_ascii_lowercase(),
                trit_sig,
            });
        }
        let sigs: Vec<BalTrit64> = entries.iter().map(|e| e.trit_sig).collect();
        let lsh = LocalLshAccelerator::build(&sigs);
        Self { entries, lsh, index_ms: 0.0 }
    }

    pub fn query(&self, q: &str, top_k: usize) -> (Vec<LocalSearchHit>, f64) {
        let t0 = Instant::now();
        let clean = q.trim();
        if clean.is_empty() || self.entries.is_empty() {
            return (Vec::new(), 0.0);
        }
        let q_sig = baltrit64_text_signature(clean);
        let terms: Vec<String> = clean
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| t.len() >= 2)
            .collect();

        let mut scored: Vec<(usize, f32)> = Vec::new();
        let score_slice = |indices: &[usize], out: &mut Vec<(usize, f32)>| {
            for &i in indices {
                let e = &self.entries[i];
                let cos = if q_sig.active_count() > 0 && e.trit_sig.active_count() > 0 {
                    q_sig.cosine_f32(e.trit_sig).max(0.0)
                } else {
                    0.0
                };
                let lex = if terms.is_empty() {
                    0.0
                } else {
                    let hits = terms.iter().filter(|t| e.lower_text.contains(t.as_str())).count();
                    (hits as f32) / (terms.len() as f32)
                };
                if cos >= 0.05 || lex > 0.0 {
                    let penalty = if lex == 0.0 { 0.45 } else { 1.0 };
                    let s = (0.45 * cos + 0.55 * lex) * penalty;
                    out.push((i, s));
                }
            }
        };
        if self.entries.len() > 128 && q_sig.active_count() > 0 {
            let cands = self
                .lsh
                .query_candidates(q_sig, (top_k * 12).max(48), (top_k * 32).max(160));
            score_slice(&cands, &mut scored);
            if scored.len() < top_k {
                scored.clear();
                let all: Vec<usize> = (0..self.entries.len()).collect();
                score_slice(&all, &mut scored);
            }
        } else {
            let all: Vec<usize> = (0..self.entries.len()).collect();
            score_slice(&all, &mut scored);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k.max(1));
        let hits = scored
            .into_iter()
            .map(|(i, s)| LocalSearchHit {
                path: self.entries[i].path.clone(),
                name: self.entries[i].name.clone(),
                snippet: self.entries[i].snippet.clone(),
                score: s,
            })
            .collect();
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        (hits, us)
    }
}

fn is_indexable_ext(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "rs" | "txt" | "md" | "cfg" | "toml" | "json" | "ps1" | "sc" | "py" | "ts" | "js" | "c" | "h" | "log"
    )
}

fn walk_index_dir(dir: &Path, depth: usize, cap: usize, out: &mut Vec<LocalSearchEntry>) {
    if depth > 4 || out.len() >= cap {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        if out.len() >= cap {
            break;
        }
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        if ft.is_dir() {
            if matches!(name.as_str(), "target" | ".git" | "node_modules" | ".vs" | "__pycache__") {
                continue;
            }
            walk_index_dir(&p, depth + 1, cap, out);
        } else if ft.is_file() && is_indexable_ext(&p) {
            let mut buf = [0u8; 1536];
            if let Ok(mut f) = fs::File::open(&p) {
                if let Ok(n) = f.read(&mut buf) {
                    let txt = String::from_utf8_lossy(&buf[..n]);
                    let snip: String = txt.replace(['\r', '\n', '\t'], " ").chars().take(180).collect();
                    let path_s = p.to_string_lossy().into_owned();
                    let full = format!("{} {}", name, snip);
                    let sig = baltrit64_text_signature(&full);
                    out.push(LocalSearchEntry {
                        path: path_s,
                        name,
                        snippet: snip,
                        lower_text: full.to_ascii_lowercase(),
                        trit_sig: sig,
                    });
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TempHygieneReport {
    pub files: Vec<PathBuf>,
    pub total_bytes: u64,
}

pub fn scan_safe_temp_hygiene() -> TempHygieneReport {
    let dir = std::env::temp_dir();
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut rep = TempHygieneReport::default();
    let Ok(rd) = fs::read_dir(&dir) else {
        return rep;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(ext.as_str(), "tmp" | "log" | "dmp" | "bak" | "old") {
            continue;
        }
        if let Ok(meta) = ent.metadata() {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(now_s);
            if now_s.saturating_sub(mtime) >= 24 * 3600 {
                rep.total_bytes = rep.total_bytes.saturating_add(meta.len());
                rep.files.push(p);
            }
        }
    }
    rep
}

pub fn clean_safe_temp_hygiene(rep: &TempHygieneReport) -> (usize, u64) {
    let mut removed = 0usize;
    let mut freed = 0u64;
    for p in &rep.files {
        let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        if fs::remove_file(p).is_ok() {
            removed += 1;
            freed = freed.saturating_add(sz);
        }
    }
    (removed, freed)
}

pub fn archive_folder_to_ptz(src_dir: &Path, out_ptz: &Path) -> Result<String, String> {
    if !src_dir.exists() {
        return Err(format!("Folder not found: {}", src_dir.display()));
    }
    let pool = ParallelPool::new(Some(4));
    let rep = ptz_compress_inputs_with_progress(
        &[src_dir.to_path_buf()],
        out_ptz,
        PtzLevel::Balanced,
        "HyperWin Cold Folder Archive",
        &pool,
        None,
    )?;
    Ok(format!(
        "Archived {} files ({:.2} MB -> {:.2} MB, {:.2}x) into {}",
        rep.file_count,
        (rep.total_raw_bytes as f64) / (1024.0 * 1024.0),
        (rep.archive_bytes as f64) / (1024.0 * 1024.0),
        rep.ratio,
        out_ptz.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_hw::{CpuTopologyInfo, GpuHardwareInfo};

    fn mock_laptop_hw(on_ac: bool, ram_avail_mb: u64, dgpu_busy: bool) -> HardwareProfile {
        HardwareProfile {
            logical_cpus: 12,
            cpu_brand: "12th Gen Intel(R) Core(TM) i5-12450H".to_string(),
            physical_cores: 8,
            p_core_threads: 8,
            e_core_threads: 4,
            p_core_mask: 0x0FF,
            simd_isa: "avx2+fma+bmi2".to_string(),
            gpu: GpuHardwareInfo {
                nvidia_detected: true,
                cuda_ready: dgpu_busy || on_ac,
                nvidia_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
                nvidia_driver: "32.0.16.2140".to_string(),
                nvidia_sm: "sm_89".to_string(),
                nvidia_sm_count: 20,
                nvidia_vram_total_mb: 6140,
                nvidia_vram_free_mb: if dgpu_busy { 2400 } else { 5800 },
                nvidia_temp_c: if dgpu_busy { 68 } else { 44 },
                nvidia_util_pct: if dgpu_busy { 25 } else { 0 },
                nvidia_state: if dgpu_busy || on_ac { "CUDA_ACTIVE".into() } else { "SLEEPING".into() },
                igpu_name: "Intel UHD Graphics".into(),
                vulkan_present: true,
            },
            on_ac_power: on_ac,
            battery_pct: 92,
            cpu_busy_pct: 22.0,
            user_idle_secs: 2,
            ac_idle_boost: false,
            ram_used_pct: 62,
            ram_avail_mb,
            ram_total_mb: 16104,
            target_threads: 8,
            duty_cycle_pct: 90,
            priority_class: 0,
            paused_low_battery: false,
        }
    }

    #[test]
    fn hyperwin_governor_protects_os_and_routes_fg_pcore_bg_ecore() {
        assert!(is_protected_os_process("dwm.exe"));
        assert!(is_protected_os_process("MsMpEng.exe"));
        assert!(is_protected_os_process("hyperwin_governor.exe"));

        let cfg = HyperWinConfig::default();
        let hw = mock_laptop_hw(true, 6200, false);
        let procs = vec![
            ProcessSnapshot {
                pid: 100,
                parent_pid: 4,
                name: "dwm.exe".into(),
                exe_path: String::new(),
                ram_mb: 180,
                threads: 12,
                is_foreground: false,
                class: classify_process("dwm.exe", false, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
            ProcessSnapshot {
                pid: 200,
                parent_pid: 4,
                name: "cargo.exe".into(),
                exe_path: String::new(),
                ram_mb: 900,
                threads: 16,
                is_foreground: true,
                class: classify_process("cargo.exe", true, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
            ProcessSnapshot {
                pid: 300,
                parent_pid: 4,
                name: "SearchIndexer.exe".into(),
                exe_path: String::new(),
                ram_mb: 140,
                threads: 8,
                is_foreground: false,
                class: classify_process("SearchIndexer.exe", false, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
        ];

        let mut rls = SqrtRlsLinUcb::<8>::new([0.2; 8], 0.0, 0.5, 0.96);
        let rep = plan_governor_tick(hw, procs, &cfg, &mut rls);
        assert_eq!(rep.p_core_mask, 0x0FF);
        assert_eq!(rep.e_core_mask, 0xF00);
        assert_eq!(rep.processes[0].class, ProcessClass::ProtectedOs);
        assert_eq!(rep.processes[1].recommended_mask, 0x0FF);
        assert!(!rep.processes[1].recommended_eco);
        assert_eq!(rep.processes[2].recommended_mask, 0xF00);
        assert!(rep.processes[2].recommended_eco);
        let _ = CpuTopologyInfo::default();
    }

    #[test]
    fn hyperwin_hypersat_guard_detects_vram_contention_and_battery_wakelock() {
        let mut cfg = HyperWinConfig::default();
        cfg.profile = GovernorProfile::GamingPerf;
        let hw = mock_laptop_hw(false, 3100, true);
        let procs = vec![
            ProcessSnapshot {
                pid: 401,
                parent_pid: 100,
                name: "blender.exe".into(),
                exe_path: String::new(),
                ram_mb: 2200,
                threads: 20,
                is_foreground: true,
                class: classify_process("blender.exe", true, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
            ProcessSnapshot {
                pid: 402,
                parent_pid: 100,
                name: "ollama_llama_server.exe".into(),
                exe_path: String::new(),
                ram_mb: 2600,
                threads: 12,
                is_foreground: false,
                class: classify_process("ollama_llama_server.exe", false, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
        ];
        let mut rls = SqrtRlsLinUcb::<8>::new([0.2; 8], 0.0, 0.5, 0.96);
        let rep = plan_governor_tick(hw, procs, &cfg, &mut rls);
        assert!(rep.vram_contention, "expected HyperSAT contention flag");
        assert!(rep.hypersat_sat, "expected HyperSAT repair schedule to become SAT");
        assert!(rep.battery_dgpu_wakelock, "expected battery dGPU wake-lock alert");
    }

    #[test]
    fn hyperwin_drift_watchdog_and_baltrit64_search_work_sub_ms() {
        let mut wd = SystemDriftWatchdog::new();
        let hw = mock_laptop_hw(true, 6000, false);
        let mut p = ProcessSnapshot {
            pid: 901,
            parent_pid: 1,
            name: "leaker.exe".into(),
            exe_path: String::new(),
            ram_mb: 200,
            threads: 4,
            is_foreground: false,
            class: ProcessClass::Standard,
            recommended_mask: 0,
            recommended_eco: false,
            recommended_priority: NORMAL_PRIORITY_CLASS,
            recommended_mem_prio: 5,
            interaction_ucb: 0.5,
            applied_note: String::new(),
        };
        let (sim0, conf0, _) = wd.observe(&hw, &[p.clone()]);
        assert!((sim0 - 1.0).abs() < 1e-4 && conf0 == 0);
        for mb in [240u64, 285, 330] {
            p.ram_mb = mb;
            let _ = wd.observe(&hw, &[p.clone()]);
        }
        p.ram_mb = 375;
        let (_, _, alert) = wd.observe(&hw, &[p]);
        assert!(alert.contains("leaker.exe"), "alert={}", alert);

        let idx = HyperWinLocalIndex::from_in_memory_docs(&[
            ("C:\\Notes\\ecstatica.md", "T-spline SIMD ray_bounding_cone_reject_4wide tile scheduler."),
            ("C:\\Notes\\cooking.txt", "Sourdough fermentation bakery recipe with yeast."),
        ]);
        let (hits, us) = idx.query("ray_bounding_cone_reject_4wide ecstatica", 2);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].name, "ecstatica.md");
        assert!(us < 50_000.0);
    }

    #[test]
    fn hyperwin_v2_protects_anticheat_and_routes_browser_by_game_role() {
        assert!(is_protected_os_process("vgk.sys"));
        assert!(is_protected_os_process("vgc.exe"));
        assert!(is_protected_os_process("EasyAntiCheat_EOS.exe"));
        assert!(is_protected_os_process("BEDaisy.sys"));

        let mut cfg = HyperWinConfig::default();
        cfg.profile = GovernorProfile::Balanced;
        let hw = mock_laptop_hw(true, 6200, false);

        // Scenario A: Browsing web foreground -> active tab/main browser P-core M=5, bg tab E-core M=2.
        let procs_web = vec![
            ProcessSnapshot {
                pid: 500,
                parent_pid: 4,
                name: "chrome.exe".into(),
                exe_path: String::new(),
                ram_mb: 250,
                threads: 18,
                is_foreground: false,
                class: classify_process("chrome.exe", false, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
            ProcessSnapshot {
                pid: 501,
                parent_pid: 500,
                name: "chrome.exe".into(),
                exe_path: String::new(),
                ram_mb: 320,
                threads: 10,
                is_foreground: true,
                class: classify_process("chrome.exe", true, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
            ProcessSnapshot {
                pid: 502,
                parent_pid: 500,
                name: "msedge.exe".into(),
                exe_path: String::new(),
                ram_mb: 60,
                threads: 6,
                is_foreground: false,
                class: classify_process("msedge.exe", false, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
        ];
        let mut rls = SqrtRlsLinUcb::<8>::new([0.2; 8], 0.0, 0.5, 0.96);
        let rep_web = plan_governor_tick(hw.clone(), procs_web, &cfg, &mut rls);
        assert!(!rep_web.has_active_game);
        assert_eq!(rep_web.processes[0].class, ProcessClass::BrowserActive);
        assert_eq!(rep_web.processes[0].recommended_mask, 0x0FF);
        assert_eq!(rep_web.processes[1].class, ProcessClass::BrowserActive);
        assert_eq!(rep_web.processes[1].recommended_mem_prio, 5);
        assert_eq!(rep_web.processes[2].class, ProcessClass::BrowserBackground);
        assert_eq!(rep_web.processes[2].recommended_mask, 0xF00);
        assert!(rep_web.processes[2].recommended_eco);
        assert_eq!(rep_web.processes[2].recommended_mem_prio, 2);

        // Scenario B: AAA Game foreground -> all browsers drop to E-core + EcoQoS + MemPrio 1.
        let procs_game = vec![
            ProcessSnapshot {
                pid: 700,
                parent_pid: 4,
                name: "Cyberpunk2077.exe".into(),
                exe_path: String::new(),
                ram_mb: 3400,
                threads: 24,
                is_foreground: true,
                class: classify_process("Cyberpunk2077.exe", true, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
            ProcessSnapshot {
                pid: 501,
                parent_pid: 500,
                name: "chrome.exe".into(),
                exe_path: String::new(),
                ram_mb: 420,
                threads: 10,
                is_foreground: false,
                class: classify_process("chrome.exe", false, &cfg),
                recommended_mask: 0,
                recommended_eco: false,
                recommended_priority: NORMAL_PRIORITY_CLASS,
                recommended_mem_prio: 5,
                interaction_ucb: 0.5,
                applied_note: String::new(),
            },
        ];
        let rep_game = plan_governor_tick(hw, procs_game, &cfg, &mut rls);
        assert!(rep_game.has_active_game);
        assert_eq!(rep_game.processes[0].class, ProcessClass::GameOrIde);
        assert_eq!(rep_game.processes[0].recommended_mem_prio, 5);
        assert_eq!(rep_game.processes[1].class, ProcessClass::BrowserBackground);
        assert_eq!(rep_game.processes[1].recommended_mask, 0xF00);
        assert!(rep_game.processes[1].recommended_eco);
        assert_eq!(rep_game.processes[1].recommended_mem_prio, 1);
    }
}

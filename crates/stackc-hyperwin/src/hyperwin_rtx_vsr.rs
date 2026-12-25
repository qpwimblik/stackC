//! HyperWin Governor 2.3 — NVIDIA RTX Video Super Resolution (VSR) & Video Quality Optimizer.
//!
//! Pure Rust `std` + Win32 / NVAPI FFI (`nvapi64.dll`, `kernel32`, `advapi32`).
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.
//!
//! Implements all 5 `stackC` research pillars around the Ada Lovelace NVDEC + Tensor VSR pipeline:
//! 1. `HyperSAT` Video Policy Solver — resolves Optimus RTX VSR vs Gaming / AI / Battery contention.
//! 2. `SWAR21` Pareto Multi-Objective Ranker — scores VSR L1-L4 / HDR / iGPU / MPV across quality, W, cadence.
//! 3. Hyper-Focal `C^2` Hysteresis + Thermal Slope — prevents mid-scene quality flapping & fan oscillation.
//! 4. `BalTrit64` + 4D Glome `S^3` Drift Watchdog — detects idle `P0` dGPU wake leaks, CPU decode fallback,
//!    stream bitrate collapse & 144Hz/24fps exact cadence.
//! 5. Native `nvapi64.dll` Telemetry + Actionable Optimizers — Dual-Browser VSR Split, RTX app pinning,
//!    and `mpv.conf` + Hyper-Focal `asinh` deband/edge shader export.

use std::fs;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_neuro_math::{
    hf_glome_geodesic_sim, hf_glome_s3_lift_4x, hf_smooth_route_score, swar21_pack_objectives,
    swar21_pareto_nondominated,
};
use stackc::hypersat::solve_text;
use crate::hyperwin_core::{ProcessClass, ProcessSnapshot};
use crate::hyperwin_net_gpu::{set_user_gpu_preference, GpuPrefEntry, GpuPrefMode, WifiNetTelemetry};
pub use crate::hyperwin_social_master::{
    apply_video_chat_boost_now, export_cam_encoder_social_kit, format_cam_encoder_cli_report,
    render_cam_encoder_tab_cards, run_cam_encoder_suite_audit_and_bench, CamEncoderSuiteReport,
};
pub use crate::hyperwin_stream4k60::{
    export_stream4k60_kit, format_stream4k60_cli_report, render_stream4k60_tab_cards,
    request_stream4k60_system_uac, run_stream4k60_audit_and_bench, Stream4k60SuiteReport,
    Stream4k60Tier,
};
pub use crate::hyperwin_vlc_opt::vlc_opt_apply_auto_summary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VsrTargetOverride {
    AutoHyperSat,
    CinemaMaxQ,
    BalancedSweetSpot,
    BatteryIgpuSave,
}

impl Default for VsrTargetOverride {
    fn default() -> Self {
        Self::AutoHyperSat
    }
}

impl VsrTargetOverride {
    pub fn cycle_vsr_target(self) -> Self {
        match self {
            Self::AutoHyperSat => Self::CinemaMaxQ,
            Self::CinemaMaxQ => Self::BalancedSweetSpot,
            Self::BalancedSweetSpot => Self::BatteryIgpuSave,
            Self::BatteryIgpuSave => Self::AutoHyperSat,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AutoHyperSat => "AUTO (HYPERSAT)",
            Self::CinemaMaxQ => "FORCE CINEMA MAXQ (L4)",
            Self::BalancedSweetSpot => "FORCE SWEET SPOT (L2-3)",
            Self::BatteryIgpuSave => "FORCE BATTERY IGPU",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VsrPolicyMode {
    CinemaMaxQ,
    BalancedSweetSpot,
    GameAiYield,
    BatteryIgpuSave,
}

impl Default for VsrPolicyMode {
    fn default() -> Self {
        Self::BalancedSweetSpot
    }
}

impl VsrPolicyMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::CinemaMaxQ => "CINEMA MAXQ (RTX VSR L3-4)",
            Self::BalancedSweetSpot => "BALANCED SWEET SPOT (L2-3)",
            Self::GameAiYield => "GAME/AI CO-RESIDENT YIELD (L1-2)",
            Self::BatteryIgpuSave => "BATTERY IGPU QUICKSYNC SAVE",
        }
    }

    pub fn short_code(self) -> &'static str {
        match self {
            Self::CinemaMaxQ => "cinema_maxq",
            Self::BalancedSweetSpot => "balanced",
            Self::GameAiYield => "game_yield",
            Self::BatteryIgpuSave => "battery_igpu",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoContentClass {
    LowBitrateWeb,
    CleanCinema24p,
    LiveSports60p,
    GameCoResident,
    BatteryIdle,
}

impl Default for VideoContentClass {
    fn default() -> Self {
        Self::CleanCinema24p
    }
}

impl VideoContentClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::LowBitrateWeb => "LOW-BITRATE STREAM (WEB)",
            Self::CleanCinema24p => "CLEAN CINEMA 24P (MPV/VLC)",
            Self::LiveSports60p => "LIVE 60FPS STREAM",
            Self::GameCoResident => "GAME/AI CO-RESIDENT",
            Self::BatteryIdle => "BATTERY SAVER VIDEO",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct VideoEngineTelemetry {
    pub nvapi_dll_loaded: bool,
    pub nvapi_initialized: bool,
    pub nvapi_driver_ver: u32,
    pub nvapi_branch: String,
    pub ngx_core_installed: bool,
    pub ngx_core_path: String,
    pub nvcuvid_present: bool,
    pub driver_version: String,
    pub pstate: String,
    pub gr_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub video_clock_mhz: u32,
    pub power_draw_w: f32,
    pub gpu_util_pct: u32,
    pub decoder_util_pct: u32,
    pub encoder_util_pct: u32,
    pub temp_c: f32,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub av1_ext: bool,
    pub hevc_ext: bool,
    pub vp9_ext: bool,
    pub mpeg2_ext: bool,
}

#[derive(Clone, Debug)]
pub struct VsrParetoCandidate {
    pub name: String,
    pub vsr_level: u8,
    pub est_watts: f32,
    pub quality_score: u32,
    pub efficiency_score: u32,
    pub cadence_headroom_score: u32,
    pub pareto_optimal: bool,
    pub recommended: bool,
    pub swar_packed: u64,
}

#[derive(Clone, Debug)]
pub struct VideoAppRouteStatus {
    pub app_name: String,
    pub exe_path: String,
    pub installed: bool,
    pub running: bool,
    pub gpu_mode: GpuPrefMode,
    pub rtx_vsr_ready: bool,
}

#[derive(Clone, Debug, Default)]
pub struct RtxVsrReport {
    pub engine: VideoEngineTelemetry,
    pub policy_mode: VsrPolicyMode,
    pub hypersat_sat: bool,
    pub policy_reason: String,
    pub content_class: VideoContentClass,
    pub recommended_vsr_level: u8,
    pub c2_smooth_headroom: f32,
    pub s3_similarity: f32,
    pub baltrit_conflicts: u32,
    pub idle_p0_leak: bool,
    pub idle_p0_suspects: Vec<String>,
    pub sw_decode_fallback: bool,
    pub cadence_24p_exact: bool,
    pub cadence_mult: u32,
    pub stream_bitrate_risk: bool,
    pub pareto_candidates: Vec<VsrParetoCandidate>,
    pub app_routes: Vec<VideoAppRouteStatus>,
    pub mpv_export_dir: String,
    pub action_summary: String,
}

#[cfg(windows)]
mod win32_vsr {
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const HKEY_LOCAL_MACHINE: *mut c_void = 0x8000_0002usize as *mut c_void;
    const KEY_READ: u32 = 0x20019;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        fn FreeLibrary(hLibModule: isize) -> i32;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hKey: *mut c_void,
            lpSubKey: *const u16,
            ulOptions: u32,
            samDesired: u32,
            phkResult: *mut *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            hKey: *mut c_void,
            lpValueName: *const u16,
            lpReserved: *mut u32,
            lpType: *mut u32,
            lpData: *mut u8,
            lpcbData: *mut u32,
        ) -> i32;
        fn RegCloseKey(hKey: *mut c_void) -> i32;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub fn read_hklm_dword(subkey: &str, name: &str) -> Option<u32> {
        let sk = to_wide(subkey);
        let vn = to_wide(name);
        let mut hk: *mut c_void = std::ptr::null_mut();
        // SAFETY: Null-terminated UTF-16 key string and valid stack handle pointer.
        let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, sk.as_ptr(), 0, KEY_READ, &mut hk) };
        if rc != 0 || hk.is_null() {
            return None;
        }
        let mut val = 0u32;
        let mut sz = std::mem::size_of::<u32>() as u32;
        let mut ty = 0u32;
        // SAFETY: Open registry handle and stack-allocated 4-byte output buffer.
        let rc2 = unsafe {
            RegQueryValueExW(
                hk,
                vn.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                (&mut val as *mut u32) as *mut u8,
                &mut sz,
            )
        };
        // SAFETY: Closes open HKLM handle acquired above.
        unsafe {
            RegCloseKey(hk);
        }
        if rc2 == 0 {
            Some(val)
        } else {
            None
        }
    }

    pub fn read_hklm_sz(subkey: &str, name: &str) -> Option<String> {
        let sk = to_wide(subkey);
        let vn = to_wide(name);
        let mut hk: *mut c_void = std::ptr::null_mut();
        // SAFETY: Null-terminated UTF-16 key string and valid stack handle pointer.
        let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, sk.as_ptr(), 0, KEY_READ, &mut hk) };
        if rc != 0 || hk.is_null() {
            return None;
        }
        let mut buf = [0u16; 512];
        let mut sz = (buf.len() * 2) as u32;
        let mut ty = 0u32;
        // SAFETY: Open registry handle and 1024-byte stack buffer for UTF-16 string.
        let rc2 = unsafe {
            RegQueryValueExW(
                hk,
                vn.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                buf.as_mut_ptr() as *mut u8,
                &mut sz,
            )
        };
        // SAFETY: Closes open HKLM handle acquired above.
        unsafe {
            RegCloseKey(hk);
        }
        if rc2 != 0 || sz < 2 {
            return None;
        }
        let u16_len = (sz as usize / 2).min(buf.len());
        let nul = buf[..u16_len].iter().position(|&c| c == 0).unwrap_or(u16_len);
        Some(String::from_utf16_lossy(&buf[..nul]))
    }

    pub fn probe_nvapi64() -> (bool, bool, u32, String) {
        // SAFETY: Standard Win32 dynamic load of system `nvapi64.dll` with matching `FreeLibrary`.
        let hmod = unsafe { LoadLibraryA(b"nvapi64.dll\0".as_ptr()) };
        if hmod == 0 {
            return (false, false, 0, String::new());
        }
        // SAFETY: `nvapi_QueryInterface\0` is null-terminated ASCII exported by `nvapi64.dll`.
        let qi_ptr = unsafe { GetProcAddress(hmod, b"nvapi_QueryInterface\0".as_ptr()) };
        if qi_ptr.is_null() {
            // SAFETY: Releases module handle loaded above.
            unsafe {
                FreeLibrary(hmod);
            }
            return (true, false, 0, String::new());
        }
        // SAFETY: `nvapi_QueryInterface` follows the C `u32 -> *const c_void` ABI on 64-bit Windows.
        let qi: unsafe extern "C" fn(u32) -> *const c_void = unsafe { std::mem::transmute(qi_ptr) };
        // SAFETY: NVAPI documented interface ID `0x0150E828` (`NvAPI_Initialize`).
        let init_ptr = unsafe { qi(0x0150_E828) };
        if init_ptr.is_null() {
            // SAFETY: Releases module handle loaded above.
            unsafe {
                FreeLibrary(hmod);
            }
            return (true, false, 0, String::new());
        }
        // SAFETY: Valid `NvAPI_Initialize` function pointer (`fn() -> i32`).
        let init_fn: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(init_ptr) };
        // SAFETY: Initializes NVAPI session inside our process.
        let init_rc = unsafe { init_fn() };
        if init_rc != 0 {
            // SAFETY: Releases module handle loaded above.
            unsafe {
                FreeLibrary(hmod);
            }
            return (true, false, 0, String::new());
        }

        let mut drv_ver = 0u32;
        let mut branch_str = String::new();
        // SAFETY: NVAPI documented ID `0x2926AAAD` (`NvAPI_SYS_GetDriverAndBranchVersion`).
        let ver_ptr = unsafe { qi(0x2926_AAAD) };
        if !ver_ptr.is_null() {
            // SAFETY: `NvAPI_SYS_GetDriverAndBranchVersion(*mut u32, *mut u8) -> i32`.
            let ver_fn: unsafe extern "C" fn(*mut u32, *mut u8) -> i32 = unsafe { std::mem::transmute(ver_ptr) };
            let mut branch_buf = [0u8; 64];
            // SAFETY: Valid pointers to stack `drv_ver` and 64-byte `NvAPI_ShortString` buffer.
            let ver_rc = unsafe { ver_fn(&mut drv_ver, branch_buf.as_mut_ptr()) };
            if ver_rc == 0 {
                let nul = branch_buf.iter().position(|&b| b == 0).unwrap_or(branch_buf.len());
                branch_str = String::from_utf8_lossy(&branch_buf[..nul]).into_owned();
            }
        }

        // SAFETY: NVAPI documented ID `0xD22BDD7E` (`NvAPI_Unload`).
        let unload_ptr = unsafe { qi(0xD22B_DD7E) };
        if !unload_ptr.is_null() {
            // SAFETY: Valid `NvAPI_Unload` function pointer (`fn() -> i32`).
            let unload_fn: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(unload_ptr) };
            // SAFETY: Unloads NVAPI session cleanly before `FreeLibrary`.
            unsafe {
                unload_fn();
            }
        }
        // SAFETY: Releases `nvapi64.dll` module handle.
        unsafe {
            FreeLibrary(hmod);
        }
        (true, true, drv_ver, branch_str)
    }

    pub fn probe_store_video_extensions() -> (bool, bool, bool, bool) {
        let Ok(out) = Command::new("reg")
            .args([
                "query",
                r"HKCU\Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages",
                "/f",
                "VideoExtension",
                "/k",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        else {
            return (false, false, false, false);
        };
        let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        (
            text.contains("av1videoextension"),
            text.contains("hevcvideoextension"),
            text.contains("vp9videoextension"),
            text.contains("mpeg2videoextension"),
        )
    }

    pub fn query_nvidia_video_smi_csv() -> Option<String> {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=driver_version,pstate,clocks.gr,clocks.mem,clocks.video,power.draw,utilization.gpu,utilization.decoder,utilization.encoder,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

pub fn parse_rtx_video_smi_csv(csv: &str, out: &mut VideoEngineTelemetry) -> bool {
    let Some(line) = csv.lines().find(|l| l.contains(',')) else {
        return false;
    };
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    if cols.len() < 12 {
        return false;
    }
    out.driver_version = cols[0].to_string();
    out.pstate = cols[1].to_string();
    out.gr_clock_mhz = cols[2].parse::<u32>().unwrap_or(0);
    out.mem_clock_mhz = cols[3].parse::<u32>().unwrap_or(0);
    out.video_clock_mhz = cols[4].parse::<u32>().unwrap_or(0);
    out.power_draw_w = cols[5].parse::<f32>().unwrap_or(0.0);
    out.gpu_util_pct = cols[6].parse::<u32>().unwrap_or(0);
    out.decoder_util_pct = cols[7].parse::<u32>().unwrap_or(0);
    out.encoder_util_pct = cols[8].parse::<u32>().unwrap_or(0);
    out.temp_c = cols[9].parse::<f32>().unwrap_or(0.0);
    out.vram_used_mb = cols[10].parse::<u64>().unwrap_or(0);
    out.vram_total_mb = cols[11].parse::<u64>().unwrap_or(0);
    true
}

pub fn probe_rtx_video_engine() -> VideoEngineTelemetry {
    let mut eng = VideoEngineTelemetry::default();
    #[cfg(windows)]
    {
        let (loaded, inited, drv_ver, branch) = win32_vsr::probe_nvapi64();
        eng.nvapi_dll_loaded = loaded;
        eng.nvapi_initialized = inited;
        eng.nvapi_driver_ver = drv_ver;
        eng.nvapi_branch = branch;

        let ngx_inst = win32_vsr::read_hklm_dword(
            r"SOFTWARE\NVIDIA Corporation\Global\NGXCore",
            "Installed",
        )
        .unwrap_or(0)
            == 1;
        let ngx_path = win32_vsr::read_hklm_sz(
            r"SOFTWARE\NVIDIA Corporation\Global\NGXCore",
            "FullPath",
        )
        .unwrap_or_default();
        let ngx_dll_ok = !ngx_path.is_empty()
            && (Path::new(&ngx_path).join("nvngx.dll").is_file()
                || Path::new(&ngx_path).join("_nvngx.dll").is_file());
        eng.ngx_core_installed = ngx_inst && ngx_dll_ok;
        eng.ngx_core_path = ngx_path;
        eng.nvcuvid_present = Path::new(r"C:\Windows\System32\nvcuvid.dll").is_file();

        let (av1, hevc, vp9, mpeg2) = win32_vsr::probe_store_video_extensions();
        eng.av1_ext = av1;
        eng.hevc_ext = hevc;
        eng.vp9_ext = vp9;
        eng.mpeg2_ext = mpeg2;

        if let Some(csv) = win32_vsr::query_nvidia_video_smi_csv() {
            let _ = parse_rtx_video_smi_csv(&csv, &mut eng);
        }
    }
    eng
}

/// Pillar 1: `HyperSAT` formal policy solver for RTX VSR vs Gaming / Local AI / Battery.
pub fn solve_vsr_hypersat_policy(
    on_ac: bool,
    game_active: bool,
    local_ai_active: bool,
    vram_free_mb: u64,
    temp_c: f32,
    override_mode: VsrTargetOverride,
) -> (VsrPolicyMode, bool, String) {
    let vram_ok = vram_free_mb >= 1500;
    let temp_ok = temp_c < 80.0;
    // DIMACS vars: 1=AC, 2=Game, 3=LocalAI, 4=VramOK, 5=TempOK, 6=AllowHighVSR(L3-4), 7=YieldReq
    let mut cnf = String::from("p cnf 7 10\n");
    cnf.push_str(if on_ac { "1 0\n" } else { "-1 0\n" });
    cnf.push_str(if game_active { "2 0\n" } else { "-2 0\n" });
    cnf.push_str(if local_ai_active { "3 0\n" } else { "-3 0\n" });
    cnf.push_str(if vram_ok { "4 0\n" } else { "-4 0\n" });
    cnf.push_str(if temp_ok { "5 0\n" } else { "-5 0\n" });
    // Safety constraints: high VSR requires AC, no game, no AI contention, >=1.5GB free VRAM, <80C.
    cnf.push_str("1 -6 0\n-2 -6 0\n-3 -6 0\n4 -6 0\n5 -6 0\n");

    let want_high = match override_mode {
        VsrTargetOverride::CinemaMaxQ => true,
        VsrTargetOverride::AutoHyperSat => on_ac && !game_active && !local_ai_active && vram_ok && temp_ok,
        VsrTargetOverride::BalancedSweetSpot | VsrTargetOverride::BatteryIgpuSave => false,
    };
    let mut query_cnf = cnf;
    query_cnf.push_str(if want_high { "6 0\n" } else { "-6 0\n" });
    let sat = solve_text(&query_cnf, "cdcl", false);
    let sat_ok = sat.ok && sat.verdict == "SAT";

    let policy = match override_mode {
        VsrTargetOverride::BatteryIgpuSave => VsrPolicyMode::BatteryIgpuSave,
        VsrTargetOverride::BalancedSweetSpot => {
            if !on_ac {
                VsrPolicyMode::BatteryIgpuSave
            } else if game_active || local_ai_active || !vram_ok {
                VsrPolicyMode::GameAiYield
            } else {
                VsrPolicyMode::BalancedSweetSpot
            }
        }
        VsrTargetOverride::CinemaMaxQ => {
            if sat_ok {
                VsrPolicyMode::CinemaMaxQ
            } else if !on_ac {
                VsrPolicyMode::BatteryIgpuSave
            } else {
                VsrPolicyMode::GameAiYield
            }
        }
        VsrTargetOverride::AutoHyperSat => {
            if !on_ac {
                VsrPolicyMode::BatteryIgpuSave
            } else if game_active || local_ai_active || !vram_ok || !temp_ok {
                VsrPolicyMode::GameAiYield
            } else {
                VsrPolicyMode::BalancedSweetSpot
            }
        }
    };

    let reason = if !sat_ok {
        format!(
            "UNSAT guard: down-tiered from MaxQ (AC={}, Game={}, AI={}, FreeVRAM={}MB, Temp={:.0}C)",
            on_ac, game_active, local_ai_active, vram_free_mb, temp_c
        )
    } else {
        match policy {
            VsrPolicyMode::CinemaMaxQ => "SAT: AC cinema headroom verified for RTX VSR L3-L4".to_string(),
            VsrPolicyMode::BalancedSweetSpot => "SAT: Optimal perf/watt sweet spot on AC (RTX VSR L2-L3)".to_string(),
            VsrPolicyMode::GameAiYield => "SAT: Yielding Tensor/VRAM to Game or Inkling AI (VSR L1-L2 cap)".to_string(),
            VsrPolicyMode::BatteryIgpuSave => "SAT: Battery mode avoids dGPU P0 wake -> Intel QuickSync iGPU".to_string(),
        }
    };
    (policy, sat_ok, reason)
}

/// Pillar 2: `SWAR21` multi-objective upscaler Pareto ranking across quality, efficiency, cadence/headroom.
pub fn rank_vsr_pareto_candidates(
    content: VideoContentClass,
    policy: VsrPolicyMode,
    on_ac: bool,
    display_hz: u32,
    vram_free_mb: u64,
) -> (Vec<VsrParetoCandidate>, u8) {
    let cadence_exact = display_hz >= 24 && display_hz.is_multiple_of(24);
    let specs: [(&str, u8, f32, f32, f32); 6] = [
        ("RTX VSR L4 + HDR", 4, 28.0, 0.98, 0.45),
        ("RTX VSR L3 Cinema", 3, 21.0, 0.90, 0.65),
        ("RTX VSR L2 SweetSpot", 2, 14.0, 0.80, 0.80),
        ("RTX VSR L1 Low-Power", 1, 9.5, 0.62, 0.90),
        ("Intel iGPU QuickSync", 0, 4.0, 0.42, 1.00),
        ("MPV d3d11vpp + HF-Shader", 3, 19.0, 0.94, 0.72),
    ];

    let max_allowed = match policy {
        VsrPolicyMode::CinemaMaxQ => 4u8,
        VsrPolicyMode::BalancedSweetSpot => 3u8,
        VsrPolicyMode::GameAiYield => 2u8,
        VsrPolicyMode::BatteryIgpuSave => 0u8,
    };

    let vram_norm = ((vram_free_mb as f32) / 4500.0).clamp(0.15, 1.0);
    let cadence_bonus = if cadence_exact { 0.14 } else { 0.0 };

    let mut packed = Vec::with_capacity(specs.len());
    let mut rows = Vec::with_capacity(specs.len());
    for (name, lvl, watts, base_q, base_hr) in specs {
        let content_adj: f32 = match (content, lvl) {
            (VideoContentClass::LowBitrateWeb, 4) => 0.06,
            (VideoContentClass::LowBitrateWeb, 3) => 0.02,
            (VideoContentClass::CleanCinema24p, 4) => -0.10, // L4 can over-smooth film grain
            (VideoContentClass::CleanCinema24p, 3) => 0.06,
            (VideoContentClass::LiveSports60p, 2) => 0.07,
            (VideoContentClass::GameCoResident, l) if l >= 3 => -0.35,
            (VideoContentClass::BatteryIdle, l) if l >= 1 => -0.45,
            _ => 0.0,
        };
        let tier_cap_pen = if lvl > max_allowed { -0.45 } else { 0.0 };
        let q = (base_q + content_adj + tier_cap_pen).clamp(0.05, 1.0);
        let eff = if on_ac {
            (1.0 - watts / 34.0).clamp(0.05, 1.0)
        } else {
            (1.0 - watts / 14.0).clamp(0.02, 1.0)
        };
        let hr = (base_hr * vram_norm + if lvl >= 2 { cadence_bonus } else { cadence_bonus * 0.5 })
            .clamp(0.05, 1.0);
        packed.push(swar21_pack_objectives(q as f64, eff as f64, hr as f64));
        rows.push(VsrParetoCandidate {
            name: name.to_string(),
            vsr_level: lvl,
            est_watts: watts,
            quality_score: (q * 100.0).round() as u32,
            efficiency_score: (eff * 100.0).round() as u32,
            cadence_headroom_score: (hr * 100.0).round() as u32,
            pareto_optimal: false,
            recommended: false,
            swar_packed: 0,
        });
    }

    let nondom = swar21_pareto_nondominated(&packed);
    let mut best_idx = 0usize;
    let mut best_util = -1.0f32;
    for (i, r) in rows.iter_mut().enumerate() {
        r.pareto_optimal = nondom.get(i).copied().unwrap_or(false);
        r.swar_packed = packed[i];
        let allowed_bonus = if r.vsr_level <= max_allowed { 25.0 } else { -40.0 };
        let pareto_bonus = if r.pareto_optimal { 8.0 } else { 0.0 };
        let util = (r.quality_score as f32) * 0.45
            + (r.efficiency_score as f32) * if on_ac { 0.25 } else { 0.55 }
            + (r.cadence_headroom_score as f32) * 0.30
            + allowed_bonus
            + pareto_bonus;
        if util > best_util {
            best_util = util;
            best_idx = i;
        }
    }
    if let Some(best) = rows.get_mut(best_idx) {
        best.recommended = true;
    }
    let rec_lvl = rows.get(best_idx).map(|r| r.vsr_level).unwrap_or(2);
    (rows, rec_lvl)
}

/// Pillar 3: Hyper-Focal `C^2` smooth hysteresis + thermal slope governor.
#[derive(Clone, Debug)]
pub struct VsrThermalHysteresis {
    last_level: u8,
    last_score: f32,
}

impl Default for VsrThermalHysteresis {
    fn default() -> Self {
        Self::new()
    }
}

impl VsrThermalHysteresis {
    pub fn new() -> Self {
        Self {
            last_level: 2,
            last_score: 0.72,
        }
    }

    pub fn update(
        &mut self,
        temp_c: f32,
        temp_slope_10s: f32,
        vram_free_mb: u64,
        power_draw_w: f32,
        target_level: u8,
        policy: VsrPolicyMode,
    ) -> (u8, f32) {
        let cap = match policy {
            VsrPolicyMode::CinemaMaxQ => 4,
            VsrPolicyMode::BalancedSweetSpot => 3,
            VsrPolicyMode::GameAiYield => 2,
            VsrPolicyMode::BatteryIgpuSave => 0,
        };
        let eff_temp = temp_c + temp_slope_10s.max(0.0) * 1.5;
        let thermal_margin = ((85.0 - eff_temp) / 35.0).clamp(0.0, 1.0);
        let vram_headroom = ((vram_free_mb as f32) / 3600.0).clamp(0.0, 1.0);
        let power_slack = ((50.0 - power_draw_w.max(0.0)) / 42.0).clamp(0.0, 1.0);
        let smooth = hf_smooth_route_score(thermal_margin, vram_headroom, power_slack, 1.0);

        let thermal_lvl = if smooth >= 0.76 {
            4
        } else if smooth >= 0.56 {
            3
        } else if smooth >= 0.36 {
            2
        } else {
            1
        };
        let desired = target_level.min(cap).min(if cap == 0 { 0 } else { thermal_lvl });
        if cap == 0 {
            self.last_level = 0;
            self.last_score = smooth;
            return (0, smooth);
        }
        // Apply +/-0.08 C^2 hysteresis deadband around previous score unless policy ceiling forced a drop.
        let out_lvl = if self.last_level > cap {
            cap
        } else if (smooth - self.last_score).abs() < 0.08 && self.last_level > 0 {
            self.last_level.min(cap)
        } else {
            self.last_score = smooth;
            desired
        };
        self.last_level = out_lvl;
        (out_lvl, smooth)
    }
}

/// Pillar 4: `BalTrit64` + 4D Glome `S^3` Video Pipeline Drift Watchdog.
#[derive(Clone, Debug)]
pub struct VideoPipelineWatchdog {
    baseline_s3: Option<[f32; 4]>,
    baseline_trit: Option<BalTrit64>,
}

impl Default for VideoPipelineWatchdog {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoPipelineWatchdog {
    pub fn new() -> Self {
        Self {
            baseline_s3: None,
            baseline_trit: None,
        }
    }

    pub fn observe_video_pipeline(
        &mut self,
        eng: &VideoEngineTelemetry,
        procs: &[ProcessSnapshot],
        gpu_prefs: &[GpuPrefEntry],
        wifi: &WifiNetTelemetry,
        display_hz: u32,
    ) -> (f32, u32, bool, Vec<String>, bool, bool, u32, bool) {
        let feat = [
            (eng.decoder_util_pct as f32) / 100.0,
            (eng.gpu_util_pct as f32) / 100.0,
            (eng.video_clock_mhz as f32) / 2200.0,
            (eng.mem_clock_mhz as f32) / 9000.0,
            (eng.power_draw_w / 60.0).clamp(0.0, 1.0),
            (eng.temp_c / 90.0).clamp(0.0, 1.0),
            (wifi.gateway_jitter_ms as f32 / 30.0).clamp(0.0, 1.0),
            (eng.encoder_util_pct as f32) / 100.0,
        ];
        let lift = hf_glome_s3_lift_4x(&[
            [feat[0], feat[1], feat[2]],
            [feat[3], feat[4], feat[5]],
            [feat[6], feat[7], feat[0]],
            [feat[2], feat[4], feat[6]],
        ], 1.15);
        let cur_s3 = lift[0];
        let cur_trit = BalTrit64::from_f32_deadzone(&feat, 0.14);

        let base_s3 = *self.baseline_s3.get_or_insert(cur_s3);
        let base_trit = *self.baseline_trit.get_or_insert(cur_trit);
        let s3_sim = hf_glome_geodesic_sim(base_s3, cur_s3);
        let conflicts = base_trit.sign_conflict_mask(cur_trit).count_ones();

        // Idle P0 leak check: P0 high clocks while GPU=0-2% and Decoder=0%.
        let idle_p0_leak = eng.pstate.eq_ignore_ascii_case("P0")
            && eng.gpu_util_pct <= 2
            && eng.decoder_util_pct == 0
            && eng.mem_clock_mhz >= 4000;
        let mut suspects = Vec::new();
        if idle_p0_leak {
            for pref in gpu_prefs {
                if pref.mode == GpuPrefMode::HighPerfDgpu {
                    let exe_low = Path::new(&pref.exe_path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if procs.iter().any(|p| p.name.eq_ignore_ascii_case(&exe_low)) && !exe_low.is_empty() {
                        suspects.push(exe_low);
                    }
                }
            }
            if suspects.is_empty() {
                suspects.push("background_dx_handle".to_string());
            }
        }

        // Software decode fallback check: active browser/video player high RAM + 0% NVDEC while video clock <= 500 MHz.
        let heavy_media_proc = procs.iter().any(|p| {
            matches!(p.class, ProcessClass::BrowserActive | ProcessClass::BrowserBackground | ProcessClass::GameOrIde)
                && (is_video_app_name(&p.name) && p.ram_mb >= 350 && p.is_foreground)
        });
        let sw_decode_fallback = heavy_media_proc && eng.decoder_util_pct == 0 && eng.video_clock_mhz <= 500;

        let cadence_exact = display_hz >= 24 && display_hz.is_multiple_of(24);
        let cadence_mult = if cadence_exact { display_hz / 24 } else { 0 };
        let stream_bitrate_risk = wifi.bufferbloat_detected || wifi.gateway_jitter_ms > 12.0;

        (s3_sim, conflicts, idle_p0_leak, suspects, sw_decode_fallback, cadence_exact, cadence_mult, stream_bitrate_risk)
    }
}

fn is_video_app_name(name: &str) -> bool {
    let lo = name.to_ascii_lowercase();
    lo.contains("chrome")
        || lo.contains("msedge")
        || lo.contains("firefox")
        || lo.contains("vlc")
        || lo.contains("mpv")
        || lo.contains("mpc-hc")
        || lo.contains("potplayer")
}

pub fn classify_active_video_content(
    on_ac: bool,
    game_active: bool,
    local_ai_active: bool,
    procs: &[ProcessSnapshot],
) -> VideoContentClass {
    if !on_ac {
        return VideoContentClass::BatteryIdle;
    }
    if game_active || local_ai_active {
        return VideoContentClass::GameCoResident;
    }
    let fg_name = procs
        .iter()
        .find(|p| p.is_foreground)
        .map(|p| p.name.to_ascii_lowercase())
        .unwrap_or_default();
    let sig_fg = baltrit64_text_signature(&fg_name);
    let sig_cinema = baltrit64_text_signature("mpv.exe vlc.exe mpc-hc64.exe potplayer");
    let sig_live = baltrit64_text_signature("twitch obs stream 60fps");
    if fg_name.contains("mpv") || fg_name.contains("vlc") || fg_name.contains("mpc-hc") || sig_fg.cosine_f32(sig_cinema) > 0.35 {
        VideoContentClass::CleanCinema24p
    } else if fg_name.contains("twitch") || sig_fg.cosine_f32(sig_live) > 0.35 {
        VideoContentClass::LiveSports60p
    } else if fg_name.contains("chrome") || fg_name.contains("msedge") || fg_name.contains("firefox") {
        VideoContentClass::LowBitrateWeb
    } else {
        VideoContentClass::CleanCinema24p
    }
}

pub fn inspect_video_app_routes(
    procs: &[ProcessSnapshot],
    gpu_prefs: &[GpuPrefEntry],
) -> Vec<VideoAppRouteStatus> {
    let candidates: [(&str, &[&str]); 6] = [
        ("Microsoft Edge", &[r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]),
        ("Google Chrome", &[r"C:\Program Files\Google\Chrome\Application\chrome.exe"]),
        ("VLC Player", &[r"C:\Program Files\VideoLAN\VLC\vlc.exe", r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"]),
        ("MPC-HC x64", &[r"C:\Program Files\MPC-HC\mpc-hc64.exe"]),
        ("MPV Player", &[r"C:\Program Files\mpv\mpv.exe"]),
        ("Firefox", &[r"C:\Program Files\Mozilla Firefox\firefox.exe"]),
    ];
    let mut out = Vec::with_capacity(candidates.len());
    for (app_name, paths) in candidates {
        let mut exe_path = paths
            .iter()
            .find(|p| Path::new(p).is_file())
            .map(|p| (*p).to_string())
            .unwrap_or_else(|| paths[0].to_string());
        let file_name = Path::new(&exe_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let running = procs.iter().any(|p| p.name.eq_ignore_ascii_case(&file_name));
        if let Some(p_live) = procs.iter().find(|p| p.name.eq_ignore_ascii_case(&file_name) && !p.exe_path.is_empty()) {
            exe_path = p_live.exe_path.clone();
        }
        let installed = Path::new(&exe_path).is_file() || running;
        let gpu_mode = gpu_prefs
            .iter()
            .find(|g| g.exe_path.eq_ignore_ascii_case(&exe_path) || g.exe_path.to_ascii_lowercase().ends_with(&file_name))
            .map(|g| g.mode)
            .unwrap_or(GpuPrefMode::SystemDefault);
        out.push(VideoAppRouteStatus {
            app_name: app_name.to_string(),
            exe_path,
            installed,
            running,
            gpu_mode,
            rtx_vsr_ready: gpu_mode == GpuPrefMode::HighPerfDgpu,
        });
    }
    out
}

pub fn apply_dual_browser_vsr_split(live_paths: &[String]) -> String {
    let mut dgpu_ok = 0usize;
    let mut igpu_ok = 0usize;
    let video_dgpu = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\VideoLAN\VLC\vlc.exe",
        r"C:\Program Files\MPC-HC\mpc-hc64.exe",
        r"C:\Program Files\mpv\mpv.exe",
    ];
    for p in video_dgpu {
        if Path::new(p).is_file() && set_user_gpu_preference(p, GpuPrefMode::HighPerfDgpu).is_ok() {
            dgpu_ok += 1;
        }
    }
    let chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe";
    if Path::new(chrome).is_file() && set_user_gpu_preference(chrome, GpuPrefMode::PowerSavingIgpu).is_ok() {
        igpu_ok += 1;
    }
    for lp in live_paths {
        let lo = lp.to_ascii_lowercase();
        if lo.ends_with("mpv.exe") || lo.ends_with("vlc.exe") || lo.ends_with("mpc-hc64.exe") {
            if set_user_gpu_preference(lp, GpuPrefMode::HighPerfDgpu).is_ok() {
                dgpu_ok += 1;
            }
        }
    }
    format!(
        "Dual-Browser Split applied: {} RTX VSR app(s) on RTX 4050 (Edge/Players), {} on Intel iGPU (Chrome)",
        dgpu_ok, igpu_ok
    )
}

pub fn apply_pin_video_apps_to_rtx(live_paths: &[String]) -> String {
    let mut ok_cnt = 0usize;
    let mut candidates = vec![
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe".to_string(),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe".to_string(),
        r"C:\Program Files\VideoLAN\VLC\vlc.exe".to_string(),
        r"C:\Program Files\MPC-HC\mpc-hc64.exe".to_string(),
        r"C:\Program Files\mpv\mpv.exe".to_string(),
    ];
    for lp in live_paths {
        if is_video_app_name(lp) && !candidates.iter().any(|c| c.eq_ignore_ascii_case(lp)) {
            candidates.push(lp.clone());
        }
    }
    for p in candidates {
        if Path::new(&p).is_file() && set_user_gpu_preference(&p, GpuPrefMode::HighPerfDgpu).is_ok() {
            ok_cnt += 1;
        }
    }
    format!("Pinned {} video player/browser executable(s) to RTX 4050 for RTX VSR", ok_cnt)
}

pub fn default_mpv_vsr_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("HyperWinGovernor").join("mpv_rtx_vsr")
    } else {
        PathBuf::from("mpv_rtx_vsr")
    }
}

pub fn export_optimal_mpv_vsr_bundle(display_hz: u32) -> Result<String, String> {
    export_optimal_mpv_vsr_bundle_to_dir(&default_mpv_vsr_dir(), display_hz)
}

pub fn export_optimal_mpv_vsr_bundle_to_dir(dir: &Path, display_hz: u32) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {}", dir.display(), e))?;
    let sync_mode = if display_hz >= 24 && display_hz.is_multiple_of(24) {
        "display-resample"
    } else {
        "audio"
    };
    let mpv_conf = format!(
        "# HyperWin Governor 2.3 Optimal RTX VSR + 144Hz Cinema Config\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         d3d11-flip=yes\n\
         d3d11-sync-interval=1\n\
         hwdec=d3d11va\n\
         vf=d3d11vpp=scale=2:scaling-mode=nvidia:nvidia-true-hdr\n\
         video-sync={}\n\
         video-sync-max-audio-change=0.125\n\
         autosync=30\n\
         interpolation=no\n\
         deband=yes\n\
         deband-iterations=2\n\
         deband-threshold=35\n\
         deband-range=16\n\
         dither-depth=auto\n\
         glsl-shaders=\"~~/hyperfocal_asinh_deband.glsl\"\n\
         # Display Hz detected: {}Hz (exact 24p mult={})\n",
        sync_mode,
        display_hz,
        display_hz / 24
    );
    let shader = r#"//!HOOK MAIN
//!BIND HOOKED
//!DESC HyperWin 2.3 Hyper-Focal asinh Perceptual Micro-Contrast + Band Guard

vec4 hook() {
    vec2 px = HOOKED_pt;
    vec3 c  = HOOKED_texOff(vec2(0.0, 0.0)).rgb;
    vec3 n  = HOOKED_texOff(vec2(0.0, -px.y)).rgb;
    vec3 s  = HOOKED_texOff(vec2(0.0,  px.y)).rgb;
    vec3 e  = HOOKED_texOff(vec2( px.x, 0.0)).rgb;
    vec3 w  = HOOKED_texOff(vec2(-px.x, 0.0)).rgb;

    vec3 avg = 0.25 * (n + s + e + w);
    vec3 hp  = c - avg;
    // Hyper-Focal arcsinh (asinh) compression prevents halo ringing on sharp anime/UI edges
    // while lifting subtle texture detail in film grain without blowing highlights.
    vec3 comp_hp = asinh(hp * 14.0) / 14.0;
    float edge_mag = length(n - s) + length(e - w);
    float gain = clamp(0.18 * (1.0 - smoothstep(0.18, 0.55, edge_mag)), 0.0, 0.18);
    vec3 res = clamp(c + comp_hp * gain, 0.0, 1.0);
    return vec4(res, HOOKED_tex(HOOKED_pos).a);
}
"#;
    let readme = format!(
        "HYPERWIN GOVERNOR 2.3 — RTX VSR + HYPER-FOCAL VIDEO BUNDLE\r\n\
         =========================================================\r\n\
         Copy mpv.conf and hyperfocal_asinh_deband.glsl into %APPDATA%\\mpv\\.\r\n\
         Requires mpv with vo=gpu-next + d3d11vpp on RTX 4050 (GpuPreference=2).\r\n\
         Detected Panel Refresh: {} Hz.\r\n",
        display_hz
    );

    fs::write(dir.join("mpv.conf"), mpv_conf.as_bytes()).map_err(|e| format!("write mpv.conf: {}", e))?;
    fs::write(dir.join("hyperfocal_asinh_deband.glsl"), shader.as_bytes())
        .map_err(|e| format!("write glsl shader: {}", e))?;
    fs::write(dir.join("README_RTX_VSR.txt"), readme.as_bytes())
        .map_err(|e| format!("write README_RTX_VSR.txt: {}", e))?;
    Ok(format!("Exported RTX VSR mpv.conf + Hyper-Focal shader to {}", dir.display()))
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_rtx_vsr_report(
    engine: VideoEngineTelemetry,
    on_ac: bool,
    game_active: bool,
    local_ai_active: bool,
    vram_free_mb: u64,
    temp_c: f32,
    temp_slope_10s: f32,
    display_hz: u32,
    procs: &[ProcessSnapshot],
    gpu_prefs: &[GpuPrefEntry],
    wifi: &WifiNetTelemetry,
    override_mode: VsrTargetOverride,
    watchdog: &mut VideoPipelineWatchdog,
    hysteresis: &mut VsrThermalHysteresis,
) -> RtxVsrReport {
    let eff_temp = if engine.temp_c > 0.0 { engine.temp_c } else { temp_c };
    let (policy_mode, hypersat_sat, policy_reason) = solve_vsr_hypersat_policy(
        on_ac,
        game_active,
        local_ai_active,
        vram_free_mb,
        eff_temp,
        override_mode,
    );
    let content_class = classify_active_video_content(on_ac, game_active, local_ai_active, procs);
    let (pareto_candidates, raw_lvl) =
        rank_vsr_pareto_candidates(content_class, policy_mode, on_ac, display_hz, vram_free_mb);
    let (recommended_vsr_level, c2_smooth_headroom) = hysteresis.update(
        eff_temp,
        temp_slope_10s,
        vram_free_mb,
        engine.power_draw_w,
        raw_lvl,
        policy_mode,
    );
    let (
        s3_similarity,
        baltrit_conflicts,
        idle_p0_leak,
        idle_p0_suspects,
        sw_decode_fallback,
        cadence_24p_exact,
        cadence_mult,
        stream_bitrate_risk,
    ) = watchdog.observe_video_pipeline(&engine, procs, gpu_prefs, wifi, display_hz);

    let app_routes = inspect_video_app_routes(procs, gpu_prefs);
    let export_dir = default_mpv_vsr_dir();
    let exported = export_dir.join("mpv.conf").is_file();
    let action_summary = if idle_p0_leak {
        format!(
            "IDLE-P0 WAKE LEAK ({})! Run Dual-Browser Split to drop iGPU apps off RTX 4050",
            idle_p0_suspects.join(",")
        )
    } else if !exported {
        "Click [DUAL-BROWSER SPLIT] for Optimus VSR+VRAM balance & [EXPORT MPV VSR BUNDLE]".to_string()
    } else {
        format!(
            "RTX VSR optimal (L{} | S3={:.3} | 24p x{})",
            recommended_vsr_level, s3_similarity, cadence_mult
        )
    };

    RtxVsrReport {
        engine,
        policy_mode,
        hypersat_sat,
        policy_reason,
        content_class,
        recommended_vsr_level,
        c2_smooth_headroom,
        s3_similarity,
        baltrit_conflicts,
        idle_p0_leak,
        idle_p0_suspects,
        sw_decode_fallback,
        cadence_24p_exact,
        cadence_mult,
        stream_bitrate_risk,
        pareto_candidates,
        app_routes,
        mpv_export_dir: export_dir.to_string_lossy().into_owned(),
        action_summary,
    }
}

pub fn format_rtx_vsr_cli_report(r: &RtxVsrReport) -> String {
    let mut s = String::with_capacity(1024);
    s.push_str("=== HYPERWIN GOVERNOR 2.3 — RTX VIDEO / VSR OPTIMIZER ===\n");
    s.push_str(&format!(
        "NVAPI & NGX   : dll={} | init={} | ver={} ({}) | NGXCore={} | nvcuvid={}\n",
        r.engine.nvapi_dll_loaded,
        r.engine.nvapi_initialized,
        r.engine.nvapi_driver_ver,
        if r.engine.nvapi_branch.is_empty() { "n/a" } else { r.engine.nvapi_branch.as_str() },
        r.engine.ngx_core_installed,
        r.engine.nvcuvid_present
    ));
    s.push_str(&format!(
        "Video Engine  : {} | GR={} MHz | Mem={} MHz | Vid={} MHz | {:.1}W | NVDEC={}% | NVENC={}% | Temp={:.1}C\n",
        if r.engine.pstate.is_empty() { "P?" } else { r.engine.pstate.as_str() },
        r.engine.gr_clock_mhz,
        r.engine.mem_clock_mhz,
        r.engine.video_clock_mhz,
        r.engine.power_draw_w,
        r.engine.decoder_util_pct,
        r.engine.encoder_util_pct,
        r.engine.temp_c
    ));
    s.push_str(&format!(
        "HW Codecs     : AV1={} | HEVC={} | VP9={} | MPEG2={}\n",
        r.engine.av1_ext, r.engine.hevc_ext, r.engine.vp9_ext, r.engine.mpeg2_ext
    ));
    s.push_str(&format!(
        "HyperSAT VSR  : Policy={} (SAT={}) | Target=L{} | C2 Headroom={:.2} | Content={}\n",
        r.policy_mode.label(),
        r.hypersat_sat,
        r.recommended_vsr_level,
        r.c2_smooth_headroom,
        r.content_class.label()
    ));
    s.push_str(&format!(
        "Drift Watchdog: S3={:.3} | BalTritConf={} | IdleP0Leak={} ({}) | SWDecode={} | 24pCadence={} (x{}) | NetRisk={}\n",
        r.s3_similarity,
        r.baltrit_conflicts,
        r.idle_p0_leak,
        r.idle_p0_suspects.join(","),
        r.sw_decode_fallback,
        r.cadence_24p_exact,
        r.cadence_mult,
        r.stream_bitrate_risk
    ));
    for c in &r.pareto_candidates {
        s.push_str(&format!(
            "  SWAR21 {:<24} L{} {:>4.1}W | Q={:>3} Eff={:>3} Cad/HR={:>3} | {}{}\n",
            c.name,
            c.vsr_level,
            c.est_watts,
            c.quality_score,
            c.efficiency_score,
            c.cadence_headroom_score,
            if c.pareto_optimal { "PARETO" } else { "DOM" },
            if c.recommended { " [BEST]" } else { "" }
        ));
    }
    for app in &r.app_routes {
        if app.installed {
            s.push_str(&format!(
                "  App {:<16} Run={:<5} Route={:<28} VSR_Ready={}\n",
                app.app_name,
                app.running,
                app.gpu_mode.gpu_pref_label(),
                app.rtx_vsr_ready
            ));
        }
    }
    s.push_str(&format!("Recommendation: {}\n", r.action_summary));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_smi_csv_extracts_video_clocks_and_nvdec() {
        let mut eng = VideoEngineTelemetry::default();
        let sample = "621.40, P0, 780, 8001, 780, 10.05, 4, 28, 0, 54.48, 320, 6141\n";
        assert!(parse_rtx_video_smi_csv(sample, &mut eng));
        assert_eq!(eng.driver_version, "621.40");
        assert_eq!(eng.pstate, "P0");
        assert_eq!(eng.video_clock_mhz, 780);
        assert_eq!(eng.decoder_util_pct, 28);
        assert_eq!(eng.vram_total_mb, 6141);
    }

    #[test]
    fn hypersat_vsr_policy_respects_game_ai_and_battery_constraints() {
        let (p_max, sat_max, _) = solve_vsr_hypersat_policy(true, false, false, 4000, 55.0, VsrTargetOverride::CinemaMaxQ);
        assert!(sat_max);
        assert_eq!(p_max, VsrPolicyMode::CinemaMaxQ);

        let (p_yield, sat_yield, _) = solve_vsr_hypersat_policy(true, true, false, 4000, 55.0, VsrTargetOverride::CinemaMaxQ);
        assert!(!sat_yield);
        assert_eq!(p_yield, VsrPolicyMode::GameAiYield);

        let (p_batt, sat_batt, _) = solve_vsr_hypersat_policy(false, false, false, 4000, 50.0, VsrTargetOverride::AutoHyperSat);
        assert!(sat_batt);
        assert_eq!(p_batt, VsrPolicyMode::BatteryIgpuSave);
    }

    #[test]
    fn swar21_pareto_adapts_between_web_cinema_and_battery() {
        let (web_rows, web_lvl) = rank_vsr_pareto_candidates(
            VideoContentClass::LowBitrateWeb,
            VsrPolicyMode::CinemaMaxQ,
            true,
            144,
            4200,
        );
        assert!(web_rows.iter().any(|r| r.pareto_optimal && r.recommended));
        assert!(web_lvl >= 3);

        let (_, batt_lvl) = rank_vsr_pareto_candidates(
            VideoContentClass::BatteryIdle,
            VsrPolicyMode::BatteryIgpuSave,
            false,
            144,
            4200,
        );
        assert_eq!(batt_lvl, 0);
    }

    #[test]
    fn hysteresis_and_s3_watchdog_detect_idle_p0_leak_and_144hz_cadence() {
        let mut hyst = VsrThermalHysteresis::new();
        let (l1, s1) = hyst.update(55.0, 0.0, 4200, 12.0, 3, VsrPolicyMode::BalancedSweetSpot);
        assert!(s1 > 0.5 && l1 >= 2);
        let (l2, _) = hyst.update(56.0, 0.0, 4150, 12.5, 2, VsrPolicyMode::BalancedSweetSpot);
        assert_eq!(l2, l1);

        let mut eng = VideoEngineTelemetry::default();
        eng.pstate = "P0".to_string();
        eng.mem_clock_mhz = 8001;
        eng.gpu_util_pct = 0;
        eng.decoder_util_pct = 0;
        eng.temp_c = 54.0;
        let procs = vec![ProcessSnapshot {
            pid: 1234,
            parent_pid: 4,
            name: "chrome.exe".to_string(),
            exe_path: r"C:\Program Files\Google\Chrome\Application\chrome.exe".to_string(),
            ram_mb: 340,
            threads: 16,
            is_foreground: false,
            class: ProcessClass::BrowserBackground,
            recommended_mask: 0xF00,
            recommended_eco: true,
            recommended_priority: 0x0000_4000,
            recommended_mem_prio: 2,
            interaction_ucb: 0.5,
            applied_note: "test".to_string(),
        }];
        let prefs = vec![GpuPrefEntry {
            exe_path: r"C:\Program Files\Google\Chrome\Application\chrome.exe".to_string(),
            mode: GpuPrefMode::HighPerfDgpu,
        }];
        let wifi = WifiNetTelemetry::default();
        let mut wd = VideoPipelineWatchdog::new();
        let (sim, _, p0_leak, suspects, _, cad_ok, mult, _) =
            wd.observe_video_pipeline(&eng, &procs, &prefs, &wifi, 144);
        assert!(sim >= 0.99);
        assert!(p0_leak);
        assert_eq!(suspects, vec!["chrome.exe".to_string()]);
        assert!(cad_ok);
        assert_eq!(mult, 6);
    }

    #[test]
    fn export_mpv_vsr_bundle_writes_valid_conf_and_asinh_shader() {
        let dir = std::env::temp_dir().join("hyperwin_vsr_test_bundle");
        let _ = fs::remove_dir_all(&dir);
        let res = export_optimal_mpv_vsr_bundle_to_dir(&dir, 144).expect("bundle export");
        assert!(res.contains("Exported RTX VSR"));
        let conf = fs::read_to_string(dir.join("mpv.conf")).expect("mpv.conf");
        let glsl = fs::read_to_string(dir.join("hyperfocal_asinh_deband.glsl")).expect("glsl");
        assert!(conf.contains("hwdec=d3d11va"));
        assert!(conf.contains("d3d11vpp"));
        assert!(conf.contains("display-resample"));
        assert!(glsl.contains("asinh("));
        let _ = fs::remove_dir_all(&dir);
    }
}

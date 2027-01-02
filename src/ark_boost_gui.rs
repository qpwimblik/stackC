//! ArkBoost v2.12.1 — Console-Free Per-Monitor DPI v2 Win32 Dashboard.
//!
//! Zero external crates, `WM_COMMAND` `BN_CLICKED` filtered, full `WM_DPICHANGED` child re-layout,
//! CRLF-normalized 512 KiB Consolas log, clean `CoUninitialize`, `--stop-gui` support.
//! `fan_out = 4`: `crate::ark_boost_core`, `crate::ark_boost_opt`, `crate::ark_boost_runtime`, `crate::ide_win32`.

use std::path::PathBuf;

use crate::ark_boost_core::{
    ArkBoostMode, ArkFeatureToggle, ArkFrameGenMode, ArkGameplayProfile, ArkLumenQuality,
    ArkPhysicsTier, ArkPolicyMode, ArkQualityBias, ArkRtMode, ArkUpscaler,
};

#[derive(Clone, Debug, Default)]
pub struct ArkGuiInitOpts {
    pub mode: ArkBoostMode,
    pub policy: ArkPolicyMode,
    pub upscaler: ArkUpscaler,
    pub fg_mode: ArkFrameGenMode,
    pub lumen_q: ArkLumenQuality,
    pub gpu_idx: Option<u32>,
    pub disp_idx: Option<u32>,
    pub game_dir: Option<PathBuf>,
    pub config_dir: Option<PathBuf>,
    pub fast_load: bool,
    pub keep_all_on: bool,
    pub respect_ingame: bool,
    pub clouds: ArkFeatureToggle,
    pub fog: ArkFeatureToggle,
    pub interactions: ArkFeatureToggle,
    pub quality_bias: ArkQualityBias,
    pub profile: ArkGameplayProfile,
    pub map_hint: Option<String>,
    pub physics_override: Option<ArkPhysicsTier>,
    pub async_physics_override: Option<ArkFeatureToggle>,
    pub rt_mode: ArkRtMode,
    pub tsr_turbo: bool,
    pub auto_bandit: bool,
    pub bias_explicit: bool,
}

pub(crate) fn compute_eff_dpi_x(cw: i32, dpi: i32) -> i32 {
    ((cw as i64 * 96) / 948).min(dpi as i64).max(40) as i32
}

pub(crate) fn compute_eff_dpi_y(ch: i32, dpi: i32) -> i32 {
    ((ch as i64 * 96) / 496).min(dpi as i64).max(56) as i32
}

pub(crate) fn clip_log_utf8_crlf(text: &str, max_bytes: usize) -> String {
    let clean = text.replace('\0', "").replace("\r\n", "\n").replace('\n', "\r\n");
    if clean.len() <= max_bytes {
        return clean;
    }
    let mut end = max_bytes;
    while end > 0 && !clean.is_char_boundary(end) {
        end -= 1;
    }
    if end > 0 && clean.as_bytes()[end - 1] == b'\r' {
        end -= 1;
    }
    clean[..end].to_string()
}

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::ark_boost_core::{
        apply_ark_fast_load_override, apply_ark_host_overrides, default_ark_boost_data_dir,
        detect_active_ark_map_hint, explain_ark_plan_costs, format_ark_audit,
        format_ark_diagnostic_report, format_ark_load_profile, format_ark_plan,
        format_ark_profile_diff, probe_ark_host_with_options, run_ark_roofline_bench_sustained,
        set_windows_dx_flip_vrr_prefs, set_windows_high_perf_gpu_pref, simulate_ark_whatif_matrix,
        solve_ark_boost_plan_opts, ArkBoostMode, ArkFeatureToggle, ArkFrameGenMode,
        ArkGameplayProfile, ArkHostAudit, ArkLumenQuality, ArkPhysicsTier, ArkPolicyMode,
        ArkQualityBias, ArkRtMode, ArkSolveOpts, ArkUpscaler, ARK_BOOST_VERSION,
    };
    use crate::ark_boost_runtime::{
        apply_ark_boost_to_dir, apply_ark_nvapi_drs_isolated, audit_vendor_driver_parity,
        export_ark_defender_script, format_ark_live_console_presets, guard_ark_boost_config,
        is_ark_running, launch_ark_boosted_parallel, preview_ark_ini_diff,
        prewarm_ark_caches_for_map, restore_ark_configs, run_ark_load_bench, run_ark_self_test,
    };
    use crate::ark_boost_opt::{
        export_ark_devkit_hyperpath_plugin, repair_ark_shader_cache, run_ark_data_preflight,
        run_ark_multigpu_preflight, run_ark_preflight_all, scan_ark_storage_entropy,
    };
    use crate::ide_win32::{to_wide, UpdateWindow, HWND, LPARAM, LRESULT, MSG, WNDCLASSEXW, WPARAM};

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CLIPCHILDREN: u32 = 0x0200_0000;
    const WS_TABSTOP: u32 = 0x0001_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const WS_HSCROLL: u32 = 0x0010_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_READONLY: u32 = 0x0800;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_CLOSE: u32 = 0x0010;
    const WM_GETMINMAXINFO: u32 = 0x0024;
    const WM_DPICHANGED: u32 = 0x02E0;
    const WM_COMMAND: u32 = 0x0111;
    const WM_SETFONT: u32 = 0x0030;
    const WM_ARK_TASK_DONE: u32 = 0x8001; // WM_APP + 1
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const SW_RESTORE: i32 = 9;
    const BN_CLICKED: usize = 0;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;

    const ID_MODE_AUTO: usize = 101;
    const ID_MODE_1TF_EPIC: usize = 102;
    const ID_MODE_1TF_FPS: usize = 103;
    const ID_MODE_BAL: usize = 104;
    const ID_MODE_EPIC: usize = 105;
    const ID_MODE_4K30: usize = 106;
    const ID_MODE_BEYOND: usize = 107;

    const ID_POLICY: usize = 201;
    const ID_UPSCALER: usize = 202;
    const ID_GPU_CYC: usize = 203;
    const ID_DISP_CYC: usize = 204;
    const ID_ROOFLINE: usize = 205;
    const ID_FG: usize = 206;
    const ID_LUMEN: usize = 207;

    const ID_APPLY: usize = 301;
    const ID_DOCTOR: usize = 302;
    const ID_DIFF: usize = 303;
    const ID_LAUNCH: usize = 304;
    const ID_RESTORE: usize = 305;
    const ID_SIMULATE: usize = 306;

    const ID_AUDIT: usize = 401;
    const ID_GUARD: usize = 402;
    const ID_DGPU: usize = 403;
    const ID_DEFENDER: usize = 404;
    const ID_SELFTEST: usize = 405;
    const ID_NV_DRS: usize = 406;

    const ID_PREFLIGHT: usize = 411;
    const ID_CACHE_REP: usize = 412;
    const ID_DEVKIT: usize = 413;
    const ID_LOAD_BENCH: usize = 414;
    const ID_DATA_BENCH: usize = 415;
    const ID_PREFLIGHT_ALL: usize = 416;

    const ID_KEEP_ALL: usize = 421;
    const ID_CLOUDS: usize = 422;
    const ID_FOG: usize = 423;
    const ID_INTERACT: usize = 424;
    const ID_BIAS: usize = 425;
    const ID_DX_PREFS: usize = 426;
    const ID_PHYSICS: usize = 427;

    const ID_EXPLAIN: usize = 431;
    const ID_LIVE_CVARS: usize = 432;
    const ID_VENDOR_PARITY: usize = 433;
    const ID_LOAD_PROFILE: usize = 434;
    const ID_INI_DIFF: usize = 435;
    const ID_PROFILE: usize = 436;
    const ID_RT_MODE: usize = 437;
    const ID_TSR_TURBO: usize = 438;
    const ID_AUTO_BANDIT: usize = 439;
    const ID_FG_COMPANION: usize = 440;

    const ID_STATUS_LBL: usize = 501;
    const ID_LOG: usize = 502;

    const WIN_CLS_NAME: &str = "ArkBoostDashboard";
    const BASE_W: i32 = 964;
    const BASE_H: i32 = 812;
    pub(super) const LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_STATUS_LBL, 14, 12, 920, 20),
        // Row 1: 7 Modes (x=14..934, 12px gaps)
        (ID_MODE_AUTO, 14, 38, 96, 28),
        (ID_MODE_1TF_EPIC, 122, 38, 128, 28),
        (ID_MODE_1TF_FPS, 262, 38, 118, 28),
        (ID_MODE_BAL, 392, 38, 112, 28),
        (ID_MODE_EPIC, 516, 38, 96, 28),
        (ID_MODE_BEYOND, 624, 38, 174, 28),
        (ID_MODE_4K30, 810, 38, 124, 28),
        // Row 2: Policy / Upscaler / Lumen / FG / HW / Roofline (x=14..934, 8px gaps)
        (ID_POLICY, 14, 74, 164, 28),
        (ID_UPSCALER, 186, 74, 114, 28),
        (ID_LUMEN, 308, 74, 128, 28),
        (ID_FG, 444, 74, 114, 28),
        (ID_GPU_CYC, 566, 74, 114, 28),
        (ID_DISP_CYC, 688, 74, 118, 28),
        (ID_ROOFLINE, 814, 74, 120, 28),
        // Row 3: Primary Actions (6 buttons across x=14..934, 8px gaps)
        (ID_APPLY, 14, 110, 140, 28),
        (ID_DOCTOR, 162, 110, 144, 28),
        (ID_DIFF, 314, 110, 140, 28),
        (ID_SIMULATE, 462, 110, 148, 28),
        (ID_LAUNCH, 618, 110, 162, 28),
        (ID_RESTORE, 788, 110, 146, 28),
        // Row 4: 6 Utilities (x=14..934, 8px gaps)
        (ID_AUDIT, 14, 146, 140, 28),
        (ID_GUARD, 162, 146, 132, 28),
        (ID_DGPU, 302, 146, 140, 28),
        (ID_NV_DRS, 450, 146, 140, 28),
        (ID_DEFENDER, 598, 146, 160, 28),
        (ID_SELFTEST, 766, 146, 168, 28),
        // Row 5: Shared 1-Device Pre-Flight All, Multi-GPU, Data/WOF, Load Bench, PSO Repair & DevKit (x=14..934)
        (ID_PREFLIGHT_ALL, 14, 182, 140, 28),
        (ID_PREFLIGHT, 162, 182, 132, 28),
        (ID_DATA_BENCH, 302, 182, 140, 28),
        (ID_LOAD_BENCH, 450, 182, 140, 28),
        (ID_CACHE_REP, 598, 182, 160, 28),
        (ID_DEVKIT, 766, 182, 168, 28),
        // Row 6: Any-Setting-ON Feature Locks, Physics Tier, Pareto Bias & Cross-Vendor DX Flip/VRR (x=14..934)
        (ID_KEEP_ALL, 14, 218, 176, 28),
        (ID_CLOUDS, 198, 218, 110, 28),
        (ID_FOG, 316, 218, 96, 28),
        (ID_INTERACT, 420, 218, 120, 28),
        (ID_PHYSICS, 548, 218, 134, 28),
        (ID_BIAS, 690, 218, 118, 28),
        (ID_DX_PREFS, 816, 218, 118, 28),
        // Row 7: Profile, Cost X-Ray, Live CVars, INI Dry-Run Diff, Vendor Parity & Load/Mod Profile (x=14..934)
        (ID_PROFILE, 14, 254, 146, 28),
        (ID_EXPLAIN, 168, 254, 146, 28),
        (ID_LIVE_CVARS, 322, 254, 146, 28),
        (ID_INI_DIFF, 476, 254, 146, 28),
        (ID_VENDOR_PARITY, 630, 254, 146, 28),
        (ID_LOAD_PROFILE, 784, 254, 150, 28),
        // Row 8: RT replacement, Turbo-TSR, Closed-Loop Auto-Bandit & 1-Click FG Companion (x=14..934)
        (ID_RT_MODE, 14, 290, 224, 28),
        (ID_TSR_TURBO, 246, 290, 174, 28),
        (ID_AUTO_BANDIT, 428, 290, 184, 28),
        (ID_FG_COMPANION, 620, 290, 314, 28),
    ];

    #[repr(C)]
    #[derive(Default)]
    struct ArkRect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ArkPt {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct ArkMinMaxInfo {
        reserved: ArkPt,
        max_size: ArkPt,
        max_pos: ArkPt,
        min_track_size: ArkPt,
        max_track_size: ArkPt,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(n: *const u16) -> *mut c_void;
        fn GetProcAddress(h: isize, s: *const u8) -> *const c_void;
        fn GetConsoleProcessList(l: *mut u32, c: u32) -> u32;
        fn FreeConsole() -> i32;
    }
    #[repr(C)]
    #[derive(Default)]
    struct ArkMonitorInfo {
        cb_size: u32,
        rc_monitor: ArkRect,
        rc_work: ArkRect,
        dw_flags: u32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            ex: u32, cls: *const u16, n: *const u16, st: u32,
            x: i32, y: i32, w: i32, h: i32,
            p: HWND, m: *mut c_void, i: *mut c_void, pr: *mut c_void,
        ) -> HWND;
        fn DefWindowProcW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn GetMessageW(m: *mut MSG, h: HWND, a: u32, b: u32) -> i32;
        fn IsDialogMessageW(h: HWND, m: *mut MSG) -> i32;
        fn TranslateMessage(m: *const MSG) -> i32;
        fn DispatchMessageW(m: *const MSG) -> LRESULT;
        fn PostQuitMessage(c: i32);
        fn PostMessageW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> i32;
        fn FindWindowW(cls: *const u16, t: *const u16) -> HWND;
        fn UnregisterClassW(cls: *const u16, inst: *mut c_void) -> i32;
        fn ShowWindow(h: HWND, cmd: i32) -> i32;
        fn SetForegroundWindow(h: HWND) -> i32;
        fn GetClientRect(h: HWND, r: *mut ArkRect) -> i32;
        fn SetWindowTextW(h: HWND, t: *const u16) -> i32;
        fn SendMessageW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn MoveWindow(h: HWND, x: i32, y: i32, w: i32, hh: i32, r: i32) -> i32;
        fn SetWindowPos(h: HWND, after: HWND, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        fn GetDlgItem(h: HWND, id: i32) -> HWND;
        fn LoadCursorW(i: *mut c_void, n: *const u16) -> *mut c_void;
        fn LoadImageW(i: *mut c_void, n: *const u16, ty: u32, cx: i32, cy: i32, l: u32) -> *mut c_void;
        fn DestroyIcon(h: *mut c_void) -> i32;
        fn GetSystemMetrics(i: i32) -> i32;
        fn SystemParametersInfoW(a: u32, p: u32, pv: *mut c_void, wi: u32) -> i32;
        fn MonitorFromWindow(h: HWND, dw_flags: u32) -> *mut c_void;
        fn GetMonitorInfoW(hmon: *mut c_void, lpmi: *mut ArkMonitorInfo) -> i32;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn CreateFontW(
            h: i32, w: i32, e: i32, o: i32, wt: i32, it: u32, ul: u32, st: u32,
            cs: u32, op: u32, cp: u32, q: u32, pf: u32, f: *const u16,
        ) -> *mut c_void;
        fn DeleteObject(o: *mut c_void) -> i32;
    }
    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(r: *mut c_void, c: u32) -> i32;
        fn CoUninitialize();
    }

    static SEL_MODE: Mutex<ArkBoostMode> = Mutex::new(ArkBoostMode::Auto);
    static SEL_POLICY: Mutex<ArkPolicyMode> = Mutex::new(ArkPolicyMode::MultiplayerSafe);
    static SEL_UPSCALER: Mutex<ArkUpscaler> = Mutex::new(ArkUpscaler::Tsr);
    static SEL_LUMEN: Mutex<ArkLumenQuality> = Mutex::new(ArkLumenQuality::Auto);
    static SEL_FG: Mutex<ArkFrameGenMode> = Mutex::new(ArkFrameGenMode::Auto);
    static SEL_FEATURE_MODE: AtomicUsize = AtomicUsize::new(0); // 0=Auto, 1=KeepAllON, 2=RespectInGame
    static SEL_CLOUDS: Mutex<ArkFeatureToggle> = Mutex::new(ArkFeatureToggle::Auto);
    static SEL_FOG: Mutex<ArkFeatureToggle> = Mutex::new(ArkFeatureToggle::Auto);
    static SEL_INTERACT: Mutex<ArkFeatureToggle> = Mutex::new(ArkFeatureToggle::Auto);
    fn lock_rec<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    static SEL_PHYSICS: Mutex<Option<ArkPhysicsTier>> = Mutex::new(None);
    static SEL_ASYNC_PHYSICS: Mutex<Option<ArkFeatureToggle>> = Mutex::new(None);
    static SEL_RT_MODE: Mutex<ArkRtMode> = Mutex::new(ArkRtMode::Auto);
    static SEL_TSR_TURBO: AtomicBool = AtomicBool::new(false);
    static SEL_AUTO_BANDIT: AtomicBool = AtomicBool::new(false);
    static SEL_BIAS: Mutex<ArkQualityBias> = Mutex::new(ArkQualityBias::Balanced);
    static SEL_BIAS_EXPLICIT: AtomicBool = AtomicBool::new(false);
    static SEL_PROFILE: Mutex<ArkGameplayProfile> = Mutex::new(ArkGameplayProfile::Standard);
    static MAP_HINT_OV: Mutex<Option<String>> = Mutex::new(None);
    static SEL_GPU: AtomicUsize = AtomicUsize::new(usize::MAX);
    static SEL_DISP: AtomicUsize = AtomicUsize::new(usize::MAX);
    static SEL_FAST_LOAD: AtomicBool = AtomicBool::new(false);
    static GAME_DIR_OV: Mutex<Option<PathBuf>> = Mutex::new(None);
    static CFG_DIR_OV: Mutex<Option<PathBuf>> = Mutex::new(None);
    static CACHED_AUDIT: Mutex<Option<ArkHostAudit>> = Mutex::new(None);
    static TASK_BUSY: AtomicBool = AtomicBool::new(false);
    static IS_CLOSING: AtomicBool = AtomicBool::new(false);
    static WORKER_HANDLE: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
    static TASK_GEN: AtomicU64 = AtomicU64::new(0);
    static TASK_RESULT: Mutex<Option<(u64, Option<ArkHostAudit>, String)>> = Mutex::new(None);
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_MAIN: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);
    static CUR_UI_FONT_DPI: AtomicUsize = AtomicUsize::new(96);

    fn scaled(px: i32, dpi: i32) -> i32 {
        ((px as i64 * dpi as i64) / 96).max(1) as i32
    }

    fn set_ctrl_text(hwnd: HWND, id: usize, text: &str) {
        // SAFETY: valid child handle lookup inside our window.
        unsafe {
            let child = GetDlgItem(hwnd, id as i32);
            if !child.is_null() {
                let w = to_wide(text);
                let _ = SetWindowTextW(child, w.as_ptr());
            }
        }
    }

    fn set_log(hwnd: HWND, text: &str) {
        let clipped = super::clip_log_utf8_crlf(text, 500_000);
        set_ctrl_text(hwnd, ID_LOG, &clipped);
    }

    fn current_audit(force_refresh: bool, run_bench: bool) -> ArkHostAudit {
        if !force_refresh && !run_bench {
            if let Ok(guard) = CACHED_AUDIT.lock() {
                if let Some(cached) = guard.as_ref() {
                    return cached.clone();
                }
            }
        }
        let g = SEL_GPU.load(Ordering::Relaxed);
        let d = SEL_DISP.load(Ordering::Relaxed);
        let g_opt = if g == usize::MAX { None } else { Some(g as u32) };
        let d_opt = if d == usize::MAX { None } else { Some(d as u32) };
        let mut a = probe_ark_host_with_options(g_opt, d_opt, run_bench);
        let gd = GAME_DIR_OV.lock().ok().and_then(|x| x.clone());
        let cd = CFG_DIR_OV.lock().ok().and_then(|x| x.clone());
        apply_ark_host_overrides(&mut a, gd.as_deref(), cd.as_deref());
        if let Ok(mut guard) = CACHED_AUDIT.lock() {
            *guard = Some(a.clone());
        }
        a
    }

    fn cur_solve_opts_for(a: &ArkHostAudit) -> ArkSolveOpts {
        let fm = SEL_FEATURE_MODE.load(Ordering::Relaxed);
        ArkSolveOpts {
            mode: SEL_MODE.lock().map(|x| *x).unwrap_or(ArkBoostMode::Auto),
            policy: SEL_POLICY.lock().map(|x| *x).unwrap_or(ArkPolicyMode::MultiplayerSafe),
            upscaler: SEL_UPSCALER.lock().map(|x| *x).unwrap_or(ArkUpscaler::Tsr),
            fg_mode: SEL_FG.lock().map(|x| *x).unwrap_or(ArkFrameGenMode::Auto),
            lumen_quality: SEL_LUMEN.lock().map(|x| *x).unwrap_or(ArkLumenQuality::Auto),
            keep_all_on: fm == 1,
            respect_ingame: fm == 2,
            clouds: *lock_rec(&SEL_CLOUDS),
            fog: *lock_rec(&SEL_FOG),
            interactions: *lock_rec(&SEL_INTERACT),
            quality_bias: *lock_rec(&SEL_BIAS),
            ingame_prefs: None,
            map_hint: lock_rec(&MAP_HINT_OV)
                .clone()
                .or_else(|| detect_active_ark_map_hint(&a.config_dir, a.game_root.as_deref())),
            profile: *lock_rec(&SEL_PROFILE),
            bias_explicit: SEL_BIAS_EXPLICIT.load(Ordering::Relaxed),
            scale_step_delta: 0,
            physics_override: *lock_rec(&SEL_PHYSICS),
            async_physics_override: *lock_rec(&SEL_ASYNC_PHYSICS),
            rt_mode: *lock_rec(&SEL_RT_MODE),
            tsr_turbo: SEL_TSR_TURBO.load(Ordering::Relaxed),
            auto_bandit: SEL_AUTO_BANDIT.load(Ordering::Relaxed),
        }
    }

    fn cur_solve_opts() -> ArkSolveOpts {
        let fm = SEL_FEATURE_MODE.load(Ordering::Relaxed);
        ArkSolveOpts {
            mode: *lock_rec(&SEL_MODE),
            policy: *lock_rec(&SEL_POLICY),
            upscaler: *lock_rec(&SEL_UPSCALER),
            fg_mode: *lock_rec(&SEL_FG),
            lumen_quality: *lock_rec(&SEL_LUMEN),
            keep_all_on: fm == 1,
            respect_ingame: fm == 2,
            clouds: *lock_rec(&SEL_CLOUDS),
            fog: *lock_rec(&SEL_FOG),
            interactions: *lock_rec(&SEL_INTERACT),
            quality_bias: *lock_rec(&SEL_BIAS),
            ingame_prefs: None,
            map_hint: lock_rec(&MAP_HINT_OV).clone(),
            profile: *lock_rec(&SEL_PROFILE),
            bias_explicit: SEL_BIAS_EXPLICIT.load(Ordering::Relaxed),
            scale_step_delta: 0,
            physics_override: *lock_rec(&SEL_PHYSICS),
            async_physics_override: *lock_rec(&SEL_ASYNC_PHYSICS),
            rt_mode: *lock_rec(&SEL_RT_MODE),
            tsr_turbo: SEL_TSR_TURBO.load(Ordering::Relaxed),
            auto_bandit: SEL_AUTO_BANDIT.load(Ordering::Relaxed),
        }
    }

    fn refresh_status(hwnd: HWND, a: &ArkHostAudit) {
        let opts = cur_solve_opts();
        let pol_short = if opts.policy == ArkPolicyMode::MultiplayerSafe { "BattlEye-Safe" } else { "SP-Max" };
        let fm_lbl = if opts.keep_all_on {
            "Features: Keep All ON"
        } else if opts.respect_ingame {
            "Features: Respect In-Game"
        } else {
            "Features: Auto"
        };
        let tel_extra = a.session_calib.as_ref().map(|c| {
            format!(" | 1%L:{:.0} VRAM:{:.0}%", c.p01_low_fps, c.peak_vram_pct)
        }).unwrap_or_default();
        let line = format!(
            "Mode: {} | {} | {} | RT:{} | Turbo:{} | {} ({:.1} TF){tel_extra} | ASA: {}",
            opts.mode.slug(),
            pol_short,
            opts.upscaler.slug().to_ascii_uppercase(),
            match opts.rt_mode { ArkRtMode::Auto => "Auto", ArkRtMode::SoftwarePt => "SW-PT", ArkRtMode::HybridHwRt => "Hybrid", ArkRtMode::NativeHwRt => "Native" },
            if opts.tsr_turbo { "ON" } else { "OFF" },
            a.gpu_name,
            a.measured_tflops.unwrap_or(a.est_tflops),
            if a.config_dir_exists { a.storefront } else { "Not Found" }
        );
        set_ctrl_text(hwnd, ID_STATUS_LBL, &line);
        set_ctrl_text(
            hwnd,
            ID_POLICY,
            if opts.policy == ArkPolicyMode::MultiplayerSafe {
                "Policy: BattlEye-Safe"
            } else {
                "Policy: Single-Player Max"
            },
        );
        set_ctrl_text(hwnd, ID_UPSCALER, &format!("Upscaler: {}", opts.upscaler.slug().to_ascii_uppercase()));
        set_ctrl_text(hwnd, ID_LUMEN, &format!("Lumen: {}", opts.lumen_quality.label()));
        set_ctrl_text(hwnd, ID_FG, &format!("FG: {}", opts.fg_mode.label()));
        set_ctrl_text(hwnd, ID_KEEP_ALL, fm_lbl);
        set_ctrl_text(hwnd, ID_CLOUDS, &format!("Clouds: {}", opts.clouds.label()));
        set_ctrl_text(hwnd, ID_FOG, &format!("Fog: {}", opts.fog.label()));
        set_ctrl_text(hwnd, ID_INTERACT, &format!("Interact: {}", opts.interactions.label()));
        let phys_lbl = match opts.physics_override {
            None => "Auto",
            Some(ArkPhysicsTier::CompactUma) => "Compact",
            Some(ArkPhysicsTier::BalancedParallel) => "Balanced",
            Some(ArkPhysicsTier::FlagshipHighRate) => "Flagship",
        };
        set_ctrl_text(hwnd, ID_PHYSICS, &format!("Physics: {phys_lbl}"));
        set_ctrl_text(hwnd, ID_BIAS, &format!("Bias: {}", opts.quality_bias.label()));
        let prof_short = match opts.profile {
            ArkGameplayProfile::Standard => "Standard",
            ArkGameplayProfile::Pvp => "PvP",
            ArkGameplayProfile::PveScenic => "Scenic",
            ArkGameplayProfile::BossRaid => "BossRaid",
            ArkGameplayProfile::ModdedHeavy => "Modded",
        };
        set_ctrl_text(hwnd, ID_PROFILE, &format!("Profile: {prof_short}"));
        let rt_short = match opts.rt_mode {
            ArkRtMode::Auto => "Auto",
            ArkRtMode::SoftwarePt => "SW-PT",
            ArkRtMode::HybridHwRt => "Hybrid-DXR",
            ArkRtMode::NativeHwRt => "Native",
        };
        set_ctrl_text(hwnd, ID_RT_MODE, &format!("RTMode: {rt_short}"));
        set_ctrl_text(hwnd, ID_TSR_TURBO, &format!("TurboTSR: {}", if opts.tsr_turbo { "ON" } else { "OFF" }));
        set_ctrl_text(hwnd, ID_AUTO_BANDIT, &format!("AutoBandit: {}", if opts.auto_bandit { "ON" } else { "OFF" }));
    }

    fn get_window_dpi(hwnd: HWND) -> i32 {
        // SAFETY: optional Win10 1607+ API lookup; falls back cleanly to 96 DPI.
        unsafe {
            let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
            if u32_mod != 0 && !hwnd.is_null() {
                let p = GetProcAddress(u32_mod, c"GetDpiForWindow".as_ptr().cast());
                if !p.is_null() {
                    let f: extern "system" fn(HWND) -> u32 = std::mem::transmute(p);
                    let d = f(hwnd) as i32;
                    if d >= 72 {
                        return d;
                    }
                }
            }
        }
        96
    }

    fn active_monitor_work_area(hwnd: HWND) -> ArkRect {
        const MONITOR_DEFAULTTONEAREST: u32 = 2;
        let mut wa = ArkRect::default();
        // SAFETY: queries monitor work area for hwnd or falls back to primary SPI_GETWORKAREA.
        unsafe {
            if !hwnd.is_null() {
                let hmon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                if !hmon.is_null() {
                    let mut mi = ArkMonitorInfo {
                        cb_size: std::mem::size_of::<ArkMonitorInfo>() as u32,
                        ..ArkMonitorInfo::default()
                    };
                    if GetMonitorInfoW(hmon, &mut mi) != 0
                        && mi.rc_work.right > mi.rc_work.left
                        && mi.rc_work.bottom > mi.rc_work.top
                    {
                        return mi.rc_work;
                    }
                }
            }
            let _ = SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut ArkRect).cast(), 0);
        }
        wa
    }

    fn recreate_ui_font_only(hwnd: HWND, font_dpi: i32) {
        if CUR_UI_FONT_DPI.load(Ordering::Relaxed) as i32 == font_dpi {
            return;
        }
        // SAFETY: replaces owned UI GDI font when eff_dpi_x changes and deletes previous handle.
        unsafe {
            let ui_font = CreateFontW(-scaled(12, font_dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            if !ui_font.is_null() {
                let old_ui = H_FONT_UI.swap(ui_font as usize, Ordering::Relaxed) as *mut c_void;
                CUR_UI_FONT_DPI.store(font_dpi as usize, Ordering::Relaxed);
                for &(id, _, _, _, _) in LAYOUT {
                    let c = GetDlgItem(hwnd, id as i32);
                    if !c.is_null() {
                        let _ = SendMessageW(c, WM_SETFONT, ui_font as usize, 1);
                    }
                }
                if !old_ui.is_null() { let _ = DeleteObject(old_ui); }
            }
        }
    }

    fn recreate_fonts_for_dpi(hwnd: HWND, ui_dpi: i32, mono_dpi: i32) {
        // SAFETY: replaces owned GDI fonts on DPI change and deletes old handles cleanly.
        unsafe {
            let ui_font = CreateFontW(-scaled(12, ui_dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-scaled(13, mono_dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            if !ui_font.is_null() {
                let old_ui = H_FONT_UI.swap(ui_font as usize, Ordering::Relaxed) as *mut c_void;
                CUR_UI_FONT_DPI.store(ui_dpi as usize, Ordering::Relaxed);
                for &(id, _, _, _, _) in LAYOUT {
                    let c = GetDlgItem(hwnd, id as i32);
                    if !c.is_null() {
                        let _ = SendMessageW(c, WM_SETFONT, ui_font as usize, 1);
                    }
                }
                if !old_ui.is_null() { let _ = DeleteObject(old_ui); }
            }
            if !mono_font.is_null() {
                let old_mono = H_FONT_MONO.swap(mono_font as usize, Ordering::Relaxed) as *mut c_void;
                let log = GetDlgItem(hwnd, ID_LOG as i32);
                if !log.is_null() {
                    let _ = SendMessageW(log, WM_SETFONT, mono_font as usize, 1);
                }
                if !old_mono.is_null() { let _ = DeleteObject(old_mono); }
            }
        }
    }

    fn enable_dpi_v2() {
        crate::ide_win32::enable_per_monitor_dpi_v2();
    }

    fn apply_layout(hwnd: HWND, cw: i32, ch: i32, dpi: i32) {
        let eff_dpi_x = super::compute_eff_dpi_x(cw, dpi);
        let eff_dpi_y = super::compute_eff_dpi_y(ch, dpi);
        let font_dpi = eff_dpi_x.min(eff_dpi_y);
        recreate_ui_font_only(hwnd, font_dpi);
        // SAFETY: valid child controls owned by hwnd.
        unsafe {
            for &(id, x, y, w, h) in LAYOUT {
                let child = GetDlgItem(hwnd, id as i32);
                if !child.is_null() {
                    let _ = MoveWindow(
                        child,
                        scaled(x, eff_dpi_x),
                        scaled(y, eff_dpi_y),
                        scaled(w, eff_dpi_x),
                        scaled(h, eff_dpi_y),
                        1,
                    );
                }
            }
            let log = GetDlgItem(hwnd, ID_LOG as i32);
            if !log.is_null() {
                let lx = scaled(14, eff_dpi_x);
                let ly = scaled(328, eff_dpi_y);
                let lw = (cw - scaled(28, eff_dpi_x)).max(160);
                let lh = (ch - ly - scaled(14, eff_dpi_y)).max(48);
                let _ = MoveWindow(log, lx, ly, lw, lh, 1);
            }
        }
    }

    struct BusyResetGuard(bool);
    impl Drop for BusyResetGuard {
        fn drop(&mut self) {
            if self.0 {
                TASK_BUSY.store(false, Ordering::Release);
            }
        }
    }

    fn spawn_bg_task(
        hwnd: HWND,
        label: &str,
        work: impl FnOnce() -> (Option<ArkHostAudit>, String) + Send + 'static,
    ) {
        if IS_CLOSING.load(Ordering::Acquire) {
            return;
        }
        if TASK_BUSY
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            set_log(hwnd, "A background task is already running — please wait for it to finish.");
            return;
        }
        let my_gen = TASK_GEN.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        set_log(hwnd, label);
        // SAFETY: ensures the running indicator paints immediately before returning to the message loop.
        unsafe { let _ = UpdateWindow(hwnd); }
        let spawn_res = std::thread::Builder::new().spawn(move || {
            let mut guard = BusyResetGuard(true);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
            let (audit_opt, text) = match res {
                Ok(pair) => pair,
                Err(_) => (None, "BACKGROUND_TASK_ERROR: worker panicked".to_string()),
            };
            {
                let mut g = lock_rec(&TASK_RESULT);
                *g = Some((my_gen, audit_opt, text));
            }
            let target = H_MAIN.load(Ordering::Relaxed) as HWND;
            if !target.is_null() && !IS_CLOSING.load(Ordering::Acquire) {
                // SAFETY: `target` is our live main window handle (cleared on WM_DESTROY).
                let posted = unsafe { PostMessageW(target, WM_ARK_TASK_DONE, 0, 0) != 0 };
                if posted {
                    guard.0 = false;
                }
            }
        });
        match spawn_res {
            Ok(jh) => {
                if let Some(prev) = lock_rec(&WORKER_HANDLE).replace(jh) {
                    if prev.is_finished() { let _ = prev.join(); }
                }
            }
            Err(e) => {
                TASK_BUSY.store(false, Ordering::Release);
                set_log(hwnd, &format!("BACKGROUND_TASK_SPAWN_ERROR: {e}"));
            }
        }
    }

    fn handle_button(hwnd: HWND, id: usize) {
        match id {
            ID_MODE_AUTO => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::Auto; } }
            ID_MODE_1TF_EPIC => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::PerceivedEpic1Tflop; } }
            ID_MODE_1TF_FPS => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::MaxFps1Tflop; } }
            ID_MODE_BAL => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::BalancedApuMid; } }
            ID_MODE_EPIC => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::EpicHighEnd; } }
            ID_MODE_BEYOND => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::BeyondEpic35Tf; } }
            ID_MODE_4K30 => { if let Ok(mut g) = SEL_MODE.lock() { *g = ArkBoostMode::Tv4k30Hdr; } }
            ID_POLICY => {
                if let Ok(mut p) = SEL_POLICY.lock() {
                    *p = if *p == ArkPolicyMode::MultiplayerSafe {
                        ArkPolicyMode::SinglePlayerMax
                    } else {
                        ArkPolicyMode::MultiplayerSafe
                    };
                }
            }
            ID_UPSCALER => {
                if let Ok(mut u) = SEL_UPSCALER.lock() {
                    *u = u.next();
                }
            }
            ID_LUMEN => {
                if let Ok(mut lm) = SEL_LUMEN.lock() {
                    *lm = lm.next();
                }
            }
            ID_FG => {
                if let Ok(mut fg) = SEL_FG.lock() {
                    *fg = fg.next();
                }
            }
            ID_KEEP_ALL => {
                let cur = SEL_FEATURE_MODE.load(Ordering::Relaxed);
                SEL_FEATURE_MODE.store((cur + 1) % 3, Ordering::Relaxed);
            }
            ID_CLOUDS => {
                if let Ok(mut c) = SEL_CLOUDS.lock() {
                    *c = c.next();
                }
            }
            ID_FOG => {
                if let Ok(mut f) = SEL_FOG.lock() {
                    *f = f.next();
                }
            }
            ID_INTERACT => {
                if let Ok(mut it) = SEL_INTERACT.lock() {
                    *it = it.next();
                }
            }
            ID_PHYSICS => {
                if let Ok(mut ph) = SEL_PHYSICS.lock() {
                    *ph = match *ph {
                        None => Some(ArkPhysicsTier::CompactUma),
                        Some(ArkPhysicsTier::CompactUma) => Some(ArkPhysicsTier::BalancedParallel),
                        Some(ArkPhysicsTier::BalancedParallel) => Some(ArkPhysicsTier::FlagshipHighRate),
                        Some(ArkPhysicsTier::FlagshipHighRate) => None,
                    };
                }
            }
            ID_BIAS => {
                let mut b = lock_rec(&SEL_BIAS);
                *b = b.next();
                SEL_BIAS_EXPLICIT.store(true, Ordering::Relaxed);
            }
            ID_PROFILE => {
                if let Ok(mut pr) = SEL_PROFILE.lock() {
                    *pr = match *pr {
                        ArkGameplayProfile::Standard => ArkGameplayProfile::Pvp,
                        ArkGameplayProfile::Pvp => ArkGameplayProfile::PveScenic,
                        ArkGameplayProfile::PveScenic => ArkGameplayProfile::BossRaid,
                        ArkGameplayProfile::BossRaid => ArkGameplayProfile::ModdedHeavy,
                        ArkGameplayProfile::ModdedHeavy => ArkGameplayProfile::Standard,
                    };
                }
            }
            ID_RT_MODE => {
                let mut rm = lock_rec(&SEL_RT_MODE);
                *rm = rm.next();
            }
            ID_TSR_TURBO => {
                let prev = SEL_TSR_TURBO.load(Ordering::Relaxed);
                SEL_TSR_TURBO.store(!prev, Ordering::Relaxed);
            }
            ID_AUTO_BANDIT => {
                let prev = SEL_AUTO_BANDIT.load(Ordering::Relaxed);
                SEL_AUTO_BANDIT.store(!prev, Ordering::Relaxed);
            }
            ID_GPU_CYC => {
                if TASK_BUSY.load(Ordering::Acquire) {
                    set_log(hwnd, "Another task is currently running — please wait...");
                    return;
                }
                let a = current_audit(false, false);
                if !a.all_gpus.is_empty() {
                    let cur = a.selected_gpu_idx as usize;
                    let pos = a.all_gpus.iter().position(|g| g.index as usize == cur).unwrap_or(0);
                    let next = a.all_gpus[(pos + 1) % a.all_gpus.len()].index as usize;
                    SEL_GPU.store(next, Ordering::Relaxed);
                }
                let fast_load = SEL_FAST_LOAD.load(Ordering::Relaxed);
                spawn_bg_task(hwnd, "Switching GPU and refreshing plan...", move || {
                    let a2 = current_audit(true, false);
                    let opts2 = cur_solve_opts_for(&a2);
                    let mut p2 = solve_ark_boost_plan_opts(&a2, &opts2);
                    apply_ark_fast_load_override(&mut p2, fast_load);
                    (Some(a2), format_ark_plan(&p2))
                });
                return;
            }
            ID_DISP_CYC => {
                if TASK_BUSY.load(Ordering::Acquire) {
                    set_log(hwnd, "Another task is currently running — please wait...");
                    return;
                }
                let a = current_audit(false, false);
                if !a.all_displays.is_empty() {
                    let cur = a.selected_display_idx as usize;
                    let pos = a.all_displays.iter().position(|d| d.index as usize == cur).unwrap_or(0);
                    let next = a.all_displays[(pos + 1) % a.all_displays.len()].index as usize;
                    SEL_DISP.store(next, Ordering::Relaxed);
                }
                let fast_load = SEL_FAST_LOAD.load(Ordering::Relaxed);
                spawn_bg_task(hwnd, "Switching display and refreshing plan...", move || {
                    let a2 = current_audit(true, false);
                    let opts2 = cur_solve_opts_for(&a2);
                    let mut p2 = solve_ark_boost_plan_opts(&a2, &opts2);
                    apply_ark_fast_load_override(&mut p2, fast_load);
                    (Some(a2), format_ark_plan(&p2))
                });
                return;
            }
            _ => {}
        }

        let force_refresh = matches!(id, ID_GPU_CYC | ID_DISP_CYC);
        let a = current_audit(force_refresh, false);
        let opts = cur_solve_opts_for(&a);
        let mut plan = solve_ark_boost_plan_opts(&a, &opts);
        apply_ark_fast_load_override(&mut plan, SEL_FAST_LOAD.load(Ordering::Relaxed));
        refresh_status(hwnd, &a);

        match id {
            ID_MODE_AUTO | ID_MODE_1TF_EPIC | ID_MODE_1TF_FPS | ID_MODE_BAL | ID_MODE_EPIC
            | ID_MODE_BEYOND | ID_MODE_4K30 | ID_POLICY | ID_UPSCALER | ID_LUMEN | ID_FG
            | ID_KEEP_ALL | ID_CLOUDS | ID_FOG | ID_INTERACT | ID_PHYSICS | ID_BIAS | ID_PROFILE
            | ID_RT_MODE | ID_TSR_TURBO | ID_AUTO_BANDIT
            | ID_GPU_CYC | ID_DISP_CYC => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                set_log(hwnd, &format_ark_plan(&plan));
            }
            ID_AUDIT => {
                let fast_load = SEL_FAST_LOAD.load(Ordering::Relaxed);
                let opts_bg = opts.clone();
                spawn_bg_task(hwnd, "Refreshing hardware & ASA host audit (background)...", move || {
                    let a2 = current_audit(true, false);
                    let mut p2 = solve_ark_boost_plan_opts(&a2, &opts_bg);
                    apply_ark_fast_load_override(&mut p2, fast_load);
                    (Some(a2.clone()), format!("{}\n{}", format_ark_audit(&a2), format_ark_plan(&p2)))
                });
            }
            ID_ROOFLINE => {
                let g_idx = a.selected_gpu_idx;
                let opts_bg = opts.clone();
                spawn_bg_task(hwnd, "Running sustained D3D11 Roofline benchmark (background)...", move || {
                    let br = run_ark_roofline_bench_sustained(g_idx);
                    let a2 = current_audit(true, false);
                    let mut p2 = solve_ark_boost_plan_opts(&a2, &opts_bg);
                    apply_ark_fast_load_override(&mut p2, SEL_FAST_LOAD.load(Ordering::Relaxed));
                    let text = format!(
                        "=== Sustained D3D11 Roofline Benchmark ===\nOK={} | Adapter={} | {:.2} TF | {:.1} GB/s | throttle={:.2}x | {} ({:.0} ms)\nCache: {}\nNote : {}\n\n{}",
                        br.ok, br.adapter_name, br.tflops_median, br.bw_gbs_median, br.throttle_ratio,
                        br.roofline_class.label(), br.elapsed_ms, br.cache_path, br.note,
                        format_ark_plan(&p2)
                    );
                    (Some(a2), text)
                });
            }
            ID_SIMULATE => {
                let a_bg = a.clone();
                let o_bg = opts.clone();
                spawn_bg_task(hwnd, "Solving 9-config What-If Pareto Matrix (background)...", move || {
                    (None, simulate_ark_whatif_matrix(&a_bg, &o_bg))
                });
            }
            ID_EXPLAIN => {
                let a_bg = a.clone();
                let o_bg = opts.clone();
                spawn_bg_task(hwnd, "Computing Per-Setting Cost X-Ray (background)...", move || {
                    (None, explain_ark_plan_costs(&a_bg, &o_bg))
                });
            }
            ID_LIVE_CVARS => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                let txt = format_ark_live_console_presets(&plan, None);
                let rec_key = if plan.map_biome == crate::ark_boost_types::ArkMapBiome::AberrationCave
                    && plan.gameplay_profile == ArkGameplayProfile::Standard
                {
                    "cave"
                } else {
                    match plan.gameplay_profile {
                        ArkGameplayProfile::Pvp => "combat",
                        ArkGameplayProfile::BossRaid => "physics_combat",
                        ArkGameplayProfile::PveScenic => "scenic",
                        _ => "balanced",
                    }
                };
                let rec_txt = format_ark_live_console_presets(&plan, Some(rec_key));
                let clip_line = rec_txt
                    .lines()
                    .map(str::trim)
                    .rfind(|l| !l.is_empty() && !l.starts_with('[') && !l.starts_with('='))
                    .unwrap_or(txt.as_str());
                let copied = crate::ide_win32::set_clipboard_utf16(hwnd as crate::ide_win32::HWND, clip_line);
                let hdr = if copied {
                    format!("Copied recommended `{rec_key}` strip to clipboard:\n{clip_line}\n\n")
                } else {
                    String::new()
                };
                set_log(hwnd, &format!("{hdr}{txt}"));
            }
            ID_INI_DIFF => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                set_log(hwnd, &preview_ark_ini_diff(&a.config_dir, &plan));
            }
            ID_VENDOR_PARITY => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                set_log(hwnd, &audit_vendor_driver_parity(&a, &plan));
            }
            ID_LOAD_PROFILE => {
                let a_bg = a.clone();
                let p_bg = plan.clone();
                spawn_bg_task(hwnd, "Inspecting .utoc/CurseForge/Cache load profile (background)...", move || {
                    (None, format_ark_load_profile(&a_bg, &p_bg))
                });
            }
            ID_DOCTOR => {
                let a_bg = a.clone();
                let p_bg = plan.clone();
                spawn_bg_task(hwnd, "Running 16-signal Doctor check (background)...", move || {
                    (None, format_ark_diagnostic_report(&a_bg, &p_bg))
                });
            }
            ID_DIFF => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                set_log(hwnd, &format_ark_profile_diff(&plan));
            }
            ID_APPLY => {
                let cfg_dir = a.config_dir.clone();
                let p_bg = plan.clone();
                let mh_bg = opts.map_hint.clone();
                spawn_bg_task(hwnd, "Applying ArkBoost & pre-warming caches (background)...", move || {
                    match apply_ark_boost_to_dir(&cfg_dir, &p_bg, false) {
                        Ok(rep) => {
                            if p_bg.bandit_updates > 0 || p_bg.auto_bandit_delta != 0 || opts.auto_bandit {
                                crate::ue5_boost_stoch::set_ue5_bandit_applied_arm("ark", p_bg.bandit_arm_idx, p_bg.bandit_lumen_shift);
                            } else if crate::ue5_boost_stoch::Ue5SessionBandit::load_for_game("ark").updates > 0 {
                                crate::ue5_boost_stoch::set_ue5_bandit_applied_arm("ark", 2, 0);
                            }
                            let a2 = current_audit(true, false);
                            let pw = prewarm_ark_caches_for_map(&a2, None, mh_bg.as_deref());
                            let text = format!(
                                "APPLY_OK | {} settings written | backups=(E:{},G:{},S:{}) | ro_cleared={}\nConfig Dir: {}\nPrewarm   : {:.1} MB / {} files in {:.0} ms ({:.0} MB/s)\n\n{}",
                                rep.settings_written, rep.engine_backup, rep.gus_backup, rep.scalability_backup,
                                rep.readonly_cleared, rep.config_dir, pw.warmed_mb, pw.files_warmed,
                                pw.elapsed_ms, pw.throughput_mb_s, format_ark_plan(&p_bg)
                            );
                            (Some(a2), text)
                        }
                        Err(e) => (None, format!("APPLY_ERROR: {e}")),
                    }
                });
            }
            ID_LAUNCH => {
                if is_ark_running() {
                    TASK_GEN.fetch_add(1, Ordering::AcqRel);
                    set_log(hwnd, "LAUNCH_SKIP: ArkAscended.exe is already running.");
                } else {
                    let a_bg = a.clone();
                    let p_bg = plan.clone();
                    let mh_bg = opts.map_hint.clone();
                    spawn_bg_task(
                        hwnd,
                        "Stage-1 critical warm & launching ASA (Stage-2 overlapped)...",
                        move || {
                            let msg = match launch_ark_boosted_parallel(&a_bg, &p_bg, false, mh_bg.as_deref(), false) {
                                Ok(m) => m,
                                Err(e) => format!("LAUNCH_ERROR: {e}"),
                            };
                            (None, msg)
                        },
                    );
                }
            }
            ID_RESTORE => {
                let cfg_dir = a.config_dir.clone();
                spawn_bg_task(hwnd, "Restoring original configs (background)...", move || {
                    match restore_ark_configs(&cfg_dir, false) {
                        Ok(msg) => {
                            let a2 = current_audit(true, false);
                            (Some(a2), msg)
                        }
                        Err(e) => (None, format!("RESTORE_ERROR: {e}")),
                    }
                });
            }
            ID_GUARD => {
                let cfg_dir = a.config_dir.clone();
                let p_bg = plan.clone();
                spawn_bg_task(hwnd, "Checking & repairing config drift (background)...", move || {
                    match guard_ark_boost_config(&cfg_dir, &p_bg, false) {
                        Ok((dr, repaired)) => {
                            let msg = format!(
                                "DRIFT_GUARD | files={} | drifted={} | repaired={repaired}\nReasons: {:?}",
                                dr.files_present, dr.drifted, dr.reasons
                            );
                            if repaired {
                                (Some(current_audit(true, false)), msg)
                            } else {
                                (None, msg)
                            }
                        }
                        Err(e) => (None, format!("DRIFT_GUARD_ERROR: {e}")),
                    }
                });
            }
            ID_DGPU => {
                if let Some(exe) = a.game_exe.clone() {
                    spawn_bg_task(hwnd, "Pinning High-Performance dGPU (background)...", move || {
                        match set_windows_high_perf_gpu_pref(&exe) {
                            Ok(()) => {
                                let a2 = current_audit(true, false);
                                (Some(a2), format!("Pinned High-Performance dGPU for {}", exe.display()))
                            }
                            Err(e) => (None, format!("GPU_PREF_ERROR: {e}")),
                        }
                    });
                } else {
                    set_log(hwnd, "ArkAscended.exe not located — set --game-dir first.");
                }
            }
            ID_DX_PREFS => {
                if let Some(exe) = a.game_exe.clone() {
                    spawn_bg_task(hwnd, "Applying DX Flip/VRR prefs (background)...", move || {
                        match set_windows_dx_flip_vrr_prefs(&exe) {
                            Ok(()) => {
                                let a2 = current_audit(true, false);
                                (
                                    Some(a2),
                                    format!(
                                        "Enabled cross-vendor DirectX Flip-Model + VRR optimization (SwapEffectUpgradeEnable=1, VRROptimizeEnable=1) for:\n{}",
                                        exe.display()
                                    ),
                                )
                            }
                            Err(e) => (None, format!("DX_PREFS_ERROR: {e}")),
                        }
                    });
                } else {
                    set_log(hwnd, "ArkAscended.exe not located — set --game-dir first.");
                }
            }
            ID_NV_DRS => {
                let a_bg = a.clone();
                let p_bg = plan.clone();
                spawn_bg_task(
                    hwnd,
                    "Applying isolated per-app NVIDIA DRS profile (background)...",
                    move || {
                        let out = apply_ark_nvapi_drs_isolated(&a_bg, &p_bg);
                        (None, format!("=== Isolated Per-App NVIDIA DRS (ArkAscended.exe) ===\n{out}"))
                    },
                );
            }
            ID_DEFENDER => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                let out_dir = default_ark_boost_data_dir();
                match export_ark_defender_script(&out_dir, &a) {
                    Ok(path) => set_log(hwnd, &format!("Exported auditable Defender exclusion script:\n{path}")),
                    Err(e) => set_log(hwnd, &format!("DEFENDER_SCRIPT_ERROR: {e}")),
                }
            }
            ID_PREFLIGHT_ALL => {
                let a_bg = a.clone();
                spawn_bg_task(
                    hwnd,
                    "Running shared-device Pre-Flight All (OptiFlow + XPBD + Morton-23 + PGA3D + Data)...",
                    move || (None, run_ark_preflight_all(&a_bg).summary),
                );
            }
            ID_PREFLIGHT => {
                let a_bg = a.clone();
                spawn_bg_task(
                    hwnd,
                    "Running Multi-GPU & Optical Flow pre-flight benchmark (background)...",
                    move || (None, run_ark_multigpu_preflight(&a_bg).summary),
                );
            }
            ID_DATA_BENCH => {
                let a_bg = a.clone();
                spawn_bg_task(
                    hwnd,
                    "Running Data Efficiency / WOF entropy scan (background)...",
                    move || {
                        let pf = run_ark_data_preflight(&a_bg);
                        let mut msg = pf.summary;
                        if let Some(root) = a_bg
                            .game_root
                            .as_deref()
                            .or(a_bg.config_dir_exists.then_some(a_bg.config_dir.as_path()))
                        {
                            let scan = scan_ark_storage_entropy(root, 512);
                            msg.push('\n');
                            msg.push_str(&scan.summary);
                        }
                        (None, msg)
                    },
                );
            }
            ID_LOAD_BENCH => {
                let a_bg = a.clone();
                spawn_bg_task(
                    hwnd,
                    "Running 16 MiB storage & standby prefetch benchmark (background)...",
                    move || {
                        let lb = run_ark_load_bench(&a_bg);
                        let text = format!(
                            "=== ArkBoost Load & Physical Disk Benchmark ===\n\
                             Storage    : {} | QD={} | Fixture={} MiB\n\
                             Phys Disk  : ok={} | Seq={:.1} MB/s ({:.1} us) | Rand={:.1} MB/s ({:.1} us)\n\
                             Calibrated : Recommended QD={} | IoDispatcherBufferSizeKB={}\n\
                             Prefetch   : {:.1} MB/s (Win32 API hit={})\n\
                             Cached 256K: Seq={:.1} MB/s ({:.1} us) | Rand={:.1} MB/s ({:.1} us)\n\
                             Elapsed    : {:.1} ms\n\
                             Note       : {}",
                            lb.storage_kind, lb.storage_qd, lb.fixture_mb,
                            lb.phys_unbuffered_ok, lb.phys_seq_mb_s, lb.phys_seq_us_per_chunk,
                            lb.phys_rand_mb_s, lb.phys_rand_us_per_chunk,
                            lb.recommended_qd, lb.recommended_io_buf_kb,
                            lb.prefetch_mb_s, lb.prefetch_api_hit,
                            lb.seq_read_mb_s, lb.seq_us_per_chunk,
                            lb.rand_read_mb_s, lb.rand_us_per_chunk,
                            lb.elapsed_ms, lb.note
                        );
                        (None, text)
                    },
                );
            }
            ID_CACHE_REP => {
                spawn_bg_task(hwnd, "Scanning PSO / shader cache (background)...", move || {
                    let text = match repair_ark_shader_cache(&a, false, is_ark_running()) {
                        Ok(msg) => format!("{msg}\n\nTo archive & reset safely, run:\n  ark_boost repair-cache --apply"),
                        Err(e) => format!("CACHE_REPAIR_ERROR: {e}"),
                    };
                    (None, text)
                });
            }
            ID_DEVKIT => {
                TASK_GEN.fetch_add(1, Ordering::AcqRel);
                let out_dir = default_ark_boost_data_dir();
                match export_ark_devkit_hyperpath_plugin(&out_dir) {
                    Ok((root, n)) => set_log(
                        hwnd,
                        &format!("Exported {n} ARK DevKit / UE 5.5 HyperPath plugin files:\n{}\n\nSingle-Player / Unofficial DevKit modding only.", root.display()),
                    ),
                    Err(e) => set_log(hwnd, &format!("DEVKIT_EXPORT_ERROR: {e}")),
                }
            }
            ID_FG_COMPANION => {
                let a_bg = a.clone();
                let p_bg = plan.clone();
                spawn_bg_task(hwnd, "Running TSR Companion FG & Compute-RT verify (background)...", move || {
                    let live = is_ark_running();
                    let rep = crate::ue5_fg_companion::run_ue5_fg_companion_session(
                        &crate::ue5_fg_companion::Ue5FgCompanionConfig {
                            game_name: "ark".into(),
                            target_exe: "ArkAscended.exe".into(),
                            base_fps: p_bg.est_base_fps,
                            display_hz: a_bg.display_hz.round() as u32,
                            primary_gpu: a_bg.gpu_name.clone(),
                            secondary_gpu: a_bg.secondary_gpu_name.clone(),
                            ticks: 6,
                            interval_ms: if live { 16 } else { 0 },
                            verify_only: !live,
                            present_overlay: false,
                        },
                    );
                    (None, rep.summary)
                });
            }
            ID_SELFTEST => {
                spawn_bg_task(hwnd, "Running 14/14 self-test (background)...", || {
                    let msg = match run_ark_self_test() {
                        Ok(m) => m,
                        Err(e) => format!("SELF_TEST_FAIL: {e}"),
                    };
                    (None, msg)
                });
            }
            _ => {}
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_ARK_TASK_DONE => {
                let res = TASK_RESULT.lock().ok().and_then(|mut g| g.take());
                TASK_BUSY.store(false, Ordering::Release);
                if let Some((msg_gen, audit_opt, text)) = res {
                    if msg_gen == TASK_GEN.load(Ordering::Acquire) {
                        if let Some(a2) = audit_opt {
                            refresh_status(hwnd, &a2);
                        }
                        set_log(hwnd, &text);
                    }
                }
                return 0;
            }
            WM_COMMAND => {
                let code = (wp >> 16) & 0xFFFF;
                let id = wp & 0xFFFF;
                if code == BN_CLICKED {
                    handle_button(hwnd, id);
                    return 0;
                }
            }
            WM_SIZE => {
                let cw = (lp & 0xFFFF) as i32;
                let ch = ((lp >> 16) & 0xFFFF) as i32;
                if wp != 1 && cw > 0 && ch > 0 {
                    let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                    apply_layout(hwnd, cw, ch, dpi);
                }
                return 0;
            }
            WM_GETMINMAXINFO => {
                // SAFETY: lp points to MINMAXINFO provided by Windows.
                unsafe {
                    if lp != 0 {
                        let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                        let wa = active_monitor_work_area(hwnd);
                        let wa_w = (wa.right - wa.left).saturating_sub(20);
                        let wa_h = (wa.bottom - wa.top).saturating_sub(20);
                        let mmi = &mut *(lp as *mut ArkMinMaxInfo);
                        let min_x = scaled(760, dpi);
                        let min_y = scaled(480, dpi);
                        mmi.min_track_size.x = if wa_w > 0 { min_x.min(wa_w) } else { min_x };
                        mmi.min_track_size.y = if wa_h > 0 { min_y.min(wa_h) } else { min_y };
                        return 0;
                    }
                }
            }
            WM_DPICHANGED => {
                let new_dpi = (wp & 0xFFFF) as i32;
                if new_dpi >= 72 {
                    CUR_DPI.store(new_dpi as usize, Ordering::Relaxed);
                }
                // SAFETY: lp points to suggested RECT from Windows on WM_DPICHANGED.
                unsafe {
                    if lp != 0 {
                        let r = &*(lp as *const ArkRect);
                        // SWP_NOZORDER (0x0004) | SWP_NOACTIVATE (0x0010)
                        let _ = SetWindowPos(hwnd, null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, 0x0014);
                    }
                    let mut cr = ArkRect::default();
                    let _ = GetClientRect(hwnd, &mut cr);
                    let cur_dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                    let cw = cr.right - cr.left;
                    let ch = cr.bottom - cr.top;
                    if cw > 0 && ch > 0 && new_dpi >= 72 {
                        let font_dpi = super::compute_eff_dpi_x(cw, cur_dpi).min(super::compute_eff_dpi_y(ch, cur_dpi));
                        recreate_fonts_for_dpi(hwnd, font_dpi, cur_dpi);
                        apply_layout(hwnd, cw, ch, cur_dpi);
                    }
                }
                return 0;
            }
            WM_CLOSE => {
                // Fall through to DefWindowProcW -> DestroyWindow -> WM_DESTROY
                // so owned GDI fonts and icons are freed deterministically before PostQuitMessage.
            }
            WM_DESTROY => {
                // Defer worker join & GDI/Icon destruction until after the message loop exits so UI never deadlocks.
                IS_CLOSING.store(true, Ordering::Release);
                H_MAIN.store(0, Ordering::Relaxed);
                // SAFETY: posts WM_QUIT to exit message loop cleanly.
                unsafe { PostQuitMessage(0); }
                return 0;
            }
            _ => {}
        }
        // SAFETY: forwards unhandled messages to Windows default procedure.
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    pub fn stop_other_ark_boost_instances() -> usize {
        let cls = to_wide(WIN_CLS_NAME);
        // SAFETY: finds existing ArkBoost window and sends WM_CLOSE.
        unsafe {
            let h = FindWindowW(cls.as_ptr(), null());
            if !h.is_null() {
                let _ = PostMessageW(h, WM_CLOSE, 0, 0);
                return 1;
            }
        }
        0
    }

    fn create_child(
        parent: HWND,
        class: &str,
        text: &str,
        style: u32,
        id: usize,
        inst: *mut c_void,
        font: *mut c_void,
    ) -> HWND {
        // SAFETY: creates child control owned by parent.
        unsafe {
            let h = CreateWindowExW(
                0,
                to_wide(class).as_ptr(),
                to_wide(text).as_ptr(),
                WS_CHILD | WS_VISIBLE | style,
                0, 0, 100, 24,
                parent,
                id as *mut c_void,
                inst,
                null_mut(),
            );
            if !h.is_null() && !font.is_null() {
                let _ = SendMessageW(h, WM_SETFONT, font as usize, 1);
            }
            h
        }
    }

    pub fn run_gui(opts: super::ArkGuiInitOpts) -> Result<(), String> {
        if let Ok(mut m) = SEL_MODE.lock() { *m = opts.mode; }
        if let Ok(mut p) = SEL_POLICY.lock() { *p = opts.policy; }
        if let Ok(mut u) = SEL_UPSCALER.lock() { *u = opts.upscaler; }
        if let Ok(mut fg) = SEL_FG.lock() { *fg = opts.fg_mode; }
        if let Ok(mut lm) = SEL_LUMEN.lock() { *lm = opts.lumen_q; }
        SEL_FEATURE_MODE.store(
            if opts.keep_all_on { 1 } else if opts.respect_ingame { 2 } else { 0 },
            Ordering::Relaxed,
        );
        if let Ok(mut c) = SEL_CLOUDS.lock() { *c = opts.clouds; }
        if let Ok(mut f) = SEL_FOG.lock() { *f = opts.fog; }
        if let Ok(mut it) = SEL_INTERACT.lock() { *it = opts.interactions; }
        *lock_rec(&SEL_PHYSICS) = opts.physics_override;
        *lock_rec(&SEL_ASYNC_PHYSICS) = opts.async_physics_override;
        *lock_rec(&SEL_RT_MODE) = opts.rt_mode;
        SEL_TSR_TURBO.store(opts.tsr_turbo, Ordering::Relaxed);
        SEL_AUTO_BANDIT.store(opts.auto_bandit, Ordering::Relaxed);
        *lock_rec(&SEL_BIAS) = opts.quality_bias;
        SEL_BIAS_EXPLICIT.store(opts.bias_explicit, Ordering::Relaxed);
        *lock_rec(&SEL_PROFILE) = opts.profile;
        *lock_rec(&MAP_HINT_OV) = opts.map_hint;
        SEL_GPU.store(opts.gpu_idx.map(|v| v as usize).unwrap_or(usize::MAX), Ordering::Relaxed);
        SEL_DISP.store(opts.disp_idx.map(|v| v as usize).unwrap_or(usize::MAX), Ordering::Relaxed);
        SEL_FAST_LOAD.store(opts.fast_load, Ordering::Relaxed);
        *lock_rec(&GAME_DIR_OV) = opts.game_dir;
        *lock_rec(&CFG_DIR_OV) = opts.config_dir;
        *lock_rec(&CACHED_AUDIT) = None;
        *lock_rec(&TASK_RESULT) = None;
        TASK_BUSY.store(false, Ordering::Release);
        IS_CLOSING.store(false, Ordering::Release);
        enable_dpi_v2();

        // SAFETY: detach console only if this process is its sole owner.
        unsafe {
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 {
                let _ = FreeConsole();
            }
            let hr_co = CoInitializeEx(null_mut(), 0x2);
            let co_ok = hr_co == 0 || hr_co == 1;
            let inst = GetModuleHandleW(null());

            let cls_w = to_wide(WIN_CLS_NAME);
            // Single-instance check: focus existing window instead of opening a duplicate.
            let existing = FindWindowW(cls_w.as_ptr(), null());
            if !existing.is_null() {
                let _ = ShowWindow(existing, SW_RESTORE);
                let _ = SetForegroundWindow(existing);
                if co_ok { CoUninitialize(); }
                return Ok(());
            }

            let icon_path = std::env::current_exe()
                .ok()
                .and_then(|e| e.parent().map(|d| d.join("ArkBoost.ico")));
            let icon = icon_path
                .filter(|p| p.is_file())
                .map(|p| LoadImageW(null_mut(), to_wide(&p.to_string_lossy()).as_ptr(), 1, 32, 32, 0x10))
                .unwrap_or(null_mut());
            H_ICON.store(icon as usize, Ordering::Relaxed);

            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0003,
                lpfnWndProc: wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: inst,
                hIcon: icon,
                hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: 16 as *mut c_void, // COLOR_BTNFACE + 1
                lpszMenuName: null(),
                lpszClassName: cls_w.as_ptr(),
                hIconSm: icon,
            };
            let _ = RegisterClassExW(&wc);

            let mut wa = ArkRect::default();
            let _ = SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut ArkRect).cast(), 0);
            let wa_w = wa.right - wa.left;
            let wa_h = wa.bottom - wa.top;
            let (sw, sh) = if wa_w > 0 && wa_h > 0 {
                (wa_w, wa_h)
            } else {
                (GetSystemMetrics(0).max(800), GetSystemMetrics(1).max(600))
            };
            let ww = BASE_W.min((sw - 20).max(400));
            let wh = BASE_H.min((sh - 20).max(320));
            let wx = wa.left + ((sw - ww) / 2).max(0);
            let wy = wa.top + ((sh - wh) / 2).max(0);

            let title = format!("ArkBoost v{ARK_BOOST_VERSION} — ARK: Survival Ascended (OptiFlow + HyperPath + Physics + Data)");
            let hwnd = CreateWindowExW(
                0, cls_w.as_ptr(), to_wide(&title).as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                if wa_w > 0 && wa_h > 0 { wx } else { CW_USEDEFAULT },
                if wa_w > 0 && wa_h > 0 { wy } else { CW_USEDEFAULT },
                ww, wh, null_mut(), null_mut(), inst, null_mut(),
            );
            if hwnd.is_null() {
                let _ = UnregisterClassW(cls_w.as_ptr(), inst);
                let ic = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void;
                if !ic.is_null() { let _ = DestroyIcon(ic); }
                if co_ok { CoUninitialize(); }
                return Err("Failed to create ArkBoost Win32 window".into());
            }
            H_MAIN.store(hwnd as usize, Ordering::Relaxed);

            let dpi = get_window_dpi(hwnd);
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            if dpi != 96 {
                let wa2 = active_monitor_work_area(hwnd);
                let wa2_w = wa2.right - wa2.left;
                let wa2_h = wa2.bottom - wa2.top;
                let (sw2, sh2) = if wa2_w > 0 && wa2_h > 0 { (wa2_w, wa2_h) } else { (sw, sh) };
                let s_ww = scaled(BASE_W, dpi).min((sw2 - 20).max(400));
                let s_wh = scaled(BASE_H, dpi).min((sh2 - 20).max(320));
                let s_wx = wa2.left + ((sw2 - s_ww) / 2).max(0);
                let s_wy = wa2.top + ((sh2 - s_wh) / 2).max(0);
                let _ = MoveWindow(hwnd, s_wx, s_wy, s_ww, s_wh, 1);
            }

            let ui_font = CreateFontW(-scaled(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-scaled(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_font as usize, Ordering::Relaxed);
            H_FONT_MONO.store(mono_font as usize, Ordering::Relaxed);
            CUR_UI_FONT_DPI.store(dpi as usize, Ordering::Relaxed);

            let _ = create_child(hwnd, "STATIC", "Probing hardware...", 0, ID_STATUS_LBL, inst, ui_font);
            let buttons: &[(usize, &str)] = &[
                (ID_MODE_AUTO, "Auto"),
                (ID_MODE_1TF_EPIC, "1-2TF Epic"),
                (ID_MODE_1TF_FPS, "1-2TF FPS"),
                (ID_MODE_BAL, "Balanced"),
                (ID_MODE_EPIC, "Epic"),
                (ID_MODE_BEYOND, "35+TF Beyond-Epic"),
                (ID_MODE_4K30, "4K30 HDR"),
                (ID_POLICY, "Policy: BattlEye-Safe"),
                (ID_UPSCALER, "Upscaler: TSR"),
                (ID_LUMEN, "Lumen: Auto"),
                (ID_FG, "FG: Auto"),
                (ID_GPU_CYC, "Cycle GPU"),
                (ID_DISP_CYC, "Cycle Display"),
                (ID_ROOFLINE, "Live Roofline"),
                (ID_APPLY, "Apply Boost"),
                (ID_DOCTOR, "Doctor (16-Check)"),
                (ID_DIFF, "Profile Diff"),
                (ID_SIMULATE, "What-If Matrix"),
                (ID_LAUNCH, "Pre-Warm + Launch"),
                (ID_RESTORE, "Restore Original"),
                (ID_AUDIT, "Refresh Audit"),
                (ID_GUARD, "Drift Guard"),
                (ID_DGPU, "Pin High-Perf"),
                (ID_NV_DRS, "NVIDIA DRS"),
                (ID_DEFENDER, "Defender Script"),
                (ID_SELFTEST, "Self-Test"),
                (ID_PREFLIGHT_ALL, "Pre-Flight All"),
                (ID_PREFLIGHT, "Multi-GPU Bench"),
                (ID_DATA_BENCH, "Data / WOF Scan"),
                (ID_LOAD_BENCH, "Load Bench"),
                (ID_CACHE_REP, "Repair PSO Cache"),
                (ID_DEVKIT, "Export DevKit Mod"),
                (ID_KEEP_ALL, "Features: Auto"),
                (ID_CLOUDS, "Clouds: Auto"),
                (ID_FOG, "Fog: Auto"),
                (ID_INTERACT, "Interact: Auto"),
                (ID_PHYSICS, "Physics: Auto"),
                (ID_BIAS, "Bias: Balanced"),
                (ID_DX_PREFS, "DX Flip/VRR"),
                (ID_PROFILE, "Profile: Standard"),
                (ID_EXPLAIN, "Cost X-Ray"),
                (ID_LIVE_CVARS, "Live Console CVars"),
                (ID_INI_DIFF, "INI Dry-Run Diff"),
                (ID_VENDOR_PARITY, "Driver / Upscaler"),
                (ID_LOAD_PROFILE, "Load && Mod Profile"),
                (ID_RT_MODE, "RTMode: Auto"),
                (ID_TSR_TURBO, "TurboTSR: OFF"),
                (ID_AUTO_BANDIT, "AutoBandit: OFF"),
                (ID_FG_COMPANION, "1-Click FG Companion (Verify/Live)"),
            ];
            for &(id, lbl) in buttons {
                let _ = create_child(hwnd, "BUTTON", lbl, WS_TABSTOP, id, inst, ui_font);
            }
            let log = create_child(
                hwnd,
                "EDIT",
                "",
                WS_TABSTOP | WS_BORDER | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY,
                ID_LOG,
                inst,
                mono_font,
            );
            if !log.is_null() {
                let _ = SendMessageW(log, EM_SETLIMITTEXT, 524_288, 0);
            }

            let mut cr = ArkRect::default();
            let _ = GetClientRect(hwnd, &mut cr);
            apply_layout(hwnd, (cr.right - cr.left).max(400), (cr.bottom - cr.top).max(300), dpi);
            let _ = ShowWindow(hwnd, 5); // SW_SHOW
            let _ = UpdateWindow(hwnd);
            spawn_bg_task(hwnd, "Running initial hardware & ASA host audit...", move || {
                let a = current_audit(true, false);
                let opts0 = cur_solve_opts_for(&a);
                let mut p = solve_ark_boost_plan_opts(&a, &opts0);
                apply_ark_fast_load_override(&mut p, SEL_FAST_LOAD.load(Ordering::Relaxed));
                let txt = format!("{}\n{}", format_ark_audit(&a), format_ark_plan(&p));
                (Some(a), txt)
            });

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                if IsDialogMessageW(hwnd, &mut msg) == 0 {
                    let _ = TranslateMessage(&msg);
                    let _ = DispatchMessageW(&msg);
                }
            }
            if let Some(jh) = lock_rec(&WORKER_HANDLE).take() {
                let _ = jh.join();
            }
            let f1 = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void;
            if !f1.is_null() { let _ = DeleteObject(f1); }
            let f2 = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void;
            if !f2.is_null() { let _ = DeleteObject(f2); }
            let ic = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void;
            if !ic.is_null() { let _ = DestroyIcon(ic); }
            let _ = UnregisterClassW(cls_w.as_ptr(), inst);
            if co_ok { CoUninitialize(); }
        }
        Ok(())
    }
}

#[cfg(windows)]
pub fn run_ark_boost_gui_with_opts(opts: ArkGuiInitOpts) -> Result<(), String> {
    win_gui::run_gui(opts)
}

#[cfg(windows)]
pub fn run_ark_boost_gui(
    game_dir: Option<std::path::PathBuf>,
    config_dir: Option<std::path::PathBuf>,
) -> Result<(), String> {
    win_gui::run_gui(ArkGuiInitOpts {
        game_dir,
        config_dir,
        ..ArkGuiInitOpts::default()
    })
}

#[cfg(windows)]
pub fn stop_other_ark_boost_instances() -> usize {
    win_gui::stop_other_ark_boost_instances()
}

#[cfg(not(windows))]
pub fn run_ark_boost_gui_with_opts(_opts: ArkGuiInitOpts) -> Result<(), String> {
    Err("ArkBoost Win32 GUI is only available on Windows.".into())
}

#[cfg(not(windows))]
pub fn run_ark_boost_gui(
    _game_dir: Option<std::path::PathBuf>,
    _config_dir: Option<std::path::PathBuf>,
) -> Result<(), String> {
    Err("ArkBoost Win32 GUI is only available on Windows.".into())
}

#[cfg(not(windows))]
pub fn stop_other_ark_boost_instances() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::{clip_log_utf8_crlf, compute_eff_dpi_x};

    #[test]
    fn clip_log_utf8_crlf_never_panics_on_multibyte_boundary() {
        let s = "ab—cd×ef\ngh";
        for lim in 0..=s.len() + 4 {
            let out = clip_log_utf8_crlf(s, lim);
            assert!(out.len() <= lim);
            assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        }
        let exact = clip_log_utf8_crlf("ab—cd", 4);
        assert_eq!(exact, "ab");
    }

    #[test]
    fn responsive_dpi_x_fits_rightmost_controls_across_64bit_displays() {
        for (cw, dpi) in [(1260, 144), (1346, 120), (948, 96), (1900, 96), (3820, 192)] {
            let ex = compute_eff_dpi_x(cw, dpi);
            let right_edge = ((934i64 * ex as i64) / 96).max(1) as i32;
            assert!(
                right_edge <= cw,
                "control clipped at cw={cw} dpi={dpi}: right={right_edge}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn ark_layout_fits_bounds_and_has_zero_overlaps() {
        let lay = super::win_gui::LAYOUT;
        for &(id, x, y, w, h) in lay {
            assert!(x >= 14 && y >= 12 && w > 0 && h > 0, "bad rect id={id}");
            assert!(x + w <= 934, "id={id} right={} > 934", x + w);
            assert!(y + h <= 326, "id={id} bottom={} overlaps log area", y + h);
        }
        for i in 0..lay.len() {
            let (id1, x1, y1, w1, h1) = lay[i];
            for &(id2, x2, y2, w2, h2) in &lay[i + 1..] {
                let ox = x1 < x2 + w2 && x2 < x1 + w1;
                let oy = y1 < y2 + h2 && y2 < y1 + h1;
                assert!(!(ox && oy), "overlap between {id1} and {id2}");
            }
        }
    }
}

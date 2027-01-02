//! WukongBoost v3.5.0 — Lightweight Console-Free Per-Monitor DPI v2 Win32 Dashboard.
//!
//! Async worker thread (`catch_unwind` + `TASK_GEN` stale-result guard), mutex poison recovery,
//! `WS_TABSTOP` + `IsDialogMessageW`, `WS_CLIPCHILDREN`, hidden create then `ShowWindow(SW_SHOW)`,
//! single-relayout `WM_DPICHANGED`, deferred GDI/icon teardown + `UnregisterClassW`, CRLF-safe log.
//! `fan_out = 4`: `crate::ide_win32`, `crate::wukong_boost_core`,
//! `crate::wukong_boost_opt`, `crate::wukong_boost_runtime`.

use crate::wukong_boost_core::WbSolveOpts;

#[derive(Clone, Debug, Default)]
pub struct WbGuiInitOpts {
    pub opts: WbSolveOpts,
    pub gpu_idx: Option<u32>,
    pub disp_idx: Option<u32>,
    pub config_dir: Option<std::path::PathBuf>,
    pub game_dir: Option<std::path::PathBuf>,
}

#[cfg(windows)]
mod win_gui {
    use super::WbGuiInitOpts;
    use std::ffi::c_void;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::ide_win32::{to_wide, HWND, LPARAM, LRESULT, MSG, WNDCLASSEXW, WPARAM};
    use crate::wukong_boost_core::{
        apply_wb_host_overrides, default_wukong_boost_data_dir, explain_wukong_plan_costs,
        format_scrubbed_diagnostic_report, format_wukong_audit, format_wukong_load_profile,
        format_wukong_plan, probe_wukong_host_with_options, run_wb_load_bench_full,
        set_windows_dx_flip_vrr_prefs, set_windows_high_perf_gpu_pref,
        simulate_wukong_whatif_matrix, solve_wukong_boost_plan_opts, WbChapterScene,
        WbFeatureToggle, WbFrameGenMode, WbFullRtLevel, WbGameplayProfile, WbLumenQuality,
        WbPhysicsTier, WbQualityBias, WbRtMode, WbSolveOpts, WukongBoostMode, WukongHostAudit,
        WukongUpscaler, WUKONG_BOOST_VERSION,
    };
    use crate::wukong_boost_opt::{
        apply_wb_nvapi_drs_isolated, apply_wukong_boost_to_dir,
        export_wukong_devkit_hyperpath_plugin, format_wukong_live_console_presets,
        format_wukong_profile_diff, guard_wukong_boost_config, preview_wukong_ini_diff,
        repair_wukong_shader_cache_guarded, restore_wukong_configs, run_d3d11_roofline_sustained,
        run_wukong_combined_preflight, run_wukong_doctor, run_wukong_physics_preflight,
        verify_wb_s3_clarity_d3d11,
    };
    use crate::wukong_boost_runtime::{
        audit_wukong_storage_efficiency, backup_wukong_saves_pzr1, enable_per_monitor_dpi_v2,
        export_wb_sys_hygiene_script, export_wb_wof_compression_script,
        export_wukong_defender_script, format_wukong_storage_audit, govern_wukong_once,
        is_wukong_running, launch_wukong_boosted_parallel, prewarm_wukong_caches,
        resolve_wukong_saves_dir, restore_wukong_saves_pzr1, run_wb_data_preflight,
        scan_wb_storage_entropy,
    };

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_CLIPCHILDREN: u32 = 0x0200_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_TABSTOP: u32 = 0x0001_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_READONLY: u32 = 0x0800;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_DPICHANGED: u32 = 0x02E0;
    const WM_COMMAND: u32 = 0x0111;
    const WM_WB_TASK_DONE: u32 = 0x8000 + 42;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const WM_SETFONT: u32 = 0x0030;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const BN_CLICKED: usize = 0;
    const SW_SHOW: i32 = 5;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;

    const ID_MODE_AUTO: usize = 101;
    const ID_MODE_1TF: usize = 102;
    const ID_MODE_2TF: usize = 103;
    const ID_MODE_BAL: usize = 104;
    const ID_MODE_QUAL: usize = 105;
    const ID_MODE_4K30: usize = 106;

    const ID_APPLY: usize = 201;
    const ID_AUDIT: usize = 202;
    const ID_PREWARM: usize = 203;
    const ID_LAUNCH: usize = 204;
    const ID_GUARD: usize = 205;
    const ID_GOVERN: usize = 206;
    const ID_STORAGE: usize = 207;
    const ID_DEFENDER: usize = 208;
    const ID_RESTORE: usize = 209;
    const ID_ROOFLINE: usize = 210;
    const ID_DGPU: usize = 211;
    const ID_DOCTOR: usize = 212;
    const ID_DIFF: usize = 213;
    const ID_CACHE_REP: usize = 214;
    const ID_NV_DRS: usize = 215;
    const ID_REPORT: usize = 216;
    const ID_LIVE_VER: usize = 217;
    const ID_UPSCALER: usize = 218;
    const ID_GPU_SEL: usize = 219;
    const ID_DISP_SEL: usize = 220;
    // v3.0.0 controls
    const ID_PROFILE: usize = 221;
    const ID_BIAS: usize = 222;
    const ID_PHYSICS: usize = 223;
    const ID_FULL_RT: usize = 224;
    const ID_DX_PREFS: usize = 225;
    const ID_DIFF_INI: usize = 226;
    const ID_EXPLAIN: usize = 227;
    const ID_SIMULATE: usize = 228;
    const ID_PREFLIGHT: usize = 229;
    const ID_LOAD_BENCH: usize = 230;
    const ID_BACKUP_SAVES: usize = 231;
    const ID_SCRIPTS: usize = 232;
    // v3.1.0 parity controls
    const ID_LUMEN: usize = 233;
    const ID_FG: usize = 234;
    const ID_CHAPTER: usize = 235;
    const ID_KEEP_ALL: usize = 236;
    const ID_RESPECT_IG: usize = 237;
    const ID_FAST_LOAD: usize = 238;
    const ID_DATA_BENCH: usize = 239;
    const ID_LOAD_PROFILE: usize = 240;
    const ID_RESTORE_SAVES: usize = 241;
    const ID_EXPORT_DEVKIT: usize = 242;
    // v3.3.0 physics controls
    const ID_ASYNC_PHYS: usize = 243;
    const ID_CLOTH: usize = 244;
    const ID_PHYS_BENCH: usize = 245;
    const ID_LIVE_CVARS: usize = 246;
    // v3.6.1 smoothness, RT replacement & FG companion controls
    const ID_RT_MODE: usize = 247;
    const ID_TSR_TURBO: usize = 248;
    const ID_AUTO_BANDIT: usize = 249;
    const ID_FG_COMPANION: usize = 250;

    const ID_LOG: usize = 300;
    const ID_MODE_LBL: usize = 301;

    /// Logical 96-DPI layout table (non-overlapping inside 920x768 window).
    pub(super) const WB_LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_MODE_LBL,     14,  10, 880, 20),
        (ID_MODE_AUTO,    14,  34, 140, 25),
        (ID_MODE_1TF,    162,  34, 140, 25),
        (ID_MODE_2TF,    310,  34, 140, 25),
        (ID_MODE_BAL,    458,  34, 140, 25),
        (ID_MODE_QUAL,   606,  34, 140, 25),
        (ID_MODE_4K30,   754,  34, 140, 25),
        (ID_APPLY,        14,  65, 288, 25),
        (ID_ROOFLINE,    310,  65, 140, 25),
        (ID_DOCTOR,      458,  65, 140, 25),
        (ID_DIFF,        606,  65, 140, 25),
        (ID_LAUNCH,      754,  65, 140, 25),
        (ID_AUDIT,        14,  96, 140, 25),
        (ID_PREWARM,     162,  96, 140, 25),
        (ID_GUARD,       310,  96, 140, 25),
        (ID_DGPU,        458,  96, 140, 25),
        (ID_NV_DRS,      606,  96, 140, 25),
        (ID_LIVE_VER,    754,  96, 140, 25),
        (ID_GOVERN,       14, 127, 170, 25),
        (ID_STORAGE,     192, 127, 170, 25),
        (ID_CACHE_REP,   370, 127, 170, 25),
        (ID_DEFENDER,    548, 127, 170, 25),
        (ID_REPORT,      726, 127, 168, 25),
        (ID_PROFILE,      14, 158, 164, 25),
        (ID_BIAS,        186, 158, 142, 25),
        (ID_PHYSICS,     336, 158, 150, 25),
        (ID_FULL_RT,     494, 158, 134, 25),
        (ID_DX_PREFS,    636, 158, 124, 25),
        (ID_UPSCALER,    768, 158, 126, 25),
        (ID_DIFF_INI,     14, 189, 114, 25),
        (ID_EXPLAIN,     136, 189, 114, 25),
        (ID_SIMULATE,    258, 189, 118, 25),
        (ID_PREFLIGHT,   384, 189, 128, 25),
        (ID_LOAD_BENCH,  520, 189, 118, 25),
        (ID_BACKUP_SAVES,646, 189, 122, 25),
        (ID_SCRIPTS,     776, 189, 118, 25),
        (ID_LUMEN,        14, 220, 120, 25),
        (ID_FG,          142, 220, 124, 25),
        (ID_CHAPTER,     274, 220, 140, 25),
        (ID_KEEP_ALL,    422, 220, 104, 25),
        (ID_RESPECT_IG,  534, 220, 112, 25),
        (ID_FAST_LOAD,   654, 220, 106, 25),
        (ID_DATA_BENCH,  768, 220, 126, 25),
        (ID_RESTORE,      14, 251, 206, 25),
        (ID_LOAD_PROFILE,228, 251, 104, 25),
        (ID_RESTORE_SAVES,340, 251, 112, 25),
        (ID_EXPORT_DEVKIT,460, 251, 110, 25),
        (ID_GPU_SEL,     578, 251, 156, 25),
        (ID_DISP_SEL,    742, 251, 152, 25),
        (ID_ASYNC_PHYS,   14, 282, 164, 25),
        (ID_CLOTH,       186, 282, 150, 25),
        (ID_PHYS_BENCH,  344, 282, 268, 25),
        (ID_LIVE_CVARS,  620, 282, 274, 25),
        (ID_RT_MODE,      14, 313, 214, 25),
        (ID_TSR_TURBO,   236, 313, 160, 25),
        (ID_AUTO_BANDIT, 404, 313, 174, 25),
        (ID_FG_COMPANION,586, 313, 308, 25),
    ];

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct WbRect { left: i32, top: i32, right: i32, bottom: i32 }

    #[repr(C)]
    struct WbMonitorInfo { cb_size: u32, rc_monitor: WbRect, rc_work: WbRect, dw_flags: u32 }

    #[repr(C)]
    struct WbPoint { x: i32, y: i32 }

    #[repr(C)]
    struct WbMinMaxInfo {
        pt_reserved: WbPoint, pt_max_size: WbPoint, pt_max_position: WbPoint,
        pt_min_track_size: WbPoint, pt_max_track_size: WbPoint,
    }

    const WM_GETMINMAXINFO: u32 = 0x0024;
    const MONITOR_DEFAULTTONEAREST: u32 = 2;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn UnregisterClassW(cls: *const u16, inst: *mut c_void) -> i32;
        fn CreateWindowExW(
            ex: u32, cls: *const u16, name: *const u16, style: u32,
            x: i32, y: i32, w: i32, h: i32, parent: HWND, menu: *mut c_void,
            inst: *mut c_void, param: *mut c_void,
        ) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn GetMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32) -> i32;
        fn IsDialogMessageW(dlg: HWND, msg: *mut MSG) -> i32;
        fn TranslateMessage(msg: *const MSG) -> i32;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> i32;
        fn PostQuitMessage(code: i32);
        fn ShowWindow(hwnd: HWND, cmd: i32) -> i32;
        fn FindWindowW(cls: *const u16, title: *const u16) -> HWND;
        fn SetForegroundWindow(hwnd: HWND) -> i32;
        fn SetWindowTextW(hwnd: HWND, text: *const u16) -> i32;
        fn SendMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        fn GetDlgItem(hwnd: HWND, id: i32) -> HWND;
        fn LoadCursorW(inst: *mut c_void, name: *const u16) -> *mut c_void;
        fn LoadImageW(inst: *mut c_void, name: *const u16, ty: u32, cx: i32, cy: i32, load: u32) -> *mut c_void;
        fn DestroyIcon(h_icon: *mut c_void) -> i32;
        fn GetSystemMetrics(idx: i32) -> i32;
        fn SystemParametersInfoW(action: u32, param: u32, pv: *mut c_void, winini: u32) -> i32;
        fn GetClientRect(hwnd: HWND, rect: *mut WbRect) -> i32;
        fn SetFocus(hwnd: HWND) -> HWND;
        fn MonitorFromRect(rc: *const WbRect, flags: u32) -> *mut c_void;
        fn MonitorFromWindow(hwnd: HWND, flags: u32) -> *mut c_void;
        fn GetMonitorInfoW(hmon: *mut c_void, mi: *mut WbMonitorInfo) -> i32;
        fn AdjustWindowRectEx(rc: *mut WbRect, style: u32, menu: i32, ex_style: u32) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateFontW(
            h: i32, w: i32, esc: i32, ori: i32, wt: i32, it: u32, ul: u32, st: u32,
            cs: u32, op: u32, cp: u32, q: u32, pf: u32, face: *const u16,
        ) -> *mut c_void;
        fn DeleteObject(obj: *mut c_void) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoUninitialize();
    }

    static H_MAIN: AtomicUsize = AtomicUsize::new(0);
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_MODE_LBL: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);
    static CUR_MODE: AtomicUsize = AtomicUsize::new(0);
    static CUR_UPSCALER: AtomicUsize = AtomicUsize::new(0);
    static CUR_PROFILE: AtomicUsize = AtomicUsize::new(0);
    static CUR_BIAS: AtomicUsize = AtomicUsize::new(0);
    static CUR_PHYSICS: AtomicUsize = AtomicUsize::new(0);
    static CUR_FULL_RT: AtomicUsize = AtomicUsize::new(0);
    static CUR_LUMEN: AtomicUsize = AtomicUsize::new(0);
    static CUR_FG: AtomicUsize = AtomicUsize::new(0);
    static CUR_CHAPTER: AtomicUsize = AtomicUsize::new(0);
    static CUR_CLOTH: AtomicUsize = AtomicUsize::new(0);
    static CUR_ASYNC_PHYS: AtomicUsize = AtomicUsize::new(0);
    static CUR_KEEP_ALL: AtomicBool = AtomicBool::new(false);
    static CUR_RESPECT_IG: AtomicBool = AtomicBool::new(false);
    static CUR_FAST_LOAD: AtomicBool = AtomicBool::new(false);
    static CUR_RT_MODE: AtomicUsize = AtomicUsize::new(0);
    static CUR_TSR_TURBO: AtomicBool = AtomicBool::new(false);
    static CUR_AUTO_BANDIT: AtomicBool = AtomicBool::new(false);
    static CUR_FOG: AtomicUsize = AtomicUsize::new(0);
    static CUR_HAIR: AtomicUsize = AtomicUsize::new(0);
    static INIT_CFG_DIR: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);
    static INIT_GAME_DIR: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);
    static GOV_PREV_IO: Mutex<Option<(u64, std::time::Instant)>> = Mutex::new(None);
    static CUR_GPU_IDX: AtomicIsize = AtomicIsize::new(-1);
    static CUR_DISP_IDX: AtomicIsize = AtomicIsize::new(-1);
    static TASK_GEN: AtomicU64 = AtomicU64::new(0);
    static TASK_BUSY: AtomicBool = AtomicBool::new(false);
    static IS_CLOSING: AtomicBool = AtomicBool::new(false);
    static WORKER_HANDLE: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
    static AUDIT_CACHE: Mutex<Option<WukongHostAudit>> = Mutex::new(None);
    static TASK_RESULT: Mutex<Option<(u64, String, Option<WukongHostAudit>)>> = Mutex::new(None);

    fn lock_rec<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn wb_sc(px: i32, dpi: i32) -> i32 { (px * dpi + 48) / 96 }

    fn wb_mode_from_idx(idx: usize) -> WukongBoostMode {
        match idx % 6 {
            1 => WukongBoostMode::Ultra1Tflop,
            2 => WukongBoostMode::Budget2Tflop,
            3 => WukongBoostMode::Balanced,
            4 => WukongBoostMode::Quality,
            5 => WukongBoostMode::Hdr4k30,
            _ => WukongBoostMode::Auto,
        }
    }
    fn wb_upscaler_opt(idx: usize) -> (WukongUpscaler, bool) {
        match idx % 5 {
            1 => (WukongUpscaler::Tsr, true),
            2 => (WukongUpscaler::Fsr, true),
            3 => (WukongUpscaler::Xess, true),
            4 => (WukongUpscaler::Dlss, true),
            _ => (WukongUpscaler::Tsr, false),
        }
    }
    fn wb_bias_opt(idx: usize) -> (WbQualityBias, bool) {
        match idx % 4 {
            1 => (WbQualityBias::Balanced, true),
            2 => (WbQualityBias::Quality, true),
            3 => (WbQualityBias::Performance, true),
            _ => (WbQualityBias::Balanced, false),
        }
    }
    fn wb_physics_from_idx(idx: usize) -> Option<WbPhysicsTier> {
        match idx % 4 { 1 => Some(WbPhysicsTier::CompactUma), 2 => Some(WbPhysicsTier::BalancedParallel), 3 => Some(WbPhysicsTier::FlagshipHighRate), _ => None }
    }
    fn wb_rt_from_idx(idx: usize) -> Option<WbFullRtLevel> {
        match idx % 5 { 1 => Some(WbFullRtLevel::Off), 2 => Some(WbFullRtLevel::Low), 3 => Some(WbFullRtLevel::Medium), 4 => Some(WbFullRtLevel::High), _ => None }
    }
    fn wb_lumen_from_idx(idx: usize) -> WbLumenQuality {
        match idx % 5 { 1 => WbLumenQuality::Perf, 2 => WbLumenQuality::Balanced, 3 => WbLumenQuality::Quality, 4 => WbLumenQuality::Ultra, _ => WbLumenQuality::Auto }
    }
    fn wb_fg_from_idx(idx: usize) -> WbFrameGenMode {
        match idx % 5 { 1 => WbFrameGenMode::Off, 2 => WbFrameGenMode::DlssG, 3 => WbFrameGenMode::Fsr3Fg, 4 => WbFrameGenMode::DualGpuOptiFlow, _ => WbFrameGenMode::Auto }
    }
    fn wb_chapter_from_idx(idx: usize) -> WbChapterScene {
        match idx % 7 {
            1 => WbChapterScene::Ch1BlackWindForest, 2 => WbChapterScene::Ch2YellowWind,
            3 => WbChapterScene::Ch3NewWestSnow, 4 => WbChapterScene::Ch4WebbedHollow,
            5 => WbChapterScene::Ch5FlamingMountains, 6 => WbChapterScene::Ch6MountHuaguo,
            _ => WbChapterScene::Auto,
        }
    }

    fn wb_rt_mode_from_idx(idx: usize) -> WbRtMode {
        match idx % 3 { 1 => WbRtMode::SoftwarePt, 2 => WbRtMode::Native, _ => WbRtMode::Auto }
    }
    fn wb_rt_mode_to_idx(m: WbRtMode) -> usize {
        match m { WbRtMode::Auto => 0, WbRtMode::SoftwarePt => 1, WbRtMode::Native => 2 }
    }
    fn wb_toggle_from_idx(idx: usize) -> WbFeatureToggle {
        match idx % 3 { 1 => WbFeatureToggle::On, 2 => WbFeatureToggle::Off, _ => WbFeatureToggle::Auto }
    }
    fn wb_toggle_to_idx(t: WbFeatureToggle) -> usize {
        match t { WbFeatureToggle::Auto => 0, WbFeatureToggle::On => 1, WbFeatureToggle::Off => 2 }
    }

    fn wb_profile_from_idx(idx: usize) -> WbGameplayProfile {
        match idx % 4 { 1 => WbGameplayProfile::BossRush, 2 => WbGameplayProfile::ChapterScenic, 3 => WbGameplayProfile::PathTracing, _ => WbGameplayProfile::Standard }
    }
    fn wb_cur_opts() -> WbSolveOpts {
        let (upscaler, upscaler_explicit) = wb_upscaler_opt(CUR_UPSCALER.load(Ordering::Relaxed));
        let (quality_bias, bias_explicit) = wb_bias_opt(CUR_BIAS.load(Ordering::Relaxed));
        WbSolveOpts {
            mode: wb_mode_from_idx(CUR_MODE.load(Ordering::Relaxed)),
            upscaler,
            upscaler_explicit,
            profile: wb_profile_from_idx(CUR_PROFILE.load(Ordering::Relaxed)),
            chapter: wb_chapter_from_idx(CUR_CHAPTER.load(Ordering::Relaxed)),
            quality_bias,
            bias_explicit,
            lumen_quality: wb_lumen_from_idx(CUR_LUMEN.load(Ordering::Relaxed)),
            physics_override: wb_physics_from_idx(CUR_PHYSICS.load(Ordering::Relaxed)),
            frame_gen: wb_fg_from_idx(CUR_FG.load(Ordering::Relaxed)),
            full_rt_override: wb_rt_from_idx(CUR_FULL_RT.load(Ordering::Relaxed)),
            rt_mode: wb_rt_mode_from_idx(CUR_RT_MODE.load(Ordering::Relaxed)),
            tsr_turbo: CUR_TSR_TURBO.load(Ordering::Relaxed),
            auto_bandit: CUR_AUTO_BANDIT.load(Ordering::Relaxed),
            fog_toggle: wb_toggle_from_idx(CUR_FOG.load(Ordering::Relaxed)),
            hair_toggle: wb_toggle_from_idx(CUR_HAIR.load(Ordering::Relaxed)),
            cloth_toggle: wb_toggle_from_idx(CUR_CLOTH.load(Ordering::Relaxed)),
            async_physics: wb_toggle_from_idx(CUR_ASYNC_PHYS.load(Ordering::Relaxed)),
            keep_all_on: CUR_KEEP_ALL.load(Ordering::Relaxed),
            respect_ingame: CUR_RESPECT_IG.load(Ordering::Relaxed),
            fast_load: CUR_FAST_LOAD.load(Ordering::Relaxed),
            ..WbSolveOpts::default()
        }
    }

    fn wb_probe_with_overrides(g: Option<u32>, d: Option<u32>) -> WukongHostAudit {
        let mut fresh = probe_wukong_host_with_options(g, d, false);
        let cfg = lock_rec(&INIT_CFG_DIR).clone();
        let gd = lock_rec(&INIT_GAME_DIR).clone();
        apply_wb_host_overrides(&mut fresh, cfg.as_deref(), gd.as_deref());
        fresh
    }

    fn wb_get_audit(force_refresh: bool) -> WukongHostAudit {
        if !force_refresh {
            if let Some(a) = lock_rec(&AUDIT_CACHE).as_ref() {
                return a.clone();
            }
        }
        let g = CUR_GPU_IDX.load(Ordering::Relaxed);
        let d = CUR_DISP_IDX.load(Ordering::Relaxed);
        let fresh = wb_probe_with_overrides(
            if g >= 0 { Some(g as u32) } else { None },
            if d >= 0 { Some(d as u32) } else { None },
        );
        *lock_rec(&AUDIT_CACHE) = Some(fresh.clone());
        fresh
    }

    fn wb_sanitize_crlf(text: &str) -> String {
        let cleaned = text.replace('\0', "").replace("\r\n", "\n").replace('\r', "\n");
        let capped = if cleaned.len() > 500_000 {
            let mut end = 500_000;
            while end > 0 && !cleaned.is_char_boundary(end) { end -= 1; }
            &cleaned[..end]
        } else {
            &cleaned
        };
        capped.replace('\n', "\r\n")
    }

    unsafe fn wb_set_log_no_gen(text: &str) {
        let h = H_LOG.load(Ordering::Relaxed) as HWND;
        if !h.is_null() {
            SetWindowTextW(h, to_wide(&wb_sanitize_crlf(text)).as_ptr());
        }
    }

    unsafe fn wb_set_log_sync(text: &str) {
        TASK_GEN.fetch_add(1, Ordering::Relaxed);
        wb_set_log_no_gen(text);
    }

    unsafe fn wb_update_labels(hwnd: HWND, a: Option<&WukongHostAudit>) {
        let o = wb_cur_opts();
        let hlbl = H_MODE_LBL.load(Ordering::Relaxed) as HWND;
        if !hlbl.is_null() {
            let tel_extra = a.and_then(|au| au.session_calib.as_ref()).map(|c| {
                format!("  |  1%L: {:.0}", c.p01_low_fps)
            }).unwrap_or_default();
            let s = format!(
                "Mode: {}  |  RT: {}  |  Turbo: {}  |  Bandit: {}  |  Up: {}{tel_extra}",
                o.mode.label(),
                match o.rt_mode { WbRtMode::Auto => "Auto", WbRtMode::SoftwarePt => "SW-PT", WbRtMode::Native => "Native" },
                if o.tsr_turbo { "On" } else { "Off" },
                if o.auto_bandit { "On" } else { "Off" },
                if o.upscaler_explicit { o.upscaler.label() } else { "Auto" },
            );
            SetWindowTextW(hlbl, to_wide(&s).as_ptr());
        }
        let set_btn = |id: usize, txt: &str| {
            let hb = GetDlgItem(hwnd, id as i32);
            if !hb.is_null() { SetWindowTextW(hb, to_wide(txt).as_ptr()); }
        };
        set_btn(ID_PROFILE, &format!("Prof: {}", o.profile.label()));
        set_btn(ID_BIAS, &format!("Bias: {}", if o.bias_explicit { o.quality_bias.label() } else { "Auto" }));
        set_btn(ID_PHYSICS, &format!("Phys: {}", o.physics_override.map(|p| p.label()).unwrap_or("Auto")));
        set_btn(ID_FULL_RT, &format!("RT: {}", o.full_rt_override.map(|r| match r { WbFullRtLevel::Off => "Off", WbFullRtLevel::Low => "Low", WbFullRtLevel::Medium => "Med", WbFullRtLevel::High => "High" }).unwrap_or("Auto")));
        set_btn(ID_UPSCALER, &format!("Up: {}", if !o.upscaler_explicit { "Auto" } else { match o.upscaler { WukongUpscaler::Tsr => "TSR", WukongUpscaler::Fsr => "FSR", WukongUpscaler::Xess => "XeSS", WukongUpscaler::Dlss => "DLSS" } }));
        set_btn(ID_LUMEN, &format!("Lumen: {}", o.lumen_quality.label()));
        set_btn(ID_FG, &format!("FG: {}", match o.frame_gen { WbFrameGenMode::Auto => "Auto", WbFrameGenMode::Off => "Off", WbFrameGenMode::DlssG => "DLSS-G", WbFrameGenMode::Fsr3Fg => "FSR3", WbFrameGenMode::DualGpuOptiFlow => "Dual" }));
        set_btn(ID_CHAPTER, &format!("Ch: {}", o.chapter.label()));
        set_btn(ID_KEEP_ALL, &format!("KeepAll: {}", if o.keep_all_on { "On" } else { "Off" }));
        set_btn(ID_RESPECT_IG, &format!("RespectIG: {}", if o.respect_ingame { "On" } else { "Off" }));
        set_btn(ID_FAST_LOAD, &format!("FastLoad: {}", if o.fast_load { "On" } else { "Off" }));
        set_btn(ID_ASYNC_PHYS, &format!("AsyncPhys: {}", o.async_physics.label()));
        set_btn(ID_CLOTH, &format!("Cloth: {}", o.cloth_toggle.label()));
        set_btn(ID_RT_MODE, &format!("RTMode: {}", match o.rt_mode { WbRtMode::Auto => "Auto", WbRtMode::SoftwarePt => "SW-PT", WbRtMode::Native => "Native" }));
        set_btn(ID_TSR_TURBO, &format!("TurboTSR: {}", if o.tsr_turbo { "On" } else { "Off" }));
        set_btn(ID_AUTO_BANDIT, &format!("AutoBandit: {}", if o.auto_bandit { "On" } else { "Off" }));
        if let Some(au) = a {
            let sg = CUR_GPU_IDX.load(Ordering::Relaxed);
            let gl = if sg < 0 { "GPU: Auto".to_string() } else {
                let short: String = au.gpu_name.replace("NVIDIA GeForce ", "").replace("AMD Radeon ", "").replace("Intel(R) ", "").chars().take(18).collect();
                format!("GPU [{sg}]: {short}")
            };
            let sd = CUR_DISP_IDX.load(Ordering::Relaxed);
            let dl = if sd < 0 { "Disp: Auto".to_string() } else { format!("Disp [{sd}]: {}x{}@{:.0}", au.display_w, au.display_h, au.display_hz) };
            set_btn(ID_GPU_SEL, &gl);
            set_btn(ID_DISP_SEL, &dl);
        }
    }

    unsafe fn wb_relayout_dpi(hwnd: HWND, dpi: i32) {
        let old_ui = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void;
        let old_mono = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let new_ui = CreateFontW(-wb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let new_mono = CreateFontW(-wb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let use_ui = if !new_ui.is_null() { new_ui } else { old_ui };
        let use_mono = if !new_mono.is_null() { new_mono } else { old_mono };
        for &(id, x, y, w, h) in WB_LAYOUT {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                MoveWindow(hc, wb_sc(x, dpi), wb_sc(y, dpi), wb_sc(w, dpi), wb_sc(h, dpi), 1);
                if !use_ui.is_null() { SendMessageW(hc, WM_SETFONT, use_ui as usize, 1); }
            }
        }
        let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
        if !hlog.is_null() {
            if !use_mono.is_null() { SendMessageW(hlog, WM_SETFONT, use_mono as usize, 1); }
            let mut cr = WbRect::default();
            if GetClientRect(hwnd, &mut cr) != 0 {
                let cw = cr.right - cr.left;
                let ch = cr.bottom - cr.top;
                if cw > wb_sc(60, dpi) && ch > wb_sc(370, dpi) {
                    MoveWindow(hlog, wb_sc(14, dpi), wb_sc(346, dpi), (cw - wb_sc(28, dpi)).max(wb_sc(80, dpi)), (ch - wb_sc(360, dpi)).max(wb_sc(60, dpi)), 1);
                }
            }
        }
        if !new_ui.is_null() { H_FONT_UI.store(new_ui as usize, Ordering::Relaxed); if !old_ui.is_null() { DeleteObject(old_ui); } }
        if !new_mono.is_null() { H_FONT_MONO.store(new_mono as usize, Ordering::Relaxed); if !old_mono.is_null() { DeleteObject(old_mono); } }
    }

    unsafe fn wb_spawn_task<F>(hwnd: HWND, label: &str, f: F)
    where
        F: FnOnce() -> (String, Option<WukongHostAudit>) + Send + 'static,
    {
        if TASK_BUSY.swap(true, Ordering::SeqCst) {
            let h = H_LOG.load(Ordering::Relaxed) as HWND;
            if !h.is_null() {
                SetWindowTextW(h, to_wide("Another task is currently running — please wait...").as_ptr());
            }
            return;
        }
        let gen = TASK_GEN.fetch_add(1, Ordering::Relaxed) + 1;
        let h = H_LOG.load(Ordering::Relaxed) as HWND;
        if !h.is_null() { SetWindowTextW(h, to_wide(&format!("Working: {label}...")).as_ptr()); }
        let hwnd_val = hwnd as usize;
        let spawned = std::thread::Builder::new().name("wb-gui-worker".into()).spawn(move || {
            struct BusyResetGuard(bool);
            impl Drop for BusyResetGuard {
                fn drop(&mut self) {
                    if !self.0 {
                        TASK_BUSY.store(false, Ordering::SeqCst);
                    }
                }
            }
            let mut busy_guard = BusyResetGuard(false);
            let res = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| ("Task panicked safely.".to_string(), None));
            *lock_rec(&TASK_RESULT) = Some((gen, res.0, res.1));
            if !IS_CLOSING.load(Ordering::Acquire)
                && PostMessageW(hwnd_val as HWND, WM_WB_TASK_DONE, gen as WPARAM, 0) != 0
            {
                busy_guard.0 = true;
            }
        });
        match spawned {
            Ok(jh) => {
                if let Some(prev) = lock_rec(&WORKER_HANDLE).replace(jh) {
                    let _ = prev.join();
                }
            }
            Err(_) => {
                TASK_BUSY.store(false, Ordering::SeqCst);
                wb_set_log_sync("Failed to spawn background worker thread.");
            }
        }
    }

    unsafe fn wb_outer_for_client(cw: i32, ch: i32, dpi: i32) -> (i32, i32) {
        type FnAdjDpi = unsafe extern "system" fn(*mut WbRect, u32, i32, u32, u32) -> i32;
        let mut r = WbRect { left: 0, top: 0, right: cw, bottom: ch };
        let style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr());
        let ok = if !u32_mod.is_null() {
            let p = GetProcAddress(u32_mod as isize, c"AdjustWindowRectExForDpi".as_ptr().cast());
            if !p.is_null() {
                let f: FnAdjDpi = std::mem::transmute_copy(&p);
                f(&mut r, style, 0, 0, dpi.max(72) as u32) != 0
            } else { false }
        } else { false };
        if !ok { let _ = AdjustWindowRectEx(&mut r, style, 0, 0); }
        ((r.right - r.left).max(400), (r.bottom - r.top).max(300))
    }

    unsafe fn wb_monitor_work_area(hwnd: HWND, rect_opt: Option<&WbRect>) -> (i32, i32, i32, i32) {
        let hmon = if let Some(rc) = rect_opt {
            MonitorFromRect(rc, MONITOR_DEFAULTTONEAREST)
        } else {
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        };
        if !hmon.is_null() {
            let mut mi = WbMonitorInfo {
                cb_size: std::mem::size_of::<WbMonitorInfo>() as u32,
                rc_monitor: WbRect::default(),
                rc_work: WbRect::default(),
                dw_flags: 0,
            };
            if GetMonitorInfoW(hmon, &mut mi) != 0 && mi.rc_work.right > mi.rc_work.left && mi.rc_work.bottom > mi.rc_work.top {
                return (mi.rc_work.left, mi.rc_work.top, mi.rc_work.right - mi.rc_work.left, mi.rc_work.bottom - mi.rc_work.top);
            }
        }
        let mut wa = WbRect::default();
        if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut WbRect).cast(), 0) != 0 && wa.right > wa.left && wa.bottom > wa.top {
            (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top)
        } else {
            (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480))
        }
    }

    unsafe fn wb_handle_cmd(hwnd: HWND, id: usize) {
        let opts = wb_cur_opts();
        let a = wb_get_audit(false);
        match id {
            ID_MODE_AUTO..=ID_MODE_4K30 => {
                CUR_MODE.store(id - ID_MODE_AUTO, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_UPSCALER => {
                CUR_UPSCALER.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_PROFILE => {
                CUR_PROFILE.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_BIAS => {
                CUR_BIAS.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_PHYSICS => {
                CUR_PHYSICS.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_FULL_RT => {
                CUR_FULL_RT.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_LUMEN => {
                CUR_LUMEN.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_FG => {
                CUR_FG.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_CHAPTER => {
                CUR_CHAPTER.fetch_add(1, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_KEEP_ALL => {
                let prev = CUR_KEEP_ALL.load(Ordering::Relaxed);
                CUR_KEEP_ALL.store(!prev, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_RESPECT_IG => {
                let prev = CUR_RESPECT_IG.load(Ordering::Relaxed);
                CUR_RESPECT_IG.store(!prev, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_FAST_LOAD => {
                let prev = CUR_FAST_LOAD.load(Ordering::Relaxed);
                CUR_FAST_LOAD.store(!prev, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_ASYNC_PHYS => {
                let next = (CUR_ASYNC_PHYS.load(Ordering::Relaxed) + 1) % 3;
                CUR_ASYNC_PHYS.store(next, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_CLOTH => {
                let next = (CUR_CLOTH.load(Ordering::Relaxed) + 1) % 3;
                CUR_CLOTH.store(next, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_RT_MODE => {
                let next = (CUR_RT_MODE.load(Ordering::Relaxed) + 1) % 3;
                CUR_RT_MODE.store(next, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_TSR_TURBO => {
                let prev = CUR_TSR_TURBO.load(Ordering::Relaxed);
                CUR_TSR_TURBO.store(!prev, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_AUTO_BANDIT => {
                let prev = CUR_AUTO_BANDIT.load(Ordering::Relaxed);
                CUR_AUTO_BANDIT.store(!prev, Ordering::Relaxed);
                wb_update_labels(hwnd, None);
                wb_set_log_sync(&format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts())));
            }
            ID_FG_COMPANION => wb_spawn_task(hwnd, "TSR Companion FG & Compute-RT verify", move || {
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                let live = is_wukong_running().is_some();
                let rep = crate::ue5_fg_companion::run_ue5_fg_companion_session(
                    &crate::ue5_fg_companion::Ue5FgCompanionConfig {
                        game_name: "wukong".into(),
                        target_exe: "b1-win64-shipping.exe".into(),
                        base_fps: p.est_base_fps,
                        display_hz: a.display_hz.round() as u32,
                        primary_gpu: a.gpu_name.clone(),
                        secondary_gpu: a.secondary_gpu_name.clone(),
                        ticks: 6,
                        interval_ms: if live { 16 } else { 0 },
                        verify_only: !live,
                        present_overlay: false,
                    },
                );
                (rep.summary, None)
            }),
            ID_PHYS_BENCH => wb_spawn_task(hwnd, "Full Physics Suite (XPBD/SWE/Snow/Multigrid/Sleep/Plucker)", move || {
                (run_wukong_physics_preflight(&a).summary, None)
            }),
            ID_LIVE_CVARS => {
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                let txt = format_wukong_live_console_presets(&p, None);
                let rec_key = if opts.profile == WbGameplayProfile::BossRush {
                    "boss"
                } else if opts.profile == WbGameplayProfile::ChapterScenic {
                    "scenic"
                } else if opts.chapter == WbChapterScene::Ch4WebbedHollow {
                    "chapter_cave"
                } else {
                    "balanced"
                };
                let rec_txt = format_wukong_live_console_presets(&p, Some(rec_key));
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
                wb_set_log_sync(&format!("{hdr}{txt}"));
            }
            ID_LOAD_PROFILE => wb_set_log_sync(&format_wukong_load_profile(&a, &solve_wukong_boost_plan_opts(&a, &opts))),
            ID_DATA_BENCH => wb_spawn_task(hwnd, "Data efficiency pre-flight (BC7/PZR1/LZ2/SHA-NI)", move || {
                (run_wb_data_preflight(&a).summary, None)
            }),
            ID_RESTORE_SAVES => wb_spawn_task(hwnd, "Restoring WBKZ v2 saves to safe folder", move || {
                let arc = default_wukong_boost_data_dir().join("wukong_saves.wbkz");
                let dst = default_wukong_boost_data_dir().join("RestoredSaves");
                let msg = match restore_wukong_saves_pzr1(&arc, &dst) {
                    Ok((cnt, bytes, sha)) => format!("RESTORE SAVES OK: {cnt} files ({bytes} B) -> {}\nSHA-256: {sha}", dst.display()),
                    Err(e) => format!("RESTORE SAVES ERR: {e}"),
                };
                (msg, None)
            }),
            ID_EXPORT_DEVKIT => wb_spawn_task(hwnd, "Exporting UE 5.0/5.1 WukongHyperPathMod devkit", move || {
                let out = default_wukong_boost_data_dir();
                let msg = match export_wukong_devkit_hyperpath_plugin(&out) {
                    Ok((root, cnt)) => format!("DEVKIT EXPORT OK: {cnt} files -> {}", root.display()),
                    Err(e) => format!("DEVKIT EXPORT ERR: {e}"),
                };
                (msg, None)
            }),
            ID_GPU_SEL => {
                if TASK_BUSY.load(Ordering::SeqCst) {
                    let h = H_LOG.load(Ordering::Relaxed) as HWND;
                    if !h.is_null() { SetWindowTextW(h, to_wide("Wait for current task to finish before changing GPU.").as_ptr()); }
                    return;
                }
                let cur = CUR_GPU_IDX.load(Ordering::Relaxed);
                let next = if a.all_gpus.is_empty() { -1 } else if cur < 0 { a.all_gpus[0].index as isize }
                    else if let Some(pos) = a.all_gpus.iter().position(|g| g.index as isize == cur) {
                        if pos + 1 < a.all_gpus.len() { a.all_gpus[pos + 1].index as isize } else { -1 }
                    } else { -1 };
                CUR_GPU_IDX.store(next, Ordering::Relaxed);
                wb_spawn_task(hwnd, "Re-auditing GPU", move || {
                    let g = if next >= 0 { Some(next as u32) } else { None };
                    let d = CUR_DISP_IDX.load(Ordering::Relaxed);
                    let a2 = wb_probe_with_overrides(g, if d >= 0 { Some(d as u32) } else { None });
                    let p2 = solve_wukong_boost_plan_opts(&a2, &opts);
                    (format!("{}\n{}", format_wukong_audit(&a2), format_wukong_plan(&p2)), Some(a2))
                });
            }
            ID_DISP_SEL => {
                if TASK_BUSY.load(Ordering::SeqCst) {
                    let h = H_LOG.load(Ordering::Relaxed) as HWND;
                    if !h.is_null() { SetWindowTextW(h, to_wide("Wait for current task to finish before changing Display.").as_ptr()); }
                    return;
                }
                let cur = CUR_DISP_IDX.load(Ordering::Relaxed);
                let next = if a.all_displays.is_empty() { -1 } else if cur < 0 { a.all_displays[0].index as isize }
                    else if let Some(pos) = a.all_displays.iter().position(|d| d.index as isize == cur) {
                        if pos + 1 < a.all_displays.len() { a.all_displays[pos + 1].index as isize } else { -1 }
                    } else { -1 };
                CUR_DISP_IDX.store(next, Ordering::Relaxed);
                wb_spawn_task(hwnd, "Re-auditing Display", move || {
                    let g = CUR_GPU_IDX.load(Ordering::Relaxed);
                    let d = if next >= 0 { Some(next as u32) } else { None };
                    let a2 = wb_probe_with_overrides(if g >= 0 { Some(g as u32) } else { None }, d);
                    let p2 = solve_wukong_boost_plan_opts(&a2, &opts);
                    (format!("{}\n{}", format_wukong_audit(&a2), format_wukong_plan(&p2)), Some(a2))
                });
            }
            ID_DIFF => wb_set_log_sync(&format_wukong_profile_diff(&a, &solve_wukong_boost_plan_opts(&a, &opts))),
            ID_DIFF_INI => wb_set_log_sync(&preview_wukong_ini_diff(&a.config_dir, &solve_wukong_boost_plan_opts(&a, &opts))),
            ID_EXPLAIN => wb_set_log_sync(&explain_wukong_plan_costs(&a, &opts)),
            ID_SIMULATE => wb_set_log_sync(&simulate_wukong_whatif_matrix(&a, &opts)),
            ID_AUDIT => wb_spawn_task(hwnd, "Full host audit", move || {
                let g = CUR_GPU_IDX.load(Ordering::Relaxed);
                let d = CUR_DISP_IDX.load(Ordering::Relaxed);
                let a2 = wb_probe_with_overrides(if g >= 0 { Some(g as u32) } else { None }, if d >= 0 { Some(d as u32) } else { None });
                let p2 = solve_wukong_boost_plan_opts(&a2, &opts);
                (format!("{}\n{}", format_wukong_audit(&a2), format_wukong_plan(&p2)), Some(a2))
            }),
            ID_ROOFLINE => wb_spawn_task(hwnd, "Sustained D3D11 Roofline benchmark", move || {
                let rf = run_d3d11_roofline_sustained(a.selected_gpu_idx);
                let g = CUR_GPU_IDX.load(Ordering::Relaxed);
                let d = CUR_DISP_IDX.load(Ordering::Relaxed);
                let a2 = wb_probe_with_overrides(if g >= 0 { Some(g as u32) } else { None }, if d >= 0 { Some(d as u32) } else { None });
                let p2 = solve_wukong_boost_plan_opts(&a2, &opts);
                let thr = rf.throttle_ratio.map(|v| format!("{v:.3}")).unwrap_or_else(|| "n/a".into());
                (format!("ROOFLINE (Sustained Cold+Warm): {:.2} TF | {:.1} GB/s | throttle={thr} | {} | {:.1} ms\nCache: {}\n\n{}", rf.tflops_median, rf.bw_gbs_median, rf.roofline_class.label(), rf.elapsed_ms, rf.cache_path, format_wukong_plan(&p2)), Some(a2))
            }),
            ID_DOCTOR => wb_spawn_task(hwnd, "15-signal system doctor", move || {
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                (run_wukong_doctor(&a, &p), None)
            }),
            ID_PREFLIGHT => wb_spawn_task(hwnd, "Combined OptiFlow + Physics pre-flight", move || {
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                (run_wukong_combined_preflight(&a, &p).summary, None)
            }),
            ID_LIVE_VER => wb_spawn_task(hwnd, "SM5.0 S^3 clarity verify", move || {
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                let v = verify_wb_s3_clarity_d3d11(&a, &p);
                (format!("S^3 CLARITY VERIFY: ok={} | skipped_low_tflop={} | {:.2} ms\n{}", v.ok, v.skipped_low_tflop, v.compile_ms, v.note), None)
            }),
            ID_LOAD_BENCH => wb_spawn_task(hwnd, "Unbuffered seq+rand disk load bench", move || {
                let dir = a.paks_dir.as_deref().or(a.game_root.as_deref()).unwrap_or(&a.config_dir);
                let msg = match run_wb_load_bench_full(dir) {
                    Ok(r) => format!("LOAD BENCH OK: seq={:.1} MB/s | rand={:.1} MB/s | pf={:.1} MB/s | QD={} | buf={}KB | {} on {}", r.seq_mb_s, r.rand_mb_s, r.prefetch_mb_s, r.recommended_qd, r.recommended_io_buf_kb, r.storage_kind.label(), r.dir),
                    Err(e) => format!("LOAD BENCH ERR: {e}"),
                };
                let g = CUR_GPU_IDX.load(Ordering::Relaxed);
                let d = CUR_DISP_IDX.load(Ordering::Relaxed);
                let a2 = wb_probe_with_overrides(if g >= 0 { Some(g as u32) } else { None }, if d >= 0 { Some(d as u32) } else { None });
                (msg, Some(a2))
            }),
            ID_BACKUP_SAVES => wb_spawn_task(hwnd, "WBKZ v2 FastCDC+PTZ-LZ2 save backup", move || {
                let src = resolve_wukong_saves_dir(&a.config_dir, a.game_root.as_deref());
                let out = default_wukong_boost_data_dir().join("wukong_saves.wbkz");
                let msg = match backup_wukong_saves_pzr1(&src, &out) {
                    Ok(r) => format!("BACKUP OK: {} files | {} -> {} B | chunks={} dedup={} | {:.1} ms\n{}\nSHA-256: {}", r.files_archived, r.raw_bytes, r.archive_bytes, r.unique_chunks, r.dedup_chunks, r.elapsed_ms, r.archive_path.display(), r.sha256_hex),
                    Err(e) => format!("BACKUP ERR: {e}"),
                };
                (msg, None)
            }),
            ID_SCRIPTS => wb_spawn_task(hwnd, "Exporting WOF + OS hygiene scripts", move || {
                let d = default_wukong_boost_data_dir();
                let scan_root = a.game_root.as_deref().unwrap_or(&a.config_dir);
                let ent = scan_wb_storage_entropy(scan_root, 256);
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                let wof = export_wb_wof_compression_script(&d, &ent).unwrap_or_else(|e| format!("ERR: {e}"));
                let hyg = export_wb_sys_hygiene_script(&d, &a, &p).unwrap_or_else(|e| format!("ERR: {e}"));
                (format!("Exported reversible scripts:\n  WOF ({} candidates, {:.1} MB): {wof}\n  OS Hygiene: {hyg}", ent.xpress_files, ent.xpress_mb), None)
            }),
            ID_APPLY => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                if let Some(pid) = is_wukong_running() { wb_set_log_sync(&format!("LIVE-GAME GUARD: Wukong (PID {pid}) running. Close game first.")); return; }
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                let msg = match apply_wukong_boost_to_dir(&a.config_dir, &p) {
                    Ok(r) => {
                        if p.bandit_updates > 0 || p.auto_bandit_delta != 0 || opts.auto_bandit {
                            crate::ue5_boost_stoch::set_ue5_bandit_applied_arm("wukong", p.bandit_arm_idx, p.bandit_lumen_shift);
                        } else if crate::ue5_boost_stoch::Ue5SessionBandit::load_for_game("wukong").updates > 0 {
                            crate::ue5_boost_stoch::set_ue5_bandit_applied_arm("wukong", 2, 0);
                        }
                        format!("APPLY OK!\nDir: {}\nBackups: E={} G={} S={} | RO={} | CVars={}\n\n{}", r.config_dir, r.engine_backup, r.gus_backup, r.scalability_backup, r.readonly_cleared, r.settings_written, format_wukong_plan(&p))
                    }
                    Err(e) => format!("APPLY ERROR: {e}"),
                };
                wb_set_log_sync(&msg);
            }
            ID_GUARD => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                if let Some(pid) = is_wukong_running() { wb_set_log_sync(&format!("Wukong PID {pid} running — close game first.")); return; }
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                wb_set_log_sync(&guard_wukong_boost_config(&a.config_dir, &p).map(|(d, rep)| format!("DRIFT GUARD: files={} drifted={} repaired={} reasons={}", d.files_present, d.drifted, rep, if d.reasons.is_empty() { "none".to_string() } else { d.reasons.join(",") })).unwrap_or_else(|e| format!("GUARD ERR: {e}")));
            }
            ID_RESTORE => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                if let Some(pid) = is_wukong_running() { wb_set_log_sync(&format!("LIVE-GAME GUARD: Wukong (PID {pid}) running. Close game first.")); return; }
                wb_set_log_sync(&restore_wukong_configs(&a.config_dir).map(|s| format!("RESTORE OK: {s}")).unwrap_or_else(|e| format!("ERR: {e}")));
            }
            ID_DGPU => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                let msg = if let Some(exe) = &a.game_exe {
                    match set_windows_high_perf_gpu_pref(exe) {
                        Ok(()) => {
                            let mut a2 = a.clone();
                            a2.high_perf_gpu_pref_set = true;
                            *lock_rec(&AUDIT_CACHE) = Some(a2);
                            format!("Pinned High-Perf dGPU:\n{}", exe.display())
                        }
                        Err(e) => format!("GPU PREF ERR: {e}"),
                    }
                } else { "Wukong exe not found.".to_string() };
                wb_set_log_sync(&msg);
            }
            ID_DX_PREFS => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                let msg = if let Some(exe) = &a.game_exe {
                    match set_windows_dx_flip_vrr_prefs(exe) {
                        Ok(()) => {
                            let mut a2 = a.clone();
                            a2.dx_flip_vrr_pref_set = true;
                            *lock_rec(&AUDIT_CACHE) = Some(a2);
                            format!("Enabled SwapEffectUpgradeEnable=1 & VRROptimizeEnable=1:\n{}", exe.display())
                        }
                        Err(e) => format!("DX PREFS ERR: {e}"),
                    }
                } else { "Wukong exe not found.".to_string() };
                wb_set_log_sync(&msg);
            }
            ID_NV_DRS => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                wb_set_log_sync(&apply_wb_nvapi_drs_isolated(&a, &solve_wukong_boost_plan_opts(&a, &opts)));
            }
            ID_PREWARM => wb_spawn_task(hwnd, "Standby shader cache pre-warm", move || {
                let r = prewarm_wukong_caches(&a, None);
                (format!("PREWARM OK: {}/{} files | {:.1}/{:.0} MB | {:.1} ms ({:.1} MB/s)", r.files_warmed, r.files_found, r.warmed_mb, r.budget_mb as f64, r.elapsed_ms, r.throughput_mb_s), None)
            }),
            ID_LAUNCH => wb_spawn_task(hwnd, "Stage-1 pre-warm & launch Wukong", move || {
                (launch_wukong_boosted_parallel(&a, opts.mode, false, false).unwrap_or_else(|e| format!("LAUNCH ERR: {e}")), None)
            }),
            ID_GOVERN => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                let now = std::time::Instant::now();
                let (mut prev_bytes, dt_secs) = match *lock_rec(&GOV_PREV_IO) {
                    Some((b, t)) => (Some(b), now.duration_since(t).as_secs_f32().clamp(0.25, 60.0)),
                    None => (None, 1.0),
                };
                let (pid, phase, ok) = govern_wukong_once(&a, &mut prev_bytes, dt_secs);
                *lock_rec(&GOV_PREV_IO) = prev_bytes.map(|b| (b, now));
                wb_set_log_sync(&format!("GOVERNOR TICK: pid={} phase={} ok={ok} dt={dt_secs:.2}s", pid.map(|v| v.to_string()).unwrap_or_else(|| "none".into()), phase.label()));
            }
            ID_STORAGE => wb_spawn_task(hwnd, "Scanning Saved/Logs/PSO storage entropy", move || {
                (format_wukong_storage_audit(&audit_wukong_storage_efficiency(&a)), None)
            }),
            ID_CACHE_REP => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                wb_set_log_sync(&repair_wukong_shader_cache_guarded(&a, false, is_wukong_running().is_some()).unwrap_or_else(|e| format!("ERR: {e}")));
            }
            ID_DEFENDER => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                wb_set_log_sync(&export_wukong_defender_script(&default_wukong_boost_data_dir(), &a).map(|s| format!("Exported:\n{s}")).unwrap_or_else(|e| format!("ERR: {e}")));
            }
            ID_REPORT => {
                if TASK_BUSY.load(Ordering::SeqCst) { wb_set_log_no_gen("Another task is currently running — please wait..."); return; }
                let rep = format_scrubbed_diagnostic_report(&a, &solve_wukong_boost_plan_opts(&a, &opts));
                let d = default_wukong_boost_data_dir();
                let _ = std::fs::create_dir_all(&d);
                let path = d.join("wukong_boost_diag_scrubbed.txt");
                let note = std::fs::write(&path, &rep).map(|_| format!("Saved:\n{}\n\n", path.display())).unwrap_or_else(|e| format!("Save err: {e}\n\n"));
                wb_set_log_sync(&format!("{note}{rep}"));
            }
            _ => {}
        }
    }

    unsafe fn wb_query_dpi(hwnd: HWND) -> i32 {
        type FnGetDpi = unsafe extern "system" fn(HWND) -> u32;
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr());
        if !u32_mod.is_null() {
            let p = GetProcAddress(u32_mod as isize, c"GetDpiForWindow".as_ptr().cast());
            if !p.is_null() {
                let f: FnGetDpi = std::mem::transmute_copy(&p);
                let d = f(hwnd) as i32;
                if (72..=384).contains(&d) { return d; }
            }
        }
        96
    }

    unsafe extern "system" fn wb_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = wparam & 0xFFFF;
                if ((wparam >> 16) & 0xFFFF) == BN_CLICKED && id != ID_LOG { wb_handle_cmd(hwnd, id); }
                0
            }
            WM_WB_TASK_DONE => {
                let cur_gen = TASK_GEN.load(Ordering::Relaxed);
                let got = lock_rec(&TASK_RESULT).take();
                TASK_BUSY.store(false, Ordering::SeqCst);
                if let Some((gen, text, new_audit)) = got {
                    if gen == cur_gen {
                        if let Some(au) = new_audit {
                            *lock_rec(&AUDIT_CACHE) = Some(au.clone());
                            wb_update_labels(hwnd, Some(&au));
                        }
                        let h = H_LOG.load(Ordering::Relaxed) as HWND;
                        if !h.is_null() { SetWindowTextW(h, to_wide(&wb_sanitize_crlf(&text)).as_ptr()); }
                    }
                }
                0
            }
            WM_SIZE => {
                let w = (lparam & 0xFFFF) as i32;
                let h = ((lparam >> 16) & 0xFFFF) as i32;
                let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                let log = H_LOG.load(Ordering::Relaxed) as HWND;
                if !log.is_null() && w > wb_sc(60, dpi) && h > wb_sc(370, dpi) {
                    MoveWindow(log, wb_sc(14, dpi), wb_sc(346, dpi), (w - wb_sc(28, dpi)).max(wb_sc(80, dpi)), (h - wb_sc(360, dpi)).max(wb_sc(60, dpi)), 1);
                }
                0
            }
            WM_GETMINMAXINFO => {
                let mmi = lparam as *mut WbMinMaxInfo;
                if !mmi.is_null() {
                    let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                    let (mw, mh) = wb_outer_for_client(wb_sc(908, dpi), wb_sc(472, dpi), dpi);
                    (*mmi).pt_min_track_size = WbPoint { x: mw, y: mh };
                }
                0
            }
            WM_DPICHANGED => {
                let new_dpi = (wparam & 0xFFFF) as i32;
                let mut raw_dpi = if (72..=384).contains(&new_dpi) { new_dpi } else { 96 };
                let pr = lparam as *const WbRect;
                let sug = if !pr.is_null() { Some(*pr) } else { None };
                let (wl, wt, ww, wh) = wb_monitor_work_area(hwnd, sug.as_ref());
                raw_dpi = raw_dpi.min(((ww - 24) * 96 / 920).max(72)).min(((wh - 24) * 96 / 768).max(72));
                let eff_dpi = raw_dpi.max(72);
                CUR_DPI.store(eff_dpi as usize, Ordering::Relaxed);
                let (win_w, win_h) = wb_outer_for_client(wb_sc(908, eff_dpi), wb_sc(732, eff_dpi), eff_dpi);
                let cw = win_w.min((ww - 12).max(400));
                let ch = win_h.min((wh - 12).max(300));
                let (base_x, base_y) = sug.map(|r| (r.left, r.top)).unwrap_or((wl, wt));
                let x = base_x.clamp(wl, (wl + ww - cw).max(wl));
                let y = base_y.clamp(wt, (wt + wh - ch).max(wt));
                let _ = SetWindowPos(hwnd, null_mut(), x, y, cw, ch, SWP_NOZORDER | SWP_NOACTIVATE);
                wb_relayout_dpi(hwnd, eff_dpi);
                0
            }
            WM_DESTROY => {
                IS_CLOSING.store(true, Ordering::Release);
                H_MAIN.store(0, Ordering::Relaxed);
                H_LOG.store(0, Ordering::Relaxed);
                H_MODE_LBL.store(0, Ordering::Relaxed);
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn launch_wb_dashboard(init: WbGuiInitOpts) -> i32 {
        CUR_MODE.store(match init.opts.mode { WukongBoostMode::Ultra1Tflop => 1, WukongBoostMode::Budget2Tflop => 2, WukongBoostMode::Balanced => 3, WukongBoostMode::Quality => 4, WukongBoostMode::Hdr4k30 => 5, _ => 0 }, Ordering::Relaxed);
        CUR_UPSCALER.store(if !init.opts.upscaler_explicit { 0 } else { match init.opts.upscaler { WukongUpscaler::Tsr => 1, WukongUpscaler::Fsr => 2, WukongUpscaler::Xess => 3, WukongUpscaler::Dlss => 4 } }, Ordering::Relaxed);
        CUR_PROFILE.store(match init.opts.profile { WbGameplayProfile::BossRush => 1, WbGameplayProfile::ChapterScenic => 2, WbGameplayProfile::PathTracing => 3, _ => 0 }, Ordering::Relaxed);
        CUR_BIAS.store(if !init.opts.bias_explicit { 0 } else { match init.opts.quality_bias { WbQualityBias::Balanced => 1, WbQualityBias::Quality => 2, WbQualityBias::Performance => 3 } }, Ordering::Relaxed);
        CUR_FOG.store(wb_toggle_to_idx(init.opts.fog_toggle), Ordering::Relaxed);
        CUR_HAIR.store(wb_toggle_to_idx(init.opts.hair_toggle), Ordering::Relaxed);
        *lock_rec(&INIT_CFG_DIR) = init.config_dir;
        *lock_rec(&INIT_GAME_DIR) = init.game_dir;
        *lock_rec(&GOV_PREV_IO) = None;
        CUR_PHYSICS.store(match init.opts.physics_override { Some(WbPhysicsTier::CompactUma) => 1, Some(WbPhysicsTier::BalancedParallel) => 2, Some(WbPhysicsTier::FlagshipHighRate) => 3, None => 0 }, Ordering::Relaxed);
        CUR_FULL_RT.store(match init.opts.full_rt_override { Some(WbFullRtLevel::Off) => 1, Some(WbFullRtLevel::Low) => 2, Some(WbFullRtLevel::Medium) => 3, Some(WbFullRtLevel::High) => 4, None => 0 }, Ordering::Relaxed);
        CUR_LUMEN.store(match init.opts.lumen_quality { WbLumenQuality::Perf => 1, WbLumenQuality::Balanced => 2, WbLumenQuality::Quality => 3, WbLumenQuality::Ultra => 4, WbLumenQuality::Auto => 0 }, Ordering::Relaxed);
        CUR_FG.store(match init.opts.frame_gen { WbFrameGenMode::Off => 1, WbFrameGenMode::DlssG => 2, WbFrameGenMode::Fsr3Fg => 3, WbFrameGenMode::DualGpuOptiFlow => 4, WbFrameGenMode::Auto => 0 }, Ordering::Relaxed);
        CUR_CHAPTER.store(match init.opts.chapter { WbChapterScene::Ch1BlackWindForest => 1, WbChapterScene::Ch2YellowWind => 2, WbChapterScene::Ch3NewWestSnow => 3, WbChapterScene::Ch4WebbedHollow => 4, WbChapterScene::Ch5FlamingMountains => 5, WbChapterScene::Ch6MountHuaguo => 6, WbChapterScene::Auto => 0 }, Ordering::Relaxed);
        CUR_CLOTH.store(wb_toggle_to_idx(init.opts.cloth_toggle), Ordering::Relaxed);
        CUR_ASYNC_PHYS.store(wb_toggle_to_idx(init.opts.async_physics), Ordering::Relaxed);
        CUR_KEEP_ALL.store(init.opts.keep_all_on, Ordering::Relaxed);
        CUR_RESPECT_IG.store(init.opts.respect_ingame, Ordering::Relaxed);
        CUR_FAST_LOAD.store(init.opts.fast_load, Ordering::Relaxed);
        CUR_RT_MODE.store(wb_rt_mode_to_idx(init.opts.rt_mode), Ordering::Relaxed);
        CUR_TSR_TURBO.store(init.opts.tsr_turbo, Ordering::Relaxed);
        CUR_AUTO_BANDIT.store(init.opts.auto_bandit, Ordering::Relaxed);
        CUR_GPU_IDX.store(init.gpu_idx.map(|v| v as isize).unwrap_or(-1), Ordering::Relaxed);
        CUR_DISP_IDX.store(init.disp_idx.map(|v| v as isize).unwrap_or(-1), Ordering::Relaxed);
        *lock_rec(&AUDIT_CACHE) = None;
        *lock_rec(&TASK_RESULT) = None;
        TASK_BUSY.store(false, Ordering::SeqCst);
        IS_CLOSING.store(false, Ordering::SeqCst);

        unsafe {
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 { let _ = FreeConsole(); }
        }
        enable_per_monitor_dpi_v2();
        unsafe {
            let co_hr = CoInitializeEx(null_mut(), 2);
            let co_ok = co_hr == 0 || co_hr == 1;
            let inst = GetModuleHandleW(null());
            let cls = to_wide("WukongBoostDashboardV3");
            let existing = FindWindowW(cls.as_ptr(), null());
            if !existing.is_null() {
                let _ = ShowWindow(existing, 9); // SW_RESTORE
                let _ = SetForegroundWindow(existing);
                if co_ok { CoUninitialize(); }
                return 0;
            }
            let ico_path = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("WukongBoost.ico"))).filter(|p| p.is_file());
            let hico = ico_path.map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x0010 | 0x0040)).unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);
            let title = to_wide(&format!("WukongBoost v{WUKONG_BOOST_VERSION} — Any-PC Wukong Optimizer (36-Var MaxSAT + Full RT + Physics + WBKZ v2)"));
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 3, lpfnWndProc: wb_wnd_proc, cbClsExtra: 0, cbWndExtra: 0,
                hInstance: inst, hIcon: hico, hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: 16 as *mut c_void, lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: hico,
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0, cls.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                CW_USEDEFAULT, CW_USEDEFAULT, 920, 768, null_mut(), null_mut(), inst, null_mut(),
            );
            if hwnd.is_null() {
                if !hico.is_null() { DestroyIcon(hico); }
                UnregisterClassW(cls.as_ptr(), inst);
                if co_ok { CoUninitialize(); }
                return 1;
            }
            H_MAIN.store(hwnd as usize, Ordering::Relaxed);
            let raw_dpi = wb_query_dpi(hwnd);
            let (wl, wt, ww, wh) = wb_monitor_work_area(hwnd, None);
            let dpi = raw_dpi.min(((ww - 24) * 96 / 920).max(72)).min(((wh - 24) * 96 / 768).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let (ow, oh) = wb_outer_for_client(wb_sc(908, dpi), wb_sc(732, dpi), dpi);
            let win_w = ow.min((ww - 16).max(600));
            let win_h = oh.min((wh - 16).max(460));
            MoveWindow(hwnd, wl + ((ww - win_w) / 2).max(0), wt + ((wh - win_h) / 2).max(0), win_w, win_h, 0);
            let ui_font = CreateFontW(-wb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-wb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_font as usize, Ordering::Relaxed);
            H_FONT_MONO.store(mono_font as usize, Ordering::Relaxed);

            let (lbl_cls, btn_cls, edit_cls) = (to_wide("STATIC"), to_wide("BUTTON"), to_wide("EDIT"));
            let hlbl = CreateWindowExW(0, lbl_cls.as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE, wb_sc(14, dpi), wb_sc(10, dpi), wb_sc(880, dpi), wb_sc(20, dpi), hwnd, ID_MODE_LBL as *mut c_void, inst, null_mut());
            SendMessageW(hlbl, WM_SETFONT, ui_font as usize, 1);
            H_MODE_LBL.store(hlbl as usize, Ordering::Relaxed);

            let labels: &[(usize, &str)] = &[
                (ID_MODE_AUTO, "Auto (Best)"), (ID_MODE_1TF, "1 TFLOP Eco"), (ID_MODE_2TF, "2 TFLOP"),
                (ID_MODE_BAL, "Balanced"), (ID_MODE_QUAL, "Quality"), (ID_MODE_4K30, "4K30 HDR TV"),
                (ID_APPLY, "Apply Optimal Boost"), (ID_ROOFLINE, "Roofline (Sust.)"), (ID_DOCTOR, "Doctor (15-Pt)"),
                (ID_DIFF, "Profile Diff (HV)"), (ID_LAUNCH, "Launch Wukong"),
                (ID_AUDIT, "Audit PC"), (ID_PREWARM, "Pre-Warm Shaders"), (ID_GUARD, "Drift Guard"),
                (ID_DGPU, "Pin dGPU"), (ID_NV_DRS, "NVIDIA DRS"), (ID_LIVE_VER, "Verify S3"),
                (ID_GOVERN, "Governor Tick"), (ID_STORAGE, "Storage Audit"), (ID_CACHE_REP, "Cache Repair (Dry)"),
                (ID_DEFENDER, "Defender Script"), (ID_REPORT, "Export Report"),
                (ID_PROFILE, "Prof: Standard"), (ID_BIAS, "Bias: Balanced"), (ID_PHYSICS, "Phys: Auto"),
                (ID_FULL_RT, "RT: Auto"), (ID_DX_PREFS, "DX Flip/VRR"), (ID_UPSCALER, "Up: TSR"),
                (ID_DIFF_INI, "INI Diff"), (ID_EXPLAIN, "Cost X-Ray"), (ID_SIMULATE, "What-If Matrix"),
                (ID_PREFLIGHT, "Phys Preflight"), (ID_LOAD_BENCH, "Load Bench"), (ID_BACKUP_SAVES, "Backup Saves"),
                (ID_SCRIPTS, "WOF/Hygiene"),
                (ID_LUMEN, "Lumen: Auto"), (ID_FG, "FG: Auto"), (ID_CHAPTER, "Ch: Auto"),
                (ID_KEEP_ALL, "KeepAll: Off"), (ID_RESPECT_IG, "RespectIG: Off"), (ID_FAST_LOAD, "FastLoad: Off"),
                (ID_DATA_BENCH, "Data Bench"),
                (ID_RESTORE, "Restore Backups / Clean"), (ID_LOAD_PROFILE, "Load Profile"),
                (ID_RESTORE_SAVES, "Restore Saves"), (ID_EXPORT_DEVKIT, "Export DevKit"),
                (ID_GPU_SEL, "GPU: Auto"), (ID_DISP_SEL, "Disp: Auto"),
                (ID_ASYNC_PHYS, "AsyncPhys: Auto"), (ID_CLOTH, "Cloth: Auto"),
                (ID_PHYS_BENCH, "Run Full Physics Suite"), (ID_LIVE_CVARS, "Live Console Physics Presets"),
                (ID_RT_MODE, "RTMode: Auto"), (ID_TSR_TURBO, "TurboTSR: Off"),
                (ID_AUTO_BANDIT, "AutoBandit: Off"), (ID_FG_COMPANION, "1-Click FG Companion (Verify/Live)"),
            ];
            for &(id, x, y, w, h) in WB_LAYOUT {
                if id == ID_MODE_LBL { continue; }
                let txt = labels.iter().find(|&&(lid, _)| lid == id).map(|&(_, s)| s).unwrap_or("");
                let b = CreateWindowExW(0, btn_cls.as_ptr(), to_wide(txt).as_ptr(), WS_CHILD | WS_VISIBLE | WS_TABSTOP, wb_sc(x, dpi), wb_sc(y, dpi), wb_sc(w, dpi), wb_sc(h, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_font as usize, 1);
            }
            let hlog = CreateWindowExW(0, edit_cls.as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, wb_sc(14, dpi), wb_sc(346, dpi), wb_sc(880, dpi), wb_sc(370, dpi), hwnd, ID_LOG as *mut c_void, inst, null_mut());
            SendMessageW(hlog, WM_SETFONT, mono_font as usize, 1);
            SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);
            let mut cr = WbRect::default();
            if GetClientRect(hwnd, &mut cr) != 0 {
                let cw = cr.right - cr.left;
                let ch = cr.bottom - cr.top;
                if cw > wb_sc(60, dpi) && ch > wb_sc(370, dpi) {
                    MoveWindow(hlog, wb_sc(14, dpi), wb_sc(346, dpi), (cw - wb_sc(28, dpi)).max(wb_sc(80, dpi)), (ch - wb_sc(360, dpi)).max(wb_sc(60, dpi)), 0);
                }
            }

            let a = wb_get_audit(true);
            wb_update_labels(hwnd, Some(&a));
            wb_set_log_sync(&format!("{}\n{}", format_wukong_audit(&a), format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &wb_cur_opts()))));
            let _ = ShowWindow(hwnd, SW_SHOW);
            let h_apply = GetDlgItem(hwnd, ID_APPLY as i32);
            if !h_apply.is_null() { let _ = SetFocus(h_apply); }

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                if IsDialogMessageW(hwnd, &mut msg) == 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            IS_CLOSING.store(true, Ordering::Release);
            if let Some(jh) = lock_rec(&WORKER_HANDLE).take() {
                let _ = jh.join();
            }
            let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void;
            let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void;
            let ic = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void;
            if !fu.is_null() { DeleteObject(fu); }
            if !fm.is_null() { DeleteObject(fm); }
            UnregisterClassW(cls.as_ptr(), inst);
            if !ic.is_null() { DestroyIcon(ic); }
            if co_ok { CoUninitialize(); }
            0
        }
    }
}

pub fn run_wukong_boost_gui_opts(init: WbGuiInitOpts) -> i32 {
    #[cfg(windows)] { win_gui::launch_wb_dashboard(init) }
    #[cfg(not(windows))] { let _ = init; eprintln!("WukongBoost GUI requires Windows"); 1 }
}

pub fn run_wukong_boost_gui() -> i32 {
    run_wukong_boost_gui_opts(WbGuiInitOpts::default())
}

#[cfg(all(test, windows))]
mod tests {
    use super::win_gui::WB_LAYOUT;

    #[test]
    fn wb_layout_fits_window_and_has_zero_overlaps() {
        for &(id, x, y, w, h) in WB_LAYOUT {
            assert!(x >= 14 && y >= 10 && w > 0 && h > 0, "bad rect id={id}");
            assert!(x + w <= 894, "id={id} right={} > 894", x + w);
            assert!(y + h <= 342, "id={id} bottom={} overlaps log area", y + h);
        }
        for i in 0..WB_LAYOUT.len() {
            let (id1, x1, y1, w1, h1) = WB_LAYOUT[i];
            for &(id2, x2, y2, w2, h2) in &WB_LAYOUT[i + 1..] {
                let ox = x1 < x2 + w2 && x2 < x1 + w1;
                let oy = y1 < y2 + h2 && y2 < y1 + h1;
                assert!(!(ox && oy), "overlap between {id1} and {id2}");
            }
        }
    }
}

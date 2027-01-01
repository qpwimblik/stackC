#![cfg_attr(windows, windows_subsystem = "windows")]
//! `hyperwin_governor.exe`: Native Windows 11 64-bit System Optimizer & Tray Governor.
//!
//! Powered by `stackC`'s pure-Rust math & telemetry engines:
//! - Hybrid P-Core / E-Core & Win32 EcoQoS Governor (`hf_smooth_route_score`, `SWAR21`, `RlsLinUcb`)
//! - `HyperSAT` 16 GB RAM + 6 GB RTX 4050 Contention Guard & Security Posture Formal Verifier
//! - `BalTrit64` + 4D Glome `S^3` Drift Watchdog, Display/VRR/HAGS & Full Stats Sparklines
//! - Sub-millisecond `BalTrit64` Local Desktop Search + Solid `.ptz` Cold Folder Archiver

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc};

use stackc::daemon_common::attach_parent_console_if_needed;
use stackc::hyperfocal::write_bmp_rgba;
use stackc_hyperwin::hyperwin_gov_facade::{
    apply_dns_server_on_wifi, apply_governor_plan, archive_folder_to_ptz,
    arm_or_check_canary_watch, audit_nvme_and_shader_caches, benchmark_dns_resolvers_pareto,
    block_exe_outbound_firewall, clean_browser_crashpads, clean_safe_temp_hygiene,
    clear_windows_clipboard_now, dispatch_governor_cli_subcommands, list_user_gpu_preferences,
    probe_wifi_and_gateway, reset_dns_dhcp_on_wifi, restore_browser_gpu_prefs,
    route_browsers_to_igpu, run_full_security_shield_scan, save_hyperwin_config,
    save_persistence_baseline, scan_safe_temp_hygiene, set_user_gpu_preference,
    set_wifi_background_scan_enabled, trust_current_wifi_network, vlc_opt_apply_auto_summary,
    yield_background_ai_vram, GameBoostGuard, GovernorProfile, GpuPrefMode,
    HyperWinLocalIndex, ProcessClass, WifiNetTelemetry,
};
use stackc_hyperwin::hyperwin_gui_core::{
    apply_dual_browser_vsr_split, apply_pin_video_apps_to_rtx, apply_video_chat_boost_now,
    audit_and_prewarm_pso_caches, clean_safe_web_fs_caches, enable_win11_windowed_vrr_global,
    export_aaa_gaming_kit, export_cam_encoder_social_kit, export_creator_db_web_kit,
    export_device_fs_web_kit, export_hifi_audio_kit, export_hyperspeech_kit,
    export_hyperwin_v24_render_suite, export_math_compiler_pgo_kit, export_stream4k60_kit,
    export_universal_opt_kit, format_nvof_fg_cli_report, hyperwin_map_client,
    pin_audiodg_to_pcores, pin_creator_apps_to_rtx, probe_deep_gpu_telemetry,
    probe_display_and_render_pipeline, probe_rtx_video_engine, prune_stale_gpu_shader_caches,
    request_apply_browser_web_turbo_uac, request_apply_device_fs_mem_uac,
    request_enable_hags_admin, request_optimize_compiler_dev_runtime_uac,
    request_optimize_creator_tdr_pagefile_uac, request_optimize_pro_audio_mmcss_uac,
    request_optimize_win11_pipeline_and_nvme_uac, request_stream4k60_system_uac,
    request_unlock_onecore_sapi5_voices_uac, run_aaa_gaming_opt_audit_and_bench,
    run_cam_encoder_suite_audit_and_bench, run_creator_web_opt_audit_and_bench,
    run_device_fs_web_suite_audit_and_bench, run_hifi_audio_audit_and_bench,
    run_hyperspeech_audit_and_bench, run_math_compiler_opt_audit_and_bench,
    run_stream4k60_audit_and_bench, run_universal_opt_audit_and_bench, send_mpv_ipc_tier_update,
    set_hyperwin_app_user_model_id, speak_text_mastered_blocking,
    trim_idle_background_working_sets, DeepGpuTelemetry, DisplayRenderAudit, HyperWinAction,
    HyperWinGuiState, HyperWinTab, LiveFrameGenHandle, VideoEngineTelemetry, VoiceOutputMode, HW_H,
    HW_W,
};

#[cfg(windows)]
mod win32_hyperwin {
    use super::*;
    use std::cell::RefCell;
    use std::os::windows::process::CommandExt;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, InvalidateRect, LoadCursorW,
        PostQuitMessage, RegisterClassExW, ShowWindow, TranslateMessage, HWND, IDC_ARROW, LPARAM,
        LRESULT, MSG, PAINTSTRUCT, RECT, WNDCLASSEXW, WPARAM,
    };
    use stackc::win_gdi_hud::blit_rgba_gdi_scaled;
    use stackc::win_tray_common::{
        ffi::{
            create_hicon_from_rgba, AppendMenuW, CreatePopupMenu, DestroyIcon, DestroyMenu,
            GetCursorPos, KillTimer, Point, PostMessageW, RegisterWindowMessageW,
            SetForegroundWindow, SetTimer, ShellExecuteW, Shell_NotifyIconW, TrackPopupMenuEx,
            HICON, MF_SEPARATOR, MF_STRING, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO,
            NIM_ADD, NIM_DELETE, NIM_MODIFY, SW_HIDE, SW_RESTORE, SW_SHOWNORMAL, TPM_BOTTOMALIGN,
            TPM_RIGHTBUTTON, WM_APP, WM_CLOSE, WM_COMMAND, WM_DESTROY, WM_LBUTTONDBLCLK,
            WM_LBUTTONUP, WM_RBUTTONUP, WM_TIMER,
        },
        generate_snazzy_badge_rgba,
    };

    const WM_TRAY: u32 = WM_APP + 42;
    const TIMER_REFRESH: usize = 701;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const VK_RETURN: usize = 0x0D;
    const VK_BACK: usize = 0x08;
    const VK_ESCAPE: usize = 0x1B;

    const CMD_OPEN: usize = 3001;
    const CMD_OPEN_STATS: usize = 3007;
    const CMD_COPY_STATS: usize = 3008;
    const CMD_OPEN_VSR: usize = 3009;
    const CMD_OPEN_AUDIO: usize = 3010;
    const CMD_OPEN_UNIOPT: usize = 3011;
    const CMD_OPEN_CREATOR: usize = 3012;
    const CMD_OPEN_MATH: usize = 3013;
    const CMD_OPEN_SNIFFNET: usize = 3014;
    const CMD_OPEN_HYPER_CONVERTER: usize = 3017;
    const CMD_OPEN_RWKV_CHAT: usize = 3019;
    const CMD_TOGGLE_RWKV_LEARN: usize = 3020;
    const CMD_OPEN_NETSHIELD: usize = 3021;
    const CMD_OPTIMIZE_VLC: usize = 3018;
    const CMD_OPEN_STREAM4K60: usize = 3015;
    const CMD_TOGGLE_STREAM4K60: usize = 3016;
    const CMD_PROF_OBS: usize = 3002;
    const CMD_PROF_BAL: usize = 3003;
    const CMD_PROF_GAME: usize = 3004;
    const CMD_PROF_QUIET: usize = 3005;
    const CMD_YIELD_AI: usize = 3006;
    const CMD_EXIT: usize = 3099;
    const MF_GRAYED: u32 = 0x0000_0001;

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: HWND,
        pidl_root: *const std::ffi::c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: u32,
        lpfn: *const std::ffi::c_void,
        lparam: isize,
        i_image: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            attrs: *mut std::ffi::c_void,
            initial_owner: i32,
            name: *const u16,
        ) -> *mut std::ffi::c_void;
        fn GetLastError() -> u32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(cls: *const u16, name: *const u16) -> HWND;
        fn DestroyWindow(hwnd: HWND) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut std::ffi::c_void;
        fn SHGetPathFromIDListW(pidl: *const std::ffi::c_void, psz_path: *mut u16) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(pv: *mut std::ffi::c_void);
        fn CoInitializeEx(pv_reserved: *mut std::ffi::c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
    }

    struct BgTelemetrySample {
        deep_gpu: DeepGpuTelemetry,
        wifi: WifiNetTelemetry,
        display_audit: DisplayRenderAudit,
        rtx_engine: VideoEngineTelemetry,
    }

    struct AppShell {
        gui: HyperWinGuiState,
        boost_guard: GameBoostGuard,
        live_fg: Option<LiveFrameGenHandle>,
        tray_icons: [HICON; 4],
        active_icon_idx: usize,
        icon_added: bool,
        bg_rx: Option<mpsc::Receiver<BgTelemetrySample>>,
        bg_stop: Arc<AtomicBool>,
        visible: bool,
        allow_exit: bool,
    }

    enum PostWin32Op {
        None,
        ShowWindow,
        HideWindow,
        DestroyWindow,
        PickColdFolder,
        ShellPath(String, bool),
        LaunchSniffnet,
        LaunchNetShield,
        LaunchHyperConverter,
        LaunchRwkvChat,
        ToggleRwkvLearn,
        LaunchUac(fn() -> String),
        LaunchDeviceFsUac(u64),
    }

    static TASKBAR_CREATED_MSG: AtomicU32 = AtomicU32::new(0);

    thread_local! {
        static APP: RefCell<Option<AppShell>> = const { RefCell::new(None) };
    }

    fn with_app_mut<R>(f: impl FnOnce(&mut AppShell) -> R) -> Option<R> {
        APP.with(|cell| {
            let mut guard = cell.try_borrow_mut().ok()?;
            guard.as_mut().map(f)
        })
    }

    fn with_app_ref<R>(f: impl FnOnce(&AppShell) -> R) -> Option<R> {
        APP.with(|cell| {
            let guard = cell.try_borrow().ok()?;
            guard.as_ref().map(f)
        })
    }

    unsafe fn execute_post_win32_op(hwnd: HWND, op: PostWin32Op) -> bool {
        let mut status_update: Option<(Option<String>, String)> = None;
        let mut need_invalidate = false;
        match op {
            PostWin32Op::None => {}
            PostWin32Op::ShowWindow => {
                ShowWindow(hwnd, SW_RESTORE);
                SetForegroundWindow(hwnd as stackc::win_tray_common::ffi::HWND);
                need_invalidate = true;
            }
            PostWin32Op::HideWindow => {
                ShowWindow(hwnd, SW_HIDE);
            }
            PostWin32Op::DestroyWindow => {
                DestroyWindow(hwnd);
            }
            PostWin32Op::PickColdFolder => {
                if let Some(dir) = pick_folder(hwnd) {
                    status_update = Some((Some(dir.clone()), format!("Selected cold folder: {}", dir)));
                }
            }
            PostWin32Op::ShellPath(p, reveal_parent) => {
                open_hyperwin_shell_path(hwnd, &p, reveal_parent);
            }
            PostWin32Op::LaunchSniffnet => {
                status_update = Some((None, launch_or_focus_sniffnet(hwnd)));
            }
            PostWin32Op::LaunchNetShield => {
                status_update = Some((None, launch_or_focus_netshield(hwnd)));
            }
            PostWin32Op::LaunchHyperConverter => {
                status_update = Some((None, launch_or_focus_hyper_converter(hwnd)));
            }
            PostWin32Op::LaunchRwkvChat => {
                status_update = Some((None, launch_or_focus_rwkv_chat(hwnd)));
            }
            PostWin32Op::ToggleRwkvLearn => {
                status_update = Some((None, toggle_rwkv_cont_learn(hwnd)));
            }
            PostWin32Op::LaunchUac(f) => {
                status_update = Some((None, f()));
            }
            PostWin32Op::LaunchDeviceFsUac(pf_mb) => {
                status_update = Some((None, request_apply_device_fs_mem_uac(pf_mb)));
            }
        }
        if let Some((folder_opt, banner)) = status_update {
            with_app_mut(|sh| {
                if let Some(dir) = folder_opt {
                    sh.gui.cold_folder = dir;
                }
                sh.gui.status_banner = banner;
                if sh.visible {
                    sh.gui.render();
                    need_invalidate = true;
                }
            });
        }
        need_invalidate
    }

    fn copy_wide_slice(dst: &mut [u16], msg: &str) {
        dst.fill(0);
        let max_chars = dst.len().saturating_sub(1);
        for (i, u) in msg.encode_utf16().take(max_chars).enumerate() {
            dst[i] = u;
        }
    }

    fn build_tray_nid(
        hwnd: HWND,
        flags: u32,
        hicon: HICON,
        tip: &str,
        balloon: Option<(&str, &str)>,
    ) -> stackc::win_tray_common::ffi::NotifyIconDataW {
        let mut nid: stackc::win_tray_common::ffi::NotifyIconDataW =
            // SAFETY: NotifyIconDataW is plain C POD struct zero-initialized cleanly with exact `cb_size`.
            unsafe { std::mem::zeroed() };
        nid.cb_size = std::mem::size_of::<stackc::win_tray_common::ffi::NotifyIconDataW>() as u32;
        nid.hwnd = hwnd as stackc::win_tray_common::ffi::HWND;
        nid.uid = 1;
        nid.u_flags = flags;
        nid.u_callback_message = WM_TRAY;
        nid.h_icon = hicon;
        copy_wide_slice(&mut nid.sz_tip, tip);
        if let Some((title, body)) = balloon {
            copy_wide_slice(&mut nid.sz_info_title, title);
            copy_wide_slice(&mut nid.sz_info, body);
            nid.dw_info_flags = NIIF_INFO;
            nid.u_timeout_or_version = 6000;
        }
        nid
    }

    fn update_tray(hwnd: HWND, cmd: u32, hicon: HICON, tip: &str) -> bool {
        let nid = build_tray_nid(hwnd, NIF_MESSAGE | NIF_ICON | NIF_TIP, hicon, tip, None);
        // SAFETY: `nid` matches Win32 `NOTIFYICONDATAW` size and valid null-terminated UTF-16 `sz_tip`.
        unsafe { Shell_NotifyIconW(cmd, &nid) != 0 }
    }

    fn update_tray_with_balloon(
        hwnd: HWND,
        cmd: u32,
        hicon: HICON,
        tip: &str,
        title: &str,
        body: &str,
    ) -> bool {
        let nid = build_tray_nid(
            hwnd,
            NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_INFO,
            hicon,
            tip,
            Some((title, body)),
        );
        // SAFETY: `nid` matches Win32 `NOTIFYICONDATAW` size and valid null-terminated UTF-16 buffers.
        unsafe { Shell_NotifyIconW(cmd, &nid) != 0 }
    }

    fn promote_own_win11_tray_icon() -> bool {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let Ok(out) = std::process::Command::new("reg")
            .args([
                "query",
                r"HKCU\Control Panel\NotifyIconSettings",
                "/s",
                "/f",
                "hyperwin_governor.exe",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        else {
            return false;
        };
        if !out.status.success() {
            return false;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut promoted = false;
        for line in stdout.lines() {
            let trimmed = line.trim();
            if let Some(sub) = trimmed.strip_prefix(r"HKEY_CURRENT_USER\Control Panel\NotifyIconSettings\") {
                if !sub.is_empty() && !sub.contains('\\') {
                    let key_path = format!(r"HKCU\Control Panel\NotifyIconSettings\{}", sub);
                    if let Ok(st) = std::process::Command::new("reg")
                        .args(["add", &key_path, "/v", "IsPromoted", "/t", "REG_DWORD", "/d", "1", "/f"])
                        .creation_flags(CREATE_NO_WINDOW)
                        .status()
                    {
                        if st.success() {
                            promoted = true;
                        }
                    }
                }
            }
        }
        promoted
    }

    pub fn stop_running_daemon() -> i32 {
        let cls = to_wide("HyperWinGovernorWnd");
        // SAFETY: `cls` is a valid null-terminated UTF-16 window class string.
        let prev = unsafe { FindWindowW(cls.as_ptr(), std::ptr::null()) };
        if prev.is_null() {
            return 0;
        }
        // SAFETY: `prev` is a live top-level window of our own daemon class.
        unsafe {
            PostMessageW(prev as stackc::win_tray_common::ffi::HWND, WM_COMMAND, CMD_EXIT, 0);
        }
        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            // SAFETY: `cls` is a valid null-terminated UTF-16 window class string.
            let still_there = unsafe { FindWindowW(cls.as_ptr(), std::ptr::null()) };
            if still_there.is_null() {
                break;
            }
        }
        0
    }

    fn pick_folder(hwnd: HWND) -> Option<String> {
        let mut buf = [0u16; 520];
        let title = to_wide("Select Cold Folder for Solid .ptz Archive");
        let mut bi = BrowseInfoW {
            hwnd_owner: hwnd,
            pidl_root: std::ptr::null(),
            psz_display_name: buf.as_mut_ptr(),
            lpsz_title: title.as_ptr(),
            ul_flags: 0x0041,
            lpfn: std::ptr::null(),
            lparam: 0,
            i_image: 0,
        };
        // SAFETY: `bi` buffers outlive `SHBrowseForFolderW` and returned `pidl` is freed with `CoTaskMemFree`.
        unsafe {
            let pidl = SHBrowseForFolderW(&mut bi);
            if pidl.is_null() {
                return None;
            }
            let ok = SHGetPathFromIDListW(pidl, buf.as_mut_ptr()) != 0;
            CoTaskMemFree(pidl);
            if !ok {
                return None;
            }
            let len = buf.iter().position(|&c| c == 0).unwrap_or(0);
            Some(String::from_utf16_lossy(&buf[..len]))
        }
    }

    fn open_hyperwin_shell_path(hwnd: HWND, path: &str, reveal_parent: bool) {
        let target = if reveal_parent {
            Path::new(path)
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string())
        } else {
            path.to_string()
        };
        let op = to_wide("open");
        let f = to_wide(&target);
        // SAFETY: Null-terminated UTF-16 strings passed to Win32 `ShellExecuteW`.
        unsafe {
            ShellExecuteW(
                hwnd as stackc::win_tray_common::ffi::HWND,
                op.as_ptr(),
                f.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            );
        }
    }

    fn finish_hyperwin_action_dispatch(hwnd: HWND, sh: &mut AppShell) {
        sync_hyperwin_boost_guard(sh);
        sh.gui.render();
        refresh_hyperwin_tray_badge(hwnd, sh);
    }

    fn dispatch_hyperwin_process_storage_action(
        sh: &mut AppShell,
        act: HyperWinAction,
    ) -> Result<PostWin32Op, HyperWinAction> {
        let mut post = PostWin32Op::None;
        match act {
            HyperWinAction::PinProcessPCore(name) => {
                sh.gui.cfg.parked_ecore_names.retain(|n| !n.eq_ignore_ascii_case(&name));
                if !sh.gui.cfg.pinned_pcore_names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
                    sh.gui.cfg.pinned_pcore_names.push(name.clone());
                }
                sh.gui.status_banner = format!("Pinned {} -> P-Cores", name);
                sh.gui.refresh_live_tick_opt(false);
            }
            HyperWinAction::ParkProcessECore(name) => {
                sh.gui.cfg.pinned_pcore_names.retain(|n| !n.eq_ignore_ascii_case(&name));
                if !sh.gui.cfg.parked_ecore_names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
                    sh.gui.cfg.parked_ecore_names.push(name.clone());
                }
                sh.gui.status_banner = format!("Parked {} -> E-Cores + EcoQoS", name);
                sh.gui.refresh_live_tick_opt(false);
            }
            HyperWinAction::ResetProcessRule(name) => {
                sh.gui.cfg.pinned_pcore_names.retain(|n| !n.eq_ignore_ascii_case(&name));
                sh.gui.cfg.parked_ecore_names.retain(|n| !n.eq_ignore_ascii_case(&name));
                sh.gui.status_banner = format!("Reset {} to automatic classification", name);
                sh.gui.refresh_live_tick_opt(false);
            }
            HyperWinAction::FocusSearchInput => sh.gui.search_focused = true,
            HyperWinAction::ReindexSearch => {
                sh.gui.local_index = HyperWinLocalIndex::build_from_roots(&sh.gui.cfg.search_roots, 800);
                sh.gui.run_search_now();
                sh.gui.status_banner = format!(
                    "Indexed {} files in {:.1} ms",
                    sh.gui.local_index.entries.len(),
                    sh.gui.local_index.index_ms
                );
            }
            HyperWinAction::RunSearch => {
                sh.gui.run_search_now();
                sh.gui.status_banner = format!("Found {} matches in {:.1} us", sh.gui.search_hits.len(), sh.gui.search_us);
            }
            HyperWinAction::OpenFile(p) => post = PostWin32Op::ShellPath(p, false),
            HyperWinAction::RevealFile(p) => post = PostWin32Op::ShellPath(p, true),
            HyperWinAction::PickColdFolder => post = PostWin32Op::PickColdFolder,
            HyperWinAction::CompressColdFolder => {
                let src = PathBuf::from(&sh.gui.cold_folder);
                let out_ptz = src.with_extension("ptz");
                sh.gui.status_banner = match archive_folder_to_ptz(&src, &out_ptz) {
                    Ok(msg) => msg,
                    Err(e) => format!("PTZ archive failed: {}", e),
                };
            }
            HyperWinAction::ScanTempHygiene => {
                sh.gui.temp_report = scan_safe_temp_hygiene();
                sh.gui.status_banner = format!("Scanned %TEMP%: {} safe stale (>24h) files", sh.gui.temp_report.files.len());
            }
            HyperWinAction::CleanTempHygiene => {
                let (cnt, bytes) = clean_safe_temp_hygiene(&sh.gui.temp_report);
                sh.gui.temp_report = scan_safe_temp_hygiene();
                sh.gui.storage_audit = audit_nvme_and_shader_caches();
                sh.gui.status_banner = format!("Removed {} stale temp files ({:.2} MB freed)", cnt, (bytes as f64) / (1024.0 * 1024.0));
            }
            other => return Err(other),
        }
        Ok(post)
    }

    fn dispatch_hyperwin_net_gpu_stats_action(
        hwnd: HWND,
        sh: &mut AppShell,
        act: HyperWinAction,
    ) -> Result<(), HyperWinAction> {
        match act {
            HyperWinAction::RouteBrowsersIgpu => {
                let paths: Vec<String> = sh.gui.report.processes.iter().map(|p| p.exe_path.clone()).collect();
                let (_, msg) = route_browsers_to_igpu(&paths);
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.status_banner = msg;
            }
            HyperWinAction::RestoreBrowserGpuPrefs => {
                let paths: Vec<String> = sh.gui.report.processes.iter().map(|p| p.exe_path.clone()).collect();
                let (_, msg) = restore_browser_gpu_prefs(&paths);
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.status_banner = msg;
            }
            HyperWinAction::PinFgAppToDgpu => {
                let target_exe = sh
                    .gui
                    .report
                    .processes
                    .iter()
                    .find(|p| p.class == ProcessClass::GameOrIde && !p.exe_path.is_empty())
                    .or_else(|| sh.gui.report.processes.iter().find(|p| p.is_foreground && !p.exe_path.is_empty()))
                    .map(|p| p.exe_path.clone());
                sh.gui.status_banner = match target_exe {
                    Some(exe) => match set_user_gpu_preference(&exe, GpuPrefMode::HighPerfDgpu) {
                        Ok(msg) => {
                            sh.gui.gpu_prefs = list_user_gpu_preferences();
                            msg
                        }
                        Err(e) => format!("GPU pin failed: {}", e),
                    },
                    None => "No game or foreground exe path found to pin".to_string(),
                };
            }
            HyperWinAction::ToggleWifiScanLock => {
                let target_lock = !sh.gui.wifi.scan_locked;
                sh.gui.status_banner = match set_wifi_background_scan_enabled(!target_lock) {
                    Ok(msg) => {
                        sh.boost_guard.manual_wifi_lock_override = Some(target_lock);
                        sh.boost_guard.wifi_scan_locked = target_lock;
                        sh.gui.wifi.scan_locked = target_lock;
                        msg
                    }
                    Err(e) => format!("Wi-Fi scan lock unavailable: {}", e),
                };
            }
            HyperWinAction::BenchDnsPareto => {
                sh.gui.dns_results = benchmark_dns_resolvers_pareto();
                sh.gui.wifi = probe_wifi_and_gateway(sh.gui.wifi.scan_locked);
                if let Some(best) = sh.gui.dns_results.first() {
                    sh.gui.status_banner = format!(
                        "DNS Pareto winner: {} ({}) {:.1}ms (jitter {:.1}ms) | GW {:.1}ms",
                        best.name, best.ip, best.median_ms, best.jitter_ms, sh.gui.wifi.gateway_rtt_ms
                    );
                }
            }
            HyperWinAction::ApplyBestDns => {
                if sh.gui.dns_results.iter().all(|d| d.median_ms <= 0.0) {
                    sh.gui.dns_results = benchmark_dns_resolvers_pareto();
                }
                sh.gui.status_banner = if let Some(best) = sh.gui.dns_results.iter().find(|d| d.pareto_optimal && d.loss_pct < 100.0) {
                    let iface = sh.gui.wifi.interface_desc.clone();
                    match apply_dns_server_on_wifi(&iface, &best.ip) {
                        Ok(msg) | Err(msg) => msg,
                    }
                } else {
                    "No healthy Pareto DNS resolver found".to_string()
                };
            }
            HyperWinAction::ResetDhcpDns => {
                let iface = sh.gui.wifi.interface_desc.clone();
                sh.gui.status_banner = match reset_dns_dhcp_on_wifi(&iface) {
                    Ok(msg) | Err(msg) => msg,
                };
            }
            HyperWinAction::CleanBrowserCrashpads => {
                let (cnt, bytes) = clean_browser_crashpads();
                sh.gui.storage_audit = audit_nvme_and_shader_caches();
                sh.gui.status_banner = format!("Cleaned {} browser crashpad .dmp files ({:.2} MB freed)", cnt, (bytes as f64) / (1024.0 * 1024.0));
            }
            HyperWinAction::ToggleGameTimer1ms => {
                sh.gui.cfg.game_timer_1ms = !sh.gui.cfg.game_timer_1ms;
                sh.gui.status_banner = format!("1ms Game Timer Boost: {}", if sh.gui.cfg.game_timer_1ms { "ENABLED ON GAME" } else { "OFF" });
            }
            HyperWinAction::ToggleWifiLockOnGame => {
                sh.gui.cfg.wifi_scan_lock_on_game = !sh.gui.cfg.wifi_scan_lock_on_game;
                if !sh.gui.cfg.wifi_scan_lock_on_game {
                    sh.boost_guard.manual_wifi_lock_override = None;
                }
                sh.gui.status_banner = format!("Auto Wi-Fi Scan Lock on Game: {}", if sh.gui.cfg.wifi_scan_lock_on_game { "ENABLED" } else { "OFF" });
            }
            HyperWinAction::CopyFullStats => {
                let full_txt = sh.gui.format_full_stats_text();
                stackc::win_tray_common::copy_text_to_clipboard(hwnd as stackc::win_tray_common::ffi::HWND, &full_txt);
                sh.gui.status_banner = "Copied HyperWin Governor 2.2 Full Stats to clipboard".to_string();
            }
            HyperWinAction::EnableWin11FlipVrr => {
                sh.gui.status_banner = match enable_win11_windowed_vrr_global() {
                    Ok(m) | Err(m) => m,
                };
                sh.gui.display_audit = probe_display_and_render_pipeline(
                    sh.gui.report.smooth_score,
                    sh.gui.thermal_forecast.gpu_temp_c as f32,
                    sh.gui.thermal_forecast.vram_used_pct,
                );
            }
            HyperWinAction::RefreshFullStats => {
                sh.gui.deep_gpu = probe_deep_gpu_telemetry();
                sh.gui.wifi = probe_wifi_and_gateway(sh.gui.wifi.scan_locked);
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.storage_audit = audit_nvme_and_shader_caches();
                sh.gui.display_audit = probe_display_and_render_pipeline(
                    sh.gui.report.smooth_score,
                    sh.gui.thermal_forecast.gpu_temp_c as f32,
                    sh.gui.thermal_forecast.vram_used_pct,
                );
                sh.gui.refresh_live_tick();
                sh.gui.status_banner = "Refreshed Full GPU, Display, Wi-Fi & Security Stats".to_string();
            }
            other => return Err(other),
        }
        Ok(())
    }

    fn rescan_hyperwin_security(sh: &mut AppShell) {
        sh.gui.security = run_full_security_shield_scan(
            &sh.gui.report.processes,
            &sh.gui.wifi,
            sh.gui.report.hw.gpu.nvidia_util_pct,
            sh.gui.report.hw.user_idle_secs,
        );
    }

    fn dispatch_hyperwin_security_action(sh: &mut AppShell, act: HyperWinAction) -> Result<(), HyperWinAction> {
        match act {
            HyperWinAction::RunSecurityScan => {
                sh.gui.wifi = probe_wifi_and_gateway(sh.gui.wifi.scan_locked);
                rescan_hyperwin_security(sh);
                sh.gui.status_banner = format!(
                    "Security scan done: {}/{} posture | {} masq | {} suspect TCP",
                    sh.gui.security.posture.passed_count,
                    sh.gui.security.posture.total_count,
                    sh.gui.security.masquerade_count,
                    sh.gui.security.suspect_tcp_count
                );
            }
            HyperWinAction::AcceptPersistenceBaseline => {
                let msg = match save_persistence_baseline(&sh.gui.security.persistence.entries) {
                    Ok(m) | Err(m) => m,
                };
                rescan_hyperwin_security(sh);
                sh.gui.status_banner = msg;
            }
            HyperWinAction::TrustCurrentWifi => {
                let msg = match trust_current_wifi_network(&sh.gui.wifi) {
                    Ok(m) | Err(m) => m,
                };
                rescan_hyperwin_security(sh);
                sh.gui.status_banner = msg;
            }
            HyperWinAction::ArmOrCheckCanary => {
                sh.gui.security.canary = arm_or_check_canary_watch(true);
                sh.gui.status_banner = format!("Canary Watch: {}", sh.gui.security.canary.detail);
            }
            HyperWinAction::ClearClipboardNow => {
                sh.gui.status_banner = match clear_windows_clipboard_now() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::BlockTopSuspectFirewall => {
                let suspect = sh
                    .gui
                    .security
                    .outbound_tcp
                    .iter()
                    .find(|c| c.suspicious && !c.exe_path.is_empty())
                    .map(|c| c.exe_path.clone())
                    .or_else(|| {
                        sh.gui
                            .security
                            .process_alerts
                            .first()
                            .filter(|a| !a.exe_path.is_empty())
                            .map(|a| a.exe_path.clone())
                    });
                sh.gui.status_banner = match suspect {
                    Some(path) => match block_exe_outbound_firewall(&path) {
                        Ok(m) | Err(m) => m,
                    },
                    None => "No suspect outbound process found to firewall-block".to_string(),
                };
            }
            other => return Err(other),
        }
        Ok(())
    }

    fn refresh_stream4k60(sh: &mut AppShell, force_vrr: bool) {
        let vrr = force_vrr || sh.gui.display_audit.vrr_enabled;
        let vram_free = sh.gui.report.hw.gpu.nvidia_vram_total_mb.saturating_sub(sh.gui.thermal_forecast.vram_used_mb);
        sh.gui.stream4k60 = run_stream4k60_audit_and_bench(
            sh.gui.display_audit.current_hz, vrr, sh.gui.display_audit.hags_enabled,
            sh.gui.ultra_fps.dxgi_dup.wgc_shared_ok, sh.gui.deep_gpu.temp_c, vram_free,
            sh.gui.universal_opt.sys_opt.bar1_used_mb, sh.gui.universal_opt.sys_opt.bar1_total_mb,
            sh.gui.wifi.gateway_jitter_ms as f32,
        );
    }

    fn dispatch_hyperwin_stream4k60_action(sh: &mut AppShell, act: HyperWinAction) -> Result<PostWin32Op, HyperWinAction> {
        let mut post = PostWin32Op::None;
        match act {
            HyperWinAction::SetVideoTabStream4k60View => {
                sh.gui.video_tab_studio_view = false;
                sh.gui.video_tab_stream4k60_view = true;
                if sh.gui.stream4k60.cadence_rows.is_empty() { refresh_stream4k60(sh, false); }
                sh.gui.status_banner = sh.gui.stream4k60.budget.policy_reason.clone();
            }
            HyperWinAction::AuditStream4k60 => {
                refresh_stream4k60(sh, false);
                sh.gui.status_banner = sh.gui.stream4k60.summary_line.clone();
            }
            HyperWinAction::ToggleStream4k60Lock => {
                sh.gui.stream4k60_lock_active = !sh.gui.stream4k60_lock_active;
                if sh.gui.stream4k60_lock_active {
                    let _ = yield_background_ai_vram();
                    let _ = enable_win11_windowed_vrr_global();
                    let _ = set_wifi_background_scan_enabled(false);
                    let _ = pin_audiodg_to_pcores(sh.gui.report.p_core_mask as u64);
                    apply_governor_plan(&mut sh.gui.report, true);
                    let _ = export_stream4k60_kit();
                    refresh_stream4k60(sh, true);
                    sh.gui.status_banner = format!("4K60 LOCK ACTIVE | {} | Kit exported", sh.gui.stream4k60.budget.policy_reason);
                } else {
                    let _ = set_wifi_background_scan_enabled(true);
                    sh.gui.status_banner = "4K60 Stream Lock released (Wi-Fi scan restored)".to_string();
                }
            }
            HyperWinAction::ExportStream4k60Kit => {
                sh.gui.status_banner = match export_stream4k60_kit() { Ok(m) | Err(m) => m };
            }
            HyperWinAction::ApplyStream4k60SystemUac => {
                post = PostWin32Op::LaunchUac(request_stream4k60_system_uac);
            }
            other => return Err(other),
        }
        Ok(post)
    }

    fn dispatch_hyperwin_vsr_action(sh: &mut AppShell, act: HyperWinAction) -> Result<PostWin32Op, HyperWinAction> {
        let act = match dispatch_hyperwin_stream4k60_action(sh, act) {
            Ok(post) => return Ok(post),
            Err(rem) => rem,
        };
        let mut post = PostWin32Op::None;
        match act {
            HyperWinAction::AuditRtxVsr => {
                let eng = probe_rtx_video_engine();
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.refresh_rtx_vsr_state(Some(eng), true);
                sh.gui.status_banner = format!(
                    "VSR+FPS Audit: {} (L{}) | Q={} | Skip={:.0}% | CUDA={}",
                    sh.gui.rtx_vsr.policy_mode.short_code(),
                    sh.gui.rtx_vsr.recommended_vsr_level,
                    sh.gui.video_fps.rls_swapchain_depth,
                    sh.gui.video_fps.bench.static_tile_skip_pct,
                    sh.gui.video_fps.cadence.cuda_nvrtc_ready
                );
            }
            HyperWinAction::ApplyDualBrowserVsrSplit => {
                let paths: Vec<String> = sh.gui.report.processes.iter().map(|p| p.exe_path.clone()).collect();
                let msg = apply_dual_browser_vsr_split(&paths);
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.refresh_rtx_vsr_state(None, false);
                sh.gui.status_banner = msg;
            }
            HyperWinAction::PinVideoAppsToRtxVsr => {
                let paths: Vec<String> = sh.gui.report.processes.iter().map(|p| p.exe_path.clone()).collect();
                let msg = apply_pin_video_apps_to_rtx(&paths);
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.refresh_rtx_vsr_state(None, false);
                sh.gui.status_banner = msg;
            }
            HyperWinAction::CycleVsrTargetMode => {
                sh.gui.vsr_override = sh.gui.vsr_override.cycle_vsr_target();
                sh.gui.refresh_rtx_vsr_state(None, false);
                sh.gui.status_banner = format!(
                    "RTX VSR Target Mode: {} -> L{}",
                    sh.gui.vsr_override.label(),
                    sh.gui.rtx_vsr.recommended_vsr_level
                );
            }
            HyperWinAction::RunVideoFpsQualityBench => {
                let eng = probe_rtx_video_engine();
                sh.gui.refresh_rtx_vsr_state(Some(eng), true);
                let b = &sh.gui.video_fps.bench;
                sh.gui.status_banner = format!(
                    "Bench ({:.1}ms): Skip={:.1}% ({:.2}x) | Poly4+rANS={:.2}x @ {:.0}MB/s | Best={}",
                    b.ran_ms,
                    b.static_tile_skip_pct,
                    b.baltrit_skip_speedup,
                    b.rans_frame_cache_ratio,
                    b.rans_encode_mbs,
                    b.best_mode_name
                );
            }
            HyperWinAction::ExportV24RenderSuite => {
                sh.gui.status_banner = match export_hyperwin_v24_render_suite(
                    &sh.gui.video_fps.cadence,
                    sh.gui.video_fps.rls_swapchain_depth,
                    sh.gui.video_sync.dwm.exact_hz,
                ) {
                    Ok(m) | Err(m) => m,
                };
                sh.gui.refresh_rtx_vsr_state(None, false);
            }
            HyperWinAction::OptimizeAllVideoSync => {
                let vrr_msg = match enable_win11_windowed_vrr_global() {
                    Ok(m) | Err(m) => m,
                };
                let paths: Vec<String> = sh.gui.report.processes.iter().map(|p| p.exe_path.clone()).collect();
                let split_msg = apply_dual_browser_vsr_split(&paths);
                let _ = export_hyperwin_v24_render_suite(
                    &sh.gui.video_fps.cadence,
                    sh.gui.video_fps.rls_swapchain_depth,
                    sh.gui.video_sync.dwm.exact_hz,
                );
                let eng = probe_rtx_video_engine();
                sh.gui.gpu_prefs = list_user_gpu_preferences();
                sh.gui.display_audit = probe_display_and_render_pipeline(
                    sh.gui.report.smooth_score,
                    sh.gui.thermal_forecast.gpu_temp_c as f32,
                    sh.gui.thermal_forecast.vram_used_pct,
                );
                sh.gui.refresh_rtx_vsr_state(Some(eng), false);
                let ipc_ok = send_mpv_ipc_tier_update(
                    &sh.gui.ultra_fps.active_mpv_tier,
                    sh.gui.ultra_fps.fovea_plan.pole1.0,
                    sh.gui.ultra_fps.fovea_plan.pole1.1,
                );
                sh.gui.status_banner = format!(
                    "Ultra Sync: {} | {} | MPO={} | IPC={}",
                    vrr_msg, split_msg, sh.gui.ultra_fps.mpo_directflip_ready, ipc_ok
                );
            }
            HyperWinAction::UnlockHagsAdmin => {
                post = PostWin32Op::LaunchUac(request_enable_hags_admin);
            }
            HyperWinAction::AuditHiFiAudio => {
                sh.gui.hifi_audio =
                    run_hifi_audio_audit_and_bench(sh.gui.report.p_core_mask as u64);
                sh.gui.status_banner = format!("Hi-Fi Audio: {}", sh.gui.hifi_audio.summary);
            }
            HyperWinAction::PinAudiodgPCore => {
                sh.gui.status_banner =
                    pin_audiodg_to_pcores(sh.gui.report.p_core_mask as u64);
                sh.gui.hifi_audio =
                    run_hifi_audio_audit_and_bench(sh.gui.report.p_core_mask as u64);
            }
            HyperWinAction::OptimizeProAudioMmcss => {
                post = PostWin32Op::LaunchUac(request_optimize_pro_audio_mmcss_uac);
            }
            HyperWinAction::ExportHiFiAudioKit => {
                sh.gui.status_banner = match export_hifi_audio_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::AuditUniversalOpt => {
                sh.gui.universal_opt = run_universal_opt_audit_and_bench(
                    sh.gui.display_audit.vrr_enabled,
                    sh.gui.display_audit.hags_enabled,
                    sh.gui.display_audit.windowed_opt_enabled,
                    sh.gui.video_sync.dwm.exact_hz,
                );
                sh.gui.status_banner = sh.gui.universal_opt.summary.clone();
            }
            HyperWinAction::PruneStaleGpuCaches => {
                sh.gui.status_banner = prune_stale_gpu_shader_caches(14);
                sh.gui.universal_opt = run_universal_opt_audit_and_bench(
                    sh.gui.display_audit.vrr_enabled,
                    sh.gui.display_audit.hags_enabled,
                    sh.gui.display_audit.windowed_opt_enabled,
                    sh.gui.video_sync.dwm.exact_hz,
                );
            }
            HyperWinAction::TrimIdleWorkingSets => {
                sh.gui.status_banner = trim_idle_background_working_sets();
                sh.gui.universal_opt = run_universal_opt_audit_and_bench(
                    sh.gui.display_audit.vrr_enabled,
                    sh.gui.display_audit.hags_enabled,
                    sh.gui.display_audit.windowed_opt_enabled,
                    sh.gui.video_sync.dwm.exact_hz,
                );
            }
            HyperWinAction::UnlockWin11PipelineTrim => {
                post = PostWin32Op::LaunchUac(request_optimize_win11_pipeline_and_nvme_uac);
            }
            HyperWinAction::ExportUniversalOptKit => {
                sh.gui.status_banner = match export_universal_opt_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::AuditCreatorWebOpt => {
                sh.gui.creator_web = run_creator_web_opt_audit_and_bench(
                    sh.gui.report.hw.gpu.nvidia_vram_total_mb,
                    sh.gui.report.hw.ram_total_mb,
                );
                sh.gui.status_banner = sh.gui.creator_web.summary.clone();
            }
            HyperWinAction::ApplyBrowserWebTurbo => {
                post = PostWin32Op::LaunchUac(request_apply_browser_web_turbo_uac);
            }
            HyperWinAction::PinCreatorAppsRtx => {
                sh.gui.status_banner = pin_creator_apps_to_rtx();
                sh.gui.creator_web = run_creator_web_opt_audit_and_bench(
                    sh.gui.report.hw.gpu.nvidia_vram_total_mb,
                    sh.gui.report.hw.ram_total_mb,
                );
            }
            HyperWinAction::OptimizeCreatorTdrPagefile => {
                post = PostWin32Op::LaunchUac(request_optimize_creator_tdr_pagefile_uac);
            }
            HyperWinAction::ExportCreatorDbWebKit => {
                sh.gui.status_banner = match export_creator_db_web_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::SetDevTabView(math_view) => {
                sh.gui.creator_tab_math_view = math_view;
                sh.gui.status_banner = if math_view {
                    sh.gui.math_compiler.summary.clone()
                } else {
                    sh.gui.creator_web.summary.clone()
                };
            }
            HyperWinAction::AuditMathCompilerOpt => {
                sh.gui.math_compiler = run_math_compiler_opt_audit_and_bench();
                sh.gui.status_banner = sh.gui.math_compiler.summary.clone();
            }
            HyperWinAction::OptimizeCompilerDevRuntime => {
                post = PostWin32Op::LaunchUac(request_optimize_compiler_dev_runtime_uac);
            }
            HyperWinAction::ExportMathCompilerPgoKit => {
                sh.gui.status_banner = match export_math_compiler_pgo_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::SetAudioTabSpeechView(speech_view) => {
                sh.gui.hifi_tab_speech_view = speech_view;
                sh.gui.status_banner = if speech_view {
                    if sh.gui.speech_suite.summary.is_empty() {
                        sh.gui.speech_suite = run_hyperspeech_audit_and_bench();
                    }
                    format!("HyperSpeech: {}", sh.gui.speech_suite.summary)
                } else {
                    format!("Hi-Fi Audio: {}", sh.gui.hifi_audio.summary)
                };
            }
            HyperWinAction::AuditHyperSpeech => {
                sh.gui.speech_suite = run_hyperspeech_audit_and_bench();
                sh.gui.status_banner = format!("HyperSpeech: {}", sh.gui.speech_suite.summary);
            }
            HyperWinAction::UnlockOneCoreVoices => {
                post = PostWin32Op::LaunchUac(request_unlock_onecore_sapi5_voices_uac);
            }
            HyperWinAction::TestHyperSpeechVoice => {
                sh.gui.status_banner = "Speaking HyperSpeech 48kHz Hi-Fi voice check...".to_string();
                std::thread::spawn(|| {
                    let _ = speak_text_mastered_blocking(
                        "HyperSpeech 48 kilohertz voice mastering and RWKV voice link ready.",
                        VoiceOutputMode::WinMastered,
                    );
                });
            }
            HyperWinAction::ExportHyperSpeechKit => {
                sh.gui.status_banner = match export_hyperspeech_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::SetNetTabAaaView(aaa) => {
                sh.gui.net_tab_aaa_view = aaa;
                sh.gui.status_banner = sh.gui.aaa_gaming.summary.clone();
            }
            HyperWinAction::AuditAaaGaming | HyperWinAction::PrewarmPsoCaches => {
                let prewarm = matches!(act, HyperWinAction::PrewarmPsoCaches);
                if prewarm {
                    sh.gui.aaa_gaming.pso_cache = audit_and_prewarm_pso_caches(true);
                    sh.gui.status_banner = format!(
                        "PSO Standby Warm: {:.1} MB in {:.1}ms",
                        sh.gui.aaa_gaming.pso_cache.prewarmed_mb,
                        sh.gui.aaa_gaming.pso_cache.prewarm_ms
                    );
                } else {
                    sh.gui.aaa_gaming = run_aaa_gaming_opt_audit_and_bench(
                        sh.gui.thermal_forecast.vram_used_mb,
                        sh.gui.report.hw.gpu.nvidia_vram_total_mb,
                        sh.gui.display_audit.max_hz,
                        sh.gui.deep_gpu.gpu_util_pct.max(sh.gui.report.hw.gpu.nvidia_util_pct),
                        sh.gui.display_audit.hags_enabled,
                        sh.gui.display_audit.vrr_enabled,
                        false,
                    );
                    sh.gui.status_banner = sh.gui.aaa_gaming.summary.clone();
                }
            }
            HyperWinAction::ExportAaaGamingKit => {
                sh.gui.status_banner = match export_aaa_gaming_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::SetVideoTabStudioView(studio) => {
                sh.gui.video_tab_stream4k60_view = false;
                sh.gui.video_tab_studio_view = studio;
                sh.gui.status_banner = if studio {
                    if sh.gui.cam_encoder.presets.is_empty() {
                        sh.gui.cam_encoder = run_cam_encoder_suite_audit_and_bench();
                    }
                    sh.gui.cam_encoder.status_note.clone()
                } else {
                    sh.gui.rtx_vsr.policy_reason.clone()
                };
            }
            HyperWinAction::AuditCamEncoder => {
                sh.gui.cam_encoder = run_cam_encoder_suite_audit_and_bench();
                sh.gui.status_banner = sh.gui.cam_encoder.status_note.clone();
            }
            HyperWinAction::CycleStudioProfile => {
                let len = sh.gui.cam_encoder.presets.len().max(1);
                sh.gui.studio_profile_idx = (sh.gui.studio_profile_idx + 1) % len;
                if let Some(p) = sh.gui.cam_encoder.presets.get(sh.gui.studio_profile_idx) {
                    sh.gui.status_banner = format!("Preset: {} -> {}", p.short_name, p.summary_line);
                }
            }
            HyperWinAction::ApplyVideoChatBoost => {
                sh.gui.status_banner = match apply_video_chat_boost_now() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::ExportCamEncoderKit => {
                sh.gui.status_banner = match export_cam_encoder_social_kit() {
                    Ok(m) | Err(m) => m,
                };
            }
            HyperWinAction::SetUniTabDevFsView(v) => {
                sh.gui.uni_tab_devfs_view = v;
                if v && sh.gui.dev_fs_web.msix_plan.is_empty() {
                    sh.gui.dev_fs_web = run_device_fs_web_suite_audit_and_bench();
                }
                sh.gui.status_banner = if v { sh.gui.dev_fs_web.summary.clone() } else { sh.gui.universal_opt.summary.clone() };
            }
            HyperWinAction::AuditDeviceFsWeb => {
                sh.gui.dev_fs_web = run_device_fs_web_suite_audit_and_bench();
                sh.gui.status_banner = sh.gui.dev_fs_web.summary.clone();
            }
            HyperWinAction::CleanSafeWebCaches => {
                sh.gui.status_banner = match clean_safe_web_fs_caches() { Ok(m) | Err(m) => m };
                sh.gui.dev_fs_web = run_device_fs_web_suite_audit_and_bench();
            }
            HyperWinAction::OptimizeDeviceFsUac => {
                post = PostWin32Op::LaunchDeviceFsUac(sh.gui.dev_fs_web.fs_mem.recommended_fixed_pagefile_mb);
            }
            HyperWinAction::ExportDeviceFsWebKit => {
                sh.gui.status_banner = match export_device_fs_web_kit() { Ok(m) | Err(m) => m };
            }
            other => return Err(other),
        }
        Ok(post)
    }

    fn dispatch_hyperwin_action(hwnd: HWND, sh: &mut AppShell, act: HyperWinAction) -> PostWin32Op {
        let act = match dispatch_hyperwin_process_storage_action(sh, act) {
            Ok(post) => {
                finish_hyperwin_action_dispatch(hwnd, sh);
                return post;
            }
            Err(rem) => rem,
        };
        let act = match dispatch_hyperwin_net_gpu_stats_action(hwnd, sh, act) {
            Ok(()) => {
                finish_hyperwin_action_dispatch(hwnd, sh);
                return PostWin32Op::None;
            }
            Err(rem) => rem,
        };
        let act = match dispatch_hyperwin_security_action(sh, act) {
            Ok(()) => {
                finish_hyperwin_action_dispatch(hwnd, sh);
                return PostWin32Op::None;
            }
            Err(rem) => rem,
        };
        let act = match dispatch_hyperwin_vsr_action(sh, act) {
            Ok(post) => {
                finish_hyperwin_action_dispatch(hwnd, sh);
                return post;
            }
            Err(rem) => rem,
        };
        let mut post = PostWin32Op::None;
        match act {
            HyperWinAction::None => {}
            HyperWinAction::SwitchTab(tab) => {
                sh.gui.tab = tab;
                sh.gui.search_focused = tab == HyperWinTab::Search;
                if tab == HyperWinTab::SecurityShield {
                    sh.gui.security = run_full_security_shield_scan(
                        &sh.gui.report.processes,
                        &sh.gui.wifi,
                        sh.gui.report.hw.gpu.nvidia_util_pct,
                        sh.gui.report.hw.user_idle_secs,
                    );
                }
            }
            HyperWinAction::SetProfile(p) => {
                sh.gui.cfg.profile = p;
                if p != GovernorProfile::Observe {
                    sh.gui.cfg.active_govern = true;
                }
                sh.gui.status_banner = format!("Profile switched to {}", p.label());
                sh.gui.refresh_live_tick_opt(false);
            }
            HyperWinAction::ToggleActiveGovern => {
                sh.gui.cfg.active_govern = !sh.gui.cfg.active_govern;
                if sh.gui.cfg.active_govern && sh.gui.cfg.profile == GovernorProfile::Observe {
                    sh.gui.cfg.profile = GovernorProfile::Balanced;
                }
                sh.gui.status_banner = format!(
                    "Live Governance {} ({})",
                    if sh.gui.cfg.active_govern { "ENABLED" } else { "OBSERVE-ONLY" },
                    sh.gui.cfg.profile.label()
                );
                sh.gui.refresh_live_tick_opt(false);
            }
            HyperWinAction::ApplyOnceNow => {
                if sh.gui.cfg.profile == GovernorProfile::Observe {
                    sh.gui.cfg.profile = GovernorProfile::Balanced;
                }
                apply_governor_plan(&mut sh.gui.report, true);
                sh.gui.status_banner = format!(
                    "Applied P/E + EcoQoS pass to {} processes",
                    sh.gui.report.actions_applied
                );
            }
            HyperWinAction::YieldAiVram => {
                let msg = yield_background_ai_vram();
                sh.gui.stats_history.total_vram_yields += 1;
                sh.gui.status_banner = msg;
                sh.gui.refresh_live_tick_opt(false);
            }
            HyperWinAction::OpenSniffnet => post = PostWin32Op::LaunchSniffnet,
            HyperWinAction::OpenNetShield => post = PostWin32Op::LaunchNetShield,
            HyperWinAction::OpenHyperConverter => post = PostWin32Op::LaunchHyperConverter,
            HyperWinAction::OpenRwkvChat => post = PostWin32Op::LaunchRwkvChat,
            HyperWinAction::SaveConfig => match save_hyperwin_config(&sh.gui.cfg) {
                Ok(()) => sh.gui.status_banner = "Saved HyperWin configuration cleanly".to_string(),
                Err(e) => sh.gui.status_banner = format!("Config save error: {}", e),
            },
            HyperWinAction::MinimizeToTray => {
                sh.visible = false;
                post = PostWin32Op::HideWindow;
            }
            HyperWinAction::ToggleLiveFrameGen => {
                if let Some(mut fg) = sh.live_fg.take() {
                    fg.stop();
                    sh.gui.live_fg_stats = Default::default();
                    sh.gui.status_banner = "Live 144Hz Ada OFA Frame-Gen overlay stopped".to_string();
                } else {
                    match LiveFrameGenHandle::start(2) {
                        Ok(fg) => {
                            sh.gui.live_fg_stats = fg.stats_snapshot();
                            sh.gui.status_banner = sh.gui.live_fg_stats.status_note.clone();
                            sh.live_fg = Some(fg);
                        }
                        Err(e) => {
                            sh.gui.status_banner = format!("Live FG start error: {}", e);
                        }
                    }
                }
            }
            _ => {}
        }
        finish_hyperwin_action_dispatch(hwnd, sh);
        post
    }

    fn choose_tray_icon_idx(sh: &AppShell) -> usize {
        if sh.gui.report.vram_contention
            || sh.gui.security.masquerade_count > 0
            || sh.gui.wifi.bufferbloat_detected
            || !sh.gui.sniffnet_watch.suspicious.is_empty()
            || !sh.gui.sniffnet_watch.issues.is_empty()
        {
            2 // Amber alert/contention
        } else if sh.gui.report.has_active_game || sh.boost_guard.timer_1ms_active {
            1 // Cyan Game Boost Active
        } else if sh.gui.cfg.profile == GovernorProfile::Observe {
            3 // Slate Observe
        } else {
            0 // Emerald Healthy
        }
    }

    fn refresh_hyperwin_tray_badge(hwnd: HWND, sh: &mut AppShell) {
        sh.active_icon_idx = choose_tray_icon_idx(sh);
        let tip = format!(
            "HyperWin 4.3 | {} | RAM {}MB | {}C @ {}Hz | Net{} Sus{}",
            sh.gui.cfg.profile.profile_id(),
            sh.gui.report.hw.ram_avail_mb,
            sh.gui.report.hw.gpu.nvidia_temp_c,
            sh.gui.display_audit.current_hz,
            sh.gui.sniffnet_watch.net_health_score,
            sh.gui.sniffnet_watch.suspicious.len()
        );
        let cmd = if sh.icon_added { NIM_MODIFY } else { NIM_ADD };
        let ok = update_tray(hwnd, cmd, sh.tray_icons[sh.active_icon_idx], &tip);
        if ok || cmd == NIM_ADD {
            sh.icon_added = ok;
        }
    }

    fn sync_hyperwin_boost_guard(sh: &mut AppShell) {
        let should_boost = sh.gui.cfg.active_govern
            && sh.gui.cfg.profile != GovernorProfile::Observe
            && (sh.gui.report.has_active_game || sh.gui.video_sync.video_1ms_boost_recommended);
        sh.gui.game_boost_status = sh.boost_guard.sync_game_boost_state(
            should_boost,
            sh.gui.cfg.game_timer_1ms,
            sh.gui.cfg.wifi_scan_lock_on_game,
            sh.gui.report.hw.on_ac_power,
            sh.gui.report.smooth_score,
        );
        sh.gui.wifi.scan_locked = sh.boost_guard.wifi_scan_locked;
    }

    fn popup_hyperwin_menu_items(hwnd: HWND, items: &[(usize, &str)]) {
        // SAFETY: Standard Win32 popup menu APIs on valid `hwnd`; menu is destroyed immediately after tracking.
        unsafe {
            let menu = CreatePopupMenu();
            if menu.is_null() {
                return;
            }
            for &(id, lbl) in items {
                if id == 0 {
                    AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
                } else if id == usize::MAX {
                    let w = to_wide(lbl);
                    AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, w.as_ptr());
                } else {
                    let w = to_wide(lbl);
                    AppendMenuW(menu, MF_STRING, id, w.as_ptr());
                }
            }
            let mut pt = Point::default();
            GetCursorPos(&mut pt);
            SetForegroundWindow(hwnd as stackc::win_tray_common::ffi::HWND);
            TrackPopupMenuEx(
                menu,
                TPM_RIGHTBUTTON | TPM_BOTTOMALIGN,
                pt.x,
                pt.y,
                hwnd as stackc::win_tray_common::ffi::HWND,
                std::ptr::null(),
            );
            DestroyMenu(menu);
        }
    }

    fn launch_or_focus_sniffnet(hwnd: HWND) -> String {
        let title = to_wide("Sniffnet");
        let prev = unsafe { FindWindowW(std::ptr::null(), title.as_ptr()) };
        if !prev.is_null() {
            unsafe {
                ShowWindow(prev, SW_RESTORE);
                SetForegroundWindow(prev as stackc::win_tray_common::ffi::HWND);
            }
            return "Focused Sniffnet Network Monitor".to_string();
        }
        let mut cands = Vec::new();
        if let Ok(cur) = std::env::current_exe() {
            if let Some(dir) = cur.parent() {
                cands.push(dir.join("hyperwin_sniffnet.exe"));
            }
        }
        cands.push(std::path::PathBuf::from(
            r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\target\release\hyperwin_sniffnet.exe",
        ));
        cands.push(std::path::PathBuf::from(
            r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\apps\hyperwin_sniffnet\target\release\sniffnet.exe",
        ));
        for exe in cands {
            if exe.is_file() {
                let op = to_wide("open");
                let f = to_wide(&exe.to_string_lossy());
                let dir = exe
                    .parent()
                    .map(|p| to_wide(&p.to_string_lossy()))
                    .unwrap_or_else(|| vec![0]);
                unsafe {
                    ShellExecuteW(
                        hwnd as stackc::win_tray_common::ffi::HWND,
                        op.as_ptr(),
                        f.as_ptr(),
                        std::ptr::null(),
                        dir.as_ptr(),
                        SW_SHOWNORMAL,
                    );
                }
                return format!("Launched {}", exe.display());
            }
        }
        "hyperwin_sniffnet.exe not found (run MSI sync or build)".to_string()
    }

    fn launch_or_focus_netshield(hwnd: HWND) -> String {
        let cls = to_wide("NetShieldBoostDashboard");
        let prev = unsafe { FindWindowW(cls.as_ptr(), std::ptr::null()) };
        if !prev.is_null() {
            unsafe {
                ShowWindow(prev, SW_RESTORE);
                SetForegroundWindow(prev as stackc::win_tray_common::ffi::HWND);
            }
            return "Focused NetShieldBoost Defender".to_string();
        }
        let mut cands = Vec::new();
        if let Ok(cur) = std::env::current_exe() {
            if let Some(dir) = cur.parent() {
                cands.push(dir.join("netshield_boost.exe"));
            }
        }
        cands.push(std::path::PathBuf::from(
            r"C:\Program Files\NetShieldBoost\netshield_boost.exe",
        ));
        cands.push(std::path::PathBuf::from(
            r"C:\Program Files\HyperWin Governor\netshield_boost.exe",
        ));
        cands.push(std::path::PathBuf::from(
            r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\target\release\netshield_boost.exe",
        ));
        for exe in cands {
            if exe.is_file() {
                let op = to_wide("open");
                let f = to_wide(&exe.to_string_lossy());
                let arg = to_wide("--gui");
                let dir = exe
                    .parent()
                    .map(|p| to_wide(&p.to_string_lossy()))
                    .unwrap_or_else(|| vec![0]);
                unsafe {
                    ShellExecuteW(
                        hwnd as stackc::win_tray_common::ffi::HWND,
                        op.as_ptr(),
                        f.as_ptr(),
                        arg.as_ptr(),
                        dir.as_ptr(),
                        SW_SHOWNORMAL,
                    );
                }
                return format!("Launched {}", exe.display());
            }
        }
        "netshield_boost.exe not found (run MSI sync or build)".to_string()
    }

    fn launch_or_focus_hyper_converter(hwnd: HWND) -> String {
        let mut cands = Vec::new();
        if let Ok(cur) = std::env::current_exe() {
            if let Some(dir) = cur.parent() { cands.push(dir.join("hyper_converter.exe")); }
        }
        cands.push(std::path::PathBuf::from(r"C:\Program Files\HyperWin Governor\hyper_converter.exe"));
        cands.push(std::path::PathBuf::from(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\target\release\hyper_converter.exe"));
        if let Ok(la) = std::env::var("LOCALAPPDATA") {
            cands.push(std::path::PathBuf::from(la).join("Programs").join("SAE_Runner").join("hyper_converter.exe"));
        }
        let Some(exe) = cands.into_iter().find(|p| p.is_file()) else {
            return "hyper_converter.exe not found (build or sync)".to_string();
        };
        let (op, f) = (to_wide("open"), to_wide(&exe.to_string_lossy()));
        let dir = exe.parent().map(|p| to_wide(&p.to_string_lossy())).unwrap_or_else(|| vec![0]);
        unsafe { ShellExecuteW(hwnd as stackc::win_tray_common::ffi::HWND, op.as_ptr(), f.as_ptr(), std::ptr::null(), dir.as_ptr(), SW_SHOWNORMAL); }
        format!("Launched {}", exe.display())
    }

    fn find_rwkv_chat_exe() -> Option<std::path::PathBuf> {
        let mut cands = Vec::new();
        if let Ok(cur) = std::env::current_exe() {
            if let Some(dir) = cur.parent() { cands.push(dir.join("hyper_rwkv_chat.exe")); }
        }
        cands.push(std::path::PathBuf::from(r"C:\Program Files\HyperWin Governor\hyper_rwkv_chat.exe"));
        cands.push(std::path::PathBuf::from(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\target\release-max\hyper_rwkv_chat.exe"));
        cands.push(std::path::PathBuf::from(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\target\release\hyper_rwkv_chat.exe"));
        if let Ok(la) = std::env::var("LOCALAPPDATA") {
            cands.push(std::path::PathBuf::from(la).join("Programs").join("SAE_Runner").join("hyper_rwkv_chat.exe"));
        }
        cands.into_iter().find(|p| p.is_file())
    }

    fn launch_or_focus_rwkv_chat(hwnd: HWND) -> String {
        let Some(exe) = find_rwkv_chat_exe() else {
            return "hyper_rwkv_chat.exe not found (build or reinstall HyperWin v4.9.0)".to_string();
        };
        let (op, f) = (to_wide("open"), to_wide(&exe.to_string_lossy()));
        let dir = exe.parent().map(|p| to_wide(&p.to_string_lossy())).unwrap_or_else(|| vec![0]);
        unsafe { ShellExecuteW(hwnd as stackc::win_tray_common::ffi::HWND, op.as_ptr(), f.as_ptr(), std::ptr::null(), dir.as_ptr(), SW_SHOWNORMAL); }
        format!("Launched {}", exe.display())
    }

    fn toggle_rwkv_cont_learn(hwnd: HWND) -> String {
        let cls = to_wide("HyperRwkvLatentChat");
        let existing = unsafe { FindWindowW(cls.as_ptr(), std::ptr::null()) };
        if !existing.is_null() {
            let wm_name = to_wide("HyperRwkvToggleContLearn");
            let wm_toggle = unsafe { RegisterWindowMessageW(wm_name.as_ptr()) };
            if wm_toggle != 0 {
                unsafe {
                    PostMessageW(existing as stackc::win_tray_common::ffi::HWND, wm_toggle, 0, 0);
                }
                return "Toggled HyperRWKV Continuous Learning Mode (<= 1 MB/s cap).".to_string();
            }
        }
        let Some(exe) = find_rwkv_chat_exe() else {
            return "hyper_rwkv_chat.exe not found (build or reinstall HyperWin v4.9.0)".to_string();
        };
        let (op, f, arg) = (to_wide("open"), to_wide(&exe.to_string_lossy()), to_wide("--start-learning"));
        let dir = exe.parent().map(|p| to_wide(&p.to_string_lossy())).unwrap_or_else(|| vec![0]);
        unsafe { ShellExecuteW(hwnd as stackc::win_tray_common::ffi::HWND, op.as_ptr(), f.as_ptr(), arg.as_ptr(), dir.as_ptr(), SW_SHOWNORMAL); }
        "Launched HyperRWKV with Continuous Learning ON (<= 1 MB/s cap).".to_string()
    }

    fn popup_hyperwin_left_menu(hwnd: HWND) {
        let items: &[(usize, &str)] = &[
            (usize::MAX, "HyperWin Governor 4.3 (Daemon)"),
            (0, "-"),
            (CMD_OPEN, "Open HyperWin Dashboard"),
            (CMD_OPEN_SNIFFNET, "Open Sniffnet Network Monitor"),
            (CMD_OPEN_NETSHIELD, "Open NetShieldBoost (DDoS + Timing Shield)"),
            (CMD_OPEN_HYPER_CONVERTER, "Open Hyper Converter (4K60 DoVi + 24/96 FLAC)"),
            (CMD_OPEN_RWKV_CHAT, "Open HyperRWKV Chat (Latent RWKV-7 3B)"),
            (CMD_TOGGLE_RWKV_LEARN, "Toggle HyperRWKV Continuous Learning (<=1 MB/s)"),
            (CMD_OPTIMIZE_VLC, "Optimize VLC 3.0 (RTX VSR + WASAPI + RC)"),
            (CMD_OPEN_STATS, "Open Full Stats & Sparklines"),
            (CMD_OPEN_VSR, "Open RTX Video / VSR Optimizer"),
            (CMD_OPEN_STREAM4K60, "Open 4K60 Video Stream Optimizer"),
            (CMD_TOGGLE_STREAM4K60, "Toggle 4K60 Stream Lock Mode"),
            (CMD_OPEN_AUDIO, "Open Hi-Fi 24-bit Audio"),
            (CMD_OPEN_UNIOPT, "Open Universal Video & Sys Opt"),
            (CMD_OPEN_CREATOR, "Open Creator, DB & Web Turbo"),
            (CMD_OPEN_MATH, "Open Extreme Math & Compiler 3.3"),
            (CMD_COPY_STATS, "Copy Full Stats Snapshot"),
            (0, "-"),
            (CMD_PROF_BAL, "Profile: Balanced (Smart P/E)"),
            (CMD_PROF_GAME, "Profile: Gaming / Build Perf"),
            (CMD_PROF_QUIET, "Profile: Quiet Battery"),
            (CMD_YIELD_AI, "Yield Background AI VRAM"),
            (0, "-"),
            (CMD_EXIT, "Turn Off HyperWin Governor"),
        ];
        popup_hyperwin_menu_items(hwnd, items);
    }

    fn popup_hyperwin_tray_menu(hwnd: HWND) {
        let items: &[(usize, &str)] = &[
            (usize::MAX, "HyperWin Governor 4.3"),
            (0, "-"),
            (CMD_OPEN, "Open HyperWin Dashboard"),
            (CMD_OPEN_SNIFFNET, "Open Sniffnet Network Monitor"),
            (CMD_OPEN_NETSHIELD, "Open NetShieldBoost (DDoS + Timing Shield)"),
            (CMD_OPEN_HYPER_CONVERTER, "Open Hyper Converter (4K60 DoVi + 24/96 FLAC)"),
            (CMD_OPEN_RWKV_CHAT, "Open HyperRWKV Chat (Latent RWKV-7 3B)"),
            (CMD_TOGGLE_RWKV_LEARN, "Toggle HyperRWKV Continuous Learning (<=1 MB/s)"),
            (CMD_OPTIMIZE_VLC, "Optimize VLC 3.0 (RTX VSR + WASAPI + RC)"),
            (CMD_OPEN_STATS, "Open Full Stats & Sparklines"),
            (CMD_OPEN_VSR, "Open RTX Video / VSR Optimizer"),
            (CMD_OPEN_STREAM4K60, "Open 4K60 Video Stream Optimizer"),
            (CMD_TOGGLE_STREAM4K60, "Toggle 4K60 Stream Lock Mode"),
            (CMD_OPEN_AUDIO, "Open Hi-Fi 24-bit Audio"),
            (CMD_OPEN_UNIOPT, "Open Universal Video & Sys Opt"),
            (CMD_OPEN_CREATOR, "Open Creator, DB & Web Turbo"),
            (CMD_OPEN_MATH, "Open Extreme Math & Compiler 3.3"),
            (CMD_COPY_STATS, "Copy Full Stats Snapshot"),
            (0, "-"),
            (CMD_PROF_OBS, "Profile: Observe (Dry Run)"),
            (CMD_PROF_BAL, "Profile: Balanced (Smart P/E)"),
            (CMD_PROF_GAME, "Profile: Gaming / Build Perf"),
            (CMD_PROF_QUIET, "Profile: Quiet Battery"),
            (0, "-"),
            (CMD_YIELD_AI, "Yield Background AI VRAM"),
            (CMD_EXIT, "Turn Off HyperWin Governor"),
        ];
        popup_hyperwin_menu_items(hwnd, items);
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            0x0014 /* WM_ERASEBKGND */ => 1,
            WM_TIMER => {
                let need_inv = with_app_mut(|sh| {
                    if !sh.icon_added {
                        sh.icon_added = update_tray(
                            hwnd,
                            NIM_ADD,
                            sh.tray_icons[sh.active_icon_idx],
                            "HyperWin Governor 4.3 | Ready",
                        );
                    }
                    while let Some(bg) = sh.bg_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
                        sh.gui.deep_gpu = bg.deep_gpu;
                        sh.gui.wifi = bg.wifi;
                        sh.gui.wifi.scan_locked = sh.boost_guard.wifi_scan_locked;
                        sh.gui.display_audit = bg.display_audit;
                        sh.gui.rtx_vsr.engine = bg.rtx_engine;
                    }
                    sh.gui.refresh_live_tick_opt(sh.visible);
                    if let Some(fg) = sh.live_fg.as_mut() {
                        if !fg.is_running() {
                            let _ = sh.live_fg.take();
                            sh.gui.live_fg_stats = Default::default();
                        } else {
                            sh.gui.live_fg_stats = fg.stats_snapshot();
                        }
                    }
                    sync_hyperwin_boost_guard(sh);
                    refresh_hyperwin_tray_badge(hwnd, sh);
                    sh.visible
                })
                .unwrap_or(false);
                if need_inv {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_MOUSEMOVE => {
                let mut rc = RECT::default();
                GetClientRect(hwnd, &mut rc);
                let cx = (lparam as i16) as i32;
                let cy = ((lparam >> 16) as i16) as i32;
                let next = hyperwin_map_client(cx, cy, rc.right, rc.bottom);
                let need_inv = with_app_mut(|sh| {
                    if sh.visible && sh.gui.update_hover_pos(next) {
                        sh.gui.render();
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
                if need_inv {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_LBUTTONDOWN => {
                let mut rc = RECT::default();
                GetClientRect(hwnd, &mut rc);
                let cx = (lparam as i16) as i32;
                let cy = ((lparam >> 16) as i16) as i32;
                let post = with_app_mut(|sh| {
                    if let Some((sx, sy)) = hyperwin_map_client(cx, cy, rc.right, rc.bottom) {
                        let act = sh.gui.hit_test_governor(sx, sy);
                        dispatch_hyperwin_action(hwnd, sh, act)
                    } else {
                        PostWin32Op::None
                    }
                })
                .unwrap_or(PostWin32Op::None);
                let _ = execute_post_win32_op(hwnd, post);
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam >> 16) as i16) as i32;
                let need_inv = with_app_mut(|sh| {
                    if sh.gui.tab == HyperWinTab::Processes {
                        if delta < 0 {
                            sh.gui.proc_scroll = (sh.gui.proc_scroll + 2)
                                .min(sh.gui.report.processes.len().saturating_sub(1));
                        } else {
                            sh.gui.proc_scroll = sh.gui.proc_scroll.saturating_sub(2);
                        }
                        sh.gui.render();
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
                if need_inv {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_CHAR => {
                let ch = char::from_u32(wparam as u32).unwrap_or('\0');
                let need_inv = with_app_mut(|sh| {
                    if sh.gui.tab == HyperWinTab::Search && sh.gui.search_focused {
                        if ch == '\x08' {
                            sh.gui.search_query.pop();
                            sh.gui.run_search_now();
                        } else if ch >= ' ' && ch != '\x7f' && sh.gui.search_query.len() < 72 {
                            sh.gui.search_query.push(ch);
                            sh.gui.run_search_now();
                        }
                        sh.gui.render();
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
                if need_inv {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_KEYDOWN => {
                let post = with_app_mut(|sh| {
                    if wparam == VK_ESCAPE {
                        dispatch_hyperwin_action(hwnd, sh, HyperWinAction::MinimizeToTray)
                    } else if sh.gui.tab == HyperWinTab::Search && wparam == VK_RETURN {
                        dispatch_hyperwin_action(hwnd, sh, HyperWinAction::RunSearch)
                    } else {
                        PostWin32Op::None
                    }
                })
                .unwrap_or(PostWin32Op::None);
                let _ = execute_post_win32_op(hwnd, post);
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_TRAY => {
                let ev = (lparam as u32) & 0xFFFF;
                if ev == WM_LBUTTONUP {
                    popup_hyperwin_left_menu(hwnd);
                } else if ev == WM_LBUTTONDBLCLK {
                    with_app_mut(|sh| {
                        sh.visible = true;
                        sh.gui.refresh_live_tick_opt(true);
                    });
                    let _ = execute_post_win32_op(hwnd, PostWin32Op::ShowWindow);
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                } else if ev == WM_RBUTTONUP {
                    popup_hyperwin_tray_menu(hwnd);
                }
                0
            }
            WM_COMMAND => {
                let cmd = wparam & 0xFFFF;
                let post = with_app_mut(|sh| {
                    let open_tab = match cmd {
                        CMD_OPEN => Some(None),
                        CMD_OPEN_STATS => Some(Some(HyperWinTab::FullStats)),
                        CMD_OPEN_VSR => {
                            sh.gui.video_tab_stream4k60_view = false;
                            Some(Some(HyperWinTab::RtxVideoVsr))
                        }
                        CMD_OPEN_STREAM4K60 => {
                            sh.gui.video_tab_studio_view = false;
                            sh.gui.video_tab_stream4k60_view = true;
                            Some(Some(HyperWinTab::RtxVideoVsr))
                        }
                        CMD_OPEN_AUDIO => Some(Some(HyperWinTab::HiFiAudio)),
                        CMD_OPEN_UNIOPT => Some(Some(HyperWinTab::UniversalOpt)),
                        CMD_OPEN_CREATOR => {
                            sh.gui.creator_tab_math_view = false;
                            Some(Some(HyperWinTab::CreatorWebOpt))
                        }
                        CMD_OPEN_MATH => {
                            sh.gui.creator_tab_math_view = true;
                            Some(Some(HyperWinTab::CreatorWebOpt))
                        }
                        _ => None,
                    };
                    if let Some(tab_opt) = open_tab {
                        sh.visible = true;
                        if let Some(t) = tab_opt {
                            sh.gui.tab = t;
                        }
                        sh.gui.refresh_live_tick_opt(true);
                        return PostWin32Op::ShowWindow;
                    }
                    match cmd {
                        CMD_OPEN_SNIFFNET => PostWin32Op::LaunchSniffnet,
                        CMD_OPEN_NETSHIELD => PostWin32Op::LaunchNetShield,
                        CMD_OPEN_HYPER_CONVERTER => PostWin32Op::LaunchHyperConverter,
                        CMD_OPEN_RWKV_CHAT => PostWin32Op::LaunchRwkvChat,
                        CMD_TOGGLE_RWKV_LEARN => PostWin32Op::ToggleRwkvLearn,
                        CMD_OPTIMIZE_VLC => PostWin32Op::LaunchUac(vlc_opt_apply_auto_summary),
                        CMD_TOGGLE_STREAM4K60 => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::ToggleStream4k60Lock),
                        CMD_COPY_STATS => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::CopyFullStats),
                        CMD_PROF_OBS => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::SetProfile(GovernorProfile::Observe)),
                        CMD_PROF_BAL => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::SetProfile(GovernorProfile::Balanced)),
                        CMD_PROF_GAME => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::SetProfile(GovernorProfile::GamingPerf)),
                        CMD_PROF_QUIET => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::SetProfile(GovernorProfile::QuietBattery)),
                        CMD_YIELD_AI => dispatch_hyperwin_action(hwnd, sh, HyperWinAction::YieldAiVram),
                        CMD_EXIT => {
                            sh.allow_exit = true;
                            sh.bg_stop.store(true, Ordering::Relaxed);
                            PostWin32Op::DestroyWindow
                        }
                        _ => PostWin32Op::None,
                    }
                })
                .unwrap_or(PostWin32Op::None);
                let _ = execute_post_win32_op(hwnd, post);
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_CLOSE => {
                let mut should_destroy = false;
                let mut hide = false;
                with_app_mut(|sh| {
                    if sh.allow_exit {
                        should_destroy = true;
                    } else {
                        sh.visible = false;
                        hide = true;
                    }
                });
                if hide {
                    ShowWindow(hwnd, SW_HIDE);
                    0
                } else if should_destroy {
                    DefWindowProcW(hwnd, msg, wparam, lparam)
                } else {
                    0
                }
            }
            WM_DESTROY => {
                KillTimer(hwnd as stackc::win_tray_common::ffi::HWND, TIMER_REFRESH);
                let nid = build_tray_nid(hwnd, 0, std::ptr::null_mut(), "", None);
                Shell_NotifyIconW(NIM_DELETE, &nid);
                with_app_mut(|sh| {
                    sh.icon_added = false;
                    sh.bg_stop.store(true, Ordering::Relaxed);
                    if let Some(mut fg) = sh.live_fg.take() {
                        fg.stop();
                    }
                    sh.boost_guard.release_all_boosts();
                    for ic in sh.tray_icons {
                        if !ic.is_null() {
                            DestroyIcon(ic);
                        }
                    }
                });
                PostQuitMessage(0);
                0
            }
            0x000F /* WM_PAINT */ => {
                let mut ps: PAINTSTRUCT = std::mem::zeroed();
                BeginPaint(hwnd, &mut ps);
                with_app_ref(|sh| {
                    blit_rgba_gdi_scaled(hwnd as isize, HW_W, HW_H, &sh.gui.rgba, "aspect");
                });
                EndPaint(hwnd, &ps);
                0
            }
            _ => {
                let tb_msg = TASKBAR_CREATED_MSG.load(Ordering::Relaxed);
                if msg != 0 && msg == tb_msg {
                    with_app_mut(|sh| {
                        sh.icon_added = update_tray(
                            hwnd,
                            NIM_ADD,
                            sh.tray_icons[sh.active_icon_idx],
                            "HyperWin Governor 4.3 | Ready",
                        );
                    });
                    0
                } else {
                    DefWindowProcW(hwnd, msg, wparam, lparam)
                }
            }
        }
    }

pub fn launch_gui(start_in_tray: bool, from_installer: bool) -> i32 {
    set_hyperwin_app_user_model_id();
    let cls = to_wide("HyperWinGovernorWnd");
    let title = to_wide("HyperWin Governor 4.3");
    let mtx = to_wide("Local\\HyperWinGovernorSingleInstance");
    // SAFETY: Standard Win32 single-instance mutex & window creation; null checks handled cleanly.
    unsafe {
        let co_hr = CoInitializeEx(std::ptr::null_mut(), 0x2); // COINIT_APARTMENTTHREADED for SHBrowseForFolderW
        struct StaComGuard(bool);
        impl Drop for StaComGuard {
            fn drop(&mut self) {
                if self.0 {
                    unsafe { CoUninitialize(); }
                }
            }
        }
        let _sta_com = StaComGuard(co_hr >= 0);
        let _h_mtx = CreateMutexW(std::ptr::null_mut(), 0, mtx.as_ptr());
        if GetLastError() == 183 {
            let prev = FindWindowW(cls.as_ptr(), std::ptr::null());
            if !prev.is_null() && !start_in_tray {
                ShowWindow(prev, SW_RESTORE);
                SetForegroundWindow(prev as stackc::win_tray_common::ffi::HWND);
            }
            return 0;
        }
        let hinst = GetModuleHandleW(std::ptr::null());
        let tray_icons = [
            create_hicon_from_rgba(&generate_snazzy_badge_rgba(0)),
            create_hicon_from_rgba(&generate_snazzy_badge_rgba(5)),
            create_hicon_from_rgba(&generate_snazzy_badge_rgba(2)),
            create_hicon_from_rgba(&generate_snazzy_badge_rgba(3)),
        ];
        let hicon = tray_icons[0];
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0x0003,
            lpfnWndProc: wnd_proc,
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: hicon as stackc::ide_win32::HICON,
            hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: cls.as_ptr(),
            hIconSm: hicon as stackc::ide_win32::HICON,
        };
        RegisterClassExW(&wc);
        let hwnd = CreateWindowExW(
            0,
            cls.as_ptr(),
            title.as_ptr(),
            0x00CF_0000,
            80,
            60,
            (HW_W as i32) + 16,
            (HW_H as i32) + 39,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null_mut(),
        );
        if hwnd.is_null() {
            return 1;
        }
        let gui = HyperWinGuiState::new(true);
        let bg_stop = Arc::new(AtomicBool::new(false));
        let bg_stop_worker = Arc::clone(&bg_stop);
        let (bg_tx, bg_rx) = mpsc::channel();
        std::thread::spawn(move || {
            while !bg_stop_worker.load(Ordering::Relaxed) {
                let deep_gpu = probe_deep_gpu_telemetry();
                let wifi = probe_wifi_and_gateway(false);
                let display_audit = probe_display_and_render_pipeline(
                    0.75,
                    deep_gpu.temp_c,
                    if deep_gpu.vram_total_mb > 0 {
                        ((deep_gpu.vram_used_mb * 100) / deep_gpu.vram_total_mb).min(100) as u32
                    } else {
                        0
                    },
                );
                let rtx_engine = probe_rtx_video_engine();
                if bg_tx
                    .send(BgTelemetrySample {
                        deep_gpu,
                        wifi,
                        display_audit,
                        rtx_engine,
                    })
                    .is_err()
                {
                    break;
                }
                for _ in 0..10 {
                    if bg_stop_worker.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
            }
        });
        let tb_msg_w = to_wide("TaskbarCreated");
        let taskbar_created_msg = RegisterWindowMessageW(tb_msg_w.as_ptr());
        TASKBAR_CREATED_MSG.store(taskbar_created_msg, Ordering::Relaxed);
        APP.with(|cell| {
            *cell.borrow_mut() = Some(AppShell {
                gui,
                boost_guard: GameBoostGuard::new(),
                live_fg: None,
                tray_icons,
                active_icon_idx: 0,
                icon_added: false,
                bg_rx: Some(bg_rx),
                bg_stop,
                visible: !start_in_tray,
                allow_exit: false,
            });
        });
        let tip = "HyperWin Governor 4.3 | Ready";
        let added = if from_installer || start_in_tray {
            update_tray_with_balloon(
                hwnd,
                NIM_ADD,
                hicon,
                tip,
                "HyperWin Governor",
                "Daemon is active in the System Tray. Left-click the tray icon for quick controls, Full Stats, or Turn Off.",
            )
        } else {
            update_tray(hwnd, NIM_ADD, hicon, tip)
        };
        APP.with(|cell| {
            if let Some(sh) = cell.borrow_mut().as_mut() {
                sh.icon_added = added;
            }
        });
        if from_installer {
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(1200));
                if !promote_own_win11_tray_icon() {
                    std::thread::sleep(std::time::Duration::from_millis(2000));
                    let _ = promote_own_win11_tray_icon();
                }
            });
        }
        SetTimer(
            hwnd as stackc::win_tray_common::ffi::HWND,
            TIMER_REFRESH,
            2000,
            std::ptr::null(),
        );
        if !start_in_tray {
            ShowWindow(hwnd, SW_SHOWNORMAL);
        }
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    0
}
}

fn dispatch_preview_cli(args: &[String]) -> Option<ExitCode> {
    let write_tab = |tab: HyperWinTab, default_path: &str, tag: &str, extra_setup: bool| -> ExitCode {
        let out_p = args
            .iter()
            .position(|a| {
                matches!(
                    a.as_str(),
                    "--render-preview"
                        | "--render-preview-stats"
                        | "--render-preview-net"
                        | "--render-preview-sec"
                        | "--render-preview-vsr"
                        | "--render-preview-audio"
                        | "--render-preview-uniopt"
                        | "--render-preview-creator"
                        | "--render-preview-math"
                        | "--render-preview-aaa"
                        | "--render-preview-studio"
                        | "--render-preview-devfs"
                )
            })
            .and_then(|pos| args.get(pos + 1).cloned())
            .unwrap_or_else(|| default_path.to_string());
        let mut gui = HyperWinGuiState::new(true);
        gui.tab = tab;
        if args.iter().any(|a| a == "--render-preview-math") {
            gui.creator_tab_math_view = true;
        }
        if args.iter().any(|a| a == "--render-preview-speech") {
            gui.hifi_tab_speech_view = true;
        }
        if args.iter().any(|a| a == "--render-preview-aaa") {
            gui.net_tab_aaa_view = true;
        }
        if args.iter().any(|a| a == "--render-preview-studio") {
            gui.video_tab_studio_view = true;
        }
        if args.iter().any(|a| a == "--render-preview-devfs") {
            gui.uni_tab_devfs_view = true;
        }
        if extra_setup {
            match tab {
                HyperWinTab::FullStats => {
                    gui.dns_results = benchmark_dns_resolvers_pareto();
                    for _ in 0..8 {
                        gui.refresh_live_tick();
                    }
                }
                HyperWinTab::SecurityShield => {
                    gui.security = run_full_security_shield_scan(
                        &gui.report.processes,
                        &gui.wifi,
                        gui.report.hw.gpu.nvidia_util_pct,
                        gui.report.hw.user_idle_secs,
                    );
                }
                HyperWinTab::NetGpuGaming => {
                    gui.dns_results = benchmark_dns_resolvers_pareto();
                    gui.wifi = probe_wifi_and_gateway(false);
                }
                _ => {}
            }
        }
        gui.render();
        match write_bmp_rgba(&out_p, HW_W, HW_H, &gui.rgba, true) {
            Ok(()) => {
                println!("{}|path={}|w={}|h={}", tag, out_p, HW_W, HW_H);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{}_ERR|{}", tag, e);
                ExitCode::FAILURE
            }
        }
    };

    if args.iter().any(|a| a == "--render-preview-stats") {
        return Some(write_tab(HyperWinTab::FullStats, "hyperwin_v22_full_stats.bmp", "HYPERWIN_PREVIEW_STATS_OK", true));
    }
    if args.iter().any(|a| a == "--render-preview-vsr") {
        return Some(write_tab(HyperWinTab::RtxVideoVsr, "hyperwin_v23_rtx_vsr.bmp", "HYPERWIN_PREVIEW_VSR_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-audio") {
        return Some(write_tab(HyperWinTab::HiFiAudio, "hyperwin_v30_hifi_audio.bmp", "HYPERWIN_PREVIEW_AUDIO_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-speech") {
        return Some(write_tab(HyperWinTab::HiFiAudio, "hyperwin_v34_hyperspeech.bmp", "HYPERWIN_PREVIEW_SPEECH_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-uniopt") {
        return Some(write_tab(HyperWinTab::UniversalOpt, "hyperwin_v31_universal_opt.bmp", "HYPERWIN_PREVIEW_UNIOPT_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-creator") {
        return Some(write_tab(HyperWinTab::CreatorWebOpt, "hyperwin_v32_creator_web.bmp", "HYPERWIN_PREVIEW_CREATOR_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-math") {
        return Some(write_tab(HyperWinTab::CreatorWebOpt, "hyperwin_v33_math_compiler.bmp", "HYPERWIN_PREVIEW_MATH_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-sec") {
        return Some(write_tab(HyperWinTab::SecurityShield, "hyperwin_v21_security.bmp", "HYPERWIN_PREVIEW_SEC_OK", true));
    }
    if args.iter().any(|a| a == "--render-preview-net") {
        return Some(write_tab(HyperWinTab::NetGpuGaming, "hyperwin_v2_net_gpu.bmp", "HYPERWIN_PREVIEW_NET_OK", true));
    }
    if args.iter().any(|a| a == "--render-preview-aaa") {
        return Some(write_tab(HyperWinTab::NetGpuGaming, "hyperwin_v35_aaa_rt_physics.bmp", "HYPERWIN_PREVIEW_AAA_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-studio") {
        return Some(write_tab(HyperWinTab::RtxVideoVsr, "hyperwin_v37_cam_studio_nvenc.bmp", "HYPERWIN_PREVIEW_STUDIO_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview-devfs") {
        return Some(write_tab(HyperWinTab::UniversalOpt, "hyperwin_v38_device_fs_web.bmp", "HYPERWIN_PREVIEW_DEVFS_OK", false));
    }
    if args.iter().any(|a| a == "--render-preview") {
        return Some(write_tab(HyperWinTab::Overview, "hyperwin_governor_preview.bmp", "HYPERWIN_PREVIEW_OK", false));
    }
    None
}

fn main() -> ExitCode {
set_hyperwin_app_user_model_id();
let args: Vec<String> = env::args().collect();
if args.iter().any(|a| {
    matches!(
        a.as_str(),
        "--help"
            | "-h"
            | "--status"
            | "--full-stats"
            | "--rtx-vsr"
            | "--video-fps-bench"
            | "--video-sync-bench"
            | "--ultra-fps-bench"
            | "--nvof-fg-bench"
            | "--nv12-25to60-bench"
            | "--portrait-bench"
            | "--audio-hifi-bench"
            | "--universal-opt-bench"
            | "--creator-web-bench"
            | "--math-compiler-bench"
            | "--apply-once"
            | "--stop-daemon"
            | "--render-preview"
            | "--render-preview-stats"
            | "--render-preview-net"
            | "--render-preview-sec"
            | "--render-preview-vsr"
            | "--render-preview-audio"
            | "--render-preview-speech"
            | "--render-preview-uniopt"
            | "--render-preview-creator"
            | "--render-preview-math"
            | "--render-preview-aaa"
            | "--render-preview-studio"
            | "--render-preview-devfs"
            | "--aaa-gaming-bench"
            | "--nextgen-3d-bench"
            | "--export-aaa-kit"
            | "--fix-dlss"
            | "--cam-encoder-bench"
            | "--export-studio-kit"
            | "--device-fs-bench"
            | "--export-device-fs-kit"
            | "--audit-speech"
            | "--audit-midi"
            | "--export-midi-bridge"
            | "--netshield-audit"
    )
}) {
    attach_parent_console_if_needed();
}
if args.iter().any(|a| a == "--stop-daemon") {
    #[cfg(windows)]
    {
        let rc = win32_hyperwin::stop_running_daemon();
        println!("HYPERWIN_STOP_DAEMON|ok=true|rc={}", rc);
        return ExitCode::SUCCESS;
    }
    #[cfg(not(windows))]
    return ExitCode::SUCCESS;
}
if args.iter().any(|a| a == "--help" || a == "-h") {
    println!(
        "HyperWin Governor 4.3 (64-bit Windows 11)\n\
         Usage:\n\
           hyperwin_governor.exe                      Open GUI dashboard + tray\n\
           hyperwin_governor.exe --tray               Start silently minimized in tray\n\
           hyperwin_governor.exe --from-installer     Launch after MSI install & promote Win11 tray icon\n\
           hyperwin_governor.exe --stop-daemon        Cleanly stop running tray daemon\n\
           hyperwin_governor.exe --status             Print live v4.9.0 telemetry line\n\
           hyperwin_governor.exe --full-stats         Print complete multi-section stats\n\
           hyperwin_governor.exe --rtx-vsr            Print RTX Video / VSR Optimizer report\n\
           hyperwin_governor.exe --video-fps-bench    Print Cadence, BalTrit64 & seam_trit64 FPS Lab\n\
           hyperwin_governor.exe --video-sync-bench   Print DWM VBlank PLL & 1080p CUDA/AVX2 report\n\
           hyperwin_governor.exe --ultra-fps-bench    Print Ultra-FPS CUDA 2D/NV12, W1.58A8, MCFI & 3D report\n\
           hyperwin_governor.exe --nvof-fg-bench      Print Ada NVOF 144FPS Frame-Gen & Optimus DXGI/GDI report\n\
           hyperwin_governor.exe --nv12-25to60-bench  Print Fractional 25->60/144Hz & 720p-4K NV12 CUDA report\n\
           hyperwin_governor.exe --portrait-bench     Print TikTok/Portrait 9:16 Auto-ROI, HUD Guard & Ping-Pong CUDA\n\
           hyperwin_governor.exe --audio-hifi-bench   Print Hi-Fi 24-bit/96-192kHz WASAPI, AVX2 DSP & MMCSS report\n\
           hyperwin_governor.exe --audit-speech       Print HyperSpeech SAPI5/OneCore, Klatt-HF, VAD & ASR report\n\
           hyperwin_governor.exe --audit-midi         Print HyperMIDI MidiSrv, SF2, AVX2 T-Spline & 24b/96k report\n\
           hyperwin_governor.exe --export-midi-bridge Export Windows MidiSrv bridge scripts & SoundFont dir\n\
           hyperwin_governor.exe --universal-opt-bench Print Universal P010 HDR, Zero-Copy D3D11-CUDA, FPS PLL & System Opt report\n\
           hyperwin_governor.exe --creator-web-bench  Print Data/DB SoA, Browser/Web Turbo, Pagefile & Blender/UE5 report\n\
           hyperwin_governor.exe --math-compiler-bench Print SIMD AVX2+FMA/BMI2/Barrett Math & Rust/LLVM Compiler report\n\
           hyperwin_governor.exe --netshield-audit    Print integrated NetShieldBoost posture, DDoS, timing & MUS report\n\
           hyperwin_governor.exe --apply-once [--dry-run]\n\
           hyperwin_governor.exe --render-preview <out.bmp>\n\
           hyperwin_governor.exe --render-preview-stats <out.bmp>\n\
           hyperwin_governor.exe --render-preview-net <out.bmp>\n\
           hyperwin_governor.exe --render-preview-sec <out.bmp>\n\
           hyperwin_governor.exe --render-preview-vsr <out.bmp>\n\
           hyperwin_governor.exe --render-preview-audio <out.bmp>\n\
           hyperwin_governor.exe --render-preview-uniopt <out.bmp>\n\
           hyperwin_governor.exe --render-preview-creator <out.bmp>\n\
           hyperwin_governor.exe --render-preview-math <out.bmp>"
    );
    return ExitCode::SUCCESS;
}

    if let Some(rc) = dispatch_preview_cli(&args) {
        return rc;
    }

    if args.iter().any(|a| a == "--full-stats") {
        let mut gui = HyperWinGuiState::new(true);
        gui.dns_results = benchmark_dns_resolvers_pareto();
        println!("{}", gui.format_full_stats_text());
        return ExitCode::SUCCESS;
    }

    if args.iter().any(|a| a == "--nvof-fg-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_nvof_fg_cli_report(&gui.ultra_fps.nvof_fg));
        println!("DXGI_DUP|ok={}|backend={}|adapter={}|{}x{}|{}", gui.ultra_fps.dxgi_dup.ok, gui.ultra_fps.dxgi_dup.capture_backend, gui.ultra_fps.dxgi_dup.adapter_name, gui.ultra_fps.dxgi_dup.width, gui.ultra_fps.dxgi_dup.height, gui.ultra_fps.dxgi_dup.note);
        return ExitCode::SUCCESS;
    }

    if let Some(rc) = dispatch_governor_cli_subcommands(&args) {
        return rc;
    }

    #[cfg(windows)]
    {
        let tray = args.iter().any(|a| a == "--tray");
        let from_installer = args.iter().any(|a| a == "--from-installer");
        let rc = win32_hyperwin::launch_gui(tray, from_installer);
        if rc == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("HyperWin Governor GUI is Windows-only");
        ExitCode::FAILURE
    }
}

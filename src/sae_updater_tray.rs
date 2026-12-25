//! Native Win32 System Tray Icon, Procedural SAE Shield Icon, and Background Sync Daemon
//! for `sae_updater.exe`. Pure Rust std + Win32 FFI (`user32`, `gdi32`, `shell32`, `kernel32`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::win_tray_common::encode_ico_32x32;
use crate::sae_library_ui::{
    destroy_hosted_window, open_or_focus_hosted_window, refresh_hosted_window_if_visible,
    UpdaterUiBridge,
};
use crate::sae_updater::{
    apply_self_update_atomic, cleanup_prev_exe, clear_stop_signal, is_daemon_running,
    is_stop_requested, now_epoch_secs, read_status_summary, sync_all, SaeUpdaterConfig,
    SaeUpdaterSingleInstance,
};

pub const TRAY_STATE_NAME: &str = "sae_updater_tray.state";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SaeTrayState {
    Synced = 0,
    Syncing = 1,
    Updated = 2,
    Paused = 3,
    Warning = 4,
}

impl SaeTrayState {
    pub fn label(self) -> &'static str {
        match self {
            SaeTrayState::Synced => "SYNCED",
            SaeTrayState::Syncing => "SYNCING",
            SaeTrayState::Updated => "UPDATED",
            SaeTrayState::Paused => "PAUSED",
            SaeTrayState::Warning => "WARN",
        }
    }
}

/// Generates a 32x32 RGBA rounded emerald/cyan SAE emblem icon colored by updater state.
pub fn generate_sae_icon_rgba(state: SaeTrayState) -> [u8; 32 * 32 * 4] {
    let (core_rgb, rim_rgb) = match state {
        SaeTrayState::Synced => ([0.14_f32, 0.92, 0.72], [0.04_f32, 0.48, 0.56]),
        SaeTrayState::Syncing => ([0.25_f32, 0.85, 1.00], [0.06_f32, 0.40, 0.90]),
        SaeTrayState::Updated => ([0.45_f32, 0.98, 0.45], [0.08_f32, 0.62, 0.25]),
        SaeTrayState::Paused => ([0.62_f32, 0.68, 0.78], [0.28_f32, 0.32, 0.40]),
        SaeTrayState::Warning => ([1.00_f32, 0.72, 0.20], [0.80_f32, 0.34, 0.05]),
    };

    let mut out = [0u8; 32 * 32 * 4];
    let cx = 15.5_f32;
    let cy = 15.5_f32;
    for y in 0..32usize {
        for x in 0..32usize {
            let dx = (x as f32 - cx) / 13.5;
            let dy = (y as f32 - cy) / 13.5;
            // Superellipse / squircle badge
            let d_sq = (dx.abs().powf(3.2) + dy.abs().powf(3.2)).powf(1.0 / 3.2);
            if d_sq > 1.05 {
                continue;
            }
            let edge_aa = ((1.05 - d_sq) * 18.0).clamp(0.0, 1.0);
            let ring = (-((d_sq - 0.78).abs() * 14.0)).exp() * 0.45;
            // Inner diamond check accent
            let diamond = (dx.abs() + dy.abs() * 1.15 - 0.42).abs();
            let glyph = (-(diamond * 12.0).powi(2)).exp() * 0.60;

            let nx = dx.clamp(-0.9, 0.9);
            let ny = dy.clamp(-0.9, 0.9);
            let nz = (1.0 - nx * nx * 0.45 - ny * ny * 0.45).max(0.08).sqrt();
            let light = (nx * -0.40 + ny * -0.55 + nz * 0.72).clamp(0.18, 1.0);
            let t = d_sq.clamp(0.0, 1.0);

            let cr = (core_rgb[0] * (1.0 - t) + rim_rgb[0] * t) * (0.45 + 0.62 * light)
                + ring * 0.75
                + glyph * 0.95;
            let cg = (core_rgb[1] * (1.0 - t) + rim_rgb[1] * t) * (0.45 + 0.62 * light)
                + ring * 0.85
                + glyph * 0.98;
            let cb = (core_rgb[2] * (1.0 - t) + rim_rgb[2] * t) * (0.45 + 0.62 * light)
                + ring * 0.95
                + glyph * 0.90;

            let idx = (y * 32 + x) * 4;
            out[idx] = (cr.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 1] = (cg.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 2] = (cb.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 3] = (edge_aa * 255.0).round() as u8;
        }
    }
    out
}

#[cfg(windows)]
mod win_tray {
    pub use crate::deep_io::fill_wide_buf;
    pub use crate::win_tray_common::ffi::*;
    pub const WM_TRAYICON: u32 = WM_APP + 2;
}

pub fn verify_updater_tray_assets() -> bool {
    let rgba = generate_sae_icon_rgba(SaeTrayState::Synced);
    let ico = encode_ico_32x32(&rgba);
    crate::win_tray_common::verify_tray_rgba_assets(&rgba, &ico)
}

fn update_updater_tray_state(install_dir: &Path, state: SaeTrayState, active: bool) {
    let txt = format!(
        "active={}|state={}|pid={}|ts={}\n",
        active,
        state.label(),
        std::process::id(),
        now_epoch_secs()
    );
    crate::win_tray_common::write_tray_state_file(
        install_dir,
        TRAY_STATE_NAME,
        Some(&txt),
        "updater_tray_state_write_err",
    );
}

pub fn is_updater_tray_active(install_dir: &Path) -> bool {
    crate::win_tray_common::is_tray_state_active(
        install_dir,
        TRAY_STATE_NAME,
        "active=true",
        is_daemon_running(),
    )
}

#[cfg(windows)]
struct TrayContext {
    cfg: SaeUpdaterConfig,
    paused: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    sync_now: Arc<AtomicBool>,
    state_code: Arc<AtomicU64>,
    tooltip_text: Arc<Mutex<String>>,
    balloon_pending: Arc<Mutex<Option<(String, String)>>>,
    icons: [usize; 5],
    current_icon_idx: usize,
    taskbar_created_msg: u32,
    library_show_msg: u32,
    library_refresh_msg: u32,
    last_front_end_launch: Option<Instant>,
}

#[cfg(windows)]
static TRAY_CTX: OnceLock<Mutex<TrayContext>> = OnceLock::new();

#[cfg(windows)]
const CMD_OPEN_FRONT_END: usize = 1001;
#[cfg(windows)]
const CMD_SYNC_NOW: usize = 1002;
#[cfg(windows)]
const CMD_STATUS_POPUP: usize = 1003;
#[cfg(windows)]
const CMD_OPEN_LIB_DIR: usize = 1004;
#[cfg(windows)]
const CMD_PAUSE_RESUME: usize = 1005;
#[cfg(windows)]
const CMD_EXIT: usize = 1006;

#[cfg(windows)]
fn refresh_notify_icon(hwnd: win_tray::HWND, msg_type: u32) {
    let Some(lock) = TRAY_CTX.get() else {
        return;
    };
    let Ok(mut ctx) = lock.lock() else {
        return;
    };
    let idx = (ctx.state_code.load(Ordering::Relaxed) as usize).min(4);
    ctx.current_icon_idx = idx;
    let tip = ctx
        .tooltip_text
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| "SAE/SAI Auto-Updater".to_string());
    let balloon = ctx
        .balloon_pending
        .lock()
        .ok()
        .and_then(|mut b| b.take());

    let mut nid: win_tray::NotifyIconDataW = unsafe { std::mem::zeroed() };
    nid.cb_size = std::mem::size_of::<win_tray::NotifyIconDataW>() as u32;
    nid.hwnd = hwnd;
    nid.uid = 2001;
    nid.u_flags = win_tray::NIF_MESSAGE | win_tray::NIF_ICON | win_tray::NIF_TIP;
    nid.u_callback_message = win_tray::WM_TRAYICON;
    nid.h_icon = ctx.icons[idx] as win_tray::HICON;
    win_tray::fill_wide_buf(&mut nid.sz_tip, &tip);
    if let Some((title, body)) = balloon {
        nid.u_flags |= win_tray::NIF_INFO;
        win_tray::fill_wide_buf(&mut nid.sz_info_title, &title);
        win_tray::fill_wide_buf(&mut nid.sz_info, &body);
        nid.dw_info_flags = win_tray::NIIF_INFO;
    }
    unsafe {
        let _ = win_tray::Shell_NotifyIconW(msg_type, &nid);
    }
}

#[cfg(windows)]
fn remove_notify_icon(hwnd: win_tray::HWND) {
    let mut nid: win_tray::NotifyIconDataW = unsafe { std::mem::zeroed() };
    nid.cb_size = std::mem::size_of::<win_tray::NotifyIconDataW>() as u32;
    nid.hwnd = hwnd;
    nid.uid = 2001;
    unsafe {
        let _ = win_tray::Shell_NotifyIconW(win_tray::NIM_DELETE, &nid);
    }
}

#[cfg(windows)]
fn shell_open_path(hwnd: win_tray::HWND, target: &Path, args: &str, workdir: &Path) {
    let op = win_tray::to_wide("open");
    let file = win_tray::to_wide(&target.to_string_lossy());
    let params = win_tray::to_wide(args);
    let wd = win_tray::to_wide(&workdir.to_string_lossy());
    unsafe {
        let _ = win_tray::ShellExecuteW(
            hwnd,
            op.as_ptr(),
            file.as_ptr(),
            if args.is_empty() {
                std::ptr::null()
            } else {
                params.as_ptr()
            },
            wd.as_ptr(),
            win_tray::SW_SHOWNORMAL,
        );
    }
}

#[cfg(windows)]
fn build_bridge(ctx: &TrayContext) -> UpdaterUiBridge {
    UpdaterUiBridge {
        paused: ctx.paused.clone(),
        sync_now: ctx.sync_now.clone(),
        state_code: ctx.state_code.clone(),
        tooltip_text: ctx.tooltip_text.clone(),
    }
}

#[cfg(windows)]
fn launch_front_end(_hwnd: win_tray::HWND, cfg: &SaeUpdaterConfig, bridge: UpdaterUiBridge) {
    open_or_focus_hosted_window(cfg.clone(), bridge);
}

#[cfg(windows)]
fn open_front_end_from_tray(hwnd: win_tray::HWND) {
    let pair = {
        let Some(lock) = TRAY_CTX.get() else {
            return;
        };
        let Ok(mut ctx) = lock.lock() else {
            return;
        };
        if let Some(prev) = ctx.last_front_end_launch {
            if prev.elapsed() < Duration::from_millis(500) {
                return;
            }
        }
        ctx.last_front_end_launch = Some(Instant::now());
        (ctx.cfg.clone(), build_bridge(&ctx))
    };
    launch_front_end(hwnd, &pair.0, pair.1);
}

/// Signals an already-running `sae_updater` tray daemon to open/focus its hosted Library UI.
#[cfg(windows)]
pub fn signal_running_daemon_open_ui() -> bool {
    unsafe {
        let cls = win_tray::to_wide("StackCSaeUpdaterTrayClass");
        let hwnd = win_tray::FindWindowW(cls.as_ptr(), std::ptr::null());
        if hwnd.is_null() {
            return false;
        }
        let msg = win_tray::RegisterWindowMessageW(win_tray::to_wide("StackCSaeLibraryShow").as_ptr());
        if msg == 0 {
            return false;
        }
        win_tray::PostMessageW(hwnd, msg, 0, 0) != 0
    }
}

#[cfg(not(windows))]
pub fn signal_running_daemon_open_ui() -> bool {
    false
}

#[cfg(windows)]
fn show_status_popup(hwnd: win_tray::HWND, cfg: &SaeUpdaterConfig) {
    let snap = read_status_summary(cfg);
    let body = if snap.exists {
        format!(
            "stackC SAE/SAI Auto-Updater (Offline)\n\n{}\nTracked runners: {}\nTracked games/demos: {}\nWorkspace: {}\nSAE Library: {}\nStatus age: {}s",
            snap.last_line,
            snap.tracked_runners,
            snap.tracked_apps,
            cfg.workspace.display(),
            cfg.sae_lib_dir.display(),
            snap.age_secs
        )
    } else {
        format!(
            "stackC SAE/SAI Auto-Updater (Offline)\n\nInitial sync pending.\nWorkspace: {}\nSAE Library: {}",
            cfg.workspace.display(),
            cfg.sae_lib_dir.display()
        )
    };
    let w_body = win_tray::to_wide(&body);
    let w_title = win_tray::to_wide("SAE/SAI Auto-Updater Status");
    unsafe {
        let _ = win_tray::MessageBoxW(
            hwnd,
            w_body.as_ptr(),
            w_title.as_ptr(),
            win_tray::MB_OK | win_tray::MB_ICONINFORMATION,
        );
    }
}

#[cfg(windows)]
fn show_tray_menu(hwnd: win_tray::HWND) {
    let paused = TRAY_CTX
        .get()
        .and_then(|l| l.lock().ok())
        .map(|c| c.paused.load(Ordering::Relaxed))
        .unwrap_or(false);

    unsafe {
        let menu = win_tray::CreatePopupMenu();
        if menu.is_null() {
            return;
        }
        let add_item = |id: usize, label: &str| {
            let w = win_tray::to_wide(label);
            win_tray::AppendMenuW(menu, win_tray::MF_STRING, id, w.as_ptr());
        };
        add_item(CMD_OPEN_FRONT_END, "Open SAE Library Front-End");
        add_item(CMD_SYNC_NOW, "Sync Runners, Games & Demos Now");
        add_item(CMD_STATUS_POPUP, "View Auto-Updater Status");
        add_item(CMD_OPEN_LIB_DIR, "Open SAE Library Folder");
        win_tray::AppendMenuW(menu, win_tray::MF_SEPARATOR, 0, std::ptr::null());
        add_item(
            CMD_PAUSE_RESUME,
            if paused {
                "Resume Auto-Updater"
            } else {
                "Pause Auto-Updater"
            },
        );
        add_item(CMD_EXIT, "Exit SAE Auto-Updater");

        let mut pt = win_tray::Point { x: 0, y: 0 };
        let _ = win_tray::GetCursorPos(&mut pt);
        let _ = win_tray::SetForegroundWindow(hwnd);
        let _ = win_tray::TrackPopupMenuEx(
            menu,
            win_tray::TPM_RIGHTBUTTON | win_tray::TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            hwnd,
            std::ptr::null(),
        );
        let _ = win_tray::DestroyMenu(menu);
    }
}

#[cfg(windows)]
unsafe extern "system" fn tray_wnd_proc(
    hwnd: win_tray::HWND,
    msg: u32,
    w_param: win_tray::WPARAM,
    l_param: win_tray::LPARAM,
) -> win_tray::LRESULT {
    if let Some(lock) = TRAY_CTX.get() {
        if let Ok(ctx) = lock.lock() {
            if msg == ctx.taskbar_created_msg && ctx.taskbar_created_msg != 0 {
                drop(ctx);
                refresh_notify_icon(hwnd, win_tray::NIM_ADD);
                return 0;
            }
            if msg == ctx.library_show_msg && ctx.library_show_msg != 0 {
                let pair = (ctx.cfg.clone(), build_bridge(&ctx));
                drop(ctx);
                open_or_focus_hosted_window(pair.0, pair.1);
                return 0;
            }
            if msg == ctx.library_refresh_msg && ctx.library_refresh_msg != 0 {
                drop(ctx);
                refresh_hosted_window_if_visible();
                return 0;
            }
        }
    }

    match msg {
        win_tray::WM_TRAYICON => {
            let ev = (l_param & 0xFFFF) as u32;
            match ev {
                win_tray::WM_RBUTTONUP => show_tray_menu(hwnd),
                win_tray::WM_LBUTTONUP | win_tray::WM_LBUTTONDBLCLK => {
                    open_front_end_from_tray(hwnd);
                }
                _ => {}
            }
            0
        }
        win_tray::WM_COMMAND => {
            let cmd = w_param & 0xFFFF;
            if let Some(lock) = TRAY_CTX.get() {
                if let Ok(ctx) = lock.lock() {
                    let cfg = ctx.cfg.clone();
                    match cmd {
                        CMD_OPEN_FRONT_END => {
                            let bridge = build_bridge(&ctx);
                            drop(ctx);
                            launch_front_end(hwnd, &cfg, bridge);
                        }
                        CMD_SYNC_NOW => {
                            ctx.sync_now.store(true, Ordering::Relaxed);
                            ctx.state_code.store(SaeTrayState::Syncing as u64, Ordering::Relaxed);
                            drop(ctx);
                            refresh_notify_icon(hwnd, win_tray::NIM_MODIFY);
                        }
                        CMD_STATUS_POPUP => {
                            drop(ctx);
                            show_status_popup(hwnd, &cfg);
                        }
                        CMD_OPEN_LIB_DIR => {
                            drop(ctx);
                            shell_open_path(hwnd, &cfg.sae_lib_dir, "", &cfg.sae_lib_dir);
                        }
                        CMD_PAUSE_RESUME => {
                            let next = !ctx.paused.load(Ordering::Relaxed);
                            ctx.paused.store(next, Ordering::Relaxed);
                            if next {
                                ctx.state_code.store(SaeTrayState::Paused as u64, Ordering::Relaxed);
                                update_updater_tray_state(&cfg.install_dir, SaeTrayState::Paused, true);
                            } else {
                                ctx.state_code.store(SaeTrayState::Syncing as u64, Ordering::Relaxed);
                                ctx.sync_now.store(true, Ordering::Relaxed);
                            }
                            drop(ctx);
                            refresh_notify_icon(hwnd, win_tray::NIM_MODIFY);
                        }
                        CMD_EXIT => {
                            ctx.stop_flag.store(true, Ordering::Relaxed);
                            drop(ctx);
                            destroy_hosted_window();
                            remove_notify_icon(hwnd);
                            let _ = win_tray::DestroyWindow(hwnd);
                        }
                        _ => {}
                    }
                }
            }
            0
        }
        win_tray::WM_TIMER => {
            let should_stop = TRAY_CTX
                .get()
                .and_then(|l| l.lock().ok())
                .map(|c| c.stop_flag.load(Ordering::Relaxed))
                .unwrap_or(false);
            if should_stop {
                remove_notify_icon(hwnd);
                let _ = win_tray::DestroyWindow(hwnd);
                return 0;
            }
            refresh_notify_icon(hwnd, win_tray::NIM_MODIFY);
            0
        }
        win_tray::WM_CLOSE => {
            remove_notify_icon(hwnd);
            let _ = win_tray::DestroyWindow(hwnd);
            0
        }
        win_tray::WM_DESTROY => {
            let _ = win_tray::KillTimer(hwnd, 1);
            destroy_hosted_window();
            remove_notify_icon(hwnd);
            win_tray::PostQuitMessage(0);
            0
        }
        _ => win_tray::DefWindowProcW(hwnd, msg, w_param, l_param),
    }
}

#[cfg(windows)]
pub fn run_sae_tray_daemon(
    cfg: SaeUpdaterConfig,
    post_update: bool,
    config_override: Option<PathBuf>,
    open_ui_on_start: bool,
) -> Result<(), String> {
    run_sae_tray_daemon_impl(cfg, post_update, config_override, open_ui_on_start)
}

#[cfg(windows)]
fn run_sae_tray_daemon_impl(
    cfg: SaeUpdaterConfig,
    post_update: bool,
    config_override: Option<PathBuf>,
    open_ui_on_start: bool,
) -> Result<(), String> {
    let Some(guard) = SaeUpdaterSingleInstance::try_acquire() else {
        return Ok(());
    };
    let guard_slot = Arc::new(Mutex::new(Some(guard)));
    clear_stop_signal(&cfg.install_dir);

    let cur_exe =
        std::env::current_exe().unwrap_or_else(|_| cfg.install_dir.join("sae_updater.exe"));
    if post_update {
        cleanup_prev_exe(&cur_exe);
    }

    let icons = [
        win_tray::create_hicon_from_rgba(&generate_sae_icon_rgba(SaeTrayState::Synced)),
        win_tray::create_hicon_from_rgba(&generate_sae_icon_rgba(SaeTrayState::Syncing)),
        win_tray::create_hicon_from_rgba(&generate_sae_icon_rgba(SaeTrayState::Updated)),
        win_tray::create_hicon_from_rgba(&generate_sae_icon_rgba(SaeTrayState::Paused)),
        win_tray::create_hicon_from_rgba(&generate_sae_icon_rgba(SaeTrayState::Warning)),
    ];
    if icons.iter().any(|h| h.is_null()) {
        for h in icons {
            if !h.is_null() {
                unsafe { win_tray::DestroyIcon(h); }
            }
        }
        return Err("create_sae_tray_icons_failed".into());
    }

    let paused = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let sync_now = Arc::new(AtomicBool::new(true));
    let state_code = Arc::new(AtomicU64::new(SaeTrayState::Synced as u64));
    let tooltip_text = Arc::new(Mutex::new(
        "stackC SAE/SAI Auto-Updater (Offline) — Initializing".to_string(),
    ));
    let balloon_pending = Arc::new(Mutex::new(None));

    let taskbar_msg = unsafe {
        let w = win_tray::to_wide("TaskbarCreated");
        win_tray::RegisterWindowMessageW(w.as_ptr())
    };
    let lib_show_msg = unsafe {
        win_tray::RegisterWindowMessageW(win_tray::to_wide("StackCSaeLibraryShow").as_ptr())
    };
    let lib_refresh_msg = unsafe {
        win_tray::RegisterWindowMessageW(win_tray::to_wide("StackCSaeLibraryRefresh").as_ptr())
    };

    let _ = TRAY_CTX.set(Mutex::new(TrayContext {
        cfg: cfg.clone(),
        paused: paused.clone(),
        stop_flag: stop_flag.clone(),
        sync_now: sync_now.clone(),
        state_code: state_code.clone(),
        tooltip_text: tooltip_text.clone(),
        balloon_pending: balloon_pending.clone(),
        icons: icons.map(|h| h as usize),
        current_icon_idx: 0,
        taskbar_created_msg: taskbar_msg,
        library_show_msg: lib_show_msg,
        library_refresh_msg: lib_refresh_msg,
        last_front_end_launch: None,
    }));

    let hwnd = unsafe {
        crate::win_tray_common::create_tray_host_window(
            "StackCSaeUpdaterTrayClass",
            "stackC SAE/SAI Auto-Updater",
            icons[0],
            tray_wnd_proc,
        )
    };
    if hwnd.is_null() {
        return Err("create_sae_tray_window_failed".into());
    }

    update_updater_tray_state(&cfg.install_dir, SaeTrayState::Synced, true);
    refresh_notify_icon(hwnd, win_tray::NIM_ADD);
    unsafe {
        let _ = win_tray::SetTimer(hwnd, 1, 2000, std::ptr::null());
    }
    if open_ui_on_start {
        let init_bridge = UpdaterUiBridge {
            paused: paused.clone(),
            sync_now: sync_now.clone(),
            state_code: state_code.clone(),
            tooltip_text: tooltip_text.clone(),
        };
        open_or_focus_hosted_window(cfg.clone(), init_bridge);
    }

    let hwnd_usize = hwnd as usize;
    let worker_cfg = cfg.clone();
    let worker_paused = paused.clone();
    let worker_stop = stop_flag.clone();
    let worker_sync_now = sync_now.clone();
    let worker_state = state_code.clone();
    let worker_tip = tooltip_text.clone();
    let worker_balloon = balloon_pending.clone();
    let worker_guard = guard_slot.clone();

    let worker = thread::spawn(move || {
        let mut tick = 0u64;
        loop {
            if worker_stop.load(Ordering::Relaxed) || is_stop_requested(&worker_cfg.install_dir) {
                worker_stop.store(true, Ordering::Relaxed);
                unsafe {
                    let _ = win_tray::PostMessageW(
                        hwnd_usize as win_tray::HWND,
                        win_tray::WM_CLOSE,
                        0,
                        0,
                    );
                }
                break;
            }

            if !worker_paused.load(Ordering::Relaxed) {
                worker_state.store(SaeTrayState::Syncing as u64, Ordering::Relaxed);
                let force_full = tick == 0 || (tick % 6 == 0) || worker_sync_now.swap(false, Ordering::Relaxed);
                let summary = sync_all(&worker_cfg, force_full, true, true);
                tick += 1;

                if summary.self_update_available && worker_cfg.auto_self_update {
                    if let Some(ref src_exe) = summary.self_update_source {
                        if let Ok(mut g) = worker_guard.lock() {
                            if let Some(s) = g.take() {
                                s.release();
                            }
                        }
                        if matches!(
                            apply_self_update_atomic(&cur_exe, src_exe, config_override.as_deref()),
                            Ok((true, _))
                        ) {
                            worker_stop.store(true, Ordering::Relaxed);
                            unsafe {
                                let _ = win_tray::PostMessageW(
                                    hwnd_usize as win_tray::HWND,
                                    win_tray::WM_CLOSE,
                                    0,
                                    0,
                                );
                            }
                            break;
                        } else if let Ok(mut g) = worker_guard.lock() {
                            if g.is_none() {
                                *g = SaeUpdaterSingleInstance::try_acquire();
                            }
                        }
                    }
                }

                let next_state = if !summary.errors.is_empty() {
                    SaeTrayState::Warning
                } else if summary.runners_updated > 0 || summary.apps_updated > 0 {
                    SaeTrayState::Updated
                } else {
                    SaeTrayState::Synced
                };
                worker_state.store(next_state as u64, Ordering::Relaxed);
                update_updater_tray_state(&worker_cfg.install_dir, next_state, true);

                let tip = format!(
                    "SAE Library Updater [{}] — Click to open | R:{}/{} A:{}/{}",
                    next_state.label(),
                    summary.runners_ready,
                    summary.runners_total,
                    summary.apps_ready,
                    summary.apps_total
                );
                if let Ok(mut t) = worker_tip.lock() {
                    *t = tip;
                }
                if summary.runners_updated > 0 || summary.apps_updated > 0 {
                    if let Ok(mut b) = worker_balloon.lock() {
                        *b = Some((
                            "SAE/SAI Auto-Updater".to_string(),
                            format!(
                                "Updated {} runner(s) and {} game/demo package(s) offline.",
                                summary.runners_updated, summary.apps_updated
                            ),
                        ));
                    }
                }
                if lib_refresh_msg != 0 {
                    unsafe {
                        let _ = win_tray::PostMessageW(
                            hwnd_usize as win_tray::HWND,
                            lib_refresh_msg,
                            0,
                            0,
                        );
                    }
                }
            } else {
                worker_state.store(SaeTrayState::Paused as u64, Ordering::Relaxed);
                update_updater_tray_state(&worker_cfg.install_dir, SaeTrayState::Paused, true);
            }

            let wait_ms = worker_cfg.poll_interval_secs.saturating_mul(1000);
            let mut slept = 0u64;
            while slept < wait_ms {
                if worker_stop.load(Ordering::Relaxed)
                    || is_stop_requested(&worker_cfg.install_dir)
                    || worker_sync_now.load(Ordering::Relaxed)
                {
                    break;
                }
                thread::sleep(Duration::from_millis(400));
                slept += 400;
            }
        }
    });

    unsafe {
        crate::win_tray_common::run_tray_message_pump();
    }

    stop_flag.store(true, Ordering::Relaxed);
    let _ = worker.join();
    update_updater_tray_state(&cfg.install_dir, SaeTrayState::Paused, false);
    clear_stop_signal(&cfg.install_dir);

    unsafe {
        crate::win_tray_common::destroy_tray_icons(&icons);
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn run_sae_tray_daemon(
    _cfg: SaeUpdaterConfig,
    _post_update: bool,
    _config_override: Option<PathBuf>,
    _open_ui_on_start: bool,
) -> Result<(), String> {
    Err("tray daemon requires Windows".into())
}

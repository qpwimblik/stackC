//! Native Win32 System Tray Icon, Procedural Orb `.ico` Encoder, and Live Context Menu
//! for `sc_top_runs_deep_calc`. Pure Rust std + Win32 FFI (`user32`, `gdi32`, `shell32`, `kernel32`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

use stackc_ai::deep_calc::{
    apply_process_priority, apply_update_atomic, check_update, cleanup_prev_exe, clear_stop_signal,
    ensure_windows_autostart, is_daemon_running, is_stop_requested,
    now_epoch_secs, probe_hardware_adaptive, run_deep_cycle, DaemonSingleInstance, DeepCalcConfig,
};
use crate::deep_calc_stats_ui::{
    destroy_stats_window, open_or_focus_stats_window,
    refresh_stats_window_if_visible, run_standalone_stats_dashboard, DeepCalcUiBridge,
};
use stackc_ai::deep_docs_facade::deep_checkpoint::{load_checkpoint, mark_clean_shutdown};
use stackc_ai::deep_docs_facade::deep_codebase_guide::refresh_codebase_guide_now;
use stackc_ai::deep_docs_facade::deep_io::{append_progress_log_entry, now_secs};
use stackc_ai::deep_docs_facade::deep_sota_research::run_daily_sota_research;
use stackc_ai::deep_docs_facade::deep_weekly_digest::refresh_weekly_digest_now;
use stackc_ai::deep_facade::deep_arch_audit::ARCH_UPGRADES_FILE;
use stackc_ai::deep_facade::deep_brains::BRAINS_REPORT_FILE;
use stackc_ai::deep_facade::deep_coworkers::COWORKERS_REPORT_FILE;
use stackc_ai::deep_facade::deep_bug_hunt::{read_bug_hunt_summary, BUG_FIXES_FILE};
use stackc_ai::deep_facade::deep_opt_missions::{read_good_results_summary, GOOD_RESULTS_FILE};
use stackc_ai::deep_facade::eccentricity_journal::{FINDINGS_FILE_NAME, JOURNAL_FILE_NAME};

pub const TRAY_STATE_NAME: &str = "deep_calc_tray.state";
const SHOW_STATS_MSG_NAME: &str = "StackCDeepCalcStatsShow";
const REFRESH_STATS_MSG_NAME: &str = "StackCDeepCalcStatsRefresh";

pub use stackc::win_tray_common::{encode_ico_32x32, generate_orb_rgba, TrayState};

#[cfg(windows)]
mod win_tray {
    pub use stackc_ai::deep_docs_facade::deep_io::fill_wide_buf;
    pub use stackc::win_tray_common::ffi::*;
    pub const WM_TRAYICON: u32 = WM_APP + 1;
}

pub fn verify_tray_assets() -> bool {
    [
        TrayState::Active,
        TrayState::Idle,
        TrayState::YieldedOrBattery,
        TrayState::Paused,
        TrayState::Updating,
        TrayState::TurboIdle,
    ]
    .iter()
    .all(|&st| {
        let rgba = generate_orb_rgba(st);
        let ico = encode_ico_32x32(&rgba);
        stackc::win_tray_common::verify_tray_rgba_assets(&rgba, &ico)
    })
}

/// Signals an already-running `sc_top_runs_deep_calc` tray daemon to open/focus its upgraded stats dashboard.
#[cfg(windows)]
pub fn signal_running_daemon_open_stats() -> bool {
    let wcls = win_tray::to_wide("ScTopRunsDeepCalcTrayClass");
    let hwnd = unsafe { win_tray::FindWindowW(wcls.as_ptr(), std::ptr::null()) };
    if hwnd.is_null() {
        return false;
    }
    let wmsg = win_tray::to_wide(SHOW_STATS_MSG_NAME);
    let msg_id = unsafe { win_tray::RegisterWindowMessageW(wmsg.as_ptr()) };
    if msg_id == 0 {
        return false;
    }
    unsafe { win_tray::PostMessageW(hwnd, msg_id, 0, 0) != 0 }
}

#[cfg(not(windows))]
pub fn signal_running_daemon_open_stats() -> bool {
    false
}

pub fn is_tray_active(install_dir: &Path) -> bool {
    stackc::win_tray_common::is_tray_state_active(
        install_dir,
        TRAY_STATE_NAME,
        "tray_active=true",
        is_daemon_running(),
    )
}

#[cfg(windows)]
struct TraySnapshot {
    state: TrayState,
    tooltip: String,
    balloon_pending: Option<(String, String)>,
}

#[cfg(windows)]
struct TrayShared {
    cfg: DeepCalcConfig,
    cur_exe: PathBuf,
    cfg_override: Option<PathBuf>,
    bridge: DeepCalcUiBridge,
    shutdown: AtomicBool,
    last_good_balloon_ts: AtomicU64,
    last_left_open_ms: AtomicU64,
    tray_hwnd: AtomicU64,
    refresh_stats_msg: u32,
    snap: Mutex<TraySnapshot>,
}

#[cfg(windows)]
struct TrayRuntime {
    shared: Arc<TrayShared>,
    icons: [usize; 6],
    taskbar_created_msg: u32,
    show_stats_msg: u32,
    refresh_stats_msg: u32,
    last_state: Option<TrayState>,
    last_tip: String,
    icon_added: bool,
}

#[cfg(windows)]
static TRAY_RT: OnceLock<Mutex<Option<TrayRuntime>>> = OnceLock::new();

#[cfg(windows)]
const CMD_STATUS: usize = 1001;
#[cfg(windows)]
const CMD_RUN_NOW: usize = 1002;
#[cfg(windows)]
const CMD_TOGGLE_PAUSE: usize = 1003;
#[cfg(windows)]
const CMD_CHECK_UPDATE: usize = 1004;
#[cfg(windows)]
const CMD_OPEN_KB: usize = 1005;
#[cfg(windows)]
const CMD_OPEN_WS: usize = 1006;
#[cfg(windows)]
const CMD_EXIT: usize = 1007;
#[cfg(windows)]
const CMD_OPEN_JOURNAL: usize = 1008;
#[cfg(windows)]
const CMD_OPEN_FINDINGS: usize = 1009;
#[cfg(windows)]
const CMD_OPEN_GOOD_RESULTS: usize = 1010;
#[cfg(windows)]
const CMD_OPEN_BUG_FIXES: usize = 1011;
#[cfg(windows)]
const CMD_OPEN_ARCH_UPGRADES: usize = 1013;
#[cfg(windows)]
const CMD_OPEN_BRAINS_REPORT: usize = 1012;
#[cfg(windows)]
const CMD_PRUNE_LOGS: usize = 1014;
#[cfg(windows)]
const CMD_OPEN_ROLLING_WORK: usize = 1015;
#[cfg(windows)]
const CMD_ROLL_WORK_NOW: usize = 1016;
#[cfg(windows)]
const CMD_OPEN_ALPHA_EVOLVE: usize = 1017;
#[cfg(windows)]
const CMD_RUN_ALPHA_EVOLVE: usize = 1018;
#[cfg(windows)]
const CMD_OPEN_WEEKLY_UPDATE: usize = 1019;
#[cfg(windows)]
const CMD_RUN_SOTA_RESEARCH: usize = 1020;
#[cfg(windows)]
const CMD_OPEN_SOTA_LOG: usize = 1021;
#[cfg(windows)]
const CMD_OPEN_CODEBASE_GUIDE: usize = 1022;
#[cfg(windows)]
const CMD_OPEN_SAE_LIB: usize = 1023;
#[cfg(windows)]
const CMD_OPEN_CHAT: usize = 1024;
#[cfg(windows)]
const CMD_SYNC_SAE_NOW: usize = 1025;
#[cfg(windows)]
const CMD_OPEN_COWORKERS_REPORT: usize = 1026;
#[cfg(windows)]
const CMD_OPEN_CHORES: usize = 1027;

#[cfg(windows)]
fn build_nid(hwnd: win_tray::HWND, flags: u32, h_icon: win_tray::HICON, tip: &str) -> win_tray::NotifyIconDataW {
    let mut nid = win_tray::NotifyIconDataW {
        cb_size: std::mem::size_of::<win_tray::NotifyIconDataW>() as u32,
        hwnd,
        uid: 1,
        u_flags: flags,
        u_callback_message: win_tray::WM_TRAYICON,
        h_icon,
        sz_tip: [0u16; 128],
        dw_state: 0,
        dw_state_mask: 0,
        sz_info: [0u16; 256],
        u_timeout_or_version: 0,
        sz_info_title: [0u16; 64],
        dw_info_flags: 0,
        guid_item: [0u8; 16],
        h_balloon_icon: std::ptr::null_mut(),
    };
    win_tray::fill_wide_buf(&mut nid.sz_tip, tip);
    nid
}

#[cfg(windows)]
fn update_deep_calc_tray_state(install_dir: &Path, active: bool, hwnd: win_tray::HWND, state: TrayState) {
    let payload = if active {
        Some(format!(
            "tray_active=true|hwnd={:?}|pid={}|state={}\n",
            hwnd,
            std::process::id(),
            state.label()
        ))
    } else {
        None
    };
    stackc::win_tray_common::write_tray_state_file(
        install_dir,
        TRAY_STATE_NAME,
        payload.as_deref(),
        "tray_state_write_err",
    );
}

#[cfg(windows)]
fn show_context_menu(hwnd: win_tray::HWND, paused: bool) {
    unsafe {
        let hmenu = win_tray::CreatePopupMenu();
        if hmenu.is_null() {
            return;
        }
        let add = |flags: u32, id: usize, label: &str| {
            let w = win_tray::to_wide(label);
            win_tray::AppendMenuW(hmenu, flags, id, w.as_ptr());
        };
        add(win_tray::MF_STRING, CMD_STATUS, "Open SC Bot (Stats & Telemetry)");
        add(win_tray::MF_STRING, CMD_OPEN_SAE_LIB, "Open SC Bot - SAE Installs & Updates");
        add(win_tray::MF_STRING, CMD_OPEN_CHAT, "Open SC Bot - Chat (Web Assisted)");
        add(win_tray::MF_STRING, CMD_OPEN_CHORES, "Open SC Bot - Daily Chores (8 AI Prompts)");
        add(win_tray::MF_STRING, CMD_SYNC_SAE_NOW, "Sync SAE Installs & Updates Now");
        add(win_tray::MF_STRING, CMD_RUN_NOW, "Run Deep Cycle Now");
        add(
            win_tray::MF_STRING,
            CMD_TOGGLE_PAUSE,
            if paused { "Resume SC Bot" } else { "Pause SC Bot" },
        );
        add(win_tray::MF_STRING, CMD_RUN_SOTA_RESEARCH, "Run Daily SOTA AI Research Now");
        add(win_tray::MF_STRING, CMD_CHECK_UPDATE, "Check Offline Update Now");
        add(win_tray::MF_STRING, CMD_PRUNE_LOGS, "Prune All Logs Now");
        add(win_tray::MF_STRING, CMD_ROLL_WORK_NOW, "Roll Periodic Work Epoch Now");
        add(win_tray::MF_STRING, CMD_RUN_ALPHA_EVOLVE, "Run AlphaEvolve Weekly Step Now");
        win_tray::AppendMenuW(hmenu, win_tray::MF_SEPARATOR, 0, std::ptr::null());
        add(win_tray::MF_STRING, CMD_OPEN_SOTA_LOG, "View SOTA Research Log (SC Bot)");
        add(win_tray::MF_STRING, CMD_OPEN_CODEBASE_GUIDE, "View Weekly Codebase Guide (SC Bot)");
        add(win_tray::MF_STRING, CMD_OPEN_WEEKLY_UPDATE, "Open Weekly Update Message");
        add(win_tray::MF_STRING, CMD_OPEN_KB, "Open DEEP_CALC_KB.txt");
        add(win_tray::MF_STRING, CMD_OPEN_ROLLING_WORK, "Open Rolling Work Schedule");
        add(win_tray::MF_STRING, CMD_OPEN_ALPHA_EVOLVE, "Open AlphaEvolve Weekly Report");
        add(win_tray::MF_STRING, CMD_OPEN_GOOD_RESULTS, "Open Good Results Inbox");
        add(win_tray::MF_STRING, CMD_OPEN_BUG_FIXES, "Open Bug & Fix Report");
        add(win_tray::MF_STRING, CMD_OPEN_ARCH_UPGRADES, "Open Architectural Upgrades Report");
        add(win_tray::MF_STRING, CMD_OPEN_BRAINS_REPORT, "Open 8-Brain AlphaZero Report");
        add(win_tray::MF_STRING, CMD_OPEN_COWORKERS_REPORT, "Open 32-Bit Neural Co-Workers Report");
        add(win_tray::MF_STRING, CMD_OPEN_JOURNAL, "Open Creativity Journal");
        add(win_tray::MF_STRING, CMD_OPEN_FINDINGS, "Open Philosophy Findings");
        add(win_tray::MF_STRING, CMD_OPEN_WS, "Open Workspace Folder");
        win_tray::AppendMenuW(hmenu, win_tray::MF_SEPARATOR, 0, std::ptr::null());
        add(win_tray::MF_STRING, CMD_EXIT, "Turn Off Deep Calc Daemon");

        let mut pt = win_tray::Point { x: 0, y: 0 };
        win_tray::GetCursorPos(&mut pt);
        win_tray::SetForegroundWindow(hwnd);
        win_tray::TrackPopupMenuEx(
            hmenu,
            win_tray::TPM_RIGHTBUTTON | win_tray::TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            hwnd,
            std::ptr::null(),
        );
        win_tray::DestroyMenu(hmenu);
    }
}

#[cfg(windows)]
fn show_deep_calc_left_menu(hwnd: win_tray::HWND, paused: bool) {
    // SAFETY: Standard Win32 popup menu APIs on our valid tray host `hwnd`; menu destroyed right after tracking.
    unsafe {
        let hmenu = win_tray::CreatePopupMenu();
        if hmenu.is_null() {
            return;
        }
        let add = |flags: u32, id: usize, label: &str| {
            let w = win_tray::to_wide(label);
            win_tray::AppendMenuW(hmenu, flags, id, w.as_ptr());
        };
        add(win_tray::MF_STRING, CMD_STATUS, "Open SC Bot (Stats & Telemetry)");
        add(win_tray::MF_STRING, CMD_OPEN_SAE_LIB, "Open SC Bot - SAE Installs & Updates");
        add(win_tray::MF_STRING, CMD_OPEN_CHAT, "Open SC Bot - Chat (Web Assisted)");
        win_tray::AppendMenuW(hmenu, win_tray::MF_SEPARATOR, 0, std::ptr::null());
        add(
            win_tray::MF_STRING,
            CMD_TOGGLE_PAUSE,
            if paused { "Resume Deep Calc" } else { "Pause Deep Calc" },
        );
        add(win_tray::MF_STRING, CMD_RUN_NOW, "Run Deep Cycle Now");
        win_tray::AppendMenuW(hmenu, win_tray::MF_SEPARATOR, 0, std::ptr::null());
        add(win_tray::MF_STRING, CMD_EXIT, "Turn Off Deep Calc Daemon");

        let mut pt = win_tray::Point { x: 0, y: 0 };
        win_tray::GetCursorPos(&mut pt);
        win_tray::SetForegroundWindow(hwnd);
        win_tray::TrackPopupMenuEx(
            hmenu,
            win_tray::TPM_RIGHTBUTTON | win_tray::TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            hwnd,
            std::ptr::null(),
        );
        win_tray::DestroyMenu(hmenu);
    }
}

#[cfg(windows)]
fn tray_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(windows)]
fn clone_open_args(lock: &Mutex<Option<TrayRuntime>>) -> Option<(DeepCalcConfig, DeepCalcUiBridge)> {
    lock.lock()
        .ok()
        .and_then(|g| g.as_ref().map(|rt| (rt.shared.cfg.clone(), rt.shared.bridge.clone())))
}

#[cfg(windows)]
unsafe extern "system" fn tray_wnd_proc(
    hwnd: win_tray::HWND,
    msg: u32,
    w_param: win_tray::WPARAM,
    l_param: win_tray::LPARAM,
) -> win_tray::LRESULT {
    let lock = TRAY_RT.get_or_init(|| Mutex::new(None));
    let mut show_tab: Option<Option<u8>> = None;
    let mut do_refresh = false;
    if let Ok(mut guard) = lock.lock() {
        if let Some(ref mut rt) = *guard {
            if rt.taskbar_created_msg != 0 && msg == rt.taskbar_created_msg {
                let st = rt.shared.snap.lock().map(|s| s.state).unwrap_or(TrayState::Idle);
                let tip = rt.shared.snap.lock().map(|s| s.tooltip.clone()).unwrap_or_default();
                let nid = build_nid(
                    hwnd,
                    win_tray::NIF_MESSAGE | win_tray::NIF_ICON | win_tray::NIF_TIP,
                    rt.icons[st as usize] as win_tray::HICON,
                    &tip,
                );
                let added = win_tray::Shell_NotifyIconW(win_tray::NIM_ADD, &nid) != 0;
                rt.icon_added = added;
                update_deep_calc_tray_state(&rt.shared.cfg.install_dir, added, hwnd, st);
                return 0;
            }
            if rt.show_stats_msg != 0 && msg == rt.show_stats_msg {
                show_tab = Some(None);
            } else if rt.refresh_stats_msg != 0 && msg == rt.refresh_stats_msg {
                do_refresh = true;
            }
        }
    }
    if do_refresh {
        refresh_stats_window_if_visible();
        return 0;
    }
    if let Some(t) = show_tab {
        if let Some((cfg, br)) = clone_open_args(lock) {
            open_or_focus_stats_window(cfg, br, t);
        }
        return 0;
    }

    match msg {
        win_tray::WM_TIMER => {
            let mut do_destroy: Option<PathBuf> = None;
            if let Ok(mut guard) = lock.lock() {
                if let Some(ref mut rt) = *guard {
                    let ui_stop = rt.shared.bridge.shutdown_requested.load(Ordering::Relaxed);
                    if rt.shared.shutdown.load(Ordering::Relaxed)
                        || ui_stop
                        || is_stop_requested(&rt.shared.cfg.install_dir)
                    {
                        if ui_stop {
                            mark_clean_shutdown(
                                &rt.shared.cfg.workspace,
                                rt.shared.bridge.user_paused.load(Ordering::Relaxed),
                                now_secs(),
                            );
                        }
                        rt.shared.shutdown.store(true, Ordering::Relaxed);
                        do_destroy = Some(rt.shared.cfg.install_dir.clone());
                    } else {
                        let (st, tip, balloon) = {
                            let mut s = rt.shared.snap.lock().unwrap_or_else(|e| e.into_inner());
                            (s.state, s.tooltip.clone(), s.balloon_pending.take())
                        };
                        rt.shared.bridge.state_code.store(st as u64, Ordering::Relaxed);
                        if let Ok(mut tt) = rt.shared.bridge.tooltip_text.lock() {
                            *tt = tip.clone();
                        }
                        let state_missing = !rt.shared.cfg.install_dir.join(TRAY_STATE_NAME).exists();
                        if !rt.icon_added || rt.last_state != Some(st) || rt.last_tip != tip || balloon.is_some() || state_missing {
                            let mut flags = win_tray::NIF_ICON | win_tray::NIF_TIP;
                            if balloon.is_some() {
                                flags |= win_tray::NIF_INFO;
                            }
                            let mut nid = build_nid(hwnd, flags, rt.icons[st as usize] as win_tray::HICON, &tip);
                            if let Some((title, body)) = balloon {
                                win_tray::fill_wide_buf(&mut nid.sz_info_title, &title);
                                win_tray::fill_wide_buf(&mut nid.sz_info, &body);
                                nid.dw_info_flags = win_tray::NIIF_INFO;
                            }
                            let mod_ok = if rt.icon_added {
                                win_tray::Shell_NotifyIconW(win_tray::NIM_MODIFY, &nid) != 0
                            } else {
                                false
                            };
                            if !mod_ok {
                                let mut nid_add = build_nid(
                                    hwnd,
                                    win_tray::NIF_MESSAGE | flags,
                                    rt.icons[st as usize] as win_tray::HICON,
                                    &tip,
                                );
                                nid_add.sz_info_title = nid.sz_info_title;
                                nid_add.sz_info = nid.sz_info;
                                nid_add.dw_info_flags = nid.dw_info_flags;
                                rt.icon_added = win_tray::Shell_NotifyIconW(win_tray::NIM_ADD, &nid_add) != 0;
                            }
                            update_deep_calc_tray_state(&rt.shared.cfg.install_dir, rt.icon_added, hwnd, st);
                            rt.last_state = Some(st);
                            rt.last_tip = tip;
                        }
                    }
                }
            }
            if let Some(idir) = do_destroy {
                destroy_stats_window();
                let nid = build_nid(hwnd, 0, std::ptr::null_mut(), "");
                win_tray::Shell_NotifyIconW(win_tray::NIM_DELETE, &nid);
                update_deep_calc_tray_state(&idir, false, hwnd, TrayState::Paused);
                win_tray::KillTimer(hwnd, 1);
                win_tray::DestroyWindow(hwnd);
            }
            0
        }
        win_tray::WM_TRAYICON => {
            let ev = (l_param as u32) & 0xFFFF;
            if ev == win_tray::WM_RBUTTONUP {
                let paused = lock
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(|rt| rt.shared.bridge.user_paused.load(Ordering::Relaxed)))
                    .unwrap_or(false);
                show_context_menu(hwnd, paused);
            } else if ev == win_tray::WM_LBUTTONUP {
                let paused = lock
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(|rt| rt.shared.bridge.user_paused.load(Ordering::Relaxed)))
                    .unwrap_or(false);
                show_deep_calc_left_menu(hwnd, paused);
            } else if ev == win_tray::WM_LBUTTONDBLCLK {
                let allow_open = lock
                    .lock()
                    .ok()
                    .and_then(|g| {
                        g.as_ref().map(|rt| {
                            let now_ms = tray_now_ms();
                            let prev = rt.shared.last_left_open_ms.load(Ordering::Relaxed);
                            if now_ms.saturating_sub(prev) >= 400 {
                                rt.shared.last_left_open_ms.store(now_ms, Ordering::Relaxed);
                                true
                            } else {
                                false
                            }
                        })
                    })
                    .unwrap_or(false);
                if allow_open {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, None);
                    }
                }
            }
            0
        }
        win_tray::WM_COMMAND => {
            let cmd_id = w_param & 0xFFFF;
            match cmd_id {
                CMD_STATUS => {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, None);
                    }
                }
                CMD_OPEN_SOTA_LOG => {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, Some(3));
                    }
                }
                CMD_OPEN_CODEBASE_GUIDE => {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, Some(4));
                    }
                }
                CMD_OPEN_SAE_LIB => {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, Some(1));
                    }
                }
                CMD_OPEN_CHAT => {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, Some(2));
                    }
                }
                CMD_OPEN_CHORES => {
                    if let Some((cfg, br)) = clone_open_args(lock) {
                        open_or_focus_stats_window(cfg, br, Some(6));
                    }
                }
                CMD_SYNC_SAE_NOW => {
                    if let Ok(guard) = lock.lock() {
                        if let Some(ref rt) = *guard {
                            rt.shared.bridge.sae_paused.store(false, Ordering::Relaxed);
                            rt.shared.bridge.sae_sync_now.store(true, Ordering::Relaxed);
                            if let Ok(mut s) = rt.shared.snap.lock() {
                                s.balloon_pending = Some((
                                    "SC Bot SAE Auto-Updater".into(),
                                    "Queued integrated SAE/SAI library sync...".into(),
                                ));
                            }
                        }
                    }
                }
                CMD_RUN_SOTA_RESEARCH => {
                    if let Ok(guard) = lock.lock() {
                        if let Some(ref rt) = *guard {
                            rt.shared.bridge.trigger_research.store(true, Ordering::Relaxed);
                            if let Ok(mut s) = rt.shared.snap.lock() {
                                s.balloon_pending = Some((
                                    "sc_top_runs Deep Calc".into(),
                                    "Queued Daily SOTA AI Research lookup (arXiv + OpenAlex)...".into(),
                                ));
                            }
                        }
                    }
                }
                CMD_RUN_NOW => {
                    if let Ok(guard) = lock.lock() {
                        if let Some(ref rt) = *guard {
                            rt.shared.bridge.user_paused.store(false, Ordering::Relaxed);
                            rt.shared.bridge.trigger_now.store(true, Ordering::Relaxed);
                            if let Ok(mut s) = rt.shared.snap.lock() {
                                s.balloon_pending = Some((
                                    "sc_top_runs Deep Calc".into(),
                                    "Starting immediate deep calculation cycle...".into(),
                                ));
                            }
                        }
                    }
                }
                CMD_TOGGLE_PAUSE => {
                    if let Ok(guard) = lock.lock() {
                        if let Some(ref rt) = *guard {
                            let next = !rt.shared.bridge.user_paused.load(Ordering::Relaxed);
                            rt.shared.bridge.user_paused.store(next, Ordering::Relaxed);
                            if let Ok(mut s) = rt.shared.snap.lock() {
                                s.state = if next { TrayState::Paused } else { TrayState::Idle };
                                s.tooltip = if next {
                                    "sc_top_runs Deep Calc | Paused by user".into()
                                } else {
                                    "sc_top_runs Deep Calc | Resumed".into()
                                };
                            }
                        }
                    }
                }
                CMD_CHECK_UPDATE => {
                    // Clone shared handle and release TRAY_RT lock before blocking update I/O.
                    let shared_opt = lock.lock().ok().and_then(|g| g.as_ref().map(|rt| Arc::clone(&rt.shared)));
                    if let Some(shared) = shared_opt {
                        let chk = check_update(&shared.cur_exe, &shared.cfg.update_source);
                        let msg_body = if chk.available {
                            match apply_update_atomic(
                                &shared.cur_exe,
                                &shared.cfg.update_source,
                                true,
                                shared.cfg_override.as_deref(),
                            ) {
                                Ok((true, sha)) => {
                                    shared.shutdown.store(true, Ordering::Relaxed);
                                    let short: String = sha.chars().take(12).collect();
                                    format!("Updated & restarting ({}..)", short)
                                }
                                Ok((false, _)) => "Already up to date.".into(),
                                Err(e) => format!("Update check error: {}", e),
                            }
                        } else {
                            format!("Offline auto-update status: {}", chk.reason)
                        };
                        if let Ok(mut s) = shared.snap.lock() {
                            s.balloon_pending = Some(("sc_top_runs Deep Calc Update".into(), msg_body));
                        }
                    }
                }
                CMD_PRUNE_LOGS => {
                    let shared_opt = lock.lock().ok().and_then(|g| g.as_ref().map(|rt| Arc::clone(&rt.shared)));
                    if let Some(shared) = shared_opt {
                        let lp = stackc_ai::deep_docs_facade::deep_log_pruner::prune_all_logs(&shared.cfg.workspace, false);
                        let msg_body = stackc_ai::deep_docs_facade::deep_log_pruner::format_log_prune_compact(&lp);
                        if let Ok(mut s) = shared.snap.lock() {
                            s.balloon_pending = Some(("sc_top_runs Deep Calc Logs".into(), msg_body));
                        }
                    }
                }
                CMD_ROLL_WORK_NOW => {
                    let shared_opt = lock.lock().ok().and_then(|g| g.as_ref().map(|rt| Arc::clone(&rt.shared)));
                    if let Some(shared) = shared_opt {
                        let msg_body = match stackc_ai::deep_facade::deep_rolling_work::roll_work_now(
                            &shared.cfg.workspace,
                            "all",
                        ) {
                            Ok((rolled, compact)) => format!("Rolled {} streams | {}", rolled, compact),
                            Err(e) => format!("Roll error: {}", e),
                        };
                        if let Ok(mut s) = shared.snap.lock() {
                            s.balloon_pending = Some(("sc_top_runs Deep Calc Rolling Work".into(), msg_body));
                        }
                    }
                }
                CMD_RUN_ALPHA_EVOLVE => {
                    if let Ok(guard) = lock.lock() {
                        if let Some(ref rt) = *guard {
                            rt.shared.bridge.trigger_evolve.store(true, Ordering::Relaxed);
                            if let Ok(mut s) = rt.shared.snap.lock() {
                                s.balloon_pending = Some((
                                    "sc_top_runs Deep Calc AlphaEvolve".into(),
                                    "Queued AlphaEvolve weekly evolution step...".into(),
                                ));
                            }
                        }
                    }
                }
                CMD_OPEN_KB
                | CMD_OPEN_ROLLING_WORK
                | CMD_OPEN_ALPHA_EVOLVE
                | CMD_OPEN_WEEKLY_UPDATE
                | CMD_OPEN_GOOD_RESULTS
                | CMD_OPEN_BUG_FIXES
                | CMD_OPEN_ARCH_UPGRADES
                | CMD_OPEN_BRAINS_REPORT
                | CMD_OPEN_COWORKERS_REPORT
                | CMD_OPEN_JOURNAL
                | CMD_OPEN_FINDINGS
                | CMD_OPEN_WS => {
                    let target = lock.lock().ok().and_then(|g| {
                        g.as_ref().map(|rt| {
                            if cmd_id == CMD_OPEN_KB {
                                rt.shared.cfg.kb_path.clone()
                            } else if cmd_id == CMD_OPEN_ROLLING_WORK {
                                rt.shared.cfg.workspace.join(stackc_ai::deep_facade::deep_rolling_work::ROLLING_WORK_FILE)
                            } else if cmd_id == CMD_OPEN_ALPHA_EVOLVE {
                                rt.shared.cfg.workspace.join(stackc_ai::deep_facade::deep_alpha_evolve::ALPHA_EVOLVE_FILE)
                            } else if cmd_id == CMD_OPEN_WEEKLY_UPDATE {
                                let p = rt.shared.cfg.workspace.join(stackc_ai::deep_docs_facade::deep_weekly_digest::WEEKLY_UPDATE_FILE);
                                if !p.is_file() {
                                    let _ = stackc_ai::deep_docs_facade::deep_weekly_digest::refresh_weekly_digest_now(&rt.shared.cfg.workspace, None);
                                }
                                p
                            } else if cmd_id == CMD_OPEN_GOOD_RESULTS {
                                rt.shared.cfg.workspace.join(GOOD_RESULTS_FILE)
                            } else if cmd_id == CMD_OPEN_BUG_FIXES {
                                rt.shared.cfg.workspace.join(BUG_FIXES_FILE)
                            } else if cmd_id == CMD_OPEN_ARCH_UPGRADES {
                                rt.shared.cfg.workspace.join(ARCH_UPGRADES_FILE)
                            } else if cmd_id == CMD_OPEN_BRAINS_REPORT {
                                rt.shared.cfg.workspace.join(BRAINS_REPORT_FILE)
                            } else if cmd_id == CMD_OPEN_COWORKERS_REPORT {
                                rt.shared.cfg.workspace.join(COWORKERS_REPORT_FILE)
                            } else if cmd_id == CMD_OPEN_JOURNAL {
                                rt.shared.cfg.workspace.join(JOURNAL_FILE_NAME)
                            } else if cmd_id == CMD_OPEN_FINDINGS {
                                rt.shared.cfg.workspace.join(FINDINGS_FILE_NAME)
                            } else {
                                rt.shared.cfg.workspace.clone()
                            }
                        })
                    });
                    if let Some(p) = target {
                        let wop = win_tray::to_wide("open");
                        let wp = win_tray::to_wide(&p.to_string_lossy());
                        win_tray::ShellExecuteW(
                            hwnd,
                            wop.as_ptr(),
                            wp.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            win_tray::SW_SHOWNORMAL,
                        );
                    }
                }
                CMD_EXIT => {
                    if let Ok(guard) = lock.lock() {
                        if let Some(ref rt) = *guard {
                            rt.shared.shutdown.store(true, Ordering::Relaxed);
                            mark_clean_shutdown(
                                &rt.shared.cfg.workspace,
                                rt.shared.bridge.user_paused.load(Ordering::Relaxed),
                                now_secs(),
                            );
                        }
                    }
                    destroy_stats_window();
                    let nid = build_nid(hwnd, 0, std::ptr::null_mut(), "");
                    win_tray::Shell_NotifyIconW(win_tray::NIM_DELETE, &nid);
                    win_tray::KillTimer(hwnd, 1);
                    win_tray::DestroyWindow(hwnd);
                }
                _ => {}
            }
            0
        }
        win_tray::WM_DESTROY => {
            win_tray::PostQuitMessage(0);
            0
        }
        _ => win_tray::DefWindowProcW(hwnd, msg, w_param, l_param),
    }
}

#[cfg(windows)]
fn notify_stats_refresh(shared: &TrayShared) {
    let hwnd_u = shared.tray_hwnd.load(Ordering::Relaxed);
    if hwnd_u != 0 && shared.refresh_stats_msg != 0 {
        unsafe {
            win_tray::PostMessageW(hwnd_u as win_tray::HWND, shared.refresh_stats_msg, 0, 0);
        }
    }
}

#[cfg(windows)]
fn spawn_sae_sync_worker(shared: Arc<TrayShared>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut sae_cfg = stackc::sae_updater::load_config(None);
        if shared.cfg.workspace.is_dir() {
            sae_cfg.workspace = shared.cfg.workspace.clone();
        }
        let mut last_sync = 0u64;
        while !shared.shutdown.load(Ordering::Relaxed)
            && !shared.bridge.shutdown_requested.load(Ordering::Relaxed)
        {
            let forced = shared.bridge.sae_sync_now.swap(false, Ordering::Relaxed);
            let paused = shared.bridge.sae_paused.load(Ordering::Relaxed);
            let now_ts = now_secs();
            let interval = sae_cfg.poll_interval_secs.max(15);
            if forced || (!paused && now_ts.saturating_sub(last_sync) >= interval) {
                last_sync = now_ts;
                let rep = stackc::sae_updater::sync_all(&sae_cfg, forced, false, true);
                let msg = format!(
                    "SAE Sync: {}/{} runners, {}/{} apps ({:.0}ms, err={})",
                    rep.runners_ready, rep.runners_total, rep.apps_ready, rep.apps_total, rep.elapsed_ms, rep.errors.len()
                );
                if let Ok(mut sl) = shared.bridge.sae_status_line.lock() {
                    *sl = msg;
                }
                if (rep.apps_updated > 0 || rep.runners_updated > 0) && !rep.updated_items.is_empty() {
                    if let Ok(mut s) = shared.snap.lock() {
                        s.balloon_pending = Some((
                            "SC Bot SAE Auto-Updater".into(),
                            format!("Updated {} item(s): {}", rep.updated_items.len(), rep.updated_items[0]),
                        ));
                    }
                }
                notify_stats_refresh(&shared);
            }
            for _ in 0..8 {
                if shared.shutdown.load(Ordering::Relaxed)
                    || shared.bridge.shutdown_requested.load(Ordering::Relaxed)
                    || shared.bridge.sae_sync_now.load(Ordering::Relaxed)
                {
                    break;
                }
                thread::sleep(Duration::from_millis(250));
            }
        }
    })
}

#[cfg(windows)]
fn spawn_deep_worker(shared: Arc<TrayShared>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut prev_cuda_ready: Option<bool> = None;
        while !shared.shutdown.load(Ordering::Relaxed)
            && !shared.bridge.shutdown_requested.load(Ordering::Relaxed)
        {
            if is_stop_requested(&shared.cfg.install_dir) {
                shared.shutdown.store(true, Ordering::Relaxed);
                break;
            }
            if shared.cfg.auto_update {
                let chk = check_update(&shared.cur_exe, &shared.cfg.update_source);
                if chk.available {
                    if let Ok(mut s) = shared.snap.lock() {
                        s.state = TrayState::Updating;
                        s.tooltip = "sc_top_runs Deep Calc | Applying offline update...".into();
                    }
                    if let Ok((true, _)) = apply_update_atomic(
                        &shared.cur_exe,
                        &shared.cfg.update_source,
                        true,
                        shared.cfg_override.as_deref(),
                    ) {
                        shared.shutdown.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }

            if shared.bridge.trigger_research.swap(false, Ordering::Relaxed) {
                let hw_now = probe_hardware_adaptive(&shared.cfg);
                let msg = match run_daily_sota_research(
                    &shared.cfg.workspace,
                    None,
                    now_secs(),
                    shared.cfg.daily_research_enabled,
                    hw_now.on_ac_power && !hw_now.paused_low_battery,
                    true,
                ) {
                    Ok((sum, _)) => format!("SOTA {}: {} papers ({})", sum.last_topic, sum.last_papers_count, sum.last_status),
                    Err(e) => format!("SOTA error: {}", e),
                };
                if let Ok(mut s) = shared.snap.lock() {
                    s.balloon_pending = Some(("Daily SOTA Research".into(), msg));
                }
                notify_stats_refresh(&shared);
            }

            if shared.bridge.trigger_guide.swap(false, Ordering::Relaxed) {
                let _ = refresh_weekly_digest_now(&shared.cfg.workspace, None);
                let msg = match refresh_codebase_guide_now(&shared.cfg.workspace, None) {
                    Ok(g) => format!("Guide Week {}: {} Rust files ({} B)", g.week_gen, g.rs_files, g.bytes),
                    Err(e) => format!("Guide error: {}", e),
                };
                if let Ok(mut s) = shared.snap.lock() {
                    s.balloon_pending = Some(("Weekly Codebase Guide".into(), msg));
                }
                notify_stats_refresh(&shared);
            }

            if shared.bridge.trigger_evolve.swap(false, Ordering::Relaxed) {
                let hw_now = probe_hardware_adaptive(&shared.cfg);
                let pool = stackc::engine_facade::ecstatica_engine::ParallelPool::new(Some(hw_now.target_threads));
                let cands = if hw_now.ac_idle_boost { 4 } else { 2 };
                let msg = match stackc_ai::deep_facade::deep_alpha_evolve::run_alpha_evolve_step(
                    &shared.cfg.workspace,
                    &pool,
                    None,
                    cands,
                    hw_now.on_ac_power && !hw_now.paused_low_battery,
                ) {
                    Ok((_, step)) => format!("{} score={:.2} ({})", step.track_id, step.new_score, step.ai_model),
                    Err(e) => format!("AlphaEvolve error: {}", e),
                };
                if let Ok(mut s) = shared.snap.lock() {
                    s.balloon_pending = Some(("AlphaEvolve Step".into(), msg));
                }
                notify_stats_refresh(&shared);
            }

            if shared.bridge.trigger_lm4_evolve.swap(false, Ordering::Relaxed) {
                let hw_now = probe_hardware_adaptive(&shared.cfg);
                let pool = stackc::engine_facade::ecstatica_engine::ParallelPool::new(Some(hw_now.target_threads));
                let msg = match stackc_ai::deep_calc::deep_lm_facade::run_secondary_harness_step(
                    &shared.cfg.workspace,
                    shared.cfg.unified_net_enabled,
                    hw_now.on_ac_power && !hw_now.paused_low_battery,
                    &pool,
                ) {
                    Ok(h) => format!(
                        "4+4x256M Gen={} fit={:.3} merges={}/{} ({:.1}ms)",
                        h.harness_gen,
                        h.fitness,
                        h.merges_accepted_step,
                        h.merges_rejected_step,
                        h.elapsed_ms
                    ),
                    Err(e) => format!("LM4 Evolve error: {}", e),
                };
                if let Ok(mut s) = shared.snap.lock() {
                    s.balloon_pending = Some(("4+4x256M LM & Harness".into(), msg));
                }
                notify_stats_refresh(&shared);
            }

            if shared.bridge.trigger_lm4_curate.swap(false, Ordering::Relaxed) {
                let hw_now = probe_hardware_adaptive(&shared.cfg);
                let msg = match stackc_ai::deep_calc::deep_lm_facade::curate_training_corpus(
                    &shared.cfg.workspace,
                    true,
                    hw_now.on_ac_power && !hw_now.paused_low_battery,
                    None,
                    2,
                ) {
                    Ok(c) => format!(
                        "Vault {:.1}/4096 MB (+{} shards) | net={} | RWKV={}",
                        (c.vault_bytes as f64) / (1024.0 * 1024.0),
                        c.added_shards,
                        c.net_online,
                        c.rwkv_distilled
                    ),
                    Err(e) => format!("Vault Curate error: {}", e),
                };
                if let Ok(mut s) = shared.snap.lock() {
                    s.balloon_pending = Some(("4 GiB Vault Curation".into(), msg));
                }
                notify_stats_refresh(&shared);
            }

            if shared.bridge.user_paused.load(Ordering::Relaxed) {
                if let Ok(mut s) = shared.snap.lock() {
                    s.state = TrayState::Paused;
                    s.tooltip = "sc_top_runs Deep Calc | Paused (Click to open Dashboard)".into();
                }
                thread::sleep(Duration::from_millis(300));
                continue;
            }
            if let Some(reason) = stackc_ai::deep_calc::should_yield_to_work_or_build(&shared.cfg.workspace) {
                if let Some(game) = reason.strip_prefix("game:") {
                    let _ = stackc_lm::deep_rwkv7_cuda_ffi::release_registered_rwkv7_gpu_slab();
                    if let Ok(mut s) = shared.snap.lock() {
                        s.state = TrayState::YieldedOrBattery;
                        s.tooltip = format!("SC Bot | GAME-YIELD ({} — VRAM freed)", game);
                    }
                    thread::sleep(Duration::from_millis(1000));
                    continue;
                }
                stackc_ai::deep_calc::deep_lm_facade::record_work_yield(&shared.cfg.workspace);
                if let Ok(mut s) = shared.snap.lock() {
                    s.state = TrayState::YieldedOrBattery;
                    s.tooltip = if let Some(tool) = reason.strip_prefix("build:") {
                        format!("SC Bot | BUILD-YIELD ({})", tool)
                    } else if let Some(rem) = reason.strip_prefix("work_lease:") {
                        format!("SC Bot | WORK-YIELD ({})", rem)
                    } else {
                        "SC Bot | WORK-YIELD (sc_top_runs)".into()
                    };
                }
                thread::sleep(Duration::from_millis(250));
                continue;
            }

            let hw = probe_hardware_adaptive(&shared.cfg);
            if prev_cuda_ready == Some(false) && hw.gpu.cuda_ready {
                let _ = append_progress_log_entry(
                    &shared.cfg.workspace,
                    "deep_hw",
                    "GPU_CUDA_WAKE",
                    &format!(
                        "gpu={}|vram={}MB|sm={}|action=auto_gpu_cuda_tier_enabled_restart_ollama_if_needed",
                        hw.gpu.nvidia_name, hw.gpu.nvidia_vram_total_mb, hw.gpu.nvidia_sm
                    ),
                );
                if let Ok(mut s) = shared.snap.lock() {
                    s.balloon_pending = Some((
                        "NVIDIA RTX CUDA Online!".into(),
                        format!(
                            "{} ({} MB) active. AI router upgraded to CUDA tier (restart Ollama if started offline).",
                            hw.gpu.nvidia_name, hw.gpu.nvidia_vram_total_mb
                        ),
                    ));
                }
            }
            prev_cuda_ready = Some(hw.gpu.cuda_ready);
            let _ = apply_process_priority(hw.priority_class);
            if hw.paused_low_battery && !shared.bridge.trigger_now.load(Ordering::Relaxed) {
                if let Ok(mut s) = shared.snap.lock() {
                    s.state = TrayState::YieldedOrBattery;
                    s.tooltip = format!(
                        "sc_top_runs Deep Calc | Paused (Battery {}%)",
                        hw.battery_pct
                    );
                }
                thread::sleep(Duration::from_millis(2000));
                continue;
            }

            shared.bridge.trigger_now.store(false, Ordering::Relaxed);
            if let Ok(mut s) = shared.snap.lock() {
                s.state = if hw.ac_idle_boost {
                    TrayState::TurboIdle
                } else {
                    TrayState::Active
                };
                s.tooltip = format!(
                    "sc_top_runs Deep Calc | {} ({}T, {}%)",
                    if hw.ac_idle_boost { "AC+IDLE TURBO" } else if hw.on_ac_power { "AC Active" } else { "BAT Active" },
                    hw.target_threads,
                    hw.duty_cycle_pct
                );
            }

            let cool_ms = match run_deep_cycle(&shared.cfg, true) {
                Ok(rep) => {
                    let gr_sum = read_good_results_summary(&shared.cfg.workspace);
                    let bug_sum = read_bug_hunt_summary(&shared.cfg.workspace);
                    let now_ts = now_epoch_secs();
                    let last_b = shared.last_good_balloon_ts.load(Ordering::Relaxed);
                    let show_balloon = rep.new_good_result.is_some()
                        && (last_b == 0 || now_ts.saturating_sub(last_b) >= 1200);
                    if show_balloon {
                        shared.last_good_balloon_ts.store(now_ts, Ordering::Relaxed);
                    }
                    if let Ok(mut s) = shared.snap.lock() {
                        s.state = if rep.yielded {
                            TrayState::YieldedOrBattery
                        } else if rep.hw.ac_idle_boost {
                            TrayState::TurboIdle
                        } else {
                            TrayState::Idle
                        };
                        let camp_short = if rep.campaign_summary.contains("day=") {
                            let d = rep.campaign_summary.split('|').find(|p| p.starts_with("day=")).unwrap_or("day=1/4").trim_start_matches("day=");
                            let pct = rep.campaign_summary.split('|').find(|p| p.starts_with("pct=")).unwrap_or("pct=0.0%").trim_start_matches("pct=");
                            format!("D{} {}", d, pct)
                        } else {
                            "4D".into()
                        };
                        let pwr_tag = if rep.hw.ac_idle_boost {
                            "TURBO"
                        } else if rep.hw.on_ac_power {
                            "AC"
                        } else {
                            "BAT"
                        };
                        let gpu_tag = if rep.hw.gpu.cuda_ready { "RTX:CUDA" } else { "CPU" };
                        let arch_sum = stackc_ai::deep_facade::deep_arch_audit::read_arch_audit_summary(&shared.cfg.workspace);
                        let tip: String = format!(
                            "SC Bot | BREW {} {} | C{} | {} | H{} B{} | G={}",
                            pwr_tag,
                            gpu_tag,
                            rep.cycle_id,
                            camp_short,
                            arch_sum.arch_health,
                            bug_sum.open_critical + bug_sum.open_high,
                            gr_sum.new_count
                        )
                        .chars()
                        .take(120)
                        .collect();
                        s.tooltip = tip;
                        if show_balloon {
                            if let Some(msg) = rep.new_good_result.clone() {
                                s.balloon_pending = Some(("New Good Result Found!".into(), msg));
                            }
                        }
                    }
                    notify_stats_refresh(&shared);
                    let d = rep.hw.duty_cycle_pct.clamp(25, 92) as f64;
                    let raw_cool = (rep.elapsed_ms * (100.0 - d) / d) as u64;
                    if rep.hw.ac_idle_boost {
                        raw_cool.clamp(400, 2500)
                    } else {
                        raw_cool.clamp(1500, 12000)
                    }
                }
                Err(_) => 5000,
            };

            let steps = (cool_ms / 250).max(1);
            for _ in 0..steps {
                if shared.shutdown.load(Ordering::Relaxed)
                    || shared.bridge.shutdown_requested.load(Ordering::Relaxed)
                    || shared.bridge.trigger_now.load(Ordering::Relaxed)
                    || shared.bridge.trigger_research.load(Ordering::Relaxed)
                    || shared.bridge.trigger_guide.load(Ordering::Relaxed)
                    || shared.bridge.trigger_evolve.load(Ordering::Relaxed)
                    || shared.bridge.trigger_lm4_evolve.load(Ordering::Relaxed)
                    || shared.bridge.trigger_lm4_curate.load(Ordering::Relaxed)
                    || shared.bridge.user_paused.load(Ordering::Relaxed)
                    || is_stop_requested(&shared.cfg.install_dir)
                    || stackc_ai::deep_calc::should_yield_to_work_or_build(&shared.cfg.workspace).is_some()
                {
                    break;
                }
                thread::sleep(Duration::from_millis(250));
            }
        }
    })
}

/// Starts the single-instance daemon with a live Win32 System Tray icon and background worker.
#[cfg(windows)]
fn run_deep_calc_tray_daemon_impl(
    cfg: DeepCalcConfig,
    cur_exe: PathBuf,
    cfg_override: Option<PathBuf>,
    post_update: bool,
) -> i32 {
    if post_update {
        thread::sleep(Duration::from_millis(300));
    }
    cleanup_prev_exe(&cur_exe);
    let mut inst_guard = DaemonSingleInstance::try_acquire();
    if inst_guard.is_none() && post_update {
        for _ in 0..14 {
            thread::sleep(Duration::from_millis(200));
            inst_guard = DaemonSingleInstance::try_acquire();
            if inst_guard.is_some() {
                break;
            }
        }
    }
    let _inst = match inst_guard {
        Some(g) => g,
        None => {
            if !post_update {
                if signal_running_daemon_open_stats() {
                    return 0;
                }
                return run_standalone_stats_dashboard(cfg);
            }
            return 0;
        }
    };
    clear_stop_signal(&cfg.install_dir);
    if cur_exe.starts_with(&cfg.install_dir) {
        let _ = ensure_windows_autostart(&cur_exe);
    }
    let saved_ckpt = load_checkpoint(&cfg.workspace);

    let sae_cfg_init = stackc::sae_updater::load_config(None);
    let _ = stackc::sae_updater::request_daemon_stop(&sae_cfg_init.install_dir);

    let icons = [
        win_tray::create_hicon_from_rgba(&generate_orb_rgba(TrayState::Active)),
        win_tray::create_hicon_from_rgba(&generate_orb_rgba(TrayState::Idle)),
        win_tray::create_hicon_from_rgba(&generate_orb_rgba(TrayState::YieldedOrBattery)),
        win_tray::create_hicon_from_rgba(&generate_orb_rgba(TrayState::Paused)),
        win_tray::create_hicon_from_rgba(&generate_orb_rgba(TrayState::Updating)),
        win_tray::create_hicon_from_rgba(&generate_orb_rgba(TrayState::TurboIdle)),
    ];

    let bridge = DeepCalcUiBridge {
        user_paused: Arc::new(AtomicBool::new(saved_ckpt.saved_user_paused)),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        trigger_now: Arc::new(AtomicBool::new(false)),
        trigger_research: Arc::new(AtomicBool::new(false)),
        trigger_guide: Arc::new(AtomicBool::new(false)),
        trigger_evolve: Arc::new(AtomicBool::new(false)),
        trigger_lm4_evolve: Arc::new(AtomicBool::new(false)),
        trigger_lm4_curate: Arc::new(AtomicBool::new(false)),
        state_code: Arc::new(AtomicU64::new(if saved_ckpt.saved_user_paused { 3 } else { 1 })),
        tooltip_text: Arc::new(Mutex::new("SC Bot | Initializing...".into())),
        sae_paused: Arc::new(AtomicBool::new(false)),
        sae_sync_now: Arc::new(AtomicBool::new(true)),
        sae_status_line: Arc::new(Mutex::new("SAE Auto-Updater Syncing...".into())),
    };

    unsafe {
        let show_stats_msg = win_tray::RegisterWindowMessageW(win_tray::to_wide(SHOW_STATS_MSG_NAME).as_ptr());
        let refresh_stats_msg = win_tray::RegisterWindowMessageW(win_tray::to_wide(REFRESH_STATS_MSG_NAME).as_ptr());

        let shared = Arc::new(TrayShared {
            cfg: cfg.clone(),
            cur_exe,
            cfg_override,
            bridge,
            shutdown: AtomicBool::new(false),
            last_good_balloon_ts: AtomicU64::new(0),
            last_left_open_ms: AtomicU64::new(0),
            tray_hwnd: AtomicU64::new(0),
            refresh_stats_msg,
            snap: Mutex::new(TraySnapshot {
                state: if saved_ckpt.saved_user_paused { TrayState::Paused } else { TrayState::Idle },
                tooltip: "SC Bot Deep Calc | Left-click: Menu (Open / Pause / Turn Off)".into(),
                balloon_pending: None,
            }),
        });

        let hwnd = stackc::win_tray_common::create_tray_host_window(
            "ScTopRunsDeepCalcTrayClass",
            "SC Bot (sc_top_runs Deep Calc + SAE)",
            icons[TrayState::Active as usize],
            tray_wnd_proc,
        );
        if hwnd.is_null() {
            for ic in icons {
                if !ic.is_null() {
                    win_tray::DestroyIcon(ic);
                }
            }
            return 1;
        }
        shared.tray_hwnd.store(hwnd as u64, Ordering::Relaxed);

        let tb_msg_name = win_tray::to_wide("TaskbarCreated");
        let tb_msg = win_tray::RegisterWindowMessageW(tb_msg_name.as_ptr());

        let rt = TrayRuntime {
            shared: Arc::clone(&shared),
            icons: icons.map(|h| h as usize),
            taskbar_created_msg: tb_msg,
            show_stats_msg,
            refresh_stats_msg,
            last_state: None,
            last_tip: String::new(),
            icon_added: false,
        };
        if let Ok(mut g) = TRAY_RT.get_or_init(|| Mutex::new(None)).lock() {
            *g = Some(rt);
        }

        let nid = build_nid(
            hwnd,
            win_tray::NIF_MESSAGE | win_tray::NIF_ICON | win_tray::NIF_TIP,
            icons[if saved_ckpt.saved_user_paused { TrayState::Paused } else { TrayState::Idle } as usize],
            "SC Bot Deep Calc | Left-click: Menu (Open / Pause / Turn Off)",
        );
        let added = win_tray::Shell_NotifyIconW(win_tray::NIM_ADD, &nid) != 0;
        if let Ok(mut g) = TRAY_RT.get_or_init(|| Mutex::new(None)).lock() {
            if let Some(ref mut rt_ref) = *g {
                rt_ref.icon_added = added;
            }
        }
        update_deep_calc_tray_state(&cfg.install_dir, added, hwnd, TrayState::Idle);

        win_tray::SetTimer(hwnd, 1, 500, std::ptr::null());
        let worker = spawn_deep_worker(Arc::clone(&shared));
        let sae_worker = spawn_sae_sync_worker(Arc::clone(&shared));

        stackc::win_tray_common::run_tray_message_pump();

        shared.shutdown.store(true, Ordering::Relaxed);
        mark_clean_shutdown(
            &cfg.workspace,
            shared.bridge.user_paused.load(Ordering::Relaxed),
            now_secs(),
        );
        destroy_stats_window();
        let nid_del = build_nid(hwnd, 0, std::ptr::null_mut(), "");
        win_tray::Shell_NotifyIconW(win_tray::NIM_DELETE, &nid_del);
        update_deep_calc_tray_state(&cfg.install_dir, false, hwnd, TrayState::Paused);
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while (!worker.is_finished() || !sae_worker.is_finished())
            && std::time::Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(50));
        }
        if worker.is_finished() {
            let _ = worker.join();
        }
        if sae_worker.is_finished() {
            let _ = sae_worker.join();
        }
        if let Some(mu) = TRAY_RT.get() {
            if let Ok(mut g) = mu.lock() {
                *g = None;
            }
        }
        stackc::win_tray_common::destroy_tray_icons(&icons);
    }
    clear_stop_signal(&cfg.install_dir);
    0
}

pub fn run_tray_daemon(
    cfg: DeepCalcConfig,
    cur_exe: PathBuf,
    cfg_override: Option<PathBuf>,
    post_update: bool,
) -> i32 {
    #[cfg(windows)]
    {
        run_deep_calc_tray_daemon_impl(cfg, cur_exe, cfg_override, post_update)
    }
    #[cfg(not(windows))]
    {
        let _ = (cfg, cur_exe, cfg_override, post_update);
        0
    }
}

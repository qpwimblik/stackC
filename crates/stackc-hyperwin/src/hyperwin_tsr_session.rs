//! Wukong TSR-Ultra 3.0 session preparation, Standby-safe `.ushaderprecache` pre-warm,
//! NVAPI unlimited shader cache enforcement, and ChromaSAT P/E-core audit.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 6` (`hyperwin_aaa_opt`, `hyperwin_aaa_render`, `hyperwin_core`,
//! `hyperwin_fs_mem_opt`, `hyperwin_tsr_ultra`, `hyperwin_universal_opt`).

use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use crate::hyperwin_aaa_opt::{audit_and_pin_aaa_game_threads, audit_and_prewarm_pso_caches};
use crate::hyperwin_aaa_render::{apply_nvapi_shader_cache_unlimited, solve_hybrid_core_coloring};
use crate::hyperwin_core::{yield_background_ai_vram, ABOVE_NORMAL_PRIORITY_CLASS};
use crate::hyperwin_fs_mem_opt::audit_ntfs_and_memory;
use crate::hyperwin_render_stats::probe_deep_gpu_telemetry;
pub use crate::hyperwin_shader_load_opt::{
    apply_loading_phase_cpu_policy, detect_loading_vs_gameplay_phase,
    handle_shader_load_cli_flags, sample_process_io_read_bytes, LoadPhase,
};
use crate::hyperwin_tsr_ultra::guard_wukong_tsr_config_if_drifted;
use crate::hyperwin_universal_opt::trim_idle_background_working_sets;

#[derive(Clone, Debug, Default)]
pub struct WukongTsrSessionPrepReport {
    pub files_present: bool,
    pub drifted: bool,
    pub repaired: bool,
    pub drift_reasons: Vec<String>,
    pub ai_yield_note: String,
    pub working_set_trim_note: String,
    pub shader_cache_unlimited_ok: bool,
    pub shader_cache_note: String,
    pub wukong_precache_mb: f32,
    pub wukong_prewarm_ms: f64,
    pub pso_total_mb: f32,
    pub pso_files: usize,
    pub p_core_mask: u64,
    pub e_core_mask: u64,
    pub core_conflicts: usize,
    pub ram_avail_mb: u64,
    pub ram_total_mb: u64,
    pub pagefile_mb: u64,
    pub reclaimable_pagefile_mb: u64,
    pub c_free_gb: f32,
    pub slc_cliff_risk: bool,
    pub wukong_pid: Option<u32>,
    pub wukong_pinned_threads: usize,
    pub wukong_prio_boosted: bool,
}

/// Locates a running *Black Myth: Wukong* (`b1-Win64-Shipping.exe`) PID via standard Win32 Toolhelp.
pub fn find_wukong_pid() -> Option<u32> {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        #[repr(C)]
        struct ProcEntryW {
            dw_size: u32,
            cnt_usage: u32,
            th32_process_id: u32,
            th32_default_heap_id: usize,
            th32_module_id: u32,
            cnt_threads: u32,
            th32_parent_process_id: u32,
            pc_pri_class_base: i32,
            dw_flags: u32,
            sz_exe_file: [u16; 260],
        }
        type FnSnap = unsafe extern "system" fn(u32, u32) -> *mut c_void;
        type FnWalk = unsafe extern "system" fn(*mut c_void, *mut ProcEntryW) -> i32;
        type FnClose = unsafe extern "system" fn(*mut c_void) -> i32;
        static SYMS: OnceLock<Option<(FnSnap, FnWalk, FnWalk, FnClose)>> = OnceLock::new();
        // SAFETY: Resolves and caches documented `kernel32.dll` Toolhelp exports once.
        unsafe {
            let &(p_snap, p_first, p_next, p_close) = SYMS
                .get_or_init(|| {
                    let h_k32 = stackc::ide_win32::GetModuleHandleW(
                        stackc::ide_win32::to_wide("kernel32.dll").as_ptr(),
                    );
                    if h_k32.is_null() {
                        return None;
                    }
                    Some((
                        win32_sym::<FnSnap>(h_k32, c"CreateToolhelp32Snapshot".to_bytes_with_nul())?,
                        win32_sym::<FnWalk>(h_k32, c"Process32FirstW".to_bytes_with_nul())?,
                        win32_sym::<FnWalk>(h_k32, c"Process32NextW".to_bytes_with_nul())?,
                        win32_sym::<FnClose>(h_k32, c"CloseHandle".to_bytes_with_nul())?,
                    ))
                })
                .as_ref()?;
            let snap = p_snap(0x0000_0002, 0);
            if snap.is_null() || (snap as isize) == -1 {
                return None;
            }
            let mut pe: ProcEntryW = std::mem::zeroed();
            pe.dw_size = std::mem::size_of::<ProcEntryW>() as u32;
            let mut found = None;
            let mut ok = p_first(snap, &mut pe);
            while ok != 0 {
                let end = pe.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(260);
                let name = String::from_utf16_lossy(&pe.sz_exe_file[..end]);
                if name.eq_ignore_ascii_case("b1-Win64-Shipping.exe") {
                    found = Some(pe.th32_process_id);
                    break;
                }
                ok = p_next(snap, &mut pe);
            }
            let _ = p_close(snap);
            found
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
unsafe fn win32_sym<T: Copy>(h_mod: *mut std::ffi::c_void, name_nul: &[u8]) -> Option<T> {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
    }
    let p = GetProcAddress(h_mod as isize, name_nul.as_ptr());
    if p.is_null() || std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
        return None;
    }
    // SAFETY: Verified non-null pointer-sized symbol from loaded `kernel32.dll`.
    Some(std::mem::transmute_copy(&p))
}

/// Anti-cheat-safe P-core pinning (top 4 heavy threads) + `ABOVE_NORMAL` priority for Wukong.
pub fn boost_and_pin_wukong_if_running(p_core_mask: u64) -> (Option<u32>, usize, bool) {
    let Some(pid) = find_wukong_pid() else {
        return (None, 0, false);
    };
    let pin = audit_and_pin_aaa_game_threads(Some(pid), p_core_mask as usize, false);
    #[cfg(windows)]
    let prio_ok = {
        use std::ffi::c_void;
        type FnOpen = unsafe extern "system" fn(u32, i32, u32) -> *mut c_void;
        type FnPrio = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        type FnClose = unsafe extern "system" fn(*mut c_void) -> i32;
        // SAFETY: Standard `PROCESS_SET_INFORMATION` priority elevation with strict `CloseHandle`.
        unsafe {
            let h_k32 = stackc::ide_win32::GetModuleHandleW(stackc::ide_win32::to_wide("kernel32.dll").as_ptr());
            if h_k32.is_null() {
                false
            } else if let (Some(p_open), Some(p_prio), Some(p_close)) = (
                win32_sym::<FnOpen>(h_k32, b"OpenProcess\0"),
                win32_sym::<FnPrio>(h_k32, b"SetPriorityClass\0"),
                win32_sym::<FnClose>(h_k32, b"CloseHandle\0"),
            ) {
                let h = p_open(0x0200, 0, pid);
                if h.is_null() || (h as isize) == -1 {
                    false
                } else {
                    let ok = p_prio(h, ABOVE_NORMAL_PRIORITY_CLASS) != 0;
                    let _ = p_close(h);
                    ok
                }
            } else {
                false
            }
        }
    };
    #[cfg(not(windows))]
    let prio_ok = false;
    (Some(pid), pin.pinned_top_pcores, prio_ok)
}

/// Convenience helper probing live hybrid topology P-core mask before pinning Wukong.
pub fn boost_and_pin_wukong_auto() -> (Option<u32>, usize, bool) {
    let cores = solve_hybrid_core_coloring();
    boost_and_pin_wukong_if_running(cores.p_core_mask)
}

/// 2-phase loading-aware governor: unlocks all logical cores (`p|e`, EcoQoS OFF) during
/// loading/shader bursts and restores `ChromaSAT` P-core isolation during active gameplay.
pub fn boost_and_pin_wukong_phase_aware(
    prev_io_bytes: &mut Option<u64>,
    dt_secs: f32,
) -> (Option<u32>, LoadPhase, usize, bool) {
    let Some(pid) = find_wukong_pid() else {
        *prev_io_bytes = None;
        return (None, LoadPhase::Transition, 0, false);
    };
    let cur_io = sample_process_io_read_bytes(pid);
    let io_mb_s = match (cur_io, *prev_io_bytes) {
        (Some(now), Some(prev)) if dt_secs > 0.05 => {
            now.saturating_sub(prev) as f32 / (1024.0 * 1024.0) / dt_secs
        }
        _ => 0.0,
    };
    *prev_io_bytes = cur_io;
    let cores = solve_hybrid_core_coloring();
    let gpu_util = probe_deep_gpu_telemetry().gpu_util_pct;
    let decision = detect_loading_vs_gameplay_phase(gpu_util, io_mb_s, cores.p_core_mask, cores.e_core_mask);
    let (aff_ok, _qos_ok) = apply_loading_phase_cpu_policy(pid, &decision);
    let pinned = if decision.phase == LoadPhase::ActiveGameplay {
        audit_and_pin_aaa_game_threads(Some(pid), cores.p_core_mask as usize, false).pinned_top_pcores
    } else {
        0
    };
    (Some(pid), decision.phase, pinned, aff_ok)
}

/// Parallel `QD=6` Win32 `PrefetchVirtualMemory` pre-warmer for `%LOCALAPPDATA%\b1\Saved\*.ushaderprecache`
/// and `*.upipelinecache` (up to 768 MB) with symlink safety.
pub fn prewarm_wukong_shader_precache_standby() -> (f32, f64) {
    let local_app = match std::env::var_os("LOCALAPPDATA") {
        Some(v) => PathBuf::from(v),
        None => return (0.0, 0.0),
    };
    let saved_dir = local_app.join("b1").join("Saved");
    let entries = match fs::read_dir(&saved_dir) {
        Ok(e) => e,
        Err(_) => return (0.0, 0.0),
    };
    let max_bytes: u64 = 768 * 1024 * 1024;
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    let mut planned = 0u64;
    for entry in entries.flatten() {
        if planned >= max_bytes {
            break;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() || !ft.is_file() {
            continue;
        }
        let path = entry.path();
        let is_cache = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|ext| {
                ext.eq_ignore_ascii_case("ushaderprecache")
                    || ext.eq_ignore_ascii_case("upipelinecache")
            })
            .unwrap_or(false);
        if !is_cache {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            let take = meta.len().min(max_bytes - planned);
            if take > 0 {
                planned = planned.saturating_add(take);
                files.push((path, take));
            }
        }
    }
    let t0 = Instant::now();
    let total_read = std::sync::atomic::AtomicU64::new(0);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let workers = 6usize.min(files.len().max(1));
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= files.len() {
                    break;
                }
                let (ref path, cap) = files[i];
                #[cfg(windows)]
                if let Some((b, _hit)) = stackc::deep_hw::prefetch_file_standby_win32(path, cap) {
                    total_read.fetch_add(b, std::sync::atomic::Ordering::Relaxed);
                }
                #[cfg(not(windows))]
                if let Ok(buf) = fs::read(path) {
                    total_read.fetch_add((buf.len() as u64).min(cap), std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let mb = total_read.load(std::sync::atomic::Ordering::Relaxed) as f32 / (1024.0 * 1024.0);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (mb, ms)
}

/// Executes full one-click TSR-Ultra 3.0 pre-launch session hygiene, shader pre-warm, and audit.
pub fn prepare_wukong_tsr_session(scale_pct: u32, base_fps_cap: u32) -> WukongTsrSessionPrepReport {
    let (drift, repaired) = guard_wukong_tsr_config_if_drifted(scale_pct, base_fps_cap);
    let ai_yield_note = yield_background_ai_vram();
    let working_set_trim_note = trim_idle_background_working_sets();
    let (wukong_precache_mb, wukong_prewarm_ms) = prewarm_wukong_shader_precache_standby();
    let pso = audit_and_prewarm_pso_caches(true);
    let (shader_cache_unlimited_ok, shader_cache_note) = apply_nvapi_shader_cache_unlimited();
    let cores = solve_hybrid_core_coloring();
    let (wukong_pid, wukong_pinned_threads, wukong_prio_boosted) =
        boost_and_pin_wukong_if_running(cores.p_core_mask);
    let fs_mem = audit_ntfs_and_memory();

    WukongTsrSessionPrepReport {
        files_present: drift.files_present,
        drifted: drift.drifted,
        repaired,
        drift_reasons: drift.reasons,
        ai_yield_note,
        working_set_trim_note,
        shader_cache_unlimited_ok,
        shader_cache_note,
        wukong_precache_mb,
        wukong_prewarm_ms,
        pso_total_mb: pso.total_mb,
        pso_files: pso.files_scanned,
        p_core_mask: cores.p_core_mask,
        e_core_mask: cores.e_core_mask,
        core_conflicts: cores.conflicts,
        ram_avail_mb: fs_mem.ram_avail_mb,
        ram_total_mb: fs_mem.ram_total_mb,
        pagefile_mb: fs_mem.pagefile_disk_mb,
        reclaimable_pagefile_mb: fs_mem.reclaimable_pagefile_mb,
        c_free_gb: fs_mem.c_free_gb,
        slc_cliff_risk: fs_mem.slc_cliff_risk,
        wukong_pid,
        wukong_pinned_threads,
        wukong_prio_boosted,
    }
}

pub fn format_wukong_tsr_session_cli(r: &WukongTsrSessionPrepReport) -> String {
    let reasons = if r.drift_reasons.is_empty() {
        "none".to_string()
    } else {
        r.drift_reasons.join(",")
    };
    format!(
        "WUKONG_TSR_SESSION|files={}|drifted={}|repaired={}|reasons={}|yield={}|trim={}\n\
         WUKONG_TSR_CACHE|precache_mb={:.1}|prewarm_ms={:.1}|pso_files={}|pso_mb={:.1}|unlimited_ok={}|nv_note={}\n\
         WUKONG_TSR_MEM_CPU|ram={}/{}MB|pagefile_mb={}|reclaim_pf_mb={}|c_free_gb={:.2}|slc_risk={}|p_mask=0x{:x}|e_mask=0x{:x}|core_conf={}|wukong_pid={:?}|pinned_thr={}|prio_ok={}",
        r.files_present,
        r.drifted,
        r.repaired,
        reasons,
        r.ai_yield_note.replace('\n', " "),
        r.working_set_trim_note.replace('\n', " "),
        r.wukong_precache_mb,
        r.wukong_prewarm_ms,
        r.pso_files,
        r.pso_total_mb,
        r.shader_cache_unlimited_ok,
        r.shader_cache_note,
        r.ram_avail_mb,
        r.ram_total_mb,
        r.pagefile_mb,
        r.reclaimable_pagefile_mb,
        r.c_free_gb,
        r.slc_cliff_risk,
        r.p_core_mask,
        r.e_core_mask,
        r.core_conflicts,
        r.wukong_pid,
        r.wukong_pinned_threads,
        r.wukong_prio_boosted,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsr_session_format_smoke_check() {
        let rep = WukongTsrSessionPrepReport {
            files_present: true,
            drifted: false,
            repaired: false,
            wukong_precache_mb: 617.0,
            wukong_prewarm_ms: 120.5,
            p_core_mask: 0x00FF,
            e_core_mask: 0x0F00,
            ..Default::default()
        };
        let s = format_wukong_tsr_session_cli(&rep);
        assert!(s.contains("WUKONG_TSR_SESSION|files=true|drifted=false"));
        assert!(s.contains("precache_mb=617.0"));
        assert!(s.contains("p_mask=0xff|e_mask=0xf00"));
        let _ = find_wukong_pid();
        let (_pid, _thr, _prio) = boost_and_pin_wukong_if_running(0x00FF);
    }
}

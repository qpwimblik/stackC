//! WukongBoost v3.4.0 — 2-Stage Non-Contending `PrefetchVirtualMemory` Pre-Warmer (Live RAM
//! Budget + Storage-QD Scaling + I/O Burst Yield), 2-Phase Loading-Burst vs Gameplay Governor
//! (Windows CPU Sets, AMD 3D V-Cache CCD, >64-Thread Guard, On-Demand RAII 1 ms Timer, EcoQoS),
//! Gameplay-Filtered Foreground-Gated DWM Cadence + PDH GPU 3D% + Render/Physics Bottleneck Hints,
//! Graceful `--stop-gui` Helper, Multi-Storefront Launcher & Bounded Storage/Defender Tools.
//!
//! Zero external crates, zero `LoadLibrary` leaks, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 6`: `crate::deep_entropy_stream`, `crate::deep_hw`, `crate::deep_io`,
//! `crate::ue5_boost_stoch`, `crate::wukong_boost_core`, `crate::wukong_boost_data`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub use crate::deep_hw::enable_per_monitor_dpi_v2;
use crate::deep_hw::prefetch_file_standby_win32;
use crate::deep_io::write_atomic_str;
use crate::wukong_boost_core::{
    prefetch_files_standby_batched_win32, query_live_vram_pressure, sample_memory_stats,
    save_wb_session_calib, solve_wukong_boost_plan_opts, WbSessionCalib, WbSolveOpts,
    WukongBoostMode, WukongBoostPlan, WukongHostAudit, WUKONG_BOOST_VERSION,
};
pub use crate::wukong_boost_data::{
    backup_wukong_saves_pzr1, default_wukong_saves_dir, export_wb_sys_hygiene_script,
    export_wb_wof_compression_script, resolve_wukong_saves_dir, restore_wukong_saves_pzr1,
    run_wb_data_preflight, scan_wb_storage_entropy, WbDataPreflightReport,
};

#[derive(Clone, Debug, Default)]
pub struct WukongPrewarmReport {
    pub files_found: usize,
    pub files_warmed: usize,
    pub budget_mb: u64,
    pub warmed_mb: f64,
    pub prefetch_api_hits: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WukongPhase {
    NotRunning,
    LoadingBurst,
    Gameplay,
}

impl WukongPhase {
    pub fn label(self) -> &'static str {
        match self {
            WukongPhase::NotRunning => "not_running",
            WukongPhase::LoadingBurst => "loading_burst",
            WukongPhase::Gameplay => "gameplay",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct WukongStorageAudit {
    pub files_scanned: usize,
    pub saved_total_mb: f64,
    pub pso_cache_mb: f64,
    pub logs_and_crashes_mb: f64,
    pub est_compressible_mb: f64,
    pub pak_files_protected: usize,
}

/// Computes RAM-safe Standby pre-warm budget (caps strictly on 8 GB and low-RAM systems).
pub fn recommended_prewarm_budget_mb(ram_mb: u64, override_mb: Option<u64>) -> u64 {
    if let Some(m) = override_mb { return m.clamp(64, 4_096); }
    if ram_mb <= 8_500 { 384 }
    else if ram_mb <= 16_500 { 1_024 }
    else { (ram_mb / 6).clamp(1_024, 2_048) }
}

/// Live-RAM-aware Standby pre-warm budget (caps to `<= 25%` of available physical RAM).
pub fn recommended_wb_prewarm_budget_mb_live(ram_mb: u64, avail_ram_mb: u64, override_mb: Option<u64>) -> u64 {
    if let Some(m) = override_mb { return m.clamp(64, 4_096); }
    let base = recommended_prewarm_budget_mb(ram_mb, None);
    if avail_ram_mb >= 512 {
        base.min((avail_ram_mb / 4).max(64))
    } else {
        base.min(128)
    }
}

/// Parses PID from a Windows PDH GPU Engine counter name (`pid_1234_luid_0x0_...`).
pub fn parse_wb_pdh_gpu_engine_pid(name: &str) -> Option<u32> {
    let idx = name.find("pid_")?;
    let rest = &name[idx + 4..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() { None } else { digits.parse::<u32>().ok() }
}

/// Computes the Gameplay affinity mask honoring AMD 3D V-Cache CCDs and >64-thread groups.
pub fn select_wb_gameplay_affinity(
    is_hybrid: bool,
    p_core_mask: u64,
    has_asym_l3: bool,
    vcache_mask: u64,
    processor_groups: u16,
    logical_cpus: usize,
) -> Option<usize> {
    if processor_groups > 1 {
        return None; // Multi-group >64-thread workstation: skip 64-bit affinity mask
    }
    if has_asym_l3 && vcache_mask != 0 {
        return Some(vcache_mask as usize);
    }
    if is_hybrid && p_core_mask != 0 && p_core_mask.count_ones() >= 8 {
        return Some(p_core_mask as usize);
    }
    let all = if logical_cpus >= 64 { usize::MAX } else { (1usize << logical_cpus.max(1)) - 1 };
    Some(all)
}

fn collect_wb_cache_files_safe(root: &Path, out: &mut Vec<(PathBuf, u64)>, depth: usize, max_files: usize) {
    if depth == 0 || out.len() >= max_files { return; }
    let Ok(rd) = fs::read_dir(root) else { return };
    for ent in rd.flatten() {
        if out.len() >= max_files { break; }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        if ft.is_dir() { collect_wb_cache_files_safe(&p, out, depth - 1, max_files); continue; }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "upipelinecache" | "utoc" | "bin" | "cache" | "ushaderprecache" | "nvph" | "toc" | "val") {
            if let Ok(md) = ent.metadata() {
                if md.len() >= 4_096 { out.push((p, md.len())); }
            }
        }
    }
}

fn is_wb_priority_shader_cache(p: &Path) -> bool {
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    matches!(ext.as_str(), "upipelinecache" | "ushaderprecache" | "nvph" | "cache" | "bin" | "val")
}

/// Deduplicates candidate paths case-insensitively and sorts shader/PSO caches ahead of pak indices.
fn rank_and_dedup_wb_prewarm_files(files: Vec<(PathBuf, u64)>) -> Vec<(PathBuf, u64)> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(PathBuf, u64)> = Vec::with_capacity(files.len());
    for (p, sz) in files {
        let key = p.to_string_lossy().to_ascii_lowercase();
        if seen.insert(key) {
            out.push((p, sz));
        }
    }
    out.sort_by(|a, b| {
        let pa = is_wb_priority_shader_cache(&a.0);
        let pb = is_wb_priority_shader_cache(&b.0);
        pb.cmp(&pa).then_with(|| b.1.cmp(&a.1))
    });
    let prio_len = out.iter().take_while(|(p, _)| is_wb_priority_shader_cache(p)).count();
    if out.len().saturating_sub(prio_len) > 1 {
        let mut pw_rng = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_prewarm_ares");
        // Strictly preserve shader-cache-first invariant; A-Res diversify only non-critical tail.
        crate::ue5_boost_stoch::PrewarmPriorityBandit::boost_same_tier_order(
            &mut out[prio_len..],
            |(_, sz)| ((*sz as f64) / (1024.0 * 1024.0)).clamp(0.1, 32.0),
            &mut pw_rng,
        );
    }
    out
}

/// Fast blocking Stage-1 critical-path pre-warm (`<= 128 MiB`: `b1-Win64-Shipping.exe`,
/// `global.utoc`, top 16 `.utoc` headers, `.upipelinecache`).
pub fn prewarm_wukong_stage1_critical(audit: &WukongHostAudit) -> WukongPrewarmReport {
    let t0 = Instant::now();
    const STAGE1_CAP: u64 = 128 * 1024 * 1024;
    let mut queued: Vec<(PathBuf, u64)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut planned = 0u64;
    let mut push = |p: PathBuf, sz: u64, cap: u64| {
        if planned >= STAGE1_CAP { return; }
        let k = p.to_string_lossy().to_ascii_lowercase();
        if !seen.insert(k) { return; }
        let take = sz.min(cap).min(STAGE1_CAP - planned);
        if take > 0 { queued.push((p, take)); planned += take; }
    };
    if let Some(exe) = &audit.game_exe {
        if let Ok(m) = exe.metadata() { push(exe.clone(), m.len(), 48 * 1024 * 1024); }
    }
    if let Some(paks) = &audit.paks_dir {
        let mut utocs: Vec<(PathBuf, u64)> = Vec::new();
        if let Ok(rd) = fs::read_dir(paks) {
            for ent in rd.flatten().take(256) {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("utoc")) {
                    if let Ok(m) = ent.metadata() { if m.is_file() { utocs.push((p, m.len())); } }
                }
            }
        }
        utocs.sort_by_key(|(p, sz)| {
            let is_g = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case("global.utoc"));
            (!is_g, std::cmp::Reverse(*sz), p.clone())
        });
        for (p, sz) in utocs.into_iter().take(16) { push(p, sz, 4 * 1024 * 1024); }
    }
    if let Some(saved) = wb_saved_dir_from_config(&audit.config_dir) {
        if let Ok(rd) = fs::read_dir(saved) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("upipelinecache")) {
                    if let Ok(m) = ent.metadata() { if m.is_file() { push(p, m.len(), 32 * 1024 * 1024); } }
                }
            }
        }
    }
    let files_found = queued.len();
    let (wb, fw, ah) = prefetch_files_standby_batched_win32(&queued);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let warmed_mb = wb as f64 / (1024.0 * 1024.0);
    WukongPrewarmReport {
        files_found, files_warmed: fw, budget_mb: 128, warmed_mb, prefetch_api_hits: ah,
        elapsed_ms, throughput_mb_s: if elapsed_ms > 0.1 { warmed_mb / (elapsed_ms / 1000.0) } else { 0.0 },
    }
}

fn wb_saved_dir_from_config(cfg: &Path) -> Option<&Path> {
    let parent = cfg.parent()?;
    let saved = parent.parent()?;
    let p_ok = parent.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case("Config"));
    let s_ok = saved.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case("Saved"));
    if p_ok && s_ok { Some(saved) } else { None }
}

fn is_wukong_io_bursting() -> bool {
    #[cfg(windows)]
    {
        use std::sync::atomic::AtomicBool;
        static LAST_IO: std::sync::Mutex<Option<(Option<u32>, u64, Instant, bool)>> = std::sync::Mutex::new(None);
        static SAMPLING: AtomicBool = AtomicBool::new(false);
        let now_entry = Instant::now();
        {
            let g = LAST_IO.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, _, prev_t, last_burst)) = *g {
                if now_entry.duration_since(prev_t).as_secs_f32() < 0.25 {
                    return last_burst;
                }
            }
        }
        if SAMPLING.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            let g = LAST_IO.lock().unwrap_or_else(|e| e.into_inner());
            return g.map(|x| x.3).unwrap_or(false);
        }
        struct ResetSampling(&'static AtomicBool);
        impl Drop for ResetSampling { fn drop(&mut self) { self.0.store(false, Ordering::Release); } }
        let _reset = ResetSampling(&SAMPLING);
        let pid_opt = is_wukong_running();
        let cur_opt = pid_opt.and_then(win_proc::query_wb_process_io_bytes);
        let sample_time = Instant::now();
        let mut g = LAST_IO.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(pid), Some(cur)) = (pid_opt, cur_opt) else {
            *g = Some((None, 0, sample_time, false));
            return false;
        };
        let mut bursting = true;
        if let Some((Some(prev_pid), prev_b, prev_t, prev_burst)) = *g {
            if prev_pid == pid {
                let dt = sample_time.duration_since(prev_t).as_secs_f32();
                if dt < 0.25 {
                    return prev_burst;
                }
                if dt <= 5.0 {
                    let rate = (cur.saturating_sub(prev_b) as f32 / (1024.0 * 1024.0)) / dt;
                    bursting = rate >= 20.0;
                } else {
                    bursting = false;
                }
            }
        }
        *g = Some((Some(pid), cur, sample_time, bursting));
        return bursting;
    }
    #[cfg(not(windows))]
    false
}

pub fn prewarm_wukong_caches(audit: &WukongHostAudit, budget_mb_override: Option<u64>) -> WukongPrewarmReport {
    let t0 = Instant::now();
    let (_, avail_ram_mb, _) = sample_memory_stats();
    let budget_mb = recommended_wb_prewarm_budget_mb_live(audit.ram_mb, avail_ram_mb, budget_mb_override);
    let budget_bytes = budget_mb * 1024 * 1024;
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    for dir in &audit.shader_cache_dirs { collect_wb_cache_files_safe(dir, &mut files, 3, 256); }
    if let Some(paks) = &audit.paks_dir { collect_wb_cache_files_safe(paks, &mut files, 2, 320); }
    let files = rank_and_dedup_wb_prewarm_files(files);
    let found = files.len();

    let mut queue: Vec<(PathBuf, u64)> = Vec::new();
    let mut planned = 0u64;
    for (p, sz) in files {
        if planned >= budget_bytes { break; }
        let cap = sz.min(64 * 1024 * 1024).min(budget_bytes - planned);
        if cap >= 4_096 { queue.push((p, cap)); planned += cap; }
    }

    if queue.is_empty() {
        return WukongPrewarmReport {
            files_found: found, files_warmed: 0, budget_mb, warmed_mb: 0.0,
            prefetch_api_hits: 0, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, throughput_mb_s: 0.0,
        };
    }
    let next_idx = AtomicUsize::new(0);
    let warmed_bytes = AtomicU64::new(0);
    let warmed_files = AtomicUsize::new(0);
    let api_hits = AtomicUsize::new(0);
    let qd_cap = audit.storage_qd.clamp(1, 12);
    let workers = queue.len().clamp(1, qd_cap);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                for _ in 0..16 {
                    if !is_wukong_io_bursting() { break; }
                    std::thread::sleep(Duration::from_millis(150));
                }
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                let Some((p, cap)) = queue.get(i) else { break };
                if let Some((n, used_api)) = prefetch_file_standby_win32(p, *cap) {
                    warmed_bytes.fetch_add(n, Ordering::Relaxed);
                    warmed_files.fetch_add(1, Ordering::Relaxed);
                    if used_api { api_hits.fetch_add(1, Ordering::Relaxed); }
                }
            });
        }
    });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let warmed_mb = warmed_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    let throughput_mb_s = if elapsed_ms > 0.01 { warmed_mb / (elapsed_ms / 1000.0) } else { 0.0 };
    WukongPrewarmReport {
        files_found: found, files_warmed: warmed_files.load(Ordering::Relaxed), budget_mb,
        warmed_mb, prefetch_api_hits: api_hits.load(Ordering::Relaxed), elapsed_ms, throughput_mb_s,
    }
}

#[cfg(windows)]
mod win_proc {
    use super::{select_wb_gameplay_affinity, WukongPhase};
    use crate::wukong_boost_core::WukongHostAudit;
    use std::ffi::c_void;
    use std::time::Instant;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const WM_CLOSE: u32 = 0x0010;
    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;
    const INVALID_HANDLE: isize = -1;

    #[derive(Clone, Copy)]
    pub enum WbEcoQosMode { ForceThrottle, ForceDisable, OsDefault }

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32, cnt_usage: u32, th32_process_id: u32, th32_default_heap_id: usize,
        th32_module_id: u32, cnt_threads: u32, th32_parent_process_id: u32,
        pc_pri_class_base: i32, dw_flags: u32, sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_ops: u64, write_ops: u64, other_ops: u64,
        read_transfer: u64, write_transfer: u64, other_transfer: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        fn GetLastError() -> u32;
        fn LocalFree(ptr: *mut c_void) -> *mut c_void;
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Process32FirstW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn Thread32First(snap: *mut c_void, te: *mut ThreadEntry32) -> i32;
        fn Thread32Next(snap: *mut c_void, te: *mut ThreadEntry32) -> i32;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> *mut c_void;
        fn SetThreadPriority(h_thread: *mut c_void, prio: i32) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn TerminateProcess(proc_h: *mut c_void, code: u32) -> i32;
        fn WaitForSingleObject(h: *mut c_void, ms: u32) -> u32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn SetPriorityClass(proc_h: *mut c_void, prio: u32) -> i32;
        fn SetProcessAffinityMask(proc_h: *mut c_void, mask: usize) -> i32;
        fn GetProcessIoCounters(proc_h: *mut c_void, io: *mut IoCounters) -> i32;
    }

    #[repr(C)]
    struct ThreadEntry32 {
        dw_size: u32, cnt_usage: u32, th32_thread_id: u32, th32_owner_process_id: u32,
        tp_base_pri: i32, tp_delta_pri: i32, dw_flags: u32,
    }

    fn load_sys32_rt(dll: &std::ffi::CStr) -> isize {
        crate::deep_hw::load_system_dll_a(dll.to_bytes_with_nul())
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumWindows(cb: Option<unsafe extern "system" fn(*mut c_void, isize) -> i32>, lp: isize) -> i32;
        fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
        fn PostMessageW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        fn GetClassNameW(hwnd: *mut c_void, buf: *mut u16, max: i32) -> i32;
    }

    #[repr(C)]
    struct CloseCtx { pid: u32, posted: bool }

    unsafe extern "system" fn wb_close_pid_wnd(hwnd: *mut c_void, lp: isize) -> i32 {
        let ctx = lp as *mut CloseCtx;
        if ctx.is_null() { return 1; }
        let mut wpid = 0u32;
        let _ = GetWindowThreadProcessId(hwnd, &mut wpid);
        // SAFETY: `ctx` points to a live stack-allocated `CloseCtx` during synchronous `EnumWindows`.
        if wpid == (*ctx).pid {
            let mut cls = [0u16; 64];
            let n = GetClassNameW(hwnd, cls.as_mut_ptr(), cls.len() as i32);
            let cls_name = if n > 0 { String::from_utf16_lossy(&cls[..n as usize]) } else { String::new() };
            if cls_name == "WukongBoostDashboardV3" || IsWindowVisible(hwnd) != 0 {
                if PostMessageW(hwnd, WM_CLOSE, 0, 0) != 0 {
                    (*ctx).posted = true;
                }
            }
        }
        1
    }

    fn find_pids_by_name(targets: &[&str]) -> Vec<u32> {
        let mut out = Vec::new();
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap as isize == INVALID_HANDLE { return out; }
            let mut pe = ProcessEntry32W {
                dw_size: std::mem::size_of::<ProcessEntry32W>() as u32, cnt_usage: 0,
                th32_process_id: 0, th32_default_heap_id: 0, th32_module_id: 0, cnt_threads: 0,
                th32_parent_process_id: 0, pc_pri_class_base: 0, dw_flags: 0, sz_exe_file: [0u16; 260],
            };
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let len = pe.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(pe.sz_exe_file.len());
                    let name = String::from_utf16_lossy(&pe.sz_exe_file[..len]).to_ascii_lowercase();
                    if targets.iter().any(|t| *t == name) { out.push(pe.th32_process_id); }
                    if Process32NextW(snap, &mut pe) == 0 { break; }
                }
            }
            CloseHandle(snap);
        }
        out
    }

    pub fn is_wukong_running() -> Option<u32> {
        find_pids_by_name(&["b1-win64-shipping.exe"])
            .into_iter()
            .next()
            .or_else(|| find_pids_by_name(&["b1.exe"]).into_iter().next())
    }

    pub fn stop_other_wukong_boost_instances() -> usize {
        let self_pid = std::process::id();
        let mut stopped = 0usize;
        for pid in find_pids_by_name(&["wukong_boost.exe"]) {
            if pid == self_pid { continue; }
            unsafe {
                let h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, 0, pid);
                if !h.is_null() {
                    let mut ctx = CloseCtx { pid, posted: false };
                    let _ = EnumWindows(Some(wb_close_pid_wnd), (&mut ctx as *mut CloseCtx) as isize);
                    let wait_ms = if ctx.posted { 1500 } else { 200 };
                    if WaitForSingleObject(h, wait_ms) == 0 {
                        stopped += 1;
                    } else if TerminateProcess(h, 0) != 0 {
                        let _ = WaitForSingleObject(h, 2500);
                        stopped += 1;
                    }
                    CloseHandle(h);
                }
            }
        }
        stopped
    }

    pub fn set_wb_eco_qos(h: *mut c_void, mode: WbEcoQosMode) -> bool {
        let m = unsafe { GetModuleHandleA(c"kernel32.dll".as_ptr().cast()) };
        if m == 0 || h.is_null() { return false; }
        #[repr(C)]
        struct PowerThrottlingState { version: u32, control_mask: u32, state_mask: u32 }
        let (cm, sm) = match mode {
            WbEcoQosMode::ForceThrottle => (1, 1),
            WbEcoQosMode::ForceDisable => (1, 0),
            WbEcoQosMode::OsDefault => (0, 0),
        };
        let st = PowerThrottlingState { version: 1, control_mask: cm, state_mask: sm };
        unsafe {
            let p = GetProcAddress(m, c"SetProcessInformation".as_ptr().cast());
            if p.is_null() { return false; }
            // SAFETY: `p` is a verified non-null `SetProcessInformation` symbol from `kernel32.dll`.
            let f: unsafe extern "system" fn(*mut c_void, u32, *const PowerThrottlingState, u32) -> i32 = std::mem::transmute_copy(&p);
            f(h, 4, &st, std::mem::size_of::<PowerThrottlingState>() as u32) != 0
        }
    }

    pub fn yield_background_helpers(lower: bool) {
        let prio = if lower { BELOW_NORMAL_PRIORITY_CLASS } else { NORMAL_PRIORITY_CLASS };
        let qos = if lower { WbEcoQosMode::ForceThrottle } else { WbEcoQosMode::OsDefault };
        // Only benign indexing/update workers; never touches Defender or security processes.
        for pid in find_pids_by_name(&["searchindexer.exe", "tiworker.exe"]) {
            unsafe {
                let h = OpenProcess(PROCESS_SET_INFORMATION, 0, pid);
                if !h.is_null() {
                    let _ = SetPriorityClass(h, prio);
                    let _ = set_wb_eco_qos(h, qos);
                    CloseHandle(h);
                }
            }
        }
    }

    static LAST_WB_THREAD_PIN: std::sync::Mutex<Vec<(u32, bool, std::time::Instant)>> = std::sync::Mutex::new(Vec::new());

    fn set_critical_wb_threads(pid: u32, ids: &[u32], is_clear: bool) {
        let now = std::time::Instant::now();
        if let Ok(mut cache) = LAST_WB_THREAD_PIN.lock() {
            if let Some(slot) = cache.iter_mut().find(|(p, _, _)| *p == pid) {
                if slot.1 == is_clear && now.duration_since(slot.2).as_secs() < 30 { return; }
                slot.1 = is_clear; slot.2 = now;
            } else {
                if cache.len() >= 16 { cache.remove(0); }
                cache.push((pid, is_clear, now));
            }
        }
        const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
        const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;
        const THREAD_SET_LIMITED_INFORMATION: u32 = 0x0400;
        let mut pinned_any = false;
        unsafe {
            let h_k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            let h_kb = GetModuleHandleA(c"kernelbase.dll".as_ptr().cast());
            let mut p_desc = if h_k32 != 0 { GetProcAddress(h_k32, c"GetThreadDescription".as_ptr().cast()) } else { std::ptr::null() };
            if p_desc.is_null() && h_kb != 0 { p_desc = GetProcAddress(h_kb, c"GetThreadDescription".as_ptr().cast()); }
            let mut p_set = if h_k32 != 0 { GetProcAddress(h_k32, c"SetThreadSelectedCpuSets".as_ptr().cast()) } else { std::ptr::null() };
            if p_set.is_null() && h_kb != 0 { p_set = GetProcAddress(h_kb, c"SetThreadSelectedCpuSets".as_ptr().cast()); }
            if p_desc.is_null() || p_set.is_null() { return; }
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> i32 = std::mem::transmute_copy(&p_desc);
            let set_cpu: unsafe extern "system" fn(*mut c_void, *const u32, u32) -> i32 = std::mem::transmute_copy(&p_set);
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap.is_null() || (snap as isize) == INVALID_HANDLE { return; }
            let mut te = ThreadEntry32 { dw_size: std::mem::size_of::<ThreadEntry32>() as u32, cnt_usage: 0, th32_thread_id: 0, th32_owner_process_id: 0, tp_base_pri: 0, tp_delta_pri: 0, dw_flags: 0 };
            if Thread32First(snap, &mut te) != 0 {
                loop {
                    if te.th32_owner_process_id == pid {
                        let ht = OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, te.th32_thread_id);
                        if !ht.is_null() {
                            let mut wptr: *mut u16 = std::ptr::null_mut();
                            if get_desc(ht, &mut wptr) >= 0 && !wptr.is_null() {
                                let mut len = 0usize;
                                while len < 128 && *wptr.add(len) != 0 { len += 1; }
                                let lo = String::from_utf16_lossy(std::slice::from_raw_parts(wptr, len));
                                let _ = LocalFree(wptr.cast());
                                if (is_clear || !ids.is_empty()) && crate::wukong_boost_runtime::is_wb_critical_thread_name(&lo) {
                                    pinned_any = true;
                                    if is_clear { let _ = set_cpu(ht, std::ptr::null(), 0); }
                                    else { let _ = set_cpu(ht, ids.as_ptr(), ids.len() as u32); }
                                }
                                if crate::wukong_boost_runtime::is_wb_physics_priority_thread(&lo) {
                                    // THREAD_PRIORITY_NORMAL (0) on clear/LoadingBurst, ABOVE_NORMAL (1) in Gameplay
                                    let _ = SetThreadPriority(ht, if is_clear { 0 } else { 1 });
                                }
                            }
                            let _ = CloseHandle(ht);
                        }
                    }
                    if Thread32Next(snap, &mut te) == 0 { break; }
                }
            }
            let _ = CloseHandle(snap);
        }
        if !pinned_any {
            if let Ok(mut cache) = LAST_WB_THREAD_PIN.lock() {
                cache.retain(|x| !(x.0 == pid && x.1 == is_clear));
            }
        }
    }

    fn apply_wb_cpu_sets(h: *mut c_void, pid: u32, audit: &WukongHostAudit, clear_all: bool) -> bool {
        type FnGetSys = unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void, u32) -> i32;
        type FnSetProc = unsafe extern "system" fn(*mut c_void, *const u32, u32) -> i32;
        unsafe {
            let hk = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            if hk == 0 { return false; }
            let p_get = GetProcAddress(hk, c"GetSystemCpuSetInformation".as_ptr().cast());
            let p_set = GetProcAddress(hk, c"SetProcessDefaultCpuSets".as_ptr().cast());
            if p_get.is_null() || p_set.is_null() { return false; }
            let get_fn: FnGetSys = std::mem::transmute_copy(&p_get);
            let set_fn: FnSetProc = std::mem::transmute_copy(&p_set);
            if clear_all {
                set_critical_wb_threads(pid, &[], true);
                return set_fn(h, std::ptr::null(), 0) != 0;
            }
            let mut needed = 0u32;
            let _ = get_fn(std::ptr::null_mut(), 0, &mut needed, std::ptr::null_mut(), 0);
            if needed == 0 || needed > 256 * 1024 { return false; }
            let mut buf_u64 = vec![0u64; (needed as usize).div_ceil(8)];
            let mut ok = 0i32;
            for _ in 0..2 {
                let cap = (buf_u64.len() * 8) as u32;
                ok = get_fn(buf_u64.as_mut_ptr().cast(), cap, &mut needed, std::ptr::null_mut(), 0);
                if ok != 0 { break; }
                if GetLastError() == 122 && needed > 0 && needed <= 512 * 1024 {
                    buf_u64.resize((needed as usize).div_ceil(8), 0u64);
                } else { break; }
            }
            if ok == 0 { return false; }
            let buf = std::slice::from_raw_parts(buf_u64.as_ptr() as *const u8, (needed as usize).min(buf_u64.len() * 8));
            let mut entries: Vec<(u32, u16, u8, u8)> = Vec::new();
            let mut off = 0usize;
            while off + 24 <= buf.len() {
                let sz = u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize;
                if sz < 24 || off + sz > buf.len() { break; }
                let ty = u32::from_ne_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]);
                if ty == 0 {
                    let id = u32::from_ne_bytes([buf[off + 8], buf[off + 9], buf[off + 10], buf[off + 11]]);
                    let grp = u16::from_ne_bytes([buf[off + 12], buf[off + 13]]);
                    let li = buf[off + 14];
                    let eff = buf[off + 18];
                    entries.push((id, grp, li, eff));
                }
                off += sz;
            }
            let max_eff = entries.iter().map(|e| e.3).max().unwrap_or(0);
            let ids: Vec<u32> = if audit.sys_env.has_asymmetric_l3 && (!audit.sys_env.vcache_ccd_groups.is_empty() || audit.sys_env.vcache_ccd_mask != 0) {
                entries.iter().filter(|e| {
                    if e.2 >= 64 { return false; }
                    if !audit.sys_env.vcache_ccd_groups.is_empty() {
                        audit.sys_env.vcache_ccd_groups.iter().any(|&(g, m)| g == e.1 && ((m >> e.2) & 1) != 0)
                    } else {
                        e.1 == 0 && ((audit.sys_env.vcache_ccd_mask >> e.2) & 1) != 0
                    }
                }).map(|e| e.0).collect()
            } else if audit.topology.is_hybrid && max_eff > 0 {
                let p_ids: Vec<u32> = entries.iter().filter(|e| e.3 == max_eff).map(|e| e.0).collect();
                if p_ids.len() >= 8 { p_ids } else { Vec::new() }
            } else { Vec::new() };
            if ids.is_empty() {
                set_critical_wb_threads(pid, &[], false);
                return true;
            }
            let ok_proc = set_fn(h, ids.as_ptr(), ids.len() as u32) != 0;
            set_critical_wb_threads(pid, &ids, false);
            ok_proc
        }
    }

    pub fn query_wb_process_io_bytes(pid: u32) -> Option<u64> {
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() { return None; }
            let mut io = IoCounters::default();
            let ok = GetProcessIoCounters(h, &mut io) != 0;
            CloseHandle(h);
            if ok { Some(io.read_transfer.saturating_add(io.write_transfer)) } else { None }
        }
    }

    /// High-frequency foreground-gated DWM composition frame delta `(delta_frames, dt_secs)`
    /// for 100 ms micro-burst 1%-low / 0.1%-low frametime ring sampling.
    pub fn sample_live_wb_dwm_burst(wb_pid: u32) -> Option<(u64, f64)> {
        use std::ptr::null_mut;
        use std::sync::{Mutex, OnceLock};
        type FnGetFg = unsafe extern "system" fn() -> *mut c_void;
        type FnGetWndPid = unsafe extern "system" fn(*mut c_void, *mut u32) -> u32;
        type FnDwmTiming = unsafe extern "system" fn(*mut c_void, *mut u8) -> i32;

        static FG_FNS: OnceLock<Option<(FnGetFg, FnGetWndPid)>> = OnceLock::new();
        static DWM_FN: OnceLock<Option<FnDwmTiming>> = OnceLock::new();
        static DWM_BURST_STATE: Mutex<Option<(u32, u64, Instant)>> = Mutex::new(None);

        let wb_fg = if let Some((f_fg, f_pid)) = *FG_FNS.get_or_init(|| unsafe {
            let m = load_sys32_rt(c"user32.dll");
            if m == 0 { return None; }
            let p1 = GetProcAddress(m, c"GetForegroundWindow".as_ptr().cast());
            let p2 = GetProcAddress(m, c"GetWindowThreadProcessId".as_ptr().cast());
            if p1.is_null() || p2.is_null() { None } else { Some((std::mem::transmute_copy(&p1), std::mem::transmute_copy(&p2))) }
        }) {
            unsafe {
                let hw = f_fg();
                let mut fpid = 0u32;
                if !hw.is_null() { let _ = f_pid(hw, &mut fpid); }
                fpid != 0 && fpid == wb_pid
            }
        } else {
            false
        };
        if !wb_fg {
            if let Ok(mut st) = DWM_BURST_STATE.lock() { *st = None; }
            return None;
        }
        let f_dwm = (*DWM_FN.get_or_init(|| unsafe {
            let m = load_sys32_rt(c"dwmapi.dll");
            if m == 0 { return None; }
            let p = GetProcAddress(m, c"DwmGetCompositionTimingInfo".as_ptr().cast());
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }))?;
        let mut buf = [0u8; 292];
        buf[0..4].copy_from_slice(&292u32.to_le_bytes());
        if unsafe { f_dwm(null_mut(), buf.as_mut_ptr()) } != 0 {
            return None;
        }
        let c_frame = u64::from_le_bytes([buf[56], buf[57], buf[58], buf[59], buf[60], buf[61], buf[62], buf[63]]);
        let now = Instant::now();
        let mut out = None;
        if let Ok(mut st) = DWM_BURST_STATE.lock() {
            if let Some((prev_pid, prev_c, prev_t)) = *st {
                if prev_pid == wb_pid {
                    let dt = now.duration_since(prev_t).as_secs_f64();
                    if c_frame == prev_c && dt <= 5.0 {
                        // Preserve baseline across 0-frame slices so stalls >= 100 ms are recorded intact.
                        return None;
                    }
                    if c_frame > prev_c && (0.04..=5.0).contains(&dt) {
                        out = Some((c_frame - prev_c, dt));
                    }
                }
            }
            *st = Some((wb_pid, c_frame, now));
        }
        out
    }

    /// Foreground-gated DWM `cFrame@56` cadence + per-PID PDH GPU 3D engine utilization (%).
    pub fn sample_live_wb_dwm_fps_and_gpu3d(wb_pid: u32) -> (f32, f32) {
        use std::ptr::{null, null_mut};
        use std::sync::{Mutex, OnceLock};
        type FnGetFg = unsafe extern "system" fn() -> *mut c_void;
        type FnGetWndPid = unsafe extern "system" fn(*mut c_void, *mut u32) -> u32;
        type FnDwmTiming = unsafe extern "system" fn(*mut c_void, *mut u8) -> i32;
        type FnPdhOpen = unsafe extern "system" fn(*const u16, usize, *mut isize) -> u32;
        type FnPdhClose = unsafe extern "system" fn(isize) -> u32;
        type FnPdhAdd = unsafe extern "system" fn(isize, *const u16, usize, *mut isize) -> u32;
        type FnPdhCollect = unsafe extern "system" fn(isize) -> u32;
        type FnPdhGetArr = unsafe extern "system" fn(isize, u32, *mut u32, *mut u32, *mut u8) -> u32;
        #[repr(C)] struct PdhFmtValue { c_status: u32, double_val: f64 }
        #[repr(C)] struct PdhFmtItemW { sz_name: *const u16, fmt_val: PdhFmtValue }

        static FG_FNS: OnceLock<Option<(FnGetFg, FnGetWndPid)>> = OnceLock::new();
        let wb_fg = if let Some((f_fg, f_pid)) = *FG_FNS.get_or_init(|| unsafe {
            let m = load_sys32_rt(c"user32.dll");
            if m == 0 { return None; }
            let p1 = GetProcAddress(m, c"GetForegroundWindow".as_ptr().cast());
            let p2 = GetProcAddress(m, c"GetWindowThreadProcessId".as_ptr().cast());
            if p1.is_null() || p2.is_null() { None } else { Some((std::mem::transmute_copy(&p1), std::mem::transmute_copy(&p2))) }
        }) {
            unsafe {
                let hw = f_fg();
                let mut fpid = 0u32;
                if !hw.is_null() { let _ = f_pid(hw, &mut fpid); }
                fpid != 0 && fpid == wb_pid
            }
        } else { false };

        static DWM_FN: OnceLock<Option<FnDwmTiming>> = OnceLock::new();
        static DWM_STATE: Mutex<Option<(u32, u64, Instant)>> = Mutex::new(None);
        let mut fps_est = 0.0f32;
        if wb_fg {
            if let Some(f_dwm) = *DWM_FN.get_or_init(|| unsafe {
                let m = load_sys32_rt(c"dwmapi.dll");
                if m == 0 { return None; }
                let p = GetProcAddress(m, c"DwmGetCompositionTimingInfo".as_ptr().cast());
                if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
            }) {
                let mut buf = [0u8; 292];
                buf[0..4].copy_from_slice(&292u32.to_le_bytes());
                if unsafe { f_dwm(null_mut(), buf.as_mut_ptr()) } == 0 {
                    let c_frame = u64::from_le_bytes([buf[56], buf[57], buf[58], buf[59], buf[60], buf[61], buf[62], buf[63]]);
                    let now = Instant::now();
                    if let Ok(mut st) = DWM_STATE.lock() {
                        if let Some((prev_pid, prev_c, prev_t)) = *st {
                            if prev_pid == wb_pid {
                                let dt = now.duration_since(prev_t).as_secs_f64();
                                if c_frame >= prev_c && (0.05..=10.0).contains(&dt) {
                                    fps_est = (((c_frame - prev_c) as f64) / dt).clamp(0.0, 540.0) as f32;
                                }
                            }
                        }
                        *st = Some((wb_pid, c_frame, now));
                    }
                }
            }
        } else if let Ok(mut st) = DWM_STATE.lock() {
            *st = None;
        }

        struct PdhState { query: isize, counter: isize, close: FnPdhClose, collect: FnPdhCollect, get_arr: FnPdhGetArr, primed: bool }
        impl Drop for PdhState {
            fn drop(&mut self) {
                if self.query != 0 {
                    unsafe { let _ = (self.close)(self.query); }
                    self.query = 0;
                }
            }
        }
        static PDH_MOD: OnceLock<isize> = OnceLock::new();
        static PDH_STATE: Mutex<(Option<PdhState>, Option<Instant>)> = Mutex::new((None, None));
        let mut gpu3d = 0.0f32;
        if wb_pid != 0 {
            if let Ok(mut g) = PDH_STATE.lock() {
                if g.0.is_none() && g.1.is_none_or(|t| t.elapsed().as_secs() >= 10) {
                    g.1 = Some(Instant::now());
                    g.0 = unsafe {
                        let m = *PDH_MOD.get_or_init(|| load_sys32_rt(c"pdh.dll"));
                        if m == 0 { None } else {
                            let p_open = GetProcAddress(m, c"PdhOpenQueryW".as_ptr().cast());
                            let p_close = GetProcAddress(m, c"PdhCloseQuery".as_ptr().cast());
                            let p_add = GetProcAddress(m, c"PdhAddEnglishCounterW".as_ptr().cast());
                            let p_col = GetProcAddress(m, c"PdhCollectQueryData".as_ptr().cast());
                            let p_arr = GetProcAddress(m, c"PdhGetFormattedCounterArrayW".as_ptr().cast());
                            if p_open.is_null() || p_close.is_null() || p_add.is_null() || p_col.is_null() || p_arr.is_null() { None } else {
                                let f_open: FnPdhOpen = std::mem::transmute_copy(&p_open);
                                let f_close: FnPdhClose = std::mem::transmute_copy(&p_close);
                                let f_add: FnPdhAdd = std::mem::transmute_copy(&p_add);
                                let mut q: isize = 0;
                                if f_open(null(), 0, &mut q) != 0 || q == 0 { None } else {
                                    let ctr_w: Vec<u16> = "\\GPU Engine(*engtype_3D)\\Utilization Percentage".encode_utf16().chain(std::iter::once(0)).collect();
                                    let mut c: isize = 0;
                                    if f_add(q, ctr_w.as_ptr(), 0, &mut c) != 0 || c == 0 { let _ = f_close(q); None } else {
                                        Some(PdhState { query: q, counter: c, close: f_close, collect: std::mem::transmute_copy(&p_col), get_arr: std::mem::transmute_copy(&p_arr), primed: false })
                                    }
                                }
                            }
                        }
                    };
                }
                let mut pdh_reset = false;
                if let Some(ps) = g.0.as_mut() {
                    unsafe {
                        if (ps.collect)(ps.query) != 0 {
                            pdh_reset = true;
                        } else {
                            if !ps.primed { ps.primed = true; } else {
                                let (mut buf_sz, mut count) = (0u32, 0u32);
                                let mut rc1 = (ps.get_arr)(ps.counter, 0x200, &mut buf_sz, &mut count, null_mut());
                                if rc1 != 0 && rc1 != 0x8000_07D2 {
                                    pdh_reset = true;
                                }
                                let mut raw: Vec<u64> = Vec::new();
                                let mut rc2 = 1u32;
                                for _ in 0..2 {
                                    if rc1 == 0x8000_07D2 && buf_sz > 0 && buf_sz <= 4 * 1024 * 1024 {
                                        raw.resize((buf_sz as usize).div_ceil(8), 0u64);
                                        rc2 = (ps.get_arr)(ps.counter, 0x200, &mut buf_sz, &mut count, raw.as_mut_ptr().cast());
                                        if rc2 == 0x8000_07D2 { rc1 = rc2; continue; }
                                    }
                                    break;
                                }
                                let item_sz = std::mem::size_of::<PdhFmtItemW>();
                                let max_bytes = raw.len().saturating_mul(8);
                                let need_bytes = (count as usize).saturating_mul(item_sz);
                                let raw_start = raw.as_ptr() as usize;
                                let raw_end = raw_start.saturating_add(max_bytes);
                                if rc2 == 0 && need_bytes <= max_bytes {
                                    let items = std::slice::from_raw_parts(raw.as_ptr() as *const PdhFmtItemW, count as usize);
                                    let mut per_luid: Vec<(String, f64)> = Vec::new();
                                    for it in items {
                                        if it.fmt_val.c_status > 1 || it.sz_name.is_null() || !it.fmt_val.double_val.is_finite() { continue; }
                                        let na = it.sz_name as usize;
                                        if na < raw_start || na >= raw_end { continue; }
                                        let cap = ((raw_end - na) / 2).min(512);
                                        let mut len = 0usize;
                                        while len < cap && *it.sz_name.add(len) != 0 { len += 1; }
                                        let name = String::from_utf16_lossy(std::slice::from_raw_parts(it.sz_name, len));
                                        if super::parse_wb_pdh_gpu_engine_pid(&name) == Some(wb_pid) {
                                            let name_lo = name.to_ascii_lowercase();
                                            let luid = name_lo.find("luid_").and_then(|s| name_lo[s..].split("_phys_").next()).unwrap_or("default");
                                            if let Some(slot) = per_luid.iter_mut().find(|(l, _)| l == luid) {
                                                slot.1 += it.fmt_val.double_val.max(0.0);
                                            } else {
                                                per_luid.push((luid.to_string(), it.fmt_val.double_val.max(0.0)));
                                            }
                                        }
                                    }
                                    gpu3d = per_luid.into_iter().map(|(_, v)| v).fold(0.0f64, f64::max).clamp(0.0, 100.0) as f32;
                                }
                            }
                        }
                    }
                }
                if pdh_reset {
                    g.0 = None;
                }
            }
        }
        (fps_est, gpu3d)
    }

    pub fn govern_wukong_once(
        audit: &WukongHostAudit,
        prev_io_bytes: &mut Option<u64>,
        dt_secs: f32,
    ) -> (Option<u32>, WukongPhase, bool) {
        let Some(pid) = is_wukong_running() else {
            *prev_io_bytes = None;
            return (None, WukongPhase::NotRunning, false);
        };
        unsafe {
            let h = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() { return (Some(pid), WukongPhase::Gameplay, false); }
            let mut io = IoCounters::default();
            let io_ok = GetProcessIoCounters(h, &mut io) != 0;
            let cur_bytes = io.read_transfer.saturating_add(io.write_transfer);
            let (is_initial_sample, rate_mb_s) = if io_ok {
                match prev_io_bytes.replace(cur_bytes) {
                    None => (true, 0.0),
                    Some(prev) => (false, (cur_bytes.saturating_sub(prev) as f32 / (1024.0 * 1024.0)) / dt_secs.max(0.25)),
                }
            } else {
                (false, 0.0)
            };
            let phase = if is_initial_sample || rate_mb_s >= 45.0 { WukongPhase::LoadingBurst } else { WukongPhase::Gameplay };
            // Best-effort ProcessIoPriority (33): IoPriorityHigh (3) during LoadingBurst, Normal (2) in gameplay.
            {
                use std::sync::OnceLock;
                type FnNtSetInfoProc = unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;
                static NT_SET_IO_FN: OnceLock<Option<FnNtSetInfoProc>> = OnceLock::new();
                let set_io = NT_SET_IO_FN.get_or_init(|| {
                    let m = crate::wukong_boost_core::load_system_dll_a(b"ntdll.dll\0");
                    if m == 0 { return None; }
                    let p = GetProcAddress(m, c"NtSetInformationProcess".as_ptr().cast());
                    if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
                });
                if let Some(f) = *set_io {
                    let io_prio: u32 = if phase == WukongPhase::LoadingBurst { 3 } else { 2 };
                    let _ = f(h, 33, (&io_prio as *const u32).cast(), std::mem::size_of::<u32>() as u32);
                }
            }
            let logical = audit.logical_cores.max(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
            let all_mask: usize = if logical >= 64 { usize::MAX } else { (1usize << logical.max(1)) - 1 };
            let prio = match phase {
                WukongPhase::LoadingBurst | WukongPhase::NotRunning => ABOVE_NORMAL_PRIORITY_CLASS,
                WukongPhase::Gameplay => HIGH_PRIORITY_CLASS,
            };
            let p_ok = SetPriorityClass(h, prio) != 0;
            let _ = set_wb_eco_qos(h, WbEcoQosMode::ForceDisable);
            // Prefer soft Windows CPU Sets (multi-group safe); fall back to affinity mask on <=64T single group.
            let cpu_set_ok = apply_wb_cpu_sets(h, pid, audit, phase == WukongPhase::LoadingBurst);
            let a_ok = if cpu_set_ok {
                true
            } else if audit.sys_env.processor_groups == 1 && logical <= 64 {
                let aff_opt = match phase {
                    WukongPhase::LoadingBurst => Some(all_mask),
                    WukongPhase::Gameplay => select_wb_gameplay_affinity(
                        audit.topology.is_hybrid, audit.topology.p_core_mask,
                        audit.sys_env.has_asymmetric_l3, audit.sys_env.vcache_ccd_mask,
                        audit.sys_env.processor_groups, logical,
                    ),
                    WukongPhase::NotRunning => None,
                };
                match aff_opt {
                    Some(m) => {
                        #[link(name = "kernel32")]
                        extern "system" {
                            fn GetProcessAffinityMask(h: *mut c_void, proc_m: *mut usize, sys_m: *mut usize) -> i32;
                        }
                        let (mut pm, mut sm) = (0usize, 0usize);
                        let eff_m = if GetProcessAffinityMask(h, &mut pm, &mut sm) != 0 && sm != 0 {
                            m & sm
                        } else {
                            m
                        };
                        if eff_m != 0 { SetProcessAffinityMask(h, eff_m) != 0 } else { false }
                    }
                    None => true,
                }
            } else {
                true
            };
            CloseHandle(h);
            (Some(pid), phase, p_ok && a_ok)
        }
    }
}

pub fn is_wukong_running() -> Option<u32> {
    #[cfg(windows)] { win_proc::is_wukong_running() }
    #[cfg(not(windows))] { None }
}

pub fn stop_other_wukong_boost_instances() -> usize {
    #[cfg(windows)] { win_proc::stop_other_wukong_boost_instances() }
    #[cfg(not(windows))] { 0 }
}

pub fn govern_wukong_once(
    audit: &WukongHostAudit,
    prev_io_bytes: &mut Option<u64>,
    dt_secs: f32,
) -> (Option<u32>, WukongPhase, bool) {
    #[cfg(windows)] { win_proc::govern_wukong_once(audit, prev_io_bytes, dt_secs) }
    #[cfg(not(windows))] { let _ = (audit, prev_io_bytes, dt_secs); (None, WukongPhase::NotRunning, false) }
}

/// Live session governor with foreground-gated DWM cadence, real PDH GPU 3D%, optional ETW
/// DirectFlip telemetry, mid-session thermal drift detection, and relative FPS calibration.
pub fn watch_wukong_session_with_etw(
    audit: &WukongHostAudit,
    plan: &WukongBoostPlan,
    ticks: usize,
    interval_ms: u64,
    use_etw: bool,
) -> String {
    static WATCH_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    WATCH_STOP.store(false, Ordering::SeqCst);
    #[cfg(windows)]
    struct WbCtrlGuard;
    #[cfg(windows)]
    impl Drop for WbCtrlGuard {
        fn drop(&mut self) {
            #[link(name = "kernel32")]
            extern "system" {
                fn SetConsoleCtrlHandler(cb: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
            }
            unsafe { let _ = SetConsoleCtrlHandler(Some(ctrl_cb), 0); }
        }
    }
    #[cfg(windows)]
    unsafe extern "system" fn ctrl_cb(_ctrl: u32) -> i32 {
        WATCH_STOP.store(true, Ordering::SeqCst);
        1
    }
    #[cfg(windows)]
    let _ctrl_guard = {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetConsoleCtrlHandler(cb: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
        }
        unsafe { let _ = SetConsoleCtrlHandler(Some(ctrl_cb), 1); }
        WbCtrlGuard
    };
    let mut prev_io: Option<u64> = None;
    let mut out = String::new();
    let iv = interval_ms.clamp(250, 10_000);
    #[cfg(windows)]
    let mut timer_guard: Option<crate::ue5_boost_stoch::RaiiPrecisionPacer> = None;
    let etw_probe = crate::ue5_boost_stoch::EtwPresentProbe::start("wukong", use_etw);
    let mut ft_pacer = crate::ue5_boost_stoch::Ue5FrametimePacer::new();
    let mut early_fps_sum = 0.0f32;
    let mut early_fps_n = 0u32;
    let mut late_fps_window: std::collections::VecDeque<f32> = std::collections::VecDeque::with_capacity(4);
    let mut thermal_drift_warned = false;
    let watch_started = Instant::now();
    let mut helpers_lowered = false;
    let mut last_burst_warm: Option<Instant> = None;
    let mut last_tick: Option<Instant> = None;
    let mut fps_samples: Vec<f32> = Vec::new();
    let mut gpu_samples: Vec<f32> = Vec::new();
    let mut max_vram_pct: u64 = 0;
    let mut vram_pf: Option<crate::ue5_boost_stoch::Ue5ThermalVramParticleFilter> = None;
    let mut pf_stream = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_vram_pf");
    for t in 0..ticks.max(1) {
        if WATCH_STOP.load(Ordering::SeqCst) {
            let _ = writeln!(out, "WUKONG_GOV|interrupted=true");
            break;
        }
        let dt_secs = last_tick
            .map(|lt| lt.elapsed().as_secs_f32().clamp(0.25, 30.0))
            .unwrap_or(iv as f32 / 1000.0);
        last_tick = Some(Instant::now());
        let (pid, phase, ok) = govern_wukong_once(audit, &mut prev_io, dt_secs);
        let mut tel_note = String::new();
        #[cfg(windows)]
        if let Some(p) = pid {
            let (fps, gpu3d) = win_proc::sample_live_wb_dwm_fps_and_gpu3d(p);
            if fps >= 10.0 && fps <= 540.0 {
                if phase == WukongPhase::Gameplay {
                    fps_samples.push(fps);
                }
                let _ = write!(tel_note, "|fps={fps:.1}");
            }
            if gpu3d > 0.0 {
                if phase == WukongPhase::Gameplay {
                    gpu_samples.push(gpu3d);
                }
                let _ = write!(tel_note, "|gpu3d={gpu3d:.1}%");
            }
            if phase == WukongPhase::Gameplay && gpu3d >= 80.0 && fps >= 10.0 && fps <= 540.0 {
                if early_fps_n < 3 {
                    early_fps_sum += fps;
                    early_fps_n += 1;
                } else {
                    if late_fps_window.len() == 4 {
                        late_fps_window.pop_front();
                    }
                    late_fps_window.push_back(fps);
                    let early_avg = early_fps_sum / early_fps_n as f32;
                    if !thermal_drift_warned
                        && watch_started.elapsed() >= Duration::from_secs(45)
                        && late_fps_window.len() >= 4
                    {
                        let late_avg = late_fps_window.iter().sum::<f32>() / late_fps_window.len() as f32;
                        if late_avg < early_avg * 0.90 {
                            thermal_drift_warned = true;
                            let _ = write!(tel_note, "|THERMAL_DRIFT_WARN({early_avg:.1}->{late_avg:.1})");
                        }
                    }
                }
            }
        }
        #[cfg(windows)]
        if pid.is_some() && timer_guard.is_none() {
            timer_guard = Some(crate::ue5_boost_stoch::RaiiPrecisionPacer::acquire());
        } else if pid.is_none() && timer_guard.is_some() {
            timer_guard = None;
        }
        #[cfg(windows)]
        if let Some(ref pg) = timer_guard {
            let _ = write!(tel_note, "|timer_us={}|mmcss={}", pg.resolution_us(), pg.mmcss_active());
        }
        let st_now = ft_pacer.stats();
        if st_now.samples >= 5 {
            let _ = write!(
                tel_note,
                "|p01={:.1}|p001={:.1}|max_ms={:.1}|stutter={:.1}%",
                st_now.p01_low_fps, st_now.p001_low_fps, st_now.max_ms, st_now.stutter_pct
            );
        }
        if phase == WukongPhase::LoadingBurst {
            // Skip active pre-warming during LoadingBurst to avoid contending with Wukong's own disk I/O.
            let _ = &mut last_burst_warm;
        }
        #[cfg(windows)]
        if pid.is_some() && !helpers_lowered {
            win_proc::yield_background_helpers(true);
            helpers_lowered = true;
        } else if pid.is_none() && helpers_lowered {
            win_proc::yield_background_helpers(false);
            helpers_lowered = false;
        }
        let (budget, used) = query_live_vram_pressure(audit.selected_gpu_idx);
        let pct = if !audit.is_integrated && audit.vram_mb > 0 && budget > 0 {
            let est_used = audit.vram_mb.saturating_sub(budget).max(used);
            ((est_used * 100) / audit.vram_mb).min(100)
        } else if audit.is_integrated && used == 0 {
            let (mem_load_pct, avail_ram, tot_ram) = sample_memory_stats();
            if tot_ram > 0 && avail_ram > 0 {
                ((tot_ram.saturating_sub(avail_ram) * 100) / tot_ram).min(100)
            } else if mem_load_pct > 0 {
                (mem_load_pct as u64).min(100)
            } else if budget > 0 {
                ((used * 100) / budget).min(100)
            } else {
                0
            }
        } else if budget > 0 {
            ((used * 100) / budget).min(100)
        } else {
            0
        };
        max_vram_pct = max_vram_pct.max(pct);
        let (_, pred_p95, spill_pred) = if budget > 0 {
            let pf = vram_pf.get_or_insert_with(|| crate::ue5_boost_stoch::Ue5ThermalVramParticleFilter::new(pct as f64));
            pf.update(pct as f64, &mut pf_stream)
        } else {
            (pct as f64, pct as f64, false)
        };
        let warn = if pct >= 90 {
            "|VRAM_PRESSURE_WARN".to_string()
        } else if spill_pred {
            format!("|VRAM_SPILL_PREDICTED(p95={pred_p95:.0}%)")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "WUKONG_GOV|tick={t}|pid={}|phase={}|ok={ok}|vram_avail={budget}MB|vram_est={pct}%|etw={}{tel_note}{warn}|cpu_sets={ok}",
            pid.map(|p| p.to_string()).unwrap_or_else(|| "none".to_string()), phase.label(), etw_probe.status()
        );
        if t + 1 < ticks {
            let mut rem = Duration::from_millis(iv);
            let step = Duration::from_millis(100);
            while !rem.is_zero() && !WATCH_STOP.load(Ordering::SeqCst) {
                let sl = rem.min(step);
                std::thread::sleep(sl);
                rem = rem.saturating_sub(sl);
                #[cfg(windows)]
                if let Some(p) = pid {
                    if phase == WukongPhase::Gameplay {
                        if let Some((df, dt)) = win_proc::sample_live_wb_dwm_burst(p) {
                            ft_pacer.push_dwm_burst(df, dt);
                        }
                    }
                }
            }
        }
    }
    if fps_samples.len() >= 3 {
        fps_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let avg: f32 = fps_samples.iter().sum::<f32>() / fps_samples.len() as f32;
        let p01_ring = ft_pacer.stats();
        let p01 = if p01_ring.samples >= 5 { p01_ring.p01_low_fps } else { fps_samples[0] };
        let avg_gpu = if gpu_samples.is_empty() { 0.0 } else { gpu_samples.iter().sum::<f32>() / gpu_samples.len() as f32 };
        if let Some(rec) = evaluate_wb_physics_jitter_hint(avg, p01, avg_gpu, audit.logical_cores, plan.chaos_async_physics) {
            let _ = writeln!(
                out,
                "WUKONG_PHYS_HINT|cpu_bound_jitter|p01={p01:.1}|avg={avg:.1}|gpu3d={avg_gpu:.1}%|recommend={rec}"
            );
        }
        if let Some(rec) = evaluate_wb_render_bottleneck_hint(avg, p01, avg_gpu, max_vram_pct, plan.fps_cap, plan.lumen_solved_lvl, plan.scale_pct) {
            let _ = writeln!(
                out,
                "WUKONG_RENDER_HINT|gpu_or_vram_bound|p01={p01:.1}|avg={avg:.1}|gpu3d={avg_gpu:.1}%|vram_peak={max_vram_pct}%|recommend={rec}"
            );
        }
        let dwm_bypass_suspect = avg < 20.0
            || (avg - plan.display_hz as f32).abs() < 1.5;
        let fps_capped = plan.fps_cap > 0 && avg >= plan.fps_cap as f32 * 0.95;
        let gpu_bound = !gpu_samples.is_empty() && avg_gpu >= 70.0;
        if gpu_bound && !dwm_bypass_suspect {
            if !fps_capped {
                let prior_mul = audit.session_calib.as_ref().map(|c| c.fps_calib_factor.clamp(0.55, 1.75)).unwrap_or(1.0);
                let uncalib_ref = (plan.est_base_fps / prior_mul).max(15.0);
                let raw_factor = (avg / uncalib_ref).clamp(0.55, 1.75);
                let new_factor = if audit.session_calib.is_some() {
                    (prior_mul * 0.75 + raw_factor * 0.25).clamp(0.55, 1.75)
                } else {
                    raw_factor
                };
                let _ = save_wb_session_calib(&WbSessionCalib {
                    gpu_name: audit.gpu_name.clone(),
                    avg_fps: avg,
                    p01_low_fps: p01,
                    gpu_util_pct: avg_gpu,
                    fps_calib_factor: new_factor,
                    samples: fps_samples.len() as u32,
                });
            }
            let hz_ref = plan.display_hz.clamp(30.0, 360.0);
            let feat8 = crate::ue5_boost_stoch::ue5_bandit_feat8(
                max_vram_pct as f64,
                avg_gpu as f64,
                avg as f64,
                p01 as f64,
                hz_ref,
                u32::from(max_vram_pct >= 92),
                audit.is_integrated,
                (audit.ram_mb as f64) / 1024.0,
            );
            let reward = if p01_ring.samples >= 5 {
                p01_ring.smoothness_reward(hz_ref, max_vram_pct >= 92)
            } else {
                0.50 * (p01 as f64 / hz_ref).clamp(0.0, 1.0)
                    + 0.35 * (avg as f64 / hz_ref).clamp(0.0, 1.0)
                    + 0.15 * if max_vram_pct >= 92 { 0.0 } else { 1.0 }
            };
            let rollback = max_vram_pct >= 92 || reward < 0.38;
            crate::ue5_boost_stoch::record_ue5_session_bandit_active_arm("wukong", &feat8, reward, rollback);
        } else if dwm_bypass_suspect {
            let _ = writeln!(out, "WUKONG_CALIB|skipped=dwm_bypass_or_vsync|avg_fps={avg:.1}|hz={:.1}", plan.display_hz);
        } else {
            let _ = writeln!(out, "WUKONG_CALIB|skipped=cpu_bound|avg_gpu3d={avg_gpu:.1}%|avg_fps={avg:.1}");
        }
    }
    #[cfg(windows)]
    if helpers_lowered { win_proc::yield_background_helpers(false); }
    #[cfg(windows)]
    drop(timer_guard);
    drop(etw_probe);
    let _ = (helpers_lowered, early_fps_sum, early_fps_n, late_fps_window, thermal_drift_warned);
    out
}

pub fn watch_wukong_session_for_plan(audit: &WukongHostAudit, plan: &WukongBoostPlan, ticks: usize, interval_ms: u64) -> String {
    watch_wukong_session_with_etw(audit, plan, ticks, interval_ms, false)
}

pub fn watch_wukong_session(audit: &WukongHostAudit, ticks: usize, interval_ms: u64) -> String {
    let plan = solve_wukong_boost_plan_opts(audit, &WbSolveOpts::default());
    watch_wukong_session_for_plan(audit, &plan, ticks, interval_ms)
}

pub fn sample_shannon_entropy(bytes: &[u8]) -> f32 {
    if bytes.is_empty() { return 0.0; }
    let slice = if bytes.len() > 65_536 { &bytes[..65_536] } else { bytes };
    let mut hist = [0u32; 256];
    for &b in slice { hist[b as usize] += 1; }
    let n = slice.len() as f32;
    let mut h = 0.0f32;
    for &c in &hist {
        if c > 0 { let p = c as f32 / n; h -= p * p.log2(); }
    }
    h
}

fn scan_wb_saved_storage_safe(root: &Path, audit: &mut WukongStorageAudit, depth: usize, buf: &mut [u8]) {
    if depth == 0 || audit.files_scanned >= 2_000 { return; }
    let Ok(rd) = fs::read_dir(root) else { return };
    for ent in rd.flatten() {
        if audit.files_scanned >= 2_000 { break; }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        if ft.is_dir() { scan_wb_saved_storage_safe(&p, audit, depth - 1, buf); continue; }
        let Ok(md) = ent.metadata() else { continue };
        let sz_mb = md.len() as f64 / (1024.0 * 1024.0);
        audit.files_scanned += 1;
        audit.saved_total_mb += sz_mb;
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext == "pak" || ext == "ucas" || ext == "utoc" { audit.pak_files_protected += 1; continue; }
        if ext == "upipelinecache" || ext == "ushaderprecache" { audit.pso_cache_mb += sz_mb; }
        let pl = p.to_string_lossy().to_ascii_lowercase();
        if pl.contains("\\logs\\") || pl.contains("\\crashes\\") || ext == "log" || ext == "dmp" { audit.logs_and_crashes_mb += sz_mb; }
        if md.len() >= 16_384 && matches!(ext.as_str(), "log" | "txt" | "ini" | "dmp") {
            if let Ok(mut f) = fs::File::open(&p) {
                if let Ok(n) = f.read(buf) {
                    if n > 0 {
                        let h = sample_shannon_entropy(&buf[..n]);
                        if h < 6.2 { audit.est_compressible_mb += sz_mb * ((8.0 - h as f64) / 8.0).clamp(0.15, 0.78); }
                    }
                }
            }
        }
    }
}

pub fn audit_wukong_storage_efficiency(audit: &WukongHostAudit) -> WukongStorageAudit {
    let mut out = WukongStorageAudit::default();
    let mut buf = vec![0u8; 65_536];
    if let Some(saved) = wb_saved_dir_from_config(&audit.config_dir) {
        if saved.is_dir() { scan_wb_saved_storage_safe(saved, &mut out, 4, &mut buf); }
    }
    if let Some(paks) = &audit.paks_dir {
        if let Ok(rd) = fs::read_dir(paks) {
            for ent in rd.flatten() {
                if let Ok(ft) = ent.file_type() {
                    if !ft.is_symlink() && ft.is_file() {
                        let ext = ent.path().extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                        if ext == "pak" || ext == "ucas" || ext == "utoc" { out.pak_files_protected += 1; }
                    }
                }
            }
        }
    }
    out
}

pub fn format_wukong_storage_audit(s: &WukongStorageAudit) -> String {
    format!(
        "WUKONG_STORAGE|files={}|saved_mb={:.2}|pso_mb={:.2}|logs_crashes_mb={:.2}|est_compressible_mb={:.2}|protected_paks={}\n",
        s.files_scanned, s.saved_total_mb, s.pso_cache_mb, s.logs_and_crashes_mb, s.est_compressible_mb, s.pak_files_protected
    )
}

#[cfg(windows)]
fn wb_shell_open_uri(uri: &str) -> bool {
    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: isize,
            op: *const u16,
            file: *const u16,
            params: *const u16,
            dir: *const u16,
            show_cmd: i32,
        ) -> isize;
    }
    let op_w: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
    let uri_w: Vec<u16> = uri.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        ShellExecuteW(0, op_w.as_ptr(), uri_w.as_ptr(), std::ptr::null(), std::ptr::null(), 1) > 32
    }
}

/// Two-stage overlapped "Warm-While-Booting" launcher with explicit budget override.
pub fn launch_wukong_boosted_parallel_opts(
    audit: &WukongHostAudit,
    mode: WukongBoostMode,
    no_prewarm: bool,
    wait_stage2: bool,
    budget_mb_override: Option<u64>,
) -> Result<String, String> {
    let s1 = if no_prewarm {
        WukongPrewarmReport::default()
    } else {
        prewarm_wukong_stage1_critical(audit)
    };
    let prefer_uri = matches!(audit.storefront, "Steam" | "Epic Games") && !audit.launch_uri.is_empty();
    let launched = (|| -> Result<String, String> {
        if prefer_uri {
            #[cfg(windows)]
            {
                if wb_shell_open_uri(&audit.launch_uri) {
                    Ok(audit.launch_uri.clone())
                } else if let Some(exe) = &audit.game_exe {
                    std::process::Command::new(exe)
                        .current_dir(exe.parent().unwrap_or_else(|| Path::new(".")))
                        .spawn().map_err(|e| format!("launch {}: {e}", exe.display()))?;
                    Ok(exe.display().to_string())
                } else { Err("Wukong launcher URI and exe failed".to_string()) }
            }
            #[cfg(not(windows))] { Err("Wukong launch requires Windows".to_string()) }
        } else if let Some(exe) = &audit.game_exe {
            std::process::Command::new(exe)
                .current_dir(exe.parent().unwrap_or_else(|| Path::new(".")))
                .spawn().map_err(|e| format!("launch {}: {e}", exe.display()))?;
            Ok(exe.display().to_string())
        } else if !audit.launch_uri.is_empty() {
            #[cfg(windows)]
            {
                if wb_shell_open_uri(&audit.launch_uri) {
                    Ok(audit.launch_uri.clone())
                } else {
                    Err(format!("URI launch failed: {}", audit.launch_uri))
                }
            }
            #[cfg(not(windows))] { Err("Wukong executable not found".to_string()) }
        } else {
            Err("Wukong install not found — pass --game-dir=<path> or launch via Steam/Epic".to_string())
        }
    })()?;
    if !no_prewarm {
        if wait_stage2 {
            let audit_bg = audit.clone();
            let s2 = std::thread::spawn(move || prewarm_wukong_caches(&audit_bg, budget_mb_override))
                .join()
                .unwrap_or_default();
            return Ok(format!(
                "LAUNCH_OK|mode={}|target={launched}|stage1={:.1}MB/{:.0}ms|stage2={:.1}MB/{:.0}ms|parallel=true",
                mode.label(), s1.warmed_mb, s1.elapsed_ms, s2.warmed_mb, s2.elapsed_ms
            ));
        }
        // Spawn a detached child `prewarm` process so Stage-2 survives parent CLI exit.
        let mut spawned_detached = false;
        #[cfg(windows)]
        if let Ok(self_exe) = std::env::current_exe() {
            use std::os::windows::process::CommandExt as _;
            use std::process::Stdio;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let mut cmd = std::process::Command::new(self_exe);
            cmd.arg("prewarm").arg("--quiet");
            cmd.arg(format!("--config-dir={}", audit.config_dir.display()));
            if let Some(gr) = &audit.game_root {
                cmd.arg(format!("--game-dir={}", gr.display()));
            }
            cmd.arg(format!("--gpu={}", audit.selected_gpu_idx));
            if let Some(bmb) = budget_mb_override {
                cmd.arg(format!("--budget-mb={bmb}"));
            }
            cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            cmd.creation_flags(CREATE_NO_WINDOW);
            spawned_detached = cmd.spawn().is_ok();
        }
        if !spawned_detached {
            let audit_bg = audit.clone();
            let _ = std::thread::spawn(move || prewarm_wukong_caches(&audit_bg, budget_mb_override));
        }
    }
    Ok(format!(
        "LAUNCH_OK|mode={}|target={launched}|stage1={:.1}MB/{:.0}ms|no_prewarm={no_prewarm}|parallel=true",
        mode.label(), s1.warmed_mb, s1.elapsed_ms
    ))
}

pub fn launch_wukong_boosted_parallel(
    audit: &WukongHostAudit,
    mode: WukongBoostMode,
    no_prewarm: bool,
    wait_stage2: bool,
) -> Result<String, String> {
    launch_wukong_boosted_parallel_opts(audit, mode, no_prewarm, wait_stage2, None)
}

pub fn launch_wukong_boosted(audit: &WukongHostAudit, mode: WukongBoostMode) -> Result<String, String> {
    launch_wukong_boosted_parallel(audit, mode, false, false)
}

fn wb_ps_escape(s: &str) -> String {
    let stripped = s
        .strip_prefix(r"\\?\UNC\")
        .map(|r| format!(r"\\{r}"))
        .or_else(|| s.strip_prefix(r"\\?\").map(|r| r.to_string()))
        .unwrap_or_else(|| s.to_string());
    let mut out = String::with_capacity(stripped.len() + 8);
    for ch in stripped.chars() {
        if matches!(ch, '\r' | '\n') { continue; }
        if matches!(ch, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            out.push(ch);
        }
        out.push(ch);
    }
    out
}

pub fn is_wb_critical_thread_name(name: &str) -> bool {
    let lo = name.to_ascii_lowercase();
    lo.contains("gamethread")
        || lo.contains("renderthread")
        || lo.contains("rhithread")
        || lo.contains("chaosphysics")
        || lo.contains("physicsthread")
        || lo.contains("clothtask")
        || lo.contains("foregroundworker")
}

/// Returns `true` for dedicated Chaos/physics threads eligible for `THREAD_PRIORITY_ABOVE_NORMAL` in Gameplay.
pub fn is_wb_physics_priority_thread(name: &str) -> bool {
    let lo = name.to_ascii_lowercase();
    lo.contains("chaosphysics") || lo.contains("physicsthread")
}

/// Emits a physics CLI tuning recommendation when CPU-bound (`GPU3D < 70%`) with sharp 1% low jitter.
pub fn evaluate_wb_physics_jitter_hint(
    avg_fps: f32,
    p01_fps: f32,
    avg_gpu3d: f32,
    logical_cores: usize,
    async_phys_on: bool,
) -> Option<&'static str> {
    if avg_gpu3d > 0.0 && avg_gpu3d < 70.0 && avg_fps >= 20.0 && p01_fps < avg_fps * 0.72 {
        if logical_cores >= 8 && !async_phys_on {
            Some("--async-physics=on")
        } else {
            Some("--physics=compact")
        }
    } else {
        None
    }
}

/// Emits a render/VRAM CLI tuning recommendation when GPU- or VRAM-bound during Gameplay.
pub fn evaluate_wb_render_bottleneck_hint(
    avg_fps: f32,
    p01_fps: f32,
    avg_gpu3d: f32,
    vram_pct: u64,
    fps_cap: u32,
    lumen_lvl: u8,
    scale_pct: u32,
) -> Option<&'static str> {
    if vram_pct >= 92 {
        return Some("--lumen=perf --bias=perf");
    }
    if avg_gpu3d >= 88.0 && avg_fps >= 10.0 && avg_fps < (fps_cap as f32) * 0.85 {
        return Some(if lumen_lvl >= 2 {
            "--lumen=balanced"
        } else if scale_pct > 56 {
            "--bias=perf"
        } else {
            "--fog=off --lumen=perf"
        });
    }
    if avg_gpu3d >= 85.0 && avg_fps >= 20.0 && p01_fps < avg_fps * 0.70 {
        return Some("--fast-load --lumen=balanced");
    }
    None
}

pub fn export_wukong_defender_script(out_dir: &Path, audit: &WukongHostAudit) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let script_path = out_dir.join("add_wukong_defender_exclusions.ps1");
    let mut paths: Vec<String> = Vec::new();
    let mut push_uniq = |p: &Path| {
        let s = p.display().to_string();
        if !s.is_empty() && !paths.iter().any(|e| e.eq_ignore_ascii_case(&s)) {
            paths.push(s);
        }
    };
    if let Some(root) = &audit.game_root { push_uniq(root); }
    if let Some(saved) = wb_saved_dir_from_config(&audit.config_dir) { push_uniq(saved); }
    for sc in &audit.shader_cache_dirs { push_uniq(sc); }

    let mut body = format!(
        "\u{feff}param([switch]$Revert)\r\n\
         # WukongBoost v{WUKONG_BOOST_VERSION} - Auditable Reversible Windows Defender Exclusion Script\r\n\
         $ErrorActionPreference = 'Continue'\r\n\
         $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\r\n\
         if (-not $isAdmin) {{ Write-Error 'Run this script in an elevated (Administrator) PowerShell window.'; exit 1 }}\r\n\
         if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) {{ Write-Warning 'Windows Defender PowerShell module not present (LTSC/Server or 3rd-party AV).'; exit 0 }}\r\n\
         $paths = @(\r\n"
    );
    for p in &paths {
        body.push_str(&format!("  '{}'\r\n", wb_ps_escape(p)));
    }
    body.push_str(
        ")\r\n\
         $hadErr = $false\r\n\
         foreach ($p in $paths) {\r\n\
           try {\r\n\
             if ($Revert) { Remove-MpPreference -ExclusionPath $p -ErrorAction Stop }\r\n\
             else { Add-MpPreference -ExclusionPath $p -ErrorAction Stop }\r\n\
           } catch { $hadErr = $true }\r\n\
         }\r\n\
         try {\r\n\
           if ($Revert) { Remove-MpPreference -ExclusionProcess 'b1-Win64-Shipping.exe' -ErrorAction Stop }\r\n\
           else { Add-MpPreference -ExclusionProcess 'b1-Win64-Shipping.exe' -ErrorAction Stop }\r\n\
         } catch { $hadErr = $true }\r\n\
         if ($hadErr) { Write-Warning 'Some Defender exclusions failed (Tamper Protection or 3rd-party AV may be active).' } else { Write-Output 'Done.' }\r\n"
    );
    write_atomic_str(&script_path, &body)?;
    Ok(script_path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_and_prewarm_budget_and_affinity_logic() {
        let text = b"Black Myth Wukong UE5 Cinematic Software Lumen TSR ".repeat(64);
        assert!(sample_shannon_entropy(&text) < 5.0);
        assert_eq!(recommended_prewarm_budget_mb(8_192, None), 384);
        assert_eq!(recommended_prewarm_budget_mb(16_384, None), 1_024);
        assert_eq!(select_wb_gameplay_affinity(true, 0xFF, false, 0, 2, 128), None);
        assert_eq!(select_wb_gameplay_affinity(false, 0, true, 0x00FF, 1, 32), Some(0x00FF));
        // 2P+8E ultrabook (only 4 P-threads) must NOT starve UE5
        assert_eq!(select_wb_gameplay_affinity(true, 0x0F, false, 0, 1, 12), Some((1usize << 12) - 1));
        // 4P+4E+ (8+ P-threads) safely pins P-cores
        assert_eq!(select_wb_gameplay_affinity(true, 0xFF, false, 0, 1, 16), Some(0xFF));
    }

    #[test]
    fn storage_audit_and_defender_script_work() {
        let dir = std::env::temp_dir().join(format!("wb_v11_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let logs = dir.join("Saved").join("Logs");
        let cfg = dir.join("Saved").join("Config").join("Windows");
        fs::create_dir_all(&logs).expect("mkdir logs");
        fs::create_dir_all(&cfg).expect("mkdir cfg");
        fs::write(logs.join("b1.log"), vec![b'A'; 32_768]).expect("write log");
        let audit = WukongHostAudit {
            game_root: Some(PathBuf::from("D:\\Bob's Games\\BlackMythWukong")),
            config_dir: cfg, ..Default::default()
        };
        let st = audit_wukong_storage_efficiency(&audit);
        assert!(st.logs_and_crashes_mb > 0.02 && st.est_compressible_mb > 0.01);
        let sp = export_wukong_defender_script(&dir, &audit).expect("export");
        let content = fs::read_to_string(&sp).expect("read");
        assert!(content.starts_with('\u{feff}') && content.contains("Bob''s Games"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prewarm_dedup_and_shader_priority_order() {
        let files = vec![
            (PathBuf::from("D:\\Paks\\huge.utoc"), 50_000_000),
            (PathBuf::from("C:\\Saved\\b1.upipelinecache"), 1_000_000),
            (PathBuf::from("c:\\saved\\b1.UPipelineCache"), 1_000_000),
            (PathBuf::from("C:\\NV\\dxc.nvph"), 4_000_000),
        ];
        let ranked = rank_and_dedup_wb_prewarm_files(files);
        assert_eq!(ranked.len(), 3);
        assert!(ranked[0].0.to_string_lossy().ends_with("dxc.nvph"));
        assert!(ranked[1].0.to_string_lossy().ends_with("b1.upipelinecache"));
        assert!(ranked[2].0.to_string_lossy().ends_with("huge.utoc"));
    }

    #[test]
    fn v310_live_ram_budget_and_pdh_pid_parser() {
        assert_eq!(recommended_wb_prewarm_budget_mb_live(32_768, 1_024, None), 256);
        assert_eq!(recommended_wb_prewarm_budget_mb_live(32_768, 256, None), 128);
        assert_eq!(recommended_wb_prewarm_budget_mb_live(16_384, 8_192, None), 1_024);
        assert_eq!(
            parse_wb_pdh_gpu_engine_pid("\\\\PC\\GPU Engine(pid_12345_luid_0x00000000_0x00010a2f_phys_0_eng_0_engtype_3D)\\Utilization Percentage"),
            Some(12345)
        );
        assert_eq!(parse_wb_pdh_gpu_engine_pid("no_pid_here"), None);
    }

    #[test]
    fn v320_critical_thread_name_filter() {
        for ok_name in [
            "GameThread", "RenderThread 1", "RHIThread", "ChaosPhysicsThread",
            "PhysicsThread", "ClothTaskWorker", "ForegroundWorker #0",
        ] {
            assert!(is_wb_critical_thread_name(ok_name), "expected critical: {ok_name}");
        }
        for skip_name in ["BackgroundWorker", "AudioMixer", "HTTPThread", "Telemetry"] {
            assert!(!is_wb_critical_thread_name(skip_name), "unexpected critical: {skip_name}");
        }
    }

    #[test]
    fn v330_physics_thread_priority_and_jitter_hint() {
        assert!(is_wb_physics_priority_thread("ChaosPhysicsThread"));
        assert!(is_wb_physics_priority_thread("PhysicsThread"));
        assert!(!is_wb_physics_priority_thread("ClothTaskWorker"));
        assert!(!is_wb_physics_priority_thread("RenderThread 1"));
        assert_eq!(evaluate_wb_physics_jitter_hint(90.0, 55.0, 52.0, 16, false), Some("--async-physics=on"));
        assert_eq!(evaluate_wb_physics_jitter_hint(90.0, 55.0, 52.0, 16, true), Some("--physics=compact"));
        assert_eq!(evaluate_wb_physics_jitter_hint(90.0, 55.0, 52.0, 6, false), Some("--physics=compact"));
        assert_eq!(evaluate_wb_physics_jitter_hint(90.0, 55.0, 92.0, 16, false), None);
        assert_eq!(evaluate_wb_physics_jitter_hint(90.0, 78.0, 52.0, 16, false), None);
    }

    #[test]
    fn v340_render_bottleneck_hint_evaluation() {
        assert_eq!(evaluate_wb_render_bottleneck_hint(60.0, 55.0, 70.0, 94, 60, 1, 62), Some("--lumen=perf --bias=perf"));
        assert_eq!(evaluate_wb_render_bottleneck_hint(45.0, 40.0, 95.0, 75, 60, 2, 62), Some("--lumen=balanced"));
        assert_eq!(evaluate_wb_render_bottleneck_hint(45.0, 40.0, 95.0, 75, 60, 1, 62), Some("--bias=perf"));
        assert_eq!(evaluate_wb_render_bottleneck_hint(45.0, 40.0, 95.0, 75, 60, 1, 56), Some("--fog=off --lumen=perf"));
        assert_eq!(evaluate_wb_render_bottleneck_hint(58.0, 35.0, 90.0, 75, 60, 1, 56), Some("--fast-load --lumen=balanced"));
        assert_eq!(evaluate_wb_render_bottleneck_hint(58.0, 52.0, 90.0, 75, 60, 1, 56), None);
    }

    #[test]
    fn v350_ps_escape_curly_quotes_and_crlf_defender_script() {
        assert_eq!(wb_ps_quote_check("D:\\John\u{2019}s Games"), "D:\\John\u{2019}\u{2019}s Games");
        assert_eq!(wb_ps_quote_check("D:\\Bob's Games"), "D:\\Bob''s Games");
        assert!(!wb_ps_quote_check("D:\\Line1\r\nLine2").contains('\n'));
    }

    fn wb_ps_quote_check(s: &str) -> String { wb_ps_escape(s) }

    #[test]
    fn v360_saved_dir_guard_defender_trycatch_and_io_burst_safety() {
        assert!(wb_saved_dir_from_config(Path::new(r"C:\Users\Alice\AppData\Local\b1\Saved\Config\Windows")).is_some());
        assert!(wb_saved_dir_from_config(Path::new(r"C:\Users\Alice\Desktop\WukongCfg")).is_none());

        let dir = std::env::temp_dir().join(format!("wb_v360_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let a = WukongHostAudit { config_dir: PathBuf::from(r"C:\Users\Alice\Desktop\WukongCfg"), ..Default::default() };
        let sp = export_wukong_defender_script(&dir, &a).expect("def");
        let txt = fs::read_to_string(sp).expect("read");
        assert!(!txt.contains(r"C:\Users\Alice"), "custom config-dir leaked user profile into Defender exclusion!\n{txt}");
        assert!(txt.contains("Get-Command Add-MpPreference") && txt.contains("catch { $hadErr = $true }"));
        let _ = fs::remove_dir_all(&dir);
    }
}

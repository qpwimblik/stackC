//! WukongBoost v2.3.0 — Parallel `QD=6` Win32 `PrefetchVirtualMemory` Pre-Warmer,
//! 2-Phase Loading-Burst vs Gameplay Governor (AMD 3D V-Cache CCD, >64-Thread Guard,
//! On-Demand RAII 1 ms Timer, EcoQoS Restore, Live VRAM Pressure Watchdog), Graceful `--stop-gui`
//! Helper, Multi-Storefront Launcher & Bounded Storage/Defender Tools.
//!
//! Zero external crates, zero `LoadLibrary` leaks, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! `fan_out = 4`: `crate::deep_hw`, `crate::deep_io`, `crate::wukong_boost_core`, `crate::wukong_boost_hw`.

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
use crate::wukong_boost_core::{WukongBoostMode, WukongHostAudit};
use crate::wukong_boost_hw::query_live_vram_pressure;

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
    out
}

pub fn prewarm_wukong_caches(audit: &WukongHostAudit, budget_mb_override: Option<u64>) -> WukongPrewarmReport {
    let t0 = Instant::now();
    let budget_mb = recommended_prewarm_budget_mb(audit.ram_mb, budget_mb_override);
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

    let next_idx = AtomicUsize::new(0);
    let warmed_bytes = AtomicU64::new(0);
    let warmed_files = AtomicUsize::new(0);
    let api_hits = AtomicUsize::new(0);
    let workers = queue.len().clamp(1, 6);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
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
    use std::sync::OnceLock;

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
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Process32FirstW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn TerminateProcess(proc_h: *mut c_void, code: u32) -> i32;
        fn WaitForSingleObject(h: *mut c_void, ms: u32) -> u32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn SetPriorityClass(proc_h: *mut c_void, prio: u32) -> i32;
        fn SetProcessAffinityMask(proc_h: *mut c_void, mask: usize) -> i32;
        fn GetProcessIoCounters(proc_h: *mut c_void, io: *mut IoCounters) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumWindows(cb: Option<unsafe extern "system" fn(*mut c_void, isize) -> i32>, lp: isize) -> i32;
        fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
        fn PostMessageW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> i32;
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
            if PostMessageW(hwnd, WM_CLOSE, 0, 0) != 0 {
                (*ctx).posted = true;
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
        find_pids_by_name(&["b1-win64-shipping.exe", "b1.exe"]).into_iter().next()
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
        static K32: OnceLock<isize> = OnceLock::new();
        let m = *K32.get_or_init(|| unsafe { LoadLibraryA(c"kernel32.dll".as_ptr().cast()) });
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

    fn wb_winmm_handle() -> isize {
        static MOD: OnceLock<isize> = OnceLock::new();
        *MOD.get_or_init(|| unsafe { LoadLibraryA(c"winmm.dll".as_ptr().cast()) })
    }

    pub struct WbTimerResGuard { active: bool }
    impl WbTimerResGuard {
        pub fn acquire() -> Self {
            let h = wb_winmm_handle();
            if h == 0 { return Self { active: false }; }
            unsafe {
                let p = GetProcAddress(h, c"timeBeginPeriod".as_ptr().cast());
                if p.is_null() { return Self { active: false }; }
                // SAFETY: `p` is a verified non-null `timeBeginPeriod` symbol from `winmm.dll`.
                let f: unsafe extern "system" fn(u32) -> u32 = std::mem::transmute_copy(&p);
                Self { active: f(1) == 0 }
            }
        }
    }
    impl Drop for WbTimerResGuard {
        fn drop(&mut self) {
            if !self.active { return; }
            let h = wb_winmm_handle();
            if h != 0 {
                unsafe {
                    let p = GetProcAddress(h, c"timeEndPeriod".as_ptr().cast());
                    if !p.is_null() {
                        // SAFETY: `p` is a verified non-null `timeEndPeriod` symbol from `winmm.dll`.
                        let f: unsafe extern "system" fn(u32) -> u32 = std::mem::transmute_copy(&p);
                        let _ = f(1);
                    }
                }
            }
        }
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
            let rate_mb_s = if io_ok {
                let prev = prev_io_bytes.replace(cur_bytes).unwrap_or(cur_bytes);
                (cur_bytes.saturating_sub(prev) as f32 / (1024.0 * 1024.0)) / dt_secs.max(0.25)
            } else { 0.0 };
            let phase = if rate_mb_s >= 45.0 { WukongPhase::LoadingBurst } else { WukongPhase::Gameplay };
            let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(audit.topology.physical_cores.max(1));
            let all_mask: usize = if logical >= 64 { usize::MAX } else { (1usize << logical.max(1)) - 1 };
            let (prio, aff_opt) = match phase {
                WukongPhase::LoadingBurst => (
                    ABOVE_NORMAL_PRIORITY_CLASS,
                    if audit.sys_env.processor_groups > 1 { None } else { Some(all_mask) },
                ),
                WukongPhase::Gameplay => (
                    HIGH_PRIORITY_CLASS,
                    select_wb_gameplay_affinity(
                        audit.topology.is_hybrid, audit.topology.p_core_mask,
                        audit.sys_env.has_asymmetric_l3, audit.sys_env.vcache_ccd_mask,
                        audit.sys_env.processor_groups, logical,
                    ),
                ),
                WukongPhase::NotRunning => (ABOVE_NORMAL_PRIORITY_CLASS, None),
            };
            let p_ok = SetPriorityClass(h, prio) != 0;
            let _ = set_wb_eco_qos(h, WbEcoQosMode::ForceDisable); // Prevent Windows 11 EcoQoS throttling on Wukong
            let a_ok = match aff_opt {
                Some(m) => SetProcessAffinityMask(h, m) != 0,
                None => true,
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

pub fn watch_wukong_session(audit: &WukongHostAudit, ticks: usize, interval_ms: u64) -> String {
    let mut prev_io: Option<u64> = None;
    let mut out = String::new();
    let iv = interval_ms.clamp(250, 10_000);
    #[cfg(windows)]
    let mut timer_guard: Option<win_proc::WbTimerResGuard> = None;
    let mut helpers_lowered = false;
    let mut last_burst_warm: Option<Instant> = None;
    let mut last_tick: Option<Instant> = None;
    for t in 0..ticks.max(1) {
        let dt_secs = last_tick
            .map(|lt| lt.elapsed().as_secs_f32().clamp(0.25, 30.0))
            .unwrap_or(iv as f32 / 1000.0);
        last_tick = Some(Instant::now());
        let (pid, phase, ok) = govern_wukong_once(audit, &mut prev_io, dt_secs);
        #[cfg(windows)]
        if pid.is_some() && timer_guard.is_none() {
            timer_guard = Some(win_proc::WbTimerResGuard::acquire());
        } else if pid.is_none() && timer_guard.is_some() {
            timer_guard = None;
        }
        if phase == WukongPhase::LoadingBurst {
            let can_warm = last_burst_warm.map(|i| i.elapsed().as_secs() >= 60).unwrap_or(true);
            if can_warm {
                let _ = prewarm_wukong_caches(audit, Some(128));
                last_burst_warm = Some(Instant::now());
            }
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
        let pct = if budget > 0 { (used * 100) / budget } else { 0 };
        let warn = if pct >= 90 { "|VRAM_PRESSURE_WARN" } else { "" };
        let _ = writeln!(
            out,
            "WUKONG_GOV|tick={t}|pid={}|phase={}|ok={ok}|vram={used}/{budget}MB({pct}%){warn}|zero_gpu_overhead=true",
            pid.map(|p| p.to_string()).unwrap_or_else(|| "none".to_string()), phase.label()
        );
        if t + 1 < ticks { std::thread::sleep(Duration::from_millis(iv)); }
    }
    #[cfg(windows)]
    if helpers_lowered { win_proc::yield_background_helpers(false); }
    #[cfg(windows)]
    drop(timer_guard);
    let _ = helpers_lowered;
    out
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
    if let Some(saved) = audit.config_dir.parent().and_then(|p| p.parent()) {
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

pub fn launch_wukong_boosted(audit: &WukongHostAudit, mode: WukongBoostMode) -> Result<String, String> {
    let pre = prewarm_wukong_caches(audit, None);
    let prefer_uri = matches!(audit.storefront, "Steam" | "Epic Games") && !audit.launch_uri.is_empty();
    let launched = if prefer_uri {
        #[cfg(windows)]
        {
            if std::process::Command::new("explorer.exe").arg(&audit.launch_uri).spawn().is_ok() {
                audit.launch_uri.clone()
            } else if let Some(exe) = &audit.game_exe {
                std::process::Command::new(exe)
                    .current_dir(exe.parent().unwrap_or_else(|| Path::new(".")))
                    .spawn().map_err(|e| format!("launch {}: {e}", exe.display()))?;
                exe.display().to_string()
            } else { return Err("Wukong launcher URI and exe failed".to_string()); }
        }
        #[cfg(not(windows))] { return Err("Wukong launch requires Windows".to_string()); }
    } else if let Some(exe) = &audit.game_exe {
        std::process::Command::new(exe)
            .current_dir(exe.parent().unwrap_or_else(|| Path::new(".")))
            .spawn().map_err(|e| format!("launch {}: {e}", exe.display()))?;
        exe.display().to_string()
    } else if !audit.launch_uri.is_empty() {
        #[cfg(windows)]
        {
            std::process::Command::new("explorer.exe").arg(&audit.launch_uri).spawn()
                .map_err(|e| format!("uri launch: {e}"))?;
            audit.launch_uri.clone()
        }
        #[cfg(not(windows))] { return Err("Wukong executable not found".to_string()); }
    } else {
        #[cfg(windows)]
        {
            std::process::Command::new("explorer.exe").arg("steam://run/2358720").spawn()
                .map_err(|e| format!("steam launch: {e}"))?;
            "steam://run/2358720".to_string()
        }
        #[cfg(not(windows))] { return Err("Wukong executable not found".to_string()); }
    };
    Ok(format!("LAUNCH_OK|mode={}|target={launched}|warmed_mb={:.1}|elapsed_ms={:.1}", mode.label(), pre.warmed_mb, pre.elapsed_ms))
}

pub fn export_wukong_defender_script(out_dir: &Path, audit: &WukongHostAudit) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let script_path = out_dir.join("add_wukong_defender_exclusions.ps1");
    let mut body = String::from("\u{feff}# Auditable Windows Defender exclusion script for Black Myth: Wukong\r\n$ErrorActionPreference = 'Continue'\r\n");
    if let Some(root) = &audit.game_root {
        let _ = writeln!(body, "Add-MpPreference -ExclusionPath '{}'", root.display().to_string().replace('\'', "''"));
    }
    if let Some(saved) = audit.config_dir.parent().and_then(|p| p.parent()) {
        let _ = writeln!(body, "Add-MpPreference -ExclusionPath '{}'", saved.display().to_string().replace('\'', "''"));
    }
    body.push_str("Add-MpPreference -ExclusionProcess 'b1-Win64-Shipping.exe'\r\nWrite-Output 'Done.'\r\n");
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
}

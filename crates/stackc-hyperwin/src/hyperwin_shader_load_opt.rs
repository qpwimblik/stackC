//! HyperWin Governor — Parallel Shader Loading & 2-Phase System Loading Optimizer.
//!
//! 4-stage anti-cheat-safe pipeline (zero external crates, zero `.unwrap()`/`.expect()` outside
//! `#[cfg(test)]`, zero DLL injection, `fan_out <= 4`, zero dependency cycles):
//! 1. Recursive 6-store shader cache inventory + `BalTrit64` recency/size selector +
//!    parallel `QD=6` Win32 `PrefetchVirtualMemory` Standby RAM pre-loader (zero user memcpy).
//! 2. 2-phase `BalTrit64` + `ChromaSAT` Loading-Burst (`0xFFF` all cores, EcoQoS OFF) vs
//!    Active Gameplay (`0x0FF` P-core render isolation) CPU/I/O governor.
//! 3. System-wide OS loading auditor (`DisablePagingExecutive`, NTFS, pagefile, SLC headroom).
//! 4. Reversible UAC apply & restore script kit + CLI flags (`--audit-shader-load`,
//!    `--prewarm-shaders`, `--optimize-system-loading`, `--apply-system-loading-uac`).

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime};

use stackc::altbt_swar::BalTrit64;
use stackc::ide_win32::to_wide;

use crate::hyperwin_fs_mem_opt::{
    audit_ntfs_and_memory, build_ntfs_pagefile_device_uac_script, request_apply_device_fs_mem_uac,
    FsMemOptAudit,
};

// ============================================================================
// 1. Data Structures
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct ShaderCacheStoreStats {
    pub label: String,
    pub path: String,
    pub present: bool,
    pub files: usize,
    pub total_mb: f32,
}

#[derive(Clone, Debug)]
pub struct ShaderBlobEntry {
    pub store_label: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub age_hours: f32,
    pub is_precache: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ShaderCacheInventory {
    pub stores: Vec<ShaderCacheStoreStats>,
    pub entries: Vec<ShaderBlobEntry>,
    pub total_files: usize,
    pub total_mb: f32,
    pub stale_files: usize,
    pub stale_mb: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ShaderPrewarmReport {
    pub inventory_files: usize,
    pub inventory_mb: f32,
    pub budget_mb: u64,
    pub selected_files: usize,
    pub warmed_files: usize,
    pub warmed_mb: f32,
    pub coverage_pct: f32,
    pub worker_threads: usize,
    pub prefetch_api_hits: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
    pub stale_files: usize,
    pub stale_mb: f32,
    pub status: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadPhase {
    LoadingBurst,
    Transition,
    ActiveGameplay,
}

impl LoadPhase {
    pub fn label(self) -> &'static str {
        match self {
            LoadPhase::LoadingBurst => "LoadingBurst",
            LoadPhase::Transition => "Transition",
            LoadPhase::ActiveGameplay => "ActiveGameplay",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoadingPhaseDecision {
    pub phase: LoadPhase,
    pub gpu_util_pct: u32,
    pub io_read_mb_s: f32,
    pub target_affinity_mask: u64,
    pub full_process_mask: u64,
    pub disable_eco_qos: bool,
    pub boost_priority: bool,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct SystemLoadingAuditReport {
    pub inventory: ShaderCacheInventory,
    pub fs_mem: FsMemOptAudit,
    pub disable_paging_executive: u32,
    pub active_power_scheme: String,
    pub recommended_actions: Vec<String>,
    pub loading_score: f32,
}

// ============================================================================
// 2. Win32 Helpers (PrefetchVirtualMemory, IO Counters, EcoQoS, Registry)
// ============================================================================

#[cfg(windows)]
mod load_win32 {
    use super::to_wide;
    use std::ffi::c_void;
    use std::path::Path;
    use std::process::Command;

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 1;
    const PROCESS_INFO_POWER_THROTTLING: u32 = 4;
    const HKEY_LOCAL_MACHINE: *mut c_void = 0x8000_0002usize as *mut c_void;
    const KEY_READ: u32 = 0x20019;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct ProcessPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    type FnPrefetchVm = unsafe extern "system" fn(*mut c_void, usize, *mut Win32MemoryRangeEntry, u32) -> i32;
    type FnGetIoCounters = unsafe extern "system" fn(*mut c_void, *mut IoCounters) -> i32;
    type FnSetProcInfo = unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;
    type FnSetProcAff = unsafe extern "system" fn(*mut c_void, usize) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> isize;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn GetFileSizeEx(h_file: *mut c_void, lp_file_size: *mut i64) -> i32;
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_attrs: *mut c_void,
            fl_protect: u32,
            dw_max_size_high: u32,
            dw_max_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hkey: *mut c_void,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: *mut c_void,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(hkey: *mut c_void) -> i32;
    }

    unsafe fn k32_proc<T: Copy>(name_nul: &[u8]) -> Option<T> {
        let h = LoadLibraryA(b"kernel32.dll\0".as_ptr());
        if h == 0 || std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
            return None;
        }
        let p = GetProcAddress(h, name_nul.as_ptr());
        if p.is_null() {
            return None;
        }
        // SAFETY: `p` is non-null from `kernel32.dll` and `T` matches pointer size.
        Some(std::mem::transmute_copy(&p))
    }

    /// Maps a file read-only in 64 MB views and issues clustered `PrefetchVirtualMemory`
    /// hints in 4 MB windows straight into Windows Standby RAM (zero user-space memcpy).
    pub fn prefetch_standby_mapped(path: &Path, max_bytes: u64) -> Option<(u64, bool)> {
        let wp = to_wide(&path.to_string_lossy());
        // SAFETY: Valid UTF-16 path, shared read access so active GPU caches stay unlocked.
        unsafe {
            let hf = CreateFileW(
                wp.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                FILE_FLAG_SEQUENTIAL_SCAN,
                std::ptr::null_mut(),
            );
            if hf.is_null() || (hf as isize) == -1 {
                return None;
            }
            let mut fsize_i64 = 0i64;
            if GetFileSizeEx(hf, &mut fsize_i64) == 0 || fsize_i64 <= 0 {
                let _ = CloseHandle(hf);
                return Some((0, false));
            }
            let target = (fsize_i64 as u64).min(max_bytes);
            if target == 0 {
                let _ = CloseHandle(hf);
                return Some((0, false));
            }
            let hmap = CreateFileMappingW(hf, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null());
            if hmap.is_null() {
                let _ = CloseHandle(hf);
                return None;
            }
            let prefetch_fn = k32_proc::<FnPrefetchVm>(b"PrefetchVirtualMemory\0");
            let cur_proc = GetCurrentProcess();
            const VIEW_BYTES: u64 = 64 * 1024 * 1024;
            const CHUNK_BYTES: usize = 4 * 1024 * 1024;
            let mut offset = 0u64;
            let mut prefetched_via_api = false;
            let mut touched_bytes = 0u64;

            while offset < target {
                let view_len = (target - offset).min(VIEW_BYTES) as usize;
                let off_lo = (offset & 0xFFFF_FFFF) as u32;
                let off_hi = (offset >> 32) as u32;
                let base = MapViewOfFile(hmap, FILE_MAP_READ, off_hi, off_lo, view_len);
                if base.is_null() {
                    break;
                }
                if let Some(pf) = prefetch_fn {
                    let mut ranges: Vec<Win32MemoryRangeEntry> = Vec::with_capacity(16);
                    let mut pos = 0usize;
                    while pos < view_len {
                        let len = (view_len - pos).min(CHUNK_BYTES);
                        ranges.push(Win32MemoryRangeEntry {
                            virtual_address: (base as *mut u8).add(pos) as *mut c_void,
                            number_of_bytes: len,
                        });
                        pos += len;
                    }
                    if pf(cur_proc, ranges.len(), ranges.as_mut_ptr(), 0) != 0 {
                        prefetched_via_api = true;
                        touched_bytes = touched_bytes.saturating_add(view_len as u64);
                    } else {
                        // Touch one byte per 4 KB page as fallback so Standby pages fault in.
                        let bytes = base as *const u8;
                        let mut p = 0usize;
                        let mut acc = 0u8;
                        while p < view_len {
                            acc ^= std::ptr::read_volatile(bytes.add(p));
                            p += 4096;
                        }
                        std::hint::black_box(acc);
                        touched_bytes = touched_bytes.saturating_add(view_len as u64);
                    }
                } else {
                    let bytes = base as *const u8;
                    let mut p = 0usize;
                    let mut acc = 0u8;
                    while p < view_len {
                        acc ^= std::ptr::read_volatile(bytes.add(p));
                        p += 4096;
                    }
                    std::hint::black_box(acc);
                    touched_bytes = touched_bytes.saturating_add(view_len as u64);
                }
                let _ = UnmapViewOfFile(base);
                offset = offset.saturating_add(VIEW_BYTES);
            }
            let _ = CloseHandle(hmap);
            let _ = CloseHandle(hf);
            Some((touched_bytes, prefetched_via_api))
        }
    }

    pub fn read_proc_io_read_bytes(pid: u32) -> Option<u64> {
        if pid == 0 {
            return None;
        }
        // SAFETY: Valid `OpenProcess` handle with `CloseHandle` cleanup.
        unsafe {
            let f = k32_proc::<FnGetIoCounters>(b"GetProcessIoCounters\0")?;
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() || (h as isize) == -1 {
                return None;
            }
            let mut io = IoCounters::default();
            let ok = f(h, &mut io) != 0;
            let _ = CloseHandle(h);
            if ok {
                Some(io.read_transfer_count)
            } else {
                None
            }
        }
    }

    pub fn apply_proc_load_policy(pid: u32, affinity_mask: u64, disable_eco_qos: bool) -> (bool, bool) {
        if pid == 0 {
            return (false, false);
        }
        // SAFETY: Valid `PROCESS_SET_INFORMATION` handle with strict `CloseHandle`.
        unsafe {
            let h = OpenProcess(PROCESS_SET_INFORMATION, 0, pid);
            if h.is_null() || (h as isize) == -1 {
                return (false, false);
            }
            let aff_ok = if affinity_mask != 0 {
                if let Some(f_aff) = k32_proc::<FnSetProcAff>(b"SetProcessAffinityMask\0") {
                    f_aff(h, affinity_mask as usize) != 0
                } else {
                    false
                }
            } else {
                false
            };
            let qos_ok = if let Some(f_info) = k32_proc::<FnSetProcInfo>(b"SetProcessInformation\0") {
                let st = ProcessPowerThrottlingState {
                    version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                    control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                    state_mask: if disable_eco_qos { 0 } else { PROCESS_POWER_THROTTLING_EXECUTION_SPEED },
                };
                f_info(
                    h,
                    PROCESS_INFO_POWER_THROTTLING,
                    (&st as *const ProcessPowerThrottlingState).cast(),
                    std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
                ) != 0
            } else {
                false
            };
            let _ = CloseHandle(h);
            (aff_ok, qos_ok)
        }
    }

    pub fn query_mm_paging_exec_dword(subkey: &str, name: &str) -> Option<u32> {
        let ws = to_wide(subkey);
        let wn = to_wide(name);
        let mut h: *mut c_void = std::ptr::null_mut();
        // SAFETY: Read-only HKLM query with handle cleanup.
        unsafe {
            if RegOpenKeyExW(HKEY_LOCAL_MACHINE, ws.as_ptr(), 0, KEY_READ, &mut h) != 0 || h.is_null() {
                return None;
            }
            let mut rtype = 0u32;
            let mut val = 0u32;
            let mut cb = 4u32;
            let rc = RegQueryValueExW(
                h,
                wn.as_ptr(),
                std::ptr::null_mut(),
                &mut rtype,
                (&mut val as *mut u32).cast(),
                &mut cb,
            );
            let _ = RegCloseKey(h);
            if rc == 0 { Some(val) } else { None }
        }
    }

    pub fn query_load_power_scheme_name() -> String {
        use std::os::windows::process::CommandExt;
        let out = Command::new("powercfg")
            .args(["/getactivescheme"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        match out {
            Ok(o) if o.status.success() => {
                let s = String::from_utf8_lossy(&o.stdout);
                s.trim().to_string()
            }
            _ => "unknown".to_string(),
        }
    }
}

// ============================================================================
// 3. Stage 1 — Recursive 6-Store Inventory & Parallel QD=6 Standby Pre-Warmer
// ============================================================================

fn collect_store_entries(
    label: &str,
    root: &Path,
    only_ext: Option<&str>,
    max_depth: usize,
    max_files: usize,
    out_entries: &mut Vec<ShaderBlobEntry>,
) -> ShaderCacheStoreStats {
    let mut st = ShaderCacheStoreStats {
        label: label.to_string(),
        path: root.display().to_string(),
        present: root.is_dir(),
        ..Default::default()
    };
    if !st.present {
        return st;
    }
    let now = SystemTime::now();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    let mut total_bytes = 0u64;
    while let Some((dir, depth)) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            if st.files >= max_files {
                break;
            }
            let p = ent.path();
            let Ok(md) = ent.metadata() else { continue };
            if md.is_dir() {
                if depth < max_depth && stack.len() < 512 {
                    stack.push((p, depth + 1));
                }
                continue;
            }
            if !md.is_file() {
                continue;
            }
            let is_precache = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("ushaderprecache"))
                .unwrap_or(false);
            if let Some(ext) = only_ext {
                let matches = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case(ext))
                    .unwrap_or(false);
                if !matches {
                    continue;
                }
            }
            let sz = md.len();
            if sz == 0 {
                continue;
            }
            let age_hours = md
                .modified()
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .map(|d| d.as_secs_f32() / 3600.0)
                .unwrap_or(999.0);
            st.files += 1;
            total_bytes = total_bytes.saturating_add(sz);
            out_entries.push(ShaderBlobEntry {
                store_label: label.to_string(),
                path: p,
                size_bytes: sz,
                age_hours,
                is_precache,
            });
        }
    }
    st.total_mb = total_bytes as f32 / (1024.0 * 1024.0);
    st
}

/// Recursively inventories all 6 Windows/NVIDIA/UE5/HyperWin shader & JIT cache stores.
pub fn inventory_all_shader_caches() -> ShaderCacheInventory {
    let local = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let roam = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let specs: [(&str, PathBuf, Option<&str>, usize); 6] = [
        ("NVIDIA_DXCache", local.join("NVIDIA").join("DXCache"), None, 3),
        ("D3DSCache", local.join("D3DSCache"), None, 4),
        ("Wukong_Precache", local.join("b1").join("Saved"), Some("ushaderprecache"), 1),
        ("NVIDIA_ComputeCache", roam.join("NVIDIA").join("ComputeCache"), None, 4),
        ("NVIDIA_GLCache", local.join("NVIDIA").join("GLCache"), None, 4),
        ("HyperWin_CubinCache", local.join("HyperWinGovernor").join("cubin_cache"), Some("cubin"), 2),
    ];
    let mut inv = ShaderCacheInventory::default();
    for (label, path, ext, depth) in specs {
        let st = collect_store_entries(label, &path, ext, depth, 8192, &mut inv.entries);
        inv.total_files = inv.total_files.saturating_add(st.files);
        inv.total_mb += st.total_mb;
        inv.stores.push(st);
    }
    let mut stale_bytes = 0u64;
    for e in &inv.entries {
        if !e.is_precache && e.age_hours > 720.0 {
            inv.stale_files += 1;
            stale_bytes = stale_bytes.saturating_add(e.size_bytes);
        }
    }
    inv.stale_mb = stale_bytes as f32 / (1024.0 * 1024.0);
    inv
}

/// Classifies shader blobs via `BalTrit64` recency trits (`+1` Hot, `0` Warm, `-1` Cold stale)
/// and selects Hot/Warm blobs newest-first up to `budget_bytes`. Never deletes files.
pub fn select_hot_shader_blobs_baltrit(
    entries: &[ShaderBlobEntry],
    budget_bytes: u64,
) -> (Vec<ShaderBlobEntry>, usize, f32) {
    let mut scored: Vec<(i8, &ShaderBlobEntry)> = Vec::with_capacity(entries.len());
    let mut stale_files = 0usize;
    let mut stale_bytes = 0u64;
    let mut chunk_scores = [0.0_f32; 64];

    for chunk in entries.chunks(64) {
        for (i, e) in chunk.iter().enumerate() {
            // +1.0 for active/precache <=72h, 0.0 for warm <=720h, -1.0 for cold >720h
            chunk_scores[i] = if e.is_precache || e.age_hours <= 72.0 {
                1.0
            } else if e.age_hours <= 720.0 {
                0.0
            } else {
                -1.0
            };
        }
        let tr = BalTrit64::from_f32_deadzone(&chunk_scores[..chunk.len()], 0.5);
        for (i, e) in chunk.iter().enumerate() {
            let trit = if ((tr.pos >> i) & 1) == 1 {
                1i8
            } else if ((tr.neg >> i) & 1) == 1 {
                -1i8
            } else {
                0i8
            };
            if trit < 0 {
                stale_files += 1;
                stale_bytes = stale_bytes.saturating_add(e.size_bytes);
            } else {
                scored.push((trit, e));
            }
        }
    }

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.is_precache.cmp(&a.1.is_precache))
            .then_with(|| a.1.age_hours.partial_cmp(&b.1.age_hours).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| b.1.size_bytes.cmp(&a.1.size_bytes))
    });

    let mut selected = Vec::new();
    let mut used = 0u64;
    for (_trit, e) in scored {
        if used >= budget_bytes {
            break;
        }
        let rem = budget_bytes - used;
        if e.size_bytes <= rem {
            used = used.saturating_add(e.size_bytes);
            selected.push(e.clone());
        } else if rem >= 4 * 1024 * 1024 {
            // Partially warm the head of an active heap up to budget without exceeding RAM limits.
            used = used.saturating_add(rem);
            selected.push(ShaderBlobEntry {
                size_bytes: rem,
                ..e.clone()
            });
        }
    }
    (selected, stale_files, stale_bytes as f32 / (1024.0 * 1024.0))
}

/// Prefetches up to `max_bytes` of `path` into Windows Standby RAM via `PrefetchVirtualMemory`.
/// Returns `(bytes_warmed, used_prefetch_vm_api)`.
pub fn prefetch_file_into_standby_win32(path: &Path, max_bytes: u64) -> (u64, bool) {
    #[cfg(windows)]
    if let Some(res) = load_win32::prefetch_standby_mapped(path, max_bytes) {
        return res;
    }
    let mut f = match File::open(path) {
        Ok(fh) => fh,
        Err(_) => return (0, false),
    };
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut total = 0u64;
    while total < max_bytes {
        let want = ((max_bytes - total) as usize).min(buf.len());
        match f.read(&mut buf[..want]) {
            Ok(0) | Err(_) => break,
            Ok(n) => total = total.saturating_add(n as u64),
        }
    }
    (total, false)
}

/// Warms active shader caches across `1..=6` parallel worker threads using a RAM-safe Standby budget.
pub fn prewarm_all_shader_caches_parallel(
    budget_mb_override: Option<u64>,
    worker_threads: usize,
) -> ShaderPrewarmReport {
    let inv = inventory_all_shader_caches();
    let mem = audit_ntfs_and_memory();
    let default_budget_mb = ((mem.ram_avail_mb.saturating_mul(45)) / 100).clamp(128, 2560);
    let budget_mb = budget_mb_override.unwrap_or(default_budget_mb).clamp(16, 4096);
    let budget_bytes = budget_mb.saturating_mul(1024 * 1024);

    let (selected, stale_files, stale_mb) =
        select_hot_shader_blobs_baltrit(&inv.entries, budget_bytes);
    let n_sel = selected.len();
    let threads = n_sel.min(worker_threads.clamp(1, 6)).max(if n_sel > 0 { 1 } else { 0 });

    let t0 = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let warmed_bytes = AtomicU64::new(0);
    let warmed_files = AtomicUsize::new(0);
    let prefetch_hits = AtomicUsize::new(0);
    let any_api = AtomicBool::new(false);

    if threads > 0 {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n_sel {
                        break;
                    }
                    let entry = &selected[i];
                    let (b, api_ok) =
                        prefetch_file_into_standby_win32(&entry.path, entry.size_bytes);
                    if b > 0 {
                        warmed_bytes.fetch_add(b, Ordering::Relaxed);
                        warmed_files.fetch_add(1, Ordering::Relaxed);
                    }
                    if api_ok {
                        prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        any_api.store(true, Ordering::Relaxed);
                    }
                });
            }
        });
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let wb = warmed_bytes.load(Ordering::Relaxed);
    let warmed_mb = wb as f32 / (1024.0 * 1024.0);
    let coverage_pct = if inv.total_mb > 0.1 {
        ((warmed_mb / inv.total_mb) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let throughput_mb_s = if elapsed_ms > 0.1 {
        (warmed_mb as f64) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let status = if any_api.load(Ordering::Relaxed) {
        "PREFETCH_VM_STANDBY_OK"
    } else {
        "SEQUENTIAL_STANDBY_OK"
    };

    ShaderPrewarmReport {
        inventory_files: inv.total_files,
        inventory_mb: inv.total_mb,
        budget_mb,
        selected_files: n_sel,
        warmed_files: warmed_files.load(Ordering::Relaxed),
        warmed_mb,
        coverage_pct,
        worker_threads: threads,
        prefetch_api_hits: prefetch_hits.load(Ordering::Relaxed),
        elapsed_ms,
        throughput_mb_s,
        stale_files,
        stale_mb,
        status: status.to_string(),
    }
}

// ============================================================================
// 4. Stage 2 — 2-Phase BalTrit64 Loading-Burst vs Gameplay CPU/I/O Governor
// ============================================================================

/// Queries cumulative `ReadTransferCount` bytes for `pid` via `GetProcessIoCounters`.
pub fn sample_process_io_read_bytes(pid: u32) -> Option<u64> {
    #[cfg(windows)]
    {
        load_win32::read_proc_io_read_bytes(pid)
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        None
    }
}

/// Decides between `LoadingBurst` (unlock all cores `p|e`, EcoQoS OFF) and `ActiveGameplay`
/// (keep P-core isolation for top render threads) using `BalTrit64` deadzone classification.
pub fn detect_loading_vs_gameplay_phase(
    gpu_util_pct: u32,
    io_read_mb_s: f32,
    p_mask: u64,
    e_mask: u64,
) -> LoadingPhaseDecision {
    let full = p_mask | e_mask;
    let signals = [
        (io_read_mb_s - 4.0) / 10.0,
        (45.0 - gpu_util_pct as f32) / 25.0,
    ];
    let mut padded = [0.0_f32; 64];
    padded[0] = signals[0];
    padded[1] = signals[1];
    let tr = BalTrit64::from_f32_deadzone(&padded[..2], 0.2);
    let io_high = (tr.pos & 1) == 1;
    let gpu_low = ((tr.pos >> 1) & 1) == 1;

    if (gpu_util_pct < 42 && io_read_mb_s >= 6.0)
        || (gpu_util_pct < 20 && io_read_mb_s >= 1.5)
        || (io_high && gpu_low)
    {
        LoadingPhaseDecision {
            phase: LoadPhase::LoadingBurst,
            gpu_util_pct,
            io_read_mb_s,
            target_affinity_mask: full,
            full_process_mask: full,
            disable_eco_qos: true,
            boost_priority: true,
            reason: "low_gpu_high_io_unlock_all_cores".to_string(),
        }
    } else if gpu_util_pct >= 45 {
        LoadingPhaseDecision {
            phase: LoadPhase::ActiveGameplay,
            gpu_util_pct,
            io_read_mb_s,
            target_affinity_mask: p_mask,
            full_process_mask: full,
            disable_eco_qos: false,
            boost_priority: true,
            reason: "active_gpu_restore_pcore_isolation".to_string(),
        }
    } else {
        LoadingPhaseDecision {
            phase: LoadPhase::Transition,
            gpu_util_pct,
            io_read_mb_s,
            target_affinity_mask: full,
            full_process_mask: full,
            disable_eco_qos: true,
            boost_priority: true,
            reason: "transition_keep_full_cores".to_string(),
        }
    }
}

/// Applies process affinity & EcoQoS policy for the detected loading/gameplay phase.
/// In `ActiveGameplay`, restores the full process mask (`p_mask | e_mask`) so thread-level
/// pinning can place the top 4 heavy render threads on `p_mask` while background threads stay on E-cores.
pub fn apply_loading_phase_cpu_policy(pid: u32, decision: &LoadingPhaseDecision) -> (bool, bool) {
    let proc_mask = match decision.phase {
        LoadPhase::LoadingBurst | LoadPhase::Transition => decision.target_affinity_mask,
        LoadPhase::ActiveGameplay => decision.full_process_mask,
    };
    #[cfg(windows)]
    {
        load_win32::apply_proc_load_policy(pid, proc_mask, decision.disable_eco_qos)
    }
    #[cfg(not(windows))]
    {
        let _ = (pid, proc_mask);
        (false, false)
    }
}

// ============================================================================
// 5. Stage 4 — System Loading Audit, Reversible Script Kit & CLI Dispatcher
// ============================================================================

/// Runs a non-mutating full audit of shader caches, NTFS, pagefile, SLC headroom, and kernel pinning.
pub fn run_shader_and_system_load_audit() -> SystemLoadingAuditReport {
    let inventory = inventory_all_shader_caches();
    let fs_mem = audit_ntfs_and_memory();
    #[cfg(windows)]
    let disable_paging_executive = load_win32::query_mm_paging_exec_dword(
        "SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management",
        "DisablePagingExecutive",
    )
    .unwrap_or(0);
    #[cfg(not(windows))]
    let disable_paging_executive = 0u32;
    #[cfg(windows)]
    let active_power_scheme = load_win32::query_load_power_scheme_name();
    #[cfg(not(windows))]
    let active_power_scheme = "unknown".to_string();

    let mut recommended_actions = Vec::new();
    if !fs_mem.ntfs_last_access_disabled {
        recommended_actions.push("Set NtfsDisableLastAccessUpdate=1".to_string());
    }
    if fs_mem.ntfs_memory_usage < 2 {
        recommended_actions.push("Set NtfsMemoryUsage=2".to_string());
    }
    if !fs_mem.ntfs_8dot3_disabled {
        recommended_actions.push("Set NtfsDisable8dot3NameCreation=1".to_string());
    }
    if fs_mem.pagefile_bloated {
        recommended_actions.push(format!(
            "Fix pagefile.sys {}MB -> {}MB (+{:.1}GB free)",
            fs_mem.pagefile_disk_mb,
            fs_mem.recommended_fixed_pagefile_mb,
            fs_mem.reclaimable_pagefile_mb as f32 / 1024.0
        ));
    }
    if disable_paging_executive == 0 {
        recommended_actions.push("Set DisablePagingExecutive=1 (pin GPU/NTFS kernel drivers)".to_string());
    }
    if fs_mem.slc_cliff_risk {
        recommended_actions.push(format!(
            "Free space on C: ({:.1}% < 18% Phison E19T SLC margin)",
            fs_mem.c_free_pct
        ));
    }
    let mut score = fs_mem.fs_mem_score * 0.70;
    if disable_paging_executive >= 1 {
        score += 0.15;
    }
    if inventory.total_mb > 100.0 {
        score += 0.15;
    }

    SystemLoadingAuditReport {
        inventory,
        fs_mem,
        disable_paging_executive,
        active_power_scheme,
        recommended_actions,
        loading_score: score.clamp(0.0, 1.0),
    }
}

/// Builds the clean rollback script restoring Windows stock NTFS, pagefile, and kernel paging settings.
pub fn build_system_loading_restore_script() -> String {
    "# HyperWin Governor — Restore Stock System Loading Defaults\r\n\
     fsutil behavior set disablelastaccess 2\r\n\
     fsutil behavior set memoryusage 0\r\n\
     fsutil 8dot3name set C: 2\r\n\
     Set-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management' -Name DisablePagingExecutive -Type DWord -Value 0 -Force\r\n\
     Set-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management' -Name PagingFiles -Type MultiString -Value @('?:\\pagefile.sys') -Force\r\n\
     Write-Host 'Restored Windows default NTFS, DisablePagingExecutive=0, and system-managed pagefile.'\r\n"
        .to_string()
}

/// Exports reversible elevated apply & restore scripts to `%LOCALAPPDATA%\HyperWinGovernor\shader_load_kit\`.
pub fn export_system_loading_uac_kit(fixed_pagefile_mb: u64) -> Result<(PathBuf, PathBuf), String> {
    let dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("shader_load_kit");
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;
    let apply_path = dir.join("apply_system_loading_opt.ps1");
    let restore_path = dir.join("restore_system_loading_defaults.ps1");
    let apply_body = build_ntfs_pagefile_device_uac_script(fixed_pagefile_mb);
    fs::write(&apply_path, apply_body).map_err(|e| format!("write apply script: {e}"))?;
    fs::write(&restore_path, build_system_loading_restore_script())
        .map_err(|e| format!("write restore script: {e}"))?;
    Ok((apply_path, restore_path))
}

pub fn format_shader_load_audit_cli(r: &SystemLoadingAuditReport) -> String {
    let stores: Vec<String> = r
        .inventory
        .stores
        .iter()
        .map(|s| format!("{}:{}({:.1}MB)", s.label, s.files, s.total_mb))
        .collect();
    let acts = if r.recommended_actions.is_empty() {
        "none".to_string()
    } else {
        r.recommended_actions.join(";")
    };
    format!(
        "SHADER_LOAD_AUDIT|files={}|total_mb={:.1}|stale={}({:.1}MB)|stores={}\n\
         SYS_LOAD_OS|score={:.2}|c_free={:.1}/{:.1}GB({:.1}%)|slc_risk={}|last_acc={}|ntfs_mem={}|8dot3={}|trim={}|pf={}MB->{}MB(reclaim={}MB)|dpe={}|power={}|actions={}",
        r.inventory.total_files,
        r.inventory.total_mb,
        r.inventory.stale_files,
        r.inventory.stale_mb,
        stores.join(","),
        r.loading_score,
        r.fs_mem.c_free_gb,
        r.fs_mem.c_total_gb,
        r.fs_mem.c_free_pct,
        r.fs_mem.slc_cliff_risk,
        r.fs_mem.ntfs_last_access_val,
        r.fs_mem.ntfs_memory_usage,
        r.fs_mem.ntfs_8dot3_disabled,
        r.fs_mem.ntfs_trim_enabled,
        r.fs_mem.pagefile_disk_mb,
        r.fs_mem.recommended_fixed_pagefile_mb,
        r.fs_mem.reclaimable_pagefile_mb,
        r.disable_paging_executive,
        r.active_power_scheme,
        acts,
    )
}

pub fn format_shader_prewarm_cli(r: &ShaderPrewarmReport) -> String {
    format!(
        "SHADER_PREWARM|status={}|threads={}|api_hits={}|inv={}({:.1}MB)|budget={}MB|sel={}|warmed={}({:.1}MB,{:.1}%)|ms={:.1}|mb_s={:.1}|stale={}({:.1}MB)",
        r.status,
        r.worker_threads,
        r.prefetch_api_hits,
        r.inventory_files,
        r.inventory_mb,
        r.budget_mb,
        r.selected_files,
        r.warmed_files,
        r.warmed_mb,
        r.coverage_pct,
        r.elapsed_ms,
        r.throughput_mb_s,
        r.stale_files,
        r.stale_mb,
    )
}

/// Dispatches `--audit-shader-load`, `--prewarm-shaders`, `--optimize-system-loading`,
/// and `--apply-system-loading-uac`.
pub fn handle_shader_load_cli_flags(args: &[String]) -> Option<ExitCode> {
    if args.iter().any(|a| a == "--audit-shader-load") {
        let rep = run_shader_and_system_load_audit();
        println!("{}", format_shader_load_audit_cli(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--prewarm-shaders") {
        let budget = args
            .iter()
            .find_map(|a| a.strip_prefix("--budget-mb="))
            .and_then(|s| s.parse::<u64>().ok());
        let rep = prewarm_all_shader_caches_parallel(budget, 6);
        println!("{}", format_shader_prewarm_cli(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--optimize-system-loading") {
        let budget = args
            .iter()
            .find_map(|a| a.strip_prefix("--budget-mb="))
            .and_then(|s| s.parse::<u64>().ok());
        let audit = run_shader_and_system_load_audit();
        let warm = prewarm_all_shader_caches_parallel(budget, 6);
        let kit = export_system_loading_uac_kit(audit.fs_mem.recommended_fixed_pagefile_mb);
        println!("{}", format_shader_load_audit_cli(&audit));
        println!("{}", format_shader_prewarm_cli(&warm));
        match kit {
            Ok((apply_p, restore_p)) => {
                println!(
                    "SYS_LOAD_KIT|apply={}|restore={}|uac_triggered=false",
                    apply_p.display(),
                    restore_p.display()
                );
            }
            Err(e) => println!("SYS_LOAD_KIT|err={e}"),
        }
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-system-loading-uac") {
        let audit = run_shader_and_system_load_audit();
        let msg = request_apply_device_fs_mem_uac(audit.fs_mem.recommended_fixed_pagefile_mb);
        println!("SYS_LOAD_UAC|{}", msg);
        return Some(ExitCode::SUCCESS);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shader_load_baltrit_selection_and_prefetch_temp_files() {
        let dir = std::env::temp_dir().join(format!("hw_shader_prefetch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(fs::create_dir_all(&dir).is_ok());
        let hot_p = dir.join("hot.nvph");
        let warm_p = dir.join("warm.dxcache");
        let cold_p = dir.join("old.nvph");
        let payload = vec![0xA5u8; 131_072];
        assert!(fs::write(&hot_p, &payload).is_ok());
        assert!(fs::write(&warm_p, &payload).is_ok());
        assert!(fs::write(&cold_p, &payload).is_ok());

        let entries = vec![
            ShaderBlobEntry {
                store_label: "DX".to_string(),
                path: cold_p,
                size_bytes: payload.len() as u64,
                age_hours: 900.0,
                is_precache: false,
            },
            ShaderBlobEntry {
                store_label: "D3D".to_string(),
                path: warm_p,
                size_bytes: payload.len() as u64,
                age_hours: 200.0,
                is_precache: false,
            },
            ShaderBlobEntry {
                store_label: "DX".to_string(),
                path: hot_p.clone(),
                size_bytes: payload.len() as u64,
                age_hours: 2.0,
                is_precache: false,
            },
        ];
        let (sel, stale_n, stale_mb) = select_hot_shader_blobs_baltrit(&entries, 200_000);
        assert_eq!(stale_n, 1);
        assert!(stale_mb > 0.1);
        assert_eq!(sel.len(), 1);
        assert_eq!(sel[0].path, hot_p);

        let (warmed, _api) = prefetch_file_into_standby_win32(&hot_p, payload.len() as u64);
        assert_eq!(warmed, payload.len() as u64);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_loading_vs_gameplay_phase_policy_transitions() {
        let burst = detect_loading_vs_gameplay_phase(14, 18.0, 0x0FF, 0xF00);
        assert_eq!(burst.phase, LoadPhase::LoadingBurst);
        assert_eq!(burst.target_affinity_mask, 0xFFF);
        assert!(burst.disable_eco_qos);

        let game = detect_loading_vs_gameplay_phase(88, 2.0, 0x0FF, 0xF00);
        assert_eq!(game.phase, LoadPhase::ActiveGameplay);
        assert_eq!(game.target_affinity_mask, 0x0FF);
        assert!(!game.disable_eco_qos);

        let trans = detect_loading_vs_gameplay_phase(35, 0.5, 0x0FF, 0xF00);
        assert_eq!(trans.phase, LoadPhase::Transition);
        assert_eq!(trans.target_affinity_mask, 0xFFF);
    }

    #[test]
    fn test_system_loading_uac_scripts_reversible() {
        let apply = build_ntfs_pagefile_device_uac_script(16384);
        assert!(apply.contains("disablelastaccess 1"));
        assert!(apply.contains("memoryusage 2"));
        assert!(apply.contains("DisablePagingExecutive"));
        assert!(apply.contains("C:\\pagefile.sys 16384 24576"));

        let restore = build_system_loading_restore_script();
        assert!(restore.contains("disablelastaccess 2"));
        assert!(restore.contains("memoryusage 0"));
        assert!(restore.contains("DisablePagingExecutive -Type DWord -Value 0"));
        assert!(restore.contains("?:\\pagefile.sys"));
    }
}

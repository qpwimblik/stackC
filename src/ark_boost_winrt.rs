//! ArkBoost v2.13.0 — Low-Level Win32 Process Governance, I/O Burst Detection & Timer Guard.
//!
//! Leaf module (`fan_out = 0`).

#[cfg(windows)]
mod win_rt {
    use std::ffi::c_void;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE: isize = -1;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
    const PROCESS_POWER_THROTTLING_INFO_CLASS: u32 = 4;
    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
    const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

    #[repr(C)]
    struct ProcessEntry32W {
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

    #[repr(C)]
    struct ProcessPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    #[repr(C)]
    struct FileTime {
        dw_low: u32,
        dw_high: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }

    static LAST_IO_SAMPLES: std::sync::Mutex<Vec<(u32, u64, std::time::Instant, f64)>> =
        std::sync::Mutex::new(Vec::new());

    fn record_and_compute_io_mb_s(pid: u32, read_bytes: u64) -> f64 {
        let now_i = std::time::Instant::now();
        let mut io_mb_s = 0.0f64;
        if let Ok(mut g) = LAST_IO_SAMPLES.lock() {
            if let Some(slot) = g.iter_mut().find(|(p, _, _, _)| *p == pid) {
                let dt = now_i.duration_since(slot.2).as_secs_f64();
                if read_bytes < slot.1 {
                    slot.1 = read_bytes;
                    slot.2 = now_i;
                    slot.3 = 0.0;
                } else if dt >= 0.05 {
                    io_mb_s = ((read_bytes - slot.1) as f64 / (1024.0 * 1024.0)) / dt;
                    slot.1 = read_bytes;
                    slot.2 = now_i;
                    slot.3 = io_mb_s;
                } else {
                    io_mb_s = slot.3;
                }
            } else {
                if g.len() >= 16 {
                    g.remove(0);
                }
                g.push((pid, read_bytes, now_i, 0.0));
            }
        }
        io_mb_s
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn LoadLibraryExA(name: *const u8, hfile: *mut c_void, flags: u32) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        #[allow(clashing_extern_declarations)]
        fn Process32FirstW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        #[allow(clashing_extern_declarations)]
        fn Process32NextW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn SetPriorityClass(proc_h: *mut c_void, cls: u32) -> i32;
        fn GetProcessAffinityMask(proc_h: *mut c_void, proc_mask: *mut usize, sys_mask: *mut usize) -> i32;
        fn SetProcessAffinityMask(proc_h: *mut c_void, mask: usize) -> i32;
        fn SetProcessInformation(proc_h: *mut c_void, cls: u32, info: *const c_void, sz: u32) -> i32;
        #[allow(clashing_extern_declarations)]
        fn GetProcessTimes(
            proc_h: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetProcessIoCounters(proc_h: *mut c_void, io: *mut IoCounters) -> i32;
        fn GetSystemTimeAsFileTime(ft: *mut FileTime);
        fn GetLastError() -> u32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn LocalFree(hmem: *mut c_void) -> *mut c_void;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> *mut c_void;
        fn Thread32First(snap: *mut c_void, te: *mut ThreadEntry32) -> i32;
        fn Thread32Next(snap: *mut c_void, te: *mut ThreadEntry32) -> i32;
    }

    #[repr(C)]
    struct ThreadEntry32 {
        dw_size: u32,
        cnt_usage: u32,
        th32_thread_id: u32,
        th32_owner_process_id: u32,
        tp_base_pri: i32,
        tp_delta_pri: i32,
        dw_flags: u32,
    }

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SET_LIMITED_INFORMATION: u32 = 0x0400;
    const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;

    type FnGetThreadDesc = unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> i32;
    type FnSetThreadCpuSets = unsafe extern "system" fn(*mut c_void, *const u32, u32) -> i32;

    static LAST_THREAD_PIN: std::sync::Mutex<Vec<(u32, bool, std::time::Instant)>> =
        std::sync::Mutex::new(Vec::new());

    fn set_critical_ark_threads(pid: u32, ids: &[u32], is_clear: bool) {
        let now = std::time::Instant::now();
        if let Ok(mut cache) = LAST_THREAD_PIN.lock() {
            if let Some(slot) = cache.iter_mut().find(|(p, _, _)| *p == pid) {
                if slot.1 == is_clear && now.duration_since(slot.2).as_secs() < 30 {
                    return;
                }
                slot.1 = is_clear;
                slot.2 = now;
            } else {
                if cache.len() >= 16 {
                    cache.remove(0);
                }
                cache.push((pid, is_clear, now));
            }
        }
        // SAFETY: uses already-loaded kernel32/kernelbase handles for Win10 1607+ optional thread APIs.
        unsafe {
            let h_k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            let h_kb = GetModuleHandleA(c"kernelbase.dll".as_ptr().cast());
            let mut p_desc = if h_k32 != 0 {
                GetProcAddress(h_k32, c"GetThreadDescription".as_ptr().cast())
            } else {
                std::ptr::null()
            };
            if p_desc.is_null() && h_kb != 0 {
                p_desc = GetProcAddress(h_kb, c"GetThreadDescription".as_ptr().cast());
            }
            let mut p_set = if h_k32 != 0 {
                GetProcAddress(h_k32, c"SetThreadSelectedCpuSets".as_ptr().cast())
            } else {
                std::ptr::null()
            };
            if p_set.is_null() && h_kb != 0 {
                p_set = GetProcAddress(h_kb, c"SetThreadSelectedCpuSets".as_ptr().cast());
            }
            if p_desc.is_null() || p_set.is_null() {
                return;
            }
            let get_desc: FnGetThreadDesc = std::mem::transmute_copy(&p_desc);
            let set_cpu: FnSetThreadCpuSets = std::mem::transmute_copy(&p_set);
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap.is_null() || (snap as isize) == -1 {
                return;
            }
            let mut te = ThreadEntry32 {
                dw_size: std::mem::size_of::<ThreadEntry32>() as u32,
                cnt_usage: 0,
                th32_thread_id: 0,
                th32_owner_process_id: 0,
                tp_base_pri: 0,
                tp_delta_pri: 0,
                dw_flags: 0,
            };
            if Thread32First(snap, &mut te) != 0 {
                loop {
                    if te.th32_owner_process_id == pid {
                        let ht = OpenThread(
                            THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION,
                            0,
                            te.th32_thread_id,
                        );
                        if !ht.is_null() {
                            let mut wptr: *mut u16 = std::ptr::null_mut();
                            if get_desc(ht, &mut wptr) >= 0 && !wptr.is_null() {
                                let mut len = 0usize;
                                while len < 128 && *wptr.add(len) != 0 {
                                    len += 1;
                                }
                                let name = String::from_utf16_lossy(std::slice::from_raw_parts(wptr, len));
                                let _ = LocalFree(wptr.cast());
                                let lo = name.to_ascii_lowercase();
                                if lo.contains("chaosphysics")
                                    || lo.contains("gamethread")
                                    || lo.contains("renderthread")
                                    || lo.contains("rhithread")
                                {
                                    if is_clear {
                                        let _ = set_cpu(ht, std::ptr::null(), 0);
                                    } else {
                                        let _ = set_cpu(ht, ids.as_ptr(), ids.len() as u32);
                                    }
                                }
                            }
                            let _ = CloseHandle(ht);
                        }
                    }
                    if Thread32Next(snap, &mut te) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }
    }

    type FnGetSysCpuSets = unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void, u32) -> i32;
    type FnSetProcDefCpuSets = unsafe extern "system" fn(*mut c_void, *const u32, u32) -> i32;

    fn load_cpu_set_fns() -> Option<(FnGetSysCpuSets, FnSetProcDefCpuSets)> {
        // SAFETY: uses already-loaded kernel32/kernelbase handles.
        unsafe {
            let h = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            if h == 0 {
                return None;
            }
            let p1 = GetProcAddress(h, c"GetSystemCpuSetInformation".as_ptr().cast());
            let p2 = GetProcAddress(h, c"SetProcessDefaultCpuSets".as_ptr().cast());
            if p1.is_null() || p2.is_null() {
                return None;
            }
            Some((std::mem::transmute_copy(&p1), std::mem::transmute_copy(&p2)))
        }
    }

    fn query_preferred_cpu_sets(has_asym_l3: bool, vcache_mask: u64, is_hybrid: bool) -> Vec<u32> {
        let Some((get_fn, _)) = load_cpu_set_fns() else {
            return Vec::new();
        };
        let mut needed = 0u32;
        // SAFETY: probes required byte length into `needed`.
        unsafe {
            let _ = get_fn(std::ptr::null_mut(), 0, &mut needed, std::ptr::null_mut(), 0);
        }
        if needed == 0 || needed > 256 * 1024 {
            return Vec::new();
        }
        let mut buf_u64 = vec![0u64; (needed as usize).div_ceil(8)];
        let mut ok = 0i32;
        for _ in 0..2 {
            let cap_bytes = (buf_u64.len() * 8) as u32;
            // SAFETY: 8-byte aligned writable buffer for SYSTEM_CPU_SET_INFORMATION records.
            ok = unsafe {
                get_fn(
                    buf_u64.as_mut_ptr().cast(),
                    cap_bytes,
                    &mut needed,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if ok != 0 {
                break;
            }
            // ERROR_INSUFFICIENT_BUFFER (122)
            if unsafe { GetLastError() } == 122 && needed > 0 && needed <= 512 * 1024 {
                buf_u64.resize((needed as usize).div_ceil(8), 0u64);
                continue;
            }
            break;
        }
        if ok == 0 {
            return Vec::new();
        }
        let buf = unsafe {
            std::slice::from_raw_parts(buf_u64.as_ptr() as *const u8, buf_u64.len() * 8)
        };
        let mut entries: Vec<(u32, u16, u8, u8, u8)> = Vec::new();
        let mut off = 0usize;
        let len = (needed as usize).min(buf.len());
        while off + 24 <= len {
            let rec_sz = u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize;
            if rec_sz < 24 || off + rec_sz > len {
                break;
            }
            let rec_type = u32::from_ne_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]);
            if rec_type == 0 {
                let id = u32::from_ne_bytes([buf[off + 8], buf[off + 9], buf[off + 10], buf[off + 11]]);
                let group = u16::from_ne_bytes([buf[off + 12], buf[off + 13]]);
                let logical_idx = buf[off + 14];
                let llc_idx = buf[off + 16];
                let eff_cls = buf[off + 18];
                entries.push((id, group, logical_idx, eff_cls, llc_idx));
            }
            off += rec_sz;
        }
        super::select_preferred_cpu_set_ids(&entries, has_asym_l3, vcache_mask, is_hybrid)
    }

    pub(crate) fn find_ark_pids() -> Vec<u32> {
        let mut pids = Vec::new();
        // SAFETY: valid Toolhelp32 snapshot handle closed before return.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap as isize == INVALID_HANDLE {
                return pids;
            }
            let mut pe: ProcessEntry32W = std::mem::zeroed();
            pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let end = pe.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(260);
                    let name = String::from_utf16_lossy(&pe.sz_exe_file[..end]);
                    if name.eq_ignore_ascii_case("ArkAscended.exe") {
                        pids.push(pe.th32_process_id);
                    }
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }
        pids
    }

    /// Returns `(applied_ok, is_loading_burst, access_denied, io_mb_s, sched_tag)`.
    /// Processes younger than 45s OR reading >= 20 MB/s (map/server transition) run unpinned on all
    /// cores at `HIGH_PRIORITY_CLASS`; steady-state gameplay prefers soft `SetProcessDefaultCpuSets`
    /// (works on 4-6 P-core hybrids & >64-thread multi-group CPUs) with hard-affinity fallback.
    pub(crate) fn apply_ark_process_policy(
        pid: u32,
        boost_mode: u8,
        gameplay_affinity: Option<usize>,
        allow_affinity: bool,
        has_asym_l3: bool,
        vcache_mask: u64,
        is_hybrid: bool,
    ) -> (bool, bool, bool, f64, &'static str) {
        // SAFETY: opens target process with limited query + set-info only; closes handle cleanly.
        unsafe {
            let h = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                let access_denied = GetLastError() == 5;
                if access_denied {
                    let hq = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                    if !hq.is_null() {
                        let mut c_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut e_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut k_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut u_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut now_ft = FileTime { dw_low: 0, dw_high: 0 };
                        let mut uptime_secs = 999u64;
                        if GetProcessTimes(hq, &mut c_ft, &mut e_ft, &mut k_ft, &mut u_ft) != 0 {
                            GetSystemTimeAsFileTime(&mut now_ft);
                            let created = ((c_ft.dw_high as u64) << 32) | (c_ft.dw_low as u64);
                            let now = ((now_ft.dw_high as u64) << 32) | (now_ft.dw_low as u64);
                            uptime_secs = now.saturating_sub(created) / 10_000_000;
                        }
                        let mut io = IoCounters {
                            read_ops: 0, write_ops: 0, other_ops: 0,
                            read_bytes: 0, write_bytes: 0, other_bytes: 0,
                        };
                        let mut io_mb_s = 0.0f64;
                        if GetProcessIoCounters(hq, &mut io) != 0 {
                            io_mb_s = record_and_compute_io_mb_s(pid, io.read_bytes);
                        }
                        let loading_burst = uptime_secs < 45 || io_mb_s >= 20.0;
                        let _ = CloseHandle(hq);
                        return (false, loading_burst, true, io_mb_s, "os");
                    }
                }
                return (false, false, access_denied, 0.0, "os");
            }
            let mut c_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut e_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut k_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut u_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut now_ft = FileTime { dw_low: 0, dw_high: 0 };
            let mut uptime_secs = 999u64;
            if GetProcessTimes(h, &mut c_ft, &mut e_ft, &mut k_ft, &mut u_ft) != 0 {
                GetSystemTimeAsFileTime(&mut now_ft);
                let created = ((c_ft.dw_high as u64) << 32) | (c_ft.dw_low as u64);
                let now = ((now_ft.dw_high as u64) << 32) | (now_ft.dw_low as u64);
                uptime_secs = now.saturating_sub(created) / 10_000_000;
            }
            let mut io = IoCounters {
                read_ops: 0, write_ops: 0, other_ops: 0,
                read_bytes: 0, write_bytes: 0, other_bytes: 0,
            };
            let mut io_mb_s = 0.0f64;
            if GetProcessIoCounters(h, &mut io) != 0 {
                io_mb_s = record_and_compute_io_mb_s(pid, io.read_bytes);
            }
            let loading_burst = uptime_secs < 45 || io_mb_s >= 20.0;
            // Best-effort ProcessIoPriority (33): IoPriorityHigh (3) during LoadingBurst, Normal (2) in gameplay.
            {
                use std::sync::OnceLock;
                type FnNtSetInfoProc = unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;
                static NT_SET_IO_FN: OnceLock<Option<FnNtSetInfoProc>> = OnceLock::new();
                let set_io = NT_SET_IO_FN.get_or_init(|| {
                    let m = LoadLibraryExA(c"ntdll.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
                    if m == 0 { return None; }
                    let p = GetProcAddress(m, c"NtSetInformationProcess".as_ptr().cast());
                    if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
                });
                if let Some(f) = *set_io {
                    let io_prio: u32 = if loading_burst { 3 } else { 2 };
                    let _ = f(h, 33, (&io_prio as *const u32).cast(), std::mem::size_of::<u32>() as u32);
                }
            }
            let prio = if loading_burst {
                HIGH_PRIORITY_CLASS
            } else {
                match boost_mode {
                    2 => HIGH_PRIORITY_CLASS,
                    1 => ABOVE_NORMAL_PRIORITY_CLASS,
                    _ => NORMAL_PRIORITY_CLASS,
                }
            };
            let ok_prio = SetPriorityClass(h, prio) != 0;
            let access_denied = !ok_prio && GetLastError() == 5;
            let pts = ProcessPowerThrottlingState {
                version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                state_mask: 0, // disable EcoQoS throttling while game is active
            };
            let _ = SetProcessInformation(
                h,
                PROCESS_POWER_THROTTLING_INFO_CLASS,
                (&pts as *const ProcessPowerThrottlingState).cast(),
                std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            );
            let mut sched_tag: &'static str = "os";
            let cpu_set_fns = load_cpu_set_fns();
            if loading_burst {
                if let Some((_, set_fn)) = cpu_set_fns {
                    let _ = set_fn(h, std::ptr::null(), 0);
                }
                set_critical_ark_threads(pid, &[], true);
                if allow_affinity {
                    let mut pm = 0usize;
                    let mut sm = 0usize;
                    if GetProcessAffinityMask(h, &mut pm, &mut sm) != 0 && pm != 0 && sm != 0 && pm != sm {
                        let _ = SetProcessAffinityMask(h, sm);
                    }
                }
            } else if has_asym_l3 || is_hybrid {
                let mut used_cpusets = false;
                if let Some((_, set_fn)) = cpu_set_fns {
                    let ids = query_preferred_cpu_sets(has_asym_l3, vcache_mask, is_hybrid);
                    if !ids.is_empty() && set_fn(h, ids.as_ptr(), ids.len() as u32) != 0 {
                        used_cpusets = true;
                        sched_tag = "cpusets";
                        set_critical_ark_threads(pid, &ids, false);
                    }
                }
                if !used_cpusets && allow_affinity {
                    if let Some(mask) = gameplay_affinity {
                        if mask != 0 && SetProcessAffinityMask(h, mask) != 0 {
                            sched_tag = "affinity";
                        }
                    }
                }
            }
            let _ = CloseHandle(h);
            (ok_prio, loading_burst, access_denied, io_mb_s, sched_tag)
        }
    }

    pub(crate) fn sample_ark_io_mb_s(pid: u32) -> f64 {
        // SAFETY: limited-info query only; closes handle before return.
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return 0.0;
            }
            let mut io = IoCounters {
                read_ops: 0, write_ops: 0, other_ops: 0,
                read_bytes: 0, write_bytes: 0, other_bytes: 0,
            };
            let mut io_mb_s = 0.0f64;
            if GetProcessIoCounters(h, &mut io) != 0 {
                io_mb_s = record_and_compute_io_mb_s(pid, io.read_bytes);
            }
            let _ = CloseHandle(h);
            io_mb_s
        }
    }

    /// High-frequency foreground-gated DWM composition frame delta `(delta_frames, dt_secs)`
    /// for 100 ms micro-burst 1%-low / 0.1%-low frametime ring sampling.
    pub(crate) fn sample_live_dwm_burst(ark_pids: &[u32]) -> Option<(u64, f64)> {
        use std::ptr::null_mut;
        use std::sync::{Mutex, OnceLock};
        use std::time::Instant;

        type FnGetFg = unsafe extern "system" fn() -> *mut c_void;
        type FnGetWndPid = unsafe extern "system" fn(*mut c_void, *mut u32) -> u32;
        type FnDwmTiming = unsafe extern "system" fn(*mut c_void, *mut u8) -> i32;

        static FG_FNS: OnceLock<Option<(FnGetFg, FnGetWndPid)>> = OnceLock::new();
        static DWM_FN: OnceLock<Option<FnDwmTiming>> = OnceLock::new();
        static DWM_BURST_STATE: Mutex<Option<(u64, Instant)>> = Mutex::new(None);

        let fg_opt = *FG_FNS.get_or_init(|| unsafe {
            let m = LoadLibraryExA(c"user32.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if m == 0 { return None; }
            let p1 = GetProcAddress(m, c"GetForegroundWindow".as_ptr().cast());
            let p2 = GetProcAddress(m, c"GetWindowThreadProcessId".as_ptr().cast());
            if p1.is_null() || p2.is_null() { None } else { Some((std::mem::transmute_copy(&p1), std::mem::transmute_copy(&p2))) }
        });
        let ark_fg = if let Some((f_fg, f_pid)) = fg_opt {
            unsafe {
                let hw = f_fg();
                let mut fpid = 0u32;
                if !hw.is_null() { let _ = f_pid(hw, &mut fpid); }
                fpid != 0 && ark_pids.contains(&fpid)
            }
        } else {
            false
        };
        if !ark_fg {
            if let Ok(mut st) = DWM_BURST_STATE.lock() { *st = None; }
            return None;
        }
        let dwm_opt = *DWM_FN.get_or_init(|| unsafe {
            let m = LoadLibraryExA(c"dwmapi.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if m == 0 { return None; }
            let p = GetProcAddress(m, c"DwmGetCompositionTimingInfo".as_ptr().cast());
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        });
        let f_dwm = dwm_opt?;
        let mut buf = [0u8; 292];
        buf[0..4].copy_from_slice(&292u32.to_le_bytes());
        if unsafe { f_dwm(null_mut(), buf.as_mut_ptr()) } != 0 {
            return None;
        }
        let mut fb = [0u8; 8];
        fb.copy_from_slice(&buf[56..64]);
        let c_frame = u64::from_le_bytes(fb);
        let now = Instant::now();
        let mut out = None;
        if let Ok(mut st) = DWM_BURST_STATE.lock() {
            if let Some((prev_c, prev_t)) = *st {
                let dt = now.duration_since(prev_t).as_secs_f64();
                if c_frame == prev_c && dt <= 5.0 {
                    // Preserve baseline across 0-frame slices so stalls >= 100 ms are recorded intact.
                    return None;
                }
                if c_frame > prev_c && (0.04..=5.0).contains(&dt) {
                    out = Some((c_frame - prev_c, dt));
                }
            }
            *st = Some((c_frame, now));
        }
        out
    }

    /// Zero-injection foreground-gated DWM present cadence (`fps_est`) and per-PID PDH GPU 3D
    /// engine utilization (`%`). All system DLLs (`dwmapi.dll`, `pdh.dll`, `user32.dll`) are loaded
    /// dynamically so `ark_boost.exe` keeps minimal PE imports.
    pub(crate) fn sample_live_dwm_fps_and_gpu3d(ark_pids: &[u32]) -> (f32, f32) {
        use std::ptr::{null, null_mut};
        use std::sync::{Mutex, OnceLock};
        use std::time::Instant;

        type FnGetFg = unsafe extern "system" fn() -> *mut c_void;
        type FnGetWndPid = unsafe extern "system" fn(*mut c_void, *mut u32) -> u32;
        type FnDwmTiming = unsafe extern "system" fn(*mut c_void, *mut u8) -> i32;
        type FnPdhOpen = unsafe extern "system" fn(*const u16, usize, *mut isize) -> u32;
        type FnPdhClose = unsafe extern "system" fn(isize) -> u32;
        type FnPdhAdd = unsafe extern "system" fn(isize, *const u16, usize, *mut isize) -> u32;
        type FnPdhCollect = unsafe extern "system" fn(isize) -> u32;
        type FnPdhGetArr = unsafe extern "system" fn(isize, u32, *mut u32, *mut u32, *mut u8) -> u32;

        #[repr(C)]
        struct PdhFmtValue {
            c_status: u32,
            double_val: f64,
        }
        #[repr(C)]
        struct PdhFmtItemW {
            sz_name: *const u16,
            fmt_val: PdhFmtValue,
        }

        // Gate DWM cadence strictly on ARK owning the foreground window so desktop refresh never pollutes calib.
        static FG_FNS: OnceLock<Option<(FnGetFg, FnGetWndPid)>> = OnceLock::new();
        let fg_opt = *FG_FNS.get_or_init(|| unsafe {
            let m = LoadLibraryExA(c"user32.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if m == 0 {
                return None;
            }
            let p1 = GetProcAddress(m, c"GetForegroundWindow".as_ptr().cast());
            let p2 = GetProcAddress(m, c"GetWindowThreadProcessId".as_ptr().cast());
            if p1.is_null() || p2.is_null() {
                None
            } else {
                Some((std::mem::transmute_copy(&p1), std::mem::transmute_copy(&p2)))
            }
        });
        let ark_fg = if let Some((f_fg, f_pid)) = fg_opt {
            // SAFETY: queries foreground HWND and owning PID.
            unsafe {
                let hw = f_fg();
                let mut fpid = 0u32;
                if !hw.is_null() {
                    let _ = f_pid(hw, &mut fpid);
                }
                fpid != 0 && ark_pids.contains(&fpid)
            }
        } else {
            false
        };

        static DWM_FN: OnceLock<Option<FnDwmTiming>> = OnceLock::new();
        static DWM_STATE: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
        let mut fps_est = 0.0f32;
        if ark_fg {
            let dwm_opt = *DWM_FN.get_or_init(|| unsafe {
                let m = LoadLibraryExA(c"dwmapi.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
                if m == 0 {
                    return None;
                }
                let p = GetProcAddress(m, c"DwmGetCompositionTimingInfo".as_ptr().cast());
                if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
            });
            if let Some(f_dwm) = dwm_opt {
                let mut buf = [0u8; 292];
                buf[0..4].copy_from_slice(&292u32.to_le_bytes());
                // SAFETY: packed 292-byte DWM_TIMING_INFO buffer with cbSize=292.
                let hr = unsafe { f_dwm(null_mut(), buf.as_mut_ptr()) };
                if hr == 0 {
                    // DWM_TIMING_INFO is 1-byte packed (292 B). On Win10/11 hwnd=NULL leaves per-HWND
                    // cFrameDisplayed@124 zeroed; cFrame@56 tracks live DWM composition frame count.
                    let mut fb = [0u8; 8];
                    fb.copy_from_slice(&buf[56..64]);
                    let c_frame = u64::from_le_bytes(fb);
                    let now = Instant::now();
                    if let Ok(mut st) = DWM_STATE.lock() {
                        if let Some((prev_c, prev_t)) = *st {
                            let dt = now.duration_since(prev_t).as_secs_f64();
                            if c_frame >= prev_c && (0.05..=10.0).contains(&dt) {
                                fps_est = (((c_frame - prev_c) as f64) / dt).clamp(0.0, 540.0) as f32;
                            }
                        }
                        *st = Some((c_frame, now));
                    }
                }
            }
        } else if let Ok(mut st) = DWM_STATE.lock() {
            // Reset cadence baseline when ARK is not foreground so Alt-Tab gaps never skew FPS.
            *st = None;
        }

        struct PdhState {
            query: isize,
            counter: isize,
            close: FnPdhClose,
            collect: FnPdhCollect,
            get_arr: FnPdhGetArr,
            primed: bool,
        }
        impl Drop for PdhState {
            fn drop(&mut self) {
                if self.query != 0 {
                    // SAFETY: closes owned PDH query handle once when dropped/reset.
                    unsafe { let _ = (self.close)(self.query); }
                    self.query = 0;
                }
            }
        }
        static PDH_STATE: Mutex<(Option<PdhState>, Option<Instant>)> = Mutex::new((None, None));
        let mut gpu3d = 0.0f32;
        if !ark_pids.is_empty() {
            if let Ok(mut g) = PDH_STATE.lock() {
                let should_init = g.0.is_none()
                    && g.1.is_none_or(|t| t.elapsed().as_secs() >= 10);
                if should_init {
                    g.1 = Some(Instant::now());
                    // SAFETY: loads System32 pdh.dll once and opens a single GPU Engine counter query.
                    static PDH_MOD: OnceLock<isize> = OnceLock::new();
                    g.0 = unsafe {
                        let m = *PDH_MOD.get_or_init(|| {
                            LoadLibraryExA(c"pdh.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
                        });
                        if m == 0 {
                            None
                        } else {
                            let p_open = GetProcAddress(m, c"PdhOpenQueryW".as_ptr().cast());
                            let p_close = GetProcAddress(m, c"PdhCloseQuery".as_ptr().cast());
                            let p_add = GetProcAddress(m, c"PdhAddEnglishCounterW".as_ptr().cast());
                            let p_col = GetProcAddress(m, c"PdhCollectQueryData".as_ptr().cast());
                            let p_arr = GetProcAddress(m, c"PdhGetFormattedCounterArrayW".as_ptr().cast());
                            if p_open.is_null() || p_close.is_null() || p_add.is_null() || p_col.is_null() || p_arr.is_null() {
                                None
                            } else {
                                let f_open: FnPdhOpen = std::mem::transmute_copy(&p_open);
                                let f_close: FnPdhClose = std::mem::transmute_copy(&p_close);
                                let f_add: FnPdhAdd = std::mem::transmute_copy(&p_add);
                                let f_col: FnPdhCollect = std::mem::transmute_copy(&p_col);
                                let f_arr: FnPdhGetArr = std::mem::transmute_copy(&p_arr);
                                let mut q: isize = 0;
                                if f_open(null(), 0, &mut q) != 0 || q == 0 {
                                    None
                                } else {
                                    let ctr_w: Vec<u16> = "\\GPU Engine(*engtype_3D)\\Utilization Percentage"
                                        .encode_utf16()
                                        .chain(std::iter::once(0))
                                        .collect();
                                    let mut c: isize = 0;
                                    if f_add(q, ctr_w.as_ptr(), 0, &mut c) != 0 || c == 0 {
                                        let _ = f_close(q);
                                        None
                                    } else {
                                        Some(PdhState {
                                            query: q,
                                            counter: c,
                                            close: f_close,
                                            collect: f_col,
                                            get_arr: f_arr,
                                            primed: false,
                                        })
                                    }
                                }
                            }
                        }
                    };
                }
                let mut pdh_reset = false;
                if let Some(ps) = g.0.as_mut() {
                    // SAFETY: valid process-lifetime PDH query/counter handles; takes max per-LUID sum across ark_pids.
                    unsafe {
                        if (ps.collect)(ps.query) != 0 {
                            pdh_reset = true;
                        } else {
                            if !ps.primed {
                                // First sample primes rate counters; format on subsequent ticks.
                                ps.primed = true;
                            } else {
                                let mut buf_sz = 0u32;
                                let mut count = 0u32;
                                // PDH_FMT_DOUBLE = 0x200, PDH_MORE_DATA = 0x8000_07D2
                                let mut rc1 = (ps.get_arr)(ps.counter, 0x200, &mut buf_sz, &mut count, null_mut());
                                if rc1 != 0 && rc1 != 0x8000_07D2 {
                                    pdh_reset = true;
                                }
                                let mut raw: Vec<u64> = Vec::new();
                                let mut rc2 = 1u32;
                                for _attempt in 0..2 {
                                    if rc1 == 0x8000_07D2 && buf_sz > 0 && buf_sz <= 4 * 1024 * 1024 {
                                        raw.resize((buf_sz as usize).div_ceil(8), 0u64);
                                        rc2 = (ps.get_arr)(
                                            ps.counter,
                                            0x200,
                                            &mut buf_sz,
                                            &mut count,
                                            raw.as_mut_ptr().cast(),
                                        );
                                        if rc2 == 0x8000_07D2 {
                                            rc1 = rc2;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                let item_sz = std::mem::size_of::<PdhFmtItemW>();
                                let max_bytes = raw.len().saturating_mul(8);
                                let need_bytes = (count as usize).saturating_mul(item_sz);
                                let raw_start = raw.as_ptr() as usize;
                                let raw_end = raw_start.saturating_add(max_bytes);
                                if rc2 == 0 && need_bytes <= max_bytes {
                                    let items = std::slice::from_raw_parts(
                                        raw.as_ptr() as *const PdhFmtItemW,
                                        count as usize,
                                    );
                                    let mut per_luid: Vec<(String, f64)> = Vec::new();
                                    for it in items {
                                        // Only accept PDH_CSTATUS_VALID_DATA (0) or PDH_CSTATUS_NEW_DATA (1).
                                        if it.fmt_val.c_status > 1
                                            || it.sz_name.is_null()
                                            || !it.fmt_val.double_val.is_finite()
                                        {
                                            continue;
                                        }
                                        let name_addr = it.sz_name as usize;
                                        if name_addr < raw_start || name_addr >= raw_end {
                                            continue;
                                        }
                                        let max_u16 = (raw_end - name_addr) / 2;
                                        let cap = max_u16.min(512);
                                        let mut len = 0usize;
                                        while len < cap && *it.sz_name.add(len) != 0 {
                                            len += 1;
                                        }
                                        let name = String::from_utf16_lossy(std::slice::from_raw_parts(it.sz_name, len));
                                        if let Some(pid) = super::parse_pdh_gpu_engine_pid(&name) {
                                            if ark_pids.contains(&pid) {
                                                let name_lo = name.to_ascii_lowercase();
                                                let luid = name_lo
                                                    .find("luid_")
                                                    .and_then(|s| name_lo[s..].split("_phys_").next())
                                                    .unwrap_or("default");
                                                if let Some(slot) = per_luid.iter_mut().find(|(l, _)| l == luid) {
                                                    slot.1 += it.fmt_val.double_val.max(0.0);
                                                } else {
                                                    per_luid.push((luid.to_string(), it.fmt_val.double_val.max(0.0)));
                                                }
                                            }
                                        }
                                    }
                                    let max_util = per_luid.into_iter().map(|(_, v)| v).fold(0.0f64, f64::max);
                                    gpu3d = max_util.clamp(0.0, 100.0) as f32;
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
}

#[cfg(not(windows))]
mod win_rt {
    pub(crate) fn find_ark_pids() -> Vec<u32> {
        Vec::new()
    }
    pub(crate) fn apply_ark_process_policy(
        _pid: u32,
        _boost_mode: u8,
        _affinity: Option<usize>,
        _allow_affinity: bool,
        _has_asym_l3: bool,
        _vcache_mask: u64,
        _is_hybrid: bool,
    ) -> (bool, bool, bool, f64, &'static str) {
        (false, false, false, 0.0, "os")
    }
    pub(crate) fn sample_ark_io_mb_s(_pid: u32) -> f64 {
        0.0
    }
    pub(crate) fn sample_live_dwm_burst(_ark_pids: &[u32]) -> Option<(u64, f64)> {
        None
    }
    pub(crate) fn sample_live_dwm_fps_and_gpu3d(_ark_pids: &[u32]) -> (f32, f32) {
        (0.0, 0.0)
    }
}

/// Extracts `<PID>` from a PDH GPU Engine instance name like `pid_1234_luid_0x0_..._engtype_3D`.
pub(crate) fn parse_pdh_gpu_engine_pid(name: &str) -> Option<u32> {
    let lo = name.to_ascii_lowercase();
    let rest = lo.strip_prefix("pid_").or_else(|| lo.split("pid_").nth(1))?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}


pub(crate) fn select_preferred_cpu_set_ids(
    entries: &[(u32, u16, u8, u8, u8)],
    has_asym_l3: bool,
    vcache_mask: u64,
    is_hybrid: bool,
) -> Vec<u32> {
    if entries.is_empty() {
        return Vec::new();
    }
    if has_asym_l3 && vcache_mask != 0 {
        let mut target_llcs: Vec<u8> = Vec::new();
        for &(_id, group, logical_idx, _eff, llc) in entries {
            if group == 0 && logical_idx < 64 && (vcache_mask & (1u64 << logical_idx)) != 0
                && !target_llcs.contains(&llc)
            {
                target_llcs.push(llc);
            }
        }
        if !target_llcs.is_empty() {
            let ids: Vec<u32> = entries
                .iter()
                .filter(|&&(_id, g, _l, _e, llc)| g == 0 && target_llcs.contains(&llc))
                .map(|&(id, _, _, _, _)| id)
                .collect();
            if ids.len() >= 4 && ids.len() < entries.len() {
                return ids;
            }
        }
    }
    if is_hybrid {
        let max_eff = entries.iter().map(|&(_, _, _, e, _)| e).max().unwrap_or(0);
        let min_eff = entries.iter().map(|&(_, _, _, e, _)| e).min().unwrap_or(0);
        if max_eff > min_eff {
            let ids: Vec<u32> = entries
                .iter()
                .filter(|&&(_, _, _, e, _)| e == max_eff)
                .map(|&(id, _, _, _, _)| id)
                .collect();
            if ids.len() >= 4 && ids.len() < entries.len() {
                return ids;
            }
        }
    }
    Vec::new()
}

pub(crate) use win_rt::*;

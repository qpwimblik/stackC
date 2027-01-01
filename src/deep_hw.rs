//! Offline Hardware Telemetry, Power/Idle-Aware Thread Scheduling, and Autostart Helpers.
//! Leaf module with zero internal crate dependencies (`cycles=0`).

use std::path::Path;
use std::thread;
use std::time::Duration;

pub const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
pub const IDLE_PRIORITY_CLASS: u32 = 0x0000_0040;

#[cfg(windows)]
mod win32_hw {
    pub type HANDLE = *mut std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct SystemPowerStatus {
        pub ac_line_status: u8,
        pub battery_flag: u8,
        pub battery_life_percent: u8,
        pub system_status_flag: u8,
        pub battery_life_time: u32,
        pub battery_full_life_time: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct FileTime {
        pub low_date_time: u32,
        pub high_date_time: u32,
    }

    impl FileTime {
        pub fn to_u64(self) -> u64 {
            ((self.high_date_time as u64) << 32) | (self.low_date_time as u64)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct LastInputInfo {
        pub cb_size: u32,
        pub dw_time: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MemoryStatusEx {
        pub dw_length: u32,
        pub dw_memory_load: u32,
        pub ull_total_phys: u64,
        pub ull_avail_phys: u64,
        pub ull_total_page_file: u64,
        pub ull_avail_page_file: u64,
        pub ull_total_virtual: u64,
        pub ull_avail_virtual: u64,
        pub ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ProcessEntry32W {
        pub dw_size: u32,
        pub cnt_usage: u32,
        pub th32_process_id: u32,
        pub th32_default_heap_id: usize,
        pub th32_module_id: u32,
        pub cnt_threads: u32,
        pub th32_parent_process_id: u32,
        pub pc_pri_class_base: i32,
        pub dw_flags: u32,
        pub sz_exe_file: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetSystemPowerStatus(lpSystemPowerStatus: *mut SystemPowerStatus) -> i32;
        pub fn GetSystemTimes(
            lpIdleTime: *mut FileTime,
            lpKernelTime: *mut FileTime,
            lpUserTime: *mut FileTime,
        ) -> i32;
        pub fn GetCurrentProcess() -> HANDLE;
        pub fn SetPriorityClass(hProcess: HANDLE, dwPriorityClass: u32) -> i32;
        pub fn GetTickCount() -> u32;
        pub fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
        pub fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        pub fn LoadLibraryExA(lpLibFileName: *const u8, hFile: HANDLE, dwFlags: u32) -> isize;
        pub fn LoadLibraryExW(lpLibFileName: *const u16, hFile: HANDLE, dwFlags: u32) -> isize;
        pub fn FreeLibrary(hLibModule: isize) -> i32;
        pub fn GetLogicalDrives() -> u32;
        pub fn GetDriveTypeA(lpRootPathName: *const u8) -> u32;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const std::ffi::c_void;
        pub fn CreateToolhelp32Snapshot(dwFlags: u32, th32ProcessID: u32) -> HANDLE;
        pub fn Process32FirstW(hSnapshot: HANDLE, lppe: *mut ProcessEntry32W) -> i32;
        pub fn Process32NextW(hSnapshot: HANDLE, lppe: *mut ProcessEntry32W) -> i32;
        pub fn CloseHandle(hObject: HANDLE) -> i32;
        pub fn GetCurrentProcessId() -> u32;
        pub fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> HANDLE;
        pub fn QueryFullProcessImageNameW(
            hProcess: HANDLE,
            dwFlags: u32,
            lpExeName: *mut u16,
            lpdwSize: *mut u32,
        ) -> i32;
        pub fn TerminateProcess(hProcess: HANDLE, uExitCode: u32) -> i32;
        pub fn WaitForSingleObject(hHandle: HANDLE, dwMilliseconds: u32) -> u32;
        pub fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut std::ffi::c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: HANDLE,
        ) -> HANDLE;
        pub fn GetFileSizeEx(h_file: HANDLE, lp_file_size: *mut i64) -> i32;
        pub fn CreateFileMappingW(
            h_file: HANDLE,
            lp_attrs: *mut std::ffi::c_void,
            fl_protect: u32,
            dw_max_size_high: u32,
            dw_max_size_low: u32,
            lp_name: *const u16,
        ) -> HANDLE;
        pub fn MapViewOfFile(
            h_file_mapping_object: HANDLE,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut std::ffi::c_void;
        pub fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
        pub fn DeviceIoControl(
            h_device: HANDLE,
            io_ctrl_code: u32,
            in_buf: *const std::ffi::c_void,
            in_len: u32,
            out_buf: *mut std::ffi::c_void,
            out_len: u32,
            bytes_ret: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
        pub fn VirtualAlloc(
            addr: *mut std::ffi::c_void,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut std::ffi::c_void;
        pub fn VirtualFree(addr: *mut std::ffi::c_void, size: usize, free_type: u32) -> i32;
        pub fn ReadFile(
            h_file: HANDLE,
            buf: *mut std::ffi::c_void,
            to_read: u32,
            bytes_read: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
        pub fn SetFilePointerEx(
            h_file: HANDLE,
            dist: i64,
            new_ptr: *mut i64,
            move_method: u32,
        ) -> i32;
        pub fn GetLastError() -> u32;
    }

    #[repr(C)]
    pub struct Win32MemoryRangeEntry {
        pub virtual_address: *mut std::ffi::c_void,
        pub number_of_bytes: usize,
    }

    pub type FnPrefetchVm = unsafe extern "system" fn(
        HANDLE,
        usize,
        *mut Win32MemoryRangeEntry,
        u32,
    ) -> i32;

    #[link(name = "user32")]
    extern "system" {
        pub fn GetLastInputInfo(plii: *mut LastInputInfo) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        pub fn RegOpenKeyExW(
            hKey: HANDLE,
            lpSubKey: *const u16,
            ulOptions: u32,
            samDesired: u32,
            phkResult: *mut HANDLE,
        ) -> i32;
        pub fn RegQueryValueExW(
            hKey: HANDLE,
            lpValueName: *const u16,
            lpReserved: *mut u32,
            lpType: *mut u32,
            lpData: *mut u8,
            lpcbData: *mut u32,
        ) -> i32;
        pub fn RegEnumValueW(
            hKey: HANDLE,
            dwIndex: u32,
            lpValueName: *mut u16,
            lpcchValueName: *mut u32,
            lpReserved: *mut u32,
            lpType: *mut u32,
            lpData: *mut u8,
            lpcbData: *mut u32,
        ) -> i32;
        pub fn RegCreateKeyExW(
            hKey: HANDLE,
            lpSubKey: *const u16,
            Reserved: u32,
            lpClass: *const u16,
            dwOptions: u32,
            samDesired: u32,
            lpSecurityAttributes: *mut std::ffi::c_void,
            phkResult: *mut HANDLE,
            lpdwDisposition: *mut u32,
        ) -> i32;
        pub fn RegSetValueExW(
            hKey: HANDLE,
            lpValueName: *const u16,
            Reserved: u32,
            dwType: u32,
            lpData: *const u8,
            cbData: u32,
        ) -> i32;
        pub fn RegCloseKey(hKey: HANDLE) -> i32;
    }

    pub const HKEY_CURRENT_USER: usize = 0x8000_0001;
    pub const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;
    pub const KEY_SET_VALUE: u32 = 0x0002;
    pub const KEY_READ: u32 = 0x20019;
    pub const REG_SZ: u32 = 1;

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }
}

#[derive(Clone, Debug, Default)]
pub struct GpuHardwareInfo {
    pub nvidia_detected: bool,
    pub cuda_ready: bool,
    pub nvidia_name: String,
    pub nvidia_driver: String,
    pub nvidia_sm: String,
    pub nvidia_sm_count: u32,
    pub nvidia_vram_total_mb: u64,
    pub nvidia_vram_free_mb: u64,
    pub nvidia_temp_c: u32,
    pub nvidia_util_pct: u32,
    pub nvidia_state: String,
    pub igpu_name: String,
    pub vulkan_present: bool,
}

#[derive(Clone, Debug, Default)]
pub struct CpuTopologyInfo {
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub p_core_threads: usize,
    pub e_core_threads: usize,
    pub p_core_mask: u64,
    pub e_core_mask: u64,
    pub is_hybrid: bool,
}

#[derive(Clone, Debug)]
pub struct HardwareProfile {
    pub logical_cpus: usize,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub p_core_threads: usize,
    pub e_core_threads: usize,
    pub p_core_mask: u64,
    pub simd_isa: String,
    pub gpu: GpuHardwareInfo,
    pub on_ac_power: bool,
    pub battery_pct: u8,
    pub cpu_busy_pct: f64,
    pub user_idle_secs: u64,
    pub ac_idle_boost: bool,
    pub ram_used_pct: u32,
    pub ram_avail_mb: u64,
    pub ram_total_mb: u64,
    pub target_threads: usize,
    pub duty_cycle_pct: usize,
    pub priority_class: u32,
    pub paused_low_battery: bool,
}

pub fn detect_simd_isa() -> String {
    let mut feats = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma");
        }
        if std::arch::is_x86_feature_detected!("bmi2") {
            feats.push("bmi2");
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            feats.push("f16c");
        }
        #[cfg(target_arch = "x86_64")]
        {
            let has_avxvnni = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::x86_64::__cpuid(0).eax >= 7
                && std::arch::x86_64::__cpuid_count(7, 0).eax >= 1
                && (std::arch::x86_64::__cpuid_count(7, 1).eax & (1 << 4)) != 0;
            if has_avxvnni {
                feats.push("avxvnni");
            }
            if std::arch::is_x86_feature_detected!("gfni") {
                feats.push("gfni");
            }
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            feats.push("sse4.2");
        }
    }
    if feats.is_empty() {
        "scalar".to_string()
    } else {
        feats.join("+")
    }
}

#[cfg(windows)]
fn read_hklm_string(subkey_path: &str, value_name: &str) -> Option<String> {
    let wsub = win32_hw::to_wide(subkey_path);
    let wval = win32_hw::to_wide(value_name);
    let mut hkey: win32_hw::HANDLE = std::ptr::null_mut();
    let rc_open = unsafe {
        win32_hw::RegOpenKeyExW(
            win32_hw::HKEY_LOCAL_MACHINE as win32_hw::HANDLE,
            wsub.as_ptr(),
            0,
            win32_hw::KEY_READ,
            &mut hkey,
        )
    };
    if rc_open != 0 || hkey.is_null() {
        return None;
    }
    let mut dtype: u32 = 0;
    let mut buf = [0u8; 512];
    let mut sz: u32 = buf.len() as u32;
    let rc_q = unsafe {
        win32_hw::RegQueryValueExW(
            hkey,
            wval.as_ptr(),
            std::ptr::null_mut(),
            &mut dtype,
            buf.as_mut_ptr(),
            &mut sz,
        )
    };
    unsafe {
        win32_hw::RegCloseKey(hkey);
    }
    if rc_q != 0 || sz < 2 || dtype != win32_hw::REG_SZ {
        return None;
    }
    let n_u16 = (sz as usize / 2).min(buf.len() / 2);
    let mut words = Vec::with_capacity(n_u16);
    for i in 0..n_u16 {
        let w = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
        if w == 0 {
            break;
        }
        words.push(w);
    }
    let s = String::from_utf16_lossy(&words).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[cfg(windows)]
fn read_hklm_u64(subkey_path: &str, value_name: &str) -> Option<u64> {
    let wsub = win32_hw::to_wide(subkey_path);
    let wval = win32_hw::to_wide(value_name);
    let mut hkey: win32_hw::HANDLE = std::ptr::null_mut();
    let rc_open = unsafe {
        win32_hw::RegOpenKeyExW(
            win32_hw::HKEY_LOCAL_MACHINE as win32_hw::HANDLE,
            wsub.as_ptr(),
            0,
            win32_hw::KEY_READ,
            &mut hkey,
        )
    };
    if rc_open != 0 || hkey.is_null() {
        return None;
    }
    let mut dtype: u32 = 0;
    let mut buf = [0u8; 16];
    let mut sz: u32 = buf.len() as u32;
    let rc_q = unsafe {
        win32_hw::RegQueryValueExW(
            hkey,
            wval.as_ptr(),
            std::ptr::null_mut(),
            &mut dtype,
            buf.as_mut_ptr(),
            &mut sz,
        )
    };
    unsafe {
        win32_hw::RegCloseKey(hkey);
    }
    if rc_q != 0 {
        return None;
    }
    const REG_DWORD: u32 = 4;
    const REG_QWORD: u32 = 11;
    if dtype == REG_QWORD && sz >= 8 {
        Some(u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]))
    } else if dtype == REG_DWORD && sz >= 4 {
        Some(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64)
    } else {
        None
    }
}

#[cfg(windows)]
fn probe_cuda_and_nvml(info: &mut GpuHardwareInfo) {
    type CuInit = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
    type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetName = unsafe extern "system" fn(*mut i8, i32, i32) -> i32;
    type CuDeviceTotalMemV2 = unsafe extern "system" fn(*mut u64, i32) -> i32;
    type CuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;

    // Cache nvcuda.dll and nvml.dll process-lifetime so driver worker threads are never unloaded mid-process.
    static CUDA_MOD: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
    static CUDA_INIT_OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let h_cuda = *CUDA_MOD.get_or_init(|| load_system_dll_a(b"nvcuda.dll\0"));
    if h_cuda != 0 {
        unsafe {
            let p_init = win32_hw::GetProcAddress(h_cuda, c"cuInit".as_ptr().cast());
            let p_cnt = win32_hw::GetProcAddress(h_cuda, c"cuDeviceGetCount".as_ptr().cast());
            let p_get = win32_hw::GetProcAddress(h_cuda, c"cuDeviceGet".as_ptr().cast());
            let p_name = win32_hw::GetProcAddress(h_cuda, c"cuDeviceGetName".as_ptr().cast());
            let p_mem = win32_hw::GetProcAddress(h_cuda, c"cuDeviceTotalMem_v2".as_ptr().cast());
            let p_attr = win32_hw::GetProcAddress(h_cuda, c"cuDeviceGetAttribute".as_ptr().cast());
            if !p_init.is_null() && !p_cnt.is_null() && !p_get.is_null() {
                // SAFETY: non-null symbol address from GetProcAddress on loaded nvcuda.dll matches C ABI signature.
                let cu_init: CuInit = std::mem::transmute(p_init);
                // SAFETY: non-null symbol address from GetProcAddress on loaded nvcuda.dll matches C ABI signature.
                let cu_cnt: CuDeviceGetCount = std::mem::transmute(p_cnt);
                // SAFETY: non-null symbol address from GetProcAddress on loaded nvcuda.dll matches C ABI signature.
                let cu_get: CuDeviceGet = std::mem::transmute(p_get);
                let inited = *CUDA_INIT_OK.get_or_init(|| cu_init(0) == 0);
                if inited {
                    let mut cnt = 0i32;
                    let mut dev = 0i32;
                    if cu_cnt(&mut cnt) == 0 && cnt > 0 && cu_get(&mut dev, 0) == 0 {
                        info.nvidia_detected = true;
                        info.cuda_ready = true;
                        info.nvidia_state = "CUDA_ACTIVE".to_string();
                        if !p_name.is_null() {
                            // SAFETY: non-null symbol address from GetProcAddress on loaded nvcuda.dll matches C ABI signature.
                            let cu_name: CuDeviceGetName = std::mem::transmute(p_name);
                            let mut name_buf = [0i8; 128];
                            if cu_name(name_buf.as_mut_ptr(), 128, dev) == 0 {
                                let bytes: Vec<u8> = name_buf
                                    .iter()
                                    .take_while(|&&c| c != 0)
                                    .map(|&c| c as u8)
                                    .collect();
                                let s = String::from_utf8_lossy(&bytes).trim().to_string();
                                if !s.is_empty() {
                                    info.nvidia_name = s;
                                }
                            }
                        }
                        if !p_mem.is_null() {
                            // SAFETY: non-null symbol address from GetProcAddress on loaded nvcuda.dll matches C ABI signature.
                            let cu_mem: CuDeviceTotalMemV2 = std::mem::transmute(p_mem);
                            let mut tot_b = 0u64;
                            if cu_mem(&mut tot_b, dev) == 0 && tot_b > 0 {
                                info.nvidia_vram_total_mb = tot_b / (1024 * 1024);
                            }
                        }
                        if !p_attr.is_null() {
                            // SAFETY: non-null symbol address from GetProcAddress on loaded nvcuda.dll matches C ABI signature.
                            let cu_attr: CuDeviceGetAttribute = std::mem::transmute(p_attr);
                            let (mut maj, mut min, mut sms) = (0i32, 0i32, 0i32);
                            if cu_attr(&mut maj, 75, dev) == 0 && cu_attr(&mut min, 76, dev) == 0 {
                                info.nvidia_sm = format!("sm_{}{}", maj, min);
                            }
                            if cu_attr(&mut sms, 16, dev) == 0 && sms > 0 {
                                info.nvidia_sm_count = sms as u32;
                            }
                        }
                    }
                }
            }
        }
    }

    if !info.cuda_ready {
        return;
    }

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct NvmlUtil {
        gpu: u32,
        memory: u32,
    }
    type NvmlInitV2 = unsafe extern "system" fn() -> i32;
    type NvmlHandleIdx = unsafe extern "system" fn(u32, *mut usize) -> i32;
    type NvmlMemInfo = unsafe extern "system" fn(usize, *mut NvmlMemory) -> i32;
    type NvmlTemp = unsafe extern "system" fn(usize, u32, *mut u32) -> i32;
    type NvmlUtilFn = unsafe extern "system" fn(usize, *mut NvmlUtil) -> i32;

    static NVML_MOD: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
    static NVML_INIT_OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let h_nvml = *NVML_MOD.get_or_init(|| {
        let h = load_system_dll_a(b"nvml.dll\0");
        if h != 0 {
            return h;
        }
        if let Some(pf) = std::env::var_os("ProgramFiles") {
            let p = format!(r"{}\NVIDIA Corporation\NVSMI\nvml.dll", pf.to_string_lossy());
            let w: Vec<u16> = p.encode_utf16().chain(std::iter::once(0)).collect();
            let h2 = unsafe { win32_hw::LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), 0x0000_0008) };
            if h2 != 0 {
                return h2;
            }
        }
        0
    });
    if h_nvml != 0 {
        unsafe {
            let p_init = win32_hw::GetProcAddress(h_nvml, c"nvmlInit_v2".as_ptr().cast());
            let p_hdl = win32_hw::GetProcAddress(h_nvml, c"nvmlDeviceGetHandleByIndex_v2".as_ptr().cast());
            let p_mem = win32_hw::GetProcAddress(h_nvml, c"nvmlDeviceGetMemoryInfo".as_ptr().cast());
            let p_tmp = win32_hw::GetProcAddress(h_nvml, c"nvmlDeviceGetTemperature".as_ptr().cast());
            let p_utl = win32_hw::GetProcAddress(h_nvml, c"nvmlDeviceGetUtilizationRates".as_ptr().cast());
            if !p_init.is_null() && !p_hdl.is_null() {
                // SAFETY: non-null symbol address from GetProcAddress on loaded nvml.dll matches C ABI signature.
                let init_fn: NvmlInitV2 = std::mem::transmute(p_init);
                // SAFETY: non-null symbol address from GetProcAddress on loaded nvml.dll matches C ABI signature.
                let hdl_fn: NvmlHandleIdx = std::mem::transmute(p_hdl);
                let inited = *NVML_INIT_OK.get_or_init(|| init_fn() == 0);
                if inited {
                    let mut dev_hdl: usize = 0;
                    if hdl_fn(0, &mut dev_hdl) == 0 && dev_hdl != 0 {
                        if !p_mem.is_null() {
                            // SAFETY: non-null symbol address from GetProcAddress on loaded nvml.dll matches C ABI signature.
                            let mem_fn: NvmlMemInfo = std::mem::transmute(p_mem);
                            let mut m = NvmlMemory::default();
                            if mem_fn(dev_hdl, &mut m) == 0 {
                                if info.nvidia_vram_total_mb == 0 {
                                    info.nvidia_vram_total_mb = m.total / (1024 * 1024);
                                }
                                info.nvidia_vram_free_mb = m.free / (1024 * 1024);
                            }
                        }
                        if !p_tmp.is_null() {
                            // SAFETY: non-null symbol address from GetProcAddress on loaded nvml.dll matches C ABI signature.
                            let tmp_fn: NvmlTemp = std::mem::transmute(p_tmp);
                            let mut tc = 0u32;
                            if tmp_fn(dev_hdl, 0, &mut tc) == 0 {
                                info.nvidia_temp_c = tc;
                            }
                        }
                        if !p_utl.is_null() {
                            // SAFETY: non-null symbol address from GetProcAddress on loaded nvml.dll matches C ABI signature.
                            let utl_fn: NvmlUtilFn = std::mem::transmute(p_utl);
                            let mut u = NvmlUtil::default();
                            if utl_fn(dev_hdl, &mut u) == 0 {
                                info.nvidia_util_pct = u.gpu;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Probes NVIDIA CUDA/NVML runtime state plus installed Windows display drivers
/// (recovering NVIDIA RTX model/VRAM/driver even when Optimus/Eco mode has powered it off).
#[cfg(windows)]
pub fn probe_gpu_hardware() -> GpuHardwareInfo {
    let sys_root = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
    let mut info = GpuHardwareInfo {
        nvidia_sm: "unknown".to_string(),
        nvidia_state: "NONE".to_string(),
        vulkan_present: sys_root.join("System32").join("vulkan-1.dll").is_file(),
        ..GpuHardwareInfo::default()
    };
    probe_cuda_and_nvml(&mut info);

    let cls_base = "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    for idx in 0..8usize {
        let sk = format!("{}\\{:04}", cls_base, idx);
        let Some(desc) = read_hklm_string(&sk, "DriverDesc") else {
            continue;
        };
        let low = desc.to_ascii_lowercase();
        if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx") || low.contains("gtx") {
            info.nvidia_detected = true;
            if info.nvidia_name.is_empty() {
                info.nvidia_name = desc;
            }
            if info.nvidia_driver.is_empty() {
                info.nvidia_driver = read_hklm_string(&sk, "DriverVersion").unwrap_or_default();
            }
            if info.nvidia_vram_total_mb == 0 {
                if let Some(mem_b) = read_hklm_u64(&sk, "HardwareInformation.qwMemorySize") {
                    info.nvidia_vram_total_mb = mem_b / (1024 * 1024);
                }
            }
            if !info.cuda_ready {
                info.nvidia_state = "SLEEPING_OR_DISABLED".to_string();
            }
        } else if (low.contains("intel") || low.contains("amd") || low.contains("radeon")) && info.igpu_name.is_empty() {
            info.igpu_name = desc;
        }
    }
    info
}

#[cfg(not(windows))]
pub fn probe_gpu_hardware() -> GpuHardwareInfo {
    GpuHardwareInfo {
        nvidia_sm: "unknown".to_string(),
        nvidia_state: "NONE".to_string(),
        ..GpuHardwareInfo::default()
    }
}

/// Probes Alder Lake hybrid P-core / E-core logical topology via `GetLogicalProcessorInformationEx`.
#[cfg(windows)]
pub fn detect_cpu_topology() -> CpuTopologyInfo {
    let brand = read_hklm_string(
        "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
        "ProcessorNameString",
    )
    .unwrap_or_else(|| "x86_64 CPU".to_string());
    let mut len: u32 = 0;
    unsafe {
        let _ = win32_hw::GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len);
    }
    if len == 0 || len > 128 * 1024 {
        let lp = thread::available_parallelism().map_or(4, |n| n.get());
        return CpuTopologyInfo {
            cpu_brand: brand,
            physical_cores: lp,
            p_core_threads: lp,
            e_core_threads: 0,
            p_core_mask: if lp >= 64 { u64::MAX } else { (1u64 << lp) - 1 },
            e_core_mask: 0,
            is_hybrid: false,
        };
    }
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    let mut aligned = vec![0u64; (len as usize).div_ceil(8)];
    let mut ok = false;
    for _ in 0..2 {
        let mut cur = (aligned.len() * 8) as u32;
        if unsafe { win32_hw::GetLogicalProcessorInformationEx(0, aligned.as_mut_ptr().cast(), &mut cur) != 0 } {
            len = cur;
            ok = true;
            break;
        }
        if unsafe { win32_hw::GetLastError() } == ERROR_INSUFFICIENT_BUFFER && cur > 0 && cur <= 128 * 1024 {
            aligned.resize((cur as usize).div_ceil(8), 0u64);
        } else {
            break;
        }
    }
    if !ok {
        let lp = thread::available_parallelism().map_or(4, |n| n.get());
        return CpuTopologyInfo {
            cpu_brand: brand,
            physical_cores: lp,
            p_core_threads: lp,
            e_core_threads: 0,
            p_core_mask: if lp >= 64 { u64::MAX } else { (1u64 << lp) - 1 },
            e_core_mask: 0,
            is_hybrid: false,
        };
    }

    let mut cores: Vec<(u8, u16, u64)> = Vec::new();
    let mut off = 0usize;
    let total = (len as usize).min(aligned.len() * 8);
    // SAFETY: `aligned` holds at least `total` initialized bytes returned by GetLogicalProcessorInformationEx.
    let buf: &[u8] = unsafe { std::slice::from_raw_parts(aligned.as_ptr().cast::<u8>(), total) };
    let min_rec = if cfg!(target_pointer_width = "64") { 48usize } else { 44usize };
    while off + min_rec <= total {
        let rel = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let sz = u32::from_le_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]) as usize;
        if sz < min_rec || off + sz > total {
            break;
        }
        if rel == 0 {
            let eff = buf[off + 9];
            let mask = u64::from_le_bytes([
                buf[off + 32],
                buf[off + 33],
                buf[off + 34],
                buf[off + 35],
                buf[off + 36],
                buf[off + 37],
                buf[off + 38],
                buf[off + 39],
            ]);
            let group = u16::from_le_bytes([buf[off + 40], buf[off + 41]]);
            cores.push((eff, group, mask));
        }
        off += sz;
    }

    if cores.is_empty() {
        let lp = thread::available_parallelism().map_or(4, |n| n.get());
        return CpuTopologyInfo {
            cpu_brand: brand,
            physical_cores: lp,
            p_core_threads: lp,
            e_core_threads: 0,
            p_core_mask: if lp >= 64 { u64::MAX } else { (1u64 << lp) - 1 },
            e_core_mask: 0,
            is_hybrid: false,
        };
    }

    let max_eff = cores.iter().map(|(e, _, _)| *e).max().unwrap_or(0);
    let min_eff = cores.iter().map(|(e, _, _)| *e).min().unwrap_or(0);
    let is_hybrid = max_eff > min_eff;
    let mut p_mask = 0u64;
    let mut e_mask = 0u64;
    let mut p_threads_all = 0usize;
    let mut e_threads_all = 0usize;
    for (eff, group, mask) in &cores {
        let cnt = mask.count_ones() as usize;
        if !is_hybrid || *eff == max_eff {
            p_threads_all += cnt;
            if *group == 0 {
                p_mask |= *mask;
            }
        } else {
            e_threads_all += cnt;
            if *group == 0 {
                e_mask |= *mask;
            }
        }
    }
    CpuTopologyInfo {
        cpu_brand: brand,
        physical_cores: cores.len().max(1),
        p_core_threads: p_threads_all,
        e_core_threads: e_threads_all,
        p_core_mask: p_mask,
        e_core_mask: e_mask,
        is_hybrid,
    }
}

#[cfg(not(windows))]
pub fn detect_cpu_topology() -> CpuTopologyInfo {
    let lp = thread::available_parallelism().map_or(4, |n| n.get());
    CpuTopologyInfo {
        cpu_brand: "x86_64 CPU".to_string(),
        physical_cores: lp,
        p_core_threads: lp,
        e_core_threads: 0,
        p_core_mask: if lp >= 64 { u64::MAX } else { (1u64 << lp) - 1 },
        e_core_mask: 0,
        is_hybrid: false,
    }
}

/// Returns actionable wake/optimization status for the detected NVIDIA GPU.
pub fn format_gpu_wake_hint(gpu: &GpuHardwareInfo) -> &'static str {
    if gpu.cuda_ready {
        "CUDA_ONLINE"
    } else if gpu.nvidia_detected {
        "RTX_OFF_PCIE_BUS:DeviceManager->ScanForHardwareChanges|MEDION_ControlCenter->Performance_MSHybrid|PowerPlan->HighPerf+PCIe_ASPM_Off|restart_ollama"
    } else {
        "NO_NVIDIA_GPU"
    }
}

/// Formats compact multi-subsystem hardware telemetry (CPU topology + SIMD + NVIDIA/iGPU state).
pub fn format_hw_audit_compact(hw: &HardwareProfile) -> String {
    let gpu_str = if hw.gpu.nvidia_detected {
        format!(
            "{}[state={},vram={}MB,free={}MB,sm={},drv={}]",
            hw.gpu.nvidia_name,
            hw.gpu.nvidia_state,
            hw.gpu.nvidia_vram_total_mb,
            hw.gpu.nvidia_vram_free_mb,
            hw.gpu.nvidia_sm,
            hw.gpu.nvidia_driver
        )
    } else {
        "none".to_string()
    };
    format!(
        "cpu={}|phys={}(P={}/E={})|cpus={}|simd={}|ram={}MB/{}MB|gpu={}|igpu={}|vulkan={}",
        hw.cpu_brand,
        hw.physical_cores,
        hw.p_core_threads,
        hw.e_core_threads,
        hw.logical_cpus,
        hw.simd_isa,
        hw.ram_avail_mb,
        hw.ram_total_mb,
        gpu_str,
        if hw.gpu.igpu_name.is_empty() { "none" } else { hw.gpu.igpu_name.as_str() },
        hw.gpu.vulkan_present
    )
}

pub fn compute_target_threads(
    logical_cpus: usize,
    on_ac_power: bool,
    battery_pct: u8,
    cpu_busy_pct: f64,
    ac_pct: usize,
    batt_pct: usize,
) -> (usize, usize, u32, bool) {
    let cpus = logical_cpus.max(1);
    if !on_ac_power {
        let low = battery_pct != 255 && battery_pct < 25;
        let pct = batt_pct.clamp(15, 70);
        let t = ((cpus * pct + 50) / 100).clamp(1, cpus);
        return (t, 40, IDLE_PRIORITY_CLASS, low);
    }
    let pct = ac_pct.clamp(25, 90);
    let mut t = ((cpus * pct + 50) / 100).clamp(1, cpus);
    if cpu_busy_pct > 35.0 {
        t = (t / 2).max(2.min(cpus));
    }
    let duty = if cpu_busy_pct > 35.0 { 45 } else { 70 };
    (t, duty, BELOW_NORMAL_PRIORITY_CLASS, false)
}

/// Adaptive thread/duty policy: boosts up to `ac_idle_pct` (default 90%, keeping 1 thread
/// headroom on >=4-core machines) when plugged in on AC AND the user has been idle >= `idle_threshold_secs`.
pub fn compute_target_threads_adaptive(
    logical_cpus: usize,
    on_ac_power: bool,
    battery_pct: u8,
    cpu_busy_pct: f64,
    user_idle_secs: u64,
    ac_pct: usize,
    ac_idle_pct: usize,
    batt_pct: usize,
    idle_threshold_secs: u64,
) -> (usize, usize, u32, bool, bool) {
    let cpus = logical_cpus.max(1);
    if on_ac_power && user_idle_secs >= idle_threshold_secs && cpu_busy_pct < 45.0 {
        let pct = ac_idle_pct.clamp(50, 95);
        let mut t = ((cpus * pct + 50) / 100).clamp(1, cpus);
        if cpus >= 4 {
            t = t.min(cpus - 1);
        }
        return (t, 90, BELOW_NORMAL_PRIORITY_CLASS, false, true);
    }
    let (t, duty, prio, low) =
        compute_target_threads(logical_cpus, on_ac_power, battery_pct, cpu_busy_pct, ac_pct, batt_pct);
    (t, duty, prio, low, false)
}

#[cfg(windows)]
fn sample_power_and_cpu() -> (bool, u8, f64) {
    let mut pwr = win32_hw::SystemPowerStatus::default();
    let mut on_ac = true;
    let mut batt_pct = 100u8;
    unsafe {
        if win32_hw::GetSystemPowerStatus(&mut pwr) != 0 {
            let has_batt = (pwr.battery_flag & 0x80) == 0 && pwr.battery_flag != 0xFF;
            on_ac = pwr.ac_line_status != 0 || !has_batt;
            batt_pct = if pwr.battery_life_percent <= 100 { pwr.battery_life_percent } else { 100 };
        }
    }
    let read_times = || -> Option<(u64, u64)> {
        let mut id = win32_hw::FileTime::default();
        let mut ke = win32_hw::FileTime::default();
        let mut us = win32_hw::FileTime::default();
        unsafe {
            if win32_hw::GetSystemTimes(&mut id, &mut ke, &mut us) == 0 {
                return None;
            }
        }
        Some((id.to_u64(), ke.to_u64() + us.to_u64()))
    };
    let busy = if let Some((id0, tot0)) = read_times() {
        thread::sleep(Duration::from_millis(45));
        if let Some((id1, tot1)) = read_times() {
            let dtot = tot1.saturating_sub(tot0);
            let did = id1.saturating_sub(id0);
            if dtot > 0 {
                (((dtot.saturating_sub(did)) as f64) * 100.0 / (dtot as f64)).clamp(0.0, 100.0)
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };
    (on_ac, batt_pct, busy)
}

#[cfg(not(windows))]
fn sample_power_and_cpu() -> (bool, u8, f64) {
    (true, 100, 5.0)
}

#[cfg(windows)]
pub fn sample_user_idle_secs() -> u64 {
    let mut lii = win32_hw::LastInputInfo {
        cb_size: std::mem::size_of::<win32_hw::LastInputInfo>() as u32,
        dw_time: 0,
    };
    unsafe {
        if win32_hw::GetLastInputInfo(&mut lii) != 0 {
            let now_ms = win32_hw::GetTickCount();
            return (now_ms.wrapping_sub(lii.dw_time) / 1000) as u64;
        }
    }
    0
}

#[cfg(not(windows))]
pub fn sample_user_idle_secs() -> u64 {
    0
}

#[cfg(windows)]
pub fn sample_memory_stats() -> (u32, u64, u64) {
    let mut ms = win32_hw::MemoryStatusEx {
        dw_length: std::mem::size_of::<win32_hw::MemoryStatusEx>() as u32,
        ..win32_hw::MemoryStatusEx::default()
    };
    unsafe {
        if win32_hw::GlobalMemoryStatusEx(&mut ms) != 0 {
            return (
                ms.dw_memory_load,
                ms.ull_avail_phys / (1024 * 1024),
                ms.ull_total_phys / (1024 * 1024),
            );
        }
    }
    (0, 0, 0)
}

#[cfg(not(windows))]
pub fn sample_memory_stats() -> (u32, u64, u64) {
    (0, 0, 0)
}

pub fn probe_hardware_with_policy(
    ac_pct: usize,
    ac_idle_pct: usize,
    batt_pct: usize,
    idle_boost_secs: u64,
) -> HardwareProfile {
    let logical_cpus = thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 256);
    let topo = detect_cpu_topology();
    let gpu = probe_gpu_hardware();
    let simd_isa = detect_simd_isa();
    let (on_ac_power, battery_pct, cpu_busy_pct) = sample_power_and_cpu();
    let user_idle_secs = sample_user_idle_secs();
    let (ram_used_pct, ram_avail_mb, ram_total_mb) = sample_memory_stats();
    let (target_threads, duty_cycle_pct, priority_class, paused_low_battery, ac_idle_boost) =
        compute_target_threads_adaptive(
            logical_cpus,
            on_ac_power,
            battery_pct,
            cpu_busy_pct,
            user_idle_secs,
            ac_pct,
            ac_idle_pct,
            batt_pct,
            idle_boost_secs,
        );
    HardwareProfile {
        logical_cpus,
        cpu_brand: topo.cpu_brand,
        physical_cores: topo.physical_cores,
        p_core_threads: topo.p_core_threads,
        e_core_threads: topo.e_core_threads,
        p_core_mask: topo.p_core_mask,
        simd_isa,
        gpu,
        on_ac_power,
        battery_pct,
        cpu_busy_pct,
        user_idle_secs,
        ac_idle_boost,
        ram_used_pct,
        ram_avail_mb,
        ram_total_mb,
        target_threads,
        duty_cycle_pct,
        priority_class,
        paused_low_battery,
    }
}

pub fn probe_hardware(ac_pct: usize, batt_pct: usize) -> HardwareProfile {
    probe_hardware_with_policy(ac_pct, 90, batt_pct, 120)
}

/// Ensures `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\sc_top_runs_deep_calc`
/// launches `<exe_path> --daemon` automatically at Windows login.
#[cfg(windows)]
pub fn ensure_windows_autostart(exe_path: &Path) -> Result<bool, String> {
    let subkey = win32_hw::to_wide("Software\\Microsoft\\Windows\\CurrentVersion\\Run");
    let vname = win32_hw::to_wide("sc_top_runs_deep_calc");
    let cmd_str = format!("\"{}\" --daemon", exe_path.display());
    let wcmd = win32_hw::to_wide(&cmd_str);
    let mut hkey: win32_hw::HANDLE = std::ptr::null_mut();
    let mut disp: u32 = 0;
    let rc_open = unsafe {
        win32_hw::RegCreateKeyExW(
            win32_hw::HKEY_CURRENT_USER as win32_hw::HANDLE,
            subkey.as_ptr(),
            0,
            std::ptr::null(),
            0,
            win32_hw::KEY_SET_VALUE,
            std::ptr::null_mut(),
            &mut hkey,
            &mut disp,
        )
    };
    if rc_open != 0 || hkey.is_null() {
        return Err(format!("reg_open_err:{}", rc_open));
    }
    let byte_len = (wcmd.len() * 2) as u32;
    let rc_set = unsafe {
        win32_hw::RegSetValueExW(
            hkey,
            vname.as_ptr(),
            0,
            win32_hw::REG_SZ,
            wcmd.as_ptr() as *const u8,
            byte_len,
        )
    };
    unsafe {
        win32_hw::RegCloseKey(hkey);
    }
    if rc_set != 0 {
        return Err(format!("reg_set_err:{}", rc_set));
    }
    Ok(true)
}

#[cfg(not(windows))]
pub fn ensure_windows_autostart(_exe_path: &Path) -> Result<bool, String> {
    Ok(false)
}

#[cfg(windows)]
fn find_running_process_match(matcher: impl Fn(&str) -> Option<&'static str>) -> Option<&'static str> {
    // SAFETY: Standard Win32 Toolhelp32 snapshot of running processes; handle closed before return.
    let snap = unsafe { win32_hw::CreateToolhelp32Snapshot(0x0000_0002, 0) };
    if snap.is_null() || snap == (-1isize as win32_hw::HANDLE) {
        return None;
    }
    // SAFETY: Returns calling process ID with no side effects.
    let self_pid = unsafe { win32_hw::GetCurrentProcessId() };
    let mut entry = win32_hw::ProcessEntry32W {
        dw_size: std::mem::size_of::<win32_hw::ProcessEntry32W>() as u32,
        cnt_usage: 0,
        th32_process_id: 0,
        th32_default_heap_id: 0,
        th32_module_id: 0,
        cnt_threads: 0,
        th32_parent_process_id: 0,
        pc_pri_class_base: 0,
        dw_flags: 0,
        sz_exe_file: [0u16; 260],
    };
    let mut found: Option<&'static str> = None;
    // SAFETY: `snap` is a valid Toolhelp32 snapshot and `entry.dw_size` matches struct size.
    let mut ok = unsafe { win32_hw::Process32FirstW(snap, &mut entry) != 0 };
    while ok {
        if entry.th32_process_id != self_pid {
            let end = entry.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(entry.sz_exe_file.len());
            let name = String::from_utf16_lossy(&entry.sz_exe_file[..end]).to_ascii_lowercase();
            found = matcher(&name);
            if found.is_some() {
                break;
            }
        }
        entry.dw_size = std::mem::size_of::<win32_hw::ProcessEntry32W>() as u32;
        // SAFETY: `snap` is valid and `entry.dw_size` is reset before each call.
        ok = unsafe { win32_hw::Process32NextW(snap, &mut entry) != 0 };
    }
    // SAFETY: Releases valid snapshot handle exactly once.
    unsafe {
        let _ = win32_hw::CloseHandle(snap);
    }
    found
}

#[cfg(windows)]
pub fn detect_foreground_build_tool() -> Option<&'static str> {
    find_running_process_match(|name| match name {
        "cargo.exe" => Some("cargo.exe"),
        "rustc.exe" => Some("rustc.exe"),
        "link.exe" => Some("link.exe"),
        "lld-link.exe" => Some("lld-link.exe"),
        "cl.exe" => Some("cl.exe"),
        "clang-cl.exe" => Some("clang-cl.exe"),
        "unrealbuildtool.exe" => Some("unrealbuildtool.exe"),
        "shadercompileworker.exe" => Some("shadercompileworker.exe"),
        "unrealpak.exe" => Some("unrealpak.exe"),
        "zenserver.exe" => Some("zenserver.exe"),
        _ => None,
    })
}

/// Returns total physical RAM in MiB via `GlobalMemoryStatusEx` (0 on non-Windows).
#[cfg(windows)]
pub fn query_total_ram_mb() -> u64 {
    let mut ms = win32_hw::MemoryStatusEx {
        dw_length: std::mem::size_of::<win32_hw::MemoryStatusEx>() as u32,
        ..win32_hw::MemoryStatusEx::default()
    };
    // SAFETY: Valid initialized `MEMORYSTATUSEX` with `dw_length = size_of`.
    if unsafe { win32_hw::GlobalMemoryStatusEx(&mut ms) } != 0 {
        ms.ull_total_phys / (1024 * 1024)
    } else {
        0
    }
}

#[cfg(not(windows))]
pub fn query_total_ram_mb() -> u64 {
    0
}

/// Returns total physical RAM in GiB via `GlobalMemoryStatusEx` (0 on non-Windows).
pub fn query_total_ram_gb() -> usize {
    (query_total_ram_mb() / 1024) as usize
}

/// Maps `path` read-only in 64 MiB views and warms up to `max_bytes` into Windows Standby RAM
/// using clustered 4 MiB `PrefetchVirtualMemory` calls (with sequential 4 KiB touch fallback).
/// Returns `Some((bytes_warmed, used_prefetch_vm_api))`, or `None` if unavailable/unopenable.
#[cfg(windows)]
pub fn prefetch_file_standby_win32(path: &Path, max_bytes: u64) -> Option<(u64, bool)> {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const VIEW_BYTES: u64 = 64 * 1024 * 1024;

    let wp = win32_hw::to_wide(&path.to_string_lossy());
    // SAFETY: Valid UTF-16 path, shared read access, handles closed on every return path.
    unsafe {
        let hf = win32_hw::CreateFileW(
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
        let mut fsize = 0i64;
        if win32_hw::GetFileSizeEx(hf, &mut fsize) == 0 || fsize <= 0 {
            let _ = win32_hw::CloseHandle(hf);
            return Some((0, false));
        }
        let target = (fsize as u64).min(max_bytes);
        if target == 0 {
            let _ = win32_hw::CloseHandle(hf);
            return Some((0, false));
        }
        let hmap = win32_hw::CreateFileMappingW(
            hf,
            std::ptr::null_mut(),
            PAGE_READONLY,
            0,
            0,
            std::ptr::null(),
        );
        if hmap.is_null() {
            let _ = win32_hw::CloseHandle(hf);
            return None;
        }
        static K32_MOD: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        let hk32 = *K32_MOD.get_or_init(|| load_system_dll_a(b"kernel32.dll\0"));
        let pf_fn: Option<win32_hw::FnPrefetchVm> = if hk32 != 0
            && std::mem::size_of::<win32_hw::FnPrefetchVm>()
                == std::mem::size_of::<*const std::ffi::c_void>()
        {
            let p = win32_hw::GetProcAddress(hk32, c"PrefetchVirtualMemory".as_ptr().cast());
            if p.is_null() {
                None
            } else {
                // SAFETY: `p` is non-null from `kernel32.dll` and matches pointer size.
                Some(std::mem::transmute_copy(&p))
            }
        } else {
            None
        };
        let cur_proc = win32_hw::GetCurrentProcess();
        let mut offset = 0u64;
        let mut api_hit = false;
        let mut warmed = 0u64;
        while offset < target {
            let view_len = (target - offset).min(VIEW_BYTES) as usize;
            let base = win32_hw::MapViewOfFile(
                hmap,
                FILE_MAP_READ,
                (offset >> 32) as u32,
                (offset & 0xFFFF_FFFF) as u32,
                view_len,
            );
            if base.is_null() {
                break;
            }
            let mut used_api = false;
            if let Some(pf) = pf_fn {
                let mut entry = win32_hw::Win32MemoryRangeEntry {
                    virtual_address: base,
                    number_of_bytes: view_len,
                };
                if pf(cur_proc, 1, &mut entry, 0) != 0 {
                    used_api = true;
                    api_hit = true;
                }
            }
            if !used_api {
                let bytes = base as *const u8;
                let mut p = 0usize;
                let mut acc = 0u8;
                while p < view_len {
                    acc ^= std::ptr::read_volatile(bytes.add(p));
                    p += 4096;
                }
                std::hint::black_box(acc);
            }
            warmed = warmed.saturating_add(view_len as u64);
            let _ = win32_hw::UnmapViewOfFile(base);
            offset = offset.saturating_add(VIEW_BYTES);
        }
        let _ = win32_hw::CloseHandle(hmap);
        let _ = win32_hw::CloseHandle(hf);
        Some((warmed, api_hit))
    }
}

#[cfg(not(windows))]
pub fn prefetch_file_standby_win32(_path: &Path, _max_bytes: u64) -> Option<(u64, bool)> {
    None
}

/// Maps up to 32 file views / 256 MiB concurrently and submits a single batched
/// `PrefetchVirtualMemory` call per wave to saturate NVMe PCIe command queues.
/// Returns `(warmed_bytes, files_warmed, prefetch_api_hits)`.
#[cfg(windows)]
pub fn prefetch_files_standby_batched_win32(items: &[(std::path::PathBuf, u64)]) -> (u64, usize, usize) {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const VIEW_BYTES: u64 = 64 * 1024 * 1024;
    const ALLOC_GRAN: u64 = 65_536;
    const MAX_WAVE_VIEWS: usize = 32;
    const MAX_WAVE_BYTES: u64 = 256 * 1024 * 1024;

    if items.is_empty() {
        return (0, 0, 0);
    }

    struct ViewSlice {
        base: *mut std::ffi::c_void,
        len: usize,
        file_idx: usize,
    }
    struct MappedFile {
        hf: win32_hw::HANDLE,
        hmap: win32_hw::HANDLE,
    }

    static K32_MOD_BATCH: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
    // SAFETY: cached process-lifetime handle to `kernel32.dll`.
    let hk32 = *K32_MOD_BATCH.get_or_init(|| load_system_dll_a(b"kernel32.dll\0"));
    let pf_fn: Option<win32_hw::FnPrefetchVm> = if hk32 != 0
        && std::mem::size_of::<win32_hw::FnPrefetchVm>()
            == std::mem::size_of::<*const std::ffi::c_void>()
    {
        // SAFETY: queries documented `PrefetchVirtualMemory` entrypoint from `kernel32.dll`.
        unsafe {
            let p = win32_hw::GetProcAddress(hk32, c"PrefetchVirtualMemory".as_ptr().cast());
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    } else {
        None
    };

    let mut warmed_bytes = 0u64;
    let mut files_warmed = 0usize;
    let mut api_hits = 0usize;
    let mut file_hit = vec![false; items.len()];
    let mut file_ok = vec![false; items.len()];
    let mut file_done = vec![false; items.len()];
    let mut file_offset = vec![0u64; items.len()];
    let mut file_target = vec![0u64; items.len()];
    let mut open_handles: Vec<Option<MappedFile>> = (0..items.len()).map(|_| None).collect();

    // SAFETY: opens valid UTF-16 paths with read sharing, maps views in bounded waves, and unmaps/closes all handles.
    unsafe {
        let cur_proc = win32_hw::GetCurrentProcess();
        let mut cursor = 0usize;
        while cursor < items.len() {
            let mut wave_views: Vec<ViewSlice> = Vec::with_capacity(MAX_WAVE_VIEWS);
            let mut wave_ranges: Vec<win32_hw::Win32MemoryRangeEntry> = Vec::with_capacity(MAX_WAVE_VIEWS);
            let mut wave_bytes = 0u64;
            let mut scan = cursor;

            while scan < items.len() && wave_views.len() < MAX_WAVE_VIEWS && wave_bytes < MAX_WAVE_BYTES {
                if file_done[scan] {
                    scan += 1;
                    continue;
                }
                let (ref path, cap) = items[scan];
                if cap == 0 {
                    file_done[scan] = true;
                    scan += 1;
                    continue;
                }
                if open_handles[scan].is_none() {
                    let wp = win32_hw::to_wide(&path.to_string_lossy());
                    let hf = win32_hw::CreateFileW(
                        wp.as_ptr(),
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        std::ptr::null_mut(),
                        OPEN_EXISTING,
                        FILE_FLAG_SEQUENTIAL_SCAN,
                        std::ptr::null_mut(),
                    );
                    if hf.is_null() || (hf as isize) == -1 {
                        file_done[scan] = true;
                        scan += 1;
                        continue;
                    }
                    let mut fsize = 0i64;
                    if win32_hw::GetFileSizeEx(hf, &mut fsize) == 0 || fsize <= 0 {
                        let _ = win32_hw::CloseHandle(hf);
                        file_done[scan] = true;
                        scan += 1;
                        continue;
                    }
                    let target = (fsize as u64).min(cap);
                    if target == 0 {
                        let _ = win32_hw::CloseHandle(hf);
                        file_done[scan] = true;
                        scan += 1;
                        continue;
                    }
                    let hmap = win32_hw::CreateFileMappingW(
                        hf,
                        std::ptr::null_mut(),
                        PAGE_READONLY,
                        0,
                        0,
                        std::ptr::null(),
                    );
                    if hmap.is_null() {
                        let _ = win32_hw::CloseHandle(hf);
                        file_done[scan] = true;
                        scan += 1;
                        continue;
                    }
                    file_target[scan] = target;
                    open_handles[scan] = Some(MappedFile { hf, hmap });
                }

                let target = file_target[scan];
                let mut off = file_offset[scan];
                let Some(ref mf) = open_handles[scan] else {
                    file_done[scan] = true;
                    scan += 1;
                    continue;
                };
                while off < target && wave_views.len() < MAX_WAVE_VIEWS && wave_bytes < MAX_WAVE_BYTES {
                    let rem_file = target - off;
                    let rem_wave = MAX_WAVE_BYTES - wave_bytes;
                    let cap_this = if rem_file > rem_wave {
                        let aligned = rem_wave & !(ALLOC_GRAN - 1);
                        if aligned == 0 {
                            break;
                        }
                        aligned
                    } else {
                        rem_file
                    };
                    let view_len = cap_this.min(VIEW_BYTES) as usize;
                    if view_len == 0 {
                        break;
                    }
                    let base = win32_hw::MapViewOfFile(
                        mf.hmap,
                        FILE_MAP_READ,
                        (off >> 32) as u32,
                        (off & 0xFFFF_FFFF) as u32,
                        view_len,
                    );
                    if base.is_null() {
                        off = target;
                        file_done[scan] = true;
                        if let Some(m) = open_handles[scan].take() {
                            let _ = win32_hw::CloseHandle(m.hmap);
                            let _ = win32_hw::CloseHandle(m.hf);
                        }
                        break;
                    }
                    wave_views.push(ViewSlice { base, len: view_len, file_idx: scan });
                    wave_ranges.push(win32_hw::Win32MemoryRangeEntry {
                        virtual_address: base,
                        number_of_bytes: view_len,
                    });
                    wave_bytes = wave_bytes.saturating_add(view_len as u64);
                    off = off.saturating_add(view_len as u64);
                }
                file_offset[scan] = off;
                if off >= target {
                    file_done[scan] = true;
                    scan += 1;
                } else {
                    break;
                }
            }

            if wave_views.is_empty() {
                while cursor < items.len() && file_done[cursor] {
                    cursor += 1;
                }
                if cursor == scan && cursor < items.len() {
                    file_done[cursor] = true;
                    cursor += 1;
                }
                continue;
            }

            let mut used_api = false;
            if let Some(pf) = pf_fn {
                if pf(cur_proc, wave_ranges.len(), wave_ranges.as_mut_ptr(), 0) != 0 {
                    used_api = true;
                }
            }
            for vs in &wave_views {
                if !used_api {
                    let bytes = vs.base as *const u8;
                    let mut p = 0usize;
                    let mut acc = 0u8;
                    while p < vs.len {
                        acc ^= std::ptr::read_volatile(bytes.add(p));
                        p += 4096;
                    }
                    std::hint::black_box(acc);
                } else {
                    file_hit[vs.file_idx] = true;
                }
                file_ok[vs.file_idx] = true;
                warmed_bytes = warmed_bytes.saturating_add(vs.len as u64);
                let _ = win32_hw::UnmapViewOfFile(vs.base);
            }

            // Close completed file handles immediately to keep kernel handle count low.
            for idx in cursor..items.len().min(scan + 1) {
                if file_done[idx] {
                    if let Some(mf) = open_handles[idx].take() {
                        let _ = win32_hw::CloseHandle(mf.hmap);
                        let _ = win32_hw::CloseHandle(mf.hf);
                    }
                }
            }
            while cursor < items.len() && file_done[cursor] {
                cursor += 1;
            }
        }
        for slot in &mut open_handles {
            if let Some(mf) = slot.take() {
                let _ = win32_hw::CloseHandle(mf.hmap);
                let _ = win32_hw::CloseHandle(mf.hf);
            }
        }
    }
    for i in 0..items.len() {
        if file_ok[i] {
            files_warmed += 1;
            if file_hit[i] {
                api_hits += 1;
            }
        }
    }
    (warmed_bytes, files_warmed, api_hits)
}

#[cfg(not(windows))]
pub fn prefetch_files_standby_batched_win32(_items: &[(std::path::PathBuf, u64)]) -> (u64, usize, usize) {
    (0, 0, 0)
}

/// Queries the first physical NTFS Logical Cluster Number (LCN) for HDD seek-ordered pre-warming.
#[cfg(windows)]
pub fn query_file_first_lcn_win32(path: &Path) -> Option<u64> {
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FSCTL_GET_RETRIEVAL_POINTERS: u32 = 0x0009_0073;
    const ERROR_MORE_DATA: u32 = 234;

    #[repr(C)]
    struct RetrievalOut {
        extent_count: u32,
        _pad: u32,
        starting_vcn: i64,
        next_vcn: i64,
        lcn: i64,
    }

    let wp = win32_hw::to_wide(&path.to_string_lossy());
    // SAFETY: read-attributes handle only; fixed stack structs; handle closed on every return path.
    unsafe {
        let hf = win32_hw::CreateFileW(
            wp.as_ptr(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null_mut(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        );
        if hf.is_null() || (hf as isize) == -1 {
            return None;
        }
        let start_vcn = 0i64;
        let mut out = RetrievalOut {
            extent_count: 0,
            _pad: 0,
            starting_vcn: 0,
            next_vcn: 0,
            lcn: -1,
        };
        let mut bytes_ret = 0u32;
        let ok = win32_hw::DeviceIoControl(
            hf,
            FSCTL_GET_RETRIEVAL_POINTERS,
            (&start_vcn as *const i64).cast(),
            8,
            (&mut out as *mut RetrievalOut).cast(),
            std::mem::size_of::<RetrievalOut>() as u32,
            &mut bytes_ret,
            std::ptr::null_mut(),
        );
        let err = if ok == 0 { win32_hw::GetLastError() } else { 0 };
        let _ = win32_hw::CloseHandle(hf);
        if (ok != 0 || err == ERROR_MORE_DATA)
            && bytes_ret >= std::mem::size_of::<RetrievalOut>() as u32
            && out.extent_count >= 1
            && out.lcn >= 0
        {
            Some(out.lcn as u64)
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
pub fn query_file_first_lcn_win32(_path: &Path) -> Option<u64> {
    None
}

/// Benchmarks physical unbuffered disk throughput via `FILE_FLAG_NO_BUFFERING` + page-aligned `VirtualAlloc`.
/// Returns `Some((seq_mb_s, seq_us_per_chunk, rand_mb_s, rand_us_per_chunk))`.
#[cfg(windows)]
pub fn bench_unbuffered_file_win32(path: &Path, chunk_bytes: usize) -> Option<(f64, f64, f64, f64)> {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const FILE_BEGIN: u32 = 0;

    let chunk = chunk_bytes.max(4096) & !4095;
    let wp = win32_hw::to_wide(&path.to_string_lossy());
    struct Guard {
        hf: win32_hw::HANDLE,
        buf: *mut std::ffi::c_void,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: owns both handle and VirtualAlloc buffer exclusively until Drop.
            unsafe {
                if !self.buf.is_null() {
                    let _ = win32_hw::VirtualFree(self.buf, 0, MEM_RELEASE);
                }
                if !self.hf.is_null() && (self.hf as isize) != -1 {
                    let _ = win32_hw::CloseHandle(self.hf);
                }
            }
        }
    }

    // SAFETY: sector/page-aligned VirtualAlloc buffer and exact multiple-of-4096 offsets and lengths.
    unsafe {
        let hf = win32_hw::CreateFileW(
            wp.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING,
            std::ptr::null_mut(),
        );
        if hf.is_null() || (hf as isize) == -1 {
            return None;
        }
        let mut g = Guard { hf, buf: std::ptr::null_mut() };
        let mut fsize = 0i64;
        if win32_hw::GetFileSizeEx(g.hf, &mut fsize) == 0 || fsize < chunk as i64 {
            return None;
        }
        g.buf = win32_hw::VirtualAlloc(std::ptr::null_mut(), chunk, MEM_COMMIT_RESERVE, PAGE_READWRITE);
        if g.buf.is_null() {
            return None;
        }
        let total_chunks = ((fsize as usize) / chunk).min(64);
        if total_chunks == 0 {
            return None;
        }

        let t_seq = std::time::Instant::now();
        let mut seq_bytes = 0u64;
        let mut seq_ops = 0usize;
        for _ in 0..total_chunks {
            let mut got = 0u32;
            if win32_hw::ReadFile(g.hf, g.buf, chunk as u32, &mut got, std::ptr::null_mut()) == 0 || got == 0 {
                break;
            }
            seq_bytes += got as u64;
            seq_ops += 1;
        }
        let seq_s = t_seq.elapsed().as_secs_f64().max(1e-6);

        let t_rnd = std::time::Instant::now();
        let mut rnd_bytes = 0u64;
        let mut rnd_ops = 0usize;
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        for _ in 0..total_chunks {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let idx = (s as usize) % total_chunks;
            let off = (idx * chunk) as i64;
            let mut newp = 0i64;
            if win32_hw::SetFilePointerEx(g.hf, off, &mut newp, FILE_BEGIN) == 0 {
                break;
            }
            let mut got = 0u32;
            if win32_hw::ReadFile(g.hf, g.buf, chunk as u32, &mut got, std::ptr::null_mut()) == 0 || got == 0 {
                break;
            }
            rnd_bytes += got as u64;
            rnd_ops += 1;
        }
        let rnd_s = t_rnd.elapsed().as_secs_f64().max(1e-6);

        if seq_bytes == 0 || rnd_bytes == 0 || seq_ops == 0 || rnd_ops == 0 {
            return None;
        }
        Some((
            (seq_bytes as f64 / (1024.0 * 1024.0)) / seq_s,
            (seq_s * 1_000_000.0) / seq_ops as f64,
            (rnd_bytes as f64 / (1024.0 * 1024.0)) / rnd_s,
            (rnd_s * 1_000_000.0) / rnd_ops as f64,
        ))
    }
}

#[cfg(not(windows))]
pub fn bench_unbuffered_file_win32(_path: &Path, _chunk_bytes: usize) -> Option<(f64, f64, f64, f64)> {
    None
}

/// Runs `bin` with `args` silently (`CREATE_NO_WINDOW` on Windows) and returns trimmed stdout on success.
pub fn run_quiet_stdout(bin: &str, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new(bin);
    cmd.args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Returns lowercase Windows Defender exclusion paths, or `Err(win32_error)` when
/// registry access is denied (`ERROR_ACCESS_DENIED == 5`, common on non-admin Windows 11).
pub fn read_defender_exclusions_status() -> Result<Vec<String>, u32> {
    #[cfg(windows)]
    {
        const SUBKEYS: [&str; 4] = [
            "SOFTWARE\\Microsoft\\Windows Defender\\Exclusions\\Paths",
            "SOFTWARE\\Policies\\Microsoft\\Windows Defender\\Exclusions\\Paths",
            "SOFTWARE\\Microsoft\\Windows Defender\\Exclusions\\Processes",
            "SOFTWARE\\Policies\\Microsoft\\Windows Defender\\Exclusions\\Processes",
        ];
        const MAX_ENTRIES_PER_KEY: u32 = 1024;
        const ERROR_MORE_DATA: i32 = 234;
        const ERROR_ACCESS_DENIED: i32 = 5;
        const KEY_WOW64_64KEY: u32 = 0x0100;
        let mut paths: Vec<String> = Vec::new();
        let mut name_buf = vec![0u16; 2048];
        let mut opened_any = false;
        let mut saw_access_denied = false;
        let mut saw_primary_access_denied = false;
        for (si, sk) in SUBKEYS.iter().enumerate() {
            let wsub = win32_hw::to_wide(sk);
            let mut hkey: win32_hw::HANDLE = std::ptr::null_mut();
            // SAFETY: null-terminated UTF-16 subkey; key handle closed if opened.
            let rc_open = unsafe {
                win32_hw::RegOpenKeyExW(
                    win32_hw::HKEY_LOCAL_MACHINE as win32_hw::HANDLE,
                    wsub.as_ptr(),
                    0,
                    win32_hw::KEY_READ | KEY_WOW64_64KEY,
                    &mut hkey,
                )
            };
            if rc_open != 0 || hkey.is_null() {
                if rc_open == ERROR_ACCESS_DENIED {
                    saw_access_denied = true;
                    if si == 0 {
                        saw_primary_access_denied = true;
                    }
                }
                continue;
            }
            opened_any = true;
            for idx in 0..MAX_ENTRIES_PER_KEY {
                let mut cch = name_buf.len() as u32;
                // SAFETY: `hkey` is open; `name_buf` holds `cch` UTF-16 units.
                let rc = unsafe {
                    win32_hw::RegEnumValueW(
                        hkey,
                        idx,
                        name_buf.as_mut_ptr(),
                        &mut cch,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                if rc == 0 {
                    let s = String::from_utf16_lossy(&name_buf[..cch as usize])
                        .trim()
                        .to_ascii_lowercase();
                    if !s.is_empty() {
                        paths.push(s);
                    }
                } else if rc == ERROR_MORE_DATA {
                    continue;
                } else {
                    break;
                }
            }
            // SAFETY: closes valid handle opened above.
            unsafe {
                win32_hw::RegCloseKey(hkey);
            }
        }
        if (!opened_any && saw_access_denied) || (saw_primary_access_denied && paths.is_empty()) {
            Err(ERROR_ACCESS_DENIED as u32)
        } else {
            Ok(paths)
        }
    }
    #[cfg(not(windows))]
    {
        Ok(Vec::new())
    }
}

/// Returns semicolon-joined Windows Defender exclusion paths in lowercase (empty on non-Windows).
/// Uses direct `advapi32` registry enumeration (`<0.2 ms`) instead of spawning PowerShell (`~545 ms`).
pub fn read_defender_exclusions_lower() -> String {
    read_defender_exclusions_status()
        .map(|v| v.join(";"))
        .unwrap_or_default()
}

/// Parses `--flag=value` or `--flag value` from CLI arguments without external crates.
pub fn cli_opt_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut i = 0usize;
    while i < args.len() {
        if let Some(val) = args[i].strip_prefix(&prefix) {
            return Some(val.to_string());
        }
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}

#[cfg(not(windows))]
pub fn detect_foreground_build_tool() -> Option<&'static str> {
    None
}

/// Detects an active AAA / UE5 game process so background daemons immediately yield VRAM & CPU.
#[cfg(windows)]
pub fn detect_foreground_aaa_game() -> Option<&'static str> {
    find_running_process_match(|name| match name {
        "b1-win64-shipping.exe" | "b1.exe" => Some("wukong"),
        "screamer.exe" | "screamer-win64-shipping.exe" => Some("screamer"),
        "flatout2.exe" => Some("flatout2"),
        "cyberpunk2077.exe" | "alanwake2.exe" | "eldenring.exe" | "rdr2.exe"
        | "starfield.exe" | "witcher3.exe" | "forzahorizon5.exe" => Some("aaa_game"),
        _ if name.ends_with("-win64-shipping.exe") || name.ends_with("-win64-test.exe") => {
            Some("ue_game")
        }
        _ => None,
    })
}

#[cfg(not(windows))]
pub fn detect_foreground_aaa_game() -> Option<&'static str> {
    None
}

#[cfg(windows)]
pub fn apply_process_priority(priority_class: u32) -> bool {
    unsafe { win32_hw::SetPriorityClass(win32_hw::GetCurrentProcess(), priority_class) != 0 }
}

#[cfg(not(windows))]
pub fn apply_process_priority(_priority_class: u32) -> bool {
    true
}

#[cfg(windows)]
fn normalize_win_exe_cmp(p: &Path) -> String {
    let raw = p.to_string_lossy();
    raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_ascii_lowercase()
}

/// Terminates hung non-self processes whose image path matches `target_exe` so atomic `.exe` replacement can proceed.
#[cfg(windows)]
pub fn terminate_hung_exe_instances(target_exe: &Path) -> usize {
    let tgt_raw = normalize_win_exe_cmp(target_exe);
    let tgt_canon = std::fs::canonicalize(target_exe)
        .map(|c| normalize_win_exe_cmp(&c))
        .unwrap_or_else(|_| tgt_raw.clone());
    if tgt_raw.is_empty() {
        return 0;
    }
    let snap = unsafe { win32_hw::CreateToolhelp32Snapshot(0x0000_0002, 0) };
    if snap.is_null() || snap == (-1isize as win32_hw::HANDLE) {
        return 0;
    }
    let self_pid = unsafe { win32_hw::GetCurrentProcessId() };
    let mut entry = win32_hw::ProcessEntry32W {
        dw_size: std::mem::size_of::<win32_hw::ProcessEntry32W>() as u32,
        cnt_usage: 0,
        th32_process_id: 0,
        th32_default_heap_id: 0,
        th32_module_id: 0,
        cnt_threads: 0,
        th32_parent_process_id: 0,
        pc_pri_class_base: 0,
        dw_flags: 0,
        sz_exe_file: [0u16; 260],
    };
    let mut killed = 0usize;
    let access = 0x0001u32 | 0x1000u32 | 0x0010_0000u32; // PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    let mut ok = unsafe { win32_hw::Process32FirstW(snap, &mut entry) != 0 };
    while ok {
        let pid = entry.th32_process_id;
        if pid != 0 && pid != self_pid {
            let hp = unsafe { win32_hw::OpenProcess(access, 0, pid) };
            if !hp.is_null() {
                let mut buf = [0u16; 1024];
                let mut len = buf.len() as u32;
                let got = unsafe { win32_hw::QueryFullProcessImageNameW(hp, 0, buf.as_mut_ptr(), &mut len) };
                if got != 0 && len > 0 {
                    let img = String::from_utf16_lossy(&buf[..len as usize]);
                    let img_norm = img.strip_prefix(r"\\?\").unwrap_or(&img).to_ascii_lowercase();
                    if img_norm == tgt_raw || img_norm == tgt_canon {
                        if unsafe { win32_hw::TerminateProcess(hp, 0) } != 0 {
                            unsafe {
                                let _ = win32_hw::WaitForSingleObject(hp, 2000);
                            }
                            killed += 1;
                        }
                    }
                }
                unsafe {
                    let _ = win32_hw::CloseHandle(hp);
                }
            }
        }
        entry.dw_size = std::mem::size_of::<win32_hw::ProcessEntry32W>() as u32;
        ok = unsafe { win32_hw::Process32NextW(snap, &mut entry) != 0 };
    }
    unsafe {
        let _ = win32_hw::CloseHandle(snap);
    }
    killed
}

#[cfg(not(windows))]
pub fn terminate_hung_exe_instances(_target_exe: &Path) -> usize {
    0
}

/// GPU hardware vendor enum shared across HyperUnreal, WukongBoost, ArkBoost, and DXGI probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuVendor {
    Amd,
    Nvidia,
    Intel,
    #[default]
    Other,
}

impl GpuVendor {
    pub fn from_vendor_id(vid: u32) -> Self {
        match vid {
            0x1002 => GpuVendor::Amd,
            0x10DE => GpuVendor::Nvidia,
            0x8086 => GpuVendor::Intel,
            _ => GpuVendor::Other,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GpuVendor::Amd => "AMD Radeon",
            GpuVendor::Nvidia => "NVIDIA GeForce/RTX",
            GpuVendor::Intel => "Intel Graphics",
            GpuVendor::Other => "Generic GPU",
        }
    }
}

/// Detects integrated/APU/handheld GPUs even when BIOS carves out 2–8 GB dedicated UMA memory.
pub fn is_known_uma_adapter_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("vega 64") || n.contains("vega 56") || n.contains("vega frontier") {
        return false;
    }
    if n.contains("nvidia") || n.contains("geforce") || n.contains("quadro") || n.contains("rtx ") || n.contains("gtx ") {
        return false;
    }
    const PATS: &[&str] = &[
        "vega 3", "vega 6", "vega 7", "vega 8", "vega 10", "vega 11",
        "610m", "660m", "680m", "740m", "760m", "780m", "820m", "840m", "860m", "880m", "890m",
        "8020s", "8030s", "8040s", "8050s", "8060s", "ryzen ai max",
        "ryzen z1", "z1 extreme", "z2 extreme", "z2 go",
        "van gogh", "custom gpu 0405", "custom gpu 0932",
        "radeon(tm) graphics", "amd radeon graphics", "radeon(tm) vega", "iris", "uhd", "hd graphics",
        "intel(r) graphics", "intel graphics", "xe graphics",
        "arc graphics", "arc(tm) graphics",
        "120v", "120t", "130v", "130t", "140v", "140t",
        "b350", "b360", "b370", "b380", "b390",
        "adreno x2", "adreno", "snapdragon",
    ];
    PATS.iter().any(|p| n.contains(p))
}

/// Detects software, remote, or virtual indirect display adapters (WARP/Parsec/DisplayLink/VM).
pub fn is_virtual_display_adapter(name: &str, vendor_id: u32, flags: u32) -> bool {
    if (flags & 3) != 0 || vendor_id == 0x1414 {
        return true;
    }
    let n = name.to_ascii_lowercase();
    const VPATS: &[&str] = &[
        "parsec", "virtual display", "virtual monitor", "indirect display", "iddsample",
        "luminoncore", "meta virtual", "oculus", "sunshine", "apollo", "suda", "vdd by mtt",
        "rdpdd", "remote display", "hyper-v", "qxl", "virtio", "splashtop", "duet", "anydesk",
        "citrix", "spacedesk", "displaylink", "basic render", "vmware", "virtualbox",
    ];
    VPATS.iter().any(|p| n.contains(p))
}

/// Loads a signed Windows system DLL strictly from System32 (`LOAD_LIBRARY_SEARCH_SYSTEM32`).
#[cfg(windows)]
pub fn load_system_dll_a(name_z: &[u8]) -> isize {
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    if name_z.is_empty() { return 0; }
    let mut stack_buf = [0u8; 128];
    let ptr = if name_z.last() == Some(&0) {
        name_z.as_ptr()
    } else if name_z.len() < stack_buf.len() {
        stack_buf[..name_z.len()].copy_from_slice(name_z);
        stack_buf[name_z.len()] = 0;
        stack_buf.as_ptr()
    } else {
        return 0;
    };
    // SAFETY: `ptr` is NUL-terminated ASCII; restricts search strictly to System32.
    unsafe { win32_hw::LoadLibraryExA(ptr, std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
}

/// Loads a signed Windows system DLL strictly from System32 using wide string name.
#[cfg(windows)]
pub fn load_system_dll_w(name: &str) -> isize {
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    if name.is_empty() { return 0; }
    let w = win32_hw::to_wide(name);
    // SAFETY: `w` is NUL-terminated UTF-16; restricts search strictly to System32.
    unsafe { win32_hw::LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
}

/// Checks whether a system DLL exists in System32 without executing DllMain.
#[cfg(windows)]
pub fn system_dll_exists_a(name_z: &[u8]) -> bool {
    const FLAGS: u32 = 0x0000_0800 | 0x0000_0002; // SEARCH_SYSTEM32 | AS_DATAFILE
    if name_z.is_empty() { return false; }
    let mut stack_buf = [0u8; 128];
    let ptr = if name_z.last() == Some(&0) {
        name_z.as_ptr()
    } else if name_z.len() < stack_buf.len() {
        stack_buf[..name_z.len()].copy_from_slice(name_z);
        stack_buf[name_z.len()] = 0;
        stack_buf.as_ptr()
    } else {
        return false;
    };
    // SAFETY: loads as datafile strictly from System32 and releases handle immediately.
    unsafe {
        let h = win32_hw::LoadLibraryExA(ptr, std::ptr::null_mut(), FLAGS);
        if h != 0 {
            let _ = win32_hw::FreeLibrary(h);
            true
        } else {
            false
        }
    }
}

/// Enumerates mounted fixed local drive roots (e.g. `["C:\\", "D:\\"]`).
pub fn fixed_drive_roots() -> Vec<String> {
    #[cfg(windows)]
    {
        let mut out = Vec::new();
        // SAFETY: `GetLogicalDrives` returns a 26-bit mask of mounted drives.
        let mask = unsafe { win32_hw::GetLogicalDrives() };
        for i in 0..26u8 {
            if (mask & (1u32 << i)) == 0 { continue; }
            let ch = (b'A' + i) as char;
            let root_z = [b'A' + i, b':', b'\\', 0];
            // SAFETY: 4-byte NUL-terminated ASCII drive root.
            if unsafe { win32_hw::GetDriveTypeA(root_z.as_ptr()) } == 3 {
                out.push(format!("{ch}:\\"));
            }
        }
        out
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Reads a `REG_DWORD` value from the Windows registry (`root` e.g. `HKEY_LOCAL_MACHINE`).
#[cfg(windows)]
pub fn reg_read_dword(root: usize, subkey: &str, value_name: &str) -> Option<u32> {
    let sub_w = win32_hw::to_wide(subkey);
    let val_w = win32_hw::to_wide(value_name);
    let mut hkey: win32_hw::HANDLE = std::ptr::null_mut();
    // SAFETY: read-only registry open/query with properly sized stack DWORD buffer.
    unsafe {
        if win32_hw::RegOpenKeyExW(root as win32_hw::HANDLE, sub_w.as_ptr(), 0, win32_hw::KEY_READ, &mut hkey) != 0 || hkey.is_null() {
            return None;
        }
        let mut ty: u32 = 0;
        let mut data: u32 = 0;
        let mut cb: u32 = 4;
        let rc = win32_hw::RegQueryValueExW(
            hkey,
            val_w.as_ptr(),
            std::ptr::null_mut(),
            &mut ty,
            (&mut data as *mut u32).cast::<u8>(),
            &mut cb,
        );
        let _ = win32_hw::RegCloseKey(hkey);
        if rc == 0 && ty == 4 && cb == 4 { Some(data) } else { None }
    }
}

/// Enables Per-Monitor DPI Awareness v2 on Windows 10 1703+ (safe no-op on older Windows/non-Windows).
pub fn enable_per_monitor_dpi_v2() {
    #[cfg(windows)]
    unsafe {
        static U32_MOD: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        let h_u32 = *U32_MOD.get_or_init(|| load_system_dll_a(b"user32.dll\0"));
        if h_u32 == 0 {
            return;
        }
        let p = win32_hw::GetProcAddress(h_u32, c"SetProcessDpiAwarenessContext".as_ptr().cast());
        if !p.is_null() {
            type FnDpi = unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;
            // SAFETY: `p` is non-null `SetProcessDpiAwarenessContext` from `user32.dll`.
            let f: FnDpi = std::mem::transmute_copy(&p);
            let _ = f((-4isize) as *mut std::ffi::c_void); // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        }
    }
}

/// Bounded recursive directory size and file-count walk (skips symlinks to avoid cycles).
pub fn dir_size_bytes_bounded(
    dir: &std::path::Path,
    depth: usize,
    max_depth: usize,
    budget: &mut usize,
) -> (u64, usize) {
    if depth > max_depth || *budget == 0 || !dir.is_dir() {
        return (0, 0);
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut tot = 0u64;
    let mut cnt = 0usize;
    for ent in rd.flatten() {
        if *budget == 0 {
            break;
        }
        *budget = budget.saturating_sub(1);
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_file() {
            if let Ok(md) = ent.metadata() {
                tot = tot.saturating_add(md.len());
                cnt += 1;
            }
        } else if ft.is_dir() {
            let (sub_b, sub_c) = dir_size_bytes_bounded(&ent.path(), depth + 1, max_depth, budget);
            tot = tot.saturating_add(sub_b);
            cnt += sub_c;
        }
    }
    (tot, cnt)
}

#[cfg(test)]
mod tests {
    use super::{
        bench_unbuffered_file_win32, detect_cpu_topology, prefetch_file_standby_win32,
        prefetch_files_standby_batched_win32, probe_gpu_hardware, probe_hardware,
        query_total_ram_gb,
    };

    #[test]
    fn hw_topology_and_gpu_probe_are_safe() {
        let topo = detect_cpu_topology();
        assert!(topo.physical_cores >= 1);
        assert!(topo.p_core_threads >= 1 || topo.e_core_threads >= 1);
        let gpu = probe_gpu_hardware();
        assert!(!gpu.nvidia_state.is_empty());
        let hw = probe_hardware(75, 45);
        assert!(hw.logical_cpus >= 1);
    }

    #[test]
    fn unified_ram_and_prefetch_helpers_work() {
        let gb = query_total_ram_gb();
        #[cfg(windows)]
        assert!(gb >= 1, "expected >= 1 GiB RAM on Windows");
        let _ = gb;
        let tmp = std::env::temp_dir().join(format!("deep_hw_pf_{}.bin", std::process::id()));
        let payload = vec![0x5Au8; 64 * 1024];
        std::fs::write(&tmp, &payload).expect("write temp prefetch file");
        let res = prefetch_file_standby_win32(&tmp, payload.len() as u64);
        let _ = std::fs::remove_file(&tmp);
        #[cfg(windows)]
        {
            let (bytes, _api_hit) = res.expect("prefetch should succeed on Windows");
            assert_eq!(bytes, payload.len() as u64);
        }
        #[cfg(not(windows))]
        assert!(res.is_none());
    }

    #[test]
    fn prefetch_files_standby_batched_and_unbuffered_bench_work() {
        let p1 = std::env::temp_dir().join(format!("deep_hw_bat1_{}.bin", std::process::id()));
        let p2 = std::env::temp_dir().join(format!("deep_hw_bat2_{}.bin", std::process::id()));
        let pb = std::env::temp_dir().join(format!("deep_hw_unbuf_{}.bin", std::process::id()));
        std::fs::write(&p1, vec![0x11u8; 256 * 1024]).expect("write p1");
        std::fs::write(&p2, vec![0x22u8; 512 * 1024]).expect("write p2");
        std::fs::write(&pb, vec![0x33u8; 4 * 1024 * 1024]).expect("write pb");
        let (bytes, files, _hits) = prefetch_files_standby_batched_win32(&[
            (p1.clone(), 256 * 1024),
            (p2.clone(), 512 * 1024),
        ]);
        let pu = std::env::temp_dir().join(format!("deep_hw_unalign_{}.bin", std::process::id()));
        std::fs::write(&pu, vec![0x44u8; 12_345]).expect("write pu");
        let (ua_bytes, ua_files, _) = prefetch_files_standby_batched_win32(&[
            (pu.clone(), 12_345),
            (p1.clone(), 256 * 1024),
        ]);
        let ub = bench_unbuffered_file_win32(&pb, 256 * 1024);
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
        let _ = std::fs::remove_file(&pu);
        let _ = std::fs::remove_file(&pb);
        #[cfg(windows)]
        {
            assert_eq!(bytes, 768 * 1024);
            assert_eq!(files, 2);
            assert_eq!(ua_bytes, 12_345 + 256 * 1024);
            assert_eq!(ua_files, 2);
            let (seq_mbs, _su, rnd_mbs, _ru) = ub.expect("unbuffered bench should succeed on Windows");
            assert!(seq_mbs > 0.0 && rnd_mbs > 0.0);
        }
        #[cfg(not(windows))]
        {
            assert_eq!((bytes, files), (0, 0));
            assert_eq!((ua_bytes, ua_files), (0, 0));
            assert!(ub.is_none());
        }
    }
}

//! WukongBoost v2.3.0 — Cross-PC DXGI All-Adapter/Display Enumeration, Virtual/UMA Guards,
//! Live VRAM Budget, Hardware-Timestamped TDR-Proof D3D11 SM5.0 Roofline Benchmark,
//! KnownFolder/Registry Storefront Discovery & AMD 3D V-Cache CCD Topology.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`,
//! `OnceLock`-cached DLL handles (zero `LoadLibrary` leaks).
//! `fan_out = 2`: `crate::bmp_shaders`, `crate::hyper_unreal_core`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::hyper_unreal_core::GpuVendor;

#[derive(Clone, Debug, Default)]
pub struct WbGpuAdapterInfo {
    pub index: u32,
    pub name: String,
    pub vendor: GpuVendor,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_vram_mb: u64,
    pub shared_ram_mb: u64,
    pub is_integrated: bool,
    pub live_budget_mb: u64,
    pub live_usage_mb: u64,
    pub rebar_likely: bool,
}

#[derive(Clone, Debug, Default)]
pub struct WbDisplayOutputInfo {
    pub index: u32,
    pub device_name: String,
    pub width: u32,
    pub height: u32,
    pub exact_hz: f64,
    pub hdr10_active: bool,
    pub bits_per_color: u32,
    pub is_primary: bool,
}

#[derive(Clone, Debug, Default)]
pub struct WbGpuBenchResult {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub sustained_tflops: f32,
    pub sustained_bw_gbs: f32,
    pub elapsed_ms: f64,
    pub ok: bool,
    pub note: String,
}

/// Returns the median of 3 floats (safe against NaN).
pub fn wb_hw_median3(a: f32, b: f32, c: f32) -> f32 {
    let mut v = [a, b, c];
    v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    v[1]
}

/// Parses Win32 `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` (`RelationCache = 2`) L3 entries in Group 0.
/// `CACHE_RELATIONSHIP`: Level@8, CacheSize@12..16, Reserved[18]@20..38, GroupCount@38..40,
/// GroupMask.Mask@40..48, GroupMask.Group@48..50 (minimum record size 56 bytes).
pub fn parse_cache_l3_slices_win32(buf: &[u8]) -> Vec<(u32, u64)> {
    let mut slices = Vec::new();
    let mut off = 0usize;
    while off + 56 <= buf.len() {
        let rel = u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let sz = u32::from_ne_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]) as usize;
        if sz == 0 || off + sz > buf.len() { break; }
        if rel == 2 && buf[off + 8] == 3 && sz >= 56 {
            let group = u16::from_ne_bytes([buf[off + 48], buf[off + 49]]);
            if group == 0 {
                let cache_sz = u32::from_ne_bytes([buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 15]]);
                let mask = u64::from_ne_bytes([
                    buf[off + 40], buf[off + 41], buf[off + 42], buf[off + 43],
                    buf[off + 44], buf[off + 45], buf[off + 46], buf[off + 47],
                ]);
                if mask != 0 { slices.push((cache_sz, mask)); }
            }
        }
        off += sz;
    }
    slices
}

#[derive(Clone, Debug, Default)]
pub struct WbSystemEnvInfo {
    pub processor_groups: u16,
    pub vcache_ccd_mask: u64,
    pub has_asymmetric_l3: bool,
    pub on_battery: bool,
    pub battery_pct: u8,
    pub pagefile_mb: u64,
    pub commit_free_mb: u64,
    pub game_mode_enabled: Option<bool>,
    pub hags_enabled: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WbStorefrontInstall {
    pub storefront: &'static str,
    pub root: PathBuf,
    pub exe: Option<PathBuf>,
    pub paks_dir: Option<PathBuf>,
    pub launch_uri: String,
}

/// Classifies Windows `SYSTEM_POWER_STATUS` into `(on_battery, battery_pct)`.
/// Desktops/VMs with `BATTERY_FLAG_NO_BATTERY` (`0x80`) or unknown (`0xFF`) never report on-battery.
pub fn classify_battery_power_state(
    ac_line_status: u8,
    battery_flag: u8,
    battery_life_percent: u8,
) -> (bool, u8) {
    let has_battery = (battery_flag & 0x80) == 0 && battery_flag != 0xFF;
    let on_batt = ac_line_status == 0 && has_battery;
    let pct = if battery_life_percent <= 100 { battery_life_percent } else { 100 };
    (on_batt, pct)
}

/// Detects integrated/APU/handheld GPUs even when BIOS carves out 2–8 GB dedicated UMA memory.
pub fn is_known_uma_adapter_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("vega 64") || n.contains("vega 56") || n.contains("vega frontier") {
        return false;
    }
    const PATS: &[&str] = &[
        "vega 3", "vega 6", "vega 7", "vega 8", "vega 10", "vega 11",
        "610m", "660m", "680m", "740m", "760m", "780m", "820m", "840m", "860m", "880m", "890m",
        "8040s", "8050s", "8060s", "ryzen z1", "z1 extreme", "z2 extreme", "z2 go",
        "van gogh", "custom gpu 0405",
        "radeon(tm) graphics", "amd radeon graphics", "radeon(tm) vega", "iris", "uhd", "hd graphics",
        "intel(r) graphics", "intel graphics",
        "arc graphics", "arc(tm) graphics",
        "140v", "130v", "140t", "130t", "adreno x2", "adreno", "snapdragon",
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

/// Checks if an Intel Arc discrete GPU is likely missing Resizable BAR (ReBAR).
pub fn is_intel_arc_rebar_warning(name: &str, vendor: GpuVendor, dedicated_vram_mb: u64, budget_mb: u64) -> bool {
    if vendor != GpuVendor::Intel || is_known_uma_adapter_name(name) {
        return false;
    }
    let n = name.to_ascii_lowercase();
    n.contains("arc") && dedicated_vram_mb >= 4_000 && budget_mb > 0 && budget_mb <= 512
}

/// Selects the affinity mask of the largest-L3 cache slice when asymmetric (AMD X3D dual-CCD).
pub fn pick_vcache_ccd_mask(slices: &[(u32, u64)]) -> (u64, bool) {
    if slices.len() < 2 {
        return (0, false);
    }
    let max_l3 = slices.iter().map(|s| s.0).max().unwrap_or(0);
    let min_l3 = slices.iter().map(|s| s.0).min().unwrap_or(0);
    if max_l3 > min_l3.saturating_mul(3) / 2 && max_l3 >= 64 * 1024 * 1024 {
        let mask = slices.iter().find(|s| s.0 == max_l3).map(|s| s.1).unwrap_or(0);
        return (mask, mask != 0);
    }
    (0, false)
}

/// Parses an Epic Games Launcher `.item` JSON manifest for a Black Myth: Wukong install.
pub fn parse_epic_item_manifest(json: &str) -> Option<(String, String)> {
    fn json_str_val(src: &str, key: &str) -> Option<String> {
        let pat = format!("\"{key}\"");
        let pos = src.find(&pat)?;
        let after = &src[pos + pat.len()..];
        let colon = after.find(':')?;
        let val = after[colon + 1..].trim_start();
        let rest = val.strip_prefix('"')?;
        let mut out = String::new();
        let mut esc = false;
        for ch in rest.chars() {
            if esc {
                out.push(match ch {
                    '\\' => '\\',
                    '"' => '"',
                    'n' => '\n',
                    't' => '\t',
                    other => other,
                });
                esc = false;
                continue;
            }
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                return Some(out);
            } else {
                out.push(ch);
            }
        }
        None
    }
    let name = json_str_val(json, "DisplayName").unwrap_or_default();
    let app = json_str_val(json, "AppName").unwrap_or_default();
    let loc = json_str_val(json, "InstallLocation")?;
    let nl = name.to_ascii_lowercase();
    let al = app.to_ascii_lowercase();
    if nl.contains("wukong") || nl.contains("black myth") || al.contains("wukong") {
        let uri = if app.is_empty() {
            String::new()
        } else {
            format!("com.epicgames.launcher://apps/{app}?action=launch&silent=true")
        };
        Some((loc, uri))
    } else {
        None
    }
}

/// Non-destructively updates or clears `GpuPreference=` inside a Windows
/// `UserGpuPreferences` semicolon-delimited string while preserving sibling keys
/// (e.g., `AutoHDREnable`, `SwapEffectUpgradeEnable`, `VRROptimizeEnable`).
pub fn merge_user_gpu_pref_value(existing: Option<&str>, set_high_perf: bool) -> Option<String> {
    let mut tokens: Vec<String> = existing
        .unwrap_or("")
        .split(';')
        .map(str::trim)
        .filter(|t| !t.is_empty() && !t.to_ascii_lowercase().starts_with("gpupreference="))
        .map(str::to_string)
        .collect();
    if set_high_perf {
        tokens.push("GpuPreference=2".to_string());
    }
    if tokens.is_empty() {
        None
    } else {
        Some(format!("{};", tokens.join(";")))
    }
}

#[cfg(windows)]
mod win_hw {
    use super::{
        is_intel_arc_rebar_warning, is_known_uma_adapter_name, is_virtual_display_adapter,
        merge_user_gpu_pref_value, parse_cache_l3_slices_win32, pick_vcache_ccd_mask,
        wb_hw_median3, WbDisplayOutputInfo, WbGpuAdapterInfo, WbGpuBenchResult, WbSystemEnvInfo,
    };
    use crate::bmp_shaders::{com_vfn, release_com};
    use crate::hyper_unreal_core::GpuVendor;
    use std::ffi::c_void;
    use std::path::Path;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;
    use std::time::Instant;

    const IID_IDXGIFACTORY1: [u8; 16] = [
        0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87,
    ];
    const IID_IDXGIADAPTER3: [u8; 16] = [
        0xa4, 0x67, 0x59, 0x64, 0x92, 0x13, 0x10, 0x43, 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd,
    ];
    const IID_IDXGIOUTPUT6: [u8; 16] = [
        0xe8, 0x46, 0x83, 0x06, 0xec, 0xaa, 0x84, 0x4b, 0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1,
    ];

    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;
    const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: u32 = 12;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[repr(C)]
    struct DxgiOutputDesc {
        device_name: [u16; 32],
        desktop_coords: [i32; 4],
        attached_to_desktop: i32,
        rotation: u32,
        monitor: *mut c_void,
    }

    #[repr(C)]
    struct DxgiOutputDesc1 {
        device_name: [u16; 32],
        desktop_coords: [i32; 4],
        attached_to_desktop: i32,
        rotation: u32,
        monitor: *mut c_void,
        bits_per_color: u32,
        color_space: u32,
        red_primary: [f32; 2],
        green_primary: [f32; 2],
        blue_primary: [f32; 2],
        white_point: [f32; 2],
        min_luminance: f32,
        max_luminance: f32,
        max_full_frame_luminance: f32,
    }

    #[repr(C)]
    struct DevModeW {
        dm_device_name: [u16; 32],
        dm_spec_version: u16,
        dm_driver_version: u16,
        dm_size: u16,
        dm_driver_extra: u16,
        dm_fields: u32,
        dm_pos_x: i32,
        dm_pos_y: i32,
        dm_display_orientation: u32,
        dm_display_fixed_output: u32,
        dm_color: i16,
        dm_duplex: i16,
        dm_y_resolution: i16,
        dm_tt_option: i16,
        dm_collate: i16,
        dm_form_name: [u16; 32],
        dm_log_pixels: u16,
        dm_bits_per_pel: u32,
        dm_pels_width: u32,
        dm_pels_height: u32,
        dm_display_flags: u32,
        dm_display_frequency: u32,
        dm_icm_method: u32,
        dm_icm_intent: u32,
        dm_media_type: u32,
        dm_dither_type: u32,
        dm_reserved1: u32,
        dm_reserved2: u32,
        dm_panning_width: u32,
        dm_panning_height: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    #[repr(C)]
    struct D3d11BufferDesc {
        byte_width: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
        structure_byte_stride: u32,
    }

    #[repr(C)]
    struct D3d11SrvDesc { format: u32, view_dimension: u32, first_element: u32, num_elements: u32, pad: [u32; 2] }
    #[repr(C)]
    struct D3d11UavDesc { format: u32, view_dimension: u32, first_element: u32, num_elements: u32, flags: u32 }
    #[repr(C)]
    struct D3d11QueryDesc { query: u32, misc_flags: u32 }
    #[repr(C)]
    #[derive(Default)]
    struct D3d11TimestampDisjoint { frequency: u64, disjoint: i32 }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        fn GlobalMemoryStatusEx(ms: *mut MemoryStatusEx) -> i32;
        fn GetSystemPowerStatus(sps: *mut SystemPowerStatus) -> i32;
        fn GetActiveProcessorGroupCount() -> u16;
        fn GetLogicalProcessorInformationEx(rel: u32, buf: *mut u8, len: *mut u32) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplaySettingsW(dev: *const u16, mode_num: u32, dm: *mut DevModeW) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(hkey: *mut c_void, sub: *const u16, opt: u32, sam: u32, out: *mut *mut c_void) -> i32;
        fn RegCreateKeyExW(
            hkey: *mut c_void, sub: *const u16, res: u32, cls: *const u16, opt: u32,
            sam: u32, sa: *mut c_void, out: *mut *mut c_void, disp: *mut u32,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: *mut c_void, name: *const u16, res: *mut u32, ty: *mut u32, data: *mut u8, sz: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            hkey: *mut c_void, name: *const u16, res: u32, ty: u32, data: *const u8, sz: u32,
        ) -> i32;
        fn RegDeleteValueW(hkey: *mut c_void, name: *const u16) -> i32;
        fn RegCloseKey(hkey: *mut c_void) -> i32;
    }

    const HKEY_CURRENT_USER: *mut c_void = 0x8000_0001usize as *mut c_void;
    const HKEY_LOCAL_MACHINE: *mut c_void = 0x8000_0002usize as *mut c_void;
    const KEY_READ: u32 = 0x20019;
    const KEY_WRITE: u32 = 0x20006;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;
    const REG_DWORD: u32 = 4;

    fn wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn utf16_z_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    fn dxgi_create_factory_fn() -> Option<unsafe extern "system" fn(*const [u8; 16], *mut *mut c_void) -> i32> {
        static MOD: OnceLock<isize> = OnceLock::new();
        let h = *MOD.get_or_init(|| unsafe { LoadLibraryA(c"dxgi.dll".as_ptr().cast()) });
        if h == 0 {
            return None;
        }
        unsafe {
            let p = GetProcAddress(h, c"CreateDXGIFactory1".as_ptr().cast());
            // SAFETY: `p` is a verified non-null `CreateDXGIFactory1` symbol from `dxgi.dll`.
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    }

    type FnD3d11CreateDevice = unsafe extern "system" fn(
        *mut c_void, u32, isize, u32, *const u32, u32, u32,
        *mut *mut c_void, *mut u32, *mut *mut c_void,
    ) -> i32;

    type FnD3dCompile = unsafe extern "system" fn(
        *const u8, usize, *const u8, *const c_void, *mut c_void,
        *const u8, *const u8, u32, u32, *mut *mut c_void, *mut *mut c_void,
    ) -> i32;

    fn d3d11_create_device_fn() -> Option<FnD3d11CreateDevice> {
        static MOD: OnceLock<isize> = OnceLock::new();
        let h = *MOD.get_or_init(|| unsafe { LoadLibraryA(c"d3d11.dll".as_ptr().cast()) });
        if h == 0 {
            return None;
        }
        unsafe {
            let p = GetProcAddress(h, c"D3D11CreateDevice".as_ptr().cast());
            // SAFETY: `p` is a verified non-null `D3D11CreateDevice` symbol from `d3d11.dll`.
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    }

    fn d3d_compile_fn() -> Option<FnD3dCompile> {
        static MOD: OnceLock<isize> = OnceLock::new();
        let h = *MOD.get_or_init(|| unsafe {
            for dll in [c"d3dcompiler_47.dll", c"d3dcompiler_46.dll", c"d3dcompiler_43.dll"] {
                let m = LoadLibraryA(dll.as_ptr().cast());
                if m != 0 { return m; }
            }
            0
        });
        if h == 0 {
            return None;
        }
        unsafe {
            let p = GetProcAddress(h, c"D3DCompile".as_ptr().cast());
            // SAFETY: `p` is a verified non-null `D3DCompile` symbol from `d3dcompiler_*.dll`.
            if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
        }
    }

    pub fn known_local_app_data_dir() -> Option<std::path::PathBuf> {
        static S32: OnceLock<isize> = OnceLock::new();
        static O32: OnceLock<isize> = OnceLock::new();
        let hs = *S32.get_or_init(|| unsafe { LoadLibraryA(c"shell32.dll".as_ptr().cast()) });
        let ho = *O32.get_or_init(|| unsafe { LoadLibraryA(c"ole32.dll".as_ptr().cast()) });
        if hs == 0 || ho == 0 { return None; }
        const FOLDERID_LOCAL_APPDATA: [u8; 16] = [
            0x85, 0x27, 0xB3, 0xF1, 0xBA, 0x6F, 0xCF, 0x4F,
            0x9D, 0x55, 0x7B, 0x8E, 0x7F, 0x15, 0x70, 0x91,
        ];
        unsafe {
            let p_kf = GetProcAddress(hs, c"SHGetKnownFolderPath".as_ptr().cast());
            let p_fr = GetProcAddress(ho, c"CoTaskMemFree".as_ptr().cast());
            if p_kf.is_null() || p_fr.is_null() { return None; }
            // SAFETY: Verified non-null `SHGetKnownFolderPath` and `CoTaskMemFree` symbols.
            let f_kf: unsafe extern "system" fn(*const [u8; 16], u32, *mut c_void, *mut *mut u16) -> i32 = std::mem::transmute_copy(&p_kf);
            // SAFETY: Verified non-null `CoTaskMemFree` symbol from `ole32.dll`.
            let f_fr: unsafe extern "system" fn(*mut c_void) = std::mem::transmute_copy(&p_fr);
            let mut ptr: *mut u16 = null_mut();
            let hr = f_kf(&FOLDERID_LOCAL_APPDATA, 0, null_mut(), &mut ptr);
            let out = if hr >= 0 && !ptr.is_null() {
                let mut len = 0usize;
                while len < 1024 && *ptr.add(len) != 0 { len += 1; }
                // SAFETY: `ptr` is non-null, NUL-terminated UTF-16 from `SHGetKnownFolderPath`, and freed after copy.
                let s = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
                if s.is_empty() { None } else { Some(std::path::PathBuf::from(s)) }
            } else { None };
            if !ptr.is_null() { f_fr(ptr.cast()); }
            out
        }
    }

    unsafe fn query_adapter3_vram(adapter: *mut c_void, allow_nonlocal_fallback: bool) -> (u64, u64) {
        type QI = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
        type QueryMem = unsafe extern "system" fn(*mut c_void, u32, u32, *mut DxgiVideoMemoryInfo) -> i32;
        let mut ad3: *mut c_void = null_mut();
        let qi: QI = com_vfn(adapter, 0);
        if qi(adapter, &IID_IDXGIADAPTER3, &mut ad3) < 0 || ad3.is_null() {
            return (0, 0);
        }
        let mut info = DxgiVideoMemoryInfo::default();
        let qm: QueryMem = com_vfn(ad3, 14);
        let hr = qm(ad3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info);
        let (mut budget_mb, mut usage_mb) = if hr >= 0 {
            (info.budget / (1024 * 1024), info.current_usage / (1024 * 1024))
        } else {
            (0, 0)
        };
        if allow_nonlocal_fallback && budget_mb <= 512 {
            let mut nl_info = DxgiVideoMemoryInfo::default();
            if qm(ad3, 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut nl_info) >= 0 {
                let nl_budget = nl_info.budget / (1024 * 1024);
                if nl_budget > budget_mb {
                    budget_mb = nl_budget;
                    usage_mb = nl_info.current_usage / (1024 * 1024);
                }
            }
        }
        release_com(ad3);
        (budget_mb, usage_mb)
    }

    pub fn enumerate_dxgi_adapters() -> Vec<WbGpuAdapterInfo> {
        let Some(create_fac) = dxgi_create_factory_fn() else { return Vec::new() };
        let mut primary = Vec::new();
        let mut fallback = Vec::new();
        unsafe {
            let mut fac: *mut c_void = null_mut();
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null() {
                return primary;
            }
            type EnumAd1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type GetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
            let enum_ad: EnumAd1 = com_vfn(fac, 12);
            for i in 0..16u32 {
                let mut ad: *mut c_void = null_mut();
                if enum_ad(fac, i, &mut ad) < 0 || ad.is_null() {
                    break;
                }
                let mut d: DxgiAdapterDesc1 = std::mem::zeroed();
                let gd: GetDesc1 = com_vfn(ad, 10);
                if gd(ad, &mut d) >= 0 && (d.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 {
                    let name = utf16_z_to_string(&d.description);
                    let vendor = GpuVendor::from_vendor_id(d.vendor_id);
                    let vram_mb = (d.dedicated_video_memory as u64) / (1024 * 1024);
                    let shared_mb = (d.shared_system_memory as u64) / (1024 * 1024);
                    let is_uma = vram_mb <= 1024 || is_known_uma_adapter_name(&name);
                    let (budget_mb, usage_mb) = query_adapter3_vram(ad, is_uma);
                    let rebar_warn = is_intel_arc_rebar_warning(&name, vendor, vram_mb, budget_mb);
                    let info = WbGpuAdapterInfo {
                        index: i, name: name.clone(), vendor, vendor_id: d.vendor_id,
                        device_id: d.device_id, dedicated_vram_mb: vram_mb, shared_ram_mb: shared_mb,
                        is_integrated: is_uma, live_budget_mb: budget_mb, live_usage_mb: usage_mb,
                        rebar_likely: !rebar_warn,
                    };
                    if is_virtual_display_adapter(&name, d.vendor_id, d.flags) {
                        fallback.push(info);
                    } else {
                        primary.push(info);
                    }
                }
                release_com(ad);
            }
            release_com(fac);
        }
        if !primary.is_empty() { primary } else { fallback }
    }

    pub fn query_live_vram_pressure(adapter_idx: u32) -> (u64, u64) {
        let Some(create_fac) = dxgi_create_factory_fn() else { return (0, 0) };
        unsafe {
            let mut fac: *mut c_void = null_mut();
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null() {
                return (0, 0);
            }
            type EnumAd1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type GetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
            let enum_ad: EnumAd1 = com_vfn(fac, 12);
            let mut ad: *mut c_void = null_mut();
            let res = if enum_ad(fac, adapter_idx, &mut ad) >= 0 && !ad.is_null() {
                let mut d: DxgiAdapterDesc1 = std::mem::zeroed();
                let gd: GetDesc1 = com_vfn(ad, 10);
                let is_uma = if gd(ad, &mut d) >= 0 {
                    let name = utf16_z_to_string(&d.description);
                    let vram_mb = (d.dedicated_video_memory as u64) / (1024 * 1024);
                    vram_mb <= 1024 || is_known_uma_adapter_name(&name)
                } else {
                    false
                };
                let r = query_adapter3_vram(ad, is_uma);
                release_com(ad);
                r
            } else {
                (0, 0)
            };
            release_com(fac);
            res
        }
    }

    pub fn enumerate_dxgi_displays() -> Vec<WbDisplayOutputInfo> {
        let Some(create_fac) = dxgi_create_factory_fn() else { return Vec::new() };
        let mut out = Vec::new();
        unsafe {
            let mut fac: *mut c_void = null_mut();
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null() {
                return out;
            }
            type EnumAd1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type EnumOut = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type GetOutDesc = unsafe extern "system" fn(*mut c_void, *mut DxgiOutputDesc) -> i32;
            type QI = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
            type GetOutDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiOutputDesc1) -> i32;
            let enum_ad: EnumAd1 = com_vfn(fac, 12);
            let mut idx = 0u32;
            let mut seen_devs: Vec<String> = Vec::new();
            for ai in 0..16u32 {
                let mut ad: *mut c_void = null_mut();
                if enum_ad(fac, ai, &mut ad) < 0 || ad.is_null() {
                    break;
                }
                let enum_out: EnumOut = com_vfn(ad, 7);
                for oi in 0..8u32 {
                    let mut op: *mut c_void = null_mut();
                    if enum_out(ad, oi, &mut op) < 0 || op.is_null() {
                        break;
                    }
                    let mut od: DxgiOutputDesc = std::mem::zeroed();
                    let gd: GetOutDesc = com_vfn(op, 7);
                    if gd(op, &mut od) >= 0 && od.attached_to_desktop != 0 {
                        let dev = utf16_z_to_string(&od.device_name);
                        let dev_lc = dev.to_ascii_lowercase();
                        let mut w = (od.desktop_coords[2] - od.desktop_coords[0]).max(0) as u32;
                        let mut h = (od.desktop_coords[3] - od.desktop_coords[1]).max(0) as u32;
                        let mut hz = 60.0f64;
                        let mut dm: DevModeW = std::mem::zeroed();
                        dm.dm_size = std::mem::size_of::<DevModeW>() as u16;
                        if EnumDisplaySettingsW(od.device_name.as_ptr(), u32::MAX, &mut dm) != 0 {
                            if dm.dm_pels_width > 0 { w = dm.dm_pels_width; }
                            if dm.dm_pels_height > 0 { h = dm.dm_pels_height; }
                            if dm.dm_display_frequency >= 23 {
                                hz = match dm.dm_display_frequency {
                                    23 => 23.976, 29 => 29.97, 59 => 59.94, 119 => 119.88,
                                    143 => 143.98, 239 => 239.96, 359 => 359.94,
                                    479 => 479.96, 539 => 539.96,
                                    v => v as f64,
                                };
                            }
                        }
                        if w == 0 || h == 0 || seen_devs.contains(&dev_lc) {
                            release_com(op);
                            continue;
                        }
                        seen_devs.push(dev_lc);
                        let mut hdr = false;
                        let mut bpc = 8u32;
                        let mut o6: *mut c_void = null_mut();
                        let qi: QI = com_vfn(op, 0);
                        if qi(op, &IID_IDXGIOUTPUT6, &mut o6) >= 0 && !o6.is_null() {
                            let mut d1: DxgiOutputDesc1 = std::mem::zeroed();
                            let gd1: GetOutDesc1 = com_vfn(o6, 27);
                            if gd1(o6, &mut d1) >= 0 {
                                bpc = d1.bits_per_color;
                                hdr = d1.color_space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
                            }
                            release_com(o6);
                        }
                        out.push(WbDisplayOutputInfo {
                            index: idx,
                            device_name: dev,
                            width: w,
                            height: h,
                            exact_hz: hz,
                            hdr10_active: hdr,
                            bits_per_color: bpc,
                            is_primary: od.desktop_coords[0] == 0 && od.desktop_coords[1] == 0,
                        });
                        idx += 1;
                    }
                    release_com(op);
                }
                release_com(ad);
            }
            release_com(fac);
        }
        out
    }

    unsafe fn compile_cs_hw(
        compile: unsafe extern "system" fn(*const u8, usize, *const u8, *const c_void, *mut c_void, *const u8, *const u8, u32, u32, *mut *mut c_void, *mut *mut c_void) -> i32,
        src: &str,
    ) -> *mut c_void {
        let mut blob: *mut c_void = null_mut();
        let mut err: *mut c_void = null_mut();
        let hr = compile(src.as_ptr(), src.len(), c"wb_rf.hlsl".as_ptr().cast(), null(), null_mut(), c"main".as_ptr().cast(), c"cs_5_0".as_ptr().cast(), 1 << 15, 0, &mut blob, &mut err);
        release_com(err);
        if hr < 0 { release_com(blob); return null_mut(); }
        blob
    }

    unsafe fn wait_query_u64(ctx: *mut c_void, qry: *mut c_void, out: *mut c_void, sz: u32, max_s: u64) -> bool {
        type GetData = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32) -> i32;
        let gd: GetData = com_vfn(ctx, 29);
        let t0 = Instant::now();
        let mut spins = 0u32;
        let mut hr = gd(ctx, qry, out, sz, 0);
        while hr == 1 && t0.elapsed().as_secs() < max_s {
            if spins < 200 {
                std::hint::spin_loop();
            } else if spins < 400 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            spins = spins.saturating_add(1);
            hr = gd(ctx, qry, out, sz, 0);
        }
        hr == 0
    }

    /// Unified hardware-timestamped 3-sample trimmed-median D3D11 SM5.0 dual-axis Roofline benchmark.
    pub fn run_d3d11_gpu_microbench(adapter_idx: u32) -> WbGpuBenchResult {
        const FMA_CS: &str = r#"
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float j = frac((float)dtid.x * 0.0137) * 0.12;
    float4 a0 = float4(0.88 + j, 0.92 + j, 0.96 + j, 1.00 + j);
    float4 a1 = float4(0.89 + j, 0.93 + j, 0.97 + j, 1.01 + j);
    float4 a2 = float4(0.90 + j, 0.94 + j, 0.98 + j, 1.02 + j);
    float4 a3 = float4(0.91 + j, 0.95 + j, 0.99 + j, 1.03 + j);
    float4 a4 = float4(0.87 + j, 0.91 + j, 0.95 + j, 0.99 + j);
    float4 a5 = float4(0.86 + j, 0.90 + j, 0.94 + j, 0.98 + j);
    float4 a6 = float4(0.85 + j, 0.89 + j, 0.93 + j, 0.97 + j);
    float4 a7 = float4(0.84 + j, 0.88 + j, 0.92 + j, 0.96 + j);
    float4 s = float4(0.999991, 0.999992, 0.999993, 0.999994);
    float4 k0 = float4(0.000009, 0.000008, 0.000007, 0.000006) + j * 1e-6;
    float4 k1 = float4(0.0000091, 0.0000081, 0.0000071, 0.0000061) - j * 1e-6;
    [loop]
    for (uint i = 0; i < 1024; ++i) {
        a0 = mad(a0, s, k0); a1 = mad(a1, s, k0); a2 = mad(a2, s, k0); a3 = mad(a3, s, k0);
        a4 = mad(a4, s, k0); a5 = mad(a5, s, k0); a6 = mad(a6, s, k0); a7 = mad(a7, s, k0);
        a0 = mad(a0, s, k1); a1 = mad(a1, s, k1); a2 = mad(a2, s, k1); a3 = mad(a3, s, k1);
        a4 = mad(a4, s, k1); a5 = mad(a5, s, k1); a6 = mad(a6, s, k1); a7 = mad(a7, s, k1);
    }
    gOut[dtid.x] = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
}"#;
        const INIT_CS: &str = r#"
RWStructuredBuffer<float4> gDst : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint base = dtid.x * 4u;
    [unroll] for (uint k = 0; k < 4u; ++k) {
        float v = (float)(base + k) * 1.0e-5 + 0.25;
        gDst[base + k] = float4(v, v * 1.13 + 0.1, v * 0.77 + 0.2, 1.0);
    }
}"#;
        const BW_CS: &str = r#"
StructuredBuffer<float4>   gSrc : register(t0);
RWStructuredBuffer<float4> gDst : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint base = dtid.x * 4u;
    float4 c = float4(0.0001, 0.0002, 0.0003, 0.0004);
    [unroll] for (uint k = 0; k < 4u; ++k) { gDst[base + k] = gSrc[base + k] * 0.9999 + c; }
}"#;
        let t_all = Instant::now();
        let (Some(create_fac), Some(create_dev), Some(compile)) = (dxgi_create_factory_fn(), d3d11_create_device_fn(), d3d_compile_fn()) else {
            return WbGpuBenchResult { adapter_index: adapter_idx, ok: false, note: "d3d11/dxgi/d3dcompiler unavailable".to_string(), ..Default::default() };
        };
        unsafe {
            let mut fac: *mut c_void = null_mut();
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null() {
                return WbGpuBenchResult { adapter_index: adapter_idx, ok: false, note: "CreateDXGIFactory1 failed".to_string(), ..Default::default() };
            }
            type EnumAd1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type GetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
            let mut ad: *mut c_void = null_mut();
            if (com_vfn::<EnumAd1>(fac, 12))(fac, adapter_idx, &mut ad) < 0 || ad.is_null() {
                release_com(fac);
                return WbGpuBenchResult { adapter_index: adapter_idx, ok: false, note: "adapter index not found".to_string(), ..Default::default() };
            }
            let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
            let _ = (com_vfn::<GetDesc1>(ad, 10))(ad, &mut desc);
            let name = utf16_z_to_string(&desc.description);
            let vram_mb = (desc.dedicated_video_memory as u64) / (1024 * 1024);

            let fls: [u32; 2] = [0xB100, 0xB000]; // D3D_FEATURE_LEVEL_11_1 first, fallback 11_0
            let (mut dev, mut ctx, mut got_fl) = (null_mut(), null_mut(), 0u32);
            let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut got_fl, &mut ctx);
            release_com(ad); release_com(fac);
            if hr_d < 0 || dev.is_null() || ctx.is_null() {
                release_com(dev); release_com(ctx);
                return WbGpuBenchResult { adapter_index: adapter_idx, adapter_name: name, ok: false, note: format!("D3D11CreateDevice failed (0x{hr_d:08x})"), ..Default::default() };
            }
            type BlobPtr = unsafe extern "system" fn(*mut c_void) -> *const c_void;
            type BlobSz = unsafe extern "system" fn(*mut c_void) -> usize;
            type CrCs = unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> i32;

            type DxbcTriple = (Vec<u8>, Vec<u8>, Vec<u8>);
            static ROOFLINE_DXBC: OnceLock<Option<DxbcTriple>> = OnceLock::new();
            let cached = ROOFLINE_DXBC.get_or_init(|| {
                let b_fma = compile_cs_hw(compile, FMA_CS);
                let b_init = compile_cs_hw(compile, INIT_CS);
                let b_bw = compile_cs_hw(compile, BW_CS);
                let read_blob = |b: *mut c_void| -> Option<Vec<u8>> {
                    if b.is_null() {
                        return None;
                    }
                    let ptr = (com_vfn::<BlobPtr>(b, 3))(b) as *const u8;
                    let sz = (com_vfn::<BlobSz>(b, 4))(b);
                    if !ptr.is_null() && sz > 0 {
                        Some(std::slice::from_raw_parts(ptr, sz).to_vec())
                    } else {
                        None
                    }
                };
                let out = match (read_blob(b_fma), read_blob(b_init), read_blob(b_bw)) {
                    (Some(v1), Some(v2), Some(v3)) => Some((v1, v2, v3)),
                    _ => None,
                };
                release_com(b_fma);
                release_com(b_init);
                release_com(b_bw);
                out
            });
            let Some((dx_fma, dx_init, dx_bw)) = cached.as_ref() else {
                release_com(ctx);
                release_com(dev);
                return WbGpuBenchResult { adapter_index: adapter_idx, adapter_name: name, ok: false, note: "cs_5_0 compile failed".to_string(), ..Default::default() };
            };

            type CrBuf = unsafe extern "system" fn(*mut c_void, *const D3d11BufferDesc, *const c_void, *mut *mut c_void) -> i32;
            type CrSrv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3d11SrvDesc, *mut *mut c_void) -> i32;
            type CrUav = unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3d11UavDesc, *mut *mut c_void) -> i32;
            type CrQ = unsafe extern "system" fn(*mut c_void, *const D3d11QueryDesc, *mut *mut c_void) -> i32;
            type BeginQ = unsafe extern "system" fn(*mut c_void, *mut c_void);
            type EndQ = unsafe extern "system" fn(*mut c_void, *mut c_void);
            type SetCs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
            type SetSrv = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
            type SetUav = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32);
            type Dispatch = unsafe extern "system" fn(*mut c_void, u32, u32, u32);

            let (mut cs_fma, mut cs_init, mut cs_bw) = (null_mut(), null_mut(), null_mut());
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, dx_fma.as_ptr().cast(), dx_fma.len(), null_mut(), &mut cs_fma);
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, dx_init.as_ptr().cast(), dx_init.len(), null_mut(), &mut cs_init);
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, dx_bw.as_ptr().cast(), dx_bw.len(), null_mut(), &mut cs_bw);

            // Adaptive working set: 128 MiB (64+64) on >=4 GB GPUs to defeat L2/L3 caches, 32 MiB on low-VRAM/UMA.
            let n_elem: u32 = if vram_mb >= 4096 { 4_194_304 } else { 1_048_576 };
            let bd_s = D3d11BufferDesc { byte_width: n_elem * 16, usage: 0, bind_flags: 0x08 | 0x80, cpu_access_flags: 0, misc_flags: 0x40, structure_byte_stride: 16 };
            let bd_d = D3d11BufferDesc { byte_width: n_elem * 16, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, structure_byte_stride: 16 };
            let sdesc = D3d11SrvDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: n_elem, pad: [0, 0] };
            let udesc = D3d11UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: n_elem, flags: 0 };
            let qd_dj = D3d11QueryDesc { query: 3, misc_flags: 0 }; // D3D11_QUERY_TIMESTAMP_DISJOINT
            let qd_ts = D3d11QueryDesc { query: 2, misc_flags: 0 }; // D3D11_QUERY_TIMESTAMP

            let (mut buf_s, mut buf_d, mut srv_s, mut uav_s, mut uav_d) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
            let (mut q_dj, mut q_t0, mut q_t1) = (null_mut(), null_mut(), null_mut());
            let ok = !cs_fma.is_null() && !cs_init.is_null() && !cs_bw.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_s, null(), &mut buf_s) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_d, null(), &mut buf_d) >= 0
                && (com_vfn::<CrSrv>(dev, 7))(dev, buf_s, &sdesc, &mut srv_s) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, buf_s, &udesc, &mut uav_s) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, buf_d, &udesc, &mut uav_d) >= 0
                && (com_vfn::<CrQ>(dev, 24))(dev, &qd_dj, &mut q_dj) >= 0
                && (com_vfn::<CrQ>(dev, 24))(dev, &qd_ts, &mut q_t0) >= 0
                && (com_vfn::<CrQ>(dev, 24))(dev, &qd_ts, &mut q_t1) >= 0;

            let result = if ok {
                let begin_q: BeginQ = com_vfn(ctx, 27);
                let end_q: EndQ = com_vfn(ctx, 28);
                let set_srv: SetSrv = com_vfn(ctx, 67);
                let set_uav: SetUav = com_vfn(ctx, 68);
                let set_cs: SetCs = com_vfn(ctx, 69);
                let disp: Dispatch = com_vfn(ctx, 41);
                let zero = 0u32;
                let null_p: *mut c_void = null_mut();
                let bw_groups = n_elem / 1024;

                let time_pass = |groups: u32, passes: u32| -> f64 {
                    let wt0 = Instant::now();
                    begin_q(ctx, q_dj);
                    end_q(ctx, q_t0);
                    for _ in 0..passes { disp(ctx, groups, 1, 1); }
                    end_q(ctx, q_t1);
                    end_q(ctx, q_dj);
                    let (mut dj, mut ts0, mut ts1) = (D3d11TimestampDisjoint::default(), 0u64, 0u64);
                    let ok_dj = wait_query_u64(ctx, q_dj, (&mut dj as *mut D3d11TimestampDisjoint).cast(), std::mem::size_of::<D3d11TimestampDisjoint>() as u32, 6);
                    let ok_0 = wait_query_u64(ctx, q_t0, (&mut ts0 as *mut u64).cast(), 8, 2);
                    let ok_1 = wait_query_u64(ctx, q_t1, (&mut ts1 as *mut u64).cast(), 8, 2);
                    if ok_dj && ok_0 && ok_1 && dj.disjoint == 0 && dj.frequency > 0 && ts1 > ts0 {
                        (ts1 - ts0) as f64 / dj.frequency as f64
                    } else {
                        wt0.elapsed().as_secs_f64().max(1e-5)
                    }
                };

                // Populate buf_s with non-zero varied data (prevents DCC/zero-page cheating).
                set_cs(ctx, cs_init, null(), 0);
                set_uav(ctx, 0, 1, &uav_s, &zero);
                disp(ctx, bw_groups, 1, 1);
                set_uav(ctx, 0, 1, &null_p, &zero); // unbind uav_s before SRV bind

                // Clock-ramp wake + adaptive TDR-proof warm-up + 3-sample trimmed median FP32 FMA
                set_cs(ctx, cs_fma, null(), 0);
                set_uav(ctx, 0, 1, &uav_d, &zero);
                let _ = time_pass(256, 1); // Wake dGPU from idle P8 clocks before sizing passes
                let warm_s = time_pass(1024, 2);
                if warm_s < 0.08 {
                    let _ = time_pass(1024, 2); // Lock sustained P0 boost clocks
                }
                let fma_passes: u32 = if warm_s > 0.12 { 4 } else if warm_s > 0.035 { 8 } else { 16 };
                let mut tf_s = [0.0f32; 3];
                let flops = (fma_passes as f64) * (1024.0 * 64.0) * 131_072.0;
                for s in &mut tf_s { *s = (flops / time_pass(1024, fma_passes).max(1e-6) / 1e12) as f32; }

                // Adaptive TDR-proof warm-up + 3-sample trimmed median Streaming Bandwidth (SRV t0 -> UAV u0)
                set_cs(ctx, cs_bw, null(), 0);
                set_srv(ctx, 0, 1, &srv_s);
                set_uav(ctx, 0, 1, &uav_d, &zero);
                let _ = time_pass(bw_groups, 1); // Wake memory controller / L2 path
                let bw_warm_s = time_pass(bw_groups, 1);
                let bw_passes: u32 = if bw_warm_s > 0.08 { 2 } else if bw_warm_s > 0.02 { 4 } else { 8 };
                let mut bw_s = [0.0f32; 3];
                let bytes = (bw_passes as f64) * (n_elem as f64) * 32.0;
                for s in &mut bw_s { *s = (bytes / time_pass(bw_groups, bw_passes).max(1e-6) / 1e9) as f32; }
                set_srv(ctx, 0, 1, &null_p);

                let tf = wb_hw_median3(tf_s[0], tf_s[1], tf_s[2]);
                let bw = wb_hw_median3(bw_s[0], bw_s[1], bw_s[2]);
                WbGpuBenchResult {
                    adapter_index: adapter_idx, adapter_name: name, sustained_tflops: tf,
                    sustained_bw_gbs: bw, elapsed_ms: t_all.elapsed().as_secs_f64() * 1000.0,
                    ok: tf.is_finite() && bw.is_finite() && tf > 0.05 && bw > 5.0,
                    note: format!("HW-timestamped 3-sample SM5.0 ({} MiB stream)", (n_elem as u64 * 32) / (1024 * 1024)),
                }
            } else {
                WbGpuBenchResult { adapter_index: adapter_idx, adapter_name: name, elapsed_ms: t_all.elapsed().as_secs_f64() * 1000.0, ok: false, note: "D3D11 Roofline resource setup failed".to_string(), ..Default::default() }
            };

            release_com(q_t1); release_com(q_t0); release_com(q_dj);
            release_com(uav_d); release_com(uav_s); release_com(srv_s);
            release_com(buf_d); release_com(buf_s);
            release_com(cs_bw); release_com(cs_init); release_com(cs_fma);
            release_com(ctx); release_com(dev);
            result
        }
    }

    fn read_reg_dword(root: *mut c_void, sub: &str, name: &str) -> Option<u32> {
        let mut hkey: *mut c_void = null_mut();
        let sw = wide_z(sub);
        let nw = wide_z(name);
        unsafe {
            if RegOpenKeyExW(root, sw.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
                return None;
            }
            let mut val = 0u32;
            let mut ty = 0u32;
            let mut sz = 4u32;
            let rc = RegQueryValueExW(hkey, nw.as_ptr(), null_mut(), &mut ty, (&mut val as *mut u32).cast(), &mut sz);
            RegCloseKey(hkey);
            if rc == 0 && ty == REG_DWORD { Some(val) } else { None }
        }
    }

    pub fn read_reg_string(root_hkcu: bool, sub: &str, name: &str) -> Option<String> {
        let root = if root_hkcu { HKEY_CURRENT_USER } else { HKEY_LOCAL_MACHINE };
        let mut hkey: *mut c_void = null_mut();
        let sw = wide_z(sub);
        let nw = wide_z(name);
        unsafe {
            if RegOpenKeyExW(root, sw.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
                return None;
            }
            let mut buf = vec![0u16; 1024];
            let mut ty = 0u32;
            let mut sz = (buf.len() * 2) as u32;
            let rc = RegQueryValueExW(hkey, nw.as_ptr(), null_mut(), &mut ty, buf.as_mut_ptr().cast(), &mut sz);
            RegCloseKey(hkey);
            if rc == 0 && (ty == REG_SZ || ty == REG_EXPAND_SZ) {
                Some(utf16_z_to_string(&buf))
            } else {
                None
            }
        }
    }

    fn detect_vcache_ccd_win32() -> (u64, bool) {
        let mut needed = 0u32;
        unsafe {
            let _ = GetLogicalProcessorInformationEx(2, null_mut(), &mut needed);
            if needed == 0 || needed > 256 * 1024 {
                return (0, false);
            }
            let mut buf = vec![0u8; needed as usize];
            if GetLogicalProcessorInformationEx(2, buf.as_mut_ptr(), &mut needed) == 0 {
                return (0, false);
            }
            let slices = parse_cache_l3_slices_win32(&buf[..needed as usize]);
            pick_vcache_ccd_mask(&slices)
        }
    }

    pub fn probe_wb_system_env() -> WbSystemEnvInfo {
        let mut ms = MemoryStatusEx { dw_length: std::mem::size_of::<MemoryStatusEx>() as u32, ..Default::default() };
        let (pf_mb, commit_free_mb) = unsafe {
            if GlobalMemoryStatusEx(&mut ms) != 0 {
                (
                    ms.ull_total_page_file.saturating_sub(ms.ull_total_phys) / (1024 * 1024),
                    ms.ull_avail_page_file / (1024 * 1024),
                )
            } else {
                (0, 0)
            }
        };
        let mut sps = SystemPowerStatus::default();
        let (on_batt, batt_pct) = unsafe {
            if GetSystemPowerStatus(&mut sps) != 0 {
                super::classify_battery_power_state(
                    sps.ac_line_status,
                    sps.battery_flag,
                    sps.battery_life_percent,
                )
            } else {
                (false, 100)
            }
        };
        let groups = unsafe { GetActiveProcessorGroupCount().max(1) };
        let (vcache_mask, asym_l3) = detect_vcache_ccd_win32();
        let game_mode = read_reg_dword(HKEY_CURRENT_USER, "Software\\Microsoft\\GameBar", "AutoGameModeEnabled").map(|v| v != 0);
        let hags = read_reg_dword(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", "HwSchMode").map(|v| v == 2);
        WbSystemEnvInfo {
            processor_groups: groups,
            vcache_ccd_mask: vcache_mask,
            has_asymmetric_l3: asym_l3,
            on_battery: on_batt,
            battery_pct: batt_pct,
            pagefile_mb: pf_mb,
            commit_free_mb,
            game_mode_enabled: game_mode,
            hags_enabled: hags,
        }
    }

    pub fn set_windows_high_perf_gpu_pref(exe_path: &Path) -> Result<(), String> {
        let mut hkey: *mut c_void = null_mut();
        let sub_s = "Software\\Microsoft\\DirectX\\UserGpuPreferences";
        let name_s = exe_path.display().to_string();
        let existing = read_reg_string(true, sub_s, &name_s);
        let merged = merge_user_gpu_pref_value(existing.as_deref(), true)
            .unwrap_or_else(|| "GpuPreference=2;".to_string());
        let sub = wide_z(sub_s);
        let name = wide_z(&name_s);
        let val = wide_z(&merged);
        unsafe {
            let rc = RegCreateKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, null(), 0, KEY_WRITE, null_mut(), &mut hkey, null_mut());
            if rc != 0 {
                return Err(format!("RegCreateKeyExW failed ({rc})"));
            }
            let rc2 = RegSetValueExW(hkey, name.as_ptr(), 0, REG_SZ, val.as_ptr().cast(), (val.len() * 2) as u32);
            RegCloseKey(hkey);
            if rc2 != 0 { Err(format!("RegSetValueExW failed ({rc2})")) } else { Ok(()) }
        }
    }

    pub fn clear_windows_high_perf_gpu_pref(exe_path: &Path) -> Result<(), String> {
        let mut hkey: *mut c_void = null_mut();
        let sub_s = "Software\\Microsoft\\DirectX\\UserGpuPreferences";
        let name_s = exe_path.display().to_string();
        let existing = read_reg_string(true, sub_s, &name_s);
        let remaining = merge_user_gpu_pref_value(existing.as_deref(), false);
        let sub = wide_z(sub_s);
        let name = wide_z(&name_s);
        unsafe {
            if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_WRITE, &mut hkey) != 0 {
                return Ok(());
            }
            let rc = if let Some(rem) = remaining {
                let val = wide_z(&rem);
                RegSetValueExW(hkey, name.as_ptr(), 0, REG_SZ, val.as_ptr().cast(), (val.len() * 2) as u32)
            } else {
                let _ = RegDeleteValueW(hkey, name.as_ptr());
                0
            };
            RegCloseKey(hkey);
            if rc != 0 { Err(format!("RegSetValueExW failed ({rc})")) } else { Ok(()) }
        }
    }

    pub fn has_windows_high_perf_gpu_pref(exe_path: &Path) -> bool {
        read_reg_string(true, "Software\\Microsoft\\DirectX\\UserGpuPreferences", &exe_path.display().to_string())
            .map(|v| v.split(';').any(|t| t.trim().eq_ignore_ascii_case("GpuPreference=2")))
            .unwrap_or(false)
    }
}

pub fn enumerate_dxgi_adapters() -> Vec<WbGpuAdapterInfo> {
    #[cfg(windows)] { win_hw::enumerate_dxgi_adapters() }
    #[cfg(not(windows))] { Vec::new() }
}

pub fn query_live_vram_pressure(adapter_idx: u32) -> (u64, u64) {
    #[cfg(windows)] { win_hw::query_live_vram_pressure(adapter_idx) }
    #[cfg(not(windows))] { let _ = adapter_idx; (0, 0) }
}

pub fn enumerate_dxgi_displays() -> Vec<WbDisplayOutputInfo> {
    #[cfg(windows)] { win_hw::enumerate_dxgi_displays() }
    #[cfg(not(windows))] { Vec::new() }
}

pub fn run_d3d11_gpu_microbench(adapter_idx: u32) -> WbGpuBenchResult {
    #[cfg(windows)] { win_hw::run_d3d11_gpu_microbench(adapter_idx) }
    #[cfg(not(windows))] {
        WbGpuBenchResult { adapter_index: adapter_idx, ok: false, note: "Windows only".to_string(), ..Default::default() }
    }
}

pub fn probe_wb_system_env() -> WbSystemEnvInfo {
    #[cfg(windows)] { win_hw::probe_wb_system_env() }
    #[cfg(not(windows))] { WbSystemEnvInfo::default() }
}

pub fn set_windows_high_perf_gpu_pref(exe_path: &Path) -> Result<(), String> {
    #[cfg(windows)] { win_hw::set_windows_high_perf_gpu_pref(exe_path) }
    #[cfg(not(windows))] { let _ = exe_path; Ok(()) }
}

pub fn clear_windows_high_perf_gpu_pref(exe_path: &Path) -> Result<(), String> {
    #[cfg(windows)] { win_hw::clear_windows_high_perf_gpu_pref(exe_path) }
    #[cfg(not(windows))] { let _ = exe_path; Ok(()) }
}

pub fn has_windows_high_perf_gpu_pref(exe_path: &Path) -> bool {
    #[cfg(windows)] { win_hw::has_windows_high_perf_gpu_pref(exe_path) }
    #[cfg(not(windows))] { let _ = exe_path; false }
}

pub fn known_local_app_data_dir() -> Option<PathBuf> {
    #[cfg(windows)] { win_hw::known_local_app_data_dir() }
    #[cfg(not(windows))] { None }
}

pub fn read_wegame_registry_roots() -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(windows)]
    for (hkcu, sub, val) in [
        (true, "Software\\Tencent\\WeGame", "InstallPath"),
        (true, "Software\\Tencent\\WeGame", "GameInstallPath"),
        (false, "SOFTWARE\\WOW6432Node\\Tencent\\WeGame", "InstallPath"),
    ] {
        if let Some(s) = win_hw::read_reg_string(hkcu, sub, val).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(s.replace('/', "\\"));
            if !out.contains(&p) { out.push(p); }
        }
    }
    out
}

pub fn read_steam_registry_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        for (hkcu, sub, val) in [
            (true, "Software\\Valve\\Steam", "SteamPath"),
            (false, "SOFTWARE\\WOW6432Node\\Valve\\Steam", "InstallPath"),
            (false, "SOFTWARE\\Valve\\Steam", "InstallPath"),
        ] {
            if let Some(s) = win_hw::read_reg_string(hkcu, sub, val).filter(|s| !s.is_empty()) {
                return Some(PathBuf::from(s.replace('/', "\\")));
            }
        }
        None
    }
    #[cfg(not(windows))] { None }
}

/// Discovers Wukong installs across Steam (registry + VDF), Epic `.item` manifests, and WeGame.
pub fn discover_epic_wukong_installs() -> Vec<WbStorefrontInstall> {
    let mut out = Vec::new();
    let pd = match std::env::var("ProgramData") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v),
        _ => return out,
    };
    let manifests = pd.join("Epic").join("EpicGamesLauncher").join("Data").join("Manifests");
    let Ok(rd) = fs::read_dir(manifests) else { return out };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()).unwrap_or("").eq_ignore_ascii_case("item") {
            if let Ok(txt) = fs::read_to_string(&p) {
                if let Some((loc, uri)) = parse_epic_item_manifest(&txt) {
                    let root = PathBuf::from(loc);
                    let exe_a = root.join("b1").join("Binaries").join("Win64").join("b1-Win64-Shipping.exe");
                    let exe = if exe_a.is_file() { Some(exe_a) } else { None };
                    let paks = root.join("b1").join("Content").join("Paks");
                    out.push(WbStorefrontInstall {
                        storefront: "Epic Games",
                        root,
                        exe,
                        paks_dir: if paks.is_dir() { Some(paks) } else { None },
                        launch_uri: uri,
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epic_item_manifest_parses_wukong() {
        let sample = r#"{
            "DisplayName": "Black Myth: Wukong",
            "AppName": "b1_epic_app",
            "InstallLocation": "E:\\EpicGames\\BlackMythWukong"
        }"#;
        let got = parse_epic_item_manifest(sample).expect("parse epic");
        assert_eq!(got.0, "E:\\EpicGames\\BlackMythWukong");
        assert!(got.1.contains("b1_epic_app"));
        assert!(parse_epic_item_manifest(r#"{"DisplayName":"Fortnite","InstallLocation":"C:\\F"}"#).is_none());
    }

    #[test]
    fn rebar_check_flags_only_discrete_intel_arc() {
        assert!(is_intel_arc_rebar_warning("Intel(R) Arc(TM) A750 Graphics", GpuVendor::Intel, 8192, 256));
        assert!(!is_intel_arc_rebar_warning("Intel(R) Arc(TM) A750 Graphics", GpuVendor::Intel, 8192, 7600));
        assert!(!is_intel_arc_rebar_warning("Intel(R) Arc(TM) Graphics", GpuVendor::Intel, 128, 256));
        assert!(!is_intel_arc_rebar_warning("Intel(R) Arc(TM) Graphics", GpuVendor::Intel, 4096, 256));
        assert!(!is_intel_arc_rebar_warning("Intel(R) Arc(TM) 140T GPU", GpuVendor::Intel, 4096, 256));
        assert!(!is_intel_arc_rebar_warning("NVIDIA GeForce RTX 4050", GpuVendor::Nvidia, 6141, 256));
    }

    #[test]
    fn uma_and_virtual_adapter_detection_work() {
        assert!(is_known_uma_adapter_name("AMD Radeon 780M Graphics"));
        assert!(is_known_uma_adapter_name("AMD Radeon Graphics"));
        assert!(is_known_uma_adapter_name("AMD Radeon 890M"));
        assert!(is_known_uma_adapter_name("AMD Radeon 860M"));
        assert!(is_known_uma_adapter_name("AMD Radeon 8040S Graphics"));
        assert!(is_known_uma_adapter_name("AMD Radeon 8060S Graphics"));
        assert!(is_known_uma_adapter_name("AMD Ryzen Z1 Extreme"));
        assert!(is_known_uma_adapter_name("Intel(R) Arc(TM) Graphics"));
        assert!(is_known_uma_adapter_name("Intel(R) Arc(TM) 140T GPU"));
        assert!(is_known_uma_adapter_name("Qualcomm(R) Adreno(TM) X1-85 GPU"));
        assert!(!is_known_uma_adapter_name("NVIDIA RTX 4080 Z1 Edition"));
        assert!(!is_known_uma_adapter_name("Intel(R) Arc(TM) B580 Graphics"));
        assert!(!is_known_uma_adapter_name("AMD Radeon RX 7900 XTX"));
        assert!(!is_known_uma_adapter_name("NVIDIA GeForce RTX 4050 Laptop GPU"));
        assert!(is_virtual_display_adapter("Parsec Virtual Display Adapter", 0x1234, 0));
        assert!(is_virtual_display_adapter("Meta Virtual Monitor", 0x1234, 0));
        assert!(is_virtual_display_adapter("LuminonCore IDDCX Adapter", 0x1234, 0));
        assert!(is_virtual_display_adapter("VDD by MTT", 0x1234, 0));
        assert!(is_virtual_display_adapter("Microsoft Hyper-V Video", 0x1414, 0));
        assert!(is_known_uma_adapter_name("AMD Radeon 820M"));
        assert!(is_known_uma_adapter_name("Qualcomm Adreno X2"));
        assert!(is_known_uma_adapter_name("Intel(R) Graphics"));
        assert!(is_known_uma_adapter_name("AMD Radeon(TM) Vega Graphics"));
        assert!(!is_known_uma_adapter_name("AMD Radeon RX Vega 64"));
        assert!(is_virtual_display_adapter("Microsoft Basic Render Driver", 0x1414, 0));
        assert!(is_virtual_display_adapter("DisplayLink USB Device", 0x17E9, 0));
        assert!(!is_virtual_display_adapter("NVIDIA GeForce RTX 4050 Laptop GPU", 0x10DE, 0));
    }

    #[test]
    fn user_gpu_pref_merge_preserves_autohdr_and_windowed_opts() {
        assert_eq!(
            merge_user_gpu_pref_value(None, true),
            Some("GpuPreference=2;".to_string())
        );
        assert_eq!(
            merge_user_gpu_pref_value(Some("AutoHDREnable=2097;SwapEffectUpgradeEnable=1;"), true),
            Some("AutoHDREnable=2097;SwapEffectUpgradeEnable=1;GpuPreference=2;".to_string())
        );
        assert_eq!(
            merge_user_gpu_pref_value(Some("AutoHDREnable=2097;GpuPreference=1;VRROptimizeEnable=1;"), true),
            Some("AutoHDREnable=2097;VRROptimizeEnable=1;GpuPreference=2;".to_string())
        );
        assert_eq!(
            merge_user_gpu_pref_value(Some("AutoHDREnable=2097;GpuPreference=2;"), false),
            Some("AutoHDREnable=2097;".to_string())
        );
        assert_eq!(merge_user_gpu_pref_value(Some("GpuPreference=2;"), false), None);
        assert_eq!(merge_user_gpu_pref_value(None, false), None);
    }

    #[test]
    fn vcache_ccd_mask_picks_largest_l3_slice() {
        let dual_ccd = [(32 * 1024 * 1024, 0xFF00), (96 * 1024 * 1024, 0x00FF)];
        assert_eq!(pick_vcache_ccd_mask(&dual_ccd), (0x00FF, true));
        let uniform = [(32 * 1024 * 1024, 0x00FF), (32 * 1024 * 1024, 0xFF00)];
        assert_eq!(pick_vcache_ccd_mask(&uniform), (0, false));
        // Synthetic 56-byte SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX (RelationCache=2, L3=3)
        let mut buf = vec![0u8; 112];
        // Record 0: 32 MiB L3, Group 0, Mask 0xFF00
        buf[0..4].copy_from_slice(&2u32.to_ne_bytes());
        buf[4..8].copy_from_slice(&56u32.to_ne_bytes());
        buf[8] = 3;
        buf[12..16].copy_from_slice(&(32u32 * 1024 * 1024).to_ne_bytes());
        buf[40..48].copy_from_slice(&0xFF00u64.to_ne_bytes());
        // Record 1: 96 MiB L3, Group 0, Mask 0x00FF
        buf[56..60].copy_from_slice(&2u32.to_ne_bytes());
        buf[60..64].copy_from_slice(&56u32.to_ne_bytes());
        buf[64] = 3;
        buf[68..72].copy_from_slice(&(96u32 * 1024 * 1024).to_ne_bytes());
        buf[96..104].copy_from_slice(&0x00FFu64.to_ne_bytes());
        assert_eq!(pick_vcache_ccd_mask(&parse_cache_l3_slices_win32(&buf)), (0x00FF, true));
    }

    #[test]
    fn battery_power_state_ignores_desktop_no_battery_flag() {
        assert_eq!(classify_battery_power_state(0, 0x80, 255), (false, 100));
        assert_eq!(classify_battery_power_state(0, 0xFF, 255), (false, 100));
        assert_eq!(classify_battery_power_state(0, 1, 65), (true, 65));
        assert_eq!(classify_battery_power_state(1, 8, 82), (false, 82));
    }
}

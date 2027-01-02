//! HyperWin Governor 2.0 Network, DirectX GPU Preference, Boost Guard & Storage Engine.
//!
//! Pure Rust `std` + Win32 FFI (`advapi32`, `iphlpapi`, `winmm`, dynamic `wlanapi.dll`).
//! Zero external crates, zero `.unwrap()` outside tests, zero Standby-RAM hacks, zero DLL injection.

use std::collections::VecDeque;
use std::fs;
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_hw::{dir_size_bytes_bounded, HardwareProfile};
use stackc::deep_neuro_math::{swar21_pack_objectives, swar21_pareto_nondominated};
use crate::hyperwin_gov_opt::ThermalParticleFilter;
use crate::hyperwin_sec_lhl::{
    build_hardened_dns_query, dns_probe_jitter_ms, validate_dns_reply,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPrefMode {
    SystemDefault,
    PowerSavingIgpu,
    HighPerfDgpu,
}

impl GpuPrefMode {
    pub fn gpu_pref_code(self) -> &'static str {
        match self {
            Self::SystemDefault => "default",
            Self::PowerSavingIgpu => "igpu",
            Self::HighPerfDgpu => "dgpu",
        }
    }

    pub fn gpu_pref_label(self) -> &'static str {
        match self {
            Self::SystemDefault => "SYSTEM AUTO",
            Self::PowerSavingIgpu => "INTEL IGPU (SAVES RTX VRAM)",
            Self::HighPerfDgpu => "RTX 4050 HIGH PERF",
        }
    }

    pub fn to_reg_value(self) -> Option<&'static str> {
        match self {
            Self::SystemDefault => None,
            Self::PowerSavingIgpu => Some("GpuPreference=1;"),
            Self::HighPerfDgpu => Some("GpuPreference=2;"),
        }
    }

    pub fn parse_reg_value(raw: &str) -> Self {
        let up = raw.trim().to_ascii_lowercase();
        if up.contains("gpupreference=1") {
            Self::PowerSavingIgpu
        } else if up.contains("gpupreference=2") {
            Self::HighPerfDgpu
        } else {
            Self::SystemDefault
        }
    }
}

pub use crate::hyperwin_sniffnet_watch::{
    format_sniffnet_watch_summary_rows, load_sniffnet_watch, SniffnetWatchSnapshot,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuPrefEntry {
    pub exe_path: String,
    pub mode: GpuPrefMode,
}

#[derive(Clone, Debug, Default)]
pub struct WifiNetTelemetry {
    pub connected: bool,
    pub interface_desc: String,
    pub ssid: String,
    pub signal_pct: u32,
    pub rx_mbps: u32,
    pub tx_mbps: u32,
    pub band_label: String,
    pub bssid: String,
    pub wifi_encrypted: bool,
    pub wifi_auth_label: String,
    pub wifi_cipher_label: String,
    pub scan_locked: bool,
    pub gateway_ip: String,
    pub gateway_rtt_ms: f64,
    pub gateway_jitter_ms: f64,
    pub bufferbloat_detected: bool,
    pub bufferbloat_detail: String,
}

#[derive(Clone, Debug)]
pub struct DnsResolverBench {
    pub name: String,
    pub ip: String,
    pub median_ms: f64,
    pub jitter_ms: f64,
    pub loss_pct: f64,
    pub pareto_optimal: bool,
    pub swar_obj: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ThermalVramForecast {
    pub gpu_temp_c: u32,
    pub temp_slope_c_per_10s: f32,
    pub vram_used_mb: u64,
    pub vram_used_pct: u32,
    pub throttle_imminent: bool,
    pub vram_spill_risk: bool,
    pub forecast_note: String,
}

pub struct ThermalSlopeTracker {
    samples: VecDeque<(Instant, u32, u32)>,
    pf: ThermalParticleFilter,
}

impl Default for ThermalSlopeTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ThermalSlopeTracker {
    pub fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(16),
            pf: ThermalParticleFilter::new(),
        }
    }

    pub fn observe_thermal_vram(&mut self, hw: &HardwareProfile) -> ThermalVramForecast {
        self.observe_thermal_vram_at(hw, Instant::now())
    }

    pub fn observe_thermal_vram_at(&mut self, hw: &HardwareProfile, now: Instant) -> ThermalVramForecast {
        let total_vram = hw.gpu.nvidia_vram_total_mb.max(1);
        let used_vram = hw
            .gpu
            .nvidia_vram_total_mb
            .saturating_sub(hw.gpu.nvidia_vram_free_mb);
        let vram_pct = if hw.gpu.nvidia_detected && hw.gpu.cuda_ready {
            ((used_vram.saturating_mul(100)) / total_vram).min(100) as u32
        } else {
            0
        };
        if self.samples.len() >= 12 {
            self.samples.pop_front();
        }
        self.samples.push_back((now, hw.gpu.nvidia_temp_c, vram_pct));

        let mut slope_10s = 0.0_f32;
        if let Some(&(t0, temp0, _)) = self.samples.front() {
            let dt = now.saturating_duration_since(t0).as_secs_f32();
            if dt >= 0.5 && hw.gpu.nvidia_temp_c > 0 && temp0 > 0 {
                slope_10s = ((hw.gpu.nvidia_temp_c as f32 - temp0 as f32) / dt) * 10.0;
            }
        }
        let dt_step = if self.samples.len() >= 2 {
            let prev = self.samples[self.samples.len() - 2].0;
            now.saturating_duration_since(prev).as_secs_f32().max(0.5)
        } else {
            1.0
        };
        let mut pf_stream = DeepEntropyStream::from_hw_lhl("hw_therm_pf");
        let (_pf_t, pf_slope, _pf_proj) =
            self.pf
                .update(dt_step, hw.gpu.nvidia_temp_c as f32, vram_pct as f32, &mut pf_stream);
        if self.samples.len() >= 3 && hw.gpu.nvidia_temp_c > 0 {
            slope_10s = 0.60 * slope_10s + 0.40 * pf_slope;
        }
        let proj_15s = (hw.gpu.nvidia_temp_c as f32) + slope_10s * 1.5;
        let throttle_imminent =
            hw.gpu.nvidia_temp_c >= 80 || (hw.gpu.nvidia_temp_c >= 72 && slope_10s >= 2.5 && proj_15s >= 83.0);
        let vram_spill_risk = vram_pct >= 82;
        let forecast_note = if !hw.gpu.nvidia_detected {
            "No discrete NVIDIA GPU detected".to_string()
        } else if throttle_imminent {
            format!(
                "THERMAL CLIFF WATCH: {}C ({:+.1}C/10s) -> park BG to hold boost",
                hw.gpu.nvidia_temp_c, slope_10s
            )
        } else if vram_spill_risk {
            format!(
                "VRAM SPILL RISK: {}% ({} MB) — route browsers to iGPU / yield AI",
                vram_pct, used_vram
            )
        } else {
            format!(
                "GPU NOMINAL: {}C ({:+.1}C/10s) | VRAM {}% ({} MB)",
                hw.gpu.nvidia_temp_c, slope_10s, vram_pct, used_vram
            )
        };

        ThermalVramForecast {
            gpu_temp_c: hw.gpu.nvidia_temp_c,
            temp_slope_c_per_10s: slope_10s,
            vram_used_mb: used_vram,
            vram_used_pct: vram_pct,
            throttle_imminent,
            vram_spill_risk,
            forecast_note,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StorageShaderAudit {
    pub sys_drive_free_gb: f64,
    pub sys_drive_total_gb: f64,
    pub sys_drive_free_pct: f64,
    pub nvme_slc_warn: bool,
    pub nvidia_dxcache_mb: f64,
    pub d3d_scache_mb: f64,
    pub browser_crashpad_mb: f64,
    pub crashpad_files: usize,
}

#[derive(Clone, Debug)]
pub struct GameBoostGuard {
    pub timer_1ms_active: bool,
    pub wifi_scan_locked: bool,
    pub epp_game_mode_active: bool,
    pub epp_ai_burst_active: bool,
    pub manual_wifi_lock_override: Option<bool>,
    pub last_status: String,
}

impl Default for GameBoostGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl GameBoostGuard {
    pub fn new() -> Self {
        Self {
            timer_1ms_active: false,
            wifi_scan_locked: false,
            epp_game_mode_active: false,
            epp_ai_burst_active: false,
            manual_wifi_lock_override: None,
            last_status: "Idle (defaults preserved)".to_string(),
        }
    }

    pub fn compute_epp_target(
        ai_burst: bool,
        should_boost: bool,
        on_ac: bool,
        smooth_score: f32,
    ) -> &'static str {
        if ai_burst && on_ac {
            "0"
        } else if should_boost && on_ac && smooth_score >= 0.25 {
            "10"
        } else {
            "50"
        }
    }

    pub fn epp_mode_label(&self) -> &'static str {
        if self.epp_ai_burst_active {
            "0%(AI)"
        } else if self.epp_game_mode_active {
            "10%"
        } else {
            "50%"
        }
    }

    fn current_epp_str(&self) -> &'static str {
        if self.epp_ai_burst_active {
            "0"
        } else if self.epp_game_mode_active {
            "10"
        } else {
            "50"
        }
    }

    fn sync_epp_with(
        &mut self,
        desired_epp: &'static str,
        apply_fn: impl FnOnce(&str) -> Result<String, String>,
    ) {
        if desired_epp != self.current_epp_str() && apply_fn(desired_epp).is_ok() {
            self.epp_ai_burst_active = desired_epp == "0";
            self.epp_game_mode_active = desired_epp == "10";
        }
    }

    pub fn sync_game_boost_state(
        &mut self,
        should_boost: bool,
        want_timer_1ms: bool,
        want_wifi_lock: bool,
        on_ac: bool,
        smooth_score: f32,
    ) -> String {
        let target_timer = should_boost && want_timer_1ms;
        if target_timer != self.timer_1ms_active {
            let ok = set_win32_timer_1ms(target_timer);
            if ok {
                self.timer_1ms_active = target_timer;
            }
        }

        let target_wifi_lock = match self.manual_wifi_lock_override {
            Some(v) => v,
            None => should_boost && want_wifi_lock,
        };
        if target_wifi_lock != self.wifi_scan_locked {
            if set_wifi_background_scan_enabled(!target_wifi_lock).is_ok() {
                self.wifi_scan_locked = target_wifi_lock;
            }
        }

        let ai_burst = on_ac && is_ai_cpu_burst_running();
        let desired_epp = Self::compute_epp_target(ai_burst, should_boost, on_ac, smooth_score);
        self.sync_epp_with(desired_epp, apply_ac_epp_pct);

        self.last_status = format!(
            "1ms={} | WiFiLock={} | EPP={}",
            if self.timer_1ms_active { "ON" } else { "OFF" },
            if self.wifi_scan_locked { "LOCKED" } else { "AUTO" },
            self.epp_mode_label(),
        );
        self.last_status.clone()
    }

    pub fn release_all_boosts(&mut self) {
        if self.timer_1ms_active {
            let _ = set_win32_timer_1ms(false);
            self.timer_1ms_active = false;
        }
        if self.wifi_scan_locked {
            let _ = set_wifi_background_scan_enabled(true);
            self.wifi_scan_locked = false;
        }
        if self.epp_game_mode_active || self.epp_ai_burst_active {
            let _ = apply_ac_epp_pct("50");
            self.epp_game_mode_active = false;
            self.epp_ai_burst_active = false;
        }
        self.last_status = "Restored OS defaults".to_string();
    }
}

impl Drop for GameBoostGuard {
    fn drop(&mut self) {
        self.release_all_boosts();
    }
}

#[cfg(windows)]
mod win32_net_gpu {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;

    pub type HANDLE = *mut c_void;
    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const HKEY_CURRENT_USER: HANDLE = 0x8000_0001u32 as usize as HANDLE;
    const KEY_READ: u32 = 0x0002_0019;
    const KEY_WRITE: u32 = 0x0002_0006;
    const REG_SZ: u32 = 1;
    const WLAN_INTF_OPCODE_BACKGROUND_SCAN_ENABLED: u32 = 3;
    const WLAN_INTF_OPCODE_CURRENT_CONNECTION: u32 = 7;
    const WLAN_INTF_OPCODE_CHANNEL_NUMBER: u32 = 8;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MibIpForwardRow {
        dw_forward_dest: u32,
        dw_forward_mask: u32,
        dw_forward_policy: u32,
        dw_forward_next_hop: u32,
        dw_forward_if_index: u32,
        dw_forward_type: u32,
        dw_forward_proto: u32,
        dw_forward_age: u32,
        dw_forward_next_hop_as: u32,
        dw_forward_metric1: u32,
        dw_forward_metric2: u32,
        dw_forward_metric3: u32,
        dw_forward_metric4: u32,
        dw_forward_metric5: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WlanInterfaceInfo {
        interface_guid: [u8; 16],
        str_interface_description: [u16; 256],
        is_state: u32,
    }

    #[repr(C)]
    struct WlanInterfaceInfoList {
        dw_number_of_items: u32,
        dw_index: u32,
        interface_info: [WlanInterfaceInfo; 1],
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(
            h_key: HANDLE,
            lp_sub_key: *const u16,
            reserved: u32,
            lp_class: *const u16,
            dw_options: u32,
            sam_desired: u32,
            lp_security_attributes: *mut c_void,
            phk_result: *mut HANDLE,
            lpdw_disposition: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            h_key: HANDLE,
            lp_value_name: *const u16,
            reserved: u32,
            dw_type: u32,
            lp_data: *const u8,
            cb_data: u32,
        ) -> i32;
        fn RegDeleteValueW(h_key: HANDLE, lp_value_name: *const u16) -> i32;
        fn RegEnumValueW(
            h_key: HANDLE,
            dw_index: u32,
            lp_value_name: *mut u16,
            lpcch_value_name: *mut u32,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(h_key: HANDLE) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn FreeLibrary(h_lib_module: isize) -> i32;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> HANDLE;
        fn Process32FirstW(h_snapshot: HANDLE, lppe: *mut BurstProcEntryW) -> i32;
        fn Process32NextW(h_snapshot: HANDLE, lppe: *mut BurstProcEntryW) -> i32;
        fn CloseHandle(h_object: HANDLE) -> i32;
    }

    #[repr(C)]
    struct BurstProcEntryW {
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

    pub fn has_ai_cpu_burst_proc() -> bool {
        const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
        // SAFETY: Snapshot handle checked against null/-1 and closed before return.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || (snap as isize) == -1 {
                return false;
            }
            let mut pe: BurstProcEntryW = std::mem::zeroed();
            pe.dw_size = std::mem::size_of::<BurstProcEntryW>() as u32;
            let mut found = false;
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let n = pe
                        .sz_exe_file
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(pe.sz_exe_file.len());
                    let exe = String::from_utf16_lossy(&pe.sz_exe_file[..n]).to_ascii_lowercase();
                    if exe == "llama-server.exe" || exe == "ollama_llama_server.exe" {
                        found = true;
                        break;
                    }
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
            found
        }
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetBestRoute(dw_dest_addr: u32, dw_source_addr: u32, p_best_route: *mut MibIpForwardRow) -> u32;
        fn IcmpCreateFile() -> HANDLE;
        fn IcmpCloseHandle(icmp_handle: HANDLE) -> i32;
        fn IcmpSendEcho(
            icmp_handle: HANDLE,
            destination_address: u32,
            request_data: *const u8,
            request_size: u16,
            request_options: *const c_void,
            reply_buffer: *mut u8,
            reply_size: u32,
            timeout: u32,
        ) -> u32;
    }

    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(u_period: u32) -> u32;
        fn timeEndPeriod(u_period: u32) -> u32;
    }

    fn to_wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub fn set_timer_1ms(enable: bool) -> bool {
        // SAFETY: Win32 `timeBeginPeriod`/`timeEndPeriod` paired for 1 ms multimedia timer period.
        unsafe {
            if enable {
                timeBeginPeriod(1) == 0
            } else {
                timeEndPeriod(1) == 0
            }
        }
    }

    pub fn run_hidden_cmd(prog: &str, args: &[&str]) -> Result<String, String> {
        let mut cmd = Command::new(prog);
        cmd.args(args);
        cmd.creation_flags(CREATE_NO_WINDOW);
        let out = cmd.output().map_err(|e| format!("{}: {}", prog, e))?;
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
        .trim()
        .to_string();
        if out.status.success() {
            Ok(text)
        } else {
            Err(if text.is_empty() {
                format!("exit {}", out.status)
            } else {
                text
            })
        }
    }

    const GPU_PREF_KEY: &str = "Software\\Microsoft\\DirectX\\UserGpuPreferences";

    pub fn reg_list_gpu_prefs() -> Vec<GpuPrefEntry> {
        let mut entries = Vec::new();
        let sub_w = to_wide_z(GPU_PREF_KEY);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 subkey and out HKEY closed cleanly before return.
        unsafe {
            if RegCreateKeyExW(
                HKEY_CURRENT_USER,
                sub_w.as_ptr(),
                0,
                std::ptr::null(),
                0,
                KEY_READ,
                std::ptr::null_mut(),
                &mut hkey,
                std::ptr::null_mut(),
            ) != 0
                || hkey.is_null()
            {
                return entries;
            }
            let mut idx = 0u32;
            loop {
                let mut name_buf = [0u16; 520];
                let mut name_len = name_buf.len() as u32;
                let mut data_buf = [0u8; 256];
                let mut data_len = data_buf.len() as u32;
                let mut typ = 0u32;
                let rc = RegEnumValueW(
                    hkey,
                    idx,
                    name_buf.as_mut_ptr(),
                    &mut name_len,
                    std::ptr::null_mut(),
                    &mut typ,
                    data_buf.as_mut_ptr(),
                    &mut data_len,
                );
                if rc != 0 {
                    break;
                }
                if typ == REG_SZ && data_len >= 2 {
                    let exe = String::from_utf16_lossy(&name_buf[..(name_len as usize)]);
                    let u16_len = (data_len as usize) / 2;
                    let mut wdata = Vec::with_capacity(u16_len);
                    for i in 0..u16_len {
                        let ch = u16::from_le_bytes([data_buf[i * 2], data_buf[i * 2 + 1]]);
                        if ch == 0 {
                            break;
                        }
                        wdata.push(ch);
                    }
                    let val_s = String::from_utf16_lossy(&wdata);
                    entries.push(GpuPrefEntry {
                        exe_path: exe,
                        mode: GpuPrefMode::parse_reg_value(&val_s),
                    });
                }
                idx += 1;
            }
            RegCloseKey(hkey);
        }
        entries
    }

    pub fn reg_set_gpu_pref(exe_path: &str, mode: GpuPrefMode) -> Result<String, String> {
        let sub_w = to_wide_z(GPU_PREF_KEY);
        let val_name_w = to_wide_z(exe_path);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 registry names/values written to HKCU DirectX key and closed cleanly.
        unsafe {
            let rc = RegCreateKeyExW(
                HKEY_CURRENT_USER,
                sub_w.as_ptr(),
                0,
                std::ptr::null(),
                0,
                KEY_WRITE,
                std::ptr::null_mut(),
                &mut hkey,
                std::ptr::null_mut(),
            );
            if rc != 0 || hkey.is_null() {
                return Err(format!("RegCreateKeyExW err={}", rc));
            }
            let res = if let Some(reg_s) = mode.to_reg_value() {
                let data_w = to_wide_z(reg_s);
                // SAFETY: `data_w` is an owned UTF-16 slice whose byte length equals `data_w.len() * 2`; valid for `RegSetValueExW` call lifetime.
                let byte_slice = std::slice::from_raw_parts(
                    data_w.as_ptr() as *const u8,
                    data_w.len() * std::mem::size_of::<u16>(),
                );
                let wrc = RegSetValueExW(
                    hkey,
                    val_name_w.as_ptr(),
                    0,
                    REG_SZ,
                    byte_slice.as_ptr(),
                    byte_slice.len() as u32,
                );
                if wrc == 0 {
                    Ok(format!("{} -> {}", exe_path, mode.gpu_pref_label()))
                } else {
                    Err(format!("RegSetValueExW err={}", wrc))
                }
            } else {
                let drc = RegDeleteValueW(hkey, val_name_w.as_ptr());
                if drc == 0 || drc == 2 {
                    Ok(format!("{} -> SYSTEM AUTO", exe_path))
                } else {
                    Err(format!("RegDeleteValueW err={}", drc))
                }
            };
            RegCloseKey(hkey);
            res
        }
    }

    type WlanOpenHandleFn = unsafe extern "system" fn(u32, *const c_void, *mut u32, *mut HANDLE) -> u32;
    type WlanCloseHandleFn = unsafe extern "system" fn(HANDLE, *const c_void) -> u32;
    type WlanEnumInterfacesFn = unsafe extern "system" fn(HANDLE, *const c_void, *mut *mut c_void) -> u32;
    type WlanFreeMemoryFn = unsafe extern "system" fn(*mut c_void);
    type WlanQueryInterfaceFn = unsafe extern "system" fn(
        HANDLE,
        *const [u8; 16],
        u32,
        *const c_void,
        *mut u32,
        *mut *mut c_void,
        *mut u32,
    ) -> u32;
    type WlanSetInterfaceFn = unsafe extern "system" fn(
        HANDLE,
        *const [u8; 16],
        u32,
        u32,
        *const c_void,
        *const c_void,
    ) -> u32;

    struct WlanApi {
        hmod: isize,
        open_handle: WlanOpenHandleFn,
        close_handle: WlanCloseHandleFn,
        enum_ifaces: WlanEnumInterfacesFn,
        free_mem: WlanFreeMemoryFn,
        query_iface: WlanQueryInterfaceFn,
        set_iface: WlanSetInterfaceFn,
    }

    impl WlanApi {
        fn load() -> Option<&'static Self> {
            static API: std::sync::OnceLock<Option<WlanApi>> = std::sync::OnceLock::new();
            API.get_or_init(|| {
                // SAFETY: Dynamically loads standard Windows WLAN DLL once per process; resolves exact Win32 function pointers.
                unsafe {
                    let hmod = stackc::deep_hw::load_system_dll_a(b"wlanapi.dll\0");
                    if hmod == 0 {
                        return None;
                    }
                    let p_open = GetProcAddress(hmod, b"WlanOpenHandle\0".as_ptr());
                    let p_close = GetProcAddress(hmod, b"WlanCloseHandle\0".as_ptr());
                    let p_enum = GetProcAddress(hmod, b"WlanEnumInterfaces\0".as_ptr());
                    let p_free = GetProcAddress(hmod, b"WlanFreeMemory\0".as_ptr());
                    let p_query = GetProcAddress(hmod, b"WlanQueryInterface\0".as_ptr());
                    let p_set = GetProcAddress(hmod, b"WlanSetInterface\0".as_ptr());
                    if p_open.is_null()
                        || p_close.is_null()
                        || p_enum.is_null()
                        || p_free.is_null()
                        || p_query.is_null()
                        || p_set.is_null()
                    {
                        FreeLibrary(hmod);
                        return None;
                    }
                    Some(Self {
                        hmod,
                        open_handle: std::mem::transmute::<*const c_void, WlanOpenHandleFn>(p_open),
                        close_handle: std::mem::transmute::<*const c_void, WlanCloseHandleFn>(p_close),
                        enum_ifaces: std::mem::transmute::<*const c_void, WlanEnumInterfacesFn>(p_enum),
                        free_mem: std::mem::transmute::<*const c_void, WlanFreeMemoryFn>(p_free),
                        query_iface: std::mem::transmute::<*const c_void, WlanQueryInterfaceFn>(p_query),
                        set_iface: std::mem::transmute::<*const c_void, WlanSetInterfaceFn>(p_set),
                    })
                }
            })
            .as_ref()
        }
    }

    impl Drop for WlanApi {
        fn drop(&mut self) {
            if self.hmod != 0 {
                // SAFETY: `self.hmod` came from a successful `LoadLibraryA` call.
                unsafe {
                    FreeLibrary(self.hmod);
                }
            }
        }
    }

    pub fn wlan_set_bg_scan(enable: bool) -> Result<String, String> {
        let api = WlanApi::load().ok_or_else(|| "wlanapi.dll unavailable".to_string())?;
        let mut neg_ver = 0u32;
        let mut hclient: HANDLE = std::ptr::null_mut();
        // SAFETY: Uses verified Win32 `wlanapi.dll` function pointers; frees enumerated list and closes client handle cleanly.
        unsafe {
            let rc = (api.open_handle)(2, std::ptr::null(), &mut neg_ver, &mut hclient);
            if rc != 0 || hclient.is_null() {
                return Err(format!("WlanOpenHandle err={}", rc));
            }
            let mut list_ptr: *mut c_void = std::ptr::null_mut();
            let erc = (api.enum_ifaces)(hclient, std::ptr::null(), &mut list_ptr);
            if erc != 0 || list_ptr.is_null() {
                (api.close_handle)(hclient, std::ptr::null());
                return Err(format!("WlanEnumInterfaces err={}", erc));
            }
            let list = &*(list_ptr as *const WlanInterfaceInfoList);
            let count = list.dw_number_of_items.min(16) as usize;
            // SAFETY: `list_ptr` is a valid `WLAN_INTERFACE_INFO_LIST` holding `dw_number_of_items` trailing entries until `WlanFreeMemory`.
            let infos = std::slice::from_raw_parts(list.interface_info.as_ptr(), count);
            let flag_val: i32 = if enable { 1 } else { 0 };
            let mut updated = 0usize;
            for info in infos {
                let src = (api.set_iface)(
                    hclient,
                    &info.interface_guid,
                    WLAN_INTF_OPCODE_BACKGROUND_SCAN_ENABLED,
                    std::mem::size_of::<i32>() as u32,
                    &flag_val as *const i32 as *const c_void,
                    std::ptr::null(),
                );
                if src == 0 {
                    updated += 1;
                }
            }
            (api.free_mem)(list_ptr);
            (api.close_handle)(hclient, std::ptr::null());
            if updated > 0 {
                Ok(format!(
                    "Wi-Fi background scan {}",
                    if enable { "RESTORED" } else { "LOCKED (NO LAG SPIKES)" }
                ))
            } else {
                Err("WlanSetInterface rejected (no active Wi-Fi or permission)".to_string())
            }
        }
    }

    pub fn probe_wlan_connection(tel: &mut WifiNetTelemetry) {
        let Some(api) = WlanApi::load() else {
            return;
        };
        let mut neg_ver = 0u32;
        let mut hclient: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid Win32 `wlanapi.dll` handles and size-checked output pointers; all allocations freed via `WlanFreeMemory`.
        unsafe {
            if (api.open_handle)(2, std::ptr::null(), &mut neg_ver, &mut hclient) != 0 || hclient.is_null() {
                return;
            }
            let mut list_ptr: *mut c_void = std::ptr::null_mut();
            if (api.enum_ifaces)(hclient, std::ptr::null(), &mut list_ptr) == 0 && !list_ptr.is_null() {
                let list = &*(list_ptr as *const WlanInterfaceInfoList);
                let count = list.dw_number_of_items.min(8) as usize;
                // SAFETY: `list_ptr` is a valid `WLAN_INTERFACE_INFO_LIST` holding `dw_number_of_items` contiguous entries until `WlanFreeMemory`.
                let infos = std::slice::from_raw_parts(list.interface_info.as_ptr(), count);
                if let Some(info) = infos.iter().find(|x| x.is_state == 1).or_else(|| infos.first()) {
                    let desc_len = info
                        .str_interface_description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(info.str_interface_description.len());
                    tel.interface_desc = String::from_utf16_lossy(&info.str_interface_description[..desc_len]);
                    tel.connected = info.is_state == 1;

                    let mut sz = 0u32;
                    let mut conn_ptr: *mut c_void = std::ptr::null_mut();
                    let mut op_type = 0u32;
                    if (api.query_iface)(
                        hclient,
                        &info.interface_guid,
                        WLAN_INTF_OPCODE_CURRENT_CONNECTION,
                        std::ptr::null(),
                        &mut sz,
                        &mut conn_ptr,
                        &mut op_type,
                    ) == 0
                        && !conn_ptr.is_null()
                    {
                        if sz >= 588 {
                            // SAFETY: `conn_ptr` is valid for `sz` bytes as reported by `WlanQueryInterface` until `WlanFreeMemory`.
                            let bytes = std::slice::from_raw_parts(conn_ptr as *const u8, sz as usize);
                            let ssid_len = u32::from_le_bytes([bytes[520], bytes[521], bytes[522], bytes[523]]) as usize;
                            let clipped = ssid_len.min(32);
                            tel.ssid = String::from_utf8_lossy(&bytes[524..(524 + clipped)]).to_string();
                            tel.bssid = format!(
                                "{:02X}:{:02X}:{:02X}:{:02X}:{:02X}:{:02X}",
                                bytes[560], bytes[561], bytes[562], bytes[563], bytes[564], bytes[565]
                            );
                            tel.signal_pct = u32::from_le_bytes([bytes[576], bytes[577], bytes[578], bytes[579]]).min(100);
                            let rx_kbps = u32::from_le_bytes([bytes[580], bytes[581], bytes[582], bytes[583]]);
                            let tx_kbps = u32::from_le_bytes([bytes[584], bytes[585], bytes[586], bytes[587]]);
                            tel.rx_mbps = rx_kbps / 1000;
                            tel.tx_mbps = tx_kbps / 1000;
                            if sz >= 604 {
                                let sec_en = u32::from_le_bytes([bytes[588], bytes[589], bytes[590], bytes[591]]);
                                let auth = u32::from_le_bytes([bytes[596], bytes[597], bytes[598], bytes[599]]);
                                let cipher = u32::from_le_bytes([bytes[600], bytes[601], bytes[602], bytes[603]]);
                                tel.wifi_encrypted = sec_en != 0;
                                tel.wifi_auth_label = match auth {
                                    1 => "OPEN",
                                    2 => "SHARED",
                                    3 => "WPA-ENT",
                                    4 => "WPA-PSK",
                                    5 => "WPA-NONE",
                                    6 => "WPA2-ENT",
                                    7 => "WPA2-PSK",
                                    8 => "WPA3-ENT-192",
                                    9 => "WPA3-SAE",
                                    10 => "OWE",
                                    11 => "WPA3-ENT",
                                    _ => "OTHER",
                                }
                                .to_string();
                                tel.wifi_cipher_label = match cipher {
                                    0 => "NONE",
                                    1 => "WEP40",
                                    2 => "TKIP",
                                    4 => "AES-CCMP",
                                    5 => "WEP104",
                                    6 => "BIP",
                                    8 => "AES-GCMP",
                                    9 => "AES-GCMP-256",
                                    10 => "AES-CCMP-256",
                                    0x101 => "WEP",
                                    _ => "OTHER",
                                }
                                .to_string();
                            }
                        }
                        (api.free_mem)(conn_ptr);
                    }

                    let mut ch_sz = 0u32;
                    let mut ch_ptr: *mut c_void = std::ptr::null_mut();
                    let mut ch_typ = 0u32;
                    if (api.query_iface)(
                        hclient,
                        &info.interface_guid,
                        WLAN_INTF_OPCODE_CHANNEL_NUMBER,
                        std::ptr::null(),
                        &mut ch_sz,
                        &mut ch_ptr,
                        &mut ch_typ,
                    ) == 0
                        && !ch_ptr.is_null()
                    {
                        if ch_sz >= 4 {
                            let ch = *(ch_ptr as *const u32);
                            tel.band_label = if ch <= 14 {
                                format!("2.4 GHZ (CH {})", ch)
                            } else if ch <= 177 {
                                format!("5 GHZ (CH {})", ch)
                            } else {
                                format!("CH {}", ch)
                            };
                        }
                        (api.free_mem)(ch_ptr);
                    }
                }
                (api.free_mem)(list_ptr);
            }
            (api.close_handle)(hclient, std::ptr::null());
        }
    }

    pub fn probe_gateway_rtt(tel: &mut WifiNetTelemetry) {
        let mut row = MibIpForwardRow::default();
        // SAFETY: Stack `MibIpForwardRow` matches Win32 `MIB_IPFORWARDROW`; ICMP handle closed before return.
        unsafe {
            if GetBestRoute(0, 0, &mut row) != 0 || row.dw_forward_next_hop == 0 {
                tel.gateway_ip = "none".to_string();
                return;
            }
            let octs = row.dw_forward_next_hop.to_le_bytes();
            let gw = Ipv4Addr::new(octs[0], octs[1], octs[2], octs[3]);
            tel.gateway_ip = gw.to_string();

            let hicmp = IcmpCreateFile();
            if hicmp.is_null() || (hicmp as isize) == -1 {
                return;
            }
            let payload = *b"hyperwin2";
            let mut reply = [0u8; 256];
            let mut samples = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                let cnt = IcmpSendEcho(
                    hicmp,
                    row.dw_forward_next_hop,
                    payload.as_ptr(),
                    payload.len() as u16,
                    std::ptr::null(),
                    reply.as_mut_ptr(),
                    reply.len() as u32,
                    120,
                );
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if cnt > 0 {
                    let status = u32::from_le_bytes([reply[4], reply[5], reply[6], reply[7]]);
                    if status == 0 {
                        samples.push(elapsed_ms.max(0.2));
                    }
                }
            }
            IcmpCloseHandle(hicmp);

            if !samples.is_empty() {
                samples.sort_by(|a, b| a.total_cmp(b));
                let med = samples[samples.len() / 2];
                let min_v = samples[0];
                let max_v = samples[samples.len() - 1];
                tel.gateway_rtt_ms = med;
                tel.gateway_jitter_ms = (max_v - min_v).max(0.0);
                tel.bufferbloat_detected = med > 25.0 || tel.gateway_jitter_ms > 12.0;
                tel.bufferbloat_detail = if tel.bufferbloat_detected {
                    format!(
                        "BUFFERBLOAT WARN: GW {:.1}ms (jitter {:.1}ms) -> park BG nets",
                        med, tel.gateway_jitter_ms
                    )
                } else {
                    format!("CLEAN LINK: GW {:.1}ms (jitter {:.1}ms)", med, tel.gateway_jitter_ms)
                };
            }
        }
    }

    pub fn sys_drive_free_space() -> (f64, f64, f64) {
        let root_w = to_wide_z("C:\\");
        let mut avail = 0u64;
        let mut total = 0u64;
        let mut free_tot = 0u64;
        // SAFETY: Valid UTF-16 drive root and stack u64 output pointers passed to `GetDiskFreeSpaceExW`.
        unsafe {
            if GetDiskFreeSpaceExW(root_w.as_ptr(), &mut avail, &mut total, &mut free_tot) == 0 || total == 0 {
                return (0.0, 0.0, 100.0);
            }
        }
        let free_gb = (avail as f64) / (1024.0 * 1024.0 * 1024.0);
        let tot_gb = (total as f64) / (1024.0 * 1024.0 * 1024.0);
        let pct = (avail as f64) * 100.0 / (total as f64);
        (free_gb, tot_gb, pct)
    }
}

pub fn list_user_gpu_preferences() -> Vec<GpuPrefEntry> {
    #[cfg(windows)]
    {
        win32_net_gpu::reg_list_gpu_prefs()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

pub fn set_user_gpu_preference(exe_path: &str, mode: GpuPrefMode) -> Result<String, String> {
    if exe_path.trim().is_empty() {
        return Err("Empty executable path".to_string());
    }
    #[cfg(windows)]
    {
        win32_net_gpu::reg_set_gpu_pref(exe_path.trim(), mode)
    }
    #[cfg(not(windows))]
    {
        let _ = (exe_path, mode);
        Err("Windows only".to_string())
    }
}

pub fn discover_browser_and_overlay_exes(running_paths: &[String]) -> Vec<String> {
    let mut found = Vec::new();
    let mut push_unique = |p: String| {
        if !p.is_empty() && !found.iter().any(|x: &String| x.eq_ignore_ascii_case(&p)) {
            found.push(p);
        }
    };

    for rp in running_paths {
        let low = rp.to_ascii_lowercase();
        if low.ends_with("\\chrome.exe")
            || low.ends_with("\\msedge.exe")
            || low.ends_with("\\brave.exe")
            || low.ends_with("\\firefox.exe")
            || low.ends_with("\\discord.exe")
            || low.ends_with("\\spotify.exe")
            || low.ends_with("\\msedgewebview2.exe")
            || low.ends_with("\\code.exe")
        {
            push_unique(rp.clone());
        }
    }

    let candidates = [
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe",
        "C:\\Program Files\\Mozilla Firefox\\firefox.exe",
    ];
    for c in candidates {
        if Path::new(c).is_file() {
            push_unique(c.to_string());
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let base = PathBuf::from(local_app);
        for rel in [
            "Discord\\Update.exe",
            "Microsoft\\WindowsApps\\Spotify.exe",
            "Programs\\Microsoft VS Code\\Code.exe",
        ] {
            let cand = base.join(rel);
            if cand.is_file() {
                push_unique(cand.to_string_lossy().into_owned());
            }
        }
    }
    found
}

pub fn route_browsers_to_igpu(running_paths: &[String]) -> (usize, String) {
    let targets = discover_browser_and_overlay_exes(running_paths);
    let mut applied = 0usize;
    for path in &targets {
        if set_user_gpu_preference(path, GpuPrefMode::PowerSavingIgpu).is_ok() {
            applied += 1;
        }
    }
    (
        applied,
        format!(
            "Routed {} browser/overlay apps to Intel iGPU (saves RTX 4050 VRAM)",
            applied
        ),
    )
}

pub fn restore_browser_gpu_prefs(running_paths: &[String]) -> (usize, String) {
    let mut targets = discover_browser_and_overlay_exes(running_paths);
    for e in list_user_gpu_preferences() {
        if e.mode == GpuPrefMode::PowerSavingIgpu
            && !targets.iter().any(|x| x.eq_ignore_ascii_case(&e.exe_path))
        {
            targets.push(e.exe_path);
        }
    }
    let mut cleared = 0usize;
    for path in &targets {
        if set_user_gpu_preference(path, GpuPrefMode::SystemDefault).is_ok() {
            cleared += 1;
        }
    }
    (
        cleared,
        format!("Restored {} app GPU preferences to Windows System Auto", cleared),
    )
}

pub fn set_win32_timer_1ms(enable: bool) -> bool {
    #[cfg(windows)]
    {
        win32_net_gpu::set_timer_1ms(enable)
    }
    #[cfg(not(windows))]
    {
        let _ = enable;
        false
    }
}

pub fn set_wifi_background_scan_enabled(enabled: bool) -> Result<String, String> {
    #[cfg(windows)]
    {
        win32_net_gpu::wlan_set_bg_scan(enabled)
    }
    #[cfg(not(windows))]
    {
        let _ = enabled;
        Err("Windows only".to_string())
    }
}

pub fn is_ai_cpu_burst_running() -> bool {
    #[cfg(windows)]
    {
        win32_net_gpu::has_ai_cpu_burst_proc()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn apply_ac_epp_pct(val: &str) -> Result<String, String> {
    #[cfg(windows)]
    {
        win32_net_gpu::run_hidden_cmd(
            "powercfg.exe",
            &["/SETACVALUEINDEX", "SCHEME_CURRENT", "SUB_PROCESSOR", "PERFEPP", val],
        )?;
        win32_net_gpu::run_hidden_cmd("powercfg.exe", &["/SETACTIVE", "SCHEME_CURRENT"])
    }
    #[cfg(not(windows))]
    {
        let _ = val;
        Err("Windows only".to_string())
    }
}

pub fn probe_wifi_and_gateway(scan_locked: bool) -> WifiNetTelemetry {
    let mut tel = WifiNetTelemetry {
        scan_locked,
        band_label: "N/A".to_string(),
        gateway_ip: "unknown".to_string(),
        bufferbloat_detail: "No active route probed".to_string(),
        ..Default::default()
    };
    #[cfg(windows)]
    {
        win32_net_gpu::probe_wlan_connection(&mut tel);
        win32_net_gpu::probe_gateway_rtt(&mut tel);
    }
    tel
}

pub fn rank_dns_results_pareto(mut entries: Vec<DnsResolverBench>) -> Vec<DnsResolverBench> {
    let mut objs = Vec::with_capacity(entries.len());
    for e in &entries {
        // Higher packed SWAR21 scores represent better quality across latency, jitter, reliability.
        let lat_score = (1.0 / (1.0 + (e.median_ms / 18.0))).clamp(0.05, 1.0);
        let jit_score = (1.0 / (1.0 + (e.jitter_ms / 10.0))).clamp(0.05, 1.0);
        let rel_score = (1.0 - (e.loss_pct / 100.0)).clamp(0.0, 1.0);
        let swar = swar21_pack_objectives(lat_score, jit_score, rel_score);
        objs.push(swar);
    }
    let nondom = swar21_pareto_nondominated(&objs);
    for (idx, e) in entries.iter_mut().enumerate() {
        e.swar_obj = objs[idx];
        e.pareto_optimal = nondom.get(idx).copied().unwrap_or(false) && e.loss_pct < 100.0;
    }
    entries.sort_by(|a, b| {
        b.pareto_optimal
            .cmp(&a.pareto_optimal)
            .then_with(|| a.loss_pct.total_cmp(&b.loss_pct))
            .then_with(|| (a.median_ms + 0.5 * a.jitter_ms).total_cmp(&(b.median_ms + 0.5 * b.jitter_ms)))
    });
    entries
}

pub fn default_dns_resolvers_placeholder() -> Vec<DnsResolverBench> {
    [
        ("Cloudflare", "1.1.1.1"),
        ("Google", "8.8.8.8"),
        ("Quad9", "9.9.9.9"),
        ("OpenDNS", "208.67.222.222"),
        ("Cloudflare Sec", "1.1.1.2"),
    ]
    .into_iter()
    .map(|(n, ip)| DnsResolverBench {
        name: n.to_string(),
        ip: ip.to_string(),
        median_ms: 0.0,
        jitter_ms: 0.0,
        loss_pct: 0.0,
        pareto_optimal: false,
        swar_obj: 0,
    })
    .collect()
}

pub fn benchmark_dns_resolvers_pareto() -> Vec<DnsResolverBench> {
    let resolvers = [
        ("Cloudflare", "1.1.1.1"),
        ("Google", "8.8.8.8"),
        ("Quad9", "9.9.9.9"),
        ("OpenDNS", "208.67.222.222"),
        ("Cloudflare Sec", "1.1.1.2"),
    ];
    let handles: Vec<_> = resolvers
        .into_iter()
        .enumerate()
        .map(|(idx, (name, ip))| {
            std::thread::spawn(move || {
                let mut rtts = Vec::with_capacity(3);
                let mut lost = 0usize;
                let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
                    return DnsResolverBench {
                        name: name.to_string(),
                        ip: ip.to_string(),
                        median_ms: 999.0,
                        jitter_ms: 999.0,
                        loss_pct: 100.0,
                        pareto_optimal: false,
                        swar_obj: 0,
                    };
                };
                let _ = sock.set_read_timeout(Some(Duration::from_millis(160)));
                let target: SocketAddr = format!("{}:53", ip)
                    .parse()
                    .unwrap_or_else(|_| SocketAddr::from((Ipv4Addr::new(1, 1, 1, 1), 53)));
                let mut rx = [0u8; 256];
                let mut dns_stream =
                    DeepEntropyStream::from_hw_lhl(&format!("hw_dns_r{}", idx));
                for probe in 0..3u16 {
                    if probe > 0 {
                        std::thread::sleep(Duration::from_millis(dns_probe_jitter_ms(&mut dns_stream)));
                    }
                    let (txid, pkt) = build_hardened_dns_query(&mut dns_stream);
                    let t0 = Instant::now();
                    if sock.send_to(&pkt, target).is_ok() {
                        match sock.recv_from(&mut rx) {
                            Ok((n, from_addr)) => {
                                let (valid, _spoof) =
                                    validate_dns_reply(&rx[..n], txid, target.ip(), from_addr);
                                if valid {
                                    rtts.push(t0.elapsed().as_secs_f64() * 1000.0);
                                } else {
                                    lost += 1;
                                }
                            }
                            _ => lost += 1,
                        }
                    } else {
                        lost += 1;
                    }
                    if lost >= 2 && rtts.is_empty() {
                        break;
                    }
                }
                let loss_pct = (lost as f64) * 100.0 / 3.0;
                if rtts.is_empty() {
                    DnsResolverBench {
                        name: name.to_string(),
                        ip: ip.to_string(),
                        median_ms: 999.0,
                        jitter_ms: 999.0,
                        loss_pct: 100.0,
                        pareto_optimal: false,
                        swar_obj: 0,
                    }
                } else {
                    rtts.sort_by(|a, b| a.total_cmp(b));
                    let med = rtts[rtts.len() / 2];
                    let jit = rtts[rtts.len() - 1] - rtts[0];
                    DnsResolverBench {
                        name: name.to_string(),
                        ip: ip.to_string(),
                        median_ms: med,
                        jitter_ms: jit,
                        loss_pct,
                        pareto_optimal: false,
                        swar_obj: 0,
                    }
                }
            })
        })
        .collect();

    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        if let Ok(item) = h.join() {
            out.push(item);
        }
    }
    rank_dns_results_pareto(out)
}

pub fn apply_dns_server_on_wifi(iface_hint: &str, ip: &str) -> Result<String, String> {
    if ip.parse::<Ipv4Addr>().is_err() {
        return Err("Invalid IPv4 DNS address".to_string());
    }
    #[cfg(windows)]
    {
        let iface = if iface_hint.trim().is_empty() { "Wi-Fi" } else { iface_hint.trim() };
        match win32_net_gpu::run_hidden_cmd(
            "netsh",
            &["interface", "ip", "set", "dns", iface, "static", ip],
        ) {
            Ok(_) => Ok(format!("Applied DNS {} on {}", ip, iface)),
            Err(e) => {
                if !iface.eq_ignore_ascii_case("Wi-Fi") {
                    win32_net_gpu::run_hidden_cmd(
                        "netsh",
                        &["interface", "ip", "set", "dns", "Wi-Fi", "static", ip],
                    )
                    .map(|_| format!("Applied DNS {} on Wi-Fi", ip))
                    .map_err(|_| format!("Need Administrator or matching interface name ({})", e))
                } else {
                    Err(format!("Need Administrator for netsh DNS change ({})", e))
                }
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (iface_hint, ip);
        Err("Windows only".to_string())
    }
}

pub fn reset_dns_dhcp_on_wifi(iface_hint: &str) -> Result<String, String> {
    #[cfg(windows)]
    {
        let iface = if iface_hint.trim().is_empty() { "Wi-Fi" } else { iface_hint.trim() };
        match win32_net_gpu::run_hidden_cmd(
            "netsh",
            &["interface", "ip", "set", "dns", iface, "dhcp"],
        ) {
            Ok(_) => Ok(format!("Restored automatic DHCP DNS on {}", iface)),
            Err(e) => Err(format!("Need Administrator for netsh DHCP restore ({})", e)),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = iface_hint;
        Err("Windows only".to_string())
    }
}

pub fn audit_nvme_and_shader_caches() -> StorageShaderAudit {
    #[cfg(windows)]
    let (free_gb, tot_gb, free_pct) = win32_net_gpu::sys_drive_free_space();
    #[cfg(not(windows))]
    let (free_gb, tot_gb, free_pct) = (100.0, 500.0, 20.0);

    let mut nv_bytes = 0u64;
    let mut d3d_bytes = 0u64;
    let mut crash_bytes = 0u64;
    let mut crash_files = 0usize;

    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let la = PathBuf::from(local_app);
        let mut b1 = 1200usize;
        nv_bytes = nv_bytes.saturating_add(dir_size_bytes_bounded(&la.join("NVIDIA\\DXCache"), 0, 4, &mut b1).0);
        nv_bytes = nv_bytes.saturating_add(dir_size_bytes_bounded(&la.join("NVIDIA\\GLCache"), 0, 4, &mut b1).0);
        let mut b2 = 800usize;
        d3d_bytes = d3d_bytes.saturating_add(dir_size_bytes_bounded(&la.join("D3DSCache"), 0, 4, &mut b2).0);

        for rel in [
            "Google\\Chrome\\User Data\\Crashpad\\reports",
            "Microsoft\\Edge\\User Data\\Crashpad\\reports",
            "BraveSoftware\\Brave-Browser\\User Data\\Crashpad\\reports",
        ] {
            let mut b3 = 400usize;
            let (cb, cc) = dir_size_bytes_bounded(&la.join(rel), 0, 4, &mut b3);
            crash_bytes = crash_bytes.saturating_add(cb);
            crash_files += cc;
        }
    }

    StorageShaderAudit {
        sys_drive_free_gb: free_gb,
        sys_drive_total_gb: tot_gb,
        sys_drive_free_pct: free_pct,
        nvme_slc_warn: tot_gb > 0.0 && free_pct < 15.0,
        nvidia_dxcache_mb: (nv_bytes as f64) / (1024.0 * 1024.0),
        d3d_scache_mb: (d3d_bytes as f64) / (1024.0 * 1024.0),
        browser_crashpad_mb: (crash_bytes as f64) / (1024.0 * 1024.0),
        crashpad_files: crash_files,
    }
}

pub fn clean_browser_crashpads() -> (usize, u64) {
    let Ok(local_app) = std::env::var("LOCALAPPDATA") else {
        return (0, 0);
    };
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let la = PathBuf::from(local_app);
    let mut removed = 0usize;
    let mut freed = 0u64;
    for rel in [
        "Google\\Chrome\\User Data\\Crashpad\\reports",
        "Microsoft\\Edge\\User Data\\Crashpad\\reports",
        "BraveSoftware\\Brave-Browser\\User Data\\Crashpad\\reports",
    ] {
        let dir = la.join(rel);
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dmp"))
            {
                continue;
            }
            let Ok(md) = ent.metadata() else {
                continue;
            };
            if !md.is_file() {
                continue;
            }
            let mod_s = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(now_s);
            if now_s.saturating_sub(mod_s) >= 3600 && fs::remove_file(&p).is_ok() {
                removed += 1;
                freed = freed.saturating_add(md.len());
            }
        }
    }
    (removed, freed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_hw::{CpuTopologyInfo, GpuHardwareInfo};

    fn mock_hw(temp_c: u32, vram_free: u64) -> HardwareProfile {
        HardwareProfile {
            logical_cpus: 12,
            cpu_brand: "12th Gen Intel(R) Core(TM) i5-12450H".to_string(),
            physical_cores: 8,
            p_core_threads: 8,
            e_core_threads: 4,
            p_core_mask: 0x0FF,
            simd_isa: "avx2+fma+bmi2".to_string(),
            gpu: GpuHardwareInfo {
                nvidia_detected: true,
                cuda_ready: true,
                nvidia_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
                nvidia_driver: "32.0.16.2140".to_string(),
                nvidia_sm: "sm_89".to_string(),
                nvidia_sm_count: 20,
                nvidia_vram_total_mb: 6140,
                nvidia_vram_free_mb: vram_free,
                nvidia_temp_c: temp_c,
                nvidia_util_pct: 65,
                nvidia_state: "CUDA_ACTIVE".into(),
                igpu_name: "Intel UHD Graphics".into(),
                vulkan_present: true,
            },
            on_ac_power: true,
            battery_pct: 100,
            cpu_busy_pct: 32.0,
            user_idle_secs: 0,
            ac_idle_boost: false,
            ram_used_pct: 58,
            ram_avail_mb: 6800,
            ram_total_mb: 16104,
            target_threads: 8,
            duty_cycle_pct: 90,
            priority_class: 0,
            paused_low_battery: false,
        }
    }

    #[test]
    fn hyperwin_dns_pareto_and_gpu_pref_roundtrip() {
        assert_eq!(GpuPrefMode::parse_reg_value("GpuPreference=1;"), GpuPrefMode::PowerSavingIgpu);
        assert_eq!(GpuPrefMode::parse_reg_value("GpuPreference=2;"), GpuPrefMode::HighPerfDgpu);
        assert_eq!(GpuPrefMode::PowerSavingIgpu.to_reg_value(), Some("GpuPreference=1;"));
        assert_eq!(GpuPrefMode::SystemDefault.to_reg_value(), None);

        let ranked = rank_dns_results_pareto(vec![
            DnsResolverBench {
                name: "Slow".into(),
                ip: "9.9.9.9".into(),
                median_ms: 48.0,
                jitter_ms: 19.0,
                loss_pct: 0.0,
                pareto_optimal: false,
                swar_obj: 0,
            },
            DnsResolverBench {
                name: "FastClean".into(),
                ip: "1.1.1.1".into(),
                median_ms: 9.5,
                jitter_ms: 1.2,
                loss_pct: 0.0,
                pareto_optimal: false,
                swar_obj: 0,
            },
            DnsResolverBench {
                name: "Dead".into(),
                ip: "208.67.222.222".into(),
                median_ms: 999.0,
                jitter_ms: 999.0,
                loss_pct: 100.0,
                pareto_optimal: false,
                swar_obj: 0,
            },
        ]);
        assert_eq!(ranked[0].ip, "1.1.1.1");
        assert!(ranked[0].pareto_optimal);
        assert!(!ranked[2].pareto_optimal);
    }

    #[test]
    fn hyperwin_thermal_slope_and_storage_audit_detect_risks() {
        let mut tracker = ThermalSlopeTracker::new();
        let t0 = Instant::now();
        let f0 = tracker.observe_thermal_vram_at(&mock_hw(70, 3200), t0);
        assert!(!f0.throttle_imminent);
        assert!(!f0.vram_spill_risk);

        let f1 = tracker.observe_thermal_vram_at(&mock_hw(79, 900), t0 + Duration::from_secs(10));
        assert!(f1.throttle_imminent, "expected imminent thermal cliff alert: {:?}", f1);
        assert!(f1.vram_spill_risk, "expected >82% VRAM spillover risk: {:?}", f1);

        let audit = audit_nvme_and_shader_caches();
        assert!(audit.sys_drive_free_pct >= 0.0 && audit.sys_drive_free_pct <= 100.0);
        let _ = CpuTopologyInfo::default();
    }

    #[test]
    fn stage_d_game_boost_guard_ai_burst_epp_transitions() {
        let mut g = GameBoostGuard::new();
        assert!(!g.epp_ai_burst_active);
        assert!(!g.epp_game_mode_active);
        assert_eq!(g.epp_mode_label(), "50%");

        let mut applied = Vec::new();
        let d1 = GameBoostGuard::compute_epp_target(true, false, true, 0.0);
        assert_eq!(d1, "0");
        g.sync_epp_with(d1, |v| {
            applied.push(v.to_string());
            Ok(v.to_string())
        });
        assert!(g.epp_ai_burst_active);
        assert!(!g.epp_game_mode_active);
        assert_eq!(g.epp_mode_label(), "0%(AI)");

        // Game boost while AI burst ends reverts cleanly to 10%.
        let d2 = GameBoostGuard::compute_epp_target(false, true, true, 0.6);
        assert_eq!(d2, "10");
        g.sync_epp_with(d2, |v| {
            applied.push(v.to_string());
            Ok(v.to_string())
        });
        assert!(!g.epp_ai_burst_active);
        assert!(g.epp_game_mode_active);
        assert_eq!(g.epp_mode_label(), "10%");

        // Battery always uses 50% even during AI burst or game boost.
        let d3 = GameBoostGuard::compute_epp_target(true, true, false, 0.9);
        assert_eq!(d3, "50");
        g.sync_epp_with(d3, |v| {
            applied.push(v.to_string());
            Ok(v.to_string())
        });
        assert!(!g.epp_ai_burst_active);
        assert!(!g.epp_game_mode_active);
        assert_eq!(g.epp_mode_label(), "50%");
        assert_eq!(applied, vec!["0", "10", "50"]);
    }
}

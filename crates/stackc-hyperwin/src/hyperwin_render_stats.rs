//! HyperWin Governor 2.2 Game Rendering Pipeline, Deep RTX 4050 & Full Stats Engine.
//!
//! Pure Rust `std` + Win32 FFI (`user32`, `advapi32`, `iphlpapi`). Zero external crates,
//! zero `.unwrap()` outside tests, zero DLL injection into games, zero Standby-RAM purges.
//!
//! Capabilities:
//! 1. Display Refresh Rate (`EnumDisplaySettingsW`), Windows 11 HAGS, Flip-Model & VRR Auditor
//! 2. Windows MMCSS `Tasks\Games` Scheduler Audit (`GPU Priority`, `Priority`, `SystemResponsiveness`)
//! 3. Deep RTX 4050 Clock / Power / MemCtrl / PState Telemetry & Live Net Throughput (`GetIfTable`)
//! 4. DLSS DLL Inventory & Per-Game Auto-Profile Rules (`game_profiles.cfg`)
//! 5. 60-Sample Telemetry Sparkline Ring Buffer & Full Stats Snapshot Formatter

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::hyperwin_core::GovernorTickReport;
pub use crate::hyperwin_aaa_opt::*;
pub use crate::hyperwin_creator_web_opt::{
    export_creator_db_web_kit, format_creator_web_cli_report, pin_creator_apps_to_rtx,
    request_apply_browser_web_turbo_uac, request_optimize_creator_tdr_pagefile_uac,
    run_creator_web_opt_audit_and_bench, BrowserWebOptAudit, CreatorEngineAudit,
    CreatorWebOptSuiteReport, DataDbEfficiencyBench, MemoryPagefileAudit,
};
pub use stackc::hyperwin_math_compiler_opt::{
    export_math_compiler_pgo_kit, format_math_compiler_cli_report,
    request_optimize_compiler_dev_runtime_uac, run_math_compiler_opt_audit_and_bench,
    CompilerRuntimeAudit, ExtremeMathBench, HostCpuIsaCaps, MathCompilerOptSuiteReport,
};
pub use stackc::hyperwin_hifi_audio::{
    audit_audio_scheduler, export_hifi_audio_kit, format_hifi_audio_cli_report,
    pin_audiodg_to_pcores, request_optimize_pro_audio_mmcss_uac, run_hifi_audio_audit_and_bench,
    AudioSchedulerAudit, HiFiAudioDspBench, HiFiAudioSuiteReport, WasapiEndpointAudit,
};
pub use stackc::hyperwin_speech::{
    export_hyperspeech_kit, format_hyperspeech_cli_report, render_hyperspeech_tab_cards,
    request_unlock_onecore_sapi5_voices_uac, run_hyperspeech_audit_and_bench,
    speak_text_mastered_blocking, SpeechDspBench, SpeechEngineSuiteReport, VoiceOutputMode,
};
pub use stackc::hypermidi_engine::{
    format_hypermidi_cli_report, hypermidi_export_bridge_kit, run_hypermidi_audit_and_bench,
    HyperMidiSuiteReport,
};
pub use crate::hyperwin_universal_opt::{
    clean_safe_web_fs_caches, export_device_fs_web_kit, export_universal_opt_kit,
    format_device_fs_web_cli_report, format_universal_opt_cli_report,
    prune_stale_gpu_shader_caches, render_device_fs_web_tab_cards,
    request_apply_device_fs_mem_uac, request_optimize_win11_pipeline_and_nvme_uac,
    run_device_fs_web_suite_audit_and_bench, run_universal_opt_audit_and_bench,
    trim_idle_background_working_sets, DeviceFsWebSuiteReport, GpuDecoderAdapterCaps,
    IvtcAuditReport, SystemOptimalityAudit, UniversalFpsPlanRow, UniversalOptSuiteReport,
    ZeroCopyP010CudaBench,
};
use crate::hyperwin_net_gpu::{DnsResolverBench, GpuPrefEntry, GpuPrefMode, StorageShaderAudit, ThermalVramForecast, WifiNetTelemetry};
use crate::hyperwin_security::SecurityShieldSnapshot;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisplayHdrInfo {
    pub device_name: String,
    pub hdr_active: bool,
    pub hdr_supported: bool,
    pub bpc: u32,
    pub color_encoding: u32,
}

/// Canonical FPS cap: fixed-rate <=48 Hz TVs (24/25/30 Hz) lock to exact VBlank Hz
/// (avoiding -3 VRR drop-frame judder); >=60 Hz panels keep the VRR -3 margin.
pub fn effective_display_fps_cap(target_hz: u32) -> u32 {
    if target_hz > 0 && target_hz <= 48 {
        target_hz.max(24)
    } else {
        target_hz.max(60).saturating_sub(3)
    }
}

#[derive(Clone, Debug, Default)]
pub struct DisplayRenderAudit {
    pub width: u32,
    pub height: u32,
    pub current_hz: u32,
    pub max_hz: u32,
    pub hz_suboptimal: bool,
    pub hags_enabled: bool,
    pub windowed_opt_enabled: bool,
    pub vrr_enabled: bool,
    pub hdr_active: bool,
    pub hdr_supported: bool,
    pub has_4k30_hdr_tv: bool,
    pub tv_4k30_hdr_device: String,
    pub mmcss_gpu_priority: u32,
    pub mmcss_priority: u32,
    pub mmcss_sched_cat: String,
    pub mmcss_responsiveness: u32,
    pub recommended_fps_cap: u32,
    pub render_stability_index: u32,
}

#[derive(Clone, Debug, Default)]
pub struct DeepGpuTelemetry {
    pub present: bool,
    pub name: String,
    pub gr_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub power_draw_w: f32,
    pub power_limit_w: f32,
    pub gpu_util_pct: u32,
    pub mem_ctrl_util_pct: u32,
    pub temp_c: f32,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub pstate: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameProfileRule {
    pub exe_name: String,
    pub auto_gaming: bool,
    pub yield_ai_vram: bool,
    pub park_browsers: bool,
}

pub struct StatsHistoryRing {
    pub started_at: Instant,
    pub ticks_total: u64,
    pub total_pcore_boosts: u64,
    pub total_ecore_parks: u64,
    pub total_mem_prio_applied: u64,
    pub total_vram_yields: u64,
    pub bufferbloat_events: u64,
    pub cpu_pct: VecDeque<f32>,
    pub gpu_temp_c: VecDeque<f32>,
    pub vram_pct: VecDeque<f32>,
    pub gw_rtt_ms: VecDeque<f32>,
    pub net_rx_kbps: VecDeque<f32>,
    pub net_tx_kbps: VecDeque<f32>,
    pub prev_rx_bytes: u64,
    pub prev_tx_bytes: u64,
    pub prev_net_ts: Option<Instant>,
    pub last_rx_kbps: f32,
    pub last_tx_kbps: f32,
}

impl Default for StatsHistoryRing {
    fn default() -> Self {
        Self::new()
    }
}

impl StatsHistoryRing {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            ticks_total: 0,
            total_pcore_boosts: 0,
            total_ecore_parks: 0,
            total_mem_prio_applied: 0,
            total_vram_yields: 0,
            bufferbloat_events: 0,
            cpu_pct: VecDeque::with_capacity(60),
            gpu_temp_c: VecDeque::with_capacity(60),
            vram_pct: VecDeque::with_capacity(60),
            gw_rtt_ms: VecDeque::with_capacity(60),
            net_rx_kbps: VecDeque::with_capacity(60),
            net_tx_kbps: VecDeque::with_capacity(60),
            prev_rx_bytes: 0,
            prev_tx_bytes: 0,
            prev_net_ts: None,
            last_rx_kbps: 0.0,
            last_tx_kbps: 0.0,
        }
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    pub fn push_sample(
        &mut self,
        cpu_pct: f32,
        gpu_temp_c: f32,
        vram_pct: f32,
        wifi: &WifiNetTelemetry,
        rep: &GovernorTickReport,
        rx_bytes: u64,
        tx_bytes: u64,
    ) {
        self.push_sample_at(cpu_pct, gpu_temp_c, vram_pct, wifi, rep, rx_bytes, tx_bytes, Instant::now());
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_sample_at(
        &mut self,
        cpu_pct: f32,
        gpu_temp_c: f32,
        vram_pct: f32,
        wifi: &WifiNetTelemetry,
        rep: &GovernorTickReport,
        rx_bytes: u64,
        tx_bytes: u64,
        now: Instant,
    ) {
        self.ticks_total += 1;
        self.total_pcore_boosts += rep.pcore_boosted as u64;
        self.total_ecore_parks += rep.ecore_parked as u64;
        self.total_mem_prio_applied += rep.mem_prio_applied as u64;
        if wifi.bufferbloat_detected {
            self.bufferbloat_events += 1;
        }

        if let Some(prev_t) = self.prev_net_ts {
            let dt = now.saturating_duration_since(prev_t).as_secs_f64();
            if dt >= 0.25 && rx_bytes >= self.prev_rx_bytes && tx_bytes >= self.prev_tx_bytes {
                self.last_rx_kbps = (((rx_bytes - self.prev_rx_bytes) as f64) / 1024.0 / dt) as f32;
                self.last_tx_kbps = (((tx_bytes - self.prev_tx_bytes) as f64) / 1024.0 / dt) as f32;
            }
        }
        self.prev_rx_bytes = rx_bytes;
        self.prev_tx_bytes = tx_bytes;
        self.prev_net_ts = Some(now);

        push_ring(&mut self.cpu_pct, cpu_pct.clamp(0.0, 100.0));
        push_ring(&mut self.gpu_temp_c, gpu_temp_c.clamp(0.0, 110.0));
        push_ring(&mut self.vram_pct, vram_pct.clamp(0.0, 100.0));
        push_ring(&mut self.gw_rtt_ms, (wifi.gateway_rtt_ms as f32).clamp(0.0, 500.0));
        push_ring(&mut self.net_rx_kbps, self.last_rx_kbps.max(0.0));
        push_ring(&mut self.net_tx_kbps, self.last_tx_kbps.max(0.0));
    }

    pub fn gw_rtt_min_p95(&self) -> (f32, f32) {
        if self.gw_rtt_ms.is_empty() {
            return (0.0, 0.0);
        }
        let mut vals: Vec<f32> = self.gw_rtt_ms.iter().copied().collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        let min_v = vals[0];
        let p95_idx = ((vals.len() * 95) / 100).min(vals.len() - 1);
        (min_v, vals[p95_idx])
    }
}

fn push_ring(ring: &mut VecDeque<f32>, val: f32) {
    if ring.len() >= 60 {
        ring.pop_front();
    }
    ring.push_back(val);
}

pub fn compute_display_stability_index_with_hdr(
    current_hz: u32,
    max_hz: u32,
    hags_enabled: bool,
    windowed_opt_enabled: bool,
    smooth_score: f32,
    temp_c: f32,
    vram_pct: u32,
    intentional_hdr_low_hz: bool,
) -> (bool, u32, u32) {
    let hz_suboptimal = max_hz > current_hz && current_hz > 0 && !intentional_hdr_low_hz;
    let recommended_fps_cap = if current_hz >= 75 {
        current_hz - 3
    } else if current_hz >= 48 {
        current_hz - 2
    } else if current_hz >= 23 {
        current_hz
    } else {
        60
    };
    let mut score = (smooth_score.clamp(0.0, 1.0) * 52.0) as i32;
    if !hz_suboptimal && current_hz > 0 {
        score += 18;
    } else {
        score += 4;
    }
    if hags_enabled {
        score += 12;
    }
    if windowed_opt_enabled {
        score += 12;
    }
    if temp_c < 78.0 {
        score += 3;
    } else if temp_c >= 84.0 {
        score -= 10;
    }
    if vram_pct < 82 {
        score += 3;
    } else {
        score -= 8;
    }
    (hz_suboptimal, recommended_fps_cap, score.clamp(0, 100) as u32)
}

pub fn compute_display_stability_index(
    current_hz: u32,
    max_hz: u32,
    hags_enabled: bool,
    windowed_opt_enabled: bool,
    smooth_score: f32,
    temp_c: f32,
    vram_pct: u32,
) -> (bool, u32, u32) {
    compute_display_stability_index_with_hdr(
        current_hz,
        max_hz,
        hags_enabled,
        windowed_opt_enabled,
        smooth_score,
        temp_c,
        vram_pct,
        false,
    )
}

pub fn parse_nvidia_deep_csv(line: &str) -> DeepGpuTelemetry {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return DeepGpuTelemetry::default();
    }
    let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
    if parts.len() < 11 {
        return DeepGpuTelemetry::default();
    }
    let parse_u32 = |s: &str| -> u32 {
        s.parse::<f64>().map(|v| v.max(0.0).round() as u32).unwrap_or(0)
    };
    let parse_f32 = |s: &str| -> f32 {
        s.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0)
    };
    let parse_u64 = |s: &str| -> u64 {
        s.parse::<f64>().map(|v| v.max(0.0).round() as u64).unwrap_or(0)
    };
    DeepGpuTelemetry {
        present: true,
        name: parts[0].to_string(),
        gr_clock_mhz: parse_u32(parts[1]),
        mem_clock_mhz: parse_u32(parts[2]),
        power_draw_w: parse_f32(parts[3]),
        power_limit_w: parse_f32(parts[4]),
        gpu_util_pct: parse_u32(parts[5]),
        mem_ctrl_util_pct: parse_u32(parts[6]),
        temp_c: parse_f32(parts[7]),
        vram_used_mb: parse_u64(parts[8]),
        vram_total_mb: parse_u64(parts[9]),
        pstate: parts[10].to_string(),
    }
}

#[cfg(windows)]
mod win32_render {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;

    pub type HANDLE = *mut c_void;
    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const HKEY_CURRENT_USER: HANDLE = 0x8000_0001u32 as usize as HANDLE;
    const HKEY_LOCAL_MACHINE: HANDLE = 0x8000_0002u32 as usize as HANDLE;
    const KEY_READ: u32 = 0x0002_0019;
    const KEY_WRITE: u32 = 0x0002_0006;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;
    const REG_DWORD: u32 = 4;
    const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplaySettingsW(
            lpsz_device_name: *const u16,
            i_mode_num: u32,
            lp_dev_mode: *mut u8,
        ) -> i32;
        fn EnumDisplayDevicesW(
            lp_device: *const u16,
            i_dev_num: u32,
            lp_display_device: *mut u8,
            dw_flags: u32,
        ) -> i32;
        fn GetDisplayConfigBufferSizes(
            flags: u32,
            num_path_array_elements: *mut u32,
            num_mode_info_array_elements: *mut u32,
        ) -> i32;
        fn QueryDisplayConfig(
            flags: u32,
            num_path_array_elements: *mut u32,
            path_array: *mut u8,
            num_mode_info_array_elements: *mut u32,
            mode_info_array: *mut u8,
            current_topology_id: *mut c_void,
        ) -> i32;
        fn DisplayConfigGetDeviceInfo(request_packet: *mut u8) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            h_key: HANDLE,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut HANDLE,
        ) -> i32;
        fn RegQueryValueExW(
            h_key: HANDLE,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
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
        fn RegCloseKey(h_key: HANDLE) -> i32;
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetIfTable(p_if_table: *mut u8, pdw_size: *mut u32, b_order: i32) -> u32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SetCurrentProcessExplicitAppUserModelID(app_id: *const u16) -> i32;
    }

    fn to_wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub fn set_aumid(app_id: &str) {
        let w = to_wide_z(app_id);
        // SAFETY: Valid null-terminated UTF-16 AppUserModelID string passed to `shell32.dll`.
        unsafe {
            let _ = SetCurrentProcessExplicitAppUserModelID(w.as_ptr());
        }
    }

    pub fn probe_display_modes() -> (u32, u32, u32, u32) {
        let mut dm = [0u8; 220];
        dm[68..70].copy_from_slice(&220u16.to_le_bytes());
        // SAFETY: `dm` is a 220-byte `DEVMODEW` buffer with `dmSize=220` at byte offset 68.
        unsafe {
            if EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, dm.as_mut_ptr()) == 0 {
                return (0, 0, 60, 60);
            }
        }
        let width = u32::from_le_bytes([dm[172], dm[173], dm[174], dm[175]]);
        let height = u32::from_le_bytes([dm[176], dm[177], dm[178], dm[179]]);
        let current_hz = u32::from_le_bytes([dm[184], dm[185], dm[186], dm[187]]);
        let mut max_hz = current_hz;
        for idx in 0..512u32 {
            let mut mode_dm = [0u8; 220];
            mode_dm[68..70].copy_from_slice(&220u16.to_le_bytes());
            // SAFETY: Stack 220-byte `DEVMODEW` buffer with exact `dmSize=220`.
            let ok = unsafe { EnumDisplaySettingsW(std::ptr::null(), idx, mode_dm.as_mut_ptr()) };
            if ok == 0 {
                break;
            }
            let w = u32::from_le_bytes([mode_dm[172], mode_dm[173], mode_dm[174], mode_dm[175]]);
            let h = u32::from_le_bytes([mode_dm[176], mode_dm[177], mode_dm[178], mode_dm[179]]);
            let hz = u32::from_le_bytes([mode_dm[184], mode_dm[185], mode_dm[186], mode_dm[187]]);
            if w == width && h == height && hz > max_hz && hz <= 600 {
                max_hz = hz;
            }
        }
        (width, height, current_hz, max_hz)
    }

    pub fn probe_primary_device_name() -> String {
        for idx in 0..16u32 {
            let mut dd = [0u8; 840];
            dd[0..4].copy_from_slice(&840u32.to_le_bytes());
            // SAFETY: Stack 840-byte `DISPLAY_DEVICEW` with `cb = 840`.
            if unsafe { EnumDisplayDevicesW(std::ptr::null(), idx, dd.as_mut_ptr(), 0) } == 0 {
                break;
            }
            let flags = u32::from_le_bytes([dd[324], dd[325], dd[326], dd[327]]);
            if (flags & 0x0000_0004) != 0 {
                let mut u16s = Vec::with_capacity(32);
                for i in 0..32usize {
                    let k = 4 + i * 2;
                    let ch = u16::from_le_bytes([dd[k], dd[k + 1]]);
                    if ch == 0 {
                        break;
                    }
                    u16s.push(ch);
                }
                return String::from_utf16_lossy(&u16s);
            }
        }
        String::new()
    }

    pub fn probe_device_res_hz(device_name: &str) -> Option<(u32, u32, u32)> {
        let dev_w = to_wide_z(device_name);
        let mut dm = [0u8; 220];
        dm[68..70].copy_from_slice(&220u16.to_le_bytes());
        // SAFETY: Valid UTF-16 display device name and 220-byte `DEVMODEW`.
        if unsafe { EnumDisplaySettingsW(dev_w.as_ptr(), ENUM_CURRENT_SETTINGS, dm.as_mut_ptr()) } == 0 {
            return None;
        }
        let w = u32::from_le_bytes([dm[172], dm[173], dm[174], dm[175]]);
        let h = u32::from_le_bytes([dm[176], dm[177], dm[178], dm[179]]);
        let hz = u32::from_le_bytes([dm[184], dm[185], dm[186], dm[187]]);
        Some((w, h, hz))
    }

    pub fn probe_all_displays_hdr_status() -> Vec<DisplayHdrInfo> {
        let mut out = Vec::new();
        let mut np = 0u32;
        let mut nm = 0u32;
        // SAFETY: Queries active DisplayConfig buffer sizes (`QDC_ONLY_ACTIVE_PATHS = 2`).
        if unsafe { GetDisplayConfigBufferSizes(2, &mut np, &mut nm) } != 0 || np == 0 {
            return out;
        }
        let mut paths = vec![0u8; (np as usize) * 72];
        let mut modes = vec![0u8; (nm as usize) * 64];
        // SAFETY: Buffers sized directly from `GetDisplayConfigBufferSizes` (`72`/`64` byte structs).
        if unsafe {
            QueryDisplayConfig(
                2,
                &mut np,
                paths.as_mut_ptr(),
                &mut nm,
                modes.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        } != 0
        {
            return out;
        }
        for i in 0..(np as usize) {
            let p = &paths[i * 72..(i + 1) * 72];
            // Source header: type=1, size=84, sourceInfo.adapterId @ 0..8, sourceInfo.id @ 8..12
            let mut sn = [0u8; 84];
            sn[0..4].copy_from_slice(&1u32.to_le_bytes());
            sn[4..8].copy_from_slice(&84u32.to_le_bytes());
            sn[8..16].copy_from_slice(&p[0..8]);
            sn[16..20].copy_from_slice(&p[8..12]);
            // SAFETY: Stack 84-byte `DISPLAYCONFIG_SOURCE_DEVICE_NAME`.
            if unsafe { DisplayConfigGetDeviceInfo(sn.as_mut_ptr()) } != 0 {
                continue;
            }
            let mut u16s = Vec::with_capacity(32);
            for k in 0..32usize {
                let off = 20 + k * 2;
                let ch = u16::from_le_bytes([sn[off], sn[off + 1]]);
                if ch == 0 {
                    break;
                }
                u16s.push(ch);
            }
            let device_name = String::from_utf16_lossy(&u16s);

            // Target advanced color info v2 (Win11 24H2+): type=15, size=36, targetInfo.adapterId @ 20..28, targetInfo.id @ 28..32
            let mut ac2 = [0u8; 36];
            ac2[0..4].copy_from_slice(&15u32.to_le_bytes());
            ac2[4..8].copy_from_slice(&36u32.to_le_bytes());
            ac2[8..16].copy_from_slice(&p[20..28]);
            ac2[16..20].copy_from_slice(&p[28..32]);
            // SAFETY: Stack 36-byte `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2`.
            let rc2 = unsafe { DisplayConfigGetDeviceInfo(ac2.as_mut_ptr()) };
            let (hdr_active, hdr_supported, bpc, color_encoding) = if rc2 == 0 {
                let value = u32::from_le_bytes([ac2[20], ac2[21], ac2[22], ac2[23]]);
                let enc = u32::from_le_bytes([ac2[24], ac2[25], ac2[26], ac2[27]]);
                let b = u32::from_le_bytes([ac2[28], ac2[29], ac2[30], ac2[31]]);
                let mode = u32::from_le_bytes([ac2[32], ac2[33], ac2[34], ac2[35]]);
                ((value & 2) != 0 && mode == 2, (value & 16) != 0, b, enc)
            } else {
                // Fallback for older Windows 10: type=9, size=32.
                let mut ac1 = [0u8; 32];
                ac1[0..4].copy_from_slice(&9u32.to_le_bytes());
                ac1[4..8].copy_from_slice(&32u32.to_le_bytes());
                ac1[8..16].copy_from_slice(&p[20..28]);
                ac1[16..20].copy_from_slice(&p[28..32]);
                // SAFETY: Stack 32-byte `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO`.
                if unsafe { DisplayConfigGetDeviceInfo(ac1.as_mut_ptr()) } == 0 {
                    let value = u32::from_le_bytes([ac1[20], ac1[21], ac1[22], ac1[23]]);
                    let enc = u32::from_le_bytes([ac1[24], ac1[25], ac1[26], ac1[27]]);
                    let b = u32::from_le_bytes([ac1[28], ac1[29], ac1[30], ac1[31]]);
                    ((value & 2) != 0, (value & 1) != 0, b, enc)
                } else {
                    (false, false, 8, 0)
                }
            };
            out.push(DisplayHdrInfo {
                device_name,
                hdr_active,
                hdr_supported,
                bpc,
                color_encoding,
            });
        }
        out
    }

    pub fn read_dword(hklm: bool, subkey: &str, name: &str) -> Option<u32> {
        let root = if hklm { HKEY_LOCAL_MACHINE } else { HKEY_CURRENT_USER };
        let sub_w = to_wide_z(subkey);
        let val_w = to_wide_z(name);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 registry names and stack u32 closed via `RegCloseKey`.
        unsafe {
            if RegOpenKeyExW(root, sub_w.as_ptr(), 0, KEY_READ, &mut hkey) != 0 || hkey.is_null() {
                return None;
            }
            let mut typ = 0u32;
            let mut data = [0u8; 4];
            let mut sz = 4u32;
            let rc = RegQueryValueExW(
                hkey,
                val_w.as_ptr(),
                std::ptr::null_mut(),
                &mut typ,
                data.as_mut_ptr(),
                &mut sz,
            );
            RegCloseKey(hkey);
            if rc == 0 && typ == REG_DWORD && sz == 4 {
                Some(u32::from_le_bytes(data))
            } else {
                None
            }
        }
    }

    pub fn read_sz(hklm: bool, subkey: &str, name: &str) -> Option<String> {
        let root = if hklm { HKEY_LOCAL_MACHINE } else { HKEY_CURRENT_USER };
        let sub_w = to_wide_z(subkey);
        let val_w = to_wide_z(name);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 registry names and stack byte buffer closed via `RegCloseKey`.
        unsafe {
            if RegOpenKeyExW(root, sub_w.as_ptr(), 0, KEY_READ, &mut hkey) != 0 || hkey.is_null() {
                return None;
            }
            let mut typ = 0u32;
            let mut buf = [0u8; 512];
            let mut sz = buf.len() as u32;
            let rc = RegQueryValueExW(
                hkey,
                val_w.as_ptr(),
                std::ptr::null_mut(),
                &mut typ,
                buf.as_mut_ptr(),
                &mut sz,
            );
            RegCloseKey(hkey);
            if rc == 0 && (typ == REG_SZ || typ == REG_EXPAND_SZ) && sz >= 2 {
                let n = (sz as usize) / 2;
                let mut w = Vec::with_capacity(n);
                for i in 0..n {
                    let ch = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
                    if ch == 0 {
                        break;
                    }
                    w.push(ch);
                }
                Some(String::from_utf16_lossy(&w))
            } else {
                None
            }
        }
    }

    pub fn write_hkcu_dx_global(val: &str) -> Result<String, String> {
        let sub_w = to_wide_z("Software\\Microsoft\\DirectX\\UserGpuPreferences");
        let name_w = to_wide_z("DirectXUserGlobalSettings");
        let data_w = to_wide_z(val);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 HKCU registry key and UTF-16 value bytes closed cleanly before return.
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
            // SAFETY: `data_w` is an owned UTF-16 slice whose byte size equals `data_w.len() * 2`.
            let bytes = std::slice::from_raw_parts(
                data_w.as_ptr() as *const u8,
                data_w.len() * std::mem::size_of::<u16>(),
            );
            let wrc = RegSetValueExW(
                hkey,
                name_w.as_ptr(),
                0,
                REG_SZ,
                bytes.as_ptr(),
                bytes.len() as u32,
            );
            RegCloseKey(hkey);
            if wrc == 0 {
                Ok("Enabled Windows 11 Windowed Optimizations (Flip-Model) + VRR".to_string())
            } else {
                Err(format!("RegSetValueExW err={}", wrc))
            }
        }
    }

    pub fn query_nvidia_smi_csv() -> DeepGpuTelemetry {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=name,clocks.gr,clocks.mem,power.draw,power.limit,utilization.gpu,utilization.memory,temperature.gpu,memory.used,memory.total,pstate",
            "--format=csv,noheader,nounits",
        ]);
        cmd.creation_flags(CREATE_NO_WINDOW);
        let Ok(out) = cmd.output() else {
            return DeepGpuTelemetry::default();
        };
        if !out.status.success() {
            return DeepGpuTelemetry::default();
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let first = s.lines().next().unwrap_or("");
        parse_nvidia_deep_csv(first)
    }

    pub fn read_net_octets() -> (u64, u64) {
        let mut sz = 0u32;
        // SAFETY: Standard Win32 two-call `GetIfTable` query sizing + bounds-checked row reads.
        unsafe {
            let _ = GetIfTable(std::ptr::null_mut(), &mut sz, 0);
            if sz < 4 || sz > 2 * 1024 * 1024 {
                return (0, 0);
            }
            let mut buf = vec![0u8; sz as usize + 64];
            let mut cap = buf.len() as u32;
            if GetIfTable(buf.as_mut_ptr(), &mut cap, 0) != 0 {
                return (0, 0);
            }
            let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            const ROW_SZ: usize = 860;
            let max_rows = buf.len().saturating_sub(4) / ROW_SZ;
            let count = n.min(max_rows);
            let mut rx_tot = 0u64;
            let mut tx_tot = 0u64;
            for i in 0..count {
                let off = 4 + i * ROW_SZ;
                let if_type = u32::from_le_bytes([buf[off + 516], buf[off + 517], buf[off + 518], buf[off + 519]]);
                if if_type == 24 {
                    continue;
                }
                let in_oct = u32::from_le_bytes([buf[off + 552], buf[off + 553], buf[off + 554], buf[off + 555]]) as u64;
                let out_oct = u32::from_le_bytes([buf[off + 576], buf[off + 577], buf[off + 578], buf[off + 579]]) as u64;
                rx_tot = rx_tot.saturating_add(in_oct);
                tx_tot = tx_tot.saturating_add(out_oct);
            }
            (rx_tot, tx_tot)
        }
    }
}

pub fn set_hyperwin_app_user_model_id() {
    #[cfg(windows)]
    win32_render::set_aumid("HyperWin.Governor");
}

pub fn probe_deep_gpu_telemetry() -> DeepGpuTelemetry {
    #[cfg(windows)]
    {
        win32_render::query_nvidia_smi_csv()
    }
    #[cfg(not(windows))]
    {
        DeepGpuTelemetry::default()
    }
}

pub fn probe_net_total_octets() -> (u64, u64) {
    #[cfg(windows)]
    {
        win32_render::read_net_octets()
    }
    #[cfg(not(windows))]
    {
        (0, 0)
    }
}

pub fn probe_all_displays_hdr_status() -> Vec<DisplayHdrInfo> {
    #[cfg(windows)]
    {
        win32_render::probe_all_displays_hdr_status()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

pub fn probe_display_and_render_pipeline(smooth_score: f32, temp_c: f32, vram_pct: u32) -> DisplayRenderAudit {
    #[cfg(windows)]
    {
        let (width, height, current_hz, max_hz) = win32_render::probe_display_modes();
        let hdr_list = win32_render::probe_all_displays_hdr_status();
        let primary_name = win32_render::probe_primary_device_name();
        let primary_hdr = hdr_list
            .iter()
            .find(|h| !primary_name.is_empty() && h.device_name.eq_ignore_ascii_case(&primary_name))
            .or_else(|| hdr_list.first());
        let hdr_active = primary_hdr.map(|h| h.hdr_active).unwrap_or(false);
        let hdr_supported = primary_hdr.map(|h| h.hdr_supported).unwrap_or(false);
        let mut has_4k30_hdr_tv = false;
        let mut tv_4k30_hdr_device = String::new();
        for h in &hdr_list {
            if h.hdr_active {
                if let Some((dw, dh, dhz)) = win32_render::probe_device_res_hz(&h.device_name) {
                    if dw >= 3840 && dh >= 2160 && (29..=31).contains(&dhz) {
                        has_4k30_hdr_tv = true;
                        tv_4k30_hdr_device = h.device_name.clone();
                        break;
                    }
                }
            }
        }
        let intentional_hdr_low_hz =
            width >= 3840 && height >= 2160 && (29..=31).contains(&current_hz) && hdr_active;
        let hags = win32_render::read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers",
            "HwSchMode",
        )
        .unwrap_or(1)
            == 2;
        let dx_glob = win32_render::read_sz(
            false,
            "Software\\Microsoft\\DirectX\\UserGpuPreferences",
            "DirectXUserGlobalSettings",
        )
        .unwrap_or_default()
        .to_ascii_lowercase();
        let windowed_opt = dx_glob.contains("swapeffectupgradeenable=1");
        let vrr_en = dx_glob.contains("vrroptimizeenable=1");

        let mmcss_resp = win32_render::read_dword(
            true,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Multimedia\\SystemProfile",
            "SystemResponsiveness",
        )
        .unwrap_or(20);
        let mmcss_gpu_prio = win32_render::read_dword(
            true,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Multimedia\\SystemProfile\\Tasks\\Games",
            "GPU Priority",
        )
        .unwrap_or(8);
        let mmcss_prio = win32_render::read_dword(
            true,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Multimedia\\SystemProfile\\Tasks\\Games",
            "Priority",
        )
        .unwrap_or(2);
        let mmcss_cat = win32_render::read_sz(
            true,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Multimedia\\SystemProfile\\Tasks\\Games",
            "Scheduling Category",
        )
        .unwrap_or_else(|| "Medium".to_string());

        let (hz_suboptimal, cap, idx) = compute_display_stability_index_with_hdr(
            current_hz,
            max_hz,
            hags,
            windowed_opt,
            smooth_score,
            temp_c,
            vram_pct,
            intentional_hdr_low_hz,
        );
        DisplayRenderAudit {
            width,
            height,
            current_hz,
            max_hz,
            hz_suboptimal,
            hags_enabled: hags,
            windowed_opt_enabled: windowed_opt,
            vrr_enabled: vrr_en,
            hdr_active,
            hdr_supported,
            has_4k30_hdr_tv,
            tv_4k30_hdr_device,
            mmcss_gpu_priority: mmcss_gpu_prio,
            mmcss_priority: mmcss_prio,
            mmcss_sched_cat: mmcss_cat,
            mmcss_responsiveness: mmcss_resp,
            recommended_fps_cap: cap,
            render_stability_index: idx,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (smooth_score, temp_c, vram_pct);
        DisplayRenderAudit::default()
    }
}

pub fn enable_win11_windowed_vrr_global() -> Result<String, String> {
    #[cfg(windows)]
    {
        win32_render::write_hkcu_dx_global("SwapEffectUpgradeEnable=1;VRROptimizeEnable=1;")
    }
    #[cfg(not(windows))]
    {
        Err("Windows only".to_string())
    }
}

pub fn scan_installed_dlss_summary() -> (usize, String) {
    let mut dirs_to_check = Vec::new();
    for base in [
        "C:\\Program Files (x86)\\Steam\\steamapps\\common",
        "C:\\Program Files\\Epic Games",
        "D:\\SteamLibrary\\steamapps\\common",
        "D:\\Games",
    ] {
        let p = Path::new(base);
        if p.is_dir() {
            dirs_to_check.push(p.to_path_buf());
        }
    }
    let mut found = 0usize;
    let mut sample = String::new();
    let mut budget = 1500usize;
    fn walk_dlss(dir: &Path, depth: usize, budget: &mut usize, found: &mut usize, sample: &mut String) {
        if depth > 4 || *budget == 0 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            if *budget == 0 {
                break;
            }
            *budget -= 1;
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_dir() {
                walk_dlss(&p, depth + 1, budget, found, sample);
            } else if p
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("nvngx_dlss.dll"))
            {
                *found += 1;
                if sample.is_empty() {
                    *sample = p
                        .parent()
                        .and_then(|pp| pp.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("game")
                        .to_string();
                }
            }
        }
    }
    for d in dirs_to_check {
        walk_dlss(&d, 0, &mut budget, &mut found, &mut sample);
    }
    let desc = if found > 0 {
        format!("{} nvngx_dlss.dll ({})", found, sample)
    } else {
        "0 DLSS titles scanned in default dirs".to_string()
    };
    (found, desc)
}

pub fn load_game_profile_rules() -> Vec<GameProfileRule> {
    let path = if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join("HyperWinGovernor").join("game_profiles.cfg")
    } else {
        PathBuf::from("game_profiles.cfg")
    };
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in raw.lines() {
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with('#') {
            continue;
        }
        let mut p = tr.splitn(4, '|');
        if let (Some(exe), Some(ag), Some(ya), Some(pb)) = (p.next(), p.next(), p.next(), p.next()) {
            out.push(GameProfileRule {
                exe_name: exe.trim().to_string(),
                auto_gaming: ag == "1",
                yield_ai_vram: ya == "1",
                park_browsers: pb == "1",
            });
        }
    }
    out
}

pub fn save_game_profile_rules(rules: &[GameProfileRule]) -> Result<String, String> {
    let dir = if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join("HyperWinGovernor")
    } else {
        PathBuf::from("HyperWinGovernor")
    };
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir: {}", e))?;
    let path = dir.join("game_profiles.cfg");
    let mut body = String::from("# HyperWin Governor 2.2 Per-Game Rules\n");
    for r in rules {
        body.push_str(&format!(
            "{}|{}|{}|{}\n",
            r.exe_name.replace('|', "_"),
            u8::from(r.auto_gaming),
            u8::from(r.yield_ai_vram),
            u8::from(r.park_browsers)
        ));
    }
    fs::write(&path, body.as_bytes()).map_err(|e| format!("write rules: {}", e))?;
    Ok(format!("Saved {} per-game profile rule(s)", rules.len()))
}

#[allow(clippy::too_many_arguments)]
pub fn format_hyperwin_full_stats(
    rep: &GovernorTickReport,
    deep_gpu: &DeepGpuTelemetry,
    disp: &DisplayRenderAudit,
    thermal: &ThermalVramForecast,
    wifi: &WifiNetTelemetry,
    dns: &[DnsResolverBench],
    gpu_prefs: &[GpuPrefEntry],
    storage: &StorageShaderAudit,
    sec: &SecurityShieldSnapshot,
    hist: &StatsHistoryRing,
    dlss_summary: &str,
) -> String {
    let ts_now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let fg_proc = rep
        .processes
        .iter()
        .find(|p| p.is_foreground)
        .map(|p| format!("{} (PID {}, {} MB, {})", p.name, p.pid, p.ram_mb, p.class.label()))
        .unwrap_or_else(|| "Desktop / Shell".to_string());
    let total_threads: u32 = rep.processes.iter().map(|p| p.threads).sum();
    let igpu_cnt = gpu_prefs.iter().filter(|e| e.mode == GpuPrefMode::PowerSavingIgpu).count();
    let dgpu_cnt = gpu_prefs.iter().filter(|e| e.mode == GpuPrefMode::HighPerfDgpu).count();
    let (gw_min, gw_p95) = hist.gw_rtt_min_p95();
    let best_dns = dns
        .first()
        .map(|d| format!("{} ({}) {:.1}ms jit={:.1}ms", d.name, d.ip, d.median_ms, d.jitter_ms))
        .unwrap_or_else(|| "unbenchmarked".to_string());

    format!(
        "=== HYPERWIN GOVERNOR 3.3 FULL STATS ===\n\
         Identity      : HyperWin Governor (PID {} | ts={}) | Uptime={}s | Profile={} | LiveGovern={}\n\
         CPU & P/E     : {} | Logical={} (P=0x{:X}, E=0x{:X}) | Busy={:.1}% | C2 Smooth={:.3} | Pareto={}\n\
         Scheduler     : Procs={} | Threads={} | Foreground={}\n\
         Work Placement: P-Core Boost={} | E-Core+EcoQoS={} | OS/AntiCheat Locked={} | Applied={} | MemPrio={}\n\
         RTX GPU       : {} | Core={} MHz | Mem={} MHz | Power={:.1}W | Util={}% | MemCtrl={}% | Temp={:.1}C ({:+.1}C/10s) | {}\n\
         VRAM & Prefs  : {}/{} MB ({}%) | Contention={} | iGPU Saved Apps={} | dGPU Pinned={}\n\
         Display/Render: {}x{} @ {}Hz (Max {}Hz, Suboptimal={}) | Cap={} FPS | StabilityIdx={}/100 | DLSS={}\n\
         Win11 Pipeline: HAGS={} | WindowedFlip={} | VRR={} | MMCSS(Games): GPU_Prio={} Prio={} Cat={} Resp={}%\n\
         RAM & Storage : RAM Free {}/{} MB ({}% used) | S3 Sim={:.3} | C: Free {:.1}/{:.1} GB ({:.1}%) | DXCache={:.1} MB | D3DSCache={:.1} MB\n\
         Wi-Fi & Net   : SSID={} | Band={} | Sig={}% | Auth={}/{} | Link RX/TX={}/{} Mbps | Live={:.1}/{:.1} KB/s\n\
         Latency & DNS : GW {} RTT={:.1}ms (min={:.1}, p95={:.1}, jit={:.1}) | BufferbloatEvents={} | BestDNS={}\n\
         Security      : HyperSAT={} ({}/{}) | Masquerade={} | PersistNew={} (Total {}) | ExtTCP={} (Suspect={}) | CanaryIntact={}\n\
         Session Totals: Ticks={} | TotalPBoosts={} | TotalEParks={} | TotalMemPrio={} | VramYields={}\n",
        std::process::id(),
        ts_now,
        hist.uptime_secs(),
        rep.profile.label(),
        rep.active_govern,
        rep.hw.cpu_brand,
        rep.hw.logical_cpus,
        rep.p_core_mask,
        rep.e_core_mask,
        rep.hw.cpu_busy_pct,
        rep.smooth_score,
        rep.pareto_frontier_count,
        rep.processes.len(),
        total_threads,
        fg_proc,
        rep.pcore_boosted,
        rep.ecore_parked,
        rep.protected_skipped,
        rep.actions_applied,
        rep.mem_prio_applied,
        if deep_gpu.present { deep_gpu.name.as_str() } else { rep.hw.gpu.nvidia_name.as_str() },
        deep_gpu.gr_clock_mhz,
        deep_gpu.mem_clock_mhz,
        deep_gpu.power_draw_w,
        deep_gpu.gpu_util_pct.max(rep.hw.gpu.nvidia_util_pct),
        deep_gpu.mem_ctrl_util_pct,
        if deep_gpu.temp_c > 0.0 { deep_gpu.temp_c } else { rep.hw.gpu.nvidia_temp_c as f32 },
        thermal.temp_slope_c_per_10s,
        if deep_gpu.pstate.is_empty() { "P?" } else { deep_gpu.pstate.as_str() },
        thermal.vram_used_mb,
        rep.hw.gpu.nvidia_vram_total_mb,
        thermal.vram_used_pct,
        rep.vram_contention,
        igpu_cnt,
        dgpu_cnt,
        disp.width,
        disp.height,
        disp.current_hz,
        disp.max_hz,
        disp.hz_suboptimal,
        disp.recommended_fps_cap,
        disp.render_stability_index,
        dlss_summary,
        disp.hags_enabled,
        disp.windowed_opt_enabled,
        disp.vrr_enabled,
        disp.mmcss_gpu_priority,
        disp.mmcss_priority,
        disp.mmcss_sched_cat,
        disp.mmcss_responsiveness,
        rep.hw.ram_avail_mb,
        rep.hw.ram_total_mb,
        rep.hw.ram_used_pct,
        rep.drift_sim,
        storage.sys_drive_free_gb,
        storage.sys_drive_total_gb,
        storage.sys_drive_free_pct,
        storage.nvidia_dxcache_mb,
        storage.d3d_scache_mb,
        if wifi.ssid.is_empty() { "Ethernet/Off" } else { wifi.ssid.as_str() },
        wifi.band_label,
        wifi.signal_pct,
        wifi.wifi_auth_label,
        wifi.wifi_cipher_label,
        wifi.rx_mbps,
        wifi.tx_mbps,
        hist.last_rx_kbps,
        hist.last_tx_kbps,
        wifi.gateway_ip,
        wifi.gateway_rtt_ms,
        gw_min,
        gw_p95,
        wifi.gateway_jitter_ms,
        hist.bufferbloat_events,
        best_dns,
        sec.posture.hypersat_sat,
        sec.posture.passed_count,
        sec.posture.total_count,
        sec.masquerade_count,
        sec.persistence.added.len(),
        sec.persistence.entries.len(),
        sec.outbound_tcp.len(),
        sec.suspect_tcp_count,
        sec.canary.intact,
        hist.ticks_total,
        hist.total_pcore_boosts,
        hist.total_ecore_parks,
        hist.total_mem_prio_applied,
        hist.total_vram_yields,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_hw::HardwareProfile;
    use stackc::deep_neuro_math::SqrtRlsLinUcb;
    use crate::hyperwin_core::{plan_governor_tick, HyperWinConfig};

    #[test]
    fn hyperwin_render_stats_parses_nvidia_csv_and_display_stability() {
        let g = parse_nvidia_deep_csv(
            "NVIDIA GeForce RTX 4050 Laptop GPU, 210, 405, 1.90, [N/A], 0, 0, 45.28, 82, 6141, P8",
        );
        assert!(g.present);
        assert_eq!(g.gr_clock_mhz, 210);
        assert_eq!(g.mem_clock_mhz, 405);
        assert!((g.power_draw_w - 1.90).abs() < 0.01);
        assert_eq!(g.power_limit_w, 0.0);
        assert!((g.temp_c - 45.28).abs() < 0.01);
        assert_eq!(g.vram_used_mb, 82);
        assert_eq!(g.pstate, "P8");

        let (sub, cap, idx_sub) = compute_display_stability_index(60, 144, false, false, 0.85, 62.0, 40);
        assert!(sub);
        assert_eq!(cap, 58);

        let (sub_ok, cap_ok, idx_ok) = compute_display_stability_index(144, 144, true, true, 0.85, 62.0, 40);
        assert!(!sub_ok);
        assert_eq!(cap_ok, 141);
        assert!(idx_ok > idx_sub);

        assert_eq!(effective_display_fps_cap(30), 30);
        assert_eq!(effective_display_fps_cap(60), 57);
        assert_eq!(effective_display_fps_cap(144), 141);
        let (sub_4k30, cap_4k30, idx_4k30) =
            compute_display_stability_index_with_hdr(30, 60, true, true, 0.95, 62.0, 45, true);
        assert!(!sub_4k30);
        assert_eq!(cap_4k30, 30);
        assert!(idx_4k30 >= 90, "idx_4k30={}", idx_4k30);
    }

    #[test]
    fn hyperwin_stats_history_ring_and_full_stats_formatter() {
        let cfg = HyperWinConfig::default();
        let hw = HardwareProfile {
            logical_cpus: 12,
            cpu_brand: "12th Gen Intel(R) Core(TM) i5-12450H".into(),
            physical_cores: 8,
            p_core_threads: 8,
            e_core_threads: 4,
            p_core_mask: 0x0FF,
            simd_isa: "avx2".into(),
            gpu: stackc::deep_hw::GpuHardwareInfo::default(),
            on_ac_power: true,
            battery_pct: 100,
            cpu_busy_pct: 25.0,
            user_idle_secs: 0,
            ac_idle_boost: false,
            ram_used_pct: 50,
            ram_avail_mb: 8000,
            ram_total_mb: 16104,
            target_threads: 8,
            duty_cycle_pct: 90,
            priority_class: 0,
            paused_low_battery: false,
        };
        let mut rls = SqrtRlsLinUcb::<8>::new([0.2; 8], 0.0, 0.5, 0.96);
        let rep = plan_governor_tick(hw, Vec::new(), &cfg, &mut rls);
        let mut hist = StatsHistoryRing::new();
        let t0 = Instant::now();
        for i in 0..70u64 {
            let mut wf = WifiNetTelemetry::default();
            wf.gateway_rtt_ms = 2.0 + (i as f64) * 0.1;
            hist.push_sample_at(
                20.0 + (i as f32) * 0.2,
                55.0,
                30.0,
                &wf,
                &rep,
                i * 10240,
                i * 2048,
                t0 + std::time::Duration::from_secs(i),
            );
        }
        assert_eq!(hist.cpu_pct.len(), 60);
        let (min_r, p95_r) = hist.gw_rtt_min_p95();
        assert!(p95_r > min_r);
        let txt = format_hyperwin_full_stats(
            &rep,
            &DeepGpuTelemetry::default(),
            &DisplayRenderAudit::default(),
            &ThermalVramForecast::default(),
            &WifiNetTelemetry::default(),
            &[],
            &[],
            &StorageShaderAudit::default(),
            &SecurityShieldSnapshot::default(),
            &hist,
            "0 DLSS titles",
        );
        assert!(txt.contains("HYPERWIN GOVERNOR 3.3 FULL STATS"));
        assert!(txt.contains("Display/Render:"));
        assert!(txt.contains("Session Totals:"));
    }
}

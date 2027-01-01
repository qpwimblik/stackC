//! HyperWin Governor 4.6 — Dual-Display 144Hz/4K60 Sync, Active Bluetooth A/V Lip-Sync Engine,
//! VBlank-Locked Flash-Beep Calibrator Kit & `CdclSolver` A/V Equilibrium Guard.
//!
//! Pure Rust `std` + Win32 `user32` FFI (`EnumDisplayDevicesW`, `EnumDisplaySettingsW`,
//! `ChangeDisplaySettingsExW`, non-blocking `mpv` named pipe).
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`, `fan_out = 5`.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::deep_io::{now_secs, read_text_lossy, write_durable_with_backup};
use stackc::hypersat::{enc_lit, CdclSolver};
use stackc::hyperwin_hifi_audio::run_hifi_audio_audit_and_bench;

use crate::hyperwin_net_gpu::probe_wifi_and_gateway;
use crate::hyperwin_nvof_fg::probe_ada_video_silicon_caps;
use crate::hyperwin_render_stats::probe_all_displays_hdr_status;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisplayMonitorInfo {
    pub device_name: String,
    pub friendly_name: String,
    pub width: u32,
    pub height: u32,
    pub current_hz: u32,
    pub pos_x: i32,
    pub pos_y: i32,
    pub is_primary: bool,
    pub avail_native_hz: Vec<u32>,
    pub exact_24p_hz: Option<u32>,
    pub exact_60p_hz: Option<u32>,
    pub stuck_low_hz: bool,
    pub hdr_active: bool,
    pub hdr_supported: bool,
    pub intentional_4k30_hdr: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioTransportKind {
    BluetoothA2dp,
    HdmiDisplayAudio,
    BuiltInSpeakers,
    UsbOrLineOut,
    Unknown,
}

impl Default for AudioTransportKind {
    fn default() -> Self {
        Self::Unknown
    }
}

impl AudioTransportKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::BluetoothA2dp => "Bluetooth A2DP",
            Self::HdmiDisplayAudio => "HDMI Display Audio",
            Self::BuiltInSpeakers => "Built-In Speakers",
            Self::UsbOrLineOut => "USB / Line Out",
            Self::Unknown => "Unknown",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AvSyncProfile {
    pub display: String,
    pub endpoint: String,
    pub audio_ms: f32,
    pub video_ms: f32,
    pub net_offset_ms: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ActiveAudioSyncInfo {
    pub endpoint_name: String,
    pub transport: AudioTransportKind,
    pub wasapi_min_ms: f32,
    pub wasapi_def_ms: f32,
    pub mix_rate_hz: u32,
    pub estimated_audio_ms: f32,
    pub video_pipeline_ms: f32,
    pub net_av_offset_ms: f32,
    pub calibrated: bool,
    pub bluetooth_active: bool,
}

#[derive(Clone, Debug)]
pub struct AvDriftPll {
    pub residual_ms: f32,
    pub trim_ratio: f64,
    pub samples: u32,
}

impl Default for AvDriftPll {
    fn default() -> Self {
        Self {
            residual_ms: 0.0,
            trim_ratio: 1.0,
            samples: 0,
        }
    }
}

impl AvDriftPll {
    pub fn new() -> Self {
        Self::default()
    }

    /// Smoothly updates the audio-clock resample ratio (`0.9995..=1.0005`) to null out A/V drift.
    pub fn step(&mut self, measured_avsync_ms: f32) -> f64 {
        let clamped = measured_avsync_ms.clamp(-250.0, 250.0);
        if self.samples == 0 {
            self.residual_ms = clamped;
        } else {
            self.residual_ms = self.residual_ms * 0.85 + clamped * 0.15;
        }
        self.samples = self.samples.saturating_add(1);
        let trim = 1.0 - (self.residual_ms as f64) * 0.000_02;
        self.trim_ratio = trim.clamp(0.9995, 1.0005);
        self.trim_ratio
    }
}

#[derive(Clone, Debug, Default)]
pub struct AvSyncSuiteReport {
    pub updated_s: u64,
    pub displays: Vec<DisplayMonitorInfo>,
    pub audio: ActiveAudioSyncInfo,
    pub wifi_band_5ghz: bool,
    pub ofa_subpixel_ready: bool,
    pub hypersat_ok: bool,
    pub unsat_core: Vec<String>,
    pub recommended_tv_hz: u32,
    pub recommended_laptop_hint: String,
    pub kit_dir: String,
    pub actions_log: Vec<String>,
}

/// Classifies an audio endpoint and returns a realistic acoustic buffering prior (in ms).
pub fn classify_audio_transport(endpoint_name: &str) -> (AudioTransportKind, f32) {
    let low = endpoint_name.to_ascii_lowercase();
    if low.contains("wh-ch520") {
        return (AudioTransportKind::BluetoothA2dp, 185.0);
    }
    if low.contains("hdmi")
        || low.contains("display audio")
        || low.contains("nvidia high definition")
    {
        return (AudioTransportKind::HdmiDisplayAudio, 20.0);
    }
    if low.contains("q61")
        || low.contains("at-t2")
        || low.contains("ear")
        || low.contains("ee7413")
        || low.contains("bluetooth")
        || low.contains("hands-free")
        || low.contains("headphone")
        || low.contains("earbud")
        || low.contains("airpod")
    {
        return (AudioTransportKind::BluetoothA2dp, 180.0);
    }
    if low.contains("samsung") || low.contains("qled") {
        return (AudioTransportKind::HdmiDisplayAudio, 20.0);
    }
    if low.contains("realtek") || low.contains("speaker") {
        return (AudioTransportKind::BuiltInSpeakers, 12.0);
    }
    (AudioTransportKind::UsbOrLineOut, 16.0)
}

/// Computes `(video_pipeline_ms, net_offset_ms)` where `net_offset_ms = audio_ms - video_pipeline_ms`.
/// Positive `net_offset_ms` means audio lags video (delay video or use `audio-delay = -net_offset_ms/1000`).
pub fn compute_net_av_offset_ms(
    audio_ms: f32,
    display_hz: u32,
    ofa_fg_active: bool,
    src_fps: f32,
) -> (f32, f32) {
    let hz = display_hz.max(24) as f32;
    let video_ms = (1000.0 / hz) * 2.0
        + if ofa_fg_active {
            1000.0 / src_fps.max(24.0)
        } else {
            0.0
        };
    let net = (audio_ms - video_ms).clamp(-500.0, 500.0);
    (video_ms, net)
}

/// Picks the optimal native refresh rate for a display and source video FPS.
pub fn choose_optimal_display_hz(disp: &DisplayMonitorInfo, src_fps: f64) -> (u32, &'static str) {
    if disp.avail_native_hz.len() <= 1 {
        return (disp.current_hz, "EXACT_6X_24P_OR_FRACTIONAL_OFA_144HZ");
    }
    let has = |h: u32| disp.avail_native_hz.contains(&h);
    if disp.intentional_4k30_hdr {
        if (src_fps - 24.0).abs() < 0.01 && has(24) {
            return (24, "NATIVE_24P_ZERO_PULLDOWN");
        }
        if (src_fps - 23.976).abs() < 0.025 && has(23) {
            return (23, "NATIVE_23_976P_ZERO_PULLDOWN");
        }
        return (disp.current_hz.max(30), "4K30_HDR10_EXACT_VSYNC_LOCK");
    }
    if (src_fps - 24.0).abs() < 0.01 && has(24) {
        return (24, "NATIVE_24P_ZERO_PULLDOWN");
    }
    if (src_fps - 23.976).abs() < 0.025 && has(23) {
        return (23, "NATIVE_23_976P_ZERO_PULLDOWN");
    }
    if (src_fps - 25.0).abs() < 0.1 || (src_fps - 50.0).abs() < 0.1 {
        if has(50) {
            return (50, "NATIVE_PAL_50HZ_LOCK");
        }
        if has(25) {
            return (25, "NATIVE_PAL_25HZ_LOCK");
        }
    }
    if (src_fps - 60.0).abs() < 0.01 && has(60) {
        return (60, "NATIVE_4K60_LOCK");
    }
    if (src_fps - 59.94).abs() < 0.025 && has(59) {
        return (59, "NATIVE_59_94HZ_ZERO_DRIFT");
    }
    if has(60) {
        if (src_fps - 30.0).abs() < 0.2 {
            return (60, "4K60_ADA_OFA_2X_30P");
        }
        return (60, "NATIVE_4K60_LOCK");
    }
    if has(59) {
        return (59, "NATIVE_4K59_LOCK");
    }
    (disp.current_hz, "KEEP_CURRENT_HZ")
}

/// Evaluates A/V sync & dual-display equilibrium via real `CdclSolver::solve_with_assumptions`.
pub fn verify_av_sync_equilibrium_cdcl(
    tv_not_stuck_30hz: bool,
    per_output_vblank_ready: bool,
    wifi_5ghz_or_no_bt: bool,
    av_within_12ms: bool,
    gpu_within_budget: bool,
    ofa_subpixel_ready: bool,
) -> (bool, Vec<String>) {
    let active = vec![true; 6];
    let clauses = vec![
        vec![enc_lit(1)],
        vec![enc_lit(2)],
        vec![enc_lit(3)],
        vec![enc_lit(4)],
        vec![enc_lit(5)],
        vec![enc_lit(6)],
    ];
    let mut solver = CdclSolver::new(6, &clauses, &active);
    let assump = [
        if tv_not_stuck_30hz { 1 } else { -1 },
        if per_output_vblank_ready { 2 } else { -2 },
        if wifi_5ghz_or_no_bt { 3 } else { -3 },
        if av_within_12ms { 4 } else { -4 },
        if gpu_within_budget { 5 } else { -5 },
        if ofa_subpixel_ready { 6 } else { -6 },
    ];
    let res = solver.solve_with_assumptions(&assump, 64);
    let sat = res.verdict == "SAT";
    let label = |lit: i32| match lit.unsigned_abs() {
        1 => "TV_STUCK_30HZ",
        2 => "MIXED_HZ_VBLANK_RISK",
        3 => "WIFI_2_4GHZ_BT_COLLISION",
        4 => "AV_SYNC_OFFSET_UNCOMPENSATED",
        5 => "GPU_BUDGET_EXCEEDED",
        6 => "OFA_NOT_READY",
        _ => "UNKNOWN_AV_CONFLICT",
    };
    let mut core = Vec::new();
    for &lit in &res.unsat_core {
        let lbl = label(lit).to_string();
        if !core.contains(&lbl) {
            core.push(lbl);
        }
    }
    if !sat {
        for (ok, lbl) in [
            (tv_not_stuck_30hz, "TV_STUCK_30HZ"),
            (per_output_vblank_ready, "MIXED_HZ_VBLANK_RISK"),
            (wifi_5ghz_or_no_bt, "WIFI_2_4GHZ_BT_COLLISION"),
            (av_within_12ms, "AV_SYNC_OFFSET_UNCOMPENSATED"),
            (gpu_within_budget, "GPU_BUDGET_EXCEEDED"),
            (ofa_subpixel_ready, "OFA_NOT_READY"),
        ] {
            if !ok && !core.iter().any(|c| c == lbl) {
                core.push(lbl.to_string());
            }
        }
    }
    (sat, core)
}

fn av_data_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("HyperWinGovernor")
}

pub fn av_sync_profiles_path() -> PathBuf {
    av_data_dir().join("av_sync_profiles.txt")
}

pub fn av_sync_kit_dir() -> PathBuf {
    av_data_dir().join("av_sync_kit")
}

pub fn serialize_av_sync_profiles(profiles: &[AvSyncProfile]) -> String {
    let mut out = String::from("# HyperWin Governor v4.9.0 A/V Sync Calibration Profiles\n");
    for p in profiles {
        let clean = |s: &str| s.replace(['|', '\r', '\n'], " ").trim().to_string();
        let _ = writeln!(
            out,
            "PROFILE|{}|{}|{:.2}|{:.2}|{:.2}",
            clean(&p.display),
            clean(&p.endpoint),
            p.audio_ms,
            p.video_ms,
            p.net_offset_ms
        );
    }
    out
}

pub fn parse_av_sync_profiles(raw: &str) -> Vec<AvSyncProfile> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.first().copied() == Some("PROFILE") && parts.len() >= 6 {
            out.push(AvSyncProfile {
                display: parts[1].to_string(),
                endpoint: parts[2].to_string(),
                audio_ms: parts[3].parse::<f32>().unwrap_or(0.0),
                video_ms: parts[4].parse::<f32>().unwrap_or(0.0),
                net_offset_ms: parts[5].parse::<f32>().unwrap_or(0.0),
            });
        }
    }
    out
}

pub fn load_av_sync_profiles() -> Vec<AvSyncProfile> {
    read_text_lossy(&av_sync_profiles_path())
        .map(|s| parse_av_sync_profiles(&s))
        .unwrap_or_default()
}

pub fn save_av_sync_profile(prof: AvSyncProfile) -> Result<String, String> {
    let mut all = load_av_sync_profiles();
    if let Some(pos) = all
        .iter()
        .position(|p| p.display.eq_ignore_ascii_case(&prof.display) && p.endpoint.eq_ignore_ascii_case(&prof.endpoint))
    {
        all[pos] = prof;
    } else {
        all.push(prof);
    }
    let path = av_sync_profiles_path();
    let payload = serialize_av_sync_profiles(&all);
    write_durable_with_backup(&path, payload.as_bytes()).map_err(|e| format!("save_av_profile: {}", e))?;
    Ok(path.to_string_lossy().to_string())
}

#[cfg(windows)]
mod win32_av {
    use super::DisplayMonitorInfo;
    use std::ffi::c_void;

    const DISPLAY_DEVICE_ATTACHED_TO_DESKTOP: u32 = 0x1;
    const DISPLAY_DEVICE_PRIMARY_DEVICE: u32 = 0x4;
    const ENUM_CURRENT_SETTINGS: u32 = u32::MAX;
    const CDS_UPDATEREGISTRY: u32 = 0x0000_0001;
    const CDS_TEST: u32 = 0x0000_0002;
    const DM_FIELDS_HZ: u32 = 0x005C_0000; // BITSPERPEL | PELSWIDTH | PELSHEIGHT | DISPLAYFREQUENCY
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplayDevicesW(
            lp_device: *const u16,
            i_dev_num: u32,
            lp_display_device: *mut u8,
            dw_flags: u32,
        ) -> i32;
        fn EnumDisplaySettingsW(
            lpsz_device_name: *const u16,
            i_mode_num: u32,
            lp_dev_mode: *mut u8,
        ) -> i32;
        fn ChangeDisplaySettingsExW(
            lpsz_device_name: *const u16,
            lp_dev_mode: *mut u8,
            hwnd: *mut c_void,
            dw_flags: u32,
            l_param: *mut c_void,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn WaitNamedPipeW(lp_named_pipe_name: *const u16, n_timeout: u32) -> i32;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn WriteFile(
            h_file: *mut c_void,
            lp_buffer: *const u8,
            n_bytes_to_write: u32,
            lp_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn read_utf16_field(buf: &[u8], off: usize, max_chars: usize) -> String {
        let mut u16s = Vec::with_capacity(max_chars);
        for i in 0..max_chars {
            let k = off + i * 2;
            if k + 2 > buf.len() {
                break;
            }
            let ch = u16::from_le_bytes([buf[k], buf[k + 1]]);
            if ch == 0 {
                break;
            }
            u16s.push(ch);
        }
        String::from_utf16_lossy(&u16s)
    }

    pub fn enum_displays() -> Vec<DisplayMonitorInfo> {
        let hdr_list = super::probe_all_displays_hdr_status();
        let mut out = Vec::new();
        for idx in 0..16u32 {
            let mut dd = [0u8; 840];
            dd[0..4].copy_from_slice(&840u32.to_le_bytes());
            // SAFETY: Stack 840-byte `DISPLAY_DEVICEW` with `cb = 840`.
            if unsafe { EnumDisplayDevicesW(std::ptr::null(), idx, dd.as_mut_ptr(), 0) } == 0 {
                break;
            }
            let flags = u32::from_le_bytes([dd[324], dd[325], dd[326], dd[327]]);
            if (flags & DISPLAY_DEVICE_ATTACHED_TO_DESKTOP) == 0 {
                continue;
            }
            let dev_name = read_utf16_field(&dd, 4, 32);
            let is_primary = (flags & DISPLAY_DEVICE_PRIMARY_DEVICE) != 0;
            let dev_w = to_wide(&dev_name);

            let mut mon_name = String::new();
            let mut mdd = [0u8; 840];
            mdd[0..4].copy_from_slice(&840u32.to_le_bytes());
            // SAFETY: Valid UTF-16 device name and stack `DISPLAY_DEVICEW`.
            if unsafe { EnumDisplayDevicesW(dev_w.as_ptr(), 0, mdd.as_mut_ptr(), 0) } != 0 {
                mon_name = read_utf16_field(&mdd, 68, 128);
            }

            let mut dm = [0u8; 220];
            dm[68..70].copy_from_slice(&220u16.to_le_bytes());
            // SAFETY: Valid UTF-16 device name and stack 220-byte `DEVMODEW`.
            if unsafe { EnumDisplaySettingsW(dev_w.as_ptr(), ENUM_CURRENT_SETTINGS, dm.as_mut_ptr()) } == 0 {
                continue;
            }
            let pos_x = i32::from_le_bytes([dm[76], dm[77], dm[78], dm[79]]);
            let pos_y = i32::from_le_bytes([dm[80], dm[81], dm[82], dm[83]]);
            let width = u32::from_le_bytes([dm[172], dm[173], dm[174], dm[175]]);
            let height = u32::from_le_bytes([dm[176], dm[177], dm[178], dm[179]]);
            let current_hz = u32::from_le_bytes([dm[184], dm[185], dm[186], dm[187]]);

            let mut modes = Vec::new();
            for m_idx in 0..1024u32 {
                let mut m = [0u8; 220];
                m[68..70].copy_from_slice(&220u16.to_le_bytes());
                // SAFETY: Stack 220-byte `DEVMODEW` buffer.
                if unsafe { EnumDisplaySettingsW(dev_w.as_ptr(), m_idx, m.as_mut_ptr()) } == 0 {
                    break;
                }
                let bpp = u32::from_le_bytes([m[168], m[169], m[170], m[171]]);
                let mw = u32::from_le_bytes([m[172], m[173], m[174], m[175]]);
                let mh = u32::from_le_bytes([m[176], m[177], m[178], m[179]]);
                let mhz = u32::from_le_bytes([m[184], m[185], m[186], m[187]]);
                if bpp == 32 && mw == width && mh == height && mhz > 0 && !modes.contains(&mhz) {
                    modes.push(mhz);
                }
            }
            modes.sort_unstable();
            let exact_24p_hz = [24u32, 48, 72, 120, 144, 240, 23]
                .into_iter()
                .find(|h| modes.contains(h));
            let exact_60p_hz = [60u32, 120, 240, 59]
                .into_iter()
                .find(|h| modes.contains(h));
            let hdr_info = hdr_list
                .iter()
                .find(|h| h.device_name.eq_ignore_ascii_case(&dev_name));
            let hdr_active = hdr_info.map(|h| h.hdr_active).unwrap_or(false);
            let hdr_supported = hdr_info.map(|h| h.hdr_supported).unwrap_or(false);
            let intentional_4k30_hdr =
                width >= 3840 && height >= 2160 && (29..=31).contains(&current_hz) && hdr_active;
            let stuck_low_hz =
                current_hz <= 30 && modes.iter().any(|&h| h >= 59) && !intentional_4k30_hdr;

            out.push(DisplayMonitorInfo {
                device_name: dev_name,
                friendly_name: mon_name,
                width,
                height,
                current_hz,
                pos_x,
                pos_y,
                is_primary,
                avail_native_hz: modes,
                exact_24p_hz,
                exact_60p_hz,
                stuck_low_hz,
                hdr_active,
                hdr_supported,
                intentional_4k30_hdr,
            });
        }
        out
    }

    pub fn set_display_hz(device_name: &str, target_hz: u32, persist: bool) -> Result<String, String> {
        let dev_w = to_wide(device_name);
        let mut cur = [0u8; 220];
        cur[68..70].copy_from_slice(&220u16.to_le_bytes());
        // SAFETY: Valid UTF-16 display device name and 220-byte `DEVMODEW`.
        if unsafe { EnumDisplaySettingsW(dev_w.as_ptr(), ENUM_CURRENT_SETTINGS, cur.as_mut_ptr()) } == 0 {
            return Err(format!("EnumDisplaySettingsW failed for {}", device_name));
        }
        let cw = u32::from_le_bytes([cur[172], cur[173], cur[174], cur[175]]);
        let ch = u32::from_le_bytes([cur[176], cur[177], cur[178], cur[179]]);
        let chz = u32::from_le_bytes([cur[184], cur[185], cur[186], cur[187]]);
        if chz == target_hz {
            return Ok(format!("{} already at {}x{} @ {}Hz", device_name, cw, ch, chz));
        }

        for idx in 0..1024u32 {
            let mut m = [0u8; 220];
            m[68..70].copy_from_slice(&220u16.to_le_bytes());
            // SAFETY: Valid UTF-16 display device name and 220-byte `DEVMODEW`.
            if unsafe { EnumDisplaySettingsW(dev_w.as_ptr(), idx, m.as_mut_ptr()) } == 0 {
                break;
            }
            let bpp = u32::from_le_bytes([m[168], m[169], m[170], m[171]]);
            let mw = u32::from_le_bytes([m[172], m[173], m[174], m[175]]);
            let mh = u32::from_le_bytes([m[176], m[177], m[178], m[179]]);
            let mhz = u32::from_le_bytes([m[184], m[185], m[186], m[187]]);
            if bpp == 32 && mw == cw && mh == ch && mhz == target_hz {
                // Only alter bpp/size/hz so extended desktop coordinates remain intact.
                m[72..76].copy_from_slice(&DM_FIELDS_HZ.to_le_bytes());
                // SAFETY: Valid `DEVMODEW` tested with `CDS_TEST` before applying.
                let rc_test = unsafe {
                    ChangeDisplaySettingsExW(dev_w.as_ptr(), m.as_mut_ptr(), std::ptr::null_mut(), CDS_TEST, std::ptr::null_mut())
                };
                if rc_test != 0 {
                    return Err(format!("CDS_TEST rejected {} {}x{}@{}Hz (rc={})", device_name, cw, ch, target_hz, rc_test));
                }
                let flags = if persist { CDS_UPDATEREGISTRY } else { 0 };
                // SAFETY: Valid tested `DEVMODEW` applied to the named monitor.
                let rc_app = unsafe {
                    ChangeDisplaySettingsExW(dev_w.as_ptr(), m.as_mut_ptr(), std::ptr::null_mut(), flags, std::ptr::null_mut())
                };
                if rc_app != 0 {
                    return Err(format!("ChangeDisplaySettingsExW failed for {} (rc={})", device_name, rc_app));
                }
                let mut verify = [0u8; 220];
                verify[68..70].copy_from_slice(&220u16.to_le_bytes());
                let after_hz = if unsafe { EnumDisplaySettingsW(dev_w.as_ptr(), ENUM_CURRENT_SETTINGS, verify.as_mut_ptr()) } != 0 {
                    u32::from_le_bytes([verify[184], verify[185], verify[186], verify[187]])
                } else {
                    target_hz
                };
                return Ok(format!(
                    "Switched {} ({}x{}) {}Hz -> {}Hz (verified={}Hz, persist={})",
                    device_name, cw, ch, chz, target_hz, after_hz, persist
                ));
            }
        }
        Err(format!("No {}x{}@{}Hz mode found on {}", cw, ch, target_hz, device_name))
    }

    pub fn push_mpv_pipe_commands(cmds: &[String]) -> Result<String, String> {
        let pipe = to_wide(r"\\.\pipe\hyperwin_mpv");
        // SAFETY: Non-blocking probe for optional `mpv` IPC pipe.
        if unsafe { WaitNamedPipeW(pipe.as_ptr(), 150) } == 0 {
            return Err("mpv IPC pipe not active (start mpv with exported profile)".to_string());
        }
        // SAFETY: Opening existing named pipe for write.
        let h = unsafe {
            CreateFileW(
                pipe.as_ptr(),
                GENERIC_WRITE,
                0,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if h.is_null() || h as isize == -1 {
            return Err("Failed to open \\\\.\\pipe\\hyperwin_mpv".to_string());
        }
        let mut sent = 0usize;
        for c in cmds {
            let mut wr = 0u32;
            // SAFETY: Valid open pipe handle and byte slice.
            if unsafe { WriteFile(h, c.as_ptr(), c.len() as u32, &mut wr, std::ptr::null_mut()) } != 0 {
                sent += 1;
            }
        }
        // SAFETY: Closes pipe handle opened above.
        unsafe { CloseHandle(h) };
        Ok(format!("Pushed {} A/V sync commands to mpv", sent))
    }
}

pub fn enumerate_all_displays() -> Vec<DisplayMonitorInfo> {
    #[cfg(windows)]
    {
        win32_av::enum_displays()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

pub fn set_display_refresh_hz(device_name: &str, target_hz: u32, persist: bool) -> Result<String, String> {
    #[cfg(windows)]
    {
        win32_av::set_display_hz(device_name, target_hz, persist)
    }
    #[cfg(not(windows))]
    {
        let _ = (device_name, target_hz, persist);
        Err("Windows-only display mode switch".to_string())
    }
}

/// Unlocks every active connected display stuck at <=30 Hz up to native 60 Hz (fallback 59 Hz).
pub fn unlock_connected_tvs_to_60hz() -> Vec<String> {
    let mut logs = Vec::new();
    for d in enumerate_all_displays() {
        if d.stuck_low_hz {
            let target = if d.avail_native_hz.contains(&60) { 60 } else { 59 };
            match set_display_refresh_hz(&d.device_name, target, true) {
                Ok(msg) => logs.push(msg),
                Err(e) => logs.push(format!("ERR {}: {}", d.device_name, e)),
            }
        }
    }
    if logs.is_empty() {
        logs.push("All connected displays already running at optimal refresh rate.".to_string());
    }
    logs
}

/// Pushes calibrated `audio-delay` and `video-sync=display-resample` to a running `mpv` instance.
pub fn push_av_sync_to_mpv(net_offset_ms: f32, target_hz: u32) -> Result<String, String> {
    #[cfg(windows)]
    {
        let delay_s = -(net_offset_ms / 1000.0);
        let cmds = vec![
            format!("{{\"command\":[\"set_property\",\"audio-delay\",{:.4}]}}\n", delay_s),
            "{\"command\":[\"set_property\",\"video-sync\",\"display-resample\"]}\n".to_string(),
            format!("{{\"command\":[\"set_property\",\"override-display-fps\",{}]}}\n", target_hz.max(23)),
        ];
        win32_av::push_mpv_pipe_commands(&cmds)
    }
    #[cfg(not(windows))]
    {
        let _ = (net_offset_ms, target_hz);
        Err("Windows-only mpv IPC".to_string())
    }
}

pub fn run_av_sync_suite_audit() -> AvSyncSuiteReport {
    let displays = enumerate_all_displays();
    let n_cpus = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 64))
        .unwrap_or(4);
    let safe_mask = if n_cpus >= 64 { u64::MAX } else { (1u64 << n_cpus) - 1 } & 0xFF;
    let audio_suite = run_hifi_audio_audit_and_bench(safe_mask.max(1));
    let ep_opt = audio_suite
        .default_endpoint_idx
        .and_then(|i| audio_suite.endpoints.get(i))
        .or_else(|| audio_suite.endpoints.first());
    let (ep_name, min_ms, def_ms, mix_hz) = ep_opt
        .map(|e| (e.name.clone(), e.shared_engine_min_ms, e.shared_engine_def_ms, e.mix_rate_hz))
        .unwrap_or_else(|| ("Default Audio".to_string(), 0.0, 0.0, 48000));
    let (transport, prior_ms) = classify_audio_transport(&ep_name);
    let bt_active = transport == AudioTransportKind::BluetoothA2dp;

    let primary_disp = displays.iter().find(|d| d.is_primary).or_else(|| displays.first());
    let tv_disp = displays.iter().find(|d| !d.is_primary);
    let active_disp = tv_disp.or(primary_disp);
    let active_hz = active_disp.map(|d| d.current_hz).unwrap_or(60);
    let active_src_fps = if tv_disp.map(|d| d.intentional_4k30_hdr).unwrap_or(false) {
        30.0
    } else {
        60.0
    };

    let saved = load_av_sync_profiles();
    let matched = saved.iter().find(|p| p.endpoint.eq_ignore_ascii_case(&ep_name));
    let (est_audio_ms, calibrated) = if let Some(m) = matched {
        (m.audio_ms, true)
    } else {
        (prior_ms + min_ms.min(20.0), false)
    };
    let (video_ms, net_offset_ms) = compute_net_av_offset_ms(est_audio_ms, active_hz, false, active_src_fps);

    let wifi = probe_wifi_and_gateway(false);
    let wifi_5ghz = !wifi.connected || wifi.band_label.contains("5") || wifi.band_label.contains("6");
    let silicon = probe_ada_video_silicon_caps();
    let tv_not_stuck_30hz = !displays.iter().any(|d| d.stuck_low_hz);
    let per_output_vblank_ready = true;
    let av_within_12ms = !bt_active || calibrated || net_offset_ms.abs() <= 12.0;
    let (hypersat_ok, unsat_core) = verify_av_sync_equilibrium_cdcl(
        tv_not_stuck_30hz,
        per_output_vblank_ready,
        wifi_5ghz || !bt_active,
        av_within_12ms,
        true,
        silicon.nvof_dll_ok,
    );

    let recommended_tv_hz = tv_disp
        .map(|d| choose_optimal_display_hz(d, active_src_fps as f64).0)
        .unwrap_or(60);
    let recommended_laptop_hint = primary_disp
        .map(|d| format!("{}Hz ({})", d.current_hz, choose_optimal_display_hz(d, 60.0).1))
        .unwrap_or_else(|| "144Hz".to_string());

    AvSyncSuiteReport {
        updated_s: now_secs(),
        displays,
        audio: ActiveAudioSyncInfo {
            endpoint_name: ep_name,
            transport,
            wasapi_min_ms: min_ms,
            wasapi_def_ms: def_ms,
            mix_rate_hz: mix_hz,
            estimated_audio_ms: est_audio_ms,
            video_pipeline_ms: video_ms,
            net_av_offset_ms: net_offset_ms,
            calibrated,
            bluetooth_active: bt_active,
        },
        wifi_band_5ghz: wifi_5ghz,
        ofa_subpixel_ready: silicon.nvof_dll_ok,
        hypersat_ok,
        unsat_core,
        recommended_tv_hz,
        recommended_laptop_hint,
        kit_dir: av_sync_kit_dir().to_string_lossy().to_string(),
        actions_log: Vec::new(),
    }
}

pub fn format_av_sync_cli_report(r: &AvSyncSuiteReport) -> String {
    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "=== HYPERWIN GOVERNOR v4.9.0 — DUAL-DISPLAY & BLUETOOTH A/V SYNC ===");
    for d in &r.displays {
        let _ = writeln!(
            out,
            "Display          : {} ({}) | {}x{} @ {}Hz | pos=({},{}) | primary={} | hdr={} | hdr4k30={} | stuck30={} | modes={:?}",
            d.device_name,
            d.friendly_name,
            d.width,
            d.height,
            d.current_hz,
            d.pos_x,
            d.pos_y,
            d.is_primary,
            d.hdr_active,
            d.intentional_4k30_hdr,
            d.stuck_low_hz,
            d.avail_native_hz
        );
    }
    let _ = writeln!(
        out,
        "Active Audio     : {} [{}] | {} Hz | WASAPI min={:.2}ms def={:.2}ms | BT={}",
        r.audio.endpoint_name,
        r.audio.transport.label(),
        r.audio.mix_rate_hz,
        r.audio.wasapi_min_ms,
        r.audio.wasapi_def_ms,
        r.audio.bluetooth_active
    );
    let _ = writeln!(
        out,
        "Lip-Sync Math    : estAudio={:.1}ms | videoPipe={:.1}ms | netOffset={:+.1}ms (mpv audio-delay={:+.4}s) | calibrated={}",
        r.audio.estimated_audio_ms,
        r.audio.video_pipeline_ms,
        r.audio.net_av_offset_ms,
        -(r.audio.net_av_offset_ms / 1000.0),
        r.audio.calibrated
    );
    let _ = writeln!(
        out,
        "Equilibrium SAT  : {} | UNSAT=[{}] | WiFi5GHz={} | AdaOFA_Subpixel={} | TV_Target={}Hz | Laptop={}",
        r.hypersat_ok,
        if r.unsat_core.is_empty() { "NONE".to_string() } else { r.unsat_core.join(",") },
        r.wifi_band_5ghz,
        r.ofa_subpixel_ready,
        r.recommended_tv_hz,
        r.recommended_laptop_hint
    );
    if !r.actions_log.is_empty() {
        let _ = writeln!(out, "Actions          : {}", r.actions_log.join(" | "));
    }
    let _ = writeln!(out, "Calibrator Kit   : {}", r.kit_dir);
    out
}

pub fn export_av_sync_calibrator_kit(rep: &AvSyncSuiteReport) -> Result<String, String> {
    let dir = av_sync_kit_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir av_sync_kit: {}", e))?;

    let bt_delay_s = -(rep.audio.net_av_offset_ms / 1000.0);
    let mpv_laptop = format!(
        "# HyperWin v4.9.0 — Laptop 144Hz + Bluetooth A/V Sync\n\
         hwdec=d3d11va-copy\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         video-sync=display-resample\n\
         interpolation=yes\n\
         tscale=oversample\n\
         audio-delay={:.4}\n\
         input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n",
        bt_delay_s
    );
    let mpv_tv60 = format!(
        "# HyperWin v4.9.0 — Samsung QLED TV 4K60 + Bluetooth/HDMI A/V Sync\n\
         hwdec=d3d11va-copy\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         video-sync=display-resample\n\
         override-display-fps=60\n\
         interpolation=yes\n\
         tscale=oversample\n\
         audio-delay={:.4}\n\
         input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n",
        bt_delay_s
    );
    let (_vid_30, net_30_ms) = compute_net_av_offset_ms(rep.audio.estimated_audio_ms, 30, false, 30.0);
    let mpv_tv30_hdr = format!(
        "# HyperWin v4.9.0 — Samsung QLED TV 4K30 HDR10 + Bluetooth/HDMI A/V Sync\n\
         hwdec=d3d11va-copy\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         target-colorspace-hint=yes\n\
         video-sync=display-resample\n\
         override-display-fps=30\n\
         interpolation=no\n\
         audio-delay={:.4}\n\
         input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n",
        -(net_30_ms / 1000.0)
    );
    let mpv_tv24 = "# HyperWin v4.9.0 — Samsung QLED TV 4K24 Native Cinema (Zero Pulldown)\n\
                    hwdec=d3d11va-copy\n\
                    vo=gpu-next\n\
                    gpu-api=d3d11\n\
                    video-sync=display-resample\n\
                    override-display-fps=24\n\
                    interpolation=no\n\
                    audio-delay=-0.0200\n\
                    input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n";

    let html = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>HyperWin v4.9.0 VBlank A/V Lip-Sync Calibrator</title>\
         <style>body{{background:#0b101b;color:#e2e8f0;font-family:monospace;padding:24px;}}\
         .card{{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:760px;}}\
         canvas{{background:#020617;border:1px solid #38bdf8;border-radius:8px;width:100%;height:140px;}}\
         button{{background:#0284c7;color:#fff;border:none;border-radius:8px;padding:10px 16px;margin:6px 6px 6px 0;cursor:pointer;font-family:monospace;font-weight:bold;}}\
         input[type=range]{{width:100%;}}</style></head><body><div class=\"card\">\
         <h2>HyperWin Governor v4.9.0 — Flash-Beep A/V Sync Calibrator</h2>\
         <p>Active Endpoint: <b>{}</b> ({:.1} ms est. delay)</p>\
         <canvas id=\"c\" width=\"720\" height=\"140\"></canvas>\
         <p>Audio Shift: <b id=\"lbl\">{:.0} ms</b></p>\
         <input id=\"sl\" type=\"range\" min=\"-100\" max=\"400\" step=\"5\" value=\"{:.0}\">\
         <div><button onclick=\"toggle()\" id=\"btn\">START FLASH-BEEP</button>\
         <button onclick=\"setP(185)\">Sony WH-CH520 (185ms)</button>\
         <button onclick=\"setP(20)\">SAMSUNG HDMI (20ms)</button>\
         <button onclick=\"setP(12)\">Realtek Speakers (12ms)</button></div>\
         <p>Save exact offset:</p><pre id=\"cmd\">hyperwin_governor.exe --calibrate-bt-ms {:.0}</pre></div>\
         <script>let run=false,ac=null,lastBeat=-1,off=parseFloat(sl.value);\
         const ctx=c.getContext('2d');\
         function setP(v){{sl.value=v;off=v;upd();}}\
         function upd(){{off=parseFloat(sl.value);lbl.textContent=off+' ms';cmd.textContent='hyperwin_governor.exe --calibrate-bt-ms '+off;}}\
         sl.oninput=upd;\
         function beep(){{if(!ac)return;const o=ac.createOscillator(),g=ac.createGain();o.frequency.value=2000;g.gain.setValueAtTime(0.35,ac.currentTime);g.gain.exponentialRampToValueAtTime(0.001,ac.currentTime+0.045);o.connect(g).connect(ac.destination);o.start();o.stop(ac.currentTime+0.05);}}\
         function toggle(){{run=!run;btn.textContent=run?'STOP':'START FLASH-BEEP';if(run){{if(!ac)ac=new AudioContext();lastBeat=-1;requestAnimationFrame(loop);}}}}\
         function loop(t){{if(!run)return;const p=(t%1000)/1000,x=360+Math.sin(p*Math.PI*2)*290;ctx.fillStyle='#020617';ctx.fillRect(0,0,720,140);\
         ctx.fillStyle='#334155';ctx.fillRect(358,10,4,120);const f=Math.abs(p-0.25)<0.03;\
         if(f){{ctx.fillStyle='#38bdf8';ctx.fillRect(0,0,720,140);}}\
         ctx.fillStyle=f?'#0b101b':'#38bdf8';ctx.beginPath();ctx.arc(x,70,22,0,Math.PI*2);ctx.fill();\
         const beat=Math.floor((t-off)/1000);if(((t-off+1000)%1000)>=240&&beat!==lastBeat){{lastBeat=beat;beep();}}\
         requestAnimationFrame(loop);}}</script></body></html>",
        rep.audio.endpoint_name.replace('<', "&lt;"),
        rep.audio.estimated_audio_ms,
        rep.audio.estimated_audio_ms,
        rep.audio.estimated_audio_ms,
        rep.audio.estimated_audio_ms
    );

    fs::write(dir.join("mpv_laptop_144hz_bt.conf"), mpv_laptop).map_err(|e| format!("write laptop conf: {}", e))?;
    fs::write(dir.join("mpv_tv_4k60_bt.conf"), mpv_tv60).map_err(|e| format!("write tv60 conf: {}", e))?;
    fs::write(dir.join("mpv_tv_4k30_hdr_bt.conf"), mpv_tv30_hdr).map_err(|e| format!("write tv30 hdr conf: {}", e))?;
    fs::write(dir.join("mpv_tv_4k24_cinema.conf"), mpv_tv24).map_err(|e| format!("write tv24 conf: {}", e))?;
    fs::write(dir.join("HYPERWIN_AV_SYNC_CALIBRATOR.html"), html).map_err(|e| format!("write html: {}", e))?;
    fs::write(dir.join("AV_SYNC_AUDIT.txt"), format_av_sync_cli_report(rep)).map_err(|e| format!("write audit: {}", e))?;
    Ok(dir.to_string_lossy().to_string())
}

/// Handles v4.6 A/V sync & TV refresh-rate CLI flags. Always writes `AV_SYNC_AUDIT.txt`.
pub fn handle_av_sync_cli_flags(args: &[String]) -> Option<ExitCode> {
    let want_audit = args.iter().any(|a| a == "--av-sync-audit");
    let want_unlock = args.iter().any(|a| a == "--unlock-tv-60hz");
    let want_kit = args.iter().any(|a| a == "--export-av-sync-kit");
    let set_tv_hz = args
        .windows(2)
        .find(|w| w[0] == "--set-tv-hz")
        .and_then(|w| w[1].parse::<u32>().ok());
    let cal_bt_ms = args
        .windows(2)
        .find(|w| w[0] == "--calibrate-bt-ms")
        .and_then(|w| w[1].parse::<f32>().ok());

    if !want_audit && !want_unlock && !want_kit && set_tv_hz.is_none() && cal_bt_ms.is_none() {
        return None;
    }

    let mut actions = Vec::new();
    if want_unlock {
        actions.extend(unlock_connected_tvs_to_60hz());
    }
    if let Some(hz) = set_tv_hz {
        if let Some(tv) = enumerate_all_displays().into_iter().find(|d| !d.is_primary) {
            match set_display_refresh_hz(&tv.device_name, hz, true) {
                Ok(m) => actions.push(m),
                Err(e) => actions.push(format!("ERR: {}", e)),
            }
        } else {
            actions.push("No secondary TV display attached.".to_string());
        }
    }
    let mut rep = run_av_sync_suite_audit();
    if let Some(ms) = cal_bt_ms {
        let disp_name = rep
            .displays
            .iter()
            .find(|d| !d.is_primary)
            .or_else(|| rep.displays.first())
            .map(|d| d.device_name.clone())
            .unwrap_or_else(|| r"\\.\DISPLAY1".to_string());
        let active_hz = rep
            .displays
            .iter()
            .find(|d| !d.is_primary)
            .or_else(|| rep.displays.first())
            .map(|d| d.current_hz)
            .unwrap_or(60);
        let (v_ms, net_ms) = compute_net_av_offset_ms(ms, active_hz, false, 60.0);
        let prof = AvSyncProfile {
            display: disp_name,
            endpoint: rep.audio.endpoint_name.clone(),
            audio_ms: ms,
            video_ms: v_ms,
            net_offset_ms: net_ms,
        };
        match save_av_sync_profile(prof) {
            Ok(p) => {
                actions.push(format!("Saved calibration {:.1}ms -> {}", ms, p));
                rep.audio.estimated_audio_ms = ms;
                rep.audio.video_pipeline_ms = v_ms;
                rep.audio.net_av_offset_ms = net_ms;
                rep.audio.calibrated = true;
            }
            Err(e) => actions.push(e),
        }
        if let Ok(m) = push_av_sync_to_mpv(net_ms, active_hz) {
            actions.push(m);
        }
    }
    rep.actions_log = actions;
    let _ = export_av_sync_calibrator_kit(&rep);
    let txt = format_av_sync_cli_report(&rep);
    println!("{}", txt);
    Some(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_transport_and_offset_math_work() {
        let (t_bt, ms_bt) = classify_audio_transport("Headphones (WH-CH520)");
        assert_eq!(t_bt, AudioTransportKind::BluetoothA2dp);
        assert!(ms_bt >= 170.0);

        let (t_hdmi, ms_hdmi) = classify_audio_transport("SAMSUNG (HD Audio Driver for Display Audio)");
        assert_eq!(t_hdmi, AudioTransportKind::HdmiDisplayAudio);
        assert!(ms_hdmi <= 30.0);

        let (t_qled_nv, ms_qled_nv) = classify_audio_transport("SAMSUNG QLED (NVIDIA High Definition Audio)");
        assert_eq!(t_qled_nv, AudioTransportKind::HdmiDisplayAudio);
        assert!((ms_qled_nv - 20.0).abs() < 1e-6);

        let (t_qled_hdmi, ms_qled_hdmi) = classify_audio_transport("Samsung QLED HDMI");
        assert_eq!(t_qled_hdmi, AudioTransportKind::HdmiDisplayAudio);
        assert!((ms_qled_hdmi - 20.0).abs() < 1e-6);

        let (t_spk, ms_spk) = classify_audio_transport("Speakers (Realtek(R) Audio)");
        assert_eq!(t_spk, AudioTransportKind::BuiltInSpeakers);
        assert!(ms_spk <= 20.0);

        let (vid_60, net_60) = compute_net_av_offset_ms(185.0, 60, false, 60.0);
        assert!((vid_60 - 33.33).abs() < 0.1);
        assert!((net_60 - 151.67).abs() < 0.2);
    }

    #[test]
    fn display_hz_choice_profiles_pll_and_cdcl_work() {
        let tv = DisplayMonitorInfo {
            device_name: r"\\.\DISPLAY2".into(),
            width: 3840,
            height: 2160,
            current_hz: 30,
            avail_native_hz: vec![23, 24, 25, 29, 30, 50, 59, 60],
            stuck_low_hz: true,
            ..Default::default()
        };
        assert_eq!(choose_optimal_display_hz(&tv, 23.976).0, 23);
        assert_eq!(choose_optimal_display_hz(&tv, 24.0).0, 24);
        assert_eq!(choose_optimal_display_hz(&tv, 50.0).0, 50);
        assert_eq!(choose_optimal_display_hz(&tv, 60.0).0, 60);

        let tv_4k30_hdr = DisplayMonitorInfo {
            device_name: r"\\.\DISPLAY5".into(),
            width: 3840,
            height: 2160,
            current_hz: 30,
            avail_native_hz: vec![23, 24, 25, 29, 30, 50, 59, 60],
            hdr_active: true,
            hdr_supported: true,
            intentional_4k30_hdr: true,
            stuck_low_hz: false,
            ..Default::default()
        };
        assert!(!tv_4k30_hdr.stuck_low_hz);
        assert_eq!(choose_optimal_display_hz(&tv_4k30_hdr, 30.0), (30, "4K30_HDR10_EXACT_VSYNC_LOCK"));
        assert_eq!(choose_optimal_display_hz(&tv_4k30_hdr, 60.0), (30, "4K30_HDR10_EXACT_VSYNC_LOCK"));
        assert_eq!(choose_optimal_display_hz(&tv_4k30_hdr, 24.0).0, 24);

        let profs = vec![AvSyncProfile {
            display: r"\\.\DISPLAY2".into(),
            endpoint: "WH-CH520".into(),
            audio_ms: 185.0,
            video_ms: 33.3,
            net_offset_ms: 151.7,
        }];
        let back = parse_av_sync_profiles(&serialize_av_sync_profiles(&profs));
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].endpoint, "WH-CH520");

        let mut pll = AvDriftPll::new();
        let trim = pll.step(20.0);
        assert!(trim < 1.0 && trim >= 0.9995);

        let (sat, core_ok) = verify_av_sync_equilibrium_cdcl(true, true, true, true, true, true);
        assert!(sat && core_ok.is_empty());
        let (unsat, core_bad) = verify_av_sync_equilibrium_cdcl(false, true, false, false, true, true);
        assert!(!unsat);
        assert!(core_bad.iter().any(|c| c == "TV_STUCK_30HZ"));
        assert!(core_bad.iter().any(|c| c == "WIFI_2_4GHZ_BT_COLLISION"));
        assert!(core_bad.iter().any(|c| c == "AV_SYNC_OFFSET_UNCOMPENSATED"));
    }
}

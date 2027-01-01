//! HyperWin 60 Hz Ultra-Efficient Screen Recorder for *Black Myth: Wukong*.
//!
//! Stages 1-4:
//! - Stage 1: Microsoft Screen Recorder (`GameDVR` / Xbox Game Bar) 60 Hz Registry Optimizer,
//!   stale `0x82323401` topology error cleanup & E-core helper isolation.
//! - Stage 2: Non-blocking Optimus-safe DXGI/GDI capture + single-pass CUDA PTX `BGRA -> P010/NV12`
//!   with anti-banding dither + `160x90` `BalTrit64` duplicate-upload skip & scene-cut `FORCEIDR`.
//! - Stage 3: Ada Lovelace 8th-Gen NVENC (`AV1 10-bit` / `HEVC 10-bit` / `NV12` VRAM-guarded fallback)
//!   Preset P4/P5 Low-Latency, IPPP, 3-slot CUDA ring (`<= 42 MB` total VRAM) + Dual-Pole ROI QP-delta.
//! - Stage 4: E-core-pinned WASAPI Loopback 48 kHz stereo game audio + QPC 60.000 Hz lock +
//!   `Ctrl+Alt+R` hotkey + hidden zero-reencode MP4 faststart muxer.
//!
//! Pure Rust `std` + Win32 COM/Registry/Toolhelp FFI. Zero external crates, zero `.unwrap()`/`.expect()`
//! outside `#[cfg(test)]`, `fan_out = 8`, `cycles = 0`.

use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use crate::hyper_conv_media::discover_media_tools;
use crate::hyper_conv_nvenc_direct::{NvEncCodec, NvEncDirectConfig, NvEncDirectSession};
use crate::hyper_conv_nvenc_roi::hc_e4_build_qp_delta_map;
use crate::hyperwin_live_fg::LiveDesktopCapture;
use crate::hyperwin_nvenc_master::probe_ada_nvenc_silicon;
use crate::hyperwin_rec_ptx::{
    baltrit64_hamming, compute_thumb_baltrit64, RecCudaConvertSession, REC_THUMB_BYTES,
};
use crate::hyperwin_aaa_render::solve_hybrid_core_coloring;
use crate::hyperwin_tsr_session::boost_and_pin_wukong_auto;

pub const OPT_GAMEDVR_FPS_MODE: u32 = 1; // 60 FPS
pub const OPT_GAMEDVR_BITRATE_MODE: u32 = 1; // High/Custom bitrate
pub const OPT_GAMEDVR_CUSTOM_BITRATE_BPS: u32 = 20_000_000; // 20 Mbps crisp 1080p60 H.264
pub const OPT_GAMEDVR_RES_MODE: u32 = 0; // Native 1:1
pub const OPT_GAMEDVR_AUDIO_BITRATE_BPS: u32 = 192_000;
pub const OPT_GAMEDVR_MAX_LEN_S: u32 = 14_400; // 4 hours
pub const REC_VRAM_10BIT_FLOOR_MB: u64 = 650;

#[derive(Clone, Debug, Default)]
pub struct MsRecorderAudit {
    pub app_capture_enabled: Option<u32>,
    pub audio_capture_enabled: Option<u32>,
    pub historical_capture_enabled: Option<u32>,
    pub fps_mode: Option<u32>,
    pub bitrate_mode: Option<u32>,
    pub custom_bitrate_bps: Option<u32>,
    pub resolution_mode: Option<u32>,
    pub audio_bitrate_bps: Option<u32>,
    pub echo_cancel: Option<u32>,
    pub cursor_capture: Option<u32>,
    pub max_record_len_s: Option<u32>,
    pub error_history_count: usize,
    pub game_config_dvr_enabled: Option<u32>,
    pub pinned_helpers_count: usize,
    pub optimal_60hz_ready: bool,
}

#[derive(Clone, Debug, Default)]
pub struct MsRecorderOptReport {
    pub applied_ok: usize,
    pub applied_total: usize,
    pub errors_cleared: usize,
    pub e_core_mask: u64,
    pub pinned_helpers: usize,
    pub audit_after: MsRecorderAudit,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct WukongRec60HzConfig {
    pub codec: NvEncCodec,
    pub is_10bit: bool,
    pub cq: u8,
    pub fps: u32,
    pub explicit_fps: bool,
    pub enable_roi_qp: bool,
    pub record_audio: bool,
    pub duration_secs: Option<u64>,
    pub out_dir: PathBuf,
    pub mux_mp4: bool,
}

impl Default for WukongRec60HzConfig {
    fn default() -> Self {
        let caps = probe_ada_nvenc_silicon();
        let codec = if caps.av1_10bit_p010_ok {
            NvEncCodec::Av1
        } else {
            NvEncCodec::Hevc
        };
        let out_dir = default_capture_dir();
        Self {
            codec,
            is_10bit: true,
            cq: 20,
            fps: 60,
            explicit_fps: false,
            enable_roi_qp: true,
            record_audio: true,
            duration_secs: None,
            out_dir,
            mux_mp4: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct WukongRec60HzReport {
    pub output_path: String,
    pub muxed_mp4: bool,
    pub codec: String,
    pub is_10bit: bool,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub frames_encoded: u64,
    pub frames_captured_fresh: u64,
    pub skipped_dup_uploads: u64,
    pub idr_cuts_forced: u64,
    pub audio_frames_written: u64,
    pub audio_sample_rate: u32,
    pub audio_note: String,
    pub capture_backend: String,
    pub zero_copy_capture: bool,
    pub vram_total_mb: f32,
    pub avg_convert_ms: f32,
    pub avg_encode_ms: f32,
    pub duration_s: f32,
    pub output_bytes: u64,
    pub bitrate_mbps: f32,
    pub e_core_mask: u64,
    pub wukong_pinned_pid: Option<u32>,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct RecBenchCodecRow {
    pub codec: String,
    pub is_10bit: bool,
    pub vram_conv_mb: f32,
    pub vram_nvenc_mb: f32,
    pub vram_total_mb: f32,
    pub avg_convert_ms: f32,
    pub avg_encode_ms: f32,
    pub total_ms: f32,
    pub within_60hz_budget: bool,
    pub qp_delta_active: bool,
    pub est_bitrate_mbps: f32,
    pub output_bytes: u64,
    pub error: String,
}

#[derive(Clone, Debug, Default)]
pub struct WukongRecBenchReport {
    pub width: u32,
    pub height: u32,
    pub rows: Vec<RecBenchCodecRow>,
    pub note: String,
}

pub fn default_capture_dir() -> PathBuf {
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        PathBuf::from(profile).join("Videos").join("HyperWin_Captures")
    } else {
        std::env::temp_dir().join("HyperWin_Captures")
    }
}

#[inline]
pub fn evaluate_ms_recorder_ready(a: &MsRecorderAudit) -> bool {
    a.app_capture_enabled == Some(1)
        && a.audio_capture_enabled == Some(1)
        && a.historical_capture_enabled == Some(0)
        && a.fps_mode == Some(OPT_GAMEDVR_FPS_MODE)
        && a.bitrate_mode == Some(OPT_GAMEDVR_BITRATE_MODE)
        && a.resolution_mode == Some(OPT_GAMEDVR_RES_MODE)
        && a.game_config_dvr_enabled == Some(1)
}

pub fn format_ms_recorder_audit(a: &MsRecorderAudit) -> String {
    format!(
        "ready={}|app={:?}|audio={:?}|hist={:?}|fps_mode={:?}|br_mode={:?}|custom_bps={:?}|res_mode={:?}|aud_bps={:?}|echo={:?}|cursor={:?}|max_s={:?}|stale_errs={}|gcs_dvr={:?}|pinned_helpers={}",
        a.optimal_60hz_ready,
        a.app_capture_enabled,
        a.audio_capture_enabled,
        a.historical_capture_enabled,
        a.fps_mode,
        a.bitrate_mode,
        a.custom_bitrate_bps,
        a.resolution_mode,
        a.audio_bitrate_bps,
        a.echo_cancel,
        a.cursor_capture,
        a.max_record_len_s,
        a.error_history_count,
        a.game_config_dvr_enabled,
        a.pinned_helpers_count
    )
}

pub fn format_rec_60hz_report(r: &WukongRec60HzReport) -> String {
    format!(
        "WUKONG_REC60|ok={}|out={}|mux_mp4={}|codec={}|10b={}|{}x{}@{}|frames={}|fresh={}|dup_skip={}|idr_cuts={}|aud_frames={}|aud_hz={}|cap={}|zc={}|vram_mb={:.2}|conv_ms={:.2}|enc_ms={:.2}|dur_s={:.2}|bytes={}|mbps={:.2}|e_mask=0x{:x}|wpid={:?}|note={}",
        r.frames_encoded > 0 && r.output_bytes > 0,
        r.output_path,
        r.muxed_mp4,
        r.codec,
        r.is_10bit,
        r.width,
        r.height,
        r.fps,
        r.frames_encoded,
        r.frames_captured_fresh,
        r.skipped_dup_uploads,
        r.idr_cuts_forced,
        r.audio_frames_written,
        r.audio_sample_rate,
        r.capture_backend,
        r.zero_copy_capture,
        r.vram_total_mb,
        r.avg_convert_ms,
        r.avg_encode_ms,
        r.duration_s,
        r.output_bytes,
        r.bitrate_mbps,
        r.e_core_mask,
        r.wukong_pinned_pid,
        r.note
    )
}

pub fn format_rec_bench_report(r: &WukongRecBenchReport) -> String {
    let mut out = format!("WUKONG_REC60_BENCH|{}x{}|note={}", r.width, r.height, r.note);
    for row in &r.rows {
        out.push_str(&format!(
            "\nWUKONG_REC60_ROW|codec={}|10b={}|vram_conv_mb={:.2}|vram_enc_mb={:.2}|vram_tot_mb={:.2}|conv_ms={:.2}|enc_ms={:.2}|tot_ms={:.2}|lock60={}|qp_roi={}|est_mbps={:.2}|bytes={}|err={}",
            row.codec,
            row.is_10bit,
            row.vram_conv_mb,
            row.vram_nvenc_mb,
            row.vram_total_mb,
            row.avg_convert_ms,
            row.avg_encode_ms,
            row.total_ms,
            row.within_60hz_budget,
            row.qp_delta_active,
            row.est_bitrate_mbps,
            row.output_bytes,
            if row.error.is_empty() { "none" } else { &row.error }
        ));
    }
    out
}

fn find_ffmpeg_exe() -> Option<PathBuf> {
    if let Ok(tools) = discover_media_tools() {
        if tools.ffmpeg.is_file() {
            return Some(tools.ffmpeg);
        }
    }
    for cand in [
        r"C:\Program Files\Shotcut\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn timestamp_tag() -> String {
    let s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{}", s)
}

fn write_wav_header(w: &mut BufWriter<File>, sample_rate: u32, channels: u16, data_bytes: u32) -> Result<(), String> {
    let byte_rate = sample_rate.saturating_mul(channels as u32).saturating_mul(2);
    let block_align = channels.saturating_mul(2);
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&data_bytes.saturating_add(36).to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    w.write_all(&h).map_err(|e| format!("write wav hdr: {}", e))
}

#[cfg(windows)]
mod win_rec {
    use super::*;
    use std::ptr;

    type HKEY = *mut c_void;
    const HKEY_CURRENT_USER: HKEY = (-2147483647isize) as HKEY;
    const KEY_READ: u32 = 0x20019;
    const KEY_WRITE: u32 = 0x20006;
    const KEY_ALL_ACCESS_RW: u32 = KEY_READ | KEY_WRITE;
    const REG_DWORD: u32 = 4;
    const ERROR_SUCCESS: i32 = 0;

    const SUB_GAMEDVR: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\GameDVR";
    const SUB_GAMEDVR_DEBUG: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\GameDVR\Debug";
    const SUB_GAMECONFIG: &str = r"System\GameConfigStore";

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    const THREAD_PRIORITY_NORMAL: i32 = 0;
    const MOD_ALT: u32 = 0x0001;
    const MOD_CONTROL: u32 = 0x0002;
    const WM_HOTKEY: u32 = 0x0312;
    const PM_REMOVE: u32 = 0x0001;
    const HOTKEY_REC_ID: i32 = 9002;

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
    struct Msg {
        hwnd: isize,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(h: isize, name: *const u8) -> *const c_void;
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h: *mut c_void, mask: usize) -> usize;
        fn SetThreadPriority(h: isize, prio: i32) -> i32;
        fn QueryPerformanceCounter(cnt: *mut i64) -> i32;
        fn QueryPerformanceFrequency(freq: *mut i64) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(h: HKEY, sub: *const u16, opt: u32, sam: u32, out: *mut HKEY) -> i32;
        fn RegCreateKeyExW(
            h: HKEY, sub: *const u16, res: u32, cls: *const u16, opt: u32,
            sam: u32, sa: *mut c_void, out: *mut HKEY, disp: *mut u32,
        ) -> i32;
        fn RegQueryValueExW(
            h: HKEY, name: *const u16, res: *mut u32, ty: *mut u32, data: *mut u8, len: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            h: HKEY, name: *const u16, res: u32, ty: u32, data: *const u8, len: u32,
        ) -> i32;
        fn RegDeleteValueW(h: HKEY, name: *const u16) -> i32;
        fn RegEnumValueW(
            h: HKEY, idx: u32, name: *mut u16, name_len: *mut u32, res: *mut u32,
            ty: *mut u32, data: *mut u8, data_len: *mut u32,
        ) -> i32;
        fn RegCloseKey(h: HKEY) -> i32;
    }

    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(u: u32) -> u32;
        fn timeEndPeriod(u: u32) -> u32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterHotKey(hwnd: isize, id: i32, fs_mod: u32, vk: u32) -> i32;
        fn UnregisterHotKey(hwnd: isize, id: i32) -> i32;
        fn PeekMessageW(msg: *mut Msg, hwnd: isize, min: u32, max: u32, rem: u32) -> i32;
    }

    fn to_w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn k32_sym<T: Copy>(name: &[u8]) -> Option<T> {
        let h = GetModuleHandleW(ptr::null());
        let _ = h;
        let k32 = to_w("kernel32.dll");
        let hk = GetModuleHandleW(k32.as_ptr());
        if hk.is_null() {
            return None;
        }
        let p = GetProcAddress(hk as isize, name.as_ptr());
        if p.is_null() || std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
            return None;
        }
        // SAFETY: `p` is non-null from `GetProcAddress` on live `kernel32.dll` and `T` is pointer-sized.
        Some(std::mem::transmute_copy(&p))
    }

    unsafe fn ole32_sym<T: Copy>(_dll: &str, name: &[u8]) -> Option<T> {
        let h = stackc::deep_hw::load_system_dll_a(b"ole32.dll\0");
        if h == 0 {
            return None;
        }
        let p = GetProcAddress(h, name.as_ptr());
        if p.is_null() || std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
            return None;
        }
        // SAFETY: `p` is non-null from `GetProcAddress` on cached system `ole32.dll` and `T` is pointer-sized.
        Some(std::mem::transmute_copy(&p))
    }

    pub struct Timer1MsGuard;
    impl Timer1MsGuard {
        pub fn enter() -> Self {
            // SAFETY: Balanced with `timeEndPeriod(1)` in `Drop`.
            unsafe { let _ = timeBeginPeriod(1); }
            Self
        }
    }
    impl Drop for Timer1MsGuard {
        fn drop(&mut self) {
            // SAFETY: Matches `timeBeginPeriod(1)` in `enter`.
            unsafe { let _ = timeEndPeriod(1); }
        }
    }

    pub struct RecHotkeyGuard(bool);
    impl RecHotkeyGuard {
        pub fn register_ctrl_alt_r() -> Self {
            // SAFETY: Thread-local hotkey registration for `Ctrl+Alt+R`.
            let ok = unsafe { RegisterHotKey(0, HOTKEY_REC_ID, MOD_CONTROL | MOD_ALT, b'R' as u32) != 0 };
            Self(ok)
        }
        pub fn active(&self) -> bool { self.0 }
        pub fn poll_stop(&self) -> bool {
            if !self.0 {
                return false;
            }
            let mut msg = Msg { hwnd: 0, message: 0, w_param: 0, l_param: 0, time: 0, pt_x: 0, pt_y: 0 };
            // SAFETY: Non-blocking `PeekMessageW` on calling thread message queue.
            while unsafe { PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
                if msg.message == WM_HOTKEY && (msg.w_param as i32) == HOTKEY_REC_ID {
                    return true;
                }
            }
            false
        }
    }
    impl Drop for RecHotkeyGuard {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: Unregisters the hotkey registered in `register_ctrl_alt_r`.
                unsafe { let _ = UnregisterHotKey(0, HOTKEY_REC_ID); }
            }
        }
    }

    pub fn pin_current_thread_ecore(e_mask: u64) {
        if e_mask == 0 {
            return;
        }
        // SAFETY: Isolates recorder loop onto E-cores (`0xF00`) while keeping NORMAL priority to prevent Windows 11 timer coalescing.
        unsafe {
            let th = GetCurrentThread();
            let _ = SetThreadAffinityMask(th as *mut c_void, e_mask as usize);
            let _ = SetThreadPriority(th, THREAD_PRIORITY_NORMAL);
        }
    }

    pub fn qpc_now() -> i64 {
        let mut v = 0i64;
        // SAFETY: Writes valid stack `i64`.
        unsafe { let _ = QueryPerformanceCounter(&mut v); }
        v
    }

    pub fn qpc_freq() -> i64 {
        let mut v = 1i64;
        // SAFETY: Writes valid stack `i64`.
        unsafe { let _ = QueryPerformanceFrequency(&mut v); }
        v.max(1)
    }

    fn read_hkcu_dword(sub: &str, name: &str) -> Option<u32> {
        let sw = to_w(sub);
        let nw = to_w(name);
        let mut hk: HKEY = ptr::null_mut();
        // SAFETY: Read-only HKCU registry query with bounded 4-byte stack buffer.
        unsafe {
            if RegOpenKeyExW(HKEY_CURRENT_USER, sw.as_ptr(), 0, KEY_READ, &mut hk) != ERROR_SUCCESS || hk.is_null() {
                return None;
            }
            let mut val = 0u32;
            let mut len = 4u32;
            let mut ty = 0u32;
            let rc = RegQueryValueExW(hk, nw.as_ptr(), ptr::null_mut(), &mut ty, (&mut val as *mut u32).cast(), &mut len);
            let _ = RegCloseKey(hk);
            if rc == ERROR_SUCCESS && ty == REG_DWORD && len == 4 { Some(val) } else { None }
        }
    }

    fn write_hkcu_dword(sub: &str, name: &str, val: u32) -> bool {
        let sw = to_w(sub);
        let nw = to_w(name);
        let mut hk: HKEY = ptr::null_mut();
        let mut disp = 0u32;
        // SAFETY: Creates/opens HKCU subkey and writes a 4-byte REG_DWORD value.
        unsafe {
            if RegCreateKeyExW(HKEY_CURRENT_USER, sw.as_ptr(), 0, ptr::null(), 0, KEY_WRITE, ptr::null_mut(), &mut hk, &mut disp) != ERROR_SUCCESS || hk.is_null() {
                return false;
            }
            let rc = RegSetValueExW(hk, nw.as_ptr(), 0, REG_DWORD, (&val as *const u32).cast(), 4);
            let _ = RegCloseKey(hk);
            rc == ERROR_SUCCESS
        }
    }

    fn count_error_history_entries() -> usize {
        let sw = to_w(SUB_GAMEDVR_DEBUG);
        let mut hk: HKEY = ptr::null_mut();
        let mut count = 0usize;
        // SAFETY: Enumerates value names under HKCU\...\GameDVR\Debug cleanly.
        unsafe {
            if RegOpenKeyExW(HKEY_CURRENT_USER, sw.as_ptr(), 0, KEY_READ, &mut hk) != ERROR_SUCCESS || hk.is_null() {
                return 0;
            }
            let mut name_buf = [0u16; 128];
            for idx in 0..64u32 {
                let mut nlen = name_buf.len() as u32;
                let rc = RegEnumValueW(hk, idx, name_buf.as_mut_ptr(), &mut nlen, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                if rc != ERROR_SUCCESS { break; }
                let nm = String::from_utf16_lossy(&name_buf[..nlen as usize]);
                if nm.starts_with("ErrorHistory") {
                    count += 1;
                }
            }
            let _ = RegCloseKey(hk);
        }
        count
    }

    fn clear_error_history_entries() -> usize {
        let sw = to_w(SUB_GAMEDVR_DEBUG);
        let mut hk: HKEY = ptr::null_mut();
        let mut names = Vec::new();
        // SAFETY: Reads value names then deletes stale ErrorHistory entries under HKCU\...\GameDVR\Debug.
        unsafe {
            if RegOpenKeyExW(HKEY_CURRENT_USER, sw.as_ptr(), 0, KEY_ALL_ACCESS_RW, &mut hk) != ERROR_SUCCESS || hk.is_null() {
                return 0;
            }
            let mut name_buf = [0u16; 128];
            for idx in 0..64u32 {
                let mut nlen = name_buf.len() as u32;
                let rc = RegEnumValueW(hk, idx, name_buf.as_mut_ptr(), &mut nlen, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                if rc != ERROR_SUCCESS { break; }
                let nm = String::from_utf16_lossy(&name_buf[..nlen as usize]);
                if nm.starts_with("ErrorHistory") {
                    names.push(nm);
                }
            }
            let mut cleared = 0usize;
            for nm in names {
                let nw = to_w(&nm);
                if RegDeleteValueW(hk, nw.as_ptr()) == ERROR_SUCCESS {
                    cleared += 1;
                }
            }
            let _ = RegCloseKey(hk);
            cleared
        }
    }

    fn pin_running_ms_recorder_helpers(e_mask: u64) -> usize {
        if e_mask == 0 {
            return 0;
        }
        type FnSnap = unsafe extern "system" fn(u32, u32) -> *mut c_void;
        type FnFirst = unsafe extern "system" fn(*mut c_void, *mut ProcessEntry32W) -> i32;
        type FnNext = unsafe extern "system" fn(*mut c_void, *mut ProcessEntry32W) -> i32;
        type FnOpen = unsafe extern "system" fn(u32, i32, u32) -> *mut c_void;
        type FnAff = unsafe extern "system" fn(*mut c_void, usize) -> i32;
        type FnPrio = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        type FnClose = unsafe extern "system" fn(*mut c_void) -> i32;

        // SAFETY: Dynamic kernel32 Toolhelp enumeration avoiding clashing extern declarations.
        unsafe {
            let (Some(f_snap), Some(f_first), Some(f_next), Some(f_open), Some(f_aff), Some(f_prio), Some(f_close)) = (
                k32_sym::<FnSnap>(b"CreateToolhelp32Snapshot\0"),
                k32_sym::<FnFirst>(b"Process32FirstW\0"),
                k32_sym::<FnNext>(b"Process32NextW\0"),
                k32_sym::<FnOpen>(b"OpenProcess\0"),
                k32_sym::<FnAff>(b"SetProcessAffinityMask\0"),
                k32_sym::<FnPrio>(b"SetPriorityClass\0"),
                k32_sym::<FnClose>(b"CloseHandle\0"),
            ) else {
                return 0;
            };
            let snap = f_snap(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || (snap as isize) == -1 {
                return 0;
            }
            let mut pe: ProcessEntry32W = std::mem::zeroed();
            pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            let mut pinned = 0usize;
            if f_first(snap, &mut pe) != 0 {
                loop {
                    let len = pe.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(pe.sz_exe_file.len());
                    let nm = String::from_utf16_lossy(&pe.sz_exe_file[..len]).to_ascii_lowercase();
                    if nm == "gamebarftserver.exe" || nm == "gamebar.exe" || nm == "bcastdvr.exe" {
                        let hp = f_open(PROCESS_SET_INFORMATION, 0, pe.th32_process_id);
                        if !hp.is_null() && (hp as isize) != -1 {
                            if f_aff(hp, e_mask as usize) != 0 {
                                pinned += 1;
                            }
                            let _ = f_prio(hp, BELOW_NORMAL_PRIORITY_CLASS);
                            let _ = f_close(hp);
                        }
                    }
                    if f_next(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            let _ = f_close(snap);
            pinned
        }
    }

    pub fn audit_ms_recorder_win() -> MsRecorderAudit {
        let mut a = MsRecorderAudit {
            app_capture_enabled: read_hkcu_dword(SUB_GAMEDVR, "AppCaptureEnabled"),
            audio_capture_enabled: read_hkcu_dword(SUB_GAMEDVR, "AudioCaptureEnabled"),
            historical_capture_enabled: read_hkcu_dword(SUB_GAMEDVR, "HistoricalCaptureEnabled"),
            fps_mode: read_hkcu_dword(SUB_GAMEDVR, "VideoEncodingFrameRateMode"),
            bitrate_mode: read_hkcu_dword(SUB_GAMEDVR, "VideoEncodingBitrateMode"),
            custom_bitrate_bps: read_hkcu_dword(SUB_GAMEDVR, "CustomVideoEncodingBitrate"),
            resolution_mode: read_hkcu_dword(SUB_GAMEDVR, "VideoEncodingResolutionMode"),
            audio_bitrate_bps: read_hkcu_dword(SUB_GAMEDVR, "AudioEncodingBitrate"),
            echo_cancel: read_hkcu_dword(SUB_GAMEDVR, "EchoCancellationEnabled"),
            cursor_capture: read_hkcu_dword(SUB_GAMEDVR, "CursorCaptureEnabled"),
            max_record_len_s: read_hkcu_dword(SUB_GAMEDVR, "MaxRecordLength"),
            error_history_count: count_error_history_entries(),
            game_config_dvr_enabled: read_hkcu_dword(SUB_GAMECONFIG, "GameDVR_Enabled"),
            pinned_helpers_count: 0,
            optimal_60hz_ready: false,
        };
        a.optimal_60hz_ready = evaluate_ms_recorder_ready(&a);
        a
    }

    pub fn optimize_ms_recorder_win() -> MsRecorderOptReport {
        let keys: [(&str, &str, u32); 14] = [
            (SUB_GAMEDVR, "AppCaptureEnabled", 1),
            (SUB_GAMEDVR, "AudioCaptureEnabled", 1),
            (SUB_GAMEDVR, "HistoricalCaptureEnabled", 0),
            (SUB_GAMEDVR, "HistoricalCaptureOnBatteryAllowed", 0),
            (SUB_GAMEDVR, "HistoricalCaptureOnWirelessDisplayAllowed", 0),
            (SUB_GAMEDVR, "VideoEncodingFrameRateMode", OPT_GAMEDVR_FPS_MODE),
            (SUB_GAMEDVR, "VideoEncodingBitrateMode", OPT_GAMEDVR_BITRATE_MODE),
            (SUB_GAMEDVR, "CustomVideoEncodingBitrate", OPT_GAMEDVR_CUSTOM_BITRATE_BPS),
            (SUB_GAMEDVR, "VideoEncodingResolutionMode", OPT_GAMEDVR_RES_MODE),
            (SUB_GAMEDVR, "AudioEncodingBitrate", OPT_GAMEDVR_AUDIO_BITRATE_BPS),
            (SUB_GAMEDVR, "EchoCancellationEnabled", 0),
            (SUB_GAMEDVR, "CursorCaptureEnabled", 0),
            (SUB_GAMEDVR, "MaxRecordLength", OPT_GAMEDVR_MAX_LEN_S),
            (SUB_GAMECONFIG, "GameDVR_Enabled", 1),
        ];
        let mut applied_ok = 0usize;
        for &(sub, nm, val) in &keys {
            if write_hkcu_dword(sub, nm, val) {
                applied_ok += 1;
            }
        }
        let errors_cleared = clear_error_history_entries();
        let cores = solve_hybrid_core_coloring();
        let pinned_helpers = pin_running_ms_recorder_helpers(cores.e_core_mask);
        let mut audit_after = audit_ms_recorder_win();
        audit_after.pinned_helpers_count = pinned_helpers;
        let note = if audit_after.optimal_60hz_ready {
            "GameDVR 60Hz active (replay=OFF, 20Mbps, E-core isolated, stale errors cleared)".to_string()
        } else {
            format!("partial write {}/{}", applied_ok, keys.len())
        };
        MsRecorderOptReport {
            applied_ok,
            applied_total: keys.len(),
            errors_cleared,
            e_core_mask: cores.e_core_mask,
            pinned_helpers,
            audit_after,
            note,
        }
    }

    // Minimal pure-Rust COM WASAPI Loopback capture -> 16-bit PCM WAV.
    const CLSID_MMDEVICE_ENUMERATOR: [u8; 16] = [
        0x95, 0x03, 0xDE, 0xBC, 0x2F, 0xE5, 0x7C, 0x46, 0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E,
    ];
    const IID_IMMDEVICE_ENUMERATOR: [u8; 16] = [
        0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6,
    ];
    const IID_IAUDIO_CLIENT: [u8; 16] = [
        0x4C, 0xAD, 0xB9, 0x1C, 0xFA, 0xDB, 0x32, 0x4C, 0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2,
    ];
    // IID_IAudioCaptureClient: {C8ADBD64-E71E-48a0-A4DE-185C395CD317}
    const IID_IAUDIO_CAPTURE_CLIENT: [u8; 16] = [
        0x64, 0xBD, 0xAD, 0xC8, 0x1E, 0xE7, 0xA0, 0x48, 0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17,
    ];
    const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;

    #[repr(C)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[inline]
    unsafe fn vtbl_fn<T: Copy>(obj: *mut c_void, slot: usize) -> T {
        let vt = *(obj as *const *const *const c_void);
        let fp = *vt.add(slot);
        // SAFETY: `obj` is a live COM interface pointer and `slot` matches its documented vtable index.
        std::mem::transmute_copy(&fp)
    }

    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
            let rel: FnRel = vtbl_fn(obj, 2);
            let _ = rel(obj);
        }
    }

    pub fn run_wasapi_loopback_thread(
        wav_path: PathBuf,
        e_mask: u64,
        stop: Arc<AtomicBool>,
        frames_out: Arc<AtomicU64>,
        sample_rate_out: Arc<AtomicU64>,
    ) -> Result<(), String> {
        pin_current_thread_ecore(e_mask);
        type FnCoInit = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        type FnCoUninit = unsafe extern "system" fn();
        type FnCoCreate = unsafe extern "system" fn(*const [u8; 16], *mut c_void, u32, *const [u8; 16], *mut *mut c_void) -> i32;
        type FnCoTaskFree = unsafe extern "system" fn(*mut c_void);
        type FnGetDefEp = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
        type FnActivate = unsafe extern "system" fn(*mut c_void, *const [u8; 16], u32, *mut c_void, *mut *mut c_void) -> i32;
        type FnGetMixFmt = unsafe extern "system" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32;
        type FnInit = unsafe extern "system" fn(*mut c_void, u32, u32, i64, i64, *const WaveFormatEx, *const c_void) -> i32;
        type FnGetSvc = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
        type FnStart = unsafe extern "system" fn(*mut c_void) -> i32;
        type FnStop = unsafe extern "system" fn(*mut c_void) -> i32;
        type FnNextPkt = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
        type FnGetBuf = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32, *mut u64, *mut u64) -> i32;
        type FnRelBuf = unsafe extern "system" fn(*mut c_void, u32) -> i32;

        // SAFETY: Standard Windows WASAPI shared-mode loopback capture lifecycle with balanced COM teardown.
        unsafe {
            let co_init = ole32_sym::<FnCoInit>("ole32.dll", b"CoInitializeEx\0").ok_or("missing CoInitializeEx")?;
            let co_uninit = ole32_sym::<FnCoUninit>("ole32.dll", b"CoUninitialize\0").ok_or("missing CoUninitialize")?;
            let co_create = ole32_sym::<FnCoCreate>("ole32.dll", b"CoCreateInstance\0").ok_or("missing CoCreateInstance")?;
            let co_free = ole32_sym::<FnCoTaskFree>("ole32.dll", b"CoTaskMemFree\0").ok_or("missing CoTaskMemFree")?;

            let hr_co = co_init(ptr::null_mut(), 0); // COINIT_MULTITHREADED
            let did_init = hr_co == 0 || hr_co == 1;
            let mut enumer: *mut c_void = ptr::null_mut();
            let mut dev: *mut c_void = ptr::null_mut();
            let mut ac: *mut c_void = ptr::null_mut();
            let mut cap: *mut c_void = ptr::null_mut();
            let mut fmt_ptr: *mut WaveFormatEx = ptr::null_mut();

            let res: Result<(), String> = (|| {
                if co_create(&CLSID_MMDEVICE_ENUMERATOR, ptr::null_mut(), 0x17, &IID_IMMDEVICE_ENUMERATOR, &mut enumer) != 0 || enumer.is_null() {
                    return Err("MMDeviceEnumerator failed".to_string());
                }
                let f_def: FnGetDefEp = vtbl_fn(enumer, 4);
                if f_def(enumer, 0, 0, &mut dev) != 0 || dev.is_null() {
                    return Err("no default render audio endpoint".to_string());
                }
                let f_act: FnActivate = vtbl_fn(dev, 3);
                if f_act(dev, &IID_IAUDIO_CLIENT, 0x17, ptr::null_mut(), &mut ac) != 0 || ac.is_null() {
                    return Err("IAudioClient activate failed".to_string());
                }
                let f_mix: FnGetMixFmt = vtbl_fn(ac, 8);
                if f_mix(ac, &mut fmt_ptr) != 0 || fmt_ptr.is_null() {
                    return Err("GetMixFormat failed".to_string());
                }
                let wf = &*fmt_ptr;
                let sr = wf.n_samples_per_sec.max(8000);
                let ch = wf.n_channels.max(1) as usize;
                let bps = wf.w_bits_per_sample;
                let is_float = if wf.w_format_tag == 3 {
                    true
                } else if wf.w_format_tag == 0xFFFE && wf.cb_size >= 22 {
                    // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = {00000003-0000-0010-8000-00aa00389b71}
                    const IEEE_FLOAT_SUBTYPE: [u8; 16] = [
                        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
                        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
                    ];
                    let sub_bytes = std::slice::from_raw_parts((fmt_ptr as *const u8).add(24), 16);
                    sub_bytes == IEEE_FLOAT_SUBTYPE
                } else {
                    false
                };
                let out_ch: u16 = 2;
                sample_rate_out.store(sr as u64, Ordering::Relaxed);

                let f_init: FnInit = vtbl_fn(ac, 3);
                if f_init(ac, 0, AUDCLNT_STREAMFLAGS_LOOPBACK, 500_000, 0, fmt_ptr, ptr::null()) != 0 {
                    return Err("IAudioClient::Initialize loopback failed".to_string());
                }
                let f_svc: FnGetSvc = vtbl_fn(ac, 14);
                if f_svc(ac, &IID_IAUDIO_CAPTURE_CLIENT, &mut cap) != 0 || cap.is_null() {
                    return Err("GetService IAudioCaptureClient failed".to_string());
                }
                let file = File::create(&wav_path).map_err(|e| format!("create wav: {}", e))?;
                let mut writer = BufWriter::with_capacity(512 * 1024, file);
                write_wav_header(&mut writer, sr, out_ch, 0)?;

                let f_start: FnStart = vtbl_fn(ac, 10);
                let f_stop: FnStop = vtbl_fn(ac, 11);
                let f_next: FnNextPkt = vtbl_fn(cap, 5);
                let f_get: FnGetBuf = vtbl_fn(cap, 3);
                let f_rel: FnRelBuf = vtbl_fn(cap, 4);
                if f_start(ac) != 0 {
                    return Err("IAudioClient::Start failed".to_string());
                }

                let mut total_bytes: u64 = 0;
                let mut total_frames: u64 = 0;
                let mut pcm_buf: Vec<u8> = Vec::with_capacity(16384);
                while !stop.load(Ordering::Relaxed) {
                    let mut pkt_frames = 0u32;
                    while f_next(cap, &mut pkt_frames) == 0 && pkt_frames > 0 {
                        let mut data: *mut u8 = ptr::null_mut();
                        let mut nf = 0u32;
                        let mut flags = 0u32;
                        let mut dp = 0u64;
                        let mut qp = 0u64;
                        if f_get(cap, &mut data, &mut nf, &mut flags, &mut dp, &mut qp) != 0 {
                            break;
                        }
                        pcm_buf.clear();
                        let n = nf as usize;
                        pcm_buf.reserve(n * 4);
                        if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data.is_null() {
                            pcm_buf.resize(n * 4, 0);
                        } else if is_float && bps == 32 {
                            let byte_len = n * ch * 4;
                            // SAFETY: `GetBuffer` returned non-null `data` valid for `nf` frames of `ch * 4` bytes until `ReleaseBuffer`.
                            let raw = std::slice::from_raw_parts(data, byte_len);
                            for fi in 0..n {
                                let base = fi * ch * 4;
                                let l = f32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
                                let r = if ch >= 2 {
                                    f32::from_le_bytes([raw[base + 4], raw[base + 5], raw[base + 6], raw[base + 7]])
                                } else { l };
                                let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                                let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                                pcm_buf.extend_from_slice(&li.to_le_bytes());
                                pcm_buf.extend_from_slice(&ri.to_le_bytes());
                            }
                        } else if bps == 16 {
                            let byte_len = n * ch * 2;
                            // SAFETY: `GetBuffer` returned non-null `data` valid for `nf` frames of `ch * 2` bytes until `ReleaseBuffer`.
                            let raw = std::slice::from_raw_parts(data, byte_len);
                            for fi in 0..n {
                                let base = fi * ch * 2;
                                pcm_buf.extend_from_slice(&raw[base..base + 2]);
                                if ch >= 2 {
                                    pcm_buf.extend_from_slice(&raw[base + 2..base + 4]);
                                } else {
                                    pcm_buf.extend_from_slice(&raw[base..base + 2]);
                                }
                            }
                        } else {
                            pcm_buf.resize(n * 4, 0);
                        }
                        let _ = f_rel(cap, nf);
                        if writer.write_all(&pcm_buf).is_ok() {
                            total_bytes = total_bytes.saturating_add(pcm_buf.len() as u64);
                            total_frames = total_frames.saturating_add(n as u64);
                        }
                        pkt_frames = 0;
                    }
                    thread::sleep(Duration::from_millis(8));
                }
                let _ = f_stop(ac);
                let _ = writer.flush();
                let f = writer.get_mut();
                if f.seek(SeekFrom::Start(0)).is_ok() {
                    let _ = write_wav_header(&mut writer, sr, out_ch, total_bytes.min(u32::MAX as u64) as u32);
                }
                let _ = writer.flush();
                frames_out.store(total_frames, Ordering::Relaxed);
                Ok(())
            })();

            if !fmt_ptr.is_null() { co_free(fmt_ptr.cast()); }
            com_release(cap);
            com_release(ac);
            com_release(dev);
            com_release(enumer);
            if did_init { co_uninit(); }
            res
        }
    }
}

pub fn audit_ms_screen_recorder_60hz() -> MsRecorderAudit {
    #[cfg(windows)]
    { win_rec::audit_ms_recorder_win() }
    #[cfg(not(windows))]
    { MsRecorderAudit::default() }
}

pub fn optimize_ms_screen_recorder_60hz() -> MsRecorderOptReport {
    #[cfg(windows)]
    { win_rec::optimize_ms_recorder_win() }
    #[cfg(not(windows))]
    {
        MsRecorderOptReport {
            note: "Windows-only GameDVR optimizer".to_string(),
            ..MsRecorderOptReport::default()
        }
    }
}

struct WasapiLoopbackHandle {
    stop: Arc<AtomicBool>,
    frames: Arc<AtomicU64>,
    sample_rate: Arc<AtomicU64>,
    join: Option<JoinHandle<Result<(), String>>>,
}

impl WasapiLoopbackHandle {
    fn start(wav_path: &Path, e_mask: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let frames = Arc::new(AtomicU64::new(0));
        let sample_rate = Arc::new(AtomicU64::new(48000));
        #[cfg(windows)]
        let join = {
            let s = stop.clone();
            let f = frames.clone();
            let sr = sample_rate.clone();
            let p = wav_path.to_path_buf();
            Some(thread::spawn(move || win_rec::run_wasapi_loopback_thread(p, e_mask, s, f, sr)))
        };
        #[cfg(not(windows))]
        let join = {
            let _ = (wav_path, e_mask);
            None
        };
        Self { stop, frames, sample_rate, join }
    }

    fn finish_loopback(mut self) -> (u64, u32, String) {
        self.stop.store(true, Ordering::Relaxed);
        let note = match self.join.take().map(|j| j.join()) {
            Some(Ok(Ok(()))) => "ok".to_string(),
            Some(Ok(Err(e))) => e,
            Some(Err(_)) => "wasapi_thread_panicked".to_string(),
            None => "unavailable".to_string(),
        };
        (self.frames.load(Ordering::Relaxed), self.sample_rate.load(Ordering::Relaxed) as u32, note)
    }
}

fn mux_with_ffmpeg_hidden(
    raw_vid: &Path,
    wav_opt: Option<&Path>,
    out_mp4: &Path,
    fps: u32,
) -> Result<(), String> {
    let Some(ffmpeg) = find_ffmpeg_exe() else {
        return Err("ffmpeg_not_found".to_string());
    };
    let mut cmd = Command::new(ffmpeg);
    cmd.arg("-y").arg("-loglevel").arg("error");
    cmd.arg("-r").arg(fps.max(1).to_string());
    cmd.arg("-i").arg(raw_vid);
    let has_wav = wav_opt.map(|p| p.is_file() && fs::metadata(p).map(|m| m.len() > 44).unwrap_or(false)).unwrap_or(false);
    if has_wav {
        if let Some(wp) = wav_opt {
            cmd.arg("-i").arg(wp);
        }
    }
    cmd.arg("-c:v").arg("copy");
    if has_wav {
        cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k").arg("-shortest");
    }
    cmd.arg("-movflags").arg("+faststart").arg(out_mp4);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd.output().map_err(|e| format!("ffmpeg mux spawn: {}", e))?;
    if !out.status.success() {
        return Err(format!("ffmpeg mux rc={:?}: {}", out.status.code(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    let sz = fs::metadata(out_mp4).map(|m| m.len()).unwrap_or(0);
    if sz <= 1024 {
        return Err("ffmpeg mux produced tiny file".to_string());
    }
    Ok(())
}

/// Runs a complete live 60.000 Hz zero-impact Wukong recording session.
pub fn record_wukong_60hz_session(cfg: &WukongRec60HzConfig) -> Result<WukongRec60HzReport, String> {
    if let Err(e) = fs::create_dir_all(&cfg.out_dir) {
        return Err(format!("create capture dir: {}", e));
    }
    let (wukong_pid, _, _) = boost_and_pin_wukong_auto();
    let cores = solve_hybrid_core_coloring();
    #[cfg(windows)]
    win_rec::pin_current_thread_ecore(cores.e_core_mask);

    let free_mb = probe_lm4_gpu_status().free_vram_mb;
    let eff_10bit = cfg.is_10bit && !(free_mb > 0 && free_mb < REC_VRAM_10BIT_FLOOR_MB);
    let cap = LiveDesktopCapture::open_desktop_capture()?;
    let cap_is_dxgi = cap.is_dxgi();
    let (rw, rh) = cap.capture_dims();
    let w = (rw & !1) as u32;
    let h = (rh & !1) as u32;
    if w < 64 || h < 64 {
        return Err("capture_dims_too_small".to_string());
    }

    let mut conv = RecCudaConvertSession::init_converter(w as usize, h as usize, eff_10bit)?;
    let fps = if cfg.explicit_fps {
        cfg.fps.clamp(24, 120)
    } else {
        let dwm_hz = crate::hyperwin_live_fg::probe_dwm_vblank_timing().exact_hz;
        if (23.0..=35.0).contains(&dwm_hz) {
            dwm_hz.round().clamp(24.0, 30.0) as u32
        } else {
            cfg.fps.clamp(24, 120)
        }
    };
    let tag = timestamp_tag();
    let ext = if cfg.codec == NvEncCodec::Av1 { "ivf" } else { "hevc" };
    let raw_vid = cfg.out_dir.join(format!("wukong_{}hz_{}.{}", fps, tag, ext));
    let wav_path = cfg.out_dir.join(format!("wukong_{}hz_{}.wav", fps, tag));
    let out_mp4 = cfg.out_dir.join(format!("wukong_{}hz_{}.mp4", fps, tag));

    let nv_cfg = NvEncDirectConfig {
        codec: cfg.codec,
        width: w,
        height: h,
        fps_num: fps,
        fps_den: 1,
        is_10bit: eff_10bit,
        hdr_bt2020_pq: false,
        cq: cfg.cq.clamp(14, 34),
        aq_strength: 8,
        youtube_strict_gop: false,
        enable_qp_delta_map: cfg.enable_roi_qp,
    };
    let mut enc = NvEncDirectSession::open_low_latency_game_rec(&raw_vid, nv_cfg, 3)?;
    let vram_total_mb = (conv.vram_bytes().saturating_add(enc.vram_ring_bytes())) as f32 / 1_048_576.0;

    let audio_handle = if cfg.record_audio {
        Some(WasapiLoopbackHandle::start(&wav_path, cores.e_core_mask))
    } else {
        None
    };

    #[cfg(windows)]
    let _timer_guard = win_rec::Timer1MsGuard::enter();
    #[cfg(windows)]
    let hotkey = win_rec::RecHotkeyGuard::register_ctrl_alt_r();

    let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
    let mut thumb = vec![0u8; REC_THUMB_BYTES];
    let mut cached_qp: Option<Vec<i8>> = None;
    let mut prev_sig = None;
    let mut has_gpu_frame = false;

    let mut frames_encoded = 0u64;
    let mut frames_fresh = 0u64;
    let mut skipped_dups = 0u64;
    let mut idr_cuts = 0u64;
    let mut conv_ms_sum = 0.0_f64;
    let mut enc_ms_sum = 0.0_f64;
    let mut zero_copy_used = false;
    let mut last_pin_check = Instant::now();
    let t_session = Instant::now();

    #[cfg(windows)]
    let (freq, mut next_qpc) = (win_rec::qpc_freq(), win_rec::qpc_now());
    #[cfg(windows)]
    let step_qpc = (freq as f64 / fps as f64).round().max(1.0) as i64;

    loop {
        if let Some(lim_s) = cfg.duration_secs {
            if t_session.elapsed().as_secs() >= lim_s {
                break;
            }
        }
        #[cfg(windows)]
        if hotkey.poll_stop() {
            break;
        }
        if last_pin_check.elapsed() >= Duration::from_secs(5) {
            let _ = boost_and_pin_wukong_auto();
            last_pin_check = Instant::now();
        }

        let got = cap.grab_nonblocking(&mut bgra, 0);
        let mut force_idr = frames_encoded == 0;
        if got > 0 || !has_gpu_frame {
            let cms = if got > 0 {
                if let Some(d_bgra) = cap.cuda_direct_dev_bgra() {
                    zero_copy_used = true;
                    conv.convert_dev_bgra(d_bgra, &mut thumb)?
                } else {
                    conv.convert_host_bgra(&bgra, &mut thumb)?
                }
            } else {
                conv.convert_host_bgra(&bgra, &mut thumb)?
            };
            conv_ms_sum += cms;
            frames_fresh += 1;
            has_gpu_frame = true;

            let sig = compute_thumb_baltrit64(&thumb);
            let diff = prev_sig.map(|ps| baltrit64_hamming(ps, sig)).unwrap_or(64);
            prev_sig = Some(sig);
            if diff > 26 && frames_encoded > 0 {
                force_idr = true;
                idr_cuts += 1;
            }
            if cfg.enable_roi_qp && (diff > 0 || cached_qp.is_none()) {
                cached_qp = hc_e4_build_qp_delta_map(
                    &thumb, 160, 90, w, h, cfg.codec.block_size(), -4, 5,
                );
            }
        } else {
            skipped_dups += 1;
        }

        let t_enc = Instant::now();
        enc.encode_dev_p010(conv.dev_yuv_ptr(), cached_qp.as_deref(), force_idr)?;
        enc_ms_sum += t_enc.elapsed().as_secs_f64() * 1000.0;
        frames_encoded += 1;

        #[cfg(windows)]
        {
            next_qpc += step_qpc;
            let now_qpc = win_rec::qpc_now();
            if next_qpc > now_qpc {
                let rem_us = ((next_qpc - now_qpc) as f64 * 1_000_000.0 / freq as f64) as u64;
                if rem_us > 3000 {
                    thread::sleep(Duration::from_micros(rem_us - 2500));
                }
                while win_rec::qpc_now() < next_qpc {
                    std::hint::spin_loop();
                }
            } else if (now_qpc - next_qpc) > step_qpc * 3 {
                next_qpc = now_qpc;
            }
        }
        #[cfg(not(windows))]
        thread::sleep(Duration::from_millis((1000 / fps) as u64));
    }

    let dur_s = t_session.elapsed().as_secs_f32().max(0.01);
    let _enc_stats = enc.finish()?;
    drop(enc);
    drop(conv);
    drop(cap);
    #[cfg(windows)]
    let _hotkey_active = hotkey.active();
    #[cfg(windows)]
    drop(hotkey);

    let (aud_frames, aud_sr, aud_note) = match audio_handle {
        Some(h) => h.finish_loopback(),
        None => (0, 0, "disabled".to_string()),
    };

    let (final_path, muxed_mp4, note) = if cfg.mux_mp4 {
        let wav_arg = if aud_frames > 0 { Some(wav_path.as_path()) } else { None };
        match mux_with_ffmpeg_hidden(&raw_vid, wav_arg, &out_mp4, fps) {
            Ok(()) => {
                let _ = fs::remove_file(&raw_vid);
                let _ = fs::remove_file(&wav_path);
                (out_mp4, true, format!("audio={}", aud_note))
            }
            Err(e) => (raw_vid, false, format!("raw_kept({}) audio={}", e, aud_note)),
        }
    } else {
        (raw_vid, false, format!("raw_mode audio={}", aud_note))
    };

    let out_bytes = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
    let mbps = (out_bytes as f32 * 8.0) / (dur_s * 1_000_000.0);
    Ok(WukongRec60HzReport {
        output_path: final_path.display().to_string(),
        muxed_mp4,
        codec: cfg.codec.name().to_string(),
        is_10bit: eff_10bit,
        width: w,
        height: h,
        fps,
        frames_encoded,
        frames_captured_fresh: frames_fresh,
        skipped_dup_uploads: skipped_dups,
        idr_cuts_forced: idr_cuts,
        audio_frames_written: aud_frames,
        audio_sample_rate: aud_sr,
        audio_note: aud_note,
        capture_backend: if zero_copy_used {
            "DXGI-CUDA-ZeroCopy".to_string()
        } else if cap_is_dxgi {
            "DXGI-PinnedDMA".to_string()
        } else {
            "GDI-PinnedDMA".to_string()
        },
        zero_copy_capture: zero_copy_used,
        vram_total_mb,
        avg_convert_ms: if frames_fresh > 0 { (conv_ms_sum / frames_fresh as f64) as f32 } else { 0.0 },
        avg_encode_ms: if frames_encoded > 0 { (enc_ms_sum / frames_encoded as f64) as f32 } else { 0.0 },
        duration_s: dur_s,
        output_bytes: out_bytes,
        bitrate_mbps: mbps,
        e_core_mask: cores.e_core_mask,
        wukong_pinned_pid: wukong_pid,
        note,
    })
}

/// Live 60-frame RTX 4050 benchmark for Ada NVENC AV1 10-bit, HEVC 10-bit, and HEVC 8-bit NV12.
pub fn run_wukong_rec_60hz_benchmark() -> WukongRecBenchReport {
    let (w, h) = (1920u32, 1080u32);
    let tmp = std::env::temp_dir().join("hyperwin_rec60_bench");
    if let Err(e) = fs::create_dir_all(&tmp) {
        return WukongRecBenchReport { width: w, height: h, rows: Vec::new(), note: format!("mkdir: {}", e) };
    }
    let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let o = (y * w as usize + x) * 4;
            bgra[o] = ((x * 255) / w as usize) as u8;
            bgra[o + 1] = ((y * 255) / h as usize) as u8;
            bgra[o + 2] = (((x ^ y) * 5) & 255) as u8;
            bgra[o + 3] = 255;
        }
    }
    let mut thumb = vec![0u8; REC_THUMB_BYTES];
    let mut rows = Vec::new();
    for (codec, is_10bit) in [
        (NvEncCodec::Av1, true),
        (NvEncCodec::Hevc, true),
        (NvEncCodec::Hevc, false),
    ] {
        let ext = if codec == NvEncCodec::Av1 { "ivf" } else { "hevc" };
        let out_p = tmp.join(format!("b_{}_{}.{}", codec.name(), if is_10bit { "10b" } else { "8b" }, ext));
        let mut row = RecBenchCodecRow {
            codec: codec.name().to_string(),
            is_10bit,
            ..RecBenchCodecRow::default()
        };
        match RecCudaConvertSession::init_converter(w as usize, h as usize, is_10bit) {
            Ok(mut conv) => {
                let nv_cfg = NvEncDirectConfig {
                    codec,
                    width: w,
                    height: h,
                    fps_num: 60,
                    fps_den: 1,
                    is_10bit,
                    hdr_bt2020_pq: false,
                    cq: 20,
                    aq_strength: 8,
                    youtube_strict_gop: false,
                    enable_qp_delta_map: true,
                };
                match NvEncDirectSession::open_low_latency_game_rec(&out_p, nv_cfg, 3) {
                    Ok(mut enc) => {
                        row.vram_conv_mb = conv.vram_bytes() as f32 / 1_048_576.0;
                        row.vram_nvenc_mb = enc.vram_ring_bytes() as f32 / 1_048_576.0;
                        row.vram_total_mb = row.vram_conv_mb + row.vram_nvenc_mb;
                        row.qp_delta_active = enc.qp_delta_active;
                        let mut c_sum = 0.0_f64;
                        let mut e_sum = 0.0_f64;
                        let mut qp: Option<Vec<i8>> = None;
                        let n_frames = 60u32;
                        for fi in 0..n_frames {
                            // Subtle per-frame motion shift so bitrate estimate reflects live content.
                            bgra[0] = (fi * 4) as u8;
                            bgra[(w as usize) * 200] = (fi * 7) as u8;
                            if let Ok(cms) = conv.convert_host_bgra(&bgra, &mut thumb) {
                                c_sum += cms;
                            }
                            if fi == 0 {
                                qp = hc_e4_build_qp_delta_map(&thumb, 160, 90, w, h, codec.block_size(), -4, 5);
                            }
                            let t_e = Instant::now();
                            let _ = enc.encode_dev_p010(conv.dev_yuv_ptr(), qp.as_deref(), fi == 0);
                            e_sum += t_e.elapsed().as_secs_f64() * 1000.0;
                        }
                        if let Ok(st) = enc.finish() {
                            row.output_bytes = st.bytes_written;
                            row.est_bitrate_mbps = (st.bytes_written as f32 * 8.0) / 1_000_000.0;
                        }
                        row.avg_convert_ms = (c_sum / n_frames as f64) as f32;
                        row.avg_encode_ms = (e_sum / n_frames as f64) as f32;
                        row.total_ms = row.avg_convert_ms + row.avg_encode_ms;
                        row.within_60hz_budget = row.total_ms <= 16.6667;
                    }
                    Err(e) => row.error = e,
                }
            }
            Err(e) => row.error = e,
        }
        let _ = fs::remove_file(&out_p);
        rows.push(row);
    }
    let _ = fs::remove_dir_all(&tmp);
    WukongRecBenchReport {
        width: w,
        height: h,
        rows,
        note: "60f synthetic motion benchmark (Preset P4/P5 Low-Latency, IPPP, 3-slot ring)".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ms_recorder_readiness_and_wav_header_valid() {
        let mut a = MsRecorderAudit {
            app_capture_enabled: Some(1),
            audio_capture_enabled: Some(1),
            historical_capture_enabled: Some(0),
            fps_mode: Some(1),
            bitrate_mode: Some(1),
            resolution_mode: Some(0),
            game_config_dvr_enabled: Some(1),
            ..MsRecorderAudit::default()
        };
        assert!(evaluate_ms_recorder_ready(&a));
        a.historical_capture_enabled = Some(1);
        assert!(!evaluate_ms_recorder_ready(&a));

        let tmp = std::env::temp_dir().join("hyperwin_rec_wav_test.wav");
        let f = File::create(&tmp).expect("create wav");
        let mut bw = BufWriter::new(f);
        write_wav_header(&mut bw, 48000, 2, 192000).expect("write wav hdr");
        bw.flush().expect("flush");
        let bytes = fs::read(&tmp).expect("read wav");
        let _ = fs::remove_file(&tmp);
        assert_eq!(bytes.len(), 44);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]), 48000);
        assert_eq!(u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]), 192000);
    }

    #[test]
    fn ms_recorder_audit_and_bench_smoke() {
        let audit = audit_ms_screen_recorder_60hz();
        let line = format_ms_recorder_audit(&audit);
        assert!(line.contains("ready="));
        let bench = run_wukong_rec_60hz_benchmark();
        assert_eq!(bench.rows.len(), 3);
        let bl = format_rec_bench_report(&bench);
        assert!(bl.contains("WUKONG_REC60_BENCH"));
    }
}

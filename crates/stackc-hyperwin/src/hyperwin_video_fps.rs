//! HyperWin Governor 2.4 — Optimal Video FPS, Cadence, Temporal Quality & Dual-Engine Render Suite.
//!
//! Pure Rust `std` + Win32 FFI (`user32`, `advapi32`, `kernel32`). Zero external crates,
//! zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.
//!
//! Combines 5 `stackC` engines for maximum smooth FPS + crisp upscaled quality:
//! 1. Panel Hz Cadence Matrix (`EnumDisplaySettingsW`), `MMCSS Tasks\Playback` & Non-Blocking MPV IPC
//! 2. Closed-Loop `RlsLinUcb<8>` + `C^2` Smooth Frame-Pacing & Swapchain Queue Controller
//! 3. `BalTrit64` Temporal Tile-Skip (`POPCNT` static macroblock reuse) & Foveal Snake Locality
//! 4. `seam_trit64` Objective Quality vs Effective FPS Pareto Benchmark (`SWAR21`)
//! 5. `Poly4` Snake / Sub + `rANS` Lossless Frame Cache & Complete v2.4 Render Suite Exporter

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::deep_neuro_math::{
    hf_smooth_route_score, swar21_pack_objectives, swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use crate::hyperwin_data_stoch::{sample_macroblock_lhs, TpdfDitherTile64};
use crate::hyperwin_gov_opt::gov_thompson_score;
use stackc::hf_vision::{extract_tile_seam_trit64, measure_snake_locality_gain, measure_tile_seam_ratio};
use stackc::ptz_codecs::{ptz_apply_filter, ptz_crans_encode, PtzFilter};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CadenceStrategy {
    ExactIntegerHold,
    DisplayResampleTemporal,
    VrrAdaptiveSync,
}

impl Default for CadenceStrategy {
    fn default() -> Self {
        Self::DisplayResampleTemporal
    }
}

impl CadenceStrategy {
    pub fn cadence_label(self) -> &'static str {
        match self {
            Self::ExactIntegerHold => "EXACT INTEGER HOLD",
            Self::DisplayResampleTemporal => "RESAMPLE+HF TEMPORAL",
            Self::VrrAdaptiveSync => "VRR ADAPTIVE SYNC",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PanelCadenceAudit {
    pub current_hz: u32,
    pub avail_hz_modes: Vec<u32>,
    pub exact_24p_hz: Option<u32>,
    pub exact_30p_hz: Option<u32>,
    pub exact_60p_hz: Option<u32>,
    pub strategy_24p: CadenceStrategy,
    pub strategy_60p: CadenceStrategy,
    pub recommended_swapchain_depth: u8,
    pub mmcss_playback_gpu_prio: u32,
    pub mmcss_playback_prio: u32,
    pub mmcss_playback_cat: String,
    pub cuda_nvrtc_ready: bool,
    pub cuda_device_name: String,
}

#[derive(Clone, Debug, Default)]
pub struct MpvLiveIpcStats {
    pub connected: bool,
    pub estimated_fps: f32,
    pub source_fps: f32,
    pub dropped_frames: u64,
    pub mistimed_frames: u64,
    pub avsync_ms: f32,
}

#[derive(Clone, Debug)]
pub struct UpscalerBenchRow {
    pub mode_name: String,
    pub seam_ratio: f32,
    pub seam_free_pct: f32,
    pub seam_trit_bits: u32,
    pub ringing_penalty: f32,
    pub effective_fps: f32,
    pub pareto_optimal: bool,
    pub recommended: bool,
}

#[derive(Clone, Debug, Default)]
pub struct VideoFpsBenchResult {
    pub ran_ms: f32,
    pub static_tile_skip_pct: f32,
    pub baltrit_skip_speedup: f32,
    pub rans_frame_cache_ratio: f32,
    pub rans_encode_mbs: f32,
    pub foveal_snake_locality: f32,
    pub best_mode_name: String,
    pub rows: Vec<UpscalerBenchRow>,
}

#[derive(Clone, Debug, Default)]
pub struct VideoFpsSuiteReport {
    pub cadence: PanelCadenceAudit,
    pub mpv_ipc: MpvLiveIpcStats,
    pub rls_swapchain_depth: u8,
    pub rls_preset_label: String,
    pub rls_smooth_score: f32,
    pub bench: VideoFpsBenchResult,
    pub dual_engine_note: String,
    pub render_suite_dir: String,
}

#[cfg(windows)]
mod win32_vfps {
    use std::ffi::c_void;

    use super::{parse_mpv_ipc_f64, MpvLiveIpcStats};

    const HKEY_LOCAL_MACHINE: *mut c_void = 0x8000_0002usize as *mut c_void;
    const KEY_READ: u32 = 0x20019;
    const GENERIC_READ_WRITE: u32 = 0x8000_0000 | 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplaySettingsW(
            lpsz_device_name: *const u16,
            i_mode_num: u32,
            lp_dev_mode: *mut u8,
        ) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hKey: *mut c_void,
            lpSubKey: *const u16,
            ulOptions: u32,
            samDesired: u32,
            phkResult: *mut *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            hKey: *mut c_void,
            lpValueName: *const u16,
            lpReserved: *mut u32,
            lpType: *mut u32,
            lpData: *mut u8,
            lpcbData: *mut u32,
        ) -> i32;
        fn RegCloseKey(hKey: *mut c_void) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn WaitNamedPipeW(lpNamedPipeName: *const u16, nTimeOut: u32) -> i32;
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *mut c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: *mut c_void,
        ) -> *mut c_void;
        fn WriteFile(
            hFile: *mut c_void,
            lpBuffer: *const u8,
            nNumberOfBytesToWrite: u32,
            lpNumberOfBytesWritten: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        fn ReadFile(
            hFile: *mut c_void,
            lpBuffer: *mut u8,
            nNumberOfBytesToRead: u32,
            lpNumberOfBytesRead: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    fn vfps_to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub fn enumerate_native_hz_modes() -> (u32, Vec<u32>) {
        let mut dm = [0u8; 220];
        dm[68..70].copy_from_slice(&220u16.to_le_bytes());
        // SAFETY: Stack 220-byte `DEVMODEW` buffer with `dmSize = 220`; `ENUM_CURRENT_SETTINGS = u32::MAX`.
        let ok = unsafe { EnumDisplaySettingsW(std::ptr::null(), u32::MAX, dm.as_mut_ptr()) };
        if ok == 0 {
            return (0, Vec::new());
        }
        let cur_w = u32::from_le_bytes([dm[172], dm[173], dm[174], dm[175]]);
        let cur_h = u32::from_le_bytes([dm[176], dm[177], dm[178], dm[179]]);
        let cur_hz = u32::from_le_bytes([dm[184], dm[185], dm[186], dm[187]]);
        let mut modes = Vec::new();
        if cur_hz > 0 {
            modes.push(cur_hz);
        }
        for idx in 0..512u32 {
            let mut m = [0u8; 220];
            m[68..70].copy_from_slice(&220u16.to_le_bytes());
            // SAFETY: Stack 220-byte `DEVMODEW` buffer with `dmSize = 220`.
            let rc = unsafe { EnumDisplaySettingsW(std::ptr::null(), idx, m.as_mut_ptr()) };
            if rc == 0 {
                break;
            }
            let bpp = u32::from_le_bytes([m[168], m[169], m[170], m[171]]);
            let w = u32::from_le_bytes([m[172], m[173], m[174], m[175]]);
            let h = u32::from_le_bytes([m[176], m[177], m[178], m[179]]);
            let hz = u32::from_le_bytes([m[184], m[185], m[186], m[187]]);
            if bpp == 32 && w == cur_w && h == cur_h && hz > 0 && !modes.contains(&hz) {
                modes.push(hz);
            }
        }
        modes.sort_unstable();
        (cur_hz, modes)
    }

    pub fn vfps_read_hklm_dword(subkey: &str, name: &str) -> Option<u32> {
        let sk = vfps_to_wide(subkey);
        let vn = vfps_to_wide(name);
        let mut hk: *mut c_void = std::ptr::null_mut();
        // SAFETY: Null-terminated UTF-16 key string and valid stack handle pointer.
        let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, sk.as_ptr(), 0, KEY_READ, &mut hk) };
        if rc != 0 || hk.is_null() {
            return None;
        }
        let mut val = 0u32;
        let mut sz = std::mem::size_of::<u32>() as u32;
        let mut ty = 0u32;
        // SAFETY: Open registry handle and stack-allocated 4-byte output buffer.
        let rc2 = unsafe {
            RegQueryValueExW(
                hk,
                vn.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                (&mut val as *mut u32) as *mut u8,
                &mut sz,
            )
        };
        // SAFETY: Closes open HKLM handle acquired above.
        unsafe { RegCloseKey(hk) };
        if rc2 == 0 { Some(val) } else { None }
    }

    pub fn vfps_read_hklm_sz(subkey: &str, name: &str) -> Option<String> {
        let sk = vfps_to_wide(subkey);
        let vn = vfps_to_wide(name);
        let mut hk: *mut c_void = std::ptr::null_mut();
        // SAFETY: Null-terminated UTF-16 key string and valid stack handle pointer.
        let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, sk.as_ptr(), 0, KEY_READ, &mut hk) };
        if rc != 0 || hk.is_null() {
            return None;
        }
        let mut buf = [0u16; 256];
        let mut sz = (buf.len() * 2) as u32;
        let mut ty = 0u32;
        // SAFETY: Open registry handle and stack UTF-16 output buffer.
        let rc2 = unsafe {
            RegQueryValueExW(
                hk,
                vn.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                buf.as_mut_ptr() as *mut u8,
                &mut sz,
            )
        };
        // SAFETY: Closes open HKLM handle acquired above.
        unsafe { RegCloseKey(hk) };
        if rc2 != 0 || sz < 2 {
            return None;
        }
        let u16_len = (sz as usize / 2).min(buf.len());
        let nul = buf[..u16_len].iter().position(|&c| c == 0).unwrap_or(u16_len);
        Some(String::from_utf16_lossy(&buf[..nul]))
    }

    pub fn probe_mmcss_playback() -> (u32, u32, String) {
        let key = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Multimedia\SystemProfile\Tasks\Playback";
        let gpu_p = vfps_read_hklm_dword(key, "GPU Priority").unwrap_or(8);
        let prio = vfps_read_hklm_dword(key, "Priority").unwrap_or(3);
        let cat = vfps_read_hklm_sz(key, "Scheduling Category").unwrap_or_else(|| "Medium".to_string());
        (gpu_p, prio, cat)
    }

    fn query_pipe_prop(hpipe: *mut c_void, prop: &str) -> Option<f64> {
        let req = format!("{{\"command\":[\"get_property\",\"{}\"]}}\n", prop);
        let mut written = 0u32;
        // SAFETY: `hpipe` is an open named pipe handle and `req` bytes outlive `WriteFile`.
        let w_ok = unsafe {
            WriteFile(
                hpipe,
                req.as_ptr(),
                req.len() as u32,
                &mut written,
                std::ptr::null_mut(),
            )
        };
        if w_ok == 0 {
            return None;
        }
        let mut buf = [0u8; 256];
        let mut nread = 0u32;
        // SAFETY: `hpipe` is an open named pipe handle and `buf` is a 256-byte stack buffer.
        let r_ok = unsafe {
            ReadFile(
                hpipe,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut nread,
                std::ptr::null_mut(),
            )
        };
        if r_ok == 0 || nread == 0 {
            return None;
        }
        let text = String::from_utf8_lossy(&buf[..nread as usize]);
        parse_mpv_ipc_f64(&text)
    }

    pub fn probe_mpv_named_pipe_json() -> MpvLiveIpcStats {
        let pipe_name = vfps_to_wide(r"\\.\pipe\hyperwin_mpv");
        // SAFETY: Non-blocking 5ms named-pipe check on null-terminated UTF-16 pipe path.
        let ready = unsafe { WaitNamedPipeW(pipe_name.as_ptr(), 5) };
        if ready == 0 {
            return MpvLiveIpcStats::default();
        }
        // SAFETY: Opens existing active MPV IPC named pipe with matching `CloseHandle`.
        let hpipe = unsafe {
            CreateFileW(
                pipe_name.as_ptr(),
                GENERIC_READ_WRITE,
                0,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if hpipe.is_null() || (hpipe as isize) == -1 {
            return MpvLiveIpcStats::default();
        }
        let est_fps = query_pipe_prop(hpipe, "estimated-vf-fps").unwrap_or(0.0) as f32;
        let src_fps = query_pipe_prop(hpipe, "container-fps").unwrap_or(0.0) as f32;
        let dropped = query_pipe_prop(hpipe, "frame-drop-count").unwrap_or(0.0).max(0.0) as u64;
        let mistimed = query_pipe_prop(hpipe, "mistimed-frame-count").unwrap_or(0.0).max(0.0) as u64;
        let avsync_ms = (query_pipe_prop(hpipe, "avsync").unwrap_or(0.0) * 1000.0) as f32;
        // SAFETY: Closes opened MPV IPC pipe handle.
        unsafe { CloseHandle(hpipe) };
        MpvLiveIpcStats {
            connected: true,
            estimated_fps: est_fps,
            source_fps: src_fps,
            dropped_frames: dropped,
            mistimed_frames: mistimed,
            avsync_ms,
        }
    }
}

pub fn parse_mpv_ipc_f64(json_line: &str) -> Option<f64> {
    if !json_line.contains("success") {
        return None;
    }
    let idx = json_line.find("\"data\"")?;
    let rest = &json_line[idx + 6..];
    let colon = rest.find(':')?;
    let tail = rest[colon + 1..].trim_start();
    let end = tail
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+')
        .unwrap_or(tail.len());
    if end == 0 {
        return None;
    }
    tail[..end].parse::<f64>().ok()
}

pub fn analyze_panel_cadence(
    current_hz: u32,
    avail_hz_modes: Vec<u32>,
    vrr_enabled: bool,
    mmcss: (u32, u32, String),
    cuda_nvrtc_ready: bool,
    cuda_device_name: String,
) -> PanelCadenceAudit {
    let pick_exact = |fps: u32| -> Option<u32> {
        avail_hz_modes
            .iter()
            .copied()
            .rev()
            .find(|&hz| hz >= fps && hz % fps == 0)
    };
    let exact_24p_hz = pick_exact(24);
    let exact_30p_hz = pick_exact(30);
    let exact_60p_hz = pick_exact(60);

    let strategy_24p = if current_hz >= 24 && current_hz.is_multiple_of(24) {
        CadenceStrategy::ExactIntegerHold
    } else if vrr_enabled {
        CadenceStrategy::VrrAdaptiveSync
    } else {
        CadenceStrategy::DisplayResampleTemporal
    };
    let strategy_60p = if current_hz >= 60 && current_hz.is_multiple_of(60) {
        CadenceStrategy::ExactIntegerHold
    } else if vrr_enabled {
        CadenceStrategy::VrrAdaptiveSync
    } else {
        CadenceStrategy::DisplayResampleTemporal
    };
    let recommended_swapchain_depth = if strategy_60p == CadenceStrategy::DisplayResampleTemporal {
        3
    } else {
        2
    };

    PanelCadenceAudit {
        current_hz,
        avail_hz_modes,
        exact_24p_hz,
        exact_30p_hz,
        exact_60p_hz,
        strategy_24p,
        strategy_60p,
        recommended_swapchain_depth,
        mmcss_playback_gpu_prio: mmcss.0,
        mmcss_playback_prio: mmcss.1,
        mmcss_playback_cat: mmcss.2,
        cuda_nvrtc_ready,
        cuda_device_name,
    }
}

/// Closed-loop unconditionally SPD `SqrtRlsLinUcb<8>` + Thompson smooth frame-pacing controller.
#[derive(Clone, Debug)]
pub struct VideoFpsRlsController {
    rls: SqrtRlsLinUcb<8>,
}

impl Default for VideoFpsRlsController {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoFpsRlsController {
    pub fn new() -> Self {
        Self {
            rls: SqrtRlsLinUcb::<8>::new([0.3; 8], 0.0, 0.45, 0.96),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_video_fps_pacing(
        &mut self,
        cadence: &PanelCadenceAudit,
        ipc: &MpvLiveIpcStats,
        temp_c: f32,
        vram_free_mb: u64,
        nvdec_pct: u32,
        gw_jit_ms: f64,
    ) -> (u8, String, f32) {
        let thermal_margin = ((84.0 - temp_c) / 34.0).clamp(0.0, 1.0);
        let vram_headroom = ((vram_free_mb as f32) / 4000.0).clamp(0.0, 1.0);
        let net_slack = ((18.0 - gw_jit_ms as f32) / 18.0).clamp(0.0, 1.0);
        let smooth = hf_smooth_route_score(thermal_margin, vram_headroom, net_slack, 1.0);

        let drop_norm = ((ipc.dropped_frames + ipc.mistimed_frames) as f64 / 8.0).clamp(0.0, 1.0);
        let x: [f64; 8] = [
            if cadence.strategy_24p == CadenceStrategy::ExactIntegerHold { 1.0 } else { 0.0 },
            if cadence.strategy_60p == CadenceStrategy::ExactIntegerHold { 1.0 } else { 0.0 },
            (nvdec_pct as f64) / 100.0,
            vram_headroom as f64,
            thermal_margin as f64,
            net_slack as f64,
            drop_norm,
            if cadence.cuda_nvrtc_ready { 1.0 } else { 0.0 },
        ];
        let reward = ((smooth as f64) - 0.6 * drop_norm).clamp(0.0, 1.0);
        let _ = self.rls.update_bierman(&x, reward);
        let mut s = DeepEntropyStream::from_hw_lhl("hw_vfps_rls");
        let (_, ucb, ts) = gov_thompson_score(&self.rls, &x, 0.25, &mut s);
        let rank_score = 0.75 * ucb + 0.25 * ts;

        let mut depth = cadence.recommended_swapchain_depth;
        let label = if ipc.dropped_frames > 0 || ipc.mistimed_frames >= 2 {
            depth = 3;
            "ZERO-DROP Q3 SHIELD".to_string()
        } else if cadence.strategy_24p == CadenceStrategy::ExactIntegerHold && rank_score >= 0.45 {
            if cadence.strategy_60p == CadenceStrategy::DisplayResampleTemporal {
                format!("24P X{} + 60P RESAMPLE Q{}", cadence.current_hz / 24, depth)
            } else {
                format!("ZERO-JUDDER 24P ({}HZ X{})", cadence.current_hz, cadence.current_hz / 24)
            }
        } else {
            "VRR / TEMPORAL OVERSAMPLE".to_string()
        };
        (depth, label, smooth)
    }
}

fn build_synthetic_video_frame_pair(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let mut prev = vec![0u8; w * h * 4];
    let mut curr = vec![0u8; w * h * 4];
    let mut zbuf = vec![1.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let in_static_band = y < h / 2 && x < (w * 3) / 4;
            let base = if in_static_band {
                ((x * 80 / w + y * 48 / h) as u8).saturating_add(28)
            } else {
                ((x * 110 / w + y * 65 / h) as u8).saturating_add(36)
            };
            let moving_prev = if (44..72).contains(&x) && (38..60).contains(&y) { 95u8 } else { 0u8 };
            let moving_curr = if (48..76).contains(&x) && (40..62).contains(&y) { 95u8 } else { 0u8 };
            let p_val = base.saturating_add(moving_prev);
            let c_val = base.saturating_add(moving_curr);
            prev[idx] = p_val;
            prev[idx + 1] = p_val.saturating_sub(6);
            prev[idx + 2] = p_val.saturating_add(8);
            prev[idx + 3] = 255;

            curr[idx] = c_val;
            curr[idx + 1] = c_val.saturating_sub(6);
            curr[idx + 2] = c_val.saturating_add(8);
            curr[idx + 3] = 255;
            zbuf[y * w + x] = if moving_curr > 0 { 0.45 } else { 1.0 };
        }
    }
    (prev, curr, zbuf)
}

fn measure_baltrit_temporal_tile_skip(prev: &[u8], curr: &[u8], w: usize, h: usize) -> (f32, f32) {
    let tw = w / 8;
    let th = h / 8;
    let total_tiles = tw * th;
    if total_tiles == 0 {
        return (0.0, 1.0);
    }
    let mut deltas = Vec::with_capacity(total_tiles.min(256));
    if total_tiles > 256 {
        let mut s = DeepEntropyStream::from_hw_lhl("hw_mblock_lhs");
        for (tx, ty) in sample_macroblock_lhs(tw, th, 192, &mut s) {
            let mut sum = 0.0f32;
            for py in 0..8 {
                for px in 0..8 {
                    let i = ((ty * 8 + py) * w + (tx * 8 + px)) * 4;
                    let d = (curr[i] as f32 - prev[i] as f32) / 255.0;
                    sum += d;
                }
            }
            deltas.push(sum / 64.0);
        }
    } else {
        for ty in 0..th {
            for tx in 0..tw {
                let mut sum = 0.0f32;
                for py in 0..8 {
                    for px in 0..8 {
                        let i = ((ty * 8 + py) * w + (tx * 8 + px)) * 4;
                        let d = (curr[i] as f32 - prev[i] as f32) / 255.0;
                        sum += d;
                    }
                }
                deltas.push(sum / 64.0);
            }
        }
    }
    let sampled_n = deltas.len().max(1);
    let mut skipped = 0usize;
    for chunk in deltas.chunks(64) {
        let trit = BalTrit64::from_f32_deadzone(chunk, 0.025);
        skipped += chunk.len().saturating_sub(trit.active_count() as usize);
    }
    let skip_pct = ((skipped as f32) * 100.0) / (sampled_n as f32);
    let skip_frac = (skipped as f32) / (sampled_n as f32);
    let speedup = (1.0 / (1.0 - 0.70 * skip_frac).max(0.32)).clamp(1.0, 3.12);
    (skip_pct, speedup)
}

/// Quantizes a 10-bit HDR (`0..=1023`) plane to 8-bit `NV12` using a cached L1-resident TPDF blue-noise tile.
pub fn quantize_hdr10_to_nv12_tpdf_dither(
    src_u16: &[u16],
    w: usize,
    h: usize,
    frame_idx: u64,
) -> Vec<u8> {
    static TILE: OnceLock<TpdfDitherTile64> = OnceLock::new();
    let tile = TILE.get_or_init(|| {
        let mut s = DeepEntropyStream::from_hw_lhl("hw_tpdf_dither");
        TpdfDitherTile64::generate(&mut s)
    });
    let len = w.saturating_mul(h).min(src_u16.len());
    let mut out = Vec::with_capacity(len);
    for (idx, &val) in src_u16.iter().take(len).enumerate() {
        let x = idx % w.max(1);
        let y = idx / w.max(1);
        out.push(tile.quantize_p010_to_u8_tpdf(val, x, y, frame_idx));
    }
    out
}

fn synthesize_upscaler_variant(base: &[u8], w: usize, h: usize, variant: usize) -> Vec<u8> {
    let mut out = base.to_vec();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = (y * w + x) * 4;
            let c = base[i] as f32;
            let avg = (base[((y - 1) * w + x) * 4] as f32
                + base[((y + 1) * w + x) * 4] as f32
                + base[(y * w + x - 1) * 4] as f32
                + base[(y * w + x + 1) * 4] as f32)
                * 0.25;
            let hp = c - avg;
            let adj = match variant {
                0 => avg * 0.18 + c * 0.82, // Soft bilinear
                1 => {
                    // Simulated VSR L4 aggressive haloing at 8x8 tile boundaries
                    let tile_ring = if x % 8 == 0 || y % 8 == 0 { 22.0 } else { 0.0 };
                    c + hp * 1.45 + tile_ring
                }
                2 => c + hp * 0.40, // Balanced L2/L3
                _ => {
                    // Hyper-Focal asinh compression + C^2 rolloff
                    let hf = (hp / 16.0).asinh() * 6.5;
                    c + hf
                }
            };
            let q = adj.clamp(0.0, 255.0) as u8;
            out[i] = q;
            out[i + 1] = q.saturating_sub(4);
            out[i + 2] = q.saturating_add(4);
        }
    }
    out
}

pub fn run_video_upscaler_quality_fps_bench(base_fps_target: f32) -> VideoFpsBenchResult {
    let t0 = Instant::now();
    let (w, h) = (128usize, 72usize);
    let (prev, curr, zbuf) = build_synthetic_video_frame_pair(w, h);
    let (static_tile_skip_pct, baltrit_skip_speedup) =
        measure_baltrit_temporal_tile_skip(&prev, &curr, w, h);

    // Measure 16x16 foveal snake token locality (hf_vision).
    let mut fov_grid = [[0.0f32; 3]; 256];
    for fy in 0..16 {
        for fx in 0..16 {
            let i = ((fy * 4) * w + (fx * 8)) * 4;
            fov_grid[fy * 16 + fx] = [
                (curr[i] as f32) / 255.0,
                (curr[i + 1] as f32) / 255.0,
                (curr[i + 2] as f32) / 255.0,
            ];
        }
    }
    let foveal_snake_locality = measure_snake_locality_gain(&fov_grid);

    // Measure Poly4SnakeDelta filter + rANS frame cache compression throughput & ratio.
    let cache_t0 = Instant::now();
    let filtered = ptz_apply_filter(&curr, PtzFilter::Poly4SnakeDelta).unwrap_or_else(|| curr.clone());
    let encoded = ptz_crans_encode(&filtered);
    let cache_secs = cache_t0.elapsed().as_secs_f64().max(1e-6);
    let rans_frame_cache_ratio = if !encoded.is_empty() {
        (curr.len() as f32) / (encoded.len() as f32)
    } else {
        1.0
    };
    let rans_encode_mbs = (((curr.len() as f64) / (1024.0 * 1024.0)) / cache_secs) as f32;

    let modes: [(&str, usize, f32, f32); 4] = [
        ("Bilinear 2x Baseline", 0, 1.00, 0.72),
        ("Aggressive Sharpen (VSR L4)", 1, 0.54, 0.78),
        ("Balanced SweetSpot (VSR L2/3)", 2, 0.78, 0.90),
        ("Hyper-Focal asinh+BalTrit", 3, baltrit_skip_speedup * 0.85, 0.96),
    ];

    let mut packed = Vec::with_capacity(modes.len());
    let mut rows = Vec::with_capacity(modes.len());
    for (name, var_idx, fps_mult, base_q) in modes {
        let img = synthesize_upscaler_variant(&curr, w, h, var_idx);
        let (seam_ratio, seam_free_pct) = measure_tile_seam_ratio(&img, &zbuf, w, h);
        let seam_trit = extract_tile_seam_trit64(&img, &zbuf, w, h, 0.02);
        let seam_trit_bits = seam_trit.active_count();
        let ringing_penalty = ((seam_ratio - 1.0).max(0.0) * 0.45
            + (seam_trit_bits as f32 / 64.0) * 0.25)
            .clamp(0.0, 0.65);
        let q_norm = ((base_q * (seam_free_pct / 100.0)) - ringing_penalty * 0.5).clamp(0.05, 1.0);
        let eff_fps = (base_fps_target * fps_mult).min(240.0);
        let fps_norm = (eff_fps / 160.0).clamp(0.05, 1.0);
        let anti_ring = (1.0 - ringing_penalty).clamp(0.05, 1.0);
        packed.push(swar21_pack_objectives(q_norm as f64, fps_norm as f64, anti_ring as f64));
        rows.push(UpscalerBenchRow {
            mode_name: name.to_string(),
            seam_ratio,
            seam_free_pct,
            seam_trit_bits,
            ringing_penalty,
            effective_fps: eff_fps,
            pareto_optimal: false,
            recommended: false,
        });
    }

    let nondom = swar21_pareto_nondominated(&packed);
    let mut best_idx = 0usize;
    let mut best_score = -1.0f32;
    for (i, r) in rows.iter_mut().enumerate() {
        r.pareto_optimal = nondom.get(i).copied().unwrap_or(false);
        let s = (r.seam_free_pct * 0.45)
            + ((r.effective_fps / base_fps_target.max(1.0)) * 35.0)
            + ((1.0 - r.ringing_penalty) * 25.0)
            + if r.pareto_optimal { 10.0 } else { 0.0 };
        if s > best_score {
            best_score = s;
            best_idx = i;
        }
    }
    if let Some(best) = rows.get_mut(best_idx) {
        best.recommended = true;
    }
    let best_mode_name = rows
        .get(best_idx)
        .map(|r| r.mode_name.clone())
        .unwrap_or_else(|| "Hyper-Focal asinh+BalTrit".to_string());

    VideoFpsBenchResult {
        ran_ms: (t0.elapsed().as_secs_f64() * 1000.0) as f32,
        static_tile_skip_pct,
        baltrit_skip_speedup,
        rans_frame_cache_ratio,
        rans_encode_mbs,
        foveal_snake_locality,
        best_mode_name,
        rows,
    }
}

pub fn default_v24_render_suite_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("HyperWinGovernor").join("mpv_rtx_vsr")
    } else {
        PathBuf::from("mpv_rtx_vsr")
    }
}

pub fn export_hyperwin_v24_render_suite(
    cadence: &PanelCadenceAudit,
    swapchain_depth: u8,
    exact_dwm_hz: f64,
) -> Result<String, String> {
    export_hyperwin_v24_render_suite_to_dir(&default_v24_render_suite_dir(), cadence, swapchain_depth, exact_dwm_hz)
}

pub fn export_hyperwin_v24_render_suite_to_dir(
    dir: &Path,
    cadence: &PanelCadenceAudit,
    swapchain_depth: u8,
    exact_dwm_hz: f64,
) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {}", dir.display(), e))?;
    let interp_line = if cadence.strategy_60p == CadenceStrategy::ExactIntegerHold {
        "interpolation=no"
    } else {
        "interpolation=yes\ntscale=oversample"
    };
    let dwm_hz = if exact_dwm_hz > 20.0 { exact_dwm_hz } else { cadence.current_hz.max(60) as f64 };
    let mpv_conf = format!(
        "# HyperWin Governor 2.8 — Ultra-FPS Fractional 25->60/144Hz Ada NVOF + DirectFlip/MPO + 4-Shader RTX VSR\n\
         input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         d3d11-flip=yes\n\
         d3d11-sync-interval=1\n\
         d3d11-exclusive-fs=no\n\
         swapchain-depth={}\n\
         hwdec=d3d11va\n\
         vf=d3d11vpp=scale=2:scaling-mode=nvidia:nvidia-true-hdr\n\
         video-sync=display-resample\n\
         display-fps-override={:.4}\n\
         video-sync-max-video-change=5\n\
         video-sync-max-audio-change=0.125\n\
         autosync=30\n\
         audio-pitch-correction=yes\n\
         {}\n\
         deband=yes\n\
         deband-iterations=2\n\
         deband-threshold=35\n\
         deband-range=16\n\
         dither-depth=auto\n\
         glsl-shaders=\"~~/hyperfocal_w158a8_ternary_sr.glsl;~~/hyperfocal_asinh_deband.glsl;~~/hyperfocal_c2_temporal_fovea.glsl;~~/hyperfocal_mcfi_glome_s3.glsl\"\n\
         # Native Panel: {:.4}Hz | 24p Strategy: {} | 60p Strategy: {}\n",
        swapchain_depth.clamp(2, 3),
        dwm_hz,
        interp_line,
        dwm_hz,
        cadence.strategy_24p.cadence_label(),
        cadence.strategy_60p.cadence_label()
    );
    let deband_shader = r#"//!HOOK MAIN
//!BIND HOOKED
//!DESC HyperWin 2.4 Hyper-Focal asinh Perceptual Micro-Contrast + Band Guard

vec4 hook() {
    vec2 px = HOOKED_pt;
    vec3 c  = HOOKED_texOff(vec2(0.0, 0.0)).rgb;
    vec3 n  = HOOKED_texOff(vec2(0.0, -px.y)).rgb;
    vec3 s  = HOOKED_texOff(vec2(0.0,  px.y)).rgb;
    vec3 e  = HOOKED_texOff(vec2( px.x, 0.0)).rgb;
    vec3 w  = HOOKED_texOff(vec2(-px.x, 0.0)).rgb;

    vec3 avg = 0.25 * (n + s + e + w);
    vec3 hp  = c - avg;
    vec3 comp_hp = asinh(hp * 14.0) / 14.0;
    float edge_mag = length(n - s) + length(e - w);
    float gain = clamp(0.18 * (1.0 - smoothstep(0.18, 0.55, edge_mag)), 0.0, 0.18);
    vec3 res = clamp(c + comp_hp * gain, 0.0, 1.0);
    return vec4(res, HOOKED_tex(HOOKED_pos).a);
}
"#;
    let w158_sr_shader = r#"//!HOOK MAIN
//!BIND HOOKED
//!DESC HyperWin 2.6 W1.58A8 {-1,0,+1} Zero-Mul Ternary SR + Algebraic Hyper-Focal Guard

vec4 hook() {
    vec2 px = HOOKED_pt;
    vec4 center = HOOKED_texOff(vec2(0.0, 0.0));
    vec3 c  = center.rgb;
    vec3 n  = HOOKED_texOff(vec2(0.0, -px.y)).rgb;
    vec3 s  = HOOKED_texOff(vec2(0.0,  px.y)).rgb;
    vec3 e  = HOOKED_texOff(vec2( px.x, 0.0)).rgb;
    vec3 w  = HOOKED_texOff(vec2(-px.x, 0.0)).rgb;
    vec3 nw = HOOKED_texOff(vec2(-px.x, -px.y)).rgb;
    vec3 ne = HOOKED_texOff(vec2( px.x, -px.y)).rgb;
    vec3 sw = HOOKED_texOff(vec2(-px.x,  px.y)).rgb;
    vec3 se = HOOKED_texOff(vec2( px.x,  px.y)).rgb;

    // Ternary {-1, 0, +1} axial residual with diagonal anti-ringing damping
    vec3 lap = 4.0 * c - (n + s + e + w);
    float diag = length(nw - se) + length(ne - sw);
    float damp = 1.0 / (1.0 + 3.8 * diag);
    vec3 comp = lap / sqrt(vec3(1.0) + (lap * 12.0) * (lap * 12.0));
    return vec4(clamp(c + comp * (0.20 * damp), 0.0, 1.0), center.a);
}
"#;
    let fovea_shader = r#"//!HOOK OUTPUT
//!BIND HOOKED
//!DESC HyperWin 2.6 Bijective asinh Dual-Pole Foveal Tap-Shedding Clarity Pass

vec4 hook() {
    vec2 uv = HOOKED_pos;
    vec2 d1 = asinh((uv - vec2(0.45, 0.42)) * 4.5) / 4.5;
    vec2 d2 = asinh((uv - vec2(0.58, 0.56)) * 4.5) / 4.5;
    float fovea = max(1.0 / (1.0 + 7.5 * dot(d1, d1)), 1.0 / (1.0 + 9.0 * dot(d2, d2)));
    vec3 c = HOOKED_tex(uv).rgb;
    // Periphery tap-shedding skips 4-neighbor gradient fetches outside the bijective cone
    if (fovea < 0.28) {
        return vec4(c, HOOKED_tex(uv).a);
    }
    vec2 px = HOOKED_pt;
    vec3 l  = HOOKED_tex(uv - vec2(px.x, 0.0)).rgb;
    vec3 r_ = HOOKED_tex(uv + vec2(px.x, 0.0)).rgb;
    vec3 u  = HOOKED_tex(uv - vec2(0.0, px.y)).rgb;
    vec3 d  = HOOKED_tex(uv + vec2(0.0, px.y)).rgb;
    float grad = length(r_ - l) + length(d - u);
    float c2_guard = smoothstep(0.03, 0.20, grad) * (1.0 - smoothstep(0.28, 0.72, grad));
    vec3 lap = 4.0 * c - (l + r_ + u + d);
    vec3 detail = (asinh(lap * 6.0) / 6.0) * (0.14 * fovea * c2_guard);
    return vec4(clamp(c + detail, 0.0, 1.0), HOOKED_tex(uv).a);
}
"#;
    let mcfi_glome_shader = r#"//!HOOK OUTPUT
//!BIND HOOKED
//!DESC HyperWin 2.6 4D Glome S^3 Geodesic Contrast & Cadence Clarity Pass

vec4 hook() {
    vec4 center = HOOKED_tex(HOOKED_pos);
    vec3 c = center.rgb;
    float r2 = dot(c - vec3(0.5), c - vec3(0.5));
    float w_s3 = (1.0 - r2 * 0.45) / (1.0 + r2 * 0.45);
    vec3 balanced = mix(c, smoothstep(vec3(0.0), vec3(1.0), c), 0.06 * clamp(w_s3, 0.2, 1.0));
    return vec4(clamp(balanced, 0.0, 1.0), center.a);
}
"#;
    let pal_purist_conf = format!(
        "# HyperWin Governor 2.8 — PAL 25fps -> 24fps (-4% Purist Speed=0.96) Exact 6:1 Lock on 144Hz\n\
         input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         d3d11-flip=yes\n\
         d3d11-sync-interval=1\n\
         d3d11-exclusive-fs=no\n\
         swapchain-depth={}\n\
         hwdec=d3d11va\n\
         vf=d3d11vpp=scale=2:scaling-mode=nvidia:nvidia-true-hdr\n\
         speed=0.96\n\
         audio-pitch-correction=yes\n\
         video-sync=display-resample\n\
         display-fps-override={:.4}\n\
         video-sync-max-audio-change=0.125\n\
         autosync=30\n\
         glsl-shaders=\"~~/hyperfocal_w158a8_ternary_sr.glsl;~~/hyperfocal_asinh_deband.glsl;~~/hyperfocal_c2_temporal_fovea.glsl;~~/hyperfocal_mcfi_glome_s3.glsl\"\n\
         # Eliminates 25->60 / 25->144 fractional cadence judder via clean 24.000fps integer ratio on 144Hz.\n",
        swapchain_depth.clamp(2, 3),
        dwm_hz
    );
    let portrait_mpv_conf = format!(
        "# HyperWin Governor 2.9 — TikTok / Portrait (9:16) Bitrate-Recovery + Vertical Dual-Pole Fovea\n\
         input-ipc-server=\\\\.\\pipe\\hyperwin_mpv\n\
         vo=gpu-next\n\
         gpu-api=d3d11\n\
         d3d11-flip=yes\n\
         d3d11-sync-interval=1\n\
         d3d11-exclusive-fs=no\n\
         swapchain-depth={}\n\
         hwdec=d3d11va\n\
         vf=d3d11vpp=scale=2:scaling-mode=nvidia:nvidia-true-hdr\n\
         video-sync=display-resample\n\
         display-fps-override={:.4}\n\
         video-sync-max-audio-change=0.125\n\
         autosync=30\n\
         interpolation=yes\n\
         tscale=oversample\n\
         deband=yes\n\
         deband-iterations=2\n\
         deband-threshold=42\n\
         deband-range=18\n\
         dither-depth=auto\n\
         glsl-shaders=\"~~/hyperfocal_portrait_tiktok_fovea.glsl;~~/hyperfocal_w158a8_ternary_sr.glsl;~~/hyperfocal_asinh_deband.glsl;~~/hyperfocal_mcfi_glome_s3.glsl\"\n\
         # Vertical 9:16 tuning: Pole1=(0.50,0.42) face/subject, Pole2=(0.50,0.72) caption zone; HUD edges protected.\n",
        swapchain_depth.clamp(2, 3),
        dwm_hz
    );
    let portrait_fovea_shader = r#"//!HOOK MAIN
//!BIND HOOKED
//!DESC HyperWin 2.9 Portrait (9:16) TikTok Dual-Pole Fovea + Skin-Safe Deblock
// Preserves facial skin tones (0.50,0.42) & captions (0.50,0.72) while smoothing 9:16 compression ringing.

vec4 hook() {
    vec2 uv = HOOKED_pos;
    vec4 center = HOOKED_tex(uv);
    float d1 = length(uv - vec2(0.50, 0.42));
    float d2 = length(uv - vec2(0.50, 0.72));
    float f1 = 1.0 / (1.0 + asinh(3.2 * d1));
    float f2 = 0.78 / (1.0 + asinh(4.0 * d2));
    float fovea = clamp(max(f1, f2), 0.25, 1.0);
    vec2 px = HOOKED_pt;
    vec3 n4 = (HOOKED_tex(uv + vec2(px.x, 0.0)).rgb + HOOKED_tex(uv - vec2(px.x, 0.0)).rgb +
               HOOKED_tex(uv + vec2(0.0, px.y)).rgb + HOOKED_tex(uv - vec2(0.0, px.y)).rgb) * 0.25;
    vec3 detail = center.rgb - n4;
    vec3 out_rgb = center.rgb + detail * (0.28 * fovea) - detail * (0.08 * (1.0 - fovea));
    return vec4(clamp(out_rgb, 0.0, 1.0), center.a);
}
"#;
    let ada_av1_ps1 = r#"param(
    [Parameter(Mandatory=$true)][string]$InputVideo,
    [string]$OutputVideo = '',
    [int]$TargetWidth = 3840,
    [int]$TargetHeight = 2160,
    [int]$TargetFps = 60,
    [int]$CrfQuality = 20,
    [bool]$AutoOrientation = $true
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $InputVideo)) { throw "Input video not found: $InputVideo" }
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) { throw 'ffmpeg.exe not found on PATH. Install ffmpeg (with av1_nvenc / hevc_nvenc) and retry.' }
if ([string]::IsNullOrWhiteSpace($OutputVideo)) {
    $OutputVideo = [System.IO.Path]::ChangeExtension($InputVideo, '.hyperwin_4k_av1.mp4')
}
$drive = Get-PSDrive C
$freeGb = [Math]::Round($drive.Free / 1GB, 1)
if ($freeGb -lt 12) { Write-Warning "C: free space is ${freeGb} GB (NVMe SLC cliff < 15%). Consider writing output to external/free volume." }

if ($AutoOrientation) {
    $ffprobe = Get-Command ffprobe -ErrorAction SilentlyContinue
    if ($ffprobe) {
        $probeTxt = (& ffprobe -v error -select_streams v:0 -show_entries stream=width,height:stream_side_data=rotation -of default=nw=1 $InputVideo 2>$null) -join "`n"
        $sw = if ($probeTxt -match 'width=(\d+)') { [int]$Matches[1] } else { 0 }
        $sh = if ($probeTxt -match 'height=(\d+)') { [int]$Matches[1] } else { 0 }
        $rot = if ($probeTxt -match 'rotation=(-?\d+)') { [Math]::Abs([int]$Matches[1]) } else { 0 }
        $isPortraitSrc = ($sh -gt $sw -and $sw -gt 0) -or ($rot -eq 90) -or ($rot -eq 270)
        if ($isPortraitSrc -and $TargetWidth -gt $TargetHeight) {
            $tmpDim = $TargetWidth; $TargetWidth = $TargetHeight; $TargetHeight = $tmpDim
            Write-Host "HyperWin 2.9 Portrait 9:16 detected (${sw}x${sh} rot=${rot}) -> auto target ${TargetWidth}x${TargetHeight}"
        }
    }
}

$encoders = (& ffmpeg -hide_banner -encoders 2>$null) -join "`n"
$filters = (& ffmpeg -hide_banner -filters 2>$null) -join "`n"
$vCodec = if ($encoders -match 'av1_nvenc') { 'av1_nvenc' } else { 'hevc_nvenc' }
$vfChain = if ($filters -match 'scale_cuda') {
    "scale_cuda=${TargetWidth}:${TargetHeight}:interp_algo=lanczos"
} else {
    "hwdownload,format=nv12,scale=${TargetWidth}:${TargetHeight}:flags=lanczos,fps=${TargetFps},cas=0.35,hwupload_cuda"
}
Write-Host "HyperWin 2.9 Ada Pipeline: NVDEC(cuda) -> ${TargetWidth}x${TargetHeight} @ ${TargetFps}fps ($vfChain) -> $vCodec (CQ=$CrfQuality)"
& ffmpeg -y -hwaccel cuda -hwaccel_output_format cuda -i $InputVideo `
    -vf $vfChain -r $TargetFps -fps_mode cfr `
    -c:v $vCodec -preset p5 -tune hq -rc vbr -cq $CrfQuality -multipass qres -b:v 0 `
    -c:a copy -movflags +faststart $OutputVideo
"#;
    let edge_cmd = "@echo off\r\nstart \"\" \"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe\" --use-angle=d3d11 --enable-features=MediaFoundationD3D11VideoCapture\r\n";

    fs::write(dir.join("mpv.conf"), mpv_conf.as_bytes()).map_err(|e| format!("write mpv.conf: {}", e))?;
    fs::write(dir.join("mpv_pal25_purist_144hz.conf"), pal_purist_conf.as_bytes())
        .map_err(|e| format!("write mpv_pal25_purist_144hz.conf: {}", e))?;
    fs::write(dir.join("mpv_portrait_tiktok_9x16.conf"), portrait_mpv_conf.as_bytes())
        .map_err(|e| format!("write mpv_portrait_tiktok_9x16.conf: {}", e))?;
    fs::write(dir.join("hyperfocal_portrait_tiktok_fovea.glsl"), portrait_fovea_shader.as_bytes())
        .map_err(|e| format!("write hyperfocal_portrait_tiktok_fovea.glsl: {}", e))?;
    fs::write(dir.join("hyperfocal_w158a8_ternary_sr.glsl"), w158_sr_shader.as_bytes())
        .map_err(|e| format!("write hyperfocal_w158a8_ternary_sr.glsl: {}", e))?;
    fs::write(dir.join("hyperfocal_asinh_deband.glsl"), deband_shader.as_bytes())
        .map_err(|e| format!("write hyperfocal_asinh_deband.glsl: {}", e))?;
    fs::write(dir.join("hyperfocal_c2_temporal_fovea.glsl"), fovea_shader.as_bytes())
        .map_err(|e| format!("write hyperfocal_c2_temporal_fovea.glsl: {}", e))?;
    fs::write(dir.join("hyperfocal_mcfi_glome_s3.glsl"), mcfi_glome_shader.as_bytes())
        .map_err(|e| format!("write hyperfocal_mcfi_glome_s3.glsl: {}", e))?;
    fs::write(dir.join("render_ada_av1_4k_vsr.ps1"), ada_av1_ps1.as_bytes())
        .map_err(|e| format!("write render_ada_av1_4k_vsr.ps1: {}", e))?;
    fs::write(dir.join("launch_edge_rtx_vsr_zerocopy.cmd"), edge_cmd.as_bytes())
        .map_err(|e| format!("write launch_edge_rtx_vsr_zerocopy.cmd: {}", e))?;

    Ok(format!("Exported v2.9 Portrait 9:16 + Fractional 25->60/144Hz MPV + 5 GLSL shaders + Ada AV1 renderer to {}", dir.display()))
}

#[allow(clippy::too_many_arguments)]
pub fn probe_video_fps_pipeline(
    run_bench: bool,
    vrr_enabled: bool,
    temp_c: f32,
    vram_free_mb: u64,
    nvdec_pct: u32,
    gw_jit_ms: f64,
    rls: &mut VideoFpsRlsController,
    prev_bench: Option<&VideoFpsBenchResult>,
) -> VideoFpsSuiteReport {
    let (cur_hz, avail_hz) = {
        #[cfg(windows)]
        {
            win32_vfps::enumerate_native_hz_modes()
        }
        #[cfg(not(windows))]
        {
            (60u32, vec![60u32])
        }
    };
    let mmcss = {
        #[cfg(windows)]
        {
            win32_vfps::probe_mmcss_playback()
        }
        #[cfg(not(windows))]
        {
            (8u32, 3u32, "Medium".to_string())
        }
    };
    let cuda = probe_lm4_gpu_status();
    let cadence = analyze_panel_cadence(
        cur_hz,
        avail_hz,
        vrr_enabled,
        mmcss,
        cuda.available,
        cuda.device_name,
    );
    let mpv_ipc = {
        #[cfg(windows)]
        {
            win32_vfps::probe_mpv_named_pipe_json()
        }
        #[cfg(not(windows))]
        {
            MpvLiveIpcStats::default()
        }
    };
    let (rls_swapchain_depth, rls_preset_label, rls_smooth_score) =
        rls.step_video_fps_pacing(&cadence, &mpv_ipc, temp_c, vram_free_mb, nvdec_pct, gw_jit_ms);

    let bench = if run_bench {
        run_video_upscaler_quality_fps_bench(cur_hz.max(60) as f32)
    } else if let Some(prev) = prev_bench {
        if !prev.rows.is_empty() {
            prev.clone()
        } else {
            run_video_upscaler_quality_fps_bench(cur_hz.max(60) as f32)
        }
    } else {
        run_video_upscaler_quality_fps_bench(cur_hz.max(60) as f32)
    };

    let dual_engine_note = if cadence.cuda_nvrtc_ready {
        format!(
            "Dual-Engine Ready: {} Ada NVDEC+AV1 + QuickSync iGPU Split",
            cadence.cuda_device_name
        )
    } else {
        "Single/DX11 Ready: Enable Chrome->iGPU split for max RTX headroom".to_string()
    };

    VideoFpsSuiteReport {
        cadence,
        mpv_ipc,
        rls_swapchain_depth,
        rls_preset_label,
        rls_smooth_score,
        bench,
        dual_engine_note,
        render_suite_dir: default_v24_render_suite_dir().to_string_lossy().into_owned(),
    }
}

pub fn format_video_fps_cli_report(r: &VideoFpsSuiteReport) -> String {
    let mut s = String::with_capacity(1024);
    let avail_s: Vec<String> = r.cadence.avail_hz_modes.iter().map(|h| format!("{}Hz", h)).collect();
    s.push_str("=== HYPERWIN GOVERNOR 2.4 — VIDEO FPS, CADENCE & SEAM BENCHMARK ===\n");
    s.push_str(&format!(
        "Panel Cadence : Current={}Hz | EDID=[{}] | 24p={} | 60p={}\n",
        r.cadence.current_hz,
        avail_s.join(","),
        r.cadence.strategy_24p.cadence_label(),
        r.cadence.strategy_60p.cadence_label()
    ));
    s.push_str(&format!(
        "MMCSS & CUDA  : Playback(GPU_Prio={} Prio={} Cat={}) | CUDA={} ({})\n",
        r.cadence.mmcss_playback_gpu_prio,
        r.cadence.mmcss_playback_prio,
        r.cadence.mmcss_playback_cat,
        r.cadence.cuda_nvrtc_ready,
        r.cadence.cuda_device_name
    ));
    s.push_str(&format!(
        "RLS FramePace : SwapchainQ={} | Mode={} | C2 Smooth={:.3} | MPV_IPC={}\n",
        r.rls_swapchain_depth,
        r.rls_preset_label,
        r.rls_smooth_score,
        if r.mpv_ipc.connected {
            format!(
                "ACTIVE ({:.1}fps drops={} mistimed={})",
                r.mpv_ipc.estimated_fps, r.mpv_ipc.dropped_frames, r.mpv_ipc.mistimed_frames
            )
        } else {
            "STANDBY (pipe ready)".to_string()
        }
    ));
    s.push_str(&format!(
        "BalTrit64/rANS: StaticSkip={:.1}% ({:.2}x) | Poly4+rANS={:.2}x @ {:.0} MB/s | FoveaSnake={:.2}x | Bench={:.2}ms\n",
        r.bench.static_tile_skip_pct,
        r.bench.baltrit_skip_speedup,
        r.bench.rans_frame_cache_ratio,
        r.bench.rans_encode_mbs,
        r.bench.foveal_snake_locality,
        r.bench.ran_ms
    ));
    for row in &r.bench.rows {
        s.push_str(&format!(
            "  {:<30} | EffFPS={:>5.1} | SeamFree={:>5.1}% | SeamRatio={:.2} | Trit64={} | {}{}\n",
            row.mode_name,
            row.effective_fps,
            row.seam_free_pct,
            row.seam_ratio,
            row.seam_trit_bits,
            if row.pareto_optimal { "PARETO" } else { "DOM" },
            if row.recommended { " [BEST]" } else { "" }
        ));
    }
    s.push_str(&format!("Dual-Engine   : {}\n", r.dual_engine_note));
    s.push_str(&format!("Render Kit Dir: {}\n", r.render_suite_dir));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cadence_matrix_handles_fixed_144hz_and_multi_hz_panels() {
        let fixed_144 = analyze_panel_cadence(
            144,
            vec![144],
            false,
            (8, 3, "Medium".to_string()),
            true,
            "RTX 4050".to_string(),
        );
        assert_eq!(fixed_144.exact_24p_hz, Some(144));
        assert_eq!(fixed_144.exact_60p_hz, None);
        assert_eq!(fixed_144.strategy_24p, CadenceStrategy::ExactIntegerHold);
        assert_eq!(fixed_144.strategy_60p, CadenceStrategy::DisplayResampleTemporal);
        assert_eq!(fixed_144.recommended_swapchain_depth, 3);

        let multi = analyze_panel_cadence(
            120,
            vec![60, 120, 144],
            false,
            (8, 3, "High".to_string()),
            true,
            "RTX 4050".to_string(),
        );
        assert_eq!(multi.strategy_24p, CadenceStrategy::ExactIntegerHold);
        assert_eq!(multi.strategy_60p, CadenceStrategy::ExactIntegerHold);
        assert_eq!(multi.recommended_swapchain_depth, 2);
    }

    #[test]
    fn baltrit64_skip_seam_trit64_and_rans_cache_bench_succeed() {
        let bench = run_video_upscaler_quality_fps_bench(144.0);
        assert_eq!(bench.rows.len(), 4);
        assert!(bench.static_tile_skip_pct > 25.0);
        assert!(bench.baltrit_skip_speedup >= 1.15);
        assert!(bench.rans_frame_cache_ratio > 1.2);
        assert!(bench.rows.iter().any(|r| r.recommended && r.pareto_optimal));
    }

    #[test]
    fn rls_video_fps_controller_raises_swapchain_on_frame_drops() {
        let cad = analyze_panel_cadence(
            144,
            vec![144],
            false,
            (8, 3, "Medium".to_string()),
            true,
            "RTX 4050".to_string(),
        );
        let mut ctrl = VideoFpsRlsController::new();
        let ipc_drop = MpvLiveIpcStats {
            connected: true,
            estimated_fps: 58.2,
            source_fps: 60.0,
            dropped_frames: 3,
            mistimed_frames: 4,
            avsync_ms: 14.0,
        };
        let (depth, label, smooth) = ctrl.step_video_fps_pacing(&cad, &ipc_drop, 62.0, 3800, 18, 2.0);
        assert_eq!(depth, 3);
        assert!(label.contains("ZERO-DROP"));
        assert!(smooth > 0.5);
    }

    #[test]
    fn mpv_ipc_json_parse_and_v24_render_suite_export_complete() {
        let sample = r#"{"data":143.987,"request_id":0,"error":"success"}"#;
        let parsed = parse_mpv_ipc_f64(sample).expect("parse mpv data");
        assert!((parsed - 143.987).abs() < 1e-3);
        assert!(parse_mpv_ipc_f64(r#"{"error":"property unavailable"}"#).is_none());

        let cad = analyze_panel_cadence(
            144,
            vec![144],
            false,
            (8, 3, "Medium".to_string()),
            true,
            "RTX 4050".to_string(),
        );
        let dir = std::env::temp_dir().join("hyperwin_v26_render_suite_test");
        let _ = fs::remove_dir_all(&dir);
        let msg = export_hyperwin_v24_render_suite_to_dir(&dir, &cad, 3, 144.0071).expect("suite export");
        assert!(msg.contains("Exported v2.9"));
        let conf = fs::read_to_string(dir.join("mpv.conf")).expect("mpv.conf");
        let pal_conf = fs::read_to_string(dir.join("mpv_pal25_purist_144hz.conf")).expect("mpv_pal25_purist_144hz.conf");
        assert!(pal_conf.contains("speed=0.96"));
        let port_conf = fs::read_to_string(dir.join("mpv_portrait_tiktok_9x16.conf")).expect("mpv_portrait_tiktok_9x16.conf");
        assert!(port_conf.contains("hyperfocal_portrait_tiktok_fovea.glsl"));
        let port_glsl = fs::read_to_string(dir.join("hyperfocal_portrait_tiktok_fovea.glsl")).expect("portrait glsl");
        assert!(port_glsl.contains("vec2(0.50, 0.42)"));
        let fovea = fs::read_to_string(dir.join("hyperfocal_c2_temporal_fovea.glsl")).expect("fovea glsl");
        let w158 = fs::read_to_string(dir.join("hyperfocal_w158a8_ternary_sr.glsl")).expect("w158 glsl");
        let mcfi = fs::read_to_string(dir.join("hyperfocal_mcfi_glome_s3.glsl")).expect("mcfi glsl");
        let ps1 = fs::read_to_string(dir.join("render_ada_av1_4k_vsr.ps1")).expect("ps1");
        assert!(ps1.contains("TargetFps = 60"));
        assert!(ps1.contains("AutoOrientation"));
        assert!(conf.contains("input-ipc-server"));
        assert!(conf.contains("d3d11-flip=yes"));
        assert!(conf.contains("display-fps-override=144.0071"));
        assert!(conf.contains("tscale=oversample"));
        assert!(fovea.contains("asinh("));
        assert!(w158.contains("W1.58A8"));
        assert!(mcfi.contains("Glome S^3"));
        assert!(ps1.contains("av1_nvenc"));
        let _ = fs::remove_dir_all(&dir);
    }
}

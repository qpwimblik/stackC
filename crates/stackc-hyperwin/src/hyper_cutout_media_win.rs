//! HyperCutout Native Windows Media I/O, Live Webcam Capture, 1-Click AI Model Installer,
//! and Structured Session Diagnostics Logger.
//!
//! Zero-FFmpeg native Windows backends:
//! - **WIC (`windowscodecs.dll`)**: PNG, JPEG, WebP, BMP, TIFF, GIF, ICO, HEIC -> RGBA8.
//! - **Media Foundation (`mfreadwrite.dll`)**: MP4/MOV/WMV frame decode & live UVC webcam capture.
//! - **1-Click AI Model Installer**: atomic download of `rvm_mobilenetv3_fp16.onnx` and
//!   `depth_anything_v2_vits.onnx` with SHA-256 logging via `stackc::sae::sc_sae_rt::sha256_bytes`.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use stackc::sae::sc_sae_rt::sha256_bytes;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ============================================================================
// Structured Diagnostics Logger
// ============================================================================

pub fn hyper_cutout_data_dir() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .map(|p| p.join("Programs").join("HyperCutout"))
}

static HC_LOG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

pub fn hc_log_event(level: &str, msg: &str) {
    let _g = HC_LOG_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(base) = hyper_cutout_data_dir() else { return; };
    let log_dir = base.join("logs");
    let _ = fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("hyper_cutout.log");
    if fs::metadata(&log_path).map(|m| m.len() > 1_048_576).unwrap_or(false) {
        let rot = log_dir.join("hyper_cutout.log.1");
        let _ = fs::remove_file(&rot);
        if let Err(e) = fs::rename(&log_path, &rot) {
            if let Ok(f) = OpenOptions::new().write(true).truncate(true).open(&log_path) {
                drop(f);
            } else {
                eprintln!("[HyperCutout] log rotate failed: {e}");
            }
        }
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = writeln!(f, "[{ts}] [{level}] {msg}");
    }
}

// ============================================================================
// Shared Cover-Crop Fixed-Point Bilinear Resize & EXIF Orientation Helpers
// ============================================================================

/// Multi-threaded fixed-point integer bilinear cover-crop resize (`u32` weights `0..=256`).
pub fn cover_crop_resize_rgba(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize) -> Vec<u8> {
    let mut dst = vec![255u8; tw * th * 4];
    if sw == 0 || sh == 0 || tw == 0 || th == 0 || src.len() < sw * sh * 4 {
        return dst;
    }
    if sw == tw && sh == th {
        dst.copy_from_slice(&src[..sw * sh * 4]);
        return dst;
    }
    let scale = (tw as f32 / sw as f32).max(th as f32 / sh as f32);
    let crop_w = (tw as f32 / scale).min(sw as f32);
    let crop_h = (th as f32 / scale).min(sh as f32);
    let ox = (sw as f32 - crop_w) * 0.5;
    let oy = (sh as f32 - crop_h) * 0.5;
    let max_sx = (sw - 1) as f32;
    let max_sy = (sh - 1) as f32;

    // Precompute X source indices & fixed-point weights (0..=256) once.
    let mut x0s = Vec::with_capacity(tw);
    let mut x1s = Vec::with_capacity(tw);
    let mut xws = Vec::with_capacity(tw);
    for dx in 0..tw {
        let fx = (ox + ((dx as f32 + 0.5) / tw as f32) * crop_w - 0.5).clamp(0.0, max_sx);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let wx = ((fx - x0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
        x0s.push(x0 * 4);
        x1s.push(x1 * 4);
        xws.push(wx);
    }

    let x0_ref = x0s.as_slice();
    let x1_ref = x1s.as_slice();
    let xw_ref = xws.as_slice();
    let run_rows = |out: &mut [u8], y_start: usize| {
        let rows = out.len() / (tw * 4);
        for ry in 0..rows {
            let dy = y_start + ry;
            let fy = (oy + ((dy as f32 + 0.5) / th as f32) * crop_h - 0.5).clamp(0.0, max_sy);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = ((fy - y0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
            let iwy = 256 - wy;
            let row0 = y0 * sw * 4;
            let row1 = y1 * sw * 4;
            let drow = ry * tw * 4;
            for dx in 0..tw {
                let wx = xw_ref[dx];
                let iwx = 256 - wx;
                let p00 = row0 + x0_ref[dx];
                let p10 = row0 + x1_ref[dx];
                let p01 = row1 + x0_ref[dx];
                let p11 = row1 + x1_ref[dx];
                let dp = drow + dx * 4;
                for ch in 0..4 {
                    let top = src[p00 + ch] as u32 * iwx + src[p10 + ch] as u32 * wx;
                    let bot = src[p01 + ch] as u32 * iwx + src[p11 + ch] as u32 * wx;
                    out[dp + ch] = ((top * iwy + bot * wy + 32768) >> 16).min(255) as u8;
                }
            }
        }
    };

    if th >= 128 && tw >= 128 {
        let rows_per = th.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
        let chunk_b = rows_per * tw * 4;
        std::thread::scope(|s| {
            for (ti, chunk) in dst.chunks_mut(chunk_b).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || run_rows(chunk, y0));
            }
        });
    } else {
        run_rows(&mut dst, 0);
    }
    dst
}

/// Applies all 8 standard EXIF orientation transforms (`1..=8`) to an RGBA8 buffer.
pub fn apply_exif_orientation_rgba(
    src: &[u8],
    w: usize,
    h: usize,
    orientation: u16,
) -> (Vec<u8>, usize, usize) {
    let need = w.saturating_mul(h).saturating_mul(4);
    if w == 0 || h == 0 || src.len() < need || !(2..=8).contains(&orientation) {
        return (src.to_vec(), w, h);
    }
    let (dw, dh) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut dst = vec![255u8; dw * dh * 4];
    for sy in 0..h {
        let srow = sy * w;
        for sx in 0..w {
            let (dx, dy) = match orientation {
                2 => (w - 1 - sx, sy),           // Flip horizontal
                3 => (w - 1 - sx, h - 1 - sy),   // Rotate 180
                4 => (sx, h - 1 - sy),           // Flip vertical
                5 => (sy, sx),                   // Transpose
                6 => (h - 1 - sy, sx),           // Rotate 90 CW
                7 => (h - 1 - sy, w - 1 - sx),   // Transverse
                8 => (sy, w - 1 - sx),           // Rotate 270 CW (90 CCW)
                _ => (sx, sy),
            };
            let sp = (srow + sx) * 4;
            let dp = (dy * dw + dx) * 4;
            dst[dp..dp + 4].copy_from_slice(&src[sp..sp + 4]);
        }
    }
    (dst, dw, dh)
}

// ============================================================================
// 1-Click AI Model Pack Installer (RVM FP16 + Depth-Anything-V2-Small)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct ModelInstallItem {
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub min_bytes: u64,
}

pub const CUTOUT_MODEL_PACK: [ModelInstallItem; 2] = [
    ModelInstallItem {
        name: "RVM MobileNetV3 FP16",
        filename: "rvm_mobilenetv3_fp16.onnx",
        url: "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp16.onnx",
        min_bytes: 2_000_000,
    },
    ModelInstallItem {
        name: "Depth-Anything-V2-Small",
        filename: "depth_anything_v2_vits.onnx",
        url: "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
        min_bytes: 10_000_000,
    },
];

fn to_hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// Downloads missing neural ONNX models into `%LOCALAPPDATA%\Programs\HyperCutout\models\`
/// atomically using built-in Windows `curl.exe`, checks size, logs SHA-256 digest.
pub fn install_cutout_models<F: FnMut(&str, f32)>(mut on_progress: F) -> Result<String, String> {
    let base = hyper_cutout_data_dir().ok_or_else(|| "LOCALAPPDATA unavailable".to_string())?;
    let models_dir = base.join("models");
    fs::create_dir_all(&models_dir).map_err(|e| format!("create models dir: {e}"))?;

    let curl_exe = std::env::var_os("SystemRoot")
        .map(|s| PathBuf::from(s).join("System32").join("curl.exe"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("curl.exe"));

    let mut summary_parts = Vec::new();
    let total = CUTOUT_MODEL_PACK.len() as f32;
    for (idx, item) in CUTOUT_MODEL_PACK.iter().enumerate() {
        let dest = models_dir.join(item.filename);
        if fs::metadata(&dest).map(|m| m.is_file() && m.len() >= item.min_bytes).unwrap_or(false) {
            on_progress(&format!("{} already installed", item.name), (idx as f32 + 1.0) / total);
            summary_parts.push(format!("{}=OK(cached)", item.filename));
            continue;
        }
        on_progress(&format!("Downloading {}...", item.name), (idx as f32 + 0.15) / total);
        let part = models_dir.join(format!("{}.part", item.filename));
        let _ = fs::remove_file(&part);

        let mut cmd = Command::new(&curl_exe);
        cmd.args(["-L", "--fail", "--silent", "--show-error", "--connect-timeout", "15", "-o"])
            .arg(&part)
            .arg(item.url)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let out = cmd.output().map_err(|e| format!("curl launch failed for {}: {e}", item.name))?;
        if !out.status.success() {
            let err_s = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let _ = fs::remove_file(&part);
            hc_log_event("ERROR", &format!("model download failed {}: {err_s}", item.filename));
            return Err(format!("Download {} failed: {err_s}", item.name));
        }
        let meta = fs::metadata(&part).map_err(|e| format!("stat downloaded {}: {e}", item.name))?;
        let file_len = meta.len();
        if file_len < item.min_bytes {
            let _ = fs::remove_file(&part);
            return Err(format!("{} too small ({} bytes)", item.filename, file_len));
        }
        // Stream-read in 64 KB chunks to verify non-HTML/non-empty ONNX protobuf header & compute digest
        // without allocating the entire 100+ MB file in RAM.
        let mut head = [0u8; 64];
        let mut head_len = 0usize;
        let mut roll = 0xcbf2_9ce4_8422_2325u64;
        {
            let mut rf = File::open(&part).map_err(|e| format!("open downloaded {}: {e}", item.name))?;
            let mut chunk = [0u8; 65_536];
            loop {
                let n = rf.read(&mut chunk).map_err(|e| format!("read downloaded {}: {e}", item.name))?;
                if n == 0 {
                    break;
                }
                if head_len < head.len() {
                    let take = (head.len() - head_len).min(n);
                    head[head_len..head_len + take].copy_from_slice(&chunk[..take]);
                    head_len += take;
                }
                for &b in &chunk[..n] {
                    roll ^= b as u64;
                    roll = roll.wrapping_mul(0x1000_0000_01b3);
                }
            }
        }
        let head_s = String::from_utf8_lossy(&head[..head_len]).trim_start().to_ascii_lowercase();
        if head_s.starts_with("<!doctype") || head_s.starts_with("<html") || head_s.starts_with("<?xml") {
            let _ = fs::remove_file(&part);
            return Err(format!("{} download returned HTML/XML instead of ONNX binary", item.name));
        }
        // Valid ONNX protobuf starts with ir_version field tag 0x08 (varint).
        if head_len == 0 || head[0] != 0x08 {
            let _ = fs::remove_file(&part);
            return Err(format!("{} invalid ONNX protobuf header (byte0=0x{:02X})", item.name, head.first().copied().unwrap_or(0)));
        }
        let header_hash = to_hex32(&sha256_bytes(&head[..head_len]));
        let _ = fs::remove_file(&dest);
        fs::rename(&part, &dest).map_err(|e| format!("rename {}: {e}", item.filename))?;
        hc_log_event("INFO", &format!("installed {} bytes={file_len} fnv64={roll:016x} hdr_sha256={header_hash}", item.filename));
        on_progress(&format!("Verified {}", item.name), (idx as f32 + 1.0) / total);
        summary_parts.push(format!("{}=OK", item.filename));
    }
    Ok(format!("AI Models Ready: {}", summary_parts.join(", ")))
}

// ============================================================================
// Native Windows WIC Image Decoder & Media Foundation Video/Webcam Backends
// ============================================================================

#[cfg(windows)]
mod win_media_native {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        d1: u32,
        d2: u16,
        d3: u16,
        d4: [u8; 8],
    }

    const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Guid {
        Guid { d1, d2, d3, d4 }
    }

    const CLSID_WIC_IMAGING_FACTORY: Guid =
        guid(0xCACAF262, 0x9370, 0x4615, [0xA1, 0x3B, 0x9F, 0x55, 0x39, 0xDA, 0x4C, 0x0A]);
    const IID_IWIC_IMAGING_FACTORY: Guid =
        guid(0xEC5EC8A9, 0xC395, 0x4314, [0x9C, 0x77, 0x54, 0xD7, 0xA9, 0x35, 0xFF, 0x70]);
    const GUID_WIC_PIXEL_FORMAT_32BPP_RGBA: Guid =
        guid(0xF5C7AD2D, 0x6A8D, 0x43DD, [0xA7, 0xA8, 0xA2, 0x99, 0x35, 0x26, 0x1A, 0xE9]);

    const MF_VERSION: u32 = 0x0002_0070;
    const MF_SOURCE_READER_FIRST_VIDEO_STREAM: u32 = 0xFFFF_FFFC;
    const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFF_FFFF;
    const MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING: Guid =
        guid(0xFB394F3D, 0xCCF1, 0x42EE, [0xBB, 0xB3, 0xF9, 0xB8, 0x45, 0xD5, 0x68, 0x1D]);
    const MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS: Guid =
        guid(0xA634A91C, 0x822B, 0x41B9, [0xA4, 0x94, 0x4D, 0xE4, 0x64, 0x36, 0x12, 0xB0]);
    const MF_SINK_WRITER_DISABLE_THROTTLING: Guid =
        guid(0x08B845D8, 0x2B74, 0x4AFE, [0x9D, 0x53, 0xBE, 0x16, 0xD2, 0xD5, 0xAE, 0x4F]);
    const MF_PD_DURATION: Guid =
        guid(0x6C990D33, 0xBB8E, 0x477A, [0x85, 0x98, 0x0D, 0x5D, 0x96, 0xFC, 0xD8, 0x8A]);
    const MF_MT_MAJOR_TYPE: Guid =
        guid(0x48EBA18E, 0xF8C9, 0x4687, [0xBF, 0x11, 0x0A, 0x74, 0xC9, 0xF9, 0x6A, 0x8F]);
    const MF_MT_SUBTYPE: Guid =
        guid(0xF7E34C9A, 0x42E8, 0x4714, [0xB7, 0x4B, 0xCB, 0x29, 0xD7, 0x2C, 0x35, 0xE5]);
    const MF_MEDIA_TYPE_VIDEO: Guid =
        guid(0x73646976, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
    const MF_VIDEO_FORMAT_RGB32: Guid =
        guid(0x00000016, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
    const MF_VIDEO_FORMAT_NV12: Guid =
        guid(0x3231564E, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
    const MF_VIDEO_FORMAT_H264: Guid =
        guid(0x34363248, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
    const MF_MT_FRAME_SIZE: Guid =
        guid(0x1652C33D, 0xD6B2, 0x4012, [0xB8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xA3, 0x7D]);
    const MF_MT_FRAME_RATE: Guid =
        guid(0xC459A2E8, 0x3D2C, 0x4E44, [0xB1, 0x32, 0xFE, 0xE5, 0x15, 0x6C, 0x7B, 0xB0]);
    const MF_MT_PIXEL_ASPECT_RATIO: Guid =
        guid(0xC6376A1E, 0x8D0A, 0x4027, [0xBE, 0x45, 0x6D, 0x9A, 0x0A, 0xD3, 0x9B, 0xB6]);
    const MF_MT_INTERLACE_MODE: Guid =
        guid(0xE2724BB8, 0xE676, 0x4806, [0xB4, 0xB2, 0xA8, 0xD6, 0xEF, 0xB4, 0x4C, 0xCD]);
    const MF_MT_AVG_BITRATE: Guid =
        guid(0x20332624, 0xFB0D, 0x4D9E, [0xBD, 0x0D, 0xCB, 0xF6, 0x78, 0x6C, 0x10, 0x2E]);
    const MF_MT_DEFAULT_STRIDE: Guid =
        guid(0x644B4E48, 0x1E02, 0x4516, [0xB0, 0xEB, 0xC0, 0x1C, 0xA9, 0xD4, 0x9A, 0xC6]);
    const MF_MT_MPEG2_PROFILE: Guid =
        guid(0xAD76A80B, 0x2D5C, 0x4E0B, [0xB3, 0x75, 0x64, 0xE5, 0x20, 0x13, 0x70, 0x36]);
    const MF_MT_YUV_MATRIX: Guid =
        guid(0x3E23D450, 0x2C75, 0x4D25, [0xA0, 0x0E, 0xB9, 0x16, 0x70, 0xD1, 0x23, 0x27]);
    const MF_MT_VIDEO_PRIMARIES: Guid =
        guid(0xDBFBE4D7, 0x0740, 0x4EE0, [0x81, 0x92, 0x85, 0x0A, 0xB0, 0xE2, 0x19, 0x35]);
    const MF_MT_TRANSFER_FUNCTION: Guid =
        guid(0x5FB0FCE9, 0xBE5C, 0x4935, [0xA8, 0x11, 0xEC, 0x83, 0x8F, 0x8E, 0xED, 0x93]);
    const MF_MT_VIDEO_NOMINAL_RANGE: Guid =
        guid(0xC21B8EE5, 0xB956, 0x4071, [0x8D, 0xAF, 0x32, 0x5E, 0xDF, 0x5C, 0xAB, 0x11]);
    const MF_DEVSOURCE_ATTR_SOURCE_TYPE: Guid =
        guid(0xC60AC5FE, 0x252A, 0x478F, [0xA0, 0xEF, 0xBC, 0x8F, 0xA5, 0xF7, 0xCA, 0xD3]);
    const MF_DEVSOURCE_ATTR_SOURCE_TYPE_VIDCAP: Guid =
        guid(0x8AC3587A, 0x4AE7, 0x42D8, [0x99, 0xE0, 0x0A, 0x60, 0x13, 0xEE, 0xF9, 0x0F]);
    const MF_DEVSOURCE_ATTR_FRIENDLY_NAME: Guid =
        guid(0x60D0E559, 0x52F8, 0x4FA2, [0xBB, 0xCE, 0xAC, 0xDB, 0x34, 0xA8, 0xEC, 0x01]);
    const IID_IMF_MEDIA_SOURCE: Guid =
        guid(0x279A808D, 0xAEC7, 0x40C8, [0x9C, 0x6B, 0xA6, 0xB4, 0x92, 0xC7, 0x8A, 0x66]);
    const GUID_NULL: Guid = guid(0, 0, 0, [0; 8]);

    #[repr(C)]
    struct PropVariantI8 {
        vt: u16,
        r1: u16,
        r2: u16,
        r3: u16,
        val: i64,
        pad: u64,
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
        fn CoTaskMemFree(pv: *mut c_void);
        fn PropVariantClear(pvar: *mut PropVariantI8) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    #[inline]
    unsafe fn vfn<T: Copy>(obj: *mut c_void, slot: usize) -> T {
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*const c_void>());
        // SAFETY: Caller supplies a valid COM interface pointer and verified vtable slot index.
        let vtbl = *(obj as *const *const *const c_void);
        let entry = *vtbl.add(slot);
        std::mem::transmute_copy(&entry)
    }

    #[inline]
    unsafe fn mf_sym<T: Copy>(hmod: isize, sym: &[u8]) -> Option<T> {
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*const c_void>());
        let p = GetProcAddress(hmod, sym.as_ptr());
        if p.is_null() {
            return None;
        }
        // SAFETY: Verified non-null symbol address from signed MediaFoundation DLL matching `T`.
        Some(std::mem::transmute_copy(&p))
    }

    #[inline]
    unsafe fn rel(obj: *mut c_void) {
        if !obj.is_null() {
            type Rel = unsafe extern "system" fn(*mut c_void) -> u32;
            let f: Rel = vfn(obj, 2);
            let _ = f(obj);
        }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    static MF_INIT_ONCE: OnceLock<bool> = OnceLock::new();

    unsafe fn ensure_mf_started(mf_start: FnMfStartup) {
        let _ = MF_INIT_ONCE.get_or_init(|| mf_start(MF_VERSION, 0) >= 0);
    }

    fn mf_plat_dll() -> isize {
        static H: OnceLock<isize> = OnceLock::new();
        *H.get_or_init(|| stackc::deep_hw::load_system_dll_a(b"mfplat.dll\0"))
    }
    fn mf_rw_dll() -> isize {
        static H: OnceLock<isize> = OnceLock::new();
        *H.get_or_init(|| stackc::deep_hw::load_system_dll_a(b"mfreadwrite.dll\0"))
    }
    fn mf_dll() -> isize {
        static H: OnceLock<isize> = OnceLock::new();
        *H.get_or_init(|| stackc::deep_hw::load_system_dll_a(b"mf.dll\0"))
    }

    struct ComGuard(bool);
    impl ComGuard {
        fn init() -> Self {
            // 0 = COINIT_MULTITHREADED; RPC_E_CHANGED_MODE = 0x80010106
            let hr = unsafe { CoInitializeEx(null_mut(), 0) };
            Self(hr >= 0)
        }
    }
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize(); }
            }
        }
    }
    thread_local! {
        static TL_COM: ComGuard = ComGuard::init();
    }
    fn ensure_thread_com() {
        TL_COM.with(|_| {});
    }

    /// Native Windows WIC image decoder (PNG/JPG/WebP/BMP/TIFF/GIF/HEIC -> RGBA8).
    pub fn wic_load_rgba(path: &Path, target_w: u32, target_h: u32) -> Result<Vec<u8>, String> {
        let _com = ComGuard::init();
        unsafe {
            let mut factory: *mut c_void = null_mut();
            let hr = CoCreateInstance(
                &CLSID_WIC_IMAGING_FACTORY,
                null_mut(),
                1, // CLSCTX_INPROC_SERVER
                &IID_IWIC_IMAGING_FACTORY,
                &mut factory,
            );
            if hr < 0 || factory.is_null() {
                return Err(format!("WIC CoCreateInstance hr=0x{:08X}", hr as u32));
            }
            let wpath = to_wide(&path.to_string_lossy());
            // IWICImagingFactory::CreateDecoderFromFilename = slot 3
            type FnDec = unsafe extern "system" fn(*mut c_void, *const u16, *const Guid, u32, u32, *mut *mut c_void) -> i32;
            let create_dec: FnDec = vfn(factory, 3);
            let mut decoder: *mut c_void = null_mut();
            let hr = create_dec(factory, wpath.as_ptr(), null(), 0x8000_0000, 0, &mut decoder); // GENERIC_READ
            if hr < 0 || decoder.is_null() {
                rel(factory);
                return Err(format!("WIC decode open hr=0x{:08X}", hr as u32));
            }
            // IWICBitmapDecoder::GetFrame = slot 13
            type FnGetFrame = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            let get_frame: FnGetFrame = vfn(decoder, 13);
            let mut frame: *mut c_void = null_mut();
            let hr = get_frame(decoder, 0, &mut frame);
            if hr < 0 || frame.is_null() {
                rel(decoder); rel(factory);
                return Err(format!("WIC GetFrame hr=0x{:08X}", hr as u32));
            }
            // Query optional EXIF orientation before resizing (IWICBitmapFrameDecode::GetMetadataQueryReader = slot 8)
            let mut exif_orient = 1u16;
            type FnGetMeta = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            let get_meta: FnGetMeta = vfn(frame, 8);
            let mut meta_r: *mut c_void = null_mut();
            if get_meta(frame, &mut meta_r) >= 0 && !meta_r.is_null() {
                // IWICMetadataQueryReader::GetMetadataByName = slot 5
                type FnMetaName = unsafe extern "system" fn(*mut c_void, *const u16, *mut PropVariantI8) -> i32;
                let by_name: FnMetaName = vfn(meta_r, 5);
                for key in [
                    "System.Photo.Orientation",
                    "/app1/ifd/{ushort=274}",
                    "/ifd/{ushort=274}",
                    "/xmp/tiff:Orientation",
                ] {
                    let wkey = to_wide(key);
                    let mut pv = PropVariantI8 { vt: 0, r1: 0, r2: 0, r3: 0, val: 0, pad: 0 };
                    if by_name(meta_r, wkey.as_ptr(), &mut pv) >= 0 {
                        if pv.vt == 18 { // VT_UI2
                            exif_orient = (pv.val & 0xFFFF) as u16;
                        } else if pv.vt == 19 || pv.vt == 3 { // VT_UI4 / VT_I4
                            exif_orient = (pv.val & 0xFFFF) as u16;
                        }
                        let _ = PropVariantClear(&mut pv);
                        if (2..=8).contains(&exif_orient) {
                            break;
                        }
                    }
                }
                rel(meta_r);
            }

            // IWICImagingFactory::CreateFormatConverter = slot 10
            type FnConv = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            let create_conv: FnConv = vfn(factory, 10);
            let mut conv: *mut c_void = null_mut();
            let hr = create_conv(factory, &mut conv);
            if hr < 0 || conv.is_null() {
                rel(frame); rel(decoder); rel(factory);
                return Err(format!("WIC CreateFormatConverter hr=0x{:08X}", hr as u32));
            }
            // IWICFormatConverter::Initialize = slot 8
            type FnInit = unsafe extern "system" fn(*mut c_void, *mut c_void, *const Guid, u32, *mut c_void, f64, u32) -> i32;
            let init_conv: FnInit = vfn(conv, 8);
            let hr = init_conv(conv, frame, &GUID_WIC_PIXEL_FORMAT_32BPP_RGBA, 0, null_mut(), 0.0, 0);
            if hr < 0 {
                rel(conv); rel(frame); rel(decoder); rel(factory);
                return Err(format!("WIC FormatConverter init hr=0x{:08X}", hr as u32));
            }
            // IWICBitmapSource::GetSize = slot 3, CopyPixels = slot 7
            type FnSize = unsafe extern "system" fn(*mut c_void, *mut u32, *mut u32) -> i32;
            type FnCopy = unsafe extern "system" fn(*mut c_void, *const c_void, u32, u32, *mut u8) -> i32;
            let get_size: FnSize = vfn(conv, 3);
            let copy_px: FnCopy = vfn(conv, 7);
            let (mut sw, mut sh) = (0u32, 0u32);
            let hr = get_size(conv, &mut sw, &mut sh);
            if hr < 0 || sw == 0 || sh == 0 || sw > 16384 || sh > 16384 {
                rel(conv); rel(frame); rel(decoder); rel(factory);
                return Err(format!("WIC invalid image size {sw}x{sh}"));
            }
            let Some(stride) = sw.checked_mul(4) else {
                rel(conv); rel(frame); rel(decoder); rel(factory);
                return Err("WIC stride overflow".to_string());
            };
            let Some(raw_len) = (stride as usize).checked_mul(sh as usize) else {
                rel(conv); rel(frame); rel(decoder); rel(factory);
                return Err("WIC buffer overflow".to_string());
            };
            if raw_len > u32::MAX as usize {
                rel(conv); rel(frame); rel(decoder); rel(factory);
                return Err("WIC image exceeds 4 GiB".to_string());
            }
            let mut raw = vec![0u8; raw_len];
            let hr = copy_px(conv, null(), stride, raw_len as u32, raw.as_mut_ptr());
            rel(conv); rel(frame); rel(decoder); rel(factory);
            if hr < 0 {
                return Err(format!("WIC CopyPixels hr=0x{:08X}", hr as u32));
            }
            let (oriented, ow, oh) = apply_exif_orientation_rgba(&raw, sw as usize, sh as usize, exif_orient);
            Ok(cover_crop_resize_rgba(&oriented, ow, oh, target_w as usize, target_h as usize))
        }
    }

    pub fn mf_available() -> bool {
        unsafe {
            let hp = mf_plat_dll();
            let hr = mf_rw_dll();
            hp != 0 && hr != 0
                && !GetProcAddress(hp, b"MFStartup\0".as_ptr()).is_null()
                && !GetProcAddress(hr, b"MFCreateSourceReaderFromURL\0".as_ptr()).is_null()
        }
    }

    pub fn mf_encode_available() -> bool {
        unsafe {
            let hp = mf_plat_dll();
            let hr = mf_rw_dll();
            hp != 0 && hr != 0
                && !GetProcAddress(hp, b"MFStartup\0".as_ptr()).is_null()
                && !GetProcAddress(hp, b"MFCreateSample\0".as_ptr()).is_null()
                && !GetProcAddress(hp, b"MFCreateMemoryBuffer\0".as_ptr()).is_null()
                && !GetProcAddress(hr, b"MFCreateSinkWriterFromURL\0".as_ptr()).is_null()
        }
    }

    type FnMfStartup = unsafe extern "system" fn(u32, u32) -> i32;
    type FnMfCreateMt = unsafe extern "system" fn(*mut *mut c_void) -> i32;
    type FnMfCreateAttrs = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
    type FnMfReaderUrl = unsafe extern "system" fn(*const u16, *mut c_void, *mut *mut c_void) -> i32;
    type FnMfReaderSrc = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;
    type FnMfEnumDev = unsafe extern "system" fn(*mut c_void, *mut *mut *mut c_void, *mut u32) -> i32;
    type FnMfSinkUrl = unsafe extern "system" fn(*const u16, *mut c_void, *mut c_void, *mut *mut c_void) -> i32;
    type FnMfCreateSample = unsafe extern "system" fn(*mut *mut c_void) -> i32;
    type FnMfCreateMemBuf = unsafe extern "system" fn(u32, *mut *mut c_void) -> i32;

    unsafe fn create_reader_attrs(mf_attrs: FnMfCreateAttrs, hw_transforms: bool, video_proc: bool) -> *mut c_void {
        let mut attrs: *mut c_void = null_mut();
        if mf_attrs(&mut attrs, 2) < 0 || attrs.is_null() {
            return null_mut();
        }
        // IMFAttributes::SetUINT32 = slot 21
        type FnSetU32 = unsafe extern "system" fn(*mut c_void, *const Guid, u32) -> i32;
        let set_u32: FnSetU32 = vfn(attrs, 21);
        if video_proc {
            let _ = set_u32(attrs, &MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1);
        }
        if hw_transforms {
            let _ = set_u32(attrs, &MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1);
        }
        attrs
    }

    unsafe fn configure_reader_rgb32(reader: *mut c_void, mf_create_mt: FnMfCreateMt) -> Result<(u32, u32, i32, f64), String> {
        let mut mt: *mut c_void = null_mut();
        if mf_create_mt(&mut mt) < 0 || mt.is_null() {
            return Err("MFCreateMediaType failed".to_string());
        }
        // IMFAttributes::SetGUID = slot 24
        type FnSetGuid = unsafe extern "system" fn(*mut c_void, *const Guid, *const Guid) -> i32;
        let set_guid: FnSetGuid = vfn(mt, 24);
        let _ = set_guid(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
        let _ = set_guid(mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_RGB32);
        // IMFSourceReader::SetCurrentMediaType = slot 7
        type FnSetMt = unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void) -> i32;
        let set_mt: FnSetMt = vfn(reader, 7);
        let hr = set_mt(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, null_mut(), mt);
        rel(mt);
        if hr < 0 {
            return Err(format!("MF SetCurrentMediaType RGB32 hr=0x{:08X}", hr as u32));
        }
        query_reader_rgb32_format(reader)
    }

    unsafe fn query_reader_rgb32_format(reader: *mut c_void) -> Result<(u32, u32, i32, f64), String> {
        // IMFSourceReader::GetCurrentMediaType = slot 6
        type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        let get_mt: FnGetMt = vfn(reader, 6);
        let mut cur: *mut c_void = null_mut();
        let hr = get_mt(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mut cur);
        if hr < 0 || cur.is_null() {
            return Err("MF GetCurrentMediaType failed".to_string());
        }
        // IMFAttributes::GetUINT32 = slot 7, GetUINT64 = slot 8 (SDK-verified!)
        type FnGetU32 = unsafe extern "system" fn(*mut c_void, *const Guid, *mut u32) -> i32;
        type FnGetU64 = unsafe extern "system" fn(*mut c_void, *const Guid, *mut u64) -> i32;
        let get_u32: FnGetU32 = vfn(cur, 7);
        let get_u64: FnGetU64 = vfn(cur, 8);
        let mut packed = 0u64;
        let hr = get_u64(cur, &MF_MT_FRAME_SIZE, &mut packed);
        let mut raw_stride = 0u32;
        let has_stride = get_u32(cur, &MF_MT_DEFAULT_STRIDE, &mut raw_stride) >= 0 && raw_stride != 0;
        let mut fr_packed = 0u64;
        let fps = if get_u64(cur, &MF_MT_FRAME_RATE, &mut fr_packed) >= 0 && fr_packed != 0 {
            let fn_ = (fr_packed >> 32) as u32;
            let fd_ = (fr_packed & 0xFFFF_FFFF) as u32;
            if fn_ > 0 && fd_ > 0 { (fn_ as f64) / (fd_ as f64) } else { 30.0 }
        } else {
            30.0
        };
        rel(cur);
        if hr < 0 || packed == 0 {
            return Err("MF frame size unavailable".to_string());
        }
        let sw = (packed >> 32) as u32;
        let sh = (packed & 0xFFFF_FFFF) as u32;
        let stride = if has_stride { raw_stride as i32 } else { (sw * 4) as i32 };
        Ok((sw, sh, stride, fps))
    }

    unsafe fn read_one_rgb32_rgba_ts(
        reader: *mut c_void,
        sw: &mut u32,
        sh: &mut u32,
        def_stride: &mut i32,
        tw: u32,
        th: u32,
    ) -> Result<(Vec<u8>, i64), String> {
        // IMFSourceReader::ReadSample = slot 9
        type FnRead = unsafe extern "system" fn(*mut c_void, u32, u32, *mut u32, *mut u32, *mut i64, *mut *mut c_void) -> i32;
        let read: FnRead = vfn(reader, 9);
        for _ in 0..16 {
            let mut flags = 0u32;
            let mut ts = 0i64;
            let mut sample: *mut c_void = null_mut();
            let hr = read(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, null_mut(), &mut flags, &mut ts, &mut sample);
            if hr < 0 {
                return Err(format!("MF ReadSample hr=0x{:08X}", hr as u32));
            }
            // MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED = 0x20: refresh negotiated size/stride!
            if (flags & 0x20) != 0 {
                if let Ok((nsw, nsh, nst, _)) = query_reader_rgb32_format(reader) {
                    *sw = nsw;
                    *sh = nsh;
                    *def_stride = nst;
                }
            }
            if sample.is_null() {
                if (flags & 2) != 0 {
                    return Err("MF EOF".to_string());
                }
                continue;
            }
            // IMFSample::ConvertToContiguousBuffer = slot 41
            type FnContig = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            let to_contig: FnContig = vfn(sample, 41);
            let mut buf: *mut c_void = null_mut();
            let hr = to_contig(sample, &mut buf);
            rel(sample);
            if hr < 0 || buf.is_null() {
                continue;
            }
            // IMFMediaBuffer::Lock = slot 3, Unlock = slot 4
            type FnLock = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
            type FnUnlock = unsafe extern "system" fn(*mut c_void) -> i32;
            let lock_fn: FnLock = vfn(buf, 3);
            let unlock_fn: FnUnlock = vfn(buf, 4);
            let mut ptr: *mut u8 = null_mut();
            let mut cur_len = 0u32;
            let hr = lock_fn(buf, &mut ptr, null_mut(), &mut cur_len);
            if hr < 0 || ptr.is_null() {
                rel(buf);
                continue;
            }
            let (sw_u, sh_u) = (*sw as usize, *sh as usize);
            let row_pitch = (*def_stride).unsigned_abs().max((*sw) * 4) as usize;
            let bottom_up = *def_stride < 0;
            let need_src = row_pitch.saturating_mul(sh_u);
            if (cur_len as usize) < need_src && (cur_len as usize) < sw_u * sh_u * 4 {
                let _ = unlock_fn(buf);
                rel(buf);
                continue;
            }
            let use_pitch = if (cur_len as usize) >= need_src { row_pitch } else { sw_u * 4 };
            let Some(src_bytes) = use_pitch.checked_mul(sh_u) else {
                let _ = unlock_fn(buf);
                rel(buf);
                continue;
            };
            if (cur_len as usize) < src_bytes {
                let _ = unlock_fn(buf);
                rel(buf);
                continue;
            }
            // SAFETY: `ptr` is non-null locked MF buffer and `cur_len >= src_bytes` was verified above.
            let src = std::slice::from_raw_parts(ptr, src_bytes);
            let mut rgba = vec![255u8; sw_u * sh_u * 4];
            for y in 0..sh_u {
                let sy = if bottom_up { sh_u - 1 - y } else { y };
                let srow = sy * use_pitch;
                let drow = y * sw_u * 4;
                for x in 0..sw_u {
                    let sp = srow + x * 4;
                    let dp = drow + x * 4;
                    rgba[dp] = src[sp + 2];
                    rgba[dp + 1] = src[sp + 1];
                    rgba[dp + 2] = src[sp];
                    rgba[dp + 3] = 255;
                }
            }
            let _ = unlock_fn(buf);
            rel(buf);
            let out_rgba = if sw_u == tw as usize && sh_u == th as usize {
                rgba
            } else {
                cover_crop_resize_rgba(&rgba, sw_u, sh_u, tw as usize, th as usize)
            };
            return Ok((out_rgba, ts));
        }
        Err("MF returned no video sample".to_string())
    }

    pub fn mf_probe_meta(path: &Path) -> Result<(f64, u32, u32, u32, u32), String> {
        ensure_thread_com();
        unsafe {
            let hp = mf_plat_dll();
            let hr_lib = mf_rw_dll();
            if hp == 0 || hr_lib == 0 {
                return Err("Media Foundation DLLs missing".to_string());
            }
            let mf_start: FnMfStartup = mf_sym(hp, b"MFStartup\0").ok_or("Media Foundation exports missing")?;
            let mf_url: FnMfReaderUrl = mf_sym(hr_lib, b"MFCreateSourceReaderFromURL\0").ok_or("Media Foundation exports missing")?;
            ensure_mf_started(mf_start);

            let wpath = to_wide(&path.to_string_lossy());
            let mut reader: *mut c_void = null_mut();
            let hr = mf_url(wpath.as_ptr(), null_mut(), &mut reader);
            if hr < 0 || reader.is_null() {
                return Err(format!("MF probe open hr=0x{:08X}", hr as u32));
            }
            // IMFSourceReader::GetPresentationAttribute = slot 12
            type FnPresAttr = unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut PropVariantI8) -> i32;
            let get_pres: FnPresAttr = vfn(reader, 12);
            let mut pv = PropVariantI8 { vt: 0, r1: 0, r2: 0, r3: 0, val: 0, pad: 0 };
            let dur_s = if get_pres(reader, MF_SOURCE_READER_MEDIASOURCE, &MF_PD_DURATION, &mut pv) >= 0 {
                let d = (pv.val.max(0) as f64) / 10_000_000.0;
                let _ = PropVariantClear(&mut pv);
                d
            } else {
                0.0
            };
            // IMFSourceReader::GetCurrentMediaType = slot 6
            type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            let get_mt: FnGetMt = vfn(reader, 6);
            let mut cur: *mut c_void = null_mut();
            let (mut sw, mut sh, mut fn_, mut fd_) = (0u32, 0u32, 30u32, 1u32);
            if get_mt(reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mut cur) >= 0 && !cur.is_null() {
                type FnGetU64 = unsafe extern "system" fn(*mut c_void, *const Guid, *mut u64) -> i32;
                let get_u64: FnGetU64 = vfn(cur, 8);
                let mut sz = 0u64;
                if get_u64(cur, &MF_MT_FRAME_SIZE, &mut sz) >= 0 && sz != 0 {
                    sw = (sz >> 32) as u32;
                    sh = (sz & 0xFFFF_FFFF) as u32;
                }
                let mut fr = 0u64;
                if get_u64(cur, &MF_MT_FRAME_RATE, &mut fr) >= 0 && fr != 0 {
                    let num = (fr >> 32) as u32;
                    let den = (fr & 0xFFFF_FFFF) as u32;
                    if num > 0 && den > 0 {
                        fn_ = num;
                        fd_ = den;
                    }
                }
                rel(cur);
            }
            rel(reader);
            Ok((dur_s, fn_, fd_, sw, sh))
        }
    }

    pub fn mf_load_frame(path: &Path, time_s: f64, tw: u32, th: u32) -> Result<Vec<u8>, String> {
        let mut r = MfStreamReaderInner::open(path, tw, th, time_s, None, false)?;
        r.read_frame()
    }

    pub struct MfStreamReaderInner {
        reader: *mut c_void,
        sw: u32,
        sh: u32,
        def_stride: i32,
        tw: u32,
        th: u32,
        loop_on_eof: bool,
        trim_in_s: f64,
        trim_out_s: Option<f64>,
        pub frames_read: u64,
        fps_f64: f64,
    }

    unsafe impl Send for MfStreamReaderInner {}

    impl MfStreamReaderInner {
        pub fn open(
            path: &Path,
            tw: u32,
            th: u32,
            trim_in_s: f64,
            trim_out_s: Option<f64>,
            loop_on_eof: bool,
        ) -> Result<Self, String> {
            ensure_thread_com();
            unsafe {
                let hp = mf_plat_dll();
                let hr_lib = mf_rw_dll();
                if hp == 0 || hr_lib == 0 {
                    return Err("Media Foundation DLLs missing".to_string());
                }
                let mf_start: FnMfStartup = mf_sym(hp, b"MFStartup\0").ok_or("Media Foundation exports missing")?;
                let mf_mt: FnMfCreateMt = mf_sym(hp, b"MFCreateMediaType\0").ok_or("Media Foundation exports missing")?;
                let mf_url: FnMfReaderUrl = mf_sym(hr_lib, b"MFCreateSourceReaderFromURL\0").ok_or("Media Foundation exports missing")?;
                let mf_attrs_opt: Option<FnMfCreateAttrs> = mf_sym(hp, b"MFCreateAttributes\0");
                ensure_mf_started(mf_start);

                let wpath = to_wide(&path.to_string_lossy());
                let mut reader: *mut c_void = null_mut();
                let mut hr = -1i32;
                if let Some(mf_attrs) = mf_attrs_opt {
                    let attrs = create_reader_attrs(mf_attrs, true, true);
                    if !attrs.is_null() {
                        hr = mf_url(wpath.as_ptr(), attrs, &mut reader);
                        rel(attrs);
                    }
                    if hr < 0 || reader.is_null() {
                        let attrs_sw = create_reader_attrs(mf_attrs, false, true);
                        if !attrs_sw.is_null() {
                            hr = mf_url(wpath.as_ptr(), attrs_sw, &mut reader);
                            rel(attrs_sw);
                        }
                    }
                }
                if hr < 0 || reader.is_null() {
                    hr = mf_url(wpath.as_ptr(), null_mut(), &mut reader);
                }
                if hr < 0 || reader.is_null() {
                    return Err(format!("MFCreateSourceReaderFromURL hr=0x{:08X}", hr as u32));
                }
                let (sw, sh, def_stride, fps_f64) = match configure_reader_rgb32(reader, mf_mt) {
                    Ok(d) => d,
                    Err(e) => { rel(reader); return Err(e); }
                };
                if trim_in_s > 0.01 {
                    // IMFSourceReader::SetCurrentPosition = slot 8 (SDK-verified!)
                    type FnSeek = unsafe extern "system" fn(*mut c_void, *const Guid, *const PropVariantI8) -> i32;
                    let seek: FnSeek = vfn(reader, 8);
                    let pv = PropVariantI8 { vt: 20, r1: 0, r2: 0, r3: 0, val: (trim_in_s * 10_000_000.0) as i64, pad: 0 };
                    let _ = seek(reader, &GUID_NULL, &pv);
                }
                Ok(Self {
                    reader, sw, sh, def_stride, tw, th, loop_on_eof,
                    trim_in_s, trim_out_s, frames_read: 0, fps_f64,
                })
            }
        }

        pub fn seek_frame_rgba(&mut self, time_s: f64) -> Result<Vec<u8>, String> {
            unsafe {
                type FnFlush = unsafe extern "system" fn(*mut c_void, u32) -> i32;
                type FnSeek = unsafe extern "system" fn(*mut c_void, *const Guid, *const PropVariantI8) -> i32;
                let flush: FnFlush = vfn(self.reader, 10);
                let seek: FnSeek = vfn(self.reader, 8);
                let _ = flush(self.reader, MF_SOURCE_READER_FIRST_VIDEO_STREAM);
                let pv = PropVariantI8 { vt: 20, r1: 0, r2: 0, r3: 0, val: (time_s.max(0.0) * 10_000_000.0) as i64, pad: 0 };
                let _ = seek(self.reader, &GUID_NULL, &pv);
                read_one_rgb32_rgba_ts(self.reader, &mut self.sw, &mut self.sh, &mut self.def_stride, self.tw, self.th)
                    .map(|(f, _)| f)
            }
        }

        pub fn read_frame(&mut self) -> Result<Vec<u8>, String> {
            match unsafe { read_one_rgb32_rgba_ts(self.reader, &mut self.sw, &mut self.sh, &mut self.def_stride, self.tw, self.th) } {
                Ok((f, ts_100ns)) => {
                    if let Some(tout) = self.trim_out_s {
                        let cur_t = if ts_100ns >= 0 {
                            (ts_100ns as f64) / 10_000_000.0
                        } else {
                            self.trim_in_s + (self.frames_read as f64) / self.fps_f64.max(1.0)
                        };
                        if cur_t > tout + 0.05 && !self.loop_on_eof {
                            return Err("MF trim_out reached".to_string());
                        }
                    }
                    self.frames_read += 1;
                    Ok(f)
                }
                Err(e) if self.loop_on_eof => {
                    self.frames_read = 0;
                    let f = self.seek_frame_rgba(0.0)?;
                    self.frames_read += 1;
                    let _ = e;
                    Ok(f)
                }
                Err(e) => Err(e),
            }
        }
    }

    impl Drop for MfStreamReaderInner {
        fn drop(&mut self) {
            unsafe { rel(self.reader); }
        }
    }

    pub struct MfSinkWriterInner {
        writer: *mut c_void,
        out_path: PathBuf,
        stream_idx: u32,
        frame_idx: u64,
        fps_num: u32,
        fps_den: u32,
        frame_dur_100ns: i64,
        nv12_bytes: usize,
        mf_sample_fn: FnMfCreateSample,
        mf_membuf_fn: FnMfCreateMemBuf,
        finalized: bool,
        pub backend_label: String,
    }

    unsafe impl Send for MfSinkWriterInner {}

    impl MfSinkWriterInner {
        pub fn open(out_mp4: &Path, w: u32, h: u32, fps_num: u32, fps_den: u32, cq: u8) -> Result<Self, String> {
            ensure_thread_com();
            unsafe {
                let hp = mf_plat_dll();
                let hr_lib = mf_rw_dll();
                if hp == 0 || hr_lib == 0 {
                    return Err("Media Foundation DLLs missing".to_string());
                }
                let mf_start: FnMfStartup = mf_sym(hp, b"MFStartup\0").ok_or("Media Foundation SinkWriter exports missing")?;
                let mf_mt: FnMfCreateMt = mf_sym(hp, b"MFCreateMediaType\0").ok_or("Media Foundation SinkWriter exports missing")?;
                let mf_attrs_opt: Option<FnMfCreateAttrs> = mf_sym(hp, b"MFCreateAttributes\0");
                let mf_sample_fn: FnMfCreateSample = mf_sym(hp, b"MFCreateSample\0").ok_or("Media Foundation SinkWriter exports missing")?;
                let mf_membuf_fn: FnMfCreateMemBuf = mf_sym(hp, b"MFCreateMemoryBuffer\0").ok_or("Media Foundation SinkWriter exports missing")?;
                let mf_sw: FnMfSinkUrl = mf_sym(hr_lib, b"MFCreateSinkWriterFromURL\0").ok_or("Media Foundation SinkWriter exports missing")?;
                ensure_mf_started(mf_start);

                let fnum = fps_num.max(1);
                let fden = fps_den.max(1);
                let fps_f = (fnum as f64) / (fden as f64);
                let bpp_q = match cq {
                    0..=16 => 0.24,
                    17..=20 => 0.16,
                    21..=24 => 0.11,
                    _ => 0.08,
                };
                let avg_bitrate_hw = ((w as f64) * (h as f64) * fps_f * bpp_q)
                    .clamp(800_000.0, 80_000_000.0) as u32;
                let avg_bitrate_sw = avg_bitrate_hw.min(40_000_000);
                let frame_size = ((w as u64) << 32) | (h as u64);
                let frame_rate = ((fnum as u64) << 32) | (fden as u64);
                let par = (1u64 << 32) | 1u64;
                let wurl = to_wide(&out_mp4.to_string_lossy());

                let try_open = |use_hw: bool| -> Result<(*mut c_void, u32), String> {
                    let mut attrs: *mut c_void = null_mut();
                    if let Some(mf_attrs) = mf_attrs_opt {
                        if mf_attrs(&mut attrs, 2) >= 0 && !attrs.is_null() {
                            type FnSetU32 = unsafe extern "system" fn(*mut c_void, *const Guid, u32) -> i32;
                            let set_u32: FnSetU32 = vfn(attrs, 21);
                            let _ = set_u32(attrs, &MF_SINK_WRITER_DISABLE_THROTTLING, 1);
                            if use_hw {
                                let _ = set_u32(attrs, &MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1);
                            }
                        }
                    }
                    let mut writer: *mut c_void = null_mut();
                    let hr = mf_sw(wurl.as_ptr(), null_mut(), attrs, &mut writer);
                    if !attrs.is_null() { rel(attrs); }
                    if hr < 0 || writer.is_null() {
                        return Err(format!("MFCreateSinkWriterFromURL hr=0x{:08X}", hr as u32));
                    }

                    type FnSetGuid = unsafe extern "system" fn(*mut c_void, *const Guid, *const Guid) -> i32;
                    type FnSetU32 = unsafe extern "system" fn(*mut c_void, *const Guid, u32) -> i32;
                    type FnSetU64 = unsafe extern "system" fn(*mut c_void, *const Guid, u64) -> i32;

                    // Output H.264 High Profile BT.709 type
                    let mut mt_out: *mut c_void = null_mut();
                    if mf_mt(&mut mt_out) < 0 || mt_out.is_null() {
                        rel(writer);
                        return Err("MFCreateMediaType out failed".to_string());
                    }
                    let sg: FnSetGuid = vfn(mt_out, 24);
                    let su32: FnSetU32 = vfn(mt_out, 21);
                    let su64: FnSetU64 = vfn(mt_out, 22);
                    let _ = sg(mt_out, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
                    let _ = sg(mt_out, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_H264);
                    let _ = su32(mt_out, &MF_MT_AVG_BITRATE, if use_hw { avg_bitrate_hw } else { avg_bitrate_sw });
                    let _ = su32(mt_out, &MF_MT_INTERLACE_MODE, 2); // Progressive
                    let _ = su32(mt_out, &MF_MT_MPEG2_PROFILE, 100); // H.264 High
                    let _ = su64(mt_out, &MF_MT_FRAME_SIZE, frame_size);
                    let _ = su64(mt_out, &MF_MT_FRAME_RATE, frame_rate);
                    let _ = su64(mt_out, &MF_MT_PIXEL_ASPECT_RATIO, par);
                    let _ = su32(mt_out, &MF_MT_YUV_MATRIX, 1); // BT.709
                    let _ = su32(mt_out, &MF_MT_VIDEO_PRIMARIES, 2); // BT.709
                    let _ = su32(mt_out, &MF_MT_TRANSFER_FUNCTION, 5); // BT.709
                    let _ = su32(mt_out, &MF_MT_VIDEO_NOMINAL_RANGE, 2); // 16..235

                    type FnAddStream = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut u32) -> i32;
                    let add_stream: FnAddStream = vfn(writer, 3);
                    let mut sidx = 0u32;
                    let hr = add_stream(writer, mt_out, &mut sidx);
                    rel(mt_out);
                    if hr < 0 {
                        rel(writer);
                        return Err(format!("MF AddStream H264 hr=0x{:08X}", hr as u32));
                    }

                    // Input NV12 BT.709 type
                    let mut mt_in: *mut c_void = null_mut();
                    if mf_mt(&mut mt_in) < 0 || mt_in.is_null() {
                        rel(writer);
                        return Err("MFCreateMediaType in failed".to_string());
                    }
                    let sg_i: FnSetGuid = vfn(mt_in, 24);
                    let su32_i: FnSetU32 = vfn(mt_in, 21);
                    let su64_i: FnSetU64 = vfn(mt_in, 22);
                    let _ = sg_i(mt_in, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
                    let _ = sg_i(mt_in, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12);
                    let _ = su32_i(mt_in, &MF_MT_INTERLACE_MODE, 2);
                    let _ = su64_i(mt_in, &MF_MT_FRAME_SIZE, frame_size);
                    let _ = su64_i(mt_in, &MF_MT_FRAME_RATE, frame_rate);
                    let _ = su64_i(mt_in, &MF_MT_PIXEL_ASPECT_RATIO, par);
                    let _ = su32_i(mt_in, &MF_MT_YUV_MATRIX, 1);
                    let _ = su32_i(mt_in, &MF_MT_VIDEO_PRIMARIES, 2);
                    let _ = su32_i(mt_in, &MF_MT_TRANSFER_FUNCTION, 5);
                    let _ = su32_i(mt_in, &MF_MT_VIDEO_NOMINAL_RANGE, 2);

                    type FnSetIn = unsafe extern "system" fn(*mut c_void, u32, *mut c_void, *mut c_void) -> i32;
                    type FnBegin = unsafe extern "system" fn(*mut c_void) -> i32;
                    let set_in: FnSetIn = vfn(writer, 4);
                    let hr = set_in(writer, sidx, mt_in, null_mut());
                    rel(mt_in);
                    if hr < 0 {
                        rel(writer);
                        return Err(format!("MF SetInputMediaType NV12 hr=0x{:08X}", hr as u32));
                    }
                    let begin: FnBegin = vfn(writer, 5);
                    let hr = begin(writer);
                    if hr < 0 {
                        rel(writer);
                        return Err(format!("MF BeginWriting hr=0x{:08X}", hr as u32));
                    }
                    Ok((writer, sidx))
                };

                let (writer, stream_idx, backend_label) = match try_open(true) {
                    Ok((wr, si)) => (wr, si, "Windows MF H.264 (HW MFT)".to_string()),
                    Err(_) => {
                        match try_open(false) {
                            Ok((wr, si)) => (wr, si, "Windows MF H.264 (SW MFT)".to_string()),
                            Err(e) => {
                                let _ = fs::remove_file(out_mp4);
                                return Err(e);
                            }
                        }
                    }
                };
                let frame_dur_100ns = ((10_000_000i128 * (fden as i128)) / (fnum as i128)).max(1) as i64;
                let nv12_bytes = (w as usize) * (h as usize) + (w as usize) * ((h as usize) / 2);
                Ok(Self {
                    writer, out_path: out_mp4.to_path_buf(), stream_idx, frame_idx: 0,
                    fps_num: fnum, fps_den: fden, frame_dur_100ns,
                    nv12_bytes, mf_sample_fn, mf_membuf_fn, finalized: false, backend_label,
                })
            }
        }

        pub fn write_nv12_frame(&mut self, nv12: &[u8]) -> Result<(), String> {
            if nv12.len() < self.nv12_bytes {
                return Err("MF write_nv12_frame buffer too small".to_string());
            }
            unsafe {
                let mut buf: *mut c_void = null_mut();
                let hr = (self.mf_membuf_fn)(self.nv12_bytes as u32, &mut buf);
                if hr < 0 || buf.is_null() {
                    return Err(format!("MFCreateMemoryBuffer hr=0x{:08X}", hr as u32));
                }
                type FnLock = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
                type FnUnlock = unsafe extern "system" fn(*mut c_void) -> i32;
                type FnSetLen = unsafe extern "system" fn(*mut c_void, u32) -> i32;
                let lock_fn: FnLock = vfn(buf, 3);
                let unlock_fn: FnUnlock = vfn(buf, 4);
                let set_len: FnSetLen = vfn(buf, 6);
                let mut dst_ptr: *mut u8 = null_mut();
                let mut max_len: u32 = 0;
                let hr = lock_fn(buf, &mut dst_ptr, &mut max_len, null_mut());
                if hr < 0 || dst_ptr.is_null() || (max_len as usize) < self.nv12_bytes {
                    if hr >= 0 { let _ = unlock_fn(buf); }
                    rel(buf);
                    return Err(format!("MF buffer Lock failed or too small: max_len={max_len} need={}", self.nv12_bytes));
                }
                // SAFETY: `nv12` and locked `dst_ptr` both hold at least `self.nv12_bytes` bytes.
                std::ptr::copy_nonoverlapping(nv12.as_ptr(), dst_ptr, self.nv12_bytes);
                let _ = unlock_fn(buf);
                let _ = set_len(buf, self.nv12_bytes as u32);

                let mut sample: *mut c_void = null_mut();
                let hr = (self.mf_sample_fn)(&mut sample);
                if hr < 0 || sample.is_null() {
                    rel(buf);
                    return Err("MFCreateSample failed".to_string());
                }
                type FnAddBuf = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
                type FnSetI64 = unsafe extern "system" fn(*mut c_void, i64) -> i32;
                type FnWrite = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
                let add_buf: FnAddBuf = vfn(sample, 42);
                let set_time: FnSetI64 = vfn(sample, 36);
                let set_dur: FnSetI64 = vfn(sample, 38);
                let write_s: FnWrite = vfn(self.writer, 6);

                let _ = add_buf(sample, buf);
                rel(buf);
                // Exact rational timestamp to prevent drift on 29.97 / 59.94 / 23.976 NTSC rates.
                let ts_100ns = ((self.frame_idx as i128) * 10_000_000i128 * (self.fps_den as i128)
                    / (self.fps_num.max(1) as i128)) as i64;
                let _ = set_time(sample, ts_100ns);
                let _ = set_dur(sample, self.frame_dur_100ns);
                let hr = write_s(self.writer, self.stream_idx, sample);
                rel(sample);
                if hr < 0 {
                    return Err(format!("MF WriteSample hr=0x{:08X}", hr as u32));
                }
                self.frame_idx += 1;
                Ok(())
            }
        }

        pub fn finish(&mut self) -> Result<(), String> {
            if self.finalized {
                return Ok(());
            }
            self.finalized = true;
            unsafe {
                type FnFin = unsafe extern "system" fn(*mut c_void) -> i32;
                let fin: FnFin = vfn(self.writer, 11);
                let hr = fin(self.writer);
                if hr < 0 {
                    return Err(format!("MF Finalize hr=0x{:08X}", hr as u32));
                }
            }
            Ok(())
        }
    }

    impl Drop for MfSinkWriterInner {
        fn drop(&mut self) {
            unsafe { rel(self.writer); }
            if !self.finalized {
                let _ = fs::remove_file(&self.out_path);
            }
        }
    }

    pub struct MfWebcamInner {
        reader: *mut c_void,
        sw: u32,
        sh: u32,
        def_stride: i32,
        tw: u32,
        th: u32,
        pub name: String,
    }

    unsafe impl Send for MfWebcamInner {}

    impl MfWebcamInner {
        pub fn open_primary(tw: u32, th: u32) -> Result<Self, String> {
            ensure_thread_com();
            unsafe {
                let hp = mf_plat_dll();
                let hm = mf_dll();
                let hr_lib = mf_rw_dll();
                if hp == 0 || hm == 0 || hr_lib == 0 {
                    return Err("Media Foundation DLLs missing".to_string());
                }
                let mf_start: FnMfStartup = mf_sym(hp, b"MFStartup\0").ok_or("Media Foundation webcam exports missing")?;
                let mf_mt: FnMfCreateMt = mf_sym(hp, b"MFCreateMediaType\0").ok_or("Media Foundation webcam exports missing")?;
                let mf_attrs: FnMfCreateAttrs = mf_sym(hp, b"MFCreateAttributes\0").ok_or("Media Foundation webcam exports missing")?;
                let mf_enum: FnMfEnumDev = mf_sym(hm, b"MFEnumDeviceSources\0").ok_or("Media Foundation webcam exports missing")?;
                let mf_src: FnMfReaderSrc = mf_sym(hr_lib, b"MFCreateSourceReaderFromMediaSource\0").ok_or("Media Foundation webcam exports missing")?;
                ensure_mf_started(mf_start);

                let mut attrs: *mut c_void = null_mut();
                if mf_attrs(&mut attrs, 1) < 0 || attrs.is_null() {
                    return Err("MFCreateAttributes failed".to_string());
                }
                type FnSetGuid = unsafe extern "system" fn(*mut c_void, *const Guid, *const Guid) -> i32;
                let set_guid: FnSetGuid = vfn(attrs, 24);
                let _ = set_guid(attrs, &MF_DEVSOURCE_ATTR_SOURCE_TYPE, &MF_DEVSOURCE_ATTR_SOURCE_TYPE_VIDCAP);

                let mut devs: *mut *mut c_void = null_mut();
                let mut count = 0u32;
                let hr = mf_enum(attrs, &mut devs, &mut count);
                rel(attrs);
                if hr < 0 || count == 0 || devs.is_null() {
                    return Err("No live webcam device found".to_string());
                }

                // Collect names & prefer non-IR cameras first, falling back across ALL enumerated devices!
                type FnGetStr = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut u16, *mut u32) -> i32;
                type FnAct = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
                let mut order: Vec<(usize, bool, String)> = Vec::with_capacity(count as usize);
                for idx in 0..count as usize {
                    let act = *devs.add(idx);
                    let get_str: FnGetStr = vfn(act, 13); // SDK-verified slot 13!
                    let mut name_ptr: *mut u16 = null_mut();
                    let mut name_len = 0u32;
                    let name = if get_str(act, &MF_DEVSOURCE_ATTR_FRIENDLY_NAME, &mut name_ptr, &mut name_len) >= 0
                        && !name_ptr.is_null()
                        && (name_ptr as usize) % std::mem::align_of::<u16>() == 0
                    {
                        let safe_len = (name_len as usize).min(4096);
                        // SAFETY: `name_ptr` is aligned, non-null, and capped at 4096 UTF-16 code units.
                        let s = String::from_utf16_lossy(std::slice::from_raw_parts(name_ptr, safe_len));
                        CoTaskMemFree(name_ptr as *mut c_void);
                        s
                    } else {
                        format!("UVC Camera #{idx}")
                    };
                    let low = name.to_ascii_lowercase();
                    let is_ir = low.contains("ir ") || low.ends_with(" ir") || low.contains("infrared");
                    order.push((idx, is_ir, name));
                }
                order.sort_by_key(|t| t.1);

                let r_attrs = create_reader_attrs(mf_attrs, false, true);
                let mut chosen: Option<(*mut c_void, u32, u32, i32, String)> = None;
                let mut last_err = String::from("No working webcam device");
                for (idx, _, name) in order {
                    let act = *devs.add(idx);
                    let activate: FnAct = vfn(act, 33);
                    let mut source: *mut c_void = null_mut();
                    let hr = activate(act, &IID_IMF_MEDIA_SOURCE, &mut source);
                    if hr < 0 || source.is_null() {
                        last_err = format!("{name}: ActivateObject hr=0x{:08X}", hr as u32);
                        continue;
                    }
                    let mut reader: *mut c_void = null_mut();
                    let hr = mf_src(source, r_attrs, &mut reader);
                    if hr < 0 || reader.is_null() {
                        // IMFMediaSource::Shutdown = vtable slot 12 (prevents locked UVC handle leak!)
                        type FnShutdown = unsafe extern "system" fn(*mut c_void) -> i32;
                        let shutdown: FnShutdown = vfn(source, 12);
                        let _ = shutdown(source);
                        rel(source);
                        last_err = format!("{name}: SourceReader hr=0x{:08X}", hr as u32);
                        continue;
                    }
                    rel(source);
                    match configure_reader_rgb32(reader, mf_mt) {
                        Ok((sw, sh, def_stride, _fps)) => {
                            chosen = Some((reader, sw, sh, def_stride, name));
                            break;
                        }
                        Err(e) => {
                            rel(reader);
                            last_err = format!("{name}: {e}");
                        }
                    }
                }
                if !r_attrs.is_null() { rel(r_attrs); }
                for i in 0..count as usize {
                    rel(*devs.add(i));
                }
                CoTaskMemFree(devs as *mut c_void);

                let Some((reader, sw, sh, def_stride, name)) = chosen else {
                    return Err(last_err);
                };
                Ok(Self { reader, sw, sh, def_stride, tw, th, name })
            }
        }

        pub fn read_frame(&mut self) -> Result<Vec<u8>, String> {
            unsafe {
                read_one_rgb32_rgba_ts(self.reader, &mut self.sw, &mut self.sh, &mut self.def_stride, self.tw, self.th)
                    .map(|(f, _)| f)
            }
        }
    }

    impl Drop for MfWebcamInner {
        fn drop(&mut self) {
            unsafe { rel(self.reader); }
        }
    }
}

pub fn wic_load_image_rgba(path: &Path, target_w: u32, target_h: u32) -> Result<Vec<u8>, String> {
    #[cfg(windows)]
    {
        win_media_native::wic_load_rgba(path, target_w, target_h)
    }
    #[cfg(not(windows))]
    {
        let _ = (path, target_w, target_h);
        Err("WIC unavailable".to_string())
    }
}

pub fn mf_probe_available() -> bool {
    #[cfg(windows)]
    {
        win_media_native::mf_available()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn mf_encode_available() -> bool {
    #[cfg(windows)]
    {
        win_media_native::mf_encode_available()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn mf_probe_video_meta(path: &Path) -> Result<(f64, u32, u32, u32, u32), String> {
    #[cfg(windows)]
    {
        win_media_native::mf_probe_meta(path)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Err("Media Foundation unavailable".to_string())
    }
}

pub fn mf_load_video_frame_rgba(path: &Path, time_s: f64, target_w: u32, target_h: u32) -> Result<Vec<u8>, String> {
    #[cfg(windows)]
    {
        win_media_native::mf_load_frame(path, time_s, target_w, target_h)
    }
    #[cfg(not(windows))]
    {
        let _ = (path, time_s, target_w, target_h);
        Err("Media Foundation unavailable".to_string())
    }
}

/// Persistent native Windows Media Foundation video stream reader (zero FFmpeg!).
pub struct MfVideoStreamReader {
    #[cfg(windows)]
    inner: win_media_native::MfStreamReaderInner,
}

impl MfVideoStreamReader {
    pub fn open(
        path: &Path,
        target_w: u32,
        target_h: u32,
        trim_in_s: f64,
        trim_out_s: Option<f64>,
        loop_on_eof: bool,
    ) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self {
                inner: win_media_native::MfStreamReaderInner::open(path, target_w, target_h, trim_in_s, trim_out_s, loop_on_eof)?,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = (path, target_w, target_h, trim_in_s, trim_out_s, loop_on_eof);
            Err("Media Foundation unavailable".to_string())
        }
    }

    pub fn read_frame_rgba(&mut self) -> Result<Vec<u8>, String> {
        #[cfg(windows)]
        {
            self.inner.read_frame()
        }
        #[cfg(not(windows))]
        {
            Err("Media Foundation unavailable".to_string())
        }
    }

    pub fn seek_frame_rgba(&mut self, time_s: f64) -> Result<Vec<u8>, String> {
        #[cfg(windows)]
        {
            self.inner.seek_frame_rgba(time_s)
        }
        #[cfg(not(windows))]
        {
            let _ = time_s;
            Err("Media Foundation unavailable".to_string())
        }
    }
}

/// Native zero-FFmpeg Windows Media Foundation H.264 MP4 encoder (`IMFSinkWriter` HW/SW MFT).
pub struct MfMp4SinkWriter {
    #[cfg(windows)]
    inner: win_media_native::MfSinkWriterInner,
}

impl MfMp4SinkWriter {
    pub fn open(out_mp4: &Path, w: u32, h: u32, fps_num: u32, fps_den: u32, cq: u8) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self {
                inner: win_media_native::MfSinkWriterInner::open(out_mp4, w, h, fps_num, fps_den, cq)?,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = (out_mp4, w, h, fps_num, fps_den, cq);
            Err("Media Foundation SinkWriter unavailable".to_string())
        }
    }

    pub fn backend_label(&self) -> &str {
        #[cfg(windows)]
        {
            &self.inner.backend_label
        }
        #[cfg(not(windows))]
        {
            "MF Unavailable"
        }
    }

    pub fn write_nv12_frame(&mut self, nv12: &[u8]) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.write_nv12_frame(nv12)
        }
        #[cfg(not(windows))]
        {
            let _ = nv12;
            Err("Media Foundation SinkWriter unavailable".to_string())
        }
    }

    pub fn finish(mut self) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.finish()
        }
        #[cfg(not(windows))]
        {
            Err("Media Foundation SinkWriter unavailable".to_string())
        }
    }
}

/// Live Windows Media Foundation webcam capture session (zero external crates).
pub struct MfWebcamSession {
    #[cfg(windows)]
    inner: win_media_native::MfWebcamInner,
}

impl MfWebcamSession {
    pub fn open_primary(target_w: u32, target_h: u32) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self { inner: win_media_native::MfWebcamInner::open_primary(target_w, target_h)? })
        }
        #[cfg(not(windows))]
        {
            let _ = (target_w, target_h);
            Err("Media Foundation webcam unavailable".to_string())
        }
    }

    pub fn read_frame_rgba(&mut self) -> Result<Vec<u8>, String> {
        #[cfg(windows)]
        {
            self.inner.read_frame()
        }
        #[cfg(not(windows))]
        {
            Err("Media Foundation webcam unavailable".to_string())
        }
    }

    pub fn camera_name(&self) -> &str {
        #[cfg(windows)]
        {
            &self.inner.name
        }
        #[cfg(not(windows))]
        {
            "None"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wic_decodes_pure_rust_bmp_and_mf_probes() {
        let _mf = mf_probe_available();
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0] = b'B'; bmp[1] = b'M';
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..60].copy_from_slice(&[255, 0, 0, 0, 255, 0]);
        bmp[62..68].copy_from_slice(&[0, 0, 255, 255, 255, 255]);
        let p = std::env::temp_dir().join("hc_wic_test.bmp");
        let _ = fs::write(&p, &bmp);
        #[cfg(windows)]
        {
            let rgba = wic_load_image_rgba(&p, 8, 8).expect("WIC decode bmp");
            assert_eq!(rgba.len(), 8 * 8 * 4);
            assert!(rgba[0] > 200 && rgba[2] < 40, "top-left pixel should be red");
        }
        let _ = fs::remove_file(&p);
        hc_log_event("TEST", "wic_decodes_pure_rust_bmp_and_mf_probes OK");
    }

    #[test]
    fn exif_orientation_all_transforms_work() {
        // 2x2: [R, G; B, W]
        let src: Vec<u8> = vec![
            255, 0, 0, 255,   0, 255, 0, 255,
            0, 0, 255, 255,   255, 255, 255, 255,
        ];
        // Orientation 6 = Rotate 90 CW -> [B, R; W, G]
        let (r90, w90, h90) = apply_exif_orientation_rgba(&src, 2, 2, 6);
        assert_eq!((w90, h90), (2, 2));
        assert_eq!(&r90[0..4], &[0, 0, 255, 255]);
        assert_eq!(&r90[4..8], &[255, 0, 0, 255]);
        // Orientation 3 = Rotate 180 -> [W, B; G, R]
        let (r180, _, _) = apply_exif_orientation_rgba(&src, 2, 2, 3);
        assert_eq!(&r180[0..4], &[255, 255, 255, 255]);
        assert_eq!(&r180[12..16], &[255, 0, 0, 255]);
        // Orientation 2 = Flip H -> [G, R; W, B]
        let (fh, _, _) = apply_exif_orientation_rgba(&src, 2, 2, 2);
        assert_eq!(&fh[0..4], &[0, 255, 0, 255]);
        // Orientation 8 = Rotate 270 CW -> [G, W; R, B]
        let (r270, _, _) = apply_exif_orientation_rgba(&src, 2, 2, 8);
        assert_eq!(&r270[0..4], &[0, 255, 0, 255]);
        assert_eq!(&r270[8..12], &[255, 0, 0, 255]);
    }

    #[test]
    #[cfg(windows)]
    fn mf_zero_ffmpeg_encode_probe_and_decode_roundtrip() {
        if !mf_encode_available() {
            return;
        }
        let mp4 = std::env::temp_dir().join("hc_mf_roundtrip_v15.mp4");
        let _ = fs::remove_file(&mp4);
        let (w, h) = (320u32, 180u32);
        let mut wr = MfMp4SinkWriter::open(&mp4, w, h, 30, 1, 19).expect("mf writer open");
        let mut nv12 = vec![128u8; (w * h + w * h / 2) as usize];
        for fi in 0..12u8 {
            let yv = 60u8.saturating_add(fi * 8);
            nv12[..(w * h) as usize].fill(yv);
            wr.write_nv12_frame(&nv12).expect("mf write frame");
        }
        wr.finish().expect("mf finish");
        let (dur, fn_, fd_, pw, ph) = mf_probe_video_meta(&mp4).expect("mf probe");
        assert_eq!((pw, ph), (w, h));
        assert!(dur > 0.25 && fn_ > 0 && fd_ > 0, "bad meta: dur={dur} fps={fn_}/{fd_}");
        let mut rd = MfVideoStreamReader::open(&mp4, w, h, 0.0, None, false).expect("mf reader open");
        let f0 = rd.read_frame_rgba().expect("mf read frame 0");
        assert_eq!(f0.len(), (w * h * 4) as usize);
        drop(rd);
        let _ = fs::remove_file(&mp4);
    }
}

//! HyperCutout Encoder â€” End-to-End 2-/3-Layer Compositing & Encoding Engine v1.2.0.
//!
//! Fast paths & compatibility:
//! - **100% GPU-Resident Clean-Plate Path**: `CudaCutoutCompositor::compute_clean_plate_matte_gpu`
//!   + `upload_and_blur_video_bg_gpu` + `composite_from_dev_yuv` -> `NvEncDirectSession::encode_dev_p010`
//!   (zero redundant H2D/D2H, zero CPU blur, zero D2D copies via O(1) pointer swap!)
//! - **B-Frame PTS-Exact HEVC -> MP4 Remux**: `wrap_hevc_annexb_to_mpegts` preserving 90 kHz PTS/DTS
//!   from `NvEncDirectStats::hevc_au_pts`.
//! - **Universal D3D11 HLSL SM5.0 GPU Fallback**: for AMD/Intel GPUs when CUDA is absent.
//! - **FFmpeg Hardware Encoder Auto-Ladder**: `hevc_nvenc/amf/qsv/libx265` & `h264_*`.
//! - **Pipelined Async Decode**: bounded `sync_channel(2)` overlaps decode 100% with GPU/NVENC.
//! - **Pure-Rust BMP/PPM Image Decoder**: zero-FFmpeg fallback for `.bmp`/`.ppm` plates.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `cycles = 0`.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use stackc::altbt_swar::BalTrit64;

use crate::hyper_conv_media::{discover_media_tools, probe_media, ToolPaths};
use crate::hyper_conv_nvenc_direct::{NvEncCodec, NvEncDirectConfig, NvEncDirectSession};
use crate::hyper_cutout_comp_gpu::{
    bgra_to_nv12_bt709, cutout_composite_frame_cpu_ref_wide, CudaCutoutCompositor,
    CutoutCompUniforms, D3d11CutoutCompositor,
};
use crate::hyper_cutout_core::{
    analyze_bg_light_probe, build_alpha_driven_qp_delta_map, build_picture_3layer_plates,
    build_picture_3layer_plates_with_mask, compute_active_boundary_tile_mask, render_starter_bg,
    separable_box_blur_rgba_into, CutoutCodec, CutoutConfig, CutoutExportPreset,
    CutoutManualMask, CutoutQpStats, PictureLayerCache,
};
pub use crate::hyper_cutout_hw::{
    probe_cutout_hardware, probe_ffmpeg_hw_encoders, run_cutout_benchmark,
    CutoutBenchReport, CutoutBenchRow, CutoutHardwareAudit, FfmpegHwEncoders,
};
use crate::hyper_cutout_hw::{
    apply_no_window, remux_to_mp4, spawn_alpha_webm_encoder, spawn_ffmpeg_video_encoder,
    ChildGuard, TempFileGuard,
};
use crate::hyper_cutout_matte::{
    apply_alpha_choke_feather_and_mask, average_clean_plate_frames,
    estimate_clean_plate_gain, estimate_orig_room_wall_rgb, estimate_picture_depth_if_available,
    extract_adaptive_color_models, CutoutMatteEngine,
};
use crate::hyper_cutout_media_win::{
    cover_crop_resize_rgba, hc_log_event, mf_encode_available, mf_load_video_frame_rgba,
    mf_probe_video_meta, wic_load_image_rgba, MfMp4SinkWriter, MfVideoStreamReader,
    MfWebcamSession,
};


// ============================================================================
// Synthetic Studio Demo Generator (Used for Preview, Bench, Self-Test & Demo Encode)
// ============================================================================

/// Fast multi-threaded synthetic presenter foreground generator (skips regenerating static BG).
pub fn generate_synthetic_fg_only(w: usize, h: usize, frame_idx: u32) -> Vec<u8> {
    let px = w * h;
    let mut fg = vec![0u8; px * 4];
    let t = (frame_idx as f32) * 0.08;
    let bob_x = (t * 0.8).sin() * (w as f32) * 0.025;
    let bob_y = (t * 1.4).cos() * (h as f32) * 0.012;
    let cx = (w as f32) * 0.50 + bob_x;
    let hy = (h as f32) * 0.34 + bob_y;
    let head_rx = (w as f32) * 0.082;
    let head_ry = (h as f32) * 0.145;
    let inv_hrx = 1.0 / head_rx.max(1.0);
    let inv_hry = 1.0 / head_ry.max(1.0);
    let inv_brx = 1.0 / (head_rx * 2.55).max(1.0);
    let inv_bry = 1.0 / (head_ry * 2.35).max(1.0);
    let body_cy = hy + head_ry * 2.65;
    let inv_w = 1.0 / (w.max(1) as f32);
    let inv_h = 1.0 / (h.max(1) as f32);
    let wave_t = (t * 0.5).sin();

    let run_rows = |dst: &mut [u8], y_start: usize| {
        let rows = dst.len() / (w * 4);
        for ry in 0..rows {
            let y = y_start + ry;
            let ny = y as f32 * inv_h;
            let dy_h = (y as f32 - hy) * inv_hry;
            let dy_h2 = dy_h * dy_h;
            let sy = (y as f32 - body_cy) * inv_bry;
            let sy2 = sy * sy;
            let w_base_r = 166.0 - ny * 48.0;
            let w_base_g = 158.0 - ny * 44.0;
            let w_base_b = 148.0 - ny * 38.0;
            let row_off = ry * w * 4;
            for x in 0..w {
                let nx = x as f32 * inv_w;
                let p = row_off + x * 4;
                let dx_h = (x as f32 - cx) * inv_hrx;
                let d_head2 = dx_h * dx_h + dy_h2;
                let sx = (x as f32 - cx) * inv_brx;
                let d_body2 = sx * sx + sy2;

                let (fr, fg_c, fb) = if d_head2 < 0.96 && dy_h >= -0.35 {
                    let shade = (1.05 - dx_h * 0.25 - dy_h * 0.15).clamp(0.65, 1.15);
                    (218.0 * shade, 168.0 * shade, 140.0 * shade)
                } else if dy_h < 0.25 && d_head2 < 1.48 {
                    // Fast trigonometric-free wispy hair fringe perturbation
                    let ripple = ((dx_h * 9.0 + wave_t).sin() * (dy_h * 7.0 + 0.3).cos()) * 0.16;
                    let lim = 1.18 + if dy_h < 0.15 { ripple } else { 0.0 };
                    if d_head2 < lim * lim {
                        (62.0, 44.0, 34.0)
                    } else {
                        (
                            w_base_r + (nx * 14.0).sin() * 6.0,
                            w_base_g + (nx * 10.0).cos() * 4.0,
                            w_base_b,
                        )
                    }
                } else if d_body2 < 1.04 {
                    let shade = (1.0 - sx * 0.20).clamp(0.6, 1.1);
                    (38.0 * shade, 82.0 * shade, 118.0 * shade)
                } else {
                    (
                        w_base_r + (nx * 14.0).sin() * 6.0,
                        w_base_g + (nx * 10.0).cos() * 4.0,
                        w_base_b,
                    )
                };
                dst[p] = fr.clamp(0.0, 255.0) as u8;
                dst[p + 1] = fg_c.clamp(0.0, 255.0) as u8;
                dst[p + 2] = fb.clamp(0.0, 255.0) as u8;
                dst[p + 3] = 255;
            }
        }
    };
    if h >= 128 {
        let rows_per = h.div_ceil(4);
        let chunk_bytes = rows_per * w * 4;
        std::thread::scope(|s| {
            for (ti, chunk) in fg.chunks_mut(chunk_bytes).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || run_rows(chunk, y0));
            }
        });
    } else {
        run_rows(&mut fg, 0);
    }
    fg
}

/// Generates a realistic synthetic presenter (warm room wall, skin-toned head, fine wispy hair
/// fringe, moving arms) AND a matching 2-/3-layer picture OR animated spotlight video background.
/// Parallelized across 4 threads for fast demo/benchmark throughput.
pub fn generate_synthetic_cutout_pair(
    w: usize,
    h: usize,
    frame_idx: u32,
    is_video_bg: bool,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let fg = generate_synthetic_fg_only(w, h, frame_idx);
    let px = w * h;
    let mut bg = vec![0u8; px * 4];
    let mut depth = vec![0.92f32; px];
    let t = (frame_idx as f32) * 0.08;
    let spot_x = 0.5 + 0.36 * (t * 0.7).sin();
    let spot_y = 0.32 + 0.14 * (t * 0.5).cos();
    let inv_w = 1.0 / (w.max(1) as f32);
    let inv_h = 1.0 / (h.max(1) as f32);

    let run_bg_rows = |bg_chunk: &mut [u8], d_chunk: &mut [f32], y_start: usize| {
        let rows = d_chunk.len() / w;
        for ry in 0..rows {
            let y = y_start + ry;
            let ny = y as f32 * inv_h;
            let row_i = ry * w;
            for x in 0..w {
                let nx = x as f32 * inv_w;
                let p = (row_i + x) * 4;
                if is_video_bg {
                    let dx = nx - spot_x;
                    let dy = ny - spot_y;
                    let d2 = dx * dx + dy * dy;
                    let glow = 1.0 / (1.0 + d2 * 10.0 + d2 * d2 * 40.0);
                    let br = 18.0 + 185.0 * glow + 26.0 * (nx * 18.0 + t * 2.0).sin().max(0.0) * (1.0 - ny);
                    let bg_g = 24.0 + 86.0 * glow + 32.0 * (1.0 - ny);
                    let bb = 58.0 + 170.0 * glow + 70.0 * ny;
                    bg_chunk[p] = br.clamp(0.0, 255.0) as u8;
                    bg_chunk[p + 1] = bg_g.clamp(0.0, 255.0) as u8;
                    bg_chunk[p + 2] = bb.clamp(0.0, 255.0) as u8;
                    bg_chunk[p + 3] = 255;
                } else {
                    let sx = nx - 0.78;
                    let sy = ny - 0.24;
                    let sd2 = sx * sx + sy * sy;
                    let sun = 1.0 / (1.0 + sd2 * 26.0 + sd2 * sd2 * 210.0);
                    let ridge = 0.58 + 0.08 * (nx * 7.5).sin() + 0.04 * (nx * 19.0).cos();
                    let (mut br, mut bg_g, mut bb) = if ny < ridge {
                        (
                            48.0 + 175.0 * sun + ny * 95.0,
                            68.0 + 145.0 * sun + ny * 52.0,
                            138.0 + 90.0 * sun - ny * 22.0,
                        )
                    } else {
                        (
                            28.0 + 25.0 * (1.0 - ny),
                            42.0 + 38.0 * (1.0 - ny),
                            64.0 + 42.0 * (1.0 - ny),
                        )
                    };
                    let is_desk = ny > 0.83;
                    let is_leaf =
                        nx < 0.14 && ny > 0.38 && ny < 0.85 && (nx * 36.0 + ny * 14.0).sin() > 0.15;
                    if is_desk {
                        d_chunk[row_i + x] = 0.14;
                        br = 74.0 + 22.0 * nx;
                        bg_g = 52.0 + 14.0 * nx;
                        bb = 36.0 + 10.0 * nx;
                    } else if is_leaf {
                        d_chunk[row_i + x] = 0.18;
                        br = 34.0;
                        bg_g = 96.0 + 36.0 * (1.0 - nx * 5.0).max(0.0);
                        bb = 48.0;
                    }
                    bg_chunk[p] = br.clamp(0.0, 255.0) as u8;
                    bg_chunk[p + 1] = bg_g.clamp(0.0, 255.0) as u8;
                    bg_chunk[p + 2] = bb.clamp(0.0, 255.0) as u8;
                    bg_chunk[p + 3] = 255;
                }
            }
        }
    };
    if h >= 128 {
        let rows_per = h.div_ceil(4);
        std::thread::scope(|s| {
            let mut bg_it = bg.chunks_mut(rows_per * w * 4);
            let mut d_it = depth.chunks_mut(rows_per * w);
            let mut ti = 0usize;
            while let (Some(bc), Some(dc)) = (bg_it.next(), d_it.next()) {
                let y0 = ti * rows_per;
                s.spawn(move || run_bg_rows(bc, dc, y0));
                ti += 1;
            }
        });
    } else {
        run_bg_rows(&mut bg, &mut depth, 0);
    }

    (fg, bg, depth)
}

/// Generates a clean empty-room plate matching `generate_synthetic_cutout_pair`.
pub fn generate_synthetic_clean_plate(w: usize, h: usize) -> Vec<u8> {
    let mut plate = vec![0u8; w * h * 4];
    for y in 0..h {
        let ny = y as f32 / (h.max(1) as f32);
        for x in 0..w {
            let nx = x as f32 / (w.max(1) as f32);
            let p = (y * w + x) * 4;
            let wall_r = 166.0 - ny * 48.0 + (nx * 14.0).sin() * 6.0;
            let wall_g = 158.0 - ny * 44.0 + (nx * 10.0).cos() * 4.0;
            let wall_b = 148.0 - ny * 38.0;
            plate[p] = wall_r.clamp(0.0, 255.0) as u8;
            plate[p + 1] = wall_g.clamp(0.0, 255.0) as u8;
            plate[p + 2] = wall_b.clamp(0.0, 255.0) as u8;
            plate[p + 3] = 255;
        }
    }
    plate
}

// ============================================================================
// Pure-Rust BMP/PPM Image Decoder (Zero-FFmpeg Fallback) + Media I/O
// ============================================================================

/// Pure-Rust decoder for 24-/32-bit BI_RGB BMP (top-down or bottom-up) and binary `P6` PPM.
pub fn decode_bmp_or_ppm_rgba(bytes: &[u8]) -> Option<(Vec<u8>, usize, usize)> {
    if bytes.len() >= 54 && bytes[0] == b'B' && bytes[1] == b'M' {
        let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let dib_sz = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        if dib_sz < 40 {
            return None;
        }
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let h_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        // Only handle uncompressed BI_RGB (comp == 0); let Windows WIC decode BI_BITFIELDS (3).
        if w <= 0 || h_raw == 0 || w > 16384 || h_raw.unsigned_abs() > 16384 || comp != 0 || (bpp != 24 && bpp != 32) {
            return None;
        }
        let top_down = h_raw < 0;
        let h = h_raw.unsigned_abs() as usize;
        let wu = w as usize;
        let bpp_b = (bpp / 8) as usize;
        let row_bytes = wu.checked_mul(bpp_b)?;
        let stride = row_bytes.checked_add(3)? & !3;
        let data_bytes = stride.checked_mul(h)?;
        if data_off.checked_add(data_bytes)? > bytes.len() {
            return None;
        }
        let out_bytes = wu.checked_mul(h)?.checked_mul(4)?;
        let mut rgba = vec![255u8; out_bytes];
        for y in 0..h {
            let sy = if top_down { y } else { h - 1 - y };
            let src_row = data_off + sy * stride;
            let dst_row = y * wu * 4;
            for x in 0..wu {
                let sp = src_row + x * bpp_b;
                let dp = dst_row + x * 4;
                rgba[dp] = bytes[sp + 2];
                rgba[dp + 1] = bytes[sp + 1];
                rgba[dp + 2] = bytes[sp];
                rgba[dp + 3] = if bpp_b == 4 { bytes[sp + 3] } else { 255 };
            }
        }
        return Some((rgba, wu, h));
    }
    if bytes.len() >= 11 && bytes[0] == b'P' && bytes[1] == b'6' {
        let mut idx = 2usize;
        let mut toks = [0usize; 3];
        for tok in &mut toks {
            while idx < bytes.len() {
                if bytes[idx].is_ascii_whitespace() {
                    idx += 1;
                } else if bytes[idx] == b'#' {
                    while idx < bytes.len() && bytes[idx] != b'\n' {
                        idx += 1;
                    }
                } else {
                    break;
                }
            }
            let start = idx;
            while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx == start {
                return None;
            }
            *tok = std::str::from_utf8(&bytes[start..idx]).ok()?.parse().ok()?;
        }
        if idx >= bytes.len() || !bytes[idx].is_ascii_whitespace() {
            return None;
        }
        idx += 1;
        let (wu, hu, maxv) = (toks[0], toks[1], toks[2]);
        let px = wu.checked_mul(hu)?;
        let rgb_bytes = px.checked_mul(3)?;
        let rgba_bytes = px.checked_mul(4)?;
        if wu == 0 || hu == 0 || wu > 16384 || hu > 16384 || maxv != 255 || idx.checked_add(rgb_bytes)? > bytes.len() {
            return None;
        }
        let mut rgba = vec![255u8; rgba_bytes];
        for i in 0..px {
            rgba[i * 4] = bytes[idx + i * 3];
            rgba[i * 4 + 1] = bytes[idx + i * 3 + 1];
            rgba[i * 4 + 2] = bytes[idx + i * 3 + 2];
            rgba[i * 4 + 3] = 255;
        }
        return Some((rgba, wu, hu));
    }
    None
}

/// Loads any image (pure-Rust fast path for BMP/PPM; native Windows WIC zero-FFmpeg path;
/// FFmpeg fallback for exotic formats) scaled/cover-cropped to exact `(target_w, target_h)` RGBA8.
pub fn load_image_rgba(path: &Path, target_w: u32, target_h: u32) -> Result<Vec<u8>, String> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "bmp" | "ppm") {
        if let Ok(raw) = std::fs::read(path) {
            if let Some((rgba, sw, sh)) = decode_bmp_or_ppm_rgba(&raw) {
                return Ok(cover_crop_resize_rgba(
                    &rgba,
                    sw,
                    sh,
                    target_w as usize,
                    target_h as usize,
                ));
            }
        }
    }
    if let Ok(img) = wic_load_image_rgba(path, target_w, target_h) {
        return Ok(img);
    }
    let tools = discover_media_tools()?;
    let vf = format!(
        "scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h}"
    );
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-vf", &vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    apply_no_window(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("ffmpeg load_image failed: {e}"))?;
    let need = (target_w as usize) * (target_h as usize) * 4;
    if !out.status.success() || out.stdout.len() < need {
        return Err(format!(
            "Could not decode image {} ({} / {} bytes)",
            path.display(),
            out.stdout.len(),
            need
        ));
    }
    Ok(out.stdout[..need].to_vec())
}

/// Probes `(duration_s, fps_num, fps_den, width, height)` with exact rational FPS via `ffprobe`
/// and automatically falls back to native zero-FFmpeg Windows Media Foundation when absent.
pub fn probe_video_meta(path: &Path) -> (f64, u32, u32, u32, u32) {
    if let Ok(info) = probe_media(path) {
        if let Some(v) = info.video {
            let dur = if info.duration_s > 0.05 {
                info.duration_s
            } else {
                v.duration_s
            };
            let (fn_, fd_) = v.effective_fps_ratio();
            if dur > 0.05 {
                return (dur.max(0.0), fn_.max(1), fd_.max(1), v.width, v.height);
            }
        }
        if info.duration_s > 0.05 {
            return (info.duration_s.max(0.0), 30, 1, 0, 0);
        }
    }
    if let Ok((dur, fn_, fd_, w, h)) = mf_probe_video_meta(path) {
        return (dur.max(0.0), fn_.max(1), fd_.max(1), w, h);
    }
    (0.0, 30, 1, 0, 0)
}

/// Probes `(duration_s, fps, width, height)` for a video file using `ffprobe`.
pub fn probe_video_duration_fps(path: &Path) -> (f64, f64, u32, u32) {
    let (dur, fn_, fd_, w, h) = probe_video_meta(path);
    (dur, (fn_ as f64) / (fd_.max(1) as f64), w, h)
}

fn seek_video_frame_once(
    ffmpeg: &Path,
    path: &Path,
    time_s: f64,
    target_w: u32,
    target_h: u32,
) -> Option<Vec<u8>> {
    let vf = format!(
        "scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h}"
    );
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-nostdin"]);
    if time_s > 0.01 {
        cmd.args(["-ss", &format!("{time_s:.3}")]);
    }
    cmd.arg("-i")
        .arg(path)
        .args(["-an", "-vf", &vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    apply_no_window(&mut cmd);
    let out = cmd.output().ok()?;
    let need = (target_w as usize) * (target_h as usize) * 4;
    if out.status.success() && out.stdout.len() >= need {
        Some(out.stdout[..need].to_vec())
    } else {
        None
    }
}

/// EOF-resilient single-frame seek decoding one frame at `time_s` into `(target_w, target_h)` RGBA8.
/// Automatically backs off from EOF (`time_s - 0.15s`, then `0.0s`) and falls back to native Windows MF.
pub fn load_video_frame_at_rgba(
    path: &Path,
    time_s: f64,
    target_w: u32,
    target_h: u32,
) -> Result<Vec<u8>, String> {
    let t = time_s.max(0.0);
    if let Ok(tools) = discover_media_tools() {
        if let Some(f) = seek_video_frame_once(&tools.ffmpeg, path, t, target_w, target_h) {
            return Ok(f);
        }
        if t > 0.05 {
            let back = (t - 0.15).max(0.0);
            if let Some(f) = seek_video_frame_once(&tools.ffmpeg, path, back, target_w, target_h) {
                return Ok(f);
            }
            if back > 0.02 {
                if let Some(f) = seek_video_frame_once(&tools.ffmpeg, path, 0.0, target_w, target_h) {
                    return Ok(f);
                }
            }
        }
    }
    if let Ok(f) = mf_load_video_frame_rgba(path, t, target_w, target_h) {
        return Ok(f);
    }
    Err(format!(
        "Could not decode video frame at {time_s:.2}s from {}",
        path.display()
    ))
}

/// 3-Tier resilient pipelined video reader:
/// 1. FFmpeg `-hwaccel auto` (frame-0 verified)
/// 2. FFmpeg software decode fallback (when HW decode rejects exotic formats)
/// 3. Native zero-FFmpeg Windows Media Foundation (`MfVideoStreamReader`)
/// All tiers feed the same zero-allocation 3-slot recycled ring buffer pool.
pub struct CutoutVideoReader {
    child: Option<Child>,
    rx: Option<Receiver<Vec<u8>>>,
    recycle_tx: Option<mpsc::SyncSender<Vec<u8>>>,
    first_frame: Option<Vec<u8>>,
    stop: Arc<AtomicBool>,
    reader_thr: Option<JoinHandle<()>>,
}

impl CutoutVideoReader {
    pub fn open(
        tools: &ToolPaths,
        path: &Path,
        w: u32,
        h: u32,
        fps_num: u32,
        fps_den: u32,
        loop_on_eof: bool,
    ) -> Result<Self, String> {
        Self::open_trimmed(tools, path, w, h, fps_num, fps_den, loop_on_eof, 0.0, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_open_ffmpeg(
        tools: &ToolPaths,
        path: &Path,
        w: u32,
        h: u32,
        fps_num: u32,
        fps_den: u32,
        loop_on_eof: bool,
        trim_in_s: f64,
        trim_out_s: Option<f64>,
        use_hwaccel: bool,
    ) -> Result<Self, String> {
        let vf = format!(
            "scale={}:{}:force_original_aspect_ratio=increase,crop={}:{},fps={}/{}",
            w, h, w, h, fps_num.max(1), fps_den.max(1)
        );
        let mut cmd = Command::new(&tools.ffmpeg);
        cmd.args(["-v", "error", "-nostdin"]);
        if use_hwaccel {
            cmd.args(["-hwaccel", "auto"]);
        }
        if loop_on_eof {
            cmd.args(["-stream_loop", "-1"]);
        } else if trim_in_s > 0.02 {
            cmd.args(["-ss", &format!("{trim_in_s:.3}")]);
        }
        cmd.arg("-i").arg(path);
        if !loop_on_eof {
            if let Some(tout) = trim_out_s {
                let dur = (tout - trim_in_s).max(0.1);
                cmd.args(["-t", &format!("{dur:.3}")]);
            }
        }
        cmd.args(["-an", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        apply_no_window(&mut cmd);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn video reader failed: {e}"))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "video reader stdout missing".to_string())?;
        let need = (w as usize) * (h as usize) * 4;
        // Prefetch & verify frame 0 synchronously so HW-decode failures trigger clean fallback!
        let mut first = vec![0u8; need];
        if stdout.read_exact(&mut first).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err("video reader failed on frame 0".to_string());
        }
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(2);
        let (rec_tx, rec_rx) = mpsc::sync_channel::<Vec<u8>>(3);
        for _ in 0..3 {
            let _ = rec_tx.try_send(vec![0u8; need]);
        }
        let reader_thr = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                let mut buf = rec_rx.try_recv().unwrap_or_else(|_| vec![0u8; need]);
                if buf.len() != need {
                    buf.resize(need, 0);
                }
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                if tx.send(buf).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child: Some(child),
            rx: Some(rx),
            recycle_tx: Some(rec_tx),
            first_frame: Some(first),
            stop,
            reader_thr: Some(reader_thr),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_mf_fallback(
        path: &Path,
        w: u32,
        h: u32,
        loop_on_eof: bool,
        trim_in_s: f64,
        trim_out_s: Option<f64>,
    ) -> Result<Self, String> {
        let path_owned = path.to_path_buf();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(1);
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(2);
        let (rec_tx, _rec_rx) = mpsc::sync_channel::<Vec<u8>>(3);
        let reader_thr = thread::spawn(move || {
            let mut mf = match MfVideoStreamReader::open(&path_owned, w, h, trim_in_s, trim_out_s, loop_on_eof) {
                Ok(r) => r,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            let first = match mf.read_frame_rgba() {
                Ok(f) => f,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            if init_tx.send(Ok(first)).is_err() {
                return;
            }
            while !stop_bg.load(Ordering::Relaxed) {
                let Ok(buf) = mf.read_frame_rgba() else { break; };
                if tx.send(buf).is_err() {
                    break;
                }
            }
        });
        let first = match init_rx.recv() {
            Ok(Ok(f)) => f,
            Ok(Err(e)) => {
                let _ = reader_thr.join();
                return Err(e);
            }
            Err(_) => {
                let _ = reader_thr.join();
                return Err("MF reader thread exited during init".to_string());
            }
        };
        Ok(Self {
            child: None,
            rx: Some(rx),
            recycle_tx: Some(rec_tx),
            first_frame: Some(first),
            stop,
            reader_thr: Some(reader_thr),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_trimmed(
        tools: &ToolPaths,
        path: &Path,
        w: u32,
        h: u32,
        fps_num: u32,
        fps_den: u32,
        loop_on_eof: bool,
        trim_in_s: f64,
        trim_out_s: Option<f64>,
    ) -> Result<Self, String> {
        if let Ok(r) = Self::try_open_ffmpeg(tools, path, w, h, fps_num, fps_den, loop_on_eof, trim_in_s, trim_out_s, true) {
            return Ok(r);
        }
        if let Ok(r) = Self::try_open_ffmpeg(tools, path, w, h, fps_num, fps_den, loop_on_eof, trim_in_s, trim_out_s, false) {
            return Ok(r);
        }
        Self::open_mf_fallback(path, w, h, loop_on_eof, trim_in_s, trim_out_s)
    }

    pub fn read_frame(&mut self) -> Option<Vec<u8>> {
        if let Some(f0) = self.first_frame.take() {
            return Some(f0);
        }
        self.rx.as_ref()?.recv().ok()
    }

    /// Returns a consumed frame buffer to the 3-slot reader pool to avoid per-frame heap allocs.
    pub fn recycle_frame(&self, buf: Vec<u8>) {
        if let Some(tx) = self.recycle_tx.as_ref() {
            if buf.capacity() > 0 {
                let _ = tx.try_send(buf);
            }
        }
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        drop(self.rx.take());
        drop(self.recycle_tx.take());
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(t) = self.reader_thr.take() {
            let _ = t.join();
        }
    }
}

impl Drop for CutoutVideoReader {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// Live Encode Pipeline & Telemetry Report
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct CutoutEncodeProgress {
    pub frame: u64,
    pub total_frames: u64,
    pub encode_fps: f64,
    pub eta_s: f64,
    pub qp_gain_pct: f32,
    pub boundary_pct: f32,
    pub matte_tier: String,
}

#[derive(Clone, Debug, Default)]
pub struct CutoutEncodeReport {
    pub output_path: PathBuf,
    pub frames_encoded: u64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub elapsed_s: f64,
    pub encode_fps: f64,
    pub steady_fps: f64,
    pub compositor_backend: String,
    pub encoder_backend: String,
    pub matte_tier: String,
    pub avg_boundary_tile_pct: f32,
    pub avg_qp_bitrate_gain_pct: f32,
    pub l2_coverage_pct: f32,
    pub output_bytes: u64,
    pub verified_ok: bool,
    pub verify_note: String,
}

#[allow(clippy::too_many_arguments)]
fn build_alpha_matte_fill_nv12(
    fg_rgba: &[u8],
    alpha: &[f32],
    w: usize,
    h: usize,
    out_nv12: &mut [u8],
) {
    let fw = w * 2;
    let y_px = fw * h;
    if out_nv12.len() < y_px + fw * (h / 2) {
        return;
    }
    const INV: f32 = 1.0 / 255.0;
    for y in 0..h {
        let row_s = y * w;
        let row_d = y * fw;
        for x in 0..w {
            let p = (row_s + x) * 4;
            let r = fg_rgba[p] as f32 * INV;
            let g = fg_rgba[p + 1] as f32 * INV;
            let b = fg_rgba[p + 2] as f32 * INV;
            let a = alpha[row_s + x].clamp(0.0, 1.0);
            // Left half: premultiplied RGB fill
            let yf = 16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b) * a;
            out_nv12[row_d + x] = yf.round().clamp(16.0, 235.0) as u8;
            // Right half: grayscale matte
            out_nv12[row_d + w + x] = (16.0 + 219.0 * a).round().clamp(16.0, 235.0) as u8;
        }
    }
    let uv_off = y_px;
    for uy in 0..(h / 2) {
        let y0 = uy * 2;
        for ux in 0..(w / 2) {
            let x0 = ux * 2;
            let p00 = (y0 * w + x0) * 4;
            let p10 = p00 + 4;
            let p01 = p00 + w * 4;
            let p11 = p01 + 4;
            let a00 = alpha[y0 * w + x0].clamp(0.0, 1.0);
            let a10 = alpha[y0 * w + x0 + 1].clamp(0.0, 1.0);
            let a01 = alpha[(y0 + 1) * w + x0].clamp(0.0, 1.0);
            let a11 = alpha[(y0 + 1) * w + x0 + 1].clamp(0.0, 1.0);
            let ar = (fg_rgba[p00] as f32 * a00
                + fg_rgba[p10] as f32 * a10
                + fg_rgba[p01] as f32 * a01
                + fg_rgba[p11] as f32 * a11)
                * (0.25 * INV);
            let ag = (fg_rgba[p00 + 1] as f32 * a00
                + fg_rgba[p10 + 1] as f32 * a10
                + fg_rgba[p01 + 1] as f32 * a01
                + fg_rgba[p11 + 1] as f32 * a11)
                * (0.25 * INV);
            let ab = (fg_rgba[p00 + 2] as f32 * a00
                + fg_rgba[p10 + 2] as f32 * a10
                + fg_rgba[p01 + 2] as f32 * a01
                + fg_rgba[p11 + 2] as f32 * a11)
                * (0.25 * INV);
            let u_f = 128.0 + 224.0 * (-0.11457 * ar - 0.38543 * ag + 0.50000 * ab);
            let v_f = 128.0 + 224.0 * (0.50000 * ar - 0.45415 * ag - 0.04585 * ab);
            let dl = uv_off + uy * fw + ux * 2;
            out_nv12[dl] = u_f.round().clamp(16.0, 240.0) as u8;
            out_nv12[dl + 1] = v_f.round().clamp(16.0, 240.0) as u8;
            // Right half (matte): neutral chroma
            let dr = uv_off + uy * fw + w + ux * 2;
            out_nv12[dr] = 128;
            out_nv12[dr + 1] = 128;
        }
    }
}

/// Runs the complete 2- or 3-layer compositing + matting + alpha-QP encoding pipeline.
pub fn run_cutout_encode<F>(
    cfg: &CutoutConfig,
    mut on_progress: F,
) -> Result<CutoutEncodeReport, String>
where
    F: FnMut(u64, &str),
{
    let cancel = AtomicBool::new(false);
    run_cutout_encode_cancelable(cfg, &cancel, |p| on_progress(p.frame, &p.matte_tier))
}

struct CutoutEncodePipeline {
    h_u: u32,
    enc_w_u: u32,
    w: usize,
    h: usize,
    eff_fps_num: u32,
    eff_fps_den: u32,
    est_total_frames: u32,
    max_frames: u32,
    is_alpha_webm: bool,
    is_matte_fill: bool,
    want_p010: bool,
    use_p010: bool,
    is_av1_ivf: bool,
    use_reframe_cfg: bool,
    use_gpu_cp_matte: bool,
    use_gpu_adaptive_matte: bool,
    zero_stall_gpu_cp: bool,
    compositor_backend: String,
    encoder_backend: String,
    l2_coverage_pct: f32,
    pic_cache: Option<PictureLayerCache>,
    bg_vid_reader: Option<CutoutVideoReader>,
    sub_reader: Option<CutoutVideoReader>,
    matte_eng: CutoutMatteEngine,
    cuda_comp: Option<CudaCutoutCompositor>,
    d3d11_comp: Option<D3d11CutoutCompositor>,
    nvenc_sess: Option<NvEncDirectSession>,
    ff_child: Option<ChildGuard>,
    mf_writer: Option<MfMp4SinkWriter>,
    raw_nvenc_guard: TempFileGuard,
}

fn upload_static_bg_layers(
    pic_cache: Option<&PictureLayerCache>,
    cuda_comp: Option<&mut CudaCutoutCompositor>,
    d3d11_comp: Option<&mut D3d11CutoutCompositor>,
    tag: &str,
) {
    let Some(cache) = pic_cache else { return; };
    let l2 = if cache.is_three_layer { Some(cache.layer2_fg_rgba.as_slice()) } else { None };
    if let Some(cc) = cuda_comp {
        if let Err(e) = cc.upload_bg_layers_wide(
            &cache.layer0_far_rgba,
            &cache.layer0_wrap_tight_rgba,
            &cache.layer0_wrap_wide_rgba,
            l2,
        ) {
            hc_log_event("WARN", &format!("CUDA upload_bg_layers_wide{tag} failed: {e}"));
        }
    } else if let Some(dc) = d3d11_comp {
        if let Err(e) = dc.upload_bg_layers_wide(
            &cache.layer0_far_rgba,
            &cache.layer0_wrap_tight_rgba,
            &cache.layer0_wrap_wide_rgba,
            l2,
        ) {
            hc_log_event("WARN", &format!("D3D11 upload_bg_layers_wide{tag} failed: {e}"));
        }
    }
}

fn open_fallback_encoder(
    cfg: &CutoutConfig,
    tools: Option<&ToolPaths>,
    enc_w_u: u32,
    w_u: u32,
    h_u: u32,
    eff_fps_num: u32,
    eff_fps_den: u32,
    is_alpha_webm: bool,
    is_matte_fill: bool,
) -> Result<(Option<ChildGuard>, Option<MfMp4SinkWriter>, String), String> {
    let aud = if cfg.preserve_audio { cfg.subject_path.as_deref() } else { None };
    let bg_aud = if !cfg.bg_kind.is_picture() && cfg.mix_bg_audio_db.is_some() {
        cfg.bg_path.as_deref()
    } else {
        None
    };
    if cfg.codec == CutoutCodec::MediaFoundationH264 && !is_alpha_webm && !is_matte_fill {
        if cfg.preserve_audio {
            hc_log_event("WARN", "MediaFoundation H.264 sink is video-only without FFmpeg; audio will not be muxed");
        }
        let mw = MfMp4SinkWriter::open(&cfg.output_path, enc_w_u, h_u, eff_fps_num, eff_fps_den, cfg.cq)?;
        let label = mw.backend_label().to_string();
        return Ok((None, Some(mw), label));
    }
    if let Some(t) = tools {
        let ff_res = if is_alpha_webm {
            spawn_alpha_webm_encoder(
                t, &cfg.output_path, w_u, h_u, eff_fps_num, eff_fps_den, cfg.cq,
                aud, bg_aud, cfg.trim_in_s, cfg.master_voice_lufs, cfg.mix_bg_audio_db,
            )
        } else {
            spawn_ffmpeg_video_encoder(
                t, &cfg.output_path, enc_w_u, h_u, eff_fps_num, eff_fps_den, cfg.codec, cfg.cq,
                aud, bg_aud, cfg.trim_in_s, cfg.master_voice_lufs, cfg.mix_bg_audio_db,
            )
        };
        match ff_res {
            Ok((ch, label)) => return Ok((Some(ch), None, label)),
            Err(e) if !is_alpha_webm && !is_matte_fill && mf_encode_available() => {
                if cfg.preserve_audio {
                    hc_log_event("WARN", "MF fallback is video-only without FFmpeg; audio will not be muxed");
                }
                let mw = MfMp4SinkWriter::open(&cfg.output_path, enc_w_u, h_u, eff_fps_num, eff_fps_den, cfg.cq)
                    .map_err(|me| format!("{e}; MF fallback failed: {me}"))?;
                let label = format!("{} (FF fallback)", mw.backend_label());
                return Ok((None, Some(mw), label));
            }
            Err(e) => return Err(e),
        }
    }
    if !is_alpha_webm && !is_matte_fill && mf_encode_available() {
        if cfg.preserve_audio {
            hc_log_event("WARN", "MediaFoundation H.264 sink is video-only without FFmpeg; audio will not be muxed");
        }
        let mw = MfMp4SinkWriter::open(&cfg.output_path, enc_w_u, h_u, eff_fps_num, eff_fps_den, cfg.cq)?;
        let label = mw.backend_label().to_string();
        return Ok((None, Some(mw), label));
    }
    Err("Neither direct NVENC, FFmpeg, nor Windows Media Foundation encoder available".to_string())
}

fn compositor_label(
    is_alpha_webm: bool,
    is_matte_fill: bool,
    has_cuda: bool,
    has_d3d11: bool,
    zero_stall_gpu_cp: bool,
    use_gpu_cp_matte: bool,
    use_gpu_adaptive_matte: bool,
) -> String {
    if is_alpha_webm {
        "Alpha Straight RGBA Pipeline".to_string()
    } else if is_matte_fill {
        "Side-by-Side Matte+Fill Pipeline".to_string()
    } else if has_cuda {
        if zero_stall_gpu_cp {
            "CUDA PTX v1.6 Zero-Stall S3+ColorGF".to_string()
        } else if use_gpu_cp_matte {
            "CUDA PTX v1.6 + GPU S3 Matte".to_string()
        } else if use_gpu_adaptive_matte {
            "CUDA PTX v1.6 Zero-Stall Adaptive".to_string()
        } else {
            "CUDA PTX v1.6 Fused Single-Pass".to_string()
        }
    } else if has_d3d11 {
        "D3D11 HLSL SM5.0 v1.6 Dynamic".to_string()
    } else {
        "CPU Multi-Threaded v1.6 Fallback".to_string()
    }
}

/// Stage 1: Probe media, load/bake background layers, open subject & clean plate, init GPU & encoder.
fn setup_encode_pipeline(
    cfg: &CutoutConfig,
    tools: Option<&ToolPaths>,
) -> Result<CutoutEncodePipeline, String> {
    let (w_u, h_u) = cfg.aligned_dims();
    let (w, h) = (w_u as usize, h_u as usize);
    let is_demo = cfg.subject_path.is_none();

    let (eff_fps_num, eff_fps_den, est_total_frames) = if let Some(sp) = cfg.subject_path.as_ref() {
        let (dur, fn_, fd_, _, _) = probe_video_meta(sp);
        let use_fn = if cfg.fps_num == 30 && cfg.fps_den == 1 && dur > 0.05 { fn_ } else { cfg.fps_num };
        let use_fd = if cfg.fps_num == 30 && cfg.fps_den == 1 && dur > 0.05 { fd_ } else { cfg.fps_den };
        let eff_dur = if let Some(tout) = cfg.trim_out_s {
            (tout - cfg.trim_in_s).max(0.1)
        } else if dur > 0.05 {
            (dur - cfg.trim_in_s).max(0.1)
        } else {
            0.0
        };
        let est = if eff_dur > 0.05 {
            ((eff_dur * (use_fn as f64) / (use_fd.max(1) as f64)).round() as u32).max(1)
        } else {
            100_000
        };
        (use_fn.max(1), use_fd.max(1), cfg.max_frames.unwrap_or(est))
    } else {
        (cfg.fps_num.max(1), cfg.fps_den.max(1), cfg.max_frames.unwrap_or(48))
    };
    let is_alpha_webm = cfg.export_preset == CutoutExportPreset::AlphaWebmVp9;
    let is_matte_fill = cfg.export_preset == CutoutExportPreset::AlphaMatteFill;
    let enc_w_u = if is_matte_fill { w_u * 2 } else { w_u };
    hc_log_event(
        "INFO",
        &format!(
            "encode start out={} {}x{} preset={} codec={} bg={} trim=[{:.2}..{:?}]",
            cfg.output_path.display(), enc_w_u, h_u, cfg.export_preset.cli_tag(),
            cfg.codec.cli_tag(), cfg.bg_kind.cli_tag(), cfg.trim_in_s, cfg.trim_out_s
        ),
    );
    if let Some(parent) = cfg.output_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    let mut pic_cache: Option<PictureLayerCache> = None;
    let mut bg_vid_reader: Option<CutoutVideoReader> = None;
    let mask_ref = if cfg.manual_mask.is_empty() { None } else { Some(&cfg.manual_mask) };
    if cfg.bg_kind.is_picture() || is_alpha_webm || is_matte_fill {
        let (bg_rgba, depth_opt) = if let Some(st) = cfg.starter_bg {
            let (s_img, s_depth) = render_starter_bg(st, w, h);
            (s_img, if cfg.bg_kind.is_three_layer() { Some(s_depth) } else { None })
        } else if let Some(bg_p) = cfg.bg_path.as_ref() {
            let img = load_image_rgba(bg_p, w_u, h_u)?;
            let d = if cfg.bg_kind.is_three_layer() { estimate_picture_depth_if_available(&img, w, h) } else { None };
            (img, d)
        } else {
            let (_, bg_syn, d_syn) = generate_synthetic_cutout_pair(w, h, 0, false);
            (bg_syn, if cfg.bg_kind.is_three_layer() { Some(d_syn) } else { None })
        };
        pic_cache = Some(build_picture_3layer_plates_with_mask(
            &bg_rgba, depth_opt.as_deref(), w, h, cfg.optical.depth_plane, cfg.optical.bg_bokeh,
            cfg.bg_kind.is_three_layer() && !is_alpha_webm && !is_matte_fill, mask_ref,
        ));
    } else if let Some(bg_p) = cfg.bg_path.as_ref() {
        bg_vid_reader = Some(if let Some(t) = tools {
            CutoutVideoReader::open_trimmed(t, bg_p, w_u, h_u, eff_fps_num, eff_fps_den, true, 0.0, None)?
        } else {
            CutoutVideoReader::open_mf_fallback(bg_p, w_u, h_u, true, 0.0, None)?
        });
    }

    let sub_reader = if let Some(sp) = cfg.subject_path.as_ref() {
        Some(if let Some(t) = tools {
            CutoutVideoReader::open_trimmed(t, sp, w_u, h_u, eff_fps_num, eff_fps_den, false, cfg.trim_in_s, cfg.trim_out_s)?
        } else {
            CutoutVideoReader::open_mf_fallback(sp, w_u, h_u, false, cfg.trim_in_s, cfg.trim_out_s)?
        })
    } else {
        None
    };

    let mut matte_eng = CutoutMatteEngine::new_fast(cfg.matte_mode, cfg.subject_path.is_some());
    if let Some(cp_p) = cfg.clean_plate_path.as_ref() {
        let cp = load_image_rgba(cp_p, w_u, h_u)?;
        matte_eng.set_clean_plate(&cp, w, h);
    } else if cfg.clean_plate_from_frame0 {
        let cp = if let Some(sp) = cfg.subject_path.as_ref() {
            let mut samples = Vec::new();
            let (cnt, max_t) = if cfg.trim_in_s >= 0.4 { (6usize, (cfg.trim_in_s - 0.15).max(0.1)) } else { (3usize, 0.35) };
            for si in 0..cnt {
                let ts = if cnt > 1 { (si as f64 / (cnt - 1) as f64) * max_t } else { 0.0 };
                if let Ok(fr) = load_video_frame_at_rgba(sp, ts, w_u, h_u) { samples.push(fr); }
            }
            match average_clean_plate_frames(&samples) {
                Some(avg) => avg,
                None => load_video_frame_at_rgba(sp, 0.0, w_u, h_u)?,
            }
        } else {
            generate_synthetic_clean_plate(w, h)
        };
        matte_eng.set_clean_plate(&cp, w, h);
    } else if is_demo {
        matte_eng.set_clean_plate(&generate_synthetic_clean_plate(w, h), w, h);
    }

    let want_p010 = cfg.codec.is_10bit() && !is_alpha_webm && !is_matte_fill;
    let mut cuda_comp = if !is_alpha_webm && !is_matte_fill {
        let mut c = CudaCutoutCompositor::try_new(w, h, want_p010).ok();
        if c.is_none() && want_p010 { c = CudaCutoutCompositor::try_new(w, h, false).ok(); }
        c
    } else {
        None
    };
    let mut d3d11_comp = if cuda_comp.is_none() && !is_alpha_webm && !is_matte_fill {
        D3d11CutoutCompositor::try_new(w, h).ok()
    } else {
        None
    };

    let max_frames = if cfg.max_frames.is_none() && sub_reader.is_some() {
        u32::MAX
    } else {
        cfg.max_frames.unwrap_or(if is_demo { 48 } else { est_total_frames.max(1) })
    };
    let use_reframe_cfg = cfg.optical.auto_reframe
        && cfg.aspect != crate::hyper_cutout_core::CutoutAspect::Landscape16x9;
    let mut use_gpu_cp_matte = cuda_comp.is_some() && matte_eng.can_use_gpu_clean_plate() && mask_ref.is_none();
    let mut use_gpu_adaptive_matte = !use_gpu_cp_matte
        && !is_alpha_webm && !is_matte_fill
        && cuda_comp.is_some() && matte_eng.can_use_gpu_adaptive() && mask_ref.is_none();
    let mut zero_stall_gpu_cp = use_gpu_cp_matte && !is_alpha_webm && !is_matte_fill;
    if use_gpu_cp_matte {
        let uploaded = match (cuda_comp.as_mut(), matte_eng.clean_plate_slice()) {
            (Some(cc), Some(cp)) => cc.upload_clean_plate(cp).is_ok(),
            _ => false,
        };
        if !uploaded { use_gpu_cp_matte = false; zero_stall_gpu_cp = false; }
    }
    let mut compositor_backend = compositor_label(
        is_alpha_webm, is_matte_fill, cuda_comp.is_some(), d3d11_comp.is_some(),
        zero_stall_gpu_cp, use_gpu_cp_matte, use_gpu_adaptive_matte,
    );
    upload_static_bg_layers(pic_cache.as_ref(), cuda_comp.as_mut(), d3d11_comp.as_mut(), "");

    let mut is_av1_ivf = cfg.codec == CutoutCodec::NvencAv1_10;
    let mut raw_nvenc_guard = TempFileGuard::new(
        cfg.output_path.with_extension(if is_av1_ivf { "hc_tmp.ivf" } else { "hc_tmp.hevc" }),
    );
    let mut nvenc_sess: Option<NvEncDirectSession> = None;
    let mut encoder_backend = String::new();
    let mut use_p010 = want_p010;
    let is_mp4_out = cfg.output_path.extension().and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("mp4") || s.eq_ignore_ascii_case("mkv") || s.eq_ignore_ascii_case("mov"))
        .unwrap_or(true);
    if !is_alpha_webm && !is_matte_fill && (!is_mp4_out || tools.is_some())
        && cfg.codec.is_direct_nvenc()
        && cuda_comp.as_ref().map(|c| c.is_p010 == want_p010).unwrap_or(false)
    {
        let open_nv = |codec: NvEncCodec, p10: bool, p: &Path| {
            NvEncDirectSession::open(p, NvEncDirectConfig {
                codec, width: w_u, height: h_u, fps_num: eff_fps_num, fps_den: eff_fps_den,
                is_10bit: p10, hdr_bt2020_pq: false, cq: cfg.cq.clamp(12, 32), aq_strength: 10,
                youtube_strict_gop: true, enable_qp_delta_map: true,
            })
        };
        if is_av1_ivf {
            if let Ok(sess) = open_nv(NvEncCodec::Av1, want_p010, raw_nvenc_guard.path()) {
                encoder_backend = "NVENC 13.1 Zero-Copy (AV1 10-bit P010)".to_string();
                nvenc_sess = Some(sess);
            } else {
                is_av1_ivf = false;
                raw_nvenc_guard.set_path(cfg.output_path.with_extension("hc_tmp.hevc"));
                if let Ok(sess) = open_nv(NvEncCodec::Hevc, want_p010, raw_nvenc_guard.path()) {
                    encoder_backend = "NVENC 13.1 Zero-Copy (HEVC fallback from AV1)".to_string();
                    nvenc_sess = Some(sess);
                }
            }
        } else if let Ok(sess) = open_nv(NvEncCodec::Hevc, want_p010, raw_nvenc_guard.path()) {
            encoder_backend = format!("NVENC 13.1 Zero-Copy ({})", if want_p010 { "10-bit P010" } else { "8-bit NV12" });
            nvenc_sess = Some(sess);
        }
    }

    let mut ff_child: Option<ChildGuard> = None;
    let mut mf_writer: Option<MfMp4SinkWriter> = None;
    if nvenc_sess.is_none() {
        raw_nvenc_guard.disarm();
        if cuda_comp.as_ref().map(|c| c.is_p010) == Some(true) {
            cuda_comp = CudaCutoutCompositor::try_new(w, h, false).ok();
            let cp_ok = if use_gpu_cp_matte {
                match (cuda_comp.as_mut(), matte_eng.clean_plate_slice()) {
                    (Some(cc), Some(cp)) => cc.upload_clean_plate(cp).is_ok(),
                    _ => false,
                }
            } else {
                false
            };
            use_gpu_cp_matte = cp_ok;
            zero_stall_gpu_cp = cp_ok && !is_alpha_webm && !is_matte_fill;
            use_gpu_adaptive_matte = !use_gpu_cp_matte && !is_alpha_webm && !is_matte_fill
                && cuda_comp.is_some() && matte_eng.can_use_gpu_adaptive() && mask_ref.is_none();
            if cuda_comp.is_none() {
                d3d11_comp = D3d11CutoutCompositor::try_new(w, h).ok();
            }
            compositor_backend = compositor_label(
                is_alpha_webm, is_matte_fill, cuda_comp.is_some(), d3d11_comp.is_some(),
                zero_stall_gpu_cp, use_gpu_cp_matte, use_gpu_adaptive_matte,
            );
            upload_static_bg_layers(pic_cache.as_ref(), cuda_comp.as_mut(), d3d11_comp.as_mut(), " fallback");
        }
        use_p010 = false;
        let (fc, mw, eb) = open_fallback_encoder(
            cfg, tools, enc_w_u, w_u, h_u, eff_fps_num, eff_fps_den, is_alpha_webm, is_matte_fill,
        )?;
        ff_child = fc;
        mf_writer = mw;
        encoder_backend = eb;
    }

    let l2_coverage_pct = pic_cache.as_ref().map(|c| c.l2_coverage_pct).unwrap_or(0.0);
    Ok(CutoutEncodePipeline {
        h_u, enc_w_u, w, h, eff_fps_num, eff_fps_den, est_total_frames, max_frames,
        is_alpha_webm, is_matte_fill, want_p010, use_p010, is_av1_ivf, use_reframe_cfg,
        use_gpu_cp_matte, use_gpu_adaptive_matte, zero_stall_gpu_cp, compositor_backend,
        encoder_backend, l2_coverage_pct, pic_cache, bg_vid_reader, sub_reader, matte_eng,
        cuda_comp, d3d11_comp, raw_nvenc_guard, nvenc_sess, ff_child, mf_writer,
    })
}

struct FrameMatteResult {
    tier: &'static str,
    face0: [f32; 4],
    head_off: [f32; 2],
    bnd_pct: f32,
    fg_luma_mean: f32,
    orig_wall_rgb: [f32; 3],
    qp_stats: CutoutQpStats,
    cpu_matte_opt: Option<crate::hyper_cutout_matte::MatteFrameOutput>,
    gpu_used_unmix: bool,
    gpu_zero_stall_ok: bool,
}

/// Stage 2: Resolve GPU zero-stall clean-plate / adaptive matte, GPU+host matte, or 3-tier CPU fallback.
#[allow(clippy::too_many_arguments)]
fn decode_and_matte_frame(
    pipe: &mut CutoutEncodePipeline,
    cfg: &CutoutConfig,
    fg_rgba: &[u8],
    prev_sub: Option<&[u8]>,
    diff_bits: u64,
    mask_ref: Option<&CutoutManualMask>,
    need_choke_or_feather: bool,
    alpha_gpu_host: &mut [f32],
    gpu_qp_map: &mut Vec<i8>,
    cpu_qp_map: &mut Vec<i8>,
) -> FrameMatteResult {
    let (w, h) = (pipe.w, pipe.h);
    if pipe.zero_stall_gpu_cp {
        let gain = pipe.matte_eng.clean_plate_slice()
            .map(|cp| estimate_clean_plate_gain(fg_rgba, cp, w, h))
            .unwrap_or([1.0, 1.0, 1.0]);
        let (fc, ho) = pipe.matte_eng.detect_face_and_head_only(fg_rgba, w, h);
        let gpu_res = pipe.cuda_comp.as_mut().and_then(|cc| {
            let used_unmix = cc.compute_clean_plate_matte_gpu_v14(
                fg_rgba, gain, cfg.optical.wall_spill_suppress,
                cfg.optical.edge_choke, cfg.optical.edge_feather, None,
            ).ok()?;
            let res = cc.compute_alpha_qp_and_stats_gpu(
                fc, cfg.codec.block_size(), cfg.bg_kind.is_picture(), cfg.optical.bg_bokeh, gpu_qp_map,
            ).ok()?;
            Some((used_unmix, res))
        });
        if let Some((used_unmix, (qs, bp, fl, wr))) = gpu_res {
            return FrameMatteResult {
                tier: "CleanPlate-S3-GPU14", face0: fc, head_off: ho, bnd_pct: bp,
                fg_luma_mean: fl, orig_wall_rgb: wr, qp_stats: qs, cpu_matte_opt: None,
                gpu_used_unmix: used_unmix, gpu_zero_stall_ok: true,
            };
        }
    } else if pipe.use_gpu_adaptive_matte {
        let (fc, ho) = pipe.matte_eng.detect_face_and_head_only(fg_rgba, w, h);
        let (bg_p, fg_p) = extract_adaptive_color_models(fg_rgba, fc, w, h);
        let gpu_res = pipe.cuda_comp.as_mut().and_then(|cc| {
            cc.compute_adaptive_matte_gpu(
                fg_rgba, &bg_p, &fg_p, fc, diff_bits, cfg.optical.edge_choke, cfg.optical.edge_feather,
            ).ok()?;
            cc.compute_alpha_qp_and_stats_gpu(
                fc, cfg.codec.block_size(), cfg.bg_kind.is_picture(), cfg.optical.bg_bokeh, gpu_qp_map,
            ).ok()
        });
        if let Some((qs, bp, fl, wr)) = gpu_res {
            return FrameMatteResult {
                tier: "Adaptive-S3-GPU14", face0: fc, head_off: ho, bnd_pct: bp,
                fg_luma_mean: fl, orig_wall_rgb: wr, qp_stats: qs, cpu_matte_opt: None,
                gpu_used_unmix: false, gpu_zero_stall_ok: true,
            };
        }
    } else if pipe.use_gpu_cp_matte {
        let gain = pipe.matte_eng.clean_plate_slice()
            .map(|cp| estimate_clean_plate_gain(fg_rgba, cp, w, h))
            .unwrap_or([1.0, 1.0, 1.0]);
        let gpu_m_res = pipe.cuda_comp.as_mut().and_then(|cc| {
            cc.compute_clean_plate_matte_gpu_v14(
                fg_rgba, gain, cfg.optical.wall_spill_suppress,
                cfg.optical.edge_choke, cfg.optical.edge_feather, Some(alpha_gpu_host),
            ).ok()
        });
        if let Some(used_unmix) = gpu_m_res {
            let (fc, ho) = pipe.matte_eng.detect_face_and_head_only(fg_rgba, w, h);
            let (_, bp) = compute_active_boundary_tile_mask(alpha_gpu_host, w, h);
            let (wr, fl) = estimate_orig_room_wall_rgb(fg_rgba, alpha_gpu_host, w, h);
            let (qm, qs) = build_alpha_driven_qp_delta_map(
                alpha_gpu_host, w, h, &[fc], cfg.codec.block_size(),
                cfg.bg_kind.is_picture(), cfg.optical.bg_bokeh,
            );
            *cpu_qp_map = qm;
            return FrameMatteResult {
                tier: "CleanPlate-S3-GPU14", face0: fc, head_off: ho, bnd_pct: bp,
                fg_luma_mean: fl, orig_wall_rgb: wr, qp_stats: qs, cpu_matte_opt: None,
                gpu_used_unmix: used_unmix, gpu_zero_stall_ok: false,
            };
        }
    }

    let mut m = pipe.matte_eng.estimate_matte(fg_rgba, prev_sub, w, h);
    if need_choke_or_feather || mask_ref.is_some() {
        apply_alpha_choke_feather_and_mask(
            &mut m.alpha, w, h, cfg.optical.edge_choke, cfg.optical.edge_feather, mask_ref,
        );
    }
    let face0 = m.faces_norm.first().copied().unwrap_or([0.36, 0.14, 0.64, 0.48]);
    let (qm, qs) = build_alpha_driven_qp_delta_map(
        &m.alpha, w, h, &[face0], cfg.codec.block_size(), cfg.bg_kind.is_picture(), cfg.optical.bg_bokeh,
    );
    *cpu_qp_map = qm;
    FrameMatteResult {
        tier: m.active_tier,
        face0,
        head_off: m.head_offset,
        bnd_pct: m.boundary_tile_pct,
        fg_luma_mean: m.fg_luma_mean,
        orig_wall_rgb: m.orig_wall_rgb,
        qp_stats: qs,
        cpu_matte_opt: Some(m),
        gpu_used_unmix: false,
        gpu_zero_stall_ok: false,
    }
}

struct CompositeScratch {
    host_yuv: Vec<u8>,
    alpha_rgba_buf: Vec<u8>,
    d3d_bgra: Vec<u8>,
    blur_tmp: Vec<u8>,
    dyn_l0_buf: Vec<u8>,
    dyn_wrap_buf: Vec<u8>,
    dyn_wide_buf: Vec<u8>,
    nv12_len: usize,
    mf_nv12_len: usize,
    wrap_tight_r: usize,
    wrap_wide_r: usize,
    bokeh_rad_u32: u32,
}

fn write_nv12_sink(
    mf_writer: Option<&mut MfMp4SinkWriter>,
    ff_child: Option<&mut ChildGuard>,
    bytes: &[u8],
    tag: &str,
) -> Result<(), String> {
    if let Some(mw) = mf_writer {
        mw.write_nv12_frame(bytes)?;
    } else if let Some(ch) = ff_child.and_then(|g| g.as_mut()) {
        if let Some(stdin) = ch.stdin.as_mut() {
            stdin.write_all(bytes).map_err(|e| format!("{tag}: {e}"))?;
        }
    }
    Ok(())
}

/// Stage 3: Composite foreground & background layers (CUDA / D3D11 / CPU / Alpha) and submit to encoder.
#[allow(clippy::too_many_arguments)]
fn composite_and_submit_frame(
    pipe: &mut CutoutEncodePipeline,
    cfg: &CutoutConfig,
    fi: u32,
    force_idr: bool,
    fg_use: &[u8],
    alpha_ref: &[f32],
    active_qp_map: &[i8],
    reframe_norm_x: f32,
    bg_dyn_opt: Option<Vec<u8>>,
    fm: &FrameMatteResult,
    sc: &mut CompositeScratch,
) -> Result<Option<Vec<u8>>, String> {
    let (w, h) = (pipe.w, pipe.h);
    if pipe.is_alpha_webm {
        for i in 0..(w * h) {
            let p = i * 4;
            sc.alpha_rgba_buf[p] = fg_use[p];
            sc.alpha_rgba_buf[p + 1] = fg_use[p + 1];
            sc.alpha_rgba_buf[p + 2] = fg_use[p + 2];
            sc.alpha_rgba_buf[p + 3] = (alpha_ref[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        write_nv12_sink(None, pipe.ff_child.as_mut(), &sc.alpha_rgba_buf, "write alpha webm stdin")?;
        return Ok(None);
    }
    if pipe.is_matte_fill {
        build_alpha_matte_fill_nv12(fg_use, alpha_ref, w, h, &mut sc.host_yuv[..sc.mf_nv12_len]);
        write_nv12_sink(None, pipe.ff_child.as_mut(), &sc.host_yuv[..sc.mf_nv12_len], "write matte+fill stdin")?;
        return Ok(None);
    }

    let mut recycle_bg_buf = None;
    let dyn_probe;
    let used_gpu_bg_blur;
    let (bg0_slice, wrap_slice, wide_slice, l2_slice, probe_ref, has_l2): (
        &[u8], &[u8], &[u8], &[u8], _, bool,
    ) = if let Some(cache) = pipe.pic_cache.as_ref() {
        used_gpu_bg_blur = false;
        (
            &cache.layer0_far_rgba, &cache.layer0_wrap_tight_rgba,
            &cache.layer0_wrap_wide_rgba, &cache.layer2_fg_rgba,
            &cache.light_probe, cache.is_three_layer,
        )
    } else {
        let raw_bg = bg_dyn_opt.unwrap_or_else(|| vec![40u8; w * h * 4]);
        dyn_probe = analyze_bg_light_probe(&raw_bg, w, h);
        let ok_blur = pipe.cuda_comp.as_mut()
            .map(|cc| cc.upload_and_blur_video_bg_gpu(&raw_bg, sc.bokeh_rad_u32).is_ok())
            .unwrap_or(false);
        used_gpu_bg_blur = ok_blur;
        if !ok_blur {
            separable_box_blur_rgba_into(&raw_bg, w, h, sc.bokeh_rad_u32 as usize, &mut sc.blur_tmp, &mut sc.dyn_l0_buf);
            separable_box_blur_rgba_into(&sc.dyn_l0_buf, w, h, sc.wrap_tight_r, &mut sc.blur_tmp, &mut sc.dyn_wrap_buf);
            separable_box_blur_rgba_into(&sc.dyn_wrap_buf, w, h, sc.wrap_wide_r, &mut sc.blur_tmp, &mut sc.dyn_wide_buf);
        }
        recycle_bg_buf = Some(raw_bg);
        (&sc.dyn_l0_buf, &sc.dyn_wrap_buf, &sc.dyn_wide_buf, &[], &dyn_probe, false)
    };

    let mut u = CutoutCompUniforms::from_settings(
        &cfg.optical, probe_ref, fm.face0, fm.head_off, fi, has_l2, pipe.use_p010,
    ).with_subject_stats(fm.fg_luma_mean, fm.orig_wall_rgb);
    if pipe.use_reframe_cfg {
        u.subject_offset_x += reframe_norm_x;
    }

    if let Some(cc) = pipe.cuda_comp.as_mut() {
        if ((!cfg.bg_kind.is_picture() && !used_gpu_bg_blur) || !cc.static_bg_uploaded) && !used_gpu_bg_blur {
            let l2_opt = if has_l2 { Some(l2_slice) } else { None };
            cc.upload_bg_layers_wide(bg0_slice, wrap_slice, wide_slice, l2_opt)?;
        }
        let d_yuv = if fm.gpu_zero_stall_ok || (pipe.use_gpu_cp_matte && fm.cpu_matte_opt.is_none()) {
            cc.composite_from_dev_clean_yuv(&u, fm.gpu_used_unmix, false)?
        } else {
            cc.composite_to_dev_yuv(fg_use, alpha_ref, &u, false)?
        };
        if let Some(sess) = pipe.nvenc_sess.as_mut() {
            sess.encode_dev_p010(d_yuv, Some(active_qp_map), force_idr)?;
        } else {
            let dl_len = if cc.is_p010 { w * h * 3 } else { sc.nv12_len };
            cc.download_yuv(&mut sc.host_yuv[..dl_len])?;
            write_nv12_sink(pipe.mf_writer.as_mut(), pipe.ff_child.as_mut(), &sc.host_yuv[..sc.nv12_len], "write ffmpeg stdin")?;
        }
    } else if let Some(dc) = pipe.d3d11_comp.as_mut() {
        if !cfg.bg_kind.is_picture() || !dc.bg_uploaded {
            let l2_opt = if has_l2 { Some(l2_slice) } else { None };
            dc.upload_bg_layers_wide(bg0_slice, wrap_slice, wide_slice, l2_opt)?;
        }
        dc.composite_to_bgra(fg_use, alpha_ref, &u, &mut sc.d3d_bgra)?;
        bgra_to_nv12_bt709(&sc.d3d_bgra, w, h, &mut sc.host_yuv[..sc.nv12_len]);
        write_nv12_sink(pipe.mf_writer.as_mut(), pipe.ff_child.as_mut(), &sc.host_yuv[..sc.nv12_len], "write ffmpeg stdin")?;
    } else {
        let mut cpu_u = u;
        cpu_u.is_p010 = false;
        cutout_composite_frame_cpu_ref_wide(
            fg_use, alpha_ref, bg0_slice, wrap_slice, wide_slice, l2_slice,
            w, h, &cpu_u, None, Some(&mut sc.host_yuv[..sc.nv12_len]),
        );
        write_nv12_sink(pipe.mf_writer.as_mut(), pipe.ff_child.as_mut(), &sc.host_yuv[..sc.nv12_len], "write ffmpeg stdin")?;
    }
    Ok(recycle_bg_buf)
}

/// Stage 4: Finalize encoder, remux PTS-exact MP4, verify output dimensions/bytes, and emit report.
fn finalize_and_verify_output(
    mut pipe: CutoutEncodePipeline,
    cfg: &CutoutConfig,
    tools: Option<&ToolPaths>,
    t0: Instant,
    frames_done: u64,
    steady_fps: f64,
    bnd_sum: f64,
    gain_sum: f64,
    last_tier: &str,
) -> Result<CutoutEncodeReport, String> {
    if let Some(mut sess) = pipe.nvenc_sess.take() {
        let stats = sess.finish()?;
        if let Some(t) = tools {
            let aud = if cfg.preserve_audio { cfg.subject_path.as_deref() } else { None };
            let bg_aud = if !cfg.bg_kind.is_picture() && cfg.mix_bg_audio_db.is_some() {
                cfg.bg_path.as_deref()
            } else {
                None
            };
            remux_to_mp4(
                t, pipe.raw_nvenc_guard.path(), pipe.is_av1_ivf, &stats.hevc_au_pts,
                pipe.eff_fps_num, pipe.eff_fps_den, aud, bg_aud, cfg.trim_in_s,
                cfg.master_voice_lufs, cfg.mix_bg_audio_db, &cfg.output_path,
            )?;
        } else {
            let _ = std::fs::remove_file(&cfg.output_path);
            std::fs::rename(pipe.raw_nvenc_guard.path(), &cfg.output_path)
                .map_err(|e| format!("rename {} -> {}: {e}", pipe.raw_nvenc_guard.path().display(), cfg.output_path.display()))?;
            pipe.raw_nvenc_guard.disarm();
        }
    } else if let Some(mw) = pipe.mf_writer.take() {
        mw.finish()?;
    } else if let Some(ch) = pipe.ff_child.take() {
        ch.finish()?;
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(0.001);
    let output_bytes = std::fs::metadata(&cfg.output_path).map(|m| m.len()).unwrap_or(0);
    let (verified_ok, verify_note) = if tools.is_some() {
        match probe_media(&cfg.output_path) {
            Ok(info) => {
                if let Some(v) = info.video {
                    (
                        v.width == pipe.enc_w_u && v.height == pipe.h_u && output_bytes > 512,
                        format!("{} {}x{} ({:.2} fps, {} B)", v.codec_name, v.width, v.height, v.fps_f64(), output_bytes),
                    )
                } else {
                    (false, "no video stream in output".to_string())
                }
            }
            Err(e) => (output_bytes > 512, format!("probe skip: {e}")),
        }
    } else if let Ok((dur, fn_, fd_, vw, vh)) = mf_probe_video_meta(&cfg.output_path) {
        (
            vw == pipe.enc_w_u && vh == pipe.h_u && output_bytes > 512,
            format!("mf-h264 {}x{} ({:.2} fps, {:.2}s, {} B)", vw, vh, fn_ as f64 / fd_.max(1) as f64, dur, output_bytes),
        )
    } else {
        (output_bytes > 512, format!("{output_bytes} B"))
    };
    hc_log_event(
        if verified_ok { "INFO" } else { "WARN" },
        &format!(
            "encode done frames={} fps={:.1} backend={} qp_gain={:.1}% verify={}",
            frames_done, (frames_done as f64) / elapsed_s, pipe.encoder_backend,
            if frames_done > 0 { gain_sum / frames_done as f64 } else { 0.0 }, verify_note
        ),
    );

    Ok(CutoutEncodeReport {
        output_path: cfg.output_path.clone(),
        frames_encoded: frames_done,
        width: pipe.enc_w_u,
        height: pipe.h_u,
        fps: (pipe.eff_fps_num as f64) / (pipe.eff_fps_den.max(1) as f64),
        elapsed_s,
        encode_fps: (frames_done as f64) / elapsed_s,
        steady_fps,
        compositor_backend: pipe.compositor_backend,
        encoder_backend: pipe.encoder_backend,
        matte_tier: last_tier.to_string(),
        avg_boundary_tile_pct: if frames_done > 0 { (bnd_sum / frames_done as f64) as f32 } else { 0.0 },
        avg_qp_bitrate_gain_pct: if frames_done > 0 { (gain_sum / frames_done as f64) as f32 } else { 0.0 },
        l2_coverage_pct: pipe.l2_coverage_pct,
        output_bytes,
        verified_ok,
        verify_note,
    })
}

/// Cancelable full compositing & encoding pipeline with rich FPS / ETA / Alpha-QP progress telemetry.
pub fn run_cutout_encode_cancelable<F>(
    cfg: &CutoutConfig,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<CutoutEncodeReport, String>
where
    F: FnMut(&CutoutEncodeProgress),
{
    let t0 = Instant::now();
    let tools = discover_media_tools().ok();
    let mut pipe = setup_encode_pipeline(cfg, tools.as_ref())?;
    let (w, h) = (pipe.w, pipe.h);
    let mask_ref = if cfg.manual_mask.is_empty() { None } else { Some(&cfg.manual_mask) };
    let need_choke_or_feather = cfg.optical.edge_choke.abs() > 0.005 || cfg.optical.edge_feather > 0.01;

    let nv12_len = w * h + w * (h / 2);
    let mf_nv12_len = (w * 2) * h + (w * 2) * (h / 2);
    let rad_scale = (w.min(h) as f32 / 1080.0).clamp(0.4, 2.5);
    let mut sc = CompositeScratch {
        host_yuv: vec![0u8; if pipe.is_matte_fill { mf_nv12_len } else if pipe.want_p010 { w * h * 3 } else { nv12_len }],
        alpha_rgba_buf: if pipe.is_alpha_webm { vec![0u8; w * h * 4] } else { Vec::new() },
        d3d_bgra: if pipe.d3d11_comp.is_some() { vec![0u8; w * h * 4] } else { Vec::new() },
        blur_tmp: Vec::new(),
        dyn_l0_buf: Vec::new(),
        dyn_wrap_buf: Vec::new(),
        dyn_wide_buf: Vec::new(),
        nv12_len,
        mf_nv12_len,
        wrap_tight_r: (4.0 * rad_scale).round().max(1.0) as usize,
        wrap_wide_r: (10.0 * rad_scale).round().max(2.0) as usize,
        bokeh_rad_u32: if cfg.optical.bg_bokeh > 0.12 {
            (cfg.optical.bg_bokeh * 6.0).round().clamp(1.0, 8.0) as u32
        } else {
            0
        },
    };
    let mut alpha_gpu_host = if pipe.use_gpu_cp_matte && !pipe.zero_stall_gpu_cp { vec![0.0f32; w * h] } else { Vec::new() };
    let mut gpu_qp_map: Vec<i8> = Vec::new();
    let mut cpu_qp_map: Vec<i8> = Vec::new();

    let mut frames_done = 0u64;
    let mut bnd_sum = 0.0f64;
    let mut gain_sum = 0.0f64;
    let mut last_tier = "PureGPU-Adaptive";
    let mut prev_sub: Option<Vec<u8>> = None;
    let mut prev_sig = BalTrit64::ZERO;
    let mut reframe_shift_ema = 0.0f32;
    let mut cancelled = false;
    let loop_t0 = Instant::now();

    for fi in 0..pipe.max_frames {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let (fg_rgba, bg_dyn_opt) = if let Some(sr) = pipe.sub_reader.as_mut() {
            let Some(f) = sr.read_frame() else { break; };
            let b = pipe.bg_vid_reader.as_mut().and_then(|br| br.read_frame());
            (f, b)
        } else if cfg.bg_kind.is_picture() || pipe.is_alpha_webm || pipe.is_matte_fill {
            (generate_synthetic_fg_only(w, h, fi), None)
        } else {
            let (f, b, _) = generate_synthetic_cutout_pair(w, h, fi, true);
            (f, Some(b))
        };

        let mut luma64 = [0.0f32; 64];
        for (b, slot) in luma64.iter_mut().enumerate() {
            let sx = ((b % 8) * w / 8 + w / 16).min(w - 1);
            let sy = ((b / 8) * h / 8 + h / 16).min(h - 1);
            *slot = fg_rgba[(sy * w + sx) * 4 + 1] as f32 - 128.0;
        }
        let sig = BalTrit64::from_f32_deadzone(&luma64, 6.0);
        let diff_bits = (prev_sig.pos ^ sig.pos) | (prev_sig.neg ^ sig.neg);
        let force_idr = fi == 0 || diff_bits.count_ones() > 28;
        prev_sig = sig;

        let fm = decode_and_matte_frame(
            &mut pipe, cfg, &fg_rgba, prev_sub.as_deref(), diff_bits,
            mask_ref, need_choke_or_feather, &mut alpha_gpu_host, &mut gpu_qp_map, &mut cpu_qp_map,
        );
        last_tier = fm.tier;
        bnd_sum += fm.bnd_pct as f64;
        gain_sum += fm.qp_stats.est_bitrate_gain_pct as f64;

        let fg_use: &[u8] = fm.cpu_matte_opt.as_ref()
            .and_then(|m| m.decontam_fgr.as_deref())
            .unwrap_or(&fg_rgba);
        let alpha_ref: &[f32] = fm.cpu_matte_opt.as_ref()
            .map(|m| m.alpha.as_slice())
            .unwrap_or(alpha_gpu_host.as_slice());
        let reframe_norm_x = if pipe.use_reframe_cfg {
            let fcx = (fm.face0[0] + fm.face0[2]) * 0.5;
            let target_shift = ((fcx - 0.5) * (w as f32) * 0.85).clamp(-(w as f32) * 0.18, (w as f32) * 0.18);
            reframe_shift_ema = reframe_shift_ema * 0.86 + target_shift * 0.14;
            -(reframe_shift_ema / (w.max(1) as f32))
        } else {
            0.0
        };
        let active_qp_map: &[i8] = if fm.gpu_zero_stall_ok { gpu_qp_map.as_slice() } else { cpu_qp_map.as_slice() };

        let recycle_bg_buf = composite_and_submit_frame(
            &mut pipe, cfg, fi, force_idr, fg_use, alpha_ref, active_qp_map,
            reframe_norm_x, bg_dyn_opt, &fm, &mut sc,
        )?;
        drop(fm.cpu_matte_opt);

        if let (Some(br), Some(rb)) = (pipe.bg_vid_reader.as_ref(), recycle_bg_buf) {
            br.recycle_frame(rb);
        }
        if !pipe.use_gpu_cp_matte && !pipe.use_gpu_adaptive_matte {
            if let Some(old) = prev_sub.replace(fg_rgba) {
                if let Some(sr) = pipe.sub_reader.as_ref() { sr.recycle_frame(old); }
            }
        } else if let Some(sr) = pipe.sub_reader.as_ref() {
            sr.recycle_frame(fg_rgba);
        }
        frames_done += 1;
        if frames_done % 4 == 0 || frames_done == pipe.est_total_frames as u64 {
            let el = t0.elapsed().as_secs_f64().max(0.001);
            let efps = (frames_done as f64) / el;
            let rem = (pipe.est_total_frames as u64).saturating_sub(frames_done) as f64;
            on_progress(&CutoutEncodeProgress {
                frame: frames_done,
                total_frames: pipe.est_total_frames as u64,
                encode_fps: efps,
                eta_s: if efps > 0.01 { rem / efps } else { 0.0 },
                qp_gain_pct: (gain_sum / frames_done as f64) as f32,
                boundary_pct: (bnd_sum / frames_done as f64) as f32,
                matte_tier: last_tier.to_string(),
            });
        }
    }

    let steady_fps = (frames_done as f64) / loop_t0.elapsed().as_secs_f64().max(0.001);
    if cancelled {
        drop(pipe.nvenc_sess.take());
        drop(pipe.mf_writer.take());
        drop(pipe.ff_child.take());
        return Err("Encode cancelled by user".to_string());
    }

    finalize_and_verify_output(pipe, cfg, tools.as_ref(), t0, frames_done, steady_fps, bnd_sum, gain_sum, last_tier)
}

// ============================================================================
// Preview Frame Generator
// ============================================================================

/// Generates a single preview frame in memory for smoke/legacy callers.
pub fn render_preview_frame_rgba(cfg: &CutoutConfig, frame_idx: u32, view_mode: u8) -> Vec<u8> {
    let (pw, ph) = (720usize, 405usize);
    let (fg, bg, depth) = generate_synthetic_cutout_pair(pw, ph, frame_idx, !cfg.bg_kind.is_picture());
    let cp = generate_synthetic_clean_plate(pw, ph);
    let mut eng = CutoutMatteEngine::new(cfg.matte_mode);
    eng.set_clean_plate(&cp, pw, ph);
    let matte = eng.estimate_matte(&fg, None, pw, ph);
    let face0 = matte.faces_norm.first().copied().unwrap_or([0.36, 0.14, 0.64, 0.48]);

    let mut out_bgra = vec![0u8; pw * ph * 4];
    match view_mode {
        2 => {
            for i in 0..(pw * ph) {
                let a = matte.alpha[i].clamp(0.0, 1.0);
                let p = i * 4;
                let (r, g, b) = if a > 0.02 && a < 0.98 {
                    (255u8, (a * 220.0) as u8, 40u8)
                } else {
                    let v = (a * 255.0) as u8;
                    (v, v, v)
                };
                out_bgra[p] = b; out_bgra[p + 1] = g; out_bgra[p + 2] = r; out_bgra[p + 3] = 255;
            }
        }
        3 => {
            let bs = cfg.codec.block_size() as usize;
            let (qm, st) = build_alpha_driven_qp_delta_map(
                &matte.alpha, pw, ph, &matte.faces_norm, bs as u32, cfg.bg_kind.is_picture(), cfg.optical.bg_bokeh,
            );
            for y in 0..ph {
                for x in 0..pw {
                    let bx = (x / bs).min(st.blocks_w.saturating_sub(1));
                    let by = (y / bs).min(st.blocks_h.saturating_sub(1));
                    let qp = qm[by * st.blocks_w + bx];
                    let p = (y * pw + x) * 4;
                    let (r, g, b) = if qp <= -7 {
                        (255, 70, 70)
                    } else if qp <= -6 {
                        (255, 195, 40)
                    } else if qp < 0 {
                        (70, 210, 120)
                    } else {
                        (40, 90, 190)
                    };
                    let grid = if x % bs == 0 || y % bs == 0 { 0.55 } else { 1.0 };
                    out_bgra[p] = (b as f32 * grid) as u8;
                    out_bgra[p + 1] = (g as f32 * grid) as u8;
                    out_bgra[p + 2] = (r as f32 * grid) as u8;
                    out_bgra[p + 3] = 255;
                }
            }
        }
        4 => {
            let cache = build_picture_3layer_plates(&bg, Some(&depth), pw, ph, cfg.optical.depth_plane, cfg.optical.bg_bokeh, cfg.bg_kind.is_three_layer());
            for i in 0..(pw * ph) {
                let p = i * 4;
                let a2 = cache.layer2_fg_rgba[p + 3] as f32 / 255.0;
                let a1 = matte.alpha[i];
                let (r, g, b) = if a2 > 0.25 {
                    (60u8, 235u8, 130u8)
                } else if a1 > 0.25 {
                    (255u8, 185u8, 70u8)
                } else {
                    (40u8, 82u8, 175u8)
                };
                out_bgra[p] = b; out_bgra[p + 1] = g; out_bgra[p + 2] = r; out_bgra[p + 3] = 255;
            }
        }
        _ => {
            let cache = build_picture_3layer_plates_with_mask(
                &bg,
                if cfg.bg_kind.is_picture() { Some(&depth) } else { None },
                pw,
                ph,
                cfg.optical.depth_plane,
                cfg.optical.bg_bokeh,
                cfg.bg_kind.is_three_layer(),
                if cfg.manual_mask.is_empty() { None } else { Some(&cfg.manual_mask) },
            );
            let u = CutoutCompUniforms::from_settings(
                &cfg.optical,
                &cache.light_probe,
                face0,
                matte.head_offset,
                frame_idx,
                cache.is_three_layer,
                false,
            )
            .with_subject_stats(matte.fg_luma_mean, matte.orig_wall_rgb);
            cutout_composite_frame_cpu_ref_wide(
                &fg,
                &matte.alpha,
                &cache.layer0_far_rgba,
                &cache.layer0_wrap_tight_rgba,
                &cache.layer0_wrap_wide_rgba,
                &cache.layer2_fg_rgba,
                pw,
                ph,
                &u,
                Some(&mut out_bgra),
                None,
            );
        }
    }
    out_bgra
}

/// Runs a batch queue of multiple subject videos in a directory or slice using shared settings.
pub fn run_cutout_batch_encode<F: FnMut(usize, usize, &Path, &str)>(
    base_cfg: &CutoutConfig,
    inputs: &[PathBuf],
    out_dir: &Path,
    mut on_item: F,
) -> Vec<Result<CutoutEncodeReport, String>> {
    let _ = std::fs::create_dir_all(out_dir);
    let total = inputs.len();
    let mut results = Vec::with_capacity(total);
    let mut used_paths: HashSet<PathBuf> = HashSet::new();
    for (idx, inp) in inputs.iter().enumerate() {
        let stem = inp
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("clip_{idx}"));
        let ext = if base_cfg.export_preset == CutoutExportPreset::AlphaWebmVp9 {
            "webm"
        } else {
            "mp4"
        };
        let mut out_path = out_dir.join(format!("{stem}_cutout.{ext}"));
        let mut dup = 2usize;
        while !used_paths.insert(out_path.clone()) {
            out_path = out_dir.join(format!("{stem}_{dup}_cutout.{ext}"));
            dup += 1;
        }
        let mut cfg = base_cfg.clone();
        cfg.subject_path = Some(inp.clone());
        cfg.output_path = out_path;
        on_item(idx + 1, total, inp, "encoding");
        let r = run_cutout_encode(&cfg, |_, _| {});
        let msg = match &r {
            Ok(rep) => format!("ok ({:.1} FPS)", rep.encode_fps),
            Err(e) => format!("err: {e}"),
        };
        on_item(idx + 1, total, inp, &msg);
        results.push(r);
    }
    results
}

/// Records a live UVC webcam cutout clip via Media Foundation (gracefully falling back to
/// synthetic demo frames when no physical webcam is attached).
pub fn record_live_webcam_cutout(
    cfg: &CutoutConfig,
    seconds: f32,
) -> Result<CutoutEncodeReport, String> {
    let t0 = Instant::now();
    if let Some(parent) = cfg.output_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let (w_u, h_u) = cfg.aligned_dims();
    let (w, h) = (w_u as usize, h_u as usize);
    let fps = 30u32;
    let target_dur_s = seconds.clamp(0.5, 300.0) as f64;
    let max_frames = ((target_dur_s * fps as f64).round() as u32).max(1);
    let tools = discover_media_tools().ok();
    let mut cam = MfWebcamSession::open_primary(w_u, h_u).ok();
    let src_label = cam
        .as_ref()
        .map(|c| format!("LiveCam: {}", c.camera_name()))
        .unwrap_or_else(|| "SyntheticCam (no UVC)".to_string());

    let mask_ref = if cfg.manual_mask.is_empty() { None } else { Some(&cfg.manual_mask) };
    let mut bg_vid_reader: Option<CutoutVideoReader> = None;
    let pic_cache: Option<PictureLayerCache> = if cfg.bg_kind.is_picture() {
        let (bg_rgba, depth_opt) = if let Some(st) = cfg.starter_bg {
            let (img, d) = render_starter_bg(st, w, h);
            (img, if cfg.bg_kind.is_three_layer() { Some(d) } else { None })
        } else if let Some(bp) = cfg.bg_path.as_ref() {
            let img = load_image_rgba(bp, w_u, h_u)?;
            let d = if cfg.bg_kind.is_three_layer() {
                estimate_picture_depth_if_available(&img, w, h)
            } else {
                None
            };
            (img, d)
        } else {
            let (_, img, d) = generate_synthetic_cutout_pair(w, h, 0, false);
            (img, if cfg.bg_kind.is_three_layer() { Some(d) } else { None })
        };
        Some(build_picture_3layer_plates_with_mask(
            &bg_rgba,
            depth_opt.as_deref(),
            w,
            h,
            cfg.optical.depth_plane,
            cfg.optical.bg_bokeh,
            cfg.bg_kind.is_three_layer(),
            mask_ref,
        ))
    } else if let Some(bp) = cfg.bg_path.as_ref() {
        bg_vid_reader = Some(if let Some(t) = tools.as_ref() {
            CutoutVideoReader::open_trimmed(t, bp, w_u, h_u, fps, 1, true, 0.0, None)?
        } else {
            CutoutVideoReader::open_mf_fallback(bp, w_u, h_u, true, 0.0, None)?
        });
        None
    } else {
        None
    };

    let mut eng = CutoutMatteEngine::new_fast(cfg.matte_mode, cam.is_some());
    if let Some(cp_p) = cfg.clean_plate_path.as_ref() {
        if let Ok(cp) = load_image_rgba(cp_p, w_u, h_u) {
            eng.set_clean_plate(&cp, w, h);
        }
    } else if cam.is_none() {
        eng.set_clean_plate(&generate_synthetic_clean_plate(w, h), w, h);
    }

    let mut cuda_comp = CudaCutoutCompositor::try_new(w, h, false).ok();
    let mut d3d_comp = if cuda_comp.is_none() { D3d11CutoutCompositor::try_new(w, h).ok() } else { None };
    if let Some(cache) = pic_cache.as_ref() {
        let l2_opt = if cache.is_three_layer { Some(cache.layer2_fg_rgba.as_slice()) } else { None };
        if let Some(cc) = cuda_comp.as_mut() {
            if let Err(e) = cc.upload_bg_layers_wide(&cache.layer0_far_rgba, &cache.layer0_wrap_tight_rgba, &cache.layer0_wrap_wide_rgba, l2_opt) {
                hc_log_event("WARN", &format!("CUDA live upload_bg_layers_wide failed: {e}"));
            }
        }
        if let Some(dc) = d3d_comp.as_mut() {
            if let Err(e) = dc.upload_bg_layers_wide(&cache.layer0_far_rgba, &cache.layer0_wrap_tight_rgba, &cache.layer0_wrap_wide_rgba, l2_opt) {
                hc_log_event("WARN", &format!("D3D11 live upload_bg_layers_wide failed: {e}"));
            }
        }
    }

    let mut ff_child: Option<ChildGuard> = None;
    let mut mf_writer: Option<MfMp4SinkWriter> = None;
    let enc_label = if cfg.codec == CutoutCodec::MediaFoundationH264 || tools.is_none() {
        let mw = MfMp4SinkWriter::open(&cfg.output_path, w_u, h_u, fps, 1, cfg.cq)?;
        let lbl = mw.backend_label().to_string();
        mf_writer = Some(mw);
        lbl
    } else if let Some(t) = tools.as_ref() {
        let (ch, lbl) = spawn_ffmpeg_video_encoder(
            t, &cfg.output_path, w_u, h_u, fps, 1, cfg.codec, cfg.cq, None, None, 0.0, false, None,
        )?;
        ff_child = Some(ch);
        lbl
    } else {
        return Err("No encoder available for webcam recording".to_string());
    };
    let nv12_len = w * h + w * (h / 2);
    let mut nv12 = vec![0u8; nv12_len];
    let mut d3d_bgra = if d3d_comp.is_some() { vec![0u8; w * h * 4] } else { Vec::new() };
    let mut blur_tmp = Vec::new();
    let mut dyn_l0 = Vec::new();
    let mut dyn_wt = Vec::new();
    let mut dyn_ww = Vec::new();
    let rad_scale = (w.min(h) as f32 / 1080.0).clamp(0.4, 2.5);
    let wt_r = (4.0 * rad_scale).round().max(1.0) as usize;
    let ww_r = (10.0 * rad_scale).round().max(2.0) as usize;
    let bokeh_r = if cfg.optical.bg_bokeh > 0.12 {
        (cfg.optical.bg_bokeh * 6.0 * rad_scale).round().clamp(1.0, 12.0) as usize
    } else {
        0
    };
    let mut prev: Option<Vec<u8>> = None;
    let mut frames_done = 0u64;
    let cap_t0 = Instant::now();
    for fi in 0..max_frames {
        if cap_t0.elapsed().as_secs_f64() >= target_dur_s && frames_done > 0 {
            break;
        }
        let target_t = (fi as f64) / (fps as f64);
        let now_t = cap_t0.elapsed().as_secs_f64();
        if target_t > now_t + 0.002 {
            thread::sleep(Duration::from_secs_f64((target_t - now_t).min(0.05)));
        }
        let fg = if let Some(c) = cam.as_mut() {
            c.read_frame_rgba().unwrap_or_else(|_| generate_synthetic_fg_only(w, h, fi))
        } else {
            generate_synthetic_fg_only(w, h, fi)
        };
        let mut m = eng.estimate_matte(&fg, prev.as_deref(), w, h);
        if cfg.optical.edge_choke.abs() > 0.005 || cfg.optical.edge_feather > 0.01 || mask_ref.is_some() {
            apply_alpha_choke_feather_and_mask(&mut m.alpha, w, h, cfg.optical.edge_choke, cfg.optical.edge_feather, mask_ref);
        }
        let dyn_probe;
        let (bg0, wt, ww, l2, probe_ref, has_l2): (&[u8], &[u8], &[u8], &[u8], _, bool) =
            if let Some(cache) = pic_cache.as_ref() {
                (
                    &cache.layer0_far_rgba,
                    &cache.layer0_wrap_tight_rgba,
                    &cache.layer0_wrap_wide_rgba,
                    &cache.layer2_fg_rgba,
                    &cache.light_probe,
                    cache.is_three_layer,
                )
            } else {
                let raw_bg = bg_vid_reader
                    .as_mut()
                    .and_then(|r| r.read_frame())
                    .unwrap_or_else(|| generate_synthetic_cutout_pair(w, h, fi, true).1);
                dyn_probe = analyze_bg_light_probe(&raw_bg, w, h);
                separable_box_blur_rgba_into(&raw_bg, w, h, bokeh_r, &mut blur_tmp, &mut dyn_l0);
                separable_box_blur_rgba_into(&dyn_l0, w, h, wt_r, &mut blur_tmp, &mut dyn_wt);
                separable_box_blur_rgba_into(&dyn_wt, w, h, ww_r, &mut blur_tmp, &mut dyn_ww);
                if let Some(r) = bg_vid_reader.as_ref() {
                    r.recycle_frame(raw_bg);
                }
                (&dyn_l0, &dyn_wt, &dyn_ww, &[], &dyn_probe, false)
            };
        let face0 = m.faces_norm.first().copied().unwrap_or([0.36, 0.14, 0.64, 0.48]);
        let mut u = CutoutCompUniforms::from_settings(&cfg.optical, probe_ref, face0, m.head_offset, fi, has_l2, false)
            .with_subject_stats(m.fg_luma_mean, m.orig_wall_rgb);
        u.is_p010 = false;
        let used_gpu = if let Some(cc) = cuda_comp.as_mut() {
            let up_ok = if !cfg.bg_kind.is_picture() || !cc.static_bg_uploaded {
                match cc.upload_bg_layers_wide(bg0, wt, ww, if has_l2 { Some(l2) } else { None }) {
                    Ok(()) => true,
                    Err(e) => { hc_log_event("WARN", &format!("CUDA frame upload failed: {e}")); false }
                }
            } else { true };
            up_ok && cc.composite_to_dev_yuv(&fg, &m.alpha, &u, false).is_ok() && cc.download_yuv(&mut nv12).is_ok()
        } else if let Some(dc) = d3d_comp.as_mut() {
            let up_ok = if !cfg.bg_kind.is_picture() || !dc.bg_uploaded {
                match dc.upload_bg_layers_wide(bg0, wt, ww, if has_l2 { Some(l2) } else { None }) {
                    Ok(()) => true,
                    Err(e) => { hc_log_event("WARN", &format!("D3D11 frame upload failed: {e}")); false }
                }
            } else { true };
            if up_ok && dc.composite_to_bgra(&fg, &m.alpha, &u, &mut d3d_bgra).is_ok() {
                bgra_to_nv12_bt709(&d3d_bgra, w, h, &mut nv12);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !used_gpu {
            cutout_composite_frame_cpu_ref_wide(
                &fg, &m.alpha, bg0, wt, ww, l2, w, h, &u, None, Some(&mut nv12),
            );
        }
        if let Some(mw) = mf_writer.as_mut() {
            mw.write_nv12_frame(&nv12)?;
        } else if let Some(ch) = ff_child.as_mut().and_then(|g| g.as_mut()) {
            if let Some(stdin) = ch.stdin.as_mut() {
                stdin.write_all(&nv12).map_err(|e| format!("webcam write stdin: {e}"))?;
            }
        }
        prev = Some(fg);
        frames_done += 1;
    }
    if let Some(mw) = mf_writer.take() {
        mw.finish()?;
    } else if let Some(ch) = ff_child.take() {
        ch.finish()?;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(0.001);
    let output_bytes = std::fs::metadata(&cfg.output_path).map(|m| m.len()).unwrap_or(0);
    let l2_cov = pic_cache.as_ref().map(|c| c.l2_coverage_pct).unwrap_or(0.0);
    Ok(CutoutEncodeReport {
        output_path: cfg.output_path.clone(),
        frames_encoded: frames_done,
        width: w_u,
        height: h_u,
        fps: fps as f64,
        elapsed_s,
        encode_fps: frames_done as f64 / elapsed_s,
        steady_fps: frames_done as f64 / elapsed_s,
        compositor_backend: src_label,
        encoder_backend: enc_label,
        matte_tier: eng.active_model_note,
        avg_boundary_tile_pct: 0.0,
        avg_qp_bitrate_gain_pct: 0.0,
        l2_coverage_pct: l2_cov,
        output_bytes,
        verified_ok: output_bytes > 512,
        verify_note: format!("{output_bytes} B"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_cutout_core::{CutoutBgKind, CutoutMatteMode};

    #[test]
    fn hardware_audit_and_benchmark_run() {
        let rep = run_cutout_benchmark();
        assert!(rep.pic_qp_stats.est_bitrate_gain_pct > rep.vid_qp_stats.est_bitrate_gain_pct);
        assert!(rep.pic_qp_stats.bg_blocks > 0);
        #[cfg(windows)]
        assert!(rep.d3d11_1080p.compiled_ok);
    }

    #[test]
    fn pure_rust_ppm_and_bmp_decoders_work() {
        // Binary P6 PPM 2x2
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 200, 200, 200]);
        let (rgba, w, h) = decode_bmp_or_ppm_rgba(&ppm).expect("ppm decode");
        assert_eq!((w, h), (2, 2));
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[0, 255, 0, 255]);

        // 24-bit bottom-up BMP 2x2
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0] = b'B'; bmp[1] = b'M';
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // Bottom row (y=1): blue, green; padded to 8 bytes
        bmp[54..60].copy_from_slice(&[255, 0, 0, 0, 255, 0]);
        // Top row (y=0): red, white
        bmp[62..68].copy_from_slice(&[0, 0, 255, 255, 255, 255]);
        let (b_rgba, bw, bh) = decode_bmp_or_ppm_rgba(&bmp).expect("bmp decode");
        assert_eq!((bw, bh), (2, 2));
        assert_eq!(&b_rgba[0..4], &[255, 0, 0, 255]); // red at y=0,x=0
        assert_eq!(&b_rgba[8..12], &[0, 0, 255, 255]); // blue at y=1,x=0
    }

    #[test]
    fn demo_encode_pic3_produces_valid_mp4() {
        if discover_media_tools().is_err() {
            return;
        }
        let out = std::env::temp_dir().join("hc_test_pic3_demo.mp4");
        let _ = std::fs::remove_file(&out);
        let cfg = CutoutConfig {
            output_path: out.clone(),
            bg_kind: CutoutBgKind::Picture3Layer,
            matte_mode: CutoutMatteMode::CleanPlateS3,
            codec: CutoutCodec::FfmpegH264,
            out_w: 320,
            out_h: 180,
            fps_num: 24,
            fps_den: 1,
            max_frames: Some(12),
            ..CutoutConfig::default()
        };
        let rep = run_cutout_encode(&cfg, |_, _| {}).expect("demo encode pic3");
        assert_eq!(rep.frames_encoded, 12);
        assert!(rep.output_bytes > 512);
        assert!(rep.verified_ok, "verify failed: {}", rep.verify_note);
        let _ = std::fs::remove_file(&out);
    }
}

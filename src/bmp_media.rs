//! Budget Media Player — Stage 1A: Pure-Rust WAV Reader, Hardened Native Windows Media
//! Foundation Decoder (`mfplat.dll` + `mfreadwrite.dll`), Universal `ffmpeg` Pipe Fallback
//! (`.mkv`/`.webm`/`.flv`/`.ts`/`.ogg`/`.opus`/`.avi`/10-bit HEVC/AV1/VP9), and Demo Source.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 3`:
//! `crate::bmp_audio`, `crate::bmp_shaders`, `crate::ide_win32`.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use crate::bmp_audio::WavFileReader;
use crate::ide_win32::to_wide;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug, Default)]
pub struct MediaInfo {
    pub path: String,
    pub display_name: String,
    pub has_video: bool,
    pub has_audio: bool,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub audio_rate_hz: u32,
    pub audio_channels: u16,
    pub duration_s: f64,
    pub backend_name: String,
}

impl MediaInfo {
    pub fn fps_f64(&self) -> f64 {
        if self.fps_den == 0 || self.fps_num == 0 {
            24.0
        } else {
            (self.fps_num as f64) / (self.fps_den as f64)
        }
    }
}

#[derive(Clone, Debug)]
pub struct DecodedVideoFrame {
    pub pts_s: f64,
    pub duration_s: f64,
    pub width: u32,
    pub height: u32,
    pub nv12_y: Vec<u8>,
    pub nv12_uv: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct DecodedAudioChunk {
    pub pts_s: f64,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub interleaved_f32: Vec<f32>,
}

pub enum MediaPacket {
    Video(DecodedVideoFrame),
    Audio(DecodedAudioChunk),
    Eof,
}

pub trait MediaDecoder: Send {
    fn info(&self) -> &MediaInfo;
    fn read_next_packet(&mut self) -> Result<MediaPacket, String>;
    fn seek_seconds(&mut self, sec: f64) -> Result<(), String>;
}

// ============================================================================
// Built-in Live HDR / Optical Flow / 96 kHz Demo Source
// ============================================================================

pub struct SyntheticMediaSource {
    info: MediaInfo,
    vid_idx: u64,
    aud_idx: u64,
    next_is_audio: bool,
}

impl SyntheticMediaSource {
    pub fn new(width: u32, height: u32, fps: u32) -> Self {
        let w = (width / 2) * 2;
        let h = (height / 2) * 2;
        Self {
            info: MediaInfo {
                path: "<demo>".to_string(),
                display_name: "HDR Optical Flow + 96kHz Demo".to_string(),
                has_video: true,
                has_audio: true,
                width: w.max(64),
                height: h.max(64),
                fps_num: fps.max(1),
                fps_den: 1,
                audio_rate_hz: 48_000,
                audio_channels: 2,
                duration_s: 3600.0,
                backend_name: "Synthetic Demo (24fps NV12 + 48kHz)".to_string(),
            },
            vid_idx: 0,
            aud_idx: 0,
            next_is_audio: false,
        }
    }

    fn gen_video_frame(&mut self) -> DecodedVideoFrame {
        let w = self.info.width as usize;
        let h = self.info.height as usize;
        let fps = self.info.fps_f64();
        let t = (self.vid_idx as f64) / fps;
        self.vid_idx += 1;

        let mut y_plane = vec![16u8; w * h];
        let mut uv_plane = vec![128u8; w * (h / 2)];
        let cx = (w as f32) * (0.5 + 0.30 * (t as f32 * 0.9).sin());
        let cy = (h as f32) * (0.45 + 0.22 * (t as f32 * 1.4).cos());
        let rad = (h as f32) * 0.13;
        let rad2 = rad * rad;

        for y in 0..h {
            let fy = y as f32;
            let row = y * w;
            let grad_bg = (22.0 + 48.0 * (fy / (h as f32))) as u8;
            let in_sub_bar = y >= (h * 84 / 100) && y <= (h * 90 / 100);
            for x in 0..w {
                let fx = x as f32;
                let mut luma = grad_bg;
                let grid_x = ((fx + (t as f32) * 60.0) as i32).rem_euclid(64);
                if grid_x < 2 {
                    luma = luma.saturating_add(46);
                }
                let dx = fx - cx;
                let dy = fy - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < rad2 {
                    let nz = (1.0 - d2 / rad2).sqrt();
                    let spec = ((nz * 0.9 + (dx / rad) * -0.25 + (dy / rad) * -0.25).max(0.0)).powf(5.0);
                    let v = 90.0 + 115.0 * nz + 50.0 * spec;
                    luma = v.clamp(16.0, 250.0) as u8;
                }
                if in_sub_bar && x >= (w * 28 / 100) && x <= (w * 72 / 100) {
                    let bx = (x / 8) % 5;
                    let by = (y / 4) % 3;
                    luma = if bx == 0 || by == 0 { 32 } else { 235 };
                }
                y_plane[row + x] = luma;
            }
        }
        for uy in 0..(h / 2) {
            let fy = (uy * 2) as f32;
            let row = uy * w;
            for ux in 0..(w / 2) {
                let fx = (ux * 2) as f32;
                let dx = fx - cx;
                let dy = fy - cy;
                let (u, v) = if dx * dx + dy * dy < rad2 {
                    (86u8, 212u8)
                } else {
                    (144u8, 114u8)
                };
                uv_plane[row + ux * 2] = u;
                uv_plane[row + ux * 2 + 1] = v;
            }
        }

        DecodedVideoFrame {
            pts_s: t,
            duration_s: 1.0 / fps,
            width: self.info.width,
            height: self.info.height,
            nv12_y: y_plane,
            nv12_uv: uv_plane,
        }
    }

    fn gen_audio_chunk(&mut self) -> DecodedAudioChunk {
        let sr = 48_000u32;
        let frames = 1024usize;
        let start_frame = self.aud_idx * (frames as u64);
        let pts_s = (start_frame as f64) / (sr as f64);
        self.aud_idx += 1;

        let chord_freqs = [
            [220.0f32, 261.63, 329.63, 440.0],
            [174.61, 220.0, 261.63, 349.23],
            [196.0, 246.94, 293.66, 392.0],
            [164.81, 220.0, 261.63, 329.63],
        ];
        let mut inter = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = ((start_frame + (i as u64)) as f64) / (sr as f64);
            let chord_idx = ((t * 0.25) as usize) % chord_freqs.len();
            let freqs = &chord_freqs[chord_idx];
            let env = 0.7 + 0.3 * ((t * 2.0 * std::f64::consts::PI * 0.25).sin() as f32);
            let mut l = 0.0f32;
            let mut r = 0.0f32;
            for (k, &f) in freqs.iter().enumerate() {
                let s = ((t * 2.0 * std::f64::consts::PI * (f as f64)).sin()) as f32;
                let pan = (k as f32) / 3.0;
                l += s * (1.0 - 0.5 * pan);
                r += s * (0.5 + 0.5 * pan);
            }
            inter.push(l * 0.14 * env);
            inter.push(r * 0.14 * env);
        }

        DecodedAudioChunk {
            pts_s,
            sample_rate_hz: sr,
            channels: 2,
            interleaved_f32: inter,
        }
    }
}

impl MediaDecoder for SyntheticMediaSource {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn read_next_packet(&mut self) -> Result<MediaPacket, String> {
        let vid_t = (self.vid_idx as f64) / self.info.fps_f64();
        let aud_t = ((self.aud_idx * 1024) as f64) / 48_000.0;
        let pick_audio = if self.next_is_audio {
            aud_t <= vid_t + 0.06
        } else {
            aud_t < vid_t
        };
        self.next_is_audio = !pick_audio;
        if pick_audio {
            Ok(MediaPacket::Audio(self.gen_audio_chunk()))
        } else {
            Ok(MediaPacket::Video(self.gen_video_frame()))
        }
    }

    fn seek_seconds(&mut self, sec: f64) -> Result<(), String> {
        let s = sec.max(0.0);
        self.vid_idx = (s * self.info.fps_f64()) as u64;
        self.aud_idx = ((s * 48_000.0) / 1024.0) as u64;
        Ok(())
    }
}

// ============================================================================
// Pure-Rust WAV Decoder Adapter (`WavFileReader`)
// ============================================================================

struct WavDecoderBox {
    reader: WavFileReader,
    info: MediaInfo,
    frames_read: u64,
}

impl WavDecoderBox {
    fn open(path: &Path) -> Result<Self, String> {
        let r = WavFileReader::open(path)?;
        let info = MediaInfo {
            path: path.to_string_lossy().to_string(),
            display_name: path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "WAV".to_string()),
            has_video: false,
            has_audio: true,
            audio_rate_hz: r.sample_rate_hz,
            audio_channels: r.channels,
            duration_s: r.duration_s(),
            backend_name: format!(
                "Native WAV ({}Hz/{}b {}ch)",
                r.sample_rate_hz, r.bits_per_sample, r.channels
            ),
            ..Default::default()
        };
        Ok(Self {
            reader: r,
            info,
            frames_read: 0,
        })
    }
}

impl MediaDecoder for WavDecoderBox {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn read_next_packet(&mut self) -> Result<MediaPacket, String> {
        let samples = self.reader.read_frames_f32(1024);
        if samples.is_empty() {
            return Ok(MediaPacket::Eof);
        }
        let ch = self.info.audio_channels.max(1) as u64;
        let frames = (samples.len() as u64) / ch;
        let pts_s = (self.frames_read as f64) / (self.info.audio_rate_hz.max(1) as f64);
        self.frames_read = self.frames_read.saturating_add(frames);
        Ok(MediaPacket::Audio(DecodedAudioChunk {
            pts_s,
            sample_rate_hz: self.info.audio_rate_hz,
            channels: self.info.audio_channels,
            interleaved_f32: samples,
        }))
    }

    fn seek_seconds(&mut self, sec: f64) -> Result<(), String> {
        let s = sec.max(0.0);
        self.reader.seek_wav_seconds(s);
        self.frames_read = (s * (self.info.audio_rate_hz as f64)) as u64;
        Ok(())
    }
}

// ============================================================================
// Pixel & PCM Conversion Helpers (Shared by MF Video/Audio Fallback Paths)
// ============================================================================

#[cfg(windows)]
fn mf_convert_i420_to_nv12(
    slice: &[u8],
    w: usize,
    h: usize,
    stride: i32,
) -> (Vec<u8>, Vec<u8>) {
    let abs_stride = (stride.unsigned_abs() as usize).max(w);
    let y_bytes = abs_stride * h;
    let c_stride = abs_stride / 2;
    let c_h = h / 2;
    let c_bytes = c_stride * c_h;
    let mut y_out = vec![16u8; w * h];
    let mut uv_out = vec![128u8; w * c_h];
    for row in 0..h {
        let src_off = row * abs_stride;
        if src_off + w <= slice.len() {
            y_out[row * w..row * w + w].copy_from_slice(&slice[src_off..src_off + w]);
        }
    }
    let u_base = y_bytes;
    let v_base = y_bytes + c_bytes;
    for row in 0..c_h {
        let u_off = u_base + row * c_stride;
        let v_off = v_base + row * c_stride;
        let dst = row * w;
        for x in 0..(w / 2) {
            if u_off + x < slice.len() && v_off + x < slice.len() {
                uv_out[dst + x * 2] = slice[u_off + x];
                uv_out[dst + x * 2 + 1] = slice[v_off + x];
            }
        }
    }
    (y_out, uv_out)
}

#[cfg(windows)]
fn mf_convert_yuy2_to_nv12(
    slice: &[u8],
    w: usize,
    h: usize,
    stride: i32,
) -> (Vec<u8>, Vec<u8>) {
    let abs_stride = (stride.unsigned_abs() as usize).max(w * 2);
    let bottom_up = stride < 0;
    let mut y_out = vec![16u8; w * h];
    let mut uv_out = vec![128u8; w * (h / 2)];
    for row in 0..h {
        let src_row = if bottom_up { h - 1 - row } else { row };
        let src_off = src_row * abs_stride;
        if src_off + w * 2 > slice.len() {
            break;
        }
        let row_bytes = &slice[src_off..src_off + w * 2];
        let y_dst = row * w;
        let uv_dst = (row / 2) * w;
        let mut x = 0usize;
        while x + 1 < w {
            let p = x * 2;
            y_out[y_dst + x] = row_bytes[p];
            y_out[y_dst + x + 1] = row_bytes[p + 2];
            if row % 2 == 0 {
                uv_out[uv_dst + x] = row_bytes[p + 1];
                uv_out[uv_dst + x + 1] = row_bytes[p + 3];
            }
            x += 2;
        }
    }
    (y_out, uv_out)
}

#[cfg(windows)]
fn mf_convert_rgb32_to_nv12(
    slice: &[u8],
    w: usize,
    h: usize,
    stride: i32,
) -> (Vec<u8>, Vec<u8>) {
    let abs_stride = (stride.unsigned_abs() as usize).max(w * 4);
    let bottom_up = stride < 0;
    let mut y_out = vec![16u8; w * h];
    let mut uv_out = vec![128u8; w * (h / 2)];
    for row in 0..h {
        let src_row = if bottom_up { h - 1 - row } else { row };
        let src_off = src_row * abs_stride;
        if src_off + w * 4 > slice.len() {
            break;
        }
        let row_bytes = &slice[src_off..src_off + w * 4];
        let y_dst = row * w;
        let uv_dst = (row / 2) * w;
        for x in 0..w {
            let p = x * 4;
            let b = row_bytes[p] as i32;
            let g = row_bytes[p + 1] as i32;
            let r = row_bytes[p + 2] as i32;
            let yv = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8;
            y_out[y_dst + x] = yv;
            if row % 2 == 0 && x % 2 == 0 && x + 1 < w {
                let uv = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
                let vv = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
                uv_out[uv_dst + x] = uv;
                uv_out[uv_dst + x + 1] = vv;
            }
        }
    }
    (y_out, uv_out)
}

#[cfg(windows)]
fn mf_decode_audio_pcm_to_f32(slice: &[u8], is_float: bool, bits: u16) -> Vec<f32> {
    if is_float && bits == 32 {
        return slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
    }
    match bits {
        8 => slice.iter().map(|&b| ((b as f32) - 128.0) / 128.0).collect(),
        16 => slice
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0)
            .collect(),
        24 => slice
            .chunks_exact(3)
            .map(|c| {
                let v = ((c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16)) << 8 >> 8;
                (v as f32) / 8_388_608.0
            })
            .collect(),
        32 => slice
            .chunks_exact(4)
            .map(|c| (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / 2_147_483_648.0) as f32)
            .collect(),
        _ => slice
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0)
            .collect(),
    }
}

// ============================================================================
// Native Windows Media Foundation Decoder (`mfplat.dll` + `mfreadwrite.dll`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct MediaFoundationAudit {
    pub mfplat_ok: bool,
    pub mfreadwrite_ok: bool,
    pub ffmpeg_fallback_available: bool,
    pub detail: String,
}

#[cfg(windows)]
mod mf_win32 {
    use super::{
        discover_ffmpeg_exe, mf_convert_i420_to_nv12, mf_convert_rgb32_to_nv12,
        mf_convert_yuy2_to_nv12, mf_decode_audio_pcm_to_f32, to_wide, DecodedAudioChunk,
        DecodedVideoFrame, MediaInfo, MediaPacket,
    };
    use crate::bmp_shaders::{com_vfn as vfn, release_com};
    use std::ffi::c_void;
    use std::path::Path;

    const MF_VERSION: u32 = 0x0002_0070;
    const MF_SOURCE_READER_FIRST_VIDEO: u32 = 0xFFFF_FFFC;
    const MF_SOURCE_READER_FIRST_AUDIO: u32 = 0xFFFF_FFFD;
    const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFF_FFFF;
    const MF_SOURCE_READER_ANY_STREAM: u32 = 0xFFFF_FFFE;
    const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x0000_0002;
    const MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED: u32 = 0x0000_0020;

    // Exact verified Windows 10/11 SDK GUIDs (little-endian Data1/Data2/Data3).
    const MF_MT_MAJOR_TYPE: [u8; 16] = [
        0x8e, 0xa1, 0xeb, 0x48, 0xc9, 0xf8, 0x87, 0x46, 0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f,
    ];
    const MF_MT_SUBTYPE: [u8; 16] = [
        0x9a, 0x4c, 0xe3, 0xf7, 0xe8, 0x42, 0x14, 0x47, 0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5,
    ];
    const MF_MT_AUDIO_NUM_CHANNELS: [u8; 16] = [
        0xf5, 0x8b, 0xe4, 0x37, 0x5e, 0x64, 0x5b, 0x4c, 0x89, 0xde, 0xad, 0xa9, 0xe2, 0x9b, 0x69, 0x6a,
    ];
    const MF_MT_AUDIO_SAMPLES_PER_SECOND: [u8; 16] = [
        0xe7, 0xea, 0xae, 0x5f, 0x90, 0x02, 0x31, 0x4c, 0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba,
    ];
    const MF_MT_AUDIO_BITS_PER_SAMPLE: [u8; 16] = [
        0x7f, 0xb5, 0xde, 0xf2, 0xfa, 0x40, 0x64, 0x47, 0xaa, 0x33, 0xed, 0x4f, 0x2d, 0x1f, 0xf6, 0x69,
    ];
    const MF_MT_FRAME_SIZE: [u8; 16] = [
        0x3d, 0xc3, 0x52, 0x16, 0xb2, 0xd6, 0x12, 0x40, 0xb8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xa3, 0x7d,
    ];
    const MF_MT_FRAME_RATE: [u8; 16] = [
        0xe8, 0xa2, 0x59, 0xc4, 0x2c, 0x3d, 0x44, 0x4e, 0xb1, 0x32, 0xfe, 0xe5, 0x15, 0x6c, 0x7b, 0xb0,
    ];
    const MF_MT_DEFAULT_STRIDE: [u8; 16] = [
        0x48, 0x4e, 0x4b, 0x64, 0x02, 0x1e, 0x16, 0x45, 0xb0, 0xeb, 0xc0, 0x1c, 0xa9, 0xd4, 0x9a, 0xc6,
    ];
    const MF_PD_DURATION: [u8; 16] = [
        0x33, 0x0d, 0x99, 0x6c, 0x8e, 0xbb, 0x7a, 0x47, 0x85, 0x98, 0x0d, 0x5d, 0x96, 0xfc, 0xd8, 0x8a,
    ];
    const MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING: [u8; 16] = [
        0x3d, 0x4f, 0x39, 0xfb, 0xf1, 0xcc, 0xee, 0x42, 0xbb, 0xb3, 0xf9, 0xb8, 0x45, 0xd5, 0x68, 0x1d,
    ];
    const MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS: [u8; 16] = [
        0x1c, 0xa9, 0x34, 0xa6, 0x2b, 0x82, 0xb9, 0x41, 0xa4, 0x94, 0x4d, 0xe4, 0x64, 0x36, 0x12, 0xb0,
    ];
    // Fixed Data3 = 0x0010 -> little-endian [0x10, 0x00] (was erroneously [0x00, 0x10]!).
    const MF_MEDIA_TYPE_VIDEO: [u8; 16] = [
        0x76, 0x69, 0x64, 0x73, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_MEDIA_TYPE_AUDIO: [u8; 16] = [
        0x61, 0x75, 0x64, 0x73, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_VIDEO_FORMAT_NV12: [u8; 16] = [
        b'N', b'V', b'1', b'2', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_VIDEO_FORMAT_YUY2: [u8; 16] = [
        b'Y', b'U', b'Y', b'2', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_VIDEO_FORMAT_I420: [u8; 16] = [
        b'I', b'4', b'2', b'0', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_VIDEO_FORMAT_IYUV: [u8; 16] = [
        b'I', b'Y', b'U', b'V', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_VIDEO_FORMAT_RGB32: [u8; 16] = [
        0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    // SDK-verified IID_IMF2DBuffer {7DC9D5F9-9ED9-44ec-9BBF-0600BB589FBB}
    const IID_IMF2DBUFFER: [u8; 16] = [
        0xf9, 0xd5, 0xc9, 0x7d, 0xd9, 0x9e, 0xec, 0x44, 0x9b, 0xbf, 0x06, 0x00, 0xbb, 0x58, 0x9f, 0xbb,
    ];
    const MF_AUDIO_FORMAT_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_AUDIO_FORMAT_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MfVidFmt {
        Nv12,
        Yuy2,
        I420,
        Rgb32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PropVariantI64 {
        vt: u16,
        r1: u16,
        r2: u16,
        r3: u16,
        val: i64,
        pad: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(name: *const u8, hfile: *mut c_void, flags: u32) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    fn mf_dll_plat() -> isize {
        static H: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        *H.get_or_init(|| {
            // SAFETY: Constant NUL-terminated system DLL name loaded once per process from System32.
            unsafe { LoadLibraryExA(b"mfplat.dll\0".as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
        })
    }

    fn mf_dll_rw() -> isize {
        static H: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        *H.get_or_init(|| {
            // SAFETY: Constant NUL-terminated system DLL name loaded once per process from System32.
            unsafe { LoadLibraryExA(b"mfreadwrite.dll\0".as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
        })
    }

    fn mf_dll_ole32() -> isize {
        static H: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        *H.get_or_init(|| {
            // SAFETY: Constant NUL-terminated system DLL name loaded once per process from System32.
            unsafe { LoadLibraryExA(b"ole32.dll\0".as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
        })
    }

    pub fn probe_mf() -> (bool, bool) {
        unsafe {
            let hp = mf_dll_plat();
            let plat = hp != 0 && !GetProcAddress(hp, b"MFStartup\0".as_ptr()).is_null();
            let hr = mf_dll_rw();
            let rw = hr != 0 && !GetProcAddress(hr, b"MFCreateSourceReaderFromURL\0".as_ptr()).is_null();
            (plat, rw)
        }
    }

    unsafe fn mf_ensure_com_mta() {
        let h_ole = mf_dll_ole32();
        if h_ole == 0 {
            return;
        }
        let p_init = GetProcAddress(h_ole, b"CoInitializeEx\0".as_ptr());
        if !p_init.is_null() {
            type FnCoInit = unsafe extern "system" fn(*mut c_void, u32) -> i32;
            // SAFETY: `p_init` is non-null `CoInitializeEx` from `ole32.dll` matching `FnCoInit`.
            let co_init: FnCoInit = std::mem::transmute_copy(&p_init);
            let _ = co_init(std::ptr::null_mut(), 0); // COINIT_MULTITHREADED (ignore RPC_E_CHANGED_MODE)
        }
    }

    unsafe fn mf_query_video_params(reader: *mut c_void, info: &mut MediaInfo) -> (i32, MfVidFmt) {
        type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type FnGetU32 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut u32) -> i32;
        type FnGetU64 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut u64) -> i32;
        type FnGetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut [u8; 16]) -> i32;
        let get_mt: FnGetMt = vfn(reader, 6);
        let mut cur_v: *mut c_void = std::ptr::null_mut();
        let mut stride = 0i32;
        let mut fmt = MfVidFmt::Nv12;
        if get_mt(reader, MF_SOURCE_READER_FIRST_VIDEO, &mut cur_v) == 0 && !cur_v.is_null() {
            let gu64: FnGetU64 = vfn(cur_v, 8);
            let gu32: FnGetU32 = vfn(cur_v, 7);
            let gg: FnGetGuid = vfn(cur_v, 10);
            let mut fs = 0u64;
            if gu64(cur_v, &MF_MT_FRAME_SIZE, &mut fs) == 0 {
                info.width = (((fs >> 32) as u32) / 2).max(1) * 2;
                info.height = (((fs & 0xFFFF_FFFF) as u32) / 2).max(1) * 2;
                info.has_video = info.width > 0 && info.height > 0;
            }
            let mut fr = 0u64;
            if gu64(cur_v, &MF_MT_FRAME_RATE, &mut fr) == 0 && (fr & 0xFFFF_FFFF) > 0 {
                info.fps_num = (fr >> 32) as u32;
                info.fps_den = (fr & 0xFFFF_FFFF) as u32;
            }
            let mut st_u = 0u32;
            if gu32(cur_v, &MF_MT_DEFAULT_STRIDE, &mut st_u) == 0 {
                stride = st_u as i32;
            }
            let mut sub = [0u8; 16];
            if gg(cur_v, &MF_MT_SUBTYPE, &mut sub) == 0 {
                if sub == MF_VIDEO_FORMAT_YUY2 {
                    fmt = MfVidFmt::Yuy2;
                } else if sub == MF_VIDEO_FORMAT_I420 || sub == MF_VIDEO_FORMAT_IYUV {
                    fmt = MfVidFmt::I420;
                } else if sub == MF_VIDEO_FORMAT_RGB32 {
                    fmt = MfVidFmt::Rgb32;
                }
            }
            release_com(cur_v);
        }
        (stride, fmt)
    }

    unsafe fn mf_query_audio_params(reader: *mut c_void, info: &mut MediaInfo) -> (bool, u16) {
        type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type FnGetU32 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut u32) -> i32;
        type FnGetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut [u8; 16]) -> i32;
        let get_mt: FnGetMt = vfn(reader, 6);
        let mut cur_a: *mut c_void = std::ptr::null_mut();
        let mut is_float = true;
        let mut bits = 32u16;
        if get_mt(reader, MF_SOURCE_READER_FIRST_AUDIO, &mut cur_a) == 0 && !cur_a.is_null() {
            let gu32: FnGetU32 = vfn(cur_a, 7);
            let gg: FnGetGuid = vfn(cur_a, 10);
            let mut sr = 0u32;
            let mut ch = 0u32;
            let mut bp = 0u32;
            if gu32(cur_a, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut sr) == 0 && sr > 0 {
                info.audio_rate_hz = sr;
                info.has_audio = true;
            }
            if gu32(cur_a, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch) == 0 && ch > 0 {
                info.audio_channels = ch as u16;
            }
            let mut sub = [0u8; 16];
            if gg(cur_a, &MF_MT_SUBTYPE, &mut sub) == 0 && sub == MF_AUDIO_FORMAT_PCM {
                is_float = false;
                bits = 16;
            }
            if gu32(cur_a, &MF_MT_AUDIO_BITS_PER_SAMPLE, &mut bp) == 0 && bp > 0 {
                bits = bp as u16;
            }
            release_com(cur_a);
        }
        (is_float, bits)
    }

    type FnCreateMt = unsafe extern "system" fn(*mut *mut c_void) -> i32;

    unsafe fn mf_has_native_video_stream(reader: *mut c_void) -> bool {
        type FnGetNat = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
        type FnGetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut [u8; 16]) -> i32;
        let get_nat: FnGetNat = vfn(reader, 5);
        let mut mt: *mut c_void = std::ptr::null_mut();
        if get_nat(reader, MF_SOURCE_READER_FIRST_VIDEO, 0, &mut mt) != 0 || mt.is_null() {
            return false;
        }
        let gg: FnGetGuid = vfn(mt, 10);
        let mut major = [0u8; 16];
        let ok = gg(mt, &MF_MT_MAJOR_TYPE, &mut major) == 0 && major == MF_MEDIA_TYPE_VIDEO;
        release_com(mt);
        ok
    }

    fn is_audio_only_extension(path: &Path) -> bool {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        matches!(
            ext.as_str(),
            "mp3" | "m4a" | "flac" | "wav" | "ogg" | "opus" | "wma" | "aac" | "aiff" | "alac" | "ac3" | "dts" | "mka"
        )
    }

    unsafe fn mf_negotiate_video(
        reader: *mut c_void,
        mf_mt: FnCreateMt,
        info: &mut MediaInfo,
    ) -> (i32, MfVidFmt) {
        type FnSetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *const [u8; 16]) -> i32;
        type FnSetMt = unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void) -> i32;
        type FnSetSel = unsafe extern "system" fn(*mut c_void, u32, i32) -> i32;
        let set_sel: FnSetSel = vfn(reader, 4);
        let set_mt: FnSetMt = vfn(reader, 7);
        let _ = set_sel(reader, MF_SOURCE_READER_FIRST_VIDEO, 1);

        let candidates = [
            (MF_VIDEO_FORMAT_NV12, MfVidFmt::Nv12),
            (MF_VIDEO_FORMAT_YUY2, MfVidFmt::Yuy2),
            (MF_VIDEO_FORMAT_I420, MfVidFmt::I420),
            (MF_VIDEO_FORMAT_IYUV, MfVidFmt::I420),
            (MF_VIDEO_FORMAT_RGB32, MfVidFmt::Rgb32),
        ];
        for (sub_guid, tag) in candidates {
            let mut vmt: *mut c_void = std::ptr::null_mut();
            if mf_mt(&mut vmt) == 0 && !vmt.is_null() {
                let sg: FnSetGuid = vfn(vmt, 24);
                let _ = sg(vmt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
                let _ = sg(vmt, &MF_MT_SUBTYPE, &sub_guid);
                let hr = set_mt(reader, MF_SOURCE_READER_FIRST_VIDEO, std::ptr::null_mut(), vmt);
                release_com(vmt);
                if hr == 0 {
                    let (stride, actual_fmt) = mf_query_video_params(reader, info);
                    if info.has_video {
                        return (stride, if actual_fmt == MfVidFmt::Nv12 { tag } else { actual_fmt });
                    }
                }
            }
        }
        (0, MfVidFmt::Nv12)
    }

    unsafe fn mf_negotiate_audio(
        reader: *mut c_void,
        mf_mt: FnCreateMt,
        info: &mut MediaInfo,
    ) -> (bool, u16) {
        type FnSetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *const [u8; 16]) -> i32;
        type FnSetMt = unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void) -> i32;
        type FnSetSel = unsafe extern "system" fn(*mut c_void, u32, i32) -> i32;
        let set_sel: FnSetSel = vfn(reader, 4);
        let set_mt: FnSetMt = vfn(reader, 7);
        let _ = set_sel(reader, MF_SOURCE_READER_FIRST_AUDIO, 1);

        for sub_guid in [MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM] {
            let mut amt: *mut c_void = std::ptr::null_mut();
            if mf_mt(&mut amt) == 0 && !amt.is_null() {
                let sg: FnSetGuid = vfn(amt, 24);
                let _ = sg(amt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO);
                let _ = sg(amt, &MF_MT_SUBTYPE, &sub_guid);
                let hr = set_mt(reader, MF_SOURCE_READER_FIRST_AUDIO, std::ptr::null_mut(), amt);
                release_com(amt);
                if hr == 0 {
                    let (is_f, bits) = mf_query_audio_params(reader, info);
                    if info.has_audio {
                        return (is_f, bits);
                    }
                }
            }
        }
        (true, 32)
    }

    pub struct NativeMfDecoder {
        reader: *mut c_void,
        info: MediaInfo,
        vid_stride: i32,
        vid_fmt: MfVidFmt,
        vid_stream_idx: Option<u32>,
        aud_stream_idx: Option<u32>,
        aud_is_float: bool,
        aud_bits: u16,
        vid_eof: bool,
        aud_eof: bool,
        fn_shutdown: Option<unsafe extern "system" fn() -> i32>,
    }

    // SAFETY: Used sequentially by a single decoder thread.
    unsafe impl Send for NativeMfDecoder {}

    impl NativeMfDecoder {
        pub fn open(path: &Path) -> Result<Self, String> {
            unsafe {
                mf_ensure_com_mta();
                let hp = mf_dll_plat();
                let hrw = mf_dll_rw();
                if hp == 0 || hrw == 0 {
                    return Err("Media Foundation DLLs unavailable".to_string());
                }
                type FnStartup = unsafe extern "system" fn(u32, u32) -> i32;
                type FnShutdown = unsafe extern "system" fn() -> i32;
                type FnCreateAttr = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
                type FnCreateSr = unsafe extern "system" fn(*const u16, *mut c_void, *mut *mut c_void) -> i32;

                let p_st = GetProcAddress(hp, b"MFStartup\0".as_ptr());
                let p_sh = GetProcAddress(hp, b"MFShutdown\0".as_ptr());
                let p_at = GetProcAddress(hp, b"MFCreateAttributes\0".as_ptr());
                let p_mt = GetProcAddress(hp, b"MFCreateMediaType\0".as_ptr());
                let p_sr = GetProcAddress(hrw, b"MFCreateSourceReaderFromURL\0".as_ptr());
                if p_st.is_null() || p_at.is_null() || p_mt.is_null() || p_sr.is_null() {
                    return Err("Missing Media Foundation entry points".to_string());
                }
                // SAFETY: Verified non-null MF entry points from `mfplat.dll`/`mfreadwrite.dll`.
                let mf_startup: FnStartup = std::mem::transmute_copy(&p_st);
                let fn_shutdown: Option<FnShutdown> = if p_sh.is_null() {
                    None
                } else {
                    // SAFETY: `p_sh` is non-null `MFShutdown` from `mfplat.dll`.
                    Some(std::mem::transmute_copy(&p_sh))
                };
                // SAFETY: Verified non-null `MFCreateAttributes` from `mfplat.dll`.
                let mf_attr: FnCreateAttr = std::mem::transmute_copy(&p_at);
                // SAFETY: Verified non-null `MFCreateMediaType` from `mfplat.dll`.
                let mf_mt: FnCreateMt = std::mem::transmute_copy(&p_mt);
                // SAFETY: Verified non-null `MFCreateSourceReaderFromURL` from `mfreadwrite.dll`.
                let mf_sr: FnCreateSr = std::mem::transmute_copy(&p_sr);

                let st_hr = mf_startup(MF_VERSION, 0);
                if st_hr < 0 {
                    return Err(format!("MFStartup hr=0x{:08X}", st_hr as u32));
                }

                let mut attrs: *mut c_void = std::ptr::null_mut();
                if mf_attr(&mut attrs, 2) == 0 && !attrs.is_null() {
                    type FnSetU32 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], u32) -> i32;
                    let set_u32: FnSetU32 = vfn(attrs, 21);
                    let _ = set_u32(attrs, &MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1);
                    let _ = set_u32(attrs, &MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1);
                }

                let wp = to_wide(&path.to_string_lossy());
                let mut reader: *mut c_void = std::ptr::null_mut();
                let mut rc = mf_sr(wp.as_ptr(), attrs, &mut reader);
                release_com(attrs);
                if rc < 0 || reader.is_null() {
                    // Retry without optional hardware/VP attributes for maximum codec compatibility.
                    rc = mf_sr(wp.as_ptr(), std::ptr::null_mut(), &mut reader);
                }
                if rc < 0 || reader.is_null() {
                    if let Some(sh) = fn_shutdown {
                        let _ = sh();
                    }
                    return Err(format!("MFCreateSourceReaderFromURL hr=0x{:08X}", rc as u32));
                }

                let mut info = MediaInfo {
                    path: path.to_string_lossy().to_string(),
                    display_name: path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "Media".to_string()),
                    fps_num: 24,
                    fps_den: 1,
                    audio_rate_hz: 48_000,
                    audio_channels: 2,
                    backend_name: "Media Foundation (DXVA/NV12)".to_string(),
                    ..Default::default()
                };

                let (mut vid_stride, mut vid_fmt) = mf_negotiate_video(reader, mf_mt, &mut info);
                let (mut aud_is_float, mut aud_bits) = mf_negotiate_audio(reader, mf_mt, &mut info);

                // If the container has a real video stream (non-audio ext) but HW MFT failed to
                // negotiate video, retry with software-only video processing MFT.
                if !is_audio_only_extension(path) && !info.has_video && mf_has_native_video_stream(reader) {
                    release_com(reader);
                    reader = std::ptr::null_mut();
                    let mut sw_attrs: *mut c_void = std::ptr::null_mut();
                    if mf_attr(&mut sw_attrs, 1) == 0 && !sw_attrs.is_null() {
                        type FnSetU32 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], u32) -> i32;
                        let set_u32: FnSetU32 = vfn(sw_attrs, 21);
                        let _ = set_u32(sw_attrs, &MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1);
                    }
                    let rc_sw = mf_sr(wp.as_ptr(), sw_attrs, &mut reader);
                    release_com(sw_attrs);
                    if rc_sw != 0 || reader.is_null() {
                        if let Some(sh) = fn_shutdown {
                            let _ = sh();
                        }
                        return Err(format!("MF SW fallback failed hr=0x{:08X}", rc_sw as u32));
                    }
                    info.has_video = false;
                    info.has_audio = false;
                    let (st2, fm2) = mf_negotiate_video(reader, mf_mt, &mut info);
                    let (af2, ab2) = mf_negotiate_audio(reader, mf_mt, &mut info);
                    vid_stride = st2;
                    vid_fmt = fm2;
                    aud_is_float = af2;
                    aud_bits = ab2;
                }

                // Do NOT silently drop video to AudioOnly if FFmpeg is available to decode both streams.
                if !is_audio_only_extension(path)
                    && !info.has_video
                    && !reader.is_null()
                    && mf_has_native_video_stream(reader)
                    && discover_ffmpeg_exe().is_some()
                {
                    release_com(reader);
                    if let Some(sh) = fn_shutdown {
                        let _ = sh();
                    }
                    return Err(
                        "Media Foundation could not decode video stream (falling back to FFmpeg)"
                            .to_string(),
                    );
                }

                if !info.has_video && !info.has_audio {
                    release_com(reader);
                    if let Some(sh) = fn_shutdown {
                        let _ = sh();
                    }
                    return Err("No playable video or audio streams found".to_string());
                }

                info.backend_name = format!(
                    "Media Foundation ({}/{})",
                    if info.has_video {
                        match vid_fmt {
                            MfVidFmt::Nv12 => "NV12",
                            MfVidFmt::Yuy2 => "YUY2->NV12",
                            MfVidFmt::I420 => "I420->NV12",
                            MfVidFmt::Rgb32 => "RGB32->NV12",
                        }
                    } else {
                        "AudioOnly"
                    },
                    if info.has_audio {
                        if aud_is_float { "F32" } else { "PCM" }
                    } else {
                        "NoAudio"
                    }
                );

                type FnGetPa = unsafe extern "system" fn(*mut c_void, u32, *const [u8; 16], *mut PropVariantI64) -> i32;
                let get_pa: FnGetPa = vfn(reader, 12);
                let mut pv = PropVariantI64::default();
                if get_pa(reader, MF_SOURCE_READER_MEDIASOURCE, &MF_PD_DURATION, &mut pv) == 0 && pv.val > 0 {
                    info.duration_s = (pv.val as f64) / 10_000_000.0;
                }

                let vid_eof = !info.has_video;
                let aud_eof = !info.has_audio;
                Ok(Self {
                    reader,
                    info,
                    vid_stride,
                    vid_fmt,
                    vid_stream_idx: None,
                    aud_stream_idx: None,
                    aud_is_float,
                    aud_bits,
                    vid_eof,
                    aud_eof,
                    fn_shutdown,
                })
            }
        }

        pub fn info(&self) -> &MediaInfo {
            &self.info
        }

        pub fn seek_seconds(&mut self, sec: f64) -> Result<(), String> {
            unsafe {
                type FnSeek = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *const PropVariantI64) -> i32;
                let f: FnSeek = vfn(self.reader, 8);
                let pv = PropVariantI64 {
                    vt: 20, // VT_I8
                    val: (sec.max(0.0) * 10_000_000.0) as i64,
                    ..Default::default()
                };
                let guid_null = [0u8; 16];
                let hr = f(self.reader, &guid_null, &pv);
                if hr < 0 {
                    return Err(format!("Seek failed hr=0x{:08X}", hr as u32));
                }
                self.vid_eof = !self.info.has_video;
                self.aud_eof = !self.info.has_audio;
                Ok(())
            }
        }

        unsafe fn stream_is_video(&mut self, stream_idx: u32) -> Option<bool> {
            if self.vid_stream_idx == Some(stream_idx) {
                return Some(true);
            }
            if self.aud_stream_idx == Some(stream_idx) {
                return Some(false);
            }
            type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type FnGetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut [u8; 16]) -> i32;
            let get_mt: FnGetMt = vfn(self.reader, 6);
            let mut mt: *mut c_void = std::ptr::null_mut();
            if get_mt(self.reader, stream_idx, &mut mt) != 0 || mt.is_null() {
                return None;
            }
            let gg: FnGetGuid = vfn(mt, 10);
            let mut major = [0u8; 16];
            let res = if gg(mt, &MF_MT_MAJOR_TYPE, &mut major) == 0 {
                if major == MF_MEDIA_TYPE_VIDEO {
                    self.vid_stream_idx = Some(stream_idx);
                    Some(true)
                } else if major == MF_MEDIA_TYPE_AUDIO {
                    self.aud_stream_idx = Some(stream_idx);
                    Some(false)
                } else {
                    None
                }
            } else {
                None
            };
            release_com(mt);
            res
        }

        unsafe fn decode_video_nv12(&self, slice: &[u8], pitch_hint: i32) -> (Vec<u8>, Vec<u8>) {
            let w = self.info.width as usize;
            let h = self.info.height as usize;
            let bpp_num = match self.vid_fmt {
                MfVidFmt::Nv12 | MfVidFmt::I420 => 3usize,
                MfVidFmt::Yuy2 => 4usize,
                MfVidFmt::Rgb32 => 8usize,
            };
            let stride_ok = |s: i32| -> bool {
                let ab = s.unsigned_abs() as usize;
                ab >= w && ab.saturating_mul(h).saturating_mul(bpp_num) / 2 <= slice.len()
            };
            let effective_stride = if self.vid_stride != 0 && stride_ok(self.vid_stride) {
                self.vid_stride
            } else if pitch_hint != 0 && stride_ok(pitch_hint) {
                pitch_hint
            } else if h > 0
                && matches!(self.vid_fmt, MfVidFmt::Nv12 | MfVidFmt::I420)
                && slice.len() > w.saturating_mul(h).saturating_mul(3) / 2
                && (slice.len().saturating_mul(2)) % (3 * h) == 0
            {
                ((slice.len() * 2) / (3 * h)) as i32
            } else {
                w as i32
            };
            match self.vid_fmt {
                MfVidFmt::Nv12 => {
                    let stride = (effective_stride.unsigned_abs() as usize).max(w);
                    let mut y_out = vec![16u8; w * h];
                    let mut uv_out = vec![128u8; w * (h / 2)];
                    for row in 0..h {
                        let src_off = row * stride;
                        if src_off + w <= slice.len() {
                            y_out[row * w..row * w + w]
                                .copy_from_slice(&slice[src_off..src_off + w]);
                        }
                    }
                    // Handle 16-row macroblock height alignment (e.g., 1080 -> 1088) when exact.
                    let mut uv_base = stride * h;
                    if stride > 0 {
                        let cand_h = (slice.len() * 2) / (3 * stride);
                        if cand_h >= h && cand_h <= h + 64 && cand_h % 2 == 0 && cand_h * stride * 3 / 2 == slice.len() {
                            uv_base = stride * cand_h;
                        }
                    }
                    for row in 0..(h / 2) {
                        let src_off = uv_base + row * stride;
                        if src_off + w <= slice.len() {
                            uv_out[row * w..row * w + w]
                                .copy_from_slice(&slice[src_off..src_off + w]);
                        }
                    }
                    (y_out, uv_out)
                }
                MfVidFmt::Yuy2 => mf_convert_yuy2_to_nv12(slice, w, h, effective_stride),
                MfVidFmt::I420 => mf_convert_i420_to_nv12(slice, w, h, effective_stride),
                MfVidFmt::Rgb32 => mf_convert_rgb32_to_nv12(slice, w, h, effective_stride),
            }
        }

        pub fn read_next_packet(&mut self) -> Result<MediaPacket, String> {
            if self.vid_eof && self.aud_eof {
                return Ok(MediaPacket::Eof);
            }
            unsafe {
                type FnRead = unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut c_void,
                ) -> i32;
                type FnConv = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
                type FnDur = unsafe extern "system" fn(*mut c_void, *mut i64) -> i32;
                type FnLock = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
                type FnUnlock = unsafe extern "system" fn(*mut c_void) -> i32;

                let read_fn: FnRead = vfn(self.reader, 9);
                loop {
                    let mut stream_idx = 0u32;
                    let mut flags = 0u32;
                    let mut ts = 0i64;
                    let mut sample: *mut c_void = std::ptr::null_mut();
                    let hr = read_fn(
                        self.reader,
                        MF_SOURCE_READER_ANY_STREAM,
                        0,
                        &mut stream_idx,
                        &mut flags,
                        &mut ts,
                        &mut sample,
                    );
                    if hr < 0 {
                        return Err(format!("ReadSample hr=0x{:08X}", hr as u32));
                    }
                    if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) != 0 {
                        if let Some(true) = self.stream_is_video(stream_idx) {
                            let (st, fm) = mf_query_video_params(self.reader, &mut self.info);
                            self.vid_stride = st;
                            self.vid_fmt = fm;
                        } else if let Some(false) = self.stream_is_video(stream_idx) {
                            let (is_f, bp) = mf_query_audio_params(self.reader, &mut self.info);
                            self.aud_is_float = is_f;
                            self.aud_bits = bp;
                        }
                    }
                    if (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                        release_com(sample);
                        match self.stream_is_video(stream_idx) {
                            Some(true) => self.vid_eof = true,
                            Some(false) => self.aud_eof = true,
                            None => {
                                if !self.vid_eof {
                                    self.vid_eof = true;
                                } else {
                                    self.aud_eof = true;
                                }
                            }
                        }
                        if self.vid_eof && self.aud_eof {
                            return Ok(MediaPacket::Eof);
                        }
                        continue;
                    }
                    if sample.is_null() {
                        continue;
                    }

                    let is_video = self.stream_is_video(stream_idx).unwrap_or(false);
                    let get_dur: FnDur = vfn(sample, 37);
                    let mut dur_100ns = 0i64;
                    let _ = get_dur(sample, &mut dur_100ns);

                    let conv: FnConv = vfn(sample, 41);
                    let mut buf: *mut c_void = std::ptr::null_mut();
                    let crc = conv(sample, &mut buf);
                    release_com(sample);
                    if crc < 0 || buf.is_null() {
                        continue;
                    }

                    let mut pitch_hint = 0i32;
                    if is_video && self.vid_stride == 0 {
                        type FnQi = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
                        type FnGetScan = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut i32) -> i32;
                        let qi: FnQi = vfn(buf, 0);
                        let mut b2d: *mut c_void = std::ptr::null_mut();
                        if qi(buf, &IID_IMF2DBUFFER, &mut b2d) == 0 && !b2d.is_null() {
                            let gs: FnGetScan = vfn(b2d, 5);
                            let mut p0: *mut u8 = std::ptr::null_mut();
                            let mut ph = 0i32;
                            if gs(b2d, &mut p0, &mut ph) == 0 && ph != 0 {
                                pitch_hint = ph;
                            }
                            release_com(b2d);
                        }
                    }

                    let lock_fn: FnLock = vfn(buf, 3);
                    let unlock_fn: FnUnlock = vfn(buf, 4);
                    let mut data_ptr: *mut u8 = std::ptr::null_mut();
                    let mut cur_len = 0u32;
                    if lock_fn(buf, &mut data_ptr, std::ptr::null_mut(), &mut cur_len) < 0
                        || data_ptr.is_null()
                        || cur_len == 0
                    {
                        release_com(buf);
                        continue;
                    }
                    // SAFETY: `IMFMediaBuffer::Lock` succeeded with non-null `data_ptr` for `cur_len` bytes.
                    let slice = std::slice::from_raw_parts(data_ptr, cur_len as usize);
                    let pts_s = (ts.max(0) as f64) / 10_000_000.0;
                    let dur_s = (dur_100ns.max(0) as f64) / 10_000_000.0;

                    if is_video && self.info.has_video {
                        let (y_out, uv_out) = self.decode_video_nv12(slice, pitch_hint);
                        let _ = unlock_fn(buf);
                        release_com(buf);
                        return Ok(MediaPacket::Video(DecodedVideoFrame {
                            pts_s,
                            duration_s: if dur_s > 0.0 {
                                dur_s
                            } else {
                                1.0 / self.info.fps_f64()
                            },
                            width: self.info.width,
                            height: self.info.height,
                            nv12_y: y_out,
                            nv12_uv: uv_out,
                        }));
                    } else if !is_video && self.info.has_audio {
                        let inter = mf_decode_audio_pcm_to_f32(
                            slice,
                            self.aud_is_float,
                            self.aud_bits,
                        );
                        let _ = unlock_fn(buf);
                        release_com(buf);
                        return Ok(MediaPacket::Audio(DecodedAudioChunk {
                            pts_s,
                            sample_rate_hz: self.info.audio_rate_hz,
                            channels: self.info.audio_channels,
                            interleaved_f32: inter,
                        }));
                    } else {
                        let _ = unlock_fn(buf);
                        release_com(buf);
                    }
                }
            }
        }
    }

    impl Drop for NativeMfDecoder {
        fn drop(&mut self) {
            unsafe {
                release_com(self.reader);
                if let Some(sh) = self.fn_shutdown {
                    let _ = sh();
                }
            }
        }
    }
}

// ============================================================================
// Universal `ffmpeg` Pipe Decoder (MKV, WebM, FLV, TS, OGG, Opus, AVI, 10-bit)
// ============================================================================

pub fn discover_ffmpeg_exe() -> Option<PathBuf> {
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let p = dir.join("ffmpeg.exe");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(path_os) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path_os) {
            let p = d.join("ffmpeg.exe");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let known = [
        r"C:\Program Files\Shotcut\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
    ];
    for k in known {
        let p = PathBuf::from(k);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(up) = std::env::var("USERPROFILE") {
        let scoop = PathBuf::from(up).join(r"scoop\shims\ffmpeg.exe");
        if scoop.is_file() {
            return Some(scoop);
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let pkgs = PathBuf::from(local).join(r"Microsoft\WinGet\Packages");
        if let Ok(rd) = std::fs::read_dir(&pkgs) {
            for ent in rd.flatten() {
                let p1 = ent.path();
                if let Ok(sub) = std::fs::read_dir(&p1) {
                    for s in sub.flatten() {
                        let cand = s.path().join("bin").join("ffmpeg.exe");
                        if cand.is_file() {
                            return Some(cand);
                        }
                    }
                }
            }
        }
    }
    None
}

fn parse_hms_duration(line: &str) -> Option<f64> {
    let idx = line.find("Duration:")?;
    let after = line[idx + 9..].trim_start();
    let tok = after.split(',').next()?.trim();
    let mut parts = tok.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let s: f64 = parts.next()?.parse().ok()?;
    Some((h * 3600.0 + m * 60.0 + s).max(0.0))
}

fn parse_video_dims_fps(line: &str) -> Option<(u32, u32, u32, u32)> {
    let mut w = 0u32;
    let mut h = 0u32;
    let mut fps_num = 24u32;
    let mut fps_den = 1u32;
    for tok in line.split(|c: char| c == ',' || c.is_whitespace()) {
        if w == 0 {
            if let Some((a, b)) = tok.split_once('x') {
                if let (Ok(pw), Ok(ph)) = (a.parse::<u32>(), b.parse::<u32>()) {
                    if (64..=16384).contains(&pw) && (64..=16384).contains(&ph) {
                        w = (pw / 2) * 2;
                        h = (ph / 2) * 2;
                    }
                }
            }
        }
    }
    let fps_marker = line.find(" fps").or_else(|| line.find(" tbr"));
    if let Some(pos) = fps_marker {
        let before = line[..pos].trim_end();
        if let Some(tok) = before.split(|c: char| c == ',' || c.is_whitespace()).next_back() {
            if let Ok(f) = tok.parse::<f64>() {
                if (1.0..=300.0).contains(&f) {
                    fps_num = (f * 1000.0).round() as u32;
                    fps_den = 1000;
                }
            }
        }
    }
    if w > 0 && h > 0 {
        Some((w, h, fps_num, fps_den))
    } else {
        None
    }
}

fn apply_hidden_flag(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn probe_ffmpeg_stream_info(ffmpeg: &Path, path: &Path) -> Result<MediaInfo, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-protocol_whitelist", "file", "-i"]).arg(path);
    apply_hidden_flag(&mut cmd);
    let out = cmd.output().map_err(|e| format!("ffmpeg probe failed: {e}"))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut info = MediaInfo {
        path: path.to_string_lossy().to_string(),
        display_name: path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "Media".to_string()),
        fps_num: 24,
        fps_den: 1,
        audio_rate_hz: 48_000,
        audio_channels: 2,
        backend_name: "FFmpeg Pipe (Universal NV12+F32)".to_string(),
        ..Default::default()
    };
    let mut swap_wh = false;
    for line in stderr.lines() {
        if let Some(d) = parse_hms_duration(line) {
            info.duration_s = d;
        }
        let low = line.to_ascii_lowercase();
        if (low.contains("displaymatrix: rotation of -90")
            || low.contains("displaymatrix: rotation of 90")
            || (low.contains("rotate") && (low.contains(": 90") || low.contains(": 270") || low.contains(": -90"))))
            && info.has_video
        {
            swap_wh = true;
        }
        if line.contains("Stream #")
            && line.contains("Video:")
            && !low.contains("(attached pic)")
            && !info.has_video
        {
            if let Some((w, h, fnm, fdn)) = parse_video_dims_fps(line) {
                info.width = w;
                info.height = h;
                info.fps_num = fnm;
                info.fps_den = fdn;
                info.has_video = true;
            }
        }
        if line.contains("Stream #") && line.contains("Audio:") && !info.has_audio {
            info.has_audio = true;
            info.audio_rate_hz = 48_000;
            info.audio_channels = 2;
        }
    }
    if swap_wh && info.has_video {
        std::mem::swap(&mut info.width, &mut info.height);
    }
    if !info.has_video && !info.has_audio {
        return Err("FFmpeg found no playable video or audio streams".to_string());
    }
    Ok(info)
}

fn spawn_ffmpeg_pipe(
    ffmpeg: &Path,
    path: &Path,
    start_s: f64,
    is_video: bool,
) -> Result<(Child, ChildStdout), String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-nostdin"]);
    if start_s > 0.01 {
        cmd.args(["-ss", &format!("{start_s:.3}")]);
    }
    cmd.args(["-protocol_whitelist", "file", "-i"]).arg(path);
    if is_video {
        cmd.args([
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-pix_fmt",
            "nv12",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
    } else {
        cmd.args(["-map", "0:a:0", "-vn", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"]);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::null());
    apply_hidden_flag(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn ffmpeg pipe failed: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "ffmpeg stdout pipe missing".to_string())?;
    Ok((child, stdout))
}

struct FfmpegPipeDecoder {
    ffmpeg_path: PathBuf,
    media_path: PathBuf,
    info: MediaInfo,
    vid_child: Option<(Child, ChildStdout)>,
    aud_child: Option<(Child, ChildStdout)>,
    vid_idx: u64,
    aud_idx: u64,
    base_s: f64,
    vid_eof: bool,
    aud_eof: bool,
}

impl FfmpegPipeDecoder {
    fn open(ffmpeg_path: PathBuf, media_path: &Path) -> Result<Self, String> {
        let info = probe_ffmpeg_stream_info(&ffmpeg_path, media_path)?;
        let mut dec = Self {
            ffmpeg_path,
            media_path: media_path.to_path_buf(),
            vid_eof: !info.has_video,
            aud_eof: !info.has_audio,
            info,
            vid_child: None,
            aud_child: None,
            vid_idx: 0,
            aud_idx: 0,
            base_s: 0.0,
        };
        dec.respawn_pipes(0.0)?;
        Ok(dec)
    }

    fn kill_pipes(&mut self) {
        if let Some((mut c, _)) = self.vid_child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some((mut c, _)) = self.aud_child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn respawn_pipes(&mut self, start_s: f64) -> Result<(), String> {
        self.kill_pipes();
        self.base_s = start_s.max(0.0);
        self.vid_idx = 0;
        self.aud_idx = 0;
        self.vid_eof = !self.info.has_video;
        self.aud_eof = !self.info.has_audio;
        if self.info.has_video {
            self.vid_child = Some(spawn_ffmpeg_pipe(
                &self.ffmpeg_path,
                &self.media_path,
                self.base_s,
                true,
            )?);
        }
        if self.info.has_audio {
            self.aud_child = Some(spawn_ffmpeg_pipe(
                &self.ffmpeg_path,
                &self.media_path,
                self.base_s,
                false,
            )?);
        }
        Ok(())
    }

    fn read_video_frame(&mut self) -> Option<DecodedVideoFrame> {
        let (_, ref mut out) = self.vid_child.as_mut()?;
        let w = self.info.width as usize;
        let h = self.info.height as usize;
        let mut y_buf = vec![0u8; w * h];
        let mut uv_buf = vec![0u8; w * (h / 2)];
        if out.read_exact(&mut y_buf).is_err() || out.read_exact(&mut uv_buf).is_err() {
            self.vid_eof = true;
            return None;
        }
        let fps = self.info.fps_f64();
        let pts_s = self.base_s + (self.vid_idx as f64) / fps;
        self.vid_idx += 1;
        Some(DecodedVideoFrame {
            pts_s,
            duration_s: 1.0 / fps,
            width: self.info.width,
            height: self.info.height,
            nv12_y: y_buf,
            nv12_uv: uv_buf,
        })
    }

    fn read_audio_chunk(&mut self) -> Option<DecodedAudioChunk> {
        let (_, ref mut out) = self.aud_child.as_mut()?;
        let want_bytes = 1024 * 2 * 4;
        let mut raw = vec![0u8; want_bytes];
        let mut got = 0usize;
        while got < want_bytes {
            match out.read(&mut raw[got..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => got += n,
            }
        }
        let aligned = (got / 8) * 8;
        if aligned == 0 {
            self.aud_eof = true;
            return None;
        }
        let samples: Vec<f32> = raw[..aligned]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let frames = (aligned / 8) as u64;
        let pts_s = self.base_s + (self.aud_idx as f64) / 48_000.0;
        self.aud_idx += frames;
        Some(DecodedAudioChunk {
            pts_s,
            sample_rate_hz: 48_000,
            channels: 2,
            interleaved_f32: samples,
        })
    }
}

impl MediaDecoder for FfmpegPipeDecoder {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn read_next_packet(&mut self) -> Result<MediaPacket, String> {
        loop {
            if self.vid_eof && self.aud_eof {
                return Ok(MediaPacket::Eof);
            }
            let vid_t = self.base_s + (self.vid_idx as f64) / self.info.fps_f64();
            let aud_t = self.base_s + (self.aud_idx as f64) / 48_000.0;
            let take_audio = !self.aud_eof && (self.vid_eof || aud_t <= vid_t + 0.04);
            if take_audio {
                if let Some(a) = self.read_audio_chunk() {
                    return Ok(MediaPacket::Audio(a));
                }
            } else if let Some(v) = self.read_video_frame() {
                return Ok(MediaPacket::Video(v));
            }
        }
    }

    fn seek_seconds(&mut self, sec: f64) -> Result<(), String> {
        self.respawn_pipes(sec)
    }
}

impl Drop for FfmpegPipeDecoder {
    fn drop(&mut self) {
        self.kill_pipes();
    }
}

// ============================================================================
// Public Probe & Universal Decoder Ladder
// ============================================================================

pub fn probe_media_foundation() -> MediaFoundationAudit {
    #[cfg(windows)]
    {
        let (plat, rw) = mf_win32::probe_mf();
        let ff = discover_ffmpeg_exe();
        let has_ff = ff.is_some();
        let detail = match (plat && rw, ff) {
            (true, Some(p)) => format!(
                "Media Foundation DXVA/NV12+YUY2+RGB32 + PCM/F32 + FFmpeg fallback ({})",
                p.display()
            ),
            (true, None) => {
                "Media Foundation DXVA/NV12+YUY2+RGB32 + PCM/F32 ready (no FFmpeg needed for MP4/WAV/MP3/M4A/FLAC)".to_string()
            }
            (false, Some(p)) => format!("FFmpeg universal pipe ready ({})", p.display()),
            (false, None) => "Media Foundation incomplete and FFmpeg not found".to_string(),
        };
        MediaFoundationAudit {
            mfplat_ok: plat,
            mfreadwrite_ok: rw,
            ffmpeg_fallback_available: has_ff,
            detail,
        }
    }
    #[cfg(not(windows))]
    {
        MediaFoundationAudit::default()
    }
}

/// Opens ANY video or audio file via:
/// 1) Pure-Rust `WavFileReader` (for PCM/float `.wav`),
/// 2) Native Windows Media Foundation (`NV12`/`YUY2`/`RGB32` + `F32`/`PCM` DXVA),
/// 3) Universal `ffmpeg` pipe fallback (`.mkv`, `.webm`, `.flv`, `.ts`, `.ogg`, `.opus`, `.avi`, 10-bit).
pub fn open_media_file(path: &Path) -> Result<Box<dyn MediaDecoder>, String> {
    if !path.is_file() {
        return Err(format!("File not found: {}", path.display()));
    }
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    // 1) Pure-Rust WAV fast path (8/16/24/32-bit PCM, 32-bit float, WAVE_FORMAT_EXTENSIBLE).
    if ext == "wav" {
        if let Ok(wav) = WavDecoderBox::open(path) {
            return Ok(Box::new(wav));
        }
    }

    #[cfg(windows)]
    let mf_err: String;
    #[cfg(not(windows))]
    let mf_err = String::new();
    let prefer_ffmpeg = matches!(
        ext.as_str(),
        "mkv" | "webm" | "flv" | "ts" | "m2ts" | "vob" | "ogg" | "opus" | "ogv" | "ac3" | "dts" | "mka"
    );

    if prefer_ffmpeg {
        if let Some(ff) = discover_ffmpeg_exe() {
            if let Ok(dec) = FfmpegPipeDecoder::open(ff, path) {
                return Ok(Box::new(dec));
            }
        }
    }

    // 2) Native Windows Media Foundation (zero external tools, DXVA).
    #[cfg(windows)]
    {
        struct MfBox(mf_win32::NativeMfDecoder);
        impl MediaDecoder for MfBox {
            fn info(&self) -> &MediaInfo {
                self.0.info()
            }
            fn read_next_packet(&mut self) -> Result<MediaPacket, String> {
                self.0.read_next_packet()
            }
            fn seek_seconds(&mut self, sec: f64) -> Result<(), String> {
                self.0.seek_seconds(sec)
            }
        }
        match mf_win32::NativeMfDecoder::open(path) {
            Ok(d) => return Ok(Box::new(MfBox(d))),
            Err(e) => mf_err = e,
        }
    }

    // 3) Universal FFmpeg pipe fallback for anything Media Foundation rejected.
    if let Some(ff) = discover_ffmpeg_exe() {
        match FfmpegPipeDecoder::open(ff, path) {
            Ok(dec) => return Ok(Box::new(dec)),
            Err(fe) => {
                return Err(format!("MF failed ({mf_err}); FFmpeg failed ({fe})"));
            }
        }
    }

    if mf_err.is_empty() {
        Err("No compatible decoder available (install FFmpeg for exotic formats)".to_string())
    } else {
        Err(format!("Decode failed: {mf_err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_demo_generates_valid_nv12_and_audio() {
        let mut src = SyntheticMediaSource::new(640, 360, 24);
        assert!(src.info().has_video && src.info().has_audio);
        let mut got_v = false;
        let mut got_a = false;
        for _ in 0..8 {
            match src.read_next_packet().expect("packet") {
                MediaPacket::Video(v) => {
                    assert_eq!(v.nv12_y.len(), 640 * 360);
                    assert_eq!(v.nv12_uv.len(), 640 * 180);
                    got_v = true;
                }
                MediaPacket::Audio(a) => {
                    assert_eq!(a.sample_rate_hz, 48_000);
                    assert_eq!(a.channels, 2);
                    assert_eq!(a.interleaved_f32.len(), 2048);
                    got_a = true;
                }
                MediaPacket::Eof => break,
            }
        }
        assert!(got_v && got_a);
    }

    #[test]
    fn mf_probe_finds_windows_dlls() {
        let a = probe_media_foundation();
        #[cfg(windows)]
        assert!(a.mfplat_ok && a.mfreadwrite_ok);
        let _ = a;
    }

    #[test]
    fn ffmpeg_stderr_parsers_extract_geometry_and_duration() {
        assert_eq!(parse_hms_duration("  Duration: 01:02:03.50, start: 0.000000"), Some(3723.5));
        let v = parse_video_dims_fps(
            "  Stream #0:0: Video: h264, yuv420p, 1920x1080 [SAR 1:1], 29.97 fps, 30 tbr",
        );
        assert_eq!(v, Some((1920, 1080, 29970, 1000)));
    }
}

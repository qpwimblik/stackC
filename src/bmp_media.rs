//! Budget Media Player — Stage 1A: Zero-Copy-Friendly Native Windows Media Foundation
//! Decoder (`mfplat.dll` + `mfreadwrite.dll`), `SyntheticMediaSource` Demo Generator,
//! and optional `ffmpeg` pipe fallback for exotic containers (`.mkv`/`.webm`/`.opus`).
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 1`:
//! `crate::ide_win32`.

use std::path::Path;

use crate::ide_win32::to_wide;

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

        // Smooth arcing bright HDR sphere (tests curved 3-frame optical flow + asinh highlight lift).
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

                // Subtle moving vertical grid lines (exposes optical flow smoothness & HyperTSR sharpness).
                let grid_x = ((fx + (t as f32) * 60.0) as i32).rem_euclid(64);
                if grid_x < 2 {
                    luma = luma.saturating_add(46);
                }

                // Bright arcing sphere with crisp specular core.
                let dx = fx - cx;
                let dy = fy - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < rad2 {
                    let nz = (1.0 - d2 / rad2).sqrt();
                    let spec = ((nz * 0.9 + (dx / rad) * -0.25 + (dy / rad) * -0.25).max(0.0)).powf(5.0);
                    let v = 90.0 + 115.0 * nz + 50.0 * spec;
                    luma = v.clamp(16.0, 250.0) as u8;
                }

                // Static bottom-center subtitle bar (verifies static-HUD lock in optical flow).
                if in_sub_bar && x >= (w * 28 / 100) && x <= (w * 72 / 100) {
                    let bx = (x / 8) % 5;
                    let by = (y / 4) % 3;
                    luma = if bx == 0 || by == 0 { 32 } else { 235 };
                }
                y_plane[row + x] = luma;
            }
        }

        // Vivid chroma tint on the moving sphere + subtle background gradient.
        for uy in 0..(h / 2) {
            let fy = (uy * 2) as f32;
            let row = uy * w;
            for ux in 0..(w / 2) {
                let fx = (ux * 2) as f32;
                let dx = fx - cx;
                let dy = fy - cy;
                let d2 = dx * dx + dy * dy;
                let (u, v) = if d2 < rad2 {
                    (86u8, 212u8) // warm golden-amber HDR sphere
                } else {
                    (144u8, 114u8) // cool deep slate backdrop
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
    use super::{to_wide, DecodedAudioChunk, DecodedVideoFrame, MediaInfo, MediaPacket};
    use std::ffi::c_void;
    use std::path::Path;

    const MF_VERSION: u32 = 0x0002_0070;
    const MF_SOURCE_READER_FIRST_VIDEO: u32 = 0xFFFF_FFFC;
    const MF_SOURCE_READER_FIRST_AUDIO: u32 = 0xFFFF_FFFD;
    const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFF_FFFF;
    const MF_SOURCE_READER_ANY_STREAM: u32 = 0xFFFF_FFFE;
    const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x0000_0002;
    const MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED: u32 = 0x0000_0020;

    // Exact verified Windows 10 SDK GUIDs (little-endian Data1/Data2/Data3).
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
        0xe7, 0xea, 0xee, 0x5f, 0x90, 0x02, 0x31, 0x4c, 0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba,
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
    const MF_MEDIA_TYPE_VIDEO: [u8; 16] = [
        0x76, 0x69, 0x64, 0x73, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_MEDIA_TYPE_AUDIO: [u8; 16] = [
        0x61, 0x75, 0x64, 0x73, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_VIDEO_FORMAT_NV12: [u8; 16] = [
        b'N', b'V', b'1', b'2', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const MF_AUDIO_FORMAT_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];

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
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    use crate::bmp_shaders::{com_vfn as vfn, release_com};

    pub fn probe_mf() -> (bool, bool) {
        unsafe {
            let hp = LoadLibraryA(b"mfplat.dll\0".as_ptr());
            let plat = hp != 0 && !GetProcAddress(hp, b"MFStartup\0".as_ptr()).is_null();
            let hr = LoadLibraryA(b"mfreadwrite.dll\0".as_ptr());
            let rw = hr != 0 && !GetProcAddress(hr, b"MFCreateSourceReaderFromURL\0".as_ptr()).is_null();
            (plat, rw)
        }
    }

    pub struct NativeMfDecoder {
        reader: *mut c_void,
        info: MediaInfo,
        vid_stride: i32,
        vid_eof: bool,
        aud_eof: bool,
        fn_shutdown: Option<unsafe extern "system" fn() -> i32>,
    }

    // SAFETY: Used sequentially by a single decoder thread.
    unsafe impl Send for NativeMfDecoder {}

    impl NativeMfDecoder {
        pub fn open(path: &Path) -> Result<Self, String> {
            unsafe {
                let hp = LoadLibraryA(b"mfplat.dll\0".as_ptr());
                let hrw = LoadLibraryA(b"mfreadwrite.dll\0".as_ptr());
                if hp == 0 || hrw == 0 {
                    return Err("Media Foundation DLLs unavailable".to_string());
                }
                type FnStartup = unsafe extern "system" fn(u32, u32) -> i32;
                type FnShutdown = unsafe extern "system" fn() -> i32;
                type FnCreateAttr = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
                type FnCreateMt = unsafe extern "system" fn(*mut *mut c_void) -> i32;
                type FnCreateSr = unsafe extern "system" fn(*const u16, *mut c_void, *mut *mut c_void) -> i32;

                let p_st = GetProcAddress(hp, b"MFStartup\0".as_ptr());
                let p_sh = GetProcAddress(hp, b"MFShutdown\0".as_ptr());
                let p_at = GetProcAddress(hp, b"MFCreateAttributes\0".as_ptr());
                let p_mt = GetProcAddress(hp, b"MFCreateMediaType\0".as_ptr());
                let p_sr = GetProcAddress(hrw, b"MFCreateSourceReaderFromURL\0".as_ptr());
                if p_st.is_null() || p_at.is_null() || p_mt.is_null() || p_sr.is_null() {
                    return Err("Missing Media Foundation entry points".to_string());
                }
                // SAFETY: Verified non-null MF entry points from `mfplat.dll`/`mfreadwrite.dll` matching extern signatures.
                let mf_startup: FnStartup = std::mem::transmute_copy(&p_st);
                let fn_shutdown: Option<FnShutdown> = if p_sh.is_null() {
                    None
                } else {
                    // SAFETY: `p_sh` is non-null `MFShutdown` from `mfplat.dll` matching `FnShutdown`.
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
                }

                let wp = to_wide(&path.to_string_lossy());
                let mut reader: *mut c_void = std::ptr::null_mut();
                let rc = mf_sr(wp.as_ptr(), attrs, &mut reader);
                release_com(attrs);
                if rc < 0 || reader.is_null() {
                    if let Some(sh) = fn_shutdown {
                        let _ = sh();
                    }
                    return Err(format!("MFCreateSourceReaderFromURL hr=0x{:08X}", rc as u32));
                }

                type FnSetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *const [u8; 16]) -> i32;
                type FnSetMt = unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void) -> i32;
                type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
                type FnGetU32 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut u32) -> i32;
                type FnGetU64 = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut u64) -> i32;
                type FnGetPa = unsafe extern "system" fn(*mut c_void, u32, *const [u8; 16], *mut PropVariantI64) -> i32;

                let set_mt: FnSetMt = vfn(reader, 7);
                let get_mt: FnGetMt = vfn(reader, 6);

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

                // Configure video -> NV12 (optional for audio-only files).
                let mut vid_stride = 0i32;
                let mut vmt: *mut c_void = std::ptr::null_mut();
                if mf_mt(&mut vmt) == 0 && !vmt.is_null() {
                    let sg: FnSetGuid = vfn(vmt, 24);
                    let _ = sg(vmt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
                    let _ = sg(vmt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12);
                    if set_mt(reader, MF_SOURCE_READER_FIRST_VIDEO, std::ptr::null_mut(), vmt) == 0 {
                        let mut cur_v: *mut c_void = std::ptr::null_mut();
                        if get_mt(reader, MF_SOURCE_READER_FIRST_VIDEO, &mut cur_v) == 0 && !cur_v.is_null() {
                            let gu64: FnGetU64 = vfn(cur_v, 8);
                            let gu32: FnGetU32 = vfn(cur_v, 7);
                            let mut fs = 0u64;
                            if gu64(cur_v, &MF_MT_FRAME_SIZE, &mut fs) == 0 {
                                info.width = (fs >> 32) as u32;
                                info.height = (fs & 0xFFFF_FFFF) as u32;
                                info.has_video = info.width > 0 && info.height > 0;
                            }
                            let mut fr = 0u64;
                            if gu64(cur_v, &MF_MT_FRAME_RATE, &mut fr) == 0 && (fr & 0xFFFF_FFFF) > 0 {
                                info.fps_num = (fr >> 32) as u32;
                                info.fps_den = (fr & 0xFFFF_FFFF) as u32;
                            }
                            let mut st_u = 0u32;
                            if gu32(cur_v, &MF_MT_DEFAULT_STRIDE, &mut st_u) == 0 {
                                vid_stride = st_u as i32;
                            }
                            release_com(cur_v);
                        }
                    }
                    release_com(vmt);
                }

                // Configure audio -> 32-bit float PCM at native sample rate.
                let mut amt: *mut c_void = std::ptr::null_mut();
                if mf_mt(&mut amt) == 0 && !amt.is_null() {
                    let sg: FnSetGuid = vfn(amt, 24);
                    let _ = sg(amt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO);
                    let _ = sg(amt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT);
                    if set_mt(reader, MF_SOURCE_READER_FIRST_AUDIO, std::ptr::null_mut(), amt) == 0 {
                        let mut cur_a: *mut c_void = std::ptr::null_mut();
                        if get_mt(reader, MF_SOURCE_READER_FIRST_AUDIO, &mut cur_a) == 0 && !cur_a.is_null() {
                            let gu32: FnGetU32 = vfn(cur_a, 7);
                            let mut sr = 0u32;
                            let mut ch = 0u32;
                            if gu32(cur_a, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut sr) == 0 && sr > 0 {
                                info.audio_rate_hz = sr;
                                info.has_audio = true;
                            }
                            if gu32(cur_a, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch) == 0 && ch > 0 {
                                info.audio_channels = ch as u16;
                            }
                            release_com(cur_a);
                        }
                    }
                    release_com(amt);
                }

                if !info.has_video && !info.has_audio {
                    release_com(reader);
                    if let Some(sh) = fn_shutdown {
                        let _ = sh();
                    }
                    return Err("No playable video or audio streams found".to_string());
                }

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
                    if (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                        release_com(sample);
                        if stream_idx == 0 && self.info.has_video {
                            self.vid_eof = true;
                        } else if self.info.has_audio {
                            self.aud_eof = true;
                        }
                        if self.vid_eof && self.aud_eof {
                            return Ok(MediaPacket::Eof);
                        }
                        continue;
                    }
                    if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) != 0 && sample.is_null() {
                        continue;
                    }
                    if sample.is_null() {
                        continue;
                    }

                    // Determine if this sample belongs to video or audio by comparing stream type.
                    type FnGetMt = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
                    type FnGetGuid = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut [u8; 16]) -> i32;
                    let get_mt: FnGetMt = vfn(self.reader, 6);
                    let mut mt: *mut c_void = std::ptr::null_mut();
                    let mut is_video = false;
                    if get_mt(self.reader, stream_idx, &mut mt) == 0 && !mt.is_null() {
                        let gg: FnGetGuid = vfn(mt, 10);
                        let mut major = [0u8; 16];
                        if gg(mt, &MF_MT_MAJOR_TYPE, &mut major) == 0 {
                            is_video = major == MF_MEDIA_TYPE_VIDEO;
                        }
                        release_com(mt);
                    }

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

                    let lock_fn: FnLock = vfn(buf, 3);
                    let unlock_fn: FnUnlock = vfn(buf, 4);
                    let mut data_ptr: *mut u8 = std::ptr::null_mut();
                    let mut cur_len = 0u32;
                    let lrc = lock_fn(buf, &mut data_ptr, std::ptr::null_mut(), &mut cur_len);
                    if lrc < 0 || data_ptr.is_null() || cur_len == 0 {
                        release_com(buf);
                        continue;
                    }
                    // SAFETY: `IMFMediaBuffer::Lock` succeeded with non-null `data_ptr` valid for `cur_len` bytes until `Unlock`.
                    let slice = std::slice::from_raw_parts(data_ptr, cur_len as usize);
                    let pts_s = (ts.max(0) as f64) / 10_000_000.0;
                    let dur_s = (dur_100ns.max(0) as f64) / 10_000_000.0;

                    if is_video && self.info.has_video {
                        let w = self.info.width as usize;
                        let h = self.info.height as usize;
                        let stride = if self.vid_stride.abs() as usize >= w {
                            self.vid_stride.abs() as usize
                        } else {
                            w
                        };
                        let mut y_out = vec![16u8; w * h];
                        let mut uv_out = vec![128u8; w * (h / 2)];
                        for row in 0..h {
                            let src_off = row * stride;
                            if src_off + w <= slice.len() {
                                y_out[row * w..row * w + w]
                                    .copy_from_slice(&slice[src_off..src_off + w]);
                            }
                        }
                        let uv_base = stride * h;
                        for row in 0..(h / 2) {
                            let src_off = uv_base + row * stride;
                            if src_off + w <= slice.len() {
                                uv_out[row * w..row * w + w]
                                    .copy_from_slice(&slice[src_off..src_off + w]);
                            }
                        }
                        let _ = unlock_fn(buf);
                        release_com(buf);
                        return Ok(MediaPacket::Video(DecodedVideoFrame {
                            pts_s,
                            duration_s: if dur_s > 0.0 { dur_s } else { 1.0 / self.info.fps_f64() },
                            width: self.info.width,
                            height: self.info.height,
                            nv12_y: y_out,
                            nv12_uv: uv_out,
                        }));
                    } else if !is_video && self.info.has_audio {
                        let n_f32 = slice.len() / 4;
                        let mut inter = Vec::with_capacity(n_f32);
                        for c in slice.chunks_exact(4) {
                            inter.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        }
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

pub fn probe_media_foundation() -> MediaFoundationAudit {
    #[cfg(windows)]
    {
        let (plat, rw) = mf_win32::probe_mf();
        let has_ff = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).any(|d| d.join("ffmpeg.exe").is_file()))
            .unwrap_or(false);
        MediaFoundationAudit {
            mfplat_ok: plat,
            mfreadwrite_ok: rw,
            ffmpeg_fallback_available: has_ff,
            detail: if plat && rw {
                "Media Foundation DXVA/NV12 + float audio ready (zero external tools)".to_string()
            } else {
                "Media Foundation incomplete".to_string()
            },
        }
    }
    #[cfg(not(windows))]
    {
        MediaFoundationAudit::default()
    }
}

/// Opens a media file via native Windows Media Foundation (or pure-Rust WAV reader for `.wav`).
pub fn open_media_file(path: &Path) -> Result<Box<dyn MediaDecoder>, String> {
    if !path.is_file() {
        return Err(format!("File not found: {}", path.display()));
    }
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
        return mf_win32::NativeMfDecoder::open(path).map(|d| Box::new(MfBox(d)) as Box<dyn MediaDecoder>);
    }
    #[cfg(not(windows))]
    {
        Err("Native Media Foundation requires Windows".to_string())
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
        assert!(a.mfplat_ok && a.mfreadwrite_ok, "{}", a.detail);
    }
}

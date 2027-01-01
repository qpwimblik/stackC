//! Hyper Converter — Video SR/VSR/Real-ESRGAN Runners, Config Types & Multi-Frame GPU Audit.
//!
//! Split acyclic layer beneath `hyper_conv_video` (`fan_out = 10`, `cycles = 0`,
//! zero `.unwrap()` outside `#[cfg(test)]`).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::thread;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use crate::hyper_conv_audio::{AudioAirMode, Mp4AudioProfile, AudioConvertReport};
use crate::hyper_conv_dovi::{linear_nits_to_pq12, PqL1Stats};
pub use crate::hyper_conv_esrgan::{hc_esr_runtime_ready, EsrganColorLock, EsrganFrameEngine, ESR_SCALE};
pub use crate::hyper_conv_face_sr::{
    classify_frame_transition_rgb, classify_frame_transition_y,
    hc_face_sr_runtime_ready, hc_probe_lowres_source_conditioning, hc_rgb24_to_nv12_bt709,
    ActiveRect, DeinterlaceMode, EsrganToR10CatmullCuda, FaceRestoreEngine, FrameTransition,
    PreSrFrameReader, R10FaceRoiCuda,
};
use crate::hyper_conv_media::{discover_media_tools, probe_media, ConversionVerifyReport, VerifyCheck};
pub use crate::hyper_conv_vsr::{
    hc_vsr_hypersat_gate, hc_vsr_pareto_select_engine, hc_vsr_probe_live_support,
    hc_vsr_runtime_active_cached, nvof_gpu_advance_r10_frame, nvof_gpu_prepare_r10_pair,
    AutoSrChoice, GpuOfaFlowBuffers, RtxVsrFrameEngine, SceneItmParams, SceneOptController,
    VsrFrameInfo,
};
pub use crate::hyper_pic_clarity::{
    audit_y10_frame_cpu_fallback, hc_esr_rgb4x_to_p010_cpu_fallback, AnalyticAdaptiveTuning,
    AnalyticUltra2Cuda, EsrganRgbToP010Cuda, GpuArtifactAuditor, VsrR10ToP010Cuda,
    VsrV2RenderParams, HC_CLARITY_4K_PTX,
};
pub use crate::hyper_vid_physics::{GpuColorLockParams, GpuFilmFinishParams};
use crate::hyperwin_nv12_cadence::{s3_glome_blend_weight, FractionalCadencePll};

/// Acyclic sink interface implemented by VideoFrameSink in hyper_conv_video.
pub(crate) trait VideoP010Sink {
    fn is_direct_nvenc(&self) -> bool;
    fn set_face_rois(&mut self, _faces: &[[f32; 4]]) {}
    fn submit_dev_p010(&mut self, d_p010: u64, luma: &[u8], lw: usize, lh: usize, force_idr: bool, roi_qp: i8, bg_qp: i8) -> Result<(), String>;
    fn take_host_buf(&self) -> Result<Vec<u8>, String>;
    fn submit_host_buf(&mut self, buf: Vec<u8>, luma: &[u8], lw: usize, lh: usize, force_idr: bool, roi_qp: i8, bg_qp: i8) -> Result<(), String>;
}

pub const OUT_4K_W: usize = 3840;
pub const OUT_4K_H: usize = 2160;
pub const OUT_1080P_W: usize = 1920;
pub const OUT_1080P_H: usize = 1080;

/// Computes `PqL1Stats` & `BalTrit64` scene-cut detection directly from source luma plane.
pub(crate) fn measure_l1_and_cut(prev_y: &[u8], cur_y: &[u8], peak_nits: f32) -> (PqL1Stats, bool) {
    let n = cur_y.len().max(1);
    let stride = (n / 2048).max(1);
    let mut min_y = 255u8;
    let mut max_y = 0u8;
    let mut sum_y = 0u64;
    let mut diff_sum = 0u64;
    let mut samples = 0u64;
    let mut diff_probe = [0.0f32; 64];
    let mut i = 0usize;
    while i < n {
        let cy = cur_y[i];
        let py = prev_y.get(i).copied().unwrap_or(cy);
        min_y = min_y.min(cy);
        max_y = max_y.max(cy);
        sum_y += cy as u64;
        let d = (cy as i32 - py as i32).abs();
        diff_sum += d as u64;
        if (samples as usize) < 64 {
            diff_probe[samples as usize] = d as f32 / 255.0;
        }
        samples += 1;
        i += stride;
    }
    let avg_y = (sum_y / samples.max(1)) as f32;
    let mean_diff = diff_sum as f32 / samples.max(1) as f32;
    let bt = BalTrit64::from_f32_deadzone(&diff_probe, 0.14);
    let scene_cut = mean_diff > 34.0 || bt.pos.count_ones() > 42;

    let to_nits = |y8: f32| -> f32 {
        let yn = ((y8 - 16.0).max(0.0) / 219.0).clamp(0.0, 1.0);
        let lin = yn.powf(2.2);
        (203.0 + (peak_nits - 203.0).max(0.0) * lin * lin) * lin
    };
    let stats = PqL1Stats {
        min_pq: linear_nits_to_pq12(to_nits(min_y as f32).max(0.005)),
        max_pq: linear_nits_to_pq12(to_nits(max_y as f32).max(1.0)),
        avg_pq: linear_nits_to_pq12(to_nits(avg_y).max(0.5)),
        scene_refresh: scene_cut,
    };
    (stats, scene_cut)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoResolutionMode {
    Res4K,
    Res1080p,
}

impl Default for VideoResolutionMode {
    fn default() -> Self {
        Self::Res4K
    }
}

impl VideoResolutionMode {
    pub fn dims(self) -> (usize, usize) {
        match self {
            Self::Res4K => (OUT_4K_W, OUT_4K_H),
            Self::Res1080p => (OUT_1080P_W, OUT_1080P_H),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Res4K => "4K UHD (3840x2160)",
            Self::Res1080p => "1080P FHD (1920x1080)",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Res4K => "4K",
            Self::Res1080p => "1080P",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::Res4K => "4k",
            Self::Res1080p => "1080p",
        }
    }

    pub fn next_hc_res_mode(self) -> Self {
        match self {
            Self::Res4K => Self::Res1080p,
            Self::Res1080p => Self::Res4K,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoHdrMode {
    DolbyVision81Hdr10,
    YouTubeHdr10,
    SamsungHdr10,
    SdrRec709HighQ,
    StandardSdr8Bit,
}

impl Default for VideoHdrMode {
    fn default() -> Self {
        Self::DolbyVision81Hdr10
    }
}

impl VideoHdrMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::DolbyVision81Hdr10 => "DOVI 8.1 + HDR10 (PQ)",
            Self::YouTubeHdr10 => "YOUTUBE HDR10 (BT.2020 PQ)",
            Self::SamsungHdr10 => "SAMSUNG HDR10 (BT.2020)",
            Self::SdrRec709HighQ => "STANDARD SDR (REC.709 10-BIT)",
            Self::StandardSdr8Bit => "STANDARD SDR (REC.709 8-BIT)",
        }
    }

    pub fn hc_vid_cli_tag(self) -> &'static str {
        match self {
            Self::DolbyVision81Hdr10 => "dovi81",
            Self::YouTubeHdr10 => "yt_hdr10",
            Self::SamsungHdr10 => "hdr10",
            Self::SdrRec709HighQ => "sdr10",
            Self::StandardSdr8Bit => "sdr8",
        }
    }

    pub fn hc_vid_is_hdr(self) -> bool {
        matches!(self, Self::DolbyVision81Hdr10 | Self::YouTubeHdr10 | Self::SamsungHdr10)
    }

    pub fn hc_vid_is_10bit(self) -> bool {
        !matches!(self, Self::StandardSdr8Bit)
    }

    pub fn next_hc_video_mode(self) -> Self {
        match self {
            Self::DolbyVision81Hdr10 => Self::YouTubeHdr10,
            Self::YouTubeHdr10 => Self::SamsungHdr10,
            Self::SamsungHdr10 => Self::SdrRec709HighQ,
            Self::SdrRec709HighQ => Self::StandardSdr8Bit,
            Self::StandardSdr8Bit => Self::DolbyVision81Hdr10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFpsMode {
    Smooth60AdaOfa,
    Cinema24Shutter,
    PuristNativeFps,
    Cinema60Blend,
}

impl Default for VideoFpsMode {
    fn default() -> Self {
        Self::Smooth60AdaOfa
    }
}

impl VideoFpsMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Smooth60AdaOfa => "SMOOTH 60FPS (MOTION S3)",
            Self::Cinema24Shutter => "24FPS CINEMA (180 SHUTTER)",
            Self::PuristNativeFps => "PURIST NATIVE FPS",
            Self::Cinema60Blend => "CINEMA 60FPS BLEND",
        }
    }

    pub fn short_gui_label(self) -> &'static str {
        match self {
            Self::Smooth60AdaOfa => "FPS: 60HZ (OFA)",
            Self::PuristNativeFps => "FPS: NATIVE (SRC)",
            Self::Cinema24Shutter => "FPS: 24HZ CINEMA",
            Self::Cinema60Blend => "FPS: 60HZ BLEND",
        }
    }

    pub fn short_hud_tag(self) -> &'static str {
        match self {
            Self::Smooth60AdaOfa | Self::Cinema60Blend => "60HZ",
            Self::PuristNativeFps => "NATIVE",
            Self::Cinema24Shutter => "24HZ",
        }
    }

    pub fn file_suffix_tag(self) -> &'static str {
        match self {
            Self::Smooth60AdaOfa | Self::Cinema60Blend => "60",
            Self::PuristNativeFps => "_native",
            Self::Cinema24Shutter => "24",
        }
    }

    pub fn hc_vid_cli_tag(self) -> &'static str {
        match self {
            Self::Smooth60AdaOfa => "60",
            Self::Cinema24Shutter => "24",
            Self::PuristNativeFps => "native",
            Self::Cinema60Blend => "blend60",
        }
    }

    pub fn next_hc_video_mode(self) -> Self {
        match self {
            Self::Smooth60AdaOfa => Self::PuristNativeFps,
            Self::PuristNativeFps => Self::Cinema24Shutter,
            Self::Cinema24Shutter => Self::Cinema60Blend,
            Self::Cinema60Blend => Self::Smooth60AdaOfa,
        }
    }
}

/// Returns `true` when two FPS rationals match within 0.1% relative tolerance.
pub fn hc_fps_ratios_match(n1: u32, d1: u32, n2: u32, d2: u32) -> bool {
    let f1 = n1 as f64 / d1.max(1) as f64;
    let f2 = n2 as f64 / d2.max(1) as f64;
    if f1 <= 0.0 || f2 <= 0.0 {
        return false;
    }
    ((f1 - f2).abs() / f2.max(1e-6)) <= 0.001
}

/// Formats a rational FPS compactly for progress text (e.g. `60`, `30`, `29.97`, `23.98`).
pub fn hc_fmt_fps_tag(fps_num: u32, fps_den: u32) -> String {
    let f = fps_num as f64 / fps_den.max(1) as f64;
    if (f - f.round()).abs() < 0.01 {
        format!("{}", f.round() as u32)
    } else {
        format!("{:.2}", f)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoEncoderMode {
    AdaNvencHevc10,
    AdaNvencAv1_10,
    ArchivalX26510,
}

impl Default for VideoEncoderMode {
    fn default() -> Self {
        Self::AdaNvencHevc10
    }
}

impl VideoEncoderMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AdaNvencHevc10 => "ADA NVENC HEVC 10B (GPU)",
            Self::AdaNvencAv1_10 => "ADA NVENC AV1 10B (GPU)",
            Self::ArchivalX26510 => "ARCHIVAL X265 (CPU)",
        }
    }

    pub fn hc_vid_cli_tag(self) -> &'static str {
        match self {
            Self::AdaNvencHevc10 => "nvenc",
            Self::AdaNvencAv1_10 => "av1",
            Self::ArchivalX26510 => "x265",
        }
    }

    pub fn next_hc_video_mode(self) -> Self {
        match self {
            Self::AdaNvencHevc10 => Self::AdaNvencAv1_10,
            Self::AdaNvencAv1_10 => Self::ArchivalX26510,
            Self::ArchivalX26510 => Self::AdaNvencHevc10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSrMode {
    AutoSmart,
    CascadedUltra,
    RtxVsrGpu,
    RealEsrganGpu,
    AnalyticCuda,
}

impl Default for VideoSrMode {
    fn default() -> Self {
        Self::AutoSmart
    }
}

impl VideoSrMode {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::AutoSmart => "SR: AUTO (VSR/ESR)",
            Self::CascadedUltra => "SR: CASCADE ULTRA",
            Self::RtxVsrGpu => "SR: RTX VSR 10B",
            Self::RealEsrganGpu => "SR: ESRGAN GPU",
            Self::AnalyticCuda => "SR: CUDA ANALYTIC",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::AutoSmart => "auto",
            Self::CascadedUltra => "cascade",
            Self::RtxVsrGpu => "vsr",
            Self::RealEsrganGpu => "esrgan",
            Self::AnalyticCuda => "cuda",
        }
    }

    pub fn next_sr_mode(self) -> Self {
        match self {
            Self::AutoSmart => Self::CascadedUltra,
            Self::CascadedUltra => Self::RtxVsrGpu,
            Self::RtxVsrGpu => Self::RealEsrganGpu,
            Self::RealEsrganGpu => Self::AnalyticCuda,
            Self::AnalyticCuda => Self::AutoSmart,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFaceRestoreMode {
    AutoLowRes,
    ForceOn,
    Off,
}

impl Default for VideoFaceRestoreMode {
    fn default() -> Self {
        Self::AutoLowRes
    }
}

impl VideoFaceRestoreMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoLowRes => "FACE: AUTO <=480P",
            Self::ForceOn => "FACE: ON (GFPGAN)",
            Self::Off => "FACE: OFF",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::AutoLowRes => "auto",
            Self::ForceOn => "on",
            Self::Off => "off",
        }
    }

    pub fn next_face_mode(self) -> Self {
        match self {
            Self::AutoLowRes => Self::ForceOn,
            Self::ForceOn => Self::Off,
            Self::Off => Self::AutoLowRes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoPreSrMode {
    AutoLowRes,
    ForceOn,
    Off,
}

impl Default for VideoPreSrMode {
    fn default() -> Self {
        Self::AutoLowRes
    }
}

impl VideoPreSrMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoLowRes => "PRESR: AUTO <=576P",
            Self::ForceOn => "PRESR: ON (MCTF)",
            Self::Off => "PRESR: OFF",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::AutoLowRes => "auto",
            Self::ForceOn => "on",
            Self::Off => "off",
        }
    }

    pub fn force_i8(self) -> i8 {
        match self {
            Self::AutoLowRes => 0,
            Self::ForceOn => 1,
            Self::Off => -1,
        }
    }

    pub fn next_presr_mode(self) -> Self {
        match self {
            Self::AutoLowRes => Self::ForceOn,
            Self::ForceOn => Self::Off,
            Self::Off => Self::AutoLowRes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoJobMode {
    BatchIndividual,
    MergeMultiInputs,
}

impl Default for VideoJobMode {
    fn default() -> Self {
        Self::MergeMultiInputs
    }
}

#[derive(Clone, Debug)]
pub struct VideoConvertConfig {
    pub resolution: VideoResolutionMode,
    pub hdr_mode: VideoHdrMode,
    pub fps_mode: VideoFpsMode,
    pub encoder_mode: VideoEncoderMode,
    pub job_mode: VideoJobMode,
    pub audio_profile: Mp4AudioProfile,
    pub audio_air_mode: AudioAirMode,
    pub peak_nits: u32,
    pub cq: u8,
    pub film_finish: GpuFilmFinishParams,
    pub beat_color_locks: Vec<GpuColorLockParams>,
    pub stream_ada_ofa: bool,
    pub force_ada_ofa: bool,
    pub sr_mode: VideoSrMode,
    pub face_restore_mode: VideoFaceRestoreMode,
    pub presr_mode: VideoPreSrMode,
}

impl Default for VideoConvertConfig {
    fn default() -> Self {
        Self {
            resolution: VideoResolutionMode::Res4K,
            hdr_mode: VideoHdrMode::DolbyVision81Hdr10,
            fps_mode: VideoFpsMode::Smooth60AdaOfa,
            encoder_mode: VideoEncoderMode::AdaNvencHevc10,
            job_mode: VideoJobMode::MergeMultiInputs,
            audio_profile: Mp4AudioProfile::Flac2496PlusEac3Compat,
            audio_air_mode: AudioAirMode::NaturalAir,
            peak_nits: 1000,
            cq: 18,
            film_finish: GpuFilmFinishParams::default(),
            beat_color_locks: Vec::new(),
            stream_ada_ofa: true,
            force_ada_ofa: false,
            sr_mode: VideoSrMode::AutoSmart,
            face_restore_mode: VideoFaceRestoreMode::AutoLowRes,
            presr_mode: VideoPreSrMode::AutoLowRes,
        }
    }
}

impl VideoConvertConfig {
    /// Applies the 1-click YouTube 4K 60fps HDR10 upload preset (BT.2020 PQ + MDCV/CLLI + 1s GOP + Ada OFA + AAC-LC 48k 384k).
    pub fn apply_youtube_4k60_hdr10_preset(&mut self) {
        self.resolution = VideoResolutionMode::Res4K;
        self.hdr_mode = VideoHdrMode::YouTubeHdr10;
        self.fps_mode = VideoFpsMode::Smooth60AdaOfa;
        self.encoder_mode = VideoEncoderMode::AdaNvencHevc10;
        self.audio_profile = Mp4AudioProfile::Aac48k384YouTube;
        self.peak_nits = 1000;
        self.cq = 15;
        self.stream_ada_ofa = true;
        self.force_ada_ofa = false;
    }

    /// Returns a fresh `VideoConvertConfig` preconfigured for YouTube 4K 60fps HDR10 uploads.
    pub fn youtube_4k60_hdr10_preset() -> Self {
        let mut cfg = Self::default();
        cfg.apply_youtube_4k60_hdr10_preset();
        cfg
    }
}

#[derive(Clone, Debug, Default)]
pub struct VideoConvertReport {
    pub output: PathBuf,
    pub inputs_count: usize,
    pub frames_in: u64,
    pub frames_out: u64,
    pub out_w: u32,
    pub out_h: u32,
    pub out_fps: f64,
    pub hdr_mode: String,
    pub dovi_rpus_injected: u64,
    pub max_cll_nits: u32,
    pub max_fall_nits: u32,
    pub cuda_used: bool,
    pub vsr_used: bool,
    pub vsr_confirmed_active: bool,
    pub esrgan_used: bool,
    pub direct_nvenc_zero_copy: bool,
    pub codec_name: String,
    pub qp_roi_frames: u64,
    pub hypertsr_frames: u64,
    pub ofa_10bit_frames: u64,
    pub online_audit_ticks: u64,
    pub online_audit_fixes: u64,
    pub faces_restored: u64,
    pub presr_frames_cleaned: u64,
    pub cascaded_vsr_used: bool,
    pub strobe_flashes_guarded: u64,
    pub deinterlaced: bool,
    pub ada_nvenc_ready: bool,
    pub est_roi_gain_pct: f32,
    pub elapsed_s: f64,
    pub avg_fps: f64,
    pub output_bytes: u64,
    pub audio_report: AudioConvertReport,
    pub verify: ConversionVerifyReport,
}

// ---------- CUDA PTX Super-Clarity 4K SR + MCTF + Deblock + Luma-Guided Chroma ----------


/// Stage A4: Multi-frame GPU CUDA PTX visual-artifact audit report.
#[derive(Clone, Debug, Default)]
pub struct GpuVideoAuditReport {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub frames_audited: usize,
    pub cuda_used: bool,
    pub max_seam_odd_ratio: f32,
    pub max_seam_all_ratio: f32,
    pub max_block_island_pct: f32,
    pub max_illegal_px_pct: f32,
    pub passed: bool,
    pub summary: String,
}

/// Stage A4: Audits decoded 10-bit `P010LE` luma frames on GPU for `4x4`/`8x8` block seams,
/// detached floating patches, and illegal code levels.
pub fn hc_audit_video_file_gpu(
    video_path: &Path,
    sample_frames: usize,
) -> Result<GpuVideoAuditReport, String> {
    let tools = discover_media_tools()?;
    let probe = probe_media(video_path)?;
    let vp = probe
        .video
        .as_ref()
        .ok_or_else(|| format!("No video stream in {}", video_path.display()))?;
    let video_dur_s = if vp.duration_s > 0.0 { vp.duration_s } else { probe.duration_s };
    let w = (vp.width as usize).max(2) & !1;
    let h = (vp.height as usize).max(2) & !1;
    let y_bytes = w * h * 2;
    let frame_bytes = w * h * 3;
    let n = sample_frames.clamp(1, 16);
    let auditor = GpuArtifactAuditor::try_init(w, h);
    let mut cuda_used = false;
    let mut max_odd = 0.0f32;
    let mut max_all = 0.0f32;
    let mut max_isl = 0.0f32;
    let mut max_ill = 0.0f32;
    let mut audited = 0usize;
    let mut raw = vec![0u8; frame_bytes];

    let mut decoded_cnt = 0usize;
    let mut run_one = |buf: &[u8]| -> Result<(), String> {
        let m = if let Some(ref aud) = auditor {
            let mm = aud.audit_y10_frame(&buf[..y_bytes], w, h)?;
            cuda_used = mm.cuda_used;
            mm
        } else {
            audit_y10_frame_cpu_fallback(&buf[..y_bytes], w, h)
        };
        max_odd = max_odd.max(m.seam_odd_ratio);
        max_all = max_all.max(m.seam_all_ratio);
        max_isl = max_isl.max(m.block_island_pct);
        max_ill = max_ill.max(m.illegal_px_pct);
        audited += 1;
        Ok(())
    };

    if video_dur_s < 0.6 {
        let mut child = hc_cmd_no_window(&tools.ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(video_path)
            .args([
                "-an",
                "-frames:v",
                &n.to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "p010le",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("audit ffmpeg spawn failed: {}", e))?;
        if let Some(mut stdout) = child.stdout.take() {
            for _ in 0..n {
                if stdout.read_exact(&mut raw).is_err() {
                    break;
                }
                run_one(&raw)?;
                decoded_cnt += 1;
            }
        }
        let _ = child.wait();
    } else {
        for i in 0..n {
            let ts = video_dur_s * ((i + 1) as f64) / ((n + 1) as f64);
            let ts_s = format!("{:.3}", ts.max(0.0));
            let mut child = hc_cmd_no_window(&tools.ffmpeg)
                .args(["-v", "error", "-ss", &ts_s, "-i"])
                .arg(video_path)
                .args([
                    "-an",
                    "-frames:v",
                    "1",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "p010le",
                    "pipe:1",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("audit ffmpeg spawn failed: {}", e))?;
            if let Some(mut stdout) = child.stdout.take() {
                if stdout.read_exact(&mut raw).is_ok() {
                    run_one(&raw)?;
                    decoded_cnt += 1;
                }
            }
            let _ = child.wait();
        }
    }

    if decoded_cnt == 0 {
        let mut child = hc_cmd_no_window(&tools.ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(video_path)
            .args(["-an", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "p010le", "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("audit ffmpeg fallback spawn failed: {}", e))?;
        if let Some(mut stdout) = child.stdout.take() {
            if stdout.read_exact(&mut raw).is_ok() {
                run_one(&raw)?;
            }
        }
        let _ = child.wait();
    }
    if audited == 0 {
        return Err(format!("Could not decode any frames for GPU audit: {}", video_path.display()));
    }
    let passed = max_odd <= 1.35 && max_isl <= 0.15 && max_ill <= 0.50;
    let blk = if w >= 2560 { 8 } else { 4 };
    let summary = format!(
        "cuda={} | {}f | seam{}={:.3} all={:.3} | islands={:.3}% | illegal={:.3}%",
        cuda_used, audited, blk, max_odd, max_all, max_isl, max_ill
    );
    Ok(GpuVideoAuditReport {
        path: video_path.to_path_buf(),
        width: w as u32,
        height: h as u32,
        frames_audited: audited,
        cuda_used,
        max_seam_odd_ratio: max_odd,
        max_seam_all_ratio: max_all,
        max_block_island_pct: max_isl,
        max_illegal_px_pct: max_ill,
        passed,
        summary,
    })
}

/// Appends the live GPU visual-artifact audit row into a `ConversionVerifyReport`.
pub fn hc_append_gpu_audit_check(verify: &mut ConversionVerifyReport, video_path: &Path, frames: usize) {
    let (passed, detail) = match hc_audit_video_file_gpu(video_path, frames) {
        Ok(ga) => (ga.passed, ga.summary),
        Err(e) => (false, format!("audit error: {}", e)),
    };
    verify.checks.push(VerifyCheck {
        label: "GPU Visual Audit".to_string(),
        passed,
        detail,
    });
    let ok_cnt = verify.checks.iter().filter(|c| c.passed).count();
    let total_cnt = verify.checks.len();
    verify.all_passed = ok_cnt == total_cnt;
    let tag = if verify.all_passed { "PASS" } else { "CHECK" };
    let body = verify
        .summary
        .strip_prefix("PASS")
        .or_else(|| verify.summary.strip_prefix("CHECK"))
        .unwrap_or(&verify.summary);
    let head = if let Some(pos) = body.rfind(" | ") {
        &body[..pos]
    } else {
        body
    };
    verify.summary = format!("{}{} | {}/{} checks OK", tag, head, ok_cnt, total_cnt);
}


pub(crate) struct EsrganClipOutcome {
    pub cuda_used: bool,
    pub cascaded_vsr_used: bool,
    pub hypertsr_frames: u64,
    pub ofa_10bit_frames: u64,
    pub faces_restored: u64,
    pub presr_frames_cleaned: u64,
    pub strobe_flashes_guarded: u64,
    pub deinterlaced: bool,
    pub kept_vsr_conv: Option<VsrR10ToP010Cuda>,
    pub kept_stage2_vsr: Option<RtxVsrFrameEngine>,
}

pub(crate) struct VsrClipOutcome {
    pub cuda_used: bool,
    pub vsr_confirmed_active: bool,
    pub hypertsr_frames: u64,
    pub ofa_10bit_frames: u64,
    pub faces_restored: u64,
    pub presr_frames_cleaned: u64,
    pub strobe_flashes_guarded: u64,
    pub deinterlaced: bool,
    pub kept_vsr_engine: Option<RtxVsrFrameEngine>,
}

fn should_enable_face_restore(mode: VideoFaceRestoreMode, sh: usize) -> bool {
    match mode {
        VideoFaceRestoreMode::ForceOn => hc_face_sr_runtime_ready(),
        VideoFaceRestoreMode::AutoLowRes => sh <= 480 && hc_face_sr_runtime_ready(),
        VideoFaceRestoreMode::Off => false,
    }
}

fn build_esr_v2_params(
    fb: Option<GpuOfaFlowBuffers>,
    alpha: f32,
    tsr_str: f32,
    itm: &SceneItmParams,
    hdr_en: bool,
    lk: &EsrganColorLock,
    frame_idx: u32,
) -> VsrV2RenderParams {
    let f = fb.unwrap_or_default();
    VsrV2RenderParams {
        d_flow_fwd: f.d_flow_fwd,
        d_cost_fwd: f.d_cost_fwd,
        d_flow_bwd: f.d_flow_bwd,
        d_cost_bwd: f.d_cost_bwd,
        d_flow_prev: f.d_flow_prev,
        grid_w: f.grid_w,
        grid_h: f.grid_h,
        flow_stride: f.flow_stride,
        cost_stride: f.cost_stride,
        alpha,
        tsr_str,
        tsr_gamma: itm.tsr_gamma,
        tsr_s3_knee: itm.tsr_s3_knee,
        tsr_cas: itm.tsr_cas,
        peak_nits: itm.effective_peak_nits,
        knee_start: itm.knee_start,
        knee_inv_w: itm.knee_inv_width,
        sat_roll: itm.sat_rolloff,
        micro_str: itm.micro_detail_str,
        hdr_en,
        gain_rgb: lk.gain_rgb,
        contrast_rgb: lk.contrast_rgb,
        mean_rgb: lk.mean_rgb,
        frame_idx,
    }
}

#[allow(clippy::too_many_arguments)]
fn hc_esr_push_rgb_to_gpu(
    rgb_buf: &[u8],
    ew: usize,
    eh: usize,
    dw: usize,
    dh: usize,
    sharpen_str: f32,
    use_esr_ofa: bool,
    cut_flag: bool,
    s2_opt: &mut Option<RtxVsrFrameEngine>,
    gc_opt: &mut Option<VsrR10ToP010Cuda>,
    cm_opt: &Option<EsrganToR10CatmullCuda>,
    nv12_tmp: &mut Vec<u8>,
    flow_opt: &mut Option<GpuOfaFlowBuffers>,
    ofa_cnt: &mut u64,
) -> Result<(VsrFrameInfo, [u32; 64], [u8; 768]), String> {
    if let Some(ref mut s2) = s2_opt {
        hc_rgb24_to_nv12_bt709(rgb_buf, ew, eh, nv12_tmp);
        let inf = s2.upscale_nv12_frame_v2(nv12_tmp, cut_flag)?;
        return Ok((inf, inf.hist64, inf.luma_32x24));
    }
    if let (Some(ref mut gc), Some(ref cm)) = (gc_opt, cm_opt) {
        let dst_r10 = gc.next_write_r10_ptr();
        cm.upscale_to_r10_dev(rgb_buf, ew, eh, dst_r10, dw, dh, sharpen_str)?;
        let (_sums, hist, luma) = gc.commit_written_r10_v2()?;
        if use_esr_ofa {
            let dp = gc.d_r10_prev_ptr();
            let dc = gc.d_r10_cur_ptr();
            if dp != 0 && dc != 0 {
                let fb = if flow_opt.is_none() || cut_flag {
                    nvof_gpu_prepare_r10_pair(dp, dc, dw as u32, dh as u32, cut_flag)
                } else {
                    nvof_gpu_advance_r10_frame(dc, dw as u32, dh as u32, cut_flag)
                };
                if fb.is_some() {
                    *ofa_cnt += 1;
                    *flow_opt = fb;
                }
            }
        }
        return Ok((VsrFrameInfo::default(), hist, luma));
    }
    Ok((VsrFrameInfo::default(), [0u32; 64], [128u8; 768]))
}

struct EsrEmitCtx<'a> {
    sw: usize,
    sh: usize,
    ew: usize,
    eh: usize,
    dw: usize,
    dh: usize,
    hdr_en: bool,
    br_norm: f32,
    peak_nits: f32,
    cascaded_vsr_used: bool,
    clip_idx: usize,
    total_clips: usize,
    total_est_out: u64,
    out_fps_num: u32,
    out_fps_den: u32,
    res_tag: &'static str,
    t0: Instant,
    auditor: &'a Option<GpuArtifactAuditor>,
}

#[allow(clippy::too_many_arguments)]
fn hc_esr_emit_frame(
    ctx: &EsrEmitCtx<'_>,
    s2_opt: &mut Option<RtxVsrFrameEngine>,
    gc_opt: &mut Option<VsrR10ToP010Cuda>,
    sink: &mut dyn VideoP010Sink,
    ctrl: &mut SceneOptController,
    prev_e: &[u8],
    cur_e: &[u8],
    alpha: f32,
    trans: FrameTransition,
    lk: &EsrganColorLock,
    s2_inf: &VsrFrameInfo,
    hist: &[u32; 64],
    luma_g: &[u8; 768],
    faces: &[[f32; 4]],
    p_rgb: &[u8],
    c_rgb: &[u8],
    fi: u32,
    stats_vec: &mut Vec<PqL1Stats>,
    esr_luma8: &mut [u8],
    skip_pct: f32,
    bar_frac: f32,
    flow_cur: Option<GpuOfaFlowBuffers>,
    hypertsr_frames: &mut u64,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(), String> {
    let cut = trans == FrameTransition::SceneCut;
    let flash = trans == FrameTransition::StrobeFlash;
    let (itm, mut st, apl, p99) = if hist.iter().any(|&c| c > 0) {
        ctrl.update_from_hist64_masked(hist, bar_frac, cut, flash)
    } else {
        let (s, _) = classify_frame_transition_rgb(p_rgb, c_rgb, ctx.sw, ctx.sh, ActiveRect::full(ctx.sw, ctx.sh), ctx.peak_nits);
        (ctrl.current(), s, 0.35, 0.90)
    };
    st.scene_refresh = cut || stats_vec.is_empty();
    stats_vec.push(st);
    let eff_alpha = if flash { 1.0 } else { alpha };
    let mut eff_itm = itm;
    if flash { eff_itm.tsr_strength = 0.0; }
    if !cut && !flash && eff_itm.tsr_strength > 0.001 {
        *hypertsr_frames += 1;
    }
    sink.set_face_rois(faces);

    if let Some(ref mut s2) = s2_opt {
        if sink.is_direct_nvenc() && s2.cuda_ready() {
            let d_p010 = s2.render_to_device_p010(eff_alpha, &eff_itm, ctx.hdr_en, cut || s2_inf.lock.skipped, &s2_inf.lock, fi)?;
            if cut || fi % 30 == 0 {
                if let Some(ref aud) = ctx.auditor {
                    if let Ok(m) = aud.audit_y10_dev_ptr_temporal(d_p010, ctx.dw, ctx.dh, cut) {
                        let _ = ctrl.observe_online_audit(apl, p99, if cut { 1.0 } else { 0.35 }, ctx.br_norm, &m);
                    }
                }
            }
            let ci = ctrl.current();
            sink.submit_dev_p010(d_p010, luma_g, 32, 24, cut, ci.roi_qp_delta, ci.bg_qp_delta)?;
        } else {
            let mut out_buf = sink.take_host_buf()?;
            s2.render_v2_to_p010_host(eff_alpha, &eff_itm, ctx.hdr_en, cut || s2_inf.lock.skipped, &s2_inf.lock, fi, &mut out_buf)?;
            sink.submit_host_buf(out_buf, luma_g, 32, 24, cut, eff_itm.roi_qp_delta, eff_itm.bg_qp_delta)?;
        }
    } else if let Some(ref mut gc) = gc_opt {
        if cut { gc.reset_prev(); }
        let p = build_esr_v2_params(flow_cur, eff_alpha, eff_itm.tsr_strength, &eff_itm, ctx.hdr_en, lk, fi);
        if sink.is_direct_nvenc() {
            let d_p010 = gc.render_v2_to_device_p010(&p)?;
            if cut || fi % 30 == 0 {
                if let Some(ref aud) = ctx.auditor {
                    if let Ok(m) = aud.audit_y10_dev_ptr_temporal(d_p010, ctx.dw, ctx.dh, cut) {
                        let _ = ctrl.observe_online_audit(apl, p99, if cut { 1.0 } else { 0.35 }, ctx.br_norm, &m);
                    }
                }
            }
            let ci = ctrl.current();
            sink.submit_dev_p010(d_p010, luma_g, 32, 24, cut, ci.roi_qp_delta, ci.bg_qp_delta)?;
        } else {
            let mut out_buf = sink.take_host_buf()?;
            gc.render_v2_to_host_p010(&p, &mut out_buf)?;
            sink.submit_host_buf(out_buf, luma_g, 32, 24, cut, eff_itm.roi_qp_delta, eff_itm.bg_qp_delta)?;
        }
    } else {
        for ty in 0..24usize {
            let sy = ((ty * ctx.sh) / 24).min(ctx.sh - 1);
            for tx in 0..32usize {
                let sx = ((tx * ctx.sw) / 32).min(ctx.sw - 1);
                let o = (sy * ctx.sw + sx) * 3;
                esr_luma8[ty * 32 + tx] = ((77u32 * c_rgb[o] as u32 + 150u32 * c_rgb[o + 1] as u32 + 29u32 * c_rgb[o + 2] as u32) >> 8) as u8;
            }
        }
        let mut out_buf = sink.take_host_buf()?;
        let p_opt = if !cut && !flash { Some(prev_e) } else { None };
        hc_esr_rgb4x_to_p010_cpu_fallback(
            p_opt, cur_e, ctx.ew, ctx.eh, ctx.dw, ctx.dh, eff_alpha, eff_itm.tsr_strength,
            eff_itm.effective_peak_nits, ctx.hdr_en, lk.gain_rgb, lk.contrast_rgb, lk.mean_rgb, &mut out_buf,
        );
        sink.submit_host_buf(out_buf, esr_luma8, 32, 24, cut, -5, 6)?;
    }

    if ctx.total_est_out > 0 && (fi + 1) % 4 == 0 {
        let frac = (0.05 + 0.65 * ((fi + 1) as f64 / ctx.total_est_out as f64)).clamp(0.05, 0.70) as f32;
        let fps_now = (fi + 1) as f64 / ctx.t0.elapsed().as_secs_f64().max(0.01);
        on_progress(
            frac,
            &format!(
                "Clip {}/{} | {}{} {} | {} frames ({:.1} fps | skip {:.0}%)",
                ctx.clip_idx + 1, ctx.total_clips, ctx.res_tag, hc_fmt_fps_tag(ctx.out_fps_num, ctx.out_fps_den),
                if ctx.cascaded_vsr_used { "CASCADE-ESR+VSR" } else { "ESRGAN-V2+OFA" },
                fi + 1, fps_now, skip_pct
            ),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_e1_process_esrgan_clip(
    ffmpeg: &Path,
    clip_idx: usize,
    total_clips: usize,
    inp: &Path,
    vp: &crate::hyper_conv_media::VideoStreamProbe,
    duration_s: f64,
    file_bytes: u64,
    out_fps_num: u32,
    out_fps_den: u32,
    cfg: &VideoConvertConfig,
    hdr_en: bool,
    sink: &mut dyn VideoP010Sink,
    opt_ctrl: &mut SceneOptController,
    auditor: &Option<GpuArtifactAuditor>,
    l1_stats: &mut Vec<PqL1Stats>,
    frames_in: &mut u64,
    frames_out: &mut u64,
    total_est_out: u64,
    t0: Instant,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<EsrganClipOutcome, String> {
    let sw = (vp.width as usize).max(2) & !1;
    let sh = (vp.height as usize).max(2) & !1;
    let (dw, dh) = cfg.resolution.dims();
    let (ew, eh) = (sw * ESR_SCALE, sh * ESR_SCALE);
    let src_bitrate = vp.bit_rate;
    let br_norm = if src_bitrate == 0 { 0.45 } else { (src_bitrate as f32 / 8_000_000.0).clamp(0.05, 1.0) };

    let cond = hc_probe_lowres_source_conditioning(
        ffmpeg, inp, vp, duration_s, file_bytes, cfg.presr_mode.force_i8(),
    );
    let deinterlaced = cond.deinterlace == DeinterlaceMode::BwdifFrame;
    let mut eng = EsrganFrameEngine::try_init(sw, sh)?;
    let mut face_restorer = if should_enable_face_restore(cfg.face_restore_mode, sh) {
        FaceRestoreEngine::try_init_face_engine().ok()
    } else {
        None
    };

    // Stage 2B Promotion: Cascaded Stage-2 Hardware RTX VSR (960p/1440p -> 4K)
    let want_cascade = ew < dw
        && eh < dh
        && (360..=1440).contains(&eh)
        && ew <= 2560
        && matches!(cfg.sr_mode, VideoSrMode::AutoSmart | VideoSrMode::CascadedUltra)
        && hc_vsr_runtime_active_cached();
    let mut stage2_vsr = if want_cascade {
        match RtxVsrFrameEngine::try_init(ew, eh, dw, dh) {
            Ok(mut s2) if s2.vsr_confirmed_active => {
                let use_ofa = cfg.stream_ada_ofa && cfg.fps_mode != VideoFpsMode::PuristNativeFps && s2.cuda_ready();
                s2.set_ofa_enabled(use_ofa);
                Some(s2)
            }
            _ => None,
        }
    } else {
        None
    };
    let cascaded_vsr_used = stage2_vsr.is_some();

    // Direct CUDA Catmull-Rom + W1.58A8 -> R10 -> VsrR10ToP010Cuda (Curved OFA + HyperTSR 2.0 + Constant-Hue BT.2020)
    let (mut vsr_conv, cm_cuda) = if stage2_vsr.is_none() {
        (VsrR10ToP010Cuda::try_init(dw, dh), EsrganToR10CatmullCuda::try_init_catmull_r10(ew, eh))
    } else {
        (None, None)
    };
    let gpu_v2_ready = vsr_conv.is_some() && cm_cuda.is_some();
    let cuda_ok = cascaded_vsr_used || gpu_v2_ready;
    let use_esr_ofa = gpu_v2_ready && cfg.stream_ada_ofa && cfg.fps_mode != VideoFpsMode::PuristNativeFps;
    let sharpen_str = if ew * 4 < dw * 3 { 0.16f32 } else { 0.08f32 };

    let (src_fps_num, src_fps_den) = vp.effective_fps_ratio();
    let src_fps_s = format!("{}/{}", src_fps_num, src_fps_den);
    let src_bytes = sw * sh * 3;
    let mut dec_cmd = hc_cmd_no_window(ffmpeg);
    dec_cmd.args(["-v", "error", "-threads", "0", "-copyts", "-start_at_zero", "-i"]).arg(inp).arg("-an");
    if let Some(ref vf) = cond.ffmpeg_vf_prefix {
        dec_cmd.args(["-vf", vf]);
    }
    let mut dec = dec_cmd
        .args(["-fps_mode", "cfr", "-r", &src_fps_s, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg rgb24 decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing rgb24 decoder stdout".to_string())?;
    let (dec_tx, dec_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(3);
    let th_dec = thread::spawn(move || loop {
        let mut f = vec![0u8; src_bytes];
        if dec_out.read_exact(&mut f).is_err() || dec_tx.send(f).is_err() {
            break;
        }
    });
    let mut reader = PreSrFrameReader::new(dec_rx, cond, sw, sh, true);

    let Some(mut prev_rgb) = reader.next_frame() else {
        drop(reader);
        let _ = th_dec.join();
        let _ = dec.wait();
        return Ok(EsrganClipOutcome {
            cuda_used: cuda_ok, cascaded_vsr_used, hypertsr_frames: 0, ofa_10bit_frames: 0,
            faces_restored: 0, presr_frames_cleaned: 0, strobe_flashes_guarded: 0, deinterlaced,
            kept_vsr_conv: vsr_conv, kept_stage2_vsr: stage2_vsr,
        });
    };
    *frames_in += 1;

    let (mut esr_prev, mut esr_cur, mut s2_nv12) = (Vec::new(), Vec::new(), Vec::new());
    let mut faces_restored = 0u64;
    let mut strobe_flashes_guarded = 0u64;
    let mut hypertsr_frames = 0u64;
    let mut ofa_10bit_frames = 0u64;
    let mut ofa_flow: Option<GpuOfaFlowBuffers> = None;

    let mut lock_prev = eng.upscale_frame_4x(&prev_rgb, sw, sh, true, &mut esr_prev)?;
    let (mut faces_prev, fr0) = if let Some(ref mut fr) = face_restorer {
        fr.restore_faces_rgb24(&mut esr_prev, ew, eh, true)
    } else {
        (Vec::new(), 0)
    };
    faces_restored += fr0;

    let (mut info_s2_prev, mut hist_prev, mut luma_prev) = hc_esr_push_rgb_to_gpu(
        &esr_prev, ew, eh, dw, dh, sharpen_str, use_esr_ofa, true,
        &mut stage2_vsr, &mut vsr_conv, &cm_cuda, &mut s2_nv12, &mut ofa_flow, &mut ofa_10bit_frames,
    )?;

    let native_exact = cfg.fps_mode == VideoFpsMode::PuristNativeFps
        && hc_fps_ratios_match(src_fps_num, src_fps_den, out_fps_num, out_fps_den);
    let mut esr_luma8 = vec![128u8; 32 * 24];
    let emit_ctx = EsrEmitCtx {
        sw, sh, ew, eh, dw, dh, hdr_en, br_norm, peak_nits: cfg.peak_nits as f32,
        cascaded_vsr_used, clip_idx, total_clips, total_est_out, out_fps_num, out_fps_den,
        res_tag: cfg.resolution.short_tag(), t0, auditor,
    };

    if native_exact {
        // Emit Frame 0 before loading/pushing Frame 1 so stage2/GPU temporal state stays strictly 1:1.
        hc_esr_emit_frame(
            &emit_ctx, &mut stage2_vsr, &mut vsr_conv, sink, opt_ctrl, &esr_prev, &esr_prev, 1.0,
            FrameTransition::SceneCut, &lock_prev, &info_s2_prev, &hist_prev, &luma_prev, &faces_prev,
            &prev_rgb, &prev_rgb, *frames_out as u32, l1_stats, &mut esr_luma8, eng.skip_ratio() * 100.0,
            reader.black_bar_frac(), ofa_flow, &mut hypertsr_frames, on_progress,
        )?;
        *frames_out += 1;
        while let Some(next_f) = reader.next_frame() {
            *frames_in += 1;
            let (_, tr) = classify_frame_transition_rgb(&prev_rgb, &next_f, sw, sh, reader.active_rect(), cfg.peak_nits as f32);
            if tr == FrameTransition::StrobeFlash { strobe_flashes_guarded += 1; }
            let cut = tr == FrameTransition::SceneCut;
            let lock_cur = eng.upscale_frame_4x(&next_f, sw, sh, cut, &mut esr_cur)?;
            let faces_cur = if let Some(ref mut fr) = face_restorer {
                let (fb, n) = fr.restore_faces_rgb24(&mut esr_cur, ew, eh, cut);
                faces_restored += n;
                fb
            } else { Vec::new() };
            let (info_s2_cur, hist_cur, luma_cur) = hc_esr_push_rgb_to_gpu(
                &esr_cur, ew, eh, dw, dh, sharpen_str, use_esr_ofa, cut,
                &mut stage2_vsr, &mut vsr_conv, &cm_cuda, &mut s2_nv12, &mut ofa_flow, &mut ofa_10bit_frames,
            )?;
            hc_esr_emit_frame(
                &emit_ctx, &mut stage2_vsr, &mut vsr_conv, sink, opt_ctrl, &esr_prev, &esr_cur, 1.0,
                tr, &lock_cur, &info_s2_cur, &hist_cur, &luma_cur, &faces_cur,
                &prev_rgb, &next_f, *frames_out as u32, l1_stats, &mut esr_luma8, eng.skip_ratio() * 100.0,
                reader.black_bar_frac(), ofa_flow, &mut hypertsr_frames, on_progress,
            )?;
            *frames_out += 1;
            prev_rgb = next_f;
            std::mem::swap(&mut esr_prev, &mut esr_cur);
        }
    } else {
        let mut lock_cur = lock_prev;
        let mut faces_cur = faces_prev.clone();
        let mut cur_loaded = false;
        let (mut info_s2_cur, mut hist_cur, mut luma_cur) = (info_s2_prev, hist_prev, luma_prev);
        let mut cur_rgb = match reader.next_frame() {
            Some(f) => {
                *frames_in += 1;
                cur_loaded = true;
                let (_, tr0) = classify_frame_transition_rgb(&prev_rgb, &f, sw, sh, reader.active_rect(), cfg.peak_nits as f32);
                let is_cut0 = tr0 == FrameTransition::SceneCut;
                lock_cur = eng.upscale_frame_4x(&f, sw, sh, is_cut0, &mut esr_cur)?;
                if let Some(ref mut fr) = face_restorer {
                    let (fb, n) = fr.restore_faces_rgb24(&mut esr_cur, ew, eh, is_cut0);
                    faces_cur = fb;
                    faces_restored += n;
                }
                let (ic, hc, lc) = hc_esr_push_rgb_to_gpu(
                    &esr_cur, ew, eh, dw, dh, sharpen_str, use_esr_ofa, is_cut0,
                    &mut stage2_vsr, &mut vsr_conv, &cm_cuda, &mut s2_nv12, &mut ofa_flow, &mut ofa_10bit_frames,
                )?;
                info_s2_cur = ic; hist_cur = hc; luma_cur = lc;
                f
            }
            None => {
                esr_cur.clone_from(&esr_prev);
                prev_rgb.clone()
            }
        };

        let mut pll = FractionalCadencePll::new(src_fps_num, src_fps_den, out_fps_num, out_fps_den);
        loop {
            let (_, tr) = classify_frame_transition_rgb(&prev_rgb, &cur_rgb, sw, sh, reader.active_rect(), cfg.peak_nits as f32);
            let cut = tr == FrameTransition::SceneCut;
            let flash = tr == FrameTransition::StrobeFlash;
            if flash { strobe_flashes_guarded += 1; }
            let curr_sig = if cut { BalTrit64 { pos: u64::MAX, neg: 0 } } else { BalTrit64 { pos: 0, neg: 0 } };
            let tick = pll.step_tick(BalTrit64 { pos: 0, neg: 0 }, curr_sig);
            let a = if cut || flash || !cur_loaded {
                1.0
            } else if tick.alpha <= 0.02 {
                0.0
            } else {
                s3_glome_blend_weight(tick.alpha).clamp(0.002, 0.998)
            };
            let (lk, s2i, hg, lg, fbs) = if a < 0.5 {
                (&lock_prev, &info_s2_prev, &hist_prev, &luma_prev, &faces_prev)
            } else {
                (&lock_cur, &info_s2_cur, &hist_cur, &luma_cur, &faces_cur)
            };
            hc_esr_emit_frame(
                &emit_ctx, &mut stage2_vsr, &mut vsr_conv, sink, opt_ctrl, &esr_prev, &esr_cur, a,
                tr, lk, s2i, hg, lg, fbs, &prev_rgb, &cur_rgb, *frames_out as u32,
                l1_stats, &mut esr_luma8, eng.skip_ratio() * 100.0, reader.black_bar_frac(),
                ofa_flow, &mut hypertsr_frames, on_progress,
            )?;
            *frames_out += 1;
            let mut eof = false;
            for _ in 0..tick.advance_src_frames {
                std::mem::swap(&mut prev_rgb, &mut cur_rgb);
                std::mem::swap(&mut esr_prev, &mut esr_cur);
                std::mem::swap(&mut faces_prev, &mut faces_cur);
                lock_prev = lock_cur; info_s2_prev = info_s2_cur; hist_prev = hist_cur; luma_prev = luma_cur;
                if !cur_loaded {
                    eof = true;
                    break;
                }
                match reader.next_frame() {
                    Some(next_f) => {
                        *frames_in += 1;
                        let (_, ntr) = classify_frame_transition_rgb(&prev_rgb, &next_f, sw, sh, reader.active_rect(), cfg.peak_nits as f32);
                        let ncut = ntr == FrameTransition::SceneCut;
                        lock_cur = eng.upscale_frame_4x(&next_f, sw, sh, ncut, &mut esr_cur)?;
                        faces_cur = if let Some(ref mut fr) = face_restorer {
                            let (fb, n) = fr.restore_faces_rgb24(&mut esr_cur, ew, eh, ncut);
                            faces_restored += n;
                            fb
                        } else { Vec::new() };
                        let (ic, hc, lc) = hc_esr_push_rgb_to_gpu(
                            &esr_cur, ew, eh, dw, dh, sharpen_str, use_esr_ofa, ncut,
                            &mut stage2_vsr, &mut vsr_conv, &cm_cuda, &mut s2_nv12, &mut ofa_flow, &mut ofa_10bit_frames,
                        )?;
                        info_s2_cur = ic; hist_cur = hc; luma_cur = lc;
                        cur_rgb = next_f;
                    }
                    None => {
                        cur_loaded = false;
                        cur_rgb.clone_from(&prev_rgb);
                        esr_cur.clone_from(&esr_prev);
                        faces_cur = faces_prev.clone();
                        lock_cur = lock_prev;
                        info_s2_cur = info_s2_prev;
                        hist_cur = hist_prev;
                        luma_cur = luma_prev;
                    }
                }
            }
            if eof {
                break;
            }
        }
    }

    let presr_frames_cleaned = reader.frames_cleaned;
    drop(reader);
    let _ = th_dec.join();
    let _ = dec.wait();
    if let Some(ref s2) = stage2_vsr {
        ofa_10bit_frames += s2.ofa_frames_computed;
    }
    Ok(EsrganClipOutcome {
        cuda_used: cuda_ok,
        cascaded_vsr_used,
        hypertsr_frames,
        ofa_10bit_frames,
        faces_restored,
        presr_frames_cleaned,
        strobe_flashes_guarded,
        deinterlaced,
        kept_vsr_conv: vsr_conv,
        kept_stage2_vsr: stage2_vsr,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_e1_process_vsr_clip(
    ffmpeg: &Path,
    clip_idx: usize,
    total_clips: usize,
    inp: &Path,
    vp: &crate::hyper_conv_media::VideoStreamProbe,
    duration_s: f64,
    file_bytes: u64,
    out_fps_num: u32,
    out_fps_den: u32,
    cfg: &VideoConvertConfig,
    hdr_en: bool,
    sink: &mut dyn VideoP010Sink,
    opt_ctrl: &mut SceneOptController,
    auditor: &Option<GpuArtifactAuditor>,
    l1_stats: &mut Vec<PqL1Stats>,
    frames_in: &mut u64,
    frames_out: &mut u64,
    total_est_out: u64,
    t0: Instant,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<VsrClipOutcome, String> {
    let sw = (vp.width as usize).max(2) & !1;
    let sh = (vp.height as usize).max(2) & !1;
    let (dw, dh) = cfg.resolution.dims();
    let cond = hc_probe_lowres_source_conditioning(
        ffmpeg, inp, vp, duration_s, file_bytes, cfg.presr_mode.force_i8(),
    );
    let deinterlaced = cond.deinterlace == DeinterlaceMode::BwdifFrame;

    let mut eng = RtxVsrFrameEngine::try_init(sw, sh, dw, dh)?;
    let use_ofa = cfg.stream_ada_ofa && cfg.fps_mode != VideoFpsMode::PuristNativeFps && eng.cuda_ready();
    eng.set_ofa_enabled(use_ofa);
    let confirmed = eng.vsr_confirmed_active;
    let cuda_ok = eng.cuda_ready();
    let y_sz = sw * sh;
    let src_bytes = y_sz * 3 / 2;
    let src_bitrate = vp.bit_rate;
    let br_norm = if src_bitrate == 0 { 0.6 } else { (src_bitrate as f32 / 8_000_000.0).clamp(0.05, 1.0) };

    let mut face_restorer = if should_enable_face_restore(cfg.face_restore_mode, sh) {
        FaceRestoreEngine::try_init_face_engine().ok()
    } else {
        None
    };
    let roi_cuda = if face_restorer.is_some() && cuda_ok {
        R10FaceRoiCuda::try_init_r10_face_roi(1024)
    } else {
        None
    };

    let (vsr_fps_num, vsr_fps_den) = vp.effective_fps_ratio();
    let vsr_fps_s = format!("{}/{}", vsr_fps_num, vsr_fps_den);
    let mut dec_cmd = hc_cmd_no_window(ffmpeg);
    dec_cmd.args(["-v", "error", "-threads", "0", "-copyts", "-start_at_zero", "-i"]).arg(inp).arg("-an");
    if let Some(ref vf) = cond.ffmpeg_vf_prefix {
        dec_cmd.args(["-vf", vf]);
    }
    let mut dec = dec_cmd
        .args(["-fps_mode", "cfr", "-r", &vsr_fps_s, "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg nv12 decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing nv12 decoder stdout".to_string())?;
    let (dec_tx, dec_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
    let th_dec = thread::spawn(move || loop {
        let mut f = vec![0u8; src_bytes];
        if dec_out.read_exact(&mut f).is_err() || dec_tx.send(f).is_err() {
            break;
        }
    });
    let mut reader = PreSrFrameReader::new(dec_rx, cond, sw, sh, false);

    let Some(mut prev_nv12) = reader.next_frame() else {
        drop(reader);
        let _ = th_dec.join();
        let _ = dec.wait();
        return Ok(VsrClipOutcome {
            cuda_used: cuda_ok, vsr_confirmed_active: confirmed, hypertsr_frames: 0,
            ofa_10bit_frames: 0, faces_restored: 0, presr_frames_cleaned: 0,
            strobe_flashes_guarded: 0, deinterlaced, kept_vsr_engine: Some(eng),
        });
    };
    *frames_in += 1;

    let mut faces_restored = 0u64;
    let mut strobe_flashes_guarded = 0u64;
    let mut info_prev: VsrFrameInfo = eng.upscale_nv12_frame_v2(&prev_nv12, true)?;
    let mut faces_prev = if !info_prev.lock.skipped {
        if let (Some(ref mut fr), Some(ref rc), Some(d_r10)) = (&mut face_restorer, &roi_cuda, eng.d_r10_cur_ptr()) {
            let (fb, n) = fr.restore_faces_in_r10_dev(&prev_nv12, sw, sh, d_r10, dw, dh, rc, true);
            faces_restored += n;
            fb
        } else { Vec::new() }
    } else { Vec::new() };

    let native_exact = cfg.fps_mode == VideoFpsMode::PuristNativeFps
        && hc_fps_ratios_match(vsr_fps_num, vsr_fps_den, out_fps_num, out_fps_den);
    let mut hypertsr_frames = 0u64;
    let out_fps_tag = hc_fmt_fps_tag(out_fps_num, out_fps_den);
    let mut emit_vsr = |e: &mut RtxVsrFrameEngine, sink: &mut dyn VideoP010Sink,
                        ctrl: &mut SceneOptController, alpha: f32, trans: FrameTransition,
                        info: &VsrFrameInfo, faces: &[[f32; 4]], p_n: &[u8], c_n: &[u8],
                        fi: u32, stats_vec: &mut Vec<PqL1Stats>, bar_frac: f32| -> Result<(), String> {
        let cut = trans == FrameTransition::SceneCut;
        let flash = trans == FrameTransition::StrobeFlash;
        let (itm, mut st, apl, p99) = if info.hist64.iter().any(|&c| c > 0) {
            ctrl.update_from_hist64_masked(&info.hist64, bar_frac, cut, flash)
        } else {
            let (s, _) = classify_frame_transition_y(&p_n[..y_sz], &c_n[..y_sz], sw, sh, ActiveRect::full(sw, sh), cfg.peak_nits as f32);
            (ctrl.current(), s, 0.35, 0.90)
        };
        st.scene_refresh = cut || stats_vec.is_empty();
        stats_vec.push(st);
        let eff_alpha = if flash { 1.0 } else { alpha };
        let mut eff_itm = itm;
        if flash { eff_itm.tsr_strength = 0.0; }
        if !cut && !flash && eff_itm.tsr_strength > 0.001 {
            hypertsr_frames += 1;
        }
        sink.set_face_rois(faces);
        if sink.is_direct_nvenc() && e.cuda_ready() {
            let d_p010 = e.render_to_device_p010(eff_alpha, &eff_itm, hdr_en, cut || info.lock.skipped, &info.lock, fi)?;
            if cut || fi % 30 == 0 {
                if let Some(ref aud) = auditor {
                    if let Ok(m) = aud.audit_y10_dev_ptr_temporal(d_p010, dw, dh, cut) {
                        let _ = ctrl.observe_online_audit(apl, p99, if cut { 1.0 } else { 0.35 }, br_norm, &m);
                    }
                }
            }
            let cur_itm = ctrl.current();
            sink.submit_dev_p010(d_p010, &info.luma_32x24, 32, 24, cut, cur_itm.roi_qp_delta, cur_itm.bg_qp_delta)?;
        } else if e.cuda_ready() {
            let mut out_buf = sink.take_host_buf()?;
            e.render_v2_to_p010_host(eff_alpha, &eff_itm, hdr_en, cut || info.lock.skipped, &info.lock, fi, &mut out_buf)?;
            sink.submit_host_buf(out_buf, &info.luma_32x24, 32, 24, cut, eff_itm.roi_qp_delta, eff_itm.bg_qp_delta)?;
        } else {
            let mut out_buf = sink.take_host_buf()?;
            e.render_to_p010(eff_alpha, eff_itm.tsr_strength, eff_itm.effective_peak_nits, hdr_en, cut || info.lock.skipped, &info.lock, fi, &mut out_buf)?;
            sink.submit_host_buf(out_buf, &info.luma_32x24, 32, 24, cut, eff_itm.roi_qp_delta, eff_itm.bg_qp_delta)?;
        }
        if total_est_out > 0 && (fi + 1) % 5 == 0 {
            let frac = (0.05 + 0.65 * ((fi + 1) as f64 / total_est_out as f64)).clamp(0.05, 0.70) as f32;
            let fps_now = (fi + 1) as f64 / t0.elapsed().as_secs_f64().max(0.01);
            on_progress(
                frac,
                &format!(
                    "Clip {}/{} | {}{} RTX-VSR-10B{} | {} frames ({:.1} fps | skip {:.0}%)",
                    clip_idx + 1, total_clips, cfg.resolution.short_tag(), out_fps_tag,
                    if sink.is_direct_nvenc() { "+ZC-NVENC" } else { "" },
                    fi + 1, fps_now, e.skip_ratio() * 100.0
                ),
            );
        }
        Ok(())
    };

    if native_exact {
        // Emit Frame 0 before loading/upscaling Frame 1 so VSR's internal R10 slot stays 1:1.
        emit_vsr(&mut eng, sink, opt_ctrl, 1.0, FrameTransition::SceneCut, &info_prev, &faces_prev, &prev_nv12, &prev_nv12, *frames_out as u32, l1_stats, reader.black_bar_frac())?;
        *frames_out += 1;
        while let Some(next_f) = reader.next_frame() {
            *frames_in += 1;
            let (_, tr) = classify_frame_transition_y(&prev_nv12[..y_sz], &next_f[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
            if tr == FrameTransition::StrobeFlash { strobe_flashes_guarded += 1; }
            let cut = tr == FrameTransition::SceneCut;
            let info_cur = eng.upscale_nv12_frame_v2(&next_f, cut)?;
            let faces_cur = if !info_cur.lock.skipped {
                if let (Some(ref mut fr), Some(ref rc), Some(d_r10)) = (&mut face_restorer, &roi_cuda, eng.d_r10_cur_ptr()) {
                    let (fb, n) = fr.restore_faces_in_r10_dev(&next_f, sw, sh, d_r10, dw, dh, rc, cut);
                    faces_restored += n;
                    fb
                } else { Vec::new() }
            } else { faces_prev.clone() };
            emit_vsr(&mut eng, sink, opt_ctrl, 1.0, tr, &info_cur, &faces_cur, &prev_nv12, &next_f, *frames_out as u32, l1_stats, reader.black_bar_frac())?;
            *frames_out += 1;
            prev_nv12 = next_f;
            faces_prev = faces_cur;
        }
    } else {
        let mut info_cur = info_prev;
        let mut faces_cur = faces_prev.clone();
        let mut cur_loaded = false;
        let mut cur_nv12 = match reader.next_frame() {
            Some(f) => {
                *frames_in += 1;
                cur_loaded = true;
                let (_, tr0) = classify_frame_transition_y(&prev_nv12[..y_sz], &f[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
                let cut0 = tr0 == FrameTransition::SceneCut;
                info_cur = eng.upscale_nv12_frame_v2(&f, cut0)?;
                faces_cur = if !info_cur.lock.skipped {
                    if let (Some(ref mut fr), Some(ref rc), Some(d_r10)) = (&mut face_restorer, &roi_cuda, eng.d_r10_cur_ptr()) {
                        let (fb, n) = fr.restore_faces_in_r10_dev(&f, sw, sh, d_r10, dw, dh, rc, cut0);
                        faces_restored += n;
                        fb
                    } else { Vec::new() }
                } else { Vec::new() };
                f
            }
            None => prev_nv12.clone(),
        };

        let mut pll = FractionalCadencePll::new(vsr_fps_num, vsr_fps_den, out_fps_num, out_fps_den);
        loop {
            let (_, tr) = classify_frame_transition_y(&prev_nv12[..y_sz], &cur_nv12[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
            let cut = tr == FrameTransition::SceneCut;
            let flash = tr == FrameTransition::StrobeFlash;
            if flash { strobe_flashes_guarded += 1; }
            let curr_sig = if cut { BalTrit64 { pos: u64::MAX, neg: 0 } } else { BalTrit64 { pos: 0, neg: 0 } };
            let tick = pll.step_tick(BalTrit64 { pos: 0, neg: 0 }, curr_sig);
            let a = if cut || flash || info_cur.lock.skipped || info_prev.lock.skipped || !cur_loaded {
                1.0
            } else if tick.alpha <= 0.02 {
                0.0
            } else {
                s3_glome_blend_weight(tick.alpha).clamp(0.002, 0.998)
            };
            let (info, faces) = if a < 0.5 { (&info_prev, &faces_prev) } else { (&info_cur, &faces_cur) };
            emit_vsr(&mut eng, sink, opt_ctrl, a, tr, info, faces, &prev_nv12, &cur_nv12, *frames_out as u32, l1_stats, reader.black_bar_frac())?;
            *frames_out += 1;
            let mut eof = false;
            for _ in 0..tick.advance_src_frames {
                std::mem::swap(&mut prev_nv12, &mut cur_nv12);
                std::mem::swap(&mut faces_prev, &mut faces_cur);
                info_prev = info_cur;
                if !cur_loaded {
                    eof = true;
                    break;
                }
                match reader.next_frame() {
                    Some(next_f) => {
                        *frames_in += 1;
                        let (_, ntr) = classify_frame_transition_y(&prev_nv12[..y_sz], &next_f[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
                        let ncut = ntr == FrameTransition::SceneCut;
                        info_cur = eng.upscale_nv12_frame_v2(&next_f, ncut)?;
                        faces_cur = if !info_cur.lock.skipped {
                            if let (Some(ref mut fr), Some(ref rc), Some(d_r10)) = (&mut face_restorer, &roi_cuda, eng.d_r10_cur_ptr()) {
                                let (fb, n) = fr.restore_faces_in_r10_dev(&next_f, sw, sh, d_r10, dw, dh, rc, ncut);
                                faces_restored += n;
                                fb
                            } else { Vec::new() }
                        } else { faces_prev.clone() };
                        cur_nv12 = next_f;
                    }
                    None => {
                        cur_loaded = false;
                        cur_nv12.clone_from(&prev_nv12);
                        faces_cur = faces_prev.clone();
                        info_cur = info_prev;
                    }
                }
            }
            if eof {
                break;
            }
        }
    }

    let presr_frames_cleaned = reader.frames_cleaned;
    drop(reader);
    let _ = th_dec.join();
    let _ = dec.wait();
    let ofa_cnt = eng.ofa_frames_computed;
    Ok(VsrClipOutcome {
        cuda_used: cuda_ok,
        vsr_confirmed_active: confirmed,
        hypertsr_frames,
        ofa_10bit_frames: ofa_cnt,
        faces_restored,
        presr_frames_cleaned,
        strobe_flashes_guarded,
        deinterlaced,
        kept_vsr_engine: Some(eng),
    })
}

pub(crate) struct AnalyticClipOutcome {
    pub cuda_used: bool,
    pub hypertsr_frames: u64,
    pub ofa_10bit_frames: u64,
    pub faces_restored: u64,
    pub presr_frames_cleaned: u64,
    pub strobe_flashes_guarded: u64,
    pub deinterlaced: bool,
    pub kept_vsr_conv: Option<VsrR10ToP010Cuda>,
}

struct Au2EmitCtx<'a> {
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    hdr_en: bool,
    br_norm: f32,
    peak_nits: f32,
    clip_idx: usize,
    total_clips: usize,
    total_est_out: u64,
    out_fps_num: u32,
    out_fps_den: u32,
    res_tag: &'static str,
    t0: Instant,
    auditor: &'a Option<GpuArtifactAuditor>,
}

#[allow(clippy::too_many_arguments)]
fn hc_au2_push_nv12_to_gpu(
    au2: &AnalyticUltra2Cuda,
    gc: &mut VsrR10ToP010Cuda,
    nv12: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    tuning: &AnalyticAdaptiveTuning,
    film: &GpuFilmFinishParams,
    frame_idx: u32,
    use_ofa: bool,
    cut_flag: bool,
    flash_flag: bool,
    face_restorer: &mut Option<FaceRestoreEngine>,
    roi_cuda: &Option<R10FaceRoiCuda>,
    flow_opt: &mut Option<GpuOfaFlowBuffers>,
    ofa_cnt: &mut u64,
) -> Result<([u32; 64], [u8; 768], Vec<[f32; 4]>, u64, bool), String> {
    let mut ap = tuning.to_params(frame_idx);
    if film.enabled {
        ap.film_enabled = true;
        ap.film_contrast = film.film_contrast;
        ap.grain_amp = film.grain_amp;
        ap.vig_str = film.vig_str;
        ap.hal_str = film.hal_str;
        ap.warm_u = film.warm_u_bias;
        ap.warm_v = film.warm_v_bias;
    }
    let dst_r10 = gc.next_write_r10_ptr();
    au2.upscale_nv12_to_r10_dev(nv12, dst_r10, &ap)?;
    let (_sums, hist, luma) = gc.commit_written_r10_v2()?;

    let mut mfsr_applied = false;
    if use_ofa {
        let dp = gc.d_r10_prev_ptr();
        let dc = gc.d_r10_cur_ptr();
        if dp != 0 && dc != 0 {
            let fb = if flow_opt.is_none() || cut_flag {
                nvof_gpu_prepare_r10_pair(dp, dc, dw as u32, dh as u32, cut_flag)
            } else {
                nvof_gpu_advance_r10_frame(dc, dw as u32, dh as u32, cut_flag)
            };
            if let Some(f) = fb {
                *ofa_cnt += 1;
                *flow_opt = Some(f);
                if !cut_flag && !flash_flag && ap.mfsr_str > 0.01 {
                    if au2
                        .refine_mfsr_r10_in_place(
                            dp,
                            dc,
                            f.d_flow_fwd,
                            f.d_cost_fwd,
                            f.d_flow_bwd,
                            f.d_cost_bwd,
                            f.grid_w,
                            f.grid_h,
                            f.flow_stride,
                            f.cost_stride,
                            ap.mfsr_str,
                        )
                        .is_ok()
                    {
                        mfsr_applied = true;
                    }
                }
            }
        }
    }

    let mut restored_cnt = 0u64;
    let faces = if let (Some(ref mut fr), Some(ref rc)) = (face_restorer, roi_cuda) {
        let d_r10 = gc.d_r10_cur_ptr();
        let (fb, n) = fr.restore_faces_in_r10_dev(nv12, sw, sh, d_r10, dw, dh, rc, cut_flag);
        restored_cnt = n;
        fb
    } else {
        Vec::new()
    };

    Ok((hist, luma, faces, restored_cnt, mfsr_applied))
}

#[allow(clippy::too_many_arguments)]
fn hc_au2_emit_frame(
    ctx: &Au2EmitCtx<'_>,
    gc: &mut VsrR10ToP010Cuda,
    sink: &mut dyn VideoP010Sink,
    ctrl: &mut SceneOptController,
    tuning: &mut AnalyticAdaptiveTuning,
    alpha: f32,
    trans: FrameTransition,
    hist: &[u32; 64],
    luma_g: &[u8; 768],
    faces: &[[f32; 4]],
    p_n: &[u8],
    c_n: &[u8],
    fi: u32,
    stats_vec: &mut Vec<PqL1Stats>,
    bar_frac: f32,
    flow_cur: Option<GpuOfaFlowBuffers>,
    mfsr_applied: bool,
    hypertsr_frames: &mut u64,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(), String> {
    let y_sz = ctx.sw * ctx.sh;
    let cut = trans == FrameTransition::SceneCut;
    let flash = trans == FrameTransition::StrobeFlash;
    let (itm, mut st, apl, p99) = if hist.iter().any(|&c| c > 0) {
        ctrl.update_from_hist64_masked(hist, bar_frac, cut, flash)
    } else {
        let (s, _) = classify_frame_transition_y(
            &p_n[..y_sz],
            &c_n[..y_sz],
            ctx.sw,
            ctx.sh,
            ActiveRect::full(ctx.sw, ctx.sh),
            ctx.peak_nits,
        );
        (ctrl.current(), s, 0.35, 0.90)
    };
    st.scene_refresh = cut || stats_vec.is_empty();
    stats_vec.push(st);
    let eff_alpha = if flash { 1.0 } else { alpha };
    let mut eff_itm = itm;
    if flash {
        eff_itm.tsr_strength = 0.0;
    } else if mfsr_applied {
        // Gentle HyperTSR blend on top of MFSR-refined frame preserves crispness without over-smoothing.
        eff_itm.tsr_strength *= 0.55;
    }
    if !cut && !flash && (eff_itm.tsr_strength > 0.001 || mfsr_applied) {
        *hypertsr_frames += 1;
    }
    sink.set_face_rois(faces);

    if cut {
        gc.reset_prev();
    }
    let id_lock = EsrganColorLock {
        gain_rgb: [1.0; 3],
        contrast_rgb: [1.0; 3],
        mean_rgb: [0.5; 3],
    };
    let p = build_esr_v2_params(flow_cur, eff_alpha, eff_itm.tsr_strength, &eff_itm, ctx.hdr_en, &id_lock, fi);
    if sink.is_direct_nvenc() {
        let d_p010 = gc.render_v2_to_device_p010(&p)?;
        if cut || fi % 30 == 0 {
            if let Some(ref aud) = ctx.auditor {
                if let Ok(m) = aud.audit_y10_dev_ptr_temporal(d_p010, ctx.dw, ctx.dh, cut) {
                    let _ = ctrl.observe_online_audit(apl, p99, if cut { 1.0 } else { 0.35 }, ctx.br_norm, &m);
                    let _ = tuning.observe_audit(m.seam_odd_ratio, m.block_island_pct);
                }
            }
        }
        let ci = ctrl.current();
        sink.submit_dev_p010(d_p010, luma_g, 32, 24, cut, ci.roi_qp_delta, ci.bg_qp_delta)?;
    } else {
        let mut out_buf = sink.take_host_buf()?;
        gc.render_v2_to_host_p010(&p, &mut out_buf)?;
        sink.submit_host_buf(out_buf, luma_g, 32, 24, cut, eff_itm.roi_qp_delta, eff_itm.bg_qp_delta)?;
    }

    if ctx.total_est_out > 0 && (fi + 1) % 5 == 0 {
        let frac = (0.05 + 0.65 * ((fi + 1) as f64 / ctx.total_est_out as f64)).clamp(0.05, 0.70) as f32;
        let fps_now = (fi + 1) as f64 / ctx.t0.elapsed().as_secs_f64().max(0.01);
        on_progress(
            frac,
            &format!(
                "Clip {}/{} | {}{} ANALYTIC-U2+OFA{} | {} frames ({:.1} fps)",
                ctx.clip_idx + 1,
                ctx.total_clips,
                ctx.res_tag,
                hc_fmt_fps_tag(ctx.out_fps_num, ctx.out_fps_den),
                if sink.is_direct_nvenc() { "+ZC" } else { "" },
                fi + 1,
                fps_now
            ),
        );
    }
    Ok(())
}

/// Full 4-Stage Analytic Ultra 2.0 CUDA Video Runner:
/// Pre-SR conditioning -> 2x cascaded anisotropic structure-tensor EWA + steerable `W1.58A8` +
/// 1-step IBP + frequency-separated `asinh` micro-contrast + AV1-style CfL chroma ->
/// Ada OFA sub-pixel MFSR + HyperTSR 2.0 + Curved PGA3D cadence -> `GpuArtifactAuditor` +
/// `SceneOptController` closed-loop self-healing + optional `FaceRestoreEngine` -> zero-copy NVENC.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_e1_process_analytic_ultra_clip(
    ffmpeg: &Path,
    clip_idx: usize,
    total_clips: usize,
    inp: &Path,
    vp: &crate::hyper_conv_media::VideoStreamProbe,
    duration_s: f64,
    file_bytes: u64,
    out_fps_num: u32,
    out_fps_den: u32,
    cfg: &VideoConvertConfig,
    hdr_en: bool,
    src_is_hdr: bool,
    sink: &mut dyn VideoP010Sink,
    opt_ctrl: &mut SceneOptController,
    auditor: &Option<GpuArtifactAuditor>,
    l1_stats: &mut Vec<PqL1Stats>,
    frames_in: &mut u64,
    frames_out: &mut u64,
    total_est_out: u64,
    t0: Instant,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<AnalyticClipOutcome, String> {
    let sw = (vp.width as usize).max(2) & !1;
    let sh = (vp.height as usize).max(2) & !1;
    let (dw, dh) = cfg.resolution.dims();
    let y_sz = sw * sh;
    let src_bytes = y_sz * 3 / 2;
    let src_bitrate = vp.bit_rate;
    let br_norm = if src_bitrate == 0 { 0.55 } else { (src_bitrate as f32 / 8_000_000.0).clamp(0.05, 1.0) };

    let au2 = AnalyticUltra2Cuda::try_init_video(sw, sh, dw, dh)
        .ok_or_else(|| "analytic_ultra2_unavailable".to_string())?;
    let mut vsr_conv = VsrR10ToP010Cuda::try_init(dw, dh)
        .ok_or_else(|| "analytic_ultra2_vsr_conv_unavailable".to_string())?;

    let cond = hc_probe_lowres_source_conditioning(
        ffmpeg, inp, vp, duration_s, file_bytes, cfg.presr_mode.force_i8(),
    );
    let deinterlaced = cond.deinterlace == DeinterlaceMode::BwdifFrame;
    let mut tuning = AnalyticAdaptiveTuning::new(sh, br_norm, cond.deblock_strength > 0.01);

    let mut face_restorer = if should_enable_face_restore(cfg.face_restore_mode, sh) {
        FaceRestoreEngine::try_init_face_engine().ok()
    } else {
        None
    };
    let roi_cuda = if face_restorer.is_some() {
        R10FaceRoiCuda::try_init_r10_face_roi(1024)
    } else {
        None
    };
    let use_ofa = cfg.stream_ada_ofa && dw >= 640 && dh >= 360;

    let (src_fps_num, src_fps_den) = vp.effective_fps_ratio();
    let fps_s = format!("{}/{}", src_fps_num, src_fps_den);
    let mut dec_cmd = hc_cmd_no_window(ffmpeg);
    dec_cmd.args(["-v", "error", "-threads", "0", "-copyts", "-start_at_zero", "-i"]).arg(inp).arg("-an");
    let vf_prefix = match (cond.ffmpeg_vf_prefix.as_deref(), src_is_hdr && !hdr_en) {
        (Some(pre), true) => Some(format!(
            "{},zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,zscale=p=bt709:t=bt709:m=bt709:r=tv,format=nv12",
            pre
        )),
        (Some(pre), false) => Some(pre.to_string()),
        (None, true) => Some(
            "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,zscale=p=bt709:t=bt709:m=bt709:r=tv,format=nv12"
                .to_string(),
        ),
        (None, false) => None,
    };
    if let Some(ref vf) = vf_prefix {
        dec_cmd.args(["-vf", vf]);
    }
    let mut dec = dec_cmd
        .args(["-fps_mode", "cfr", "-r", &fps_s, "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg analytic nv12 decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing analytic nv12 stdout".to_string())?;
    let (dec_tx, dec_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
    let th_dec = thread::spawn(move || loop {
        let mut f = vec![0u8; src_bytes];
        if dec_out.read_exact(&mut f).is_err() || dec_tx.send(f).is_err() {
            break;
        }
    });
    let mut reader = PreSrFrameReader::new(dec_rx, cond, sw, sh, false);

    let Some(mut prev_nv12) = reader.next_frame() else {
        drop(reader);
        let _ = th_dec.join();
        let _ = dec.wait();
        return Ok(AnalyticClipOutcome {
            cuda_used: true,
            hypertsr_frames: 0,
            ofa_10bit_frames: 0,
            faces_restored: 0,
            presr_frames_cleaned: 0,
            strobe_flashes_guarded: 0,
            deinterlaced,
            kept_vsr_conv: Some(vsr_conv),
        });
    };
    *frames_in += 1;

    let mut faces_restored = 0u64;
    let mut strobe_flashes_guarded = 0u64;
    let mut hypertsr_frames = 0u64;
    let mut ofa_10bit_frames = 0u64;
    let mut ofa_flow: Option<GpuOfaFlowBuffers> = None;

    let (mut hist_prev, mut luma_prev, mut faces_prev, fr0, mut mfsr_prev) = hc_au2_push_nv12_to_gpu(
        &au2, &mut vsr_conv, &prev_nv12, sw, sh, dw, dh, &tuning, &cfg.film_finish, 0,
        use_ofa, true, false, &mut face_restorer, &roi_cuda, &mut ofa_flow, &mut ofa_10bit_frames,
    )?;
    faces_restored += fr0;

    let native_exact = cfg.fps_mode == VideoFpsMode::PuristNativeFps
        && hc_fps_ratios_match(src_fps_num, src_fps_den, out_fps_num, out_fps_den);
    let emit_ctx = Au2EmitCtx {
        sw, sh, dw, dh, hdr_en, br_norm, peak_nits: cfg.peak_nits as f32,
        clip_idx, total_clips, total_est_out, out_fps_num, out_fps_den,
        res_tag: cfg.resolution.short_tag(), t0, auditor,
    };

    if native_exact {
        hc_au2_emit_frame(
            &emit_ctx, &mut vsr_conv, sink, opt_ctrl, &mut tuning, 1.0, FrameTransition::SceneCut,
            &hist_prev, &luma_prev, &faces_prev, &prev_nv12, &prev_nv12, *frames_out as u32,
            l1_stats, reader.black_bar_frac(), ofa_flow, mfsr_prev, &mut hypertsr_frames, on_progress,
        )?;
        *frames_out += 1;
        while let Some(next_f) = reader.next_frame() {
            *frames_in += 1;
            let (_, tr) = classify_frame_transition_y(&prev_nv12[..y_sz], &next_f[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
            let cut = tr == FrameTransition::SceneCut;
            let flash = tr == FrameTransition::StrobeFlash;
            if flash { strobe_flashes_guarded += 1; }
            let (hist_cur, luma_cur, faces_cur, frn, mfsr_cur) = hc_au2_push_nv12_to_gpu(
                &au2, &mut vsr_conv, &next_f, sw, sh, dw, dh, &tuning, &cfg.film_finish, *frames_out as u32,
                use_ofa, cut, flash, &mut face_restorer, &roi_cuda, &mut ofa_flow, &mut ofa_10bit_frames,
            )?;
            faces_restored += frn;
            hc_au2_emit_frame(
                &emit_ctx, &mut vsr_conv, sink, opt_ctrl, &mut tuning, 1.0, tr,
                &hist_cur, &luma_cur, &faces_cur, &prev_nv12, &next_f, *frames_out as u32,
                l1_stats, reader.black_bar_frac(), ofa_flow, mfsr_cur, &mut hypertsr_frames, on_progress,
            )?;
            *frames_out += 1;
            prev_nv12 = next_f;
        }
    } else {
        let mut hist_cur = hist_prev;
        let mut luma_cur = luma_prev;
        let mut faces_cur = faces_prev.clone();
        let mut mfsr_cur = mfsr_prev;
        let mut cur_loaded = false;
        let mut cur_nv12 = match reader.next_frame() {
            Some(f) => {
                *frames_in += 1;
                cur_loaded = true;
                let (_, tr0) = classify_frame_transition_y(&prev_nv12[..y_sz], &f[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
                let cut0 = tr0 == FrameTransition::SceneCut;
                let flash0 = tr0 == FrameTransition::StrobeFlash;
                let (hc, lc, fc, frn, mf) = hc_au2_push_nv12_to_gpu(
                    &au2, &mut vsr_conv, &f, sw, sh, dw, dh, &tuning, &cfg.film_finish, 1,
                    use_ofa, cut0, flash0, &mut face_restorer, &roi_cuda, &mut ofa_flow, &mut ofa_10bit_frames,
                )?;
                hist_cur = hc;
                luma_cur = lc;
                faces_cur = fc;
                mfsr_cur = mf;
                faces_restored += frn;
                f
            }
            None => prev_nv12.clone(),
        };

        let mut pll = FractionalCadencePll::new(src_fps_num, src_fps_den, out_fps_num, out_fps_den);
        loop {
            let (_, tr) = classify_frame_transition_y(&prev_nv12[..y_sz], &cur_nv12[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
            let cut = tr == FrameTransition::SceneCut;
            let flash = tr == FrameTransition::StrobeFlash;
            if flash { strobe_flashes_guarded += 1; }
            let curr_sig = if cut { BalTrit64 { pos: u64::MAX, neg: 0 } } else { BalTrit64 { pos: 0, neg: 0 } };
            let tick = pll.step_tick(BalTrit64 { pos: 0, neg: 0 }, curr_sig);
            let a = if cut || flash || !cur_loaded {
                1.0
            } else if tick.alpha <= 0.02 {
                0.0
            } else {
                s3_glome_blend_weight(tick.alpha).clamp(0.002, 0.998)
            };
            let (hg, lg, fbs, mf) = if a < 0.5 {
                (&hist_prev, &luma_prev, &faces_prev, mfsr_prev)
            } else {
                (&hist_cur, &luma_cur, &faces_cur, mfsr_cur)
            };
            hc_au2_emit_frame(
                &emit_ctx, &mut vsr_conv, sink, opt_ctrl, &mut tuning, a, tr,
                hg, lg, fbs, &prev_nv12, &cur_nv12, *frames_out as u32,
                l1_stats, reader.black_bar_frac(), ofa_flow, mf, &mut hypertsr_frames, on_progress,
            )?;
            *frames_out += 1;
            let mut eof = false;
            for _ in 0..tick.advance_src_frames {
                std::mem::swap(&mut prev_nv12, &mut cur_nv12);
                std::mem::swap(&mut faces_prev, &mut faces_cur);
                hist_prev = hist_cur;
                luma_prev = luma_cur;
                mfsr_prev = mfsr_cur;
                if !cur_loaded {
                    eof = true;
                    break;
                }
                match reader.next_frame() {
                    Some(next_f) => {
                        *frames_in += 1;
                        let (_, ntr) = classify_frame_transition_y(&prev_nv12[..y_sz], &next_f[..y_sz], sw, sh, reader.active_rect(), cfg.peak_nits as f32);
                        let ncut = ntr == FrameTransition::SceneCut;
                        let nflash = ntr == FrameTransition::StrobeFlash;
                        let (hc, lc, fc, frn, mf) = hc_au2_push_nv12_to_gpu(
                            &au2, &mut vsr_conv, &next_f, sw, sh, dw, dh, &tuning, &cfg.film_finish, *frames_out as u32,
                            use_ofa, ncut, nflash, &mut face_restorer, &roi_cuda, &mut ofa_flow, &mut ofa_10bit_frames,
                        )?;
                        hist_cur = hc;
                        luma_cur = lc;
                        faces_cur = fc;
                        mfsr_cur = mf;
                        faces_restored += frn;
                        cur_nv12 = next_f;
                    }
                    None => {
                        cur_loaded = false;
                        cur_nv12.clone_from(&prev_nv12);
                        faces_cur = faces_prev.clone();
                        hist_cur = hist_prev;
                        luma_cur = luma_prev;
                        mfsr_cur = mfsr_prev;
                    }
                }
            }
            if eof {
                break;
            }
        }
    }

    let presr_frames_cleaned = reader.frames_cleaned;
    drop(reader);
    let _ = th_dec.join();
    let _ = dec.wait();
    Ok(AnalyticClipOutcome {
        cuda_used: true,
        hypertsr_frames,
        ofa_10bit_frames,
        faces_restored,
        presr_frames_cleaned,
        strobe_flashes_guarded,
        deinterlaced,
        kept_vsr_conv: Some(vsr_conv),
    })
}


use crate::hyper_conv_media::hc_cmd_no_window;

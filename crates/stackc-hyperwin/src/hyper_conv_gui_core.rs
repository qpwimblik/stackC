//! Hyper Converter — Stage 3A: Pure-Rust 3-Tab Dark-HUD State & Canvas Renderer (`1160x740`).
//!
//! Uses `stackc::win_gdi_hud` primitives. Zero external crates, zero `.unwrap()` outside tests.

use std::path::PathBuf;

use stackc::win_gdi_hud::{draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};
use crate::hyper_conv_audio::AudioConvertConfig;
use crate::hyper_conv_image::ImageConvertConfig;
use crate::hyper_conv_media::ConversionVerifyReport;
use crate::hyper_conv_video::{VideoConvertConfig, VideoFpsMode, VideoJobMode};
pub use crate::hyper_conv_video::VideoResolutionMode;
pub use crate::hyper_vid_pipeline::{
    hv_pipe_clear_director_cache, hv_pipe_plan_and_preview_speech, hv_pipe_run_full_director,
    hv_pipe_runtime_ready, hv_pipe_write_sample_script, CinemaLookPreset, ContinuityMode,
    DirectorPipelineConfig, NativeDiffusionRes, PhysicsMode, SceneTransitionMode,
};

pub const HC_W: usize = 1160;
pub const HC_H: usize = 740;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperConvTab {
    Audio2496,
    Video4k60,
    ImageHdrPng,
    AiDirector,
    Inspector,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HyperConvAction {
    None,
    SelectTab(HyperConvTab),
    AddAudioFiles,
    ClearAudioQueue,
    CycleAirMode,
    CycleFlacLevel,
    StartAudioConvert,
    AddVideoFiles,
    AttachExternalAudio,
    ClearVideoQueue,
    ToggleVideoJobMode,
    ToggleVideoResolution,
    ApplyYouTube4k60HdrPreset,
    CycleHdrMode,
    CyclePeakNits,
    CycleFpsMode,
    CycleEncoderMode,
    CycleOfaMode,
    CycleSrMode,
    CycleFaceRestoreMode,
    CyclePreSrMode,
    CycleAudioProfile,
    StartVideoConvert,
    AddImageFiles,
    ClearImageQueue,
    CycleImgSrMode,
    CycleImgScale,
    CycleImgHdr,
    CycleImgNits,
    ToggleImgDeblock,
    StartImageConvert,
    PickDirectorScript,
    CreateSampleDirectorScript,
    PickDirectorOutput,
    PickDirectorRefImage,
    ClearDirectorCache,
    CycleDirectorDuration,
    CycleDirectorContinuity,
    CycleDirectorTransition,
    ToggleDirectorQuality,
    CycleDirectorLook,
    CycleDirectorPhysics,
    CycleDirectorNativeRes,
    ToggleDirectorResolution,
    CycleDirectorColor,
    ToggleDirectorCadence,
    ToggleDirectorTurbo,
    ToggleDirectorLipSync,
    ToggleDirectorHighRes,
    ToggleDirectorHiresPolish,
    ToggleDirectorDraft,
    ToggleDirectorGfpgan,
    ToggleDirectorCinemaKit,
    PreviewDirectorSpeech,
    StartDirectorRender,
    InspectFile,
    RunSelfTest,
    OpenOutputDir,
}

#[derive(Clone, Debug)]
struct HitRect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    action: HyperConvAction,
}

pub struct HyperConvGuiState {
    pub tab: HyperConvTab,
    pub audio_queue: Vec<PathBuf>,
    pub video_queue: Vec<PathBuf>,
    pub image_queue: Vec<PathBuf>,
    pub ext_audio: Option<PathBuf>,
    pub output_dir: PathBuf,
    pub audio_cfg: AudioConvertConfig,
    pub video_cfg: VideoConvertConfig,
    pub image_cfg: ImageConvertConfig,
    pub director_cfg: DirectorPipelineConfig,
    pub director_script_path: Option<PathBuf>,
    pub director_output_path: Option<PathBuf>,
    pub director_prompt_text: String,
    pub busy: bool,
    pub progress: f32,
    pub status_line: String,
    pub log_lines: Vec<String>,
    pub last_output: Option<PathBuf>,
    pub last_verify: Option<ConversionVerifyReport>,
    pub ffmpeg_ready: bool,
    pub cuda_ready: bool,
    pub director_ready: bool,
    hits: Vec<HitRect>,
}

impl Default for HyperConvGuiState {
    fn default() -> Self {
        let out_dir = std::env::var_os("USERPROFILE")
            .map(|p| PathBuf::from(p).join("Videos").join("HyperConverter"))
            .unwrap_or_else(|| PathBuf::from("."));
        Self {
            tab: HyperConvTab::Video4k60,
            audio_queue: Vec::new(),
            video_queue: Vec::new(),
            image_queue: Vec::new(),
            ext_audio: None,
            output_dir: out_dir,
            audio_cfg: AudioConvertConfig::default(),
            video_cfg: VideoConvertConfig::default(),
            image_cfg: ImageConvertConfig::default(),
            director_cfg: DirectorPipelineConfig::default(),
            director_script_path: None,
            director_output_path: None,
            director_prompt_text: "[STYLE: cinematic sci-fi noir, rainy neon reflections] [NARRATOR: \"One prompt to a mastered four K sixty film.\"]".to_string(),
            busy: false,
            progress: 0.0,
            status_line: "Ready — drag & drop media or a .txt AI Director script here.".to_string(),
            log_lines: vec![
                "Default MP4 Audio: FLAC 24-bit / 96 kHz + E-AC-3 TV Compat (640k)".to_string(),
                "AI Director: FastWan2.2 TI2V 5B + Piper TTS + Wav2Lip-GAN ONNX ready".to_string(),
            ],
            last_output: None,
            last_verify: None,
            ffmpeg_ready: false,
            cuda_ready: false,
            director_ready: false,
            hits: Vec::new(),
        }
    }
}

impl HyperConvGuiState {
    pub fn resolved_director_output_path(&self) -> PathBuf {
        if let Some(ref p) = self.director_output_path {
            return p.clone();
        }
        let stem_raw = self
            .director_script_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("ai_director");
        let stem: String = stem_raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        let safe_stem = if stem.is_empty() { "ai_director" } else { stem.as_str() };
        let fps_tag = if self.director_cfg.fps_mode == VideoFpsMode::Cinema24Shutter { "24" } else { "60" };
        self.output_dir.join(format!(
            "{}_{}{}_{}.mp4",
            safe_stem,
            self.director_cfg.resolution.cli_tag(),
            fps_tag,
            self.director_cfg.hdr_mode.hc_vid_cli_tag()
        ))
    }

    pub fn push_log(&mut self, line: impl Into<String>) {
        self.log_lines.push(line.into());
        if self.log_lines.len() > 14 {
            let drain = self.log_lines.len() - 14;
            self.log_lines.drain(..drain);
        }
    }

    pub fn add_dropped_files(&mut self, files: Vec<PathBuf>) {
        let mut added_a = 0usize;
        let mut added_v = 0usize;
        let mut added_i = 0usize;
        for p in files {
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "mp3" | "wav" | "flac" | "aac" | "m4a" | "ogg" | "opus" | "wma" | "aiff" => {
                    self.audio_queue.push(p);
                    added_a += 1;
                }
                "mp4" | "mkv" | "mov" | "avi" | "webm" | "ts" | "m2ts" | "wmv" | "flv" => {
                    self.video_queue.push(p);
                    added_v += 1;
                }
                "jpg" | "jpeg" | "png" | "webp" | "bmp" | "tif" | "tiff" | "avif" => {
                    self.image_queue.push(p);
                    added_i += 1;
                }
                "txt" | "md" => {
                    if let Ok(txt) = std::fs::read_to_string(&p) {
                        self.director_prompt_text = txt.chars().take(16_384).collect();
                        self.director_script_path = Some(p);
                        self.tab = HyperConvTab::AiDirector;
                        self.status_line = format!(
                            "Loaded AI Director script ({} chars).",
                            self.director_prompt_text.chars().count()
                        );
                    }
                }
                _ => {}
            }
        }
        if added_v > 0 {
            self.tab = HyperConvTab::Video4k60;
            self.status_line = format!("Added {} video file(s) to 4K60 queue.", added_v);
        } else if added_i > 0 {
            self.tab = HyperConvTab::ImageHdrPng;
            self.status_line = format!("Added {} image file(s) to 24MP HDR PNG queue.", added_i);
        } else if added_a > 0 {
            self.tab = HyperConvTab::Audio2496;
            self.status_line = format!("Added {} audio file(s) to 24/96 FLAC queue.", added_a);
        }
    }

    pub fn route_hc_click(&self, x: i32, y: i32) -> HyperConvAction {
        for h in self.hits.iter().rev() {
            if x >= h.x0 && x < h.x1 && y >= h.y0 && y < h.y1 {
                return h.action.clone();
            }
        }
        HyperConvAction::None
    }

    pub fn apply_ui_only_action(&mut self, action: &HyperConvAction) -> bool {
        match action {
            HyperConvAction::SelectTab(t) => {
                self.tab = *t;
                true
            }
            HyperConvAction::ClearAudioQueue => {
                if !self.busy {
                    self.audio_queue.clear();
                    self.status_line = "Audio queue cleared.".to_string();
                }
                true
            }
            HyperConvAction::ClearVideoQueue => {
                if !self.busy {
                    self.video_queue.clear();
                    self.ext_audio = None;
                    self.status_line = "Video queue cleared.".to_string();
                }
                true
            }
            HyperConvAction::CycleAirMode => {
                self.audio_cfg.air_mode = self.audio_cfg.air_mode.next_audio_mode();
                self.video_cfg.audio_air_mode = self.audio_cfg.air_mode;
                true
            }
            HyperConvAction::CycleFlacLevel => {
                self.audio_cfg.flac_level = (self.audio_cfg.flac_level + 1) % 9;
                true
            }
            HyperConvAction::ToggleVideoJobMode => {
                self.video_cfg.job_mode = match self.video_cfg.job_mode {
                    VideoJobMode::MergeMultiInputs => VideoJobMode::BatchIndividual,
                    VideoJobMode::BatchIndividual => VideoJobMode::MergeMultiInputs,
                };
                true
            }
            HyperConvAction::ToggleVideoResolution => {
                self.video_cfg.resolution = self.video_cfg.resolution.next_hc_res_mode();
                true
            }
            HyperConvAction::ApplyYouTube4k60HdrPreset => {
                let was_native = self.video_cfg.fps_mode == VideoFpsMode::PuristNativeFps;
                self.video_cfg.apply_youtube_4k60_hdr10_preset();
                if was_native {
                    self.video_cfg.fps_mode = VideoFpsMode::PuristNativeFps;
                    self.status_line = "Preset applied: YouTube 4K HDR10 (BT.2020 PQ + MDCV/CLLI + AAC-LC 48k 384k | Native FPS kept).".to_string();
                } else {
                    self.status_line = "Preset applied: YouTube 4K60 HDR10 (BT.2020 PQ + MDCV/CLLI + 1s Closed GOP + AAC-LC 48k 384k).".to_string();
                }
                true
            }
            HyperConvAction::CycleHdrMode => {
                self.video_cfg.hdr_mode = self.video_cfg.hdr_mode.next_hc_video_mode();
                true
            }
            HyperConvAction::CyclePeakNits => {
                if self.video_cfg.hdr_mode.hc_vid_is_hdr() {
                    self.video_cfg.peak_nits = match self.video_cfg.peak_nits {
                        400 => 600,
                        600 => 1000,
                        _ => 400,
                    };
                } else {
                    self.status_line = "Peak luminance applies to HDR modes (Standard SDR uses 100 nits Rec.709).".to_string();
                }
                true
            }
            HyperConvAction::CycleFpsMode => {
                self.video_cfg.fps_mode = self.video_cfg.fps_mode.next_hc_video_mode();
                self.status_line = match self.video_cfg.fps_mode {
                    VideoFpsMode::Smooth60AdaOfa => "FPS: 60HZ (OFA) — smooth 60fps optical-flow motion interpolation.".to_string(),
                    VideoFpsMode::PuristNativeFps => "FPS: NATIVE — preserves exact source frame rate (23.976/24/25/29.97/30/50/60fps), zero interpolation.".to_string(),
                    VideoFpsMode::Cinema24Shutter => "FPS: 24HZ CINEMA — 24fps film cadence with 180-degree shutter blend.".to_string(),
                    VideoFpsMode::Cinema60Blend => "FPS: 60HZ BLEND — smooth 60fps temporal blend without optical flow.".to_string(),
                };
                true
            }
            HyperConvAction::CycleEncoderMode => {
                self.video_cfg.encoder_mode = self.video_cfg.encoder_mode.next_hc_video_mode();
                true
            }
            HyperConvAction::CycleOfaMode => {
                match (self.video_cfg.stream_ada_ofa, self.video_cfg.force_ada_ofa) {
                    (true, false) => {
                        self.video_cfg.force_ada_ofa = true;
                        self.status_line = "GPU OFA: FORCE ALL (runs Ada OFA even on sub-720p clips).".to_string();
                    }
                    (true, true) => {
                        self.video_cfg.stream_ada_ofa = false;
                        self.video_cfg.force_ada_ofa = false;
                        self.status_line = "GPU OFA: OFF (direct CUDA Catmull-Rom + BT.2087+PQ upscaling).".to_string();
                    }
                    _ => {
                        self.video_cfg.stream_ada_ofa = true;
                        self.video_cfg.force_ada_ofa = false;
                        self.status_line = "GPU OFA: AUTO >=720P (skips OFA on low-res/low-bitrate web rips).".to_string();
                    }
                }
                true
            }
            HyperConvAction::CycleSrMode => {
                self.video_cfg.sr_mode = self.video_cfg.sr_mode.next_sr_mode();
                self.status_line = match self.video_cfg.sr_mode {
                    crate::hyper_conv_video::VideoSrMode::AutoSmart => {
                        "SR: AUTO (SWAR21 ranks RTX VSR -> Real-ESRGAN DML -> CUDA Catmull-Rom).".to_string()
                    }
                    crate::hyper_conv_video::VideoSrMode::CascadedUltra => {
                        "SR: CASCADE ULTRA (Pre-SR MCTF -> ESRGAN 4x -> GFPGAN -> Stage-2 VSR/Catmull-Rom).".to_string()
                    }
                    crate::hyper_conv_video::VideoSrMode::RtxVsrGpu => {
                        "SR: RTX VSR 10B (native D3D11 nvvitvsr.dll zero-copy -> 10-bit P010 HDR10).".to_string()
                    }
                    crate::hyper_conv_video::VideoSrMode::RealEsrganGpu => {
                        "SR: REAL-ESRGAN GPU (forces DirectML realesr-general-x4v3 neural 4x SR).".to_string()
                    }
                    crate::hyper_conv_video::VideoSrMode::AnalyticCuda => {
                        "SR: CUDA ANALYTIC (fastest fused CUDA Catmull-Rom + MCTF + BT.2087+PQ).".to_string()
                    }
                };
                true
            }
            HyperConvAction::CycleFaceRestoreMode => {
                self.video_cfg.face_restore_mode = self.video_cfg.face_restore_mode.next_face_mode();
                self.status_line = format!("Face restore: {} (uses GFPGAN 1.4 + asinh/S^3 lock).", self.video_cfg.face_restore_mode.label());
                true
            }
            HyperConvAction::CyclePreSrMode => {
                self.video_cfg.presr_mode = self.video_cfg.presr_mode.next_presr_mode();
                self.status_line = format!("Pre-SR cleanup: {} (deblock + dering + 3-frame MCTF + bwdif).", self.video_cfg.presr_mode.label());
                true
            }
            HyperConvAction::CycleAudioProfile => {
                self.video_cfg.audio_profile = self.video_cfg.audio_profile.next_audio_mode();
                true
            }
            HyperConvAction::ClearImageQueue => {
                if !self.busy {
                    self.image_queue.clear();
                    self.status_line = "Image queue cleared.".to_string();
                }
                true
            }
            HyperConvAction::CycleImgSrMode => {
                self.image_cfg.sr_mode = self.image_cfg.sr_mode.hc_img_sr_next();
                self.status_line = format!("Image SR engine: {}", self.image_cfg.sr_mode.hc_img_sr_label());
                true
            }
            HyperConvAction::CycleImgScale => {
                self.image_cfg.scale_target = self.image_cfg.scale_target.hc_img_scale_next();
                true
            }
            HyperConvAction::CycleImgHdr => {
                self.image_cfg.hdr_mode = self.image_cfg.hdr_mode.hc_img_hdr_next();
                true
            }
            HyperConvAction::CycleImgNits => {
                self.image_cfg.peak_nits = match self.image_cfg.peak_nits {
                    400 => 600,
                    600 => 1000,
                    _ => 400,
                };
                true
            }
            HyperConvAction::ToggleImgDeblock => {
                self.image_cfg.deblock_jpeg = !self.image_cfg.deblock_jpeg;
                true
            }
            HyperConvAction::CycleDirectorDuration => {
                self.director_cfg.target_duration_s = match self.director_cfg.target_duration_s as u32 {
                    0..=15 => 30.0,
                    16..=45 => 60.0,
                    46..=90 => 120.0,
                    91..=150 => 180.0,
                    _ => 10.0,
                };
                true
            }
            HyperConvAction::CycleDirectorContinuity => {
                self.director_cfg.continuity_mode = self.director_cfg.continuity_mode.hv_dir_continuity_next();
                true
            }
            HyperConvAction::CycleDirectorTransition => {
                self.director_cfg.transition_mode = self.director_cfg.transition_mode.hv_pipe_transition_next();
                true
            }
            HyperConvAction::CycleDirectorColor => {
                self.director_cfg.hdr_mode = self.director_cfg.hdr_mode.next_hc_video_mode();
                true
            }
            HyperConvAction::ToggleDirectorCadence => {
                self.director_cfg.fps_mode = if self.director_cfg.fps_mode == VideoFpsMode::Cinema24Shutter {
                    VideoFpsMode::Smooth60AdaOfa
                } else {
                    VideoFpsMode::Cinema24Shutter
                };
                true
            }
            HyperConvAction::ToggleDirectorTurbo => {
                let next = !(self.director_cfg.enable_turbo_diffusion && self.director_cfg.enable_pareto_scheduler);
                self.director_cfg.enable_turbo_diffusion = next;
                self.director_cfg.enable_pareto_scheduler = next;
                true
            }
            HyperConvAction::ToggleDirectorLipSync => {
                self.director_cfg.enable_lipsync = !self.director_cfg.enable_lipsync;
                true
            }
            HyperConvAction::ToggleDirectorHighRes => {
                self.director_cfg.native_res = self.director_cfg.native_res.hv_rt_res_next();
                self.director_cfg.want_high_res = self.director_cfg.native_res == NativeDiffusionRes::High832x480;
                true
            }
            HyperConvAction::CycleDirectorNativeRes => {
                self.director_cfg.native_res = self.director_cfg.native_res.hv_rt_res_next();
                self.director_cfg.want_high_res = self.director_cfg.native_res == NativeDiffusionRes::High832x480;
                true
            }
            HyperConvAction::ToggleDirectorQuality => {
                self.director_cfg.cinema_q6k = !self.director_cfg.cinema_q6k;
                true
            }
            HyperConvAction::CycleDirectorLook => {
                self.director_cfg.look_preset = self.director_cfg.look_preset.hv_phys_look_next();
                true
            }
            HyperConvAction::CycleDirectorPhysics => {
                self.director_cfg.physics_mode = self.director_cfg.physics_mode.hv_phys_mode_next();
                true
            }
            HyperConvAction::ToggleDirectorResolution => {
                self.director_cfg.resolution = self.director_cfg.resolution.next_hc_res_mode();
                true
            }
            HyperConvAction::ToggleDirectorHiresPolish => {
                self.director_cfg.hires_polish = !self.director_cfg.hires_polish;
                true
            }
            HyperConvAction::ToggleDirectorDraft => {
                self.director_cfg.draft_tae_mode = !self.director_cfg.draft_tae_mode;
                true
            }
            HyperConvAction::ToggleDirectorGfpgan => {
                self.director_cfg.enable_gfpgan = !self.director_cfg.enable_gfpgan;
                true
            }
            HyperConvAction::ToggleDirectorCinemaKit => {
                let next = !(self.director_cfg.enable_auto_score && self.director_cfg.enable_subtitles && self.director_cfg.enable_ofa_60fps);
                self.director_cfg.enable_auto_score = next;
                self.director_cfg.enable_subtitles = next;
                self.director_cfg.enable_ofa_60fps = next;
                true
            }
            _ => false,
        }
    }

    fn push_btn(
        &mut self,
        rgba: &mut [u8],
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        label: &str,
        accent: [u8; 4],
        active: bool,
        action: HyperConvAction,
    ) {
        let bg = if active {
            [accent[0] / 3, accent[1] / 3, accent[2] / 3, 255]
        } else {
            [26, 33, 46, 255]
        };
        fill_rect_rgba(rgba, HC_W, HC_H, x0, y0, x1, y1, bg, false);
        stroke_rect_rgba(rgba, HC_W, HC_H, x0, y0, x1, y1, 1, accent, false);
        draw_text_rgba(
            rgba,
            HC_W,
            HC_H,
            x0 + 10,
            y0 + ((y1 - y0) - 7) / 2,
            1,
            label,
            [236, 242, 250, 255],
            true,
            true,
            false,
        );
        self.hits.push(HitRect {
            x0,
            y0,
            x1,
            y1,
            action,
        });
    }

    pub fn draw_hc_canvas_rgba(&mut self, rgba: &mut [u8]) {
        self.hits.clear();
        // Background
        fill_rect_rgba(rgba, HC_W, HC_H, 0, 0, HC_W as i32, HC_H as i32, [11, 15, 23, 255], false);
        // Header bar
        fill_rect_rgba(rgba, HC_W, HC_H, 0, 0, HC_W as i32, 62, [18, 24, 38, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 0, 61, HC_W as i32, 62, 1, [48, 120, 195, 255], false);
        draw_text_rgba(
            rgba,
            HC_W,
            HC_H,
            24,
            16,
            2,
            "HYPER CONVERTER 1.0",
            [110, 210, 255, 255],
            true,
            true,
            false,
        );
        draw_text_rgba(
            rgba,
            HC_W,
            HC_H,
            24,
            39,
            1,
            "24/96 FLAC + 4K/1080P HEVC/AV1 (60HZ / NATIVE FPS) + 24MP PNG",
            [155, 175, 202, 255],
            true,
            true,
            false,
        );

        let badge = format!(
            "FFMPEG:{}  CUDA:{}  AI:{}",
            if self.ffmpeg_ready { "OK" } else { "NO" },
            if self.cuda_ready { "RTX" } else { "CPU" },
            if self.director_ready { "OK" } else { "NO" }
        );
        let badge_col = if self.ffmpeg_ready && self.cuda_ready {
            [95, 235, 155, 255]
        } else {
            [245, 190, 90, 255]
        };
        draw_text_rgba(rgba, HC_W, HC_H, 860, 24, 1, &badge, badge_col, true, true, false);

        // 5 Tabs
        self.push_btn(
            rgba, 24, 76, 196, 114,
            "1. AUDIO 24/96", [80, 200, 255, 255],
            self.tab == HyperConvTab::Audio2496,
            HyperConvAction::SelectTab(HyperConvTab::Audio2496),
        );
        self.push_btn(
            rgba, 202, 76, 384, 114,
            "2. VIDEO 4K/1080P", [120, 235, 165, 255],
            self.tab == HyperConvTab::Video4k60,
            HyperConvAction::SelectTab(HyperConvTab::Video4k60),
        );
        self.push_btn(
            rgba, 390, 76, 566, 114,
            "3. IMAGE 24MP", [250, 165, 95, 255],
            self.tab == HyperConvTab::ImageHdrPng,
            HyperConvAction::SelectTab(HyperConvTab::ImageHdrPng),
        );
        self.push_btn(
            rgba, 572, 76, 758, 114,
            "4. AI DIRECTOR", [210, 130, 255, 255],
            self.tab == HyperConvTab::AiDirector,
            HyperConvAction::SelectTab(HyperConvTab::AiDirector),
        );
        self.push_btn(
            rgba, 764, 76, 942, 114,
            "5. INSPECT", [235, 195, 95, 255],
            self.tab == HyperConvTab::Inspector,
            HyperConvAction::SelectTab(HyperConvTab::Inspector),
        );
        self.push_btn(
            rgba, 950, 76, 1136, 114,
            "OPEN OUTPUT DIR", [115, 145, 195, 255],
            false,
            HyperConvAction::OpenOutputDir,
        );

        match self.tab {
            HyperConvTab::Audio2496 => self.render_audio_tab(rgba),
            HyperConvTab::Video4k60 => self.render_video_tab(rgba),
            HyperConvTab::ImageHdrPng => self.hc_img_render_tab(rgba),
            HyperConvTab::AiDirector => self.hc_dir_render_tab(rgba),
            HyperConvTab::Inspector => self.render_inspector_tab(rgba),
        }

        // Bottom Progress + Log Dock
        fill_rect_rgba(rgba, HC_W, HC_H, 24, 578, 1136, 718, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 24, 578, 1136, 718, 1, [45, 62, 88, 255], false);
        fill_rect_rgba(rgba, HC_W, HC_H, 38, 592, 1122, 610, [26, 34, 50, 255], false);
        let bar_w = (1084.0 * self.progress.clamp(0.0, 1.0)) as i32;
        if bar_w > 0 {
            fill_rect_rgba(rgba, HC_W, HC_H, 38, 592, 38 + bar_w, 610, [65, 210, 155, 255], false);
        }
        draw_text_rgba(
            rgba,
            HC_W,
            HC_H,
            38,
            618,
            1,
            &truncate_line(&self.status_line, 118),
            [220, 234, 250, 255],
            false,
            true,
            false,
        );
        let mut ly = 638;
        for line in self.log_lines.iter().rev().take(4).rev() {
            draw_text_rgba(
                rgba,
                HC_W,
                HC_H,
                38,
                ly,
                1,
                &truncate_line(line, 122),
                [140, 165, 195, 255],
                false,
                true,
                false,
            );
            ly += 18;
        }
    }

    fn render_audio_tab(&mut self, rgba: &mut [u8]) {
        fill_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, 1, [48, 86, 128, 255], false);
        draw_text_rgba(
            rgba,
            HC_W,
            HC_H,
            38,
            144,
            1,
            "STAGED AUDIO QUEUE (DROP MP3/WAV/AAC/OGG/OPUS HERE)",
            [110, 210, 255, 255],
            true,
            true,
            false,
        );
        let mut y = 172;
        if self.audio_queue.is_empty() {
            draw_text_rgba(
                rgba,
                HC_W,
                HC_H,
                44,
                220,
                1,
                "Queue is empty. Drag & drop audio files or click ADD AUDIO FILES.",
                [135, 155, 180, 255],
                false,
                true,
                false,
            );
        } else {
            for (i, p) in self.audio_queue.iter().take(16).enumerate() {
                let s = format!("{:02}. {}", i + 1, p.file_name().and_then(|n| n.to_str()).unwrap_or("file"));
                draw_text_rgba(rgba, HC_W, HC_H, 42, y, 1, &truncate_line(&s, 72), [225, 236, 248, 255], false, true, false);
                y += 22;
            }
        }

        fill_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, 1, [48, 86, 128, 255], false);
        self.push_btn(rgba, 758, 152, 938, 190, "ADD AUDIO FILES", [80, 200, 255, 255], false, HyperConvAction::AddAudioFiles);
        self.push_btn(rgba, 948, 152, 1118, 190, "CLEAR QUEUE", [190, 95, 95, 255], false, HyperConvAction::ClearAudioQueue);

        let air_lbl = format!("DSP: {}", self.audio_cfg.air_mode.label());
        self.push_btn(rgba, 758, 214, 1118, 256, &air_lbl, [105, 195, 245, 255], true, HyperConvAction::CycleAirMode);
        let lvl_lbl = format!("FLAC COMPRESSION LEVEL: {}", self.audio_cfg.flac_level);
        self.push_btn(rgba, 758, 274, 1118, 316, &lvl_lbl, [105, 195, 245, 255], false, HyperConvAction::CycleFlacLevel);

        draw_text_rgba(rgba, HC_W, HC_H, 760, 342, 1, "OUTPUT: 24-BIT / 96,000 HZ .FLAC", [110, 235, 165, 255], true, true, false);
        draw_text_rgba(rgba, HC_W, HC_H, 760, 364, 1, "AVX2 HALF-BAND 2X + POLYPHASE 44.1->96", [165, 185, 210, 255], true, true, false);
        draw_text_rgba(rgba, HC_W, HC_H, 760, 386, 1, "ASINH -0.50 DBFS ISP LIMITER + TPDF", [165, 185, 210, 255], true, true, false);

        self.push_btn(
            rgba,
            758,
            482,
            1118,
            536,
            if self.busy { "CONVERTING..." } else { "CONVERT TO 24/96 FLAC" },
            [80, 235, 155, 255],
            !self.busy,
            HyperConvAction::StartAudioConvert,
        );
    }

    fn render_video_tab(&mut self, rgba: &mut [u8]) {
        fill_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, 1, [54, 118, 92, 255], false);
        draw_text_rgba(
            rgba,
            HC_W,
            HC_H,
            38,
            144,
            1,
            "MULTI-INPUT VIDEO QUEUE (BATCH OR MERGE TO 60HZ / NATIVE FPS MP4)",
            [120, 235, 165, 255],
            true,
            true,
            false,
        );
        let mut y = 172;
        if self.video_queue.is_empty() {
            draw_text_rgba(
                rgba,
                HC_W,
                HC_H,
                44,
                220,
                1,
                "Queue is empty. Drag & drop video files or click ADD VIDEOS.",
                [135, 155, 180, 255],
                false,
                true,
                false,
            );
        } else {
            for (i, p) in self.video_queue.iter().take(15).enumerate() {
                let s = format!("{:02}. {}", i + 1, p.file_name().and_then(|n| n.to_str()).unwrap_or("clip"));
                draw_text_rgba(rgba, HC_W, HC_H, 42, y, 1, &truncate_line(&s, 72), [225, 236, 248, 255], false, true, false);
                y += 22;
            }
        }
        if let Some(ref ext) = self.ext_audio {
            let s = format!("EXT AUDIO: {}", ext.file_name().and_then(|n| n.to_str()).unwrap_or("audio"));
            draw_text_rgba(rgba, HC_W, HC_H, 42, 526, 1, &truncate_line(&s, 72), [110, 210, 255, 255], true, true, false);
        }

        fill_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, 1, [54, 118, 92, 255], false);
        self.push_btn(rgba, 758, 142, 932, 174, "ADD VIDEOS", [120, 235, 165, 255], false, HyperConvAction::AddVideoFiles);
        self.push_btn(rgba, 942, 142, 1118, 174, "CLEAR QUEUE", [190, 95, 95, 255], false, HyperConvAction::ClearVideoQueue);
        self.push_btn(rgba, 758, 180, 932, 212, "EXT AUDIO", [90, 195, 245, 255], false, HyperConvAction::AttachExternalAudio);
        let jm = match self.video_cfg.job_mode {
            VideoJobMode::MergeMultiInputs => "MODE: MERGE ALL",
            VideoJobMode::BatchIndividual => "MODE: BATCH EACH",
        };
        self.push_btn(rgba, 942, 180, 1118, 212, jm, [225, 190, 95, 255], true, HyperConvAction::ToggleVideoJobMode);

        let yt_active = self.video_cfg.resolution == VideoResolutionMode::Res4K
            && self.video_cfg.hdr_mode == crate::hyper_conv_video::VideoHdrMode::YouTubeHdr10
            && self.video_cfg.audio_profile == crate::hyper_conv_audio::Mp4AudioProfile::Aac48k384YouTube;
        self.push_btn(
            rgba,
            758,
            218,
            1118,
            250,
            "PRESET: YOUTUBE 4K HDR10 (1-CLICK)",
            [255, 95, 95, 255],
            yt_active,
            HyperConvAction::ApplyYouTube4k60HdrPreset,
        );

        let is_hdr = self.video_cfg.hdr_mode.hc_vid_is_hdr();
        let color_lbl = format!("COLOR: {}", self.video_cfg.hdr_mode.label());
        let color_col = if is_hdr { [120, 235, 165, 255] } else { [95, 195, 255, 255] };
        self.push_btn(rgba, 758, 258, 1118, 290, &color_lbl, color_col, true, HyperConvAction::CycleHdrMode);
        let (nits_lbl, nits_col) = if is_hdr {
            (format!("NITS: {}", self.video_cfg.peak_nits), [235, 195, 95, 255])
        } else {
            ("NITS: SDR 100".to_string(), [125, 145, 170, 255])
        };
        self.push_btn(rgba, 758, 296, 934, 328, &nits_lbl, nits_col, false, HyperConvAction::CyclePeakNits);
        let sr_lbl = self.video_cfg.sr_mode.short_label();
        let sr_active = self.video_cfg.sr_mode != crate::hyper_conv_video::VideoSrMode::AnalyticCuda;
        let sr_col = match self.video_cfg.sr_mode {
            crate::hyper_conv_video::VideoSrMode::RtxVsrGpu => [118, 245, 110, 255],
            crate::hyper_conv_video::VideoSrMode::CascadedUltra => [245, 125, 255, 255],
            crate::hyper_conv_video::VideoSrMode::AutoSmart => [95, 225, 185, 255],
            crate::hyper_conv_video::VideoSrMode::RealEsrganGpu => [255, 165, 95, 255],
            crate::hyper_conv_video::VideoSrMode::AnalyticCuda => [125, 155, 185, 255],
        };
        self.push_btn(rgba, 942, 296, 1118, 328, sr_lbl, sr_col, sr_active, HyperConvAction::CycleSrMode);
        let res_tag = self.video_cfg.resolution.short_tag();
        let fps_hud = self.video_cfg.fps_mode.short_hud_tag();
        let res_btn = format!("OUT: {} {}", res_tag, fps_hud);
        self.push_btn(rgba, 758, 334, 934, 366, &res_btn, [120, 235, 165, 255], self.video_cfg.resolution == VideoResolutionMode::Res1080p, HyperConvAction::ToggleVideoResolution);
        let fps_lbl = self.video_cfg.fps_mode.short_gui_label();
        let (fps_col, fps_active) = match self.video_cfg.fps_mode {
            VideoFpsMode::PuristNativeFps => ([110, 235, 165, 255], true),
            VideoFpsMode::Cinema24Shutter => ([245, 195, 105, 255], true),
            VideoFpsMode::Smooth60AdaOfa | VideoFpsMode::Cinema60Blend => ([90, 195, 245, 255], false),
        };
        self.push_btn(rgba, 942, 334, 1118, 366, fps_lbl, fps_col, fps_active, HyperConvAction::CycleFpsMode);
        let enc = match self.video_cfg.encoder_mode {
            crate::hyper_conv_video::VideoEncoderMode::AdaNvencHevc10 => "ENC: NVENC HEVC",
            crate::hyper_conv_video::VideoEncoderMode::AdaNvencAv1_10 => "ENC: NVENC AV1 10B",
            crate::hyper_conv_video::VideoEncoderMode::ArchivalX26510 => "ENC: X265 CPU",
        };
        self.push_btn(rgba, 758, 372, 934, 404, enc, [175, 155, 245, 255], false, HyperConvAction::CycleEncoderMode);
        let (ofa_lbl, ofa_col, ofa_on) = if self.video_cfg.fps_mode == VideoFpsMode::PuristNativeFps {
            ("OFA: BYPASSED (NAT)", [125, 145, 170, 255], false)
        } else {
            match (self.video_cfg.stream_ada_ofa, self.video_cfg.force_ada_ofa) {
                (true, false) => ("OFA: AUTO >=720P", [120, 235, 165, 255], true),
                (true, true) => ("OFA: FORCE ALL", [245, 185, 85, 255], true),
                _ => ("OFA: OFF", [125, 145, 170, 255], false),
            }
        };
        self.push_btn(rgba, 942, 372, 1118, 404, ofa_lbl, ofa_col, ofa_on, HyperConvAction::CycleOfaMode);
        let ap = format!("MP4: {}", self.video_cfg.audio_profile.label());
        self.push_btn(rgba, 758, 410, 1118, 442, &ap, [80, 210, 255, 255], true, HyperConvAction::CycleAudioProfile);
        let fr_on = self.video_cfg.face_restore_mode != crate::hyper_conv_video::VideoFaceRestoreMode::Off;
        let ps_on = self.video_cfg.presr_mode != crate::hyper_conv_video::VideoPreSrMode::Off;
        self.push_btn(rgba, 758, 446, 934, 478, self.video_cfg.face_restore_mode.label(), [245, 155, 210, 255], fr_on, HyperConvAction::CycleFaceRestoreMode);
        self.push_btn(rgba, 942, 446, 1118, 478, self.video_cfg.presr_mode.label(), [120, 215, 245, 255], ps_on, HyperConvAction::CyclePreSrMode);

        let cta = if self.busy {
            format!("ENCODING {} {}...", res_tag, fps_hud)
        } else {
            match self.video_cfg.hdr_mode {
                crate::hyper_conv_video::VideoHdrMode::DolbyVision81Hdr10 => format!("CONVERT TO {} {} DOVI MP4", res_tag, fps_hud),
                crate::hyper_conv_video::VideoHdrMode::YouTubeHdr10 => format!("CONVERT TO {} {} YOUTUBE HDR10 MP4", res_tag, fps_hud),
                crate::hyper_conv_video::VideoHdrMode::SamsungHdr10 => format!("CONVERT TO {} {} HDR10 MP4", res_tag, fps_hud),
                crate::hyper_conv_video::VideoHdrMode::SdrRec709HighQ => format!("CONVERT TO {} {} SDR 10-BIT MP4", res_tag, fps_hud),
                crate::hyper_conv_video::VideoHdrMode::StandardSdr8Bit => format!("CONVERT TO {} {} SDR 8-BIT MP4", res_tag, fps_hud),
            }
        };
        self.push_btn(
            rgba,
            758,
            486,
            1118,
            542,
            &cta,
            if yt_active { [255, 95, 95, 255] } else if is_hdr { [80, 235, 155, 255] } else { [95, 195, 255, 255] },
            !self.busy,
            HyperConvAction::StartVideoConvert,
        );
    }

    fn hc_img_render_tab(&mut self, rgba: &mut [u8]) {
        fill_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, 1, [145, 96, 52, 255], false);
        draw_text_rgba(
            rgba, HC_W, HC_H, 38, 144, 1,
            "IMAGE QUEUE (DROP JPG/PNG/WEBP/BMP/TIFF/AVIF HERE)",
            [250, 175, 105, 255], true, true, false,
        );
        let mut y = 172;
        if self.image_queue.is_empty() {
            draw_text_rgba(
                rgba, HC_W, HC_H, 44, 220, 1,
                "Queue is empty. Drag & drop JPG/images or click ADD IMAGES.",
                [135, 155, 180, 255], false, true, false,
            );
        } else {
            for (i, p) in self.image_queue.iter().take(16).enumerate() {
                let s = format!("{:02}. {}", i + 1, p.file_name().and_then(|n| n.to_str()).unwrap_or("image"));
                draw_text_rgba(rgba, HC_W, HC_H, 42, y, 1, &truncate_line(&s, 72), [225, 236, 248, 255], false, true, false);
                y += 22;
            }
        }

        fill_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, 1, [145, 96, 52, 255], false);
        self.push_btn(rgba, 758, 152, 938, 190, "ADD IMAGES", [250, 175, 105, 255], false, HyperConvAction::AddImageFiles);
        self.push_btn(rgba, 948, 152, 1118, 190, "CLEAR QUEUE", [190, 95, 95, 255], false, HyperConvAction::ClearImageQueue);

        let sr_lbl = format!("SR: {}", self.image_cfg.sr_mode.hc_img_sr_label());
        self.push_btn(rgba, 758, 204, 1118, 240, &sr_lbl, [95, 225, 255, 255], true, HyperConvAction::CycleImgSrMode);
        let sc_lbl = format!("SCALE: {}", self.image_cfg.scale_target.hc_img_scale_label());
        self.push_btn(rgba, 758, 246, 1118, 282, &sc_lbl, [120, 235, 165, 255], true, HyperConvAction::CycleImgScale);
        let hdr_lbl = format!("HDR: {}", self.image_cfg.hdr_mode.hc_img_hdr_label());
        self.push_btn(rgba, 758, 288, 1118, 324, &hdr_lbl, [250, 175, 105, 255], true, HyperConvAction::CycleImgHdr);
        let nits_lbl = format!("PEAK LUMINANCE: {} NITS", self.image_cfg.peak_nits);
        self.push_btn(rgba, 758, 330, 1118, 366, &nits_lbl, [235, 195, 95, 255], false, HyperConvAction::CycleImgNits);
        let deb_lbl = format!("JPEG DEBLOCK + CAS: {}", if self.image_cfg.deblock_jpeg { "ON" } else { "OFF" });
        self.push_btn(rgba, 758, 372, 1118, 408, &deb_lbl, [95, 200, 245, 255], self.image_cfg.deblock_jpeg, HyperConvAction::ToggleImgDeblock);

        draw_text_rgba(rgba, HC_W, HC_H, 760, 428, 1, "EXACT ASPECT-RATIO LOCK (UP/DOWN TO 24 MP)", [165, 185, 210, 255], true, true, false);
        draw_text_rgba(rgba, HC_W, HC_H, 760, 448, 1, "W3C PNG 3RD ED: CICP + MDCV + CLLI 16-BIT", [165, 185, 210, 255], true, true, false);

        self.push_btn(
            rgba, 758, 484, 1118, 538,
            if self.busy { "CONVERTING HDR PNG..." } else { "CONVERT TO 16-BIT HDR PNG" },
            [250, 175, 105, 255], !self.busy, HyperConvAction::StartImageConvert,
        );
    }

    fn hc_dir_render_tab(&mut self, rgba: &mut [u8]) {
        fill_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 24, 130, 720, 560, 1, [145, 92, 188, 255], false);
        draw_text_rgba(
            rgba, HC_W, HC_H, 38, 144, 1,
            "AI VIDEO DIRECTOR — ONE PROMPT TO 2-MIN 4K60 FILM (FASTWAN2.2 + PIPER + WAV2LIP)",
            [215, 150, 255, 255], true, true, false,
        );
        let src_lbl = self
            .director_script_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("(default prompt — drop a .txt script or click LOAD SCRIPT)");
        let chars_n = self.director_prompt_text.chars().count();
        draw_text_rgba(
            rgba, HC_W, HC_H, 42, 174, 1,
            &truncate_line(&format!("SCRIPT: {} ({} / 16384 chars)", src_lbl, chars_n), 82),
            [115, 225, 255, 255], true, true, false,
        );
        draw_text_rgba(
            rgba, HC_W, HC_H, 42, 198, 1,
            "TAGS: [STYLE: ...] [CHAR_A: ...] [NARRATOR: \"...\"] [CHAR_A SPEAKS: \"...\"] [CUT]",
            [160, 180, 208, 255], false, true, false,
        );
        let mut y = 232;
        for chunk in self.director_prompt_text.lines().take(10) {
            let line = chunk.trim();
            if line.is_empty() {
                continue;
            }
            draw_text_rgba(
                rgba, HC_W, HC_H, 42, y, 1,
                &truncate_line(line, 82),
                [225, 236, 248, 255], false, true, false,
            );
            y += 22;
        }
        let ref_lbl = self
            .director_cfg
            .hero_ref_image
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("none");
        let fps_tag = if self.director_cfg.fps_mode == VideoFpsMode::Cinema24Shutter { "24" } else { "60" };
        let turbo_on = self.director_cfg.enable_turbo_diffusion && self.director_cfg.enable_pareto_scheduler;
        draw_text_rgba(
            rgba, HC_W, HC_H, 42, 464, 1,
            &truncate_line(&format!("REF: {} | LOOK: {} | PHYS: {} | {}P | TURBO: {}", ref_lbl, self.director_cfg.look_preset.hv_phys_look_label(), self.director_cfg.physics_mode.hv_phys_mode_label(), fps_tag, if turbo_on { "ON" } else { "OFF" }), 84),
            [175, 225, 255, 255], true, true, false,
        );
        let out_p = self.resolved_director_output_path();
        let out_name = out_p.file_name().and_then(|n| n.to_str()).unwrap_or("ai_director.mp4");
        let out_tag = if self.director_output_path.is_some() { "CUSTOM" } else { "AUTO" };
        draw_text_rgba(
            rgba, HC_W, HC_H, 42, 490, 1,
            &truncate_line(&format!("OUTPUT ({}): {}  |  SEED: {}", out_tag, out_name, self.director_cfg.base_seed), 82),
            [250, 215, 115, 255], true, true, false,
        );
        draw_text_rgba(
            rgba, HC_W, HC_H, 42, 520, 1,
            "FIXED MEMORY: BALTRIT64 L1 INDEX + PZR1 RANS VAULT + <=256 TOK/BEAT + HYPERSAT 6GB",
            [120, 235, 165, 255], true, true, false,
        );

        fill_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 740, 130, 1136, 560, 1, [145, 92, 188, 255], false);
        self.push_btn(rgba, 758, 138, 934, 166, "LOAD SCRIPT (.TXT)", [210, 130, 255, 255], false, HyperConvAction::PickDirectorScript);
        self.push_btn(rgba, 942, 138, 1118, 166, "NEW SAMPLE SCRIPT", [105, 195, 245, 255], false, HyperConvAction::CreateSampleDirectorScript);
        self.push_btn(rgba, 758, 171, 934, 199, "SET OUTPUT (.MP4)", [235, 195, 95, 255], self.director_output_path.is_some(), HyperConvAction::PickDirectorOutput);
        self.push_btn(rgba, 942, 171, 1118, 199, "CLEAR CACHE / FRESH", [235, 105, 105, 255], false, HyperConvAction::ClearDirectorCache);
        self.push_btn(rgba, 758, 204, 934, 232, "SET REF IMAGE", [110, 215, 255, 255], self.director_cfg.hero_ref_image.is_some(), HyperConvAction::PickDirectorRefImage);
        let q_lbl = if self.director_cfg.cinema_q6k { "QUAL: CINEMA Q6K" } else { "QUAL: FAST Q4K" };
        self.push_btn(rgba, 942, 204, 1118, 232, q_lbl, [245, 195, 105, 255], self.director_cfg.cinema_q6k, HyperConvAction::ToggleDirectorQuality);

        let d_res_tag = self.director_cfg.resolution.short_tag();
        let dur_lbl = format!("DUR: {:.0}S ({}B)", self.director_cfg.target_duration_s, ((self.director_cfg.target_duration_s / 5.0).ceil() as usize).max(1));
        self.push_btn(rgba, 758, 237, 934, 265, &dur_lbl, [120, 235, 165, 255], true, HyperConvAction::CycleDirectorDuration);
        let out_res_lbl = format!("OUT: {}{}", d_res_tag, fps_tag);
        self.push_btn(rgba, 942, 237, 1118, 265, &out_res_lbl, [95, 200, 255, 255], self.director_cfg.resolution == VideoResolutionMode::Res1080p, HyperConvAction::ToggleDirectorResolution);
        let cont_lbl = format!("SCENE: {}", self.director_cfg.continuity_mode.hv_dir_continuity_label());
        self.push_btn(rgba, 758, 270, 934, 298, &cont_lbl, [120, 235, 165, 255], self.director_cfg.continuity_mode != ContinuityMode::FastCuts, HyperConvAction::CycleDirectorContinuity);
        let trans_lbl = format!("CUT: {}", self.director_cfg.transition_mode.hv_pipe_transition_label());
        self.push_btn(rgba, 942, 270, 1118, 298, &trans_lbl, [235, 195, 95, 255], self.director_cfg.transition_mode != SceneTransitionMode::CleanCut, HyperConvAction::CycleDirectorTransition);
        let look_lbl = format!("LOOK: {}", self.director_cfg.look_preset.hv_phys_look_label());
        self.push_btn(rgba, 758, 303, 934, 331, &look_lbl, [215, 150, 255, 255], self.director_cfg.look_preset != CinemaLookPreset::Natural, HyperConvAction::CycleDirectorLook);
        let phys_lbl = format!("PHYS: {}", self.director_cfg.physics_mode.hv_phys_mode_label());
        self.push_btn(rgba, 942, 303, 1118, 331, &phys_lbl, [110, 235, 165, 255], self.director_cfg.physics_mode != PhysicsMode::Off, HyperConvAction::CycleDirectorPhysics);
        let col_lbl = format!("COL: {}", self.director_cfg.hdr_mode.hc_vid_cli_tag().to_ascii_uppercase());
        self.push_btn(rgba, 758, 336, 934, 364, &col_lbl, if self.director_cfg.hdr_mode.hc_vid_is_hdr() { [120, 235, 165, 255] } else { [95, 195, 255, 255] }, true, HyperConvAction::CycleDirectorColor);
        let cad_lbl = if self.director_cfg.fps_mode == VideoFpsMode::Cinema24Shutter { "FPS: 24P CINEMA" } else { "FPS: 60P SMOOTH" };
        self.push_btn(rgba, 942, 336, 1118, 364, cad_lbl, [245, 195, 105, 255], self.director_cfg.fps_mode == VideoFpsMode::Cinema24Shutter, HyperConvAction::ToggleDirectorCadence);
        let ls_lbl = format!("LIP-SYNC: {}", if self.director_cfg.enable_lipsync { "ON" } else { "OFF" });
        self.push_btn(rgba, 758, 369, 934, 397, &ls_lbl, [250, 175, 105, 255], self.director_cfg.enable_lipsync, HyperConvAction::ToggleDirectorLipSync);
        let gfp_lbl = format!("GFPGAN ALL: {}", if self.director_cfg.enable_gfpgan { "ON" } else { "OFF" });
        self.push_btn(rgba, 942, 369, 1118, 397, &gfp_lbl, [250, 175, 105, 255], self.director_cfg.enable_gfpgan, HyperConvAction::ToggleDirectorGfpgan);
        let res_lbl = format!("RES: {}", self.director_cfg.native_res.hv_rt_res_label());
        self.push_btn(rgba, 758, 402, 934, 430, &res_lbl, [175, 155, 245, 255], self.director_cfg.native_res != NativeDiffusionRes::Std640x384, HyperConvAction::CycleDirectorNativeRes);
        let dr_lbl = if self.director_cfg.draft_tae_mode { "DRAFT (TAE)" } else { "FULL VAE" };
        self.push_btn(rgba, 942, 402, 1118, 430, dr_lbl, [120, 235, 165, 255], self.director_cfg.draft_tae_mode, HyperConvAction::ToggleDirectorDraft);
        let kit_on = self.director_cfg.enable_auto_score && self.director_cfg.enable_subtitles && self.director_cfg.enable_ofa_60fps;
        let kit_lbl = format!("CINEMA KIT: {}", if kit_on { "ON" } else { "OFF" });
        self.push_btn(rgba, 758, 435, 934, 463, &kit_lbl, [95, 200, 255, 255], kit_on, HyperConvAction::ToggleDirectorCinemaKit);
        let pol_lbl = format!("5B POLISH: {}", if self.director_cfg.hires_polish { "ON" } else { "OFF" });
        self.push_btn(rgba, 942, 435, 1118, 463, &pol_lbl, [215, 150, 255, 255], self.director_cfg.hires_polish, HyperConvAction::ToggleDirectorHiresPolish);

        self.push_btn(
            rgba, 758, 468, 934, 498,
            if self.busy { "SYNTHESIZING..." } else { "PREVIEW SPEECH" },
            [80, 210, 255, 255], !self.busy, HyperConvAction::PreviewDirectorSpeech,
        );
        let trb_lbl = if turbo_on { "TURBO+PARETO: ON" } else { "TURBO+PARETO: OFF" };
        self.push_btn(rgba, 942, 468, 1118, 498, trb_lbl, [120, 235, 165, 255], turbo_on, HyperConvAction::ToggleDirectorTurbo);
        let gen_cta = if self.busy {
            "GENERATING AI FILM...".to_string()
        } else {
            format!("GENERATE AI {}{} VIDEO", d_res_tag, fps_tag)
        };
        self.push_btn(
            rgba, 758, 504, 1118, 552,
            &gen_cta,
            [210, 130, 255, 255], !self.busy, HyperConvAction::StartDirectorRender,
        );
    }

    fn render_inspector_tab(&mut self, rgba: &mut [u8]) {
        fill_rect_rgba(rgba, HC_W, HC_H, 24, 130, 1136, 560, [16, 22, 34, 255], false);
        stroke_rect_rgba(rgba, HC_W, HC_H, 24, 130, 1136, 560, 1, [160, 130, 62, 255], false);
        self.push_btn(rgba, 44, 150, 270, 190, "INSPECT FILE (FFPROBE)", [235, 195, 95, 255], false, HyperConvAction::InspectFile);
        self.push_btn(rgba, 286, 150, 520, 190, "RUN FULL SELF-TEST", [110, 235, 165, 255], false, HyperConvAction::RunSelfTest);

        if let Some(ref rep) = self.last_verify {
            let head_col = if rep.all_passed { [95, 235, 155, 255] } else { [245, 185, 90, 255] };
            draw_text_rgba(rgba, HC_W, HC_H, 44, 214, 1, &truncate_line(&rep.summary, 110), head_col, true, true, false);
            let mut y = 248;
            for c in &rep.checks {
                let tag = if c.passed { "[PASS]" } else { "[FAIL]" };
                let col = if c.passed { [95, 235, 155, 255] } else { [245, 105, 105, 255] };
                draw_text_rgba(rgba, HC_W, HC_H, 48, y, 1, tag, col, true, true, false);
                draw_text_rgba(rgba, HC_W, HC_H, 110, y, 1, &c.label, [225, 236, 248, 255], true, true, false);
                draw_text_rgba(rgba, HC_W, HC_H, 360, y, 1, &truncate_line(&c.detail, 80), [160, 185, 215, 255], false, true, false);
                y += 30;
            }
        } else {
            draw_text_rgba(
                rgba,
                HC_W,
                HC_H,
                44,
                230,
                1,
                "Click INSPECT FILE to audit any .flac or .mp4, or RUN FULL SELF-TEST to verify both pipelines.",
                [150, 172, 198, 255],
                false,
                true,
                false,
            );
        }
    }
}

fn truncate_line(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_conv_audio::{AudioAirMode, Mp4AudioProfile};
    use crate::hyper_conv_video::{VideoEncoderMode, VideoFpsMode, VideoHdrMode};

    #[test]
    fn gui_renders_all_tabs_and_default_audio_profile() {
        let mut st = HyperConvGuiState::default();
        assert_eq!(st.video_cfg.audio_profile, Mp4AudioProfile::Flac2496PlusEac3Compat);
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::DolbyVision81Hdr10);
        assert_eq!(st.video_cfg.fps_mode, VideoFpsMode::Smooth60AdaOfa);
        assert_eq!(st.video_cfg.encoder_mode, VideoEncoderMode::AdaNvencHevc10);
        assert_eq!(st.audio_cfg.air_mode, AudioAirMode::NaturalAir);

        let mut buf = vec![0u8; HC_W * HC_H * 4];
        st.draw_hc_canvas_rgba(&mut buf);
        assert_eq!(st.route_hc_click(100, 90), HyperConvAction::SelectTab(HyperConvTab::Audio2496));

        // Cycle through all 5 video color formats (DoVi + YouTube HDR10 + Samsung HDR10 + Standard SDR 10-bit & 8-bit)
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleHdrMode));
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::YouTubeHdr10);
        st.draw_hc_canvas_rgba(&mut buf);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleHdrMode));
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::SamsungHdr10);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleHdrMode));
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::SdrRec709HighQ);
        st.draw_hc_canvas_rgba(&mut buf);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleHdrMode));
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::StandardSdr8Bit);
        st.draw_hc_canvas_rgba(&mut buf);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleHdrMode));
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::DolbyVision81Hdr10);

        assert_eq!(st.route_hc_click(900, 234), HyperConvAction::ApplyYouTube4k60HdrPreset);
        assert!(st.apply_ui_only_action(&HyperConvAction::ApplyYouTube4k60HdrPreset));
        assert_eq!(st.video_cfg.hdr_mode, VideoHdrMode::YouTubeHdr10);
        assert_eq!(st.video_cfg.audio_profile, Mp4AudioProfile::Aac48k384YouTube);
        assert_eq!(st.video_cfg.resolution, VideoResolutionMode::Res4K);
        assert_eq!(st.video_cfg.cq, 15);
        assert!(st.video_cfg.stream_ada_ofa && !st.video_cfg.force_ada_ofa);
        st.draw_hc_canvas_rgba(&mut buf);
        assert_eq!(st.route_hc_click(1020, 312), HyperConvAction::CycleSrMode);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleSrMode));
        assert_eq!(st.video_cfg.sr_mode, crate::hyper_conv_video::VideoSrMode::CascadedUltra);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleSrMode));
        assert_eq!(st.video_cfg.sr_mode, crate::hyper_conv_video::VideoSrMode::RtxVsrGpu);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleSrMode));
        assert_eq!(st.video_cfg.sr_mode, crate::hyper_conv_video::VideoSrMode::RealEsrganGpu);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleSrMode));
        assert_eq!(st.video_cfg.sr_mode, crate::hyper_conv_video::VideoSrMode::AnalyticCuda);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleSrMode));
        assert_eq!(st.video_cfg.sr_mode, crate::hyper_conv_video::VideoSrMode::AutoSmart);
        assert_eq!(st.route_hc_click(1020, 350), HyperConvAction::CycleFpsMode);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleFpsMode));
        assert_eq!(st.video_cfg.fps_mode, VideoFpsMode::PuristNativeFps);
        assert!(st.apply_ui_only_action(&HyperConvAction::ApplyYouTube4k60HdrPreset));
        assert_eq!(st.video_cfg.fps_mode, VideoFpsMode::PuristNativeFps, "YouTube preset must keep Native FPS once selected");
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleFpsMode));
        assert_eq!(st.video_cfg.fps_mode, VideoFpsMode::Cinema24Shutter);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleFpsMode));
        assert_eq!(st.video_cfg.fps_mode, VideoFpsMode::Cinema60Blend);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleFpsMode));
        assert_eq!(st.video_cfg.fps_mode, VideoFpsMode::Smooth60AdaOfa);

        assert_eq!(st.route_hc_click(1020, 388), HyperConvAction::CycleOfaMode);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleOfaMode));
        assert!(st.video_cfg.stream_ada_ofa && st.video_cfg.force_ada_ofa);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleOfaMode));
        assert!(!st.video_cfg.stream_ada_ofa && !st.video_cfg.force_ada_ofa);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleOfaMode));
        assert!(st.video_cfg.stream_ada_ofa && !st.video_cfg.force_ada_ofa);

        st.tab = HyperConvTab::Audio2496;
        st.draw_hc_canvas_rgba(&mut buf);
        st.tab = HyperConvTab::ImageHdrPng;
        st.draw_hc_canvas_rgba(&mut buf);
        st.tab = HyperConvTab::AiDirector;
        assert!(st.resolved_director_output_path().to_string_lossy().contains("1080p60"));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleVideoResolution));
        assert_eq!(st.video_cfg.resolution, VideoResolutionMode::Res1080p);
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleVideoResolution));
        assert_eq!(st.video_cfg.resolution, VideoResolutionMode::Res4K);
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorResolution));
        assert!(st.resolved_director_output_path().to_string_lossy().contains("4k60"));
        let custom = PathBuf::from("C:\\Videos\\my_custom_film.mp4");
        st.director_output_path = Some(custom.clone());
        assert_eq!(st.resolved_director_output_path(), custom);
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorHiresPolish));
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorContinuity));
        assert_eq!(st.director_cfg.continuity_mode, ContinuityMode::OneTake);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorTransition));
        assert_eq!(st.director_cfg.transition_mode, SceneTransitionMode::CleanCut);
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorQuality));
        assert!(st.director_cfg.cinema_q6k);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorLook));
        assert_eq!(st.director_cfg.look_preset, CinemaLookPreset::PhotorealRaw);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorPhysics));
        assert_eq!(st.director_cfg.physics_mode, PhysicsMode::Sim3dProxy);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorNativeRes));
        assert_eq!(st.director_cfg.native_res, NativeDiffusionRes::Balanced768x448);
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorDuration));
        assert!(st.apply_ui_only_action(&HyperConvAction::CycleDirectorColor));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorLipSync));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorHighRes));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorDraft));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorGfpgan));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorCinemaKit));
        st.draw_hc_canvas_rgba(&mut buf);
        assert_eq!(st.route_hc_click(820, 185), HyperConvAction::PickDirectorOutput);
        assert_eq!(st.route_hc_click(1000, 185), HyperConvAction::ClearDirectorCache);
        assert_eq!(st.route_hc_click(820, 218), HyperConvAction::PickDirectorRefImage);
        assert_eq!(st.route_hc_click(1000, 218), HyperConvAction::ToggleDirectorQuality);
        assert_eq!(st.route_hc_click(820, 284), HyperConvAction::CycleDirectorContinuity);
        assert_eq!(st.route_hc_click(1000, 284), HyperConvAction::CycleDirectorTransition);
        assert_eq!(st.route_hc_click(820, 317), HyperConvAction::CycleDirectorLook);
        assert_eq!(st.route_hc_click(1000, 317), HyperConvAction::CycleDirectorPhysics);
        assert_eq!(st.route_hc_click(1000, 350), HyperConvAction::ToggleDirectorCadence);
        assert_eq!(st.route_hc_click(1000, 483), HyperConvAction::ToggleDirectorTurbo);
        st.director_output_path = None;
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorCadence));
        assert_eq!(st.director_cfg.fps_mode, VideoFpsMode::Cinema24Shutter);
        assert!(st.resolved_director_output_path().to_string_lossy().contains("24_"));
        assert!(st.apply_ui_only_action(&HyperConvAction::ToggleDirectorTurbo));
        assert!(!st.director_cfg.enable_turbo_diffusion && !st.director_cfg.enable_pareto_scheduler);
        st.tab = HyperConvTab::Inspector;
        st.draw_hc_canvas_rgba(&mut buf);
    }
}

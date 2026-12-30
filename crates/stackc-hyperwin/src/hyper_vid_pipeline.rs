//! Hyper Video Pipeline — Stage 5: Unified End-to-End AI Video Director Orchestrator.
//!
//! Chains Stages 1–4 straight into `hyper_conv_video.rs` for 4K 60 FPS HEVC mastering
//! (Dolby Vision 8.1, Samsung HDR10, or Standard Rec.709 SDR 10-bit/8-bit) with
//! frame-locked 24-bit/96 kHz FLAC + E-AC-3 TV-Compat audio.
//!
//! Compact leaf module (`fan_out = 6` -> `crate::hyper_conv_audio`, `crate::hyper_conv_video`,
//! `crate::hyper_vid_director`, `crate::hyper_vid_engine`, `crate::hyper_vid_runtime`,
//! `crate::hyper_vid_speech`, `cycles = 0`, zero external crates, zero `.unwrap()`/`.expect()`
//! outside `#[cfg(test)]`).

use std::fs;
use std::path::{Path, PathBuf};

use crate::hyper_conv_audio::{AudioAirMode, AudioConvertConfig, Mp4AudioProfile};
use crate::hyper_conv_dovi::{inject_mp4_dvcc_box, inject_mp4_hdr10_boxes};
use crate::hyper_conv_media::discover_media_tools;
use crate::hyper_conv_video::{
    convert_videos_to_4k60_mp4, VideoConvertConfig, VideoConvertReport, VideoEncoderMode,
    VideoFpsMode, VideoHdrMode, VideoJobMode, VideoResolutionMode,
};
pub use crate::hyper_vid_director::ContinuityMode;
use crate::hyper_vid_director::{
    hv_dir_expand_prompt_with_local_llm, hv_dir_export_storyboard_json, hv_dir_plan_storyboard,
    DirectorConfig, DirectorStoryboard, FixedVideoRagVault,
};
use crate::hyper_vid_engine::{hv_eng_render_storyboard_clips, VideoEngineConfig};
pub use crate::hyper_vid_physics::{CinemaLookPreset, PhysicsMode};
pub use crate::hyper_vid_runtime::NativeDiffusionRes;
use crate::hyper_vid_runtime::hv_rt_discover_runtime;
use crate::hyper_vid_speech::{
    hv_sp_build_master_speech_timeline, SpeechMasterConfig, SpeechMasterReport,
};
use crate::hyper_vid_turbo::{
    hv_trb_apply_scene_transition_pair, hv_trb_mux_soft_subtitles,
    hv_trb_render_auto_score_wav, hv_trb_write_srt,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SceneTransitionMode {
    #[default]
    CinemaDissolve,
    CleanCut,
    DipToBlack,
}

impl SceneTransitionMode {
    pub fn hv_pipe_transition_next(self) -> Self {
        match self {
            Self::CinemaDissolve => Self::CleanCut,
            Self::CleanCut => Self::DipToBlack,
            Self::DipToBlack => Self::CinemaDissolve,
        }
    }

    pub fn hv_pipe_transition_label(self) -> &'static str {
        match self {
            Self::CinemaDissolve => "DISSOLVE",
            Self::CleanCut => "CLEAN CUT",
            Self::DipToBlack => "DIP BLACK",
        }
    }

    pub fn hv_pipe_transition_cli_tag(self) -> &'static str {
        match self {
            Self::CinemaDissolve => "dissolve",
            Self::CleanCut => "cut",
            Self::DipToBlack => "dip",
        }
    }

    pub fn hv_pipe_transition_from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "cut" | "clean" | "hard" => Self::CleanCut,
            "dip" | "black" | "fade" => Self::DipToBlack,
            _ => Self::CinemaDissolve,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DirectorPipelineConfig {
    pub target_duration_s: f32,
    pub want_high_res: bool,
    pub native_res: NativeDiffusionRes,
    pub cinema_q6k: bool,
    pub hires_polish: bool,
    pub draft_tae_mode: bool,
    pub use_dgl_batch: bool,
    pub enable_lipsync: bool,
    pub enable_gfpgan: bool,
    pub enable_ofa_60fps: bool,
    pub enable_auto_score: bool,
    pub enable_subtitles: bool,
    pub use_local_llm_writer: bool,
    pub enable_color_lock: bool,
    pub enable_turbo_diffusion: bool,
    pub enable_pareto_scheduler: bool,
    pub resume_existing: bool,
    pub resolution: VideoResolutionMode,
    pub continuity_mode: ContinuityMode,
    pub transition_mode: SceneTransitionMode,
    pub look_preset: CinemaLookPreset,
    pub physics_mode: PhysicsMode,
    pub hero_ref_image: Option<PathBuf>,
    pub hdr_mode: VideoHdrMode,
    pub fps_mode: VideoFpsMode,
    pub audio_profile: Mp4AudioProfile,
    pub bg_bed_wav: Option<PathBuf>,
    pub base_seed: i64,
}

impl Default for DirectorPipelineConfig {
    fn default() -> Self {
        Self {
            target_duration_s: 120.0,
            want_high_res: false,
            native_res: NativeDiffusionRes::Std640x384,
            cinema_q6k: false,
            hires_polish: false,
            draft_tae_mode: false,
            use_dgl_batch: true,
            enable_lipsync: true,
            enable_gfpgan: true,
            enable_ofa_60fps: true,
            enable_auto_score: true,
            enable_subtitles: true,
            use_local_llm_writer: false,
            enable_color_lock: true,
            enable_turbo_diffusion: true,
            enable_pareto_scheduler: true,
            resume_existing: true,
            resolution: VideoResolutionMode::Res1080p,
            continuity_mode: ContinuityMode::FilmShort,
            transition_mode: SceneTransitionMode::CinemaDissolve,
            look_preset: CinemaLookPreset::Film35mm,
            physics_mode: PhysicsMode::VerifySlg,
            hero_ref_image: None,
            hdr_mode: VideoHdrMode::DolbyVision81Hdr10,
            fps_mode: VideoFpsMode::Smooth60AdaOfa,
            audio_profile: Mp4AudioProfile::Flac2496PlusEac3Compat,
            bg_bed_wav: None,
            base_seed: 1024,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DirectorPipelineReport {
    pub output_mp4: PathBuf,
    pub storyboard_json: PathBuf,
    pub speech_timeline_json: PathBuf,
    pub master_flac_2496: PathBuf,
    pub total_beats: usize,
    pub speaking_beats: usize,
    pub lipsynced_beats: usize,
    pub total_duration_s: f32,
    pub vault_l1_kb: f64,
    pub vault_compression_ratio: f64,
    pub video_report: VideoConvertReport,
    pub summary: String,
}

pub fn hv_pipe_runtime_ready() -> bool {
    hv_rt_discover_runtime()
        .map(|p| p.hv_rt_is_ready())
        .unwrap_or(false)
}

pub fn hv_pipe_write_sample_script(path: &Path) -> Result<(), String> {
    let sample = "\
[STYLE: cinematic sci-fi noir, 35mm anamorphic lens, rainy neon reflections, moody volumetric lighting]
[CHAR_A: detective in dark weathered trenchcoat with warm amber collar light]
[CHAR_B: female scientist in silver technical jacket holding a glowing glass tablet]
[LOC_STREET: rain-drenched Tokyo street at night beneath elevated glass rail]

[CUT] Wide establishing view of LOC_STREET, rain falling through cyan and magenta signage, slow forward dolly.
[NARRATOR: \"Midnight settled over the neon district as every local engine came online at once.\"]

[CUT] Medium close-up of CHAR_A turning toward the camera under a glowing awning in LOC_STREET.
[CHAR_A SPEAKS: \"We have two minutes to prove local cinema runs cleanly on this R T X forty fifty laptop.\"]

[CUT] Medium close-up of CHAR_B smiling calmly while checking her tablet beside wet glass reflections.
[CHAR_B SPEAKS: \"Confirmed. Speech, lip sync, and four K sixty mastering are locked and ready to roll.\"]

[CUT] Sweeping aerial crane pull-back above LOC_STREET as golden sunrise breaks across the wet skyline.
[NARRATOR: \"From one prompt to a complete mastered film, rendered privately on your own hardware.\"]
";
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(path, sample).map_err(|e| format!("write sample script failed: {}", e))
}

fn hv_pipe_vault_path(work_dir: &Path) -> PathBuf {
    work_dir.join("rag_vault.hvdr")
}

pub fn hv_pipe_load_or_new_vault(work_dir: &Path) -> FixedVideoRagVault {
    let vp = hv_pipe_vault_path(work_dir);
    if vp.is_file() {
        FixedVideoRagVault::hv_dir_load_vault_pzr1(&vp).unwrap_or_default()
    } else {
        FixedVideoRagVault::default()
    }
}

/// Computes a deterministic 64-bit FNV-1a fingerprint over prompt & generation settings
/// so stale intermediate clips are automatically invalidated when anything changes.
pub fn hv_pipe_run_fingerprint(raw_prompt: &str, cfg: &DirectorPipelineConfig) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(raw_prompt.trim().as_bytes());
    mix(&cfg.target_duration_s.to_bits().to_le_bytes());
    mix(&[
        u8::from(cfg.want_high_res),
        u8::from(cfg.hires_polish),
        u8::from(cfg.draft_tae_mode),
        u8::from(cfg.use_local_llm_writer),
        u8::from(cfg.enable_lipsync),
        u8::from(cfg.enable_gfpgan),
        u8::from(cfg.enable_color_lock),
        cfg.continuity_mode as u8,
        cfg.transition_mode as u8,
        cfg.native_res as u8,
        u8::from(cfg.cinema_q6k),
        cfg.look_preset as u8,
        cfg.physics_mode as u8,
        cfg.fps_mode as u8,
        u8::from(cfg.enable_turbo_diffusion),
        u8::from(cfg.enable_pareto_scheduler),
    ]);
    if let Some(ref hr) = cfg.hero_ref_image {
        mix(hr.to_string_lossy().as_bytes());
    }
    mix(&cfg.base_seed.to_le_bytes());
    format!("{:016x}", h)
}

fn remove_dir_counted(dir: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let (sf, sb) = remove_dir_counted(&p);
                files += sf;
                bytes += sb;
            } else {
                let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                if fs::remove_file(&p).is_ok() {
                    files += 1;
                    bytes += sz;
                }
            }
        }
    }
    let _ = fs::remove_dir(dir);
    (files, bytes)
}

/// Safely removes AI Director intermediate cache files inside `work_dir` and any legacy
/// global `rag_vault.hvdr` while strictly preserving all user `.mp4` output files.
pub fn hv_pipe_clear_director_cache(work_dir: &Path) -> Result<(usize, u64), String> {
    let mut total_files = 0usize;
    let mut total_bytes = 0u64;

    if work_dir.is_dir() {
        for sub in ["clips", "anchors", "ofa60", "speech", "transitions", "proxies"] {
            let sp = work_dir.join(sub);
            if sp.is_dir() {
                let (f, b) = remove_dir_counted(&sp);
                total_files += f;
                total_bytes += b;
            }
        }
        for name in [
            "storyboard.json",
            "speech_timeline.json",
            "master_speech_2496.flac",
            "auto_score_48k.wav",
            "timeline_mix_48k.wav",
            "subtitles.srt",
            "batch_fastwan.dgl",
            "director_with_subs.mp4",
            "rag_vault.hvdr",
            "run_fingerprint.txt",
        ] {
            let fp = work_dir.join(name);
            if fp.is_file() {
                let sz = fs::metadata(&fp).map(|m| m.len()).unwrap_or(0);
                if fs::remove_file(&fp).is_ok() {
                    total_files += 1;
                    total_bytes += sz;
                }
            }
        }
    }

    if let Ok(paths) = hv_rt_discover_runtime() {
        let legacy_vault = paths.root_dir.join("rag_vault.hvdr");
        if legacy_vault.is_file() {
            let sz = fs::metadata(&legacy_vault).map(|m| m.len()).unwrap_or(0);
            if fs::remove_file(&legacy_vault).is_ok() {
                total_files += 1;
                total_bytes += sz;
            }
        }
    }

    Ok((total_files, total_bytes))
}

/// Runs Stages 2 & 3 (fast, CPU-only, 0 MB GPU VRAM): compiles the 10k-char storyboard using
/// a clean per-project fixed-memory `BalTrit64` + `PZR1` RAG vault, synthesizes all dialogue via `piper.exe`,
/// locks beat durations to exact speech length, writes `16 kHz` lip-sync clips, and masters
/// the complete soundtrack to **24-bit / 96 kHz `.flac`**.
pub fn hv_pipe_plan_and_preview_speech(
    raw_prompt: &str,
    work_dir: &Path,
    cfg: &DirectorPipelineConfig,
) -> Result<(DirectorStoryboard, SpeechMasterReport, PathBuf), String> {
    let paths = hv_rt_discover_runtime()?;
    fs::create_dir_all(work_dir).map_err(|e| format!("mkdir work_dir failed: {}", e))?;
    let mut vault = FixedVideoRagVault::default();

    let prompt_for_plan = if cfg.use_local_llm_writer && !raw_prompt.contains('[') {
        hv_dir_expand_prompt_with_local_llm(raw_prompt, cfg.target_duration_s)
            .unwrap_or_else(|| raw_prompt.to_string())
    } else {
        raw_prompt.to_string()
    };

    let dcfg = DirectorConfig {
        target_duration_s: cfg.target_duration_s.clamp(5.0, 300.0),
        default_beat_s: 5.0,
        fps: 16,
        base_seed: cfg.base_seed,
        continuity_mode: cfg.continuity_mode,
        look_cue: cfg.look_preset.hv_phys_look_prompt_cue().to_string(),
        physics_grounding: cfg.physics_mode != PhysicsMode::Off,
        ..Default::default()
    };
    let mut sb = hv_dir_plan_storyboard(&prompt_for_plan, &dcfg, &mut vault)?;

    let bg_bed_wav = if cfg.bg_bed_wav.is_some() {
        cfg.bg_bed_wav.clone()
    } else if cfg.enable_auto_score {
        let score_wav = work_dir.join("auto_score_48k.wav");
        if hv_trb_render_auto_score_wav(&sb.global_bible, sb.total_duration_s.max(5.0), &score_wav).is_ok() {
            Some(score_wav)
        } else {
            None
        }
    } else {
        None
    };

    let out_flac = work_dir.join("master_speech_2496.flac");
    let scfg = SpeechMasterConfig {
        bg_bed_wav,
        enable_jcut_bridges: cfg.continuity_mode != ContinuityMode::FastCuts,
        audio_cfg: AudioConvertConfig {
            air_mode: AudioAirMode::NaturalAir,
            flac_level: 5,
            target_rate_hz: 96_000,
            preserve_metadata: false,
        },
        ..Default::default()
    };
    let sp_rep = hv_sp_build_master_speech_timeline(&paths, &mut sb, work_dir, &out_flac, &scfg)?;

    if cfg.enable_subtitles && !sp_rep.tracks.is_empty() {
        let srt_entries: Vec<(f32, f32, String)> = sp_rep
            .tracks
            .iter()
            .map(|t| (t.start_s, t.start_s + t.speech_dur_s, t.spoken_text.clone()))
            .collect();
        let _ = hv_trb_write_srt(&srt_entries, &work_dir.join("subtitles.srt"));
    }

    let sb_json = work_dir.join("storyboard.json");
    hv_dir_export_storyboard_json(&sb, &sb_json)?;
    let _ = vault.hv_dir_save_vault_pzr1(&hv_pipe_vault_path(work_dir));
    Ok((sb, sp_rep, sb_json))
}

/// Executes the full 5-stage AI Video Director pipeline from a single prompt (up to 10,000+ chars)
/// into a verified 4K 60 FPS HEVC `.mp4` with mastered 24-bit/96 kHz audio.
pub fn hv_pipe_run_full_director(
    raw_prompt: &str,
    out_mp4: &Path,
    work_dir: &Path,
    cfg: &DirectorPipelineConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<DirectorPipelineReport, String> {
    let paths = hv_rt_discover_runtime()?;
    let fp = hv_pipe_run_fingerprint(raw_prompt, cfg);
    let fp_path = work_dir.join("run_fingerprint.txt");
    let prev_fp = fs::read_to_string(&fp_path).unwrap_or_default();
    let effective_resume = cfg.resume_existing && prev_fp.trim() == fp;
    if !effective_resume {
        let _ = hv_pipe_clear_director_cache(work_dir);
        fs::create_dir_all(work_dir).map_err(|e| format!("mkdir work_dir failed: {}", e))?;
        fs::write(&fp_path, &fp).map_err(|e| format!("write run fingerprint failed: {}", e))?;
    }
    if let Some(parent) = out_mp4.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    on_progress(0.03, "Stage 2-3: Planning RAG storyboard & mastering 24/96 speech...");
    let (sb, sp_rep, sb_json) = hv_pipe_plan_and_preview_speech(raw_prompt, work_dir, cfg)?;

    on_progress(0.18, "Stage 4: Rendering FastWan2.2 Q4_K + sage2++ DGL clips + GFPGAN lip-sync...");
    let ecfg = VideoEngineConfig {
        want_high_res: cfg.want_high_res,
        native_res: cfg.native_res,
        cinema_q6k: cfg.cinema_q6k,
        hires_polish: cfg.hires_polish,
        draft_tae: cfg.draft_tae_mode,
        use_dgl_batch: cfg.use_dgl_batch,
        enable_lipsync: cfg.enable_lipsync,
        enable_gfpgan: cfg.enable_gfpgan,
        enable_color_lock: cfg.enable_color_lock,
        enable_quality_retry: true,
        enable_turbo_diffusion: cfg.enable_turbo_diffusion,
        enable_pareto_scheduler: cfg.enable_pareto_scheduler,
        fused_gpu_postprocess: true,
        resume_existing: effective_resume,
        look_preset: cfg.look_preset,
        physics_mode: cfg.physics_mode,
        hero_ref_image: cfg.hero_ref_image.clone(),
    };
    let eng_rep = hv_eng_render_storyboard_clips(
        &paths,
        &sb,
        &sp_rep.tracks,
        work_dir,
        &ecfg,
        &mut |p, msg| on_progress(0.18 + p * 0.58, msg),
    )?;

    // Stage T2 Reordering: Apply native-16fps scene transitions BEFORE 60fps/24fps OFA (~22x fewer pixels!)
    let mut final_clips = eng_rep.beat_clips.clone();
    if cfg.transition_mode != SceneTransitionMode::CleanCut && final_clips.len() > 1 {
        if let Ok(tools) = discover_media_tools() {
            let trans_dir = work_dir.join("transitions");
            let dip = cfg.transition_mode == SceneTransitionMode::DipToBlack;
            on_progress(0.78, &format!("Stage T2/C4: Native-res {} scene transitions...", cfg.transition_mode.hv_pipe_transition_label()));
            for i in 1..final_clips.len().min(sb.beats.len()) {
                if sb.beats[i].hard_scene_cut {
                    let out_prev = trans_dir.join(format!("beat_{:04}_tout.avi", i - 1));
                    let out_cur = trans_dir.join(format!("beat_{:04}_tin.avi", i));
                    if hv_trb_apply_scene_transition_pair(&tools.ffmpeg, &final_clips[i - 1], &final_clips[i], &out_prev, &out_cur, dip, 4).is_ok()
                        && out_prev.is_file() && out_cur.is_file()
                    {
                        final_clips[i - 1] = out_prev;
                        final_clips[i] = out_cur;
                    }
                }
            }
        }
    }

    let fps_tag = if cfg.fps_mode == VideoFpsMode::Cinema24Shutter { "24" } else { "60" };
    on_progress(0.82, &format!("Stage 5: Zero-disk streaming OFA + 3-frame MCTF + {} {} HEVC...", cfg.resolution.short_tag(), fps_tag));
    let vcfg = VideoConvertConfig {
        job_mode: VideoJobMode::MergeMultiInputs,
        resolution: cfg.resolution,
        hdr_mode: cfg.hdr_mode,
        fps_mode: cfg.fps_mode,
        encoder_mode: VideoEncoderMode::AdaNvencHevc10,
        audio_profile: cfg.audio_profile,
        audio_air_mode: AudioAirMode::NaturalAir,
        peak_nits: 1000,
        cq: 18,
        film_finish: cfg.look_preset.hv_phys_gpu_finish_params(),
        beat_color_locks: eng_rep.beat_color_locks.clone(),
        stream_ada_ofa: cfg.enable_ofa_60fps,
        force_ada_ofa: cfg.enable_ofa_60fps,
        sr_mode: crate::hyper_conv_video::VideoSrMode::AnalyticCuda,
        face_restore_mode: crate::hyper_conv_video::VideoFaceRestoreMode::Off,
        presr_mode: crate::hyper_conv_video::VideoPreSrMode::AutoLowRes,
    };
    let video_report = convert_videos_to_4k60_mp4(
        &final_clips,
        Some(&sp_rep.master_flac_2496),
        out_mp4,
        &vcfg,
        &mut |p, msg| on_progress(0.82 + p * 0.16, msg),
    )?;

    // Tier V3: Soft English mov_text subtitles (re-inject dvcC after remux if DoVi 8.1)
    let srt_path = work_dir.join("subtitles.srt");
    if cfg.enable_subtitles && srt_path.is_file() {
        if let Ok(tools) = discover_media_tools() {
            let sub_tmp = work_dir.join("director_with_subs.mp4");
            if hv_trb_mux_soft_subtitles(&tools.ffmpeg, out_mp4, &srt_path, &sub_tmp).is_ok() && sub_tmp.is_file() {
                if fs::rename(&sub_tmp, out_mp4).is_ok() {
                    if cfg.hdr_mode == VideoHdrMode::DolbyVision81Hdr10 {
                        let _ = inject_mp4_dvcc_box(out_mp4, 9);
                    } else if matches!(cfg.hdr_mode, VideoHdrMode::YouTubeHdr10 | VideoHdrMode::SamsungHdr10) {
                        let _ = inject_mp4_hdr10_boxes(
                            out_mp4,
                            vcfg.peak_nits,
                            video_report.max_cll_nits.max(100),
                            video_report.max_fall_nits.max(50),
                        );
                    }
                } else if sub_tmp.is_file() {
                    return Err("failed to finalize subtitled mp4 via rename".to_string());
                }
            }
        }
    }

    let summary = format!(
        "PASS={} | {} beats | {:.1}s | speech={} (lipsync={}) | {} | vault={:.2}KB/{:.2}x",
        video_report.verify.all_passed,
        sb.total_beats,
        sp_rep.total_duration_s,
        sp_rep.speaking_beats,
        eng_rep.lipsynced_beats,
        video_report.verify.summary,
        sb.vault_l1_kb,
        sb.vault_compression_ratio
    );
    on_progress(1.0, &summary);

    Ok(DirectorPipelineReport {
        output_mp4: out_mp4.to_path_buf(),
        storyboard_json: sb_json,
        speech_timeline_json: sp_rep.timeline_json,
        master_flac_2496: sp_rep.master_flac_2496,
        total_beats: sb.total_beats,
        speaking_beats: sp_rep.speaking_beats,
        lipsynced_beats: eng_rep.lipsynced_beats,
        total_duration_s: sp_rep.total_duration_s,
        vault_l1_kb: sb.vault_l1_kb,
        vault_compression_ratio: sb.vault_compression_ratio,
        video_report,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use crate::hyper_conv_media::discover_media_tools;

    #[test]
    fn hv_pipe_preview_and_4k60_master_end_to_end() {
        let work = std::env::temp_dir().join("hv_pipe_stage5_e2e");
        let _ = fs::remove_dir_all(&work);
        let script = "[STYLE: cinematic sci-fi noir]\
                      [CHAR_A: detective in coat]\
                      [NARRATOR: \"Stage five pipeline test is online.\"]\
                      [CHAR_A SPEAKS: \"Audio and video mastering are synchronized.\"]";
        let cfg = DirectorPipelineConfig {
            target_duration_s: 10.0,
            hdr_mode: VideoHdrMode::StandardSdr8Bit,
            ..Default::default()
        };
        let (sb, sp, sb_json) = hv_pipe_plan_and_preview_speech(script, &work, &cfg)
            .expect("preview stages 2-3");
        assert_eq!(sp.speaking_beats, 2);
        assert_eq!(sp.lipsync_wavs_written, 1);
        assert!(sb.max_beat_tokens <= 256);
        assert!(sb_json.is_file());
        assert!(sp.master_flac_2496.is_file());

        // Fast Stage 5 mastering verification with a tiny 16-frame synthetic clip + real 24/96 speech FLAC
        let tools = discover_media_tools().expect("ffmpeg");
        let clip = work.join("mini_clip.avi");
        let st = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=16:duration=1.0", "-frames:v", "16", "-c:v", "mjpeg", "-q:v", "3"])
            .arg(&clip)
            .status()
            .expect("synth mini avi");
        assert!(st.success());

        let out_mp4 = work.join("director_stage5_sdr8_1080p.mp4");
        let vcfg = VideoConvertConfig {
            resolution: VideoResolutionMode::Res1080p,
            hdr_mode: VideoHdrMode::StandardSdr8Bit,
            ..Default::default()
        };
        let rep = convert_videos_to_4k60_mp4(std::slice::from_ref(&clip), Some(&sp.master_flac_2496), &out_mp4, &vcfg, &mut |_, _| {})
            .expect("1080p60 mux");
        assert_eq!((rep.out_w, rep.out_h), (1920, 1080));
        assert!(rep.verify.all_passed, "Stage 5 1080p60 verify failed: {}", rep.verify.summary);

        // Zero-disk streaming OFA + 24fps Cinema (180° shutter) + GPU Film35mm finishing
        let out_24 = work.join("director_stage5_sdr8_1080p24.mp4");
        let vcfg24 = VideoConvertConfig {
            resolution: VideoResolutionMode::Res1080p,
            hdr_mode: VideoHdrMode::StandardSdr8Bit,
            fps_mode: VideoFpsMode::Cinema24Shutter,
            film_finish: CinemaLookPreset::Film35mm.hv_phys_gpu_finish_params(),
            stream_ada_ofa: true,
            ..Default::default()
        };
        let rep24 = convert_videos_to_4k60_mp4(&[clip], Some(&sp.master_flac_2496), &out_24, &vcfg24, &mut |_, _| {})
            .expect("1080p24 stream ofa mux");
        assert_eq!((rep24.out_w, rep24.out_h), (1920, 1080));
        assert!((rep24.out_fps - 24.0).abs() < 0.05);
        assert!(rep24.verify.all_passed, "Stage 5 1080p24 verify failed: {}", rep24.verify.summary);
        assert!(!work.join("ofa60").exists(), "streaming OFA must not write ofa60/ temp files");
        let _ = fs::remove_dir_all(&work);
    }

    #[test]
    fn hv_pipe_fingerprint_changes_and_clear_cache_preserves_outputs() {
        let cfg1 = DirectorPipelineConfig::default();
        let mut cfg2 = cfg1.clone();
        cfg2.base_seed += 1;
        let fp1 = hv_pipe_run_fingerprint("gothic castle in rain", &cfg1);
        let fp2 = hv_pipe_run_fingerprint("fantasy forest at dawn", &cfg1);
        let fp3 = hv_pipe_run_fingerprint("gothic castle in rain", &cfg2);
        assert_ne!(fp1, fp2);
        assert_ne!(fp1, fp3);

        let root = std::env::temp_dir().join("hv_pipe_clear_cache_test");
        let work = root.join("director_work");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(work.join("clips")).expect("mkdir clips");
        fs::create_dir_all(work.join("ofa60")).expect("mkdir ofa60");
        let saved_parent_mp4 = root.join("saved_video.mp4");
        let saved_inside_mp4 = work.join("my_keep.mp4");
        fs::write(&saved_parent_mp4, b"keep-parent").expect("write parent mp4");
        fs::write(&saved_inside_mp4, b"keep-inside").expect("write inside mp4");
        fs::write(work.join("clips").join("beat_0000.avi"), b"old-clip").expect("write clip");
        fs::write(work.join("ofa60").join("beat_0000_ofa60.avi"), b"old-ofa").expect("write ofa");
        fs::write(work.join("rag_vault.hvdr"), b"old-vault").expect("write vault");
        fs::write(work.join("storyboard.json"), b"{}").expect("write sb");

        let (removed, bytes) = hv_pipe_clear_director_cache(&work).expect("clear cache");
        assert!(removed >= 4 && bytes > 0);
        assert!(!work.join("clips").join("beat_0000.avi").exists());
        assert!(!work.join("ofa60").join("beat_0000_ofa60.avi").exists());
        assert!(!work.join("rag_vault.hvdr").exists());
        assert!(!work.join("storyboard.json").exists());
        assert!(saved_parent_mp4.is_file());
        assert!(saved_inside_mp4.is_file());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn hv_pipe_no_cross_video_rag_bleed_between_runs() {
        let work = std::env::temp_dir().join("hv_pipe_no_rag_bleed_test");
        let _ = fs::remove_dir_all(&work);
        let cfg = DirectorPipelineConfig {
            target_duration_s: 10.0,
            enable_auto_score: false,
            enable_subtitles: false,
            ..Default::default()
        };
        let _ = hv_pipe_plan_and_preview_speech("gothic cathedral storm", &work, &cfg)
            .expect("first plan");
        let (sb2, _, _) = hv_pipe_plan_and_preview_speech("fantasy sunlit meadow", &work, &cfg)
            .expect("second plan");
        for beat in &sb2.beats {
            assert!(
                !beat.compiled_prompt.to_ascii_lowercase().contains("gothic"),
                "old gothic prompt bled into fantasy beat {}: {}",
                beat.index,
                beat.compiled_prompt
            );
        }
        let _ = fs::remove_dir_all(&work);
    }
}

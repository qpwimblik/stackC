//! Hyper Video Engine — Stage 4: `FastWan2.2 TI2V 5B` Shot-Chaining Loop, Fixed-Memory
//! RAG Anchor Recall, Smooth `asinh` Exposure/Color-Temperature Lock, and Post-Diffusion
//! `wav2lip_gan_96.onnx` Lip-Sync Orchestration.
//!
//! Compact leaf module (`fan_out = 6` -> `stackc::hyperfocal`, `crate::hyper_conv_media`,
//! `crate::hyper_vid_director`, `crate::hyper_vid_lipsync`, `crate::hyper_vid_runtime`,
//! `crate::hyper_vid_speech`, `cycles = 0`, zero external crates, zero `.unwrap()`/`.expect()`
//! outside `#[cfg(test)]`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use stackc::hyperfocal::hf_asinh_fast_f32;

use crate::hyper_conv_media::{discover_media_tools, probe_media};
use crate::hyper_vid_director::{BeatChainMode, DirectorStoryboard};
use crate::hyper_vid_lipsync::{hv_ls_model_paths, hv_ls_restore_faces_on_clip, LipSyncOptions};
use crate::hyper_vid_physics::{
    hv_phys_apply_film_finishing_clip, hv_phys_compare_gray_baltrit64,
    hv_phys_compute_asinh_color_lock_params, hv_phys_negative_prompt,
    hv_phys_render_3d_motion_proxy, hv_phys_unified_beat_audit, CinemaLookPreset,
    GpuColorLockParams, PhysicsMode,
};
use crate::hyper_vid_runtime::{
    hv_rt_build_fastwan_args_cinema, hv_rt_probe_live_vram_plan_ex, HyperVideoRuntimePaths,
    NativeDiffusionRes,
};
use crate::hyper_vid_speech::BeatSpeechTrack;
use crate::hyper_vid_turbo::{
    hv_trb_adaptive_beat_fps_and_frames, hv_trb_check_dgl_script,
    hv_trb_emit_fastwan_batch_dgl_ex, hv_trb_schedule_pareto_beats, BeatComplexityTier,
    DglBatchOptions, DglBeatSpec, HvRlsQualityTuner, ParetoBeatDecision,
};

#[cfg(windows)]
const HV_ENG_CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn hv_eng_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_ENG_CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

#[derive(Clone, Debug)]
pub struct VideoEngineConfig {
    pub want_high_res: bool,
    pub native_res: NativeDiffusionRes,
    pub cinema_q6k: bool,
    pub hires_polish: bool,
    pub draft_tae: bool,
    pub use_dgl_batch: bool,
    pub enable_lipsync: bool,
    pub enable_gfpgan: bool,
    pub enable_color_lock: bool,
    pub enable_quality_retry: bool,
    pub enable_turbo_diffusion: bool,
    pub enable_pareto_scheduler: bool,
    pub fused_gpu_postprocess: bool,
    pub resume_existing: bool,
    pub look_preset: CinemaLookPreset,
    pub physics_mode: PhysicsMode,
    pub hero_ref_image: Option<PathBuf>,
}

impl Default for VideoEngineConfig {
    fn default() -> Self {
        Self {
            want_high_res: false,
            native_res: NativeDiffusionRes::Std640x384,
            cinema_q6k: false,
            hires_polish: false,
            draft_tae: false,
            use_dgl_batch: true,
            enable_lipsync: true,
            enable_gfpgan: true,
            enable_color_lock: true,
            enable_quality_retry: true,
            enable_turbo_diffusion: true,
            enable_pareto_scheduler: true,
            fused_gpu_postprocess: true,
            resume_existing: true,
            look_preset: CinemaLookPreset::Film35mm,
            physics_mode: PhysicsMode::VerifySlg,
            hero_ref_image: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameColorStats {
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
    pub std_r: f32,
    pub std_g: f32,
    pub std_b: f32,
    pub mean_luma: f32,
}

#[derive(Clone, Debug)]
pub struct VideoEngineReport {
    pub beat_clips: Vec<PathBuf>,
    pub anchor_frames: Vec<PathBuf>,
    pub beat_color_locks: Vec<GpuColorLockParams>,
    pub pareto_summary: String,
    pub lipsynced_beats: usize,
    pub chained_beats: usize,
    pub recalled_beats: usize,
    pub total_gen_s: f64,
    pub summary: String,
}

/// Computes per-channel mean & std-dev RGB + Rec.709 luma over an `rgb24` buffer.
pub fn hv_eng_compute_rgb_stats(rgb24: &[u8]) -> FrameColorStats {
    let px = rgb24.len() / 3;
    if px == 0 {
        return FrameColorStats::default();
    }
    let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    let (mut qr, mut qg, mut qb) = (0.0f64, 0.0f64, 0.0f64);
    let stride = (px / 8192).max(1);
    let mut cnt = 0.0f64;
    let mut i = 0usize;
    while i < px {
        let p = i * 3;
        let (r, g, b) = (rgb24[p] as f64, rgb24[p + 1] as f64, rgb24[p + 2] as f64);
        sr += r; sg += g; sb += b;
        qr += r * r; qg += g * g; qb += b * b;
        cnt += 1.0;
        i += stride;
    }
    let n = cnt.max(1.0);
    let (mr, mg, mb) = (sr / n, sg / n, sb / n);
    FrameColorStats {
        mean_r: mr as f32,
        mean_g: mg as f32,
        mean_b: mb as f32,
        std_r: (qr / n - mr * mr).max(0.0).sqrt() as f32,
        std_g: (qg / n - mg * mg).max(0.0).sqrt() as f32,
        std_b: (qb / n - mb * mb).max(0.0).sqrt() as f32,
        mean_luma: (0.2126 * mr + 0.7152 * mg + 0.0722 * mb) as f32,
    }
}

/// Applies smooth `C^2` `asinh`-clamped mean + contrast (std-dev) lock toward `anchor`
/// so multi-shot films maintain coherent exposure, color tint, and contrast across cuts.
pub fn hv_eng_apply_asinh_color_lock(rgb24: &mut [u8], anchor: &FrameColorStats, strength: f32) {
    let cur = hv_eng_compute_rgb_stats(rgb24);
    if cur.mean_luma < 4.0 || anchor.mean_luma < 4.0 {
        return;
    }
    let alpha = strength.clamp(0.0, 1.0);
    let denom = hf_asinh_fast_f32(2.5).max(1e-4);
    let clamp_gain = |target: f32, now: f32| -> f32 {
        let raw_delta = ((target / now.max(8.0)) - 1.0).clamp(-0.6, 0.6);
        1.0 + hf_asinh_fast_f32(raw_delta * 2.5) / denom * 0.28 * alpha
    };
    let clamp_contrast = |target_s: f32, now_s: f32| -> f32 {
        if now_s <= 6.0 || target_s <= 6.0 {
            return 1.0;
        }
        let raw = ((target_s / now_s) - 1.0).clamp(-0.5, 0.5);
        (1.0 + hf_asinh_fast_f32(raw * 2.5) / denom * 0.22 * alpha).clamp(0.82, 1.22)
    };
    let (gr, gg, gb) = (clamp_gain(anchor.mean_r, cur.mean_r), clamp_gain(anchor.mean_g, cur.mean_g), clamp_gain(anchor.mean_b, cur.mean_b));
    let (cr, cg, cb) = (clamp_contrast(anchor.std_r, cur.std_r), clamp_contrast(anchor.std_g, cur.std_g), clamp_contrast(anchor.std_b, cur.std_b));

    for px in rgb24.chunks_exact_mut(3) {
        px[0] = ((px[0] as f32 - cur.mean_r) * cr + cur.mean_r * gr).round().clamp(0.0, 255.0) as u8;
        px[1] = ((px[1] as f32 - cur.mean_g) * cg + cur.mean_g * gg).round().clamp(0.0, 255.0) as u8;
        px[2] = ((px[2] as f32 - cur.mean_b) * cb + cur.mean_b * gb).round().clamp(0.0, 255.0) as u8;
    }
}

/// Resolves the `-i` init-frame PNG for a beat given `BeatChainMode` and pinned anchor map.
pub fn hv_eng_resolve_init_frame(
    mode: &BeatChainMode,
    prev_last: Option<&Path>,
    anchors: &HashMap<String, PathBuf>,
) -> (Option<PathBuf>, bool, bool) {
    match mode {
        BeatChainMode::FreshT2V => (None, false, false),
        BeatChainMode::ChainPrevLastFrame => {
            let p = prev_last.filter(|x| x.is_file()).map(Path::to_path_buf);
            let ok = p.is_some();
            (p, ok, false)
        }
        BeatChainMode::RecallRagAnchor(id) => {
            if let Some(a) = anchors.get(id).filter(|x| x.is_file()) {
                (Some(a.clone()), false, true)
            } else {
                let p = prev_last.filter(|x| x.is_file()).map(Path::to_path_buf);
                (p, false, false)
            }
        }
    }
}

/// Extracts either the first or last frame of a generated clip as PNG via `ffmpeg`.
pub fn hv_eng_extract_frame_png(
    ffmpeg: &Path,
    video: &Path,
    last_frame: bool,
    out_png: &Path,
) -> Result<(), String> {
    if let Some(parent) = out_png.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-y"]);
    if last_frame {
        cmd.args(["-sseof", "-0.25"]);
    }
    cmd.arg("-i")
        .arg(video)
        .args(["-frames:v", "1"])
        .arg(out_png);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_ENG_CREATE_NO_WINDOW);
    }
    let st = cmd.status().map_err(|e| format!("extract frame failed: {}", e))?;
    if !st.success() || !out_png.is_file() {
        return Err(format!("ffmpeg failed to extract frame from {}", video.display()));
    }
    Ok(())
}

pub fn hv_eng_color_lock_video_clip_ex(
    ffmpeg: &Path,
    in_vid: &Path,
    out_vid: &Path,
    anchor: &FrameColorStats,
    w: u32,
    h: u32,
    fps: u32,
    strength: f32,
) -> Result<FrameColorStats, String> {
    let mut dec_cmd = Command::new(ffmpeg);
    dec_cmd
        .args(["-v", "error", "-i"])
        .arg(in_vid)
        .args(["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_eng_no_window(&mut dec_cmd);
    let mut dec = dec_cmd.spawn().map_err(|e| format!("color-lock decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing decode stdout".to_string())?;

    let mut enc_cmd = Command::new(ffmpeg);
    enc_cmd
        .args([
            "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", &format!("{}x{}", w, h), "-r", &fps.to_string(),
            "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "gbrp",
        ])
        .arg(out_vid)
        .stdin(Stdio::piped())
        .stderr(Stdio::null());
    hv_eng_no_window(&mut enc_cmd);
    let mut enc = enc_cmd.spawn().map_err(|e| format!("color-lock encode spawn failed: {}", e))?;
    let mut enc_in = enc.stdin.take().ok_or_else(|| "missing encode stdin".to_string())?;

    let mut buf = vec![0u8; (w as usize) * (h as usize) * 3];
    let mut last_stats = *anchor;
    while dec_out.read_exact(&mut buf).is_ok() {
        hv_eng_apply_asinh_color_lock(&mut buf, anchor, strength);
        last_stats = hv_eng_compute_rgb_stats(&buf);
        enc_in.write_all(&buf).map_err(|e| format!("color-lock pipe write failed: {}", e))?;
    }
    drop(enc_in);
    let _ = dec.wait();
    let st = enc.wait().map_err(|e| format!("color-lock encode wait failed: {}", e))?;
    if !st.success() {
        return Err("color-lock encode failed".to_string());
    }
    Ok(last_stats)
}

/// Streams a clip through `hv_eng_apply_asinh_color_lock` and writes a clean lossless `.avi`.
pub fn hv_eng_color_lock_video_clip(
    ffmpeg: &Path,
    in_vid: &Path,
    out_vid: &Path,
    anchor: &FrameColorStats,
    w: u32,
    h: u32,
    fps: u32,
) -> Result<FrameColorStats, String> {
    hv_eng_color_lock_video_clip_ex(ffmpeg, in_vid, out_vid, anchor, w, h, fps, 0.72)
}

#[allow(dead_code)]
fn hv_eng_read_png_stats(ffmpeg: &Path, png_path: &Path) -> Result<FrameColorStats, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-i"])
        .arg(png_path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]);
    hv_eng_no_window(&mut cmd);
    let out = cmd.output().map_err(|e| format!("read anchor rgb failed: {}", e))?;
    if !out.status.success() || out.stdout.is_empty() {
        return Err("empty anchor rgb".to_string());
    }
    Ok(hv_eng_compute_rgb_stats(&out.stdout))
}

fn hv_eng_prepare_proxies_parallel(
    ffmpeg: &Path,
    jobs: &[(usize, String, u32, u32, u32, u32, PathBuf)],
) -> HashMap<usize, PathBuf> {
    let mut out = HashMap::new();
    for chunk in jobs.chunks(4) {
        let res: Vec<Option<(usize, PathBuf)>> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk.iter().map(|(idx, prompt, w, h, fps, frames, path)| {
                let p = path.clone();
                s.spawn(move || {
                    if hv_phys_render_3d_motion_proxy(ffmpeg, prompt, *w, *h, *fps, *frames, &p).is_ok() && p.is_file() {
                        Some((*idx, p))
                    } else {
                        None
                    }
                })
            }).collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for item in res.into_iter().flatten() {
            out.insert(item.0, item.1);
        }
    }
    out
}

/// Runs the full Stage 4 multi-beat generation loop (Stages T1–T4):
/// 1. `HyperSAT` 6 GB VRAM feasibility gate + `SWAR21` Pareto beat-complexity schedule.
/// 2. Parallel 3D physics proxies + Single-process DGL Turbo (`switch_predictor` + `taylorseer`
///    + `conv_direct_mode=on` + `temporal_decode_frames=4`).
/// 3. Parallel single-pass unified beat audit (`1` ffmpeg decode/beat instead of `6+`) +
///    analytical `asinh` GPU color-lock parameters (zero `beat_*_lock.avi` / `beat_*_look.avi`).
/// 4. Post-diffusion `wav2lip_gan_96.onnx` + Pareto-gated `GFPGAN 1.4` face restoration.
pub fn hv_eng_render_storyboard_clips(
    paths: &HyperVideoRuntimePaths,
    storyboard: &DirectorStoryboard,
    speech_tracks: &[BeatSpeechTrack],
    work_dir: &Path,
    cfg: &VideoEngineConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<VideoEngineReport, String> {
    let t0 = Instant::now();
    let tools = discover_media_tools()?;
    let eff_res = if cfg.want_high_res { NativeDiffusionRes::High832x480 } else { cfg.native_res };
    let base_plan = hv_rt_probe_live_vram_plan_ex(eff_res, cfg.cinema_q6k);
    if !base_plan.can_run_video {
        return Err(format!("Cannot start Stage 4 video loop: {}", base_plan.reason));
    }
    let physics_on = cfg.physics_mode != PhysicsMode::Off;
    let neg_prompt = hv_phys_negative_prompt(cfg.look_preset, physics_on);
    let flow_shift = if physics_on { 8.0f32 } else { 0.0f32 };

    let pareto_inputs: Vec<(usize, &str, bool, bool)> = storyboard.beats.iter().map(|b| {
        let has_sp = speech_tracks.iter().any(|t| t.beat_index == b.index);
        let is_anc = b.index == 0 || b.hard_scene_cut || !b.rag_hits.is_empty();
        (b.index, b.compiled_prompt.as_str(), has_sp, is_anc)
    }).collect();
    let pareto_decisions: Vec<ParetoBeatDecision> = if cfg.enable_pareto_scheduler {
        hv_trb_schedule_pareto_beats(&pareto_inputs, cfg.hires_polish)
    } else {
        storyboard.beats.iter().map(|b| ParetoBeatDecision {
            beat_index: b.index,
            tier: if cfg.cinema_q6k { BeatComplexityTier::HeroDetail } else { BeatComplexityTier::Balanced },
            face_salience: 1.0, motion_intensity: 1.0, anchor_importance: 1.0,
            swar21_packed: 0, on_pareto_front: true,
            run_gfpgan: cfg.enable_gfpgan, run_hires_polish: cfg.hires_polish,
        }).collect()
    };
    let n_hero = pareto_decisions.iter().filter(|d| d.tier == BeatComplexityTier::HeroDetail).count();
    let n_fast = pareto_decisions.iter().filter(|d| d.tier == BeatComplexityTier::FastEstablish).count();
    let pareto_summary = format!("hero={}/bal={}/fast={}", n_hero, pareto_decisions.len().saturating_sub(n_hero + n_fast), n_fast);

    let clips_dir = work_dir.join("clips");
    let anchors_dir = work_dir.join("anchors");
    let proxies_dir = work_dir.join("proxies");
    fs::create_dir_all(&clips_dir).map_err(|e| format!("mkdir clips: {}", e))?;
    fs::create_dir_all(&anchors_dir).map_err(|e| format!("mkdir anchors: {}", e))?;

    let mut anchor_frames: Vec<PathBuf> = Vec::new();
    let mut anchor_map: HashMap<String, PathBuf> = HashMap::new();
    for (id, rp) in &storyboard.ref_images {
        if rp.is_file() {
            anchor_map.insert(id.clone(), rp.clone());
            anchor_frames.push(rp.clone());
        }
    }
    let hero_ref = cfg.hero_ref_image.as_deref().filter(|p| p.is_file()).map(Path::to_path_buf);
    if let Some(ref hr) = hero_ref {
        anchor_map.entry("scene_0".to_string()).or_insert_with(|| hr.clone());
        anchor_frames.push(hr.clone());
    }
    if !cfg.resume_existing {
        for beat in &storyboard.beats {
            for name in [
                format!("beat_{:04}.avi", beat.index), format!("beat_{:04}_lock.avi", beat.index),
                format!("beat_{:04}_lipsync.avi", beat.index), format!("beat_{:04}_gfp.avi", beat.index),
                format!("beat_{:04}_look.avi", beat.index),
            ] {
                let p = clips_dir.join(name);
                if p.is_file() { let _ = fs::remove_file(&p); }
            }
        }
    }

    // Stage T1 + T4: Parallel 3D physics proxies + Single-process DGL batch (works for 1+ beats!)
    let mut dgl_produced: HashSet<usize> = HashSet::new();
    if cfg.use_dgl_batch && !storyboard.beats.is_empty() {
        let mut proxy_jobs = Vec::new();
        let mut beat_meta = Vec::new();
        let mut rag_first_beat: HashMap<String, usize> = HashMap::new();
        rag_first_beat.insert("scene_0".to_string(), 0);
        for (bi, beat) in storyboard.beats.iter().enumerate() {
            for hit_id in &beat.rag_hits {
                rag_first_beat.entry(hit_id.clone()).or_insert(beat.index);
            }
            let clip_raw = clips_dir.join(format!("beat_{:04}.avi", beat.index));
            let exists = cfg.resume_existing && clip_raw.is_file() && fs::metadata(&clip_raw).map(|m| m.len() > 2048).unwrap_or(false);
            if exists { continue; }
            let init_img = if beat.index == 0 {
                hero_ref.clone().or_else(|| storyboard.ref_images.first().map(|(_, p)| p.clone()))
            } else { None };
            let has_speech = speech_tracks.iter().any(|t| t.beat_index == beat.index);
            let (bfps, bframes) = hv_trb_adaptive_beat_fps_and_frames(beat.duration_s, has_speech, &beat.compiled_prompt);
            let chain_prev = matches!(beat.chain_mode, BeatChainMode::ChainPrevLastFrame) && beat.index > 0;
            let anchor_beat_idx = match &beat.chain_mode {
                BeatChainMode::RecallRagAnchor(id) => rag_first_beat.get(id).copied().or(Some(0)),
                _ => None,
            };
            let (gen_frames, trim_overlap_frames) = if chain_prev && bframes <= 77 { ((bframes + 4).min(81), 5u32) } else { (bframes, 0u32) };
            if cfg.physics_mode == PhysicsMode::Sim3dProxy && !chain_prev && init_img.is_none() && matches!(beat.chain_mode, BeatChainMode::FreshT2V) {
                proxy_jobs.push((beat.index, beat.compiled_prompt.clone(), base_plan.width, base_plan.height, bfps, gen_frames, proxies_dir.join(format!("beat_{:04}_proxy.avi", beat.index))));
            }
            beat_meta.push((bi, beat, gen_frames, bfps, chain_prev, anchor_beat_idx, trim_overlap_frames, init_img, clip_raw));
        }
        let proxy_map = if !proxy_jobs.is_empty() { hv_eng_prepare_proxies_parallel(&tools.ffmpeg, &proxy_jobs) } else { HashMap::new() };
        let dgl_specs: Vec<DglBeatSpec> = beat_meta.into_iter().map(|(bi, beat, gen_frames, bfps, chain_prev, anchor_beat_idx, trim_overlap_frames, init_img, clip_raw)| {
            let dec = pareto_decisions[bi];
            DglBeatSpec {
                index: beat.index, prompt: beat.compiled_prompt.clone(), frames: gen_frames, fps: bfps,
                seed: beat.seed, chain_prev, anchor_beat_idx, trim_overlap_frames, init_img,
                physics_proxy_avi: proxy_map.get(&beat.index).cloned(),
                complexity_tier: dec.tier, hires_polish_beat: dec.run_hires_polish, out_avi: clip_raw,
            }
        }).collect();

        if !dgl_specs.is_empty() {
            let dgl_path = work_dir.join("batch_fastwan.dgl");
            let use_tae = cfg.draft_tae && paths.tae_model.is_some();
            let vae_path = if use_tae { paths.tae_model.as_deref().unwrap_or(paths.video_vae.as_path()) } else { paths.video_vae.as_path() };
            let dopts = DglBatchOptions {
                use_tae, dit_vram_resident: base_plan.dit_vram_resident, cinema_q6k: cfg.cinema_q6k,
                hires_polish: cfg.hires_polish, enable_slg_apg: physics_on,
                enable_taylorseer: cfg.enable_turbo_diffusion, enable_switch_predictor: cfg.enable_turbo_diffusion,
                enable_temporal_vae_tiling: cfg.enable_turbo_diffusion, video_sigma_shift: flow_shift,
                negative_prompt: neg_prompt.clone(), attn_type: paths.hv_rt_winning_attn().to_string(),
            };
            if hv_trb_emit_fastwan_batch_dgl_ex(paths.hv_rt_select_dit_path(cfg.cinema_q6k), &paths.text_encoder, vae_path, &dopts, base_plan.width, base_plan.height, &dgl_specs, &dgl_path).is_ok()
                && hv_trb_check_dgl_script(&paths.sd_cli, &dgl_path).is_ok()
            {
                on_progress(0.08, &format!("DGL Turbo batch {} beats ({}, taylor={}, switch={})", dgl_specs.len(), pareto_summary, cfg.enable_turbo_diffusion, cfg.enable_turbo_diffusion));
                let mut cmd = Command::new(&paths.sd_cli);
                cmd.args(["-M", "dgl", "--run-once", "on", "--script"]).arg(&dgl_path).stdout(Stdio::null()).stderr(Stdio::null());
                hv_eng_no_window(&mut cmd);
                if cmd.status().map(|s| s.success()).unwrap_or(false) {
                    for spec in &dgl_specs {
                        if spec.out_avi.is_file() && fs::metadata(&spec.out_avi).map(|m| m.len() > 2048).unwrap_or(false) {
                            dgl_produced.insert(spec.index);
                        }
                    }
                }
            }
        }
    }

    let (mut beat_clips, beat_color_locks, chained_beats, recalled_beats) = hv_eng_audit_and_retry_beats(
        paths, &tools.ffmpeg, storyboard, speech_tracks, &clips_dir, &anchors_dir,
        &base_plan, &neg_prompt, flow_shift, physics_on, cfg, hero_ref.as_deref(),
        &mut anchor_map, &mut anchor_frames, &dgl_produced, on_progress,
    )?;

    let lipsynced_beats = hv_eng_postprocess_clips(
        paths, &tools.ffmpeg, &clips_dir, speech_tracks, cfg, &pareto_decisions, &mut beat_clips, on_progress,
    );

    let total_gen_s = t0.elapsed().as_secs_f64();
    let summary = format!(
        "clips={} | chained={} | recalled={} | lipsync={} | {} | turbo={} | wall={:.1}s",
        beat_clips.len(), chained_beats, recalled_beats, lipsynced_beats, pareto_summary, cfg.enable_turbo_diffusion, total_gen_s
    );
    on_progress(1.0, &summary);
    Ok(VideoEngineReport {
        beat_clips, anchor_frames, beat_color_locks, pareto_summary,
        lipsynced_beats, chained_beats, recalled_beats, total_gen_s, summary,
    })
}

#[allow(clippy::too_many_arguments)]
fn hv_eng_audit_and_retry_beats(
    paths: &HyperVideoRuntimePaths,
    ffmpeg: &Path,
    storyboard: &DirectorStoryboard,
    speech_tracks: &[BeatSpeechTrack],
    clips_dir: &Path,
    anchors_dir: &Path,
    base_plan: &crate::hyper_vid_runtime::HyperVideoVramPlan,
    neg_prompt: &str,
    flow_shift: f32,
    physics_on: bool,
    cfg: &VideoEngineConfig,
    hero_ref: Option<&Path>,
    anchor_map: &mut HashMap<String, PathBuf>,
    anchor_frames: &mut Vec<PathBuf>,
    dgl_produced: &HashSet<usize>,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(Vec<PathBuf>, Vec<GpuColorLockParams>, usize, usize), String> {
    let mut prev_last_png: Option<PathBuf> = hero_ref.map(Path::to_path_buf).or_else(|| storyboard.ref_images.first().map(|(_, p)| p.clone()));
    let mut beat_clips: Vec<PathBuf> = Vec::with_capacity(storyboard.beats.len());
    let mut chained_beats = 0usize;
    let mut recalled_beats = 0usize;
    let total = storyboard.beats.len().max(1);

    // Ensure every beat clip exists (CLI fallback only for beats DGL didn't produce)
    for (i, beat) in storyboard.beats.iter().enumerate() {
        let clip_raw = clips_dir.join(format!("beat_{:04}.avi", beat.index));
        let (init_img, did_chain, did_recall) = hv_eng_resolve_init_frame(&beat.chain_mode, prev_last_png.as_deref(), anchor_map);
        if did_chain { chained_beats += 1; }
        if did_recall { recalled_beats += 1; }
        let reuse = (cfg.resume_existing || dgl_produced.contains(&beat.index))
            && clip_raw.is_file() && fs::metadata(&clip_raw).map(|m| m.len() > 2048).unwrap_or(false);
        if !reuse {
            let has_speech = speech_tracks.iter().any(|t| t.beat_index == beat.index);
            let (bfps, bframes) = hv_trb_adaptive_beat_fps_and_frames(beat.duration_s, has_speech, &beat.compiled_prompt);
            on_progress((i as f32 / total as f32) * 0.72, &format!("FastWan2.2 fallback beat {}/{} ({}f @ {}fps)", i + 1, total, bframes, bfps));
            let mut plan = base_plan.clone();
            plan.frames = bframes;
            let args = hv_rt_build_fastwan_args_cinema(paths, &plan, &beat.compiled_prompt, Some(neg_prompt), init_img.as_deref(), &clip_raw, beat.seed, cfg.draft_tae, cfg.cinema_q6k, flow_shift, bfps, bframes);
            let mut cmd = Command::new(&paths.sd_cli);
            cmd.args(&args).stdout(Stdio::null()).stderr(Stdio::piped());
            hv_eng_no_window(&mut cmd);
            let out = cmd.output().map_err(|e| format!("sd-cli spawn failed: {}", e))?;
            if !out.status.success() || !clip_raw.is_file() {
                return Err(format!("FastWan2.2 beat {} failed: {}", beat.index, String::from_utf8_lossy(&out.stderr).trim()));
            }
        }
        let last_png = anchors_dir.join(format!("beat_{:04}_last.png", beat.index));
        if (!dgl_produced.contains(&beat.index) || i + 1 == storyboard.beats.len())
            && hv_eng_extract_frame_png(ffmpeg, &clip_raw, true, &last_png).is_ok()
        {
            if beat.index == 0 {
                anchor_map.entry("scene_0".to_string()).or_insert_with(|| last_png.clone());
                anchor_frames.push(last_png.clone());
            }
            for hit_id in &beat.rag_hits {
                anchor_map.entry(hit_id.clone()).or_insert_with(|| last_png.clone());
            }
            prev_last_png = Some(last_png);
        }
        beat_clips.push(clip_raw);
    }

    // Stage T2 + T4: Parallel single-pass unified audit (1 ffmpeg decode per beat instead of 6+)
    on_progress(0.75, &format!("Unified parallel audit across {} beats...", beat_clips.len()));
    let mut audits = Vec::with_capacity(beat_clips.len());
    for chunk in storyboard.beats.iter().enumerate().collect::<Vec<_>>().chunks(4) {
        let res: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk.iter().map(|&(i, beat)| {
                let cp = beat_clips[i].clone();
                let pr = beat.compiled_prompt.clone();
                s.spawn(move || hv_phys_unified_beat_audit(ffmpeg, &cp, &pr, None, None, physics_on).ok())
            }).collect();
            handles.into_iter().map(|h| h.join().ok().flatten()).collect()
        });
        audits.extend(res);
    }

    let mut tuner = HvRlsQualityTuner::hv_trb_tuner_new();
    let mut film_anchor: Option<([f32; 3], [f32; 3], f32)> = None;
    let mut scene_anchor: Option<([f32; 3], [f32; 3], f32)> = None;
    let mut beat_color_locks = vec![GpuColorLockParams::default(); beat_clips.len()];

    let mut hero_gray: Option<Vec<u8>> = audits
        .first()
        .and_then(|o| o.as_ref())
        .map(|a| a.first_gray_160x96.clone());

    for i in 0..storyboard.beats.len() {
        let beat = &storyboard.beats[i];
        let Some(ua_snap) = audits[i].clone() else { continue; };
        let feat = [ua_snap.sharpness as f64, ua_snap.temporal_motion as f64, f64::from(ua_snap.exposure_ok), f64::from(cfg.want_high_res)];
        tuner.hv_trb_tuner_update(&feat, ua_snap.quality_score as f64);
        let seam_bad = if matches!(beat.chain_mode, BeatChainMode::ChainPrevLastFrame) && i > 0 {
            if let Some(ref prev_ua) = audits[i - 1] {
                let (luma_d, diff_ratio) = hv_phys_compare_gray_baltrit64(&prev_ua.last_gray_160x96, &ua_snap.first_gray_160x96, 0.18);
                luma_d > 0.24 || diff_ratio > 0.72
            } else { false }
        } else { false };
        let hero_bad = if !beat.hard_scene_cut && i > 0 {
            if let Some(ref hg) = hero_gray {
                let (h_luma, h_diff) = hv_phys_compare_gray_baltrit64(hg, &ua_snap.first_gray_160x96, 0.22);
                h_luma > 0.30 && h_diff > 0.88
            } else { false }
        } else { false };
        let mut ua = ua_snap;
        if (ua.quality_retry || seam_bad || hero_bad || !ua.physics.sat_passed) && cfg.enable_quality_retry && !cfg.draft_tae {
            let has_speech = speech_tracks.iter().any(|t| t.beat_index == beat.index);
            let (bfps, bframes) = hv_trb_adaptive_beat_fps_and_frames(beat.duration_s, has_speech, &beat.compiled_prompt);
            let mut plan = base_plan.clone();
            plan.frames = bframes;
            let retry_shift = if !ua.physics.sat_passed { (flow_shift + 1.5).clamp(8.0, 10.5) } else { flow_shift };
            let args = hv_rt_build_fastwan_args_cinema(paths, &plan, &beat.compiled_prompt, Some(neg_prompt), None, &beat_clips[i], beat.seed + 10_000, false, cfg.cinema_q6k, retry_shift, bfps, bframes);
            let mut cmd = Command::new(&paths.sd_cli);
            cmd.args(&args).stdout(Stdio::null()).stderr(Stdio::null());
            hv_eng_no_window(&mut cmd);
            if cmd.status().map(|s| s.success()).unwrap_or(false) {
                let prev_tail_gray = if i > 0 { audits[i - 1].as_ref().map(|a| a.last_gray_160x96.as_slice()) } else { None };
                if let Ok(re_ua) = hv_phys_unified_beat_audit(ffmpeg, &beat_clips[i], &beat.compiled_prompt, prev_tail_gray, hero_gray.as_deref(), physics_on) {
                    if i == 0 {
                        hero_gray = Some(re_ua.first_gray_160x96.clone());
                    }
                    audits[i] = Some(re_ua.clone());
                    ua = re_ua;
                }
            }
        }
        if cfg.enable_color_lock {
            let (target, strength) = if beat.hard_scene_cut && i > 0 { (film_anchor, 0.35f32) } else { (scene_anchor.or(film_anchor), 0.78f32) };
            if let Some((anc_m, anc_s, _)) = target {
                if cfg.fused_gpu_postprocess {
                    beat_color_locks[i] = hv_phys_compute_asinh_color_lock_params(ua.clip_mean_rgb, ua.clip_std_rgb, anc_m, anc_s, strength);
                } else if let Ok(pr) = probe_media(&beat_clips[i]) {
                    if let Some(vp) = pr.video {
                        let locked = clips_dir.join(format!("beat_{:04}_lock.avi", beat.index));
                        let anc = FrameColorStats {
                            mean_r: anc_m[0], mean_g: anc_m[1], mean_b: anc_m[2],
                            std_r: anc_s[0], std_g: anc_s[1], std_b: anc_s[2],
                            mean_luma: 0.2126 * anc_m[0] + 0.7152 * anc_m[1] + 0.0722 * anc_m[2],
                        };
                        if hv_eng_color_lock_video_clip_ex(ffmpeg, &beat_clips[i], &locked, &anc, vp.width, vp.height, beat.fps, strength).is_ok() {
                            beat_clips[i] = locked;
                        }
                    }
                }
            }
            if film_anchor.is_none() { film_anchor = Some((ua.tail_mean_rgb, ua.tail_std_rgb, ua.tail_mean_luma)); }
            scene_anchor = Some((ua.tail_mean_rgb, ua.tail_std_rgb, ua.tail_mean_luma));
        }
    }
    Ok((beat_clips, beat_color_locks, chained_beats, recalled_beats))
}

#[allow(clippy::too_many_arguments)]
fn hv_eng_postprocess_clips(
    paths: &HyperVideoRuntimePaths,
    ffmpeg: &Path,
    clips_dir: &Path,
    speech_tracks: &[BeatSpeechTrack],
    cfg: &VideoEngineConfig,
    pareto_decisions: &[ParetoBeatDecision],
    beat_clips: &mut [PathBuf],
    on_progress: &mut dyn FnMut(f32, &str),
) -> usize {
    let mut lipsynced_beats = 0usize;
    let mut lipsync_done = HashSet::new();
    let (w2l_path, uf_path) = hv_ls_model_paths(paths);
    if cfg.enable_lipsync && w2l_path.is_file() && uf_path.is_file() {
        #[cfg(windows)]
        {
            for tr in speech_tracks {
                let Some(ref wav_16k) = tr.lipsync_16k_wav else { continue; };
                if tr.beat_index >= beat_clips.len() { continue; }
                on_progress(0.82 + 0.12 * (lipsynced_beats as f32 / speech_tracks.len().max(1) as f32), &format!("Wav2Lip-GAN lip-sync beat {}", tr.beat_index + 1));
                let ls_out = clips_dir.join(format!("beat_{:04}_lipsync.avi", tr.beat_index));
                let opts = LipSyncOptions { enable_vad_gate: true, enable_gfpgan: cfg.enable_gfpgan, speaker_slot: usize::from(tr.voice_key == "speaker_b") };
                if crate::hyper_vid_lipsync::hv_ls_run_wav2lip_on_clip_ex(paths, &beat_clips[tr.beat_index], wav_16k, &ls_out, Some(&tr.visemes), &opts).is_ok() && ls_out.is_file() {
                    beat_clips[tr.beat_index] = ls_out;
                    lipsync_done.insert(tr.beat_index);
                    lipsynced_beats += 1;
                }
            }
        }
    }
    #[cfg(windows)]
    if cfg.enable_gfpgan && uf_path.is_file() && paths.gfpgan_model.as_deref().map(Path::is_file).unwrap_or(false) {
        let total_b = beat_clips.len().max(1);
        for bi in 0..beat_clips.len() {
            let allow_gfp = pareto_decisions.get(bi).map(|d| d.run_gfpgan).unwrap_or(true);
            if lipsync_done.contains(&bi) || (cfg.enable_pareto_scheduler && !allow_gfp) { continue; }
            on_progress(0.92 + 0.06 * (bi as f32 / total_b as f32), &format!("GFPGAN 1.4 face restore beat {}/{}", bi + 1, total_b));
            let gf_out = clips_dir.join(format!("beat_{:04}_gfp.avi", bi));
            if let Ok(n) = hv_ls_restore_faces_on_clip(paths, &beat_clips[bi], &gf_out) {
                if n > 0 && gf_out.is_file() { beat_clips[bi] = gf_out; }
            }
        }
    }
    let _ = (&lipsync_done, speech_tracks, pareto_decisions);
    if !cfg.fused_gpu_postprocess && cfg.look_preset != CinemaLookPreset::Natural {
        on_progress(0.97, &format!("Applying {} film finishing (CPU)...", cfg.look_preset.hv_phys_look_label()));
        for bi in 0..beat_clips.len() {
            let look_out = clips_dir.join(format!("beat_{:04}_look.avi", bi));
            if hv_phys_apply_film_finishing_clip(ffmpeg, &beat_clips[bi], &look_out, cfg.look_preset).is_ok() && look_out.is_file() {
                beat_clips[bi] = look_out;
            }
        }
    }
    lipsynced_beats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hv_eng_asinh_color_lock_converges_exposure_and_preserves_bounds() {
        let anchor = FrameColorStats {
            mean_r: 140.0,
            mean_g: 135.0,
            mean_b: 125.0,
            std_r: 45.0,
            std_g: 42.0,
            std_b: 40.0,
            mean_luma: 135.0,
        };
        let mut dark_frame = vec![80u8; 64 * 64 * 3];
        let before = hv_eng_compute_rgb_stats(&dark_frame);
        hv_eng_apply_asinh_color_lock(&mut dark_frame, &anchor, 0.85);
        let after = hv_eng_compute_rgb_stats(&dark_frame);
        assert!(after.mean_luma > before.mean_luma, "expected brighter frame after lock");
        assert!(after.mean_luma <= anchor.mean_luma + 2.0);

        let mut flat: Vec<u8> = (0..(64 * 64)).flat_map(|i| { let v = 120u8 + (i % 20) as u8; [v, v, v] }).collect();
        let c_before = hv_eng_compute_rgb_stats(&flat);
        hv_eng_apply_asinh_color_lock(&mut flat, &anchor, 0.85);
        let c_after = hv_eng_compute_rgb_stats(&flat);
        assert!(c_after.std_r >= c_before.std_r, "expected contrast boost toward anchor");
    }

    #[test]
    fn hv_eng_anchor_resolution_handles_t2v_chain_and_rag_recall() {
        let tmp = std::env::temp_dir().join("hv_eng_anchor_test.png");
        let _ = fs::write(&tmp, b"png");
        let mut map = HashMap::new();
        map.insert("LOC_MARKET".to_string(), tmp.clone());

        let (p0, c0, r0) = hv_eng_resolve_init_frame(&BeatChainMode::FreshT2V, Some(&tmp), &map);
        assert!(p0.is_none() && !c0 && !r0);

        let (p1, c1, r1) = hv_eng_resolve_init_frame(&BeatChainMode::ChainPrevLastFrame, Some(&tmp), &map);
        assert!(p1.is_some() && c1 && !r1);

        let (p2, c2, r2) = hv_eng_resolve_init_frame(&BeatChainMode::RecallRagAnchor("LOC_MARKET".to_string()), None, &map);
        assert!(p2.is_some() && !c2 && r2);
        let _ = fs::remove_file(&tmp);
    }
}

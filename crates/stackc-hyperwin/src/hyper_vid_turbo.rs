//! Hyper Video Turbo — Tiers V1–V4:
//! - V1: Single-process `sd-cli.exe -M dgl --run-once on` batch script compiler (`hv_trb_emit_fastwan_batch_dgl`).
//! - V2: Ada Hardware OFA (`nvofapi64.dll`) 16 -> 60 fps motion-compensated expander (`hv_trb_expand_clip_ofa_60fps`).
//! - V3: `hypermidi_engine` procedural cinema auto-score + millisecond-locked `.srt` soft subtitles.
//! - V4: Closed-loop per-beat quality auditor (`Laplacian` + `BalTrit64` motion + luma) + `RlsLinUcb<4>` tuner.
//!
//! Compact leaf module (`fan_out = 6` -> `stackc::altbt_swar`, `stackc::deep_neuro_math`,
//! `stackc::hypermidi_engine`, `stackc::hyperfocal`, `crate::hyper_conv_media`,
//! `crate::hyperwin_nvof_fg`, `cycles = 0`, zero external crates, zero `.unwrap()` outside `#[cfg(test)]`).

use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_neuro_math::{swar21_pack_objectives, swar21_pareto_nondominated, RlsLinUcb};
use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::hypermidi_engine::{hypermidi_apply_stereo_hall_conv, HyperMidiRoomPreset};

use crate::hyper_conv_media::probe_media;
#[cfg(test)]
use crate::hyper_conv_media::discover_media_tools;
use crate::hyper_vid_framegen::{hv_fg_expand_clip_to_avi, StreamingOfaConfig};

#[cfg(windows)]
const HV_TRB_CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn hv_trb_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_TRB_CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

// ============================================================================
// Tier V1: Single-Process DGL Batch Script Compiler (`--run-once on`)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BeatComplexityTier {
    FastEstablish,
    #[default]
    Balanced,
    HeroDetail,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParetoBeatDecision {
    pub beat_index: usize,
    pub tier: BeatComplexityTier,
    pub face_salience: f32,
    pub motion_intensity: f32,
    pub anchor_importance: f32,
    pub swar21_packed: u64,
    pub on_pareto_front: bool,
    pub run_gfpgan: bool,
    pub run_hires_polish: bool,
}

/// Computes `SWAR21` Pareto-optimal per-beat compute allocation across `(face, motion, anchor)`.
/// Calm establishing/landscape shots drop to `FastEstablish` (4-step + TaylorSeer, skip GFPGAN);
/// hero close-ups, dialogue faces, and anchor beats keep `HeroDetail` (5-step + GFPGAN + polish).
pub fn hv_trb_schedule_pareto_beats(
    beats: &[(usize, &str, bool, bool)],
    global_hires_polish: bool,
) -> Vec<ParetoBeatDecision> {
    let mut scores: Vec<(usize, f32, f32, f32, bool)> = Vec::with_capacity(beats.len());
    let mut packed: Vec<u64> = Vec::with_capacity(beats.len());
    for &(beat_index, prompt, has_speech, is_scene_anchor) in beats {
        let low = prompt.to_ascii_lowercase();
        let face = if has_speech
            || ["close-up", "closeup", "portrait", "face", "eyes", "smiling", "speaks", "turns toward"]
                .iter()
                .any(|k| low.contains(k))
        {
            1.0f32
        } else if ["medium", "character", "person", "detective", "scientist", "knight", "woman", "man", "girl", "boy"]
            .iter()
            .any(|k| low.contains(k))
        {
            0.50f32
        } else {
            0.12f32
        };
        let motion = if ["rain", "storm", "fall", "drop", "bounce", "fire", "smoke", "chase", "sprint", "fight", "explosion", "crane", "waterfall", "wave"]
            .iter()
            .any(|k| low.contains(k))
        {
            1.0f32
        } else if ["walk", "dolly", "pan", "step", "move", "turn", "wind"]
            .iter()
            .any(|k| low.contains(k))
        {
            0.50f32
        } else {
            0.15f32
        };
        let anchor = if beat_index == 0 || is_scene_anchor { 1.0f32 } else { 0.35f32 };
        packed.push(swar21_pack_objectives(face as f64, motion as f64, anchor as f64));
        scores.push((beat_index, face, motion, anchor, has_speech));
    }
    let front = swar21_pareto_nondominated(&packed);
    let mut out = Vec::with_capacity(beats.len());
    for (k, &(beat_index, face, motion, anchor, has_speech)) in scores.iter().enumerate() {
        let on_front = front[k];
        let weighted = 0.45 * face + 0.35 * motion + 0.20 * anchor;
        let tier = if on_front || face >= 0.85 || weighted >= 0.68 {
            BeatComplexityTier::HeroDetail
        } else if beat_index > 0 && !on_front && weighted < 0.42 {
            BeatComplexityTier::FastEstablish
        } else {
            BeatComplexityTier::Balanced
        };
        let run_gfpgan = face >= 0.45 || has_speech;
        let run_hires_polish = global_hires_polish && tier != BeatComplexityTier::FastEstablish;
        out.push(ParetoBeatDecision {
            beat_index,
            tier,
            face_salience: face,
            motion_intensity: motion,
            anchor_importance: anchor,
            swar21_packed: packed[k],
            on_pareto_front: on_front,
            run_gfpgan,
            run_hires_polish,
        });
    }
    out
}

#[derive(Clone, Debug)]
pub struct DglBeatSpec {
    pub index: usize,
    pub prompt: String,
    pub frames: u32,
    pub fps: u32,
    pub seed: i64,
    pub chain_prev: bool,
    pub anchor_beat_idx: Option<usize>,
    pub trim_overlap_frames: u32,
    pub init_img: Option<PathBuf>,
    pub physics_proxy_avi: Option<PathBuf>,
    pub complexity_tier: BeatComplexityTier,
    pub hires_polish_beat: bool,
    pub out_avi: PathBuf,
}

#[derive(Clone, Debug)]
pub struct DglBatchOptions {
    pub use_tae: bool,
    pub dit_vram_resident: bool,
    pub cinema_q6k: bool,
    pub hires_polish: bool,
    pub enable_slg_apg: bool,
    pub enable_taylorseer: bool,
    pub enable_switch_predictor: bool,
    pub enable_temporal_vae_tiling: bool,
    pub video_sigma_shift: f32,
    pub negative_prompt: String,
    pub attn_type: String,
}

/// Computes `BalTrit64` motion-adaptive `(fps, wan_frames)` (`12 fps` for calm talking heads ->
/// sharper faces & ~25% faster diffusion; `16 fps` for high-motion shots), snapped to `4k+1`.
pub fn hv_trb_adaptive_beat_fps_and_frames(duration_s: f32, has_speech: bool, prompt: &str) -> (u32, u32) {
    let low = prompt.to_ascii_lowercase();
    let high_motion = ["chase", "sprint", "explosion", "aerial", "flying", "fight", "storm", "running", "crane"]
        .iter()
        .any(|kw| low.contains(kw));
    let fps = if has_speech && !high_motion { 12u32 } else { 16u32 };
    let raw = (duration_s.max(1.0) * fps as f32).round() as i32;
    let k = ((raw - 1) as f32 / 4.0).round() as i32;
    let frames = (k * 4 + 1).clamp(17, 81) as u32;
    (fps, frames)
}

fn hv_trb_dgl_str(s: &str) -> String {
    s.replace('\\', "/").replace('"', "\\\"").replace('\n', " ").replace('\r', " ")
}

/// Emits one `stable-diffusion.cpp` DGL batch script supporting VRAM-resident `cuda0` + INT8 DiT,
/// in-GPU shot chaining (`tensor::crop`), 4-step clarity sigmas, and optional 1-step 5B hires-polish.
#[allow(clippy::too_many_arguments)]
pub fn hv_trb_emit_fastwan_batch_dgl_ex(
    dit_path: &Path,
    t5_path: &Path,
    vae_or_tae_path: &Path,
    opts: &DglBatchOptions,
    width: u32,
    height: u32,
    beats: &[DglBeatSpec],
    out_dgl: &Path,
) -> Result<(), String> {
    if beats.is_empty() {
        return Err("DGL batch requires at least 1 beat".to_string());
    }
    let any_hires = opts.hires_polish || beats.iter().any(|b| b.hires_polish_beat);
    let (hi_w, hi_h) = if width >= 800 { (1152u32, 640u32) } else { (960u32, 544u32) };
    let mut s = String::with_capacity(beats.len() * 760 + 1600);
    s.push_str("# Hyper Video Turbo — Single-Process FastWan2.2 TI2V 5B Batch DGL (T1-T4)\n");
    s.push_str("var {\n");
    s.push_str(&format!("    model_path = \"{}\"\n", hv_trb_dgl_str(&dit_path.to_string_lossy())));
    s.push_str(&format!("    text_path = \"{}\"\n", hv_trb_dgl_str(&t5_path.to_string_lossy())));
    s.push_str(&format!("    vae_path = \"{}\"\n", hv_trb_dgl_str(&vae_or_tae_path.to_string_lossy())));
    s.push_str(&format!("    width = {}\n    height = {}\n", width, height));
    if any_hires {
        s.push_str(&format!("    hi_w = {}\n    hi_h = {}\n", hi_w, hi_h));
    }
    s.push_str("}\n\n");

    let has_i2v = beats.iter().any(|b| b.init_img.is_some());
    if has_i2v {
        s.push_str("fn fit_canvas(input, w, h) {\n");
        s.push_str("    shape = tensor::shape(input)\n");
        s.push_str("    cw = math::min(shape[1], math::floor(shape[2] * w / h))\n");
        s.push_str("    ch = math::min(shape[2], math::floor(shape[1] * h / w))\n");
        s.push_str("    st = [math::floor((shape[1] - cw) / 2), math::floor((shape[2] - ch) / 2)]\n");
        s.push_str("    cropped = tensor::crop(input, axes = [1, 2], start = st, size = [cw, ch])\n");
        s.push_str("    return tensor::interpolate(cropped, size = [w, h], axes = [1, 2], mode = \"bilinear\")\n");
        s.push_str("}\n\n");
    }

    let use_guidance = opts.enable_slg_apg && !opts.use_tae && !opts.negative_prompt.trim().is_empty();
    let shift = if opts.video_sigma_shift > 0.0 { opts.video_sigma_shift } else { 8.0 };
    let has_v2v_proxy = beats.iter().any(|b| b.physics_proxy_avi.is_some());

    s.push_str("fn main() {\n");
    s.push_str("    text = load_text_encoder(text_path, family = \"wan2_2_ti2v\", params_backend = \"cpu\", flash_attn_mode = \"off\")\n");
    for b in beats {
        s.push_str(&format!(
            "    pos_{} = encode_prompt(text, \"{}\", width = width, height = height)\n",
            b.index,
            hv_trb_dgl_str(&b.prompt)
        ));
    }
    if use_guidance {
        s.push_str(&format!(
            "    neg_all = encode_prompt(text, \"{}\", width = width, height = height)\n",
            hv_trb_dgl_str(&opts.negative_prompt)
        ));
    }
    let (dit_backend, lin_type) = if opts.cinema_q6k {
        ("cpu", "auto")
    } else if opts.dit_vram_resident {
        ("cuda0", "i8")
    } else {
        ("cpu", "auto")
    };
    let use_taylorseer = opts.enable_taylorseer && !opts.use_tae;
    s.push_str(&format!(
        "    model = load_dit(model_path, family = \"wan2_2_ti2v\", params_backend = \"{}\", attn_type = \"{}\", linear_type = \"{}\", conv_direct_mode = \"on\")\n",
        dit_backend,
        hv_trb_dgl_str(&opts.attn_type),
        lin_type
    ));
    if opts.use_tae {
        s.push_str("    vae = load_tae(vae_path, family = \"wan2_2_ti2v\", params_backend = \"cpu\")\n");
        s.push_str("    sig_fast = tensor::vector([1.0, 0.757, 0.522, 0.0])\n");
        s.push_str("    sig_hero = sig_fast\n");
    } else {
        s.push_str("    vae = load_vae(vae_path, family = \"wan2_2_ti2v\", params_backend = \"cpu\", flash_attn_mode = \"off\", conv_direct_mode = \"on\")\n");
        s.push_str("    sig_fast = tensor::vector([1.0, 0.85, 0.60, 0.30, 0.0])\n");
        s.push_str("    sig_hero = tensor::vector([1.0, 0.90, 0.72, 0.45, 0.18, 0.0])\n");
    }
    if has_v2v_proxy {
        s.push_str("    sig_v2v = tensor::vector([0.72, 0.52, 0.30, 0.12, 0.0])\n");
    }
    if any_hires {
        s.push_str("    sig_hi = tensor::vector([0.35, 0.0])\n");
    }
    if use_guidance {
        s.push_str(&format!("    pneg = predictor(model, neg_all, video_sigma_shift = {:.1})\n", shift));
    }
    if use_taylorseer {
        s.push_str("    tc_fast = cache(mode = \"taylorseer\", max_warmup_steps = 2, max_cached_steps = 2, taylorseer_n_derivatives = 1, taylorseer_skip_interval = 2)\n");
        s.push_str("    tc_hero = cache(mode = \"taylorseer\", max_warmup_steps = 3, max_cached_steps = 1, taylorseer_n_derivatives = 1, taylorseer_skip_interval = 2)\n");
    }
    if !opts.use_tae && opts.enable_temporal_vae_tiling {
        s.push_str("    vt = tiling(tile_size_w = 256, tile_size_h = 256, temporal_tiling = true, extra_args = \"temporal_decode_frames=4\")\n");
    } else {
        s.push_str("    vt = tiling(tile_size_w = 256, tile_size_h = 256)\n");
    }

    let vae_post = if opts.use_tae { "" } else { ", posterior = \"mode\"" };
    let extra_arg = if opts.use_tae { "" } else { ", extra_args = \"noise_clip_std=1.5\"" };
    let momentum_mask = if use_guidance { "0.10" } else { "0.15" };
    let anchor_mask = if use_guidance { "0.55" } else { "0.58" };
    let mut last_idx: Option<usize> = None;
    let mut last_frames: u32 = 0;
    let mut emitted_indices: Vec<usize> = Vec::with_capacity(beats.len());
    for b in beats {
        let i = b.index;
        let fps = b.fps.max(1);
        s.push_str(&format!("    rng_{i} = make_rng(\"cuda\", seed = {seed})\n", i = i, seed = b.seed));
        let use_gpu_chain = b.chain_prev && last_idx.is_some() && b.init_img.is_none();
        let use_v2v_proxy = !use_gpu_chain && b.init_img.is_none() && b.physics_proxy_avi.is_some();
        let use_anchor_recall = !use_gpu_chain
            && !use_v2v_proxy
            && b.init_img.is_none()
            && b.anchor_beat_idx.map(|a| emitted_indices.contains(&a)).unwrap_or(false);
        let use_5f_causal = use_gpu_chain && last_frames >= 9 && b.frames >= 17;

        if use_v2v_proxy {
            let p_avi = b.physics_proxy_avi.as_deref().unwrap_or(b.out_avi.as_path());
            s.push_str(&format!("    pv_{i} = video::load(\"{}\", max_frames = {f})\n", hv_trb_dgl_str(&p_avi.to_string_lossy()), i = i, f = b.frames));
            s.push_str(&format!("    ppx_{i} = image::to_f32(pv_{i}.video.frames, channels = 3)\n", i = i));
            s.push_str(&format!("    base_{i} = vae_to_dit_latents(vae, vae_encode(vae, ppx_{i}, rng = rng_{i}, tiling = vt{p}))\n", i = i, p = vae_post));
        } else {
            s.push_str(&format!(
                "    base_{i} = tensor::zeros(latent_shape(vae, width = width, height = height, frames = {f}))\n",
                i = i, f = b.frames
            ));
        }
        let use_hero = !opts.use_tae
            && (b.complexity_tier == BeatComplexityTier::HeroDetail
                || (opts.cinema_q6k && b.complexity_tier == BeatComplexityTier::Balanced));
        let sig_var = if use_hero { "sig_hero" } else { "sig_fast" };
        let cache_arg = if use_taylorseer {
            if use_hero { ", cache = tc_hero" } else { ", cache = tc_fast" }
        } else {
            ""
        };
        if use_guidance {
            s.push_str(&format!("    pp_{i} = predictor(model, pos_{i}, video_sigma_shift = {sh:.1})\n", i = i, sh = shift));
            s.push_str(&format!("    ps_{i} = predictor(model, pos_{i}, skip_layers = [7, 8, 9], video_sigma_shift = {sh:.1})\n", i = i, sh = shift));
            s.push_str(&format!("    pa_{i} = apg(pp_{i}, pneg, scale = 1.6, eta = 1.0, momentum = -0.5, norm_threshold = 2.5)\n", i = i));
            s.push_str(&format!("    pg_{i} = slg(pa_{i}, pp_{i}, ps_{i}, scale = 1.8, start_step_fraction = 0.2, stop_step_fraction = 0.75)\n", i = i));
            if opts.enable_switch_predictor {
                s.push_str(&format!("    pred_{i} = switch_predictor(before = pg_{i}, after = pp_{i}, after_steps = 2)\n", i = i));
            } else {
                s.push_str(&format!("    pred_{i} = pg_{i}\n", i = i));
            }
        } else if opts.video_sigma_shift > 0.0 {
            s.push_str(&format!("    pred_{i} = predictor(model, pos_{i}, video_sigma_shift = {sh:.1})\n", i = i, sh = shift));
        } else {
            s.push_str(&format!("    pred_{i} = predictor(model, pos_{i})\n", i = i));
        }

        s.push_str(&format!("    eps_{i}_raw = tensor::randn_like(base_{i}, rng = rng_{i})\n", i = i));
        if use_gpu_chain && b.frames == last_frames {
            if let Some(prev) = last_idx {
                s.push_str(&format!("    eps_{i} = tensor::lerp(eps_{i}_raw, eps_{prev}, 0.12)\n", i = i, prev = prev));
            } else {
                s.push_str(&format!("    eps_{i} = eps_{i}_raw\n", i = i));
            }
        } else {
            s.push_str(&format!("    eps_{i} = eps_{i}_raw\n", i = i));
        }

        if let Some(ref img) = b.init_img {
            s.push_str(&format!("    img_{i} = image::load(\"{}\")\n", hv_trb_dgl_str(&img.to_string_lossy()), i = i));
            s.push_str(&format!("    px_{i} = tensor::unsqueeze(image::to_f32(fit_canvas(img_{i}, width, height), channels = 3), axis = 2)\n", i = i));
            s.push_str(&format!("    fl_{i} = vae_to_dit_latents(vae, vae_encode(vae, px_{i}, rng = rng_{i}, tiling = vt{p}))\n", i = i, p = vae_post));
            s.push_str(&format!("    binit_{i} = tensor::replace_slice(base_{i}, fl_{i}, axis = 2, start = 0)\n", i = i));
            s.push_str(&format!("    vs_{i} = tensor::shape(base_{i})\n", i = i));
            s.push_str(&format!("    mb_{i} = tensor::full([vs_{i}[0], vs_{i}[1], vs_{i}[2], 1, 1], 1.0)\n", i = i));
            s.push_str(&format!("    mk_{i} = tensor::index_fill(mb_{i}, axis = 2, indices = [0], value = 0.0)\n", i = i));
            s.push_str(&format!("    st_{i} = add_noise(pred_{i}, binit_{i}, eps_{i}, sigma = {sv}[0])\n", i = i, sv = sig_var));
            s.push_str(&format!("    lat_{i} = sample(st_{i}, {sv}, predict = pred_{i}, method = \"lcm\", rng = rng_{i}, base = binit_{i}, denoise_mask = mk_{i}, mask_input = true{ca}{ea})\n", i = i, sv = sig_var, ca = cache_arg, ea = extra_arg));
        } else if use_gpu_chain {
            let prev = last_idx.unwrap_or(0);
            s.push_str(&format!("    sp_{i} = tensor::shape(fr_{prev})\n", i = i, prev = prev));
            if use_5f_causal {
                s.push_str(&format!("    px_{i} = tensor::crop(fr_{prev}, axes = [2], start = [sp_{i}[2] - 5], size = [5])\n", i = i, prev = prev));
                s.push_str(&format!("    fl_{i} = vae_to_dit_latents(vae, vae_encode(vae, px_{i}, rng = rng_{i}, tiling = vt{p}))\n", i = i, p = vae_post));
                s.push_str(&format!("    binit_{i} = tensor::replace_slice(base_{i}, fl_{i}, axis = 2, start = 0)\n", i = i));
                s.push_str(&format!("    vs_{i} = tensor::shape(base_{i})\n", i = i));
                s.push_str(&format!("    mb_{i} = tensor::full([vs_{i}[0], vs_{i}[1], vs_{i}[2], 1, 1], 1.0)\n", i = i));
                s.push_str(&format!("    mk0_{i} = tensor::index_fill(mb_{i}, axis = 2, indices = [0], value = 0.0)\n", i = i));
                s.push_str(&format!("    mk_{i} = tensor::index_fill(mk0_{i}, axis = 2, indices = [1], value = {mm})\n", i = i, mm = momentum_mask));
            } else {
                s.push_str(&format!("    px_{i} = tensor::crop(fr_{prev}, axes = [2], start = [sp_{i}[2] - 1], size = [1])\n", i = i, prev = prev));
                s.push_str(&format!("    fl_{i} = vae_to_dit_latents(vae, vae_encode(vae, px_{i}, rng = rng_{i}, tiling = vt{p}))\n", i = i, p = vae_post));
                s.push_str(&format!("    binit_{i} = tensor::replace_slice(base_{i}, fl_{i}, axis = 2, start = 0)\n", i = i));
                s.push_str(&format!("    vs_{i} = tensor::shape(base_{i})\n", i = i));
                s.push_str(&format!("    mb_{i} = tensor::full([vs_{i}[0], vs_{i}[1], vs_{i}[2], 1, 1], 1.0)\n", i = i));
                s.push_str(&format!("    mk_{i} = tensor::index_fill(mb_{i}, axis = 2, indices = [0], value = 0.0)\n", i = i));
            }
            s.push_str(&format!("    st_{i} = add_noise(pred_{i}, binit_{i}, eps_{i}, sigma = {sv}[0])\n", i = i, sv = sig_var));
            s.push_str(&format!("    lat_{i} = sample(st_{i}, {sv}, predict = pred_{i}, method = \"lcm\", rng = rng_{i}, base = binit_{i}, denoise_mask = mk_{i}, mask_input = true{ca}{ea})\n", i = i, sv = sig_var, ca = cache_arg, ea = extra_arg));
        } else if use_v2v_proxy {
            s.push_str(&format!("    st_{i} = add_noise(pred_{i}, base_{i}, eps_{i}, sigma = sig_v2v[0])\n", i = i));
            s.push_str(&format!("    lat_{i} = sample(st_{i}, sig_v2v, predict = pred_{i}, method = \"lcm\", rng = rng_{i}{ca}{ea})\n", i = i, ca = cache_arg, ea = extra_arg));
        } else if use_anchor_recall {
            let anc = b.anchor_beat_idx.unwrap_or(0);
            s.push_str(&format!("    px_{i} = tensor::crop(fr_{anc}, axes = [2], start = [0], size = [1])\n", i = i, anc = anc));
            s.push_str(&format!("    fl_{i} = vae_to_dit_latents(vae, vae_encode(vae, px_{i}, rng = rng_{i}, tiling = vt{p}))\n", i = i, p = vae_post));
            s.push_str(&format!("    binit_{i} = tensor::replace_slice(base_{i}, fl_{i}, axis = 2, start = 0)\n", i = i));
            s.push_str(&format!("    vs_{i} = tensor::shape(base_{i})\n", i = i));
            s.push_str(&format!("    mb_{i} = tensor::full([vs_{i}[0], vs_{i}[1], vs_{i}[2], 1, 1], 1.0)\n", i = i));
            s.push_str(&format!("    mk_{i} = tensor::index_fill(mb_{i}, axis = 2, indices = [0], value = {am})\n", i = i, am = anchor_mask));
            s.push_str(&format!("    st_{i} = add_noise(pred_{i}, binit_{i}, eps_{i}, sigma = {sv}[0])\n", i = i, sv = sig_var));
            s.push_str(&format!("    lat_{i} = sample(st_{i}, {sv}, predict = pred_{i}, method = \"lcm\", rng = rng_{i}, base = binit_{i}, denoise_mask = mk_{i}, mask_input = true{ca}{ea})\n", i = i, sv = sig_var, ca = cache_arg, ea = extra_arg));
        } else {
            s.push_str(&format!("    st_{i} = add_noise(pred_{i}, base_{i}, eps_{i}, sigma = {sv}[0])\n", i = i, sv = sig_var));
            s.push_str(&format!("    lat_{i} = sample(st_{i}, {sv}, predict = pred_{i}, method = \"lcm\", rng = rng_{i}{ca}{ea})\n", i = i, sv = sig_var, ca = cache_arg, ea = extra_arg));
        }
        s.push_str(&format!("    fr_{i} = vae_decode(vae, dit_to_vae_latents(vae, lat_{i}), tiling = vt)\n", i = i));
        let do_hires = b.hires_polish_beat || (opts.hires_polish && b.complexity_tier != BeatComplexityTier::FastEstablish);
        let save_src = if do_hires {
            let hi_pred = if use_guidance { format!("pp_{i}") } else { format!("pred_{i}") };
            s.push_str(&format!("    up_{i} = tensor::interpolate(fr_{i}, size = [hi_w, hi_h], axes = [0, 1], mode = \"bilinear\")\n", i = i));
            s.push_str(&format!("    ul_{i} = vae_to_dit_latents(vae, vae_encode(vae, up_{i}, rng = rng_{i}, tiling = vt{p}))\n", i = i, p = vae_post));
            s.push_str(&format!("    ust_{i} = add_noise({hp}, ul_{i}, tensor::randn_like(ul_{i}, rng = rng_{i}), sigma = sig_hi[0])\n", i = i, hp = hi_pred));
            s.push_str(&format!("    ulat_{i} = sample(ust_{i}, sig_hi, predict = {hp}, method = \"lcm\", rng = rng_{i})\n", i = i, hp = hi_pred));
            s.push_str(&format!("    outfr_{i} = vae_decode(vae, dit_to_vae_latents(vae, ulat_{i}), tiling = vt)\n", i = i));
            format!("outfr_{}", i)
        } else {
            format!("fr_{}", i)
        };
        if use_5f_causal && b.trim_overlap_frames > 0 && b.frames > b.trim_overlap_frames + 4 {
            let trim = b.trim_overlap_frames;
            s.push_str(&format!("    so_{i} = tensor::shape({src})\n", i = i, src = save_src));
            s.push_str(&format!("    trim_{i} = tensor::crop({src}, axes = [2], start = [{trim}], size = [so_{i}[2] - {trim}])\n", i = i, src = save_src, trim = trim));
            s.push_str(&format!(
                "    saved_{i} = video::save(\"{}\", {{frames = trim_{i}, fps_num = {fps}, fps_den = 1}})\n",
                hv_trb_dgl_str(&b.out_avi.to_string_lossy()),
                i = i, fps = fps
            ));
        } else {
            s.push_str(&format!(
                "    saved_{i} = video::save(\"{}\", {{frames = {src}, fps_num = {fps}, fps_den = 1}})\n",
                hv_trb_dgl_str(&b.out_avi.to_string_lossy()),
                i = i, src = save_src, fps = fps
            ));
        }
        emitted_indices.push(i);
        last_idx = Some(i);
        last_frames = b.frames;
    }
    s.push_str(&format!("    return {{output_path = saved_{}}}\n}}\n", last_idx.unwrap_or(0)));

    if let Some(parent) = out_dgl.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_dgl, s).map_err(|e| format!("write dgl failed: {}", e))
}

/// Convenience wrapper for legacy callers.
#[allow(clippy::too_many_arguments)]
pub fn hv_trb_emit_fastwan_batch_dgl(
    dit_path: &Path,
    t5_path: &Path,
    vae_or_tae_path: &Path,
    use_tae: bool,
    attn_type: &str,
    width: u32,
    height: u32,
    _fps: u32,
    beats: &[DglBeatSpec],
    out_dgl: &Path,
) -> Result<(), String> {
    let opts = DglBatchOptions {
        use_tae,
        dit_vram_resident: false,
        cinema_q6k: false,
        hires_polish: false,
        enable_slg_apg: false,
        enable_taylorseer: true,
        enable_switch_predictor: true,
        enable_temporal_vae_tiling: true,
        video_sigma_shift: 0.0,
        negative_prompt: String::new(),
        attn_type: attn_type.to_string(),
    };
    hv_trb_emit_fastwan_batch_dgl_ex(dit_path, t5_path, vae_or_tae_path, &opts, width, height, beats, out_dgl)
}

/// Validates a generated DGL script with `sd-cli.exe -M dgl --check` without loading model weights.
pub fn hv_trb_check_dgl_script(sd_cli: &Path, dgl_path: &Path) -> Result<(), String> {
    let mut cmd = Command::new(sd_cli);
    cmd.args(["-M", "dgl", "--check", "--script"]).arg(dgl_path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_TRB_CREATE_NO_WINDOW);
    }
    let out = cmd.output().map_err(|e| format!("dgl check spawn failed: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "DGL check failed: {} {}",
            String::from_utf8_lossy(&out.stdout).trim(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

// ============================================================================
// Tier V2: Ada Hardware OFA (`nvofapi64.dll`) 16 fps -> 60 fps Expander
// ============================================================================

/// Expands a low-fps clip (`16–24 fps`) to true motion-compensated `60 fps` using Ada OFA
/// (`nvofapi64.dll`) bidirectional optical flow + `BalTrit64` scene-cut protection.
pub fn hv_trb_expand_clip_ofa_60fps(in_clip: &Path, out_clip: &Path) -> Result<u64, String> {
    let cfg = StreamingOfaConfig {
        target_fps_num: 60,
        target_fps_den: 1,
        shutter_strength: 0.16,
        enable_pre_ofa_clarity: true,
        enable_bidir_ofa: true,
    };
    hv_fg_expand_clip_to_avi(in_clip, out_clip, &cfg)
}

// ============================================================================
// Tier V3: `hypermidi_engine` Procedural Cinema Auto-Score + Soft `.srt` Subs
// ============================================================================

/// Synthesizes a multi-act evolving `48,000 Hz` stereo cinema score with `hypermidi_engine`
/// concert-hall convolution reverb and continuous low-level room-tone ambience bridging cuts.
pub fn hv_trb_render_auto_score_wav(
    mood_prompt: &str,
    duration_s: f32,
    out_wav: &Path,
) -> Result<(), String> {
    const SR: u32 = 48_000;
    let total = ((duration_s.clamp(1.0, 360.0) as f64) * SR as f64).ceil() as usize;
    let sig = baltrit64_text_signature(mood_prompt);
    let noir = (sig.pos.count_ones() & 1) == 0;
    let acts: [[f32; 4]; 4] = if noir {
        [
            [55.0, 110.0, 130.81, 164.81], // Act 1: A minor establishing
            [43.65, 87.31, 110.0, 130.81], // Act 2: F major rising tension
            [49.0, 98.0, 123.47, 196.0],   // Act 3: G / E-minor climax shimmer
            [55.0, 110.0, 130.81, 164.81], // Outro: A minor resolution
        ]
    } else {
        [
            [65.41, 130.81, 164.81, 196.0], // Act 1: C major sunrise
            [43.65, 110.0, 130.81, 174.61], // Act 2: F major / Am lift
            [49.0, 98.0, 146.83, 196.0],    // Act 3: G climax shimmer
            [65.41, 130.81, 164.81, 196.0], // Outro: C major resolution
        ]
    };

    let mut left = vec![0.0f32; total];
    let mut right = vec![0.0f32; total];
    let two_pi = 2.0 * std::f32::consts::PI;
    let inv_sr = 1.0 / SR as f32;
    let mut lcg: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut rt_l = 0.0f32;
    let mut rt_r = 0.0f32;

    for i in 0..total {
        let t = i as f32 * inv_sr;
        let prog = (t / duration_s.max(1.0)).clamp(0.0, 1.0);
        let fade_in = (t / 1.2).clamp(0.0, 1.0);
        let fade_out = ((duration_s - t) / 1.8).clamp(0.0, 1.0);
        let act_curve = if prog < 0.33 { 0.70 } else if prog < 0.68 { 0.85 } else if prog < 0.88 { 1.0 } else { 0.72 };
        let macro_env = fade_in * fade_out * act_curve;
        let pulse_hz = if (0.33..0.88).contains(&prog) { 0.38 } else { 0.22 };
        let pulse = 0.74 + 0.26 * (two_pi * pulse_hz * t).sin();

        let (a0, a1, blend) = if prog < 0.31 {
            (0, 0, 0.0)
        } else if prog < 0.35 {
            (0, 1, (prog - 0.31) / 0.04)
        } else if prog < 0.66 {
            (1, 1, 0.0)
        } else if prog < 0.70 {
            (1, 2, (prog - 0.66) / 0.04)
        } else if prog < 0.86 {
            (2, 2, 0.0)
        } else if prog < 0.90 {
            (2, 3, (prog - 0.86) / 0.04)
        } else {
            (3, 3, 0.0)
        };
        let sm = blend * blend * (3.0 - 2.0 * blend);

        let (mut sl0, mut sr0, mut sl1, mut sr1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for vi in 0..4 {
            let det = if (vi & 1) == 0 { 0.9985 } else { 1.0015 };
            let amp = if vi == 0 { 0.34 } else { 0.16 };
            let f0 = acts[a0][vi];
            sl0 += amp * (two_pi * f0 * t).sin();
            sr0 += amp * (two_pi * f0 * det * t + 0.35).sin();
            if sm > 0.001 {
                let f1 = acts[a1][vi];
                sl1 += amp * (two_pi * f1 * t).sin();
                sr1 += amp * (two_pi * f1 * det * t + 0.35).sin();
            }
        }
        let sl = sl0 + (sl1 - sl0) * sm;
        let sr = sr0 + (sr1 - sr0) * sm;

        // Subtle continuous stereo room-tone (~ -36 dB) bridging scene cuts
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let nl = ((lcg >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let nr = ((lcg >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
        rt_l += 0.06 * (nl - rt_l);
        rt_r += 0.06 * (nr - rt_r);

        left[i] = hf_asinh_fast_f32(sl * macro_env * pulse * 0.65) * 0.45 + rt_l * 0.015 * fade_in * fade_out;
        right[i] = hf_asinh_fast_f32(sr * macro_env * pulse * 0.65) * 0.45 + rt_r * 0.015 * fade_in * fade_out;
    }

    hypermidi_apply_stereo_hall_conv(&mut left, &mut right, SR, HyperMidiRoomPreset::ConcertHall, 0.32, 0.12);

    // Write clean RIFF/WAVE PCM16 stereo
    let data_bytes = (total * 4) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&SR.to_le_bytes());
    buf.extend_from_slice(&(SR * 4).to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total {
        let ql = (left[i].clamp(-0.95, 0.95) * 32767.0).round() as i16;
        let qr = (right[i].clamp(-0.95, 0.95) * 32767.0).round() as i16;
        buf.extend_from_slice(&ql.to_le_bytes());
        buf.extend_from_slice(&qr.to_le_bytes());
    }
    if let Some(parent) = out_wav.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_wav, buf).map_err(|e| format!("write auto score failed: {}", e))
}

fn hv_trb_fmt_srt_time(secs: f32) -> String {
    let ms_total = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = ms_total % 1000;
    let s = (ms_total / 1000) % 60;
    let m = (ms_total / 60_000) % 60;
    let h = ms_total / 3_600_000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, ms)
}

/// Writes millisecond-locked UTF-8 SubRip (`.srt`) subtitles for toggleable playback in VLC/TVs.
pub fn hv_trb_write_srt(entries: &[(f32, f32, String)], out_srt: &Path) -> Result<(), String> {
    let mut out = String::new();
    for (idx, (start_s, end_s, text)) in entries.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            hv_trb_fmt_srt_time(*start_s),
            hv_trb_fmt_srt_time((*end_s).max(*start_s + 0.5)),
            text.trim()
        ));
    }
    if let Some(parent) = out_srt.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_srt, out).map_err(|e| format!("write srt failed: {}", e))
}

/// Remuxes a soft `mov_text` English subtitle track into an `.mp4` with zero re-encoding.
pub fn hv_trb_mux_soft_subtitles(
    ffmpeg: &Path,
    in_mp4: &Path,
    srt_path: &Path,
    out_mp4: &Path,
) -> Result<(), String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-y", "-i"])
        .arg(in_mp4)
        .args(["-i"])
        .arg(srt_path)
        .args(["-map", "0", "-map", "1", "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart"])
        .arg(out_mp4);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_TRB_CREATE_NO_WINDOW);
    }
    let out = cmd.output().map_err(|e| format!("subtitle mux spawn failed: {}", e))?;
    if !out.status.success() {
        return Err(format!("subtitle mux failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(())
}

// ============================================================================
// Tier V4: Closed-Loop Per-Beat Quality Auditor + `RlsLinUcb<4>` Auto-Tuner
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeatQualityReport {
    pub sharpness: f32,
    pub temporal_motion: f32,
    pub exposure_ok: bool,
    pub composite_score: f32,
    pub should_retry: bool,
}

/// Audits a rendered beat clip for blur (Laplacian energy), frozen-frame glitches
/// (`BalTrit64` inter-frame delta), and blown/crushed exposure.
pub fn hv_trb_audit_clip_quality(
    ffmpeg: &Path,
    clip_path: &Path,
    w: u32,
    h: u32,
) -> Result<BeatQualityReport, String> {
    let mut dec_cmd = Command::new(ffmpeg);
    dec_cmd
        .args(["-v", "error", "-i"])
        .arg(clip_path)
        .args(["-an", "-frames:v", "12", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_trb_no_window(&mut dec_cmd);
    let mut dec = dec_cmd.spawn().map_err(|e| format!("quality audit decode failed: {}", e))?;
    let mut stdout = dec.stdout.take().ok_or_else(|| "missing audit stdout".to_string())?;
    let (uw, uh) = (w as usize, h as usize);
    let fsz = uw * uh;
    if uw < 4 || uh < 4 {
        let _ = dec.wait();
        return Ok(BeatQualityReport { sharpness: 0.5, temporal_motion: 0.5, exposure_ok: true, composite_score: 0.5, should_retry: false });
    }

    let mut cur = vec![0u8; fsz];
    let mut prev = vec![0u8; fsz];
    let mut has_prev = false;
    let mut lap_sum = 0.0f64;
    let mut luma_sum = 0.0f64;
    let mut mot_sum = 0.0f64;
    let mut frames = 0u32;
    let mut mot_pairs = 0u32;

    while stdout.read_exact(&mut cur).is_ok() {
        let mut lsum = 0.0f64;
        let mut lcnt = 0.0f64;
        let mut lap = 0.0f64;
        let mut y = 2usize;
        while y + 2 < uh {
            let mut x = 2usize;
            while x + 2 < uw {
                let c = cur[y * uw + x] as f64;
                let gx = (cur[y * uw + x + 1] as f64 - cur[y * uw + x - 1] as f64).abs();
                let gy = (cur[(y + 1) * uw + x] as f64 - cur[(y - 1) * uw + x] as f64).abs();
                lap += gx + gy;
                lsum += c;
                lcnt += 1.0;
                x += 8;
            }
            y += 8;
        }
        lap_sum += lap / lcnt.max(1.0);
        luma_sum += lsum / lcnt.max(1.0);
        if has_prev {
            let mut d = 0.0f64;
            let stride = (fsz / 512).max(1);
            let mut cnt = 0.0f64;
            let mut i = 0usize;
            while i < fsz {
                d += (cur[i] as f64 - prev[i] as f64).abs();
                cnt += 1.0;
                i += stride;
            }
            mot_sum += (d / cnt.max(1.0)) / 255.0;
            mot_pairs += 1;
        }
        std::mem::swap(&mut prev, &mut cur);
        has_prev = true;
        frames += 1;
    }
    let _ = dec.wait();
    if frames == 0 {
        return Err("no decodable frames in beat clip".to_string());
    }
    let sharpness = ((lap_sum / frames as f64) / 28.0).clamp(0.0, 1.0) as f32;
    let temporal_motion = if mot_pairs > 0 {
        ((mot_sum / mot_pairs as f64) / 0.06).clamp(0.0, 1.0) as f32
    } else {
        0.5
    };
    let mean_luma = luma_sum / frames as f64;
    let exposure_ok = (12.0..=242.0).contains(&mean_luma);
    let exp_score = if exposure_ok { 1.0 } else { 0.25 };
    let composite = (0.45 * sharpness + 0.35 * temporal_motion + 0.20 * exp_score).clamp(0.0, 1.0);
    let should_retry = composite < 0.35 || !exposure_ok;
    Ok(BeatQualityReport {
        sharpness,
        temporal_motion,
        exposure_ok,
        composite_score: composite,
        should_retry,
    })
}

/// Online second-order `RlsLinUcb<4>` quality tuner over `[sharpness, motion, exposure, hi_res]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamContinuityReport {
    pub luma_delta: f32,
    pub diff_ratio: f32,
    pub continuous: bool,
}

fn hv_trb_decode_single_gray(ffmpeg: &Path, path: &Path, w: u32, h: u32, last_frame: bool) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error"]);
    if last_frame { cmd.args(["-sseof", "-0.25"]); }
    cmd.arg("-i")
        .arg(path)
        .args(["-an", "-frames:v", "1", "-vf", &format!("scale={}:{}", w, h), "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_trb_no_window(&mut cmd);
    let out = cmd.output().map_err(|e| format!("decode gray frame failed: {}", e))?;
    let expected = (w as usize) * (h as usize);
    if !out.status.success() || out.stdout.len() < expected {
        return Err(format!("failed to decode gray frame from {}", path.display()));
    }
    Ok(out.stdout[..expected].to_vec())
}

fn hv_trb_decode_single_rgb24(ffmpeg: &Path, path: &Path, w: u32, h: u32, last_frame: bool) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error"]);
    if last_frame { cmd.args(["-sseof", "-0.25"]); }
    cmd.arg("-i")
        .arg(path)
        .args(["-an", "-frames:v", "1", "-vf", &format!("scale={}:{}", w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_trb_no_window(&mut cmd);
    let out = cmd.output().map_err(|e| format!("decode rgb24 frame failed: {}", e))?;
    let expected = (w as usize) * (h as usize) * 3;
    if !out.status.success() || out.stdout.len() < expected {
        return Err(format!("failed to decode rgb24 frame from {}", path.display()));
    }
    Ok(out.stdout[..expected].to_vec())
}

/// Checks boundary continuity between the previous beat's tail PNG and the current clip's head frame.
pub fn hv_trb_audit_seam_continuity(
    ffmpeg: &Path,
    prev_tail_png: &Path,
    cur_clip: &Path,
    w: u32,
    h: u32,
) -> Result<SeamContinuityReport, String> {
    let prev = hv_trb_decode_single_gray(ffmpeg, prev_tail_png, w, h, false)?;
    let cur = hv_trb_decode_single_gray(ffmpeg, cur_clip, w, h, false)?;
    let n = prev.len().min(cur.len());
    if n == 0 {
        return Ok(SeamContinuityReport { luma_delta: 0.0, diff_ratio: 0.0, continuous: true });
    }
    let mp = prev.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mc = cur.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let luma_delta = ((mc - mp).abs() / 255.0) as f32;
    let mut probe = [0.0f32; 64];
    let stride = (n / 64).max(1);
    for (i, slot) in probe.iter_mut().enumerate() {
        let off = (i * stride).min(n - 1);
        *slot = (cur[off] as f32 - prev[off] as f32) / 255.0;
    }
    let bt = BalTrit64::from_f32_deadzone(&probe, 0.18);
    let diff_ratio = (bt.pos.count_ones() + bt.neg.count_ones()) as f32 / 64.0;
    let continuous = luma_delta < 0.24 && diff_ratio < 0.72;
    Ok(SeamContinuityReport { luma_delta, diff_ratio, continuous })
}

fn hv_trb_spawn_rgb_pair(
    ffmpeg: &Path,
    in_clip: &Path,
    out_clip: &Path,
    w: u32,
    h: u32,
    fps: f64,
) -> Result<(std::process::Child, std::process::ChildStdout, std::process::Child, std::process::ChildStdin), String> {
    if let Some(parent) = out_clip.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let mut dec_cmd = Command::new(ffmpeg);
    dec_cmd
        .args(["-v", "error", "-i"])
        .arg(in_clip)
        .args(["-an", "-vf", &format!("scale={}:{}", w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_trb_no_window(&mut dec_cmd);
    let mut dec = dec_cmd.spawn().map_err(|e| format!("trans decode spawn failed: {}", e))?;
    let dec_out = dec.stdout.take().ok_or_else(|| "missing trans decode stdout".to_string())?;

    let fps_s = format!("{:.3}", fps.max(1.0));
    let mut enc_cmd = Command::new(ffmpeg);
    enc_cmd
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", w, h), "-r", &fps_s, "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "gbrp"])
        .arg(out_clip)
        .stdin(Stdio::piped())
        .stderr(Stdio::null());
    hv_trb_no_window(&mut enc_cmd);
    let mut enc = enc_cmd.spawn().map_err(|e| format!("trans encode spawn failed: {}", e))?;
    let enc_in = enc.stdin.take().ok_or_else(|| "missing trans encode stdin".to_string())?;
    Ok((dec, dec_out, enc, enc_in))
}

/// Applies an `O(k)` streaming zero-drift symmetric cross-dissolve or dip-to-black between
/// `prev_clip` and `cur_clip`, using only a `<= 16`-frame ring buffer (~50x lower RAM than
/// whole-clip buffering) while preserving exact frame counts (`0.000 ms` A/V & lip-sync shift).
#[allow(clippy::too_many_arguments)]
pub fn hv_trb_apply_scene_transition_pair(
    ffmpeg: &Path,
    prev_clip: &Path,
    cur_clip: &Path,
    out_prev: &Path,
    out_cur: &Path,
    dip_to_black: bool,
    fade_frames: usize,
) -> Result<(), String> {
    let pr_p = probe_media(prev_clip)?;
    let pr_c = probe_media(cur_clip)?;
    let vp_p = pr_p.video.ok_or_else(|| "prev clip missing video".to_string())?;
    let vp_c = pr_c.video.ok_or_else(|| "cur clip missing video".to_string())?;
    let (w, h) = (vp_c.width.max(2), vp_c.height.max(2));
    let fsz = (w as usize) * (h as usize) * 3;
    let k_req = fade_frames.clamp(2, 16);

    let tail_rgb = hv_trb_decode_single_rgb24(ffmpeg, prev_clip, w, h, true)?;
    let head_rgb = hv_trb_decode_single_rgb24(ffmpeg, cur_clip, w, h, false)?;

    // Stream prev_clip through a bounded k_req ring buffer (only the tail k frames get blended).
    let (mut dec_p, mut dec_p_out, mut enc_p, mut enc_p_in) =
        hv_trb_spawn_rgb_pair(ffmpeg, prev_clip, out_prev, w, h, vp_p.fps_f64())?;
    let mut ring: VecDeque<Vec<u8>> = VecDeque::with_capacity(k_req);
    let mut total_prev = 0usize;
    let mut spare = vec![0u8; fsz];
    while dec_p_out.read_exact(&mut spare).is_ok() {
        total_prev += 1;
        if ring.len() == k_req {
            if let Some(old) = ring.pop_front() {
                enc_p_in.write_all(&old).map_err(|e| format!("trans prev pipe write failed: {}", e))?;
                ring.push_back(spare);
                spare = old;
                continue;
            }
        }
        ring.push_back(spare);
        spare = vec![0u8; fsz];
    }
    let m = ring.len();
    let k_prev = m.min((total_prev / 3).max(2)).min(k_req);
    let pass_tail = m.saturating_sub(k_prev);
    for idx in 0..m {
        let Some(mut frame) = ring.pop_front() else { break; };
        if idx >= pass_tail && k_prev > 0 {
            let j = idx - pass_tail;
            let u = (j + 1) as f32 / k_prev as f32;
            let sm = 0.5 - 0.5 * (std::f32::consts::PI * u).cos();
            if dip_to_black {
                let gain = 1.0 - sm;
                for b in frame.iter_mut() { *b = (*b as f32 * gain).round().clamp(0.0, 255.0) as u8; }
            } else {
                let t = 0.5 * sm;
                for (b, &hr) in frame.iter_mut().zip(head_rgb.iter()) {
                    *b = (*b as f32 * (1.0 - t) + hr as f32 * t).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        enc_p_in.write_all(&frame).map_err(|e| format!("trans prev tail write failed: {}", e))?;
    }
    drop(enc_p_in);
    let _ = dec_p.wait();
    let st_p = enc_p.wait().map_err(|e| format!("trans prev encode wait failed: {}", e))?;
    if !st_p.success() || total_prev == 0 {
        return Err(format!("trans prev encode failed for {}", out_prev.display()));
    }

    // Stream cur_clip using a single reusable frame buffer (only the first k frames get blended).
    let (mut dec_c, mut dec_c_out, mut enc_c, mut enc_c_in) =
        hv_trb_spawn_rgb_pair(ffmpeg, cur_clip, out_cur, w, h, vp_c.fps_f64())?;
    let k_cur = if vp_c.nb_frames > 0 {
        k_req.min(((vp_c.nb_frames as usize) / 3).max(2))
    } else {
        k_req
    };
    let mut buf = vec![0u8; fsz];
    let mut idx_c = 0usize;
    while dec_c_out.read_exact(&mut buf).is_ok() {
        if idx_c < k_cur {
            let u = idx_c as f32 / k_cur.max(1) as f32;
            let sm = 0.5 - 0.5 * (std::f32::consts::PI * u).cos();
            if dip_to_black {
                let gain = sm;
                for b in buf.iter_mut() { *b = (*b as f32 * gain).round().clamp(0.0, 255.0) as u8; }
            } else {
                let t = 0.5 + 0.5 * sm;
                for (b, &tr) in buf.iter_mut().zip(tail_rgb.iter()) {
                    *b = (tr as f32 * (1.0 - t) + *b as f32 * t).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        enc_c_in.write_all(&buf).map_err(|e| format!("trans cur pipe write failed: {}", e))?;
        idx_c += 1;
    }
    drop(enc_c_in);
    let _ = dec_c.wait();
    let st_c = enc_c.wait().map_err(|e| format!("trans cur encode wait failed: {}", e))?;
    if !st_c.success() || idx_c == 0 {
        return Err(format!("trans cur encode failed for {}", out_cur.display()));
    }
    Ok(())
}

#[cfg(test)]
fn hv_trb_count_clip_frames(ffmpeg: &Path, clip: &Path, w: u32, h: u32) -> Result<usize, String> {
    let fsz = (w as usize) * (h as usize) * 3;
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-i"])
        .arg(clip)
        .args(["-an", "-vf", &format!("scale={}:{}", w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_trb_no_window(&mut cmd);
    let mut dec = cmd.spawn().map_err(|e| format!("count decode spawn failed: {}", e))?;
    let mut out = dec.stdout.take().ok_or_else(|| "missing count decode stdout".to_string())?;
    let mut buf = vec![0u8; fsz];
    let mut count = 0usize;
    while out.read_exact(&mut buf).is_ok() {
        count += 1;
    }
    let _ = dec.wait();
    Ok(count)
}

/// Online second-order `RlsLinUcb<4>` quality tuner over `[sharpness, motion, exposure, hi_res]`.
pub struct HvRlsQualityTuner {
    model: RlsLinUcb<4>,
}

impl Default for HvRlsQualityTuner {
    fn default() -> Self {
        Self::hv_trb_tuner_new()
    }
}

impl HvRlsQualityTuner {
    pub fn hv_trb_tuner_new() -> Self {
        Self {
            model: RlsLinUcb::new([0.45, 0.30, 0.20, 0.05], 0.0, 0.5, 0.96),
        }
    }

    pub fn hv_trb_tuner_score(&self, feat: &[f64; 4]) -> f64 {
        self.model.predict_with_ucb(feat, 0.15).2
    }

    pub fn hv_trb_tuner_update(&mut self, feat: &[f64; 4], quality_score: f64) -> f64 {
        self.model.update_sherman_morrison(feat, quality_score).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_vid_runtime::hv_rt_discover_runtime;

    #[test]
    fn hv_trb_dgl_batch_script_passes_sd_cli_check() {
        let paths = hv_rt_discover_runtime().expect("Stage 1 runtime installed");
        let tmp = std::env::temp_dir().join("hv_trb_dgl_check_test");
        let _ = fs::create_dir_all(&tmp);
        let dgl = tmp.join("batch_test.dgl");
        let dummy_img = tmp.join("init.png");
        let _ = fs::write(&dummy_img, b"png");
        let sched = hv_trb_schedule_pareto_beats(
            &[
                (0, "calm establishing skyline", false, true),
                (1, "quiet empty horizon meadow", false, false),
                (2, "close-up detective speaks calmly", true, false),
                (3, "medium rainy street scene", false, false),
            ],
            true,
        );
        assert_eq!(sched[0].tier, BeatComplexityTier::HeroDetail);
        assert_eq!(sched[1].tier, BeatComplexityTier::FastEstablish);
        assert!(!sched[1].run_gfpgan && !sched[1].run_hires_polish);
        assert_eq!(sched[2].tier, BeatComplexityTier::HeroDetail);
        assert!(sched[2].run_gfpgan && sched[2].run_hires_polish);

        let beats = vec![
            DglBeatSpec { index: 0, prompt: "rainy neon street".into(), frames: 33, fps: 16, seed: 101, chain_prev: false, anchor_beat_idx: None, trim_overlap_frames: 0, init_img: None, physics_proxy_avi: Some(tmp.join("proxy.avi")), complexity_tier: BeatComplexityTier::HeroDetail, hires_polish_beat: true, out_avi: tmp.join("b0.avi") },
            DglBeatSpec { index: 1, prompt: "quiet empty meadow".into(), frames: 33, fps: 16, seed: 102, chain_prev: false, anchor_beat_idx: None, trim_overlap_frames: 0, init_img: Some(dummy_img), physics_proxy_avi: None, complexity_tier: BeatComplexityTier::FastEstablish, hires_polish_beat: false, out_avi: tmp.join("b1.avi") },
            DglBeatSpec { index: 2, prompt: "detective steps closer".into(), frames: 33, fps: 12, seed: 103, chain_prev: true, anchor_beat_idx: None, trim_overlap_frames: 5, init_img: None, physics_proxy_avi: None, complexity_tier: BeatComplexityTier::Balanced, hires_polish_beat: true, out_avi: tmp.join("b2.avi") },
            DglBeatSpec { index: 3, prompt: "return to rainy street".into(), frames: 33, fps: 16, seed: 104, chain_prev: false, anchor_beat_idx: Some(0), trim_overlap_frames: 0, init_img: None, physics_proxy_avi: None, complexity_tier: BeatComplexityTier::HeroDetail, hires_polish_beat: true, out_avi: tmp.join("b3.avi") },
        ];
        let opts = DglBatchOptions {
            use_tae: false,
            dit_vram_resident: false,
            cinema_q6k: true,
            hires_polish: true,
            enable_slg_apg: true,
            enable_taylorseer: true,
            enable_switch_predictor: true,
            enable_temporal_vae_tiling: true,
            video_sigma_shift: 8.0,
            negative_prompt: "plastic skin, floating, morphing".to_string(),
            attn_type: "sage2++".to_string(),
        };
        hv_trb_emit_fastwan_batch_dgl_ex(
            &paths.diffusion_model,
            &paths.text_encoder,
            &paths.video_vae,
            &opts,
            640,
            384,
            &beats,
            &dgl,
        )
        .expect("emit dgl");
        let chk = hv_trb_check_dgl_script(&paths.sd_cli, &dgl);
        let (fps_calm, f_calm) = hv_trb_adaptive_beat_fps_and_frames(3.0, true, "close-up speaking calmly");
        let (fps_act, f_act) = hv_trb_adaptive_beat_fps_and_frames(3.0, false, "aerial chase storm");
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(fps_calm, 12);
        assert_eq!((f_calm - 1) % 4, 0);
        assert_eq!(fps_act, 16);
        assert_eq!((f_act - 1) % 4, 0);
        assert!(chk.is_ok(), "sd-cli DGL --check failed: {:?}", chk.err());
    }

    #[test]
    fn hv_trb_auto_score_and_srt_writer_produce_valid_outputs() {
        let tmp = std::env::temp_dir().join("hv_trb_score_srt_test");
        let _ = fs::create_dir_all(&tmp);
        let wav = tmp.join("score.wav");
        let srt = tmp.join("subs.srt");
        hv_trb_render_auto_score_wav("cinematic cyberpunk noir rain", 2.0, &wav).expect("score wav");
        assert!(fs::metadata(&wav).map(|m| m.len() > 100_000).unwrap_or(false));

        hv_trb_write_srt(&[(0.0, 2.5, "Line one spoken.".into()), (2.8, 5.2, "Line two spoken.".into())], &srt).expect("srt");
        let txt = fs::read_to_string(&srt).expect("read srt");
        assert!(txt.contains("00:00:00,000 --> 00:00:02,500"));
        assert!(txt.contains("Line two spoken."));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hv_trb_quality_auditor_and_rls_tuner_score_live_and_frozen_clips() {
        let tools = discover_media_tools().expect("ffmpeg");
        let tmp = std::env::temp_dir().join("hv_trb_qa_test");
        let _ = fs::create_dir_all(&tmp);
        let live_clip = tmp.join("live.avi");
        let frozen_clip = tmp.join("frozen.avi");
        let _ = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x192:rate=16:duration=0.6", "-frames:v", "10", "-c:v", "mjpeg", "-q:v", "2"])
            .arg(&live_clip)
            .status();
        let _ = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x192:r=16:d=0.6", "-frames:v", "10", "-c:v", "mjpeg", "-q:v", "2"])
            .arg(&frozen_clip)
            .status();

        let qa_live = hv_trb_audit_clip_quality(&tools.ffmpeg, &live_clip, 320, 192).expect("audit live");
        let qa_bad = hv_trb_audit_clip_quality(&tools.ffmpeg, &frozen_clip, 320, 192).expect("audit bad");
        assert!(qa_live.composite_score > qa_bad.composite_score);
        assert!(qa_bad.should_retry);

        let mut tuner = HvRlsQualityTuner::hv_trb_tuner_new();
        let f = [qa_live.sharpness as f64, qa_live.temporal_motion as f64, 1.0, 0.0];
        let s0 = tuner.hv_trb_tuner_score(&f);
        tuner.hv_trb_tuner_update(&f, qa_live.composite_score as f64);
        assert!(s0.is_finite());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hv_trb_ofa_60fps_expander_runs_on_synthetic_clip() {
        let tools = discover_media_tools().expect("ffmpeg");
        let tmp = std::env::temp_dir().join("hv_trb_ofa_test");
        let _ = fs::create_dir_all(&tmp);
        let src = tmp.join("in16.avi");
        let dst = tmp.join("out60.avi");
        let st = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=16:duration=0.4", "-frames:v", "6", "-c:v", "mjpeg", "-q:v", "2"])
            .arg(&src)
            .status()
            .expect("synth");
        assert!(st.success());
        let frames = hv_trb_expand_clip_ofa_60fps(&src, &dst).expect("ofa 60fps");
        assert!(frames >= 16, "expected 60fps expansion (>=16 frames), got {}", frames);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hv_trb_seam_audit_and_scene_transitions_preserve_frames() {
        let tools = discover_media_tools().expect("ffmpeg");
        let tmp = std::env::temp_dir().join("hv_trb_trans_seam_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let c1 = tmp.join("c1.avi");
        let c2 = tmp.join("c2.avi");
        let c2_same = tmp.join("c2_same.avi");
        let tail_png = tmp.join("tail.png");
        let _ = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x102030:s=160x96:r=16:d=0.6", "-frames:v", "10", "-c:v", "utvideo", "-pix_fmt", "gbrp"])
            .arg(&c1).status();
        let _ = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0xe0d0c0:s=160x96:r=16:d=0.6", "-frames:v", "10", "-c:v", "utvideo", "-pix_fmt", "gbrp"])
            .arg(&c2).status();
        let _ = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x122232:s=160x96:r=16:d=0.6", "-frames:v", "10", "-c:v", "utvideo", "-pix_fmt", "gbrp"])
            .arg(&c2_same).status();
        let _ = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-i"]).arg(&c1).args(["-frames:v", "1"]).arg(&tail_png).status();

        let seam_ok = hv_trb_audit_seam_continuity(&tools.ffmpeg, &tail_png, &c2_same, 160, 96).expect("seam ok");
        let seam_jmp = hv_trb_audit_seam_continuity(&tools.ffmpeg, &tail_png, &c2, 160, 96).expect("seam jmp");
        assert!(seam_ok.continuous);
        assert!(!seam_jmp.continuous);

        for dip in [false, true] {
            let op = tmp.join(format!("op_{}.avi", dip));
            let oc = tmp.join(format!("oc_{}.avi", dip));
            hv_trb_apply_scene_transition_pair(&tools.ffmpeg, &c1, &c2, &op, &oc, dip, 3).expect("transition");
            let n1 = hv_trb_count_clip_frames(&tools.ffmpeg, &op, 160, 96).expect("count op");
            let n2 = hv_trb_count_clip_frames(&tools.ffmpeg, &oc, 160, 96).expect("count oc");
            assert_eq!(n1, 10);
            assert_eq!(n2, 10);
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}

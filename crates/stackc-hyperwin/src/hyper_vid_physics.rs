//! Hyper Video Physics & Cinema Look — Realism (`R1–R4`) & Physics (`1–4`) Leaf Module:
//! - `CinemaLookPreset`: Optical/artistic look grammar + `O(1)` streaming film-finishing pass
//!   (`asinh` Kodak filmic S-curve, warm specular halation, optical vignette, midtone film grain).
//! - `PhysicsMode`: `VerifySlg` (SLG/APG + `video_sigma_shift` + `HyperSAT` verifier), `Sim3dProxy`
//!   (adds fast native 3D Newtonian motion proxy V2V prior), and `Off`.
//! - Closed-loop block-flow optical verifier + `CdclSolver` (`HyperSAT`) physics gate.
//! - Hero-anchor `BalTrit64` + color anti-drift checker.
//!
//! Compact leaf module (`fan_out = 4` -> `stackc::altbt_swar`, `stackc::hyperfocal`,
//! `stackc::hypersat`, `crate::hyper_conv_media`; `cycles = 0`, zero external crates,
//! zero `.unwrap()` outside `#[cfg(test)]`).

use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use stackc::altbt_swar::BalTrit64;
use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::hypersat::{enc_lit, CdclSolver};

use crate::hyper_conv_media::probe_media;

#[cfg(windows)]
const HV_PHYS_CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn hv_phys_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_PHYS_CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CinemaLookPreset {
    #[default]
    Film35mm,
    PhotorealRaw,
    NoirAnamorphic,
    OilPainterly,
    StudioAnime,
    Natural,
}

impl CinemaLookPreset {
    pub fn hv_phys_look_next(self) -> Self {
        match self {
            Self::Film35mm => Self::PhotorealRaw,
            Self::PhotorealRaw => Self::NoirAnamorphic,
            Self::NoirAnamorphic => Self::OilPainterly,
            Self::OilPainterly => Self::StudioAnime,
            Self::StudioAnime => Self::Natural,
            Self::Natural => Self::Film35mm,
        }
    }

    pub fn hv_phys_look_label(self) -> &'static str {
        match self {
            Self::Film35mm => "35MM FILM",
            Self::PhotorealRaw => "PHOTOREAL",
            Self::NoirAnamorphic => "NOIR ANAM",
            Self::OilPainterly => "OIL PAINT",
            Self::StudioAnime => "ANIME",
            Self::Natural => "NATURAL",
        }
    }

    pub fn hv_phys_look_cli_tag(self) -> &'static str {
        match self {
            Self::Film35mm => "film35",
            Self::PhotorealRaw => "raw",
            Self::NoirAnamorphic => "noir",
            Self::OilPainterly => "oil",
            Self::StudioAnime => "anime",
            Self::Natural => "natural",
        }
    }

    pub fn hv_phys_look_from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "raw" | "photoreal" | "real" => Self::PhotorealRaw,
            "noir" | "anamorphic" => Self::NoirAnamorphic,
            "oil" | "painterly" | "painting" => Self::OilPainterly,
            "anime" | "cel" | "ghibli" => Self::StudioAnime,
            "natural" | "none" | "clean" => Self::Natural,
            _ => Self::Film35mm,
        }
    }

    pub fn hv_phys_look_prompt_cue(self) -> &'static str {
        match self {
            Self::Film35mm => "35mm Kodak Vision3 500T film, shallow depth of field, natural skin texture, practical lighting, organic film grain",
            Self::PhotorealRaw => "raw live-action cinematography, 50mm prime lens, physically accurate reflections, natural pores and fabric weave, subtle HDR contrast",
            Self::NoirAnamorphic => "anamorphic cinema lens, moody chiaroscuro lighting, rich deep shadows, subtle cyan-amber split tone, wet specular reflections",
            Self::OilPainterly => "expressive cinematic oil painting in motion, rich impasto brushwork, harmonious golden glazing, painterly depth, classical chiaroscuro",
            Self::StudioAnime => "high-budget theatrical hand-drawn anime film, crisp linework, painted gouache backgrounds, expressive cinematic lighting",
            Self::Natural => "",
        }
    }

    pub fn hv_phys_gpu_finish_params(self) -> GpuFilmFinishParams {
        match self {
            Self::Film35mm => GpuFilmFinishParams { film_contrast: 1.12, grain_amp: 3.6 / 255.0, vig_str: 0.14, hal_str: 0.08, warm_u_bias: -1.8, warm_v_bias: 2.4, enabled: true },
            Self::PhotorealRaw => GpuFilmFinishParams { film_contrast: 1.06, grain_amp: 1.8 / 255.0, vig_str: 0.06, hal_str: 0.03, warm_u_bias: -0.4, warm_v_bias: 0.6, enabled: true },
            Self::NoirAnamorphic => GpuFilmFinishParams { film_contrast: 1.26, grain_amp: 4.2 / 255.0, vig_str: 0.24, hal_str: 0.10, warm_u_bias: 2.8, warm_v_bias: -1.8, enabled: true },
            Self::OilPainterly => GpuFilmFinishParams { film_contrast: 1.15, grain_amp: 1.2 / 255.0, vig_str: 0.10, hal_str: 0.09, warm_u_bias: -2.6, warm_v_bias: 3.2, enabled: true },
            Self::StudioAnime => GpuFilmFinishParams { film_contrast: 1.14, grain_amp: 0.0, vig_str: 0.05, hal_str: 0.05, warm_u_bias: 0.4, warm_v_bias: 0.8, enabled: true },
            Self::Natural => GpuFilmFinishParams::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuFilmFinishParams {
    pub film_contrast: f32,
    pub grain_amp: f32,
    pub vig_str: f32,
    pub hal_str: f32,
    pub warm_u_bias: f32,
    pub warm_v_bias: f32,
    pub enabled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuColorLockParams {
    pub gain_r: f32,
    pub gain_g: f32,
    pub gain_b: f32,
    pub cont_r: f32,
    pub cont_g: f32,
    pub cont_b: f32,
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
    pub enabled: bool,
}

impl Default for GpuColorLockParams {
    fn default() -> Self {
        Self {
            gain_r: 1.0, gain_g: 1.0, gain_b: 1.0,
            cont_r: 1.0, cont_g: 1.0, cont_b: 1.0,
            mean_r: 128.0, mean_g: 128.0, mean_b: 128.0,
            enabled: false,
        }
    }
}

/// Computes exact `C^2` `asinh`-clamped RGB gain & contrast parameters for fused GPU color-lock.
pub fn hv_phys_compute_asinh_color_lock_params(
    cur_mean: [f32; 3],
    cur_std: [f32; 3],
    anchor_mean: [f32; 3],
    anchor_std: [f32; 3],
    strength: f32,
) -> GpuColorLockParams {
    let cur_luma = 0.2126 * cur_mean[0] + 0.7152 * cur_mean[1] + 0.0722 * cur_mean[2];
    let anc_luma = 0.2126 * anchor_mean[0] + 0.7152 * anchor_mean[1] + 0.0722 * anchor_mean[2];
    if cur_luma < 4.0 || anc_luma < 4.0 || strength <= 0.001 {
        return GpuColorLockParams::default();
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
    GpuColorLockParams {
        gain_r: clamp_gain(anchor_mean[0], cur_mean[0]),
        gain_g: clamp_gain(anchor_mean[1], cur_mean[1]),
        gain_b: clamp_gain(anchor_mean[2], cur_mean[2]),
        cont_r: clamp_contrast(anchor_std[0], cur_std[0]),
        cont_g: clamp_contrast(anchor_std[1], cur_std[1]),
        cont_b: clamp_contrast(anchor_std[2], cur_std[2]),
        mean_r: cur_mean[0],
        mean_g: cur_mean[1],
        mean_b: cur_mean[2],
        enabled: true,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhysicsMode {
    #[default]
    VerifySlg,
    Sim3dProxy,
    Off,
}

impl PhysicsMode {
    pub fn hv_phys_mode_next(self) -> Self {
        match self {
            Self::VerifySlg => Self::Sim3dProxy,
            Self::Sim3dProxy => Self::Off,
            Self::Off => Self::VerifySlg,
        }
    }

    pub fn hv_phys_mode_label(self) -> &'static str {
        match self {
            Self::VerifySlg => "VERIFY+SLG",
            Self::Sim3dProxy => "3D SIM+SLG",
            Self::Off => "OFF",
        }
    }

    pub fn hv_phys_mode_cli_tag(self) -> &'static str {
        match self {
            Self::VerifySlg => "verify",
            Self::Sim3dProxy => "sim3d",
            Self::Off => "off",
        }
    }

    pub fn hv_phys_mode_from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "sim3d" | "sim" | "proxy" | "3d" => Self::Sim3dProxy,
            "off" | "none" | "disabled" => Self::Off,
            _ => Self::VerifySlg,
        }
    }
}

/// Builds a tailored anti-artifact + anti-physics-violation negative prompt.
pub fn hv_phys_negative_prompt(look: CinemaLookPreset, physics_on: bool) -> String {
    let base = match look {
        CinemaLookPreset::StudioAnime => "3d cgi, photoreal plastic, blurry, extra fingers, deformed face, flickering, watermark, text",
        CinemaLookPreset::OilPainterly => "3d render, plastic sheen, flat digital, extra fingers, deformed face, blurry, flickering, watermark",
        _ => "plastic skin, waxy, oversaturated, cgi sheen, extra fingers, deformed face, blurry, flickering, low quality, watermark",
    };
    if physics_on {
        format!(
            "{}, floating, anti-gravity, morphing, melting, teleporting, intersecting objects, rubbery limbs, backward rain, impossible perspective",
            base
        )
    } else {
        base.to_string()
    }
}

/// Returns concise grounded physical contact/force cues matching the scene action.
pub fn hv_phys_ground_prompt_cue(prompt: &str, physics_on: bool) -> &'static str {
    if !physics_on {
        return "";
    }
    let low = prompt.to_ascii_lowercase();
    if ["rain", "snow", "fall", "drop", "pour", "waterfall"].iter().any(|k| low.contains(k)) {
        "realistic downward gravity, coherent wind vector, grounded splashes and wet contact shadows"
    } else if ["smoke", "fire", "steam", "mist", "cloud", "flame"].iter().any(|k| low.contains(k)) {
        "natural upward buoyancy plume, gentle swirling fluid drag, single consistent light direction"
    } else if ["walk", "run", "step", "person", "knight", "detective", "dance", "stride"].iter().any(|k| low.contains(k)) {
        "solid ground contact shadows, realistic body weight and inertia, single consistent key light"
    } else {
        "consistent light direction, natural gravity, solid rigid perspective and grounded contact shadows"
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsAuditReport {
    pub max_jerk: f32,
    pub mass_drift: f32,
    pub rigidity_err: f32,
    pub gravity_ok: bool,
    pub sat_passed: bool,
    pub score: f32,
    pub should_retry: bool,
}

fn hv_phys_decode_gray_frames(ffmpeg: &Path, path: &Path, w: u32, h: u32, max_frames: usize) -> Result<Vec<Vec<u8>>, String> {
    let fsz = (w as usize) * (h as usize);
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-v", "error", "-i",
    ])
    .arg(path)
    .args([
        "-an", "-frames:v", &max_frames.max(1).to_string(),
        "-vf", &format!("scale={}:{}", w, h),
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    hv_phys_no_window(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("phys decode spawn failed: {}", e))?;
    let mut out = child.stdout.take().ok_or_else(|| "missing phys decode stdout".to_string())?;
    let mut frames = Vec::new();
    while frames.len() < max_frames {
        let mut buf = vec![0u8; fsz];
        if out.read_exact(&mut buf).is_err() {
            break;
        }
        frames.push(buf);
    }
    let _ = child.wait();
    if frames.is_empty() {
        return Err(format!("no frames decoded from {}", path.display()));
    }
    Ok(frames)
}

fn hv_phys_block_sad_flow(prev: &[u8], cur: &[u8], w: usize, h: usize) -> Vec<(f32, f32)> {
    const GW: usize = 4;
    const GH: usize = 4;
    const SR: isize = 4;
    let bw = (w / GW).max(12);
    let bh = (h / GH).max(12);
    let mut vecs = Vec::with_capacity(GW * GH);
    for gy in 0..GH {
        for gx in 0..GW {
            let x0 = (gx * w / GW + 4).min(w.saturating_sub(bw));
            let y0 = (gy * h / GH + 4).min(h.saturating_sub(bh));
            // Compute block variance first so flat textureless regions abstain to (0, 0).
            let (mut s1, mut s2, mut sc) = (0.0f64, 0.0f64, 0.0f64);
            let mut vy = 2usize;
            while vy + 2 < bh - 4 {
                let py = (y0 + vy).min(h - 1);
                let mut vx = 2usize;
                while vx + 2 < bw - 4 {
                    let px = (x0 + vx).min(w - 1);
                    let lum = prev[py * w + px] as f64;
                    s1 += lum;
                    s2 += lum * lum;
                    sc += 1.0;
                    vx += 4;
                }
                vy += 4;
            }
            let mean_b = s1 / sc.max(1.0);
            let var_b = (s2 / sc.max(1.0) - mean_b * mean_b).max(0.0);
            if var_b < 12.0 {
                vecs.push((0.0, 0.0));
                continue;
            }
            // Evaluate (0, 0) first as zero-motion tie-breaking baseline.
            let mut sad0 = 0u64;
            let mut y = 2usize;
            while y + 2 < bh - 4 {
                let py = (y0 + y).min(h - 1);
                let mut x = 2usize;
                while x + 2 < bw - 4 {
                    let px = (x0 + x).min(w - 1);
                    sad0 += (prev[py * w + px] as i32 - cur[py * w + px] as i32).unsigned_abs() as u64;
                    x += 4;
                }
                y += 4;
            }
            let mut best_sad = sad0;
            let mut best = (0.0f32, 0.0f32);
            for dy in -SR..=SR {
                for dx in -SR..=SR {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let mut sad = 0u64;
                    let mut y = 2usize;
                    while y + 2 < bh - 4 {
                        let py = (y0 + y) as isize;
                        let cy = (py + dy).clamp(0, (h - 1) as isize) as usize;
                        let mut x = 2usize;
                        while x + 2 < bw - 4 {
                            let px = (x0 + x) as isize;
                            let cx = (px + dx).clamp(0, (w - 1) as isize) as usize;
                            sad += (prev[py as usize * w + px as usize] as i32 - cur[cy * w + cx] as i32).unsigned_abs() as u64;
                            x += 4;
                        }
                        y += 4;
                    }
                    if sad < best_sad {
                        best_sad = sad;
                        best = (dx as f32, dy as f32);
                    }
                }
            }
            vecs.push(best);
        }
    }
    vecs
}

fn hv_phys_edge_mass(gray: &[u8], w: usize, h: usize) -> f32 {
    let mut edges = 0u32;
    let mut samples = 0u32;
    let mut y = 1usize;
    while y + 1 < h {
        let mut x = 1usize;
        while x + 1 < w {
            let gx = (gray[y * w + x + 1] as i32 - gray[y * w + x - 1] as i32).abs();
            let gy = (gray[(y + 1) * w + x] as i32 - gray[(y - 1) * w + x] as i32).abs();
            if gx + gy >= 34 {
                edges += 1;
            }
            samples += 1;
            x += 2;
        }
        y += 2;
    }
    edges as f32 / samples.max(1) as f32
}

#[derive(Clone, Debug)]
pub struct UnifiedBeatAuditReport {
    pub sharpness: f32,
    pub temporal_motion: f32,
    pub exposure_ok: bool,
    pub quality_score: f32,
    pub quality_retry: bool,
    pub seam_luma_delta: f32,
    pub seam_diff_ratio: f32,
    pub seam_continuous: bool,
    pub physics: PhysicsAuditReport,
    pub hero_drift: f32,
    pub clip_mean_rgb: [f32; 3],
    pub clip_std_rgb: [f32; 3],
    pub tail_mean_rgb: [f32; 3],
    pub tail_std_rgb: [f32; 3],
    pub tail_mean_luma: f32,
    pub first_gray_160x96: Vec<u8>,
    pub last_gray_160x96: Vec<u8>,
}

fn hv_phys_rgb_mean_std(rgb: &[u8]) -> ([f32; 3], [f32; 3], f32) {
    let px = rgb.len() / 3;
    if px == 0 {
        return ([128.0; 3], [0.0; 3], 128.0);
    }
    let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    let (mut qr, mut qg, mut qb) = (0.0f64, 0.0f64, 0.0f64);
    let stride = (px / 4096).max(1);
    let mut cnt = 0.0f64;
    let mut i = 0usize;
    while i < px {
        let p = i * 3;
        let (r, g, b) = (rgb[p] as f64, rgb[p + 1] as f64, rgb[p + 2] as f64);
        sr += r; sg += g; sb += b;
        qr += r * r; qg += g * g; qb += b * b;
        cnt += 1.0;
        i += stride;
    }
    let n = cnt.max(1.0);
    let (mr, mg, mb) = (sr / n, sg / n, sb / n);
    let mean = [mr as f32, mg as f32, mb as f32];
    let std = [
        (qr / n - mr * mr).max(0.0).sqrt() as f32,
        (qg / n - mg * mg).max(0.0).sqrt() as f32,
        (qb / n - mb * mb).max(0.0).sqrt() as f32,
    ];
    let luma = (0.2126 * mr + 0.7152 * mg + 0.0722 * mb) as f32;
    (mean, std, luma)
}

fn hv_phys_eval_physics_gray(frames: &[Vec<u8>], aw: usize, ah: usize, prompt: &str) -> PhysicsAuditReport {
    if frames.len() < 3 {
        return PhysicsAuditReport {
            max_jerk: 0.0, mass_drift: 0.0, rigidity_err: 0.0,
            gravity_ok: true, sat_passed: true, score: 0.8, should_retry: false,
        };
    }
    let mut v_prev1: Option<(f32, f32)> = None;
    let mut v_prev2: Option<(f32, f32)> = None;
    let mut prev_mass = hv_phys_edge_mass(&frames[0], aw, ah);
    let (mut max_jerk, mut max_mass_drift, mut max_rigidity_err) = (0.0f32, 0.0f32, 0.0f32);
    let (mut vy_sum, mut vy_cnt) = (0.0f32, 0.0f32);
    let mut xs = Vec::with_capacity(16);
    let mut ys = Vec::with_capacity(16);
    for pair in frames.windows(2) {
        let vecs = hv_phys_block_sad_flow(&pair[0], &pair[1], aw, ah);
        let vn = vecs.len().max(1) as f32;
        xs.clear();
        ys.clear();
        for &(vx, vy) in &vecs {
            xs.push(vx);
            ys.push(vy);
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        ys.sort_by(|a, b| a.total_cmp(b));
        let med_x = xs[xs.len() / 2];
        let med_y = ys[ys.len() / 2];
        // Subtract median camera flow to isolate local non-rigid residual motion.
        let mut res_var = 0.0f32;
        for &(vx, vy) in &vecs {
            let rx = vx - med_x;
            let ry = vy - med_y;
            res_var += rx * rx + ry * ry;
        }
        let var = res_var / vn;
        max_rigidity_err = max_rigidity_err.max((var.sqrt() / 5.5).clamp(0.0, 2.0));
        // True 2nd-order finite-difference jerk: ||v_t - 2*v_{t-1} + v_{t-2}||
        if let (Some((v1x, v1y)), Some((v2x, v2y))) = (v_prev1, v_prev2) {
            let jx = med_x - 2.0 * v1x + v2x;
            let jy = med_y - 2.0 * v1y + v2y;
            let j = (jx * jx + jy * jy).sqrt() / 6.0;
            max_jerk = max_jerk.max(j.clamp(0.0, 2.0));
        }
        v_prev2 = v_prev1;
        v_prev1 = Some((med_x, med_y));
        vy_sum += med_y;
        vy_cnt += 1.0;
        let cur_mass = hv_phys_edge_mass(&pair[1], aw, ah);
        let denom = prev_mass.max(cur_mass).max(0.04);
        max_mass_drift = max_mass_drift.max((cur_mass - prev_mass).abs() / denom);
        prev_mass = cur_mass;
    }
    let low = prompt.to_ascii_lowercase();
    let expects_gravity_down = ["falling", "falls", "drop", "rain", "pouring", "waterfall"].iter().any(|k| low.contains(k));
    let gravity_ok = !expects_gravity_down || (vy_sum / vy_cnt.max(1.0)) >= -1.5;
    let jerk_ok = max_jerk <= 1.25;
    let mass_ok = max_mass_drift <= 0.65;
    let rigidity_ok = max_rigidity_err <= 1.15;
    let active = vec![true; 5];
    let clauses = vec![
        vec![enc_lit(-5), enc_lit(1)], vec![enc_lit(-5), enc_lit(2)],
        vec![enc_lit(-5), enc_lit(3)], vec![enc_lit(-5), enc_lit(4)],
    ];
    let mut solver = CdclSolver::new(5, &clauses, &active);
    let res = solver.solve_with_assumptions(
        &[if jerk_ok { 1 } else { -1 }, if mass_ok { 2 } else { -2 }, if rigidity_ok { 3 } else { -3 }, if gravity_ok { 4 } else { -4 }, 5],
        32,
    );
    let sat_passed = res.verdict == "SAT";
    let score = (0.30 * (1.0 - (max_jerk / 1.5).clamp(0.0, 1.0))
        + 0.30 * (1.0 - (max_mass_drift / 0.8).clamp(0.0, 1.0))
        + 0.25 * (1.0 - (max_rigidity_err / 1.4).clamp(0.0, 1.0))
        + 0.15 * if gravity_ok { 1.0 } else { 0.0 })
    .clamp(0.0, 1.0);
    PhysicsAuditReport { max_jerk, mass_drift: max_mass_drift, rigidity_err: max_rigidity_err, gravity_ok, sat_passed, score, should_retry: !sat_passed }
}

/// Computes mean luma delta and `BalTrit64` spatial difference ratio between two grayscale frames.
pub fn hv_phys_compare_gray_baltrit64(a: &[u8], b: &[u8], deadzone: f32) -> (f32, f32) {
    let n = a.len().min(b.len()).max(1);
    let ma = a[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mb = b[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let ldelta = ((mb - ma).abs() / 255.0) as f32;
    let mut probe = [0.0f32; 64];
    let stride = (n / 64).max(1);
    let row_w = if n == 160 * 96 { 160usize } else { (n as f64).sqrt().round().max(1.0) as usize };
    let h = n / row_w.max(1);
    for (i, slot) in probe.iter_mut().enumerate() {
        let off = (i * stride).min(n - 1);
        let bx = (off % row_w).min(row_w.saturating_sub(1));
        let by = (off / row_w).min(h.saturating_sub(1));
        let (mut sum_a, mut sum_b, mut cnt) = (0.0f32, 0.0f32, 0.0f32);
        for dy in 0..4usize {
            let py = (by + dy).min(h.saturating_sub(1));
            for dx in 0..4usize {
                let px = (bx + dx).min(row_w.saturating_sub(1));
                let idx = (py * row_w + px).min(n - 1);
                sum_a += a[idx] as f32;
                sum_b += b[idx] as f32;
                cnt += 1.0;
            }
        }
        *slot = ((sum_b - sum_a) / cnt.max(1.0)) / 255.0;
    }
    let bt = BalTrit64::from_f32_deadzone(&probe, deadzone);
    (ldelta, (bt.pos.count_ones() + bt.neg.count_ones()) as f32 / 64.0)
}

/// Single-pass unified beat auditor: decodes `clip_path` ONCE at `160x96` `rgb24` and computes
/// quality, seam continuity, `HyperSAT` block-flow physics, hero drift, and RGB color-lock stats.
#[allow(clippy::too_many_arguments)]
pub fn hv_phys_unified_beat_audit(
    ffmpeg: &Path,
    clip_path: &Path,
    prompt: &str,
    prev_tail_gray: Option<&[u8]>,
    hero_gray: Option<&[u8]>,
    check_physics: bool,
) -> Result<UnifiedBeatAuditReport, String> {
    const AW: usize = 160;
    const AH: usize = 96;
    const MAX_F: usize = 48;
    let rgb_sz = AW * AH * 3;
    let g_sz = AW * AH;
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-i"]).arg(clip_path)
        .args(["-an", "-frames:v", &MAX_F.to_string(), "-vf", "scale=160:96", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped()).stderr(Stdio::null());
    hv_phys_no_window(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("unified audit spawn failed: {}", e))?;
    let mut out = child.stdout.take().ok_or_else(|| "missing unified audit stdout".to_string())?;

    let mut grays: Vec<Vec<u8>> = Vec::with_capacity(16);
    let mut rgb_buf = vec![0u8; rgb_sz];
    let mut tail_rgb = vec![0u8; rgb_sz];
    let (mut mean_acc, mut std_acc) = ([0.0f64; 3], [0.0f64; 3]);
    let (mut lap_sum, mut luma_sum, mut mot_sum) = (0.0f64, 0.0f64, 0.0f64);
    let mut mot_pairs = 0u32;
    let mut total_f = 0usize;

    while out.read_exact(&mut rgb_buf).is_ok() {
        let mut g = vec![0u8; g_sz];
        for i in 0..g_sz {
            let p = i * 3;
            g[i] = ((54u32 * rgb_buf[p] as u32 + 183u32 * rgb_buf[p + 1] as u32 + 19u32 * rgb_buf[p + 2] as u32) >> 8) as u8;
        }
        let (fm, fs, _) = hv_phys_rgb_mean_std(&rgb_buf);
        for c in 0..3 { mean_acc[c] += fm[c] as f64; std_acc[c] += fs[c] as f64; }
        let (mut lsum, mut lcnt, mut lap) = (0.0f64, 0.0f64, 0.0f64);
        let mut y = 2usize;
        while y + 2 < AH {
            let mut x = 2usize;
            while x + 2 < AW {
                lap += (g[y * AW + x + 1] as f64 - g[y * AW + x - 1] as f64).abs()
                    + (g[(y + 1) * AW + x] as f64 - g[(y - 1) * AW + x] as f64).abs();
                lsum += g[y * AW + x] as f64;
                lcnt += 1.0;
                x += 4;
            }
            y += 4;
        }
        lap_sum += lap / lcnt.max(1.0);
        luma_sum += lsum / lcnt.max(1.0);
        if let Some(prev) = grays.last() {
            let mut d = 0.0f64;
            let stride = (g_sz / 512).max(1);
            let mut cnt = 0.0f64;
            let mut i = 0usize;
            while i < g_sz { d += (g[i] as f64 - prev[i] as f64).abs(); cnt += 1.0; i += stride; }
            mot_sum += (d / cnt.max(1.0)) / 255.0;
            mot_pairs += 1;
        }
        tail_rgb.copy_from_slice(&rgb_buf);
        grays.push(g);
        total_f += 1;
    }
    let _ = child.wait();
    if total_f == 0 {
        return Err(format!("no decodable frames in {}", clip_path.display()));
    }
    let nf = total_f as f64;
    let sharpness = ((lap_sum / nf) / 28.0).clamp(0.0, 1.0) as f32;
    let temporal_motion = if mot_pairs > 0 { ((mot_sum / mot_pairs as f64) / 0.06).clamp(0.0, 1.0) as f32 } else { 0.5 };
    let mean_luma = luma_sum / nf;
    let exposure_ok = (12.0..=242.0).contains(&mean_luma);
    let quality_score = (0.45 * sharpness + 0.35 * temporal_motion + 0.20 * if exposure_ok { 1.0 } else { 0.25 }).clamp(0.0, 1.0);
    let quality_retry = quality_score < 0.35 || !exposure_ok;

    let (seam_luma_delta, seam_diff_ratio, seam_continuous) = if let Some(pt) = prev_tail_gray {
        let (ld, dr) = hv_phys_compare_gray_baltrit64(pt, &grays[0], 0.18);
        (ld, dr, ld < 0.24 && dr < 0.72)
    } else {
        (0.0, 0.0, true)
    };
    let hero_drift = if let Some(hg) = hero_gray {
        let (ld, dr) = hv_phys_compare_gray_baltrit64(hg, &grays[0], 0.16);
        (0.45 * ld + 0.55 * dr).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let physics = if check_physics {
        hv_phys_eval_physics_gray(&grays, AW, AH, prompt)
    } else {
        PhysicsAuditReport { max_jerk: 0.0, mass_drift: 0.0, rigidity_err: 0.0, gravity_ok: true, sat_passed: true, score: 1.0, should_retry: false }
    };
    let (tail_mean_rgb, tail_std_rgb, tail_mean_luma) = hv_phys_rgb_mean_std(&tail_rgb);
    let clip_mean_rgb = [(mean_acc[0] / nf) as f32, (mean_acc[1] / nf) as f32, (mean_acc[2] / nf) as f32];
    let clip_std_rgb = [(std_acc[0] / nf) as f32, (std_acc[1] / nf) as f32, (std_acc[2] / nf) as f32];
    let first_gray_160x96 = grays.first().cloned().unwrap_or_default();
    let last_gray_160x96 = grays.last().cloned().unwrap_or_default();
    Ok(UnifiedBeatAuditReport {
        sharpness, temporal_motion, exposure_ok, quality_score, quality_retry,
        seam_luma_delta, seam_diff_ratio, seam_continuous, physics, hero_drift,
        clip_mean_rgb, clip_std_rgb, tail_mean_rgb, tail_std_rgb, tail_mean_luma,
        first_gray_160x96, last_gray_160x96,
    })
}

/// Evaluates quantitative physical invariants via coarse block flow and Sobel mass conservation,
/// certifying the clip through a 5-variable `HyperSAT` CDCL gate.
pub fn hv_phys_audit_clip_physics(
    ffmpeg: &Path,
    clip_path: &Path,
    _w: u32,
    _h: u32,
    prompt: &str,
) -> Result<PhysicsAuditReport, String> {
    let frames = hv_phys_decode_gray_frames(ffmpeg, clip_path, 160, 96, 16)?;
    Ok(hv_phys_eval_physics_gray(&frames, 160, 96, prompt))
}

/// Computes normalized `BalTrit64` + luma drift (`0.0..1.0`) between Beat 0's hero PNG and `cur_clip`.
pub fn hv_phys_check_drift_vs_hero(ffmpeg: &Path, hero_png: &Path, cur_clip: &Path) -> Result<f32, String> {
    let hero = hv_phys_decode_gray_frames(ffmpeg, hero_png, 128, 72, 1)?;
    let cur = hv_phys_decode_gray_frames(ffmpeg, cur_clip, 128, 72, 1)?;
    let (h0, c0) = (&hero[0], &cur[0]);
    let n = h0.len().min(c0.len()).max(1);
    let mh = h0.iter().map(|&v| v as f32).sum::<f32>() / n as f32;
    let mc = c0.iter().map(|&v| v as f32).sum::<f32>() / n as f32;
    let luma_drift = ((mc - mh).abs() / 255.0).clamp(0.0, 1.0);
    let mut probe = [0.0f32; 64];
    let stride = (n / 64).max(1);
    for (i, slot) in probe.iter_mut().enumerate() {
        let off = (i * stride).min(n - 1);
        *slot = (c0[off] as f32 - h0[off] as f32) / 255.0;
    }
    let bt = BalTrit64::from_f32_deadzone(&probe, 0.16);
    let sig_drift = (bt.pos.count_ones() + bt.neg.count_ones()) as f32 / 64.0;
    Ok((0.45 * luma_drift + 0.55 * sig_drift).clamp(0.0, 1.0))
}

/// Renders a fast native 3D Newtonian physics motion proxy (`utvideo` `.avi`) providing exact
/// gravity, wind advection, buoyant plume, or perspective parallax trajectories for V2V conditioning.
#[allow(clippy::too_many_arguments)]
pub fn hv_phys_render_3d_motion_proxy(
    ffmpeg: &Path,
    prompt: &str,
    w: u32,
    h: u32,
    fps: u32,
    frames: u32,
    out_avi: &Path,
) -> Result<(), String> {
    let (uw, uh) = (w.max(64) as usize, h.max(64) as usize);
    let fcount = frames.max(5) as usize;
    let dt = 1.0f32 / fps.max(1) as f32;
    let low = prompt.to_ascii_lowercase();
    let mode = if ["rain", "snow", "storm", "drizzle"].iter().any(|k| low.contains(k)) {
        1u8
    } else if ["smoke", "fire", "steam", "flame", "mist"].iter().any(|k| low.contains(k)) {
        2u8
    } else if ["drop", "fall", "bounce", "ball", "jump"].iter().any(|k| low.contains(k)) {
        3u8
    } else {
        0u8 // Perspective floor parallax + grounded tracking body
    };

    if let Some(parent) = out_avi.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", &format!("{}x{}", uw, uh), "-r", &fps.max(1).to_string(),
        "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "gbrp",
    ])
    .arg(out_avi)
    .stdin(Stdio::piped())
    .stderr(Stdio::null());
    hv_phys_no_window(&mut cmd);
    let mut enc = cmd.spawn().map_err(|e| format!("phys proxy encode spawn failed: {}", e))?;
    let mut stdin = enc.stdin.take().ok_or_else(|| "missing phys proxy stdin".to_string())?;

    let mut frame = vec![0u8; uw * uh * 3];
    // Deterministic particle/body state
    let mut body_y = 0.22f32;
    let mut body_vy = 0.0f32;
    const G: f32 = 1.65; // normalized screen height / s^2 (~9.81 m/s^2 over 6m view)
    const FLOOR_Y: f32 = 0.80;

    for fi in 0..fcount {
        let t = fi as f32 * dt;
        // Soft atmospheric gradient sky + grounded floor horizon
        let horizon = (uh * 56) / 100;
        for y in 0..uh {
            let (r, g, b) = if y < horizon {
                let u = y as f32 / horizon.max(1) as f32;
                ((26.0 + 48.0 * u) as u8, (34.0 + 54.0 * u) as u8, (54.0 + 62.0 * u) as u8)
            } else {
                let u = (y - horizon) as f32 / (uh - horizon).max(1) as f32;
                let line = (((u.recip().min(40.0) + t * 2.4) % 1.0) < 0.06) as u8 * 14;
                ((42.0 + 18.0 * u) as u8 + line, (44.0 + 16.0 * u) as u8 + line, (48.0 + 14.0 * u) as u8 + line)
            };
            let row = y * uw * 3;
            for x in 0..uw {
                let p = row + x * 3;
                frame[p] = r;
                frame[p + 1] = g;
                frame[p + 2] = b;
            }
        }

        match mode {
            1 => {
                // Consistent gravity + wind-advected rain/snow streaks
                for pi in 0..120usize {
                    let seed = (pi as u64).wrapping_mul(2654435761);
                    let fx0 = ((seed & 0xFFFF) as f32) / 65535.0;
                    let fy0 = (((seed >> 16) & 0xFFFF) as f32) / 65535.0;
                    let speed = 0.95 + ((pi % 5) as f32) * 0.14;
                    let px = (((fx0 + t * 0.22 * speed) % 1.0) * uw as f32) as usize;
                    let py = (((fy0 + t * speed) % 1.0) * uh as f32) as usize;
                    for s in 0..10usize {
                        let rx = (px + s / 4).min(uw - 1);
                        let ry = (py + s).min(uh - 1);
                        let p = (ry * uw + rx) * 3;
                        frame[p] = frame[p].saturating_add(95);
                        frame[p + 1] = frame[p + 1].saturating_add(105);
                        frame[p + 2] = frame[p + 2].saturating_add(120);
                    }
                }
            }
            2 => {
                // Buoyant upward plume with gentle curl sway
                let base_x = (uw as f32) * 0.50;
                for pi in 0..32usize {
                    let phase = (t * 0.55 + pi as f32 * 0.031) % 1.0;
                    let cx = (base_x + (phase * 7.0 + t * 2.0 + pi as f32).sin() * (phase * uw as f32 * 0.08)) as isize;
                    let cy = (uh as f32 * (0.82 - phase * 0.68)) as isize;
                    let rad = (8.0 + phase * 28.0) as isize;
                    let alpha = (1.0 - phase) * 0.55;
                    for dy in -rad..=rad {
                        let yy = cy + dy;
                        if yy < 0 || yy >= uh as isize { continue; }
                        for dx in -rad..=rad {
                            let xx = cx + dx;
                            if xx < 0 || xx >= uw as isize { continue; }
                            let d2 = (dx * dx + dy * dy) as f32 / (rad * rad).max(1) as f32;
                            if d2 >= 1.0 { continue; }
                            let wgt = (1.0 - d2) * alpha;
                            let p = (yy as usize * uw + xx as usize) * 3;
                            frame[p] = (frame[p] as f32 + 135.0 * wgt).min(255.0) as u8;
                            frame[p + 1] = (frame[p + 1] as f32 + 115.0 * wgt).min(255.0) as u8;
                            frame[p + 2] = (frame[p + 2] as f32 + 100.0 * wgt).min(255.0) as u8;
                        }
                    }
                }
            }
            3 => {
                // Real Newtonian falling & bouncing rigid body (e = 0.62) with substepping & contact radius
                let rad_norm = 0.085f32;
                let floor_center = FLOOR_Y - rad_norm;
                let substeps = 4usize;
                let sub_dt = dt / substeps as f32;
                for _ in 0..substeps {
                    body_vy += G * sub_dt;
                    body_y += body_vy * sub_dt;
                    if body_y >= floor_center {
                        body_y = floor_center;
                        if body_vy.abs() < 0.08 {
                            body_vy = 0.0;
                        } else {
                            body_vy = -body_vy * 0.62;
                        }
                    }
                }
                let cx = (uw as f32 * (0.30 + 0.40 * (fi as f32 / fcount.max(1) as f32))) as isize;
                let cy = (body_y * uh as f32) as isize;
                let rad = (uh as f32 * rad_norm) as isize;
                // Ground contact shadow shrinks with height
                let sh_y = (FLOOR_Y * uh as f32) as isize;
                let sh_s = (1.0 - (floor_center - body_y).clamp(0.0, 0.7)).max(0.35);
                let sh_rx = (rad as f32 * 1.15 * sh_s) as isize;
                for dy in -4..=4 {
                    let yy = sh_y + dy;
                    if yy < 0 || yy >= uh as isize { continue; }
                    for dx in -sh_rx..=sh_rx {
                        let xx = cx + dx;
                        if xx < 0 || xx >= uw as isize { continue; }
                        let p = (yy as usize * uw + xx as usize) * 3;
                        frame[p] = (frame[p] as f32 * 0.45) as u8;
                        frame[p + 1] = (frame[p + 1] as f32 * 0.45) as u8;
                        frame[p + 2] = (frame[p + 2] as f32 * 0.45) as u8;
                    }
                }
                for dy in -rad..=rad {
                    let yy = cy + dy;
                    if yy < 0 || yy >= uh as isize { continue; }
                    for dx in -rad..=rad {
                        let xx = cx + dx;
                        if xx < 0 || xx >= uw as isize { continue; }
                        if dx * dx + dy * dy <= rad * rad {
                            let shade = (1.0 - (dy as f32 / rad.max(1) as f32) * 0.45).clamp(0.35, 1.0);
                            let p = (yy as usize * uw + xx as usize) * 3;
                            frame[p] = (205.0 * shade) as u8;
                            frame[p + 1] = (182.0 * shade) as u8;
                            frame[p + 2] = (152.0 * shade) as u8;
                        }
                    }
                }
            }
            _ => {
                // Smooth forward dolly + grounded silhouette subject with contact shadow
                let u = fi as f32 / fcount.max(1) as f32;
                let cx = (uw as f32 * (0.44 + 0.12 * u)) as isize;
                let foot_y = (uh as f32 * (0.78 + 0.05 * u)) as isize;
                let body_h = (uh as f32 * (0.34 + 0.05 * u)) as isize;
                let body_w = (body_h / 4).max(10);
                for dy in -body_h..=0 {
                    let yy = foot_y + dy;
                    if yy < 0 || yy >= uh as isize { continue; }
                    for dx in -body_w..=body_w {
                        let xx = cx + dx;
                        if xx < 0 || xx >= uw as isize { continue; }
                        let p = (yy as usize * uw + xx as usize) * 3;
                        frame[p] = 152;
                        frame[p + 1] = 148;
                        frame[p + 2] = 144;
                    }
                }
                for dy in -3..=3 {
                    let yy = foot_y + dy;
                    if yy < 0 || yy >= uh as isize { continue; }
                    for dx in -(body_w * 2)..=(body_w * 2) {
                        let xx = cx + dx;
                        if xx < 0 || xx >= uw as isize { continue; }
                        let p = (yy as usize * uw + xx as usize) * 3;
                        frame[p] = (frame[p] as f32 * 0.42) as u8;
                        frame[p + 1] = (frame[p + 1] as f32 * 0.42) as u8;
                        frame[p + 2] = (frame[p + 2] as f32 * 0.42) as u8;
                    }
                }
            }
        }

        stdin.write_all(&frame).map_err(|e| format!("phys proxy write failed: {}", e))?;
    }
    drop(stdin);
    let st = enc.wait().map_err(|e| format!("phys proxy wait failed: {}", e))?;
    if !st.success() {
        return Err("phys proxy encode failed".to_string());
    }
    Ok(())
}

/// Applies an `O(1)` streaming cinema/artistic film-finishing pass (filmic `asinh` S-curve,
/// subtle warm highlight halation, optical corner vignette, and midtone-weighted organic grain).
pub fn hv_phys_apply_film_finishing_clip(
    ffmpeg: &Path,
    in_clip: &Path,
    out_clip: &Path,
    look: CinemaLookPreset,
) -> Result<(), String> {
    if look == CinemaLookPreset::Natural {
        fs::copy(in_clip, out_clip).map_err(|e| format!("copy natural clip failed: {}", e))?;
        return Ok(());
    }
    let pr = probe_media(in_clip)?;
    let vp = pr.video.ok_or_else(|| "film finish clip missing video".to_string())?;
    let (w, h) = (vp.width.max(2) as usize, vp.height.max(2) as usize);
    let fps_s = format!("{:.3}", vp.fps_f64().max(1.0));
    let fsz = w * h * 3;

    let mut dec_cmd = Command::new(ffmpeg);
    dec_cmd
        .args(["-v", "error", "-i"])
        .arg(in_clip)
        .args(["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hv_phys_no_window(&mut dec_cmd);
    let mut dec = dec_cmd.spawn().map_err(|e| format!("film finish decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing film finish decode stdout".to_string())?;

    if let Some(parent) = out_clip.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let mut enc_cmd = Command::new(ffmpeg);
    enc_cmd
        .args([
            "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", &format!("{}x{}", w, h), "-r", &fps_s,
            "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "gbrp",
        ])
        .arg(out_clip)
        .stdin(Stdio::piped())
        .stderr(Stdio::null());
    hv_phys_no_window(&mut enc_cmd);
    let mut enc = enc_cmd.spawn().map_err(|e| format!("film finish encode spawn failed: {}", e))?;
    let mut enc_in = enc.stdin.take().ok_or_else(|| "missing film finish encode stdin".to_string())?;

    let (contrast, grain_amp, vig_str, hal_str, warm_r, warm_b) = match look {
        CinemaLookPreset::Film35mm => (1.12f32, 3.6f32, 0.14f32, 0.08f32, 1.035f32, 0.968f32),
        CinemaLookPreset::PhotorealRaw => (1.06f32, 1.8f32, 0.06f32, 0.03f32, 1.008f32, 0.996f32),
        CinemaLookPreset::NoirAnamorphic => (1.26f32, 4.2f32, 0.24f32, 0.10f32, 0.970f32, 1.045f32),
        CinemaLookPreset::OilPainterly => (1.15f32, 1.2f32, 0.10f32, 0.09f32, 1.055f32, 0.935f32),
        CinemaLookPreset::StudioAnime => (1.14f32, 0.0f32, 0.05f32, 0.05f32, 1.018f32, 1.012f32),
        CinemaLookPreset::Natural => (1.0, 0.0, 0.0, 0.0, 1.0, 1.0),
    };
    let inv_asinh = 1.0f32 / hf_asinh_fast_f32(contrast).max(1e-4);
    let inv_w = 2.0f32 / (w as f32);
    let inv_h = 2.0f32 / (h as f32);
    let mut buf = vec![0u8; fsz];
    let mut fi = 0u64;

    while dec_out.read_exact(&mut buf).is_ok() {
        let mut hstate = fi.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
        for y in 0..h {
            let ny = y as f32 * inv_h - 1.0;
            let ny2 = ny * ny;
            let row = y * w * 3;
            for x in 0..w {
                let nx = x as f32 * inv_w - 1.0;
                let r2 = (nx * nx + ny2).min(2.0);
                let vig = 1.0 - vig_str * r2 * 0.5;
                let p = row + x * 3;
                let mut rf = (buf[p] as f32 / 255.0) * warm_r;
                let mut gf = buf[p + 1] as f32 / 255.0;
                let mut bf = (buf[p + 2] as f32 / 255.0) * warm_b;

                // Smooth C^2 filmic S-curve centered at mid-gray
                let s_curve = |v: f32| -> f32 {
                    let c = (v.clamp(0.0, 1.0) - 0.5) * 2.0;
                    (0.5 + 0.5 * hf_asinh_fast_f32(c * contrast) * inv_asinh).clamp(0.0, 1.0)
                };
                rf = s_curve(rf);
                gf = s_curve(gf);
                bf = s_curve(bf);

                let luma = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
                if luma > 0.82 && hal_str > 0.0 {
                    let hboost = (luma - 0.82) * hal_str * 2.5;
                    rf += hboost;
                    gf += hboost * 0.45;
                }

                // Midtone-weighted organic grain (clean shadows & highlights)
                let grain = if grain_amp > 0.0 {
                    hstate = hstate.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let n = ((hstate >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                    let mid = (4.0 * luma * (1.0 - luma)).clamp(0.0, 1.0);
                    n * grain_amp * mid
                } else {
                    0.0
                };

                buf[p] = (rf * vig * 255.0 + grain).round().clamp(0.0, 255.0) as u8;
                buf[p + 1] = (gf * vig * 255.0 + grain).round().clamp(0.0, 255.0) as u8;
                buf[p + 2] = (bf * vig * 255.0 + grain).round().clamp(0.0, 255.0) as u8;
            }
        }
        enc_in.write_all(&buf).map_err(|e| format!("film finish pipe write failed: {}", e))?;
        fi += 1;
    }
    drop(enc_in);
    let _ = dec.wait();
    let st = enc.wait().map_err(|e| format!("film finish encode wait failed: {}", e))?;
    if !st.success() || fi == 0 {
        return Err("film finish encode failed".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_conv_media::discover_media_tools;

    #[test]
    fn hv_phys_sat_gate_and_proxy_and_film_finishing_work() {
        let tools = discover_media_tools().expect("ffmpeg");
        let tmp = std::env::temp_dir().join("hv_phys_module_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");

        let neg = hv_phys_negative_prompt(CinemaLookPreset::Film35mm, true);
        assert!(neg.contains("floating") && neg.contains("plastic skin"));
        let cue = hv_phys_ground_prompt_cue("heavy rain falling on street", true);
        assert!(cue.contains("gravity"));

        let proxy = tmp.join("drop_proxy.avi");
        hv_phys_render_3d_motion_proxy(&tools.ffmpeg, "red ball dropping and bouncing", 160, 96, 16, 17, &proxy)
            .expect("render 3d proxy");
        assert!(proxy.is_file());

        let rep = hv_phys_audit_clip_physics(&tools.ffmpeg, &proxy, 160, 96, "ball dropping")
            .expect("audit physics");
        assert!(rep.sat_passed, "expected smooth Newtonian proxy to pass HyperSAT gate: {:?}", rep);
        assert!(rep.gravity_ok);

        let drift = hv_phys_check_drift_vs_hero(&tools.ffmpeg, &proxy, &proxy).expect("drift");
        assert!(drift < 0.15, "expected near-zero self-drift, got {}", drift);

        let ua = hv_phys_unified_beat_audit(&tools.ffmpeg, &proxy, "ball dropping", None, None, true)
            .expect("unified audit");
        assert!(ua.physics.sat_passed && ua.exposure_ok && ua.seam_continuous);
        assert_eq!(ua.first_gray_160x96.len(), 160 * 96);
        assert_eq!(ua.last_gray_160x96.len(), 160 * 96);
        let ua2 = hv_phys_unified_beat_audit(&tools.ffmpeg, &proxy, "ball dropping", Some(&ua.first_gray_160x96), Some(&ua.first_gray_160x96), true)
            .expect("unified audit self");
        assert!(ua2.seam_continuous && ua2.hero_drift < 0.05);
        let fp = CinemaLookPreset::Film35mm.hv_phys_gpu_finish_params();
        assert!(fp.enabled && fp.film_contrast > 1.05);
        assert!(!CinemaLookPreset::Natural.hv_phys_gpu_finish_params().enabled);
        let cl = hv_phys_compute_asinh_color_lock_params([90.0; 3], [20.0; 3], [140.0; 3], [35.0; 3], 0.8);
        assert!(cl.enabled && cl.gain_r > 1.0 && cl.cont_r > 1.0);

        for look in [CinemaLookPreset::Film35mm, CinemaLookPreset::NoirAnamorphic, CinemaLookPreset::OilPainterly] {
            let out = tmp.join(format!("fin_{}.avi", look.hv_phys_look_cli_tag()));
            hv_phys_apply_film_finishing_clip(&tools.ffmpeg, &proxy, &out, look).expect("film finish");
            let n_out = hv_phys_decode_gray_frames(&tools.ffmpeg, &out, 160, 96, 64).expect("decode").len();
            assert_eq!(n_out, 17, "look {:?} changed frame count", look);
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}

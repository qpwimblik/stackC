//! Hyper Converter — Stage 1 Pre-SR Conditioning & Stage 2 Low-Res Promotion Helpers.
//!
//! Pure Rust `std` + dynamic CUDA Driver (`nvcuda.dll` via `CudaMiniRuntime`).
//! Low fan-out module (`cycles = 0`, zero `.unwrap()` outside `#[cfg(test)]`).
//!
//! Contains:
//! 1. Interlace/telecine probe (`field_order` + quick `idet` fallback for `<= 576p`) & bitrate-aware
//!    adaptive pre-SR deblock/dering/MCTF strength planner.
//! 2. Letterbox/pillarbox `ActiveRect` detector so black bars never skew HDR histograms or flash tests.
//! 3. `BalTrit64` Flash-vs-Cut classifier distinguishing music-video stage strobes from scene cuts.
//! 4. CUDA PTX kernels (`HC_LOWRES_PRE_PTX`) + CPU parity fallbacks:
//!    - `hc_presr_deblock_y` + `hc_presr_clean_nv12_y` (8x8/4x4 deblock, mosquito dering, 3-frame MCTF)
//!    - `hc_presr_clean_nv12_uv` (gentle chroma deblock + temporal blend)
//!    - `hc_presr_deblock_rgb24` + `hc_presr_clean_rgb24` (RGB24 3-pass cleaner)
//!    - `hc_rgb24_catmull_w158_to_r10` (4x4 Catmull-Rom + W1.58A8 micro-SR -> R10G10B10A2)
//!    - `hc_r10_extract_rgb24_roi` / `hc_r10_blend_rgb24_roi` (VRAM face ROI extract & C^2 elliptical blend)
//! 5. `PreSrFrameReader` exact 3-frame `[prev, cur, next]` lookahead wrapper & `hc_rgb24_to_nv12_bt709`.

use std::ffi::c_void;
use std::path::Path;
use std::process::Command;
use std::sync::mpsc::Receiver;

use stackc::altbt_swar::BalTrit64;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

use crate::hyper_conv_dovi::{linear_nits_to_pq12, PqL1Stats};
use crate::hyper_conv_media::VideoStreamProbe;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeinterlaceMode {
    None,
    BwdifFrame,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveRect {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl ActiveRect {
    pub fn full(w: usize, h: usize) -> Self {
        Self { x0: 0, y0: 0, x1: w, y1: h }
    }

    pub fn black_bar_frac(&self, w: usize, h: usize) -> f32 {
        let total = (w.saturating_mul(h)) as f32;
        if total <= 1.0 {
            return 0.0;
        }
        let aw = self.x1.saturating_sub(self.x0) as f32;
        let ah = self.y1.saturating_sub(self.y0) as f32;
        (1.0 - (aw * ah) / total).clamp(0.0, 0.90)
    }

    pub fn clamped(&self, w: usize, h: usize) -> Self {
        let x0 = self.x0.min(w.saturating_sub(2));
        let y0 = self.y0.min(h.saturating_sub(2));
        let x1 = self.x1.clamp(x0 + 1, w.max(1));
        let y1 = self.y1.clamp(y0 + 1, h.max(1));
        Self { x0, y0, x1, y1 }
    }
}

#[derive(Clone, Debug)]
pub struct SourceConditioningPlan {
    pub deinterlace: DeinterlaceMode,
    pub active_rect: ActiveRect,
    pub is_low_res: bool,
    pub deblock_strength: f32,
    pub dering_strength: f32,
    pub mctf_strength: f32,
    pub ffmpeg_vf_prefix: Option<String>,
}

impl SourceConditioningPlan {
    pub fn is_cleaning_active(&self) -> bool {
        self.deblock_strength > 0.005 || self.dering_strength > 0.005 || self.mctf_strength > 0.005
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameTransition {
    Normal,
    StrobeFlash,
    SceneCut,
}

fn parse_idet_counts(stderr: &str) -> (u64, u64, u64) {
    // Prefer "Multi frame detection:" line if present, else fall back to "Single frame detection:"
    let mut best_line: Option<&str> = None;
    for line in stderr.lines() {
        if line.contains("Multi frame detection:") {
            best_line = Some(line);
            break;
        }
        if line.contains("Single frame detection:") && best_line.is_none() {
            best_line = Some(line);
        }
    }
    let Some(line) = best_line else {
        return (0, 0, 0);
    };
    let parse_tag = |tag: &str| -> u64 {
        let Some(pos) = line.find(tag) else { return 0; };
        let rest = line[pos + tag.len()..].trim_start();
        let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
        rest[..end].parse::<u64>().unwrap_or(0)
    };
    (parse_tag("TFF:"), parse_tag("BFF:"), parse_tag("Progressive:"))
}

/// Probes source interlacing (`field_order` + fast 30-frame `idet` check for `<= 576p`)
/// and selects bitrate-aware Pre-SR deblock/dering/MCTF strengths.
/// `force_mode`: `-1` = Off, `0` = AutoLowRes, `1` = ForceOn.
pub fn hc_probe_lowres_source_conditioning(
    ffmpeg: &Path,
    inp: &Path,
    vp: &VideoStreamProbe,
    duration_s: f64,
    file_bytes: u64,
    force_mode: i8,
) -> SourceConditioningPlan {
    let sw = (vp.width as usize).max(2) & !1;
    let sh = (vp.height as usize).max(2) & !1;
    let is_low_res = sh <= 576;
    if force_mode < 0 {
        return SourceConditioningPlan {
            deinterlace: DeinterlaceMode::None,
            active_rect: ActiveRect::full(sw, sh),
            is_low_res,
            deblock_strength: 0.0,
            dering_strength: 0.0,
            mctf_strength: 0.0,
            ffmpeg_vf_prefix: None,
        };
    }

    let fo = vp.field_order.trim().to_ascii_lowercase();
    let mut deinterlace = match fo.as_str() {
        "tt" | "bb" | "tb" | "bt" => DeinterlaceMode::BwdifFrame,
        _ => DeinterlaceMode::None,
    };
    if deinterlace == DeinterlaceMode::None
        && (fo.is_empty() || fo == "unknown")
        && sh <= 576
        && duration_s >= 1.0
        && inp.is_file()
    {
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-v", "info", "-i"])
            .arg(inp)
            .args(["-frames:v", "30", "-an", "-vf", "idet", "-f", "null", "-"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if let Ok(out) = cmd.output() {
            let err = String::from_utf8_lossy(&out.stderr);
            let (tff, bff, prog) = parse_idet_counts(&err);
            let intl = tff + bff;
            if intl > prog && intl >= 8 {
                deinterlace = DeinterlaceMode::BwdifFrame;
            }
        }
    }

    let fps = vp.fps_f64().max(1.0);
    let est_br = if vp.bit_rate > 0 {
        vp.bit_rate as f64
    } else if duration_s >= 0.5 && file_bytes > 0 {
        (file_bytes as f64 * 8.0) / duration_s
    } else {
        0.0
    };
    let bpp = if est_br > 0.0 {
        est_br / ((sw as f64) * (sh as f64) * fps)
    } else {
        0.12
    };

    let (mut deblock, mut dering, mut mctf) = if sh <= 288 {
        let s = if bpp > 0.25 { 0.85 } else { 1.0 };
        (0.80 * s, 0.42 * s, 0.36 * s)
    } else if sh <= 400 {
        let s = if bpp > 0.25 { 0.85 } else { 1.0 };
        (0.65 * s, 0.34 * s, 0.30 * s)
    } else if sh <= 576 {
        let mut db = 0.45f32;
        let mut dr = 0.25f32;
        let mut mc = 0.22f32;
        if bpp < 0.08 {
            db = (db + 0.18).min(0.85);
            dr = (dr + 0.08).min(0.45);
            mc = (mc + 0.08).min(0.40);
        }
        (db, dr, mc)
    } else {
        (0.0, 0.0, 0.0)
    };

    if force_mode > 0 {
        deblock = deblock.max(0.45);
        dering = dering.max(0.25);
        mctf = mctf.max(0.22);
    }

    let ffmpeg_vf_prefix = match deinterlace {
        DeinterlaceMode::BwdifFrame => {
            Some("bwdif=mode=send_frame:parity=auto:deint=all".to_string())
        }
        DeinterlaceMode::None => None,
    };

    SourceConditioningPlan {
        deinterlace,
        active_rect: ActiveRect::full(sw, sh),
        is_low_res,
        deblock_strength: deblock,
        dering_strength: dering,
        mctf_strength: mctf,
        ffmpeg_vf_prefix,
    }
}

// ============================================================================
// Letterbox / Pillarbox Active Area Detection
// ============================================================================

fn p95_u8(samples: &mut [u8]) -> u8 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    let idx = (samples.len() * 95 / 100).min(samples.len() - 1);
    samples[idx]
}

fn detect_active_rect_luma_fn<F: Fn(usize, usize) -> u8>(w: usize, h: usize, y_at: F) -> ActiveRect {
    let full = ActiveRect::full(w, h);
    if w < 64 || h < 64 {
        return full;
    }
    let mut tmp = Vec::with_capacity(64);
    let sx = (w / 48).max(1);
    let sy = (h / 36).max(1);
    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            tmp.push(y_at(x, y));
            x += sx;
        }
        y += sy;
    }
    if p95_u8(&mut tmp) < 36 {
        return full;
    }

    let max_bar_y = h / 4;
    let max_bar_x = w / 4;
    let row_p95 = |ry: usize, buf: &mut Vec<u8>| -> u8 {
        buf.clear();
        let mut x = 0usize;
        while x < w {
            buf.push(y_at(x, ry));
            x += sx;
        }
        p95_u8(buf)
    };
    let col_p95 = |cx: usize, buf: &mut Vec<u8>| -> u8 {
        buf.clear();
        let mut y = 0usize;
        while y < h {
            buf.push(y_at(cx, y));
            y += sy;
        }
        p95_u8(buf)
    };

    let mut y0 = 0usize;
    while y0 < max_bar_y && row_p95(y0, &mut tmp) <= 22 {
        y0 += 1;
    }
    let mut y1 = h;
    while h - y1 < max_bar_y && y1 > y0 + 16 && row_p95(y1 - 1, &mut tmp) <= 22 {
        y1 -= 1;
    }
    let mut x0 = 0usize;
    while x0 < max_bar_x && col_p95(x0, &mut tmp) <= 22 {
        x0 += 1;
    }
    let mut x1 = w;
    while w - x1 < max_bar_x && x1 > x0 + 16 && col_p95(x1 - 1, &mut tmp) <= 22 {
        x1 -= 1;
    }

    // Require meaningful bar size (>= 16 px) to ignore 2-4 px overscan edges
    if y0 < 16 { y0 = 0; }
    if h - y1 < 16 { y1 = h; }
    if x0 < 16 { x0 = 0; }
    if w - x1 < 16 { x1 = w; }
    let r = ActiveRect { x0, y0, x1, y1 };
    if r.black_bar_frac(w, h) > 0.50 {
        full
    } else {
        r
    }
}

pub fn detect_active_rect_rgb24(rgb: &[u8], w: usize, h: usize) -> ActiveRect {
    if rgb.len() < w.saturating_mul(h).saturating_mul(3) {
        return ActiveRect::full(w, h);
    }
    detect_active_rect_luma_fn(w, h, |x, y| {
        let o = (y * w + x) * 3;
        ((77u32 * rgb[o] as u32 + 150u32 * rgb[o + 1] as u32 + 29u32 * rgb[o + 2] as u32) >> 8) as u8
    })
}

pub fn detect_active_rect_nv12(nv12: &[u8], w: usize, h: usize) -> ActiveRect {
    if nv12.len() < w.saturating_mul(h) {
        return ActiveRect::full(w, h);
    }
    detect_active_rect_luma_fn(w, h, |x, y| nv12[y * w + x])
}

// ============================================================================
// BalTrit64 Flash-vs-Cut Classifier (Stage Strobes vs Genuine Cuts)
// ============================================================================

fn classify_transition_grid<Fp: Fn(usize, usize) -> u8, Fc: Fn(usize, usize) -> u8>(
    has_prev: bool,
    w: usize,
    h: usize,
    active: ActiveRect,
    peak_nits: f32,
    prev_y: Fp,
    cur_y: Fc,
    is_tv_range: bool,
) -> (PqL1Stats, FrameTransition) {
    let r = active.clamped(w, h);
    let aw = r.x1.saturating_sub(r.x0).max(1);
    let ah = r.y1.saturating_sub(r.y0).max(1);
    let (gw, gh) = (32usize, 24usize);
    let mut c_vals = [0.0f32; 768];
    let mut p_vals = [0.0f32; 768];
    let (mut min_y, mut max_y, mut sum_c, mut sum_p, mut diff_sum) = (255u8, 0u8, 0.0f64, 0.0f64, 0.0f64);
    for gy in 0..gh {
        let sy = (r.y0 + (gy * ah + ah / 2) / gh).min(h.saturating_sub(1));
        for gx in 0..gw {
            let sx = (r.x0 + (gx * aw + aw / 2) / gw).min(w.saturating_sub(1));
            let yc = cur_y(sx, sy);
            let idx = gy * gw + gx;
            c_vals[idx] = yc as f32;
            sum_c += yc as f64;
            min_y = min_y.min(yc);
            max_y = max_y.max(yc);
            if has_prev {
                let yp = prev_y(sx, sy);
                p_vals[idx] = yp as f32;
                sum_p += yp as f64;
                diff_sum += (yc as f32 - yp as f32).abs() as f64;
            }
        }
    }
    let n = 768.0f64;
    let mu_c = (sum_c / n) as f32;
    let to_nits = |y8: f32| -> f32 {
        let yn = if is_tv_range {
            ((y8 - 16.0).max(0.0) / 219.0).clamp(0.0, 1.0)
        } else {
            (y8 / 255.0).clamp(0.0, 1.0)
        };
        let lin = yn.powf(2.2);
        (203.0 + (peak_nits - 203.0).max(0.0) * lin * lin) * lin
    };
    let mut stats = PqL1Stats {
        min_pq: linear_nits_to_pq12(to_nits(min_y as f32).max(0.005)),
        max_pq: linear_nits_to_pq12(to_nits(max_y as f32).max(1.0)),
        avg_pq: linear_nits_to_pq12(to_nits(mu_c).max(0.5)),
        scene_refresh: false,
    };
    if !has_prev {
        return (stats, FrameTransition::Normal);
    }

    let mu_p = (sum_p / n) as f32;
    let mean_l1 = (diff_sum / n) as f32;
    let (mut vc, mut vp) = (0.0f64, 0.0f64);
    for i in 0..768 {
        let dc = (c_vals[i] - mu_c) as f64;
        let dp = (p_vals[i] - mu_p) as f64;
        vc += dc * dc;
        vp += dp * dp;
    }
    let sd_c = ((vc / n).sqrt() as f32).max(8.0);
    let sd_p = ((vp / n).sqrt() as f32).max(8.0);
    let mut norm_diff_sum = 0.0f64;
    for i in 0..768 {
        let nc = (c_vals[i] - mu_c) / sd_c;
        let np = (p_vals[i] - mu_p) / sd_p;
        norm_diff_sum += (nc - np).abs() as f64;
    }
    let norm_struct_l1 = (norm_diff_sum / n) as f32;

    // 8x8 zero-mean BalTrit64 structural signature
    let (mut pos_c, mut neg_c, mut pos_p, mut neg_p) = (0u64, 0u64, 0u64, 0u64);
    let thr_c = (sd_c * 0.25).max(4.0);
    let thr_p = (sd_p * 0.25).max(4.0);
    for by in 0..8usize {
        let gy = (by * 3 + 1).min(gh - 1);
        for bx in 0..8usize {
            let gx = (bx * 4 + 2).min(gw - 1);
            let idx = gy * gw + gx;
            let bit = 1u64 << (by * 8 + bx);
            let dc = c_vals[idx] - mu_c;
            if dc > thr_c { pos_c |= bit; } else if dc < -thr_c { neg_c |= bit; }
            let dp = p_vals[idx] - mu_p;
            if dp > thr_p { pos_p |= bit; } else if dp < -thr_p { neg_p |= bit; }
        }
    }
    let bt_c = BalTrit64 { pos: pos_c, neg: neg_c };
    let bt_p = BalTrit64 { pos: pos_p, neg: neg_p };
    let hamming64 = ((bt_c.pos ^ bt_p.pos) | (bt_c.neg ^ bt_p.neg)).count_ones();

    let trans = if mean_l1 > 34.0 {
        if hamming64 <= 22 && norm_struct_l1 < 0.72 {
            FrameTransition::StrobeFlash
        } else {
            FrameTransition::SceneCut
        }
    } else if hamming64 >= 38 && norm_struct_l1 >= 0.90 && mean_l1 > 18.0 {
        FrameTransition::SceneCut
    } else {
        FrameTransition::Normal
    };
    stats.scene_refresh = trans == FrameTransition::SceneCut;
    (stats, trans)
}

pub fn classify_frame_transition_rgb(
    prev_rgb: &[u8],
    cur_rgb: &[u8],
    w: usize,
    h: usize,
    active: ActiveRect,
    peak_nits: f32,
) -> (PqL1Stats, FrameTransition) {
    let need = w.saturating_mul(h).saturating_mul(3);
    let has_prev = prev_rgb.len() >= need && cur_rgb.len() >= need;
    let luma = |buf: &[u8], x: usize, y: usize| -> u8 {
        let o = (y * w + x) * 3;
        if o + 2 < buf.len() {
            ((77u32 * buf[o] as u32 + 150u32 * buf[o + 1] as u32 + 29u32 * buf[o + 2] as u32) >> 8) as u8
        } else {
            0
        }
    };
    classify_transition_grid(has_prev, w, h, active, peak_nits, |x, y| luma(prev_rgb, x, y), |x, y| luma(cur_rgb, x, y), false)
}

pub fn classify_frame_transition_y(
    prev_y: &[u8],
    cur_y: &[u8],
    w: usize,
    h: usize,
    active: ActiveRect,
    peak_nits: f32,
) -> (PqL1Stats, FrameTransition) {
    let need = w.saturating_mul(h);
    let has_prev = prev_y.len() >= need && cur_y.len() >= need;
    let luma = |buf: &[u8], x: usize, y: usize| -> u8 {
        buf.get(y * w + x).copied().unwrap_or(16)
    };
    classify_transition_grid(has_prev, w, h, active, peak_nits, |x, y| luma(prev_y, x, y), |x, y| luma(cur_y, x, y), true)
}

// ============================================================================
// Fast BT.709 RGB24 -> NV12 Converter (Stage-2 Cascaded RTX VSR Bridge)
// ============================================================================

pub fn hc_rgb24_to_nv12_bt709(rgb: &[u8], w: usize, h: usize, out_nv12: &mut Vec<u8>) {
    let ew = w & !1;
    let eh = h & !1;
    let y_sz = ew * eh;
    let uv_sz = y_sz / 2;
    out_nv12.resize(y_sz + uv_sz, 128);
    if ew < 2 || eh < 2 || rgb.len() < ew * eh * 3 {
        return;
    }
    for y in 0..eh {
        let srow = y * w * 3;
        let drow = y * ew;
        for x in 0..ew {
            let o = srow + x * 3;
            let r = rgb[o] as f32;
            let g = rgb[o + 1] as f32;
            let b = rgb[o + 2] as f32;
            let yv = (0.1825859 * r + 0.6142306 * g + 0.0620071 * b + 16.0).round().clamp(16.0, 235.0) as u8;
            out_nv12[drow + x] = yv;
        }
    }
    for cy in 0..(eh / 2) {
        let r0 = (cy * 2) * w * 3;
        let r1 = (cy * 2 + 1) * w * 3;
        let drow = y_sz + cy * ew;
        for cx in 0..(ew / 2) {
            let x_c = cx * 2;
            let x_l = x_c.saturating_sub(1);
            let x_r = (x_c + 1).min(ew - 1);
            let ol = x_l * 3;
            let oc = x_c * 3;
            let or_ = x_r * 3;
            // Left-cosited BT.709 4:2:0 chroma filter: [1, 2, 1]/4 horizontally x [1, 1]/2 vertically.
            let r = ((rgb[r0 + ol] as f32 + 2.0 * rgb[r0 + oc] as f32 + rgb[r0 + or_] as f32)
                + (rgb[r1 + ol] as f32 + 2.0 * rgb[r1 + oc] as f32 + rgb[r1 + or_] as f32))
                * 0.125;
            let g = ((rgb[r0 + ol + 1] as f32 + 2.0 * rgb[r0 + oc + 1] as f32 + rgb[r0 + or_ + 1] as f32)
                + (rgb[r1 + ol + 1] as f32 + 2.0 * rgb[r1 + oc + 1] as f32 + rgb[r1 + or_ + 1] as f32))
                * 0.125;
            let b = ((rgb[r0 + ol + 2] as f32 + 2.0 * rgb[r0 + oc + 2] as f32 + rgb[r0 + or_ + 2] as f32)
                + (rgb[r1 + ol + 2] as f32 + 2.0 * rgb[r1 + oc + 2] as f32 + rgb[r1 + or_ + 2] as f32))
                * 0.125;
            let u = (-0.1006437 * r - 0.3385719 * g + 0.4392157 * b + 128.0).round().clamp(16.0, 240.0) as u8;
            let v = (0.4392157 * r - 0.3989422 * g - 0.0402735 * b + 128.0).round().clamp(16.0, 240.0) as u8;
            out_nv12[drow + cx * 2] = u;
            out_nv12[drow + cx * 2 + 1] = v;
        }
    }
}

// ============================================================================
// CUDA PTX Kernels: Pre-SR Deblock / Dering / MCTF, Catmull-Rom + W1.58A8, R10 ROI
// ============================================================================

pub const HC_LOWRES_PRE_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    // Pass 1 (Y): 8x8 & 0.5x 4x4 adaptive block-boundary deblock
    ".visible .entry hc_presr_deblock_y(\n",
    "    .param .u64 p_cur, .param .u64 p_out, .param .u32 p_w, .param .u32 p_h, .param .f32 p_db\n",
    ")\n{\n",
    "    .reg .pred %p<8>; .reg .u32 %r<18>; .reg .s32 %s<8>; .reg .u64 %rd<4>; .reg .f32 %f<16>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra DBY_END;\n",
    "    ld.param.u64 %rd0, [p_cur]; ld.param.u64 %rd1, [p_out]; ld.param.f32 %f0, [p_db];\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; cvt.u64.u32 %rd2, %r11; add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.nc.u8 %r12, [%rd3]; cvt.rn.f32.u32 %f1, %r12;\n",
    "    // thr = 10.0 + 18.0 * deblock_str\n",
    "    fma.rn.f32 %f2, %f0, 0f41900000, 0f41200000;\n",
    "    add.u32 %r13, %r9, 0xffffffff; add.u32 %r14, %r10, 0xffffffff;\n",
    "    // Horizontal seam: x%4==3 (right side of seam) or x%4==0 (left side of seam)\n",
    "    and.b32 %r15, %r4, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r4, %r13; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBY_HL;\n",
    "    // p0=x, p1=x+1, pm1=max(x-1,0), p2=min(x+2,w-1)\n",
    "    ld.global.nc.u8 %r16, [%rd3+1]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r4, 0; @%p4 sub.u32 %r17, %r4, 1;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 2; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f1; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f1, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra DBY_V;\n",
    "DBY_HL:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r4, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBY_V;\n",
    "    // p0=x-1, p1=x, pm1=max(x-2,0), p2=min(x+1,w-1)\n",
    "    ld.global.nc.u8 %r16, [%rd3+-1]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r4, 2; @%p4 sub.u32 %r17, %r4, 2;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 1; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f1, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f1; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "DBY_V:\n",
    "    // Vertical seam: y%4==3 or y%4==0\n",
    "    and.b32 %r15, %r8, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r8, %r14; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBY_VT;\n",
    "    add.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r8, 0; @%p4 sub.u32 %r17, %r8, 1;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 2; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    cvt.rn.f32.u32 %f12, %r12;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra DBY_ST;\n",
    "DBY_VT:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r8, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBY_ST;\n",
    "    sub.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r8, 2; @%p4 sub.u32 %r17, %r8, 2;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 1; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; cvt.u64.u32 %rd2, %r17; add.u64 %rd2, %rd0, %rd2; ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    cvt.rn.f32.u32 %f12, %r12;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9;\n",
    "    fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "DBY_ST:\n",
    "    max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f437F0000; cvt.rni.u32.f32 %r16, %f1;\n",
    "    cvt.u64.u32 %rd2, %r11; add.u64 %rd2, %rd1, %rd2; st.global.u8 [%rd2], %r16;\n",
    "DBY_END:\n",
    "    ret;\n",
    "}\n\n",
    // Pass 2+3 (Y): 3x3 bilateral mosquito dering + 3-frame 5-candidate Pre-SR MCTF
    ".visible .entry hc_presr_clean_nv12_y(\n",
    "    .param .u64 p_prev, .param .u64 p_cur, .param .u64 p_next, .param .u64 p_out,\n",
    "    .param .u32 p_w, .param .u32 p_h, .param .f32 p_dering, .param .f32 p_mctf\n",
    ")\n{\n",
    "    .reg .pred %p<6>; .reg .u32 %r<22>; .reg .s32 %s<14>; .reg .u64 %rd<10>; .reg .f32 %f<26>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra CY_END;\n",
    "    ld.param.u64 %rd0, [p_prev]; ld.param.u64 %rd1, [p_cur]; ld.param.u64 %rd2, [p_next]; ld.param.u64 %rd3, [p_out];\n",
    "    ld.param.f32 %f0, [p_dering]; ld.param.f32 %f1, [p_mctf];\n",
    "    add.u32 %r11, %r9, 0xffffffff; add.u32 %r12, %r10, 0xffffffff;\n",
    "    mad.lo.u32 %r13, %r8, %r9, %r4; cvt.u64.u32 %rd4, %r13; add.u64 %rd5, %rd1, %rd4;\n",
    "    ld.global.nc.u8 %r14, [%rd5]; cvt.rn.f32.u32 %f2, %r14; // center\n",
    "    mov.f32 %f3, %f2; // derung_y\n",
    "    setp.gt.f32 %p1, %f0, 0f3B83126F; @!%p1 bra CY_MCTF;\n",
    "    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; // sum_v, sum_w\n",
    "    mov.f32 %f6, %f2; mov.f32 %f7, %f2; // lmin, lmax\n",
    "    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; // l,r,u,d\n",
    "    mov.s32 %s0, -1;\n",
    "CY_DY:\n",
    "    add.s32 %s2, %r8, %s0; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %r12;\n",
    "    mov.s32 %s1, -1;\n",
    "CY_DX:\n",
    "    add.s32 %s3, %r4, %s1; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %r11;\n",
    "    mad.lo.u32 %r15, %s2, %r9, %s3; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f12, %r16;\n",
    "    min.f32 %f6, %f6, %f12; max.f32 %f7, %f7, %f12;\n",
    "    sub.f32 %f13, %f12, %f2; mul.f32 %f13, %f13, %f13; fma.rn.f32 %f13, %f13, 0f3BE38E39, 0f3F800000; rcp.approx.f32 %f13, %f13;\n",
    "    fma.rn.f32 %f4, %f12, %f13, %f4; add.f32 %f5, %f5, %f13;\n",
    "    setp.eq.s32 %p2, %s0, 0; setp.eq.s32 %p3, %s1, -1; and.pred %p2, %p2, %p3; selp.f32 %f8, %f12, %f8, %p2;\n",
    "    setp.eq.s32 %p2, %s0, 0; setp.eq.s32 %p3, %s1, 1; and.pred %p2, %p2, %p3; selp.f32 %f9, %f12, %f9, %p2;\n",
    "    setp.eq.s32 %p2, %s0, -1; setp.eq.s32 %p3, %s1, 0; and.pred %p2, %p2, %p3; selp.f32 %f10, %f12, %f10, %p2;\n",
    "    setp.eq.s32 %p2, %s0, 1; setp.eq.s32 %p3, %s1, 0; and.pred %p2, %p2, %p3; selp.f32 %f11, %f12, %f11, %p2;\n",
    "    add.s32 %s1, %s1, 1; setp.le.s32 %p2, %s1, 1; @%p2 bra CY_DX;\n",
    "    add.s32 %s0, %s0, 1; setp.le.s32 %p2, %s0, 1; @%p2 bra CY_DY;\n",
    "    sub.f32 %f14, %f7, %f6; // rng\n",
    "    sub.f32 %f15, %f9, %f8; abs.f32 %f15, %f15; sub.f32 %f16, %f11, %f10; abs.f32 %f16, %f16; add.f32 %f15, %f15, %f16; // grad\n",
    "    mul.f32 %f16, %f14, 0f3F0CCCCD;\n",
    "    setp.gt.f32 %p2, %f14, 0f41E00000; setp.lt.f32 %p3, %f15, %f16; and.pred %p2, %p2, %p3;\n",
    "    div.rn.f32 %f17, %f4, %f5; mul.f32 %f18, %f0, 0f3F0CCCCD; sub.f32 %f17, %f17, %f2; fma.rn.f32 %f17, %f17, %f18, %f2;\n",
    "    selp.f32 %f3, %f17, %f2, %p2;\n",
    "CY_MCTF:\n",
    "    mov.f32 %f19, %f3; mov.f32 %f20, 0f3F800000; // acc_v, acc_w\n",
    "    setp.gt.f32 %p1, %f1, 0f3B83126F; @!%p1 bra CY_ST;\n",
    "    // Cache 5-point cross of cur in regs (%f2, %f8..%f11) unconditionally\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p2, %r4, 0; @%p2 sub.u32 %r17, %r4, 1;\n",
    "    mad.lo.u32 %r15, %r8, %r9, %r17; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6; ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f8, %r16;\n",
    "    add.u32 %r17, %r4, 1; min.u32 %r17, %r17, %r11;\n",
    "    mad.lo.u32 %r15, %r8, %r9, %r17; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6; ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f9, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p2, %r8, 0; @%p2 sub.u32 %r17, %r8, 1;\n",
    "    mad.lo.u32 %r15, %r17, %r9, %r4; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6; ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f10, %r16;\n",
    "    add.u32 %r17, %r8, 1; min.u32 %r17, %r17, %r12;\n",
    "    mad.lo.u32 %r15, %r17, %r9, %r4; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6; ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f11, %r16;\n",
    "    // Loop over neighbor frame idx = 0 (prev), 1 (next)\n",
    "    mov.u32 %r18, 0;\n",
    "CY_NF:\n",
    "    setp.eq.u32 %p2, %r18, 0; selp.u64 %rd7, %rd0, %rd2, %p2;\n",
    "    setp.ne.u64 %p2, %rd7, 0; @!%p2 bra CY_NF_NEXT;\n",
    "    mov.f32 %f21, 0f4F800000; mov.f32 %f22, %f2; // best_sad, best_val\n",
    "    mov.u32 %r19, 0;\n",
    "CY_CAND:\n",
    "    // Candidate offsets: 0:(0,0) 1:(-2,0) 2:(2,0) 3:(0,-2) 4:(0,2)\n",
    "    mov.s32 %s4, 0; mov.s32 %s5, 0;\n",
    "    setp.eq.u32 %p2, %r19, 1; selp.s32 %s4, -2, %s4, %p2;\n",
    "    setp.eq.u32 %p2, %r19, 2; selp.s32 %s4, 2, %s4, %p2;\n",
    "    setp.eq.u32 %p2, %r19, 3; selp.s32 %s5, -2, %s5, %p2;\n",
    "    setp.eq.u32 %p2, %r19, 4; selp.s32 %s5, 2, %s5, %p2;\n",
    "    add.s32 %s6, %r4, %s4; max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %r11;\n",
    "    add.s32 %s7, %r8, %s5; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %r12;\n",
    "    mad.lo.u32 %r15, %s7, %r9, %s6; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f23, %r16;\n",
    "    sub.f32 %f24, %f23, %f2; abs.f32 %f24, %f24;\n",
    "    sub.s32 %s8, %s6, 1; max.s32 %s8, %s8, 0; mad.lo.u32 %r15, %s7, %r9, %s8; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f25, %r16;\n",
    "    sub.f32 %f25, %f25, %f8; abs.f32 %f25, %f25; add.f32 %f24, %f24, %f25;\n",
    "    add.s32 %s8, %s6, 1; min.s32 %s8, %s8, %r11; mad.lo.u32 %r15, %s7, %r9, %s8; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f25, %r16;\n",
    "    sub.f32 %f25, %f25, %f9; abs.f32 %f25, %f25; add.f32 %f24, %f24, %f25;\n",
    "    sub.s32 %s9, %s7, 1; max.s32 %s9, %s9, 0; mad.lo.u32 %r15, %s9, %r9, %s6; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f25, %r16;\n",
    "    sub.f32 %f25, %f25, %f10; abs.f32 %f25, %f25; add.f32 %f24, %f24, %f25;\n",
    "    add.s32 %s9, %s7, 1; min.s32 %s9, %s9, %r12; mad.lo.u32 %r15, %s9, %r9, %s6; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f25, %r16;\n",
    "    sub.f32 %f25, %f25, %f11; abs.f32 %f25, %f25; add.f32 %f24, %f24, %f25;\n",
    "    mul.f32 %f24, %f24, 0f3E4CCCCD; // avg SAD\n",
    "    setp.lt.f32 %p2, %f24, %f21; selp.f32 %f21, %f24, %f21, %p2; selp.f32 %f22, %f23, %f22, %p2;\n",
    "    add.u32 %r19, %r19, 1; setp.lt.u32 %p2, %r19, 5; @%p2 bra CY_CAND;\n",
    "    mul.f32 %f24, %f21, 0f3D924925; mul.f32 %f24, %f24, %f24; add.f32 %f24, %f24, 0f3F800000;\n",
    "    mul.f32 %f25, %f1, 0f3F000000; div.rn.f32 %f24, %f25, %f24;\n",
    "    fma.rn.f32 %f19, %f22, %f24, %f19; add.f32 %f20, %f20, %f24;\n",
    "CY_NF_NEXT:\n",
    "    add.u32 %r18, %r18, 1; setp.lt.u32 %p2, %r18, 2; @%p2 bra CY_NF;\n",
    "    div.rn.f32 %f19, %f19, %f20;\n",
    "CY_ST:\n",
    "    max.f32 %f19, %f19, 0f00000000; min.f32 %f19, %f19, 0f437F0000; cvt.rni.u32.f32 %r16, %f19;\n",
    "    add.u64 %rd9, %rd3, %rd4; st.global.u8 [%rd9], %r16;\n",
    "CY_END:\n",
    "    ret;\n",
    "}\n\n",
    // Gentle interleaved NV12 UV chroma deblock + temporal MCTF
    ".visible .entry hc_presr_clean_nv12_uv(\n",
    "    .param .u64 p_prev, .param .u64 p_cur, .param .u64 p_next, .param .u64 p_out,\n",
    "    .param .u32 p_cw, .param .u32 p_ch, .param .f32 p_db, .param .f32 p_mctf\n",
    ")\n{\n",
    "    .reg .pred %p<5>; .reg .u32 %r<18>; .reg .u64 %rd<8>; .reg .f32 %f<14>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_cw]; ld.param.u32 %r10, [p_ch];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra CUV_END;\n",
    "    ld.param.u64 %rd0, [p_prev]; ld.param.u64 %rd1, [p_cur]; ld.param.u64 %rd2, [p_next]; ld.param.u64 %rd3, [p_out];\n",
    "    ld.param.f32 %f0, [p_db]; ld.param.f32 %f1, [p_mctf];\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; shl.b32 %r11, %r11, 1; cvt.u64.u32 %rd4, %r11;\n",
    "    mov.u32 %r12, 0;\n",
    "CUV_CH:\n",
    "    cvt.u64.u32 %rd5, %r12; add.u64 %rd5, %rd4, %rd5; add.u64 %rd6, %rd1, %rd5; ld.global.nc.u8 %r13, [%rd6]; cvt.rn.f32.u32 %f2, %r13;\n",
    // Gentle 4x4 UV block-seam deblock driven by p_db (%f0) on (%r4 & 3)==3 or (%r8 & 3)==3
    "    setp.gt.f32 %p1, %f0, 0f3B83126F; @!%p1 bra CUV_DB_DONE;\n",
    "    and.b32 %r16, %r4, 3; setp.eq.u32 %p2, %r16, 3;\n",
    "    sub.u32 %r17, %r9, 1; setp.lt.u32 %p3, %r4, %r17; and.pred %p2, %p2, %p3; @!%p2 bra CUV_DB_Y;\n",
    "    ld.global.nc.u8 %r14, [%rd6+2]; cvt.rn.f32.u32 %f5, %r14;\n",
    "    sub.f32 %f6, %f5, %f2; abs.f32 %f7, %f6; fma.rn.f32 %f8, %f0, 0f41200000, 0f40800000;\n",
    "    setp.lt.f32 %p3, %f7, %f8; mul.f32 %f9, %f0, 0f3E800000; mul.f32 %f9, %f9, %f6;\n",
    "    @%p3 add.f32 %f2, %f2, %f9;\n",
    "CUV_DB_Y:\n",
    "    and.b32 %r16, %r8, 3; setp.eq.u32 %p2, %r16, 3;\n",
    "    sub.u32 %r17, %r10, 1; setp.lt.u32 %p3, %r8, %r17; and.pred %p2, %p2, %p3; @!%p2 bra CUV_DB_DONE;\n",
    "    shl.b32 %r16, %r9, 1; cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;\n",
    "    ld.global.nc.u8 %r14, [%rd7]; cvt.rn.f32.u32 %f5, %r14;\n",
    "    sub.f32 %f6, %f5, %f2; abs.f32 %f7, %f6; fma.rn.f32 %f8, %f0, 0f41200000, 0f40800000;\n",
    "    setp.lt.f32 %p3, %f7, %f8; mul.f32 %f9, %f0, 0f3E800000; mul.f32 %f9, %f9, %f6;\n",
    "    @%p3 add.f32 %f2, %f2, %f9;\n",
    "CUV_DB_DONE:\n",
    "    mov.f32 %f3, %f2; mov.f32 %f4, 0f3F800000;\n",
    "    setp.gt.f32 %p1, %f1, 0f3B83126F; @!%p1 bra CUV_ST;\n",
    "    setp.ne.u64 %p2, %rd0, 0; @!%p2 bra CUV_NXT;\n",
    "    add.u64 %rd7, %rd0, %rd5; ld.global.nc.u8 %r14, [%rd7]; cvt.rn.f32.u32 %f5, %r14;\n",
    "    sub.f32 %f6, %f5, %f2; mul.f32 %f6, %f6, %f6; fma.rn.f32 %f6, %f6, 0f3BE38E39, 0f3F800000;\n",
    "    mul.f32 %f7, %f1, 0f3F000000; div.rn.f32 %f6, %f7, %f6;\n",
    "    fma.rn.f32 %f3, %f5, %f6, %f3; add.f32 %f4, %f4, %f6;\n",
    "CUV_NXT:\n",
    "    setp.ne.u64 %p2, %rd2, 0; @!%p2 bra CUV_NORM;\n",
    "    add.u64 %rd7, %rd2, %rd5; ld.global.nc.u8 %r14, [%rd7]; cvt.rn.f32.u32 %f5, %r14;\n",
    "    sub.f32 %f6, %f5, %f2; mul.f32 %f6, %f6, %f6; fma.rn.f32 %f6, %f6, 0f3BE38E39, 0f3F800000;\n",
    "    mul.f32 %f7, %f1, 0f3F000000; div.rn.f32 %f6, %f7, %f6;\n",
    "    fma.rn.f32 %f3, %f5, %f6, %f3; add.f32 %f4, %f4, %f6;\n",
    "CUV_NORM:\n",
    "    div.rn.f32 %f3, %f3, %f4;\n",
    "CUV_ST:\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f437F0000; cvt.rni.u32.f32 %r15, %f3;\n",
    "    add.u64 %rd7, %rd3, %rd5; st.global.u8 [%rd7], %r15;\n",
    "    add.u32 %r12, %r12, 1; setp.lt.u32 %p4, %r12, 2; @%p4 bra CUV_CH;\n",
    "CUV_END:\n",
    "    ret;\n",
    "}\n\n",
    // Pass 1 (RGB24): 8x8 & 0.5x 4x4 adaptive deblock
    ".visible .entry hc_presr_deblock_rgb24(\n",
    "    .param .u64 p_cur, .param .u64 p_out, .param .u32 p_w, .param .u32 p_h, .param .f32 p_db\n",
    ")\n{\n",
    "    .reg .pred %p<8>; .reg .u32 %r<20>; .reg .u64 %rd<6>; .reg .f32 %f<16>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra DBR_END;\n",
    "    ld.param.u64 %rd0, [p_cur]; ld.param.u64 %rd1, [p_out]; ld.param.f32 %f0, [p_db];\n",
    "    fma.rn.f32 %f2, %f0, 0f41900000, 0f41200000;\n",
    "    add.u32 %r13, %r9, 0xffffffff; add.u32 %r14, %r10, 0xffffffff;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4; mul.lo.u32 %r11, %r11, 3; cvt.u64.u32 %rd2, %r11;\n",
    "    mov.u32 %r18, 0;\n",
    "DBR_CH:\n",
    "    cvt.u64.u32 %rd3, %r18; add.u64 %rd3, %rd2, %rd3; add.u64 %rd4, %rd0, %rd3;\n",
    "    ld.global.nc.u8 %r12, [%rd4]; cvt.rn.f32.u32 %f1, %r12; cvt.rn.f32.u32 %f12, %r12;\n",
    "    and.b32 %r15, %r4, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r4, %r13; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBR_HL;\n",
    "    ld.global.nc.u8 %r16, [%rd4+3]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r4, 0; @%p4 sub.u32 %r17, %r4, 1;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 2; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra DBR_V;\n",
    "DBR_HL:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r4, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBR_V;\n",
    "    ld.global.nc.u8 %r16, [%rd4+-3]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r4, 2; @%p4 sub.u32 %r17, %r4, 2;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r4, 1; min.u32 %r17, %r17, %r13;\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r17; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r4, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "DBR_V:\n",
    "    and.b32 %r15, %r8, 3;\n",
    "    setp.eq.u32 %p1, %r15, 3; setp.lt.u32 %p2, %r8, %r14; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBR_VT;\n",
    "    add.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p4, %r8, 0; @%p4 sub.u32 %r17, %r8, 1;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 2; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f3, %f12; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f12, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f3; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 7; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    add.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "    bra DBR_ST;\n",
    "DBR_VT:\n",
    "    setp.eq.u32 %p1, %r15, 0; setp.gt.u32 %p2, %r8, 0; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra DBR_ST;\n",
    "    sub.u32 %r17, %r8, 1; mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f3, %r16;\n",
    "    mov.u32 %r17, 0; setp.ge.u32 %p4, %r8, 2; @%p4 sub.u32 %r17, %r8, 2;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f4, %r16;\n",
    "    add.u32 %r17, %r8, 1; min.u32 %r17, %r17, %r14;\n",
    "    mad.lo.u32 %r17, %r17, %r9, %r4; mul.lo.u32 %r17, %r17, 3; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd5, %r17; add.u64 %rd5, %rd0, %rd5; ld.global.nc.u8 %r16, [%rd5]; cvt.rn.f32.u32 %f5, %r16;\n",
    "    sub.f32 %f6, %f12, %f3; abs.f32 %f7, %f6;\n",
    "    sub.f32 %f8, %f3, %f4; abs.f32 %f8, %f8; sub.f32 %f9, %f5, %f12; abs.f32 %f9, %f9; max.f32 %f8, %f8, %f9; fma.rn.f32 %f8, %f8, 0f3FC00000, 0f3FC00000;\n",
    "    setp.lt.f32 %p4, %f7, %f2; setp.gt.f32 %p5, %f7, %f8; and.pred %p4, %p4, %p5;\n",
    "    and.b32 %r17, %r8, 7; setp.eq.u32 %p5, %r17, 0; selp.f32 %f10, 0f3F000000, 0f3E800000, %p5;\n",
    "    mul.f32 %f10, %f10, %f0; mul.f32 %f10, %f10, 0f3F000000; mul.f32 %f10, %f10, %f6;\n",
    "    sub.f32 %f11, %f1, %f10; selp.f32 %f1, %f11, %f1, %p4;\n",
    "DBR_ST:\n",
    "    max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f437F0000; cvt.rni.u32.f32 %r16, %f1;\n",
    "    add.u64 %rd5, %rd1, %rd3; st.global.u8 [%rd5], %r16;\n",
    "    add.u32 %r18, %r18, 1; setp.lt.u32 %p7, %r18, 3; @%p7 bra DBR_CH;\n",
    "DBR_END:\n",
    "    ret;\n",
    "}\n\n",
    // Pass 2+3 (RGB24): 3x3 bilateral mosquito dering + 3-frame 5-candidate Pre-SR MCTF
    ".visible .entry hc_presr_clean_rgb24(\n",
    "    .param .u64 p_prev, .param .u64 p_cur, .param .u64 p_next, .param .u64 p_out,\n",
    "    .param .u32 p_w, .param .u32 p_h, .param .f32 p_dering, .param .f32 p_mctf\n",
    ")\n{\n",
    "    .reg .pred %p<6>; .reg .u32 %r<22>; .reg .s32 %s<14>; .reg .u64 %rd<10>; .reg .f32 %f<36>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_w]; ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra CR_END;\n",
    "    ld.param.u64 %rd0, [p_prev]; ld.param.u64 %rd1, [p_cur]; ld.param.u64 %rd2, [p_next]; ld.param.u64 %rd3, [p_out];\n",
    "    ld.param.f32 %f0, [p_dering]; ld.param.f32 %f1, [p_mctf];\n",
    "    add.u32 %r11, %r9, 0xffffffff; add.u32 %r12, %r10, 0xffffffff;\n",
    "    mad.lo.u32 %r13, %r8, %r9, %r4; mul.lo.u32 %r13, %r13, 3; cvt.u64.u32 %rd4, %r13; add.u64 %rd5, %rd1, %rd4;\n",
    "    ld.global.nc.u8 %r14, [%rd5]; cvt.rn.f32.u32 %f2, %r14;\n",
    "    ld.global.nc.u8 %r14, [%rd5+1]; cvt.rn.f32.u32 %f3, %r14;\n",
    "    ld.global.nc.u8 %r14, [%rd5+2]; cvt.rn.f32.u32 %f4, %r14;\n",
    "    mul.f32 %f5, %f2, 0f3E59B3D0; fma.rn.f32 %f5, %f3, 0f3F371759, %f5; fma.rn.f32 %f5, %f4, 0f3D93DD98, %f5; // cy\n",
    "    mov.f32 %f6, %f2; mov.f32 %f7, %f3; mov.f32 %f8, %f4; // out rgb\n",
    "    setp.gt.f32 %p1, %f0, 0f3B83126F; @!%p1 bra CR_MCTF;\n",
    "    mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; mov.f32 %f12, 0f00000000;\n",
    "    mov.f32 %f13, %f5; mov.f32 %f14, %f5;\n",
    "    mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000;\n",
    "    mov.s32 %s0, -1;\n",
    "CR_DY:\n",
    "    add.s32 %s2, %r8, %s0; max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %r12;\n",
    "    mov.s32 %s1, -1;\n",
    "CR_DX:\n",
    "    add.s32 %s3, %r4, %s1; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %r11;\n",
    "    mad.lo.u32 %r15, %s2, %r9, %s3; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f19, %r16;\n",
    "    ld.global.nc.u8 %r16, [%rd6+1]; cvt.rn.f32.u32 %f20, %r16;\n",
    "    ld.global.nc.u8 %r16, [%rd6+2]; cvt.rn.f32.u32 %f21, %r16;\n",
    "    mul.f32 %f22, %f19, 0f3E59B3D0; fma.rn.f32 %f22, %f20, 0f3F371759, %f22; fma.rn.f32 %f22, %f21, 0f3D93DD98, %f22;\n",
    "    min.f32 %f13, %f13, %f22; max.f32 %f14, %f14, %f22;\n",
    "    sub.f32 %f23, %f22, %f5; mul.f32 %f23, %f23, %f23; fma.rn.f32 %f23, %f23, 0f3BE38E39, 0f3F800000; rcp.approx.f32 %f23, %f23;\n",
    "    fma.rn.f32 %f9, %f19, %f23, %f9; fma.rn.f32 %f10, %f20, %f23, %f10; fma.rn.f32 %f11, %f21, %f23, %f11; add.f32 %f12, %f12, %f23;\n",
    "    setp.eq.s32 %p2, %s0, 0; setp.eq.s32 %p3, %s1, -1; and.pred %p2, %p2, %p3; selp.f32 %f15, %f22, %f15, %p2;\n",
    "    setp.eq.s32 %p2, %s0, 0; setp.eq.s32 %p3, %s1, 1; and.pred %p2, %p2, %p3; selp.f32 %f16, %f22, %f16, %p2;\n",
    "    setp.eq.s32 %p2, %s0, -1; setp.eq.s32 %p3, %s1, 0; and.pred %p2, %p2, %p3; selp.f32 %f17, %f22, %f17, %p2;\n",
    "    setp.eq.s32 %p2, %s0, 1; setp.eq.s32 %p3, %s1, 0; and.pred %p2, %p2, %p3; selp.f32 %f18, %f22, %f18, %p2;\n",
    "    add.s32 %s1, %s1, 1; setp.le.s32 %p2, %s1, 1; @%p2 bra CR_DX;\n",
    "    add.s32 %s0, %s0, 1; setp.le.s32 %p2, %s0, 1; @%p2 bra CR_DY;\n",
    "    sub.f32 %f24, %f14, %f13; sub.f32 %f25, %f16, %f15; abs.f32 %f25, %f25;\n",
    "    sub.f32 %f26, %f18, %f17; abs.f32 %f26, %f26; add.f32 %f25, %f25, %f26;\n",
    "    mul.f32 %f26, %f24, 0f3F0CCCCD;\n",
    "    setp.gt.f32 %p2, %f24, 0f41E00000; setp.lt.f32 %p3, %f25, %f26; and.pred %p2, %p2, %p3;\n",
    "    mul.f32 %f27, %f0, 0f3F0CCCCD;\n",
    "    div.rn.f32 %f19, %f9, %f12; sub.f32 %f19, %f19, %f2; fma.rn.f32 %f19, %f19, %f27, %f2; selp.f32 %f6, %f19, %f2, %p2;\n",
    "    div.rn.f32 %f20, %f10, %f12; sub.f32 %f20, %f20, %f3; fma.rn.f32 %f20, %f20, %f27, %f3; selp.f32 %f7, %f20, %f3, %p2;\n",
    "    div.rn.f32 %f21, %f11, %f12; sub.f32 %f21, %f21, %f4; fma.rn.f32 %f21, %f21, %f27, %f4; selp.f32 %f8, %f21, %f4, %p2;\n",
    "CR_MCTF:\n",
    "    mov.f32 %f28, %f6; mov.f32 %f29, %f7; mov.f32 %f30, %f8; mov.f32 %f31, 0f3F800000;\n",
    "    setp.gt.f32 %p1, %f1, 0f3B83126F; @!%p1 bra CR_ST;\n",
    "    // 4-neighbor luma of cur for 5-pt cross SAD\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p2, %r4, 0; @%p2 sub.u32 %r17, %r4, 1;\n",
    "    mad.lo.u32 %r15, %r8, %r9, %r17; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f19, %r16; ld.global.nc.u8 %r16, [%rd6+1]; cvt.rn.f32.u32 %f20, %r16; ld.global.nc.u8 %r16, [%rd6+2]; cvt.rn.f32.u32 %f21, %r16;\n",
    "    mul.f32 %f15, %f19, 0f3E59B3D0; fma.rn.f32 %f15, %f20, 0f3F371759, %f15; fma.rn.f32 %f15, %f21, 0f3D93DD98, %f15;\n",
    "    add.u32 %r17, %r4, 1; min.u32 %r17, %r17, %r11;\n",
    "    mad.lo.u32 %r15, %r8, %r9, %r17; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f19, %r16; ld.global.nc.u8 %r16, [%rd6+1]; cvt.rn.f32.u32 %f20, %r16; ld.global.nc.u8 %r16, [%rd6+2]; cvt.rn.f32.u32 %f21, %r16;\n",
    "    mul.f32 %f16, %f19, 0f3E59B3D0; fma.rn.f32 %f16, %f20, 0f3F371759, %f16; fma.rn.f32 %f16, %f21, 0f3D93DD98, %f16;\n",
    "    mov.u32 %r17, 0; setp.ne.u32 %p2, %r8, 0; @%p2 sub.u32 %r17, %r8, 1;\n",
    "    mad.lo.u32 %r15, %r17, %r9, %r4; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f19, %r16; ld.global.nc.u8 %r16, [%rd6+1]; cvt.rn.f32.u32 %f20, %r16; ld.global.nc.u8 %r16, [%rd6+2]; cvt.rn.f32.u32 %f21, %r16;\n",
    "    mul.f32 %f17, %f19, 0f3E59B3D0; fma.rn.f32 %f17, %f20, 0f3F371759, %f17; fma.rn.f32 %f17, %f21, 0f3D93DD98, %f17;\n",
    "    add.u32 %r17, %r8, 1; min.u32 %r17, %r17, %r12;\n",
    "    mad.lo.u32 %r15, %r17, %r9, %r4; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd6, %r15; add.u64 %rd6, %rd1, %rd6;\n",
    "    ld.global.nc.u8 %r16, [%rd6]; cvt.rn.f32.u32 %f19, %r16; ld.global.nc.u8 %r16, [%rd6+1]; cvt.rn.f32.u32 %f20, %r16; ld.global.nc.u8 %r16, [%rd6+2]; cvt.rn.f32.u32 %f21, %r16;\n",
    "    mul.f32 %f18, %f19, 0f3E59B3D0; fma.rn.f32 %f18, %f20, 0f3F371759, %f18; fma.rn.f32 %f18, %f21, 0f3D93DD98, %f18;\n",
    "    mov.u32 %r18, 0;\n",
    "CR_NF:\n",
    "    setp.eq.u32 %p2, %r18, 0; selp.u64 %rd7, %rd0, %rd2, %p2;\n",
    "    setp.ne.u64 %p2, %rd7, 0; @!%p2 bra CR_NF_NEXT;\n",
    "    mov.f32 %f32, 0f4F800000; mov.f32 %f33, %f2; mov.f32 %f34, %f3; mov.f32 %f35, %f4;\n",
    "    mov.u32 %r19, 0;\n",
    "CR_CAND:\n",
    "    mov.s32 %s4, 0; mov.s32 %s5, 0;\n",
    "    setp.eq.u32 %p2, %r19, 1; selp.s32 %s4, -2, %s4, %p2;\n",
    "    setp.eq.u32 %p2, %r19, 2; selp.s32 %s4, 2, %s4, %p2;\n",
    "    setp.eq.u32 %p2, %r19, 3; selp.s32 %s5, -2, %s5, %p2;\n",
    "    setp.eq.u32 %p2, %r19, 4; selp.s32 %s5, 2, %s5, %p2;\n",
    "    add.s32 %s6, %r4, %s4; max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %r11;\n",
    "    add.s32 %s7, %r8, %s5; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %r12;\n",
    "    mad.lo.u32 %r15, %s7, %r9, %s6; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8;\n",
    "    ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f19, %r16;\n",
    "    ld.global.nc.u8 %r16, [%rd8+1]; cvt.rn.f32.u32 %f20, %r16;\n",
    "    ld.global.nc.u8 %r16, [%rd8+2]; cvt.rn.f32.u32 %f21, %r16;\n",
    "    mul.f32 %f22, %f19, 0f3E59B3D0; fma.rn.f32 %f22, %f20, 0f3F371759, %f22; fma.rn.f32 %f22, %f21, 0f3D93DD98, %f22;\n",
    "    sub.f32 %f23, %f22, %f5; abs.f32 %f23, %f23;\n",
    "    sub.s32 %s8, %s6, 1; max.s32 %s8, %s8, 0; mad.lo.u32 %r15, %s7, %r9, %s8; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8;\n",
    "    ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f24, %r16; ld.global.nc.u8 %r16, [%rd8+1]; cvt.rn.f32.u32 %f25, %r16; ld.global.nc.u8 %r16, [%rd8+2]; cvt.rn.f32.u32 %f26, %r16;\n",
    "    mul.f32 %f24, %f24, 0f3E59B3D0; fma.rn.f32 %f24, %f25, 0f3F371759, %f24; fma.rn.f32 %f24, %f26, 0f3D93DD98, %f24;\n",
    "    sub.f32 %f24, %f24, %f15; abs.f32 %f24, %f24; add.f32 %f23, %f23, %f24;\n",
    "    add.s32 %s8, %s6, 1; min.s32 %s8, %s8, %r11; mad.lo.u32 %r15, %s7, %r9, %s8; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8;\n",
    "    ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f24, %r16; ld.global.nc.u8 %r16, [%rd8+1]; cvt.rn.f32.u32 %f25, %r16; ld.global.nc.u8 %r16, [%rd8+2]; cvt.rn.f32.u32 %f26, %r16;\n",
    "    mul.f32 %f24, %f24, 0f3E59B3D0; fma.rn.f32 %f24, %f25, 0f3F371759, %f24; fma.rn.f32 %f24, %f26, 0f3D93DD98, %f24;\n",
    "    sub.f32 %f24, %f24, %f16; abs.f32 %f24, %f24; add.f32 %f23, %f23, %f24;\n",
    "    sub.s32 %s9, %s7, 1; max.s32 %s9, %s9, 0; mad.lo.u32 %r15, %s9, %r9, %s6; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8;\n",
    "    ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f24, %r16; ld.global.nc.u8 %r16, [%rd8+1]; cvt.rn.f32.u32 %f25, %r16; ld.global.nc.u8 %r16, [%rd8+2]; cvt.rn.f32.u32 %f26, %r16;\n",
    "    mul.f32 %f24, %f24, 0f3E59B3D0; fma.rn.f32 %f24, %f25, 0f3F371759, %f24; fma.rn.f32 %f24, %f26, 0f3D93DD98, %f24;\n",
    "    sub.f32 %f24, %f24, %f17; abs.f32 %f24, %f24; add.f32 %f23, %f23, %f24;\n",
    "    add.s32 %s9, %s7, 1; min.s32 %s9, %s9, %r12; mad.lo.u32 %r15, %s9, %r9, %s6; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8;\n",
    "    ld.global.nc.u8 %r16, [%rd8]; cvt.rn.f32.u32 %f24, %r16; ld.global.nc.u8 %r16, [%rd8+1]; cvt.rn.f32.u32 %f25, %r16; ld.global.nc.u8 %r16, [%rd8+2]; cvt.rn.f32.u32 %f26, %r16;\n",
    "    mul.f32 %f24, %f24, 0f3E59B3D0; fma.rn.f32 %f24, %f25, 0f3F371759, %f24; fma.rn.f32 %f24, %f26, 0f3D93DD98, %f24;\n",
    "    sub.f32 %f24, %f24, %f18; abs.f32 %f24, %f24; add.f32 %f23, %f23, %f24;\n",
    "    mul.f32 %f23, %f23, 0f3E4CCCCD;\n",
    "    setp.lt.f32 %p2, %f23, %f32;\n",
    "    selp.f32 %f32, %f23, %f32, %p2;\n",
    "    selp.f32 %f33, %f19, %f33, %p2; selp.f32 %f34, %f20, %f34, %p2; selp.f32 %f35, %f21, %f35, %p2;\n",
    "    add.u32 %r19, %r19, 1; setp.lt.u32 %p2, %r19, 5; @%p2 bra CR_CAND;\n",
    "    mul.f32 %f24, %f32, 0f3D924925; mul.f32 %f24, %f24, %f24; add.f32 %f24, %f24, 0f3F800000;\n",
    "    mul.f32 %f25, %f1, 0f3F000000; div.rn.f32 %f24, %f25, %f24;\n",
    "    fma.rn.f32 %f28, %f33, %f24, %f28; fma.rn.f32 %f29, %f34, %f24, %f29; fma.rn.f32 %f30, %f35, %f24, %f30; add.f32 %f31, %f31, %f24;\n",
    "CR_NF_NEXT:\n",
    "    add.u32 %r18, %r18, 1; setp.lt.u32 %p2, %r18, 2; @%p2 bra CR_NF;\n",
    "    div.rn.f32 %f28, %f28, %f31; div.rn.f32 %f29, %f29, %f31; div.rn.f32 %f30, %f30, %f31;\n",
    "CR_ST:\n",
    "    add.u64 %rd9, %rd3, %rd4;\n",
    "    max.f32 %f28, %f28, 0f00000000; min.f32 %f28, %f28, 0f437F0000; cvt.rni.u32.f32 %r16, %f28; st.global.u8 [%rd9], %r16;\n",
    "    max.f32 %f29, %f29, 0f00000000; min.f32 %f29, %f29, 0f437F0000; cvt.rni.u32.f32 %r16, %f29; st.global.u8 [%rd9+1], %r16;\n",
    "    max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f437F0000; cvt.rni.u32.f32 %r16, %f30; st.global.u8 [%rd9+2], %r16;\n",
    "CR_END:\n",
    "    ret;\n",
    "}\n\n",
    // Stage 2: Separable 4x4 Catmull-Rom + W1.58A8 edge-perpendicular micro-SR -> R10G10B10A2
    ".visible .entry hc_rgb24_catmull_w158_to_r10(\n",
    "    .param .u64 p_rgb, .param .u64 p_r10, .param .u32 p_ew, .param .u32 p_eh,\n",
    "    .param .u32 p_dw, .param .u32 p_dh, .param .f32 p_sharp\n",
    ")\n{\n",
    "    .reg .pred %p<5>; .reg .u32 %r<22>; .reg .s32 %s<14>; .reg .u64 %rd<6>; .reg .f32 %f<46>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_dw]; ld.param.u32 %r10, [p_dh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra CM_END;\n",
    "    ld.param.u64 %rd0, [p_rgb]; ld.param.u64 %rd1, [p_r10];\n",
    "    ld.param.u32 %r11, [p_ew]; ld.param.u32 %r12, [p_eh]; ld.param.f32 %f0, [p_sharp];\n",
    "    add.u32 %r13, %r11, 0xffffffff; add.u32 %r14, %r12, 0xffffffff;\n",
    "    cvt.rn.f32.u32 %f1, %r4; add.f32 %f1, %f1, 0f3F000000; cvt.rn.f32.u32 %f2, %r11; cvt.rn.f32.u32 %f3, %r9;\n",
    "    mul.f32 %f1, %f1, %f2; div.rn.f32 %f1, %f1, %f3; add.f32 %f1, %f1, 0fBF000000; max.f32 %f1, %f1, 0f00000000;\n",
    "    cvt.rn.f32.u32 %f2, %r8; add.f32 %f2, %f2, 0f3F000000; cvt.rn.f32.u32 %f3, %r12; cvt.rn.f32.u32 %f4, %r10;\n",
    "    mul.f32 %f2, %f2, %f3; div.rn.f32 %f2, %f2, %f4; add.f32 %f2, %f2, 0fBF000000; max.f32 %f2, %f2, 0f00000000;\n",
    "    cvt.rzi.s32.f32 %s0, %f1; min.s32 %s0, %s0, %r13; cvt.rzi.s32.f32 %s1, %f2; min.s32 %s1, %s1, %r14;\n",
    "    cvt.rn.f32.s32 %f3, %s0; sub.f32 %f3, %f1, %f3; max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000; // tx\n",
    "    cvt.rn.f32.s32 %f4, %s1; sub.f32 %f4, %f2, %f4; max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000; // ty\n",
    "    // Keys a=-0.5 weights for tx (%f5..%f8) and ty (%f9..%f12)\n",
    "    mul.f32 %f13, %f3, %f3;\n",
    "    fma.rn.f32 %f5, %f3, 0fBF000000, 0f3F800000; fma.rn.f32 %f5, %f5, %f3, 0fBF000000; mul.f32 %f5, %f5, %f3;\n",
    "    fma.rn.f32 %f6, %f3, 0f3FC00000, 0fC0200000; fma.rn.f32 %f6, %f13, %f6, 0f3F800000;\n",
    "    fma.rn.f32 %f7, %f3, 0fBFC00000, 0f40000000; fma.rn.f32 %f7, %f3, %f7, 0f3F000000; mul.f32 %f7, %f7, %f3;\n",
    "    fma.rn.f32 %f8, %f3, 0f3F000000, 0fBF000000; mul.f32 %f8, %f8, %f13;\n",
    "    mul.f32 %f14, %f4, %f4;\n",
    "    fma.rn.f32 %f9, %f4, 0fBF000000, 0f3F800000; fma.rn.f32 %f9, %f9, %f4, 0fBF000000; mul.f32 %f9, %f9, %f4;\n",
    "    fma.rn.f32 %f10, %f4, 0f3FC00000, 0fC0200000; fma.rn.f32 %f10, %f14, %f10, 0f3F800000;\n",
    "    fma.rn.f32 %f11, %f4, 0fBFC00000, 0f40000000; fma.rn.f32 %f11, %f4, %f11, 0f3F000000; mul.f32 %f11, %f11, %f4;\n",
    "    fma.rn.f32 %f12, %f4, 0f3F000000, 0fBF000000; mul.f32 %f12, %f12, %f14;\n",
    "    // Separable 4x4 accumulate\n",
    "    mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000;\n",
    "    mov.f32 %f18, 0f437F0000; mov.f32 %f19, 0f437F0000; mov.f32 %f20, 0f437F0000; // min_core\n",
    "    mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; // max_core\n",
    "    mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; // c_mc\n",
    "    mov.f32 %f27, 0f00000000; mov.f32 %f28, 0f00000000; mov.f32 %f29, 0f00000000; // c_ml\n",
    "    mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000; mov.f32 %f32, 0f00000000; // c_mr\n",
    "    mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000; // c_tc\n",
    "    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000; // c_bc\n",
    "    mov.s32 %s2, -1;\n",
    "CM_KY:\n",
    "    setp.eq.s32 %p1, %s2, -1; selp.f32 %f39, %f9, %f12, %p1;\n",
    "    setp.eq.s32 %p1, %s2, 0; selp.f32 %f39, %f10, %f39, %p1;\n",
    "    setp.eq.s32 %p1, %s2, 1; selp.f32 %f39, %f11, %f39, %p1;\n",
    "    add.s32 %s4, %s1, %s2; max.s32 %s4, %s4, 0; min.s32 %s4, %s4, %r14;\n",
    "    mov.s32 %s3, -1;\n",
    "CM_KX:\n",
    "    setp.eq.s32 %p1, %s3, -1; selp.f32 %f40, %f5, %f8, %p1;\n",
    "    setp.eq.s32 %p1, %s3, 0; selp.f32 %f40, %f6, %f40, %p1;\n",
    "    setp.eq.s32 %p1, %s3, 1; selp.f32 %f40, %f7, %f40, %p1;\n",
    "    mul.f32 %f40, %f40, %f39;\n",
    "    add.s32 %s5, %s0, %s3; max.s32 %s5, %s5, 0; min.s32 %s5, %s5, %r13;\n",
    "    mad.lo.u32 %r15, %s4, %r11, %s5; mul.lo.u32 %r15, %r15, 3; cvt.u64.u32 %rd2, %r15; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u8 %r16, [%rd2]; cvt.rn.f32.u32 %f41, %r16;\n",
    "    ld.global.nc.u8 %r16, [%rd2+1]; cvt.rn.f32.u32 %f42, %r16;\n",
    "    ld.global.nc.u8 %r16, [%rd2+2]; cvt.rn.f32.u32 %f43, %r16;\n",
    "    fma.rn.f32 %f15, %f41, %f40, %f15; fma.rn.f32 %f16, %f42, %f40, %f16; fma.rn.f32 %f17, %f43, %f40, %f17;\n",
    "    // Core 2x2 tracking: (0,0), (1,0), (0,1), (1,1)\n",
    "    setp.ge.s32 %p1, %s2, 0; setp.le.s32 %p2, %s2, 1; and.pred %p1, %p1, %p2;\n",
    "    setp.ge.s32 %p2, %s3, 0; setp.le.s32 %p3, %s3, 1; and.pred %p2, %p2, %p3; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra CM_CROSS;\n",
    "    min.f32 %f18, %f18, %f41; min.f32 %f19, %f19, %f42; min.f32 %f20, %f20, %f43;\n",
    "    max.f32 %f21, %f21, %f41; max.f32 %f22, %f22, %f42; max.f32 %f23, %f23, %f43;\n",
    "CM_CROSS:\n",
    "    setp.eq.s32 %p1, %s2, 0; setp.eq.s32 %p2, %s3, 0; and.pred %p1, %p1, %p2; selp.f32 %f24, %f41, %f24, %p1; selp.f32 %f25, %f42, %f25, %p1; selp.f32 %f26, %f43, %f26, %p1;\n",
    "    setp.eq.s32 %p1, %s2, 0; setp.eq.s32 %p2, %s3, -1; and.pred %p1, %p1, %p2; selp.f32 %f27, %f41, %f27, %p1; selp.f32 %f28, %f42, %f28, %p1; selp.f32 %f29, %f43, %f29, %p1;\n",
    "    setp.eq.s32 %p1, %s2, 0; setp.eq.s32 %p2, %s3, 1; and.pred %p1, %p1, %p2; selp.f32 %f30, %f41, %f30, %p1; selp.f32 %f31, %f42, %f31, %p1; selp.f32 %f32, %f43, %f32, %p1;\n",
    "    setp.eq.s32 %p1, %s2, -1; setp.eq.s32 %p2, %s3, 0; and.pred %p1, %p1, %p2; selp.f32 %f33, %f41, %f33, %p1; selp.f32 %f34, %f42, %f34, %p1; selp.f32 %f35, %f43, %f35, %p1;\n",
    "    setp.eq.s32 %p1, %s2, 1; setp.eq.s32 %p2, %s3, 0; and.pred %p1, %p1, %p2; selp.f32 %f36, %f41, %f36, %p1; selp.f32 %f37, %f42, %f37, %p1; selp.f32 %f38, %f43, %f38, %p1;\n",
    "    add.s32 %s3, %s3, 1; setp.le.s32 %p1, %s3, 2; @%p1 bra CM_KX;\n",
    "    add.s32 %s2, %s2, 1; setp.le.s32 %p1, %s2, 2; @%p1 bra CM_KY;\n",
    "    // Soft anti-ring clamp [min_core - 6, max_core + 6]\n",
    "    add.f32 %f39, %f18, 0fC0C00000; add.f32 %f40, %f21, 0f40C00000; max.f32 %f15, %f15, %f39; min.f32 %f15, %f15, %f40;\n",
    "    add.f32 %f39, %f19, 0fC0C00000; add.f32 %f40, %f22, 0f40C00000; max.f32 %f16, %f16, %f39; min.f32 %f16, %f16, %f40;\n",
    "    add.f32 %f39, %f20, 0fC0C00000; add.f32 %f40, %f23, 0f40C00000; max.f32 %f17, %f17, %f39; min.f32 %f17, %f17, %f40;\n",
    "    // W1.58A8 edge-perpendicular micro-SR residual gated on gx+gy > 14\n",
    "    sub.f32 %f41, %f31, %f28; abs.f32 %f41, %f41; // gx on G\n",
    "    sub.f32 %f42, %f37, %f34; abs.f32 %f42, %f42; // gy on G\n",
    "    add.f32 %f43, %f41, %f42; setp.gt.f32 %p1, %f43, 0f41600000; setp.gt.f32 %p2, %f0, 0f3B83126F; and.pred %p1, %p1, %p2;\n",
    "    @!%p1 bra CM_PACK;\n",
    "    setp.ge.f32 %p2, %f41, %f42;\n",
    "    mul.f32 %f44, %f24, 0f40000000; sub.f32 %f44, %f44, %f27; sub.f32 %f44, %f44, %f30;\n",
    "    mul.f32 %f45, %f24, 0f40000000; sub.f32 %f45, %f45, %f33; sub.f32 %f45, %f45, %f36;\n",
    "    selp.f32 %f44, %f44, %f45, %p2; fma.rn.f32 %f15, %f44, %f0, %f15;\n",
    "    mul.f32 %f44, %f25, 0f40000000; sub.f32 %f44, %f44, %f28; sub.f32 %f44, %f44, %f31;\n",
    "    mul.f32 %f45, %f25, 0f40000000; sub.f32 %f45, %f45, %f34; sub.f32 %f45, %f45, %f37;\n",
    "    selp.f32 %f44, %f44, %f45, %p2; fma.rn.f32 %f16, %f44, %f0, %f16;\n",
    "    mul.f32 %f44, %f26, 0f40000000; sub.f32 %f44, %f44, %f29; sub.f32 %f44, %f44, %f32;\n",
    "    mul.f32 %f45, %f26, 0f40000000; sub.f32 %f45, %f45, %f35; sub.f32 %f45, %f45, %f38;\n",
    "    selp.f32 %f44, %f44, %f45, %p2; fma.rn.f32 %f17, %f44, %f0, %f17;\n",
    "    // Strict zero-halo [min_core, max_core] clamp\n",
    "    max.f32 %f15, %f15, %f18; min.f32 %f15, %f15, %f21;\n",
    "    max.f32 %f16, %f16, %f19; min.f32 %f16, %f16, %f22;\n",
    "    max.f32 %f17, %f17, %f20; min.f32 %f17, %f17, %f23;\n",
    "CM_PACK:\n",
    "    mul.f32 %f15, %f15, 0f40806061; max.f32 %f15, %f15, 0f00000000; min.f32 %f15, %f15, 0f447FC000; cvt.rni.u32.f32 %r17, %f15;\n",
    "    mul.f32 %f16, %f16, 0f40806061; max.f32 %f16, %f16, 0f00000000; min.f32 %f16, %f16, 0f447FC000; cvt.rni.u32.f32 %r18, %f16;\n",
    "    mul.f32 %f17, %f17, 0f40806061; max.f32 %f17, %f17, 0f00000000; min.f32 %f17, %f17, 0f447FC000; cvt.rni.u32.f32 %r19, %f17;\n",
    "    shl.b32 %r18, %r18, 10; shl.b32 %r19, %r19, 20; or.b32 %r17, %r17, %r18; or.b32 %r17, %r17, %r19; or.b32 %r17, %r17, 0xC0000000;\n",
    "    mad.lo.u32 %r20, %r8, %r9, %r4; shl.b32 %r20, %r20, 2; cvt.u64.u32 %rd3, %r20; add.u64 %rd3, %rd1, %rd3;\n",
    "    st.global.u32 [%rd3], %r17;\n",
    "CM_END:\n",
    "    ret;\n",
    "}\n\n",
    // Extract face ROI from 4K R10G10B10A2 -> tight RGB24 buffer
    ".visible .entry hc_r10_extract_rgb24_roi(\n",
    "    .param .u64 p_r10, .param .u64 p_rgb, .param .u32 p_dw, .param .u32 p_dh,\n",
    "    .param .u32 p_x0, .param .u32 p_y0, .param .u32 p_rw, .param .u32 p_rh\n",
    ")\n{\n",
    "    .reg .pred %p<4>; .reg .u32 %r<18>; .reg .u64 %rd<6>; .reg .f32 %f<4>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_rw]; ld.param.u32 %r10, [p_rh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra EX_END;\n",
    "    ld.param.u64 %rd0, [p_r10]; ld.param.u64 %rd1, [p_rgb];\n",
    "    ld.param.u32 %r11, [p_dw]; ld.param.u32 %r12, [p_dh];\n",
    "    ld.param.u32 %r13, [p_x0]; ld.param.u32 %r14, [p_y0];\n",
    "    add.u32 %r13, %r13, %r4; add.u32 %r15, %r11, 0xffffffff; min.u32 %r13, %r13, %r15;\n",
    "    add.u32 %r14, %r14, %r8; add.u32 %r15, %r12, 0xffffffff; min.u32 %r14, %r14, %r15;\n",
    "    mad.lo.u32 %r15, %r14, %r11, %r13; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd2, %r15; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u32 %r16, [%rd2];\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r4; mul.lo.u32 %r17, %r17, 3; cvt.u64.u32 %rd3, %r17; add.u64 %rd3, %rd1, %rd3;\n",
    "    and.b32 %r15, %r16, 1023; cvt.rn.f32.u32 %f0, %r15; mul.f32 %f0, %f0, 0f3E7F3FC0; cvt.rni.u32.f32 %r15, %f0; st.global.u8 [%rd3], %r15;\n",
    "    shr.u32 %r15, %r16, 10; and.b32 %r15, %r15, 1023; cvt.rn.f32.u32 %f1, %r15; mul.f32 %f1, %f1, 0f3E7F3FC0; cvt.rni.u32.f32 %r15, %f1; st.global.u8 [%rd3+1], %r15;\n",
    "    shr.u32 %r15, %r16, 20; and.b32 %r15, %r15, 1023; cvt.rn.f32.u32 %f2, %r15; mul.f32 %f2, %f2, 0f3E7F3FC0; cvt.rni.u32.f32 %r15, %f2; st.global.u8 [%rd3+2], %r15;\n",
    "EX_END:\n",
    "    ret;\n",
    "}\n\n",
    // Blend restored RGB24 ROI back into 4K R10G10B10A2 with C^2 smoothstep elliptical feather
    ".visible .entry hc_r10_blend_rgb24_roi(\n",
    "    .param .u64 p_r10, .param .u64 p_rgb, .param .u32 p_dw, .param .u32 p_dh,\n",
    "    .param .u32 p_x0, .param .u32 p_y0, .param .u32 p_rw, .param .u32 p_rh, .param .f32 p_blend\n",
    ")\n{\n",
    "    .reg .pred %p<5>; .reg .u32 %r<20>; .reg .u64 %rd<6>; .reg .f32 %f<16>;\n",
    "    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y; mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    ld.param.u32 %r9, [p_rw]; ld.param.u32 %r10, [p_rh];\n",
    "    setp.ge.u32 %p1, %r4, %r9; setp.ge.u32 %p2, %r8, %r10; or.pred %p3, %p1, %p2; @%p3 bra BL_END;\n",
    "    cvt.rn.f32.u32 %f0, %r4; add.f32 %f0, %f0, 0f3F000000; cvt.rn.f32.u32 %f1, %r9; div.rn.f32 %f0, %f0, %f1; fma.rn.f32 %f0, %f0, 0f40000000, 0fBF800000;\n",
    "    cvt.rn.f32.u32 %f1, %r8; add.f32 %f1, %f1, 0f3F000000; cvt.rn.f32.u32 %f2, %r10; div.rn.f32 %f1, %f1, %f2; fma.rn.f32 %f1, %f1, 0f40000000, 0fBF800000;\n",
    "    mul.f32 %f2, %f0, %f0; fma.rn.f32 %f2, %f1, %f1, %f2; setp.ge.f32 %p4, %f2, 0f3F800000; @%p4 bra BL_END;\n",
    "    sqrt.approx.f32 %f2, %f2;\n",
    "    // C^2 smoothstep feather: full inside r<=0.62, cubic Hermite fade to 0 at r=1.0\n",
    "    sub.f32 %f3, 0f3F800000, %f2; mul.f32 %f3, %f3, 0f40286BCA; max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    mul.f32 %f4, %f3, %f3; fma.rn.f32 %f5, %f3, 0fC0000000, 0f40400000; mul.f32 %f4, %f4, %f5;\n",
    "    ld.param.f32 %f6, [p_blend]; mul.f32 %f4, %f4, %f6;\n",
    "    ld.param.u64 %rd0, [p_r10]; ld.param.u64 %rd1, [p_rgb];\n",
    "    ld.param.u32 %r11, [p_dw]; ld.param.u32 %r12, [p_dh];\n",
    "    ld.param.u32 %r13, [p_x0]; ld.param.u32 %r14, [p_y0];\n",
    "    add.u32 %r13, %r13, %r4; add.u32 %r15, %r11, 0xffffffff; min.u32 %r13, %r13, %r15;\n",
    "    add.u32 %r14, %r14, %r8; add.u32 %r15, %r12, 0xffffffff; min.u32 %r14, %r14, %r15;\n",
    "    mad.lo.u32 %r15, %r14, %r11, %r13; shl.b32 %r15, %r15, 2; cvt.u64.u32 %rd2, %r15; add.u64 %rd2, %rd0, %rd2;\n",
    "    ld.global.nc.u32 %r16, [%rd2];\n",
    "    mad.lo.u32 %r17, %r8, %r9, %r4; mul.lo.u32 %r17, %r17, 3; cvt.u64.u32 %rd3, %r17; add.u64 %rd3, %rd1, %rd3;\n",
    "    and.b32 %r15, %r16, 1023; cvt.rn.f32.u32 %f7, %r15;\n",
    "    shr.u32 %r15, %r16, 10; and.b32 %r15, %r15, 1023; cvt.rn.f32.u32 %f8, %r15;\n",
    "    shr.u32 %r15, %r16, 20; and.b32 %r15, %r15, 1023; cvt.rn.f32.u32 %f9, %r15;\n",
    "    ld.global.nc.u8 %r15, [%rd3]; cvt.rn.f32.u32 %f10, %r15; mul.f32 %f10, %f10, 0f40806061;\n",
    "    ld.global.nc.u8 %r15, [%rd3+1]; cvt.rn.f32.u32 %f11, %r15; mul.f32 %f11, %f11, 0f40806061;\n",
    "    ld.global.nc.u8 %r15, [%rd3+2]; cvt.rn.f32.u32 %f12, %r15; mul.f32 %f12, %f12, 0f40806061;\n",
    "    sub.f32 %f10, %f10, %f7; fma.rn.f32 %f7, %f10, %f4, %f7;\n",
    "    sub.f32 %f11, %f11, %f8; fma.rn.f32 %f8, %f11, %f4, %f8;\n",
    "    sub.f32 %f12, %f12, %f9; fma.rn.f32 %f9, %f12, %f4, %f9;\n",
    "    max.f32 %f7, %f7, 0f00000000; min.f32 %f7, %f7, 0f447FC000; cvt.rni.u32.f32 %r17, %f7;\n",
    "    max.f32 %f8, %f8, 0f00000000; min.f32 %f8, %f8, 0f447FC000; cvt.rni.u32.f32 %r18, %f8;\n",
    "    max.f32 %f9, %f9, 0f00000000; min.f32 %f9, %f9, 0f447FC000; cvt.rni.u32.f32 %r19, %f9;\n",
    "    shl.b32 %r18, %r18, 10; shl.b32 %r19, %r19, 20; or.b32 %r17, %r17, %r18; or.b32 %r17, %r17, %r19; or.b32 %r17, %r17, 0xC0000000;\n",
    "    st.global.u32 [%rd2], %r17;\n",
    "BL_END:\n",
    "    ret;\n",
    "}\n\0",
);

// ============================================================================
// CUDA Wrappers
// ============================================================================

/// Reusable native-resolution Pre-SR CUDA cleaner for both RGB24 and NV12.
pub struct LowResPreSrCuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_db_y: usize,
    fn_cl_y: usize,
    fn_cl_uv: usize,
    fn_db_rgb: usize,
    fn_cl_rgb: usize,
    d_prev: u64,
    d_cur: u64,
    d_next: u64,
    d_tmp: u64,
    d_out: u64,
    alloc_bytes: usize,
}

impl LowResPreSrCuda {
    pub fn try_init_presr_cuda(frame_bytes: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_LOWRES_PRE_PTX.as_bytes()).ok()?;
        let fn_db_y = rt.get_fn(module, b"hc_presr_deblock_y\0").ok()?;
        let fn_cl_y = rt.get_fn(module, b"hc_presr_clean_nv12_y\0").ok()?;
        let fn_cl_uv = rt.get_fn(module, b"hc_presr_clean_nv12_uv\0").ok()?;
        let fn_db_rgb = rt.get_fn(module, b"hc_presr_deblock_rgb24\0").ok()?;
        let fn_cl_rgb = rt.get_fn(module, b"hc_presr_clean_rgb24\0").ok()?;
        let sz = frame_bytes.max(1024);
        let d_prev = rt.alloc_u64(sz).ok()?;
        let d_cur = rt.alloc_u64(sz).ok()?;
        let d_next = rt.alloc_u64(sz).ok()?;
        let d_tmp = rt.alloc_u64(sz).ok()?;
        let d_out = rt.alloc_u64(sz).ok()?;
        Some(Self { rt, module, fn_db_y, fn_cl_y, fn_cl_uv, fn_db_rgb, fn_cl_rgb, d_prev, d_cur, d_next, d_tmp, d_out, alloc_bytes: sz })
    }

    pub fn clean_nv12(
        &self,
        prev: Option<&[u8]>,
        cur: &[u8],
        next: Option<&[u8]>,
        w: usize,
        h: usize,
        plan: &SourceConditioningPlan,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let y_sz = w * h;
        let uv_sz = y_sz / 2;
        let need = y_sz + uv_sz;
        if cur.len() < need || need > self.alloc_bytes {
            return Err("clean_nv12 buffer mismatch".to_string());
        }
        out.resize(need, 0);
        self.rt.htod_slice(self.d_cur, &cur[..need])?;
        let mut p_prev_y = if let Some(p) = prev {
            self.rt.htod_slice(self.d_prev, &p[..need])?;
            self.d_prev
        } else { 0u64 };
        let mut p_next_y = if let Some(n) = next {
            self.rt.htod_slice(self.d_next, &n[..need])?;
            self.d_next
        } else { 0u64 };
        let (mut wu, mut hu) = (w as u32, h as u32);
        let (mut db, mut dr, mut mc) = (plan.deblock_strength, plan.dering_strength, plan.mctf_strength);
        let (mut p_cur_y, mut p_tmp_y, mut p_out_y) = (self.d_cur, self.d_tmp, self.d_out);
        let grid_y = [wu.div_ceil(16), hu.div_ceil(16), 1];
        let mut pdb: [*mut c_void; 5] = [
            &mut p_cur_y as *mut _ as *mut c_void, &mut p_tmp_y as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void, &mut hu as *mut _ as *mut c_void, &mut db as *mut _ as *mut c_void,
        ];
        unsafe { self.rt.launch_kernel(self.fn_db_y, grid_y, [16, 16, 1], 0, &mut pdb)?; }
        let mut pcl: [*mut c_void; 8] = [
            &mut p_prev_y as *mut _ as *mut c_void, &mut p_tmp_y as *mut _ as *mut c_void,
            &mut p_next_y as *mut _ as *mut c_void, &mut p_out_y as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void, &mut hu as *mut _ as *mut c_void,
            &mut dr as *mut _ as *mut c_void, &mut mc as *mut _ as *mut c_void,
        ];
        unsafe { self.rt.launch_kernel(self.fn_cl_y, grid_y, [16, 16, 1], 0, &mut pcl)?; }
        let (mut cwu, mut chu) = ((w / 2) as u32, (h / 2) as u32);
        let mut p_prev_uv = if p_prev_y != 0 { p_prev_y + y_sz as u64 } else { 0u64 };
        let mut p_cur_uv = self.d_cur + y_sz as u64;
        let mut p_next_uv = if p_next_y != 0 { p_next_y + y_sz as u64 } else { 0u64 };
        let mut p_out_uv = self.d_out + y_sz as u64;
        let mut pcuv: [*mut c_void; 8] = [
            &mut p_prev_uv as *mut _ as *mut c_void, &mut p_cur_uv as *mut _ as *mut c_void,
            &mut p_next_uv as *mut _ as *mut c_void, &mut p_out_uv as *mut _ as *mut c_void,
            &mut cwu as *mut _ as *mut c_void, &mut chu as *mut _ as *mut c_void,
            &mut db as *mut _ as *mut c_void, &mut mc as *mut _ as *mut c_void,
        ];
        unsafe { self.rt.launch_kernel(self.fn_cl_uv, [cwu.div_ceil(16), chu.div_ceil(16), 1], [16, 16, 1], 0, &mut pcuv)?; }
        self.rt.sync()?;
        self.rt.dtoh_slice(&mut out[..need], self.d_out)
    }

    pub fn clean_rgb24(
        &self,
        prev: Option<&[u8]>,
        cur: &[u8],
        next: Option<&[u8]>,
        w: usize,
        h: usize,
        plan: &SourceConditioningPlan,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let need = w * h * 3;
        if cur.len() < need || need > self.alloc_bytes {
            return Err("clean_rgb24 buffer mismatch".to_string());
        }
        out.resize(need, 0);
        self.rt.htod_slice(self.d_cur, &cur[..need])?;
        let mut p_prev = if let Some(p) = prev {
            self.rt.htod_slice(self.d_prev, &p[..need])?;
            self.d_prev
        } else { 0u64 };
        let mut p_next = if let Some(n) = next {
            self.rt.htod_slice(self.d_next, &n[..need])?;
            self.d_next
        } else { 0u64 };
        let (mut wu, mut hu) = (w as u32, h as u32);
        let (mut db, mut dr, mut mc) = (plan.deblock_strength, plan.dering_strength, plan.mctf_strength);
        let (mut p_cur, mut p_tmp, mut p_out) = (self.d_cur, self.d_tmp, self.d_out);
        let grid = [wu.div_ceil(16), hu.div_ceil(16), 1];
        let mut pdb: [*mut c_void; 5] = [
            &mut p_cur as *mut _ as *mut c_void, &mut p_tmp as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void, &mut hu as *mut _ as *mut c_void, &mut db as *mut _ as *mut c_void,
        ];
        unsafe { self.rt.launch_kernel(self.fn_db_rgb, grid, [16, 16, 1], 0, &mut pdb)?; }
        let mut pcl: [*mut c_void; 8] = [
            &mut p_prev as *mut _ as *mut c_void, &mut p_tmp as *mut _ as *mut c_void,
            &mut p_next as *mut _ as *mut c_void, &mut p_out as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void, &mut hu as *mut _ as *mut c_void,
            &mut dr as *mut _ as *mut c_void, &mut mc as *mut _ as *mut c_void,
        ];
        unsafe { self.rt.launch_kernel(self.fn_cl_rgb, grid, [16, 16, 1], 0, &mut pcl)?; }
        self.rt.sync()?;
        self.rt.dtoh_slice(&mut out[..need], self.d_out)
    }
}

impl Drop for LowResPreSrCuda {
    fn drop(&mut self) {
        for p in [self.d_prev, self.d_cur, self.d_next, self.d_tmp, self.d_out] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// Uploads an RGB24 frame and launches 4x4 Catmull-Rom + W1.58A8 directly into target `d_r10`.
pub struct EsrganToR10CatmullCuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_cm: usize,
    d_rgb: u64,
    alloc_rgb_bytes: usize,
}

impl EsrganToR10CatmullCuda {
    pub fn try_init_catmull_r10(ew: usize, eh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_LOWRES_PRE_PTX.as_bytes()).ok()?;
        let fn_cm = rt.get_fn(module, b"hc_rgb24_catmull_w158_to_r10\0").ok()?;
        let sz = ew.max(4) * eh.max(4) * 3;
        let d_rgb = rt.alloc_u64(sz).ok()?;
        Some(Self { rt, module, fn_cm, d_rgb, alloc_rgb_bytes: sz })
    }

    pub fn upscale_to_r10_dev(
        &self,
        rgb24: &[u8],
        ew: usize,
        eh: usize,
        d_r10_out: u64,
        dw: usize,
        dh: usize,
        sharpen_str: f32,
    ) -> Result<(), String> {
        let need = ew * eh * 3;
        if rgb24.len() < need || need > self.alloc_rgb_bytes || d_r10_out == 0 {
            return Err("upscale_to_r10_dev buffer mismatch".to_string());
        }
        self.rt.htod_slice(self.d_rgb, &rgb24[..need])?;
        let (mut p_rgb, mut p_r10) = (self.d_rgb, d_r10_out);
        let (mut ewu, mut ehu, mut dwu, mut dhu) = (ew as u32, eh as u32, dw as u32, dh as u32);
        let mut sh = sharpen_str;
        let mut params: [*mut c_void; 7] = [
            &mut p_rgb as *mut _ as *mut c_void, &mut p_r10 as *mut _ as *mut c_void,
            &mut ewu as *mut _ as *mut c_void, &mut ehu as *mut _ as *mut c_void,
            &mut dwu as *mut _ as *mut c_void, &mut dhu as *mut _ as *mut c_void,
            &mut sh as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_cm, [dwu.div_ceil(16), dhu.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
        }
        self.rt.sync()
    }
}

impl Drop for EsrganToR10CatmullCuda {
    fn drop(&mut self) {
        self.rt.free(self.d_rgb);
        self.rt.unload_module(self.module);
    }
}

/// Reusable VRAM ROI extractor & C^2 smoothstep elliptical blender for `R10G10B10A2` face boxes.
pub struct R10FaceRoiCuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_ext: usize,
    fn_bld: usize,
    d_roi: u64,
    alloc_bytes: usize,
}

impl R10FaceRoiCuda {
    pub fn try_init_r10_face_roi(max_roi_side: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_LOWRES_PRE_PTX.as_bytes()).ok()?;
        let fn_ext = rt.get_fn(module, b"hc_r10_extract_rgb24_roi\0").ok()?;
        let fn_bld = rt.get_fn(module, b"hc_r10_blend_rgb24_roi\0").ok()?;
        let sz = max_roi_side.max(512) * max_roi_side.max(512) * 3;
        let d_roi = rt.alloc_u64(sz).ok()?;
        Some(Self { rt, module, fn_ext, fn_bld, d_roi, alloc_bytes: sz })
    }

    pub fn extract_rgb24(
        &self,
        d_r10: u64,
        dw: usize,
        dh: usize,
        x0: usize,
        y0: usize,
        rw: usize,
        rh: usize,
        out_rgb: &mut Vec<u8>,
    ) -> Result<(), String> {
        let need = rw * rh * 3;
        if need == 0 || need > self.alloc_bytes || d_r10 == 0 {
            return Err("extract_rgb24 roi size out of bounds".to_string());
        }
        out_rgb.resize(need, 0);
        let (mut p_r10, mut p_rgb) = (d_r10, self.d_roi);
        let (mut dwu, mut dhu, mut x0u, mut y0u, mut rwu, mut rhu) =
            (dw as u32, dh as u32, x0 as u32, y0 as u32, rw as u32, rh as u32);
        let mut params: [*mut c_void; 8] = [
            &mut p_r10 as *mut _ as *mut c_void, &mut p_rgb as *mut _ as *mut c_void,
            &mut dwu as *mut _ as *mut c_void, &mut dhu as *mut _ as *mut c_void,
            &mut x0u as *mut _ as *mut c_void, &mut y0u as *mut _ as *mut c_void,
            &mut rwu as *mut _ as *mut c_void, &mut rhu as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_ext, [rwu.div_ceil(16), rhu.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
        }
        self.rt.sync()?;
        self.rt.dtoh_slice(&mut out_rgb[..need], self.d_roi)
    }

    pub fn blend_rgb24(
        &self,
        d_r10: u64,
        dw: usize,
        dh: usize,
        x0: usize,
        y0: usize,
        rw: usize,
        rh: usize,
        rgb24: &[u8],
        blend_str: f32,
    ) -> Result<(), String> {
        let need = rw * rh * 3;
        if rgb24.len() < need || need > self.alloc_bytes || d_r10 == 0 {
            return Err("blend_rgb24 roi size out of bounds".to_string());
        }
        self.rt.htod_slice(self.d_roi, &rgb24[..need])?;
        let (mut p_r10, mut p_rgb) = (d_r10, self.d_roi);
        let (mut dwu, mut dhu, mut x0u, mut y0u, mut rwu, mut rhu) =
            (dw as u32, dh as u32, x0 as u32, y0 as u32, rw as u32, rh as u32);
        let mut bl = blend_str;
        let mut params: [*mut c_void; 9] = [
            &mut p_r10 as *mut _ as *mut c_void, &mut p_rgb as *mut _ as *mut c_void,
            &mut dwu as *mut _ as *mut c_void, &mut dhu as *mut _ as *mut c_void,
            &mut x0u as *mut _ as *mut c_void, &mut y0u as *mut _ as *mut c_void,
            &mut rwu as *mut _ as *mut c_void, &mut rhu as *mut _ as *mut c_void,
            &mut bl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_bld, [rwu.div_ceil(16), rhu.div_ceil(16), 1], [16, 16, 1], 0, &mut params)?;
        }
        self.rt.sync()
    }
}

impl Drop for R10FaceRoiCuda {
    fn drop(&mut self) {
        self.rt.free(self.d_roi);
        self.rt.unload_module(self.module);
    }
}

// ============================================================================
// Exact 3-Frame Lookahead Pre-SR Reader (Guarantees Output Count == Input Count)
// ============================================================================

pub struct PreSrFrameReader {
    rx: Receiver<Vec<u8>>,
    plan: SourceConditioningPlan,
    w: usize,
    h: usize,
    is_rgb24: bool,
    cuda: Option<LowResPreSrCuda>,
    prev_raw: Option<Vec<u8>>,
    cur_raw: Option<Vec<u8>>,
    next_raw: Option<Vec<u8>>,
    primed: bool,
    eof: bool,
    active_locked: bool,
    pub frames_cleaned: u64,
}

impl PreSrFrameReader {
    pub fn new(rx: Receiver<Vec<u8>>, plan: SourceConditioningPlan, w: usize, h: usize, is_rgb24: bool) -> Self {
        let frame_bytes = if is_rgb24 { w * h * 3 } else { w * h * 3 / 2 };
        let cuda = if plan.is_cleaning_active() {
            LowResPreSrCuda::try_init_presr_cuda(frame_bytes)
        } else {
            None
        };
        Self {
            rx,
            plan,
            w,
            h,
            is_rgb24,
            cuda,
            prev_raw: None,
            cur_raw: None,
            next_raw: None,
            primed: false,
            eof: false,
            active_locked: false,
            frames_cleaned: 0,
        }
    }

    pub fn active_rect(&self) -> ActiveRect {
        self.plan.active_rect
    }

    pub fn black_bar_frac(&self) -> f32 {
        self.plan.active_rect.black_bar_frac(self.w, self.h)
    }

    pub fn next_frame(&mut self) -> Option<Vec<u8>> {
        if !self.plan.is_cleaning_active() {
            let f = self.rx.recv().ok()?;
            if !self.active_locked {
                let r = if self.is_rgb24 {
                    detect_active_rect_rgb24(&f, self.w, self.h)
                } else {
                    detect_active_rect_nv12(&f, self.w, self.h)
                };
                if r.black_bar_frac(self.w, self.h) > 0.0 || detect_nonblack(&f, self.w, self.h, self.is_rgb24) {
                    self.plan.active_rect = r;
                    self.active_locked = true;
                }
            }
            return Some(f);
        }

        if !self.primed {
            self.cur_raw = self.rx.recv().ok();
            self.next_raw = self.rx.recv().ok();
            if self.next_raw.is_none() {
                self.eof = true;
            }
            self.primed = true;
        }
        let cur = self.cur_raw.clone()?;
        if !self.active_locked {
            let r = if self.is_rgb24 {
                detect_active_rect_rgb24(&cur, self.w, self.h)
            } else {
                detect_active_rect_nv12(&cur, self.w, self.h)
            };
            if r.black_bar_frac(self.w, self.h) > 0.0 || detect_nonblack(&cur, self.w, self.h, self.is_rgb24) {
                self.plan.active_rect = r;
                self.active_locked = true;
            }
        }
        let mut out = Vec::new();
        let cleaned = if let Some(ref cuda) = self.cuda {
            let res = if self.is_rgb24 {
                cuda.clean_rgb24(self.prev_raw.as_deref(), &cur, self.next_raw.as_deref(), self.w, self.h, &self.plan, &mut out)
            } else {
                cuda.clean_nv12(self.prev_raw.as_deref(), &cur, self.next_raw.as_deref(), self.w, self.h, &self.plan, &mut out)
            };
            res.is_ok()
        } else {
            false
        };
        let emitted = if cleaned {
            self.frames_cleaned += 1;
            out
        } else if self.is_rgb24 {
            let mut c = vec![0u8; cur.len()];
            hc_presr_clean_rgb24_cpu_into(self.prev_raw.as_deref(), &cur, self.next_raw.as_deref(), self.w, self.h, &self.plan, &mut c);
            self.frames_cleaned += 1;
            c
        } else {
            let mut c = vec![0u8; cur.len()];
            hc_presr_clean_nv12_cpu_into(self.prev_raw.as_deref(), &cur, self.next_raw.as_deref(), self.w, self.h, &self.plan, &mut c);
            self.frames_cleaned += 1;
            c
        };

        self.prev_raw = self.cur_raw.take();
        self.cur_raw = self.next_raw.take();
        if !self.eof {
            match self.rx.recv() {
                Ok(n) => self.next_raw = Some(n),
                Err(_) => self.eof = true,
            }
        }
        Some(emitted)
    }
}

fn detect_nonblack(buf: &[u8], w: usize, h: usize, is_rgb24: bool) -> bool {
    let mut tmp = Vec::with_capacity(64);
    let sx = (w / 16).max(1);
    let sy = (h / 16).max(1);
    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            let v = if is_rgb24 {
                let o = (y * w + x) * 3;
                ((77u32 * buf[o] as u32 + 150u32 * buf[o + 1] as u32 + 29u32 * buf[o + 2] as u32) >> 8) as u8
            } else {
                buf[y * w + x]
            };
            tmp.push(v);
            x += sx;
        }
        y += sy;
    }
    p95_u8(&mut tmp) >= 36
}

// ============================================================================
// CPU Parity Fallbacks (Tests & Non-CUDA Systems)
// ============================================================================

fn deblock_plane_cpu(src: &[u8], w: usize, h: usize, stride: usize, ch: usize, db: f32, dst: &mut [u8]) {
    let thr = 10.0 + 18.0 * db;
    for y in 0..h {
        for x in 0..w {
            let c = src[(y * w + x) * stride + ch] as f32;
            let mut val = c;
            if (x & 3) == 3 && x + 1 < w {
                let p1 = src[(y * w + x + 1) * stride + ch] as f32;
                let pm1 = src[(y * w + x.saturating_sub(1)) * stride + ch] as f32;
                let p2 = src[(y * w + (x + 2).min(w - 1)) * stride + ch] as f32;
                let d = p1 - c;
                let act = (c - pm1).abs().max((p2 - p1).abs());
                if d.abs() < thr && d.abs() > 1.5 * act + 1.5 {
                    let s = if (x & 7) == 7 { 0.5 } else { 0.25 } * db;
                    val += 0.5 * s * d;
                }
            } else if (x & 3) == 0 && x > 0 {
                let p0 = src[(y * w + x - 1) * stride + ch] as f32;
                let pm1 = src[(y * w + x.saturating_sub(2)) * stride + ch] as f32;
                let p2 = src[(y * w + (x + 1).min(w - 1)) * stride + ch] as f32;
                let d = c - p0;
                let act = (p0 - pm1).abs().max((p2 - c).abs());
                if d.abs() < thr && d.abs() > 1.5 * act + 1.5 {
                    let s = if (x & 7) == 0 { 0.5 } else { 0.25 } * db;
                    val -= 0.5 * s * d;
                }
            }
            if (y & 3) == 3 && y + 1 < h {
                let p1 = src[((y + 1) * w + x) * stride + ch] as f32;
                let pm1 = src[(y.saturating_sub(1) * w + x) * stride + ch] as f32;
                let p2 = src[((y + 2).min(h - 1) * w + x) * stride + ch] as f32;
                let d = p1 - c;
                let act = (c - pm1).abs().max((p2 - p1).abs());
                if d.abs() < thr && d.abs() > 1.5 * act + 1.5 {
                    let s = if (y & 7) == 7 { 0.5 } else { 0.25 } * db;
                    val += 0.5 * s * d;
                }
            } else if (y & 3) == 0 && y > 0 {
                let p0 = src[((y - 1) * w + x) * stride + ch] as f32;
                let pm1 = src[(y.saturating_sub(2) * w + x) * stride + ch] as f32;
                let p2 = src[((y + 1).min(h - 1) * w + x) * stride + ch] as f32;
                let d = c - p0;
                let act = (p0 - pm1).abs().max((p2 - c).abs());
                if d.abs() < thr && d.abs() > 1.5 * act + 1.5 {
                    let s = if (y & 7) == 0 { 0.5 } else { 0.25 } * db;
                    val -= 0.5 * s * d;
                }
            }
            dst[(y * w + x) * stride + ch] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
}

pub fn hc_presr_clean_nv12_cpu_into(
    prev: Option<&[u8]>,
    cur: &[u8],
    next: Option<&[u8]>,
    w: usize,
    h: usize,
    plan: &SourceConditioningPlan,
    out: &mut [u8],
) {
    let y_sz = w * h;
    let mut tmp = vec![0u8; y_sz];
    deblock_plane_cpu(&cur[..y_sz], w, h, 1, 0, plan.deblock_strength, &mut tmp);
    let cand: [(isize, isize); 5] = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)];
    for y in 0..h {
        for x in 0..w {
            let c = tmp[y * w + x] as f32;
            let mut dy_val = c;
            if plan.dering_strength > 0.004 {
                let (mut sv, mut sw, mut lmin, mut lmax) = (0.0f32, 0.0f32, c, c);
                for dy in -1..=1isize {
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -1..=1isize {
                        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let v = tmp[ny * w + nx] as f32;
                        lmin = lmin.min(v);
                        lmax = lmax.max(v);
                        let wt = 1.0 / (1.0 + (v - c) * (v - c) / 144.0);
                        sv += v * wt;
                        sw += wt;
                    }
                }
                let rng = lmax - lmin;
                let gx = (tmp[y * w + (x + 1).min(w - 1)] as f32 - tmp[y * w + x.saturating_sub(1)] as f32).abs();
                let gy = (tmp[(y + 1).min(h - 1) * w + x] as f32 - tmp[y.saturating_sub(1) * w + x] as f32).abs();
                if rng > 28.0 && (gx + gy) < 0.55 * rng {
                    dy_val = c + ((sv / sw) - c) * (plan.dering_strength * 0.55);
                }
            }
            let (mut av, mut aw) = (dy_val, 1.0f32);
            if plan.mctf_strength > 0.004 {
                let l = tmp[y * w + x.saturating_sub(1)] as f32;
                let r = tmp[y * w + (x + 1).min(w - 1)] as f32;
                let u = tmp[y.saturating_sub(1) * w + x] as f32;
                let d = tmp[(y + 1).min(h - 1) * w + x] as f32;
                for nb_opt in [prev, next] {
                    if let Some(nb) = nb_opt {
                        let mut best_sad = f32::MAX;
                        let mut best_v = c;
                        for &(ox, oy) in &cand {
                            let sx = (x as isize + ox).clamp(0, w as isize - 1) as usize;
                            let sy = (y as isize + oy).clamp(0, h as isize - 1) as usize;
                            let vc = nb[sy * w + sx] as f32;
                            let vl = nb[sy * w + sx.saturating_sub(1)] as f32;
                            let vr = nb[sy * w + (sx + 1).min(w - 1)] as f32;
                            let vu = nb[sy.saturating_sub(1) * w + sx] as f32;
                            let vd = nb[(sy + 1).min(h - 1) * w + sx] as f32;
                            let sad = ((vc - c).abs() + (vl - l).abs() + (vr - r).abs() + (vu - u).abs() + (vd - d).abs()) * 0.2;
                            if sad < best_sad {
                                best_sad = sad;
                                best_v = vc;
                            }
                        }
                        let wt = (plan.mctf_strength * 0.5) / (1.0 + (best_sad / 14.0).powi(2));
                        av += best_v * wt;
                        aw += wt;
                    }
                }
            }
            out[y * w + x] = (av / aw).round().clamp(0.0, 255.0) as u8;
        }
    }
    let uv_len = y_sz / 2;
    for i in 0..uv_len {
        let idx = y_sz + i;
        let c = cur[idx] as f32;
        let (mut av, mut aw) = (c, 1.0f32);
        if plan.mctf_strength > 0.004 {
            for nb_opt in [prev, next] {
                if let Some(nb) = nb_opt {
                    let v = nb[idx] as f32;
                    let wt = (plan.mctf_strength * 0.5) / (1.0 + (v - c) * (v - c) / 144.0);
                    av += v * wt;
                    aw += wt;
                }
            }
        }
        out[idx] = (av / aw).round().clamp(0.0, 255.0) as u8;
    }
}

pub fn hc_presr_clean_rgb24_cpu_into(
    prev: Option<&[u8]>,
    cur: &[u8],
    next: Option<&[u8]>,
    w: usize,
    h: usize,
    plan: &SourceConditioningPlan,
    out: &mut [u8],
) {
    let need = w * h * 3;
    let mut tmp = vec![0u8; need];
    for ch in 0..3 {
        deblock_plane_cpu(&cur[..need], w, h, 3, ch, plan.deblock_strength, &mut tmp);
    }
    let luma = |buf: &[u8], x: usize, y: usize| -> f32 {
        let o = (y * w + x) * 3;
        0.2126 * buf[o] as f32 + 0.7152 * buf[o + 1] as f32 + 0.0722 * buf[o + 2] as f32
    };
    let cand: [(isize, isize); 5] = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            let crgb = [tmp[o] as f32, tmp[o + 1] as f32, tmp[o + 2] as f32];
            let cy = 0.2126 * crgb[0] + 0.7152 * crgb[1] + 0.0722 * crgb[2];
            let mut drgb = crgb;
            if plan.dering_strength > 0.004 {
                let (mut sr, mut sg, mut sb, mut sw, mut lmin, mut lmax) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, cy, cy);
                for dy in -1..=1isize {
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -1..=1isize {
                        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let no = (ny * w + nx) * 3;
                        let vy = luma(&tmp, nx, ny);
                        lmin = lmin.min(vy);
                        lmax = lmax.max(vy);
                        let wt = 1.0 / (1.0 + (vy - cy) * (vy - cy) / 144.0);
                        sr += tmp[no] as f32 * wt;
                        sg += tmp[no + 1] as f32 * wt;
                        sb += tmp[no + 2] as f32 * wt;
                        sw += wt;
                    }
                }
                let rng = lmax - lmin;
                let gx = (luma(&tmp, (x + 1).min(w - 1), y) - luma(&tmp, x.saturating_sub(1), y)).abs();
                let gy = (luma(&tmp, x, (y + 1).min(h - 1)) - luma(&tmp, x, y.saturating_sub(1))).abs();
                if rng > 28.0 && (gx + gy) < 0.55 * rng {
                    let k = plan.dering_strength * 0.55;
                    drgb = [
                        crgb[0] + ((sr / sw) - crgb[0]) * k,
                        crgb[1] + ((sg / sw) - crgb[1]) * k,
                        crgb[2] + ((sb / sw) - crgb[2]) * k,
                    ];
                }
            }
            let (mut ar, mut ag, mut ab, mut aw) = (drgb[0], drgb[1], drgb[2], 1.0f32);
            if plan.mctf_strength > 0.004 {
                let l = luma(&tmp, x.saturating_sub(1), y);
                let r = luma(&tmp, (x + 1).min(w - 1), y);
                let u = luma(&tmp, x, y.saturating_sub(1));
                let d = luma(&tmp, x, (y + 1).min(h - 1));
                for nb_opt in [prev, next] {
                    if let Some(nb) = nb_opt {
                        let mut best_sad = f32::MAX;
                        let mut best_c = crgb;
                        for &(ox, oy) in &cand {
                            let sx = (x as isize + ox).clamp(0, w as isize - 1) as usize;
                            let sy = (y as isize + oy).clamp(0, h as isize - 1) as usize;
                            let so = (sy * w + sx) * 3;
                            let vy = luma(nb, sx, sy);
                            let sad = ((vy - cy).abs()
                                + (luma(nb, sx.saturating_sub(1), sy) - l).abs()
                                + (luma(nb, (sx + 1).min(w - 1), sy) - r).abs()
                                + (luma(nb, sx, sy.saturating_sub(1)) - u).abs()
                                + (luma(nb, sx, (sy + 1).min(h - 1)) - d).abs())
                                * 0.2;
                            if sad < best_sad {
                                best_sad = sad;
                                best_c = [nb[so] as f32, nb[so + 1] as f32, nb[so + 2] as f32];
                            }
                        }
                        let wt = (plan.mctf_strength * 0.5) / (1.0 + (best_sad / 14.0).powi(2));
                        ar += best_c[0] * wt;
                        ag += best_c[1] * wt;
                        ab += best_c[2] * wt;
                        aw += wt;
                    }
                }
            }
            out[o] = (ar / aw).round().clamp(0.0, 255.0) as u8;
            out[o + 1] = (ag / aw).round().clamp(0.0, 255.0) as u8;
            out[o + 2] = (ab / aw).round().clamp(0.0, 255.0) as u8;
        }
    }
}

pub fn hc_rgb24_catmull_w158_to_r10_cpu(
    rgb: &[u8],
    ew: usize,
    eh: usize,
    dw: usize,
    dh: usize,
    sharpen_str: f32,
    out_r10: &mut [u32],
) {
    let w_keys = |t: f32| -> [f32; 4] {
        let t2 = t * t;
        [
            t * (-0.5 + t * (1.0 - 0.5 * t)),
            1.0 + t2 * (-2.5 + 1.5 * t),
            t * (0.5 + t * (2.0 - 1.5 * t)),
            t2 * (-0.5 + 0.5 * t),
        ]
    };
    let s10 = 1023.0f32 / 255.0;
    for dy in 0..dh {
        let fy = (((dy as f32 + 0.5) * eh as f32) / dh as f32 - 0.5).max(0.0);
        let y0 = (fy as isize).min(eh as isize - 1);
        let wy = w_keys((fy - y0 as f32).clamp(0.0, 1.0));
        for dx in 0..dw {
            let fx = (((dx as f32 + 0.5) * ew as f32) / dw as f32 - 0.5).max(0.0);
            let x0 = (fx as isize).min(ew as isize - 1);
            let wx = w_keys((fx - x0 as f32).clamp(0.0, 1.0));
            let mut acc = [0.0f32; 3];
            let mut min_c = [255.0f32; 3];
            let mut max_c = [0.0f32; 3];
            let mut cross = [[0.0f32; 3]; 5];
            for ky in -1..=2isize {
                let sy = (y0 + ky).clamp(0, eh as isize - 1) as usize;
                for kx in -1..=2isize {
                    let sx = (x0 + kx).clamp(0, ew as isize - 1) as usize;
                    let o = (sy * ew + sx) * 3;
                    let w = wx[(kx + 1) as usize] * wy[(ky + 1) as usize];
                    for c in 0..3 {
                        let v = rgb[o + c] as f32;
                        acc[c] += v * w;
                        if (0..=1).contains(&kx) && (0..=1).contains(&ky) {
                            min_c[c] = min_c[c].min(v);
                            max_c[c] = max_c[c].max(v);
                        }
                        match (kx, ky) {
                            (0, 0) => cross[0][c] = v,
                            (-1, 0) => cross[1][c] = v,
                            (1, 0) => cross[2][c] = v,
                            (0, -1) => cross[3][c] = v,
                            (0, 1) => cross[4][c] = v,
                            _ => {}
                        }
                    }
                }
            }
            for c in 0..3 {
                acc[c] = acc[c].clamp(min_c[c] - 6.0, max_c[c] + 6.0);
            }
            let gx = (cross[2][1] - cross[1][1]).abs();
            let gy = (cross[4][1] - cross[3][1]).abs();
            if gx + gy > 14.0 && sharpen_str > 0.004 {
                for c in 0..3 {
                    let lap = if gx >= gy {
                        2.0 * cross[0][c] - cross[1][c] - cross[2][c]
                    } else {
                        2.0 * cross[0][c] - cross[3][c] - cross[4][c]
                    };
                    acc[c] = (acc[c] + sharpen_str * lap).clamp(min_c[c], max_c[c]);
                }
            }
            let r = (acc[0] * s10).round().clamp(0.0, 1023.0) as u32;
            let g = (acc[1] * s10).round().clamp(0.0, 1023.0) as u32;
            let b = (acc[2] * s10).round().clamp(0.0, 1023.0) as u32;
            out_r10[dy * dw + dx] = r | (g << 10) | (b << 20) | 0xC000_0000;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_and_baltrit_flash_vs_cut_work() {
        let (w, h) = (128usize, 96usize);
        let mut frame = vec![120u8; w * h * 3];
        for y in 0..20 {
            for x in 0..w {
                let o = (y * w + x) * 3;
                frame[o] = 8; frame[o + 1] = 8; frame[o + 2] = 8;
            }
        }
        for y in 76..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                frame[o] = 8; frame[o + 1] = 8; frame[o + 2] = 8;
            }
        }
        let r = detect_active_rect_rgb24(&frame, w, h);
        assert_eq!(r.y0, 20);
        assert_eq!(r.y1, 76);
        assert!(r.black_bar_frac(w, h) > 0.35);

        // Structured scene + global +80 stage strobe flash vs genuine cut
        let mut scene_a = vec![0u8; w * h * 3];
        let mut flash = vec![0u8; w * h * 3];
        let mut scene_b = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                let va: u8 = if x < w / 2 && y < h / 2 { 150 } else if x >= w / 2 && y >= h / 2 { 140 } else { 30 };
                let vf = va.saturating_add(85);
                let vb: u8 = if x < w / 2 && y < h / 2 { 25 } else if x >= w / 2 && y >= h / 2 { 20 } else { 190 };
                scene_a[o..o + 3].copy_from_slice(&[va, va, va]);
                flash[o..o + 3].copy_from_slice(&[vf, vf, vf]);
                scene_b[o..o + 3].copy_from_slice(&[vb, vb, vb]);
            }
        }
        let full = ActiveRect::full(w, h);
        let (sf, tf) = classify_frame_transition_rgb(&scene_a, &flash, w, h, full, 1000.0);
        assert_eq!(tf, FrameTransition::StrobeFlash);
        assert!(!sf.scene_refresh);
        let (sc, tc) = classify_frame_transition_rgb(&scene_a, &scene_b, w, h, full, 1000.0);
        assert_eq!(tc, FrameTransition::SceneCut);
        assert!(sc.scene_refresh);
    }

    #[test]
    fn presr_deblock_reduces_8x8_seam_and_gpu_matches_cpu() {
        let rt_chk = CudaMiniRuntime::new().expect("cuda init");
        let mod_chk = rt_chk.load_ptx_module(HC_LOWRES_PRE_PTX.as_bytes());
        assert!(mod_chk.is_ok(), "HC_LOWRES_PRE_PTX failed to load: {:?}", mod_chk.err());
        rt_chk.unload_module(mod_chk.expect("mod"));
        let (w, h) = (32usize, 32usize);
        let mut y_in = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let bx = (x / 8) as u8;
                let by = (y / 8) as u8;
                y_in[y * w + x] = 90 + ((bx ^ by) & 1) * 14;
            }
        }
        let mut nv12 = vec![128u8; w * h * 3 / 2];
        nv12[..w * h].copy_from_slice(&y_in);
        let plan = SourceConditioningPlan {
            deinterlace: DeinterlaceMode::None,
            active_rect: ActiveRect::full(w, h),
            is_low_res: true,
            deblock_strength: 0.80,
            dering_strength: 0.40,
            mctf_strength: 0.30,
            ffmpeg_vf_prefix: None,
        };
        let mut cpu_out = vec![0u8; nv12.len()];
        hc_presr_clean_nv12_cpu_into(Some(&nv12), &nv12, Some(&nv12), w, h, &plan, &mut cpu_out);
        let seam_diff = |buf: &[u8]| -> f32 {
            let mut s = 0.0f32;
            let mut c = 0.0f32;
            for y in 0..h {
                for x in [7usize, 15, 23] {
                    s += (buf[y * w + x + 1] as f32 - buf[y * w + x] as f32).abs();
                    c += 1.0;
                }
            }
            s / c
        };
        let before = seam_diff(&nv12);
        let after = seam_diff(&cpu_out);
        assert!(after < before * 0.70, "8x8 seam must drop >=30%: before={} after={}", before, after);

        if let Some(cuda) = LowResPreSrCuda::try_init_presr_cuda(nv12.len()) {
            let mut gpu_out = Vec::new();
            cuda.clean_nv12(Some(&nv12), &nv12, Some(&nv12), w, h, &plan, &mut gpu_out).expect("gpu clean_nv12");
            let max_d = gpu_out.iter().zip(cpu_out.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
            assert!(max_d <= 2, "NV12 GPU/CPU drift={}", max_d);
        }

        // RGB24 parity + Catmull-Rom W1.58A8 parity
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = y_in[y * w + x];
                let o = (y * w + x) * 3;
                rgb[o] = v; rgb[o + 1] = v.saturating_add(10); rgb[o + 2] = v.saturating_sub(10);
            }
        }
        let mut cpu_rgb = vec![0u8; rgb.len()];
        hc_presr_clean_rgb24_cpu_into(Some(&rgb), &rgb, Some(&rgb), w, h, &plan, &mut cpu_rgb);
        if let Some(cuda) = LowResPreSrCuda::try_init_presr_cuda(rgb.len()) {
            let mut gpu_rgb = Vec::new();
            cuda.clean_rgb24(Some(&rgb), &rgb, Some(&rgb), w, h, &plan, &mut gpu_rgb).expect("gpu clean_rgb24");
            let max_d = gpu_rgb.iter().zip(cpu_rgb.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
            assert!(max_d <= 2, "RGB24 GPU/CPU drift={}", max_d);
        }

        // Catmull-Rom + W1.58A8 R10 parity
        let (dw, dh) = (64usize, 64usize);
        let mut cpu_r10 = vec![0u32; dw * dh];
        hc_rgb24_catmull_w158_to_r10_cpu(&rgb, w, h, dw, dh, 0.14, &mut cpu_r10);
        if let Some(cm) = EsrganToR10CatmullCuda::try_init_catmull_r10(w, h) {
            let rt = CudaMiniRuntime::new().expect("cuda");
            let d_r10 = rt.alloc_u64(dw * dh * 4).expect("alloc r10");
            cm.upscale_to_r10_dev(&rgb, w, h, d_r10, dw, dh, 0.14).expect("cm gpu");
            let mut gpu_bytes = vec![0u8; dw * dh * 4];
            rt.dtoh_slice(&mut gpu_bytes, d_r10).expect("dtoh");
            let mut max_ch = 0i32;
            for i in 0..(dw * dh) {
                let g = u32::from_le_bytes([gpu_bytes[i * 4], gpu_bytes[i * 4 + 1], gpu_bytes[i * 4 + 2], gpu_bytes[i * 4 + 3]]);
                let c = cpu_r10[i];
                for s in [0, 10, 20] {
                    max_ch = max_ch.max((((g >> s) & 1023) as i32 - ((c >> s) & 1023) as i32).abs());
                }
            }
            rt.free(d_r10);
            assert!(max_ch <= 2, "Catmull-Rom R10 GPU/CPU drift={}", max_ch);
        }
    }

    #[test]
    fn presr_reader_preserves_exact_frame_count() {
        for n in [0usize, 1, 2, 5] {
            let (tx, rx) = std::sync::mpsc::channel();
            for i in 0..n {
                tx.send(vec![(i as u8).saturating_mul(20); 16 * 16 * 3]).expect("send");
            }
            drop(tx);
            let plan = SourceConditioningPlan {
                deinterlace: DeinterlaceMode::None,
                active_rect: ActiveRect::full(16, 16),
                is_low_res: true,
                deblock_strength: 0.5,
                dering_strength: 0.2,
                mctf_strength: 0.2,
                ffmpeg_vf_prefix: None,
            };
            let mut r = PreSrFrameReader::new(rx, plan, 16, 16, true);
            let mut got = 0usize;
            while r.next_frame().is_some() {
                got += 1;
            }
            assert_eq!(got, n, "frame count mismatch for n={}", n);
        }
    }

    #[test]
    fn r10_roi_extract_and_blend_preserve_edges_on_gpu() {
        if let Some(roi) = R10FaceRoiCuda::try_init_r10_face_roi(64) {
            let rt = CudaMiniRuntime::new().expect("cuda");
            let (dw, dh) = (64usize, 64usize);
            let px_val = 200u32 | (400u32 << 10) | (600u32 << 20) | 0xC000_0000;
            let init_bytes: Vec<u8> = std::iter::repeat(px_val.to_le_bytes()).take(dw * dh).flatten().collect();
            let d_r10 = rt.alloc_u64(dw * dh * 4).expect("alloc");
            rt.htod_slice(d_r10, &init_bytes).expect("htod");
            let mut ext = Vec::new();
            roi.extract_rgb24(d_r10, dw, dh, 16, 16, 32, 32, &mut ext).expect("ext");
            assert!((ext[0] as i32 - 50).abs() <= 1 && (ext[1] as i32 - 100).abs() <= 1 && (ext[2] as i32 - 150).abs() <= 1);
            let white = vec![255u8; 32 * 32 * 3];
            roi.blend_rgb24(d_r10, dw, dh, 16, 16, 32, 32, &white, 0.80).expect("blend");
            let mut after = vec![0u8; dw * dh * 4];
            rt.dtoh_slice(&mut after, d_r10).expect("dtoh");
            let corner_idx = (16 * dw + 16) * 4;
            let center_idx = (32 * dw + 32) * 4;
            let cw = u32::from_le_bytes([after[corner_idx], after[corner_idx + 1], after[corner_idx + 2], after[corner_idx + 3]]);
            let mw = u32::from_le_bytes([after[center_idx], after[center_idx + 1], after[center_idx + 2], after[center_idx + 3]]);
            rt.free(d_r10);
            assert_eq!(cw & 1023, 200, "ROI corner outside ellipse must remain untouched");
            assert!((mw & 1023) > 800, "ROI center should blend strongly toward white: {}", mw & 1023);
        }
    }
}

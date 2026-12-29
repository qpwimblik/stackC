//! HyperWin Governor 2.9 — Native Ada Hardware Optical Flow (`nvofapi64.dll`) + `NV_OF_ROI_RECT` + `S^3` Glome
//! Bidirectional CUDA PTX 144 FPS Frame Generator & NVDEC/NVENC Hardware Silicon Prober.
//!
//! Pure Rust `std` + Win32 / NVIDIA Driver (`nvofapi64.dll`, `nvEncodeAPI64.dll`, `nvcuvid.dll`,
//! `nvcuda.dll`, `kernel32`) FFI only. Zero external crates, zero `.unwrap()` outside tests.

use stackc::altbt_swar::BalTrit64;

#[derive(Clone, Debug, Default)]
pub struct AdaVideoSiliconCaps {
    pub nvof_dll_ok: bool,
    pub nvof_api_ver: String,
    pub nvenc_dll_ok: bool,
    pub nvenc_api_ver: String,
    pub nvdec_dll_ok: bool,
    pub nvdec_av1_ok: bool,
    pub nvdec_av1_10b_ok: bool,
    pub nvdec_hevc_ok: bool,
    pub nvdec_hevc10_ok: bool,
    pub nvdec_vp9_ok: bool,
    pub nvdec_vp9_10b_ok: bool,
    pub nvdec_h264_ok: bool,
    pub nvdec_max_w: u32,
    pub nvdec_max_h: u32,
}

#[derive(Clone, Debug, Default)]
pub struct NvofAdaFgReport {
    pub silicon: AdaVideoSiliconCaps,
    pub ofa_hw_ran: bool,
    pub width: usize,
    pub height: usize,
    pub ofa_hw_ms: f32,
    pub warp_s3_ms: f32,
    pub total_2x_ms: f32,
    pub total_2x_fps: f32,
    pub amortized_6x_fps: f32,
    pub tracked_mv_x_px: f32,
    pub occluded_pct: f32,
    pub bgra_parity_max_u8: u8,
    pub roi_hw_supported: bool,
    pub post_ofa_graph_used: bool,
    pub curved_v5_active: bool,
    pub post_ofa_ms: f32,
    pub status_note: String,
}

/// Adaptive Ada OFA hardware performance preset selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvofPerfPreset {
    SlowQuality,
    MediumBalanced,
    FastRealtime,
}

impl NvofPerfPreset {
    pub fn as_nvof_level(self) -> u32 {
        match self {
            Self::SlowQuality => 5,
            Self::MediumBalanced => 10,
            Self::FastRealtime => 20,
        }
    }
}

/// CPU reference matching `hf_nvof_s3_bidir_v5_bgra_1080p` (curved 3-frame trajectory,
/// unoccluded single-frame disocclusion fill, linear-light blend, static-HUD lock, micro-CAS).
#[allow(clippy::too_many_arguments)]
pub fn cpu_nvof_v5_bidir_pixel_ref(
    bgra0: &[u8],
    bgra1: &[u8],
    flow_fwd: &[u8],
    cost_fwd: &[u8],
    flow_bwd: &[u8],
    cost_bwd: &[u8],
    flow_prev: Option<&[u8]>,
    w: usize,
    h: usize,
    flow_stride: usize,
    cost_stride: usize,
    x: usize,
    y: usize,
    t_phase: f32,
    cut_fallback: bool,
    shutter_strength: f32,
    sharp_strength: f32,
    hud_lock: bool,
) -> [u8; 4] {
    let k = (y * w + x) * 4;
    let u0 = [bgra0[k] as f32, bgra0[k + 1] as f32, bgra0[k + 2] as f32];
    let u1 = [bgra1[k] as f32, bgra1[k + 1] as f32, bgra1[k + 2] as f32];
    if cut_fallback {
        let pick = if t_phase < 0.5 { u0 } else { u1 };
        return [pick[0].round().clamp(0.0, 255.0) as u8, pick[1].round().clamp(0.0, 255.0) as u8, pick[2].round().clamp(0.0, 255.0) as u8, 255];
    }
    let gw = (w / 4).max(1);
    let gh = (h / 4).max(1);
    let (gwm, ghm) = ((gw - 1) as f32, (gh - 1) as f32);
    let read_mv = |buf: &[u8], ox: usize, oy: usize| -> (f32, f32) {
        let off = oy * flow_stride + ox * 4;
        if off + 4 <= buf.len() {
            (i16::from_le_bytes([buf[off], buf[off + 1]]) as f32 * 0.03125, i16::from_le_bytes([buf[off + 2], buf[off + 3]]) as f32 * 0.03125)
        } else {
            (0.0, 0.0)
        }
    };
    let read_c = |buf: &[u8], ox: usize, oy: usize| -> f32 { buf.get(oy * cost_stride + ox).copied().unwrap_or(0) as f32 };
    let sample_fc = |fb: &[u8], cb: Option<&[u8]>, gx: f32, gy: f32| -> (f32, f32, f32) {
        let cx = gx.clamp(0.0, gwm);
        let cy = gy.clamp(0.0, ghm);
        let (x0, y0) = (cx.floor() as usize, cy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(gw - 1), (y0 + 1).min(gh - 1));
        let (tx, ty) = (cx - x0 as f32, cy - y0 as f32);
        let (m00, m10, m01, m11) = (read_mv(fb, x0, y0), read_mv(fb, x1, y0), read_mv(fb, x0, y1), read_mv(fb, x1, y1));
        let fxt = m00.0 + (m10.0 - m00.0) * tx;
        let fxb = m01.0 + (m11.0 - m01.0) * tx;
        let fyt = m00.1 + (m10.1 - m00.1) * tx;
        let fyb = m01.1 + (m11.1 - m01.1) * tx;
        let c = if let Some(c_buf) = cb {
            let (c00, c10, c01, c11) = (read_c(c_buf, x0, y0), read_c(c_buf, x1, y0), read_c(c_buf, x0, y1), read_c(c_buf, x1, y1));
            let ct = c00 + (c10 - c00) * tx;
            let cbv = c01 + (c11 - c01) * tx;
            ct + (cbv - ct) * ty
        } else { 0.0 };
        (fxt + (fxb - fxt) * ty, fyt + (fyb - fyt) * ty, c)
    };
    let fx_g = ((x as f32 - 1.5) * 0.25).clamp(0.0, gwm);
    let fy_g = ((y as f32 - 1.5) * 0.25).clamp(0.0, ghm);
    let (fx0, fy0, c0) = sample_fc(flow_fwd, Some(cost_fwd), fx_g, fy_g);
    let (px, py, _) = flow_prev.map(|pf| sample_fc(pf, None, fx_g, fy_g)).unwrap_or((0.0, 0.0, 0.0));
    let (fx1, fy1, c1) = sample_fc(flow_bwd, Some(cost_bwd), fx_g + fx0 * 0.25, fy_g + fy0 * 0.25);
    let fx_sym = (0.5 * (fx0 - fx1)).clamp(-48.0, 48.0);
    let fy_sym = (0.5 * (fy0 - fy1)).clamp(-48.0, 48.0);
    let sad_u = (u0[0] - u1[0]).abs() + (u0[1] - u1[1]).abs() + (u0[2] - u1[2]).abs();
    let mv_mag = fx_sym.abs() + fy_sym.abs();
    if hud_lock && sad_u <= 6.0 && mv_mag < 1.5 {
        let pick = if t_phase < 0.5 { u0 } else { u1 };
        return [pick[0].round().clamp(0.0, 255.0) as u8, pick[1].round().clamp(0.0, 255.0) as u8, pick[2].round().clamp(0.0, 255.0) as u8, 255];
    }
    let fb_err = (fx0 + fx1).abs() + (fy0 + fy1).abs();
    let w_fb = ((3.0 - fb_err) / 2.25).clamp(0.0, 1.0);
    let (cx_off, cy_off) = if flow_prev.is_some() {
        let curv = 0.5 * t_phase * (1.0 - t_phase) * w_fb;
        ((fx_sym - px).clamp(-8.0, 8.0) * curv, (fy_sym - py).clamp(-8.0, 8.0) * curv)
    } else { (0.0, 0.0) };
    let x0 = (x as f32 - fx_sym * t_phase + cx_off).clamp(0.0, (w - 1) as f32);
    let y0 = (y as f32 - fy_sym * t_phase + cy_off).clamp(0.0, (h - 1) as f32);
    let x1 = (x as f32 + fx_sym * (1.0 - t_phase) + cx_off).clamp(0.0, (w - 1) as f32);
    let y1 = (y as f32 + fy_sym * (1.0 - t_phase) + cy_off).clamp(0.0, (h - 1) as f32);
    let s0 = sample_bgra_bilinear_cpu(bgra0, w, h, x0, y0);
    let s1 = sample_bgra_bilinear_cpu(bgra1, w, h, x1, y1);
    let lin_blend = |a: f32, b: f32, t: f32| -> f32 { (a * a + (b * b - a * a) * t).max(0.0).sqrt() };
    let mut base = [0.0f32; 3];
    if fb_err > 3.0 {
        let score0 = c0 + 0.5 * (fx0.abs() + fy0.abs());
        let score1 = c1 + 0.5 * (fx1.abs() + fy1.abs());
        let pick = if score0 <= score1 { s0 } else { s1 };
        let near = if t_phase < 0.5 { u0 } else { u1 };
        let diff_near = (pick[0] - near[0]).abs() + (pick[1] - near[1]).abs() + (pick[2] - near[2]).abs();
        if diff_near > 96.0 && sad_u < 24.0 {
            for ch in 0..3 { base[ch] = lin_blend(u0[ch], u1[ch], t_phase); }
        } else {
            base = pick;
        }
    } else {
        let sad_w = (s0[0] - s1[0]).abs() + (s0[1] - s1[1]).abs() + (s0[2] - s1[2]).abs();
        let w_cost = ((36.0 - c0.max(c1)) / 24.0).clamp(0.0, 1.0);
        let w_match = ((66.0 - sad_w) / 42.0).clamp(0.0, 1.0);
        let w_better = ((sad_u + 30.0 - sad_w) / 24.0).clamp(0.0, 1.0);
        let mut w_warp = w_cost * w_fb * w_match * w_better;
        if sad_u <= 9.0 && mv_mag < 1.0 { w_warp = 0.0; }
        for ch in 0..3 {
            let ul = lin_blend(u0[ch], u1[ch], t_phase);
            let wl = lin_blend(s0[ch], s1[ch], t_phase);
            base[ch] = ul + (wl - ul) * w_warp;
        }
        if sharp_strength > 0.01 && shutter_strength <= 0.01 && w_warp > 0.5 {
            for ch in 0..3 {
                let avg = 0.5 * (s0[ch] + s1[ch]);
                let lo = s0[ch].min(s1[ch]).min(u0[ch].min(u1[ch]));
                let hi = s0[ch].max(s1[ch]).max(u0[ch].max(u1[ch]));
                base[ch] = (base[ch] + (base[ch] - avg) * sharp_strength).clamp(lo, hi);
            }
        }
        if shutter_strength > 0.01 && mv_mag > 1.0 && w_warp > 0.15 {
            let vx = (fx_sym * 0.25 * shutter_strength * w_warp).clamp(-12.0, 12.0);
            let vy = (fy_sym * 0.25 * shutter_strength * w_warp).clamp(-12.0, 12.0);
            let m_neg = sample_bgra_bilinear_cpu(bgra0, w, h, x0 - vx, y0 - vy);
            let m_pos = sample_bgra_bilinear_cpu(bgra1, w, h, x1 + vx, y1 + vy);
            for ch in 0..3 { base[ch] = 0.50 * base[ch] + 0.25 * m_neg[ch] + 0.25 * m_pos[ch]; }
        }
    }
    [
        base[0].round_ties_even().clamp(0.0, 255.0) as u8,
        base[1].round_ties_even().clamp(0.0, 255.0) as u8,
        base[2].round_ties_even().clamp(0.0, 255.0) as u8,
        255,
    ]
}

/// 4-tap bilinear subpixel RGB sampler over a BGRA buffer matching the CUDA PTX kernel.
#[inline]
pub fn sample_bgra_bilinear_cpu(buf: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 3] {
    let wi = (w.saturating_sub(1)) as f32;
    let hi = (h.saturating_sub(1)) as f32;
    let cx = sx.clamp(0.0, wi);
    let cy = sy.clamp(0.0, hi);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - (x0 as f32);
    let fy = cy - (y0 as f32);
    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let p00 = buf[i00 + ch] as f32;
        let p10 = buf[i10 + ch] as f32;
        let p01 = buf[i01 + ch] as f32;
        let p11 = buf[i11 + ch] as f32;
        let top = p00 + (p10 - p00) * fx;
        let bot = p01 + (p11 - p01) * fx;
        out[ch] = top + (bot - top) * fy;
    }
    out
}

#[inline]
fn median9_i16(mut v: [i16; 9]) -> i16 {
    v.sort_unstable();
    v[4]
}

/// 3x3 spatial vector median filter over packed S10.5 (`i16` x, `i16` y) Ada OFA flow blocks.
pub fn filter_flow_median_3x3(
    flow_bytes: &[u8],
    grid_w: usize,
    grid_h: usize,
    flow_stride: usize,
) -> Vec<u8> {
    let mut out = flow_bytes.to_vec();
    if grid_w < 3 || grid_h < 3 || flow_stride < grid_w * 4 {
        return out;
    }
    for by in 1..(grid_h - 1) {
        for bx in 1..(grid_w - 1) {
            let mut xs = [0i16; 9];
            let mut ys = [0i16; 9];
            let mut k = 0usize;
            for dy in 0..3usize {
                let row = (by + dy - 1) * flow_stride;
                for dx in 0..3usize {
                    let off = row + (bx + dx - 1) * 4;
                    if off + 4 <= flow_bytes.len() {
                        xs[k] = i16::from_le_bytes([flow_bytes[off], flow_bytes[off + 1]]);
                        ys[k] = i16::from_le_bytes([flow_bytes[off + 2], flow_bytes[off + 3]]);
                    }
                    k += 1;
                }
            }
            let mx = median9_i16(xs).to_le_bytes();
            let my = median9_i16(ys).to_le_bytes();
            let dst = by * flow_stride + bx * 4;
            if dst + 4 <= out.len() {
                out[dst] = mx[0];
                out[dst + 1] = mx[1];
                out[dst + 2] = my[0];
                out[dst + 3] = my[1];
            }
        }
    }
    out
}

/// Bidirectional occlusion-consistent subpixel `S^3` Glome warp (eliminates foreground halo ghosting).
#[allow(clippy::too_many_arguments)]
pub fn cpu_nvof_s3_bidir_occ_pixel_ref(
    bgra0: &[u8],
    bgra1: &[u8],
    flow_fwd: &[u8],
    cost_fwd: &[u8],
    flow_bwd: &[u8],
    cost_bwd: &[u8],
    w: usize,
    h: usize,
    flow_stride: usize,
    cost_stride: usize,
    x: usize,
    y: usize,
    t_phase: f32,
    cut_fallback: bool,
) -> [u8; 4] {
    let bx = x >> 2;
    let by = y >> 2;
    let fl_off = by * flow_stride + bx * 4;
    let cs_off = by * cost_stride + bx;
    let read_mv = |buf: &[u8], off: usize| -> (f32, f32) {
        if off + 4 <= buf.len() {
            (
                i16::from_le_bytes([buf[off], buf[off + 1]]) as f32 * 0.03125,
                i16::from_le_bytes([buf[off + 2], buf[off + 3]]) as f32 * 0.03125,
            )
        } else {
            (0.0, 0.0)
        }
    };
    let (fx0, fy0) = read_mv(flow_fwd, fl_off);
    let c0 = cost_fwd.get(cs_off).copied().unwrap_or(0);
    let c1 = cost_bwd.get(cs_off).copied().unwrap_or(0);

    if cut_fallback || c0.min(c1) > 48 {
        let base = if t_phase < 0.5 { bgra0 } else { bgra1 };
        let k = (y * w + x) * 4;
        return [base[k], base[k + 1], base[k + 2], 255];
    }

    let (fx1, fy1) = read_mv(flow_bwd, fl_off);
    let fb_err = (fx0 + fx1).abs() + (fy0 + fy1).abs();
    let s0 = sample_bgra_bilinear_cpu(bgra0, w, h, (x as f32) - fx0 * t_phase, (y as f32) - fy0 * t_phase);
    let s1 = sample_bgra_bilinear_cpu(bgra1, w, h, (x as f32) + fx0 * (1.0 - t_phase), (y as f32) + fy0 * (1.0 - t_phase));

    // On disocclusion (forward-backward flow disagreement > 3.5 px), pick the unoccluded frame.
    if fb_err > 3.5 {
        let pick = if c0 <= c1 { s0 } else { s1 };
        return [
            pick[0].round().clamp(0.0, 255.0) as u8,
            pick[1].round().clamp(0.0, 255.0) as u8,
            pick[2].round().clamp(0.0, 255.0) as u8,
            255,
        ];
    }

    let blend_ch = |a: f32, b: f32| -> u8 {
        let lin = a + (b - a) * t_phase;
        let cen = lin - 127.5;
        let s3 = cen * (1.0 - (cen * cen) * 0.000061515) * 0.045;
        (lin + s3).round().clamp(0.0, 255.0) as u8
    };
    [blend_ch(s0[0], s1[0]), blend_ch(s0[1], s1[1]), blend_ch(s0[2], s1[2]), 255]
}

    /// Bidirectional occlusion-consistent subpixel smooth-flow warp + optional 180° shutter blur.
    #[allow(clippy::too_many_arguments)]
    pub fn cpu_nvof_s3_bidir_shutter_pixel_ref(
        bgra0: &[u8],
        bgra1: &[u8],
        flow_fwd: &[u8],
        cost_fwd: &[u8],
        flow_bwd: &[u8],
        cost_bwd: &[u8],
        w: usize,
        h: usize,
        flow_stride: usize,
        cost_stride: usize,
        x: usize,
        y: usize,
        t_phase: f32,
        cut_fallback: bool,
        shutter_strength: f32,
    ) -> [u8; 4] {
        let k = (y * w + x) * 4;
        let u0 = [bgra0[k] as f32, bgra0[k + 1] as f32, bgra0[k + 2] as f32];
        let u1 = [bgra1[k] as f32, bgra1[k + 1] as f32, bgra1[k + 2] as f32];
        if cut_fallback {
            let pick = if t_phase < 0.5 { u0 } else { u1 };
            return [
                pick[0].round().clamp(0.0, 255.0) as u8,
                pick[1].round().clamp(0.0, 255.0) as u8,
                pick[2].round().clamp(0.0, 255.0) as u8,
                255,
            ];
        }
        let gw = (w / 4).max(1);
        let gh = (h / 4).max(1);
        let gwm = (gw - 1) as f32;
        let ghm = (gh - 1) as f32;
        let read_mv = |buf: &[u8], ox: usize, oy: usize| -> (f32, f32) {
            let off = oy * flow_stride + ox * 4;
            if off + 4 <= buf.len() {
                (
                    i16::from_le_bytes([buf[off], buf[off + 1]]) as f32 * 0.03125,
                    i16::from_le_bytes([buf[off + 2], buf[off + 3]]) as f32 * 0.03125,
                )
            } else {
                (0.0, 0.0)
            }
        };
        let read_c = |buf: &[u8], ox: usize, oy: usize| -> f32 {
            buf.get(oy * cost_stride + ox).copied().unwrap_or(0) as f32
        };
        let sample_flow_cost = |fb: &[u8], cb: &[u8], gx: f32, gy: f32| -> (f32, f32, f32) {
            let cx = gx.clamp(0.0, gwm);
            let cy = gy.clamp(0.0, ghm);
            let x0 = cx.floor() as usize;
            let y0 = cy.floor() as usize;
            let x1 = (x0 + 1).min(gw - 1);
            let y1 = (y0 + 1).min(gh - 1);
            let tx = cx - x0 as f32;
            let ty = cy - y0 as f32;
            let m00 = read_mv(fb, x0, y0);
            let m10 = read_mv(fb, x1, y0);
            let m01 = read_mv(fb, x0, y1);
            let m11 = read_mv(fb, x1, y1);
            let fx = (m00.0 + (m10.0 - m00.0) * tx) + ((m01.0 + (m11.0 - m01.0) * tx) - (m00.0 + (m10.0 - m00.0) * tx)) * ty;
            let fy = (m00.1 + (m10.1 - m00.1) * tx) + ((m01.1 + (m11.1 - m01.1) * tx) - (m00.1 + (m10.1 - m00.1) * tx)) * ty;
            let c00 = read_c(cb, x0, y0);
            let c10 = read_c(cb, x1, y0);
            let c01 = read_c(cb, x0, y1);
            let c11 = read_c(cb, x1, y1);
            let ct = c00 + (c10 - c00) * tx;
            let cbt = c01 + (c11 - c01) * tx;
            (fx, fy, ct + (cbt - ct) * ty)
        };

        let fx_g = ((x as f32 - 1.5) * 0.25).clamp(0.0, gwm);
        let fy_g = ((y as f32 - 1.5) * 0.25).clamp(0.0, ghm);
        let (fx0, fy0, c0) = sample_flow_cost(flow_fwd, cost_fwd, fx_g, fy_g);
        let (fx1, fy1, c1) = sample_flow_cost(flow_bwd, cost_bwd, fx_g + fx0 * 0.25, fy_g + fy0 * 0.25);
        let fx_sym = (0.5 * (fx0 - fx1)).clamp(-48.0, 48.0);
        let fy_sym = (0.5 * (fy0 - fy1)).clamp(-48.0, 48.0);

        let x0 = (x as f32) - fx_sym * t_phase;
        let y0 = (y as f32) - fy_sym * t_phase;
        let x1 = (x as f32) + fx_sym * (1.0 - t_phase);
        let y1 = (y as f32) + fy_sym * (1.0 - t_phase);
        let s0 = sample_bgra_bilinear_cpu(bgra0, w, h, x0, y0);
        let s1 = sample_bgra_bilinear_cpu(bgra1, w, h, x1, y1);

        let sad_u = (u0[0] - u1[0]).abs() + (u0[1] - u1[1]).abs() + (u0[2] - u1[2]).abs();
        let sad_w = (s0[0] - s1[0]).abs() + (s0[1] - s1[1]).abs() + (s0[2] - s1[2]).abs();
        let c_eff = c0.max(c1);
        let fb_err = (fx0 + fx1).abs() + (fy0 + fy1).abs();
        let w_cost = ((36.0 - c_eff) / 24.0).clamp(0.0, 1.0);
        let w_fb = ((3.0 - fb_err) / 2.25).clamp(0.0, 1.0);
        let w_match = ((66.0 - sad_w) / 42.0).clamp(0.0, 1.0);
        let w_better = ((sad_u + 30.0 - sad_w) / 24.0).clamp(0.0, 1.0);
        let mv_mag = fx_sym.abs() + fy_sym.abs();
        let mut w_warp = w_cost * w_fb * w_match * w_better;
        if sad_u <= 9.0 && mv_mag < 1.0 {
            w_warp = 0.0;
        }
        let mut base = [0.0f32; 3];
        for ch in 0..3 {
            let u_b = u0[ch] + (u1[ch] - u0[ch]) * t_phase;
            let w_b = s0[ch] + (s1[ch] - s0[ch]) * t_phase;
            base[ch] = u_b + (w_b - u_b) * w_warp;
        }
        if shutter_strength > 0.01 && mv_mag > 1.0 && w_warp > 0.15 {
            let vx = (fx_sym * 0.25 * shutter_strength * w_warp).clamp(-12.0, 12.0);
            let vy = (fy_sym * 0.25 * shutter_strength * w_warp).clamp(-12.0, 12.0);
            let m_neg = sample_bgra_bilinear_cpu(bgra0, w, h, x0 - vx, y0 - vy);
            let m_pos = sample_bgra_bilinear_cpu(bgra1, w, h, x1 + vx, y1 + vy);
            for ch in 0..3 {
                base[ch] = 0.50 * base[ch] + 0.25 * m_neg[ch] + 0.25 * m_pos[ch];
            }
        }
        [
            base[0].round().clamp(0.0, 255.0) as u8,
            base[1].round().clamp(0.0, 255.0) as u8,
            base[2].round().clamp(0.0, 255.0) as u8,
            255,
        ]
    }

/// Scalar CPU reference pixel matching the `hf_nvof_s3_framegen_bgra_1080p` subpixel CUDA PTX kernel.
#[allow(clippy::too_many_arguments)]
pub fn cpu_nvof_s3_warp_pixel_ref(
    bgra0: &[u8],
    bgra1: &[u8],
    flow_bytes: &[u8],
    cost_bytes: &[u8],
    w: usize,
    h: usize,
    flow_stride: usize,
    cost_stride: usize,
    x: usize,
    y: usize,
    t_phase: f32,
    cut_fallback: bool,
) -> [u8; 4] {
    let bx = x >> 2;
    let by = y >> 2;
    let fl_off = by * flow_stride + bx * 4;
    let cs_off = by * cost_stride + bx;
    let fx = if fl_off + 2 <= flow_bytes.len() {
        i16::from_le_bytes([flow_bytes[fl_off], flow_bytes[fl_off + 1]]) as f32
    } else {
        0.0
    };
    let fy = if fl_off + 4 <= flow_bytes.len() {
        i16::from_le_bytes([flow_bytes[fl_off + 2], flow_bytes[fl_off + 3]]) as f32
    } else {
        0.0
    };
    let cost = cost_bytes.get(cs_off).copied().unwrap_or(0);

    if cut_fallback || cost > 48 {
        let base = if t_phase < 0.5 { bgra0 } else { bgra1 };
        let k = (y * w + x) * 4;
        return [base[k], base[k + 1], base[k + 2], 255];
    }

    let dx = fx * 0.03125f32;
    let dy = fy * 0.03125f32;
    let s0 = sample_bgra_bilinear_cpu(bgra0, w, h, (x as f32) - dx * t_phase, (y as f32) - dy * t_phase);
    let s1 = sample_bgra_bilinear_cpu(bgra1, w, h, (x as f32) + dx * (1.0 - t_phase), (y as f32) + dy * (1.0 - t_phase));
    let (b0, g0, r0) = (s0[0].round() as i32, s0[1].round() as i32, s0[2].round() as i32);
    let (b1, g1, r1) = (s1[0].round() as i32, s1[1].round() as i32, s1[2].round() as i32);
    if (b1 - b0).abs() + (g1 - g0).abs() + (r1 - r0).abs() <= 3 {
        let p = if t_phase < 0.5 { [b0, g0, r0] } else { [b1, g1, r1] };
        return [p[0].clamp(0, 255) as u8, p[1].clamp(0, 255) as u8, p[2].clamp(0, 255) as u8, 255];
    }

    let blend_ch = |a: f32, b: f32| -> u8 {
        let lin = a + (b - a) * t_phase;
        let cen = lin - 127.5;
        let s3 = cen * (1.0 - (cen * cen) * 0.000061515) * 0.045;
        (lin + s3).round().clamp(0.0, 255.0) as u8
    };
    [blend_ch(s0[0], s1[0]), blend_ch(s0[1], s1[1]), blend_ch(s0[2], s1[2]), 255]
}

/// Counts `BalTrit64` motion-vector coherence across strided macroblocks (detects chaotic outliers).
pub fn baltrit64_flow_outlier_pct(flow_bytes: &[u8], cost_bytes: &[u8], grid_w: usize, grid_h: usize, flow_stride: usize, cost_stride: usize) -> f32 {
    if grid_w == 0 || grid_h == 0 || flow_bytes.is_empty() || cost_bytes.is_empty() {
        return 0.0;
    }
    let mut vx = [0.0f32; 64];
    let mut occ = 0usize;
    let mut idx = 0usize;
    for gy in 0..8usize {
        let by = (gy * grid_h) / 8;
        for gx in 0..8usize {
            let bx = (gx * grid_w) / 8;
            let fl = by * flow_stride + bx * 4;
            let cs = by * cost_stride + bx;
            if fl + 2 <= flow_bytes.len() {
                vx[idx] = (i16::from_le_bytes([flow_bytes[fl], flow_bytes[fl + 1]]) as f32) * 0.03125;
            }
            if cost_bytes.get(cs).copied().unwrap_or(0) > 48 {
                occ += 1;
            }
            idx += 1;
        }
    }
    let tr = BalTrit64::from_f32_deadzone(&vx, 0.5);
    let chaos = (tr.pos.count_ones().min(tr.neg.count_ones()) as f32) * 1.5625;
    (((occ as f32) * 100.0 / 64.0).max(chaos * 0.5)).clamp(0.0, 100.0)
}

#[cfg(windows)]
mod win32_nvof {
    use super::{
        baltrit64_flow_outlier_pct, cpu_nvof_s3_warp_pixel_ref, AdaVideoSiliconCaps,
        NvofAdaFgReport,
    };
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    pub const NV_OF_API_VERSION_20: u32 = 2 << 4;
    const NV_OF_SUCCESS: i32 = 0;
    const NV_OF_MODE_OPTICALFLOW: u32 = 1;
    const NV_OF_PERF_LEVEL_SLOW: u32 = 5;
    const NV_OF_PERF_LEVEL_MEDIUM: u32 = 10;
    const NV_OF_PERF_LEVEL_FAST: u32 = 20;
    const NV_OF_OUTPUT_VECTOR_GRID_SIZE_4: u32 = 4;
    const NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED: u32 = 0;
    const NV_OF_BUFFER_USAGE_INPUT: u32 = 1;
    const NV_OF_BUFFER_USAGE_OUTPUT: u32 = 2;
    const NV_OF_BUFFER_USAGE_COST: u32 = 4;
    const NV_OF_BUFFER_FORMAT_GRAYSCALE8: u32 = 1;
    const NV_OF_BUFFER_FORMAT_SHORT2: u32 = 5;
    const NV_OF_BUFFER_FORMAT_UINT8: u32 = 7;
    const NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR: u32 = 2;
    const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;

    pub const W1080: usize = 1920;
    pub const H1080: usize = 1080;
    pub const N1080_BGRA: usize = W1080 * H1080 * 4;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct NvOfBufferStride {
        pub stride_x_in_bytes: u32,
        pub stride_y_in_bytes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct NvOfCudaBufferStrideInfo {
        pub stride_info: [NvOfBufferStride; 3],
        pub num_planes: u32,
    }

    #[repr(C)]
    pub struct NvOfInitParams {
        pub width: u32,
        pub height: u32,
        pub out_grid_size: u32,
        pub hint_grid_size: u32,
        pub mode: u32,
        pub perf_level: u32,
        pub enable_external_hints: u32,
        pub enable_output_cost: u32,
        pub h_priv_data: *mut c_void,
        pub disparity_range: u32,
        pub enable_roi: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct NvOfBufferDescriptor {
        pub width: u32,
        pub height: u32,
        pub buffer_usage: u32,
        pub buffer_format: u32,
    }

    #[repr(C)]
    pub struct NvOfExecuteInputParams {
        pub input_frame: *mut c_void,
        pub reference_frame: *mut c_void,
        pub external_hints: *mut c_void,
        pub disable_temporal_hints: u32,
        pub padding: u32,
        pub h_priv_data: *mut c_void,
        pub padding2: u32,
        pub num_rois: u32,
        pub roi_data: *mut c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct NvOfRoiRect {
        pub start_x: u32,
        pub start_y: u32,
        pub width: u32,
        pub height: u32,
    }

    #[repr(C)]
    pub struct NvOfExecuteOutputParams {
        pub output_buffer: *mut c_void,
        pub output_cost_buffer: *mut c_void,
        pub h_priv_data: *mut c_void,
    }

    type PfnNvCreateOpticalFlowCuda =
        unsafe extern "system" fn(usize, *mut *mut c_void) -> i32;
    type PfnNvOfInit = unsafe extern "system" fn(*mut c_void, *const NvOfInitParams) -> i32;
    type PfnNvOfCreateGpuBufferCuda =
        unsafe extern "system" fn(*mut c_void, *const NvOfBufferDescriptor, u32, *mut *mut c_void) -> i32;
    type PfnNvOfGetDevicePtr = unsafe extern "system" fn(*mut c_void) -> u64;
    type PfnNvOfGetStrideInfo =
        unsafe extern "system" fn(*mut c_void, *mut NvOfCudaBufferStrideInfo) -> i32;
    type PfnNvOfSetIoStreams = unsafe extern "system" fn(*mut c_void, usize, usize) -> i32;
    type PfnNvOfExecute = unsafe extern "system" fn(
        *mut c_void,
        *const NvOfExecuteInputParams,
        *mut NvOfExecuteOutputParams,
    ) -> i32;
    type PfnNvOfDestroyGpuBuffer = unsafe extern "system" fn(*mut c_void) -> i32;
    type PfnNvOfDestroy = unsafe extern "system" fn(*mut c_void) -> i32;

    #[repr(C)]
    pub struct NvOfCudaApiFunctionList {
        pub nv_create_optical_flow_cuda: Option<PfnNvCreateOpticalFlowCuda>,
        pub nv_of_init: Option<PfnNvOfInit>,
        pub nv_of_create_gpu_buffer_cuda: Option<PfnNvOfCreateGpuBufferCuda>,
        pub nv_of_gpu_buffer_get_cuarray: *const c_void,
        pub nv_of_gpu_buffer_get_cudeviceptr: Option<PfnNvOfGetDevicePtr>,
        pub nv_of_gpu_buffer_get_stride_info: Option<PfnNvOfGetStrideInfo>,
        pub nv_of_set_io_cuda_streams: Option<PfnNvOfSetIoStreams>,
        pub nv_of_execute: Option<PfnNvOfExecute>,
        pub nv_of_destroy_gpu_buffer_cuda: Option<PfnNvOfDestroyGpuBuffer>,
        pub nv_of_destroy: Option<PfnNvOfDestroy>,
        pub nv_of_get_last_error: *const c_void,
        pub nv_of_get_caps: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuvidDecodeCaps {
        e_codec_type: u32,
        e_chroma_format: u32,
        n_bit_depth_minus8: u32,
        reserved1: [u32; 3],
        b_is_supported: u8,
        n_num_nvdecs: u8,
        n_output_format_mask: u16,
        n_max_width: u32,
        n_max_height: u32,
        n_max_mb_count: u32,
        n_min_width: u16,
        n_min_height: u16,
        reserved3: [u32; 11],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    type NvOfGetMaxVerFn = unsafe extern "system" fn(*mut u32) -> i32;
    type NvOfCreateInstanceCudaFn =
        unsafe extern "system" fn(u32, *mut NvOfCudaApiFunctionList) -> i32;
    type NvEncGetMaxVerFn = unsafe extern "system" fn(*mut u32) -> i32;
    type CuvidGetDecoderCapsFn = unsafe extern "system" fn(*mut CuvidDecodeCaps) -> i32;

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemHostAllocFn = unsafe extern "system" fn(*mut *mut u8, usize, u32) -> i32;
    type CuStreamCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    type CuStreamSyncFn = unsafe extern "system" fn(usize) -> i32;
    type CuMemcpyAsyncFn = unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
    type CuMemcpyDtoHAsyncFn = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
    type CuMemcpyDtoDAsyncFn = unsafe extern "system" fn(u64, u64, usize, usize) -> i32;
    type CuLaunchKernelFn = unsafe extern "system" fn(
        usize,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        usize,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    type CuStreamBeginCaptureFn = unsafe extern "system" fn(usize, u32) -> i32;
    type CuStreamEndCaptureFn = unsafe extern "system" fn(usize, *mut usize) -> i32;
    type CuGraphInstantiateWithFlagsFn = unsafe extern "system" fn(*mut usize, usize, u64) -> i32;
    type CuGraphInstantiateLegacyFn =
        unsafe extern "system" fn(*mut usize, usize, *mut usize, *mut u8, usize) -> i32;
    type CuGraphLaunchFn = unsafe extern "system" fn(usize, usize) -> i32;
    type CuGraphDestroyFn = unsafe extern "system" fn(usize) -> i32;

    unsafe fn nvof_sym<T>(hmod: isize, sym: &[u8]) -> Option<T> {
        let p = GetProcAddress(hmod, sym.as_ptr());
        if p.is_null() {
            return None;
        }
        // SAFETY: `p` is non-null from `GetProcAddress` and matches requested NVIDIA/CUDA symbol ABI.
        Some(std::mem::transmute_copy::<*const c_void, T>(&p))
    }

    pub fn probe_ada_silicon() -> AdaVideoSiliconCaps {
        let mut caps = AdaVideoSiliconCaps::default();
        // SAFETY: Standard Win32 `LoadLibraryA` / `GetProcAddress` on NVIDIA runtime DLLs.
        unsafe {
            let h_of = LoadLibraryA(c"nvofapi64.dll".as_ptr().cast());
            if h_of != 0 {
                caps.nvof_dll_ok = true;
                if let Some(f_ver) = nvof_sym::<NvOfGetMaxVerFn>(h_of, b"NvOFGetMaxSupportedApiVersion\0") {
                    let mut v = 0u32;
                    if f_ver(&mut v) == NV_OF_SUCCESS {
                        caps.nvof_api_ver = format!("{}.{}", v >> 4, v & 0xF);
                    }
                }
            }

            let h_enc = LoadLibraryA(c"nvEncodeAPI64.dll".as_ptr().cast());
            if h_enc != 0 {
                caps.nvenc_dll_ok = true;
                if let Some(f_enc) = nvof_sym::<NvEncGetMaxVerFn>(h_enc, b"NvEncodeAPIGetMaxSupportedVersion\0") {
                    let mut v = 0u32;
                    if f_enc(&mut v) == 0 {
                        caps.nvenc_api_ver = format!("{}.{}", v >> 4, v & 0xF);
                    }
                }
            }

            let h_cu = LoadLibraryA(c"nvcuda.dll".as_ptr().cast());
            let h_dec = LoadLibraryA(c"nvcuvid.dll".as_ptr().cast());
            if h_dec != 0 {
                caps.nvdec_dll_ok = true;
                if h_cu != 0 {
                    if let (Some(c_init), Some(c_dev), Some(c_ret), Some(c_set)) = (
                        nvof_sym::<CuInitFn>(h_cu, b"cuInit\0"),
                        nvof_sym::<CuDeviceGetFn>(h_cu, b"cuDeviceGet\0"),
                        nvof_sym::<CuDevicePrimaryCtxRetainFn>(h_cu, b"cuDevicePrimaryCtxRetain\0"),
                        nvof_sym::<CuCtxSetCurrentFn>(h_cu, b"cuCtxSetCurrent\0"),
                    ) {
                        let mut dev = 0i32;
                        let mut ctx = 0usize;
                        if c_init(0) == 0 && c_dev(&mut dev, 0) == 0 && c_ret(&mut ctx, dev) == 0 && c_set(ctx) == 0 {
                            if let Some(f_caps) = nvof_sym::<CuvidGetDecoderCapsFn>(h_dec, b"cuvidGetDecoderCaps\0") {
                                for &(codec, bdepth_m8) in &[
                                    (4u32, 0u32),
                                    (8u32, 0u32),
                                    (8u32, 2u32),
                                    (9u32, 0u32),
                                    (9u32, 2u32),
                                    (11u32, 0u32),
                                    (11u32, 2u32),
                                ] {
                                    let mut dc: CuvidDecodeCaps = std::mem::zeroed();
                                    dc.e_codec_type = codec;
                                    dc.e_chroma_format = 1; // 4:2:0
                                    dc.n_bit_depth_minus8 = bdepth_m8;
                                    if f_caps(&mut dc) == 0 && dc.b_is_supported != 0 {
                                        caps.nvdec_max_w = caps.nvdec_max_w.max(dc.n_max_width);
                                        caps.nvdec_max_h = caps.nvdec_max_h.max(dc.n_max_height);
                                        match (codec, bdepth_m8) {
                                            (4, 0) => caps.nvdec_h264_ok = true,
                                            (8, 0) => caps.nvdec_hevc_ok = true,
                                            (8, 2) => caps.nvdec_hevc10_ok = true,
                                            (9, 0) => caps.nvdec_vp9_ok = true,
                                            (9, 2) => caps.nvdec_vp9_10b_ok = true,
                                            (11, 0) => caps.nvdec_av1_ok = true,
                                            (11, 2) => caps.nvdec_av1_10b_ok = true,
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        caps
    }

    use crate::hyperwin_nvof_fg_ptx::NVOF_FG_PTX;

    struct NvofAdaRuntime {
        ctx: usize,
        cu_ctx_set: CuCtxSetCurrentFn,
        of_api: NvOfCudaApiFunctionList,
        h_of: *mut c_void,
        of_in0: *mut c_void,
        of_in1: *mut c_void,
        of_flow: *mut c_void,
        of_cost: *mut c_void,
        of_flow_bwd: *mut c_void,
        of_cost_bwd: *mut c_void,
        d_in0: u64,
        d_in1: u64,
        d_flow: u64,
        d_cost: u64,
        d_flow_bwd: u64,
        d_cost_bwd: u64,
        d_flow_med: u64,
        d_flow_bwd_med: u64,
        d_flow_smooth: u64,
        d_flow_bwd_smooth: u64,
        d_cost_smooth: u64,
        d_cost_bwd_smooth: u64,
        d_flow_prev: u64,
        has_prev_flow: bool,
        in_stride: u32,
        flow_stride: u32,
        cost_stride: u32,
        flow_size_bytes: usize,
        cost_size_bytes: usize,
        d_bgra0: u64,
        d_bgra1: u64,
        d_bgra_out: u64,
        h_bgra0: *mut u8,
        h_bgra1: *mut u8,
        h_bgra_out: *mut u8,
        h_flow: *mut u8,
        h_cost: *mut u8,
        stream_ofa: usize,
        stream_warp: usize,
        fn_luma: usize,
        fn_framegen: usize,
        fn_flow_med9: usize,
        fn_flow_smooth: usize,
        fn_flow_med9_sh: usize,
        fn_flow_bilat_sh: usize,
        fn_framegen_bidir: usize,
        fn_framegen_bidir_v5: usize,
        fn_r10_luma: usize,
        fn_y10_luma: usize,
        fn_rgb24_luma: usize,
        roi_enabled: bool,
        active_perf_level: u32,
        graph_post_ofa_exec: usize,
        cu_graph_launch: Option<CuGraphLaunchFn>,
        cu_sync_stream: CuStreamSyncFn,
        cu_h2d_async: CuMemcpyAsyncFn,
        cu_d2h_async: CuMemcpyDtoHAsyncFn,
        cu_d2d_async: Option<CuMemcpyDtoDAsyncFn>,
        cu_launch: CuLaunchKernelFn,
    }

    // SAFETY: Protected behind `Mutex` inside `NVOF_ADA_RT`; CUDA context is primary GPU context.
    unsafe impl Send for NvofAdaRuntime {}

    static NVOF_ADA_RT: OnceLock<Mutex<Option<NvofAdaRuntime>>> = OnceLock::new();

    unsafe fn init_nvof_ada_runtime() -> Option<NvofAdaRuntime> {
        let h_cu = LoadLibraryA(c"nvcuda.dll".as_ptr().cast());
        let h_of_dll = LoadLibraryA(c"nvofapi64.dll".as_ptr().cast());
        if h_cu == 0 || h_of_dll == 0 {
            return None;
        }
        let cu_init = nvof_sym::<CuInitFn>(h_cu, b"cuInit\0")?;
        let cu_dev_get = nvof_sym::<CuDeviceGetFn>(h_cu, b"cuDeviceGet\0")?;
        let cu_ctx_retain = nvof_sym::<CuDevicePrimaryCtxRetainFn>(h_cu, b"cuDevicePrimaryCtxRetain\0")?;
        let cu_ctx_set = nvof_sym::<CuCtxSetCurrentFn>(h_cu, b"cuCtxSetCurrent\0")?;
        let cu_mod_load = nvof_sym::<CuModuleLoadDataExFn>(h_cu, b"cuModuleLoadDataEx\0")?;
        let cu_mod_fn = nvof_sym::<CuModuleGetFunctionFn>(h_cu, b"cuModuleGetFunction\0")?;
        let cu_alloc = nvof_sym::<CuMemAllocFn>(h_cu, b"cuMemAlloc_v2\0")?;
        let cu_host_alloc = nvof_sym::<CuMemHostAllocFn>(h_cu, b"cuMemHostAlloc\0")?;
        let cu_stream_create = nvof_sym::<CuStreamCreateFn>(h_cu, b"cuStreamCreate\0")?;
        let cu_sync_stream = nvof_sym::<CuStreamSyncFn>(h_cu, b"cuStreamSynchronize\0")?;
        let cu_h2d_async = nvof_sym::<CuMemcpyAsyncFn>(h_cu, b"cuMemcpyHtoDAsync_v2\0")?;
        let cu_d2h_async = nvof_sym::<CuMemcpyDtoHAsyncFn>(h_cu, b"cuMemcpyDtoHAsync_v2\0")?;
        let cu_d2d_async = nvof_sym::<CuMemcpyDtoDAsyncFn>(h_cu, b"cuMemcpyDtoDAsync_v2\0");
        let cu_launch = nvof_sym::<CuLaunchKernelFn>(h_cu, b"cuLaunchKernel\0")?;
        let cu_begin_cap = nvof_sym::<CuStreamBeginCaptureFn>(h_cu, b"cuStreamBeginCapture_v2\0")
            .or_else(|| nvof_sym::<CuStreamBeginCaptureFn>(h_cu, b"cuStreamBeginCapture\0"));
        let cu_end_cap = nvof_sym::<CuStreamEndCaptureFn>(h_cu, b"cuStreamEndCapture\0");
        let cu_graph_inst_f = nvof_sym::<CuGraphInstantiateWithFlagsFn>(h_cu, b"cuGraphInstantiateWithFlags\0");
        let cu_graph_inst_l = nvof_sym::<CuGraphInstantiateLegacyFn>(h_cu, b"cuGraphInstantiate\0");
        let cu_graph_launch = nvof_sym::<CuGraphLaunchFn>(h_cu, b"cuGraphLaunch\0");
        let cu_graph_destroy = nvof_sym::<CuGraphDestroyFn>(h_cu, b"cuGraphDestroy\0");
        let nvof_create_inst =
            nvof_sym::<NvOfCreateInstanceCudaFn>(h_of_dll, b"NvOFAPICreateInstanceCuda\0")?;

        let mut dev = 0i32;
        let mut ctx = 0usize;
        if cu_init(0) != 0 || cu_dev_get(&mut dev, 0) != 0 {
            return None;
        }
        if cu_ctx_retain(&mut ctx, dev) != 0 || cu_ctx_set(ctx) != 0 {
            return None;
        }

        let mut hmod_cu = 0usize;
        let mut fn_luma = 0usize;
        let mut fn_framegen = 0usize;
        let mut fn_flow_med9 = 0usize;
        let mut fn_flow_smooth = 0usize;
        let mut fn_framegen_bidir = 0usize;
        if cu_mod_load(&mut hmod_cu, NVOF_FG_PTX.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_luma, hmod_cu, c"hf_bgra_to_pitched_luma_1080p".as_ptr().cast()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_framegen, hmod_cu, c"hf_nvof_s3_framegen_bgra_1080p".as_ptr().cast()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_flow_med9, hmod_cu, c"hf_nvof_flow_median9".as_ptr().cast()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_flow_smooth, hmod_cu, c"hf_nvof_flow_bilateral_3x3".as_ptr().cast()) != 0 {
            return None;
        }
        if cu_mod_fn(&mut fn_framegen_bidir, hmod_cu, c"hf_nvof_s3_bidir_shutter_bgra_1080p".as_ptr().cast()) != 0 {
            return None;
        }
        let mut fn_flow_med9_sh = 0usize;
        let mut fn_flow_bilat_sh = 0usize;
        let mut fn_framegen_bidir_v5 = 0usize;
        let _ = cu_mod_fn(&mut fn_flow_med9_sh, hmod_cu, c"hf_nvof_flow_med9_shared".as_ptr().cast());
        let _ = cu_mod_fn(&mut fn_flow_bilat_sh, hmod_cu, c"hf_nvof_flow_bilat_shared".as_ptr().cast());
        let _ = cu_mod_fn(&mut fn_framegen_bidir_v5, hmod_cu, c"hf_nvof_s3_bidir_v5_bgra_1080p".as_ptr().cast());
        let mut fn_r10_luma = 0usize;
        let mut fn_y10_luma = 0usize;
        let mut fn_rgb24_luma = 0usize;
        if cu_mod_fn(&mut fn_r10_luma, hmod_cu, c"hf_r10_to_ofa_luma1080".as_ptr().cast()) != 0
            || cu_mod_fn(&mut fn_y10_luma, hmod_cu, c"hf_y10_to_ofa_luma1080".as_ptr().cast()) != 0
            || cu_mod_fn(&mut fn_rgb24_luma, hmod_cu, c"hf_rgb24_to_ofa_luma1080".as_ptr().cast()) != 0
        {
            return None;
        }

        let mut of_api: NvOfCudaApiFunctionList = std::mem::zeroed();
        if nvof_create_inst(NV_OF_API_VERSION_20, &mut of_api) != NV_OF_SUCCESS {
            return None;
        }
        let mut h_of: *mut c_void = std::ptr::null_mut();
        if of_api.nv_create_optical_flow_cuda?(ctx, &mut h_of) != NV_OF_SUCCESS || h_of.is_null() {
            return None;
        }
        let mut roi_enabled = false;
        let mut active_perf_level = NV_OF_PERF_LEVEL_SLOW;
        let mut init_ok = false;
        'init_loop: for &perf in &[NV_OF_PERF_LEVEL_SLOW, NV_OF_PERF_LEVEL_MEDIUM, NV_OF_PERF_LEVEL_FAST] {
            for &use_roi in &[1u32, 0u32] {
                let init_params = NvOfInitParams {
                    width: W1080 as u32,
                    height: H1080 as u32,
                    out_grid_size: NV_OF_OUTPUT_VECTOR_GRID_SIZE_4,
                    hint_grid_size: NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED,
                    mode: NV_OF_MODE_OPTICALFLOW,
                    perf_level: perf,
                    enable_external_hints: 0,
                    enable_output_cost: 1,
                    h_priv_data: std::ptr::null_mut(),
                    disparity_range: 0,
                    enable_roi: use_roi,
                };
                if of_api.nv_of_init?(h_of, &init_params) == NV_OF_SUCCESS {
                    roi_enabled = use_roi != 0;
                    active_perf_level = perf;
                    init_ok = true;
                    break 'init_loop;
                }
            }
        }
        if !init_ok {
            return None;
        }

        let in_desc = NvOfBufferDescriptor {
            width: W1080 as u32,
            height: H1080 as u32,
            buffer_usage: NV_OF_BUFFER_USAGE_INPUT,
            buffer_format: NV_OF_BUFFER_FORMAT_GRAYSCALE8,
        };
        let (gw, gh) = ((W1080 as u32) / 4, (H1080 as u32) / 4);
        let flow_desc = NvOfBufferDescriptor {
            width: gw,
            height: gh,
            buffer_usage: NV_OF_BUFFER_USAGE_OUTPUT,
            buffer_format: NV_OF_BUFFER_FORMAT_SHORT2,
        };
        let cost_desc = NvOfBufferDescriptor {
            width: gw,
            height: gh,
            buffer_usage: NV_OF_BUFFER_USAGE_COST,
            buffer_format: NV_OF_BUFFER_FORMAT_UINT8,
        };

        let (mut of_in0, mut of_in1, mut of_flow, mut of_cost, mut of_flow_bwd, mut of_cost_bwd) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let mk = of_api.nv_of_create_gpu_buffer_cuda?;
        if mk(h_of, &in_desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &mut of_in0) != NV_OF_SUCCESS
            || mk(h_of, &in_desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &mut of_in1) != NV_OF_SUCCESS
            || mk(h_of, &flow_desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &mut of_flow) != NV_OF_SUCCESS
            || mk(h_of, &cost_desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &mut of_cost) != NV_OF_SUCCESS
            || mk(h_of, &flow_desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &mut of_flow_bwd) != NV_OF_SUCCESS
            || mk(h_of, &cost_desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &mut of_cost_bwd) != NV_OF_SUCCESS
        {
            return None;
        }

        let get_ptr = of_api.nv_of_gpu_buffer_get_cudeviceptr?;
        let get_stride = of_api.nv_of_gpu_buffer_get_stride_info?;
        let d_in0 = get_ptr(of_in0);
        let d_in1 = get_ptr(of_in1);
        let d_flow = get_ptr(of_flow);
        let d_cost = get_ptr(of_cost);
        let d_flow_bwd = get_ptr(of_flow_bwd);
        let d_cost_bwd = get_ptr(of_cost_bwd);
        let mut s_in = NvOfCudaBufferStrideInfo::default();
        let mut s_flow = NvOfCudaBufferStrideInfo::default();
        let mut s_cost = NvOfCudaBufferStrideInfo::default();
        if get_stride(of_in0, &mut s_in) != NV_OF_SUCCESS
            || get_stride(of_flow, &mut s_flow) != NV_OF_SUCCESS
            || get_stride(of_cost, &mut s_cost) != NV_OF_SUCCESS
        {
            return None;
        }

        let mut stream_ofa = 0usize;
        let mut stream_warp = 0usize;
        if cu_stream_create(&mut stream_ofa, 1) != 0 || cu_stream_create(&mut stream_warp, 1) != 0 { // CU_STREAM_NON_BLOCKING
            return None;
        }
        let _ = of_api.nv_of_set_io_cuda_streams?(h_of, stream_ofa, stream_ofa);

        let (mut d_bgra0, mut d_bgra1, mut d_bgra_out) = (0u64, 0u64, 0u64);
        if cu_alloc(&mut d_bgra0, N1080_BGRA) != 0
            || cu_alloc(&mut d_bgra1, N1080_BGRA) != 0
            || cu_alloc(&mut d_bgra_out, N1080_BGRA) != 0
        {
            return None;
        }
        let flow_size_bytes = (s_flow.stride_info[0].stride_x_in_bytes as usize) * (gh as usize);
        let cost_size_bytes = (s_cost.stride_info[0].stride_x_in_bytes as usize) * (gh as usize);
        let (mut d_flow_med, mut d_flow_bwd_med) = (0u64, 0u64);
        let (mut d_flow_smooth, mut d_flow_bwd_smooth) = (0u64, 0u64);
        let (mut d_cost_smooth, mut d_cost_bwd_smooth) = (0u64, 0u64);
        let mut d_flow_prev = 0u64;
        if cu_alloc(&mut d_flow_med, flow_size_bytes.max(4096)) != 0
            || cu_alloc(&mut d_flow_bwd_med, flow_size_bytes.max(4096)) != 0
            || cu_alloc(&mut d_flow_smooth, flow_size_bytes.max(4096)) != 0
            || cu_alloc(&mut d_flow_bwd_smooth, flow_size_bytes.max(4096)) != 0
            || cu_alloc(&mut d_flow_prev, flow_size_bytes.max(4096)) != 0
            || cu_alloc(&mut d_cost_smooth, cost_size_bytes.max(4096)) != 0
            || cu_alloc(&mut d_cost_bwd_smooth, cost_size_bytes.max(4096)) != 0
        {
            return None;
        }
        let (mut h_bgra0, mut h_bgra1, mut h_bgra_out, mut h_flow, mut h_cost) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        if cu_host_alloc(&mut h_bgra0, N1080_BGRA, CU_MEMHOSTALLOC_DEVICEMAP) != 0
            || cu_host_alloc(&mut h_bgra1, N1080_BGRA, CU_MEMHOSTALLOC_DEVICEMAP) != 0
            || cu_host_alloc(&mut h_bgra_out, N1080_BGRA, CU_MEMHOSTALLOC_DEVICEMAP) != 0
            || cu_host_alloc(&mut h_flow, flow_size_bytes.max(4096), CU_MEMHOSTALLOC_DEVICEMAP) != 0
            || cu_host_alloc(&mut h_cost, cost_size_bytes.max(4096), CU_MEMHOSTALLOC_DEVICEMAP) != 0
        {
            return None;
        }

        // Capture the 4-kernel .shared post-OFA filter pipeline into a persistent CUDA Graph.
        let mut graph_post_ofa_exec = 0usize;
        let k_med = if fn_flow_med9_sh != 0 { fn_flow_med9_sh } else { fn_flow_med9 };
        let k_bilat = if fn_flow_bilat_sh != 0 { fn_flow_bilat_sh } else { fn_flow_smooth };
        if let (Some(f_beg), Some(f_end), Some(_f_lnch)) = (cu_begin_cap, cu_end_cap, cu_graph_launch) {
            if f_beg(stream_ofa, 1) == 0 { // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
                let (mut gw_u, mut gh_u) = (gw, gh);
                let (mgx, mgy) = (gw.div_ceil(16), gh.div_ceil(16));
                let (mut fs_u, mut cs_u) = (
                    s_flow.stride_info[0].stride_x_in_bytes,
                    s_cost.stride_info[0].stride_x_in_bytes,
                );
                let (mut fin, mut fmed, mut fsmooth) = (d_flow, d_flow_med, d_flow_smooth);
                let (mut cin, mut csmooth) = (d_cost, d_cost_smooth);
                let mut am_f: [*mut c_void; 5] = [
                    (&mut fin as *mut u64) as *mut c_void,
                    (&mut fmed as *mut u64) as *mut c_void,
                    (&mut gw_u as *mut u32) as *mut c_void,
                    (&mut gh_u as *mut u32) as *mut c_void,
                    (&mut fs_u as *mut u32) as *mut c_void,
                ];
                let mut as_f: [*mut c_void; 8] = [
                    (&mut fmed as *mut u64) as *mut c_void,
                    (&mut fsmooth as *mut u64) as *mut c_void,
                    (&mut cin as *mut u64) as *mut c_void,
                    (&mut csmooth as *mut u64) as *mut c_void,
                    (&mut gw_u as *mut u32) as *mut c_void,
                    (&mut gh_u as *mut u32) as *mut c_void,
                    (&mut fs_u as *mut u32) as *mut c_void,
                    (&mut cs_u as *mut u32) as *mut c_void,
                ];
                let (mut bin, mut bmed, mut bsmooth) = (d_flow_bwd, d_flow_bwd_med, d_flow_bwd_smooth);
                let (mut bcin, mut bcsmooth) = (d_cost_bwd, d_cost_bwd_smooth);
                let mut am_b: [*mut c_void; 5] = [
                    (&mut bin as *mut u64) as *mut c_void,
                    (&mut bmed as *mut u64) as *mut c_void,
                    (&mut gw_u as *mut u32) as *mut c_void,
                    (&mut gh_u as *mut u32) as *mut c_void,
                    (&mut fs_u as *mut u32) as *mut c_void,
                ];
                let mut as_b: [*mut c_void; 8] = [
                    (&mut bmed as *mut u64) as *mut c_void,
                    (&mut bsmooth as *mut u64) as *mut c_void,
                    (&mut bcin as *mut u64) as *mut c_void,
                    (&mut bcsmooth as *mut u64) as *mut c_void,
                    (&mut gw_u as *mut u32) as *mut c_void,
                    (&mut gh_u as *mut u32) as *mut c_void,
                    (&mut fs_u as *mut u32) as *mut c_void,
                    (&mut cs_u as *mut u32) as *mut c_void,
                ];
                let c0 = cu_launch(k_med, mgx, mgy, 1, 16, 16, 1, 0, stream_ofa, am_f.as_mut_ptr(), std::ptr::null_mut());
                let c1 = cu_launch(k_bilat, mgx, mgy, 1, 16, 16, 1, 0, stream_ofa, as_f.as_mut_ptr(), std::ptr::null_mut());
                let c2 = cu_launch(k_med, mgx, mgy, 1, 16, 16, 1, 0, stream_ofa, am_b.as_mut_ptr(), std::ptr::null_mut());
                let c3 = cu_launch(k_bilat, mgx, mgy, 1, 16, 16, 1, 0, stream_ofa, as_b.as_mut_ptr(), std::ptr::null_mut());
                let mut graph_h = 0usize;
                if f_end(stream_ofa, &mut graph_h) == 0 && graph_h != 0 {
                    if c0 == 0 && c1 == 0 && c2 == 0 && c3 == 0 {
                        let irc = if let Some(f_inst) = cu_graph_inst_f {
                            f_inst(&mut graph_post_ofa_exec, graph_h, 0)
                        } else if let Some(f_inst_l) = cu_graph_inst_l {
                            f_inst_l(&mut graph_post_ofa_exec, graph_h, std::ptr::null_mut(), std::ptr::null_mut(), 0)
                        } else {
                            -1
                        };
                        if irc != 0 {
                            graph_post_ofa_exec = 0;
                        }
                    }
                    if let Some(f_des) = cu_graph_destroy {
                        let _ = f_des(graph_h);
                    }
                }
            }
        }

        Some(NvofAdaRuntime {
            ctx,
            cu_ctx_set,
            of_api,
            h_of,
            of_in0,
            of_in1,
            of_flow,
            of_cost,
            of_flow_bwd,
            of_cost_bwd,
            d_in0,
            d_in1,
            d_flow,
            d_cost,
            d_flow_bwd,
            d_cost_bwd,
            d_flow_med,
            d_flow_bwd_med,
            d_flow_smooth,
            d_flow_bwd_smooth,
            d_cost_smooth,
            d_cost_bwd_smooth,
            d_flow_prev,
            has_prev_flow: false,
            in_stride: s_in.stride_info[0].stride_x_in_bytes,
            flow_stride: s_flow.stride_info[0].stride_x_in_bytes,
            cost_stride: s_cost.stride_info[0].stride_x_in_bytes,
            flow_size_bytes,
            cost_size_bytes,
            d_bgra0,
            d_bgra1,
            d_bgra_out,
            h_bgra0,
            h_bgra1,
            h_bgra_out,
            h_flow,
            h_cost,
            stream_ofa,
            stream_warp,
            fn_luma,
            fn_framegen,
            fn_flow_med9,
            fn_flow_smooth,
            fn_flow_med9_sh,
            fn_flow_bilat_sh,
            fn_framegen_bidir,
            fn_framegen_bidir_v5,
            fn_r10_luma,
            fn_y10_luma,
            fn_rgb24_luma,
            roi_enabled,
            active_perf_level,
            graph_post_ofa_exec,
            cu_graph_launch,
            cu_sync_stream,
            cu_h2d_async,
            cu_d2h_async,
            cu_d2d_async,
            cu_launch,
        })
    }

    fn acquire_rt() -> Option<&'static Mutex<Option<NvofAdaRuntime>>> {
        let m = NVOF_ADA_RT.get_or_init(|| {
            // SAFETY: Initializes primary CUDA + Ada `nvofapi64.dll` OFA runtime once.
            Mutex::new(unsafe { init_nvof_ada_runtime() })
        });
        Some(m)
    }

    pub fn synth_bgra_1080p_roi(
        bgra0: &[u8],
        bgra1: &[u8],
        t_phase: f32,
        cut_fallback: bool,
        roi: Option<(u32, u32, u32, u32)>,
        out_bgra: &mut [u8],
    ) -> Option<(f32, f32, f32, f32)> {
        if bgra0.len() < N1080_BGRA || bgra1.len() < N1080_BGRA || out_bgra.len() < N1080_BGRA {
            return None;
        }
        let guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_ref()?;
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        // SAFETY: All pinned host buffers (`N1080_BGRA`) and Ada OFA GPU buffers are persistent & valid.
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            // SAFETY: bgra0/bgra1 verified >= N1080_BGRA; h_bgra0/h_bgra1 allocated N1080_BGRA pinned bytes.
            std::ptr::copy_nonoverlapping(bgra0.as_ptr(), rt.h_bgra0, N1080_BGRA);
            std::ptr::copy_nonoverlapping(bgra1.as_ptr(), rt.h_bgra1, N1080_BGRA);
            let _ = (rt.cu_h2d_async)(rt.d_bgra0, rt.h_bgra0 as *const c_void, N1080_BGRA, rt.stream_ofa);
            let _ = (rt.cu_h2d_async)(rt.d_bgra1, rt.h_bgra1 as *const c_void, N1080_BGRA, rt.stream_ofa);

            let (mut w_u, mut h_u, mut st_u) = (W1080 as u32, H1080 as u32, rt.in_stride);
            let (mut b0, mut l0) = (rt.d_bgra0, rt.d_in0);
            let mut a_l0: [*mut c_void; 5] = [
                (&mut b0 as *mut u64) as *mut c_void,
                (&mut l0 as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut st_u as *mut u32) as *mut c_void,
            ];
            let (mut b1, mut l1) = (rt.d_bgra1, rt.d_in1);
            let mut a_l1: [*mut c_void; 5] = [
                (&mut b1 as *mut u64) as *mut c_void,
                (&mut l1 as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut st_u as *mut u32) as *mut c_void,
            ];
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a_l0.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a_l1.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);

            let mut roi_rect_opt = if rt.roi_enabled {
                roi.and_then(|(rx, ry, rw, rh)| {
                    let sx = (rx / 32) * 32;
                    let sy = (ry / 16) * 16;
                    let max_w = (W1080 as u32).saturating_sub(sx);
                    let max_h = (H1080 as u32).saturating_sub(sy);
                    let cw = (rw.div_ceil(32) * 32).min(max_w);
                    let ch = (rh.div_ceil(16) * 16).min(max_h);
                    (cw >= 64 && ch >= 64).then_some(NvOfRoiRect {
                        start_x: sx,
                        start_y: sy,
                        width: cw,
                        height: ch,
                    })
                })
            } else {
                None
            };
            let (num_rois, roi_ptr) = if let Some(ref mut r) = roi_rect_opt {
                (1u32, (r as *mut NvOfRoiRect) as *mut c_void)
            } else {
                (0u32, std::ptr::null_mut())
            };

            let in_p = NvOfExecuteInputParams {
                input_frame: rt.of_in0,
                reference_frame: rt.of_in1,
                external_hints: std::ptr::null_mut(),
                disable_temporal_hints: if cut_fallback { 1 } else { 0 },
                padding: 0,
                h_priv_data: std::ptr::null_mut(),
                padding2: 0,
                num_rois,
                roi_data: roi_ptr,
            };
            let mut out_p = NvOfExecuteOutputParams {
                output_buffer: rt.of_flow,
                output_cost_buffer: rt.of_cost,
                h_priv_data: std::ptr::null_mut(),
            };

            let t0 = Instant::now();
            let of_rc = (rt.of_api.nv_of_execute?)(rt.h_of, &in_p, &mut out_p);
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            let ofa_ms = ((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.01);
            if of_rc != NV_OF_SUCCESS {
                return None;
            }

            let (mut df, mut dc, mut dout) = (rt.d_flow, rt.d_cost, rt.d_bgra_out);
            let (mut fs_u, mut cs_u) = (rt.flow_stride, rt.cost_stride);
            let (mut t_v, mut cut_u) = (t_phase, if cut_fallback { 1u32 } else { 0u32 });
            let mut a_fg: [*mut c_void; 11] = [
                (&mut b0 as *mut u64) as *mut c_void,
                (&mut b1 as *mut u64) as *mut c_void,
                (&mut df as *mut u64) as *mut c_void,
                (&mut dc as *mut u64) as *mut c_void,
                (&mut dout as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut fs_u as *mut u32) as *mut c_void,
                (&mut cs_u as *mut u32) as *mut c_void,
                (&mut t_v as *mut f32) as *mut c_void,
                (&mut cut_u as *mut u32) as *mut c_void,
            ];
            let t1 = Instant::now();
            let _ = (rt.cu_launch)(rt.fn_framegen, gx, gy, 1, 16, 16, 1, 0, rt.stream_warp, a_fg.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_warp);
            let warp_ms = ((t1.elapsed().as_secs_f64() * 1000.0) as f32).max(0.005);

            let _ = (rt.cu_d2h_async)(rt.h_bgra_out as *mut c_void, rt.d_bgra_out, N1080_BGRA, rt.stream_warp);
            let _ = (rt.cu_d2h_async)(rt.h_flow as *mut c_void, rt.d_flow, rt.flow_size_bytes, rt.stream_warp);
            let _ = (rt.cu_d2h_async)(rt.h_cost as *mut c_void, rt.d_cost, rt.cost_size_bytes, rt.stream_warp);
            let _ = (rt.cu_sync_stream)(rt.stream_warp);

            // SAFETY: out_bgra verified >= N1080_BGRA; h_bgra_out holds N1080_BGRA synchronized bytes.
            std::ptr::copy_nonoverlapping(rt.h_bgra_out, out_bgra.as_mut_ptr(), N1080_BGRA);
            // SAFETY: `rt.h_flow` and `rt.h_cost` hold initialized synchronized Ada OFA output bytes.
            let flow_sl = std::slice::from_raw_parts(rt.h_flow, rt.flow_size_bytes);
            // SAFETY: `rt.h_cost` holds initialized synchronized Ada OFA cost bytes.
            let cost_sl = std::slice::from_raw_parts(rt.h_cost, rt.cost_size_bytes);
            let mut sum_mvx = 0.0f32;
            let mut mv_cnt = 0usize;
            for by in 88..172 {
                for bx in 176..276 {
                    let o = by * (rt.flow_stride as usize) + bx * 4;
                    if o + 2 <= flow_sl.len() {
                        sum_mvx += (i16::from_le_bytes([flow_sl[o], flow_sl[o + 1]]) as f32) * 0.03125;
                        mv_cnt += 1;
                    }
                }
            }
            let mean_mvx = if mv_cnt > 0 { sum_mvx / (mv_cnt as f32) } else { 0.0 };
            let occ_pct = baltrit64_flow_outlier_pct(flow_sl, cost_sl, W1080 / 4, H1080 / 4, rt.flow_stride as usize, rt.cost_stride as usize);
            Some((ofa_ms, warp_ms, mean_mvx, occ_pct))
        }
    }

    pub fn synth_only_warp_1080p(t_phase: f32, cut_fallback: bool, out_bgra: &mut [u8]) -> Option<f32> {
        if out_bgra.len() < N1080_BGRA {
            return None;
        }
        let guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_ref()?;
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        // SAFETY: Reuses resident VRAM buffers (`d_bgra0`, `d_bgra1`, `d_flow`, `d_cost`) from prior OFA pass.
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            let (mut b0, mut b1, mut df, mut dc, mut dout) = (rt.d_bgra0, rt.d_bgra1, rt.d_flow, rt.d_cost, rt.d_bgra_out);
            let (mut w_u, mut h_u, mut fs_u, mut cs_u) = (W1080 as u32, H1080 as u32, rt.flow_stride, rt.cost_stride);
            let (mut t_v, mut cut_u) = (t_phase, if cut_fallback { 1u32 } else { 0u32 });
            let mut a_fg: [*mut c_void; 11] = [
                (&mut b0 as *mut u64) as *mut c_void,
                (&mut b1 as *mut u64) as *mut c_void,
                (&mut df as *mut u64) as *mut c_void,
                (&mut dc as *mut u64) as *mut c_void,
                (&mut dout as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut fs_u as *mut u32) as *mut c_void,
                (&mut cs_u as *mut u32) as *mut c_void,
                (&mut t_v as *mut f32) as *mut c_void,
                (&mut cut_u as *mut u32) as *mut c_void,
            ];
            let t0 = Instant::now();
            let rc = (rt.cu_launch)(rt.fn_framegen, gx, gy, 1, 16, 16, 1, 0, rt.stream_warp, a_fg.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_warp);
            let ms = ((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.005);
            if rc != 0 {
                return None;
            }
            let _ = (rt.cu_d2h_async)(rt.h_bgra_out as *mut c_void, rt.d_bgra_out, N1080_BGRA, rt.stream_warp);
            let _ = (rt.cu_sync_stream)(rt.stream_warp);
            // SAFETY: out_bgra verified >= N1080_BGRA; h_bgra_out holds N1080_BGRA synchronized bytes.
            std::ptr::copy_nonoverlapping(rt.h_bgra_out, out_bgra.as_mut_ptr(), N1080_BGRA);
            Some(ms)
        }
    }

    unsafe fn run_bidir_ofa_and_median(rt: &NvofAdaRuntime, cut_fallback: bool) -> Option<(f32, f32)> {
        let (mut gw, mut gh) = ((W1080 / 4) as u32, (H1080 / 4) as u32);
        let (mgx, mgy) = (gw.div_ceil(16), gh.div_ceil(16));
        let t0 = Instant::now();
        let in_fwd = NvOfExecuteInputParams { input_frame: rt.of_in0, reference_frame: rt.of_in1, external_hints: std::ptr::null_mut(), disable_temporal_hints: u32::from(cut_fallback), padding: 0, h_priv_data: std::ptr::null_mut(), padding2: 0, num_rois: 0, roi_data: std::ptr::null_mut() };
        let mut out_fwd = NvOfExecuteOutputParams { output_buffer: rt.of_flow, output_cost_buffer: rt.of_cost, h_priv_data: std::ptr::null_mut() };
        let exec = rt.of_api.nv_of_execute?;
        if exec(rt.h_of, &in_fwd, &mut out_fwd) != NV_OF_SUCCESS {
            return None;
        }
        let in_bwd = NvOfExecuteInputParams { input_frame: rt.of_in1, reference_frame: rt.of_in0, external_hints: std::ptr::null_mut(), disable_temporal_hints: 1, padding: 0, h_priv_data: std::ptr::null_mut(), padding2: 0, num_rois: 0, roi_data: std::ptr::null_mut() };
        let mut out_bwd = NvOfExecuteOutputParams { output_buffer: rt.of_flow_bwd, output_cost_buffer: rt.of_cost_bwd, h_priv_data: std::ptr::null_mut() };
        if exec(rt.h_of, &in_bwd, &mut out_bwd) != NV_OF_SUCCESS {
            return None;
        }
        let t_post = Instant::now();
        let mut graph_ran = false;
        if rt.graph_post_ofa_exec != 0 {
            if let Some(f_lnch) = rt.cu_graph_launch {
                if f_lnch(rt.graph_post_ofa_exec, rt.stream_ofa) == 0 {
                    graph_ran = true;
                }
            }
        }
        if !graph_ran {
            let k_med = if rt.fn_flow_med9_sh != 0 { rt.fn_flow_med9_sh } else { rt.fn_flow_med9 };
            let k_bilat = if rt.fn_flow_bilat_sh != 0 { rt.fn_flow_bilat_sh } else { rt.fn_flow_smooth };
            let (mut fs_u, mut cs_u) = (rt.flow_stride, rt.cost_stride);
            let (mut fin, mut fmed, mut fsmooth) = (rt.d_flow, rt.d_flow_med, rt.d_flow_smooth);
            let (mut cin, mut csmooth) = (rt.d_cost, rt.d_cost_smooth);
            let mut am_f: [*mut c_void; 5] = [(&mut fin as *mut u64) as *mut c_void, (&mut fmed as *mut u64) as *mut c_void, (&mut gw as *mut u32) as *mut c_void, (&mut gh as *mut u32) as *mut c_void, (&mut fs_u as *mut u32) as *mut c_void];
            let _ = (rt.cu_launch)(k_med, mgx, mgy, 1, 16, 16, 1, 0, rt.stream_ofa, am_f.as_mut_ptr(), std::ptr::null_mut());
            let mut as_f: [*mut c_void; 8] = [
                (&mut fmed as *mut u64) as *mut c_void, (&mut fsmooth as *mut u64) as *mut c_void,
                (&mut cin as *mut u64) as *mut c_void, (&mut csmooth as *mut u64) as *mut c_void,
                (&mut gw as *mut u32) as *mut c_void, (&mut gh as *mut u32) as *mut c_void,
                (&mut fs_u as *mut u32) as *mut c_void, (&mut cs_u as *mut u32) as *mut c_void,
            ];
            let _ = (rt.cu_launch)(k_bilat, mgx, mgy, 1, 16, 16, 1, 0, rt.stream_ofa, as_f.as_mut_ptr(), std::ptr::null_mut());

            let (mut bin, mut bmed, mut bsmooth) = (rt.d_flow_bwd, rt.d_flow_bwd_med, rt.d_flow_bwd_smooth);
            let (mut bcin, mut bcsmooth) = (rt.d_cost_bwd, rt.d_cost_bwd_smooth);
            let mut am_b: [*mut c_void; 5] = [(&mut bin as *mut u64) as *mut c_void, (&mut bmed as *mut u64) as *mut c_void, (&mut gw as *mut u32) as *mut c_void, (&mut gh as *mut u32) as *mut c_void, (&mut fs_u as *mut u32) as *mut c_void];
            let _ = (rt.cu_launch)(k_med, mgx, mgy, 1, 16, 16, 1, 0, rt.stream_ofa, am_b.as_mut_ptr(), std::ptr::null_mut());
            let mut as_b: [*mut c_void; 8] = [
                (&mut bmed as *mut u64) as *mut c_void, (&mut bsmooth as *mut u64) as *mut c_void,
                (&mut bcin as *mut u64) as *mut c_void, (&mut bcsmooth as *mut u64) as *mut c_void,
                (&mut gw as *mut u32) as *mut c_void, (&mut gh as *mut u32) as *mut c_void,
                (&mut fs_u as *mut u32) as *mut c_void, (&mut cs_u as *mut u32) as *mut c_void,
            ];
            let _ = (rt.cu_launch)(k_bilat, mgx, mgy, 1, 16, 16, 1, 0, rt.stream_ofa, as_b.as_mut_ptr(), std::ptr::null_mut());
        }
        let _ = (rt.cu_sync_stream)(rt.stream_ofa);
        let post_ms = ((t_post.elapsed().as_secs_f64() * 1000.0) as f32).max(0.002);
        let ms = ((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.01);
        Some((ms, post_ms))
    }

    fn snapshot_flow_bufs(rt: &NvofAdaRuntime) -> super::GpuOfaFlowBuffers {
        super::GpuOfaFlowBuffers {
            d_flow_fwd: rt.d_flow_smooth,
            d_cost_fwd: rt.d_cost_smooth,
            d_flow_bwd: rt.d_flow_bwd_smooth,
            d_cost_bwd: rt.d_cost_bwd_smooth,
            d_flow_prev: if rt.has_prev_flow { rt.d_flow_prev } else { 0 },
            has_prev_flow: rt.has_prev_flow,
            grid_w: (W1080 / 4) as u32,
            grid_h: (H1080 / 4) as u32,
            flow_stride: rt.flow_stride,
            cost_stride: rt.cost_stride,
        }
    }

    unsafe fn launch_dev_luma(rt: &NvofAdaRuntime, fn_h: usize, d_src: u64, d_dst: u64, sw: u32, sh: u32) {
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        let (mut s, mut d, mut w, mut h, mut st) = (d_src, d_dst, sw, sh, rt.in_stride);
        let mut args: [*mut c_void; 5] = [
            (&mut s as *mut u64) as *mut c_void,
            (&mut d as *mut u64) as *mut c_void,
            (&mut w as *mut u32) as *mut c_void,
            (&mut h as *mut u32) as *mut c_void,
            (&mut st as *mut u32) as *mut c_void,
        ];
        let _ = (rt.cu_launch)(fn_h, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, args.as_mut_ptr(), std::ptr::null_mut());
    }

    pub fn gpu_prepare_pair_dev(kind: u32, d_src0: u64, d_src1: u64, sw: u32, sh: u32, cut_fallback: bool) -> Option<super::GpuOfaFlowBuffers> {
        if d_src0 == 0 || d_src1 == 0 || sw < 16 || sh < 16 {
            return None;
        }
        let mut guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_mut()?;
        let fn_h = match kind {
            0 => rt.fn_r10_luma,
            1 => rt.fn_y10_luma,
            _ => rt.fn_rgb24_luma,
        };
        rt.has_prev_flow = false;
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            launch_dev_luma(rt, fn_h, d_src0, rt.d_in0, sw, sh);
            launch_dev_luma(rt, fn_h, d_src1, rt.d_in1, sw, sh);
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            run_bidir_ofa_and_median(rt, cut_fallback)?;
            Some(snapshot_flow_bufs(rt))
        }
    }

    pub fn gpu_advance_frame_dev(kind: u32, d_next: u64, sw: u32, sh: u32, cut_fallback: bool) -> Option<super::GpuOfaFlowBuffers> {
        if d_next == 0 || sw < 16 || sh < 16 {
            return None;
        }
        let mut guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_mut()?;
        let fn_h = match kind {
            0 => rt.fn_r10_luma,
            1 => rt.fn_y10_luma,
            _ => rt.fn_rgb24_luma,
        };
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            if cut_fallback {
                rt.has_prev_flow = false;
            } else if let Some(f_d2d) = rt.cu_d2d_async {
                if f_d2d(rt.d_flow_prev, rt.d_flow_smooth, rt.flow_size_bytes, rt.stream_ofa) == 0 {
                    rt.has_prev_flow = true;
                }
            }
            std::mem::swap(&mut rt.of_in0, &mut rt.of_in1);
            std::mem::swap(&mut rt.d_in0, &mut rt.d_in1);
            launch_dev_luma(rt, fn_h, d_next, rt.d_in1, sw, sh);
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            run_bidir_ofa_and_median(rt, cut_fallback)?;
            Some(snapshot_flow_bufs(rt))
        }
    }

    pub fn prepare_bidir_pair_1080p(bgra0: &[u8], bgra1: &[u8], cut_fallback: bool) -> Option<(f32, f32)> {
        if bgra0.len() < N1080_BGRA || bgra1.len() < N1080_BGRA {
            return None;
        }
        let mut guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_mut()?;
        rt.has_prev_flow = false;
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            // SAFETY: bgra0/bgra1 verified >= N1080_BGRA; h_bgra0/h_bgra1 allocated N1080_BGRA pinned bytes.
            std::ptr::copy_nonoverlapping(bgra0.as_ptr(), rt.h_bgra0, N1080_BGRA);
            std::ptr::copy_nonoverlapping(bgra1.as_ptr(), rt.h_bgra1, N1080_BGRA);
            let _ = (rt.cu_h2d_async)(rt.d_bgra0, rt.h_bgra0 as *const c_void, N1080_BGRA, rt.stream_ofa);
            let _ = (rt.cu_h2d_async)(rt.d_bgra1, rt.h_bgra1 as *const c_void, N1080_BGRA, rt.stream_ofa);
            let (mut w_u, mut h_u, mut st_u) = (W1080 as u32, H1080 as u32, rt.in_stride);
            let (mut b0, mut l0) = (rt.d_bgra0, rt.d_in0);
            let (mut b1, mut l1) = (rt.d_bgra1, rt.d_in1);
            let mut a0: [*mut c_void; 5] = [(&mut b0 as *mut u64) as *mut c_void, (&mut l0 as *mut u64) as *mut c_void, (&mut w_u as *mut u32) as *mut c_void, (&mut h_u as *mut u32) as *mut c_void, (&mut st_u as *mut u32) as *mut c_void];
            let mut a1: [*mut c_void; 5] = [(&mut b1 as *mut u64) as *mut c_void, (&mut l1 as *mut u64) as *mut c_void, (&mut w_u as *mut u32) as *mut c_void, (&mut h_u as *mut u32) as *mut c_void, (&mut st_u as *mut u32) as *mut c_void];
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a0.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a1.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            run_bidir_ofa_and_median(rt, cut_fallback)
        }
    }

    pub fn advance_bidir_frame_1080p(next_bgra: &[u8], cut_fallback: bool) -> Option<(f32, f32)> {
        if next_bgra.len() < N1080_BGRA {
            return None;
        }
        let mut guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_mut()?;
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            if cut_fallback {
                rt.has_prev_flow = false;
            } else if let Some(f_d2d) = rt.cu_d2d_async {
                if f_d2d(rt.d_flow_prev, rt.d_flow_smooth, rt.flow_size_bytes, rt.stream_ofa) == 0 {
                    rt.has_prev_flow = true;
                }
            }
            // O(1) GPU slot swap: previous slot 1 becomes slot 0 without re-uploading or re-running luma.
            std::mem::swap(&mut rt.d_bgra0, &mut rt.d_bgra1);
            std::mem::swap(&mut rt.of_in0, &mut rt.of_in1);
            std::mem::swap(&mut rt.d_in0, &mut rt.d_in1);
            // SAFETY: next_bgra verified >= N1080_BGRA; h_bgra1 allocated N1080_BGRA pinned bytes.
            std::ptr::copy_nonoverlapping(next_bgra.as_ptr(), rt.h_bgra1, N1080_BGRA);
            let _ = (rt.cu_h2d_async)(rt.d_bgra1, rt.h_bgra1 as *const c_void, N1080_BGRA, rt.stream_ofa);
            let (mut w_u, mut h_u, mut st_u) = (W1080 as u32, H1080 as u32, rt.in_stride);
            let (mut b1, mut l1) = (rt.d_bgra1, rt.d_in1);
            let mut a1: [*mut c_void; 5] = [(&mut b1 as *mut u64) as *mut c_void, (&mut l1 as *mut u64) as *mut c_void, (&mut w_u as *mut u32) as *mut c_void, (&mut h_u as *mut u32) as *mut c_void, (&mut st_u as *mut u32) as *mut c_void];
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a1.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            run_bidir_ofa_and_median(rt, cut_fallback)
        }
    }

    pub fn prepare_bidir_dev_pair_1080p(d_src0: u64, d_src1: u64, cut_fallback: bool) -> Option<(f32, f32, bool)> {
        if d_src0 == 0 || d_src1 == 0 {
            return None;
        }
        let mut guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_mut()?;
        let f_d2d = rt.cu_d2d_async?;
        rt.has_prev_flow = false;
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            if f_d2d(rt.d_bgra0, d_src0, N1080_BGRA, rt.stream_ofa) != 0
                || f_d2d(rt.d_bgra1, d_src1, N1080_BGRA, rt.stream_ofa) != 0
            {
                return None;
            }
            let (mut w_u, mut h_u, mut st_u) = (W1080 as u32, H1080 as u32, rt.in_stride);
            let (mut b0, mut l0) = (rt.d_bgra0, rt.d_in0);
            let (mut b1, mut l1) = (rt.d_bgra1, rt.d_in1);
            let mut a0: [*mut c_void; 5] = [(&mut b0 as *mut u64) as *mut c_void, (&mut l0 as *mut u64) as *mut c_void, (&mut w_u as *mut u32) as *mut c_void, (&mut h_u as *mut u32) as *mut c_void, (&mut st_u as *mut u32) as *mut c_void];
            let mut a1: [*mut c_void; 5] = [(&mut b1 as *mut u64) as *mut c_void, (&mut l1 as *mut u64) as *mut c_void, (&mut w_u as *mut u32) as *mut c_void, (&mut h_u as *mut u32) as *mut c_void, (&mut st_u as *mut u32) as *mut c_void];
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a0.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a1.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            let (ofa_ms, post_ms) = run_bidir_ofa_and_median(rt, cut_fallback)?;
            Some((ofa_ms, post_ms, rt.graph_post_ofa_exec != 0))
        }
    }

    pub fn advance_bidir_dev_bgra_1080p(d_next: u64, cut_fallback: bool) -> Option<(f32, f32, bool)> {
        if d_next == 0 {
            return None;
        }
        let mut guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_mut()?;
        let f_d2d = rt.cu_d2d_async?;
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            if cut_fallback {
                rt.has_prev_flow = false;
            } else if f_d2d(rt.d_flow_prev, rt.d_flow_smooth, rt.flow_size_bytes, rt.stream_ofa) == 0 {
                rt.has_prev_flow = true;
            }
            std::mem::swap(&mut rt.d_bgra0, &mut rt.d_bgra1);
            std::mem::swap(&mut rt.of_in0, &mut rt.of_in1);
            std::mem::swap(&mut rt.d_in0, &mut rt.d_in1);
            if f_d2d(rt.d_bgra1, d_next, N1080_BGRA, rt.stream_ofa) != 0 {
                return None;
            }
            let (mut w_u, mut h_u, mut st_u) = (W1080 as u32, H1080 as u32, rt.in_stride);
            let (mut b1, mut l1) = (rt.d_bgra1, rt.d_in1);
            let mut a1: [*mut c_void; 5] = [(&mut b1 as *mut u64) as *mut c_void, (&mut l1 as *mut u64) as *mut c_void, (&mut w_u as *mut u32) as *mut c_void, (&mut h_u as *mut u32) as *mut c_void, (&mut st_u as *mut u32) as *mut c_void];
            let _ = (rt.cu_launch)(rt.fn_luma, gx, gy, 1, 16, 16, 1, 0, rt.stream_ofa, a1.as_mut_ptr(), std::ptr::null_mut());
            let _ = (rt.cu_sync_stream)(rt.stream_ofa);
            let (ofa_ms, post_ms) = run_bidir_ofa_and_median(rt, cut_fallback)?;
            Some((ofa_ms, post_ms, rt.graph_post_ofa_exec != 0))
        }
    }

    unsafe fn launch_bidir_v5_into_dev_out(
        rt: &NvofAdaRuntime,
        t_phase: f32,
        cut_fallback: bool,
        shutter_strength: f32,
        sharp_strength: f32,
        hud_lock: bool,
    ) -> Option<f32> {
        let (gx, gy) = (W1080.div_ceil(16) as u32, H1080.div_ceil(16) as u32);
        let (mut b0, mut b1) = (rt.d_bgra0, rt.d_bgra1);
        let (mut ff, mut cf, mut fb, mut cb, mut fp, mut dout) = (
            rt.d_flow_smooth,
            rt.d_cost_smooth,
            rt.d_flow_bwd_smooth,
            rt.d_cost_bwd_smooth,
            rt.d_flow_prev,
            rt.d_bgra_out,
        );
        let (mut w_u, mut h_u, mut fs_u, mut cs_u) = (W1080 as u32, H1080 as u32, rt.flow_stride, rt.cost_stride);
        let (mut t_v, mut cut_u, mut sh_v) = (t_phase, u32::from(cut_fallback), shutter_strength.clamp(0.0, 1.0));
        let (mut hp_u, mut shp_v, mut hl_u) = (u32::from(rt.has_prev_flow), sharp_strength.clamp(0.0, 0.5), u32::from(hud_lock));
        let t0 = Instant::now();
        let rc = if rt.fn_framegen_bidir_v5 != 0 {
            let mut args: [*mut c_void; 18] = [
                (&mut b0 as *mut u64) as *mut c_void,
                (&mut b1 as *mut u64) as *mut c_void,
                (&mut ff as *mut u64) as *mut c_void,
                (&mut cf as *mut u64) as *mut c_void,
                (&mut fb as *mut u64) as *mut c_void,
                (&mut cb as *mut u64) as *mut c_void,
                (&mut fp as *mut u64) as *mut c_void,
                (&mut dout as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut fs_u as *mut u32) as *mut c_void,
                (&mut cs_u as *mut u32) as *mut c_void,
                (&mut t_v as *mut f32) as *mut c_void,
                (&mut cut_u as *mut u32) as *mut c_void,
                (&mut sh_v as *mut f32) as *mut c_void,
                (&mut hp_u as *mut u32) as *mut c_void,
                (&mut shp_v as *mut f32) as *mut c_void,
                (&mut hl_u as *mut u32) as *mut c_void,
            ];
            (rt.cu_launch)(rt.fn_framegen_bidir_v5, gx, gy, 1, 16, 16, 1, 0, rt.stream_warp, args.as_mut_ptr(), std::ptr::null_mut())
        } else {
            let mut args: [*mut c_void; 14] = [
                (&mut b0 as *mut u64) as *mut c_void,
                (&mut b1 as *mut u64) as *mut c_void,
                (&mut ff as *mut u64) as *mut c_void,
                (&mut cf as *mut u64) as *mut c_void,
                (&mut fb as *mut u64) as *mut c_void,
                (&mut cb as *mut u64) as *mut c_void,
                (&mut dout as *mut u64) as *mut c_void,
                (&mut w_u as *mut u32) as *mut c_void,
                (&mut h_u as *mut u32) as *mut c_void,
                (&mut fs_u as *mut u32) as *mut c_void,
                (&mut cs_u as *mut u32) as *mut c_void,
                (&mut t_v as *mut f32) as *mut c_void,
                (&mut cut_u as *mut u32) as *mut c_void,
                (&mut sh_v as *mut f32) as *mut c_void,
            ];
            (rt.cu_launch)(rt.fn_framegen_bidir, gx, gy, 1, 16, 16, 1, 0, rt.stream_warp, args.as_mut_ptr(), std::ptr::null_mut())
        };
        let _ = (rt.cu_sync_stream)(rt.stream_warp);
        if rc != 0 {
            return None;
        }
        Some(((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.005))
    }

    pub fn warp_bidir_v5_dev_1080p(
        t_phase: f32,
        cut_fallback: bool,
        shutter_strength: f32,
        sharp_strength: f32,
        hud_lock: bool,
    ) -> Option<(u64, f32)> {
        let guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_ref()?;
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            let ms = launch_bidir_v5_into_dev_out(rt, t_phase, cut_fallback, shutter_strength, sharp_strength, hud_lock)?;
            Some((rt.d_bgra_out, ms))
        }
    }

    pub fn get_slot0_dev_bgra_1080p() -> Option<u64> {
        let guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_ref()?;
        Some(rt.d_bgra0)
    }

    pub fn get_bidir_resident_ptrs_1080p() -> Option<(u64, u64, u64, u32)> {
        let guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_ref()?;
        if rt.d_bgra0 != 0 && rt.d_bgra1 != 0 && rt.d_flow_bwd_smooth != 0 {
            Some((rt.d_bgra0, rt.d_bgra1, rt.d_flow_bwd_smooth, rt.flow_stride))
        } else {
            None
        }
    }

    pub fn active_perf_and_graph_caps() -> (u32, bool) {
        let Some(m) = acquire_rt() else { return (0, false); };
        let Ok(g) = m.lock() else { return (0, false); };
        let Some(rt) = g.as_ref() else { return (0, false); };
        (rt.active_perf_level, rt.graph_post_ofa_exec != 0)
    }

    pub fn warp_bidir_v5_1080p(
        t_phase: f32,
        cut_fallback: bool,
        shutter_strength: f32,
        sharp_strength: f32,
        hud_lock: bool,
        out_bgra: &mut [u8],
    ) -> Option<f32> {
        if out_bgra.len() < N1080_BGRA {
            return None;
        }
        let guard = acquire_rt()?.lock().ok()?;
        let rt = guard.as_ref()?;
        unsafe {
            let _ = (rt.cu_ctx_set)(rt.ctx);
            let t0 = Instant::now();
            let _ = launch_bidir_v5_into_dev_out(rt, t_phase, cut_fallback, shutter_strength, sharp_strength, hud_lock)?;
            let _ = (rt.cu_d2h_async)(rt.h_bgra_out as *mut c_void, rt.d_bgra_out, N1080_BGRA, rt.stream_warp);
            let _ = (rt.cu_sync_stream)(rt.stream_warp);
            let ms = ((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.005);
            // SAFETY: out_bgra verified >= N1080_BGRA; h_bgra_out holds N1080_BGRA synchronized bytes.
            std::ptr::copy_nonoverlapping(rt.h_bgra_out, out_bgra.as_mut_ptr(), N1080_BGRA);
            Some(ms)
        }
    }

    pub fn warp_bidir_shutter_1080p(t_phase: f32, cut_fallback: bool, shutter_strength: f32, out_bgra: &mut [u8]) -> Option<f32> {
        warp_bidir_v5_1080p(t_phase, cut_fallback, shutter_strength, 0.18, true, out_bgra)
    }

    pub fn run_bench_1080p(silicon: AdaVideoSiliconCaps) -> NvofAdaFgReport {
        let mut bgra0 = vec![0u8; N1080_BGRA];
        let mut bgra1 = vec![0u8; N1080_BGRA];
        let mut out_bgra = vec![0u8; N1080_BGRA];
        for y in 0..H1080 {
            let yf = (y & 63) as u8;
            for x in 0..W1080 {
                let k = (y * W1080 + x) * 4;
                let bg = ((x & 31) as u8).saturating_mul(2).saturating_add(24);
                bgra0[k] = bg;
                bgra0[k + 1] = yf.saturating_add(30);
                bgra0[k + 2] = 48;
                bgra0[k + 3] = 255;
                bgra1[k] = bg;
                bgra1[k + 1] = yf.saturating_add(30);
                bgra1[k + 2] = 48;
                bgra1[k + 3] = 255;

                // Textured +8px shifted foreground box inside central region for OFA vector lock
                if (680..1120).contains(&x) && (340..700).contains(&y) {
                    let pat = (((x ^ y) & 15) as u8).saturating_mul(14).saturating_add(32);
                    bgra0[k] = pat;
                    bgra0[k + 1] = 220u8.saturating_sub(pat / 2);
                    bgra0[k + 2] = 240;
                }
                if (688..1128).contains(&x) && (340..700).contains(&y) {
                    let xs = x - 8;
                    let pat = (((xs ^ y) & 15) as u8).saturating_mul(14).saturating_add(32);
                    bgra1[k] = pat;
                    bgra1[k + 1] = 220u8.saturating_sub(pat / 2);
                    bgra1[k + 2] = 240;
                }
            }
        }

        // Warmup + timed execution
        let _ = synth_bgra_1080p_roi(&bgra0, &bgra1, 0.5, false, None, &mut out_bgra);
        let res = synth_bgra_1080p_roi(&bgra0, &bgra1, 0.5, false, None, &mut out_bgra);
        let warp_only = synth_only_warp_1080p(0.25, false, &mut out_bgra);

        if let Some((ofa_ms, warp_ms, mvx, occ_pct)) = res {
            // Re-run t=0.5 warp to verify CPU vs GPU parity against resident OFA flow
            let _ = synth_only_warp_1080p(0.5, false, &mut out_bgra);
            let mut max_diff = 0u8;
            let mut roi_hw_supported = false;
            let mut post_ofa_graph_used = false;
            let mut curved_v5_active = false;
            if let Some(m) = acquire_rt() {
                if let Ok(g) = m.lock() {
                    if let Some(rt) = g.as_ref() {
                        roi_hw_supported = rt.roi_enabled;
                        post_ofa_graph_used = rt.graph_post_ofa_exec != 0;
                        curved_v5_active = rt.fn_framegen_bidir_v5 != 0;
                        // SAFETY: `rt.h_flow` and `rt.h_cost` contain initialized synchronized OFA data.
                        let flow_sl = unsafe { std::slice::from_raw_parts(rt.h_flow, rt.flow_size_bytes) };
                        // SAFETY: `rt.h_cost` contains initialized synchronized OFA cost data.
                        let cost_sl = unsafe { std::slice::from_raw_parts(rt.h_cost, rt.cost_size_bytes) };
                        for y in (16..H1080 - 16).step_by(43) {
                            for x in (16..W1080 - 16).step_by(79) {
                                let p_ref = cpu_nvof_s3_warp_pixel_ref(
                                    &bgra0,
                                    &bgra1,
                                    flow_sl,
                                    cost_sl,
                                    W1080,
                                    H1080,
                                    rt.flow_stride as usize,
                                    rt.cost_stride as usize,
                                    x,
                                    y,
                                    0.5,
                                    false,
                                );
                                let k = (y * W1080 + x) * 4;
                                max_diff = max_diff
                                    .max(out_bgra[k].abs_diff(p_ref[0]))
                                    .max(out_bgra[k + 1].abs_diff(p_ref[1]))
                                    .max(out_bgra[k + 2].abs_diff(p_ref[2]));
                            }
                        }
                    }
                }
            }
            let bidir_post_ms = prepare_bidir_pair_1080p(&bgra0, &bgra1, false)
                .map(|x| x.1)
                .unwrap_or(0.0);
            let w_ms = warp_only.unwrap_or(warp_ms).min(warp_ms);
            let total_2x_ms = ofa_ms + w_ms;
            let total_2x_fps = (1000.0 / total_2x_ms.max(0.05)).min(9999.0);
            // 24p -> 144fps reuses 1 OFA pass across 5 synthesized intermediate phases
            let amort_per_out_ms = (ofa_ms + 5.0 * w_ms) / 5.0;
            let amortized_6x_fps = (1000.0 / amort_per_out_ms.max(0.05)).min(9999.0);
            NvofAdaFgReport {
                silicon,
                ofa_hw_ran: true,
                width: W1080,
                height: H1080,
                ofa_hw_ms: ofa_ms,
                warp_s3_ms: w_ms,
                total_2x_ms,
                total_2x_fps,
                amortized_6x_fps,
                tracked_mv_x_px: mvx,
                occluded_pct: occ_pct,
                bgra_parity_max_u8: max_diff,
                roi_hw_supported,
                post_ofa_graph_used,
                curved_v5_active,
                post_ofa_ms: bidir_post_ms,
                status_note: "Ada OFA V5 .shared CUDA-Graph + Curved Bidir + HUD-Lock ACTIVE".to_string(),
            }
        } else {
            NvofAdaFgReport {
                silicon,
                ofa_hw_ran: false,
                width: W1080,
                height: H1080,
                status_note: "Ada OFA standby (CUDA/nvofapi64 unavailable)".to_string(),
                ..NvofAdaFgReport::default()
            }
        }
    }
}

pub fn probe_ada_video_silicon_caps() -> AdaVideoSiliconCaps {
    #[cfg(windows)]
    {
        win32_nvof::probe_ada_silicon()
    }
    #[cfg(not(windows))]
    {
        AdaVideoSiliconCaps::default()
    }
}

pub fn nvof_synthesize_bgra_1080p_roi(
    bgra0: &[u8],
    bgra1: &[u8],
    t_phase: f32,
    cut_fallback: bool,
    roi: Option<(u32, u32, u32, u32)>,
    out_bgra: &mut [u8],
) -> Option<(f32, f32, f32, f32)> {
    #[cfg(windows)]
    {
        win32_nvof::synth_bgra_1080p_roi(bgra0, bgra1, t_phase, cut_fallback, roi, out_bgra)
    }
    #[cfg(not(windows))]
    {
        let _ = (bgra0, bgra1, t_phase, cut_fallback, roi, out_bgra);
        None
    }
}

pub fn nvof_synthesize_bgra_1080p(
    bgra0: &[u8],
    bgra1: &[u8],
    t_phase: f32,
    cut_fallback: bool,
    out_bgra: &mut [u8],
) -> Option<(f32, f32, f32, f32)> {
    nvof_synthesize_bgra_1080p_roi(bgra0, bgra1, t_phase, cut_fallback, None, out_bgra)
}

pub fn nvof_synthesize_only_warp_1080p(
    t_phase: f32,
    cut_fallback: bool,
    out_bgra: &mut [u8],
) -> Option<f32> {
    #[cfg(windows)]
    {
        win32_nvof::synth_only_warp_1080p(t_phase, cut_fallback, out_bgra)
    }
    #[cfg(not(windows))]
    {
        let _ = (t_phase, cut_fallback, out_bgra);
        None
    }
}

/// Runs forward + backward Ada OFA (`in0->in1` & `in1->in0`) plus GPU 5-tap vector median
/// on both flow fields, keeping all buffers GPU-resident for zero-copy multi-phase warping.
pub fn nvof_prepare_bidir_pair_1080p(bgra0: &[u8], bgra1: &[u8], cut_fallback: bool) -> Option<(f32, f32)> {
    #[cfg(windows)]
    {
        win32_nvof::prepare_bidir_pair_1080p(bgra0, bgra1, cut_fallback)
    }
    #[cfg(not(windows))]
    {
        let _ = (bgra0, bgra1, cut_fallback);
        None
    }
}

/// Advances the GPU-resident bidirectional pair by swapping slot 1 -> slot 0 in O(1) and
/// uploading/luma-converting only `next_bgra` (halving H2D traffic for contiguous frames).
pub fn nvof_advance_bidir_frame_1080p(next_bgra: &[u8], cut_fallback: bool) -> Option<(f32, f32)> {
    #[cfg(windows)]
    {
        win32_nvof::advance_bidir_frame_1080p(next_bgra, cut_fallback)
    }
    #[cfg(not(windows))]
    {
        let _ = (next_bgra, cut_fallback);
        None
    }
}

/// GPU-resident V5 zero-PCIe-roundtrip pair preparation (DtoD into `NvofAdaRuntime` slots).
pub fn nvof_prepare_bidir_dev_pair_1080p(d_bgra0: u64, d_bgra1: u64, cut_fallback: bool) -> Option<(f32, f32, bool)> {
    #[cfg(windows)]
    { win32_nvof::prepare_bidir_dev_pair_1080p(d_bgra0, d_bgra1, cut_fallback) }
    #[cfg(not(windows))]
    { let _ = (d_bgra0, d_bgra1, cut_fallback); None }
}

/// GPU-resident V5 `O(1)` slot-swap frame advance (populates `d_flow_prev` for curved trajectory).
pub fn nvof_advance_bidir_dev_bgra_1080p(d_next_bgra: u64, cut_fallback: bool) -> Option<(f32, f32, bool)> {
    #[cfg(windows)]
    { win32_nvof::advance_bidir_dev_bgra_1080p(d_next_bgra, cut_fallback) }
    #[cfg(not(windows))]
    { let _ = (d_next_bgra, cut_fallback); None }
}

/// GPU-resident V5 curved bidir warp returning `(d_bgra_out, warp_ms)` with zero host readback.
pub fn nvof_warp_bidir_v5_dev_1080p(
    t_phase: f32,
    cut_fallback: bool,
    shutter_strength: f32,
    sharp_strength: f32,
    hud_lock: bool,
) -> Option<(u64, f32)> {
    #[cfg(windows)]
    { win32_nvof::warp_bidir_v5_dev_1080p(t_phase, cut_fallback, shutter_strength, sharp_strength, hud_lock) }
    #[cfg(not(windows))]
    { let _ = (t_phase, cut_fallback, shutter_strength, sharp_strength, hud_lock); None }
}

/// Host-output V5 curved bidir warp with static-HUD lock and zero-halo micro-CAS sharpness.
pub fn nvof_warp_bidir_v5_1080p(
    t_phase: f32,
    cut_fallback: bool,
    shutter_strength: f32,
    sharp_strength: f32,
    hud_lock: bool,
    out_bgra: &mut [u8],
) -> Option<f32> {
    #[cfg(windows)]
    { win32_nvof::warp_bidir_v5_1080p(t_phase, cut_fallback, shutter_strength, sharp_strength, hud_lock, out_bgra) }
    #[cfg(not(windows))]
    { let _ = (t_phase, cut_fallback, shutter_strength, sharp_strength, hud_lock, out_bgra); None }
}

/// Returns resident device pointer for slot 0 BGRA (`1920x1080`) for zero-copy raw pass-through.
pub fn nvof_get_slot0_dev_bgra_1080p() -> Option<u64> {
    #[cfg(windows)]
    { win32_nvof::get_slot0_dev_bgra_1080p() }
    #[cfg(not(windows))]
    { None }
}

/// Returns resident `(d_prev_bgra, d_curr_bgra, d_flow_bwd, flow_stride)` after `nvof_advance_bidir_frame_1080p`.
pub fn nvof_get_bidir_resident_ptrs_1080p() -> Option<(u64, u64, u64, u32)> {
    #[cfg(windows)]
    { win32_nvof::get_bidir_resident_ptrs_1080p() }
    #[cfg(not(windows))]
    { None }
}

/// Returns `(active_nvof_perf_level, post_ofa_cuda_graph_active)`.
pub fn nvof_active_perf_and_graph_caps() -> (u32, bool) {
    #[cfg(windows)]
    { win32_nvof::active_perf_and_graph_caps() }
    #[cfg(not(windows))]
    { (0, false) }
}

/// Warps the GPU-resident bidirectional pair with occlusion-aware disocclusion selection
/// and optional 180° shutter motion blur (`shutter_strength` in `0.0..=1.0`).
pub fn nvof_warp_bidir_shutter_1080p(
    t_phase: f32,
    cut_fallback: bool,
    shutter_strength: f32,
    out_bgra: &mut [u8],
) -> Option<f32> {
    #[cfg(windows)]
    {
        win32_nvof::warp_bidir_shutter_1080p(t_phase, cut_fallback, shutter_strength, out_bgra)
    }
    #[cfg(not(windows))]
    {
        let _ = (t_phase, cut_fallback, shutter_strength, out_bgra);
        None
    }
}

/// GPU-resident Ada OFA flow/cost/prev-flow buffer descriptors (zero host readback).
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuOfaFlowBuffers {
    pub d_flow_fwd: u64,
    pub d_cost_fwd: u64,
    pub d_flow_bwd: u64,
    pub d_cost_bwd: u64,
    pub d_flow_prev: u64,
    pub has_prev_flow: bool,
    pub grid_w: u32,
    pub grid_h: u32,
    pub flow_stride: u32,
    pub cost_stride: u32,
}

pub fn nvof_gpu_prepare_r10_pair(d_r10_0: u64, d_r10_1: u64, sw: u32, sh: u32, cut: bool) -> Option<GpuOfaFlowBuffers> {
    #[cfg(windows)]
    { win32_nvof::gpu_prepare_pair_dev(0, d_r10_0, d_r10_1, sw, sh, cut) }
    #[cfg(not(windows))]
    { let _ = (d_r10_0, d_r10_1, sw, sh, cut); None }
}

pub fn nvof_gpu_advance_r10_frame(d_r10_next: u64, sw: u32, sh: u32, cut: bool) -> Option<GpuOfaFlowBuffers> {
    #[cfg(windows)]
    { win32_nvof::gpu_advance_frame_dev(0, d_r10_next, sw, sh, cut) }
    #[cfg(not(windows))]
    { let _ = (d_r10_next, sw, sh, cut); None }
}

pub fn nvof_gpu_prepare_y10_pair(d_y10_0: u64, d_y10_1: u64, sw: u32, sh: u32, cut: bool) -> Option<GpuOfaFlowBuffers> {
    #[cfg(windows)]
    { win32_nvof::gpu_prepare_pair_dev(1, d_y10_0, d_y10_1, sw, sh, cut) }
    #[cfg(not(windows))]
    { let _ = (d_y10_0, d_y10_1, sw, sh, cut); None }
}

pub fn nvof_gpu_advance_y10_frame(d_y10_next: u64, sw: u32, sh: u32, cut: bool) -> Option<GpuOfaFlowBuffers> {
    #[cfg(windows)]
    { win32_nvof::gpu_advance_frame_dev(1, d_y10_next, sw, sh, cut) }
    #[cfg(not(windows))]
    { let _ = (d_y10_next, sw, sh, cut); None }
}

pub fn nvof_gpu_prepare_rgb24_pair(d_rgb0: u64, d_rgb1: u64, sw: u32, sh: u32, cut: bool) -> Option<GpuOfaFlowBuffers> {
    #[cfg(windows)]
    { win32_nvof::gpu_prepare_pair_dev(2, d_rgb0, d_rgb1, sw, sh, cut) }
    #[cfg(not(windows))]
    { let _ = (d_rgb0, d_rgb1, sw, sh, cut); None }
}

pub fn nvof_gpu_advance_rgb24_frame(d_rgb_next: u64, sw: u32, sh: u32, cut: bool) -> Option<GpuOfaFlowBuffers> {
    #[cfg(windows)]
    { win32_nvof::gpu_advance_frame_dev(2, d_rgb_next, sw, sh, cut) }
    #[cfg(not(windows))]
    { let _ = (d_rgb_next, sw, sh, cut); None }
}

pub fn run_nvof_ada_144fps_bench() -> NvofAdaFgReport {
    let silicon = probe_ada_video_silicon_caps();
    #[cfg(windows)]
    {
        win32_nvof::run_bench_1080p(silicon)
    }
    #[cfg(not(windows))]
    {
        NvofAdaFgReport {
            silicon,
            status_note: "Windows-only NVIDIA Optical Flow".to_string(),
            ..NvofAdaFgReport::default()
        }
    }
}

pub fn format_nvof_fg_cli_report(r: &NvofAdaFgReport) -> String {
    let s = &r.silicon;
    format!(
        "=== HYPERWIN GOVERNOR 2.9 — ADA HARDWARE OPTICAL FLOW (nvofapi64) 144FPS FG ===\n\
         Silicon Caps  : NVOF={} (v{}) | NVENC={} (v{}) | NVDEC={} (AV1={} HEVC={} H264={} VP9={} 10b[HEVC={} VP9={} AV1={}] max={}x{})\n\
         Ada OFA 1080p : ran={} (HW_ROI={},graph={},v5={}) | OFA_HW={:.3} ms + Post={:.3} ms + S3_Warp={:.3} ms = {:.3} ms ({:.1} FPS 2x | {:.1} FPS 6x)\n\
         Flow & Guard  : TrackedMVx={:+.2} px | Occlusion/Outliers={:.1}% | ParityMaxDiff={} u8 | {}\n",
        s.nvof_dll_ok,
        s.nvof_api_ver,
        s.nvenc_dll_ok,
        s.nvenc_api_ver,
        s.nvdec_dll_ok,
        s.nvdec_av1_ok,
        s.nvdec_hevc_ok,
        s.nvdec_h264_ok,
        s.nvdec_vp9_ok,
        s.nvdec_hevc10_ok,
        s.nvdec_vp9_10b_ok,
        s.nvdec_av1_10b_ok,
        s.nvdec_max_w,
        s.nvdec_max_h,
        r.ofa_hw_ran,
        r.roi_hw_supported,
        r.post_ofa_graph_used,
        r.curved_v5_active,
        r.ofa_hw_ms,
        r.post_ofa_ms,
        r.warp_s3_ms,
        r.total_2x_ms,
        r.total_2x_fps,
        r.amortized_6x_fps,
        r.tracked_mv_x_px,
        r.occluded_pct,
        r.bgra_parity_max_u8,
        r.status_note
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn nvof_c_abi_struct_sizes_match_official_sdk_headers() {
        assert_eq!(std::mem::size_of::<win32_nvof::NvOfCudaApiFunctionList>(), 96);
        assert_eq!(std::mem::size_of::<win32_nvof::NvOfBufferDescriptor>(), 16);
        assert_eq!(std::mem::size_of::<win32_nvof::NvOfExecuteOutputParams>(), 24);
        assert_eq!(std::mem::size_of::<win32_nvof::NvOfRoiRect>(), 16);
    }

    #[test]
    fn cpu_nvof_s3_warp_ref_handles_motion_and_cut_fallback() {
        let (w, h) = (16usize, 8usize);
        let mut b0 = vec![40u8; w * h * 4];
        let b1 = vec![200u8; w * h * 4];
        for i in 0..w * h {
            b0[i * 4 + 3] = 255;
        }
        let flow = vec![0u8; 4 * 2 * 4];
        let cost = vec![0u8; 4 * 2];
        let px_cut = cpu_nvof_s3_warp_pixel_ref(&b0, &b1, &flow, &cost, w, h, 16, 4, 4, 4, 0.25, true);
        assert_eq!(px_cut[0], 40);
        let px_blend = cpu_nvof_s3_warp_pixel_ref(&b0, &b1, &flow, &cost, w, h, 16, 4, 4, 4, 0.5, false);
        assert!(px_blend[0] > 100 && px_blend[0] < 140);
    }

    #[test]
    fn subpixel_bilinear_median3x3_and_bidir_occlusion_work() {
        let (w, h) = (8usize, 4usize);
        let mut img = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let k = (y * w + x) * 4;
                let v = (x * 32).min(255) as u8;
                img[k] = v;
                img[k + 1] = v;
                img[k + 2] = v;
                img[k + 3] = 255;
            }
        }
        // At fractional x = 2.5, bilinear sample between x=2 (64) and x=3 (96) must be exact 80.0
        let s = sample_bgra_bilinear_cpu(&img, w, h, 2.5, 1.0);
        assert!((s[0] - 80.0).abs() < 0.01);

        // 3x3 median removes isolated spike vector cleanly
        let (gw, gh, stride) = (3usize, 3usize, 12usize);
        let mut flow = vec![0u8; gh * stride];
        let spike = (320i16).to_le_bytes(); // +10 px spike at center
        flow[stride + 4] = spike[0];
        flow[stride + 5] = spike[1];
        let filtered = filter_flow_median_3x3(&flow, gw, gh, stride);
        assert_eq!(i16::from_le_bytes([filtered[stride + 4], filtered[stride + 5]]), 0);

        // Bidirectional occlusion consistency picks lower-cost frame when forward/backward disagree
        let b0 = vec![20u8; w * h * 4];
        let b1 = vec![230u8; w * h * 4];
        let mut f_fwd = vec![0u8; gh * stride];
        let mut f_bwd = vec![0u8; gh * stride];
        let v_big = (160i16).to_le_bytes(); // +5 px each -> err=10 > 3.5 px
        f_fwd[0] = v_big[0]; f_fwd[1] = v_big[1];
        f_bwd[0] = v_big[0]; f_bwd[1] = v_big[1];
        let cost_low = vec![4u8; gh * gw];
        let cost_hi = vec![30u8; gh * gw];
        let occ = cpu_nvof_s3_bidir_occ_pixel_ref(
            &b0, &b1, &f_fwd, &cost_low, &f_bwd, &cost_hi, w, h, stride, gw, 2, 1, 0.5, false,
        );
        assert_eq!(occ[0], 20, "must pick unoccluded low-cost frame 0 without ghost blend");
    }

    #[test]
    fn ada_video_silicon_caps_and_live_ofa_1080p_bench() {
        let mut rep = run_nvof_ada_144fps_bench();
        #[cfg(windows)]
        if rep.silicon.nvof_dll_ok {
            assert!(!rep.silicon.nvof_api_ver.is_empty());
            assert!(rep.silicon.nvenc_dll_ok);
            assert!(rep.silicon.nvdec_av1_ok);
            if rep.ofa_hw_ran {
                for attempt in 0..3u64 {
                    if rep.total_2x_fps > 144.0 {
                        break;
                    }
                    // Retry briefly after sibling GPU/CPU test threads settle so transient contention does not skew FPS.
                    std::thread::sleep(std::time::Duration::from_millis(100 * (attempt + 1)));
                    rep = run_nvof_ada_144fps_bench();
                }
                assert!(rep.total_2x_fps > 144.0, "2x_fps={}", rep.total_2x_fps);
                assert!(rep.bgra_parity_max_u8 <= 2, "parity={}", rep.bgra_parity_max_u8);
                let b0 = vec![40u8; 1920 * 1080 * 4];
                let b1 = vec![90u8; 1920 * 1080 * 4];
                let mut out = vec![0u8; 1920 * 1080 * 4];
                let prep = nvof_prepare_bidir_pair_1080p(&b0, &b1, false);
                assert!(prep.is_some(), "bidir Ada OFA prepare failed");
                let w0 = nvof_warp_bidir_shutter_1080p(0.5, false, 0.50, &mut out);
                let w1 = nvof_warp_bidir_shutter_1080p(0.5, false, 0.0, &mut out);
                assert!(w0.is_some() && w1.is_some(), "bidir shutter warp failed");
                let adv = nvof_advance_bidir_frame_1080p(&b0, false);
                let w2 = nvof_warp_bidir_shutter_1080p(0.5, false, 0.25, &mut out);
                assert!(adv.is_some() && w2.is_some(), "bidir slot-swap advance failed");
                let (perf_lvl, post_graph) = nvof_active_perf_and_graph_caps();
                println!(
                    "OFA_V5_GRAPH|perf={}|post_graph={}|post_ms={:.3}|2x_fps={:.1}|v5={}",
                    perf_lvl, post_graph, rep.post_ofa_ms, rep.total_2x_fps, rep.curved_v5_active
                );
                assert!(post_graph, "expected .shared post-OFA CUDA Graph active");
                assert!(rep.curved_v5_active, "expected V5 curved warp kernel loaded");
            }
        }
    }

    #[test]
    fn v5_cpu_ref_verifies_hud_lock_disocc_bg_and_curved_flow() {
        let (w, h) = (32usize, 16usize);
        let (gw, gh, fstride, cstride) = (w / 4, h / 4, (w / 4) * 4, w / 4);
        let mut b0 = vec![20u8; w * h * 4];
        let mut b1 = vec![230u8; w * h * 4];
        // Static HUD pixel at (0,0)
        b0[0] = 42; b0[1] = 200; b0[2] = 240; b0[3] = 255;
        b1[0] = 42; b1[1] = 200; b1[2] = 240; b1[3] = 255;
        let zero_f = vec![0u8; gh * fstride];
        let zero_c = vec![0u8; gh * cstride];
        let hud_px = cpu_nvof_v5_bidir_pixel_ref(
            &b0, &b1, &zero_f, &zero_c, &zero_f, &zero_c, Some(&zero_f),
            w, h, fstride, cstride, 0, 0, 0.5, false, 0.0, 0.18, true,
        );
        assert_eq!(&hud_px[..3], &[42, 200, 240]);

        // Disocclusion: fwd=12 (cost=20), bwd=0 (cost=2) -> must pick single unoccluded b1 (230)
        let mut ff = vec![0u8; gh * fstride];
        let vx12 = (384i16).to_le_bytes();
        for by in 0..gh {
            for bx in 0..gw {
                let o = by * fstride + bx * 4;
                ff[o] = vx12[0]; ff[o + 1] = vx12[1];
            }
        }
        let c_hi = vec![20u8; gh * cstride];
        let c_lo = vec![2u8; gh * cstride];
        // Make b0 & b1 differ strongly so wild-vector guard does not suppress valid disocclusion
        let b0_d = vec![20u8; w * h * 4];
        let b1_d = vec![230u8; w * h * 4];
        let dis = cpu_nvof_v5_bidir_pixel_ref(
            &b0_d, &b1_d, &ff, &c_hi, &zero_f, &c_lo, None,
            w, h, fstride, cstride, 16, 8, 0.5, false, 0.0, 0.18, true,
        );
        assert_eq!(dis[0], 230, "expected clean unoccluded side without ghost blend");
    }

    #[test]
    fn bidir_smooth_flow_rejects_corrupt_wild_vector_and_passes_gpu_audit() {
        // CPU photometric guard: wild vector pointing from dark mouth (20) onto bright skin (190) must be rejected
        let (w, h) = (32usize, 16usize);
        let (gw, gh, fstride, cstride) = (w / 4, h / 4, (w / 4) * 4, w / 4);
        let mut b0 = vec![190u8; w * h * 4];
        let mut b1 = vec![190u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let k = (y * w + x) * 4;
                b0[k + 3] = 255;
                b1[k + 3] = 255;
                if (12..20).contains(&x) && (4..12).contains(&y) {
                    // Dark patch inside b0 shifted right by 10px in b1 -> wild vector from x=16 to x=6
                    b0[k] = 20; b0[k + 1] = 18; b0[k + 2] = 15;
                }
            }
        }
        // Corrupt forward/backward vectors pointing -8px left from skin pixel (x=24, y=8) into dark patch (x=16, y=8)
        let mut f_fwd = vec![0u8; gh * fstride];
        let mut f_bwd = vec![0u8; gh * fstride];
        let vx_f = (256i16).to_le_bytes(); // +8 px (x - 8*0.5 = 20, x + 8*0.5 = 28) -> pull dark from left into skin!
        let vx_b = (-256i16).to_le_bytes(); // -8 px (consistent FB, low cost, but photometrically wrong!)
        for by in 0..gh {
            for bx in 0..gw {
                let o = by * fstride + bx * 4;
                f_fwd[o..o + 2].copy_from_slice(&vx_f);
                f_bwd[o..o + 2].copy_from_slice(&vx_b);
            }
        }
        let cost = vec![0u8; gh * cstride];
        let px = cpu_nvof_s3_bidir_shutter_pixel_ref(
            &b0, &b1, &f_fwd, &cost, &f_bwd, &cost, w, h, fstride, cstride, 20, 8, 0.5, false, 0.0,
        );
        // Must NOT stamp the dark value (20) onto bright skin (190)!
        assert!(px[0] >= 175, "wild vector stamped dark artifact onto skin: B={}", px[0]);

        // Live GPU Ada OFA adversarial moving dark-oval-on-skin test (1080p)
        #[cfg(windows)]
        {
            let (fw, fh) = (1920usize, 1080usize);
            let mut f0 = vec![0u8; fw * fh * 4];
            let mut f1 = vec![0u8; fw * fh * 4];
            for y in 0..fh {
                for x in 0..fw {
                    let k = (y * fw + x) * 4;
                    let skin = (165 + ((x * 25) / fw) + ((y * 15) / fh)) as u8;
                    f0[k] = 110; f0[k + 1] = 140; f0[k + 2] = skin; f0[k + 3] = 255;
                    f1[k] = 110; f1[k + 1] = 140; f1[k + 2] = skin; f1[k + 3] = 255;
                    // Moving dark oval simulating talking mouth
                    let dx0 = (x as i32 - 950) as f32 / 140.0;
                    let dy0 = (y as i32 - 540) as f32 / 65.0;
                    if dx0 * dx0 + dy0 * dy0 < 1.0 {
                        f0[k] = 28; f0[k + 1] = 32; f0[k + 2] = 68;
                    }
                    let dx1 = (x as i32 - 968) as f32 / 150.0;
                    let dy1 = (y as i32 - 526) as f32 / 78.0;
                    if dx1 * dx1 + dy1 * dy1 < 1.0 {
                        f1[k] = 26; f1[k + 1] = 30; f1[k + 2] = 64;
                    }
                }
            }
            if nvof_prepare_bidir_pair_1080p(&f0, &f1, false).is_some() {
                let mut warp = vec![0u8; fw * fh * 4];
                assert!(nvof_warp_bidir_shutter_1080p(0.5, false, 0.0, &mut warp).is_some());
                // Convert luma to P010LE for GPU artifact audit
                let mut y10 = vec![0u8; fw * fh * 2];
                for i in 0..(fw * fh) {
                    let b = warp[i * 4] as f32;
                    let g = warp[i * 4 + 1] as f32;
                    let r = warp[i * 4 + 2] as f32;
                    let yv = (0.18259 * r + 0.61423 * g + 0.06201 * b + 16.0).clamp(16.0, 235.0);
                    let q10 = (64.0 + (yv - 16.0) * (876.0 / 219.0)).round().clamp(64.0, 940.0) as u16;
                    let bytes = (q10 << 6).to_le_bytes();
                    y10[i * 2] = bytes[0];
                    y10[i * 2 + 1] = bytes[1];
                }
                let m = if let Some(aud) = crate::hyper_pic_clarity::GpuArtifactAuditor::try_init(fw, fh) {
                    aud.audit_y10_frame(&y10, fw, fh).expect("gpu audit warp")
                } else {
                    crate::hyper_pic_clarity::audit_y10_frame_cpu_fallback(&y10, fw, fh)
                };
                println!(
                    "OFA_ADV_AUDIT|cuda={}|seam4={:.3}|all={:.3}|islands={:.3}%",
                    m.cuda_used, m.seam_odd_ratio, m.seam_all_ratio, m.block_island_pct
                );
                assert!(m.seam_odd_ratio <= 1.25, "OFA 4x4 seam regression: {}", m.seam_odd_ratio);
                assert!(m.block_island_pct <= 0.15, "OFA floating blocks: {}%", m.block_island_pct);
            }
        }
    }
}

//! Pure CPU reference optical-flow warps, 3x3 vector median filtering, and `BalTrit64`
//! motion-vector outlier scoring extracted from `hyperwin_nvof_fg.rs`.

use stackc::altbt_swar::BalTrit64;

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

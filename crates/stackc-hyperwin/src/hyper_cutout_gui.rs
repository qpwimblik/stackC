//! HyperCutout Studio v1.6 — Approachable Modern Dark-HUD Studio with `[Simple | Pro]` Mode,
//! Antialiased Rounded Cards, Live 80x45 Thumbnails, 5 Starter Studio Swatches, One-Click
//! `AUTO-MATCH SCENE`, 1-Click `+ Install AI Models`, Creator Export Presets, Voice Master
//! `-14 LUFS` Toggle, Draggable `[In / Out]` Trim Handles, 4-Corner Subject Framing Handles,
//! Manual `L2 Brush` (`+FG`/`-BG`), 40-Step Undo/Redo (`Ctrl+Z`/`Y`), `.hcut` Save/Load
//! (`Ctrl+S`/`O`), Interactive Light Compass, and Shortcut Help Overlay (`?`/`F1`).
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::path::PathBuf;

use crate::hyper_cutout_core::{
    user_settings_path, CutoutBgKind, CutoutConfig, CutoutHistory, CutoutPreset, CutoutStarterBg,
};
use crate::hyper_cutout_encode::{probe_cutout_hardware, CutoutHardwareAudit};
use crate::hyper_cutout_preview::{PreviewFrameResult, PreviewSession};

// ============================================================================
// Dark Studio Palette
// ============================================================================

const COL_BG: u32 = 0x0B0F14;
const COL_CARD: u32 = 0x131922;
const COL_CTRL: u32 = 0x1C2532;
const COL_CTRL_HOV: u32 = 0x263244;
const COL_BORDER: u32 = 0x2D3746;
const COL_ACCENT: u32 = 0x38BDF8;
const COL_ACCENT_DARK: u32 = 0x0C4A6E;
const COL_GREEN: u32 = 0x34D399;
const COL_AMBER: u32 = 0xF59E0B;
const COL_RED: u32 = 0xEF4444;
const COL_TEXT: u32 = 0xE6EDF3;
const COL_MUTED: u32 = 0x8B949E;

const STARTER_SWATCH_COLS: [u32; 5] = [
    0xD9A166, // Sunlit Loft
    0x6A8EAE, // Soft Office
    0x272038, // Dark Podcast
    0xE07A5F, // Golden Sunset
    0x7B2CBF, // Neon Stage
];

#[derive(Clone, Copy, Debug, Default)]
pub struct UiRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl UiRect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }
    #[inline]
    pub fn contains(self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliderId {
    LightWrap,
    WrapWide,
    Harmonize,
    ExposureMatch,
    RimRelight,
    BgBokeh,
    ContactShadow,
    DepthPlane,
    WallSpill,
    EdgeChoke,
    EdgeFeather,
    Decontam,
}

pub const PRO_SLIDERS: [SliderId; 12] = [
    SliderId::LightWrap,
    SliderId::WrapWide,
    SliderId::Harmonize,
    SliderId::ExposureMatch,
    SliderId::RimRelight,
    SliderId::BgBokeh,
    SliderId::ContactShadow,
    SliderId::DepthPlane,
    SliderId::WallSpill,
    SliderId::EdgeChoke,
    SliderId::EdgeFeather,
    SliderId::Decontam,
];

pub const SIMPLE_SLIDERS: [SliderId; 3] = [
    SliderId::BgBokeh,
    SliderId::LightWrap,
    SliderId::EdgeFeather,
];

impl SliderId {
    pub fn label(self, simple: bool) -> &'static str {
        if simple {
            return match self {
                Self::BgBokeh => "Background Blur",
                Self::LightWrap => "Lighting Blend",
                Self::EdgeFeather => "Edge Polish",
                _ => self.pro_label(),
            };
        }
        self.pro_label()
    }

    pub fn pro_label(self) -> &'static str {
        match self {
            Self::LightWrap => "Light Wrap",
            Self::WrapWide => "Wide Wrap",
            Self::Harmonize => "Color Harmonize",
            Self::ExposureMatch => "Exposure Match",
            Self::RimRelight => "Rim Relight",
            Self::BgBokeh => "BG Bokeh",
            Self::ContactShadow => "Contact Shadow",
            Self::DepthPlane => "3L Depth Plane",
            Self::WallSpill => "Wall Spill",
            Self::EdgeChoke => "Edge Choke",
            Self::EdgeFeather => "Edge Feather",
            Self::Decontam => "Edge Decontam",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::BgBokeh => "Optical lens blur on the background plate for natural depth of field",
            Self::LightWrap => "Spills tight background rim light onto wispy hair & shoulder edges",
            Self::WrapWide => "Wide atmospheric glow wrapping softly into the foreground silhouette",
            Self::Harmonize => "Matches subject shadow/midtone color temperature to the new scene",
            Self::ExposureMatch => "Skin-safe brightness matching to the background ambient light",
            Self::RimRelight => "Directional rim light guided by the scene key-light compass",
            Self::ContactShadow => "Grounded ambient shadow anchoring the presenter into the frame",
            Self::DepthPlane => "Moves the 3-layer split plane between foreground props & far wall",
            Self::WallSpill => "Unmixes original room wall color halos from semi-transparent hair",
            Self::EdgeChoke => "Tightens (right) or expands (left) the cutout alpha edge",
            Self::EdgeFeather => "Applies a gentle anti-aliased softness along hair & sleeve borders",
            Self::Decontam => "Replaces contaminated edge fringe colors with clean interior tones",
        }
    }

    /// Returns normalized slider knob position in `[0..1]`.
    pub fn get_norm(self, cfg: &CutoutConfig) -> f32 {
        match self {
            Self::LightWrap => cfg.optical.light_wrap,
            Self::WrapWide => cfg.optical.wrap_wide_strength,
            Self::Harmonize => cfg.optical.harmonize_strength,
            Self::ExposureMatch => cfg.optical.exposure_match,
            Self::RimRelight => cfg.optical.rim_relight,
            Self::BgBokeh => cfg.optical.bg_bokeh,
            Self::ContactShadow => cfg.optical.contact_shadow,
            Self::DepthPlane => cfg.optical.depth_plane,
            Self::WallSpill => cfg.optical.wall_spill_suppress,
            Self::EdgeChoke => (cfg.optical.edge_choke + 1.0) * 0.5,
            Self::EdgeFeather => cfg.optical.edge_feather,
            Self::Decontam => cfg.optical.decontam_strength,
        }
        .clamp(0.0, 1.0)
    }

    pub fn set_norm(self, cfg: &mut CutoutConfig, v: f32) {
        let c = v.clamp(0.0, 1.0);
        match self {
            Self::LightWrap => cfg.optical.light_wrap = c,
            Self::WrapWide => cfg.optical.wrap_wide_strength = c,
            Self::Harmonize => cfg.optical.harmonize_strength = c,
            Self::ExposureMatch => cfg.optical.exposure_match = c,
            Self::RimRelight => cfg.optical.rim_relight = c,
            Self::BgBokeh => cfg.optical.bg_bokeh = c,
            Self::ContactShadow => cfg.optical.contact_shadow = c,
            Self::DepthPlane => cfg.optical.depth_plane = c,
            Self::WallSpill => cfg.optical.wall_spill_suppress = c,
            Self::EdgeChoke => cfg.optical.edge_choke = (c * 2.0 - 1.0).clamp(-1.0, 1.0),
            Self::EdgeFeather => cfg.optical.edge_feather = c,
            Self::Decontam => cfg.optical.decontam_strength = c,
        }
    }

    pub fn default_norm(self) -> f32 {
        self.get_norm(&CutoutConfig::default())
    }
}

/// Pure-Rust antialiased software primitives into top-down BGRA32 buffer.
#[inline]
fn put_px_rgb(buf: &mut [u8], stride_px: usize, h: usize, x: i32, y: i32, rgb: u32, alpha: f32) {
    if x < 0 || y < 0 || x >= stride_px as i32 || y >= h as i32 || alpha <= 0.002 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let p = (y as usize * stride_px + x as usize) * 4;
    let sr = ((rgb >> 16) & 0xFF) as f32;
    let sg = ((rgb >> 8) & 0xFF) as f32;
    let sb = (rgb & 0xFF) as f32;
    if a >= 0.999 {
        buf[p] = sb as u8;
        buf[p + 1] = sg as u8;
        buf[p + 2] = sr as u8;
        buf[p + 3] = 255;
    } else {
        let ia = 1.0 - a;
        buf[p] = (buf[p] as f32 * ia + sb * a) as u8;
        buf[p + 1] = (buf[p + 1] as f32 * ia + sg * a) as u8;
        buf[p + 2] = (buf[p + 2] as f32 * ia + sr * a) as u8;
        buf[p + 3] = 255;
    }
}

fn fill_rect(buf: &mut [u8], sw: usize, sh: usize, r: UiRect, rgb: u32, alpha: f32) {
    let x0 = r.x.max(0);
    let y0 = r.y.max(0);
    let x1 = (r.x + r.w).min(sw as i32);
    let y1 = (r.y + r.h).min(sh as i32);
    for y in y0..y1 {
        for x in x0..x1 {
            put_px_rgb(buf, sw, sh, x, y, rgb, alpha);
        }
    }
}

/// Signed distance to a rounded box centered at `(0,0)` with half-extents `(hx, hy)` and radius `rad`.
#[inline]
fn sd_round_box(px: f32, py: f32, hx: f32, hy: f32, rad: f32) -> f32 {
    let qx = px.abs() - hx + rad;
    let qy = py.abs() - hy + rad;
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - rad
}

fn fill_round_rect(buf: &mut [u8], sw: usize, sh: usize, r: UiRect, rad: i32, rgb: u32, alpha: f32) {
    if r.w <= 0 || r.h <= 0 {
        return;
    }
    let rr = (rad.min(r.w / 2).min(r.h / 2)).max(0) as f32;
    if rr < 1.0 {
        fill_rect(buf, sw, sh, r, rgb, alpha);
        return;
    }
    let hx = r.w as f32 * 0.5;
    let hy = r.h as f32 * 0.5;
    let cx = r.x as f32 + hx;
    let cy = r.y as f32 + hy;
    let x0 = r.x.max(0);
    let y0 = r.y.max(0);
    let x1 = (r.x + r.w).min(sw as i32);
    let y1 = (r.y + r.h).min(sh as i32);
    for y in y0..y1 {
        let py = (y as f32 + 0.5) - cy;
        for x in x0..x1 {
            let px = (x as f32 + 0.5) - cx;
            // Fast interior reject for flat middle
            if px.abs() < hx - rr && py.abs() < hy - rr {
                put_px_rgb(buf, sw, sh, x, y, rgb, alpha);
            } else {
                let d = sd_round_box(px, py, hx, hy, rr);
                if d < 0.75 {
                    let cov = (0.75 - d).clamp(0.0, 1.0);
                    put_px_rgb(buf, sw, sh, x, y, rgb, alpha * cov);
                }
            }
        }
    }
}

fn stroke_round_rect(buf: &mut [u8], sw: usize, sh: usize, r: UiRect, rad: i32, rgb: u32) {
    if r.w < 2 || r.h < 2 {
        return;
    }
    let rr = (rad.min(r.w / 2).min(r.h / 2)).max(0) as f32;
    let hx = r.w as f32 * 0.5;
    let hy = r.h as f32 * 0.5;
    let cx = r.x as f32 + hx;
    let cy = r.y as f32 + hy;
    let x0 = r.x.max(0);
    let y0 = r.y.max(0);
    let x1 = (r.x + r.w).min(sw as i32);
    let y1 = (r.y + r.h).min(sh as i32);
    for y in y0..y1 {
        let py = (y as f32 + 0.5) - cy;
        let in_y = py.abs() < hy - rr - 1.5;
        for x in x0..x1 {
            let px = (x as f32 + 0.5) - cx;
            if in_y && px.abs() < hx - 1.5 {
                continue;
            }
            let d = sd_round_box(px, py, hx - 0.5, hy - 0.5, rr);
            let ring = (1.0 - d.abs()).clamp(0.0, 1.0);
            if ring > 0.02 {
                put_px_rgb(buf, sw, sh, x, y, rgb, ring);
            }
        }
    }
}

fn fill_circle(buf: &mut [u8], sw: usize, sh: usize, cx: i32, cy: i32, rad: i32, rgb: u32, alpha: f32) {
    let rf = rad as f32;
    for dy in -(rad + 1)..=(rad + 1) {
        for dx in -(rad + 1)..=(rad + 1) {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d < rf + 0.7 {
                let cov = (rf + 0.7 - d).clamp(0.0, 1.0);
                put_px_rgb(buf, sw, sh, cx + dx, cy + dy, rgb, alpha * cov);
            }
        }
    }
}

fn stroke_circle(buf: &mut [u8], sw: usize, sh: usize, cx: i32, cy: i32, rad: i32, rgb: u32) {
    let rf = rad as f32;
    for dy in -(rad + 1)..=(rad + 1) {
        for dx in -(rad + 1)..=(rad + 1) {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            let ring = (1.0 - (d - rf).abs()).clamp(0.0, 1.0);
            if ring > 0.02 {
                put_px_rgb(buf, sw, sh, cx + dx, cy + dy, rgb, ring * 0.92);
            }
        }
    }
}

fn draw_line(buf: &mut [u8], sw: usize, sh: usize, x0: i32, y0: i32, x1: i32, y1: i32, rgb: u32) {
    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let steps = dx.max(dy).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
        let y = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
        put_px_rgb(buf, sw, sh, x, y, rgb, 1.0);
        put_px_rgb(buf, sw, sh, x, y + 1, rgb, 0.50);
    }
}

fn blit_bgra_scaled(dst: &mut [u8], dw: usize, dh: usize, rect: UiRect, src: &[u8], sw: usize, sh: usize) {
    if sw == 0 || sh == 0 || src.len() < sw * sh * 4 || rect.w <= 0 || rect.h <= 0 {
        return;
    }
    let rw = rect.w as usize;
    let rh = rect.h as usize;
    let max_sx = sw.saturating_sub(1);
    let max_sy = sh.saturating_sub(1);
    let step_x = if rw > 1 { ((max_sx as u64) << 16) / ((rw - 1) as u64) } else { 0 };
    let step_y = if rh > 1 { ((max_sy as u64) << 16) / ((rh - 1) as u64) } else { 0 };
    for dy in 0..rh {
        let out_y = rect.y + dy as i32;
        if out_y < 0 || out_y >= dh as i32 {
            continue;
        }
        let fy_fp = (dy as u64).saturating_mul(step_y);
        let sy0 = (fy_fp >> 16) as usize;
        let sy1 = (sy0 + 1).min(max_sy);
        let wy = (fy_fp & 0xFFFF) as u32;
        let iwy = 65536u32 - wy;
        let row0 = sy0 * sw;
        let row1 = sy1 * sw;
        for dx in 0..rw {
            let out_x = rect.x + dx as i32;
            if out_x < 0 || out_x >= dw as i32 {
                continue;
            }
            let fx_fp = (dx as u64).saturating_mul(step_x);
            let sx0 = (fx_fp >> 16) as usize;
            let sx1 = (sx0 + 1).min(max_sx);
            let wx = (fx_fp & 0xFFFF) as u32;
            let iwx = 65536u32 - wx;
            let p00 = (row0 + sx0) * 4;
            let p10 = (row0 + sx1) * 4;
            let p01 = (row1 + sx0) * 4;
            let p11 = (row1 + sx1) * 4;
            let w00 = ((iwx as u64 * iwy as u64) >> 16) as u32;
            let w10 = ((wx as u64 * iwy as u64) >> 16) as u32;
            let w01 = ((iwx as u64 * wy as u64) >> 16) as u32;
            let w11 = 65536u32.saturating_sub(w00 + w10 + w01);
            let dp = (out_y as usize * dw + out_x as usize) * 4;
            for c in 0..3 {
                let v = src[p00 + c] as u32 * w00
                    + src[p10 + c] as u32 * w10
                    + src[p01 + c] as u32 * w01
                    + src[p11 + c] as u32 * w11;
                dst[dp + c] = ((v + 32768) >> 16).min(255) as u8;
            }
            dst[dp + 3] = 255;
        }
    }
}

/// Responsive layout supporting both `[Simple]` and `[Pro]` studio modes with DPI scaling.
#[derive(Clone, Debug)]
pub struct StudioLayout {
    pub win_w: i32,
    pub win_h: i32,
    pub simple_mode: bool,
    pub header: UiRect,
    pub mode_simple_btn: UiRect,
    pub mode_pro_btn: UiRect,
    pub install_models_btn: UiRect,
    pub preset_rects: [UiRect; 5],
    pub help_btn: UiRect,
    pub audit_btn: UiRect,
    pub bench_btn: UiRect,
    pub view_btns: [UiRect; 5],
    pub brush_btn: UiRect,
    pub grid_btn: UiRect,
    pub reset_frame_btn: UiRect,
    pub viewport_box: UiRect,
    pub canvas_rect: UiRect,
    pub compass_cx: i32,
    pub compass_cy: i32,
    pub compass_r: i32,
    pub timeline_bar: UiRect,
    pub play_btn: UiRect,
    pub prev_f_btn: UiRect,
    pub next_f_btn: UiRect,
    pub scrub_track: UiRect,
    pub rail_box: UiRect,
    pub card_sub: UiRect,
    pub cam_btn: UiRect,
    pub card_bg: UiRect,
    pub card_cp: UiRect,
    pub grab_f0_btn: UiRect,
    pub swatch_btns: [UiRect; 5],
    pub auto_match_btn: UiRect,
    pub card_out: UiRect,
    pub kind_btns: [UiRect; 3],
    pub matte_btn: UiRect,
    pub codec_btn: UiRect,
    pub res_btn: UiRect,
    pub export_preset_btn: UiRect,
    pub voice_master_btn: UiRect,
    pub save_hcut_btn: UiRect,
    pub load_hcut_btn: UiRect,
    pub simple_sliders: [UiRect; 3],
    pub pro_sliders: [UiRect; 12],
    pub dock: UiRect,
    pub progress_bar: UiRect,
    pub encode_btn: UiRect,
    pub cancel_btn: UiRect,
    pub demo_btn: UiRect,
    pub open_out_btn: UiRect,
}

impl StudioLayout {
    pub fn compute(win_w: i32, win_h: i32) -> Self {
        Self::compute_mode(win_w, win_h, true, 1.0)
    }

    pub fn compute_scaled(win_w: i32, win_h: i32, dpi_scale: f32) -> Self {
        Self::compute_mode(win_w, win_h, true, dpi_scale)
    }

    pub fn compute_mode(win_w: i32, win_h: i32, simple_mode: bool, dpi_scale: f32) -> Self {
        let sc = |v: i32| -> i32 { ((v as f32) * dpi_scale.clamp(1.0, 2.5)).round() as i32 };
        let w = win_w.max(sc(980));
        let h = win_h.max(sc(650));
        let rail_w = sc(if simple_mode { 384 } else { 408 }).min((w * 34) / 100).max(sc(340));
        let header_h = sc(48);
        let dock_h = sc(60);
        let pad = sc(12);
        let left_w = w - rail_w - pad * 3;
        let body_y = header_h + pad;
        let body_h = h - header_h - dock_h - pad * 2;

        // Header: Simple/Pro toggle + optional Install Models + Presets + Tools
        let mode_simple_btn = UiRect::new(sc(182), sc(11), sc(60), sc(26));
        let mode_pro_btn = UiRect::new(sc(244), sc(11), sc(48), sc(26));
        let install_models_btn = UiRect::new(sc(302), sc(11), sc(116), sc(26));

        let help_btn = UiRect::new(w - pad - sc(30), sc(11), sc(30), sc(26));
        let bench_btn = UiRect::new(help_btn.x - sc(58), sc(11), sc(52), sc(26));
        let audit_btn = UiRect::new(bench_btn.x - sc(56), sc(11), sc(50), sc(26));
        let mut preset_rects = [UiRect::default(); 5];
        let mut px = audit_btn.x - sc(10) - 5 * sc(70);
        for slot in &mut preset_rects {
            *slot = UiRect::new(px, sc(11), sc(65), sc(26));
            px += sc(70);
        }

        // View toolbar
        let mut view_btns = [UiRect::default(); 5];
        let mut vx = pad;
        for (i, slot) in view_btns.iter_mut().enumerate() {
            let bw = sc(if i == 0 { 84 } else if i == 4 { 74 } else { 66 });
            *slot = UiRect::new(vx, body_y, bw, sc(28));
            vx += bw + sc(5);
        }
        let reset_frame_btn = UiRect::new(pad + left_w - sc(74), body_y, sc(74), sc(28));
        let grid_btn = UiRect::new(reset_frame_btn.x - sc(64), body_y, sc(58), sc(28));
        let brush_btn = UiRect::new(grid_btn.x - sc(82), body_y, sc(76), sc(28));

        // 16:9 Canvas centered inside viewport box
        let timeline_h = sc(62);
        let viewport_box = UiRect::new(pad, body_y + sc(36), left_w, (body_h - sc(36) - timeline_h - sc(8)).max(sc(120)));
        let max_cw = (viewport_box.w - sc(10)).max(sc(160));
        let max_ch = (viewport_box.h - sc(10)).max(sc(90));
        let (cw, ch) = if max_cw * 9 <= max_ch * 16 {
            (max_cw, (max_cw * 9) / 16)
        } else {
            ((max_ch * 16) / 9, max_ch)
        };
        let canvas_rect = UiRect::new(
            viewport_box.x + (viewport_box.w - cw) / 2,
            viewport_box.y + (viewport_box.h - ch) / 2,
            cw,
            ch,
        );
        let compass_r = sc(27);
        let compass_cx = canvas_rect.x + canvas_rect.w - compass_r - sc(14);
        let compass_cy = canvas_rect.y + compass_r + sc(14);

        // Timeline bar (with draggable Trim In/Out markers)
        let timeline_bar = UiRect::new(pad, viewport_box.y + viewport_box.h + sc(8), left_w, timeline_h);
        let play_btn = UiRect::new(timeline_bar.x + sc(10), timeline_bar.y + sc(8), sc(56), sc(24));
        let prev_f_btn = UiRect::new(play_btn.x + sc(62), timeline_bar.y + sc(8), sc(34), sc(24));
        let next_f_btn = UiRect::new(prev_f_btn.x + sc(40), timeline_bar.y + sc(8), sc(34), sc(24));
        let scrub_track = UiRect::new(next_f_btn.x + sc(44), timeline_bar.y + sc(12), (left_w - sc(252)).max(sc(80)), sc(16));

        // Right inspector rail
        let rx = pad * 2 + left_w;
        let rail_box = UiRect::new(rx, body_y, rail_w, body_h);
        let ix = rx + sc(12);
        let iw = rail_w - sc(24);
        let mut cy = body_y + sc(10);

        let card_h = sc(if simple_mode { 52 } else { 42 });
        let card_sub = UiRect::new(ix, cy, iw - sc(50), card_h);
        let cam_btn = UiRect::new(ix + iw - sc(44), cy + (card_h - sc(28)) / 2, sc(44), sc(28));
        cy += card_h + sc(6);
        let card_bg = UiRect::new(ix, cy, iw, card_h);
        cy += card_h + sc(6);
        let card_cp = UiRect::new(ix, cy, iw - sc(74), sc(40));
        let grab_f0_btn = UiRect::new(ix + iw - sc(68), cy + sc(4), sc(68), sc(32));
        cy += sc(46);

        // 5 Starter Studio Background Swatch Buttons
        let sw_gap = sc(6);
        let sw_w = (iw - sw_gap * 4) / 5;
        let mut swatch_btns = [UiRect::default(); 5];
        for (i, slot) in swatch_btns.iter_mut().enumerate() {
            *slot = UiRect::new(ix + (i as i32) * (sw_w + sw_gap), cy, sw_w, sc(if simple_mode { 26 } else { 20 }));
        }
        cy += sc(if simple_mode { 32 } else { 26 });

        // One-Click AUTO-MATCH SCENE button
        let auto_match_btn = UiRect::new(ix, cy, iw, sc(if simple_mode { 34 } else { 28 }));
        cy += sc(if simple_mode { 40 } else { 34 });

        let mut simple_sliders = [UiRect::default(); 3];
        let mut pro_sliders = [UiRect::default(); 12];
        let (kind_btns, matte_btn, codec_btn, res_btn, export_preset_btn, voice_master_btn, card_out, save_hcut_btn, load_hcut_btn);

        if simple_mode {
            for slot in &mut simple_sliders {
                *slot = UiRect::new(ix, cy, iw, sc(36));
                cy += sc(40);
            }
            cy += sc(4);
            let half = (iw - sc(6)) / 2;
            export_preset_btn = UiRect::new(ix, cy, half, sc(28));
            voice_master_btn = UiRect::new(ix + half + sc(6), cy, iw - half - sc(6), sc(28));
            cy += sc(34);
            let kw = (iw - sc(12)) / 3;
            kind_btns = [
                UiRect::new(ix, cy, kw, sc(26)),
                UiRect::new(ix + kw + sc(6), cy, kw, sc(26)),
                UiRect::new(ix + (kw + sc(6)) * 2, cy, iw - (kw + sc(6)) * 2, sc(26)),
            ];
            cy += sc(32);
            card_out = UiRect::new(ix, cy, iw, sc(32));
            cy += sc(38);
            matte_btn = UiRect::default();
            codec_btn = UiRect::default();
            res_btn = UiRect::default();
            save_hcut_btn = UiRect::new(ix, cy, half, sc(24));
            load_hcut_btn = UiRect::new(ix + half + sc(6), cy, iw - half - sc(6), sc(24));
        } else {
            let kw = (iw - sc(12)) / 3;
            kind_btns = [
                UiRect::new(ix, cy, kw, sc(24)),
                UiRect::new(ix + kw + sc(6), cy, kw, sc(24)),
                UiRect::new(ix + (kw + sc(6)) * 2, cy, iw - (kw + sc(6)) * 2, sc(24)),
            ];
            cy += sc(28);
            let ew = (iw - sc(12)) / 3;
            matte_btn = UiRect::new(ix, cy, ew + sc(8), sc(24));
            codec_btn = UiRect::new(ix + ew + sc(14), cy, ew + sc(8), sc(24));
            res_btn = UiRect::new(ix + (ew + sc(14)) * 2, cy, iw - (ew + sc(14)) * 2, sc(24));
            cy += sc(28);
            let half = (iw - sc(6)) / 2;
            export_preset_btn = UiRect::new(ix, cy, half, sc(24));
            voice_master_btn = UiRect::new(ix + half + sc(6), cy, iw - half - sc(6), sc(24));
            cy += sc(28);
            let rem_h = (body_y + body_h - cy - sc(58)).max(sc(180));
            let row_h = (rem_h / 12).clamp(sc(16), sc(26));
            for slot in &mut pro_sliders {
                *slot = UiRect::new(ix, cy, iw, row_h - sc(1));
                cy += row_h;
            }
            cy += sc(4);
            card_out = UiRect::new(ix, cy, iw - sc(98), sc(26));
            save_hcut_btn = UiRect::new(ix + iw - sc(92), cy, sc(44), sc(26));
            load_hcut_btn = UiRect::new(ix + iw - sc(44), cy, sc(44), sc(26));
        }

        // Bottom dock
        let dock = UiRect::new(0, h - dock_h, w, dock_h);
        let open_out_btn = UiRect::new(w - pad - sc(92), dock.y + sc(13), sc(92), sc(34));
        let demo_btn = UiRect::new(open_out_btn.x - sc(98), dock.y + sc(13), sc(92), sc(34));
        let cancel_btn = UiRect::new(demo_btn.x - sc(82), dock.y + sc(13), sc(76), sc(34));
        let encode_btn = UiRect::new(cancel_btn.x - sc(150), dock.y + sc(13), sc(142), sc(34));
        let progress_bar = UiRect::new(pad, dock.y + sc(34), (encode_btn.x - pad - sc(16)).max(sc(120)), sc(12));

        Self {
            win_w: w, win_h: h, simple_mode,
            header: UiRect::new(0, 0, w, header_h),
            mode_simple_btn, mode_pro_btn, install_models_btn,
            preset_rects, help_btn, audit_btn, bench_btn,
            view_btns, brush_btn, grid_btn, reset_frame_btn,
            viewport_box, canvas_rect, compass_cx, compass_cy, compass_r,
            timeline_bar, play_btn, prev_f_btn, next_f_btn, scrub_track,
            rail_box, card_sub, cam_btn, card_bg, card_cp, grab_f0_btn,
            swatch_btns, auto_match_btn, card_out,
            kind_btns, matte_btn, codec_btn, res_btn, export_preset_btn, voice_master_btn,
            save_hcut_btn, load_hcut_btn, simple_sliders, pro_sliders,
            dock, progress_bar, encode_btn, cancel_btn, demo_btn, open_out_btn,
        }
    }
}

pub struct StudioHudSnapshot<'a> {
    pub cfg: &'a CutoutConfig,
    pub hw: &'a CutoutHardwareAudit,
    pub preview: &'a PreviewFrameResult,
    pub view_mode: u8,
    pub wipe_x: f32,
    pub show_grid: bool,
    pub show_help: bool,
    pub brush_mode: i8, // 0=off, 2=force FG, -2=exclude BG
    pub playing: bool,
    pub live_webcam: bool,
    pub time_s: f64,
    pub duration_s: f64,
    pub encoding: bool,
    pub encode_frac: f32,
    pub status_line: &'a str,
    pub hover_slider: Option<SliderId>,
}

/// Renders the full Studio v1.6 antialiased Dark-HUD frame into a top-down BGRA32 buffer.
pub fn paint_studio_hud_pixels(buf: &mut [u8], w: usize, h: usize, lay: &StudioLayout, snap: &StudioHudSnapshot<'_>) {
    if buf.len() < w * h * 4 {
        return;
    }
    fill_rect(buf, w, h, UiRect::new(0, 0, w as i32, h as i32), COL_BG, 1.0);

    // Header & dock
    fill_rect(buf, w, h, lay.header, COL_CARD, 1.0);
    fill_rect(buf, w, h, UiRect::new(0, lay.header.h - 1, w as i32, 1), COL_BORDER, 1.0);
    fill_rect(buf, w, h, lay.dock, COL_CARD, 1.0);
    fill_rect(buf, w, h, UiRect::new(0, lay.dock.y, w as i32, 1), COL_BORDER, 1.0);

    // Simple / Pro segmented switch
    fill_round_rect(buf, w, h, lay.mode_simple_btn, 6, if lay.simple_mode { COL_ACCENT_DARK } else { COL_CTRL }, 1.0);
    stroke_round_rect(buf, w, h, lay.mode_simple_btn, 6, if lay.simple_mode { COL_ACCENT } else { COL_BORDER });
    fill_round_rect(buf, w, h, lay.mode_pro_btn, 6, if !lay.simple_mode { COL_ACCENT_DARK } else { COL_CTRL }, 1.0);
    stroke_round_rect(buf, w, h, lay.mode_pro_btn, 6, if !lay.simple_mode { COL_ACCENT } else { COL_BORDER });

    let ai_missing = snap.hw.models.rvm_onnx.is_none() || snap.hw.models.depth_onnx.is_none();
    if ai_missing {
        fill_round_rect(buf, w, h, lay.install_models_btn, 6, 0x1E293B, 1.0);
        stroke_round_rect(buf, w, h, lay.install_models_btn, 6, COL_AMBER);
    }

    // Header presets & tool pills
    for r in &lay.preset_rects {
        if r.x > lay.install_models_btn.x + lay.install_models_btn.w + 8 {
            fill_round_rect(buf, w, h, *r, 6, COL_CTRL, 1.0);
            stroke_round_rect(buf, w, h, *r, 6, COL_BORDER);
        }
    }
    for r in [lay.audit_btn, lay.bench_btn, lay.help_btn] {
        fill_round_rect(buf, w, h, r, 6, COL_CTRL, 1.0);
        stroke_round_rect(buf, w, h, r, 6, COL_BORDER);
    }

    // View toolbar
    for (i, r) in lay.view_btns.iter().enumerate() {
        let active = snap.view_mode as usize == i;
        fill_round_rect(buf, w, h, *r, 6, if active { COL_ACCENT_DARK } else { COL_CARD }, 1.0);
        stroke_round_rect(buf, w, h, *r, 6, if active { COL_ACCENT } else { COL_BORDER });
    }
    let b_col = match snap.brush_mode {
        1 => COL_ACCENT_DARK,
        -1 => 0x451A03,
        2 => 0x064E3B,
        -2 => 0x7F1D1D,
        _ => COL_CARD,
    };
    let b_brd = match snap.brush_mode {
        1 => COL_ACCENT,
        -1 => COL_AMBER,
        2 => COL_GREEN,
        -2 => COL_RED,
        _ => COL_BORDER,
    };
    fill_round_rect(buf, w, h, lay.brush_btn, 6, b_col, 1.0);
    stroke_round_rect(buf, w, h, lay.brush_btn, 6, b_brd);
    fill_round_rect(buf, w, h, lay.grid_btn, 6, if snap.show_grid { COL_ACCENT_DARK } else { COL_CARD }, 1.0);
    stroke_round_rect(buf, w, h, lay.grid_btn, 6, if snap.show_grid { COL_ACCENT } else { COL_BORDER });
    fill_round_rect(buf, w, h, lay.reset_frame_btn, 6, COL_CARD, 1.0);
    stroke_round_rect(buf, w, h, lay.reset_frame_btn, 6, COL_BORDER);

    // Viewport container + live preview
    fill_round_rect(buf, w, h, lay.viewport_box, 10, 0x06080C, 1.0);
    stroke_round_rect(buf, w, h, lay.viewport_box, 10, COL_BORDER);
    if !snap.preview.bgra.is_empty() {
        blit_bgra_scaled(buf, w, h, lay.canvas_rect, &snap.preview.bgra, snap.preview.width, snap.preview.height);
    }
    stroke_round_rect(buf, w, h, lay.canvas_rect, 2, 0x3A4556);

    // Visible 4-corner subject framing handles on canvas
    let c = lay.canvas_rect;
    let hlen = 12;
    for &(cx, cy, dx, dy) in &[
        (c.x + 4, c.y + 4, 1, 1),
        (c.x + c.w - 5, c.y + 4, -1, 1),
        (c.x + 4, c.y + c.h - 5, 1, -1),
        (c.x + c.w - 5, c.y + c.h - 5, -1, -1),
    ] {
        for k in 0..hlen {
            put_px_rgb(buf, w, h, cx + k * dx, cy, COL_ACCENT, 0.72);
            put_px_rgb(buf, w, h, cx, cy + k * dy, COL_ACCENT, 0.72);
        }
    }

    // Rule-of-thirds grid overlay
    if snap.show_grid {
        for f in [1, 2] {
            let gx = c.x + (c.w * f) / 3;
            let gy = c.y + (c.h * f) / 3;
            for y in (c.y..c.y + c.h).step_by(3) {
                put_px_rgb(buf, w, h, gx, y, COL_ACCENT, 0.45);
            }
            for x in (c.x..c.x + c.w).step_by(3) {
                put_px_rgb(buf, w, h, x, gy, if f == 1 { COL_AMBER } else { COL_ACCENT }, 0.45);
            }
        }
    }

    // Wipe handle
    if snap.view_mode == 1 {
        let wx = c.x + (snap.wipe_x.clamp(0.05, 0.95) * c.w as f32).round() as i32;
        let wy = c.y + c.h / 2;
        fill_circle(buf, w, h, wx, wy, 11, COL_ACCENT, 0.95);
        stroke_circle(buf, w, h, wx, wy, 11, COL_TEXT);
    }

    // Interactive Light Compass
    if !lay.simple_mode || snap.cfg.optical.key_dir_override.is_some() {
        fill_circle(buf, w, h, lay.compass_cx, lay.compass_cy, lay.compass_r, COL_CARD, 0.76);
        stroke_circle(buf, w, h, lay.compass_cx, lay.compass_cy, lay.compass_r, if snap.cfg.optical.key_dir_override.is_some() { COL_AMBER } else { COL_ACCENT });
        let kd = snap.preview.key_dir;
        let ex = lay.compass_cx + (kd[0] * (lay.compass_r - 6) as f32).round() as i32;
        let ey = lay.compass_cy + (kd[1] * (lay.compass_r - 6) as f32).round() as i32;
        draw_line(buf, w, h, lay.compass_cx, lay.compass_cy, ex, ey, if snap.cfg.optical.key_dir_override.is_some() { COL_AMBER } else { COL_ACCENT });
        fill_circle(buf, w, h, ex, ey, 3, COL_TEXT, 1.0);
    }

    // Timeline bar + Trim [In/Out] highlight
    fill_round_rect(buf, w, h, lay.timeline_bar, 8, COL_CARD, 1.0);
    stroke_round_rect(buf, w, h, lay.timeline_bar, 8, COL_BORDER);
    for r in [lay.play_btn, lay.prev_f_btn, lay.next_f_btn] {
        fill_round_rect(buf, w, h, r, 5, COL_CTRL, 1.0);
        stroke_round_rect(buf, w, h, r, 5, COL_BORDER);
    }
    let tr = lay.scrub_track;
    let ty = tr.y + tr.h / 2 - 2;
    fill_round_rect(buf, w, h, UiRect::new(tr.x, ty, tr.w, 5), 2, COL_CTRL, 1.0);
    let dur = snap.duration_s.max(0.1);
    let in_f = (snap.cfg.trim_in_s / dur).clamp(0.0, 0.99) as f32;
    let out_f = (snap.cfg.trim_out_s.unwrap_or(dur) / dur).clamp(in_f as f64 + 0.01, 1.0) as f32;
    let in_x = tr.x + (in_f * tr.w as f32).round() as i32;
    let out_x = tr.x + (out_f * tr.w as f32).round() as i32;
    fill_round_rect(buf, w, h, UiRect::new(in_x, ty - 1, (out_x - in_x).max(4), 7), 2, COL_ACCENT_DARK, 0.9);
    let t_frac = (snap.time_s / dur).clamp(0.0, 1.0) as f32;
    let play_x = tr.x + (t_frac * tr.w as f32).round() as i32;
    fill_rect(buf, w, h, UiRect::new(in_x, ty - 4, 3, 13), COL_GREEN, 1.0);
    fill_rect(buf, w, h, UiRect::new(out_x - 2, ty - 4, 3, 13), COL_AMBER, 1.0);
    fill_circle(buf, w, h, play_x, ty + 2, 6, COL_TEXT, 1.0);

    // Right inspector rail
    fill_round_rect(buf, w, h, lay.rail_box, 10, COL_CARD, 1.0);
    stroke_round_rect(buf, w, h, lay.rail_box, 10, COL_BORDER);
    for (r, active) in [
        (lay.card_sub, snap.cfg.subject_path.is_some()),
        (lay.card_bg, snap.cfg.bg_path.is_some() || snap.cfg.starter_bg.is_some()),
        (lay.card_cp, snap.cfg.clean_plate_path.is_some() || snap.cfg.clean_plate_from_frame0),
    ] {
        fill_round_rect(buf, w, h, r, 7, COL_CTRL, 1.0);
        stroke_round_rect(buf, w, h, r, 7, if active { COL_GREEN } else { COL_BORDER });
    }
    // Live 80x45 thumbnails inside Subject & BG cards in Simple Mode (DPI-scaled)
    if lay.simple_mode {
        let tw = (((lay.card_sub.h as f32) / 52.0) * 70.0).round() as i32;
        if !snap.preview.subject_thumb_bgra.is_empty() {
            let tr_sub = UiRect::new(lay.card_sub.x + 6, lay.card_sub.y + 6, tw, (lay.card_sub.h - 12).max(20));
            blit_bgra_scaled(buf, w, h, tr_sub, &snap.preview.subject_thumb_bgra, 80, 45);
            stroke_round_rect(buf, w, h, tr_sub, 2, COL_BORDER);
        }
        if !snap.preview.bg_thumb_bgra.is_empty() {
            let tr_bg = UiRect::new(lay.card_bg.x + 6, lay.card_bg.y + 6, tw, (lay.card_bg.h - 12).max(20));
            blit_bgra_scaled(buf, w, h, tr_bg, &snap.preview.bg_thumb_bgra, 80, 45);
            stroke_round_rect(buf, w, h, tr_bg, 2, COL_BORDER);
        }
    }
    fill_round_rect(buf, w, h, lay.cam_btn, 6, if snap.live_webcam { 0x065F46 } else { COL_CTRL }, 1.0);
    stroke_round_rect(buf, w, h, lay.cam_btn, 6, if snap.live_webcam { COL_GREEN } else { COL_ACCENT });
    fill_round_rect(buf, w, h, lay.grab_f0_btn, 6, COL_ACCENT_DARK, 1.0);
    stroke_round_rect(buf, w, h, lay.grab_f0_btn, 6, COL_ACCENT);

    // 5 Starter Studio Background Swatches
    for (i, r) in lay.swatch_btns.iter().enumerate() {
        let sel = snap.cfg.starter_bg == Some(CutoutStarterBg::ALL[i]);
        fill_round_rect(buf, w, h, *r, 5, STARTER_SWATCH_COLS[i], 1.0);
        stroke_round_rect(buf, w, h, *r, 5, if sel { COL_TEXT } else { COL_BORDER });
    }

    // One-Click AUTO-MATCH SCENE button
    fill_round_rect(buf, w, h, lay.auto_match_btn, 7, 0x065F46, 1.0);
    stroke_round_rect(buf, w, h, lay.auto_match_btn, 7, COL_GREEN);

    // Layer mode pills + Export preset + Voice master
    let modes = [CutoutBgKind::Picture3Layer, CutoutBgKind::Picture2Layer, CutoutBgKind::Video2Layer];
    for (i, r) in lay.kind_btns.iter().enumerate() {
        let active = snap.cfg.bg_kind == modes[i];
        fill_round_rect(buf, w, h, *r, 5, if active { COL_ACCENT_DARK } else { COL_CTRL }, 1.0);
        stroke_round_rect(buf, w, h, *r, 5, if active { COL_ACCENT } else { COL_BORDER });
    }
    fill_round_rect(buf, w, h, lay.export_preset_btn, 5, COL_CTRL, 1.0);
    stroke_round_rect(buf, w, h, lay.export_preset_btn, 5, COL_ACCENT);
    fill_round_rect(buf, w, h, lay.voice_master_btn, 5, if snap.cfg.master_voice_lufs { 0x064E3B } else { COL_CTRL }, 1.0);
    stroke_round_rect(buf, w, h, lay.voice_master_btn, 5, if snap.cfg.master_voice_lufs { COL_GREEN } else { COL_BORDER });

    if !lay.simple_mode {
        for r in [lay.matte_btn, lay.codec_btn, lay.res_btn] {
            fill_round_rect(buf, w, h, r, 5, COL_CTRL, 1.0);
            stroke_round_rect(buf, w, h, r, 5, COL_BORDER);
        }
    }
    fill_round_rect(buf, w, h, lay.card_out, 5, COL_CTRL, 1.0);
    stroke_round_rect(buf, w, h, lay.card_out, 5, COL_BORDER);
    for r in [lay.save_hcut_btn, lay.load_hcut_btn] {
        fill_round_rect(buf, w, h, r, 5, COL_CTRL, 1.0);
        stroke_round_rect(buf, w, h, r, 5, COL_BORDER);
    }

    // Sliders (3 friendly in Simple, 12 full in Pro)
    if lay.simple_mode {
        for (i, sid) in SIMPLE_SLIDERS.iter().enumerate() {
            let sr = lay.simple_sliders[i];
            let val = sid.get_norm(snap.cfg);
            let hov = snap.hover_slider == Some(*sid);
            if hov {
                fill_round_rect(buf, w, h, sr, 5, COL_CTRL_HOV, 0.45);
            }
            let ty = sr.y + sr.h - 9;
            fill_round_rect(buf, w, h, UiRect::new(sr.x, ty, sr.w, 6), 3, 0x0B0F14, 1.0);
            let fw = (val * sr.w as f32).round() as i32;
            fill_round_rect(buf, w, h, UiRect::new(sr.x, ty, fw.max(4), 6), 3, COL_ACCENT, 1.0);
            fill_circle(buf, w, h, sr.x + fw, ty + 3, if hov { 7 } else { 6 }, COL_TEXT, 1.0);
        }
    } else {
        for (i, sid) in PRO_SLIDERS.iter().enumerate() {
            let sr = lay.pro_sliders[i];
            let val = sid.get_norm(snap.cfg);
            let hov = snap.hover_slider == Some(*sid);
            if hov {
                fill_round_rect(buf, w, h, sr, 4, COL_CTRL_HOV, 0.45);
            }
            let ty = sr.y + sr.h - 6;
            fill_round_rect(buf, w, h, UiRect::new(sr.x, ty, sr.w, 4), 2, 0x0B0F14, 1.0);
            let fw = (val * sr.w as f32).round() as i32;
            fill_round_rect(buf, w, h, UiRect::new(sr.x, ty, fw.max(3), 4), 2, COL_ACCENT, 1.0);
            fill_circle(buf, w, h, sr.x + fw, ty + 2, if hov { 5 } else { 4 }, COL_TEXT, 1.0);
        }
    }

    // Bottom dock
    fill_round_rect(buf, w, h, lay.progress_bar, 5, COL_BG, 1.0);
    stroke_round_rect(buf, w, h, lay.progress_bar, 5, COL_BORDER);
    let pw = (snap.encode_frac.clamp(0.0, 1.0) * lay.progress_bar.w as f32).round() as i32;
    if pw > 2 {
        fill_round_rect(buf, w, h, UiRect::new(lay.progress_bar.x, lay.progress_bar.y, pw, lay.progress_bar.h), 5, if snap.encoding { COL_ACCENT } else { COL_GREEN }, 1.0);
    }
    fill_round_rect(buf, w, h, lay.encode_btn, 7, if snap.encoding { 0x1E3A5F } else { COL_ACCENT_DARK }, 1.0);
    stroke_round_rect(buf, w, h, lay.encode_btn, 7, COL_ACCENT);
    fill_round_rect(buf, w, h, lay.cancel_btn, 7, if snap.encoding { 0x7F1D1D } else { COL_CTRL }, 1.0);
    stroke_round_rect(buf, w, h, lay.cancel_btn, 7, if snap.encoding { COL_RED } else { COL_BORDER });
    fill_round_rect(buf, w, h, lay.demo_btn, 7, COL_CTRL, 1.0);
    stroke_round_rect(buf, w, h, lay.demo_btn, 7, COL_BORDER);
    fill_round_rect(buf, w, h, lay.open_out_btn, 7, COL_CTRL, 1.0);
    stroke_round_rect(buf, w, h, lay.open_out_btn, 7, COL_BORDER);

    // Optional Shortcut Help Overlay modal (DPI-scaled)
    if snap.show_help {
        let sc_f = (lay.header.h as f32 / 48.0).clamp(1.0, 2.5);
        let mw = (w as i32 / 2).max((380.0 * sc_f).round() as i32).min(w as i32 - 24);
        let mh = (290.0 * sc_f).round() as i32;
        let modal = UiRect::new((w as i32 - mw) / 2, (h as i32 - mh) / 2, mw, mh);
        fill_round_rect(buf, w, h, UiRect::new(0, 0, w as i32, h as i32), 0, 0x000000, 0.55);
        fill_round_rect(buf, w, h, modal, (12.0 * sc_f).round() as i32, COL_CARD, 0.98);
        stroke_round_rect(buf, w, h, modal, (12.0 * sc_f).round() as i32, COL_ACCENT);
    }
}

/// Renders a headless HUD smoke frame in Simple or Pro mode at any DPI scale.
pub fn render_studio_hud_smoke_frame_mode(w: usize, h: usize, simple_mode: bool, dpi_scale: f32) -> Vec<u8> {
    let mut cfg = CutoutConfig::default();
    cfg.starter_bg = Some(CutoutStarterBg::SunlitLoft);
    let hw = probe_cutout_hardware();
    let mut sess = PreviewSession::new(384, 216);
    let prev = sess.render_view(&cfg, 0.0, 1, 0.5);
    let lay = StudioLayout::compute_mode(w as i32, h as i32, simple_mode, dpi_scale);
    let mut buf = vec![0u8; w * h * 4];
    let snap = StudioHudSnapshot {
        cfg: &cfg,
        hw: &hw,
        preview: &prev,
        view_mode: 1,
        wipe_x: 0.5,
        show_grid: true,
        show_help: false,
        brush_mode: 0,
        playing: false,
        live_webcam: false,
        time_s: 1.5,
        duration_s: 10.0,
        encoding: false,
        encode_frac: 0.65,
        status_line: "Smoke OK",
        hover_slider: Some(SliderId::LightWrap),
    };
    paint_studio_hud_pixels(&mut buf, w, h, &lay, &snap);
    buf
}

/// Backwards-compatible smoke renderer helper.
pub fn render_studio_hud_smoke_frame(w: usize, h: usize) -> Vec<u8> {
    render_studio_hud_smoke_frame_mode(w, h, true, 1.0)
}

fn short_name(p: &Option<PathBuf>, fallback: &str) -> String {
    p.as_ref()
        .and_then(|x| x.file_name())
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| fallback.to_string())
}

// ============================================================================
// Native Win32 Dark-HUD Window Loop
// ============================================================================

#[cfg(windows)]
mod win_studio {
    use super::*;
    use std::ffi::c_void;
    use std::process::ExitCode;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::{self, JoinHandle};
    use std::time::Instant;

    use stackc::ide_win32::{to_wide, UpdateWindow, HWND, LPARAM, LRESULT, MSG, WNDCLASSEXW, WPARAM};
    use crate::hyper_cutout_encode::{
        probe_video_meta, run_cutout_benchmark, run_cutout_encode_cancelable,
    };
    use crate::hyper_cutout_media_win::install_cutout_models;

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WM_CREATE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_PAINT: u32 = 0x000F;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_TIMER: u32 = 0x0113;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_RBUTTONDOWN: u32 = 0x0204;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_GETMINMAXINFO: u32 = 0x0024;
    const WM_DROPFILES: u32 = 0x0233;
    const WM_DPICHANGED: u32 = 0x02E0;
    const WM_APP_PREVIEW: u32 = 0x8010;
    const WM_APP_STATUS: u32 = 0x8011;
    const WM_APP_ENCODE_DONE: u32 = 0x8012;
    const WM_APP_AUTO_MATCH: u32 = 0x8013;
    const WM_APP_MODELS_DONE: u32 = 0x8014;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;
    const SRCCOPY: u32 = 0x00CC_0020;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;

    #[repr(C)]
    struct PaintStruct { hdc: *mut c_void, f_erase: i32, rc_paint: [i32; 4], f_restore: i32, f_inc: i32, rgb: [u8; 32] }
    #[repr(C)]
    struct RectW { left: i32, top: i32, right: i32, bottom: i32 }
    #[repr(C)]
    struct PointW { x: i32, y: i32 }
    #[repr(C)]
    struct MinMaxInfo {
        reserved: PointW,
        max_size: PointW,
        max_position: PointW,
        min_track_size: PointW,
        max_track_size: PointW,
    }
    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32, bi_width: i32, bi_height: i32, bi_planes: u16, bi_bit_count: u16,
        bi_compression: u32, bi_size_image: u32, bi_x_pels: i32, bi_y_pels: i32,
        bi_clr_used: u32, bi_clr_important: u32,
    }
    #[repr(C)]
    struct BitmapInfo { hdr: BitmapInfoHeader, colors: [u32; 1] }
    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32, hwnd_owner: HWND, h_instance: *mut c_void, lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16, n_max_cust_filter: u32, n_filter_index: u32,
        lpstr_file: *mut u16, n_max_file: u32, lpstr_file_title: *mut u16, n_max_file_title: u32,
        lpstr_initial_dir: *const u16, lpstr_title: *const u16, flags: u32,
        n_file_offset: u16, n_file_extension: u16, lpstr_def_ext: *const u16,
        l_cust_data: usize, lpfn_hook: *const c_void, lp_template_name: *const u16,
        pv_reserved: *mut c_void, dw_reserved: u32, flags_ex: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }
    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(ex: u32, cls: *const u16, name: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: HWND, menu: *mut c_void, inst: *mut c_void, param: *mut c_void) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn ShowWindow(hwnd: HWND, cmd: i32) -> i32;
        fn GetMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const MSG) -> i32;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostQuitMessage(code: i32);
        fn PostMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> i32;
        fn InvalidateRect(hwnd: HWND, rect: *const RectW, erase: i32) -> i32;
        fn BeginPaint(hwnd: HWND, ps: *mut PaintStruct) -> *mut c_void;
        fn EndPaint(hwnd: HWND, ps: *const PaintStruct) -> i32;
        fn GetClientRect(hwnd: HWND, r: *mut RectW) -> i32;
        fn LoadCursorW(inst: *mut c_void, name: *const u16) -> *mut c_void;
        fn LoadIconW(inst: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetCapture(hwnd: HWND) -> HWND;
        fn ReleaseCapture() -> i32;
        fn SetTimer(hwnd: HWND, id: usize, elapse: u32, func: *const c_void) -> usize;
        fn KillTimer(hwnd: HWND, id: usize) -> i32;
        fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        fn DrawTextW(hdc: *mut c_void, txt: *const u16, len: i32, rect: *mut RectW, fmt: u32) -> i32;
        fn GetKeyState(vk: i32) -> i16;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        fn DeleteDC(hdc: *mut c_void) -> i32;
        fn CreateDIBSection(hdc: *mut c_void, bmi: *const BitmapInfo, usage: u32, bits: *mut *mut u8, sec: *mut c_void, off: u32) -> *mut c_void;
        fn SelectObject(hdc: *mut c_void, obj: *mut c_void) -> *mut c_void;
        fn DeleteObject(obj: *mut c_void) -> i32;
        fn BitBlt(dst: *mut c_void, x: i32, y: i32, w: i32, h: i32, src: *mut c_void, sx: i32, sy: i32, rop: u32) -> i32;
        fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
        fn SetTextColor(hdc: *mut c_void, col: u32) -> u32;
        fn CreateFontW(h: i32, w: i32, esc: i32, ori: i32, wt: i32, it: u32, ul: u32, so: u32, cs: u32, op: u32, cp: u32, q: u32, pf: u32, face: *const u16) -> *mut c_void;
    }
    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: HWND, accept: i32);
        fn DragQueryFileW(hdrop: *mut c_void, idx: u32, buf: *mut u16, cch: u32) -> u32;
        fn DragQueryPoint(hdrop: *mut c_void, pt: *mut PointW) -> i32;
        fn DragFinish(hdrop: *mut c_void);
        fn ShellExecuteW(hwnd: isize, op: *const u16, file: *const u16, params: *const u16, dir: *const u16, show: i32) -> isize;
    }
    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(ofn: *mut OpenFileNameW) -> i32;
        fn GetSaveFileNameW(ofn: *mut OpenFileNameW) -> i32;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DragMode {
        None,
        Slider(SliderId),
        Wipe,
        Scrub,
        TrimIn,
        TrimOut,
        Brush,
        SubjectPan,
        Compass,
    }

    struct PreviewJob {
        cfg: CutoutConfig,
        time_s: f64,
        view_mode: u8,
        wipe_x: f32,
        grab_f0: bool,
        auto_match: bool,
        live_webcam: bool,
        shutdown: bool,
    }

    struct PreviewDone {
        frame: PreviewFrameResult,
        grab_msg: Option<String>,
        auto_cfg: Option<CutoutConfig>,
    }

    struct AppState {
        cfg: CutoutConfig,
        history: CutoutHistory,
        last_encoded_path: Option<PathBuf>,
        hw: CutoutHardwareAudit,
        preview: PreviewFrameResult,
        simple_mode: bool,
        view_mode: u8,
        wipe_x: f32,
        show_grid: bool,
        show_help: bool,
        brush_mode: i8,
        playing: bool,
        live_webcam: bool,
        last_tick: Instant,
        time_s: f64,
        duration_s: f64,
        src_fps: f64,
        dpi: u32,
        encoding: bool,
        installing_models: bool,
        encode_frac: f32,
        cancel_flag: Arc<AtomicBool>,
        encode_thr: Option<JoinHandle<()>>,
        status_line: String,
        hover_slider: Option<SliderId>,
        drag: DragMode,
        drag_start_x: i32,
        drag_start_y: i32,
        drag_orig_ox: f32,
        drag_orig_oy: f32,
        preview_req: Arc<(Mutex<Option<PreviewJob>>, Condvar)>,
        preview_hwnd_slot: Arc<Mutex<usize>>,
        preview_thr: Option<JoinHandle<()>>,
        back_dc: *mut c_void,
        back_bmp: *mut c_void,
        back_old_bmp: *mut c_void,
        back_bits: *mut u8,
        back_w: i32,
        back_h: i32,
        font_title: *mut c_void,
        font_body: *mut c_void,
        font_small: *mut c_void,
    }

    unsafe impl Send for AppState {}

    static APP: Mutex<Option<AppState>> = Mutex::new(None);
    static PENDING_STATUS: Mutex<Option<(String, f32)>> = Mutex::new(None);
    static PENDING_ENCODE_DONE: Mutex<Option<(String, f32, Option<PathBuf>)>> = Mutex::new(None);
    static PENDING_MODELS_DONE: Mutex<Option<(String, f32)>> = Mutex::new(None);
    static PENDING_PREVIEW: Mutex<Option<PreviewDone>> = Mutex::new(None);
    static DWM_SET_ATTR: OnceLock<usize> = OnceLock::new();
    static USER32_GET_DPI_WIN: OnceLock<usize> = OnceLock::new();
    static USER32_GET_DPI_SYS: OnceLock<usize> = OnceLock::new();

    #[inline]
    fn rgb_to_colorref(rgb: u32) -> u32 {
        let r = (rgb >> 16) & 0xFF;
        let g = (rgb >> 8) & 0xFF;
        let b = rgb & 0xFF;
        (b << 16) | (g << 8) | r
    }

    unsafe fn enable_dark_titlebar(hwnd: HWND) {
        let addr = *DWM_SET_ATTR.get_or_init(|| {
            let h = stackc::deep_hw::load_system_dll_a(b"dwmapi.dll\0");
            if h == 0 { return 0; }
            GetProcAddress(h, b"DwmSetWindowAttribute\0".as_ptr()) as usize
        });
        if addr == 0 { return; }
        let p = addr as *const c_void;
        type FnDwm = unsafe extern "system" fn(HWND, u32, *const i32, u32) -> i32;
        // SAFETY: `ptr` is non-null cached `DwmSetWindowAttribute` from System32 `dwmapi.dll`.
        let f: FnDwm = std::mem::transmute_copy(&p);
        let on: i32 = 1;
        let _ = f(hwnd, 20, &on, 4);
    }

    #[inline]
    unsafe fn enable_dpi_v2() {
        stackc::ide_win32::enable_per_monitor_dpi_v2();
    }

    unsafe fn query_window_dpi(hwnd: HWND) -> u32 {
        let addr = *USER32_GET_DPI_WIN.get_or_init(|| {
            let h = stackc::deep_hw::load_system_dll_a(b"user32.dll\0");
            if h == 0 { return 0; }
            GetProcAddress(h, b"GetDpiForWindow\0".as_ptr()) as usize
        });
        if addr == 0 || hwnd.is_null() { return 96; }
        let p = addr as *const c_void;
        type FnGetDpi = unsafe extern "system" fn(HWND) -> u32;
        // SAFETY: `p` is non-null cached `GetDpiForWindow` from System32 `user32.dll`.
        let f: FnGetDpi = std::mem::transmute_copy(&p);
        f(hwnd).clamp(96, 240)
    }

    unsafe fn rebuild_fonts(st: &mut AppState) {
        if !st.font_title.is_null() { DeleteObject(st.font_title); }
        if !st.font_body.is_null() { DeleteObject(st.font_body); }
        if !st.font_small.is_null() { DeleteObject(st.font_small); }
        let sc = (st.dpi as f32 / 96.0).clamp(1.0, 2.5);
        let face = to_wide("Segoe UI");
        st.font_title = CreateFontW((-16.0 * sc).round() as i32, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
        st.font_body = CreateFontW((-13.0 * sc).round() as i32, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
        st.font_small = CreateFontW((-11.5 * sc).round() as i32, 0, 0, 0, 500, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
    }

    fn request_preview_async(st: &AppState, grab_f0: bool, auto_match: bool) {
        let (lock, cv) = &*st.preview_req;
        if let Ok(mut slot) = lock.lock() {
            let keep_grab = grab_f0 || slot.as_ref().map(|j| j.grab_f0).unwrap_or(false);
            let keep_auto = auto_match || slot.as_ref().map(|j| j.auto_match).unwrap_or(false);
            *slot = Some(PreviewJob {
                cfg: st.cfg.clone(),
                time_s: st.time_s,
                view_mode: st.view_mode,
                wipe_x: st.wipe_x,
                grab_f0: keep_grab,
                auto_match: keep_auto,
                live_webcam: st.live_webcam,
                shutdown: false,
            });
            cv.notify_one();
        }
    }

    fn spawn_preview_worker(
        mut sess: PreviewSession,
        req: Arc<(Mutex<Option<PreviewJob>>, Condvar)>,
        hwnd_slot: Arc<Mutex<usize>>,
    ) -> JoinHandle<()> {
        thread::spawn(move || loop {
            let job = {
                let (lock, cv) = &*req;
                let Ok(mut guard) = lock.lock() else { break; };
                while guard.is_none() {
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                guard.take()
            };
            let Some(mut job) = job else { continue; };
            if job.shutdown {
                break;
            }
            let mut grab_msg = None;
            let mut auto_cfg = None;
            if job.live_webcam != sess.is_live_webcam() {
                match sess.set_live_webcam(job.live_webcam) {
                    Ok(m) => { if grab_msg.is_none() { grab_msg = Some(m); } }
                    Err(e) => { grab_msg = Some(format!("Cam unavailable: {e}")); }
                }
            }
            if job.grab_f0 {
                grab_msg = Some(match sess.capture_clean_plate_from_frame0(&job.cfg) {
                    Ok(m) => m,
                    Err(e) => format!("Grab F0 err: {e}"),
                });
            }
            if job.auto_match {
                let msg = sess.run_auto_match(&mut job.cfg);
                grab_msg = Some(msg);
                auto_cfg = Some(job.cfg.clone());
            }
            let frame = sess.render_view(&job.cfg, job.time_s, job.view_mode, job.wipe_x);
            if let Ok(mut done) = PENDING_PREVIEW.lock() {
                *done = Some(PreviewDone { frame, grab_msg, auto_cfg });
            }
            let h_num = hwnd_slot.lock().map(|g| *g).unwrap_or(0);
            if h_num != 0 {
                unsafe {
                    PostMessageW(
                        h_num as HWND,
                        if job.auto_match { WM_APP_AUTO_MATCH } else { WM_APP_PREVIEW },
                        0,
                        0,
                    );
                }
            }
        })
    }

    unsafe fn query_system_dpi() -> u32 {
        let addr = *USER32_GET_DPI_SYS.get_or_init(|| {
            let h = stackc::deep_hw::load_system_dll_a(b"user32.dll\0");
            if h == 0 { return 0; }
            GetProcAddress(h, b"GetDpiForSystem\0".as_ptr()) as usize
        });
        if addr == 0 { return 96; }
        let p = addr as *const c_void;
        type FnGetDpiSys = unsafe extern "system" fn() -> u32;
        // SAFETY: `p` is non-null cached `GetDpiForSystem` from System32 `user32.dll`.
        let f: FnGetDpiSys = std::mem::transmute_copy(&p);
        f().clamp(96, 240)
    }

    unsafe fn draw_txt(dc: *mut c_void, font: *mut c_void, r: UiRect, text: &str, rgb: u32, fmt: u32) {
        let prev = SelectObject(dc, font);
        SetTextColor(dc, rgb_to_colorref(rgb));
        let mut rw = RectW { left: r.x, top: r.y, right: r.x + r.w, bottom: r.y + r.h };
        let wt = to_wide(text);
        DrawTextW(dc, wt.as_ptr(), (wt.len().saturating_sub(1)) as i32, &mut rw, fmt | 0x0000_0020 | 0x0000_8000);
        if !prev.is_null() {
            SelectObject(dc, prev);
        }
    }

    unsafe fn ensure_backbuf(st: &mut AppState, hdc: *mut c_void, w: i32, h: i32) {
        let ew = w.max(64);
        let eh = h.max(64);
        if st.back_w == ew && st.back_h == eh && !st.back_dc.is_null() && !st.back_bits.is_null() {
            return;
        }
        if !st.back_dc.is_null() && !st.back_old_bmp.is_null() {
            SelectObject(st.back_dc, st.back_old_bmp);
            st.back_old_bmp = null_mut();
        }
        if !st.back_bmp.is_null() { DeleteObject(st.back_bmp); st.back_bmp = null_mut(); }
        if !st.back_dc.is_null() { DeleteDC(st.back_dc); st.back_dc = null_mut(); }
        let dc = CreateCompatibleDC(hdc);
        let bi = BitmapInfo {
            hdr: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: ew, bi_height: -eh, bi_planes: 1, bi_bit_count: 32,
                bi_compression: 0, bi_size_image: 0, bi_x_pels: 0, bi_y_pels: 0,
                bi_clr_used: 0, bi_clr_important: 0,
            },
            colors: [0],
        };
        let mut bits: *mut u8 = null_mut();
        let bmp = CreateDIBSection(dc, &bi, 0, &mut bits, null_mut(), 0);
        let old_bmp = if !bmp.is_null() { SelectObject(dc, bmp) } else { null_mut() };
        st.back_dc = dc;
        st.back_bmp = bmp;
        st.back_old_bmp = old_bmp;
        st.back_bits = bits;
        st.back_w = ew;
        st.back_h = eh;
    }

    unsafe fn redraw_studio(st: &mut AppState, hwnd: HWND) {
        let mut rc = RectW { left: 0, top: 0, right: 1280, bottom: 780 };
        GetClientRect(hwnd, &mut rc);
        let ww = (rc.right - rc.left).max(640);
        let wh = (rc.bottom - rc.top).max(480);
        let mut ps = std::mem::zeroed::<PaintStruct>();
        let hdc = BeginPaint(hwnd, &mut ps);
        ensure_backbuf(st, hdc, ww, wh);
        if !st.back_bits.is_null() {
            let dpi_scale = (st.dpi as f32 / 96.0).clamp(1.0, 2.5);
            let sc = |v: i32| -> i32 { ((v as f32) * dpi_scale).round() as i32 };
            let lay = StudioLayout::compute_mode(ww, wh, st.simple_mode, dpi_scale);
            let Some(bytes) = (st.back_w.max(0) as usize)
                .checked_mul(st.back_h.max(0) as usize)
                .and_then(|n| n.checked_mul(4))
            else {
                EndPaint(hwnd, &ps);
                return;
            };
            if bytes == 0 {
                EndPaint(hwnd, &ps);
                return;
            }
            // SAFETY: `st.back_bits` is a non-null `CreateDIBSection` backing `st.back_w x st.back_h x 4` bytes.
            let slice = std::slice::from_raw_parts_mut(st.back_bits, bytes);
            let snap = StudioHudSnapshot {
                cfg: &st.cfg,
                hw: &st.hw,
                preview: &st.preview,
                view_mode: st.view_mode,
                wipe_x: st.wipe_x,
                show_grid: st.show_grid,
                show_help: st.show_help,
                brush_mode: st.brush_mode,
                playing: st.playing,
                live_webcam: st.live_webcam,
                time_s: st.time_s,
                duration_s: st.duration_s,
                encoding: st.encoding,
                encode_frac: st.encode_frac,
                status_line: &st.status_line,
                hover_slider: st.hover_slider,
            };
            paint_studio_hud_pixels(slice, ww as usize, wh as usize, &lay, &snap);

            let dc = st.back_dc;
            SetBkMode(dc, 1);
            const CENTER: u32 = 0x01 | 0x04;
            const LEFT_VC: u32 = 0x00 | 0x04;
            const RIGHT_VC: u32 = 0x02 | 0x04;

            // Header
            draw_txt(dc, st.font_title, UiRect::new(sc(14), 0, sc(166), lay.header.h), "HYPERCUTOUT v1.6", COL_TEXT, LEFT_VC);
            draw_txt(dc, st.font_small, lay.mode_simple_btn, "Simple", if st.simple_mode { COL_ACCENT } else { COL_MUTED }, CENTER);
            draw_txt(dc, st.font_small, lay.mode_pro_btn, "Pro", if !st.simple_mode { COL_ACCENT } else { COL_MUTED }, CENTER);
            if st.hw.models.rvm_onnx.is_none() || st.hw.models.depth_onnx.is_none() {
                let lbl = if st.installing_models { "Installing..." } else { "+ Install AI Models" };
                draw_txt(dc, st.font_small, lay.install_models_btn, lbl, COL_AMBER, CENTER);
            }
            let presets = [CutoutPreset::NaturalStudio, CutoutPreset::BrightWindow, CutoutPreset::NeonVideo, CutoutPreset::CinemaRim, CutoutPreset::Desk3Layer];
            for (i, pr) in presets.iter().enumerate() {
                if lay.preset_rects[i].x > lay.install_models_btn.x + lay.install_models_btn.w + 8 {
                    draw_txt(dc, st.font_small, lay.preset_rects[i], pr.label(), COL_TEXT, CENTER);
                }
            }
            draw_txt(dc, st.font_small, lay.audit_btn, "Audit", COL_TEXT, CENTER);
            draw_txt(dc, st.font_small, lay.bench_btn, "Bench", COL_TEXT, CENTER);
            draw_txt(dc, st.font_small, lay.help_btn, "?", COL_ACCENT, CENTER);

            // View toolbar
            let vlabels = ["1 Result", "2 Compare", "3 Cutout", "4 Quality", "5 Depth"];
            for (i, lbl) in vlabels.iter().enumerate() {
                draw_txt(dc, st.font_small, lay.view_btns[i], lbl, if st.view_mode as usize == i { COL_ACCENT } else { COL_TEXT }, CENTER);
            }
            let b_lbl = match st.brush_mode {
                1 => "Brush +L2",
                -1 => "Brush -L2",
                2 => "Brush +FG",
                -2 => "Brush -BG",
                _ => "L2 Brush",
            };
            draw_txt(dc, st.font_small, lay.brush_btn, b_lbl, if st.brush_mode != 0 { COL_TEXT } else { COL_MUTED }, CENTER);
            draw_txt(dc, st.font_small, lay.grid_btn, "Grid", if st.show_grid { COL_ACCENT } else { COL_MUTED }, CENTER);
            draw_txt(dc, st.font_small, lay.reset_frame_btn, "Reset (R)", COL_TEXT, CENTER);

            // Timeline + Trim readout
            draw_txt(dc, st.font_small, lay.play_btn, if st.playing { "Pause" } else { "Play" }, COL_TEXT, CENTER);
            draw_txt(dc, st.font_small, lay.prev_f_btn, "-1f", COL_TEXT, CENTER);
            draw_txt(dc, st.font_small, lay.next_f_btn, "+1f", COL_TEXT, CENTER);
            let ts = format!("{:.1}s / {:.1}s", st.time_s, st.duration_s);
            draw_txt(dc, st.font_small, UiRect::new(lay.scrub_track.x + lay.scrub_track.w + sc(8), lay.timeline_bar.y + sc(8), sc(88), sc(24)), &ts, COL_MUTED, LEFT_VC);
            let trim_txt = format!(
                "Trim [{:.1}s - {:.1}s]  |  {}  {:.1}ms  |  Matte: {}  |  QP Gain: {:.1}%",
                st.cfg.trim_in_s,
                st.cfg.trim_out_s.unwrap_or(st.duration_s),
                st.preview.backend,
                st.preview.render_ms,
                st.preview.matte_tier,
                st.preview.qp_gain_pct
            );
            let info_line = if let Some(hs) = st.hover_slider {
                hs.tooltip().to_string()
            } else {
                trim_txt
            };
            draw_txt(dc, st.font_small, UiRect::new(lay.timeline_bar.x + sc(12), lay.timeline_bar.y + sc(38), lay.timeline_bar.w - sc(24), sc(18)), &info_line, COL_ACCENT, LEFT_VC);

            // Right rail media cards
            let tx_off = if st.simple_mode { sc(82) } else { sc(10) };
            let draw_card = |r: UiRect, title: &str, val: &str, active: bool, indent: i32| {
                draw_txt(dc, st.font_small, UiRect::new(r.x + indent, r.y + sc(4), r.w - indent - sc(8), sc(16)), title, if active { COL_GREEN } else { COL_MUTED }, LEFT_VC);
                draw_txt(dc, st.font_body, UiRect::new(r.x + indent, r.y + sc(20), r.w - indent - sc(8), sc(22)), val, COL_TEXT, LEFT_VC);
            };
            draw_card(lay.card_sub, "1. SUBJECT VIDEO (drop or click)", &short_name(&st.cfg.subject_path, if st.live_webcam { "Live Webcam" } else { "Demo Presenter" }), st.cfg.subject_path.is_some() || st.live_webcam, tx_off);
            draw_txt(dc, st.font_small, lay.cam_btn, if st.live_webcam { "LIVE" } else { "Cam" }, if st.live_webcam { COL_GREEN } else { COL_ACCENT }, CENTER);
            let bg_label = if let Some(st_bg) = st.cfg.starter_bg {
                st_bg.label().to_string()
            } else {
                short_name(&st.cfg.bg_path, "Pick Photo/Video or Swatch")
            };
            draw_card(lay.card_bg, "2. BACKGROUND PHOTO / VIDEO", &bg_label, st.cfg.bg_path.is_some() || st.cfg.starter_bg.is_some(), tx_off);
            let cp_fb = if st.cfg.clean_plate_from_frame0 { "Frame 0 Captured" } else { "Optional Empty Room" };
            draw_card(lay.card_cp, "3. CLEAN PLATE", &short_name(&st.cfg.clean_plate_path, cp_fb), st.cfg.clean_plate_path.is_some() || st.cfg.clean_plate_from_frame0, sc(10));
            draw_txt(dc, st.font_small, lay.grab_f0_btn, "Grab F0", COL_ACCENT, CENTER);

            // Swatches
            let sw_short = ["Loft", "Office", "Dark", "Sunset", "Neon"];
            for i in 0..5 {
                draw_txt(dc, st.font_small, lay.swatch_btns[i], sw_short[i], COL_TEXT, CENTER);
            }

            // Auto-Match Scene
            draw_txt(dc, st.font_body, lay.auto_match_btn, "AUTO-MATCH SCENE", COL_GREEN, CENTER);

            // Layer mode + Export preset + Voice Master
            let k_lbls = ["Pic 3-Layer", "Pic 2-Layer", "Video 2-Layer"];
            let k_vals = [CutoutBgKind::Picture3Layer, CutoutBgKind::Picture2Layer, CutoutBgKind::Video2Layer];
            for i in 0..3 {
                draw_txt(dc, st.font_small, lay.kind_btns[i], k_lbls[i], if st.cfg.bg_kind == k_vals[i] { COL_ACCENT } else { COL_TEXT }, CENTER);
            }
            draw_txt(dc, st.font_small, lay.export_preset_btn, st.cfg.export_preset.label(), COL_ACCENT, CENTER);
            draw_txt(dc, st.font_small, lay.voice_master_btn, if st.cfg.master_voice_lufs { "Voice -14 LUFS: ON" } else { "Voice Master: OFF" }, if st.cfg.master_voice_lufs { COL_GREEN } else { COL_MUTED }, CENTER);

            if !st.simple_mode {
                let res_lbl = format!("{}x{}", st.cfg.out_w, st.cfg.out_h);
                draw_txt(dc, st.font_small, lay.matte_btn, &st.cfg.matte_mode.cli_tag().to_uppercase(), COL_TEXT, CENTER);
                draw_txt(dc, st.font_small, lay.codec_btn, &st.cfg.codec.cli_tag().to_uppercase(), COL_TEXT, CENTER);
                draw_txt(dc, st.font_small, lay.res_btn, &res_lbl, COL_TEXT, CENTER);
                for (i, sid) in PRO_SLIDERS.iter().enumerate() {
                    let sr = lay.pro_sliders[i];
                    let pct = if *sid == SliderId::EdgeChoke {
                        let v = (st.cfg.optical.edge_choke * 100.0).round() as i32;
                        if v > 0 { format!("+{v}%") } else { format!("{v}%") }
                    } else {
                        format!("{:.0}%", sid.get_norm(&st.cfg) * 100.0)
                    };
                    draw_txt(dc, st.font_small, UiRect::new(sr.x, sr.y, sr.w - sc(46), sr.h - sc(6)), sid.label(false), COL_TEXT, LEFT_VC);
                    draw_txt(dc, st.font_small, UiRect::new(sr.x + sr.w - sc(44), sr.y, sc(44), sr.h - sc(6)), &pct, COL_ACCENT, RIGHT_VC);
                }
            } else {
                for (i, sid) in SIMPLE_SLIDERS.iter().enumerate() {
                    let sr = lay.simple_sliders[i];
                    let pct = format!("{:.0}%", sid.get_norm(&st.cfg) * 100.0);
                    draw_txt(dc, st.font_body, UiRect::new(sr.x, sr.y, sr.w - sc(50), sr.h - sc(12)), sid.label(true), COL_TEXT, LEFT_VC);
                    draw_txt(dc, st.font_body, UiRect::new(sr.x + sr.w - sc(48), sr.y, sc(48), sr.h - sc(12)), &pct, COL_ACCENT, RIGHT_VC);
                }
            }

            draw_txt(dc, st.font_small, UiRect::new(lay.card_out.x + sc(8), lay.card_out.y, lay.card_out.w - sc(14), lay.card_out.h), &format!("OUT: {}", short_name(&Some(st.cfg.output_path.clone()), "out.mp4")), COL_TEXT, LEFT_VC);
            draw_txt(dc, st.font_small, lay.save_hcut_btn, "Save", COL_TEXT, CENTER);
            draw_txt(dc, st.font_small, lay.load_hcut_btn, "Load", COL_TEXT, CENTER);

            // Dock
            draw_txt(dc, st.font_body, UiRect::new(lay.progress_bar.x, lay.dock.y + sc(8), lay.progress_bar.w, sc(22)), &st.status_line, COL_TEXT, LEFT_VC);
            draw_txt(dc, st.font_body, lay.encode_btn, if st.encoding { "ENCODING..." } else { "EXPORT VIDEO" }, COL_ACCENT, CENTER);
            draw_txt(dc, st.font_small, lay.cancel_btn, "Cancel", if st.encoding { COL_TEXT } else { COL_MUTED }, CENTER);
            draw_txt(dc, st.font_small, lay.demo_btn, "Demo MP4", COL_TEXT, CENTER);
            draw_txt(dc, st.font_small, lay.open_out_btn, "Open Out", COL_TEXT, CENTER);

            // Help modal text (DPI-scaled)
            if st.show_help {
                let mw = (ww / 2).max(sc(380)).min(ww - sc(24));
                let mh = sc(290);
                let mx = (ww - mw) / 2;
                let my = (wh - mh) / 2;
                draw_txt(dc, st.font_title, UiRect::new(mx + sc(22), my + sc(16), mw - sc(44), sc(28)), "HyperCutout v1.6 Keyboard Shortcuts", COL_ACCENT, LEFT_VC);
                let lines = [
                    "Space              Play / Pause timeline preview",
                    "1 - 5              Switch view (Result / Compare / Cutout / Quality / Depth)",
                    "W / G / R          Toggle Compare Wipe / Rule-of-Thirds Grid / Reset Framing",
                    "I / O              Set Trim In / Out point at current playhead",
                    "Ctrl+Z / Ctrl+Y    Undo / Redo (40-step history)",
                    "Ctrl+S / Ctrl+O    Save / Load .hcut project file",
                    "Ctrl+E             Start Export Video",
                    "Drag / Wheel       Move & zoom presenter directly on canvas",
                    "Esc / ?            Close this help overlay (or cancel encode)",
                ];
                for (idx, line) in lines.iter().enumerate() {
                    draw_txt(dc, st.font_small, UiRect::new(mx + sc(24), my + sc(54) + (idx as i32) * sc(23), mw - sc(48), sc(22)), line, COL_TEXT, LEFT_VC);
                }
            }

            BitBlt(hdc, 0, 0, ww, wh, dc, 0, 0, SRCCOPY);
        }
        EndPaint(hwnd, &ps);
    }

    fn current_layout(hwnd: HWND, simple: bool, dpi: u32) -> StudioLayout {
        let mut rc = RectW { left: 0, top: 0, right: 1280, bottom: 780 };
        unsafe { GetClientRect(hwnd, &mut rc); }
        StudioLayout::compute_mode(rc.right - rc.left, rc.bottom - rc.top, simple, (dpi as f32 / 96.0).clamp(1.0, 2.5))
    }

    fn persist_user_settings(cfg: &CutoutConfig) {
        if let Some(p) = user_settings_path() {
            let _ = cfg.save_hcut(&p);
        }
    }

    fn refresh_subject_meta(st: &mut AppState) {
        if let Some(sp) = st.cfg.subject_path.as_ref() {
            let (dur, fn_, fd_, _, _) = probe_video_meta(sp);
            if dur > 0.2 {
                st.duration_s = dur;
                st.src_fps = (fn_ as f64) / (fd_.max(1) as f64);
                if st.cfg.fps_num == 30 && st.cfg.fps_den == 1 {
                    st.cfg.fps_num = fn_;
                    st.cfg.fps_den = fd_;
                }
            }
        } else {
            st.duration_s = 10.0;
            st.src_fps = 30.0;
        }
        st.time_s = st.time_s.clamp(0.0, st.duration_s.max(0.1));
    }

    fn is_image_ext(ext: &str) -> bool {
        matches!(ext, "png" | "jpg" | "jpeg" | "webp" | "bmp" | "ppm" | "heic" | "heif" | "tif" | "tiff" | "gif" | "avif")
    }

    fn pick_open(hwnd: HWND, title: &str, filter: &str) -> Option<PathBuf> {
        let mut buf = [0u16; 1024];
        let wt = to_wide(title);
        let wf = to_wide(filter);
        let mut ofn = OpenFileNameW {
            l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
            hwnd_owner: hwnd, h_instance: null_mut(), lpstr_filter: wf.as_ptr(),
            lpstr_custom_filter: null_mut(), n_max_cust_filter: 0, n_filter_index: 1,
            lpstr_file: buf.as_mut_ptr(), n_max_file: buf.len() as u32,
            lpstr_file_title: null_mut(), n_max_file_title: 0, lpstr_initial_dir: null(),
            lpstr_title: wt.as_ptr(), flags: 0x0008_1000 | OFN_NOCHANGEDIR, n_file_offset: 0, n_file_extension: 0,
            lpstr_def_ext: null(), l_cust_data: 0, lpfn_hook: null(), lp_template_name: null(),
            pv_reserved: null_mut(), dw_reserved: 0, flags_ex: 0,
        };
        if unsafe { GetOpenFileNameW(&mut ofn) } != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(PathBuf::from(String::from_utf16_lossy(&buf[..end])))
        } else {
            None
        }
    }

    fn pick_save(hwnd: HWND, title: &str, def_name: &str, filter: &str, ext: &str) -> Option<PathBuf> {
        let mut buf = [0u16; 1024];
        let def = to_wide(def_name);
        let n = def.len().min(buf.len());
        buf[..n].copy_from_slice(&def[..n]);
        let wt = to_wide(title);
        let wf = to_wide(filter);
        let wext = to_wide(ext);
        let mut ofn = OpenFileNameW {
            l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
            hwnd_owner: hwnd, h_instance: null_mut(), lpstr_filter: wf.as_ptr(),
            lpstr_custom_filter: null_mut(), n_max_cust_filter: 0, n_filter_index: 1,
            lpstr_file: buf.as_mut_ptr(), n_max_file: buf.len() as u32,
            lpstr_file_title: null_mut(), n_max_file_title: 0, lpstr_initial_dir: null(),
            lpstr_title: wt.as_ptr(), flags: 0x0008_0002 | OFN_NOCHANGEDIR, n_file_offset: 0, n_file_extension: 0,
            lpstr_def_ext: wext.as_ptr(), l_cust_data: 0, lpfn_hook: null(), lp_template_name: null(),
            pv_reserved: null_mut(), dw_reserved: 0, flags_ex: 0,
        };
        if unsafe { GetSaveFileNameW(&mut ofn) } != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(PathBuf::from(String::from_utf16_lossy(&buf[..end])))
        } else {
            None
        }
    }

    fn start_encode_thread(hwnd: HWND, is_demo: bool) {
        let h_num = hwnd as usize;
        let launch_data = APP.lock().ok().and_then(|mut g| {
            let st = g.as_mut()?;
            if st.encoding { return None; }
            let mut cfg = st.cfg.clone();
            if is_demo {
                cfg.subject_path = None;
                cfg.bg_path = None;
                cfg.clean_plate_path = None;
                cfg.clean_plate_from_frame0 = false;
                cfg.max_frames = Some(48);
                cfg.output_path = std::env::temp_dir().join("hyper_cutout_demo.mp4");
            }
            let cancel = Arc::new(AtomicBool::new(false));
            st.cancel_flag = cancel.clone();
            st.encoding = true;
            st.encode_frac = 0.0;
            st.status_line = if is_demo { "Encoding Demo MP4..." } else { "Exporting Video..." }.to_string();
            Some((cfg, cancel))
        });
        let Some((cfg, cancel)) = launch_data else { return; };
        let thr = thread::spawn(move || {
            let res = run_cutout_encode_cancelable(&cfg, &cancel, |p| {
                let frac = (p.frame as f32 / p.total_frames.max(1) as f32).clamp(0.0, 1.0);
                let msg = format!(
                    "Frame {}/{}  |  {:.1} FPS  |  ETA {:.1}s  |  QP Gain {:.1}%  |  {}",
                    p.frame, p.total_frames, p.encode_fps, p.eta_s, p.qp_gain_pct, p.matte_tier
                );
                if let Ok(mut ps) = PENDING_STATUS.lock() { *ps = Some((msg, frac)); }
                unsafe { PostMessageW(h_num as HWND, WM_APP_STATUS, 0, 0); }
            });
            let (msg, frac, out_opt) = match res {
                Ok(r) => (
                    format!("DONE: {} | {:.1} FPS | QP Gain {:.1}% | {}", r.output_path.display(), r.encode_fps, r.avg_qp_bitrate_gain_pct, r.verify_note),
                    1.0,
                    Some(r.output_path),
                ),
                Err(e) => (format!("STOPPED: {e}"), 0.0, None),
            };
            if let Ok(mut ps) = PENDING_ENCODE_DONE.lock() { *ps = Some((msg, frac, out_opt)); }
            unsafe { PostMessageW(h_num as HWND, WM_APP_ENCODE_DONE, 0, 0); }
        });
        if let Ok(mut g) = APP.lock() {
            if let Some(st) = g.as_mut() {
                if let Some(old) = st.encode_thr.replace(thr) {
                    let _ = old.join();
                }
            }
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_CREATE => {
                enable_dark_titlebar(hwnd);
                DragAcceptFiles(hwnd, 1);
                let dpi = query_window_dpi(hwnd);
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        if let Ok(mut hs) = st.preview_hwnd_slot.lock() { *hs = hwnd as usize; }
                        if st.dpi != dpi { st.dpi = dpi; rebuild_fonts(st); }
                    }
                }
                0
            }
            WM_DPICHANGED => {
                let new_dpi = ((wp & 0xFFFF) as u32).clamp(96, 240);
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() { st.dpi = new_dpi; rebuild_fonts(st); }
                }
                let rc_ptr = lp as *const RectW;
                if !rc_ptr.is_null() {
                    let r = &*rc_ptr;
                    SetWindowPos(hwnd, null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_GETMINMAXINFO => {
                let mmi = lp as *mut MinMaxInfo;
                if !mmi.is_null() {
                    let dpi = APP.lock().ok().and_then(|g| g.as_ref().map(|s| s.dpi)).unwrap_or(96);
                    let sc = (dpi as f32 / 96.0).clamp(1.0, 2.5);
                    (*mmi).min_track_size.x = (980.0 * sc).round() as i32;
                    (*mmi).min_track_size.y = (650.0 * sc).round() as i32;
                }
                0
            }
            WM_ERASEBKGND => 1,
            WM_SIZE => { InvalidateRect(hwnd, null(), 0); 0 }
            WM_PAINT => {
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() { redraw_studio(st, hwnd); }
                }
                0
            }
            WM_APP_PREVIEW | WM_APP_AUTO_MATCH => {
                if let Some(done) = PENDING_PREVIEW.lock().ok().and_then(|mut x| x.take()) {
                    if let Ok(mut g) = APP.lock() {
                        if let Some(st) = g.as_mut() {
                            st.preview = done.frame;
                            if let Some(nc) = done.auto_cfg {
                                st.history.push_snapshot(&st.cfg);
                                st.cfg = nc;
                                persist_user_settings(&st.cfg);
                            }
                            if let Some(m) = done.grab_msg {
                                if m.starts_with("Cam unavailable:") {
                                    st.live_webcam = false;
                                    if !st.playing { KillTimer(hwnd, 1); }
                                }
                                st.status_line = m;
                            }
                        }
                    }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_APP_STATUS => {
                if let Some((s, f)) = PENDING_STATUS.lock().ok().and_then(|mut x| x.take()) {
                    if let Ok(mut g) = APP.lock() {
                        if let Some(st) = g.as_mut() { st.status_line = s; st.encode_frac = f; }
                    }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_APP_ENCODE_DONE => {
                if let Some((s, f, out_opt)) = PENDING_ENCODE_DONE.lock().ok().and_then(|mut x| x.take()) {
                    let thr = if let Ok(mut g) = APP.lock() {
                        if let Some(st) = g.as_mut() {
                            st.encoding = false;
                            st.status_line = s;
                            st.encode_frac = f;
                            if let Some(p) = out_opt { st.last_encoded_path = Some(p); }
                            st.encode_thr.take()
                        } else { None }
                    } else { None };
                    if let Some(t) = thr { let _ = t.join(); }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_APP_MODELS_DONE => {
                if let Some((s, f)) = PENDING_MODELS_DONE.lock().ok().and_then(|mut x| x.take()) {
                    if let Ok(mut g) = APP.lock() {
                        if let Some(st) = g.as_mut() {
                            st.installing_models = false;
                            st.status_line = s;
                            if !st.encoding { st.encode_frac = f; }
                            st.hw = probe_cutout_hardware();
                        }
                    }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_TIMER => {
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        let now = Instant::now();
                        let dt = now.duration_since(st.last_tick).as_secs_f64().clamp(0.0, 0.25);
                        st.last_tick = now;
                        if st.live_webcam {
                            request_preview_async(st, false, false);
                        } else if st.playing {
                            let t_in = st.cfg.trim_in_s.clamp(0.0, st.duration_s.max(0.1));
                            let t_out = st.cfg.trim_out_s.unwrap_or(st.duration_s).clamp(t_in + 0.05, st.duration_s.max(t_in + 0.05));
                            st.time_s += dt;
                            if st.time_s >= t_out || st.time_s < t_in { st.time_s = t_in; }
                            request_preview_async(st, false, false);
                        }
                    }
                }
                0
            }
            WM_DROPFILES => {
                let hdrop = wp as *mut c_void;
                let mut pt = PointW { x: 0, y: 0 };
                DragQueryPoint(hdrop, &mut pt);
                let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, null_mut(), 0);
                let mut paths = Vec::new();
                let mut buf = [0u16; 1024];
                for i in 0..count {
                    let len = DragQueryFileW(hdrop, i, buf.as_mut_ptr(), buf.len() as u32);
                    if len > 0 {
                        paths.push(PathBuf::from(String::from_utf16_lossy(&buf[..len as usize])));
                    }
                }
                DragFinish(hdrop);
                if !paths.is_empty() {
                    if let Ok(mut g) = APP.lock() {
                        if let Some(st) = g.as_mut() {
                            st.history.push_snapshot(&st.cfg);
                            let lay = current_layout(hwnd, st.simple_mode, st.dpi);
                            let mut assigned_sub = false;
                            for p in paths {
                                let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                                if ext == "hcut" {
                                    if let Ok(loaded) = CutoutConfig::load_hcut(&p) {
                                        st.cfg = loaded;
                                        refresh_subject_meta(st);
                                        st.status_line = format!("Loaded project: {}", p.display());
                                    }
                                    continue;
                                }
                                let is_img = is_image_ext(&ext);
                                if lay.card_cp.contains(pt.x, pt.y) && is_img {
                                    st.cfg.clean_plate_path = Some(p);
                                    st.cfg.clean_plate_from_frame0 = false;
                                } else if lay.card_bg.contains(pt.x, pt.y) || is_img || assigned_sub {
                                    st.cfg.bg_path = Some(p);
                                    st.cfg.starter_bg = None;
                                    st.cfg.bg_kind = if is_img { CutoutBgKind::Picture3Layer } else { CutoutBgKind::Video2Layer };
                                } else {
                                    let (dur, fn_, fd_, _, _) = probe_video_meta(&p);
                                    if dur > 0.2 {
                                        st.duration_s = dur;
                                        st.src_fps = (fn_ as f64) / (fd_.max(1) as f64);
                                        st.cfg.fps_num = fn_;
                                        st.cfg.fps_den = fd_;
                                    }
                                    st.cfg.subject_path = Some(p);
                                    st.time_s = 0.0;
                                    assigned_sub = true;
                                }
                            }
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        }
                    }
                    InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            WM_KEYDOWN => {
                let ctrl = (GetKeyState(0x11) as u16 & 0x8000) != 0;
                let vk = wp as u32;
                let mut repaint = false;
                let mut act = 0u8; // 1=encode, 2=save_hcut, 3=load_hcut
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        match vk {
                            0x20 => {
                                st.playing = !st.playing;
                                if st.playing {
                                    st.last_tick = Instant::now();
                                    SetTimer(hwnd, 1, 40, null());
                                } else if !st.live_webcam {
                                    KillTimer(hwnd, 1);
                                }
                                repaint = true;
                            }
                            0x31..=0x35 => { st.view_mode = (vk - 0x31) as u8; request_preview_async(st, false, false); repaint = true; }
                            0x57 => { st.view_mode = if st.view_mode == 1 { 0 } else { 1 }; request_preview_async(st, false, false); repaint = true; }
                            0x47 => { st.show_grid = !st.show_grid; repaint = true; }
                            0x49 => {
                                let max_in = (st.cfg.trim_out_s.unwrap_or(st.duration_s) - 0.1).max(0.0);
                                st.cfg.trim_in_s = st.time_s.clamp(0.0, max_in);
                                st.status_line = format!("Trim In set: {:.2}s", st.cfg.trim_in_s);
                                persist_user_settings(&st.cfg);
                                repaint = true;
                            }
                            0x4F if !ctrl => {
                                st.cfg.trim_out_s = Some(st.time_s.max(st.cfg.trim_in_s + 0.1).min(st.duration_s.max(st.cfg.trim_in_s + 0.1)));
                                st.status_line = format!("Trim Out set: {:.2}s", st.cfg.trim_out_s.unwrap_or(st.duration_s));
                                persist_user_settings(&st.cfg);
                                repaint = true;
                            }
                            0x52 => {
                                st.history.push_snapshot(&st.cfg);
                                st.cfg.optical.subject_offset_x = 0.0;
                                st.cfg.optical.subject_offset_y = 0.0;
                                st.cfg.optical.subject_scale = 1.0;
                                st.cfg.optical.key_dir_override = None;
                                request_preview_async(st, false, false);
                                repaint = true;
                            }
                            0x5A if ctrl => {
                                if let Some(prev) = st.history.undo(&st.cfg) {
                                    st.cfg = prev;
                                    st.status_line = "Undo applied".to_string();
                                    request_preview_async(st, false, false);
                                    repaint = true;
                                }
                            }
                            0x59 if ctrl => {
                                if let Some(next) = st.history.redo(&st.cfg) {
                                    st.cfg = next;
                                    st.status_line = "Redo applied".to_string();
                                    request_preview_async(st, false, false);
                                    repaint = true;
                                }
                            }
                            0x53 if ctrl => { act = 2; }
                            0x4F if ctrl => { act = 3; }
                            0x45 if ctrl => { act = 1; }
                            0x70 | 0xBF => { st.show_help = !st.show_help; repaint = true; } // F1 or /?
                            0x1B => {
                                if st.show_help { st.show_help = false; repaint = true; }
                                else if st.encoding { st.cancel_flag.store(true, Ordering::Relaxed); st.status_line = "Cancelling...".to_string(); repaint = true; }
                            }
                            _ => {}
                        }
                    }
                }
                match act {
                    1 => start_encode_thread(hwnd, false),
                    2 => if let Some(p) = pick_save(hwnd, "Save HyperCutout Project", "project.hcut", "HyperCutout Project\0*.hcut\0\0", "hcut") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            st.status_line = match st.cfg.save_hcut(&p) {
                                Ok(()) => format!("Saved project: {}", p.display()),
                                Err(e) => format!("Save failed: {e}"),
                            };
                        } }
                        repaint = true;
                    },
                    3 => if let Some(p) = pick_open(hwnd, "Load HyperCutout Project", "HyperCutout Project\0*.hcut\0All Files\0*.*\0\0") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            match CutoutConfig::load_hcut(&p) {
                                Ok(loaded) => {
                                    st.history.push_snapshot(&st.cfg);
                                    st.cfg = loaded;
                                    refresh_subject_meta(st);
                                    st.status_line = format!("Loaded project: {}", p.display());
                                    persist_user_settings(&st.cfg);
                                    request_preview_async(st, false, false);
                                }
                                Err(e) => st.status_line = format!("Load failed: {e}"),
                            }
                        } }
                        repaint = true;
                    },
                    _ => {}
                }
                if repaint { InvalidateRect(hwnd, null(), 0); }
                0
            }
            WM_RBUTTONDOWN => {
                let px = (lp & 0xFFFF) as i16 as i32;
                let py = ((lp >> 16) & 0xFFFF) as i16 as i32;
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        let lay = current_layout(hwnd, st.simple_mode, st.dpi);
                        if lay.card_sub.contains(px, py) {
                            st.history.push_snapshot(&st.cfg);
                            st.cfg.subject_path = None; st.duration_s = 10.0; st.src_fps = 30.0;
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        } else if lay.card_bg.contains(px, py) {
                            st.history.push_snapshot(&st.cfg);
                            st.cfg.bg_path = None; st.cfg.starter_bg = None;
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        } else if lay.card_cp.contains(px, py) {
                            st.history.push_snapshot(&st.cfg);
                            st.cfg.clean_plate_path = None; st.cfg.clean_plate_from_frame0 = false;
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        } else if lay.brush_btn.contains(px, py) {
                            st.history.push_snapshot(&st.cfg);
                            st.cfg.manual_mask.clear();
                            st.status_line = "Manual mask cleared".to_string();
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        }
                    }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_LBUTTONDBLCLK => {
                let px = (lp & 0xFFFF) as i16 as i32;
                let py = ((lp >> 16) & 0xFFFF) as i16 as i32;
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        let lay = current_layout(hwnd, st.simple_mode, st.dpi);
                        if lay.canvas_rect.contains(px, py) {
                            st.history.push_snapshot(&st.cfg);
                            st.cfg.optical.subject_offset_x = 0.0;
                            st.cfg.optical.subject_offset_y = 0.0;
                            st.cfg.optical.subject_scale = 1.0;
                            st.cfg.optical.key_dir_override = None;
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        } else if st.simple_mode {
                            for (i, sid) in SIMPLE_SLIDERS.iter().enumerate() {
                                if lay.simple_sliders[i].contains(px, py) {
                                    st.history.push_snapshot(&st.cfg);
                                    sid.set_norm(&mut st.cfg, sid.default_norm());
                                    persist_user_settings(&st.cfg);
                                    request_preview_async(st, false, false);
                                }
                            }
                        } else {
                            for (i, sid) in PRO_SLIDERS.iter().enumerate() {
                                if lay.pro_sliders[i].contains(px, py) {
                                    st.history.push_snapshot(&st.cfg);
                                    sid.set_norm(&mut st.cfg, sid.default_norm());
                                    persist_user_settings(&st.cfg);
                                    request_preview_async(st, false, false);
                                }
                            }
                        }
                    }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_LBUTTONDOWN => {
                let px = (lp & 0xFFFF) as i16 as i32;
                let py = ((lp >> 16) & 0xFFFF) as i16 as i32;
                let mut action = 0u8;
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        if st.show_help { st.show_help = false; InvalidateRect(hwnd, null(), 0); return 0; }
                        let lay = current_layout(hwnd, st.simple_mode, st.dpi);
                        if lay.mode_simple_btn.contains(px, py) { st.simple_mode = true; InvalidateRect(hwnd, null(), 0); return 0; }
                        if lay.mode_pro_btn.contains(px, py) { st.simple_mode = false; InvalidateRect(hwnd, null(), 0); return 0; }
                        if lay.help_btn.contains(px, py) { st.show_help = !st.show_help; InvalidateRect(hwnd, null(), 0); return 0; }
                        if (st.hw.models.rvm_onnx.is_none() || st.hw.models.depth_onnx.is_none()) && lay.install_models_btn.contains(px, py) {
                            action = 10;
                        }
                        let presets = [CutoutPreset::NaturalStudio, CutoutPreset::BrightWindow, CutoutPreset::NeonVideo, CutoutPreset::CinemaRim, CutoutPreset::Desk3Layer];
                        for (i, pr) in presets.iter().enumerate() {
                            if lay.preset_rects[i].x > lay.install_models_btn.x + lay.install_models_btn.w + 8 && lay.preset_rects[i].contains(px, py) {
                                st.history.push_snapshot(&st.cfg);
                                pr.apply_to(&mut st.cfg);
                                st.status_line = format!("Preset: {}", pr.label());
                                persist_user_settings(&st.cfg);
                                request_preview_async(st, false, false);
                                InvalidateRect(hwnd, null(), 0);
                                return 0;
                            }
                        }
                        if action == 0 {
                            if lay.audit_btn.contains(px, py) { action = 4; }
                            else if lay.bench_btn.contains(px, py) { action = 5; }
                            else if lay.encode_btn.contains(px, py) { action = 1; }
                            else if lay.demo_btn.contains(px, py) { action = 2; }
                            else if lay.open_out_btn.contains(px, py) { action = 3; }
                            else if lay.save_hcut_btn.contains(px, py) { action = 11; }
                            else if lay.load_hcut_btn.contains(px, py) { action = 12; }
                            else if lay.cancel_btn.contains(px, py) {
                                if st.encoding { st.cancel_flag.store(true, Ordering::Relaxed); st.status_line = "Cancelling...".to_string(); }
                            } else if lay.cam_btn.contains(px, py) {
                                st.live_webcam = !st.live_webcam;
                                if st.live_webcam {
                                    st.status_line = "Opening live webcam...".to_string();
                                    SetTimer(hwnd, 1, 33, null());
                                } else {
                                    st.status_line = "Live webcam OFF".to_string();
                                    if !st.playing { KillTimer(hwnd, 1); }
                                }
                                request_preview_async(st, false, false);
                            } else if lay.card_sub.contains(px, py) { action = 6; }
                            else if lay.card_bg.contains(px, py) { action = 7; }
                            else if lay.grab_f0_btn.contains(px, py) {
                                st.cfg.clean_plate_path = None;
                                st.cfg.clean_plate_from_frame0 = true;
                                st.status_line = "Capturing Frame 0 Clean Plate...".to_string();
                                request_preview_async(st, true, false);
                            } else if lay.card_cp.contains(px, py) { action = 8; }
                            else if lay.card_out.contains(px, py) { action = 9; }
                            else if lay.auto_match_btn.contains(px, py) {
                                st.status_line = "Auto-matching lighting & exposure...".to_string();
                                request_preview_async(st, false, true);
                            } else if lay.export_preset_btn.contains(px, py) {
                                st.history.push_snapshot(&st.cfg);
                                let next_p = st.cfg.export_preset.next();
                                next_p.apply_to(&mut st.cfg);
                                st.status_line = format!("Export Preset: {} ({}x{})", next_p.label(), st.cfg.out_w, st.cfg.out_h);
                                persist_user_settings(&st.cfg);
                            } else if lay.voice_master_btn.contains(px, py) {
                                st.cfg.master_voice_lufs = !st.cfg.master_voice_lufs;
                                st.status_line = format!("Voice Master -14 LUFS: {}", if st.cfg.master_voice_lufs { "ON" } else { "OFF" });
                                persist_user_settings(&st.cfg);
                            } else if lay.brush_btn.contains(px, py) {
                                st.brush_mode = match st.brush_mode {
                                    0 => 1,
                                    1 => -1,
                                    -1 => 2,
                                    2 => -2,
                                    _ => 0,
                                };
                                st.status_line = match st.brush_mode {
                                    1 => "L2 Brush: +L2 (pull into Layer 2 occluder; right-click clears)",
                                    -1 => "L2 Brush: -L2 (push behind subject)",
                                    2 => "L2 Brush: +FG (force subject matte)",
                                    -2 => "L2 Brush: -BG (exclude clutter from matte)",
                                    _ => "L2 Brush OFF",
                                }
                                .to_string();
                            } else if lay.grid_btn.contains(px, py) { st.show_grid = !st.show_grid; }
                            else if lay.reset_frame_btn.contains(px, py) {
                                st.cfg.optical.subject_offset_x = 0.0; st.cfg.optical.subject_offset_y = 0.0; st.cfg.optical.subject_scale = 1.0; st.cfg.optical.key_dir_override = None;
                                request_preview_async(st, false, false);
                            } else if lay.play_btn.contains(px, py) {
                                st.playing = !st.playing;
                                if st.playing {
                                    st.last_tick = Instant::now();
                                    SetTimer(hwnd, 1, 40, null());
                                } else if !st.live_webcam {
                                    KillTimer(hwnd, 1);
                                }
                            } else if lay.prev_f_btn.contains(px, py) {
                                st.time_s = (st.time_s - 1.0 / st.src_fps.max(15.0)).max(0.0);
                                request_preview_async(st, false, false);
                            } else if lay.next_f_btn.contains(px, py) {
                                st.time_s = (st.time_s + 1.0 / st.src_fps.max(15.0)).min(st.duration_s);
                                request_preview_async(st, false, false);
                            } else if !st.simple_mode && lay.matte_btn.contains(px, py) { st.cfg.matte_mode = st.cfg.matte_mode.next(); request_preview_async(st, false, false); }
                            else if !st.simple_mode && lay.codec_btn.contains(px, py) { st.cfg.codec = st.cfg.codec.next(); request_preview_async(st, false, false); }
                            else if !st.simple_mode && lay.res_btn.contains(px, py) {
                                let cur_tier = st.cfg.out_w.min(st.cfg.out_h);
                                let next_tier = match cur_tier {
                                    0..=760 => 1080u32,
                                    761..=1200 => 2160u32,
                                    _ => 720u32,
                                };
                                let (nw, nh) = st.cfg.aspect.dims_for_tier(next_tier);
                                st.cfg.out_w = nw; st.cfg.out_h = nh;
                                st.status_line = format!("Output: {nw}x{nh}");
                                persist_user_settings(&st.cfg);
                            } else {
                                for i in 0..5 {
                                    if lay.swatch_btns[i].contains(px, py) {
                                        st.history.push_snapshot(&st.cfg);
                                        let sbg = CutoutStarterBg::ALL[i];
                                        st.cfg.starter_bg = Some(sbg);
                                        st.cfg.bg_path = None;
                                        st.cfg.bg_kind = CutoutBgKind::Picture3Layer;
                                        st.status_line = format!("Starter Studio: {}", sbg.label());
                                        persist_user_settings(&st.cfg);
                                        request_preview_async(st, false, false);
                                    }
                                    if lay.view_btns[i].contains(px, py) { st.view_mode = i as u8; request_preview_async(st, false, false); }
                                }
                                let k_vals = [CutoutBgKind::Picture3Layer, CutoutBgKind::Picture2Layer, CutoutBgKind::Video2Layer];
                                for i in 0..3 {
                                    if lay.kind_btns[i].contains(px, py) { st.cfg.bg_kind = k_vals[i]; request_preview_async(st, false, false); }
                                }
                                if st.simple_mode {
                                    for (i, sid) in SIMPLE_SLIDERS.iter().enumerate() {
                                        if lay.simple_sliders[i].contains(px, py) {
                                            st.history.push_snapshot(&st.cfg);
                                            let f = ((px - lay.simple_sliders[i].x) as f32 / lay.simple_sliders[i].w.max(1) as f32).clamp(0.0, 1.0);
                                            sid.set_norm(&mut st.cfg, f);
                                            st.drag = DragMode::Slider(*sid);
                                            SetCapture(hwnd);
                                            request_preview_async(st, false, false);
                                        }
                                    }
                                } else {
                                    for (i, sid) in PRO_SLIDERS.iter().enumerate() {
                                        if lay.pro_sliders[i].contains(px, py) {
                                            st.history.push_snapshot(&st.cfg);
                                            let f = ((px - lay.pro_sliders[i].x) as f32 / lay.pro_sliders[i].w.max(1) as f32).clamp(0.0, 1.0);
                                            sid.set_norm(&mut st.cfg, f);
                                            st.drag = DragMode::Slider(*sid);
                                            SetCapture(hwnd);
                                            request_preview_async(st, false, false);
                                        }
                                    }
                                }
                                if lay.scrub_track.contains(px, py) {
                                    let dur = st.duration_s.max(0.1);
                                    let in_x = lay.scrub_track.x + ((st.cfg.trim_in_s / dur) * lay.scrub_track.w as f64).round() as i32;
                                    let out_x = lay.scrub_track.x + ((st.cfg.trim_out_s.unwrap_or(dur) / dur) * lay.scrub_track.w as f64).round() as i32;
                                    if (px - in_x).abs() <= 8 {
                                        st.history.push_snapshot(&st.cfg);
                                        st.drag = DragMode::TrimIn;
                                    } else if (px - out_x).abs() <= 8 {
                                        st.history.push_snapshot(&st.cfg);
                                        st.drag = DragMode::TrimOut;
                                    } else {
                                        let f = ((px - lay.scrub_track.x) as f32 / lay.scrub_track.w.max(1) as f32).clamp(0.0, 1.0);
                                        st.time_s = f as f64 * dur;
                                        st.drag = DragMode::Scrub;
                                        request_preview_async(st, false, false);
                                    }
                                    SetCapture(hwnd);
                                } else if (!st.simple_mode || st.cfg.optical.key_dir_override.is_some())
                                    && (px - lay.compass_cx).pow(2) + (py - lay.compass_cy).pow(2) <= (lay.compass_r + 4).pow(2)
                                {
                                    st.cfg.optical.key_dir_override = Some([(px - lay.compass_cx) as f32, (py - lay.compass_cy) as f32]);
                                    st.drag = DragMode::Compass;
                                    SetCapture(hwnd);
                                    request_preview_async(st, false, false);
                                } else if lay.canvas_rect.contains(px, py) {
                                    let wx = lay.canvas_rect.x + (st.wipe_x * lay.canvas_rect.w as f32).round() as i32;
                                    if st.brush_mode != 0 {
                                        st.history.push_snapshot(&st.cfg);
                                        let nx = (px - lay.canvas_rect.x) as f32 / lay.canvas_rect.w.max(1) as f32;
                                        let ny = (py - lay.canvas_rect.y) as f32 / lay.canvas_rect.h.max(1) as f32;
                                        st.cfg.manual_mask.paint_circle(nx, ny, 0.045, st.brush_mode);
                                        st.drag = DragMode::Brush;
                                        request_preview_async(st, false, false);
                                    } else if st.view_mode == 1 && (px - wx).abs() <= 14 {
                                        st.drag = DragMode::Wipe;
                                    } else {
                                        st.drag = DragMode::SubjectPan;
                                        st.drag_start_x = px;
                                        st.drag_start_y = py;
                                        st.drag_orig_ox = st.cfg.optical.subject_offset_x;
                                        st.drag_orig_oy = st.cfg.optical.subject_offset_y;
                                    }
                                    SetCapture(hwnd);
                                }
                            }
                        }
                    }
                }

                match action {
                    1 => start_encode_thread(hwnd, false),
                    2 => start_encode_thread(hwnd, true),
                    3 => {
                        let out_p = APP.lock().ok().and_then(|g| g.as_ref().map(|s| s.last_encoded_path.clone().unwrap_or_else(|| s.cfg.output_path.clone())));
                        if let Some(p) = out_p {
                            let abs_p = if p.is_relative() {
                                std::env::current_dir().map(|d| d.join(&p)).unwrap_or(p)
                            } else {
                                p
                            };
                            let target = if abs_p.exists() { abs_p } else { abs_p.parent().map(|x| x.to_path_buf()).unwrap_or(abs_p) };
                            let wt = to_wide(&target.to_string_lossy());
                            ShellExecuteW(hwnd as isize, to_wide("open").as_ptr(), wt.as_ptr(), null(), null(), 5);
                        }
                    }
                    4 => {
                        let h_num = hwnd as usize;
                        thread::spawn(move || {
                            let s = probe_cutout_hardware().summary;
                            if let Ok(mut ps) = PENDING_STATUS.lock() { *ps = Some((s, 0.0)); }
                            PostMessageW(h_num as HWND, WM_APP_STATUS, 0, 0);
                        });
                    }
                    5 => {
                        let h_num = hwnd as usize;
                        thread::spawn(move || {
                            let s = run_cutout_benchmark().summary;
                            if let Ok(mut ps) = PENDING_STATUS.lock() { *ps = Some((s, 0.0)); }
                            PostMessageW(h_num as HWND, WM_APP_STATUS, 0, 0);
                        });
                    }
                    6 => if let Some(p) = pick_open(hwnd, "Select Subject Video", "Video Files\0*.mp4;*.mkv;*.mov;*.avi;*.webm\0All Files\0*.*\0\0") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            st.history.push_snapshot(&st.cfg);
                            let (dur, fn_, fd_, _, _) = probe_video_meta(&p);
                            if dur > 0.2 { st.duration_s = dur; st.src_fps = (fn_ as f64) / (fd_.max(1) as f64); st.cfg.fps_num = fn_; st.cfg.fps_den = fd_; }
                            st.cfg.subject_path = Some(p.clone()); st.time_s = 0.0;
                            st.status_line = format!("Subject: {}", p.display());
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        } }
                    },
                    7 => if let Some(p) = pick_open(hwnd, "Select Background Photo or Video", "Media\0*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.ppm;*.heic;*.heif;*.tif;*.tiff;*.gif;*.avif;*.mp4;*.mkv;*.mov;*.webm\0All Files\0*.*\0\0") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            st.history.push_snapshot(&st.cfg);
                            let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                            let is_vid = matches!(ext.as_str(), "mp4" | "mkv" | "mov" | "avi" | "webm" | "m4v" | "ts");
                            st.cfg.bg_kind = if is_vid { CutoutBgKind::Video2Layer } else { CutoutBgKind::Picture3Layer };
                            st.cfg.bg_path = Some(p.clone());
                            st.cfg.starter_bg = None;
                            st.status_line = format!("BG: {}", p.display());
                            persist_user_settings(&st.cfg);
                            request_preview_async(st, false, false);
                        } }
                    },
                    8 => if let Some(p) = pick_open(hwnd, "Select Optional Clean Plate", "Images\0*.png;*.jpg;*.jpeg;*.bmp;*.ppm;*.webp;*.heic;*.heif;*.tif;*.tiff;*.gif;*.avif\0All Files\0*.*\0\0") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            st.cfg.clean_plate_path = Some(p.clone()); st.cfg.clean_plate_from_frame0 = false;
                            st.status_line = format!("Clean Plate: {}", p.display());
                            request_preview_async(st, false, false);
                        } }
                    },
                    9 => if let Some(p) = pick_save(hwnd, "Save Output Video", "hyper_cutout_out.mp4", "MP4 Video\0*.mp4\0WebM Alpha\0*.webm\0\0", "mp4") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            st.cfg.output_path = p.clone(); st.status_line = format!("Output: {}", p.display());
                        } }
                    },
                    10 => {
                        let h_num = hwnd as usize;
                        if let Ok(mut g) = APP.lock() {
                            if let Some(st) = g.as_mut() {
                                if st.installing_models { return 0; }
                                st.installing_models = true;
                                st.status_line = "Downloading AI models (RVM + Depth)...".to_string();
                            }
                        }
                        thread::spawn(move || {
                            let res = install_cutout_models(|msg, frac| {
                                if let Ok(mut ps) = PENDING_STATUS.lock() { *ps = Some((msg.to_string(), frac)); }
                                PostMessageW(h_num as HWND, WM_APP_STATUS, 0, 0);
                            });
                            let (msg, frac) = match res {
                                Ok(s) => (format!("AI Models Ready: {s}"), 1.0),
                                Err(e) => (format!("Model install failed: {e}"), 0.0),
                            };
                            if let Ok(mut ps) = PENDING_MODELS_DONE.lock() { *ps = Some((msg, frac)); }
                            PostMessageW(h_num as HWND, WM_APP_MODELS_DONE, 0, 0);
                        });
                    }
                    11 => if let Some(p) = pick_save(hwnd, "Save Project", "project.hcut", "HyperCutout Project\0*.hcut\0\0", "hcut") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            st.status_line = match st.cfg.save_hcut(&p) {
                                Ok(()) => format!("Saved: {}", p.display()),
                                Err(e) => format!("Save err: {e}"),
                            };
                        } }
                    },
                    12 => if let Some(p) = pick_open(hwnd, "Load Project", "HyperCutout Project\0*.hcut\0\0") {
                        if let Ok(mut g) = APP.lock() { if let Some(st) = g.as_mut() {
                            match CutoutConfig::load_hcut(&p) {
                                Ok(c) => {
                                    st.history.push_snapshot(&st.cfg);
                                    st.cfg = c;
                                    refresh_subject_meta(st);
                                    st.status_line = format!("Loaded: {}", p.display());
                                    persist_user_settings(&st.cfg);
                                    request_preview_async(st, false, false);
                                }
                                Err(e) => st.status_line = format!("Load err: {e}"),
                            }
                        } }
                    },
                    _ => {}
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_MOUSEMOVE => {
                let px = (lp & 0xFFFF) as i16 as i32;
                let py = ((lp >> 16) & 0xFFFF) as i16 as i32;
                let mut repaint = false;
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        let lay = current_layout(hwnd, st.simple_mode, st.dpi);
                        match st.drag {
                            DragMode::Slider(sid) => {
                                let rect_opt = if st.simple_mode {
                                    SIMPLE_SLIDERS.iter().position(|&s| s == sid).map(|i| lay.simple_sliders[i])
                                } else {
                                    PRO_SLIDERS.iter().position(|&s| s == sid).map(|i| lay.pro_sliders[i])
                                };
                                if let Some(sr) = rect_opt {
                                    let f = ((px - sr.x) as f32 / sr.w.max(1) as f32).clamp(0.0, 1.0);
                                    sid.set_norm(&mut st.cfg, f);
                                    request_preview_async(st, false, false);
                                    repaint = true;
                                }
                            }
                            DragMode::Wipe => {
                                st.wipe_x = ((px - lay.canvas_rect.x) as f32 / lay.canvas_rect.w.max(1) as f32).clamp(0.05, 0.95);
                                request_preview_async(st, false, false);
                                repaint = true;
                            }
                            DragMode::Scrub => {
                                let f = ((px - lay.scrub_track.x) as f32 / lay.scrub_track.w.max(1) as f32).clamp(0.0, 1.0);
                                st.time_s = f as f64 * st.duration_s;
                                request_preview_async(st, false, false);
                                repaint = true;
                            }
                            DragMode::TrimIn => {
                                let f = ((px - lay.scrub_track.x) as f32 / lay.scrub_track.w.max(1) as f32).clamp(0.0, 0.98) as f64;
                                let max_in = st.cfg.trim_out_s.unwrap_or(st.duration_s) - 0.1;
                                st.cfg.trim_in_s = (f * st.duration_s).clamp(0.0, max_in.max(0.0));
                                repaint = true;
                            }
                            DragMode::TrimOut => {
                                let f = ((px - lay.scrub_track.x) as f32 / lay.scrub_track.w.max(1) as f32).clamp(0.02, 1.0) as f64;
                                st.cfg.trim_out_s = Some((f * st.duration_s).max(st.cfg.trim_in_s + 0.1));
                                repaint = true;
                            }
                            DragMode::Brush => {
                                if lay.canvas_rect.contains(px, py) {
                                    let nx = (px - lay.canvas_rect.x) as f32 / lay.canvas_rect.w.max(1) as f32;
                                    let ny = (py - lay.canvas_rect.y) as f32 / lay.canvas_rect.h.max(1) as f32;
                                    st.cfg.manual_mask.paint_circle(nx, ny, 0.045, st.brush_mode);
                                    request_preview_async(st, false, false);
                                    repaint = true;
                                }
                            }
                            DragMode::Compass => {
                                st.cfg.optical.key_dir_override = Some([(px - lay.compass_cx) as f32, (py - lay.compass_cy) as f32]);
                                request_preview_async(st, false, false);
                                repaint = true;
                            }
                            DragMode::SubjectPan => {
                                let dx = (px - st.drag_start_x) as f32 / lay.canvas_rect.w.max(1) as f32;
                                let dy = (py - st.drag_start_y) as f32 / lay.canvas_rect.h.max(1) as f32;
                                st.cfg.optical.subject_offset_x = (st.drag_orig_ox + dx).clamp(-0.6, 0.6);
                                st.cfg.optical.subject_offset_y = (st.drag_orig_oy + dy).clamp(-0.6, 0.6);
                                request_preview_async(st, false, false);
                                repaint = true;
                            }
                            DragMode::None => {
                                let prev_hov = st.hover_slider;
                                st.hover_slider = None;
                                if st.simple_mode {
                                    for (i, sid) in SIMPLE_SLIDERS.iter().enumerate() {
                                        if lay.simple_sliders[i].contains(px, py) { st.hover_slider = Some(*sid); break; }
                                    }
                                } else {
                                    for (i, sid) in PRO_SLIDERS.iter().enumerate() {
                                        if lay.pro_sliders[i].contains(px, py) { st.hover_slider = Some(*sid); break; }
                                    }
                                }
                                if st.hover_slider != prev_hov { repaint = true; }
                            }
                        }
                    }
                }
                if repaint { InvalidateRect(hwnd, null(), 0); }
                0
            }
            WM_LBUTTONUP => {
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        if !matches!(st.drag, DragMode::None) {
                            persist_user_settings(&st.cfg);
                        }
                        st.drag = DragMode::None;
                    }
                }
                ReleaseCapture();
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wp >> 16) as i16) as f32 / 120.0;
                if let Ok(mut g) = APP.lock() {
                    if let Some(st) = g.as_mut() {
                        st.history.push_snapshot(&st.cfg);
                        if let Some(sid) = st.hover_slider {
                            let cur = sid.get_norm(&st.cfg);
                            sid.set_norm(&mut st.cfg, cur + delta * 0.04);
                        } else {
                            st.cfg.optical.subject_scale = (st.cfg.optical.subject_scale + delta * 0.06).clamp(0.45, 1.80);
                        }
                        persist_user_settings(&st.cfg);
                        request_preview_async(st, false, false);
                    }
                }
                InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_DESTROY => {
                KillTimer(hwnd, 1);
                let (thr, enc_thr) = if let Ok(mut g) = APP.lock() {
                    let pair = if let Some(st) = g.as_mut() {
                        persist_user_settings(&st.cfg);
                        st.cancel_flag.store(true, Ordering::Relaxed);
                        if let Ok(mut hs) = st.preview_hwnd_slot.lock() { *hs = 0; }
                        let (lock, cv) = &*st.preview_req;
                        if let Ok(mut slot) = lock.lock() {
                            *slot = Some(PreviewJob {
                                cfg: st.cfg.clone(), time_s: 0.0, view_mode: 0, wipe_x: 0.5,
                                grab_f0: false, auto_match: false, live_webcam: false, shutdown: true,
                            });
                            cv.notify_one();
                        }
                        if !st.back_dc.is_null() && !st.back_old_bmp.is_null() {
                            SelectObject(st.back_dc, st.back_old_bmp);
                            st.back_old_bmp = null_mut();
                        }
                        if !st.back_bmp.is_null() { DeleteObject(st.back_bmp); }
                        if !st.back_dc.is_null() { DeleteDC(st.back_dc); }
                        if !st.font_title.is_null() { DeleteObject(st.font_title); }
                        if !st.font_body.is_null() { DeleteObject(st.font_body); }
                        if !st.font_small.is_null() { DeleteObject(st.font_small); }
                        (st.preview_thr.take(), st.encode_thr.take())
                    } else { (None, None) };
                    *g = None;
                    pair
                } else { (None, None) };
                if let Some(t) = thr { let _ = t.join(); }
                if let Some(t) = enc_thr { let _ = t.join(); }
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    pub fn launch_with_file(initial_path: Option<PathBuf>) -> ExitCode {
        unsafe {
            // Detach console only when launched standalone (double-click Explorer/Shortcut).
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 {
                let _ = FreeConsole();
            }
            enable_dpi_v2();
        }
        let mut cfg = user_settings_path()
            .and_then(|p| CutoutConfig::load_hcut(&p).ok())
            .unwrap_or_default();
        let mut status_msg = "Welcome! 1 Drop Subject -> 2 Pick Swatch/BG -> 3 Click AUTO-MATCH SCENE -> EXPORT VIDEO.  (?=Shortcuts)".to_string();
        if let Some(p) = initial_path {
            let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            if ext == "hcut" {
                if let Ok(loaded) = CutoutConfig::load_hcut(&p) {
                    cfg = loaded;
                    status_msg = format!("Loaded project: {}", p.display());
                }
            } else if is_image_ext(&ext) {
                cfg.bg_path = Some(p.clone());
                cfg.starter_bg = None;
                cfg.bg_kind = CutoutBgKind::Picture3Layer;
                status_msg = format!("Loaded BG: {}", p.display());
            } else {
                cfg.subject_path = Some(p.clone());
                status_msg = format!("Loaded subject: {}", p.display());
            }
        }
        if cfg.bg_path.is_none() && cfg.starter_bg.is_none() {
            cfg.starter_bg = Some(CutoutStarterBg::SunlitLoft);
        }
        let (init_dur, init_fps) = if let Some(sp) = cfg.subject_path.as_ref() {
            let (dur, fn_, fd_, _, _) = probe_video_meta(sp);
            if dur > 0.2 {
                if cfg.fps_num == 30 && cfg.fps_den == 1 {
                    cfg.fps_num = fn_;
                    cfg.fps_den = fd_;
                }
                (dur, (fn_ as f64) / (fd_.max(1) as f64))
            } else {
                (10.0, 30.0)
            }
        } else {
            (10.0, 30.0)
        };
        let sys_dpi = unsafe { query_system_dpi() };
        let sc = (sys_dpi as f32 / 96.0).clamp(1.0, 2.5);
        let hw = probe_cutout_hardware();
        let sess = PreviewSession::default();
        let prev = PreviewFrameResult::default();
        let preview_req = Arc::new((Mutex::new(None), Condvar::new()));
        let preview_hwnd_slot = Arc::new(Mutex::new(0usize));
        let preview_thr = spawn_preview_worker(sess, preview_req.clone(), preview_hwnd_slot.clone());
        if let Ok((lock, cv)) = Ok::<_, ()>(&*preview_req) {
            if let Ok(mut g) = lock.lock() {
                *g = Some(PreviewJob {
                    cfg: cfg.clone(),
                    time_s: 0.0,
                    view_mode: 1,
                    wipe_x: 0.50,
                    grab_f0: false,
                    auto_match: false,
                    live_webcam: false,
                    shutdown: false,
                });
                cv.notify_one();
            }
        }

        let face = to_wide("Segoe UI");
        let font_title = unsafe { CreateFontW((-16.0 * sc).round() as i32, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()) };
        let font_body = unsafe { CreateFontW((-13.0 * sc).round() as i32, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()) };
        let font_small = unsafe { CreateFontW((-11.5 * sc).round() as i32, 0, 0, 0, 500, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()) };

        if let Ok(mut g) = APP.lock() {
            *g = Some(AppState {
                cfg,
                history: CutoutHistory::default(),
                last_encoded_path: None,
                hw,
                preview: prev,
                simple_mode: true,
                view_mode: 1,
                wipe_x: 0.50,
                show_grid: false,
                show_help: false,
                brush_mode: 0,
                playing: false,
                live_webcam: false,
                last_tick: Instant::now(),
                time_s: 0.0,
                duration_s: init_dur,
                src_fps: init_fps,
                dpi: sys_dpi,
                encoding: false,
                installing_models: false,
                encode_frac: 0.0,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                encode_thr: None,
                status_line: status_msg,
                hover_slider: None,
                drag: DragMode::None,
                drag_start_x: 0,
                drag_start_y: 0,
                drag_orig_ox: 0.0,
                drag_orig_oy: 0.0,
                preview_req,
                preview_hwnd_slot,
                preview_thr: Some(preview_thr),
                back_dc: null_mut(), back_bmp: null_mut(), back_old_bmp: null_mut(), back_bits: null_mut(), back_w: 0, back_h: 0,
                font_title, font_body, font_small,
            });
        }

        unsafe {
            let hinst = GetModuleHandleW(null());
            let app_icon = LoadIconW(hinst, 1 as *const u16);
            let cls = to_wide("HyperCutoutStudioV16");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0008 | 0x0003,
                lpfnWndProc: wnd_proc, cbClsExtra: 0, cbWndExtra: 0,
                hInstance: hinst, hIcon: app_icon,
                hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: null_mut(), lpszMenuName: null(),
                lpszClassName: cls.as_ptr(), hIconSm: app_icon,
            };
            RegisterClassExW(&wc);
            let init_w = (1280.0 * sc).round() as i32;
            let init_h = (780.0 * sc).round() as i32;
            let title = to_wide("HyperCutout Studio v1.6 — 2-/3-Layer Cinema Cutout Studio");
            let hwnd = CreateWindowExW(
                0, cls.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT, CW_USEDEFAULT, init_w, init_h, null_mut(), null_mut(), hinst, null_mut(),
            );
            if hwnd.is_null() {
                if let Ok(mut g) = APP.lock() {
                    if let Some(mut st) = g.take() {
                        if let Ok(mut req) = st.preview_req.0.lock() {
                            *req = Some(PreviewJob {
                                cfg: st.cfg.clone(), time_s: 0.0, view_mode: 0, wipe_x: 0.5,
                                grab_f0: false, auto_match: false, live_webcam: false, shutdown: true,
                            });
                        }
                        st.preview_req.1.notify_all();
                        if let Some(th) = st.preview_thr.take() {
                            let _ = th.join();
                        }
                        for f in [st.font_title, st.font_body, st.font_small] {
                            if !f.is_null() {
                                DeleteObject(f);
                            }
                        }
                    }
                }
                return ExitCode::FAILURE;
            }
            ShowWindow(hwnd, 5);
            UpdateWindow(hwnd);
            let mut msg = std::mem::zeroed::<MSG>();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        ExitCode::SUCCESS
    }
}

pub fn launch_studio_gui_with_file(initial_path: Option<PathBuf>) -> std::process::ExitCode {
    #[cfg(windows)]
    {
        win_studio::launch_with_file(initial_path)
    }
    #[cfg(not(windows))]
    {
        let _ = initial_path;
        std::process::ExitCode::SUCCESS
    }
}

pub fn launch_studio_gui() -> std::process::ExitCode {
    launch_studio_gui_with_file(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_hud_simple_pro_and_hidpi_render() {
        let simple = render_studio_hud_smoke_frame_mode(1280, 780, true, 1.0);
        assert_eq!(simple.len(), 1280 * 780 * 4);
        let non_bg_s = simple.chunks_exact(4).filter(|p| p[0] != 0x14 || p[1] != 0x0F || p[2] != 0x0B).count();
        assert!(non_bg_s > 100_000, "Simple HUD looks blank: {non_bg_s}");

        let pro = render_studio_hud_smoke_frame_mode(1280, 780, false, 1.0);
        assert_eq!(pro.len(), 1280 * 780 * 4);

        let lay_hi = StudioLayout::compute_mode(1920, 1170, false, 1.5);
        assert!(lay_hi.canvas_rect.w > 800 && lay_hi.header.h >= 70);
        assert!(lay_hi.pro_sliders[11].y + lay_hi.pro_sliders[11].h <= lay_hi.rail_box.y + lay_hi.rail_box.h);
    }
}

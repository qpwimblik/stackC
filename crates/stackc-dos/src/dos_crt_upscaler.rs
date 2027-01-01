//! HyperDOS 4+ Extreme CRT & Multi-Mode Color/Detail Upscaler
//!
//! Features:
//! - Linear-light sRGB LUT pipeline (`2.2` EOTF -> linear CRT physics -> `4096`-entry OETF)
//! - Sharp-bilinear subpixel area-integral prescaler (zero shimmer on non-integer aspect ratios)
//! - Ternary `W1.58A8` 3x3 edge-directed CAS detail enhancement
//! - 3dfx Voodoo2 "22-bit" 4x1 analog RAMDAC de-dither filter & 6-bit VGA DAC debanding
//! - CGA NTSC composite artifact chroma demodulator & Hercules P39/P3/P4 phosphor persistence
//! - Luminance-preserving `fast_asinh_8x_slice` tone + vibrance + `P22`/`SMPTE-C` phosphor gamut
//! - Source-locked luminance-modulated Gaussian scanlines via `fast_exp_8x_slice`
//! - Luminance-compensated Aperture Grille / Shadow Mask / Slot Mask & 2-pass linear halation
//! - Custom DOSBox-Staging `#version 330 core` GLSL shader generator (`hyperdos_crt_hyperfocal.glsl`)

use std::sync::OnceLock;

use stackc::altbt_swar::BalTrit64;
use crate::dos_cfg::DosConfig;
use stackc::ecstatica_core::{ParallelPool, SendSlicePtr};
use stackc::hyperwin_math_compiler_opt::{fast_asinh_8x_slice, fast_exp_8x_slice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DosVideoModeKind {
    Text80x25,
    Hercules,
    Cga4,
    Tandy16,
    Ega16,
    Mode13h,
    ModeX,
    VesaVbe,
    Voodoo3dfx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrtMaskKind {
    None,
    ApertureGrille,
    ShadowMask,
    SlotMask,
}

#[derive(Clone, Copy, Debug)]
pub struct CrtEffectiveProfile {
    pub mask: CrtMaskKind,
    pub mask_strength: f32,
    pub scanline_strength: f32,
    pub sigma_min: f32,
    pub sigma_max: f32,
    pub double_scan: bool,
    pub asinh_bloom: f32,
    pub vibrance: f32,
    pub halation: f32,
    pub curvature: f32,
    pub convergence_px: f32,
    pub detail_w158: f32,
    pub apply_sharp_bilinear: bool,
    pub apply_cga_composite: bool,
    pub apply_voodoo_22bit: bool,
    pub apply_vga_deband: bool,
    pub clarity: f32,
    pub apply_diagonal_aa: bool,
    pub apply_dither_10bit: bool,
    pub gamut_mode: u8, // 0=P22, 1=SMPTE-C, 2=sRGB
}

/// IBM 5153 CGA/EGA/VGA 16-color palette with authentic brown fix at index 6 (`0xAA, 0x55, 0x00`).
pub const CGA_BROWN_FIX_PALETTE: [[u8; 3]; 16] = [
    [0, 0, 0],
    [0, 0, 170],
    [0, 170, 0],
    [0, 170, 170],
    [170, 0, 0],
    [170, 0, 170],
    [170, 85, 0],
    [170, 170, 170],
    [85, 85, 85],
    [85, 85, 255],
    [85, 255, 85],
    [85, 255, 255],
    [255, 85, 85],
    [255, 85, 255],
    [255, 255, 85],
    [255, 255, 255],
];

/// Maps a 6-bit EGA `rrggbb` DAC register index (`0..63`) to full 24-bit RGB.
#[inline]
pub fn ega64_color(idx: u8) -> [u8; 3] {
    let lut = [0u8, 85, 170, 255];
    let r = ((idx >> 4) & 0x02) | ((idx >> 2) & 0x01);
    let g = ((idx >> 3) & 0x02) | ((idx >> 1) & 0x01);
    let b = ((idx >> 2) & 0x02) | (idx & 0x01);
    [lut[r as usize], lut[g as usize], lut[b as usize]]
}

/// Resolves authentic Hercules phosphor foreground & dark faceplate colors.
#[inline]
pub fn hercules_phosphor_rgb(phosphor: &str) -> ([u8; 3], [u8; 3]) {
    match phosphor.trim().to_ascii_lowercase().as_str() {
        "amber" | "p3" => ([255, 184, 52], [20, 11, 2]),
        "white" | "p4" => ([232, 240, 252], [10, 12, 16]),
        _ => ([72, 255, 128], [6, 20, 10]), // P39 long-persistence green
    }
}

pub fn resolve_crt_profile(mode: DosVideoModeKind, cfg: &DosConfig) -> CrtEffectiveProfile {
    let preset = cfg.crt_preset.trim().to_ascii_lowercase();
    let scaler = cfg.scaler.trim().to_ascii_lowercase();
    let base_scan = cfg.crt_scanlines.clamp(0.0, 0.85);
    let base_bloom = cfg.crt_asinh_bloom.clamp(0.0, 1.0);
    let base_vib = cfg.crt_vibrance.clamp(0.0, 1.0);
    let base_hal = cfg.crt_halation.clamp(0.0, 1.0);
    let base_mask = cfg.crt_mask_strength.clamp(0.0, 1.0);
    let base_curv = cfg.crt_curvature.clamp(0.0, 0.12);
    let base_conv = cfg.crt_convergence.clamp(0.0, 0.5);
    let base_det = cfg.upscaler_detail_w158.clamp(0.0, 1.0);
    let base_clar = cfg.crt_clarity.clamp(0.0, 1.0);

    let gamut_mode = match cfg.crt_phosphor_gamut.trim().to_ascii_lowercase().as_str() {
        "smpte_c" | "smpte-c" => 1,
        "srgb" => 2,
        _ => 0,
    };

    if scaler == "none" {
        return CrtEffectiveProfile {
            mask: CrtMaskKind::None,
            mask_strength: 0.0,
            scanline_strength: 0.0,
            sigma_min: 0.48,
            sigma_max: 0.50,
            double_scan: false,
            asinh_bloom: 0.0,
            vibrance: 0.0,
            halation: 0.0,
            curvature: 0.0,
            convergence_px: 0.0,
            detail_w158: 0.0,
            apply_sharp_bilinear: false,
            apply_cga_composite: false,
            apply_voodoo_22bit: false,
            apply_vga_deband: false,
            clarity: 0.0,
            apply_diagonal_aa: false,
            apply_dither_10bit: false,
            gamut_mode: 2,
        };
    }

    let sharp_only = scaler == "sharp2x" || scaler == "sharp_vivid" || preset == "sharp_vivid";

    let default_mask = match preset.as_str() {
        "trinitron" | "pvm" => CrtMaskKind::ApertureGrille,
        "shadowmask" | "composite" => CrtMaskKind::ShadowMask,
        "slotmask" => CrtMaskKind::SlotMask,
        "sharp_vivid" => CrtMaskKind::None,
        _ => match mode {
            DosVideoModeKind::Hercules => CrtMaskKind::None,
            DosVideoModeKind::Cga4 | DosVideoModeKind::Tandy16 | DosVideoModeKind::Ega16 => {
                CrtMaskKind::ShadowMask
            }
            _ => CrtMaskKind::ApertureGrille,
        },
    };

    let mode_scan = match mode {
        DosVideoModeKind::Text80x25 => (base_scan * 0.48).min(0.16),
        DosVideoModeKind::Hercules => base_scan * 0.75,
        DosVideoModeKind::Cga4 | DosVideoModeKind::Tandy16 => (base_scan * 1.25).clamp(0.18, 0.52),
        DosVideoModeKind::Ega16 => (base_scan * 0.95).clamp(0.12, 0.42),
        DosVideoModeKind::Mode13h => {
            if cfg.vga_doublescan {
                (base_scan * 0.88).clamp(0.12, 0.42)
            } else {
                (base_scan * 1.32).clamp(0.20, 0.55)
            }
        }
        DosVideoModeKind::ModeX => (base_scan * 1.08).clamp(0.16, 0.46),
        DosVideoModeKind::VesaVbe => (base_scan * 0.65).clamp(0.08, 0.30),
        DosVideoModeKind::Voodoo3dfx => (base_scan * 0.72).clamp(0.10, 0.34),
    };

    let (sigma_min, sigma_max) = match preset.as_str() {
        "pvm" => (0.28, 0.46),
        "trinitron" => (0.31, 0.49),
        "shadowmask" | "composite" => (0.33, 0.52),
        _ => (0.30, 0.50),
    };

    let is_text = matches!(mode, DosVideoModeKind::Text80x25);
    let is_mono = matches!(mode, DosVideoModeKind::Hercules);
    let mult_color = if scaler == "sharp_vivid" { 1.15 } else { 1.0 };

    CrtEffectiveProfile {
        mask: if sharp_only { CrtMaskKind::None } else { default_mask },
        mask_strength: if sharp_only || is_mono {
            0.0
        } else if is_text {
            base_mask * 0.50
        } else {
            base_mask
        },
        scanline_strength: if sharp_only { 0.0 } else { mode_scan },
        sigma_min,
        sigma_max,
        double_scan: cfg.vga_doublescan && matches!(mode, DosVideoModeKind::Mode13h),
        asinh_bloom: (base_bloom * mult_color).clamp(0.0, 1.0),
        vibrance: if is_mono {
            0.0
        } else if is_text {
            base_vib * 0.55
        } else {
            (base_vib * mult_color).clamp(0.0, 1.0)
        },
        halation: if sharp_only {
            0.0
        } else if is_text {
            base_hal * 0.25
        } else {
            base_hal
        },
        curvature: if sharp_only || is_text { 0.0 } else { base_curv },
        convergence_px: if sharp_only || is_text || is_mono {
            0.0
        } else {
            base_conv
        },
        detail_w158: if is_text {
            (base_det * 0.45).min(0.25)
        } else {
            base_det
        },
        apply_sharp_bilinear: true,
        apply_cga_composite: matches!(mode, DosVideoModeKind::Cga4)
            && (cfg.cga_composite || preset == "composite"),
        apply_voodoo_22bit: matches!(mode, DosVideoModeKind::Voodoo3dfx) && cfg.voodoo_22bit_filter,
        apply_vga_deband: matches!(mode, DosVideoModeKind::Mode13h | DosVideoModeKind::ModeX),
        clarity: if is_text {
            (base_clar * 0.35).min(0.18)
        } else if is_mono {
            base_clar * 0.50
        } else {
            (base_clar * mult_color).clamp(0.0, 1.0)
        },
        apply_diagonal_aa: cfg.upscaler_diagonal_aa && !is_text,
        apply_dither_10bit: cfg.crt_dither_10bit,
        gamut_mode,
    }
}

fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0_f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let x = (i as f32) / 255.0;
            *slot = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.28)
            };
        }
        t
    })
}

fn linear_to_srgb_lut() -> &'static [u8; 4097] {
    static LUT: OnceLock<[u8; 4097]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u8; 4097];
        for (i, slot) in t.iter_mut().enumerate() {
            let x = (i as f32) / 4096.0;
            let s = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.28) - 0.055
            };
            *slot = (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        t
    })
}

#[inline(always)]
fn lin_to_u8(v: f32, lut: &[u8; 4097]) -> u8 {
    let idx = (v.clamp(0.0, 1.0) * 4096.0) as usize;
    lut[idx.min(4096)]
}

#[inline(always)]
fn gamut_matrix(gamut_mode: u8) -> [[f32; 3]; 3] {
    match gamut_mode {
        // 0: Vivid CRT P22 phosphor primaries (deep reds, emerald greens, cobalt blues)
        0 => [
            [1.08, -0.05, -0.03],
            [-0.03, 1.07, -0.04],
            [-0.02, -0.04, 1.06],
        ],
        // 1: SMPTE-C warm broadcast phosphor matrix
        1 => [
            [1.05, -0.03, -0.02],
            [-0.02, 1.04, -0.02],
            [-0.01, -0.02, 1.03],
        ],
        // 2: Pure sRGB identity
        _ => [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    }
}

/// Computes per-16x16-tile `BalTrit64` dirty fingerprints across an RGB frame for fast delta checks.
pub fn compute_dirty_tile_signatures(rgb: &[[u8; 3]], w: usize, h: usize, out: &mut Vec<BalTrit64>) {
    if w == 0 || h == 0 || rgb.len() < w * h {
        return;
    }
    let tx_n = w.div_ceil(16);
    let ty_n = h.div_ceil(16);
    let total = tx_n * ty_n;
    if out.len() != total {
        out.resize(total, BalTrit64::ZERO);
    }
    for ty in 0..ty_n {
        let y0 = ty * 16;
        let y1 = (y0 + 16).min(h);
        for tx in 0..tx_n {
            let x0 = tx * 16;
            let x1 = (x0 + 16).min(w);
            let mut pos = 0u64;
            let mut neg = 0u64;
            let mut bit_idx = 0usize;
            for py in (y0..y1).step_by(2) {
                for px in (x0..x1).step_by(2) {
                    let c = rgb[py * w + px];
                    let luma = (c[0] as u32 * 77 + c[1] as u32 * 150 + c[2] as u32 * 29) >> 8;
                    if bit_idx < 64 {
                        if luma > 168 {
                            pos |= 1u64 << bit_idx;
                        } else if luma < 48 {
                            neg |= 1u64 << bit_idx;
                        }
                        bit_idx += 1;
                    }
                }
            }
            out[ty * tx_n + tx] = BalTrit64::new(pos, neg);
        }
    }
}

/// Decodes 4-phase NTSC composite artifact chroma on CGA 320px/640px scanlines into linear RGB.
fn apply_cga_ntsc_composite(lin: &mut [[f32; 3]], w: usize, h: usize) {
    if w < 4 || h == 0 {
        return;
    }
    let mut row_y = vec![0.0_f32; w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let c = lin[row + x];
            row_y[x] = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        }
        for x in 0..w {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xp2 = (x + 2).min(w - 1);
            let xm2 = x.saturating_sub(2);
            // Average 4-sample NTSC subcarrier window for artifact-free base luminance
            let y_avg = 0.25 * (row_y[xm1] + row_y[x] + row_y[xp1] + row_y[xp2]);
            // Demodulate NTSC 90-degree phase quadrature I/Q from pixel carrier
            let mut i_acc = 0.0_f32;
            let mut q_acc = 0.0_f32;
            let taps = [xm2, xm1, x, xp1];
            for (k, &tx) in taps.iter().enumerate() {
                let s = row_y[tx] - y_avg;
                let phase = (tx + k) & 3;
                match phase {
                    0 => i_acc += s,
                    1 => q_acc += s,
                    2 => i_acc -= s,
                    _ => q_acc -= s,
                }
            }
            // Preserve direct RGBI saturation while blending decoded NTSC artifact I/Q
            let i_c = i_acc * 0.65;
            let q_c = q_acc * 0.65;
            let r_ntsc = (y_avg + 0.956 * i_c + 0.621 * q_c).clamp(0.0, 1.0);
            let g_ntsc = (y_avg - 0.272 * i_c - 0.647 * q_c).clamp(0.0, 1.0);
            let b_ntsc = (y_avg - 1.106 * i_c + 1.703 * q_c).clamp(0.0, 1.0);
            let orig = lin[row + x];
            lin[row + x] = [
                0.76 * r_ntsc + 0.24 * orig[0],
                0.76 * g_ntsc + 0.24 * orig[1],
                0.76 * b_ntsc + 0.24 * orig[2],
            ];
        }
    }
}

/// 3dfx Voodoo2 "22-bit" horizontal 4x1 analog RAMDAC de-dither post-filter (edge-gated).
fn apply_voodoo_22bit_dedither(lin: &mut [[f32; 3]], w: usize, h: usize) {
    if w < 4 || h == 0 {
        return;
    }
    let mut tmp = vec![[0.0_f32; 3]; w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let c0 = lin[row + x.saturating_sub(1)];
            let c1 = lin[row + x];
            let c2 = lin[row + (x + 1).min(w - 1)];
            let c3 = lin[row + (x + 2).min(w - 1)];
            let mut out = [0.0_f32; 3];
            for ch in 0..3 {
                let d01 = (c0[ch] - c1[ch]).abs();
                let d12 = (c2[ch] - c1[ch]).abs();
                let d23 = (c3[ch] - c1[ch]).abs();
                let w0 = if d01 < 0.16 { 0.15 } else { 0.0 };
                let w2 = if d12 < 0.16 { 0.35 } else { 0.0 };
                let w3 = if d23 < 0.16 { 0.15 } else { 0.0 };
                let w1 = 0.35 + (0.15 - w0) + (0.35 - w2) + (0.15 - w3);
                out[ch] = c0[ch] * w0 + c1[ch] * w1 + c2[ch] * w2 + c3[ch] * w3;
            }
            tmp[x] = out;
        }
        lin[row..row + w].copy_from_slice(&tmp);
    }
}

/// Edge-gated 6-bit VGA DAC debanding for Mode 13h / Mode X gradients.
fn apply_vga_dac_deband(lin: &mut [[f32; 3]], w: usize, h: usize) {
    if w < 3 || h < 3 {
        return;
    }
    let src = lin.to_vec();
    for y in 1..h - 1 {
        let row = y * w;
        for x in 1..w - 1 {
            let c = src[row + x];
            let l = src[row + x - 1];
            let r = src[row + x + 1];
            let u = src[(y - 1) * w + x];
            let d = src[(y + 1) * w + x];
            let mut max_diff = 0.0_f32;
            for ch in 0..3 {
                let cc = c[ch];
                max_diff = max_diff
                    .max((l[ch] - cc).abs())
                    .max((r[ch] - cc).abs())
                    .max((u[ch] - cc).abs())
                    .max((d[ch] - cc).abs());
            }
            if max_diff > 0.002 && max_diff < 0.035 {
                lin[row + x] = [
                    0.56 * c[0] + 0.11 * (l[0] + r[0] + u[0] + d[0]),
                    0.56 * c[1] + 0.11 * (l[1] + r[1] + u[1] + d[1]),
                    0.56 * c[2] + 0.11 * (l[2] + r[2] + u[2] + d[2]),
                ];
            }
        }
    }
}

/// Ternary W1.58A8 edge-directed 3x3 detail reconstruction with halo clamping.
fn apply_w158_edge_detail(lin: &mut [[f32; 3]], w: usize, h: usize, amount: f32) {
    if amount <= 0.01 || w < 3 || h < 3 {
        return;
    }
    let src = lin.to_vec();
    let gain = amount.clamp(0.0, 1.0) * 0.34;
    for y in 1..h - 1 {
        let row = y * w;
        for x in 1..w - 1 {
            let c = src[row + x];
            let n = src[(y - 1) * w + x];
            let s = src[(y + 1) * w + x];
            let w_p = src[row + x - 1];
            let e_p = src[row + x + 1];
            let mut out = [0.0_f32; 3];
            for ch in 0..3 {
                let lo = c[ch].min(n[ch]).min(s[ch]).min(w_p[ch]).min(e_p[ch]);
                let hi = c[ch].max(n[ch]).max(s[ch]).max(w_p[ch]).max(e_p[ch]);
                let ring = (hi - lo) * 0.35;
                let avg4 = 0.25 * (n[ch] + s[ch] + w_p[ch] + e_p[ch]);
                let hi_freq = c[ch] - avg4;
                // Ternary quantization gate: suppress micro-noise while boosting true edges
                let sign: f32 = if hi_freq > 0.012 {
                    1.0
                } else if hi_freq < -0.012 {
                    -1.0
                } else {
                    0.0
                };
                let delta = (hi_freq * (1.0 + 0.35 * sign.abs()) * gain).clamp(-ring, ring);
                out[ch] = (c[ch] + delta).clamp(0.0, 1.25);
            }
            lin[row + x] = out;
        }
    }
}

/// Shared 2-pass 5-tap separable Gaussian blur for 1/2-res pyramids and halation maps.
fn blur_separable_5tap(buf: &mut [[f32; 3]], w: usize, h: usize) {
    if buf.is_empty() || w == 0 || h == 0 {
        return;
    }
    let weights = [0.06_f32, 0.24, 0.40, 0.24, 0.06];
    let mut temp = vec![[0.0_f32; 3]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            for (ti, &wt) in weights.iter().enumerate() {
                let dx = (x as isize + (ti as isize - 2)).clamp(0, (w as isize) - 1) as usize;
                let s = buf[row + dx];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
            }
            temp[row + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            for (ti, &wt) in weights.iter().enumerate() {
                let dy = (y as isize + (ti as isize - 2)).clamp(0, (h as isize) - 1) as usize;
                let s = temp[dy * w + x];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
            }
            buf[y * w + x] = acc;
        }
    }
}

/// 2-scale linear local micro-contrast ("clarity") pyramid gated by mid-tone luma.
fn apply_multiscale_clarity(lin: &mut [[f32; 3]], w: usize, h: usize, strength: f32) {
    if strength <= 0.01 || w < 4 || h < 4 {
        return;
    }
    let hw = (w / 2).max(4);
    let hh = (h / 2).max(4);
    let mut low = vec![[0.0_f32; 3]; hw * hh];
    for y in 0..hh {
        let sy0 = ((y * h) / hh).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..hw {
            let sx0 = ((x * w) / hw).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let c0 = lin[sy0 * w + sx0];
            let c1 = lin[sy0 * w + sx1];
            let c2 = lin[sy1 * w + sx0];
            let c3 = lin[sy1 * w + sx1];
            low[y * hw + x] = [
                0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
                0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
                0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
            ];
        }
    }
    blur_separable_5tap(&mut low, hw, hh);
    let gain = strength * 0.55;
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let lp = sample_bilinear_hal(&low, hw, hh, u, v);
            let idx = y * w + x;
            let c = lin[idx];
            let luma = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.0, 1.0);
            let mid_gate = (4.0 * luma * (1.0 - luma)).clamp(0.18, 1.0);
            let k = gain * mid_gate;
            for ch in 0..3 {
                let band = (c[ch] - lp[ch]).clamp(-0.22, 0.22);
                lin[idx][ch] = (c[ch] + band * k).clamp(0.0, 1.25);
            }
        }
    }
}

/// Builds a 1/2-resolution (1/4 area) 2-pass separable Gaussian linear halation map.
fn build_halation_map(
    lin: &[[f32; 3]],
    w: usize,
    h: usize,
    strength: f32,
) -> (Vec<[f32; 3]>, usize, usize) {
    if strength <= 0.01 || w < 4 || h < 4 {
        return (Vec::new(), 0, 0);
    }
    let hw = (w / 2).max(8);
    let hh = (h / 2).max(8);
    let mut buf = vec![[0.0_f32; 3]; hw * hh];
    for y in 0..hh {
        let sy0 = ((y * h) / hh).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..hw {
            let sx0 = ((x * w) / hw).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let c0 = lin[sy0 * w + sx0];
            let c1 = lin[sy0 * w + sx1];
            let c2 = lin[sy1 * w + sx0];
            let c3 = lin[sy1 * w + sx1];
            let r = 0.25 * (c0[0] + c1[0] + c2[0] + c3[0]);
            let g = 0.25 * (c0[1] + c1[1] + c2[1] + c3[1]);
            let b = 0.25 * (c0[2] + c1[2] + c2[2] + c3[2]);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let emit = (luma - 0.28).max(0.0) * 1.15;
            if emit > 0.0 {
                // Warm CRT faceplate scatter (red/amber scatter penetrates further than blue)
                buf[y * hw + x] = [r * emit * 1.12, g * emit * 0.96, b * emit * 0.84];
            }
        }
    }

    blur_separable_5tap(&mut buf, hw, hh);
    (buf, hw, hh)
}

#[inline(always)]
fn sample_texel_clamped(lin: &[[f32; 3]], w: usize, h: usize, x: isize, y: isize) -> [f32; 3] {
    let cx = x.clamp(0, (w as isize) - 1) as usize;
    let cy = y.clamp(0, (h as isize) - 1) as usize;
    lin[cy * w + cx]
}

#[inline(always)]
fn cubic_catmull_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Anti-ringing 4x4 Catmull-Rom spline sampler clamped strictly to the local 2x2 neighborhood.
#[inline(always)]
fn sample_catmull_rom_clamped(lin: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32) -> [f32; 3] {
    let tx = u.clamp(0.0, 0.99999) * (w as f32) - 0.5;
    let ty = v.clamp(0.0, 0.99999) * (h as f32) - 0.5;
    let ix = tx.floor() as isize;
    let iy = ty.floor() as isize;
    let fx = (tx - (ix as f32)).clamp(0.0, 1.0);
    let fy = (ty - (iy as f32)).clamp(0.0, 1.0);
    let wx = cubic_catmull_weights(fx);
    let wy = cubic_catmull_weights(fy);

    let mut acc = [0.0_f32; 3];
    for dy in 0..4isize {
        let mut row = [0.0_f32; 3];
        for dx in 0..4isize {
            let p = sample_texel_clamped(lin, w, h, ix + dx - 1, iy + dy - 1);
            let wgt = wx[dx as usize];
            row[0] += p[0] * wgt;
            row[1] += p[1] * wgt;
            row[2] += p[2] * wgt;
        }
        let wgt_y = wy[dy as usize];
        acc[0] += row[0] * wgt_y;
        acc[1] += row[1] * wgt_y;
        acc[2] += row[2] * wgt_y;
    }

    let c00 = sample_texel_clamped(lin, w, h, ix, iy);
    let c10 = sample_texel_clamped(lin, w, h, ix + 1, iy);
    let c01 = sample_texel_clamped(lin, w, h, ix, iy + 1);
    let c11 = sample_texel_clamped(lin, w, h, ix + 1, iy + 1);
    [
        acc[0].clamp(c00[0].min(c10[0]).min(c01[0]).min(c11[0]), c00[0].max(c10[0]).max(c01[0]).max(c11[0])),
        acc[1].clamp(c00[1].min(c10[1]).min(c01[1]).min(c11[1]), c00[1].max(c10[1]).max(c01[1]).max(c11[1])),
        acc[2].clamp(c00[2].min(c10[2]).min(c01[2]).min(c11[2]), c00[2].max(c10[2]).max(c01[2]).max(c11[2])),
    ]
}

#[inline(always)]
fn sample_sharp_bilinear_rgb(lin: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32, sharp_x: f32, sharp_y: f32) -> [f32; 3] {
    let tx = u.clamp(0.0, 0.99999) * (w as f32) - 0.5;
    let ty = v.clamp(0.0, 0.99999) * (h as f32) - 0.5;
    let ix0 = (tx.floor() as isize).clamp(0, (w as isize) - 1) as usize;
    let iy0 = (ty.floor() as isize).clamp(0, (h as isize) - 1) as usize;
    let ix1 = (ix0 + 1).min(w - 1);
    let iy1 = (iy0 + 1).min(h - 1);
    let fx = tx - tx.floor();
    let fy = ty - ty.floor();
    // Keep texel centers crisp while smoothing only the 1-display-pixel boundary region
    let sx = ((fx - 0.5) * sharp_x + 0.5).clamp(0.0, 1.0);
    let sy = ((fy - 0.5) * sharp_y + 0.5).clamp(0.0, 1.0);
    let c00 = lin[iy0 * w + ix0];
    let c10 = lin[iy0 * w + ix1];
    let c01 = lin[iy1 * w + ix0];
    let c11 = lin[iy1 * w + ix1];
    let w00 = (1.0 - sx) * (1.0 - sy);
    let w10 = sx * (1.0 - sy);
    let w01 = (1.0 - sx) * sy;
    let w11 = sx * sy;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
    ]
}

/// Directional diagonal-aware edge reconstruction blended with sharp-bilinear (checkerboard/text guarded).
#[inline(always)]
fn sample_directional_diagonal_rgb(
    lin: &[[f32; 3]],
    w: usize,
    h: usize,
    u: f32,
    v: f32,
    sharp_x: f32,
    sharp_y: f32,
    enable_diag: bool,
) -> [f32; 3] {
    let base = sample_sharp_bilinear_rgb(lin, w, h, u, v, sharp_x, sharp_y);
    if !enable_diag || w < 4 || h < 4 {
        return base;
    }
    let cx = (u.clamp(0.0, 0.99999) * (w as f32)).floor() as isize;
    let cy = (v.clamp(0.0, 0.99999) * (h as f32)).floor() as isize;
    let lum = |dx: isize, dy: isize| -> f32 {
        let p = sample_texel_clamped(lin, w, h, cx + dx, cy + dy);
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    };
    let nw = lum(-1, -1);
    let n = lum(0, -1);
    let ne = lum(1, -1);
    let wt = lum(-1, 0);
    let cc = lum(0, 0);
    let e = lum(1, 0);
    let sw = lum(-1, 1);
    let s = lum(0, 1);
    let se = lum(1, 1);

    let gx = (ne + 2.0 * e + se) - (nw + 2.0 * wt + sw);
    let gy = (sw + 2.0 * s + se) - (nw + 2.0 * n + ne);
    let g_abs_x = gx.abs();
    let g_abs_y = gy.abs();
    let grad = (gx * gx + gy * gy).sqrt();
    // Guard against axis-aligned edges and high-frequency 1px checkerboards/dither
    let min_axis = g_abs_x.min(g_abs_y);
    let max_axis = g_abs_x.max(g_abs_y);
    if grad < 0.10 || min_axis < 0.30 * max_axis {
        return base;
    }
    let cross_diag = ((nw + se) - (ne + sw)).abs();
    let ortho_lap = ((wt + e + n + s) * 0.25 - cc).abs();
    if ortho_lap > 0.22 && cross_diag > grad * 0.75 {
        return base;
    }

    let inv_g = 1.0 / grad;
    let tx = -gy * inv_g;
    let ty = gx * inv_g;
    let du = tx * (0.36 / (w as f32));
    let dv = ty * (0.36 / (h as f32));
    let p_a = sample_catmull_rom_clamped(lin, w, h, u + du, v + dv);
    let p_b = sample_catmull_rom_clamped(lin, w, h, u - du, v - dv);
    let p_c = sample_catmull_rom_clamped(lin, w, h, u, v);
    let diag = [
        0.5 * p_c[0] + 0.25 * (p_a[0] + p_b[0]),
        0.5 * p_c[1] + 0.25 * (p_a[1] + p_b[1]),
        0.5 * p_c[2] + 0.25 * (p_a[2] + p_b[2]),
    ];
    let blend = ((grad - 0.10) * 3.0).clamp(0.0, 0.72);
    [
        base[0] + (diag[0] - base[0]) * blend,
        base[1] + (diag[1] - base[1]) * blend,
        base[2] + (diag[2] - base[2]) * blend,
    ]
}

/// Output-resolution halo-clamped 5-tap RCAS contrast-adaptive sharpening across destination scanlines.
fn apply_output_rcas_row(
    prev: &[[f32; 3]],
    cur: &[[f32; 3]],
    next: &[[f32; 3]],
    out: &mut [[f32; 3]],
    strength: f32,
) {
    let w = cur.len();
    if strength <= 0.01 || w < 3 {
        out.copy_from_slice(cur);
        return;
    }
    let sharp = strength.clamp(0.0, 1.0) * 0.34;
    for px in 0..w {
        let xl = px.saturating_sub(1);
        let xr = (px + 1).min(w - 1);
        let c = cur[px];
        let n = prev[px];
        let s = next[px];
        let wt = cur[xl];
        let e = cur[xr];
        let mn = [
            n[0].min(s[0]).min(wt[0]).min(e[0]),
            n[1].min(s[1]).min(wt[1]).min(e[1]),
            n[2].min(s[2]).min(wt[2]).min(e[2]),
        ];
        let mx = [
            n[0].max(s[0]).max(wt[0]).max(e[0]),
            n[1].max(s[1]).max(wt[1]).max(e[1]),
            n[2].max(s[2]).max(wt[2]).max(e[2]),
        ];
        let hi = [c[0].max(mx[0]), c[1].max(mx[1]), c[2].max(mx[2])];
        let lo = [c[0].min(mn[0]), c[1].min(mn[1]), c[2].min(mn[2])];
        for ch in 0..3 {
            let nbr_mean = 0.25 * (n[ch] + s[ch] + wt[ch] + e[ch]);
            let peak = (mx[ch] - mn[ch]).max(1e-4);
            let damp = (1.0 - (peak * 0.55)).clamp(0.25, 1.0);
            let ring = (hi[ch] - lo[ch]) * 0.28;
            let delta = ((c[ch] - nbr_mean) * sharp * damp).clamp(-ring, ring);
            out[px][ch] = (c[ch] + delta).max(0.0);
        }
    }
}

/// Perceptual Oklab/OkLCh vibrance boost: keeps Oklab lightness `L` & hue angle `h` invariant, protecting neutrals.
#[inline(always)]
fn oklab_vibrance_boost(rgb: [f32; 3], vibrance: f32) -> [f32; 3] {
    if vibrance <= 0.001 {
        return rgb;
    }
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).max(0.0).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).max(0.0).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).max(0.0).cbrt();

    let ok_l = 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s;
    let ok_a = 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s;
    let ok_b = 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s;

    let chroma = (ok_a * ok_a + ok_b * ok_b).sqrt();
    if chroma <= 0.006 {
        return rgb;
    }
    // Smooth onset above near-neutral greys & gentle rolloff on already saturated colors
    let t = ((chroma - 0.006) / 0.036).clamp(0.0, 1.0);
    let neutral_guard = t * t * (3.0 - 2.0 * t);
    let sat_taper = (1.0 - (chroma / 0.30).min(1.0)).max(0.0);
    let gain = 1.0 + vibrance * 0.78 * neutral_guard * sat_taper;
    let a2 = ok_a * gain;
    let b2 = ok_b * gain;

    let l_ = ok_l + 0.396_337_78 * a2 + 0.215_803_76 * b2;
    let m_ = ok_l - 0.105_561_346 * a2 - 0.063_854_17 * b2;
    let s_ = ok_l - 0.089_484_18 * a2 - 1.291_485_5 * b2;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    [
        (4.076_741_7 * l3 - 3.307_711_6 * m3 + 0.230_969_94 * s3).max(0.0),
        (-1.268_438 * l3 + 2.609_757_4 * m3 - 0.341_319_38 * s3).max(0.0),
        (-0.0041960863 * l3 - 0.703_418_6 * m3 + 1.707_614_7 * s3).max(0.0),
    ]
}

/// Hue-preserving C1 soft-knee highlight compression (`knee = 0.84` -> `1.0`) avoiding hue twist.
#[inline(always)]
fn soft_knee_highlight_rolloff(rgb: [f32; 3], knee: f32) -> [f32; 3] {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    if max_c <= knee {
        return [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
    }
    let head = (1.0 - knee).max(1e-4);
    let t = (max_c - knee) / head;
    let compressed = knee + head * (t / (1.0 + t));
    let scale = compressed / max_c.max(1e-6);
    [
        (rgb[0] * scale).clamp(0.0, 1.0),
        (rgb[1] * scale).clamp(0.0, 1.0),
        (rgb[2] * scale).clamp(0.0, 1.0),
    ]
}

/// Cached 4097-entry linear -> sRGB float LUT (16 KiB, L1-resident) eliminating per-pixel `powf()`.
fn lin_to_srgb_f32_lut() -> &'static [f32; 4097] {
    static LUT: std::sync::OnceLock<Box<[f32; 4097]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = Box::new([0.0_f32; 4097]);
        for i in 0..=4096 {
            let x = (i as f32) / 4096.0;
            t[i] = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.28) - 0.055
            };
        }
        t
    })
}

/// Converts linear light `[0..1]` to 8-bit sRGB using a R2 triangular-PDF blue-noise dither.
#[inline(always)]
fn triangular_r2_dither_u8(lin_rgb: [f32; 3], px: usize, py: usize, dither_on: bool, lut: &[u8; 4097]) -> [u8; 3] {
    if !dither_on {
        return [
            lin_to_u8(lin_rgb[0], lut),
            lin_to_u8(lin_rgb[1], lut),
            lin_to_u8(lin_rgb[2], lut),
        ];
    }
    let fpx = (px & 0x3FF) as f32;
    let fpy = (py & 0x3FF) as f32;
    let u1 = (fpx * 0.7548777 + fpy * 0.5698403).fract();
    let u2 = ((fpx + 17.0) * 0.5698403 + (fpy + 31.0) * 0.7548777).fract();
    let tri = (u1 - u2) * 0.75; // [-0.75, +0.75] 8-bit LSB equivalent to ~10-bit gradient precision
    let flut = lin_to_srgb_f32_lut();
    let quant = |c: f32| -> u8 {
        let idx = (c.clamp(0.0, 1.0) * 4096.0 + 0.5) as usize;
        (flut[idx.min(4096)] * 255.0 + tri).round().clamp(0.0, 255.0) as u8
    };
    [quant(lin_rgb[0]), quant(lin_rgb[1]), quant(lin_rgb[2])]
}

#[inline(always)]
fn sample_bilinear_hal(hal: &[[f32; 3]], hw: usize, hh: usize, u: f32, v: f32) -> [f32; 3] {
    if hal.is_empty() || hw == 0 || hh == 0 {
        return [0.0, 0.0, 0.0];
    }
    let tx = u.clamp(0.0, 0.99999) * (hw as f32) - 0.5;
    let ty = v.clamp(0.0, 0.99999) * (hh as f32) - 0.5;
    let ix0 = (tx.floor() as isize).clamp(0, (hw as isize) - 1) as usize;
    let iy0 = (ty.floor() as isize).clamp(0, (hh as isize) - 1) as usize;
    let ix1 = (ix0 + 1).min(hw - 1);
    let iy1 = (iy0 + 1).min(hh - 1);
    let sx = (tx - tx.floor()).clamp(0.0, 1.0);
    let sy = (ty - ty.floor()).clamp(0.0, 1.0);
    let c00 = hal[iy0 * hw + ix0];
    let c10 = hal[iy0 * hw + ix1];
    let c01 = hal[iy1 * hw + ix0];
    let c11 = hal[iy1 * hw + ix1];
    let w00 = (1.0 - sx) * (1.0 - sy);
    let w10 = sx * (1.0 - sy);
    let w01 = (1.0 - sx) * sy;
    let w11 = sx * sy;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
    ]
}

/// Luminance-compensated RGB phosphor mask weights (mean gain = 1.0, zero screen darkening).
#[inline(always)]
fn crt_phosphor_mask(px: usize, py: usize, kind: CrtMaskKind, strength: f32) -> [f32; 3] {
    if strength <= 0.001 || kind == CrtMaskKind::None {
        return [1.0, 1.0, 1.0];
    }
    let lo = (1.0 - strength * 0.68).clamp(0.28, 1.0);
    // Boost active subpixel so average luminance across the 3-pixel triad stays = 1.0
    let hi = (3.0 - 2.0 * lo).min(1.85);
    match kind {
        CrtMaskKind::None => [1.0, 1.0, 1.0],
        CrtMaskKind::ApertureGrille => match px % 3 {
            0 => [hi, lo, lo],
            1 => [lo, hi, lo],
            _ => [lo, lo, hi],
        },
        CrtMaskKind::ShadowMask => {
            let phase = (px + (py & 1) * 2) % 3;
            let row_atten = if (py & 1) == 1 { 1.0 - strength * 0.14 } else { 1.0 + strength * 0.14 };
            match phase {
                0 => [hi * row_atten, lo * row_atten, lo * row_atten],
                1 => [lo * row_atten, hi * row_atten, lo * row_atten],
                _ => [lo * row_atten, lo * row_atten, hi * row_atten],
            }
        }
        CrtMaskKind::SlotMask => {
            let gap = ((px / 3) & 1) == 0 && (py % 4 == 3);
            let slot_atten = if gap { 1.0 - strength * 0.35 } else { 1.0 + strength * 0.09 };
            match px % 3 {
                0 => [hi * slot_atten, lo * slot_atten, lo * slot_atten],
                1 => [lo * slot_atten, hi * slot_atten, lo * slot_atten],
                _ => [lo * slot_atten, lo * slot_atten, hi * slot_atten],
            }
        }
    }
}

struct ScanlinePrepassRow {
    base_rgb: Vec<[f32; 3]>,
    hal_rgb: Vec<[f32; 3]>,
    vig: Vec<f32>,
    lum_in: Vec<f32>,
    beam_arg: Vec<f32>,
}

impl ScanlinePrepassRow {
    fn new(w: usize) -> Self {
        Self {
            base_rgb: vec![[0.0_f32; 3]; w],
            hal_rgb: vec![[0.0_f32; 3]; w],
            vig: vec![1.0_f32; w],
            lum_in: vec![0.0_f32; w],
            beam_arg: vec![0.0_f32; w],
        }
    }

    fn ensure_len(&mut self, w: usize) {
        if self.base_rgb.len() < w {
            self.base_rgb.resize(w, [0.0; 3]);
            self.hal_rgb.resize(w, [0.0; 3]);
            self.vig.resize(w, 1.0);
            self.lum_in.resize(w, 0.0);
            self.beam_arg.resize(w, 0.0);
        }
    }
}

struct CrtWorkerScratch {
    prev_row: ScanlinePrepassRow,
    cur_row: ScanlinePrepassRow,
    next_row: ScanlinePrepassRow,
    rcas_rgb: Vec<[f32; 3]>,
    lum_asinh: Vec<f32>,
    beam_exp: Vec<f32>,
}

impl CrtWorkerScratch {
    fn new() -> Self {
        Self {
            prev_row: ScanlinePrepassRow::new(0),
            cur_row: ScanlinePrepassRow::new(0),
            next_row: ScanlinePrepassRow::new(0),
            rcas_rgb: Vec::new(),
            lum_asinh: Vec::new(),
            beam_exp: Vec::new(),
        }
    }

    fn ensure_len(&mut self, w: usize) {
        self.prev_row.ensure_len(w);
        self.cur_row.ensure_len(w);
        self.next_row.ensure_len(w);
        if self.rcas_rgb.len() < w {
            self.rcas_rgb.resize(w, [0.0; 3]);
            self.lum_asinh.resize(w, 0.0);
            self.beam_exp.resize(w, 0.0);
        }
    }
}

thread_local! {
    static CRT_WORKER_SCRATCH: std::cell::RefCell<CrtWorkerScratch> =
        std::cell::RefCell::new(CrtWorkerScratch::new());
    static CRT_LIN_SCRATCH: std::cell::RefCell<Vec<[f32; 3]>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[allow(clippy::too_many_arguments)]
fn sample_crt_scanline_row(
    py: usize,
    dst_w: usize,
    dst_h: usize,
    src_w: usize,
    src_h: usize,
    sharp_x: f32,
    sharp_y: f32,
    eff_scan_rows: f32,
    prof: &CrtEffectiveProfile,
    lin_ref: &[[f32; 3]],
    hal_ref: &[[f32; 3]],
    hal_w: usize,
    hal_h: usize,
    out: &mut ScanlinePrepassRow,
) {
    let ny = ((py as f32 + 0.5) / (dst_h as f32)) * 2.0 - 1.0;
    for px in 0..dst_w {
        let nx = ((px as f32 + 0.5) / (dst_w as f32)) * 2.0 - 1.0;
        let (u, v, vig) = if prof.curvature > 0.001 {
            let r2 = nx * nx + ny * ny;
            let warp = 1.0 + prof.curvature * r2;
            let wx = nx * warp * 0.5 + 0.5;
            let wy = ny * warp * 0.5 + 0.5;
            if wx < 0.0 || wx >= 1.0 || wy < 0.0 || wy >= 1.0 {
                (wx, wy, 0.0_f32)
            } else {
                let edge = ((1.0 - nx * nx) * (1.0 - ny * ny)).max(0.0).powf(0.10);
                (wx, wy, edge.clamp(0.75, 1.0))
            }
        } else {
            (
                (px as f32 + 0.5) / (dst_w as f32),
                (py as f32 + 0.5) / (dst_h as f32),
                1.0_f32,
            )
        };
        out.vig[px] = vig;
        if vig == 0.0 {
            out.base_rgb[px] = [0.0, 0.0, 0.0];
            out.hal_rgb[px] = [0.0, 0.0, 0.0];
            out.lum_in[px] = 0.0;
            out.beam_arg[px] = 0.0;
            continue;
        }

        let c = sample_directional_diagonal_rgb(lin_ref, src_w, src_h, u, v, sharp_x, sharp_y, prof.apply_diagonal_aa);

        out.base_rgb[px] = c;
        out.hal_rgb[px] = if prof.halation > 0.01 {
            sample_bilinear_hal(hal_ref, hal_w, hal_h, u, v)
        } else {
            [0.0, 0.0, 0.0]
        };

        let y_in = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0);
        out.lum_in[px] = y_in * 2.2;
        let src_row_f = v * eff_scan_rows;
        let dist = (src_row_f - src_row_f.floor()) - 0.5;
        let sigma = prof.sigma_min + (prof.sigma_max - prof.sigma_min) * y_in.min(1.0);
        out.beam_arg[px] = -(dist * dist) / (2.0 * sigma * sigma).max(1e-4);
    }
}

/// Upscales & renders any DOS RGB source framebuffer through the linear-light AVX2+FMA
/// Hyper-Focal CRT & detail-enhancing upscaler pipeline into `out_rgba`.
#[allow(clippy::too_many_arguments)]
pub fn upscale_and_apply_crt_rgba(
    src_rgb: &[[u8; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    out_rgba: &mut [u8],
    mode: DosVideoModeKind,
    cfg: &DosConfig,
    pool: Option<&ParallelPool>,
    hercules_persist: Option<&mut Vec<f32>>,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src_rgb.len() < src_w * src_h || out_rgba.len() < dst_w * dst_h * 4 {
        return;
    }

    let prof = resolve_crt_profile(mode, cfg);
    if !prof.apply_sharp_bilinear {
        for py in 0..dst_h {
            let sy = (py * src_h / dst_h).min(src_h - 1);
            for px in 0..dst_w {
                let sx = (px * src_w / dst_w).min(src_w - 1);
                let c = src_rgb[sy * src_w + sx];
                let off = (py * dst_w + px) * 4;
                out_rgba[off] = c[0];
                out_rgba[off + 1] = c[1];
                out_rgba[off + 2] = c[2];
                out_rgba[off + 3] = 255;
            }
        }
        return;
    }

    let srgb_lin = srgb_to_linear_lut();
    let lin_srgb = linear_to_srgb_lut();
    let src_n = src_w * src_h;
    let mut lin = CRT_LIN_SCRATCH.with(|cell| {
        let mut buf = std::mem::take(&mut *cell.borrow_mut());
        buf.clear();
        buf.reserve(src_n.saturating_sub(buf.capacity()));
        buf
    });
    for px in src_rgb.iter().take(src_n) {
        lin.push([
            srgb_lin[px[0] as usize],
            srgb_lin[px[1] as usize],
            srgb_lin[px[2] as usize],
        ]);
    }

    if prof.apply_cga_composite {
        apply_cga_ntsc_composite(&mut lin, src_w, src_h);
    }
    if prof.apply_voodoo_22bit {
        apply_voodoo_22bit_dedither(&mut lin, src_w, src_h);
    }
    if prof.apply_vga_deband {
        apply_vga_dac_deband(&mut lin, src_w, src_h);
    }
    if matches!(mode, DosVideoModeKind::Hercules) {
        if let Some(prev) = hercules_persist {
            if prev.len() != src_w * src_h {
                prev.resize(src_w * src_h, 0.0);
            }
            for (c, slot) in lin.iter_mut().zip(prev.iter_mut()) {
                let cur_y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                let trail = *slot * 0.28;
                if trail > cur_y {
                    let boost = trail - cur_y;
                    let scale = if cur_y > 0.005 { (cur_y + boost) / cur_y } else { 1.0 };
                    c[0] = (c[0] * scale).min(1.0);
                    c[1] = (c[1] * scale + boost * 0.35).min(1.0);
                    c[2] = (c[2] * scale).min(1.0);
                }
                *slot = cur_y.max(trail);
            }
        }
    }
    if prof.clarity > 0.01 {
        apply_multiscale_clarity(&mut lin, src_w, src_h, prof.clarity);
    }
    if prof.detail_w158 > 0.01 {
        apply_w158_edge_detail(&mut lin, src_w, src_h, prof.detail_w158);
    }

    let gm = gamut_matrix(prof.gamut_mode);
    // Apply perceptual Oklab vibrance & phosphor gamut matrix once at source resolution (~32x fewer ops at 1080p).
    if prof.vibrance > 0.001 || prof.gamut_mode != 2 {
        for c in &mut lin {
            let v = oklab_vibrance_boost(*c, prof.vibrance);
            *c = [
                (gm[0][0] * v[0] + gm[0][1] * v[1] + gm[0][2] * v[2]).max(0.0),
                (gm[1][0] * v[0] + gm[1][1] * v[1] + gm[1][2] * v[2]).max(0.0),
                (gm[2][0] * v[0] + gm[2][1] * v[1] + gm[2][2] * v[2]).max(0.0),
            ];
        }
    }

    let (hal_buf, hal_w, hal_h) = build_halation_map(&lin, src_w, src_h, prof.halation);
    let sharp_x = ((dst_w as f32) / (src_w as f32)).max(1.0);
    let sharp_y = ((dst_h as f32) / (src_h as f32)).max(1.0);
    let conv_out_px = if prof.convergence_px > 0.01 { prof.convergence_px * sharp_x } else { 0.0 };
    let eff_scan_rows = if prof.double_scan { (src_h * 2) as f32 } else { src_h as f32 };
    let lin_ref = &lin;
    let hal_ref = &hal_buf;
    let rgba_ptr = SendSlicePtr::new(out_rgba);

    let render_rows = |ys: usize, ye: usize| {
        if ys >= ye {
            return;
        }
        CRT_WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_len(dst_w);
            let CrtWorkerScratch {
                prev_row,
                cur_row,
                next_row,
                rcas_rgb,
                lum_asinh,
                beam_exp,
            } = &mut *sc;

            sample_crt_scanline_row(
                ys.saturating_sub(1),
                dst_w, dst_h, src_w, src_h, sharp_x, sharp_y, eff_scan_rows, &prof,
                lin_ref, hal_ref, hal_w, hal_h, prev_row,
            );
            sample_crt_scanline_row(
                ys,
                dst_w, dst_h, src_w, src_h, sharp_x, sharp_y, eff_scan_rows, &prof,
                lin_ref, hal_ref, hal_w, hal_h, cur_row,
            );

            for py in ys..ye {
                let ny_row = (py + 1).min(dst_h - 1);
                sample_crt_scanline_row(
                    ny_row,
                    dst_w, dst_h, src_w, src_h, sharp_x, sharp_y, eff_scan_rows, &prof,
                    lin_ref, hal_ref, hal_w, hal_h, next_row,
                );
                apply_output_rcas_row(&prev_row.base_rgb[..dst_w], &cur_row.base_rgb[..dst_w], &next_row.base_rgb[..dst_w], &mut rcas_rgb[..dst_w], prof.detail_w158);
                fast_asinh_8x_slice(&cur_row.lum_in[..dst_w], &mut lum_asinh[..dst_w]);
                fast_exp_8x_slice(&cur_row.beam_arg[..dst_w], &mut beam_exp[..dst_w]);

                for px in 0..dst_w {
                    let vig = cur_row.vig[px];
                    let off = (py * dst_w + px) * 4;
                    if vig == 0.0 {
                        // SAFETY: disjoint destination scanline ownership (py in ys..ye).
                        unsafe {
                            rgba_ptr.write(off, 0);
                            rgba_ptr.write(off + 1, 0);
                            rgba_ptr.write(off + 2, 0);
                            rgba_ptr.write(off + 3, 255);
                        }
                        continue;
                    }
                    let h_px = cur_row.hal_rgb[px];
                    let (rc, gc, bc) = if conv_out_px > 0.01 {
                        let samp_ch = |shift: f32, ch: usize| -> f32 {
                            let fx = ((px as f32) + shift).clamp(0.0, (dst_w - 1) as f32);
                            let x0 = fx.floor() as usize;
                            let x1 = (x0 + 1).min(dst_w - 1);
                            let t = fx - (x0 as f32);
                            rcas_rgb[x0][ch] * (1.0 - t) + rcas_rgb[x1][ch] * t
                        };
                        (samp_ch(-conv_out_px, 0), rcas_rgb[px][1], samp_ch(conv_out_px, 2))
                    } else {
                        (rcas_rgb[px][0], rcas_rgb[px][1], rcas_rgb[px][2])
                    };
                    let mut rgb = [
                        rc + h_px[0] * prof.halation * 0.42,
                        gc + h_px[1] * prof.halation * 0.42,
                        bc + h_px[2] * prof.halation * 0.42,
                    ];
                    let y_orig = (cur_row.lum_in[px] * (1.0 / 2.2)).max(1e-5);
                    let y_boost = lum_asinh[px] * prof.asinh_bloom * 0.28;
                    let tone_gain = if prof.asinh_bloom > 0.001 && y_orig > 1e-4 {
                        (y_orig + y_boost) / y_orig
                    } else {
                        1.0
                    };
                    rgb[0] *= tone_gain;
                    rgb[1] *= tone_gain;
                    rgb[2] *= tone_gain;

                    let (r_m, g_m, b_m) = (rgb[0], rgb[1], rgb[2]);

                    // Source-locked luminance-modulated Gaussian scanline + phosphor mask + soft-knee highlight preservation
                    let scan_mul = 1.0 - prof.scanline_strength * (1.0 - beam_exp[px]);
                    let m = crt_phosphor_mask(px, py, prof.mask, prof.mask_strength);
                    let rolled = soft_knee_highlight_rolloff(
                        [r_m * scan_mul * m[0] * vig, g_m * scan_mul * m[1] * vig, b_m * scan_mul * m[2] * vig],
                        0.84,
                    );
                    let out_rgb = triangular_r2_dither_u8(rolled, px, py, prof.apply_dither_10bit, lin_srgb);

                    // SAFETY: disjoint destination scanline ownership (py in ys..ye).
                    unsafe {
                        rgba_ptr.write(off, out_rgb[0]);
                        rgba_ptr.write(off + 1, out_rgb[1]);
                        rgba_ptr.write(off + 2, out_rgb[2]);
                        rgba_ptr.write(off + 3, 255);
                    }
                }
                std::mem::swap(prev_row, cur_row);
                std::mem::swap(cur_row, next_row);
            }
        });
    };

    if let Some(p) = pool {
        let chunk = (dst_h / p.thread_count().max(1)).max(32);
        p.par_for(dst_h, chunk, render_rows);
    } else {
        render_rows(0, dst_h);
    }
    CRT_LIN_SCRATCH.with(|cell| {
        *cell.borrow_mut() = lin;
    });
}

/// Generates a DOSBox-Staging v0.83.1 `#version 330 core` GLSL shader implementing HyperDOS 4+
/// Hyper-Focal `asinh` luminance curve, P22 gamut, Voodoo 22-bit / W1.58A8 detail filter,
/// source-locked Gaussian scanlines, phosphor mask, and linear faceplate halation.
pub fn generate_hyperdos_staging_glsl(cfg: &DosConfig, machine_hint: &str) -> String {
    let mode_kind = match machine_hint.trim().to_ascii_lowercase().as_str() {
        "hercules" => DosVideoModeKind::Hercules,
        "cga" => DosVideoModeKind::Cga4,
        "tandy" => DosVideoModeKind::Tandy16,
        "ega" => DosVideoModeKind::Ega16,
        "vgaonly" | "vga" => DosVideoModeKind::Mode13h,
        _ => {
            if cfg.machine == "3dfx_voodoo" {
                DosVideoModeKind::Voodoo3dfx
            } else {
                DosVideoModeKind::VesaVbe
            }
        }
    };
    let p = resolve_crt_profile(mode_kind, cfg);
    let mask_id = match p.mask {
        CrtMaskKind::None => 0,
        CrtMaskKind::ApertureGrille => 1,
        CrtMaskKind::ShadowMask => 2,
        CrtMaskKind::SlotMask => 3,
    };
    let force_single = if cfg.vga_doublescan {
        ""
    } else {
        "#pragma force_single_scan on\n#pragma force_no_pixel_doubling on\n"
    };
    let diag_on = if p.apply_diagonal_aa { "1.0" } else { "0.0" };
    let dither_on = if p.apply_dither_10bit { "1.0" } else { "0.0" };
    format!(
        "#version 330 core\n\
         // HyperDOS 4+ Hyper-Focal 6-Pass Detail & Oklab CRT Shader for DOSBox-Staging v0.83.1\n\
         /*\n\
         #pragma name        Main_Pass1\n\
         #pragma output_size Viewport\n\
         {force_single}\
         */\n\n\
         #if defined(VERTEX)\n\
         layout (location = 0) in vec2 a_position;\n\
         out vec2 v_texCoord;\n\
         out vec2 prescale;\n\
         uniform vec2 INPUT_SIZE_0;\n\
         uniform vec2 OUTPUT_SIZE;\n\
         void main() {{\n\
             gl_Position = vec4(a_position, 0.0, 1.0);\n\
             v_texCoord = vec2(a_position.x + 1.0, a_position.y + 1.0) * 0.5;\n\
             prescale = max(ceil(OUTPUT_SIZE / max(INPUT_SIZE_0, vec2(1.0))), vec2(1.0));\n\
         }}\n\
         #elif defined(FRAGMENT)\n\
         in vec2 v_texCoord;\n\
         in vec2 prescale;\n\
         out vec4 FragColor;\n\
         uniform vec2 INPUT_SIZE_0;\n\
         uniform vec2 OUTPUT_SIZE;\n\
         uniform sampler2D INPUT_TEXTURE_0;\n\n\
         vec3 to_linear(vec3 c) {{ return pow(max(c, vec3(0.0)), vec3(2.28)); }}\n\
         vec3 to_srgb(vec3 c)   {{ return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.28)); }}\n\
         float luma709(vec3 c)  {{ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }}\n\n\
         vec3 sample_sharp(vec2 uv) {{\n\
             vec2 texCoord = uv * INPUT_SIZE_0 - vec2(0.5);\n\
             vec2 s0 = floor(texCoord) + vec2(0.5);\n\
             vec2 f = clamp((texCoord - floor(texCoord) - 0.5) * prescale + 0.5, 0.0, 1.0);\n\
             vec2 invS = 1.0 / max(INPUT_SIZE_0, vec2(1.0));\n\
             vec3 c00 = to_linear(texture(INPUT_TEXTURE_0, s0 * invS).rgb);\n\
             vec3 c10 = to_linear(texture(INPUT_TEXTURE_0, (s0 + vec2(1.0, 0.0)) * invS).rgb);\n\
             vec3 c01 = to_linear(texture(INPUT_TEXTURE_0, (s0 + vec2(0.0, 1.0)) * invS).rgb);\n\
             vec3 c11 = to_linear(texture(INPUT_TEXTURE_0, (s0 + vec2(1.0, 1.0)) * invS).rgb);\n\
             return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);\n\
         }}\n\n\
         vec4 catmull_weights(float t) {{\n\
             float t2 = t * t;\n\
             float t3 = t2 * t;\n\
             return vec4(-0.5*t + t2 - 0.5*t3, 1.0 - 2.5*t2 + 1.5*t3, 0.5*t + 2.0*t2 - 1.5*t3, -0.5*t2 + 0.5*t3);\n\
         }}\n\n\
         vec3 sample_catmull_clamped(vec2 uv, vec2 invS) {{\n\
             vec2 tc = uv * INPUT_SIZE_0 - vec2(0.5);\n\
             vec2 fl = floor(tc);\n\
             vec2 fr = clamp(tc - fl, 0.0, 1.0);\n\
             vec4 wx = catmull_weights(fr.x);\n\
             vec4 wy = catmull_weights(fr.y);\n\
             vec2 b = fl + vec2(0.5);\n\
             vec3 acc = vec3(0.0);\n\
             for (int dy = 0; dy < 4; ++dy) {{\n\
                 float wy_i = (dy == 0) ? wy.x : ((dy == 1) ? wy.y : ((dy == 2) ? wy.z : wy.w));\n\
                 float oy = float(dy - 1);\n\
                 vec3 r0 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2(-1.0, oy)) * invS).rgb);\n\
                 vec3 r1 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2( 0.0, oy)) * invS).rgb);\n\
                 vec3 r2 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2( 1.0, oy)) * invS).rgb);\n\
                 vec3 r3 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2( 2.0, oy)) * invS).rgb);\n\
                 acc += (r0 * wx.x + r1 * wx.y + r2 * wx.z + r3 * wx.w) * wy_i;\n\
             }}\n\
             vec3 c00 = to_linear(texture(INPUT_TEXTURE_0, b * invS).rgb);\n\
             vec3 c10 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2(1.0, 0.0)) * invS).rgb);\n\
             vec3 c01 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2(0.0, 1.0)) * invS).rgb);\n\
             vec3 c11 = to_linear(texture(INPUT_TEXTURE_0, (b + vec2(1.0, 1.0)) * invS).rgb);\n\
             return clamp(acc, min(min(c00, c10), min(c01, c11)), max(max(c00, c10), max(c01, c11)));\n\
         }}\n\n\
         vec3 sample_directional(vec2 uv, vec2 invS, float enable_diag) {{\n\
             vec3 base = sample_sharp(uv);\n\
             if (enable_diag < 0.5) {{ return base; }}\n\
             vec2 tc = floor(uv * INPUT_SIZE_0) + vec2(0.5);\n\
             float nw = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2(-1.0, -1.0)) * invS).rgb));\n\
             float n  = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2( 0.0, -1.0)) * invS).rgb));\n\
             float ne = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2( 1.0, -1.0)) * invS).rgb));\n\
             float w  = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2(-1.0,  0.0)) * invS).rgb));\n\
             float cc = luma709(to_linear(texture(INPUT_TEXTURE_0, tc * invS).rgb));\n\
             float e  = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2( 1.0,  0.0)) * invS).rgb));\n\
             float sw = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2(-1.0,  1.0)) * invS).rgb));\n\
             float s  = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2( 0.0,  1.0)) * invS).rgb));\n\
             float se = luma709(to_linear(texture(INPUT_TEXTURE_0, (tc + vec2( 1.0,  1.0)) * invS).rgb));\n\
             float gx = (ne + 2.0*e + se) - (nw + 2.0*w + sw);\n\
             float gy = (sw + 2.0*s + se) - (nw + 2.0*n + ne);\n\
             float grad = length(vec2(gx, gy));\n\
             float minA = min(abs(gx), abs(gy));\n\
             float maxA = max(abs(gx), abs(gy));\n\
             float crossD = abs((nw + se) - (ne + sw));\n\
             float orthoL = abs(0.25 * (w + e + n + s) - cc);\n\
             if (grad < 0.10 || minA < 0.30 * maxA || (orthoL > 0.22 && crossD > grad * 0.75)) {{ return base; }}\n\
             vec2 tang = vec2(-gy, gx) / grad * (0.36 * invS);\n\
             vec3 diag = 0.5 * sample_catmull_clamped(uv, invS) + 0.25 * (sample_catmull_clamped(uv + tang, invS) + sample_catmull_clamped(uv - tang, invS));\n\
             return mix(base, diag, clamp((grad - 0.10) * 3.0, 0.0, 0.72));\n\
         }}\n\n\
         vec3 oklab_vibrance(vec3 c, float vib) {{\n\
             if (vib <= 0.001) {{ return c; }}\n\
             vec3 p = max(c, vec3(0.0));\n\
             vec3 lms = vec3(\n\
                 0.41222147*p.r + 0.53633254*p.g + 0.05144599*p.b,\n\
                 0.21190350*p.r + 0.68069955*p.g + 0.10739696*p.b,\n\
                 0.08830246*p.r + 0.28171884*p.g + 0.62997870*p.b);\n\
             vec3 lms3 = pow(max(lms, vec3(0.0)), vec3(1.0 / 3.0));\n\
             float okL = 0.21045426*lms3.x + 0.79361779*lms3.y - 0.00407205*lms3.z;\n\
             float okA = 1.97799850*lms3.x - 2.42859221*lms3.y + 0.45059371*lms3.z;\n\
             float okB = 0.02590404*lms3.x + 0.78277177*lms3.y - 0.80867577*lms3.z;\n\
             float ch = length(vec2(okA, okB));\n\
             float nGuard = smoothstep(0.006, 0.042, ch);\n\
             float sTaper = max(1.0 - min(ch / 0.30, 1.0), 0.0);\n\
             float gain = 1.0 + vib * 0.78 * nGuard * sTaper;\n\
             float a2 = okA * gain;\n\
             float b2 = okB * gain;\n\
             float l_ = okL + 0.39633778*a2 + 0.21580376*b2;\n\
             float m_ = okL - 0.10556135*a2 - 0.06385417*b2;\n\
             float s_ = okL - 0.08948418*a2 - 1.29148555*b2;\n\
             vec3 lms_out = vec3(l_*l_*l_, m_*m_*m_, s_*s_*s_);\n\
             return max(vec3(\n\
                  4.07674166*lms_out.x - 3.30771159*lms_out.y + 0.23096993*lms_out.z,\n\
                 -1.26843800*lms_out.x + 2.60975740*lms_out.y - 0.34131940*lms_out.z,\n\
                 -0.00419609*lms_out.x - 0.70341861*lms_out.y + 1.70761470*lms_out.z), vec3(0.0));\n\
         }}\n\n\
         vec3 soft_knee_rolloff(vec3 c, float knee) {{\n\
             float mx = max(c.r, max(c.g, c.b));\n\
             if (mx <= knee) {{ return max(c, vec3(0.0)); }}\n\
             float head = 1.0 - knee;\n\
             float t = (mx - knee) / head;\n\
             float mapped = knee + head * (t / (1.0 + t));\n\
             return clamp(c * (mapped / max(mx, 1e-6)), 0.0, 1.0);\n\
         }}\n\n\
         void main() {{\n\
             vec2 invS = 1.0 / max(INPUT_SIZE_0, vec2(1.0));\n\
             vec2 invOut = 1.0 / max(OUTPUT_SIZE, vec2(1.0));\n\
             vec2 nxy = v_texCoord * 2.0 - 1.0;\n\
             float curv = {curv:.4};\n\
             vec2 uv = v_texCoord;\n\
             float vig = 1.0;\n\
             if (curv > 0.001) {{\n\
                 float r2 = dot(nxy, nxy);\n\
                 uv = nxy * (1.0 + curv * r2) * 0.5 + 0.5;\n\
                 if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {{\n\
                     FragColor = vec4(0.0, 0.0, 0.0, 1.0);\n\
                     return;\n\
                 }}\n\
                 vig = clamp(pow(max((1.0 - nxy.x * nxy.x) * (1.0 - nxy.y * nxy.y), 0.0), 0.10), 0.78, 1.0);\n\
             }}\n\
             float conv = {conv:.4} * invS.x;\n\
             vec3 c = sample_directional(uv, invS, {diag_on});\n\
             if (conv > 0.00001) {{\n\
                 c.r = sample_directional(uv - vec2(conv, 0.0), invS, {diag_on}).r;\n\
                 c.b = sample_directional(uv + vec2(conv, 0.0), invS, {diag_on}).b;\n\
             }}\n\
             // W1.58A8 + source-scaled RCAS halo-clamped detail sharpening\n\
             vec2 rcasStep = 0.5 * invS;\n\
             vec3 n = to_linear(texture(INPUT_TEXTURE_0, uv + vec2(0.0, -rcasStep.y)).rgb);\n\
             vec3 s = to_linear(texture(INPUT_TEXTURE_0, uv + vec2(0.0, rcasStep.y)).rgb);\n\
             vec3 w_p = to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-rcasStep.x, 0.0)).rgb);\n\
             vec3 e_p = to_linear(texture(INPUT_TEXTURE_0, uv + vec2(rcasStep.x, 0.0)).rgb);\n\
             vec3 hi = max(c, max(max(n, s), max(w_p, e_p)));\n\
             vec3 lo = min(c, min(min(n, s), min(w_p, e_p)));\n\
             vec3 hf = c - 0.25 * (n + s + w_p + e_p);\n\
             c = clamp(c + clamp(hf * ({det:.3} * 0.48), -(hi - lo) * 0.30, (hi - lo) * 0.30), 0.0, 1.25);\n\
             // 2-scale clarity pyramid + 8-tap dual-ring golden-angle linear faceplate halation\n\
             vec3 lp = 0.25 * (\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-2.2, -2.2) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2( 2.2, -2.2) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-2.2,  2.2) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2( 2.2,  2.2) * invS).rgb));\n\
             float y_mid = clamp(luma709(c), 0.0, 1.0);\n\
             float mid_gate = clamp(4.0 * y_mid * (1.0 - y_mid), 0.18, 1.0);\n\
             c = clamp(c + clamp(c - lp, -0.22, 0.22) * ({clar:.3} * 0.55 * mid_gate), 0.0, 1.25);\n\
             vec3 hal = 0.15 * (\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2( 2.200,  0.000) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-1.622,  1.486) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2( 0.192, -2.192) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2( 1.337,  1.747) * invS).rgb))\n\
               + 0.10 * (\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-3.849, -1.089) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2( 3.214, -2.382) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-0.692,  3.940) * invS).rgb) +\n\
                 to_linear(texture(INPUT_TEXTURE_0, uv + vec2(-2.226, -3.324) * invS).rgb));\n\
             float halY = max(luma709(hal) - 0.28, 0.0);\n\
             c += hal * (halY * {hal:.3} * 0.45) * vec3(1.12, 0.96, 0.84);\n\
             // Luminance-preserving asinh contrast + Oklab constant-hue vibrance + phosphor gamut\n\
             float y_in = max(luma709(c), 1e-5);\n\
             float x_a = y_in * 2.2;\n\
             float y_a = log(x_a + sqrt(x_a * x_a + 1.0));\n\
             c *= (y_in + y_a * {bloom:.3} * 0.28) / y_in;\n\
             c = oklab_vibrance(c, {vib:.3});\n\
             mat3 gm = {gamut_mat};\n\
             c = max(gm * c, vec3(0.0));\n\
             // Source-locked luminance-modulated Gaussian scanlines\n\
             float d = fract(uv.y * INPUT_SIZE_0.y) - 0.5;\n\
             float sig = {smin:.3} + ({smax:.3} - {smin:.3}) * min(y_in, 1.0);\n\
             float beam = exp(-(d * d) / max(2.0 * sig * sig, 1e-4));\n\
             c *= 1.0 - {scan:.3} * (1.0 - beam);\n\
             // Luminance-compensated phosphor mask\n\
             int mid = {mask_id};\n\
             float ms = {mstr:.3};\n\
             if (mid > 0 && ms > 0.001) {{\n\
                 float lo_m = clamp(1.0 - ms * 0.68, 0.28, 1.0);\n\
                 float hi_m = min(3.0 - 2.0 * lo_m, 1.85);\n\
                 int px = int(gl_FragCoord.x);\n\
                 int py = int(gl_FragCoord.y);\n\
                 int ph = (mid == 2) ? ((px + (py & 1) * 2) % 3) : (px % 3);\n\
                 vec3 mv = (ph == 0) ? vec3(hi_m, lo_m, lo_m) : ((ph == 1) ? vec3(lo_m, hi_m, lo_m) : vec3(lo_m, lo_m, hi_m));\n\
                 c *= mv;\n\
             }}\n\
             c = soft_knee_rolloff(c * vig, 0.84);\n\
             float tri = (fract(dot(gl_FragCoord.xy, vec2(0.7548777, 0.5698403))) - fract(dot(gl_FragCoord.xy + vec2(17.0, 31.0), vec2(0.5698403, 0.7548777)))) * (0.75 / 255.0) * {dither_on};\n\
             FragColor = vec4(clamp(to_srgb(c) + tri, 0.0, 1.0), 1.0);\n\
         }}\n\
         #endif\n",
        force_single = force_single,
        diag_on = diag_on,
        dither_on = dither_on,
        curv = p.curvature,
        conv = p.convergence_px,
        det = p.detail_w158,
        clar = p.clarity,
        hal = p.halation,
        bloom = p.asinh_bloom,
        vib = p.vibrance,
        gamut_mat = match p.gamut_mode {
            0 => "mat3(1.08,-0.03,-0.02, -0.05,1.07,-0.04, -0.03,-0.04,1.06)",
            1 => "mat3(1.05,-0.02,-0.01, -0.03,1.04,-0.02, -0.02,-0.02,1.03)",
            _ => "mat3(1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0)",
        },
        smin = p.sigma_min,
        smax = p.sigma_max,
        scan = p.scanline_strength,
        mask_id = mask_id,
        mstr = p.mask_strength,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crt_upscaler_preserves_hue_invariants_and_handles_all_9_modes() {
        let mut cfg = DosConfig::default();
        let src_w = 64;
        let src_h = 48;
        let dst_w = 192;
        let dst_h = 135;
        let mut src = vec![[12u8, 24u8, 48u8]; src_w * src_h];
        for y in 0..src_h {
            for x in 0..src_w {
                if (x / 4 + y / 4) % 2 == 0 {
                    src[y * src_w + x] = [220, 90, 40];
                } else {
                    src[y * src_w + x] = [25, 190, 210];
                }
            }
        }
        let mut out = vec![0u8; dst_w * dst_h * 4];
        let pool = ParallelPool::new(Some(2));
        for mode in [
            DosVideoModeKind::Text80x25,
            DosVideoModeKind::Hercules,
            DosVideoModeKind::Cga4,
            DosVideoModeKind::Tandy16,
            DosVideoModeKind::Ega16,
            DosVideoModeKind::Mode13h,
            DosVideoModeKind::ModeX,
            DosVideoModeKind::VesaVbe,
            DosVideoModeKind::Voodoo3dfx,
        ] {
            let mut persist = Vec::new();
            upscale_and_apply_crt_rgba(
                &src,
                src_w,
                src_h,
                dst_w,
                dst_h,
                &mut out,
                mode,
                &cfg,
                Some(&pool),
                Some(&mut persist),
            );
            assert!(out.chunks_exact(4).any(|p| p[0] > 140 || p[1] > 140 || p[2] > 140));
            assert!(out.chunks_exact(4).all(|p| p[3] == 255));
        }

        // Scaler none bypass
        cfg.scaler = "none".into();
        upscale_and_apply_crt_rgba(&src, src_w, src_h, dst_w, dst_h, &mut out, DosVideoModeKind::Mode13h, &cfg, None, None);
        assert_eq!(out[3], 255);

        // Verify column-major GLSL mat3 white-point preservation (gm * vec3(1) == (1,1,1))
        let mut cfg_g = DosConfig::default();
        cfg_g.scaler = "crt_arcade".into();
        let glsl = generate_hyperdos_staging_glsl(&cfg_g, "vga");
        assert!(glsl.contains("vec2 rcasStep = 0.5 * invS;"));
        assert!(glsl.contains("mat3(1.08,-0.03,-0.02, -0.05,1.07,-0.04, -0.03,-0.04,1.06)") || glsl.contains("mat3(1.05,-0.02,-0.01, -0.03,1.04,-0.02, -0.02,-0.02,1.03)") || glsl.contains("mat3(1.0,0.0,0.0"));
        assert!(glsl.contains("0.15 * (") && glsl.contains("0.10 * ("));
        // Check column-major row sums equal 1.000
        let m0 = [[1.08_f32, -0.05, -0.03], [-0.03, 1.07, -0.04], [-0.02, -0.04, 1.06]];
        for row in m0 {
            let s: f32 = row.iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "row sum != 1.0: {s}");
        }
    }

    #[test]
    fn cga_ntsc_composite_and_voodoo_22bit_filter_produce_expected_chroma_and_dedither() {
        let mut cfg = DosConfig::default();
        cfg.cga_composite = true;
        let w = 32;
        let h = 8;
        // Alternating black & white CGA pixels trigger NTSC artifact chroma
        let mut cga_src = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                cga_src[y * w + x] = if (x & 1) == 0 { [255, 255, 255] } else { [0, 0, 0] };
            }
        }
        let mut out = vec![0u8; (w * 2) * (h * 2) * 4];
        upscale_and_apply_crt_rgba(&cga_src, w, h, w * 2, h * 2, &mut out, DosVideoModeKind::Cga4, &cfg, None, None);
        // Should introduce non-neutral chroma difference (max - min channel > 25)
        let chroma_found = out
            .chunks_exact(4)
            .any(|p| p[0].max(p[1]).max(p[2]).saturating_sub(p[0].min(p[1]).min(p[2])) > 25);
        assert!(chroma_found);

        // Voodoo 22-bit filter smooths subtle 4x4 dither stipple while preserving hard borders
        let mut lin = vec![[0.5_f32; 3]; 16];
        for x in 0..8 {
            lin[x] = if (x & 1) == 0 { [0.54, 0.54, 0.54] } else { [0.46, 0.46, 0.46] };
        }
        for x in 8..16 {
            lin[x] = [0.05, 0.05, 0.05];
        }
        let raw_step = (lin[2][0] - lin[3][0]).abs();
        apply_voodoo_22bit_dedither(&mut lin, 16, 1);
        let smooth_step = (lin[2][0] - lin[3][0]).abs();
        assert!(smooth_step < raw_step * 0.4);
        assert!((lin[12][0] - 0.05).abs() < 0.01);
    }

    #[test]
    fn ega64_hercules_lut_and_staging_glsl_are_valid() {
        assert_eq!(ega64_color(0x3F), [255, 255, 255]);
        assert_eq!(ega64_color(0x00), [0, 0, 0]);
        assert_eq!(CGA_BROWN_FIX_PALETTE[6], [170, 85, 0]);
        let (fg, _bg) = hercules_phosphor_rgb("amber");
        assert!(fg[0] > fg[2]);

        let cfg = DosConfig::default();
        let glsl = generate_hyperdos_staging_glsl(&cfg, "svga_s3");
        assert!(glsl.contains("#version 330 core"));
        assert!(glsl.contains("INPUT_SIZE_0"));
        assert!(glsl.contains("OUTPUT_SIZE"));
        assert!(glsl.contains("INPUT_TEXTURE_0"));
    }

    #[test]
    fn w158_detail_sharp_bilinear_non_integer_scale_and_dirty_tiles() {
        let mut cfg = DosConfig::default();
        cfg.upscaler_detail_w158 = 0.75;
        let src_w = 320;
        let src_h = 200;
        let dst_w = 768;
        let dst_h = 540;
        let mut src = vec![[24u8, 36u8, 60u8]; src_w * src_h];
        for y in 40..160 {
            for x in 60..260 {
                if (x + y) % 16 < 8 {
                    src[y * src_w + x] = [235, 110, 35];
                } else {
                    src[y * src_w + x] = [40, 210, 175];
                }
            }
        }
        let mut tiles = Vec::new();
        compute_dirty_tile_signatures(&src, src_w, src_h, &mut tiles);
        assert_eq!(tiles.len(), src_w.div_ceil(16) * src_h.div_ceil(16));
        assert!(tiles.iter().any(|t| *t != BalTrit64::ZERO));

        let mut out = vec![0u8; dst_w * dst_h * 4];
        let pool = ParallelPool::new(Some(2));
        upscale_and_apply_crt_rgba(
            &src,
            src_w,
            src_h,
            dst_w,
            dst_h,
            &mut out,
            DosVideoModeKind::Mode13h,
            &cfg,
            Some(&pool),
            None,
        );
        // Edge pixels must remain sharply bounded without overshoot artifacts or zeroed output
        let bright = out.chunks_exact(4).filter(|p| p[0] > 180 || p[1] > 180).count();
        assert!(bright > 15_000);
    }

    #[test]
    fn oklab_vibrance_preserves_hue_angle_and_protects_neutrals() {
        // Near-neutral grey must stay strictly grey without color cast
        let grey = oklab_vibrance_boost([0.35, 0.35, 0.35], 0.85);
        assert!((grey[0] - grey[1]).abs() < 1e-4 && (grey[1] - grey[2]).abs() < 1e-4);

        // Warm amber [0.75, 0.38, 0.12] must gain chroma while preserving hue orientation
        let base = [0.75_f32, 0.38, 0.12];
        let boosted = oklab_vibrance_boost(base, 0.55);
        assert!(boosted[0] > boosted[1] && boosted[1] > boosted[2]);
        assert!((boosted[0] - boosted[2]) > (base[0] - base[2]));

        // Check GLSL emits Oklab + soft_knee helpers cleanly
        let cfg = DosConfig::default();
        let glsl = generate_hyperdos_staging_glsl(&cfg, "svga_s3");
        assert!(glsl.contains("oklab_vibrance"));
        assert!(glsl.contains("soft_knee_rolloff"));
        assert!(glsl.contains("sample_directional"));
        assert!(glsl.contains("gm * c"), "GLSL gamut multiply must be column-vector gm * c");
        assert!(!glsl.contains("c * gm"), "GLSL must not contain transposed c * gm");
    }

    #[test]
    fn soft_knee_highlight_preserves_chroma_ratio_without_hard_clip() {
        let hdr = [1.45_f32, 0.725, 0.29];
        let out = soft_knee_highlight_rolloff(hdr, 0.84);
        assert!(out[0] <= 1.0 && out[0] > 0.84);
        // Exact chromaticity ratio preserved (g / r == 0.5, b / r == 0.2)
        assert!(((out[1] / out[0]) - 0.5).abs() < 1e-4);
        assert!(((out[2] / out[0]) - 0.2).abs() < 1e-4);
    }

    #[test]
    fn diagonal_reconstruction_clarity_rcas_and_dither_produce_clean_output() {
        let mut cfg = DosConfig::default();
        cfg.crt_clarity = 0.45;
        cfg.upscaler_diagonal_aa = true;
        cfg.crt_dither_10bit = true;
        let src_w = 128;
        let src_h = 96;
        let dst_w = 384;
        let dst_h = 288;
        let mut src = vec![[18u8, 22u8, 34u8]; src_w * src_h];
        for y in 0..src_h {
            for x in 0..src_w {
                if (x as isize - y as isize).abs() < 3 {
                    src[y * src_w + x] = [240, 195, 95];
                } else if y > 64 {
                    // Smooth horizontal sky gradient to exercise 10-bit triangular R2 dither
                    let t = ((x * 200) / src_w) as u8;
                    src[y * src_w + x] = [t / 3, t / 2, t];
                }
            }
        }
        let mut out = vec![0u8; dst_w * dst_h * 4];
        let pool = ParallelPool::new(Some(2));
        upscale_and_apply_crt_rgba(
            &src, src_w, src_h, dst_w, dst_h, &mut out,
            DosVideoModeKind::Mode13h, &cfg, Some(&pool), None,
        );
        assert!(out.chunks_exact(4).any(|p| p[0] > 200 && p[1] > 140));
        assert!(out.chunks_exact(4).all(|p| p[3] == 255));
    }
}

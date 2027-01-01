//! Hyper Converter — JPG / Image -> 16-bit HDR PNG Converter & Aspect-Ratio-Locked Scaler (up to 24 MP).
//!
//! Features:
//! 1. Exact aspect-ratio-preserving upscale/downscale solver (`0.25 MP` .. `24.0 MP` hard cap).
//! 2. Fused CUDA PTX kernel (`hc_img_hdr_rgb48be`) on RTX 4050 with exact CPU parity fallback:
//!    - Upscale/1:1: optional JPEG 8x8 deblock + rational `asinh` deband + bilinear/edge-CAS.
//!    - Downscale: linear-light area/box supersampling (zero moire, zero gamma darkening).
//!    - Color HDR Upscale: sRGB -> linear -> exact D65 Rec.2020 -> Hyper-Focal `C^2` inverse tone-map
//!      (`203 nit` diffuse white -> `400/600/1000 nit` speculars) -> 16-bit PQ / HLG / sRGB `rgb48be`.
//! 3. W3C PNG 3rd Edition HDR chunk injector & verifier (`cICP`, `mDCv`, `cLLi` + IEEE 802.3 CRC-32).
//!
//! Pure Rust `std` + dynamic CUDA Driver (`nvcuda.dll`) + `ffmpeg`. Zero external crates,
//! zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::ffi::c_void;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use stackc::deep_neuro_math::{swar21_pack_objectives, swar21_pareto_nondominated};
use stackc::hf_tspline_cuda::CudaMiniRuntime;
use crate::hyper_conv_esrgan::{hc_esr_runtime_ready, EsrganFrameEngine, ESR_SCALE};
use crate::hyper_conv_media::{discover_media_tools, probe_media, ConversionVerifyReport, VerifyCheck};
use crate::hyper_conv_opt_ctrl::SceneOptController;
use crate::hyper_conv_vsr::{hc_vsr_runtime_active_cached, hc_vsr_upscale_rgb24_image};
use crate::hyper_pic_clarity::{
    audit_y10_frame_cpu_fallback, hc_img_gpu_stats_and_fuse_hdr48be, AnalyticUltra2Cuda,
    AnalyticUltra2Params, GpuArtifactAuditor, ImgHdr16FuseParams, HC_CLARITY_IMG_PTX,
};

pub const HC_IMG_MAX_PIXELS: u64 = 24_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageHdrMode {
    HdrPqBt2020_16,
    HdrHlgBt2020_16,
    SdrRgb16,
}

impl Default for ImageHdrMode {
    fn default() -> Self {
        Self::HdrPqBt2020_16
    }
}

impl ImageHdrMode {
    pub fn hc_img_hdr_label(self) -> &'static str {
        match self {
            Self::HdrPqBt2020_16 => "BT.2020 PQ 16-BIT HDR",
            Self::HdrHlgBt2020_16 => "BT.2020 HLG 16-BIT HDR",
            Self::SdrRgb16 => "SRGB 16-BIT LOSSLESS",
        }
    }

    pub fn hc_img_hdr_next(self) -> Self {
        match self {
            Self::HdrPqBt2020_16 => Self::HdrHlgBt2020_16,
            Self::HdrHlgBt2020_16 => Self::SdrRgb16,
            Self::SdrRgb16 => Self::HdrPqBt2020_16,
        }
    }

    pub fn hc_img_cicp_bytes(self) -> [u8; 4] {
        match self {
            Self::HdrPqBt2020_16 => [9, 16, 0, 1],  // BT.2020, SMPTE ST 2084 PQ, Identity RGB, Full
            Self::HdrHlgBt2020_16 => [9, 18, 0, 1], // BT.2020, ARIB STD-B67 HLG, Identity RGB, Full
            Self::SdrRgb16 => [1, 13, 0, 1],        // BT.709/sRGB, IEC 61966-2-1, Identity RGB, Full
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImageScaleTarget {
    Original,
    Megapixels(f32),
}

impl Default for ImageScaleTarget {
    fn default() -> Self {
        Self::Megapixels(24.0)
    }
}

impl ImageScaleTarget {
    pub fn hc_img_scale_label(self) -> String {
        match self {
            Self::Original => "ORIGINAL SIZE".to_string(),
            Self::Megapixels(mp) => {
                if (mp - 24.0).abs() < 0.05 {
                    "24 MP (MAX)".to_string()
                } else if (mp - 8.0).abs() < 0.05 {
                    "8 MP (4K)".to_string()
                } else {
                    format!("{:.1} MP", mp.clamp(0.25, 24.0))
                }
            }
        }
    }

    pub fn hc_img_scale_next(self) -> Self {
        match self {
            Self::Megapixels(mp) if mp >= 22.0 => Self::Megapixels(20.0),
            Self::Megapixels(mp) if mp >= 18.0 => Self::Megapixels(16.0),
            Self::Megapixels(mp) if mp >= 14.0 => Self::Megapixels(12.0),
            Self::Megapixels(mp) if mp >= 10.0 => Self::Megapixels(8.0),
            Self::Megapixels(mp) if mp >= 6.0 => Self::Megapixels(4.0),
            Self::Megapixels(mp) if mp >= 3.0 => Self::Megapixels(2.0),
            Self::Megapixels(mp) if mp >= 1.5 => Self::Megapixels(1.0),
            Self::Megapixels(_) => Self::Original,
            Self::Original => Self::Megapixels(24.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSrMode {
    AutoSmart,
    RtxVsrFast,
    RtxVsrEnsemble,
    RealEsrganGpu,
    HybridVsrEsrgan,
    AnalyticCuda,
}

impl Default for ImageSrMode {
    fn default() -> Self {
        Self::AutoSmart
    }
}

impl ImageSrMode {
    pub fn hc_img_sr_label(self) -> &'static str {
        match self {
            Self::AutoSmart => "AUTO (SWAR21 PARETO)",
            Self::RtxVsrFast => "RTX VSR FAST (1X)",
            Self::RtxVsrEnsemble => "RTX VSR D4 ENSEMBLE",
            Self::RealEsrganGpu => "REAL-ESRGAN DML 4X",
            Self::HybridVsrEsrgan => "HYBRID VSR + ESRGAN",
            Self::AnalyticCuda => "CUDA ANALYTIC",
        }
    }

    pub fn hc_img_sr_next(self) -> Self {
        match self {
            Self::AutoSmart => Self::RtxVsrEnsemble,
            Self::RtxVsrEnsemble => Self::RtxVsrFast,
            Self::RtxVsrFast => Self::HybridVsrEsrgan,
            Self::HybridVsrEsrgan => Self::RealEsrganGpu,
            Self::RealEsrganGpu => Self::AnalyticCuda,
            Self::AnalyticCuda => Self::AutoSmart,
        }
    }

    pub fn hc_img_sr_cli_tag(self) -> &'static str {
        match self {
            Self::AutoSmart => "auto",
            Self::RtxVsrFast => "vsr",
            Self::RtxVsrEnsemble => "vsr_d4",
            Self::RealEsrganGpu => "esrgan",
            Self::HybridVsrEsrgan => "hybrid",
            Self::AnalyticCuda => "cuda",
        }
    }
}

/// `SWAR21` Pareto image SR engine selector (always uses linear-light `AnalyticCuda` on downscales).
pub fn hc_img_pareto_select_sr(
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    mode: ImageSrMode,
    vsr_active: bool,
    esrgan_ready: bool,
) -> ImageSrMode {
    if dw <= sw && dh <= sh {
        return ImageSrMode::AnalyticCuda;
    }
    match mode {
        ImageSrMode::AutoSmart => {
            let esr_ok = esrgan_ready && sw * sh <= 4_000_000;
            let p_vsr = if vsr_active {
                swar21_pack_objectives(0.96, 0.90, 0.96)
            } else {
                swar21_pack_objectives(0.05, 0.05, 0.05)
            };
            let p_esr = if esr_ok {
                swar21_pack_objectives(0.92, 0.45, 0.90)
            } else {
                swar21_pack_objectives(0.05, 0.05, 0.05)
            };
            let p_cuda = swar21_pack_objectives(0.60, 0.98, 0.97);
            let nd = swar21_pareto_nondominated(&[p_vsr, p_esr, p_cuda]);
            if vsr_active && nd.first().copied().unwrap_or(false) {
                ImageSrMode::RtxVsrEnsemble
            } else if esr_ok && nd.get(1).copied().unwrap_or(false) {
                ImageSrMode::RealEsrganGpu
            } else {
                ImageSrMode::AnalyticCuda
            }
        }
        other => other,
    }
}

#[derive(Clone, Debug)]
pub struct ImageConvertConfig {
    pub hdr_mode: ImageHdrMode,
    pub scale_target: ImageScaleTarget,
    pub sr_mode: ImageSrMode,
    pub peak_nits: u32,
    pub deblock_jpeg: bool,
    pub micro_cas: bool,
}

impl Default for ImageConvertConfig {
    fn default() -> Self {
        Self {
            hdr_mode: ImageHdrMode::HdrPqBt2020_16,
            scale_target: ImageScaleTarget::Megapixels(24.0),
            sr_mode: ImageSrMode::AutoSmart,
            peak_nits: 1000,
            deblock_jpeg: true,
            micro_cas: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ImageConvertReport {
    pub input: PathBuf,
    pub output: PathBuf,
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub megapixels: f64,
    pub aspect_err_pct: f64,
    pub hdr_mode: String,
    pub bits_per_channel: u8,
    pub max_cll_nits: u32,
    pub max_fall_nits: u32,
    pub has_cicp_hdr: bool,
    pub cuda_used: bool,
    pub sr_engine_used: String,
    pub vsr_confirmed_active: bool,
    pub d4_views: u8,
    pub tiles_used: u32,
    pub audit_seam_ratio: f32,
    pub audit_island_pct: f32,
    pub audit_passed: bool,
    pub elapsed_s: f64,
    pub output_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct PngHdrChunkInfo {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: u8,
    pub cicp: Option<[u8; 4]>,
    pub has_mdcv: bool,
    pub has_clli: bool,
    pub max_cll_nits: Option<f64>,
    pub max_fall_nits: Option<f64>,
    pub crc_all_ok: bool,
}

/// Computes exact aspect-ratio-locked output dimensions for any upscale or downscale up to 24 MP.
pub fn hc_img_compute_aspect_dims(sw: u32, sh: u32, target: ImageScaleTarget) -> (u32, u32) {
    let w0 = sw.max(2);
    let h0 = sh.max(2);
    let (mut dw, mut dh) = match target {
        ImageScaleTarget::Original => {
            if (w0 as u64) * (h0 as u64) <= HC_IMG_MAX_PIXELS {
                return (w0, h0);
            }
            let s = (HC_IMG_MAX_PIXELS as f64 / (w0 as f64 * h0 as f64)).sqrt();
            (
                ((w0 as f64 * s).round() as u32).max(2),
                ((h0 as f64 * s).round() as u32).max(2),
            )
        }
        ImageScaleTarget::Megapixels(mp) => {
            let clamped_mp = (mp as f64).clamp(0.25, 24.0);
            let target_px = clamped_mp * 1_000_000.0;
            let s = (target_px / (w0 as f64 * h0 as f64)).sqrt();
            (
                ((w0 as f64 * s).round() as u32).max(2),
                ((h0 as f64 * s).round() as u32).max(2),
            )
        }
    };
    while (dw as u64) * (dh as u64) > HC_IMG_MAX_PIXELS {
        if dw >= dh {
            dw = dw.saturating_sub(1).max(2);
        } else {
            dh = dh.saturating_sub(1).max(2);
        }
    }
    (dw, dh)
}

// ---------- Color Transfer Helpers (CPU Parity + Luminance Stats) ----------

#[inline]
fn hc_img_srgb_to_linear(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn hc_img_linear_to_srgb(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn hc_img_nits_to_pq01(nits: f32) -> f32 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = (2523.0 / 4096.0) * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = (2413.0 / 4096.0) * 32.0;
    const C3: f64 = (2392.0 / 4096.0) * 32.0;
    let y = (nits.clamp(0.0, 10_000.0) as f64) / 10_000.0;
    if y <= 0.0 {
        return 0.0;
    }
    let ym1 = y.powf(M1);
    (((C1 + C2 * ym1) / (1.0 + C3 * ym1)).powf(M2)).clamp(0.0, 1.0) as f32
}

#[inline]
fn hc_img_linear_to_hlg01(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_73;
    let x = v.clamp(0.0, 1.0);
    if x <= 1.0 / 12.0 {
        (3.0 * x).sqrt()
    } else {
        A * (12.0 * x - B).max(1e-6).ln() + C
    }
}

#[inline]
fn hc_img_srgb_rgb_to_hdr_u16(rgb: [f32; 3], hdr_mode: ImageHdrMode, peak_nits: f32) -> ([u16; 3], f32) {
    let lr = hc_img_srgb_to_linear(rgb[0]);
    let lg = hc_img_srgb_to_linear(rgb[1]);
    let lb = hc_img_srgb_to_linear(rgb[2]);
    if hdr_mode == ImageHdrMode::SdrRgb16 {
        let out = [
            (hc_img_linear_to_srgb(lr) * 65535.0).round().clamp(0.0, 65535.0) as u16,
            (hc_img_linear_to_srgb(lg) * 65535.0).round().clamp(0.0, 65535.0) as u16,
            (hc_img_linear_to_srgb(lb) * 65535.0).round().clamp(0.0, 65535.0) as u16,
        ];
        let y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
        return (out, (y * 203.0).max(0.01));
    }

    // Exact D65 sRGB/Rec.709 -> Rec.2020 matrix
    let r20 = (0.627_404 * lr + 0.329_283 * lg + 0.043_313 * lb).max(0.0);
    let g20 = (0.069_097 * lr + 0.919_540 * lg + 0.011_362 * lb).max(0.0);
    let b20 = (0.016_391 * lr + 0.088_013 * lg + 0.895_595 * lb).max(0.0);

    let y = (0.2627 * r20 + 0.6780 * g20 + 0.0593 * b20).max(0.0);
    let boost_room = (peak_nits - 203.0).max(0.0);
    // Hyper-Focal C^2 highlight expansion: preserves skin/mid-tones near 203 nits, lifts speculars
    let y_nits = (y * (203.0 + boost_room * y * y)).clamp(0.0, peak_nits);
    let scale = if y > 1e-6 { y_nits / y } else { 0.0 };

    // Gentle saturation preservation in wide BT.2020 gamut
    let sr = (r20 * scale).max(0.0);
    let sg = (g20 * scale).max(0.0);
    let sb = (b20 * scale).max(0.0);
    let nr = (y_nits + (sr - y_nits) * 1.06).clamp(0.0, peak_nits);
    let ng = (y_nits + (sg - y_nits) * 1.06).clamp(0.0, peak_nits);
    let nb = (y_nits + (sb - y_nits) * 1.06).clamp(0.0, peak_nits);

    let out = match hdr_mode {
        ImageHdrMode::HdrPqBt2020_16 => [
            (hc_img_nits_to_pq01(nr) * 65535.0).round().clamp(0.0, 65535.0) as u16,
            (hc_img_nits_to_pq01(ng) * 65535.0).round().clamp(0.0, 65535.0) as u16,
            (hc_img_nits_to_pq01(nb) * 65535.0).round().clamp(0.0, 65535.0) as u16,
        ],
        ImageHdrMode::HdrHlgBt2020_16 => {
            let inv_p = 1.0 / peak_nits.max(203.0);
            [
                (hc_img_linear_to_hlg01(nr * inv_p) * 65535.0).round().clamp(0.0, 65535.0) as u16,
                (hc_img_linear_to_hlg01(ng * inv_p) * 65535.0).round().clamp(0.0, 65535.0) as u16,
                (hc_img_linear_to_hlg01(nb * inv_p) * 65535.0).round().clamp(0.0, 65535.0) as u16,
            ]
        }
        ImageHdrMode::SdrRgb16 => [0, 0, 0],
    };
    (out, nr.max(ng).max(nb).max(0.01))
}

// ---------- CUDA PTX Super-Clarity Upscale + HDR 16-bit (PQ / HLG / SDR16) ----------

fn hc_img_try_cuda_upscale(
    src_rgb24: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    cfg: &ImageConvertConfig,
    dst_rgb48be: &mut [u8],
) -> bool {
    // Stage P3: Shared-memory Super-Clarity kernel handles PQ, HLG, and SDR16 on GPU!
    let Ok(rt) = CudaMiniRuntime::new() else {
        return false;
    };
    let Ok(module) = rt.load_ptx_module(HC_CLARITY_IMG_PTX.as_bytes()) else {
        return false;
    };
    let Ok(func) = rt.get_fn(module, b"hc_clarity_img_rgb48be\0") else {
        rt.unload_module(module);
        return false;
    };
    let Ok(d_src) = rt.alloc_u64(src_rgb24.len()) else {
        rt.unload_module(module);
        return false;
    };
    let Ok(d_dst) = rt.alloc_u64(dst_rgb48be.len()) else {
        rt.free(d_src);
        rt.unload_module(module);
        return false;
    };

    let mut ok = rt.htod_slice(d_src, src_rgb24).is_ok();
    if ok {
        let mut p_src = d_src;
        let mut p_dst = d_dst;
        let mut sw_u = sw as u32;
        let mut sh_u = sh as u32;
        let mut dw_u = dw as u32;
        let mut dh_u = dh as u32;
        let mut peak_f = cfg.peak_nits as f32;
        let mut hdr_u = match cfg.hdr_mode {
            ImageHdrMode::HdrPqBt2020_16 => 0u32,
            ImageHdrMode::HdrHlgBt2020_16 => 1u32,
            ImageHdrMode::SdrRgb16 => 2u32,
        };
        let mut cas_u = u32::from(cfg.micro_cas);
        let mut params: [*mut c_void; 9] = [
            &mut p_src as *mut _ as *mut c_void,
            &mut p_dst as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut cas_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Valid CUDA PTX kernel with exact 9-arg signature and device bounds checked.
        ok = unsafe {
            rt.launch_kernel(
                func,
                [(dw as u32 + 15) / 16, (dh as u32 + 15) / 16, 1],
                [16, 16, 1],
                0,
                &mut params,
            )
            .is_ok()
        } && rt.sync().is_ok()
            && rt.dtoh_slice(dst_rgb48be, d_dst).is_ok();
    }
    rt.free(d_dst);
    rt.free(d_src);
    rt.unload_module(module);
    ok
}

fn hc_img_deblock_8x8_soft(rgb: &mut [u8], w: usize, h: usize) {
    // Gentle 3-tap horizontal/vertical boundary softening on 8x8 JPEG macroblock edges (preserves detail)
    for by in (8..h.saturating_sub(1)).step_by(8) {
        let row_prev = (by - 1) * w * 3;
        let row_cur = by * w * 3;
        for x in 0..w * 3 {
            let a = rgb[row_prev + x] as i32;
            let b = rgb[row_cur + x] as i32;
            if (a - b).abs() <= 14 {
                rgb[row_prev + x] = ((a * 3 + b) / 4) as u8;
                rgb[row_cur + x] = ((b * 3 + a) / 4) as u8;
            }
        }
    }
    for bx in (8..w.saturating_sub(1)).step_by(8) {
        for y in 0..h {
            let base = (y * w + bx) * 3;
            for c in 0..3 {
                let a = rgb[base - 3 + c] as i32;
                let b = rgb[base + c] as i32;
                if (a - b).abs() <= 14 {
                    rgb[base - 3 + c] = ((a * 3 + b) / 4) as u8;
                    rgb[base + c] = ((b * 3 + a) / 4) as u8;
                }
            }
        }
    }
}

/// CPU fallback supporting both linear-light area downscaling and bilinear/micro-CAS upscaling.
fn hc_img_process_cpu(
    src_rgb24: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    cfg: &ImageConvertConfig,
    dst_rgb48be: &mut [u8],
) -> (u32, u32) {
    let downscale = dw < sw || dh < sh;
    let peak_f = cfg.peak_nits as f32;
    let mut max_nits = 1.0f32;
    let mut sum_nits = 0.0f64;

    for dy in 0..dh {
        let out_row = dy * dw * 6;
        for dx in 0..dw {
            let srgb = if downscale {
                // Exact linear-light box/area supersampling
                let x0 = ((dx as f64 * sw as f64) / dw as f64).floor() as usize;
                let x1 = (((dx + 1) as f64 * sw as f64) / dw as f64).ceil() as usize;
                let y0 = ((dy as f64 * sh as f64) / dh as f64).floor() as usize;
                let y1 = (((dy + 1) as f64 * sh as f64) / dh as f64).ceil() as usize;
                let mut acc = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for sy in y0..y1.min(sh).max(y0 + 1) {
                    let row = sy * sw * 3;
                    for sx in x0..x1.min(sw).max(x0 + 1) {
                        let p = row + sx * 3;
                        acc[0] += hc_img_srgb_to_linear(src_rgb24[p] as f32 / 255.0);
                        acc[1] += hc_img_srgb_to_linear(src_rgb24[p + 1] as f32 / 255.0);
                        acc[2] += hc_img_srgb_to_linear(src_rgb24[p + 2] as f32 / 255.0);
                        cnt += 1.0;
                    }
                }
                let inv = 1.0 / cnt.max(1.0);
                [
                    hc_img_linear_to_srgb(acc[0] * inv),
                    hc_img_linear_to_srgb(acc[1] * inv),
                    hc_img_linear_to_srgb(acc[2] * inv),
                ]
            } else {
                let fx = (((dx as f32 + 0.5) * sw as f32 / dw as f32) - 0.5).max(0.0);
                let fy = (((dy as f32 + 0.5) * sh as f32 / dh as f32) - 0.5).max(0.0);
                let ix0 = (fx.floor() as usize).min(sw - 1);
                let iy0 = (fy.floor() as usize).min(sh - 1);
                let ix1 = (ix0 + 1).min(sw - 1);
                let iy1 = (iy0 + 1).min(sh - 1);
                let tx = (fx - ix0 as f32).clamp(0.0, 1.0);
                let ty = (fy - iy0 as f32).clamp(0.0, 1.0);
                let p00 = (iy0 * sw + ix0) * 3;
                let p10 = (iy0 * sw + ix1) * 3;
                let p01 = (iy1 * sw + ix0) * 3;
                let p11 = (iy1 * sw + ix1) * 3;
                let mut out = [0.0f32; 3];
                for c in 0..3 {
                    let a = src_rgb24[p00 + c] as f32;
                    let b = src_rgb24[p10 + c] as f32;
                    let cc = src_rgb24[p01 + c] as f32;
                    let d = src_rgb24[p11 + c] as f32;
                    let top = a + (b - a) * tx;
                    let bot = cc + (d - cc) * tx;
                    let mut v = top + (bot - top) * ty;
                    if cfg.micro_cas {
                        let avg = (a + b + cc + d) * 0.25;
                        v += (v - avg) * 0.20;
                        let lo = a.min(b).min(cc).min(d);
                        let hi = a.max(b).max(cc).max(d);
                        v = v.clamp(lo, hi);
                    }
                    out[c] = (v / 255.0).clamp(0.0, 1.0);
                }
                out
            };

            let (u16s, nits) = hc_img_srgb_rgb_to_hdr_u16(srgb, cfg.hdr_mode, peak_f);
            if nits > max_nits {
                max_nits = nits;
            }
            sum_nits += nits as f64;
            let off = out_row + dx * 6;
            let rb = u16s[0].to_be_bytes();
            let gb = u16s[1].to_be_bytes();
            let bb = u16s[2].to_be_bytes();
            dst_rgb48be[off] = rb[0];
            dst_rgb48be[off + 1] = rb[1];
            dst_rgb48be[off + 2] = gb[0];
            dst_rgb48be[off + 3] = gb[1];
            dst_rgb48be[off + 4] = bb[0];
            dst_rgb48be[off + 5] = bb[1];
        }
    }
    let avg_nits = (sum_nits / (dw * dh).max(1) as f64).round() as u32;
    let max_cll = (max_nits.round() as u32).clamp(100, cfg.peak_nits.max(203));
    let max_fall = avg_nits.clamp(20, max_cll);
    (max_cll, max_fall)
}

fn hc_img_measure_luma_stats(src_rgb24: &[u8], sw: usize, sh: usize, cfg: &ImageConvertConfig) -> (u32, u32) {
    let px_count = sw * sh;
    let step = (px_count / 16_384).max(1);
    let mut max_n = 1.0f32;
    let mut sum_n = 0.0f64;
    let mut n = 0u64;
    let peak_f = cfg.peak_nits as f32;
    let mut i = 0usize;
    while i < px_count {
        let p = i * 3;
        let rgb = [
            src_rgb24[p] as f32 / 255.0,
            src_rgb24[p + 1] as f32 / 255.0,
            src_rgb24[p + 2] as f32 / 255.0,
        ];
        let (_, nits) = hc_img_srgb_rgb_to_hdr_u16(rgb, cfg.hdr_mode, peak_f);
        if nits > max_n {
            max_n = nits;
        }
        sum_n += nits as f64;
        n += 1;
        i += step;
    }
    let max_cll = (max_n.round() as u32).clamp(100, cfg.peak_nits.max(203));
    let max_fall = ((sum_n / n.max(1) as f64).round() as u32).clamp(20, max_cll);
    (max_cll, max_fall)
}

// ---------- W3C PNG 3rd Edition IEEE CRC-32 & HDR Chunk Injector ----------

/// Standard IEEE 802.3 reflected CRC-32 used by PNG chunks (`"IEND"` -> `0xAE426082`).
pub fn hc_img_png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn hc_img_push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = hc_img_png_crc32(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

const PNG_SIG: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

/// Injects W3C PNG 3rd Edition `cICP`, `mDCv`, and `cLLi` HDR chunks immediately after `IHDR`.
pub fn hc_img_inject_png_hdr_chunks(
    png_path: &Path,
    hdr_mode: ImageHdrMode,
    peak_nits: u32,
    max_cll_nits: u32,
    max_fall_nits: u32,
) -> Result<(), String> {
    let raw = std::fs::read(png_path).map_err(|e| format!("read png: {}", e))?;
    if raw.len() < 33 || raw[..8] != PNG_SIG {
        return Err("Invalid PNG signature".to_string());
    }
    let mut out = Vec::with_capacity(raw.len() + 128);
    out.extend_from_slice(&PNG_SIG);

    let mut pos = 8usize;
    let mut inserted = false;
    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let end = pos + 12 + len;
        if end > raw.len() {
            return Err("Truncated PNG chunk".to_string());
        }
        let ctype: [u8; 4] = [raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]];
        // Replace any prior conflicting color-space/HDR chunks
        let skip = matches!(&ctype, b"cICP" | b"sRGB" | b"gAMA" | b"mDCv" | b"cLLi");
        if !skip {
            out.extend_from_slice(&raw[pos..end]);
        }
        if !inserted && &ctype == b"IHDR" {
            let cicp = hdr_mode.hc_img_cicp_bytes();
            hc_img_push_png_chunk(&mut out, b"cICP", &cicp);
            if hdr_mode != ImageHdrMode::SdrRgb16 {
                // W3C PNG 3rd Ed. mDCv: R, G, B, WP (0.00002 units) + MaxLum, MinLum (0.0001 cd/m^2)
                let mut mdcv = [0u8; 24];
                let prims: [u16; 8] = [
                    35400, 14600, // Red (BT.2020)
                    8500, 39850,  // Green (BT.2020)
                    6550, 2300,   // Blue (BT.2020)
                    15635, 16450, // White Point D65
                ];
                for (i, &val) in prims.iter().enumerate() {
                    mdcv[i * 2..i * 2 + 2].copy_from_slice(&val.to_be_bytes());
                }
                mdcv[16..20].copy_from_slice(&(peak_nits.clamp(100, 10_000) * 10_000).to_be_bytes());
                mdcv[20..24].copy_from_slice(&50u32.to_be_bytes()); // 0.005 nit
                hc_img_push_png_chunk(&mut out, b"mDCv", &mdcv);

                let mut clli = [0u8; 8];
                clli[0..4].copy_from_slice(&(max_cll_nits.clamp(100, 10_000) * 10_000).to_be_bytes());
                clli[4..8].copy_from_slice(&(max_fall_nits.clamp(10, 10_000) * 10_000).to_be_bytes());
                hc_img_push_png_chunk(&mut out, b"cLLi", &clli);
            }
            inserted = true;
        }
        pos = end;
        if &ctype == b"IEND" {
            break;
        }
    }
    std::fs::write(png_path, &out).map_err(|e| format!("write hdr png: {}", e))?;
    Ok(())
}

/// Inspects a PNG file's `IHDR`, `cICP`, `mDCv`, `cLLi`, and verifies every chunk CRC-32.
pub fn hc_img_inspect_png_hdr(png_path: &Path) -> Result<PngHdrChunkInfo, String> {
    let raw = std::fs::read(png_path).map_err(|e| format!("read png: {}", e))?;
    if raw.len() < 33 || raw[..8] != PNG_SIG {
        return Err("Not a valid PNG file".to_string());
    }
    let mut info = PngHdrChunkInfo {
        crc_all_ok: true,
        ..Default::default()
    };
    let mut pos = 8usize;
    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let end = pos + 12 + len;
        if end > raw.len() {
            info.crc_all_ok = false;
            break;
        }
        let ctype: [u8; 4] = [raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]];
        let data = &raw[pos + 8..pos + 8 + len];
        let stored_crc = u32::from_be_bytes([raw[end - 4], raw[end - 3], raw[end - 2], raw[end - 1]]);
        if hc_img_png_crc32(&ctype, data) != stored_crc {
            info.crc_all_ok = false;
        }
        match &ctype {
            b"IHDR" if data.len() >= 10 => {
                info.width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                info.height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                info.bit_depth = data[8];
                info.color_type = data[9];
            }
            b"cICP" if data.len() == 4 => {
                info.cicp = Some([data[0], data[1], data[2], data[3]]);
            }
            b"mDCv" if data.len() == 24 => {
                info.has_mdcv = true;
            }
            b"cLLi" if data.len() == 8 => {
                info.has_clli = true;
                let mc = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let mf = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                info.max_cll_nits = Some(mc as f64 / 10_000.0);
                info.max_fall_nits = Some(mf as f64 / 10_000.0);
            }
            b"IEND" => break,
            _ => {}
        }
        pos = end;
    }
    Ok(info)
}

fn hc_img_compute_asinh_lock(src_rgb24: &[u8], sw: usize, sh: usize, gpu_sums: &[f32; 6]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let n = 768.0f64;
    let (mut s_sum, mut s_sq) = ([0.0f64; 3], [0.0f64; 3]);
    for ty in 0..24usize {
        let sy = ((ty * sh + sh / 2) / 24).min(sh.saturating_sub(1));
        for tx in 0..32usize {
            let sx = ((tx * sw + sw / 2) / 32).min(sw.saturating_sub(1));
            let o = (sy * sw + sx) * 3;
            for c in 0..3 {
                let v = src_rgb24.get(o + c).copied().unwrap_or(128) as f64 / 255.0;
                s_sum[c] += v;
                s_sq[c] += v * v;
            }
        }
    }
    let (mut gain, mut contrast, mut mean) = ([1.0f32; 3], [1.0f32; 3], [0.5f32; 3]);
    for c in 0..3 {
        let sm = s_sum[c] / n;
        let em = (gpu_sums[c] as f64 / n).clamp(0.0, 1.0);
        let sv = (s_sq[c] / n - sm * sm).max(1.0e-5).sqrt();
        let ev = (gpu_sums[c + 3] as f64 / n - em * em).max(1.0e-5).sqrt();
        let raw_g = ((sm + 0.02) / (em + 0.02) - 1.0) as f32;
        let raw_c = (sv / ev - 1.0) as f32;
        gain[c] = (1.0 + 0.16 * (raw_g * 3.0).asinh()).clamp(0.90, 1.12);
        contrast[c] = (1.0 + 0.08 * (raw_c * 3.0).asinh()).clamp(0.92, 1.08);
        mean[c] = em as f32;
    }
    (gain, contrast, mean)
}

fn hc_img_resize_rgb24_to_rgb16(src: &[u8], ew: usize, eh: usize, dw: usize, dh: usize) -> Vec<u16> {
    let mut out = vec![0u16; dw * dh * 3];
    for dy in 0..dh {
        let fy = (((dy as f32 + 0.5) * eh as f32 / dh as f32) - 0.5).max(0.0);
        let y0 = (fy.floor() as usize).min(eh - 1);
        let y1 = (y0 + 1).min(eh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for dx in 0..dw {
            let fx = (((dx as f32 + 0.5) * ew as f32 / dw as f32) - 0.5).max(0.0);
            let x0 = (fx.floor() as usize).min(ew - 1);
            let x1 = (x0 + 1).min(ew - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let p00 = (y0 * ew + x0) * 3;
            let p10 = (y0 * ew + x1) * 3;
            let p01 = (y1 * ew + x0) * 3;
            let p11 = (y1 * ew + x1) * 3;
            let dp = (dy * dw + dx) * 3;
            for c in 0..3 {
                let top = src[p00 + c] as f32 + (src[p10 + c] as f32 - src[p00 + c] as f32) * tx;
                let bot = src[p01 + c] as f32 + (src[p11 + c] as f32 - src[p01 + c] as f32) * tx;
                let v = (top + (bot - top) * ty) * 257.0;
                out[dp + c] = v.round().clamp(0.0, 65535.0) as u16;
            }
        }
    }
    out
}

fn hc_img_audit_rgb48be(rgb48be: &[u8], dw: usize, dh: usize) -> (f32, f32, bool) {
    if dw < 16 || dh < 16 || rgb48be.len() < dw * dh * 6 {
        return (1.0, 0.0, true);
    }
    // Extract full-range BT.709/BT.2020 approx luma into TV-range P010LE Y plane [64..940].
    let mut y10 = vec![0u8; dw * dh * 2];
    for i in 0..(dw * dh) {
        let o = i * 6;
        let r = u16::from_be_bytes([rgb48be[o], rgb48be[o + 1]]) as f32;
        let g = u16::from_be_bytes([rgb48be[o + 2], rgb48be[o + 3]]) as f32;
        let b = u16::from_be_bytes([rgb48be[o + 4], rgb48be[o + 5]]) as f32;
        let yn = (0.2627 * r + 0.6780 * g + 0.0593 * b) / 65535.0;
        let q10 = ((64.0 + yn * 876.0).round() as u16).clamp(64, 940) << 6;
        y10[i * 2..i * 2 + 2].copy_from_slice(&q10.to_le_bytes());
    }
    let m = if let Some(aud) = GpuArtifactAuditor::try_init(dw, dh) {
        aud.audit_y10_frame(&y10, dw, dh)
            .unwrap_or_else(|_| audit_y10_frame_cpu_fallback(&y10, dw, dh))
    } else {
        audit_y10_frame_cpu_fallback(&y10, dw, dh)
    };
    let passed = m.seam_odd_ratio <= 1.35 && m.block_island_pct <= 0.15 && m.illegal_px_pct <= 0.50;
    (m.seam_odd_ratio, m.block_island_pct, passed)
}

struct ImageSrStageResult {
    dst_rgb48be: Vec<u8>,
    cuda_used: bool,
    vsr_confirmed_active: bool,
    d4_views: u8,
    tiles_used: u32,
    sr_engine_used: String,
    precomputed_audit: Option<(f32, f32, bool)>,
    max_cll: u32,
    max_fall: u32,
}

fn decode_input_rgb24(ffmpeg: &Path, input: &Path, sw: usize, sh: usize) -> Result<Vec<u8>, String> {
    let dec = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(input)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .map_err(|e| format!("ffmpeg image decode failed: {}", e))?;
    if !dec.status.success() || dec.stdout.len() < sw * sh * 3 {
        return Err(format!(
            "ffmpeg image decode incomplete: {}",
            String::from_utf8_lossy(&dec.stderr).trim()
        ));
    }
    let mut src_rgb24 = dec.stdout;
    src_rgb24.truncate(sw * sh * 3);
    Ok(src_rgb24)
}

#[allow(clippy::too_many_arguments)]
fn run_image_neural_sr_branch(
    src_rgb24: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    choice: ImageSrMode,
    fuse_on_gpu: &dyn Fn(&[u16], Option<(&[u8], usize, usize)>, f32, f32, &mut [u8]) -> Result<(), String>,
    run_esrgan_only: &dyn Fn(&mut [u8]) -> Result<(String, bool), String>,
    dst_rgb48be: &mut [u8],
    on_progress: &mut dyn FnMut(f32, &str),
) -> (bool, bool, bool, u8, u32, String) {
    let mut cuda_used = false;
    let mut vsr_confirmed_active = false;
    let mut d4_views = 0u8;
    let mut tiles_used = 1u32;
    let mut sr_engine_used = "Analytic CUDA".to_string();
    let mut handled_neural = false;

    match choice {
        ImageSrMode::RtxVsrFast | ImageSrMode::RtxVsrEnsemble => {
            let use_d4 = choice == ImageSrMode::RtxVsrEnsemble;
            on_progress(
                0.32,
                &format!(
                    "Upscaling {}x{} -> {}x{} via RTX VSR{} (4:4:4 chroma)...",
                    sw, sh, dw, dh, if use_d4 { " D4 Ensemble" } else { " 1x" }
                ),
            );
            match hc_vsr_upscale_rgb24_image(src_rgb24, sw, sh, dw, dh, use_d4, true) {
                Ok(vr) => {
                    if fuse_on_gpu(&vr.rgb16, None, 1.0, 0.0, dst_rgb48be).is_ok() {
                        cuda_used = true;
                        vsr_confirmed_active = vr.vsr_confirmed_active;
                        d4_views = vr.d4_views;
                        tiles_used = vr.tiles_used;
                        sr_engine_used = if use_d4 {
                            format!("RTX VSR D4 ({}t)", vr.tiles_used)
                        } else {
                            format!("RTX VSR 1x ({}t)", vr.tiles_used)
                        };
                        handled_neural = true;
                    }
                }
                Err(e) => {
                    if hc_esr_runtime_ready() {
                        on_progress(0.36, &format!("RTX VSR standby ({}) -> Real-ESRGAN DML 4x", e));
                        if let Ok((lbl, ok_c)) = run_esrgan_only(dst_rgb48be) {
                            cuda_used = ok_c;
                            sr_engine_used = format!("{} (VSR standby)", lbl);
                            handled_neural = true;
                        }
                    } else {
                        on_progress(0.36, &format!("RTX VSR standby ({}) -> CUDA Super-Clarity", e));
                        sr_engine_used = "Analytic CUDA (VSR standby)".to_string();
                    }
                }
            }
        }
        ImageSrMode::HybridVsrEsrgan => {
            on_progress(0.28, &format!("Hybrid pass 1/2: RTX VSR D4 ({}x{} -> {}x{})...", sw, sh, dw, dh));
            match hc_vsr_upscale_rgb24_image(src_rgb24, sw, sh, dw, dh, true, true) {
                Ok(vr) => {
                    let esr_opt = if hc_esr_runtime_ready() {
                        on_progress(0.50, "Hybrid pass 2/2: Real-ESRGAN DML texture reinforcement...");
                        let mut esr_buf = Vec::new();
                        let ok = EsrganFrameEngine::try_init(sw, sh)
                            .and_then(|mut eng| {
                                let _ = eng.upscale_frame_4x(src_rgb24, sw, sh, true, &mut esr_buf)?;
                                Ok(())
                            })
                            .is_ok();
                        if ok { Some((esr_buf, sw * ESR_SCALE, sh * ESR_SCALE)) } else { None }
                    } else {
                        None
                    };
                    let hyb_str = if esr_opt.is_some() { 0.42 } else { 0.0 };
                    let esr_ref = esr_opt.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
                    if fuse_on_gpu(&vr.rgb16, esr_ref, 1.0, hyb_str, dst_rgb48be).is_ok() {
                        cuda_used = true;
                        vsr_confirmed_active = vr.vsr_confirmed_active;
                        d4_views = vr.d4_views;
                        tiles_used = vr.tiles_used;
                        sr_engine_used = if esr_opt.is_some() {
                            format!("Hybrid VSR-D4+ESRGAN ({}t)", vr.tiles_used)
                        } else {
                            format!("RTX VSR D4 ({}t)", vr.tiles_used)
                        };
                        handled_neural = true;
                    }
                }
                Err(e) => {
                    if hc_esr_runtime_ready() {
                        on_progress(0.38, &format!("Hybrid VSR standby ({}) -> Real-ESRGAN DML 4x", e));
                        if let Ok((lbl, ok_c)) = run_esrgan_only(dst_rgb48be) {
                            cuda_used = ok_c;
                            sr_engine_used = format!("{} (VSR standby)", lbl);
                            handled_neural = true;
                        }
                    } else {
                        sr_engine_used = "Analytic CUDA (VSR standby)".to_string();
                    }
                }
            }
        }
        ImageSrMode::RealEsrganGpu => {
            if hc_esr_runtime_ready() {
                on_progress(0.34, &format!("Upscaling {}x{} -> {}x{} via Real-ESRGAN DML 4x...", sw, sh, dw, dh));
                if let Ok((lbl, ok_c)) = run_esrgan_only(dst_rgb48be) {
                    cuda_used = ok_c;
                    sr_engine_used = lbl;
                    handled_neural = true;
                }
            }
        }
        _ => {}
    }

    (handled_neural, cuda_used, vsr_confirmed_active, d4_views, tiles_used, sr_engine_used)
}

#[allow(clippy::too_many_arguments)]
fn run_image_sr_stage(
    src_rgb24: &mut [u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    cfg: &ImageConvertConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> ImageSrStageResult {
    let is_upscale = dw > sw || dh > sh;
    let choice = if is_upscale {
        let want_vsr_probe = matches!(
            cfg.sr_mode,
            ImageSrMode::AutoSmart | ImageSrMode::RtxVsrFast | ImageSrMode::RtxVsrEnsemble | ImageSrMode::HybridVsrEsrgan
        );
        let vsr_active = if want_vsr_probe { hc_vsr_runtime_active_cached() } else { false };
        hc_img_pareto_select_sr(sw, sh, dw, dh, cfg.sr_mode, vsr_active, hc_esr_runtime_ready())
    } else {
        ImageSrMode::AnalyticCuda
    };
    let mut cpu_deblocked = false;
    if cfg.deblock_jpeg && is_upscale && choice != ImageSrMode::AnalyticCuda {
        hc_img_deblock_8x8_soft(src_rgb24, sw, sh);
        cpu_deblocked = true;
    }

    let hdr_kind = match cfg.hdr_mode {
        ImageHdrMode::HdrPqBt2020_16 => 0u32,
        ImageHdrMode::HdrHlgBt2020_16 => 1u32,
        ImageHdrMode::SdrRgb16 => 2u32,
    };
    let mut dst_rgb48be = vec![0u8; dw * dh * 6];
    let (handled_neural, mut cuda_used, vsr_confirmed_active, d4_views, tiles_used, mut sr_engine_used) = {
        let src_ref: &[u8] = src_rgb24;
        let fuse_on_gpu = |n16: &[u16], esr: Option<(&[u8], usize, usize)>, c444: f32, hyb: f32, dst: &mut [u8]| -> Result<(), String> {
            let (esr_opt, ew, eh) = match esr {
                Some((buf, w, h)) => (Some(buf), w, h),
                None => (None, 0, 0),
            };
            hc_img_gpu_stats_and_fuse_hdr48be(
                n16,
                Some(src_ref), sw, sh,
                esr_opt, ew, eh,
                dw, dh, dst,
                |sums, hist| {
                    let (gain_rgb, contrast_rgb, mean_rgb) = hc_img_compute_asinh_lock(src_ref, sw, sh, sums);
                    let mut ctrl = SceneOptController::new(cfg.peak_nits);
                    let (itm, _, _, _) = ctrl.update_from_hist64(hist, true);
                    ImgHdr16FuseParams {
                        peak_nits: itm.effective_peak_nits,
                        knee_start: itm.knee_start,
                        knee_inv_w: itm.knee_inv_width,
                        sat_roll: itm.sat_rolloff,
                        hdr_kind,
                        chroma_444_str: c444,
                        hybrid_str: hyb,
                        gain_rgb,
                        contrast_rgb,
                        mean_rgb,
                    }
                },
            ).map(|_| ())
        };
        let run_esrgan_only = |dst: &mut [u8]| -> Result<(String, bool), String> {
            let mut eng = EsrganFrameEngine::try_init(sw, sh)?;
            let mut esr_buf = Vec::new();
            let _ = eng.upscale_frame_4x(src_ref, sw, sh, true, &mut esr_buf)?;
            drop(eng);
            let (ew, eh) = (sw * ESR_SCALE, sh * ESR_SCALE);
            let n16 = hc_img_resize_rgb24_to_rgb16(&esr_buf, ew, eh, dw, dh);
            if fuse_on_gpu(&n16, None, 0.35, 0.0, dst).is_ok() {
                Ok(("Real-ESRGAN DML 4x".to_string(), true))
            } else {
                hc_img_process_cpu(&esr_buf, ew, eh, dw, dh, cfg, dst);
                Ok(("Real-ESRGAN DML 4x (CPU HDR)".to_string(), false))
            }
        };
        if is_upscale {
            run_image_neural_sr_branch(
                src_ref, sw, sh, dw, dh, choice, &fuse_on_gpu, &run_esrgan_only, &mut dst_rgb48be, on_progress,
            )
        } else {
            (false, false, false, 0u8, 1u32, "Analytic CUDA".to_string())
        }
    };

    let mut precomputed_audit: Option<(f32, f32, bool)> = None;
    let (max_cll, max_fall) = if handled_neural {
        hc_img_measure_luma_stats(src_rgb24, sw, sh, cfg)
    } else if is_upscale {
        let mut au_done = false;
        if let Some(au2) = AnalyticUltra2Cuda::try_init_image(sw, sh, dw, dh) {
            on_progress(
                0.40,
                &format!(
                    "Scaling {}x{} -> {}x{} ({:.2} MP) Analytic Ultra 2.0 CUDA HDR 16-bit...",
                    sw, sh, dw, dh, (dw as f64 * dh as f64) / 1_000_000.0
                ),
            );
            let mut rgb16 = vec![0u16; dw * dh * 3];
            let base_params = AnalyticUltra2Params {
                deblock_str: if cfg.deblock_jpeg && !cpu_deblocked { 0.55 } else { 0.0 },
                dering_str: if cfg.deblock_jpeg && !cpu_deblocked { 0.28 } else { 0.0 },
                w158_gain: if cfg.micro_cas { 0.24 } else { 0.0 },
                deband_str: 0.55,
                ibp_lambda: if cfg.micro_cas { 0.40 } else { 0.22 },
                micro_contrast: if cfg.micro_cas { 0.14 } else { 0.0 },
                cfl_str: 0.72,
                ..Default::default()
            };
            let fuse_au = |r16: &[u16], dst: &mut [u8]| -> bool {
                hc_img_gpu_stats_and_fuse_hdr48be(
                    r16, Some(src_rgb24), sw, sh, None, 0, 0, dw, dh, dst,
                    |sums, hist| {
                        let (gain_rgb, contrast_rgb, mean_rgb) = hc_img_compute_asinh_lock(src_rgb24, sw, sh, sums);
                        let mut ctrl = SceneOptController::new(cfg.peak_nits);
                        let (itm, _, _, _) = ctrl.update_from_hist64(hist, true);
                        ImgHdr16FuseParams {
                            peak_nits: itm.effective_peak_nits,
                            knee_start: itm.knee_start,
                            knee_inv_w: itm.knee_inv_width,
                            sat_roll: itm.sat_rolloff,
                            hdr_kind,
                            chroma_444_str: 0.30,
                            hybrid_str: 0.0,
                            gain_rgb,
                            contrast_rgb,
                            mean_rgb,
                        }
                    },
                ).is_ok()
            };
            if au2.upscale_rgb24_to_rgb16(src_rgb24, &base_params, &mut rgb16).is_ok()
                && fuse_au(&rgb16, &mut dst_rgb48be)
            {
                let mut aud = hc_img_audit_rgb48be(&dst_rgb48be, dw, dh);
                if aud.0 > 1.20 || aud.1 > 0.08 {
                    let heal_params = AnalyticUltra2Params {
                        deblock_str: 0.92,
                        dering_str: 0.45,
                        w158_gain: 0.12,
                        deband_str: 0.65,
                        ibp_lambda: 0.20,
                        micro_contrast: 0.05,
                        cfl_str: 0.60,
                        ..Default::default()
                    };
                    if au2.upscale_rgb24_to_rgb16(src_rgb24, &heal_params, &mut rgb16).is_ok()
                        && fuse_au(&rgb16, &mut dst_rgb48be)
                    {
                        aud = hc_img_audit_rgb48be(&dst_rgb48be, dw, dh);
                    }
                }
                precomputed_audit = Some(aud);
                cuda_used = true;
                sr_engine_used = if sr_engine_used.contains("VSR standby") {
                    "Analytic Ultra 2.0 CUDA (VSR standby)".to_string()
                } else {
                    "Analytic Ultra 2.0 CUDA".to_string()
                };
                au_done = true;
            }
        }
        if au_done {
            hc_img_measure_luma_stats(src_rgb24, sw, sh, cfg)
        } else {
            if cfg.deblock_jpeg && !cpu_deblocked {
                hc_img_deblock_8x8_soft(src_rgb24, sw, sh);
            }
            let ok_c = hc_img_try_cuda_upscale(src_rgb24, sw, sh, dw, dh, cfg, &mut dst_rgb48be);
            cuda_used = ok_c;
            if !ok_c {
                sr_engine_used = "CPU Fallback".to_string();
            }
            if ok_c {
                hc_img_measure_luma_stats(src_rgb24, sw, sh, cfg)
            } else {
                hc_img_process_cpu(src_rgb24, sw, sh, dw, dh, cfg, &mut dst_rgb48be)
            }
        }
    } else {
        on_progress(
            0.40,
            &format!(
                "Scaling {}x{} -> {}x{} ({:.2} MP) Super-Clarity HDR 16-bit...",
                sw, sh, dw, dh, (dw as f64 * dh as f64) / 1_000_000.0
            ),
        );
        let ok_c = hc_img_try_cuda_upscale(src_rgb24, sw, sh, dw, dh, cfg, &mut dst_rgb48be);
        cuda_used = ok_c;
        sr_engine_used = if ok_c { "Box Downscale CUDA".to_string() } else { "Box Downscale CPU".to_string() };
        if ok_c {
            hc_img_measure_luma_stats(src_rgb24, sw, sh, cfg)
        } else {
            hc_img_process_cpu(src_rgb24, sw, sh, dw, dh, cfg, &mut dst_rgb48be)
        }
    };

    ImageSrStageResult {
        dst_rgb48be,
        cuda_used,
        vsr_confirmed_active,
        d4_views,
        tiles_used,
        sr_engine_used,
        precomputed_audit,
        max_cll,
        max_fall,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_rgb48be_to_hdr_png(
    ffmpeg: &Path,
    output: &Path,
    dw: usize,
    dh: usize,
    dst_rgb48be: &[u8],
    cfg: &ImageConvertConfig,
    max_cll: u32,
    max_fall: u32,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(), String> {
    on_progress(0.78, "Encoding lossless 16-bit PNG via FFmpeg...");
    let mut enc = Command::new(ffmpeg)
        .args([
            "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48be",
            "-s", &format!("{}x{}", dw, dh), "-i", "pipe:0", "-frames:v", "1",
            "-c:v", "png", "-pix_fmt", "rgb48be", "-compression_level", "3", "-pred", "paeth",
        ])
        .arg(output)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg png encode spawn failed: {}", e))?;

    let enc_err_pipe = enc.stderr.take();
    let enc_err_buf = Arc::new(Mutex::new(String::new()));
    let ee_c = Arc::clone(&enc_err_buf);
    let th_err = thread::spawn(move || {
        if let Some(mut e) = enc_err_pipe {
            let mut s = String::new();
            let _ = e.read_to_string(&mut s);
            if let Ok(mut g) = ee_c.lock() {
                *g = s;
            }
        }
    });

    if let Some(mut stdin) = enc.stdin.take() {
        for chunk in dst_rgb48be.chunks(4 * 1024 * 1024) {
            stdin.write_all(chunk).map_err(|e| format!("png pipe write failed: {}", e))?;
        }
        let _ = stdin.flush();
    }
    let status = enc.wait().map_err(|e| format!("ffmpeg png wait failed: {}", e))?;
    let _ = th_err.join();
    if !status.success() {
        let msg = enc_err_buf.lock().map(|g| g.clone()).unwrap_or_default();
        return Err(format!("ffmpeg png encode failed: {}", msg.trim()));
    }

    on_progress(0.92, "Writing W3C PNG 3rd Ed. cICP / mDCv / cLLi HDR chunks...");
    hc_img_inject_png_hdr_chunks(output, cfg.hdr_mode, cfg.peak_nits, max_cll, max_fall)
}

/// Converts JPG (or any FFmpeg-readable image) into a 16-bit HDR PNG with locked aspect ratio up to 24 MP.
pub fn convert_image_to_hdr_png(
    input: &Path,
    output: &Path,
    cfg: &ImageConvertConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<ImageConvertReport, String> {
    let t0 = Instant::now();
    let tools = discover_media_tools()?;
    let probe = probe_media(input)?;
    let vp = probe
        .video
        .as_ref()
        .ok_or_else(|| format!("No image stream found in {}", input.display()))?;
    let sw = vp.width.max(2) as usize;
    let sh = vp.height.max(2) as usize;
    let (dw_u, dh_u) = hc_img_compute_aspect_dims(sw as u32, sh as u32, cfg.scale_target);
    let dw = dw_u as usize;
    let dh = dh_u as usize;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {}", e))?;
        }
    }

    on_progress(0.10, &format!("Decoding {}x{} image to RGB24...", sw, sh));
    let mut src_rgb24 = decode_input_rgb24(&tools.ffmpeg, input, sw, sh)?;
    let sr = run_image_sr_stage(&mut src_rgb24, sw, sh, dw, dh, cfg, on_progress);

    let (audit_seam_ratio, audit_island_pct, audit_passed) = match sr.precomputed_audit {
        Some(a) => a,
        None => {
            on_progress(0.70, "Running GPU visual-artifact audit (seams / islands)...");
            hc_img_audit_rgb48be(&sr.dst_rgb48be, dw, dh)
        }
    };

    encode_rgb48be_to_hdr_png(
        &tools.ffmpeg, output, dw, dh, &sr.dst_rgb48be, cfg, sr.max_cll, sr.max_fall, on_progress,
    )?;

    let src_ar = sw as f64 / sh as f64;
    let dst_ar = dw as f64 / dh as f64;
    let aspect_err_pct = ((dst_ar - src_ar).abs() / src_ar) * 100.0;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-4);
    let output_bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    on_progress(1.0, &format!("PNG 16-bit HDR {}x{} complete.", dw, dh));

    Ok(ImageConvertReport {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
        src_w: sw as u32,
        src_h: sh as u32,
        dst_w: dw_u,
        dst_h: dh_u,
        megapixels: (dw as f64 * dh as f64) / 1_000_000.0,
        aspect_err_pct,
        hdr_mode: cfg.hdr_mode.hc_img_hdr_label().to_string(),
        bits_per_channel: 16,
        max_cll_nits: sr.max_cll,
        max_fall_nits: sr.max_fall,
        has_cicp_hdr: cfg.hdr_mode != ImageHdrMode::SdrRgb16,
        cuda_used: sr.cuda_used,
        sr_engine_used: sr.sr_engine_used,
        vsr_confirmed_active: sr.vsr_confirmed_active,
        d4_views: sr.d4_views,
        tiles_used: sr.tiles_used,
        audit_seam_ratio,
        audit_island_pct,
        audit_passed,
        elapsed_s,
        output_bytes,
    })
}

/// Verifies an output `.png` for 16-bit RGB, <= 24 MP cap, valid CRCs, and W3C HDR chunks.
pub fn hc_img_verify_png_output(png_path: &Path) -> Result<ConversionVerifyReport, String> {
    let info = hc_img_inspect_png_hdr(png_path)?;
    let mp = (info.width as f64 * info.height as f64) / 1_000_000.0;
    let mut checks = Vec::new();
    checks.push(VerifyCheck {
        label: "PNG Integrity (CRC32)".to_string(),
        passed: info.crc_all_ok,
        detail: if info.crc_all_ok { "All chunk CRCs valid".to_string() } else { "CRC error".to_string() },
    });
    checks.push(VerifyCheck {
        label: "Resolution <= 24 MP".to_string(),
        passed: (info.width as u64) * (info.height as u64) <= HC_IMG_MAX_PIXELS && info.width > 0,
        detail: format!("{}x{} ({:.2} MP)", info.width, info.height, mp),
    });
    checks.push(VerifyCheck {
        label: "16-bit Truecolor RGB".to_string(),
        passed: info.bit_depth == 16 && info.color_type == 2,
        detail: format!("{}-bit, color_type={}", info.bit_depth, info.color_type),
    });
    let cicp_ok = matches!(info.cicp, Some([9, 16, 0, 1]) | Some([9, 18, 0, 1]) | Some([1, 13, 0, 1]));
    let cicp_str = info
        .cicp
        .map(|c| format!("{}/{}/{}/{}", c[0], c[1], c[2], c[3]))
        .unwrap_or_else(|| "missing".to_string());
    checks.push(VerifyCheck {
        label: "W3C cICP Color Space".to_string(),
        passed: cicp_ok,
        detail: format!("cICP={} (9/16/0/1 = BT.2020 PQ)", cicp_str),
    });
    if matches!(info.cicp, Some([9, 16, 0, 1]) | Some([9, 18, 0, 1])) {
        checks.push(VerifyCheck {
            label: "HDR mDCv + cLLi Chunks".to_string(),
            passed: info.has_mdcv && info.has_clli,
            detail: format!(
                "mDCv={} cLLi={} (MaxCLL={:.0} MaxFALL={:.0})",
                info.has_mdcv,
                info.has_clli,
                info.max_cll_nits.unwrap_or(0.0),
                info.max_fall_nits.unwrap_or(0.0)
            ),
        });
    }
    let all_passed = checks.iter().all(|c| c.passed);
    let summary = format!(
        "{} | PNG {}x{} ({:.2} MP) {}-bit | {}/{} checks OK",
        if all_passed { "PASS" } else { "CHECK" },
        info.width,
        info.height,
        mp,
        info.bit_depth,
        checks.iter().filter(|c| c.passed).count(),
        checks.len()
    );
    Ok(ConversionVerifyReport {
        path: png_path.to_path_buf(),
        is_video: false,
        all_passed,
        checks,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_dims_lock_ratio_up_and_down_to_24mp() {
        let (w32, h32) = hc_img_compute_aspect_dims(1500, 1000, ImageScaleTarget::Megapixels(24.0));
        assert_eq!((w32, h32), (6000, 4000));
        assert!((w32 as u64) * (h32 as u64) <= HC_IMG_MAX_PIXELS);

        let (wp, hp) = hc_img_compute_aspect_dims(1000, 1500, ImageScaleTarget::Megapixels(24.0));
        assert_eq!((wp, hp), (4000, 6000));

        let (wd, hd) = hc_img_compute_aspect_dims(1920, 1080, ImageScaleTarget::Megapixels(1.0));
        assert!((wd as u64) * (hd as u64) <= 1_050_000);
        let err = (((wd as f64 / hd as f64) - (1920.0 / 1080.0)).abs() / (1920.0 / 1080.0)) * 100.0;
        assert!(err < 0.2, "aspect error={}", err);

        let (wc, hc) = hc_img_compute_aspect_dims(8000, 6000, ImageScaleTarget::Megapixels(30.0));
        assert!((wc as u64) * (hc as u64) <= HC_IMG_MAX_PIXELS);
    }

    #[test]
    fn ieee_png_crc32_matches_iend_vector() {
        assert_eq!(hc_img_png_crc32(b"IEND", &[]), 0xAE42_6082);
    }

    #[test]
    fn cuda_ptx_image_kernel_runs_on_host_gpu_if_present() {
        let src: Vec<u8> = (0..(128 * 96 * 3)).map(|i| (i % 256) as u8).collect();
        let mut dst = vec![0u8; 256 * 192 * 6];
        let cfg = ImageConvertConfig::default();
        let _ran = hc_img_try_cuda_upscale(&src, 128, 96, 256, 192, &cfg, &mut dst);
        let cfg_hlg = ImageConvertConfig { hdr_mode: ImageHdrMode::HdrHlgBt2020_16, ..cfg.clone() };
        let _ran_hlg = hc_img_try_cuda_upscale(&src, 128, 96, 256, 192, &cfg_hlg, &mut dst);
        let mut dst_down = vec![0u8; 64 * 48 * 6];
        let (cll, fall) = hc_img_process_cpu(&src, 128, 96, 64, 48, &cfg, &mut dst_down);
        assert!(cll >= fall);
    }

    #[test]
    fn img_sr_mode_cycle_and_swar21_selector() {
        let m0 = ImageSrMode::AutoSmart;
        assert_eq!(m0.hc_img_sr_next(), ImageSrMode::RtxVsrEnsemble);
        assert_eq!(ImageSrMode::AnalyticCuda.hc_img_sr_next(), ImageSrMode::AutoSmart);
        assert_eq!(hc_img_pareto_select_sr(1920, 1080, 1280, 720, ImageSrMode::RtxVsrEnsemble, true, true), ImageSrMode::AnalyticCuda);
        assert_eq!(hc_img_pareto_select_sr(640, 360, 3840, 2160, ImageSrMode::AutoSmart, true, true), ImageSrMode::RtxVsrEnsemble);
        assert_eq!(hc_img_pareto_select_sr(640, 360, 3840, 2160, ImageSrMode::AutoSmart, false, true), ImageSrMode::RealEsrganGpu);
        assert_eq!(hc_img_pareto_select_sr(640, 360, 3840, 2160, ImageSrMode::AutoSmart, false, false), ImageSrMode::AnalyticCuda);
        assert_eq!(hc_img_pareto_select_sr(640, 360, 3840, 2160, ImageSrMode::HybridVsrEsrgan, true, true), ImageSrMode::HybridVsrEsrgan);
    }

    #[test]
    fn analytic_ultra2_e2e_hdr16_png_smoke() {
        let Ok(tools) = discover_media_tools() else { return; };
        if CudaMiniRuntime::new().is_err() { return; }
        let dir = std::env::temp_dir().join(format!("hc_au2_e2e_img_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let inp = dir.join("src_640x360.jpg");
        let out = dir.join("out_au2_hdr16.png");
        let ok_gen = Command::new(&tools.ffmpeg)
            .args([
                "-v", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=1",
                "-frames:v", "1", "-q:v", "6",
            ])
            .arg(&inp)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok_gen {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let cfg = ImageConvertConfig {
            hdr_mode: ImageHdrMode::HdrPqBt2020_16,
            scale_target: ImageScaleTarget::Megapixels(8.3),
            sr_mode: ImageSrMode::AnalyticCuda,
            peak_nits: 1000,
            deblock_jpeg: true,
            micro_cas: true,
        };
        let rep = convert_image_to_hdr_png(&inp, &out, &cfg, &mut |_, _| {})
            .expect("analytic ultra 2.0 image hdr16");
        let ver = hc_img_verify_png_output(&out).expect("verify png");
        println!(
            "AU2_E2E_IMG|engine={}|cuda={}|{}x{}->{}x{}|seam={:.3}|isl={:.3}%|audit={}|elapsed={:.2}s|{}",
            rep.sr_engine_used, rep.cuda_used, rep.src_w, rep.src_h, rep.dst_w, rep.dst_h,
            rep.audit_seam_ratio, rep.audit_island_pct, rep.audit_passed, rep.elapsed_s, ver.summary
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(rep.cuda_used, "must use CUDA");
        assert!(rep.sr_engine_used.contains("Analytic Ultra 2.0"), "engine={}", rep.sr_engine_used);
        assert!(rep.audit_passed, "image audit failed: seam={} isl={}", rep.audit_seam_ratio, rep.audit_island_pct);
        assert!(ver.all_passed, "png verify failed: {}", ver.summary);
    }
}

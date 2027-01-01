//! HyperCutout Core — Pure-Rust Types, Oklab/Linear-Light Optics, 8-Sector Directional Light
//! Probe, 2- & 3-Layer Picture Plate Splitter, Active-Boundary Tile Masking, and Alpha-Driven
//! Per-CTU `qpDeltaMap` Planner.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `cycles = 0`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Cached logical CPU worker count clamped to `[2, 12]` for multi-core matting, blur,
/// bokeh, and integer BT.709 conversion without over-subscribing thread pools.
pub fn hc_worker_threads() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 12)
    })
}

/// Background layering mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutBgKind {
    /// Static picture background, 2 layers: L0 pre-baked plate + L1 cutout subject.
    Picture2Layer,
    /// Static picture background, 3 layers: L0 far plate (inpainted) + L1 subject + L2 occluder.
    Picture3Layer,
    /// Dynamic video background, 2 layers: L0 live video + L1 dynamically relit cutout subject.
    Video2Layer,
}

impl Default for CutoutBgKind {
    fn default() -> Self {
        Self::Picture3Layer
    }
}

impl CutoutBgKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Picture2Layer => "PICTURE 2-LAYER (FAST)",
            Self::Picture3Layer => "PICTURE 3-LAYER (DEPTH)",
            Self::Video2Layer => "VIDEO 2-LAYER (LIVE RELIGHT)",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::Picture2Layer => "pic2",
            Self::Picture3Layer => "pic3",
            Self::Video2Layer => "vid2",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Picture3Layer => Self::Picture2Layer,
            Self::Picture2Layer => Self::Video2Layer,
            Self::Video2Layer => Self::Picture3Layer,
        }
    }

    pub fn is_picture(self) -> bool {
        matches!(self, Self::Picture2Layer | Self::Picture3Layer)
    }

    pub fn is_three_layer(self) -> bool {
        matches!(self, Self::Picture3Layer)
    }
}

/// Non-bluescreen matting engine tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutMatteMode {
    /// Automatically picks best available tier (RVM DirectML > Clean-Plate S^3 > Pure-GPU).
    AutoBest,
    /// Robust Video Matting ONNX via DirectML/CPU (`rvm_mobilenetv3_fp16.onnx`).
    RvmDirectMl,
    /// 1-second empty-room clean plate difference in shadow-invariant S^3 chromaticity space.
    CleanPlateS3,
    /// Zero-ML pure-GPU/CPU adaptive border-model + saliency/skin/motion fallback.
    PureGpuAdaptive,
}

impl Default for CutoutMatteMode {
    fn default() -> Self {
        Self::AutoBest
    }
}

impl CutoutMatteMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoBest => "AUTO (BEST TIER)",
            Self::RvmDirectMl => "RVM DIRECTML",
            Self::CleanPlateS3 => "CLEAN-PLATE S3",
            Self::PureGpuAdaptive => "PURE-GPU ADAPTIVE",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::AutoBest => "auto",
            Self::RvmDirectMl => "rvm",
            Self::CleanPlateS3 => "cleanplate",
            Self::PureGpuAdaptive => "gpu",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::AutoBest => Self::RvmDirectMl,
            Self::RvmDirectMl => Self::CleanPlateS3,
            Self::CleanPlateS3 => Self::PureGpuAdaptive,
            Self::PureGpuAdaptive => Self::AutoBest,
        }
    }
}

/// Output video encoder path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutCodec {
    /// Direct zero-copy CUDA -> NVENC 13.1 HEVC 10-bit (`P010LE`).
    NvencHevc10,
    /// Direct zero-copy CUDA -> NVENC 13.1 AV1 10-bit (`P010LE`, Ada/Blackwell).
    NvencAv1_10,
    /// Direct zero-copy CUDA -> NVENC 13.1 HEVC 8-bit (`NV12`).
    NvencHevc8,
    /// Universal FFmpeg HEVC (`hevc_nvenc`/`hevc_amf`/`hevc_qsv`/`libx265`).
    FfmpegHevc,
    /// Universal FFmpeg H.264 (`h264_nvenc`/`h264_amf`/`h264_qsv`/`libx264`).
    FfmpegH264,
    /// Native zero-FFmpeg Windows Media Foundation H.264 (`IMFSinkWriter` HW/SW MFT).
    MediaFoundationH264,
}

impl Default for CutoutCodec {
    fn default() -> Self {
        Self::NvencHevc10
    }
}

impl CutoutCodec {
    pub fn label(self) -> &'static str {
        match self {
            Self::NvencHevc10 => "NVENC HEVC 10-BIT",
            Self::NvencAv1_10 => "NVENC AV1 10-BIT",
            Self::NvencHevc8 => "NVENC HEVC 8-BIT",
            Self::FfmpegHevc => "FFMPEG HEVC AUTO",
            Self::FfmpegH264 => "FFMPEG H.264 AUTO",
            Self::MediaFoundationH264 => "WINDOWS MF H.264",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::NvencHevc10 => "hevc10",
            Self::NvencAv1_10 => "av1",
            Self::NvencHevc8 => "hevc8",
            Self::FfmpegHevc => "ffhevc",
            Self::FfmpegH264 => "h264",
            Self::MediaFoundationH264 => "mf-h264",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::NvencHevc10 => Self::NvencAv1_10,
            Self::NvencAv1_10 => Self::NvencHevc8,
            Self::NvencHevc8 => Self::FfmpegHevc,
            Self::FfmpegHevc => Self::FfmpegH264,
            Self::FfmpegH264 => Self::MediaFoundationH264,
            Self::MediaFoundationH264 => Self::NvencHevc10,
        }
    }

    pub fn block_size(self) -> u32 {
        match self {
            Self::NvencAv1_10 => 64,
            Self::NvencHevc10 | Self::NvencHevc8 | Self::FfmpegHevc => 32,
            Self::FfmpegH264 | Self::MediaFoundationH264 => 16,
        }
    }

    pub fn is_10bit(self) -> bool {
        matches!(self, Self::NvencHevc10 | Self::NvencAv1_10)
    }

    pub fn is_direct_nvenc(self) -> bool {
        matches!(self, Self::NvencHevc10 | Self::NvencAv1_10 | Self::NvencHevc8)
    }
}

/// Output frame aspect ratio preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutAspect {
    Landscape16x9,
    Vertical9x16,
    Square1x1,
}

impl Default for CutoutAspect {
    fn default() -> Self {
        Self::Landscape16x9
    }
}

impl CutoutAspect {
    pub fn label(self) -> &'static str {
        match self {
            Self::Landscape16x9 => "16:9",
            Self::Vertical9x16 => "9:16",
            Self::Square1x1 => "1:1",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::Landscape16x9 => "16:9",
            Self::Vertical9x16 => "9:16",
            Self::Square1x1 => "1:1",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Landscape16x9 => Self::Vertical9x16,
            Self::Vertical9x16 => Self::Square1x1,
            Self::Square1x1 => Self::Landscape16x9,
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "16:9" | "16x9" | "landscape" | "wide" => Some(Self::Landscape16x9),
            "9:16" | "9x16" | "vertical" | "shorts" | "reels" => Some(Self::Vertical9x16),
            "1:1" | "1x1" | "square" => Some(Self::Square1x1),
            _ => None,
        }
    }

    pub fn dims_for_tier(self, height_tier: u32) -> (u32, u32) {
        let t = height_tier.max(360);
        match self {
            Self::Landscape16x9 => ((t * 16 / 9) / 2 * 2, t / 2 * 2),
            Self::Vertical9x16 => (t / 2 * 2, (t * 16 / 9) / 2 * 2),
            Self::Square1x1 => (t / 2 * 2, t / 2 * 2),
        }
    }
}

/// Creator-focused export preset bundling aspect, resolution, codec, auto-reframe, and alpha mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutExportPreset {
    YouTube1080p,
    YouTube4K,
    Shorts9x16,
    Square1x1,
    AlphaWebmVp9,
    AlphaMatteFill,
}

impl Default for CutoutExportPreset {
    fn default() -> Self {
        Self::YouTube1080p
    }
}

impl CutoutExportPreset {
    pub const ALL: [CutoutExportPreset; 6] = [
        Self::YouTube1080p,
        Self::YouTube4K,
        Self::Shorts9x16,
        Self::Square1x1,
        Self::AlphaWebmVp9,
        Self::AlphaMatteFill,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::YouTube1080p => "YouTube 1080p",
            Self::YouTube4K => "YouTube 4K",
            Self::Shorts9x16 => "Shorts 9:16",
            Self::Square1x1 => "Square 1:1",
            Self::AlphaWebmVp9 => "Alpha WebM",
            Self::AlphaMatteFill => "Matte+Fill",
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::YouTube1080p => "yt1080",
            Self::YouTube4K => "yt4k",
            Self::Shorts9x16 => "shorts",
            Self::Square1x1 => "square",
            Self::AlphaWebmVp9 => "alpha-webm",
            Self::AlphaMatteFill => "matte-fill",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::YouTube1080p => Self::YouTube4K,
            Self::YouTube4K => Self::Shorts9x16,
            Self::Shorts9x16 => Self::Square1x1,
            Self::Square1x1 => Self::AlphaWebmVp9,
            Self::AlphaWebmVp9 => Self::AlphaMatteFill,
            Self::AlphaMatteFill => Self::YouTube1080p,
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "yt1080" | "youtube" | "1080p" => Some(Self::YouTube1080p),
            "yt4k" | "4k" | "2160p" => Some(Self::YouTube4K),
            "shorts" | "reels" | "tiktok" | "9x16" | "9:16" => Some(Self::Shorts9x16),
            "square" | "1x1" | "1:1" => Some(Self::Square1x1),
            "alpha-webm" | "webm" | "alpha" => Some(Self::AlphaWebmVp9),
            "matte-fill" | "mattefill" => Some(Self::AlphaMatteFill),
            _ => None,
        }
    }

    pub fn apply_to(self, cfg: &mut CutoutConfig) {
        cfg.export_preset = self;
        match self {
            Self::YouTube1080p => {
                cfg.aspect = CutoutAspect::Landscape16x9;
                cfg.out_w = 1920;
                cfg.out_h = 1080;
                cfg.codec = CutoutCodec::NvencHevc10;
                cfg.optical.auto_reframe = false;
            }
            Self::YouTube4K => {
                cfg.aspect = CutoutAspect::Landscape16x9;
                cfg.out_w = 3840;
                cfg.out_h = 2160;
                cfg.codec = CutoutCodec::NvencHevc10;
                cfg.optical.auto_reframe = false;
            }
            Self::Shorts9x16 => {
                cfg.aspect = CutoutAspect::Vertical9x16;
                cfg.out_w = 1080;
                cfg.out_h = 1920;
                cfg.codec = CutoutCodec::NvencHevc10;
                cfg.optical.auto_reframe = true;
            }
            Self::Square1x1 => {
                cfg.aspect = CutoutAspect::Square1x1;
                cfg.out_w = 1080;
                cfg.out_h = 1080;
                cfg.codec = CutoutCodec::NvencHevc10;
                cfg.optical.auto_reframe = true;
            }
            Self::AlphaWebmVp9 => {
                cfg.aspect = CutoutAspect::Landscape16x9;
                cfg.out_w = 1920;
                cfg.out_h = 1080;
                cfg.optical.auto_reframe = false;
                if cfg
                    .output_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| !s.eq_ignore_ascii_case("webm"))
                    .unwrap_or(true)
                {
                    cfg.output_path = cfg.output_path.with_extension("webm");
                }
            }
            Self::AlphaMatteFill => {
                cfg.aspect = CutoutAspect::Landscape16x9;
                cfg.out_w = 1280;
                cfg.out_h = 720;
                cfg.optical.auto_reframe = false;
            }
        }
        if self != Self::AlphaWebmVp9
            && cfg
                .output_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.eq_ignore_ascii_case("webm"))
                .unwrap_or(false)
        {
            cfg.output_path = cfg.output_path.with_extension("mp4");
        }
    }
}

/// Built-in procedural studio backgrounds with matching 3-layer depth maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutStarterBg {
    SunlitLoft,
    SoftOffice,
    DarkPodcast,
    GoldenSunset,
    NeonStage,
}

impl CutoutStarterBg {
    pub const ALL: [CutoutStarterBg; 5] = [
        Self::SunlitLoft,
        Self::SoftOffice,
        Self::DarkPodcast,
        Self::GoldenSunset,
        Self::NeonStage,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SunlitLoft => "Loft",
            Self::SoftOffice => "Office",
            Self::DarkPodcast => "Podcast",
            Self::GoldenSunset => "Sunset",
            Self::NeonStage => "Neon",
        }
    }

    pub fn swatch_rgb(self) -> u32 {
        match self {
            Self::SunlitLoft => 0xE2C799,
            Self::SoftOffice => 0x8BA9C4,
            Self::DarkPodcast => 0x262936,
            Self::GoldenSunset => 0xE07A5F,
            Self::NeonStage => 0x7C3AED,
        }
    }

    pub fn cli_tag(self) -> &'static str {
        match self {
            Self::SunlitLoft => "loft",
            Self::SoftOffice => "office",
            Self::DarkPodcast => "podcast",
            Self::GoldenSunset => "sunset",
            Self::NeonStage => "neon",
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "loft" | "sunlit" => Some(Self::SunlitLoft),
            "office" | "soft" => Some(Self::SoftOffice),
            "podcast" | "studio" | "dark" => Some(Self::DarkPodcast),
            "sunset" | "golden" => Some(Self::GoldenSunset),
            "neon" | "stage" => Some(Self::NeonStage),
            _ => None,
        }
    }
}

/// Renders one of the 5 built-in starter studio backgrounds + normalized 3-layer depth map
/// (`0` = close desk/plant/mic occluder, `1` = far wall/sky).
pub fn render_starter_bg(kind: CutoutStarterBg, w: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let px = w * h;
    let mut bg = vec![0u8; px * 4];
    let mut depth = vec![0.92f32; px];
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;

    let render_rows = |bg_chunk: &mut [u8], d_chunk: &mut [f32], y0: usize| {
        let rows = d_chunk.len() / w;
        for ry in 0..rows {
            let y = y0 + ry;
            let ny = y as f32 / hf;
            for x in 0..w {
                let nx = x as f32 / wf;
                let li = ry * w + x;
                let p = li * 4;
                let mut d = 0.90f32;
                let (mut r, mut g, mut b): (f32, f32, f32) = match kind {
                    CutoutStarterBg::SunlitLoft => {
                        let win_x = nx > 0.60 && nx < 0.92 && ny > 0.08 && ny < 0.72;
                        let win_glow = (-( (nx - 0.76).powi(2) * 8.0 + (ny - 0.34).powi(2) * 5.0 )).exp();
                        let brick = ((ny * 26.0).sin().abs() * 0.04 + (nx * 14.0 + (ny * 13.0).floor() * 0.5).sin().abs() * 0.03) * 18.0;
                        let mut cr = 186.0 - ny * 48.0 + 78.0 * win_glow - brick;
                        let mut cg = 158.0 - ny * 42.0 + 68.0 * win_glow - brick * 0.9;
                        let mut cb = 132.0 - ny * 32.0 + 52.0 * win_glow - brick * 0.7;
                        if win_x {
                            let frame = (nx - 0.76).abs() < 0.008 || (ny - 0.40).abs() < 0.012;
                            if !frame {
                                cr = 235.0 + 20.0 * (1.0 - ny);
                                cg = 228.0 + 22.0 * (1.0 - ny);
                                cb = 212.0 + 28.0 * (1.0 - ny);
                            } else {
                                cr = 72.0; cg = 62.0; cb = 54.0;
                            }
                        }
                        if ny > 0.84 {
                            d = 0.14;
                            cr = 108.0 + 28.0 * nx; cg = 74.0 + 18.0 * nx; cb = 48.0 + 10.0 * nx;
                        } else if nx < 0.15 && ny > 0.36 && ny < 0.86 && (nx * 36.0 + ny * 15.0).sin() > 0.1 {
                            d = 0.18;
                            cr = 42.0; cg = 112.0 + 34.0 * (1.0 - ny); cb = 56.0;
                        }
                        (cr, cg, cb)
                    }
                    CutoutStarterBg::SoftOffice => {
                        let bokeh1 = (-((nx - 0.18).powi(2) + (ny - 0.28).powi(2)) * 28.0).exp();
                        let bokeh2 = (-((nx - 0.82).powi(2) + (ny - 0.22).powi(2)) * 22.0).exp();
                        let bokeh3 = (-((nx - 0.70).powi(2) + (ny - 0.48).powi(2)) * 40.0).exp();
                        let mut cr = 92.0 + ny * 38.0 + 145.0 * bokeh1 + 120.0 * bokeh2 + 95.0 * bokeh3;
                        let mut cg = 118.0 + ny * 34.0 + 132.0 * bokeh1 + 138.0 * bokeh2 + 115.0 * bokeh3;
                        let mut cb = 148.0 + ny * 26.0 + 108.0 * bokeh1 + 150.0 * bokeh2 + 130.0 * bokeh3;
                        if ny > 0.85 {
                            d = 0.16;
                            cr = 136.0 + 18.0 * nx; cg = 138.0 + 16.0 * nx; cb = 144.0 + 12.0 * nx;
                        }
                        (cr, cg, cb)
                    }
                    CutoutStarterBg::DarkPodcast => {
                        let slat = if ((nx * 44.0).fract()) < 0.42 { 1.0 } else { 0.55 };
                        let warm_key = (-((nx - 0.22).powi(2) * 7.0 + (ny - 0.42).powi(2) * 5.0)).exp();
                        let cool_rim = (-((nx - 0.84).powi(2) * 8.0 + (ny - 0.30).powi(2) * 6.0)).exp();
                        let mut cr = (44.0 * slat + 18.0) + 168.0 * warm_key + 26.0 * cool_rim;
                        let mut cg = (34.0 * slat + 16.0) + 92.0 * warm_key + 118.0 * cool_rim;
                        let mut cb = (30.0 * slat + 22.0) + 32.0 * warm_key + 185.0 * cool_rim;
                        if ny > 0.83 {
                            d = 0.14;
                            cr = 32.0 + 16.0 * warm_key; cg = 28.0 + 10.0 * warm_key; cb = 34.0 + 16.0 * cool_rim;
                        }
                        (cr, cg, cb)
                    }
                    CutoutStarterBg::GoldenSunset => {
                        let sun_d = ((nx - 0.72).powi(2) + (ny - 0.28).powi(2)).sqrt();
                        let sun = (-sun_d * sun_d * 20.0).exp();
                        let ridge = 0.62 + 0.07 * (nx * 6.8).sin() + 0.03 * (nx * 17.5).cos();
                        let (mut cr, mut cg, mut cb) = if ny < ridge {
                            (
                                88.0 + 165.0 * sun + ny * 112.0,
                                62.0 + 132.0 * sun + ny * 54.0,
                                122.0 + 78.0 * sun - ny * 26.0,
                            )
                        } else {
                            (44.0 + 28.0 * sun, 34.0 + 18.0 * sun, 54.0 + 14.0 * (1.0 - ny))
                        };
                        if ny > 0.86 {
                            d = 0.15;
                            cr = 58.0 + 26.0 * nx; cg = 42.0 + 16.0 * nx; cb = 34.0 + 10.0 * nx;
                        }
                        (cr, cg, cb)
                    }
                    CutoutStarterBg::NeonStage => {
                        let left_glow = (-((nx - 0.16).powi(2) * 9.0 + (ny - 0.36).powi(2) * 5.0)).exp();
                        let right_glow = (-((nx - 0.84).powi(2) * 9.0 + (ny - 0.36).powi(2) * 5.0)).exp();
                        let bar = if ((nx - 0.22).abs() < 0.008 || (nx - 0.78).abs() < 0.008) && ny > 0.10 && ny < 0.78 { 1.0 } else { 0.0 };
                        let mut cr = 18.0 + 195.0 * left_glow + 38.0 * right_glow + 220.0 * bar * (if nx < 0.5 { 1.0 } else { 0.3 });
                        let mut cg = 16.0 + 42.0 * left_glow + 192.0 * right_glow + 210.0 * bar * (if nx >= 0.5 { 1.0 } else { 0.2 });
                        let mut cb = 36.0 + 188.0 * left_glow + 225.0 * right_glow + 245.0 * bar;
                        if ny > 0.85 {
                            d = 0.15;
                            cr = 26.0 + 38.0 * left_glow; cg = 22.0 + 36.0 * right_glow; cb = 42.0 + 44.0 * (left_glow + right_glow);
                        }
                        (cr, cg, cb)
                    }
                };
                // Subtle clamp
                r = r.clamp(0.0, 255.0);
                g = g.clamp(0.0, 255.0);
                b = b.clamp(0.0, 255.0);
                bg_chunk[p] = r as u8;
                bg_chunk[p + 1] = g as u8;
                bg_chunk[p + 2] = b as u8;
                bg_chunk[p + 3] = 255;
                d_chunk[li] = d;
            }
        }
    };

    if h >= 128 {
        let rows_per = h.div_ceil(hc_worker_threads());
        std::thread::scope(|s| {
            let mut b_rest = bg.as_mut_slice();
            let mut d_rest = depth.as_mut_slice();
            let mut y0 = 0usize;
            while !d_rest.is_empty() {
                let take_d = (rows_per * w).min(d_rest.len());
                let (dc, d_next) = d_rest.split_at_mut(take_d);
                let (bc, b_next) = b_rest.split_at_mut(take_d * 4);
                let cur_y = y0;
                s.spawn(move || render_rows(bc, dc, cur_y));
                y0 += take_d / w;
                d_rest = d_next;
                b_rest = b_next;
            }
        });
    } else {
        render_rows(&mut bg, &mut depth, 0);
    }
    (bg, depth)
}

/// Interactive touch-up brush mask (`192x108` lazy grid):
/// `0` = untouched, `+1` = pull into Layer 2 occluder, `-1` = push behind subject,
/// `+2` = force subject matte FG, `-2` = exclude stubborn clutter from matte.
#[derive(Clone, Debug, Default)]
pub struct CutoutManualMask {
    pub cells: Vec<i8>,
}

impl CutoutManualMask {
    pub const W: usize = 192;
    pub const H: usize = 108;

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty() || self.cells.iter().all(|&v| v == 0)
    }

    pub fn clear(&mut self) {
        self.cells.clear();
    }

    pub fn paint_circle(&mut self, nx: f32, ny: f32, radius_norm: f32, value: i8) {
        if self.cells.is_empty() {
            self.cells.resize(Self::W * Self::H, 0);
        }
        let cx = nx.clamp(0.0, 1.0) * (Self::W as f32);
        let cy = ny.clamp(0.0, 1.0) * (Self::H as f32);
        let rx = (radius_norm.clamp(0.01, 0.20) * Self::W as f32).max(1.5);
        let ry = (radius_norm.clamp(0.01, 0.20) * Self::H as f32 * (16.0 / 9.0)).max(1.5);
        let x0 = (cx - rx).floor().max(0.0) as usize;
        let x1 = (cx + rx).ceil().min((Self::W - 1) as f32) as usize;
        let y0 = (cy - ry).floor().max(0.0) as usize;
        let y1 = (cy + ry).ceil().min((Self::H - 1) as f32) as usize;
        for y in y0..=y1 {
            let dy = (y as f32 - cy) / ry;
            for x in x0..=x1 {
                let dx = (x as f32 - cx) / rx;
                if dx * dx + dy * dy <= 1.0 {
                    self.cells[y * Self::W + x] = value;
                }
            }
        }
    }

    #[inline]
    pub fn sample_at(&self, nx: f32, ny: f32) -> i8 {
        if self.cells.is_empty() {
            return 0;
        }
        let x = ((nx.clamp(0.0, 0.9999) * Self::W as f32) as usize).min(Self::W - 1);
        let y = ((ny.clamp(0.0, 0.9999) * Self::H as f32) as usize).min(Self::H - 1);
        self.cells[y * Self::W + x]
    }
}

/// Physical optical realism parameters uniting subject and background in linear light.
#[derive(Clone, Copy, Debug)]
pub struct CutoutOpticalSettings {
    pub light_wrap: f32,
    pub wrap_wide_strength: f32,
    pub harmonize_strength: f32,
    pub exposure_match: f32,
    pub rim_relight: f32,
    pub bg_bokeh: f32,
    pub contact_shadow: f32,
    pub depth_plane: f32,
    pub parallax_strength: f32,
    pub film_grain: f32,
    pub vignette: f32,
    pub edge_sharpen: f32,
    pub decontam_strength: f32,
    pub wall_spill_suppress: f32,
    pub edge_choke: f32,
    pub edge_feather: f32,
    pub subject_offset_x: f32,
    pub subject_offset_y: f32,
    pub subject_scale: f32,
    pub auto_reframe: bool,
    pub key_dir_override: Option<[f32; 2]>,
}

impl Default for CutoutOpticalSettings {
    fn default() -> Self {
        Self {
            light_wrap: 0.45,
            wrap_wide_strength: 0.38,
            harmonize_strength: 0.50,
            exposure_match: 0.45,
            rim_relight: 0.40,
            bg_bokeh: 0.35,
            contact_shadow: 0.35,
            depth_plane: 0.32,
            parallax_strength: 0.25,
            film_grain: 0.18,
            vignette: 0.16,
            edge_sharpen: 0.30,
            decontam_strength: 0.85,
            wall_spill_suppress: 0.55,
            edge_choke: 0.0,
            edge_feather: 0.15,
            subject_offset_x: 0.0,
            subject_offset_y: 0.0,
            subject_scale: 1.0,
            auto_reframe: false,
            key_dir_override: None,
        }
    }
}

impl CutoutOpticalSettings {
    pub fn clamped(self) -> Self {
        let d = Self::default();
        let fc = |v: f32, def: f32, lo: f32, hi: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { def }
        };
        let key_dir_override = self.key_dir_override.and_then(|[kx, ky]| {
            if !kx.is_finite() || !ky.is_finite() {
                return None;
            }
            let len = (kx * kx + ky * ky).sqrt();
            if len > 1e-4 { Some([kx / len, ky / len]) } else { None }
        });
        Self {
            light_wrap: fc(self.light_wrap, d.light_wrap, 0.0, 1.0),
            wrap_wide_strength: fc(self.wrap_wide_strength, d.wrap_wide_strength, 0.0, 1.0),
            harmonize_strength: fc(self.harmonize_strength, d.harmonize_strength, 0.0, 1.0),
            exposure_match: fc(self.exposure_match, d.exposure_match, 0.0, 1.0),
            rim_relight: fc(self.rim_relight, d.rim_relight, 0.0, 1.0),
            bg_bokeh: fc(self.bg_bokeh, d.bg_bokeh, 0.0, 1.0),
            contact_shadow: fc(self.contact_shadow, d.contact_shadow, 0.0, 1.0),
            depth_plane: fc(self.depth_plane, d.depth_plane, 0.0, 1.0),
            parallax_strength: fc(self.parallax_strength, d.parallax_strength, 0.0, 1.0),
            film_grain: fc(self.film_grain, d.film_grain, 0.0, 1.0),
            vignette: fc(self.vignette, d.vignette, 0.0, 1.0),
            edge_sharpen: fc(self.edge_sharpen, d.edge_sharpen, 0.0, 1.0),
            decontam_strength: fc(self.decontam_strength, d.decontam_strength, 0.0, 1.0),
            wall_spill_suppress: fc(self.wall_spill_suppress, d.wall_spill_suppress, 0.0, 1.0),
            edge_choke: fc(self.edge_choke, d.edge_choke, -1.0, 1.0),
            edge_feather: fc(self.edge_feather, d.edge_feather, 0.0, 1.0),
            subject_offset_x: fc(self.subject_offset_x, d.subject_offset_x, -0.6, 0.6),
            subject_offset_y: fc(self.subject_offset_y, d.subject_offset_y, -0.6, 0.6),
            subject_scale: fc(self.subject_scale, d.subject_scale, 0.45, 1.80),
            auto_reframe: self.auto_reframe,
            key_dir_override,
        }
    }
}

/// One-click optical realism presets tuned for common non-bluescreen shooting scenes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutPreset {
    NaturalStudio,
    BrightWindow,
    NeonVideo,
    CinemaRim,
    Desk3Layer,
}

impl CutoutPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::NaturalStudio => "Natural",
            Self::BrightWindow => "Window",
            Self::NeonVideo => "Neon",
            Self::CinemaRim => "Cinema",
            Self::Desk3Layer => "3L-Desk",
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "natural" | "studio" => Some(Self::NaturalStudio),
            "window" | "bright" => Some(Self::BrightWindow),
            "neon" | "video" => Some(Self::NeonVideo),
            "cinema" | "rim" => Some(Self::CinemaRim),
            "desk" | "desk3" | "3l-desk" => Some(Self::Desk3Layer),
            _ => None,
        }
    }

    pub fn apply_to(self, cfg: &mut CutoutConfig) {
        let o = &mut cfg.optical;
        match self {
            Self::NaturalStudio => {
                o.light_wrap = 0.35;
                o.harmonize_strength = 0.45;
                o.rim_relight = 0.30;
                o.bg_bokeh = 0.30;
                o.contact_shadow = 0.32;
                o.depth_plane = 0.25;
                o.film_grain = 0.14;
                o.vignette = 0.12;
                o.decontam_strength = 0.85;
            }
            Self::BrightWindow => {
                o.light_wrap = 0.72;
                o.harmonize_strength = 0.58;
                o.rim_relight = 0.65;
                o.bg_bokeh = 0.45;
                o.contact_shadow = 0.22;
                o.depth_plane = 0.28;
                o.film_grain = 0.12;
                o.vignette = 0.10;
                o.decontam_strength = 0.92;
            }
            Self::NeonVideo => {
                cfg.bg_kind = CutoutBgKind::Video2Layer;
                o.light_wrap = 0.62;
                o.harmonize_strength = 0.68;
                o.rim_relight = 0.78;
                o.bg_bokeh = 0.40;
                o.contact_shadow = 0.42;
                o.film_grain = 0.26;
                o.vignette = 0.24;
                o.decontam_strength = 0.90;
            }
            Self::CinemaRim => {
                o.light_wrap = 0.48;
                o.harmonize_strength = 0.62;
                o.rim_relight = 0.82;
                o.bg_bokeh = 0.60;
                o.contact_shadow = 0.48;
                o.depth_plane = 0.30;
                o.film_grain = 0.32;
                o.vignette = 0.30;
                o.decontam_strength = 0.88;
            }
            Self::Desk3Layer => {
                cfg.bg_kind = CutoutBgKind::Picture3Layer;
                o.light_wrap = 0.42;
                o.harmonize_strength = 0.50;
                o.rim_relight = 0.38;
                o.bg_bokeh = 0.36;
                o.contact_shadow = 0.40;
                o.depth_plane = 0.40;
                o.parallax_strength = 0.38;
                o.film_grain = 0.16;
                o.vignette = 0.14;
                o.decontam_strength = 0.88;
            }
        }
    }
}

/// Resolves a writable default output MP4 path (`%USERPROFILE%\Videos\hyper_cutout_out.mp4`
/// if present, then `%USERPROFILE%\hyper_cutout_out.mp4`, else `hyper_cutout_out.mp4`).
pub fn default_output_path() -> PathBuf {
    if let Some(home) = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
    {
        let vids = home.join("Videos");
        if vids.is_dir() {
            return vids.join("hyper_cutout_out.mp4");
        }
        if home.is_dir() {
            return home.join("hyper_cutout_out.mp4");
        }
    }
    PathBuf::from("hyper_cutout_out.mp4")
}

/// Full compositing and encoding job configuration.
#[derive(Clone, Debug)]
pub struct CutoutConfig {
    pub subject_path: Option<PathBuf>,
    pub bg_path: Option<PathBuf>,
    pub starter_bg: Option<CutoutStarterBg>,
    pub clean_plate_path: Option<PathBuf>,
    pub clean_plate_from_frame0: bool,
    pub output_path: PathBuf,
    pub bg_kind: CutoutBgKind,
    pub matte_mode: CutoutMatteMode,
    pub codec: CutoutCodec,
    pub aspect: CutoutAspect,
    pub export_preset: CutoutExportPreset,
    pub out_w: u32,
    pub out_h: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub cq: u8,
    pub trim_in_s: f64,
    pub trim_out_s: Option<f64>,
    pub max_frames: Option<u32>,
    pub optical: CutoutOpticalSettings,
    pub preserve_audio: bool,
    pub master_voice_lufs: bool,
    pub mix_bg_audio_db: Option<f32>,
    pub manual_mask: CutoutManualMask,
}

impl Default for CutoutConfig {
    fn default() -> Self {
        Self {
            subject_path: None,
            bg_path: None,
            starter_bg: None,
            clean_plate_path: None,
            clean_plate_from_frame0: false,
            output_path: default_output_path(),
            bg_kind: CutoutBgKind::Picture3Layer,
            matte_mode: CutoutMatteMode::AutoBest,
            codec: CutoutCodec::NvencHevc10,
            aspect: CutoutAspect::Landscape16x9,
            export_preset: CutoutExportPreset::YouTube1080p,
            out_w: 1920,
            out_h: 1080,
            fps_num: 30,
            fps_den: 1,
            cq: 19,
            trim_in_s: 0.0,
            trim_out_s: None,
            max_frames: None,
            optical: CutoutOpticalSettings::default(),
            preserve_audio: true,
            master_voice_lufs: true,
            mix_bg_audio_db: None,
            manual_mask: CutoutManualMask::default(),
        }
    }
}

/// Returns `%LOCALAPPDATA%\Programs\HyperCutout\settings.hcut` for persistent user preferences.
pub fn user_settings_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .map(|p| p.join("Programs").join("HyperCutout").join("settings.hcut"))
}

impl CutoutConfig {
    /// Serializes project/settings to a pure-Rust human-readable `.hcut` text file.
    pub fn save_hcut(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let o = self.optical.clamped();
        let mut s = String::from("# HyperCutout Project v1.6\n");
        if let Some(p) = self.subject_path.as_ref() {
            s.push_str(&format!("subject={}\n", p.display()));
        }
        if let Some(p) = self.bg_path.as_ref() {
            s.push_str(&format!("bg={}\n", p.display()));
        }
        if let Some(sb) = self.starter_bg {
            s.push_str(&format!("starter_bg={}\n", sb.cli_tag()));
        }
        if let Some(p) = self.clean_plate_path.as_ref() {
            s.push_str(&format!("clean_plate={}\n", p.display()));
        }
        s.push_str(&format!("clean_plate_f0={}\n", self.clean_plate_from_frame0));
        s.push_str(&format!("out={}\n", self.output_path.display()));
        s.push_str(&format!("bg_kind={}\n", self.bg_kind.cli_tag()));
        s.push_str(&format!("matte={}\n", self.matte_mode.cli_tag()));
        s.push_str(&format!("codec={}\n", self.codec.cli_tag()));
        s.push_str(&format!("aspect={}\n", self.aspect.cli_tag()));
        s.push_str(&format!("export_preset={}\n", self.export_preset.cli_tag()));
        s.push_str(&format!("width={}\nheight={}\ncq={}\n", self.out_w, self.out_h, self.cq));
        s.push_str(&format!("fps_num={}\nfps_den={}\n", self.fps_num.max(1), self.fps_den.max(1)));
        s.push_str(&format!("trim_in={:.3}\n", self.trim_in_s));
        if let Some(to) = self.trim_out_s {
            s.push_str(&format!("trim_out={:.3}\n", to));
        }
        s.push_str(&format!("preserve_audio={}\n", self.preserve_audio));
        s.push_str(&format!("voice_master={}\n", self.master_voice_lufs));
        if let Some(db) = self.mix_bg_audio_db {
            s.push_str(&format!("bg_audio_db={:.1}\n", db));
        }
        s.push_str(&format!(
            "light_wrap={:.3}\nwrap_wide={:.3}\nharmonize={:.3}\nexposure={:.3}\nrim_relight={:.3}\n\
             bg_bokeh={:.3}\ncontact_shadow={:.3}\ndepth_plane={:.3}\nparallax={:.3}\nfilm_grain={:.3}\n\
             vignette={:.3}\nedge_sharpen={:.3}\ndecontam={:.3}\nwall_spill={:.3}\n\
             edge_choke={:.3}\nedge_feather={:.3}\nsub_ox={:.4}\nsub_oy={:.4}\nsub_scale={:.4}\n\
             auto_reframe={}\n",
            o.light_wrap, o.wrap_wide_strength, o.harmonize_strength, o.exposure_match,
            o.rim_relight, o.bg_bokeh, o.contact_shadow, o.depth_plane, o.parallax_strength, o.film_grain,
            o.vignette, o.edge_sharpen, o.decontam_strength, o.wall_spill_suppress,
            o.edge_choke, o.edge_feather, o.subject_offset_x, o.subject_offset_y,
            o.subject_scale, o.auto_reframe
        ));
        if let Some([kx, ky]) = o.key_dir_override {
            s.push_str(&format!("key_dir={:.4},{:.4}\n", kx, ky));
        }
        if !self.manual_mask.is_empty() {
            // Compact RLE encoding: `val:run,val:run,...`
            let mut rle = String::new();
            let cells = &self.manual_mask.cells;
            let mut i = 0usize;
            while i < cells.len() {
                let v = cells[i];
                let mut j = i + 1;
                while j < cells.len() && cells[j] == v {
                    j += 1;
                }
                if !rle.is_empty() {
                    rle.push(',');
                }
                rle.push_str(&format!("{}:{}", v, j - i));
                i = j;
            }
            s.push_str(&format!("manual_mask_rle={rle}\n"));
        }
        std::fs::write(path, s.as_bytes()).map_err(|e| format!("save_hcut failed: {e}"))
    }

    /// Loads a `.hcut` project/settings file into `CutoutConfig`.
    pub fn load_hcut(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("load_hcut failed: {e}"))?;
        let mut cfg = Self::default();
        let mut saw_bg_path = false;
        let mut saw_starter_bg = false;
        for raw in text.lines() {
            let line = raw.trim_end_matches(['\r', '\n']);
            if line.trim_start().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            let Some((k_raw, v_raw)) = line.split_once('=') else { continue; };
            let k = k_raw.trim();
            let v = v_raw.trim();
            match k {
                "subject" if !v_raw.is_empty() => cfg.subject_path = Some(PathBuf::from(v_raw)),
                "bg" if !v_raw.is_empty() => { cfg.bg_path = Some(PathBuf::from(v_raw)); saw_bg_path = true; }
                "starter_bg" => {
                    if let Some(sb) = CutoutStarterBg::from_cli(v) {
                        cfg.starter_bg = Some(sb);
                        saw_starter_bg = true;
                    }
                }
                "clean_plate" if !v_raw.is_empty() => cfg.clean_plate_path = Some(PathBuf::from(v_raw)),
                "clean_plate_f0" => cfg.clean_plate_from_frame0 = v == "true" || v == "1",
                "out" if !v_raw.is_empty() => cfg.output_path = PathBuf::from(v_raw),
                "bg_kind" => cfg.bg_kind = match v {
                    "pic2" => CutoutBgKind::Picture2Layer,
                    "vid2" => CutoutBgKind::Video2Layer,
                    _ => CutoutBgKind::Picture3Layer,
                },
                "matte" => cfg.matte_mode = match v {
                    "rvm" => CutoutMatteMode::RvmDirectMl,
                    "cleanplate" => CutoutMatteMode::CleanPlateS3,
                    "gpu" => CutoutMatteMode::PureGpuAdaptive,
                    _ => CutoutMatteMode::AutoBest,
                },
                "codec" => cfg.codec = match v {
                    "av1" => CutoutCodec::NvencAv1_10,
                    "hevc8" => CutoutCodec::NvencHevc8,
                    "ffhevc" => CutoutCodec::FfmpegHevc,
                    "h264" => CutoutCodec::FfmpegH264,
                    "mf-h264" | "mf" => CutoutCodec::MediaFoundationH264,
                    _ => CutoutCodec::NvencHevc10,
                },
                "aspect" => if let Some(a) = CutoutAspect::from_cli(v) { cfg.aspect = a; },
                "export_preset" => if let Some(ep) = CutoutExportPreset::from_cli(v) { cfg.export_preset = ep; },
                "width" => if let Ok(n) = v.parse::<u32>() { cfg.out_w = (n.clamp(128, 7680) / 2) * 2; },
                "height" => if let Ok(n) = v.parse::<u32>() { cfg.out_h = (n.clamp(128, 7680) / 2) * 2; },
                "cq" => if let Ok(n) = v.parse::<u8>() { cfg.cq = n.clamp(10, 42); },
                "fps_num" => if let Ok(n) = v.parse::<u32>() { cfg.fps_num = n.clamp(1, 240_000); },
                "fps_den" => if let Ok(n) = v.parse::<u32>() { cfg.fps_den = n.clamp(1, 100_000); },
                "trim_in" => if let Ok(f) = v.parse::<f64>() { if f.is_finite() { cfg.trim_in_s = f.clamp(0.0, 86_400.0); } },
                "trim_out" => if let Ok(f) = v.parse::<f64>() { if f.is_finite() && f > 0.0 { cfg.trim_out_s = Some(f.clamp(0.1, 86_400.0)); } },
                "preserve_audio" => cfg.preserve_audio = v == "true" || v == "1",
                "voice_master" => cfg.master_voice_lufs = v == "true" || v == "1",
                "bg_audio_db" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.mix_bg_audio_db = Some(f.clamp(-40.0, 0.0)); } },
                "light_wrap" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.light_wrap = f; } },
                "wrap_wide" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.wrap_wide_strength = f; } },
                "harmonize" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.harmonize_strength = f; } },
                "exposure" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.exposure_match = f; } },
                "rim_relight" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.rim_relight = f; } },
                "bg_bokeh" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.bg_bokeh = f; } },
                "contact_shadow" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.contact_shadow = f; } },
                "depth_plane" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.depth_plane = f; } },
                "parallax" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.parallax_strength = f; } },
                "film_grain" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.film_grain = f; } },
                "vignette" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.vignette = f; } },
                "edge_sharpen" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.edge_sharpen = f; } },
                "decontam" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.decontam_strength = f; } },
                "wall_spill" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.wall_spill_suppress = f; } },
                "edge_choke" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.edge_choke = f; } },
                "edge_feather" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.edge_feather = f; } },
                "sub_ox" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.subject_offset_x = f; } },
                "sub_oy" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.subject_offset_y = f; } },
                "sub_scale" => if let Ok(f) = v.parse::<f32>() { if f.is_finite() { cfg.optical.subject_scale = f; } },
                "auto_reframe" => cfg.optical.auto_reframe = v == "true" || v == "1",
                "key_dir" => {
                    if let Some((x_s, y_s)) = v.split_once(',') {
                        if let (Ok(kx), Ok(ky)) = (x_s.trim().parse::<f32>(), y_s.trim().parse::<f32>()) {
                            if kx.is_finite() && ky.is_finite() {
                                cfg.optical.key_dir_override = Some([kx, ky]);
                            }
                        }
                    }
                }
                "manual_mask_rle" if !v.is_empty() => {
                    let total = CutoutManualMask::W * CutoutManualMask::H;
                    let mut cells = Vec::with_capacity(total);
                    for tok in v.split(',') {
                        let Some((val_s, run_s)) = tok.split_once(':') else { break; };
                        let (Ok(val), Ok(run)) = (val_s.parse::<i8>(), run_s.parse::<usize>()) else { break; };
                        if !matches!(val, -2..=2) { break; }
                        let take = run.min(total.saturating_sub(cells.len()));
                        cells.resize(cells.len() + take, val);
                        if cells.len() >= total { break; }
                    }
                    if cells.len() == total {
                        cfg.manual_mask.cells = cells;
                    }
                }
                _ => {}
            }
        }
        if saw_starter_bg && saw_bg_path {
            cfg.starter_bg = None;
        }
        cfg.optical = cfg.optical.clamped();
        Ok(cfg)
    }
}

/// Bounded Undo/Redo history stack for `CutoutConfig`.
#[derive(Clone, Debug)]
pub struct CutoutHistory {
    undo_stack: Vec<CutoutConfig>,
    redo_stack: Vec<CutoutConfig>,
    cap: usize,
}

impl Default for CutoutHistory {
    fn default() -> Self {
        Self { undo_stack: Vec::new(), redo_stack: Vec::new(), cap: 40 }
    }
}

impl CutoutHistory {
    pub fn push_snapshot(&mut self, cfg: &CutoutConfig) {
        if self.undo_stack.len() >= self.cap {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(cfg.clone());
        self.redo_stack.clear();
    }

    pub fn undo(&mut self, current: &CutoutConfig) -> Option<CutoutConfig> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(current.clone());
        Some(prev)
    }

    pub fn redo(&mut self, current: &CutoutConfig) -> Option<CutoutConfig> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(current.clone());
        Some(next)
    }

    pub fn can_undo(&self) -> bool { !self.undo_stack.is_empty() }
    pub fn can_redo(&self) -> bool { !self.redo_stack.is_empty() }
}

impl CutoutConfig {
    pub fn fps_f64(&self) -> f64 {
        (self.fps_num.max(1) as f64) / (self.fps_den.max(1) as f64)
    }

    pub fn aligned_dims(&self) -> (u32, u32) {
        let w = (self.out_w.max(128) / 2) * 2;
        let h = (self.out_h.max(128) / 2) * 2;
        (w, h)
    }
}

/// 8-sector linear-light irradiance probe extracted from Layer 0 background.
#[derive(Clone, Copy, Debug)]
pub struct BgLightProbe8 {
    /// N, NE, E, SE, S, SW, W, NW average linear RGB irradiance.
    pub sectors_lin: [[f32; 3]; 8],
    pub ambient_lin: [f32; 3],
    pub black_floor_lin: [f32; 3],
    pub white_point_lin: [f32; 3],
    pub key_dir: [f32; 2],
    pub oklab_mean: [f32; 3],
    pub oklab_std: [f32; 3],
    pub bg_sharpness_lap: f32,
}

impl Default for BgLightProbe8 {
    fn default() -> Self {
        Self {
            sectors_lin: [[0.18; 3]; 8],
            ambient_lin: [0.18, 0.18, 0.20],
            black_floor_lin: [0.01, 0.01, 0.015],
            white_point_lin: [0.85, 0.85, 0.88],
            key_dir: [0.55, -0.83],
            oklab_mean: [0.48, 0.0, 0.0],
            oklab_std: [0.18, 0.04, 0.04],
            bg_sharpness_lap: 0.05,
        }
    }
}

/// Pre-baked static picture layers (computed ONCE at image load, zero per-frame decode).
#[derive(Clone, Debug)]
pub struct PictureLayerCache {
    pub width: usize,
    pub height: usize,
    pub is_three_layer: bool,
    pub layer0_far_rgba: Vec<u8>,
    pub layer0_wrap_tight_rgba: Vec<u8>,
    pub layer0_wrap_wide_rgba: Vec<u8>,
    pub layer2_fg_rgba: Vec<u8>,
    pub light_probe: BgLightProbe8,
    pub l2_coverage_pct: f32,
}

/// Alpha-driven CTU QP-delta planning telemetry.
#[derive(Clone, Debug, Default)]
pub struct CutoutQpStats {
    pub width: u32,
    pub height: u32,
    pub block_size: u32,
    pub blocks_w: usize,
    pub blocks_h: usize,
    pub total_blocks: usize,
    pub face_blocks: usize,
    pub edge_blocks: usize,
    pub body_blocks: usize,
    pub bg_blocks: usize,
    pub mean_qp: f32,
    pub est_bitrate_gain_pct: f32,
}

// ============================================================================
// Exact IEC 61966-2-1 sRGB <-> Linear & Björn Ottosson Oklab Color Transforms
// ============================================================================

#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn linear_rgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);

    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    [
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    ]
}

#[inline]
pub fn oklab_to_linear_rgb(lab: [f32; 3]) -> [f32; 3] {
    let l_ = lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2];
    let m_ = lab[0] - 0.105_561_346 * lab[1] - 0.063_854_17 * lab[2];
    let s_ = lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        (4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s).clamp(0.0, 1.0),
        (-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s).clamp(0.0, 1.0),
        (-0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s).clamp(0.0, 1.0),
    ]
}

#[inline]
pub fn luma_linear(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

// ============================================================================
// Fast Strided 8-Sector Background Irradiance & Oklab Statistics Probe
// ============================================================================

/// Extracts directional irradiance, 5th/95th percentile shadow/highlight floor, Oklab mean/std,
/// dominant key-light direction, and Laplacian sharpness energy from a background RGBA frame.
pub fn analyze_bg_light_probe(bg_rgba: &[u8], w: usize, h: usize) -> BgLightProbe8 {
    if w < 8 || h < 8 || bg_rgba.len() < w * h * 4 {
        return BgLightProbe8::default();
    }

    let step_x = (w / 48).max(1);
    let step_y = (h / 32).max(1);
    let mut sector_sum = [[0.0f64; 3]; 8];
    let mut sector_wt_sum = [0.0f64; 8];
    let mut amb_sum = [0.0f64; 3];
    let mut ok_sum = [0.0f64; 3];
    let mut ok_sq = [0.0f64; 3];
    let mut total = 0u64;
    let mut lap_sum = 0.0f64;
    let mut lap_cnt = 0u64;

    let mut samples: Vec<(f32, [f32; 3])> = Vec::with_capacity(2048);
    let inv255 = 1.0f32 / 255.0;

    let mut y = 1usize;
    while y + 1 < h {
        let ny = (y as f32 / (h as f32)) - 0.5;
        let mut x = 1usize;
        while x + 1 < w {
            let nx = (x as f32 / (w as f32)) - 0.5;
            let idx = (y * w + x) * 4;
            let lin = [
                srgb_to_linear(bg_rgba[idx] as f32 * inv255),
                srgb_to_linear(bg_rgba[idx + 1] as f32 * inv255),
                srgb_to_linear(bg_rgba[idx + 2] as f32 * inv255),
            ];
            let lum = luma_linear(lin);
            samples.push((lum, lin));

            // 8 angular sectors around center (0=N, 1=NE, 2=E, ..., 7=NW)
            let ang = nx.atan2(-ny); // 0 at N (+up), clockwise
            let norm_a = (ang + std::f32::consts::TAU).rem_euclid(std::f32::consts::TAU);
            let sec = (((norm_a / std::f32::consts::TAU) * 8.0 + 0.5) as usize) & 7;
            // Weight perimeter pixels more strongly for rim/wrap direction.
            let radial = (nx * nx + ny * ny).sqrt() * 2.0;
            let wt = (0.35 + radial).clamp(0.35, 1.5) as f64;
            sector_sum[sec][0] += lin[0] as f64 * wt;
            sector_sum[sec][1] += lin[1] as f64 * wt;
            sector_sum[sec][2] += lin[2] as f64 * wt;
            sector_wt_sum[sec] += wt;

            amb_sum[0] += lin[0] as f64;
            amb_sum[1] += lin[1] as f64;
            amb_sum[2] += lin[2] as f64;

            let lab = linear_rgb_to_oklab(lin);
            ok_sum[0] += lab[0] as f64;
            ok_sum[1] += lab[1] as f64;
            ok_sum[2] += lab[2] as f64;
            ok_sq[0] += (lab[0] as f64) * (lab[0] as f64);
            ok_sq[1] += (lab[1] as f64) * (lab[1] as f64);
            ok_sq[2] += (lab[2] as f64) * (lab[2] as f64);
            total += 1;

            // Fast 4-neighbor Laplacian on luma for MTF sharpness estimate
            let l_c = (bg_rgba[idx] as f32 * 0.2126
                + bg_rgba[idx + 1] as f32 * 0.7152
                + bg_rgba[idx + 2] as f32 * 0.0722)
                * inv255;
            let il = (y * w + (x - 1)) * 4;
            let ir = (y * w + (x + 1)) * 4;
            let iu = ((y - 1) * w + x) * 4;
            let id = ((y + 1) * w + x) * 4;
            let l_nb = 0.25
                * (((bg_rgba[il] as f32 + bg_rgba[ir] as f32 + bg_rgba[iu] as f32 + bg_rgba[id] as f32) * 0.2126)
                    + ((bg_rgba[il + 1] as f32 + bg_rgba[ir + 1] as f32 + bg_rgba[iu + 1] as f32 + bg_rgba[id + 1] as f32) * 0.7152)
                    + ((bg_rgba[il + 2] as f32 + bg_rgba[ir + 2] as f32 + bg_rgba[iu + 2] as f32 + bg_rgba[id + 2] as f32) * 0.0722))
                * inv255;
            lap_sum += (l_c - l_nb).abs() as f64;
            lap_cnt += 1;

            x += step_x;
        }
        y += step_y;
    }

    if total == 0 {
        return BgLightProbe8::default();
    }
    let inv_t = 1.0 / (total as f64);
    let ambient_lin = [
        (amb_sum[0] * inv_t) as f32,
        (amb_sum[1] * inv_t) as f32,
        (amb_sum[2] * inv_t) as f32,
    ];
    let oklab_mean = [
        (ok_sum[0] * inv_t) as f32,
        (ok_sum[1] * inv_t) as f32,
        (ok_sum[2] * inv_t) as f32,
    ];
    let oklab_std = [
        ((ok_sq[0] * inv_t - (oklab_mean[0] as f64).powi(2)).max(1e-5).sqrt()) as f32,
        ((ok_sq[1] * inv_t - (oklab_mean[1] as f64).powi(2)).max(1e-5).sqrt()) as f32,
        ((ok_sq[2] * inv_t - (oklab_mean[2] as f64).powi(2)).max(1e-5).sqrt()) as f32,
    ];

    let mut sectors_lin = [[0.0f32; 3]; 8];
    let mut kx = 0.0f32;
    let mut ky = 0.0f32;
    const DIRS: [[f32; 2]; 8] = [
        [0.0, -1.0],
        [0.707, -0.707],
        [1.0, 0.0],
        [0.707, 0.707],
        [0.0, 1.0],
        [-0.707, 0.707],
        [-1.0, 0.0],
        [-0.707, -0.707],
    ];
    for s in 0..8 {
        if sector_wt_sum[s] > 1e-6 {
            let inv = 1.0 / sector_wt_sum[s];
            sectors_lin[s] = [
                (sector_sum[s][0] * inv).clamp(0.0, 1.0) as f32,
                (sector_sum[s][1] * inv).clamp(0.0, 1.0) as f32,
                (sector_sum[s][2] * inv).clamp(0.0, 1.0) as f32,
            ];
        } else {
            sectors_lin[s] = ambient_lin;
        }
        let sl = luma_linear(sectors_lin[s]);
        kx += DIRS[s][0] * sl;
        ky += DIRS[s][1] * sl;
    }
    let klen = (kx * kx + ky * ky).sqrt();
    let key_dir = if klen > 1e-4 {
        [kx / klen, ky / klen]
    } else {
        [0.45, -0.89]
    };

    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = samples.len();
    let p05 = samples[(n * 5 / 100).min(n - 1)].1;
    let p95 = samples[(n * 95 / 100).min(n - 1)].1;

    BgLightProbe8 {
        sectors_lin,
        ambient_lin,
        black_floor_lin: p05,
        white_point_lin: p95,
        key_dir,
        oklab_mean,
        oklab_std,
        bg_sharpness_lap: if lap_cnt > 0 { (lap_sum / (lap_cnt as f64)) as f32 } else { 0.04 },
    }
}

// ============================================================================
// Separable Box/Tent Blur & Fast Push-Pull Hole Inpainting for 3-Layer Split
// ============================================================================

/// Zero-allocation reusable-buffer, multi-threaded 2-pass separable box blur on RGBA8 buffers.
pub fn separable_box_blur_rgba_into(
    src: &[u8],
    w: usize,
    h: usize,
    radius: usize,
    tmp: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) {
    let need = w.saturating_mul(h).saturating_mul(4);
    if w == 0 || h == 0 || src.len() < need {
        dst.clear();
        dst.extend_from_slice(src);
        return;
    }
    if radius == 0 {
        dst.resize(need, 0);
        dst[..need].copy_from_slice(&src[..need]);
        return;
    }
    let r = radius.min(48);
    if tmp.len() != need {
        tmp.resize(need, 0);
    }
    if dst.len() != need {
        dst.resize(need, 0);
    }
    let src_s = &src[..need];

    let h_pass_rows = |out_slice: &mut [u8], y0: usize| {
        let rows = out_slice.len() / (w * 4);
        for ry in 0..rows {
            let row = (y0 + ry) * w;
            let out_row = ry * w;
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut sa = 0u32;
            let mut cnt = 0u32;
            for kx in 0..=r.min(w - 1) {
                let p = (row + kx) * 4;
                sr += src_s[p] as u32;
                sg += src_s[p + 1] as u32;
                sb += src_s[p + 2] as u32;
                sa += src_s[p + 3] as u32;
                cnt += 1;
            }
            for x in 0..w {
                let out_p = (out_row + x) * 4;
                out_slice[out_p] = (sr / cnt) as u8;
                out_slice[out_p + 1] = (sg / cnt) as u8;
                out_slice[out_p + 2] = (sb / cnt) as u8;
                out_slice[out_p + 3] = (sa / cnt) as u8;

                if x >= r {
                    let p_rm = (row + x - r) * 4;
                    sr -= src_s[p_rm] as u32;
                    sg -= src_s[p_rm + 1] as u32;
                    sb -= src_s[p_rm + 2] as u32;
                    sa -= src_s[p_rm + 3] as u32;
                    cnt -= 1;
                }
                let nx = x + r + 1;
                if nx < w {
                    let p_add = (row + nx) * 4;
                    sr += src_s[p_add] as u32;
                    sg += src_s[p_add + 1] as u32;
                    sb += src_s[p_add + 2] as u32;
                    sa += src_s[p_add + 3] as u32;
                    cnt += 1;
                }
            }
        }
    };

    if h >= 128 {
        let threads = hc_worker_threads();
        let rows_per = h.div_ceil(threads);
        let chunk_bytes = rows_per * w * 4;
        std::thread::scope(|s| {
            for (ti, chunk) in tmp.chunks_mut(chunk_bytes).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || h_pass_rows(chunk, y0));
            }
        });
    } else {
        h_pass_rows(tmp.as_mut_slice(), 0);
    }

    // Vertical pass: multi-threaded, cache-line sequential O(1) sliding-window running sum
    // using a per-thread row-wide `[u32; 4]` accumulator of length `w` (zero strided column scans!).
    let tmp_s = tmp.as_slice();
    let v_pass_rows = |out_slice: &mut [u8], y0: usize| {
        let rows = out_slice.len() / (w * 4);
        if rows == 0 {
            return;
        }
        let mut acc = vec![[0u32; 4]; w];
        let ky_init0 = y0.saturating_sub(r);
        let ky_init1 = (y0 + r).min(h - 1);
        for ky in ky_init0..=ky_init1 {
            let srow = ky * w * 4;
            for x in 0..w {
                let p = srow + x * 4;
                acc[x][0] += tmp_s[p] as u32;
                acc[x][1] += tmp_s[p + 1] as u32;
                acc[x][2] += tmp_s[p + 2] as u32;
                acc[x][3] += tmp_s[p + 3] as u32;
            }
        }
        let mut cnt = (ky_init1 - ky_init0 + 1) as u32;
        for ry in 0..rows {
            let y = y0 + ry;
            let out_row = ry * w * 4;
            let c = cnt.max(1) as u64;
            let half = c / 2;
            for x in 0..w {
                let out_p = out_row + x * 4;
                out_slice[out_p] = ((acc[x][0] as u64 + half) / c).min(255) as u8;
                out_slice[out_p + 1] = ((acc[x][1] as u64 + half) / c).min(255) as u8;
                out_slice[out_p + 2] = ((acc[x][2] as u64 + half) / c).min(255) as u8;
                out_slice[out_p + 3] = ((acc[x][3] as u64 + half) / c).min(255) as u8;
            }
            if ry + 1 < rows {
                if y >= r {
                    let srow_rm = (y - r) * w * 4;
                    for x in 0..w {
                        let p = srow_rm + x * 4;
                        acc[x][0] -= tmp_s[p] as u32;
                        acc[x][1] -= tmp_s[p + 1] as u32;
                        acc[x][2] -= tmp_s[p + 2] as u32;
                        acc[x][3] -= tmp_s[p + 3] as u32;
                    }
                    cnt -= 1;
                }
                let ny = y + r + 1;
                if ny < h {
                    let srow_add = ny * w * 4;
                    for x in 0..w {
                        let p = srow_add + x * 4;
                        acc[x][0] += tmp_s[p] as u32;
                        acc[x][1] += tmp_s[p + 1] as u32;
                        acc[x][2] += tmp_s[p + 2] as u32;
                        acc[x][3] += tmp_s[p + 3] as u32;
                    }
                    cnt += 1;
                }
            }
        }
    };

    if h >= 128 {
        let threads = hc_worker_threads();
        let rows_per = h.div_ceil(threads);
        let chunk_bytes = rows_per * w * 4;
        std::thread::scope(|s| {
            for (ti, chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || v_pass_rows(chunk, y0));
            }
        });
    } else {
        v_pass_rows(dst.as_mut_slice(), 0);
    }
}

/// Fast 2-pass separable box blur on RGBA8 buffers (used once on load for picture wrap/bokeh,
/// or on a downsampled frame for live video light wrap).
pub fn separable_box_blur_rgba(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if w == 0 || h == 0 || src.len() < w * h * 4 || radius == 0 {
        return src.to_vec();
    }
    let mut tmp = Vec::new();
    let mut dst = Vec::new();
    separable_box_blur_rgba_into(src, w, h, radius, &mut tmp, &mut dst);
    dst
}

/// Fast 4-direction scanline push-pull inpainting (`O(W*H)`) that fills arbitrarily deep
/// Layer 0 holes occluded by Layer 2 so head-tracked micro-parallax never exposes gaps.
fn inpaint_occluded_bg(far_rgba: &mut [u8], hole_mask: &[f32], w: usize, h: usize) {
    let px = w * h;
    let mut valid = vec![false; px];
    let mut any_hole = false;
    for i in 0..px {
        if hole_mask[i] < 0.25 {
            valid[i] = true;
        } else {
            any_hole = true;
        }
    }
    if !any_hole {
        return;
    }

    let mut acc_r = vec![0u32; px];
    let mut acc_g = vec![0u32; px];
    let mut acc_b = vec![0u32; px];
    let mut acc_c = vec![0u32; px];

    // 1) Top-to-bottom nearest valid color propagation
    for x in 0..w {
        let mut last: Option<[u8; 3]> = None;
        for y in 0..h {
            let i = y * w + x;
            let p = i * 4;
            if valid[i] {
                last = Some([far_rgba[p], far_rgba[p + 1], far_rgba[p + 2]]);
            } else if let Some(c) = last {
                acc_r[i] += c[0] as u32;
                acc_g[i] += c[1] as u32;
                acc_b[i] += c[2] as u32;
                acc_c[i] += 1;
            }
        }
    }
    // 2) Bottom-to-top
    for x in 0..w {
        let mut last: Option<[u8; 3]> = None;
        for y in (0..h).rev() {
            let i = y * w + x;
            let p = i * 4;
            if valid[i] {
                last = Some([far_rgba[p], far_rgba[p + 1], far_rgba[p + 2]]);
            } else if let Some(c) = last {
                acc_r[i] += c[0] as u32;
                acc_g[i] += c[1] as u32;
                acc_b[i] += c[2] as u32;
                acc_c[i] += 1;
            }
        }
    }
    // 3) Left-to-right
    for y in 0..h {
        let mut last: Option<[u8; 3]> = None;
        for x in 0..w {
            let i = y * w + x;
            let p = i * 4;
            if valid[i] {
                last = Some([far_rgba[p], far_rgba[p + 1], far_rgba[p + 2]]);
            } else if let Some(c) = last {
                acc_r[i] += c[0] as u32;
                acc_g[i] += c[1] as u32;
                acc_b[i] += c[2] as u32;
                acc_c[i] += 1;
            }
        }
    }
    // 4) Right-to-left
    for y in 0..h {
        let mut last: Option<[u8; 3]> = None;
        for x in (0..w).rev() {
            let i = y * w + x;
            let p = i * 4;
            if valid[i] {
                last = Some([far_rgba[p], far_rgba[p + 1], far_rgba[p + 2]]);
            } else if let Some(c) = last {
                acc_r[i] += c[0] as u32;
                acc_g[i] += c[1] as u32;
                acc_b[i] += c[2] as u32;
                acc_c[i] += 1;
            }
        }
    }

    for i in 0..px {
        if !valid[i] && acc_c[i] > 0 {
            let p = i * 4;
            far_rgba[p] = (acc_r[i] / acc_c[i]) as u8;
            far_rgba[p + 1] = (acc_g[i] / acc_c[i]) as u8;
            far_rgba[p + 2] = (acc_b[i] / acc_c[i]) as u8;
            far_rgba[p + 3] = 255;
        }
    }

    // Light 3x3 smoothing pass strictly on filled hole pixels to remove scanline seams.
    let snap = far_rgba.to_vec();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if valid[i] {
                continue;
            }
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            for ky in (y - 1)..=(y + 1) {
                for kx in (x - 1)..=(x + 1) {
                    let kp = (ky * w + kx) * 4;
                    sr += snap[kp] as u32;
                    sg += snap[kp + 1] as u32;
                    sb += snap[kp + 2] as u32;
                }
            }
            let p = i * 4;
            far_rgba[p] = (sr / 9) as u8;
            far_rgba[p + 1] = (sg / 9) as u8;
            far_rgba[p + 2] = (sb / 9) as u8;
        }
    }
}

/// Multi-threaded cinema circular disc bokeh filter operating in linear light with specular
/// highlight bloom (LUT-accelerated pre-bloom pass eliminates per-tap `pow`/`sqrt`, ~3x faster).
pub fn disc_bokeh_rgba(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let px = w.saturating_mul(h);
    let need = px.saturating_mul(4);
    if w < 4 || h < 4 || src.len() < need || radius == 0 {
        return src.to_vec();
    }
    let r = radius.min(16) as i32;
    let r2 = (r * r) as f32;
    let mut taps: Vec<(i32, i32)> = Vec::with_capacity(64);
    if r <= 5 {
        for dy in -r..=r {
            for dx in -r..=r {
                if ((dx * dx + dy * dy) as f32) <= r2 + 0.5 {
                    taps.push((dx, dy));
                }
            }
        }
    } else {
        // Smooth concentric Vogel/golden-angle disc taps (eliminates r=6->7 step jump & grid aliasing).
        const GOLDEN_ANGLE: f32 = 2.399_963_1;
        let count = ((r as usize) * 8).clamp(48, 88);
        taps.push((0, 0));
        let rf = r as f32;
        for k in 1..count {
            let frac = (k as f32 / count as f32).sqrt();
            let ang = k as f32 * GOLDEN_ANGLE;
            taps.push(((ang.cos() * frac * rf).round() as i32, (ang.sin() * frac * rf).round() as i32));
        }
    }
    if taps.is_empty() {
        return src.to_vec();
    }

    // Precompute sRGB^2 and sqrt LUTs once
    let mut sq_lut = [0.0f32; 256];
    for (i, slot) in sq_lut.iter_mut().enumerate() {
        let v = i as f32 / 255.0;
        *slot = v * v;
    }
    let mut sqrt_lut = [0u8; 4097];
    for (i, slot) in sqrt_lut.iter_mut().enumerate() {
        *slot = ((i as f32 / 4096.0).sqrt() * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    // Pre-bloom source pixels in linear light (`rl*bloom, gl*bloom, bl*bloom, bloom`)
    let mut bloom_src = vec![[0.0f32; 4]; px];
    let fill_bloom = |out: &mut [[f32; 4]], y0: usize| {
        let rows = out.len() / w;
        for ry in 0..rows {
            let srow = (y0 + ry) * w;
            let drow = ry * w;
            for x in 0..w {
                let p = (srow + x) * 4;
                let rl = sq_lut[src[p] as usize];
                let gl = sq_lut[src[p + 1] as usize];
                let bl = sq_lut[src[p + 2] as usize];
                let lum = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;
                let bloom = if lum > 0.52 {
                    let d = lum - 0.52;
                    1.0 + 3.2 * d * d
                } else {
                    1.0
                };
                out[drow + x] = [rl * bloom, gl * bloom, bl * bloom, bloom];
            }
        }
    };
    if h >= 128 {
        let rows_per = h.div_ceil(hc_worker_threads());
        std::thread::scope(|s| {
            for (ti, chunk) in bloom_src.chunks_mut(rows_per * w).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || fill_bloom(chunk, y0));
            }
        });
    } else {
        fill_bloom(&mut bloom_src, 0);
    }

    let mut dst = vec![255u8; need];
    let taps_ref = taps.as_slice();
    let b_ref = bloom_src.as_slice();
    let sl_ref = &sqrt_lut;
    let run_rows = |out_slice: &mut [u8], y0: usize| {
        let rows = out_slice.len() / (w * 4);
        for ry in 0..rows {
            let y = (y0 + ry) as i32;
            let out_row = ry * w * 4;
            for x in 0..w as i32 {
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut sw = 0.0f32;
                for &(ox, oy) in taps_ref {
                    let sx = (x + ox).clamp(0, w as i32 - 1) as usize;
                    let sy = (y + oy).clamp(0, h as i32 - 1) as usize;
                    let v = b_ref[sy * w + sx];
                    sr += v[0];
                    sg += v[1];
                    sb += v[2];
                    sw += v[3];
                }
                let inv = 1.0 / sw.max(1e-4);
                let out_p = out_row + (x as usize) * 4;
                let ri = ((sr * inv).clamp(0.0, 1.0) * 4096.0) as usize;
                let gi = ((sg * inv).clamp(0.0, 1.0) * 4096.0) as usize;
                let bi = ((sb * inv).clamp(0.0, 1.0) * 4096.0) as usize;
                out_slice[out_p] = sl_ref[ri.min(4096)];
                out_slice[out_p + 1] = sl_ref[gi.min(4096)];
                out_slice[out_p + 2] = sl_ref[bi.min(4096)];
                out_slice[out_p + 3] = 255;
            }
        }
    };

    if h >= 128 {
        let rows_per = h.div_ceil(hc_worker_threads());
        let chunk_b = rows_per * w * 4;
        std::thread::scope(|s| {
            for (ti, chunk) in dst.chunks_mut(chunk_b).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || run_rows(chunk, y0));
            }
        });
    } else {
        run_rows(&mut dst, 0);
    }
    dst
}

/// One-click Auto-Match Scene: probes foreground (masked to subject alpha when provided)
/// and background lighting, exposure, and sharpness and configures all optical realism parameters.
pub fn auto_match_scene_settings_masked(
    fg_rgba: &[u8],
    fg_alpha_opt: Option<&[f32]>,
    bg_rgba: &[u8],
    w: usize,
    h: usize,
    cfg: &mut CutoutConfig,
) -> String {
    let bg_p = analyze_bg_light_probe(bg_rgba, w, h);
    let bg_lum = luma_linear(bg_p.ambient_lin).max(0.02);
    let (fg_lum, fg_lap) = if let Some(a_mask) = fg_alpha_opt.filter(|a| a.len() >= w * h && fg_rgba.len() >= w * h * 4) {
        let step_x = (w / 48).max(1);
        let step_y = (h / 32).max(1);
        let inv255 = 1.0f32 / 255.0;
        let mut lum_sum = 0.0f64;
        let mut lap_sum = 0.0f64;
        let mut cnt = 0u64;
        let mut y = 1usize;
        while y + 1 < h {
            let mut x = 1usize;
            while x + 1 < w {
                let i = y * w + x;
                if a_mask[i] > 0.70 {
                    let p = i * 4;
                    let lin = [
                        srgb_to_linear(fg_rgba[p] as f32 * inv255),
                        srgb_to_linear(fg_rgba[p + 1] as f32 * inv255),
                        srgb_to_linear(fg_rgba[p + 2] as f32 * inv255),
                    ];
                    lum_sum += luma_linear(lin) as f64;
                    let lc = (fg_rgba[p] as f32 * 0.2126 + fg_rgba[p + 1] as f32 * 0.7152 + fg_rgba[p + 2] as f32 * 0.0722) * inv255;
                    let il = (i - 1) * 4;
                    let ir = (i + 1) * 4;
                    let iu = (i - w) * 4;
                    let id = (i + w) * 4;
                    let lnb = 0.25 * (
                        ((fg_rgba[il] as f32 + fg_rgba[ir] as f32 + fg_rgba[iu] as f32 + fg_rgba[id] as f32) * 0.2126)
                        + ((fg_rgba[il + 1] as f32 + fg_rgba[ir + 1] as f32 + fg_rgba[iu + 1] as f32 + fg_rgba[id + 1] as f32) * 0.7152)
                        + ((fg_rgba[il + 2] as f32 + fg_rgba[ir + 2] as f32 + fg_rgba[iu + 2] as f32 + fg_rgba[id + 2] as f32) * 0.0722)
                    ) * inv255;
                    lap_sum += (lc - lnb).abs() as f64;
                    cnt += 1;
                }
                x += step_x;
            }
            y += step_y;
        }
        if cnt >= 8 {
            ((lum_sum / cnt as f64).max(0.02) as f32, (lap_sum / cnt as f64) as f32)
        } else {
            let fg_p = analyze_bg_light_probe(fg_rgba, w, h);
            (luma_linear(fg_p.ambient_lin).max(0.02), fg_p.bg_sharpness_lap)
        }
    } else {
        let fg_p = analyze_bg_light_probe(fg_rgba, w, h);
        (luma_linear(fg_p.ambient_lin).max(0.02), fg_p.bg_sharpness_lap)
    };
    let exp_ratio = (bg_lum / fg_lum).clamp(0.55, 1.85);
    let lum_gap = (exp_ratio - 1.0).abs();

    let o = &mut cfg.optical;
    o.exposure_match = (0.35 + lum_gap * 0.55).clamp(0.25, 0.90);
    o.harmonize_strength = (0.38 + (bg_p.oklab_std[1] + bg_p.oklab_std[2]) * 1.4).clamp(0.32, 0.78);
    o.light_wrap = (0.28 + bg_p.white_point_lin[0].max(bg_p.white_point_lin[2]) * 0.42).clamp(0.24, 0.76);
    o.wrap_wide_strength = (o.light_wrap * 0.78).clamp(0.20, 0.65);
    o.rim_relight = (0.25 + (luma_linear(bg_p.white_point_lin) - bg_lum).max(0.0) * 0.68).clamp(0.25, 0.85);
    o.bg_bokeh = (0.26 + (bg_p.bg_sharpness_lap * 4.2)).clamp(0.22, 0.68);
    o.contact_shadow = (0.22 + (1.0 - bg_lum) * 0.34).clamp(0.20, 0.56);
    o.decontam_strength = 0.88;
    o.wall_spill_suppress = 0.62;
    o.edge_sharpen = if bg_p.bg_sharpness_lap > fg_lap {
        0.44
    } else {
        0.24
    };
    o.key_dir_override = None;

    let compass = match (bg_p.key_dir[0] >= 0.25, bg_p.key_dir[0] <= -0.25, bg_p.key_dir[1] <= -0.25) {
        (true, _, true) => "NE",
        (false, true, true) => "NW",
        (true, _, false) => "SE",
        (false, true, false) => "SW",
        _ => "Top",
    };
    format!(
        "Auto-Matched: Key {compass} | Exposure {:.0}% | Wrap {:.0}% | Bokeh {:.0}% | Rim {:.0}%",
        o.exposure_match * 100.0,
        o.light_wrap * 100.0,
        o.bg_bokeh * 100.0,
        o.rim_relight * 100.0
    )
}

pub fn auto_match_scene_settings(
    fg_rgba: &[u8],
    bg_rgba: &[u8],
    w: usize,
    h: usize,
    cfg: &mut CutoutConfig,
) -> String {
    auto_match_scene_settings_masked(fg_rgba, None, bg_rgba, w, h, cfg)
}

/// Generates a pre-baked 2- or 3-layer picture cache honoring optional manual touch-up mask
/// (`+1` pull into Layer 2 occluder, `-1` push behind subject).
pub fn build_picture_3layer_plates_with_mask(
    bg_rgba: &[u8],
    depth_opt: Option<&[f32]>,
    w: usize,
    h: usize,
    depth_plane: f32,
    bokeh: f32,
    enable_three_layer: bool,
    manual_mask: Option<&CutoutManualMask>,
) -> PictureLayerCache {
    let px = w.saturating_mul(h);
    if w < 8 || h < 8 || bg_rgba.len() < px * 4 {
        return PictureLayerCache {
            width: w,
            height: h,
            is_three_layer: false,
            layer0_far_rgba: bg_rgba.to_vec(),
            layer0_wrap_tight_rgba: bg_rgba.to_vec(),
            layer0_wrap_wide_rgba: bg_rgba.to_vec(),
            layer2_fg_rgba: vec![0u8; px * 4],
            light_probe: BgLightProbe8::default(),
            l2_coverage_pct: 0.0,
        };
    }

    let light_probe = analyze_bg_light_probe(bg_rgba, w, h);
    let dp = depth_plane.clamp(0.05, 0.85);
    let bk = bokeh.clamp(0.0, 1.0);

    let mut layer2_fg_rgba = vec![0u8; px * 4];
    let mut hole_mask = vec![0.0f32; px];
    let mut l2_active = 0usize;
    let use_mask = manual_mask.filter(|m| !m.is_empty());

    if enable_three_layer {
        let has_depth = depth_opt.map(|d| d.len() >= px).unwrap_or(false);
        for y in 0..h {
            let ny = y as f32 / (h.max(1) as f32);
            for x in 0..w {
                let nx = x as f32 / (w.max(1) as f32);
                let i = y * w + x;
                let p = i * 4;
                let mut a_fg = if has_depth {
                    let d = depth_opt.map(|arr| arr[i]).unwrap_or(1.0);
                    ((dp - d) / 0.06).clamp(0.0, 1.0)
                } else {
                    let dx = (nx - 0.5).abs() * 2.0;
                    let lower_desk = ((ny - (0.94 - dp * 0.34)) / 0.05).clamp(0.0, 1.0);
                    let side_edge = if ny > 0.25 && ny < 0.90 {
                        ((dx - (0.98 - dp * 0.35)) / 0.08).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let lum = (bg_rgba[p] as f32 * 0.2126
                        + bg_rgba[p + 1] as f32 * 0.7152
                        + bg_rgba[p + 2] as f32 * 0.0722)
                        / 255.0;
                    let cmax = bg_rgba[p].max(bg_rgba[p + 1]).max(bg_rgba[p + 2]) as f32 / 255.0;
                    let cmin = bg_rgba[p].min(bg_rgba[p + 1]).min(bg_rgba[p + 2]) as f32 / 255.0;
                    let sat = cmax - cmin;
                    let cue = (lower_desk * 0.85).max(side_edge * (0.4 + sat * 1.4));
                    if lum > 0.04 { (cue * 0.92).clamp(0.0, 1.0) } else { 0.0 }
                };

                if let Some(mm) = use_mask {
                    match mm.sample_at(nx, ny) {
                        1 => a_fg = 1.0,
                        -1 => a_fg = 0.0,
                        _ => {}
                    }
                }

                if a_fg > 0.01 {
                    hole_mask[i] = a_fg;
                }
            }
        }

        // Edge-aligned offline 3-channel color-guided refinement on heuristic Layer 2 mask
        if !has_depth {
            let (tm, _) = compute_active_boundary_tile_mask(&hole_mask, w, h);
            let src_hm = hole_mask.clone();
            let inv255 = 1.0f32 / 255.0;
            let tx_cnt = w.div_ceil(16);
            let ty_cnt = h.div_ceil(16);
            let eps = 0.0028f32;
            let refine_rows = |dst: &mut [f32], ty0: usize, ty1: usize| {
                let base_y = ty0 * 16;
                for ty in ty0..ty1 {
                    for tx in 0..tx_cnt {
                        if tm.get(ty * tx_cnt + tx).copied().unwrap_or(0) != 2 {
                            continue;
                        }
                        let y0 = ty * 16;
                        let y1 = (y0 + 16).min(h);
                        let x0 = tx * 16;
                        let x1 = (x0 + 16).min(w);
                        for y in y0..y1 {
                            let wy0 = y.saturating_sub(2);
                            let wy1 = (y + 2).min(h - 1);
                            let drow = (y - base_y) * w;
                            for x in x0..x1 {
                                let i = y * w + x;
                                let a_c = src_hm[i];
                                if a_c <= 0.01 || a_c >= 0.99 { continue; }
                                let wx0 = x.saturating_sub(2);
                                let wx1 = (x + 2).min(w - 1);
                                let (mut mr, mut mg, mut mb, mut mp) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                let (mut srr, mut srg, mut srb, mut sgg, mut sgb, mut sbb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                let (mut crp, mut cgp, mut cbp) = (0.0f32, 0.0f32, 0.0f32);
                                let mut cnt = 0.0f32;
                                for ky in wy0..=wy1 {
                                    let r0 = ky * w;
                                    for kx in wx0..=wx1 {
                                        let idx = r0 + kx;
                                        let pp = idx * 4;
                                        let r = bg_rgba[pp] as f32 * inv255;
                                        let g = bg_rgba[pp + 1] as f32 * inv255;
                                        let b = bg_rgba[pp + 2] as f32 * inv255;
                                        let pv = src_hm[idx];
                                        mr += r; mg += g; mb += b; mp += pv;
                                        srr += r * r; srg += r * g; srb += r * b;
                                        sgg += g * g; sgb += g * b; sbb += b * b;
                                        crp += r * pv; cgp += g * pv; cbp += b * pv;
                                        cnt += 1.0;
                                    }
                                }
                                let ic = 1.0 / cnt.max(1.0);
                                mr *= ic; mg *= ic; mb *= ic; mp *= ic;
                                let a00 = (srr * ic - mr * mr) + eps;
                                let a01 = srg * ic - mr * mg;
                                let a02 = srb * ic - mr * mb;
                                let a11 = (sgg * ic - mg * mg) + eps;
                                let a12 = sgb * ic - mg * mb;
                                let a22 = (sbb * ic - mb * mb) + eps;
                                let v0 = crp * ic - mr * mp;
                                let v1 = cgp * ic - mg * mp;
                                let v2 = cbp * ic - mb * mp;
                                let c00 = a11 * a22 - a12 * a12;
                                let c01 = -(a01 * a22 - a02 * a12);
                                let c02 = a01 * a12 - a02 * a11;
                                let c11 = a00 * a22 - a02 * a02;
                                let c12 = -(a00 * a12 - a01 * a02);
                                let c22 = a00 * a11 - a01 * a01;
                                let det = a00 * c00 + a01 * c01 + a02 * c02;
                                if det.abs() >= 1e-8 {
                                    let id = 1.0 / det;
                                    let ar = (c00 * v0 + c01 * v1 + c02 * v2) * id;
                                    let ag = (c01 * v0 + c11 * v1 + c12 * v2) * id;
                                    let ab = (c02 * v0 + c12 * v1 + c22 * v2) * id;
                                    let bc = mp - (ar * mr + ag * mg + ab * mb);
                                    let pc = i * 4;
                                    let ref_a = (ar * bg_rgba[pc] as f32 * inv255
                                        + ag * bg_rgba[pc + 1] as f32 * inv255
                                        + ab * bg_rgba[pc + 2] as f32 * inv255
                                        + bc)
                                        .clamp(0.0, 1.0);
                                    dst[drow + x] = ref_a * 0.78 + a_c * 0.22;
                                }
                            }
                        }
                    }
                }
            };
            if ty_cnt >= 8 {
                let ty_per = ty_cnt.div_ceil(hc_worker_threads());
                std::thread::scope(|s| {
                    for (ti, chunk) in hole_mask.chunks_mut(ty_per * 16 * w).enumerate() {
                        let t0 = ti * ty_per;
                        let t1 = (t0 + ty_per).min(ty_cnt);
                        if t0 < t1 { s.spawn(move || refine_rows(chunk, t0, t1)); }
                    }
                });
            } else {
                refine_rows(&mut hole_mask, 0, ty_cnt);
            }
        }

        // Write final Layer 2 RGBA plate from refined `hole_mask`
        for i in 0..px {
            let a_fg = hole_mask[i];
            if a_fg > 0.01 {
                let p = i * 4;
                layer2_fg_rgba[p] = bg_rgba[p];
                layer2_fg_rgba[p + 1] = bg_rgba[p + 1];
                layer2_fg_rgba[p + 2] = bg_rgba[p + 2];
                layer2_fg_rgba[p + 3] = (a_fg * 255.0).round() as u8;
                if a_fg > 0.20 {
                    l2_active += 1;
                }
            }
        }
    }

    let mut layer0_far_rgba = bg_rgba[..px * 4].to_vec();
    if enable_three_layer && l2_active > 0 {
        inpaint_occluded_bg(&mut layer0_far_rgba, &hole_mask, w, h);
    }
    if bk > 0.03 {
        let bokeh_rad = ((bk * ((w.min(h) as f32) * 0.012)).round() as usize).clamp(1, 14);
        layer0_far_rgba = disc_bokeh_rgba(&layer0_far_rgba, w, h, bokeh_rad);
    }

    let tight_r = ((w.min(h) / 240).max(2)).min(8);
    let wide_r = ((w.min(h) / 64).max(6)).min(24);
    let layer0_wrap_tight_rgba = separable_box_blur_rgba(&layer0_far_rgba, w, h, tight_r);
    let layer0_wrap_wide_rgba = separable_box_blur_rgba(&layer0_far_rgba, w, h, wide_r);

    let l2_coverage_pct = (l2_active as f32 * 100.0) / (px.max(1) as f32);
    PictureLayerCache {
        width: w,
        height: h,
        is_three_layer: enable_three_layer,
        layer0_far_rgba,
        layer0_wrap_tight_rgba,
        layer0_wrap_wide_rgba,
        layer2_fg_rgba,
        light_probe,
        l2_coverage_pct,
    }
}

/// Generates a pre-baked 2- or 3-layer picture cache from a background image RGBA buffer.
pub fn build_picture_3layer_plates(
    bg_rgba: &[u8],
    depth_opt: Option<&[f32]>,
    w: usize,
    h: usize,
    depth_plane: f32,
    bokeh: f32,
    enable_three_layer: bool,
) -> PictureLayerCache {
    build_picture_3layer_plates_with_mask(bg_rgba, depth_opt, w, h, depth_plane, bokeh, enable_three_layer, None)
}

// ============================================================================
// Active-Boundary 16x16 Tile Mask & Alpha-Driven Per-CTU NVENC qpDeltaMap
// ============================================================================

/// Builds a `16x16` active-boundary tile mask:
/// - `0` = pure background (`max_alpha <= 0.02`)
/// - `1` = solid foreground (`min_alpha >= 0.98`)
/// - `2` = transition/hair boundary (only ~4–10% of frame; guided filter runs ONLY here!)
pub fn compute_active_boundary_tile_mask(alpha_f32: &[f32], w: usize, h: usize) -> (Vec<u8>, f32) {
    let tx_cnt = w.div_ceil(16);
    let ty_cnt = h.div_ceil(16);
    let total = tx_cnt.saturating_mul(ty_cnt);
    if total == 0 || alpha_f32.len() < w.saturating_mul(h) {
        return (vec![2u8; total.max(1)], 100.0);
    }

    let mut mask = vec![0u8; total];
    let mut bnd_tiles = 0usize;
    for ty in 0..ty_cnt {
        let y0 = ty * 16;
        let y1 = (y0 + 16).min(h);
        for tx in 0..tx_cnt {
            let x0 = tx * 16;
            let x1 = (x0 + 16).min(w);
            let mut min_a = 1.0f32;
            let mut max_a = 0.0f32;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let a = alpha_f32[row + x];
                    if a < min_a {
                        min_a = a;
                    }
                    if a > max_a {
                        max_a = a;
                    }
                }
            }
            let code = if max_a <= 0.02 {
                0u8
            } else if min_a >= 0.98 {
                1u8
            } else {
                bnd_tiles += 1;
                2u8
            };
            mask[ty * tx_cnt + tx] = code;
        }
    }
    let pct = (bnd_tiles as f32 * 100.0) / (total.max(1) as f32);
    (mask, pct)
}

/// Generates a hardware `NV_ENC_QP_MAP_DELTA` buffer directly from the cutout alpha matte
/// and tracked face rectangles (`32x32` HEVC CTUs, `64x64` AV1 superblocks, `16x16` H.264 MBs).
///
/// Bit allocation:
/// - Face CTUs: `-7` QP (razor-sharp eyes, skin, teeth)
/// - Hair / alpha boundary CTUs (`0.02 < a < 0.98`): `-6` QP (zero edge ringing/halos)
/// - Solid subject body CTUs (`mean_a >= 0.95`): `-4` QP
/// - Pure background CTUs (`max_a <= 0.02`): `+9` (`+10` blurred) static picture BG,
///   or `+5` (`+6` blurred) dynamic video BG.
pub fn build_alpha_driven_qp_delta_map(
    alpha_f32: &[f32],
    w: usize,
    h: usize,
    faces_norm: &[[f32; 4]],
    block_size: u32,
    is_static_picture_bg: bool,
    bg_bokeh: f32,
) -> (Vec<i8>, CutoutQpStats) {
    let bs = block_size.clamp(16, 64) as usize;
    let bw = w.div_ceil(bs).max(1);
    let bh = h.div_ceil(bs).max(1);
    let total = bw * bh;

    let bg_qp: i8 = if is_static_picture_bg {
        if bg_bokeh > 0.25 { 10 } else { 9 }
    } else if bg_bokeh > 0.25 {
        6
    } else {
        5
    };

    if alpha_f32.len() < w.saturating_mul(h) || w < 8 || h < 8 {
        return (
            vec![0i8; total],
            CutoutQpStats {
                width: w as u32,
                height: h as u32,
                block_size: bs as u32,
                blocks_w: bw,
                blocks_h: bh,
                total_blocks: total,
                ..CutoutQpStats::default()
            },
        );
    }

    let mut map = vec![bg_qp; total];
    let mut face_n = 0usize;
    let mut edge_n = 0usize;
    let mut body_n = 0usize;
    let mut bg_n = 0usize;
    let mut sum_qp = 0i64;

    for by in 0..bh {
        let y0 = by * bs;
        let y1 = (y0 + bs).min(h);
        let ny0 = y0 as f32 / (h as f32);
        let ny1 = y1 as f32 / (h as f32);
        for bx in 0..bw {
            let x0 = bx * bs;
            let x1 = (x0 + bs).min(w);
            let nx0 = x0 as f32 / (w as f32);
            let nx1 = x1 as f32 / (w as f32);

            let mut in_face = false;
            for f in faces_norm {
                if nx1 >= f[0] && nx0 <= f[2] && ny1 >= f[1] && ny0 <= f[3] {
                    in_face = true;
                    break;
                }
            }

            let mut min_a = 1.0f32;
            let mut max_a = 0.0f32;
            let mut sum_a = 0.0f32;
            let mut cnt = 0u32;
            // Sample stride 2 inside large CTUs for sub-0.15ms planning at 4K.
            let step = if bs >= 32 { 2 } else { 1 };
            let mut y = y0;
            while y < y1 {
                let row = y * w;
                let mut x = x0;
                while x < x1 {
                    let a = alpha_f32[row + x];
                    if a < min_a {
                        min_a = a;
                    }
                    if a > max_a {
                        max_a = a;
                    }
                    sum_a += a;
                    cnt += 1;
                    x += step;
                }
                y += step;
            }
            let mean_a = if cnt > 0 { sum_a / (cnt as f32) } else { 0.0 };

            let qp = if in_face && max_a > 0.10 {
                face_n += 1;
                -7i8
            } else if max_a > 0.02 && min_a < 0.98 {
                edge_n += 1;
                -6i8
            } else if mean_a >= 0.95 {
                body_n += 1;
                -4i8
            } else {
                bg_n += 1;
                bg_qp
            };

            map[by * bw + bx] = qp;
            sum_qp += qp as i64;
        }
    }

    let tot_f = total.max(1) as f32;
    let bg_pct = bg_n as f32 / tot_f;
    let swing = (bg_qp as f32 - (-6.0)).abs();
    let est_gain = (bg_pct * swing * 3.8 + if is_static_picture_bg { 8.0 } else { 2.0 }).clamp(5.0, 58.0);

    (
        map,
        CutoutQpStats {
            width: w as u32,
            height: h as u32,
            block_size: bs as u32,
            blocks_w: bw,
            blocks_h: bh,
            total_blocks: total,
            face_blocks: face_n,
            edge_blocks: edge_n,
            body_blocks: body_n,
            bg_blocks: bg_n,
            mean_qp: (sum_qp as f32) / tot_f,
            est_bitrate_gain_pct: est_gain,
        },
    )
}

// ============================================================================
// Automated Visual Quality Regression Metrics & 2x2 400%-Zoom Contact Sheet BMP
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct VisualQaReport {
    pub skin_oklab_de: f32,
    pub edge_halo_score: f32,
    pub temporal_flicker: f32,
    pub pass: bool,
    pub summary: String,
}

/// Evaluates objective composite quality: Oklab skin-tone drift, edge-band luminance halo,
/// and frame-to-frame temporal flicker across solid pixels.
pub fn evaluate_visual_qa(
    fg_rgba: &[u8],
    alpha: &[f32],
    comp_bgra: &[u8],
    prev_comp_bgra: Option<&[u8]>,
    face_rect: [f32; 4],
    w: usize,
    h: usize,
) -> VisualQaReport {
    let px = w * h;
    if w < 8 || h < 8 || fg_rgba.len() < px * 4 || alpha.len() < px || comp_bgra.len() < px * 4 {
        return VisualQaReport {
            summary: "QA skipped (undersized buffer)".to_string(),
            ..Default::default()
        };
    }
    let inv255 = 1.0f32 / 255.0;
    let mut de_sum = 0.0f64;
    let mut de_cnt = 0u64;
    let mut edge_sum = 0.0f64;
    let mut edge_cnt = 0u64;
    let mut flick_sum = 0.0f64;
    let mut flick_cnt = 0u64;

    let x0 = (face_rect[0].clamp(0.0, 1.0) * w as f32) as usize;
    let x1 = (face_rect[2].clamp(0.0, 1.0) * w as f32).min(w as f32) as usize;
    let y0 = (face_rect[1].clamp(0.0, 1.0) * h as f32) as usize;
    let y1 = (face_rect[3].clamp(0.0, 1.0) * h as f32).min(h as f32) as usize;

    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let i = y * w + x;
            let p = i * 4;
            let a = alpha[i];
            if x >= x0 && x <= x1 && y >= y0 && y <= y1 && a > 0.90 {
                let fl = [
                    srgb_to_linear(fg_rgba[p] as f32 * inv255),
                    srgb_to_linear(fg_rgba[p + 1] as f32 * inv255),
                    srgb_to_linear(fg_rgba[p + 2] as f32 * inv255),
                ];
                let cl = [
                    srgb_to_linear(comp_bgra[p + 2] as f32 * inv255),
                    srgb_to_linear(comp_bgra[p + 1] as f32 * inv255),
                    srgb_to_linear(comp_bgra[p] as f32 * inv255),
                ];
                let la = linear_rgb_to_oklab(fl);
                let lb = linear_rgb_to_oklab(cl);
                let de = ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt();
                de_sum += de as f64;
                de_cnt += 1;
            }
            if a > 0.10 && a < 0.90 && x + 1 < w && y + 1 < h {
                let l0 = comp_bgra[p + 2] as f32 * 0.2126 + comp_bgra[p + 1] as f32 * 0.7152 + comp_bgra[p] as f32 * 0.0722;
                let pr = (y * w + x + 1) * 4;
                let lr = comp_bgra[pr + 2] as f32 * 0.2126 + comp_bgra[pr + 1] as f32 * 0.7152 + comp_bgra[pr] as f32 * 0.0722;
                edge_sum += (l0 - lr).abs() as f64 / 255.0;
                edge_cnt += 1;
            }
            if let Some(prev) = prev_comp_bgra {
                if prev.len() >= px * 4 && (a <= 0.02 || a >= 0.98) {
                    let df = (comp_bgra[p] as i32 - prev[p] as i32).abs()
                        + (comp_bgra[p + 1] as i32 - prev[p + 1] as i32).abs()
                        + (comp_bgra[p + 2] as i32 - prev[p + 2] as i32).abs();
                    flick_sum += df as f64 / (3.0 * 255.0);
                    flick_cnt += 1;
                }
            }
        }
    }

    let skin_oklab_de = if de_cnt > 0 { (de_sum / de_cnt as f64) as f32 } else { 0.0 };
    let edge_halo_score = if edge_cnt > 0 { (edge_sum / edge_cnt as f64) as f32 } else { 0.0 };
    let temporal_flicker = if flick_cnt > 0 { (flick_sum / flick_cnt as f64) as f32 } else { 0.0 };
    let pass = skin_oklab_de < 0.22 && edge_halo_score < 0.28 && temporal_flicker < 0.08;
    let summary = format!(
        "QA|pass={pass}|skin_dE={skin_oklab_de:.3}|edge_halo={edge_halo_score:.3}|flicker={temporal_flicker:.4}"
    );
    VisualQaReport { skin_oklab_de, edge_halo_score, temporal_flicker, pass, summary }
}

/// Writes a 2x2 24-bit BMP QA contact sheet:
/// Top-Left: Original FG | Top-Right: Alpha Matte | Bottom-Left: 400% Hair-Edge Zoom | Bottom-Right: Final Composite.
pub fn write_qa_contact_sheet_bmp(
    path: &Path,
    fg_rgba: &[u8],
    alpha: &[f32],
    comp_bgra: &[u8],
    w: usize,
    h: usize,
) -> Result<(), String> {
    if w < 16 || h < 16 || fg_rgba.len() < w * h * 4 || alpha.len() < w * h || comp_bgra.len() < w * h * 4 {
        return Err("contact sheet buffer too small".to_string());
    }
    let out_w = w * 2;
    let out_h = h * 2;
    let stride = (out_w * 3 + 3) & !3;
    let img_bytes = stride * out_h;
    let file_size = 54 + img_bytes;
    let mut bmp = vec![0u8; file_size];

    bmp[0] = b'B';
    bmp[1] = b'M';
    bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&(out_w as i32).to_le_bytes());
    bmp[22..26].copy_from_slice(&(-(out_h as i32)).to_le_bytes()); // top-down
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    bmp[34..38].copy_from_slice(&(img_bytes as u32).to_le_bytes());

    // Locate hair-edge zoom center (highest active alpha near top-center)
    let (mut zx, mut zy) = (w / 2, h / 4);
    'find_edge: for y in (h / 12)..(h / 2) {
        for x in (w / 4)..(w * 3 / 4) {
            let a = alpha[y * w + x];
            if a > 0.15 && a < 0.85 {
                zx = x;
                zy = y;
                break 'find_edge;
            }
        }
    }
    let crop_w = (w / 4).max(4);
    let crop_h = (h / 4).max(4);
    let z_x0 = zx.saturating_sub(crop_w / 2).min(w - crop_w);
    let z_y0 = zy.saturating_sub(crop_h / 2).min(h - crop_h);

    let set_bgr = |buf: &mut [u8], ox: usize, oy: usize, b: u8, g: u8, r: u8| {
        let p = 54 + oy * stride + ox * 3;
        buf[p] = b;
        buf[p + 1] = g;
        buf[p + 2] = r;
    };

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = i * 4;
            // TL: Original FG (RGBA -> BGR)
            set_bgr(&mut bmp, x, y, fg_rgba[p + 2], fg_rgba[p + 1], fg_rgba[p]);
            // TR: Alpha Matte (amber transition band)
            let a = alpha[i].clamp(0.0, 1.0);
            if a > 0.02 && a < 0.98 {
                set_bgr(&mut bmp, w + x, y, 45, (a * 210.0) as u8, 255);
            } else {
                let v = (a * 255.0) as u8;
                set_bgr(&mut bmp, w + x, y, v, v, v);
            }
            // BL: 400% hair-edge zoom on final composite
            let sx = (z_x0 + x / 4).min(w - 1);
            let sy = (z_y0 + y / 4).min(h - 1);
            let zp = (sy * w + sx) * 4;
            set_bgr(&mut bmp, x, h + y, comp_bgra[zp], comp_bgra[zp + 1], comp_bgra[zp + 2]);
            // BR: Final composite
            set_bgr(&mut bmp, w + x, h + y, comp_bgra[p], comp_bgra[p + 1], comp_bgra[p + 2]);
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(path, &bmp).map_err(|e| format!("write_qa_contact_sheet_bmp failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_bgs_hcut_roundtrip_undo_and_qa_sheet() {
        for sb in CutoutStarterBg::ALL {
            let (bg, d) = render_starter_bg(sb, 160, 90);
            assert_eq!(bg.len(), 160 * 90 * 4);
            assert_eq!(d.len(), 160 * 90);
        }
        let mut cfg = CutoutConfig::default();
        cfg.starter_bg = Some(CutoutStarterBg::DarkPodcast);
        cfg.trim_in_s = 1.4;
        cfg.optical.wall_spill_suppress = 0.77;
        cfg.optical.edge_choke = 0.25;
        CutoutExportPreset::Shorts9x16.apply_to(&mut cfg);
        assert_eq!((cfg.out_w, cfg.out_h), (1080, 1920));
        assert!(cfg.optical.auto_reframe);

        let p = std::env::temp_dir().join("hc_test_proj.hcut");
        cfg.save_hcut(&p).expect("save hcut");
        let loaded = CutoutConfig::load_hcut(&p).expect("load hcut");
        let _ = std::fs::remove_file(&p);
        assert_eq!(loaded.starter_bg, Some(CutoutStarterBg::DarkPodcast));
        assert_eq!((loaded.out_w, loaded.out_h), (1080, 1920));
        assert!((loaded.optical.wall_spill_suppress - 0.77).abs() < 0.01);

        let mut hist = CutoutHistory::default();
        hist.push_snapshot(&cfg);
        cfg.optical.bg_bokeh = 0.99;
        let undone = hist.undo(&cfg).expect("undo");
        assert!(undone.optical.bg_bokeh < 0.90);
        let redone = hist.redo(&undone).expect("redo");
        assert!((redone.optical.bg_bokeh - 0.99).abs() < 0.01);

        // Disc bokeh + manual mask + QA contact sheet
        let (bg, d) = render_starter_bg(CutoutStarterBg::SunlitLoft, 96, 54);
        let b = disc_bokeh_rgba(&bg, 96, 54, 3);
        assert_eq!(b.len(), 96 * 54 * 4);
        let mut mm = CutoutManualMask::default();
        mm.paint_circle(0.5, 0.5, 0.08, 1);
        let cache = build_picture_3layer_plates_with_mask(&bg, Some(&d), 96, 54, 0.3, 0.3, true, Some(&mm));
        assert!(cache.l2_coverage_pct > 0.0);

        let alpha = vec![0.5f32; 96 * 54];
        let qa = evaluate_visual_qa(&bg, &alpha, &bg, Some(&bg), [0.3, 0.2, 0.7, 0.6], 96, 54);
        assert!(qa.temporal_flicker < 0.001);
        let qa_p = std::env::temp_dir().join("hc_test_qa.bmp");
        write_qa_contact_sheet_bmp(&qa_p, &bg, &alpha, &bg, 96, 54).expect("qa sheet");
        assert!(std::fs::metadata(&qa_p).expect("meta").len() > 54);
        let _ = std::fs::remove_file(&qa_p);
    }

    #[test]
    fn oklab_and_srgb_roundtrip_accurate() {
        for &rgb in &[[0.0f32, 0.0, 0.0], [1.0, 1.0, 1.0], [0.8, 0.45, 0.3], [0.1, 0.5, 0.9]] {
            let lin = [srgb_to_linear(rgb[0]), srgb_to_linear(rgb[1]), srgb_to_linear(rgb[2])];
            let lab = linear_rgb_to_oklab(lin);
            let back = oklab_to_linear_rgb(lab);
            for ch in 0..3 {
                assert!((back[ch] - lin[ch]).abs() < 1e-3, "rgb={rgb:?} ch={ch}: {} vs {}", back[ch], lin[ch]);
                let srgb = linear_to_srgb(back[ch]);
                assert!((srgb - rgb[ch]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn picture_3layer_split_and_alpha_qp_map() {
        let (w, h) = (128usize, 96usize);
        let mut bg = vec![0u8; w * h * 4];
        let mut depth = vec![0.9f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                bg[p] = 40;
                bg[p + 1] = 80;
                bg[p + 2] = 160;
                bg[p + 3] = 255;
                if y > 72 {
                    depth[y * w + x] = 0.12;
                    bg[p] = 180;
                    bg[p + 1] = 120;
                    bg[p + 2] = 60;
                }
            }
        }
        let cache = build_picture_3layer_plates(&bg, Some(&depth), w, h, 0.32, 0.35, true);
        assert!(cache.is_three_layer);
        assert!(cache.l2_coverage_pct > 15.0);
        // Occluded Layer 0 behind Layer 2 desk should be inpainted with blue sky.
        let p_bot = ((h - 2) * w + w / 2) * 4;
        assert!(cache.layer0_far_rgba[p_bot + 2] > cache.layer0_far_rgba[p_bot]);

        // Alpha-driven QP map test
        let mut alpha = vec![0.0f32; w * h];
        for y in 20..80 {
            for x in 44..84 {
                alpha[y * w + x] = 1.0;
            }
        }
        for x in 44..84 {
            alpha[20 * w + x] = 0.45; // hair boundary
        }
        let faces = [[0.38f32, 0.25, 0.62, 0.48]];
        let (qm, st) = build_alpha_driven_qp_delta_map(&alpha, w, h, &faces, 32, true, 0.35);
        assert!(st.face_blocks > 0);
        assert!(st.edge_blocks > 0);
        assert!(st.bg_blocks > 0);
        assert!(qm[0] >= 9, "bg CTU should compress aggressively (+9/+10), got {}", qm[0]);
        assert!(st.est_bitrate_gain_pct > 15.0);
    }
}

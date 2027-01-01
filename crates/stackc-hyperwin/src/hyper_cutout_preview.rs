//! HyperCutout Preview — 3-Tier Dirty-Flag Real-Media GPU Preview Session (`768x432`).
//!
//! Tier A (`OpticalOnly`, ~1–2 ms on RTX 4050): Reuses cached decoded frame, cached alpha matte,
//!   and VRAM-resident Layer 0/Wrap/Layer 2 plates. Runs ONLY the fused CUDA PTX composite pass!
//! Tier B (`PlateOnly`, ~8–15 ms): Re-slices Layer 0/2 from cached raw BG + cached depth map
//!   (never re-runs ONNX depth or re-decodes image) and uploads once to VRAM.
//! Tier C (`FrameOrMatte`, ~15–30 ms): Decodes real subject frame / real BG frame at `time_s`,
//!   runs 3-tier matting + guided filter, and caches everything for instant Tier A drags.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::path::PathBuf;
use std::time::Instant;

use crate::hyper_cutout_comp_gpu::{
    cutout_composite_frame_cpu_ref_wide, CudaCutoutCompositor, CutoutCompUniforms,
    D3d11CutoutCompositor,
};
use crate::hyper_cutout_core::{
    analyze_bg_light_probe, auto_match_scene_settings_masked, build_alpha_driven_qp_delta_map,
    build_picture_3layer_plates_with_mask, render_starter_bg, separable_box_blur_rgba_into,
    BgLightProbe8, CutoutAspect, CutoutBgKind, CutoutConfig, CutoutMatteMode, CutoutStarterBg,
    PictureLayerCache,
};
use crate::hyper_cutout_encode::{
    generate_synthetic_clean_plate, generate_synthetic_cutout_pair, generate_synthetic_fg_only,
    load_image_rgba, load_video_frame_at_rgba,
};
use crate::hyper_cutout_matte::{
    apply_alpha_choke_feather_and_mask, estimate_clean_plate_gain,
    estimate_orig_room_wall_rgb, estimate_picture_depth_if_available, CutoutMatteEngine,
    MatteFrameOutput,
};
use crate::hyper_cutout_media_win::{cover_crop_resize_rgba, MfVideoStreamReader, MfWebcamSession};

pub const PREVIEW_W: usize = 768;
pub const PREVIEW_H: usize = 432;
pub const THUMB_W: usize = 80;
pub const THUMB_H: usize = 45;

#[derive(Clone, Debug, Default)]
pub struct PreviewFrameResult {
    pub width: usize,
    pub height: usize,
    pub bgra: Vec<u8>,
    pub subject_thumb_bgra: Vec<u8>,
    pub bg_thumb_bgra: Vec<u8>,
    pub render_ms: f64,
    pub tier_used: &'static str,
    pub backend: &'static str,
    pub matte_tier: String,
    pub boundary_pct: f32,
    pub qp_gain_pct: f32,
    pub key_dir: [f32; 2],
    pub l2_pct: f32,
    pub using_real_subject: bool,
    pub using_real_bg: bool,
}

fn rgba_to_bgra_thumb(src: &[u8], sw: usize, sh: usize) -> Vec<u8> {
    if sw == 0 || sh == 0 || src.len() < sw * sh * 4 {
        return Vec::new();
    }
    let mut rgba = cover_crop_resize_rgba(src, sw, sh, THUMB_W, THUMB_H);
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
        px[3] = 255;
    }
    rgba
}

fn mask_fingerprint(cfg: &CutoutConfig) -> u64 {
    if cfg.manual_mask.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in &cfg.manual_mask.cells {
        h ^= b as u8 as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

pub struct PreviewSession {
    w: usize,
    h: usize,
    base_w: usize,
    base_h: usize,
    cached_aspect: CutoutAspect,
    cached_sub_path: Option<PathBuf>,
    cached_bg_path: Option<PathBuf>,
    cached_starter_bg: Option<CutoutStarterBg>,
    cached_cp_path: Option<PathBuf>,
    cached_time_bucket: i64,
    cached_matte_mode: Option<CutoutMatteMode>,
    cached_bg_kind: Option<CutoutBgKind>,
    cached_bokeh: f32,
    cached_depth_plane: f32,
    cached_mask_fp: u64,
    cached_choke: f32,
    cached_feather: f32,
    fg_rgba: Vec<u8>,
    bg_raw_rgba: Vec<u8>,
    sub_thumb_bgra: Vec<u8>,
    bg_thumb_bgra: Vec<u8>,
    depth_opt: Option<Vec<f32>>,
    clean_plate_override: Option<Vec<u8>>,
    matte_eng: CutoutMatteEngine,
    last_matte: Option<MatteFrameOutput>,
    refined_alpha: Vec<f32>,
    pic_cache: Option<PictureLayerCache>,
    vid_bg_l0: Vec<u8>,
    vid_bg_wrap: Vec<u8>,
    vid_bg_wide: Vec<u8>,
    blur_tmp: Vec<u8>,
    vid_probe: BgLightProbe8,
    cuda_comp: Option<CudaCutoutCompositor>,
    d3d11_comp: Option<D3d11CutoutCompositor>,
    bg_uploaded: bool,
    cp_gpu_ready: bool,
    gpu_cp_active: bool,
    gpu_cp_used_unmix: bool,
    gpu_cp_face: [f32; 4],
    gpu_cp_head_off: [f32; 2],
    gpu_cp_fg_luma: f32,
    gpu_cp_wall_rgb: [f32; 3],
    gpu_cp_bnd_pct: f32,
    live_webcam: bool,
    webcam: Option<MfWebcamSession>,
    sub_mf_reader: Option<MfVideoStreamReader>,
    bg_mf_reader: Option<MfVideoStreamReader>,
    ort_loaded: bool,
    cached_cp_from_f0: bool,
    using_real_subject: bool,
    using_real_bg: bool,
    pub matte_runs: u64,
    pub plate_builds: u64,
    pub composite_runs: u64,
}

impl Default for PreviewSession {
    fn default() -> Self {
        Self::new(PREVIEW_W, PREVIEW_H)
    }
}

impl PreviewSession {
    pub fn new(w: usize, h: usize) -> Self {
        let ew = (w.max(64) / 2) * 2;
        let eh = (h.max(64) / 2) * 2;
        let cuda_comp = CudaCutoutCompositor::try_new(ew, eh, false).ok();
        let d3d11_comp = if cuda_comp.is_none() {
            D3d11CutoutCompositor::try_new(ew, eh).ok()
        } else {
            None
        };
        Self {
            w: ew,
            h: eh,
            base_w: ew,
            base_h: eh,
            cached_aspect: CutoutAspect::Landscape16x9,
            cached_sub_path: None,
            cached_bg_path: None,
            cached_starter_bg: None,
            cached_cp_path: None,
            cached_time_bucket: i64::MIN,
            cached_matte_mode: None,
            cached_bg_kind: None,
            cached_bokeh: -1.0,
            cached_depth_plane: -1.0,
            cached_mask_fp: 0,
            cached_choke: 0.0,
            cached_feather: 0.0,
            fg_rgba: Vec::new(),
            bg_raw_rgba: Vec::new(),
            sub_thumb_bgra: Vec::new(),
            bg_thumb_bgra: Vec::new(),
            depth_opt: None,
            clean_plate_override: None,
            matte_eng: CutoutMatteEngine::new_fast(CutoutMatteMode::AutoBest, false),
            last_matte: None,
            refined_alpha: Vec::new(),
            pic_cache: None,
            vid_bg_l0: Vec::new(),
            vid_bg_wrap: Vec::new(),
            vid_bg_wide: Vec::new(),
            blur_tmp: Vec::new(),
            vid_probe: BgLightProbe8::default(),
            cuda_comp,
            d3d11_comp,
            bg_uploaded: false,
            cp_gpu_ready: false,
            gpu_cp_active: false,
            gpu_cp_used_unmix: false,
            gpu_cp_face: [0.36, 0.14, 0.64, 0.48],
            gpu_cp_head_off: [0.0, 0.0],
            gpu_cp_fg_luma: 0.24,
            gpu_cp_wall_rgb: [0.62, 0.60, 0.58],
            gpu_cp_bnd_pct: 0.0,
            live_webcam: false,
            webcam: None,
            sub_mf_reader: None,
            bg_mf_reader: None,
            ort_loaded: false,
            cached_cp_from_f0: false,
            using_real_subject: false,
            using_real_bg: false,
            matte_runs: 0,
            plate_builds: 0,
            composite_runs: 0,
        }
    }

    fn preview_dims_for_aspect(&self, aspect: CutoutAspect) -> (usize, usize) {
        if self.base_w < 600 {
            return (self.base_w, self.base_h);
        }
        match aspect {
            CutoutAspect::Landscape16x9 => (PREVIEW_W, PREVIEW_H),
            CutoutAspect::Vertical9x16 => (320, 568),
            CutoutAspect::Square1x1 => (480, 480),
        }
    }

    fn ensure_aspect_dims(&mut self, aspect: CutoutAspect) {
        if self.cached_aspect == aspect {
            return;
        }
        let (nw, nh) = self.preview_dims_for_aspect(aspect);
        self.cached_aspect = aspect;
        if nw == self.w && nh == self.h {
            return;
        }
        self.w = nw;
        self.h = nh;
        self.cuda_comp = CudaCutoutCompositor::try_new(nw, nh, false).ok();
        self.d3d11_comp = if self.cuda_comp.is_none() {
            D3d11CutoutCompositor::try_new(nw, nh).ok()
        } else {
            None
        };
        self.bg_uploaded = false;
        self.cp_gpu_ready = false;
        self.gpu_cp_active = false;
        self.last_matte = None;
        self.refined_alpha.clear();
        self.fg_rgba.clear();
        self.bg_raw_rgba.clear();
        self.depth_opt = None;
        self.clean_plate_override = None;
        self.sub_mf_reader = None;
        self.bg_mf_reader = None;
        self.matte_eng.reset_temporal();
        self.cached_time_bucket = i64::MIN;
        self.cached_bg_kind = None;
        self.cached_cp_path = None;
        self.cached_cp_from_f0 = false;
    }

    /// Runs one-click AI Scene Auto-Match on the currently cached subject & background frames.
    pub fn run_auto_match(&mut self, cfg: &mut CutoutConfig) -> String {
        if self.fg_rgba.is_empty() || self.bg_raw_rgba.is_empty() || (self.last_matte.is_none() && !self.gpu_cp_active) {
            let _ = self.render_view(cfg, 0.0, 0, 0.5);
        }
        if !self.fg_rgba.is_empty() && !self.bg_raw_rgba.is_empty() {
            let alpha_opt = if self.refined_alpha.len() == self.w * self.h {
                Some(self.refined_alpha.as_slice())
            } else {
                None
            };
            auto_match_scene_settings_masked(&self.fg_rgba, alpha_opt, &self.bg_raw_rgba, self.w, self.h, cfg)
        } else {
            "Auto-Match: no frame loaded yet".to_string()
        }
    }

    /// Captures frame `0.0s` from the active subject video (or synthetic empty room in demo mode)
    /// and registers it as the active Tier-2 Clean Plate `S^3` reference.
    pub fn capture_clean_plate_from_frame0(&mut self, cfg: &CutoutConfig) -> Result<String, String> {
        let plate = if let Some(sp) = cfg.subject_path.as_ref() {
            load_video_frame_at_rgba(sp, 0.0, self.w as u32, self.h as u32)?
        } else {
            generate_synthetic_clean_plate(self.w, self.h)
        };
        self.matte_eng.set_clean_plate(&plate, self.w, self.h);
        self.clean_plate_override = Some(plate);
        self.cp_gpu_ready = false;
        self.cached_time_bucket = i64::MIN; // Force Tier C re-matte on next render
        Ok(if cfg.subject_path.is_some() {
            "Captured Clean Plate from Subject Frame 0 (CleanPlate-S3 active)".to_string()
        } else {
            "Captured Synthetic Studio Clean Plate (CleanPlate-S3 active)".to_string()
        })
    }

    /// Enables or disables live UVC webcam capture inside the preview session.
    /// Gracefully closes the session and returns `Err` if no webcam is available.
    pub fn set_live_webcam(&mut self, enable: bool) -> Result<String, String> {
        if !enable {
            self.live_webcam = false;
            self.webcam = None;
            self.matte_eng.reset_temporal();
            self.cached_time_bucket = i64::MIN;
            return Ok("Live Webcam OFF".to_string());
        }
        if self.live_webcam && self.webcam.is_some() {
            return Ok("Live Webcam active".to_string());
        }
        match MfWebcamSession::open_primary(self.w as u32, self.h as u32) {
            Ok(cam) => {
                let name = cam.camera_name().to_string();
                self.webcam = Some(cam);
                self.live_webcam = true;
                self.matte_eng.reset_temporal();
                self.cached_time_bucket = i64::MIN;
                Ok(format!("Live Webcam: {name}"))
            }
            Err(e) => {
                self.webcam = None;
                self.live_webcam = false;
                Err(e)
            }
        }
    }

    pub fn is_live_webcam(&self) -> bool {
        self.live_webcam && self.webcam.is_some()
    }

    /// Invalidates cached plates/frames so next `render_view` reloads fresh media.
    pub fn invalidate_all(&mut self) {
        self.cached_time_bucket = i64::MIN;
        self.bg_uploaded = false;
        self.cp_gpu_ready = false;
    }

    /// Renders a live preview view with 3-tier dirty-flag caching.
    /// `view_mode`: `0`=Composite, `1`=Wipe(`wipe_x`), `2`=Alpha Matte, `3`=QP-ROI Map, `4`=3L Depth.
    pub fn render_view(
        &mut self,
        cfg: &CutoutConfig,
        time_s: f64,
        view_mode: u8,
        wipe_x: f32,
    ) -> PreviewFrameResult {
        let t0 = Instant::now();
        self.ensure_aspect_dims(cfg.aspect);
        let (w, h) = (self.w, self.h);
        // Millisecond bucket preserves exact +1f/-1f stepping even for 60/120 fps clips.
        let prev_time_s = if self.cached_time_bucket == i64::MIN {
            time_s
        } else {
            self.cached_time_bucket as f64 / 1000.0
        };
        let time_bucket = (time_s.max(0.0) * 1000.0).round() as i64;
        let fi = ((time_s.max(0.0) * 25.0).round() as i64).max(0) as u32;
        if (time_s - prev_time_s).abs() > 0.15 {
            self.matte_eng.reset_temporal();
        }

        let sub_changed = self.cached_sub_path != cfg.subject_path;
        let bg_changed = self.cached_bg_path != cfg.bg_path;
        let starter_changed = self.cached_starter_bg != cfg.starter_bg;
        let cp_changed = self.cached_cp_path != cfg.clean_plate_path
            || self.cached_cp_from_f0 != cfg.clean_plate_from_frame0;
        let matte_mode_changed = self.cached_matte_mode != Some(cfg.matte_mode);
        let kind_changed = self.cached_bg_kind != Some(cfg.bg_kind);
        let time_changed = self.cached_time_bucket != time_bucket;
        let bokeh_changed = (self.cached_bokeh - cfg.optical.bg_bokeh).abs() > 0.015;
        let depth_changed = (self.cached_depth_plane - cfg.optical.depth_plane).abs() > 0.015;
        let mask_fp = mask_fingerprint(cfg);
        let mask_changed = self.cached_mask_fp != mask_fp;
        let edge_changed = (self.cached_choke - cfg.optical.edge_choke).abs() > 0.005
            || (self.cached_feather - cfg.optical.edge_feather).abs() > 0.005;

        let need_tier_c = self.live_webcam
            || (self.last_matte.is_none() && !self.gpu_cp_active)
            || sub_changed
            || bg_changed
            || starter_changed
            || cp_changed
            || matte_mode_changed
            || time_changed
            || (kind_changed && !cfg.bg_kind.is_picture());
        let need_tier_b = need_tier_c
            || kind_changed
            || bokeh_changed
            || depth_changed
            || mask_changed
            || !self.bg_uploaded;

        let tier_used: &'static str = if need_tier_c {
            "TierC-Matte"
        } else if need_tier_b {
            "TierB-Plate"
        } else {
            "TierA-Optical"
        };

        // --- TIER C: Reload matte engine / frame / clean plate ---
        if need_tier_c {
            let want_ort = cfg.subject_path.is_some()
                || self.live_webcam
                || cfg.matte_mode == CutoutMatteMode::RvmDirectMl;
            if matte_mode_changed || (want_ort && !self.ort_loaded) {
                self.matte_eng = CutoutMatteEngine::new_fast(cfg.matte_mode, want_ort);
                self.ort_loaded = want_ort;
                self.cached_matte_mode = Some(cfg.matte_mode);
                self.cp_gpu_ready = false;
                if let Some(cp) = self.clean_plate_override.as_ref() {
                    self.matte_eng.set_clean_plate(cp, w, h);
                }
            }
            if cp_changed {
                self.cp_gpu_ready = false;
                if let Some(cp_p) = cfg.clean_plate_path.as_ref() {
                    if let Ok(cp) = load_image_rgba(cp_p, w as u32, h as u32) {
                        self.matte_eng.set_clean_plate(&cp, w, h);
                        self.clean_plate_override = Some(cp);
                    }
                } else if cfg.clean_plate_from_frame0 && self.clean_plate_override.is_none() {
                    let _ = self.capture_clean_plate_from_frame0(cfg);
                } else if !cfg.clean_plate_from_frame0 {
                    self.clean_plate_override = None;
                    self.matte_eng.clear_clean_plate();
                }
                self.cached_cp_path = cfg.clean_plate_path.clone();
                self.cached_cp_from_f0 = cfg.clean_plate_from_frame0;
            }
            if sub_changed {
                self.sub_mf_reader = cfg.subject_path.as_ref().and_then(|sp| {
                    MfVideoStreamReader::open(sp, w as u32, h as u32, 0.0, None, true).ok()
                });
            }
            if bg_changed || kind_changed {
                self.bg_mf_reader = if !cfg.bg_kind.is_picture() {
                    cfg.bg_path.as_ref().and_then(|bp| {
                        MfVideoStreamReader::open(bp, w as u32, h as u32, 0.0, None, true).ok()
                    })
                } else {
                    None
                };
            }

            let prev_fg = if sub_changed || self.fg_rgba.is_empty() {
                None
            } else {
                Some(self.fg_rgba.clone())
            };

            let syn_fg = if cfg.subject_path.is_none() && !self.live_webcam {
                generate_synthetic_fg_only(w, h, fi)
            } else {
                Vec::new()
            };

            // Subject frame (live webcam, persistent MF reader fast-scrub, ffmpeg seek, or synthetic demo)
            if self.live_webcam {
                if let Some(cam) = self.webcam.as_mut() {
                    match cam.read_frame_rgba() {
                        Ok(fr) => {
                            self.fg_rgba = fr;
                            self.using_real_subject = true;
                        }
                        Err(_) => {
                            self.live_webcam = false;
                            self.webcam = None;
                            self.fg_rgba = generate_synthetic_fg_only(w, h, fi);
                            self.using_real_subject = false;
                        }
                    }
                } else {
                    self.live_webcam = false;
                    self.fg_rgba = generate_synthetic_fg_only(w, h, fi);
                    self.using_real_subject = false;
                }
            } else if let Some(sp) = cfg.subject_path.as_ref() {
                let decoded_mf = self.sub_mf_reader.as_mut().and_then(|mr| mr.seek_frame_rgba(time_s).ok());
                if let Some(rf) = decoded_mf {
                    self.fg_rgba = rf;
                    self.using_real_subject = true;
                } else if let Ok(rf) = load_video_frame_at_rgba(sp, time_s, w as u32, h as u32) {
                    self.fg_rgba = rf;
                    self.using_real_subject = true;
                } else {
                    self.fg_rgba = generate_synthetic_fg_only(w, h, fi);
                    self.using_real_subject = false;
                }
            } else {
                self.fg_rgba = syn_fg;
                self.using_real_subject = false;
                if self.clean_plate_override.is_none() && cfg.clean_plate_path.is_none() {
                    let cp = generate_synthetic_clean_plate(w, h);
                    self.matte_eng.set_clean_plate(&cp, w, h);
                    self.cp_gpu_ready = false;
                }
            }
            self.sub_thumb_bgra = rgba_to_bgra_thumb(&self.fg_rgba, w, h);

            // Background frame (starter studio, real picture cached once, real video frame, or synthetic)
            if bg_changed || starter_changed {
                self.depth_opt = None;
            }
            if bg_changed || starter_changed || !cfg.bg_kind.is_picture() || self.bg_raw_rgba.is_empty() {
                if let Some(st_bg) = cfg.starter_bg {
                    let (s_img, s_depth) = render_starter_bg(st_bg, w, h);
                    self.bg_raw_rgba = s_img;
                    self.depth_opt = Some(s_depth);
                    self.using_real_bg = true;
                } else if let Some(bp) = cfg.bg_path.as_ref() {
                    let decoded = if cfg.bg_kind.is_picture() {
                        load_image_rgba(bp, w as u32, h as u32)
                    } else if let Some(mr) = self.bg_mf_reader.as_mut() {
                        mr.seek_frame_rgba(time_s).or_else(|_| load_video_frame_at_rgba(bp, time_s, w as u32, h as u32))
                    } else {
                        load_video_frame_at_rgba(bp, time_s, w as u32, h as u32)
                    };
                    if let Ok(bimg) = decoded {
                        self.bg_raw_rgba = bimg;
                        self.using_real_bg = true;
                        if cfg.bg_kind.is_three_layer() && self.depth_opt.is_none() {
                            self.depth_opt = estimate_picture_depth_if_available(&self.bg_raw_rgba, w, h);
                        }
                    } else {
                        let (_, syn_bg, syn_depth) = generate_synthetic_cutout_pair(w, h, fi, !cfg.bg_kind.is_picture());
                        self.bg_raw_rgba = syn_bg;
                        self.depth_opt = Some(syn_depth);
                        self.using_real_bg = false;
                    }
                } else {
                    let (_, syn_bg, syn_depth) = generate_synthetic_cutout_pair(w, h, fi, !cfg.bg_kind.is_picture());
                    self.bg_raw_rgba = syn_bg;
                    self.depth_opt = if cfg.bg_kind.is_picture() { Some(syn_depth) } else { None };
                    self.using_real_bg = false;
                }
                self.bg_thumb_bgra = rgba_to_bgra_thumb(&self.bg_raw_rgba, w, h);
            } else if cfg.bg_kind.is_three_layer() && self.depth_opt.is_none() && self.using_real_bg && cfg.bg_path.is_some() {
                self.depth_opt = estimate_picture_depth_if_available(&self.bg_raw_rgba, w, h);
            }

            // v1.4 GPU Clean-Plate + Color Guided + Unmix fast path (skips CPU matting!)
            let mut did_gpu_cp = false;
            if self.matte_eng.can_use_gpu_clean_plate()
                && cfg.manual_mask.is_empty()
                && self.cuda_comp.is_some()
            {
                let cp_opt = self.matte_eng.clean_plate_slice().map(|s| s.to_vec());
                if let Some(cp_vec) = cp_opt {
                    let gain = estimate_clean_plate_gain(&self.fg_rgba, &cp_vec, w, h);
                    self.refined_alpha.resize(w * h, 0.0);
                    if let Some(cc) = self.cuda_comp.as_mut() {
                        if !self.cp_gpu_ready {
                            if cc.upload_clean_plate(&cp_vec).is_ok() {
                                self.cp_gpu_ready = true;
                            }
                        }
                        if self.cp_gpu_ready {
                            if let Ok(used_unmix) = cc.compute_clean_plate_matte_gpu_v14(
                                &self.fg_rgba,
                                gain,
                                cfg.optical.wall_spill_suppress,
                                cfg.optical.edge_choke,
                                cfg.optical.edge_feather,
                                Some(&mut self.refined_alpha),
                            ) {
                                let (fc, ho) = self.matte_eng.detect_face_and_head_only(&self.fg_rgba, w, h);
                                let (_, bp) = crate::hyper_cutout_core::compute_active_boundary_tile_mask(&self.refined_alpha, w, h);
                                let (wr, fl) = estimate_orig_room_wall_rgb(&self.fg_rgba, &self.refined_alpha, w, h);
                                self.gpu_cp_active = true;
                                self.gpu_cp_used_unmix = used_unmix;
                                self.gpu_cp_face = fc;
                                self.gpu_cp_head_off = ho;
                                self.gpu_cp_fg_luma = fl;
                                self.gpu_cp_wall_rgb = wr;
                                self.gpu_cp_bnd_pct = bp;
                                self.last_matte = None;
                                did_gpu_cp = true;
                            }
                        }
                    }
                }
            }
            if !did_gpu_cp {
                self.gpu_cp_active = false;
                self.gpu_cp_used_unmix = false;
                let out = self.matte_eng.estimate_matte(&self.fg_rgba, prev_fg.as_deref(), w, h);
                self.last_matte = Some(out);
            }
            self.matte_runs += 1;
            self.cached_sub_path = cfg.subject_path.clone();
            self.cached_bg_path = cfg.bg_path.clone();
            self.cached_starter_bg = cfg.starter_bg;
            self.cached_time_bucket = time_bucket;
        }

        // Refresh refined alpha buffer when matte, mask, choke, or feather changed
        if !self.gpu_cp_active && (need_tier_c || mask_changed || edge_changed) {
            if let Some(m) = self.last_matte.as_ref() {
                self.refined_alpha.resize(m.alpha.len(), 0.0);
                self.refined_alpha.copy_from_slice(&m.alpha);
                if cfg.optical.edge_choke.abs() > 0.005
                    || cfg.optical.edge_feather > 0.01
                    || !cfg.manual_mask.is_empty()
                {
                    apply_alpha_choke_feather_and_mask(
                        &mut self.refined_alpha,
                        w,
                        h,
                        cfg.optical.edge_choke,
                        cfg.optical.edge_feather,
                        if cfg.manual_mask.is_empty() { None } else { Some(&cfg.manual_mask) },
                    );
                }
            }
            self.cached_choke = cfg.optical.edge_choke;
            self.cached_feather = cfg.optical.edge_feather;
        } else if self.gpu_cp_active && (mask_changed || edge_changed) {
            // Manual brush (+FG/-BG) invalidates zero-stall GPU CP path so apply_alpha_choke_feather_and_mask runs cleanly.
            if !cfg.manual_mask.is_empty() {
                if let Some(cp_vec) = self.matte_eng.clean_plate_slice().map(|s| s.to_vec()) {
                    let gain = estimate_clean_plate_gain(&self.fg_rgba, &cp_vec, w, h);
                    if let Some(cc) = self.cuda_comp.as_mut() {
                        let _ = cc.compute_clean_plate_matte_gpu_v14(
                            &self.fg_rgba,
                            gain,
                            cfg.optical.wall_spill_suppress,
                            cfg.optical.edge_choke,
                            cfg.optical.edge_feather,
                            Some(&mut self.refined_alpha),
                        );
                    }
                }
                apply_alpha_choke_feather_and_mask(
                    &mut self.refined_alpha,
                    w,
                    h,
                    0.0,
                    0.0,
                    Some(&cfg.manual_mask),
                );
                self.gpu_cp_active = false;
                self.gpu_cp_used_unmix = false;
            } else if let Some(cp_vec) = self.matte_eng.clean_plate_slice().map(|s| s.to_vec()) {
                let gain = estimate_clean_plate_gain(&self.fg_rgba, &cp_vec, w, h);
                if let Some(cc) = self.cuda_comp.as_mut() {
                    if let Ok(used_unmix) = cc.compute_clean_plate_matte_gpu_v14(
                        &self.fg_rgba,
                        gain,
                        cfg.optical.wall_spill_suppress,
                        cfg.optical.edge_choke,
                        cfg.optical.edge_feather,
                        Some(&mut self.refined_alpha),
                    ) {
                        self.gpu_cp_used_unmix = used_unmix;
                    }
                }
            }
            self.cached_choke = cfg.optical.edge_choke;
            self.cached_feather = cfg.optical.edge_feather;
        }

        // --- TIER B: Rebuild 2-/3-layer background plates & upload to VRAM ---
        if need_tier_b {
            if cfg.bg_kind.is_picture() {
                let d_ref = if cfg.bg_kind.is_three_layer() { self.depth_opt.as_deref() } else { None };
                let cache = build_picture_3layer_plates_with_mask(
                    &self.bg_raw_rgba,
                    d_ref,
                    w,
                    h,
                    cfg.optical.depth_plane,
                    cfg.optical.bg_bokeh,
                    cfg.bg_kind.is_three_layer(),
                    if cfg.manual_mask.is_empty() { None } else { Some(&cfg.manual_mask) },
                );
                if let Some(cc) = self.cuda_comp.as_mut() {
                    let l2 = if cache.is_three_layer { Some(cache.layer2_fg_rgba.as_slice()) } else { None };
                    let _ = cc.upload_bg_layers_wide(
                        &cache.layer0_far_rgba,
                        &cache.layer0_wrap_tight_rgba,
                        &cache.layer0_wrap_wide_rgba,
                        l2,
                    );
                    self.bg_uploaded = true;
                } else if let Some(dc) = self.d3d11_comp.as_mut() {
                    let l2 = if cache.is_three_layer { Some(cache.layer2_fg_rgba.as_slice()) } else { None };
                    let _ = dc.upload_bg_layers_wide(
                        &cache.layer0_far_rgba,
                        &cache.layer0_wrap_tight_rgba,
                        &cache.layer0_wrap_wide_rgba,
                        l2,
                    );
                    self.bg_uploaded = true;
                }
                self.pic_cache = Some(cache);
            } else {
                let rad_scale = (w.min(h) as f32 / 1080.0).clamp(0.4, 2.5);
                let wt_r = (4.0 * rad_scale).round().max(1.0) as usize;
                let ww_r = (10.0 * rad_scale).round().max(2.0) as usize;
                self.vid_probe = analyze_bg_light_probe(&self.bg_raw_rgba, w, h);
                if cfg.optical.bg_bokeh > 0.12 {
                    let rad = (cfg.optical.bg_bokeh * 6.0 * rad_scale).round().clamp(1.0, 12.0) as usize;
                    separable_box_blur_rgba_into(&self.bg_raw_rgba, w, h, rad, &mut self.blur_tmp, &mut self.vid_bg_l0);
                } else {
                    self.vid_bg_l0.resize(self.bg_raw_rgba.len(), 0);
                    self.vid_bg_l0.copy_from_slice(&self.bg_raw_rgba);
                }
                separable_box_blur_rgba_into(&self.vid_bg_l0, w, h, wt_r, &mut self.blur_tmp, &mut self.vid_bg_wrap);
                separable_box_blur_rgba_into(&self.vid_bg_wrap, w, h, ww_r, &mut self.blur_tmp, &mut self.vid_bg_wide);
                if let Some(cc) = self.cuda_comp.as_mut() {
                    let _ = cc.upload_bg_layers_wide(&self.vid_bg_l0, &self.vid_bg_wrap, &self.vid_bg_wide, None);
                    self.bg_uploaded = true;
                } else if let Some(dc) = self.d3d11_comp.as_mut() {
                    let _ = dc.upload_bg_layers_wide(&self.vid_bg_l0, &self.vid_bg_wrap, &self.vid_bg_wide, None);
                    self.bg_uploaded = true;
                }
                self.pic_cache = None;
            }
            self.plate_builds += 1;
            self.cached_bg_kind = Some(cfg.bg_kind);
            self.cached_bokeh = cfg.optical.bg_bokeh;
            self.cached_depth_plane = cfg.optical.depth_plane;
            self.cached_mask_fp = mask_fp;
        }

        // --- TIER A: Instant optical composite (GPU CUDA PTX fast path -> CPU fallback) ---
        let matte = self.last_matte.as_ref();
        let (alpha_slice, fg_use, face0, head_off, fg_luma_mean, orig_wall_rgb, matte_tier, boundary_pct) =
            if self.gpu_cp_active {
                (
                    self.refined_alpha.as_slice(),
                    self.fg_rgba.as_slice(),
                    self.gpu_cp_face,
                    self.gpu_cp_head_off,
                    self.gpu_cp_fg_luma,
                    self.gpu_cp_wall_rgb,
                    "CleanPlate-S3-GPU14".to_string(),
                    self.gpu_cp_bnd_pct,
                )
            } else {
                match matte {
                    Some(m) => (
                        self.refined_alpha.as_slice(),
                        m.decontam_fgr.as_deref().unwrap_or(self.fg_rgba.as_slice()),
                        m.faces_norm.first().copied().unwrap_or([0.36, 0.14, 0.64, 0.48]),
                        m.head_offset,
                        m.fg_luma_mean,
                        m.orig_wall_rgb,
                        m.active_tier.to_string(),
                        m.boundary_tile_pct,
                    ),
                    None if self.refined_alpha.len() == w * h => (
                        self.refined_alpha.as_slice(),
                        self.fg_rgba.as_slice(),
                        self.gpu_cp_face,
                        self.gpu_cp_head_off,
                        self.gpu_cp_fg_luma,
                        self.gpu_cp_wall_rgb,
                        "CleanPlate-Brush".to_string(),
                        self.gpu_cp_bnd_pct,
                    ),
                    None => (
                        &[][..],
                        self.fg_rgba.as_slice(),
                        [0.36, 0.14, 0.64, 0.48],
                        [0.0, 0.0],
                        0.24,
                        [0.62, 0.60, 0.58],
                        "None".to_string(),
                        0.0,
                    ),
                }
            };

        let (qm_cached, qp_stats) = build_alpha_driven_qp_delta_map(
            alpha_slice,
            w,
            h,
            &[face0],
            cfg.codec.block_size(),
            cfg.bg_kind.is_picture(),
            cfg.optical.bg_bokeh,
        );

        let (bg0, wrap, wide, l2, probe, has_l2, l2_pct) = if let Some(pc) = self.pic_cache.as_ref() {
            (
                pc.layer0_far_rgba.as_slice(),
                pc.layer0_wrap_tight_rgba.as_slice(),
                pc.layer0_wrap_wide_rgba.as_slice(),
                pc.layer2_fg_rgba.as_slice(),
                &pc.light_probe,
                pc.is_three_layer,
                pc.l2_coverage_pct,
            )
        } else {
            (
                self.vid_bg_l0.as_slice(),
                self.vid_bg_wrap.as_slice(),
                self.vid_bg_wide.as_slice(),
                &[][..],
                &self.vid_probe,
                false,
                0.0,
            )
        };

        let key_dir = cfg.optical.key_dir_override.unwrap_or(probe.key_dir);
        let mut out_bgra = vec![0u8; w * h * 4];
        let backend: &'static str;

        let inv_sc = 1.0 / cfg.optical.subject_scale.clamp(0.45, 1.80);
        let sub_ox = cfg.optical.subject_offset_x;
        let sub_oy = cfg.optical.subject_offset_y;
        let sample_alpha_sub = |x: usize, y: usize| -> f32 {
            let nx = (x as f32 + 0.5) / (w.max(1) as f32);
            let ny = (y as f32 + 0.5) / (h.max(1) as f32);
            let snx = (nx - 0.5) * inv_sc - sub_ox + 0.5;
            let sny = (ny - 0.5) * inv_sc - sub_oy + 0.5;
            if !(0.0..1.0).contains(&snx) || !(0.0..1.0).contains(&sny) || alpha_slice.is_empty() {
                return 0.0;
            }
            let sx = ((snx * w as f32) as usize).min(w.saturating_sub(1));
            let sy = ((sny * h as f32) as usize).min(h.saturating_sub(1));
            alpha_slice.get(sy * w + sx).copied().unwrap_or(0.0)
        };

        match view_mode {
            // 2: Alpha Matte visualizer (amber highlight on active edge band, honors subject transform)
            2 => {
                for y in 0..h {
                    for x in 0..w {
                        let a = sample_alpha_sub(x, y).clamp(0.0, 1.0);
                        let p = (y * w + x) * 4;
                        let (r, g, b) = if a > 0.02 && a < 0.98 {
                            (255u8, (a * 210.0) as u8, 45u8)
                        } else {
                            let v = (a * 255.0) as u8;
                            (v, v, v)
                        };
                        out_bgra[p] = b; out_bgra[p + 1] = g; out_bgra[p + 2] = r; out_bgra[p + 3] = 255;
                    }
                }
                backend = "MatteView";
            }
            // 3: Alpha-Driven NVENC CTU QP-ROI Heatmap (reuses cached qp map, honors subject transform)
            3 => {
                let bs = cfg.codec.block_size() as usize;
                let (qm_ref, st_ref) = if sub_ox.abs() > 0.002 || sub_oy.abs() > 0.002 || (inv_sc - 1.0).abs() > 0.005 {
                    let mut xform_a = vec![0.0f32; w * h];
                    for y in 0..h {
                        for x in 0..w {
                            xform_a[y * w + x] = sample_alpha_sub(x, y);
                        }
                    }
                    build_alpha_driven_qp_delta_map(
                        &xform_a, w, h, &[face0], bs as u32, cfg.bg_kind.is_picture(), cfg.optical.bg_bokeh,
                    )
                } else {
                    (qm_cached, qp_stats.clone())
                };
                for y in 0..h {
                    for x in 0..w {
                        let bx = (x / bs).min(st_ref.blocks_w.saturating_sub(1));
                        let by = (y / bs).min(st_ref.blocks_h.saturating_sub(1));
                        let qp = qm_ref[by * st_ref.blocks_w + bx];
                        let p = (y * w + x) * 4;
                        let (r, g, b) = if qp <= -7 {
                            (239, 68, 68) // Face -7
                        } else if qp <= -6 {
                            (245, 158, 11) // Hair edge -6
                        } else if qp < 0 {
                            (52, 211, 153) // Body -4
                        } else {
                            (37, 99, 235) // BG +9/+10
                        };
                        let grid = if x % bs == 0 || y % bs == 0 { 0.50 } else { 1.0 };
                        out_bgra[p] = (b as f32 * grid) as u8;
                        out_bgra[p + 1] = (g as f32 * grid) as u8;
                        out_bgra[p + 2] = (r as f32 * grid) as u8;
                        out_bgra[p + 3] = 255;
                    }
                }
                backend = "QpMap";
            }
            // 4: 3-Layer Depth Split view (honors subject transform)
            4 => {
                for y in 0..h {
                    for x in 0..w {
                        let p = (y * w + x) * 4;
                        let a2 = if has_l2 && l2.len() >= p + 4 { l2[p + 3] as f32 / 255.0 } else { 0.0 };
                        let a1 = sample_alpha_sub(x, y);
                        let (r, g, b) = if a2 > 0.25 {
                            (52u8, 211u8, 153u8) // Layer 2 occluder (emerald)
                        } else if a1 > 0.25 {
                            (245u8, 158u8, 11u8) // Layer 1 subject (amber)
                        } else {
                            (56u8, 118u8, 218u8) // Layer 0 far plate (blue)
                        };
                        out_bgra[p] = b; out_bgra[p + 1] = g; out_bgra[p + 2] = r; out_bgra[p + 3] = 255;
                    }
                }
                backend = "DepthSplit";
            }
            // 0: Full Composite, 1: Draggable Before/After Wipe
            _ => {
                let u = CutoutCompUniforms::from_settings(
                    &cfg.optical,
                    probe,
                    face0,
                    head_off,
                    fi,
                    has_l2,
                    false,
                )
                .with_subject_stats(fg_luma_mean, orig_wall_rgb);
                let gpu_ok = if let Some(cc) = self.cuda_comp.as_ref() {
                    let comp_res = if self.gpu_cp_active {
                        cc.composite_from_dev_clean_yuv(&u, self.gpu_cp_used_unmix, true)
                    } else {
                        cc.composite_to_dev_yuv(fg_use, alpha_slice, &u, true)
                    };
                    comp_res.is_ok() && cc.download_bgra(&mut out_bgra).is_ok()
                } else {
                    false
                };
                if gpu_ok {
                    backend = "CUDA-PTX";
                } else if self
                    .d3d11_comp
                    .as_ref()
                    .map(|dc| dc.composite_to_bgra(fg_use, alpha_slice, &u, &mut out_bgra).is_ok())
                    .unwrap_or(false)
                {
                    backend = "D3D11-SM5";
                } else {
                    cutout_composite_frame_cpu_ref_wide(
                        fg_use, alpha_slice, bg0, wrap, wide, l2, w, h, &u, Some(&mut out_bgra), None,
                    );
                    backend = "CPU-Ref";
                }

                if view_mode == 1 {
                    let wx = (wipe_x.clamp(0.05, 0.95) * (w as f32)).round() as usize;
                    for y in 0..h {
                        for x in 0..wx.min(w) {
                            let p = (y * w + x) * 4;
                            out_bgra[p] = self.fg_rgba[p + 2];
                            out_bgra[p + 1] = self.fg_rgba[p + 1];
                            out_bgra[p + 2] = self.fg_rgba[p];
                            out_bgra[p + 3] = 255;
                        }
                        for dx in 0..2usize {
                            let lx = (wx + dx).min(w.saturating_sub(1));
                            let lp = (y * w + lx) * 4;
                            out_bgra[lp] = 248; out_bgra[lp + 1] = 189; out_bgra[lp + 2] = 56; out_bgra[lp + 3] = 255;
                        }
                    }
                }
            }
        }

        self.composite_runs += 1;
        PreviewFrameResult {
            width: w,
            height: h,
            bgra: out_bgra,
            subject_thumb_bgra: self.sub_thumb_bgra.clone(),
            bg_thumb_bgra: self.bg_thumb_bgra.clone(),
            render_ms: t0.elapsed().as_secs_f64() * 1000.0,
            tier_used,
            backend,
            matte_tier,
            boundary_pct,
            qp_gain_pct: qp_stats.est_bitrate_gain_pct,
            key_dir,
            l2_pct,
            using_real_subject: self.using_real_subject,
            using_real_bg: self.using_real_bg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_a_optical_drag_does_not_rematte() {
        let mut sess = PreviewSession::new(320, 180);
        let mut cfg = CutoutConfig::default();
        let r1 = sess.render_view(&cfg, 0.0, 0, 0.5);
        assert_eq!(r1.tier_used, "TierC-Matte");
        assert_eq!(sess.matte_runs, 1);

        // Adjust optical sliders -> MUST hit TierA-Optical (zero re-matting, zero plate rebuild!)
        cfg.optical.light_wrap = 0.85;
        cfg.optical.rim_relight = 0.90;
        cfg.optical.subject_offset_x = 0.14;
        cfg.optical.subject_scale = 0.85;
        let r2 = sess.render_view(&cfg, 0.0, 0, 0.5);
        assert_eq!(r2.tier_used, "TierA-Optical");
        assert_eq!(sess.matte_runs, 1);
        assert_eq!(sess.plate_builds, 1);
        assert_eq!(r2.bgra.len(), 320 * 180 * 4);
    }

    #[test]
    fn capture_clean_plate_and_wipe_view_work() {
        let mut sess = PreviewSession::new(256, 144);
        let cfg = CutoutConfig::default();
        let msg = sess.capture_clean_plate_from_frame0(&cfg).expect("capture cp");
        assert!(msg.contains("CleanPlate-S3"));
        let r = sess.render_view(&cfg, 0.0, 1, 0.45);
        assert!(r.matte_tier.starts_with("CleanPlate-S3"), "got {}", r.matte_tier);
        // Verify glowing cyan wipe bar pixel exists near x = 0.45*256
        let wx = (0.45f32 * 256.0).round() as usize;
        let lp = (72 * 256 + wx) * 4;
        assert_eq!(r.bgra[lp], 248);
        assert_eq!(r.bgra[lp + 1], 189);
        assert_eq!(r.bgra[lp + 2], 56);
    }
}

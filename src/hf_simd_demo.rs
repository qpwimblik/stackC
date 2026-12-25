//! Interactive `hyperfocal_simd_ecstatica_opt` 3D Showcase Engine (`hf_simd_demo`).
//!
//! Renders pure-analytic T-spline models (`SteamingTeapot`, `MaleUpperBody`,
//! `OrganicFractalTree`) via zero-march 4-wide SIMD ray packets + 4-wide & single-lane
//! bounding-cone culling, with live toggles for:
//! - Dual-pole `asinh` Foveal targeting (`Fovea`)
//! - 4-Wide `S^3` Glome Conformal Vision + `BalTrit64` 8x8 POPCNT matrices (`GlomeS3`)
//! - Analytic Tile & Bounding-Cone SIMD diagnostics (`ConeCull`)
//! - Live Baseline vs Week-1551 AlphaEvolve `S^3` Vision Genome comparison (`G`)

use std::fs;

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_core::ParallelPool;
use crate::ecstatica_engine::{CpuEcstaticaRenderer, TileGrid};
use crate::ecstatica_models::{ModelKind, ModelSceneState, SHOWCASE_MOODS};
use crate::hf_vision::{eval_hf_vision_frame_quality, HfFrameVisionMetrics, HfVisionConfig};
use crate::hyperfocal::write_bmp_rgba;
use crate::win_gdi_hud::{
    draw_text_rgba, fill_rect_rgba, stroke_rect_rgba, HudButton,
};

pub const DEMO_W: usize = 1280;
pub const DEMO_H: usize = 720;

pub const ACT_MODEL_TEAPOT: u8 = 1;
pub const ACT_MODEL_BODY: u8 = 2;
pub const ACT_MODEL_TREE: u8 = 3;
pub const ACT_OV_NORMAL: u8 = 4;
pub const ACT_OV_FOVEA: u8 = 5;
pub const ACT_OV_GLOME: u8 = 6;
pub const ACT_OV_CONE: u8 = 7;
pub const ACT_TOGGLE_GENOME: u8 = 8;
pub const ACT_EXPORT: u8 = 9;

pub const DEMO_TOOLBAR: [HudButton; 9] = [
    HudButton { x0: 16, y0: 48, x1: 112, y1: 78, label: "TEAPOT", action: ACT_MODEL_TEAPOT },
    HudButton { x0: 120, y0: 48, x1: 192, y1: 78, label: "BODY", action: ACT_MODEL_BODY },
    HudButton { x0: 200, y0: 48, x1: 272, y1: 78, label: "TREE", action: ACT_MODEL_TREE },
    HudButton { x0: 296, y0: 48, x1: 392, y1: 78, label: "NORMAL", action: ACT_OV_NORMAL },
    HudButton { x0: 400, y0: 48, x1: 484, y1: 78, label: "FOVEA", action: ACT_OV_FOVEA },
    HudButton { x0: 492, y0: 48, x1: 612, y1: 78, label: "GLOME S3", action: ACT_OV_GLOME },
    HudButton { x0: 620, y0: 48, x1: 692, y1: 78, label: "CONE", action: ACT_OV_CONE },
    HudButton { x0: 716, y0: 48, x1: 812, y1: 78, label: "GENOME", action: ACT_TOGGLE_GENOME },
    HudButton { x0: 820, y0: 48, x1: 916, y1: 78, label: "EXPORT", action: ACT_EXPORT },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoOverlayMode {
    Normal,
    Fovea,
    GlomeS3,
    ConeCull,
}

impl DemoOverlayMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::Fovea => "FOVEA",
            Self::GlomeS3 => "GLOME S3",
            Self::ConeCull => "CONE",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Normal => Self::Fovea,
            Self::Fovea => Self::GlomeS3,
            Self::GlomeS3 => Self::ConeCull,
            Self::ConeCull => Self::Normal,
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" | "none" => Some(Self::Normal),
            "fovea" | "dual" => Some(Self::Fovea),
            "glome" | "glome_s3" | "s3" => Some(Self::GlomeS3),
            "cone" | "cull" | "simd" => Some(Self::ConeCull),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DemoFrameSnapshot {
    pub model_name: &'static str,
    pub mood_name: &'static str,
    pub overlay_name: &'static str,
    pub opt_genome: bool,
    pub render_ms: f64,
    pub bin_ms: f64,
    pub shade_ms: f64,
    pub max_tile_ms: f64,
    pub march_steps: u32,
    pub active_tiles: u32,
    pub smooth_pct: f64,
    pub swar_bt_in: u32,
    pub swar_bt_cull: u32,
    pub vision: HfFrameVisionMetrics,
}

pub struct HfSimdDemoEngine {
    pub scene: ModelSceneState,
    cpu: CpuEcstaticaRenderer,
    grid: TileGrid,
    pub overlay: DemoOverlayMode,
    pub use_opt_genome: bool,
    pub paused: bool,
    pub status_msg: String,
    pub last_snap: Option<DemoFrameSnapshot>,
    out_rgba: Vec<u8>,
    w: usize,
    h: usize,
}

impl HfSimdDemoEngine {
    pub fn new(w: usize, h: usize, kind: ModelKind, overlay: DemoOverlayMode) -> Self {
        let mut scene = ModelSceneState::new(kind.index(), 0);
        scene.switch_model(kind);
        let mut grid = TileGrid::new(w, h);
        grid.set_volumes(&scene.plumes, &scene.motes);
        Self {
            scene,
            cpu: CpuEcstaticaRenderer::new(w, h),
            grid,
            overlay,
            use_opt_genome: true,
            paused: false,
            status_msg: "READY".to_string(),
            last_snap: None,
            out_rgba: vec![0u8; w.saturating_mul(h).saturating_mul(4)],
            w,
            h,
        }
    }

    pub fn set_model(&mut self, kind: ModelKind) {
        self.scene.switch_model(kind);
        self.status_msg = format!("MODEL {}", kind.name());
    }

    pub fn orbit_by(&mut self, dx: f32, dy: f32) {
        self.scene.yaw += dx * 0.008;
        self.scene.pitch = (self.scene.pitch + dy * 0.006).clamp(-1.15, 1.15);
    }

    pub fn zoom_by(&mut self, delta: f32) {
        self.scene.dist = (self.scene.dist * (1.0 - delta * 0.08)).clamp(1.8, 18.0);
    }

    pub fn cycle_mood(&mut self) {
        self.scene.mood_idx = (self.scene.mood_idx + 1) % SHOWCASE_MOODS.len();
        self.status_msg = format!("MOOD {}", SHOWCASE_MOODS[self.scene.mood_idx].name);
    }

    pub fn reset_view(&mut self) {
        let kind = self.scene.model;
        self.scene.switch_model(kind);
        self.status_msg = "VIEW RESET".to_string();
    }

    pub fn apply_action(&mut self, act: u8) -> bool {
        match act {
            ACT_MODEL_TEAPOT => {
                self.set_model(ModelKind::SteamingTeapot);
                false
            }
            ACT_MODEL_BODY => {
                self.set_model(ModelKind::MaleUpperBody);
                false
            }
            ACT_MODEL_TREE => {
                self.set_model(ModelKind::OrganicFractalTree);
                false
            }
            ACT_OV_NORMAL => {
                self.overlay = DemoOverlayMode::Normal;
                self.status_msg = "OVERLAY NORMAL".to_string();
                false
            }
            ACT_OV_FOVEA => {
                self.overlay = DemoOverlayMode::Fovea;
                self.status_msg = "OVERLAY FOVEA".to_string();
                false
            }
            ACT_OV_GLOME => {
                self.overlay = DemoOverlayMode::GlomeS3;
                self.status_msg = "OVERLAY GLOME S3".to_string();
                false
            }
            ACT_OV_CONE => {
                self.overlay = DemoOverlayMode::ConeCull;
                self.status_msg = "OVERLAY CONE".to_string();
                false
            }
            ACT_TOGGLE_GENOME => {
                self.use_opt_genome = !self.use_opt_genome;
                self.status_msg = if self.use_opt_genome {
                    "GENOME S3:OPT".to_string()
                } else {
                    "GENOME BASELINE".to_string()
                };
                false
            }
            ACT_EXPORT => true,
            _ => false,
        }
    }

    pub fn vision_config(&self) -> HfVisionConfig {
        if self.use_opt_genome {
            HfVisionConfig::default()
        } else {
            HfVisionConfig::from_genome(&[12.0, 0.55, 0.08, 0.35, 0.28, 0.50])
        }
    }

    pub fn render_frame(&mut self, pool: &ParallelPool, dt: f32) -> (&[u8], DemoFrameSnapshot) {
        if !self.paused {
            self.scene.step(dt.max(0.001));
        } else if self.scene.time == 0.0 {
            self.scene.step(0.02);
        }
        let cam = self.scene.camera_frame(self.w, self.h);
        let rp = self.scene.render_params(&cam);
        self.grid.set_volumes(&self.scene.plumes, &self.scene.motes);
        let stats = self.cpu.render_parallel_with_tsplines(
            pool,
            &cam,
            &self.scene.tsplines,
            &self.scene.track,
            &mut self.grid,
            &rp,
            &self.scene.lanterns,
            None,
        );
        let cfg = self.vision_config();
        let vision = eval_hf_vision_frame_quality(
            &self.cpu.rgba8,
            &self.cpu.hf_zbuf,
            self.w,
            self.h,
            &cfg,
        );
        let ts = self.cpu.last_tspline_stats;
        let smooth_pct = if ts.total_quads > 0 {
            (ts.smooth_quads as f64 / ts.total_quads as f64) * 100.0
        } else {
            0.0
        };
        let snap = DemoFrameSnapshot {
            model_name: self.scene.model.name(),
            mood_name: SHOWCASE_MOODS[self.scene.mood_idx].name,
            overlay_name: self.overlay.label(),
            opt_genome: self.use_opt_genome,
            render_ms: stats.total_ms as f64,
            bin_ms: ts.bin_ms,
            shade_ms: ts.shade_ms,
            max_tile_ms: ts.max_tile_ms,
            march_steps: ts.march_steps,
            active_tiles: ts.active_tiles,
            smooth_pct,
            swar_bt_in: ts.swar_bt_inside,
            swar_bt_cull: ts.swar_bt_culled,
            vision,
        };

        if self.out_rgba.len() != self.cpu.rgba8.len() {
            self.out_rgba.resize(self.cpu.rgba8.len(), 0);
        }
        self.out_rgba.copy_from_slice(&self.cpu.rgba8);
        self.draw_hud_and_overlays(&snap);
        self.last_snap = Some(snap.clone());
        (&self.out_rgba, snap)
    }

    pub fn export_snapshot(&mut self) -> Result<String, String> {
        let snap = self
            .last_snap
            .as_ref()
            .ok_or_else(|| "no frame rendered yet".to_string())?;
        write_bmp_rgba("HF_ECSTATICA_DEMO_FRAME.bmp", self.w, self.h, &self.out_rgba, true)
            .map_err(|e| format!("BMP export failed: {}", e))?;
        let txt = format!(
            "stackC ECSTATICA-HF SIMD + S^3 VISION DEMO SNAPSHOT\n\
             Model: {} | Mood: {} | Overlay: {} | Genome: {}\n\
             Render: {:.2} ms (bin={:.2}ms, shade={:.2}ms, tail={:.2}ms) | MarchSteps={}\n\
             Tiles: {} active | SmoothQuads={:.1}% | SwarBt={}/{}\n\
             Vision Score: {:.2} | FovealGain={:+.2} dB | SSIM={:.3} | SeamClean={:.3}\n\
             S^3 Glome: w_mean={:.3} | eq_ratio={:.2} | active_trits={}/64 | contrast={:.3}\n",
            snap.model_name,
            snap.mood_name,
            snap.overlay_name,
            if snap.opt_genome { "S^3 Tuned" } else { "Baseline" },
            snap.render_ms,
            snap.bin_ms,
            snap.shade_ms,
            snap.max_tile_ms,
            snap.march_steps,
            snap.active_tiles,
            snap.smooth_pct,
            snap.swar_bt_in,
            snap.swar_bt_cull,
            snap.vision.overall_score,
            snap.vision.foveal_gain_db,
            snap.vision.foveal_ssim,
            snap.vision.seam_free_score,
            snap.vision.signature.glome_mean_w,
            snap.vision.signature.glome_eq_ratio,
            snap.vision.signature.active_trits,
            snap.vision.glome_contrast,
        );
        if let Err(e) = fs::write("HF_ECSTATICA_DEMO_REPORT.txt", &txt) {
            self.status_msg = format!("TXT ERR: {}", e);
            return Err(format!("Report export failed: {}", e));
        }
        self.status_msg = "EXPORTED BMP+TXT".to_string();
        Ok(txt)
    }

    fn draw_hud_and_overlays(&mut self, snap: &DemoFrameSnapshot) {
        let w = self.w;
        let h = self.h;
        match self.overlay {
            DemoOverlayMode::Fovea => self.draw_fovea_overlay(snap),
            DemoOverlayMode::GlomeS3 => self.draw_glome_overlay(snap),
            DemoOverlayMode::ConeCull => self.draw_cone_overlay(snap),
            DemoOverlayMode::Normal => {}
        }

        // Top translucent header band
        fill_rect_rgba(&mut self.out_rgba, w, h, 0, 0, w as i32, 42, [10, 15, 26, 215], true);
        fill_rect_rgba(&mut self.out_rgba, w, h, 0, 41, w as i32, 43, [45, 72, 118, 230], false);
        draw_text_rgba(
            &mut self.out_rgba, w, h, 16, 13, 2, "ECSTATICA-HF SIMD + S^3 VISION",
            [241, 245, 249, 255], true, true, false,
        );
        let tag = format!(
            "{} | MARCH={}",
            trunc_ascii(&self.scene.model.name().to_ascii_uppercase(), 16),
            snap.march_steps
        );
        draw_text_rgba(
            &mut self.out_rgba, w, h, 420, 13, 2, &tag, [148, 163, 184, 255], true, true, false,
        );
        let pill_col = if snap.opt_genome {
            [16, 185, 129, 245]
        } else {
            [245, 158, 11, 245]
        };
        let pill_txt = format!("MODE: {}", snap.overlay_name);
        fill_rect_rgba(&mut self.out_rgba, w, h, 976, 6, 1264, 36, pill_col, true);
        draw_text_rgba(
            &mut self.out_rgba, w, h, 990, 13, 2, &trunc_ascii(&pill_txt, 22),
            [10, 14, 24, 255], true, false, false,
        );

        // Toolbar strip
        fill_rect_rgba(&mut self.out_rgba, w, h, 0, 43, w as i32, 84, [12, 18, 32, 190], true);
        for b in &DEMO_TOOLBAR {
            let active = (b.action == ACT_MODEL_TEAPOT && self.scene.model == ModelKind::SteamingTeapot)
                || (b.action == ACT_MODEL_BODY && self.scene.model == ModelKind::MaleUpperBody)
                || (b.action == ACT_MODEL_TREE && self.scene.model == ModelKind::OrganicFractalTree)
                || (b.action == ACT_OV_NORMAL && self.overlay == DemoOverlayMode::Normal)
                || (b.action == ACT_OV_FOVEA && self.overlay == DemoOverlayMode::Fovea)
                || (b.action == ACT_OV_GLOME && self.overlay == DemoOverlayMode::GlomeS3)
                || (b.action == ACT_OV_CONE && self.overlay == DemoOverlayMode::ConeCull)
                || (b.action == ACT_TOGGLE_GENOME && self.use_opt_genome);
            let bg = if b.action == ACT_TOGGLE_GENOME {
                if self.use_opt_genome { [16, 98, 72, 235] } else { [120, 74, 18, 235] }
            } else if active {
                [26, 92, 134, 240]
            } else {
                [22, 32, 52, 220]
            };
            let brd = if active { [56, 189, 248, 255] } else { [64, 84, 116, 235] };
            fill_rect_rgba(&mut self.out_rgba, w, h, b.x0, b.y0, b.x1, b.y1, bg, true);
            stroke_rect_rgba(&mut self.out_rgba, w, h, b.x0, b.y0, b.x1, b.y1, 1, brd, false);
            draw_text_rgba(
                &mut self.out_rgba, w, h, b.x0 + 10, b.y0 + 7, 2, b.label,
                [248, 250, 252, 255], true, true, false,
            );
        }
        fill_rect_rgba(&mut self.out_rgba, w, h, 932, 48, 1264, 78, [18, 28, 46, 220], true);
        stroke_rect_rgba(
            &mut self.out_rgba, w, h, 932, 48, 1264, 78, 1,
            if self.use_opt_genome { [52, 211, 153, 255] } else { [251, 191, 36, 255] }, false,
        );
        let gen_tag = if self.use_opt_genome {
            format!("S^3 OPT | FOV {:+.2}DB", snap.vision.foveal_gain_db)
        } else {
            format!("BASE S^3 | FOV {:+.2}DB", snap.vision.foveal_gain_db)
        };
        draw_text_rgba(
            &mut self.out_rgba, w, h, 944, 55, 2, &trunc_ascii(&gen_tag, 25),
            if self.use_opt_genome { [110, 231, 183, 255] } else { [253, 224, 71, 255] },
            true, true, false,
        );

        // Bottom telemetry bar (max 98 chars at scale=2 -> 1176px inside 1248px strip)
        fill_rect_rgba(&mut self.out_rgba, w, h, 0, h as i32 - 58, w as i32, h as i32, [10, 15, 26, 215], true);
        let l1 = format!(
            "{:.1}MS | TILES={} | SMOOTH={:.1}% | VIS={:.1} | SEAM={:.2} | XCONTR={:.2} | PAUSE={}",
            snap.render_ms,
            snap.active_tiles,
            snap.smooth_pct,
            snap.vision.overall_score,
            snap.vision.seam_free_score,
            snap.vision.glome_contrast,
            self.paused
        );
        let l2 = "DRAG:ORBIT  WHEEL:ZOOM  1-3:MODEL  V:OVERLAY  G:GENOME  M:MOOD  SPACE:PAUSE  R:RESET  E:EXPORT";
        draw_text_rgba(
            &mut self.out_rgba, w, h, 16, h as i32 - 50, 2, &trunc_ascii(&l1, 98),
            [226, 232, 240, 255], true, true, false,
        );
        draw_text_rgba(
            &mut self.out_rgba, w, h, 16, h as i32 - 25, 2, &trunc_ascii(l2, 98),
            [148, 163, 184, 255], false, true, false,
        );
    }

    fn draw_fovea_overlay(&mut self, snap: &DemoFrameSnapshot) {
        let w = self.w;
        let h = self.h;
        let dp = snap.vision.dual_pole;
        let p1x = (dp.pole1[0] * (w as f32)).round() as i32;
        let p1y = (dp.pole1[1] * (h as f32)).round() as i32;
        let p2x = (dp.pole2[0] * (w as f32)).round() as i32;
        let p2y = (dp.pole2[1] * (h as f32)).round() as i32;

        // Line between dual poles + confocal radii
        draw_line_rgba(&mut self.out_rgba, w, h, p1x, p1y, p2x, p2y, [148, 163, 184, 180]);
        for rad in [24i32, 52, 88] {
            draw_circle_rgba(&mut self.out_rgba, w, h, p1x, p1y, rad, [56, 189, 248, 255]);
        }
        draw_crosshair(&mut self.out_rgba, w, h, p1x, p1y, 16, [56, 189, 248, 255]);
        for rad in [20i32, 42] {
            draw_circle_rgba(&mut self.out_rgba, w, h, p2x, p2y, rad, [251, 191, 36, 255]);
        }
        draw_crosshair(&mut self.out_rgba, w, h, p2x, p2y, 14, [251, 191, 36, 255]);
        draw_text_rgba(&mut self.out_rgba, w, h, (p1x + 14).min(w as i32 - 60), (p1y - 18).max(90), 2, "POLE1", [56, 189, 248, 255], true, true, false);
        draw_text_rgba(&mut self.out_rgba, w, h, (p2x + 14).min(w as i32 - 60), (p2y - 18).max(90), 2, "POLE2", [251, 191, 36, 255], true, true, false);

        // Compact left telemetry card
        fill_rect_rgba(&mut self.out_rgba, w, h, 16, 94, 344, 248, [12, 18, 32, 215], true);
        stroke_rect_rgba(&mut self.out_rgba, w, h, 16, 94, 344, 248, 1, [56, 189, 248, 240], false);
        let rows = [
            "DUAL-POLE ASINH FOVEA".to_string(),
            format!("POLE1: ({:.2}, {:.2})", dp.pole1[0], dp.pole1[1]),
            format!("POLE2: ({:.2}, {:.2})", dp.pole2[0], dp.pole2[1]),
            format!("FOV PSNR: {:.1} (UNI {:.1})", snap.vision.foveal_psnr_db, snap.vision.uniform_psnr_db),
            format!("FOV GAIN: {:+.2} DB", snap.vision.foveal_gain_db),
            format!("SNAKE GAIN: {:.2}X", snap.vision.snake_locality_gain),
        ];
        for (i, line) in rows.iter().enumerate() {
            let col = if i == 0 { [56, 189, 248, 255] } else { [226, 232, 240, 255] };
            draw_text_rgba(&mut self.out_rgba, w, h, 28, 106 + (i as i32) * 22, 2, &trunc_ascii(line, 25), col, true, true, false);
        }
    }

    fn draw_glome_overlay(&mut self, snap: &DemoFrameSnapshot) {
        let w = self.w;
        let h = self.h;
        fill_rect_rgba(&mut self.out_rgba, w, h, 916, 94, 1264, 468, [12, 18, 32, 225], true);
        stroke_rect_rgba(&mut self.out_rgba, w, h, 916, 94, 1264, 468, 1, [16, 185, 129, 240], false);
        draw_text_rgba(&mut self.out_rgba, w, h, 932, 106, 2, "S^3 BALTRIT64 + SEAM8X8", [110, 231, 183, 255], true, true, false);

        draw_trit64_grid(&mut self.out_rgba, w, h, 936, 138, 17, snap.vision.signature.trit64);
        draw_trit64_grid(&mut self.out_rgba, w, h, 1106, 138, 17, snap.vision.signature.seam_trit64);

        draw_text_rgba(&mut self.out_rgba, w, h, 936, 280, 2, "S^3 8X8", [148, 163, 184, 255], false, true, false);
        draw_text_rgba(&mut self.out_rgba, w, h, 1106, 280, 2, "SEAM 8X8", [148, 163, 184, 255], false, true, false);

        let lines = [
            format!("GLOME W_MEAN: {:+.3}", snap.vision.signature.glome_mean_w),
            format!("EQ RATIO: {:.2}", snap.vision.signature.glome_eq_ratio),
            format!("ACTIVE TRITS: {}/64", snap.vision.signature.active_trits),
            format!("SEAM FREE: {:.3}", snap.vision.seam_free_score),
            format!("VISION SCORE: {:.2}", snap.vision.overall_score),
            format!("SEAM TRITS: {}/64", snap.vision.signature.seam_trit64.active_count()),
        ];
        for (i, line) in lines.iter().enumerate() {
            draw_text_rgba(
                &mut self.out_rgba, w, h, 932, 312 + (i as i32) * 23, 2, &trunc_ascii(line, 26),
                [226, 232, 240, 255], true, true, false,
            );
        }
    }

    fn draw_cone_overlay(&mut self, snap: &DemoFrameSnapshot) {
        let w = self.w;
        let h = self.h;
        fill_rect_rgba(&mut self.out_rgba, w, h, 896, 94, 1264, 340, [12, 18, 32, 225], true);
        stroke_rect_rgba(&mut self.out_rgba, w, h, 896, 94, 1264, 340, 1, [244, 114, 182, 240], false);
        draw_text_rgba(&mut self.out_rgba, w, h, 912, 106, 2, "ECSTATICA SIMD + CONE", [244, 114, 182, 255], true, true, false);

        let rows = [
            format!("MARCH STEPS: {} (ANALYTIC)", snap.march_steps),
            format!("ACTIVE TILES: {}", snap.active_tiles),
            format!("SMOOTH QUADS: {:.1}%", snap.smooth_pct),
            format!("SWAR BT: IN={} CULL={}", snap.swar_bt_in, snap.swar_bt_cull),
            format!("BIN={:.2}MS SHADE={:.2}MS", snap.bin_ms, snap.shade_ms),
            format!("TILE TAIL: {:.2}MS", snap.max_tile_ms),
            "4W+1L CONE REJECT: ON".to_string(),
        ];
        for (i, line) in rows.iter().enumerate() {
            draw_text_rgba(
                &mut self.out_rgba, w, h, 912, 138 + (i as i32) * 26, 2, &trunc_ascii(line, 27),
                [226, 232, 240, 255], true, true, false,
            );
        }
    }

    /// Runs a self-contained headless multi-model & genome benchmark across all 3 models.
    pub fn run_demo_benchmark(pool: &ParallelPool, quick: bool) -> (String, String) {
        let (rw, rh) = if quick { (320usize, 180usize) } else { (640usize, 360usize) };
        let mut out = String::new();
        let mut total_ms = 0.0_f64;
        let mut sum_delta = 0.0_f64;
        let mut all_zero_march = true;
        for &kind in &[
            ModelKind::SteamingTeapot,
            ModelKind::MaleUpperBody,
            ModelKind::OrganicFractalTree,
        ] {
            let mut eng = Self::new(rw, rh, kind, DemoOverlayMode::GlomeS3);
            eng.use_opt_genome = false;
            let (_, base) = eng.render_frame(pool, 0.02);
            eng.use_opt_genome = true;
            let (_, opt) = eng.render_frame(pool, 0.02);
            let d = opt.vision.overall_score - base.vision.overall_score;
            total_ms += opt.render_ms;
            sum_delta += d;
            if opt.march_steps != 0 {
                all_zero_march = false;
            }
            out.push_str(&format!(
                "[{}] render={:.2}ms | march={} | tiles={} | smooth={:.1}% | base_vis={:.2} -> opt_vis={:.2} ({:+.2}) | fov_gain={:+.2}dB\n",
                kind.name(),
                opt.render_ms,
                opt.march_steps,
                opt.active_tiles,
                opt.smooth_pct,
                base.vision.overall_score,
                opt.vision.overall_score,
                d,
                opt.vision.foveal_gain_db,
            ));
        }
        let compact = format!(
            "HF_SIMD_DEMO_OK|res={}x{}|threads={}|march_zero={}|ms_3models={:.2}|avg_vis_delta={:+.2}",
            rw,
            rh,
            pool.thread_count(),
            all_zero_march,
            total_ms,
            sum_delta / 3.0,
        );
        out.push_str(&compact);
        out.push('\n');
        (out, compact)
    }
}

fn draw_trit64_grid(rgba: &mut [u8], w: usize, h: usize, x0: i32, y0: i32, step: i32, bt: BalTrit64) {
    let sz = (step - 2).max(4);
    for r in 0..8usize {
        for c in 0..8usize {
            let bit = r * 8 + c;
            let t = bt.get(bit);
            let col = if t > 0 {
                [16, 185, 129, 255]
            } else if t < 0 {
                [244, 114, 182, 255]
            } else {
                [30, 41, 59, 255]
            };
            let px = x0 + (c as i32) * step;
            let py = y0 + (r as i32) * step;
            fill_rect_rgba(rgba, w, h, px, py, px + sz, py + sz, col, false);
        }
    }
}

fn set_px(rgba: &mut [u8], w: usize, h: usize, x: i32, y: i32, col: [u8; 4]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let idx = (y as usize * w + x as usize) * 4;
    if idx + 3 < rgba.len() {
        rgba[idx] = col[0];
        rgba[idx + 1] = col[1];
        rgba[idx + 2] = col[2];
        rgba[idx + 3] = 255;
    }
}

fn draw_crosshair(rgba: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    for d in -r..=r {
        set_px(rgba, w, h, cx + d, cy, col);
        set_px(rgba, w, h, cx, cy + d, col);
    }
}

fn draw_circle_rgba(rgba: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    let steps = (r.max(4) * 6).min(360);
    for s in 0..steps {
        let a = (s as f32) * (std::f32::consts::TAU / steps as f32);
        let px = cx + (a.cos() * r as f32).round() as i32;
        let py = cy + (a.sin() * r as f32).round() as i32;
        set_px(rgba, w, h, px, py, col);
    }
}

fn draw_line_rgba(rgba: &mut [u8], w: usize, h: usize, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let steps = (dx.abs().max(dy.abs()) as i32).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = x0 + (dx * t).round() as i32;
        let y = y0 + (dy * t).round() as i32;
        set_px(rgba, w, h, x, y, col);
    }
}

fn trunc_ascii(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_demo_renders_all_three_models_and_overlays() {
        let pool = ParallelPool::new(Some(4));
        let mut eng = HfSimdDemoEngine::new(160, 90, ModelKind::SteamingTeapot, DemoOverlayMode::Fovea);
        for (kind, ov) in [
            (ModelKind::SteamingTeapot, DemoOverlayMode::Fovea),
            (ModelKind::MaleUpperBody, DemoOverlayMode::GlomeS3),
            (ModelKind::OrganicFractalTree, DemoOverlayMode::ConeCull),
        ] {
            eng.set_model(kind);
            eng.overlay = ov;
            let (px, snap) = eng.render_frame(&pool, 0.02);
            assert_eq!(px.len(), 160 * 90 * 4);
            assert_eq!(snap.march_steps, 0);
            assert!(snap.active_tiles > 0);
            assert!(px.iter().any(|&b| b > 24));
        }
    }

    #[test]
    fn test_simd_demo_s3_genome_toggle_updates_metrics() {
        let pool = ParallelPool::new(Some(4));
        let mut eng = HfSimdDemoEngine::new(160, 90, ModelKind::SteamingTeapot, DemoOverlayMode::GlomeS3);
        eng.paused = true;
        eng.use_opt_genome = false;
        let (_, base) = eng.render_frame(&pool, 0.0);
        assert!(!base.opt_genome);
        assert!(eng.apply_action(ACT_TOGGLE_GENOME) == false);
        let (_, opt) = eng.render_frame(&pool, 0.0);
        assert!(opt.opt_genome);
        assert_ne!(base.vision.signature.trit64, opt.vision.signature.trit64);
    }
}

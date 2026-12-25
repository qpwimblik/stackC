//! EcstaticaHF Pure Closed-Form Analytic Hyper-Focal T-Spline Showcase (`src/ecstatica_models.rs`).
//!
//! Zero triangles (`active_tris() == 0`), zero ellipsoids (`active_ellipsoids() == 0`),
//! zero ray marching (`active_march_steps() == 0`): every surface in all 3 switchable
//! showcase scenes is sculpted natively from closed-form analytic `HfTSplineSoA`
//! primitives (`SweptTube`, `RevolutionLathe`, `SurfaceSheet`, `BicubicPatch`), tile-binned via
//! `TSplineTileGrid`, fused organically via `smin_hf` joints, and shaded with Full
//! Hyper-Focal Lighting, depth-occluded volumetric pollen/steam, and 3D fireworks:
//! 0. `MaleUpperBody`: Classical sculpted male bust-to-waist, tailored blazer, hands & flowing Marschner hair
//! 1. `OrganicFractalTree`: Buttress roots, fluted oak bark trunk, fractal boughs & sunlit oak leaf canopy
//! 2. `SteamingTeapot`: Celadon porcelain Utah teapot, simmering lid, brass trims, teacup, bamboo & rising steam

use std::time::Instant;

use crate::ecstatica_engine::{
    add3, dot3, fast_sin, mul3, norm3, sub3, CameraFrame, EllipsoidSoA, ExhaustPlume,
    HfImplicitPass, HfTSplineSoA, LanternLight, RenderParams, TrackSpline, VolParticulate,
    MAX_ELLIPSOIDS,
};
use crate::ecstatica_model_human::build_male_upper_body_tsplines;
use crate::ecstatica_model_nature::{build_organic_fractal_tree_tsplines, build_steaming_teapot_tsplines};
use crate::ecstatica_scene_common::{
    apply_orbit_reset, build_showcase_render_params, compute_orbit_camera_frame, screen_ray_dir,
    update_hover_cursor, HoverCursorSpec, ShowcaseRenderSpec,
};
use crate::hf_particulate::{
    FieldController, FieldControllerKind, FieldDiagnostics, HfParticulateField, StrandSoA,
    StrandStepStats,
};
use crate::hf_voice_audio::{synth_klatt_lf_wav, SpeechRig};
use crate::hyperfocal::{
    hf_anim_focus_ease_f32, hf_asinh_fast_f32, hf_ballistic_drag_pos, hf_cantilever_sway_f32,
    smoothstep_f64,
};

/// Switchable 3D hero models supported by the EcstaticaHF viewer.
#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModelKind {
    MaleUpperBody = 0,
    OrganicFractalTree = 1,
    SteamingTeapot = 2,
}

impl ModelKind {
    pub const COUNT: usize = 3;

    pub fn from_index(idx: usize) -> Self {
        [Self::MaleUpperBody, Self::OrganicFractalTree, Self::SteamingTeapot][idx % Self::COUNT]
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::MaleUpperBody => "Male Upper Body",
            Self::OrganicFractalTree => "Organic Fractal Tree",
            Self::SteamingTeapot => "Steaming Teapot",
        }
    }

    pub fn slug(self) -> &'static str {
        ["male_body", "fractal_tree", "steaming_teapot"][self as usize]
    }
}

pub const MODEL_NAMES: [&str; 3] = [
    "Male Upper Body",
    "Organic Fractal Tree",
    "Steaming Teapot",
];

#[derive(Clone, Copy)]
pub struct ShowcaseMood {
    pub name: &'static str,
    pub sun_dir: [f32; 3],
    pub sun_col: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sun_glow_col: [f32; 3],
    pub fog_col: [f32; 3],
    pub water_shallow: [f32; 3],
    pub water_deep: [f32; 3],
    pub star_intensity: f32,
    pub fog_density: f32,
    pub mist_shafts: f32,
    pub exposure: f32,
}

pub const SHOWCASE_MOODS: [ShowcaseMood; 3] = [
    ShowcaseMood {
        name: "Morning Mist",
        sun_dir: [0.56, 0.44, 0.70],
        sun_col: [1.75, 1.52, 1.28],
        sky_zenith: [0.16, 0.38, 0.76],
        sky_horizon: [0.64, 0.75, 0.86],
        sun_glow_col: [1.28, 1.08, 0.82],
        fog_col: [0.56, 0.68, 0.78],
        water_shallow: [0.07, 0.24, 0.32],
        water_deep: [0.02, 0.09, 0.17],
        star_intensity: 0.0,
        fog_density: 0.0020,
        mist_shafts: 0.22,
        exposure: 1.00,
    },
    ShowcaseMood {
        name: "Golden Sanctuary",
        sun_dir: [-0.62, 0.28, 0.73],
        sun_col: [2.05, 1.48, 0.96],
        sky_zenith: [0.26, 0.38, 0.68],
        sky_horizon: [0.96, 0.74, 0.52],
        sun_glow_col: [1.65, 1.10, 0.62],
        fog_col: [0.84, 0.68, 0.55],
        water_shallow: [0.20, 0.52, 0.56],
        water_deep: [0.07, 0.19, 0.28],
        star_intensity: 0.0,
        fog_density: 0.0024,
        mist_shafts: 0.32,
        exposure: 1.02,
    },
    ShowcaseMood {
        name: "Moonlit Studio",
        sun_dir: [0.44, 0.52, 0.73],
        sun_col: [1.15, 1.38, 1.95],
        sky_zenith: [0.04, 0.08, 0.20],
        sky_horizon: [0.16, 0.28, 0.48],
        sun_glow_col: [0.75, 1.02, 1.55],
        fog_col: [0.12, 0.20, 0.34],
        water_shallow: [0.10, 0.34, 0.48],
        water_deep: [0.03, 0.11, 0.22],
        star_intensity: 1.0,
        fog_density: 0.0022,
        mist_shafts: 0.20,
        exposure: 1.18,
    },
];

/// Interactive multi-stage 3D firework shell triggered by RMB / F key.
#[derive(Clone, Copy)]
pub struct FireworkShell {
    pub launch_pos: [f32; 3],
    pub burst_pos: [f32; 3],
    pub spawn_time: f32,
    pub fuse_dur: f32,
    pub total_dur: f32,
    pub pattern: u8,
    pub seed: f32,
    pub primary_col: [f32; 3],
    pub secondary_col: [f32; 3],
}

/// Detached fluttering oak leaf / pollen burst spawned where mouse hover touches the canopy.
#[derive(Clone, Copy)]
pub struct ShakenLeaf {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub col: [f32; 3],
    pub age: f32,
    pub life: f32,
    pub seed: f32,
}

const FW_PALETTES: [([f32; 3], [f32; 3]); 4] = [
    ([1.00, 0.78, 0.14], [1.00, 0.12, 0.18]),
    ([0.12, 0.82, 1.00], [0.62, 0.20, 1.00]),
    ([0.16, 1.00, 0.34], [1.00, 0.72, 0.12]),
    ([1.00, 0.18, 0.76], [0.16, 0.96, 0.88]),
];

/// Pure Closed-Form Analytic Hyper-Focal T-Spline scene, lighting, hover breeze, fireworks & volumetric state.
/// Zero triangles, zero ellipsoids, zero ray-marching steps.
pub struct ModelSceneState {
    pub model: ModelKind,
    pub mood_idx: usize,
    pub time: f32,
    pub auto_orbit: bool,
    pub hud_visible: bool,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub target_base: [f32; 3],
    pub hover_world: [f32; 3],
    pub hover_vel: [f32; 3],
    pub hover_strength: f32,
    pub hover_active: bool,
    pub fireworks: Vec<FireworkShell>,
    pub shaken_leaves: Vec<ShakenLeaf>,
    fw_seq: u32,
    pub tsplines: HfTSplineSoA,
    pub soa: EllipsoidSoA,
    pub track: TrackSpline,
    pub lanterns: Vec<LanternLight>,
    pub plumes: Vec<ExhaustPlume>,
    pub motes: Vec<VolParticulate>,
    pub particulate_field: HfParticulateField,
    pub field_controllers: Vec<FieldController>,
    pub last_field_diag: FieldDiagnostics,
    pub strands: StrandSoA,
    pub last_strand_stats: StrandStepStats,
    pub speech: SpeechRig,
    speech_wav_cache: Option<(Vec<u8>, Vec<f32>)>,
    pub last_anim_us: f32,
}

fn build_model_field_controllers(model: ModelKind, time: f32) -> Vec<FieldController> {
    let sway = fast_sin(time * 1.15);
    match model {
        ModelKind::MaleUpperBody => vec![
            FieldController {
                pos: [0.0, 3.65, -0.18],
                dir: norm3([0.42 + 0.18 * sway, -0.22, -0.88]),
                radius: 2.2,
                strength: 2.6,
                freq: 1.4,
                density_emit: 0.72,
                ecc: 1.15,
                focus: 1.35,
                kind: FieldControllerKind::HairComb,
            },
            FieldController {
                pos: [0.25, 2.95, 0.25],
                dir: [0.0, 1.0, 0.0],
                radius: 3.4,
                strength: 1.35,
                freq: 1.4,
                density_emit: 0.45,
                ecc: 1.15,
                focus: 1.35,
                kind: FieldControllerKind::CurlTurbulence,
            },
        ],
        ModelKind::OrganicFractalTree => vec![
            FieldController {
                pos: [0.0, 4.4, 0.0],
                dir: [0.18 * sway, 1.0, 0.12],
                radius: 5.2,
                strength: 2.8,
                freq: 0.9,
                density_emit: 0.82,
                ecc: 1.15,
                focus: 1.25,
                kind: FieldControllerKind::Vortex,
            },
            FieldController {
                pos: [0.0, 2.2, 0.0],
                dir: [0.0, 1.0, 0.0],
                radius: 4.8,
                strength: 1.9,
                freq: 1.1,
                density_emit: 0.65,
                ecc: 1.15,
                focus: 1.25,
                kind: FieldControllerKind::JetStream,
            },
            FieldController {
                pos: [0.0, 0.25, 0.0],
                dir: [0.0, 1.0, 0.0],
                radius: 5.0,
                strength: 3.2,
                freq: 0.0,
                density_emit: 0.0,
                ecc: 1.15,
                focus: 1.25,
                kind: FieldControllerKind::BoundaryDeflector,
            },
        ],
        ModelKind::SteamingTeapot => vec![
            FieldController {
                pos: [2.15, 2.67, 0.0],
                dir: norm3([0.24 + 0.08 * sway, 0.96, 0.05]),
                radius: 2.1,
                strength: 3.8,
                freq: 1.2,
                density_emit: 1.15,
                ecc: 1.15,
                focus: 1.32,
                kind: FieldControllerKind::ConvergingNozzle,
            },
            FieldController {
                pos: [2.15, 3.65, 0.0],
                dir: [0.0, 1.0, 0.0],
                radius: 3.2,
                strength: 2.2,
                freq: 1.3,
                density_emit: 0.68,
                ecc: 1.15,
                focus: 1.32,
                kind: FieldControllerKind::JetStream,
            },
        ],
    }
}

fn build_model_strands(model: ModelKind) -> StrandSoA {
    match model {
        ModelKind::MaleUpperBody => StrandSoA::spawn_coat(12, 5, [0.0, 2.54, -0.05], 0.125, 0.026, 11),
        ModelKind::OrganicFractalTree => StrandSoA::spawn_coat(16, 5, [0.0, 0.25, 0.0], 1.45, 0.095, 29),
        ModelKind::SteamingTeapot => StrandSoA::spawn_coat(12, 6, [2.15, 2.72, 0.0], 0.08, 0.11, 47),
    }
}

impl ModelSceneState {
    pub fn new(model_idx: usize, mood_idx: usize) -> Self {
        let model = ModelKind::from_index(model_idx);
        let field_controllers = build_model_field_controllers(model, 0.0);
        let center = match model {
            ModelKind::MaleUpperBody => [0.0, 2.6, 0.0],
            ModelKind::OrganicFractalTree => [0.0, 3.4, 0.0],
            ModelKind::SteamingTeapot => [0.5, 2.2, 0.0],
        };
        let mut particulate_field = HfParticulateField::new(center, [8.0, 7.0, 8.0], 8, 6, 8, 1.15, 1.32);
        let last_field_diag = particulate_field.update_from_controllers(&field_controllers, 0.0, 2, 0.14);
        let mut strands = build_model_strands(model);
        let last_strand_stats = strands.step_serial(&particulate_field, &[], 0.016, 0.32, 0.55, 2);
        let mut st = Self {
            model,
            mood_idx: mood_idx % SHOWCASE_MOODS.len(),
            time: 0.0,
            auto_orbit: false,
            hud_visible: true,
            yaw: 0.24,
            pitch: 0.08,
            dist: 5.5,
            pan_x: 0.0,
            pan_y: 0.0,
            target_base: [0.0, 2.35, 0.0],
            hover_world: [0.0, 3.6, 0.0],
            hover_vel: [0.0; 3],
            hover_strength: 0.0,
            hover_active: false,
            fireworks: Vec::with_capacity(6),
            shaken_leaves: Vec::with_capacity(16),
            fw_seq: 0,
            tsplines: HfTSplineSoA::with_capacity(480),
            soa: EllipsoidSoA::with_capacity(MAX_ELLIPSOIDS),
            track: TrackSpline::empty(),
            lanterns: Vec::with_capacity(14),
            plumes: Vec::new(),
            motes: Vec::with_capacity(128),
            particulate_field,
            field_controllers,
            last_field_diag,
            strands,
            last_strand_stats,
            speech: SpeechRig::new(),
            speech_wav_cache: None,
            last_anim_us: 0.0,
        };
        st.reset_camera();
        st.rebuild_scene();
        st
    }

    pub fn switch_model(&mut self, model: ModelKind) {
        if self.model != model {
            self.model = model;
            self.speech.stop();
            self.fireworks.clear();
            self.shaken_leaves.clear();
            self.hover_strength = 0.0;
            self.hover_active = false;
            self.field_controllers = build_model_field_controllers(model, self.time);
            let center = match model {
                ModelKind::MaleUpperBody => [0.0, 2.6, 0.0],
                ModelKind::OrganicFractalTree => [0.0, 3.4, 0.0],
                ModelKind::SteamingTeapot => [0.5, 2.2, 0.0],
            };
            self.particulate_field.recenter(center);
            self.last_field_diag =
                self.particulate_field.update_from_controllers(&self.field_controllers, self.time, 2, 0.14);
            self.strands = build_model_strands(model);
            self.last_strand_stats = self.strands.step_serial(&self.particulate_field, &[], 0.016, 0.32, 0.55, 2);
            self.reset_camera();
            self.rebuild_scene();
        }
    }

    pub fn active_firework_count(&self) -> usize {
        self.fireworks.len()
    }

    /// Zero triangles â€” rendered natively via Closed-Form Analytic Hyper-Focal T-Splines.
    pub fn active_tris(&self) -> usize {
        0
    }

    /// Zero ellipsoids â€” all scene geometry uses Hyper-Focal T-Spline surfaces.
    pub fn active_ellipsoids(&self) -> usize {
        0
    }

    /// Zero ray-marching steps â€” every primitive uses O(1) closed-form analytic intersections.
    pub fn active_march_steps(&self) -> usize {
        0
    }

    pub fn active_tsplines(&self) -> usize {
        self.tsplines.count
    }

    pub fn last_anim_us(&self) -> f32 {
        self.last_anim_us
    }

    fn ray_from_screen(norm_x: f32, norm_y: f32, cam: &CameraFrame) -> [f32; 3] {
        screen_ray_dir(norm_x, norm_y, cam)
    }

    /// Updates cursor hover breeze, interactive canopy parting, and shaken leaves.
    pub fn on_mouse_hover(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame, dt: f32) {
        self.handle_model_mouse_hover(norm_x, norm_y, cam, dt);
    }

    fn handle_model_mouse_hover(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame, dt: f32) {
        let next_pos = update_hover_cursor(
            norm_x,
            norm_y,
            cam,
            dt,
            HoverCursorSpec {
                target_pos: self.target_base,
                min_denom: 0.25,
                min_depth: 2.0,
                t_min: 1.5,
                t_max: 28.0,
                max_speed: 16.0,
                boost_max: 2.2,
                min_floor_strength: 0.95,
                strength_gain: 0.45,
                max_strength: 2.4,
                init_vel: [0.4, 0.25, 0.0],
                init_strength: 1.15,
            },
            &mut self.hover_active,
            &mut self.hover_world,
            &mut self.hover_vel,
            &mut self.hover_strength,
        );

        if self.model == ModelKind::OrganicFractalTree && next_pos[1] > 2.2 && next_pos[1] < 7.6 {
            let spd2 = dot3(self.hover_vel, self.hover_vel);
            if spd2 > 0.35 && self.shaken_leaves.len() < 16 {
                let s = self.fw_seq as f32 * 1.731 + self.time * 4.3;
                self.fw_seq = self.fw_seq.wrapping_add(1);
                let col = if (self.fw_seq & 1) == 0 {
                    [0.92, 0.78, 0.22]
                } else {
                    [0.36, 0.76, 0.22]
                };
                self.shaken_leaves.push(ShakenLeaf {
                    pos: [
                        next_pos[0] + fast_sin(s) * 0.38,
                        next_pos[1] + (fast_sin(s * 1.7) * 0.25),
                        next_pos[2] + (s * 1.3).cos() * 0.35,
                    ],
                    vel: [
                        self.hover_vel[0] * 0.32 + fast_sin(s * 2.1) * 0.75,
                        0.45 + (fast_sin(s * 3.1).abs()) * 0.65,
                        self.hover_vel[2] * 0.32 + (s * 2.7).cos() * 0.75,
                    ],
                    col,
                    age: 0.0,
                    life: 2.2,
                    seed: s,
                });
            }
        }
        self.rebuild_scene();
    }

    pub fn trigger_firework_at_screen(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame) {
        let rd = Self::ray_from_screen(norm_x, norm_y, cam);
        let denom = dot3(rd, cam.fwd).max(0.25);
        let tgt_depth = dot3(sub3(self.target_base, cam.eye), cam.fwd).max(2.0);
        let t_fw = (tgt_depth / denom + 1.4).clamp(2.5, 24.0);
        let mut burst = add3(cam.eye, mul3(rd, t_fw));
        let y_floor = if self.model == ModelKind::OrganicFractalTree { 3.6 } else { 2.6 };
        burst[1] = burst[1].clamp(y_floor, 11.5);
        self.trigger_firework_at_world(burst);
    }

    pub fn trigger_firework_at_world(&mut self, burst_pos: [f32; 3]) {
        if self.fireworks.len() >= 6 {
            self.fireworks.remove(0);
        }
        let seq = self.fw_seq;
        self.fw_seq = self.fw_seq.wrapping_add(1);
        let pal = FW_PALETTES[(seq as usize) % FW_PALETTES.len()];
        let pattern = (seq % 4) as u8;
        let launch_pos = [
            burst_pos[0] * 0.45,
            if self.model == ModelKind::OrganicFractalTree { 0.85 } else { 1.15 },
            burst_pos[2] * 0.45 - 0.8,
        ];
        self.fireworks.push(FireworkShell {
            launch_pos,
            burst_pos,
            spawn_time: self.time,
            fuse_dur: 0.24,
            total_dur: 2.45,
            pattern,
            seed: (seq as f32) * 3.17 + self.time * 0.71,
            primary_col: pal.0,
            secondary_col: pal.1,
        });
        self.update_model_lights_and_volumes();
    }

    pub fn spawn_demo_fireworks(&mut self) {
        self.fireworks.clear();
        let pal0 = FW_PALETTES[0];
        let pal1 = FW_PALETTES[1];
        let pal2 = FW_PALETTES[2];
        self.fireworks.push(FireworkShell {
            launch_pos: [-1.4, 0.9, -1.0],
            burst_pos: [-2.85, 7.10, -1.65],
            spawn_time: 0.05,
            fuse_dur: 0.16,
            total_dur: 2.60,
            pattern: 0,
            seed: 1.7,
            primary_col: pal0.0,
            secondary_col: pal0.1,
        });
        self.fireworks.push(FireworkShell {
            launch_pos: [1.5, 0.9, -0.8],
            burst_pos: [3.20, 6.75, -1.25],
            spawn_time: 0.12,
            fuse_dur: 0.16,
            total_dur: 2.60,
            pattern: 2,
            seed: 5.3,
            primary_col: pal1.0,
            secondary_col: pal1.1,
        });
        self.fireworks.push(FireworkShell {
            launch_pos: [0.1, 0.9, -1.2],
            burst_pos: [0.25, 7.65, -2.15],
            spawn_time: 0.18,
            fuse_dur: 0.16,
            total_dur: 2.60,
            pattern: 1,
            seed: 3.1,
            primary_col: pal2.0,
            secondary_col: pal2.1,
        });
        self.update_model_lights_and_volumes();
    }

    pub fn next_model(&mut self) {
        self.switch_model(ModelKind::from_index(self.model.index() + 1));
    }

    pub fn prev_model(&mut self) {
        self.switch_model(ModelKind::from_index(self.model.index() + ModelKind::COUNT - 1));
    }

    pub fn reset_camera(&mut self) {
        self.reset_model_camera();
    }

    fn reset_model_camera(&mut self) {
        let pose = match self.model {
            ModelKind::MaleUpperBody => ([0.0, 2.02, 0.0], 0.22, 0.05, 3.55),
            ModelKind::OrganicFractalTree => ([0.0, 3.45, 0.0], 0.30, 0.08, 12.6),
            ModelKind::SteamingTeapot => ([0.16, 1.96, 0.06], 0.20, 0.16, 4.95),
        };
        apply_orbit_reset(&mut self.pan_x, &mut self.pan_y, &mut self.target_base, &mut self.yaw, &mut self.pitch, &mut self.dist, pose);
    }

    pub fn implicit_pass(&self) -> HfImplicitPass {
        let (bound_center, bound_radius) = match self.model {
            ModelKind::MaleUpperBody => ([0.0, 1.55, 0.05], 1.98),
            ModelKind::OrganicFractalTree => ([0.0, 3.20, 0.0], 6.10),
            ModelKind::SteamingTeapot => ([0.15, 1.85, -0.15], 4.65),
        };
        HfImplicitPass {
            scene_kind: self.model.index() as u8,
            time: self.time,
            bound_center,
            bound_radius,
            hover_world: self.hover_world,
            hover_vel: self.hover_vel,
            hover_strength: self.hover_strength,
        }
    }

    pub fn trigger_speech(&mut self) -> Vec<u8> {
        let (wav, env) = if let Some((ref w, ref e)) = self.speech_wav_cache {
            (w.clone(), e.clone())
        } else {
            let pair = synth_klatt_lf_wav(32, 32, 1.15, 1.35, 0);
            self.speech_wav_cache = Some(pair.clone());
            pair
        };
        self.speech.trigger(env);
        self.rebuild_scene();
        wav
    }

    pub fn step(&mut self, dt: f32) {
        let dt_c = dt.clamp(0.0, 0.05);
        self.time += dt_c;
        self.speech.step(dt_c as f64, self.time as f64);
        if self.auto_orbit {
            self.yaw += dt_c * 0.38;
        }
        if self.hover_strength > 0.001 {
            self.hover_strength = (self.hover_strength - dt_c * 1.15).max(0.0);
            if self.hover_strength <= 0.005 {
                self.hover_active = false;
            }
        }
        let wind_x = 0.45 * hf_cantilever_sway_f32(0.75, fast_sin(self.time * 1.1), 1.25);
        for leaf in &mut self.shaken_leaves {
            leaf.age += dt_c;
            leaf.vel[0] += wind_x * dt_c;
            leaf.vel[1] -= 0.72 * dt_c;
            leaf.pos[0] += leaf.vel[0] * dt_c;
            leaf.pos[1] += leaf.vel[1] * dt_c;
            leaf.pos[2] += leaf.vel[2] * dt_c;
        }
        self.shaken_leaves.retain(|l| l.age < l.life && l.pos[1] > 0.4);
        let cur_t = self.time;
        self.fireworks.retain(|fw| cur_t >= fw.spawn_time - 0.1 && (cur_t - fw.spawn_time) < fw.total_dur);
        self.field_controllers = build_model_field_controllers(self.model, self.time);
        self.last_field_diag =
            self.particulate_field.update_from_controllers(&self.field_controllers, self.time, 2, 0.14);
        self.last_strand_stats =
            self.strands.step_serial(&self.particulate_field, &[], dt_c.max(0.008), 0.32, 0.55, 2);
        self.rebuild_scene();
    }

    pub fn camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        self.build_model_camera_frame(w, h)
    }

    fn build_model_camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        let focus_k = hf_anim_focus_ease_f32(
            self.hover_strength.clamp(0.0, 1.0),
            1.30,
            1.0 / hf_asinh_fast_f32(1.30).max(1e-4),
        );
        compute_orbit_camera_frame(
            self.target_base,
            self.pan_x,
            self.pan_y,
            self.yaw,
            self.pitch,
            self.dist,
            -0.55,
            1.15,
            0.6,
            0.75,
            46.0 - focus_k * 1.4,
            w,
            h,
        )
    }

    pub fn render_params(&self, _cam: &CameraFrame) -> RenderParams {
        self.build_model_render_params()
    }

    fn build_model_render_params(&self) -> RenderParams {
        let mood_id = self.mood_idx % SHOWCASE_MOODS.len();
        let m = &SHOWCASE_MOODS[mood_id];
        let focus = match self.model {
            ModelKind::MaleUpperBody => 1.35,
            ModelKind::OrganicFractalTree => 1.25,
            ModelKind::SteamingTeapot => 1.32,
        };
        build_showcase_render_params(ShowcaseRenderSpec {
            mood_id,
            sun_dir: m.sun_dir,
            sun_col: m.sun_col,
            sky_zenith: m.sky_zenith,
            sky_horizon: m.sky_horizon,
            sun_glow_col: m.sun_glow_col,
            fog_col: m.fog_col,
            water_shallow: m.water_shallow,
            water_deep: m.water_deep,
            star_intensity: m.star_intensity,
            fog_density: m.fog_density,
            mist_shafts: m.mist_shafts,
            ecc: 1.15,
            focus,
            smin_scale: 1.0,
            focal_dist: self.dist,
            aperture_fstop: 6.4,
            dof_strength: 0.11,
            bloom_strength: 0.28,
            exposure: m.exposure,
            time: self.time,
            kart_pos: [0.0, 2.0, 0.0],
            harmony_pulse: 0.0,
            showcase_env: (self.model.index() as u8) + 1,
        })
    }

    pub fn rebuild_scene(&mut self) {
        self.rebuild_model_scene();
    }

    fn rebuild_model_scene(&mut self) {
        let t0 = Instant::now();
        self.soa.clear();
        self.tsplines.clear();
        match self.model {
            ModelKind::MaleUpperBody => build_male_upper_body_tsplines(
                &mut self.tsplines,
                self.time,
                self.hover_world,
                self.hover_strength,
                self.speech.speech_uniform[0],
                self.speech.speech_uniform[1],
                self.speech.express_uniform[0],
            ),
            ModelKind::OrganicFractalTree => build_organic_fractal_tree_tsplines(
                &mut self.tsplines,
                self.time,
                self.hover_world,
                self.hover_vel,
                self.hover_strength,
            ),
            ModelKind::SteamingTeapot => build_steaming_teapot_tsplines(&mut self.tsplines, self.time),
        }
        self.last_anim_us = t0.elapsed().as_secs_f64() as f32 * 1_000_000.0;
        self.update_model_lights_and_volumes();
    }

    fn update_model_lights_and_volumes(&mut self) {
        self.lanterns.clear();
        self.plumes.clear();
        self.motes.clear();
        let t = self.time;

        match self.model {
            ModelKind::MaleUpperBody => self.update_male_body_volumetrics(t),
            ModelKind::OrganicFractalTree => self.update_fractal_tree_volumetrics(t),
            ModelKind::SteamingTeapot => self.update_teapot_volumetrics(t),
        }

        self.append_firework_volumetrics(t);
    }

    fn update_male_body_volumetrics(&mut self, t: f32) {
        let sun_pulse = 1.0 + 0.045 * fast_sin(t * 0.85);
        self.lanterns.push(LanternLight {
            pos: [2.65, 4.25, 3.05],
            radius: 12.5,
            col: [1.0, 0.87, 0.68],
            intensity: 1.24 * sun_pulse,
        });
        self.lanterns.push(LanternLight {
            pos: [-3.10, 3.15, 2.55],
            radius: 11.0,
            col: [0.58, 0.78, 1.0],
            intensity: 0.64,
        });
        self.lanterns.push(LanternLight {
            pos: [-0.35, 4.15, -2.65],
            radius: 11.0,
            col: [1.0, 0.84, 0.56],
            intensity: 0.94 * sun_pulse,
        });
        for di in 0..20 {
            let df = di as f32;
            let ph = df * 2.3999632 + t * 0.28;
            let dx = (df * 1.73 + 0.4).sin() * 2.25 + fast_sin(t * 0.55 + df) * 0.28;
            let dy = 1.35 + ((df * 0.37 + t * 0.04).fract()) * 3.05 + fast_sin(t * 0.75 + ph) * 0.14;
            let dz = -1.45 + (df * 1.19).cos() * 1.35 + fast_sin(t * 0.48 + df) * 0.22;
            let shimmer = 0.55 + 0.45 * fast_sin(t * 1.9 + df * 1.7);
            self.motes.push(VolParticulate {
                pos: [dx, dy, dz],
                vel: {
                    let fv = self.particulate_field.sample_velocity_linear_fast([dx, dy, dz]);
                    [0.04 * ph.cos() + fv[0] * 0.18, 0.06 + fv[1] * 0.12, 0.03 * ph.sin() + fv[2] * 0.18]
                },
                radius: 0.014 + 0.008 * ((di % 3) as f32 * 0.5),
                alpha: 0.16 + 0.12 * shimmer,
                temp: -0.72,
                sub_grain: 0.85,
                col: [1.0, 0.91, 0.72],
                lineiness: 0.0,
            });
        }
        let segs = self.strands.segs_per_strand;
        for s in 0..self.strands.n_strands {
            for &k in &[1usize, 2] {
                if k >= segs || self.motes.len() >= 100 {
                    continue;
                }
                let id = s * segs + k;
                let pos = [self.strands.px[id], self.strands.py[id], self.strands.pz[id]];
                if pos[1] < 2.40 || pos[2] > 0.04 || (pos[0] * pos[0] + pos[2] * pos[2]) > 0.032 {
                    continue;
                }
                self.motes.push(VolParticulate {
                    pos,
                    vel: [self.strands.tx[id] * 0.25, -0.92, self.strands.tz[id] * 0.25 - 0.15],
                    radius: 0.008,
                    alpha: 0.28,
                    temp: 0.65,
                    sub_grain: 0.85,
                    col: [0.14, 0.09, 0.055],
                    lineiness: 0.38,
                });
            }
        }
    }

    fn update_fractal_tree_volumetrics(&mut self, t: f32) {
        let dapple_pulse = 1.0 + 0.06 * fast_sin(t * 0.92);
        self.lanterns.push(LanternLight {
            pos: [3.2, 2.6, 3.2],
            radius: 14.0,
            col: [1.0, 0.90, 0.66],
            intensity: 1.10 * dapple_pulse,
        });
        self.lanterns.push(LanternLight {
            pos: [-3.0, 2.4, -2.4],
            radius: 12.0,
            col: [0.65, 0.92, 0.74],
            intensity: 0.78,
        });
        for mi in 0..24 {
            let mf = mi as f32;
            let ang = mf * 2.3999632 + t * 0.34;
            let rad = 1.6 + (mi % 7) as f32 * 0.52;
            let bx = ang.cos() * rad + fast_sin(t * 0.45 + mf) * 0.32;
            let bz = ang.sin() * rad + (t * 0.22 + mf * 0.7).cos() * 0.24;
            let py = 2.0 + ((mf * 0.618 + t * 0.03).fract()) * 5.0 + fast_sin(t * 0.95 + mf) * 0.28;
            self.motes.push(VolParticulate {
                pos: [bx, py, bz],
                vel: [0.14, 0.10, 0.08],
                radius: 0.034 + 0.012 * ((mi % 3) as f32 * 0.5),
                alpha: 0.56,
                temp: -0.78,
                sub_grain: 0.85,
                col: [1.0, 0.92, 0.64],
                lineiness: 0.0,
            });
        }
        for li in 0..10 {
            let lf = li as f32;
            let u = (lf * 0.317 + t * 0.14).fract();
            let spiral_ang = lf * 2.3999632 + u * 5.2 + t * 0.85;
            let rad = 1.45 + (li % 4) as f32 * 0.68 + fast_sin(u * std::f32::consts::TAU + lf) * 0.38;
            let y = 5.6 - u * 4.55;
            let col = if (li & 1) == 0 { [0.84, 0.70, 0.20] } else { [0.34, 0.68, 0.18] };
            self.motes.push(VolParticulate {
                pos: [spiral_ang.cos() * rad + u * 0.55, y, spiral_ang.sin() * rad],
                vel: [0.22, -0.35, 0.12],
                radius: 0.048,
                alpha: 0.78 * smoothstep_f64(0.0, 0.12, u as f64) as f32 * (1.0 - smoothstep_f64(0.84, 1.0, u as f64) as f32),
                temp: -0.90,
                sub_grain: 0.35,
                col,
                lineiness: 0.0,
            });
        }
        if self.hover_strength > 0.06 {
            self.lanterns.push(LanternLight {
                pos: [self.hover_world[0], self.hover_world[1].max(1.2), self.hover_world[2]],
                radius: 6.5,
                col: [1.0, 0.90, 0.54],
                intensity: 1.45 * self.hover_strength.min(1.8),
            });
        }
        for sl in &self.shaken_leaves {
            let u = (sl.age / sl.life).clamp(0.0, 1.0);
            self.motes.push(VolParticulate {
                pos: sl.pos,
                vel: sl.vel,
                radius: 0.056,
                alpha: (0.86 * (1.0 - u * u)).clamp(0.05, 0.86),
                temp: -0.95,
                sub_grain: 0.45,
                col: sl.col,
                lineiness: 0.0,
            });
        }
        let segs = self.strands.segs_per_strand;
        for s in 0..self.strands.n_strands {
            for &k in &[1usize, 3] {
                if k >= segs || self.motes.len() >= 100 {
                    continue;
                }
                let id = s * segs + k;
                let pos = [self.strands.px[id], self.strands.py[id].max(0.06), self.strands.pz[id]];
                let col = if (s & 1) == 0 { [0.26, 0.50, 0.18] } else { [0.34, 0.58, 0.22] };
                self.motes.push(VolParticulate {
                    pos,
                    vel: [self.strands.tx[id] * 0.22, 0.96, self.strands.tz[id] * 0.22],
                    radius: 0.015,
                    alpha: 0.42,
                    temp: 0.55,
                    sub_grain: 0.70,
                    col,
                    lineiness: 0.52,
                });
            }
        }
    }

    fn update_teapot_volumetrics(&mut self, t: f32) {
        let lake_bounce = 1.0 + 0.04 * fast_sin(t * 1.35);
        self.lanterns.push(LanternLight {
            pos: [2.85, 4.05, 3.05],
            radius: 11.0,
            col: [1.0, 0.91, 0.78],
            intensity: 1.08,
        });
        self.lanterns.push(LanternLight {
            pos: [-2.85, 2.95, 2.45],
            radius: 10.0,
            col: [0.68, 0.82, 1.0],
            intensity: 0.68 * lake_bounce,
        });
        self.lanterns.push(LanternLight {
            pos: [1.85, 4.45, -2.65],
            radius: 10.0,
            col: [1.0, 0.95, 0.88],
            intensity: 0.95 * lake_bounce,
        });

        let spout_mouth = [2.15_f32, 2.67, 0.0];
        for si in 0..44 {
            let filament = if (si & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            let phase_off = (si & 1) as f32 * 0.42;
            let u = ((si as f32) / 44.0 + t * 0.34 + phase_off * 0.05).fract();
            let rise = 0.03 + u * 2.55;
            let curl_a = fast_sin(u * 13.5 - t * 3.6 + (si as f32) * 0.72 + phase_off);
            let curl_b = fast_sin(u * 7.2 + t * 2.1 + filament * 1.1);
            let drift_x = (1.0 - (-u * 2.8).exp()) * 0.40
                + curl_a * (0.012 + 0.18 * u) * filament
                + curl_b * 0.055 * u;
            let drift_z = fast_sin(u * 9.8 + t * 2.8 + (si as f32) * 1.15) * (0.010 + 0.16 * u)
                + filament * 0.045 * u;
            let fade_in = smoothstep_f64(0.03, 0.18, u as f64) as f32;
            let fade_out = (1.0 - u).powf(1.38);
            let alpha = (fade_in * fade_out * 0.38).clamp(0.025, 0.34);
            self.motes.push(VolParticulate {
                pos: [spout_mouth[0] + drift_x, spout_mouth[1] + rise, spout_mouth[2] + drift_z],
                vel: {
                    let sp = [spout_mouth[0] + drift_x, spout_mouth[1] + rise, spout_mouth[2] + drift_z];
                    let fv = self.particulate_field.sample_velocity_linear_fast(sp);
                    [0.18 + fv[0] * 0.16, 0.96 + fv[1].max(-0.2) * 0.14, 0.04 * filament + fv[2] * 0.16]
                },
                radius: 0.038 + u * 0.24,
                alpha,
                temp: -(0.95 - 0.50 * u),
                sub_grain: 1.55,
                col: [0.98, 0.99, 1.0],
                lineiness: 0.0,
            });
        }

        let simmer_s = 0.5 + 0.5 * fast_sin(t * 2.10);
        let simmer_pow = simmer_s * simmer_s;
        for li in 0..8 {
            let lf = li as f32;
            let u = (lf / 8.0 + t * 0.45).fract();
            let ang = lf * 1.9 + t * 0.9;
            let rim_r = 0.80 + u * 0.22;
            let fade = smoothstep_f64(0.04, 0.24, u as f64) as f32 * (1.0 - u);
            self.motes.push(VolParticulate {
                pos: [ang.cos() * rim_r, 2.74 + u * 0.52, ang.sin() * rim_r],
                vel: [ang.cos() * 0.14, 0.48, ang.sin() * 0.14],
                radius: 0.045 + u * 0.13,
                alpha: (fade * (0.12 + 0.14 * simmer_pow)).clamp(0.015, 0.22),
                temp: -0.82,
                sub_grain: 1.15,
                col: [0.97, 0.98, 1.0],
                lineiness: 0.0,
            });
        }

        let cup_w = [1.79_f32, 1.48, 1.12];
        for ci in 0..14 {
            let u = ((ci as f32) / 14.0 + t * 0.26).fract();
            let fade_in = (u * 4.5).min(1.0);
            self.motes.push(VolParticulate {
                pos: [
                    cup_w[0] + fast_sin(u * 6.2 + t * 1.9 + ci as f32) * (0.025 + 0.12 * u),
                    cup_w[1] + u * 1.12,
                    cup_w[2] + fast_sin(u * 5.1 - t * 1.6 + ci as f32) * (0.025 + 0.11 * u),
                ],
                vel: [0.04, 0.46, 0.02],
                radius: 0.072 + u * 0.22,
                alpha: (fade_in * (1.0 - u) * 0.34).clamp(0.03, 0.30),
                temp: -(0.86 - 0.45 * u),
                sub_grain: 1.35,
                col: [0.98, 0.99, 1.0],
                lineiness: 0.0,
            });
        }
        let segs = self.strands.segs_per_strand;
        for s in 0..self.strands.n_strands {
            let root_id = s * segs;
            for &k in &[2usize, 4] {
                if k >= segs || self.motes.len() >= 100 {
                    continue;
                }
                let id = root_id + k;
                let u_k = (k as f32) / (segs as f32);
                let pos = [
                    2.15 + u_k * 0.28 + (self.strands.px[id] - self.strands.px[root_id]) * 0.35,
                    2.72 + u_k * 1.15 + (self.strands.py[id] - self.strands.py[root_id]).abs() * 0.25,
                    (self.strands.pz[id] - self.strands.pz[root_id]) * 0.35,
                ];
                self.motes.push(VolParticulate {
                    pos,
                    vel: [0.16 + self.strands.tx[id] * 0.18, 0.96, self.strands.tz[id] * 0.18],
                    radius: 0.022 + 0.018 * u_k,
                    alpha: 0.11 * (1.0 - 0.5 * u_k),
                    temp: -0.78,
                    sub_grain: 1.40,
                    col: [0.97, 0.99, 1.0],
                    lineiness: 0.28,
                });
            }
        }
    }

    fn append_firework_volumetrics(&mut self, t: f32) {
        let fw_cnt = self.fireworks.len();
        if fw_cnt > 0 {
            let room = 128usize.saturating_sub(self.motes.len());
            let stars_per_shell = (room / fw_cnt).clamp(10, 40);
            let golden_ang = 2.3999632_f32;
            for fw in &self.fireworks {
                let age = (t - fw.spawn_time).max(0.0);
                if age >= fw.total_dur {
                    continue;
                }
                if age < fw.fuse_dur {
                    let u = (age / fw.fuse_dur.max(0.05)).clamp(0.0, 1.0);
                    let u_e = u * (2.0 - u);
                    let head = [
                        fw.launch_pos[0] + (fw.burst_pos[0] - fw.launch_pos[0]) * u_e,
                        fw.launch_pos[1] + (fw.burst_pos[1] - fw.launch_pos[1]) * u_e + u * (1.0 - u) * 0.85,
                        fw.launch_pos[2] + (fw.burst_pos[2] - fw.launch_pos[2]) * u_e,
                    ];
                    if self.motes.len() < 128 {
                        self.motes.push(VolParticulate {
                            pos: head,
                            vel: [0.0, 3.8, 0.0],
                            radius: 0.11,
                            alpha: 0.78,
                            temp: 4.5,
                            sub_grain: 1.25,
                            col: fw.primary_col,
                            lineiness: 0.52,
                        });
                    }
                    let tail_n = stars_per_shell.min(6);
                    for ti in 1..=tail_n {
                        if self.motes.len() >= 128 {
                            break;
                        }
                        let tu = (u - (ti as f32) * 0.05).max(0.0);
                        let te = tu * (2.0 - tu);
                        self.motes.push(VolParticulate {
                            pos: [
                                fw.launch_pos[0] + (fw.burst_pos[0] - fw.launch_pos[0]) * te,
                                fw.launch_pos[1] + (fw.burst_pos[1] - fw.launch_pos[1]) * te + tu * (1.0 - tu) * 0.85,
                                fw.launch_pos[2] + (fw.burst_pos[2] - fw.launch_pos[2]) * te,
                            ],
                            vel: [0.0, 1.8, 0.0],
                            radius: 0.068 - 0.008 * (ti as f32),
                            alpha: (0.64 - 0.07 * (ti as f32)).max(0.16),
                            temp: 3.1,
                            sub_grain: 1.15,
                            col: fw.secondary_col,
                            lineiness: 0.52,
                        });
                    }
                    self.lanterns.push(LanternLight {
                        pos: head,
                        radius: 14.0,
                        col: fw.primary_col,
                        intensity: 2.8,
                    });
                } else {
                    let b_age = age - fw.fuse_dur;
                    let b_life = (fw.total_dur - fw.fuse_dur).max(0.2);
                    let u_b = (b_age / b_life).clamp(0.0, 1.0);
                    let fade = (1.0 - u_b).powf(1.25);
                    let drag = if fw.pattern == 1 { 0.85 } else { 1.35 };
                    let grav = if fw.pattern == 1 { 2.05 } else { 1.45 };
                    let flash = (1.0 - (b_age * 2.2).min(1.0)).powi(2);
                    self.lanterns.push(LanternLight {
                        pos: fw.burst_pos,
                        radius: 22.0,
                        col: [
                            fw.primary_col[0] * 0.65 + fw.secondary_col[0] * 0.35,
                            fw.primary_col[1] * 0.65 + fw.secondary_col[1] * 0.35,
                            fw.primary_col[2] * 0.65 + fw.secondary_col[2] * 0.35,
                        ],
                        intensity: 5.5 * (0.28 + 0.72 * flash) * fade,
                    });
                    for si in 0..stars_per_shell {
                        if self.motes.len() >= 128 {
                            break;
                        }
                        let sf = si as f32 + 0.5;
                        let inner_ring = (si % 3) == 0 && fw.pattern != 1;
                        let z_u = 1.0 - 2.0 * sf / (stars_per_shell as f32);
                        let r_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
                        let phi = sf * golden_ang + fw.seed;
                        let (sp, cp) = phi.sin_cos();
                        let spd = match fw.pattern {
                            1 => (3.2 + (si % 5) as f32 * 0.45) * 1.12,
                            2 => (if inner_ring { 2.4 } else { 4.3 + (si % 3) as f32 * 0.35 }) * 1.12,
                            3 => (3.8 + (fast_sin(sf * 3.1).abs()) * 1.6) * 1.12,
                            _ => (if inner_ring { 2.2 } else { 4.1 }) * 1.12,
                        };
                        let v0 = [r_xy * cp * spd, z_u * spd, r_xy * sp * spd];
                        let disp = hf_ballistic_drag_pos(v0, b_age, drag, grav, 1.30);
                        let pos = add3(fw.burst_pos, disp);
                        let e_drag = (-drag * b_age).exp();
                        let v_now = [v0[0] * e_drag, v0[1] * e_drag - grav * b_age, v0[2] * e_drag];
                        let twinkle = 0.68 + 0.32 * fast_sin(t * 22.0 + sf * 3.7);
                        let col = if inner_ring { fw.secondary_col } else { fw.primary_col };
                        self.motes.push(VolParticulate {
                            pos,
                            vel: v_now,
                            radius: (0.082 + 0.032 * (1.0 - u_b)) * twinkle,
                            alpha: (0.82 * fade * twinkle).clamp(0.06, 0.85),
                            temp: (4.4 * fade * twinkle + 1.60).clamp(1.65, 5.2),
                            sub_grain: 1.45,
                            col,
                            lineiness: 0.45,
                        });
                    }
                }
            }
        }
    }
}


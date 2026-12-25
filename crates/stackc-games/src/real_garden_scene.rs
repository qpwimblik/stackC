//! Photoreal Zero-Triangle Botanical Sanctuary Scene (`real_garden.sae`).
//!
//! Uses all 4 closed-form Hyper-Focal T-Spline primitives:
//!   - `SweptTube` (trunks, climbing vines, koi, archway vault, pergola beams, Yukimi orbs)
//!   - `RevolutionLathe` (carved limestone fountain, arch pillars, moss boulders, amphorae, stone lanterns)
//!   - `SurfaceSheet` (water-lily pads, rose/cherry petals, botanical foliage leaves)
//!   - `BicubicPatch` (sculpted teak garden bench slats, arched fern fronds)
//! Plus `HfParticulateField`, `StrandSoA` pond reeds, fountain water arcs, and twilight fireflies.

use std::time::Instant;

use stackc::ecstatica_core::{
    fast_sin, norm3, smoothstep_f32, CameraFrame,
    LanternLight, RenderParams,
};
use stackc::ecstatica_model_human::{linear_cp, push_bicubic_patch, push_leaf_sheet};
use stackc::ecstatica_scene_common::{
    apply_orbit_reset, build_showcase_render_params, compute_orbit_camera_frame,
    update_hover_cursor, HoverCursorSpec, ShowcaseRenderSpec,
};
use stackc::ecstatica_track::{EllipsoidSoA, ExhaustPlume, TrackSpline, VolParticulate, MAX_ELLIPSOIDS};
use stackc::hf_particulate::{
    FieldController, FieldControllerKind, FieldDiagnostics, HfParticulateField, StrandSoA,
    StrandStepStats,
};
use stackc::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};
use stackc::hyperfocal::{hf_anim_focus_ease_f32, hf_asinh_fast_f32, hf_cantilever_sway_f32};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GardenVista {
    KoiPondArch = 0,
    RosePergolaFountain = 1,
    MapleLanternPath = 2,
    BotanicalMacro = 3,
}

impl GardenVista {
    pub const COUNT: usize = 4;

    pub fn from_index(i: usize) -> Self {
        [Self::KoiPondArch, Self::RosePergolaFountain, Self::MapleLanternPath, Self::BotanicalMacro][i % Self::COUNT]
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::KoiPondArch => "Koi Pond & Arch",
            Self::RosePergolaFountain => "Rose Pergola & Fountain",
            Self::MapleLanternPath => "Maple & Lantern Path",
            Self::BotanicalMacro => "Lotus & Koi Macro",
        }
    }

    pub fn slug(self) -> &'static str {
        ["koi_pond", "rose_pergola", "maple_lantern", "botanical_macro"][self as usize]
    }
}

pub const VISTA_NAMES: [&str; 4] = [
    "Koi Pond & Arch",
    "Rose Pergola & Fountain",
    "Maple & Lantern Path",
    "Lotus & Koi Macro",
];

#[derive(Clone, Copy)]
pub struct GardenMood {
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

pub const GARDEN_MOODS: [GardenMood; 3] = [
    GardenMood {
        name: "Morning Dew",
        sun_dir: [0.52, 0.56, 0.64],
        sun_col: [1.34, 1.24, 1.06],
        sky_zenith: [0.22, 0.52, 0.88],
        sky_horizon: [0.76, 0.85, 0.90],
        sun_glow_col: [1.26, 1.10, 0.78],
        fog_col: [0.68, 0.78, 0.80],
        water_shallow: [0.10, 0.34, 0.28],
        water_deep: [0.02, 0.14, 0.14],
        star_intensity: 0.0,
        fog_density: 0.011,
        mist_shafts: 0.42,
        exposure: 1.08,
    },
    GardenMood {
        name: "Golden Sunbeams",
        sun_dir: [-0.62, 0.34, -0.71],
        sun_col: [1.48, 1.12, 0.66],
        sky_zenith: [0.24, 0.42, 0.74],
        sky_horizon: [0.92, 0.72, 0.52],
        sun_glow_col: [1.55, 1.04, 0.52],
        fog_col: [0.72, 0.60, 0.44],
        water_shallow: [0.12, 0.32, 0.24],
        water_deep: [0.02, 0.12, 0.11],
        star_intensity: 0.0,
        fog_density: 0.014,
        mist_shafts: 0.74,
        exposure: 1.06,
    },
    GardenMood {
        name: "Twilight Fireflies",
        sun_dir: [0.38, 0.18, -0.90],
        sun_col: [0.58, 0.48, 0.74],
        sky_zenith: [0.04, 0.06, 0.17],
        sky_horizon: [0.24, 0.20, 0.38],
        sun_glow_col: [0.84, 0.56, 0.42],
        fog_col: [0.14, 0.16, 0.28],
        water_shallow: [0.04, 0.16, 0.18],
        water_deep: [0.01, 0.05, 0.09],
        star_intensity: 0.88,
        fog_density: 0.013,
        mist_shafts: 0.30,
        exposure: 1.24,
    },
];

pub struct GardenSceneState {
    pub vista: GardenVista,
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
    pub last_anim_us: f32,
}

fn build_garden_field_controllers(time: f32) -> Vec<FieldController> {
    let sway = fast_sin(time * 0.95);
    vec![
        FieldController {
            pos: [1.75, 0.95, -0.65],
            dir: norm3([0.08 * sway, 1.0, 0.04]),
            radius: 2.2,
            strength: 2.6,
            freq: 1.4,
            density_emit: 0.90,
            ecc: 1.15,
            focus: 1.28,
            kind: FieldControllerKind::JetStream,
        },
        FieldController {
            pos: [0.0, 1.85, -1.2],
            dir: norm3([0.55 + 0.25 * sway, 0.22, -0.35]),
            radius: 5.8,
            strength: 1.45,
            freq: 0.95,
            density_emit: 0.50,
            ecc: 1.15,
            focus: 1.28,
            kind: FieldControllerKind::CurlTurbulence,
        },
        FieldController {
            pos: [0.4, 0.12, -0.6],
            dir: [0.0, 1.0, 0.0],
            radius: 6.0,
            strength: 3.0,
            freq: 0.0,
            density_emit: 0.0,
            ecc: 1.15,
            focus: 1.28,
            kind: FieldControllerKind::BoundaryDeflector,
        },
    ]
}

impl GardenSceneState {
    pub fn new(vista_idx: usize, mood_idx: usize) -> Self {
        let vista = GardenVista::from_index(vista_idx);
        let field_controllers = build_garden_field_controllers(0.0);
        let mut particulate_field =
            HfParticulateField::new([0.4, 1.6, -1.1], [10.0, 6.0, 9.0], 8, 6, 8, 1.15, 1.28);
        let last_field_diag = particulate_field.update_from_controllers(&field_controllers, 0.0, 2, 0.14);
        let mut strands = StrandSoA::spawn_coat(20, 5, [1.85, 0.08, -0.35], 1.42, 0.085, 37);
        let last_strand_stats = strands.step_serial(&particulate_field, &[], 0.016, 0.30, 0.50, 2);

        let mut st = Self {
            vista,
            mood_idx: mood_idx % GARDEN_MOODS.len(),
            time: 0.0,
            auto_orbit: false,
            hud_visible: true,
            yaw: -0.28,
            pitch: 0.20,
            dist: 6.4,
            pan_x: 0.0,
            pan_y: 0.0,
            target_base: [0.15, 1.18, -1.05],
            hover_world: [0.5, 1.5, -1.0],
            hover_vel: [0.0; 3],
            hover_strength: 0.0,
            hover_active: false,
            tsplines: HfTSplineSoA::with_capacity(340),
            soa: EllipsoidSoA::with_capacity(MAX_ELLIPSOIDS),
            track: TrackSpline::empty(),
            lanterns: Vec::with_capacity(8),
            plumes: Vec::new(),
            motes: Vec::with_capacity(96),
            particulate_field,
            field_controllers,
            last_field_diag,
            strands,
            last_strand_stats,
            last_anim_us: 0.0,
        };
        st.reset_camera();
        st.rebuild_scene();
        st
    }

    pub fn active_tris(&self) -> usize {
        0
    }

    pub fn active_ellipsoids(&self) -> usize {
        0
    }

    pub fn active_march_steps(&self) -> usize {
        0
    }

    pub fn active_tsplines(&self) -> usize {
        self.tsplines.count
    }

    pub fn patch_kind_counts(&self) -> [usize; 4] {
        let mut c = [0usize; 4];
        for i in 0..self.tsplines.count {
            match self.tsplines.kind[i] {
                TSplinePatchKind::SweptTube => c[0] += 1,
                TSplinePatchKind::RevolutionLathe => c[1] += 1,
                TSplinePatchKind::SurfaceSheet => c[2] += 1,
                TSplinePatchKind::BicubicPatch => c[3] += 1,
            }
        }
        c
    }

    pub fn switch_vista(&mut self, vista: GardenVista) {
        if self.vista != vista {
            self.vista = vista;
            self.hover_strength = 0.0;
            self.hover_active = false;
            self.reset_camera();
            self.rebuild_scene();
        }
    }

    pub fn next_vista(&mut self) {
        self.switch_vista(GardenVista::from_index(self.vista.index() + 1));
    }

    pub fn prev_vista(&mut self) {
        let n = GardenVista::COUNT;
        self.switch_vista(GardenVista::from_index((self.vista.index() + n - 1) % n));
    }

    pub fn cycle_mood(&mut self) {
        self.mood_idx = (self.mood_idx + 1) % GARDEN_MOODS.len();
        self.update_garden_lights_and_volumes();
        self.rebuild_scene();
    }

    pub fn reset_camera(&mut self) {
        self.reset_garden_camera();
    }

    fn reset_garden_camera(&mut self) {
        let pose = match self.vista {
            GardenVista::KoiPondArch => ([0.20, 1.15, -1.10], -0.32, 0.19, 6.35),
            GardenVista::RosePergolaFountain => ([0.45, 1.32, -1.72], 0.26, 0.14, 4.75),
            GardenVista::MapleLanternPath => ([-1.55, 0.92, -0.05], -0.36, 0.14, 4.35),
            GardenVista::BotanicalMacro => ([1.58, 0.32, -0.15], 0.36, 0.30, 2.45),
        };
        apply_orbit_reset(&mut self.pan_x, &mut self.pan_y, &mut self.target_base, &mut self.yaw, &mut self.pitch, &mut self.dist, pose);
    }

    pub fn on_mouse_hover(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame, dt: f32) {
        self.handle_garden_mouse_hover(norm_x, norm_y, cam, dt);
    }

    fn handle_garden_mouse_hover(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame, dt: f32) {
        update_hover_cursor(
            norm_x,
            norm_y,
            cam,
            dt,
            HoverCursorSpec {
                target_pos: self.target_base,
                min_denom: 0.25,
                min_depth: 1.8,
                t_min: 1.2,
                t_max: 24.0,
                max_speed: 14.0,
                boost_max: 2.0,
                min_floor_strength: 0.85,
                strength_gain: 0.40,
                max_strength: 2.2,
                init_vel: [0.35, 0.20, 0.0],
                init_strength: 1.0,
            },
            &mut self.hover_active,
            &mut self.hover_world,
            &mut self.hover_vel,
            &mut self.hover_strength,
        );
        self.rebuild_scene();
    }

    pub fn step(&mut self, dt: f32) {
        let dt_c = dt.clamp(0.0, 0.05);
        self.time += dt_c;
        if self.auto_orbit {
            self.yaw += dt_c * 0.30;
        }
        if self.hover_strength > 0.001 {
            self.hover_strength = (self.hover_strength - dt_c * 1.15).max(0.0);
            if self.hover_strength <= 0.005 {
                self.hover_active = false;
            }
        }
        self.field_controllers = build_garden_field_controllers(self.time);
        self.last_field_diag =
            self.particulate_field.update_from_controllers(&self.field_controllers, self.time, 2, 0.14);
        self.last_strand_stats =
            self.strands.step_serial(&self.particulate_field, &[], dt_c.max(0.008), 0.30, 0.50, 2);
        self.rebuild_scene();
    }

    pub fn camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        self.build_garden_camera_frame(w, h)
    }

    fn build_garden_camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        let focus_k = hf_anim_focus_ease_f32(
            self.hover_strength.clamp(0.0, 1.0),
            1.28,
            1.0 / hf_asinh_fast_f32(1.28).max(1e-4),
        );
        let base_fov = if self.vista == GardenVista::BotanicalMacro { 38.0 } else { 46.0 };
        compute_orbit_camera_frame(
            self.target_base,
            self.pan_x,
            self.pan_y,
            self.yaw,
            self.pitch,
            self.dist,
            -0.18,
            1.15,
            0.20,
            0.52,
            base_fov - focus_k * 1.1,
            w,
            h,
        )
    }

    pub fn render_params(&self, _cam: &CameraFrame) -> RenderParams {
        self.build_garden_render_params()
    }

    fn build_garden_render_params(&self) -> RenderParams {
        let mood_id = self.mood_idx % GARDEN_MOODS.len();
        let m = &GARDEN_MOODS[mood_id];
        let (fstop, dof_str) = match self.vista {
            GardenVista::BotanicalMacro => (2.4, 0.72),
            GardenVista::RosePergolaFountain => (4.5, 0.36),
            _ => (5.6, 0.24),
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
            focus: 1.28,
            smin_scale: 1.0,
            focal_dist: self.dist,
            aperture_fstop: fstop,
            dof_strength: dof_str,
            bloom_strength: 0.30,
            exposure: m.exposure,
            time: self.time,
            kart_pos: [0.4, 1.2, -0.8],
            harmony_pulse: 0.0,
            showcase_env: 5,
        })
    }

    pub fn rebuild_scene(&mut self) {
        self.rebuild_garden_scene();
    }

    fn rebuild_garden_scene(&mut self) {
        let t0 = Instant::now();
        self.soa.clear();
        self.tsplines.clear();
        let t = self.time;
        let sway = hf_cantilever_sway_f32(0.85, fast_sin(t * 1.25), 1.28) * 0.09
            + self.hover_vel[0] * 0.012 * self.hover_strength.clamp(0.0, 1.5);

        add_fountain_and_pond(&mut self.tsplines, t);
        add_stone_arch_and_roses(&mut self.tsplines, sway);
        add_hero_trees_and_bamboo(&mut self.tsplines, t, sway);
        add_garden_furniture_flora_and_lanterns(&mut self.tsplines, t, self.mood_idx);
        self.last_anim_us = t0.elapsed().as_secs_f64() as f32 * 1_000_000.0;
        self.update_garden_lights_and_volumes();
    }

    fn update_garden_lights_and_volumes(&mut self) {
        self.lanterns.clear();
        self.plumes.clear();
        self.motes.clear();
        let t = self.time;
        let is_twilight = self.mood_idx == 2;
        let l_scale = if is_twilight { 1.35 } else if self.mood_idx == 1 { 0.72 } else { 0.48 };

        // Three warm Yukimi stone lantern lights matching lantern orb positions
        let lantern_pts = [
            [0.22_f32, 0.44, 0.62],
            [2.28, 0.48, -2.05],
            [-0.18, 0.48, -4.10],
        ];
        for (li, &pos) in lantern_pts.iter().enumerate() {
            let flick = 1.0 + 0.05 * fast_sin(t * 2.7 + (li as f32) * 1.9);
            self.lanterns.push(LanternLight {
                pos,
                radius: 4.5,
                col: [1.0, 0.72, 0.34],
                intensity: 0.72 * l_scale * flick,
            });
        }
        // Soft sunlit canopy bounce fill over koi pond & lotus macro zone
        self.lanterns.push(LanternLight {
            pos: [1.65, 2.8, 0.5],
            radius: 12.0,
            col: if is_twilight { [0.35, 0.48, 0.82] } else { [1.0, 0.92, 0.78] },
            intensity: if is_twilight { 0.42 } else { 0.76 },
        });

        // 1. Graceful arched water fountain spray jets + cool basin mist (`temp < 0.0`)
        let jet_top = [1.75_f32, 1.44, -0.65];
        for j in 0..4usize {
            let az = (j as f32) * std::f32::consts::FRAC_PI_2 + 0.35;
            let (sa, ca) = az.sin_cos();
            for s in 0..5usize {
                let u = ((s as f32) / 5.0 + (t * 0.78).fract()).fract();
                let r_out = 0.06 + u * 0.52;
                let y = jet_top[1] + 0.24 * (1.0 - (2.0 * u - 1.0).powi(2)) - u * 0.56;
                self.motes.push(VolParticulate {
                    pos: [jet_top[0] + ca * r_out, y.max(0.18), jet_top[2] + sa * r_out],
                    vel: [ca * 0.45, (0.45 - u) * 0.85, sa * 0.45],
                    radius: 0.016 + 0.010 * (1.0 - u),
                    alpha: 0.44 * (1.0 - 0.35 * u),
                    temp: -0.45,
                    sub_grain: 0.60,
                    col: [0.84, 0.94, 0.98],
                    lineiness: 0.26,
                });
            }
        }

        // 2. Drifting cherry blossom petals + golden pollen motes / twilight fireflies
        for i in 0..22usize {
            let fi = i as f32;
            let u = (fi * 0.271 + t * 0.065).fract();
            if is_twilight {
                let ang = fi * 2.39996 + t * 0.35;
                let rad = 0.8 + (i % 6) as f32 * 0.55;
                let fx = 0.2 + ang.cos() * rad + fast_sin(t * 1.1 + fi) * 0.35;
                let fz = -0.9 + ang.sin() * rad + (t * 0.8 + fi * 0.7).cos() * 0.35;
                let fy = 0.42 + (i % 5) as f32 * 0.34 + 0.18 * fast_sin(t * 2.1 + fi);
                self.motes.push(VolParticulate {
                    pos: [fx, fy, fz],
                    vel: [0.06, 0.04, 0.06],
                    radius: 0.022 + 0.008 * ((i & 1) as f32),
                    alpha: 0.58 + 0.32 * (0.5 + 0.5 * fast_sin(t * 3.4 + fi * 1.3)),
                    temp: 2.35,
                    sub_grain: 0.90,
                    col: [1.0, 0.86, 0.34],
                    lineiness: 0.0,
                });
            } else if (i % 3) == 0 {
                // Soft pink drifting cherry petals from [3.55, 2.8, -2.05] toward pond
                let px = 3.55 - u * 2.85 + fast_sin(t * 1.2 + fi) * 0.25;
                let py = (2.85 - u * 2.55).max(0.08);
                let pz = -2.05 + u * 2.10 + (t * 0.9 + fi).cos() * 0.22;
                self.motes.push(VolParticulate {
                    pos: [px, py, pz],
                    vel: [-0.28, -0.22, 0.18],
                    radius: 0.020,
                    alpha: 0.62 * smoothstep_f32(0.0, 0.12, u)
                        * (1.0 - smoothstep_f32(0.86, 1.0, u)),
                    temp: -0.82,
                    sub_grain: 0.40,
                    col: [0.98, 0.72, 0.80],
                    lineiness: 0.12,
                });
            } else {
                // Delicate sunlit pollen motes
                let mx = -2.0 + ((fi * 1.37).sin() * 0.5 + 0.5) * 5.2 + fast_sin(t * 0.5 + fi) * 0.22;
                let my = 0.55 + u * 2.4;
                let mz = -3.4 + ((fi * 1.91).cos() * 0.5 + 0.5) * 4.4;
                self.motes.push(VolParticulate {
                    pos: [mx, my, mz],
                    vel: [0.08, 0.05, 0.05],
                    radius: 0.015,
                    alpha: 0.28,
                    temp: -0.65,
                    sub_grain: 0.85,
                    col: [1.0, 0.93, 0.74],
                    lineiness: 0.0,
                });
            }
        }

        // 3. Soft anchored pondside sedge strands (`StrandSoA` grass tips with upward tangents)
        let segs = self.strands.segs_per_strand;
        for s in 0..self.strands.n_strands {
            let k = segs.saturating_sub(2);
            if k == 0 || k >= segs || self.motes.len() >= 84 {
                continue;
            }
            let id = s * segs + k;
            let mut pos = [self.strands.px[id], self.strands.py[id], self.strands.pz[id]];
            if pos[1] < 0.05 {
                pos[1] = 0.05 + ((s % 3) as f32) * 0.03;
            }
            let d_c = (pos[0] - 1.85).hypot(pos[2] + 0.35);
            if d_c < 1.15 {
                continue;
            }
            self.motes.push(VolParticulate {
                pos,
                vel: [self.strands.tx[id] * 0.18, 0.96, self.strands.tz[id] * 0.18],
                radius: 0.012,
                alpha: 0.36,
                temp: -0.78,
                sub_grain: 0.70,
                col: [0.16, 0.38, 0.11],
                lineiness: 0.44,
            });
        }
    }
}

// ===========================================================================
// Helper Primitives
// ===========================================================================

fn push_orb_glow(ts: &mut HfTSplineSoA, center: [f32; 3], r: f32, col: [f32; 3], emissive: f32) {
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [center[0], center[1] - 0.05 * r, center[2]],
        cp1: [center[0], center[1] - 0.017 * r, center[2]],
        cp2: [center[0], center[1] + 0.017 * r, center[2]],
        cp3: [center[0], center[1] + 0.05 * r, center[2]],
        radii: [r, r, r, r],
        color_a: col,
        color_b: col,
        rough: 0.18,
        emissive,
        mat: TSplineMatTag::LanternGlow,
        cast_shadow: false,
        ..Default::default()
    });
}

fn push_flower_cluster(
    ts: &mut HfTSplineSoA,
    center: [f32; 3],
    petal_count: usize,
    petal_len: f32,
    petal_w: f32,
    col_outer: [f32; 3],
    col_inner: [f32; 3],
    tilt_base: f32,
) {
    for pi in 0..petal_count {
        let ang = (pi as f32) * (std::f32::consts::TAU / petal_count as f32) + center[0] * 1.3;
        let (sa, ca) = ang.sin_cos();
        let dir = norm3([ca * (1.0 - tilt_base), 0.38 + tilt_base, sa * (1.0 - tilt_base)]);
        let root = [
            center[0] + ca * petal_len * 0.14,
            center[1],
            center[2] + sa * petal_len * 0.14,
        ];
        push_leaf_sheet(
            ts,
            root,
            dir,
            petal_len,
            petal_w,
            0.22,
            3.0,
            col_outer,
            col_inner,
            0.72,
        );
    }
}

// ===========================================================================
// Section 1: Tiered Limestone Fountain, Koi Pond, Lily Pads & Lotus Blooms
// ===========================================================================

fn add_fountain_and_pond(ts: &mut HfTSplineSoA, time: f32) {
    let fc = [1.75_f32, 0.0, -0.65];

    // 1. Carved limestone tiered fountain pedestal & flared water bowls (`RevolutionLathe`, grounded y=0)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.44, 0.0],
        radii: [0.38, 0.24, 0.16, 0.18],
        tjunc: 0.0,
        focus: 1.25,
        color_a: [0.34, 0.36, 0.30],
        color_b: [0.54, 0.52, 0.46],
        rough: 0.74,
        detail_amp: 0.16,
        detail_freq: 9.0,
        mat: TSplineMatTag::MossStone,
        cast_shadow: true,
        ..Default::default()
    });
    // Lower wide flared bowl
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.40, 0.68, 0.0],
        radii: [0.18, 0.34, 0.54, 0.58],
        tjunc: 0.0,
        color_a: [0.50, 0.48, 0.42],
        color_b: [0.64, 0.61, 0.54],
        rough: 0.56,
        clearcoat: 0.24,
        mat: TSplineMatTag::TerraceStone,
        cast_shadow: true,
        ..Default::default()
    });
    // Lower fountain shimmering water pool (`TeaLiquid`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.64, 0.67, 0.0],
        radii: [0.46, 0.50, 0.52, 0.53],
        tjunc: 0.0,
        color_a: [0.10, 0.34, 0.32],
        color_b: [0.22, 0.50, 0.46],
        rough: 0.05,
        clearcoat: 0.94,
        mat: TSplineMatTag::TeaLiquid,
        cast_shadow: false,
        ..Default::default()
    });
    // Central fountain neck + flared upper scalloped bowl + brass nozzle
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.65, 0.92, 0.0],
        radii: [0.16, 0.13, 0.12, 0.15],
        tjunc: 0.0,
        color_a: [0.44, 0.43, 0.38],
        color_b: [0.58, 0.56, 0.50],
        rough: 0.62,
        mat: TSplineMatTag::MossStone,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.90, 1.12, 0.0],
        radii: [0.13, 0.24, 0.34, 0.36],
        tjunc: 0.0,
        color_a: [0.56, 0.53, 0.47],
        color_b: [0.68, 0.64, 0.58],
        rough: 0.52,
        clearcoat: 0.28,
        mat: TSplineMatTag::TerraceStone,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.09, 1.115, 0.0],
        radii: [0.28, 0.30, 0.32, 0.33],
        tjunc: 0.0,
        color_a: [0.10, 0.36, 0.33],
        color_b: [0.24, 0.52, 0.48],
        rough: 0.05,
        clearcoat: 0.94,
        mat: TSplineMatTag::TeaLiquid,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [fc[0], 0.0, fc[2]],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.10, 1.46, 0.0],
        radii: [0.085, 0.055, 0.042, 0.012],
        tjunc: 0.0,
        color_a: [0.76, 0.62, 0.32],
        color_b: [0.92, 0.78, 0.44],
        rough: 0.22,
        metal: 0.84,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: true,
        ..Default::default()
    });

    // 2. Grounded mossy shoreline coping boulders around pond `[1.85, 0.0, -0.35]` (closed apex r3=0.008)
    let boulders = [
        ([0.42, 0.0, -0.05], 0.28, 0.20),
        ([0.52, 0.0, 0.48], 0.24, 0.17),
        ([1.28, 0.0, 0.88], 0.30, 0.20),
        ([2.35, 0.0, 0.78], 0.26, 0.18),
        ([3.12, 0.0, 0.15], 0.32, 0.22),
        ([3.05, 0.0, -0.95], 0.28, 0.20),
        ([2.35, 0.0, -1.52], 0.25, 0.18),
        ([0.92, 0.0, -1.48], 0.29, 0.19),
    ];
    for (bi, &(pos, r_b, h_b)) in boulders.iter().enumerate() {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: pos,
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, h_b, 0.0],
            radii: [r_b, r_b * 0.92, r_b * 0.60, 0.008],
            cross_shape: [1.14, 0.88 + (bi % 3) as f32 * 0.08, 0.03, 0.0],
            tjunc: 0.0,
            color_a: [0.22, 0.23, 0.19],
            color_b: [0.12, 0.24, 0.08],
            rough: 0.86,
            detail_amp: 0.24,
            detail_freq: 7.5,
            mat: TSplineMatTag::MossStone,
            cast_shadow: true,
            ..Default::default()
        });
    }

    // 3. Floating emerald water-lily pads (`SurfaceSheet`) & sculpted pink/ivory lotus blooms
    let lily_pads = [
        ([1.05, 0.022, 0.12], [0.85, 0.08, 0.52], 0.34, true),
        ([1.48, 0.022, 0.42], [-0.45, 0.08, 0.88], 0.30, true),
        ([2.18, 0.022, 0.32], [0.72, 0.08, -0.68], 0.36, true),
        ([2.62, 0.022, -0.18], [-0.88, 0.08, -0.45], 0.31, false),
        ([0.95, 0.022, -0.78], [0.55, 0.08, -0.82], 0.28, false),
        ([2.55, 0.022, -0.95], [-0.62, 0.08, 0.78], 0.33, true),
        ([1.45, 0.022, -0.02], [0.92, 0.08, 0.36], 0.26, false),
    ];
    for (li, &(pos, dir, sz, has_lotus)) in lily_pads.iter().enumerate() {
        let bob = 0.004 * fast_sin(time * 1.4 + li as f32 * 1.2);
        let root = [pos[0], pos[1] + bob, pos[2]];
        push_leaf_sheet(
            ts,
            root,
            norm3(dir),
            sz,
            sz * 0.94,
            0.03,
            1.2,
            [0.08, 0.34, 0.09],
            [0.18, 0.52, 0.14],
            0.52,
        );
        if has_lotus {
            let l_pos = [
                root[0] + dir[0] * sz * 0.42,
                root[1] + 0.032,
                root[2] + dir[2] * sz * 0.42,
            ];
            push_flower_cluster(
                ts,
                l_pos,
                6,
                0.15,
                0.085,
                [0.98, 0.56, 0.72],
                [1.00, 0.88, 0.92],
                0.35,
            );
            push_flower_cluster(
                ts,
                [l_pos[0], l_pos[1] + 0.025, l_pos[2]],
                4,
                0.095,
                0.055,
                [1.00, 0.86, 0.42],
                [0.98, 0.74, 0.20],
                0.55,
            );
        }
    }

    // 4. Three animated swimming Koi (`SweptTube` curved bodies gliding through pond `[1.85, 0.0, -0.35]`)
    let koi_specs = [
        (0.0_f32, 0.76, 0.52, [0.96, 0.32, 0.08], [0.98, 0.96, 0.92]),
        (2.1, 0.92, 0.64, [0.98, 0.74, 0.14], [0.96, 0.40, 0.10]),
        (4.2, 0.64, 0.46, [0.94, 0.92, 0.88], [0.88, 0.20, 0.08]),
    ];
    for &(ph, rx, rz, col_a, col_b) in &koi_specs {
        let ang0 = time * 0.42 + ph;
        let p = |a: f32| -> [f32; 3] {
            let wig = 0.04 * fast_sin(time * 5.2 + a * 6.0);
            [
                1.85 + a.cos() * (rx + wig),
                0.022,
                -0.12 + a.sin() * (rz + wig),
            ]
        };
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: p(ang0),
            cp1: p(ang0 - 0.10),
            cp2: p(ang0 - 0.21),
            cp3: p(ang0 - 0.32),
            radii: [0.036, 0.054, 0.032, 0.012],
            cross_shape: [0.76, 1.24, 0.0, 0.0],
            color_a: col_a,
            color_b: col_b,
            rough: 0.12,
            clearcoat: 0.88,
            sss: 0.25,
            mat: TSplineMatTag::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
    }
}

// ===========================================================================
// Section 2: Limestone Garden Archway, Timber Pergola & Climbing Rose Garlands
// ===========================================================================

fn add_stone_arch_and_roses(ts: &mut HfTSplineSoA, sway: f32) {
    let z_front = -2.85_f32;
    let z_rear = -4.25_f32;
    let x_span = 1.45_f32;

    // 1. Twin front limestone archway plinths + fluted columns + capitals
    for &sx in &[-x_span, x_span] {
        // Plinth base grounded cleanly at y = 0.0
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [sx, 0.0, z_front],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.38, 0.0],
            radii: [0.36, 0.34, 0.27, 0.23],
            tjunc: 0.0,
            color_a: [0.46, 0.43, 0.37],
            color_b: [0.24, 0.30, 0.18],
            rough: 0.78,
            detail_amp: 0.18,
            detail_freq: 8.0,
            mat: TSplineMatTag::MossStone,
            cast_shadow: true,
            ..Default::default()
        });
        // Sandstone fluted column shaft
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [sx, 0.0, z_front],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.34, 2.24, 0.0],
            radii: [0.22, 0.20, 0.19, 0.24],
            cross_shape: [1.0, 1.0, 0.05, 0.0],
            tjunc: 0.0,
            color_a: [0.68, 0.61, 0.50],
            color_b: [0.78, 0.72, 0.62],
            rough: 0.68,
            detail_amp: 0.20,
            detail_freq: 9.0,
            mat: TSplineMatTag::SandstoneArch,
            cast_shadow: true,
            ..Default::default()
        });
        // Rear timber pergola post
        let (p1, p2) = linear_cp([sx, 0.0, z_rear], [sx, 2.48, z_rear]);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [sx, 0.0, z_rear],
            cp1: p1,
            cp2: p2,
            cp3: [sx, 2.48, z_rear],
            radii: [0.14, 0.12, 0.11, 0.11],
            color_a: [0.26, 0.17, 0.10],
            color_b: [0.35, 0.24, 0.15],
            rough: 0.84,
            mat: TSplineMatTag::WoodBark,
            cast_shadow: true,
            ..Default::default()
        });
        // Side pergola longitudinal timber beam linking front capital to rear post
        let (b1, b2) = linear_cp([sx, 2.28, z_front], [sx, 2.42, z_rear - 0.18]);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [sx, 2.28, z_front],
            cp1: b1,
            cp2: b2,
            cp3: [sx, 2.42, z_rear - 0.18],
            radii: [0.10, 0.10, 0.10, 0.09],
            color_a: [0.25, 0.16, 0.09],
            color_b: [0.34, 0.23, 0.14],
            rough: 0.82,
            mat: TSplineMatTag::WoodBark,
            cast_shadow: true,
            ..Default::default()
        });
    }

    // 2. Sculpted limestone arch vault + decorative keystone (`SweptTube` + `RevolutionLathe`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [-x_span, 2.20, z_front],
        cp1: [-x_span * 0.72, 3.38, z_front],
        cp2: [x_span * 0.72, 3.38, z_front],
        cp3: [x_span, 2.20, z_front],
        radii: [0.21, 0.19, 0.19, 0.21],
        color_a: [0.70, 0.63, 0.52],
        color_b: [0.80, 0.74, 0.64],
        rough: 0.64,
        detail_amp: 0.18,
        detail_freq: 9.0,
        mat: TSplineMatTag::SandstoneArch,
        cast_shadow: true,
        ..Default::default()
    });
    // Rear timber pergola crossbeams spanning left-right
    for bz in [-3.30_f32, -3.78, -4.25] {
        let (r1, r2) = linear_cp([-x_span - 0.26, 2.44, bz], [x_span + 0.26, 2.44, bz]);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [-x_span - 0.26, 2.44, bz],
            cp1: r1,
            cp2: r2,
            cp3: [x_span + 0.26, 2.44, bz],
            radii: [0.075, 0.085, 0.085, 0.075],
            color_a: [0.28, 0.18, 0.11],
            color_b: [0.38, 0.26, 0.16],
            rough: 0.82,
            mat: TSplineMatTag::WoodBark,
            cast_shadow: true,
            ..Default::default()
        });
    }

    // 3. Climbing rose vines spiraling up both arch pillars + draped rose & foliage garlands
    for &sx in &[-x_span, x_span] {
        let sgn = sx.signum();
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [sx + sgn * 0.26, 0.05, z_front + 0.14],
            cp1: [sx - sgn * 0.24, 0.88, z_front - 0.18],
            cp2: [sx + sgn * 0.25, 1.68, z_front + 0.20],
            cp3: [sx - sgn * 0.14 + sway * 0.15, 2.42, z_front + 0.10],
            radii: [0.032, 0.028, 0.024, 0.018],
            color_a: [0.10, 0.26, 0.08],
            color_b: [0.18, 0.42, 0.12],
            rough: 0.62,
            mat: TSplineMatTag::FoliageSss,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // Rose clusters + glossy rose foliage along the climbing arch & upper crown
    let rose_spots = [
        ([-1.56, 0.92, -2.64], [0.86, 0.14, 0.24], [0.98, 0.56, 0.62]),
        ([-1.32, 1.56, -2.66], [0.96, 0.42, 0.50], [1.00, 0.82, 0.84]),
        ([-1.44, 2.18, -2.66], [0.94, 0.62, 0.46], [1.00, 0.90, 0.78]),
        ([-0.92, 2.86, -2.70], [0.88, 0.16, 0.28], [0.98, 0.58, 0.66]),
        ([-0.32, 3.12, -2.72], [0.98, 0.76, 0.78], [1.00, 0.94, 0.92]),
        ([0.36, 3.10, -2.72], [0.92, 0.24, 0.36], [1.00, 0.68, 0.72]),
        ([0.96, 2.82, -2.70], [0.96, 0.54, 0.52], [1.00, 0.86, 0.80]),
        ([1.46, 2.14, -2.66], [0.86, 0.14, 0.24], [0.98, 0.52, 0.60]),
        ([1.34, 1.48, -2.66], [0.98, 0.78, 0.74], [1.00, 0.94, 0.90]),
        ([1.56, 0.86, -2.64], [0.94, 0.38, 0.48], [1.00, 0.78, 0.82]),
    ];
    for (ri, &(pos, col_a, col_b)) in rose_spots.iter().enumerate() {
        let p_sw = [pos[0] + sway * 0.25, pos[1], pos[2]];
        // Backing cluster of glossy emerald rose leaves
        for li in 0..3usize {
            let ang = (ri as f32) * 1.7 + (li as f32) * 1.85;
            let ldir = norm3([ang.cos(), 0.24 + (li as f32) * 0.12, ang.sin().abs() * 0.65]);
            push_leaf_sheet(
                ts,
                [p_sw[0] - ldir[0] * 0.08, p_sw[1] - 0.05, p_sw[2]],
                ldir,
                0.34,
                0.24,
                0.08,
                1.0,
                [0.06, 0.26, 0.07],
                [0.14, 0.46, 0.12],
                0.55,
            );
        }
        push_flower_cluster(ts, p_sw, 7, 0.23, 0.14, col_a, col_b, 0.22);
        // Lush leafy rose garland puff nestled behind the flower cluster
        if ri % 2 == 0 || ri == 3 || ri == 5 {
            let rad = 0.29;
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [p_sw[0], p_sw[1] - 0.10, p_sw[2] - 0.04],
                cp1: [0.0, 1.0, 0.0],
                cp2: [1.0, 0.0, 0.0],
                cp3: [-rad * 0.25, rad * 1.05, 0.0],
                radii: [rad * 0.12, rad, rad * 0.88, rad * 0.12],
                cross_shape: [1.10, 0.92, 0.04, 0.02],
                tjunc: 0.98,
                color_a: [0.07, 0.24, 0.07],
                color_b: [0.16, 0.42, 0.12],
                rough: 0.58,
                sss: 0.50,
                detail_freq: 15.5,
                mat: TSplineMatTag::FoliageSss,
                cast_shadow: false,
                ..Default::default()
            });
        }
    }
}

// ===========================================================================
// Section 3: Crimson Weeping Maple, Flowering Sakura & Bamboo Screen
// ===========================================================================

fn add_hero_trees_and_bamboo(ts: &mut HfTSplineSoA, time: f32, sway: f32) {
    let golden_ang = 2.3999632_f32;

    // A. Crimson Japanese Maple at [-3.15, 0.0, -1.35]
    let mc = [-3.15_f32, 0.0, -1.35];
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [mc[0], 0.0, mc[2]],
        cp1: [mc[0] + 0.16, 0.72, mc[2] + 0.10],
        cp2: [mc[0] + 0.34 + sway * 0.35, 1.48, mc[2] - 0.06],
        cp3: [mc[0] + 0.22 + sway * 0.55, 2.18, mc[2] + 0.08],
        radii: [0.34, 0.21, 0.15, 0.11],
        cross_shape: [1.0, 1.0, 0.06, 0.0],
        color_a: [0.18, 0.12, 0.09],
        color_b: [0.28, 0.19, 0.14],
        rough: 0.88,
        blend_group: 51,
        blend_k: 0.14,
        detail_amp: 0.42,
        detail_freq: 9.0,
        mat: TSplineMatTag::WoodBark,
        cast_shadow: true,
        ..Default::default()
    });
    for bi in 0..5usize {
        let fb = bi as f32;
        let az = fb * golden_ang + 0.25;
        let (sb, cb) = az.sin_cos();
        let len = 1.45 + (bi % 2) as f32 * 0.32;
        let top = [
            mc[0] + 0.22 + cb * len + sway * 0.8,
            2.45 + (bi % 3) as f32 * 0.38,
            mc[2] + sb * len,
        ];
        let b1 = [mc[0] + 0.22 + cb * (len * 0.38), 2.15, mc[2] + sb * (len * 0.38)];
        let b2 = [mc[0] + 0.22 + cb * (len * 0.72), top[1] - 0.12, mc[2] + sb * (len * 0.72)];
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [mc[0] + 0.22, 1.92 + fb * 0.05, mc[2]],
            cp1: b1,
            cp2: b2,
            cp3: top,
            radii: [0.10, 0.075, 0.05, 0.03],
            color_a: [0.20, 0.14, 0.10],
            color_b: [0.28, 0.20, 0.15],
            rough: 0.86,
            blend_group: 51,
            blend_k: 0.12,
            mat: TSplineMatTag::WoodBark,
            cast_shadow: true,
            ..Default::default()
        });
        // Billowing perforated crimson/russet maple foliage clouds (`detail_freq > 12`, `tjunc = 0.98`)
        for sub in 0..2usize {
            let sub_f = sub as f32;
            let cx = top[0] + (sub_f - 0.5) * 0.68 * (-sb) + sway * (0.4 + sub_f * 0.3);
            let cy = top[1] - 0.14 + sub_f * 0.24;
            let cz = top[2] + (sub_f - 0.5) * 0.68 * cb;
            let rad = 0.86 - sub_f * 0.12;
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [cx, cy, cz],
                cp1: [0.0, 1.0, 0.0],
                cp2: [cb, 0.0, sb],
                cp3: [-rad * 0.28, rad * 1.12, 0.0],
                radii: [0.10 * rad, 1.06 * rad, 0.96 * rad, 0.10 * rad],
                cross_shape: [1.14, 0.94, 0.06, 0.04],
                tjunc: 0.98,
                color_a: [0.44, 0.055, 0.048],
                color_b: [0.84, 0.22, 0.10],
                rough: 0.54,
                sss: 0.60,
                detail_amp: 0.35,
                detail_freq: 16.0,
                mat: TSplineMatTag::FoliageSss,
                cast_shadow: sub == 0,
                ..Default::default()
            });
            push_leaf_sheet(
                ts,
                [cx + cb * 0.22, cy + 0.12, cz + sb * 0.22],
                norm3([cb, 0.42, sb]),
                0.76,
                0.56,
                0.16,
                1.0,
                [0.52, 0.07, 0.06],
                [0.88, 0.26, 0.12],
                0.65,
            );
        }
    }

    // B. Flowering Cherry / Sakura at [3.55, 0.0, -2.05]
    let sc = [3.55_f32, 0.0, -2.05];
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [sc[0], 0.0, sc[2]],
        cp1: [sc[0] - 0.18, 0.85, sc[2] + 0.12],
        cp2: [sc[0] - 0.32 + sway * 0.30, 1.68, sc[2] + 0.04],
        cp3: [sc[0] - 0.22 + sway * 0.50, 2.38, sc[2] - 0.06],
        radii: [0.32, 0.20, 0.15, 0.10],
        color_a: [0.22, 0.16, 0.14],
        color_b: [0.32, 0.24, 0.20],
        rough: 0.86,
        blend_group: 52,
        blend_k: 0.14,
        detail_amp: 0.36,
        detail_freq: 8.5,
        mat: TSplineMatTag::WoodBark,
        cast_shadow: true,
        ..Default::default()
    });
    for bi in 0..5usize {
        let fb = bi as f32;
        let az = fb * golden_ang + 1.15;
        let (sb, cb) = az.sin_cos();
        let len = 1.48 + (bi % 2) as f32 * 0.30;
        let top = [
            sc[0] - 0.22 + cb * len + sway * 0.75,
            2.65 + (bi % 3) as f32 * 0.36,
            sc[2] + sb * len,
        ];
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [sc[0] - 0.22, 2.10 + fb * 0.06, sc[2]],
            cp1: [sc[0] - 0.22 + cb * (len * 0.4), 2.32, sc[2] + sb * (len * 0.4)],
            cp2: [sc[0] - 0.22 + cb * (len * 0.75), top[1] - 0.10, sc[2] + sb * (len * 0.75)],
            cp3: top,
            radii: [0.095, 0.07, 0.048, 0.028],
            color_a: [0.24, 0.17, 0.14],
            color_b: [0.34, 0.24, 0.20],
            rough: 0.84,
            blend_group: 52,
            blend_k: 0.12,
            mat: TSplineMatTag::WoodBark,
            cast_shadow: true,
            ..Default::default()
        });
        for sub in 0..2usize {
            let sub_f = sub as f32;
            let cx = top[0] + (sub_f - 0.5) * 0.70 * (-sb) + sway * 0.5;
            let cy = top[1] - 0.10 + sub_f * 0.24;
            let cz = top[2] + (sub_f - 0.5) * 0.70 * cb;
            let rad = 0.86 - sub_f * 0.10;
            // Perforated sakura blossom-leaf cloud (`FoliageSss` + `detail_freq: 16.5`, `tjunc: 0.98`)
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [cx, cy, cz],
                cp1: [0.0, 1.0, 0.0],
                cp2: [cb, 0.0, sb],
                cp3: [-rad * 0.28, rad * 1.10, 0.0],
                radii: [0.10 * rad, 1.06 * rad, 0.96 * rad, 0.10 * rad],
                cross_shape: [1.14, 0.94, 0.06, 0.04],
                tjunc: 0.98,
                color_a: [0.96, 0.34, 0.56],
                color_b: [1.00, 0.68, 0.82],
                rough: 0.48,
                sss: 0.68,
                detail_amp: 0.34,
                detail_freq: 16.5,
                mat: TSplineMatTag::FoliageSss,
                cast_shadow: sub == 0,
                ..Default::default()
            });
            push_leaf_sheet(
                ts,
                [cx - cb * 0.20, cy + 0.14, cz - sb * 0.20],
                norm3([cb, 0.36, sb]),
                0.72,
                0.54,
                0.15,
                3.0,
                [0.94, 0.56, 0.72],
                [1.00, 0.88, 0.94],
                0.72,
            );
        }
    }

    // C. Background Jade Bamboo Grove & Evergreen Boxwood Garden Hedge framing rear flanks
    let bamboo_pts = [
        [-3.95_f32, -4.45],
        [-3.45, -4.65],
        [-2.95, -4.55],
        [2.95, -4.65],
        [3.45, -4.45],
        [3.95, -4.75],
    ];
    for (i, &[bx, bz]) in bamboo_pts.iter().enumerate() {
        let h = 3.25 + (i % 3) as f32 * 0.45;
        let lean = fast_sin(time * 0.9 + i as f32) * 0.05 + sway * 0.6;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [bx, 0.0, bz],
            cp1: [bx + lean * 0.3, h * 0.33, bz + 0.04],
            cp2: [bx + lean * 0.7, h * 0.68, bz - 0.03],
            cp3: [bx + lean, h, bz + 0.02],
            radii: [0.062, 0.056, 0.048, 0.034],
            color_a: [0.18, 0.44, 0.14],
            color_b: [0.34, 0.60, 0.22],
            rough: 0.32,
            clearcoat: 0.45,
            sss: 0.24,
            mat: TSplineMatTag::BambooStalk,
            cast_shadow: true,
            ..Default::default()
        });
    }
    let rear_hedges = [-4.2_f32, -2.6, 2.6, 4.2];
    for (hi, &hx) in rear_hedges.iter().enumerate() {
        let rad = 0.95 + (hi % 2) as f32 * 0.18;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [hx, 0.0, -4.45],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, rad * 1.15, 0.0],
            radii: [rad * 0.92, rad, rad * 0.78, 0.08],
            cross_shape: [1.18, 0.92, 0.04, 0.02],
            tjunc: 0.98,
            color_a: [0.06, 0.20, 0.06],
            color_b: [0.15, 0.38, 0.11],
            rough: 0.62,
            sss: 0.42,
            detail_freq: 15.0,
            mat: TSplineMatTag::FoliageSss,
            cast_shadow: false,
            ..Default::default()
        });
    }
    // Secret-garden flowering shrubs flanking the receding path behind archway
    for &(sx, sz, bcol) in &[(-1.15_f32, -5.35_f32, [0.94_f32, 0.48, 0.66]), (1.25, -5.45, [0.68, 0.54, 0.96])] {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [sx, 0.0, sz],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.92, 0.0],
            radii: [0.68, 0.78, 0.58, 0.06],
            cross_shape: [1.14, 0.94, 0.04, 0.02],
            tjunc: 0.98,
            color_a: [0.08, 0.24, 0.07],
            color_b: [0.18, 0.44, 0.13],
            rough: 0.60,
            sss: 0.46,
            detail_freq: 15.0,
            mat: TSplineMatTag::FoliageSss,
            cast_shadow: false,
            ..Default::default()
        });
        push_flower_cluster(ts, [sx, 0.76, sz + 0.18], 5, 0.18, 0.10, bcol, [1.0, 0.90, 0.94], 0.28);
    }
}

// ===========================================================================
// Section 4: Teak Garden Bench, Terracotta Amphorae, Flowerbeds & Stone Lanterns
// ===========================================================================

fn add_garden_furniture_flora_and_lanterns(ts: &mut HfTSplineSoA, time: f32, mood_idx: usize) {
    // 1. Curved Teak & Carved-Stone Garden Bench at [-2.15, 0.0, 0.85] facing the pond
    let bc = [-2.15_f32, 0.0, 0.85];
    let yaw = 0.58_f32;
    let (sy, cy) = yaw.sin_cos();
    let xform = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        [bc[0] + lx * cy + lz * sy, ly, bc[2] - lx * sy + lz * cy]
    };
    for &lx in &[-0.58_f32, 0.58] {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: xform(lx, 0.0, 0.0),
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.385, 0.0],
            radii: [0.15, 0.11, 0.095, 0.12],
            tjunc: 0.0,
            color_a: [0.46, 0.44, 0.38],
            color_b: [0.58, 0.55, 0.49],
            rough: 0.72,
            mat: TSplineMatTag::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
    }
    // Bench seat & contoured backrest (`BicubicPatch`, edge_trim=0.0 so full planks render cleanly!)
    push_bicubic_patch(
        ts,
        xform(-0.76, 0.43, -0.22),
        xform(0.76, 0.43, -0.22),
        xform(-0.76, 0.42, 0.26),
        xform(0.76, 0.42, 0.26),
        [0.01, 0.02, 0.01, -0.02, 0.0, -0.02, 0.03, 0.04, 0.03],
        0.04,
        0.0,
        1.25,
        [0.36, 0.21, 0.11],
        [0.54, 0.34, 0.18],
        0.48,
        0.0,
        0.22,
        0.18,
        0,
        0.04,
        TSplineMatTag::WoodBark,
    );
    push_bicubic_patch(
        ts,
        xform(-0.76, 0.46, -0.22),
        xform(0.76, 0.46, -0.22),
        xform(-0.76, 0.94, -0.34),
        xform(0.76, 0.94, -0.34),
        [0.0, 0.03, 0.0, 0.0, 0.05, 0.0, 0.01, 0.04, 0.01],
        0.05,
        0.0,
        1.25,
        [0.34, 0.19, 0.10],
        [0.52, 0.31, 0.16],
        0.50,
        0.0,
        0.20,
        0.22,
        0,
        0.04,
        TSplineMatTag::WoodBark,
    );

    // 2. Sculpted Arching Ornamental Fern Fronds (`BicubicPatch`, `edge_trim: 0.92`, `FoliageSss`)
    let fern_spots = [
        [-2.75_f32, 0.04, 0.15, 0.55],
        [-2.45, 0.04, -0.25, -0.35],
        [0.52, 0.04, -1.62, 1.10],
        [3.05, 0.04, 0.72, -1.20],
    ];
    for &[fx, fy, fz, ang] in &fern_spots {
        let (sa, ca) = ang.sin_cos();
        let tip_x = fx + ca * 0.58;
        let tip_z = fz + sa * 0.58;
        let rx = -sa * 0.18;
        let rz = ca * 0.18;
        let wave = 0.02 * fast_sin(time * 1.4 + fx);
        push_bicubic_patch(
            ts,
            [fx - rx, fy, fz - rz],
            [fx + rx, fy, fz + rz],
            [tip_x - rx, fy + 0.22 + wave, tip_z - rz],
            [tip_x + rx, fy + 0.22 + wave, tip_z + rz],
            [0.0, 0.18, 0.0, 0.08, 0.28, 0.08, -0.06, 0.04, -0.06],
            0.12,
            0.92,
            1.28,
            [0.10, 0.36, 0.09],
            [0.24, 0.58, 0.16],
            0.46,
            0.55,
            0.18,
            0.35,
            0,
            0.04,
            TSplineMatTag::FoliageSss,
        );
    }

    // 3. Three Glazed Terracotta / Celadon Garden Amphorae (grounded y = 0.0)
    let urns = [
        ([-1.95_f32, 0.0, -2.45], [0.58, 0.26, 0.14], [0.76, 0.38, 0.20], TSplineMatTag::TerraceStone, [0.46, 0.32, 0.88]),
        ([1.95, 0.0, -2.50], [0.22, 0.48, 0.44], [0.36, 0.68, 0.62], TSplineMatTag::PorcelainGlaze, [0.36, 0.58, 0.96]),
        ([-1.42, 0.0, 2.05], [0.62, 0.28, 0.16], [0.78, 0.40, 0.22], TSplineMatTag::TerraceStone, [0.96, 0.46, 0.32]),
    ];
    for &(pos, col_a, col_b, mat, bloom_col) in &urns {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: pos,
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.64, 0.0],
            radii: [0.22, 0.30, 0.18, 0.22],
            tjunc: 0.0,
            color_a: col_a,
            color_b: col_b,
            rough: if mat == TSplineMatTag::PorcelainGlaze { 0.14 } else { 0.56 },
            clearcoat: 0.65,
            mat,
            cast_shadow: true,
            ..Default::default()
        });
        push_flower_cluster(
            ts,
            [pos[0], 0.68, pos[2]],
            7,
            0.23,
            0.13,
            bloom_col,
            [1.0, 0.92, 0.88],
            0.25,
        );
    }

    // 4. Botanical Flowerbeds (lavender, hydrangeas, marigolds) with leafy cutout cushions
    let flower_beds = [
        ([-1.65_f32, 0.02, -0.35], [0.44, 0.26, 0.78], [0.64, 0.46, 0.96], 0.34),
        ([-1.92, 0.02, -0.95], [0.42, 0.24, 0.74], [0.62, 0.44, 0.94], 0.32),
        ([-1.32, 0.02, -1.65], [0.94, 0.62, 0.14], [1.00, 0.84, 0.32], 0.28),
        ([1.28, 0.02, -2.02], [0.34, 0.52, 0.92], [0.66, 0.80, 0.99], 0.34),
        ([2.85, 0.02, 0.95], [0.92, 0.22, 0.36], [1.00, 0.62, 0.70], 0.30),
        ([0.85, 0.02, 1.35], [0.94, 0.68, 0.18], [1.00, 0.88, 0.40], 0.26),
    ];
    for (fi, &(pos, col_a, col_b, sc)) in flower_beds.iter().enumerate() {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [pos[0], 0.0, pos[2]],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, sc * 0.98, 0.0],
            radii: [sc * 1.10, sc * 0.98, sc * 0.66, 0.008],
            tjunc: 0.98,
            color_a: [0.08, 0.24, 0.06],
            color_b: [0.16, 0.42, 0.11],
            rough: 0.68,
            sss: 0.46,
            detail_amp: 0.36,
            detail_freq: 15.0,
            mat: TSplineMatTag::FoliageSss,
            cast_shadow: true,
            ..Default::default()
        });
        for b in 0..4usize {
            let ang = (fi as f32) * 1.1 + (b as f32) * 1.57;
            let bx = pos[0] + ang.cos() * (sc * 0.48);
            let bz = pos[2] + ang.sin() * (sc * 0.48);
            push_flower_cluster(
                ts,
                [bx, sc * 0.84, bz],
                5,
                0.17,
                0.10,
                col_a,
                col_b,
                0.28,
            );
        }
    }

    // 5. Three Yukimi Stone Garden Lanterns with Strictly Spherical `LanternGlow` Orbs
    let lantern_coords = [
        ([0.22_f32, 0.0, 0.62], 0.44_f32),
        ([2.28, 0.0, -2.05], 0.48),
        ([-0.18, 0.0, -4.10], 0.48),
    ];
    let orb_emissive = if mood_idx == 2 { 2.75 } else if mood_idx == 1 { 1.65 } else { 1.15 };
    for &(l_base, orb_y) in &lantern_coords {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: l_base,
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, orb_y - 0.08, 0.0],
            radii: [0.18, 0.14, 0.10, 0.15],
            tjunc: 0.0,
            color_a: [0.28, 0.31, 0.24],
            color_b: [0.46, 0.44, 0.38],
            rough: 0.80,
            mat: TSplineMatTag::MossStone,
            cast_shadow: true,
            ..Default::default()
        });
        push_orb_glow(
            ts,
            [l_base[0], orb_y, l_base[2]],
            0.095,
            [1.0, 0.78, 0.38],
            orb_emissive,
        );
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: l_base,
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [orb_y + 0.09, orb_y + 0.29, 0.0],
            radii: [0.25, 0.18, 0.09, 0.008],
            tjunc: 0.0,
            color_a: [0.26, 0.30, 0.22],
            color_b: [0.48, 0.46, 0.40],
            rough: 0.76,
            mat: TSplineMatTag::MossStone,
            cast_shadow: true,
            ..Default::default()
        });
    }
}

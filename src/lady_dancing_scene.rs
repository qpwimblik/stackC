//! EcstaticaHF Pure Closed-Form Analytic Hyper-Focal T-Spline Dancing Lady Showcase (`lady_dancing.sae`).
//!
//! Zero triangles (`active_tris() == 0`), zero ellipsoids (`active_ellipsoids() == 0`),
//! zero ray marching (`active_march_steps() == 0`): every anatomical limb, craniofacial feature,
//! Marschner hair tress, articulated pointe shoe, and swirling silk gown panel is sculpted natively
//! from closed-form analytic `HfTSplineSoA` primitives (`SweptTube`, `RevolutionLathe`, `SurfaceSheet`),
//! tile-binned via `TSplineTileGrid`, smoothly fused via `smin_hf` joints, and rendered on an
//! animated Grand Opera Ballroom stage (`showcase_env == 4`) with volumetric golden stage motes.

use std::time::Instant;

use crate::ecstatica_engine::{
    add3, dot3, fast_sin, mul3, norm3, sub3, CameraFrame, EllipsoidSoA, ExhaustPlume, HfTSplineSoA,
    LanternLight, RenderParams, TrackSpline, VolParticulate, MAX_ELLIPSOIDS,
};
use crate::ecstatica_scene_common::{
    apply_orbit_reset, build_showcase_render_params, compute_orbit_camera_frame, screen_ray_dir,
    update_hover_cursor, HoverCursorSpec, ShowcaseRenderSpec,
};
use crate::hf_hypertsr::{halton_jitter_23, SparseRadianceProbeCache};
use crate::hf_particulate::{
    FieldController, FieldControllerKind, FieldDiagnostics, HfParticulateField, StrandSoA,
    StrandStepStats,
};
use crate::hf_physics_xpbd::{HfBrickField, XpbdWorld};
use crate::hyperfocal::{
    hf_anim_focus_ease_f32, hf_ballistic_drag_pos, smoothstep_f64,
};
pub use crate::lady_dancing_anatomy::{
    build_lady_anatomy_tsplines, rot_y, rot_yxz, BallroomMood, DanceStyle, LadyPoseCtx,
    LimbPoints, DANCE_STYLE_NAMES,
};

pub const BALLROOM_MOODS: [BallroomMood; 4] = [
    BallroomMood {
        name: "Grand Opera Gold",
        sun_dir: [0.54, 0.58, 0.61],
        sun_col: [1.46, 1.18, 0.88],
        sky_zenith: [0.05, 0.04, 0.11],
        sky_horizon: [0.36, 0.24, 0.16],
        sun_glow_col: [1.28, 0.92, 0.52],
        fog_col: [0.18, 0.12, 0.10],
        dress_dark: [0.16, 0.012, 0.028],
        dress_light: [0.58, 0.048, 0.088],
        ribbon_col: [0.96, 0.74, 0.38],
        exposure: 1.08,
    },
    BallroomMood {
        name: "Moonlit Conservatory",
        sun_dir: [-0.57, 0.54, 0.61],
        sun_col: [1.10, 1.28, 1.58],
        sky_zenith: [0.03, 0.06, 0.17],
        sky_horizon: [0.22, 0.34, 0.56],
        sun_glow_col: [0.80, 0.98, 1.38],
        fog_col: [0.14, 0.20, 0.34],
        dress_dark: [0.04, 0.09, 0.28],
        dress_light: [0.16, 0.32, 0.64],
        ribbon_col: [0.78, 0.90, 1.00],
        exposure: 1.06,
    },
    BallroomMood {
        name: "Sunlit Atelier",
        sun_dir: [0.62, 0.52, 0.58],
        sun_col: [1.38, 1.22, 1.02],
        sky_zenith: [0.12, 0.24, 0.44],
        sky_horizon: [0.56, 0.48, 0.40],
        sun_glow_col: [1.24, 1.00, 0.74],
        fog_col: [0.42, 0.38, 0.36],
        dress_dark: [0.42, 0.17, 0.22],
        dress_light: [0.76, 0.42, 0.46],
        ribbon_col: [0.96, 0.78, 0.66],
        exposure: 0.98,
    },
    BallroomMood {
        name: "Velvet Starlight",
        sun_dir: [-0.46, 0.62, 0.63],
        sun_col: [1.36, 1.12, 1.48],
        sky_zenith: [0.05, 0.02, 0.12],
        sky_horizon: [0.28, 0.16, 0.34],
        sun_glow_col: [1.18, 0.84, 0.68],
        fog_col: [0.16, 0.10, 0.22],
        dress_dark: [0.20, 0.03, 0.18],
        dress_light: [0.62, 0.14, 0.44],
        ribbon_col: [0.98, 0.82, 0.56],
        exposure: 1.10,
    },
];

#[derive(Clone, Copy)]
pub struct SparkleBurst {
    pub pos: [f32; 3],
    pub spawn_time: f32,
    pub dur: f32,
    pub col: [f32; 3],
    pub seed: f32,
}

pub struct LadyDancingState {
    pub style: DanceStyle,
    pub mood_idx: usize,
    pub time: f32,
    pub paused: bool,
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
    pub sparkles: Vec<SparkleBurst>,
    pub sp_seq: u32,
    pub tsplines: HfTSplineSoA,
    pub soa: EllipsoidSoA,
    pub track: TrackSpline,
    pub lanterns: Vec<LanternLight>,
    pub plumes: Vec<crate::ecstatica_engine::ExhaustPlume>,
    pub motes: Vec<VolParticulate>,
    pub particulate_field: HfParticulateField,
    pub brick_field: HfBrickField,
    pub field_controllers: Vec<FieldController>,
    pub last_field_diag: FieldDiagnostics,
    pub strands: StrandSoA,
    pub last_strand_stats: StrandStepStats,
    pub xpbd_cloth: XpbdWorld,
    pub gi_probes: SparseRadianceProbeCache,
    pub xpbd_skirt_pts: [[f32; 3]; 16],
    pub xpbd_ribbon_l: [[f32; 3]; 7],
    pub xpbd_ribbon_r: [[f32; 3]; 7],
    pub gi_bounce_col: [f32; 3],
    pub xpbd_nodes: usize,
    pub xpbd_asleep: usize,
    pub gi_probes_active: usize,
    pub brick_skip_pct: f32,
    pub beat_phase: f32,
    pub last_pelvis: [f32; 3],
    pub last_anim_us: f64,
}

fn build_dance_controllers(
    pelvis: [f32; 3],
    t: f32,
    hover_world: [f32; 3],
    hover_vel: [f32; 3],
    hover_strength: f32,
) -> Vec<FieldController> {
    let mut ctrls = vec![
        FieldController {
            pos: [pelvis[0], pelvis[1] + 0.15, pelvis[2]],
            dir: norm3([-fast_sin(t * 2.2), 0.32, (t * 2.2).cos()]),
            radius: 2.6,
            strength: 2.8,
            freq: 1.5,
            density_emit: 0.92,
            ecc: 1.18,
            focus: 1.32,
            kind: FieldControllerKind::Vortex,
        },
        FieldController {
            pos: [pelvis[0], 0.18, pelvis[2]],
            dir: [0.0, 1.0, 0.0],
            radius: 3.4,
            strength: 2.6,
            freq: 0.0,
            density_emit: 0.0,
            ecc: 1.18,
            focus: 1.32,
            kind: FieldControllerKind::BoundaryDeflector,
        },
    ];
    if hover_strength > 0.05 {
        let dir_h = [hover_vel[0], hover_vel[1] + 0.35, hover_vel[2]];
        ctrls.push(FieldController {
            pos: hover_world,
            dir: norm3(dir_h),
            radius: 1.85,
            strength: 2.2 * hover_strength.min(2.0),
            freq: 2.4,
            density_emit: 0.65,
            ecc: 1.18,
            focus: 1.32,
            kind: FieldControllerKind::Vortex,
        });
    }
    ctrls
}

impl LadyDancingState {
    pub fn new(style_idx: usize, mood_idx: usize) -> Self {
        let style = DanceStyle::from_index(style_idx);
        let pelvis0 = [0.0, 0.96, 0.0];
        let field_controllers = build_dance_controllers(pelvis0, 0.0, [0.0; 3], [0.0; 3], 0.0);
        let mut particulate_field = HfParticulateField::new([0.0, 1.25, 0.0], [5.5, 4.0, 5.5], 8, 6, 8, 1.18, 1.32);
        let last_field_diag = particulate_field.update_from_controllers(&field_controllers, 0.0, 2, 0.14);
        let mut brick_field = HfBrickField::from_field(&particulate_field);
        let (_, _, brick_skip_pct) = brick_field.project_divergence_multigrid(2);
        let strands = StrandSoA::spawn_coat(18, 6, [0.0, 1.62, -0.05], 0.24, 0.068, 19);
        let last_strand_stats = StrandStepStats::default();
        let xpbd_cloth = init_lady_xpbd_world(pelvis0, 0.0, style);
        let xpbd_nodes = xpbd_cloth.pos.len();
        let mut gi_probes = SparseRadianceProbeCache::new(256, 0.55);
        let mood = &BALLROOM_MOODS[mood_idx % BALLROOM_MOODS.len()];
        let gi_bounce_col = update_lady_gi_probes(&mut gi_probes, pelvis0, mood);
        let gi_probes_active = gi_probes.occupied;
        let mut st = Self {
            style,
            mood_idx: mood_idx % BALLROOM_MOODS.len(),
            time: 0.0,
            paused: false,
            auto_orbit: false,
            hud_visible: true,
            yaw: 0.16,
            pitch: 0.07,
            dist: 3.55,
            pan_x: 0.0,
            pan_y: 0.0,
            target_base: [0.0, 0.96, 0.0],
            hover_world: [0.0, 1.25, 0.3],
            hover_vel: [0.0; 3],
            hover_strength: 0.0,
            hover_active: false,
            sparkles: Vec::with_capacity(6),
            sp_seq: 0,
            tsplines: HfTSplineSoA::with_capacity(512),
            soa: EllipsoidSoA::with_capacity(MAX_ELLIPSOIDS),
            track: TrackSpline::empty(),
            lanterns: Vec::with_capacity(8),
            plumes: Vec::with_capacity(6),
            motes: Vec::with_capacity(96),
            particulate_field,
            brick_field,
            field_controllers,
            last_field_diag,
            strands,
            last_strand_stats,
            xpbd_cloth,
            gi_probes,
            xpbd_skirt_pts: [[0.0; 3]; 16],
            xpbd_ribbon_l: [[0.0; 3]; 7],
            xpbd_ribbon_r: [[0.0; 3]; 7],
            gi_bounce_col,
            xpbd_nodes,
            xpbd_asleep: 0,
            gi_probes_active,
            brick_skip_pct,
            beat_phase: 0.0,
            last_pelvis: pelvis0,
            last_anim_us: 0.0,
        };
        let (head_piv, head_yaw) = compute_head_piv_and_yaw(style, 0.0);
        st.sync_strands_to_head(head_piv, head_yaw, true);
        st.last_strand_stats = st.strands.step_serial(&st.particulate_field, &[], 0.016, 1.65, 0.14, 2);
        st.reset_camera();
        st.sync_xpbd_and_extract(0.016, true);
        st.rebuild_scene();
        st
    }

    fn sync_strands_to_head(&mut self, head_piv: [f32; 3], head_yaw: f32, snap_all: bool) {
        let ns = self.strands.n_strands;
        let segs = self.strands.segs_per_strand;
        let rl = self.strands.rest_len;
        let span = ns.saturating_sub(1).max(1) as f32;
        for s in 0..ns {
            let frac = (s as f32) / span;
            let arc = -1.25 + frac * 2.50;
            let local_root = [
                arc.sin() * 0.062,
                0.136 - ((s % 3) as f32) * 0.008,
                -0.024 - arc.cos().abs() * 0.044,
            ];
            let root = add3(head_piv, rot_y(local_root, head_yaw));
            let dir = norm3(rot_y([arc.sin() * 0.22, -0.92, -0.32], head_yaw));
            self.strands.rx[s] = dir[0];
            self.strands.ry[s] = dir[1];
            self.strands.rz[s] = dir[2];
            let base_id = s * segs;
            let dx = root[0] - self.strands.px[base_id];
            let dy = root[1] - self.strands.py[base_id];
            let dz = root[2] - self.strands.pz[base_id];
            let force_snap = snap_all || (dx * dx + dy * dy + dz * dz) > 0.03;
            if force_snap {
                for k in 0..segs {
                    let id = base_id + k;
                    let dist = (k as f32) * rl;
                    let p = [root[0] + dir[0] * dist, root[1] + dir[1] * dist, root[2] + dir[2] * dist];
                    self.strands.px[id] = p[0];
                    self.strands.py[id] = p[1];
                    self.strands.pz[id] = p[2];
                    self.strands.prev_x[id] = p[0];
                    self.strands.prev_y[id] = p[1];
                    self.strands.prev_z[id] = p[2];
                    self.strands.tx[id] = dir[0];
                    self.strands.ty[id] = dir[1];
                    self.strands.tz[id] = dir[2];
                }
            } else {
                self.strands.px[base_id] = root[0];
                self.strands.py[base_id] = root[1];
                self.strands.pz[base_id] = root[2];
                self.strands.prev_x[base_id] = root[0];
                self.strands.prev_y[base_id] = root[1];
                self.strands.prev_z[base_id] = root[2];
            }
        }
    }

    pub fn active_tris(&self) -> usize {
        0
    }

    pub fn active_ellipsoids(&self) -> usize {
        self.soa.count
    }

    pub fn active_march_steps(&self) -> usize {
        0
    }

    pub fn active_tsplines(&self) -> usize {
        self.tsplines.count
    }

    pub fn active_sparkle_count(&self) -> usize {
        self.sparkles.len()
    }

    pub fn switch_style(&mut self, style: DanceStyle) {
        if self.style != style {
            self.style = style;
            self.sparkles.clear();
            self.hover_strength = 0.0;
            self.hover_active = false;
            let (head_piv, head_yaw) = compute_head_piv_and_yaw(style, self.time);
            self.sync_strands_to_head(head_piv, head_yaw, true);
            self.last_strand_stats = self.strands.step_serial(&self.particulate_field, &[], 0.016, 1.65, 0.14, 2);
            self.reset_camera();
            self.sync_xpbd_and_extract(0.016, true);
            self.rebuild_scene();
        }
    }

    pub fn next_style(&mut self) {
        self.switch_style(DanceStyle::from_index(self.style.index() + 1));
    }

    pub fn prev_style(&mut self) {
        self.switch_style(DanceStyle::from_index(self.style.index() + DanceStyle::COUNT - 1));
    }

    pub fn reset_camera(&mut self) {
        self.reset_lady_camera();
    }

    fn reset_lady_camera(&mut self) {
        let pose = match self.style {
            DanceStyle::BalletPirouette => ([0.0, 0.98, 0.0], 0.20, 0.06, 2.85),
            DanceStyle::VienneseWaltz => ([0.0, 0.96, 0.0], 0.22, 0.08, 3.30),
            DanceStyle::SilkRibbonFlow => ([0.0, 1.00, 0.0], -0.14, 0.07, 3.15),
        };
        apply_orbit_reset(&mut self.pan_x, &mut self.pan_y, &mut self.target_base, &mut self.yaw, &mut self.pitch, &mut self.dist, pose);
    }

    fn ray_from_screen(norm_x: f32, norm_y: f32, cam: &CameraFrame) -> [f32; 3] {
        screen_ray_dir(norm_x, norm_y, cam)
    }

    pub fn on_mouse_hover(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame, dt: f32) {
        self.handle_lady_mouse_hover(norm_x, norm_y, cam, dt);
    }

    fn handle_lady_mouse_hover(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame, dt: f32) {
        update_hover_cursor(
            norm_x,
            norm_y,
            cam,
            dt,
            HoverCursorSpec {
                target_pos: self.last_pelvis,
                min_denom: 0.20,
                min_depth: 1.5,
                t_min: 1.0,
                t_max: 16.0,
                max_speed: 12.0,
                boost_max: 2.2,
                min_floor_strength: 0.9,
                strength_gain: 0.45,
                max_strength: 2.2,
                init_vel: [0.35, 0.20, 0.0],
                init_strength: 1.1,
            },
            &mut self.hover_active,
            &mut self.hover_world,
            &mut self.hover_vel,
            &mut self.hover_strength,
        );
        self.rebuild_scene();
    }

    pub fn trigger_sparkle_at_screen(&mut self, norm_x: f32, norm_y: f32, cam: &CameraFrame) {
        let rd = Self::ray_from_screen(norm_x, norm_y, cam);
        let denom = dot3(rd, cam.fwd).max(0.25);
        let tgt_depth = dot3(sub3(self.last_pelvis, cam.eye), cam.fwd).max(1.5);
        let t_sp = (tgt_depth / denom).clamp(1.2, 12.0);
        let mut p = add3(cam.eye, mul3(rd, t_sp));
        p[1] = p[1].clamp(0.45, 3.2);
        if self.sparkles.len() >= 6 {
            self.sparkles.remove(0);
        }
        self.sp_seq = self.sp_seq.wrapping_add(1);
        let mood = &BALLROOM_MOODS[self.mood_idx];
        self.sparkles.push(SparkleBurst {
            pos: p,
            spawn_time: self.time,
            dur: 2.0,
            col: mood.ribbon_col,
            seed: (self.sp_seq as f32) * 2.17 + self.time,
        });
        self.update_dance_lights_and_volumes();
    }

    pub fn spawn_demo_sparkles(&mut self) {
        self.sparkles.clear();
        let mood = &BALLROOM_MOODS[self.mood_idx];
        self.sparkles.push(SparkleBurst {
            pos: [self.last_pelvis[0] + 0.55, self.last_pelvis[1] + 0.65, self.last_pelvis[2] - 0.15],
            spawn_time: self.time,
            dur: 2.2,
            col: mood.ribbon_col,
            seed: 1.7,
        });
        self.update_dance_lights_and_volumes();
    }

    pub fn step(&mut self, dt: f32) {
        let dt_c = dt.clamp(0.0, 0.05);
        if !self.paused {
            self.time += dt_c;
        }
        if self.auto_orbit {
            self.yaw += dt_c * 0.42;
        }
        if self.hover_strength > 0.001 {
            self.hover_strength = (self.hover_strength - dt_c * 1.15).max(0.0);
            if self.hover_strength <= 0.005 {
                self.hover_active = false;
            }
        }
        let cur_t = self.time;
        self.sparkles.retain(|sp| cur_t >= sp.spawn_time - 0.1 && (cur_t - sp.spawn_time) < sp.dur);
        self.field_controllers = build_dance_controllers(
            self.last_pelvis,
            self.time,
            self.hover_world,
            self.hover_vel,
            self.hover_strength,
        );
        self.last_field_diag =
            self.particulate_field.update_from_controllers(&self.field_controllers, self.time, 2, 0.14);
        self.brick_field = HfBrickField::from_field(&self.particulate_field);
        let (_, _, skip_pct) = self.brick_field.project_divergence_multigrid(2);
        self.brick_skip_pct = skip_pct;
        let bpm = match self.style {
            DanceStyle::BalletPirouette => 116.0_f32,
            DanceStyle::VienneseWaltz => 162.0_f32,
            DanceStyle::SilkRibbonFlow => 96.0_f32,
        };
        self.beat_phase = (self.time * bpm / 60.0).fract();
        let (head_piv, head_yaw) = compute_head_piv_and_yaw(self.style, self.time);
        self.sync_strands_to_head(head_piv, head_yaw, false);
        self.last_strand_stats =
            self.strands.step_serial(&self.particulate_field, &[], dt_c.max(0.008), 1.65, 0.14, 2);
        self.sync_xpbd_and_extract(dt_c.max(0.008), false);
        let mood = &BALLROOM_MOODS[self.mood_idx];
        self.gi_bounce_col = update_lady_gi_probes(&mut self.gi_probes, self.last_pelvis, mood);
        self.gi_probes_active = self.gi_probes.occupied;
        self.rebuild_scene();
    }

    pub fn camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        self.build_lady_camera_frame(w, h)
    }

    /// Returns a camera frame with Halton `(2,3)` sub-pixel jitter for temporal HyperTSR accumulation.
    pub fn camera_frame_jittered(&self, w: usize, h: usize, frame_idx: u32) -> CameraFrame {
        let mut cam = self.build_lady_camera_frame(w, h);
        let (jx, jy) = halton_jitter_23(frame_idx);
        let dx = (jx / (w.max(1) as f32)) * 2.0 * cam.aspect * cam.tan_half_fov;
        let dy = (jy / (h.max(1) as f32)) * 2.0 * cam.tan_half_fov;
        cam.fwd = norm3([
            cam.fwd[0] + cam.right[0] * dx + cam.up[0] * dy,
            cam.fwd[1] + cam.right[1] * dx + cam.up[1] * dy,
            cam.fwd[2] + cam.right[2] * dx + cam.up[2] * dy,
        ]);
        cam
    }

    fn sync_xpbd_and_extract(&mut self, dt: f32, snap_all: bool) {
        let rig = compute_dance_rig(self.style, self.time);
        let (wr_l, wr_r, ht_l, ht_r, el_l, el_r) = compute_arm_points(&rig, self.style, self.time);
        let pelvis = rig.pelvis_world;
        let torso_ax = norm3(sub3(rig.neck_b_w, pelvis));
        let torso_h = dot3(sub3(rig.neck_b_w, pelvis), torso_ax).max(0.32);
        let waist = add3(pelvis, mul3(torso_ax, torso_h * 0.20));
        let (s_len, br1, br2, br3) = match self.style {
            DanceStyle::BalletPirouette => (0.44_f32, 0.22 + rig.skirt_flare * 0.10, 0.36 + rig.skirt_flare * 0.14, 0.44 + rig.skirt_flare * 0.16),
            DanceStyle::VienneseWaltz => (0.90_f32, 0.21 + rig.skirt_flare * 0.10, 0.42 + rig.skirt_flare * 0.18, 0.64 + rig.skirt_flare * 0.22),
            DanceStyle::SilkRibbonFlow => (0.66_f32, 0.22 + rig.skirt_flare * 0.10, 0.38 + rig.skirt_flare * 0.16, 0.52 + rig.skirt_flare * 0.20),
        };
        // Particles 0..24: 8 skirt petals x 3 nodes (root pinned on waist, mid, hem)
        for pi in 0..8usize {
            let base = pi * 3;
            let ang = rig.body_yaw + (pi as f32) * (std::f32::consts::TAU / 8.0);
            let (sa, ca) = ang.sin_cos();
            let root = [waist[0] + ca * 0.098, waist[1], waist[2] + sa * 0.098];
            let lag_a = ang - 0.28 * rig.spin_rate;
            let (ls, lc) = lag_a.sin_cos();
            let mid_t = [waist[0] + lc * (br1 * 1.08), waist[1] - s_len * 0.46, waist[2] + ls * (br1 * 1.08)];
            let hem_t = [waist[0] + lc * (br2 * 1.06 + 0.02 * br3), waist[1] - s_len * 0.88, waist[2] + ls * (br2 * 1.06 + 0.02 * br3)];
            if base + 2 < self.xpbd_cloth.pos.len() {
                self.xpbd_cloth.pos[base] = root;
                self.xpbd_cloth.prev_pos[base] = root;
                self.xpbd_cloth.vel[base] = [0.0; 3];
                if snap_all {
                    self.xpbd_cloth.pos[base + 1] = mid_t;
                    self.xpbd_cloth.prev_pos[base + 1] = mid_t;
                    self.xpbd_cloth.vel[base + 1] = [0.0; 3];
                    self.xpbd_cloth.pos[base + 2] = hem_t;
                    self.xpbd_cloth.prev_pos[base + 2] = hem_t;
                    self.xpbd_cloth.vel[base + 2] = [0.0; 3];
                } else {
                    for (k, tgt) in [(1usize, mid_t), (2usize, hem_t)] {
                        let idx = base + k;
                        let (bv, _) = self.brick_field.sample_vel_rho_avx2(self.xpbd_cloth.pos[idx]);
                        let pull = sub3(tgt, self.xpbd_cloth.pos[idx]);
                        let gain = if k == 1 { 18.0 } else { 11.0 };
                        self.xpbd_cloth.vel[idx][0] += (pull[0] * gain + bv[0] * 0.25) * dt;
                        self.xpbd_cloth.vel[idx][1] += (pull[1] * gain + bv[1] * 0.10) * dt;
                        self.xpbd_cloth.vel[idx][2] += (pull[2] * gain + bv[2] * 0.25) * dt;
                        if self.hover_strength > 0.05 {
                            let dv = sub3(self.xpbd_cloth.pos[idx], self.hover_world);
                            let d2 = dot3(dv, dv) + 0.08;
                            if d2 < 2.2 {
                                let push = self.hover_strength * 2.2 / d2;
                                let dn = norm3(dv);
                                self.xpbd_cloth.vel[idx][0] += (dn[0] * push + self.hover_vel[0] * 0.3) * dt;
                                self.xpbd_cloth.vel[idx][1] += (dn[1] * push * 0.4) * dt;
                                self.xpbd_cloth.vel[idx][2] += (dn[2] * push + self.hover_vel[2] * 0.3) * dt;
                            }
                        }
                        self.xpbd_cloth.vel[idx] = mul3(self.xpbd_cloth.vel[idx], 0.90);
                    }
                }
            }
        }
        // Particles 24..31 (Left ribbon) & 31..38 (Right ribbon)
        let _ = (wr_l, wr_r);
        for (side_i, &(ht, el, s_sgn)) in [(ht_l, el_l, -1.0_f32), (ht_r, el_r, 1.0_f32)].iter().enumerate() {
            let base = 24 + side_i * 7;
            let wand_dir = norm3(add3(sub3(ht, el), [s_sgn * 0.20, 0.24, 0.05]));
            let wand_tip = add3(ht, mul3(wand_dir, 0.19));
            if base + 6 < self.xpbd_cloth.pos.len() {
                self.xpbd_cloth.pos[base] = wand_tip;
                self.xpbd_cloth.prev_pos[base] = wand_tip;
                self.xpbd_cloth.vel[base] = [0.0; 3];
                for ki in 1..7usize {
                    let u = (ki as f32) / 6.0;
                    let ph = self.time * 3.4 - u * 4.2 + s_sgn * 0.9;
                    let tgt = add3(wand_tip, [
                        s_sgn * (0.34 * u + 0.24 * fast_sin(u * 2.8)) + 0.05 * u * fast_sin(ph),
                        0.18 * fast_sin(u * std::f32::consts::PI) - 0.14 * u * u,
                        -0.28 * u + 0.14 * (u * 3.2 + ph * 0.35).cos(),
                    ]);
                    let idx = base + ki;
                    if snap_all {
                        self.xpbd_cloth.pos[idx] = tgt;
                        self.xpbd_cloth.prev_pos[idx] = tgt;
                        self.xpbd_cloth.vel[idx] = [0.0; 3];
                    } else {
                        let (bv, _) = self.brick_field.sample_vel_rho_avx2(self.xpbd_cloth.pos[idx]);
                        let pull = sub3(tgt, self.xpbd_cloth.pos[idx]);
                        self.xpbd_cloth.vel[idx][0] += (pull[0] * 14.0 + bv[0] * 0.35) * dt;
                        self.xpbd_cloth.vel[idx][1] += (pull[1] * 14.0 + bv[1] * 0.18) * dt;
                        self.xpbd_cloth.vel[idx][2] += (pull[2] * 14.0 + bv[2] * 0.35) * dt;
                        self.xpbd_cloth.vel[idx] = mul3(self.xpbd_cloth.vel[idx], 0.89);
                    }
                }
            }
        }
        let empty_ts = HfTSplineSoA::with_capacity(0);
        self.xpbd_cloth.step_with_tsplines(dt, 2, [0.0, -3.6, 0.0], 0.04, &empty_ts);
        self.xpbd_nodes = self.xpbd_cloth.pos.len();
        self.xpbd_asleep = self.xpbd_cloth.asleep_count;
        for pi in 0..8usize {
            let base = pi * 3;
            if base + 2 < self.xpbd_cloth.pos.len() {
                self.xpbd_skirt_pts[pi * 2] = self.xpbd_cloth.pos[base + 1];
                self.xpbd_skirt_pts[pi * 2 + 1] = self.xpbd_cloth.pos[base + 2];
            }
        }
        for ki in 0..7usize {
            if 24 + ki < self.xpbd_cloth.pos.len() {
                self.xpbd_ribbon_l[ki] = self.xpbd_cloth.pos[24 + ki];
            }
            if 31 + ki < self.xpbd_cloth.pos.len() {
                self.xpbd_ribbon_r[ki] = self.xpbd_cloth.pos[31 + ki];
            }
        }
    }

    fn build_lady_camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        compute_orbit_camera_frame(
            self.target_base,
            self.pan_x,
            self.pan_y,
            self.yaw,
            self.pitch,
            self.dist,
            -0.35,
            1.15,
            0.35,
            0.28,
            46.0,
            w,
            h,
        )
    }

    pub fn render_params(&self, cam: &CameraFrame) -> RenderParams {
        self.build_lady_render_params(cam)
    }

    fn build_lady_render_params(&self, cam: &CameraFrame) -> RenderParams {
        let mood = &BALLROOM_MOODS[self.mood_idx];
        let foc_ease = hf_anim_focus_ease_f32((self.time * 0.35).fract(), 1.24, 1.0);
        let d_cam = dot3(sub3(self.last_pelvis, cam.eye), cam.fwd).clamp(1.2, 18.0);
        build_showcase_render_params(ShowcaseRenderSpec {
            mood_id: self.mood_idx,
            sun_dir: mood.sun_dir,
            sun_col: mood.sun_col,
            sky_zenith: mood.sky_zenith,
            sky_horizon: mood.sky_horizon,
            sun_glow_col: mood.sun_glow_col,
            fog_col: mood.fog_col,
            water_shallow: [0.08, 0.14, 0.22],
            water_deep: [0.03, 0.05, 0.10],
            star_intensity: 0.0,
            fog_density: 0.0008,
            mist_shafts: 0.22,
            ecc: 1.18 + 0.03 * foc_ease,
            focus: 1.32,
            smin_scale: 0.14,
            focal_dist: d_cam,
            aperture_fstop: 3.4,
            dof_strength: 0.18,
            bloom_strength: 0.22,
            exposure: mood.exposure,
            time: self.time,
            kart_pos: self.last_pelvis,
            harmony_pulse: 0.12 + 0.08 * fast_sin(self.time * 1.8),
            showcase_env: 4,
        })
    }

    fn update_dance_lights_and_volumes(&mut self) {
        let t = self.time;
        let mood = &BALLROOM_MOODS[self.mood_idx];
        let pel = self.last_pelvis;
        self.lanterns.clear();
        self.lanterns.push(LanternLight {
            pos: [-2.35, 2.52, -2.15],
            radius: 6.5,
            col: [1.0, 0.80, 0.44],
            intensity: 0.58,
        });
        self.lanterns.push(LanternLight {
            pos: [2.35, 2.52, -2.15],
            radius: 6.5,
            col: [1.0, 0.78, 0.40],
            intensity: 0.58,
        });
        // Cool twilight sapphire rim/backlight (Mood 0) or warm key rim (Mood 1) contrasting key light
        let rim_col = match self.mood_idx {
            0 => [0.56, 0.74, 1.18],
            1 => [0.95, 0.82, 0.60],
            _ => mood.sun_glow_col,
        };
        self.lanterns.push(LanternLight {
            pos: [pel[0] - 1.15, 2.35, pel[2] - 1.55],
            radius: 6.8,
            col: rim_col,
            intensity: 0.74,
        });
        // Warm overhead Grand Opera chandelier glow (`y = 2.74, z = -2.10`)
        self.lanterns.push(LanternLight {
            pos: [0.0, 2.74, -2.10],
            radius: 6.8,
            col: [1.0, 0.88, 0.62],
            intensity: 0.45,
        });
        // Balanced front-fill light (preserves cheek, nose & collarbone Rembrandt modeling)
        self.lanterns.push(LanternLight {
            pos: [pel[0] + 0.55, 1.85, pel[2] + 2.15],
            radius: 6.2,
            col: [1.0, 0.90, 0.80],
            intensity: 0.24,
        });

        self.plumes.clear();
        for &(ox, oy, oz) in &[
            (-2.15_f32, 3.65_f32, -3.15_f32),
            (-0.75, 3.85, -3.20),
            (0.75, 3.85, -3.20),
            (2.05, 3.65, -3.15),
        ] {
            let origin = [ox, oy, oz];
            let tgt = [pel[0] + ox * 0.22, 0.35, pel[2] + 0.15];
            self.plumes.push(ExhaustPlume {
                origin,
                dir: norm3(sub3(tgt, origin)),
                length: 4.8,
                radius: 0.44,
                intensity: 0.16,
                mach: 0.0,
                core_col: mood.sun_glow_col,
                outer_col: mul3(mood.sun_glow_col, 0.30),
                swirl_vel: 0.16,
            });
        }

        self.motes.clear();
        // 6 Warm glowing candlelight halos seated directly around the candelabra flame tips
        for &cx_c in &[-2.35_f32, 2.35] {
            for &(dx_c, y_fl) in &[(-0.17_f32, 2.50_f32), (0.0, 2.44), (0.17, 2.50)] {
                let flk = 0.90 + 0.10 * fast_sin(t * 7.4 + cx_c + dx_c * 11.0);
                self.motes.push(VolParticulate {
                    pos: [cx_c + dx_c, y_fl, -2.15],
                    vel: [0.0, 0.12, 0.0],
                    radius: 0.028 * flk,
                    alpha: 0.32,
                    temp: 3.4,
                    sub_grain: 0.85,
                    col: [1.0, 0.84, 0.46],
                    lineiness: 0.12,
                });
            }
        }
        // 6 Delicate chandelier sconce flame halos around overhead gilded fixture (`y = 2.94, z = -2.10`)
        for ai in 0..6usize {
            let ang = std::f32::consts::FRAC_PI_6 + (ai as f32) * (std::f32::consts::TAU / 6.0);
            let (sa, ca) = ang.sin_cos();
            let flk = 0.90 + 0.10 * fast_sin(t * 7.1 + ang * 3.0);
            self.motes.push(VolParticulate {
                pos: [ca * 0.48, 2.94, -2.10 + sa * 0.48],
                vel: [0.0, 0.10, 0.0],
                radius: 0.022 * flk,
                alpha: 0.28,
                temp: 3.5,
                sub_grain: 0.85,
                col: [1.0, 0.86, 0.50],
                lineiness: 0.12,
            });
        }
        // 28 Delicate golden bokeh stage highlights drifting softly in the Morton-23 brick vortex field
        for mi in 0..28usize {
            let fm = mi as f32;
            let ang = fm * 2.39996 + t * 0.42;
            let rad = 0.68 + (fm / 28.0) * 1.72;
            let py = 0.22 + ((mi * 7) % 19) as f32 * 0.13 + 0.10 * fast_sin(t * 1.3 + fm);
            let px = pel[0] + ang.cos() * rad;
            let pz = pel[2] + ang.sin() * rad;
            let (bvel, _) = self.brick_field.sample_vel_rho_avx2([px, py, pz]);
            let lum = 0.55 + 0.45 * fast_sin(t * 2.9 + fm * 1.7);
            self.motes.push(VolParticulate {
                pos: [px, py, pz],
                vel: bvel,
                radius: 0.005 + 0.0035 * lum,
                alpha: 0.18 + 0.16 * lum,
                temp: 2.8 + 0.9 * lum,
                sub_grain: 0.95,
                col: mood.ribbon_col,
                lineiness: 0.15,
            });
        }

        for sp in &self.sparkles {
            let age = (t - sp.spawn_time).max(0.0);
            if age >= sp.dur {
                continue;
            }
            let u = (age / sp.dur).clamp(0.0, 1.0);
            let fade = (1.0 - u).powf(1.3);
            for si in 0..16usize {
                if self.motes.len() >= 96 {
                    break;
                }
                let sf = si as f32 + 0.5;
                let phi = sf * 2.39996 + sp.seed;
                let (sps, cps) = phi.sin_cos();
                let zu = 1.0 - 2.0 * sf / 16.0;
                let rxy = (1.0 - zu * zu).max(0.0).sqrt();
                let spd = 1.8 + (si % 4) as f32 * 0.35;
                let v0 = [rxy * cps * spd, zu * spd + 0.85, rxy * sps * spd];
                let disp = hf_ballistic_drag_pos(v0, age, 1.4, 1.25, 1.25);
                self.motes.push(VolParticulate {
                    pos: add3(sp.pos, disp),
                    vel: v0,
                    radius: 0.042 * (1.0 - 0.5 * u),
                    alpha: (0.68 * fade).clamp(0.05, 0.75),
                    temp: 3.4 * fade + 1.4,
                    sub_grain: 1.25,
                    col: sp.col,
                    lineiness: 0.35,
                });
            }
        }
    }

    pub fn rebuild_scene(&mut self) {
        self.rebuild_lady_scene();
    }

    fn rebuild_lady_scene(&mut self) {
        let t0 = Instant::now();
        self.soa.clear();
        self.tsplines.clear();
        let pelvis = build_lady_dancing_tsplines(
            &mut self.tsplines,
            self.style,
            &BALLROOM_MOODS[self.mood_idx],
            self.time,
            self.hover_world,
            self.hover_vel,
            self.hover_strength,
            &self.strands,
            &self.xpbd_skirt_pts,
            &self.xpbd_ribbon_l,
            &self.xpbd_ribbon_r,
            self.gi_bounce_col,
        );
        self.last_pelvis = pelvis;
        self.update_dance_lights_and_volumes();
        self.last_anim_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    }
}

// ===========================================================================
// Forward-Kinematics Choreography Rig -> Pure Analytic Anatomy Sculptor
// ===========================================================================

struct DanceRigKinematics {
    stage_x: f32,
    stage_z: f32,
    body_yaw: f32,
    spin_rate: f32,
    torso_yaw_off: f32,
    torso_pitch: f32,
    torso_roll: f32,
    head_yaw_off: f32,
    head_pitch: f32,
    head_roll: f32,
    arabesque: f32,
    waltz_bob: f32,
    skirt_flare: f32,
    total_head_yaw: f32,
    thigh_yaw_l: f32,
    pelvis_world: [f32; 3],
    neck_b_w: [f32; 3],
    neck_t_w: [f32; 3],
    head_piv_w: [f32; 3],
    hip_l_w: [f32; 3],
    knee_l_w: [f32; 3],
    ankle_l_w: [f32; 3],
    toe_l_w: [f32; 3],
    hip_r_w: [f32; 3],
    knee_r_w: [f32; 3],
    ankle_r_w: [f32; 3],
    toe_r_w: [f32; 3],
}

fn compute_dance_rig(style: DanceStyle, time: f32) -> DanceRigKinematics {
    let focus = 1.32_f32;
    let (
        stage_x,
        stage_z,
        body_yaw,
        spin_rate,
        torso_yaw_off,
        torso_pitch,
        torso_roll,
        head_yaw_off,
        head_pitch,
        head_roll,
        arabesque,
        waltz_bob,
        skirt_flare,
    ) = match style {
        DanceStyle::BalletPirouette => {
            let phase = time * 0.78;
            let ease_spin = 0.5 + hf_anim_focus_ease_f32((time * 0.14).fract(), focus, 1.0);
            let yaw = 0.92 + phase + 0.25 * fast_sin(phase * 0.5) * ease_spin;
            let ara = 0.84 + 0.16 * fast_sin(time * 1.45);
            let rise = 0.04 * fast_sin(time * 1.45);
            (
                0.08 * fast_sin(time * 0.55),
                0.06 * (time * 0.55).cos(),
                yaw,
                0.85 + 0.35 * (time * 1.45).cos(),
                0.08 + 0.08 * fast_sin(time * 1.1),
                0.12 + 0.04 * ara,
                -0.05,
                -0.66 - 0.14 * fast_sin(phase),
                -0.04,
                0.04,
                ara,
                rise,
                0.24 + 0.10 * fast_sin(time * 1.45).abs(),
            )
        }
        DanceStyle::VienneseWaltz => {
            let orb = time * 0.82;
            let beat3 = time * 2.46;
            let bob = 0.050 * (0.5 + 0.5 * fast_sin(beat3));
            let yaw = -orb + 0.48;
            (
                orb.sin() * 0.96,
                (orb.cos() - 0.65) * 0.68,
                yaw,
                1.15,
                0.12,
                0.05 + 0.03 * fast_sin(beat3),
                0.08 * fast_sin(beat3 * 0.5),
                -0.28,
                -0.03,
                -0.06,
                0.14 + 0.12 * (0.5 + 0.5 * fast_sin(beat3 + 0.6)),
                bob,
                0.34 + 0.10 * fast_sin(beat3),
            )
        }
        DanceStyle::SilkRibbonFlow => {
            let cyc = time * 1.35;
            let lat = 0.48 * fast_sin(cyc * 0.7);
            let yaw = -0.32 + 0.55 * fast_sin(cyc * 0.7);
            (
                lat,
                0.16 * (cyc * 0.7).cos(),
                yaw,
                0.68 + 0.45 * (cyc * 0.7).cos().abs(),
                -0.20 * fast_sin(cyc * 0.7),
                0.07 + 0.05 * fast_sin(cyc),
                -0.10 * fast_sin(cyc * 0.7),
                0.18 * fast_sin(cyc * 0.7),
                -0.04,
                0.06 * fast_sin(cyc * 0.7),
                0.16 + 0.14 * (0.5 + 0.5 * fast_sin(cyc)),
                0.03 * fast_sin(cyc * 1.4),
                0.28 + 0.12 * fast_sin(cyc).abs(),
            )
        }
    };

    let neck_base_rel = rot_yxz([0.0, 0.386, -0.010], body_yaw + torso_yaw_off, torso_pitch, torso_roll);
    let neck_top_rel = add3(
        neck_base_rel,
        rot_yxz([0.0, 0.064, -0.005], body_yaw + torso_yaw_off * 0.8 + head_yaw_off * 0.3, torso_pitch * 0.4, torso_roll * 0.4),
    );
    let total_head_yaw = body_yaw + torso_yaw_off + head_yaw_off;
    let head_piv_rel = add3(
        neck_top_rel,
        rot_yxz([0.0, -0.032, 0.010], total_head_yaw, head_pitch, head_roll),
    );

    let hip_l_rel = rot_y([-0.086, -0.032, 0.0], body_yaw);
    let hip_r_rel = rot_y([0.086, -0.032, 0.0], body_yaw);
    let knee_r_rel = add3(hip_r_rel, rot_yxz([-0.018, -0.41, 0.022], body_yaw, -0.04, 0.02));
    let ankle_r_rel = add3(knee_r_rel, rot_yxz([-0.010, -0.40, -0.015], body_yaw, 0.03, 0.01));
    let toe_r_rel = add3(ankle_r_rel, rot_yxz([0.0, -0.148, 0.024], body_yaw, -0.08, 0.0));

    let thigh_yaw_l = body_yaw - 0.20;
    let back_lift = match style {
        DanceStyle::BalletPirouette => 0.86 * arabesque + 0.08,
        DanceStyle::VienneseWaltz => 0.18 + 0.16 * arabesque,
        DanceStyle::SilkRibbonFlow => 0.28 + 0.18 * arabesque,
    };
    let knee_curve = match style {
        DanceStyle::BalletPirouette => 0.12 * arabesque,
        _ => 0.14 + 0.14 * arabesque,
    };
    let knee_l_rel = add3(hip_l_rel, rot_yxz([0.0, -0.41, 0.0], thigh_yaw_l, back_lift, -0.10));
    let ankle_l_rel = add3(knee_l_rel, rot_yxz([0.0, -0.40, 0.0], thigh_yaw_l, back_lift + knee_curve, -0.06));
    let toe_l_rel = add3(ankle_l_rel, rot_yxz([0.0, -0.142, 0.024], thigh_yaw_l, back_lift + knee_curve - 0.12, -0.04));

    let min_y_rel = toe_r_rel[1].min(toe_l_rel[1]).min(ankle_r_rel[1]).min(ankle_l_rel[1]);
    let pelvis_world = [stage_x, (0.012 - min_y_rel) + waltz_bob, stage_z];
    let to_w = |r: [f32; 3]| -> [f32; 3] { add3(pelvis_world, r) };
    DanceRigKinematics {
        stage_x,
        stage_z,
        body_yaw,
        spin_rate,
        torso_yaw_off,
        torso_pitch,
        torso_roll,
        head_yaw_off,
        head_pitch,
        head_roll,
        arabesque,
        waltz_bob,
        skirt_flare,
        total_head_yaw,
        thigh_yaw_l,
        pelvis_world,
        neck_b_w: to_w(neck_base_rel),
        neck_t_w: to_w(neck_top_rel),
        head_piv_w: to_w(head_piv_rel),
        hip_l_w: to_w(hip_l_rel),
        knee_l_w: to_w(knee_l_rel),
        ankle_l_w: to_w(ankle_l_rel),
        toe_l_w: to_w(toe_l_rel),
        hip_r_w: to_w(hip_r_rel),
        knee_r_w: to_w(knee_r_rel),
        ankle_r_w: to_w(ankle_r_rel),
        toe_r_w: to_w(toe_r_rel),
    }
}

fn compute_head_piv_and_yaw(style: DanceStyle, time: f32) -> ([f32; 3], f32) {
    let rig = compute_dance_rig(style, time);
    (rig.head_piv_w, rig.total_head_yaw)
}

fn init_lady_xpbd_world(pelvis: [f32; 3], body_yaw: f32, style: DanceStyle) -> XpbdWorld {
    let mut w = XpbdWorld::new();
    let s_len = match style {
        DanceStyle::BalletPirouette => 0.44_f32,
        DanceStyle::VienneseWaltz => 0.90_f32,
        DanceStyle::SilkRibbonFlow => 0.66_f32,
    };
    for pi in 0..8usize {
        let ang = body_yaw + (pi as f32) * (std::f32::consts::TAU / 8.0);
        let (sa, ca) = ang.sin_cos();
        let p0 = [pelvis[0] + ca * 0.098, pelvis[1] + 0.08, pelvis[2] + sa * 0.098];
        let p1 = [pelvis[0] + ca * 0.24, pelvis[1] + 0.08 - s_len * 0.48, pelvis[2] + sa * 0.24];
        let p2 = [pelvis[0] + ca * 0.40, pelvis[1] + 0.08 - s_len * 0.94, pelvis[2] + sa * 0.40];
        let i0 = w.add_particle(p0, 0.0, 0.02); // pinned to waist
        let i1 = w.add_particle(p1, 0.45, 0.02);
        let i2 = w.add_particle(p2, 0.30, 0.02);
        w.add_distance_constraint(i0, i1, 0.002);
        w.add_distance_constraint(i1, i2, 0.003);
    }
    for &s_sgn in &[-1.0_f32, 1.0_f32] {
        let mut prev = 0usize;
        for ki in 0..7usize {
            let u = (ki as f32) / 6.0;
            let p = [pelvis[0] + s_sgn * (0.45 + 0.35 * u), pelvis[1] + 0.42 - 0.16 * u, pelvis[2] - 0.22 * u];
            let id = w.add_particle(p, if ki == 0 { 0.0 } else { 0.18 }, 0.015);
            if ki > 0 {
                w.add_distance_constraint(prev, id, 0.002);
            }
            prev = id;
        }
    }
    w
}

fn update_lady_gi_probes(probes: &mut SparseRadianceProbeCache, pelvis: [f32; 3], mood: &BallroomMood) -> [f32; 3] {
    probes.update_probe([pelvis[0], pelvis[1] - 0.25, pelvis[2]], [0.0, 1.0, 0.0], mul3(mood.sun_glow_col, 0.42), 0.25);
    probes.update_probe([-2.35, 2.2, -2.15], [0.7, -0.4, 0.6], [0.95, 0.72, 0.38], 0.25);
    probes.update_probe([2.35, 2.2, -2.15], [-0.7, -0.4, 0.6], [0.95, 0.72, 0.38], 0.25);
    probes.update_probe([0.0, 2.7, -2.10], [0.0, -1.0, 0.2], mul3(mood.sun_col, 0.45), 0.25);
    probes.query_irradiance([pelvis[0], pelvis[1] - 0.25, pelvis[2]], [0.0, 1.0, 0.0])
}

fn compute_arm_points(rig: &DanceRigKinematics, style: DanceStyle, time: f32) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let arm_phase = time * 1.45;
    let chest_rel = rot_yxz([0.0, 0.295, 0.010], rig.body_yaw + rig.torso_yaw_off, rig.torso_pitch, rig.torso_roll);
    let sh_l_rel = add3(chest_rel, rot_yxz([-0.124, 0.078, -0.008], rig.body_yaw + rig.torso_yaw_off, rig.torso_pitch, rig.torso_roll));
    let sh_r_rel = add3(chest_rel, rot_yxz([0.124, 0.078, -0.008], rig.body_yaw + rig.torso_yaw_off, rig.torso_pitch, rig.torso_roll));
    let to_w = |r: [f32; 3]| -> [f32; 3] { add3(rig.pelvis_world, r) };
    let (el_l, wr_l, ht_l, el_r, wr_r, ht_r) = match style {
        DanceStyle::BalletPirouette => {
            let sw = 0.03 * fast_sin(arm_phase);
            let el_l = add3(sh_l_rel, rot_yxz([-0.145, 0.165 + sw, 0.095], rig.total_head_yaw, 0.0, 0.0));
            let wr_l = add3(el_l, rot_yxz([0.105, 0.145 + sw, 0.090], rig.total_head_yaw, 0.0, 0.0));
            let ht_l = add3(wr_l, rot_yxz([0.078, 0.016, 0.032], rig.total_head_yaw, 0.0, 0.0));
            let el_r = add3(sh_r_rel, rot_yxz([0.215, -0.018 - sw, 0.105], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let wr_r = add3(el_r, rot_yxz([0.195, 0.055 - sw, 0.115], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let ht_r = add3(wr_r, rot_yxz([0.078, 0.018, 0.035], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            (el_l, wr_l, ht_l, el_r, wr_r, ht_r)
        }
        DanceStyle::VienneseWaltz => {
            let sw = 0.028 * fast_sin(arm_phase);
            let el_l = add3(sh_l_rel, rot_yxz([-0.215, -0.012 + sw, 0.125], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let wr_l = add3(el_l, rot_yxz([-0.145, 0.105 + sw, 0.155], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let ht_l = add3(wr_l, rot_yxz([-0.015, 0.055, 0.055], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let el_r = add3(sh_r_rel, rot_yxz([0.215, -0.012 - sw, 0.125], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let wr_r = add3(el_r, rot_yxz([0.145, 0.095 - sw, 0.160], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let ht_r = add3(wr_r, rot_yxz([0.015, 0.050, 0.060], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            (el_l, wr_l, ht_l, el_r, wr_r, ht_r)
        }
        DanceStyle::SilkRibbonFlow => {
            let sw = 0.04 * fast_sin(time * 1.8);
            let el_l = add3(sh_l_rel, rot_yxz([-0.185, 0.045 + sw, 0.115], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let wr_l = add3(el_l, rot_yxz([-0.140, 0.145 + sw, 0.135], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let ht_l = add3(wr_l, rot_yxz([-0.040, 0.055, 0.048], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let el_r = add3(sh_r_rel, rot_yxz([0.195, -0.025 - sw, 0.120], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let wr_r = add3(el_r, rot_yxz([0.155, 0.100 - sw, 0.135], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            let ht_r = add3(wr_r, rot_yxz([0.045, 0.048, 0.048], rig.body_yaw + rig.torso_yaw_off, 0.0, 0.0));
            (el_l, wr_l, ht_l, el_r, wr_r, ht_r)
        }
    };
    (to_w(wr_l), to_w(wr_r), to_w(ht_l), to_w(ht_r), to_w(el_l), to_w(el_r))
}

#[allow(clippy::too_many_arguments)]
fn build_lady_dancing_tsplines(
    ts: &mut HfTSplineSoA,
    style: DanceStyle,
    mood: &BallroomMood,
    time: f32,
    hover_world: [f32; 3],
    hover_vel: [f32; 3],
    hover_strength: f32,
    strands: &StrandSoA,
    xpbd_skirt_pts: &[[f32; 3]; 16],
    xpbd_ribbon_l: &[[f32; 3]; 7],
    xpbd_ribbon_r: &[[f32; 3]; 7],
    gi_bounce_col: [f32; 3],
) -> [f32; 3] {
    let focus = 1.32_f32;
    let blink = (fast_sin(time * 0.92).powi(18)).clamp(0.0, 1.0);
    let rig = compute_dance_rig(style, time);
    let _ = (rig.stage_x, rig.stage_z, rig.head_yaw_off, rig.arabesque, rig.waltz_bob);
    let body_yaw = rig.body_yaw;
    let spin_rate = rig.spin_rate;
    let torso_yaw_off = rig.torso_yaw_off;
    let torso_pitch = rig.torso_pitch;
    let torso_roll = rig.torso_roll;
    let head_pitch = rig.head_pitch;
    let head_roll = rig.head_roll;
    let skirt_flare = rig.skirt_flare;
    let total_head_yaw = rig.total_head_yaw;
    let thigh_yaw_l = rig.thigh_yaw_l;
    let pelvis_world = rig.pelvis_world;
    let neck_b_w = rig.neck_b_w;
    let neck_t_w = rig.neck_t_w;
    let head_piv_w = rig.head_piv_w;
    let to_world = |rel: [f32; 3]| -> [f32; 3] { add3(pelvis_world, rel) };

    // Shoulders & Graceful Port de Bras Elbow/Wrist Curves
    let chest_rel = rot_yxz([0.0, 0.295, 0.010], body_yaw + torso_yaw_off, torso_pitch, torso_roll);
    let arm_phase = time * 1.45;
    let sh_l_rel = add3(chest_rel, rot_yxz([-0.124, 0.078, -0.008], body_yaw + torso_yaw_off, torso_pitch, torso_roll));
    let sh_r_rel = add3(chest_rel, rot_yxz([0.124, 0.078, -0.008], body_yaw + torso_yaw_off, torso_pitch, torso_roll));

    let (el_l_rel, wr_l_rel, ht_l_rel, el_r_rel, wr_r_rel, ht_r_rel) = match style {
        DanceStyle::BalletPirouette => {
            let sw = 0.03 * fast_sin(arm_phase);
            let el_l = add3(sh_l_rel, rot_yxz([-0.145, 0.165 + sw, 0.095], total_head_yaw, 0.0, 0.0));
            let wr_l = add3(el_l, rot_yxz([0.105, 0.145 + sw, 0.090], total_head_yaw, 0.0, 0.0));
            let ht_l = add3(wr_l, rot_yxz([0.078, 0.016, 0.032], total_head_yaw, 0.0, 0.0));
            let el_r = add3(sh_r_rel, rot_yxz([0.215, -0.018 - sw, 0.105], body_yaw + torso_yaw_off, 0.0, 0.0));
            let wr_r = add3(el_r, rot_yxz([0.195, 0.055 - sw, 0.115], body_yaw + torso_yaw_off, 0.0, 0.0));
            let ht_r = add3(wr_r, rot_yxz([0.078, 0.018, 0.035], body_yaw + torso_yaw_off, 0.0, 0.0));
            (el_l, wr_l, ht_l, el_r, wr_r, ht_r)
        }
        DanceStyle::VienneseWaltz => {
            let sw = 0.028 * fast_sin(arm_phase);
            let el_l = add3(sh_l_rel, rot_yxz([-0.215, -0.012 + sw, 0.125], body_yaw + torso_yaw_off, 0.0, 0.0));
            let wr_l = add3(el_l, rot_yxz([-0.145, 0.105 + sw, 0.155], body_yaw + torso_yaw_off, 0.0, 0.0));
            let ht_l = add3(wr_l, rot_yxz([-0.015, 0.055, 0.055], body_yaw + torso_yaw_off, 0.0, 0.0));
            let el_r = add3(sh_r_rel, rot_yxz([0.215, -0.012 - sw, 0.125], body_yaw + torso_yaw_off, 0.0, 0.0));
            let wr_r = add3(el_r, rot_yxz([0.145, 0.095 - sw, 0.160], body_yaw + torso_yaw_off, 0.0, 0.0));
            let ht_r = add3(wr_r, rot_yxz([0.015, 0.050, 0.060], body_yaw + torso_yaw_off, 0.0, 0.0));
            (el_l, wr_l, ht_l, el_r, wr_r, ht_r)
        }
        DanceStyle::SilkRibbonFlow => {
            let sw = 0.04 * fast_sin(time * 1.8);
            let el_l = add3(sh_l_rel, rot_yxz([-0.185, 0.045 + sw, 0.115], body_yaw + torso_yaw_off, 0.0, 0.0));
            let wr_l = add3(el_l, rot_yxz([-0.140, 0.145 + sw, 0.135], body_yaw + torso_yaw_off, 0.0, 0.0));
            let ht_l = add3(wr_l, rot_yxz([-0.040, 0.055, 0.048], body_yaw + torso_yaw_off, 0.0, 0.0));
            let el_r = add3(sh_r_rel, rot_yxz([0.195, -0.025 - sw, 0.120], body_yaw + torso_yaw_off, 0.0, 0.0));
            let wr_r = add3(el_r, rot_yxz([0.155, 0.100 - sw, 0.135], body_yaw + torso_yaw_off, 0.0, 0.0));
            let ht_r = add3(wr_r, rot_yxz([0.045, 0.048, 0.048], body_yaw + torso_yaw_off, 0.0, 0.0));
            (el_l, wr_l, ht_l, el_r, wr_r, ht_r)
        }
    };

    let limbs = LimbPoints {
        shoulder_l: to_world(sh_l_rel),
        elbow_l: to_world(el_l_rel),
        wrist_l: to_world(wr_l_rel),
        hand_tip_l: to_world(ht_l_rel),
        shoulder_r: to_world(sh_r_rel),
        elbow_r: to_world(el_r_rel),
        wrist_r: to_world(wr_r_rel),
        hand_tip_r: to_world(ht_r_rel),
        hip_l: rig.hip_l_w,
        knee_l: rig.knee_l_w,
        ankle_l: rig.ankle_l_w,
        toe_l: rig.toe_l_w,
        hip_r: rig.hip_r_w,
        knee_r: rig.knee_r_w,
        ankle_r: rig.ankle_r_w,
        toe_r: rig.toe_r_w,
    };

    let pose = LadyPoseCtx {
        style,
        mood,
        time,
        hover_world,
        hover_vel,
        hover_strength,
        focus,
        blink,
        body_yaw,
        spin_rate,
        torso_yaw_off,
        torso_pitch,
        torso_roll,
        total_head_yaw,
        head_pitch,
        head_roll,
        skirt_flare,
        thigh_yaw_l,
        pelvis_world,
        neck_b_w,
        neck_t_w,
        head_piv_w,
        skin_a: [0.87, 0.65, 0.56],
        skin_b: [0.96, 0.79, 0.70],
        limbs,
        strands,
        xpbd_skirt_pts: *xpbd_skirt_pts,
        xpbd_ribbon_l: *xpbd_ribbon_l,
        xpbd_ribbon_r: *xpbd_ribbon_r,
        gi_bounce_col,
    };
    build_lady_anatomy_tsplines(ts, &pose);
    pose.pelvis_world
}

/// Helper used by `test_hf_tspline_analytic_zero_ellipse_zero_raymarch` or diagnostics.
pub fn lady_dancing_hf_eased_cycle(t: f32, focus: f32) -> f32 {
    let u = t.clamp(0.0, 1.0) as f64;
    smoothstep_f64(0.0, 1.0, u) as f32 * hf_anim_focus_ease_f32(t, focus, 1.0)
}

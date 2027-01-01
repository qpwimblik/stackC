//! Solis Drift — Calming Hover-Kart World, Physics, Evolved Ecstatica Scene Composer,
//! 4 Hyper-Focal Lighting Moods, Coastal Sanctuary Archipelago & Procedural Lydian Audio.

use crate::ecstatica_engine::{
    add3, cross3, dot3, mul3, norm3, sub3, EllipsoidSoA, ExhaustPlume, LanternLight, TrackSpline,
    VolParticulate, BOOST_PAD_S,
};
use crate::hf_particulate::{
    FieldController, FieldControllerKind, FieldDiagnostics, HfParticulateField, ParticleSoA,
    StrandSoA, StrandStepStats,
};
use crate::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};
use crate::hyperfocal::{hf_crest_launch_factor, hf_cushion_force, hf_grip_curve};

#[derive(Clone, Copy)]
pub struct SolisFirework {
    pub origin: [f32; 3],
    pub spawn_t: f32,
    pub dur: f32,
    pub seed: f32,
    pub col_a: [f32; 3],
    pub col_b: [f32; 3],
}

#[derive(Clone, Copy)]
pub struct LightingMood {
    pub name: &'static str,
    pub sun_az_deg: f32,
    pub sun_el_deg: f32,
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
    pub bloom_strength: f32,
    pub lantern_col: [f32; 3],
}

pub const MOODS: [LightingMood; 4] = [
    LightingMood {
        name: "Morning Mist",
        sun_az_deg: 28.0,
        sun_el_deg: 24.0,
        sun_col: [3.10, 2.48, 1.82],
        sky_zenith: [0.10, 0.36, 0.78],
        sky_horizon: [0.76, 0.74, 0.72],
        sun_glow_col: [1.45, 1.05, 0.62],
        fog_col: [0.58, 0.69, 0.78],
        water_shallow: [0.06, 0.44, 0.46],
        water_deep: [0.02, 0.14, 0.30],
        star_intensity: 0.0,
        fog_density: 0.00046,
        mist_shafts: 0.22,
        exposure: 1.02,
        bloom_strength: 0.28,
        lantern_col: [1.65, 0.96, 0.36],
    },
    LightingMood {
        name: "Golden Sanctuary",
        sun_az_deg: -36.0,
        sun_el_deg: 14.5,
        sun_col: [3.45, 2.02, 0.96],
        sky_zenith: [0.12, 0.24, 0.56],
        sky_horizon: [0.94, 0.56, 0.34],
        sun_glow_col: [1.72, 0.88, 0.36],
        fog_col: [0.74, 0.54, 0.42],
        water_shallow: [0.06, 0.36, 0.40],
        water_deep: [0.02, 0.10, 0.24],
        star_intensity: 0.04,
        fog_density: 0.00050,
        mist_shafts: 0.26,
        exposure: 1.00,
        bloom_strength: 0.32,
        lantern_col: [1.75, 0.84, 0.28],
    },
    LightingMood {
        name: "Sakura Twilight",
        sun_az_deg: 46.0,
        sun_el_deg: 9.5,
        sun_col: [2.45, 1.38, 1.48],
        sky_zenith: [0.07, 0.09, 0.30],
        sky_horizon: [0.70, 0.38, 0.52],
        sun_glow_col: [1.26, 0.64, 0.74],
        fog_col: [0.36, 0.28, 0.44],
        water_shallow: [0.06, 0.22, 0.38],
        water_deep: [0.02, 0.06, 0.18],
        star_intensity: 0.82,
        fog_density: 0.00054,
        mist_shafts: 0.20,
        exposure: 1.06,
        bloom_strength: 0.38,
        lantern_col: [1.95, 1.02, 0.44],
    },
    LightingMood {
        name: "Moonlit Lagoon",
        sun_az_deg: -22.0,
        sun_el_deg: 24.0,
        sun_col: [1.55, 1.78, 2.35],
        sky_zenith: [0.015, 0.04, 0.13],
        sky_horizon: [0.09, 0.18, 0.34],
        sun_glow_col: [0.68, 0.86, 1.24],
        fog_col: [0.07, 0.13, 0.26],
        water_shallow: [0.03, 0.22, 0.34],
        water_deep: [0.01, 0.05, 0.14],
        star_intensity: 1.25,
        fog_density: 0.00046,
        mist_shafts: 0.18,
        exposure: 1.15,
        bloom_strength: 0.46,
        lantern_col: [0.42, 1.56, 1.72],
    },
];

#[derive(Clone, Copy)]
pub struct FocalPreset {
    pub name: &'static str,
    pub fstop: f32,
    pub dof_strength: f32,
}

pub const FOCAL_PRESETS: [FocalPreset; 3] = [
    FocalPreset {
        name: "Cinema f/2.0",
        fstop: 2.0,
        dof_strength: 1.0,
    },
    FocalPreset {
        name: "Hyper-Focal f/4.0",
        fstop: 4.0,
        dof_strength: 0.54,
    },
    FocalPreset {
        name: "Vista Deep f/8.0",
        fstop: 8.0,
        dof_strength: 0.16,
    },
];

pub const CAMERA_MODE_NAMES: [&str; 4] = ["Chase", "Scenic Wide", "Low Hover", "Photo Orbit"];

#[derive(Clone, Copy)]
pub struct InputState {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub boost: bool,
    pub drift: bool,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
            throttle: 0.0,
            brake: 0.0,
            steer: 0.0,
            boost: false,
            drift: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RivalKart {
    pub s: f32,
    pub lat: f32,
    pub speed_mps: f32,
    pub speed_s: f32,
    pub lat_vel: f32,
    pub hover_y: f32,
    pub hover_vel: f32,
    pub air_y: f32,
    pub air_vel: f32,
    pub is_airborne: bool,
    pub roll: f32,
    pub roll_vel: f32,
    pub pitch: f32,
    pub pitch_vel: f32,
    pub yaw_vel: f32,
    pub drift_slip: f32,
    pub slip_angle: f32,
    pub g_force_lat: f32,
    pub aero_downforce: f32,
    pub weight_shift_long: f32,
    pub weight_shift_lat: f32,
    pub corner_h: [f32; 4],
    pub corner_load: [f32; 4],
    pub boost_charge: f32,
    pub pad_boost_timer: f32,
    pub draft_intensity: f32,
    pub is_drafting: bool,
    pub throttle: f32,
    pub boosting: bool,
    pub drifting: bool,
    pub lap: usize,
    pub pos: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub scarf_pts: [[f32; 3]; 4],
    pub scarf_prev: [[f32; 3]; 4],
    pub hull_col: [f32; 3],
    pub accent_col: [f32; 3],
    pub lane_bias: f32,
    pub base_pace: f32,
}

impl RivalKart {
    pub fn new(
        track: &TrackSpline,
        s: f32,
        lat: f32,
        speed_mps: f32,
        hull_col: [f32; 3],
        accent_col: [f32; 3],
        lane_bias: f32,
        base_pace: f32,
    ) -> Self {
        let tot = track.total_len.max(100.0);
        let (nd, _) = track.sample(s);
        let hover_y = 0.85;
        let pos = add3(add3(nd.pos, mul3(nd.right, lat)), mul3(nd.up, hover_y));
        let mut scarf_pts = [[0.0_f32; 3]; 4];
        for i in 0..4 {
            let back = (i as f32 + 1.0) * 0.24;
            scarf_pts[i] = add3(
                sub3(pos, mul3(nd.fwd, back)),
                add3(mul3(nd.up, 0.90), mul3(nd.right, -0.15 - (i as f32) * 0.04)),
            );
        }
        Self {
            s,
            lat,
            speed_mps,
            speed_s: speed_mps / tot,
            lat_vel: 0.0,
            hover_y,
            hover_vel: 0.0,
            air_y: 0.0,
            air_vel: 0.0,
            is_airborne: false,
            roll: 0.0,
            roll_vel: 0.0,
            pitch: 0.0,
            pitch_vel: 0.0,
            yaw_vel: 0.0,
            drift_slip: 0.0,
            slip_angle: 0.0,
            g_force_lat: 0.0,
            aero_downforce: 0.85,
            weight_shift_long: 0.0,
            weight_shift_lat: 0.0,
            corner_h: [hover_y; 4],
            corner_load: [1.0; 4],
            boost_charge: 0.72,
            pad_boost_timer: 0.0,
            draft_intensity: 0.0,
            is_drafting: false,
            throttle: 0.90,
            boosting: false,
            drifting: false,
            lap: 1,
            pos,
            fwd: nd.fwd,
            right: nd.right,
            up: nd.up,
            scarf_pts,
            scarf_prev: scarf_pts,
            hull_col,
            accent_col,
            lane_bias,
            base_pace,
        }
    }

    pub fn sync_pose(&mut self, track: &TrackSpline) {
        let (nd, _) = track.sample(self.s);
        let (sr, cr) = self.roll.sin_cos();
        let (sy, cy) = self.drift_slip.sin_cos();
        let yawed_fwd = norm3(add3(mul3(nd.fwd, cy), mul3(nd.right, sy)));
        let rolled_right = norm3(add3(mul3(cross3(nd.up, yawed_fwd), cr), mul3(nd.up, sr)));
        let rolled_up0 = norm3(cross3(yawed_fwd, rolled_right));
        let (sp, cp) = self.pitch.sin_cos();
        self.fwd = norm3(add3(mul3(yawed_fwd, cp), mul3(rolled_up0, sp)));
        self.right = rolled_right;
        self.up = norm3(sub3(mul3(rolled_up0, cp), mul3(yawed_fwd, sp)));
        self.pos = add3(
            add3(nd.pos, mul3(nd.right, self.lat)),
            mul3(nd.up, self.hover_y + self.air_y),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        track: &TrackSpline,
        d: f32,
        time: f32,
        idx: usize,
        others: &[(f32, f32); 3],
        ecc: f32,
        focus: f32,
    ) {
        let tot_len = track.total_len.max(100.0);
        self.pad_boost_timer = (self.pad_boost_timer - d).max(0.0);

        // Slipstream & collision-avoidance scan among all 3 other contenders (player + 2 rivals)
        let mut drafting_now = false;
        let mut avoid_shift = 0.0_f32;
        for &(os, olat) in others {
            let mut ds = os - self.s;
            if ds < -0.5 { ds += 1.0; } else if ds > 0.5 { ds -= 1.0; }
            let ds_w = ds * tot_len;
            if (3.0..=36.0).contains(&ds_w) && (self.lat - olat).abs() < 2.6 {
                drafting_now = true;
            }
            if (1.5..=14.0).contains(&ds_w) && (self.lat - olat).abs() < 2.2 {
                avoid_shift += if self.lat >= olat { 1.4 } else { -1.4 };
            }
        }
        let tgt_draft = if drafting_now { 1.0 } else { 0.0 };
        self.draft_intensity += (tgt_draft - self.draft_intensity) * (1.0 - (-d * 4.5).exp());
        self.is_drafting = drafting_now || self.draft_intensity > 0.25;

        // Look-ahead curvature & boost-pad seeking
        let s_ahead = (self.s + 26.0 / tot_len).rem_euclid(1.0);
        let s_ahead2 = (self.s + 42.0 / tot_len).rem_euclid(1.0);
        let (na1, _) = track.sample(s_ahead);
        let (na2, _) = track.sample(s_ahead2);
        let (n_cur, _) = track.sample(self.s);
        let look_turn = dot3(sub3(na2.fwd, n_cur.fwd), n_cur.right);

        let mut pad_steer = 0.0_f32;
        for &ps in &BOOST_PAD_S {
            let mut ds = ps - self.s;
            if ds < 0.0 { ds += 1.0; }
            let dw = ds * tot_len;
            if (2.0..=45.0).contains(&dw) && self.lat.abs() < 4.5 {
                pad_steer = -self.lat * 0.45;
                break;
            }
        }
        let apex_target = (-look_turn * 3.4).clamp(-2.2, 2.2);
        let sway = (time * (0.34 + idx as f32 * 0.05) + idx as f32 * 1.4).sin() * 0.65;
        let desired_lat = (self.lane_bias + apex_target + sway + avoid_shift + pad_steer)
            .clamp(-(na1.half_w - 1.15).max(2.0), (na1.half_w - 1.15).max(2.0));
        let steer_cmd = ((desired_lat - self.lat) * 1.45 - self.lat_vel * 0.28).clamp(-1.0, 1.0);
        self.drifting = look_turn.abs() > 0.28 && steer_cmd.abs() > 0.35;

        let want_boost = (self.is_drafting || look_turn.abs() < 0.14) && self.boost_charge > 0.45;
        self.boosting = want_boost && self.boost_charge > 0.06;
        if self.boosting {
            self.boost_charge = (self.boost_charge - 0.32 * d).max(0.0);
        } else {
            let dg = if self.drifting { 0.24 } else { 0.08 };
            let dr = if drafting_now { 0.18 } else { 0.0 };
            self.boost_charge = (self.boost_charge + (dg + dr) * d).min(1.0);
        }

        // 6-DOF Longitudinal Force Balance (mass=320, quad drag, 3D slope gravity)
        let mass = 320.0_f32;
        let v_prev = self.speed_mps.max(6.0);
        let drag_c = 2.18 * (1.0 - 0.30 * self.draft_intensity);
        let f_drag = drag_c * v_prev * v_prev;
        let f_slope = -mass * 9.81 * n_cur.slope_y * 2.2;
        let corner_trim = 1.0 - (look_turn.abs() * 0.24).min(0.22);
        self.throttle = (self.base_pace * corner_trim).clamp(0.68, 1.05);
        let f_pad = if self.pad_boost_timer > 0.0 { 3600.0 } else { 0.0 };
        let f_thrust = if self.boosting {
            7200.0 + f_pad * 0.65
        } else {
            3380.0 * self.throttle + f_pad
        };
        let a_long = (f_thrust - f_drag + f_slope) / mass;
        self.speed_mps = (self.speed_mps + a_long * d).clamp(16.0, 74.0);
        self.speed_s = self.speed_mps / tot_len;
        self.aero_downforce = (0.00058 * self.speed_mps * self.speed_mps).clamp(0.0, 3.0);
        self.weight_shift_long += ((a_long / 20.0).clamp(-1.0, 1.0) - self.weight_shift_long) * (1.0 - (-d * 12.0).exp());

        let old_s = self.s;
        self.s = (self.s + self.speed_s * d).rem_euclid(1.0);
        if self.s < old_s && (old_s - self.s) > 0.5 {
            self.lap += 1;
        }

        // Boost pad trigger
        if self.lat.abs() < 3.5 {
            let pad_hit_s = (10.5 / tot_len).max(0.005);
            for &ps in &BOOST_PAD_S {
                let mut ds = self.s - ps;
                if ds > 0.5 { ds -= 1.0; } else if ds < -0.5 { ds += 1.0; }
                if ds.abs() < pad_hit_s && self.pad_boost_timer < 0.75 {
                    self.pad_boost_timer = 1.15;
                    self.boost_charge = (self.boost_charge + 0.16).min(1.0);
                    break;
                }
            }
        }

        // Lateral Pacejka hf_grip_curve & bank gravity
        let (node_raw, _) = track.sample(self.s);
        let s_step = (8.0 / tot_len).clamp(0.002, 0.015);
        let (n_prev, _) = track.sample((self.s - s_step).rem_euclid(1.0));
        let (n_next, _) = track.sample((self.s + s_step).rem_euclid(1.0));
        let curv_lat = dot3(sub3(n_next.fwd, n_prev.fwd), node_raw.right) / (tot_len * 2.0 * s_step).max(1.0);
        let centrifugal = curv_lat * self.speed_mps * self.speed_mps * 0.046;
        let bank_gravity = -node_raw.bank.sin() * 9.81;
        let n_load = (1.0 + self.aero_downforce * 0.50) * (if self.is_airborne { 0.25 } else { 1.0 });
        self.slip_angle = self.lat_vel.atan2(self.speed_mps.max(10.0));
        let tire_restore = hf_grip_curve(self.slip_angle, n_load * (if self.drifting { 0.76 } else { 1.0 }), ecc, focus) * 16.5;
        let lat_damp = if self.is_airborne { 1.0 } else if self.drifting { 1.5 } else { 2.6 };
        let a_lat = steer_cmd * 34.0 - centrifugal + bank_gravity - tire_restore - self.lat_vel * lat_damp;
        self.lat_vel = (self.lat_vel + a_lat * d).clamp(-16.0, 16.0);
        self.lat += self.lat_vel * d;
        self.g_force_lat = ((a_lat + centrifugal - bank_gravity) / 9.81).clamp(-3.5, 3.5);
        self.weight_shift_lat += ((self.g_force_lat * 0.45).clamp(-1.0, 1.0) - self.weight_shift_lat) * (1.0 - (-d * 10.0).exp());

        let wall_lim = (node_raw.half_w - 0.78).max(2.4);
        if self.lat > wall_lim {
            self.lat = wall_lim;
            self.lat_vel = -self.lat_vel.abs() * 0.42 - 0.65;
            self.speed_mps = (self.speed_mps * 0.97).max(14.0);
        } else if self.lat < -wall_lim {
            self.lat = -wall_lim;
            self.lat_vel = self.lat_vel.abs() * 0.42 + 0.65;
            self.speed_mps = (self.speed_mps * 0.97).max(14.0);
        }

        // Yaw-slip + Crest Hover Jump + 4-Corner Ground Effect Cushion
        let desired_slip = if self.drifting {
            steer_cmd * 0.30
        } else {
            steer_cmd * 0.08 - self.slip_angle * 0.40
        };
        let yaw_acc = (desired_slip - self.drift_slip) * 40.0 - self.yaw_vel * 9.0;
        self.yaw_vel = (self.yaw_vel + yaw_acc * d).clamp(-4.5, 4.5);
        self.drift_slip = (self.drift_slip + self.yaw_vel * d).clamp(-0.48, 0.48);

        let launch_v = hf_crest_launch_factor(node_raw.crest_k, self.speed_mps, ecc, focus);
        if self.air_y <= 0.01 && self.air_vel <= 0.0 && launch_v > 0.65 {
            self.air_vel = (launch_v * 0.90).clamp(1.1, 6.2);
            self.is_airborne = true;
        }
        if self.air_y > 0.0 || self.air_vel > 0.0 {
            self.air_vel -= 15.5 * d;
            self.air_y += self.air_vel * d;
            if self.air_y <= 0.0 {
                if self.is_airborne {
                    self.hover_vel -= 2.1;
                }
                self.air_y = 0.0;
                self.air_vel = 0.0;
                self.is_airborne = false;
            } else {
                self.is_airborne = true;
            }
        }

        let base_eq_y = 0.85
            + (time * 2.7 + idx as f32 * 1.9).sin() * 0.045
            + node_raw.bank.abs() * 0.06
            - (self.aero_downforce * 0.022).min(0.05);
        let corners: [(f32, f32); 4] = [(-0.70, 0.90), (0.70, 0.90), (-0.70, -0.90), (0.70, -0.90)];
        let sr_sin = self.roll.sin();
        let sp_sin = self.pitch.sin();
        let air_blend = (1.0 - (self.air_y / 0.35)).clamp(0.0, 1.0);
        let mut f_heave = 0.0_f32;
        let mut t_roll = 0.0_f32;
        let mut t_pitch = 0.0_f32;
        for ci in 0..4 {
            let (lx, lz) = corners[ci];
            let h_i = (self.hover_y + self.air_y + lx * sr_sin + lz * sp_sin).max(0.18);
            let v_i = self.hover_vel + lx * self.roll_vel + lz * self.pitch_vel;
            let eq_i = (base_eq_y + self.weight_shift_long * lz * 0.13 + self.weight_shift_lat * lx * 0.11).clamp(0.56, 1.15);
            let f_i = hf_cushion_force(h_i, v_i, eq_i, ecc, focus) * air_blend;
            self.corner_h[ci] = h_i;
            self.corner_load[ci] = (1.0 + (f_i / 28.0) - self.weight_shift_long * lz * 0.35 - self.weight_shift_lat * lx * 0.28).clamp(0.15, 2.5);
            f_heave += f_i * 0.25;
            t_roll += lx * f_i * 0.20;
            t_pitch += lz * f_i * 0.20;
        }
        self.hover_vel += f_heave * d;
        self.hover_y = (self.hover_y + self.hover_vel * d).clamp(0.56, 1.20);

        let desired_roll = -steer_cmd * (if self.drifting { 0.30 } else { 0.22 }) - node_raw.bank * 0.65 - self.weight_shift_lat * 0.12;
        self.roll_vel += ((desired_roll - self.roll) * 44.0 - self.roll_vel * 9.0 + t_roll) * d;
        self.roll = (self.roll + self.roll_vel * d).clamp(-0.46, 0.46);

        let desired_pitch = if self.is_airborne {
            (self.air_vel * 0.025).clamp(-0.14, 0.16)
        } else {
            (-self.weight_shift_long * 0.08).clamp(-0.14, 0.16)
        };
        self.pitch_vel += ((desired_pitch - self.pitch) * 40.0 - self.pitch_vel * 8.5 + t_pitch) * d;
        self.pitch = (self.pitch + self.pitch_vel * d).clamp(-0.20, 0.20);

        self.sync_pose(track);

        // 4-segment Verlet flowing ponytail pinned to rival rider occiput
        let anchor = add3(sub3(self.pos, mul3(self.fwd, 0.22)), mul3(self.up, 0.96));
        self.scarf_pts[0] = anchor;
        self.scarf_prev[0] = anchor;
        let flutter = (time * 6.4 + (idx as f32) * 1.7).sin() * 1.1;
        let wind = add3(
            mul3(self.fwd, -(6.8 + self.speed_mps * 0.22)),
            add3(mul3(self.right, flutter - self.roll * 2.6), [0.0, -4.5, 0.0]),
        );
        let deck_y = (node_raw.pos[1] + self.lat * node_raw.right[1]).max(0.15) + 0.30;
        for i in 1..4 {
            let cur = self.scarf_pts[i];
            let vel = mul3(sub3(cur, self.scarf_prev[i]), 0.86);
            self.scarf_prev[i] = cur;
            self.scarf_pts[i] = add3(add3(cur, vel), mul3(wind, d * d * 2.8));
        }
        for _ in 0..2 {
            for i in 1..4 {
                let a = self.scarf_pts[i - 1];
                let diff = sub3(self.scarf_pts[i], a);
                let len = dot3(diff, diff).sqrt().max(1e-5);
                let mut np = add3(a, mul3(diff, 0.22 / len));
                if np[1] < deck_y { np[1] = deck_y; }
                self.scarf_pts[i] = np;
            }
        }
    }
}

pub struct GameState {
    pub track: TrackSpline,
    pub kart_s: f32,
    pub kart_lat: f32,
    pub kart_speed: f32,
    pub kart_roll: f32,
    pub kart_pitch: f32,
    pub drift_slip: f32,
    pub boost_charge: f32,
    pub speed_kmh: f32,
    pub kart_hover_y: f32,
    pub kart_pos: [f32; 3],
    pub kart_fwd: [f32; 3],
    pub kart_up: [f32; 3],
    pub kart_right: [f32; 3],
    pub mood_idx: usize,
    pub focal_idx: usize,
    pub cam_mode: usize,
    pub zen_autopilot: bool,
    pub hud_visible: bool,
    pub use_cpu_renderer: bool,
    pub audio_muted: bool,
    pub ecc: f32,
    pub focus: f32,
    pub time: f32,
    pub cam_orbit_yaw: f32,
    pub cam_orbit_pitch: f32,
    pub lap: usize,
    pub flow_combo: usize,
    pub harmony_rings: usize,
    pub total_rings_collected: usize,
    pub ring_collected_mask: u32,
    pub last_gate_passed: isize,
    pub harmony_pulse: f32,
    pub just_passed_gate: bool,
    pub companions: [(f32, f32); 3],
    pub scarf_pts: [[f32; 3]; 7],
    pub scarf_prev: [[f32; 3]; 7],
    pub fps: f32,
    pub last_cpu_ms: f32,
    pub renderer_label: &'static str,
    pub hud_dirty: bool,
    pub soa: EllipsoidSoA,
    pub tsplines: HfTSplineSoA,
    pub lanterns: Vec<LanternLight>,
    pub particulate_field: HfParticulateField,
    pub field_controllers: Vec<FieldController>,
    pub wake_particles: ParticleSoA,
    pub last_field_diag: FieldDiagnostics,
    pub hair_strands: StrandSoA,
    pub last_strand_stats: StrandStepStats,
    pub hover_vel: f32,
    pub pad_boost_timer: f32,
    pub draft_intensity: f32,
    pub is_drafting: bool,
    pub race_pos: usize,
    pub lap_time: f32,
    pub last_lap_time: f32,
    pub best_lap_time: f32,
    pub companion_laps: [usize; 3],
    pub just_hit_pad: bool,
    pub just_finished_lap: bool,
    pub lat_vel: f32,
    pub roll_vel: f32,
    pub pitch_vel: f32,
    pub curb_impact_timer: f32,
    pub just_hit_curb: bool,
    pub kart_bump_timer: f32,
    pub just_bumped_kart: bool,
    pub cam_clip_pull_in: f32,
    pub companion_lat_vel: [f32; 3],
    pub player_ellip_end: usize,
    pub static_ellip_count: usize,
    pub static_mood_idx: usize,
    pub static_lanterns: Vec<LanternLight>,
    pub kart_speed_mps: f32,
    pub kart_air_y: f32,
    pub kart_air_vel: f32,
    pub is_airborne: bool,
    pub landing_pulse: f32,
    pub kart_yaw_vel: f32,
    pub corner_h: [f32; 4],
    pub corner_load: [f32; 4],
    pub weight_shift_long: f32,
    pub weight_shift_lat: f32,
    pub aero_downforce: f32,
    pub slip_angle: f32,
    pub g_force_lat: f32,
    pub rivals: [RivalKart; 3],
    pub exhaust_plumes: Vec<ExhaustPlume>,
    pub vol_particulates: Vec<VolParticulate>,
    pub ponytail_main: [[f32; 3]; 8],
    pub ponytail_main_prev: [[f32; 3]; 8],
    pub ponytail_sub_l: [[f32; 3]; 5],
    pub ponytail_sub_l_prev: [[f32; 3]; 5],
    pub ponytail_sub_r: [[f32; 3]; 5],
    pub ponytail_sub_r_prev: [[f32; 3]; 5],
    pub road_rumble: f32,
    pub fireworks: Vec<SolisFirework>,
    pub firework_seq: u32,
}

pub(crate) fn build_kart_field_controllers(
    kp: [f32; 3],
    kf: [f32; 3],
    kr: [f32; 3],
    ku: [f32; 3],
    speed_mps: f32,
    slip: f32,
    pulse: f32,
    ecc: f32,
    focus: f32,
) -> Vec<FieldController> {
    let k_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        add3(kp, add3(mul3(kr, lx), add3(mul3(ku, ly), mul3(kf, lz))))
    };
    let thrust = 5.8 + (speed_mps * 0.085) + pulse * 3.8;
    let neg_fwd = mul3(kf, -1.0);
    vec![
        FieldController {
            pos: k_pt(-0.74, -0.05, -1.32),
            dir: neg_fwd,
            radius: 2.35,
            strength: thrust * 1.15,
            density_emit: 1.05,
            ecc,
            focus,
            kind: FieldControllerKind::ConvergingNozzle,
            ..Default::default()
        },
        FieldController {
            pos: k_pt(0.74, -0.05, -1.32),
            dir: neg_fwd,
            radius: 2.35,
            strength: thrust * 1.15,
            density_emit: 1.05,
            ecc,
            focus,
            kind: FieldControllerKind::ConvergingNozzle,
            ..Default::default()
        },
        FieldController {
            pos: k_pt(0.0, 0.25, -2.5),
            dir: norm3(add3(ku, mul3(kf, 0.25))),
            radius: 3.6,
            strength: 4.8 + slip.abs() * 7.0,
            density_emit: 0.75,
            ecc,
            focus,
            kind: FieldControllerKind::Vortex,
            ..Default::default()
        },
        FieldController {
            pos: k_pt(0.0, -0.2, 0.5),
            dir: kf,
            radius: 6.5,
            strength: 1.6,
            freq: 0.9,
            density_emit: 0.45,
            ecc,
            focus,
            kind: FieldControllerKind::WaveGuide,
            ..Default::default()
        },
        FieldController {
            pos: k_pt(0.0, 1.4, 2.0),
            dir: [0.0, 1.0, 0.0],
            radius: 8.5,
            strength: 2.2,
            freq: 1.1,
            density_emit: 0.55,
            ecc,
            focus,
            kind: FieldControllerKind::CurlTurbulence,
            ..Default::default()
        },
        FieldController {
            pos: sub3(kp, mul3(ku, 0.72)),
            dir: ku,
            radius: 5.2,
            strength: 4.4,
            freq: 0.0,
            density_emit: 0.0,
            ecc,
            focus,
            kind: FieldControllerKind::BoundaryDeflector,
            ..Default::default()
        },
        FieldController {
            pos: k_pt(0.0, 1.08, -0.35),
            dir: neg_fwd,
            radius: 2.2,
            strength: 3.4 + speed_mps * 0.05,
            freq: 1.6,
            density_emit: 0.25,
            ecc,
            focus,
            kind: FieldControllerKind::HairComb,
        },
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_solis_bicubic(
    ts: &mut HfTSplineSoA,
    cp0: [f32; 3],
    cp1: [f32; 3],
    cp2: [f32; 3],
    cp3: [f32; 3],
    height_grid: [f32; 9],
    h_scale: f32,
    edge_trim: f32,
    col_a: [f32; 3],
    col_b: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    clearcoat: f32,
    ecc: f32,
    focus: f32,
    blend_group: u16,
    blend_k: f32,
    mat: TSplineMatTag,
) {
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::BicubicPatch,
        cp0,
        cp1,
        cp2,
        cp3,
        radii: [h_scale, edge_trim, 0.35, 0.0],
        height_grid,
        ecc,
        focus,
        color_a: col_a,
        color_b: col_b,
        rough,
        metal,
        sss,
        clearcoat,
        blend_group,
        blend_k,
        mat,
        cast_shadow: false,
        ..Default::default()
    });
}


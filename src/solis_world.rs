//! Solis Drift — Calming Hover-Kart World, Physics, Evolved Ecstatica Scene Composer,
//! 4 Hyper-Focal Lighting Moods, Coastal Sanctuary Archipelago & Procedural Lydian Audio.

use crate::ecstatica_engine::{
    add3, cross3, dot3, mix3, mul3, norm3, sub3, CameraFrame, EllipsoidSoA, ExhaustPlume,
    MaterialKind, RenderParams, TrackSpline, VolParticulate, BOOST_PAD_S, HARMONY_GATES,
    MAX_ELLIPSOIDS,
};
use crate::hf_particulate::{HfParticulateField, ParticleSoA, StrandSoA};
use crate::hf_tspline_analytic::HfTSplineSoA;
use crate::hyperfocal::{
    hf_anim_focus_ease_f32, hf_asinh_fast_f32, hf_ballistic_drag_pos, hf_cantilever_sway_f32,
    hf_crest_launch_factor, hf_cushion_force, hf_embedded_particulate_weight,
    hf_exhaust_blackbody_rgb, hf_grip_curve, hf_impulse_falloff_f32, hf_rot3_from_euler,
};
use crate::solis_world_scene::rebuild_scene_ellipsoids_impl;
use crate::solis_world_tsplines::rebuild_scene_tsplines_impl;
use crate::solis_world_types::build_kart_field_controllers;

pub use crate::solis_world_audio::*;
pub use crate::solis_world_types::*;

impl GameState {
    pub fn new(mood_idx: usize, cam_mode: usize) -> Self {
        let track = TrackSpline::build_zen_lagoon_circuit(1.22, 1.55);
        let start_s = 0.014_f32;
        let init_mps = 38.5_f32;
        let init_s_spd = init_mps / track.total_len.max(100.0);
        let (node, _) = track.sample(start_s);
        let k_pos = add3(node.pos, mul3(node.up, 0.85));
        let mut scarf_pts = [[0.0_f32; 3]; 7];
        for i in 0..7 {
            let back = (i as f32 + 1.0) * 0.22;
            let wave_r = -0.22 - (i as f32 * 0.65).sin() * 0.12 - (i as f32) * 0.04;
            scarf_pts[i] = add3(
                sub3(k_pos, mul3(node.fwd, back)),
                add3(mul3(node.up, 0.94 + (i as f32 * 0.5).cos() * 0.05), mul3(node.right, wave_r)),
            );
        }
        let mut ponytail_main = [[0.0_f32; 3]; 8];
        for i in 0..8 {
            let fi = i as f32;
            let back = 0.25 + fi * 0.16;
            let drop = 1.04 - fi * 0.045 + (fi * 0.7).sin() * 0.03;
            let sway = (fi * 0.85).sin() * 0.06;
            ponytail_main[i] = add3(
                sub3(k_pos, mul3(node.fwd, back)),
                add3(mul3(node.up, drop), mul3(node.right, sway)),
            );
        }
        let mut ponytail_sub_l = [[0.0_f32; 3]; 5];
        let mut ponytail_sub_r = [[0.0_f32; 3]; 5];
        for i in 0..5 {
            let fi = i as f32;
            let back = 0.28 + fi * 0.15;
            ponytail_sub_l[i] = add3(
                sub3(k_pos, mul3(node.fwd, back)),
                add3(mul3(node.up, 1.02 - fi * 0.05), mul3(node.right, -0.07 - fi * 0.025)),
            );
            ponytail_sub_r[i] = add3(
                sub3(k_pos, mul3(node.fwd, back)),
                add3(mul3(node.up, 1.01 - fi * 0.055), mul3(node.right, 0.07 + fi * 0.025)),
            );
        }
        let field_controllers = build_kart_field_controllers(
            k_pos, node.fwd, node.right, node.up, init_mps, 0.0, 0.0, 1.22, 1.55,
        );
        let mut particulate_field = HfParticulateField::new(
            [k_pos[0], k_pos[1] + 0.8, k_pos[2]],
            [16.0, 6.5, 16.0],
            10,
            5,
            10,
            1.22,
            1.55,
        );
        let last_field_diag = particulate_field.update_from_controllers(&field_controllers, 1.2, 4, 0.14);
        let mut wake_particles = ParticleSoA::with_capacity(40);
        wake_particles.spawn_ring_or_cloud(
            36,
            sub3(k_pos, mul3(node.fwd, 2.2)),
            [1.6, 0.65, 2.0],
            3,
        );
        for _ in 0..4 {
            wake_particles.step_serial(
                &particulate_field,
                &[field_controllers[0].pos, field_controllers[1].pos],
                0.016,
                0.45,
            );
        }

        let rivals = [
            RivalKart::new(&track, 0.025, -1.60, 41.0, [0.78, 0.34, 0.26], [0.96, 0.72, 0.32], -1.55, 0.99),
            RivalKart::new(&track, 0.044, 1.85, 39.2, [0.20, 0.44, 0.72], [0.46, 0.90, 1.10], 1.75, 0.96),
            RivalKart::new(&track, 0.072, -0.55, 37.8, [0.22, 0.64, 0.54], [0.92, 0.68, 0.44], -0.25, 0.94),
        ];

        let mut hair_strands = StrandSoA::spawn_coat(
            4,
            8,
            add3(k_pos, mul3(node.up, 1.04)),
            0.14,
            0.155,
            7,
        );
        let last_strand_stats = hair_strands.step_serial(
            &particulate_field,
            &[add3(k_pos, mul3(node.up, 0.92))],
            0.016,
            0.42,
            0.55,
            2,
        );
        let mut g = Self {
            track,
            kart_s: start_s,
            kart_lat: 0.0,
            kart_speed: init_s_spd,
            kart_roll: 0.0,
            kart_pitch: 0.0,
            drift_slip: 0.0,
            boost_charge: 0.85,
            speed_kmh: init_mps * 3.6,
            kart_hover_y: 0.85,
            kart_pos: k_pos,
            kart_fwd: node.fwd,
            kart_up: node.up,
            kart_right: node.right,
            mood_idx: mood_idx % MOODS.len(),
            focal_idx: 1,
            cam_mode: cam_mode % CAMERA_MODE_NAMES.len(),
            zen_autopilot: true,
            hud_visible: true,
            use_cpu_renderer: false,
            audio_muted: false,
            ecc: 1.22,
            focus: 1.55,
            time: 1.2,
            cam_orbit_yaw: 0.0,
            cam_orbit_pitch: 0.0,
            lap: 1,
            flow_combo: 1,
            harmony_rings: 0,
            total_rings_collected: 0,
            ring_collected_mask: 0,
            last_gate_passed: -1,
            harmony_pulse: 0.0,
            just_passed_gate: false,
            companions: [(rivals[0].s, rivals[0].lat), (rivals[1].s, rivals[1].lat), (rivals[2].s, rivals[2].lat)],
            scarf_pts,
            scarf_prev: scarf_pts,
            fps: 60.0,
            last_cpu_ms: 0.0,
            renderer_label: "OpenGL 3.3 EcstaticaHF",
            hud_dirty: true,
            soa: EllipsoidSoA::with_capacity(MAX_ELLIPSOIDS),
            tsplines: HfTSplineSoA::with_capacity(288),
            lanterns: Vec::with_capacity(8),
            particulate_field,
            field_controllers,
            wake_particles,
            last_field_diag,
            hair_strands,
            last_strand_stats,
            hover_vel: 0.0,
            pad_boost_timer: 0.0,
            draft_intensity: 0.0,
            is_drafting: false,
            race_pos: 4,
            lap_time: 0.0,
            last_lap_time: 0.0,
            best_lap_time: 0.0,
            companion_laps: [1, 1, 1],
            just_hit_pad: false,
            just_finished_lap: false,
            lat_vel: 0.0,
            roll_vel: 0.0,
            pitch_vel: 0.0,
            curb_impact_timer: 0.0,
            just_hit_curb: false,
            kart_bump_timer: 0.0,
            just_bumped_kart: false,
            cam_clip_pull_in: 0.0,
            companion_lat_vel: [0.0; 3],
            player_ellip_end: 0,
            static_ellip_count: 0,
            static_mood_idx: usize::MAX,
            static_lanterns: Vec::with_capacity(HARMONY_GATES),
            kart_speed_mps: init_mps,
            kart_air_y: 0.0,
            kart_air_vel: 0.0,
            is_airborne: false,
            landing_pulse: 0.0,
            kart_yaw_vel: 0.0,
            corner_h: [0.85; 4],
            corner_load: [1.0; 4],
            weight_shift_long: 0.0,
            weight_shift_lat: 0.0,
            aero_downforce: 0.86,
            slip_angle: 0.0,
            g_force_lat: 0.0,
            rivals,
            exhaust_plumes: Vec::with_capacity(12),
            vol_particulates: Vec::with_capacity(48),
            ponytail_main,
            ponytail_main_prev: ponytail_main,
            ponytail_sub_l,
            ponytail_sub_l_prev: ponytail_sub_l,
            ponytail_sub_r,
            ponytail_sub_r_prev: ponytail_sub_r,
            road_rumble: 0.0,
            fireworks: Vec::with_capacity(6),
            firework_seq: 0,
        };
        g.refresh_volumes(false);
        g.rebuild_scene_ellipsoids();
        g
    }

    pub fn refresh_volumes(&mut self, boosting: bool) {
        self.exhaust_plumes.clear();
        self.vol_particulates.clear();

        let kp = self.kart_pos;
        let kf = self.kart_fwd;
        let kr = self.kart_right;
        let ku = self.kart_up;
        let k_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
            add3(kp, add3(mul3(kr, lx), add3(mul3(ku, ly), mul3(kf, lz))))
        };
        let spd_n = ((self.kart_speed_mps - 18.0) / 56.0).clamp(0.15, 1.45);
        let boost_k = if boosting || self.pad_boost_timer > 0.05 { 1.0 } else { 0.0 };
        let pulse = self.harmony_pulse;
        // Gimbal thrust-vectoring responds to drift slip, roll, pitch & boost
        let neg_f = norm3(add3(
            mul3(kf, -1.0),
            add3(mul3(kr, -self.drift_slip * 0.28 + self.kart_roll * 0.14), mul3(ku, -self.kart_pitch * 0.22)),
        ));
        let c_core = mix3([0.74, 1.12, 1.48], [1.56, 1.24, 0.68], (boost_k * 0.65 + pulse * 0.45).clamp(0.0, 1.0));
        let c_outer = mix3([0.22, 0.76, 1.16], [1.18, 0.64, 0.24], (boost_k * 0.5 + pulse * 0.4).clamp(0.0, 1.0));

        for &side in &[-1.0_f32, 1.0_f32] {
            self.exhaust_plumes.push(ExhaustPlume {
                origin: k_pt(side * 0.74, -0.05, -1.30),
                dir: norm3(add3(neg_f, mul3(kr, side * 0.04 + self.drift_slip * 0.10))),
                length: 1.95 + spd_n * 1.18 + boost_k * 1.10 + pulse * 0.48,
                radius: 0.23 + boost_k * 0.065,
                intensity: 1.48 + spd_n * 0.50 + boost_k * 0.95 + pulse * 0.45,
                mach: 1.05 + spd_n * 0.95 + boost_k * 0.85,
                core_col: c_core,
                outer_col: c_outer,
                swirl_vel: 9.5 + spd_n * 6.5,
            });
        }
        self.exhaust_plumes.push(ExhaustPlume {
            origin: k_pt(0.0, 0.04, -1.36),
            dir: neg_f,
            length: 2.15 + spd_n * 1.32 + boost_k * 1.35,
            radius: 0.25 + boost_k * 0.075,
            intensity: 1.72 + spd_n * 0.62 + boost_k * 1.08 + pulse * 0.55,
            mach: 1.22 + spd_n * 1.05 + boost_k * 0.95,
            core_col: [1.60, 1.32, 0.78],
            outer_col: [1.16, 0.54, 0.22],
            swirl_vel: 11.5 + spd_n * 7.5,
        });

        for ri in 0..3 {
            let rv = &self.rivals[ri];
            let r_neg = mul3(rv.fwd, -1.0);
            let rb = if rv.boosting || rv.pad_boost_timer > 0.05 { 1.0 } else { 0.0 };
            let r_core = mix3([0.52, 0.98, 1.24], [1.40, 0.94, 0.42], rb * 0.7);
            for &side in &[-1.0_f32, 1.0_f32] {
                let r_orig = add3(rv.pos, add3(mul3(rv.right, side * 0.68), add3(mul3(rv.up, -0.04), mul3(rv.fwd, -1.06))));
                self.exhaust_plumes.push(ExhaustPlume {
                    origin: r_orig,
                    dir: r_neg,
                    length: 1.65 + (rv.speed_mps / 60.0) * 0.85 + rb * 0.7,
                    radius: 0.21,
                    intensity: 1.25 + rb * 0.65,
                    mach: 0.9 + (rv.speed_mps / 55.0) * 0.7 + rb * 0.5,
                    core_col: r_core,
                    outer_col: rv.accent_col,
                    swirl_vel: 8.0,
                });
            }
        }

        // Player 20 active fluid-advected wake motes (subsampled from 36-particle fluid sim for fast volumetric binning)
        let emit_wake = self.wake_particles.count.min(20);
        for pi in 0..emit_wake {
            let p = [self.wake_particles.px[pi], self.wake_particles.py[pi], self.wake_particles.pz[pi]];
            let v = [self.wake_particles.vx[pi], self.wake_particles.vy[pi], self.wake_particles.vz[pi]];
            let life = (self.wake_particles.age[pi] / self.wake_particles.max_age[pi].max(0.1)).clamp(0.0, 1.0);
            let temp = self.wake_particles.temp.get(pi).copied().unwrap_or(0.95);
            let alpha = self.wake_particles.alpha.get(pi).copied().unwrap_or(0.55);
            let sub_g = self.wake_particles.sub_density.get(pi).copied().unwrap_or(0.8);
            let k_id = self.wake_particles.kind[pi];
            let col = match k_id {
                0 => mix3([0.36, 0.92, 1.10], [1.38, 0.94, 0.44], (temp - 0.65).clamp(0.0, 1.0)),
                1 => [0.58, 0.96, 1.16],
                _ => mix3([0.96, 0.78, 0.72], [1.32, 0.98, 0.56], 1.0 - life),
            };
            let w_sub = hf_embedded_particulate_weight(life, sub_g, self.drift_slip.abs() + self.harmony_pulse, self.ecc, self.focus);
            let t_spark = (temp + 0.35 * boost_k).clamp(0.25, 2.35);
            let bb_spark = hf_exhaust_blackbody_rgb(t_spark);
            let col_spark = mix3(col, bb_spark, 0.55);
            self.vol_particulates.push(VolParticulate {
                pos: p,
                vel: v,
                radius: (self.wake_particles.size[pi] * (0.42 + 0.32 * (1.0 - life))).clamp(0.024, 0.052),
                alpha: alpha.clamp(0.14, 0.85),
                temp: t_spark,
                sub_grain: (sub_g * 0.65 + w_sub * 0.45).clamp(0.2, 2.2),
                col: col_spark,
                lineiness: if temp > 1.2 { 0.55 } else { 0.25 },
            });
        }

        // 2 trailing vortex-ember particulates per rival kart (3 * 2 = 6, total = 26)
        for ri in 0..3 {
            let rv = &self.rivals[ri];
            for k in 0..2 {
                let fk = k as f32;
                let back = 1.75 + fk * 0.95;
                let side = if k % 2 == 0 { -0.58 } else { 0.58 } + (self.time * 4.5 + fk + ri as f32).sin() * 0.14;
                let up = -0.02 + 0.14 * fk + (self.time * 3.8 + fk * 1.3).cos() * 0.08;
                let ep = add3(rv.pos, add3(mul3(rv.right, side), add3(mul3(rv.up, up), mul3(rv.fwd, -back))));
                let env = (1.0 - fk * 0.25).clamp(0.30, 1.0);
                let t_rv = (if rv.boosting { 1.65 } else { 1.05 }) * env;
                self.vol_particulates.push(VolParticulate {
                    pos: ep,
                    vel: mul3(rv.fwd, rv.speed_mps * 0.4),
                    radius: 0.046 - fk * 0.008,
                    alpha: 0.55 * env,
                    temp: t_rv,
                    sub_grain: 1.05,
                    col: mix3(rv.accent_col, hf_exhaust_blackbody_rgb(t_rv), 0.55),
                    lineiness: 0.38,
                });
            }
        }

        // Celebratory Hyper-Focal 3D Firework Shells (Harmony Ring pass / RMB click)
        let fws_n = self.fireworks.len();
        if fws_n > 0 {
            let gold_ang = 2.3999632_f32;
            let room = 128usize.saturating_sub(self.vol_particulates.len());
            let stars = (room / fws_n).clamp(8, 22);
            for fw in &self.fireworks {
                let age = (self.time - fw.spawn_t).max(0.0);
                if age >= fw.dur {
                    continue;
                }
                let u = (age / fw.dur).clamp(0.0, 1.0);
                let fade = (1.0 - u).powf(1.2);
                for si in 0..stars {
                    if self.vol_particulates.len() >= 128 {
                        break;
                    }
                    let sf = si as f32 + 0.5;
                    let z_u = 1.0 - 2.0 * sf / (stars as f32);
                    let r_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
                    let phi = sf * gold_ang + fw.seed;
                    let (sp, cp) = phi.sin_cos();
                    let spd = 4.6 + (si % 3) as f32 * 0.65;
                    let v0 = [r_xy * cp * spd, z_u * spd + 1.2, r_xy * sp * spd];
                    let disp = hf_ballistic_drag_pos(v0, age, 1.15, 2.2, self.focus);
                    let col = if si % 2 == 0 { fw.col_a } else { fw.col_b };
                    self.vol_particulates.push(VolParticulate {
                        pos: add3(fw.origin, disp),
                        vel: v0,
                        radius: 0.14 * (0.55 + 0.45 * fade),
                        alpha: (0.80 * fade).clamp(0.06, 0.85),
                        temp: (4.2 * fade + 1.6).clamp(1.65, 5.2),
                        sub_grain: 1.4,
                        col,
                        lineiness: 0.45,
                    });
                }
            }
        }
    }

    pub fn trigger_celebration_firework(&mut self) {
        const SOLIS_FW: [([f32; 3], [f32; 3]); 4] = [
            ([1.00, 0.78, 0.14], [1.00, 0.14, 0.22]),
            ([0.14, 0.84, 1.00], [0.64, 0.22, 1.00]),
            ([0.18, 1.00, 0.36], [1.00, 0.74, 0.14]),
            ([1.00, 0.20, 0.78], [0.16, 0.96, 0.88]),
        ];
        let pal = SOLIS_FW[(self.firework_seq as usize) % SOLIS_FW.len()];
        let side = if (self.firework_seq & 1) == 0 { -2.4 } else { 2.4 };
        self.firework_seq = self.firework_seq.wrapping_add(1);
        let burst = add3(
            add3(self.kart_pos, mul3(self.kart_fwd, 14.0)),
            add3(mul3(self.kart_right, side), [0.0, 5.6, 0.0]),
        );
        self.fireworks.retain(|f| (self.time - f.spawn_t) < f.dur);
        if self.fireworks.len() >= 4 {
            self.fireworks.remove(0);
        }
        self.fireworks.push(SolisFirework {
            origin: burst,
            spawn_t: self.time,
            dur: 2.2,
            seed: (self.firework_seq as f32) * 1.618,
            col_a: pal.0,
            col_b: pal.1,
        });
        self.hud_dirty = true;
    }

    fn step_rivals_and_long_lat(&mut self, d: f32, tot_len: f32, inp: InputState) -> (bool, f32, f32, f32) {
        // Advance 3 autonomous 6-DOF rival Riviera gliders (with bidirectional companion sync)
        for ci in 0..3 {
            if (self.companions[ci].0 - self.rivals[ci].s).abs() > 1e-4 {
                self.rivals[ci].s = self.companions[ci].0;
            }
            if (self.companions[ci].1 - self.rivals[ci].lat).abs() > 1e-4 {
                self.rivals[ci].lat = self.companions[ci].1;
            }
            self.rivals[ci].lap = self.companion_laps[ci];
        }
        let prev_r = [
            (self.rivals[0].s, self.rivals[0].lat),
            (self.rivals[1].s, self.rivals[1].lat),
            (self.rivals[2].s, self.rivals[2].lat),
        ];
        for ci in 0..3 {
            let others = [
                (self.kart_s, self.kart_lat),
                prev_r[(ci + 1) % 3],
                prev_r[(ci + 2) % 3],
            ];
            self.rivals[ci].step(&self.track, d, self.time, ci, &others, self.ecc, self.focus);
            self.companions[ci] = (self.rivals[ci].s, self.rivals[ci].lat);
            self.companion_laps[ci] = self.rivals[ci].lap;
            self.companion_lat_vel[ci] = self.rivals[ci].lat_vel;
        }

        // Detect slipstream drafting behind any rival glider in true world distance (3..38u)
        let mut drafting_now = false;
        for ci in 0..3 {
            let mut ds = self.companions[ci].0 - self.kart_s;
            if ds < 0.0 {
                ds += 1.0;
            }
            let ds_w = ds * tot_len;
            if (3.0..=38.0).contains(&ds_w) && (self.kart_lat - self.companions[ci].1).abs() < 2.6 {
                drafting_now = true;
            }
        }
        let target_draft = if drafting_now { 1.0 } else { 0.0 };
        self.draft_intensity += (target_draft - self.draft_intensity) * (1.0 - (-d * 5.0).exp());
        self.is_drafting = drafting_now || self.draft_intensity > 0.25;

        let has_manual = inp.throttle > 0.05 || inp.brake > 0.05 || inp.steer.abs() > 0.05 || inp.boost || inp.drift;
        let auto_glide = if has_manual { 0.0 } else if self.zen_autopilot { 1.0 } else { 0.0 };

        let boosting = inp.boost && self.boost_charge > 0.03;
        if boosting {
            self.boost_charge = (self.boost_charge - 0.34 * d).max(0.0);
        } else {
            let drift_gain = if inp.drift && inp.steer.abs() > 0.08 { 0.28 } else { 0.08 };
            let draft_gain = if drafting_now { 0.20 } else { 0.0 };
            self.boost_charge = (self.boost_charge + (drift_gain + draft_gain) * d).min(1.0);
        }

        // 6-DOF Longitudinal Force Balance: thrust - quadratic aero drag (reduced in slipstream) + 3D slope gravity
        let (node_pre, _) = self.track.sample(self.kart_s);
        let mass = 320.0_f32;
        let v_prev = self.kart_speed_mps.max(6.0);
        let drag_coeff = 2.15 * (1.0 - 0.34 * self.draft_intensity);
        let f_drag = drag_coeff * v_prev * v_prev;
        let f_slope = -mass * 9.81 * node_pre.slope_y * 2.2;
        let f_pad = if self.pad_boost_timer > 0.0 { 4200.0 } else { 0.0 };
        let f_thrust = if boosting {
            9400.0 + f_pad * 0.75
        } else if has_manual {
            2800.0 + 3600.0 * inp.throttle + f_pad
        } else if auto_glide > 0.5 {
            3270.0 + f_pad * 0.85
        } else {
            550.0 + f_pad * 0.45
        };
        let f_brake = if has_manual && inp.brake > 0.05 { 6800.0 * inp.brake } else { 0.0 };
        let a_long = (f_thrust - f_drag + f_slope - f_brake) / mass;
        self.kart_speed_mps = (self.kart_speed_mps + a_long * d).clamp(8.0, 88.0);
        self.kart_speed = self.kart_speed_mps / tot_len;
        self.aero_downforce = (0.00058 * self.kart_speed_mps * self.kart_speed_mps).clamp(0.0, 3.0);
        self.weight_shift_long += ((a_long / 20.0).clamp(-1.0, 1.0) - self.weight_shift_long) * (1.0 - (-d * 14.0).exp());

        let old_s = self.kart_s;
        let s_step_pre = (8.0 / tot_len).clamp(0.002, 0.015);
        let (node_pre_c, _) = self.track.sample(old_s);
        let (np_prev, _) = self.track.sample((old_s - s_step_pre).rem_euclid(1.0));
        let (np_next, _) = self.track.sample((old_s + s_step_pre).rem_euclid(1.0));
        let curv_lat_pre = dot3(sub3(np_next.fwd, np_prev.fwd), node_pre_c.right) / (tot_len * 2.0 * s_step_pre).max(1.0);
        // Frenet apex arc-length factor: inside line covers shorter distance, outside covers longer.
        let arc_scale = (1.0 - curv_lat_pre * self.kart_lat).clamp(0.65, 1.35);
        self.kart_s = (self.kart_s + self.kart_speed * d / arc_scale).rem_euclid(1.0);

        // Curvature-aware centripetal lateral momentum, banking & hyper-focal Pacejka skirt traction
        let (node_raw, _) = self.track.sample(self.kart_s);
        let s_step = (8.0 / tot_len).clamp(0.002, 0.015);
        let (n_prev, _) = self.track.sample((self.kart_s - s_step).rem_euclid(1.0));
        let (n_next, _) = self.track.sample((self.kart_s + s_step).rem_euclid(1.0));
        let curv_lat = dot3(sub3(n_next.fwd, n_prev.fwd), node_raw.right) / (tot_len * 2.0 * s_step).max(1.0);
        let v_world = self.kart_speed_mps;
        let centrifugal = (curv_lat * v_world * v_world * 0.12).clamp(-26.0, 26.0);
        let bank_gravity = -node_raw.bank.sin() * 9.81;
        let steer_cmd = if has_manual {
            inp.steer
        } else if self.zen_autopilot {
            let target_lat = (self.time * 0.38).sin() * 0.75;
            ((target_lat - self.kart_lat) * 2.2 - self.lat_vel * 0.32).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let steer_force = if has_manual {
            if inp.drift { 44.0 } else { 38.0 }
        } else {
            20.0
        };
        let abs_lat_frac = (self.kart_lat.abs() / node_raw.half_w.max(2.0)).clamp(0.0, 1.0);
        let road_grip_mod = if abs_lat_frac > 0.80 {
            0.92
        } else if (0.14..=0.58).contains(&abs_lat_frac) {
            1.06
        } else {
            1.0
        };
        let grip_lat_scale = (if inp.drift { 0.72 } else { 1.0 }) * road_grip_mod;
        let kerb_vib = if abs_lat_frac > 0.80 && !self.is_airborne {
            ((abs_lat_frac - 0.80) / 0.20).clamp(0.0, 1.0)
                * (self.kart_s * 1850.0).sin()
                * (self.kart_speed_mps * 0.04).clamp(0.2, 2.5)
        } else {
            0.0
        };
        let exp_jf = (self.kart_s * 96.0).fract();
        let joint_kick = if exp_jf < 0.035 && !self.is_airborne {
            (self.kart_speed_mps * 0.025).clamp(0.0, 1.8)
        } else {
            0.0
        };
        self.road_rumble = (kerb_vib * 0.65 + joint_kick * 0.35).clamp(-2.5, 2.5);
        let n_load = (1.0 + self.aero_downforce * 0.50) * (if self.is_airborne { 0.25 } else { 1.0 });
        self.slip_angle = self.lat_vel.atan2(v_world.max(10.0));
        let tire_restore = hf_grip_curve(self.slip_angle, n_load * grip_lat_scale, self.ecc, self.focus) * 16.5;
        let lat_damp = if self.is_airborne { 1.0 } else if inp.drift { 1.4 } else { 2.6 };
        let a_lat = steer_cmd * steer_force - centrifugal + bank_gravity - tire_restore - self.lat_vel * lat_damp;
        self.lat_vel = (self.lat_vel + a_lat * d).clamp(-18.0, 18.0);
        self.kart_lat += self.lat_vel * d;
        self.g_force_lat = ((a_lat + centrifugal - bank_gravity) / 9.81).clamp(-3.5, 3.5);
        self.weight_shift_lat += ((self.g_force_lat * 0.45).clamp(-1.0, 1.0) - self.weight_shift_lat) * (1.0 - (-d * 12.0).exp());

        // Track curb / guardrail wall collision with elastic-sliding bounce on variable-width track
        let wall_limit = (node_raw.half_w - 0.72).max(2.4);
        if self.kart_lat > wall_limit {
            self.kart_lat = wall_limit;
            if self.lat_vel > 0.0 {
                let impact = self.lat_vel;
                self.lat_vel = -impact * 0.44;
                self.roll_vel += (impact * 0.30).clamp(0.5, 3.8);
                self.hover_vel += (impact * 0.12).clamp(0.2, 1.5);
                self.kart_speed_mps = (self.kart_speed_mps * 0.965).max(10.0);
                self.kart_speed = self.kart_speed_mps / tot_len;
                self.curb_impact_timer = 0.25;
                self.just_hit_curb = true;
                self.harmony_pulse = self.harmony_pulse.max(0.45);
            }
        } else if self.kart_lat < -wall_limit {
            self.kart_lat = -wall_limit;
            if self.lat_vel < 0.0 {
                let impact = -self.lat_vel;
                self.lat_vel = impact * 0.44;
                self.roll_vel -= (impact * 0.30).clamp(0.5, 3.8);
                self.hover_vel += (impact * 0.12).clamp(0.2, 1.5);
                self.kart_speed_mps = (self.kart_speed_mps * 0.965).max(10.0);
                self.kart_speed = self.kart_speed_mps / tot_len;
                self.curb_impact_timer = 0.25;
                self.just_hit_curb = true;
                self.harmony_pulse = self.harmony_pulse.max(0.45);
            }
        }

        (boosting, old_s, steer_cmd, wall_limit)
    }

    fn step_collisions_and_suspension(
        &mut self,
        d: f32,
        tot_len: f32,
        inp: InputState,
        boosting: bool,
        old_s: f32,
        steer_cmd: f32,
        wall_limit: f32,
    ) {
        // Full 3D Kart-to-Kart collision & impulse bumper separation (player <-> 3 rivals & rival <-> rival)
        let kart_min_sep = 1.92_f32;
        for ci in 0..3 {
            let mut ds = self.kart_s - self.rivals[ci].s;
            if ds > 0.5 { ds -= 1.0; } else if ds < -0.5 { ds += 1.0; }
            let ds_w = ds * tot_len;
            let dl = self.kart_lat - self.rivals[ci].lat;
            let dist2 = ds_w * ds_w + dl * dl;
            if dist2 < kart_min_sep * kart_min_sep && (self.kart_air_y - self.rivals[ci].air_y).abs() < 1.35 {
                let dist = dist2.sqrt();
                let (nl, ns) = if dist > 1e-4 {
                    (dl / dist, ds_w / dist)
                } else {
                    (if self.kart_lat >= self.rivals[ci].lat { 1.0 } else { -1.0 }, 0.0)
                };
                let overlap = 1.94 - dist;
                let push_l = nl * overlap * 0.52;
                let push_s = (ns * overlap * 0.52) / tot_len;
                self.kart_lat += push_l;
                self.rivals[ci].lat -= push_l;
                self.kart_s = (self.kart_s + push_s).rem_euclid(1.0);
                self.rivals[ci].s = (self.rivals[ci].s - push_s).rem_euclid(1.0);
                let (r_node_w, _) = self.track.sample(self.rivals[ci].s);
                let rival_wall = (r_node_w.half_w - 0.72).max(2.4);
                if self.kart_lat.abs() > wall_limit {
                    let excess = self.kart_lat.signum() * (self.kart_lat.abs() - wall_limit);
                    self.kart_lat = self.kart_lat.clamp(-wall_limit, wall_limit);
                    self.rivals[ci].lat = (self.rivals[ci].lat - excess).clamp(-rival_wall, rival_wall);
                }
                if self.rivals[ci].lat.abs() > rival_wall {
                    let excess = self.rivals[ci].lat.signum() * (self.rivals[ci].lat.abs() - rival_wall);
                    self.rivals[ci].lat = self.rivals[ci].lat.clamp(-rival_wall, rival_wall);
                    self.kart_lat = (self.kart_lat - excess).clamp(-wall_limit, wall_limit);
                }
                // Momentum-conserving equal-mass relative-velocity impulse (e = 0.48)
                let rv_l = self.lat_vel - self.rivals[ci].lat_vel;
                let rv_s = self.kart_speed_mps - self.rivals[ci].speed_mps;
                let vn = rv_l * nl + rv_s * ns;
                if vn < 0.0 {
                    let j_imp = -0.74 * vn; // -(1 + 0.48) * vn / 2.0
                    self.lat_vel += nl * j_imp;
                    self.rivals[ci].lat_vel -= nl * j_imp;
                    self.kart_speed_mps = (self.kart_speed_mps + ns * j_imp).clamp(10.0, 92.0);
                    self.rivals[ci].speed_mps = (self.rivals[ci].speed_mps - ns * j_imp).clamp(14.0, 76.0);
                    self.kart_speed = self.kart_speed_mps / tot_len;
                    self.rivals[ci].speed_s = self.rivals[ci].speed_mps / tot_len;
                    let spin = (j_imp * 0.22).clamp(0.2, 2.2);
                    self.kart_yaw_vel -= nl * spin;
                    self.rivals[ci].yaw_vel += nl * spin;
                    self.roll_vel -= nl * spin * 1.3;
                    self.rivals[ci].roll_vel += nl * spin * 1.15;
                }
                self.hover_vel += 0.9;
                self.kart_bump_timer = 0.28;
                self.just_bumped_kart = true;
                self.harmony_pulse = self.harmony_pulse.max(0.55);
                self.rivals[ci].sync_pose(&self.track);
                self.companions[ci] = (self.rivals[ci].s, self.rivals[ci].lat);
                self.companion_lat_vel[ci] = self.rivals[ci].lat_vel;
            }
        }
        // Pairwise rival-to-rival separation & momentum-conserving 3D impulse response
        for (a, b) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if (self.rivals[a].air_y - self.rivals[b].air_y).abs() >= 1.35 {
                continue;
            }
            let mut ds = self.rivals[a].s - self.rivals[b].s;
            if ds > 0.5 { ds -= 1.0; } else if ds < -0.5 { ds += 1.0; }
            let ds_w = ds * tot_len;
            let dl = self.rivals[a].lat - self.rivals[b].lat;
            let d2 = ds_w * ds_w + dl * dl;
            if d2 < kart_min_sep * kart_min_sep {
                let dist = d2.sqrt().max(1e-4);
                let overlap = 1.92 - dist;
                let (nl, ns) = if dist > 1e-4 { (dl / dist, ds_w / dist) } else { (1.0, 0.0) };
                let (ra_node, _) = self.track.sample(self.rivals[a].s);
                let (rb_node, _) = self.track.sample(self.rivals[b].s);
                let wall_a = (ra_node.half_w - 0.72).max(2.4);
                let wall_b = (rb_node.half_w - 0.72).max(2.4);
                let push_s = (ns * overlap * 0.5) / tot_len;
                self.rivals[a].lat = (self.rivals[a].lat + nl * overlap * 0.5).clamp(-wall_a, wall_a);
                self.rivals[b].lat = (self.rivals[b].lat - nl * overlap * 0.5).clamp(-wall_b, wall_b);
                self.rivals[a].s = (self.rivals[a].s + push_s).rem_euclid(1.0);
                self.rivals[b].s = (self.rivals[b].s - push_s).rem_euclid(1.0);
                let rv_l = self.rivals[a].lat_vel - self.rivals[b].lat_vel;
                let rv_s = self.rivals[a].speed_mps - self.rivals[b].speed_mps;
                let vn = rv_l * nl + rv_s * ns;
                if vn < 0.0 {
                    let j_imp = -0.72 * vn;
                    self.rivals[a].lat_vel += nl * j_imp;
                    self.rivals[b].lat_vel -= nl * j_imp;
                    self.rivals[a].speed_mps = (self.rivals[a].speed_mps + ns * j_imp).clamp(14.0, 76.0);
                    self.rivals[b].speed_mps = (self.rivals[b].speed_mps - ns * j_imp).clamp(14.0, 76.0);
                    self.rivals[a].speed_s = self.rivals[a].speed_mps / tot_len;
                    self.rivals[b].speed_s = self.rivals[b].speed_mps / tot_len;
                }
                self.rivals[a].sync_pose(&self.track);
                self.rivals[b].sync_pose(&self.track);
                self.companions[a] = (self.rivals[a].s, self.rivals[a].lat);
                self.companions[b] = (self.rivals[b].s, self.rivals[b].lat);
            }
        }

        self.speed_kmh = self.kart_speed_mps * 3.6;
        if self.kart_s < old_s && (old_s - self.kart_s) > 0.5 {
            self.lap += 1;
            self.last_lap_time = self.lap_time;
            if self.best_lap_time <= 0.0 || self.lap_time < self.best_lap_time {
                self.best_lap_time = self.lap_time;
            }
            self.lap_time = 0.0;
            self.just_finished_lap = true;
            self.ring_collected_mask = 0;
            self.last_gate_passed = -1;
            self.hud_dirty = true;
        }

        // Detect Boost Pad crossings along track deck (`BOOST_PAD_S`)
        if self.kart_lat.abs() < 3.6 {
            let pad_hit_s = (10.5 / tot_len).max(0.005);
            for &ps in &BOOST_PAD_S {
                let mut ds = self.kart_s - ps;
                if ds > 0.5 { ds -= 1.0; } else if ds < -0.5 { ds += 1.0; }
                if ds.abs() < pad_hit_s && self.pad_boost_timer < 0.90 {
                    self.pad_boost_timer = 1.35;
                    self.boost_charge = (self.boost_charge + 0.18).min(1.0);
                    self.harmony_pulse = self.harmony_pulse.max(0.85);
                    self.just_hit_pad = true;
                    self.hud_dirty = true;
                    break;
                }
            }
        }

        // Compute live race rank among 4 contenders
        let player_prog = (self.lap as f32) + self.kart_s;
        let mut rank = 1usize;
        for ci in 0..3 {
            let comp_prog = (self.companion_laps[ci] as f32) + self.companions[ci].0;
            if comp_prog > player_prog {
                rank += 1;
            }
        }
        self.race_pos = rank;

        // Yaw-slip dynamics (drift turn-in + dorsal stabilizer weathervane torque)
        let desired_slip = if inp.drift && steer_cmd.abs() > 0.05 {
            steer_cmd * 0.36
        } else {
            steer_cmd * 0.08 - self.slip_angle * 0.42
        };
        let yaw_acc = (desired_slip - self.drift_slip) * 44.0 - self.kart_yaw_vel * 9.0;
        self.kart_yaw_vel = (self.kart_yaw_vel + yaw_acc * d).clamp(-5.0, 5.0);
        let raw_slip = self.drift_slip + self.kart_yaw_vel * d;
        if raw_slip.abs() > 0.55 {
            self.drift_slip = raw_slip.clamp(-0.55, 0.55);
            self.kart_yaw_vel = 0.0;
        } else {
            self.drift_slip = raw_slip;
        }

        let (node, _) = self.track.sample(self.kart_s);

        // Hyper-Focal Crest Hover-Jump Airtime + 4-Corner Ground-Effect Cushion Suspension
        let launch_v = hf_crest_launch_factor(node.crest_k, self.kart_speed_mps, self.ecc, self.focus);
        if self.kart_air_y <= 0.01 && self.kart_air_vel <= 0.0 && launch_v > 0.65 {
            self.kart_air_vel = (launch_v * 0.95).clamp(1.2, 6.8);
            self.is_airborne = true;
            self.harmony_pulse = self.harmony_pulse.max(0.45);
        }
        if self.kart_air_y > 0.0 || self.kart_air_vel > 0.0 {
            self.kart_air_vel -= 15.5 * d;
            self.kart_air_y += self.kart_air_vel * d;
            if self.kart_air_y <= 0.0 {
                if self.is_airborne {
                    self.landing_pulse = 1.0;
                    self.hover_vel -= 2.4;
                    self.harmony_pulse = self.harmony_pulse.max(0.55);
                }
                self.kart_air_y = 0.0;
                self.kart_air_vel = 0.0;
                self.is_airborne = false;
            } else {
                self.is_airborne = true;
            }
        }

        let base_eq_y = 0.86
            + (self.time * 2.6).sin() * 0.045
            + node.bank.abs() * 0.07
            + if self.pad_boost_timer > 0.0 { 0.085 } else { 0.0 }
            - (self.aero_downforce * 0.025).min(0.06);
        let corners: [(f32, f32); 4] = [(-0.74, 0.95), (0.74, 0.95), (-0.74, -0.95), (0.74, -0.95)];
        let sr_sin = self.kart_roll.sin();
        let sp_sin = self.kart_pitch.sin();
        let air_blend = (1.0 - (self.kart_air_y / 0.35)).clamp(0.0, 1.0);
        let mut f_heave = 0.0_f32;
        let mut t_roll_c = 0.0_f32;
        let mut t_pitch_c = 0.0_f32;
        for ci in 0..4 {
            let (lx, lz) = corners[ci];
            let h_i = (self.kart_hover_y + self.kart_air_y + lx * sr_sin + lz * sp_sin).max(0.18);
            let v_i = self.hover_vel + lx * self.roll_vel + lz * self.pitch_vel;
            let eq_i = (base_eq_y + self.weight_shift_long * lz * 0.14 + self.weight_shift_lat * lx * 0.12).clamp(0.56, 1.15);
            let f_i = hf_cushion_force(h_i, v_i, eq_i, self.ecc, self.focus) * air_blend;
            self.corner_h[ci] = h_i;
            self.corner_load[ci] = (1.0 + (f_i / 28.0) - self.weight_shift_long * lz * 0.38 - self.weight_shift_lat * lx * 0.30).clamp(0.15, 2.6);
            f_heave += f_i * 0.25;
            t_roll_c += lx * f_i * 0.22;
            t_pitch_c += lz * f_i * 0.22;
        }
        self.hover_vel += (f_heave + self.road_rumble * 1.45) * d;
        let raw_hy = self.kart_hover_y + self.hover_vel * d;
        if !(0.54..=1.24).contains(&raw_hy) {
            self.kart_hover_y = raw_hy.clamp(0.54, 1.24);
            self.hover_vel = 0.0;
        } else {
            self.kart_hover_y = raw_hy;
        }

        let desired_roll = -steer_cmd * (if inp.drift { 0.34 } else { 0.24 }) - node.bank * 0.65 - self.weight_shift_lat * 0.14;
        let roll_acc = (desired_roll - self.kart_roll) * 48.0 - self.roll_vel * 9.5 + t_roll_c;
        self.roll_vel += roll_acc * d;
        let raw_roll = self.kart_roll + self.roll_vel * d;
        if raw_roll.abs() > 0.48 {
            self.kart_roll = raw_roll.clamp(-0.48, 0.48);
            self.roll_vel = 0.0;
        } else {
            self.kart_roll = raw_roll;
        }

        let desired_pitch = if self.is_airborne {
            (self.kart_air_vel * 0.025).clamp(-0.14, 0.16)
        } else {
            (self.weight_shift_long * 0.085
                + if boosting || self.pad_boost_timer > 0.1 { 0.055 } else { 0.0 })
                .clamp(-0.16, 0.18)
        };
        let pitch_acc = (desired_pitch - self.kart_pitch) * 42.0 - self.pitch_vel * 9.0 + t_pitch_c;
        self.pitch_vel += pitch_acc * d;
        let raw_pitch = self.kart_pitch + self.pitch_vel * d;
        if raw_pitch.abs() > 0.22 {
            self.kart_pitch = raw_pitch.clamp(-0.22, 0.22);
            self.pitch_vel = 0.0;
        } else {
            self.kart_pitch = raw_pitch;
        }

        let (sr, cr) = self.kart_roll.sin_cos();
        let yaw_slip = self.drift_slip;
        let (sy, cy) = yaw_slip.sin_cos();
        let yawed_fwd = norm3(add3(mul3(node.fwd, cy), mul3(node.right, sy)));
        let rolled_right = norm3(add3(mul3(cross3(node.up, yawed_fwd), cr), mul3(node.up, sr)));
        let rolled_up0 = norm3(cross3(yawed_fwd, rolled_right));
        let (sp, cp) = self.kart_pitch.sin_cos();
        let pitched_fwd = norm3(add3(mul3(yawed_fwd, cp), mul3(rolled_up0, sp)));
        let pitched_up = norm3(sub3(mul3(rolled_up0, cp), mul3(yawed_fwd, sp)));

        self.kart_fwd = pitched_fwd;
        self.kart_right = rolled_right;
        self.kart_up = pitched_up;
        self.kart_pos = add3(
            add3(node.pos, mul3(node.right, self.kart_lat)),
            mul3(node.up, self.kart_hover_y + self.kart_air_y),
        );

        let gate_f = self.kart_s * (HARMONY_GATES as f32);
        let gate_i = (gate_f.floor() as isize).rem_euclid(HARMONY_GATES as isize);
        let gate_frac = gate_f - gate_f.floor();
        let bit = 1u32 << (gate_i as u32);
        if gate_frac > 0.40 && gate_frac < 0.70 && (self.ring_collected_mask & bit) == 0 && self.kart_lat.abs() < 5.6 {
            self.ring_collected_mask |= bit;
            self.last_gate_passed = gate_i;
            self.harmony_rings = self.ring_collected_mask.count_ones() as usize;
            self.total_rings_collected += 1;
            self.flow_combo = (self.flow_combo + 1).min(8);
            self.boost_charge = (self.boost_charge + 0.18).min(1.0);
            self.harmony_pulse = hf_impulse_falloff_f32(0.0, 1.0, self.focus).max(1.0);
            self.just_passed_gate = true;
            self.trigger_celebration_firework();
            self.hud_dirty = true;
        }
        self.fireworks.retain(|f| (self.time - f.spawn_t) < f.dur);
    }

    fn step_cloth_and_field(&mut self, d: f32, boosting: bool) {
        let (node, _) = self.track.sample(self.kart_s);
        let neck_anchor = add3(
            sub3(self.kart_pos, mul3(self.kart_fwd, 0.24)),
            add3(mul3(self.kart_up, 0.95), mul3(self.kart_right, -0.14)),
        );
        self.scarf_pts[0] = neck_anchor;
        self.scarf_prev[0] = neck_anchor;
        let wind = add3(
            mul3(self.kart_fwd, -(7.5 + self.kart_speed_mps * 0.14)),
            add3(
                mul3(self.kart_right, -2.4 + (self.time * 4.5).sin() * 1.35 - self.kart_roll * 2.8 - self.lat_vel * 0.45),
                [0.0, 0.65 + (self.time * 5.2).cos() * 0.55, 0.0],
            ),
        );
        let k_pt_loc = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
            add3(self.kart_pos, add3(mul3(self.kart_right, lx), add3(mul3(self.kart_up, ly), mul3(self.kart_fwd, lz))))
        };
        let deck_y = (node.pos[1] + self.kart_lat * node.right[1]).max(0.15);
        let scarf_min_y = (deck_y + 0.26).max(0.36);
        let helm_c = k_pt_loc(0.0, 1.03, -0.10);
        let torso_c = k_pt_loc(0.0, 0.52, -0.18);
        let hull_c = k_pt_loc(0.0, 0.26, -0.96);

        let seg_len = 0.24_f32;
        for i in 1..7 {
            let cur = self.scarf_pts[i];
            let prev = self.scarf_prev[i];
            let vel = mul3(sub3(cur, prev), 0.88);
            self.scarf_prev[i] = cur;
            self.scarf_pts[i] = add3(add3(cur, vel), mul3(wind, d * d * 2.8));
        }
        let push_out_sphere = |p: &mut [f32; 3], sc: [f32; 3], sr: f32| {
            let dv = sub3(*p, sc);
            let d2 = dot3(dv, dv);
            if d2 < sr * sr {
                let dl = d2.sqrt().max(1e-4);
                *p = add3(sc, mul3(dv, sr / dl));
            }
        };
        for _ in 0..3 {
            for i in 1..7 {
                let a = self.scarf_pts[i - 1];
                let b = self.scarf_pts[i];
                let diff = sub3(b, a);
                let len = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt().max(1e-5);
                let mut np = add3(a, mul3(diff, seg_len / len));
                // Anti-clipping against helmet, torso, rear stabilizer fin, and track deck
                push_out_sphere(&mut np, helm_c, 0.34);
                push_out_sphere(&mut np, torso_c, 0.38);
                push_out_sphere(&mut np, hull_c, 0.46);
                if np[1] < scarf_min_y {
                    np[1] = scarf_min_y;
                }
                self.scarf_pts[i] = np;
            }
        }

        // Real 3-strand aerodynamic Verlet ponytail (main tail + 2 wispy side strands)
        let lean_r_pt = -self.kart_roll * 0.85;
        let p_up_pt = norm3(add3(self.kart_up, mul3(self.kart_right, lean_r_pt * 0.35)));
        let p_fwd_pt = norm3(add3(self.kart_fwd, mul3(self.kart_up, 0.12)));
        let hair_tie = add3(
            k_pt_loc(0.0, 1.07, -0.27),
            add3(mul3(p_up_pt, 0.02), mul3(p_fwd_pt, -0.02)),
        );
        self.ponytail_main[0] = hair_tie;
        self.ponytail_main_prev[0] = hair_tie;
        let p_drag = -(6.0 + self.kart_speed_mps * 0.34);
        let base_wind = add3(
            mul3(self.kart_fwd, p_drag),
            add3(
                mul3(self.kart_right, -self.lat_vel * 0.55 - self.kart_roll * 3.8),
                [0.0, -9.81 * 0.42 - self.kart_air_vel * 0.85, 0.0],
            ),
        );
        for i in 1..8 {
            let fi = i as f32;
            let hf_sway = hf_cantilever_sway_f32(fi / 7.0, (self.time * 8.2 - fi * 0.95).sin(), self.focus);
            let wave = hf_sway * (1.25 + self.kart_speed_mps * 0.045);
            let lift = (self.time * 6.4 - fi * 0.72).cos() * (0.9 + self.kart_speed_mps * 0.025);
            let cur = self.ponytail_main[i];
            let wake_v = self.particulate_field.sample_velocity_linear_fast(cur);
            let f_wind = add3(
                add3(base_wind, mul3(wake_v, 0.22)),
                add3(mul3(self.kart_right, wave), mul3(self.kart_up, lift)),
            );
            let vel = mul3(sub3(cur, self.ponytail_main_prev[i]), 0.86);
            self.ponytail_main_prev[i] = cur;
            self.ponytail_main[i] = add3(add3(cur, vel), mul3(f_wind, d * d * 2.5));
        }
        let seg_pt = 0.155_f32;
        for _ in 0..4 {
            for i in 1..8 {
                let a = self.ponytail_main[i - 1];
                let diff = sub3(self.ponytail_main[i], a);
                let len = dot3(diff, diff).sqrt().max(1e-5);
                let mut np = add3(a, mul3(diff, seg_pt / len));
                push_out_sphere(&mut np, helm_c, 0.25);
                push_out_sphere(&mut np, torso_c, 0.36);
                push_out_sphere(&mut np, hull_c, 0.46);
                if np[1] < scarf_min_y {
                    np[1] = scarf_min_y;
                }
                self.ponytail_main[i] = np;
            }
        }
        self.ponytail_sub_l[0] = self.ponytail_main[1];
        self.ponytail_sub_l_prev[0] = self.ponytail_main[1];
        self.ponytail_sub_r[0] = self.ponytail_main[1];
        self.ponytail_sub_r_prev[0] = self.ponytail_main[1];
        for i in 1..5 {
            let fi = i as f32;
            let cl = self.ponytail_sub_l[i];
            let cr = self.ponytail_sub_r[i];
            let wv_l = self.particulate_field.sample_velocity_linear_fast(cl);
            let wv_r = self.particulate_field.sample_velocity_linear_fast(cr);
            let wl = add3(
                add3(base_wind, mul3(wv_l, 0.20)),
                add3(
                    mul3(self.kart_right, -0.55 + (self.time * 9.5 - fi * 1.1).sin() * 1.1),
                    mul3(self.kart_up, 0.45 + (self.time * 7.1 - fi * 0.9).cos() * 0.75),
                ),
            );
            let wr = add3(
                add3(base_wind, mul3(wv_r, 0.20)),
                add3(
                    mul3(self.kart_right, 0.55 + (self.time * 9.1 - fi * 1.3 + 1.2).sin() * 1.1),
                    mul3(self.kart_up, 0.35 + (self.time * 6.8 - fi * 0.8 + 0.9).cos() * 0.75),
                ),
            );
            let vl = mul3(sub3(cl, self.ponytail_sub_l_prev[i]), 0.85);
            self.ponytail_sub_l_prev[i] = cl;
            self.ponytail_sub_l[i] = add3(add3(cl, vl), mul3(wl, d * d * 2.4));
            let vr = mul3(sub3(cr, self.ponytail_sub_r_prev[i]), 0.85);
            self.ponytail_sub_r_prev[i] = cr;
            self.ponytail_sub_r[i] = add3(add3(cr, vr), mul3(wr, d * d * 2.4));
        }
        let seg_sub = 0.145_f32;
        for _ in 0..3 {
            for i in 1..5 {
                let al = self.ponytail_sub_l[i - 1];
                let dl = sub3(self.ponytail_sub_l[i], al);
                let ll = dot3(dl, dl).sqrt().max(1e-5);
                let mut npl = mix3(add3(al, mul3(dl, seg_sub / ll)), self.ponytail_main[i + 1], 0.34);
                push_out_sphere(&mut npl, helm_c, 0.25);
                push_out_sphere(&mut npl, torso_c, 0.36);
                push_out_sphere(&mut npl, hull_c, 0.46);
                if npl[1] < scarf_min_y { npl[1] = scarf_min_y; }
                self.ponytail_sub_l[i] = npl;

                let ar = self.ponytail_sub_r[i - 1];
                let dr = sub3(self.ponytail_sub_r[i], ar);
                let lr = dot3(dr, dr).sqrt().max(1e-5);
                let mut npr = mix3(add3(ar, mul3(dr, seg_sub / lr)), self.ponytail_main[i + 1], 0.34);
                push_out_sphere(&mut npr, helm_c, 0.25);
                push_out_sphere(&mut npr, torso_c, 0.36);
                push_out_sphere(&mut npr, hull_c, 0.46);
                if npr[1] < scarf_min_y { npr[1] = scarf_min_y; }
                self.ponytail_sub_r[i] = npr;
            }
        }

        // Update Hyper-Focal T-Spline Particulate Field from 6 live controllers (including BoundaryDeflector) & advect wake motes
        self.field_controllers = build_kart_field_controllers(
            self.kart_pos,
            self.kart_fwd,
            self.kart_right,
            self.kart_up,
            self.kart_speed_mps,
            self.drift_slip,
            self.harmony_pulse,
            self.ecc,
            self.focus,
        );
        self.particulate_field
            .recenter([self.kart_pos[0], self.kart_pos[1] + 0.8, self.kart_pos[2]]);
        self.last_field_diag =
            self.particulate_field
                .update_from_controllers(&self.field_controllers, self.time, 4, 0.14);
        let emit_anchors = [
            self.field_controllers[0].pos,
            self.field_controllers[1].pos,
            self.field_controllers[2].pos,
        ];
        self.wake_particles
            .step_serial(&self.particulate_field, &emit_anchors, d, 0.42);
        // Prevent any wake particle from clipping below track deck or lagoon water
        self.wake_particles.clamp_above_floor((deck_y + 0.10).max(0.12), 0.38);

        // Step coupled Hyper-Focal StrandSoA hair/scarf locks along the CombAlign field & enforce deck clip guards
        let segs_h = self.hair_strands.segs_per_strand;
        for si in 0..self.hair_strands.n_strands.min(4) {
            let root = if si < 3 {
                self.ponytail_main[0]
            } else {
                self.scarf_pts[0]
            };
            self.hair_strands.px[si * segs_h] = root[0];
            self.hair_strands.py[si * segs_h] = root[1];
            self.hair_strands.pz[si * segs_h] = root[2];
        }
        self.last_strand_stats = self.hair_strands.step_serial(
            &self.particulate_field,
            &[helm_c, torso_c],
            d,
            0.38,
            0.48,
            2,
        );
        for i in 1..8usize {
            let mut sp = [
                self.hair_strands.px[i],
                self.hair_strands.py[i],
                self.hair_strands.pz[i],
            ];
            let old_p = self.ponytail_main[i];
            let mut mixed = mix3(old_p, sp, 0.14);
            push_out_sphere(&mut mixed, helm_c, 0.25);
            push_out_sphere(&mut mixed, torso_c, 0.36);
            push_out_sphere(&mut mixed, hull_c, 0.46);
            if mixed[1] < scarf_min_y {
                mixed[1] = scarf_min_y;
            }
            // Shift previous position by blend delta so Verlet integration does not inject phantom velocity.
            self.ponytail_main_prev[i] = add3(self.ponytail_main_prev[i], sub3(mixed, old_p));
            self.ponytail_main[i] = mixed;
            if i < 7 && self.hair_strands.n_strands >= 4 {
                let sidx = 3 * segs_h + i;
                sp = [
                    self.hair_strands.px[sidx],
                    self.hair_strands.py[sidx],
                    self.hair_strands.pz[sidx],
                ];
                let old_s = self.scarf_pts[i];
                let mut sm = mix3(old_s, sp, 0.12);
                push_out_sphere(&mut sm, helm_c, 0.34);
                push_out_sphere(&mut sm, torso_c, 0.38);
                push_out_sphere(&mut sm, hull_c, 0.46);
                if sm[1] < scarf_min_y {
                    sm[1] = scarf_min_y;
                }
                self.scarf_prev[i] = add3(self.scarf_prev[i], sub3(sm, old_s));
                self.scarf_pts[i] = sm;
            }
        }
        self.refresh_volumes(boosting);

        self.rebuild_scene_ellipsoids();
        let (_, pull_in) = self.desired_and_guarded_camera_eye();
        self.cam_clip_pull_in = pull_in;
    }
    pub fn step(&mut self, dt: f32, inp: InputState) {
        let total_d = dt.clamp(0.001, 0.05);
        self.just_passed_gate = false;
        self.just_hit_pad = false;
        self.just_finished_lap = false;
        self.just_hit_curb = false;
        self.just_bumped_kart = false;
        let tot_len = self.track.total_len.max(100.0);
        let max_sub_dt = 1.0 / 120.0_f32;
        let n_sub = (total_d / max_sub_dt).ceil().clamp(1.0, 6.0) as usize;
        let d = total_d / n_sub as f32;
        let mut last_boosting = false;
        for _ in 0..n_sub {
            self.time += d;
            self.lap_time += d;
            self.harmony_pulse = (self.harmony_pulse - d * 1.4).max(0.0);
            self.pad_boost_timer = (self.pad_boost_timer - d).max(0.0);
            self.curb_impact_timer = (self.curb_impact_timer - d).max(0.0);
            self.kart_bump_timer = (self.kart_bump_timer - d).max(0.0);
            self.landing_pulse = (self.landing_pulse - d * 2.2).max(0.0);
            let (boosting, old_s, steer_cmd, wall_limit) = self.step_rivals_and_long_lat(d, tot_len, inp);
            self.step_collisions_and_suspension(d, tot_len, inp, boosting, old_s, steer_cmd, wall_limit);
            last_boosting = boosting;
        }
        self.step_cloth_and_field(total_d, last_boosting);
    }

    /// Resolve raw desired camera eye + look target and enforce full track-deck, water-plane & solid-obstacle clip guard.
    pub fn desired_and_guarded_camera_eye(&self) -> (([f32; 3], [f32; 3]), f32) {
        let boost_k = ((self.kart_speed_mps - 39.0) / 27.0).clamp(0.0, 1.0);
        let cam_back_kick = boost_k * 0.55;
        let (base_eye, target) = match self.cam_mode {
            0 => (
                add3(
                    sub3(self.kart_pos, mul3(self.kart_fwd, 6.8 + cam_back_kick)),
                    add3(mul3(self.kart_up, 2.25), mul3(self.kart_right, 0.55 - self.drift_slip * 0.45)),
                ),
                add3(add3(self.kart_pos, mul3(self.kart_fwd, 10.5)), [0.0, 1.15, 0.0]),
            ),
            1 => (
                add3(
                    sub3(self.kart_pos, mul3(self.kart_fwd, 11.2)),
                    add3(mul3(self.kart_up, 4.6), mul3(self.kart_right, -2.6)),
                ),
                add3(add3(self.kart_pos, mul3(self.kart_fwd, 12.0)), [0.0, 1.1, 0.0]),
            ),
            2 => (
                add3(
                    sub3(self.kart_pos, mul3(self.kart_fwd, 5.1)),
                    add3(mul3(self.kart_up, 1.38), mul3(self.kart_right, -0.75)),
                ),
                add3(add3(self.kart_pos, mul3(self.kart_fwd, 8.0)), [0.0, 0.95, 0.0]),
            ),
            _ => {
                let ang = self.time * 0.25 + self.cam_orbit_yaw;
                let off = [ang.sin() * 7.6, 2.45 + self.cam_orbit_pitch * 2.2, ang.cos() * 7.6];
                (add3(self.kart_pos, off), add3(self.kart_pos, [0.0, 0.72, 0.0]))
            }
        };

        let raw_eye = if self.cam_mode != 3 && (self.cam_orbit_yaw.abs() > 1e-3 || self.cam_orbit_pitch.abs() > 1e-3) {
            let rel = sub3(base_eye, target);
            let (sy, cy) = self.cam_orbit_yaw.sin_cos();
            let rx = rel[0] * cy + rel[2] * sy;
            let rz = -rel[0] * sy + rel[2] * cy;
            add3(target, [rx, (rel[1] + self.cam_orbit_pitch * 3.0).max(0.6), rz])
        } else {
            base_eye
        };
        let rumble_cam = if self.cam_mode != 3 {
            self.road_rumble * 0.028 * (self.time * 42.0).sin()
        } else {
            0.0
        };

        let anchor = add3(self.kart_pos, [0.0, 0.92, 0.0]);
        let mut safe_eye = [raw_eye[0], raw_eye[1] + rumble_cam, raw_eye[2]];
        let mut pull_in = 0.0_f32;

        // 1. Solid-ellipsoid spring-arm pull-in (ignores player's own ellipsoids `0..player_ellip_end` & glow/cloud)
        let arm = sub3(safe_eye, anchor);
        let arm_len = dot3(arm, arm).sqrt().max(1e-4);
        let skip_lo = self.static_ellip_count.min(self.soa.count);
        let skip_hi = self.player_ellip_end.min(self.soa.count);
        if self.soa.count > skip_hi.saturating_sub(skip_lo) && arm_len > 0.5 {
            let mut best_t = 1.0_f32;
            for step in 1..=8 {
                let t = (step as f32) / 8.0;
                let sample = add3(anchor, mul3(arm, t));
                let mut blocked = false;
                for i in 0..self.soa.count {
                    if i >= skip_lo && i < skip_hi {
                        continue;
                    }
                    let mat = self.soa.mat_id[i];
                    if self.soa.emissive[i] >= 0.8 || mat == MaterialKind::CloudMist as u8 || mat == MaterialKind::PlasmaRing as u8 {
                        continue;
                    }
                    let br = self.soa.bound_r[i] + 0.48;
                    let dx = sample[0] - self.soa.cx[i];
                    let dy = sample[1] - self.soa.cy[i];
                    let dz = sample[2] - self.soa.cz[i];
                    if dx * dx + dy * dy + dz * dz < br * br && self.soa.sd_only(i, sample) < 0.34 {
                        blocked = true;
                        break;
                    }
                }
                if blocked {
                    best_t = ((step as f32 - 1.0) / 8.0).clamp(0.28, 1.0);
                    break;
                }
            }
            if best_t < 0.999 {
                pull_in = 1.0 - best_t;
                safe_eye = add3(anchor, mul3(arm, best_t));
            }
        }

        // 2. Water plane clearance (`y >= 0.72`)
        if safe_eye[1] < 0.72 {
            safe_eye[1] = 0.72;
        }

        // 3. Track-deck & curb-wall roof/floor clearance around any nearby spline node
        let mut min_deck_y = 0.72_f32;
        for n in &self.track.nodes {
            let rel = sub3(safe_eye, n.pos);
            let along = dot3(rel, n.fwd);
            if along.abs() < 4.5 {
                let lat = dot3(rel, n.right);
                if lat.abs() < n.half_w + 1.15 {
                    let deck_y = n.pos[1] + n.right[1] * lat + 0.88;
                    if deck_y > min_deck_y {
                        min_deck_y = deck_y;
                    }
                }
            }
        }
        if safe_eye[1] < min_deck_y {
            safe_eye[1] = min_deck_y;
        }

        ((safe_eye, target), pull_in)
    }

    pub fn camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        self.build_solis_camera_frame(w, h)
    }

    fn build_solis_camera_frame(&self, w: usize, h: usize) -> CameraFrame {
        let speed_raw = ((self.kart_speed_mps - 34.0) / 30.0).clamp(0.0, 1.0);
        let inv_foc = 1.0 / hf_asinh_fast_f32(self.focus.max(0.25)).max(1e-4);
        let speed_k = hf_anim_focus_ease_f32(speed_raw, self.focus, inv_foc);
        let _rot_check = hf_rot3_from_euler(self.cam_orbit_yaw, self.cam_orbit_pitch, 0.0);
        let base_fov = match self.cam_mode {
            1 => 56.0,
            2 => 60.0,
            _ => 52.0,
        };
        let fov = base_fov + speed_k * 7.2 + self.draft_intensity * 1.8;
        let ((eye, target), _) = self.desired_and_guarded_camera_eye();
        CameraFrame::build(eye, target, fov, w, h)
    }

    pub fn render_params(&self, cam: &CameraFrame) -> RenderParams {
        self.build_solis_render_params(cam)
    }

    fn build_solis_render_params(&self, cam: &CameraFrame) -> RenderParams {
        let m = &MOODS[self.mood_idx % MOODS.len()];
        let fp = &FOCAL_PRESETS[self.focal_idx % FOCAL_PRESETS.len()];
        let az = m.sun_az_deg.to_radians();
        let el = m.sun_el_deg.to_radians();
        let sun_dir = norm3([az.sin() * el.cos(), el.sin(), az.cos() * el.cos()]);
        let dist_kart = sub3(self.kart_pos, cam.eye);
        let focal_dist = (dist_kart[0] * dist_kart[0] + dist_kart[1] * dist_kart[1] + dist_kart[2] * dist_kart[2])
            .sqrt()
            .max(3.2)
            + 1.6;
        let foc = self.focus.abs().max(0.20);
        let inv_asinh_focus = 1.0 / foc.asinh().max(1e-4);
        let foc_s = foc.max(0.25);
        let smin_scale = 1.0 + 0.14 * self.ecc * (foc_s * 0.6).asinh() * inv_asinh_focus;
        RenderParams {
            mood_id: self.mood_idx,
            sun_dir,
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
            ecc: self.ecc,
            focus: self.focus,
            inv_asinh_focus,
            smin_scale,
            focal_dist,
            aperture_fstop: fp.fstop,
            dof_strength: fp.dof_strength,
            bloom_strength: m.bloom_strength,
            exposure: m.exposure,
            time: self.time,
            track_s_kart: self.kart_s,
            kart_pos: self.kart_pos,
            harmony_pulse: self.harmony_pulse,
            showcase_env: 0,
        }
    }

    pub fn rebuild_scene_ellipsoids(&mut self) {
        rebuild_scene_ellipsoids_impl(self);
        self.rebuild_scene_tsplines();
    }

    /// Populates Closed-Form Analytic Hyper-Focal T-Splines (	ris=0, ellips=0, march=0)
    /// for CPU EcstaticaHF rendering of Solis Drift (hero kart, sculpted Veronica pilot with
    /// Verlet scarf + 3-strand Marschner ponytail, 3 rival gliders, Torii gates, islands & lighthouse).
    pub fn rebuild_scene_tsplines(&mut self) {
        rebuild_scene_tsplines_impl(self);
    }
}

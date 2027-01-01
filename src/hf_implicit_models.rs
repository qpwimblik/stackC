//! Zero-Triangle Photoreal Hyper-Focal Analytic Implicit Models (`src/hf_implicit_models.rs`).
//!
//! Renders all 3 showcase models cleanly inside `CpuEcstaticaRenderer`'s unified `hf_zbuf`
//! using 0 triangles: C1/C2 continuous analytic SDF primitives, `asinh` hyper-focal smooth
//! union (`smin_hf`) & smooth subtraction (`smax_hf`), smooth Bezier S-spout & 1-formula
//! C-infinity elliptical loop handles, tight AABB ray-slab acceleration, conservative
//! coarse-to-fine cone-marching (`march_coarse`), hierarchical wood/foliage bounding groups,
//! 2-tap SDF AO, and 5-tap soft SDF shadows:
//! - Scene 0: Photoreal Male Upper Body, Anatomically Sculpted Head & 5-Fingered Hands
//! - Scene 1: Photoreal Ancient English Oak Tree with Fissured Bark & Lobed Leafy Canopy
//! - Scene 2: Photoreal Song-Dynasty Celadon Porcelain Teapot, Hollow Teacup & Amber Tea

use std::f32::consts::PI;

use crate::ecstatica_core::{
    add3, cross3, dot3, fast_cos, fast_sin, mix3, mul3, noise3, norm3, smoothstep_f32, sub3,
};
use crate::hf_implicit_sdf::*;
use crate::hf_particulate::eval_particulate_fiber_grain;
use crate::hyperfocal::{
    hf_asinh_fast_f32, hf_cantilever_sway_f32, hf_impulse_falloff_f32, hf_macro_relief_f32,
    hf_mat3_mul_vec, hf_mat3_transpose, hf_rot3_from_euler,
};

#[derive(Clone, Copy)]
pub struct HfImplicitPass {
    pub scene_kind: u8,
    pub time: f32,
    pub bound_center: [f32; 3],
    pub bound_radius: f32,
    pub hover_world: [f32; 3],
    pub hover_vel: [f32; 3],
    pub hover_strength: f32,
}

#[derive(Clone, Copy)]
pub struct HfImplicitHit {
    pub dist: f32,
    pub mat_tag: u16,
    pub local_p: [f32; 3],
    pub aux: f32,
}

pub struct HfImplicitMat {
    pub albedo: [f32; 3],
    pub normal: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub sss: f32,
    pub clearcoat: f32,
    pub ao_mult: f32,
    pub hair_aniso: bool,
    pub foliage_backlit: bool,
    pub skin_sss: bool,
}

// ---------------------------------------------------------------------------
// Core Hyper-Focal Analytic SDF Primitives & Operators (in `crate::hf_implicit_sdf`)
// ---------------------------------------------------------------------------

pub struct HfImplicitPrecomp {
    pub scene_kind: u8,
    pub time: f32,
    pub bound_center: [f32; 3],
    pub bound_radius: f32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    // Scene 0: Male static precomputed SegCaps + dynamic rigs
    head_pivot: [f32; 3],
    head_inv_rot: [f32; 9],
    gaze_x: f32,
    blink: f32,
    chest_expand: f32,
    shoulder_r: SegCap,
    shoulder_l: SegCap,
    lapel_sym: SegCap,
    collar_sym: SegCap,
    cuff_r: SegCap,
    cuff_l: SegCap,
    neck_core: SegCap,
    neck_scm_sym: SegCap,
    jaw_sym: SegCap,
    nose_bridge: SegCap,
    up_lip_sym: SegCap,
    sideburn_sym: SegCap,
    r_arm: [SegCap; 2],
    l_arm: [SegCap; 2],
    r_hand: HandRig,
    l_hand: HandRig,
    // Scene 1: Tree (Spatial hierarchy)
    wood_segs: Vec<SegCap>,
    wood_groups: Vec<SpatialGroup>,
    wood_bound_c: [f32; 3],
    wood_bound_r: f32,
    foliage: Vec<FoliageCluster>,
    foliage_groups: Vec<SpatialGroup>,
    crown_c: [f32; 3],
    crown_r: f32,
    // Scene 2: Teapot
    lid_pivot: [f32; 3],
    lid_inv_rot: [f32; 9],
    spout_segs: [SegCap; 8],
    bore_cap: SegCap,
    scoop_cap: SegCap,
    tea_ripple: f32,
}

impl HfImplicitPrecomp {
    pub fn new(pass: &HfImplicitPass) -> Self {
        let t = pass.time;
        let dummy = SegCap::new([0.0; 3], [0.0, 0.01, 0.0], 0.01, 0.01);
        let eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

        let (aabb_min, aabb_max) = match pass.scene_kind {
            0 => ([-1.56, -0.02, -1.56], [1.56, 3.08, 1.56]),
            1 => ([-5.45, -0.02, -5.45], [5.45, 7.65, 5.45]),
            _ => ([-3.70, 0.28, -3.70], [4.25, 3.25, 4.18]),
        };

        // --- Scene 0 Precomp ---
        let breath = 0.5 + 0.5 * fast_sin(t * 1.45);
        let chest_expand = 1.0 + 0.014 * breath;
        let head_yaw = 0.135 * fast_sin(t * 0.72 + 0.4);
        let head_pitch = 0.042 * fast_sin(t * 1.15);
        let head_roll = 0.024 * fast_sin(t * 0.62 - 0.3);
        let head_rot = hf_rot3_from_euler(head_yaw, head_pitch, head_roll);
        let head_inv_rot = hf_mat3_transpose(&head_rot);
        let blink_cyc = (t * 0.28 + 0.15).fract();
        let blink = if blink_cyc < 0.055 {
            fast_sin((blink_cyc / 0.055) * PI).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gaze_x = 0.006 * fast_sin(t * 0.90);
        let wrist_lift_r = 0.024 * fast_sin(t * 1.45 - 0.5);
        let wrist_lift_l = 0.020 * fast_sin(t * 1.45 + 0.8);
        let r_arm = [
            SegCap::new([0.46, 1.98, 0.02], [0.58, 1.62, 0.10], 0.148, 0.120),
            SegCap::new([0.58, 1.62, 0.10], [0.39, 1.50 + wrist_lift_r, 0.48], 0.120, 0.094),
        ];
        let l_arm = [
            SegCap::new([-0.46, 1.98, 0.02], [-0.59, 1.62, 0.08], 0.148, 0.120),
            SegCap::new([-0.59, 1.62, 0.08], [-0.40, 1.43 + wrist_lift_l, 0.44], 0.120, 0.094),
        ];
        let r_hand = build_hand_rig([0.36, 1.51 + wrist_lift_r, 0.53], [-0.28, 0.12, 0.95], 1.0, 0.68);
        let l_hand = build_hand_rig([-0.37, 1.43 + wrist_lift_l, 0.49], [0.22, -0.08, 0.97], -1.0, 0.52);

        // --- Scene 1 Precomp (Ancient Oak Tree + Spatial Bounding Hierarchy: 38 Botanical Sub-Clusters) ---
        let mut wood_segs = Vec::with_capacity(64);
        let mut wood_groups = Vec::with_capacity(7);
        let mut foliage = Vec::with_capacity(42);
        let mut foliage_groups = Vec::with_capacity(6);
        let focus = 1.25_f32;
        let cursor_push = |p: [f32; 3], scale: f32| -> [f32; 3] {
            if pass.hover_strength <= 0.01 {
                return [0.0; 3];
            }
            let d = sub3(p, pass.hover_world);
            let dist = dot3(d, d).sqrt().max(0.01);
            let falloff = hf_impulse_falloff_f32(dist, 3.8, focus) * pass.hover_strength;
            if falloff <= 1e-4 {
                return [0.0; 3];
            }
            let radial = mul3(d, (1.0 / dist) * 0.36);
            let wake = mul3(pass.hover_vel, 0.095);
            mul3(add3(radial, wake), falloff * scale)
        };
        if pass.scene_kind == 1 {
            let sway_t = hf_cantilever_sway_f32(0.35, fast_sin(t * 1.15), focus) * 0.055;
            let tp0 = [0.0, 0.48, 0.0];
            let tp1 = [-0.06, 1.40, 0.03];
            let tp2 = [0.07 + sway_t * 0.45, 2.38, -0.04];
            let tp3 = [sway_t, 3.55, 0.02];
            let g0_start = wood_segs.len();
            wood_segs.push(SegCap::new(tp0, tp1, 0.60, 0.44));
            wood_segs.push(SegCap::new(tp1, tp2, 0.44, 0.36));
            wood_segs.push(SegCap::new(tp2, tp3, 0.36, 0.29));
            for ri in 0..6 {
                let ang = (ri as f32) * std::f32::consts::FRAC_PI_3 + 0.18;
                let (sa, ca) = ang.sin_cos();
                let r0 = [ca * 0.24, 1.42, sa * 0.24];
                let r2 = [ca * 1.80, 0.42, sa * 1.80];
                wood_segs.push(SegCap::new(r0, r2, 0.25, 0.08));
            }
            wood_groups.push(SpatialGroup::from_slice_segs(&wood_segs, g0_start, wood_segs.len()));

            let golden_ang = 2.3999632_f32;
            let mut bough_fol_ranges = Vec::with_capacity(6);
            for bi in 0..5 {
                let bf = bi as f32;
                let az = bf * 1.2566 + 0.22;
                let elev = 0.56 + (bi % 2) as f32 * 0.14;
                let b_dir = norm3([az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos()]);
                let tang = [-az.sin(), 0.0, az.cos()];
                let sway_b = hf_cantilever_sway_f32(0.58, fast_sin(t * 1.35 + bf * 2.1), focus) * 0.095;
                let b_len = 2.15 + (bi % 3) as f32 * 0.18;
                let p0 = add3(tp3, [az.cos() * 0.08, -0.14 + (bi % 2) as f32 * 0.08, az.sin() * 0.08]);
                let pm = add3(p0, add3(mul3(b_dir, b_len * 0.52), add3(mul3(tang, sway_b * 0.45), [0.0, 0.16, 0.0])));
                let pe = add3(
                    add3(p0, add3(mul3(b_dir, b_len), add3(mul3(tang, sway_b), [0.0, 0.14, 0.0]))),
                    cursor_push(add3(p0, mul3(b_dir, b_len)), 0.42),
                );
                let bw_start = wood_segs.len();
                let bf_start = foliage.len();
                wood_segs.push(SegCap::new(p0, pm, 0.24, 0.17));
                wood_segs.push(SegCap::new(pm, pe, 0.17, 0.115));

                for si in 0..2 {
                    let s_sign = if si == 0 { -1.0_f32 } else { 1.0_f32 };
                    let s_az = az + s_sign * (0.48 + (si as f32) * 0.16);
                    let s_elev = elev + 0.22 - (si as f32) * 0.08;
                    let s_dir = norm3([s_az.cos() * s_elev.cos(), s_elev.sin(), s_az.sin() * s_elev.cos()]);
                    let s_tang = [-s_az.sin(), 0.0, s_az.cos()];
                    let s_start = if si == 0 { mix3(pm, pe, 0.35) } else { pe };
                    let s_len = 1.45 + ((bi + si) % 2) as f32 * 0.22;
                    let sway_s = hf_cantilever_sway_f32(0.80, fast_sin(t * 1.65 + bf * 1.9 + s_sign * 1.4), focus) * 0.12;
                    let mut se = add3(s_start, add3(mul3(s_dir, s_len), add3(mul3(s_tang, sway_s), [0.0, 0.14, 0.0])));
                    se = add3(se, cursor_push(se, 0.65));
                    wood_segs.push(SegCap::new(s_start, se, 0.095, 0.052));

                    let anchor = add3(se, cursor_push(se, 0.48));
                    for ti in 0..2 {
                        let ci = foliage.len() as f32;
                        let theta = ci * golden_ang + (ti as f32) * std::f32::consts::PI;
                        let flutter = hf_cantilever_sway_f32(0.94, fast_sin(t * 2.8 + ci * 0.72), focus) * 0.065;
                        let spread_r = 0.22 + (ti as f32) * 0.16;
                        let lift_y = 0.22 + (ti as f32) * 0.18;
                        let mut c_pos = add3(
                            anchor,
                            [
                                theta.cos() * spread_r + flutter,
                                lift_y,
                                theta.sin() * spread_r - flutter * 0.5,
                            ],
                        );
                        let horiz_r = (c_pos[0] * c_pos[0] + c_pos[2] * c_pos[2]).sqrt();
                        if c_pos[1] < 5.35 && horiz_r < 1.42 && horiz_r > 1e-4 {
                            let scale = 1.42 / horiz_r;
                            c_pos[0] *= scale;
                            c_pos[2] *= scale;
                        }
                        c_pos[1] = c_pos[1].max(3.65);
                        let rx = 0.62 + ((bi + si + ti) % 3) as f32 * 0.07;
                        let ry = 0.44 + ((si + ti) % 2) as f32 * 0.05;
                        let rz = 0.60 + ((bi * 2 + ti) % 3) as f32 * 0.07;
                        foliage.push(FoliageCluster::new(
                            c_pos,
                            [rx, ry, rz],
                            rx.max(ry).max(rz) + 0.26,
                            ((c_pos[1] - 3.5) / 3.6).clamp(0.0, 1.0),
                        ));
                    }
                }
                wood_groups.push(SpatialGroup::from_slice_segs(&wood_segs, bw_start, wood_segs.len()));
                bough_fol_ranges.push((bf_start, foliage.len()));
            }
            let sp_w_start = wood_segs.len();
            let sp_f_start = foliage.len();
            let sp_sway = hf_cantilever_sway_f32(0.90, fast_sin(t * 1.5), focus) * 0.08;
            let sp_top = add3([sp_sway, 5.75, 0.0], cursor_push([0.0, 5.75, 0.0], 0.60));
            wood_segs.push(SegCap::new(tp3, sp_top, 0.20, 0.07));
            for ci in 0..4 {
                let ang = (ci as f32) * std::f32::consts::FRAC_PI_2 + 0.4;
                let cd = norm3([ang.cos() * 0.65, 0.76, ang.sin() * 0.65]);
                let tip = add3(sp_top, mul3(cd, 0.95));
                wood_segs.push(SegCap::new(sp_top, tip, 0.060, 0.028));
                let c_pos = add3(tip, [0.0, 0.24, 0.0]);
                let rx = 0.68 + (ci % 3) as f32 * 0.06;
                let ry = 0.48 + ((ci + 1) % 2) as f32 * 0.04;
                let rz = 0.66 + ((ci * 2) % 3) as f32 * 0.06;
                foliage.push(FoliageCluster::new(
                    c_pos,
                    [rx, ry, rz],
                    rx.max(ry).max(rz) + 0.26,
                    ((c_pos[1] - 3.5) / 3.6).clamp(0.0, 1.0),
                ));
            }
            wood_groups.push(SpatialGroup::from_slice_segs(&wood_segs, sp_w_start, wood_segs.len()));
            bough_fol_ranges.push((sp_f_start, foliage.len()));

            for (fs, fe) in bough_fol_ranges {
                let mut mn = [1e6_f32; 3];
                let mut mx = [-1e6_f32; 3];
                for cl in &foliage[fs..fe] {
                    for k in 0..3 {
                        mn[k] = mn[k].min(cl.ctr[k] - cl.bound_r);
                        mx[k] = mx[k].max(cl.ctr[k] + cl.bound_r);
                    }
                }
                let ctr = mul3(add3(mn, mx), 0.5);
                let half = mul3(sub3(mx, mn), 0.5);
                foliage_groups.push(SpatialGroup {
                    ctr,
                    rad: dot3(half, half).sqrt() + 0.16,
                    start: fs,
                    end: fe,
                });
            }
        }

        // --- Scene 2 Precomp (Steaming Teapot: Seamless Bezier S-Spout) ---
        let simmer_s = 0.5 + 0.5 * fast_sin(t * 2.10);
        let simmer_pow = simmer_s * simmer_s;
        let lid_lift = 0.022 * simmer_pow;
        let lid_tx = 0.032 * fast_sin(t * 4.20) * simmer_pow;
        let lid_tz = 0.028 * fast_sin(t * 3.45 + 0.8) * simmer_pow;
        let lid_rot = hf_rot3_from_euler(0.0, lid_tx, lid_tz);
        let lid_inv_rot = hf_mat3_transpose(&lid_rot);
        let lid_pivot = [0.0, 2.61 + lid_lift, 0.0];

        let sp0 = [0.78_f32, 1.62, 0.0];
        let sp1 = [1.62, 1.54, 0.0];
        let sp2 = [1.76, 2.28, 0.0];
        let sp3 = [2.15, 2.67, 0.0];
        let mut spout_segs = [dummy; 8];
        let mut sp_prev = sp0;
        let mut r_prev = 0.255_f32;
        for i in 1..=8 {
            let u = (i as f32) / 8.0;
            let sp_cur = eval_cubic_bez(sp0, sp1, sp2, sp3, u);
            let r_cur = 0.255 * (1.0 - u) + 0.095 * u - 0.015 * fast_sin(u * PI);
            spout_segs[i - 1] = SegCap::new(sp_prev, sp_cur, r_prev, r_cur);
            sp_prev = sp_cur;
            r_prev = r_cur;
        }

        Self {
            scene_kind: pass.scene_kind,
            time: t,
            bound_center: pass.bound_center,
            bound_radius: pass.bound_radius,
            aabb_min,
            aabb_max,
            head_pivot: [0.0, 2.30, 0.0],
            head_inv_rot,
            gaze_x,
            blink,
            chest_expand,
            shoulder_r: SegCap::new([0.14, 2.10, 0.01], [0.46, 1.98, 0.02], 0.155, 0.148),
            shoulder_l: SegCap::new([-0.14, 2.10, 0.01], [-0.46, 1.98, 0.02], 0.155, 0.148),
            lapel_sym: SegCap::new([0.160, 2.14, 0.115], [0.038, 1.62, 0.255], 0.034, 0.024),
            collar_sym: SegCap::new([0.106, 2.09, 0.048], [0.040, 1.99, 0.142], 0.012, 0.009),
            cuff_r: SegCap::new([0.39, 1.50, 0.47], [0.36, 1.51, 0.54], 0.088, 0.078),
            cuff_l: SegCap::new([-0.40, 1.43, 0.43], [-0.37, 1.43, 0.50], 0.088, 0.078),
            neck_core: SegCap::new([0.0, 2.02, 0.00], [0.0, 2.42, 0.01], 0.132, 0.118),
            neck_scm_sym: SegCap::new([0.105, 2.34, -0.02], [0.020, 2.08, 0.105], 0.026, 0.020),
            jaw_sym: SegCap::new([0.136, 0.205, -0.01], [0.040, 0.095, 0.180], 0.070, 0.056),
            nose_bridge: SegCap::new([0.0, 0.392, 0.220], [0.0, 0.268, 0.278], 0.020, 0.022),
            up_lip_sym: SegCap::new([0.0, 0.190, 0.239], [0.060, 0.184, 0.220], 0.0090, 0.0052),
            sideburn_sym: SegCap::new([0.180, 0.48, -0.02], [0.184, 0.272, 0.052], 0.038, 0.014),
            r_arm,
            l_arm,
            r_hand,
            l_hand,
            wood_segs,
            wood_groups,
            wood_bound_c: [0.0, 3.05, 0.0],
            wood_bound_r: 4.15,
            foliage,
            foliage_groups,
            crown_c: [0.0, 4.95, 0.0],
            crown_r: 4.85,
            lid_pivot,
            lid_inv_rot: if pass.scene_kind == 2 { lid_inv_rot } else { eye3 },
            spout_segs,
            bore_cap: SegCap::new([1.98, 2.48, 0.0], [2.25, 2.82, 0.0], 0.052, 0.058),
            scoop_cap: SegCap::new([-1.58, 1.16, 1.18], [-0.88, 1.18, 1.48], 0.024, 0.042),
            tea_ripple: 0.004 * fast_sin(t * 2.8),
        }
    }

    // -----------------------------------------------------------------------
    // Scene 0: Male Upper Body + Anatomically Sculpted Head + Real Hands
    // -----------------------------------------------------------------------

    #[inline]
    fn map_hand(&self, p: [f32; 3], hr: &HandRig) -> (f32, u16) {
        let dc = sub3(p, hr.bound_c);
        let d2 = dot3(dc, dc);
        if d2 > 0.25 * 0.25 {
            return ((d2.sqrt() - 0.18).max(0.02), 7);
        }
        let rel = sub3(p, hr.wrist);
        let lx = dot3(rel, hr.right) * hr.side;
        let ly = dot3(rel, hr.up);
        let lz = dot3(rel, hr.fwd);
        let d_palm = sd_round_box([lx, ly, lz - 0.088], [0.056, 0.014, 0.054], 0.016);
        let d_thenar = sd_ellipsoid([lx + 0.032, ly + 0.005, lz - 0.068], [0.032, 0.022, 0.044]);
        let mut d = smin_hf(d_palm, d_thenar, 0.018);

        for s in &hr.thumb {
            d = smin_hf(d, sd_segcap(p, s), 0.008);
        }
        for fi in 0..4 {
            let fs = &hr.fingers[fi];
            let mut df = sd_segcap(p, &fs[0]);
            df = smin_hf(df, sd_segcap(p, &fs[1]), 0.005);
            df = smin_hf(df, sd_segcap(p, &fs[2]), 0.005);
            d = smin_hf(d, df, 0.007);
        }
        (d, 7)
    }

    #[inline(always)]
    fn male_neck_dist(&self, p: [f32; 3]) -> f32 {
        let sym_p = [p[0].abs(), p[1], p[2]];
        smin_hf(
            sd_segcap(p, &self.neck_core),
            sd_segcap(sym_p, &self.neck_scm_sym),
            0.040,
        )
    }

    #[inline(always)]
    fn eval_male_hair_raw(&self, hp: [f32; 3], h_sym: [f32; 3]) -> f32 {
        let part_w = 0.011 * fast_sin(hp[0] * 32.0 + 0.5)
            + 0.005 * fast_cos(hp[0] * 60.0)
            - 0.011 * smoothstep_f32(0.055, 0.0, (hp[0] - 0.055).abs());
        let mut d_hair = sd_ellipsoid([hp[0], hp[1] - 0.500, hp[2] + 0.038], [0.214, 0.178, 0.240]);
        d_hair = smin_hf(
            d_hair,
            sd_ellipsoid([hp[0] + 0.032, hp[1] - 0.562, hp[2] - 0.058], [0.170, 0.090, 0.168]),
            0.048,
        );
        d_hair = smin_hf(
            d_hair,
            sd_ellipsoid([hp[0] - 0.075, hp[1] - 0.532, hp[2] - 0.025], [0.128, 0.082, 0.150]),
            0.044,
        );
        d_hair = smin_hf(
            d_hair,
            sd_ellipsoid([hp[0], hp[1] - 0.34, hp[2] + 0.198], [0.172, 0.148, 0.084]),
            0.040,
        );
        d_hair = smin_hf(d_hair, sd_segcap(h_sym, &self.sideburn_sym), 0.026);
        let d_forehead_clear = sd_sphere([hp[0], hp[1] + part_w, hp[2]], [0.0, 0.332, 0.222], 0.194);
        smax_hf(d_forehead_clear, d_hair, 0.028)
    }

    #[inline]
    fn eval_male_suit_dist(&self, p: [f32; 3]) -> f32 {
        let d_waist = sd_ellipsoid([p[0], p[1] - 1.24, p[2] - 0.01], [0.395, 0.56, 0.255]);
        let d_chest = sd_ellipsoid(
            [p[0], p[1] - 1.80, p[2] - 0.02],
            [0.445 * self.chest_expand, 0.42, 0.268 * self.chest_expand],
        );
        let mut d_coat = smin_hf(d_waist, d_chest, 0.12);
        d_coat = smin_hf(d_coat, sd_segcap(p, &self.shoulder_r), 0.08);
        d_coat = smin_hf(d_coat, sd_segcap(p, &self.shoulder_l), 0.08);
        let d_ra = smin_hf(sd_segcap(p, &self.r_arm[0]), sd_segcap(p, &self.r_arm[1]), 0.045);
        let d_la = smin_hf(sd_segcap(p, &self.l_arm[0]), sd_segcap(p, &self.l_arm[1]), 0.045);
        d_coat = smin_hf(d_coat, d_ra.min(d_la), 0.050);
        d_coat = smax_hf(p[1] - 0.88, d_coat, 0.014);
        let v_half = (0.036 + (p[1] - 1.64).max(0.0) * 0.24).min(0.155);
        let d_vcut = sd_round_box([p[0], p[1] - 1.98, p[2] - 0.25], [v_half, 0.32, 0.135], 0.024);
        let d_coat_cut = smax_hf(d_vcut, d_coat, 0.016);
        let sym_p = [p[0].abs(), p[1], p[2]];
        let d_lapel = sd_segcap(sym_p, &self.lapel_sym);
        let d_shirt_body = sd_ellipsoid([p[0], p[1] - 1.88, p[2] - 0.05], [0.156, 0.28, 0.122]);
        let d_collar_ring = sd_torus_xz([p[0], p[1] - 2.08, p[2]], 0.120, 0.015);
        let d_collar_pts = sd_segcap(sym_p, &self.collar_sym);
        let d_cuff_r = sd_segcap(p, &self.cuff_r);
        let d_cuff_l = sd_segcap(p, &self.cuff_l);
        let d_shirt = d_shirt_body.min(d_collar_ring).min(d_collar_pts).min(d_cuff_r).min(d_cuff_l);
        d_coat_cut.min(d_lapel).min(d_shirt)
    }

    #[inline]
    fn eval_male_head_only(&self, p: [f32; 3]) -> f32 {
        let hd = sub3(p, self.head_pivot);
        let hp = hf_mat3_mul_vec(&self.head_inv_rot, hd);
        let h_sym = [hp[0].abs(), hp[1], hp[2]];
        let d_cran = sd_ellipsoid([hp[0], hp[1] - 0.39, hp[2] + 0.03], [0.212, 0.265, 0.246]);
        let d_face = sd_ellipsoid([hp[0], hp[1] - 0.28, hp[2] - 0.048], [0.184, 0.242, 0.200]);
        let d_jaw = sd_segcap(h_sym, &self.jaw_sym);
        let d_chin = sd_ellipsoid([hp[0], hp[1] - 0.098, hp[2] - 0.198], [0.062, 0.046, 0.050]);
        let d_cheekbone = sd_ellipsoid([h_sym[0] - 0.104, h_sym[1] - 0.275, h_sym[2] - 0.155], [0.056, 0.042, 0.052]);
        let d_brow = sd_ellipsoid([hp[0], hp[1] - 0.415, hp[2] - 0.214], [0.128, 0.025, 0.040]);
        let mut d_head = smin_hf(d_cran, d_face, 0.072);
        d_head = smin_hf(d_head, d_jaw, 0.065);
        d_head = smin_hf(d_head, d_chin, 0.042);
        d_head = smin_hf(d_head, d_cheekbone, 0.055);
        d_head = smin_hf(d_head, d_brow, 0.028);
        let d_socket_cut = sd_ellipsoid([h_sym[0] - 0.072, h_sym[1] - 0.362, h_sym[2] - 0.246], [0.035, 0.022, 0.026]);
        d_head = smax_hf(d_socket_cut, d_head, 0.018);
        let d_ear_outer = sd_ellipsoid([h_sym[0] - 0.205, h_sym[1] - 0.30, h_sym[2] + 0.014], [0.021, 0.060, 0.036]);
        let d_ear_bowl = sd_ellipsoid([h_sym[0] - 0.223, h_sym[1] - 0.305, h_sym[2] + 0.010], [0.014, 0.031, 0.019]);
        d_head = smin_hf(d_head, smax_hf(d_ear_bowl, d_ear_outer, 0.008), 0.018);
        let d_nbridge = sd_segcap(hp, &self.nose_bridge);
        let d_ntip = sd_sphere(hp, [0.0, 0.262, 0.282], 0.024);
        let d_ala = sd_ellipsoid([h_sym[0] - 0.020, h_sym[1] - 0.258, h_sym[2] - 0.260], [0.017, 0.015, 0.018]);
        let mut d_nose = smin_hf(d_nbridge, d_ntip, 0.016);
        d_nose = smin_hf(d_nose, d_ala, 0.012);
        d_head = smin_hf(d_head, d_nose, 0.020);
        let d_nostril_cut = sd_ellipsoid([h_sym[0] - 0.014, h_sym[1] - 0.242, h_sym[2] - 0.268], [0.0075, 0.0075, 0.011]);
        d_head = smax_hf(d_nostril_cut, d_head, 0.004);
        let d_eye = sd_sphere([h_sym[0], h_sym[1], h_sym[2]], [0.072, 0.362, 0.214], 0.026);
        let open_gap = 0.0085 * (1.0 - self.blink * 0.92);
        let d_up_lid = sd_ellipsoid([h_sym[0] - 0.072, h_sym[1] - (0.362 + open_gap + 0.015), h_sym[2] - 0.224], [0.036, 0.017 + self.blink * 0.012, 0.028]);
        let d_lo_lid = sd_ellipsoid([h_sym[0] - 0.072, h_sym[1] - (0.362 - 0.020), h_sym[2] - 0.222], [0.034, 0.012, 0.025]);
        d_head = smin_hf(d_head, d_up_lid.min(d_lo_lid), 0.008);
        let d_up_lip = sd_segcap(h_sym, &self.up_lip_sym);
        let d_lo_lip = sd_ellipsoid([hp[0], hp[1] - 0.173, hp[2] - 0.236], [0.054, 0.0095, 0.013]);
        let d_cleft = sd_ellipsoid([hp[0], hp[1] - 0.182, hp[2] - 0.246], [0.058, 0.0020, 0.012]);
        d_head = smax_hf(d_cleft, d_head, 0.004);
        let d_lips = smax_hf(d_cleft, smin_hf(d_up_lip, d_lo_lip, 0.006), 0.003);
        let d_hair = self.eval_male_hair_raw(hp, h_sym);
        if p[1] < 2.46 {
            d_head = smin_hf(d_head, self.male_neck_dist(p), 0.036);
        }
        d_head.min(d_lips).min(d_eye).min(d_hair)
    }

    fn map_male(&self, p: [f32; 3], detail: bool) -> HfImplicitHit {
        let mut best_d = 1e6_f32;
        let mut best_mat = 3u16;
        let mut local_p = p;
        let mut aux = 0.0_f32;
        let mut neck_d = 1e6_f32;

        // 1. Broad-Waist Tailored Blazer Seated Flat on Plinth, Wrapped Collar & Sleeves (Pedestal solved analytically!)
        let td = [p[0], p[1] - 1.62, p[2]];
        let torso_dist = dot3(td, td).sqrt();
        if torso_dist - 1.05 < best_d && torso_dist < 1.15 {
            let d_waist = sd_ellipsoid([p[0], p[1] - 1.24, p[2] - 0.01], [0.395, 0.56, 0.255]);
            let d_chest = sd_ellipsoid(
                [p[0], p[1] - 1.80, p[2] - 0.02],
                [0.445 * self.chest_expand, 0.42, 0.268 * self.chest_expand],
            );
            let mut d_coat = smin_hf(d_waist, d_chest, 0.12);
            d_coat = smin_hf(d_coat, sd_segcap(p, &self.shoulder_r), 0.08);
            d_coat = smin_hf(d_coat, sd_segcap(p, &self.shoulder_l), 0.08);
            let d_ra = smin_hf(sd_segcap(p, &self.r_arm[0]), sd_segcap(p, &self.r_arm[1]), 0.045);
            let d_la = smin_hf(sd_segcap(p, &self.l_arm[0]), sd_segcap(p, &self.l_arm[1]), 0.045);
            d_coat = smin_hf(d_coat, d_ra.min(d_la), 0.050);

            d_coat = smax_hf(p[1] - 0.88, d_coat, 0.014);

            let v_half = (0.036 + (p[1] - 1.64).max(0.0) * 0.24).min(0.155);
            let d_vcut = sd_round_box([p[0], p[1] - 1.98, p[2] - 0.25], [v_half, 0.32, 0.135], 0.024);
            let d_coat_cut = smax_hf(d_vcut, d_coat, 0.016);

            if d_coat_cut < best_d {
                best_d = d_coat_cut;
                best_mat = 3;
            }

            let sym_p = [p[0].abs(), p[1], p[2]];
            let d_lapel = sd_segcap(sym_p, &self.lapel_sym);
            if d_lapel < best_d {
                best_d = d_lapel;
                best_mat = 4;
            }

            let d_shirt_body = sd_ellipsoid([p[0], p[1] - 1.88, p[2] - 0.05], [0.156, 0.28, 0.122]);
            let d_collar_ring = sd_torus_xz([p[0], p[1] - 2.08, p[2]], 0.120, 0.015);
            let d_collar_pts = sd_segcap(sym_p, &self.collar_sym);
            let d_cuff_r = sd_segcap(p, &self.cuff_r);
            let d_cuff_l = sd_segcap(p, &self.cuff_l);
            let d_shirt = d_shirt_body.min(d_collar_ring).min(d_collar_pts).min(d_cuff_r).min(d_cuff_l);
            if d_shirt < best_d {
                best_d = d_shirt;
                best_mat = 5;
            }

            let d_btn = sd_ellipsoid([p[0], p[1] - 1.38, p[2] - 0.255], [0.025, 0.025, 0.012])
                .min(sd_ellipsoid([p[0], p[1] - 1.16, p[2] - 0.250], [0.025, 0.025, 0.012]));
            if d_btn < best_d {
                best_d = d_btn;
                best_mat = 6;
            }

            neck_d = self.male_neck_dist(p);
            if neck_d < best_d {
                best_d = neck_d;
                best_mat = 7;
                local_p = sub3(p, self.head_pivot);
            }
        } else {
            best_d = best_d.min((torso_dist - 1.05).max(0.02));
        }

        // 3. Real Articulated 5-Fingered Hands
        let (drh, mrh) = self.map_hand(p, &self.r_hand);
        if drh < best_d {
            best_d = drh;
            best_mat = mrh;
        }
        let (dlh, mlh) = self.map_hand(p, &self.l_hand);
        if dlh < best_d {
            best_d = dlh;
            best_mat = mlh;
        }

        // 4. Anatomically Realistic Male Head (smooth chin-neck blend, arched brows, feathered hairline)
        let hd = sub3(p, self.head_pivot);
        let hd_dist = dot3(hd, hd).sqrt();
        if hd_dist - 0.68 < best_d && hd_dist < 0.78 {
            let hp = hf_mat3_mul_vec(&self.head_inv_rot, hd);
            let h_sym = [hp[0].abs(), hp[1], hp[2]];

            let d_cran = sd_ellipsoid([hp[0], hp[1] - 0.39, hp[2] + 0.03], [0.212, 0.265, 0.246]);
            let d_face = sd_ellipsoid([hp[0], hp[1] - 0.28, hp[2] - 0.048], [0.184, 0.242, 0.200]);
            let d_jaw = sd_segcap(h_sym, &self.jaw_sym);
            let d_chin = sd_ellipsoid([hp[0], hp[1] - 0.098, hp[2] - 0.198], [0.062, 0.046, 0.050]);
            let d_cheekbone = sd_ellipsoid([h_sym[0] - 0.104, h_sym[1] - 0.275, h_sym[2] - 0.155], [0.056, 0.042, 0.052]);
            let d_brow = sd_ellipsoid([hp[0], hp[1] - 0.415, hp[2] - 0.214], [0.128, 0.025, 0.040]);

            let mut d_head = smin_hf(d_cran, d_face, 0.072);
            d_head = smin_hf(d_head, d_jaw, 0.065);
            d_head = smin_hf(d_head, d_chin, 0.042);
            d_head = smin_hf(d_head, d_cheekbone, 0.055);
            d_head = smin_hf(d_head, d_brow, 0.028);

            let d_socket_cut = sd_ellipsoid([h_sym[0] - 0.072, h_sym[1] - 0.362, h_sym[2] - 0.246], [0.035, 0.022, 0.026]);
            d_head = smax_hf(d_socket_cut, d_head, 0.018);

            let d_ear_outer = sd_ellipsoid([h_sym[0] - 0.205, h_sym[1] - 0.30, h_sym[2] + 0.014], [0.021, 0.060, 0.036]);
            let d_ear_bowl = sd_ellipsoid([h_sym[0] - 0.223, h_sym[1] - 0.305, h_sym[2] + 0.010], [0.014, 0.031, 0.019]);
            let d_ear = smax_hf(d_ear_bowl, d_ear_outer, 0.008);
            d_head = smin_hf(d_head, d_ear, 0.018);

            let d_nbridge = sd_segcap(hp, &self.nose_bridge);
            let d_ntip = sd_sphere(hp, [0.0, 0.262, 0.282], 0.024);
            let d_ala = sd_ellipsoid([h_sym[0] - 0.020, h_sym[1] - 0.258, h_sym[2] - 0.260], [0.017, 0.015, 0.018]);
            let mut d_nose = smin_hf(d_nbridge, d_ntip, 0.016);
            d_nose = smin_hf(d_nose, d_ala, 0.012);
            let d_nostril_cut = sd_ellipsoid([h_sym[0] - 0.014, h_sym[1] - 0.242, h_sym[2] - 0.268], [0.0075, 0.0075, 0.011]);
            d_head = smin_hf(d_head, d_nose, 0.020);
            d_head = smax_hf(d_nostril_cut, d_head, 0.004);

            let d_eye = sd_sphere([h_sym[0], h_sym[1], h_sym[2]], [0.072, 0.362, 0.214], 0.026);
            let open_gap = 0.0085 * (1.0 - self.blink * 0.92);
            let d_up_lid = sd_ellipsoid(
                [h_sym[0] - 0.072, h_sym[1] - (0.362 + open_gap + 0.015), h_sym[2] - 0.224],
                [0.036, 0.017 + self.blink * 0.012, 0.028],
            );
            let d_lo_lid = sd_ellipsoid(
                [h_sym[0] - 0.072, h_sym[1] - (0.362 - 0.020), h_sym[2] - 0.222],
                [0.034, 0.012, 0.025],
            );
            d_head = smin_hf(d_head, d_up_lid.min(d_lo_lid), 0.008);

            let d_up_lip = sd_segcap(h_sym, &self.up_lip_sym);
            let d_lo_lip = sd_ellipsoid([hp[0], hp[1] - 0.173, hp[2] - 0.236], [0.054, 0.0095, 0.013]);
            let d_cleft = sd_ellipsoid([hp[0], hp[1] - 0.182, hp[2] - 0.246], [0.058, 0.0020, 0.012]);
            d_head = smax_hf(d_cleft, d_head, 0.004);
            let d_lips = smax_hf(d_cleft, smin_hf(d_up_lip, d_lo_lip, 0.006), 0.003);

            // Smooth chin-to-neck fillet in skin domain (eliminates hard dark crease under chin)
            let d_neck_eff = if neck_d < 1e5 { neck_d } else { self.male_neck_dist(p) };
            d_head = smin_hf(d_head, d_neck_eff, 0.036);

            let mut d_hair = self.eval_male_hair_raw(hp, h_sym);
            if detail && d_hair < 0.034 {
                let wave = fast_sin(hp[0] * 38.0 + hp[2] * 14.0) * 0.0038;
                let st_disp = fast_sin(hp[0] * 115.0 + fast_cos(hp[2] * 36.0) * 1.4) * 0.0030 + wave;
                d_hair += st_disp * smoothstep_f32(0.35, 0.62, hp[1]);
            }

            if d_head < best_d || (neck_d < 1e5 && (neck_d - best_d).abs() < 1e-4) {
                best_d = d_head;
                best_mat = 7;
                local_p = hp;
                aux = 0.0;
            }
            if d_lips < best_d {
                best_d = d_lips;
                best_mat = 8;
                local_p = hp;
            }
            if d_eye < best_d {
                best_d = d_eye;
                let ex = h_sym[0] - (0.072 + self.gaze_x * h_sym[0].signum());
                let ey = hp[1] - 0.362;
                let er = (ex * ex + ey * ey).sqrt();
                best_mat = if er < 0.0145 { 10 } else { 9 };
                local_p = [hp[0] - (0.072 * hp[0].signum() + self.gaze_x), hp[1] - 0.362, hp[2] - 0.214];
                aux = er;
            }
            if d_hair < best_d {
                best_d = d_hair;
                best_mat = 11;
                local_p = hp;
            }
        } else {
            best_d = best_d.min((hd_dist - 0.68).max(0.02));
        }

        HfImplicitHit {
            dist: best_d,
            mat_tag: best_mat,
            local_p,
            aux,
        }
    }

    // -----------------------------------------------------------------------
    // Scene 1: Ancient English Oak Tree (Spatial Hierarchy + Lipschitz Foliage)
    // -----------------------------------------------------------------------

    fn map_tree(&self, p: [f32; 3], detail: bool) -> HfImplicitHit {
        let mut best_d = 1e6_f32;
        let mut best_mat = 20u16;
        let local_p = p;
        let mut aux = 0.0_f32;

        // 1. Hierarchical Oak Trunk & Bough Groups (true sqrt-free inner loop culling)
        let dw = sub3(p, self.wood_bound_c);
        let dw2 = dot3(dw, dw);
        let wb_lim = self.wood_bound_r + best_d.min(16.0);
        if dw2 < wb_lim * wb_lim {
            let mut d_wood = 1e6_f32;
            let mut wood_skip = 1e6_f32;
            for grp in &self.wood_groups {
                let gv = sub3(p, grp.ctr);
                let gd2 = dot3(gv, gv);
                let g_thr = grp.rad + d_wood.min(best_d).min(12.0).max(0.0);
                if gd2 < g_thr * g_thr {
                    let s_lim_pad = d_wood.min(0.45).max(0.05);
                    let mut min_miss_d2 = 1e12_f32;
                    let mut min_miss_r = 0.0_f32;
                    for seg in &self.wood_segs[grp.start..grp.end] {
                        let sd_v = sub3(p, seg.mid);
                        let sd2 = dot3(sd_v, sd_v);
                        let s_thr = seg.bound_r + s_lim_pad;
                        if sd2 < s_thr * s_thr {
                            let ds = sd_segcap(p, seg);
                            d_wood = smin_hf(d_wood, ds, 0.085);
                        } else if sd2 < min_miss_d2 {
                            min_miss_d2 = sd2;
                            min_miss_r = seg.bound_r;
                        }
                    }
                    if min_miss_d2 < 1e11 {
                        wood_skip = wood_skip.min((min_miss_d2.sqrt() - min_miss_r).max(0.02));
                    }
                } else {
                    wood_skip = wood_skip.min((gd2.sqrt() - grp.rad).max(0.02));
                }
            }
            d_wood = d_wood.min(wood_skip);
            if detail && d_wood < 0.10 {
                let az = p[2].atan2(p[0]);
                let f_coarse = noise3([az * 3.8 + p[0] * 1.8, p[1] * 1.6, p[2] * 2.2]);
                let f_fine = noise3([p[0] * 14.0, p[1] * 3.2, p[2] * 14.0]);
                let furrow = ((f_coarse - 0.5) * 0.042 + (f_fine - 0.5) * 0.015)
                    * smoothstep_f32(5.4, 1.2, p[1]).max(0.25);
                d_wood -= furrow;
            }
            if d_wood < best_d {
                best_d = d_wood;
                best_mat = 20;
            }
        } else {
            best_d = best_d.min((dw2.sqrt() - self.wood_bound_r + 0.04).max(0.03));
        }

        // 3. Serrated 24-Cluster Oak Canopy (single-sqrt skip fallback + zero crescent slices)
        let dc = sub3(p, self.crown_c);
        let dc2 = dot3(dc, dc);
        let cr_lim = self.crown_r + best_d.min(16.0);
        if dc2 < cr_lim * cr_lim {
            let mut d_fol = 1e6_f32;
            let mut fol_skip = 1e6_f32;
            let mut tier_best = 0.5_f32;
            for grp in &self.foliage_groups {
                let gv = sub3(p, grp.ctr);
                let gd2 = dot3(gv, gv);
                let g_thr = grp.rad + d_fol.min(best_d).min(12.0).max(0.0) + 0.18;
                if gd2 < g_thr * g_thr {
                    let c_pad = d_fol.min(0.85).max(0.0) + 0.26;
                    let mut min_cl_d2 = 1e12_f32;
                    let mut min_cl_r = 0.0_f32;
                    for cl in &self.foliage[grp.start..grp.end] {
                        let dv = sub3(p, cl.ctr);
                        let cl2 = dot3(dv, dv);
                        let c_thr = cl.bound_r + c_pad;
                        if cl2 < c_thr * c_thr {
                            let dl = sd_ellipsoid_pre(dv, cl.inv_r, cl.inv_r2, cl.min_r);
                            if dl < d_fol {
                                tier_best = cl.sun_tier;
                            }
                            d_fol = smin_hf(d_fol, dl, 0.14);
                        } else if cl2 < min_cl_d2 {
                            min_cl_d2 = cl2;
                            min_cl_r = cl.bound_r;
                        }
                    }
                    if min_cl_d2 < 1e11 {
                        fol_skip = fol_skip.min((min_cl_d2.sqrt() - min_cl_r - 0.05).max(0.025));
                    }
                } else {
                    fol_skip = fol_skip.min((gd2.sqrt() - grp.rad - 0.05).max(0.025));
                }
            }
            if d_fol < 0.34 {
                let b1 = fast_sin(p[0] * 6.2 + fast_cos(p[2] * 5.8)) * fast_cos(p[2] * 6.0 + fast_sin(p[0] * 5.2) + p[1] * 3.8);
                let b2 = fast_sin(p[0] * 14.5 - p[1] * 12.0 + p[2] * 13.8);
                let pockets = (b1 * 0.095 + b2 * 0.048 + 0.058).max(0.0);
                d_fol = (d_fol + pockets) * 0.72;
            }
            d_fol = d_fol.min(fol_skip);
            if d_fol < best_d {
                best_d = d_fol;
                best_mat = 21;
                aux = tier_best;
            }
        } else {
            best_d = best_d.min((dc2.sqrt() - self.crown_r + 0.04).max(0.03));
        }

        HfImplicitHit {
            dist: best_d,
            mat_tag: best_mat,
            local_p,
            aux,
        }
    }

    // -----------------------------------------------------------------------
    // Scene 2: Masterwork Song-Dynasty Celadon Teapot + Hollow Teacup
    // -----------------------------------------------------------------------

    #[inline]
    fn teapot_profile_r(y_loc: f32) -> f32 {
        // Fast rational Song-Dynasty / Utah bell silhouette (zero slow exp() calls!)
        let u = (y_loc * (1.0 / 1.38)).clamp(0.0, 1.0);
        let d_b = (u - 0.40) * (1.0 / 0.42);
        let bell = 1.0 / (1.0 + d_b * d_b * (1.0 + 0.45 * d_b * d_b));
        let foot = 0.72 * (1.0 - smoothstep_f32(0.0, 0.14, u));
        let belly = 1.15 * bell * smoothstep_f32(0.0, 0.18, u);
        let neck = 0.76 * smoothstep_f32(0.62, 1.0, u) + 0.04 * smoothstep_f32(0.90, 1.0, u);
        (foot + belly + neck * (1.0 - 0.58 * bell)).clamp(0.55, 1.18)
    }

    #[inline(always)]
    fn eval_bal_only(p: [f32; 3]) -> f32 {
        let d_rail_t = sd_round_box([p[0], p[1] - 1.70, p[2] + 2.45], [2.52, 0.046, 0.052], 0.015);
        let d_rail_b = sd_round_box([p[0], p[1] - 1.24, p[2] + 2.45], [2.52, 0.042, 0.048], 0.015);
        let gx = (p[0] / 1.25).round().clamp(-2.0, 2.0) * 1.25;
        let d_posts = sd_round_box([p[0] - gx, p[1] - 1.42, p[2] + 2.45], [0.056, 0.34, 0.056], 0.016);
        d_rail_t.min(d_rail_b).min(d_posts)
    }

    fn map_teapot(&self, p: [f32; 3], _detail: bool) -> HfImplicitHit {
        let mut best_d = 1e6_f32;
        let mut best_mat = 30u16;
        let mut local_p = p;
        let aux = 0.0_f32;

        // 1. Song-Dynasty Celadon Teapot (Fast Rational Lathe + C-inf Elliptical Loop Handle + Seamless S-Spout; Balustrade marched separately!)
        let pot_d = sub3(p, [-0.02, 2.06, 0.0]);
        let pot_dist = dot3(pot_d, pot_d).sqrt() - 2.38;
        if pot_dist < best_d {
            let y_loc = p[1] - 1.224;
            let y_c = (y_loc * (1.38 / 1.404)).clamp(0.0, 1.38);
            let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt();
            let prof_r = Self::teapot_profile_r(y_c);
            let d_radial = r_xz - prof_r;
            let d_vert = (y_loc - 0.702).abs() - 0.702;
            let mut d_body = d_radial.max(d_vert) * 0.72;
            if p[1] > 2.20 {
                let d_mouth_cut = sd_capped_cylinder([p[0], p[1] - 2.66, p[2]], 0.14, 0.66, 0.02);
                d_body = smax_hf(d_mouth_cut, d_body, 0.010);
            }

            let sp_c = sub3(p, [1.46, 2.12, 0.0]);
            let sp_dist = dot3(sp_c, sp_c).sqrt() - 0.98;
            let mut hit_bore = false;
            if sp_dist < d_body.min(best_d) {
                let mut d_spout = 1e6_f32;
                for s in &self.spout_segs {
                    d_spout = d_spout.min(sd_segcap(p, s));
                }
                let tip_d = sub3(p, [2.15, 2.67, 0.0]);
                if dot3(tip_d, tip_d) < 0.28 * 0.28 {
                    let lip_plane = 2.69 - p[1];
                    d_spout = smax_hf(lip_plane, d_spout, 0.005);
                    let bore_d = sd_segcap(p, &self.bore_cap);
                    let carved = smax_hf(bore_d, d_spout, 0.004);
                    if (carved - d_spout).abs() > 1e-4 && bore_d.abs() < 0.026 {
                        hit_bore = true;
                    }
                    d_spout = carved;
                }
                d_body = smin_hf(d_body, d_spout, 0.048);
            }

            let h_c = sub3(p, [-1.18, 1.98, 0.0]);
            let h_dist = dot3(h_c, h_c).sqrt() - 1.18;
            if h_dist < d_body.min(best_d) {
                // C-infinity smooth elliptical loop handle extending deep into body shoulder & belly
                let d_handle = sd_elliptical_loop_xy([p[0] + 1.02, p[1] - 1.97, p[2]], 0.72, 0.50, 0.092, 0.62);
                d_body = smin_hf(d_body, d_handle, 0.072);
            }

            let ld = sub3(p, self.lid_pivot);
            let ld_dist = dot3(ld, ld).sqrt() - 0.90;
            if ld_dist < best_d.min(d_body + 0.5) {
                let lp = hf_mat3_mul_vec(&self.lid_inv_rot, ld);
                let d_lid_brim = sd_capped_cylinder([lp[0], lp[1] - 0.032, lp[2]], 0.040, 0.78, 0.020);
                let d_lid_flange = sd_capped_cylinder([lp[0], lp[1] + 0.045, lp[2]], 0.055, 0.62, 0.014);
                let d_lid_dome = sd_ellipsoid([lp[0], lp[1] - 0.055, lp[2]], [0.64, 0.165, 0.64]);
                let d_lid_porc = smin_hf(d_lid_brim.min(d_lid_flange), d_lid_dome, 0.022);
                let d_pot_porc = d_body.min(d_lid_porc);
                if d_pot_porc < best_d {
                    best_d = d_pot_porc;
                    best_mat = if hit_bore {
                        37
                    } else if p[1] < 1.298 {
                        31
                    } else {
                        30
                    };
                    local_p = p;
                }
                let d_collar = sd_torus_xz([p[0], p[1] - 2.565, p[2]], 0.77, 0.032);
                let d_finial = smin_hf(
                    sd_capped_cylinder([lp[0], lp[1] - 0.23, lp[2]], 0.052, 0.068, 0.015),
                    sd_ellipsoid([lp[0], lp[1] - 0.31, lp[2]], [0.132, 0.092, 0.132]),
                    0.018,
                );
                let d_brass = d_collar.min(d_finial);
                if d_brass < best_d {
                    best_d = d_brass;
                    best_mat = 32;
                }
            } else if d_body < best_d {
                best_d = d_body;
                best_mat = if hit_bore {
                    37
                } else if p[1] < 1.298 {
                    31
                } else {
                    30
                };
                local_p = p;
            }
        } else {
            best_d = best_d.min(pot_dist.max(0.03));
        }

        // 3. Indigo Porcelain Tea Caddy & Brass Tea Scoop
        let cd = sub3(p, [-2.12, 1.66, -1.12]);
        let cd_dist = dot3(cd, cd).sqrt() - 0.72;
        if cd_dist < best_d {
            let d_jar = sd_ellipsoid(cd, [0.44, 0.54, 0.44]);
            if d_jar < best_d {
                best_d = d_jar;
                best_mat = 36;
            }
            let d_jcap = sd_capped_cylinder([p[0] + 2.12, p[1] - 2.16, p[2] + 1.12], 0.065, 0.27, 0.025);
            if d_jcap < best_d {
                best_d = d_jcap;
                best_mat = 32;
            }
        } else {
            best_d = best_d.min(cd_dist.max(0.03));
        }
        let sc_d = sub3(p, [-1.23, 1.17, 1.33]);
        let sc_dist = dot3(sc_d, sc_d).sqrt() - 0.55;
        if sc_dist < best_d {
            let d_scoop = sd_segcap(p, &self.scoop_cap);
            if d_scoop < best_d {
                best_d = d_scoop;
                best_mat = 32;
            }
        }

        // 4. Hollow Lathe-Sculpted Porcelain Teacup, Curved Saucer & Amber Oolong Tea
        let cup_p = [p[0] - 1.79, p[1], p[2] - 1.12];
        let cup_dist = (cup_p[0] * cup_p[0] + (p[1] - 1.36) * (p[1] - 1.36) + cup_p[2] * cup_p[2]).sqrt() - 0.84;
        if cup_dist < best_d {
            let d_saucer_outer = sd_ellipsoid([cup_p[0], cup_p[1] - 1.19, cup_p[2]], [0.62, 0.082, 0.62]);
            let d_saucer_well = sd_ellipsoid([cup_p[0], cup_p[1] - 1.255, cup_p[2]], [0.52, 0.068, 0.52]);
            let d_saucer = smax_hf(d_saucer_well, d_saucer_outer, 0.015);

            let d_cup_outer = sd_ellipsoid([cup_p[0], cup_p[1] - 1.38, cup_p[2]], [0.41, 0.22, 0.41]);
            let d_cup_topcut = cup_p[1] - 1.475;
            let d_cup_solid = smax_hf(-d_cup_topcut, d_cup_outer, 0.010);
            let d_cup_hole = sd_sphere([cup_p[0], cup_p[1] - 1.44, cup_p[2]], [0.0, 0.0, 0.0], 0.36);
            let mut d_cup = smax_hf(d_cup_hole, d_cup_solid, 0.008);

            // Smooth 1-formula elliptical teacup ear handle
            let d_ch = sd_elliptical_loop_xy([-(cup_p[0] - 0.36), cup_p[1] - 1.34, cup_p[2]], 0.27, 0.11, 0.032, 0.02);
            d_cup = smin_hf(d_cup, d_ch, 0.016);
            let d_cup_porc = d_saucer.min(d_cup);
            if d_cup_porc < best_d {
                best_d = d_cup_porc;
                best_mat = 30;
                local_p = p;
            }
            let d_tea = sd_capped_cylinder([cup_p[0], cup_p[1] - (1.425 + self.tea_ripple), cup_p[2]], 0.022, 0.345, 0.012);
            if d_tea < best_d {
                best_d = d_tea;
                best_mat = 33;
                local_p = cup_p;
            }
        } else {
            best_d = best_d.min(cup_dist.max(0.03));
        }

        HfImplicitHit {
            dist: best_d,
            mat_tag: best_mat,
            local_p,
            aux,
        }
    }

    #[inline]
    pub fn map(&self, p: [f32; 3], detail: bool) -> HfImplicitHit {
        match self.scene_kind {
            0 => self.map_male(p, detail),
            1 => self.map_tree(p, detail),
            _ => self.map_teapot(p, detail),
        }
    }

    #[inline]
    fn intersect_ground_base(&self, ro: [f32; 3], rd: [f32; 3], t_lo: f32, t_hi: f32) -> Option<(f32, u16)> {
        match self.scene_kind {
            0 => {
                let mut best_t = t_hi;
                let mut best_mat = 0u16;
                if let Some((t0, _)) = ray_cyl_hit(ro, rd, [0.0, 0.30, 0.0], 0.30, 1.48, t_lo, best_t) {
                    best_t = t0;
                    best_mat = 1;
                }
                if let Some((t1, _)) = ray_cyl_hit(ro, rd, [0.0, 0.65, 0.0], 0.11, 1.16, t_lo, best_t) {
                    best_t = t1;
                    best_mat = 2;
                }
                if let Some((t2, _)) = ray_cyl_hit(ro, rd, [0.0, 0.80, 0.0], 0.08, 0.94, t_lo, best_t) {
                    best_t = t2;
                    best_mat = 1;
                }
                if best_mat > 0 { Some((best_t, best_mat)) } else { None }
            }
            1 => {
                let (tk, _) = ray_ellipsoid_hit(ro, rd, [0.0, -0.38, 0.0], [5.40, 1.15, 5.30], t_lo, t_hi)?;
                Some((tk, 22))
            }
            _ => {
                let mut best_t = t_hi;
                let mut best_mat = 0u16;
                if let Some((tt, _)) = ray_cyl_hit(ro, rd, [0.30, 0.74, 0.25], 0.39, 3.85, t_lo, best_t) {
                    best_t = tt;
                    best_mat = 34;
                }
                if let Some((tr, _)) = ray_cyl_hit(ro, rd, [0.0, 1.172, 0.0], 0.068, 1.48, t_lo, best_t) {
                    best_t = tr;
                    best_mat = 35;
                }
                if best_mat > 0 { Some((best_t, best_mat)) } else { None }
            }
        }
    }

    #[inline]
    fn hero_aabb_range(&self, ro: [f32; 3], rd: [f32; 3], t_lo: f32, t_hi: f32) -> Option<(f32, f32)> {
        let inv_rd = inv_ray_dir(rd);
        match self.scene_kind {
            0 => {
                let h_head = intersect_aabb_inv(ro, inv_rd, [-0.34, 2.02, -0.34], [0.34, 3.06, 0.36], t_lo, t_hi);
                let h_body = intersect_aabb_inv(ro, inv_rd, [-0.82, 0.84, -0.40], [0.82, 2.22, 0.78], t_lo, t_hi);
                match (h_head, h_body) {
                    (Some((a0, a1)), Some((b0, b1))) => Some((a0.min(b0), a1.max(b1))),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            }
            1 => {
                let h_trunk = intersect_aabb_inv(ro, inv_rd, [-1.90, 0.35, -1.90], [1.90, 3.85, 1.90], t_lo, t_hi);
                let h_crown = intersect_aabb_inv(ro, inv_rd, [-4.15, 3.65, -4.15], [4.15, 7.75, 4.15], t_lo, t_hi);
                match (h_trunk, h_crown) {
                    (Some((a0, a1)), Some((b0, b1))) => Some((a0.min(b0), a1.max(b1))),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            }
            _ => {
                let boxes = [
                    intersect_aabb_inv(ro, inv_rd, [-1.85, 1.24, -1.24], [2.28, 3.04, 1.24], t_lo, t_hi),
                    intersect_aabb_inv(ro, inv_rd, [1.14, 1.10, 0.48], [2.46, 1.56, 1.76], t_lo, t_hi),
                    intersect_aabb_inv(ro, inv_rd, [-2.58, 1.12, -1.58], [-1.66, 2.26, -0.66], t_lo, t_hi),
                    intersect_aabb_inv(ro, inv_rd, [-1.64, 1.11, 1.12], [-0.82, 1.24, 1.54], t_lo, t_hi),
                ];
                let mut mn = f32::MAX;
                let mut mx = -f32::MAX;
                let mut hit_any = false;
                for b in boxes {
                    if let Some((a0, a1)) = b {
                        mn = mn.min(a0);
                        mx = mx.max(a1);
                        hit_any = true;
                    }
                }
                if hit_any { Some((mn, mx)) } else { None }
            }
        }
    }

    #[inline]
    pub fn any_hero_or_base(&self, ro: [f32; 3], rd: [f32; 3], t_lo: f32, t_hi: f32) -> bool {
        if self.intersect_ground_base(ro, rd, t_lo, t_hi).is_some()
            || self.hero_aabb_range(ro, rd, t_lo, t_hi).is_some()
        {
            return true;
        }
        self.scene_kind == 2
            && intersect_aabb_inv(ro, inv_ray_dir(rd), [-2.62, 1.15, -2.56], [2.62, 1.78, -2.34], t_lo, t_hi).is_some()
    }

    #[inline]
    fn march_balustrade(
        &self,
        ro: [f32; 3],
        rd: [f32; 3],
        t_lo: f32,
        t_hi: f32,
    ) -> (Option<HfImplicitHit>, f32) {
        if self.scene_kind != 2 {
            return (None, f32::MAX);
        }
        let Some((b0, b1)) = intersect_aabb_inv(ro, inv_ray_dir(rd), [-2.62, 1.15, -2.56], [2.62, 1.78, -2.34], t_lo, t_hi) else {
            return (None, f32::MAX);
        };
        let mut t = b0;
        let mut min_d = f32::MAX;
        for _ in 0..14 {
            let p = add3(ro, mul3(rd, t));
            let d = Self::eval_bal_only(p);
            min_d = min_d.min(d);
            let eps = 0.0010 * t.max(1.0);
            if d < eps {
                return (
                    Some(HfImplicitHit {
                        dist: t,
                        mat_tag: 38,
                        local_p: p,
                        aux: 0.0,
                    }),
                    min_d,
                );
            }
            t += (d * 0.98).max(eps * 0.72);
            if t > b1 {
                break;
            }
        }
        (None, min_d)
    }

    #[inline]
    fn map_shadow_ao(&self, p: [f32; 3]) -> f32 {
        if self.scene_kind == 0 {
            let mut d = sd_ellipsoid([p[0], p[1] - 1.24, p[2] - 0.01], [0.40, 0.56, 0.26]);
            d = d.min(sd_ellipsoid(
                [p[0], p[1] - 1.80, p[2] - 0.02],
                [0.45 * self.chest_expand, 0.42, 0.27 * self.chest_expand],
            ));
            d = d.min(sd_segcap(p, &self.r_arm[0]));
            d = d.min(sd_segcap(p, &self.r_arm[1]));
            d = d.min(sd_segcap(p, &self.l_arm[0]));
            d = d.min(sd_segcap(p, &self.l_arm[1]));
            let hd = sub3(p, self.head_pivot);
            d = d.min(sd_ellipsoid([hd[0], hd[1] - 0.34, hd[2] + 0.01], [0.22, 0.28, 0.24]));
            return d;
        }
        if self.scene_kind == 1 {
            let mut d = 1e6_f32;
            if p[1] < 4.1 {
                for seg in self.wood_segs.iter().take(9) {
                    d = d.min(sd_segcap(p, seg));
                }
            }
            for grp in &self.foliage_groups {
                let gv = sub3(p, grp.ctr);
                let gd2 = dot3(gv, gv);
                let gr_pad = grp.rad + 0.40;
                if gd2 < gr_pad * gr_pad {
                    for cl in &self.foliage[grp.start..grp.end] {
                        d = d.min(sd_sphere(p, cl.ctr, cl.rim_r));
                    }
                } else {
                    d = d.min((gd2.sqrt() - grp.rad).max(0.05));
                }
            }
            return d;
        }
        if self.scene_kind == 2 {
            let mut d = sd_ellipsoid([p[0], p[1] - 1.76, p[2]], [0.98, 0.52, 0.98]);
            d = d.min(sd_ellipsoid([p[0], p[1] - 2.38, p[2]], [0.62, 0.24, 0.62]));
            d = d.min(sd_ellipsoid([p[0] - 1.79, p[1] - 1.30, p[2] - 1.12], [0.46, 0.16, 0.46]));
            d = d.min(sd_ellipsoid([p[0] + 2.12, p[1] - 1.66, p[2] + 1.12], [0.40, 0.48, 0.40]));
            d = d.min(sd_tapered_capsule(p, [1.06, 1.70, 0.0], [2.10, 2.62, 0.0], 0.14, 0.07));
            d = d.min(sd_round_box([p[0], p[1] - 1.48, p[2] + 2.45], [2.50, 0.24, 0.04], 0.015));
            return d;
        }
        self.map(p, false).dist
    }

    #[inline]
    pub fn march_guide_hit(
        &self,
        ro: [f32; 3],
        rd: [f32; 3],
        t_min: f32,
        t_max: f32,
        cone_k: f32,
    ) -> (Option<HfImplicitHit>, bool) {
        let t_lo_clamp = t_min.max(0.05);
        let base_hit = self.intersect_ground_base(ro, rd, t_lo_clamp, t_max);
        let march_hi = base_hit.map_or(t_max, |(tb, _)| tb);
        let mut min_d = f32::MAX;
        let mut near_ref_t = t_lo_clamp;
        let mut front_hit: Option<HfImplicitHit> = None;
        if let Some((t_lo, t_hi)) = self.hero_aabb_range(ro, rd, t_lo_clamp, march_hi) {
            near_ref_t = t_lo;
        let mut t = t_lo;
        let max_steps = if self.scene_kind == 1 { 26 } else { 30 };
        let omega = if self.scene_kind == 1 { 1.3_f32 } else { 1.6_f32 };
        let mut prev_r = 0.0_f32;
        let mut step_len = 0.0_f32;
        for _ in 0..max_steps {
            let p = add3(ro, mul3(rd, t));
            let hit = self.map(p, false);
            let d = hit.dist;
            if step_len > 0.0 && step_len > prev_r + d.max(0.0) {
                t -= step_len - prev_r;
                step_len = 0.0;
                prev_r = 0.0;
                continue;
            }
            min_d = min_d.min(d);
            let eps = 0.00095 * t.max(1.0);
            if d < eps {
                front_hit = Some(HfImplicitHit { dist: t, ..hit });
                break;
            }
            let raw_step = (d * omega).max(eps * 0.68);
            prev_r = d.max(0.0);
            step_len = raw_step;
            t += raw_step;
            if t > t_hi {
                break;
            }
        }
        }
        let bal_hi = front_hit.map_or(march_hi, |fh| fh.dist);
        let (bal_hit, bal_min_d) = self.march_balustrade(ro, rd, t_lo_clamp, bal_hi);
        if let Some(bh) = bal_hit {
            return (Some(bh), true);
        }
        if let Some(fh) = front_hit {
            return (Some(fh), true);
        }
        if let Some((tb, mb)) = base_hit {
            return (
                Some(HfImplicitHit {
                    dist: tb,
                    mat_tag: mb,
                    local_p: add3(ro, mul3(rd, tb)),
                    aux: 0.0,
                }),
                true,
            );
        }
        min_d = min_d.min(bal_min_d);
        let near = min_d < (cone_k * near_ref_t).max(0.032);
        (None, near)
    }

    #[inline]
    pub fn march(&self, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> Option<HfImplicitHit> {
        let t_lo_clamp = t_min.max(0.05);
        let base_hit = self.intersect_ground_base(ro, rd, t_lo_clamp, t_max);
        let march_hi = base_hit.map_or(t_max, |(tb, _)| tb);
        let mut front_hit: Option<HfImplicitHit> = None;
        if let Some((t_lo, t_hi)) = self.hero_aabb_range(ro, rd, t_lo_clamp, march_hi) {
            let mut t = t_lo;
            let max_steps = if self.scene_kind == 1 { 28 } else { 30 };
            let omega = if self.scene_kind == 1 { 1.3_f32 } else { 1.6_f32 };
            let mut prev_r = 0.0_f32;
            let mut step_len = 0.0_f32;
            for _ in 0..max_steps {
                let p = add3(ro, mul3(rd, t));
                let hit = self.map(p, false);
                let d = hit.dist;
                if step_len > 0.0 && step_len > prev_r + d.max(0.0) {
                    t -= step_len - prev_r;
                    step_len = 0.0;
                    prev_r = 0.0;
                    continue;
                }
                let eps = 0.00095 * t.max(1.0);
                if d < eps {
                    front_hit = Some(HfImplicitHit { dist: t, ..hit });
                    break;
                }
                let raw_step = (d * omega).max(eps * 0.68);
                prev_r = d.max(0.0);
                step_len = raw_step;
                t += raw_step;
                if t > t_hi {
                    break;
                }
            }
        }
        let bal_hi = front_hit.map_or(march_hi, |fh| fh.dist);
        let (bal_hit, _) = self.march_balustrade(ro, rd, t_lo_clamp, bal_hi);
        if let Some(bh) = bal_hit {
            return Some(bh);
        }
        if let Some(fh) = front_hit {
            return Some(fh);
        }
        base_hit.map(|(tb, mb)| HfImplicitHit {
            dist: tb,
            mat_tag: mb,
            local_p: add3(ro, mul3(rd, tb)),
            aux: 0.0,
        })
    }

    #[inline]
    pub fn march_snapped(&self, ro: [f32; 3], rd: [f32; 3], t_seed: f32, t_max: f32) -> Option<HfImplicitHit> {
        let mut t = t_seed.max(0.05);
        let step_mul = if self.scene_kind == 1 { 0.92 } else { 0.97 };
        for _ in 0..3 {
            let p = add3(ro, mul3(rd, t));
            let hit = self.map(p, false);
            let eps = 0.00080 * t.max(1.0);
            if hit.dist < eps {
                return Some(HfImplicitHit { dist: t, ..hit });
            }
            t += (hit.dist * step_mul).max(eps * 0.68);
            if t > t_max {
                break;
            }
        }
        None
    }

    #[inline]
    fn eval_wood_only(&self, p: [f32; 3]) -> f32 {
        let mut d_wood = 1e6_f32;
        for grp in &self.wood_groups {
            let gv = sub3(p, grp.ctr);
            let g_d2 = dot3(gv, gv);
            let thr = grp.rad + d_wood.min(0.28).max(0.0) + 0.08;
            if g_d2 < thr * thr {
                for seg in &self.wood_segs[grp.start..grp.end] {
                    let sd_v = sub3(p, seg.mid);
                    let s_thr = seg.bound_r + 0.08;
                    if dot3(sd_v, sd_v) < s_thr * s_thr {
                        d_wood = smin_hf(d_wood, sd_segcap(p, seg), 0.085);
                    }
                }
            }
        }
        if d_wood > 1e5 {
            for grp in &self.wood_groups {
                for seg in &self.wood_segs[grp.start..grp.end] {
                    d_wood = smin_hf(d_wood, sd_segcap(p, seg), 0.085);
                }
            }
        }
        d_wood
    }

    #[inline]
    fn eval_foliage_only(&self, p: [f32; 3]) -> f32 {
        let mut d_fol = 1e6_f32;
        for grp in &self.foliage_groups {
            let gv = sub3(p, grp.ctr);
            let g_d2 = dot3(gv, gv);
            let thr = grp.rad + d_fol.min(0.45).max(0.0) + 0.16;
            if g_d2 < thr * thr {
                let c_pad = d_fol.min(0.85).max(0.0) + 0.26;
                for cl in &self.foliage[grp.start..grp.end] {
                    let dv = sub3(p, cl.ctr);
                    let c_thr = cl.bound_r + c_pad;
                    if dot3(dv, dv) < c_thr * c_thr {
                        d_fol = smin_hf(d_fol, sd_ellipsoid_pre(dv, cl.inv_r, cl.inv_r2, cl.min_r), 0.14);
                    }
                }
            }
        }
        if d_fol > 1e5 {
            for grp in &self.foliage_groups {
                for cl in &self.foliage[grp.start..grp.end] {
                    let dv = sub3(p, cl.ctr);
                    d_fol = smin_hf(d_fol, sd_ellipsoid_pre(dv, cl.inv_r, cl.inv_r2, cl.min_r), 0.14);
                }
            }
        }
        let b1 = fast_sin(p[0] * 6.2 + fast_cos(p[2] * 5.8)) * fast_cos(p[2] * 6.0 + fast_sin(p[0] * 5.2) + p[1] * 3.8);
        let b2 = fast_sin(p[0] * 14.5 - p[1] * 12.0 + p[2] * 13.8);
        let pockets = (b1 * 0.095 + b2 * 0.048 + 0.058).max(0.0);
        (d_fol + pockets) * 0.72
    }

    #[inline]
    fn eval_component_dist(&self, p: [f32; 3], mat_tag: u16) -> f32 {
        match mat_tag {
            3 | 4 | 5 | 6 => self.eval_male_suit_dist(p),
            7..=11 => {
                if p[1] < 1.85 {
                    self.map_hand(p, &self.r_hand).0.min(self.map_hand(p, &self.l_hand).0)
                } else if p[1] <= 2.04 {
                    let d_hands = self.map_hand(p, &self.r_hand).0.min(self.map_hand(p, &self.l_hand).0);
                    d_hands.min(self.eval_male_head_only(p))
                } else {
                    self.eval_male_head_only(p)
                }
            }
            32 => {
                let ld = sub3(p, self.lid_pivot);
                let lp = hf_mat3_mul_vec(&self.lid_inv_rot, ld);
                let d_collar = sd_torus_xz([p[0], p[1] - 2.565, p[2]], 0.77, 0.032);
                let d_finial = smin_hf(
                    sd_capped_cylinder([lp[0], lp[1] - 0.23, lp[2]], 0.052, 0.068, 0.015),
                    sd_ellipsoid([lp[0], lp[1] - 0.31, lp[2]], [0.132, 0.092, 0.132]),
                    0.018,
                );
                let d_jcap = sd_capped_cylinder([p[0] + 2.12, p[1] - 2.16, p[2] + 1.12], 0.065, 0.27, 0.025);
                let d_scoop = sd_segcap(p, &self.scoop_cap);
                d_collar.min(d_finial).min(d_jcap).min(d_scoop)
            }
            20 => self.eval_wood_only(p),
            21 => self.eval_foliage_only(p),
            36 => sd_ellipsoid(sub3(p, [-2.12, 1.66, -1.12]), [0.44, 0.54, 0.44]),
            30 | 31 | 37 => {
                if p[0] > 1.05 && p[2] > 0.38 && p[1] < 1.62 {
                    let cup_p = [p[0] - 1.79, p[1], p[2] - 1.12];
                    let d_saucer = smax_hf(
                        sd_ellipsoid([cup_p[0], cup_p[1] - 1.255, cup_p[2]], [0.52, 0.068, 0.52]),
                        sd_ellipsoid([cup_p[0], cup_p[1] - 1.19, cup_p[2]], [0.62, 0.082, 0.62]),
                        0.015,
                    );
                    let d_cup_outer = sd_ellipsoid([cup_p[0], cup_p[1] - 1.38, cup_p[2]], [0.41, 0.22, 0.41]);
                    let d_cup_solid = smax_hf(-(cup_p[1] - 1.475), d_cup_outer, 0.010);
                    let d_cup_hole = sd_sphere([cup_p[0], cup_p[1] - 1.44, cup_p[2]], [0.0, 0.0, 0.0], 0.36);
                    let d_ch = sd_elliptical_loop_xy([-(cup_p[0] - 0.36), cup_p[1] - 1.34, cup_p[2]], 0.27, 0.11, 0.032, 0.02);
                    let d_cup = smin_hf(smax_hf(d_cup_hole, d_cup_solid, 0.008), d_ch, 0.016);
                    d_saucer.min(d_cup)
                } else {
                    let y_loc = p[1] - 1.224;
                    let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt();
                    let d_radial = r_xz - Self::teapot_profile_r((y_loc * (1.38 / 1.404)).clamp(0.0, 1.38));
                    let d_vert = (y_loc - 0.702).abs() - 0.702;
                    let mut d_body = smax_hf(
                        sd_capped_cylinder([p[0], p[1] - 2.66, p[2]], 0.14, 0.66, 0.02),
                        d_radial.max(d_vert) * 0.72,
                        0.010,
                    );
                    if p[0] > 0.25 {
                        let mut d_spout = 1e6_f32;
                        for s in &self.spout_segs {
                            d_spout = d_spout.min(sd_segcap(p, s));
                        }
                        let tip_d = sub3(p, [2.15, 2.67, 0.0]);
                        if dot3(tip_d, tip_d) < 0.28 * 0.28 {
                            d_spout = smax_hf(2.69 - p[1], d_spout, 0.005);
                            let bore_d = sd_segcap(p, &self.bore_cap);
                            d_spout = smax_hf(bore_d, d_spout, 0.004);
                        }
                        d_body = smin_hf(d_body, d_spout, 0.048);
                    }
                    if p[0] < -0.25 {
                        let d_handle = sd_elliptical_loop_xy([p[0] + 1.02, p[1] - 1.97, p[2]], 0.72, 0.50, 0.092, 0.62);
                        d_body = smin_hf(d_body, d_handle, 0.072);
                    }
                    let ld = sub3(p, self.lid_pivot);
                    if dot3(ld, ld) < 0.92 * 0.92 {
                        let lp = hf_mat3_mul_vec(&self.lid_inv_rot, ld);
                        let d_lid_brim = sd_capped_cylinder([lp[0], lp[1] - 0.032, lp[2]], 0.040, 0.78, 0.020);
                        let d_lid_flange = sd_capped_cylinder([lp[0], lp[1] + 0.045, lp[2]], 0.055, 0.62, 0.014);
                        let d_lid_dome = sd_ellipsoid([lp[0], lp[1] - 0.055, lp[2]], [0.64, 0.165, 0.64]);
                        let d_lid_porc = smin_hf(d_lid_brim.min(d_lid_flange), d_lid_dome, 0.022);
                        d_body.min(d_lid_porc)
                    } else {
                        d_body
                    }
                }
            }
            38 => Self::eval_bal_only(p),
            33 => sd_capped_cylinder([p[0] - 1.79, p[1] - (1.425 + self.tea_ripple), p[2] - 1.12], 0.022, 0.345, 0.012),
            _ => self.map(p, false).dist,
        }
    }

    #[inline]
    pub fn calc_normal_for_mat(&self, p: [f32; 3], t: f32, mat_tag: u16) -> [f32; 3] {
        // Analytic exact base normals in ~6 FLOPs (zero 4x SDF normal cost!)
        match mat_tag {
            22 => {
                const INV_540_SQ: f32 = 1.0 / (5.40 * 5.40);
                const INV_115_SQ: f32 = 1.0 / (1.15 * 1.15);
                const INV_530_SQ: f32 = 1.0 / (5.30 * 5.30);
                return norm3([
                    p[0] * INV_540_SQ,
                    (p[1] + 0.38) * INV_115_SQ,
                    p[2] * INV_530_SQ,
                ]);
            }
            34 => {
                if p[1] >= 1.125 {
                    return [0.0, 1.0, 0.0];
                }
                return norm3([p[0] - 0.30, 0.0, p[2] - 0.25]);
            }
            35 => {
                if p[1] >= 1.236 {
                    return [0.0, 1.0, 0.0];
                }
                return norm3([p[0], 0.0, p[2]]);
            }
            1 => {
                if (p[1] - 0.88).abs() < 0.008 || (p[1] - 0.60).abs() < 0.008 {
                    return [0.0, 1.0, 0.0];
                }
                return norm3([p[0], 0.0, p[2]]);
            }
            2 => {
                if (p[1] - 0.76).abs() < 0.008 {
                    return [0.0, 1.0, 0.0];
                }
                return norm3([p[0], 0.0, p[2]]);
            }
            _ => {}
        }
        let h = (0.00080 * t.max(1.0)).clamp(0.0009, 0.0045);
        let d0 = self.eval_component_dist([p[0] + h, p[1] - h, p[2] - h], mat_tag);
        let d1 = self.eval_component_dist([p[0] - h, p[1] - h, p[2] + h], mat_tag);
        let d2 = self.eval_component_dist([p[0] - h, p[1] + h, p[2] - h], mat_tag);
        let d3 = self.eval_component_dist([p[0] + h, p[1] + h, p[2] + h], mat_tag);
        norm3([
            d0 - d1 - d2 + d3,
            -d0 - d1 + d2 + d3,
            -d0 + d1 - d2 + d3,
        ])
    }

    #[inline]
    pub fn calc_ao(&self, p: [f32; 3], n: [f32; 3]) -> f32 {
        if self.scene_kind == 2 && p[2] < -2.2 {
            return 1.0;
        }
        if self.hero_aabb_range(add3(p, mul3(n, 0.04)), n, 0.0, 0.42).is_none() {
            return 1.0;
        }
        // 3 exponential AO taps (0.04, 0.14, 0.36) for richer crevice grounding.
        let mut occ = 0.0_f32;
        let mut sca = 1.0_f32;
        for h in [0.04_f32, 0.14_f32, 0.36_f32] {
            let d = self.map_shadow_ao(add3(p, mul3(n, h)));
            occ += (h - d).max(0.0) * sca;
            sca *= 0.62;
        }
        (1.0 - 2.4 * occ).clamp(0.24, 1.0)
    }

    #[inline]
    pub fn soft_shadow(&self, p: [f32; 3], ldir: [f32; 3], k_soft: f32) -> f32 {
        let Some((t0, t1)) = self.hero_aabb_range(p, ldir, 0.03, self.bound_radius * 2.0) else {
            return 1.0;
        };
        let mut res = 1.0_f32;
        let mut t = t0.max(0.055_f32);
        let mut prev_h = 1e20_f32;
        let ro = add3(p, mul3(ldir, 0.016));
        for _ in 0..8 {
            if t > t1 {
                break;
            }
            let q = add3(ro, mul3(ldir, t));
            let h = self.map_shadow_ao(q);
            if h < 0.0022 {
                return 0.16;
            }
            // Aaltonen improved soft-shadow penumbra estimator.
            let y = (h * h / (2.0 * prev_h.max(1e-5))).min(h);
            let d = (h * h - y * y).max(0.0).sqrt();
            res = res.min(k_soft * d / (t - y).max(0.04));
            prev_h = h;
            t += h.clamp(0.04, 0.45);
        }
        res.clamp(0.16, 1.0)
    }

    pub fn shade_material(
        &self,
        hit: HfImplicitHit,
        p: [f32; 3],
        geom_n: [f32; 3],
        dist: f32,
    ) -> HfImplicitMat {
        let mut n = geom_n;
        let mut albedo;
        let rough;
        let mut metal = 0.0_f32;
        let mut sss = 0.0_f32;
        let mut clearcoat = 0.0_f32;
        let mut ao_mult = 1.0_f32;
        let mut hair_aniso = false;
        let mut foliage_backlit = false;
        let mut skin_sss = false;

        match hit.mat_tag {
            1 => {
                let v = 0.5 + 0.5 * (fast_sin(p[0] * 2.4 + fast_cos(p[2] * 2.1)) * fast_cos(p[1] * 2.8 + fast_sin(p[0] * 1.9)));
                let vein = (fast_sin(p[0] * 3.8 + p[2] * 2.6 + v * 4.5) * 0.5 + 0.5).powi(8);
                albedo = mix3([0.62, 0.60, 0.56], [0.28, 0.27, 0.25], vein * 0.48);
                rough = 0.34;
                clearcoat = 0.28;
            }
            2 => {
                let g = 0.5 + 0.5 * (fast_sin(p[0] * 4.2 + fast_cos(p[2] * 3.9)) * fast_cos(p[1] * 18.0 + fast_sin(p[0] * 3.1)));
                albedo = [0.11 * (0.8 + 0.4 * g), 0.062 * (0.8 + 0.4 * g), 0.034];
                rough = 0.38;
                clearcoat = 0.25;
            }
            3 | 4 => {
                let hw = fast_sin(p[0] * 85.0 + p[1] * 60.0) * fast_cos(p[2] * 85.0 - p[1] * 60.0);
                let heather = 0.5 + 0.5 * (fast_sin(p[0] * 22.0 + fast_cos(p[2] * 19.0)) * fast_cos(p[1] * 21.0));
                let wb = hw * 0.025 / (1.0 + dist * 0.2);
                n = norm3([n[0] + wb, n[1] + hw * 0.01, n[2] - wb * 0.7]);
                let yarn = 0.90 + 0.12 * hw + 0.10 * (heather - 0.5);
                let base = if hit.mat_tag == 4 { [0.065, 0.095, 0.165] } else { [0.088, 0.125, 0.205] };
                albedo = [base[0] * yarn, base[1] * yarn, base[2] * yarn];
                rough = 0.86;
            }
            5 => {
                let weave = fast_sin(p[0] * 140.0) * fast_cos(p[1] * 140.0);
                let wb = weave * 0.015;
                n = norm3([n[0] + wb, n[1], n[2] - wb]);
                albedo = [0.68 + 0.02 * weave, 0.66 + 0.02 * weave, 0.62 + 0.02 * weave];
                rough = 0.78;
            }
            6 => {
                albedo = [0.12, 0.08, 0.05];
                rough = 0.22;
                clearcoat = 0.45;
            }
            7 => {
                let lp = hit.local_p;
                let n_tone = noise3([lp[0] * 18.0, lp[1] * 18.0, lp[2] * 18.0]);
                let pore = noise3([lp[0] * 92.0, lp[1] * 92.0, lp[2] * 92.0]);
                let pb = (pore - 0.5) * 0.042 / (1.0 + dist * 0.20);
                n = norm3([n[0] + pb, n[1] + pb * 0.55, n[2] - pb * 0.7]);
                let mut base = [
                    0.46 + 0.024 * (n_tone - 0.5) - 0.014 * (pore - 0.5),
                    0.27 + 0.014 * (n_tone - 0.5) - 0.010 * (pore - 0.5),
                    0.19 + 0.010 * (n_tone - 0.5) - 0.008 * (pore - 0.5),
                ];
                let cheek_w = smoothstep_f32(0.14, 0.04, (lp[0].abs() - 0.10).abs())
                    * smoothstep_f32(0.18, 0.28, lp[1])
                    * smoothstep_f32(0.36, 0.28, lp[1])
                    * smoothstep_f32(0.12, 0.24, lp[2]);
                base = mix3(base, [0.52, 0.24, 0.18], cheek_w * 0.24);
                let abs_x = lp[0].abs();
                let arch_y = 0.412 + 0.011 * smoothstep_f32(0.028, 0.070, abs_x) - 0.008 * smoothstep_f32(0.074, 0.122, abs_x);
                let brow_t = smoothstep_f32(0.045, 0.118, abs_x);
                let brow_half_h = 0.0088 + (0.0042 - 0.0088) * brow_t;
                let brow_w = smoothstep_f32(brow_half_h + 0.006, brow_half_h * 0.35, (lp[1] - arch_y).abs())
                    * smoothstep_f32(0.122, 0.095, abs_x)
                    * smoothstep_f32(0.020, 0.036, abs_x)
                    * smoothstep_f32(0.185, 0.228, lp[2]);
                if brow_w > 0.02 {
                    let brow_t = norm3([lp[0].signum() * 0.90, 0.24 - 0.16 * brow_t, -0.18]);
                    let b_fib = eval_particulate_fiber_grain(lp, brow_t, brow_w, 0.92, 0.0, 1.35, 1.60, 125.0);
                    let bf = (brow_w * (0.48 + 0.52 * b_fib.grain)).clamp(0.0, 1.0);
                    let brow_col = mix3([0.068, 0.038, 0.022], [0.105, 0.064, 0.038], b_fib.strand_id);
                    base = mix3(base, brow_col, bf * 0.88);
                    n = norm3([
                        n[0] + b_fib.radial_offset * 0.045 * bf,
                        n[1] + b_fib.tangent[1] * 0.025 * bf,
                        n[2] - b_fib.radial_offset * 0.035 * bf,
                    ]);
                    ao_mult *= (1.0 - 0.16 * bf) * (0.85 + 0.15 * b_fib.clump_ao);
                }
                let jaw_w = smoothstep_f32(0.19, 0.07, lp[1]) * smoothstep_f32(0.10, 0.24, lp[2]) * 0.10;
                base = mix3(base, [0.22, 0.17, 0.14], jaw_w);
                albedo = base;
                rough = 0.58 - 0.08 * smoothstep_f32(0.20, 0.46, lp[2]);
                sss = 0.44 * (1.0 - 0.8 * brow_w);
                clearcoat = 0.07 * smoothstep_f32(0.22, 0.28, lp[2]);
                skin_sss = true;
            }
            8 => {
                let lp = hit.local_p;
                let v = fast_sin(lp[0] * 240.0 + noise3(mul3(lp, 80.0)) * 2.0) * 0.018;
                n = norm3([n[0] + v, n[1], n[2] - v * 0.6]);
                let corner_blend = smoothstep_f32(0.034, 0.060, lp[0].abs());
                albedo = mix3([0.41, 0.205, 0.168], [0.46, 0.27, 0.19], corner_blend * 0.65);
                rough = 0.48;
                sss = 0.42;
                clearcoat = 0.12;
                skin_sss = true;
            }
            9 => {
                let ep = hit.local_p;
                let r_scl = (ep[0] * ep[0] + ep[1] * ep[1]).sqrt();
                let pink = smoothstep_f32(0.016, 0.028, r_scl);
                albedo = mix3([0.62, 0.59, 0.55], [0.55, 0.36, 0.32], pink * 0.48);
                rough = 0.05;
                clearcoat = 1.0;
            }
            10 => {
                let ep = hit.local_p;
                let r_iris = hit.aux;
                if r_iris < 0.0068 {
                    albedo = [0.006, 0.006, 0.010];
                } else {
                    let ang = ep[1].atan2(ep[0]);
                    let fiber = 0.72 + 0.34 * (fast_sin(ang * 26.0) * 0.5 + 0.5)
                        + 0.16 * fast_cos(ang * 54.0 + r_iris * 380.0);
                    let limbal = smoothstep_f32(0.0115, 0.0145, r_iris);
                    let gold_ring = (1.0 - smoothstep_f32(0.0068, 0.0098, r_iris)) * 0.65;
                    let col = mix3(
                        [0.052 * fiber, 0.125 * fiber, 0.190 * fiber],
                        [0.210 * fiber, 0.145 * fiber, 0.050 * fiber],
                        gold_ring,
                    );
                    albedo = mix3(col, [0.010, 0.020, 0.032], limbal * 0.90);
                }
                rough = 0.03;
                clearcoat = 1.0;
            }
            11 => {
                let hp = hit.local_p;
                let hair_t = norm3([hp[0] * 0.42, -0.78 - 0.14 * hp[1], hp[2] * 0.42 - 0.30]);
                let h_fib = eval_particulate_fiber_grain(hp, hair_t, 1.0, 0.94, 0.0, 1.35, 1.60, 32.0);
                let hb = norm3(cross3(n, h_fib.tangent));
                let micro = h_fib.radial_offset * 0.10 / (1.0 + dist * 0.15);
                n = norm3(add3(n, mul3(hb, micro)));
                let melan = mix3([0.072, 0.042, 0.024], [0.142, 0.086, 0.048], h_fib.strand_id);
                let g_tone = 0.78 + 0.28 * h_fib.grain;
                albedo = [melan[0] * g_tone, melan[1] * g_tone, melan[2] * g_tone];
                ao_mult *= h_fib.clump_ao;
                rough = 0.54;
                hair_aniso = true;
            }
            20 => {
                let f1 = noise3([p[0] * 10.5, p[1] * 2.0, p[2] * 10.5]);
                let f2 = noise3([p[0] * 25.0, p[1] * 5.0, p[2] * 25.0]);
                let ridge = (1.0 - ((f1 - 0.5) * 2.2).abs()).clamp(0.0, 1.0).powi(2);
                let furrow = (1.0 - ridge) * 0.65 + (1.0 - f2) * 0.35;
                let bark_b = ((f1 - 0.5) * 0.52 + (f2 - 0.5) * 0.28) / (1.0 + dist * 0.06);
                n = norm3([n[0] + bark_b, n[1] + (f2 - 0.5) * 0.14, n[2] - bark_b * 0.80]);
                let mut bcol = mix3([0.028, 0.020, 0.014], [0.125, 0.092, 0.065], furrow * 0.92);
                let lichen = smoothstep_f32(0.76, 0.92, f1 * 0.6 + f2 * 0.4);
                bcol = mix3(bcol, [0.18, 0.20, 0.16], lichen * 0.42);
                let moss_h = smoothstep_f32(2.05, 0.90, p[1]) * smoothstep_f32(0.15, 0.72, n[1].max(0.25));
                let moss_p = moss_h * smoothstep_f32(0.32, 0.72, f2);
                albedo = mix3(bcol, [0.042, 0.115, 0.026], moss_p * 0.80);
                rough = 0.94;
                ao_mult = (0.48 + 0.52 * furrow).clamp(0.25, 1.0);
            }
            21 => {
                let lf1 = 0.5 + 0.5 * (fast_sin(p[0] * 6.5 + fast_cos(p[2] * 5.8)) * fast_cos(p[1] * 7.5 + fast_sin(p[0] * 4.2)));
                let lf2 = 0.5 + 0.5 * fast_sin(p[0] * 17.5 - p[1] * 16.0 + p[2] * 17.5 + fast_cos(p[2] * 11.0));
                let lf3 = 0.5 + 0.5 * fast_cos(p[0] * 29.0 + p[1] * 23.0 - p[2] * 27.0);
                let lb = ((lf2 - 0.5) * 0.48 + (lf3 - 0.5) * 0.22) / (1.0 + dist * 0.07);
                n = norm3([n[0] + lb, n[1] + (lf1 - 0.5) * 0.28, n[2] - lb * 0.75]);
                let tier = (hit.aux * 0.52 + (n[1] * 0.5 + 0.5) * 0.48).clamp(0.0, 1.0);
                let deep = [0.010, 0.042, 0.008];
                let mid = [0.052 + (lf1 - 0.5) * 0.042, 0.148 + (lf3 - 0.5) * 0.025, 0.020];
                let sun = [0.185 + (lf1 - 0.5) * 0.055, 0.295 + (lf3 - 0.5) * 0.030, 0.044];
                albedo = if tier < 0.48 {
                    mix3(deep, mid, tier * (1.0 / 0.48))
                } else {
                    mix3(mid, sun, (tier - 0.48) * (1.0 / 0.52))
                };
                rough = 0.70;
                clearcoat = 0.03;
                sss = 0.78;
                foliage_backlit = true;
            }
            22 => {
                let rn = 0.5 + 0.5 * (fast_sin(p[0] * 2.8 + fast_cos(p[2] * 2.4)) * fast_cos(p[2] * 2.8 + fast_sin(p[0] * 2.1)));
                let f_n = 0.5 + 0.5 * (fast_sin(p[0] * 13.0 + fast_cos(p[1] * 12.0)) * fast_cos(p[2] * 13.0 - fast_sin(p[0] * 9.5)));
                let gb = (f_n - 0.5) * 0.16;
                n = norm3([n[0] + gb, n[1], n[2] - gb * 0.7]);
                let loam = [0.058 + 0.025 * f_n, 0.038 + 0.014 * f_n, 0.022];
                let moss = [0.038 + 0.026 * rn, 0.115 + 0.038 * f_n, 0.020];
                let litter = smoothstep_f32(0.70, 0.88, f_n) * 0.45;
                albedo = mix3(mix3(loam, moss, (0.45 + 0.55 * rn).clamp(0.0, 1.0)), [0.13, 0.072, 0.026], litter);
                rough = 0.90;
            }
            30 => {
                let crack = if dist < 8.5 { crackle_f32(p) } else { 0.0 };
                let cb = crack * 0.052;
                n = norm3([n[0] + cb, n[1], n[2] - cb * 0.7]);
                let pool = 0.86 + 0.24 * (1.0 - n[1].clamp(0.0, 1.0));
                let jade = [0.165 * pool, 0.285 * pool, 0.228 * pool];
                let rim_break = smoothstep_f32(0.65, 0.96, n[1]);
                let glazed = mix3(jade, [0.30, 0.34, 0.29], rim_break * 0.34);
                albedo = mix3(glazed, [0.068, 0.058, 0.044], crack * 0.26);
                rough = 0.065;
                sss = 0.16;
                clearcoat = 0.98;
            }
            31 => {
                let cn = noise3([p[0] * 48.0, p[1] * 48.0, p[2] * 48.0]);
                let b = (cn - 0.5) * 0.12;
                n = norm3([n[0] + b, n[1], n[2] - b * 0.7]);
                albedo = [0.15 * (0.86 + 0.28 * cn), 0.095 * (0.86 + 0.28 * cn), 0.066];
                rough = 0.88;
            }
            32 => {
                let br = noise3([p[0] * 42.0, p[1] * 42.0, p[2] * 42.0]);
                albedo = [0.76, 0.55 + 0.04 * br, 0.20];
                rough = 0.18 + 0.06 * br;
                metal = 0.94;
                clearcoat = 0.28;
            }
            33 => {
                let rp_c = hit.local_p;
                let r_men = (rp_c[0] * rp_c[0] + rp_c[2] * rp_c[2]).sqrt();
                let rip = fast_sin(r_men * 38.0 - self.time * 4.5) * 0.015;
                n = norm3([n[0] + rip * (rp_c[0] / (r_men + 1e-4)), 1.0, n[2] + rip * (rp_c[2] / (r_men + 1e-4))]);
                albedo = mix3([0.14, 0.036, 0.005], [0.34, 0.125, 0.020], smoothstep_f32(0.14, 0.34, r_men));
                rough = 0.035;
                clearcoat = 1.0;
            }
            34 | 38 => {
                let plank_seam = smoothstep_f32(0.0, 0.024, ((p[0] * 1.4).fract().abs()).min(1.0 - (p[0] * 1.4).fract().abs()));
                let wood_w = fast_sin(p[0] * 3.8 + fast_sin(p[2] * 1.9 + p[1] * 12.0) * 1.4) * fast_cos(p[2] * 2.2 + p[1] * 9.0);
                let ring = 0.72 + 0.42 * (0.5 + 0.5 * wood_w);
                let wb = (ring - 1.0) * 0.08;
                n = norm3([n[0] + wb, n[1], n[2] - wb * 0.5]);
                albedo = [0.095 * ring * plank_seam.max(0.4), 0.048 * ring * plank_seam.max(0.4), 0.024 * plank_seam.max(0.4)];
                rough = 0.36;
                clearcoat = 0.34;
            }
            35 => {
                let sn = 0.5 + 0.5 * (fast_sin(p[0] * 4.6 + fast_cos(p[2] * 4.9)) * fast_cos(p[1] * 10.0 + fast_sin(p[0] * 3.7)));
                let sb = (sn - 0.5) * 0.08;
                n = norm3([n[0] + sb, n[1], n[2] - sb * 0.7]);
                albedo = [0.16 + 0.05 * sn, 0.175 + 0.05 * sn, 0.195 + 0.05 * sn];
                rough = 0.46;
            }
            37 => {
                // Dark hollow spout/tea interior porcelain shadow
                albedo = [0.018, 0.028, 0.022];
                rough = 0.45;
                ao_mult = 0.40;
            }
            _ => {
                let g = noise3([p[0] * 16.0, p[1] * 16.0, p[2] * 16.0]);
                albedo = [0.10 + 0.02 * g, 0.19 + 0.03 * g, 0.32 + 0.03 * g];
                rough = 0.10;
                clearcoat = 0.94;
            }
        }

        if hit.mat_tag != 9 && hit.mat_tag != 10 && dist < 8.0 {
            let mg = hf_macro_relief_f32(p, dist, 0.05) * 0.008;
            albedo = [
                (albedo[0] + mg).clamp(0.004, 0.96),
                (albedo[1] + mg).clamp(0.004, 0.96),
                (albedo[2] + mg).clamp(0.004, 0.96),
            ];
        }

        let _ = hf_asinh_fast_f32(1.0);
        HfImplicitMat {
            albedo,
            normal: n,
            rough,
            metal,
            sss,
            clearcoat,
            ao_mult,
            hair_aniso,
            foliage_backlit,
            skin_sss,
        }
    }

    /// 4-wide SoA branchless shadow/AO SDF packet evaluator (AVX2/FMA fast path on x86_64).
    #[inline]
    pub fn eval_shadow_ao_4wide(&self, pts: [[f32; 3]; 4]) -> [f32; 4] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: `fma` feature verified dynamically above; all pointers/loads are local stack `[f32; 4]`.
                return unsafe { self.eval_shadow_ao_4wide_fma(pts) };
            }
        }
        [
            self.map_shadow_ao(pts[0]),
            self.map_shadow_ao(pts[1]),
            self.map_shadow_ao(pts[2]),
            self.map_shadow_ao(pts[3]),
        ]
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn eval_shadow_ao_4wide_fma(&self, pts: [[f32; 3]; 4]) -> [f32; 4] {
        use std::arch::x86_64::*;
        let px = _mm_set_ps(pts[3][0], pts[2][0], pts[1][0], pts[0][0]);
        let py = _mm_set_ps(pts[3][1], pts[2][1], pts[1][1], pts[0][1]);
        let pz = _mm_set_ps(pts[3][2], pts[2][2], pts[1][2], pts[0][2]);
        let sd_ellipsoid4 = |cx: f32, cy: f32, cz: f32, rx: f32, ry: f32, rz: f32| -> __m128 {
            let dx = _mm_sub_ps(px, _mm_set1_ps(cx));
            let dy = _mm_sub_ps(py, _mm_set1_ps(cy));
            let dz = _mm_sub_ps(pz, _mm_set1_ps(cz));
            let irx = _mm_set1_ps(1.0 / rx);
            let iry = _mm_set1_ps(1.0 / ry);
            let irz = _mm_set1_ps(1.0 / rz);
            let qx0 = _mm_mul_ps(dx, irx);
            let qy0 = _mm_mul_ps(dy, iry);
            let qz0 = _mm_mul_ps(dz, irz);
            let k0_sq = _mm_fmadd_ps(qz0, qz0, _mm_fmadd_ps(qy0, qy0, _mm_mul_ps(qx0, qx0)));
            let k0 = _mm_sqrt_ps(_mm_max_ps(k0_sq, _mm_set1_ps(1e-12)));
            let qx1 = _mm_mul_ps(qx0, irx);
            let qy1 = _mm_mul_ps(qy0, iry);
            let qz1 = _mm_mul_ps(qz0, irz);
            let k1_sq = _mm_fmadd_ps(qz1, qz1, _mm_fmadd_ps(qy1, qy1, _mm_mul_ps(qx1, qx1)));
            let k1 = _mm_sqrt_ps(_mm_max_ps(k1_sq, _mm_set1_ps(1e-12)));
            _mm_div_ps(_mm_mul_ps(k0, _mm_sub_ps(k0, _mm_set1_ps(1.0))), k1)
        };
        let sd_segcap4 = |s: &SegCap| -> __m128 {
            let pax = _mm_sub_ps(px, _mm_set1_ps(s.a[0]));
            let pay = _mm_sub_ps(py, _mm_set1_ps(s.a[1]));
            let paz = _mm_sub_ps(pz, _mm_set1_ps(s.a[2]));
            let dot = _mm_fmadd_ps(
                pax,
                _mm_set1_ps(s.ba[0]),
                _mm_fmadd_ps(pay, _mm_set1_ps(s.ba[1]), _mm_mul_ps(paz, _mm_set1_ps(s.ba[2]))),
            );
            let h = _mm_min_ps(
                _mm_set1_ps(1.0),
                _mm_max_ps(_mm_setzero_ps(), _mm_mul_ps(dot, _mm_set1_ps(s.inv_ba2))),
            );
            let dx = _mm_fnmadd_ps(_mm_set1_ps(s.ba[0]), h, pax);
            let dy = _mm_fnmadd_ps(_mm_set1_ps(s.ba[1]), h, pay);
            let dz = _mm_fnmadd_ps(_mm_set1_ps(s.ba[2]), h, paz);
            let dist = _mm_sqrt_ps(_mm_fmadd_ps(dz, dz, _mm_fmadd_ps(dy, dy, _mm_mul_ps(dx, dx))));
            let rad = _mm_fmadd_ps(_mm_set1_ps(s.rb - s.ra), h, _mm_set1_ps(s.ra));
            _mm_sub_ps(dist, rad)
        };
        let mut out = [0.0_f32; 4];
        if self.scene_kind == 0 {
            let mut d = sd_ellipsoid4(0.0, 1.24, 0.01, 0.40, 0.56, 0.26);
            d = _mm_min_ps(
                d,
                sd_ellipsoid4(0.0, 1.80, 0.02, 0.45 * self.chest_expand, 0.42, 0.27 * self.chest_expand),
            );
            let hd = sd_ellipsoid4(self.head_pivot[0], self.head_pivot[1] + 0.34, self.head_pivot[2] - 0.01, 0.22, 0.28, 0.24);
            d = _mm_min_ps(d, hd);
            d = _mm_min_ps(d, sd_segcap4(&self.r_arm[0]));
            d = _mm_min_ps(d, sd_segcap4(&self.r_arm[1]));
            d = _mm_min_ps(d, sd_segcap4(&self.l_arm[0]));
            d = _mm_min_ps(d, sd_segcap4(&self.l_arm[1]));
            _mm_storeu_ps(out.as_mut_ptr(), d);
            return out;
        }
        if self.scene_kind == 2 {
            let mut d = sd_ellipsoid4(0.0, 1.76, 0.0, 0.98, 0.52, 0.98);
            d = _mm_min_ps(d, sd_ellipsoid4(0.0, 2.38, 0.0, 0.62, 0.24, 0.62));
            d = _mm_min_ps(d, sd_ellipsoid4(1.79, 1.30, 1.12, 0.46, 0.16, 0.46));
            d = _mm_min_ps(d, sd_ellipsoid4(-2.12, 1.66, -1.12, 0.40, 0.48, 0.40));
            _mm_storeu_ps(out.as_mut_ptr(), d);
            for lane in 0..4usize {
                let p = pts[lane];
                let mut dl = out[lane];
                dl = dl.min(sd_tapered_capsule(p, [1.06, 1.70, 0.0], [2.10, 2.62, 0.0], 0.14, 0.07));
                dl = dl.min(sd_round_box([p[0], p[1] - 1.48, p[2] + 2.45], [2.50, 0.24, 0.04], 0.015));
                out[lane] = dl;
            }
            return out;
        }
        [
            self.map_shadow_ao(pts[0]),
            self.map_shadow_ao(pts[1]),
            self.map_shadow_ao(pts[2]),
            self.map_shadow_ao(pts[3]),
        ]
    }

    /// 3-tap exponential 4-wide ambient occlusion evaluation reusing `eval_shadow_ao_4wide`.
    #[inline]
    pub fn calc_ao_4wide(&self, pts: [[f32; 3]; 4], norms: [[f32; 3]; 4]) -> [f32; 4] {
        const TAPS: [(f32, f32); 3] = [(0.04, 0.50), (0.11, 0.32), (0.24, 0.18)];
        let mut occ = [0.0_f32; 4];
        for (h, w) in TAPS {
            let q = [
                add3(pts[0], mul3(norms[0], h)),
                add3(pts[1], mul3(norms[1], h)),
                add3(pts[2], mul3(norms[2], h)),
                add3(pts[3], mul3(norms[3], h)),
            ];
            let d = self.eval_shadow_ao_4wide(q);
            let inv_h = 1.0 / h;
            for i in 0..4usize {
                occ[i] += w * ((h - d[i]).max(0.0) * inv_h);
            }
        }
        let mut out = [1.0_f32; 4];
        for i in 0..4usize {
            if !(self.scene_kind == 2 && pts[i][2] < -2.2) {
                out[i] = (1.0 - occ[i]).clamp(0.28, 1.0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_implicit_eval_shadow_ao_4wide_matches_scalar_parity() {
        let pts = [
            [0.2, 1.3, 0.3],
            [-0.6, 1.8, 0.4],
            [1.1, 1.5, -0.2],
            [-1.2, 2.0, 0.8],
        ];
        for kind in [0u8, 1u8, 2u8] {
            let s = HfImplicitPrecomp::new(&HfImplicitPass {
                scene_kind: kind,
                time: 0.25,
                bound_center: [0.0, 1.5, 0.0],
                bound_radius: 4.0,
                hover_world: [0.0; 3],
                hover_vel: [0.0; 3],
                hover_strength: 0.0,
            });
            let v4 = s.eval_shadow_ao_4wide(pts);
            for i in 0..4usize {
                let sc = s.map_shadow_ao(pts[i]);
                assert!(
                    (v4[i] - sc).abs() < 1e-4,
                    "kind={} lane={} v4={} sc={}",
                    kind, i, v4[i], sc
                );
            }
        }
    }
}

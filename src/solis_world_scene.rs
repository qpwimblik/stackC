//! Solis Drift Ellipsoid Scene Composer (Hero Kart, Pilot, Rivals, Gates, Islands, Landmarks).

use std::f32::consts::PI;

use crate::ecstatica_engine::{add3, cross3, dir_basis, euler_basis, mix3, mul3, norm3, sub3, EllipsoidDesc, LanternLight, MaterialKind, HARMONY_GATES};
use crate::solis_world_types::{GameState, MOODS};

fn hero_kpt(kp: [f32; 3], kr: [f32; 3], ku: [f32; 3], kf: [f32; 3], lx: f32, ly: f32, lz: f32) -> [f32; 3] {
    add3(kp, add3(mul3(kr, lx), add3(mul3(ku, ly), mul3(kf, lz))))
}

fn add_hero_kart_ellipsoids(st: &mut GameState) {
    let soa = &mut st.soa;
    let kp = st.kart_pos;
    let kf = st.kart_fwd;
    let kr = st.kart_right;
    let ku = st.kart_up;
    let kart_basis = [kr, ku, kf];
    let k_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] { hero_kpt(kp, kr, ku, kf, lx, ly, lz) };
        // -------------------------------------------------------------------
        // A. Hero Evolved-Ecstatica Hover-Kart (`blend_group = 1`, `2` glass)
        // -------------------------------------------------------------------
        // Pearlescent ivory fuselage
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.02, 0.05),
            radii: [0.64, 0.33, 1.48],
            basis: kart_basis,
            color: [0.92, 0.89, 0.83],
            rough: 0.14,
            metal: 0.08,
            blend_k: 0.34,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: true,
            ..Default::default()
        });
        // Sleek aerodynamic nose prow & sculpted dark cockpit tub
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.06, 1.06),
            radii: [0.46, 0.24, 0.88],
            basis: dir_basis(add3(kf, mul3(ku, -0.06)), ku),
            color: [0.95, 0.92, 0.86],
            rough: 0.13,
            metal: 0.10,
            blend_k: 0.36,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.23, 0.12),
            radii: [0.36, 0.14, 0.56],
            basis: kart_basis,
            color: [0.16, 0.19, 0.23],
            rough: 0.42,
            metal: 0.18,
            blend_k: 0.16,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        // Warm brushed-copper trim spine & helm cowling
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.19, 0.84),
            radii: [0.22, 0.15, 0.72],
            basis: kart_basis,
            color: [0.80, 0.50, 0.26],
            rough: 0.20,
            metal: 0.58,
            blend_k: 0.22,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        // Dual collared hover-nacelles, intake rings, winglet fins & plasma cushions
        for &side in &[-1.0_f32, 1.0_f32] {
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.74, -0.04, -0.24),
                radii: [0.28, 0.24, 0.94],
                basis: dir_basis(add3(kf, mul3(kr, side * 0.08)), ku),
                color: [0.16, 0.36, 0.44],
                rough: 0.18,
                metal: 0.32,
                blend_k: 0.32,
                blend_group: 1,
                mat: MaterialKind::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            // Forward copper intake collar ring
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.78, -0.02, 0.56),
                radii: [0.24, 0.20, 0.18],
                basis: dir_basis(add3(kf, mul3(kr, side * 0.08)), ku),
                color: [0.82, 0.54, 0.30],
                rough: 0.22,
                metal: 0.65,
                blend_k: 0.16,
                blend_group: 1,
                mat: MaterialKind::CeramicHull,
                cast_shadow: false,
                ..Default::default()
            });
            // Dark recessed turbine intake core
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.78, -0.02, 0.64),
                radii: [0.16, 0.13, 0.10],
                basis: dir_basis(add3(kf, mul3(kr, side * 0.08)), ku),
                color: [0.06, 0.08, 0.10],
                rough: 0.78,
                metal: 0.10,
                blend_k: 0.06,
                blend_group: 0,
                mat: MaterialKind::CeramicHull,
                cast_shadow: false,
                ..Default::default()
            });
            // Brushed bronze pylon bridge
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.44, 0.0, -0.22),
                radii: [0.34, 0.14, 0.42],
                basis: kart_basis,
                color: [0.76, 0.56, 0.36],
                rough: 0.24,
                metal: 0.55,
                blend_k: 0.30,
                blend_group: 1,
                mat: MaterialKind::CeramicHull,
                cast_shadow: false,
                ..Default::default()
            });
            // Titanium-bronze converging-diverging nozzle bell + glowing inner ion core
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.74, -0.04, -1.20),
                radii: [0.24, 0.21, 0.16],
                basis: kart_basis,
                color: [0.36, 0.38, 0.42],
                rough: 0.24,
                metal: 0.82,
                blend_k: 0.10,
                blend_group: 1,
                mat: MaterialKind::CeramicHull,
                cast_shadow: false,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.74, -0.05, -1.32),
                radii: [0.14, 0.13, 0.12],
                basis: kart_basis,
                color: [0.85, 1.35, 1.75],
                rough: 0.08,
                emissive: 2.35 + st.harmony_pulse * 0.9 + st.aero_downforce * 0.25,
                blend_k: 0.06,
                blend_group: 0,
                mat: MaterialKind::PlasmaRing,
                cast_shadow: false,
                ..Default::default()
            });
            // Steering yoke handlebars visibly tilting with player steer
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.16, 0.38 + side * -st.kart_roll * 0.08, 0.22),
                radii: [0.11, 0.045, 0.045],
                basis: kart_basis,
                color: [0.78, 0.54, 0.30],
                rough: 0.24,
                metal: 0.65,
                blend_k: 0.08,
                blend_group: 1,
                mat: MaterialKind::CeramicHull,
                cast_shadow: false,
                ..Default::default()
            });
            // Subtle angled side winglet fin
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.88, 0.22, -0.68),
                radii: [0.07, 0.26, 0.38],
                basis: dir_basis(add3(kf, mul3(ku, 0.30)), add3(ku, mul3(kr, side * 0.45))),
                color: [0.92, 0.89, 0.82],
                rough: 0.15,
                metal: 0.12,
                blend_k: 0.18,
                blend_group: 1,
                mat: MaterialKind::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            // Glowing aqua hover-cushion plasma emitters modulated by live 4-corner load
            let side_load = if side < 0.0 {
                0.5 * (st.corner_load[0] + st.corner_load[2])
            } else {
                0.5 * (st.corner_load[1] + st.corner_load[3])
            };
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.74, -0.26, -0.26),
                radii: [0.24, 0.085, 0.64],
                basis: kart_basis,
                color: [0.34, 0.96, 1.15],
                rough: 0.12,
                emissive: 1.9 + side_load * 0.45 + st.harmony_pulse * 0.9 + st.landing_pulse * 0.8,
                blend_k: 0.10,
                blend_group: 0,
                mat: MaterialKind::PlasmaRing,
                cast_shadow: false,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.74, -0.05, -1.36),
                radii: [0.13, 0.10, 0.42],
                basis: kart_basis,
                color: [0.58, 0.96, 1.16],
                rough: 0.16,
                emissive: 1.85 + st.harmony_pulse * 0.9 + st.aero_downforce * 0.25,
                blend_k: 0.08,
                blend_group: 0,
                mat: MaterialKind::PlasmaRing,
                cast_shadow: false,
                ..Default::default()
            });
        }
        // Central dorsal stabilizer fin & recessed central exhaust shroud + nozzle core
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.44, -1.04),
            radii: [0.085, 0.44, 0.50],
            basis: dir_basis(add3(kf, mul3(ku, 0.42)), ku),
            color: [0.80, 0.50, 0.28],
            rough: 0.18,
            metal: 0.42,
            blend_k: 0.26,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.04, -1.28),
            radii: [0.25, 0.21, 0.20],
            basis: kart_basis,
            color: [0.34, 0.36, 0.40],
            rough: 0.24,
            metal: 0.82,
            blend_k: 0.12,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.04, -1.38),
            radii: [0.17, 0.15, 0.13],
            basis: kart_basis,
            color: [0.22, 0.24, 0.28],
            rough: 0.22,
            metal: 0.85,
            blend_k: 0.06,
            blend_group: 1,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        let rear_orb = k_pt(0.0, 0.04, -1.42);
        soa.push(EllipsoidDesc {
            center: rear_orb,
            radii: [0.14, 0.13, 0.18],
            basis: kart_basis,
            color: [1.55, 1.32, 0.86],
            rough: 0.08,
            emissive: 2.85 + st.harmony_pulse * 1.4,
            blend_k: 0.06,
            blend_group: 0,
            mat: MaterialKind::PlasmaRing,
            cast_shadow: false,
            ..Default::default()
        });
        st.lanterns.push(LanternLight {
            pos: k_pt(0.0, -0.04, -1.85),
            radius: 19.0,
            col: [1.38, 0.86, 0.42],
            intensity: 1.95 + st.harmony_pulse * 0.95 + if st.pad_boost_timer > 0.05 { 0.85 } else { 0.0 },
        });
        st.lanterns.push(LanternLight {
            pos: k_pt(0.0, -0.35, -0.2),
            radius: 15.0,
            col: [0.35, 0.95, 1.12],
            intensity: 1.45,
        });

        // Glass windscreen (`blend_group = 2`)
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.36, 0.46),
            radii: [0.42, 0.22, 0.48],
            basis: dir_basis(add3(kf, mul3(ku, 0.36)), ku),
            color: [0.36, 0.68, 0.78],
            rough: 0.045,
            metal: 0.14,
            sss: 0.55,
            blend_k: 0.18,
            blend_group: 2,
            mat: MaterialKind::GlassCanopy,
            cast_shadow: false,
            ..Default::default()
        });

}

fn add_pilot_ellipsoids(st: &mut GameState) {
    let soa = &mut st.soa;
    let kp = st.kart_pos;
    let kf = st.kart_fwd;
    let kr = st.kart_right;
    let ku = st.kart_up;
    let k_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] { hero_kpt(kp, kr, ku, kf, lx, ly, lz) };
        // -------------------------------------------------------------------
        // B. Detailed Ecstatica Pilot (`blend_group = 3`) & Flowing Verlet Scarf (`4`)
        // -------------------------------------------------------------------
        let lean_r = -st.kart_roll * 0.85;
        let p_up = norm3(add3(ku, mul3(kr, lean_r * 0.35)));
        let p_fwd = norm3(add3(kf, mul3(ku, 0.12)));
        let pilot_basis = dir_basis(p_fwd, p_up);
        let breath = (st.time * 1.9).sin() * 0.015;

        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.48, -0.18),
            radii: [0.27 + breath, 0.36, 0.23 + breath],
            basis: pilot_basis,
            color: [0.18, 0.42, 0.48],
            rough: 0.58,
            sss: 0.24,
            blend_k: 0.22,
            blend_group: 3,
            mat: MaterialKind::SilkCloth,
            cast_shadow: true,
            ..Default::default()
        });
        // Warm terracotta jacket collar + leather shoulder harness straps
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.74, -0.16),
            radii: [0.18, 0.09, 0.17],
            basis: pilot_basis,
            color: [0.68, 0.34, 0.24],
            rough: 0.54,
            blend_k: 0.14,
            blend_group: 3,
            mat: MaterialKind::SilkCloth,
            cast_shadow: false,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 0.86, -0.14),
            radii: [0.10, 0.12, 0.10],
            basis: pilot_basis,
            color: [0.82, 0.62, 0.49],
            rough: 0.42,
            sss: 0.75,
            blend_k: 0.14,
            blend_group: 3,
            mat: MaterialKind::SkinSss,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 1.03, -0.10),
            radii: [0.17, 0.20, 0.18],
            basis: pilot_basis,
            color: [0.84, 0.64, 0.50],
            rough: 0.38,
            sss: 0.82,
            blend_k: 0.15,
            blend_group: 3,
            mat: MaterialKind::SkinSss,
            cast_shadow: true,
            ..Default::default()
        });
        // Sculpted auburn-chestnut hair crown, swept side-locks, bangs, open aviator goggles & hair tie
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 1.11, -0.14),
            radii: [0.21, 0.21, 0.23],
            basis: pilot_basis,
            color: [0.30, 0.14, 0.08],
            rough: 0.28,
            sss: 0.38,
            blend_k: 0.15,
            blend_group: 3,
            mat: MaterialKind::HairAniso,
            cast_shadow: true,
            ..Default::default()
        });
        for &side in &[-1.0_f32, 1.0_f32] {
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.15, 1.03, -0.05),
                radii: [0.075, 0.16, 0.11],
                basis: dir_basis(add3(p_fwd, mul3(ku, -0.22)), p_up),
                color: [0.34, 0.16, 0.09],
                rough: 0.28,
                sss: 0.35,
                blend_k: 0.11,
                blend_group: 3,
                mat: MaterialKind::HairAniso,
                cast_shadow: false,
                ..Default::default()
            });
        }
        soa.push(EllipsoidDesc {
            center: k_pt(0.02, 1.15, 0.03),
            radii: [0.15, 0.075, 0.12],
            basis: dir_basis(add3(p_fwd, mul3(ku, 0.25)), p_up),
            color: [0.38, 0.19, 0.10],
            rough: 0.28,
            sss: 0.36,
            blend_k: 0.10,
            blend_group: 3,
            mat: MaterialKind::HairAniso,
            cast_shadow: false,
            ..Default::default()
        });
        // Brow aviator headband + twin brass & teal-glass goggles
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 1.16, -0.11),
            radii: [0.195, 0.042, 0.195],
            basis: pilot_basis,
            color: [0.22, 0.24, 0.28],
            rough: 0.36,
            metal: 0.45,
            blend_k: 0.05,
            blend_group: 3,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        for &side in &[-1.0_f32, 1.0_f32] {
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.072, 1.17, 0.065),
                radii: [0.054, 0.042, 0.045],
                basis: pilot_basis,
                color: [0.46, 0.78, 0.88],
                rough: 0.07,
                metal: 0.68,
                blend_k: 0.04,
                blend_group: 3,
                mat: MaterialKind::CeramicHull,
                cast_shadow: false,
                ..Default::default()
            });
        }
        // Ornate teal-gold hair clasp at occiput anchoring ponytail
        soa.push(EllipsoidDesc {
            center: k_pt(0.0, 1.07, -0.27),
            radii: [0.068, 0.068, 0.052],
            basis: pilot_basis,
            color: [0.30, 0.78, 0.86],
            rough: 0.22,
            metal: 0.55,
            blend_k: 0.04,
            blend_group: 3,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        for &side in &[-1.0_f32, 1.0_f32] {
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.26, 0.64, -0.06),
                radii: [0.11, 0.11, 0.22],
                basis: dir_basis(add3(kf, mul3(kr, -side * 0.32)), ku),
                color: [0.20, 0.44, 0.50],
                rough: 0.56,
                blend_k: 0.16,
                blend_group: 3,
                mat: MaterialKind::SilkCloth,
                cast_shadow: true,
                ..Default::default()
            });
            // Dark touring gloves gripping helm
            soa.push(EllipsoidDesc {
                center: k_pt(side * 0.18, 0.50, 0.18),
                radii: [0.08, 0.08, 0.18],
                basis: dir_basis(add3(kf, mul3(ku, -0.25)), ku),
                color: [0.44, 0.30, 0.22],
                rough: 0.44,
                blend_k: 0.13,
                blend_group: 3,
                mat: MaterialKind::SilkCloth,
                cast_shadow: false,
                ..Default::default()
            });
        }

        // Compact tucked collar ribbon tails (3 segments)
        for i in 0..3 {
            let p0 = st.scarf_pts[i];
            let p_dir = sub3(st.scarf_pts[i + 1], p0);
            let taper = 1.0 - (i as f32) * 0.12;
            soa.push(EllipsoidDesc {
                center: p0,
                radii: [0.10 * taper, 0.055 * taper, 0.16],
                basis: dir_basis(p_dir, [0.0, 1.0, 0.0]),
                color: mix3([0.90, 0.38, 0.28], [0.95, 0.68, 0.36], (i as f32) / 2.0),
                rough: 0.48,
                sss: 0.90,
                blend_k: 0.20,
                blend_group: 4,
                mat: MaterialKind::SilkCloth,
                cast_shadow: true,
                ..Default::default()
            });
        }
        // Main 7-segment sunlit auburn Verlet ponytail (`MaterialKind::HairAniso`, `blend_group = 5`)
        for i in 0..7 {
            let a = st.ponytail_main[i];
            let b = st.ponytail_main[i + 1];
            let mid = mul3(add3(a, b), 0.5);
            let u = (i as f32) / 6.0;
            let taper = (1.0 - u * 0.52).max(0.32);
            let swell = 1.0 + (u * PI).sin() * 0.24;
            soa.push(EllipsoidDesc {
                center: mid,
                radii: [0.105 * taper * swell, 0.088 * taper * swell, 0.145],
                basis: dir_basis(sub3(b, a), [0.0, 1.0, 0.0]),
                color: mix3([0.24, 0.11, 0.07], [0.48, 0.24, 0.13], u),
                rough: 0.28,
                sss: 0.38,
                blend_k: 0.18,
                blend_group: 5,
                mat: MaterialKind::HairAniso,
                cast_shadow: true,
                ..Default::default()
            });
        }
        // Left & right wispy wind-flutter hair sub-strands (`blend_group = 0` avoids small-body smin cost)
        for i in 0..4 {
            let u = (i as f32) / 3.0;
            let taper = (1.0 - u * 0.58).max(0.28);
            let al = st.ponytail_sub_l[i];
            let bl = st.ponytail_sub_l[i + 1];
            soa.push(EllipsoidDesc {
                center: mul3(add3(al, bl), 0.5),
                radii: [0.048 * taper, 0.042 * taper, 0.13],
                basis: dir_basis(sub3(bl, al), [0.0, 1.0, 0.0]),
                color: mix3([0.28, 0.13, 0.08], [0.52, 0.26, 0.14], u),
                rough: 0.28,
                sss: 0.42,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::HairAniso,
                cast_shadow: false,
                ..Default::default()
            });
            let ar = st.ponytail_sub_r[i];
            let br = st.ponytail_sub_r[i + 1];
            soa.push(EllipsoidDesc {
                center: mul3(add3(ar, br), 0.5),
                radii: [0.048 * taper, 0.042 * taper, 0.13],
                basis: dir_basis(sub3(br, ar), [0.0, 1.0, 0.0]),
                color: mix3([0.28, 0.13, 0.08], [0.52, 0.26, 0.14], u),
                rough: 0.28,
                sss: 0.42,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::HairAniso,
                cast_shadow: false,
                ..Default::default()
            });
        }
        st.player_ellip_end = soa.count;
}

fn add_rivals_ellipsoids(st: &mut GameState) {
    let soa = &mut st.soa;
        // -------------------------------------------------------------------
        // B2. 3 Real 6-DOF Companion Riviera Hover-Gliders Ahead on Circuit
        // -------------------------------------------------------------------
        for ri in 0..3 {
            let rv = &st.rivals[ri];
            let cgrp = (6 + ri) as u16;
            let cp = rv.pos;
            let cf = rv.fwd;
            let cr = rv.right;
            let cu = rv.up;
            let cbasis = [cr, cu, cf];
            let c_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
                add3(cp, add3(mul3(cr, lx), add3(mul3(cu, ly), mul3(cf, lz))))
            };
            // Sculpted hull + nose prow
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.02, 0.05),
                radii: [0.60, 0.30, 1.44],
                basis: cbasis,
                color: rv.hull_col,
                rough: 0.14,
                metal: 0.18,
                blend_k: 0.32,
                blend_group: cgrp,
                mat: MaterialKind::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.06, 1.02),
                radii: [0.42, 0.21, 0.82],
                basis: dir_basis(add3(cf, mul3(cu, -0.05)), cu),
                color: [0.94, 0.91, 0.85],
                rough: 0.13,
                metal: 0.14,
                blend_k: 0.30,
                blend_group: cgrp,
                mat: MaterialKind::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            // Twin hover pods + ground cushion glow
            for &side in &[-1.0_f32, 1.0_f32] {
                soa.push(EllipsoidDesc {
                    center: c_pt(side * 0.68, -0.04, -0.22),
                    radii: [0.25, 0.21, 0.88],
                    basis: cbasis,
                    color: [0.92, 0.90, 0.86],
                    rough: 0.16,
                    metal: 0.24,
                    blend_k: 0.26,
                    blend_group: cgrp,
                    mat: MaterialKind::CeramicHull,
                    cast_shadow: true,
                    ..Default::default()
                });
                let s_load = if side < 0.0 {
                    0.5 * (rv.corner_load[0] + rv.corner_load[2])
                } else {
                    0.5 * (rv.corner_load[1] + rv.corner_load[3])
                };
                soa.push(EllipsoidDesc {
                    center: c_pt(side * 0.68, -0.23, -0.24),
                    radii: [0.22, 0.075, 0.56],
                    basis: cbasis,
                    color: rv.accent_col,
                    rough: 0.12,
                    emissive: 1.7 + s_load * 0.4,
                    blend_k: 0.08,
                    blend_group: 0,
                    mat: MaterialKind::PlasmaRing,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
            // Dorsal fin & windscreen
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.40, -0.96),
                radii: [0.075, 0.38, 0.44],
                basis: dir_basis(add3(cf, mul3(cu, 0.40)), cu),
                color: rv.accent_col,
                rough: 0.18,
                metal: 0.42,
                blend_k: 0.22,
                blend_group: cgrp,
                mat: MaterialKind::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.34, 0.42),
                radii: [0.38, 0.18, 0.44],
                basis: dir_basis(add3(cf, mul3(cu, 0.34)), cu),
                color: [0.36, 0.68, 0.78],
                rough: 0.05,
                metal: 0.14,
                sss: 0.50,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::GlassCanopy,
                cast_shadow: false,
                ..Default::default()
            });
            // Leaning rival pilot: torso, helmet, visor & arms + 4-segment Verlet scarf
            let r_pup = norm3(add3(cu, mul3(cr, -rv.roll * 0.30)));
            let p_b = dir_basis(cf, r_pup);
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.48, -0.16),
                radii: [0.24, 0.32, 0.20],
                basis: p_b,
                color: [0.92, 0.88, 0.78],
                rough: 0.50,
                blend_k: 0.18,
                blend_group: cgrp,
                mat: MaterialKind::SilkCloth,
                cast_shadow: true,
                ..Default::default()
            });
            let rival_hair_col = [
                [0.12_f32, 0.13, 0.19],
                [0.66, 0.48, 0.22],
                [0.54, 0.18, 0.12],
            ][ri % 3];
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.96, -0.10),
                radii: [0.17, 0.18, 0.18],
                basis: p_b,
                color: rival_hair_col,
                rough: 0.28,
                sss: 0.35,
                blend_k: 0.12,
                blend_group: cgrp,
                mat: MaterialKind::HairAniso,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: c_pt(0.0, 0.95, 0.04),
                radii: [0.11, 0.055, 0.08],
                basis: p_b,
                color: [0.14, 0.22, 0.30],
                rough: 0.08,
                metal: 0.65,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::GlassCanopy,
                cast_shadow: false,
                ..Default::default()
            });
            for s_i in 0..4 {
                let sp = rv.scarf_pts[s_i];
                let sd_dir = if s_i + 1 < 4 {
                    sub3(rv.scarf_pts[s_i + 1], sp)
                } else {
                    sub3(sp, rv.scarf_pts[s_i - 1])
                };
                let t_r = 1.0 - (s_i as f32) * 0.16;
                soa.push(EllipsoidDesc {
                    center: sp,
                    radii: [0.082 * t_r, 0.068 * t_r, 0.15],
                    basis: dir_basis(sd_dir, [0.0, 1.0, 0.0]),
                    color: rival_hair_col,
                    rough: 0.28,
                    sss: 0.38,
                    blend_k: 0.0,
                    blend_group: 0,
                    mat: MaterialKind::HairAniso,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
        }

}

fn add_static_gates_ellipsoids(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let soa = &mut st.soa;
        // -------------------------------------------------------------------
        // C. 18 Architectural Sanctuary Torii Gates & Lagoon Bridge Piers
        // -------------------------------------------------------------------
        for g in 0..HARMONY_GATES {
            let gs = ((g as f32) + 0.55) / (HARMONY_GATES as f32);
            let (gn, _) = st.track.sample(gs);
            let grp = (10 + g) as u16;
            let g_basis = [gn.right, gn.up, gn.fwd];
            let pillar_off = gn.half_w + 0.52;
            for &side in &[-1.0_f32, 1.0_f32] {
                let ped = add3(gn.pos, add3(mul3(gn.right, side * pillar_off), mul3(gn.up, 0.12)));
                soa.push(EllipsoidDesc {
                    center: ped,
                    radii: [0.68, 0.52, 0.72],
                    basis: g_basis,
                    color: [0.50, 0.46, 0.40],
                    rough: 0.72,
                    blend_k: 0.40,
                    blend_group: grp,
                    mat: MaterialKind::TerraceStone,
                    cast_shadow: true,
                    ..Default::default()
                });
                let bp = add3(gn.pos, add3(mul3(gn.right, side * pillar_off), mul3(gn.up, 2.35)));
                soa.push(EllipsoidDesc {
                    center: bp,
                    radii: [0.42, 2.55, 0.44],
                    basis: g_basis,
                    color: [0.74, 0.69, 0.61],
                    rough: 0.58,
                    blend_k: 0.48,
                    blend_group: grp,
                    mat: MaterialKind::TerraceStone,
                    cast_shadow: true,
                    ..Default::default()
                });
            }
            let arch_p = add3(gn.pos, mul3(gn.up, 4.95));
            soa.push(EllipsoidDesc {
                center: arch_p,
                radii: [pillar_off + 0.95, 0.42, 0.54],
                basis: g_basis,
                color: [0.76, 0.71, 0.63],
                rough: 0.54,
                blend_k: 0.52,
                blend_group: grp,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: add3(gn.pos, mul3(gn.up, 5.42)),
                radii: [pillar_off + 1.35, 0.24, 0.62],
                basis: g_basis,
                color: [0.76, 0.22, 0.16],
                rough: 0.30,
                metal: 0.28,
                blend_k: 0.16,
                blend_group: grp,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            let orb_p = add3(gn.pos, mul3(gn.up, 4.22));
            soa.push(EllipsoidDesc {
                center: orb_p,
                radii: [0.44, 0.54, 0.44],
                basis: g_basis,
                color: mood.lantern_col,
                rough: 0.12,
                emissive: 2.9,
                blend_k: 0.10,
                blend_group: 0,
                mat: MaterialKind::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
            if gn.pos[1] > 3.9 {
                let pier_h = (gn.pos[1] * 0.55).max(1.8);
                soa.push(EllipsoidDesc {
                    center: [gn.pos[0], gn.pos[1] - pier_h - 0.55, gn.pos[2]],
                    radii: [1.45, pier_h + 0.6, 1.45],
                    basis: [gn.right, [0.0, 1.0, 0.0], gn.fwd],
                    color: [0.54, 0.51, 0.46],
                    rough: 0.74,
                    blend_k: 0.20,
                    blend_group: 0,
                    mat: MaterialKind::TerraceStone,
                    cast_shadow: true,
                    ..Default::default()
                });
            }
            st.static_lanterns.push(LanternLight {
                pos: orb_p,
                radius: 26.0,
                col: mood.lantern_col,
                intensity: 1.85,
            });
        }
}

fn add_dynamic_gate_crystals(st: &mut GameState) {
    let soa = &mut st.soa;
    for g in 0..HARMONY_GATES {
        if (st.ring_collected_mask & (1u32 << (g as u32))) == 0 {
            let gs = ((g as f32) + 0.55) / (HARMONY_GATES as f32);
            let (gn, _) = st.track.sample(gs);
            let ring_p = add3(gn.pos, mul3(gn.up, 1.42));
            let bob = (st.time * 2.4 + (g as f32) * 0.7).sin() * 0.12;
            let spin = st.time * 1.6 + (g as f32) * 0.8;
            let center_p = add3(ring_p, mul3(gn.up, bob));
            let r_col = if st.mood_idx == 3 { [0.36, 1.08, 1.22] } else { [1.22, 0.96, 0.42] };
            soa.push(EllipsoidDesc {
                center: center_p,
                radii: [0.22, 0.44, 0.22],
                basis: euler_basis(spin, 0.0, 0.0),
                color: r_col,
                rough: 0.10,
                emissive: 1.95,
                blend_k: 0.08,
                blend_group: 0,
                mat: MaterialKind::PlasmaRing,
                cast_shadow: false,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: center_p,
                radii: [0.56, 0.075, 0.56],
                basis: euler_basis(spin * 0.5, 0.18, 0.12),
                color: if st.mood_idx == 3 { [0.58, 1.18, 1.28] } else { [0.46, 0.96, 1.14] },
                rough: 0.10,
                emissive: 1.65,
                blend_k: 0.06,
                blend_group: 0,
                mat: MaterialKind::PlasmaRing,
                cast_shadow: false,
                ..Default::default()
            });
        }
    }
}

fn add_islands_and_stanchions_ellipsoids(st: &mut GameState) {
    let soa = &mut st.soa;
        // -------------------------------------------------------------------
        // D. Terraced Sanctuary Islands, Groves & Coastal Headland Lighthouse
        // -------------------------------------------------------------------
        struct IslandSpec {
            pos: [f32; 3],
            rad: f32,
            has_sakura: bool,
            trees: usize,
        }
        let islands = [
            IslandSpec { pos: [68.0, 1.4, 72.0], rad: 15.0, has_sakura: true, trees: 3 },
            IslandSpec { pos: [12.0, 1.8, 86.0], rad: 13.5, has_sakura: false, trees: 3 },
            IslandSpec { pos: [146.0, 2.8, 12.0], rad: 18.0, has_sakura: true, trees: 3 },
            IslandSpec { pos: [12.0, 1.5, 16.0], rad: 12.5, has_sakura: false, trees: 2 },
            IslandSpec { pos: [-112.0, 2.0, 114.0], rad: 14.5, has_sakura: true, trees: 3 },
            IslandSpec { pos: [-52.0, 1.7, 108.0], rad: 12.5, has_sakura: false, trees: 2 },
            IslandSpec { pos: [-140.0, 2.5, -10.0], rad: 16.0, has_sakura: true, trees: 3 },
            IslandSpec { pos: [-42.0, 2.8, -118.0], rad: 18.0, has_sakura: false, trees: 3 },
            IslandSpec { pos: [-104.0, 2.4, -120.0], rad: 14.5, has_sakura: true, trees: 3 },
            IslandSpec { pos: [112.0, 2.2, 76.0], rad: 13.0, has_sakura: false, trees: 2 },
            IslandSpec { pos: [226.0, 3.2, 64.0], rad: 18.0, has_sakura: true, trees: 3 },
            IslandSpec { pos: [-212.0, 2.9, 68.0], rad: 17.5, has_sakura: false, trees: 3 },
        ];

        for (ii, isl) in islands.iter().enumerate() {
            let igrp = (30 + ii) as u16;
            let base_y = isl.pos[1];
            soa.push(EllipsoidDesc {
                center: [isl.pos[0], base_y - 1.4, isl.pos[2]],
                radii: [isl.rad, 3.4, isl.rad * 0.88],
                basis: euler_basis((ii as f32) * 0.9, 0.0, 0.0),
                color: [0.42, 0.52, 0.36],
                rough: 0.72,
                blend_k: 1.6,
                blend_group: igrp,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: [isl.pos[0] + 1.8, base_y + 1.1, isl.pos[2] - 1.2],
                radii: [isl.rad * 0.62, 2.2, isl.rad * 0.56],
                basis: euler_basis((ii as f32) * 1.4, 0.0, 0.0),
                color: [0.30, 0.50, 0.34],
                rough: 0.68,
                sss: 0.16,
                blend_k: 1.35,
                blend_group: igrp,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });

            for ti in 0..isl.trees {
                let ang = (ti as f32) * 2.1 + (ii as f32) * 0.7;
                let dist = isl.rad * 0.36;
                let tx = isl.pos[0] + ang.cos() * dist;
                let tz = isl.pos[2] + ang.sin() * dist;
                let ty = base_y + 2.4;
                let tgrp = (50 + ii * 4 + ti) as u16;

                soa.push(EllipsoidDesc {
                    center: [tx, ty + 1.6, tz],
                    radii: [0.45, 2.4, 0.45],
                    basis: euler_basis(ang, 0.04, 0.0),
                    color: [0.38, 0.27, 0.20],
                    rough: 0.80,
                    blend_k: 0.48,
                    blend_group: tgrp,
                    mat: MaterialKind::TerraceStone,
                    cast_shadow: true,
                    ..Default::default()
                });

                if isl.has_sakura && (ti % 2 == 0) {
                    soa.push(EllipsoidDesc {
                        center: [tx, ty + 4.4, tz],
                        radii: [2.8, 1.9, 2.6],
                        basis: euler_basis(ang, 0.0, 0.0),
                        color: [0.92, 0.58, 0.68],
                        rough: 0.58,
                        sss: 1.15,
                        blend_k: 1.05,
                        blend_group: tgrp,
                        mat: MaterialKind::FoliageSss,
                        cast_shadow: true,
                        ..Default::default()
                    });
                    soa.push(EllipsoidDesc {
                        center: [tx + 1.4, ty + 3.8, tz - 0.9],
                        radii: [2.0, 1.4, 1.9],
                        basis: euler_basis(ang + 0.8, 0.0, 0.0),
                        color: [0.95, 0.70, 0.78],
                        rough: 0.58,
                        sss: 1.15,
                        blend_k: 0.95,
                        blend_group: tgrp,
                        mat: MaterialKind::FoliageSss,
                        cast_shadow: true,
                        ..Default::default()
                    });
                } else {
                    soa.push(EllipsoidDesc {
                        center: [tx, ty + 4.2, tz],
                        radii: [1.85, 2.8, 1.85],
                        basis: euler_basis(ang, 0.0, 0.0),
                        color: [0.16, 0.42, 0.28],
                        rough: 0.62,
                        sss: 0.78,
                        blend_k: 0.88,
                        blend_group: tgrp,
                        mat: MaterialKind::FoliageSss,
                        cast_shadow: true,
                        ..Default::default()
                    });
                    soa.push(EllipsoidDesc {
                        center: [tx, ty + 6.4, tz],
                        radii: [1.25, 2.2, 1.25],
                        basis: euler_basis(ang + 0.4, 0.0, 0.0),
                        color: [0.22, 0.48, 0.32],
                        rough: 0.58,
                        sss: 0.88,
                        blend_k: 0.82,
                        blend_group: tgrp,
                        mat: MaterialKind::FoliageSss,
                        cast_shadow: true,
                        ..Default::default()
                    });
                }
            }
        }

        // Wet basalt tide-line boulders & coastal shoreline wet rocks around lagoon islands
        for (ii, isl) in islands.iter().enumerate() {
            let bang = (ii as f32) * 1.9 + 0.6;
            soa.push(EllipsoidDesc {
                center: [isl.pos[0] + bang.cos() * (isl.rad * 0.72), 0.38, isl.pos[2] + bang.sin() * (isl.rad * 0.64)],
                radii: [2.6, 1.35, 2.1],
                basis: euler_basis(bang, 0.08, 0.05),
                color: [0.34, 0.35, 0.33],
                rough: 0.62,
                blend_k: 0.6,
                blend_group: (30 + ii) as u16,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            let rang = bang + 2.3;
            soa.push(EllipsoidDesc {
                center: [isl.pos[0] + rang.cos() * (isl.rad * 0.86), 0.32, isl.pos[2] + rang.sin() * (isl.rad * 0.78)],
                radii: [1.85, 0.88, 1.45],
                basis: euler_basis(rang, 0.06, -0.04),
                color: [0.22, 0.24, 0.25],
                rough: 0.26,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::TerraceStone,
                cast_shadow: false,
                ..Default::default()
            });
        }

        // Architectural brushed-bronze viaduct bridge guardrail stanchions on high elevated spans
        let mut stanchions = 0usize;
        for step_idx in (6..st.track.nodes.len()).step_by(12) {
            if stanchions >= 16 {
                break;
            }
            let gn = &st.track.nodes[step_idx];
            if gn.pos[1] < 11.5 {
                continue;
            }
            let edge = gn.half_w + 0.36;
            let basis = [gn.right, gn.up, gn.fwd];
            for &side in &[-1.0_f32, 1.0_f32] {
                let p_post = add3(gn.pos, add3(mul3(gn.right, side * edge), mul3(gn.up, 0.62)));
                soa.push(EllipsoidDesc {
                    center: p_post,
                    radii: [0.12, 0.58, 0.12],
                    basis,
                    color: [0.68, 0.52, 0.34],
                    rough: 0.26,
                    metal: 0.62,
                    blend_k: 0.0,
                    blend_group: 0,
                    mat: MaterialKind::CeramicHull,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
            stanchions += 1;
        }
}

fn add_static_lighthouse_ellipsoids(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let soa = &mut st.soa;
        // Striped Coastal Sanctuary Lighthouse on island #2 ([146, 4.4, 12]) visible across lagoon
        let lx = 146.0_f32;
        let lz = 12.0_f32;
        let ly = 4.4_f32;
        soa.push(EllipsoidDesc {
            center: [lx, ly + 4.5, lz],
            radii: [2.4, 5.5, 2.4],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.90, 0.87, 0.81],
            rough: 0.48,
            blend_k: 0.45,
            blend_group: 88,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [lx, ly + 5.2, lz],
            radii: [2.48, 1.35, 2.48],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.74, 0.34, 0.24],
            rough: 0.46,
            blend_k: 0.30,
            blend_group: 88,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [lx, ly + 9.2, lz],
            radii: [2.8, 0.65, 2.8],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.68, 0.32, 0.22],
            rough: 0.40,
            blend_k: 0.35,
            blend_group: 88,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [lx, ly + 10.6, lz],
            radii: [1.5, 1.5, 1.5],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: mood.lantern_col,
            rough: 0.12,
            emissive: 4.5,
            blend_k: 0.1,
            blend_group: 0,
            mat: MaterialKind::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });
}

fn add_dynamic_lighthouse_beacon_boats_gulls(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let soa = &mut st.soa;
        let lx = 146.0_f32;
        let lz = 12.0_f32;
        let ly = 4.4_f32;
        // Rotating Lighthouse Beacon Beam (3 aligned glow ellipsoids sweeping lagoon)
        let b_ang = st.time * 0.65;
        let b_dir = [b_ang.cos(), -0.05, b_ang.sin()];
        let b_basis = dir_basis(b_dir, [0.0, 1.0, 0.0]);
        for bi in 0..3 {
            let dist = 4.2 + (bi as f32) * 5.2;
            soa.push(EllipsoidDesc {
                center: [lx + b_dir[0] * dist, ly + 10.6 + b_dir[1] * dist, lz + b_dir[2] * dist],
                radii: [0.55 + (bi as f32) * 0.35, 0.42 + (bi as f32) * 0.24, 3.2 + (bi as f32) * 1.4],
                basis: b_basis,
                color: mood.lantern_col,
                rough: 0.15,
                emissive: 1.85 - (bi as f32) * 0.48,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
        }

        // 4 Moored Coastal Sailboats gently bobbing on lagoon (`blend_group = 95..98`)
        let skiffs = [
            ([42.0_f32, 46.0], 0.65_f32),
            ([98.0, 38.0], -0.45),
            ([-26.0, 82.0], 1.15),
            ([16.0, -48.0], -1.05),
        ];
        for (si, &(xz, yaw)) in skiffs.iter().enumerate() {
            let bob = (st.time * 1.4 + (si as f32) * 1.8).sin() * 0.08;
            let roll = (st.time * 1.1 + (si as f32) * 1.3).cos() * 0.06;
            let sgrp = (95 + si) as u16;
            let sb = euler_basis(yaw, 0.02, roll);
            let sail_b = euler_basis(yaw + 0.18 + (st.time * 0.9 + (si as f32)).sin() * 0.06, 0.04, roll * 1.2);
            soa.push(EllipsoidDesc {
                center: [xz[0], 0.24 + bob, xz[1]],
                radii: [0.85, 0.45, 2.35],
                basis: sb,
                color: [0.58, 0.38, 0.24],
                rough: 0.56,
                blend_k: 0.25,
                blend_group: sgrp,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            // Mast
            soa.push(EllipsoidDesc {
                center: [xz[0], 2.15 + bob, xz[1]],
                radii: [0.09, 1.85, 0.09],
                basis: sb,
                color: [0.46, 0.31, 0.18],
                rough: 0.52,
                blend_k: 0.08,
                blend_group: sgrp,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            // Billowing silk mainsail
            soa.push(EllipsoidDesc {
                center: [xz[0] + sb[2][0] * 0.38, 2.32 + bob, xz[1] + sb[2][2] * 0.38],
                radii: [0.16, 1.35, 0.92],
                basis: sail_b,
                color: [0.96, 0.93, 0.87],
                rough: 0.44,
                sss: 0.95,
                blend_k: 0.14,
                blend_group: sgrp,
                mat: MaterialKind::SilkCloth,
                cast_shadow: true,
                ..Default::default()
            });
        }

        // 8 Soaring Coastal Seabirds circling smoothly over lagoon (`blend_group = 0`)
        for gi in 0..8 {
            let fg = gi as f32;
            let orbit_r = 38.0 + (fg * 1.7).sin() * 24.0 + fg * 7.5;
            let theta = st.time * (0.24 + fg * 0.022) + fg * 1.05;
            let gy = 10.5 + fg * 1.2 + (st.time * 1.3 + fg).sin() * 0.85;
            let gx = theta.cos() * orbit_r;
            let gz = theta.sin() * orbit_r;
            let fwd_g = norm3([-theta.sin(), 0.0, theta.cos()]);
            let flap = (st.time * 5.8 + fg * 1.7).sin() * 0.32;
            let rgt_g = norm3(cross3([0.0, 1.0, 0.0], fwd_g));
            for &side in &[-1.0_f32, 1.0_f32] {
                let w_basis = dir_basis(fwd_g, norm3(add3([0.0, 1.0, 0.0], mul3(rgt_g, side * flap))));
                soa.push(EllipsoidDesc {
                    center: [gx + rgt_g[0] * side * 0.38, gy + flap * 0.12, gz + rgt_g[2] * side * 0.38],
                    radii: [0.46, 0.06, 0.14],
                    basis: w_basis,
                    color: [0.95, 0.96, 0.98],
                    rough: 0.42,
                    sss: 0.65,
                    blend_k: 0.0,
                    blend_group: 0,
                    mat: MaterialKind::SilkCloth,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
        }

}

fn add_static_landmarks_1_to_4(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let soa = &mut st.soa;
        // E. Scenic Riviera Sanctuary Landmarks (Pagoda, Waterfall, Windmill, Sea-Arch, Buoys)
        // -------------------------------------------------------------------
        // 1. Vermilion Sanctuary Pagoda Pavilion on Island #0 ([66.5, 3.6, 70.5])
        let (px0, py0, pz0) = (66.5_f32, 3.6_f32, 70.5_f32);
        soa.push(EllipsoidDesc {
            center: [px0, py0, pz0],
            radii: [4.6, 1.0, 4.6],
            basis: euler_basis(0.3, 0.0, 0.0),
            color: [0.68, 0.64, 0.58],
            rough: 0.68,
            blend_k: 0.35,
            blend_group: 90,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [px0, py0 + 2.8, pz0],
            radii: [2.3, 3.0, 2.3],
            basis: euler_basis(0.3, 0.0, 0.0),
            color: [0.92, 0.89, 0.84],
            rough: 0.48,
            blend_k: 0.25,
            blend_group: 90,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        for tier in 0..3 {
            let ft = tier as f32;
            let rad = 4.4 - ft * 0.95;
            soa.push(EllipsoidDesc {
                center: [px0, py0 + 2.0 + ft * 1.9, pz0],
                radii: [rad, 0.42, rad],
                basis: euler_basis(0.3 + ft * 0.25, 0.0, 0.0),
                color: [0.76, 0.22, 0.16],
                rough: 0.32,
                metal: 0.25,
                blend_k: 0.20,
                blend_group: 90,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
        }
        soa.push(EllipsoidDesc {
            center: [px0, py0 + 7.2, pz0],
            radii: [0.35, 1.5, 0.35],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.88, 0.68, 0.28],
            rough: 0.18,
            metal: 0.85,
            blend_k: 0.08,
            blend_group: 90,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [px0, py0 + 8.9, pz0],
            radii: [0.46, 0.56, 0.46],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: mood.lantern_col,
            rough: 0.12,
            emissive: 3.4,
            blend_k: 0.0,
            blend_group: 0,
            mat: MaterialKind::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });

        // 2. Cascading Coastal Waterfall Cliff on Island #9 ([106.0, .., 82.0])
        let (wx0, wz0) = (106.0_f32, 82.0_f32);
        soa.push(EllipsoidDesc {
            center: [wx0 + 2.4, 6.2, wz0 - 2.0],
            radii: [5.4, 6.8, 5.2],
            basis: euler_basis(-0.6, 0.05, 0.0),
            color: [0.36, 0.38, 0.36],
            rough: 0.76,
            blend_k: 0.9,
            blend_group: 91,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [wx0 + 0.5, 11.4, wz0 - 0.8],
            radii: [3.6, 4.2, 3.6],
            basis: euler_basis(-0.4, 0.0, 0.0),
            color: [0.40, 0.44, 0.38],
            rough: 0.74,
            blend_k: 0.8,
            blend_group: 91,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });

        // 3. Coastal Sanctuary Windmill tower on Island #1 ([12.0, 4.2, 86.0])
        let (mx0, my0, mz0) = (12.0_f32, 4.2_f32, 86.0_f32);
        soa.push(EllipsoidDesc {
            center: [mx0, my0 + 3.2, mz0],
            radii: [2.1, 4.4, 2.1],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.90, 0.87, 0.80],
            rough: 0.50,
            blend_k: 0.35,
            blend_group: 92,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [mx0, my0 + 7.5, mz0],
            radii: [2.3, 1.4, 2.3],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.28, 0.46, 0.44],
            rough: 0.34,
            metal: 0.55,
            blend_k: 0.20,
            blend_group: 92,
            mat: MaterialKind::CeramicHull,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [mx0, my0 + 6.6, mz0 + 2.3],
            radii: [0.48, 0.48, 0.55],
            basis: euler_basis(0.0, 0.0, 0.0),
            color: [0.56, 0.36, 0.22],
            rough: 0.38,
            metal: 0.45,
            blend_k: 0.08,
            blend_group: 92,
            mat: MaterialKind::CeramicHull,
            cast_shadow: false,
            ..Default::default()
        });

        // 4. Sculpted Basalt Sea-Arch & Sea-Stack ([168.0, 0.5, 134.0])
        for &side in &[-1.0_f32, 1.0_f32] {
            soa.push(EllipsoidDesc {
                center: [168.0 + side * 6.5, 4.2, 134.0 - side * 2.4],
                radii: [2.8, 5.4, 2.6],
                basis: euler_basis(0.35, side * 0.08, 0.0),
                color: [0.32, 0.34, 0.32],
                rough: 0.74,
                blend_k: 1.2,
                blend_group: 93,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
        }
        soa.push(EllipsoidDesc {
            center: [168.0, 9.4, 134.0],
            radii: [8.8, 2.1, 2.5],
            basis: euler_basis(0.35, 0.0, 0.0),
            color: [0.36, 0.40, 0.34],
            rough: 0.72,
            blend_k: 1.4,
            blend_group: 93,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        soa.push(EllipsoidDesc {
            center: [182.0, 4.8, 122.0],
            radii: [3.4, 6.2, 3.1],
            basis: euler_basis(0.8, 0.06, 0.0),
            color: [0.34, 0.36, 0.33],
            rough: 0.74,
            blend_k: 0.8,
            blend_group: 93,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
}

fn add_dynamic_waterfall_and_windmill(st: &mut GameState) {
    let soa = &mut st.soa;
        let (wx0, wz0) = (106.0_f32, 82.0_f32);
        for fi in 0..3 {
            let ff = fi as f32;
            let shimmer = 1.4 + 0.35 * (st.time * 4.2 + ff * 1.4).sin();
            soa.push(EllipsoidDesc {
                center: [wx0 - 2.2 - ff * 0.45, 9.2 - ff * 3.1, wz0 + 1.8 + ff * 0.45],
                radii: [1.35 + ff * 0.18, 2.55, 0.42],
                basis: euler_basis(-0.65, 0.12, 0.0),
                color: [0.68, 0.96, 1.08],
                rough: 0.14,
                emissive: shimmer,
                blend_k: 0.18,
                blend_group: 0,
                mat: MaterialKind::PlasmaRing,
                cast_shadow: false,
                ..Default::default()
            });
        }
        for si in 0..2 {
            let fs = si as f32;
            soa.push(EllipsoidDesc {
                center: [wx0 - 3.6 + fs * 1.4, 0.85, wz0 + 3.0 - fs * 0.9],
                radii: [2.2, 0.85, 1.9],
                basis: euler_basis(st.time * 0.4 + fs, 0.0, 0.0),
                color: [0.90, 0.97, 1.04],
                rough: 0.45,
                sss: 0.95,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::CloudMist,
                cast_shadow: false,
                ..Default::default()
            });
        }
        let (mx0, my0, mz0) = (12.0_f32, 4.2_f32, 86.0_f32);
        let w_spin = st.time * 0.75;
        for bi in 0..4 {
            let theta = w_spin + (bi as f32) * (PI * 0.5);
            let (st_v, ct) = theta.sin_cos();
            let b_ctr = [mx0 + ct * 2.5, my0 + 6.6 + st_v * 2.5, mz0 + 2.6];
            let b_dir = norm3([ct, st_v, 0.0]);
            soa.push(EllipsoidDesc {
                center: b_ctr,
                radii: [0.52, 0.10, 2.35],
                basis: dir_basis(b_dir, [0.0, 0.0, 1.0]),
                color: [0.95, 0.91, 0.82],
                rough: 0.48,
                sss: 0.85,
                blend_k: 0.08,
                blend_group: 0,
                mat: MaterialKind::SilkCloth,
                cast_shadow: true,
                ..Default::default()
            });
        }
}

fn add_dynamic_buoys(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let soa = &mut st.soa;
        // 5. 6 Shimmering Harbor Lantern Buoys across bay waters
        let buoys: [[f32; 2]; 6] = [
            [86.0, 104.0],
            [118.0, 96.0],
            [148.0, 52.0],
            [44.0, 114.0],
            [-16.0, 118.0],
            [-76.0, 86.0],
        ];
        for (bi, &bxz) in buoys.iter().enumerate() {
            let bob = (st.time * 1.6 + (bi as f32) * 1.1).sin() * 0.08;
            soa.push(EllipsoidDesc {
                center: [bxz[0], 0.25 + bob, bxz[1]],
                radii: [0.75, 0.42, 0.75],
                basis: euler_basis((bi as f32) * 0.8, 0.0, 0.0),
                color: [0.54, 0.36, 0.24],
                rough: 0.56,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::TerraceStone,
                cast_shadow: false,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: [bxz[0], 1.15 + bob, bxz[1]],
                radii: [0.32, 0.38, 0.32],
                basis: euler_basis(0.0, 0.0, 0.0),
                color: mood.lantern_col,
                rough: 0.12,
                emissive: 2.6,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
        }
}

fn add_static_landmarks_5_to_8(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let soa = &mut st.soa;

        // 6. Cliffside Terraced Shrine Village & Weeping Sakura Overlook ([138.0, 2.2, 118.0])
        let (vx0, vz0) = (138.0_f32, 118.0_f32);
        soa.push(EllipsoidDesc {
            center: [vx0, 1.4, vz0],
            radii: [8.8, 2.2, 7.6],
            basis: euler_basis(0.45, 0.0, 0.0),
            color: [0.58, 0.68, 0.50],
            rough: 0.72,
            blend_k: 0.9,
            blend_group: 94,
            mat: MaterialKind::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        for hi in 0..3 {
            let fh = hi as f32;
            let hx = vx0 - 3.6 + fh * 3.5;
            let hz = vz0 + (fh - 1.0) * 2.2;
            let hy = 3.2 + (hi % 2) as f32 * 0.65;
            soa.push(EllipsoidDesc {
                center: [hx, hy + 1.0, hz],
                radii: [1.55, 1.35, 1.55],
                basis: euler_basis(0.35 + fh * 0.25, 0.0, 0.0),
                color: [0.92, 0.89, 0.82],
                rough: 0.50,
                blend_k: 0.22,
                blend_group: 94,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: [hx, hy + 2.4, hz],
                radii: [2.15, 0.42, 2.15],
                basis: euler_basis(0.35 + fh * 0.25, 0.0, 0.0),
                color: [0.74, 0.24, 0.18],
                rough: 0.34,
                blend_k: 0.16,
                blend_group: 94,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: [hx + 0.8, hy + 1.0, hz + 0.8],
                radii: [0.28, 0.42, 0.28],
                basis: euler_basis(0.0, 0.0, 0.0),
                color: mood.lantern_col,
                rough: 0.12,
                emissive: 2.2,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
        }
        soa.push(EllipsoidDesc {
            center: [vx0 + 4.4, 5.4, vz0 - 3.0],
            radii: [2.6, 2.1, 2.6],
            basis: euler_basis(0.8, 0.0, 0.0),
            color: [0.95, 0.64, 0.72],
            rough: 0.62,
            sss: 0.85,
            blend_k: 0.25,
            blend_group: 94,
            mat: MaterialKind::FoliageSss,
            cast_shadow: true,
            ..Default::default()
        });

        // 7. East Skybridge Suspension Pylons & Golden Finials (s = 0.16, 0.21)
        for (pi, &ps) in [0.16_f32, 0.21_f32].iter().enumerate() {
            let (pn, _) = st.track.sample(ps);
            let pgrp = (99 + pi) as u16;
            let pbasis = [pn.right, pn.up, pn.fwd];
            let p_off = pn.half_w + 1.25;
            for &side in &[-1.0_f32, 1.0_f32] {
                soa.push(EllipsoidDesc {
                    center: add3(pn.pos, add3(mul3(pn.right, side * p_off), mul3(pn.up, 3.6))),
                    radii: [0.55, 4.6, 0.62],
                    basis: pbasis,
                    color: [0.78, 0.74, 0.66],
                    rough: 0.44,
                    metal: 0.22,
                    blend_k: 0.35,
                    blend_group: pgrp,
                    mat: MaterialKind::TerraceStone,
                    cast_shadow: true,
                    ..Default::default()
                });
                soa.push(EllipsoidDesc {
                    center: add3(pn.pos, add3(mul3(pn.right, side * p_off), mul3(pn.up, 8.6))),
                    radii: [0.38, 0.52, 0.38],
                    basis: pbasis,
                    color: mood.lantern_col,
                    rough: 0.10,
                    emissive: 3.1,
                    blend_k: 0.0,
                    blend_group: 0,
                    mat: MaterialKind::LanternGlow,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
        }

        // 8. 2 Sculpted Coastal Tidal Sea-Stacks with Pine Tufts
        for &(sx, sz, h) in &[(126.0_f32, 166.0_f32, 6.2_f32), (76.0_f32, 174.0_f32, 5.2_f32)] {
            soa.push(EllipsoidDesc {
                center: [sx, h * 0.48, sz],
                radii: [1.55, h * 0.92, 1.25],
                basis: euler_basis(sx * 0.17, 0.22, -0.14),
                color: [0.30, 0.33, 0.32],
                rough: 0.78,
                blend_k: 0.55,
                blend_group: 0,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: [sx + 1.2, h * 0.24, sz - 0.9],
                radii: [1.75, h * 0.44, 1.35],
                basis: euler_basis(sz * 0.23, -0.18, 0.20),
                color: [0.36, 0.38, 0.34],
                rough: 0.76,
                blend_k: 0.55,
                blend_group: 0,
                mat: MaterialKind::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            soa.push(EllipsoidDesc {
                center: [sx - 0.45, h + 0.95, sz + 0.3],
                radii: [1.35, 0.95, 1.15],
                basis: euler_basis(sz * 0.1, 0.08, -0.10),
                color: [0.22, 0.48, 0.34],
                rough: 0.64,
                sss: 0.55,
                blend_k: 0.0,
                blend_group: 0,
                mat: MaterialKind::FoliageSss,
                cast_shadow: true,
                ..Default::default()
            });
        }
}

pub(crate) fn rebuild_scene_ellipsoids_impl(st: &mut GameState) {
    let mood_idx = st.mood_idx;
    if st.static_ellip_count == 0 || st.static_mood_idx != mood_idx {
        st.soa.clear();
        st.static_lanterns.clear();
        add_static_gates_ellipsoids(st, mood_idx);
        add_islands_and_stanchions_ellipsoids(st);
        add_static_lighthouse_ellipsoids(st, mood_idx);
        add_static_landmarks_1_to_4(st, mood_idx);
        add_static_landmarks_5_to_8(st, mood_idx);
        st.static_ellip_count = st.soa.count;
        st.static_mood_idx = mood_idx;
    } else {
        st.soa.truncate(st.static_ellip_count);
    }
    st.lanterns.clear();
    add_hero_kart_ellipsoids(st);
    add_pilot_ellipsoids(st);
    add_rivals_ellipsoids(st);
    add_dynamic_gate_crystals(st);
    add_dynamic_lighthouse_beacon_boats_gulls(st, mood_idx);
    add_dynamic_waterfall_and_windmill(st);
    add_dynamic_buoys(st, mood_idx);
    let kp = st.kart_pos;
    let mut best: [(f32, usize); HARMONY_GATES] = [(f32::INFINITY, 0); HARMONY_GATES];
    let n_lt = st.static_lanterns.len().min(HARMONY_GATES);
    for (i, slot) in best[..n_lt].iter_mut().enumerate() {
        let dv = sub3(st.static_lanterns[i].pos, kp);
        *slot = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2], i);
    }
    best[..n_lt].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    for &(_, idx) in best[..n_lt].iter().take(5) {
        st.lanterns.push(st.static_lanterns[idx]);
    }
}

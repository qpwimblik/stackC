//! Solis Drift Closed-Form Analytic Hyper-Focal T-Spline Scene Composer.

use crate::ecstatica_engine::{add3, dot3, mul3, norm3, sub3, HARMONY_GATES};
use crate::hf_tspline_analytic::{HfTSplineDesc, TSplineMatTag, TSplinePatchKind};
use crate::solis_world_types::{push_solis_bicubic, GameState, MOODS};

fn ts_kpt(kp: [f32; 3], kr: [f32; 3], ku: [f32; 3], kf: [f32; 3], lx: f32, ly: f32, lz: f32) -> [f32; 3] {
    add3(kp, add3(mul3(kr, lx), add3(mul3(ku, ly), mul3(kf, lz))))
}

fn ts_lin_cp(a: [f32; 3], b: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [a[0] + (b[0] - a[0]) * 0.333, a[1] + (b[1] - a[1]) * 0.333, a[2] + (b[2] - a[2]) * 0.333],
        [a[0] + (b[0] - a[0]) * 0.667, a[1] + (b[1] - a[1]) * 0.667, a[2] + (b[2] - a[2]) * 0.667],
    )
}

fn add_hero_kart_tsplines(st: &mut GameState) {
    let (kp, kf, kr, ku, focus, ecc) = (st.kart_pos, st.kart_fwd, st.kart_right, st.kart_up, st.focus, st.ecc);
    let k_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] { ts_kpt(kp, kr, ku, kf, lx, ly, lz) };
    let lin_cp = ts_lin_cp;
    let ts = &mut st.tsplines;
        // A. Hero Evolved-Ecstatica Hover-Kart (`blend_group = 1`)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: k_pt(0.0, 0.01, -1.36),
            cp1: k_pt(0.0, 0.03, -0.35),
            cp2: k_pt(0.0, 0.05, 0.80),
            cp3: k_pt(0.0, 0.04, 1.88),
            radii: [0.34, 0.56, 0.44, 0.14],
            cross_shape: [1.18, 0.56, 0.0, 0.0],
            ecc,
            focus,
            color_a: [0.92, 0.89, 0.83],
            color_b: [0.95, 0.92, 0.86],
            rough: 0.14,
            metal: 0.08,
            clearcoat: 0.65,
            blend_group: 1,
            blend_k: 0.18,
            mat: TSplineMatTag::CeramicHull,
            cast_shadow: true,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: k_pt(0.0, 0.19, 0.14),
            cp1: k_pt(0.0, 0.21, 0.62),
            cp2: k_pt(0.0, 0.20, 1.12),
            cp3: k_pt(0.0, 0.15, 1.54),
            radii: [0.16, 0.20, 0.17, 0.08],
            cross_shape: [1.05, 0.68, 0.0, 0.0],
            ecc,
            focus,
            color_a: [0.80, 0.50, 0.26],
            color_b: [0.88, 0.60, 0.34],
            rough: 0.20,
            metal: 0.58,
            blend_group: 1,
            blend_k: 0.12,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        for &side in &[-1.0_f32, 1.0_f32] {
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: k_pt(side * 0.74, -0.04, -1.24),
                cp1: k_pt(side * 0.74, -0.04, -0.58),
                cp2: k_pt(side * 0.76, -0.03, 0.12),
                cp3: k_pt(side * 0.78, -0.02, 0.62),
                radii: [0.18, 0.27, 0.25, 0.19],
                cross_shape: [1.05, 0.85, 0.0, 0.0],
                ecc,
                focus,
                color_a: [0.16, 0.36, 0.44],
                color_b: [0.22, 0.46, 0.54],
                rough: 0.18,
                metal: 0.32,
                clearcoat: 0.55,
                blend_group: 1,
                blend_k: 0.16,
                mat: TSplineMatTag::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: k_pt(side * 0.74, -0.25, -0.86),
                cp1: k_pt(side * 0.74, -0.26, -0.46),
                cp2: k_pt(side * 0.74, -0.26, -0.04),
                cp3: k_pt(side * 0.74, -0.25, 0.34),
                radii: [0.09, 0.12, 0.12, 0.09],
                cross_shape: [1.35, 0.45, 0.0, 0.0],
                ecc,
                focus,
                color_a: [0.34, 0.96, 1.15],
                color_b: [0.64, 1.12, 1.38],
                rough: 0.12,
                emissive: 1.9 + st.harmony_pulse * 0.9 + st.landing_pulse * 0.8,
                mat: TSplineMatTag::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
            // Side stabilizer winglet `SurfaceSheet`
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SurfaceSheet,
                cp0: k_pt(side * 0.72, 0.04, -0.95),
                cp1: k_pt(side * 0.72, 0.06, -0.35),
                cp2: k_pt(side * 0.98, 0.40, -1.04),
                cp3: k_pt(side * 0.96, 0.36, -0.52),
                radii: [0.03, 0.0, 0.0, 0.0],
                ecc,
                focus,
                color_a: [0.92, 0.89, 0.82],
                color_b: [0.80, 0.50, 0.28],
                rough: 0.16,
                metal: 0.15,
                clearcoat: 0.55,
                mat: TSplineMatTag::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
        }
        // Central dorsal fin + rear thruster orb + cambered glass canopy
        let (dc1, dc2) = lin_cp(k_pt(0.0, 0.12, -1.32), k_pt(0.0, 0.78, -0.82));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: k_pt(0.0, 0.12, -1.32),
            cp1: dc1,
            cp2: dc2,
            cp3: k_pt(0.0, 0.78, -0.82),
            radii: [0.10, 0.09, 0.07, 0.04],
            cross_shape: [0.45, 1.2, 0.0, 0.0],
            ecc,
            focus,
            color_a: [0.80, 0.50, 0.28],
            color_b: [0.88, 0.60, 0.36],
            rough: 0.18,
            metal: 0.45,
            blend_group: 1,
            blend_k: 0.10,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: true,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: k_pt(0.0, 0.04, -1.42),
            cp1: kf,
            cp2: ku,
            cp3: [-0.12, 0.16, 0.0],
            radii: [0.08, 0.16, 0.14, 0.06],
            ecc,
            focus,
            tjunc: 0.96,
            color_a: [1.55, 1.32, 0.86],
            color_b: [1.22, 0.90, 0.44],
            rough: 0.08,
            emissive: 2.85 + st.harmony_pulse * 1.4,
            mat: TSplineMatTag::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SurfaceSheet,
            cp0: k_pt(-0.34, 0.22, 0.12),
            cp1: k_pt(0.34, 0.22, 0.12),
            cp2: k_pt(-0.24, 0.52, 0.78),
            cp3: k_pt(0.24, 0.52, 0.78),
            radii: [0.09, 0.0, 0.0, 0.0],
            ecc,
            focus,
            color_a: [0.36, 0.68, 0.78],
            color_b: [0.58, 0.86, 0.94],
            rough: 0.045,
            sss: 0.55,
            clearcoat: 0.96,
            mat: TSplineMatTag::CanopyGlass,
            cast_shadow: false,
            ..Default::default()
        });
        // Sculpted Pearlescent Aero Nose Cowl & Twin Side-Pod Fairings (`BicubicPatch`, 0 triangles)
        push_solis_bicubic(
            ts,
            k_pt(-0.32, 0.23, 0.68),
            k_pt(0.32, 0.23, 0.68),
            k_pt(-0.16, 0.12, 1.72),
            k_pt(0.16, 0.12, 1.72),
            [
                0.0, 0.42, 0.0,
                0.28, 1.0, 0.28,
                0.0, 0.18, 0.0,
            ],
            0.065,
            0.96,
            [0.92, 0.89, 0.83],
            [0.96, 0.93, 0.88],
            0.12,
            0.12,
            0.0,
            0.78,
            ecc,
            focus,
            1,
            0.14,
            TSplineMatTag::CeramicHull,
        );
        for &side in &[-1.0_f32, 1.0_f32] {
            let p_in0 = k_pt(side * 0.54, 0.10, -1.06);
            let p_out0 = k_pt(side * 0.92, 0.04, -0.96);
            let p_in1 = k_pt(side * 0.56, 0.10, 0.46);
            let p_out1 = k_pt(side * 0.94, 0.04, 0.36);
            let (q0, q1) = if side < 0.0 { (p_out0, p_in0) } else { (p_in0, p_out0) };
            let (q2, q3) = if side < 0.0 { (p_out1, p_in1) } else { (p_in1, p_out1) };
            push_solis_bicubic(
                ts,
                q0,
                q1,
                q2,
                q3,
                [
                    0.0, 0.36, 0.0,
                    0.24, 0.96, 0.24,
                    0.0, 0.28, 0.0,
                ],
                0.045,
                0.95,
                [0.18, 0.40, 0.48],
                [0.26, 0.50, 0.58],
                0.15,
                0.34,
                0.0,
                0.68,
                ecc,
                focus,
                1,
                0.12,
                TSplineMatTag::CeramicHull,
            );
        }

}

fn add_pilot_hair_tsplines(st: &mut GameState) {
    let (kp, kf, kr, ku, focus, ecc) = (st.kart_pos, st.kart_fwd, st.kart_right, st.kart_up, st.focus, st.ecc);
    let k_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] { ts_kpt(kp, kr, ku, kf, lx, ly, lz) };
    let ts = &mut st.tsplines;
        // B. Ecstatica Pilot (`blend_group = 3`) + Continuous Verlet Scarf (`4`) + 3-Strand Hair (`5`)
        let lean_r = -st.kart_roll * 0.85;
        let p_up = norm3(add3(ku, mul3(kr, lean_r * 0.35)));
        let p_fwd = norm3(add3(kf, mul3(ku, 0.12)));
        let pilot_base = k_pt(0.0, 0.18, -0.18);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: pilot_base,
            cp1: p_up,
            cp2: p_fwd,
            cp3: [0.0, 0.58, 0.0],
            radii: [0.22, 0.29, 0.25, 0.15],
            cross_shape: [1.08, 0.86, 0.0, 0.0],
            ecc,
            focus,
            color_a: [0.18, 0.42, 0.48],
            color_b: [0.68, 0.34, 0.24],
            rough: 0.56,
            sss: 0.24,
            blend_group: 3,
            blend_k: 0.06,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: true,
            ..Default::default()
        });
        let head_base = k_pt(0.0, 0.78, -0.11);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: head_base,
            cp1: p_up,
            cp2: p_fwd,
            cp3: [0.0, 0.42, 0.05],
            radii: [0.09, 0.17, 0.18, 0.11],
            ecc,
            focus,
            tjunc: 0.92,
            color_a: [0.82, 0.62, 0.49],
            color_b: [0.86, 0.66, 0.52],
            rough: 0.38,
            sss: 0.80,
            blend_group: 3,
            blend_k: 0.05,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: true,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: k_pt(0.0, 0.92, -0.14),
            cp1: p_up,
            cp2: p_fwd,
            cp3: [0.0, 0.36, 0.0],
            radii: [0.13, 0.22, 0.21, 0.11],
            ecc,
            focus,
            tjunc: 0.95,
            color_a: [0.30, 0.14, 0.08],
            color_b: [0.42, 0.21, 0.11],
            rough: 0.28,
            lineiness: 0.94,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: true,
            ..Default::default()
        });
        for &side in &[-1.0_f32, 1.0_f32] {
            let s0 = k_pt(side * 0.24, 0.66, -0.14);
            let s1 = k_pt(side * 0.28, 0.58, -0.02);
            let s2 = k_pt(side * 0.22, 0.50, 0.10);
            let s3 = k_pt(side * 0.17, 0.42, 0.21);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: s0,
                cp1: s1,
                cp2: s2,
                cp3: s3,
                radii: [0.075, 0.068, 0.058, 0.052],
                ecc,
                focus,
                color_a: [0.20, 0.44, 0.50],
                color_b: [0.44, 0.30, 0.22],
                rough: 0.52,
                blend_group: 3,
                blend_k: 0.04,
                mat: TSplineMatTag::TunicFabric,
                cast_shadow: false,
                ..Default::default()
            });
        }
        // Continuous Verlet Scarf (`SweptTube`, `blend_group = 4`)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: st.scarf_pts[0],
            cp1: st.scarf_pts[1],
            cp2: st.scarf_pts[2],
            cp3: st.scarf_pts[3],
            radii: [0.095, 0.085, 0.070, 0.045],
            cross_shape: [1.3, 0.55, 0.0, 0.0],
            ecc,
            focus,
            color_a: [0.90, 0.38, 0.28],
            color_b: [0.95, 0.68, 0.36],
            rough: 0.48,
            sss: 0.85,
            blend_group: 4,
            blend_k: 0.06,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: true,
            ..Default::default()
        });
        // Continuous 3-Strand Marschner Anisotropic Ponytail (`HairMarschner`)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: st.ponytail_main[0],
            cp1: st.ponytail_main[1],
            cp2: st.ponytail_main[3],
            cp3: st.ponytail_main[4],
            radii: [0.095, 0.112, 0.092, 0.076],
            ecc,
            focus,
            color_a: [0.24, 0.11, 0.07],
            color_b: [0.40, 0.19, 0.10],
            rough: 0.28,
            lineiness: 0.94,
            blend_group: 5,
            blend_k: 0.05,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: true,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: st.ponytail_main[4],
            cp1: st.ponytail_main[5],
            cp2: st.ponytail_main[6],
            cp3: st.ponytail_main[7],
            radii: [0.076, 0.064, 0.046, 0.024],
            ecc,
            focus,
            color_a: [0.36, 0.17, 0.09],
            color_b: [0.52, 0.26, 0.14],
            rough: 0.28,
            lineiness: 0.94,
            blend_group: 5,
            blend_k: 0.05,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: true,
            ..Default::default()
        });
        for &sub_pts in &[&st.ponytail_sub_l, &st.ponytail_sub_r] {
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: sub_pts[0],
                cp1: sub_pts[1],
                cp2: sub_pts[2],
                cp3: sub_pts[4],
                radii: [0.044, 0.040, 0.030, 0.014],
                ecc,
                focus,
                color_a: [0.28, 0.13, 0.08],
                color_b: [0.52, 0.26, 0.14],
                rough: 0.28,
                lineiness: 0.94,
                mat: TSplineMatTag::HairMarschner,
                cast_shadow: false,
                ..Default::default()
            });
        }

}

fn add_rivals_tsplines(st: &mut GameState) {
    let (focus, ecc) = (st.focus, st.ecc);
    let ts = &mut st.tsplines;
        // C. 3 Real 6-DOF Companion Riviera Hover-Gliders
        for ri in 0..3usize {
            let rv = &st.rivals[ri];
            let cp = rv.pos;
            let cf = rv.fwd;
            let cr = rv.right;
            let cu = rv.up;
            let c_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
                add3(cp, add3(mul3(cr, lx), add3(mul3(cu, ly), mul3(cf, lz))))
            };
            let cgrp = (6 + ri) as u16;
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: c_pt(0.0, 0.02, -1.30),
                cp1: c_pt(0.0, 0.03, -0.30),
                cp2: c_pt(0.0, 0.05, 0.72),
                cp3: c_pt(0.0, 0.04, 1.76),
                radii: [0.30, 0.52, 0.40, 0.12],
                cross_shape: [1.16, 0.54, 0.0, 0.0],
                ecc,
                focus,
                color_a: rv.hull_col,
                color_b: [0.94, 0.91, 0.85],
                rough: 0.14,
                metal: 0.18,
                clearcoat: 0.62,
                blend_group: cgrp,
                blend_k: 0.16,
                mat: TSplineMatTag::CeramicHull,
                cast_shadow: true,
                ..Default::default()
            });
            for &side in &[-1.0_f32, 1.0_f32] {
                ts.push(HfTSplineDesc {
                    kind: TSplinePatchKind::SweptTube,
                    cp0: c_pt(side * 0.68, -0.04, -1.08),
                    cp1: c_pt(side * 0.68, -0.04, -0.45),
                    cp2: c_pt(side * 0.68, -0.04, 0.20),
                    cp3: c_pt(side * 0.68, -0.03, 0.62),
                    radii: [0.16, 0.24, 0.22, 0.14],
                    ecc,
                    focus,
                    color_a: [0.92, 0.90, 0.86],
                    color_b: rv.accent_col,
                    rough: 0.16,
                    metal: 0.24,
                    blend_group: cgrp,
                    blend_k: 0.14,
                    mat: TSplineMatTag::CeramicHull,
                    cast_shadow: true,
                    ..Default::default()
                });
            }
            let r_pup = norm3(add3(cu, mul3(cr, -rv.roll * 0.30)));
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: c_pt(0.0, 0.20, -0.16),
                cp1: r_pup,
                cp2: cf,
                cp3: [0.0, 0.56, 0.0],
                radii: [0.20, 0.25, 0.22, 0.14],
                ecc,
                focus,
                color_a: [0.92, 0.88, 0.78],
                color_b: [0.85, 0.80, 0.70],
                rough: 0.50,
                blend_group: cgrp,
                blend_k: 0.06,
                mat: TSplineMatTag::TunicFabric,
                cast_shadow: true,
                ..Default::default()
            });
            let r_hair = [[0.12_f32, 0.13, 0.19], [0.66, 0.48, 0.22], [0.54, 0.18, 0.12]][ri % 3];
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: c_pt(0.0, 0.76, -0.10),
                cp1: r_pup,
                cp2: cf,
                cp3: [0.0, 0.34, 0.0],
                radii: [0.12, 0.18, 0.17, 0.10],
                ecc,
                focus,
                tjunc: 0.95,
                color_a: r_hair,
                color_b: r_hair,
                rough: 0.28,
                lineiness: 0.92,
                mat: TSplineMatTag::HairMarschner,
                cast_shadow: false,
                ..Default::default()
            });
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: rv.scarf_pts[0],
                cp1: rv.scarf_pts[1],
                cp2: rv.scarf_pts[2],
                cp3: rv.scarf_pts[3],
                radii: [0.08, 0.07, 0.056, 0.034],
                ecc,
                focus,
                color_a: r_hair,
                color_b: rv.accent_col,
                rough: 0.32,
                lineiness: 0.88,
                mat: TSplineMatTag::HairMarschner,
                cast_shadow: false,
                ..Default::default()
            });
        }

}

fn add_gates_islands_boats_tsplines(st: &mut GameState, mood_idx: usize) {
    let mood = &MOODS[mood_idx % MOODS.len()];
    let (kp, focus, ecc) = (st.kart_pos, st.focus, st.ecc);
    let time_now = st.time;
    let track = &st.track;
    let ring_mask = st.ring_collected_mask;
    let lin_cp = ts_lin_cp;
    let ts = &mut st.tsplines;
        // D. Nearest 12 Architectural Sanctuary Torii Gates & Collectibles (sorted by proximity)
        let mut gate_dists: [(f32, usize); HARMONY_GATES] = [(0.0, 0); HARMONY_GATES];
        for g in 0..HARMONY_GATES {
            let gs = ((g as f32) + 0.55) / (HARMONY_GATES as f32);
            let (gn, _) = track.sample(gs);
            let dl = sub3(gn.pos, kp);
            gate_dists[g] = (dot3(dl, dl), g);
        }
        gate_dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (gi, &(_, g)) in gate_dists.iter().take(12).enumerate() {
            if ts.count + 8 >= 312 {
                break;
            }
            let gs = ((g as f32) + 0.55) / (HARMONY_GATES as f32);
            let (gn, _) = track.sample(gs);
            let pillar_off = gn.half_w + 0.52;
            let ggrp = (10 + g) as u16;
            for &side in &[-1.0_f32, 1.0_f32] {
                let p_bot = add3(gn.pos, add3(mul3(gn.right, side * pillar_off), mul3(gn.up, -0.25)));
                let p_top = add3(gn.pos, add3(mul3(gn.right, side * pillar_off), mul3(gn.up, 5.10)));
                let (c1, c2) = lin_cp(p_bot, p_top);
                ts.push(HfTSplineDesc {
                    kind: TSplinePatchKind::SweptTube,
                    cp0: p_bot,
                    cp1: c1,
                    cp2: c2,
                    cp3: p_top,
                    radii: [0.56, 0.42, 0.38, 0.36],
                    ecc,
                    focus,
                    color_a: [0.52, 0.48, 0.42],
                    color_b: [0.76, 0.71, 0.63],
                    rough: 0.62,
                    blend_group: ggrp,
                    blend_k: 0.24,
                    mat: TSplineMatTag::TerraceStone,
                    cast_shadow: true,
                    ..Default::default()
                });
            }
            let bar_l = add3(gn.pos, add3(mul3(gn.right, -(pillar_off + 1.15)), mul3(gn.up, 5.18)));
            let bar_r = add3(gn.pos, add3(mul3(gn.right, pillar_off + 1.15), mul3(gn.up, 5.18)));
            let (bc1, bc2) = lin_cp(bar_l, bar_r);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: bar_l,
                cp1: bc1,
                cp2: bc2,
                cp3: bar_r,
                radii: [0.28, 0.34, 0.34, 0.28],
                ecc,
                focus,
                color_a: [0.76, 0.22, 0.16],
                color_b: [0.80, 0.26, 0.18],
                rough: 0.32,
                metal: 0.24,
                blend_group: ggrp,
                blend_k: 0.20,
                mat: TSplineMatTag::TerraceStone,
                cast_shadow: true,
                ..Default::default()
            });
            if gi < 4 {
                let rw = pillar_off + 1.45;
                let rf_l = add3(gn.pos, add3(mul3(gn.right, -rw), add3(mul3(gn.up, 5.38), mul3(gn.fwd, -0.58))));
                let rf_r = add3(gn.pos, add3(mul3(gn.right, rw), add3(mul3(gn.up, 5.38), mul3(gn.fwd, -0.58))));
                let rb_l = add3(gn.pos, add3(mul3(gn.right, -rw), add3(mul3(gn.up, 5.38), mul3(gn.fwd, 0.58))));
                let rb_r = add3(gn.pos, add3(mul3(gn.right, rw), add3(mul3(gn.up, 5.38), mul3(gn.fwd, 0.58))));
                push_solis_bicubic(
                    ts,
                    rf_l,
                    rf_r,
                    rb_l,
                    rb_r,
                    [
                        0.45, 0.0, 0.45,
                        0.28, -0.18, 0.28,
                        0.45, 0.0, 0.45,
                    ],
                    0.34,
                    0.99,
                    [0.72, 0.18, 0.14],
                    [0.86, 0.28, 0.18],
                    0.28,
                    0.26,
                    0.0,
                    0.45,
                    ecc,
                    focus,
                    ggrp,
                    0.18,
                    TSplineMatTag::TerraceStone,
                );
            }
            let orb_p = add3(gn.pos, mul3(gn.up, 4.22));
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: orb_p,
                cp1: gn.up,
                cp2: gn.fwd,
                cp3: [-0.46, 0.46, 0.0],
                radii: [0.16, 0.44, 0.44, 0.16],
                ecc,
                focus,
                tjunc: 0.96,
                color_a: mood.lantern_col,
                color_b: mood.lantern_col,
                rough: 0.12,
                emissive: 2.9,
                mat: TSplineMatTag::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
            if (ring_mask & (1u32 << (g as u32))) == 0 {
                let bob = (time_now * 2.4 + (g as f32) * 0.7).sin() * 0.12;
                let center_p = add3(gn.pos, mul3(gn.up, 1.42 + bob));
                let r_col = if mood_idx == 3 { [0.36, 1.08, 1.22] } else { [1.22, 0.96, 0.42] };
                ts.push(HfTSplineDesc {
                    kind: TSplinePatchKind::RevolutionLathe,
                    cp0: center_p,
                    cp1: gn.up,
                    cp2: gn.fwd,
                    cp3: [-0.42, 0.42, 0.0],
                    radii: [0.08, 0.34, 0.34, 0.08],
                    ecc,
                    focus,
                    tjunc: 0.95,
                    color_a: r_col,
                    color_b: [0.58, 1.18, 1.28],
                    rough: 0.10,
                    emissive: 1.95,
                    mat: TSplineMatTag::LanternGlow,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
        }

        // E. Sanctuary Islands, Grove Trees, Coastal Lighthouse & Moored Sailboats
        let island_locs: [([f32; 3], f32, bool); 6] = [
            ([68.0, 1.4, 72.0], 15.0, true),
            ([12.0, 1.8, 86.0], 13.5, false),
            ([146.0, 2.8, 12.0], 18.0, true),
            ([12.0, 1.5, 16.0], 12.5, false),
            ([-52.0, 1.7, 108.0], 12.5, false),
            ([112.0, 2.2, 76.0], 13.0, false),
        ];
        for (ii, &(ipos, irad, is_sakura)) in island_locs.iter().enumerate() {
            if ts.count + 5 >= 316 {
                break;
            }
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [ipos[0], ipos[1] - 3.6, ipos[2]],
                cp1: [0.0, 1.0, 0.0],
                cp2: [1.0, 0.0, 0.0],
                cp3: [0.0, 5.4, 0.0],
                radii: [irad, irad * 0.86, irad * 0.62, irad * 0.25],
                ecc,
                focus,
                color_a: [0.38, 0.48, 0.34],
                color_b: [0.30, 0.50, 0.34],
                rough: 0.72,
                detail_freq: 3.0,
                mat: TSplineMatTag::MossStone,
                cast_shadow: true,
                ..Default::default()
            });
            for ti in 0..2usize {
                let ang = (ti as f32) * 2.4 + (ii as f32) * 0.7;
                let dist = irad * 0.32;
                let tx = ipos[0] + ang.cos() * dist;
                let tz = ipos[2] + ang.sin() * dist;
                let ty = ipos[1] + 1.8;
                let (tc1, tc2) = lin_cp([tx, ty, tz], [tx, ty + 3.8, tz]);
                ts.push(HfTSplineDesc {
                    kind: TSplinePatchKind::SweptTube,
                    cp0: [tx, ty, tz],
                    cp1: tc1,
                    cp2: tc2,
                    cp3: [tx, ty + 3.8, tz],
                    radii: [0.42, 0.34, 0.28, 0.18],
                    ecc,
                    focus,
                    color_a: [0.36, 0.25, 0.18],
                    color_b: [0.42, 0.30, 0.22],
                    rough: 0.80,
                    detail_freq: 14.0,
                    mat: TSplineMatTag::WoodBark,
                    cast_shadow: true,
                    ..Default::default()
                });
                let ca = if is_sakura { [0.92, 0.58, 0.68] } else { [0.16, 0.42, 0.28] };
                let cb = if is_sakura { [0.96, 0.74, 0.80] } else { [0.24, 0.52, 0.34] };
                ts.push(HfTSplineDesc {
                    kind: TSplinePatchKind::RevolutionLathe,
                    cp0: [tx, ty + 3.0, tz],
                    cp1: [0.0, 1.0, 0.0],
                    cp2: [1.0, 0.0, 0.0],
                    cp3: [0.0, 3.6, 0.0],
                    radii: [0.2, 2.6, 2.2, 0.2],
                    ecc,
                    focus,
                    tjunc: 0.98,
                    color_a: ca,
                    color_b: cb,
                    rough: 0.58,
                    sss: if is_sakura { 0.85 } else { 0.52 },
                    detail_freq: 16.0,
                    mat: if is_sakura { TSplineMatTag::BlossomPetal } else { TSplineMatTag::FoliageSss },
                    cast_shadow: true,
                    ..Default::default()
                });
            }
        }
        // Coastal Sanctuary Lighthouse + Beacon
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [146.0, 4.4, 12.0],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 9.6, 0.0],
            radii: [2.6, 2.2, 1.8, 2.5],
            ecc,
            focus,
            color_a: [0.90, 0.87, 0.81],
            color_b: [0.74, 0.34, 0.24],
            rough: 0.46,
            mat: TSplineMatTag::TerraceStone,
            cast_shadow: true,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [146.0, 14.4, 12.0],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [-1.2, 1.2, 0.0],
            radii: [0.4, 1.4, 1.4, 0.4],
            ecc,
            focus,
            tjunc: 0.96,
            color_a: mood.lantern_col,
            color_b: mood.lantern_col,
            rough: 0.12,
            emissive: 4.5,
            mat: TSplineMatTag::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });
}

pub(crate) fn rebuild_scene_tsplines_impl(st: &mut GameState) {
    let mood_idx = st.mood_idx;
    st.tsplines.clear();
    add_hero_kart_tsplines(st);
    add_pilot_hair_tsplines(st);
    add_rivals_tsplines(st);
    add_gates_islands_boats_tsplines(st, mood_idx);
}

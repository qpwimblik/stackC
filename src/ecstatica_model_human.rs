//! Sculpted Male Upper-Body T-Spline Geometry Builder (Bust, Cashmere Jacket,
//! Hands, Craniofacial Anatomy & Marschner Hair).

use crate::ecstatica_core::{add3, cross3, fast_sin, mul3, norm3, sub3};
use crate::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};
use crate::hyperfocal::{hf_anim_focus_ease_f32, hf_asinh_fast_f32};

#[inline]
pub(crate) fn rot_pivot_yx(p: [f32; 3], piv: [f32; 3], yaw: f32, pitch: f32) -> [f32; 3] {
    let dx = p[0] - piv[0];
    let dy = p[1] - piv[1];
    let dz = p[2] - piv[2];
    let (sp, cp) = pitch.sin_cos();
    let y1 = dy * cp - dz * sp;
    let z1 = dy * sp + dz * cp;
    let (sy, cy) = yaw.sin_cos();
    [piv[0] + dx * cy + z1 * sy, piv[1] + y1, piv[2] - dx * sy + z1 * cy]
}

#[inline]
pub fn linear_cp(p0: [f32; 3], p3: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [
            p0[0] + (p3[0] - p0[0]) * 0.3333,
            p0[1] + (p3[1] - p0[1]) * 0.3333,
            p0[2] + (p3[2] - p0[2]) * 0.3333,
        ],
        [
            p0[0] + (p3[0] - p0[0]) * 0.6667,
            p0[1] + (p3[1] - p0[1]) * 0.6667,
            p0[2] + (p3[2] - p0[2]) * 0.6667,
        ],
    )
}


#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_leaf_sheet(
    ts: &mut HfTSplineSoA,
    root: [f32; 3],
    dir: [f32; 3],
    len: f32,
    width: f32,
    camber: f32,
    profile_kind: f32,
    col_a: [f32; 3],
    col_b: [f32; 3],
    sss: f32,
) {
    let fwd = norm3(dir);
    let up_h = if fwd[1].abs() > 0.90 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let right = norm3(cross3(up_h, fwd));
    let half_w = mul3(right, width * 0.5);
    let tip = add3(root, mul3(fwd, len));
    let p00 = sub3(root, half_w);
    let p10 = add3(root, half_w);
    let p01 = sub3(tip, half_w);
    let p11 = add3(tip, half_w);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SurfaceSheet,
        cp0: p00,
        cp1: p10,
        cp2: p01,
        cp3: p11,
        radii: [camber, width * 0.08, 0.008, profile_kind],
        color_a: col_a,
        color_b: col_b,
        rough: 0.44,
        metal: 0.0,
        sss,
        clearcoat: 0.08,
        lineiness: 0.35,
        blend_group: 0,
        mat: if profile_kind >= 2.5 {
            TSplineMatTag::BlossomPetal
        } else {
            TSplineMatTag::FoliageSss
        },
        cast_shadow: profile_kind < 2.5,
        ..Default::default()
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_bicubic_patch(
    ts: &mut HfTSplineSoA,
    cp0: [f32; 3],
    cp1: [f32; 3],
    cp2: [f32; 3],
    cp3: [f32; 3],
    height_grid: [f32; 9],
    h_scale: f32,
    edge_trim: f32,
    hf_k: f32,
    col_a: [f32; 3],
    col_b: [f32; 3],
    rough: f32,
    sss: f32,
    clearcoat: f32,
    lineiness: f32,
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
        radii: [h_scale, edge_trim, hf_k, 0.0],
        height_grid,
        color_a: col_a,
        color_b: col_b,
        rough,
        sss,
        clearcoat,
        lineiness,
        blend_group,
        blend_k,
        mat,
        cast_shadow: false,
        ..Default::default()
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_male_upper_body_tsplines(
    ts: &mut HfTSplineSoA,
    time: f32,
    hover_world: [f32; 3],
    hover_strength: f32,
    speech_jaw: f32,
    speech_pucker: f32,
    speech_blink: f32,
) {
    let focus = 1.35_f32;
    let breath = fast_sin(time * 2.05);
    let chest_exp = 1.0 + 0.015 * breath;
    let hov_w = hover_strength.clamp(0.0, 1.0);
    let target_yaw = (hover_world[0] * 0.14).clamp(-0.32, 0.32) * hov_w;
    let target_pitch = ((hover_world[1] - 2.45) * 0.08).clamp(-0.18, 0.18) * hov_w;
    let head_yaw = 0.045 * fast_sin(time * 0.85) + target_yaw * 0.75;
    let head_pitch = -0.015 + 0.028 * fast_sin(time * 1.25) + target_pitch * 0.65;
    let blink_raw = fast_sin(time * 0.95 + 0.4);
    let blink = if blink_raw > 0.96 { ((blink_raw - 0.96) / 0.04).clamp(0.0, 1.0) } else { 0.0 };

    build_male_halo_pedestal_and_jacket(ts, time, focus, chest_exp);
    build_male_shirt_arms_and_neck(ts, time, focus, chest_exp);
    build_male_face_and_hair(
        ts,
        time,
        focus,
        head_yaw,
        head_pitch,
        blink,
        hov_w,
        speech_jaw,
        speech_pucker,
        speech_blink,
    );
}

fn build_male_halo_pedestal_and_jacket(
    ts: &mut HfTSplineSoA,
    time: f32,
    focus: f32,
    chest_exp: f32,
) {

    // 0. Analytic Hyper-Focal S^3 Brushed-Gold Armillary Halo (`blend_group = 0`, 0 triangles)
    let halo_c = [0.0_f32, 2.38, -0.58];
    let inv_asinh_f = 1.0 / hf_asinh_fast_f32(focus).max(1e-4);
    let ease_ph = hf_anim_focus_ease_f32((time * 0.12).fract(), focus, inv_asinh_f) * std::f32::consts::TAU;
    let ring_specs: [(f32, f32, f32, f32, f32); 3] = [
        (0.94, 0.014, 0.34, 0.22 + time * 0.24, 0.45),
        (0.76, 0.011, -0.46, -0.35 - ease_ph * 0.35, -0.28),
        (0.58, 0.009, 0.68, 0.55 + time * 0.42, 0.62),
    ];
    for (ri, &(rr, tube_r, tilt_x, tilt_y, tilt_z)) in ring_specs.iter().enumerate() {
        let (sx, cx) = tilt_x.sin_cos();
        let (sy, cy) = tilt_y.sin_cos();
        let (sz, cz) = tilt_z.sin_cos();
        let u = norm3([cy * cz, sz * cx + sx * sy * cz, -sy * cz]);
        let v = norm3([-cy * sz, cz * cx - sx * sy * sz, sy * sz]);
        let a_pt = add3(halo_c, mul3(u, rr));
        let b_pt = sub3(halo_c, mul3(u, rr));
        let handle = mul3(v, rr * 1.3333);
        for &sgn in &[1.0_f32, -1.0_f32] {
            let h_vec = mul3(handle, sgn);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: a_pt,
                cp1: add3(a_pt, h_vec),
                cp2: add3(b_pt, h_vec),
                cp3: b_pt,
                radii: [tube_r, tube_r, tube_r, tube_r],
                focus,
                color_a: [0.76, 0.58, 0.26],
                color_b: [0.94, 0.78, 0.42],
                rough: 0.18,
                metal: 0.94,
                mat: TSplineMatTag::BronzeGold,
                cast_shadow: false,
                ..Default::default()
            });
        }
        // Glowing orbital hyper-focal beacon sphere on each ring
        let orb_ang = time * (0.65 + (ri as f32) * 0.28) + (ri as f32) * 2.094;
        let orb_p = add3(
            halo_c,
            add3(mul3(u, rr * orb_ang.cos()), mul3(v, rr * orb_ang.sin())),
        );
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [orb_p[0], orb_p[1] - 0.026, orb_p[2]],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.052, 0.0],
            radii: [0.0, 0.026, 0.026, 0.0],
            focus,
            color_a: [1.0, 0.84, 0.46],
            color_b: [1.0, 0.95, 0.76],
            rough: 0.15,
            emissive: 0.95,
            mat: TSplineMatTag::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // 1. Classical Carrara Marble Gallery Pedestal + Brushed Brass Ring (seated flush on y = 0.0)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.36, 0.0],
        radii: [1.38, 1.32, 1.18, 1.08],
        cross_shape: [1.0, 1.0, 0.015, 0.0],
        focus,
        color_a: [0.70, 0.66, 0.60],
        color_b: [0.78, 0.75, 0.69],
        rough: 0.32,
        clearcoat: 0.24,
        mat: TSplineMatTag::MarblePlinth,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.36, 0.88, 0.0],
        radii: [1.02, 0.86, 0.90, 0.82],
        cross_shape: [1.0, 1.0, 0.025, 0.0],
        focus,
        color_a: [0.76, 0.72, 0.66],
        color_b: [0.84, 0.80, 0.74],
        rough: 0.26,
        clearcoat: 0.30,
        mat: TSplineMatTag::MarblePlinth,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.84, 0.90, 0.0],
        radii: [0.86, 0.90, 0.88, 0.80],
        focus,
        color_a: [0.76, 0.58, 0.28],
        color_b: [0.90, 0.72, 0.40],
        rough: 0.20,
        metal: 0.92,
        mat: TSplineMatTag::BronzeGold,
        cast_shadow: false,
        ..Default::default()
    });

    // Two Grounded Classical Fluted Marble Gallery Columns framing the Portrait Studio
    for &cx in &[-3.45_f32, 3.45] {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 0.0, -2.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.32, 0.0],
            radii: [0.58, 0.54, 0.48, 0.42],
            focus,
            color_a: [0.66, 0.62, 0.56],
            color_b: [0.74, 0.70, 0.64],
            rough: 0.36,
            mat: TSplineMatTag::MarblePlinth,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 0.32, -2.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 2.95, 0.0],
            radii: [0.39, 0.37, 0.35, 0.34],
            cross_shape: [1.0, 1.0, 0.045, 0.0],
            focus,
            color_a: [0.72, 0.68, 0.62],
            color_b: [0.80, 0.76, 0.70],
            rough: 0.34,
            clearcoat: 0.16,
            mat: TSplineMatTag::MarblePlinth,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 3.25, -2.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.28, 0.0],
            radii: [0.36, 0.46, 0.52, 0.54],
            focus,
            color_a: [0.70, 0.66, 0.60],
            color_b: [0.78, 0.74, 0.68],
            rough: 0.34,
            mat: TSplineMatTag::MarblePlinth,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // 2. Tailored Midnight-Navy Cashmere Suit Jacket + Athletic Taper + Ivory Shirt & Burgundy Silk Tie
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.89, 1.56, 0.026],
        radii: [0.275, 0.255, 0.295, 0.335],
        cross_shape: [1.12, 0.68, 0.016, 0.0],
        focus,
        color_a: [0.09, 0.115, 0.165],
        color_b: [0.125, 0.155, 0.215],
        rough: 0.70,
        lineiness: 0.48,
        blend_group: 1,
        blend_k: 0.068,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.46, 2.08, 0.030],
        radii: [0.330, 0.368, 0.345, 0.195],
        cross_shape: [1.14 * chest_exp, 0.66 * chest_exp, 0.018, 0.0],
        focus,
        color_a: [0.10, 0.13, 0.18],
        color_b: [0.135, 0.17, 0.24],
        rough: 0.68,
        lineiness: 0.48,
        blend_group: 1,
        blend_k: 0.072,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });
}

fn build_male_shirt_arms_and_neck(
    ts: &mut HfTSplineSoA,
    time: f32,
    focus: f32,
    _chest_exp: f32,
) {
    // Crisp Poplin Dress Shirt V-Front + Standing Shirt Collar sitting snugly under chin
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.062],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.62, 2.15, 0.0],
        radii: [0.078, 0.136, 0.132, 0.114],
        cross_shape: [1.04, 0.88, 0.0, 0.0],
        focus,
        color_a: [0.89, 0.89, 0.91],
        color_b: [0.95, 0.95, 0.96],
        rough: 0.54,
        sss: 0.06,
        blend_group: 0,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: false,
        ..Default::default()
    });
    // Windsor Tie Knot + Rich Crimson-Burgundy Silk Tie Blade
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 2.065, 0.174],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [-0.024, 0.052, 0.0],
        radii: [0.026, 0.042, 0.046, 0.034],
        cross_shape: [1.1, 0.72, 0.0, 0.0],
        focus,
        color_a: [0.46, 0.09, 0.11],
        color_b: [0.60, 0.14, 0.16],
        rough: 0.28,
        clearcoat: 0.22,
        lineiness: 0.88,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [0.0, 2.05, 0.184],
        cp1: [0.0, 1.88, 0.220],
        cp2: [0.0, 1.68, 0.224],
        cp3: [0.0, 1.49, 0.214],
        radii: [0.023, 0.032, 0.042, 0.014],
        cross_shape: [1.35, 0.38, 0.0, 0.0],
        focus,
        color_a: [0.46, 0.09, 0.11],
        color_b: [0.62, 0.15, 0.17],
        rough: 0.28,
        clearcoat: 0.22,
        lineiness: 0.88,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: false,
        ..Default::default()
    });
    // Crimson-Gold Silk Pocket Square angled face-on from Left Breast Pocket
    push_leaf_sheet(
        ts,
        [-0.198, 1.77, 0.234],
        [0.14, 0.96, 0.22],
        0.048,
        0.058,
        0.004,
        0.0,
        [0.64, 0.14, 0.16],
        [0.92, 0.80, 0.56],
        0.06,
    );

    // Tailored Collar Wings, Notched Jacket Lapels, Natural Sloped Shoulders, Relaxed Arms & Proportional Hands
    for &side in &[-1.0_f32, 1.0_f32] {
        let col0 = [side * 0.028, 2.095, 0.140];
        let col1 = [side * 0.070, 2.105, 0.108];
        let col2 = [side * 0.098, 2.095, 0.048];
        let col3 = [side * 0.088, 2.095, -0.038];
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: col0,
            cp1: col1,
            cp2: col2,
            cp3: col3,
            radii: [0.018, 0.020, 0.020, 0.016],
            cross_shape: [0.75, 1.10, 0.0, 0.0],
            focus,
            color_a: [0.91, 0.91, 0.93],
            color_b: [0.96, 0.96, 0.98],
            rough: 0.52,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: false,
            ..Default::default()
        });
        // Notched Tailored Suit Lapel
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [side * 0.034, 1.52, 0.236],
            cp1: [side * 0.108, 1.76, 0.240],
            cp2: [side * 0.144, 1.96, 0.208],
            cp3: [side * 0.132, 2.08, 0.114],
            radii: [0.022, 0.044, 0.048, 0.030],
            cross_shape: [1.24, 0.40, 0.0, 0.0],
            focus,
            color_a: [0.09, 0.11, 0.16],
            color_b: [0.145, 0.175, 0.245],
            rough: 0.64,
            lineiness: 0.48,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: false,
            ..Default::default()
        });

        // Sculpted Tailored Cashmere Chest/Lapel Contour (`BicubicPatch`, blend_group = 1)
        let ch00 = [side * 0.062, 1.66, 0.202];
        let ch10 = [side * 0.218, 1.66, 0.162];
        let ch01 = [side * 0.072, 1.93, 0.196];
        let ch11 = [side * 0.226, 1.93, 0.152];
        let (p0, p1) = if side < 0.0 { (ch10, ch00) } else { (ch00, ch10) };
        let (p2, p3) = if side < 0.0 { (ch11, ch01) } else { (ch01, ch11) };
        push_bicubic_patch(
            ts,
            p0,
            p1,
            p2,
            p3,
            [
                0.0, 0.22, 0.0,
                0.24, 0.92, 0.24,
                0.0, 0.26, 0.0,
            ],
            0.008,
            0.88,
            0.35,
            [0.098, 0.128, 0.178],
            [0.114, 0.146, 0.204],
            0.68,
            0.0,
            0.0,
            0.48,
            1,
            0.048,
            TSplineMatTag::TunicFabric,
        );

        let arm_lift = 0.010 * fast_sin(time * 1.45 + side);
        // Natural Sloped Deltoid & Upper Arm (`blend_group = 1`)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [side * 0.228, 1.965, 0.012],
            cp1: [side * 0.362, 1.875, 0.024],
            cp2: [side * 0.390, 1.575, 0.056],
            cp3: [side * 0.356, 1.29 + arm_lift, 0.095],
            radii: [0.118, 0.108, 0.090, 0.074],
            focus,
            color_a: [0.10, 0.13, 0.18],
            color_b: [0.09, 0.12, 0.17],
            rough: 0.68,
            lineiness: 0.48,
            blend_group: 1,
            blend_k: 0.074,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: true,
            ..Default::default()
        });
        // Forearm Sleeve + White Cuff Collar resting naturally near waist/pedestal rail
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [side * 0.348, 1.29 + arm_lift, 0.095],
            cp1: [side * 0.332, 1.15 + arm_lift, 0.205],
            cp2: [side * 0.268, 1.07 + arm_lift, 0.295],
            cp3: [side * 0.205, 1.045 + arm_lift, 0.348],
            radii: [0.072, 0.068, 0.062, 0.056],
            focus,
            color_a: [0.10, 0.13, 0.18],
            color_b: [0.09, 0.12, 0.17],
            rough: 0.68,
            lineiness: 0.48,
            blend_group: 1,
            blend_k: 0.036,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: true,
            ..Default::default()
        });
        let cuff_a = [side * 0.208, 1.045 + arm_lift, 0.346];
        let cuff_b = [side * 0.174, 1.036 + arm_lift, 0.368];
        let (cc1, cc2) = linear_cp(cuff_a, cuff_b);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: cuff_a,
            cp1: cc1,
            cp2: cc2,
            cp3: cuff_b,
            radii: [0.052, 0.050, 0.048, 0.046],
            cross_shape: [0.80, 1.12, 0.0, 0.0],
            focus,
            color_a: [0.92, 0.92, 0.94],
            color_b: [0.95, 0.95, 0.96],
            rough: 0.52,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: false,
            ..Default::default()
        });
        let wrist = [side * 0.168, 1.035 + arm_lift, 0.372];
        let palm = [side * 0.088, 1.015 + arm_lift, 0.398];
        let (c1, c2) = linear_cp(wrist, palm);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: wrist,
            cp1: c1,
            cp2: c2,
            cp3: palm,
            radii: [0.046, 0.056, 0.054, 0.044],
            cross_shape: [0.76, 1.18, 0.0, 0.0],
            focus,
            color_a: [0.78, 0.54, 0.42],
            color_b: [0.85, 0.61, 0.49],
            rough: 0.40,
            sss: 0.46,
            blend_group: 3,
            blend_k: 0.020,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        let th_tip = [palm[0] - side * 0.046, palm[1] + 0.032, palm[2] + 0.022];
        let (tc1, tc2) = linear_cp(wrist, th_tip);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: wrist,
            cp1: tc1,
            cp2: tc2,
            cp3: th_tip,
            radii: [0.021, 0.017, 0.014, 0.011],
            focus,
            color_a: [0.79, 0.55, 0.43],
            color_b: [0.85, 0.61, 0.49],
            rough: 0.38,
            sss: 0.46,
            blend_group: 3,
            blend_k: 0.014,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        for fi in 0..4usize {
            let foff = (fi as f32 - 1.5) * 0.0165;
            let f_base = [palm[0] - side * 0.020, palm[1] + foff, palm[2] + 0.014];
            let f_tip = [palm[0] - side * 0.078, palm[1] + foff * 1.1 - 0.018, palm[2] + 0.032];
            let (fc1, fc2) = linear_cp(f_base, f_tip);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: f_base,
                cp1: fc1,
                cp2: fc2,
                cp3: f_tip,
                radii: [0.014, 0.013, 0.011, 0.008],
                focus,
                color_a: [0.78, 0.54, 0.42],
                color_b: [0.84, 0.60, 0.48],
                rough: 0.40,
                sss: 0.46,
                blend_group: 3,
                blend_k: 0.011,
                mat: TSplineMatTag::SkinSss,
                cast_shadow: false,
                ..Default::default()
            });
        }
    }
    for &by in &[1.34_f32, 1.13] {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [0.0, by, 0.220],
            cp1: [0.0, 0.0, 1.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [-0.010, 0.014, 0.0],
            radii: [0.019, 0.021, 0.019, 0.013],
            focus,
            color_a: [0.68, 0.54, 0.30],
            color_b: [0.84, 0.68, 0.38],
            rough: 0.24,
            metal: 0.75,
            clearcoat: 0.45,
            mat: TSplineMatTag::BronzeGold,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // 3. Columnar Anatomical Neck + Trapezius + Sculpted Proportional Head (`blend_group = 4`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, -0.012],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.96, 2.27, 0.0],
        radii: [0.142, 0.126, 0.120, 0.112],
        cross_shape: [0.98, 1.02, 0.0, 0.0],
        focus,
        color_a: [0.76, 0.52, 0.41],
        color_b: [0.83, 0.59, 0.47],
        rough: 0.38,
        sss: 0.58,
        blend_group: 4,
        blend_k: 0.044,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: true,
        ..Default::default()
    });
    for &side in &[-1.0_f32, 1.0_f32] {
        let scm0 = [side * 0.088, 2.18, -0.028];
        let scm1 = [side * 0.070, 2.12, 0.022];
        let scm2 = [side * 0.044, 2.06, 0.070];
        let scm3 = [side * 0.018, 2.025, 0.096];
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: scm0,
            cp1: scm1,
            cp2: scm2,
            cp3: scm3,
            radii: [0.024, 0.022, 0.019, 0.015],
            focus,
            color_a: [0.75, 0.51, 0.40],
            color_b: [0.80, 0.57, 0.45],
            rough: 0.40,
            sss: 0.56,
            blend_group: 4,
            blend_k: 0.032,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn build_male_face_and_hair(
    ts: &mut HfTSplineSoA,
    time: f32,
    focus: f32,
    head_yaw: f32,
    head_pitch: f32,
    blink: f32,
    hov_w: f32,
    speech_jaw: f32,
    speech_pucker: f32,
    speech_blink: f32,
) {
    let blink = blink.max(speech_blink.clamp(0.0, 1.0));
    let jaw_o = speech_jaw.clamp(0.0, 1.0);
    let puck = speech_pucker.clamp(0.0, 1.0);
    let piv = [0.0_f32, 2.15, 0.0];
    let ax_head = norm3(sub3(
        rot_pivot_yx([0.0, 2.72, 0.0], piv, head_yaw, head_pitch),
        rot_pivot_yx([0.0, 2.15, 0.0], piv, head_yaw, head_pitch),
    ));
    let ax_right_h = norm3(sub3(
        rot_pivot_yx([1.0, 2.15, 0.0], piv, head_yaw, head_pitch),
        piv,
    ));
    let head_base = rot_pivot_yx([0.0, 2.15, 0.0], piv, head_yaw, head_pitch);
    let ax_face_fwd = norm3(cross3(ax_head, ax_right_h));

    // Proportional Cranium & Sculpted Face (`radii: [0.080, 0.188, 0.208, 0.0]`, natural shoulder-to-head balance!)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: head_base,
        cp1: ax_head,
        cp2: ax_face_fwd,
        cp3: [0.016, 0.495, 0.094],
        radii: [0.080, 0.188, 0.208, 0.0],
        cross_shape: [0.90, 1.09, 0.0, 0.0],
        focus,
        color_a: [0.79, 0.55, 0.43],
        color_b: [0.86, 0.62, 0.50],
        rough: 0.36,
        sss: 0.64,
        blend_group: 4,
        blend_k: 0.048,
        mat: TSplineMatTag::SkinSss,
        detail_amp: 0.48,
        cast_shadow: true,
        ..Default::default()
    });

    // Subtle Defined Mandibular Jawline & Chin
    let jaw_l = rot_pivot_yx([-0.128, 2.34, 0.012], piv, head_yaw, head_pitch);
    let jaw_ml = rot_pivot_yx([-0.056, 2.212 - jaw_o * 0.024, 0.124], piv, head_yaw, head_pitch);
    let jaw_mr = rot_pivot_yx([0.056, 2.212 - jaw_o * 0.024, 0.124], piv, head_yaw, head_pitch);
    let jaw_r = rot_pivot_yx([0.128, 2.34, 0.012], piv, head_yaw, head_pitch);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: jaw_l,
        cp1: jaw_ml,
        cp2: jaw_mr,
        cp3: jaw_r,
        radii: [0.022, 0.026, 0.026, 0.022],
        focus,
        color_a: [0.78, 0.54, 0.42],
        color_b: [0.82, 0.58, 0.46],
        rough: 0.38,
        sss: 0.58,
        blend_group: 4,
        blend_k: 0.048,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: false,
        ..Default::default()
    });

    // Sculpted Classical Nasal Bridge + Tip + Nostril Alae
    let nb0 = rot_pivot_yx([0.0, 2.472, 0.184], piv, head_yaw, head_pitch);
    let nb1 = rot_pivot_yx([0.0, 2.424, 0.208], piv, head_yaw, head_pitch);
    let nb2 = rot_pivot_yx([0.0, 2.376, 0.228], piv, head_yaw, head_pitch);
    let nb3 = rot_pivot_yx([0.0, 2.356, 0.228], piv, head_yaw, head_pitch);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: nb0,
        cp1: nb1,
        cp2: nb2,
        cp3: nb3,
        radii: [0.013, 0.013, 0.017, 0.015],
        focus,
        color_a: [0.82, 0.58, 0.46],
        color_b: [0.87, 0.63, 0.51],
        rough: 0.35,
        sss: 0.64,
        blend_group: 4,
        blend_k: 0.018,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: false,
        ..Default::default()
    });

    // Recessed Calm Anatomical Eyes + Hooded Upper Eyelids + Natural Brows + Ears
    for &side in &[-1.0_f32, 1.0_f32] {
        let al0 = rot_pivot_yx([side * 0.011, 2.358, 0.218], piv, head_yaw, head_pitch);
        let al3 = rot_pivot_yx([side * 0.023, 2.352, 0.204], piv, head_yaw, head_pitch);
        let (ac1, ac2) = linear_cp(al0, al3);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: al0,
            cp1: ac1,
            cp2: ac2,
            cp3: al3,
            radii: [0.010, 0.011, 0.009, 0.007],
            focus,
            color_a: [0.82, 0.57, 0.45],
            color_b: [0.79, 0.54, 0.43],
            rough: 0.38,
            sss: 0.62,
            blend_group: 4,
            blend_k: 0.015,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        // Expressive Brow Arch
        let br_in = rot_pivot_yx([side * 0.025, 2.470, 0.186], piv, head_yaw, head_pitch);
        let br_m = rot_pivot_yx([side * 0.062, 2.477 + jaw_o * 0.005, 0.184], piv, head_yaw, head_pitch);
        let br_out = rot_pivot_yx([side * 0.102, 2.462, 0.160], piv, head_yaw, head_pitch);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: br_in,
            cp1: br_m,
            cp2: br_m,
            cp3: br_out,
            radii: [0.0085, 0.0095, 0.008, 0.0045],
            cross_shape: [1.15, 0.58, 0.0, 0.0],
            focus,
            color_a: [0.09, 0.060, 0.040],
            color_b: [0.16, 0.105, 0.068],
            rough: 0.42,
            lineiness: 0.92,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: false,
            ..Default::default()
        });
        // Recessed Calm Eyeball inside Orbital Socket
        let e_c0 = rot_pivot_yx([side * 0.062, 2.426, 0.150], piv, head_yaw, head_pitch);
        let e_c3 = rot_pivot_yx([side * 0.062, 2.426, 0.174], piv, head_yaw, head_pitch);
        let (ec1, ec2) = linear_cp(e_c0, e_c3);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: e_c0,
            cp1: ec1,
            cp2: ec2,
            cp3: e_c3,
            radii: [0.017, 0.019, 0.0185, 0.0145 * (1.0 - blink * 0.72)],
            focus,
            color_a: [0.85, 0.83, 0.81],
            color_b: [0.18, 0.36, 0.40],
            rough: 0.020,
            clearcoat: 0.98,
            mat: TSplineMatTag::EyeIris,
            cast_shadow: false,
            ..Default::default()
        });
        // Sculpted Upper Eyelid Naturally Hooding Top 28% of Iris
        let lid_in = rot_pivot_yx([side * 0.039, 2.423, 0.174], piv, head_yaw, head_pitch);
        let lid_top = rot_pivot_yx([side * 0.062, 2.432 - blink * 0.011, 0.185], piv, head_yaw, head_pitch);
        let lid_out = rot_pivot_yx([side * 0.086, 2.423, 0.169], piv, head_yaw, head_pitch);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: lid_in,
            cp1: lid_top,
            cp2: lid_top,
            cp3: lid_out,
            radii: [0.0055, 0.0078, 0.0078, 0.0055],
            focus,
            color_a: [0.68, 0.46, 0.37],
            color_b: [0.76, 0.53, 0.43],
            rough: 0.36,
            sss: 0.48,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        let lid_bot = rot_pivot_yx([side * 0.062, 2.412 + blink * 0.007, 0.181], piv, head_yaw, head_pitch);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: lid_in,
            cp1: lid_bot,
            cp2: lid_bot,
            cp3: lid_out,
            radii: [0.0040, 0.0054, 0.0054, 0.0040],
            focus,
            color_a: [0.78, 0.55, 0.44],
            color_b: [0.82, 0.58, 0.47],
            rough: 0.38,
            sss: 0.52,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        // Anatomically Seated External Ear
        let ear_a = rot_pivot_yx([side * 0.178, 2.460, -0.022], piv, head_yaw, head_pitch);
        let ear_b = rot_pivot_yx([side * 0.188, 2.398, -0.032], piv, head_yaw, head_pitch);
        let ear_c = rot_pivot_yx([side * 0.175, 2.340, -0.018], piv, head_yaw, head_pitch);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: ear_a,
            cp1: ear_b,
            cp2: ear_b,
            cp3: ear_c,
            radii: [0.022, 0.027, 0.023, 0.017],
            cross_shape: [0.65, 1.20, 0.0, 0.0],
            focus,
            color_a: [0.78, 0.54, 0.43],
            color_b: [0.83, 0.58, 0.47],
            rough: 0.38,
            sss: 0.68,
            blend_group: 4,
            blend_k: 0.018,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // Natural Sculpted Upper & Lower Lips
    let lip_l = rot_pivot_yx([-0.041 * (1.0 - puck * 0.14), 2.297, 0.190], piv, head_yaw, head_pitch);
    let lip_cl = rot_pivot_yx([-0.014 * (1.0 - puck * 0.14), 2.303 + jaw_o * 0.004, 0.204 + puck * 0.007], piv, head_yaw, head_pitch);
    let lip_cr = rot_pivot_yx([0.014 * (1.0 - puck * 0.14), 2.303 + jaw_o * 0.004, 0.204 + puck * 0.007], piv, head_yaw, head_pitch);
    let lip_r = rot_pivot_yx([0.041 * (1.0 - puck * 0.14), 2.297, 0.190], piv, head_yaw, head_pitch);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: lip_l,
        cp1: lip_cl,
        cp2: lip_cr,
        cp3: lip_r,
        radii: [0.004, 0.0075, 0.0075, 0.004],
        focus,
        color_a: [0.64, 0.39, 0.35],
        color_b: [0.70, 0.44, 0.39],
        rough: 0.30,
        sss: 0.50,
        clearcoat: 0.16,
        mat: TSplineMatTag::Lips,
        cast_shadow: false,
        ..Default::default()
    });
    let llip_l = rot_pivot_yx([-0.036 * (1.0 - puck * 0.16), 2.289 - jaw_o * 0.020, 0.192], piv, head_yaw, head_pitch);
    let llip_c1 = rot_pivot_yx([-0.011 * (1.0 - puck * 0.16), 2.285 - jaw_o * 0.020, 0.204 + puck * 0.008], piv, head_yaw, head_pitch);
    let llip_c2 = rot_pivot_yx([0.011 * (1.0 - puck * 0.16), 2.285 - jaw_o * 0.020, 0.204 + puck * 0.008], piv, head_yaw, head_pitch);
    let llip_r = rot_pivot_yx([0.036 * (1.0 - puck * 0.16), 2.289 - jaw_o * 0.020, 0.192], piv, head_yaw, head_pitch);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: llip_l,
        cp1: llip_c1,
        cp2: llip_c2,
        cp3: llip_r,
        radii: [0.004, 0.009, 0.009, 0.004],
        focus,
        color_a: [0.70, 0.44, 0.39],
        color_b: [0.76, 0.48, 0.43],
        rough: 0.26,
        sss: 0.52,
        clearcoat: 0.22,
        mat: TSplineMatTag::Lips,
        cast_shadow: false,
        ..Default::default()
    });

    // Sculpted Anatomical Zygomatic Cheek Planes & Supraorbital Forehead (`BicubicPatch`, blend_group = 4)
    for &side in &[-1.0_f32, 1.0_f32] {
        let ck_in_lo = rot_pivot_yx([side * 0.046, 2.346, 0.172], piv, head_yaw, head_pitch);
        let ck_out_lo = rot_pivot_yx([side * 0.124, 2.350, 0.120], piv, head_yaw, head_pitch);
        let ck_in_hi = rot_pivot_yx([side * 0.048, 2.404, 0.174], piv, head_yaw, head_pitch);
        let ck_out_hi = rot_pivot_yx([side * 0.128, 2.408, 0.124], piv, head_yaw, head_pitch);
        let (c0, c1) = if side < 0.0 { (ck_out_lo, ck_in_lo) } else { (ck_in_lo, ck_out_lo) };
        let (c2, c3) = if side < 0.0 { (ck_out_hi, ck_in_hi) } else { (ck_in_hi, ck_out_hi) };
        push_bicubic_patch(
            ts,
            c0,
            c1,
            c2,
            c3,
            [
                0.0, 0.20, 0.0,
                0.24, 0.90, 0.28,
                0.04, 0.35, 0.08,
            ],
            0.008,
            0.86,
            0.40,
            [0.80, 0.56, 0.44],
            [0.84, 0.60, 0.48],
            0.36,
            0.64,
            0.0,
            0.0,
            4,
            0.042,
            TSplineMatTag::SkinSss,
        );
    }
    let fh_l_lo = rot_pivot_yx([-0.082, 2.496, 0.160], piv, head_yaw, head_pitch);
    let fh_r_lo = rot_pivot_yx([0.082, 2.496, 0.160], piv, head_yaw, head_pitch);
    let fh_l_hi = rot_pivot_yx([-0.074, 2.568, 0.140], piv, head_yaw, head_pitch);
    let fh_r_hi = rot_pivot_yx([0.074, 2.568, 0.140], piv, head_yaw, head_pitch);
    push_bicubic_patch(
        ts,
        fh_l_lo,
        fh_r_lo,
        fh_l_hi,
        fh_r_hi,
        [
            0.0, 0.32, 0.0,
            0.28, 0.92, 0.28,
            0.0, 0.20, 0.0,
        ],
        0.008,
        0.88,
        0.35,
        [0.80, 0.56, 0.44],
        [0.84, 0.60, 0.48],
        0.35,
        0.62,
        0.0,
        0.0,
        4,
        0.042,
        TSplineMatTag::SkinSss,
    );
    build_male_hair_crown(ts, time, focus, head_yaw, head_pitch, hov_w, piv, ax_head, ax_face_fwd);
}

#[allow(clippy::too_many_arguments)]
fn build_male_hair_crown(
    ts: &mut HfTSplineSoA,
    time: f32,
    focus: f32,
    head_yaw: f32,
    head_pitch: f32,
    hov_w: f32,
    piv: [f32; 3],
    ax_head: [f32; 3],
    ax_face_fwd: [f32; 3],
) {
    // 4. Sculpted Dark-Espresso Marschner Hair Volume (`radii[3] = 0.0`) + Flowing Side-Parted Waves
    let hair_base = rot_pivot_yx([0.0, 2.512, -0.038], piv, head_yaw, head_pitch);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: hair_base,
        cp1: ax_head,
        cp2: ax_face_fwd,
        cp3: [0.0, 0.190, 0.052],
        radii: [0.168, 0.198, 0.166, 0.0],
        cross_shape: [0.91, 1.11, 0.0, 0.0],
        focus,
        color_a: [0.09, 0.058, 0.038],
        color_b: [0.17, 0.11, 0.068],
        rough: 0.32,
        lineiness: 0.94,
        blend_group: 10,
        blend_k: 0.028,
        mat: TSplineMatTag::HairMarschner,
        cast_shadow: false,
        ..Default::default()
    });
    let nape_a = rot_pivot_yx([0.0, 2.54, -0.105], piv, head_yaw, head_pitch);
    let nape_b = rot_pivot_yx([0.0, 2.24, -0.128], piv, head_yaw, head_pitch);
    let (np1, np2) = linear_cp(nape_a, nape_b);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: nape_a,
        cp1: np1,
        cp2: np2,
        cp3: nape_b,
        radii: [0.148, 0.142, 0.114, 0.074],
        cross_shape: [1.10, 0.65, 0.0, 0.0],
        focus,
        color_a: [0.08, 0.052, 0.034],
        color_b: [0.14, 0.092, 0.058],
        rough: 0.34,
        lineiness: 0.92,
        blend_group: 10,
        blend_k: 0.028,
        mat: TSplineMatTag::HairMarschner,
        cast_shadow: false,
        ..Default::default()
    });
    // 28 Natural Side-Parted Tapered Crown & Temple Hair Locks
    for li in 0..28usize {
        let fl = li as f32;
        let t_span = fl / 27.0;
        let sweep = -0.135 + t_span * 0.295;
        let row = li % 5;
        let z_row = 0.125 - (row as f32) * 0.058;
        let crown_drop = (row as f32 - 1.0).max(0.0) * 0.012;
        let sway = 0.003 * fast_sin(time * 2.2 + fl * 0.8) + hov_w * 0.008 * fast_sin(time * 3.0 + fl);
        let h0 = rot_pivot_yx([-0.074 + t_span * 0.054, 2.668 - crown_drop - (t_span * 0.025), z_row], piv, head_yaw, head_pitch);
        let h1 = rot_pivot_yx([sweep * 0.44, 2.684 - crown_drop - (sweep.abs() * 0.07), z_row + 0.015], piv, head_yaw, head_pitch);
        let h2 = rot_pivot_yx([sweep * 0.90 + sway * 0.5, 2.626 - crown_drop - (t_span * 0.03), z_row - 0.014], piv, head_yaw, head_pitch);
        let h3 = rot_pivot_yx([sweep * 1.14 + sway, 2.535 - crown_drop - (t_span * 0.045), z_row - 0.048], piv, head_yaw, head_pitch);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: h0,
            cp1: h1,
            cp2: h2,
            cp3: h3,
            radii: [0.017, 0.021, 0.019, 0.010],
            focus,
            color_a: [0.09, 0.058, 0.038],
            color_b: [0.20, 0.135, 0.082],
            rough: 0.30,
            lineiness: 0.94,
            blend_group: 10,
            blend_k: 0.020,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: false,
            ..Default::default()
        });
    }
    // Tapered Sideburns in front of Ears
    for &side in &[-1.0_f32, 1.0_f32] {
        let sb_a = rot_pivot_yx([side * 0.169, 2.520, 0.024], piv, head_yaw, head_pitch);
        let sb_b = rot_pivot_yx([side * 0.166, 2.370, 0.020], piv, head_yaw, head_pitch);
        let (sc1, sc2) = linear_cp(sb_a, sb_b);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: sb_a,
            cp1: sc1,
            cp2: sc2,
            cp3: sb_b,
            radii: [0.021, 0.017, 0.013, 0.007],
            cross_shape: [0.60, 1.15, 0.0, 0.0],
            focus,
            color_a: [0.09, 0.058, 0.038],
            color_b: [0.15, 0.098, 0.060],
            rough: 0.34,
            lineiness: 0.92,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: false,
            ..Default::default()
        });
    }
}

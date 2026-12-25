//! Sculpted Natural & Porcelain-Botanical T-Spline Scene Builders
//! (Organic Ancient Fractal Oak Tree + Longquan Celadon Steaming Teapot).

use crate::ecstatica_core::{add3, dot3, fast_sin, mix3, mul3, norm3, sub3};
use crate::ecstatica_model_human::{linear_cp, push_bicubic_patch, push_leaf_sheet};
use crate::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};
use crate::hyperfocal::{hf_cantilever_sway_f32, hf_impulse_falloff_f32};

pub(crate) fn build_organic_fractal_tree_tsplines(
    ts: &mut HfTSplineSoA,
    time: f32,
    hover_world: [f32; 3],
    hover_vel: [f32; 3],
    hover_strength: f32,
) {
    let focus = 1.25_f32;
    let wind_base = hf_cantilever_sway_f32(0.85, fast_sin(time * 1.55), focus) * 0.15;

    // 1. Raised Mossy Loam Root Knoll cushioning Trunk & Root Flares (`y = -0.34..0.40`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, -0.34, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [-0.14, 0.42, 0.0],
        radii: [4.60, 3.15, 1.90, 0.92],
        cross_shape: [1.08, 0.92, 0.03, 0.0],
        focus,
        color_a: [0.11, 0.19, 0.055],
        color_b: [0.17, 0.28, 0.082],
        rough: 0.88,
        sss: 0.10,
        detail_amp: 0.12,
        mat: TSplineMatTag::MossStone,
        cast_shadow: false,
        ..Default::default()
    });

    // 2. Massive Curved & Furrowed Ancient Oak Trunk (`SweptTube`, `WoodBark`, `blend_group = 21`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [0.0, -0.24, 0.0],
        cp1: [0.16, 1.15, -0.09],
        cp2: [-0.14 + wind_base * 0.15, 2.38, 0.11],
        cp3: [0.06 + wind_base * 0.26, 3.55, 0.04],
        radii: [0.84, 0.54, 0.42, 0.33],
        cross_shape: [1.0, 1.0, 0.09, 0.06],
        focus,
        color_a: [0.19, 0.135, 0.085],
        color_b: [0.28, 0.20, 0.13],
        rough: 0.90,
        blend_group: 21,
        blend_k: 0.18,
        mat: TSplineMatTag::WoodBark,
        detail_amp: 0.54,
        detail_freq: 8.5,
        cast_shadow: true,
        ..Default::default()
    });

    // 3. Seven Sinuous Grounded Buttress Roots (`blend_group = 21`) undulating over the mossy root knoll
    for ri in 0..7usize {
        let ang = (ri as f32) * 0.8976 + 0.24 + ((ri % 2) as f32) * 0.10;
        let (sr, cr) = ang.sin_cos();
        let rad_out = 2.05 + ((ri % 3) as f32) * 0.34;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [cr * 0.18, 1.08, sr * 0.18],
            cp1: [cr * 0.56, 0.50, sr * 0.56],
            cp2: [cr * 1.18 + sr * 0.16, 0.16, sr * 1.18 - cr * 0.16],
            cp3: [cr * rad_out, -0.18, sr * rad_out],
            radii: [0.36, 0.28, 0.17, 0.055],
            cross_shape: [0.86, 1.22, 0.06, 0.0],
            focus,
            color_a: [0.20, 0.14, 0.088],
            color_b: [0.15, 0.23, 0.088],
            rough: 0.88,
            blend_group: 21,
            blend_k: 0.20,
            mat: TSplineMatTag::WoodBark,
            detail_amp: 0.42,
            detail_freq: 9.0,
            cast_shadow: true,
            ..Default::default()
        });
    }

    // 4. Six Gnarled Boughs -> 12 Sinuous Secondary Limbs -> 12 Tertiary Twigs -> 24 Optimal Botanical Canopy Clusters
    let golden_ang = 2.3999632_f32;
    let bough_origins = [
        [0.02_f32, 2.82, 0.04],
        [0.05, 3.04, -0.02],
        [-0.04, 3.22, 0.05],
        [0.04, 3.34, -0.04],
        [-0.02, 3.44, 0.02],
        [0.01, 3.52, -0.01],
    ];
    for bi in 0..6usize {
        let fb = bi as f32;
        let az = fb * golden_ang + 0.32;
        let (sb, cb) = az.sin_cos();
        let b_len = 2.65 - (bi as f32) * 0.12;
        let elev = 1.55 + (bi as f32) * 0.28;
        let sway_b = hf_cantilever_sway_f32(1.0, fast_sin(time * 1.85 + fb * 1.1), focus) * 0.14;
        let b0 = bough_origins[bi];
        let b1 = [b0[0] + cb * (b_len * 0.36) - sb * 0.18, b0[1] + elev * 0.38, b0[2] + sb * (b_len * 0.36) + cb * 0.18];
        let b2 = [b0[0] + cb * (b_len * 0.72) + sway_b, b0[1] + elev * 0.78, b0[2] + sb * (b_len * 0.72)];
        let b3 = [b0[0] + cb * b_len + sway_b * 1.4, b0[1] + elev, b0[2] + sb * b_len];
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: b0,
            cp1: b1,
            cp2: b2,
            cp3: b3,
            radii: [0.26, 0.19, 0.13, 0.082],
            focus,
            color_a: [0.22, 0.155, 0.095],
            color_b: [0.29, 0.21, 0.135],
            rough: 0.86,
            blend_group: 21,
            blend_k: 0.10,
            mat: TSplineMatTag::WoodBark,
            detail_amp: 0.32,
            detail_freq: 9.0,
            cast_shadow: true,
            ..Default::default()
        });

        for si in 0..2usize {
            let s_frac = 0.50 + (si as f32) * 0.36;
            let s_az = az + ((si as f32) - 0.5) * 1.05;
            let (ss, cs) = s_az.sin_cos();
            let sb0 = [
                b0[0] + (b3[0] - b0[0]) * s_frac,
                b0[1] + (b3[1] - b0[1]) * s_frac,
                b0[2] + (b3[2] - b0[2]) * s_frac,
            ];
            let s_len = 1.45 + ((si + bi) % 2) as f32 * 0.36;
            let hov_v = sub3(sb0, hover_world);
            let imp = hf_impulse_falloff_f32(dot3(hov_v, hov_v), 9.0, focus) * hover_strength;
            let part = add3(mul3(norm3(hov_v), imp * 0.34), mul3(hover_vel, imp * 0.045));
            let sb3 = [
                sb0[0] + cs * s_len + sway_b * 1.8 + part[0],
                sb0[1] + 0.72 + (si as f32) * 0.32 + part[1],
                sb0[2] + ss * s_len + part[2],
            ];
            let sb1 = [
                sb0[0] + (sb3[0] - sb0[0]) * 0.42 + sway_b * 0.5,
                sb0[1] + (sb3[1] - sb0[1]) * 0.46 + 0.14,
                sb0[2] + (sb3[2] - sb0[2]) * 0.42,
            ];
            let sb2 = [
                sb0[0] + (sb3[0] - sb0[0]) * 0.76 + sway_b,
                sb0[1] + (sb3[1] - sb0[1]) * 0.80 + 0.08,
                sb0[2] + (sb3[2] - sb0[2]) * 0.76,
            ];
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: sb0,
                cp1: sb1,
                cp2: sb2,
                cp3: sb3,
                radii: [0.11, 0.085, 0.058, 0.036],
                focus,
                color_a: [0.23, 0.16, 0.10],
                color_b: [0.30, 0.22, 0.14],
                rough: 0.84,
                blend_group: 21,
                blend_k: 0.055,
                mat: TSplineMatTag::WoodBark,
                cast_shadow: false,
                ..Default::default()
            });

            // Tertiary twig extending into outer sunlit leaf spray
            let tw_az = s_az + if (si & 1) == 0 { 0.48 } else { -0.48 };
            let tw3 = [
                sb3[0] + tw_az.cos() * 0.85 + sway_b * 1.2 + part[0] * 0.4,
                sb3[1] + 0.46 + part[1] * 0.4,
                sb3[2] + tw_az.sin() * 0.85 + part[2] * 0.4,
            ];
            let (tw1, tw2) = linear_cp(sb2, tw3);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: sb2,
                cp1: tw1,
                cp2: tw2,
                cp3: tw3,
                radii: [0.054, 0.038, 0.025, 0.015],
                focus,
                color_a: [0.24, 0.17, 0.11],
                color_b: [0.30, 0.22, 0.15],
                rough: 0.82,
                blend_group: 21,
                blend_k: 0.04,
                mat: TSplineMatTag::WoodBark,
                cast_shadow: false,
                ..Default::default()
            });

            // Multi-Scale Botanical Oak Canopy Cloud (crisply perforated cutout leaves, optimal single-cluster per limb)
            let sun_tier = ((bi as f32) * 0.12 + (si as f32) * 0.28).clamp(0.0, 1.0);
            let col_a = mix3([0.09, 0.23, 0.055], [0.19, 0.40, 0.09], sun_tier);
            let col_b = mix3([0.20, 0.42, 0.10], [0.58, 0.58, 0.14], sun_tier);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [
                    sb3[0] * 0.65 + tw3[0] * 0.35,
                    (sb3[1] * 0.65 + tw3[1] * 0.35) - 0.18,
                    sb3[2] * 0.65 + tw3[2] * 0.35,
                ],
                cp1: [0.0, 1.0, 0.0],
                cp2: [s_az.cos(), 0.0, s_az.sin()],
                cp3: [-0.32, 1.30, 0.0],
                radii: [0.12, 1.38, 1.24, 0.12],
                cross_shape: [1.15, 0.94, 0.05, 0.04],
                focus,
                tjunc: 0.98,
                color_a: col_a,
                color_b: col_b,
                rough: 0.52,
                sss: 0.50,
                detail_freq: 16.0,
                mat: TSplineMatTag::FoliageSss,
                cast_shadow: (si & 1) == 0,
                ..Default::default()
            });

            push_leaf_sheet(
                ts,
                [tw3[0] + s_az.cos() * 0.24, tw3[1] + 0.12, tw3[2] + s_az.sin() * 0.24],
                [s_az.cos() * 0.84, 0.34, s_az.sin() * 0.84],
                0.44,
                0.30,
                0.08,
                1.0,
                col_a,
                col_b,
                0.54,
            );
        }
    }

    // Sunlit Upper Crown Apex Oak Canopy Clouds (5 broad overlapping sun-kissed tiers)
    for ci in 0..5usize {
        let ca = (ci as f32) * 1.2566 + fast_sin(time * 1.35 + ci as f32) * 0.04;
        let rad = 0.85 + (ci % 2) as f32 * 0.52;
        let col_b = mix3([0.28, 0.48, 0.12], [0.68, 0.60, 0.16], (ci as f32) * 0.20);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [ca.cos() * rad, 5.15 + (ci % 3) as f32 * 0.28, ca.sin() * rad],
            cp1: [0.0, 1.0, 0.0],
            cp2: [ca.cos(), 0.0, ca.sin()],
            cp3: [-0.28, 1.15, 0.0],
            radii: [0.10, 1.24, 1.14, 0.10],
            cross_shape: [1.10, 0.96, 0.05, 0.04],
            focus,
            tjunc: 0.98,
            color_a: [0.16, 0.36, 0.09],
            color_b: col_b,
            rough: 0.50,
            sss: 0.54,
            detail_freq: 16.0,
            mat: TSplineMatTag::FoliageSss,
            cast_shadow: false,
            ..Default::default()
        });
        push_leaf_sheet(
            ts,
            [ca.cos() * (rad + 0.48), 5.88 + (ci % 2) as f32 * 0.20, ca.sin() * (rad + 0.48)],
            [ca.cos() * 0.78, 0.52, ca.sin() * 0.78],
            0.42,
            0.29,
            0.07,
            1.0,
            [0.22, 0.42, 0.11],
            col_b,
            0.54,
        );
    }
    push_oak_understory_props(ts, focus, wind_base);
}

fn push_oak_understory_props(ts: &mut HfTSplineSoA, focus: f32, wind_base: f32) {
    // 5. Craggy Moss-Capped Granite Boulders + Wide Low Fern Rosettes + Nurse Log
    for ri in 0..5usize {
        let ang = (ri as f32) * 1.2566 + 0.45;
        let rad = 2.85 + (ri % 3) as f32 * 0.85;
        let rx = ang.cos() * rad;
        let rz = ang.sin() * rad;
        let sc = 0.85 + (ri % 3) as f32 * 0.24;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [rx, -0.36, rz],
            cp1: [0.0, 1.0, 0.0],
            cp2: [ang.cos(), 0.0, ang.sin()],
            cp3: [0.0, 0.68 * sc, 0.0],
            radii: [0.76 * sc, 0.80 * sc, 0.58 * sc, 0.0],
            cross_shape: [1.22, 0.82, 0.04, 0.03],
            focus,
            tjunc: 0.24,
            color_a: [0.22, 0.23, 0.21],
            color_b: [0.30, 0.33, 0.24],
            rough: 0.86,
            detail_amp: 0.30,
            mat: TSplineMatTag::MossStone,
            cast_shadow: false,
            ..Default::default()
        });
        for fi in 0..2usize {
            let fa = ang + (fi as f32 - 0.5) * 0.92;
            push_leaf_sheet(
                ts,
                [rx * 0.82, 0.04, rz * 0.82],
                [fa.cos() * 0.94 + wind_base * 0.5, 0.22 + (fi as f32) * 0.08, fa.sin() * 0.94],
                0.76,
                0.42,
                0.08,
                1.0,
                [0.11, 0.26, 0.06],
                [0.24, 0.44, 0.11],
                0.42,
            );
        }
    }

    // Carved Weathered Mossy Woodland Sanctuary Lantern beside clearing (`[-2.35, 0.0, 1.65]`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [-2.35, -0.05, 1.65],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.86, 0.0],
        radii: [0.34, 0.16, 0.18, 0.28],
        focus,
        color_a: [0.24, 0.26, 0.22],
        color_b: [0.34, 0.36, 0.29],
        rough: 0.84,
        mat: TSplineMatTag::MossStone,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [-2.35, 0.80, 1.65],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.28, 0.0],
        radii: [0.14, 0.18, 0.18, 0.14],
        focus,
        color_a: [1.0, 0.80, 0.42],
        color_b: [1.0, 0.92, 0.64],
        rough: 0.25,
        emissive: 0.85,
        mat: TSplineMatTag::LanternGlow,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [-2.35, 1.06, 1.65],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.24, 0.0],
        radii: [0.36, 0.28, 0.12, 0.0],
        focus,
        color_a: [0.22, 0.25, 0.20],
        color_b: [0.32, 0.35, 0.26],
        rough: 0.82,
        mat: TSplineMatTag::MossStone,
        cast_shadow: false,
        ..Default::default()
    });

    // Fallen Moss-Covered Oak Nurse Log on Foreground Clearing Edge
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [2.45, 0.12, 1.85],
        cp1: [3.10, 0.15, 2.20],
        cp2: [3.85, 0.11, 2.55],
        cp3: [4.55, 0.02, 2.85],
        radii: [0.26, 0.23, 0.19, 0.14],
        focus,
        color_a: [0.19, 0.13, 0.08],
        color_b: [0.25, 0.18, 0.11],
        rough: 0.90,
        mat: TSplineMatTag::WoodBark,
        detail_amp: 0.44,
        detail_freq: 8.5,
        cast_shadow: true,
        ..Default::default()
    });
}

pub(crate) fn build_steaming_teapot_tsplines(ts: &mut HfTSplineSoA, time: f32) {
    let focus = 1.32_f32;
    let simmer_s = 0.5 + 0.5 * fast_sin(time * 2.10);
    let simmer_lift = 0.012 * (simmer_s * simmer_s);

    // 1. Grounded Carved Cedar Pavilion Tea Table (Top y=1.13 + Carved Pedestal Base seated at y=0.0)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.24, 0.0, 0.18],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.92, 0.0],
        radii: [1.55, 0.68, 0.62, 1.35],
        focus,
        color_a: [0.14, 0.075, 0.04],
        color_b: [0.20, 0.11, 0.06],
        rough: 0.34,
        clearcoat: 0.30,
        mat: TSplineMatTag::WoodBark,
        detail_amp: 0.08,
        detail_freq: 4.2,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.24, 0.0, 0.18],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.88, 1.13, 0.0],
        radii: [3.45, 3.65, 3.68, 3.60],
        focus,
        color_a: [0.18, 0.10, 0.055],
        color_b: [0.26, 0.145, 0.08],
        rough: 0.24,
        clearcoat: 0.54,
        mat: TSplineMatTag::WoodBark,
        detail_amp: 0.06,
        detail_freq: 4.2,
        cast_shadow: false,
        ..Default::default()
    });
    // Dark Carved Slate Tea Serving Tray seated slightly ABOVE a wider Brushed Brass Outer Lip Ring
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.12, 1.215, 0.0],
        radii: [1.62, 1.64, 1.61, 1.56],
        focus,
        color_a: [0.76, 0.58, 0.26],
        color_b: [0.92, 0.76, 0.40],
        rough: 0.20,
        metal: 0.94,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.135, 1.235, 0.0],
        radii: [1.53, 1.55, 1.51, 1.44],
        focus,
        color_a: [0.11, 0.115, 0.13],
        color_b: [0.165, 0.17, 0.19],
        rough: 0.22,
        clearcoat: 0.58,
        mat: TSplineMatTag::TerraceStone,
        cast_shadow: false,
        ..Default::default()
    });

    // Woven Indigo-Bronze Silk Tea Runner Drape (`BicubicPatch`, 0 triangles) along Left Cedar Table Wing
    push_bicubic_patch(
        ts,
        [-2.78, 1.133, 2.08],
        [-1.82, 1.133, 2.08],
        [-2.78, 1.133, -0.36],
        [-1.82, 1.133, -0.36],
        [
            0.0, 0.48, 0.0,
            0.36, 0.96, 0.36,
            0.0, 0.52, 0.0,
        ],
        0.006,
        0.97,
        0.35,
        [0.055, 0.082, 0.155],
        [0.210, 0.185, 0.125],
        0.74,
        0.02,
        0.04,
        0.72,
        0,
        0.0,
        TSplineMatTag::TunicFabric,
    );

    // 2. Hero Song-Dynasty Longquan Jade-Celadon Porcelain & Brass Utah Teapot (`blend_group = 3`, `smin_hf`)
    // Carved Porcelain Foot Ring
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.22, 1.29, 0.0],
        radii: [0.68, 0.70, 0.67, 0.70],
        focus,
        color_a: [0.15, 0.34, 0.28],
        color_b: [0.22, 0.44, 0.36],
        rough: 0.10,
        clearcoat: 0.90,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    // Rich Smooth-Shouldered Longquan Jade-Celadon Belly (`RevolutionLathe` from y=1.27 to y=2.58)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [1.27, 2.58, 0.0],
        radii: [0.68, 1.32, 1.18, 0.76],
        focus,
        color_a: [0.16, 0.40, 0.33],
        color_b: [0.31, 0.58, 0.48],
        rough: 0.045,
        sss: 0.28,
        clearcoat: 0.99,
        blend_group: 3,
        blend_k: 0.076,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    // Antique Brushed Brass Shoulder Collar Ring
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [2.52, 2.61, 0.0],
        radii: [0.76, 0.81, 0.79, 0.73],
        focus,
        color_a: [0.78, 0.60, 0.28],
        color_b: [0.92, 0.76, 0.42],
        rough: 0.16,
        metal: 0.95,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    // Simmering Domed Jade-Celadon Lid + Sculpted Lotus-Bud Antique Brass Finial Knob
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, simmer_lift, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [2.57, 2.79, 0.0],
        radii: [0.73, 0.67, 0.45, 0.12],
        focus,
        color_a: [0.22, 0.46, 0.38],
        color_b: [0.35, 0.60, 0.50],
        rough: 0.05,
        sss: 0.28,
        clearcoat: 0.99,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, simmer_lift, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [2.76, 3.01, 0.0],
        radii: [0.11, 0.065, 0.155, 0.02],
        focus,
        color_a: [0.78, 0.60, 0.28],
        color_b: [0.94, 0.78, 0.44],
        rough: 0.16,
        metal: 0.95,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });

    // Low-Seated Graceful Gooseneck Pouring Spout sweeping to [2.15, 2.67, 0.0] (exact steam source!)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [0.80, 1.54, 0.0],
        cp1: [1.56, 1.58, 0.0],
        cp2: [1.74, 2.34, 0.0],
        cp3: [2.115, 2.636, 0.0],
        radii: [0.21, 0.145, 0.100, 0.078],
        focus,
        color_a: [0.20, 0.43, 0.35],
        color_b: [0.33, 0.58, 0.48],
        rough: 0.05,
        sss: 0.26,
        clearcoat: 0.99,
        blend_group: 3,
        blend_k: 0.088,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [2.15, 2.67, 0.0],
        cp1: [0.73, 0.68, 0.0],
        cp2: [0.0, 0.0, 1.0],
        cp3: [-0.036, 0.038, 0.0],
        radii: [0.098, 0.106, 0.104, 0.084],
        focus,
        color_a: [0.78, 0.60, 0.28],
        color_b: [0.92, 0.76, 0.42],
        rough: 0.18,
        metal: 0.94,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [2.155, 2.675, 0.0],
        cp1: [0.73, 0.68, 0.0],
        cp2: [0.0, 0.0, 1.0],
        cp3: [-0.008, 0.015, 0.0],
        radii: [0.068, 0.070, 0.070, 0.064],
        focus,
        color_a: [0.06, 0.05, 0.04],
        color_b: [0.08, 0.06, 0.05],
        rough: 0.85,
        mat: TSplineMatTag::TerraceStone,
        cast_shadow: false,
        ..Default::default()
    });

    // Arched Scroll Teapot Handle (`SweptTube`, `blend_group = 3`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [-0.74, 2.34, 0.0],
        cp1: [-1.76, 2.34, 0.0],
        cp2: [-1.84, 1.56, 0.0],
        cp3: [-0.84, 1.50, 0.0],
        radii: [0.098, 0.108, 0.104, 0.092],
        cross_shape: [0.85, 1.15, 0.0, 0.0],
        focus,
        color_a: [0.23, 0.45, 0.37],
        color_b: [0.33, 0.56, 0.46],
        rough: 0.07,
        sss: 0.22,
        clearcoat: 0.98,
        blend_group: 3,
        blend_k: 0.075,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    push_tea_ceremony_props(ts, time, focus);
}

fn push_tea_ceremony_props(ts: &mut HfTSplineSoA, time: f32, focus: f32) {
    // 3. Indigo Porcelain Tea Caddy + Grounded Carved Bamboo Scoop (`chashaku`) + Matching Jade Teacup & Saucer
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [-2.12, 1.13, -1.12],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.96, 0.0],
        radii: [0.34, 0.46, 0.44, 0.25],
        focus,
        color_a: [0.14, 0.24, 0.44],
        color_b: [0.22, 0.34, 0.56],
        rough: 0.09,
        clearcoat: 0.96,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [-2.12, 2.08, -1.12],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.14, 0.0],
        radii: [0.28, 0.29, 0.26, 0.16],
        focus,
        color_a: [0.78, 0.60, 0.28],
        color_b: [0.92, 0.76, 0.42],
        rough: 0.18,
        metal: 0.94,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    // Grounded Carved Bamboo Tea Scoop (`chashaku`) resting cleanly ON the slate tray surface (y=1.245)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [-1.18, 1.245, 0.78],
        cp1: [-0.94, 1.248, 0.94],
        cp2: [-0.68, 1.252, 1.08],
        cp3: [-0.46, 1.275, 1.18],
        radii: [0.018, 0.022, 0.028, 0.044],
        cross_shape: [1.2, 0.45, 0.0, 0.0],
        focus,
        color_a: [0.46, 0.32, 0.16],
        color_b: [0.62, 0.44, 0.22],
        rough: 0.34,
        clearcoat: 0.22,
        mat: TSplineMatTag::WoodBark,
        detail_freq: 4.0,
        cast_shadow: false,
        ..Default::default()
    });

    // Companion Matching Jade-Celadon Teacup & Saucer at [1.79, 1.13, 1.12]
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [1.79, 1.13, 1.12],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.10, 0.0],
        radii: [0.36, 0.54, 0.60, 0.58],
        focus,
        color_a: [0.24, 0.46, 0.38],
        color_b: [0.35, 0.59, 0.49],
        rough: 0.07,
        clearcoat: 0.96,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [1.79, 1.19, 1.12],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.28, 0.0],
        radii: [0.24, 0.36, 0.41, 0.43],
        focus,
        color_a: [0.24, 0.46, 0.38],
        color_b: [0.36, 0.60, 0.50],
        rough: 0.06,
        sss: 0.26,
        clearcoat: 0.98,
        blend_group: 4,
        blend_k: 0.020,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: true,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [1.79, 1.468, 1.12],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [-0.012, 0.016, 0.0],
        radii: [0.36, 0.38, 0.38, 0.36],
        focus,
        color_a: [0.22, 0.068, 0.010],
        color_b: [0.42, 0.16, 0.024],
        rough: 0.035,
        clearcoat: 0.99,
        mat: TSplineMatTag::TeaLiquid,
        cast_shadow: false,
        ..Default::default()
    });
    // Delicate Gold Rim Inlay on Celadon Teacup
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [1.79, 1.462, 1.12],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 0.018, 0.0],
        radii: [0.425, 0.436, 0.432, 0.416],
        focus,
        color_a: [0.78, 0.60, 0.28],
        color_b: [0.92, 0.76, 0.42],
        rough: 0.18,
        metal: 0.94,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [2.14, 1.44, 1.12],
        cp1: [2.44, 1.46, 1.12],
        cp2: [2.42, 1.24, 1.12],
        cp3: [2.10, 1.25, 1.12],
        radii: [0.032, 0.036, 0.036, 0.030],
        focus,
        color_a: [0.24, 0.46, 0.38],
        color_b: [0.35, 0.59, 0.49],
        rough: 0.07,
        clearcoat: 0.96,
        blend_group: 4,
        blend_k: 0.022,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: false,
        ..Default::default()
    });
    push_plum_sakura_branch(ts, time, focus);
}

fn push_plum_sakura_branch(ts: &mut HfTSplineSoA, time: f32, focus: f32) {
    // 4. Overhanging Gnarled Plum-Wood Sakura Branch extending cleanly from off-frame left + Clustered Blossoms
    let sak_sway = hf_cantilever_sway_f32(1.0, fast_sin(time * 1.45), focus) * 0.08;
    let sak0 = [-5.80_f32, 4.35, -1.55];
    let sak1 = [-3.95, 3.60 + sak_sway * 0.3, -1.32];
    let sak2 = [-2.50, 3.38 + sak_sway * 0.6, -1.08];
    let sak3 = [-1.42, 3.58 + sak_sway, -0.84];
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: sak0,
        cp1: sak1,
        cp2: sak2,
        cp3: sak3,
        radii: [0.11, 0.080, 0.048, 0.022],
        focus,
        color_a: [0.14, 0.085, 0.070],
        color_b: [0.22, 0.14, 0.11],
        rough: 0.80,
        mat: TSplineMatTag::WoodBark,
        detail_amp: 0.32,
        detail_freq: 8.5,
        cast_shadow: false,
        ..Default::default()
    });
    let sak_b0 = [-2.85_f32, 3.40 + sak_sway * 0.35, -1.20];
    let sak_b3 = [-1.92_f32, 2.92 + sak_sway * 0.85, -0.86];
    let (sb_c1, sb_c2) = linear_cp(sak_b0, sak_b3);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: sak_b0,
        cp1: sb_c1,
        cp2: sb_c2,
        cp3: sak_b3,
        radii: [0.050, 0.036, 0.024, 0.012],
        focus,
        color_a: [0.15, 0.09, 0.075],
        color_b: [0.24, 0.15, 0.12],
        rough: 0.78,
        mat: TSplineMatTag::WoodBark,
        cast_shadow: false,
        ..Default::default()
    });
    let blossom_anchors = [
        [-2.85_f32, 3.42 + sak_sway * 0.3, -1.16],
        [-2.25, 3.46 + sak_sway * 0.6, -1.00],
        [-1.72, 3.55 + sak_sway * 0.8, -0.88],
        [-1.38, 3.60 + sak_sway, -0.80],
        [-2.30, 3.10 + sak_sway * 0.6, -1.00],
        [-1.90, 2.90 + sak_sway * 0.85, -0.84],
    ];
    for (fi, &bp) in blossom_anchors.iter().enumerate() {
        for &sub in &[-0.55_f32, 0.55] {
            let ang = (fi as f32) * 1.15 + sub + fast_sin(time * 1.6 + fi as f32) * 0.15;
            push_leaf_sheet(
                ts,
                bp,
                [ang.cos() * 0.55 + 0.18, 0.42 + sub * 0.35, 0.72],
                0.22,
                0.22,
                0.05,
                3.0,
                [0.95, 0.66, 0.76],
                [1.0, 0.91, 0.95],
                0.70,
            );
        }
    }

    // Natural Arching Bamboo Sanctuary Grove + Lush Multi-Leaf Sprays + Full Grounded Stone Toro Lanterns
    let bamboo_roots = [[-4.5_f32, -5.5], [-3.4, -5.8], [-2.5, -5.6], [2.6, -5.6], [3.7, -5.8], [4.7, -5.4]];
    for (bi, &[bx, bz]) in bamboo_roots.iter().enumerate() {
        let lean = ((bi as f32) - 2.5) * 0.06;
        let sway = lean + hf_cantilever_sway_f32(1.0, fast_sin(time * 1.35 + (bi as f32) * 0.8), focus) * 0.16;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [bx, -0.10, bz],
            cp1: [bx + sway * 0.35, 1.50, bz - 0.06],
            cp2: [bx + sway * 0.72, 3.10, bz + sway * 0.10],
            cp3: [bx + sway * 1.15, 4.70, bz + sway * 0.18],
            radii: [0.105, 0.092, 0.080, 0.066],
            focus,
            color_a: [0.16, 0.30, 0.11],
            color_b: [0.26, 0.42, 0.16],
            rough: 0.34,
            clearcoat: 0.30,
            sss: 0.14,
            mat: TSplineMatTag::BambooStalk,
            cast_shadow: false,
            ..Default::default()
        });
        for li in 0..3usize {
            let lf = li as f32;
            let hy = 2.55 + lf * 0.58;
            let ang = ((bi as f32) * 1.7 + lf * 1.45).sin() * 0.85;
            let side = if (li & 1) == 0 { -1.0_f32 } else { 1.0_f32 };
            push_leaf_sheet(
                ts,
                [bx + sway * (0.55 + lf * 0.10), hy, bz + 0.08],
                [side * 0.72 + ang * 0.15, -0.52 - lf * 0.06, 0.35],
                0.70,
                0.24,
                0.07,
                1.0,
                [0.16, 0.34, 0.12],
                [0.26, 0.46, 0.17],
                0.40,
            );
        }
    }
    // 6 Floating Pink Cherry Blossom Petals resting gently on pond surface near lily pads (clear of foreground spout!)
    for pi in 0..6usize {
        let pf = pi as f32;
        let px = -3.0 + pf * 1.18 + fast_sin(time * 0.8 + pf) * 0.14;
        let py = 0.045;
        let pz = -5.2 - (pi % 3) as f32 * 0.55;
        push_leaf_sheet(
            ts,
            [px, py, pz],
            [0.45, 0.18, 0.85],
            0.18,
            0.14,
            0.02,
            3.0,
            [0.96, 0.72, 0.80],
            [1.0, 0.88, 0.92],
            0.55,
        );
    }
    // Garden Pond Notched Lotus Pads beyond cedar veranda edge (`z < -4.7`)
    for li in 0..6usize {
        let ang = 1.9 + (li as f32) * 0.42;
        let r = 5.4 + (li % 3) as f32 * 0.75;
        let lx = ang.cos() * r;
        let lz = -r.abs() - 0.4;
        let bob = 0.012 * fast_sin(time * 1.6 + li as f32);
        push_leaf_sheet(
            ts,
            [lx - 0.38, 0.04 + bob, lz],
            [0.0, 0.02, 1.0],
            0.78,
            0.78,
            0.03,
            2.0,
            [0.12, 0.28, 0.12],
            [0.18, 0.36, 0.14],
            0.24,
        );
    }
    // Full Grounded Japanese Stone Garden Lanterns (`Toro`: pedestal foot + column + firebox + warm glow core + pagoda roof + finial)
    for &lx in &[-3.35_f32, 3.45] {
        // Granite base + column shaft (y = 0.0..1.72)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [lx, 0.0, -4.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 1.72, 0.0],
            radii: [0.42, 0.18, 0.20, 0.34],
            cross_shape: [1.0, 1.0, 0.02, 0.0],
            focus,
            color_a: [0.30, 0.30, 0.29],
            color_b: [0.38, 0.38, 0.36],
            rough: 0.78,
            mat: TSplineMatTag::TerraceStone,
            cast_shadow: false,
            ..Default::default()
        });
        // Glowing warm rice-paper firebox lens (y = 1.72..2.22)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [lx, 1.72, -4.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.50, 0.0],
            radii: [0.16, 0.22, 0.22, 0.16],
            focus,
            color_a: [1.0, 0.78, 0.42],
            color_b: [1.0, 0.88, 0.58],
            rough: 0.25,
            emissive: 0.90,
            mat: TSplineMatTag::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });
        // Carved Stone/Bronze Pagoda Eaves Roof & Finial (y = 2.20..2.54)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [lx, 2.20, -4.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.26, 0.0],
            radii: [0.42, 0.34, 0.16, 0.06],
            focus,
            color_a: [0.22, 0.20, 0.18],
            color_b: [0.32, 0.29, 0.26],
            rough: 0.52,
            metal: 0.35,
            mat: TSplineMatTag::BronzeGold,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [lx, 2.45, -4.35],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.12, 0.0],
            radii: [0.07, 0.09, 0.06, 0.02],
            focus,
            color_a: [0.30, 0.26, 0.22],
            color_b: [0.40, 0.34, 0.26],
            rough: 0.42,
            metal: 0.65,
            mat: TSplineMatTag::BronzeGold,
            cast_shadow: false,
            ..Default::default()
        });
    }
}

//! Photoreal EcstaticaHF closed-form T-spline demo worlds (`ecstatica_worlds_demos`):
//! CafeNatter3D, HyperFocalPlay3D, and GlomeHyperFocal3D (`tris=0`, `ellips=0`, `march=0`).

use std::f32::consts::TAU;

use stackc::ecstatica_core::{
    fast_cos, fast_sin, mix3, CameraFrame, LanternLight, RenderParams,
};
use stackc::ecstatica_track::TrackSpline;
use stackc::ecstatica_world_types::{
    apply_cam_orbit, make_world_rp, push_world_bicubic, push_world_lantern, push_world_lathe,
    push_world_ring, push_world_tube, rot_y_pt, WorldBuildCtx, WorldCameraSpec,
};
use stackc::hf_tspline_analytic::{HfTSplineSoA, TSplineMatTag};

fn push_cafe_character(
    ts: &mut HfTSplineSoA,
    pos: [f32; 3],
    yaw: f32,
    coat_a: [f32; 3],
    coat_b: [f32; 3],
    hair_a: [f32; 3],
    hair_b: [f32; 3],
    sip: f32,
    focus: f32,
    grp_body: u16,
    grp_head: u16,
) {
    let pt = |lx: f32, ly: f32, lz: f32| rot_y_pt([pos[0] + lx, pos[1] + ly, pos[2] + lz], pos, yaw);
    // Seated Torso + Sculpted Rounded Shoulder Bar + Bistro Chair Back
    push_world_lathe(
        ts,
        pt(0.0, 0.78, 0.0),
        [0.0, 1.0, 0.0],
        0.0,
        0.68,
        [0.20, 0.17, 0.21, 0.13],
        coat_a,
        coat_b,
        0.46,
        0.0,
        0.18,
        0.14,
        focus,
        grp_body,
        0.042,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_tube(
        ts,
        pt(-0.20, 1.41, 0.0),
        pt(0.20, 1.41, 0.0),
        [0.078, 0.095, 0.095, 0.078],
        coat_a,
        coat_b,
        0.44,
        0.0,
        0.18,
        0.14,
        focus,
        grp_body,
        0.038,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_bicubic(
        ts,
        pt(-0.11, 1.02, 0.15),
        pt(0.11, 1.02, 0.15),
        pt(-0.14, 1.38, 0.14),
        pt(0.14, 1.38, 0.14),
        [0.0, 0.24, 0.0, 0.22, 0.92, 0.22, 0.0, 0.28, 0.0],
        0.012,
        0.92,
        coat_a,
        coat_b,
        0.42,
        0.0,
        0.16,
        0.20,
        0.45,
        focus,
        grp_body,
        0.032,
        TSplineMatTag::TunicFabric,
    );
    // Curved Walnut Bistro Chair Back Behind Character
    push_world_tube(
        ts,
        pt(-0.16, 0.68, -0.25),
        pt(-0.12, 1.28, -0.26),
        [0.035; 4],
        [0.24, 0.13, 0.07],
        [0.34, 0.19, 0.10],
        0.34,
        0.0,
        0.0,
        0.42,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
        true,
    );
    push_world_tube(
        ts,
        pt(0.16, 0.68, -0.25),
        pt(0.12, 1.28, -0.26),
        [0.035; 4],
        [0.24, 0.13, 0.07],
        [0.34, 0.19, 0.10],
        0.34,
        0.0,
        0.0,
        0.42,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
        true,
    );
    push_world_tube(
        ts,
        pt(-0.16, 1.28, -0.24),
        pt(0.16, 1.28, -0.24),
        [0.038; 4],
        [0.26, 0.14, 0.08],
        [0.36, 0.21, 0.11],
        0.32,
        0.0,
        0.0,
        0.44,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
        true,
    );
    // Sculpted Neck & Craniofacial Head (`SkinSss` + Nose + Lips + Zygomatic Cheek + Eye Catchlights)
    push_world_tube(
        ts,
        pt(0.0, 1.46, 0.0),
        pt(0.0, 1.63, 0.01),
        [0.072, 0.064, 0.058, 0.060],
        [0.82, 0.57, 0.45],
        [0.86, 0.61, 0.49],
        0.38,
        0.0,
        0.64,
        0.04,
        focus,
        grp_head,
        0.025,
        TSplineMatTag::SkinSss,
        true,
    );
    push_world_lathe(
        ts,
        pt(0.0, 1.60, 0.02),
        [0.0, 1.0, 0.0],
        0.0,
        0.32,
        [0.095, 0.148, 0.150, 0.088],
        [0.82, 0.57, 0.45],
        [0.86, 0.61, 0.49],
        0.36,
        0.0,
        0.66,
        0.06,
        focus,
        grp_head,
        0.028,
        TSplineMatTag::SkinSss,
        true,
    );
    push_world_tube(
        ts,
        pt(0.0, 1.79, 0.13),
        pt(0.0, 1.73, 0.168),
        [0.012, 0.012, 0.015, 0.012],
        [0.82, 0.57, 0.45],
        [0.88, 0.60, 0.49],
        0.34,
        0.0,
        0.68,
        0.05,
        focus,
        grp_head,
        0.014,
        TSplineMatTag::SkinSss,
        false,
    );
    push_world_tube(
        ts,
        pt(-0.024, 1.685, 0.132),
        pt(0.024, 1.685, 0.132),
        [0.008, 0.012, 0.012, 0.008],
        [0.74, 0.28, 0.28],
        [0.82, 0.34, 0.34],
        0.26,
        0.0,
        0.45,
        0.40,
        focus,
        0,
        0.0,
        TSplineMatTag::Lips,
        false,
    );
    for &side in &[-1.0_f32, 1.0_f32] {
        let c0 = pt(side * 0.035, 1.71, 0.125);
        let c1 = pt(side * 0.095, 1.71, 0.092);
        let c2 = pt(side * 0.038, 1.76, 0.128);
        let c3 = pt(side * 0.098, 1.76, 0.094);
        let (a0, a1) = if side < 0.0 { (c1, c0) } else { (c0, c1) };
        let (b0, b1) = if side < 0.0 { (c3, c2) } else { (c2, c3) };
        push_world_bicubic(
            ts,
            a0,
            a1,
            b0,
            b1,
            [0.0, 0.2, 0.0, 0.2, 0.9, 0.2, 0.0, 0.25, 0.0],
            0.008,
            0.88,
            [0.82, 0.57, 0.45],
            [0.88, 0.63, 0.51],
            0.35,
            0.0,
            0.66,
            0.0,
            0.0,
            focus,
            grp_head,
            0.024,
            TSplineMatTag::SkinSss,
        );
        push_world_lathe(
            ts,
            pt(side * 0.044, 1.78, 0.132),
            [0.0, 1.0, 0.0],
            -0.017,
            0.017,
            [0.008, 0.017, 0.017, 0.008],
            [0.20, 0.34, 0.46],
            [0.94, 0.94, 0.92],
            0.05,
            0.0,
            0.0,
            0.98,
            focus,
            0,
            0.0,
            TSplineMatTag::EyeCornea,
            false,
        );
        // Flowing Shoulder-Length Marschner Hair Waves
        push_world_tube(
            ts,
            pt(side * 0.105, 1.88, 0.0),
            pt(side * 0.145, 1.54, -0.04),
            [0.048, 0.056, 0.046, 0.032],
            hair_a,
            hair_b,
            0.28,
            0.0,
            0.0,
            0.22,
            focus,
            grp_head + 1,
            0.018,
            TSplineMatTag::HairMarschner,
            true,
        );
    }
    push_world_lathe(
        ts,
        pt(0.0, 1.74, -0.02),
        [0.0, 1.0, 0.0],
        0.0,
        0.24,
        [0.145, 0.165, 0.155, 0.06],
        hair_a,
        hair_b,
        0.28,
        0.0,
        0.0,
        0.20,
        focus,
        grp_head + 1,
        0.022,
        TSplineMatTag::HairMarschner,
        true,
    );
    let mug_h = mix3([0.10, 0.94, 0.34], [0.05, 1.60, 0.22], sip);
    push_world_tube(
        ts,
        pt(0.20, 1.32, 0.05),
        pt(mug_h[0], mug_h[1], mug_h[2]),
        [0.056, 0.048, 0.042, 0.036],
        coat_a,
        [0.84, 0.60, 0.48],
        0.42,
        0.0,
        0.45,
        0.08,
        focus,
        grp_body,
        0.02,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_lathe(
        ts,
        pt(mug_h[0], mug_h[1] - 0.05, mug_h[2]),
        [0.0, 1.0, 0.0],
        0.0,
        0.13,
        [0.042, 0.048, 0.048, 0.045],
        [0.24, 0.48, 0.44],
        [0.92, 0.90, 0.86],
        0.10,
        0.0,
        0.12,
        0.92,
        focus,
        0,
        0.0,
        TSplineMatTag::PorcelainGlaze,
        true,
    );
}

pub fn build_cafe_natter(
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams, TrackSpline) {
    ts.clear();
    lanterns.clear();
    let f = ctx.focus;
    let si = ctx.scene_idx % 4;
    let clara_sip = if si == 1 { 0.82 } else { 0.12 * (ctx.time * 1.4).sin().max(0.0) };
    let maeve_sip = if si == 2 { 0.92 } else { 0.10 * (ctx.time * 1.2 + 1.5).sin().max(0.0) };

    // Carved Walnut Pedestal + Cream Marble Bistro Tabletop + Brass Edge Ring + Rectangular Linen Runner
    push_world_lathe(
        ts,
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        0.82,
        [0.42, 0.14, 0.14, 0.36],
        [0.22, 0.12, 0.06],
        [0.34, 0.20, 0.10],
        0.34,
        0.0,
        0.0,
        0.36,
        f,
        0,
        0.0,
        TSplineMatTag::WoodBark,
        true,
    );
    push_world_lathe(
        ts,
        [0.0, 0.80, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        0.08,
        [0.98, 1.02, 1.02, 0.96],
        [0.78, 0.74, 0.68],
        [0.88, 0.84, 0.78],
        0.22,
        0.0,
        0.0,
        0.64,
        f,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
        false,
    );
    push_world_ring(
        ts,
        [0.0, 0.84, 0.0],
        [0.0, 1.0, 0.0],
        1.01,
        0.032,
        [0.82, 0.64, 0.28],
        [0.94, 0.80, 0.42],
        0.18,
        0.88,
        0.80,
        f,
        TSplineMatTag::BrassRim,
    );
    push_world_bicubic(
        ts,
        [-0.32, 0.888, 0.88],
        [0.32, 0.888, 0.88],
        [-0.32, 0.888, -0.88],
        [0.32, 0.888, -0.88],
        [0.0, 0.30, 0.0, 0.25, 0.85, 0.25, 0.0, 0.30, 0.0],
        0.005,
        0.0,
        [0.86, 0.82, 0.74],
        [0.94, 0.90, 0.84],
        0.78,
        0.0,
        0.10,
        0.04,
        0.65,
        f,
        0,
        0.0,
        TSplineMatTag::TunicFabric,
    );
    push_world_lantern(ts, lanterns, [0.0, 1.04, 0.0], 0.075, [1.0, 0.76, 0.36], 6.0, 1.65, f);
    push_world_lantern(ts, lanterns, [-1.8, 2.55, -0.6], 0.16, [1.0, 0.82, 0.48], 8.0, 1.8, f);
    push_world_lantern(ts, lanterns, [1.8, 2.55, -0.6], 0.16, [1.0, 0.82, 0.48], 8.0, 1.8, f);
    for &lx in &[-1.8_f32, 1.8_f32] {
        push_world_tube(
            ts,
            [lx, 2.55, -0.6],
            [lx, 3.65, -0.6],
            [0.014; 4],
            [0.72, 0.56, 0.24],
            [0.92, 0.76, 0.36],
            0.18,
            0.88,
            0.0,
            0.78,
            f,
            0,
            0.0,
            TSplineMatTag::BrassRim,
            false,
        );
    }
    push_world_lathe(
        ts,
        [0.0, 0.89, -0.32],
        [0.0, 1.0, 0.0],
        0.0,
        0.22,
        [0.085, 0.070, 0.055, 0.075],
        [0.74, 0.58, 0.26],
        [0.94, 0.80, 0.40],
        0.16,
        0.88,
        0.0,
        0.82,
        f,
        0,
        0.0,
        TSplineMatTag::BrassRim,
        true,
    );
    for &sx in &[-0.64_f32, 0.64_f32] {
        push_world_lathe(
            ts,
            [sx, 0.885, 0.16],
            [0.0, 1.0, 0.0],
            0.0,
            0.018,
            [0.05, 0.09, 0.105, 0.095],
            [0.86, 0.88, 0.84],
            [0.96, 0.96, 0.94],
            0.08,
            0.0,
            0.12,
            0.94,
            f,
            0,
            0.0,
            TSplineMatTag::PorcelainGlaze,
            true,
        );
        push_world_lathe(
            ts,
            [sx, 0.90, 0.16],
            [0.0, 1.0, 0.0],
            0.0,
            0.085,
            [0.036, 0.046, 0.052, 0.050],
            [0.24, 0.48, 0.44],
            [0.92, 0.90, 0.86],
            0.08,
            0.0,
            0.14,
            0.94,
            f,
            0,
            0.0,
            TSplineMatTag::PorcelainGlaze,
            true,
        );
    }

    push_cafe_character(
        ts,
        [-1.08, 0.0, 0.12],
        1.28,
        [0.12, 0.36, 0.40],
        [0.18, 0.48, 0.52],
        [0.24, 0.14, 0.09],
        [0.38, 0.22, 0.13],
        clara_sip,
        f,
        1,
        2,
    );
    push_cafe_character(
        ts,
        [1.08, 0.0, 0.12],
        -1.28,
        [0.64, 0.24, 0.18],
        [0.78, 0.34, 0.24],
        [0.52, 0.24, 0.10],
        [0.72, 0.36, 0.16],
        maeve_sip,
        f,
        4,
        5,
    );

    let base_cam = match si {
        1 => WorldCameraSpec { eye: [0.45, 1.72, 2.15], target: [-0.95, 1.56, 0.10], fov_deg: 36.0, focal_dist: 2.4 },
        2 => WorldCameraSpec { eye: [-0.45, 1.72, 2.15], target: [0.95, 1.56, 0.10], fov_deg: 36.0, focal_dist: 2.4 },
        3 => WorldCameraSpec { eye: [1.85, 2.38, 4.05], target: [0.0, 1.24, 0.0], fov_deg: 44.0, focal_dist: 4.3 },
        _ => WorldCameraSpec { eye: [1.55, 2.22, 3.65], target: [0.0, 1.24, 0.0], fov_deg: 44.0, focal_dist: 3.9 },
    };
    let dusk = si == 3 || (ctx.mood_idx % 3) == 2;
    let cspec = apply_cam_orbit(base_cam, ctx, 0.45);
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let rp = make_world_rp(
        3,
        if dusk { 2 } else { ctx.mood_idx % 3 },
        dusk,
        if dusk { [-0.46, 0.24, -0.82] } else { [0.54, 0.46, 0.62] },
        if dusk { [1.05, 0.72, 0.48] } else { [1.46, 1.28, 1.04] },
        if dusk { [0.08, 0.10, 0.20] } else { [0.16, 0.36, 0.68] },
        if dusk { [0.24, 0.18, 0.26] } else { [0.48, 0.66, 0.82] },
        if dusk { [0.18, 0.15, 0.20] } else { [0.38, 0.54, 0.68] },
        &cam,
        cspec.focal_dist,
        ctx.time,
        ctx.ecc,
        f,
    );
    (cam, rp, TrackSpline::empty())
}

pub fn build_hyperfocal_play(
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams, TrackSpline) {
    ts.clear();
    lanterns.clear();
    let si = ctx.scene_idx % 4;
    let f = [1.52_f32, 0.49, 1.73, 0.72][si] * (0.9 + 0.1 * fast_sin(ctx.time * 0.6));
    let t = ctx.time;

    // Honed Basalt Observatory Pedestal + Hyperbolic BicubicPatch Saddle + Hollow Confocal Brass Astrolabe Rings
    push_world_lathe(
        ts,
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        0.72,
        [1.75, 1.55, 1.48, 1.52],
        [0.09, 0.10, 0.12],
        [0.16, 0.18, 0.22],
        0.28,
        0.15,
        0.0,
        0.48,
        f,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
        true,
    );
    push_world_lathe(
        ts,
        [0.0, 0.72, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        0.52,
        [0.64, 0.34, 0.28, 0.46],
        [0.72, 0.56, 0.24],
        [0.92, 0.78, 0.42],
        0.18,
        0.88,
        0.0,
        0.82,
        f,
        0,
        0.0,
        TSplineMatTag::BrassRim,
        true,
    );
    push_world_bicubic(
        ts,
        [-1.35, 1.24, -1.35],
        [1.35, 1.24, -1.35],
        [-1.35, 1.24, 1.35],
        [1.35, 1.24, 1.35],
        [0.75, -0.35, 0.75, -0.35, 0.05, -0.35, 0.75, -0.35, 0.75],
        0.46 + 0.08 * fast_sin(t + (si as f32)),
        0.96,
        [0.16, 0.42, 0.68],
        [0.92, 0.68, 0.28],
        0.14,
        0.65,
        0.10,
        0.88,
        0.35,
        f,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
    );
    for ri in 0..3usize {
        let ang = t * (0.45 + 0.22 * (ri as f32)) + (ri as f32) * 1.05;
        let ax = [ang.sin(), 0.65, ang.cos()];
        let r_m = 1.24 - (ri as f32) * 0.24;
        push_world_ring(
            ts,
            [0.0, 2.25, 0.0],
            ax,
            r_m,
            0.048,
            [0.84, 0.66, 0.28],
            [0.96, 0.84, 0.46],
            0.16,
            0.92,
            0.84,
            f,
            TSplineMatTag::BrassRim,
        );
    }
    let sep = 0.72 + 0.28 * (si as f32) * 0.25;
    push_world_lantern(ts, lanterns, [-sep, 2.25, 0.0], 0.16, [0.42, 0.94, 1.24], 9.0, 2.2, f);
    push_world_lantern(ts, lanterns, [sep, 2.25, 0.0], 0.16, [1.22, 0.76, 0.34], 9.0, 2.2, f);

    let cspec = apply_cam_orbit(
        WorldCameraSpec {
            eye: [2.15, 2.75, 4.95],
            target: [0.0, 1.85, 0.0],
            fov_deg: 46.0,
            focal_dist: 5.4,
        },
        ctx,
        0.55,
    );
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let night = (ctx.mood_idx % 3) == 2 || si == 1;
    let rp = make_world_rp(
        1,
        ctx.mood_idx % 3,
        night,
        [0.48, 0.76, 0.44],
        [1.48, 1.38, 1.22],
        [0.14, 0.24, 0.42],
        [0.42, 0.50, 0.60],
        [0.24, 0.26, 0.32],
        &cam,
        cspec.focal_dist,
        ctx.time,
        f,
        f,
    );
    (cam, rp, TrackSpline::empty())
}

pub fn build_glome_hyperfocal(
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams, TrackSpline) {
    ts.clear();
    lanterns.clear();
    let si = ctx.scene_idx % 6;
    let e = [1.62_f32, 0.66, 1.52, 0.83, 1.65, 0.58][si];
    let t = ctx.time;

    push_world_lathe(
        ts,
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        0.65,
        [1.82, 1.62, 1.54, 1.58],
        [0.10, 0.11, 0.14],
        [0.20, 0.22, 0.26],
        0.24,
        0.22,
        0.0,
        0.58,
        e,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
        true,
    );
    push_world_bicubic(
        ts,
        [-1.4, 0.65, -1.4],
        [1.4, 0.65, -1.4],
        [-1.4, 0.65, 1.4],
        [1.4, 0.65, 1.4],
        [0.0, 0.42, 0.0, 0.42, -0.35, 0.42, 0.0, 0.42, 0.0],
        0.34,
        0.96,
        [0.18, 0.34, 0.56],
        [0.64, 0.48, 0.86],
        0.16,
        0.48,
        0.18,
        0.84,
        0.42,
        e,
        0,
        0.0,
        TSplineMatTag::CanopyGlass,
    );
    // 6 True Hollow Hopf Fibration Rings on S3 -> R3 Stereographic Projection (`SO(4)` Isoclinic Spin)
    let center = [0.0_f32, 2.28, 0.0];
    for ki in 0..6usize {
        let phi = (ki as f32) * (TAU / 6.0) + t * 0.45;
        let tilt = 0.52 + 0.18 * fast_sin(t * 0.7 + (ki as f32));
        let ax = [phi.cos() * tilt.sin(), tilt.cos(), phi.sin() * tilt.sin()];
        let r = 1.08 + 0.14 * fast_sin((ki as f32) + e);
        let col_a = mix3([0.24, 0.72, 0.96], [0.96, 0.62, 0.26], (ki as f32) / 5.0);
        push_world_ring(
            ts,
            center,
            ax,
            r,
            0.056,
            col_a,
            [0.98, 0.90, 0.58],
            0.14,
            0.84,
            0.88,
            e,
            TSplineMatTag::BrassRim,
        );
    }
    push_world_lantern(ts, lanterns, center, 0.24, [0.96, 0.88, 0.62], 10.0, 2.4, e);
    push_world_lantern(ts, lanterns, [1.22 * fast_cos(t), 2.28, 1.22 * fast_sin(t)], 0.11, [0.42, 0.92, 1.28], 6.0, 1.6, e);
    push_world_lantern(ts, lanterns, [-1.22 * fast_cos(t), 2.28, -1.22 * fast_sin(t)], 0.11, [1.22, 0.52, 0.88], 6.0, 1.6, e);

    let zoom = if si == 4 { 0.65 } else { 1.0 };
    let cspec = apply_cam_orbit(
        WorldCameraSpec {
            eye: [-2.10, 2.75, 4.95 * zoom],
            target: center,
            fov_deg: 46.0,
            focal_dist: 5.4 * zoom,
        },
        ctx,
        0.55,
    );
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let abyss = si == 5 || (ctx.mood_idx % 3) == 2;
    let rp = make_world_rp(
        1,
        if abyss { 2 } else { ctx.mood_idx % 3 },
        abyss,
        [0.42, 0.78, 0.45],
        [1.42, 1.34, 1.26],
        if abyss { [0.04, 0.06, 0.16] } else { [0.16, 0.26, 0.46] },
        [0.36, 0.42, 0.54],
        [0.20, 0.22, 0.28],
        &cam,
        cspec.focal_dist,
        ctx.time,
        e,
        e,
    );
    (cam, rp, TrackSpline::empty())
}

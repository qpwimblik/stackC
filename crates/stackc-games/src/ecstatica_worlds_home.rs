//! Photoreal EcstaticaHF closed-form T-spline worlds (`ecstatica_worlds_home`):
//! Bark Manor 3D, Clover Glen 3D, and Whisker Isle 3D (`tris=0`, `ellips=0`, `march=0`).

use std::f32::consts::TAU;

use stackc::ecstatica_core::{
    fast_sin, mix3, mul3, CameraFrame, LanternLight, RenderParams,
};
use stackc::ecstatica_track::TrackSpline;
use stackc::ecstatica_world_types::{
    apply_cam_orbit, make_world_rp, push_world_bicubic, push_world_lantern, push_world_lathe,
    push_world_leaf, push_world_ring, push_world_tube, rot_y_pt, WorldBuildCtx, WorldCameraSpec,
};
use stackc::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};

fn push_spotted_dog(
    ts: &mut HfTSplineSoA,
    pos: [f32; 3],
    yaw: f32,
    action_t: f32,
    focus: f32,
) {
    let pt = |lx: f32, ly: f32, lz: f32| rot_y_pt([pos[0] + lx, pos[1] + ly, pos[2] + lz], pos, yaw);
    let bounce = (action_t * 6.0).sin().abs() * 0.14;
    let wag = fast_sin(action_t * 11.0 + 1.2) * 0.18;
    let body_y = 0.46 + bounce;
    push_world_tube(
        ts,
        pt(0.0, body_y, -0.34),
        pt(0.0, body_y + 0.04, 0.30),
        [0.18, 0.21, 0.22, 0.17],
        [0.94, 0.93, 0.91],
        [0.86, 0.85, 0.82],
        0.54,
        0.0,
        0.22,
        0.08,
        focus,
        1,
        0.04,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_tube(
        ts,
        pt(0.0, body_y + 0.04, 0.24),
        pt(0.0, body_y + 0.28, 0.42),
        [0.14, 0.13, 0.12, 0.11],
        [0.95, 0.94, 0.92],
        [0.88, 0.87, 0.85],
        0.52,
        0.0,
        0.24,
        0.06,
        focus,
        1,
        0.04,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_tube(
        ts,
        pt(0.0, body_y + 0.17, 0.30),
        pt(0.0, body_y + 0.21, 0.34),
        [0.15, 0.15, 0.15, 0.14],
        [0.78, 0.16, 0.14],
        [0.88, 0.72, 0.28],
        0.28,
        0.35,
        0.0,
        0.35,
        focus,
        0,
        0.0,
        TSplineMatTag::BrassRim,
        false,
    );
    // Dalmatian Head Crown (`tjunc=0.96`) + Muzzle + Nose + Floppy Ears + Eyes
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: pt(0.0, body_y + 0.23, 0.42),
        cp1: [0.0, 1.0, 0.0],
        cp2: [0.0, 0.0, 1.0],
        cp3: [0.0, 0.26, 0.0],
        radii: [0.11, 0.155, 0.15, 0.08],
        focus,
        tjunc: 0.96,
        color_a: [0.94, 0.92, 0.90],
        color_b: [0.88, 0.86, 0.84],
        rough: 0.48,
        sss: 0.28,
        clearcoat: 0.10,
        blend_group: 1,
        blend_k: 0.03,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });
    push_world_tube(
        ts,
        pt(0.0, body_y + 0.31, 0.50),
        pt(0.0, body_y + 0.28, 0.66),
        [0.095, 0.08, 0.068, 0.042],
        [0.93, 0.91, 0.89],
        [0.12, 0.12, 0.14],
        0.42,
        0.0,
        0.30,
        0.18,
        focus,
        1,
        0.025,
        TSplineMatTag::TunicFabric,
        true,
    );
    for &side in &[-1.0_f32, 1.0_f32] {
        push_world_bicubic(
            ts,
            pt(side * 0.12, body_y + 0.41, 0.45),
            pt(side * 0.19, body_y + 0.34, 0.44),
            pt(side * 0.13, body_y + 0.20, 0.46),
            pt(side * 0.21, body_y + 0.17, 0.43),
            [0.0, 0.25, 0.0, 0.20, 0.85, 0.20, 0.0, 0.15, 0.0],
            0.015,
            0.94,
            [0.14, 0.14, 0.16],
            [0.26, 0.26, 0.28],
            0.55,
            0.0,
            0.22,
            0.12,
            0.0,
            focus,
            0,
            0.0,
            TSplineMatTag::HairMarschner,
        );
        push_world_lathe(
            ts,
            pt(side * 0.055, body_y + 0.37, 0.55),
            [0.0, 1.0, 0.0],
            -0.024,
            0.024,
            [0.012, 0.026, 0.026, 0.012],
            [0.08, 0.06, 0.04],
            [0.92, 0.90, 0.88],
            0.06,
            0.0,
            0.0,
            0.96,
            focus,
            0,
            0.0,
            TSplineMatTag::EyeCornea,
            false,
        );
    }
    for &(lx, lz) in &[(-0.11, -0.26), (0.11, -0.26), (-0.11, 0.24), (0.11, 0.24)] {
        push_world_tube(
            ts,
            pt(lx, body_y - 0.04, lz),
            pt(lx, bounce + 0.04, lz + 0.02),
            [0.068, 0.056, 0.048, 0.052],
            [0.93, 0.92, 0.90],
            [0.24, 0.24, 0.26],
            0.52,
            0.0,
            0.20,
            0.06,
            focus,
            1,
            0.02,
            TSplineMatTag::TunicFabric,
            true,
        );
    }
    push_world_tube(
        ts,
        pt(0.0, body_y + 0.05, -0.34),
        pt(wag, body_y + 0.28, -0.58),
        [0.048, 0.036, 0.026, 0.016],
        [0.92, 0.90, 0.88],
        [0.14, 0.14, 0.16],
        0.52,
        0.0,
        0.20,
        0.06,
        focus,
        1,
        0.02,
        TSplineMatTag::TunicFabric,
        true,
    );
}

fn push_bark_manor_arch(
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
    focus: f32,
) {
    // Grounded Rectangular Stone Veranda & Garden Flagstone Walkway (`edge_trim = 0.0`)
    push_world_bicubic(
        ts,
        [-4.8, 0.12, -2.2],
        [4.8, 0.12, -2.2],
        [-4.8, 0.12, -7.2],
        [4.8, 0.12, -7.2],
        [0.0; 9],
        0.004,
        0.0,
        [0.44, 0.46, 0.50],
        [0.54, 0.56, 0.60],
        0.48,
        0.0,
        0.0,
        0.16,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
    );
    push_world_bicubic(
        ts,
        [-1.1, 0.07, 3.8],
        [1.1, 0.07, 3.8],
        [-1.1, 0.11, -2.2],
        [1.1, 0.11, -2.2],
        [0.0; 9],
        0.004,
        0.0,
        [0.48, 0.50, 0.54],
        [0.58, 0.60, 0.64],
        0.52,
        0.0,
        0.0,
        0.12,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
    );
    // Warm Rectangular Stucco Manor Walls (`edge_trim = 0.0`) + Front Flanking Piers
    for &sx in &[-4.2_f32, 4.2_f32] {
        push_world_bicubic(
            ts,
            [sx, 0.12, -2.9],
            [sx, 0.12, -7.0],
            [sx, 5.2, -2.9],
            [sx, 5.2, -7.0],
            [0.0; 9],
            0.004,
            0.0,
            [0.64, 0.58, 0.49],
            [0.72, 0.66, 0.56],
            0.62,
            0.0,
            0.0,
            0.04,
            0.0,
            focus,
            0,
            0.0,
            TSplineMatTag::TerraceStone,
        );
    }
    push_world_bicubic(
        ts,
        [-4.2, 0.12, -7.0],
        [4.2, 0.12, -7.0],
        [-4.2, 5.4, -7.0],
        [4.2, 5.4, -7.0],
        [0.0; 9],
        0.004,
        0.0,
        [0.58, 0.52, 0.44],
        [0.68, 0.62, 0.52],
        0.60,
        0.0,
        0.0,
        0.05,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
    );
    for &(wx0, wx1) in &[(-4.2_f32, -1.45_f32), (1.45_f32, 4.2_f32)] {
        push_world_bicubic(
            ts,
            [wx0, 0.12, -2.9],
            [wx1, 0.12, -2.9],
            [wx0, 5.2, -2.9],
            [wx1, 5.2, -2.9],
            [0.0; 9],
            0.004,
            0.0,
            [0.68, 0.62, 0.53],
            [0.74, 0.68, 0.58],
            0.62,
            0.0,
            0.0,
            0.04,
            0.0,
            focus,
            0,
            0.0,
            TSplineMatTag::TerraceStone,
        );
    }
    // Second Floor Deck + Balcony Pillars + Handrail + Rectangular Gabled Roof (`edge_trim = 0.0`)
    push_world_bicubic(
        ts,
        [-4.1, 2.88, -2.6],
        [4.1, 2.88, -2.6],
        [-4.1, 2.88, -6.9],
        [4.1, 2.88, -6.9],
        [0.0; 9],
        0.004,
        0.0,
        [0.44, 0.30, 0.18],
        [0.54, 0.38, 0.24],
        0.48,
        0.0,
        0.0,
        0.14,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
    );
    for &px in &[-3.8_f32, 3.8_f32] {
        push_world_tube(
            ts,
            [px, 0.12, -2.72],
            [px, 5.15, -2.72],
            [0.14; 4],
            [0.36, 0.22, 0.12],
            [0.46, 0.29, 0.16],
            0.52,
            0.0,
            0.0,
            0.10,
            focus,
            0,
            0.0,
            TSplineMatTag::WoodBark,
            true,
        );
    }
    push_world_tube(
        ts,
        [-3.9, 3.68, -2.70],
        [3.9, 3.68, -2.70],
        [0.085; 4],
        [0.40, 0.25, 0.14],
        [0.50, 0.32, 0.18],
        0.46,
        0.0,
        0.0,
        0.14,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
        false,
    );
    push_world_bicubic(
        ts,
        [-4.7, 5.15, -2.35],
        [4.7, 5.15, -2.35],
        [-4.7, 6.75, -4.9],
        [4.7, 6.75, -4.9],
        [0.0; 9],
        0.02,
        0.0,
        [0.32, 0.19, 0.12],
        [0.44, 0.27, 0.17],
        0.44,
        0.0,
        0.0,
        0.22,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
    );
    // Agility Tunnel + Hurdle + Golden Bone + Warm Hearth & Balcony Lanterns
    for k in 0..4usize {
        let zc = 1.1 + (k as f32) * 0.62;
        let even = (k & 1) == 0;
        let col = if even { [0.16, 0.44, 0.86] } else { [0.92, 0.78, 0.18] };
        push_world_tube(
            ts,
            [-3.9, 0.55, zc],
            [-2.8, 0.55, zc],
            [0.58; 4],
            col,
            mul3(col, 1.12),
            0.34,
            0.0,
            0.0,
            0.35,
            focus,
            0,
            0.0,
            TSplineMatTag::CeramicHull,
            true,
        );
    }
    push_world_tube(
        ts,
        [-2.2, 0.0, 2.75],
        [-2.2, 0.92, 2.75],
        [0.055; 4],
        [0.90; 3],
        [0.90; 3],
        0.35,
        0.0,
        0.0,
        0.25,
        focus,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
        true,
    );
    push_world_tube(
        ts,
        [-0.9, 0.0, 2.75],
        [-0.9, 0.92, 2.75],
        [0.055; 4],
        [0.90; 3],
        [0.90; 3],
        0.35,
        0.0,
        0.0,
        0.25,
        focus,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
        true,
    );
    push_world_tube(
        ts,
        [-2.25, 0.72, 2.75],
        [-0.85, 0.72, 2.75],
        [0.045; 4],
        [0.86, 0.24, 0.16],
        [0.94, 0.90, 0.86],
        0.30,
        0.0,
        0.0,
        0.35,
        focus,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
        false,
    );
    push_world_tube(
        ts,
        [-0.4, 3.24, -3.55],
        [0.4, 3.24, -3.55],
        [0.14, 0.075, 0.075, 0.14],
        [0.94, 0.78, 0.26],
        [1.0, 0.88, 0.42],
        0.16,
        0.82,
        0.0,
        0.72,
        focus,
        0,
        0.0,
        TSplineMatTag::BrassRim,
        false,
    );
    push_world_lantern(ts, lanterns, [0.0, 1.35, -5.8], 0.32, [1.0, 0.62, 0.24], 9.0, 2.2, focus);
    push_world_lantern(ts, lanterns, [-3.35, 3.95, -2.55], 0.16, [1.0, 0.78, 0.42], 6.5, 1.35, focus);
    push_world_lantern(ts, lanterns, [3.35, 3.95, -2.55], 0.16, [1.0, 0.78, 0.42], 6.5, 1.35, focus);
    push_world_bicubic(
        ts,
        [-1.4, 0.03, -0.6],
        [1.4, 0.03, -0.6],
        [-1.4, 0.03, -2.8],
        [1.4, 0.03, -2.8],
        [0.0, 0.25, 0.0, 0.22, 0.85, 0.22, 0.0, 0.25, 0.0],
        0.008,
        0.0,
        [0.64, 0.24, 0.14],
        [0.82, 0.42, 0.24],
        0.82,
        0.0,
        0.08,
        0.04,
        0.72,
        focus,
        0,
        0.0,
        TSplineMatTag::TunicFabric,
    );
}

pub fn build_bark_manor(
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams, TrackSpline) {
    ts.clear();
    lanterns.clear();
    push_bark_manor_arch(ts, lanterns, ctx.focus);
    let dog_pos = match ctx.scene_idx % 4 {
        1 => [0.2 + ctx.player_pos[0] * 0.4, 2.90, -3.9],
        _ => [ctx.player_pos[0] - 0.15, 0.02, ctx.player_pos[2] + 0.35],
    };
    push_spotted_dog(ts, dog_pos, ctx.player_yaw + 0.35, ctx.time + ctx.action_timer, ctx.focus);

    let base_cam = match ctx.scene_idx % 4 {
        0 => WorldCameraSpec { eye: [0.6, 1.65, 4.2], target: [0.0, 1.35, -3.5], fov_deg: 50.0, focal_dist: 6.5 },
        1 => WorldCameraSpec { eye: [2.4, 4.25, 1.8], target: [0.0, 3.45, -3.8], fov_deg: 48.0, focal_dist: 6.2 },
        2 => WorldCameraSpec { eye: [-3.4, 2.35, 6.9], target: [-0.4, 1.85, -1.6], fov_deg: 49.0, focal_dist: 8.8 },
        _ => WorldCameraSpec { eye: [3.6, 2.55, 6.2], target: [0.0, 2.10, -2.4], fov_deg: 49.0, focal_dist: 8.2 },
    };
    let night = (ctx.scene_idx % 4) == 3 || (ctx.mood_idx % 3) == 2;
    let cspec = apply_cam_orbit(base_cam, ctx, 0.35);
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let rp = make_world_rp(
        2,
        if night { 2 } else { ctx.mood_idx % 3 },
        night,
        if night { [-0.48, 0.22, -0.82] } else { [0.56, 0.58, 0.42] },
        if night { [0.64, 0.48, 0.38] } else { [1.55, 1.36, 1.12] },
        if night { [0.04, 0.08, 0.18] } else { [0.18, 0.46, 0.88] },
        if night { [0.16, 0.18, 0.26] } else { [0.56, 0.78, 0.94] },
        if night { [0.14, 0.15, 0.22] } else { [0.46, 0.66, 0.84] },
        &cam,
        cspec.focal_dist,
        ctx.time,
        ctx.ecc,
        ctx.focus,
    );
    (cam, rp, TrackSpline::empty())
}

fn push_clover_trees_and_burrow(
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
    door_open: f32,
    focus: f32,
) {
    // Mossy Emerald Burrow Mound (`RevolutionLathe` dome, grounded hillside) + Circular Brass Frame
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, -5.2],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 3.15, 0.0],
        radii: [4.8, 4.1, 2.5, 0.0],
        focus,
        tjunc: 0.0,
        color_a: [0.14, 0.42, 0.16],
        color_b: [0.24, 0.56, 0.22],
        rough: 0.74,
        sss: 0.18,
        clearcoat: 0.06,
        mat: TSplineMatTag::FoliageSss,
        cast_shadow: true,
        ..Default::default()
    });
    push_world_lantern(ts, lanterns, [0.0, 1.12, -3.65], 0.28, [1.0, 0.72, 0.30], 7.0, 2.2, focus);
    push_world_ring(
        ts,
        [0.0, 1.05, -2.02],
        [0.0, 0.0, 1.0],
        0.96,
        0.10,
        [0.62, 0.46, 0.24],
        [0.78, 0.62, 0.30],
        0.34,
        0.55,
        0.42,
        focus,
        TSplineMatTag::BrassRim,
    );
    let swing = door_open * 1.25;
    let hinge = [-0.82_f32, 1.05, -1.90];
    let d_far = rot_y_pt([0.82, 1.05, -1.90], hinge, -swing);
    push_world_bicubic(
        ts,
        [hinge[0], 0.25, hinge[2]],
        [d_far[0], 0.25, d_far[2]],
        [hinge[0], 1.88, hinge[2]],
        [d_far[0], 1.88, d_far[2]],
        [0.0; 9],
        0.02,
        0.96,
        [0.18, 0.44, 0.22],
        [0.34, 0.22, 0.12],
        0.46,
        0.0,
        0.0,
        0.24,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::WoodBark,
    );
    // Lush Branching Oak & Silver Birch Trees (`3` boughs + `12` golden-angle leaves)
    for &(tx, tz, bark_a, leaf_a) in &[
        (-3.9, -2.8, [0.34, 0.24, 0.14], [0.16, 0.48, 0.16]),
        (3.8, -2.4, [0.74, 0.72, 0.68], [0.24, 0.58, 0.20]),
        (4.5, 1.8, [0.30, 0.20, 0.12], [0.12, 0.44, 0.18]),
    ] {
        push_world_tube(
            ts,
            [tx, 0.0, tz],
            [tx, 2.35, tz],
            [0.32, 0.24, 0.20, 0.14],
            bark_a,
            mix3(bark_a, [0.2, 0.2, 0.2], 0.25),
            0.78,
            0.0,
            0.0,
            0.04,
            focus,
            2,
            0.08,
            TSplineMatTag::WoodBark,
            true,
        );
        for bi in 0..3usize {
            let ba = (bi as f32) * (TAU / 3.0);
            let b_end = [tx + ba.cos() * 0.95, 3.05 + (bi as f32) * 0.12, tz + ba.sin() * 0.95];
            push_world_tube(
                ts,
                [tx, 2.15, tz],
                b_end,
                [0.14, 0.11, 0.08, 0.05],
                bark_a,
                bark_a,
                0.76,
                0.0,
                0.0,
                0.04,
                focus,
                2,
                0.06,
                TSplineMatTag::WoodBark,
                true,
            );
        }
        for li in 0..12usize {
            let ang = (li as f32) * (TAU / 12.0);
            let r_in = 0.20 + 0.32 * ((li % 2) as f32);
            let orig = [tx + ang.cos() * r_in, 2.40 + (li % 3) as f32 * 0.28, tz + ang.sin() * r_in];
            push_world_leaf(
                ts,
                orig,
                [ang.cos(), 0.36 + (li % 2) as f32 * 0.25, ang.sin()],
                1.25,
                1.45,
                0.26,
                0.12,
                leaf_a,
                [0.42, 0.72, 0.24],
                1.0,
            );
        }
    }
    for &(mx, mz, s) in &[(-2.3, 1.3, 1.0), (2.4, 0.8, 0.85), (1.9, 2.4, 0.70)] {
        push_world_tube(
            ts,
            [mx, 0.0, mz],
            [mx, 0.34 * s, mz],
            [0.07 * s, 0.06 * s, 0.05 * s, 0.05 * s],
            [0.92, 0.88, 0.80],
            [0.86, 0.80, 0.70],
            0.55,
            0.0,
            0.25,
            0.08,
            focus,
            0,
            0.0,
            TSplineMatTag::TunicFabric,
            true,
        );
        push_world_lathe(
            ts,
            [mx, 0.30 * s, mz],
            [0.0, 1.0, 0.0],
            0.0,
            0.24 * s,
            [0.24 * s, 0.28 * s, 0.18 * s, 0.04 * s],
            [0.82, 0.18, 0.14],
            [0.96, 0.92, 0.88],
            0.34,
            0.0,
            0.32,
            0.24,
            focus,
            0,
            0.0,
            TSplineMatTag::TunicFabric,
            true,
        );
    }
    // Rectangular Flagstone Path (`edge_trim = 0.0`)
    push_world_bicubic(
        ts,
        [-0.75, 0.04, 4.2],
        [0.75, 0.04, 4.2],
        [-0.75, 0.06, -1.85],
        [0.75, 0.06, -1.85],
        [0.0; 9],
        0.005,
        0.0,
        [0.54, 0.56, 0.58],
        [0.64, 0.66, 0.68],
        0.58,
        0.0,
        0.0,
        0.10,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
    );
}

fn push_leprechaun(
    ts: &mut HfTSplineSoA,
    pos: [f32; 3],
    yaw: f32,
    dance_t: f32,
    focus: f32,
) {
    let hop = (dance_t * 5.2).sin().abs() * 0.18;
    let jig_x = fast_sin(dance_t * 2.6) * 0.22;
    let base = [pos[0] + jig_x, pos[1] + hop, pos[2]];
    let pt = |lx: f32, ly: f32, lz: f32| rot_y_pt([base[0] + lx, base[1] + ly, base[2] + lz], base, yaw);
    push_world_lathe(
        ts,
        pt(0.0, 0.42, 0.0),
        [0.0, 1.0, 0.0],
        0.0,
        0.62,
        [0.24, 0.22, 0.24, 0.16],
        [0.08, 0.46, 0.20],
        [0.14, 0.62, 0.28],
        0.48,
        0.0,
        0.15,
        0.12,
        focus,
        3,
        0.04,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_tube(
        ts,
        pt(-0.22, 0.98, 0.0),
        pt(0.22, 0.98, 0.0),
        [0.085, 0.10, 0.10, 0.085],
        [0.08, 0.46, 0.20],
        [0.14, 0.62, 0.28],
        0.46,
        0.0,
        0.15,
        0.12,
        focus,
        3,
        0.04,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_lathe(
        ts,
        pt(0.0, 1.02, 0.02),
        [0.0, 1.0, 0.0],
        0.0,
        0.34,
        [0.11, 0.175, 0.175, 0.11],
        [0.88, 0.66, 0.54],
        [0.92, 0.70, 0.58],
        0.36,
        0.0,
        0.64,
        0.06,
        focus,
        4,
        0.03,
        TSplineMatTag::SkinSss,
        true,
    );
    for &side in &[-1.0_f32, 1.0_f32] {
        push_world_lathe(
            ts,
            pt(side * 0.052, 1.21, 0.155),
            [0.0, 1.0, 0.0],
            -0.018,
            0.018,
            [0.008, 0.018, 0.018, 0.008],
            [0.18, 0.44, 0.22],
            [0.94, 0.94, 0.92],
            0.06,
            0.0,
            0.0,
            0.96,
            focus,
            0,
            0.0,
            TSplineMatTag::EyeCornea,
            false,
        );
    }
    push_world_tube(
        ts,
        pt(0.0, 1.08, 0.15),
        pt(0.0, 0.90, 0.20),
        [0.11, 0.12, 0.09, 0.04],
        [0.78, 0.34, 0.08],
        [0.90, 0.44, 0.12],
        0.34,
        0.0,
        0.22,
        0.10,
        focus,
        4,
        0.02,
        TSplineMatTag::HairMarschner,
        false,
    );
    // Flat-Brimmed Buckled Emerald Top Hat (`Brim` + `Crown` + `Gold Band`)
    push_world_lathe(
        ts,
        pt(0.0, 1.31, 0.01),
        [0.0, 1.0, 0.0],
        0.0,
        0.045,
        [0.27, 0.29, 0.29, 0.25],
        [0.06, 0.42, 0.16],
        [0.10, 0.54, 0.22],
        0.38,
        0.0,
        0.0,
        0.24,
        focus,
        0,
        0.0,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_lathe(
        ts,
        pt(0.0, 1.35, 0.01),
        [0.0, 1.0, 0.0],
        0.0,
        0.30,
        [0.16, 0.17, 0.185, 0.19],
        [0.06, 0.44, 0.18],
        [0.92, 0.74, 0.22],
        0.34,
        0.20,
        0.0,
        0.28,
        focus,
        0,
        0.0,
        TSplineMatTag::TunicFabric,
        true,
    );
    let swing = fast_sin(dance_t * 5.2) * 0.24;
    for &(sx, k) in &[(-1.0_f32, 1.0_f32), (1.0_f32, -1.0_f32)] {
        push_world_tube(
            ts,
            pt(sx * 0.22, 0.96, 0.0),
            pt(sx * 0.36, 0.72 + swing * k * 0.45, 0.14),
            [0.062, 0.052, 0.046, 0.042],
            [0.08, 0.46, 0.20],
            [0.90, 0.68, 0.56],
            0.44,
            0.0,
            0.35,
            0.08,
            focus,
            3,
            0.02,
            TSplineMatTag::TunicFabric,
            true,
        );
        push_world_tube(
            ts,
            pt(sx * 0.11, 0.44, 0.0),
            pt(sx * 0.12, 0.06 + (swing * k).max(0.0) * 0.4, 0.06),
            [0.072, 0.058, 0.052, 0.062],
            [0.10, 0.38, 0.18],
            [0.24, 0.18, 0.14],
            0.46,
            0.0,
            0.0,
            0.18,
            focus,
            3,
            0.02,
            TSplineMatTag::TunicFabric,
            true,
        );
    }
}

pub fn build_clover_glen(
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams, TrackSpline) {
    ts.clear();
    lanterns.clear();
    let si = ctx.scene_idx % 5;
    let door_open = if matches!(si, 2 | 3) { 1.0 } else { ctx.door_open };
    let dance_t = if si == 1 { ctx.time + 1.4 } else { ctx.time + ctx.action_timer };
    push_clover_trees_and_burrow(ts, lanterns, door_open, ctx.focus);
    let lep_pos = if si == 3 { [0.0, 0.05, -2.55] } else { [ctx.player_pos[0], 0.02, ctx.player_pos[2] + 0.9] };
    push_leprechaun(ts, lep_pos, ctx.player_yaw, dance_t, ctx.focus);

    if si == 4 {
        push_world_ring(
            ts,
            [0.0, 0.6, -7.0],
            [0.0, 0.0, 1.0],
            4.8,
            0.22,
            [0.98, 0.56, 0.42],
            [0.42, 0.88, 0.96],
            0.14,
            0.15,
            0.60,
            ctx.focus,
            TSplineMatTag::LanternGlow,
        );
    }

    let base_cam = match si {
        0 => WorldCameraSpec { eye: [0.3, 2.05, 5.4], target: [0.0, 1.15, -1.6], fov_deg: 50.0, focal_dist: 6.2 },
        1 => WorldCameraSpec { eye: [-2.1, 1.65, 3.8], target: [0.0, 0.95, 0.6], fov_deg: 46.0, focal_dist: 4.0 },
        2 => WorldCameraSpec { eye: [1.6, 1.45, 2.8], target: [0.0, 1.05, -2.0], fov_deg: 46.0, focal_dist: 4.8 },
        3 => WorldCameraSpec { eye: [0.4, 1.25, 0.45], target: [0.0, 1.05, -3.2], fov_deg: 52.0, focal_dist: 3.6 },
        _ => WorldCameraSpec { eye: [3.2, 2.25, 5.6], target: [0.0, 1.25, -2.4], fov_deg: 50.0, focal_dist: 7.4 },
    };
    let dusk = si == 4 || (ctx.mood_idx % 3) == 2;
    let cspec = apply_cam_orbit(base_cam, ctx, 0.35);
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let rp = make_world_rp(
        2,
        if dusk { 1 } else { ctx.mood_idx % 3 },
        dusk,
        if dusk { [-0.62, 0.26, -0.72] } else { [0.58, 0.55, 0.45] },
        if dusk { [1.32, 0.84, 0.52] } else { [1.58, 1.38, 1.14] },
        if dusk { [0.12, 0.14, 0.30] } else { [0.16, 0.48, 0.88] },
        if dusk { [0.48, 0.34, 0.44] } else { [0.56, 0.80, 0.94] },
        if dusk { [0.34, 0.26, 0.36] } else { [0.44, 0.68, 0.84] },
        &cam,
        cspec.focal_dist,
        ctx.time,
        ctx.ecc,
        ctx.focus,
    );
    (cam, rp, TrackSpline::empty())
}

fn push_ginger_cat(ts: &mut HfTSplineSoA, pos: [f32; 3], yaw: f32, time: f32, focus: f32) {
    let pt = |lx: f32, ly: f32, lz: f32| rot_y_pt([pos[0] + lx, pos[1] + ly, pos[2] + lz], pos, yaw);
    push_world_tube(
        ts,
        pt(0.0, 0.26, -0.22),
        pt(0.0, 0.29, 0.20),
        [0.11, 0.13, 0.13, 0.10],
        [0.86, 0.48, 0.18],
        [0.95, 0.84, 0.68],
        0.54,
        0.0,
        0.24,
        0.06,
        focus,
        5,
        0.03,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_lathe(
        ts,
        pt(0.0, 0.32, 0.24),
        [0.0, 1.0, 0.0],
        0.0,
        0.19,
        [0.08, 0.115, 0.11, 0.06],
        [0.88, 0.50, 0.20],
        [0.96, 0.86, 0.72],
        0.48,
        0.0,
        0.28,
        0.08,
        focus,
        5,
        0.025,
        TSplineMatTag::TunicFabric,
        true,
    );
    let sw = fast_sin(time * 3.8) * 0.12;
    push_world_tube(
        ts,
        pt(0.0, 0.28, -0.22),
        pt(sw, 0.48, -0.44),
        [0.036, 0.032, 0.028, 0.020],
        [0.84, 0.46, 0.16],
        [0.94, 0.80, 0.62],
        0.52,
        0.0,
        0.20,
        0.05,
        focus,
        5,
        0.02,
        TSplineMatTag::TunicFabric,
        false,
    );
    for &side in &[-1.0_f32, 1.0_f32] {
        push_world_tube(
            ts,
            pt(side * 0.05, 0.47, 0.22),
            pt(side * 0.09, 0.56, 0.21),
            [0.035, 0.022, 0.012, 0.004],
            [0.86, 0.48, 0.18],
            [0.94, 0.68, 0.62],
            0.48,
            0.0,
            0.35,
            0.05,
            focus,
            5,
            0.015,
            TSplineMatTag::TunicFabric,
            false,
        );
    }
}

pub fn build_whisker_isle(
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams, TrackSpline) {
    ts.clear();
    lanterns.clear();
    let f = ctx.focus;
    push_world_lathe(
        ts,
        [0.0, -0.35, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        1.55,
        [10.2, 8.8, 5.4, 1.6],
        [0.20, 0.52, 0.22],
        [0.78, 0.72, 0.52],
        0.74,
        0.0,
        0.10,
        0.06,
        f,
        0,
        0.0,
        TSplineMatTag::FoliageSss,
        false,
    );
    for r_i in 0..4usize {
        let y0 = 0.65 + (r_i as f32) * 1.05;
        let even = (r_i & 1) == 0;
        let col = if even { [0.84, 0.18, 0.14] } else { [0.94, 0.92, 0.88] };
        push_world_lathe(
            ts,
            [-4.4, y0, -4.6],
            [0.0, 1.0, 0.0],
            0.0,
            1.08,
            [0.86 - (r_i as f32) * 0.10, 0.82 - (r_i as f32) * 0.10, 0.78 - (r_i as f32) * 0.10, 0.74 - (r_i as f32) * 0.10],
            col,
            col,
            0.34,
            0.0,
            0.0,
            0.28,
            f,
            0,
            0.0,
            TSplineMatTag::CeramicHull,
            true,
        );
    }
    push_world_lantern(ts, lanterns, [-4.4, 5.15, -4.6], 0.34, [1.0, 0.84, 0.36], 18.0, 2.8, f);
    // Solid Stucco Island Cottage Walls + Rectangular Pitched Blue Slate Roof (`edge_trim = 0.0`)
    for &(ca, cb, cc, cd) in &[
        ([-2.3, 0.72, 0.78], [-0.3, 0.72, 0.78], [-2.3, 2.02, 0.78], [-0.3, 2.02, 0.78]),
        ([-2.3, 0.72, -0.32], [-0.3, 0.72, -0.32], [-2.3, 2.02, -0.32], [-0.3, 2.02, -0.32]),
        ([-2.3, 0.72, 0.78], [-2.3, 0.72, -0.32], [-2.3, 2.02, 0.78], [-2.3, 2.02, -0.32]),
        ([-0.3, 0.72, 0.78], [-0.3, 0.72, -0.32], [-0.3, 2.02, 0.78], [-0.3, 2.02, -0.32]),
    ] {
        push_world_bicubic(
            ts,
            ca,
            cb,
            cc,
            cd,
            [0.0; 9],
            0.004,
            0.0,
            [0.84, 0.78, 0.68],
            [0.92, 0.86, 0.76],
            0.64,
            0.0,
            0.0,
            0.06,
            0.0,
            f,
            0,
            0.0,
            TSplineMatTag::TerraceStone,
        );
    }
    push_world_bicubic(
        ts,
        [-2.5, 1.98, 0.90],
        [-0.1, 1.98, 0.90],
        [-2.5, 2.68, -0.36],
        [-0.1, 2.68, -0.36],
        [0.0; 9],
        0.02,
        0.0,
        [0.20, 0.34, 0.60],
        [0.30, 0.46, 0.74],
        0.38,
        0.0,
        0.0,
        0.24,
        0.0,
        f,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
    );
    push_world_lantern(ts, lanterns, [-1.3, 1.38, 0.82], 0.14, [1.0, 0.78, 0.38], 5.5, 1.4, f);
    // Solid Rectangular Wooden Pier Deck + Water Pilings (`edge_trim = 0.0`)
    push_world_bicubic(
        ts,
        [4.2, 0.36, 3.6],
        [5.6, 0.36, 3.6],
        [4.2, 0.36, 8.6],
        [5.6, 0.36, 8.6],
        [0.0; 9],
        0.004,
        0.0,
        [0.38, 0.25, 0.14],
        [0.48, 0.32, 0.18],
        0.58,
        0.0,
        0.0,
        0.12,
        0.0,
        f,
        0,
        0.0,
        TSplineMatTag::WoodBark,
    );
    for &(px, pz) in &[(4.25, 4.0), (5.55, 4.0), (4.25, 8.2), (5.55, 8.2)] {
        push_world_tube(
            ts,
            [px, -0.25, pz],
            [px, 0.52, pz],
            [0.09; 4],
            [0.30, 0.20, 0.10],
            [0.40, 0.26, 0.14],
            0.70,
            0.0,
            0.0,
            0.04,
            f,
            0,
            0.0,
            TSplineMatTag::WoodBark,
            true,
        );
    }
    for &sx in &[2.7_f32, 4.1_f32] {
        push_world_tube(
            ts,
            [sx, 0.5, -4.2],
            [sx, 2.65, -4.2],
            [0.14, 0.12, 0.11, 0.11],
            [0.78, 0.18, 0.12],
            [0.84, 0.24, 0.16],
            0.34,
            0.0,
            0.0,
            0.32,
            f,
            0,
            0.0,
            TSplineMatTag::CeramicHull,
            true,
        );
    }
    push_world_tube(
        ts,
        [2.25, 2.62, -4.2],
        [4.55, 2.62, -4.2],
        [0.12, 0.14, 0.14, 0.12],
        [0.82, 0.20, 0.14],
        [0.88, 0.28, 0.18],
        0.30,
        0.0,
        0.0,
        0.36,
        f,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
        true,
    );
    push_world_lantern(ts, lanterns, [3.4, 2.15, -4.2], 0.18, [1.0, 0.72, 0.28], 7.0, 1.5, f);
    for &(px, pz) in &[(-1.5, 3.2), (1.8, 2.4), (5.4, -1.6)] {
        push_world_tube(
            ts,
            [px, 0.4, pz],
            [px + 0.15, 2.45, pz - 0.1],
            [0.12, 0.10, 0.08, 0.06],
            [0.36, 0.26, 0.16],
            [0.44, 0.34, 0.22],
            0.76,
            0.0,
            0.0,
            0.04,
            f,
            0,
            0.0,
            TSplineMatTag::WoodBark,
            true,
        );
        for fi in 0..8usize {
            let a = (fi as f32) * (TAU / 8.0);
            push_world_leaf(
                ts,
                [px + 0.15, 2.45, pz - 0.1],
                [a.cos(), 0.28 - (fi % 2) as f32 * 0.16, a.sin()],
                0.78,
                1.32,
                0.24,
                0.08,
                [0.16, 0.48, 0.18],
                [0.32, 0.64, 0.24],
                1.0,
            );
        }
    }
    push_world_bicubic(
        ts,
        [-0.45, 1.12, 1.75],
        [0.45, 1.12, 1.75],
        [-0.45, 1.12, 0.95],
        [0.45, 1.12, 0.95],
        [0.0, -0.2, 0.0, -0.2, -0.5, -0.2, 0.0, -0.2, 0.0],
        0.04,
        0.0,
        [0.62, 0.46, 0.28],
        [0.72, 0.56, 0.36],
        0.72,
        0.0,
        0.0,
        0.06,
        0.0,
        f,
        0,
        0.0,
        TSplineMatTag::WoodBark,
    );

    let si = ctx.scene_idx % 6;
    let cat_pos = match si {
        2 => [-2.8, 1.05, -2.9],
        3 => [4.9, 0.38, 5.8],
        4 => [3.4, 0.95, -3.2],
        5 => [0.0, 1.12, 1.35],
        _ => [ctx.player_pos[0], 1.12, ctx.player_pos[2] + 1.8],
    };
    push_ginger_cat(ts, cat_pos, ctx.player_yaw + 0.4, ctx.time + ctx.action_timer, f);

    let base_cam = match si {
        0 => WorldCameraSpec { eye: [2.8, 5.2, 11.4], target: [0.0, 1.6, -1.2], fov_deg: 48.0, focal_dist: 12.2 },
        1 => WorldCameraSpec { eye: [-2.6, 2.4, 5.4], target: [0.2, 1.1, 0.4], fov_deg: 48.0, focal_dist: 5.8 },
        2 => WorldCameraSpec { eye: [-0.8, 3.6, 0.2], target: [-4.4, 3.1, -4.6], fov_deg: 48.0, focal_dist: 6.0 },
        3 => WorldCameraSpec { eye: [1.8, 2.1, 9.6], target: [4.8, 0.7, 5.4], fov_deg: 48.0, focal_dist: 5.2 },
        4 => WorldCameraSpec { eye: [1.2, 2.2, 0.4], target: [3.4, 1.8, -4.2], fov_deg: 46.0, focal_dist: 5.0 },
        _ => WorldCameraSpec { eye: [1.1, 2.25, 3.1], target: [0.0, 1.25, 1.35], fov_deg: 42.0, focal_dist: 2.2 },
    };
    let night = (ctx.mood_idx % 3) == 2;
    let cspec = apply_cam_orbit(base_cam, ctx, 0.35);
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let rp = make_world_rp(
        0,
        ctx.mood_idx % 3,
        night,
        if night { [-0.52, 0.28, -0.80] } else { [0.62, 0.52, 0.40] },
        if night { [0.64, 0.56, 0.72] } else { [1.56, 1.38, 1.15] },
        if night { [0.03, 0.06, 0.16] } else { [0.16, 0.46, 0.88] },
        if night { [0.12, 0.18, 0.30] } else { [0.56, 0.80, 0.94] },
        if night { [0.10, 0.14, 0.24] } else { [0.46, 0.68, 0.86] },
        &cam,
        cspec.focal_dist,
        ctx.time,
        ctx.ecc,
        f,
    );
    (cam, rp, TrackSpline::empty())
}

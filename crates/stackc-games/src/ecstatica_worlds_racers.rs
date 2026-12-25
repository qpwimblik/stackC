//! Photoreal EcstaticaHF racing worlds (`ecstatica_worlds_racers`):
//! Tracer 2035 (Wheelless Aero-Hover Grand Prix) and Tracer 2036 (Multi-Focal 4D Glome Racer).

use stackc::ecstatica_core::{
    add3, fast_sin, mul3, CameraFrame, LanternLight, RenderParams,
};
use stackc::ecstatica_track::TrackSpline;
use stackc::ecstatica_world_types::{
    apply_cam_orbit, make_world_rp, push_world_bicubic, push_world_lantern, push_world_lathe,
    push_world_ring, push_world_tube, WorldBuildCtx, WorldCameraSpec,
};
use stackc::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};

fn push_hover_craft(
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
    pos: [f32; 3],
    fwd: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    hull_a: [f32; 3],
    hull_b: [f32; 3],
    glow: [f32; 3],
    focus: f32,
    grp: u16,
    is_2036: bool,
) {
    let pt = |lx: f32, ly: f32, lz: f32| {
        add3(pos, add3(mul3(right, lx), add3(mul3(up, ly), mul3(fwd, lz))))
    };
    // Aerodynamic Flattened Central Fuselage (`cross_shape`) + Sculpted BicubicPatch Nose Cowl
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: pt(0.0, 0.04, -1.38),
        cp1: pt(0.0, 0.06, -0.35),
        cp2: pt(0.0, 0.08, 0.85),
        cp3: pt(0.0, 0.06, 1.92),
        radii: [0.34, 0.56, 0.44, 0.14],
        cross_shape: [1.34, 0.52, 0.0, 0.0],
        focus,
        color_a: hull_a,
        color_b: hull_b,
        rough: 0.14,
        metal: 0.22,
        clearcoat: 0.76,
        blend_group: grp,
        blend_k: 0.16,
        mat: TSplineMatTag::CeramicHull,
        cast_shadow: true,
        ..Default::default()
    });
    push_world_bicubic(
        ts,
        pt(-0.34, 0.24, 0.58),
        pt(0.34, 0.24, 0.58),
        pt(-0.14, 0.12, 1.82),
        pt(0.14, 0.12, 1.82),
        [0.0, 0.36, 0.0, 0.25, 0.98, 0.25, 0.0, 0.20, 0.0],
        0.075,
        0.96,
        hull_b,
        [0.95, 0.93, 0.88],
        0.10,
        0.28,
        0.0,
        0.84,
        0.0,
        focus,
        grp,
        0.14,
        TSplineMatTag::CeramicHull,
    );
    // Seated Aero Pilot Torso + Helmet + Translucent Glass Canopy
    push_world_lathe(
        ts,
        pt(0.0, 0.18, -0.14),
        up,
        0.0,
        0.48,
        [0.18, 0.24, 0.21, 0.12],
        [0.14, 0.24, 0.34],
        [0.88, 0.76, 0.42],
        0.44,
        0.15,
        0.0,
        0.22,
        focus,
        grp,
        0.06,
        TSplineMatTag::TunicFabric,
        true,
    );
    push_world_lathe(
        ts,
        pt(0.0, 0.62, -0.06),
        up,
        -0.14,
        0.16,
        [0.09, 0.16, 0.16, 0.08],
        [0.92, 0.92, 0.94],
        glow,
        0.12,
        0.25,
        0.0,
        0.88,
        focus,
        0,
        0.0,
        TSplineMatTag::CeramicHull,
        true,
    );
    push_world_bicubic(
        ts,
        pt(-0.32, 0.26, -0.05),
        pt(0.32, 0.26, -0.05),
        pt(-0.22, 0.48, 0.74),
        pt(0.22, 0.48, 0.74),
        [0.0, 0.35, 0.0, 0.30, 1.0, 0.30, 0.0, 0.22, 0.0],
        0.14,
        0.96,
        [0.34, 0.72, 0.86],
        [0.58, 0.88, 0.96],
        0.05,
        0.0,
        0.52,
        0.96,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::CanopyGlass,
    );
    // Dorsal Vertical Stabilizer Fin
    push_world_tube(
        ts,
        pt(0.0, 0.18, -1.28),
        pt(0.0, 0.74, -0.82),
        [0.09, 0.08, 0.06, 0.035],
        hull_b,
        glow,
        0.16,
        0.45,
        0.0,
        0.65,
        focus,
        grp,
        0.08,
        TSplineMatTag::BrassRim,
        true,
    );
    for &side in &[-1.0_f32, 1.0_f32] {
        // Horizontal Wing Connecting Struts tying twin ion nacelles into central hull
        push_world_tube(
            ts,
            pt(side * 0.26, 0.03, -0.35),
            pt(side * 0.70, 0.0, -0.38),
            [0.095, 0.085, 0.085, 0.095],
            hull_b,
            hull_a,
            0.18,
            0.35,
            0.0,
            0.55,
            focus,
            grp,
            0.10,
            TSplineMatTag::CeramicHull,
            true,
        );
        let w_in0 = pt(side * 0.42, 0.09, -1.04);
        let w_out0 = pt(side * 1.12, if is_2036 { 0.28 } else { 0.05 }, -0.82);
        let w_in1 = pt(side * 0.44, 0.11, 0.56);
        let w_out1 = pt(side * 0.98, if is_2036 { 0.22 } else { 0.06 }, 0.34);
        let (a0, a1) = if side < 0.0 { (w_out0, w_in0) } else { (w_in0, w_out0) };
        let (b0, b1) = if side < 0.0 { (w_out1, w_in1) } else { (w_in1, w_out1) };
        push_world_bicubic(
            ts,
            a0,
            a1,
            b0,
            b1,
            [0.0, 0.28, 0.0, 0.22, 0.92, 0.22, 0.0, 0.20, 0.0],
            0.045,
            0.96,
            hull_a,
            glow,
            0.14,
            0.35,
            0.0,
            0.78,
            0.0,
            focus,
            grp,
            0.12,
            TSplineMatTag::CeramicHull,
        );
        push_world_tube(
            ts,
            pt(side * 0.68, -0.01, -1.26),
            pt(side * 0.70, 0.02, 0.48),
            [0.17, 0.22, 0.20, 0.15],
            [0.24, 0.28, 0.36],
            [0.42, 0.48, 0.58],
            0.18,
            0.72,
            0.0,
            0.55,
            focus,
            grp,
            0.10,
            TSplineMatTag::BrassRim,
            true,
        );
        push_world_lantern(ts, lanterns, pt(side * 0.68, -0.01, -1.31), 0.14, glow, 5.5, 2.2, focus);
    }
    push_world_lantern(ts, lanterns, pt(0.0, 0.06, -1.43), 0.17, glow, 7.0, 2.6, focus);
}

fn push_track_gate(
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
    track: &TrackSpline,
    s: f32,
    gate_col: [f32; 3],
    glow: [f32; 3],
    focus: f32,
    add_glome_rings: bool,
) {
    let (nd, _) = track.sample(s);
    let po = nd.half_w + 0.65;
    for &side in &[-1.0_f32, 1.0_f32] {
        let b = add3(nd.pos, add3(mul3(nd.right, side * po), mul3(nd.up, -0.35)));
        let t = add3(nd.pos, add3(mul3(nd.right, side * po), mul3(nd.up, 5.10)));
        push_world_tube(
            ts,
            b,
            t,
            [0.46, 0.36, 0.34, 0.32],
            [0.48, 0.46, 0.44],
            [0.72, 0.70, 0.66],
            0.52,
            0.15,
            0.0,
            0.18,
            focus,
            0,
            0.0,
            TSplineMatTag::TerraceStone,
            true,
        );
    }
    let bl = add3(nd.pos, add3(mul3(nd.right, -(po + 1.2)), mul3(nd.up, 5.15)));
    let br = add3(nd.pos, add3(mul3(nd.right, po + 1.2), mul3(nd.up, 5.15)));
    push_world_tube(
        ts,
        bl,
        br,
        [0.24, 0.30, 0.30, 0.24],
        gate_col,
        mul3(gate_col, 1.15),
        0.26,
        0.35,
        0.0,
        0.48,
        focus,
        0,
        0.0,
        TSplineMatTag::BrassRim,
        true,
    );
    let rf_l = add3(nd.pos, add3(mul3(nd.right, -(po + 1.5)), add3(mul3(nd.up, 5.36), mul3(nd.fwd, -0.55))));
    let rf_r = add3(nd.pos, add3(mul3(nd.right, po + 1.5), add3(mul3(nd.up, 5.36), mul3(nd.fwd, -0.55))));
    let rb_l = add3(nd.pos, add3(mul3(nd.right, -(po + 1.5)), add3(mul3(nd.up, 5.36), mul3(nd.fwd, 0.55))));
    let rb_r = add3(nd.pos, add3(mul3(nd.right, po + 1.5), add3(mul3(nd.up, 5.36), mul3(nd.fwd, 0.55))));
    push_world_bicubic(
        ts,
        rf_l,
        rf_r,
        rb_l,
        rb_r,
        [0.45, 0.0, 0.45, 0.25, -0.20, 0.25, 0.45, 0.0, 0.45],
        0.32,
        0.0,
        gate_col,
        mul3(gate_col, 1.18),
        0.24,
        0.28,
        0.0,
        0.52,
        0.0,
        focus,
        0,
        0.0,
        TSplineMatTag::TerraceStone,
    );
    push_world_lantern(ts, lanterns, add3(nd.pos, mul3(nd.up, 4.30)), 0.38, glow, 14.0, 2.4, focus);
    if add_glome_rings {
        let ctr = add3(nd.pos, mul3(nd.up, 3.20));
        push_world_ring(
            ts,
            ctr,
            nd.fwd,
            3.35,
            0.14,
            glow,
            [0.95, 0.86, 0.48],
            0.14,
            0.86,
            0.86,
            focus,
            TSplineMatTag::BrassRim,
        );
    }
}

pub fn build_racer_world(
    is_2036: bool,
    ctx: &WorldBuildCtx,
    w: usize,
    h: usize,
    track: &TrackSpline,
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
) -> (CameraFrame, RenderParams) {
    ts.clear();
    lanterns.clear();
    let si = ctx.scene_idx % 6;
    let base_s = [0.02_f32, 0.16, 0.34, 0.52, 0.70, 0.86][si] + ctx.track_s;
    let s_hero = base_s.rem_euclid(1.0);
    let (hnd, _) = track.sample(s_hero);
    let h_pos = add3(hnd.pos, add3(mul3(hnd.right, ctx.track_lat), mul3(hnd.up, 0.92 + 0.06 * fast_sin(ctx.time * 4.5))));
    let (h_a, h_b, glow) = if is_2036 {
        ([0.14, 0.30, 0.58], [0.84, 0.88, 0.96], [0.36, 0.94, 1.24])
    } else {
        ([0.16, 0.56, 0.64], [0.92, 0.88, 0.82], [1.18, 0.78, 0.32])
    };
    push_hover_craft(ts, lanterns, h_pos, hnd.fwd, hnd.right, hnd.up, h_a, h_b, glow, ctx.focus, 1, is_2036);

    // 2 Rival Hovercraft racing ahead on track
    for &(ds, lat, col_a, col_b, rg) in &[
        (0.012_f32, -1.5_f32, [0.76, 0.24, 0.22], [0.92, 0.84, 0.74], [1.15, 0.42, 0.26]),
        (0.025_f32, 1.4_f32, [0.22, 0.52, 0.34], [0.86, 0.92, 0.84], [0.42, 1.10, 0.68]),
    ] {
        let (rnd, _) = track.sample((s_hero + ds).rem_euclid(1.0));
        let rp_pos = add3(rnd.pos, add3(mul3(rnd.right, lat), mul3(rnd.up, 0.90)));
        push_hover_craft(ts, lanterns, rp_pos, rnd.fwd, rnd.right, rnd.up, col_a, col_b, rg, ctx.focus, 2, is_2036);
    }

    let gate_pal = [
        [0.78, 0.22, 0.16],
        [0.24, 0.58, 0.52],
        [0.28, 0.62, 0.92],
        [0.18, 0.68, 0.44],
        [0.86, 0.66, 0.22],
        [0.54, 0.28, 0.86],
    ][si];
    for gi in 0..4usize {
        let gs = (s_hero + 0.018 + (gi as f32) * 0.042).rem_euclid(1.0);
        push_track_gate(ts, lanterns, track, gs, gate_pal, glow, ctx.focus, is_2036 && gi < 2);
    }
    for pi in 0..6usize {
        let ps = (s_hero + 0.015 + (pi as f32) * 0.032).rem_euclid(1.0);
        let (pnd, _) = track.sample(ps);
        let side = if (pi & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let isl = add3(pnd.pos, mul3(pnd.right, side * 14.5));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [isl[0], -0.4, isl[2]],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 6.5 + (pi as f32) * 0.6, 0.0],
            radii: [4.2, 2.9, 1.4, 0.0],
            focus: ctx.focus,
            color_a: [0.36, 0.44, 0.40],
            color_b: [0.56, 0.62, 0.54],
            rough: 0.66,
            clearcoat: 0.08,
            detail_amp: 0.22,
            mat: TSplineMatTag::TerraceStone,
            cast_shadow: false,
            ..Default::default()
        });
    }

    let cspec = apply_cam_orbit(
        WorldCameraSpec {
            eye: add3(h_pos, add3(mul3(hnd.fwd, -7.2), mul3(hnd.up, 2.35))),
            target: add3(h_pos, add3(mul3(hnd.fwd, 9.5), mul3(hnd.up, 0.55))),
            fov_deg: 58.0,
            focal_dist: 10.5,
        },
        ctx,
        hnd.pos[1] + 0.85,
    );
    let cam = CameraFrame::build(cspec.eye, cspec.target, cspec.fov_deg, w, h);
    let night = si == 1 || si == 5 || (ctx.mood_idx % 3) == 2;
    let sky_z = match si {
        1 => [0.06, 0.10, 0.22],
        2 => [0.18, 0.44, 0.86],
        3 => [0.10, 0.48, 0.52],
        4 => [0.22, 0.36, 0.78],
        5 => [0.06, 0.08, 0.24],
        _ => [0.16, 0.46, 0.88],
    };
    let sky_h = match si {
        1 => [0.22, 0.26, 0.38],
        5 => [0.26, 0.18, 0.46],
        _ => [0.62, 0.82, 0.94],
    };
    let mut rp = make_world_rp(
        0,
        ctx.mood_idx % 3,
        night,
        if night { [-0.45, 0.28, 0.82] } else { [0.56, 0.48, 0.58] },
        if night { [0.85, 0.76, 1.15] } else { [1.58, 1.38, 1.12] },
        sky_z,
        sky_h,
        mul3(sky_h, 0.85),
        &cam,
        cspec.focal_dist,
        ctx.time,
        ctx.ecc,
        ctx.focus,
    );
    rp.track_s_kart = s_hero;
    rp.kart_pos = h_pos;
    (cam, rp)
}

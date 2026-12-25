//! Shared world identifiers, camera/lighting context, and dry primitive builders
//! (`ecstatica_world_types`) for all upgraded EcstaticaHF games and demos.

use crate::ecstatica_core::{
    add3, cross3, dot3, fast_cos, fast_sin, mix3, mul3, norm3, sub3, CameraFrame, LanternLight,
    RenderParams,
};
use crate::ecstatica_track::TrackSpline;
use crate::hf_tspline_analytic::{HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind};
use crate::hyperfocal::hf_asinh_fast_f32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WorldId {
    BarkManor,
    CloverGlen,
    WhiskerIsle,
    Tracer2035,
    Tracer2036,
    CafeNatter3D,
    HyperFocalPlay3D,
    GlomeHyperFocal3D,
}

impl WorldId {
    pub fn scene_count(self) -> usize {
        match self {
            Self::BarkManor | Self::CafeNatter3D | Self::HyperFocalPlay3D => 4,
            Self::CloverGlen => 5,
            Self::WhiskerIsle | Self::Tracer2035 | Self::Tracer2036 | Self::GlomeHyperFocal3D => 6,
        }
    }

    pub fn is_racer(self) -> bool {
        matches!(self, Self::Tracer2035 | Self::Tracer2036)
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::BarkManor => "Bark Manor 3D [EcstaticaHF]",
            Self::CloverGlen => "Clover Glen 3D [EcstaticaHF]",
            Self::WhiskerIsle => "Whisker Isle 3D [EcstaticaHF]",
            Self::Tracer2035 => "Tracer 2035 [EcstaticaHF]",
            Self::Tracer2036 => "Tracer 2036 [EcstaticaHF]",
            Self::CafeNatter3D => "Cafe Natter 3D [EcstaticaHF]",
            Self::HyperFocalPlay3D => "HyperFocal Play 3D [EcstaticaHF]",
            Self::GlomeHyperFocal3D => "Glome HyperFocal 3D [EcstaticaHF]",
        }
    }
}

#[derive(Clone, Copy)]
pub struct WorldBuildCtx {
    pub ecc: f32,
    pub focus: f32,
    pub time: f32,
    pub scene_idx: usize,
    pub mood_idx: usize,
    pub cam_yaw_off: f32,
    pub cam_pitch_off: f32,
    pub cam_dist_scale: f32,
    pub player_pos: [f32; 3],
    pub player_yaw: f32,
    pub action_timer: f32,
    pub door_open: f32,
    pub track_s: f32,
    pub track_lat: f32,
}

#[derive(Clone, Copy)]
pub struct WorldCameraSpec {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_deg: f32,
    pub focal_dist: f32,
}

#[inline(always)]
pub fn rot_y_pt(p: [f32; 3], center: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = (fast_sin(yaw), fast_cos(yaw));
    let dx = p[0] - center[0];
    let dz = p[2] - center[2];
    [center[0] + dx * c + dz * s, p[1], center[2] - dx * s + dz * c]
}

#[inline(always)]
pub fn lerp_cp(a: [f32; 3], b: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (mix3(a, b, 0.3333), mix3(a, b, 0.6667))
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_world_bicubic(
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
    lineiness: f32,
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
        focus,
        color_a: col_a,
        color_b: col_b,
        rough,
        metal,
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

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_world_tube(
    ts: &mut HfTSplineSoA,
    a: [f32; 3],
    b: [f32; 3],
    radii: [f32; 4],
    col_a: [f32; 3],
    col_b: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    clearcoat: f32,
    focus: f32,
    blend_group: u16,
    blend_k: f32,
    mat: TSplineMatTag,
    cast_shadow: bool,
) {
    let (c1, c2) = lerp_cp(a, b);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: a,
        cp1: c1,
        cp2: c2,
        cp3: b,
        radii,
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
        cast_shadow,
        ..Default::default()
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_world_lathe(
    ts: &mut HfTSplineSoA,
    base: [f32; 3],
    axis: [f32; 3],
    h_lo: f32,
    h_hi: f32,
    radii: [f32; 4],
    col_a: [f32; 3],
    col_b: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    clearcoat: f32,
    focus: f32,
    blend_group: u16,
    blend_k: f32,
    mat: TSplineMatTag,
    cast_shadow: bool,
) {
    let ax = norm3(axis);
    let ref_v = if ax[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let fwd = norm3(cross3(ax, ref_v));
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: base,
        cp1: ax,
        cp2: fwd,
        cp3: [h_lo, h_hi, 0.0],
        radii,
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
        cast_shadow,
        ..Default::default()
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_world_leaf(
    ts: &mut HfTSplineSoA,
    origin: [f32; 3],
    dir: [f32; 3],
    width: f32,
    len: f32,
    camber: f32,
    curl: f32,
    col_a: [f32; 3],
    col_b: [f32; 3],
    profile_kind: f32,
) {
    let f = norm3(dir);
    let up_ref = if f[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let side = norm3(cross3(f, up_ref));
    let hw = width * 0.5;
    let p0 = sub3(origin, mul3(side, hw));
    let p1 = add3(origin, mul3(side, hw));
    let tip = add3(origin, mul3(f, len));
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SurfaceSheet,
        cp0: p0,
        cp1: p1,
        cp2: sub3(tip, mul3(side, hw * 0.85)),
        cp3: add3(tip, mul3(side, hw * 0.85)),
        radii: [camber, curl, 0.0, profile_kind],
        color_a: col_a,
        color_b: col_b,
        rough: 0.44,
        sss: if profile_kind < 2.5 { 0.42 } else { 0.24 },
        lineiness: 0.82,
        mat: if profile_kind < 2.5 {
            TSplineMatTag::FoliageSss
        } else {
            TSplineMatTag::TunicFabric
        },
        cast_shadow: profile_kind < 2.5,
        ..Default::default()
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_world_ring(
    ts: &mut HfTSplineSoA,
    center: [f32; 3],
    axis: [f32; 3],
    radius: f32,
    tube_r: f32,
    col_a: [f32; 3],
    col_b: [f32; 3],
    rough: f32,
    metal: f32,
    clearcoat: f32,
    focus: f32,
    mat: TSplineMatTag,
) {
    let ax = norm3(axis);
    let ref_v = if ax[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = norm3(cross3(ax, ref_v));
    let v = cross3(ax, u);
    let kr = radius * 0.55228475;
    let neg_u = mul3(u, -1.0);
    let neg_v = mul3(v, -1.0);
    for &(a, b) in &[(u, v), (v, neg_u), (neg_u, neg_v), (neg_v, u)] {
        let p0 = add3(center, mul3(a, radius));
        let p3 = add3(center, mul3(b, radius));
        let p1 = add3(p0, mul3(b, kr));
        let p2 = add3(p3, mul3(a, kr));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: p0,
            cp1: p1,
            cp2: p2,
            cp3: p3,
            radii: [tube_r; 4],
            focus,
            color_a: col_a,
            color_b: col_b,
            rough,
            metal,
            clearcoat,
            mat,
            cast_shadow: true,
            ..Default::default()
        });
    }
}

#[inline]
pub fn push_world_lantern(
    ts: &mut HfTSplineSoA,
    lanterns: &mut Vec<LanternLight>,
    pos: [f32; 3],
    radius: f32,
    col: [f32; 3],
    light_radius: f32,
    intensity: f32,
    focus: f32,
) {
    let (c1, c2) = lerp_cp(
        [pos[0], pos[1] - radius * 0.05, pos[2]],
        [pos[0], pos[1] + radius * 0.05, pos[2]],
    );
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [pos[0], pos[1] - radius * 0.05, pos[2]],
        cp1: c1,
        cp2: c2,
        cp3: [pos[0], pos[1] + radius * 0.05, pos[2]],
        radii: [radius; 4],
        focus,
        color_a: col,
        color_b: mul3(col, 1.22),
        rough: 0.12,
        clearcoat: 0.70,
        emissive: 1.65,
        mat: TSplineMatTag::LanternGlow,
        cast_shadow: false,
        ..Default::default()
    });
    lanterns.push(LanternLight {
        pos,
        radius: light_radius,
        col,
        intensity,
    });
}

pub fn make_world_rp(
    showcase_env: u8,
    mood_id: usize,
    night: bool,
    sun_dir: [f32; 3],
    sun_col: [f32; 3],
    sky_zenith: [f32; 3],
    sky_horizon: [f32; 3],
    fog_col: [f32; 3],
    cam: &CameraFrame,
    focal_dist: f32,
    time: f32,
    ecc: f32,
    focus: f32,
) -> RenderParams {
    let f = focus.abs().max(0.20);
    RenderParams {
        mood_id,
        sun_dir: norm3(sun_dir),
        sun_col,
        sky_zenith,
        sky_horizon,
        sun_glow_col: mix3(sun_col, [1.0, 0.85, 0.55], 0.35),
        fog_col,
        water_shallow: if night { [0.05, 0.16, 0.24] } else { [0.16, 0.48, 0.56] },
        water_deep: if night { [0.02, 0.06, 0.12] } else { [0.04, 0.18, 0.32] },
        star_intensity: if night { 0.90 } else { 0.0 },
        fog_density: if night { 0.0020 } else { 0.0014 },
        mist_shafts: if night { 0.28 } else { 0.42 },
        ecc,
        focus: f,
        inv_asinh_focus: 1.0 / hf_asinh_fast_f32(f),
        smin_scale: 1.0,
        focal_dist: focal_dist.max(1.2),
        aperture_fstop: 4.5,
        dof_strength: 0.28,
        bloom_strength: if night { 0.24 } else { 0.16 },
        exposure: if night { 1.08 } else { 1.02 },
        time,
        track_s_kart: 0.0,
        kart_pos: add3(cam.eye, mul3(cam.fwd, focal_dist)),
        harmony_pulse: 0.4 + 0.3 * fast_sin(time * 2.0),
        showcase_env,
    }
}

pub fn apply_cam_orbit(spec: WorldCameraSpec, ctx: &WorldBuildCtx, min_y: f32) -> WorldCameraSpec {
    let mut off = sub3(spec.eye, spec.target);
    let r = (dot3(off, off)).sqrt().max(0.4) * ctx.cam_dist_scale.clamp(0.45, 2.2);
    let base_yaw = off[0].atan2(off[2]) + ctx.cam_yaw_off;
    let base_pitch = (off[1] / (dot3(off, off).sqrt().max(0.4))).clamp(-0.85, 0.92).asin() + ctx.cam_pitch_off;
    let pitch = base_pitch.clamp(-0.35, 1.15);
    off = [
        r * pitch.cos() * base_yaw.sin(),
        r * pitch.sin(),
        r * pitch.cos() * base_yaw.cos(),
    ];
    let mut eye = add3(spec.target, off);
    if eye[1] < min_y {
        eye[1] = min_y;
    }
    WorldCameraSpec {
        eye,
        target: spec.target,
        fov_deg: spec.fov_deg,
        focal_dist: spec.focal_dist,
    }
}

pub fn build_world_track(id: WorldId, ecc: f32, focus: f32) -> TrackSpline {
    if id.is_racer() {
        TrackSpline::build_zen_lagoon_circuit(ecc as f64, focus as f64)
    } else {
        TrackSpline::empty()
    }
}

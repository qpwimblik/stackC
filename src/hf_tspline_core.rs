//! Core Data Layouts & Tile Binner for the Analytic Hyper-Focal T-Spline Engine.
//!
//! Holds the SoA representation (`HfTSplineSoA`), primitive descriptors, closed-form
//! curve/meridian basis evaluators, hit/resolved structs, and SWAR Balanced-Ternary
//! tile binner (`TSplineTileGrid`) including Week-2 compact 4D zonal-harmonic bounce
//! irradiance probes (`sh_col_r/g/b`, `bounce_l0`, `bounce_up`, `bounce_dn`).

use std::f32::consts::PI;

use crate::altbt_swar::{frustum_cull_spheres_64, morton23_tile_key};
use crate::ecstatica_core::{
    add3, cross3, dot3, fast_cos, fast_sin, mul3, norm3, sub3, CameraFrame, FAR_VIEW_DIST,
    NEAR_CLIP, TILE_SIZE,
};
use crate::hyperfocal::{
    hf_asinh_fast_f32, hf_cantilever_sway_f32, hf_embedded_particulate_weight,
    hf_frustum_clip_margin, hf_fullview_cascade_f32, hf_impulse_falloff_f32,
    hf_select_quant_preset, hf_sky_scatter_transmittance, hf_z_encode_f32, pn_hyp_fwd_confocal,
    tspline_hyperfocal_weights_4x, HfFocusCacheF32,
};
use crate::poly_swar::{poly4_snake_enc, poly8_snake_enc8, poly_swar_quant_bin_pow2};

pub const MAX_TILE_TSPLINES: usize = 96;
pub const MAX_TSPLINES: usize = 512;
pub const MAX_SHADOW_CASTERS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TSplinePatchKind {
    SweptTube = 0,
    RevolutionLathe = 1,
    SurfaceSheet = 2,
    BicubicPatch = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TSplineMatTag {
    SkinSss = 0,
    HairMarschner = 1,
    EyeCornea = 2,
    EyeIris = 3,
    Lips = 4,
    TunicFabric = 5,
    BronzeGold = 6,
    MarblePlinth = 7,
    WoodBark = 8,
    FoliageSss = 9,
    MossStone = 10,
    PorcelainGlaze = 11,
    BrassRim = 12,
    TeaLiquid = 13,
    BambooStalk = 14,
    BlossomPetal = 15,
    LanternGlow = 16,
    CeramicHull = 17,
    CanopyGlass = 18,
    SandstoneArch = 19,
    TerraceStone = 20,
}

#[derive(Clone, Copy, Debug)]
pub struct HfTSplineDesc {
    pub kind: TSplinePatchKind,
    pub cp0: [f32; 3],
    pub cp1: [f32; 3],
    pub cp2: [f32; 3],
    pub cp3: [f32; 3],
    pub radii: [f32; 4],
    pub cross_shape: [f32; 4],
    pub height_grid: [f32; 9],
    pub ecc: f32,
    pub focus: f32,
    pub tjunc: f32,
    pub color_a: [f32; 3],
    pub color_b: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub sss: f32,
    pub clearcoat: f32,
    pub emissive: f32,
    pub lineiness: f32,
    pub blend_group: u16,
    pub blend_k: f32,
    pub mat: TSplineMatTag,
    pub cast_shadow: bool,
    pub detail_amp: f32,
    pub detail_freq: f32,
    pub spine_tension: f32,
    pub twist: f32,
    pub axis_bend: [f32; 2],
    pub wave_amp: f32,
    pub wave_freq: f32,
    pub wave_phase: f32,
}

impl Default for HfTSplineDesc {
    fn default() -> Self {
        Self {
            kind: TSplinePatchKind::SweptTube,
            cp0: [0.0, 0.0, 0.0],
            cp1: [0.0, 0.33, 0.0],
            cp2: [0.0, 0.66, 0.0],
            cp3: [0.0, 1.0, 0.0],
            radii: [0.15, 0.15, 0.15, 0.15],
            cross_shape: [1.0, 1.0, 0.0, 0.0],
            height_grid: [0.0; 9],
            ecc: 1.22,
            focus: 1.40,
            tjunc: 0.35,
            color_a: [0.75, 0.72, 0.68],
            color_b: [0.75, 0.72, 0.68],
            rough: 0.38,
            metal: 0.0,
            sss: 0.0,
            clearcoat: 0.0,
            emissive: 0.0,
            lineiness: 0.0,
            blend_group: 0,
            blend_k: 0.08,
            mat: TSplineMatTag::CeramicHull,
            cast_shadow: true,
            detail_amp: 0.0,
            detail_freq: 8.0,
            spine_tension: 0.0,
            twist: 0.0,
            axis_bend: [0.0, 0.0],
            wave_amp: 0.0,
            wave_freq: 0.0,
            wave_phase: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct TSplineHit {
    pub t: f32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub u: f32,
    pub v: f32,
    pub patch_idx: u16,
    pub mean_curv: f32,
}

#[derive(Clone, Copy)]
pub struct TSplineResolvedPixel {
    pub t: f32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub albedo: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub sss: f32,
    pub clearcoat: f32,
    pub emissive: f32,
    pub lineiness: f32,
    pub detail_amp: f32,
    pub detail_freq: f32,
    pub u: f32,
    pub v: f32,
    pub mean_curv: f32,
    pub mat: TSplineMatTag,
    pub patch_idx: u16,
    pub blend_group: u16,
    pub did_hf_z_blend: bool,
}

/// Cache-aligned Structure-of-Arrays storing analytic Hyper-Focal T-Spline patches.
pub struct HfTSplineSoA {
    pub count: usize,
    pub kind: Vec<TSplinePatchKind>,
    pub cp0: Vec<[f32; 3]>,
    pub cp1: Vec<[f32; 3]>,
    pub cp2: Vec<[f32; 3]>,
    pub cp3: Vec<[f32; 3]>,
    pub radii: Vec<[f32; 4]>,
    pub cross_shape: Vec<[f32; 4]>,
    pub ecc: Vec<f32>,
    pub focus: Vec<f32>,
    pub inv_asinh_focus: Vec<f32>,
    pub tjunc: Vec<f32>,
    pub color_a: Vec<[f32; 3]>,
    pub color_b: Vec<[f32; 3]>,
    pub rough: Vec<f32>,
    pub metal: Vec<f32>,
    pub sss: Vec<f32>,
    pub clearcoat: Vec<f32>,
    pub emissive: Vec<f32>,
    pub lineiness: Vec<f32>,
    pub blend_group: Vec<u16>,
    pub blend_k: Vec<f32>,
    pub mat: Vec<TSplineMatTag>,
    pub cast_shadow: Vec<bool>,
    pub detail_amp: Vec<f32>,
    pub detail_freq: Vec<f32>,
    pub spine_tension: Vec<f32>,
    pub twist: Vec<f32>,
    pub axis_bend: Vec<[f32; 2]>,
    pub wave_amp: Vec<f32>,
    pub wave_freq: Vec<f32>,
    pub wave_phase: Vec<f32>,
    // Precomputed acceleration invariants
    pub bound_c: Vec<[f32; 3]>,
    pub bound_x: Vec<f32>,
    pub bound_y: Vec<f32>,
    pub bound_z: Vec<f32>,
    pub bound_r: Vec<f32>,
    pub anchor_basis_w: Vec<[f32; 4]>,
    pub ax_x: Vec<[f32; 3]>,
    pub ax_y: Vec<[f32; 3]>,
    pub ax_z: Vec<[f32; 3]>,
    pub lathe_r9: Vec<[f32; 9]>,
    pub lathe_cone_apex: Vec<[f32; 3]>,
    pub lathe_cone_axis: Vec<[f32; 3]>,
    pub lathe_cone_params: Vec<[f32; 4]>,
    pub anchors: Vec<[[f32; 3]; 5]>,
    pub bishop_u: Vec<[[f32; 3]; 5]>,
    pub anchor_pad: Vec<f32>,
}

#[inline(always)]
pub fn eval_cubic_bspline_pt(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], u: f32) -> [f32; 3] {
    // End-interpolating Bezier-basis form of cubic T-spline spine so cp0=start, cp3=end
    let t = u.clamp(0.0, 1.0);
    let om = 1.0 - t;
    let om2 = om * om;
    let t2 = t * t;
    let b0 = om2 * om;
    let b1 = 3.0 * om2 * t;
    let b2 = 3.0 * om * t2;
    let b3 = t2 * t;
    [
        p0[0] * b0 + p1[0] * b1 + p2[0] * b2 + p3[0] * b3,
        p0[1] * b0 + p1[1] * b1 + p2[1] * b2 + p3[1] * b3,
        p0[2] * b0 + p1[2] * b1 + p2[2] * b2 + p3[2] * b3,
    ]
}

#[inline(always)]
pub fn eval_cubic_bspline_tan(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], u: f32) -> [f32; 3] {
    let t = u.clamp(0.0, 1.0);
    let om = 1.0 - t;
    let w0 = 3.0 * om * om;
    let w1 = 6.0 * om * t;
    let w2 = 3.0 * t * t;
    [
        (p1[0] - p0[0]) * w0 + (p2[0] - p1[0]) * w1 + (p3[0] - p2[0]) * w2,
        (p1[1] - p0[1]) * w0 + (p2[1] - p1[1]) * w1 + (p3[1] - p2[1]) * w2,
        (p1[2] - p0[2]) * w0 + (p2[2] - p1[2]) * w1 + (p3[2] - p2[2]) * w2,
    ]
}

#[inline(always)]
pub fn eval_hf_rational_spine_pt_tan(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    u: f32,
    ecc: f32,
    foc: f32,
    inv_af: f32,
    tjunc: f32,
    tension: f32,
) -> ([f32; 3], [f32; 3]) {
    if tension <= 1e-5 {
        return (
            eval_cubic_bspline_pt(p0, p1, p2, p3, u),
            eval_cubic_bspline_tan(p0, p1, p2, p3, u),
        );
    }
    let t = u.clamp(0.0, 1.0);
    let tj = tjunc.clamp(0.0, 1.0);
    let tj_w = tj * 0.28 * tension.clamp(0.0, 1.5);
    let s = t + (t * t * (3.0 - 2.0 * t) - t) * tj_w;
    let ds_dt = 1.0 + (6.0 * t * (1.0 - t) - 1.0) * tj_w;
    let x = (2.0 * s - 1.0) * foc;
    let uh = (0.5 + 0.5 * hf_asinh_fast_f32(x) * inv_af).clamp(0.0, 1.0);
    let duh_dt = ds_dt * (foc * inv_af) / (1.0 + x * x).sqrt().max(1e-4);
    let wm = (1.0 + tension * (0.45 * (ecc - 1.0) + 0.25 * tj)).clamp(0.28, 3.2);
    let om = 1.0 - uh;
    let om2 = om * om;
    let uh2 = uh * uh;
    let b0 = om2 * om;
    let b1 = 3.0 * om2 * uh * wm;
    let b2 = 3.0 * om * uh2 * wm;
    let b3 = uh2 * uh;
    let db0 = -3.0 * om2;
    let db1 = 3.0 * wm * (om2 - 2.0 * om * uh);
    let db2 = 3.0 * wm * (2.0 * om * uh - uh2);
    let db3 = 3.0 * uh2;
    let d = (b0 + b1 + b2 + b3).max(1e-5);
    let dd = db0 + db1 + db2 + db3;
    let inv_d = 1.0 / d;
    let inv_d2 = inv_d * inv_d;
    let nx = p0[0] * b0 + p1[0] * b1 + p2[0] * b2 + p3[0] * b3;
    let ny = p0[1] * b0 + p1[1] * b1 + p2[1] * b2 + p3[1] * b3;
    let nz = p0[2] * b0 + p1[2] * b1 + p2[2] * b2 + p3[2] * b3;
    let dnx = p0[0] * db0 + p1[0] * db1 + p2[0] * db2 + p3[0] * db3;
    let dny = p0[1] * db0 + p1[1] * db1 + p2[1] * db2 + p3[1] * db3;
    let dnz = p0[2] * db0 + p1[2] * db1 + p2[2] * db2 + p3[2] * db3;
    (
        [nx * inv_d, ny * inv_d, nz * inv_d],
        [
            (dnx * d - nx * dd) * inv_d2 * duh_dt,
            (dny * d - ny * dd) * inv_d2 * duh_dt,
            (dnz * d - nz * dd) * inv_d2 * duh_dt,
        ],
    )
}

#[inline]
pub fn compute_bishop_frames_5(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    ecc: f32,
    foc: f32,
    inv_af: f32,
    tjunc: f32,
    tension: f32,
    ax_x: [f32; 3],
    ax_z: [f32; 3],
) -> [[f32; 3]; 5] {
    let mut frames = [[1.0_f32, 0.0, 0.0]; 5];
    let mut prev_u = [0.0_f32; 3];
    for k in 0..5usize {
        let u = (k as f32) * 0.25;
        let (_, t_raw) = eval_hf_rational_spine_pt_tan(p0, p1, p2, p3, u, ecc, foc, inv_af, tjunc, tension);
        let tl = dot3(t_raw, t_raw).sqrt();
        let tan = if tl > 1e-5 { mul3(t_raw, 1.0 / tl) } else { [0.0, 1.0, 0.0] };
        let seed = if k == 0 { ax_x } else { prev_u };
        let p_seed = sub3(seed, mul3(tan, dot3(seed, tan)));
        let u_k = if dot3(p_seed, p_seed) > 1e-6 {
            norm3(p_seed)
        } else {
            let p_alt = sub3(ax_z, mul3(tan, dot3(ax_z, tan)));
            if dot3(p_alt, p_alt) > 1e-6 {
                norm3(p_alt)
            } else if tan[0].abs() < 0.85 {
                norm3(cross3([1.0, 0.0, 0.0], tan))
            } else {
                norm3(cross3([0.0, 0.0, 1.0], tan))
            }
        };
        frames[k] = u_k;
        prev_u = u_k;
    }
    frames
}

#[inline(always)]
pub fn sample_bishop_frame(
    frames: &[[f32; 3]; 5],
    u: f32,
    tan: [f32; 3],
    twist: f32,
) -> ([f32; 3], [f32; 3]) {
    let uc = u.clamp(0.0, 1.0);
    let sc = uc * 4.0;
    let i0 = (sc.floor() as usize).min(3);
    let frac = sc - (i0 as f32);
    let f0 = frames[i0];
    let f1 = frames[i0 + 1];
    let raw = [
        f0[0] + (f1[0] - f0[0]) * frac,
        f0[1] + (f1[1] - f0[1]) * frac,
        f0[2] + (f1[2] - f0[2]) * frac,
    ];
    let proj = sub3(raw, mul3(tan, dot3(raw, tan)));
    let u_base = if dot3(proj, proj) > 1e-6 {
        norm3(proj)
    } else if tan[0].abs() < 0.85 {
        norm3(cross3([1.0, 0.0, 0.0], tan))
    } else {
        norm3(cross3([0.0, 0.0, 1.0], tan))
    };
    let v_base = cross3(tan, u_base);
    if twist.abs() <= 1e-5 {
        return (u_base, v_base);
    }
    let phi = twist * uc;
    let cp = fast_cos(phi);
    let sp = fast_sin(phi);
    let u_tw = add3(mul3(u_base, cp), mul3(v_base, sp));
    (u_tw, cross3(tan, u_tw))
}

#[inline(always)]
pub fn eval_hf_meridian_r_dr_fast(radii: [f32; 4], u: f32, foc: f32, inv_af: f32, tjunc: f32) -> (f32, f32) {
    let t = u.clamp(0.0, 1.0);
    let tj = tjunc.clamp(0.0, 1.0);
    let s = t + (t * t * (3.0 - 2.0 * t) - t) * (tj * 0.28);
    let x = (2.0 * s - 1.0) * foc;
    let uh = (0.5 + 0.5 * hf_asinh_fast_f32(x) * inv_af).clamp(0.0, 1.0);
    let duh_dt = (foc * inv_af) / (1.0 + x * x).sqrt().max(1e-4);
    if tjunc >= 0.90 {
        // S^1 Hyper-Focal Spheroidal Dome Meridian (`tjunc >= 0.90`): broad rounded crown without pinched poles
        let angle = uh * PI;
        let sin_a = fast_sin(angle).max(0.012);
        let cos_a = fast_cos(angle);
        let s_rt = sin_a.sqrt();
        let s_dom = 0.72 * s_rt + 0.28 * sin_a;
        let r_mid = 0.5 * (radii[1] + radii[2]);
        let r_base = radii[0] * (1.0 - uh) + radii[3] * uh;
        let r = (r_mid * s_dom + r_base * 0.14).max(0.002);
        let dr_du = r_mid * PI * cos_a * (0.36 / s_rt + 0.28) + (radii[3] - radii[0]) * 0.14;
        return (r, dr_du * duh_dt);
    }
    let om = 1.0 - uh;
    let om2 = om * om;
    let uh2 = uh * uh;
    let r = radii[0] * (om2 * om)
        + radii[1] * (3.0 * om2 * uh)
        + radii[2] * (3.0 * om * uh2)
        + radii[3] * (uh2 * uh);
    let dr_du = 3.0 * om2 * (radii[1] - radii[0])
        + 6.0 * om * uh * (radii[2] - radii[1])
        + 3.0 * uh2 * (radii[3] - radii[2]);
    (r.max(0.001), dr_du * duh_dt)
}

#[inline(always)]
pub fn eval_hf_meridian_r_dr(radii: [f32; 4], u: f32, focus: f32, tjunc: f32) -> (f32, f32) {
    let foc = focus.abs().max(0.20);
    let inv_af = 1.0 / hf_asinh_fast_f32(foc).max(1e-4);
    eval_hf_meridian_r_dr_fast(radii, u, foc, inv_af, tjunc)
}

#[inline]
pub(crate) fn ortho_from_y_and_x(y_axis: [f32; 3], x_hint: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let ay = if dot3(y_axis, y_axis) > 1e-8 {
        norm3(y_axis)
    } else {
        [0.0, 1.0, 0.0]
    };
    let xh = if dot3(x_hint, x_hint) > 1e-8 {
        x_hint
    } else if ay[0].abs() < 0.85 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let mut az = cross3(xh, ay);
    if dot3(az, az) < 1e-8 {
        let fb = if ay[1].abs() < 0.85 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        az = cross3(fb, ay);
    }
    az = norm3(az);
    let ax = norm3(cross3(ay, az));
    (ax, ay, az)
}

impl HfTSplineSoA {
    pub fn with_capacity(cap: usize) -> Self {
        Self::alloc_tspline_soa(cap)
    }

    fn alloc_tspline_soa(cap: usize) -> Self {
        Self {
            count: 0,
            kind: Vec::with_capacity(cap),
            cp0: Vec::with_capacity(cap),
            cp1: Vec::with_capacity(cap),
            cp2: Vec::with_capacity(cap),
            cp3: Vec::with_capacity(cap),
            radii: Vec::with_capacity(cap),
            cross_shape: Vec::with_capacity(cap),
            ecc: Vec::with_capacity(cap),
            focus: Vec::with_capacity(cap),
            inv_asinh_focus: Vec::with_capacity(cap),
            tjunc: Vec::with_capacity(cap),
            color_a: Vec::with_capacity(cap),
            color_b: Vec::with_capacity(cap),
            rough: Vec::with_capacity(cap),
            metal: Vec::with_capacity(cap),
            sss: Vec::with_capacity(cap),
            clearcoat: Vec::with_capacity(cap),
            emissive: Vec::with_capacity(cap),
            lineiness: Vec::with_capacity(cap),
            blend_group: Vec::with_capacity(cap),
            blend_k: Vec::with_capacity(cap),
            mat: Vec::with_capacity(cap),
            cast_shadow: Vec::with_capacity(cap),
            detail_amp: Vec::with_capacity(cap),
            detail_freq: Vec::with_capacity(cap),
            spine_tension: Vec::with_capacity(cap),
            twist: Vec::with_capacity(cap),
            axis_bend: Vec::with_capacity(cap),
            wave_amp: Vec::with_capacity(cap),
            wave_freq: Vec::with_capacity(cap),
            wave_phase: Vec::with_capacity(cap),
            bound_c: Vec::with_capacity(cap),
            bound_x: Vec::with_capacity(cap),
            bound_y: Vec::with_capacity(cap),
            bound_z: Vec::with_capacity(cap),
            bound_r: Vec::with_capacity(cap),
            anchor_basis_w: Vec::with_capacity(cap),
            ax_x: Vec::with_capacity(cap),
            ax_y: Vec::with_capacity(cap),
            ax_z: Vec::with_capacity(cap),
            lathe_r9: Vec::with_capacity(cap),
            lathe_cone_apex: Vec::with_capacity(cap),
            lathe_cone_axis: Vec::with_capacity(cap),
            lathe_cone_params: Vec::with_capacity(cap),
            anchors: Vec::with_capacity(cap),
            bishop_u: Vec::with_capacity(cap),
            anchor_pad: Vec::with_capacity(cap),
        }
    }

    pub fn clear(&mut self) {
        self.count = 0;
        self.kind.clear();
        self.cp0.clear();
        self.cp1.clear();
        self.cp2.clear();
        self.cp3.clear();
        self.radii.clear();
        self.cross_shape.clear();
        self.ecc.clear();
        self.focus.clear();
        self.inv_asinh_focus.clear();
        self.tjunc.clear();
        self.color_a.clear();
        self.color_b.clear();
        self.rough.clear();
        self.metal.clear();
        self.sss.clear();
        self.clearcoat.clear();
        self.emissive.clear();
        self.lineiness.clear();
        self.blend_group.clear();
        self.blend_k.clear();
        self.mat.clear();
        self.cast_shadow.clear();
        self.detail_amp.clear();
        self.detail_freq.clear();
        self.spine_tension.clear();
        self.twist.clear();
        self.axis_bend.clear();
        self.wave_amp.clear();
        self.wave_freq.clear();
        self.wave_phase.clear();
        self.bound_c.clear();
        self.bound_x.clear();
        self.bound_y.clear();
        self.bound_z.clear();
        self.bound_r.clear();
        self.anchor_basis_w.clear();
        self.ax_x.clear();
        self.ax_y.clear();
        self.ax_z.clear();
        self.lathe_r9.clear();
        self.lathe_cone_apex.clear();
        self.lathe_cone_axis.clear();
        self.lathe_cone_params.clear();
        self.anchors.clear();
        self.bishop_u.clear();
        self.anchor_pad.clear();
    }

    pub fn push(&mut self, d: HfTSplineDesc) -> usize {
        let idx = self.count;
        self.count += 1;
        self.kind.push(d.kind);
        self.cp0.push(d.cp0);
        self.cp1.push(d.cp1);
        self.cp2.push(d.cp2);
        self.cp3.push(d.cp3);
        self.radii.push(d.radii);
        self.cross_shape.push(d.cross_shape);
        self.ecc.push(d.ecc);
        self.focus.push(d.focus);
        let inv_af = 1.0 / hf_asinh_fast_f32(d.focus.abs().max(0.20)).max(1e-4);
        self.inv_asinh_focus.push(inv_af);
        self.tjunc.push(d.tjunc);
        self.color_a.push(d.color_a);
        self.color_b.push(d.color_b);
        self.rough.push(d.rough);
        self.metal.push(d.metal);
        self.sss.push(d.sss);
        self.clearcoat.push(d.clearcoat);
        self.emissive.push(d.emissive);
        self.lineiness.push(d.lineiness);
        self.blend_group.push(d.blend_group);
        self.blend_k.push(d.blend_k);
        self.mat.push(d.mat);
        self.cast_shadow.push(d.cast_shadow);
        self.detail_amp.push(d.detail_amp);
        self.detail_freq.push(d.detail_freq);
        self.spine_tension.push(d.spine_tension);
        self.twist.push(d.twist);
        self.axis_bend.push(d.axis_bend);
        self.wave_amp.push(d.wave_amp);
        self.wave_freq.push(d.wave_freq);
        self.wave_phase.push(d.wave_phase);

        let fc = HfFocusCacheF32::new(d.ecc, d.focus, d.tjunc);
        let w4 = tspline_hyperfocal_weights_4x([0.12, 0.36, 0.64, 0.88], &fc);
        self.anchor_basis_w.push(w4[1]);
        self.bound_c.push([0.0; 3]);
        self.bound_x.push(0.0);
        self.bound_y.push(0.0);
        self.bound_z.push(0.0);
        self.bound_r.push(0.0);
        self.ax_x.push([1.0, 0.0, 0.0]);
        self.ax_y.push([0.0, 1.0, 0.0]);
        self.ax_z.push([0.0, 0.0, 1.0]);
        self.lathe_r9.push(d.height_grid);
        self.lathe_cone_apex.push([0.0; 3]);
        self.lathe_cone_axis.push([0.0, 1.0, 0.0]);
        self.lathe_cone_params.push([0.0, 1.0, 0.0, 1.0]);
        self.anchors.push([[0.0; 3]; 5]);
        self.bishop_u.push([[1.0, 0.0, 0.0]; 5]);
        self.anchor_pad.push(0.0);
        self.refit_patch_bounds(idx);
        idx
    }

    pub fn refit_patch_bounds(&mut self, idx: usize) {
        let kind = self.kind[idx];
        let cp0 = self.cp0[idx];
        let cp1 = self.cp1[idx];
        let cp2 = self.cp2[idx];
        let cp3 = self.cp3[idx];
        let rad = self.radii[idx];
        let cs = self.cross_shape[idx];
        let ecc = self.ecc[idx];
        let foc_abs = self.focus[idx].abs().max(0.20);
        let inv_af = self.inv_asinh_focus[idx];
        let tjunc = self.tjunc[idx];
        let blend_k = self.blend_k[idx];
        let damp = self.detail_amp[idx];
        let tension = self.spine_tension[idx];
        let bend = self.axis_bend[idx];
        let w_amp = self.wave_amp[idx].abs();
        let sx = cs[0].abs().max(0.12);
        let sz = cs[1].abs().max(0.12);
        let h_gain = 1.0 + cs[2].abs() + cs[3].abs();

        match kind {
            TSplinePatchKind::SweptTube => {
                let mut pts = [[0.0_f32; 3]; 5];
                let mut r_max = 0.0_f32;
                let mut c_avg = [0.0_f32; 3];
                for k in 0..5 {
                    let u = (k as f32) * 0.25;
                    let (pt, _) = eval_hf_rational_spine_pt_tan(
                        cp0, cp1, cp2, cp3, u, ecc, foc_abs, inv_af, tjunc, tension,
                    );
                    let (rk, _) = eval_hf_meridian_r_dr_fast(rad, u, foc_abs, inv_af, tjunc);
                    pts[k] = pt;
                    r_max = r_max.max(rk);
                    c_avg[0] += pt[0];
                    c_avg[1] += pt[1];
                    c_avg[2] += pt[2];
                }
                c_avg = mul3(c_avg, 0.2);
                let rad_pad = r_max * sx.max(sz) * h_gain + blend_k.max(0.0) + 0.04;
                let mut d_max = 0.0_f32;
                for &pt in &pts {
                    let dl = sub3(pt, c_avg);
                    d_max = d_max.max(dot3(dl, dl).sqrt());
                }
                let chord = sub3(cp3, cp0);
                let (ax, ay, az) = ortho_from_y_and_x(chord, [1.0, 0.0, 0.0]);
                let p_mid = pts[2];
                let l1 = mul3(add3(cp0, cp1), 0.5);
                let l2 = mul3(add3(add3(cp0, mul3(cp1, 2.0)), cp2), 0.25);
                let r1 = mul3(add3(add3(cp1, mul3(cp2, 2.0)), cp3), 0.25);
                let r2 = mul3(add3(cp2, cp3), 0.5);
                let seg_dist = |pt: [f32; 3], a: [f32; 3], b: [f32; 3], wa: f32, wb: f32| -> f32 {
                    let ref_pt = [a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb];
                    let dv = sub3(pt, ref_pt);
                    dot3(dv, dv).sqrt()
                };
                let sag = seg_dist(l1, cp0, p_mid, 2.0 / 3.0, 1.0 / 3.0)
                    .max(seg_dist(l2, cp0, p_mid, 1.0 / 3.0, 2.0 / 3.0))
                    .max(seg_dist(r1, p_mid, cp3, 2.0 / 3.0, 1.0 / 3.0))
                    .max(seg_dist(r2, p_mid, cp3, 1.0 / 3.0, 2.0 / 3.0))
                    .max(seg_dist(pts[1], cp0, p_mid, 0.5, 0.5))
                    .max(seg_dist(pts[3], p_mid, cp3, 0.5, 0.5));
                let r_cull = rad_pad + sag + 0.015;
                self.bound_c[idx] = c_avg;
                self.bound_x[idx] = c_avg[0];
                self.bound_y[idx] = c_avg[1];
                self.bound_z[idx] = c_avg[2];
                self.bound_r[idx] = d_max + rad_pad;
                self.ax_x[idx] = ax;
                self.ax_y[idx] = ay;
                self.ax_z[idx] = az;
                self.lathe_r9[idx] = [r_cull * r_cull, r_cull, sag, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                self.anchors[idx] = pts;
                self.bishop_u[idx] = compute_bishop_frames_5(
                    cp0, cp1, cp2, cp3, ecc, foc_abs, inv_af, tjunc, tension, ax, az,
                );
                self.anchor_pad[idx] = rad_pad;
            }
            TSplinePatchKind::RevolutionLathe => {
                let (ax, ay, az) = ortho_from_y_and_x(cp1, cp2);
                let y0 = cp3[0];
                let y1 = cp3[1].max(y0 + 0.02);
                let mut r9 = [0.0_f32; 9];
                let mut r_max = 0.0_f32;
                for k in 0..9 {
                    let v = (k as f32) * 0.125;
                    let (rk, _) = eval_hf_meridian_r_dr_fast(rad, v, foc_abs, inv_af, tjunc);
                    r9[k] = rk;
                    r_max = r_max.max(rk);
                }
                let mat = self.mat[idx];
                let is_face = mat == TSplineMatTag::SkinSss && damp > 0.25;
                let is_boulder = mat == TSplineMatTag::MossStone && damp > 0.15;
                let is_cloth_drape = mat == TSplineMatTag::TunicFabric && damp > 0.05;
                let nose_amp = if is_cloth_drape { 0.0 } else { cp3[2] };
                let relief_env = if is_face {
                    0.16 * damp
                } else if is_boulder {
                    0.85 * damp
                } else if is_cloth_drape {
                    damp
                } else {
                    0.0
                };
                let has_bend = bend[0].abs() + bend[1].abs() > 1e-5;
                let az_scale = 1.0 + nose_amp.abs() * 0.30 + cs[2].abs() + cs[3].abs() + relief_env;
                let sx_c = cs[0].abs().max(0.15);
                let sz_c = cs[1].abs().max(0.15);
                let w_scale = sx_c.max(sz_c);
                let bend_w = if has_bend { (bend[0].abs() + bend[1].abs()) * 1.15 } else { 0.0 };
                let h_lathe = y1 - y0;
                let r_lo_w = r9[0].max(r9[1]).max(rad[0]) * az_scale * w_scale;
                let r_hi_w = r9[7].max(r9[8]).max(rad[3]) * az_scale * w_scale;
                let (cone_apex, cone_axis, r_narrow, slope_max) = if r_lo_w <= r_hi_w {
                    let mut slp = 0.0_f32;
                    for (ki, &rk) in r9.iter().enumerate().skip(1) {
                        let u = (ki as f32) * 0.125;
                        let rw = rk * az_scale * w_scale;
                        if rw > r_lo_w {
                            slp = slp.max((rw - r_lo_w) / (u * h_lathe));
                        }
                    }
                    (add3(cp0, mul3(ay, y0)), ay, r_lo_w, slp)
                } else {
                    let mut slp = 0.0_f32;
                    for (ki, &rk) in r9.iter().enumerate().take(8) {
                        let u = 1.0 - (ki as f32) * 0.125;
                        let rw = rk * az_scale * w_scale;
                        if rw > r_hi_w {
                            slp = slp.max((rw - r_hi_w) / (u * h_lathe));
                        }
                    }
                    (add3(cp0, mul3(ay, y1)), mul3(ay, -1.0), r_hi_w, slp)
                };
                let cone_pad = r_narrow + bend_w + 0.08 * w_scale * az_scale + 0.06;
                let bend_pad = bend[0].abs() + bend[1].abs();
                let rad_env = r_max * sx.max(sz) * (h_gain + cp3[2].abs() * 0.35 + damp.abs())
                    + bend_pad
                    + blend_k
                    + 0.04;
                let y_mid = 0.5 * (y0 + y1);
                let hy = 0.5 * (y1 - y0);
                let ctr = add3(cp0, mul3(ay, y_mid));
                let br = (hy * hy + rad_env * rad_env).sqrt() + 0.03;
                let mut pts = [[0.0_f32; 3]; 5];
                for k in 0..5 {
                    let v = (k as f32) * 0.25;
                    let yk = y0 + (y1 - y0) * v;
                    let bend_off = add3(mul3(ax, bend[0] * v * v), mul3(az, bend[1] * v * v));
                    pts[k] = add3(add3(cp0, mul3(ay, yk)), bend_off);
                }
                self.bound_c[idx] = ctr;
                self.bound_x[idx] = ctr[0];
                self.bound_y[idx] = ctr[1];
                self.bound_z[idx] = ctr[2];
                self.bound_r[idx] = br;
                self.ax_x[idx] = ax;
                self.ax_y[idx] = ay;
                self.ax_z[idx] = az;
                self.lathe_r9[idx] = r9;
                self.lathe_cone_apex[idx] = cone_apex;
                self.lathe_cone_axis[idx] = cone_axis;
                self.lathe_cone_params[idx] = [slope_max, h_lathe, cone_pad, az_scale];
                self.anchors[idx] = pts;
                self.bishop_u[idx] = [[1.0, 0.0, 0.0]; 5];
                self.anchor_pad[idx] = rad_env;
            }
            TSplinePatchKind::SurfaceSheet => {
                let c = mul3(add3(add3(cp0, cp1), add3(cp2, cp3)), 0.25);
                let u_v = sub3(cp1, cp0);
                let v_v = sub3(cp2, cp0);
                let e11 = sub3(sub3(cp3, cp1), v_v);
                let e11_sq = dot3(e11, e11);
                let e10_2 = dot3(u_v, u_v);
                let e01_2 = dot3(v_v, v_v);
                let e10_01 = dot3(u_v, v_v);
                let det = e10_2 * e01_2 - e10_01 * e10_01;
                let inv_det = if det.abs() >= 1e-10 { 1.0 / det } else { 0.0 };
                let (ax, ay, az) = ortho_from_y_and_x(cross3(u_v, v_v), u_v);
                let c_cam = add3(c, mul3(ay, rad[0] * 0.5));
                let pts = [cp0, cp1, cp2, cp3, c_cam];
                let mut dmax = 0.0_f32;
                for &pt in &pts {
                    let dl = sub3(pt, c_cam);
                    dmax = dmax.max(dot3(dl, dl).sqrt());
                }
                let pad = rad[0].abs() + rad[1].abs() + rad[2].abs() + w_amp + 0.06;
                self.bound_c[idx] = c_cam;
                self.bound_x[idx] = c_cam[0];
                self.bound_y[idx] = c_cam[1];
                self.bound_z[idx] = c_cam[2];
                self.bound_r[idx] = dmax + pad;
                self.ax_x[idx] = ax;
                self.ax_y[idx] = ay;
                self.ax_z[idx] = az;
                self.lathe_r9[idx] = [e11_sq, e10_2, e01_2, e10_01, inv_det, 0.0, 0.0, 0.0, 0.0];
                self.anchors[idx] = pts;
                self.bishop_u[idx] = [[1.0, 0.0, 0.0]; 5];
                self.anchor_pad[idx] = pad;
            }
            TSplinePatchKind::BicubicPatch => {
                let h_scale = if rad[0].abs() > 1e-5 { rad[0] } else { 1.0 };
                let hg = self.lathe_r9[idx];
                let max_abs_h = hg.iter().fold(0.0_f32, |m, &h| m.max((h * h_scale).abs()));
                let u_v = sub3(cp1, cp0);
                let v_v = sub3(cp2, cp0);
                let eu2 = dot3(u_v, u_v);
                let ev2 = dot3(v_v, v_v);
                let euv = dot3(u_v, v_v);
                let det_b = eu2 * ev2 - euv * euv;
                let inv_det_b = if det_b.abs() >= 1e-10 { 1.0 / det_b } else { 0.0 };
                let raw_n = cross3(u_v, v_v);
                let n_seed = if dot3(raw_n, raw_n) > 1e-10 { raw_n } else { [0.0, 0.0, 1.0] };
                let (ax, ay, az) = ortho_from_y_and_x(n_seed, u_v);
                let c = mul3(add3(add3(cp0, cp1), add3(cp2, cp3)), 0.25);
                let c_disp = add3(c, mul3(ay, hg[4] * h_scale));
                let pts = [cp0, cp1, cp2, cp3, c_disp];
                let mut dmax = 0.0_f32;
                for &pt in &pts {
                    let dl = sub3(pt, c_disp);
                    dmax = dmax.max(dot3(dl, dl).sqrt());
                }
                let pad = max_abs_h + w_amp + blend_k.max(0.0) + 0.04;
                self.bound_c[idx] = c_disp;
                self.bound_x[idx] = c_disp[0];
                self.bound_y[idx] = c_disp[1];
                self.bound_z[idx] = c_disp[2];
                self.bound_r[idx] = dmax + pad;
                self.ax_x[idx] = ax;
                self.ax_y[idx] = ay;
                self.ax_z[idx] = az;
                self.lathe_cone_params[idx] = [eu2, ev2, euv, inv_det_b];
                self.anchors[idx] = pts;
                self.bishop_u[idx] = [[1.0, 0.0, 0.0]; 5];
                self.anchor_pad[idx] = pad;
            }
        }
    }
}

// ===========================================================================
// Ecstatica Screen-Space Tile Grid & SWAR Frustum Binner for Hyper-Focal T-Splines
// ===========================================================================

#[derive(Clone, Copy, Default, Debug)]
pub struct TSplineRenderStats {
    pub bin_ms: f64,
    pub shade_ms: f64,
    pub max_tile_ms: f64,
    pub active_tiles: u32,
    pub total_patches: u32,
    pub visible_patches: u32,
    pub smooth_quads: u32,
    pub total_quads: u32,
    pub march_steps: u32,
    pub swar_bt_culled: u32,
    pub swar_bt_inside: u32,
    pub cascade_near: u32,
    pub cascade_mid: u32,
    pub cascade_far: u32,
    pub quant_bits: u8,
    pub hf_z_blends: u32,
}

pub struct TSplineTileGrid {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub tile_counts: Vec<u16>,
    pub tile_submasks: Vec<u16>,
    pub tile_min_tier: Vec<u8>,
    pub tile_ids: Vec<u16>,
    pub patch_submasks: Vec<u16>,
    pub patch_min_z: Vec<f32>,
    pub patch_oc_cq: Vec<[f32; 4]>,
    pub patch_macro_w: Vec<f32>,
    pub patch_z_quant: Vec<u32>,
    pub active_tiles: Vec<u32>,
    pub shadow_casters: Vec<u16>,
    pub visible_count: usize,
    pub swar_bt_culled: usize,
    pub swar_bt_inside: usize,
    pub swar_bt_straddle: usize,
    pub cascade_near: u32,
    pub cascade_mid: u32,
    pub cascade_far: u32,
    pub quant_bits: u8,
    pub conic_rational_w: f32,
    pub conic_arc_weight_lut: [f32; 16],
    pub confocal_phase_lut: [f32; 16],
    pub sky_scatter_lut: [f32; 16],
    pub mist_part_gain: f32,
    pub s_foc: f32,
    pub inv_z_denom: f32,
    pub cached_lut_ecc: f32,
    pub cached_lut_focus: f32,
    pub max_blend_k: f32,
    pub sh_count: usize,
    pub sh_cx: [f32; MAX_SHADOW_CASTERS],
    pub sh_cy: [f32; MAX_SHADOW_CASTERS],
    pub sh_cz: [f32; MAX_SHADOW_CASTERS],
    pub sh_rocc: [f32; MAX_SHADOW_CASTERS],
    pub sh_rocc2: [f32; MAX_SHADOW_CASTERS],
    pub sh_r2_self: [f32; MAX_SHADOW_CASTERS],
    pub sh_pidx: [u16; MAX_SHADOW_CASTERS],
    pub sh_bgrp: [u16; MAX_SHADOW_CASTERS],
    // Week-2 4D Zonal-Harmonic Bounce Irradiance Probe Fields
    pub sh_col_r: [f32; MAX_SHADOW_CASTERS],
    pub sh_col_g: [f32; MAX_SHADOW_CASTERS],
    pub sh_col_b: [f32; MAX_SHADOW_CASTERS],
    pub bounce_l0: [f32; 3],
    pub bounce_up: [f32; 3],
    pub bounce_dn: [f32; 3],
}

#[inline(always)]
fn project_sphere_axis_ndc(v: f32, z: f32, r: f32, inv_s: f32) -> (f32, f32) {
    let r2 = r * r;
    let d2 = v * v + z * z;
    let disc = (d2 - r2).max(0.0).sqrt();
    let denom = (z * z - r2).max(1e-4);
    let m_lo = (v * z - r * disc) / denom;
    let m_hi = (v * z + r * disc) / denom;
    (m_lo * inv_s, m_hi * inv_s)
}

#[inline(always)]
fn snake8_key_u32(tx: usize, ty: usize) -> u32 {
    let coarse = poly4_snake_enc(((tx >> 4) & 3) as u8, ((ty >> 4) & 3) as u8) as u32;
    let fine_pair = (((tx & 15) as u64) << 4) | ((ty & 15) as u64);
    let fine = (poly8_snake_enc8(fine_pair) & 0xFF) as u32;
    (coarse << 8) | fine
}

impl TSplineTileGrid {
    pub fn new(w: usize, h: usize) -> Self {
        let tx = (w + TILE_SIZE - 1) / TILE_SIZE;
        let ty = (h + TILE_SIZE - 1) / TILE_SIZE;
        let nt = tx * ty;
        Self {
            tiles_x: tx,
            tiles_y: ty,
            tile_counts: vec![0; nt],
            tile_submasks: vec![0; nt],
            tile_min_tier: vec![2; nt],
            tile_ids: vec![0; nt * MAX_TILE_TSPLINES],
            patch_submasks: vec![0; nt * MAX_TILE_TSPLINES],
            patch_min_z: vec![FAR_VIEW_DIST; MAX_TSPLINES],
            patch_oc_cq: Vec::with_capacity(MAX_TSPLINES),
            patch_macro_w: vec![0.0; MAX_TSPLINES],
            patch_z_quant: vec![0; MAX_TSPLINES],
            active_tiles: Vec::with_capacity(nt),
            shadow_casters: Vec::with_capacity(MAX_TSPLINES),
            visible_count: 0,
            swar_bt_culled: 0,
            swar_bt_inside: 0,
            swar_bt_straddle: 0,
            cascade_near: 0,
            cascade_mid: 0,
            cascade_far: 0,
            quant_bits: 12,
            conic_rational_w: 1.0,
            conic_arc_weight_lut: [1.0; 16],
            confocal_phase_lut: [0.0; 16],
            sky_scatter_lut: [1.0; 16],
            mist_part_gain: 0.25,
            s_foc: 0.04,
            inv_z_denom: 1.0,
            cached_lut_ecc: -1.0,
            cached_lut_focus: -1.0,
            max_blend_k: 0.22,
            sh_count: 0,
            sh_cx: [0.0; MAX_SHADOW_CASTERS],
            sh_cy: [0.0; MAX_SHADOW_CASTERS],
            sh_cz: [0.0; MAX_SHADOW_CASTERS],
            sh_rocc: [0.0; MAX_SHADOW_CASTERS],
            sh_rocc2: [0.0; MAX_SHADOW_CASTERS],
            sh_r2_self: [0.0; MAX_SHADOW_CASTERS],
            sh_pidx: [0; MAX_SHADOW_CASTERS],
            sh_bgrp: [0; MAX_SHADOW_CASTERS],
            sh_col_r: [0.0; MAX_SHADOW_CASTERS],
            sh_col_g: [0.0; MAX_SHADOW_CASTERS],
            sh_col_b: [0.0; MAX_SHADOW_CASTERS],
            bounce_l0: [0.0; 3],
            bounce_up: [0.0; 3],
            bounce_dn: [0.0; 3],
        }
    }

    pub fn resize(&mut self, w: usize, h: usize) {
        self.resize_tspline_grid(w, h);
    }

    fn resize_tspline_grid(&mut self, w: usize, h: usize) {
        let tx = (w + TILE_SIZE - 1) / TILE_SIZE;
        let ty = (h + TILE_SIZE - 1) / TILE_SIZE;
        if tx != self.tiles_x || ty != self.tiles_y {
            self.tiles_x = tx;
            self.tiles_y = ty;
            let nt = tx * ty;
            self.tile_counts.resize(nt, 0);
            self.tile_submasks.resize(nt, 0);
            self.tile_min_tier.resize(nt, 2);
            self.tile_ids.resize(nt * MAX_TILE_TSPLINES, 0);
            self.patch_submasks.resize(nt * MAX_TILE_TSPLINES, 0);
        }
    }

    fn project_patch_screen_bounds(
        cam: &CameraFrame,
        soa: &HfTSplineSoA,
        i: usize,
        wf: f32,
        hf: f32,
        inv_sx: f32,
        inv_sy: f32,
    ) -> Option<[f32; 4]> {
        let rel_b = sub3(soa.bound_c[i], cam.eye);
        let cz_b = dot3(rel_b, cam.fwd);
        let br = soa.bound_r[i];
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;

        if soa.kind[i] == TSplinePatchKind::RevolutionLathe {
            let c0 = soa.cp0[i];
            let ax = soa.ax_x[i];
            let ay = soa.ax_y[i];
            let az = soa.ax_z[i];
            let y0 = soa.cp3[i][0] - 0.04;
            let y1 = soa.cp3[i][1].max(y0 + 0.02) + 0.04;
            let rad = soa.anchor_pad[i];
            let mut corners_cam = [[0.0_f32; 3]; 8];
            let mut any_front = false;
            for ci in 0..8usize {
                let sx = if (ci & 1) != 0 { rad } else { -rad };
                let yk = if (ci & 2) != 0 { y1 } else { y0 };
                let sz = if (ci & 4) != 0 { rad } else { -rad };
                let wp = [
                    c0[0] + ax[0] * sx + ay[0] * yk + az[0] * sz,
                    c0[1] + ax[1] * sx + ay[1] * yk + az[1] * sz,
                    c0[2] + ax[2] * sx + ay[2] * yk + az[2] * sz,
                ];
                let rel = sub3(wp, cam.eye);
                let vx = dot3(rel, cam.right);
                let vy = dot3(rel, cam.up);
                let vz = dot3(rel, cam.fwd);
                corners_cam[ci] = [vx, vy, vz];
                if vz > NEAR_CLIP {
                    any_front = true;
                    let inv_z = 1.0 / vz;
                    let px = (vx * inv_z * inv_sx * 0.5 + 0.5) * wf;
                    let py = (0.5 - vy * inv_z * inv_sy * 0.5) * hf;
                    x_min = x_min.min(px);
                    x_max = x_max.max(px);
                    y_min = y_min.min(py);
                    y_max = y_max.max(py);
                }
            }
            if !any_front {
                return None;
            }
            for a in 0..8usize {
                let za = corners_cam[a][2];
                for bit in [1usize, 2, 4] {
                    if (a & bit) != 0 {
                        continue;
                    }
                    let b = a ^ bit;
                    let zb = corners_cam[b][2];
                    if (za > NEAR_CLIP) != (zb > NEAR_CLIP) {
                        let t = ((NEAR_CLIP + 0.005) - za) / (zb - za);
                        let vx = corners_cam[a][0] + (corners_cam[b][0] - corners_cam[a][0]) * t;
                        let vy = corners_cam[a][1] + (corners_cam[b][1] - corners_cam[a][1]) * t;
                        let inv_z = 1.0 / (NEAR_CLIP + 0.005);
                        let px = (vx * inv_z * inv_sx * 0.5 + 0.5) * wf;
                        let py = (0.5 - vy * inv_z * inv_sy * 0.5) * hf;
                        x_min = x_min.min(px);
                        x_max = x_max.max(px);
                        y_min = y_min.min(py);
                        y_max = y_max.max(py);
                    }
                }
            }
            x_min -= 2.0;
            x_max += 2.0;
            y_min -= 2.0;
            y_max += 2.0;
        } else {
            let pad_world = soa.anchor_pad[i]
                + if soa.kind[i] == TSplinePatchKind::SweptTube { 0.03 } else { 0.0 };
            let z_thresh = (NEAR_CLIP + pad_world + 0.02).max(pad_world + 0.02);
            let mut any_front = false;
            let mut near_clip_touch = false;
            for &pt in &soa.anchors[i] {
                let rel = sub3(pt, cam.eye);
                let cz = dot3(rel, cam.fwd);
                if cz + pad_world <= NEAR_CLIP {
                    continue;
                }
                any_front = true;
                if cz <= z_thresh {
                    near_clip_touch = true;
                    continue;
                }
                let vx = dot3(rel, cam.right);
                let vy = dot3(rel, cam.up);
                let (nx0, nx1) = project_sphere_axis_ndc(vx, cz, pad_world, inv_sx);
                let (ny0, ny1) = project_sphere_axis_ndc(vy, cz, pad_world, inv_sy);
                let px0 = (nx0 * 0.5 + 0.5) * wf - 1.5;
                let px1 = (nx1 * 0.5 + 0.5) * wf + 1.5;
                let py0 = (0.5 - ny1 * 0.5) * hf - 1.5;
                let py1 = (0.5 - ny0 * 0.5) * hf + 1.5;
                x_min = x_min.min(px0);
                x_max = x_max.max(px1);
                y_min = y_min.min(py0);
                y_max = y_max.max(py1);
            }
            if !any_front && !near_clip_touch {
                return None;
            }
            if near_clip_touch || !x_min.is_finite() {
                if cz_b > br + NEAR_CLIP + 0.02 {
                    let vx_b = dot3(rel_b, cam.right);
                    let vy_b = dot3(rel_b, cam.up);
                    let (nx0, nx1) = project_sphere_axis_ndc(vx_b, cz_b, br, inv_sx);
                    let (ny0, ny1) = project_sphere_axis_ndc(vy_b, cz_b, br, inv_sy);
                    x_min = (nx0 * 0.5 + 0.5) * wf - 2.0;
                    x_max = (nx1 * 0.5 + 0.5) * wf + 2.0;
                    y_min = (0.5 - ny1 * 0.5) * hf - 2.0;
                    y_max = (0.5 - ny0 * 0.5) * hf + 2.0;
                } else {
                    x_min = 0.0;
                    x_max = wf;
                    y_min = 0.0;
                    y_max = hf;
                }
            }
        }
        if x_max < 0.0 || x_min >= wf || y_max < 0.0 || y_min >= hf {
            return None;
        }
        Some([x_min, x_max, y_min, y_max])
    }

    fn build_shadow_and_bounce_probes(
        &mut self,
        soa: &HfTSplineSoA,
        l0_sum: [f32; 3],
        l0_w: f32,
        up_sum: [f32; 3],
        up_w: f32,
        dn_sum: [f32; 3],
        dn_w: f32,
    ) {
        if self.shadow_casters.len() > 1 {
            self.shadow_casters.sort_by(|&a, &b| {
                let ia = a as usize;
                let ib = b as usize;
                let wa = soa.bound_r[ia] * (1.0 + 0.12 * soa.bound_y[ia].clamp(0.0, 6.0));
                let wb = soa.bound_r[ib] * (1.0 + 0.12 * soa.bound_y[ib].clamp(0.0, 6.0));
                wb.partial_cmp(&wa).unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        self.sh_count = self.shadow_casters.len().min(MAX_SHADOW_CASTERS);
        for ci in 0..self.sh_count {
            let pidx = self.shadow_casters[ci] as usize;
            let br = soa.bound_r[pidx];
            let rocc = br * 0.62;
            self.sh_cx[ci] = soa.bound_x[pidx];
            self.sh_cy[ci] = soa.bound_y[pidx];
            self.sh_cz[ci] = soa.bound_z[pidx];
            self.sh_rocc[ci] = rocc;
            self.sh_rocc2[ci] = rocc * rocc;
            self.sh_r2_self[ci] = 0.45 * br * br;
            self.sh_pidx[ci] = pidx as u16;
            self.sh_bgrp[ci] = soa.blend_group[pidx];
            let ca = soa.color_a[pidx];
            let cb = soa.color_b[pidx];
            self.sh_col_r[ci] = (0.5 * (ca[0] + cb[0])).clamp(0.02, 1.5);
            self.sh_col_g[ci] = (0.5 * (ca[1] + cb[1])).clamp(0.02, 1.5);
            self.sh_col_b[ci] = (0.5 * (ca[2] + cb[2])).clamp(0.02, 1.5);
        }
        let inv_l0 = if l0_w > 1e-5 { 1.0 / l0_w } else { 0.0 };
        let l0 = mul3(l0_sum, inv_l0);
        self.bounce_l0 = l0;
        self.bounce_up = if up_w > 1e-5 { mul3(up_sum, 1.0 / up_w) } else { l0 };
        self.bounce_dn = if dn_w > 1e-5 { mul3(dn_sum, 1.0 / dn_w) } else { l0 };
    }

    pub fn bin_tsplines(&mut self, cam: &CameraFrame, soa: &HfTSplineSoA, ecc: f32, focus: f32) {
        self.resize(cam.w, cam.h);
        let nt = self.tiles_x * self.tiles_y;
        self.tile_counts.fill(0);
        self.tile_submasks.fill(0);
        self.tile_min_tier.fill(2);
        self.active_tiles.clear();
        self.shadow_casters.clear();
        self.sh_count = 0;
        self.max_blend_k = 0.22;
        self.bounce_l0 = [0.0; 3];
        self.bounce_up = [0.0; 3];
        self.bounce_dn = [0.0; 3];
        self.visible_count = 0;
        self.swar_bt_culled = 0;
        self.swar_bt_inside = 0;
        self.swar_bt_straddle = 0;
        self.cascade_near = 0;
        self.cascade_mid = 0;
        self.cascade_far = 0;

        if (ecc - self.cached_lut_ecc).abs() > 1e-6 || (focus - self.cached_lut_focus).abs() > 1e-6 {
            let foc_z = focus.abs().max(0.25);
            self.s_foc = 0.04 * foc_z;
            self.inv_z_denom = 1.0 / ((FAR_VIEW_DIST - NEAR_CLIP) * self.s_foc).asinh().max(1e-6);

            let foc_safe = focus.abs().max(0.20);
            let conic_p = hf_conic_from_eccentricity(ecc, 1.0, 0.72, foc_safe);
            let proj_q = hf_conic_to_projective_quadric(&conic_p);
            self.conic_rational_w = conic_p.rational_w;
            for k in 0..16usize {
                let u = (k as f32 + 0.5) / 16.0;
                let (_, _, curv) = eval_hf_rational_conic_arc(
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    conic_p.rational_w,
                    u,
                );
                let th = (k as f32) * (PI / 16.0);
                let (st, ct) = (fast_sin(th), fast_cos(th));
                let r_p = (conic_p.semi_latus_p / (1.0 + ecc.max(0.0) * ct).max(0.15)).clamp(0.05, 8.0);
                let q_res = proj_q.eval(r_p * ct, r_p * st).abs();
                let arc_w = (1.0 + 0.12 * curv.clamp(0.0, 4.0) - 0.01 * q_res.min(1.0)).clamp(0.85, 1.48);
                self.conic_arc_weight_lut[k] = arc_w;
                let (cx, cy) = pn_hyp_fwd_confocal(6, (k as i64) + 7, ecc as f64, foc_safe as f64);
                self.confocal_phase_lut[k] = (((cx.abs() + cy.abs()) as f32) * (0.94 + 0.06 * arc_w)).min(6.0);
                let (ray_t, _mie_p, ozone_w) = hf_sky_scatter_transmittance((k as f32) / 15.0, 0.5, ecc, foc_safe);
                self.sky_scatter_lut[k] = (0.88 + 0.18 * ray_t - 0.08 * ozone_w).clamp(0.75, 1.15);
            }
            self.mist_part_gain = hf_embedded_particulate_weight(0.35, 0.35, 0.18, ecc, foc_safe);
            self.cached_lut_ecc = ecc;
            self.cached_lut_focus = focus;
        }

        let n = soa.count.min(MAX_TSPLINES);
        let q_preset = hf_select_quant_preset(n);
        self.quant_bits = q_preset.bits;
        let pow2_idx = if q_preset.dim >= 12 {
            0
        } else if q_preset.dim >= 9 {
            1
        } else if q_preset.dim >= 5 {
            2
        } else {
            3
        };
        if n == 0 {
            return;
        }
        self.patch_min_z.resize(n, FAR_VIEW_DIST);
        self.patch_oc_cq.resize(n, [0.0; 4]);
        self.patch_macro_w.resize(n, 0.0);
        self.patch_z_quant.resize(n, 0);

        let planes = cam.frustum_planes();
        let mut bt_outside = [false; MAX_TSPLINES];
        let mut r_pad_chunk = [0.0_f32; 64];
        let mut base_i = 0usize;
        while base_i < n {
            let chunk_len = (n - base_i).min(64);
            for k in 0..chunk_len {
                let idx_p = base_i + k;
                let cz = dot3(sub3(soa.bound_c[idx_p], cam.eye), cam.fwd);
                let br = soa.bound_r[idx_p];
                r_pad_chunk[k] = br + hf_frustum_clip_margin(br, cz.max(NEAR_CLIP), ecc, focus);
            }
            let bt = frustum_cull_spheres_64(
                &planes,
                &soa.bound_x[base_i..base_i + chunk_len],
                &soa.bound_y[base_i..base_i + chunk_len],
                &soa.bound_z[base_i..base_i + chunk_len],
                &r_pad_chunk[..chunk_len],
            );
            let valid_mask = if chunk_len == 64 { u64::MAX } else { (1u64 << chunk_len) - 1 };
            let neg_m = bt.neg & valid_mask;
            let pos_m = bt.pos & valid_mask;
            self.swar_bt_culled += neg_m.count_ones() as usize;
            self.swar_bt_inside += pos_m.count_ones() as usize;
            self.swar_bt_straddle += (!(pos_m | neg_m) & valid_mask).count_ones() as usize;
            if neg_m != 0 {
                for k in 0..chunk_len {
                    if ((neg_m >> k) & 1) != 0 {
                        bt_outside[base_i + k] = true;
                    }
                }
            }
            base_i += chunk_len;
        }

        let wf = cam.w as f32;
        let hf = cam.h as f32;
        let inv_sx = 1.0 / (cam.aspect * cam.tan_half_fov).max(1e-5);
        let inv_sy = 1.0 / cam.tan_half_fov.max(1e-5);
        let mut l0_sum = [0.0_f32; 3];
        let mut l0_w = 0.0_f32;
        let mut up_sum = [0.0_f32; 3];
        let mut up_w = 0.0_f32;
        let mut dn_sum = [0.0_f32; 3];
        let mut dn_w = 0.0_f32;

        for i in 0..n {
            if soa.cast_shadow[i] {
                self.shadow_casters.push(i as u16);
            }
            if bt_outside[i] {
                continue;
            }
            let ocx = cam.eye[0] - soa.bound_x[i];
            let ocy = cam.eye[1] - soa.bound_y[i];
            let ocz = cam.eye[2] - soa.bound_z[i];
            let br = soa.bound_r[i];
            let dist_sq = ocx * ocx + ocy * ocy + ocz * ocz;
            self.patch_oc_cq[i] = [ocx, ocy, ocz, dist_sq - br * br];
            let cz_b = -(ocx * cam.fwd[0] + ocy * cam.fwd[1] + ocz * cam.fwd[2]);
            if cz_b + br <= NEAR_CLIP || cz_b - br >= FAR_VIEW_DIST {
                continue;
            }
            let min_ray_z = (dist_sq.sqrt() - br).max(NEAR_CLIP);
            self.patch_min_z[i] = min_ray_z;
            let z_hf = hf_z_encode_f32(min_ray_z, NEAR_CLIP, FAR_VIEW_DIST, focus);
            self.patch_z_quant[i] = poly_swar_quant_bin_pow2(z_hf, pow2_idx);
            let (macro_w, _, bal_tier) = hf_fullview_cascade_f32(min_ray_z, NEAR_CLIP, FAR_VIEW_DIST, ecc, focus);
            self.patch_macro_w[i] = macro_w;
            let tier_u8 = if bal_tier < 0 { 0u8 } else if bal_tier == 0 { 1u8 } else { 2u8 };

            let Some([x_min, x_max, y_min, y_max]) =
                Self::project_patch_screen_bounds(cam, soa, i, wf, hf, inv_sx, inv_sy)
            else {
                continue;
            };
            self.visible_count += 1;
            if soa.blend_group[i] != 0 {
                self.max_blend_k = self.max_blend_k.max(soa.blend_k[i].clamp(0.04, 0.65));
            }
            match tier_u8 {
                0 => self.cascade_near += 1,
                1 => self.cascade_mid += 1,
                _ => self.cascade_far += 1,
            }

            let w_a = (br * br).clamp(0.002, 16.0);
            let avg_c = mul3(add3(soa.color_a[i], soa.color_b[i]), 0.5);
            l0_sum = add3(l0_sum, mul3(avg_c, w_a));
            l0_w += w_a;
            if soa.bound_y[i] >= 1.2 {
                up_sum = add3(up_sum, mul3(avg_c, w_a));
                up_w += w_a;
            } else {
                dn_sum = add3(dn_sum, mul3(avg_c, w_a));
                dn_w += w_a;
            }

            let qx0 = ((x_min.floor() as isize).clamp(0, cam.w as isize - 1) as usize) / 4;
            let qx1 = ((x_max.ceil() as isize).clamp(0, cam.w as isize - 1) as usize) / 4;
            let qy0 = ((y_min.floor() as isize).clamp(0, cam.h as isize - 1) as usize) / 4;
            let qy1 = ((y_max.ceil() as isize).clamp(0, cam.h as isize - 1) as usize) / 4;

            let tx0 = qx0 / 4;
            let tx1 = (qx1 / 4).min(self.tiles_x - 1);
            let ty0 = qy0 / 4;
            let ty1 = (qy1 / 4).min(self.tiles_y - 1);

            for ty in ty0..=ty1 {
                let t_base_y = ty * 4;
                let mut row_mask = 0u16;
                for sy in 0..4 {
                    let qy = t_base_y + sy;
                    if qy >= qy0 && qy <= qy1 {
                        row_mask |= 0xF << (sy * 4);
                    }
                }
                if row_mask == 0 {
                    continue;
                }
                for tx in tx0..=tx1 {
                    let t_base_x = tx * 4;
                    let mut col_mask = 0u16;
                    for sx in 0..4 {
                        let qx = t_base_x + sx;
                        if qx >= qx0 && qx <= qx1 {
                            col_mask |= 0x1111 << sx;
                        }
                    }
                    let smask = row_mask & col_mask;
                    if smask == 0 {
                        continue;
                    }
                    let tid = ty * self.tiles_x + tx;
                    let cnt = self.tile_counts[tid] as usize;
                    if cnt < MAX_TILE_TSPLINES {
                        let slot = tid * MAX_TILE_TSPLINES + cnt;
                        self.tile_ids[slot] = i as u16;
                        self.patch_submasks[slot] = smask;
                        self.tile_counts[tid] = (cnt + 1) as u16;
                        self.tile_submasks[tid] |= smask;
                        if tier_u8 < self.tile_min_tier[tid] {
                            self.tile_min_tier[tid] = tier_u8;
                        }
                    }
                }
            }
        }

        self.build_shadow_and_bounce_probes(soa, l0_sum, l0_w, up_sum, up_w, dn_sum, dn_w);

        for tid in 0..nt {
            let cnt = self.tile_counts[tid] as usize;
            if cnt == 0 {
                continue;
            }
            if cnt > 1 {
                let base = tid * MAX_TILE_TSPLINES;
                for k in 1..cnt {
                    let id_k = self.tile_ids[base + k];
                    let sm_k = self.patch_submasks[base + k];
                    let z_k = self.patch_min_z[id_k as usize];
                    let mut j = k;
                    while j > 0 && self.patch_min_z[self.tile_ids[base + j - 1] as usize] > z_k {
                        self.tile_ids[base + j] = self.tile_ids[base + j - 1];
                        self.patch_submasks[base + j] = self.patch_submasks[base + j - 1];
                        j -= 1;
                    }
                    self.tile_ids[base + j] = id_k;
                    self.patch_submasks[base + j] = sm_k;
                }
            }
            self.active_tiles.push(tid as u32);
        }

        let tiles_x = self.tiles_x;
        let tile_min_tier = &self.tile_min_tier;
        let tile_counts = &self.tile_counts;
        self.active_tiles.sort_by_cached_key(|&tid| {
            let t = tid as usize;
            let cnt = tile_counts[t] as u64;
            let bucket: u64 = if cnt >= 24 {
                0
            } else if cnt >= 12 {
                1
            } else if cnt >= 5 {
                2
            } else {
                3
            };
            let inv_cnt_q: u64 = (63u64.saturating_sub(cnt.min(63))) >> 2;
            let tx = t % tiles_x;
            let ty = t / tiles_x;
            let spatial = (morton23_tile_key(tx, ty, tile_min_tier[t]) << 12)
                | (snake8_key_u32(tx, ty) as u64);
            (bucket << 56) | (inv_cnt_q << 48) | (spatial & 0x0000_FFFF_FFFF_FFFF)
        });
    }
}

/// Real-time spring-damper control-point + wave phase dynamics solver for `HfTSplineSoA`.
pub struct HfTSplineDynamics {
    pub indices: Vec<usize>,
    pub rest_cp0: Vec<[f32; 3]>,
    pub rest_cp1: Vec<[f32; 3]>,
    pub rest_cp2: Vec<[f32; 3]>,
    pub rest_cp3: Vec<[f32; 3]>,
    pub vel_cp1: Vec<[f32; 3]>,
    pub vel_cp2: Vec<[f32; 3]>,
    pub vel_cp3: Vec<[f32; 3]>,
    pub stiffness: Vec<f32>,
    pub damping: Vec<f32>,
    pub wind_gain: Vec<f32>,
}

impl HfTSplineDynamics {
    pub fn new() -> Self {
        Self {
            indices: Vec::new(),
            rest_cp0: Vec::new(),
            rest_cp1: Vec::new(),
            rest_cp2: Vec::new(),
            rest_cp3: Vec::new(),
            vel_cp1: Vec::new(),
            vel_cp2: Vec::new(),
            vel_cp3: Vec::new(),
            stiffness: Vec::new(),
            damping: Vec::new(),
            wind_gain: Vec::new(),
        }
    }

    pub fn register_patch(
        &mut self,
        soa: &HfTSplineSoA,
        idx: usize,
        stiffness: f32,
        damping: f32,
        wind_gain: f32,
    ) {
        if idx >= soa.count {
            return;
        }
        self.indices.push(idx);
        self.rest_cp0.push(soa.cp0[idx]);
        self.rest_cp1.push(soa.cp1[idx]);
        self.rest_cp2.push(soa.cp2[idx]);
        self.rest_cp3.push(soa.cp3[idx]);
        self.vel_cp1.push([0.0; 3]);
        self.vel_cp2.push([0.0; 3]);
        self.vel_cp3.push([0.0; 3]);
        self.stiffness.push(stiffness.max(0.5));
        self.damping.push(damping.max(0.05));
        self.wind_gain.push(wind_gain);
    }

    pub fn step_into_soa(
        &mut self,
        soa: &mut HfTSplineSoA,
        dt: f32,
        time: f32,
        wind: [f32; 3],
        impulse_pos: Option<[f32; 3]>,
        impulse_strength: f32,
    ) -> f32 {
        let dt_c = dt.clamp(0.0, 0.033);
        let mut max_disp = 0.0_f32;
        for s_i in 0..self.indices.len() {
            let pidx = self.indices[s_i];
            if pidx >= soa.count {
                continue;
            }
            if soa.wave_freq[pidx].abs() > 1e-5 {
                soa.wave_phase[pidx] += dt_c * soa.wave_freq[pidx];
            }
            let k = self.stiffness[s_i];
            let c = self.damping[s_i];
            let wg = self.wind_gain[s_i];
            let foc = soa.focus[pidx].abs().max(0.25);
            let sw1 = hf_cantilever_sway_f32(0.35, 1.0, foc);
            let sw2 = hf_cantilever_sway_f32(0.70, 1.0, foc);
            let sw3 = hf_cantilever_sway_f32(1.00, 1.0, foc);
            let gust = 0.65 + 0.35 * fast_sin(time * 2.4 + (pidx as f32) * 0.7);
            let imp = if let Some(ip) = impulse_pos {
                let dvec = sub3(self.rest_cp3[s_i], ip);
                let d2 = dot3(dvec, dvec);
                let fo = hf_impulse_falloff_f32(d2, 2.25, foc);
                let dir = if d2 > 1e-6 { mul3(dvec, 1.0 / d2.sqrt()) } else { [0.0, 1.0, 0.0] };
                mul3(dir, impulse_strength * fo)
            } else {
                [0.0; 3]
            };
            let leverage = [sw1, sw2, sw3];
            let rests = [self.rest_cp1[s_i], self.rest_cp2[s_i], self.rest_cp3[s_i]];
            let cps = [&mut soa.cp1[pidx], &mut soa.cp2[pidx], &mut soa.cp3[pidx]];
            let vels = [&mut self.vel_cp1[s_i], &mut self.vel_cp2[s_i], &mut self.vel_cp3[s_i]];
            let mut patch_disp2 = 0.0_f32;
            for node in 0..3usize {
                let w = leverage[node];
                for axis in 0..3usize {
                    let disp = cps[node][axis] - rests[node][axis];
                    let f = -k * disp - c * vels[node][axis] + (wind[axis] * gust * wg + imp[axis]) * w;
                    vels[node][axis] = (vels[node][axis] + f * dt_c).clamp(-12.0, 12.0);
                    cps[node][axis] += vels[node][axis] * dt_c;
                    let nd = cps[node][axis] - rests[node][axis];
                    patch_disp2 += nd * nd;
                }
            }
            let p_disp = (patch_disp2 / 3.0).sqrt();
            if p_disp > max_disp {
                max_disp = p_disp;
            }
            soa.refit_patch_bounds(pidx);
        }
        max_disp
    }
}

pub use crate::hf_tspline_conic::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tspline_grid_confocal_conic_lut_all_regimes() {
        let mut soa = HfTSplineSoA::with_capacity(4);
        soa.push(HfTSplineDesc {
            cp0: [0.0, 0.0, 3.0],
            cp1: [0.0, 0.5, 3.0],
            cp2: [0.0, 1.0, 3.0],
            cp3: [0.0, 1.5, 3.0],
            radii: [0.2, 0.2, 0.2, 0.2],
            mat: TSplineMatTag::BronzeGold,
            ..Default::default()
        });
        let cam = CameraFrame::build([0.0, 0.7, 0.0], [0.0, 0.7, 3.0], 50.0, 160, 90);
        let mut grid = TSplineTileGrid::new(160, 90);
        for ecc in [0.5_f32, 1.0, 1.6] {
            grid.bin_tsplines(&cam, &soa, ecc, 1.25);
            assert!(grid.conic_rational_w.is_finite() && grid.conic_rational_w > 0.0);
            for &w in &grid.conic_arc_weight_lut {
                assert!(w.is_finite() && (0.85..=1.48).contains(&w), "ecc={} w={}", ecc, w);
            }
        }
    }
}

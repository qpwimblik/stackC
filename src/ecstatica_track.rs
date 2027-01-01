//! Track spline, ellipsoid SoA, tile grid binner, and legacy GPU texture packer (ecstatica_track).

use std::f32::consts::PI;

use crate::altbt_swar::frustum_cull_spheres_64;
use crate::ecstatica_core::*;
use crate::hyperfocal::{
    bishop_transport, build_hf_arc_length_lut, clamp_f64, eval_hf_chain3_cached,
    hf_asinh_fast_f32, hf_frustum_clip_margin, mix_f64, HfFocusCache,
};
use crate::poly_swar::{poly4_snake_enc, poly8_snake_enc8};

pub const MAX_TILE_ELLIPS: usize = 64;
pub const MAX_TILE_TRACK: usize = 16;
pub const MAX_EXHAUST_PLUMES: usize = 12;
pub const MAX_VOL_PARTICULATES: usize = 128;
pub const TRACK_NODES: usize = 384;
pub const SHADOW_GRID_N: usize = 32;
pub const SHADOW_CELL_MAX: usize = 16;
pub const SHADOW_WORLD_HALF: f32 = 256.0;
pub const MAX_ELLIPSOIDS: usize = 640;
pub const HARMONY_GATES: usize = 18;
pub const BOOST_PAD_S: [f32; 8] = [0.06, 0.17, 0.30, 0.43, 0.56, 0.69, 0.82, 0.94];

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MaterialKind {
    CeramicHull = 0,
    SkinSss = 1,
    SilkCloth = 2,
    GlassCanopy = 3,
    TerraceStone = 4,
    FoliageSss = 5,
    LanternGlow = 6,
    CloudMist = 7,
    PlasmaRing = 8,
    HairAniso = 9,
    WoodBark = 10,
}

#[derive(Clone)]
pub struct EllipsoidSoA {
    pub count: usize,
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
    pub cz: Vec<f32>,
    pub rx: Vec<f32>,
    pub ry: Vec<f32>,
    pub rz: Vec<f32>,
    pub bound_r: Vec<f32>,
    // World-space semi-axes (b0*rx, b1*ry, b2*rz) for tight OBB/Ellipsoid screen projection
    pub bx: Vec<[f32; 3]>,
    pub by: Vec<[f32; 3]>,
    pub bz: Vec<[f32; 3]>,
    // Q = S^-1 * R^T rows
    pub q00: Vec<f32>,
    pub q01: Vec<f32>,
    pub q02: Vec<f32>,
    pub q10: Vec<f32>,
    pub q11: Vec<f32>,
    pub q12: Vec<f32>,
    pub q20: Vec<f32>,
    pub q21: Vec<f32>,
    pub q22: Vec<f32>,
    pub min_inv_r: Vec<f32>,
    pub col_r: Vec<f32>,
    pub col_g: Vec<f32>,
    pub col_b: Vec<f32>,
    pub rough: Vec<f32>,
    pub metal: Vec<f32>,
    pub sss: Vec<f32>,
    pub emissive: Vec<f32>,
    pub blend_k: Vec<f32>,
    pub blend_group: Vec<u16>,
    pub mat_id: Vec<u8>,
    pub cast_shadow: Vec<u8>,
}

pub struct EllipsoidDesc {
    pub center: [f32; 3],
    pub radii: [f32; 3],
    pub basis: [[f32; 3]; 3],
    pub color: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub sss: f32,
    pub emissive: f32,
    pub blend_k: f32,
    pub blend_group: u16,
    pub mat: MaterialKind,
    pub cast_shadow: bool,
}

impl Default for EllipsoidDesc {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            radii: [1.0, 1.0, 1.0],
            basis: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            color: [0.8, 0.8, 0.8],
            rough: 0.35,
            metal: 0.0,
            sss: 0.0,
            emissive: 0.0,
            blend_k: 0.35,
            blend_group: 0,
            mat: MaterialKind::CeramicHull,
            cast_shadow: true,
        }
    }
}

pub fn euler_basis(yaw: f32, pitch: f32, roll: f32) -> [[f32; 3]; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    let fwd = norm3([sy * cp, sp, cy * cp]);
    let world_up = [0.0, 1.0, 0.0];
    let r0 = norm3(cross3(world_up, fwd));
    let u0 = cross3(fwd, r0);
    let right = add3(mul3(r0, cr), mul3(u0, sr));
    let up = sub3(mul3(u0, cr), mul3(r0, sr));
    [right, up, fwd]
}

pub fn dir_basis(fwd: [f32; 3], up_hint: [f32; 3]) -> [[f32; 3]; 3] {
    let f = norm3(fwd);
    let r = norm3(cross3(up_hint, f));
    let u = cross3(f, r);
    [r, u, f]
}

impl EllipsoidSoA {
    pub fn with_capacity(cap: usize) -> Self {
        Self::alloc_ellipsoid_soa(cap)
    }

    fn alloc_ellipsoid_soa(cap: usize) -> Self {
        Self {
            count: 0,
            cx: Vec::with_capacity(cap),
            cy: Vec::with_capacity(cap),
            cz: Vec::with_capacity(cap),
            rx: Vec::with_capacity(cap),
            ry: Vec::with_capacity(cap),
            rz: Vec::with_capacity(cap),
            bound_r: Vec::with_capacity(cap),
            bx: Vec::with_capacity(cap),
            by: Vec::with_capacity(cap),
            bz: Vec::with_capacity(cap),
            q00: Vec::with_capacity(cap),
            q01: Vec::with_capacity(cap),
            q02: Vec::with_capacity(cap),
            q10: Vec::with_capacity(cap),
            q11: Vec::with_capacity(cap),
            q12: Vec::with_capacity(cap),
            q20: Vec::with_capacity(cap),
            q21: Vec::with_capacity(cap),
            q22: Vec::with_capacity(cap),
            min_inv_r: Vec::with_capacity(cap),
            col_r: Vec::with_capacity(cap),
            col_g: Vec::with_capacity(cap),
            col_b: Vec::with_capacity(cap),
            rough: Vec::with_capacity(cap),
            metal: Vec::with_capacity(cap),
            sss: Vec::with_capacity(cap),
            emissive: Vec::with_capacity(cap),
            blend_k: Vec::with_capacity(cap),
            blend_group: Vec::with_capacity(cap),
            mat_id: Vec::with_capacity(cap),
            cast_shadow: Vec::with_capacity(cap),
        }
    }

    pub fn clear(&mut self) {
        self.count = 0;
        self.cx.clear();
        self.cy.clear();
        self.cz.clear();
        self.rx.clear();
        self.ry.clear();
        self.rz.clear();
        self.bound_r.clear();
        self.bx.clear();
        self.by.clear();
        self.bz.clear();
        self.q00.clear();
        self.q01.clear();
        self.q02.clear();
        self.q10.clear();
        self.q11.clear();
        self.q12.clear();
        self.q20.clear();
        self.q21.clear();
        self.q22.clear();
        self.min_inv_r.clear();
        self.col_r.clear();
        self.col_g.clear();
        self.col_b.clear();
        self.rough.clear();
        self.metal.clear();
        self.sss.clear();
        self.emissive.clear();
        self.blend_k.clear();
        self.blend_group.clear();
        self.mat_id.clear();
        self.cast_shadow.clear();
    }

    pub fn truncate(&mut self, len: usize) {
        let n = len.min(self.count);
        self.count = n;
        self.cx.truncate(n);
        self.cy.truncate(n);
        self.cz.truncate(n);
        self.rx.truncate(n);
        self.ry.truncate(n);
        self.rz.truncate(n);
        self.bound_r.truncate(n);
        self.bx.truncate(n);
        self.by.truncate(n);
        self.bz.truncate(n);
        self.q00.truncate(n);
        self.q01.truncate(n);
        self.q02.truncate(n);
        self.q10.truncate(n);
        self.q11.truncate(n);
        self.q12.truncate(n);
        self.q20.truncate(n);
        self.q21.truncate(n);
        self.q22.truncate(n);
        self.min_inv_r.truncate(n);
        self.col_r.truncate(n);
        self.col_g.truncate(n);
        self.col_b.truncate(n);
        self.rough.truncate(n);
        self.metal.truncate(n);
        self.sss.truncate(n);
        self.emissive.truncate(n);
        self.blend_k.truncate(n);
        self.blend_group.truncate(n);
        self.mat_id.truncate(n);
        self.cast_shadow.truncate(n);
    }

    pub fn push(&mut self, d: EllipsoidDesc) {
        if self.count >= MAX_ELLIPSOIDS {
            return;
        }
        let rx = d.radii[0].max(0.005);
        let ry = d.radii[1].max(0.005);
        let rz = d.radii[2].max(0.005);
        let irx = 1.0 / rx;
        let iry = 1.0 / ry;
        let irz = 1.0 / rz;
        let b0 = norm3(d.basis[0]);
        let b1 = norm3(d.basis[1]);
        let b2 = norm3(d.basis[2]);
        self.cx.push(d.center[0]);
        self.cy.push(d.center[1]);
        self.cz.push(d.center[2]);
        self.rx.push(rx);
        self.ry.push(ry);
        self.rz.push(rz);
        self.bound_r.push(rx.max(ry).max(rz));
        self.bx.push(mul3(b0, rx));
        self.by.push(mul3(b1, ry));
        self.bz.push(mul3(b2, rz));
        self.q00.push(b0[0] * irx);
        self.q01.push(b0[1] * irx);
        self.q02.push(b0[2] * irx);
        self.q10.push(b1[0] * iry);
        self.q11.push(b1[1] * iry);
        self.q12.push(b1[2] * iry);
        self.q20.push(b2[0] * irz);
        self.q21.push(b2[1] * irz);
        self.q22.push(b2[2] * irz);
        self.min_inv_r.push(irx.max(iry).max(irz));
        self.col_r.push(d.color[0]);
        self.col_g.push(d.color[1]);
        self.col_b.push(d.color[2]);
        self.rough.push(d.rough.clamp(0.04, 1.0));
        self.metal.push(d.metal.clamp(0.0, 1.0));
        self.sss.push(d.sss.clamp(0.0, 2.0));
        self.emissive.push(d.emissive.max(0.0));
        self.blend_k.push(d.blend_k.max(0.02));
        self.blend_group.push(d.blend_group);
        self.mat_id.push(d.mat as u8);
        self.cast_shadow.push(if d.cast_shadow { 1 } else { 0 });
        self.count += 1;
    }

    #[inline]
    pub fn transform_dir(&self, i: usize, v: [f32; 3]) -> [f32; 3] {
        [
            self.q00[i] * v[0] + self.q01[i] * v[1] + self.q02[i] * v[2],
            self.q10[i] * v[0] + self.q11[i] * v[1] + self.q12[i] * v[2],
            self.q20[i] * v[0] + self.q21[i] * v[1] + self.q22[i] * v[2],
        ]
    }

    #[inline]
    pub fn transform_normal(&self, i: usize, q_local: [f32; 3]) -> [f32; 3] {
        let nx = self.q00[i] * q_local[0] + self.q10[i] * q_local[1] + self.q20[i] * q_local[2];
        let ny = self.q01[i] * q_local[0] + self.q11[i] * q_local[1] + self.q21[i] * q_local[2];
        let nz = self.q02[i] * q_local[0] + self.q12[i] * q_local[1] + self.q22[i] * q_local[2];
        norm3([nx, ny, nz])
    }

    #[inline]
    pub fn ray_interval(&self, i: usize, ro: [f32; 3], rd: [f32; 3]) -> Option<(f32, f32)> {
        let rel = [ro[0] - self.cx[i], ro[1] - self.cy[i], ro[2] - self.cz[i]];
        let o = self.transform_dir(i, rel);
        let d = self.transform_dir(i, rd);
        let a = dot3(d, d);
        let b = dot3(o, d);
        let c = dot3(o, o) - 1.0;
        let disc = b * b - a * c;
        if disc < 0.0 || a < 1e-12 {
            return None;
        }
        let sq = disc.sqrt();
        let inv_a = 1.0 / a;
        let t0 = (-b - sq) * inv_a;
        let t1 = (-b + sq) * inv_a;
        if t1 <= NEAR_CLIP * 0.2 {
            None
        } else {
            Some((t0, t1))
        }
    }

    #[inline]
    pub fn ray_interval_pre(&self, i: usize, o: [f32; 3], c: f32, rd: [f32; 3]) -> Option<(f32, f32)> {
        debug_assert!(i < self.count);
        let d = unsafe {
            [
                *self.q00.get_unchecked(i) * rd[0] + *self.q01.get_unchecked(i) * rd[1] + *self.q02.get_unchecked(i) * rd[2],
                *self.q10.get_unchecked(i) * rd[0] + *self.q11.get_unchecked(i) * rd[1] + *self.q12.get_unchecked(i) * rd[2],
                *self.q20.get_unchecked(i) * rd[0] + *self.q21.get_unchecked(i) * rd[1] + *self.q22.get_unchecked(i) * rd[2],
            ]
        };
        let a = dot3(d, d);
        let b = dot3(o, d);
        let disc = b * b - a * c;
        if disc < 0.0 || a < 1e-12 {
            return None;
        }
        let sq = disc.sqrt();
        let inv_a = 1.0 / a;
        let t0 = (-b - sq) * inv_a;
        let t1 = (-b + sq) * inv_a;
        if t1 <= NEAR_CLIP * 0.2 {
            None
        } else {
            Some((t0, t1))
        }
    }

    #[inline]
    pub fn sd_only(&self, i: usize, p: [f32; 3]) -> f32 {
        debug_assert!(i < self.count);
        unsafe {
            let rx = p[0] - *self.cx.get_unchecked(i);
            let ry = p[1] - *self.cy.get_unchecked(i);
            let rz = p[2] - *self.cz.get_unchecked(i);
            let m00 = *self.q00.get_unchecked(i);
            let m01 = *self.q01.get_unchecked(i);
            let m02 = *self.q02.get_unchecked(i);
            let m10 = *self.q10.get_unchecked(i);
            let m11 = *self.q11.get_unchecked(i);
            let m12 = *self.q12.get_unchecked(i);
            let m20 = *self.q20.get_unchecked(i);
            let m21 = *self.q21.get_unchecked(i);
            let m22 = *self.q22.get_unchecked(i);
            let q0 = m00 * rx + m01 * ry + m02 * rz;
            let q1 = m10 * rx + m11 * ry + m12 * rz;
            let q2 = m20 * rx + m21 * ry + m22 * rz;
            let k0 = (q0 * q0 + q1 * q1 + q2 * q2).sqrt().max(1e-6);
            let gx = m00 * q0 + m10 * q1 + m20 * q2;
            let gy = m01 * q0 + m11 * q1 + m21 * q2;
            let gz = m02 * q0 + m12 * q1 + m22 * q2;
            let g_len = (gx * gx + gy * gy + gz * gz).sqrt().max(1e-5);
            k0 * (k0 - 1.0) / g_len
        }
    }

    #[inline]
    pub fn sd_and_normal(&self, i: usize, p: [f32; 3]) -> (f32, [f32; 3]) {
        debug_assert!(i < self.count);
        unsafe {
            let rx = p[0] - *self.cx.get_unchecked(i);
            let ry = p[1] - *self.cy.get_unchecked(i);
            let rz = p[2] - *self.cz.get_unchecked(i);
            let m00 = *self.q00.get_unchecked(i);
            let m01 = *self.q01.get_unchecked(i);
            let m02 = *self.q02.get_unchecked(i);
            let m10 = *self.q10.get_unchecked(i);
            let m11 = *self.q11.get_unchecked(i);
            let m12 = *self.q12.get_unchecked(i);
            let m20 = *self.q20.get_unchecked(i);
            let m21 = *self.q21.get_unchecked(i);
            let m22 = *self.q22.get_unchecked(i);
            let q0 = m00 * rx + m01 * ry + m02 * rz;
            let q1 = m10 * rx + m11 * ry + m12 * rz;
            let q2 = m20 * rx + m21 * ry + m22 * rz;
            let k0 = (q0 * q0 + q1 * q1 + q2 * q2).sqrt().max(1e-6);
            let gx = m00 * q0 + m10 * q1 + m20 * q2;
            let gy = m01 * q0 + m11 * q1 + m21 * q2;
            let gz = m02 * q0 + m12 * q1 + m22 * q2;
            let g_len = (gx * gx + gy * gy + gz * gz).sqrt().max(1e-6);
            let k1 = g_len / k0;
            let sd = (k0 - 1.0) / k1.max(1e-5);
            let inv_g = 1.0 / g_len;
            (sd, [gx * inv_g, gy * inv_g, gz * inv_g])
        }
    }
}

#[inline]
pub fn smin_hyperfocal_fast(a: f32, b: f32, k: f32, smin_scale: f32) -> (f32, f32) {
    let hk = (k * smin_scale).max(1e-4);
    let h = (0.5 + 0.5 * (b - a) / hk).clamp(0.0, 1.0);
    let d = b + (a - b) * h - hk * h * (1.0 - h);
    (d, h)
}

#[inline]
pub fn smin_hyperfocal(a: f32, b: f32, k: f32, ecc: f32, focus: f32) -> (f32, f32) {
    let foc = focus.abs().max(0.25);
    let smin_scale = 1.0 + 0.14 * ecc * hf_asinh_fast_f32(foc * 0.6) / hf_asinh_fast_f32(foc).max(1e-4);
    smin_hyperfocal_fast(a, b, k, smin_scale)
}

// ===========================================================================
// 3. Hyper-Focal T-Spline Track Ribbon with Precomputed Triangles & OBBs
// ===========================================================================

#[derive(Clone, Copy)]
pub struct PreTri {
    pub v0: [f32; 3],
    pub e1: [f32; 3],
    pub e2: [f32; 3],
    pub n_tri: [f32; 3],
}

#[derive(Clone)]
pub struct TrackSegPre {
    pub tris: [PreTri; 6],
    pub obb: [[f32; 3]; 8],
    pub center: [f32; 3],
    pub bound_r: f32,
    pub bound_r2: f32,
    pub u0: [f32; 3],
    pub u1: [f32; 3],
    pub ln0: [f32; 3],
    pub ln1: [f32; 3],
    pub rn0: [f32; 3],
    pub rn1: [f32; 3],
}

#[derive(Clone)]
pub struct TrackNode {
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fwd: [f32; 3],
    pub half_w: f32,
    pub bank: f32,
    pub slope_y: f32,
    pub crest_k: f32,
}

pub struct TrackSpline {
    pub nodes: Vec<TrackNode>,
    pub segs: Vec<TrackSegPre>,
    pub total_len: f32,
}

impl TrackSpline {
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            segs: Vec::new(),
            total_len: 0.0,
        }
    }

    pub fn build_zen_lagoon_circuit(ecc: f64, focus: f64) -> Self {
        // 64-point 3D Coastal Sanctuary Grand Prix Circuit (~1,900u, r <= 206u, zero self-intersections,
        // dramatic elevation 2.9..25.5u, skybridge crests, S-chicanes, banked amphitheater bowl).
        let grand_prix_ctrl: [[f64; 3]; 64] = [
            // Sector 1: South Sanctuary Promenade (gentle curve east toward Lighthouse overlook)
            [0.0, 3.2, 152.0],
            [22.0, 3.3, 154.0],
            [45.0, 3.6, 152.0],
            [68.0, 4.3, 146.0],
            [92.0, 5.4, 136.0],
            [115.0, 7.0, 124.0],
            [137.0, 9.2, 108.0],
            [156.0, 12.0, 90.0],
            [173.0, 15.2, 69.0],
            // Sector 2: Soaring East Skybridge Summit (rises to 25.5u crest, plunges to lagoon)
            [186.0, 19.2, 46.0],
            [195.0, 23.0, 20.0],
            [198.0, 25.5, -6.0],
            [194.0, 24.2, -32.0],
            [184.0, 20.4, -56.0],
            [170.0, 15.6, -78.0],
            [152.0, 11.2, -96.0],
            [131.0, 7.4, -108.0],
            [108.0, 4.8, -114.0],
            // Sector 3: Northeast Lagoon Causeway & Twin-Crest S-Chicanes
            [90.0, 3.6, -104.0],
            [82.0, 3.1, -82.0],
            [92.0, 4.5, -58.0],
            [112.0, 8.8, -42.0],
            [114.0, 14.2, -20.0],
            [96.0, 12.6, -4.0],
            [72.0, 8.2, -8.0],
            [54.0, 5.2, -24.0],
            [52.0, 4.6, -48.0],
            [56.0, 7.6, -72.0],
            [54.0, 11.4, -96.0],
            [40.0, 10.2, -118.0],
            [24.0, 12.8, -134.0],
            // Sector 4: Northern Amphitheater Banked Bowl (high-G banked sweep up to 21.8u)
            [6.0, 16.6, -142.0],
            [-10.0, 20.4, -166.0],
            [-32.0, 21.8, -184.0],
            [-58.0, 21.4, -192.0],
            [-86.0, 19.5, -189.0],
            [-114.0, 17.0, -176.0],
            [-140.0, 14.2, -156.0],
            [-162.0, 11.5, -130.0],
            [-178.0, 9.4, -100.0],
            [-189.0, 8.3, -68.0],
            [-194.0, 8.2, -36.0],
            // Sector 5: West Corkscrew & Central Emerald Sky-Arc
            [-190.0, 9.8, -4.0],
            [-176.0, 13.4, 22.0],
            [-154.0, 17.2, 36.0],
            [-128.0, 18.8, 34.0],
            [-104.0, 16.4, 18.0],
            [-88.0, 12.2, -6.0],
            [-84.0, 7.8, -32.0],
            [-74.0, 5.0, -54.0],
            [-52.0, 4.2, -58.0],
            [-34.0, 3.8, -40.0],
            [-28.0, 3.3, -12.0],
            [-34.0, 4.6, 20.0],
            [-58.0, 8.6, 48.0],
            [-92.0, 13.4, 58.0],
            [-126.0, 14.6, 68.0],
            // Sector 6: Sunset Headland Hairpin & Final Sprint
            [-154.0, 11.8, 88.0],
            [-164.0, 8.2, 116.0],
            [-150.0, 5.4, 142.0],
            [-122.0, 4.0, 158.0],
            [-90.0, 3.5, 164.0],
            [-56.0, 3.3, 158.0],
            [-26.0, 3.2, 153.0],
        ];

        let (pts, total_len_f64) = build_hf_arc_length_lut(&grand_prix_ctrl, TRACK_NODES, ecc, focus, true);
        let _ = eval_hf_chain3_cached(&grand_prix_ctrl, 0.0, &HfFocusCache::new(ecc, focus, 0.25), true);

        let mut nodes = Vec::with_capacity(TRACK_NODES);
        let mut prev_up = [0.0_f64, 1.0, 0.0];
        let mut fwds: Vec<[f64; 3]> = Vec::with_capacity(TRACK_NODES);
        let mut banks: Vec<f64> = Vec::with_capacity(TRACK_NODES);
        let mut seg_lens: Vec<f32> = Vec::with_capacity(TRACK_NODES);
        for i in 0..TRACK_NODES {
            let p_prev = pts[(i + TRACK_NODES - 1) % TRACK_NODES];
            let p_curr = pts[i];
            let p_next = pts[(i + 1) % TRACK_NODES];
            let dx = p_next[0] - p_prev[0];
            let dy = p_next[1] - p_prev[1];
            let dz = p_next[2] - p_prev[2];
            let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            fwds.push([dx / dl, dy / dl, dz / dl]);

            let seg_len = ((p_next[0] - p_curr[0]).powi(2)
                + (p_next[1] - p_curr[1]).powi(2)
                + (p_next[2] - p_curr[2]).powi(2))
            .sqrt() as f32;
            seg_lens.push(seg_len);

            let v0x = p_curr[0] - p_prev[0];
            let v0z = p_curr[2] - p_prev[2];
            let v1x = p_next[0] - p_curr[0];
            let v1z = p_next[2] - p_curr[2];
            let cross_y = v0x * v1z - v0z * v1x;
            banks.push(clamp_f64(cross_y * 0.085, -0.34, 0.34));
        }

        // Smooth bank and compute vertical crest curvature across adjacent segments
        for i in 0..TRACK_NODES {
            let i_p = (i + TRACK_NODES - 1) % TRACK_NODES;
            let i_n = (i + 1) % TRACK_NODES;
            let fwd64 = fwds[i];
            let bank_sm = 0.25 * banks[i_p] + 0.50 * banks[i] + 0.25 * banks[i_n];

            let up_tr = bishop_transport(prev_up, fwd64);
            prev_up = up_tr;
            let up_blend = [
                mix_f64(up_tr[0], 0.0, 0.55),
                mix_f64(up_tr[1], 1.0, 0.55),
                mix_f64(up_tr[2], 0.0, 0.55),
            ];
            let f = [fwd64[0] as f32, fwd64[1] as f32, fwd64[2] as f32];
            let mut r = norm3(cross3([up_blend[0] as f32, up_blend[1] as f32, up_blend[2] as f32], f));
            let mut u_v = norm3(cross3(f, r));
            let (sb, cb) = (bank_sm as f32).sin_cos();
            r = norm3(add3(mul3(r, cb), mul3(u_v, sb)));
            u_v = norm3(cross3(f, r));

            let s01 = (i as f32) / (TRACK_NODES as f32);
            let half_w = (4.35
                + 1.65 * (0.5 + 0.5 * (s01 * 2.0 * PI * 3.0).cos())
                - (bank_sm.abs() as f32) * 0.55)
                .clamp(4.15, 6.20);
            let crest_k = ((fwds[i_p][1] - fwds[i_n][1]) as f32) / (2.0 * seg_lens[i].max(1.0));

            nodes.push(TrackNode {
                pos: [pts[i][0] as f32, pts[i][1] as f32, pts[i][2] as f32],
                right: r,
                up: u_v,
                fwd: f,
                half_w,
                bank: bank_sm as f32,
                slope_y: f[1],
                crest_k,
            });
        }

        let total_len = (total_len_f64 as f32).max(1.0);

        let make_tri = |v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]| {
            let e1 = sub3(v1, v0);
            let e2 = sub3(v2, v0);
            PreTri {
                v0,
                e1,
                e2,
                n_tri: cross3(e2, e1),
            }
        };
        let mut segs = Vec::with_capacity(TRACK_NODES);
        for i in 0..TRACK_NODES {
            let a = &nodes[i];
            let b = &nodes[(i + 1) % TRACK_NODES];
            let a_l = sub3(a.pos, mul3(a.right, a.half_w));
            let a_r = add3(a.pos, mul3(a.right, a.half_w));
            let b_l = sub3(b.pos, mul3(b.right, b.half_w));
            let b_r = add3(b.pos, mul3(b.right, b.half_w));
            let a_ld = add3(sub3(a.pos, mul3(a.right, a.half_w + 0.58)), mul3(a.up, -0.82));
            let a_rd = add3(add3(a.pos, mul3(a.right, a.half_w + 0.58)), mul3(a.up, -0.82));
            let b_ld = add3(sub3(b.pos, mul3(b.right, b.half_w + 0.58)), mul3(b.up, -0.82));
            let b_rd = add3(add3(b.pos, mul3(b.right, b.half_w + 0.58)), mul3(b.up, -0.82));
            let obb_pts = [a_l, a_r, b_l, b_r, a_ld, a_rd, b_ld, b_rd];
            let mut center = [0.0_f32; 3];
            for p in &obb_pts {
                center[0] += p[0];
                center[1] += p[1];
                center[2] += p[2];
            }
            center[0] *= 0.125;
            center[1] *= 0.125;
            center[2] *= 0.125;
            let mut max_r2 = 0.0_f32;
            for p in &obb_pts {
                let d = sub3(*p, center);
                let d2 = dot3(d, d);
                if d2 > max_r2 {
                    max_r2 = d2;
                }
            }
            let bound_r2 = max_r2 + 0.12;
            let bound_r = bound_r2.sqrt();

            segs.push(TrackSegPre {
                tris: [
                    make_tri(a_l, a_r, b_r),
                    make_tri(a_l, b_r, b_l),
                    make_tri(a_l, b_l, b_ld),
                    make_tri(a_l, b_ld, a_ld),
                    make_tri(a_r, b_rd, b_r),
                    make_tri(a_r, a_rd, b_rd),
                ],
                obb: obb_pts,
                center,
                bound_r,
                bound_r2,
                u0: a.up,
                u1: b.up,
                ln0: norm3(add3(mul3(a.right, -0.82), mul3(a.up, 0.57))),
                ln1: norm3(add3(mul3(b.right, -0.82), mul3(b.up, 0.57))),
                rn0: norm3(add3(mul3(a.right, 0.82), mul3(a.up, 0.57))),
                rn1: norm3(add3(mul3(b.right, 0.82), mul3(b.up, 0.57))),
            });
        }

        Self {
            nodes,
            segs,
            total_len,
        }
    }

    pub fn sample(&self, s: f32) -> (TrackNode, f32) {
        let wrapped = s.rem_euclid(1.0);
        let scaled = wrapped * (TRACK_NODES as f32);
        let i0 = (scaled.floor() as usize) % TRACK_NODES;
        let i1 = (i0 + 1) % TRACK_NODES;
        let f = scaled - scaled.floor();
        let a = &self.nodes[i0];
        let b = &self.nodes[i1];
        let fwd = norm3(mix3(a.fwd, b.fwd, f));
        let up = norm3(mix3(a.up, b.up, f));
        let right = norm3(cross3(up, fwd));
        let up_o = norm3(cross3(fwd, right));
        (
            TrackNode {
                pos: mix3(a.pos, b.pos, f),
                right,
                up: up_o,
                fwd,
            half_w: a.half_w + (b.half_w - a.half_w) * f,
                bank: a.bank + (b.bank - a.bank) * f,
                slope_y: a.slope_y + (b.slope_y - a.slope_y) * f,
                crest_k: a.crest_k + (b.crest_k - a.crest_k) * f,
            },
            wrapped,
        )
    }
}

#[inline]
fn ray_pre_tri_hit(ro: [f32; 3], rd: [f32; 3], t: &PreTri, max_t: f32) -> Option<(f32, f32, f32)> {
    let pvec = cross3(rd, t.e2);
    let det = dot3(t.e1, pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(ro, t.v0);
    let u = dot3(tvec, pvec) * inv_det;
    if u < -1e-4 || u > 1.0001 {
        return None;
    }
    let qvec = cross3(tvec, t.e1);
    let v = dot3(rd, qvec) * inv_det;
    if v < -1e-4 || (u + v) > 1.0002 {
        return None;
    }
    let dist = dot3(t.e2, qvec) * inv_det;
    if dist > 0.04 && dist < max_t {
        Some((dist, u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
pub struct PreTriFrame {
    pub tvec: [f32; 3],
    pub qvec: [f32; 3],
    pub e2_dot_q: f32,
}

#[derive(Clone)]
pub struct TrackSegFrame {
    pub rel: [f32; 3],
    pub rel2: f32,
    pub tris: [PreTriFrame; 6],
}

#[inline]
fn ray_pre_tri_hit_frame(rd: [f32; 3], t: &PreTri, pf: &PreTriFrame, max_t: f32) -> Option<(f32, f32, f32)> {
    let det = dot3(rd, t.n_tri);
    let e2q = pf.e2_dot_q;
    if det > 1e-7 {
        if e2q <= 0.04 * det || e2q >= max_t * det {
            return None;
        }
        let pvec = cross3(rd, t.e2);
        let u_num = dot3(pf.tvec, pvec);
        if u_num < -1e-4 * det || u_num > 1.0001 * det {
            return None;
        }
        let v_num = dot3(rd, pf.qvec);
        if v_num < -1e-4 * det || (u_num + v_num) > 1.0002 * det {
            return None;
        }
        let inv_det = 1.0 / det;
        Some((e2q * inv_det, (u_num * inv_det).clamp(0.0, 1.0), (v_num * inv_det).clamp(0.0, 1.0)))
    } else if det < -1e-7 {
        if e2q >= 0.04 * det || e2q <= max_t * det {
            return None;
        }
        let pvec = cross3(rd, t.e2);
        let u_num = dot3(pf.tvec, pvec);
        if u_num > -1e-4 * det || u_num < 1.0001 * det {
            return None;
        }
        let v_num = dot3(rd, pf.qvec);
        if v_num > -1e-4 * det || (u_num + v_num) < 1.0002 * det {
            return None;
        }
        let inv_det = 1.0 / det;
        Some((e2q * inv_det, (u_num * inv_det).clamp(0.0, 1.0), (v_num * inv_det).clamp(0.0, 1.0)))
    } else {
        None
    }
}

#[inline]
pub fn intersect_track_segment_frame(
    segs: &[TrackSegPre],
    seg_pre: &[TrackSegFrame],
    seg_idx: usize,
    rd: [f32; 3],
    max_t: f32,
) -> Option<(f32, [f32; 3], f32, f32, bool)> {
    let idx = seg_idx % segs.len();
    let s = &segs[idx];
    let p = &seg_pre[idx];
    let tc_proj = dot3(p.rel, rd);
    if tc_proj - s.bound_r > max_t || tc_proj + s.bound_r < NEAR_CLIP * 0.2 {
        return None;
    }
    if p.rel2 - tc_proj * tc_proj > s.bound_r2 {
        return None;
    }
    let mut best_t = max_t;
    let mut best_tri = u8::MAX;
    let mut best_u = 0.0_f32;
    let mut best_v = 0.0_f32;

    if let Some((t, u, v)) = ray_pre_tri_hit_frame(rd, &s.tris[0], &p.tris[0], best_t) {
        best_t = t;
        best_tri = 0;
        best_u = u;
        best_v = v;
    } else if let Some((t, u, v)) = ray_pre_tri_hit_frame(rd, &s.tris[1], &p.tris[1], best_t) {
        best_t = t;
        best_tri = 1;
        best_u = u;
        best_v = v;
    }
    if best_tri <= 1 && rd[1] < -0.04 {
        let across = if best_tri == 0 {
            (best_u + best_v).clamp(0.0, 1.0)
        } else {
            best_u
        };
        if !(0.06..0.94).contains(&across) {
            let (c_lo, c_hi) = if across < 0.5 { (2usize, 4usize) } else { (4usize, 6usize) };
            for ti in c_lo..c_hi {
                if let Some((t, u, v)) = ray_pre_tri_hit_frame(rd, &s.tris[ti], &p.tris[ti], best_t) {
                    best_t = t;
                    best_tri = ti as u8;
                    best_u = u;
                    best_v = v;
                }
            }
        }
    } else {
        for ti in 2..6usize {
            if let Some((t, u, v)) = ray_pre_tri_hit_frame(rd, &s.tris[ti], &p.tris[ti], best_t) {
                best_t = t;
                best_tri = ti as u8;
                best_u = u;
                best_v = v;
            }
        }
    }
    match best_tri {
        0 => Some((
            best_t,
            norm3(mix3(s.u0, s.u1, best_v)),
            (best_u + best_v).clamp(0.0, 1.0),
            best_v,
            false,
        )),
        1 => {
            let along = (best_u + best_v).clamp(0.0, 1.0);
            Some((best_t, norm3(mix3(s.u0, s.u1, along)), best_u, along, false))
        }
        2 => {
            let along = (best_u + best_v).clamp(0.0, 1.0);
            Some((best_t, norm3(mix3(s.ln0, s.ln1, along)), 0.0, along, true))
        }
        3 => Some((best_t, norm3(mix3(s.ln0, s.ln1, best_u)), 0.0, best_u, true)),
        4 => {
            let along = (best_u + best_v).clamp(0.0, 1.0);
            Some((best_t, norm3(mix3(s.rn0, s.rn1, along)), 1.0, along, true))
        }
        5 => Some((best_t, norm3(mix3(s.rn0, s.rn1, best_v)), 1.0, best_v, true)),
        _ => None,
    }
}

#[inline]
pub fn intersect_track_segment_pre(
    segs: &[TrackSegPre],
    seg_idx: usize,
    ro: [f32; 3],
    rd: [f32; 3],
    max_t: f32,
) -> Option<(f32, [f32; 3], f32, f32, bool)> {
    let s = &segs[seg_idx % segs.len()];
    let rel = [s.center[0] - ro[0], s.center[1] - ro[1], s.center[2] - ro[2]];
    let tc_proj = dot3(rel, rd);
    if tc_proj - s.bound_r > max_t || tc_proj + s.bound_r < 0.02 {
        return None;
    }
    if dot3(rel, rel) - tc_proj * tc_proj > s.bound_r2 {
        return None;
    }
    let mut best_t = max_t;
    let mut best_tri = u8::MAX;
    let mut best_u = 0.0_f32;
    let mut best_v = 0.0_f32;

    if let Some((t, u, v)) = ray_pre_tri_hit(ro, rd, &s.tris[0], best_t) {
        best_t = t;
        best_tri = 0;
        best_u = u;
        best_v = v;
    }
    if let Some((t, u, v)) = ray_pre_tri_hit(ro, rd, &s.tris[1], best_t) {
        best_t = t;
        best_tri = 1;
        best_u = u;
        best_v = v;
    }
    let skip_curbs = best_tri <= 1 && rd[1] < -0.04 && {
        let across = if best_tri == 0 {
            (best_u + best_v).clamp(0.0, 1.0)
        } else {
            best_u
        };
        (0.06..0.94).contains(&across)
    };
    if !skip_curbs {
        if let Some((t, u, v)) = ray_pre_tri_hit(ro, rd, &s.tris[2], best_t) {
            best_t = t;
            best_tri = 2;
            best_u = u;
            best_v = v;
        }
        if let Some((t, u, v)) = ray_pre_tri_hit(ro, rd, &s.tris[3], best_t) {
            best_t = t;
            best_tri = 3;
            best_u = u;
            best_v = v;
        }
        if let Some((t, u, v)) = ray_pre_tri_hit(ro, rd, &s.tris[4], best_t) {
            best_t = t;
            best_tri = 4;
            best_u = u;
            best_v = v;
        }
        if let Some((t, u, v)) = ray_pre_tri_hit(ro, rd, &s.tris[5], best_t) {
            best_t = t;
            best_tri = 5;
            best_u = u;
            best_v = v;
        }
    }

    match best_tri {
        0 => Some((
            best_t,
            norm3(mix3(s.u0, s.u1, best_v)),
            (best_u + best_v).clamp(0.0, 1.0),
            best_v,
            false,
        )),
        1 => {
            let along = (best_u + best_v).clamp(0.0, 1.0);
            Some((best_t, norm3(mix3(s.u0, s.u1, along)), best_u, along, false))
        }
        2 => {
            let along = (best_u + best_v).clamp(0.0, 1.0);
            Some((best_t, norm3(mix3(s.ln0, s.ln1, along)), 0.0, along, true))
        }
        3 => Some((best_t, norm3(mix3(s.ln0, s.ln1, best_u)), 0.0, best_u, true)),
        4 => {
            let along = (best_u + best_v).clamp(0.0, 1.0);
            Some((best_t, norm3(mix3(s.rn0, s.rn1, along)), 1.0, along, true))
        }
        5 => Some((best_t, norm3(mix3(s.rn0, s.rn1, best_v)), 1.0, best_v, true)),
        _ => None,
    }
}

// ===========================================================================
// 4. Tight Oriented-Ellipsoid & Track OBB Camera Projection + Parallel TileGrid
// ===========================================================================

impl CameraFrame {
    /// Naive sphere projection (retained as baseline metric in `Y:ecstatica` audit).
    pub fn project_sphere_tiles(
        &self,
        c: [f32; 3],
        r: f32,
        tiles_x: usize,
        tiles_y: usize,
    ) -> Option<(usize, usize, usize, usize, f32)> {
        self.project_ellipsoid_tiles(c, [r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, r], 0.0, tiles_x, tiles_y)
    }

    /// Tight oriented-ellipsoid projection computing exact tile + pixel bounds.
    pub fn project_ellipsoid_screen(
        &self,
        c: [f32; 3],
        bx: [f32; 3],
        by: [f32; 3],
        bz: [f32; 3],
        pad: f32,
        tiles_x: usize,
        tiles_y: usize,
    ) -> Option<(usize, usize, usize, usize, usize, usize, usize, usize, f32)> {
        let d = sub3(c, self.eye);
        let cz = dot3(d, self.fwd);
        let ex = (dot3(bx, self.right).powi(2) + dot3(by, self.right).powi(2) + dot3(bz, self.right).powi(2)).sqrt() + pad;
        let ey = (dot3(bx, self.up).powi(2) + dot3(by, self.up).powi(2) + dot3(bz, self.up).powi(2)).sqrt() + pad;
        let ez = (dot3(bx, self.fwd).powi(2) + dot3(by, self.fwd).powi(2) + dot3(bz, self.fwd).powi(2)).sqrt() + pad;

        if cz + ez < NEAR_CLIP || cz - ez > FAR_VIEW_DIST {
            return None;
        }
        let cx = dot3(d, self.right);
        let cy = dot3(d, self.up);
        let inv_x_tan = 1.0 / (self.aspect * self.tan_half_fov);
        let inv_y_tan = 1.0 / self.tan_half_fov;

        let z_near = (cz - ez).max(NEAR_CLIP);
        let z_far = (cz + ez).min(FAR_VIEW_DIST);

        let corners_x = [cx - ex, cx + ex];
        let corners_y = [cy - ey, cy + ey];
        let corners_z = [z_near, z_far];
        let mut min_nx = 1e9_f32;
        let mut max_nx = -1e9_f32;
        let mut min_ny = 1e9_f32;
        let mut max_ny = -1e9_f32;
        for &zx in &corners_z {
            let iz = 1.0 / zx;
            for &xx in &corners_x {
                let nx = xx * iz * inv_x_tan;
                if nx < min_nx { min_nx = nx; }
                if nx > max_nx { max_nx = nx; }
            }
            for &yy in &corners_y {
                let ny = yy * iz * inv_y_tan;
                if ny < min_ny { min_ny = ny; }
                if ny > max_ny { max_ny = ny; }
            }
        }
        if max_nx < -1.0 || min_nx > 1.0 || max_ny < -1.0 || min_ny > 1.0 {
            return None;
        }
        let px0 = ((min_nx.max(-1.0) * 0.5 + 0.5) * (self.w as f32)).floor().clamp(0.0, (self.w - 1) as f32) as usize;
        let px1 = ((max_nx.min(1.0) * 0.5 + 0.5) * (self.w as f32)).ceil().clamp(0.0, (self.w - 1) as f32) as usize;
        let py0 = ((0.5 - 0.5 * max_ny.min(1.0)) * (self.h as f32)).floor().clamp(0.0, (self.h - 1) as f32) as usize;
        let py1 = ((0.5 - 0.5 * min_ny.max(-1.0)) * (self.h as f32)).ceil().clamp(0.0, (self.h - 1) as f32) as usize;

        let euclid_min = (dot3(d, d).sqrt() - ex.max(ey).max(ez)).max(0.0);
        Some((
            (px0 / TILE_SIZE).min(tiles_x - 1),
            (px1 / TILE_SIZE).min(tiles_x - 1),
            (py0 / TILE_SIZE).min(tiles_y - 1),
            (py1 / TILE_SIZE).min(tiles_y - 1),
            px0,
            px1,
            py0,
            py1,
            euclid_min,
        ))
    }

    /// Tight oriented-ellipsoid projection computing exact projected semi-axes along camera axes.
    pub fn project_ellipsoid_tiles(
        &self,
        c: [f32; 3],
        bx: [f32; 3],
        by: [f32; 3],
        bz: [f32; 3],
        pad: f32,
        tiles_x: usize,
        tiles_y: usize,
    ) -> Option<(usize, usize, usize, usize, f32)> {
        self.project_ellipsoid_screen(c, bx, by, bz, pad, tiles_x, tiles_y)
            .map(|(tx0, tx1, ty0, ty1, _, _, _, _, d)| (tx0, tx1, ty0, ty1, d))
    }

    /// Tight 8-corner segment OBB projection returning tile + pixel bounds (`NEAR_CLIP..FAR_VIEW_DIST`).
    pub fn project_obb_screen(
        &self,
        corners: &[[f32; 3]; 8],
        tiles_x: usize,
        tiles_y: usize,
    ) -> Option<(usize, usize, usize, usize, usize, usize, usize, usize, f32)> {
        let inv_x_tan = 1.0 / (self.aspect * self.tan_half_fov);
        let inv_y_tan = 1.0 / self.tan_half_fov;
        let mut any_front = false;
        let mut any_in_far = false;
        let mut all_front = true;
        let mut min_nx = 1e9_f32;
        let mut max_nx = -1e9_f32;
        let mut min_ny = 1e9_f32;
        let mut max_ny = -1e9_f32;
        let mut min_d = 1e9_f32;

        for &pt in corners {
            let d = sub3(pt, self.eye);
            let cz = dot3(d, self.fwd);
            let dist = dot3(d, d).sqrt();
            if dist < min_d {
                min_d = dist;
            }
            if cz > NEAR_CLIP {
                any_front = true;
            } else {
                all_front = false;
            }
            if cz <= FAR_VIEW_DIST {
                any_in_far = true;
            }
            let z_use = cz.max(NEAR_CLIP);
            let nx = (dot3(d, self.right) / z_use) * inv_x_tan;
            let ny = (dot3(d, self.up) / z_use) * inv_y_tan;
            if nx < min_nx { min_nx = nx; }
            if nx > max_nx { max_nx = nx; }
            if ny < min_ny { min_ny = ny; }
            if ny > max_ny { max_ny = ny; }
        }
        if !any_front || !any_in_far {
            return None;
        }
        if !all_front {
            // Segment crosses near plane; keep conservative padded bounds
            min_nx = -1.0;
            max_nx = 1.0;
        }
        if max_nx < -1.0 || min_nx > 1.0 || max_ny < -1.0 || min_ny > 1.0 {
            return None;
        }
        let px0 = (((min_nx.max(-1.0) * 0.5 + 0.5) * (self.w as f32)) - 2.0).floor().clamp(0.0, (self.w - 1) as f32) as usize;
        let px1 = (((max_nx.min(1.0) * 0.5 + 0.5) * (self.w as f32)) + 2.0).ceil().clamp(0.0, (self.w - 1) as f32) as usize;
        let py0 = (((0.5 - 0.5 * max_ny.min(1.0)) * (self.h as f32)) - 2.0).floor().clamp(0.0, (self.h - 1) as f32) as usize;
        let py1 = (((0.5 - 0.5 * min_ny.max(-1.0)) * (self.h as f32)) + 2.0).ceil().clamp(0.0, (self.h - 1) as f32) as usize;

        Some((
            (px0 / TILE_SIZE).min(tiles_x - 1),
            (px1 / TILE_SIZE).min(tiles_x - 1),
            (py0 / TILE_SIZE).min(tiles_y - 1),
            (py1 / TILE_SIZE).min(tiles_y - 1),
            px0,
            px1,
            py0,
            py1,
            min_d,
        ))
    }

    /// Tight 8-corner segment OBB projection for track segments (`NEAR_CLIP..FAR_VIEW_DIST`).
    pub fn project_obb_tiles(
        &self,
        corners: &[[f32; 3]; 8],
        tiles_x: usize,
        tiles_y: usize,
    ) -> Option<(usize, usize, usize, usize, f32)> {
        self.project_obb_screen(corners, tiles_x, tiles_y)
            .map(|(tx0, tx1, ty0, ty1, _, _, _, _, d)| (tx0, tx1, ty0, ty1, d))
    }
}

#[derive(Clone, Copy)]
struct PrimScreenBox {
    idx: u16,
    tx0: u16,
    tx1: u16,
    ty0: u16,
    ty1: u16,
    px0: u16,
    px1: u16,
    py0: u16,
    py1: u16,
    depth: f32,
}

#[derive(Clone, Copy, Default)]
pub struct TileStats {
    pub avg_ellips_tile: f32,
    pub avg_track_tile: f32,
    pub tight_tile_evals: usize,
    pub sphere_tile_evals: usize,
    pub cull_save_pct: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ExhaustPlume {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub length: f32,
    pub radius: f32,
    pub intensity: f32,
    pub mach: f32,
    pub core_col: [f32; 3],
    pub outer_col: [f32; 3],
    pub swirl_vel: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct VolParticulate {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub radius: f32,
    pub alpha: f32,
    pub temp: f32,
    pub sub_grain: f32,
    pub col: [f32; 3],
    pub lineiness: f32,
}

#[derive(Clone, Copy, Default)]
pub struct PlumeFramePre {
    pub dir: [f32; 3],
    pub oc: [f32; 3],
    pub oc_d: f32,
    pub oc_perp: [f32; 3],
    pub c_cyl: f32,
    pub r_bound: f32,
}

#[derive(Clone, Copy, Default)]
pub struct MoteFramePre {
    pub oc: [f32; 3],
    pub c: f32,
    pub r_eff: f32,
    pub axis: [f32; 3],
    pub half_len: f32,
    pub r_cyl: f32,
}

#[derive(Clone, Copy, Default)]
pub struct TileJob {
    pub ids: [u16; 4],
    pub len: u8,
    pub sub_quad: u8,
}

pub struct TileGrid {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub ellip_counts: Vec<u16>,
    pub ellip_submask: Vec<u16>,
    pub ellip_ids: Vec<u16>,
    pub track_counts: Vec<u16>,
    pub track_submask: Vec<u16>,
    pub track_ids: Vec<u16>,
    pub shadow_counts: Vec<u16>,
    pub shadow_ids: Vec<u16>,
    pub plumes: Vec<ExhaustPlume>,
    pub motes: Vec<VolParticulate>,
    pub plume_pre: Vec<PlumeFramePre>,
    pub mote_pre: Vec<MoteFramePre>,
    pub plume_mask: Vec<u16>,
    pub mote_mask: Vec<u128>,
    pub vol_submask: Vec<u16>,
    pub lanterns: Vec<LanternLight>,
    pub lantern_cells: Vec<u32>,
    pub lantern_overflow: bool,
    pub stats: TileStats,
    pub swar_bt_culled: usize,
    pub swar_bt_inside: usize,
    pub tile_jobs: Vec<TileJob>,
    heavy_buckets: Vec<Vec<u16>>,
    pub ellip_cam_rel: Vec<[f32; 3]>,
    pub ellip_cam_rel2: Vec<f32>,
    pub ellip_cam_tmin: Vec<f32>,
    pub ellip_cam_o: Vec<[f32; 3]>,
    pub ellip_cam_c: Vec<f32>,
    pub ellip_sun_d: Vec<[f32; 3]>,
    pub ellip_sun_inv_a: Vec<f32>,
    pub track_cam_pre: Vec<TrackSegFrame>,
    pub track_cam_tmin: Vec<f32>,
    ellip_boxes: Vec<PrimScreenBox>,
    track_boxes: Vec<PrimScreenBox>,
}

#[inline(always)]
fn tile_row_nibble(py0: u16, py1: u16, tile_y_px: usize) -> u16 {
    let ly0 = (py0 as usize).saturating_sub(tile_y_px) >> 2;
    let ly1 = ((py1 as usize).saturating_sub(tile_y_px) >> 2).min(3);
    let mut rn = 0u16;
    for ly in ly0..=ly1 {
        rn |= 0x000F_u16 << (ly * 4);
    }
    rn
}

#[inline(always)]
fn tile_col_mask(px0: u16, px1: u16, tile_x_px: usize) -> u16 {
    let lx0 = (px0 as usize).saturating_sub(tile_x_px) >> 2;
    let lx1 = ((px1 as usize).saturating_sub(tile_x_px) >> 2).min(3);
    let mut cm = 0u16;
    for lx in lx0..=lx1 {
        cm |= 0x1111_u16 << lx;
    }
    cm
}

#[inline(always)]
pub(crate) fn snake8_tile_key(tx: usize, ty: usize, tier: u8) -> u32 {
    let coarse = poly4_snake_enc(((tx >> 4) & 3) as u8, ((ty >> 4) & 3) as u8) as u32;
    let fine_pair = (((tx & 15) as u64) << 4) | ((ty & 15) as u64);
    let fine = (poly8_snake_enc8(fine_pair) & 0xFF) as u32;
    ((tier as u32) << 16) | (coarse << 8) | fine
}

impl TileGrid {
    pub fn new(w: usize, h: usize) -> Self {
        let tx = (w + TILE_SIZE - 1) / TILE_SIZE;
        let ty = (h + TILE_SIZE - 1) / TILE_SIZE;
        let nt = tx * ty;
        Self {
            tiles_x: tx,
            tiles_y: ty,
            ellip_counts: vec![0; nt],
            ellip_submask: vec![0; nt],
            ellip_ids: vec![0; nt * MAX_TILE_ELLIPS],
            track_counts: vec![0; nt],
            track_submask: vec![0; nt],
            track_ids: vec![0; nt * MAX_TILE_TRACK],
            shadow_counts: vec![0; SHADOW_GRID_N * SHADOW_GRID_N],
            shadow_ids: vec![0; SHADOW_GRID_N * SHADOW_GRID_N * SHADOW_CELL_MAX],
            plumes: Vec::with_capacity(MAX_EXHAUST_PLUMES),
            motes: Vec::with_capacity(MAX_VOL_PARTICULATES),
            plume_pre: Vec::with_capacity(MAX_EXHAUST_PLUMES),
            mote_pre: Vec::with_capacity(MAX_VOL_PARTICULATES),
            plume_mask: vec![0; nt],
            mote_mask: vec![0; nt],
            vol_submask: vec![0; nt],
            lanterns: Vec::with_capacity(32),
            lantern_cells: vec![0; SHADOW_GRID_N * SHADOW_GRID_N],
            lantern_overflow: false,
            stats: TileStats::default(),
            swar_bt_culled: 0,
            swar_bt_inside: 0,
            tile_jobs: Vec::with_capacity(nt),
            heavy_buckets: (0..8).map(|_| Vec::with_capacity(nt / 4 + 32)).collect(),
            ellip_cam_rel: Vec::with_capacity(MAX_ELLIPSOIDS),
            ellip_cam_rel2: Vec::with_capacity(MAX_ELLIPSOIDS),
            ellip_cam_tmin: Vec::with_capacity(MAX_ELLIPSOIDS),
            ellip_cam_o: Vec::with_capacity(MAX_ELLIPSOIDS),
            ellip_cam_c: Vec::with_capacity(MAX_ELLIPSOIDS),
            ellip_sun_d: Vec::with_capacity(MAX_ELLIPSOIDS),
            ellip_sun_inv_a: Vec::with_capacity(MAX_ELLIPSOIDS),
            track_cam_pre: Vec::with_capacity(TRACK_NODES),
            track_cam_tmin: Vec::with_capacity(TRACK_NODES),
            ellip_boxes: Vec::with_capacity(MAX_ELLIPSOIDS),
            track_boxes: Vec::with_capacity(TRACK_NODES),
        }
    }

    pub fn resize(&mut self, w: usize, h: usize) {
        self.resize_tile_grid(w, h);
    }

    fn resize_tile_grid(&mut self, w: usize, h: usize) {
        let tx = (w + TILE_SIZE - 1) / TILE_SIZE;
        let ty = (h + TILE_SIZE - 1) / TILE_SIZE;
        if tx != self.tiles_x || ty != self.tiles_y {
            self.tiles_x = tx;
            self.tiles_y = ty;
            let nt = tx * ty;
            self.ellip_counts.resize(nt, 0);
            self.ellip_submask.resize(nt, 0);
            self.ellip_ids.resize(nt * MAX_TILE_ELLIPS, 0);
            self.track_counts.resize(nt, 0);
            self.track_submask.resize(nt, 0);
            self.track_ids.resize(nt * MAX_TILE_TRACK, 0);
            self.plume_mask.resize(nt, 0);
            self.mote_mask.resize(nt, 0);
            self.vol_submask.resize(nt, 0);
        }
    }

    pub fn set_volumes(&mut self, plumes: &[ExhaustPlume], motes: &[VolParticulate]) {
        self.plumes.clear();
        self.plumes
            .extend(plumes.iter().copied().take(MAX_EXHAUST_PLUMES));
        self.motes.clear();
        self.motes
            .extend(motes.iter().copied().take(MAX_VOL_PARTICULATES));
    }

    pub fn set_lanterns(&mut self, lanterns: &[LanternLight]) {
        self.lanterns.clear();
        self.lanterns.extend_from_slice(lanterns);
        self.lantern_cells.fill(0);
        self.lantern_overflow = lanterns.len() > 32;
        let inv_cell = (SHADOW_GRID_N as f32) / (2.0 * SHADOW_WORLD_HALF);
        let max_g = (SHADOW_GRID_N - 1) as isize;
        for (li, lt) in lanterns.iter().take(32).enumerate() {
            let r_pad = lt.radius * 1.45;
            let gx0 = (((lt.pos[0] - r_pad + SHADOW_WORLD_HALF) * inv_cell).floor() as isize).clamp(0, max_g) as usize;
            let gx1 = (((lt.pos[0] + r_pad + SHADOW_WORLD_HALF) * inv_cell).floor() as isize).clamp(0, max_g) as usize;
            let gz0 = (((lt.pos[2] - r_pad + SHADOW_WORLD_HALF) * inv_cell).floor() as isize).clamp(0, max_g) as usize;
            let gz1 = (((lt.pos[2] + r_pad + SHADOW_WORLD_HALF) * inv_cell).floor() as isize).clamp(0, max_g) as usize;
            let bit = 1u32 << li;
            for gz in gz0..=gz1 {
                let row = gz * SHADOW_GRID_N;
                for gx in gx0..=gx1 {
                    self.lantern_cells[row + gx] |= bit;
                }
            }
        }
    }

    pub fn bin_scene(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        soa: &EllipsoidSoA,
        track: &TrackSpline,
        sun_dir: [f32; 3],
    ) {
        self.resize(cam.w, cam.h);
        self.ellip_boxes.clear();
        self.ellip_cam_rel.clear();
        self.ellip_cam_rel2.clear();
        self.ellip_cam_tmin.clear();
        self.ellip_cam_o.clear();
        self.ellip_cam_c.clear();
        self.ellip_sun_d.clear();
        self.ellip_sun_inv_a.clear();
        if soa.count == 0 && track.segs.is_empty() {
            self.swar_bt_culled = 0;
            self.swar_bt_inside = 0;
            self.track_cam_pre.clear();
            self.track_cam_tmin.clear();
            self.track_boxes.clear();
            self.ellip_counts.fill(0);
            self.track_counts.fill(0);
            self.ellip_submask.fill(0);
            self.track_submask.fill(0);
            self.shadow_counts.fill(0);
            self.plume_mask.fill(0);
            self.mote_mask.fill(0);
            self.vol_submask.fill(0);
            self.build_priority_tile_jobs(cam, self.tiles_x, self.tiles_x * self.tiles_y);
            return;
        }
        let mut tight_area = 0usize;
        let mut sphere_area = 0usize;
        // v12.0 64-way SWAR Balanced-Ternary Frustum Culling (`BalTrit64`: {-1=out, 0=straddle, +1=in})
        let planes = cam.frustum_planes();
        let mut cull_neg = [0u64; (MAX_ELLIPSOIDS + 63) / 64];
        let mut cull_pos = [0u64; (MAX_ELLIPSOIDS + 63) / 64];
        let mut pad_radii = [0.0f32; MAX_ELLIPSOIDS];
        let mut r_eff_buf = [0.0f32; MAX_ELLIPSOIDS];
        let e_count = soa.count.min(MAX_ELLIPSOIDS);
        for i in 0..e_count {
            let cz_est = (soa.cx[i] - cam.eye[0]) * cam.fwd[0]
                + (soa.cy[i] - cam.eye[1]) * cam.fwd[1]
                + (soa.cz[i] - cam.eye[2]) * cam.fwd[2];
            let hf_pad = hf_frustum_clip_margin(soa.bound_r[i], cz_est.max(NEAR_CLIP), 1.22, 1.55);
            let pad = if soa.blend_group[i] != 0 {
                (soa.blend_k[i] * 1.75).max(hf_pad)
            } else {
                hf_pad
            };
            pad_radii[i] = pad;
            r_eff_buf[i] = soa.bound_r[i] + pad + 0.08;
        }
        let mut swar_culled = 0usize;
        let mut swar_inside = 0usize;
        for (chunk_idx, base) in (0..e_count).step_by(64).enumerate() {
            let end = (base + 64).min(e_count);
            let bt = frustum_cull_spheres_64(
                &planes,
                &soa.cx[base..end],
                &soa.cy[base..end],
                &soa.cz[base..end],
                &r_eff_buf[base..end],
            );
            cull_neg[chunk_idx] = bt.neg;
            cull_pos[chunk_idx] = bt.pos;
            swar_culled += bt.neg.count_ones() as usize;
            swar_inside += bt.pos.count_ones() as usize;
        }
        self.swar_bt_culled = swar_culled;
        self.swar_bt_inside = swar_inside;

        for i in 0..soa.count {
            let c = [soa.cx[i], soa.cy[i], soa.cz[i]];
            let rel = [c[0] - cam.eye[0], c[1] - cam.eye[1], c[2] - cam.eye[2]];
            let rel2 = dot3(rel, rel);
            let sd_v = soa.transform_dir(i, sun_dir);
            let inv_a = 1.0 / dot3(sd_v, sd_v).max(1e-8);
            self.ellip_cam_rel.push(rel);
            self.ellip_cam_rel2.push(rel2);
            self.ellip_sun_d.push(sd_v);
            self.ellip_sun_inv_a.push(inv_a);

            let is_culled = i < e_count && ((cull_neg[i >> 6] >> (i & 63)) & 1) != 0;
            let pad = if i < e_count {
                pad_radii[i]
            } else {
                let cz_d = dot3(rel, cam.fwd).max(NEAR_CLIP);
                let hf_pad = hf_frustum_clip_margin(soa.bound_r[i], cz_d, 1.22, 1.55);
                if soa.blend_group[i] != 0 { (soa.blend_k[i] * 1.75).max(hf_pad) } else { hf_pad }
            };
            let tmin = (rel2.sqrt() - soa.bound_r[i] - pad).max(0.0);
            self.ellip_cam_tmin.push(tmin);

            if is_culled {
                self.ellip_cam_o.push([0.0; 3]);
                self.ellip_cam_c.push(0.0);
                continue;
            }
            let o = soa.transform_dir(i, [-rel[0], -rel[1], -rel[2]]);
            let cam_c = dot3(o, o) - 1.0;
            self.ellip_cam_o.push(o);
            self.ellip_cam_c.push(cam_c);

            if let Some((sx0, sx1, sy0, sy1, _)) =
                cam.project_sphere_tiles(c, soa.bound_r[i] + pad, self.tiles_x, self.tiles_y)
            {
                sphere_area += (sx1 - sx0 + 1) * (sy1 - sy0 + 1);
            }
            if let Some((tx0, tx1, ty0, ty1, px0, px1, py0, py1, _dz)) = cam.project_ellipsoid_screen(
                c,
                soa.bx[i],
                soa.by[i],
                soa.bz[i],
                pad,
                self.tiles_x,
                self.tiles_y,
            ) {
                tight_area += (tx1 - tx0 + 1) * (ty1 - ty0 + 1);
                self.ellip_boxes.push(PrimScreenBox {
                    idx: i as u16,
                    tx0: tx0 as u16,
                    tx1: tx1 as u16,
                    ty0: ty0 as u16,
                    ty1: ty1 as u16,
                    px0: px0 as u16,
                    px1: px1 as u16,
                    py0: py0 as u16,
                    py1: py1 as u16,
                    depth: tmin,
                });
            }
        }
        self.ellip_boxes
            .sort_unstable_by_key(|a| a.depth.to_bits());

        self.track_boxes.clear();
        self.track_cam_pre.clear();
        self.track_cam_tmin.clear();
        for (i, seg) in track.segs.iter().enumerate() {
            let rel = [
                seg.center[0] - cam.eye[0],
                seg.center[1] - cam.eye[1],
                seg.center[2] - cam.eye[2],
            ];
            let rel2 = dot3(rel, rel);
            let tmin = (rel2.sqrt() - seg.bound_r).max(0.0);
            self.track_cam_tmin.push(tmin);
            let mk_tri = |t: &PreTri| {
                let tvec = sub3(cam.eye, t.v0);
                let qvec = cross3(tvec, t.e1);
                let e2_dot_q = dot3(t.e2, qvec);
                PreTriFrame { tvec, qvec, e2_dot_q }
            };
            self.track_cam_pre.push(TrackSegFrame {
                rel,
                rel2,
                tris: [
                    mk_tri(&seg.tris[0]),
                    mk_tri(&seg.tris[1]),
                    mk_tri(&seg.tris[2]),
                    mk_tri(&seg.tris[3]),
                    mk_tri(&seg.tris[4]),
                    mk_tri(&seg.tris[5]),
                ],
            });
            if let Some((tx0, tx1, ty0, ty1, px0, px1, py0, py1, _dz)) =
                cam.project_obb_screen(&seg.obb, self.tiles_x, self.tiles_y)
            {
                self.track_boxes.push(PrimScreenBox {
                    idx: i as u16,
                    tx0: tx0 as u16,
                    tx1: tx1 as u16,
                    ty0: ty0 as u16,
                    ty1: ty1 as u16,
                    px0: px0 as u16,
                    px1: px1 as u16,
                    py0: py0 as u16,
                    py1: py1 as u16,
                    depth: tmin,
                });
            }
        }
        self.track_boxes
            .sort_unstable_by_key(|a| a.depth.to_bits());

        let tx_n = self.tiles_x;
        let ec_ptr = SendSlicePtr::new(&mut self.ellip_counts);
        let em_ptr = SendSlicePtr::new(&mut self.ellip_submask);
        let ei_ptr = SendSlicePtr::new(&mut self.ellip_ids);
        let tc_ptr = SendSlicePtr::new(&mut self.track_counts);
        let tm_ptr = SendSlicePtr::new(&mut self.track_submask);
        let ti_ptr = SendSlicePtr::new(&mut self.track_ids);
        let pm_ptr = SendSlicePtr::new(&mut self.plume_mask);
        let mm_ptr = SendSlicePtr::new(&mut self.mote_mask);
        let vm_ptr = SendSlicePtr::new(&mut self.vol_submask);
        let eboxes = &self.ellip_boxes;
        let tboxes = &self.track_boxes;

        pool.par_for(self.tiles_y, 2, |ty_start, ty_end| {
            for ty in ty_start..ty_end {
                let row_off = ty * tx_n;
                for tx in 0..tx_n {
                    let t_idx = row_off + tx;
                    unsafe {
                        ec_ptr.write(t_idx, 0);
                        em_ptr.write(t_idx, 0);
                        tc_ptr.write(t_idx, 0);
                        tm_ptr.write(t_idx, 0);
                        pm_ptr.write(t_idx, 0);
                        mm_ptr.write(t_idx, 0);
                        vm_ptr.write(t_idx, 0);
                    }
                }
                let ty_u = ty as u16;
                let tile_y_px = ty * TILE_SIZE;
                for b in eboxes {
                    if ty_u < b.ty0 || ty_u > b.ty1 {
                        continue;
                    }
                    let row_nibble = tile_row_nibble(b.py0, b.py1, tile_y_px);
                    for tx in (b.tx0 as usize)..=(b.tx1 as usize) {
                        let sub_m = row_nibble & tile_col_mask(b.px0, b.px1, tx * TILE_SIZE);
                        let t_idx = row_off + tx;
                        unsafe {
                            *em_ptr.get_mut(t_idx) |= sub_m;
                            let c = *ec_ptr.get_mut(t_idx) as usize;
                            if c < MAX_TILE_ELLIPS {
                                ei_ptr.write(t_idx * MAX_TILE_ELLIPS + c, b.idx);
                                ec_ptr.write(t_idx, (c + 1) as u16);
                            }
                        }
                    }
                }
                for b in tboxes {
                    if ty_u < b.ty0 || ty_u > b.ty1 {
                        continue;
                    }
                    let row_nibble = tile_row_nibble(b.py0, b.py1, tile_y_px);
                    for tx in (b.tx0 as usize)..=(b.tx1 as usize) {
                        let sub_m = row_nibble & tile_col_mask(b.px0, b.px1, tx * TILE_SIZE);
                        let t_idx = row_off + tx;
                        unsafe {
                            *tm_ptr.get_mut(t_idx) |= sub_m;
                            let c = *tc_ptr.get_mut(t_idx) as usize;
                            if c < MAX_TILE_TRACK {
                                ti_ptr.write(t_idx * MAX_TILE_TRACK + c, b.idx);
                                tc_ptr.write(t_idx, (c + 1) as u16);
                            }
                        }
                    }
                }
            }
        });

        let nt = (self.tiles_x * self.tiles_y).max(1);
        self.bin_volumes_and_shadows(pool, cam, soa, sun_dir, nt, sphere_area, tight_area);
        self.build_priority_tile_jobs(cam, tx_n, nt);
    }

    fn bin_volumes_and_shadows(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        soa: &EllipsoidSoA,
        sun_dir: [f32; 3],
        nt: usize,
        sphere_area: usize,
        tight_area: usize,
    ) {
        self.plume_pre.clear();
        for (pi, pl) in self.plumes.iter().enumerate() {
            let d = norm3(pl.dir);
            let oc = sub3(cam.eye, pl.origin);
            let oc_d = dot3(oc, d);
            let oc_perp = sub3(oc, mul3(d, oc_d));
            let r_bound = pl.radius.max(0.12) * 1.22;
            let c_cyl = dot3(oc_perp, oc_perp) - r_bound * r_bound;
            self.plume_pre.push(PlumeFramePre {
                dir: d,
                oc,
                oc_d,
                oc_perp,
                c_cyl,
                r_bound,
            });
            let hl = pl.length * 0.5;
            let ctr = add3(pl.origin, mul3(d, hl));
            let up_h = if d[1].abs() > 0.90 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let rt = norm3(cross3(up_h, d));
            let up = cross3(d, rt);
            if let Some((tx0, tx1, ty0, ty1, px0, px1, py0, py1, _)) = cam.project_ellipsoid_screen(
                ctr,
                mul3(rt, r_bound),
                mul3(up, r_bound),
                mul3(d, hl + r_bound * 0.42),
                0.06,
                self.tiles_x,
                self.tiles_y,
            ) {
                let bit = 1u16 << pi;
                for ty in ty0..=ty1 {
                    let row = ty * self.tiles_x;
                    let row_nibble = tile_row_nibble(py0 as u16, py1 as u16, ty * TILE_SIZE);
                    for tx in tx0..=tx1 {
                        let sub_m = row_nibble & tile_col_mask(px0 as u16, px1 as u16, tx * TILE_SIZE);
                        self.plume_mask[row + tx] |= bit;
                        self.vol_submask[row + tx] |= sub_m;
                    }
                }
            }
        }
        self.mote_pre.clear();
        for (mi, mt) in self.motes.iter().enumerate() {
            let oc = sub3(cam.eye, mt.pos);
            let lin = mt.lineiness.clamp(0.0, 1.0);
            let v2 = dot3(mt.vel, mt.vel);
            let axis = if v2 > 1e-6 { mul3(mt.vel, 1.0 / v2.sqrt()) } else { [0.0, 1.0, 0.0] };
            let (r_eff, half_len, r_cyl) = if lin > 0.05 {
                let rc = (mt.radius * (1.0 - 0.56 * lin)).max(0.012);
                let hl = (mt.radius * (1.0 + 4.8 * lin)).max(rc * 1.4);
                (hl + rc * 1.35, hl, rc)
            } else {
                let re = (mt.radius * 1.65).max(0.055);
                (re, 0.0, re)
            };
            self.mote_pre.push(MoteFramePre {
                oc,
                c: dot3(oc, oc) - r_eff * r_eff,
                r_eff,
                axis,
                half_len,
                r_cyl,
            });
            if dot3(sub3(mt.pos, cam.eye), cam.fwd) < 1.6 {
                continue;
            }
            let proj = if lin > 0.05 {
                let up_a = if axis[1].abs() < 0.85 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                let b1 = norm3(cross3(up_a, axis));
                let b2 = cross3(axis, b1);
                cam.project_ellipsoid_screen(
                    mt.pos,
                    mul3(b1, r_cyl * 1.45),
                    mul3(b2, r_cyl * 1.45),
                    mul3(axis, half_len + r_cyl * 1.2),
                    0.04,
                    self.tiles_x,
                    self.tiles_y,
                )
            } else {
                let r = mt.radius * 1.65;
                cam.project_ellipsoid_screen(
                    mt.pos,
                    [r, 0.0, 0.0],
                    [0.0, r, 0.0],
                    [0.0, 0.0, r],
                    0.04,
                    self.tiles_x,
                    self.tiles_y,
                )
            };
            if let Some((tx0, tx1, ty0, ty1, px0, px1, py0, py1, _)) = proj {
                let bit = 1u128 << mi;
                for ty in ty0..=ty1 {
                    let row = ty * self.tiles_x;
                    let row_nibble = tile_row_nibble(py0 as u16, py1 as u16, ty * TILE_SIZE);
                    for tx in tx0..=tx1 {
                        let sub_m = row_nibble & tile_col_mask(px0 as u16, px1 as u16, tx * TILE_SIZE);
                        self.mote_mask[row + tx] |= bit;
                        self.vol_submask[row + tx] |= sub_m;
                    }
                }
            }
        }
        let sum_e: usize = self.ellip_counts.iter().map(|&c| c as usize).sum();
        let sum_t: usize = self.track_counts.iter().map(|&c| c as usize).sum();
        let cull_save = if sphere_area > tight_area && sphere_area > 0 {
            ((sphere_area - tight_area) as f32) * 100.0 / (sphere_area as f32)
        } else {
            0.0
        };
        self.stats = TileStats {
            avg_ellips_tile: (sum_e as f32) / (nt as f32),
            avg_track_tile: (sum_t as f32) / (nt as f32),
            tight_tile_evals: tight_area,
            sphere_tile_evals: sphere_area,
            cull_save_pct: cull_save,
        };

        let mut casters: Vec<(usize, f32)> = (0..soa.count)
            .filter(|&i| soa.cast_shadow[i] != 0)
            .map(|i| (i, soa.bound_r[i]))
            .collect();
        casters.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let cell_sz = (2.0 * SHADOW_WORLD_HALF) / (SHADOW_GRID_N as f32);
        let inv_cell = 1.0 / cell_sz;
        let sun_xz_len = (sun_dir[0] * sun_dir[0] + sun_dir[2] * sun_dir[2]).sqrt();
        let sun_y = sun_dir[1].max(0.18);
        let sc_ptr = SendSlicePtr::new(&mut self.shadow_counts);
        let si_ptr = SendSlicePtr::new(&mut self.shadow_ids);
        let casters_ref = &casters;

        pool.par_for(SHADOW_GRID_N, 2, |gz_start, gz_end| {
            for gz in gz_start..gz_end {
                for gx in 0..SHADOW_GRID_N {
                    unsafe {
                        sc_ptr.write(gz * SHADOW_GRID_N + gx, 0);
                    }
                }
                let cell_z0 = -SHADOW_WORLD_HALF + (gz as f32) * cell_sz;
                let cell_z1 = cell_z0 + cell_sz;
                for &(ci, r) in casters_ref {
                    let h_drop = (soa.cy[ci] + r).max(1.0);
                    let shadow_reach = (h_drop / sun_y).min(48.0);
                    let sx_end = soa.cx[ci] - sun_dir[0] * shadow_reach;
                    let sz_end = soa.cz[ci] - sun_dir[2] * shadow_reach;
                    let pad = r + if sun_xz_len > 0.01 { 0.8 } else { 0.4 };
                    let min_z = soa.cz[ci].min(sz_end) - pad;
                    let max_z = soa.cz[ci].max(sz_end) + pad;
                    if max_z < cell_z0 || min_z > cell_z1 {
                        continue;
                    }
                    let min_x = soa.cx[ci].min(sx_end) - pad;
                    let max_x = soa.cx[ci].max(sx_end) + pad;
                    let gx0 = (((min_x + SHADOW_WORLD_HALF) * inv_cell).floor() as isize)
                        .clamp(0, (SHADOW_GRID_N - 1) as isize) as usize;
                    let gx1 = (((max_x + SHADOW_WORLD_HALF) * inv_cell).ceil() as isize)
                        .clamp(0, (SHADOW_GRID_N - 1) as isize) as usize;
                    for gx in gx0..=gx1 {
                        let cid = gz * SHADOW_GRID_N + gx;
                        unsafe {
                            let c = *sc_ptr.get_mut(cid) as usize;
                            if c < SHADOW_CELL_MAX {
                                si_ptr.write(cid * SHADOW_CELL_MAX + c, ci as u16);
                                sc_ptr.write(cid, (c + 1) as u16);
                            }
                        }
                    }
                }
            }
        });

        // Build priority two-tier tile job list: heavy tiles (vol/ellips/track) first at chunk=1,
        // empty sky/water tiles batched 4-per-job at the tail to avoid stragglers & atomic overhead.
    }

    fn build_priority_tile_jobs(&mut self, cam: &CameraFrame, tx_n: usize, nt: usize) {
        for b in &mut self.heavy_buckets {
            b.clear();
        }
        self.tile_jobs.clear();
        for t_id in 0..nt {
            let ec = self.ellip_counts[t_id] as usize;
            let tc = self.track_counts[t_id] as usize;
            let vc = self.plume_mask[t_id] != 0 || self.mote_mask[t_id] != 0;
            let prio = if ec >= 10 || (vc && ec >= 4) {
                7
            } else if vc || ec >= 5 {
                6
            } else if ec >= 2 {
                5
            } else if ec >= 1 {
                4
            } else if tc >= 4 {
                3
            } else if tc >= 2 {
                2
            } else if tc >= 1 {
                1
            } else {
                0
            };
            self.heavy_buckets[prio].push(t_id as u16);
        }
        for prio in (1..8usize).rev() {
            if self.heavy_buckets[prio].len() > 2 {
                let tier = if prio >= 5 { 0u8 } else { 1u8 };
                self.heavy_buckets[prio].sort_by_cached_key(|&tid| {
                    let t = tid as usize;
                    snake8_tile_key(t % tx_n, t / tx_n, tier)
                });
            }
            for &tid in &self.heavy_buckets[prio] {
                if prio == 7 {
                    let t = tid as usize;
                    let tx = t % tx_n;
                    let ty = t / tx_n;
                    if (tx * TILE_SIZE + TILE_SIZE) <= cam.w && (ty * TILE_SIZE + TILE_SIZE) <= cam.h {
                        for sq in 1u8..=4u8 {
                            self.tile_jobs.push(TileJob {
                                ids: [tid, 0, 0, 0],
                                len: 1,
                                sub_quad: sq,
                            });
                        }
                        continue;
                    }
                }
                self.tile_jobs.push(TileJob {
                    ids: [tid, 0, 0, 0],
                    len: 1,
                    sub_quad: 0,
                });
            }
        }
        let empty = &self.heavy_buckets[0];
        let mut ei = 0usize;
        while ei < empty.len() {
            let rem = (empty.len() - ei).min(4);
            let mut ids = [0u16; 4];
            ids[..rem].copy_from_slice(&empty[ei..(rem + ei)]);
            self.tile_jobs.push(TileJob { ids, len: rem as u8, sub_quad: 0 });
            ei += rem;
        }
    }
}

// ===========================================================================
// 5. Scene Lighting Parameters & GPU Texture Packer
// ===========================================================================

pub struct GpuPackedTextures {
    pub ellip_w: usize,
    pub ellip_h: usize,
    pub ellip_rgba32f: Vec<f32>,
    pub track_w: usize,
    pub track_h: usize,
    pub track_rgba32f: Vec<f32>,
    pub tile_w: usize,
    pub tile_h: usize,
    pub tile_hdr_rgba32f: Vec<f32>,
    pub tile_ellip_w: usize,
    pub tile_ellip_rgba32f: Vec<f32>,
    pub tile_track_w: usize,
    pub tile_track_rgba32f: Vec<f32>,
    pub shadow_w: usize,
    pub shadow_h: usize,
    pub shadow_rgba32f: Vec<f32>,
}

impl GpuPackedTextures {
    pub fn new() -> Self {
        Self {
            ellip_w: 8,
            ellip_h: MAX_ELLIPSOIDS,
            ellip_rgba32f: vec![0.0; 8 * MAX_ELLIPSOIDS * 4],
            track_w: TRACK_NODES,
            track_h: 3,
            track_rgba32f: vec![0.0; TRACK_NODES * 3 * 4],
            tile_w: 0,
            tile_h: 0,
            tile_hdr_rgba32f: Vec::new(),
            tile_ellip_w: 0,
            tile_ellip_rgba32f: Vec::new(),
            tile_track_w: 0,
            tile_track_rgba32f: Vec::new(),
            shadow_w: SHADOW_GRID_N * 4,
            shadow_h: SHADOW_GRID_N,
            shadow_rgba32f: vec![0.0; SHADOW_GRID_N * SHADOW_GRID_N * 4 * 4],
        }
    }

    pub fn pack(&mut self, soa: &EllipsoidSoA, track: &[TrackNode], grid: &TileGrid) {
        self.pack_ellipsoid_gpu(soa, track, grid);
    }

    fn pack_ellipsoid_gpu(&mut self, soa: &EllipsoidSoA, track: &[TrackNode], grid: &TileGrid) {
        for i in 0..soa.count {
            let b = i * 8 * 4;
            self.ellip_rgba32f[b] = soa.cx[i];
            self.ellip_rgba32f[b + 1] = soa.cy[i];
            self.ellip_rgba32f[b + 2] = soa.cz[i];
            self.ellip_rgba32f[b + 3] = soa.bound_r[i];
            self.ellip_rgba32f[b + 4] = soa.q00[i];
            self.ellip_rgba32f[b + 5] = soa.q01[i];
            self.ellip_rgba32f[b + 6] = soa.q02[i];
            self.ellip_rgba32f[b + 7] = soa.rx[i];
            self.ellip_rgba32f[b + 8] = soa.q10[i];
            self.ellip_rgba32f[b + 9] = soa.q11[i];
            self.ellip_rgba32f[b + 10] = soa.q12[i];
            self.ellip_rgba32f[b + 11] = soa.ry[i];
            self.ellip_rgba32f[b + 12] = soa.q20[i];
            self.ellip_rgba32f[b + 13] = soa.q21[i];
            self.ellip_rgba32f[b + 14] = soa.q22[i];
            self.ellip_rgba32f[b + 15] = soa.rz[i];
            self.ellip_rgba32f[b + 16] = soa.col_r[i];
            self.ellip_rgba32f[b + 17] = soa.col_g[i];
            self.ellip_rgba32f[b + 18] = soa.col_b[i];
            self.ellip_rgba32f[b + 19] = soa.rough[i];
            self.ellip_rgba32f[b + 20] = soa.metal[i];
            self.ellip_rgba32f[b + 21] = soa.sss[i];
            self.ellip_rgba32f[b + 22] = soa.emissive[i];
            self.ellip_rgba32f[b + 23] = soa.blend_k[i];
            self.ellip_rgba32f[b + 24] = soa.blend_group[i] as f32;
            self.ellip_rgba32f[b + 25] = soa.mat_id[i] as f32;
            self.ellip_rgba32f[b + 26] = soa.cast_shadow[i] as f32;
            self.ellip_rgba32f[b + 27] = soa.min_inv_r[i];
            self.ellip_rgba32f[b + 28] = 1.0 / (soa.rx[i] * soa.rx[i]);
            self.ellip_rgba32f[b + 29] = 1.0 / (soa.ry[i] * soa.ry[i]);
            self.ellip_rgba32f[b + 30] = 1.0 / (soa.rz[i] * soa.rz[i]);
            self.ellip_rgba32f[b + 31] = 0.0;
        }

        for i in 0..TRACK_NODES.min(track.len()) {
            let n = &track[i];
            let r0 = i * 4;
            let r1 = (TRACK_NODES + i) * 4;
            let r2 = (2 * TRACK_NODES + i) * 4;
            self.track_rgba32f[r0] = n.pos[0];
            self.track_rgba32f[r0 + 1] = n.pos[1];
            self.track_rgba32f[r0 + 2] = n.pos[2];
            self.track_rgba32f[r0 + 3] = n.half_w;
            self.track_rgba32f[r1] = n.right[0];
            self.track_rgba32f[r1 + 1] = n.right[1];
            self.track_rgba32f[r1 + 2] = n.right[2];
            self.track_rgba32f[r1 + 3] = n.bank;
            self.track_rgba32f[r2] = n.up[0];
            self.track_rgba32f[r2 + 1] = n.up[1];
            self.track_rgba32f[r2 + 2] = n.up[2];
            self.track_rgba32f[r2 + 3] = 0.0;
        }

        let tw = grid.tiles_x;
        let th = grid.tiles_y;
        self.tile_w = tw;
        self.tile_h = th;
        self.tile_ellip_w = tw * 8;
        self.tile_track_w = tw * 4;
        self.tile_hdr_rgba32f.resize(tw * th * 4, 0.0);
        self.tile_ellip_rgba32f.resize(tw * th * 8 * 4, 0.0);
        self.tile_track_rgba32f.resize(tw * th * 4 * 4, 0.0);

        for t in 0..(tw * th) {
            let ec = (grid.ellip_counts[t] as usize).min(32);
            let tc = grid.track_counts[t] as usize;
            let h_b = t * 4;
            self.tile_hdr_rgba32f[h_b] = ec as f32;
            self.tile_hdr_rgba32f[h_b + 1] = tc as f32;
            self.tile_hdr_rgba32f[h_b + 2] = 0.0;
            self.tile_hdr_rgba32f[h_b + 3] = 0.0;

            let ty = t / tw;
            let tx = t % tw;
            let e_row_base = (ty * self.tile_ellip_w + tx * 8) * 4;
            for k in 0..ec {
                self.tile_ellip_rgba32f[e_row_base + k] = grid.ellip_ids[t * MAX_TILE_ELLIPS + k] as f32;
            }
            let t_row_base = (ty * self.tile_track_w + tx * 4) * 4;
            for k in 0..tc {
                self.tile_track_rgba32f[t_row_base + k] = grid.track_ids[t * MAX_TILE_TRACK + k] as f32;
            }
        }

        for gz in 0..SHADOW_GRID_N {
            for gx in 0..SHADOW_GRID_N {
                let cid = gz * SHADOW_GRID_N + gx;
                let sc = grid.shadow_counts[cid] as usize;
                let dst_base = (gz * self.shadow_w + gx * 4) * 4;
                for k in 0..SHADOW_CELL_MAX {
                    self.shadow_rgba32f[dst_base + k] = if k < sc {
                        grid.shadow_ids[cid * SHADOW_CELL_MAX + k] as f32
                    } else {
                        -1.0
                    };
                }
            }
        }
    }
}


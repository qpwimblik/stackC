//! Leaf Analytic SDF Primitives, Bounding Groups & Hand Rig Builder for `hf_implicit_models`.
//!
//! Pure Rust `std`, zero circular dependencies (`fan_out = 1` -> `ecstatica_core`).

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_core::{
    add3, cross3, dot3, fast_cos, fast_sin, mul3, norm3, smoothstep_f32, sub3,
};

#[inline(always)]
pub fn smin_hf(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

#[inline(always)]
pub fn smax_hf(cut: f32, base: f32, k: f32) -> f32 {
    // Smooth subtraction of `cut` (where `cut < 0` inside cut volume) from `base`.
    if k <= 1e-5 {
        return base.max(-cut);
    }
    let h = (0.5 - 0.5 * (base + cut) / k).clamp(0.0, 1.0);
    base + (-cut - base) * h + k * h * (1.0 - h)
}

#[inline(always)]
pub fn sd_sphere(p: [f32; 3], c: [f32; 3], r: f32) -> f32 {
    let dx = p[0] - c[0];
    let dy = p[1] - c[1];
    let dz = p[2] - c[2];
    (dx * dx + dy * dy + dz * dz).sqrt() - r
}

#[inline(always)]
pub fn sd_ellipsoid(p: [f32; 3], r: [f32; 3]) -> f32 {
    let qx = p[0] / r[0];
    let qy = p[1] / r[1];
    let qz = p[2] / r[2];
    let k0 = (qx * qx + qy * qy + qz * qz).sqrt();
    if k0 < 1e-5 {
        return -r[0].min(r[1]).min(r[2]);
    }
    let sx = qx / r[0];
    let sy = qy / r[1];
    let sz = qz / r[2];
    let k1 = (sx * sx + sy * sy + sz * sz).sqrt().max(1e-5);
    k0 * (k0 - 1.0) / k1
}

#[inline(always)]
pub fn sd_ellipsoid_pre(p: [f32; 3], inv_r: [f32; 3], inv_r2: [f32; 3], min_r: f32) -> f32 {
    let qx = p[0] * inv_r[0];
    let qy = p[1] * inv_r[1];
    let qz = p[2] * inv_r[2];
    let k0 = (qx * qx + qy * qy + qz * qz).sqrt();
    if k0 < 1e-5 {
        return -min_r;
    }
    let sx = p[0] * inv_r2[0];
    let sy = p[1] * inv_r2[1];
    let sz = p[2] * inv_r2[2];
    let k1 = (sx * sx + sy * sy + sz * sz).sqrt().max(1e-5);
    k0 * (k0 - 1.0) / k1
}

#[inline(always)]
pub fn sd_tapered_capsule(p: [f32; 3], a: [f32; 3], b: [f32; 3], ra: f32, rb: f32) -> f32 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let paz = p[2] - a[2];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let baz = b[2] - a[2];
    let ba2 = bax * bax + bay * bay + baz * baz;
    let h = ((pax * bax + pay * bay + paz * baz) / ba2.max(1e-6)).clamp(0.0, 1.0);
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    let dz = paz - baz * h;
    let r = ra + (rb - ra) * h;
    (dx * dx + dy * dy + dz * dz).sqrt() - r
}

#[inline(always)]
pub fn sd_capped_cylinder(p: [f32; 3], h: f32, r: f32, bevel: f32) -> f32 {
    let rx = (p[0] * p[0] + p[2] * p[2]).sqrt() - (r - bevel);
    let ry = p[1].abs() - (h - bevel);
    let mx = rx.max(0.0);
    let my = ry.max(0.0);
    rx.max(ry).min(0.0) + (mx * mx + my * my).sqrt() - bevel
}

#[inline(always)]
pub fn sd_torus_xz(p: [f32; 3], major_r: f32, minor_r: f32) -> f32 {
    let qx = (p[0] * p[0] + p[2] * p[2]).sqrt() - major_r;
    (qx * qx + p[1] * p[1]).sqrt() - minor_r
}

#[inline(always)]
pub fn sd_elliptical_loop_xy(p: [f32; 3], rx: f32, ry: f32, tube_r: f32, x_clip_right: f32) -> f32 {
    let nx = p[0] / rx;
    let ny = p[1] / ry;
    let nlen = (nx * nx + ny * ny).sqrt().max(1e-5);
    let gx = nx / rx;
    let gy = ny / ry;
    let grad = (gx * gx + gy * gy).sqrt().max(1e-5);
    let d_inplane = (nlen - 1.0).abs() / grad;
    let d_tube = (d_inplane * d_inplane + p[2] * p[2]).sqrt() - tube_r;
    d_tube.max(p[0] - x_clip_right)
}

#[inline(always)]
pub fn sd_round_box(p: [f32; 3], b: [f32; 3], r: f32) -> f32 {
    let qx = p[0].abs() - b[0];
    let qy = p[1].abs() - b[1];
    let qz = p[2].abs() - b[2];
    let ax = qx.max(0.0);
    let ay = qy.max(0.0);
    let az = qz.max(0.0);
    qx.max(qy).max(qz).min(0.0) + (ax * ax + ay * ay + az * az).sqrt() - r
}

#[inline(always)]
pub fn intersect_aabb_inv(
    ro: [f32; 3],
    inv_rd: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    t_lo: f32,
    t_hi: f32,
) -> Option<(f32, f32)> {
    let mut t0x = (bmin[0] - ro[0]) * inv_rd[0];
    let mut t1x = (bmax[0] - ro[0]) * inv_rd[0];
    if t0x > t1x { core::mem::swap(&mut t0x, &mut t1x); }
    let mut tmin = t_lo.max(t0x);
    let mut tmax = t_hi.min(t1x);
    if tmin >= tmax { return None; }

    let mut t0y = (bmin[1] - ro[1]) * inv_rd[1];
    let mut t1y = (bmax[1] - ro[1]) * inv_rd[1];
    if t0y > t1y { core::mem::swap(&mut t0y, &mut t1y); }
    tmin = tmin.max(t0y);
    tmax = tmax.min(t1y);
    if tmin >= tmax { return None; }

    let mut t0z = (bmin[2] - ro[2]) * inv_rd[2];
    let mut t1z = (bmax[2] - ro[2]) * inv_rd[2];
    if t0z > t1z { core::mem::swap(&mut t0z, &mut t1z); }
    tmin = tmin.max(t0z);
    tmax = tmax.min(t1z);
    if tmin >= tmax { return None; }
    Some((tmin, tmax))
}

#[inline(always)]
pub fn inv_ray_dir(rd: [f32; 3]) -> [f32; 3] {
    [
        if rd[0].abs() > 1e-6 { 1.0 / rd[0] } else { 1e6 },
        if rd[1].abs() > 1e-6 { 1.0 / rd[1] } else { 1e6 },
        if rd[2].abs() > 1e-6 { 1.0 / rd[2] } else { 1e6 },
    ]
}

#[inline]
pub fn crackle_f32(p: [f32; 3]) -> f32 {
    let u = p[0] * 4.4 + p[2] * 2.9 + fast_sin(p[1] * 3.2) * 0.25;
    let v = p[1] * 4.4 - p[2] * 2.1 + fast_cos(p[0] * 3.1) * 0.25;
    let iu = u.floor();
    let iv = v.floor();
    let fu = u - iu;
    let fv = v - iv;
    let iiu = iu as i32;
    let iiv = iv as i32;
    let mut d1 = 8.0_f32;
    let mut d2 = 8.0_f32;
    for dy in 0..=1 {
        let cy = (iiv + dy).wrapping_mul(31337);
        for dx in 0..=1 {
            let h = ((iiu + dx).wrapping_mul(6971) ^ cy) as u32;
            let h2 = h
                .wrapping_mul(h.wrapping_mul(60493).wrapping_add(19990303))
                .wrapping_add(1376312589);
            let jx = (h2 & 255) as f32 * (1.0 / 255.0);
            let jy = ((h2 >> 8) & 255) as f32 * (1.0 / 255.0);
            let rx = (dx as f32) + 0.18 + 0.64 * jx - fu;
            let ry = (dy as f32) + 0.18 + 0.64 * jy - fv;
            let d = rx * rx + ry * ry;
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    let edge = (d2.sqrt() - d1.sqrt()).max(0.0);
    (1.0 - smoothstep_f32(0.0, 0.036, edge)).clamp(0.0, 1.0)
}

#[inline]
pub fn ray_ellipsoid_hit(ro: [f32; 3], rd: [f32; 3], c: [f32; 3], rad: [f32; 3], t_lo: f32, t_hi: f32) -> Option<(f32, [f32; 3])> {
    let oc = [(ro[0] - c[0]) / rad[0], (ro[1] - c[1]) / rad[1], (ro[2] - c[2]) / rad[2]];
    let dr = [rd[0] / rad[0], rd[1] / rad[1], rd[2] / rad[2]];
    let a = dot3(dr, dr);
    let b = dot3(oc, dr);
    let cq = dot3(oc, oc) - 1.0;
    let disc = b * b - a * cq;
    if disc <= 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / a.max(1e-6);
    if t < t_lo || t >= t_hi {
        return None;
    }
    let p = add3(ro, mul3(rd, t));
    let n = norm3([
        (p[0] - c[0]) / (rad[0] * rad[0]),
        (p[1] - c[1]) / (rad[1] * rad[1]),
        (p[2] - c[2]) / (rad[2] * rad[2]),
    ]);
    Some((t, n))
}

#[inline]
pub fn ray_cyl_hit(ro: [f32; 3], rd: [f32; 3], c: [f32; 3], h: f32, r: f32, t_lo: f32, t_hi: f32) -> Option<(f32, [f32; 3])> {
    let mut best_t = t_hi;
    let mut best_n = [0.0_f32, 1.0, 0.0];
    let mut hit = false;
    let r2 = r * r;
    if rd[1].abs() > 1e-6 {
        let y_top = c[1] + h;
        let t_top = (y_top - ro[1]) / rd[1];
        if t_top >= t_lo && t_top < best_t {
            let dx = ro[0] + rd[0] * t_top - c[0];
            let dz = ro[2] + rd[2] * t_top - c[2];
            if dx * dx + dz * dz <= r2 {
                best_t = t_top;
                best_n = if rd[1] < 0.0 { [0.0, 1.0, 0.0] } else { [0.0, -1.0, 0.0] };
                hit = true;
            }
        }
    }
    let ox = ro[0] - c[0];
    let oz = ro[2] - c[2];
    let a = rd[0] * rd[0] + rd[2] * rd[2];
    if a > 1e-6 {
        let b = ox * rd[0] + oz * rd[2];
        let cq = ox * ox + oz * oz - r2;
        let disc = b * b - a * cq;
        if disc > 0.0 {
            let ts = (-b - disc.sqrt()) / a;
            if ts >= t_lo && ts < best_t {
                let py = ro[1] + rd[1] * ts;
                if (py - c[1]).abs() <= h {
                    let px = ro[0] + rd[0] * ts - c[0];
                    let pz = ro[2] + rd[2] * ts - c[2];
                    best_t = ts;
                    best_n = norm3([px, 0.0, pz]);
                    hit = true;
                }
            }
        }
    }
    if hit { Some((best_t, best_n)) } else { None }
}

#[inline]
pub fn eval_cubic_bez(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], u: f32) -> [f32; 3] {
    let v = 1.0 - u;
    let w0 = v * v * v;
    let w1 = 3.0 * v * v * u;
    let w2 = 3.0 * v * u * u;
    let w3 = u * u * u;
    [
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
        w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + w3 * p3[2],
    ]
}

#[derive(Clone, Copy)]
pub struct SegCap {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub ba: [f32; 3],
    pub inv_ba2: f32,
    pub ra: f32,
    pub rb: f32,
    pub dr: f32,
    pub mid: [f32; 3],
    pub bound_r: f32,
}

impl SegCap {
    #[inline]
    pub fn new(a: [f32; 3], b: [f32; 3], ra: f32, rb: f32) -> Self {
        let mid = mul3(add3(a, b), 0.5);
        let d = sub3(b, a);
        let ba2 = dot3(d, d);
        let half_len = ba2.sqrt() * 0.5;
        Self {
            a,
            b,
            ba: d,
            inv_ba2: 1.0 / ba2.max(1e-6),
            ra,
            rb,
            dr: rb - ra,
            mid,
            bound_r: half_len + ra.max(rb) + 0.12,
        }
    }
}

#[inline(always)]
pub fn sd_segcap(p: [f32; 3], s: &SegCap) -> f32 {
    let pax = p[0] - s.a[0];
    let pay = p[1] - s.a[1];
    let paz = p[2] - s.a[2];
    let h = ((pax * s.ba[0] + pay * s.ba[1] + paz * s.ba[2]) * s.inv_ba2).clamp(0.0, 1.0);
    let dx = pax - s.ba[0] * h;
    let dy = pay - s.ba[1] * h;
    let dz = paz - s.ba[2] * h;
    let r = s.ra + s.dr * h;
    (dx * dx + dy * dy + dz * dz).sqrt() - r
}

#[derive(Clone, Copy)]
pub struct SpatialGroup {
    pub ctr: [f32; 3],
    pub rad: f32,
    pub start: usize,
    pub end: usize,
}

impl SpatialGroup {
    #[inline]
    pub fn from_slice_segs(segs: &[SegCap], start: usize, end: usize) -> Self {
        if start >= end {
            return Self { ctr: [0.0; 3], rad: 0.0, start, end };
        }
        let mut mn = [1e6_f32; 3];
        let mut mx = [-1e6_f32; 3];
        for s in &segs[start..end] {
            for k in 0..3 {
                mn[k] = mn[k].min(s.a[k] - s.ra - 0.12).min(s.b[k] - s.rb - 0.12);
                mx[k] = mx[k].max(s.a[k] + s.ra + 0.12).max(s.b[k] + s.rb + 0.12);
            }
        }
        let ctr = mul3(add3(mn, mx), 0.5);
        let half = mul3(sub3(mx, mn), 0.5);
        Self {
            ctr,
            rad: dot3(half, half).sqrt() + 0.08,
            start,
            end,
        }
    }
}

#[derive(Clone, Copy)]
pub struct FoliageCluster {
    pub ctr: [f32; 3],
    pub inv_r: [f32; 3],
    pub inv_r2: [f32; 3],
    pub min_r: f32,
    pub bound_r: f32,
    pub sun_tier: f32,
    pub rim_r: f32,
}

impl FoliageCluster {
    #[inline]
    pub fn new(ctr: [f32; 3], rad: [f32; 3], bound_r: f32, sun_tier: f32) -> Self {
        let inv_r = [1.0 / rad[0], 1.0 / rad[1], 1.0 / rad[2]];
        let inv_r2 = [inv_r[0] * inv_r[0], inv_r[1] * inv_r[1], inv_r[2] * inv_r[2]];
        Self {
            ctr,
            inv_r,
            inv_r2,
            min_r: rad[0].min(rad[1]).min(rad[2]),
            bound_r,
            sun_tier,
            rim_r: rad[1] * 0.90,
        }
    }
}

#[derive(Clone, Copy)]
pub struct HandRig {
    pub wrist: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fwd: [f32; 3],
    pub side: f32,
    pub bound_c: [f32; 3],
    pub fingers: [[SegCap; 3]; 4],
    pub thumb: [SegCap; 2],
}

pub fn build_hand_rig(wrist: [f32; 3], fwd: [f32; 3], side_sign: f32, curl_amt: f32) -> HandRig {
    let f_n = norm3(fwd);
    let right_n = norm3(cross3([0.0, 1.0, 0.0], f_n));
    let up_n = cross3(f_n, right_n);
    let to_w = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        add3(
            wrist,
            add3(
                mul3(right_n, lx * side_sign),
                add3(mul3(up_n, ly), mul3(f_n, lz)),
            ),
        )
    };
    let t0 = to_w(-0.048, -0.006, 0.056);
    let t1 = to_w(-0.094, 0.006, 0.116);
    let t2 = to_w(-0.116, 0.016, 0.168);
    let thumb = [
        SegCap::new(t0, t1, 0.022, 0.018),
        SegCap::new(t1, t2, 0.018, 0.014),
    ];

    let specs: [(f32, f32, f32); 4] = [
        (-0.044, 0.160, 0.0165),
        (-0.015, 0.178, 0.0172),
        (0.017, 0.166, 0.0162),
        (0.045, 0.140, 0.0140),
    ];
    let dummy = SegCap::new([0.0; 3], [0.0, 0.01, 0.0], 0.01, 0.01);
    let mut fingers = [[dummy; 3]; 4];
    for (fi, &(ox, total_len, rad)) in specs.iter().enumerate() {
        let kn = to_w(ox, 0.004, 0.148);
        let l1 = total_len * 0.42;
        let l2 = total_len * 0.32;
        let l3 = total_len * 0.26;
        let splay = (fi as f32 - 1.35) * 0.095;
        let a1 = 0.22 * curl_amt + (fi as f32) * 0.05;
        let a2 = a1 + 0.35 * curl_amt;
        let a3 = a2 + 0.32 * curl_amt;
        let p1 = add3(
            kn,
            add3(
                mul3(right_n, splay * l1 * side_sign),
                add3(mul3(up_n, -a1.sin() * l1), mul3(f_n, a1.cos() * l1)),
            ),
        );
        let p2 = add3(
            p1,
            add3(
                mul3(right_n, splay * 0.45 * l2 * side_sign),
                add3(mul3(up_n, -a2.sin() * l2), mul3(f_n, a2.cos() * l2)),
            ),
        );
        let p3 = add3(p2, add3(mul3(up_n, -a3.sin() * l3), mul3(f_n, a3.cos() * l3)));
        fingers[fi] = [
            SegCap::new(kn, p1, rad, rad * 0.90),
            SegCap::new(p1, p2, rad * 0.89, rad * 0.78),
            SegCap::new(p2, p3, rad * 0.77, rad * 0.64),
        ];
    }
    let bound_c = to_w(-0.015, 0.0, 0.145);
    HandRig {
        wrist,
        right: right_n,
        up: up_n,
        fwd: f_n,
        side: side_sign,
        bound_c,
        fingers,
        thumb,
    }
}

// ============================================================================
// 8-Wide AVX2+FMA Implicit SDF Evaluators & BalTrit64 Conic Sphere Culling
// ============================================================================

#[inline]
pub fn smin_hf_8x(a: [f32; 8], b: [f32; 8], k: f32) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(a: [f32; 8], b: [f32; 8], k: f32) -> [f32; 8] {
            use std::arch::x86_64::*;
            if k <= 1e-5 {
                let mut out = [0.0_f32; 8];
                let va = _mm256_loadu_ps(a.as_ptr());
                let vb = _mm256_loadu_ps(b.as_ptr());
                _mm256_storeu_ps(out.as_mut_ptr(), _mm256_min_ps(va, vb));
                return out;
            }
            let va = _mm256_loadu_ps(a.as_ptr());
            let vb = _mm256_loadu_ps(b.as_ptr());
            let vk = _mm256_set1_ps(k);
            let inv_k = _mm256_set1_ps(0.5 / k);
            let half = _mm256_set1_ps(0.5);
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let diff_ba = _mm256_sub_ps(vb, va);
            let h = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(diff_ba, inv_k, half)));
            let om = _mm256_sub_ps(one, h);
            let base = _mm256_fmadd_ps(_mm256_sub_ps(va, vb), h, vb);
            let corr = _mm256_mul_ps(vk, _mm256_mul_ps(h, om));
            let res = _mm256_sub_ps(base, corr);
            let mut out = [0.0_f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), res);
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(a, b, k) };
        }
    }
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = smin_hf(a[i], b[i], k);
    }
    out
}

#[inline]
pub fn smax_hf_8x(cut: [f32; 8], base: [f32; 8], k: f32) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(cut: [f32; 8], base: [f32; 8], k: f32) -> [f32; 8] {
            use std::arch::x86_64::*;
            if k <= 1e-5 {
                let mut out = [0.0_f32; 8];
                let vc = _mm256_loadu_ps(cut.as_ptr());
                let vb = _mm256_loadu_ps(base.as_ptr());
                let neg_c = _mm256_sub_ps(_mm256_setzero_ps(), vc);
                _mm256_storeu_ps(out.as_mut_ptr(), _mm256_max_ps(vb, neg_c));
                return out;
            }
            let vc = _mm256_loadu_ps(cut.as_ptr());
            let vb = _mm256_loadu_ps(base.as_ptr());
            let vk = _mm256_set1_ps(k);
            let neg_half_inv_k = _mm256_set1_ps(-0.5 / k);
            let half = _mm256_set1_ps(0.5);
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let bc = _mm256_add_ps(vb, vc);
            let h = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(bc, neg_half_inv_k, half)));
            let om = _mm256_sub_ps(one, h);
            let neg_bc = _mm256_sub_ps(zero, bc);
            let lin = _mm256_fmadd_ps(neg_bc, h, vb);
            let corr = _mm256_mul_ps(vk, _mm256_mul_ps(h, om));
            let res = _mm256_add_ps(lin, corr);
            let mut out = [0.0_f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), res);
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(cut, base, k) };
        }
    }
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = smax_hf(cut[i], base[i], k);
    }
    out
}

#[inline]
pub fn sd_sphere_8x(px: [f32; 8], py: [f32; 8], pz: [f32; 8], c: [f32; 3], r: f32) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(px: [f32; 8], py: [f32; 8], pz: [f32; 8], c: [f32; 3], r: f32) -> [f32; 8] {
            use std::arch::x86_64::*;
            let dx = _mm256_sub_ps(_mm256_loadu_ps(px.as_ptr()), _mm256_set1_ps(c[0]));
            let dy = _mm256_sub_ps(_mm256_loadu_ps(py.as_ptr()), _mm256_set1_ps(c[1]));
            let dz = _mm256_sub_ps(_mm256_loadu_ps(pz.as_ptr()), _mm256_set1_ps(c[2]));
            let d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
            let res = _mm256_sub_ps(_mm256_sqrt_ps(d2), _mm256_set1_ps(r));
            let mut out = [0.0_f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), res);
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(px, py, pz, c, r) };
        }
    }
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = sd_sphere([px[i], py[i], pz[i]], c, r);
    }
    out
}

#[inline]
pub fn sd_ellipsoid_pre_8x(
    px: [f32; 8],
    py: [f32; 8],
    pz: [f32; 8],
    inv_r: [f32; 3],
    inv_r2: [f32; 3],
    min_r: f32,
) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(
            px: [f32; 8],
            py: [f32; 8],
            pz: [f32; 8],
            inv_r: [f32; 3],
            inv_r2: [f32; 3],
            min_r: f32,
        ) -> [f32; 8] {
            use std::arch::x86_64::*;
            let x = _mm256_loadu_ps(px.as_ptr());
            let y = _mm256_loadu_ps(py.as_ptr());
            let z = _mm256_loadu_ps(pz.as_ptr());
            let qx = _mm256_mul_ps(x, _mm256_set1_ps(inv_r[0]));
            let qy = _mm256_mul_ps(y, _mm256_set1_ps(inv_r[1]));
            let qz = _mm256_mul_ps(z, _mm256_set1_ps(inv_r[2]));
            let k0 = _mm256_sqrt_ps(_mm256_fmadd_ps(
                qx,
                qx,
                _mm256_fmadd_ps(qy, qy, _mm256_mul_ps(qz, qz)),
            ));
            let sx = _mm256_mul_ps(x, _mm256_set1_ps(inv_r2[0]));
            let sy = _mm256_mul_ps(y, _mm256_set1_ps(inv_r2[1]));
            let sz = _mm256_mul_ps(z, _mm256_set1_ps(inv_r2[2]));
            let eps = _mm256_set1_ps(1e-5);
            let k1_sq = _mm256_fmadd_ps(sx, sx, _mm256_fmadd_ps(sy, sy, _mm256_mul_ps(sz, sz)));
            let k1 = _mm256_max_ps(_mm256_sqrt_ps(k1_sq), eps);
            let one = _mm256_set1_ps(1.0);
            let dist = _mm256_div_ps(_mm256_mul_ps(k0, _mm256_sub_ps(k0, one)), k1);
            let small_mask = _mm256_cmp_ps(k0, eps, _CMP_LT_OQ);
            let res = _mm256_blendv_ps(dist, _mm256_set1_ps(-min_r), small_mask);
            let mut out = [0.0_f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), res);
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(px, py, pz, inv_r, inv_r2, min_r) };
        }
    }
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = sd_ellipsoid_pre([px[i], py[i], pz[i]], inv_r, inv_r2, min_r);
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sd_tapered_capsule_8x(
    px: [f32; 8],
    py: [f32; 8],
    pz: [f32; 8],
    a: [f32; 3],
    b: [f32; 3],
    ra: f32,
    rb: f32,
) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(
            px: [f32; 8],
            py: [f32; 8],
            pz: [f32; 8],
            a: [f32; 3],
            b: [f32; 3],
            ra: f32,
            rb: f32,
        ) -> [f32; 8] {
            use std::arch::x86_64::*;
            let bax = b[0] - a[0];
            let bay = b[1] - a[1];
            let baz = b[2] - a[2];
            let inv_ba2 = 1.0 / (bax * bax + bay * bay + baz * baz).max(1e-6);
            let pax = _mm256_sub_ps(_mm256_loadu_ps(px.as_ptr()), _mm256_set1_ps(a[0]));
            let pay = _mm256_sub_ps(_mm256_loadu_ps(py.as_ptr()), _mm256_set1_ps(a[1]));
            let paz = _mm256_sub_ps(_mm256_loadu_ps(pz.as_ptr()), _mm256_set1_ps(a[2]));
            let v_bax = _mm256_set1_ps(bax);
            let v_bay = _mm256_set1_ps(bay);
            let v_baz = _mm256_set1_ps(baz);
            let dot_pb = _mm256_fmadd_ps(pax, v_bax, _mm256_fmadd_ps(pay, v_bay, _mm256_mul_ps(paz, v_baz)));
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let h = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(dot_pb, _mm256_set1_ps(inv_ba2))));
            let dx = _mm256_fnmadd_ps(v_bax, h, pax);
            let dy = _mm256_fnmadd_ps(v_bay, h, pay);
            let dz = _mm256_fnmadd_ps(v_baz, h, paz);
            let d = _mm256_sqrt_ps(_mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz))));
            let r = _mm256_fmadd_ps(_mm256_set1_ps(rb - ra), h, _mm256_set1_ps(ra));
            let res = _mm256_sub_ps(d, r);
            let mut out = [0.0_f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), res);
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(px, py, pz, a, b, ra, rb) };
        }
    }
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = sd_tapered_capsule([px[i], py[i], pz[i]], a, b, ra, rb);
    }
    out
}

/// 64-sphere Kleene 3-valued conic ray/cone culler (`+1` guaranteed hit-bound, `-1` culled, `0` refine).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn baltrit64_cull_sdf_spheres_64(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    cx: &[f32; 64],
    cy: &[f32; 64],
    cz: &[f32; 64],
    rad: &[f32; 64],
    cone_sin: f32,
) -> BalTrit64 {
    let dir = norm3(rd);
    let sin_t = cone_sin.clamp(0.0, 0.999);
    let cos_t = (1.0 - sin_t * sin_t).sqrt();
    let mut pos = 0u64;
    let mut neg = 0u64;
    for i in 0..64usize {
        let rx = cx[i] - ro[0];
        let ry = cy[i] - ro[1];
        let rz = cz[i] - ro[2];
        let r = rad[i].max(0.0);
        let r2 = rx * rx + ry * ry + rz * rz;
        let proj = rx * dir[0] + ry * dir[1] + rz * dir[2];
        let perp = (r2 - proj * proj).max(0.0).sqrt();
        let outside_origin = r2 > r * r;
        let beyond_tmax = outside_origin && r2 > (t_max + r) * (t_max + r);
        let behind_cone = outside_origin && (proj * cos_t + perp * sin_t) < 0.0;
        let outside_cone = outside_origin && proj >= 0.0 && (perp * cos_t - proj * sin_t) > r;
        let bit = 1u64 << i;
        if beyond_tmax || behind_cone || outside_cone {
            neg |= bit;
        } else if (!outside_origin && t_max > 0.0) || (proj >= 0.0 && proj <= t_max && perp <= r * 0.85) {
            pos |= bit;
        }
    }
    BalTrit64::new(pos, neg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_8x_sdf_primitives_match_scalar_parity() {
        let px = [-0.45, -0.2, 0.05, 0.3, 0.55, -0.7, 0.85, 0.12];
        let py = [0.1, -0.35, 0.4, 0.25, -0.15, 0.6, -0.5, 0.0];
        let pz = [0.22, 0.48, -0.1, 0.05, 0.72, -0.3, 0.14, -0.64];
        let sph8 = sd_sphere_8x(px, py, pz, [0.1, -0.1, 0.05], 0.45);
        let inv_r = [1.0 / 0.6, 1.0 / 0.4, 1.0 / 0.5];
        let inv_r2 = [inv_r[0] * inv_r[0], inv_r[1] * inv_r[1], inv_r[2] * inv_r[2]];
        let ell8 = sd_ellipsoid_pre_8x(px, py, pz, inv_r, inv_r2, 0.4);
        let cap8 = sd_tapered_capsule_8x(px, py, pz, [-0.3, -0.2, 0.0], [0.4, 0.3, 0.2], 0.18, 0.09);
        let smin8 = smin_hf_8x(sph8, cap8, 0.12);
        let smax8 = smax_hf_8x(ell8, smin8, 0.08);
        for i in 0..8 {
            let p = [px[i], py[i], pz[i]];
            let s_sc = sd_sphere(p, [0.1, -0.1, 0.05], 0.45);
            let e_sc = sd_ellipsoid_pre(p, inv_r, inv_r2, 0.4);
            let c_sc = sd_tapered_capsule(p, [-0.3, -0.2, 0.0], [0.4, 0.3, 0.2], 0.18, 0.09);
            assert!((sph8[i] - s_sc).abs() <= 1e-5);
            assert!((ell8[i] - e_sc).abs() <= 1e-5);
            assert!((cap8[i] - c_sc).abs() <= 1e-5);
            let mn_sc = smin_hf(s_sc, c_sc, 0.12);
            assert!((smin8[i] - mn_sc).abs() <= 1e-5);
            assert!((smax8[i] - smax_hf(e_sc, mn_sc, 0.08)).abs() <= 1e-5);
        }
    }

    #[test]
    fn baltrit64_cull_sdf_spheres_is_sound() {
        let mut cx = [0.0_f32; 64];
        let mut cy = [0.0_f32; 64];
        let mut cz = [5.0_f32; 64];
        let rad = [0.5_f32; 64];
        // Lane 0: directly on axis inside range (+1)
        // Lane 1: behind ray origin (-1)
        cz[1] = -3.0;
        // Lane 2: far beyond t_max (-1)
        cz[2] = 95.0;
        // Lane 3: far off-axis outside cone (-1)
        cx[3] = 30.0;
        cy[3] = 20.0;
        cz[3] = 4.0;
        let mask = baltrit64_cull_sdf_spheres_64(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            40.0,
            &cx,
            &cy,
            &cz,
            &rad,
            0.352,
        );
        assert_eq!(mask.pos & mask.neg, 0);
        assert_ne!(mask.pos & 1, 0);
        assert_eq!(mask.neg & 1, 0);
        assert_ne!(mask.neg & (1 << 1), 0);
        assert_ne!(mask.neg & (1 << 2), 0);
        assert_ne!(mask.neg & (1 << 3), 0);
    }
}

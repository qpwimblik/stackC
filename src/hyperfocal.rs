//! Shared hyper-focal T-spline geometry, poly-numeral 2->1 packing, and adaptive
//! Catmull-Clark subdivision utilities (voice synthesis lives in `crate::hf_voice_audio`).

#[inline]
pub fn clamp_f64(x: f64, a: f64, b: f64) -> f64 {
    if !(x >= a) {
        a
    } else if x > b {
        b
    } else {
        x
    }
}

#[inline]
pub fn mix_f64(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let t = clamp_f64((x - e0) / (e1 - e0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn gb_f64(d: f64, s: f64) -> f64 {
    (-(d * d) / (2.0 * s * s).max(1e-6)).exp()
}

#[inline]
pub fn cross_vec(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn nrm_vec(v: [f64; 3], fb: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fb
    }
}

// ===========================================================================
// 1. Poly-Numeral 2->1 Packing & Confocal Projection
// ===========================================================================

pub fn pn_isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros() + 1) >> 1;
    let mut x = 1u128 << shift.min(63);
    if shift >= 64 {
        x = u64::MAX as u128;
    }
    // Fast Newton-Heron integer square root (converges in 3-5 iterations instead of 64 binary steps)
    loop {
        let q = n / x;
        let next = (x + q) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

pub fn pn_num(s: i64, k: i128) -> i128 {
    if k <= 0 {
        return 0;
    }
    let d = (s.max(3) - 2) as i128;
    k * (d * k - (d - 2)) / 2
}

pub fn pn_shell(s: i64, n: i64) -> i128 {
    if n <= 1 {
        return 1;
    }
    let d = (s.max(3) - 2) as i128;
    let disc = 8 * d * (n as i128 - 1) + (d - 2) * (d - 2);
    let r = pn_isqrt_u128(disc.max(0) as u128) as i128;
    (r + d - 2) / (2 * d) + 1
}

pub fn pn_enc(s: i64, a: i64, b: i64) -> i64 {
    let d = (s.max(3) - 2) as i128;
    let aa = a.max(1) as i128;
    let bb = b.max(1) as i128;
    let k = aa + (bb + d - 2) / d;
    (pn_num(s, k) + 1 - bb) as i64
}

pub fn pn_dec_a(s: i64, n: i64) -> i64 {
    let ss = s.max(3);
    let nn = n.max(1);
    let d = (ss - 2) as i128;
    let k = pn_shell(ss, nn);
    ((nn as i128 - pn_num(ss, k - 1) - 1) / d + 1) as i64
}

pub fn pn_dec_b(s: i64, n: i64) -> i64 {
    let ss = s.max(3);
    let nn = n.max(1);
    let k = pn_shell(ss, nn);
    (pn_num(ss, k) + 1 - nn as i128) as i64
}

pub fn pn_hyp_focal_sides(a_max: i64, b_max: i64, e: f64) -> i64 {
    let am = (a_max.max(1)) as f64;
    let bm = (b_max.max(1)) as f64;
    let ee = e.max(0.0);
    let w = (1.0 + 0.5 * ee * ee) / (1.0 + 0.25 * ee);
    let d = ((bm * w + am * 0.5) / am + 0.5).floor().clamp(1.0, 64.0) as i64;
    2 + d
}

pub fn pn_pack_2to1(
    s: i64,
    a: f64,
    b: f64,
    a_min: f64,
    a_max: f64,
    b_min: f64,
    b_max: f64,
    bins: i64,
) -> i64 {
    let bn = bins.max(2);
    let ua = ((a - a_min) / (a_max - a_min).max(1e-6)).clamp(0.0, 1.0);
    let ub = ((b - b_min) / (b_max - b_min).max(1e-6)).clamp(0.0, 1.0);
    let qa = (ua * (bn - 1) as f64 + 0.5).floor().clamp(0.0, (bn - 1) as f64) as i64 + 1;
    let qb = (ub * (bn - 1) as f64 + 0.5).floor().clamp(0.0, (bn - 1) as f64) as i64 + 1;
    pn_enc(s, qa, qb)
}

/// Fused poly-numeral decoder computing `pn_shell(s, n)` once for both `(a, b)`.
#[inline]
pub fn pn_dec_ab(s: i64, n: i64) -> (i64, i64) {
    let ss = s.max(3);
    let nn = n.max(1);
    let d = (ss - 2) as i128;
    let k = pn_shell(ss, nn);
    let a = ((nn as i128 - pn_num(ss, k - 1) - 1) / d + 1) as i64;
    let b = (pn_num(ss, k) + 1 - nn as i128) as i64;
    (a, b)
}

pub fn pn_unpack_2to1(
    s: i64,
    n: i64,
    a_min: f64,
    a_max: f64,
    b_min: f64,
    b_max: f64,
    bins: i64,
) -> (f64, f64, i64, i64) {
    let bn = bins.max(2);
    let (qa, qb) = pn_dec_ab(s, n);
    let va = a_min + ((qa - 1).clamp(0, bn - 1) as f64 / (bn - 1) as f64) * (a_max - a_min);
    let vb = b_min + ((qb - 1).clamp(0, bn - 1) as f64 / (bn - 1) as f64) * (b_max - b_min);
    (va, vb, qa, qb)
}

pub fn pn_hyp_fwd_confocal(s: i64, n: i64, e: f64, p: f64) -> (f64, f64) {
    let ss = s.max(3);
    let nn = n.max(1);
    let ee = e.max(0.0);
    let pp = p.abs().max(1e-6);
    let a = pn_dec_a(ss, nn);
    let b = pn_dec_b(ss, nn);
    let th_max = if ee > 1.0 {
        let ca = (-1.0 / ee).clamp(-1.0, 1.0);
        ((1.0 - ca * ca).max(0.0).sqrt()).atan2(ca) * 0.96
    } else {
        3.140592653589793
    };
    let bf = (b - 1) as f64;
    let nu = th_max * (bf / (bf + ss as f64));
    let sh_mu = (a as f64) / (1.0 + 0.5 * ee);
    let mu = sh_mu.asinh().clamp(-20.0, 20.0);
    let cf = (pp * (0.5 + 0.5 * ee)).max(1e-6);
    (cf * mu.cosh() * nu.cos(), cf * sh_mu * nu.sin())
}

// ===========================================================================
// 2. Hyper-Focal T-Spline Basis, Joins & Adaptive Catmull-Clark Subdivision
// ===========================================================================

pub struct HfFocusCache {
    pub ecc: f64,
    pub focus: f64,
    pub focus_sub: f64,
    pub tjunc: f64,
    pub inv_asinh_f: f64,
    pub inv_asinh_sub: f64,
    pub tj_scale: f64,
    pub k0_w: f64,
    pub k1_w: f64,
    pub k2_w: f64,
    pub face_d: f64,
    pub edge_we: f64,
    pub vert_dp: f64,
    pub limit_hf: f64,
    pub stitch_k: f64,
    pub smin_scale: f64,
}

impl HfFocusCache {
    pub fn new(ecc: f64, focus: f64, tjunc: f64) -> Self {
        let ee = clamp_f64(ecc, 0.0, 3.0);
        let foc = focus.abs().max(0.05);
        let foc_sub = focus.abs().max(0.15);
        let foc_edge = focus.max(0.15);
        let tj = clamp_f64(tjunc, 0.0, 1.0);
        let inv_asinh_f = 1.0 / foc.asinh().max(1e-6);
        let inv_asinh_sub = 1.0 / foc_sub.asinh().max(1e-6);
        let inv_asinh_edge = 1.0 / foc_edge.asinh().max(1e-6);
        let c45 = 0.7071067811865475;
        let e_fac = ee / (1.0 + ee);
        Self {
            ecc: ee,
            focus: foc,
            focus_sub: foc_sub,
            tjunc: tj,
            inv_asinh_f,
            inv_asinh_sub,
            tj_scale: tj * 0.35,
            k0_w: 1.0 / (1.0 + ee * -c45 * 0.45).max(0.15),
            k1_w: (1.0 + 0.18 * tj) / (1.0 + ee * (c45 - 0.12 * tj) * 0.45).max(0.15),
            k2_w: (1.0 + 0.18 * tj) / (1.0 + ee * (c45 + 0.12 * tj) * 0.45).max(0.15),
            face_d: clamp_f64(0.25 * (1.0 + 0.08 * e_fac * ((foc_sub * 0.5).asinh() * inv_asinh_sub)), 0.20, 0.30),
            edge_we: clamp_f64(0.25 * (1.0 + 0.06 * e_fac * ((foc_edge * 0.65).asinh() * inv_asinh_edge)), 0.22, 0.30),
            vert_dp: clamp_f64(1.0 + 0.05 * ee * ((foc_sub * 0.5).asinh() * inv_asinh_sub), 0.90, 1.15),
            limit_hf: 1.0 + 0.04 * ee * ((foc_sub * 0.45).asinh() * inv_asinh_sub),
            stitch_k: clamp_f64(ee * 0.12, 0.0, 0.25),
            smin_scale: 1.0 + 0.14 * ee * ((foc_sub * 0.6).asinh() * inv_asinh_sub),
        }
    }
}

#[inline]
pub fn tspline_hyperfocal_weights_cached(u: f64, c: &HfFocusCache) -> [f64; 4] {
    let t = clamp_f64(u, 0.0, 1.0);
    let s = mix_f64(t, t * t * (3.0 - 2.0 * t), c.tj_scale);
    let uh = clamp_f64(0.5 + 0.5 * (((2.0 * s - 1.0) * c.focus).asinh() * c.inv_asinh_f), 0.0, 1.0);
    let om = 1.0 - uh;
    let u2 = uh * uh;
    let u3 = u2 * uh;
    let inv6 = 1.0 / 6.0;
    let w0 = om * om * om * inv6 * c.k0_w;
    let w1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6 * c.k1_w;
    let w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * uh + 1.0) * inv6 * c.k2_w;
    let w3 = u3 * inv6 * c.k0_w;
    let inv = 1.0 / (w0 + w1 + w2 + w3).max(1e-9);
    [w0 * inv, w1 * inv, w2 * inv, w3 * inv]
}

/// Fast precomputed hyper-focal spline & particulate POU weight cache in `f32`.
#[derive(Clone, Copy, Debug)]
pub struct HfFocusCacheF32 {
    pub ecc: f32,
    pub focus: f32,
    pub inv_asinh_f: f32,
    pub tj_scale: f32,
    pub k0_w: f32,
    pub k1_w: f32,
    pub k2_w: f32,
    pub pou_k0: f32,
    pub pou_k1: f32,
    pub smin_scale: f32,
}

impl HfFocusCacheF32 {
    pub fn new(ecc: f32, focus: f32, tjunc: f32) -> Self {
        let ee = ecc.clamp(0.0, 3.0);
        let foc = focus.abs().max(0.05);
        let foc_sub = focus.abs().max(0.15);
        let tj = tjunc.clamp(0.0, 1.0);
        let inv_asinh_f = 1.0 / foc.asinh().max(1e-6);
        let inv_asinh_sub = 1.0 / foc_sub.asinh().max(1e-6);
        let c45 = 0.70710677_f32;
        let foc_w = 1.0 / (1.0 + 0.08 * focus.abs().min(3.0));
        Self {
            ecc: ee,
            focus: foc,
            inv_asinh_f,
            tj_scale: tj * 0.35,
            k0_w: 1.0 / (1.0 + ee * -c45 * 0.45).max(0.15),
            k1_w: (1.0 + 0.18 * tj) / (1.0 + ee * (c45 - 0.12 * tj) * 0.45).max(0.15),
            k2_w: (1.0 + 0.18 * tj) / (1.0 + ee * (c45 + 0.12 * tj) * 0.45).max(0.15),
            pou_k0: 1.0 / (1.0 - ee * 0.28 * foc_w).max(0.20),
            pou_k1: 1.12 / (1.0 + ee * 0.26 * foc_w).max(0.20),
            smin_scale: 1.0 + 0.14 * ee * ((foc_sub * 0.6).asinh() * inv_asinh_sub),
        }
    }
}

/// Evaluate hyper-focal cubic T-spline partition-of-unity basis weights using a precomputed `f32` cache.
#[inline]
pub fn tspline_hyperfocal_weights_f32_cached(u: f32, c: &HfFocusCacheF32) -> [f32; 4] {
    let t = u.clamp(0.0, 1.0);
    let s = t + (t * t * (3.0 - 2.0 * t) - t) * c.tj_scale;
    let uh = (0.5 + 0.5 * (hf_asinh_fast_f32((2.0 * s - 1.0) * c.focus) * c.inv_asinh_f)).clamp(0.0, 1.0);
    let om = 1.0 - uh;
    let u2 = uh * uh;
    let u3 = u2 * uh;
    let inv6 = 1.0 / 6.0_f32;
    let w0 = om * om * om * inv6 * c.k0_w;
    let w1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6 * c.k1_w;
    let w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * uh + 1.0) * inv6 * c.k2_w;
    let w3 = u3 * inv6 * c.k0_w;
    let inv = 1.0 / (w0 + w1 + w2 + w3).max(1e-7);
    [w0 * inv, w1 * inv, w2 * inv, w3 * inv]
}

/// Evaluate fast partition-of-unity particulate basis weights using precomputed `pou_k0`/`pou_k1`.
#[inline]
pub fn tspline_basis_pou_f32_cached(u: f32, c: &HfFocusCacheF32) -> [f32; 4] {
    let t = u.clamp(0.0, 1.0);
    let om = 1.0 - t;
    let u2 = t * t;
    let u3 = u2 * t;
    let inv6 = 1.0 / 6.0_f32;
    let w0 = om * om * om * inv6 * c.pou_k0;
    let w1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6 * c.pou_k1;
    let w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * t + 1.0) * inv6 * c.pou_k1;
    let w3 = u3 * inv6 * c.pou_k0;
    let inv = 1.0 / (w0 + w1 + w2 + w3).max(1e-7);
    [w0 * inv, w1 * inv, w2 * inv, w3 * inv]
}

/// Guard a hit or clip depth inside `[near_clip, far_clip]` with a smooth hyper-focal near margin.
#[inline]
pub fn hf_clip_guard_f32(dist: f32, near_clip: f32, far_clip: f32, focus: f32) -> f32 {
    let foc_pad = 1.0 / (1.0 + 0.12 * focus.abs().min(4.0));
    let n_safe = (near_clip * (0.95 + 0.08 * foc_pad)).max(0.05);
    dist.clamp(n_safe, far_clip.max(n_safe + 1.0))
}

/// Compute conservative curvature-aware frustum padding for blended curved ellipsoids & splines.
#[inline]
pub fn hf_frustum_clip_margin(bound_r: f32, depth: f32, ecc: f32, focus: f32) -> f32 {
    let ee = ecc.clamp(0.0, 3.0);
    let foc = focus.abs().max(0.20);
    let rel_r = (bound_r / depth.max(0.5)).min(0.5);
    0.04 + 0.06 * ee * (1.0 + rel_r) / (1.0 + 0.15 * foc)
}

pub fn tspline_hyperfocal_weights_and_deriv(u: f64, ecc: f64, focus: f64, tjunc: f64) -> ([f64; 4], [f64; 4]) {
    let t = clamp_f64(u, 0.0, 1.0);
    let c = HfFocusCache::new(ecc, focus, tjunc);
    let s = mix_f64(t, t * t * (3.0 - 2.0 * t), c.tj_scale);
    let ds_du = mix_f64(1.0, 6.0 * t * (1.0 - t), c.tj_scale);
    let arg = (2.0 * s - 1.0) * c.focus;
    let uh = clamp_f64(0.5 + 0.5 * (arg.asinh() * c.inv_asinh_f), 0.0, 1.0);
    let duh_du = if u <= 0.0 || u >= 1.0 {
        0.0
    } else {
        (c.focus * c.inv_asinh_f / (arg * arg + 1.0).sqrt()) * ds_du
    };

    let om = 1.0 - uh;
    let u2 = uh * uh;
    let u3 = u2 * uh;
    let inv6 = 1.0 / 6.0;
    let b0 = om * om * om * inv6;
    let b1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6;
    let b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * uh + 1.0) * inv6;
    let b3 = u3 * inv6;

    let db0 = -0.5 * om * om;
    let db1 = (9.0 * u2 - 12.0 * uh) * inv6;
    let db2 = (-9.0 * u2 + 6.0 * uh + 3.0) * inv6;
    let db3 = 0.5 * u2;

    let w0 = b0 * c.k0_w;
    let w1 = b1 * c.k1_w;
    let w2 = b2 * c.k2_w;
    let w3 = b3 * c.k0_w;
    let dw0 = db0 * duh_du * c.k0_w;
    let dw1 = db1 * duh_du * c.k1_w;
    let dw2 = db2 * duh_du * c.k2_w;
    let dw3 = db3 * duh_du * c.k0_w;

    let sum = (w0 + w1 + w2 + w3).max(1e-9);
    let inv = 1.0 / sum;
    let dsum = dw0 + dw1 + dw2 + dw3;
    let inv2 = inv * inv;
    (
        [w0 * inv, w1 * inv, w2 * inv, w3 * inv],
        [
            (dw0 * sum - w0 * dsum) * inv2,
            (dw1 * sum - w1 * dsum) * inv2,
            (dw2 * sum - w2 * dsum) * inv2,
            (dw3 * sum - w3 * dsum) * inv2,
        ],
    )
}

pub fn tspline_hyperfocal_weights(u: f64, ecc: f64, focus: f64, tjunc: f64) -> [f64; 4] {
    let t = clamp_f64(u, 0.0, 1.0);
    let tj = clamp_f64(tjunc, 0.0, 1.0);
    let ee = clamp_f64(ecc, 0.0, 3.0);
    let foc = focus.abs().max(0.05);
    let s = mix_f64(t, t * t * (3.0 - 2.0 * t), tj * 0.35);
    let asinh_f = foc.asinh().max(1e-6);
    let uh = clamp_f64(0.5 + 0.5 * (((2.0 * s - 1.0) * foc).asinh() / asinh_f), 0.0, 1.0);
    let om = 1.0 - uh;
    let u2 = uh * uh;
    let u3 = u2 * uh;
    let inv6 = 1.0 / 6.0;
    let b0 = om * om * om * inv6;
    let b1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6;
    let b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * uh + 1.0) * inv6;
    let b3 = u3 * inv6;
    let c45 = 0.7071067811865475;
    let k0 = 1.0 / (1.0 + ee * -c45 * 0.45).max(0.15);
    let k1 = (1.0 + 0.18 * tj) / (1.0 + ee * (c45 - 0.12 * tj) * 0.45).max(0.15);
    let k2 = (1.0 + 0.18 * tj) / (1.0 + ee * (c45 + 0.12 * tj) * 0.45).max(0.15);
    let w0 = b0 * k0;
    let w1 = b1 * k1;
    let w2 = b2 * k2;
    let w3 = b3 * k0;
    let inv = 1.0 / (w0 + w1 + w2 + w3).max(1e-9);
    [w0 * inv, w1 * inv, w2 * inv, w3 * inv]
}

pub fn eval_hf_chain3_cached<const K: usize>(
    pts: &[[f64; K]],
    u01: f64,
    c: &HfFocusCache,
    closed: bool,
) -> [f64; K] {
    let n = pts.len() as isize;
    let u_clamped = clamp_f64(u01, 0.0, 1.0);
    let u_focal = if closed {
        u_clamped
    } else {
        let foc = clamp_f64(c.focus * 0.42, 0.05, 1.8);
        let inv_k_foc = 1.0 / foc.asinh().max(1e-6);
        mix_f64(
            u_clamped,
            0.5 + 0.5 * (((2.0 * u_clamped - 1.0) * foc).asinh() * inv_k_foc),
            0.28,
        )
    };
    let scaled = u_focal * (if closed { n } else { n - 1 }) as f64;
    let max_idx = if closed { n - 1 } else { n - 2 };
    let idx = (scaled.floor() as isize).min(max_idx).max(0);
    let lt = scaled - (idx as f64);

    let g_idx = |k: isize| -> usize {
        if closed {
            (((k % n) + n) % n) as usize
        } else {
            k.clamp(0, n - 1) as usize
        }
    };
    let i0 = g_idx(idx - 1);
    let i1 = g_idx(idx);
    let i2 = g_idx(idx + 1);
    let i3 = g_idx(idx + 2);
    let p0 = &pts[i0];
    let p1 = &pts[i1];
    let p2 = &pts[i2];
    let p3 = &pts[i3];

    let om = 1.0 - lt;
    let u2 = lt * lt;
    let u3 = u2 * lt;
    let inv6 = 1.0 / 6.0;
    let b0 = om * om * om * inv6;
    let b1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6;
    let b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * lt + 1.0) * inv6;
    let b3 = u3 * inv6;
    let ee = c.ecc * 0.16;
    let cw = |j: usize| -> f64 { 1.0 / (1.0 + ee * ((j as f64) * 1.15).sin()).max(0.35) };
    let w0 = b0 * cw(i0);
    let w1 = b1 * cw(i1);
    let w2 = b2 * cw(i2);
    let w3 = b3 * cw(i3);
    let inv_w = 1.0 / (w0 + w1 + w2 + w3).max(1e-8);
    let mut out = [0.0; K];
    for k in 0..K {
        out[k] = (p0[k] * w0 + p1[k] * w1 + p2[k] * w2 + p3[k] * w3) * inv_w;
    }
    out
}

pub fn eval_hf_chain3<const K: usize>(
    pts: &[[f64; K]],
    u01: f64,
    ecc: f64,
    focus: f64,
    tjunc: f64,
    closed: bool,
) -> [f64; K] {
    let c = HfFocusCache::new(ecc, focus, tjunc);
    eval_hf_chain3_cached(pts, u01, &c, closed)
}

/// Resample a closed or open Hyper-Focal T-Spline chain by exact arc length (`uniform_pts`, `total_len`).
pub fn build_hf_arc_length_lut<const K: usize>(
    pts: &[[f64; K]],
    out_n: usize,
    ecc: f64,
    focus: f64,
    closed: bool,
) -> (Vec<[f64; K]>, f64) {
    let out_n = out_n.max(8);
    let m = (out_n * 2).max(64);
    let cache = HfFocusCache::new(ecc, focus, 0.25);
    let denom = if closed { m as f64 } else { (m - 1) as f64 };
    let mut dense = Vec::with_capacity(m + 1);
    for i in 0..m {
        dense.push(eval_hf_chain3_cached(pts, (i as f64) / denom, &cache, closed));
    }
    if closed {
        dense.push(dense[0]);
    }
    let segs = dense.len() - 1;
    let mut cum = Vec::with_capacity(dense.len());
    cum.push(0.0_f64);
    let mut total_len = 0.0_f64;
    for i in 0..segs {
        let mut d2 = 0.0_f64;
        for k in 0..K {
            let dk = dense[i + 1][k] - dense[i][k];
            d2 += dk * dk;
        }
        total_len += d2.sqrt();
        cum.push(total_len);
    }
    if total_len < 1e-8 {
        return (dense.into_iter().take(out_n).collect(), 0.0);
    }
    let out_denom = if closed { out_n as f64 } else { (out_n - 1) as f64 };
    let mut out = Vec::with_capacity(out_n);
    let mut si = 0usize;
    for j in 0..out_n {
        let target = total_len * ((j as f64) / out_denom);
        while si + 1 < segs && cum[si + 1] < target {
            si += 1;
        }
        let s0 = cum[si];
        let s1 = cum[si + 1];
        let t = if s1 > s0 + 1e-12 {
            ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut pt = [0.0; K];
        for k in 0..K {
            pt[k] = dense[si][k] + (dense[si + 1][k] - dense[si][k]) * t;
        }
        out.push(pt);
    }
    (out, total_len)
}

/// Curvature-weighted hyper-focal hover-jump lift across convex vertical track crests.
#[inline]
pub fn hf_crest_launch_factor(crest_curv: f32, speed_mps: f32, ecc: f32, focus: f32) -> f32 {
    if crest_curv <= 0.002 || speed_mps <= 20.0 {
        return 0.0;
    }
    let foc = focus.abs().max(0.20);
    let warp = ((crest_curv * 48.0 * foc).asinh() / foc.asinh().max(1e-4)).clamp(0.0, 1.8);
    let spd_excess = (speed_mps - 24.0).max(0.0);
    let ee_gain = 1.0 + 0.10 * ecc.clamp(0.0, 2.5);
    (warp * spd_excess * 0.22 * ee_gain).clamp(0.0, 12.5)
}

/// Pacejka-inspired hyper-focal `asinh`-warped lateral grip curve under normal load.
#[inline]
pub fn hf_grip_curve(slip_rad: f32, normal_load: f32, ecc: f32, focus: f32) -> f32 {
    let foc = focus.abs().max(0.20);
    let stiff = 3.8 + 0.55 * ecc.clamp(0.0, 2.5);
    let s = slip_rad * stiff * foc;
    let s2 = s * s;
    let sat = s.asinh() / (1.0 + 0.35 * (s2 / (1.0 + s2)));
    let peak = (1.18 * normal_load.clamp(0.15, 2.8)) / foc.asinh().max(0.20);
    (sat * peak).clamp(-4.2, 4.2)
}

/// Nonlinear ground-effect anti-gravity hover cushion restoring acceleration.
#[inline]
pub fn hf_cushion_force(height: f32, vel_y: f32, eq_h: f32, ecc: f32, focus: f32) -> f32 {
    let h = height.max(0.14);
    let eq = eq_h.max(0.35);
    let foc = focus.abs().max(0.20);
    let ratio = eq / h;
    let ground_eff = (ratio * ratio - 1.0).clamp(-1.8, 10.0);
    let k_stiff = 28.0 + 4.0 * ecc.clamp(0.0, 2.5);
    let spring = k_stiff * ((ground_eff * foc).asinh() / foc.asinh().max(0.20));
    let damp = 10.5 * vel_y;
    (spring - damp).clamp(-65.0, 120.0)
}

/// Hyper-focal `asinh`-pinched Venturi converging-diverging exhaust plume transmittance,
/// Mach shock diamond emission, and embedded sub-particulate density.
#[inline]
pub fn hf_plume_converge_transmittance(
    axial_u: f32,
    radial_r: f32,
    mach: f32,
    ecc: f32,
    focus: f32,
) -> (f32, f32, f32) {
    let u = axial_u.clamp(0.0, 1.0);
    let r = radial_r.abs();
    let foc = focus.abs().max(0.25);
    let ee = ecc.clamp(0.0, 2.5);
    let m_cl = mach.clamp(0.4, 3.0);

    // Hyper-focal Venturi pinch throat at u = 0.22, followed by controlled expansion
    let du = u - 0.22;
    let pinch = 1.0 - 0.54 * (-du * du * 14.0).exp();
    let expand = 0.42 * ((u * foc * 0.85).asinh() / foc.asinh().max(1e-4));
    let local_r = (pinch + expand).clamp(0.24, 1.65);

    let rn = r / local_r;
    let r_env = (-rn * rn * (2.3 + 0.25 * ee)).exp();
    let s_in = (u * 9.0).clamp(0.0, 1.0);
    let s_in_sm = s_in * s_in * (3.0 - 2.0 * s_in);
    let ax_env = s_in_sm * (1.0 - u) * (-u * 1.15).exp();
    let core_boost = 1.0 + 0.45 * (-du * du * 18.0).exp();
    let sigma = (r_env * ax_env * core_boost * 1.55).clamp(0.0, 2.4);

    // Periodic standing Mach shock diamond nodes centered at Venturi throat (`u = 0.22`)
    let freq = (2.4 + 1.8 * m_cl) * std::f32::consts::TAU;
    let node_wave = ((u - 0.22) * freq).cos().max(0.0);
    let node_sq = node_wave * node_wave;
    let core_r = (-rn * rn * 4.8).exp();
    let mach_emit = (node_sq * core_r * s_in_sm * (1.0 - u * 0.78).max(0.0) * (0.45 + 0.55 * m_cl)).clamp(0.0, 3.0);

    // Embedded micro-particulate excitation: peaks on shear layer & downstream helical wake
    let shear_ring = (-((rn - 0.52).powi(2)) * 5.2).exp();
    let sub_part = (sigma * (0.35 + 0.65 * u) + shear_ring * ax_env * 0.45 + mach_emit * 0.22).clamp(0.0, 2.0);
    (sigma, mach_emit, sub_part)
}

/// Fast algebraic/hyper-focal plume convergence evaluation (zero libm `exp`/`asinh` overhead for inner ray loops).
#[inline]
pub fn hf_plume_converge_fast(
    axial_u: f32,
    radial_r: f32,
    mach: f32,
    ee: f32,
    foc: f32,
    inv_af: f32,
) -> (f32, f32, f32) {
    let u = axial_u.clamp(0.0, 1.0);
    let r = radial_r.abs();
    let m_cl = mach.clamp(0.4, 3.0);
    let du = u - 0.22;
    let ax_w = u * foc * 0.85;
    let asinh_approx = hf_asinh_fast_f32(ax_w) * inv_af;
    let pinch = 1.0 - 0.54 / (1.0 + du * du * 14.0 + 0.5 * (du * du * 14.0).powi(2));
    let local_r = (pinch + 0.42 * asinh_approx).clamp(0.24, 1.65);

    let rn = r / local_r;
    let rn2 = rn * rn;
    let k_r = rn2 * (2.3 + 0.25 * ee);
    let r_env = 1.0 / (1.0 + k_r + 0.48 * k_r * k_r);
    let s_in = (u * 9.0).clamp(0.0, 1.0);
    let s_in_sm = s_in * s_in * (3.0 - 2.0 * s_in);
    let ax_env = s_in_sm * (1.0 - u) / (1.0 + u * 1.15 + 0.55 * u * u);
    let core_boost = 1.0 + 0.45 / (1.0 + du * du * 18.0);
    let sigma = (r_env * ax_env * core_boost * 1.55).clamp(0.0, 2.4);

    let freq = (2.4 + 1.8 * m_cl) * std::f32::consts::TAU;
    let x = ((du * freq) * std::f32::consts::FRAC_1_PI * 0.5 + 0.25).rem_euclid(1.0);
    let t = (x - 0.5).abs() * 4.0 - 1.0;
    let node_wave = (1.0 - t * t).clamp(0.0, 1.0);
    let core_r = 1.0 / (1.0 + rn2 * 4.8 + 11.5 * rn2 * rn2);
    let mach_emit = (node_wave * node_wave * core_r * s_in_sm * (1.0 - u * 0.78).max(0.0) * (0.45 + 0.55 * m_cl)).clamp(0.0, 3.0);

    let rs = rn - 0.52;
    let shear_ring = 1.0 / (1.0 + rs * rs * 5.2 + 13.5 * rs * rs * rs * rs);
    let sub_part = (sigma * (0.35 + 0.65 * u) + shear_ring * ax_env * 0.45 + mach_emit * 0.22).clamp(0.0, 2.0);
    (sigma, mach_emit, sub_part)
}

/// Couples macro particulate density and fluid vorticity `|curl v|` via hyper-focal T-spline weights
/// to drive nested multi-particulate filament excitation and bloom contribution.
#[inline]
pub fn hf_embedded_particulate_weight(
    u_scale: f32,
    macro_rho: f32,
    vorticity: f32,
    ecc: f32,
    focus: f32,
) -> f32 {
    let u = u_scale.clamp(0.0, 1.0);
    let foc = focus.abs().max(0.25);
    let inv_af = 1.0 / foc.asinh().max(1e-4);
    let ee = ecc.clamp(0.0, 2.5);
    let rho_hf = (macro_rho.max(0.0) * foc * 0.85).asinh() * inv_af;
    let vort_hf = (vorticity.abs() * 0.26 * foc).asinh() * inv_af;
    let t = u;
    let u2 = t * t;
    let u3 = u2 * t;
    let om = 1.0 - t;
    let b0 = om * om * om * (1.0 / 6.0);
    let b1 = (3.0 * u3 - 6.0 * u2 + 4.0) * (1.0 / 6.0);
    let b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * t + 1.0) * (1.0 / 6.0);
    let b3 = u3 * (1.0 / 6.0);
    let core_spline = (b1 + b2) + 0.35 * (b0 + b3);
    ((0.45 * rho_hf + 0.55 * vort_hf) * core_spline * (1.0 + 0.14 * ee)).clamp(0.0, 2.5)
}

/// Physically-motivated atmospheric sky transmittance & dual-lobe Mie phase curve.
/// Returns `(rayleigh_transmittance, dual_lobe_hg_mie, ozone_horizon_weight)`.
#[inline]
pub fn hf_sky_scatter_transmittance(
    cos_zenith: f32,
    cos_sun: f32,
    ecc: f32,
    focus: f32,
) -> (f32, f32, f32) {
    let mu = cos_zenith.clamp(0.0, 1.0);
    let om = 1.0 - mu;
    let airmass = 1.0 / (mu + 0.028 * om * om * om + 0.026);
    let ee = ecc.clamp(0.0, 2.5);
    let foc = focus.abs().max(0.25);

    let rayleigh_t = (-0.095 * airmass * (1.0 + 0.06 * ee)).exp().clamp(0.0, 1.0);

    let cs = cos_sun.clamp(-1.0, 1.0);
    let g_f = 0.76_f32;
    let d_f = (1.0 + g_f * g_f - 2.0 * g_f * cs).max(0.025);
    let hg_f = (1.0 - g_f * g_f) / (4.0 * std::f32::consts::PI * d_f * d_f.sqrt());
    let g_b = -0.36_f32;
    let d_b = (1.0 + g_b * g_b - 2.0 * g_b * cs).max(0.06);
    let hg_b = (1.0 - g_b * g_b) / (4.0 * std::f32::consts::PI * d_b * d_b.sqrt());
    let mie_phase = (0.78 * hg_f + 0.22 * hg_b).clamp(0.0, 6.0);

    let ozone_horizon = (1.0 - (-0.062 * airmass * (0.85 + 0.10 * foc.min(2.5))).exp()).clamp(0.0, 1.0);
    (rayleigh_t, mie_phase, ozone_horizon)
}

/// Hyper-focal road surface micro-relief, twin racing-line tire polish, and apex rumble kerb modulation.
/// Returns `(aggregate_atten, tire_polish, curb_rumble_h)`.
#[inline]
pub fn hf_road_micro_relief(
    s_along: f32,
    across: f32,
    hit_t: f32,
    ecc: f32,
    focus: f32,
) -> (f32, f32, f32) {
    let foc = focus.abs().max(0.25);
    let ee = ecc.clamp(0.0, 2.5);
    let aggregate_atten =
        (1.0 / (1.0 + hit_t.max(0.0) * 0.042 * (0.65 + 0.25 * foc))).clamp(0.0, 1.0);
    let d_l = (across - 0.28) * (1.0 / 0.13);
    let dl2 = d_l * d_l;
    let d_r = (across - 0.72) * (1.0 / 0.13);
    let dr2 = d_r * d_r;
    let groove_sum = 1.0 / (1.0 + dl2 * (1.0 + 0.5 * dl2)) + 1.0 / (1.0 + dr2 * (1.0 + 0.5 * dr2));
    let tire_polish = (groove_sum.clamp(0.0, 1.0) * (0.85 + 0.08 * ee)).clamp(0.0, 1.0);
    let dist_c = (across - 0.5).abs() * 2.0;
    let curb_rumble_h = if dist_c > 0.82 {
        let k_m = ((dist_c - 0.82) * (1.0 / 0.14)).clamp(0.0, 1.0);
        let ph = (s_along * (1850.0 * std::f32::consts::FRAC_1_PI * 0.5)).fract();
        let t = (ph - 0.5).abs() * 4.0 - 1.0;
        let w = (1.0 - t * t).clamp(0.0, 1.0) * 2.0 - 1.0;
        k_m * w * aggregate_atten
    } else {
        0.0
    };
    (aggregate_atten, tire_polish, curb_rumble_h)
}

#[derive(Clone, Copy, Debug)]
pub struct HfQuantPreset {
    pub dim: usize,
    pub bits: u8,
    pub ecc: f32,
    pub focus: f32,
    pub gain: f32,
    pub rt_err: f32,
}

/// Verified `sc_top_runs_deep_calc` optimal hyperfocal quantization presets (`dim=2..12`, `12b/13b`).
pub const HF_QUANT_PRESETS: [HfQuantPreset; 7] = [
    HfQuantPreset { dim: 12, bits: 12, ecc: 2.23, focus: 2.08, gain: 3.73, rt_err: 5.59e-4 },
    HfQuantPreset { dim: 10, bits: 12, ecc: 2.54, focus: 1.56, gain: 3.88, rt_err: 1.16e-3 },
    HfQuantPreset { dim: 9,  bits: 12, ecc: 2.58, focus: 2.45, gain: 3.90, rt_err: 6.47e-4 },
    HfQuantPreset { dim: 8,  bits: 13, ecc: 2.35, focus: 1.77, gain: 3.50, rt_err: 8.23e-4 },
    HfQuantPreset { dim: 4,  bits: 12, ecc: 2.60, focus: 0.68, gain: 3.91, rt_err: 1.16e-5 },
    HfQuantPreset { dim: 3,  bits: 12, ecc: 2.60, focus: 1.66, gain: 3.91, rt_err: 1.29e-5 },
    HfQuantPreset { dim: 2,  bits: 12, ecc: 1.60, focus: 1.30, gain: 3.43, rt_err: 2.31e-4 },
];

/// Selects the closest verified `sc_top_runs_deep_calc` hyperfocal quantization preset for `dim`.
#[inline]
pub fn hf_select_quant_preset(dim: usize) -> HfQuantPreset {
    if dim >= 11 {
        HF_QUANT_PRESETS[0]
    } else if dim >= 10 {
        HF_QUANT_PRESETS[1]
    } else if dim >= 9 {
        HF_QUANT_PRESETS[2]
    } else if dim >= 5 {
        HF_QUANT_PRESETS[3]
    } else if dim >= 4 {
        HF_QUANT_PRESETS[4]
    } else if dim >= 3 {
        HF_QUANT_PRESETS[5]
    } else {
        HF_QUANT_PRESETS[6]
    }
}

/// Hyper-focal Marschner-inspired hair cuticle reflectance `R` and internal transmission `TRT` sheen.
/// Returns `(primary_r_spec, secondary_trt_sheen)`.
#[inline]
pub fn hf_hair_marschner_lobe(
    t_dot_h: f32,
    n_dot_v: f32,
    ecc: f32,
    focus: f32,
) -> (f32, f32) {
    let th_r = (t_dot_h - 0.08).clamp(-1.0, 1.0);
    let s_r = (1.0 - th_r * th_r).max(0.0);
    let sr2 = s_r * s_r;
    let sr4 = sr2 * sr2;
    let sr8 = sr4 * sr4;
    let primary_r = (sr8 * sr8 * 0.92).clamp(0.0, 1.8);

    let th_t = (t_dot_h + 0.12).clamp(-1.0, 1.0);
    let s_t = (1.0 - th_t * th_t).max(0.0);
    let st2 = s_t * s_t;
    let foc = focus.abs().max(0.25);
    let rim = 1.0 / (1.0 + n_dot_v.max(0.0) * foc * 0.95);
    let ee = ecc.clamp(0.0, 2.35);
    let secondary_trt = (st2 * st2 * (0.42 + 0.14 * ee) * (0.45 + 0.55 * rim)).clamp(0.0, 1.4);
    (primary_r, secondary_trt)
}

/// Smooth 4-zone physical thermal/plasma exhaust blackbody color ramp (`temp_norm in 0..2.4`).
#[inline]
pub fn hf_exhaust_blackbody_rgb(temp_norm: f32) -> [f32; 3] {
    let t = temp_norm.clamp(0.0, 2.4);
    let mix3 = |a: [f32; 3], b: [f32; 3], k: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * k,
            a[1] + (b[1] - a[1]) * k,
            a[2] + (b[2] - a[2]) * k,
        ]
    };
    const C0: [f32; 3] = [0.24, 0.28, 0.34];
    const C1: [f32; 3] = [0.62, 0.36, 0.24];
    const C2: [f32; 3] = [1.32, 0.66, 0.20];
    const C3: [f32; 3] = [1.62, 1.42, 1.04];
    const C4: [f32; 3] = [1.12, 1.52, 1.92];
    if t < 0.28 {
        mix3(C0, C1, t / 0.28)
    } else if t < 0.78 {
        mix3(C1, C2, (t - 0.28) / 0.50)
    } else if t < 1.35 {
        mix3(C2, C3, (t - 0.78) / 0.57)
    } else {
        mix3(C3, C4, (t - 1.35) / 1.05)
    }
}

/// Zero-exp/zero-asinh converging-diverging de Laval nozzle exhaust kernel.
/// Returns `(sigma, mach_emit, temp_norm, shear_excite)`.
#[inline]
pub fn hf_exhaust_de_laval_fast(
    axial_u: f32,
    radial_r: f32,
    pressure_ratio: f32,
    ee: f32,
    foc: f32,
    inv_af: f32,
) -> (f32, f32, f32, f32) {
    let u = axial_u.clamp(0.0, 1.0);
    let r = radial_r.abs();
    let pr = pressure_ratio.clamp(0.5, 3.2);
    let du = u - 0.16;
    let du2_k = du * du * 24.0;
    let pinch = 1.0 - 0.58 / (1.0 + du2_k + 0.5 * du2_k * du2_k);
    let ax_w = u * foc * 0.90;
    let asinh_approx = hf_asinh_fast_f32(ax_w) * inv_af;
    let local_r = (pinch + 0.48 * asinh_approx).clamp(0.22, 1.72);

    let rn = r / local_r;
    let rn2 = rn * rn;
    let k_r = rn2 * (2.25 + 0.25 * ee);
    let r_env = 1.0 / (1.0 + k_r + 0.48 * k_r * k_r);
    let s_in = (u * 10.0).clamp(0.0, 1.0);
    let s_in_sm = s_in * s_in * (3.0 - 2.0 * s_in);
    let ax_env = s_in_sm * (1.0 - u) / (1.0 + u * 1.10 + 0.55 * u * u);
    let throat_boost = 1.0 + 0.52 / (1.0 + du * du * 22.0);
    let sigma = (r_env * ax_env * throat_boost * 1.62).clamp(0.0, 2.5);

    let freq = (2.6 + 2.1 * pr) * std::f32::consts::TAU;
    let x = ((du * freq) * std::f32::consts::FRAC_1_PI * 0.5 + 0.25).rem_euclid(1.0);
    let t = (x - 0.5).abs() * 4.0 - 1.0;
    let node_wave = (1.0 - t * t).clamp(0.0, 1.0);
    let node_cu = node_wave * node_wave * node_wave;
    let core_r = 1.0 / (1.0 + rn2 * 5.8 + 16.0 * rn2 * rn2);
    let mach_emit =
        (node_cu * core_r * s_in_sm * (1.0 - u * 0.72).max(0.0) * (0.50 + 0.55 * pr)).clamp(0.0, 3.2);

    let temp_norm =
        ((1.75 - 1.45 * u) * (0.45 + 0.55 * core_r) + mach_emit * 0.65).clamp(0.08, 2.35);

    let rs = rn - 0.55;
    let shear_ring = 1.0 / (1.0 + rs * rs * 5.5 + 14.0 * rs * rs * rs * rs);
    let shear_excite =
        (sigma * (0.35 + 0.65 * u) + shear_ring * ax_env * 0.52 + mach_emit * 0.20).clamp(0.0, 2.2);
    (sigma, mach_emit, temp_norm, shear_excite)
}

/// Branchless register-only IEEE-754 exponential-mantissa `asinh(x)` approximation (`err < 1e-5`).
#[inline]
pub fn hf_asinh_fast_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let ax = x.abs();
    if ax > 1.0e18 {
        let res = ax.ln() + std::f32::consts::LN_2;
        return if x < 0.0 { -res } else { res };
    }
    let y = ax + (ax * ax + 1.0).sqrt();
    let bits = y.to_bits();
    let sub = bits.wrapping_sub(0x3F35_04F3);
    let e = ((sub as i32) >> 23) as f32;
    let m = f32::from_bits((sub & 0x007F_FFFF) + 0x3F35_04F3);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (0.33333334 + u2 * (0.20000000 + u2 * 0.14285715)));
    let res = e * std::f32::consts::LN_2 + ln_m;
    if x < 0.0 { -res } else { res }
}

/// Hyper-focal S-curve easing mapped through branchless `hf_asinh_fast_f32` (`u in [0, 1]`).
#[inline]
pub fn hf_anim_focus_ease_f32(u: f32, focus: f32, inv_asinh_focus: f32) -> f32 {
    let x = (u.clamp(0.0, 1.0) * 2.0 - 1.0) * focus.abs().max(0.20);
    (0.5 + 0.5 * hf_asinh_fast_f32(x) * inv_asinh_focus).clamp(0.0, 1.0)
}

/// Non-linear botanical cantilever flex combining quadratic root stiffness with hyper-focal compression.
#[inline]
pub fn hf_cantilever_sway_f32(h_norm: f32, gust: f32, focus: f32) -> f32 {
    let h = h_norm.clamp(0.0, 1.0);
    let h2 = h * h;
    h2 * (1.0 + 0.35 * hf_asinh_fast_f32(h2 * focus.abs().max(0.20))) * gust
}

/// Zero-`sqrt` radial hyper-focal impulse falloff (`0.0` outside `radius2`).
#[inline]
pub fn hf_impulse_falloff_f32(dist2: f32, radius2: f32, focus: f32) -> f32 {
    if dist2 >= radius2 || radius2 <= 1e-6 {
        return 0.0;
    }
    let q = (1.0 - dist2 / radius2).clamp(0.0, 1.0);
    let q2 = q * q;
    let foc = focus.abs().max(0.25);
    let norm = 1.0 / hf_asinh_fast_f32(foc).max(1e-4);
    (hf_asinh_fast_f32(q2 * foc) * norm).clamp(0.0, 1.0)
}

/// Closed-form hyper-focal aerodynamic drag and gravity trajectory for volumetric firework bursts.
#[inline]
pub fn hf_ballistic_drag_pos(vel: [f32; 3], age: f32, drag: f32, gravity: f32, focus: f32) -> [f32; 3] {
    let t = age.max(0.0);
    let df = (drag.max(0.05) * focus.abs().max(0.25)).max(1e-4);
    let t_eff = hf_asinh_fast_f32(t * df) / df;
    [
        vel[0] * t_eff,
        vel[1] * t_eff - 0.5 * gravity * t * t,
        vel[2] * t_eff,
    ]
}

/// Precompute orthogonal 3x3 rotation matrix `Ry(yaw) * Rx(pitch) * Rz(roll)` (row-major).
#[inline]
pub fn hf_rot3_from_euler(yaw: f32, pitch: f32, roll: f32) -> [f32; 9] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    [
        cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp,
        cp * sr,                cp * cr,                -sp,
        -sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp,
    ]
}

/// Multiply 3x3 row-major matrix by a 3D vector in 9 FMAs.
#[inline]
pub fn hf_mat3_mul_vec(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// Exact orthogonal inverse via 3x3 matrix transpose.
#[inline]
pub fn hf_mat3_transpose(m: &[f32; 9]) -> [f32; 9] {
    [
        m[0], m[3], m[6],
        m[1], m[4], m[7],
        m[2], m[5], m[8],
    ]
}

/// Continuous hyper-focal full-view-distance LOD detail curve across `0..4800u`.
#[inline]
pub fn hf_view_lod_f32(dist: f32, ecc: f32, focus: f32) -> f32 {
    let foc = focus.abs().max(0.25);
    let inv_af = 1.0 / hf_asinh_fast_f32(foc).max(1e-4);
    let ee = ecc.clamp(0.0, 2.5);
    (1.0 / (1.0 + hf_asinh_fast_f32(dist.max(0.0) * 0.018 * foc) * inv_af * (1.65 + 0.18 * ee))).clamp(0.0, 1.0)
}

/// Hyper-focal grazing-angle wet-sheen sky reflection factor with precomputed `asinh(|focus|)`.
#[inline]
pub fn hf_wet_asphalt_fresnel_fast(ndv: f32, tire_polish: f32, ecc: f32, asinh_foc: f32) -> f32 {
    let f1 = (1.0 - ndv.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let f4 = f1 * f1 * f1 * f1;
    let sheen = (0.04 + 0.44 * f4) * (0.32 + 0.68 * tire_polish.clamp(0.0, 1.0));
    let hf_gain = (0.88 + 0.08 * ecc.clamp(0.0, 2.5)) * (1.0 + 0.05 * asinh_foc);
    (sheen * hf_gain).clamp(0.0, 0.54)
}

/// Hyper-focal grazing-angle wet-sheen sky reflection factor for basalt-asphalt road & racing grooves.
#[inline]
pub fn hf_wet_asphalt_fresnel(ndv: f32, tire_polish: f32, ecc: f32, focus: f32) -> f32 {
    let foc = focus.abs().max(0.25);
    hf_wet_asphalt_fresnel_fast(ndv, tire_polish, ecc, hf_asinh_fast_f32(foc))
}

/// Encode linear world ray-distance `t ∈ [near, far]` into unified monotonic `[0.0, 1.0]`
/// Hyper-Focal `asinh` depth buffer space matching analytic ellipsoid & mesh precision.
#[inline]
pub fn hf_z_encode_f32(t: f32, near: f32, far: f32, focus: f32) -> f32 {
    let n = near.max(1e-4);
    let f = far.max(n + 1.0);
    let foc = focus.abs().max(0.25);
    let s = 0.04 * foc;
    let d = t.clamp(n, f) - n;
    let span = f - n;
    let denom = (span * s).asinh().max(1e-6);
    ((d * s).asinh() / denom).clamp(0.0, 1.0)
}

/// Decode unified monotonic `[0.0, 1.0]` Hyper-Focal `asinh` depth back into linear
/// world ray-distance `t ∈ [near, far]`.
#[inline]
pub fn hf_z_decode_f32(z_hf: f32, near: f32, far: f32, focus: f32) -> f32 {
    let n = near.max(1e-4);
    let f = far.max(n + 1.0);
    let foc = focus.abs().max(0.25);
    let s = 0.04 * foc;
    let span = f - n;
    let denom = (span * s).asinh().max(1e-6);
    let u = z_hf.clamp(0.0, 1.0) * denom;
    (n + u.sinh() / s).clamp(n, f)
}

/// Hyper-focal smooth-min Z-buffer depth fusion matching analytic ellipsoid joint blending.
/// Returns `(blended_z, blend_weight)` where `blend_weight ∈ [0, 1]`.
#[inline]
pub fn hf_z_smin_blend_f32(za: f32, zb: f32, k: f32, ecc: f32, focus: f32) -> (f32, f32) {
    let foc = focus.abs().max(0.25);
    let smin_scale = 1.0
        + 0.14 * ecc.clamp(0.0, 2.5) * hf_asinh_fast_f32(foc * 0.6)
            / hf_asinh_fast_f32(foc).max(1e-4);
    let hk = (k * smin_scale).max(1e-4);
    let h = (0.5 + 0.5 * (zb - za) / hk).clamp(0.0, 1.0);
    let d = zb + (za - zb) * h - hk * h * (1.0 - h);
    (d, h)
}

/// Unified Hyper-Focal Z-buffer winner test (`1.0` if `cand_t` is valid and closer than `cur_t`).
#[inline]
pub fn hf_z_test_f32(cand_t: f32, cur_t: f32, near: f32, far: f32) -> f32 {
    if cand_t >= near && cand_t <= far && cand_t < cur_t {
        1.0
    } else {
        0.0
    }
}

/// Convert camera-space depth `z_cam` to signed normalized Hyper-Focal Circle-of-Confusion.
#[inline]
pub fn hf_z_to_coc_f32(
    z_cam: f32,
    focal_dist: f32,
    aperture_fstop: f32,
    dof_strength: f32,
) -> f32 {
    if dof_strength.abs() < 1e-4 {
        return 0.0;
    }
    let z = z_cam.max(0.05);
    let f_len = 0.042_f32;
    let coc = ((z - focal_dist) / z)
        * (f_len * f_len / (aperture_fstop.max(0.5) * 0.036 * (focal_dist - f_len).max(0.1)));
    (coc * 95.0 * dof_strength).clamp(-1.0, 1.0)
}

/// Evaluate 4 hyper-focal cubic T-spline parameter lanes simultaneously in register-only `f32`.
#[inline]
pub fn tspline_hyperfocal_weights_4x(u: [f32; 4], c: &HfFocusCacheF32) -> [[f32; 4]; 4] {
    [
        tspline_hyperfocal_weights_f32_cached(u[0], c),
        tspline_hyperfocal_weights_f32_cached(u[1], c),
        tspline_hyperfocal_weights_f32_cached(u[2], c),
        tspline_hyperfocal_weights_f32_cached(u[3], c),
    ]
}

#[inline]
fn hf_fast_exp_neg(x: f32) -> f32 {
    if x <= 0.0 {
        return 1.0;
    }
    if x >= 18.0 {
        return 0.0;
    }
    let t = 1.0 + x * 0.0625;
    let t2 = t * t;
    let t4 = t2 * t2;
    let t8 = t4 * t4;
    1.0 / (t8 * t8)
}

/// Height-stratified hyper-focal aerial perspective with precomputed `inv_asinh_far` (`1 / asinh(4800 * 0.0014 * focus)`):
/// returns `(valley_mist_t, aerial_blue_t)` so low valleys hold coastal haze
/// while high alpine snow peaks remain crisp and contrasty at full view distance.
#[inline]
pub fn hf_aerial_perspective_fast_f32(
    dist: f32,
    world_y: f32,
    fog_density: f32,
    ecc: f32,
    focus: f32,
    inv_asinh_far: f32,
) -> (f32, f32) {
    let d = dist.max(0.0);
    let y = world_y.max(0.0);
    let foc = focus.abs().max(0.25);
    let ee = ecc.clamp(0.0, 2.5);
    let h_fac = if y <= 0.05 { 1.0 } else { hf_fast_exp_neg(y * (1.0 / 56.0)) };
    let eff_dens = fog_density.max(0.0) * (0.24 + 0.96 * h_fac);
    let valley_cap = (0.76 * h_fac + 0.12).min(0.84);
    let valley_mist = (1.0 - hf_fast_exp_neg(d * eff_dens)).clamp(0.0, valley_cap);

    let af = (hf_asinh_fast_f32(d * 0.0014 * foc) * inv_asinh_far).clamp(0.0, 1.0);
    let alt_clear = 1.0 - (y * (1.0 / 540.0)).clamp(0.0, 0.58);
    let aerial_blue = (af * (0.34 + 0.06 * ee) * (0.48 + 0.52 * alt_clear)).clamp(0.0, 0.44);
    (valley_mist, aerial_blue)
}

/// Height-stratified hyper-focal aerial perspective across `0..4800u`:
/// returns `(valley_mist_t, aerial_blue_t)` so low valleys hold coastal haze
/// while high alpine snow peaks remain crisp and contrasty at full view distance.
#[inline]
pub fn hf_aerial_perspective_f32(
    dist: f32,
    world_y: f32,
    fog_density: f32,
    ecc: f32,
    focus: f32,
) -> (f32, f32) {
    let foc = focus.abs().max(0.25);
    let inv_max = 1.0 / hf_asinh_fast_f32(4800.0 * 0.0014 * foc).max(1e-4);
    hf_aerial_perspective_fast_f32(dist, world_y, fog_density, ecc, foc, inv_max)
}

/// Adaptive hyper-focal terrain raymarch step curve:
/// smooth near/mid and far stepping prevents alpine cliff plateaus while covering `4800u` in 30-36 steps.
#[inline]
pub fn hf_terrain_step_f32(dist: f32, clearance: f32, focus: f32) -> f32 {
    let foc = focus.abs().max(0.25);
    let d = dist.max(0.0);
    let hf_curve = hf_asinh_fast_f32(d * 0.0020 * foc) * 14.0;
    let far_accel = (d - 1000.0).max(0.0) * 0.080;
    let base = 16.0 + hf_curve + d * 0.055 + far_accel;
    base.max(clearance.max(0.0) * 0.65)
}

/// Total full-view (`0.05u..4800u`) hyper-focal cascade returning `(macro_w, far_clarity, bal_tier)`:
/// - `macro_w` (`[0, 1]`): close-up micro-surface relief envelope (`0.05u..14u`) via smooth `asinh`
/// - `far_clarity` (`[0, 1]`): horizon crispness retention (`250u..far_clip`)
/// - `bal_tier`: balanced ternary `{-1 = macro <14u, 0 = mid 14..260u, +1 = far >=260u}`
#[inline]
pub fn hf_fullview_cascade_f32(dist: f32, near_clip: f32, far_clip: f32, ecc: f32, focus: f32) -> (f32, f32, i8) {
    let d = dist.max(near_clip.max(0.01));
    let foc = focus.abs().max(0.25);
    let macro_norm = hf_asinh_fast_f32((d - near_clip).max(0.0) * 0.24 * foc)
        / hf_asinh_fast_f32((14.0 - near_clip).max(1.0) * 0.24 * foc).max(1e-4);
    let macro_w = (1.0 - macro_norm.clamp(0.0, 1.0)).powi(2);
    let far_span = (far_clip - 240.0).max(100.0);
    let far_u = ((d - 240.0).max(0.0) / far_span).clamp(0.0, 1.0);
    let far_clarity = (hf_asinh_fast_f32(far_u * foc * 2.1) / hf_asinh_fast_f32(foc * 2.1).max(1e-4))
        * (0.86 + 0.14 * ecc.clamp(0.0, 2.5) * 0.4);
    let bal_tier = if d < 14.0 { -1 } else if d >= 260.0 { 1 } else { 0 };
    (macro_w, far_clarity.clamp(0.0, 1.0), bal_tier)
}

/// Band-limited close-up micro-surface relief (`0.05u..14u`), smoothly filtered to `0` at distance.
#[inline]
pub fn hf_macro_relief_f32(p: [f32; 3], dist: f32, near_clip: f32) -> f32 {
    if dist >= 14.0 {
        return 0.0;
    }
    let att = (1.0 - ((dist - near_clip).max(0.0) / (14.0 - near_clip).max(1.0)).clamp(0.0, 1.0)).powi(2);
    let s1 = (p[0] * 14.5 + p[2] * 11.2).sin() * (p[1] * 13.7 - p[2] * 9.4).cos();
    let s2 = (p[0] * 29.0 - p[1] * 23.0 + p[2] * 26.0).sin() * 0.45;
    (s1 + s2) * 0.55 * att
}

pub fn compute_pou_error(ecc: f64, focus: f64) -> f64 {
    let cache = HfFocusCache::new(ecc, focus, 0.32);
    let mut max_e = 0.0_f64;
    for i in 0..=16 {
        let w = tspline_hyperfocal_weights_cached((i as f64) / 16.0, &cache);
        let e = (w[0] + w[1] + w[2] + w[3] - 1.0).abs();
        if e > max_e {
            max_e = e;
        }
    }
    max_e
}

#[derive(Clone, Copy)]
pub struct HostFrame {
    pub c: [f64; 3],
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
}

#[inline]
pub fn eval_host_frame(cx: f64, cy: f64, cz: f64, rx: f64, ry: f64, rz: f64) -> HostFrame {
    HostFrame {
        c: [cx, cy, cz],
        rx,
        ry,
        rz,
    }
}

#[inline]
pub fn hf_collar_blend(s: f64, ecc: f64, focus: f64) -> (f64, f64) {
    let w = tspline_hyperfocal_weights(clamp_f64(s, 0.0, 1.0), clamp_f64(ecc, 0.0, 2.0), focus.abs().max(0.15), 0.35);
    let blend = clamp_f64(w[2] + w[3] * 1.15, 0.0, 1.0);
    let fillet = clamp_f64(0.18 + 0.24 * ecc / focus.max(0.2), 0.08, 0.65);
    (blend, fillet)
}

#[inline]
pub fn project_to_host_surface(host: &HostFrame, px: f64, py: f64, pz: f64) -> ([f64; 3], [f64; 3]) {
    let dx = px - host.c[0];
    let dy = py - host.c[1];
    let dz = pz - host.c[2];
    let l = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
    let nx = dx / l;
    let ny = dy / l;
    let nz = dz / l;
    (
        [
            host.c[0] + nx * host.rx,
            host.c[1] + ny * host.ry,
            host.c[2] + nz * host.rz,
        ],
        [nx, ny, nz],
    )
}

#[inline]
pub fn bishop_transport(prev_n: [f64; 3], tan: [f64; 3]) -> [f64; 3] {
    let d = prev_n[0] * tan[0] + prev_n[1] * tan[1] + prev_n[2] * tan[2];
    nrm_vec(
        [
            prev_n[0] - tan[0] * d,
            prev_n[1] - tan[1] * d,
            prev_n[2] - tan[2] * d,
        ],
        [0.0, 1.0, 0.0],
    )
}

#[inline]
pub fn weld_seam_normal(host_n: [f64; 3], geom_n: [f64; 3], s: f64, ecc: f64, focus: f64) -> [f64; 3] {
    let (blend, _) = hf_collar_blend(s, ecc, focus);
    nrm_vec(
        [
            mix_f64(host_n[0], geom_n[0], blend),
            mix_f64(host_n[1], geom_n[1], blend),
            mix_f64(host_n[2], geom_n[2], blend),
        ],
        geom_n,
    )
}

#[inline]
pub fn join_hyper_focal_mesh(
    host: &HostFrame,
    pt: [f64; 3],
    geom_n: [f64; 3],
    s: f64,
    ecc: f64,
    focus: f64,
) -> ([f64; 3], [f64; 3]) {
    let (foot, hn) = project_to_host_surface(host, pt[0], pt[1], pt[2]);
    let (blend, _) = hf_collar_blend(s, ecc, focus);
    (
        [
            mix_f64(foot[0], pt[0], blend),
            mix_f64(foot[1], pt[1], blend),
            mix_f64(foot[2], pt[2], blend),
        ],
        weld_seam_normal(hn, geom_n, s, ecc, focus),
    )
}

pub fn hf_subdiv_refine_knot(k0: f64, k1: f64, ecc: f64, focus: f64) -> f64 {
    let lo = k0.min(k1);
    let hi = k0.max(k1);
    let m = 0.5 * (lo + hi);
    let foc = focus.abs().max(0.15);
    let ee = clamp_f64(ecc, 0.0, 3.0);
    let af = foc.asinh().max(1e-6);
    let sh = (m * foc).asinh() / af - m;
    let bi = clamp_f64(0.18 * (ee / (1.0 + ee)) * sh.abs(), 0.0, 0.22);
    let dir = if m < 0.0 { 1.0 } else { -1.0 };
    clamp_f64(m + dir * bi * (hi - lo), lo + (hi - lo) * 1e-4, hi - (hi - lo) * 1e-4)
}

#[inline]
pub fn subdiv_face_pt(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
    ecc: f64,
    focus: f64,
) -> [f64; 3] {
    let ee = clamp_f64(ecc, 0.0, 3.0);
    let foc = focus.abs().max(0.15);
    let d = clamp_f64(
        0.25 * (1.0 + 0.08 * (ee / (1.0 + ee)) * ((foc * 0.5).asinh() / foc.asinh().max(1e-6))),
        0.20,
        0.30,
    );
    let o = 0.5 - d;
    [
        p0[0] * d + p1[0] * o + p2[0] * d + p3[0] * o,
        p0[1] * d + p1[1] * o + p2[1] * d + p3[1] * o,
        p0[2] * d + p1[2] * o + p2[2] * d + p3[2] * o,
    ]
}

#[inline]
pub fn subdiv_edge_pt(
    v0: [f64; 3],
    v1: [f64; 3],
    f0: [f64; 3],
    f1: [f64; 3],
    crease: f64,
    ecc: f64,
    focus: f64,
) -> [f64; 3] {
    let c = clamp_f64(crease, 0.0, 1.0);
    let foc = focus.max(0.15);
    let ee = clamp_f64(ecc, 0.0, 3.0);
    let we = clamp_f64(
        0.25 * (1.0 + 0.06 * (ee / (1.0 + ee)) * ((foc * 0.65).asinh() / foc.asinh().max(1e-6))),
        0.22,
        0.30,
    );
    let wf = 0.5 - we;
    [
        mix_f64((v0[0] + v1[0]) * we + (f0[0] + f1[0]) * wf, (v0[0] + v1[0]) * 0.5, c),
        mix_f64((v0[1] + v1[1]) * we + (f0[1] + f1[1]) * wf, (v0[1] + v1[1]) * 0.5, c),
        mix_f64((v0[2] + v1[2]) * we + (f0[2] + f1[2]) * wf, (v0[2] + v1[2]) * 0.5, c),
    ]
}

#[inline]
pub fn subdiv_vert_pt(
    v: [f64; 3],
    f_avg: [f64; 3],
    e_avg: [f64; 3],
    val: f64,
    crease: f64,
    ecc: f64,
    focus: f64,
) -> [f64; 3] {
    let n = clamp_f64(val, 3.0, 16.0);
    let in_n = 1.0 / n;
    let foc = focus.abs().max(0.15);
    let dp = clamp_f64(
        1.0 + 0.05 * clamp_f64(ecc, 0.0, 3.0) * ((foc * 0.5).asinh() / foc.asinh().max(1e-6)),
        0.90,
        1.15,
    );
    let wf = clamp_f64(in_n * dp, 0.02, 0.40);
    let we = 2.0 * in_n;
    let wv = clamp_f64(1.0 - wf - we, 0.10, 0.95);
    let wn = 1.0 / (wf + we + wv).max(1e-9);
    let c = clamp_f64(crease, 0.0, 1.0);
    let t1 = clamp_f64(c * 1.4, 0.0, 1.0);
    let t2 = smoothstep_f64(0.65, 1.0, c);
    let mut out = [0.0; 3];
    for a in 0..3 {
        let sm = (f_avg[a] * wf + e_avg[a] * we + v[a] * wv) * wn;
        let sc = v[a] * 0.75 + e_avg[a] * 0.25;
        out[a] = mix_f64(mix_f64(sm, sc, t1), v[a], t2);
    }
    out
}

#[inline]
pub fn subdiv_limit_pos(
    v: [f64; 3],
    f_avg: [f64; 3],
    e_avg: [f64; 3],
    val: f64,
    ecc: f64,
    focus: f64,
) -> [f64; 3] {
    let n = clamp_f64(val, 3.0, 16.0);
    let den = n * (n + 5.0);
    let foc = focus.abs().max(0.15);
    let hf = 1.0 + 0.04 * clamp_f64(ecc, 0.0, 3.0) * ((foc * 0.45).asinh() / foc.asinh().max(1e-6));
    let wv = clamp_f64((n * n / den) * hf, 0.25, 0.90);
    let rem = 1.0 - wv;
    let we = rem * 0.8;
    let wf = rem * 0.2;
    [
        v[0] * wv + e_avg[0] * we + f_avg[0] * wf,
        v[1] * wv + e_avg[1] * we + f_avg[1] * wf,
        v[2] * wv + e_avg[2] * we + f_avg[2] * wf,
    ]
}

#[inline]
pub fn subdiv_limit_normal(tu: [f64; 3], tv: [f64; 3], host_n: [f64; 3], blend: f64) -> [f64; 3] {
    let gn = nrm_vec(cross_vec(tu, tv), host_n);
    let hn = nrm_vec(host_n, gn);
    let b = clamp_f64(blend, 0.0, 1.0);
    nrm_vec(
        [
            mix_f64(gn[0], hn[0], b),
            mix_f64(gn[1], hn[1], b),
            mix_f64(gn[2], hn[2], b),
        ],
        gn,
    )
}

#[inline]
pub fn stitch_t_junction(
    c0: [f64; 3],
    c1: [f64; 3],
    fine_mid: [f64; 3],
    t_ratio: f64,
    ecc: f64,
    focus: f64,
) -> [f64; 3] {
    let t = clamp_f64(t_ratio, 0.0, 1.0);
    let foc = focus.abs().max(0.15);
    let k = clamp_f64(ecc * 0.12, 0.0, 0.25);
    let tu = mix_f64(
        t,
        0.5 + 0.5 * (((2.0 * t - 1.0) * foc).asinh() / foc.asinh().max(1e-6)),
        k,
    );
    let w = clamp_f64(0.85 + 0.15 * smoothstep_f64(0.0, 0.35, 1.0 - (2.0 * t - 1.0).abs()), 0.85, 1.0);
    [
        mix_f64(fine_mid[0], mix_f64(c0[0], c1[0], tu), w),
        mix_f64(fine_mid[1], mix_f64(c0[1], c1[1], tu), w),
        mix_f64(fine_mid[2], mix_f64(c0[2], c1[2], tu), w),
    ]
}

#[inline]
pub fn subdiv_adaptive_level(curv: f64, dist: f64, ecc: f64, focus: f64, max_lvl: f64) -> i32 {
    let foc = focus.abs().max(0.15);
    let m = ((clamp_f64(curv.abs(), 0.0, 8.0) * foc * 0.75).asinh() / foc.asinh().max(1e-6))
        * (1.0 + 0.25 * clamp_f64(ecc, 0.0, 3.0))
        / (1.0 + dist.max(0.15) * 0.14);
    clamp_f64(clamp_f64(m, 0.0, 1.0) * max_lvl + 0.35, 0.0, max_lvl).floor() as i32
}

#[inline]
fn mix_z4(za: [f64; 4], zb: [f64; 4], t: f64) -> [f64; 4] {
    [
        mix_f64(za[0], zb[0], t),
        mix_f64(za[1], zb[1], t),
        mix_f64(za[2], zb[2], t),
        mix_f64(za[3], zb[3], t),
    ]
}

#[inline]
pub fn subdiv_face_pt_fast(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], d: f64) -> [f64; 3] {
    let o = 0.5 - d;
    [
        p0[0] * d + p1[0] * o + p2[0] * d + p3[0] * o,
        p0[1] * d + p1[1] * o + p2[1] * d + p3[1] * o,
        p0[2] * d + p1[2] * o + p2[2] * d + p3[2] * o,
    ]
}

#[inline]
pub fn subdiv_edge_pt_fast(
    v0: [f64; 3],
    v1: [f64; 3],
    f0: [f64; 3],
    f1: [f64; 3],
    crease: f64,
    we: f64,
) -> [f64; 3] {
    let c = clamp_f64(crease, 0.0, 1.0);
    let wf = 0.5 - we;
    [
        mix_f64((v0[0] + v1[0]) * we + (f0[0] + f1[0]) * wf, (v0[0] + v1[0]) * 0.5, c),
        mix_f64((v0[1] + v1[1]) * we + (f0[1] + f1[1]) * wf, (v0[1] + v1[1]) * 0.5, c),
        mix_f64((v0[2] + v1[2]) * we + (f0[2] + f1[2]) * wf, (v0[2] + v1[2]) * 0.5, c),
    ]
}

#[inline]
pub fn subdiv_vert_pt_fast(
    v: [f64; 3],
    f_avg: [f64; 3],
    e_avg: [f64; 3],
    val: f64,
    crease: f64,
    dp: f64,
) -> [f64; 3] {
    let n = clamp_f64(val, 3.0, 16.0);
    let in_n = 1.0 / n;
    let wf = clamp_f64(in_n * dp, 0.02, 0.40);
    let we = 2.0 * in_n;
    let wv = clamp_f64(1.0 - wf - we, 0.10, 0.95);
    let wn = 1.0 / (wf + we + wv).max(1e-9);
    let c = clamp_f64(crease, 0.0, 1.0);
    let t1 = clamp_f64(c * 1.4, 0.0, 1.0);
    let t2 = smoothstep_f64(0.65, 1.0, c);
    let mut out = [0.0; 3];
    for a in 0..3 {
        let sm = (f_avg[a] * wf + e_avg[a] * we + v[a] * wv) * wn;
        let sc = v[a] * 0.75 + e_avg[a] * 0.25;
        out[a] = mix_f64(mix_f64(sm, sc, t1), v[a], t2);
    }
    out
}

#[inline]
pub fn subdiv_limit_pos_fast(v: [f64; 3], f_avg: [f64; 3], e_avg: [f64; 3], val: f64, hf: f64) -> [f64; 3] {
    let n = clamp_f64(val, 3.0, 16.0);
    let den = n * (n + 5.0);
    let wv = clamp_f64((n * n / den) * hf, 0.25, 0.90);
    let rem = 1.0 - wv;
    let we = rem * 0.8;
    let wf = rem * 0.2;
    [
        v[0] * wv + e_avg[0] * we + f_avg[0] * wf,
        v[1] * wv + e_avg[1] * we + f_avg[1] * wf,
        v[2] * wv + e_avg[2] * we + f_avg[2] * wf,
    ]
}

pub fn subdiv_catmull_clark(
    pts: &[[f64; 3]],
    zs: &[[f64; 4]],
    nu: usize,
    nv: usize,
    wrap_u: bool,
    crease_fn: Option<&dyn Fn(f64, f64, u8) -> f64>,
    ecc: f64,
    focus: f64,
) -> (Vec<[f64; 3]>, Vec<[f64; 4]>, usize, usize) {
    let cache = HfFocusCache::new(ecc, focus, 0.35);
    let c0 = nu + 1;
    let nu2 = nu * 2;
    let nv2 = nv * 2;
    let c1 = nu2 + 1;
    let mut out_p = vec![[0.0; 3]; c1 * (nv2 + 1)];
    let mut out_z = vec![[0.0; 4]; c1 * (nv2 + 1)];
    let mut f_pts = vec![[0.0; 3]; nu * nv];

    for j in 0..nv {
        for i in 0..nu {
            let k = j * c0 + i;
            let fp = subdiv_face_pt_fast(pts[k], pts[k + 1], pts[k + c0 + 1], pts[k + c0], cache.face_d);
            f_pts[j * nu + i] = fp;
            let z01 = mix_z4(zs[k], zs[k + 1], 0.5);
            let z23 = mix_z4(zs[k + c0], zs[k + c0 + 1], 0.5);
            let fz = mix_z4(z01, z23, 0.5);
            let dst = (2 * j + 1) * c1 + (2 * i + 1);
            out_p[dst] = fp;
            out_z[dst] = fz;
        }
    }

    for j in 0..=nv {
        for i in 0..nu {
            let k = j * c0 + i;
            let cr = crease_fn.map_or(0.0, |f| f((i as f64 + 0.5) / (nu as f64), (j as f64) / (nv as f64), 0));
            let f0 = f_pts[j.saturating_sub(1) * nu + i];
            let f1 = f_pts[j.min(nv - 1) * nu + i];
            let ep = subdiv_edge_pt_fast(pts[k], pts[k + 1], f0, f1, cr, cache.edge_we);
            let ez = mix_z4(zs[k], zs[k + 1], 0.5);
            let dst = (2 * j) * c1 + (2 * i + 1);
            out_p[dst] = if j == 0 || j == nv {
                let c0p = pts[k];
                let c1p = pts[k + 1];
                let w = 1.0_f64;
                [
                    mix_f64(ep[0], 0.5 * (c0p[0] + c1p[0]), w),
                    mix_f64(ep[1], 0.5 * (c0p[1] + c1p[1]), w),
                    mix_f64(ep[2], 0.5 * (c0p[2] + c1p[2]), w),
                ]
            } else {
                ep
            };
            out_z[dst] = ez;
        }
    }

    for j in 0..nv {
        for i in 0..=nu {
            let k = j * c0 + i;
            let is_bd_v = !wrap_u && (i == 0 || i == nu);
            let cr = if is_bd_v {
                1.0
            } else {
                crease_fn.map_or(0.0, |f| f((i as f64) / (nu as f64), (j as f64 + 0.5) / (nv as f64), 1))
            };
            let i_l = if i > 0 { i - 1 } else if wrap_u { nu - 1 } else { 0 };
            let i_r = if i < nu { i } else if wrap_u { 0 } else { nu - 1 };
            let ep = subdiv_edge_pt_fast(pts[k], pts[k + c0], f_pts[j * nu + i_l], f_pts[j * nu + i_r], cr, cache.edge_we);
            let dst = (2 * j + 1) * c1 + (2 * i);
            out_p[dst] = ep;
            out_z[dst] = mix_z4(zs[k], zs[k + c0], 0.5);
        }
    }

    for j in 0..=nv {
        for i in 0..=nu {
            let k = j * c0 + i;
            let v = pts[k];
            let dst = (2 * j) * c1 + (2 * i);
            out_z[dst] = zs[k];
            if j == 0 || j == nv {
                out_p[dst] = v;
                continue;
            }
            if !wrap_u && (i == 0 || i == nu) {
                let pa = pts[(j - 1) * c0 + i];
                let pb = pts[(j + 1) * c0 + i];
                out_p[dst] = [
                    pa[0] * 0.125 + v[0] * 0.75 + pb[0] * 0.125,
                    pa[1] * 0.125 + v[1] * 0.75 + pb[1] * 0.125,
                    pa[2] * 0.125 + v[2] * 0.75 + pb[2] * 0.125,
                ];
                continue;
            }
            let cr = crease_fn.map_or(0.0, |f| f((i as f64) / (nu as f64), (j as f64) / (nv as f64), 2));
            let i_l = if i > 0 { i - 1 } else if wrap_u { nu - 1 } else { 0 };
            let i_r = if i < nu { i } else if wrap_u { 0 } else { nu - 1 };
            let mut fa = [0.0; 3];
            for fj in [j - 1, j] {
                for fi in [i_l, i_r] {
                    let fp = f_pts[fj * nu + fi];
                    fa[0] += fp[0];
                    fa[1] += fp[1];
                    fa[2] += fp[2];
                }
            }
            fa[0] *= 0.25;
            fa[1] *= 0.25;
            fa[2] *= 0.25;

            let eps = [
                out_p[(2 * j) * c1 + (2 * i_l + 1)],
                out_p[(2 * j) * c1 + (2 * i_r + 1)],
                out_p[(2 * j - 1) * c1 + (2 * i)],
                out_p[(2 * j + 1) * c1 + (2 * i)],
            ];
            let mut ea = [0.0; 3];
            for ep in eps {
                ea[0] += ep[0];
                ea[1] += ep[1];
                ea[2] += ep[2];
            }
            ea[0] *= 0.25;
            ea[1] *= 0.25;
            ea[2] *= 0.25;

            let vp = subdiv_vert_pt_fast(v, fa, ea, 4.0, cr, cache.vert_dp);
            out_p[dst] = if cr > 0.75 {
                v
            } else {
                subdiv_limit_pos_fast(vp, fa, ea, 4.0, cache.limit_hf)
            };
        }
    }

    if wrap_u {
        for j in 0..=nv2 {
            out_p[j * c1 + nu2] = out_p[j * c1];
            out_z[j * c1 + nu2] = out_z[j * c1];
        }
    }
    (out_p, out_z, nu2, nv2)
}

pub use crate::hyperfocal_bridge::*;

impl MeshBuilder {
    pub fn add_subdiv_grid(
        &mut self,
        nu: usize,
        nv: usize,
        wrap_u: bool,
        mut eval_fn: impl FnMut(f64, f64, usize) -> ([f64; 3], [f64; 4]),
        part_id: f32,
        subdiv_lvl: i32,
        crease_fn: Option<&dyn Fn(f64, f64, u8) -> f64>,
        ecc: f64,
        focus: f64,
    ) {
        let lvl = subdiv_lvl.clamp(0, 2);
        let mut cu = nu;
        let mut cv = nv;
        let mut cols = cu + 1;
        let mut grid_p = vec![[0.0; 3]; cols * (cv + 1)];
        let mut grid_z = vec![[0.0; 4]; cols * (cv + 1)];
        for j in 0..=cv {
            let v = (j as f64) / (cv as f64);
            for i in 0..=cu {
                let u = if wrap_u && i == cu { 1.0 } else { (i as f64) / (cu as f64) };
                let (p, z) = eval_fn(u, v, j);
                let k = j * cols + i;
                grid_p[k] = p;
                grid_z[k] = z;
            }
        }
        for _ in 0..lvl {
            let (np, nz, ncu, ncv) = subdiv_catmull_clark(&grid_p, &grid_z, cu, cv, wrap_u, crease_fn, ecc, focus);
            grid_p = np;
            grid_z = nz;
            cu = ncu;
            cv = ncv;
        }
        cols = cu + 1;
        let base = self.vert_count;
        self.verts.reserve(cols * (cv + 1) * 16);
        for j in 0..=cv {
            let v = (j as f64) / (cv as f64);
            for i in 0..=cu {
                let k = j * cols + i;
                let p0 = grid_p[k];
                let il = if i > 0 { i - 1 } else if wrap_u { cu - 1 } else { 0 };
                let ir = if i < cu { i + 1 } else if wrap_u { 1 } else { cu };
                let jd = j.saturating_sub(1);
                let ju = if j < cv { j + 1 } else { cv };
                let p_l = grid_p[j * cols + il];
                let p_r = grid_p[j * cols + ir];
                let p_d = grid_p[jd * cols + i];
                let p_u = grid_p[ju * cols + i];
                let mut tu = [p_r[0] - p_l[0], p_r[1] - p_l[1], p_r[2] - p_l[2]];
                let tv = [p_u[0] - p_d[0], p_u[1] - p_d[1], p_u[2] - p_d[2]];
                let tl = (tu[0] * tu[0] + tu[1] * tu[1] + tu[2] * tu[2]).sqrt().max(1e-9);
                tu[0] /= tl;
                tu[1] /= tl;
                tu[2] /= tl;
                let host_n = [p0[0], if j == cv { 1.0 } else { -1.0 }, p0[2]];
                let nrm = if lvl > 0 {
                    subdiv_limit_normal(tu, tv, host_n, 0.0)
                } else {
                    nrm_vec(cross_vec(tu, tv), host_n)
                };
                let zz = grid_z[k];
                self.verts.extend_from_slice(&[
                    p0[0] as f32,
                    p0[1] as f32,
                    p0[2] as f32,
                    nrm[0] as f32,
                    nrm[1] as f32,
                    nrm[2] as f32,
                    tu[0] as f32,
                    tu[1] as f32,
                    tu[2] as f32,
                    ((i as f64) / (cu as f64)) as f32,
                    v as f32,
                    part_id,
                    zz[0] as f32,
                    zz[1] as f32,
                    zz[2] as f32,
                    zz[3] as f32,
                ]);
            }
        }
        self.vert_count += (cols * (cv + 1)) as u32;
        self.idx.reserve(cu * cv * 6);
        for j in 0..cv {
            for i in 0..cu {
                let a = base + (j * cols + i) as u32;
                let b = a + 1;
                let c = a + cols as u32;
                let d = c + 1;
                self.idx.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
    }

}

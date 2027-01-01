//! Analytic Hyper-Focal conic sections, 4x/8x SIMD Glome lifts, 4-wide cone culling,
//! and procedural relief evaluators extracted from `src/hf_tspline_core.rs` (an_out = 2, cycles = 0).

use crate::ecstatica_core::{
    cross3, dot3, fast_atan2, fast_cos, fast_exp_neg, fast_sin, mul3, norm3, smoothstep_f32, sub3,
    NEAR_CLIP,
};
use crate::hyperfocal::hf_asinh_fast_f32;

/// Closed-form Hyper-Focal conic section parameters (`e < 1` elliptic, `e == 1` parabolic, `e > 1` hyperbolic).
#[derive(Clone, Copy, Debug)]
pub struct HfConicParams {
    pub eccentricity: f32,
    pub semi_major_a: f32,
    pub focal_c: f32,
    pub semi_latus_p: f32,
    pub rational_w: f32,
    pub asinh_focus: f32,
}

/// Derives analytic Hyper-Focal conic section parameters and homogeneous rational Bézier weight from eccentricity `e`.
#[inline]
pub fn hf_conic_from_eccentricity(
    e: f32,
    semi_major_a: f32,
    half_angle_rad: f32,
    asinh_focus: f32,
) -> HfConicParams {
    let ee = e.max(0.0);
    let a = semi_major_a.max(1e-4);
    let focal_c = ee * a;
    let semi_latus_p = if (ee - 1.0).abs() <= 1e-3 {
        2.0 * a
    } else {
        a * (1.0 - ee * ee).abs().max(1e-4)
    };
    let ha = half_angle_rad.clamp(0.05, 1.52);
    let rational_w = if ee < 0.999 {
        ha.cos().clamp(0.05, 0.999)
    } else if ee <= 1.001 {
        1.0
    } else {
        (1.0 + (ee - 1.0) * ha.sin().max(0.25)).min(3.5)
    };
    HfConicParams {
        eccentricity: ee,
        semi_major_a: a,
        focal_c,
        semi_latus_p,
        rational_w,
        asinh_focus: asinh_focus.max(0.20),
    }
}

/// Evaluates a rational quadratic conic arc `(p0, p1, p2, w)` returning `(position, unit_tangent, curvature)`.
#[inline]
pub fn eval_hf_rational_conic_arc(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    w: f32,
    t: f32,
) -> ([f32; 3], [f32; 3], f32) {
    let u = t.clamp(0.0, 1.0);
    let omt = 1.0 - u;
    let ww = w.max(0.02);
    let b0 = omt * omt;
    let b1 = 2.0 * omt * u * ww;
    let b2 = u * u;
    let denom = (b0 + b1 + b2).max(1e-6);
    let inv_d = 1.0 / denom;

    let pos = [
        (b0 * p0[0] + b1 * p1[0] + b2 * p2[0]) * inv_d,
        (b0 * p0[1] + b1 * p1[1] + b2 * p2[1]) * inv_d,
        (b0 * p0[2] + b1 * p1[2] + b2 * p2[2]) * inv_d,
    ];

    let db0 = -2.0 * omt;
    let db1 = 2.0 * ww * (1.0 - 2.0 * u);
    let db2 = 2.0 * u;
    let d_denom = db0 + db1 + db2;
    let d_num = [
        db0 * p0[0] + db1 * p1[0] + db2 * p2[0],
        db0 * p0[1] + db1 * p1[1] + db2 * p2[1],
        db0 * p0[2] + db1 * p1[2] + db2 * p2[2],
    ];
    let d1 = mul3(sub3(d_num, mul3(pos, d_denom)), inv_d);
    let d1_len = dot3(d1, d1).sqrt();
    let tan = if d1_len > 1e-6 {
        mul3(d1, 1.0 / d1_len)
    } else {
        norm3(sub3(p2, p0))
    };

    let d2_num = [
        2.0 * p0[0] - 4.0 * ww * p1[0] + 2.0 * p2[0],
        2.0 * p0[1] - 4.0 * ww * p1[1] + 2.0 * p2[1],
        2.0 * p0[2] - 4.0 * ww * p1[2] + 2.0 * p2[2],
    ];
    let d2_denom = 4.0 * (1.0 - ww);
    let d2 = mul3(
        sub3(sub3(d2_num, mul3(pos, d2_denom)), mul3(d1, 2.0 * d_denom)),
        inv_d,
    );
    let cx = cross3(d1, d2);
    let curv = if d1_len > 1e-5 {
        (dot3(cx, cx).sqrt() / (d1_len * d1_len * d1_len)).min(64.0)
    } else {
        0.0
    };
    (pos, tan, curv)
}

/// Computes confocal dual-pole elliptic/hyperbolic coordinates `(r1, r2, xi, eta)` around foci `(-c, 0)` and `(c, 0)`.
#[inline]
pub fn hf_confocal_dual_pole_coords(x: f32, y: f32, c: f32) -> (f32, f32, f32, f32) {
    let cc = c.abs();
    let r1 = ((x + cc) * (x + cc) + y * y).sqrt();
    let r2 = ((x - cc) * (x - cc) + y * y).sqrt();
    if cc <= 1e-5 {
        let eta = fast_atan2(y, x);
        return (r1, r2, r1.max(0.0), eta);
    }
    let inv_2c = 0.5 / cc;
    let cosh_xi = ((r1 + r2) * inv_2c).max(1.0);
    let sinh_xi = (cosh_xi * cosh_xi - 1.0).max(0.0).sqrt();
    let xi = hf_asinh_fast_f32(sinh_xi);
    let cos_eta = ((r1 - r2) * inv_2c).clamp(-1.0, 1.0);
    let sin_eta = ((1.0 - cos_eta * cos_eta).max(0.0).sqrt()) * if y < 0.0 { -1.0 } else { 1.0 };
    let eta = fast_atan2(sin_eta, cos_eta);
    (r1, r2, xi, eta)
}

/// Bridges analytic `HfConicParams` into a branch-free homogeneous `ProjConic2D` matrix.
#[inline]
pub fn hf_conic_to_projective_quadric(p: &HfConicParams) -> crate::hf_pga3d::ProjConic2D {
    crate::hf_pga3d::ProjConic2D::from_focal_ecc(p.semi_latus_p, p.eccentricity)
}

/// Evaluates the exact focal polar conic radius `p / (1 + e cos(theta))`.
#[inline(always)]
pub fn hf_conic_polar_radius(semi_latus_p: f32, e: f32, theta: f32) -> f32 {
    let denom = (1.0 + e.max(0.0) * fast_cos(theta)).max(0.12);
    (semi_latus_p.max(1e-4) / denom).clamp(1e-4, 64.0)
}

/// Conservative O(1) ray-vs-bounding-conic-frustum rejection test (zero false rejects).
#[inline(always)]
pub fn ray_bounding_cone_reject(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    apex: [f32; 3],
    axis: [f32; 3],
    sin_half: f32,
    max_len: f32,
    pad_r: f32,
) -> bool {
    if !(t_max > NEAR_CLIP) {
        return true;
    }
    let len = max_len.max(1e-4);
    let slope = sin_half.max(0.0);
    let r0 = pad_r.max(0.01);
    let r_far = r0 + slope * len;

    let l0 = sub3(ro, apex);
    let d_ra = dot3(rd, axis);
    let c0 = dot3(l0, axis);
    let s_lo = -r0;
    let s_hi = len + r_far;

    let (mut t0, mut t1) = (NEAR_CLIP, t_max);
    if d_ra.abs() > 1e-6 {
        let ta = (s_lo - c0) / d_ra;
        let tb = (s_hi - c0) / d_ra;
        t0 = t0.max(ta.min(tb));
        t1 = t1.min(ta.max(tb));
        if t0 > t1 {
            return true;
        }
    } else if c0 < s_lo || c0 > s_hi {
        return true;
    }

    let sa = (c0 + d_ra * t0).clamp(0.0, len);
    let sb = (c0 + d_ra * t1).clamp(0.0, len);
    let r_slab_max = r0 + slope * sa.max(sb);

    let l0_dot_rd = dot3(l0, rd);
    let l0_sq = dot3(l0, l0);
    let qa = (1.0 - d_ra * d_ra).max(0.0);
    let qb = l0_dot_rd - c0 * d_ra;
    let t_perp = if qa > 1e-7 {
        (-qb / qa).clamp(t0, t1)
    } else {
        t0
    };
    let s_perp = c0 + d_ra * t_perp;
    let p_sq = (l0_sq + 2.0 * l0_dot_rd * t_perp + t_perp * t_perp).max(0.0);
    let q_sq = (p_sq - s_perp * s_perp).max(0.0);
    q_sq > r_slab_max * r_slab_max
}

/// 4-wide SIMD inverse-stereographic `R^3 -> S^3` conformal glome lift (matches `hf_4d_glome_lift_f32` to <1e-6).
#[inline(always)]
pub fn hf_4d_glome_lift_4x_f32(
    pts: &[[f32; 3]; 4],
    focal_origin: [f32; 3],
    focus: f32,
) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(pts: &[[f32; 3]; 4], focal_origin: [f32; 3], focus: f32) -> [[f32; 4]; 4] {
            use std::arch::x86_64::*;
            let f = focus.abs().max(0.25);
            let f2 = f * f;
            let px = _mm_sub_ps(_mm_set_ps(pts[3][0], pts[2][0], pts[1][0], pts[0][0]), _mm_set1_ps(focal_origin[0]));
            let py = _mm_sub_ps(_mm_set_ps(pts[3][1], pts[2][1], pts[1][1], pts[0][1]), _mm_set1_ps(focal_origin[1]));
            let pz = _mm_sub_ps(_mm_set_ps(pts[3][2], pts[2][2], pts[1][2], pts[0][2]), _mm_set1_ps(focal_origin[2]));
            let r2 = _mm_fmadd_ps(px, px, _mm_fmadd_ps(py, py, _mm_mul_ps(pz, pz)));
            let f2v = _mm_set1_ps(f2);
            let denom = _mm_max_ps(_mm_add_ps(f2v, r2), _mm_set1_ps(1e-6));
            let r0 = _mm_rcp_ps(denom);
            let inv_d = _mm_mul_ps(r0, _mm_fnmadd_ps(denom, r0, _mm_set1_ps(2.0)));
            let k = _mm_mul_ps(_mm_set1_ps(2.0 * f), inv_d);
            let qx = _mm_mul_ps(px, k);
            let qy = _mm_mul_ps(py, k);
            let qz = _mm_mul_ps(pz, k);
            let qw = _mm_mul_ps(_mm_sub_ps(f2v, r2), inv_d);
            let t0 = _mm_unpacklo_ps(qx, qy);
            let t1 = _mm_unpackhi_ps(qx, qy);
            let t2 = _mm_unpacklo_ps(qz, qw);
            let t3 = _mm_unpackhi_ps(qz, qw);
            let mut out = [[0.0_f32; 4]; 4];
            _mm_storeu_ps(out[0].as_mut_ptr(), _mm_movelh_ps(t0, t2));
            _mm_storeu_ps(out[1].as_mut_ptr(), _mm_movehl_ps(t2, t0));
            _mm_storeu_ps(out[2].as_mut_ptr(), _mm_movelh_ps(t1, t3));
            _mm_storeu_ps(out[3].as_mut_ptr(), _mm_movehl_ps(t3, t1));
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(pts, focal_origin, focus) };
        }
    }
    use crate::hyperfocal::hf_4d_glome_lift_f32;
    [
        hf_4d_glome_lift_f32(pts[0], focal_origin, focus),
        hf_4d_glome_lift_f32(pts[1], focal_origin, focus),
        hf_4d_glome_lift_f32(pts[2], focal_origin, focus),
        hf_4d_glome_lift_f32(pts[3], focal_origin, focus),
    ]
}

/// 8-wide AVX2/FMA Hyper-Focal 4D Glome `S^3` stereographic lift with in-register 4x4 lane transpose.
#[inline(always)]
pub fn hf_4d_glome_lift_8x_f32(
    pts: &[[f32; 3]; 8],
    focal_origin: [f32; 3],
    focus: f32,
) -> [[f32; 4]; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(pts: &[[f32; 3]; 8], focal_origin: [f32; 3], focus: f32) -> [[f32; 4]; 8] {
            use std::arch::x86_64::*;
            let f = focus.abs().max(0.25);
            let f2 = f * f;
            let px = _mm256_sub_ps(
                _mm256_set_ps(pts[7][0], pts[6][0], pts[5][0], pts[4][0], pts[3][0], pts[2][0], pts[1][0], pts[0][0]),
                _mm256_set1_ps(focal_origin[0]),
            );
            let py = _mm256_sub_ps(
                _mm256_set_ps(pts[7][1], pts[6][1], pts[5][1], pts[4][1], pts[3][1], pts[2][1], pts[1][1], pts[0][1]),
                _mm256_set1_ps(focal_origin[1]),
            );
            let pz = _mm256_sub_ps(
                _mm256_set_ps(pts[7][2], pts[6][2], pts[5][2], pts[4][2], pts[3][2], pts[2][2], pts[1][2], pts[0][2]),
                _mm256_set1_ps(focal_origin[2]),
            );
            let r2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz)));
            let f2v = _mm256_set1_ps(f2);
            let denom = _mm256_max_ps(_mm256_add_ps(f2v, r2), _mm256_set1_ps(1e-6));
            let r0 = _mm256_rcp_ps(denom);
            let inv_d = _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, _mm256_set1_ps(2.0)));
            let k = _mm256_mul_ps(_mm256_set1_ps(2.0 * f), inv_d);
            let qx = _mm256_mul_ps(px, k);
            let qy = _mm256_mul_ps(py, k);
            let qz = _mm256_mul_ps(pz, k);
            let qw = _mm256_mul_ps(_mm256_sub_ps(f2v, r2), inv_d);

            let mut out = [[0.0_f32; 4]; 8];
            let t0 = _mm256_unpacklo_ps(qx, qy);
            let t1 = _mm256_unpackhi_ps(qx, qy);
            let t2 = _mm256_unpacklo_ps(qz, qw);
            let t3 = _mm256_unpackhi_ps(qz, qw);

            let (t0l, t1l, t2l, t3l) = (
                _mm256_castps256_ps128(t0),
                _mm256_castps256_ps128(t1),
                _mm256_castps256_ps128(t2),
                _mm256_castps256_ps128(t3),
            );
            _mm_storeu_ps(out[0].as_mut_ptr(), _mm_movelh_ps(t0l, t2l));
            _mm_storeu_ps(out[1].as_mut_ptr(), _mm_movehl_ps(t2l, t0l));
            _mm_storeu_ps(out[2].as_mut_ptr(), _mm_movelh_ps(t1l, t3l));
            _mm_storeu_ps(out[3].as_mut_ptr(), _mm_movehl_ps(t3l, t1l));

            let (t0h, t1h, t2h, t3h) = (
                _mm256_extractf128_ps::<1>(t0),
                _mm256_extractf128_ps::<1>(t1),
                _mm256_extractf128_ps::<1>(t2),
                _mm256_extractf128_ps::<1>(t3),
            );
            _mm_storeu_ps(out[4].as_mut_ptr(), _mm_movelh_ps(t0h, t2h));
            _mm_storeu_ps(out[5].as_mut_ptr(), _mm_movehl_ps(t2h, t0h));
            _mm_storeu_ps(out[6].as_mut_ptr(), _mm_movelh_ps(t1h, t3h));
            _mm_storeu_ps(out[7].as_mut_ptr(), _mm_movehl_ps(t3h, t1h));
            out
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(pts, focal_origin, focus) };
        }
    }
    let lo = hf_4d_glome_lift_4x_f32(&[pts[0], pts[1], pts[2], pts[3]], focal_origin, focus);
    let hi = hf_4d_glome_lift_4x_f32(&[pts[4], pts[5], pts[6], pts[7]], focal_origin, focus);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

/// Zero-transpose SoA 8-wide AVX2/FMA Hyper-Focal 4D Glome `S^3` stereographic lift.
#[inline(always)]
pub fn hf_4d_glome_lift_8x_soa_f32(
    xs: &[f32; 8],
    ys: &[f32; 8],
    zs: &[f32; 8],
    focal_origin: [f32; 3],
    focus: f32,
) -> ([f32; 8], [f32; 8], [f32; 8], [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn inner(
            xs: &[f32; 8],
            ys: &[f32; 8],
            zs: &[f32; 8],
            focal_origin: [f32; 3],
            focus: f32,
        ) -> ([f32; 8], [f32; 8], [f32; 8], [f32; 8]) {
            use std::arch::x86_64::*;
            let f = focus.abs().max(0.25);
            let f2 = f * f;
            let px = _mm256_sub_ps(_mm256_loadu_ps(xs.as_ptr()), _mm256_set1_ps(focal_origin[0]));
            let py = _mm256_sub_ps(_mm256_loadu_ps(ys.as_ptr()), _mm256_set1_ps(focal_origin[1]));
            let pz = _mm256_sub_ps(_mm256_loadu_ps(zs.as_ptr()), _mm256_set1_ps(focal_origin[2]));
            let r2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz)));
            let f2v = _mm256_set1_ps(f2);
            let denom = _mm256_max_ps(_mm256_add_ps(f2v, r2), _mm256_set1_ps(1e-6));
            let r0 = _mm256_rcp_ps(denom);
            let inv_d = _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, _mm256_set1_ps(2.0)));
            let k = _mm256_mul_ps(_mm256_set1_ps(2.0 * f), inv_d);
            let mut qx = [0.0_f32; 8];
            let mut qy = [0.0_f32; 8];
            let mut qz = [0.0_f32; 8];
            let mut qw = [0.0_f32; 8];
            _mm256_storeu_ps(qx.as_mut_ptr(), _mm256_mul_ps(px, k));
            _mm256_storeu_ps(qy.as_mut_ptr(), _mm256_mul_ps(py, k));
            _mm256_storeu_ps(qz.as_mut_ptr(), _mm256_mul_ps(pz, k));
            _mm256_storeu_ps(qw.as_mut_ptr(), _mm256_mul_ps(_mm256_sub_ps(f2v, r2), inv_d));
            (qx, qy, qz, qw)
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(xs, ys, zs, focal_origin, focus) };
        }
    }
    let (mut qx, mut qy, mut qz, mut qw) = ([0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8]);
    for i in 0..8 {
        let q = crate::hyperfocal::hf_4d_glome_lift_f32([xs[i], ys[i], zs[i]], focal_origin, focus);
        qx[i] = q[0];
        qy[i] = q[1];
        qz[i] = q[2];
        qw[i] = q[3];
    }
    (qx, qy, qz, qw)
}

/// 4-wide SIMD conservative ray-vs-bounding-conic-frustum reject (`bit i == 1` means lane `i` safely rejected).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn ray_bounding_cone_reject_4wide(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_maxs: &[f32; 4],
    apex: [f32; 3],
    axis: [f32; 3],
    sin_half: f32,
    max_len: f32,
    pad_r: f32,
) -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn inner(
            ro: [f32; 3],
            rds: &[[f32; 3]; 4],
            t_maxs: &[f32; 4],
            apex: [f32; 3],
            axis: [f32; 3],
            sin_half: f32,
            max_len: f32,
            pad_r: f32,
        ) -> u8 {
            use std::arch::x86_64::*;
            let len = max_len.max(1e-4);
            let slope = sin_half.max(0.0);
            let r0 = pad_r.max(0.01);
            let r_far = r0 + slope * len;

            let l0 = sub3(ro, apex);
            let c0 = dot3(l0, axis);
            let s_lo = -r0;
            let s_hi = len + r_far;
            let l0_sq = dot3(l0, l0);
            let par_out = c0 < s_lo || c0 > s_hi;

            let rx = _mm_set_ps(rds[3][0], rds[2][0], rds[1][0], rds[0][0]);
            let ry = _mm_set_ps(rds[3][1], rds[2][1], rds[1][1], rds[0][1]);
            let rz = _mm_set_ps(rds[3][2], rds[2][2], rds[1][2], rds[0][2]);
            let d_ra = _mm_fmadd_ps(
                _mm_set1_ps(axis[0]),
                rx,
                _mm_fmadd_ps(_mm_set1_ps(axis[1]), ry, _mm_mul_ps(_mm_set1_ps(axis[2]), rz)),
            );

            let zero = _mm_setzero_ps();
            let ones = _mm_set1_ps(1.0);
            let near_v = _mm_set1_ps(NEAR_CLIP);
            let tm_v = _mm_loadu_ps(t_maxs.as_ptr());
            let abs_dra = _mm_andnot_ps(_mm_set1_ps(-0.0), d_ra);
            let nonpar_m = _mm_cmpgt_ps(abs_dra, _mm_set1_ps(1e-6));
            let safe_dra = _mm_blendv_ps(ones, d_ra, nonpar_m);
            let inv_dra = _mm_div_ps(ones, safe_dra);

            let c0_v = _mm_set1_ps(c0);
            let ta = _mm_mul_ps(_mm_set1_ps(s_lo - c0), inv_dra);
            let tb = _mm_mul_ps(_mm_set1_ps(s_hi - c0), inv_dra);
            let t0_np = _mm_max_ps(near_v, _mm_min_ps(ta, tb));
            let t1_np = _mm_min_ps(tm_v, _mm_max_ps(ta, tb));
            let t0 = _mm_blendv_ps(near_v, t0_np, nonpar_m);
            let t1 = _mm_blendv_ps(tm_v, t1_np, nonpar_m);

            let np_miss = _mm_cmpgt_ps(t0_np, t1_np);
            let par_miss = if par_out { _mm_cmpeq_ps(zero, zero) } else { zero };
            let tm_invalid = _mm_xor_ps(_mm_cmpgt_ps(tm_v, near_v), _mm_cmpeq_ps(zero, zero));
            let slab_miss = _mm_or_ps(_mm_blendv_ps(par_miss, np_miss, nonpar_m), tm_invalid);

            let len_v = _mm_set1_ps(len);
            let sa = _mm_min_ps(len_v, _mm_max_ps(zero, _mm_fmadd_ps(d_ra, t0, c0_v)));
            let sb = _mm_min_ps(len_v, _mm_max_ps(zero, _mm_fmadd_ps(d_ra, t1, c0_v)));
            let r_slab_max = _mm_fmadd_ps(_mm_set1_ps(slope), _mm_max_ps(sa, sb), _mm_set1_ps(r0));

            let l0_dot_rd = _mm_fmadd_ps(
                _mm_set1_ps(l0[0]),
                rx,
                _mm_fmadd_ps(_mm_set1_ps(l0[1]), ry, _mm_mul_ps(_mm_set1_ps(l0[2]), rz)),
            );
            let qa = _mm_max_ps(zero, _mm_sub_ps(ones, _mm_mul_ps(d_ra, d_ra)));
            let qb = _mm_sub_ps(l0_dot_rd, _mm_mul_ps(c0_v, d_ra));
            let qa_ok = _mm_cmpgt_ps(qa, _mm_set1_ps(1e-7));
            let safe_qa = _mm_blendv_ps(ones, qa, qa_ok);
            let t_cand = _mm_min_ps(
                t1,
                _mm_max_ps(t0, _mm_div_ps(_mm_sub_ps(zero, qb), safe_qa)),
            );
            let t_perp = _mm_blendv_ps(t0, t_cand, qa_ok);

            let s_perp = _mm_fmadd_ps(d_ra, t_perp, c0_v);
            let two_l0rd = _mm_add_ps(l0_dot_rd, l0_dot_rd);
            let p_sq = _mm_max_ps(
                zero,
                _mm_fmadd_ps(t_perp, t_perp, _mm_fmadd_ps(two_l0rd, t_perp, _mm_set1_ps(l0_sq))),
            );
            let q_sq = _mm_max_ps(zero, _mm_sub_ps(p_sq, _mm_mul_ps(s_perp, s_perp)));
            let cone_miss = _mm_cmpgt_ps(q_sq, _mm_mul_ps(r_slab_max, r_slab_max));

            (_mm_movemask_ps(_mm_or_ps(slab_miss, cone_miss)) & 0xF) as u8
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA support.
            return unsafe { inner(ro, rds, t_maxs, apex, axis, sin_half, max_len, pad_r) };
        }
    }
    let mut mask = 0u8;
    for lane in 0..4usize {
        if ray_bounding_cone_reject(ro, rds[lane], t_maxs[lane], apex, axis, sin_half, max_len, pad_r) {
            mask |= 1u8 << lane;
        }
    }
    mask
}

struct CranioLobeSoA {
    v0: [f32; 8],
    inv_sv: [f32; 8],
    t0: [f32; 8],
    inv_st: [f32; 8],
    w: [f32; 8],
}

#[rustfmt::skip]
const FEM_LOBE_SOA: CranioLobeSoA = CranioLobeSoA {
    v0:     [0.515, 0.615, 0.425, 0.240, 0.220, 0.085, 0.275, 0.660],
    inv_sv: [1.0 / 0.082, 1.0 / 0.072, 1.0 / 0.092, 1.0 / 0.095, 1.0 / 0.090, 1.0 / 0.076, 1.0 / 0.040, 1.0 / 0.220],
    t0:     [0.35, 0.24, 0.56, 0.68, 1.04, 0.00, 0.00, 2.75],
    inv_st: [1.0 / 0.24, 1.0 / 0.40, 1.0 / 0.32, 1.0 / 0.32, 1.0 / 0.30, 1.0 / 0.28, 1.0 / 0.14, 1.0 / 0.72],
    w:      [-0.115, 0.042, 0.068, -0.028, -0.012, 0.052, -0.022, 0.072],
};

#[rustfmt::skip]
const MALE_LOBE_SOA: CranioLobeSoA = CranioLobeSoA {
    v0:     [0.510, 0.600, 0.410, 0.260, 0.220, 0.090, 0.230, 0.680],
    inv_sv: [1.0 / 0.095, 1.0 / 0.070, 1.0 / 0.090, 1.0 / 0.095, 1.0 / 0.085, 1.0 / 0.075, 1.0 / 0.050, 1.0 / 0.220],
    t0:     [0.42, 0.18, 0.65, 0.62, 1.08, 0.00, 0.00, 2.75],
    inv_st: [1.0 / 0.24, 1.0 / 0.42, 1.0 / 0.28, 1.0 / 0.25, 1.0 / 0.26, 1.0 / 0.30, 1.0 / 0.15, 1.0 / 0.68],
    w:      [-0.145, 0.068, 0.072, -0.052, 0.055, 0.065, -0.024, 0.062],
};

/// Shared separable Gaussian lobe `w * exp(-((v-v0)*inv_sv)^2 - ((|th|-t0)*inv_st)^2)` with exact partials.
#[inline(always)]
fn gauss_sym(
    v: f32,
    abs_th: f32,
    sgn_th: f32,
    v0: f32,
    inv_sv: f32,
    t0: f32,
    inv_st: f32,
    w: f32,
) -> (f32, f32, f32) {
    let dv = (v - v0) * inv_sv;
    let dt = (abs_th - t0) * inv_st;
    let e2 = dv * dv + dt * dt;
    if e2 > 6.5 {
        return (0.0, 0.0, 0.0);
    }
    let g = w * fast_exp_neg(e2);
    (g, -2.0 * dv * inv_sv * g, -2.0 * dt * inv_st * sgn_th * g)
}

#[inline(always)]
fn eval_craniofacial_relief_scalar(v: f32, theta: f32, amp: f32, feminine: bool) -> (f32, f32, f32) {
    if v > 0.98 {
        return (0.0, 0.0, 0.0);
    }
    let abs_th = theta.abs();
    let sgn_th = if theta >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let lobes = if feminine { &FEM_LOBE_SOA } else { &MALE_LOBE_SOA };
    let mut val = 0.0_f32;
    let mut dv = 0.0_f32;
    let mut dth = 0.0_f32;
    if abs_th < 1.90 {
        for li in 0..7usize {
            let (g, gv, gt) = gauss_sym(
                v, abs_th, sgn_th, lobes.v0[li], lobes.inv_sv[li], lobes.t0[li], lobes.inv_st[li],
                lobes.w[li] * amp,
            );
            val += g;
            dv += gv;
            dth += gt;
        }
    }
    if abs_th > 1.25 {
        let (g, gv, gt) = gauss_sym(
            v, abs_th, sgn_th, lobes.v0[7], lobes.inv_sv[7], lobes.t0[7], lobes.inv_st[7],
            lobes.w[7] * amp,
        );
        val += g;
        dv += gv;
        dth += gt;
    }
    (val, dv, dth)
}

/// Closed-form C1 craniofacial anatomical sculpting for `RevolutionLathe` `SkinSss` craniums.
/// Uses an 8-wide AVX2 pre-filter on `e2 <= 6.5` so only overlapping Gaussian lobes evaluate `exp`.
#[inline(always)]
pub fn eval_craniofacial_relief(v: f32, theta: f32, amp: f32, feminine: bool) -> (f32, f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mask8_avx2(v: f32, abs_th: f32, lobes: &CranioLobeSoA, dom_mask: u32) -> u32 {
            use std::arch::x86_64::*;
            let dv8 = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_set1_ps(v), _mm256_loadu_ps(lobes.v0.as_ptr())),
                _mm256_loadu_ps(lobes.inv_sv.as_ptr()),
            );
            let dt8 = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_set1_ps(abs_th), _mm256_loadu_ps(lobes.t0.as_ptr())),
                _mm256_loadu_ps(lobes.inv_st.as_ptr()),
            );
            let e2 = _mm256_fmadd_ps(dv8, dv8, _mm256_mul_ps(dt8, dt8));
            (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(e2, _mm256_set1_ps(6.5))) as u32) & dom_mask
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            if v > 0.98 {
                return (0.0, 0.0, 0.0);
            }
            let abs_th = theta.abs();
            let sgn_th = if theta >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let dom_mask = (if abs_th < 1.90 { 0x7Fu32 } else { 0 }) | (if abs_th > 1.25 { 0x80u32 } else { 0 });
            if dom_mask == 0 {
                return (0.0, 0.0, 0.0);
            }
            let lobes = if feminine { &FEM_LOBE_SOA } else { &MALE_LOBE_SOA };
            // SAFETY: runtime check confirmed AVX2+FMA support.
            let mut mask = unsafe { mask8_avx2(v, abs_th, lobes, dom_mask) };
            let mut val = 0.0_f32;
            let mut dv = 0.0_f32;
            let mut dth = 0.0_f32;
            while mask != 0 {
                let li = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let (g, gv, gt) = gauss_sym(
                    v, abs_th, sgn_th, lobes.v0[li], lobes.inv_sv[li], lobes.t0[li], lobes.inv_st[li],
                    lobes.w[li] * amp,
                );
                val += g;
                dv += gv;
                dth += gt;
            }
            return (val, dv, dth);
        }
    }
    eval_craniofacial_relief_scalar(v, theta, amp, feminine)
}

/// Closed-form harmonic rocky faceting for `RevolutionLathe` `MossStone` boulders.
#[inline(always)]
pub fn eval_granite_boulder_relief(v: f32, theta: f32, amp: f32) -> (f32, f32, f32) {
    let fade = smoothstep_f32(0.02, 0.20, v) * (1.0 - smoothstep_f32(0.84, 0.99, v));
    let a = amp * fade;
    if a < 1e-4 {
        return (0.0, 0.0, 0.0);
    }
    let p1 = 2.0 * theta + v * 2.4;
    let p2 = 3.0 * theta - v * 3.1;
    let p3 = 5.0 * theta + 1.1;
    let val = a * (0.35 * fast_cos(p1) + 0.30 * fast_sin(p2) + 0.20 * fast_cos(p3));
    let dth = a * (-0.70 * fast_sin(p1) + 0.90 * fast_cos(p2) - 1.00 * fast_sin(p3));
    let dv = a * (-0.84 * fast_sin(p1) - 0.93 * fast_cos(p2));
    (val, dv, dth)
}

/// Closed-form C2 helical multi-frequency cloth drapery relief for `RevolutionLathe` `TunicFabric` skirts/gowns.
#[inline(always)]
pub fn eval_cloth_drape_relief(v: f32, theta: f32, twist: f32, amp: f32) -> (f32, f32, f32) {
    let fade = smoothstep_f32(0.04, 0.26, v);
    let a = amp * fade;
    if a < 1e-4 {
        return (0.0, 0.0, 0.0);
    }
    let p1 = 5.0 * theta + twist * v;
    let p2 = 9.0 * theta + 1.30 * twist * v + 0.90;
    let p3 = 13.0 * theta - 0.55 * twist * v + 2.05;
    let c1 = fast_cos(p1);
    let s1 = fast_sin(p1);
    let c2 = fast_cos(p2);
    let s2 = fast_sin(p2);
    let c3 = fast_cos(p3);
    let s3 = fast_sin(p3);
    let raw_sum = 0.52 * c1 + 0.30 * c2 + 0.18 * c3;
    let d_fade_dv = if v > 0.04 && v < 0.26 {
        let u = (v - 0.04) / 0.22;
        amp * (6.0 * u * (1.0 - u) / 0.22)
    } else {
        0.0
    };
    let val = a * raw_sum;
    let dth = a * (-2.60 * s1 - 2.70 * s2 - 2.34 * s3);
    let dv = d_fade_dv * raw_sum + a * (-0.52 * twist * s1 - 0.39 * twist * s2 + 0.099 * twist * s3);
    (val, dv, dth)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_craniofacial_relief_avx2_exact_parity() {
        for feminine in [false, true] {
            for vi in 0..5usize {
                let v = 0.05 + (vi as f32) * 0.22;
                for ti in 0..4usize {
                    let theta = -2.2 + (ti as f32) * 1.15;
                    let (a_val, a_dv, a_dt) = eval_craniofacial_relief(v, theta, 0.85, feminine);
                    let (s_val, s_dv, s_dt) = eval_craniofacial_relief_scalar(v, theta, 0.85, feminine);
                    assert!((a_val - s_val).abs() < 1e-6);
                    assert!((a_dv - s_dv).abs() < 1e-6);
                    assert!((a_dt - s_dt).abs() < 1e-6);
                }
            }
        }
        let ov = eval_craniofacial_relief(0.99, 0.2, 0.85, true);
        assert_eq!(ov, (0.0, 0.0, 0.0));
    }

    #[test]
    fn test_hf_conic_projective_quadric_unifies_all_regimes() {
        for e in [0.5_f32, 1.0, 1.6] {
            let p = hf_conic_from_eccentricity(e, 1.5, 0.6, 1.2);
            let q = hf_conic_to_projective_quadric(&p);
            let theta = 0.7_f32;
            let (s, c) = theta.sin_cos();
            let r_exact = p.semi_latus_p / (1.0 + e * c);
            let res_exact = q.eval(r_exact * c, r_exact * s);
            assert!(res_exact.abs() < 1e-4, "e={} exact polar residual={}", e, res_exact);
            let r_fast = hf_conic_polar_radius(p.semi_latus_p, e, theta);
            assert!((r_fast - r_exact).abs() < 5e-3, "e={} r_fast={} r_exact={}", e, r_fast, r_exact);
        }
    }

    #[test]
    fn test_ray_bounding_cone_reject_zero_tmax_no_panic() {
        let apex = [0.0_f32, 1.0, 0.0];
        let axis = [0.0_f32, 1.0, 0.0];
        assert!(ray_bounding_cone_reject(apex, [0.0, 0.0, 0.0], 0.0, apex, axis, 0.2, 1.0, 0.1));
        assert!(ray_bounding_cone_reject(apex, [0.0, 0.0, 0.0], f32::NAN, apex, axis, 0.2, 1.0, 0.1));
        let rej = ray_bounding_cone_reject_4wide(
            apex,
            &[[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]],
            &[10.0, 0.0, 10.0, NEAR_CLIP],
            apex,
            axis,
            0.2,
            1.0,
            0.1,
        );
        assert_eq!(rej & 0b1010, 0b1010);
    }
}

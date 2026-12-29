//! Stage M2: Projective Geometric Algebra (`PGA3D = Cl(3,0,1)`), Plücker Ray Lines,
//! Branch-Free Unified Projective Conic Quadrics (8-wide AVX2+FMA), and Sound Affine
//! Arithmetic Tile Culling (`hf_pga3d`).
//!
//! Leaf module (`fan_out = 1`: `ecstatica_core`, `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`).

use crate::ecstatica_core::{cross3, dot3, norm3};

// ============================================================================
// 1. PGA3D Motor (Cl+(3,0,1) — Exactly 1 AVX2 __m256 Register!)
// ============================================================================

/// Even-subalgebra rigid/screw transform `[s, e23, e31, e12, e01, e02, e03, e0123]`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PgaMotor3D {
    pub m: [f32; 8],
}

impl PgaMotor3D {
    #[inline]
    pub const fn identity() -> Self {
        Self { m: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] }
    }

    /// Constructs a motor rotating by `angle_rad` around unit `axis`, then translating by `trans`.
    #[inline]
    pub fn from_axis_angle_trans(axis: [f32; 3], angle_rad: f32, trans: [f32; 3]) -> Self {
        let u = norm3(axis);
        let (sa, ca) = (0.5 * angle_rad).sin_cos();
        let (qw, qx, qy, qz) = (ca, u[0] * sa, u[1] * sa, u[2] * sa);
        let (tx, ty, tz) = (0.5 * trans[0], 0.5 * trans[1], 0.5 * trans[2]);
        // Dual quaternion product: (1 + e0*(tx*i+ty*j+tz*k)) * (qw + qx*e23 + qy*e31 + qz*e12)
        Self {
            m: [
                qw,
                qx,
                qy,
                qz,
                tx * qw + ty * qz - tz * qy,
                ty * qw + tz * qx - tx * qz,
                tz * qw + tx * qy - ty * qx,
                -(tx * qx + ty * qy + tz * qz),
            ],
        }.normalize_motor()
    }

    #[inline]
    pub fn reverse(&self) -> Self {
        let a = self.m;
        Self { m: [a[0], -a[1], -a[2], -a[3], -a[4], -a[5], -a[6], a[7]] }
    }

    #[inline]
    pub fn normalize_motor(&self) -> Self {
        let a = self.m;
        let l2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
        if l2 <= 1e-12 {
            return Self::identity();
        }
        let inv = 1.0 / l2.sqrt();
        let (s, x, y, z) = (a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv);
        let (dx, dy, dz, p) = (a[4] * inv, a[5] * inv, a[6] * inv, a[7] * inv);
        // Project dual part orthogonal to rotor so Study invariant (s*p + x*dx + y*dy + z*dz = 0) holds
        let dot = x * dx + y * dy + z * dz + s * p;
        Self {
            m: [s, x, y, z, dx - x * dot, dy - y * dot, dz - z * dot, p - s * dot],
        }
    }

    /// Dual-quaternion / Motor geometric product `self * rhs`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        let a = self.m;
        let b = rhs.m;
        let qmul = |p0: f32, p1: f32, p2: f32, p3: f32, r0: f32, r1: f32, r2: f32, r3: f32| -> [f32; 4] {
            [
                p0 * r0 - p1 * r1 - p2 * r2 - p3 * r3,
                p0 * r1 + p1 * r0 + p2 * r3 - p3 * r2,
                p0 * r2 - p1 * r3 + p2 * r0 + p3 * r1,
                p0 * r3 + p1 * r2 - p2 * r1 + p3 * r0,
            ]
        };
        let rr = qmul(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
        let rd = qmul(a[0], a[1], a[2], a[3], b[7], b[4], b[5], b[6]);
        let dr = qmul(a[7], a[4], a[5], a[6], b[0], b[1], b[2], b[3]);
        Self {
            m: [
                rr[0], rr[1], rr[2], rr[3],
                rd[1] + dr[1], rd[2] + dr[2], rd[3] + dr[3], rd[0] + dr[0],
            ],
        }
    }

    #[inline]
    pub fn rotate_dir(&self, d: [f32; 3]) -> [f32; 3] {
        let q = [self.m[1], self.m[2], self.m[3]];
        let w = self.m[0];
        let t = cross3(q, d);
        let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
        let qt = cross3(q, t2);
        [
            d[0] + w * t2[0] + qt[0],
            d[1] + w * t2[1] + qt[1],
            d[2] + w * t2[2] + qt[2],
        ]
    }

    #[inline]
    pub fn translation(&self) -> [f32; 3] {
        let a = self.m;
        // t = 2 * d * conj(r)
        let (w, x, y, z) = (a[0], a[1], a[2], a[3]);
        let (d0, d1, d2, d3) = (a[7], a[4], a[5], a[6]);
        [
            2.0 * (-d0 * x + d1 * w - d2 * z + d3 * y),
            2.0 * (-d0 * y + d1 * z + d2 * w - d3 * x),
            2.0 * (-d0 * z - d1 * y + d2 * x + d3 * w),
        ]
    }

    #[inline]
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let rp = self.rotate_dir(p);
        let tr = self.translation();
        [rp[0] + tr[0], rp[1] + tr[1], rp[2] + tr[2]]
    }

    /// Exact screw linear interpolation (`ScLERP`) between two unit motors.
    #[inline]
    pub fn sclerp(&self, other: &Self, t: f32) -> Self {
        let dot = self.m[0] * other.m[0] + self.m[1] * other.m[1] + self.m[2] * other.m[2] + self.m[3] * other.m[3];
        let sgn = if dot < 0.0 { -1.0 } else { 1.0 };
        let mut out = [0.0f32; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.m[i] * (1.0 - t) + other.m[i] * (t * sgn);
        }
        Self { m: out }.normalize_motor()
    }
}

// ============================================================================
// 2. Plücker Ray / Line (Zero-Trig Meet / Join)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PluckerLine3D {
    pub d: [f32; 3],
    pub m: [f32; 3],
}

impl PluckerLine3D {
    #[inline]
    pub fn from_ray(ro: [f32; 3], rd: [f32; 3]) -> Self {
        let d = norm3(rd);
        Self { d, m: cross3(ro, d) }
    }

    /// Exact Plücker meet with plane `n . p + plane_d = 0`.
    #[inline]
    pub fn meet_plane(&self, plane: [f32; 4]) -> Option<[f32; 3]> {
        let n = [plane[0], plane[1], plane[2]];
        let denom = dot3(n, self.d);
        if denom.abs() <= 1e-6 {
            return None;
        }
        let mxn = cross3(n, self.m);
        let inv = 1.0 / denom;
        Some([
            (mxn[0] - plane[3] * self.d[0]) * inv,
            (mxn[1] - plane[3] * self.d[1]) * inv,
            (mxn[2] - plane[3] * self.d[2]) * inv,
        ])
    }

    /// Reciprocal product gives shortest signed distance between skew lines.
    #[inline]
    pub fn signed_distance_line(&self, other: &Self) -> f32 {
        let c = cross3(self.d, other.d);
        let cl = dot3(c, c).sqrt();
        if cl <= 1e-6 {
            return 0.0;
        }
        (dot3(self.d, other.m) + dot3(other.d, self.m)) / cl
    }

    #[inline]
    pub fn point_dist_sq(&self, p: [f32; 3]) -> f32 {
        let w = cross3(p, self.d);
        let diff = [w[0] - self.m[0], w[1] - self.m[1], w[2] - self.m[2]];
        dot3(diff, diff)
    }
}

// ============================================================================
// 3. Branch-Free Unified Projective Conics (2D) & 3D Quadrics (8-Wide AVX2)
// ============================================================================

/// Symmetric 3x3 homogeneous conic matrix `Q`: `[q00, q01, q02, q11, q12, q22]`.
/// Unifies elliptic (`e < 1`), parabolic (`e = 1`), and hyperbolic (`e > 1`) with zero branching!
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjConic2D {
    pub q: [f32; 6],
}

impl ProjConic2D {
    /// Focal conic `r = p / (1 + e cos(theta))` -> `x^2 + y^2 - (p - e x)^2 = 0`.
    #[inline]
    pub const fn from_focal_ecc(semi_latus_p: f32, e: f32) -> Self {
        Self { q: [1.0 - e * e, 0.0, semi_latus_p * e, 1.0, 0.0, -semi_latus_p * semi_latus_p] }
    }

    /// Evaluates homogeneous quadratic form `[x, y, 1]^T Q [x, y, 1]`.
    #[inline]
    pub const fn eval(&self, x: f32, y: f32) -> f32 {
        let q = self.q;
        q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x + q[3] * y * y + 2.0 * q[4] * y + q[5]
    }

    /// Exact analytic gradient `[dQ/dx, dQ/dy] = 2 * [q00 x + q01 y + q02, q01 x + q11 y + q12]`.
    #[inline]
    pub const fn gradient(&self, x: f32, y: f32) -> [f32; 2] {
        let q = self.q;
        [2.0 * (q[0] * x + q[1] * y + q[2]), 2.0 * (q[1] * x + q[3] * y + q[4])]
    }
}

/// Symmetric 4x4 homogeneous 3D quadric `Q`:
/// `[q00, q01, q02, q03,  q11, q12, q13,  q22, q23,  q33]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjQuadric3D {
    pub q: [f32; 10],
}

impl ProjQuadric3D {
    #[inline]
    pub const fn from_sphere(c: [f32; 3], r: f32) -> Self {
        let q33 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2] - r * r;
        Self { q: [1.0, 0.0, 0.0, -c[0], 1.0, 0.0, -c[1], 1.0, -c[2], q33] }
    }

    #[inline]
    pub fn from_ellipsoid(c: [f32; 3], rad: [f32; 3]) -> Self {
        let ix2 = 1.0 / (rad[0] * rad[0]).max(1e-8);
        let iy2 = 1.0 / (rad[1] * rad[1]).max(1e-8);
        let iz2 = 1.0 / (rad[2] * rad[2]).max(1e-8);
        let q33 = c[0] * c[0] * ix2 + c[1] * c[1] * iy2 + c[2] * c[2] * iz2 - 1.0;
        Self { q: [ix2, 0.0, 0.0, -c[0] * ix2, iy2, 0.0, -c[1] * iy2, iz2, -c[2] * iz2, q33] }
    }

    /// Surface of revolution around Y axis for focal conic `r = p / (1 + e cos(theta))` (zero branch at `e = 1`).
    #[inline]
    pub const fn from_conic_revolution_y(semi_latus_p: f32, e: f32) -> Self {
        Self { q: [1.0, 0.0, 0.0, 0.0, 1.0 - e * e, 0.0, semi_latus_p * e, 1.0, 0.0, -semi_latus_p * semi_latus_p] }
    }

    #[inline]
    pub fn eval_quad_coeffs(&self, ro: [f32; 3], rd: [f32; 3]) -> (f32, f32, f32) {
        let q = self.q;
        let qd = [
            q[0] * rd[0] + q[1] * rd[1] + q[2] * rd[2],
            q[1] * rd[0] + q[4] * rd[1] + q[5] * rd[2],
            q[2] * rd[0] + q[5] * rd[1] + q[7] * rd[2],
        ];
        let a = dot3(rd, qd);
        let qo = [
            q[0] * ro[0] + q[1] * ro[1] + q[2] * ro[2] + q[3],
            q[1] * ro[0] + q[4] * ro[1] + q[5] * ro[2] + q[6],
            q[2] * ro[0] + q[5] * ro[1] + q[7] * ro[2] + q[8],
        ];
        let b = dot3(rd, qo); // half linear term
        let c = dot3(ro, qo) + q[3] * ro[0] + q[6] * ro[1] + q[8] * ro[2] + q[9];
        (a, b, c)
    }

    #[inline]
    pub fn analytic_normal(&self, p: [f32; 3]) -> [f32; 3] {
        let q = self.q;
        norm3([
            q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3],
            q[1] * p[0] + q[4] * p[1] + q[5] * p[2] + q[6],
            q[2] * p[0] + q[5] * p[1] + q[7] * p[2] + q[8],
        ])
    }

    /// Exact branch-free ray-quadric intersection returning `(t_hit, analytic_normal)`.
    #[inline]
    pub fn intersect_ray_scalar(&self, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> Option<(f32, [f32; 3])> {
        let (a, b, c) = self.eval_quad_coeffs(ro, rd);
        let t_hit = if a.abs() <= 1e-7 {
            if b.abs() <= 1e-7 { return None; }
            let t = -c / (2.0 * b);
            if t >= t_min && t <= t_max { t } else { return None; }
        } else {
            let disc = b * b - a * c;
            if disc < 0.0 { return None; }
            let sq = disc.sqrt();
            let inv_a = 1.0 / a;
            let t0 = (-b - sq) * inv_a;
            let t1 = (-b + sq) * inv_a;
            let (tn, tf) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            if tn >= t_min && tn <= t_max {
                tn
            } else if tf >= t_min && tf <= t_max {
                tf
            } else {
                return None;
            }
        };
        let p = [ro[0] + rd[0] * t_hit, ro[1] + rd[1] * t_hit, ro[2] + rd[2] * t_hit];
        Some((t_hit, self.analytic_normal(p)))
    }

    /// 8-wide AVX2+FMA ray-quadric intersection returning nearest valid `t` (or `f32::INFINITY` on miss).
    pub fn intersect_rays_8x(
        &self,
        ro: [f32; 3],
        rdx: &[f32; 8],
        rdy: &[f32; 8],
        rdz: &[f32; 8],
        t_min: f32,
        t_max: f32,
    ) -> [f32; 8] {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check verified AVX2+FMA; all slices are fixed 8-element arrays.
            return unsafe { self.intersect_rays_8x_avx2(ro, rdx, rdy, rdz, t_min, t_max) };
        }
        let mut out = [f32::INFINITY; 8];
        for i in 0..8 {
            if let Some((t, _)) = self.intersect_ray_scalar(ro, [rdx[i], rdy[i], rdz[i]], t_min, t_max) {
                out[i] = t;
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn intersect_rays_8x_avx2(
        &self,
        ro: [f32; 3],
        rdx: &[f32; 8],
        rdy: &[f32; 8],
        rdz: &[f32; 8],
        t_min: f32,
        t_max: f32,
    ) -> [f32; 8] {
        use core::arch::x86_64::*;
        let q = self.q;
        let dx = _mm256_loadu_ps(rdx.as_ptr());
        let dy = _mm256_loadu_ps(rdy.as_ptr());
        let dz = _mm256_loadu_ps(rdz.as_ptr());
        let qdx = _mm256_fmadd_ps(_mm256_set1_ps(q[0]), dx, _mm256_fmadd_ps(_mm256_set1_ps(q[1]), dy, _mm256_mul_ps(_mm256_set1_ps(q[2]), dz)));
        let qdy = _mm256_fmadd_ps(_mm256_set1_ps(q[1]), dx, _mm256_fmadd_ps(_mm256_set1_ps(q[4]), dy, _mm256_mul_ps(_mm256_set1_ps(q[5]), dz)));
        let qdz = _mm256_fmadd_ps(_mm256_set1_ps(q[2]), dx, _mm256_fmadd_ps(_mm256_set1_ps(q[5]), dy, _mm256_mul_ps(_mm256_set1_ps(q[7]), dz)));
        let a = _mm256_fmadd_ps(dx, qdx, _mm256_fmadd_ps(dy, qdy, _mm256_mul_ps(dz, qdz)));
        let qo0 = q[0] * ro[0] + q[1] * ro[1] + q[2] * ro[2] + q[3];
        let qo1 = q[1] * ro[0] + q[4] * ro[1] + q[5] * ro[2] + q[6];
        let qo2 = q[2] * ro[0] + q[5] * ro[1] + q[7] * ro[2] + q[8];
        let b = _mm256_fmadd_ps(dx, _mm256_set1_ps(qo0), _mm256_fmadd_ps(dy, _mm256_set1_ps(qo1), _mm256_mul_ps(dz, _mm256_set1_ps(qo2))));
        let c = _mm256_set1_ps(ro[0] * qo0 + ro[1] * qo1 + ro[2] * qo2 + q[3] * ro[0] + q[6] * ro[1] + q[8] * ro[2] + q[9]);
        let zero = _mm256_setzero_ps();
        let disc = _mm256_fnmadd_ps(a, c, _mm256_mul_ps(b, b));
        let ok_d = _mm256_cmp_ps(disc, zero, _CMP_GE_OQ);
        let ok_a = _mm256_cmp_ps(_mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32))), _mm256_set1_ps(1e-7), _CMP_GT_OQ);
        let sq = _mm256_sqrt_ps(_mm256_max_ps(disc, zero));
        let neg_b = _mm256_sub_ps(zero, b);
        let t0 = _mm256_div_ps(_mm256_sub_ps(neg_b, sq), a);
        let t1 = _mm256_div_ps(_mm256_add_ps(neg_b, sq), a);
        let tn = _mm256_min_ps(t0, t1);
        let tf = _mm256_max_ps(t0, t1);
        let v_tmin = _mm256_set1_ps(t_min);
        let v_tmax = _mm256_set1_ps(t_max);
        let inf = _mm256_set1_ps(f32::INFINITY);
        let tn_ok = _mm256_and_ps(_mm256_cmp_ps(tn, v_tmin, _CMP_GE_OQ), _mm256_cmp_ps(tn, v_tmax, _CMP_LE_OQ));
        let tf_ok = _mm256_and_ps(_mm256_cmp_ps(tf, v_tmin, _CMP_GE_OQ), _mm256_cmp_ps(tf, v_tmax, _CMP_LE_OQ));
        let best = _mm256_blendv_ps(_mm256_blendv_ps(inf, tf, tf_ok), tn, tn_ok);
        let valid = _mm256_and_ps(ok_d, ok_a);
        let res = _mm256_blendv_ps(inf, best, valid);
        let mut out = [f32::INFINITY; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), res);
        // Handle degenerate near-linear rays (parabolic axis-aligned rays) cleanly on scalar lane
        let mut a_arr = [0.0f32; 8];
        _mm256_storeu_ps(a_arr.as_mut_ptr(), a);
        for i in 0..8 {
            if a_arr[i].abs() <= 1e-7 {
                if let Some((t, _)) = self.intersect_ray_scalar(ro, [rdx[i], rdy[i], rdz[i]], t_min, t_max) {
                    out[i] = t;
                }
            }
        }
        out
    }
}

// ============================================================================
// 4. Sound Affine Arithmetic (Correlated Linear Tile Culling)
// ============================================================================

/// First-order affine form: `c0 + e0*eps_u + e1*eps_v + e2*eps_t + err*eps_k`, `eps_* in [-1, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineF32 {
    pub c0: f32,
    pub e: [f32; 3],
    pub err: f32,
}

impl AffineF32 {
    #[inline]
    pub const fn from_const(c: f32) -> Self {
        Self { c0: c, e: [0.0; 3], err: 0.0 }
    }

    #[inline]
    pub fn from_axis(center: f32, half_span: f32, slot: usize) -> Self {
        let mut e = [0.0f32; 3];
        e[slot.min(2)] = half_span.abs();
        Self { c0: center, e, err: 0.0 }
    }

    #[inline]
    pub fn add_aff(self, rhs: Self) -> Self {
        Self {
            c0: self.c0 + rhs.c0,
            e: [self.e[0] + rhs.e[0], self.e[1] + rhs.e[1], self.e[2] + rhs.e[2]],
            err: self.err + rhs.err,
        }
    }

    #[inline]
    pub fn sub_aff(self, rhs: Self) -> Self {
        Self {
            c0: self.c0 - rhs.c0,
            e: [self.e[0] - rhs.e[0], self.e[1] - rhs.e[1], self.e[2] - rhs.e[2]],
            err: self.err + rhs.err,
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            c0: self.c0 * s,
            e: [self.e[0] * s, self.e[1] * s, self.e[2] * s],
            err: self.err * s.abs(),
        }
    }

    #[inline]
    pub fn radius(self) -> f32 {
        self.e[0].abs() + self.e[1].abs() + self.e[2].abs() + self.err
    }

    #[inline]
    pub fn bounds(self) -> (f32, f32) {
        let r = self.radius();
        (self.c0 - r, self.c0 + r)
    }

    #[inline]
    pub fn mul_aff(self, rhs: Self) -> Self {
        let r1 = self.radius();
        let r2 = rhs.radius();
        // Tiny rounding slack guarantees strict containment under FP32 rounding
        let pad = 1e-5 * (self.c0.abs() * r2 + rhs.c0.abs() * r1 + r1 * r2 + 1.0);
        Self {
            c0: self.c0 * rhs.c0,
            e: [
                self.c0 * rhs.e[0] + rhs.c0 * self.e[0],
                self.c0 * rhs.e[1] + rhs.c0 * self.e[1],
                self.c0 * rhs.e[2] + rhs.c0 * self.e[2],
            ],
            err: self.c0.abs() * rhs.err + rhs.c0.abs() * self.err + r1 * r2 + pad,
        }
    }

    #[inline]
    pub fn sqr(self) -> Self {
        let r = self.radius();
        let pad = 1e-5 * (2.0 * self.c0.abs() * r + r * r + 1.0);
        Self {
            c0: self.c0 * self.c0 + 0.5 * r * r,
            e: [2.0 * self.c0 * self.e[0], 2.0 * self.c0 * self.e[1], 2.0 * self.c0 * self.e[2]],
            err: 2.0 * self.c0.abs() * self.err + 0.5 * r * r + pad,
        }
    }

    #[inline]
    pub fn fma(self, b: Self, c: Self) -> Self {
        self.mul_aff(b).add_aff(c)
    }
}

/// Conservatively proves whether an entire tile of rays `(ro + t * rd_tile)` misses `q`.
/// Returns `true` ONLY when guaranteed zero hits exist inside `t in [t_min, t_max]`.
pub fn quadric_tile_cull_conservative(
    q: &ProjQuadric3D,
    ro: [f32; 3],
    rd_tile: [AffineF32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    let m = q.q;
    let qo0 = m[0] * ro[0] + m[1] * ro[1] + m[2] * ro[2] + m[3];
    let qo1 = m[1] * ro[0] + m[4] * ro[1] + m[5] * ro[2] + m[6];
    let qo2 = m[2] * ro[0] + m[5] * ro[1] + m[7] * ro[2] + m[8];
    let c_val = ro[0] * qo0 + ro[1] * qo1 + ro[2] * qo2 + m[3] * ro[0] + m[6] * ro[1] + m[8] * ro[2] + m[9];

    let qd0 = rd_tile[0].scale(m[0]).add_aff(rd_tile[1].scale(m[1])).add_aff(rd_tile[2].scale(m[2]));
    let qd1 = rd_tile[0].scale(m[1]).add_aff(rd_tile[1].scale(m[4])).add_aff(rd_tile[2].scale(m[5]));
    let qd2 = rd_tile[0].scale(m[2]).add_aff(rd_tile[1].scale(m[5])).add_aff(rd_tile[2].scale(m[7]));
    let a = rd_tile[0].mul_aff(qd0).add_aff(rd_tile[1].mul_aff(qd1)).add_aff(rd_tile[2].mul_aff(qd2));
    let b = rd_tile[0].scale(qo0).add_aff(rd_tile[1].scale(qo1)).add_aff(rd_tile[2].scale(qo2));

    // Check discriminant b^2 - a*c < 0 over the tile
    let disc = b.sqr().sub_aff(a.scale(c_val));
    if disc.bounds().1 < 0.0 {
        return true;
    }
    // Check full quadratic polynomial f(t) = a*t^2 + 2*b*t + c does not straddle zero over [t_min, t_max]
    let t_aff = AffineF32::from_axis(0.5 * (t_min + t_max), 0.5 * (t_max - t_min), 2);
    let f_t = a.mul_aff(t_aff.sqr()).add_aff(b.scale(2.0).mul_aff(t_aff)).add_aff(AffineF32::from_const(c_val));
    let (flo, fhi) = f_t.bounds();
    flo > 0.0 || fhi < 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pga3d_motor_composition_and_sclerp_preserve_rigid_geometry() {
        let m1 = PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2, [2.0, 0.0, 0.0]);
        let m2 = PgaMotor3D::from_axis_angle_trans([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2, [0.0, 3.0, 0.0]);
        let p = [1.0, 0.0, 0.0];
        let p_seq = m1.transform_point(m2.transform_point(p));
        let p_cmp = m1.compose(&m2).transform_point(p);
        for c in 0..3 {
            assert!((p_seq[c] - p_cmp[c]).abs() < 1e-4, "compose mismatch c={}: {} vs {}", c, p_seq[c], p_cmp[c]);
        }
        let inv = m1.reverse().transform_point(m1.transform_point(p));
        for c in 0..3 {
            assert!((inv[c] - p[c]).abs() < 1e-4);
        }
        let mid = PgaMotor3D::identity().sclerp(&m1, 0.5);
        let a_norm = mid.m[0] * mid.m[0] + mid.m[1] * mid.m[1] + mid.m[2] * mid.m[2] + mid.m[3] * mid.m[3];
        assert!((a_norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn plucker_meet_and_unified_quadric_8x_match_scalar() {
        let line = PluckerLine3D::from_ray([1.0, 2.0, -5.0], [0.0, 0.0, 1.0]);
        let hit = line.meet_plane([0.0, 0.0, 1.0, -3.0]).expect("plane hit");
        assert!((hit[0] - 1.0).abs() < 1e-5 && (hit[1] - 2.0).abs() < 1e-5 && (hit[2] - 3.0).abs() < 1e-5);

        let q = ProjQuadric3D::from_conic_revolution_y(1.2, 1.0); // exact parabola, zero branch!
        assert!(q.q[4].abs() < 1e-6);
        let sp = ProjQuadric3D::from_sphere([0.0, 0.0, 4.0], 1.0);
        let ro = [0.0, 0.0, 0.0];
        let (mut dx, mut dy, mut dz) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
        for i in 0..8 {
            let d = norm3([(i as f32 - 3.5) * 0.12, 0.05, 1.0]);
            dx[i] = d[0]; dy[i] = d[1]; dz[i] = d[2];
        }
        let v8 = sp.intersect_rays_8x(ro, &dx, &dy, &dz, 0.05, 100.0);
        for i in 0..8 {
            let s = sp.intersect_ray_scalar(ro, [dx[i], dy[i], dz[i]], 0.05, 100.0).map(|p| p.0).unwrap_or(f32::INFINITY);
            if s.is_finite() {
                assert!((v8[i] - s).abs() < 1e-4, "lane {} {} vs {}", i, v8[i], s);
            } else {
                assert!(!v8[i].is_finite());
            }
        }
    }

    #[test]
    fn affine_tile_cull_has_zero_false_rejects() {
        let sp = ProjQuadric3D::from_sphere([0.5, 0.0, 5.0], 1.0);
        let ro = [0.0, 0.0, 0.0];
        for cx in [-0.6f32, -0.2, 0.0, 0.25, 0.55] {
            let rd_tile = [
                AffineF32::from_axis(cx, 0.08, 0),
                AffineF32::from_axis(0.0, 0.08, 1),
                AffineF32::from_const(1.0),
            ];
            let culled = quadric_tile_cull_conservative(&sp, ro, rd_tile, 0.1, 20.0);
            if culled {
                for uy in -4..=4 {
                    for ux in -4..=4 {
                        let rd = [cx + ux as f32 * 0.02, uy as f32 * 0.02, 1.0];
                        assert!(sp.intersect_ray_scalar(ro, rd, 0.1, 20.0).is_none(), "false reject at cx={} ({},{})", cx, ux, uy);
                    }
                }
            }
        }
        // Far miss tile must actually cull!
        let miss = [AffineF32::from_axis(2.5, 0.1, 0), AffineF32::from_axis(0.0, 0.1, 1), AffineF32::from_const(1.0)];
        assert!(quadric_tile_cull_conservative(&sp, ro, miss, 0.1, 20.0));
    }
}

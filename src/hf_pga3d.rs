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
        if !(l2 > 1e-12) {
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

    /// Exact Lie-algebra `se(3)` logarithm mapping a unit motor to its 6D twist `[wx, wy, wz, vx, vy, vz]`.
    #[inline]
    pub fn log_bivector(&self) -> [f32; 6] {
        let mut n = self.normalize_motor();
        if n.m[0] < 0.0 {
            for c in &mut n.m {
                *c = -*c;
            }
        }
        let r = n.m[0].clamp(-1.0, 1.0);
        let rx = n.m[1];
        let ry = n.m[2];
        let rz = n.m[3];
        let v2 = rx * rx + ry * ry + rz * rz;
        let t = n.translation();
        // Rotation vector phi = 2 * omega_half = theta * u
        let (half_ang, wx, wy, wz) = if v2 < 1e-10 {
            (v2.sqrt(), rx, ry, rz)
        } else {
            let len = v2.sqrt();
            let ha = len.atan2(r);
            let sc = ha / len;
            (ha, rx * sc, ry * sc, rz * sc)
        };
        let phi = [2.0 * wx, 2.0 * wy, 2.0 * wz];
        let theta = 2.0 * half_ang;
        // Inverse left-Jacobian V^{-1}(phi) applied to translation t:
        // V^{-1} = I - 0.5*[phi]_x + alpha*[phi]_x^2, alpha = (1/theta^2)*(1 - (theta*cos(theta/2))/(2*sin(theta/2)))
        let alpha = if theta < 1e-3 {
            1.0 / 12.0 + (theta * theta) / 720.0
        } else {
            let half_cot = (0.5 * theta).cos() / (0.5 * theta).sin();
            (1.0 - 0.5 * theta * half_cot) / (theta * theta)
        };
        let c1 = [
            phi[1] * t[2] - phi[2] * t[1],
            phi[2] * t[0] - phi[0] * t[2],
            phi[0] * t[1] - phi[1] * t[0],
        ];
        let c2 = [
            phi[1] * c1[2] - phi[2] * c1[1],
            phi[2] * c1[0] - phi[0] * c1[2],
            phi[0] * c1[1] - phi[1] * c1[0],
        ];
        let rho = [
            t[0] - 0.5 * c1[0] + alpha * c2[0],
            t[1] - 0.5 * c1[1] + alpha * c2[1],
            t[2] - 0.5 * c1[2] + alpha * c2[2],
        ];
        [wx, wy, wz, 0.5 * rho[0], 0.5 * rho[1], 0.5 * rho[2]]
    }

    /// Exact Lie-algebra `se(3)` exponential mapping a 6D twist `[wx, wy, wz, vx, vy, vz]` to a unit motor.
    #[inline]
    pub fn exp_bivector(b: [f32; 6]) -> Self {
        let half_ang = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
        let (s, k) = if half_ang > 1e-6 {
            (half_ang.cos(), half_ang.sin() / half_ang)
        } else {
            (1.0 - 0.5 * half_ang * half_ang, 1.0 - (half_ang * half_ang) / 6.0)
        };
        let (x, y, z) = (b[0] * k, b[1] * k, b[2] * k);
        let phi = [2.0 * b[0], 2.0 * b[1], 2.0 * b[2]];
        let rho = [2.0 * b[3], 2.0 * b[4], 2.0 * b[5]];
        let theta = 2.0 * half_ang;
        let (a_jac, b_jac) = if theta < 1e-3 {
            let t2 = theta * theta;
            (0.5 - t2 / 24.0, 1.0 / 6.0 - t2 / 120.0)
        } else {
            let t2 = theta * theta;
            ((1.0 - theta.cos()) / t2, (theta - theta.sin()) / (t2 * theta))
        };
        let c1 = [
            phi[1] * rho[2] - phi[2] * rho[1],
            phi[2] * rho[0] - phi[0] * rho[2],
            phi[0] * rho[1] - phi[1] * rho[0],
        ];
        let c2 = [
            phi[1] * c1[2] - phi[2] * c1[1],
            phi[2] * c1[0] - phi[0] * c1[2],
            phi[0] * c1[1] - phi[1] * c1[0],
        ];
        let tx = rho[0] + a_jac * c1[0] + b_jac * c2[0];
        let ty = rho[1] + a_jac * c1[1] + b_jac * c2[1];
        let tz = rho[2] + a_jac * c1[2] + b_jac * c2[2];
        Self {
            m: [
                s,
                x,
                y,
                z,
                0.5 * (tx * s + ty * z - tz * y),
                0.5 * (ty * s + tz * x - tx * z),
                0.5 * (tz * s + tx * y - ty * x),
                -0.5 * (tx * x + ty * y + tz * z),
            ],
        }
        .normalize_motor()
    }

    /// Exact constant-velocity screw linear interpolation (`ScLERP`) on `SE(3)`.
    #[inline]
    pub fn sclerp(&self, other: &Self, t: f32) -> Self {
        let rel = self.reverse().compose(other);
        let lb = rel.log_bivector();
        let scaled = [lb[0] * t, lb[1] * t, lb[2] * t, lb[3] * t, lb[4] * t, lb[5] * t];
        self.compose(&Self::exp_bivector(scaled)).normalize_motor()
    }

    /// Catto 1-iteration implicit Euler gyroscopic stability step + exact `SE(3)` pose integration.
    /// `ang_vel` and `inertia_body` are both expressed in the **body** frame.
    pub fn step_rigid_body_gyro(
        &mut self,
        lin_vel: [f32; 3],
        ang_vel: &mut [f32; 3],
        inertia_body: [f32; 3],
        dt: f32,
    ) {
        if !(dt > 1e-7) {
            return;
        }
        let ix = inertia_body[0].max(1e-6);
        let iy = inertia_body[1].max(1e-6);
        let iz = inertia_body[2].max(1e-6);
        let w = *ang_vel;
        let iw = [ix * w[0], iy * w[1], iz * w[2]];
        // True Catto implicit Euler gyroscopic step: solve (I + dt * df/dw) * dw = dt * (w x I*w).
        let f = [
            dt * (w[1] * iw[2] - w[2] * iw[1]),
            dt * (w[2] * iw[0] - w[0] * iw[2]),
            dt * (w[0] * iw[1] - w[1] * iw[0]),
        ];
        let a01 = dt * (iz - iy) * w[2];
        let a02 = dt * (iz - iy) * w[1];
        let a10 = dt * (ix - iz) * w[2];
        let a12 = dt * (ix - iz) * w[0];
        let a20 = dt * (iy - ix) * w[1];
        let a21 = dt * (iy - ix) * w[0];
        // Cofactors of 3x3 Jacobian J = [[ix, a01, a02], [a10, iy, a12], [a20, a21, iz]]
        let c00 = iy * iz - a12 * a21;
        let c01 = -(a10 * iz - a12 * a20);
        let c02 = a10 * a21 - iy * a20;
        let det = ix * c00 + a01 * c01 + a02 * c02;
        if det.abs() > 1e-12 && det.is_finite() {
            let c10 = -(a01 * iz - a02 * a21);
            let c11 = ix * iz - a02 * a20;
            let c12 = -(ix * a21 - a01 * a20);
            let c20 = a01 * a12 - a02 * iy;
            let c21 = -(ix * a12 - a02 * a10);
            let c22 = ix * iy - a01 * a10;
            let inv_det = 1.0 / det;
            ang_vel[0] -= (c00 * f[0] + c10 * f[1] + c20 * f[2]) * inv_det;
            ang_vel[1] -= (c01 * f[0] + c11 * f[1] + c21 * f[2]) * inv_det;
            ang_vel[2] -= (c02 * f[0] + c12 * f[1] + c22 * f[2]) * inv_det;
        } else {
            ang_vel[0] -= f[0] / ix;
            ang_vel[1] -= f[1] / iy;
            ang_vel[2] -= f[2] / iz;
        }
        // `ang_vel` is already in body frame; do not un-rotate by `self.reverse()`.
        let w_body = *ang_vel;
        let half_dt = 0.5 * dt;
        let dq = Self::exp_bivector([w_body[0] * half_dt, w_body[1] * half_dt, w_body[2] * half_dt, 0.0, 0.0, 0.0]);
        let mut next = self.compose(&dq).normalize_motor();
        let tr = self.translation();
        let nt = [tr[0] + lin_vel[0] * dt, tr[1] + lin_vel[1] * dt, tr[2] + lin_vel[2] * dt];
        let (s, x, y, z) = (next.m[0], next.m[1], next.m[2], next.m[3]);
        next.m[4] = 0.5 * (nt[0] * s + nt[1] * z - nt[2] * y);
        next.m[5] = 0.5 * (nt[1] * s + nt[2] * x - nt[0] * z);
        next.m[6] = 0.5 * (nt[2] * s + nt[0] * y - nt[1] * x);
        next.m[7] = -0.5 * (nt[0] * x + nt[1] * y + nt[2] * z);
        *self = next.normalize_motor();
    }

    /// Runtime-dispatched 8-wide AVX2+FMA batch motor transform for bones/particles.
    pub fn transform_points_8x_soa(
        &self,
        px: &[f32; 8],
        py: &[f32; 8],
        pz: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check verified AVX2+FMA; arrays are fixed 8 elements.
            return unsafe { self.transform_points_8x_soa_avx2(px, py, pz) };
        }
        let mut ox = [0.0f32; 8];
        let mut oy = [0.0f32; 8];
        let mut oz = [0.0f32; 8];
        for i in 0..8 {
            let p = self.transform_point([px[i], py[i], pz[i]]);
            ox[i] = p[0];
            oy[i] = p[1];
            oz[i] = p[2];
        }
        (ox, oy, oz)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transform_points_8x_soa_avx2(
        &self,
        px: &[f32; 8],
        py: &[f32; 8],
        pz: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        use core::arch::x86_64::*;
        let tr = self.translation();
        let w = _mm256_set1_ps(self.m[0]);
        let qx = _mm256_set1_ps(self.m[1]);
        let qy = _mm256_set1_ps(self.m[2]);
        let qz = _mm256_set1_ps(self.m[3]);
        let two = _mm256_set1_ps(2.0);
        let vx = _mm256_loadu_ps(px.as_ptr());
        let vy = _mm256_loadu_ps(py.as_ptr());
        let vz = _mm256_loadu_ps(pz.as_ptr());
        let tx = _mm256_mul_ps(two, _mm256_fmsub_ps(qy, vz, _mm256_mul_ps(qz, vy)));
        let ty = _mm256_mul_ps(two, _mm256_fmsub_ps(qz, vx, _mm256_mul_ps(qx, vz)));
        let tz = _mm256_mul_ps(two, _mm256_fmsub_ps(qx, vy, _mm256_mul_ps(qy, vx)));
        let qtx = _mm256_fmsub_ps(qy, tz, _mm256_mul_ps(qz, ty));
        let qty = _mm256_fmsub_ps(qz, tx, _mm256_mul_ps(qx, tz));
        let qtz = _mm256_fmsub_ps(qx, ty, _mm256_mul_ps(qy, tx));
        let rx = _mm256_add_ps(_mm256_fmadd_ps(w, tx, _mm256_add_ps(vx, qtx)), _mm256_set1_ps(tr[0]));
        let ry = _mm256_add_ps(_mm256_fmadd_ps(w, ty, _mm256_add_ps(vy, qty)), _mm256_set1_ps(tr[1]));
        let rz = _mm256_add_ps(_mm256_fmadd_ps(w, tz, _mm256_add_ps(vz, qtz)), _mm256_set1_ps(tr[2]));
        let mut ox = [0.0f32; 8];
        let mut oy = [0.0f32; 8];
        let mut oz = [0.0f32; 8];
        _mm256_storeu_ps(ox.as_mut_ptr(), rx);
        _mm256_storeu_ps(oy.as_mut_ptr(), ry);
        _mm256_storeu_ps(oz.as_mut_ptr(), rz);
        (ox, oy, oz)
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

    /// Reciprocal product gives shortest signed distance between skew lines (or parallel separation).
    #[inline]
    pub fn signed_distance_line(&self, other: &Self) -> f32 {
        let c = cross3(self.d, other.d);
        let cl = dot3(c, c).sqrt();
        if cl <= 1e-6 {
            let sgn = if dot3(self.d, other.d) >= 0.0 { 1.0 } else { -1.0 };
            let dm = [
                other.m[0] * sgn - self.m[0],
                other.m[1] * sgn - self.m[1],
                other.m[2] * sgn - self.m[2],
            ];
            let dl = dot3(self.d, self.d).sqrt().max(1e-6);
            return dot3(dm, dm).sqrt() / dl;
        }
        (dot3(self.d, other.m) + dot3(other.d, self.m)) / cl
    }

    #[inline]
    pub fn point_dist_sq(&self, p: [f32; 3]) -> f32 {
        let w = cross3(p, self.d);
        let diff = [w[0] - self.m[0], w[1] - self.m[1], w[2] - self.m[2]];
        let d2 = dot3(self.d, self.d).max(1e-12);
        dot3(diff, diff) / d2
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
            // Citardauq stable quadratic prevents catastrophic cancellation when |a*c| << b^2.
            let q_root = -(b + if b >= 0.0 { sq } else { -sq });
            let (t0, t1) = if q_root.abs() > 1e-12 {
                (q_root / a, c / q_root)
            } else {
                let inv_a = 1.0 / a;
                ((-b - sq) * inv_a, (-b + sq) * inv_a)
            };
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
        let sign_bit = _mm256_set1_ps(-0.0);
        let b_sign = _mm256_and_ps(b, sign_bit);
        let q_root = _mm256_sub_ps(zero, _mm256_add_ps(b, _mm256_or_ps(sq, b_sign)));
        let safe_q = _mm256_blendv_ps(
            _mm256_set1_ps(1.0),
            q_root,
            _mm256_cmp_ps(_mm256_andnot_ps(sign_bit, q_root), _mm256_set1_ps(1e-12), _CMP_GT_OQ),
        );
        let safe_a = _mm256_blendv_ps(_mm256_set1_ps(1.0), a, ok_a);
        let t0 = _mm256_div_ps(q_root, safe_a);
        let t1 = _mm256_div_ps(c, safe_q);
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
        // Fast-path skip scalar check when all 8 lanes have non-degenerate `a`.
        if _mm256_movemask_ps(ok_a) != 0xFF {
            let mut a_arr = [0.0f32; 8];
            _mm256_storeu_ps(a_arr.as_mut_ptr(), a);
            for i in 0..8 {
                if a_arr[i].abs() <= 1e-7 {
                    if let Some((t, _)) = self.intersect_ray_scalar(ro, [rdx[i], rdy[i], rdz[i]], t_min, t_max) {
                        out[i] = t;
                    }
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
    if t_min > t_max {
        return true;
    }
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
    // Fold any existing e[2] noise terms into `err` before reusing noise slot 2 for `t_aff` (prevents false correlation/culls).
    let strip_e2 = |x: AffineF32| AffineF32 {
        c0: x.c0,
        e: [x.e[0], x.e[1], 0.0],
        err: x.err + x.e[2].abs(),
    };
    let a = strip_e2(a);
    let b = strip_e2(b);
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
        assert!(quadric_tile_cull_conservative(&sp, ro, miss, 20.0, 0.1));
    }

    #[test]
    fn exact_sclerp_nan_guard_and_gyro_stability() {
        let nan_m = PgaMotor3D { m: [f32::NAN; 8] }.normalize_motor();
        assert!(nan_m.m.iter().all(|v| v.is_finite()));
        assert!((nan_m.m[0] - 1.0).abs() < 1e-6);

        let m0 = PgaMotor3D::identity();
        let m1 = PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], std::f32::consts::PI - 0.02, [2.0, 0.0, 0.0]);
        let q25 = m0.sclerp(&m1, 0.25).rotate_dir([1.0, 0.0, 0.0]);
        let expected = ((std::f32::consts::PI - 0.02) * 0.25).cos();
        assert!((q25[0] - expected).abs() < 1e-3, "ScLERP angular drift: {} vs {}", q25[0], expected);

        let mut body = PgaMotor3D::identity();
        let mut w = [1.5f32, 3.2, -0.8];
        let i_b = [1.0, 2.5, 4.0];
        let e0 = 0.5 * (i_b[0] * w[0] * w[0] + i_b[1] * w[1] * w[1] + i_b[2] * w[2] * w[2]);
        for _ in 0..120 {
            body.step_rigid_body_gyro([0.0; 3], &mut w, i_b, 1.0 / 120.0);
        }
        let e1 = 0.5 * (i_b[0] * w[0] * w[0] + i_b[1] * w[1] * w[1] + i_b[2] * w[2] * w[2]);
        assert!(e1.is_finite() && (e1 - e0).abs() / e0 < 0.15, "gyro energy blowup: {e0} -> {e1}");
    }

    #[test]
    fn catto_implicit_gyro_does_not_grow_energy_on_large_dt() {
        let mut body = PgaMotor3D::identity();
        let mut w = [1.0f32, 1.0, 1.0];
        let i_b = [1.0f32, 2.0, 3.0];
        let e0 = 0.5 * (i_b[0] * w[0] * w[0] + i_b[1] * w[1] * w[1] + i_b[2] * w[2] * w[2]);
        body.step_rigid_body_gyro([0.0; 3], &mut w, i_b, 0.5);
        let e1 = 0.5 * (i_b[0] * w[0] * w[0] + i_b[1] * w[1] * w[1] + i_b[2] * w[2] * w[2]);
        assert!(e1.is_finite() && e1 <= e0 + 1e-5, "implicit gyro grew energy: {e0} -> {e1}");
    }

    #[test]
    fn sclerp_half_squared_matches_full_motor() {
        let m1 = PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], 1.1, [2.0, -1.0, 3.0]);
        let half = PgaMotor3D::identity().sclerp(&m1, 0.5);
        let sq = half.compose(&half).normalize_motor();
        let p = [1.0_f32, 0.5, -0.25];
        let a = m1.transform_point(p);
        let b = sq.transform_point(p);
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 1e-3, "axis {c}: {} vs {}", a[c], b[c]);
        }
    }
}
